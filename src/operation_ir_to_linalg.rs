//! Import a Burn region into tensor SSA. Each tensor has its own rank, extents
//! and element type. A compact reduction result keeps its Burn axis positions
//! until a consumer needs the original keepdim shape.
use crate::linalg::{LinalgIr, attention, contract, dims_map};
use burn_ir::{
    ActivationOperationIr, BaseOperationIr, BoolOperationIr, FloatOperationIr, ModuleOperationIr,
    NumericOperationIr, OperationIr, ScalarIr, TensorIr,
};
use burn_std::DType;
use pliron_linalg::{
    attributes::IteratorType,
    ops::{BodyBuilder, GenericOp},
    pliron::{
        basic_block::BasicBlock,
        context::{Context, Ptr},
        op::Op,
        value::Value,
    },
    pliron_arith::{
        attributes::CmpFPredicate,
        ops::{
            AddFOp, CmpFOp, ConstantOp, DivFOp, ExtFOp, MaximumFOp, MinimumFOp, MulFOp, SelectOp,
            SubFOp, TruncFOp,
        },
    },
    pliron_math::ops::{ExpOp, LogOp, PowFOp, SqrtOp},
    pliron_mlir_builtin::{
        attributes::{AffineExpr, AffineMap},
        types::ElementType,
    },
};
use rustc_hash::FxHashMap;

pub(crate) fn element(dtype: DType) -> Option<ElementType> {
    match dtype {
        DType::F32 => Some(ElementType::F32),
        DType::F16 => Some(ElementType::F16),
        DType::BF16 => Some(ElementType::Bf16),
        _ => None,
    }
}
#[derive(Clone, Copy)]
enum Map {
    Add,
    Sub,
    Mul,
    Div,
    Exp,
    Log,
    Sqrt,
    Pow,
    Identity,
}
#[derive(Clone, Copy)]
enum Reduction {
    Max,
    Min,
    Sum,
    Prod,
    Mean,
}
#[derive(Clone)]
enum Source<'a> {
    Map(Map, Option<&'a ScalarIr>),
    Reduce(Reduction, usize),
    Softmax(usize),
    Compare(CmpFPredicate),
    BoolFloat(&'a TensorIr),
    MaskFill(&'a burn_ir::MaskFillOpIr),
    Matmul,
    Attention(Option<&'a ScalarIr>),
    Permute(Vec<usize>),
    UnitReshape,
    Expand,
}

/// Check operation semantics using the shape convention of the input stream:
/// a singleton is zero in Burn relative IDs and one in concrete extents.
fn decode(op: &OperationIr, one: usize) -> Option<Source<'_>> {
    use BaseOperationIr as B;
    use FloatOperationIr as F;
    use NumericOperationIr as N;
    let out = op.outputs().next()?;
    let ins: Vec<_> = op.inputs().collect();
    let x = *ins.first()?;
    let rank = x.shape.rank();
    let reduce = |kind, r: &burn_ir::ReduceDimOpIr| {
        (r.accumulator_len == 1
            && r.axis < rank
            && out.shape.rank() == rank
            && (0..rank).all(|i| out.shape[i] == if i == r.axis { one } else { x.shape[i] }))
        .then_some(Source::Reduce(kind, r.axis))
    };
    let map = |m| Source::Map(m, None);
    let src = match op {
        OperationIr::NumericFloat(t, n) if Some(*t) == ins.first().map(|x| x.dtype) => match n {
            N::Add(_) => map(Map::Add),
            N::Sub(_) => map(Map::Sub),
            N::Mul(_) => map(Map::Mul),
            N::Div(_) => map(Map::Div),
            N::AddScalar(s) => Source::Map(Map::Add, Some(&s.rhs)),
            N::SubScalar(s) => Source::Map(Map::Sub, Some(&s.rhs)),
            N::MulScalar(s) => Source::Map(Map::Mul, Some(&s.rhs)),
            N::DivScalar(s) => Source::Map(Map::Div, Some(&s.rhs)),
            N::MaxDim(r) => reduce(Reduction::Max, r)?,
            N::MinDim(r) => reduce(Reduction::Min, r)?,
            N::SumDim(r) => reduce(Reduction::Sum, r)?,
            N::MeanDim(r) => reduce(Reduction::Mean, r)?,
            N::ProdDim(r) => reduce(Reduction::Prod, r)?,
            N::Lower(_) => Source::Compare(CmpFPredicate::Olt),
            N::LowerEqual(_) => Source::Compare(CmpFPredicate::Ole),
            _ => return None,
        },
        OperationIr::Float(t, f) if *t == x.dtype => match f {
            F::Exp(_) => map(Map::Exp),
            F::Sqrt(_) => map(Map::Sqrt),
            F::Log(_) => map(Map::Log),
            F::PowfScalar(s) => Source::Map(Map::Pow, Some(&s.rhs)),
            F::Matmul(_) => Source::Matmul,
            _ => return None,
        },
        OperationIr::BaseFloat(B::Cast(_)) => map(Map::Identity),
        OperationIr::BaseFloat(B::MaskFill(m)) => Source::MaskFill(m),
        OperationIr::BaseFloat(B::SwapDims(s)) if s.dim1 < rank && s.dim2 < rank => {
            let mut axes = (0..rank).collect::<Vec<_>>();
            axes.swap(s.dim1, s.dim2);
            Source::Permute(axes)
        }
        OperationIr::BaseFloat(B::Permute(s)) => Source::Permute(s.axes.clone()),
        OperationIr::BaseFloat(B::Reshape(_)) => Source::UnitReshape,
        OperationIr::BaseFloat(B::Expand(_)) => Source::Expand,
        OperationIr::Bool(BoolOperationIr::IntoFloat(c)) => Source::BoolFloat(&c.input),
        OperationIr::Activation(ActivationOperationIr::Softmax(s)) if s.axis < rank => {
            Source::Softmax(s.axis)
        }
        OperationIr::Module(ModuleOperationIr::Attention(a))
            if a.mask.is_none()
                && a.attn_bias.is_none()
                && a.lengths.is_none()
                && a.pages.is_none()
                && a.depth.is_none()
                && a.options.sliding_window.is_none()
                && !a.options.is_causal
                && a.options.softcap.is_none() =>
        {
            Source::Attention(a.options.scale.as_ref())
        }
        _ => return None,
    };
    let typed = match src {
        Source::BoolFloat(mask) => mask.dtype.is_bool() && element(out.dtype).is_some(),
        Source::MaskFill(m) => {
            element(m.tensor.dtype).is_some()
                && m.mask.dtype.is_bool()
                && out.dtype == m.tensor.dtype
        }
        _ => {
            element(x.dtype).is_some()
                && ins.iter().all(|a| a.dtype == x.dtype)
                && match src {
                    Source::Map(Map::Identity, _) => element(out.dtype).is_some(),
                    Source::Compare(_) => out.dtype.is_bool(),
                    _ => out.dtype == x.dtype,
                }
        }
    };
    if !typed {
        return None;
    }
    let good = match &src {
        Source::Map(..) | Source::Compare(_) | Source::MaskFill(_) => {
            broadcast(
                &ins.iter().map(|t| t.shape.as_slice()).collect::<Vec<_>>(),
                one,
            )
            .as_deref()
                == Some(out.shape.as_slice())
        }
        Source::Softmax(_) | Source::BoolFloat(_) => x.shape == out.shape,
        Source::Reduce(..) => true,
        Source::Permute(axes) => {
            let mut sorted = axes.clone();
            sorted.sort_unstable();
            sorted.into_iter().eq(0..rank)
                && axes
                    .iter()
                    .map(|&i| x.shape[i])
                    .eq(out.shape.iter().copied())
        }
        Source::UnitReshape => x
            .shape
            .iter()
            .filter(|&&n| n != one)
            .eq(out.shape.iter().filter(|&&n| n != one)),
        Source::Expand => {
            broadcast(&[x.shape.as_slice(), out.shape.as_slice()], one).as_deref()
                == Some(out.shape.as_slice())
        }
        Source::Matmul => {
            let y = *ins.get(1)?;
            let xs = x.shape.as_slice();
            let ys = y.shape.as_slice();
            if xs.len() < 2 || ys.len() < 2 || xs[xs.len() - 1] != ys[ys.len() - 2] {
                false
            } else {
                let mut expected = broadcast(&[&xs[..xs.len() - 2], &ys[..ys.len() - 2]], one)?;
                expected.extend([xs[xs.len() - 2], ys[ys.len() - 1]]);
                expected == out.shape.as_slice()
            }
        }
        Source::Attention(_) => {
            let [q, k, v] = ins.as_slice() else {
                return None;
            };
            let [b, h, n, d]: [usize; 4] = q.shape.as_slice().try_into().ok()?;
            let [bk, hk, m, dk]: [usize; 4] = k.shape.as_slice().try_into().ok()?;
            let [bv, hv, mv, dv]: [usize; 4] = v.shape.as_slice().try_into().ok()?;
            b == bk
                && b == bv
                && h == hk
                && h == hv
                && d == dk
                && m == mv
                && out.shape.as_slice() == [b, h, n, dv]
        }
    };
    good.then_some(src)
}

fn broadcast(shapes: &[&[usize]], one: usize) -> Option<Vec<usize>> {
    let rank = shapes.iter().map(|s| s.len()).max()?;
    let mut out = vec![one; rank];
    for s in shapes {
        for (&dim, extent) in s.iter().rev().zip(out.iter_mut().rev()) {
            if dim != one {
                if *extent != one && *extent != dim {
                    return None;
                }
                *extent = dim;
            }
        }
    }
    Some(out)
}

/// Abstract def-use information carried by a tensor while Burn is still
/// offering relative operations. A fold can be either a reduction or a contraction.
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct Dependencies {
    computed: bool,
    has_reduce: bool,
    pub(crate) coupled: bool,
    pub(crate) adjacent: bool,
}
impl Dependencies {
    fn apply(ins: &[Self], fold: bool) -> Self {
        let reduced = ins.iter().any(|v| v.has_reduce);
        Self {
            computed: true,
            has_reduce: fold || reduced,
            coupled: ins.iter().any(|v| v.coupled) || (fold && reduced),
            adjacent: ins.iter().any(|v| v.adjacent)
                || reduced
                || (fold && ins.iter().any(|v| v.computed)),
        }
    }
    fn softmax(x: Self) -> Self {
        let max = Self::apply(&[x], true);
        let exp = Self::apply(&[x, max], false);
        let sum = Self::apply(&[exp], true);
        Self::apply(&[exp, sum], false)
    }
}
/// Pointwise producers can be evaluated by the consumer that reads their last
/// result. Shape-only views and reductions do not remove a full tensor write.
pub(crate) fn pointwise(op: &OperationIr) -> bool {
    matches!(
        decode(op, 0),
        Some(Source::Map(..) | Source::Compare(_) | Source::BoolFloat(_) | Source::MaskFill(_))
    )
}

pub(crate) fn dependencies(op: &OperationIr, inputs: &[Dependencies]) -> Option<Dependencies> {
    Some(match decode(op, 0)? {
        Source::Permute(_) | Source::UnitReshape | Source::Expand => *inputs.first()?,
        Source::Reduce(..) | Source::Matmul => Dependencies::apply(inputs, true),
        Source::Softmax(_) => Dependencies::softmax(*inputs.first()?),
        Source::Attention(_) => {
            let [q, k, v] = inputs else {
                return None;
            };
            let scores = Dependencies::apply(&[*q, *k], true);
            Dependencies::apply(&[Dependencies::softmax(scores), *v], true)
        }
        _ => Dependencies::apply(inputs, false),
    })
}

#[derive(Clone)]
struct Binding {
    v: Value,
    elem: ElementType,
    // Logical keepdim shape and the positions retained in the actual SSA tensor.
    shape: Vec<i64>,
    axes: Vec<usize>,
}
impl Binding {
    fn full(v: Value, shape: Vec<i64>, elem: ElementType) -> Self {
        Self {
            v,
            elem,
            axes: (0..shape.len()).collect(),
            shape,
        }
    }
    fn physical(&self) -> Vec<i64> {
        self.axes.iter().map(|&a| self.shape[a]).collect()
    }
}

fn generic(
    p: &mut LinalgIr,
    inputs: &[Value],
    mut maps: Vec<AffineMap>,
    shape: &[i64],
    elem: ElementType,
    body: Box<BodyBuilder<'_>>,
) -> Option<Value> {
    let dst = p.empty_typed(shape, elem);
    maps.push(dims_map(shape.len(), 0..shape.len()));
    let op = GenericOp::build(
        &mut p.ctx,
        inputs.to_vec(),
        vec![dst],
        maps,
        vec![IteratorType::Parallel; shape.len()],
        body,
    )
    .ok()?
    .get_operation();
    p.insert(op);
    Some(op.deref(&p.ctx).get_result(0))
}
type Block = Ptr<BasicBlock>;
fn append(ctx: &Context, b: Block, op: impl Op) -> Value {
    let p = op.get_operation();
    p.insert_at_back(b, ctx);
    p.deref(ctx).get_result(0)
}
macro_rules! scalar {($c:ident,$b:ident,$op:ident,$($x:expr),+) => {{let op=$op::new($c,$($x),+);append($c,$b,op)}};}
fn number(ctx: &mut Context, b: Block, n: f32) -> Value {
    let op = ConstantOp::f32(ctx, n);
    append(ctx, b, op)
}
fn extend(ctx: &mut Context, b: Block, v: Value, elem: ElementType) -> Value {
    if elem == ElementType::F32 {
        v
    } else {
        scalar!(ctx, b, ExtFOp, v, ElementType::F32.native(ctx))
    }
}
fn narrow(ctx: &mut Context, b: Block, v: Value, elem: ElementType) -> Value {
    if elem == ElementType::F32 {
        v
    } else {
        scalar!(ctx, b, TruncFOp, v, elem.native(ctx))
    }
}
fn cast(p: &mut LinalgIr, x: &Binding, elem: ElementType) -> Option<Binding> {
    if x.elem == elem {
        return Some(x.clone());
    }
    let shape = x.physical();
    let v = generic(
        p,
        &[x.v],
        vec![dims_map(shape.len(), 0..shape.len())],
        &shape,
        elem,
        Box::new(|ctx, b, a| {
            let f = extend(ctx, b, a[0], x.elem);
            Ok(vec![narrow(ctx, b, f, elem)])
        }),
    )?;
    Some(Binding {
        v,
        elem,
        ..x.clone()
    })
}

fn projection(x: &Binding, shape: &[i64], axes: &[usize]) -> Option<AffineMap> {
    let offset = shape.len().checked_sub(x.shape.len())?;
    let results = x
        .axes
        .iter()
        .map(|&d| {
            let aligned = d + offset;
            if x.shape[d] == 1 && (shape[aligned] != 1 || !axes.contains(&aligned)) {
                Some(AffineExpr::constant(0))
            } else {
                axes.iter()
                    .position(|&a| a == aligned)
                    .map(AffineExpr::dimension)
            }
        })
        .collect::<Option<Vec<_>>>()?;
    Some(AffineMap {
        dimensions: axes.len(),
        symbols: 0,
        results,
    })
}

/// Insert or remove unit dimensions without changing the order of samples.
/// SSA tensors which already omit these dimensions only need a new axis map.
fn reshape_units(p: &mut LinalgIr, x: &Binding, shape: Vec<i64>) -> Option<Binding> {
    if x.shape == shape {
        return Some(x.clone());
    }
    let mut nonunit = shape
        .iter()
        .enumerate()
        .filter_map(|(i, &n)| (n != 1).then_some(i));
    let logical: Vec<_> = x
        .shape
        .iter()
        .map(|&n| if n == 1 { None } else { nonunit.next() })
        .collect();
    let accesses: Vec<_> = x.axes.iter().map(|&d| logical[d]).collect();
    if let Some(axes) = accesses.iter().copied().collect::<Option<Vec<_>>>() {
        return Some(Binding {
            axes,
            shape,
            ..x.clone()
        });
    }
    // A source dimension present in storage disappears. Project its only legal index.
    let map = AffineMap {
        dimensions: shape.len(),
        symbols: 0,
        results: accesses
            .into_iter()
            .map(|a| a.map_or(AffineExpr::constant(0), AffineExpr::dimension))
            .collect(),
    };
    let v = generic(
        p,
        &[x.v],
        vec![map],
        &shape,
        x.elem,
        Box::new(|_, _, a| Ok(vec![a[0]])),
    )?;
    Some(Binding::full(v, shape, x.elem))
}

fn materialize(p: &mut LinalgIr, x: &Binding) -> Option<Value> {
    if x.axes.iter().copied().eq(0..x.shape.len()) {
        return Some(x.v);
    }
    generic(
        p,
        &[x.v],
        vec![dims_map(x.shape.len(), x.axes.iter().copied())],
        &x.shape,
        x.elem,
        Box::new(|_, _, a| Ok(vec![a[0]])),
    )
}

fn broadcast_map(
    p: &mut LinalgIr,
    inputs: &[Binding],
    shape: Vec<i64>,
    elem: ElementType,
    body: Box<BodyBuilder<'_>>,
) -> Option<Binding> {
    let rank = shape.len();
    let axes = (0..rank)
        .filter(|&a| {
            inputs.iter().any(|x| {
                a.checked_sub(rank - x.shape.len())
                    .is_some_and(|j| x.axes.contains(&j) && (x.shape[j] != 1 || shape[a] == 1))
            })
        })
        .collect::<Vec<_>>();
    let physical = axes.iter().map(|&d| shape[d]).collect::<Vec<_>>();
    let maps = inputs
        .iter()
        .map(|x| projection(x, &shape, &axes))
        .collect::<Option<_>>()?;
    let vs = inputs.iter().map(|x| x.v).collect::<Vec<_>>();
    let v = generic(p, &vs, maps, &physical, elem, body)?;
    Some(Binding {
        v,
        elem,
        shape,
        axes,
    })
}

fn map(
    p: &mut LinalgIr,
    kind: Map,
    arg: Option<f32>,
    inputs: &[Binding],
    shape: Vec<i64>,
    elem: ElementType,
) -> Option<Binding> {
    broadcast_map(
        p,
        inputs,
        shape,
        elem,
        Box::new(|ctx, b, args| {
            if matches!(kind, Map::Identity) && inputs[0].elem == elem {
                return Ok(vec![args[0]]);
            }
            let a = extend(ctx, b, args[0], inputs[0].elem);
            let rhs = if let Some(n) = arg {
                Some(number(ctx, b, n))
            } else if inputs.len() > 1 {
                Some(extend(ctx, b, args[1], inputs[1].elem))
            } else {
                None
            };
            let val = match kind {
                Map::Add => scalar!(ctx, b, AddFOp, a, rhs.unwrap()),
                Map::Sub => scalar!(ctx, b, SubFOp, a, rhs.unwrap()),
                Map::Mul => scalar!(ctx, b, MulFOp, a, rhs.unwrap()),
                Map::Div => scalar!(ctx, b, DivFOp, a, rhs.unwrap()),
                Map::Exp => scalar!(ctx, b, ExpOp, a),
                Map::Sqrt => scalar!(ctx, b, SqrtOp, a),
                Map::Log => scalar!(ctx, b, LogOp, a),
                Map::Pow => scalar!(ctx, b, PowFOp, a, rhs.unwrap()),
                Map::Identity => a,
            };
            Ok(vec![narrow(ctx, b, val, elem)])
        }),
    )
}

/// Keep comparison operands until a consumer needs the predicate. This lets
/// each consumer project the operands into its own broadcast domain and keeps
/// the i1 local to the scalar block.
struct Predicate<'a> {
    tensor: &'a TensorIr,
    kind: CmpFPredicate,
    inputs: [Binding; 2],
}

impl Predicate<'_> {
    fn select(
        &self,
        p: &mut LinalgIr,
        mask: &TensorIr,
        fill: f32,
        otherwise: Option<Binding>,
        shape: Vec<i64>,
        elem: ElementType,
    ) -> Option<Binding> {
        if mask.dtype != self.tensor.dtype || mask.shape != self.tensor.shape {
            return None;
        }
        let mut inputs = self.inputs.to_vec();
        inputs.extend(otherwise);
        broadcast_map(
            p,
            &inputs,
            shape,
            elem,
            Box::new(|ctx, b, a| {
                let pred = scalar!(ctx, b, CmpFOp, self.kind, a[0], a[1]);
                let value = number(ctx, b, fill);
                let yes = narrow(ctx, b, value, elem);
                let no = if inputs.len() == 3 {
                    a[2]
                } else {
                    let zero = number(ctx, b, 0.);
                    narrow(ctx, b, zero, elem)
                };
                Ok(vec![scalar!(ctx, b, SelectOp, pred, yes, no)])
            }),
        )
    }
}

fn reduce(p: &mut LinalgIr, kind: Reduction, axis: usize, x: &Binding) -> Option<Binding> {
    let mut x = cast(p, x, ElementType::F32)?;
    if !x.axes.contains(&axis) {
        let v = materialize(p, &x)?;
        x = Binding::full(v, x.shape, ElementType::F32);
    }
    let dims = x.physical();
    let local = x.axes.iter().position(|&a| a == axis)?;
    let init = match kind {
        Reduction::Max => f32::NEG_INFINITY,
        Reduction::Min => f32::INFINITY,
        Reduction::Prod => 1.,
        _ => 0.,
    };
    let v = p
        .reduce(
            &[x.v],
            &[init],
            local,
            &dims,
            Box::new(|ctx, b, a| {
                let out = match kind {
                    Reduction::Max => scalar!(ctx, b, MaximumFOp, a[0], a[1]),
                    Reduction::Min => scalar!(ctx, b, MinimumFOp, a[0], a[1]),
                    Reduction::Prod => scalar!(ctx, b, MulFOp, a[0], a[1]),
                    _ => scalar!(ctx, b, AddFOp, a[0], a[1]),
                };
                Ok(vec![out])
            }),
        )
        .ok()?[0];
    let mut result = x;
    result.v = v;
    result.axes.remove(local);
    result.shape[axis] = 1;
    if matches!(kind, Reduction::Mean) {
        let shape = result.shape.clone();
        let count = dims[local] as f32;
        let reduced_shape = result.physical();
        let v = generic(
            p,
            &[result.v],
            vec![dims_map(reduced_shape.len(), 0..reduced_shape.len())],
            &reduced_shape,
            ElementType::F32,
            Box::new(|ctx, b, a| {
                let n = number(ctx, b, count);
                Ok(vec![scalar!(ctx, b, DivFOp, a[0], n)])
            }),
        )?;
        result = Binding { v, shape, ..result };
    }
    Some(result)
}

fn softmax(p: &mut LinalgIr, x: &Binding, axis: usize) -> Option<Binding> {
    let m = reduce(p, Reduction::Max, axis, x)?;
    let m = cast(p, &m, x.elem)?;
    let diff = map(p, Map::Sub, None, &[x.clone(), m], x.shape.clone(), x.elem)?;
    let e = map(p, Map::Exp, None, &[diff], x.shape.clone(), x.elem)?;
    let s = reduce(p, Reduction::Sum, axis, &e)?;
    let s = cast(p, &s, x.elem)?;
    map(p, Map::Div, None, &[e, s], x.shape.clone(), x.elem)
}
// CubeCL InputScalar converts through f32 before rounding to either half type.
fn scalar_f32(v: &ScalarIr, dtype: DType) -> Option<f32> {
    let s = v.elem::<f64>() as f32;
    match dtype {
        DType::F32 => Some(s),
        DType::BF16 => Some(burn_std::bf16::from_f32(s).to_f32()),
        DType::F16 => Some(burn_std::f16::from_f32(s).to_f32()),
        _ => None,
    }
}
fn dims(t: &TensorIr) -> Option<Vec<i64>> {
    t.shape
        .iter()
        .copied()
        .map(|n| i64::try_from(n).ok().filter(|&n| n > 0))
        .collect()
}

/// Operands retain relative TensorIds. All tensor shapes and scalar literals in
/// this call have been resolved against the current Burn execution context.
pub(crate) fn translate(
    ops: &[OperationIr],
    inputs: &[TensorIr],
    output: &TensorIr,
) -> Option<LinalgIr> {
    let in_shapes = inputs.iter().map(dims).collect::<Option<Vec<_>>>()?;
    let sig = inputs
        .iter()
        .zip(&in_shapes)
        .map(|(t, s)| Some((s.as_slice(), element(t.dtype)?)))
        .collect::<Option<Vec<_>>>()?;
    let mut p = LinalgIr::new_signature(&sig, (&dims(output)?, element(output.dtype)?)).ok()?;
    let mut vals: FxHashMap<_, _> = inputs
        .iter()
        .zip(p.inputs())
        .zip(&in_shapes)
        .map(|((t, v), s)| (t.id, Binding::full(v, s.clone(), element(t.dtype).unwrap())))
        .collect();
    let mut predicates = FxHashMap::default();
    for op in ops {
        let out = op.outputs().next()?;
        let shapes = dims(out)?;
        let get = |t: &TensorIr| {
            let x = vals.get(&t.id)?;
            (x.shape == dims(t)? && element(t.dtype) == Some(x.elem)).then(|| x.clone())
        };
        let xs = || op.inputs().map(get).collect::<Option<Vec<_>>>();
        if vals.contains_key(&out.id) || predicates.contains_key(&out.id) {
            return None;
        }
        let src = decode(op, 1)?;
        if let Source::Compare(kind) = src {
            predicates.insert(
                out.id,
                Predicate {
                    tensor: out,
                    kind,
                    inputs: xs()?.try_into().ok()?,
                },
            );
            continue;
        }
        let elem = element(out.dtype)?;
        let val = match src {
            Source::Compare(_) => unreachable!(),
            Source::BoolFloat(mask) => predicates
                .get(&mask.id)?
                .select(&mut p, mask, 1., None, shapes, elem)?,
            Source::MaskFill(m) => predicates.get(&m.mask.id)?.select(
                &mut p,
                &m.mask,
                scalar_f32(&m.value, out.dtype)?,
                Some(get(&m.tensor)?),
                shapes,
                elem,
            )?,
            Source::Map(kind, scalar) => map(
                &mut p,
                kind,
                match scalar {
                    Some(x) => Some(scalar_f32(x, out.dtype)?),
                    None => None,
                },
                &xs()?,
                shapes,
                elem,
            )?,
            Source::Reduce(kind, axis) => {
                let x = reduce(&mut p, kind, axis, &xs()?[0])?;
                cast(&mut p, &x, elem)?
            }
            Source::Softmax(axis) => softmax(&mut p, &xs()?[0], axis)?,
            Source::UnitReshape => reshape_units(&mut p, &xs()?[0], shapes)?,
            Source::Expand => map(&mut p, Map::Identity, None, &xs()?, shapes, elem)?,
            Source::Permute(axes) => {
                let xs = xs()?;
                let x = &xs[0];
                let axes = x
                    .axes
                    .iter()
                    .map(|i| axes.iter().position(|d| d == i))
                    .collect::<Option<Vec<_>>>()?;
                let v = generic(
                    &mut p,
                    &[x.v],
                    vec![dims_map(shapes.len(), axes)],
                    &shapes,
                    elem,
                    Box::new(|_, _, a| Ok(vec![a[0]])),
                )?;
                Binding::full(v, shapes, elem)
            }
            Source::Matmul => {
                let xs = xs()?;
                let a = materialize(&mut p, &xs[0])?;
                let b = materialize(&mut p, &xs[1])?;
                Binding::full(contract(&mut p, a, b, false).ok()?, shapes, elem)
            }
            Source::Attention(scale) => {
                let xs = xs()?;
                let q = materialize(&mut p, &xs[0])?;
                let k = materialize(&mut p, &xs[1])?;
                let v = materialize(&mut p, &xs[2])?;
                let scale = match scale {
                    None => None,
                    Some(ScalarIr::Float(n)) => Some(*n),
                    _ => return None,
                };
                Binding::full(attention(&mut p, q, k, v, scale).ok()?, shapes, elem)
            }
        };
        vals.insert(out.id, val);
    }
    let x = vals.get(&output.id)?;
    if x.shape != dims(output)? || x.elem != element(output.dtype)? {
        return None;
    }
    let result = materialize(&mut p, x)?;
    p.finish(result).ok()?;
    Some(p)
}

#[cfg(test)]
pub(crate) fn softmax_example(rows: usize, cols: usize, axis: usize) -> LinalgIr {
    let shape = vec![rows as i64, cols as i64];
    let mut p = LinalgIr::new(&[&shape], &shape).unwrap();
    let x = Binding::full(p.inputs()[0], shape, ElementType::F32);
    let y = softmax(&mut p, &x, axis).unwrap();
    p.finish(y.v).unwrap();
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_binding_rounds_through_f32_for_half_storage() {
        for (dtype, midpoint, even) in [
            (DType::F16, 1. + 2f64.powi(-11), 1.),
            (DType::BF16, 257., 256.),
        ] {
            // One f64 ulp above the midpoint rounds back to the tie in f32.
            let value = f64::from_bits(midpoint.to_bits() + 1);
            assert_eq!(scalar_f32(&ScalarIr::Float(value), dtype), Some(even));
        }
    }
}
