//! Discover and rewrite coupled reductions in native Linalg IR.

use super::{LinalgIr, invalid, utils::dims_map};
use neptune_cas::{CoreExpr, FoldPlan, FoldProblem, VarRole, solve};
use pliron_linalg::{
    Result,
    attributes::IteratorType,
    ops::{FillOp, GenericOp, ReduceOp, YieldOp},
    pliron::{
        basic_block::BasicBlock,
        builtin::attributes::UnitAttr,
        context::{Context, Ptr},
        ident,
        linked_list::ContainsLinkedList,
        op::Op,
        operation::Operation,
        r#type::Typed,
        value::Value,
    },
    pliron_arith::{
        attributes::CmpFPredicate,
        ops::{AddFOp, CmpFOp, ConstantOp, DivFOp, MaximumFOp, MulFOp, SelectOp, SubFOp},
    },
    pliron_math::ops::ExpOp,
    pliron_mlir_builtin::{
        attributes::{AffineExpr, ScalarBitsAttr},
        types::{ElementType, tensor_parts},
    },
};
use pliron_tensor::ops::EmptyOp;
use rustc_hash::FxHashSet;

type Block = Ptr<BasicBlock>;
type OpPtr = Ptr<Operation>;

/// Rewrite reachable coupled reductions in place and verify the resulting function.
pub fn neptune_optimize(p: &mut LinalgIr) -> Result<()> {
    p.verify()?;
    let mut changed = false;
    loop {
        let mut applied = false;
        for candidate in reduction_candidates(p) {
            let reduction = match rewrite_online_sum(p, &candidate)? {
                Some(r) => Some(r),
                None => match rewrite_weighted_sum(p, &candidate)? {
                    Some(r) => Some(r),
                    None => rewrite_sums(p, &candidate)?,
                },
            };
            if reduction.is_some() {
                changed = true;
                remove_dead(p);
                applied = true;
                break; // Use-def edges changed; rediscover on the current function.
            }
        }
        if !applied {
            break;
        }
    }
    if changed {
        super::fuse_elementwise(p)?;
    }
    p.verify()
}

/// For Burn imports, offer the original two reductions with a reassociable positive
/// sum when their common sample comes from a materialized reduction. The caller
/// only selects this Linalg variant if the target keeps both folds and the
/// broadcast user in one group.
pub(crate) fn reassociate_materialized_sums(p: &mut LinalgIr) -> Result<usize> {
    use pliron_linalg::pliron_arith::attributes::FastMathFlags;
    p.verify()?;
    let ctx = &p.ctx;
    let mut changed = 0;
    for pair in reduction_candidates(p) {
        let Some(producer) = defining::<ReduceOp>(ctx, pair.producer) else {
            continue;
        };
        let mut values = producer.inputs(ctx);
        let mut seen = FxHashSet::default();
        let mut materialized = false;
        while let Some(v) = values.pop() {
            if !seen.insert(v) {
                continue;
            }
            if defining::<ReduceOp>(ctx, v).is_some() {
                materialized = true;
                break;
            }
            if let Some(op) = defining::<GenericOp>(ctx, v) {
                if op.iterator_types(ctx).contains(&IteratorType::Reduction) {
                    materialized = true;
                    break;
                }
                values.extend(op.inputs(ctx)?);
            }
        }
        if !materialized {
            continue;
        }
        let Some((source, _, _)) = exponential_repair(p, &pair) else {
            continue;
        };
        let (shape, _) = tensor_parts(ctx, source.sample.get_type(ctx)).expect("verified tensor");
        // Positive finite terms have no cancellation. Bound the discrepancy
        // of two FP32 sum trees by twice gamma_(n-1), below one part in 1000.
        let nu = shape[source.axis] as f64 * f64::from(f32::EPSILON) / 2.;
        if nu >= 1. || 2. * nu / (1. - nu) > 0.001 {
            continue;
        }
        let body = pair.consumer.body(ctx)?;
        let add = body
            .deref(ctx)
            .iter(ctx)
            .next()
            .and_then(|ptr| Operation::get_op::<AddFOp>(ptr, ctx))
            .expect("proved sum reducer");
        add.set_fastmath(ctx, FastMathFlags::REASSOC);
        changed += 1;
    }
    p.verify()?;
    Ok(changed)
}

/// Both fields are native IR objects. A producer may supply several distinct
/// results, and a consumer can depend on more than one producer.
struct Candidate {
    producer: Value,
    consumer: ReduceOp,
}

fn reduction_candidates(p: &LinalgIr) -> Vec<Candidate> {
    let ctx = &p.ctx;
    let mut work = vec![(None::<OpPtr>, p.output())];
    let mut seen = FxHashSet::default();
    let mut pairs = Vec::new();
    while let Some((consumer, value)) = work.pop() {
        if !seen.insert((consumer, value)) {
            continue;
        }
        let Some(op) = value.defining_op() else {
            continue;
        };
        if let Some(reduce) = Operation::get_op::<ReduceOp>(op, ctx) {
            if let Some(user) = consumer {
                pairs.push(Candidate {
                    producer: value,
                    consumer: Operation::get_op::<ReduceOp>(user, ctx).expect("queued reducer"),
                });
            }
            // A reduction is the nearest producer on this path. Its data inputs
            // start a new search with this reduction as the consumer.
            work.extend(reduce.inputs(ctx).into_iter().map(|v| (Some(op), v)));
            work.extend(reduce.inits(ctx).into_iter().map(|v| (None, v)));
        } else {
            work.extend(op.deref(ctx).operands().map(|v| (consumer, v)));
        }
    }
    pairs
}

macro_rules! scalar {
    ($c:ident, $b:ident, $op:ident, $($arg:expr),+ ) => {{
        let ptr = $op::new($c, $($arg),+).get_operation();
        ptr.insert_at_back($b, $c);
        ptr.deref($c).get_result(0)
    }};
}

fn constant(ctx: &mut Context, b: Block, value: f32) -> Value {
    let operation = ConstantOp::f32(ctx, value);
    let ptr = operation.get_operation();
    ptr.insert_at_back(b, ctx);
    ptr.deref(ctx).get_result(0)
}

fn fill_bits(ctx: &Context, value: Value) -> Option<u32> {
    let inputs = defining::<FillOp>(ctx, value)?.inputs(ctx);
    let [c] = inputs.as_slice() else { return None };
    scalar_bits(ctx, *c)
}

fn scalar_bits(ctx: &Context, value: Value) -> Option<u32> {
    let init = defining::<ConstantOp>(ctx, value)?.value(ctx)?;
    let a = init.downcast_ref::<ScalarBitsAttr>()?;
    if a.ty != ElementType::F32.native(ctx) || a.words.len() != 1 {
        return None;
    }
    u32::try_from(a.words[0]).ok()
}

fn matches_op<O: Op>(ctx: &Context, op: OpPtr, args: &[Value]) -> bool {
    Operation::is_op::<O>(op, ctx)
        && op.deref(ctx).attributes.0.is_empty()
        && op.deref(ctx).operands().eq(args.iter().copied())
}

fn reducer_input<O: Op>(ctx: &Context, v: Value, identity: f32, axis: i64) -> Option<Value> {
    let r = defining::<ReduceOp>(ctx, v)?;
    let [input] = r.inputs(ctx).try_into().ok()?;
    let [init] = r.inits(ctx).try_into().ok()?;
    if r.dimensions(ctx) != [axis] || fill_bits(ctx, init)? != identity.to_bits() {
        return None;
    }
    let block = r.body(ctx).ok()?;
    let args: Vec<_> = block.deref(ctx).arguments().collect();
    let [op, end] = block
        .deref(ctx)
        .iter(ctx)
        .collect::<Vec<_>>()
        .try_into()
        .ok()?;
    (matches_op::<O>(ctx, op, &args)
        && matches_op::<YieldOp>(ctx, end, &[op.deref(ctx).get_result(0)]))
    .then_some(input)
}

fn sum_fold(source: CoreExpr) -> FoldPlan {
    let left = CoreExpr::Role(VarRole::Left(0));
    let right = CoreExpr::Role(VarRole::Right(0));
    FoldPlan {
        singleton: vec![source],
        merge: vec![CoreExpr::Add(left.clone().into(), right.into())],
        finish: vec![left],
    }
}

fn pair_problem(first: FoldPlan, source: CoreExpr) -> FoldProblem {
    FoldProblem {
        folds: vec![first, sum_fold(source)],
        outputs: vec![
            CoreExpr::Role(VarRole::Producer(0, 0)),
            CoreExpr::Role(VarRole::Producer(1, 0)),
        ],
        domains: vec![],
    }
}

struct MaxSum {
    sample: Value,
    sum: Value,
    axis: usize,
    initial_max: f32,
}

/// Bind a sum contribution to its input sample and the maximum of that same
/// sample at the projected consumer coordinates. Preserve the source scalar tree.
fn max_sum_problem(p: &LinalgIr, pair: &Candidate) -> Option<(MaxSum, FoldProblem)> {
    let ctx = &p.ctx;
    let sum = pair.consumer.get_operation().deref(ctx).get_result(0);
    let [axis] = pair.consumer.dimensions(ctx).try_into().ok()?;
    let term = reducer_input::<AddFOp>(ctx, sum, 0.0, axis)?;
    let initial_max = f32::from_bits(fill_bits(
        ctx,
        *defining::<ReduceOp>(ctx, pair.producer)?
            .inits(ctx)
            .first()?,
    )?);
    // -MAX is a lower bound on every finite FP32 sample. With this seed,
    // an all-minus-infinity row has a finite maximum and zero exponential mass.
    if initial_max != f32::NEG_INFINITY && initial_max != f32::MIN {
        return None;
    }
    let sample = reducer_input::<MaximumFOp>(ctx, pair.producer, initial_max, axis)?;
    let (shape, dtype) = tensor_parts(ctx, sample.get_type(ctx))?;
    let axis = usize::try_from(axis).ok()?;
    if dtype != ElementType::F32
        || axis >= shape.len()
        || term.get_type(ctx) != sample.get_type(ctx)
    {
        return None;
    }
    let source = extract_scalar_expr(
        p,
        term,
        shape.len(),
        &[
            (sample, (0..shape.len()).collect(), VarRole::ElemInput(0)),
            (
                pair.producer,
                (0..shape.len()).filter(|&d| d != axis).collect(),
                VarRole::Producer(0, 0),
            ),
        ],
    )?;
    let left = CoreExpr::Role(VarRole::Left(0));
    let right = CoreExpr::Role(VarRole::Right(0));
    let maximum = FoldPlan {
        singleton: vec![CoreExpr::Role(VarRole::ElemInput(0))],
        merge: vec![CoreExpr::Max(left.clone().into(), right.into())],
        finish: vec![left],
    };
    let problem = pair_problem(maximum, source);
    Some((
        MaxSum {
            sample,
            sum,
            axis,
            initial_max,
        },
        problem,
    ))
}

/// Admit the online exponential sum only when its FP32 source and repair
/// have the evaluation order supported by this rewrite.
fn exponential_repair(p: &LinalgIr, pair: &Candidate) -> Option<(MaxSum, f32, ScalarRepair)> {
    let (reduction, problem) = max_sum_problem(p, pair)?;
    let plan = solve(&problem).ok()?;
    let exponential = CoreExpr::Exp(Box::new(CoreExpr::Sub(
        CoreExpr::Role(VarRole::ElemInput(0)).into(),
        CoreExpr::Role(VarRole::Producer(0, 0)).into(),
    )));
    // Small, positive binary scales keep singleton and row masses finite and
    // introduce no rounding on normal exponentials. Zero changes the behavior at infinity.
    let weight = match &problem.folds[1].singleton[0] {
        e if *e == exponential => 1.,
        CoreExpr::Mul(a, b) => {
            let c = if **a == exponential {
                b
            } else if **b == exponential {
                a
            } else {
                return None;
            };
            match c.as_ref() {
                CoreExpr::Lit(1, -1..=1) => c.literal_f64()? as f32,
                _ => return None,
            }
        }
        _ => return None,
    };
    // The masked-infinity specialization can implement only this precise
    // merge. In particular a ratio of separately exponentiated logits may overflow.
    use CoreExpr::{Add, Exp, Mul, Role, Sub};
    use VarRole::{Left, Right};
    let [maximum, Add(left, right)] = plan.merge.as_slice() else {
        return None;
    };
    if maximum != &problem.folds[0].merge[0] || plan.finish != [Role(Left(0)), Role(Left(1))] {
        return None;
    }
    let contribution = |center, mass| {
        Mul(
            Role(mass).into(),
            Exp(Sub(Role(center).into(), maximum.clone().into()).into()).into(),
        )
    };
    if **left != contribution(Left(0), Left(1)) || **right != contribution(Right(0), Right(1)) {
        return None;
    }
    let h = ScalarRepair::compile(left, &[Left(1), Left(0), Right(0)])?;
    Some((reduction, weight, h))
}

/// The returned reducer is certified for parallel merging under FP32 reassociation.
/// Its operand bindings, initialization and arithmetic remain in the function.
fn rewrite_online_sum(p: &mut LinalgIr, pair: &Candidate) -> Result<Option<ReduceOp>> {
    let maximum = pair.producer;
    let Some((
        MaxSum {
            sample,
            sum,
            axis,
            initial_max,
        },
        weight,
        repair,
    )) = exponential_repair(p, pair)
    else {
        return Ok(None);
    };
    let old_ops: FxHashSet<_> = p.block.deref(&p.ctx).iter(&p.ctx).collect();
    let (shape, dtype) = tensor_parts(&p.ctx, sample.get_type(&p.ctx))
        .ok_or_else(|| invalid("expected ranked tensor"))?;
    debug_assert_eq!(dtype, ElementType::F32);
    let finite_floor = initial_max == f32::MIN;
    let lift = p.generic(
        &[sample],
        vec![dims_map(shape.len(), 0..shape.len())],
        &shape,
        2,
        Box::new(|ctx, b, a| {
            let zero = constant(ctx, b, 0.0);
            let singleton = constant(ctx, b, weight);
            let ninf = constant(ctx, b, f32::NEG_INFINITY);
            let pinf = constant(ctx, b, f32::INFINITY);
            let nan = constant(ctx, b, f32::NAN);
            let valid = scalar!(ctx, b, CmpFOp, CmpFPredicate::Olt, a[0], pinf);
            let poison = scalar!(ctx, b, SelectOp, valid, singleton, nan);
            let masked = scalar!(ctx, b, CmpFOp, CmpFPredicate::Oeq, a[0], ninf);
            let mass = scalar!(ctx, b, SelectOp, masked, zero, poison);
            let local_max = if finite_floor {
                let floor = constant(ctx, b, initial_max);
                scalar!(ctx, b, MaximumFOp, a[0], floor)
            } else {
                a[0]
            };
            Ok(vec![local_max, mass])
        }),
    )?;
    let bits = p.reduce(
        &lift,
        &[initial_max, 0.],
        axis,
        &shape,
        Box::new(|ctx, b, a| {
            // ReduceOp supplies all input elements first, then all accumulators.
            let [right_m, right_s, left_m, left_s]: [Value; 4] =
                a.try_into().expect("two state components");
            let m = scalar!(ctx, b, MaximumFOp, left_m, right_m);
            // At the same maximum the repair is the identity. In particular
            // an empty -inf state must not evaluate (-inf)-(-inf) as its mass.
            let adjust = |ctx: &mut Context, old_s, old_m, other_m| {
                let corrected = repair.emit(ctx, b, &[old_s, old_m, other_m]);
                let same = scalar!(ctx, b, CmpFOp, CmpFPredicate::Oeq, old_m, m);
                scalar!(ctx, b, SelectOp, same, old_s, corrected)
            };
            let l = adjust(ctx, left_s, left_m, right_m);
            let r = adjust(ctx, right_s, right_m, left_m);
            let raw = scalar!(ctx, b, AddFOp, l, r);
            if finite_floor {
                return Ok(vec![m, raw]);
            }
            let zero = constant(ctx, b, 0.);
            let ninf = constant(ctx, b, f32::NEG_INFINITY);
            let empty = scalar!(ctx, b, CmpFOp, CmpFPredicate::Oeq, m, ninf);
            let s = scalar!(ctx, b, SelectOp, empty, zero, raw);
            Ok(vec![m, s])
        }),
    )?;
    // An empty/all-minus-infinity block has zero merge mass. The source
    // expression exp(-inf - -inf) yields NaN for an entire such row. Restore
    // that visible sum even for callers other than normalized division.
    let mut state_shape = shape.clone();
    state_shape.remove(axis);
    let state_map = dims_map(state_shape.len(), 0..state_shape.len());
    let visible_sum = if finite_floor {
        bits[1]
    } else {
        p.generic(
            &bits,
            vec![state_map.clone(), state_map],
            &state_shape,
            1,
            Box::new(|ctx, b, a| {
                let ninf = constant(ctx, b, f32::NEG_INFINITY);
                let nan = constant(ctx, b, f32::NAN);
                let empty = scalar!(ctx, b, CmpFOp, CmpFPredicate::Oeq, a[0], ninf);
                Ok(vec![scalar!(ctx, b, SelectOp, empty, nan, a[1])])
            }),
        )?[0]
    };

    // Both original state values can have multiple users. Keep the entire
    // original epilogue and splice the replacement before its first use.
    let first = maximum.defining_op().expect("matched maximum");
    let inserted: Vec<_> = p
        .block
        .deref(&p.ctx)
        .iter(&p.ctx)
        .filter(|op| !old_ops.contains(op))
        .collect();
    for op in inserted {
        op.unlink(&p.ctx);
        op.insert_before(&p.ctx, first);
    }
    maximum.replace_all_uses_with(&p.ctx, &bits[0]);
    sum.replace_all_uses_with(&p.ctx, &visible_sum);
    let reduction = defining::<ReduceOp>(&p.ctx, bits[0]).expect("constructed reducer");

    Ok(Some(reduction))
}

/// All represented numbers are multiples of 2^step with an integer coefficient
/// bounded by units. The checks keep every nonzero intermediate normal and exact in f32.
#[derive(Clone, Copy)]
struct Grid {
    units: u64,
    step: i32,
}

impl Grid {
    fn exact(units: u64, step: i32) -> Option<Self> {
        (units <= 1 << 24 && (-126..=103).contains(&step)).then_some(Self { units, step })
    }

    fn scale(self, n: u64) -> Option<Self> {
        Self::exact(self.units.checked_mul(n)?, self.step)
    }

    fn add(self, rhs: Self) -> Option<Self> {
        if self.units == 0 {
            return Some(rhs);
        }
        if rhs.units == 0 {
            return Some(self);
        }
        let step = self.step.min(rhs.step);
        let units = |g: Self| {
            g.units
                .checked_mul(1u64.checked_shl((g.step - step) as u32)?)
        };
        Self::exact(units(self)?.checked_add(units(rhs)?)?, step)
    }

    fn mul(self, rhs: Self) -> Option<Self> {
        if self.units == 0 {
            return Some(self);
        }
        if rhs.units == 0 {
            return Some(rhs);
        }
        Self::exact(self.units * rhs.units, self.step + rhs.step)
    }
}

/// Recognize a splat or a parallel map selecting between two exact literals.
/// A predicate may depend on arbitrary data, including NaNs.
fn choices(ctx: &Context, v: Value) -> Option<(Grid, u64)> {
    let bits = if let Some(bits) = fill_bits(ctx, v) {
        [bits, bits]
    } else {
        let op = defining::<GenericOp>(ctx, v)?;
        let dims = tensor_parts(ctx, v.get_type(ctx))?.0.len();
        if op.get_operation().deref(ctx).results().ne([v])
            || op.iterator_types(ctx) != vec![IteratorType::Parallel; dims]
            || op.indexing_maps(ctx).last()? != &dims_map(dims, 0..dims)
        {
            return None;
        }
        let body = op.body(ctx).ok()?;
        let end = body.deref(ctx).get_terminator(ctx)?;
        let val = end.deref(ctx).get_operand(0);
        if let Some(bits) = scalar_bits(ctx, val) {
            [bits, bits]
        } else {
            let sel = defining::<SelectOp>(ctx, val)?.get_operation();
            let [_, a, b]: [Value; 3] = sel
                .deref(ctx)
                .operands()
                .collect::<Vec<_>>()
                .try_into()
                .ok()?;
            [scalar_bits(ctx, a)?, scalar_bits(ctx, b)?]
        }
    };
    let decode = |bits| match CoreExpr::from_f64(f64::from(f32::from_bits(bits)))? {
        CoreExpr::Lit(m, e) if bits != (-0.0f32).to_bits() => Some((m, e)),
        _ => None,
    };
    let (a, ea) = decode(bits[0])?;
    let (b, eb) = decode(bits[1])?;
    let step = match (a, b) {
        (0, _) => eb,
        (_, 0) => ea,
        _ => ea.min(eb),
    };
    let align = |m: i64, e: i32| {
        if m == 0 {
            Some(0)
        } else {
            m.checked_mul(
                1i64.checked_shl(u32::try_from(e - step).ok()?)?
                    .checked_abs()?,
            )
        }
    };
    let a = align(a, ea)?;
    let b = align(b, eb)?;
    let grid = Grid::exact(a.unsigned_abs().max(b.unsigned_abs()), step)?;
    Some((grid, a.abs_diff(b)))
}

/// All possible block lengths, including intermediate merges, must fit the f32 slot.
fn exact_block_count(n: u64) -> bool {
    (1..=1 << f32::MANTISSA_DIGITS).contains(&n)
}

/// Track the actual operations in the source and in the checked translation.
/// A full sum of n values from {a,b} is n*a + k*(b-a). For division by a
/// literal, the odd part must divide both the endpoint and the spacing.
fn exact_expr(e: &CoreExpr, roles: &[(VarRole, Grid)], spacing: u64) -> Option<Grid> {
    use CoreExpr::*;
    let bound = |e| exact_expr(e, roles, spacing);
    match e {
        Role(role) => roles.iter().find(|(r, _)| r == role).map(|(_, g)| *g),
        Lit(m, e) => Grid::exact(m.unsigned_abs(), *e),
        Neg(v) => bound(v),
        Add(a, b) | Sub(a, b) => bound(a)?.add(bound(b)?),
        Mul(a, b) => bound(a)?.mul(bound(b)?),
        Div(a, b) if matches!(**a, Role(VarRole::Producer(0, 0) | VarRole::Left(0))) => {
            let Lit(m, e) = **b else { return None };
            let odd = m.unsigned_abs();
            let sum = bound(a)?;
            if !(b.literal_f64()? as f32).is_normal()
                || sum.units % odd != 0
                || (sum.units != 0 && spacing % odd != 0)
            {
                return None;
            }
            Grid::exact(sum.units / odd, sum.step.checked_sub(e)?)
        }
        _ => None,
    }
}

struct WeightedSum {
    x: Value,
    q: Value,
    total_q: Option<Value>,
    shape: Vec<i64>,
    axis: usize,
    readout: ScalarRepair,
}

fn match_weighted_sum(p: &LinalgIr, pair: &Candidate) -> Option<WeightedSum> {
    let ctx = &p.ctx;
    let [axis] = pair.consumer.dimensions(ctx).try_into().ok()?;
    let sum = pair.consumer.get_operation().deref(ctx).get_result(0);
    let term = reducer_input::<AddFOp>(ctx, sum, 0., axis)?;
    let x = reducer_input::<AddFOp>(ctx, pair.producer, 0., axis)?;
    let (shape, dtype) = tensor_parts(ctx, x.get_type(ctx))?;
    let axis = usize::try_from(axis).ok()?;
    let n = u64::try_from(*shape.get(axis)?).ok()?;
    if dtype != ElementType::F32 || term.get_type(ctx) != x.get_type(ctx) {
        return None;
    }
    let rank = shape.len();
    let id: Vec<_> = (0..rank).collect();
    let row: Vec<_> = (0..rank).filter(|&i| i != axis).collect();
    if !exact_block_count(n) {
        return None;
    }
    let (sample_grid, spacing) = choices(ctx, x)?;
    let total_x = sample_grid.scale(n)?;
    let zero = Grid::exact(0, 0)?;
    let producer = VarRole::Producer(0, 0);
    let sample = VarRole::ElemInput(0);
    let weight = VarRole::ElemInput(1);
    // Bind the actual Sum result. The extractor follows any intervening Generic
    // operations, retaining their original arithmetic and indexing maps.
    let mut work = vec![term];
    let mut seen = FxHashSet::default();
    let (q, source, raw, total_weight) = loop {
        let v = work.pop()?;
        if v == x || v == pair.producer || !seen.insert(v) {
            continue;
        }
        if seen.len() > 256 {
            return None;
        }
        if let Some(generic) = defining::<GenericOp>(ctx, v) {
            work.extend(generic.inputs(ctx).ok()?);
        }
        if v.get_type(ctx) != x.get_type(ctx) {
            continue;
        }
        let Some((q_grid, _)) = choices(ctx, v) else {
            continue;
        };
        let Some(source) = extract_scalar_expr(
            p,
            term,
            rank,
            &[
                (x, id.clone(), sample),
                (v, id.clone(), weight),
                (pair.producer, row.clone(), producer),
            ],
        ) else {
            continue;
        };
        let CoreExpr::Mul(a, b) = &source else {
            continue;
        };
        let centered = if **a == CoreExpr::Role(weight) {
            b
        } else if **b == CoreExpr::Role(weight) {
            a
        } else {
            continue;
        };
        let CoreExpr::Sub(value, shift) = centered.as_ref() else {
            continue;
        };
        if **value != CoreExpr::Role(sample) {
            continue;
        }
        // At target S'=0 the source must reduce to q*x. Check both the
        // original source and this zero-shift sum for exact FP32 evaluation.
        if exact_expr(shift, &[(producer, zero)], spacing)?.units != 0 {
            continue;
        }
        let center = exact_expr(shift, &[(producer, total_x)], spacing)?;
        sample_grid.add(center)?.mul(q_grid)?.scale(n)?;
        break (
            v,
            source,
            sample_grid.mul(q_grid)?.scale(n)?,
            q_grid.scale(n)?,
        );
    };
    let total_q = p
        .block
        .deref(ctx)
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<ReduceOp>(op, ctx))
        .flat_map(|r| r.get_operation().deref(ctx).results().collect::<Vec<_>>())
        .find(|&v| reducer_input::<AddFOp>(ctx, v, 0., axis as i64) == Some(q));
    // Reuse the checked fold's row features. Physical totals are in [x,q,x*q]
    // order, even when the algebraic expansion places the product first.
    use CoreExpr::{Add, Mul, Role};
    use VarRole::{Left, Right};
    let plan = solve(&pair_problem(sum_fold(Role(sample)), source)).ok()?;
    let [x0, a, b] = plan.singleton.as_slice() else {
        return None;
    };
    let [first, readout] = plan.finish.as_slice() else {
        return None;
    };
    if *x0 != Role(sample)
        || *first != Role(Left(0))
        || !plan.merge.iter().enumerate().all(|(i, e)| {
            let k = i as u16;
            *e == Add(Role(Left(k)).into(), Role(Right(k)).into())
        })
    {
        return None;
    }
    let (q_idx, raw_idx, product) = if *a == Role(weight) {
        (1, 2, b)
    } else if *b == Role(weight) {
        (2, 1, a)
    } else {
        return None;
    };
    let Mul(v, w) = product else { return None };
    if !((**v == Role(sample) && **w == Role(weight))
        || (**w == Role(sample) && **v == Role(weight)))
    {
        return None;
    }
    let roles = [Left(0), Left(q_idx), Left(raw_idx)];
    let bounds = roles
        .into_iter()
        .zip([total_x, total_weight, raw])
        .collect::<Vec<_>>();
    exact_expr(readout, &bounds, spacing)?;
    Some(WeightedSum {
        x,
        q,
        total_q,
        shape,
        axis,
        readout: ScalarRepair::compile(readout, &roles)?,
    })
}

/// Reduce the weighted terms at center zero, then recenter their sum once.
fn rewrite_weighted_sum(p: &mut LinalgIr, pair: &Candidate) -> Result<Option<ReduceOp>> {
    let Some(w) = match_weighted_sum(p, pair) else {
        return Ok(None);
    };
    let rank = w.shape.len();
    let id = dims_map(rank, 0..rank);
    let old_ops: Vec<_> = p.block.deref(&p.ctx).iter(&p.ctx).collect();
    // Insert just after both operands. In particular q may be defined after
    // the original mean or may itself depend on that mean.
    let pos = old_ops
        .iter()
        .rposition(|op| [w.x.defining_op(), w.q.defining_op()].contains(&Some(*op)))
        .map_or(0, |i| i + 1);
    let anchor = old_ops[pos];
    let raw = p.generic(
        &[w.x, w.q],
        vec![id; 2],
        &w.shape,
        1,
        Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, MulFOp, a[1], a[0])])),
    )?[0];
    let totals = p.reduce(
        &[w.x, w.q, raw],
        &[0.; 3],
        w.axis,
        &w.shape,
        Box::new(|ctx, b, a| {
            Ok((0..3)
                .map(|i| scalar!(ctx, b, AddFOp, a[i], a[i + 3]))
                .collect())
        }),
    )?;
    let mut row = w.shape;
    row.remove(w.axis);
    let row_map = dims_map(rank - 1, 0..rank - 1);
    let output = p.generic(
        &totals,
        vec![row_map; 3],
        &row,
        1,
        Box::new(|ctx, b, a| {
            let zero = constant(ctx, b, 0.);
            let u = w.readout.emit(ctx, b, &a[..3]);
            // Original sum starts at +0, including when every product is -0.
            Ok(vec![scalar!(ctx, b, AddFOp, zero, u)])
        }),
    )?[0];
    let original: FxHashSet<_> = old_ops.iter().copied().collect();
    let inserted: Vec<_> = p
        .block
        .deref(&p.ctx)
        .iter(&p.ctx)
        .filter(|op| !original.contains(op))
        .collect();
    for op in inserted {
        op.unlink(&p.ctx);
        op.insert_before(&p.ctx, anchor);
    }
    let sum = pair.consumer.get_operation().deref(&p.ctx).get_result(0);
    sum.replace_all_uses_with(&p.ctx, &output);
    // A shared epilogue of S can precede q. Move those users behind the
    // combined reduction unless q itself needs S, in which case retain its inputs.
    let mut users = FxHashSet::default();
    for &op in &old_ops[..pos] {
        if op
            .deref(&p.ctx)
            .operands()
            .any(|v| v == pair.producer || v.defining_op().is_some_and(|def| users.contains(&def)))
        {
            users.insert(op);
        }
    }
    if w.q.defining_op().is_some_and(|op| users.contains(&op)) {
        users.clear();
    }
    for (i, &op) in old_ops.iter().enumerate() {
        if i < pos {
            if !users.contains(&op) {
                continue;
            }
            op.unlink(&p.ctx);
            op.insert_before(&p.ctx, anchor);
        }
        let operands: Vec<_> = op.deref(&p.ctx).operands().collect();
        for (i, v) in operands.into_iter().enumerate() {
            if v == pair.producer {
                Operation::replace_operand(op, &p.ctx, i, totals[0]);
            } else if Some(v) == w.total_q {
                Operation::replace_operand(op, &p.ctx, i, totals[1]);
            }
        }
    }
    Ok(defining::<ReduceOp>(&p.ctx, totals[0]))
}

/// Linalg expressions for initializing, merging and reading out a checked fold.
struct FoldBody {
    singleton: Vec<ScalarRepair>,
    merge: Vec<ScalarRepair>,
    finish: Vec<ScalarRepair>,
}

impl FoldBody {
    /// Validate every tree and its phase-specific bindings before mutating SSA.
    fn compile(plan: &FoldPlan, inputs: usize) -> Option<Self> {
        use VarRole::*;
        let slots = u16::try_from(plan.singleton.len()).ok()?;
        if slots == 0 || plan.merge.len() != usize::from(slots) || plan.finish.is_empty() {
            return None;
        }
        let compile = |trees: &[CoreExpr], roles: &[VarRole]| {
            trees
                .iter()
                .map(|e| ScalarRepair::compile(e, roles))
                .collect::<Option<Vec<_>>>()
        };
        let samples = (0..u16::try_from(inputs).ok()?)
            .map(ElemInput)
            .collect::<Vec<_>>();
        let mut roles = (0..slots).map(Left).chain([LeftCount]).collect::<Vec<_>>();
        let finish = compile(&plan.finish, &roles)?;
        roles.extend((0..slots).map(Right).chain([RightCount]));
        Some(Self {
            singleton: compile(&plan.singleton, &samples)?,
            merge: compile(&plan.merge, &roles)?,
            finish,
        })
    }

    /// The solver defines merge only on nonempty blocks. The extra physical
    /// slot tracks their sizes. An empty side returns the other side verbatim.
    fn combine(&self, ctx: &mut Context, b: Block, args: &[Value]) -> Vec<Value> {
        let n = self.merge.len();
        // Linalg supplies input elements first and the running accumulator last.
        let (right, left) = args.split_at(n + 1);
        let zero = constant(ctx, b, 0.);
        let one = constant(ctx, b, 1.);
        let empty_l = scalar!(ctx, b, CmpFOp, CmpFPredicate::Oeq, left[n], zero);
        let empty_r = scalar!(ctx, b, CmpFOp, CmpFPredicate::Oeq, right[n], zero);
        // Select is eager. Supply nonzero counts and avoid subtracting an
        // arbitrarily large center from a fabricated zero on the first sample.
        let mut bindings = Vec::with_capacity(args.len());
        for (a, other, empty) in [(left, right, empty_l), (right, left, empty_r)] {
            for i in 0..n {
                bindings.push(scalar!(ctx, b, SelectOp, empty, other[i], a[i]));
            }
            bindings.push(scalar!(ctx, b, SelectOp, empty, one, a[n]));
        }
        let mut state = Vec::with_capacity(n + 1);
        for (i, expr) in self.merge.iter().enumerate() {
            let merged = expr.emit(ctx, b, &bindings);
            let keep_left = scalar!(ctx, b, SelectOp, empty_r, left[i], merged);
            state.push(scalar!(ctx, b, SelectOp, empty_l, right[i], keep_left));
        }
        state.push(scalar!(ctx, b, AddFOp, left[n], right[n]));
        state
    }

    fn emit(
        &self,
        p: &mut LinalgIr,
        inputs: &[Value],
        shape: &[i64],
        axis: usize,
    ) -> Result<(ReduceOp, Vec<Value>)> {
        let width = self.singleton.len() + 1;
        let lifted = p.generic(
            inputs,
            vec![dims_map(shape.len(), 0..shape.len()); inputs.len()],
            shape,
            width,
            Box::new(|ctx, b, args| {
                let mut state = self
                    .singleton
                    .iter()
                    .map(|e| e.emit(ctx, b, &args[..inputs.len()]))
                    .collect::<Vec<_>>();
                state.push(constant(ctx, b, 1.));
                Ok(state)
            }),
        )?;
        let state = p.reduce(
            &lifted,
            &vec![0.; width],
            axis,
            shape,
            Box::new(|ctx, b, args| Ok(self.combine(ctx, b, &args))),
        )?;
        // Keep the singleton and associative merge regions distinct until
        // dispatch. Ordinary Linalg reductions still execute in source order.
        let reduction = defining::<ReduceOp>(&p.ctx, state[0]).expect("constructed fold");
        reduction
            .get_operation()
            .deref_mut(&p.ctx)
            .attributes
            .set(ident!("neptune_block_merge"), UnitAttr);
        let mut row = shape.to_vec();
        row.remove(axis);
        let output = p.generic(
            &state,
            vec![dims_map(row.len(), 0..row.len()); width],
            &row,
            self.finish.len(),
            Box::new(|ctx, b, args| {
                Ok(self
                    .finish
                    .iter()
                    .map(|e| e.emit(ctx, b, &args[..width]))
                    .collect())
            }),
        )?;
        Ok((reduction, output))
    }
}

/// Import two ordinary sums. The producer's SSA use stays a producer reference,
/// including inside arithmetic with constants unrelated to the axis extent.
fn import_sums(
    p: &LinalgIr,
    pair: &Candidate,
) -> Option<(Value, Value, Vec<i64>, usize, FoldBody)> {
    let ctx = &p.ctx;
    let [axis] = pair.consumer.dimensions(ctx).try_into().ok()?;
    let result = pair.consumer.get_operation().deref(ctx).get_result(0);
    let term = reducer_input::<AddFOp>(ctx, result, 0., axis)?;
    let sample = reducer_input::<AddFOp>(ctx, pair.producer, 0., axis)?;
    let (shape, dtype) = tensor_parts(ctx, sample.get_type(ctx))?;
    let axis = usize::try_from(axis).ok()?;
    if dtype != ElementType::F32
        || term.get_type(ctx) != sample.get_type(ctx)
        || !exact_block_count(u64::try_from(*shape.get(axis)?).ok()?)
    {
        return None;
    }
    let input = VarRole::ElemInput(0);
    let producer = VarRole::Producer(0, 0);
    let source = extract_scalar_expr(
        p,
        term,
        shape.len(),
        &[
            (sample, (0..shape.len()).collect(), input),
            (
                pair.producer,
                (0..shape.len()).filter(|&i| i != axis).collect(),
                producer,
            ),
        ],
    )?;
    let problem = pair_problem(sum_fold(CoreExpr::Role(input)), source);
    let plan = solve(&problem).ok()?;
    if plan.finish.len() != problem.outputs.len() {
        return None;
    }
    Some((sample, result, shape, axis, FoldBody::compile(&plan, 1)?))
}

fn rewrite_sums(p: &mut LinalgIr, pair: &Candidate) -> Result<Option<ReduceOp>> {
    let Some((sample, result, shape, axis, fold)) = import_sums(p, pair) else {
        return Ok(None);
    };
    let first = pair.producer.defining_op().expect("matched sum");
    let old: FxHashSet<_> = p.block.deref(&p.ctx).iter(&p.ctx).collect();
    let (reduction, outputs) = fold.emit(p, &[sample], &shape, axis)?;
    let inserted: Vec<_> = p
        .block
        .deref(&p.ctx)
        .iter(&p.ctx)
        .filter(|op| !old.contains(op))
        .collect();
    for op in inserted {
        op.unlink(&p.ctx);
        op.insert_before(&p.ctx, first);
    }
    // Replacing both results also handles shared epilogues. The tuple reducer
    // cannot be reimported as a single-input sum on the next optimization pass.
    pair.producer.replace_all_uses_with(&p.ctx, &outputs[0]);
    result.replace_all_uses_with(&p.ctx, &outputs[1]);
    Ok(Some(reduction))
}

/// A tensor SSA value bound to a solver role at these consumer coordinates.
type Leaf = (Value, Vec<usize>, VarRole);

/// Extract a scalar repair expression from Linalg SSA.
fn extract_scalar_expr(
    p: &LinalgIr,
    root: Value,
    rank: usize,
    leaves: &[Leaf],
) -> Option<CoreExpr> {
    // The wire format also bounds source size. Bound traversal before allocating a tree
    // from a shared SSA graph (repeated uses can otherwise expand exponentially).
    let mut extractor = Extractor {
        ctx: &p.ctx,
        leaves,
        remaining: 256,
    };
    extractor.tensor(root, &(0..rank).collect::<Vec<_>>())
}

struct Extractor<'a> {
    ctx: &'a Context,
    leaves: &'a [Leaf],
    remaining: usize,
}
impl Extractor<'_> {
    fn tensor(&mut self, v: Value, axes: &[usize]) -> Option<CoreExpr> {
        self.remaining = self.remaining.checked_sub(1)?;
        if let Some((_, _, role)) = self
            .leaves
            .iter()
            .find(|(value, at, _)| *value == v && at == axes)
        {
            return Some(CoreExpr::Role(*role));
        }
        let ctx = self.ctx;
        let op = defining::<GenericOp>(ctx, v)?;
        let inputs = op.inputs(ctx).ok()?;
        let maps = op.indexing_maps(ctx);
        let block = op.body(ctx).ok()?;
        if op.get_operation().deref(ctx).results().ne([v])
            || op.iterator_types(ctx) != vec![IteratorType::Parallel; axes.len()]
            || maps.len() != inputs.len() + 1
            || maps.last()? != &dims_map(axes.len(), 0..axes.len())
            || block
                .deref(ctx)
                .arguments()
                .skip(inputs.len())
                .any(|x| x.is_used(ctx))
        {
            return None;
        }
        let mut bindings = Vec::with_capacity(inputs.len());
        for (src, map) in inputs.into_iter().zip(maps) {
            if map.dimensions != axes.len() || map.symbols != 0 {
                return None;
            }
            let at = map
                .results
                .iter()
                .map(|e| {
                    (0..axes.len())
                        .find(|&i| *e == AffineExpr::dimension(i))
                        .map(|i| axes[i])
                })
                .collect::<Option<_>>()?;
            bindings.push((src, at));
        }
        let term = block.deref(ctx).get_terminator(ctx)?;
        if !Operation::is_op::<YieldOp>(term, ctx) || term.deref(ctx).get_num_operands() != 1 {
            return None;
        }
        if !block.deref(ctx).iter(ctx).all(|op| {
            op == term
                || Operation::is_op::<ConstantOp>(op, ctx)
                || (Operation::is_op::<CmpFOp>(op, ctx) && op.deref(ctx).attributes.0.len() == 1)
                || (op.deref(ctx).attributes.0.is_empty()
                    && (Operation::is_op::<AddFOp>(op, ctx)
                        || Operation::is_op::<SubFOp>(op, ctx)
                        || Operation::is_op::<MulFOp>(op, ctx)
                        || Operation::is_op::<DivFOp>(op, ctx)
                        || Operation::is_op::<MaximumFOp>(op, ctx)
                        || Operation::is_op::<SelectOp>(op, ctx)
                        || Operation::is_op::<ExpOp>(op, ctx)))
        }) {
            return None;
        }
        let root = term.deref(ctx).get_operand(0);
        self.scalar(root, block, &bindings)
    }

    fn scalar(
        &mut self,
        v: Value,
        block: Block,
        inputs: &[(Value, Vec<usize>)],
    ) -> Option<CoreExpr> {
        self.remaining = self.remaining.checked_sub(1)?;
        let ctx = self.ctx;
        if let Some(cmp) = defining::<CmpFOp>(ctx, v) {
            let op = cmp.get_operation().deref(ctx);
            // The predicate is the only permitted attribute. Fast-math flags
            // could change the interpretation of unordered inputs.
            if op.get_parent_block() != Some(block) || op.attributes.0.len() != 1 {
                return None;
            }
            let a = self.scalar(cmp.lhs(ctx), block, inputs)?.into();
            let b = self.scalar(cmp.rhs(ctx), block, inputs)?.into();
            return match cmp.predicate(ctx)? {
                CmpFPredicate::Olt => Some(CoreExpr::Lt(a, b)),
                CmpFPredicate::Ole => Some(CoreExpr::Le(a, b)),
                _ => None,
            };
        }
        if v.get_type(ctx) != ElementType::F32.native(ctx) {
            return None;
        }
        if let Some(i) = block.deref(ctx).arguments().position(|arg| arg == v) {
            let (tensor, axes) = inputs.get(i)?;
            return self.tensor(*tensor, axes);
        }
        if let Some(bits) = scalar_bits(ctx, v) {
            // The exact arithmetic language has a single zero. Keep a signed-zero
            // literal, NaN or infinity in its original SSA whenever it occurs.
            return (bits != (-0.0f32).to_bits())
                .then(|| CoreExpr::from_f64(f64::from(f32::from_bits(bits))))?;
        }
        let ptr = v.defining_op()?;
        let op = ptr.deref(ctx);
        if op.get_parent_block() != Some(block) || !op.attributes.0.is_empty() {
            return None;
        }
        let args: Vec<_> = op.operands().collect();
        let expr = match *args.as_slice() {
            [pred, yes, no] if Operation::is_op::<SelectOp>(ptr, ctx) => CoreExpr::Select(
                self.scalar(pred, block, inputs)?.into(),
                self.scalar(yes, block, inputs)?.into(),
                self.scalar(no, block, inputs)?.into(),
            ),
            [a] if Operation::is_op::<ExpOp>(ptr, ctx) => {
                CoreExpr::Exp(self.scalar(a, block, inputs)?.into())
            }
            [a, b] => {
                let a = self.scalar(a, block, inputs)?.into();
                let b = self.scalar(b, block, inputs)?.into();
                if Operation::is_op::<AddFOp>(ptr, ctx) {
                    CoreExpr::Add(a, b)
                } else if Operation::is_op::<SubFOp>(ptr, ctx) {
                    CoreExpr::Sub(a, b)
                } else if Operation::is_op::<MulFOp>(ptr, ctx) {
                    CoreExpr::Mul(a, b)
                } else if Operation::is_op::<DivFOp>(ptr, ctx) {
                    CoreExpr::Div(a, b)
                } else if Operation::is_op::<MaximumFOp>(ptr, ctx) {
                    CoreExpr::Max(a, b)
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        Some(expr)
    }
}

/// Check role scope, literal precision and supported operations before touching tensor SSA.
struct ScalarRepair {
    expr: CoreExpr,
    roles: Vec<VarRole>,
}

impl ScalarRepair {
    fn compile(expr: &CoreExpr, roles: &[VarRole]) -> Option<Self> {
        fn supported(e: &CoreExpr, roles: &[VarRole]) -> bool {
            use CoreExpr::*;
            match e {
                Role(r) => roles.contains(r),
                Lit(..) => e.literal_f64().is_some_and(|n| {
                    f64::from(n as f32) == n && (n == 0. || (n as f32).is_normal())
                }),
                Neg(a) | Exp(a) | Recip(a) => supported(a, roles),
                Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b) | Max(a, b) => {
                    supported(a, roles) && supported(b, roles)
                }
                _ => false,
            }
        }
        supported(expr, roles).then(|| Self {
            expr: expr.clone(),
            roles: roles.to_vec(),
        })
    }

    fn emit(&self, ctx: &mut Context, block: Block, bindings: &[Value]) -> Value {
        assert_eq!(bindings.len(), self.roles.len());
        self.emit_expr(&self.expr, ctx, block, bindings)
    }

    fn emit_expr(&self, e: &CoreExpr, ctx: &mut Context, b: Block, vs: &[Value]) -> Value {
        use CoreExpr::*;
        macro_rules! binary {
            ($op:ident,$a:expr,$z:expr) => {{
                let a = self.emit_expr($a, ctx, b, vs);
                let z = self.emit_expr($z, ctx, b, vs);
                scalar!(ctx, b, $op, a, z)
            }};
        }
        match e {
            Role(r) => {
                vs[self
                    .roles
                    .iter()
                    .position(|k| k == r)
                    .expect("validated role")]
            }
            Lit(..) => constant(ctx, b, e.literal_f64().expect("validated literal") as f32),
            Exp(a) => {
                let a = self.emit_expr(a, ctx, b, vs);
                scalar!(ctx, b, ExpOp, a)
            }
            Neg(a) => {
                let a = self.emit_expr(a, ctx, b, vs);
                let sign = constant(ctx, b, -1.);
                scalar!(ctx, b, MulFOp, sign, a)
            }
            Recip(a) => {
                let a = self.emit_expr(a, ctx, b, vs);
                let one = constant(ctx, b, 1.);
                scalar!(ctx, b, DivFOp, one, a)
            }
            Add(a, z) => binary!(AddFOp, a, z),
            Sub(a, z) => binary!(SubFOp, a, z),
            Mul(a, z) => binary!(MulFOp, a, z),
            Div(a, z) => binary!(DivFOp, a, z),
            Max(a, z) => binary!(MaximumFOp, a, z),
            _ => unreachable!("validated repair operation"),
        }
    }
}

fn defining<O: Op>(ctx: &Context, value: Value) -> Option<O> {
    Operation::get_op(value.defining_op()?, ctx)
}

pub(super) fn pure_scalar(ctx: &Context, op: OpPtr) -> bool {
    use pliron_linalg::pliron_arith::ops::{ExtFOp, TruncFOp};
    use pliron_linalg::pliron_math::ops::{RsqrtOp, SqrtOp};
    Operation::is_op::<ExtFOp>(op, ctx)
        || Operation::is_op::<TruncFOp>(op, ctx)
        || Operation::is_op::<SqrtOp>(op, ctx)
        || Operation::is_op::<RsqrtOp>(op, ctx)
        || Operation::is_op::<ConstantOp>(op, ctx)
        || Operation::is_op::<AddFOp>(op, ctx)
        || Operation::is_op::<SubFOp>(op, ctx)
        || Operation::is_op::<DivFOp>(op, ctx)
        || Operation::is_op::<ExpOp>(op, ctx)
        || Operation::is_op::<MulFOp>(op, ctx)
        || Operation::is_op::<MaximumFOp>(op, ctx)
        || Operation::is_op::<CmpFOp>(op, ctx)
        || Operation::is_op::<SelectOp>(op, ctx)
}

pub(super) fn remove_dead(p: &mut LinalgIr) {
    let ctx = &p.ctx;
    let ops: Vec<_> = p.block.deref(ctx).iter(ctx).collect();
    for op in ops.into_iter().rev() {
        let ctx = &p.ctx;
        let operation = op.deref(ctx);
        if operation.get_num_results() == 0 || operation.results().any(|v| v.is_used(ctx)) {
            continue;
        }
        let body = if let Some(g) = Operation::get_op::<GenericOp>(op, ctx) {
            g.body(ctx).ok()
        } else {
            Operation::get_op::<ReduceOp>(op, ctx).and_then(|r| r.body(ctx).ok())
        };
        let pure = match body {
            Some(b) => {
                operation
                    .operands()
                    .all(|v| tensor_parts(ctx, v.get_type(ctx)).is_some())
                    && b.deref(ctx)
                        .iter(ctx)
                        .all(|op| pure_scalar(ctx, op) || Operation::is_op::<YieldOp>(op, ctx))
            }
            None => {
                Operation::is_op::<FillOp>(op, ctx)
                    || Operation::is_op::<EmptyOp>(op, ctx)
                    || Operation::is_op::<ConstantOp>(op, ctx)
            }
        };
        drop(operation);
        if pure {
            Operation::erase(op, &mut p.ctx);
        }
    }
}

#[test]
fn coupled_slots_read_the_same_pre_merge_snapshot() {
    use CoreExpr::{Add, Lit, Mul, Role};
    use VarRole::{ElemInput, Left, LeftCount, Right};
    use burn_backend::TensorData;

    // Record the sum and the sum of all unordered pairwise products. The
    // cross-block contribution must use the old sum, before slot zero changes.
    let add = |a: CoreExpr, b: CoreExpr| Add(a.into(), b.into());
    let plan = FoldPlan {
        singleton: vec![Role(ElemInput(0)), Lit(0, 0)],
        merge: vec![
            add(Role(Left(0)), Role(Right(0))),
            add(
                add(Role(Left(1)), Role(Right(1))),
                Mul(Role(Left(0)).into(), Role(Right(0)).into()),
            ),
        ],
        finish: vec![add(Role(Left(1)), Role(LeftCount))],
    };
    let shape = [2, 3];
    let mut p = LinalgIr::new(&[&shape], &[2]).unwrap();
    let inputs = p.inputs();
    let fold = FoldBody::compile(&plan, 1).unwrap();
    let (_, results) = fold.emit(&mut p, &inputs, &shape, 1).unwrap();
    p.finish(results[0]).unwrap();
    let input = TensorData::new(vec![1f32, 2., 3., 9., 0., -1.], [2, 3]);
    assert_eq!(crate::lower::run_on_device(p, [input]), [14., -6.]);
}

#[cfg(test)]
#[path = "tests/repairs.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/weighted_repairs.rs"]
mod weighted_tests;
