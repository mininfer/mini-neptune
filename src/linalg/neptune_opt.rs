//! Discover and rewrite coupled reductions in native Linalg IR.

use super::{LinalgIr, invalid, utils::dims_map};
use neptune_cas::{
    CoreExpr, MonoidKind, RepairPlan, RepairProblem, SafeGuardKind, ValueDomain, VarRole,
    VerifiedRepairKind, solve_or_plan_repair,
};
use pliron_linalg::{
    Result,
    attributes::IteratorType,
    ops::{FillOp, GenericOp, ReduceOp, YieldOp},
    pliron::{
        basic_block::BasicBlock,
        context::{Context, Ptr},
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
                None => rewrite_weighted_sum(p, &candidate)?,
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

struct MaxSum {
    sample: Value,
    sum: Value,
    axis: usize,
    initial_max: f32,
}

/// Bind a sum contribution to its input sample and the maximum of that same
/// sample at the projected consumer coordinates. Preserve the source scalar tree.
fn max_sum_problem(p: &LinalgIr, pair: &Candidate) -> Option<(MaxSum, RepairProblem)> {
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
                VarRole::StateOld(0),
            ),
        ],
    )?;
    let mut problem = RepairProblem::new(MonoidKind::Sum, vec![MonoidKind::Max], source);
    problem.declare_role(VarRole::ElemInput(0), ValueDomain::default());
    problem.declare_role(
        VarRole::StateOld(0),
        ValueDomain {
            monotonic_non_decreasing: true,
            ..Default::default()
        },
    );
    problem.mark_verified_max_sample(0, 0);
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
    let RepairPlan::Solved {
        repair, safeguards, ..
    } = solve_or_plan_repair(&problem).ok()?
    else {
        return None;
    };
    let exponential = CoreExpr::Exp(Box::new(CoreExpr::Sub(
        CoreExpr::Role(VarRole::ElemInput(0)).into(),
        CoreExpr::Role(VarRole::StateOld(0)).into(),
    )));
    // Small, positive binary scales keep singleton and row masses finite and
    // introduce no rounding on normal exponentials. Zero changes the behavior at infinity.
    let weight = match &problem.elem_expr {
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
    if !safeguards.iter().all(|guard| {
        matches!(
            guard,
            SafeGuardKind::ZeroDiffWhenEqual { state_idx: 0 }
                | SafeGuardKind::ZeroElemAtAbsorbingIdentity { state_idx: 0 }
        )
    }) {
        return None;
    }
    // Inspect the evaluated FP32 operations too. A real-equivalent ratio of
    // separate exponentials could overflow for large finite logits.
    let CoreExpr::Mul(a, b) = &repair else {
        return None;
    };
    let adjustment = CoreExpr::Exp(
        CoreExpr::Sub(
            CoreExpr::Role(VarRole::StateOld(0)).into(),
            CoreExpr::Role(VarRole::StateNew(0)).into(),
        )
        .into(),
    );
    let acc = CoreExpr::Role(VarRole::Accumulator);
    if !((**a == acc && **b == adjustment) || (**b == acc && **a == adjustment)) {
        return None;
    }
    let h = ScalarRepair::compile(
        &repair,
        &[
            VarRole::Accumulator,
            VarRole::StateOld(0),
            VarRole::StateNew(0),
        ],
    )?;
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
            let adjust = |ctx: &mut Context, old_s, old_m| {
                let corrected = repair.emit(ctx, b, &[old_s, old_m, m]);
                let same = scalar!(ctx, b, CmpFOp, CmpFPredicate::Oeq, old_m, m);
                scalar!(ctx, b, SelectOp, same, old_s, corrected)
            };
            let l = adjust(ctx, left_s, left_m);
            let r = adjust(ctx, right_s, right_m);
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

const WEIGHTED_REPAIR_ROLES: [VarRole; 4] = [
    VarRole::Accumulator,
    VarRole::StateOld(0),
    VarRole::StateNew(0),
    VarRole::StateOld(1),
];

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

fn exact_domain(ctx: &Context, x: Value, q: Value, n: u64) -> Option<[Grid; 4]> {
    if n == 0 || n > 1 << 24 {
        return None;
    }
    let (x, spacing) = choices(ctx, x)?;
    let (q, _) = choices(ctx, q)?;
    x.scale(n)?;
    let total_q = q.scale(n)?;
    // For x_i in {a,b}, mean = a + k*(b-a)/n. Its denominator is a power
    // of two when the odd part of n divides the spacing in x's integer units.
    let twos = n.trailing_zeros();
    if spacing % (n >> twos) != 0 {
        return None;
    }
    let mean = Grid::exact(x.units << twos, x.step - twos as i32)?;
    x.add(mean)?.mul(q)?.scale(n)?; // Every partial sum in the original U.
    let raw = x.mul(q)?.scale(n)?; // Every partial sum at center zero.
    Some([raw, Grid::exact(0, 0)?, mean, total_q])
}

/// Check the actual expression supplied by Lean, including its grouping.
fn exact_repair(e: &CoreExpr, bounds: &[Grid; 4]) -> Option<Grid> {
    use CoreExpr::*;
    match e {
        Role(role) => WEIGHTED_REPAIR_ROLES
            .iter()
            .position(|r| r == role)
            .map(|i| bounds[i]),
        Lit(m, e) => Grid::exact(m.unsigned_abs(), *e),
        Neg(v) => exact_repair(v, bounds),
        Add(a, b) | Sub(a, b) => exact_repair(a, bounds)?.add(exact_repair(b, bounds)?),
        Mul(a, b) => exact_repair(a, bounds)?.mul(exact_repair(b, bounds)?),
        _ => None,
    }
}

struct WeightedSum {
    x: Value,
    q: Value,
    mean: Value,
    total_q: Option<Value>,
    shape: Vec<i64>,
    axis: usize,
    repair: ScalarRepair,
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
    // The producer mean and sample weights can feed one Generic or a chain
    // of Generics. Their indexing maps and scalar operations are checked by extract.
    let mut work = vec![term];
    let mut seen = FxHashSet::default();
    let mut reachable = Vec::new();
    while let Some(v) = work.pop() {
        if v == x || v == pair.producer || !seen.insert(v) {
            continue;
        }
        if seen.len() > 256 {
            return None;
        }
        reachable.push(v);
        if let Some(generic) = defining::<GenericOp>(ctx, v) {
            work.extend(generic.inputs(ctx).ok()?);
        }
    }
    let producer = VarRole::StateOld(0);
    let sample = VarRole::ElemInput(0);
    let weight = VarRole::ElemInput(1);
    let mean_expr = CoreExpr::Div(
        CoreExpr::Role(producer).into(),
        CoreExpr::from_f64(f64::from(n as f32))?.into(),
    );
    let centered = CoreExpr::Sub(
        CoreExpr::Role(sample).into(),
        CoreExpr::Role(producer).into(),
    );
    let q_expr = CoreExpr::Role(weight);
    let (q, mean, source, bounds) = reachable.iter().copied().find_map(|mean| {
        if mean.get_type(ctx) != pair.producer.get_type(ctx)
            || extract_scalar_expr(
                p,
                mean,
                rank - 1,
                &[(pair.producer, (0..rank - 1).collect(), producer)],
            )? != mean_expr
        {
            return None;
        }
        reachable.iter().copied().find_map(|q| {
            if q.get_type(ctx) != x.get_type(ctx) {
                return None;
            }
            let bounds = exact_domain(ctx, x, q, n)?;
            let source = extract_scalar_expr(
                p,
                term,
                rank,
                &[
                    (x, id.clone(), sample),
                    (q, id.clone(), weight),
                    (mean, row.clone(), producer),
                ],
            )?;
            let CoreExpr::Mul(a, b) = &source else {
                return None;
            };
            ((**a == centered && **b == q_expr) || (**a == q_expr && **b == centered))
                .then_some((q, mean, source, bounds))
        })
    })?;
    let total_q = p
        .block
        .deref(ctx)
        .iter(ctx)
        .filter_map(|op| Operation::get_op::<ReduceOp>(op, ctx))
        .flat_map(|r| r.get_operation().deref(ctx).results().collect::<Vec<_>>())
        .find(|&v| reducer_input::<AddFOp>(ctx, v, 0., axis as i64) == Some(q));
    let query = |has_q| {
        let mut monoids = vec![MonoidKind::Mean];
        if has_q {
            monoids.push(MonoidKind::Sum);
        }
        let mut problem = RepairProblem::new(MonoidKind::Sum, monoids, source.clone());
        problem.declare_role(sample, ValueDomain::default());
        problem.declare_role(weight, ValueDomain::default());
        // Mean evidence guides the auxiliary search. Omit it from the final
        // proof: the historical center is a free scalar, instantiated at 0.
        if has_q {
            problem.mark_verified_sum_term(1, CoreExpr::Role(weight));
        } else {
            problem.record_count_bounds(0, n, 1);
            problem.mark_verified_mean_sample(0, 0);
        }
        solve_or_plan_repair(&problem).ok()
    };
    if total_q.is_none() {
        let RepairPlan::NeedsAuxiliary(needs) = query(false)? else {
            return None;
        };
        let [need] = needs.as_slice() else {
            return None;
        };
        if need.tree != CoreExpr::Role(VarRole::ElemInput(1))
            || need.centered_degree != 0
            || need.total_degree != 1
        {
            return None;
        }
    }
    let RepairPlan::Solved {
        repair,
        kind: VerifiedRepairKind::AuxiliaryBasis,
        safeguards,
    } = query(true)?
    else {
        return None;
    };
    if !safeguards.is_empty() {
        return None;
    }
    exact_repair(&repair, &bounds)?;
    Some(WeightedSum {
        x,
        q,
        mean,
        total_q,
        shape,
        axis,
        repair: ScalarRepair::compile(&repair, &WEIGHTED_REPAIR_ROLES)?,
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
    let n = w.shape[w.axis] as f32;
    let mut row = w.shape;
    row.remove(w.axis);
    let row_map = dims_map(rank - 1, 0..rank - 1);
    let mean = p.generic(
        &[totals[0]],
        vec![row_map.clone()],
        &row,
        1,
        Box::new(|ctx, b, a| {
            let n = constant(ctx, b, n);
            Ok(vec![scalar!(ctx, b, DivFOp, a[0], n)])
        }),
    )?[0];
    let output = p.generic(
        &[totals[2], mean, totals[1]],
        vec![row_map; 3],
        &row,
        1,
        Box::new(|ctx, b, a| {
            let zero = constant(ctx, b, 0.);
            let u = w.repair.emit(ctx, b, &[a[0], zero, a[1], a[2]]);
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
    // Preserve earlier users (including definitions of x/q). Replace every
    // dominated operand of the old sums, including a shared Q's epilogue.
    for &op in &old_ops[pos..] {
        let operands: Vec<_> = op.deref(&p.ctx).operands().collect();
        for (i, v) in operands.into_iter().enumerate() {
            if v == pair.producer {
                Operation::replace_operand(op, &p.ctx, i, totals[0]);
            } else if v == w.mean {
                Operation::replace_operand(op, &p.ctx, i, mean);
            } else if Some(v) == w.total_q {
                Operation::replace_operand(op, &p.ctx, i, totals[1]);
            }
        }
    }
    Ok(defining::<ReduceOp>(&p.ctx, totals[0]))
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

#[cfg(test)]
#[path = "tests/repairs.rs"]
mod tests;

#[cfg(test)]
#[path = "tests/weighted_repairs.rs"]
mod weighted_tests;
