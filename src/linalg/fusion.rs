//! Fuse a pure pointwise producer into its consumer in the consumer's coordinates.
//! See MLIR linalg::fuseElementwiseOps. Keep library contractions intact.
use super::{
    LinalgIr, dims_map,
    neptune_opt::{pure_scalar, remove_dead},
};
use pliron_linalg::{
    Result,
    attributes::IteratorType::{self, Parallel, Reduction},
    ops::{GenericOp, ReduceOp, YieldOp},
    pliron::{
        basic_block::BasicBlock,
        context::{Context, Ptr},
        irbuild::{
            cloning::{IrMapping, clone_operation},
            listener::DummyListener,
            rewriter::IRRewriter,
        },
        linked_list::ContainsLinkedList,
        op::Op,
        operation::Operation,
        r#type::Typed,
        value::Value,
    },
    pliron_mlir_builtin::{
        attributes::{AffineExpr, AffineMap},
        types::tensor_parts,
    },
};

struct Body {
    block: Ptr<BasicBlock>,
    instructions: Vec<Ptr<Operation>>,
    results: Vec<Value>,
}

impl Body {
    fn read(ctx: &Context, block: Ptr<BasicBlock>) -> Option<Self> {
        let mut instructions: Vec<_> = block.deref(ctx).iter(ctx).collect();
        let end = instructions.pop()?;
        if !Operation::is_op::<YieldOp>(end, ctx)
            || !instructions.iter().all(|&inst| pure_scalar(ctx, inst))
        {
            return None;
        }
        Some(Self {
            block,
            instructions,
            results: end.deref(ctx).operands().collect(),
        })
    }

    fn emit(self, ctx: &mut Context, dest: Ptr<BasicBlock>, args: &[Value]) -> Result<Vec<Value>> {
        let mut mapping = IrMapping::new();
        for (param, &arg) in self.block.deref(ctx).arguments().zip(args) {
            mapping.map_value(param, arg);
        }
        let mut rw = IRRewriter::<DummyListener>::default();
        for instr in self.instructions {
            clone_operation(instr, ctx, &mut rw, &mut mapping).insert_at_back(dest, ctx);
        }
        Ok(self
            .results
            .into_iter()
            .map(|v| mapping.lookup_value(v).unwrap_or(v))
            .collect())
    }
}

fn dim(expr: &AffineExpr) -> Option<usize> {
    let [node] = expr.nodes.as_slice() else {
        return None;
    };
    (node.kind == 0)
        .then(|| usize::try_from(node.value).ok())
        .flatten()
}

/// Given P(inputs mapped by `input`) yielding through `out`, and C reading
/// that result through `access`, compute input ∘ inverse(out) ∘ access.
fn compose(input: &AffineMap, out: &AffineMap, access: &AffineMap) -> Option<AffineMap> {
    if input.symbols != 0
        || out.symbols != 0
        || access.symbols != 0
        || out.results.len() != out.dimensions
        || input.dimensions != out.dimensions
        || access.results.len() != out.dimensions
    {
        return None;
    }
    let mut inverse = vec![None; out.dimensions];
    for (pos, expr) in out.results.iter().enumerate() {
        if inverse.get_mut(dim(expr)?)?.replace(pos).is_some() {
            return None;
        }
    }
    let results = input
        .results
        .iter()
        .map(|e| {
            if let Some(i) = dim(e) {
                access.results.get((*inverse.get(i)?)?).cloned()
            } else if *e == AffineExpr::constant(0) {
                Some(e.clone())
            } else {
                None
            }
        })
        .collect::<Option<_>>()?;
    Some(AffineMap {
        dimensions: access.dimensions,
        symbols: 0,
        results,
    })
}

// Read named reduce through the same iteration space MLIR exposes in
// ReduceOp::getIndexingMapsArray / getIteratorTypesArray.
struct Consumer {
    inputs: Vec<Value>,
    outputs: Vec<Value>,
    maps: Vec<AffineMap>,
    iters: Vec<IteratorType>,
    body: Ptr<BasicBlock>,
}

impl Consumer {
    fn read(ctx: &Context, ptr: Ptr<Operation>, include_reductions: bool) -> Option<Self> {
        if let Some(g) = Operation::get_op::<GenericOp>(ptr, ctx) {
            let iters = g.iterator_types(ctx);
            if ptr.deref(ctx).attributes.0.len() != 3
                || (!include_reductions && iters.contains(&Reduction))
            {
                return None;
            }
            return Some(Self {
                inputs: g.inputs(ctx).ok()?,
                outputs: g.outputs(ctx).ok()?,
                maps: g.indexing_maps(ctx),
                iters,
                body: g.body(ctx).ok()?,
            });
        }
        if !include_reductions || ptr.deref(ctx).attributes.0.len() != 1 {
            return None;
        }
        let r = Operation::get_op::<ReduceOp>(ptr, ctx)?;
        let inputs = r.inputs(ctx);
        let outputs = r.inits(ctx);
        let rank = tensor_parts(ctx, inputs.first()?.get_type(ctx))?.0.len();
        let dims = r.dimensions(ctx);
        let row: Vec<_> = (0..rank).filter(|&i| !dims.contains(&(i as i64))).collect();
        let mut maps = vec![dims_map(rank, 0..rank); inputs.len()];
        maps.extend(vec![dims_map(rank, row.iter().copied()); outputs.len()]);
        let iters = (0..rank)
            .map(|i| {
                if dims.contains(&(i as i64)) {
                    Reduction
                } else {
                    Parallel
                }
            })
            .collect();
        Some(Self {
            inputs,
            outputs,
            maps,
            iters,
            body: r.body(ctx).ok()?,
        })
    }
}

enum Binding {
    Input(usize),
    Yield(usize),
}

struct Fusion {
    operands: Vec<(Value, AffineMap)>,
    producer_params: Vec<usize>,
    consumer_params: Vec<Binding>,
    producer: Body,
    consumer: Body,
    old_producer: Ptr<Operation>,
}

fn plan_site(ctx: &Context, cptr: Ptr<Operation>, c: &Consumer, idx: usize) -> Option<Fusion> {
    let ptr = c.inputs[idx].defining_op()?;
    let producer = Operation::get_op::<GenericOp>(ptr, ctx)?;
    let results: Vec<_> = ptr.deref(ctx).results().collect();
    if !producer.iterator_types(ctx).iter().all(|i| *i == Parallel)
        || ptr.deref(ctx).attributes.0.len() != 3
        || results.iter().any(|r| c.outputs.contains(r))
        || !ptr
            .deref(ctx)
            .operands()
            .chain(cptr.deref(ctx).operands())
            .all(|v| tensor_parts(ctx, v.get_type(ctx)).is_some())
    {
        return None;
    }
    let pin = producer.inputs(ctx).ok()?;
    let maps = producer.indexing_maps(ctx);
    let pb = Body::read(ctx, producer.body(ctx).ok()?)?;
    if pb.results.len() != results.len()
        || pb
            .block
            .deref(ctx)
            .arguments()
            .skip(pin.len())
            .any(|a| a.is_used(ctx))
    {
        return None;
    }
    let rank = c.iters.len();
    let idx_out = results.iter().position(|v| *v == c.inputs[idx])?;
    let producer_out = maps.get(pin.len() + idx_out)?;
    let access = &c.maps[idx];
    // Avoid multiplying pointwise work along an extra consumer reduction or
    // output dimension (e.g. a matrix operand broadcast over all columns).
    // A lone widening cast can be folded into a contraction operand (the
    // library can load narrow storage and accumulate at the declared type).
    let widening = matches!(pb.instructions.as_slice(), [op] if Operation::is_op::<pliron_linalg::pliron_arith::ops::ExtFOp>(*op,ctx));
    if c.iters.contains(&Reduction)
        && !widening
        && !(0..rank).all(|i| access.results.contains(&AffineExpr::dimension(i)))
    {
        return None;
    }

    let mut operands = Vec::new();
    let mut intern = |v, m| {
        if let Some(i) = operands.iter().position(|(a, b)| *a == v && *b == m) {
            return i;
        }
        let i = operands.len();
        operands.push((v, m));
        i
    };
    let mut producer_params = Vec::new();
    let mut consumer_params = Vec::new();
    for (i, &input) in c.inputs.iter().enumerate() {
        if let Some(result) = results.iter().position(|v| *v == input) {
            // All yields used here must describe the same producer iteration.
            if c.maps[i] != *access || maps.get(pin.len() + result)? != producer_out {
                return None;
            }
            if i == idx {
                for (&pv, pm) in pin.iter().zip(&maps) {
                    producer_params.push(intern(pv, compose(pm, producer_out, access)?));
                }
            }
            consumer_params.push(Binding::Yield(result));
        } else {
            consumer_params.push(Binding::Input(intern(input, c.maps[i].clone())));
        }
    }
    if !(0..rank).all(|i| {
        operands
            .iter()
            .map(|(_, m)| m)
            .chain(&c.maps[c.inputs.len()..])
            .any(|m| m.results.contains(&AffineExpr::dimension(i)))
    }) {
        return None;
    }
    Some(Fusion {
        operands,
        producer_params,
        consumer_params,
        producer: pb,
        consumer: Body::read(ctx, c.body)?,
        old_producer: ptr,
    })
}

/// A producer may feed both a reduction and a pointwise consumer of that
/// reduction. In a resident schedule the two scalar regions share the samples.
fn reduction_and_broadcast(ctx: &Context, a: Ptr<Operation>, b: Ptr<Operation>) -> bool {
    use pliron_linalg::pliron_arith::{attributes::FastMathFlags, ops::AddFOp};
    let (reduce, consumer) = if let Some(r) = Operation::get_op::<ReduceOp>(a, ctx) {
        (r, b)
    } else if let Some(r) = Operation::get_op::<ReduceOp>(b, ctx) {
        (r, a)
    } else {
        return false;
    };
    let Ok(body) = reduce.body(ctx) else {
        return false;
    };
    if !body.deref(ctx).iter(ctx).any(|ptr| {
        Operation::get_op::<AddFOp>(ptr, ctx)
            .is_some_and(|add| add.fastmath(ctx).contains(FastMathFlags::REASSOC))
    }) {
        return false;
    }
    let mut seen = rustc_hash::FxHashSet::default();
    let mut users = vec![consumer];
    while let Some(ptr) = users.pop() {
        if ptr == reduce.get_operation() {
            return true;
        }
        if seen.insert(ptr)
            && let Some(map) = Operation::get_op::<GenericOp>(ptr, ctx)
            && map.iterator_types(ctx).iter().all(|i| *i == Parallel)
            && let Ok(inputs) = map.inputs(ctx)
        {
            users.extend(inputs.into_iter().filter_map(|v| v.defining_op()));
        }
    }
    false
}

/// A single-input elementwise map can be rematerialized at its uses if it
/// adds at most one cheap arithmetic operation and each use visits the same
/// iteration space. Require every user to admit fusion before cloning any.
fn plan(
    ctx: &Context,
    user: Ptr<Operation>,
    c: &Consumer,
    idx: usize,
    include_reductions: bool,
) -> Option<Fusion> {
    use pliron_linalg::pliron_arith::ops::{AddFOp, ConstantOp, ExtFOp, MulFOp, SubFOp};
    let f = plan_site(ctx, user, c, idx)?;
    let results: Vec<_> = f.old_producer.deref(ctx).results().collect();
    let others: std::collections::HashSet<_> = results
        .iter()
        .flat_map(|r| r.uses(ctx))
        .map(|u| u.user_op())
        .filter(|&o| o != user)
        .collect();
    if others.is_empty() {
        return Some(f);
    }
    let [result] = results.as_slice() else {
        return None;
    };
    if !include_reductions {
        return None;
    }
    let work: Vec<_> = f
        .producer
        .instructions
        .iter()
        .copied()
        .filter(|&op| !Operation::is_op::<ConstantOp>(op, ctx))
        .collect();
    let cheap = f.producer_params.len() == 1
        && work.len() <= 1
        && work.iter().all(|&op| {
            Operation::is_op::<AddFOp>(op, ctx)
                || Operation::is_op::<SubFOp>(op, ctx)
                || Operation::is_op::<MulFOp>(op, ctx)
                || Operation::is_op::<ExtFOp>(op, ctx)
        });
    if !cheap
        && !(others.len() == 1
            && others
                .iter()
                .all(|&other| reduction_and_broadcast(ctx, user, other)))
    {
        return None;
    }
    let bijective_read = |c: &Consumer, i: usize| {
        c.maps[i].results.len() == c.iters.len()
            && (0..c.iters.len()).all(|j| c.maps[i].results.contains(&AffineExpr::dimension(j)))
    };
    if !bijective_read(c, idx) {
        return None;
    }
    for other in others {
        let u = Consumer::read(ctx, other, true)?;
        let i = u.inputs.iter().position(|v| v == result)?;
        if !bijective_read(&u, i) {
            return None;
        }
        plan_site(ctx, other, &u, i)?;
    }
    Some(f)
}

fn fuse(p: &mut LinalgIr, include_reductions: bool) -> Result<()> {
    let mut changed = false;
    loop {
        let ops: Vec<_> = p.block.deref(&p.ctx).iter(&p.ctx).collect();
        let mut applied = false;
        for ptr in ops {
            let ctx = &p.ctx;
            let Some(c) = Consumer::read(ctx, ptr, include_reductions) else {
                continue;
            };
            let Some(f) =
                (0..c.inputs.len()).find_map(|idx| plan(ctx, ptr, &c, idx, include_reductions))
            else {
                continue;
            };
            let (inputs, mut maps): (Vec<_>, Vec<_>) = f.operands.into_iter().unzip();
            let count = inputs.len();
            maps.extend_from_slice(&c.maps[c.inputs.len()..]);
            let old: Vec<_> = ptr.deref(ctx).results().collect();
            let fused = GenericOp::build(
                &mut p.ctx,
                inputs,
                c.outputs,
                maps,
                c.iters,
                Box::new(move |ctx, dst, args| {
                    let params: Vec<_> = f.producer_params.iter().map(|&i| args[i]).collect();
                    let ys = f.producer.emit(ctx, dst, &params)?;
                    let mut params: Vec<_> = f
                        .consumer_params
                        .iter()
                        .map(|b| match *b {
                            Binding::Input(i) => args[i],
                            Binding::Yield(i) => ys[i],
                        })
                        .collect();
                    params.extend_from_slice(&args[count..]);
                    f.consumer.emit(ctx, dst, &params)
                }),
            )?
            .get_operation();
            fused.insert_before(&p.ctx, ptr);
            let replacements: Vec<_> = fused.deref(&p.ctx).results().collect();
            for (old, new) in old.into_iter().zip(replacements) {
                old.replace_all_uses_with(&p.ctx, &new);
            }
            Operation::erase(ptr, &mut p.ctx);
            if f.old_producer.deref(&p.ctx).num_uses() == 0 {
                Operation::erase(f.old_producer, &mut p.ctx);
            }
            changed = true;
            applied = true;
            break;
        }
        if !applied {
            break;
        }
    }
    if changed {
        remove_dead(p);
        p.verify()?;
    }
    Ok(())
}

/// Canonicalize pointwise chains exposed by the algebra pass.
pub(crate) fn fuse_elementwise(p: &mut LinalgIr) -> Result<()> {
    fuse(p, false)
}

/// Fuse pointwise producers, including loads feeding ordinary reductions.
pub(crate) fn fuse_for_dispatch(p: &mut LinalgIr) -> Result<()> {
    fuse(p, true)
}

#[cfg(test)]
#[path = "tests/fusion.rs"]
mod tests;
