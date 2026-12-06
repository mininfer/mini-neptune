//! Expand composite tensor operations into structured Linalg operations.
use super::{LinalgIr, dims_map, invalid};
use pliron_linalg::{
    Result,
    attributes::IteratorType::{Parallel, Reduction},
    ops::GenericOp,
    pliron::{
        basic_block::BasicBlock,
        context::{Context, Ptr},
        op::Op,
        r#type::Typed,
        value::Value,
    },
    pliron_arith::ops::{AddFOp, ConstantOp, DivFOp, ExtFOp, MaximumFOp, MulFOp, SubFOp, TruncFOp},
    pliron_math::ops::ExpOp,
    pliron_mlir_builtin::{
        attributes::{AffineExpr, AffineMap},
        types::{ElementType, tensor_parts},
    },
};

type Block = Ptr<BasicBlock>;

fn append(ctx: &Context, block: Block, op: impl Op) -> Value {
    let ptr = op.get_operation();
    ptr.insert_at_back(block, ctx);
    ptr.deref(ctx).get_result(0)
}

macro_rules! scalar {
    ($ctx:ident, $block:ident, $op:ident, $($arg:expr),+) => {{
        let op = $op::new($ctx, $($arg),+);
        append($ctx, $block, op)
    }};
}

fn constant(ctx: &mut Context, block: Block, x: f32) -> Value {
    let op = ConstantOp::f32(ctx, x);
    append(ctx, block, op)
}

fn parts(p: &LinalgIr, v: Value) -> Result<(Vec<i64>, ElementType)> {
    let (shape, ty) = tensor_parts(&p.ctx, v.get_type(&p.ctx))
        .ok_or_else(|| invalid("expected ranked tensor"))?;
    if !matches!(ty, ElementType::F32 | ElementType::F16 | ElementType::Bf16) {
        return Err(invalid("unsupported floating point format"));
    }
    Ok((shape, ty))
}

/// Ordinary batched matrix multiplication. Write the batch broadcast and the
/// reduction dimension directly in the indexing maps of a linalg.generic.
fn contraction_f32(p: &mut LinalgIr, lhs: Value, rhs: Value, transpose_rhs: bool) -> Result<Value> {
    let (left, lt) = parts(p, lhs)?;
    let (right, rt) = parts(p, rhs)?;
    if left.len() < 2 || right.len() < 2 {
        return Err(invalid("matmul requires matrices"));
    }
    let rank = left.len().max(right.len());
    let batch = rank - 2;
    let (m, n, k) = (batch, batch + 1, rank);
    let (lbatch, rbatch) = (left.len() - 2, right.len() - 2);
    let (rhs_k, rhs_n) = if transpose_rhs {
        (rbatch + 1, rbatch)
    } else {
        (rbatch, rbatch + 1)
    };
    if left[lbatch + 1] != right[rhs_k] {
        return Err(invalid("unequal contracted extents"));
    }
    let mut shape = Vec::with_capacity(rank);
    let mut lm = Vec::new();
    let mut rm = Vec::new();
    for axis in 0..batch {
        let li = axis.checked_sub(batch - lbatch).map(|i| left[i]);
        let ri = axis.checked_sub(batch - rbatch).map(|i| right[i]);
        let (l, r) = (li.unwrap_or(1), ri.unwrap_or(1));
        if l != r && l != 1 && r != 1 {
            return Err(invalid("incompatible matrix batch dimensions"));
        }
        let size = l.max(r);
        let access = |n| {
            if n == 1 && size != 1 {
                AffineExpr::constant(0)
            } else {
                AffineExpr::dimension(axis)
            }
        };
        if let Some(n) = li {
            lm.push(access(n));
        }
        if let Some(n) = ri {
            rm.push(access(n));
        }
        shape.push(size);
    }
    shape.extend([left[lbatch], right[rhs_n]]);
    lm.extend([m, k].map(AffineExpr::dimension));
    rm.extend((if transpose_rhs { [n, k] } else { [k, n] }).map(AffineExpr::dimension));
    let map = |results| AffineMap {
        dimensions: rank + 1,
        symbols: 0,
        results,
    };
    let init = p.fill(&shape, 0.);
    let mut iters = vec![Parallel; rank];
    iters.push(Reduction);
    let op = GenericOp::build(
        &mut p.ctx,
        vec![lhs, rhs],
        vec![init],
        vec![map(lm), map(rm), dims_map(rank + 1, 0..rank)],
        iters,
        Box::new(move |ctx, b, a| {
            let wide = ElementType::F32.native(ctx);
            let l = if lt == ElementType::F32 {
                a[0]
            } else {
                scalar!(ctx, b, ExtFOp, a[0], wide)
            };
            let r = if rt == ElementType::F32 {
                a[1]
            } else {
                scalar!(ctx, b, ExtFOp, a[1], wide)
            };
            let product = scalar!(ctx, b, MulFOp, l, r);
            Ok(vec![scalar!(ctx, b, AddFOp, a[2], product)])
        }),
    )?
    .get_operation();
    p.insert(op);
    Ok(op.deref(&p.ctx).get_result(0))
}

fn store_as(p: &mut LinalgIr, v: Value, ty: ElementType) -> Result<Value> {
    let (shape, src) = parts(p, v)?;
    if src == ty {
        return Ok(v);
    }
    let dst = p.empty_typed(&shape, ty);
    let id = dims_map(shape.len(), 0..shape.len());
    let op = GenericOp::build(
        &mut p.ctx,
        vec![v],
        vec![dst],
        vec![id.clone(), id],
        vec![Parallel; shape.len()],
        Box::new(move |ctx, b, a| {
            let narrow = ty.native(ctx);
            Ok(vec![scalar!(ctx, b, TruncFOp, a[0], narrow)])
        }),
    )?
    .get_operation();
    p.insert(op);
    Ok(op.deref(&p.ctx).get_result(0))
}

pub(crate) fn contract(
    p: &mut LinalgIr,
    lhs: Value,
    rhs: Value,
    transpose_rhs: bool,
) -> Result<Value> {
    let (_, lt) = parts(p, lhs)?;
    let (_, rt) = parts(p, rhs)?;
    if lt != rt {
        return Err(invalid("incompatible matmul element types"));
    }
    let dot = contraction_f32(p, lhs, rhs, transpose_rhs)?;
    store_as(p, dot, lt)
}

/// Expand standard unmasked SDPA; storage format and extents come from its operands.
pub(crate) fn attention(
    p: &mut LinalgIr,
    q: Value,
    k: Value,
    v: Value,
    scale: Option<f64>,
) -> Result<Value> {
    let (qs, ty) = parts(p, q)?;
    let (ks, kt) = parts(p, k)?;
    let (vs, vt) = parts(p, v)?;
    if qs.len() != 4
        || ks.len() != 4
        || vs.len() != 4
        || ty != kt
        || ty != vt
        || qs[..2] != ks[..2]
        || ks[..3] != vs[..3]
        || qs[3] != ks[3]
    {
        return Err(invalid("incompatible BHSD attention operands"));
    }
    let dot = contraction_f32(p, q, k, true)?;
    let (scores_shape, _) = parts(p, dot)?;
    let axis = scores_shape.len() - 1;
    let row_shape = &scores_shape[..axis];
    let identity = dims_map(axis + 1, 0..=axis);
    let row = dims_map(axis + 1, 0..axis);
    let factor = scale.unwrap_or_else(|| 1.0 / (qs[3] as f64).sqrt()) as f32;
    let scores = p.generic(
        &[dot],
        vec![identity.clone()],
        &scores_shape,
        1,
        Box::new(|ctx, b, a| {
            let scale = constant(ctx, b, factor);
            Ok(vec![scalar!(ctx, b, MulFOp, a[0], scale)])
        }),
    )?[0];
    let max = p.reduce(
        &[scores],
        &[f32::MIN],
        axis,
        &scores_shape,
        Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, MaximumFOp, a[0], a[1])])),
    )?[0];
    let exps = p.generic(
        &[scores, max],
        vec![identity.clone(), row.clone()],
        &scores_shape,
        1,
        Box::new(|ctx, b, a| {
            let diff = scalar!(ctx, b, SubFOp, a[0], a[1]);
            Ok(vec![scalar!(ctx, b, ExpOp, diff)])
        }),
    )?[0];
    let sum = p.reduce(
        &[exps],
        &[0.],
        axis,
        &scores_shape,
        Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, AddFOp, a[0], a[1])])),
    )?[0];
    let sum = p.generic(
        &[sum],
        vec![dims_map(axis, 0..axis)],
        row_shape,
        1,
        Box::new(|ctx, b, a| {
            let tiny = constant(ctx, b, f32::MIN_POSITIVE);
            Ok(vec![scalar!(ctx, b, MaximumFOp, a[0], tiny)])
        }),
    )?[0];
    let probabilities = p.generic(
        &[exps, sum],
        vec![identity.clone(), row],
        &scores_shape,
        1,
        Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, DivFOp, a[0], a[1])])),
    )?[0];
    let context = contraction_f32(p, probabilities, v, false)?;
    store_as(p, context, ty)
}

#[cfg(test)]
#[path = "tests/ops.rs"]
mod tests;
