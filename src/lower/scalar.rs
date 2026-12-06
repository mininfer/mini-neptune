//! Inline a Linalg scalar block in the target CubeCL block using SSA value mapping.
use super::{Literal, builder::Cursor, dtype};
use burn_std::DType;
use cubecl_ir::pliron::value::Value as GpuValue;
use pliron_linalg::{
    ops::YieldOp,
    pliron::{
        basic_block::BasicBlock,
        context::{Context, Ptr},
        ident,
        linked_list::ContainsLinkedList,
        operation::Operation,
        r#type::Typed,
        value::Value,
    },
    pliron_arith::{
        attributes::{CmpFPredicate, RoundingMode, RoundingModeAttr},
        ops::{
            AddFOp, CmpFOp, ConstantOp, DivFOp, ExtFOp, MaximumFOp, MinimumFOp, MulFOp, SelectOp,
            SubFOp, TruncFOp,
        },
    },
    pliron_math::ops::{ExpOp, LogOp, PowFOp, SqrtOp},
    pliron_mlir_builtin::{attributes::ScalarBitsAttr, types::ElementType},
};
use rustc_hash::FxHashMap;

fn float_dtype(ctx: &Context, v: Value) -> Option<DType> {
    [
        ElementType::F32,
        ElementType::Bf16,
        ElementType::F16,
        ElementType::F64,
    ]
    .into_iter()
    .find(|t| t.native(ctx) == v.get_type(ctx))
    .and_then(dtype)
}
pub(super) fn literal(ctx: &Context, v: Value) -> Option<Literal> {
    let dtype = float_dtype(ctx, v)?;
    let op = Operation::get_op::<ConstantOp>(v.defining_op()?, ctx)?;
    let attr = op.value(ctx)?;
    let [word] = attr.downcast_ref::<ScalarBitsAttr>()?.words.as_slice() else {
        return None;
    };
    Some(Literal { dtype, bits: *word })
}
pub(super) fn emit(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    args: &[GpuValue],
    c: &mut Cursor<'_>,
) -> Option<Vec<GpuValue>> {
    emit_with_rounding(ctx, block, args, c, false)
}
pub(super) fn emit_with_rounding(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    args: &[GpuValue],
    c: &mut Cursor<'_>,
    rounded_f32_products: bool,
) -> Option<Vec<GpuValue>> {
    let block = block.deref(ctx);
    if args.len() != block.arguments().count() {
        return None;
    }
    let mut slots: FxHashMap<_, _> = block.arguments().zip(args.iter().copied()).collect();
    for ptr in block.iter(ctx) {
        let op = ptr.deref(ctx);
        if op
            .attributes
            .get::<RoundingModeAttr>(&ident!("arith_roundingmode"))
            .is_some_and(|round| round.value != RoundingMode::ToNearestEven)
        {
            return None;
        }
        let mut args = Vec::new();
        for v in op.operands() {
            let val = if let Some(&val) = slots.get(&v) {
                val
            } else {
                let val = c.literal(literal(ctx, v)?);
                slots.insert(v, val);
                val
            };
            args.push(val);
        }
        if Operation::is_op::<YieldOp>(ptr, ctx) {
            return Some(args);
        }
        if op.get_num_results() != 1 {
            return None;
        }
        let result = op.get_result(0);
        let value = match args.as_slice() {
            [] if Operation::is_op::<ConstantOp>(ptr, ctx) => c.literal(literal(ctx, result)?),
            &[a, b] if Operation::is_op::<AddFOp>(ptr, ctx) => c.add_f(a, b),
            &[a, b] if Operation::is_op::<SubFOp>(ptr, ctx) => c.sub_f(a, b),
            &[a, b] if Operation::is_op::<MulFOp>(ptr, ctx) => {
                if rounded_f32_products && float_dtype(ctx, result) == Some(DType::F32) {
                    c.rounded_product(a, b)
                } else {
                    c.mul_f(a, b)
                }
            }
            &[a, b] if Operation::is_op::<DivFOp>(ptr, ctx) => c.div_f(a, b),
            &[a, b] if Operation::is_op::<MaximumFOp>(ptr, ctx) => c.max_f(a, b),
            &[a, b] if Operation::is_op::<CmpFOp>(ptr, ctx) => {
                match Operation::get_op::<CmpFOp>(ptr, ctx)?.predicate(ctx)? {
                    CmpFPredicate::Oeq => c.eq_f(a, b),
                    CmpFPredicate::Olt => c.lt_f(a, b),
                    CmpFPredicate::Ole => c.le_f(a, b),
                    _ => return None,
                }
            }
            &[a] if Operation::is_op::<ExtFOp>(ptr, ctx)
                || Operation::is_op::<TruncFOp>(ptr, ctx) =>
            {
                c.cast(a, float_dtype(ctx, result)?)
            }
            &[a, b] if Operation::is_op::<MinimumFOp>(ptr, ctx) => c.min_f(a, b),
            &[a, b] if Operation::is_op::<PowFOp>(ptr, ctx) => c.pow_f(a, b),
            &[a] if Operation::is_op::<LogOp>(ptr, ctx) => c.log(a),
            &[a] if Operation::is_op::<SqrtOp>(ptr, ctx) => c.sqrt(a),
            &[a] if Operation::is_op::<ExpOp>(ptr, ctx) => c.exp(a),
            &[p, a, b] if Operation::is_op::<SelectOp>(ptr, ctx) => c.select(p, a, b),
            _ => return None,
        };

        slots.insert(result, value);
    }
    None
}
