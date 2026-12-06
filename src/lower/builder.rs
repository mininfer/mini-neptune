//! Append operations to the current CubeCL block. Each loop accumulator is private to its invocation.
use super::{Literal, element};
use burn_std::{DType, bf16, f16};
use cubecl_ir::{
    AddressSpace, Builtin,
    attributes::{FloatAttr, IndexAttr},
    dialect::{
        bitwise::{BitwiseAndOp, BitwiseOrOp},
        branch::{IfOp, RangeLoopOp, ReturnOp, YieldOp},
        cmp::{
            FEqualOp, FLessThanOp, FLessThanOrEqualOp, FMaxNanOp, FMinNanOp, IEqualOp, ULessThanOp,
            UMinOp,
        },
        general::{
            BoolNotOp, BuiltinAttr, CastOp, ReadBuiltinOp, ReinterpretCastOp, SelectOp, StrideOp,
        },
        math::{
            ExpOp, FAddOp, FDivOp, FMulOp, FSubOp, IAddOp, IMulOp, LogOp, PowfOp, SqrtOp, UDivOp,
            URemOp,
        },
        memory::{AddressSpaceAttr, DeclareVariableOp, IndexOp, LoadOp, StoreOp},
    },
    pliron::{
        basic_block::BasicBlock,
        builtin::{
            attributes::{IntegerAttr, TypeAttr},
            op_interfaces::OneResultInterface,
            ops::ConstantOp,
            types::{IntegerType, Signedness},
        },
        context::{Context, Ptr},
        op::Op,
        r#type::TypeHandle,
        utils::apint::{APInt, bw},
        value::Value,
    },
    types::scalar::IndexType,
};

pub(super) struct Cursor<'a> {
    pub ctx: &'a mut Context,
    pub block: Ptr<BasicBlock>,
}

macro_rules! binary {
    ($name:ident,$op:ty) => {
        pub(super) fn $name(&mut self, a: Value, b: Value) -> Value {
            let op = <$op>::new(self.ctx, a, b);
            self.one(&op)
        }
    };
}

impl Cursor<'_> {
    fn insert(&mut self, op: &impl Op) {
        op.get_operation().insert_at_back(self.block, self.ctx)
    }
    fn one(&mut self, op: &impl OneResultInterface) -> Value {
        op.get_operation().insert_at_back(self.block, self.ctx);
        op.get_result(self.ctx)
    }
    pub(super) fn not(&mut self, x: Value) -> Value {
        let op = BoolNotOp::new(self.ctx, x);
        self.one(&op)
    }
    binary!(eq_index, IEqualOp);
    binary!(lt_index, ULessThanOp);
    pub(super) fn shuffle_xor(&mut self, value: Value, mask: u32) -> Value {
        let ty = IntegerType::get(self.ctx, 32, Signedness::Unsigned);
        let bits = IntegerAttr::new(ty, APInt::from_u32(mask, bw(32)));
        let constant = ConstantOp::new(self.ctx, Box::new(bits));
        let mask = self.one(&constant);
        let op = cubecl_ir::dialect::plane::ShuffleXorOp::new(self.ctx, value, mask);
        self.one(&op)
    }
    pub(super) fn if_then(
        &mut self,
        cond: Value,
        body: impl FnOnce(&mut Cursor<'_>) -> Option<()>,
    ) -> Option<()> {
        let op = IfOp::new(self.ctx, cond);
        self.insert(&op);
        let then = op.then_block(self.ctx);
        let otherwise = op.else_block(self.ctx);
        let mut yes = Cursor {
            ctx: self.ctx,
            block: then,
        };
        body(&mut yes)?;
        yes.yield_empty();
        Cursor {
            ctx: self.ctx,
            block: otherwise,
        }
        .yield_empty();
        Some(())
    }
    binary!(add_f, FAddOp);
    binary!(sub_f, FSubOp);
    binary!(mul_f, FMulOp);
    binary!(div_f, FDivOp);
    binary!(max_f, FMaxNanOp);
    binary!(min_f, FMinNanOp);
    binary!(pow_f, PowfOp);
    binary!(eq_f, FEqualOp);
    binary!(lt_f, FLessThanOp);
    binary!(le_f, FLessThanOrEqualOp);
    binary!(add, IAddOp);
    binary!(mul, IMulOp);
    binary!(div, UDivOp);
    binary!(rem, URemOp);
    pub(super) fn sqrt(&mut self, x: Value) -> Value {
        let op = SqrtOp::new(self.ctx, x);
        self.one(&op)
    }
    pub(super) fn log(&mut self, x: Value) -> Value {
        let op = LogOp::new(self.ctx, x);
        self.one(&op)
    }
    pub(super) fn abs(&mut self, x: Value) -> Value {
        let op = cubecl_ir::dialect::math::FAbsOp::new(self.ctx, x);
        self.one(&op)
    }
    pub(super) fn exp(&mut self, x: Value) -> Value {
        let op = ExpOp::new(self.ctx, x);
        self.one(&op)
    }
    pub(super) fn select(&mut self, cond: Value, a: Value, b: Value) -> Value {
        let op = SelectOp::new(self.ctx, cond, a, b);
        self.one(&op)
    }
    pub(super) fn cast(&mut self, x: Value, dtype: DType) -> Value {
        let ty = element(dtype).to_type(self.ctx);
        let op = CastOp::new(self.ctx, ty, x);
        self.one(&op)
    }
    pub(super) fn stride(&mut self, slot: usize, axis: usize) -> Value {
        let d = self.index(axis);
        let op = StrideOp::new(self.ctx, d, IndexAttr::new(slot));
        self.one(&op)
    }
    /// Reify the rounded product in a strict reduction. CubeCL's InstCombine
    /// otherwise contracts a lone mul/add into fma, which can erase overflow.
    /// Canonicalize NaN payloads in integer space; all numeric bits survive.
    pub(super) fn rounded_product(&mut self, a: Value, b: Value) -> Value {
        let p = self.mul_f(a, b);
        let uint = IntegerType::get(self.ctx, 32, Signedness::Unsigned);
        let bits = ReinterpretCastOp::new(self.ctx, uint.into(), p);
        let bits = self.one(&bits);
        let c = |s: &mut Self, n: u32| {
            let attr = IntegerAttr::new(uint, APInt::from_u32(n, bw(32)));
            let op = ConstantOp::new(s.ctx, Box::new(attr));
            s.one(&op)
        };
        let sign_mask = c(self, 0x8000_0000);
        let mag_mask = c(self, 0x7fff_ffff);
        let inf = c(self, 0x7f80_0000);
        let nan = c(self, 0x7fc0_0000);
        let sign = BitwiseAndOp::new(self.ctx, bits, sign_mask);
        let sign = self.one(&sign);
        let mag = BitwiseAndOp::new(self.ctx, bits, mag_mask);
        let mag = self.one(&mag);
        let is_nan = ULessThanOp::new(self.ctx, inf, mag);
        let is_nan = self.one(&is_nan);
        let saturated = UMinOp::new(self.ctx, mag, inf);
        let saturated = self.one(&saturated);
        let magnitude = self.select(is_nan, nan, saturated);
        let signed = BitwiseOrOp::new(self.ctx, sign, magnitude);
        let signed = self.one(&signed);
        let f32_ty = element(DType::F32).to_type(self.ctx);
        let value = ReinterpretCastOp::new(self.ctx, f32_ty, signed);
        self.one(&value)
    }
    pub(super) fn literal(&mut self, constant: Literal) -> Value {
        let ty = element(constant.dtype).to_type(self.ctx);
        let value = match constant.dtype {
            DType::F16 => f16::from_bits(constant.bits as u16).to_f64(),
            DType::BF16 => bf16::from_bits(constant.bits as u16).to_f64(),
            DType::F32 => f32::from_bits(constant.bits as u32) as f64,
            DType::F64 => f64::from_bits(constant.bits),
            _ => unreachable!(),
        };
        // WGSL does not have infinity or NaN literals.
        if !value.is_finite() {
            let width = constant.dtype.size() * 8;
            let it = IntegerType::get(self.ctx, width as u32, Signedness::Unsigned);
            let attr = IntegerAttr::new(it, APInt::from_u64(constant.bits, bw(width)));
            let c = ConstantOp::new(self.ctx, Box::new(attr));
            let c = self.one(&c);
            let op = ReinterpretCastOp::new(self.ctx, ty, c);
            return self.one(&op);
        }
        let attr = FloatAttr::from_f64(self.ctx, ty, value);
        let op = ConstantOp::new(self.ctx, Box::new(attr));
        self.one(&op)
    }
    pub(super) fn index(&mut self, x: usize) -> Value {
        let op = ConstantOp::new(self.ctx, Box::new(IndexAttr::new(x)));
        self.one(&op)
    }
    pub(super) fn builtin(&mut self, builtin: Builtin) -> Value {
        let ty = IntegerType::get(self.ctx, 32, Signedness::Unsigned).into();
        let op = ReadBuiltinOp::new(self.ctx, ty, BuiltinAttr(builtin));
        let raw = self.one(&op);
        let ty = IndexType::get(self.ctx).into();
        let op = CastOp::new(self.ctx, ty, raw);
        self.one(&op)
    }
    fn ptr(&mut self, base: Value, index: Value) -> Value {
        let op = IndexOp::maybe_checked(self.ctx, base, index, false);
        self.one(&op)
    }
    pub(super) fn load(&mut self, ptr: Value) -> Value {
        let op = LoadOp::new(self.ctx, ptr);
        self.one(&op)
    }
    pub(super) fn store(&mut self, ptr: Value, v: Value) {
        let op = StoreOp::new(self.ctx, ptr, v);
        self.insert(&op)
    }
    pub(super) fn load_at(&mut self, base: Value, index: Value) -> Value {
        let ptr = self.ptr(base, index);
        self.load(ptr)
    }
    pub(super) fn store_at(&mut self, base: Value, index: Value, v: Value) {
        let ptr = self.ptr(base, index);
        self.store(ptr, v)
    }
    fn declare(&mut self, ty: TypeHandle, space: AddressSpace, align: usize) -> Value {
        let op = DeclareVariableOp::new(
            self.ctx,
            TypeAttr::new(ty),
            AddressSpaceAttr(space),
            IndexAttr::new(align),
            None,
        );
        self.one(&op)
    }
    pub(super) fn local(&mut self, dtype: DType) -> Value {
        let ty = element(dtype).to_type(self.ctx);
        self.declare(ty, AddressSpace::Local, dtype.size())
    }
    pub(super) fn shared_f32(&mut self, n: usize) -> Value {
        let elem = element(DType::F32).to_type(self.ctx);
        let ty = cubecl_ir::types::ArrayType::get(self.ctx, elem, n);
        self.declare(ty.into(), AddressSpace::Shared, 4)
    }
    pub(super) fn sync_cube(&mut self) {
        use cubecl_ir::dialect::synchronization::{SyncOp, SyncScope, SyncScopeAttr};
        let op = SyncOp::new(self.ctx, SyncScopeAttr(SyncScope::Cube));
        self.insert(&op);
    }
    fn yield_empty(&mut self) {
        let op = YieldOp::new(self.ctx);
        self.insert(&op)
    }
    pub(super) fn finish(&mut self) {
        let op = ReturnOp::new(self.ctx);
        self.insert(&op)
    }
    pub(super) fn range(
        &mut self,
        start: Value,
        end: Value,
        step: Value,
        body: impl FnOnce(&mut Cursor<'_>, Value) -> Option<()>,
    ) -> Option<()> {
        let op = RangeLoopOp::new(self.ctx, start, end, step);
        self.insert(&op);
        let col = op.iter_var(self.ctx);
        let block = op.loop_body(self.ctx);
        let mut c = Cursor {
            ctx: self.ctx,
            block,
        };
        body(&mut c, col)?;
        c.yield_empty();
        Some(())
    }
}
