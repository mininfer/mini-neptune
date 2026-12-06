//! Construct, verify and print the native Linalg IR for a tensor function.

mod fusion;
pub(crate) use fusion::{fuse_elementwise, fuse_for_dispatch};
mod ops;
pub(crate) use ops::{attention, contract};
mod neptune_opt;
mod utils;
pub use neptune_opt::neptune_optimize;
pub(crate) use neptune_opt::reassociate_materialized_sums;
use std::fmt;
pub use utils::dims_map;

use pliron_linalg::{
    Result,
    attributes::IteratorType,
    ops::{BodyBuilder, FillOp, GenericOp, ReduceOp},
    pliron::{
        basic_block::BasicBlock,
        builtin::{
            op_interfaces::{IsTerminatorInterface, NResultsInterface, SingleBlockRegionInterface},
            ops::{FuncOp, ModuleOp},
            types::FunctionType,
        },
        context::{Context, Ptr},
        derive::pliron_op,
        ident,
        op::Op,
        operation::{Operation, verify_operation},
        printable::Printable,
        r#type::{TypeHandle, Typed},
        value::Value,
    },
    pliron_arith::ops::ConstantOp,
    pliron_mlir_builtin::{
        attributes::AffineMap,
        types::{ElementType, TensorType},
    },
};
use pliron_tensor::ops::EmptyOp;

// The pliron builtin function has no return op of its own.
#[pliron_op(
    name = "func.return",
    format = "operands(CharSpace(`,`))",
    verifier = "succ",
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
)]
struct ReturnOp;

/// A tensor SSA function. Storage and execution geometry belong to the caller.
pub struct LinalgIr {
    pub ctx: Context,
    pub module: Ptr<Operation>,
    pub block: Ptr<BasicBlock>,
    result_type: TypeHandle,
}

impl fmt::Display for LinalgIr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.module.disp(&self.ctx))
    }
}

fn invalid(reason: &'static str) -> pliron::result::Error {
    pliron::input_error!(pliron::location::Location::Unknown, "{reason}")
}

impl LinalgIr {
    #[cfg(test)]
    pub(crate) fn new(input_shapes: &[&[i64]], result_shape: &[i64]) -> Result<Self> {
        let inputs: Vec<_> = input_shapes
            .iter()
            .map(|&shape| (shape, ElementType::F32))
            .collect();
        Self::new_signature(&inputs, (result_shape, ElementType::F32))
    }

    pub(crate) fn new_signature(
        inputs: &[(&[i64], ElementType)],
        result: (&[i64], ElementType),
    ) -> Result<Self> {
        let mut ctx = Context::new();
        if inputs
            .iter()
            .chain([&result])
            .flat_map(|(shape, _)| shape.iter())
            .any(|&n| n <= 0)
        {
            return Err(invalid("unsupported empty tensor"));
        }
        let tensor = |(shape, element): (&[i64], ElementType)| {
            TensorType::from_element(&ctx, element.native(&ctx), shape.to_vec())
        };
        let result_type = tensor(result);
        let ty = FunctionType::get(
            &ctx,
            inputs.iter().copied().map(tensor).collect(),
            vec![result_type],
        );
        let module = ModuleOp::new(&mut ctx, ident!("neptune"));
        let function = FuncOp::new(&mut ctx, ident!("region"), ty);
        function
            .get_operation()
            .insert_at_back(module.get_body(&ctx, 0), &ctx);
        let block = function.get_entry_block(&ctx);
        Ok(Self {
            result_type,
            ctx,
            module: module.get_operation(),
            block,
        })
    }

    pub(crate) fn inputs(&self) -> Vec<Value> {
        self.block.deref(&self.ctx).arguments().collect()
    }

    pub(crate) fn finish(&mut self, output: Value) -> Result<()> {
        Operation::new(
            &mut self.ctx,
            ReturnOp::get_concrete_op_info(),
            vec![],
            vec![output],
            vec![],
            0,
        )
        .insert_at_back(self.block, &self.ctx);
        self.verify()
    }

    pub fn output(&self) -> Value {
        let term = self
            .block
            .deref(&self.ctx)
            .get_terminator(&self.ctx)
            .expect("verified function return");
        term.deref(&self.ctx).get_operand(0)
    }

    pub fn verify(&self) -> Result<()> {
        verify_operation(self.module, &self.ctx)?;
        let term = self
            .block
            .deref(&self.ctx)
            .get_terminator(&self.ctx)
            .ok_or_else(|| invalid("function needs a terminator"))?;
        if !Operation::is_op::<ReturnOp>(term, &self.ctx)
            || term.deref(&self.ctx).get_num_operands() != 1
            || self.output().get_type(&self.ctx) != self.result_type
        {
            return Err(invalid(
                "return value differs from declared function result type",
            ));
        }
        Ok(())
    }

    pub(crate) fn insert(&self, ptr: Ptr<Operation>) {
        if let Some(ret) = self.block.deref(&self.ctx).get_terminator(&self.ctx) {
            ptr.insert_before(&self.ctx, ret);
        } else {
            ptr.insert_at_back(self.block, &self.ctx);
        }
    }

    pub(crate) fn empty_typed(&mut self, shape: &[i64], element: ElementType) -> Value {
        let ty = TensorType::from_element(&self.ctx, element.native(&self.ctx), shape.to_vec());
        let op = EmptyOp::new(&mut self.ctx, ty, vec![]).get_operation();
        self.insert(op);
        op.deref(&self.ctx).get_result(0)
    }

    pub(crate) fn fill(&mut self, shape: &[i64], value: f32) -> Value {
        let empty = self.empty_typed(shape, ElementType::F32);
        let c = ConstantOp::f32(&mut self.ctx, value).get_operation();
        self.insert(c);
        let v = c.deref(&self.ctx).get_result(0);
        let fill = FillOp::new(&mut self.ctx, vec![v], empty).get_operation();
        self.insert(fill);
        fill.deref(&self.ctx).get_result(0)
    }

    pub(super) fn generic(
        &mut self,
        inputs: &[Value],
        maps: Vec<AffineMap>,
        shape: &[i64],
        n_results: usize,
        body: Box<BodyBuilder<'_>>,
    ) -> Result<Vec<Value>> {
        let outs = (0..n_results)
            .map(|_| self.empty_typed(shape, ElementType::F32))
            .collect();
        let mut maps = maps;
        maps.extend((0..n_results).map(|_| utils::dims_map(shape.len(), 0..shape.len())));
        let op = GenericOp::build(
            &mut self.ctx,
            inputs.to_vec(),
            outs,
            maps,
            vec![IteratorType::Parallel; shape.len()],
            body,
        )?
        .get_operation();
        self.insert(op);
        Ok(op.deref(&self.ctx).results().collect())
    }

    pub(super) fn reduce(
        &mut self,
        inputs: &[Value],
        initial: &[f32],
        axis: usize,
        shape: &[i64],
        body: Box<BodyBuilder<'_>>,
    ) -> Result<Vec<Value>> {
        let out_shape: Vec<_> = shape
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (i != axis).then_some(d))
            .collect();
        let outs = initial.iter().map(|&k| self.fill(&out_shape, k)).collect();
        let op = ReduceOp::build(
            &mut self.ctx,
            inputs.to_vec(),
            outs,
            vec![axis as i64],
            body,
        )?
        .get_operation();
        self.insert(op);
        Ok(op.deref(&self.ctx).results().collect())
    }
}
