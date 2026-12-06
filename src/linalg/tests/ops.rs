use super::*;
use crate::linalg::neptune_optimize;
use pliron_linalg::{
    ops::ReduceOp,
    pliron::{linked_list::ContainsLinkedList, operation::Operation},
};

#[test]
fn standard_attention_accepts_rectangular_cross_attention_and_different_value_width() {
    let q = [2, 3, 5, 7];
    let k = [2, 3, 11, 7];
    let v = [2, 3, 11, 13];
    let output = [2, 3, 5, 13];
    for ty in [ElementType::F32, ElementType::F16, ElementType::Bf16] {
        let mut ir =
            LinalgIr::new_signature(&[(&q, ty), (&k, ty), (&v, ty)], (&output, ty)).unwrap();
        let args = ir.inputs();
        let y = attention(&mut ir, args[0], args[1], args[2], Some(0.75)).unwrap();
        ir.finish(y).unwrap();
        assert_eq!(parts(&ir, y).unwrap(), (output.into(), ty));
        let count = |p: &LinalgIr| {
            p.block
                .deref(&p.ctx)
                .iter(&p.ctx)
                .filter(|&op| Operation::is_op::<ReduceOp>(op, &p.ctx))
                .count()
        };
        assert_eq!(count(&ir), 2);
        let raw = ir.to_string();
        assert_eq!(raw.contains("arith.truncf"), ty != ElementType::F32);
        neptune_optimize(&mut ir).unwrap();
        assert_eq!(count(&ir), 1);
        ir.verify().unwrap();
    }
}

#[test]
fn batched_matmul_aligns_and_broadcasts_batch_dimensions() {
    let a = [2, 1, 3, 7];
    let b = [5, 7, 11];
    let y = [2, 5, 3, 11];
    let ty = ElementType::F32;
    let mut ir = LinalgIr::new_signature(&[(&a, ty), (&b, ty)], (&y, ty)).unwrap();
    let args = ir.inputs();
    let out = contract(&mut ir, args[0], args[1], false).unwrap();
    ir.finish(out).unwrap();
    let op = Operation::get_op::<GenericOp>(out.defining_op().unwrap(), &ir.ctx).unwrap();
    let maps = op.indexing_maps(&ir.ctx);
    assert_eq!(
        maps[0].results,
        [
            AffineExpr::dimension(0),
            AffineExpr::constant(0),
            AffineExpr::dimension(2),
            AffineExpr::dimension(4)
        ]
    );
    assert_eq!(maps[1], dims_map(5, [1, 4, 3]));
    assert_eq!(maps[2], dims_map(5, 0..4));
    assert_eq!(parts(&ir, out).unwrap(), (y.into(), ty));
}

#[test]
fn mismatched_contraction_dimension_declines_before_ir_mutation() {
    let a = [2, 3];
    let b = [4, 5];
    let y = [2, 5];
    let mut ir = LinalgIr::new(&[&a, &b], &y).unwrap();
    let args = ir.inputs();
    assert!(contract(&mut ir, args[0], args[1], false).is_err());
    assert!(ir.block.deref(&ir.ctx).iter(&ir.ctx).next().is_none());
}
