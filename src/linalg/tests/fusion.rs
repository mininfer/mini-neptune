use super::*;
use pliron_linalg::pliron_arith::ops::{AddFOp, MulFOp, SubFOp};

fn push(ctx: &mut Context, block: Ptr<BasicBlock>, op: impl Op) -> Value {
    let op = op.get_operation();
    op.insert_at_back(block, ctx);
    op.deref(ctx).get_result(0)
}

#[test]
fn pointwise_fusion_composes_transpose_and_row_broadcast() {
    let mut p = LinalgIr::new(&[&[2, 3], &[3]], &[3, 2]).unwrap();
    let args = p.inputs();
    let t = p
        .generic(
            &[args[0]],
            vec![dims_map(2, [1, 0])],
            &[3, 2],
            1,
            Box::new(|_, _, a| Ok(vec![a[0]])),
        )
        .unwrap()[0];
    let out = p
        .generic(
            &[t, args[1]],
            vec![dims_map(2, [0, 1]), dims_map(2, [0])],
            &[3, 2],
            1,
            Box::new(|ctx, b, a| {
                let op = AddFOp::new(ctx, a[0], a[1]);
                Ok(vec![push(ctx, b, op)])
            }),
        )
        .unwrap()[0];
    p.finish(out).unwrap();
    fuse_elementwise(&mut p).unwrap();
    let g = Operation::get_op::<GenericOp>(p.output().defining_op().unwrap(), &p.ctx).unwrap();
    assert_eq!(g.inputs(&p.ctx).unwrap(), args);
    assert_eq!(
        g.indexing_maps(&p.ctx),
        [dims_map(2, [1, 0]), dims_map(2, [0]), dims_map(2, [0, 1])]
    );
    assert_eq!(p.to_string().matches(" = linalg.generic ").count(), 1);
}

#[test]
fn same_value_at_two_coordinates_keeps_the_original_producer() {
    let mut p = LinalgIr::new(&[&[3, 3]], &[3, 3]).unwrap();
    let x = p.inputs()[0];
    let sq = p
        .generic(
            &[x],
            vec![dims_map(2, [0, 1])],
            &[3, 3],
            1,
            Box::new(|ctx, b, a| {
                let op = MulFOp::new(ctx, a[0], a[0]);
                Ok(vec![push(ctx, b, op)])
            }),
        )
        .unwrap()[0];
    let y = p
        .generic(
            &[sq, sq],
            vec![dims_map(2, [0, 1]), dims_map(2, [1, 0])],
            &[3, 3],
            1,
            Box::new(|ctx, b, a| {
                let op = AddFOp::new(ctx, a[0], a[1]);
                Ok(vec![push(ctx, b, op)])
            }),
        )
        .unwrap()[0];
    p.finish(y).unwrap();
    let orig = p.to_string();
    fuse_for_dispatch(&mut p).unwrap();
    assert_eq!(p.to_string(), orig);
}

#[test]
fn multiple_yields_fuse_into_ordered_reduction_with_nonzero_initial_values() {
    use burn_backend::TensorData;
    let mut p = LinalgIr::new(&[&[2, 3]], &[2]).unwrap();
    let x = p.inputs()[0];
    let pair = p
        .generic(
            &[x],
            vec![dims_map(2, [0, 1])],
            &[2, 3],
            2,
            Box::new(|ctx, b, a| {
                let sq = MulFOp::new(ctx, a[0], a[0]);
                Ok(vec![push(ctx, b, sq), a[0]])
            }),
        )
        .unwrap();
    let row = p
        .reduce(
            &pair,
            &[7., 1.],
            1,
            &[2, 3],
            Box::new(|ctx, b, a| {
                let sum = AddFOp::new(ctx, a[2], a[0]);
                let sum = push(ctx, b, sum);
                let twice = AddFOp::new(ctx, a[3], a[3]);
                let twice = push(ctx, b, twice);
                let next = AddFOp::new(ctx, twice, a[1]);
                Ok(vec![sum, push(ctx, b, next)])
            }),
        )
        .unwrap();
    let y = p
        .generic(
            &row,
            vec![dims_map(1, [0]); 2],
            &[2],
            1,
            Box::new(|ctx, b, a| {
                let op = SubFOp::new(ctx, a[0], a[1]);
                Ok(vec![push(ctx, b, op)])
            }),
        )
        .unwrap()[0];
    p.finish(y).unwrap();
    fuse_for_dispatch(&mut p).unwrap();
    assert!(!p.to_string().contains(" = linalg.reduce "));
    assert_eq!(p.to_string().matches(" = linalg.generic ").count(), 2);
    let data = TensorData::new(vec![-2f32, 3., 4., 1., 8., -3.], [2, 3]);
    assert_eq!(crate::lower::run_on_device(p, [data]), [26., 56.]);
}

#[test]
fn inexpensive_map_can_feed_two_independent_reductions_without_a_buffer() {
    let mut p = LinalgIr::new(&[&[5, 5]], &[5]).unwrap();
    let x = p.inputs()[0];
    let sq = p
        .generic(
            &[x],
            vec![dims_map(2, [0, 1])],
            &[5, 5],
            1,
            Box::new(|ctx, b, a| {
                let op = MulFOp::new(ctx, a[0], a[0]);
                Ok(vec![push(ctx, b, op)])
            }),
        )
        .unwrap()[0];
    let mut sums = Vec::new();
    for axis in [0, 1] {
        let y = p
            .reduce(
                &[sq],
                &[0.],
                axis,
                &[5, 5],
                Box::new(|ctx, b, a| {
                    let op = AddFOp::new(ctx, a[0], a[1]);
                    Ok(vec![push(ctx, b, op)])
                }),
            )
            .unwrap()[0];
        sums.push(y);
    }
    let y = p
        .generic(
            &sums,
            vec![dims_map(1, [0]); 2],
            &[5],
            1,
            Box::new(|ctx, b, a| {
                let op = SubFOp::new(ctx, a[0], a[1]);
                Ok(vec![push(ctx, b, op)])
            }),
        )
        .unwrap()[0];
    p.finish(y).unwrap();
    fuse_for_dispatch(&mut p).unwrap();
    let g = Operation::get_op::<GenericOp>(p.output().defining_op().unwrap(), &p.ctx).unwrap();
    for val in g.inputs(&p.ctx).unwrap() {
        let reduced = Operation::get_op::<GenericOp>(val.defining_op().unwrap(), &p.ctx).unwrap();
        assert_eq!(reduced.inputs(&p.ctx).unwrap(), [x]);
        assert!(reduced.iterator_types(&p.ctx).contains(&Reduction));
    }
    assert_eq!(p.to_string().matches(" = linalg.generic ").count(), 3);
}
