use super::*;

fn reducers(p: &LinalgIr) -> Vec<ReduceOp> {
    p.block
        .deref(&p.ctx)
        .iter(&p.ctx)
        .filter_map(|op| Operation::get_op::<ReduceOp>(op, &p.ctx))
        .collect()
}

#[test]
fn rewrites_a_complete_function_and_reaches_a_fixed_point() {
    let mut p = crate::operation_ir_to_linalg::softmax_example(3, 7, 1);
    assert_eq!(reducers(&p).len(), 2);
    neptune_optimize(&mut p).unwrap();
    let reductions = reducers(&p);
    assert_eq!(reductions.len(), 1);
    let r = &reductions[0];
    assert_eq!(r.dimensions(&p.ctx), [1]);
    let states = r.inputs(&p.ctx);
    let lift = defining::<GenericOp>(&p.ctx, states[0]).unwrap();
    assert_eq!(lift.inputs(&p.ctx).unwrap(), [p.inputs()[0]]);
    assert_eq!(
        states,
        lift.get_operation()
            .deref(&p.ctx)
            .results()
            .collect::<Vec<_>>()
    );
    let finish = defining::<GenericOp>(&p.ctx, p.output()).unwrap();
    let mut expected = vec![p.inputs()[0]];
    expected.extend(r.get_operation().deref(&p.ctx).results());
    assert_eq!(finish.inputs(&p.ctx).unwrap(), expected);
    p.verify().unwrap();
    let text = p.to_string();
    neptune_optimize(&mut p).unwrap();
    assert_eq!(p.to_string(), text);
}

#[test]
fn independent_reductions_with_a_common_output_are_not_a_pair() {
    let mut p = crate::operation_ir_to_linalg::softmax_example(4, 7, 1);
    let sum = reducers(&p).pop().unwrap();
    let x = p.inputs()[0];
    Operation::replace_operand(sum.get_operation(), &p.ctx, 0, x);
    p.verify().unwrap();
    assert_eq!(reducers(&p).len(), 2);
    assert!(reduction_candidates(&p).is_empty());
    let original = p.to_string();
    neptune_optimize(&mut p).unwrap();
    assert_eq!(p.to_string(), original);
}

#[test]
fn scaled_exponential_preserves_unproved_maps_initial_values_and_coefficients() {
    for (weight, transposed, init) in [
        (2., true, 0.),
        (2., false, 7.),
        (3., false, 0.),
        (f32::MAX, false, 0.),
    ] {
        let mut p = scaled_mass_fixture(weight, transposed, init, f32::NEG_INFINITY);
        let source = p.to_string();
        neptune_optimize(&mut p).unwrap();
        assert_eq!(source, p.to_string());
    }
}

#[test]
fn rejects_column_denominator_without_mutating_square_graph() {
    use pliron_linalg::attributes::I64ArrayAttr;
    let mut p = crate::operation_ir_to_linalg::softmax_example(8, 8, 1);
    let div = defining::<GenericOp>(&p.ctx, p.output()).unwrap();
    let sum = defining::<ReduceOp>(&p.ctx, div.inputs(&p.ctx).unwrap()[1]).unwrap();
    sum.set_attr_linalg_dimensions(&p.ctx, I64ArrayAttr::new(vec![0]));
    p.verify().unwrap();
    let original = p.to_string();
    assert_eq!(reduction_candidates(&p).len(), 1);
    neptune_optimize(&mut p).unwrap();
    assert_eq!(original, p.to_string());
}

fn scaled_mass_fixture(weight: f32, transposed: bool, init: f32, initial_max: f32) -> LinalgIr {
    let shape = [3, 3];
    let mut p = LinalgIr::new(&[&shape], &[3]).unwrap();
    let x = p.inputs()[0];
    let m = p
        .reduce(
            &[x],
            &[initial_max],
            1,
            &shape,
            Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, MaximumFOp, a[0], a[1])])),
        )
        .unwrap()[0];
    let map = if transposed { [1, 0] } else { [0, 1] };
    let contribution = p
        .generic(
            &[x, m],
            vec![dims_map(2, map), dims_map(2, [0])],
            &shape,
            1,
            Box::new(|ctx, b, a| {
                let diff = scalar!(ctx, b, SubFOp, a[0], a[1]);
                let exp = scalar!(ctx, b, ExpOp, diff);
                let c = constant(ctx, b, weight);
                Ok(vec![scalar!(ctx, b, MulFOp, c, exp)])
            }),
        )
        .unwrap()[0];
    let sum = p
        .reduce(
            &[contribution],
            &[init],
            1,
            &shape,
            Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, AddFOp, a[0], a[1])])),
        )
        .unwrap()[0];
    p.finish(sum).unwrap();
    p
}

#[test]
fn scaled_exponential_sum_executes_the_repaired_fused_scalar_body() {
    use crate::lower::run_on_device;
    use burn_backend::TensorData;
    let input = TensorData::new(
        vec![
            1000f32,
            999.,
            1000.,
            f32::NEG_INFINITY,
            3.,
            3.,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ],
        [3, 3],
    );
    for initial_max in [f32::NEG_INFINITY, f32::MIN] {
        for weight in [0.5, 1., 2.] {
            for optimize in [false, true] {
                let mut ir = scaled_mass_fixture(weight, false, 0., initial_max);
                if optimize {
                    neptune_optimize(&mut ir).unwrap();
                }
                let reductions = reducers(&ir);
                assert_eq!(reductions.len(), if optimize { 1 } else { 2 });
                if optimize {
                    assert_eq!(reductions[0].inputs(&ir.ctx).len(), 2);
                }
                let result = run_on_device(ir, [input.clone()]);
                assert!((result[0] - weight * (2. + (-1f32).exp())).abs() < 1e-6);
                assert_eq!(result[1], 2. * weight);
                if initial_max == f32::MIN {
                    assert_eq!(result[2], 0.);
                } else {
                    assert!(result[2].is_nan());
                }
            }
        }
    }
}

#[test]
fn fp32_lowering_requires_nonempty_blocks_with_exact_prefix_counts() {
    let limit = 1 << f32::MANTISSA_DIGITS;
    assert!(!exact_block_count(0));
    assert!(exact_block_count(1));
    assert!(exact_block_count(limit));
    assert!(!exact_block_count(limit + 1));
}

#[test]
fn weighted_sum_preserves_an_inline_divisor_different_from_the_axis_extent() {
    let shape = [2, 3];
    let mut p = LinalgIr::new(&[], &[2]).unwrap();
    let x = p.fill(&shape, 2.);
    let q = p.fill(&shape, 3.);
    let sum = |p: &mut LinalgIr, v| {
        p.reduce(
            &[v],
            &[0.],
            1,
            &shape,
            Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, AddFOp, a[0], a[1])])),
        )
        .unwrap()[0]
    };
    let sx = sum(&mut p, x);
    let term = p
        .generic(
            &[x, q, sx],
            vec![dims_map(2, [0, 1]), dims_map(2, [0, 1]), dims_map(2, [0])],
            &shape,
            1,
            Box::new(|ctx, b, a| {
                let two = constant(ctx, b, 2.);
                let shift = scalar!(ctx, b, DivFOp, a[2], two);
                let centered = scalar!(ctx, b, SubFOp, a[0], shift);
                Ok(vec![scalar!(ctx, b, MulFOp, centered, a[1])])
            }),
        )
        .unwrap()[0];
    let output = sum(&mut p, term);
    p.finish(output).unwrap();
    neptune_optimize(&mut p).unwrap();
    assert_eq!(reducers(&p).len(), 1);
    // Each row has three terms 3 * (2 - 6/2). Replacing 2 by the extent gives zero.
    assert_eq!(crate::lower::run_on_device(p, []), [-9., -9.]);
}

#[test]
fn fold_preserves_shared_sum_and_non_extent_divisor_on_a_leading_axis() {
    use burn_backend::TensorData;
    let shape = [3, 2];
    let mut p = LinalgIr::new(&[&shape], &[2]).unwrap();
    let x = p.inputs()[0];
    let sum = |p: &mut LinalgIr, v| {
        p.reduce(
            &[v],
            &[0.],
            0,
            &shape,
            Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, AddFOp, a[0], a[1])])),
        )
        .unwrap()[0]
    };
    let sx = sum(&mut p, x);
    let cost = p
        .generic(
            &[x, sx],
            vec![dims_map(2, [0, 1]), dims_map(2, [1])],
            &shape,
            1,
            Box::new(|ctx, b, a| {
                let two = constant(ctx, b, 2.);
                let target = scalar!(ctx, b, DivFOp, a[1], two);
                let d = scalar!(ctx, b, SubFOp, a[0], target);
                Ok(vec![scalar!(ctx, b, MulFOp, d, d)])
            }),
        )
        .unwrap()[0];
    let energy = sum(&mut p, cost);
    let both = p
        .generic(
            &[sx, energy],
            vec![dims_map(1, [0]); 2],
            &[2],
            1,
            Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, AddFOp, a[0], a[1])])),
        )
        .unwrap()[0];
    p.finish(both).unwrap();
    assert_eq!(reducers(&p).len(), 2);
    neptune_optimize(&mut p).unwrap();
    let reduced = reducers(&p);
    assert_eq!(reduced.len(), 1);
    assert_eq!(reduced[0].dimensions(&p.ctx), [0]);
    assert_eq!(reduced[0].inputs(&p.ctx).len(), 4);
    let text = p.to_string();
    neptune_optimize(&mut p).unwrap();
    assert_eq!(p.to_string(), text);
    let input = TensorData::new(vec![1f32, -2., 3., -2., 5., -2.], [3, 2]);
    // 9 + sum((x - 4.5)^2), -6 + sum((x + 3)^2).
    assert_eq!(crate::lower::run_on_device(p, [input]), [23.75, -3.]);
}
