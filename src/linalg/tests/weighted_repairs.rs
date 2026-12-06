use super::*;
use burn_backend::TensorData;

fn choose(p: &mut LinalgIr, src: Value, shape: &[i64], a: f32, b: f32) -> Value {
    p.generic(
        &[src],
        vec![dims_map(2, [0, 1])],
        shape,
        1,
        Box::new(|ctx, block, inputs| {
            let zero = constant(ctx, block, 0.);
            let sign = scalar!(ctx, block, CmpFOp, CmpFPredicate::Olt, inputs[0], zero);
            let neg = constant(ctx, block, a);
            let pos = constant(ctx, block, b);
            Ok(vec![scalar!(ctx, block, SelectOp, sign, neg, pos)])
        }),
    )
    .unwrap()[0]
}

fn sum(p: &mut LinalgIr, v: Value, shape: &[i64], init: f32) -> Value {
    p.reduce(
        &[v],
        &[init],
        1,
        shape,
        Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, AddFOp, a[0], a[1])])),
    )
    .unwrap()[0]
}

fn fixture(
    cols: i64,
    samples: Option<[f32; 2]>,
    weights: [f32; 2],
    init: f32,
    wrong_sample: bool,
    existing_q: bool,
) -> LinalgIr {
    let shape = [2, cols];
    let mut p = LinalgIr::new(&[&shape, &shape], &[2]).unwrap();
    let [a, b]: [Value; 2] = p.inputs().try_into().unwrap();
    let x = match samples {
        Some([low, high]) => choose(&mut p, a, &shape, low, high),
        None => a,
    };
    let sx = sum(&mut p, x, &shape, 0.);
    let mean = p
        .generic(
            &[sx],
            vec![dims_map(1, [0])],
            &[2],
            1,
            Box::new(|ctx, b, a| {
                let n = constant(ctx, b, cols as f32);
                Ok(vec![scalar!(ctx, b, DivFOp, a[0], n)])
            }),
        )
        .unwrap()[0];
    // q is deliberately defined after sum(x) and mean.
    let q = choose(&mut p, b, &shape, weights[0], weights[1]);
    let current = if wrong_sample { q } else { x };
    let weighted = if existing_q {
        p.generic(
            &[q, current, mean],
            vec![dims_map(2, [0, 1]), dims_map(2, [0, 1]), dims_map(2, [0])],
            &shape,
            1,
            Box::new(|ctx, b, a| {
                let centered = scalar!(ctx, b, SubFOp, a[1], a[2]);
                Ok(vec![scalar!(ctx, b, MulFOp, a[0], centered)])
            }),
        )
        .unwrap()[0]
    } else {
        let centered = p
            .generic(
                &[current, mean],
                vec![dims_map(2, [0, 1]), dims_map(2, [0])],
                &shape,
                1,
                Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, SubFOp, a[0], a[1])])),
            )
            .unwrap()[0];
        p.generic(
            &[q, centered],
            vec![dims_map(2, [0, 1]); 2],
            &shape,
            1,
            Box::new(|ctx, b, a| Ok(vec![scalar!(ctx, b, MulFOp, a[0], a[1])])),
        )
        .unwrap()[0]
    };
    let u = sum(&mut p, weighted, &shape, init);
    let output = if existing_q {
        let sq = sum(&mut p, q, &shape, 0.);
        p.generic(
            &[u, sq, mean],
            vec![dims_map(1, [0]); 3],
            &[2],
            1,
            Box::new(|ctx, b, a| {
                let t = scalar!(ctx, b, AddFOp, a[0], a[1]);
                Ok(vec![scalar!(ctx, b, AddFOp, t, a[2])])
            }),
        )
        .unwrap()[0]
    } else {
        u
    };
    p.finish(output).unwrap();
    p
}

fn execute(ir: LinalgIr, inputs: [Vec<f32>; 2]) -> Vec<f32> {
    crate::lower::run_on_device(
        ir,
        inputs.map(|v| {
            let cols = v.len() / 2;
            TensorData::new(v, [2, cols])
        }),
    )
}

#[test]
fn generated_and_shared_q_both_match_original_and_hand_computed_values_on_device() {
    for share in [false, true] {
        let build = || fixture(3, Some([-3., 6.]), [-2., 5.], 0., false, share);
        let inputs = [
            vec![-1., 1., 1., 1., -1., -1.],
            vec![1., -1., 1., 1., 1., -1.],
        ];
        let expected = if share { [-10., 29.] } else { [-21., 21.] };
        assert_eq!(execute(build(), inputs.clone()), expected);
        let mut ir = build();
        neptune_optimize(&mut ir).unwrap();
        let reduced: Vec<_> = ir
            .block
            .deref(&ir.ctx)
            .iter(&ir.ctx)
            .filter_map(|op| Operation::get_op::<ReduceOp>(op, &ir.ctx))
            .collect();
        assert_eq!(reduced.len(), 1);
        assert_eq!(reduced[0].inputs(&ir.ctx).len(), 3);
        let after = ir.to_string();
        neptune_optimize(&mut ir).unwrap();
        assert_eq!(ir.to_string(), after);
        assert_eq!(execute(ir, inputs), expected);
    }
}

#[test]
fn leaves_unproved_arithmetic_and_mismatched_statistics_in_place() {
    for mut p in [
        fixture(3, None, [-2., 5.], 0., false, false),
        fixture(3, Some([-3., 6.]), [-2., 5.], 1., false, false),
        fixture(3, Some([-3., 6.]), [-2., 5.], 0., true, false),
        fixture(3, Some([0., 1.]), [-2., 5.], 0., false, false), // mean can be 1/3
        fixture(4, Some([f32::MAX; 2]), [1.; 2], 0., false, false),
    ] {
        let original = p.to_string();
        neptune_optimize(&mut p).unwrap();
        assert_eq!(p.to_string(), original);
    }
}

#[test]
fn wrong_mean_axis_in_a_square_tensor_does_not_fuse() {
    use pliron_linalg::attributes::I64ArrayAttr;
    let mut ir = fixture(2, Some([-3., 6.]), [-2., 5.], 0., false, false);
    let sum_x = ir
        .block
        .deref(&ir.ctx)
        .iter(&ir.ctx)
        .find_map(|op| Operation::get_op::<ReduceOp>(op, &ir.ctx))
        .unwrap();
    sum_x.set_attr_linalg_dimensions(&ir.ctx, I64ArrayAttr::new(vec![0]));
    ir.verify().unwrap();
    let before = ir.to_string();
    neptune_optimize(&mut ir).unwrap();
    assert_eq!(ir.to_string(), before);
}

#[test]
fn all_negative_zero_products_still_sum_to_positive_zero() {
    let mut ir = fixture(3, Some([1.; 2]), [-2.; 2], 0., false, false);
    let before = ir.to_string();
    neptune_optimize(&mut ir).unwrap();
    assert_ne!(ir.to_string(), before);
    let result = execute(ir, [vec![1.; 6], vec![1.; 6]]);
    assert_eq!(
        result.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        [0, 0]
    );
}

#[test]
fn finite_cancellation_preserves_burn_rounded_mean() {
    // sum(x)/4 rounds to 2^23. Direct centering keeps the two +1
    // residuals; sum(x) - 4*(sum(x)/4) would lose both.
    let a = 2f32.powi(23);
    let mut ir = fixture(4, Some([a, a + 1.]), [1.; 2], 0., false, false);
    let before = ir.to_string();
    neptune_optimize(&mut ir).unwrap();
    assert_eq!(ir.to_string(), before);
    let signs = vec![-1., -1., 1., 1., -1., -1., 1., 1.];
    assert_eq!(execute(ir, [signs, vec![1.; 8]]), [2., 2.]);
}

#[test]
fn overflowing_auxiliary_with_zero_centered_terms_keeps_exact_finite_output() {
    let mut ir = fixture(4, Some([1.; 2]), [2f32.powi(126); 2], 0., false, false);
    let before = ir.to_string();
    neptune_optimize(&mut ir).unwrap();
    assert_eq!(ir.to_string(), before);
    let result = execute(ir, [vec![1.; 8], vec![1.; 8]]);
    assert_eq!(
        result.into_iter().map(f32::to_bits).collect::<Vec<_>>(),
        [0, 0]
    );
}
