use super::{Executable, loops::tensor_shape};
use crate::linalg::{LinalgIr, dims_map};
use burn_backend::{TensorData, ops::FloatTensorOps, read_sync};
use burn_cubecl::CubeBackend;
use burn_ir::{BackendIr, TensorHandle};
use burn_std::Shape;
use pliron_linalg::{
    attributes::IteratorType::{Parallel, Reduction},
    ops::GenericOp,
    pliron::{op::Op, value::Value},
    pliron_arith::ops::{AddFOp, MulFOp, SubFOp},
};

pub(crate) fn run_on_device(
    ir: LinalgIr,
    inputs: impl IntoIterator<Item = TensorData>,
) -> Vec<f32> {
    let shape = Shape::from(tensor_shape(&ir, ir.output()).unwrap());
    let device = crate::utils::cube_device();
    let executable = Executable::compile(ir, &device).unwrap();
    let inputs = inputs
        .into_iter()
        .map(|data| CubeBackend::float_from_data(data, &device).into())
        .collect();
    let handle = executable.launch(inputs).unwrap();
    let out = CubeBackend::float_tensor(TensorHandle { handle, shape });
    read_sync(CubeBackend::float_into_data(out))
        .unwrap()
        .try_to_vec()
        .unwrap()
}

#[test]
fn pointwise_transpose_without_any_reducer() {
    let mut ir = LinalgIr::new(&[&[2, 3]], &[3, 2]).unwrap();
    let inputs = ir.inputs();
    let transposed = ir
        .generic(
            &inputs,
            vec![dims_map(2, [1, 0])],
            &[3, 2],
            1,
            Box::new(|_, _, args| Ok(vec![args[0]])),
        )
        .unwrap()[0];
    ir.finish(transposed).unwrap();
    let x = TensorData::new(vec![1f32, 2., 3., 4., 5., 6.], [2, 3]);
    assert_eq!(run_on_device(ir, [x]), [1., 4., 2., 5., 3., 6.]);
}

#[test]
fn projected_generic_and_tuple_reduce_use_the_actual_initial_values() {
    let mut p = LinalgIr::new(&[&[2, 3], &[3]], &[2]).unwrap();
    let [x, bias]: [Value; 2] = p.inputs().try_into().unwrap();
    // For each column, subtract the samples from its own original bias.
    let op = GenericOp::build(
        &mut p.ctx,
        vec![x],
        vec![bias],
        vec![dims_map(2, [0, 1]), dims_map(2, [1])],
        vec![Reduction, Parallel],
        Box::new(|ctx, b, a| {
            let op = SubFOp::new(ctx, a[1], a[0]).get_operation();
            op.insert_at_back(b, ctx);
            Ok(vec![op.deref(ctx).get_result(0)])
        }),
    )
    .unwrap()
    .get_operation();
    op.insert_at_back(p.block, &p.ctx);
    let col = op.deref(&p.ctx).get_result(0);
    let centered = p
        .generic(
            &[x, col],
            vec![dims_map(2, [0, 1]), dims_map(2, [1])],
            &[2, 3],
            1,
            Box::new(|ctx, b, a| {
                let op = SubFOp::new(ctx, a[0], a[1]).get_operation();
                op.insert_at_back(b, ctx);
                Ok(vec![op.deref(ctx).get_result(0)])
            }),
        )
        .unwrap()[0];
    let sums = p
        .reduce(
            &[x, centered],
            &[7., -3.],
            1,
            &[2, 3],
            Box::new(|ctx, b, a| {
                let left = AddFOp::new(ctx, a[0], a[2]).get_operation();
                left.insert_at_back(b, ctx);
                let right = AddFOp::new(ctx, a[1], a[3]).get_operation();
                right.insert_at_back(b, ctx);
                Ok(vec![
                    left.deref(ctx).get_result(0),
                    right.deref(ctx).get_result(0),
                ])
            }),
        )
        .unwrap();
    let output = p
        .generic(
            &sums,
            vec![dims_map(1, [0]); 2],
            &[2],
            1,
            Box::new(|ctx, b, a| {
                let op = AddFOp::new(ctx, a[0], a[1]).get_operation();
                op.insert_at_back(b, ctx);
                Ok(vec![op.deref(ctx).get_result(0)])
            }),
        )
        .unwrap()[0];
    p.finish(output).unwrap();
    let x = TensorData::new(vec![1f32, 2., 3., 4., 5., 6.], [2, 3]);
    let bias = TensorData::new(vec![7f32, 11., 13.], [3]);
    assert_eq!(run_on_device(p, [x, bias]), [6., 24.]);
}

#[test]
fn contraction_accumulates_into_each_destination_element() {
    // C[m,n] += A[m,k] * B[k,n]. The three inputs have different shapes.
    let mut ir = LinalgIr::new(&[&[2, 3], &[3, 2], &[2, 2]], &[2, 2]).unwrap();
    let [a, b, c]: [Value; 3] = ir.inputs().try_into().unwrap();
    let matmul = GenericOp::build(
        &mut ir.ctx,
        vec![a, b],
        vec![c],
        vec![
            dims_map(3, [0, 2]),
            dims_map(3, [2, 1]),
            dims_map(3, [0, 1]),
        ],
        vec![Parallel, Parallel, Reduction],
        Box::new(|ctx, block, args| {
            let product = MulFOp::new(ctx, args[0], args[1]).get_operation();
            product.insert_at_back(block, ctx);
            let product = product.deref(ctx).get_result(0);
            let sum = AddFOp::new(ctx, args[2], product).get_operation();
            sum.insert_at_back(block, ctx);
            Ok(vec![sum.deref(ctx).get_result(0)])
        }),
    )
    .unwrap()
    .get_operation();
    matmul.insert_at_back(ir.block, &ir.ctx);
    let result = matmul.deref(&ir.ctx).get_result(0);
    ir.finish(result).unwrap();

    let a = TensorData::new(vec![1f32, 2., 3., 4., 5., 6.], [2, 3]);
    let b = TensorData::new(vec![1f32, 0., 0., 1., 1., 2.], [3, 2]);
    let c = TensorData::new(vec![7f32, 8., 9., 10.], [2, 2]);
    assert_eq!(run_on_device(ir, [a, b, c]), [11., 16., 19., 27.]);
}

#[test]
fn ordered_fold_distinguishes_reversed_samples() {
    use pliron_linalg::pliron_arith::ops::ConstantOp;
    let mut ir = LinalgIr::new(&[&[2, 3]], &[2]).unwrap();
    let x = ir.inputs();
    // Starting at zero, 2*acc+x yields 11 for [1,2,3] and 17 for its reverse.
    let y = ir
        .reduce(
            &x,
            &[0.],
            1,
            &[2, 3],
            Box::new(|ctx, b, args| {
                let two = ConstantOp::f32(ctx, 2.).get_operation();
                two.insert_at_back(b, ctx);
                let two = two.deref(ctx).get_result(0);
                let twice = MulFOp::new(ctx, two, args[1]).get_operation();
                twice.insert_at_back(b, ctx);
                let twice = twice.deref(ctx).get_result(0);
                let next = AddFOp::new(ctx, twice, args[0]).get_operation();
                next.insert_at_back(b, ctx);
                Ok(vec![next.deref(ctx).get_result(0)])
            }),
        )
        .unwrap()[0];
    ir.finish(y).unwrap();
    let x = TensorData::new(vec![1f32, 2., 3., 3., 2., 1.], [2, 3]);
    assert_eq!(run_on_device(ir, [x]), [11., 17.]);
}

#[test]
fn batched_matrix_product_uses_the_library_for_singleton_broadcast() {
    use crate::linalg::contract;
    let mut ir = LinalgIr::new(&[&[2, 2, 3], &[1, 4, 3]], &[2, 2, 4]).unwrap();
    let [a, b] = ir.inputs().try_into().unwrap();
    let y = contract(&mut ir, a, b, true).unwrap();
    ir.finish(y).unwrap();
    let device = crate::utils::cube_device();
    let exec = Executable::compile(ir, &device).unwrap();
    assert_eq!(
        exec.dispatches()
            .filter(|name| *name == "cubecl.matmul")
            .count(),
        1
    );
    assert_eq!(
        exec.dispatches()
            .filter(|name| *name == "cubek.reduce.maxabs")
            .count(),
        2
    );
    let av = vec![1f32, 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.];
    let bv = vec![1f32, 0., 0., 0., 1., 0., 0., 0., 1., 1., 1., 1.];
    let out = exec
        .launch(vec![
            CubeBackend::float_from_data(TensorData::new(av, [2, 2, 3]), &device).into(),
            CubeBackend::float_from_data(TensorData::new(bv, [1, 4, 3]), &device).into(),
        ])
        .unwrap();
    let tensor = CubeBackend::float_tensor(TensorHandle {
        handle: out,
        shape: Shape::new([2, 2, 4]),
    });
    let got = read_sync(CubeBackend::float_into_data(tensor))
        .unwrap()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(
        got,
        [
            1., 2., 3., 6., 4., 5., 6., 15., 7., 8., 9., 24., 10., 11., 12., 33.
        ]
    );
}

#[test]
fn projected_matmul_reduction_slices_a_prime_free_axis_and_writes_the_tail() {
    use crate::linalg::contract;
    let rows = 137;
    let mut ir = LinalgIr::new(&[&[rows, 4], &[4, 64]], &[rows]).unwrap();
    let [x, w] = ir.inputs().try_into().unwrap();
    let matrix = contract(&mut ir, x, w, false).unwrap();
    let sum = ir
        .reduce(
            &[matrix],
            &[0.],
            1,
            &[rows, 64],
            Box::new(|ctx, b, a| {
                let op = AddFOp::new(ctx, a[0], a[1]).get_operation();
                op.insert_at_back(b, ctx);
                Ok(vec![op.deref(ctx).get_result(0)])
            }),
        )
        .unwrap()[0];
    ir.finish(sum).unwrap();
    let dev = crate::utils::cube_device();
    let exec = Executable::compile_with_budget(ir, &dev, Some(64 * 64 * 4)).unwrap();
    let tile = exec
        .tiling
        .as_ref()
        .expect("intermediate exceeds the budget");
    assert_eq!((tile.extent, tile.chunk), (137, 64));
    assert_eq!(&tile.tensors[..2], &[Some(0), None]);
    assert_eq!(
        exec.dispatches()
            .filter(|&name| name == "cubecl.matmul")
            .count(),
        3
    );
    assert_eq!(
        exec.dispatches()
            .filter(|&name| name == "cubek.reduce.maxabs")
            .count(),
        6
    );
    let x: Vec<_> = (0..rows).flat_map(|r| [r as f32, 0., 0., 0.]).collect();
    let w: Vec<_> = (0..256)
        .map(|c| if c < 64 { (c + 1) as f32 } else { 0. })
        .collect();
    let out = exec
        .launch(vec![
            CubeBackend::float_from_data(TensorData::new(x, [rows as usize, 4]), &dev).into(),
            CubeBackend::float_from_data(TensorData::new(w, [4, 64]), &dev).into(),
        ])
        .unwrap();
    let result = CubeBackend::float_tensor(TensorHandle {
        handle: out,
        shape: Shape::new([rows as usize]),
    });
    let actual = read_sync(CubeBackend::float_into_data(result))
        .unwrap()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(
        actual,
        (0..rows).map(|r| 2080. * r as f32).collect::<Vec<_>>()
    );
}

#[test]
fn plane_reduction_follows_the_combiner_and_applies_init_once() {
    use cubecl_ir::features::Plane;
    use pliron_linalg::pliron_arith::{
        attributes::FastMathFlags,
        ops::{MaximumFOp, MinimumFOp},
    };
    let device = crate::utils::cube_device();
    let props = device.client().properties().clone();
    let w = props.hardware.plane_size_min as usize;
    let parallel = w > 1
        && w.is_power_of_two()
        && w == props.hardware.plane_size_max as usize
        && (128.min(props.hardware.max_units_per_cube as usize)).is_multiple_of(w)
        && props.features.plane.contains(Plane::Ops);
    let n = 131;
    for kind in ["sum", "strict sum", "max", "min"] {
        let mut ir = LinalgIr::new(&[&[3, n]], &[3]).unwrap();
        let args = ir.inputs();
        let vals = ir
            .reduce(
                &args,
                &[7.],
                1,
                &[3, n],
                Box::new(|ctx, b, a| {
                    let op = match kind {
                        "sum" | "strict sum" => {
                            let op = AddFOp::new(ctx, a[0], a[1]);
                            if kind == "sum" {
                                op.set_fastmath(ctx, FastMathFlags::REASSOC);
                            }
                            op.get_operation()
                        }
                        "max" => MaximumFOp::new(ctx, a[0], a[1]).get_operation(),
                        _ => MinimumFOp::new(ctx, a[0], a[1]).get_operation(),
                    };
                    op.insert_at_back(b, ctx);
                    Ok(vec![op.deref(ctx).get_result(0)])
                }),
            )
            .unwrap();
        ir.finish(vals[0]).unwrap();
        let ex = Executable::compile(ir, &device).unwrap();
        assert_eq!(
            ex.dispatches().collect::<Vec<_>>(),
            [if parallel && kind != "strict sum" {
                "neptune_linalg_plane_reduce"
            } else {
                "neptune_linalg_loops"
            }]
        );
        let mut values: Vec<f32> = (0..n * 3).map(|i| (i % 19) as f32 - 11.).collect();
        values[(n - 1) as usize] = 75.;
        values[(2 * n - 1) as usize] = -75.;
        values[3 * n as usize - 1] = f32::NAN;
        let expect: Vec<_> = values
            .chunks_exact(n as usize)
            .map(|row| {
                row.iter().copied().fold(7.0f32, |acc, x| {
                    if acc.is_nan() || x.is_nan() {
                        f32::NAN
                    } else {
                        match kind {
                            "max" => f32::max(acc, x),
                            "min" => f32::min(acc, x),
                            _ => acc + x,
                        }
                    }
                })
            })
            .collect();
        let input = CubeBackend::float_from_data(TensorData::new(values, [3, n as usize]), &device);
        let handle = ex.launch(vec![input.into()]).unwrap();
        let actual = read_sync(CubeBackend::float_into_data(CubeBackend::float_tensor(
            TensorHandle {
                handle,
                shape: Shape::new([3]),
            },
        )))
        .unwrap()
        .try_to_vec::<f32>()
        .unwrap();
        assert_eq!(actual[..2], expect[..2]);
        assert!(actual[2].is_nan(), "{kind}: {actual:?}");
    }
}

#[test]
fn strict_dot_product_rounds_before_addition() {
    let mut ir = LinalgIr::new(&[&[1, 2], &[2, 1]], &[1, 1]).unwrap();
    let [a, b] = ir.inputs().try_into().unwrap();
    let dot = crate::linalg::contract(&mut ir, a, b, false).unwrap();
    ir.finish(dot).unwrap();

    let u = f32::EPSILON;
    let actual = run_on_device(
        ir,
        [
            TensorData::new(vec![-1., 1. + u], [1, 2]),
            TensorData::new(vec![1., 1. - u], [2, 1]),
        ],
    );
    // The exact product 1 - 2^-46 rounds to 1 in FP32 before adding -1.
    assert_eq!(actual, [0.0]);
}

#[test]
fn overflow_guard_corrects_even_a_finite_library_candidate() {
    use crate::linalg::contract;
    // (2e38 * 2) overflows before the addition in the source region. A
    // fused evaluation with the preceding -3e38 can instead stay finite.
    let mut ir = LinalgIr::new(&[&[1, 2], &[2, 1]], &[1, 1]).unwrap();
    let [a, b] = ir.inputs().try_into().unwrap();
    let c = contract(&mut ir, a, b, false).unwrap();
    ir.finish(c).unwrap();
    let actual = run_on_device(
        ir,
        [
            TensorData::new(vec![-3e38f32, 2e38], [1, 2]),
            TensorData::new(vec![1f32, 2.], [2, 1]),
        ],
    );
    assert_eq!(actual, [f32::INFINITY]);
}

#[test]
fn two_f16_storage_operands_need_no_runtime_range_summaries() {
    use crate::linalg::contract;
    use pliron_linalg::pliron_mlir_builtin::types::ElementType;
    let dev = crate::utils::cube_device();
    if !dev
        .client()
        .properties()
        .type_usage(cubecl_ir::FloatKind::F16.into())
        .contains(cubecl_ir::features::TypeUsage::Buffer)
    {
        return;
    }
    let mut p = LinalgIr::new_signature(
        &[(&[3, 2], ElementType::F16), (&[2, 4], ElementType::F16)],
        (&[3, 4], ElementType::F16),
    )
    .unwrap();
    let [a, b] = p.inputs().try_into().unwrap();
    let c = contract(&mut p, a, b, false).unwrap();
    p.finish(c).unwrap();
    let program = Executable::compile(p, &dev).unwrap();
    let names = program.dispatches().collect::<Vec<_>>();
    assert!(names.contains(&"cubecl.matmul"));
    assert!(!names.contains(&"cubek.reduce.maxabs"));
}

fn widen_matrix(p: &mut LinalgIr, v: Value, shape: &[i64]) -> Value {
    use pliron_linalg::{pliron_arith::ops::ExtFOp, pliron_mlir_builtin::types::ElementType};
    p.generic(
        &[v],
        vec![dims_map(2, [0, 1])],
        shape,
        1,
        Box::new(|ctx, b, a| {
            let ty = ElementType::F32.native(ctx);
            let op = ExtFOp::new(ctx, a[0], ty).get_operation();
            op.insert_at_back(b, ctx);
            Ok(vec![op.deref(ctx).get_result(0)])
        }),
    )
    .unwrap()[0]
}

#[test]
fn f16_operands_accumulate_in_fp32_after_folding_widening_maps() {
    use pliron_linalg::pliron_mlir_builtin::types::ElementType;
    let dev = crate::utils::cube_device();
    if !dev
        .client()
        .properties()
        .type_usage(super::element(burn_std::DType::F16))
        .contains(cubecl_ir::features::TypeUsage::Buffer)
    {
        return;
    }
    let shape = [2, 2];
    let mut ir = LinalgIr::new_signature(
        &[(shape.as_slice(), ElementType::F16); 2],
        (&shape, ElementType::F32),
    )
    .unwrap();
    let args = ir.inputs();
    let a = widen_matrix(&mut ir, args[0], &shape);
    let b = widen_matrix(&mut ir, args[1], &shape);
    let y = crate::linalg::contract(&mut ir, a, b, false).unwrap();
    ir.finish(y).unwrap();
    let code = Executable::compile(ir, &dev).unwrap();
    assert_eq!(code.dispatches().collect::<Vec<_>>(), ["cubecl.matmul"]);
    let tensor = |xs: Vec<f32>| {
        CubeBackend::float_from_data(
            TensorData::new(xs, [2, 2])
                .try_cast(burn_std::DType::F16)
                .unwrap(),
            &dev,
        )
    };
    let m = 65504_f32;
    let handle = code
        .launch(vec![
            tensor(vec![m, m, 1., -1.]).into(),
            tensor(vec![m, 1., m, -1.]).into(),
        ])
        .unwrap();
    let y = CubeBackend::float_tensor(TensorHandle {
        handle,
        shape: Shape::new([2, 2]),
    });
    let actual = read_sync(CubeBackend::float_into_data(y))
        .unwrap()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(actual, [2. * m * m, 0., 0., 2.]);
}

#[test]
fn internal_pointwise_bufferization_respects_transposes_and_later_reads() {
    use crate::linalg::contract;
    let device = crate::utils::cube_device();
    for (transpose, later_read) in [(false, false), (true, false), (false, true)] {
        let mut ir = LinalgIr::new(&[&[2, 2], &[2, 2]], &[2, 2]).unwrap();
        let [x, eye] = ir.inputs().try_into().unwrap();
        let tmp = contract(&mut ir, x, eye, false).unwrap();
        let add = |ir: &mut LinalgIr, x, y, transpose| {
            let order = if transpose { [1, 0] } else { [0, 1] };
            ir.generic(
                &[x, y],
                vec![dims_map(2, [0, 1]), dims_map(2, order)],
                &[2, 2],
                1,
                Box::new(|ctx, b, a| {
                    let sum = AddFOp::new(ctx, a[0], a[1]).get_operation();
                    sum.insert_at_back(b, ctx);
                    Ok(vec![sum.deref(ctx).get_result(0)])
                }),
            )
            .unwrap()[0]
        };
        let updated = add(&mut ir, tmp, tmp, transpose);
        let product = contract(&mut ir, updated, eye, false).unwrap();
        let result = if later_read {
            add(&mut ir, product, tmp, false)
        } else {
            product
        };
        ir.finish(result).unwrap();
        let ex = Executable::compile(ir, &device).unwrap();
        assert_eq!(
            ex.main
                .steps
                .iter()
                .any(|step| matches!(step, super::Step::Loops(d) if d.reuse_input.is_some())),
            !transpose && !later_read
        );
        let bind = |v| CubeBackend::float_from_data(TensorData::new(v, [2, 2]), &device).into();
        let out = ex
            .launch(vec![
                bind(vec![1f32, 2., 4., 8.]),
                bind(vec![1., 0., 0., 1.]),
            ])
            .unwrap();
        let tensor = CubeBackend::float_tensor(TensorHandle {
            handle: out,
            shape: Shape::new([2, 2]),
        });
        let result = read_sync(CubeBackend::float_into_data(tensor))
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        let expect = if later_read {
            [3., 6., 12., 24.]
        } else if transpose {
            [2., 6., 6., 16.]
        } else {
            [2., 4., 8., 16.]
        };
        assert_eq!(result, expect);
    }
}

#[test]
fn unit_reshape_preserves_the_nonunit_axes_and_their_order() {
    use crate::operation_ir_to_linalg::translate;
    use TensorStatus::{NotInit, ReadOnly};
    use burn_backend::TensorData;
    use burn_ir::{BaseOperationIr, OperationIr, ShapeOpIr, TensorId, TensorIr, TensorStatus};
    use burn_std::DType;
    let tensor = |id, shape: &[usize], status| TensorIr {
        id: TensorId::new(id),
        shape: Shape::from(shape.to_vec()),
        dtype: DType::F32,
        status,
    };
    for (from, to, ok) in [
        (vec![2, 3], vec![1, 2, 1, 3], true),
        (vec![1, 2, 1, 3], vec![2, 3], true),
        (vec![1, 1], vec![1], true),
        (vec![2, 3], vec![3, 2], false),
        (vec![2, 3], vec![6], false),
    ] {
        let x = tensor(1, &from, ReadOnly);
        let y = tensor(2, &to, NotInit);
        let reshape = OperationIr::BaseFloat(BaseOperationIr::Reshape(ShapeOpIr {
            input: x.clone(),
            out: y.clone(),
        }));
        let ir = translate(&[reshape], &[x], &y);
        assert_eq!(ir.is_some(), ok, "{from:?} -> {to:?}");
        if let Some(ir) = ir {
            let values: Vec<_> = (0..from.iter().product::<usize>())
                .map(|i| i as f32)
                .collect();
            let data = TensorData::new(values.clone(), Shape::from(from));
            assert_eq!(run_on_device(ir, [data]), values);
        }
    }
}

#[test]
fn mixed_storage_checks_only_the_wide_operand_for_product_overflow() {
    use burn_std::DType;
    use pliron_linalg::pliron_mlir_builtin::types::ElementType;
    let dev = crate::utils::cube_device();
    if !dev
        .client()
        .properties()
        .type_usage(super::element(DType::F16))
        .contains(cubecl_ir::features::TypeUsage::Buffer)
    {
        return;
    }
    for half in [0, 1] {
        let mut types = [ElementType::F32; 2];
        types[half] = ElementType::F16;
        let shape = [2, 2];
        let mut ir = LinalgIr::new_signature(
            &types.map(|ty| (shape.as_slice(), ty)),
            (&shape, ElementType::F32),
        )
        .unwrap();
        let mut args = ir.inputs();
        args[half] = widen_matrix(&mut ir, args[half], &shape);
        let y = crate::linalg::contract(&mut ir, args[0], args[1], false).unwrap();
        ir.finish(y).unwrap();
        let code = Executable::compile(ir, &dev).unwrap();
        assert_eq!(
            code.dispatches()
                .filter(|&s| s == "cubek.reduce.maxabs")
                .count(),
            1
        );
        let run = |a: [f32; 4], b: [f32; 4]| {
            let transpose = |[x, y, z, w]: [f32; 4]| [x, z, y, w];
            let ab = if half == 0 {
                [a, b]
            } else {
                [transpose(b), transpose(a)]
            };
            let inputs = ab
                .into_iter()
                .enumerate()
                .map(|(i, data)| {
                    let data = TensorData::new(data.to_vec(), [2, 2]);
                    let data = if i == half {
                        data.try_cast(DType::F16).unwrap()
                    } else {
                        data
                    };
                    CubeBackend::float_from_data(data, &dev).into()
                })
                .collect();
            let handle = code.launch(inputs).unwrap();
            let t = CubeBackend::float_tensor(TensorHandle {
                handle,
                shape: Shape::new([2, 2]),
            });
            let got: [f32; 4] = read_sync(CubeBackend::float_into_data(t))
                .unwrap()
                .try_to_vec::<f32>()
                .unwrap()
                .try_into()
                .unwrap();
            if half == 0 { got } else { transpose(got) }
        };
        assert_eq!(
            run([1., 2., -1., 0.], [-3e38, 2., 2e38, 3.]),
            [f32::INFINITY, 8., 3e38, -2.]
        );
        let exceptional = run([f32::INFINITY, 0., 1., 0.], [0., 3., 2., 5.]);
        assert!(exceptional[0].is_nan());
        assert_eq!(exceptional[1..], [f32::INFINITY, 0., 3.]);
    }
}

#[test]
fn dependent_reductions_share_samples_and_preserve_nonzero_initializers() {
    use cubecl_ir::features::Plane;
    use pliron_linalg::pliron_arith::{attributes::FastMathFlags, ops::MaximumFOp};
    let dev = crate::utils::cube_device();
    let props = dev.client().properties().clone();
    for n in [95, 1031] {
        let shape = [3, n];
        let mut ir = LinalgIr::new(&[&shape], &shape).unwrap();
        let x = ir.inputs()[0];
        let scaled = ir
            .generic(
                &[x],
                vec![dims_map(2, [0, 1])],
                &shape,
                1,
                Box::new(|ctx, b, a| {
                    let two =
                        pliron_linalg::pliron_arith::ops::ConstantOp::f32(ctx, 2.).get_operation();
                    two.insert_at_back(b, ctx);
                    let two = two.deref(ctx).get_result(0);
                    let mul = MulFOp::new(ctx, a[0], two).get_operation();
                    mul.insert_at_back(b, ctx);
                    Ok(vec![mul.deref(ctx).get_result(0)])
                }),
            )
            .unwrap()[0];
        let max = ir
            .reduce(
                &[scaled],
                &[12.],
                1,
                &shape,
                Box::new(|ctx, b, a| {
                    let op = MaximumFOp::new(ctx, a[0], a[1]).get_operation();
                    op.insert_at_back(b, ctx);
                    Ok(vec![op.deref(ctx).get_result(0)])
                }),
            )
            .unwrap()[0];
        let init = ir.fill(&[3], 7.);
        let row = dims_map(2, [0]);
        let id = dims_map(2, [0, 1]);
        let sum = GenericOp::build(
            &mut ir.ctx,
            vec![scaled, max],
            vec![init],
            vec![id.clone(), row.clone(), row.clone()],
            vec![Parallel, Reduction],
            Box::new(|ctx, b, a| {
                let diff = SubFOp::new(ctx, a[0], a[1]).get_operation();
                diff.insert_at_back(b, ctx);
                let val = diff.deref(ctx).get_result(0);
                let add = AddFOp::new(ctx, val, a[2]);
                add.set_fastmath(ctx, FastMathFlags::REASSOC);
                let op = add.get_operation();
                op.insert_at_back(b, ctx);
                Ok(vec![op.deref(ctx).get_result(0)])
            }),
        )
        .unwrap()
        .get_operation();
        sum.insert_at_back(ir.block, &ir.ctx);
        let sum = sum.deref(&ir.ctx).get_result(0);
        let y = ir
            .generic(
                &[x, sum],
                vec![id, row],
                &shape,
                1,
                Box::new(|ctx, b, a| {
                    let op = AddFOp::new(ctx, a[0], a[1]).get_operation();
                    op.insert_at_back(b, ctx);
                    Ok(vec![op.deref(ctx).get_result(0)])
                }),
            )
            .unwrap()[0];
        ir.finish(y).unwrap();
        let code = Executable::compile(ir, &dev).unwrap();
        let width = props.hardware.plane_size_min as usize;
        if width >= 2
            && width.is_power_of_two()
            && width == props.hardware.plane_size_max as usize
            && (128.min(props.hardware.max_units_per_cube as usize)).is_multiple_of(width)
            && n as usize >= width
            && props.features.plane.contains(Plane::Ops)
        {
            assert_eq!(
                code.dispatches().collect::<Vec<_>>(),
                ["neptune_linalg_group_reduce"]
            );
            if let super::Step::Loops(d) = &code.main.steps[0] {
                assert_eq!(
                    d.outputs.len(),
                    1,
                    "only the visible tensor requires a buffer"
                );
            }
        }
        let n = n as usize;
        let mut a: Vec<f32> = (0..3 * n).map(|i| (i % 17) as f32 - 12.).collect();
        a[n - 1] = 25.;
        a[n + 5] = f32::NAN;
        // The source product overflows before subtraction. Contracting it
        // with -maximum would change inf-inf into a finite-product FMA.
        a[3 * n - 1] = f32::MAX;
        let input = CubeBackend::float_from_data(TensorData::new(a.clone(), [3, n]), &dev);
        let handle = code.launch(vec![input.into()]).unwrap();
        let y = CubeBackend::float_tensor(TensorHandle {
            handle,
            shape: Shape::new([3, n]),
        });
        let got = read_sync(CubeBackend::float_into_data(y))
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        for (row, result) in a.chunks_exact(n).zip(got.chunks_exact(n)) {
            if row.iter().any(|x| !(2. * x).is_finite()) {
                assert!(result.iter().all(|x| x.is_nan()));
                continue;
            }
            let m = row.iter().map(|v| 2. * v).fold(12.0f32, f32::max);
            let s = row.iter().fold(7.0, |acc, v| acc + (2. * v - m));
            for (a, b) in row.iter().zip(result) {
                assert_eq!(*b, *a + s);
            }
        }
    }
}

#[test]
fn mapped_matrix_operand_checks_a_tail_product_for_overflow() {
    let k = 131;
    let mut ir = LinalgIr::new(&[&[2, k], &[2], &[k, 1]], &[2, 1]).unwrap();
    let [x, bias, w] = ir.inputs().try_into().unwrap();
    let a = ir
        .generic(
            &[x, bias],
            vec![dims_map(2, [0, 1]), dims_map(2, [0])],
            &[2, k],
            1,
            Box::new(|ctx, b, a| {
                let op = AddFOp::new(ctx, a[0], a[1]).get_operation();
                op.insert_at_back(b, ctx);
                Ok(vec![op.deref(ctx).get_result(0)])
            }),
        )
        .unwrap()[0];
    let c = crate::linalg::contract(&mut ir, a, w, false).unwrap();
    ir.finish(c).unwrap();
    let dev = crate::utils::cube_device();
    let code = Executable::compile(ir, &dev).unwrap();
    let props = dev.client().properties().clone();
    let width = props.hardware.plane_size_min as usize;
    if width >= 2
        && width.is_power_of_two()
        && width == props.hardware.plane_size_max as usize
        && (128.min(props.hardware.max_units_per_cube as usize)).is_multiple_of(width)
        && width <= k as usize
        && props
            .features
            .plane
            .contains(cubecl_ir::features::Plane::Ops)
    {
        assert!(code.dispatches().any(|s| s == "neptune_linalg_map_maxabs"));
    }
    let k = k as usize;
    let mut x = vec![0f32; 2 * k];
    x[k - 2] = -3e38;
    x[k - 1] = 2e38;
    let mut w = vec![0f32; k];
    w[k - 2] = 1.;
    w[k - 1] = 2.;
    let data = [
        TensorData::new(x, [2, k]),
        TensorData::new(vec![0., 3f32], [2]),
        TensorData::new(w, [k, 1]),
    ];
    let handle = code
        .launch(
            data.into_iter()
                .map(|a| CubeBackend::float_from_data(a, &dev).into())
                .collect(),
        )
        .unwrap();
    let y = CubeBackend::float_tensor(TensorHandle {
        handle,
        shape: Shape::new([2, 1]),
    });
    assert_eq!(
        read_sync(CubeBackend::float_into_data(y))
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap(),
        [f32::INFINITY, 9.]
    );
}

#[test]
fn padded_contraction_columns_are_invisible_to_the_consumer_reduction() {
    use pliron_linalg::pliron_arith::ops::MaximumFOp;
    let dev = crate::utils::cube_device();
    let (m, n, k) = (145usize, 125usize, 3usize);
    let mut ir =
        LinalgIr::new(&[&[m as i64, k as i64], &[n as i64, k as i64]], &[m as i64]).unwrap();
    let [a, b] = ir.inputs().try_into().unwrap();
    let product = crate::linalg::contract(&mut ir, a, b, true).unwrap();
    let max = ir
        .reduce(
            &[product],
            &[f32::NEG_INFINITY],
            1,
            &[m as i64, n as i64],
            Box::new(|ctx, block, args| {
                let op = MaximumFOp::new(ctx, args[0], args[1]).get_operation();
                op.insert_at_back(block, ctx);
                Ok(vec![op.deref(ctx).get_result(0)])
            }),
        )
        .unwrap()[0];
    ir.finish(max).unwrap();
    let exec = Executable::compile_with_budget(ir, &dev, Some(36_000)).unwrap();
    let props = dev.client().properties().clone();
    if props.hardware.plane_size_min == 32 && props.hardware.plane_size_max == 32 {
        assert!(
            exec.dispatches()
                .any(|n| n == "cubecl.matmul.aligned_columns")
        );
        assert!(
            exec.tiling.is_some(),
            "exercise the live working-set budget"
        );
    }
    let lhs = (1..=m).flat_map(|i| [i as f32, 1., 1.]).collect::<Vec<_>>();
    // Every visible dot is negative, while every padded dot is zero.
    let rhs = (1..=n)
        .rev()
        .flat_map(|j| [-(j as f32), -2., -1.])
        .collect::<Vec<_>>();
    let data = [TensorData::new(lhs, [m, k]), TensorData::new(rhs, [n, k])];
    let handle = exec
        .launch(
            data.into_iter()
                .map(|t| CubeBackend::float_from_data(t, &dev).into())
                .collect(),
        )
        .unwrap();
    let tensor = CubeBackend::float_tensor(TensorHandle {
        handle,
        shape: Shape::new([m]),
    });
    let got = read_sync(CubeBackend::float_into_data(tensor))
        .unwrap()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(got, (1..=m).map(|i| -(i as f32) - 3.).collect::<Vec<_>>());
}

#[test]
fn bf16_matrix_bounds_use_the_library_result_storage_type() {
    use burn_std::{DType, bf16};
    use pliron_linalg::pliron_mlir_builtin::types::ElementType;
    let dev = crate::utils::cube_device();
    if !dev
        .client()
        .properties()
        .type_usage(super::element(DType::BF16))
        .contains(cubecl_ir::features::TypeUsage::Buffer)
    {
        return;
    }
    let mut ir = LinalgIr::new_signature(
        &[(&[3, 2], ElementType::Bf16), (&[2, 1], ElementType::Bf16)],
        (&[3, 1], ElementType::F32),
    )
    .unwrap();
    let [x, w] = ir.inputs().try_into().unwrap();
    let x = widen_matrix(&mut ir, x, &[3, 2]);
    let w = widen_matrix(&mut ir, w, &[2, 1]);
    let y = crate::linalg::contract(&mut ir, x, w, false).unwrap();
    ir.finish(y).unwrap();
    let code = Executable::compile(ir, &dev).unwrap();
    let hi = bf16::MAX.to_f32();
    let data = [
        TensorData::new(vec![-1f32, 3., -hi, hi, -hi, hi], [3, 2]),
        TensorData::new(vec![1f32, 2.], [2, 1]),
    ];
    let inputs: Vec<_> = data
        .into_iter()
        .map(|a| CubeBackend::float_from_data(a.try_cast(DType::BF16).unwrap(), &dev).into())
        .collect();
    let buffers: Vec<_> = inputs.iter().cloned().map(Some).collect();
    for step in &code.main.steps {
        if let super::Step::MaxAbs(r) = step {
            let bound = r.launch(&buffers).unwrap();
            assert_eq!(bound.dtype, code.main.tensors[r.out].dtype);
            if r.input() == 0 {
                let t = CubeBackend::float_tensor(TensorHandle {
                    handle: bound,
                    shape: code.main.tensors[r.out].shape.clone(),
                });
                let raw = read_sync(CubeBackend::float_into_data(t))
                    .unwrap()
                    .try_to_vec::<bf16>()
                    .unwrap();
                assert_eq!(
                    raw.into_iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
                    [3., hi, hi]
                );
            }
        }
    }
    let handle = code.launch(inputs).unwrap();
    let result = CubeBackend::float_tensor(TensorHandle {
        handle,
        shape: Shape::new([3, 1]),
    });
    assert_eq!(
        read_sync(CubeBackend::float_into_data(result))
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap(),
        [5., f32::INFINITY, f32::INFINITY]
    );
}

#[test]
fn plane_reduction_broadcasts_to_its_own_slice_with_an_external_weight() {
    use cubecl_ir::features::Plane;
    use pliron_linalg::pliron_arith::ops::MaximumFOp;
    let device = crate::utils::cube_device();
    let props = device.client().properties().clone();
    let width = props.hardware.plane_size_min as usize;
    let distributed = width > 1
        && width.is_power_of_two()
        && width == props.hardware.plane_size_max as usize
        && (128.min(props.hardware.max_units_per_cube as usize)).is_multiple_of(width)
        && props.features.plane.contains(Plane::Ops);
    // Equal extents let both indexing maps type-check. Only one of them reads
    // the statistic owned by the current plane.
    let n = 131;
    for statistic_axis in [0, 1] {
        let mut p = LinalgIr::new(&[&[n, n], &[n]], &[n, n]).unwrap();
        let xs = p.inputs();
        let statistic = p
            .reduce(
                &[xs[0]],
                &[7.],
                1,
                &[n, n],
                Box::new(|ctx, b, a| {
                    let op = MaximumFOp::new(ctx, a[0], a[1]).get_operation();
                    op.insert_at_back(b, ctx);
                    Ok(vec![op.deref(ctx).get_result(0)])
                }),
            )
            .unwrap()[0];
        let y = p
            .generic(
                &[statistic, xs[1]],
                vec![dims_map(2, [statistic_axis]), dims_map(2, [1])],
                &[n, n],
                1,
                Box::new(|ctx, b, a| {
                    let op = MulFOp::new(ctx, a[0], a[1]).get_operation();
                    op.insert_at_back(b, ctx);
                    Ok(vec![op.deref(ctx).get_result(0)])
                }),
            )
            .unwrap()[0];
        p.finish(y).unwrap();
        let ex = Executable::compile(p, &device).unwrap();
        let kernels = ex.dispatches().collect::<Vec<_>>();
        if distributed {
            assert_eq!(
                kernels.len(),
                if statistic_axis == 0 { 1 } else { 2 },
                "{kernels:?}"
            );
        }
        let n = n as usize;
        let values: Vec<_> = (0..n * n)
            .map(|i| (i / n) as f32 - (i % n) as f32)
            .collect();
        let weights: Vec<_> = (0..n).map(|i| (i as i32 % 9 - 4) as f32).collect();
        let input = CubeBackend::float_from_data(TensorData::new(values, [n, n]), &device);
        let weight = CubeBackend::float_from_data(TensorData::new(weights.clone(), [n]), &device);
        let h = ex.launch(vec![input.into(), weight.into()]).unwrap();
        let actual = read_sync(CubeBackend::float_into_data(CubeBackend::float_tensor(
            TensorHandle {
                handle: h,
                shape: Shape::new([n, n]),
            },
        )))
        .unwrap()
        .try_to_vec::<f32>()
        .unwrap();
        for (i, &v) in actual.iter().enumerate() {
            let stat = if statistic_axis == 0 { i / n } else { i % n };
            assert_eq!(
                v,
                (stat as f32).max(7.) * weights[i % n],
                "element {i}, axis {statistic_axis}"
            );
        }
    }
}
