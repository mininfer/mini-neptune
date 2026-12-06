use crate::utils::{Output, Tol, device, out};
use burn::tensor::{Device, Tensor, TensorData, activation};
use mini_neptune_test_macros::mini_neptune_tests;
use std::{env, hint::black_box, process::Command, time::Instant};

const TOL: Tol = Tol::new(2e-7, 3e-5);

fn fixture(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|n| ((13 * n + n / cols) % 41) as f32 * 0.25 - 5.0)
        .collect()
}
fn reference(values: &[f32], [r, c]: [usize; 2], axis: usize) -> Vec<f64> {
    let mut expected = vec![0.; r * c];
    let (lanes, width, step) = if axis == 1 { (r, c, 1) } else { (c, r, c) };
    for lane in 0..lanes {
        let start = if axis == 1 { lane * c } else { lane };
        let xs = (0..width).map(|i| f64::from(values[start + i * step]));
        let max = xs.clone().fold(f64::NEG_INFINITY, f64::max);
        let sum = xs.map(|x| (x - max).exp()).sum::<f64>();
        for i in 0..width {
            let pos = start + i * step;
            expected[pos] = (f64::from(values[pos]) - max).exp() / sum;
        }
    }
    expected
}

fn row_cases(_: &Device) -> Vec<(String, [usize; 2], usize, bool)> {
    let mut cases = Vec::new();
    for (shape, axis) in [
        ([2, 1], 1),
        ([2, 8], 1),
        ([3, 7], 1),
        ([4, 65], 1),
        ([3, 384], 1),
        ([2, 1025], 1),
        ([2, 4097], 1),
        ([3, 3], 0),
        ([2, 5], 0),
    ] {
        for expanded in [false, true] {
            let entry = if expanded { "primitives" } else { "activation" };
            cases.push((
                format!("{entry}/{}x{}/axis{axis}", shape[0], shape[1]),
                shape,
                axis,
                expanded,
            ));
        }
    }
    cases
}

#[mini_neptune_tests(route = One, tol = TOL, cases = row_cases)]
fn rows(dev: &Device, shape: [usize; 2], axis: usize, expanded: bool) -> Output {
    let xs = fixture(shape[0], shape[1]);
    let expected = reference(&xs, shape, axis);
    let x = Tensor::<2>::from_data(TensorData::new(xs, shape), dev);
    let y = if expanded {
        let max = x.clone().max_dim(axis);
        let exp = (x - max).exp();
        exp.clone() / exp.sum_dim(axis)
    } else {
        activation::softmax(x, axis)
    };
    out("p", y, shape).expect_values(&expected, TOL)
}

#[mini_neptune_tests(route = One, tol = TOL, cases = |_| [("activation", false), ("primitives", true)])]
fn special_values(dev: &Device, expanded: bool) -> Output {
    let n = f32::NEG_INFINITY;
    let xs = vec![
        n,
        n,
        n,
        n,
        n,
        2.,
        3.,
        n,
        f32::INFINITY,
        1.,
        f32::INFINITY,
        n,
        1.,
        2.,
        f32::NAN,
        0.,
    ];
    let expected = reference(&xs, [4, 4], 1);
    let x = Tensor::<2>::from_data(TensorData::new(xs, [4, 4]), dev);
    let y = if expanded {
        let max = x.clone().max_dim(1);
        let e = (x - max).exp();
        e.clone() / e.sum_dim(1)
    } else {
        activation::softmax(x, 1)
    };
    out("p", y, [4, 4]).expect_values(&expected, TOL)
}

#[mini_neptune_tests(route = One, tol = TOL)]
fn shared_probability_squared_plus_input(dev: &Device) -> Output {
    let xs = fixture(4, 65);
    let expected: Vec<_> = reference(&xs, [4, 65], 1)
        .iter()
        .zip(&xs)
        .map(|(p, x)| p * p + f64::from(*x))
        .collect();
    let x = Tensor::<2>::from_data(TensorData::new(xs, [4, 65]), dev);
    let p = activation::softmax(x.clone(), 1);
    out("y", p.clone() * p + x, [4, 65]).expect_values(&expected, TOL)
}

/// A plain Burn graph. The attribute supplies both tensor inputs for each default size.
#[mini_neptune_tests]
fn centered_mass_with_bias(x: Tensor<2>, bias: Tensor<2>) -> Tensor<2> {
    let max = x.clone().max_dim(1);
    let mass = (x - max).exp().sum_dim(1);
    bias.clone() * bias + mass
}

#[mini_neptune_tests(route = One, tol = TOL)]
fn two_inputs_bias_squared_plus_mass(dev: &Device) -> Output {
    let mut xs = fixture(3, 7);
    xs[..7].fill(f32::NEG_INFINITY);
    let bias: Vec<_> = (0..21).map(|i| i as f32 * 0.125).collect();
    let mut expected = Vec::new();
    for (row, b) in xs.as_chunks::<7>().0.iter().zip(bias.as_chunks::<7>().0) {
        let max = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
        let mass = row.iter().map(|x| (f64::from(*x) - max).exp()).sum::<f64>();
        expected.extend(b.iter().map(|v| mass + f64::from(v * v)));
    }
    let x = Tensor::<2>::from_data(TensorData::new(xs, [3, 7]), dev);
    let b = Tensor::<2>::from_data(TensorData::new(bias, [3, 7]), dev);
    dev.sync().unwrap();
    out("y", centered_mass_with_bias(x, b), [3, 7]).expect_values(&expected, TOL)
}

#[mini_neptune_tests(route = Observe, tol = TOL)]
fn centered_mass_with_slowly_increasing_maximum(dev: &Device) -> Output {
    let n = 32_768;
    let step = 2f32.powi(-26);
    let logits: Vec<_> = (0..n).map(|i| i as f32 * step).collect();
    let max = f64::from(logits[n - 1]);
    let expected: f64 = logits.iter().map(|&x| (f64::from(x) - max).exp()).sum();
    let x = Tensor::<2>::from_data(TensorData::new(logits, [1, n]), dev);
    let mass = (x.clone() - x.max_dim(1)).exp().sum_dim(1);
    out("mass", mass, [1, 1]).expect_values(&[expected], TOL)
}

#[mini_neptune_tests(route = One, tol = TOL)]
fn overflow_when_maximum_is_added(dev: &Device) -> Output {
    let x = Tensor::<2>::from_data([[100f32, 101.]], dev);
    let max = x.clone().max_dim(1);
    let e = (x + max).exp();
    let denom = e.clone().sum_dim(1);
    out("p", e / denom, [1, 2]).expect_values(&[f64::NAN; 2], Tol::EXACT)
}

fn escaped_input(dev: &Device) -> [(&'static str, Tensor<2>); 1] {
    let x = Tensor::from_data(TensorData::new(fixture(2, 7), [2, 7]), dev);
    [("escaped_exponentials", x)]
}

#[mini_neptune_tests(route = NoRegion, tol = TOL, cases = escaped_input)]
fn escaped_exponentials(x: &Tensor<2>) -> (Tensor<2>, Tensor<2>) {
    let max = x.clone().max_dim(1);
    let e = (x.clone() - max).exp();
    let sibling = e.clone();
    let sum = e.clone().sum_dim(1);
    let p = e / sum;
    assert_eq!(p.dims(), [2, 7]);
    assert_eq!(sibling.dims(), [2, 7]);
    (p, sibling)
}

#[mini_neptune_tests(tol = TOL)]
fn expected_value(dev: &Device) -> Output {
    let log_two = std::f32::consts::LN_2;
    let logits = Tensor::<2>::from_data(
        [[0f32, log_two, 2. * log_two], [2. * log_two, log_two, 0.]],
        dev,
    );
    let weights = Tensor::<2>::from_data([[1f32, 3., 8.], [-2., 5., 6.]], dev);
    dev.sync().unwrap();
    let y = (activation::softmax(logits, 1) * weights).sum_dim(1);
    out("weighted_sum", y, [2, 1]).expect_values(&[39. / 7., 8. / 7.], TOL)
}

#[mini_neptune_tests(tol = TOL)]
fn broadcast_mask_gain_bias(dev: &Device) -> Output {
    use burn::tensor::Bool;
    let x = Tensor::<2>::from_data([[2f32, 8., 2.], [0., 10., 2. * 3.0f32.ln()]], dev);
    let mask = Tensor::<2, Bool>::from_data([[false, true, false]], dev).expand([2, 3]);
    let gain = Tensor::<2>::from_data([[2f32, 3., 4.]], dev);
    let bias = Tensor::<2>::from_data([[1f32, 7., -1.]], dev);
    dev.sync().unwrap();
    let p = activation::softmax((x * 0.5).mask_fill(mask, f32::NEG_INFINITY), 1);
    out("affine_p", p * gain + bias, [2, 3]).expect_values(&[2., 7., 1., 1.5, 7., 2.], TOL)
}

#[mini_neptune_tests(route = Replay, tol = TOL)]
fn transposed_input_and_live_sibling(dev: &Device) -> Vec<Output> {
    let xs = fixture(3, 5);
    let x = Tensor::<2>::from_data(TensorData::new(xs.clone(), [3, 5]), dev).transpose();
    dev.sync().unwrap();
    let view: Vec<_> = (0..5)
        .flat_map(|j| (0..3).map(move |i| i * 5 + j))
        .map(|i| xs[i])
        .collect();
    let expected = reference(&view, [5, 3], 1);
    let p = activation::softmax(x.clone(), 1);
    vec![
        out("p", p, [5, 3]).expect_values(&expected, TOL),
        out("retained_input", x, [5, 3]).expect_values(
            &view.into_iter().map(f64::from).collect::<Vec<_>>(),
            Tol::EXACT,
        ),
    ]
}

#[test]
#[ignore = "opt-in GPU timing"]
fn timing() {
    const WORKER: &str = "MINI_NEPTUNE_TIMING_WORKER";
    let Ok(mode) = env::var(WORKER) else {
        for mode in ["burn", "neptune"] {
            let status = Command::new(env::current_exe().unwrap())
                .args(["--exact", "softmax::timing", "--ignored", "--nocapture"])
                .env(WORKER, mode)
                .status()
                .unwrap();
            assert!(status.success(), "{mode} timing failed");
        }
        return;
    };
    if mode == "neptune" {
        mini_neptune::install().unwrap();
    }
    let shape = env::var("SOFTMAX_SHAPE").unwrap_or_else(|_| "128x256".into());
    let (rows, cols) = shape
        .split_once('x')
        .expect("SOFTMAX_SHAPE must be ROWSxCOLS");
    let (rows, cols): (usize, usize) = (rows.parse().unwrap(), cols.parse().unwrap());
    assert!(rows > 0 && cols > 0);
    let dev = device();
    let xs = fixture(rows, cols);
    let input = Tensor::<2>::from_data(TensorData::new(xs.clone(), [rows, cols]), &dev);
    dev.sync().unwrap();
    let start = Instant::now();
    let first = activation::softmax(input.clone(), 1);
    dev.sync().unwrap();
    let cold = start.elapsed();
    let data = first.into_data();
    assert_eq!(data.shape().as_slice(), [rows, cols]);
    for (i, (actual, expected)) in data
        .try_to_vec::<f32>()
        .unwrap()
        .iter()
        .zip(reference(&xs, [rows, cols], 1))
        .enumerate()
    {
        assert!(
            TOL.accepts(*actual, expected),
            "timing [{},{}]: {actual} vs {expected}",
            i / cols,
            i % cols
        );
    }
    for _ in 0..10 {
        let y = activation::softmax(input.clone(), 1);
        dev.sync().unwrap();
        black_box(y);
    }
    let mut samples = [0.0; 50];
    for ms in &mut samples {
        let start = Instant::now();
        let y = activation::softmax(input.clone(), 1);
        dev.sync().unwrap();
        black_box(y);
        *ms = start.elapsed().as_secs_f64() * 1e3;
    }
    samples.sort_by(f64::total_cmp);
    let stats = mini_neptune::stats();
    assert_eq!(stats.fused_regions, if mode == "neptune" { 61 } else { 0 });
    assert_eq!(stats.fallback, 0);
    let median = (samples[24] + samples[25]) / 2.0;
    println!("{mode} {shape} first {cold:?}, median {median:.4} ms");
}
