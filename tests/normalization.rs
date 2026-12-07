//! Normalization, auxiliary moments and projections.
use crate::utils::{Output, Tol, out};
use burn::tensor::{Device, Tensor, TensorData, activation, module::layer_norm};
use mini_neptune_test_macros::mini_neptune_tests;

const EPS: f64 = 1e-5;

fn rows<const N: usize>(dev: &Device, values: [f32; N]) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values.to_vec(), [1, N]), dev)
}

const LAYERNORM_AND_RMSNORM_TOL: Tol = Tol::new(2e-5, 3e-5);

#[mini_neptune_tests(tol = LAYERNORM_AND_RMSNORM_TOL)]
fn affine_layernorm_odd_shift_and_constant(dev: &Device) -> Output {
    let x = Tensor::<2>::from_data([[1002., 1000., 998., 1001., 999.], [7f32; 5]], dev);
    let gamma = Tensor::from_data([1f32, -2., 0.5, 2., 0.25], dev);
    let beta = Tensor::from_data([-1f32, 0., 1., 0.5, -0.25], dev);
    let y = layer_norm(x, gamma, Some(beta), EPS);
    let inv = 1. / (2. + EPS).sqrt();
    let expected = [
        -1. + 2. * inv,
        0.,
        1. - inv,
        0.5 + 2. * inv,
        -0.25 - 0.25 * inv,
        -1.,
        0.,
        1.,
        0.5,
        -0.25,
    ];
    out("y", y, [2, 5]).expect_values(&expected, LAYERNORM_AND_RMSNORM_TOL)
}

#[mini_neptune_tests(tol = LAYERNORM_AND_RMSNORM_TOL)]
fn rmsnorm_sliced_odd_hidden(dev: &Device) -> Output {
    let x = Tensor::<2>::from_data([[91.; 5], [0.; 5], [0f32, -3., 0., 4., 0.]], dev)
        .slice([1..3, 0..5]);
    let gamma = rows(dev, [0.5, 2., -1., -1., 1.]);
    let rms = (x.clone().square().mean_dim(1) + EPS).sqrt();
    let s = (5. + EPS).sqrt();
    out("y", (x / rms) * gamma, [2, 5]).expect_values(
        &[0., 0., 0., 0., 0., 0., -6. / s, 0., -4. / s, 0.],
        LAYERNORM_AND_RMSNORM_TOL,
    )
}

const GROUPNORM_SILU_TOL: Tol = Tol::new(2e-5, 3e-5);

#[mini_neptune_tests(tol = GROUPNORM_SILU_TOL)]
fn odd_spatial_constant_group(dev: &Device) -> Output {
    let x = Tensor::<4>::from_data(
        TensorData::new(
            vec![2f32, 2., 2., 2., 2., 2., 0., 0., 0., 4., 4., 4.],
            [1, 4, 1, 3],
        ),
        dev,
    )
    .reshape([1, 2, 6]);
    let xc = x.clone() - x.mean_dim(2);
    let v = xc.clone().square().mean_dim(2);
    let normalized = (xc / (v + EPS).sqrt()).reshape([1, 4, 1, 3]);
    let gain = Tensor::<1>::from_data([0.5f32, 1., 2., -1.], dev).reshape([1, 4, 1, 1]);
    let bias = Tensor::<1>::from_data([1f32, -1., 0., 1.], dev).reshape([1, 4, 1, 1]);
    let y = activation::silu(normalized * gain + bias);
    let s = 2. / (4. + EPS).sqrt();
    let expected: Vec<_> = [1., -1., -2. * s, 1. - s]
        .into_iter()
        .flat_map(|v| [v / (1. + (-v).exp()); 3])
        .collect();
    out("y", y, [1, 4, 1, 3]).expect_values(&expected, GROUPNORM_SILU_TOL)
}

#[mini_neptune_tests(tol = GROUPNORM_SILU_TOL)]
fn causal_video_per_time_group(dev: &Device) -> Output {
    let (c, t, w, g) = (4, 3, 5, 2);
    let data = (0..c * t * w)
        .map(|i| {
            let channel = i / (t * w);
            let time = (i / w) % t;
            (100 * time + 11 * channel + (i % w) * (channel + 1)) as f32
        })
        .collect::<Vec<_>>();
    let x = Tensor::<5>::from_data(TensorData::new(data, [1, c, t, 1, w]), dev);
    let grouped = x.permute([0, 2, 1, 3, 4]).reshape([t, g, c / g * w]);
    let centered = grouped.clone() - grouped.mean_dim(2);
    let variance = centered.clone().square().mean_dim(2);
    let y = activation::silu(centered / (variance + EPS).sqrt())
        .reshape([1, t, c, 1, w])
        .permute([0, 2, 1, 3, 4]);
    out("y", y, [1, c, t, 1, w])
}

const MAX_SCALED_L2_TOL: Tol = Tol::new(2e-6, 2e-6);

#[mini_neptune_tests(tol = MAX_SCALED_L2_TOL)]
fn zero_prefix_zero_row_and_square_overflow(dev: &Device) -> Output {
    let k = 2f32.powi(65);
    let x = Tensor::<2>::from_data(
        [
            [0f32; 5],
            [0., 0., -3., 4., 0.],
            [0., 0., 3. * k, 0., 4. * k],
        ],
        dev,
    );
    let scale = x.clone().abs().max_dim(1) + 1e-12;
    let s = (x.clone() / scale.clone()).square().sum_dim(1);
    let y = x / (scale * s.sqrt() + 1e-12);
    let expected = [
        0., 0., 0., 0., 0., 0., 0., -0.6, 0.8, 0., 0., 0., 0.6, 0., 0.8,
    ];
    out("y", y, [3, 5]).expect_values(&expected, MAX_SCALED_L2_TOL)
}

fn backward_inputs(dev: &Device) -> (Tensor<2>, Tensor<2>) {
    let x = rows(dev, [10002., 10000., 9998., 10001., 9999.]);
    let dy = rows(dev, [1., 2., -2., 3., 4.]);
    let gain = rows(dev, [1., 2., 0.5, -1., -0.5]);
    (x, dy * gain)
}

const LAYERNORM_BACKWARD_TOL: Tol = Tol::new(5e-5, 3e-5);

#[mini_neptune_tests(tol = Tol::EXACT)]
fn weighted_centering_u(dev: &Device) -> Output {
    let (x, q) = backward_inputs(dev);
    let xc = x.clone() - x.mean_dim(1);
    out("u", (q * xc).sum_dim(1), [1, 1]).expect_values(&[3.], Tol::EXACT)
}

#[mini_neptune_tests(route = One, tol = Tol::EXACT)]
fn weighted_centering_indicators(dev: &Device) -> Output {
    let (rows, cols) = (128, 256);
    let shape = [rows, cols];
    let tensor = |v| Tensor::<2>::from_data(TensorData::new(v, shape), dev);
    let a = tensor(
        (0..rows * cols)
            .map(|i| if i % 2 == 0 { -2. } else { f32::NAN })
            .collect(),
    );
    let b = tensor(
        (0..rows * cols)
            .map(|i| if (i + i / cols) % 2 == 0 { -1. } else { 0. })
            .collect(),
    );
    let zero = tensor(vec![0f32; rows * cols]);
    let x = a.lower(zero.clone()).float();
    let q = b.lower(zero).float();
    let u = (q * (x.clone() - x.mean_dim(1))).sum_dim(1);
    let expected: Vec<_> = (0..rows)
        .map(|i| if i % 2 == 0 { 64. } else { -64. })
        .collect();
    out("u", u, [rows, 1]).expect_values(&expected, Tol::EXACT)
}

fn assert_dispatched_fold(case: &str, width: usize) -> usize {
    // The matrix worker installs the fuser in its own process; inspect the
    // actual compilation of the Burn function, including its source region.
    let worker = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            &format!("normalization::{case}::parity"),
            "--nocapture",
        ])
        .env("MINI_NEPTUNE_MATRIX_WORKER", "neptune")
        .env_remove("MINI_NEPTUNE_TEST_VARIANT")
        .env("NEPTUNE_DUMP_IR", "1")
        .env("NEPTUNE_TRACE_DISPATCH", "1")
        .env_remove("NEPTUNE_DUMP_DIR")
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&worker.stderr);
    assert!(worker.status.success(), "{log}");
    let (raw, optimized) = log
        .split_once("[neptune optimized]")
        .expect("missing optimized IR");
    let raw = raw
        .split_once("[neptune input]")
        .expect("missing source IR")
        .1;
    let reducer_arities = |module: &str| {
        module
            .lines()
            .filter_map(|line| {
                line.split_once(" = linalg.reduce ")
                    .map(|(results, _)| results.split(',').count())
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(reducer_arities(raw), [1, 1], "{raw}");
    assert_eq!(reducer_arities(optimized), [width], "{optimized}");
    let launches = optimized.matches("[neptune dispatch] ").count();
    assert!(
        launches > 0 && optimized.contains("[neptune dispatch] neptune_linalg_"),
        "{optimized}"
    );
    launches
}

#[test]
fn weighted_centering_indicators_dispatched_ir() {
    assert_dispatched_fold("weighted_centering_indicators", 3);
}

#[mini_neptune_tests(route = One, tol = MOMENT_EXTREMES_TOL)]
fn variance_large_offset_odd_extent(dev: &Device) -> Output {
    // The offset dominates the variance in raw second-moment subtraction.
    // Each row has 43 copies of each of the three offsets, or is constant.
    let mut values = Vec::new();
    for base in [65536f32, -65536.] {
        values.extend([base - 32., base, base + 32.].repeat(43));
    }
    values.extend([65536f32; 129]);
    let x = Tensor::<2>::from_data(TensorData::new(values, [3, 129]), dev);
    let centered = x.clone() - x.mean_dim(1);
    let v = centered.square().mean_dim(1);
    let expected = 2. * 32. * 32. / 3.;
    out("variance", v, [3, 1]).expect_values(&[expected, expected, 0.], MOMENT_EXTREMES_TOL)
}

#[test]
fn variance_large_offset_odd_extent_dispatched_ir() {
    // Sum, center, M2 and the common sample count share a single reducer.
    assert_eq!(
        assert_dispatched_fold("variance_large_offset_odd_extent", 4),
        1
    );
    assert_eq!(assert_dispatched_fold("chan_empty_lane_large_mean", 4), 1);
}

#[mini_neptune_tests(tol = LAYERNORM_BACKWARD_TOL)]
fn full_dx_nonuniform_gamma(dev: &Device) -> Output {
    let (x, q) = backward_inputs(dev);
    let xc = x.clone() - x.mean_dim(1);
    let inv = (xc.clone().square().mean_dim(1) + EPS).powf_scalar(-0.5);
    let qmean = q.clone().mean_dim(1);
    let ux = (q.clone() * xc.clone()).mean_dim(1);
    let dx = inv.clone() * (q - qmean - xc * inv.square() * ux);
    let expected: Vec<_> = [1., 4., -1., -3., -2.]
        .into_iter()
        .zip([2., 0., -2., 1., -1.])
        .map(|(q, x)| (q + 0.2 - x * 0.6 / (2. + EPS)) / (2. + EPS).sqrt())
        .collect();
    out("dx", dx, [1, 5]).expect_values(&expected, LAYERNORM_BACKWARD_TOL)
}

const CENTERED_STATISTICS_TOL: Tol = Tol::new(2e-4, 2e-5);

#[mini_neptune_tests(tol = CENTERED_STATISTICS_TOL, cases = |_| [
        ("covariance_shifted", false),
        ("weighted_covariance_shifted", true),
    ])]
fn covariance(dev: &Device, weighted: bool) -> Output {
    let x = rows(dev, [8192., 8193., 8195., 8196., 8199.]);
    let y = rows(dev, [-8189., -8194., -8191., -8186., -8193.]);
    let cov = if weighted {
        let w = rows(dev, [1., 1., 2., 4., 8.]);
        let total = w.clone().sum_dim(1);
        let mx = (w.clone() * x.clone()).sum_dim(1) / total.clone();
        let my = (w.clone() * y.clone()).sum_dim(1) / total.clone();
        (w * (x - mx) * (y - my)).sum_dim(1) / total
    } else {
        let mx = x.clone().mean_dim(1);
        let my = y.clone().mean_dim(1);
        ((x - mx) * (y - my)).mean_dim(1)
    };
    // E[xy] - E[x] E[y], calculated on the small unshifted integers.
    let expected = if weighted {
        44. / 16. - (79. / 16.) * (19. / 16.)
    } else {
        18. / 5. - 3. * (7. / 5.)
    };
    out("cov", cov, [1, 1]).expect_values(&[expected], CENTERED_STATISTICS_TOL)
}

#[mini_neptune_tests(tol = CENTERED_STATISTICS_TOL, cases = |_| [("third_central_moment_m3", false), ("skewness", true)])]
fn third_moment_and_skewness(dev: &Device, skew: bool) -> Output {
    let x = Tensor::<2>::from_data([[1024., 1024., 1024., 1025., 1028.], [5f32; 5]], dev);
    let xc = x.clone() - x.mean_dim(1);
    let m3 = xc.clone().powi_scalar(3).sum_dim(1);
    let value = if skew {
        (m3 / 5.) / (xc.square().mean_dim(1) + EPS).powf_scalar(1.5)
    } else {
        m3
    };
    let expected = if skew {
        4.8 / (2.4 + EPS).powf(1.5)
    } else {
        24.
    };
    out("value", value, [2, 1]).expect_values(&[expected, 0.], CENTERED_STATISTICS_TOL)
}

const LAYERNORM_LINEAR_TOL: Tol = Tol::new(3e-5, 3e-5);

#[mini_neptune_tests(tol = LAYERNORM_LINEAR_TOL, cases = |_| [("scalar_head", 1), ("two_heads", 2)])]
fn layernorm_linear(dev: &Device, heads: usize) -> Vec<Output> {
    let x = Tensor::<2>::from_data([[10002., 10000., 9998., 10001., 9999.], [5f32; 5]], dev);
    let gains = rows(dev, [0.5, 1., -1., 2., 0.25]);
    let beta = rows(dev, [1., 0., 2., -1., 3.]);
    let weights = rows(dev, [1., 2., 0., -2., 1.]);
    let xc = x.clone() - x.mean_dim(1);
    let var = xc.clone().square().mean_dim(1);
    let affine = xc / (var + EPS).sqrt() * gains + beta;
    let s = 1. / (2. + EPS).sqrt();
    if heads == 1 {
        let y = (affine * weights).sum_dim(1) + 0.5;
        vec![out("head", y, [2, 1]).expect_values(&[6.5 - 3.25 * s, 6.5], LAYERNORM_LINEAR_TOL)]
    } else {
        let w = Tensor::<2>::from_data([[1., 2., 0., -2., 1.], [0f32, 1., 3., 0., -1.]], dev);
        let bias = rows(dev, [0.5, -1.]);
        let y = (affine.unsqueeze_dim::<3>(1) * w.unsqueeze_dim::<3>(0))
            .sum_dim(2)
            .reshape([2, 2])
            + bias;
        let expected = [6.5 - 3.25 * s, 2. + 6.25 * s, 6.5, 2.];
        vec![out("heads", y, [2, 2]).expect_values(&expected, LAYERNORM_LINEAR_TOL)]
    }
}

const MOMENT_EXTREMES_TOL: Tol = Tol::new(2e-5, 2e-5);

#[mini_neptune_tests(route = Observe, tol = Tol::EXACT)]
fn large_auxiliary_weight_times_zero(dev: &Device) -> Output {
    let x = Tensor::<2>::ones([1, 32], dev);
    let q = Tensor::<2>::full([1, 32], 2f32.powi(126), dev);
    let u = (q * (x.clone() - x.mean_dim(1))).sum_dim(1);
    out("u", u, [1, 1]).expect_values(&[0.], Tol::EXACT)
}

#[mini_neptune_tests(route = Observe, tol = MOMENT_EXTREMES_TOL)]
fn welford_anchor_square_overflow(dev: &Device) -> Output {
    let a = 2f32.powi(62);
    let mut v = vec![a; 1024];
    v[0] = -a;
    let x = Tensor::<2>::from_data(TensorData::new(v, [1, 1024]), dev);
    let centered = x.clone() - x.mean_dim(1);
    let inv = centered.clone().square().mean_dim(1);
    let y = centered / (inv + EPS).sqrt();
    let mut expected = vec![1. / 1023f64.sqrt(); 1024];
    expected[0] = -1023f64.sqrt();
    out("y", y, [1, 1024]).expect_values(&expected, MOMENT_EXTREMES_TOL)
}

#[mini_neptune_tests(route = Observe, tol = MOMENT_EXTREMES_TOL)]
fn chan_empty_lane_large_mean(dev: &Device) -> Output {
    let base = 2f32.powi(66);
    let d = 2f32.powi(60);
    let x = Tensor::<2>::from_data(
        TensorData::new([base - d, base + d].repeat(8), [1, 16]),
        dev,
    );
    let centered = x.clone() - x.mean_dim(1);
    out("m2_scaled", centered.square().sum_dim(1) / (d * d), [1, 1])
        .expect_values(&[16.], MOMENT_EXTREMES_TOL)
}

#[mini_neptune_tests(route = Observe, tol = Tol::EXACT)]
fn second_moment_distinct_sources(dev: &Device) -> Output {
    let x = rows(dev, [0., 0., 0.]);
    let y = rows(dev, [1., 3., 5.]);
    let m2 = (y - x.mean_dim(1)).square().sum_dim(1);
    out("m2", m2, [1, 1]).expect_values(&[35.], Tol::EXACT)
}
