//! Precision, view and lifetime regressions.
use crate::utils::{Output, Tol, out};
use burn::tensor::{Bool, DType, Device, Tensor, TensorData};
use mini_neptune_test_macros::mini_neptune_tests;

const POWER_AND_SHARED_SLICE_TOL: Tol = Tol::new(1e-6, 1e-6);

#[mini_neptune_tests(tol = Tol::EXACT)]
fn sliced_tiny_positive_exponent(dev: &Device) -> Output {
    let x = Tensor::<2>::from_data([[9f32, 0., 1.]], dev).slice([0..1, 1..3]);
    // Rounding the exponent down to zero would give [0, 1].
    let denom = x.clone().powf_scalar(1e-10).mean_dim(1);
    out("ratio", x / denom, [1, 2]).expect_values(&[0., 2.], Tol::EXACT)
}

#[mini_neptune_tests(route = Observe, tol = POWER_AND_SHARED_SLICE_TOL)]
fn fractional_moment_preserves_sibling_view(dev: &Device) -> Vec<Output> {
    let shared = Tensor::<2>::from_data([[1f32, 3., 8., 10., 20., 30.]], dev).reshape([2, 3]);
    let x = shared.clone().slice([0..1, 0..3]);
    let centered = x.clone() - x.mean_dim(1);
    let moment = centered.clone().abs().powf_scalar(1.5).mean_dim(1);
    let y = centered / moment;
    dev.sync().unwrap();
    let sibling = shared.slice([1..2, 0..3]);
    let d = 3. + 3f64.sqrt();
    let sum = out("sum", y + sibling.clone(), [1, 3]).expect_values(
        &[10. - 3. / d, 20. - 1. / d, 30. + 4. / d],
        POWER_AND_SHARED_SLICE_TOL,
    );
    vec![
        sum,
        out("sibling", sibling, [1, 3]).expect_values(&[10., 20., 30.], Tol::EXACT),
    ]
}

const EXTREME_MEANS_TOL: Tol = Tol::new(1e-6, 1e-6);

#[mini_neptune_tests(tol = EXTREME_MEANS_TOL)]
fn sliced_mixed_magnitudes(dev: &Device) -> Output {
    let (rows, cols) = (11, 23);
    let big = 2f32.powi(104);
    let mut data = vec![0f32; rows * (cols + 1)];
    let mut expected = Vec::new();
    for (r, row) in data.chunks_exact_mut(cols + 1).enumerate() {
        // Column zero is an unused sentinel in each physical row.
        row[0] = -99.;
        for (c, x) in row[1..].iter_mut().enumerate() {
            *x = if r < 10 {
                (r * cols + c + 1) as f32 * 0.375 - 4.
            } else if c.is_multiple_of(2) {
                big * 0.5
            } else {
                big
            };
        }
        let mean = row[1..].iter().map(|&x| f64::from(x)).sum::<f64>() / cols as f64;
        expected.extend(row[1..].iter().map(|&x| f64::from(x) / mean));
    }
    let x = Tensor::<2>::from_data(TensorData::new(data, [rows, cols + 1]), dev)
        .slice([0..rows, 1..cols + 1]);
    out("ratio", x.clone() / x.mean_dim(1), [rows, cols])
        .expect_values(&expected, EXTREME_MEANS_TOL)
}

#[mini_neptune_tests(route = Observe, tol = Tol::EXACT)]
fn twenty_three_max_values_follow_burn(dev: &Device) -> Vec<Output> {
    // Compare both the mean and its quotient against ordinary Burn on overflow.
    let mut values = vec![f32::MAX; 24];
    values[0] = 0.;
    let x = Tensor::<2>::from_data(TensorData::new(values, [1, 24]), dev).slice([0..1, 1..24]);
    let mean = x.clone().mean_dim(1);
    let ratio = x / mean.clone();
    vec![out("ratio", ratio, [1, 23]), out("mean", mean, [1, 1])]
}

fn normalized_bf16(x: Tensor<2>, gamma: Tensor<1>) -> Tensor<2> {
    let x = x.cast(DType::F32);
    let rms = (x.clone().square().mean_dim(1) + 1e-5).sqrt();
    ((x / rms) * gamma.unsqueeze::<2>()).cast(DType::BF16)
}

fn x_with_signs(dev: &Device, rows: usize, cols: usize) -> Tensor<2> {
    let data = (0..rows * cols)
        .map(|i| {
            let r = i / cols;
            let mag = (1 + r % 3) as f32;
            if (r + i % cols).is_multiple_of(2) {
                mag
            } else {
                -mag
            }
        })
        .collect::<Vec<_>>();
    Tensor::from_data(TensorData::new(data, [rows, cols]), (dev, DType::BF16))
}

const COLS: usize = 5;
// Values immediately before and after the BF16 rounding boundary.
const GAINS: [f32; COLS] = [1.0029, 1.001, 0.50098, 2.0058, 1.503];
const NARROWED: [f64; COLS] = [1., 1., 0.5, 2., 1.5];
// RMS is very close to the absolute magnitude of each row. The FP32 gains
// round to these BF16 values after normalization, well away from a midpoint.
#[mini_neptune_tests(tol = Tol::EXACT)]
fn sliced_hidden_and_offset_modulation(dev: &Device) -> Output {
    let rows = 6;
    let x = x_with_signs(dev, rows, COLS).slice([2..rows, 0..COLS]);
    let shift = [-1f32, 0.25, 0.5, -0.25, 1.];
    let scale = [0., 0.5, -0.5, 1., 0.];
    let mut slots = vec![99f32; 2 * COLS];
    slots.extend(shift);
    slots.extend(scale);
    let table = Tensor::<3>::from_data(TensorData::new(slots, [2, 2, COLS]), (dev, DType::BF16));
    let normalized = normalized_bf16(x, Tensor::from_data(GAINS, dev));
    let bias = table
        .clone()
        .slice([1..2, 0..1, 0..COLS])
        .reshape([1, COLS]);
    let gain = table.slice([1..2, 1..2, 0..COLS]).reshape([1, COLS]);
    let y = normalized * (gain + 1.) + bias;
    let expected: Vec<_> = (2..rows)
        .flat_map(|r| {
            (0..COLS).map(move |c| {
                let sign = if (r + c).is_multiple_of(2) { 1. } else { -1. };
                sign * NARROWED[c] * (1. + f64::from(scale[c])) + f64::from(shift[c])
            })
        })
        .collect();
    let output = out("modulated", y.cast(DType::F32), [rows - 2, COLS]);
    output
        .expect_dtype(DType::F32)
        .expect_values(&expected, Tol::EXACT)
}

#[mini_neptune_tests(tol = Tol::EXACT)]
fn three_segment_mask_where_adaln(dev: &Device) -> Output {
    let rows = 7;
    let shifts = [
        [-1f32, -1., -0.5, -2., -1.5],
        [0.25, 0.5, 0.75, 1., 1.25],
        [2., 1., 0., -1., -2.],
    ];
    // In segment zero 1 + 2^-8 is a BF16 tie which rounds to 1. In its
    // positive lanes the shift cancels the NARROWED result exactly.
    let scales = [1. / 256f32, 1., -0.5];
    let mut table = vec![41f32; 3 * 6 * COLS];
    for seg in 0..3 {
        let offset = seg * 6 * COLS;
        table[offset..offset + COLS].copy_from_slice(&shifts[seg]);
        table[offset + COLS..offset + 2 * COLS].fill(scales[seg]);
    }
    let table = Tensor::<3>::from_data(TensorData::new(table, [3, 6, COLS]), (dev, DType::BF16));
    let norm = normalized_bf16(x_with_signs(dev, rows, COLS), Tensor::from_data(GAINS, dev));
    let slot = |seg: usize, col: usize| {
        table
            .clone()
            .slice([seg..seg + 1, col..col + 1, 0..COLS])
            .reshape([1, COLS])
    };
    let modulate = |seg| norm.clone() * (slot(seg, 1) + 1.) + slot(seg, 0);
    let mask = |a: usize, b: usize| {
        Tensor::<2, Bool>::from_data(
            TensorData::new(
                (0..rows).map(|r| (a..b).contains(&r)).collect::<Vec<_>>(),
                [rows, 1],
            ),
            dev,
        )
        .expand([rows, COLS])
    };
    let y = modulate(0)
        .mask_where(mask(2, 5), modulate(1))
        .mask_where(mask(5, 7), modulate(2));
    let expected: Vec<_> = (0..rows)
        .flat_map(|r| {
            (0..COLS).map(move |c| {
                let seg = if r < 2 {
                    0
                } else if r < 5 {
                    1
                } else {
                    2
                };
                let sign = if (r + c).is_multiple_of(2) { 1. } else { -1. };
                sign * NARROWED[c] * [1., 2., 0.5][seg] + f64::from(shifts[seg][c])
            })
        })
        .collect();
    out("modulated", y.cast(DType::F32), [rows, COLS])
        .expect_dtype(DType::F32)
        .expect_values(&expected, Tol::EXACT)
}
