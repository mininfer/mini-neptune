//! Attention, dtype, and view regressions.
use crate::utils::{Output, Tol, out};
use burn::tensor::{
    Bool, DType, Device, Tensor, TensorData, activation, module::attention,
    ops::AttentionModuleOptions,
};
use burn_std::Slice;
use mini_neptune_test_macros::mini_neptune_tests;

const FP32: Tol = Tol::new(2e-6, 2e-5);

fn matrix4(dev: &Device, values: Vec<f32>, dims: [usize; 4]) -> Tensor<4> {
    Tensor::from_data(TensorData::new(values, dims), dev)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

// With D=4, appending 1/sqrt(D) halves the second logit.
#[mini_neptune_tests(route = Observe, tol = FP32, cases = |_| [("unscaled", 1.0f32), ("scaled_by_sqrt_d", 0.5)])]
fn primitive_attention_scale(dev: &Device, scale: f32) -> Output {
    let q = matrix4(dev, vec![1., 0., 0., 0., -1., 0., 0., 0.], [1, 1, 2, 4]);
    let k = matrix4(dev, vec![0., 0., 0., 0., 2., 0., 0., 0.], [1, 1, 2, 4]);
    let v = matrix4(dev, vec![0., 2., 1., -2.], [1, 1, 2, 2]);
    dev.sync().unwrap();
    let scores = q.matmul(k.swap_dims(2, 3));
    let scores = if scale == 1.0 {
        scores
    } else {
        scores.mul_scalar(scale)
    };
    let y = activation::softmax(scores, 3).matmul(v);
    let p = sigmoid(2. * f64::from(scale));
    let expected = [p, 2. - 4. * p, 1. - p, 2. - 4. * (1. - p)];
    out("weighted_values", y, [1, 1, 2, 2]).expect_values(&expected, FP32)
}

// Each KV head has distinct keys and values. Queries sharing a KV head use opposite signs.
#[mini_neptune_tests(route = Observe, tol = FP32, cases = |_| [("mha", 1usize), ("gqa_two_queries_per_kv", 2)])]
fn primitive_attention_head_mapping(dev: &Device, group: usize) -> Output {
    let hq = 2 * group;
    let mut q_data = Vec::new();
    let mut expected = Vec::new();
    for head in 0..hq {
        let sign = if head % 2 == 0 { 1.0f32 } else { -1.0 };
        q_data.extend([sign, 0., 0., 0.]);
        let kv_head = head / group;
        let p = sigmoid(f64::from(sign) * [1., -2.][kv_head]);
        let (v0, v1) = [(3., -1.), (-4., 6.)][kv_head];
        expected.push((1. - p) * v0 + p * v1);
    }
    let q = matrix4(dev, q_data, [2, group, 1, 4]);
    let k = matrix4(
        dev,
        vec![
            0., 0., 0., 0., 2., 0., 0., 0., 0., 0., 0., 0., -4., 0., 0., 0.,
        ],
        [2, 1, 2, 4],
    )
    .expand([2, group, 2, 4]);
    let v = matrix4(dev, vec![3., -1., -4., 6.], [2, 1, 2, 1]).expand([2, group, 2, 1]);
    dev.sync().unwrap();
    let scores = q.matmul(k.swap_dims(2, 3)).mul_scalar(0.5);
    let values = activation::softmax(scores, 3).matmul(v).reshape([1, hq]);
    out("heads", values, [1, hq]).expect_values(&expected, FP32)
}

// A finite mask fill retains probability mass. An entirely masked row is uniform.
#[mini_neptune_tests(route = Observe, tol = FP32, cases = |_| [
        ("fill_zero", 0.0f32, sigmoid(2.)),
        ("fill_large_negative", -1e4, 1.),
    ])]
fn finite_attention_mask_fill(dev: &Device, fill: f32, p0: f64) -> Output {
    let q = matrix4(dev, vec![1., 0., 0., 0., 1., 0., 0., 0.], [1, 1, 2, 4]);
    let k = matrix4(dev, vec![-9., 0., 0., 0., 2., 0., 0., 0.], [1, 1, 2, 4]);
    let v = matrix4(dev, vec![0., 1.], [1, 1, 2, 1]);
    let mask = Tensor::<4, Bool>::from_data(
        TensorData::new(vec![true, false, true, true], [1, 1, 2, 2]),
        dev,
    );
    dev.sync().unwrap();
    let scores = q.matmul(k.swap_dims(2, 3)).mask_fill(mask, fill);
    let y = activation::softmax(scores, 3).matmul(v);
    out("values", y, [1, 1, 2, 1]).expect_values(&[p0, 0.5], FP32)
}

// A causal first query sees only v0. The other query distinguishes the
// softcap from plain scaling and makes a silently ignored option observable.
#[mini_neptune_tests(tol = FP32, cases = |_| [
        ("default", false, None),
        ("causal_softcap_one", true, Some(1.0f64)),
    ])]
fn native_attention_options(dev: &Device, causal: bool, cap: Option<f64>) -> Output {
    let q = matrix4(dev, vec![1., 0., 0., 0., -1., 0., 0., 0.], [1, 1, 2, 4]);
    let k = matrix4(dev, vec![0., 0., 0., 0., 2., 0., 0., 0.], [1, 1, 2, 4]);
    let v = matrix4(dev, vec![0., 2., 1., -2.], [1, 1, 2, 2]);
    dev.sync().unwrap();
    let y = attention(
        q,
        k,
        v,
        None,
        None,
        None,
        AttentionModuleOptions {
            is_causal: causal,
            softcap: cap,
            ..Default::default()
        },
    );
    let score = cap.map_or(1., |t| t * (1. / t).tanh());
    let p0 = if causal { 0. } else { sigmoid(score) };
    let p1 = sigmoid(-score);
    let expected = [p0, 2. - 4. * p0, p1, 2. - 4. * p1];
    out("values", y, [1, 1, 2, 2]).expect_values(&expected, FP32)
}

#[mini_neptune_tests(route = Observe, tol = Tol::EXACT, cases = |dev: &Device| {
    let mut cases = vec![("fp32", DType::F32, 16_777_216.0)];
    if dev.supports_dtype(DType::BF16) {
        cases.push(("bf16", DType::BF16, 256.0));
    }
    cases
})]
fn attention_qk_rounding_tie(dev: &Device, dtype: DType, base: f32) -> Output {
    // The dot products are base + 1 and base. They round to the same score in dtype.
    let q = matrix4(dev, vec![1., 1.], [1, 1, 1, 2]).cast(dtype);
    let k = matrix4(dev, vec![base, 1., base, 0.], [1, 1, 2, 2]).cast(dtype);
    let v = matrix4(dev, vec![1., 0.], [1, 1, 2, 1]).cast(dtype);
    dev.sync().unwrap();
    let options = AttentionModuleOptions {
        scale: Some(1.),
        ..Default::default()
    };
    let y = attention(q, k, v, None, None, None, options);
    out("value", y, [1, 1, 1, 1]).expect_dtype(dtype)
}

// With 513 keys, the mask selects no keys, just the tail, or two equal scores.
#[mini_neptune_tests(tol = FP32)]
fn native_attention_masked_tail(dev: &Device) -> Output {
    let (nq, nk, d, dv) = (3, 513, 8, 5);
    let q = Tensor::<4>::zeros([1, 1, nq, d], dev);
    let k = Tensor::<4>::zeros([1, 1, nk, d], dev);
    let mut values = vec![43f32; nk * dv];
    for c in 0..dv {
        values[c] = c as f32 + 2.;
        values[(nk - 1) * dv + c] = 12. - 3. * c as f32;
    }
    let v = matrix4(dev, values, [1, 1, nk, dv]);
    let mut mask = vec![true; nq * nk];
    mask[2 * nk - 1] = false;
    mask[2 * nk] = false;
    mask[3 * nk - 1] = false;
    let mask = Tensor::<4, Bool>::from_data(TensorData::new(mask, [1, 1, nq, nk]), dev);
    dev.sync().unwrap();
    let y = attention(
        q,
        k,
        v,
        Some(mask),
        None,
        None,
        AttentionModuleOptions::default(),
    );
    let actual = out("empty_tail_tie", y, [1, 1, nq, dv]);
    // Row 0 is checked against unmodified Burn; the last two have independent exact witnesses.
    actual.expect_slice(dv, &[12., 9., 6., 3., 0., 7., 6., 5., 4., 3.], Tol::EXACT)
}

#[mini_neptune_tests(route = Observe, tol = Tol::EXACT)]
fn narrow_before_widen(dev: &Device) -> Vec<Output> {
    let x = Tensor::<2>::from_data([[256f32, 257.]], dev);
    let narrow = x.cast(DType::BF16);
    let rounded = activation::softmax(narrow.clone(), 1);
    let widened = activation::softmax(narrow.cast(DType::F32), 1);
    let a = out("bf16", rounded, [1, 2]).expect_values(&[0.5, 0.5], Tol::EXACT);
    let a = a.expect_dtype(DType::BF16);
    let b = out("fp32", widened, [1, 2]).expect_values(&[0.5, 0.5], Tol::EXACT);
    let b = b.expect_dtype(DType::F32);
    vec![a, b]
}

#[mini_neptune_tests(route = Observe, tol = Tol::EXACT)]
fn mask_fill_halfway(dev: &Device) -> Output {
    let x = Tensor::<2>::from_data([[256f32, 17.]], (dev, DType::BF16));
    let mask = Tensor::<2, Bool>::from_data([[false, true]], dev);
    let y = activation::softmax(x.mask_fill(mask, 257.).cast(DType::F32), 1);
    out("probabilities", y, [1, 2]).expect_values(&[0.5, 0.5], Tol::EXACT)
}

#[mini_neptune_tests(tol = FP32)]
fn step_two_after_softmax(dev: &Device) -> Output {
    let rows = [[0f32, 1., 2., 3., 4.], [1., 0., 4., 3., 2.]];
    let x = Tensor::<2>::from_data(rows, dev);
    dev.sync().unwrap();
    let p = activation::softmax(x, 1);
    let odd = p
        .clone()
        .slice([Slice::new(0, None, 1), Slice::new(1, None, 2)]);
    let even = p.slice([Slice::new(0, None, 1), Slice::new(0, None, 2)]);
    let y = Tensor::cat(vec![odd, even], 1);
    let mut expected = Vec::new();
    for row in rows {
        let ex = row.map(|x| f64::from(x).exp());
        let sum: f64 = ex.iter().sum();
        expected.extend([1, 3, 0, 2, 4].map(|i| ex[i] / sum));
    }
    out("reordered", y, [2, 5]).expect_values(&expected, FP32)
}

#[mini_neptune_tests(tol = Tol::EXACT)]
fn row_sum_reshaped_to_column_bias(dev: &Device) -> Output {
    let x = Tensor::<2>::from_data(
        [[0f32, 1., 2., 3.], [0., 4., 5., 6.], [0., 7., 8., 9.]],
        dev,
    )
    .slice([0..3, 1..4]);
    let sums = x.clone().sum_dim(1).reshape([1, 3]);
    out("added", x + sums, [3, 3])
        .expect_values(&[7., 17., 27., 10., 20., 30., 13., 23., 33.], Tol::EXACT)
}

// RMS uses the sliced Q features. The rotation swaps feature pairs and preserves the tail.
#[mini_neptune_tests(tol = FP32)]
fn q_slice_and_untouched_tail(dev: &Device) -> Output {
    let x = Tensor::<2>::from_data(
        [
            [91f32, 1., 2., 3., 4., 5., -37.],
            [83., -1., 2., -3., 4., -5., -29.],
        ],
        dev,
    )
    .slice([0..2, 1..6]);
    let sin = Tensor::<2>::from_data([[0f32], [1.]], dev);
    let cos = Tensor::<2>::from_data([[1f32], [0.]], dev);
    dev.sync().unwrap();
    let rms = (x.clone().powi_scalar(2).mean_dim(1) + 1e-5).sqrt();
    let z = x / rms;
    let a = z.clone().slice([0..2, 2..4]);
    let b = z.clone().slice([0..2, 0..2]);
    let tail = z.slice([0..2, 4..5]);
    let y = Tensor::cat(
        vec![
            a.clone() * cos.clone() - b.clone() * sin.clone(),
            b * cos + a * sin,
            tail,
        ],
        1,
    );
    let inv = (11.0f64 + 1e-5).sqrt().recip();
    let expected = [3., 4., 1., 2., 5., 1., -2., -3., 4., -5.].map(|x| x * inv);
    out("rotated", y, [2, 5]).expect_values(&expected, FP32)
}
