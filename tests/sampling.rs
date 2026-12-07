//! Exponential sums and dynamic cutoff tests.
use crate::utils::{Output, Tol, out};
use burn::tensor::{Device, Tensor, TensorData};
use mini_neptune_test_macros::mini_neptune_tests;

fn row(dev: &Device, data: Vec<f32>) -> Tensor<2> {
    let n = data.len();
    Tensor::from_data(TensorData::new(data, [1, n]), dev)
}

const LOGSUMEXP_TOL: Tol = Tol::new(8e-5, 1e-7);

// A direct exp overflows on the row shifted by +1000.
#[mini_neptune_tests(tol = LOGSUMEXP_TOL)]
fn logsumexp_shift_in_both_directions(dev: &Device) -> Output {
    let x = Tensor::<2>::from_data(
        [[0.0f32; 3], [1000., 999., 998.], [-1000., -1001., -1002.]],
        dev,
    );
    let max = x.clone().max_dim(1);
    let y = max.clone() + (x - max).exp().sum_dim(1).log();
    let mass = 1. + (-1.0f64).exp() + (-2.0f64).exp();
    out("logsumexp", y, [3, 1]).expect_values(
        &[3.0f64.ln(), 1000. + mass.ln(), -1000. + mass.ln()],
        LOGSUMEXP_TOL,
    )
}

const CENTERED_ENTROPY_TOL: Tol = Tol::new(3e-6, 2e-5);

// The explicit mask_where guards the whole-row denominator.
#[mini_neptune_tests(tol = CENTERED_ENTROPY_TOL)]
fn centered_entropy_uniform_shifted_partial_and_empty(dev: &Device) -> Output {
    let ni = f32::NEG_INFINITY;
    let z = Tensor::<2>::from_data(
        [[3.0f32; 3], [1000., 999., 998.], [1., ni, 0.], [ni; 3]],
        dev,
    );
    let zeros = Tensor::<2>::zeros([4, 1], dev);
    let d = z.clone() - z.max_dim(1);
    let weights = d.clone().exp();
    let mass = weights.clone().sum_dim(1);
    let moment = (weights * d).sum_dim(1);
    let h = zeros.mask_where(
        mass.clone().greater_elem(0.),
        mass.clone().log() - moment / mass,
    );
    let a = (-1.0f64).exp();
    let b = (-2.0f64).exp();
    let s = 1. + a + b;
    // A partially masked row still evaluates 0 * -infinity in the numerator.
    out("entropy", h, [4, 1]).expect_values(
        &[3.0f64.ln(), s.ln() + (a + 2. * b) / s, f64::NAN, 0.],
        CENTERED_ENTROPY_TOL,
    )
}

fn minp_weights(z: Tensor<2>, log_min_p: f32) -> Tensor<2> {
    let max = z.clone().max_dim(1);
    let below = z.clone().lower(max.clone() + log_min_p);
    (z - max).exp().mask_fill(below, 0.)
}

fn minp_logits(dev: &Device) -> Tensor<2> {
    let ni = f32::NEG_INFINITY;
    Tensor::<2>::from_data(
        [
            [3.0f32, 0., 0., 0., 0., 0., 0., 0., 2.],
            [
                10_003., 10_000., 10_000., 10_000., 10_000., 10_000., 10_000., 10_000., 10_002.,
            ],
            [4.; 9],
            [ni, ni, -1., ni, ni, 0., ni, ni, ni],
        ],
        dev,
    )
}

const MINP_TOL: Tol = Tol::new(2e-6, 2e-5);

// Check the partition separately because normalization can hide a scale error.
#[mini_neptune_tests(tol = MINP_TOL)]
fn partition_peaks_plateau_and_mask(dev: &Device) -> Output {
    let t = (-1.0f64).exp();
    let s = 1. + t;
    let mass = minp_weights(minp_logits(dev), 0.1f32.ln()).sum_dim(1);
    out("mass", mass, [4, 1]).expect_values(&[s, s, 9., s], MINP_TOL)
}

#[mini_neptune_tests(tol = MINP_TOL)]
fn normalized_peaks_plateau_and_mask(dev: &Device) -> Output {
    let t = (-1.0f64).exp();
    let s = 1. + t;
    let w = minp_weights(minp_logits(dev), 0.1f32.ln());
    let s_row = w.clone().sum_dim(1);
    let p = Tensor::<2>::zeros([4, 9], dev).mask_where(s_row.clone().greater_elem(0.), w / s_row);
    let mut expected = vec![0.; 4 * 9];
    for r in 0..2 {
        expected[r * 9] = 1. / s;
        expected[r * 9 + 8] = t / s;
    }
    expected[18..27].fill(1. / 9.);
    expected[27 + 2] = t / s;
    expected[27 + 5] = 1. / s;
    out("p", p, [4, 9]).expect_values(&expected, MINP_TOL)
}

#[mini_neptune_tests(tol = Tol::EXACT)]
fn guarded_all_masked_probabilities(dev: &Device) -> Output {
    let w = minp_weights(row(dev, vec![f32::NEG_INFINITY; 9]), 0.1f32.ln());
    let s_row = w.clone().sum_dim(1);
    let p = Tensor::<2>::zeros([1, 9], dev).mask_where(s_row.clone().greater_elem(0.), w / s_row);
    out("p", p, [1, 9]).expect_values(&[0.; 9], Tol::EXACT)
}

const MINP_CUTOFF_REGRESSIONS_TOL: Tol = Tol::new(2e-6, 2e-5);

// At 2^24 the addition rounds the cutoff to the second score. Moving
// delta to the other side of the comparison would drop a qualifying sample.
#[mini_neptune_tests(route = One, tol = MINP_TOL, cases = |_| [("inclusive", false), ("strict", true)])]
fn rounded_cutoff_partition(dev: &Device, strict: bool) -> Output {
    let z = Tensor::<2>::from_data(
        [
            [16_777_216.0f32, 16_777_215.0],
            [f32::NEG_INFINITY; 2],
            [f32::NAN, 1.0],
        ],
        dev,
    );
    let m = z.clone().max_dim(1);
    let cutoff = m.clone() + (-0.75f32);
    let mask = if strict {
        z.clone().lower_equal(cutoff)
    } else {
        z.clone().lower(cutoff)
    };
    let mass = (z - m).exp().mask_fill(mask, 0.).sum_dim(1);
    let first = if strict { 1.0 } else { 1.0 + (-1.0f64).exp() };
    let empty = if strict { 0.0 } else { f64::NAN };
    out("mass", mass, [3, 1]).expect_values(&[first, empty, f64::NAN], MINP_TOL)
}

#[test]
fn rounded_cutoff_reaches_the_repair_solver() {
    use neptune_cas::{CoreExpr as E, VarRole};
    let z = E::Role(VarRole::ElemInput(0));
    let m = E::Role(VarRole::Producer(0, 0));
    let cutoff = E::Add(m.clone().into(), E::from_f64(-0.75).unwrap().into());
    let weight = E::Exp(E::Sub(z.clone().into(), m.into()).into());

    for (variant, pred) in [
        ("inclusive", E::Lt(z.clone().into(), cutoff.clone().into())),
        ("strict", E::Le(z.into(), cutoff.into())),
    ] {
        let worker = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "sampling::rounded_cutoff_partition::parity",
                "--nocapture",
            ])
            .env("MINI_NEPTUNE_MATRIX_WORKER", "neptune")
            .env("MINI_NEPTUNE_TEST_VARIANT", variant)
            .env("NEPTUNE_TRACE_CAS", "1")
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&worker.stderr);
        assert!(worker.status.success(), "{log}");
        let source = E::Select(pred.into(), E::Lit(0, 0).into(), weight.clone().into());
        let expected = format!("singleton: [{source:?}]");
        assert!(
            log.lines().any(|line| line
                .starts_with("[NeptuneCAS] NonSeparableExpression: FoldProblem")
                && line.contains("merge: [Max(Role(Left(0)), Role(Right(0)))]")
                && line.contains("merge: [Add(Role(Left(0)), Role(Right(0)))]")
                && line.contains(&expected)),
            "{variant}: {log}"
        );
    }
}

#[mini_neptune_tests(tol = MINP_CUTOFF_REGRESSIONS_TOL)]
fn strict_vs_inclusive_ties(dev: &Device) -> Output {
    let mut xs = vec![0f32; 128];
    xs[127] = 1.;
    let z = row(dev, xs);
    let max = z.clone().max_dim(1);
    let cutoff = max.clone() - 1.;
    let w = (z.clone() - max).exp();
    let inclusive = w
        .clone()
        .mask_fill(z.clone().lower(cutoff.clone()), 0.)
        .sum_dim(1);
    let strict = w.mask_fill(z.lower_equal(cutoff), 0.).sum_dim(1);
    out("inclusive_minus_strict", inclusive - strict, [1, 1])
        .expect_values(&[127. * (-1.0f64).exp()], MINP_CUTOFF_REGRESSIONS_TOL)
}

// All nine candidates occupy the same residue modulo 128.
#[mini_neptune_tests(tol = MINP_CUTOFF_REGRESSIONS_TOL)]
fn ninth_candidate_in_tail(dev: &Device) -> Output {
    const STRIDE: usize = 128;
    const N: usize = STRIDE * 9;
    let mut xs = vec![-8f32; 2 * N];
    for (r, xs) in xs.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        xs[..STRIDE].fill(0.);
        for k in 0..8 {
            xs[STRIDE - 1 + k * STRIDE] = 3.;
        }
        if r == 0 {
            xs[STRIDE - 1] = 2.;
        }
        xs[N - 1] = 4.;
    }
    let z = Tensor::<2>::from_data(TensorData::new(xs, [2, N]), dev);
    let s = minp_weights(z, -1.).sum_dim(1);
    let e = (-1.0f64).exp();
    out("mass", s, [2, 1]).expect_values(&[1. + 7. * e, 1. + 8. * e], MINP_CUTOFF_REGRESSIONS_TOL)
}

#[mini_neptune_tests(route = Observe, tol = Tol::EXACT)]
fn nonempty_underflowed_denominator(dev: &Device) -> Output {
    let x = row(dev, vec![0.; 128]);
    let mut ys = vec![-128.; 128];
    ys[127] = 0.;
    let y = row(dev, ys);
    let max = x.clone().max_dim(1);
    let denom = y.clone().exp().sum_dim(1);
    let actual = ((x - max).exp() * y / denom).sum_dim(1);
    out("sum", actual, [1, 1]).expect_values(&[-16256.], Tol::EXACT)
}

#[mini_neptune_tests(route = Observe, tol = Tol::EXACT)]
fn independent_max_local_overflow(dev: &Device) -> Output {
    let mut xs = vec![-64.; 128];
    xs[127] = 0.;
    let y = row(dev, vec![0.; 128]);
    let x = row(dev, xs);
    let sum = (y - x.max_dim(1) * 2.5).exp().sum_dim(1);
    out("sum", sum, [1, 1]).expect_values(&[128.], Tol::EXACT)
}

#[mini_neptune_tests(route = Observe, tol = Tol::EXACT)]
fn zero_factor_keeps_prefix(dev: &Device) -> Output {
    let mut xs = vec![0.; 256];
    xs[128..].fill(1.);
    let x = row(dev, xs);
    let ones = row(dev, vec![1.; 256]);
    let sum = (ones * x.max_dim(1)).sum_dim(1);
    out("sum", sum, [1, 1]).expect_values(&[256.], Tol::EXACT)
}

#[mini_neptune_tests(tol = Tol::EXACT)]
fn positive_factor_keeps_zero_maximum(dev: &Device) -> Output {
    let x = Tensor::<2>::from_data([[0.0f32; 3], [1., -1., 2.]], dev);
    let y = Tensor::<2>::from_data([[1.0f32, -2., 5.], [3., 4., -2.]], dev);
    let factor = x.max_dim(1).square() + 1.0;
    let weighted = (y * factor).sum_dim(1);
    out("sum", weighted, [2, 1]).expect_values(&[4., 25.], Tol::EXACT)
}

#[mini_neptune_tests(tol = Tol::EXACT)]
fn cancelled_signed_sum(dev: &Device) -> Output {
    let z = row(dev, vec![3.; 128]);
    let signs = row(dev, [1., -1.].repeat(64));
    let max = z.clone().max_dim(1);
    let denom = ((z - max).exp() * signs.clone()).sum_dim(1);
    let large = (signs.clone() / denom).abs().greater_elem(1.);
    let y = signs.mask_fill(large, 7.);
    out("y", y, [1, 128]).expect_values(&[7.; 128], Tol::EXACT)
}

const PERFORMER_TWO_PRODUCERS_TOL: Tol = Tol::new(2e-6, 2e-5);

// The denominator depends only on y.
#[mini_neptune_tests(tol = PERFORMER_TWO_PRODUCERS_TOL)]
fn performer_independent_denominator(dev: &Device) -> Output {
    let x = Tensor::<2>::from_data([[2.0f32, 1., 0.], [-2., 0., -1.]], dev);
    let y = Tensor::<2>::from_data([[2.0f32, -1., 0.], [3., 0., -2.]], dev);
    let max = x.clone().max_dim(1);
    let denominator = (y.clone().abs() + 0.05).sum_dim(1);
    let result = ((x - max).exp() * y / denominator).sum_dim(1);
    let e = (-1.0f64).exp();
    out("sum", result, [2, 1]).expect_values(
        &[(2. - e) / 3.15, (3. * e * e - 2. * e) / 5.15],
        PERFORMER_TWO_PRODUCERS_TOL,
    )
}
