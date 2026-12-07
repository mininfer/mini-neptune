//! Compare the result of solve with the original reductions on concrete rows.
mod support;

use neptune_cas::{
    CoreExpr as E, CoreExpr::Role, FoldPlan, FoldProblem, ValueDomain, VarRole::*, solve,
};
use support::check;

const POSITIVE: ValueDomain = ValueDomain {
    non_negative: true,
    strictly_positive: true,
    fp_provably_nonzero: true,
    monotonic_non_decreasing: false,
};

fn sum(x: E) -> FoldPlan {
    FoldPlan {
        singleton: vec![x],
        merge: vec![E::Add(Role(Left(0)).into(), Role(Right(0)).into())],
        finish: vec![Role(Left(0))],
    }
}

fn maximum(x: E) -> FoldPlan {
    FoldPlan {
        merge: vec![E::Max(Role(Left(0)).into(), Role(Right(0)).into())],
        ..sum(x)
    }
}

fn graph(folds: Vec<FoldPlan>, outputs: Vec<E>) -> FoldProblem {
    FoldProblem {
        folds,
        outputs,
        domains: vec![],
    }
}

fn result(i: u16) -> E {
    Role(Producer(i, 0))
}
fn number(x: f64) -> E {
    E::from_f64(x).unwrap()
}
fn sub(x: E, y: E) -> E {
    E::Sub(x.into(), y.into())
}
fn mul(x: E, y: E) -> E {
    E::Mul(x.into(), y.into())
}
fn div(x: E, y: E) -> E {
    E::Div(x.into(), y.into())
}
fn pow(x: E, k: i32) -> E {
    E::Powi(x.into(), k)
}

#[test]
fn constant_factor_in_a_sum() {
    let x = Role(ElemInput(0));
    let mut source = graph(vec![sum(mul(Role(Invariant(0)), x))], vec![result(0)]);
    source.domains.push((Invariant(0), ValueDomain::default()));
    let plan = solve(&source).unwrap();
    let rows = [[1.], [-4.], [7.], [0.5]];
    for a in [-2.0, 0.0, 0.125] {
        let expected = rows.iter().map(|[x]| a * x).sum();
        check(&plan, &rows, &[a], &[expected]);
    }
}

#[test]
fn sum_and_independent_sum_of_squares() {
    let rows = [[1.], [3.], [5.]];
    let x = Role(ElemInput(0));
    let single = graph(vec![sum(x.clone())], vec![result(0)]);
    let plan = solve(&single).unwrap();
    check(&plan, &[[7.]], &[], &[7.]);
    check(&plan, &rows, &[], &[9.]);

    let both = graph(
        vec![sum(x.clone()), sum(pow(x, 2))],
        vec![result(1), result(0), result(1)],
    );
    check(&solve(&both).unwrap(), &rows, &[], &[35., 9., 35.]);
}

// S = sum(x), T = sum((x - S/d)^2). The source divisor need not equal the row count.
fn squared_deviations(d: E) -> FoldProblem {
    let x = Role(ElemInput(0));
    let delta = sub(x.clone(), div(result(0), d));
    graph(vec![sum(x), sum(pow(delta, 2))], vec![result(1), result(0)])
}

#[test]
fn variance_preserves_repeated_samples_when_reordered() {
    // The same multiset has total 9 and deviations [-1, -1, 2].
    let plan = solve(&squared_deviations(number(3.))).unwrap();
    for xs in [[2., 2., 5.], [2., 5., 2.], [5., 2., 2.]] {
        check(&plan, &xs.map(|x| [x]), &[], &[6., 9.]);
    }
}

#[test]
fn sum_of_squared_deviations_and_reusing_its_two_outputs() {
    let rows = [[1.], [3.], [5.]];
    let plan = solve(&squared_deviations(number(3.))).unwrap();
    check(&plan, &rows, &[], &[8., 9.]);
    check(&plan, &[[3.], [3.]], &[], &[2., 6.]); // (3 - 6/3)^2 twice
    let reused = graph(vec![plan], vec![Role(Producer(0, 1)), result(0)]);
    check(&solve(&reused).unwrap(), &rows, &[], &[9., 8.]);
}

#[test]
fn scaled_quadratic_written_without_a_center() {
    // sum(c * (x² - 2*x*S/3 + S²/9)) equals c * (4 + 0 + 4).
    let x = Role(ElemInput(0));
    let cross = div(mul(number(2.), mul(x.clone(), result(0))), number(3.));
    let bias = div(pow(result(0), 2), number(9.));
    let expanded = E::Add(sub(pow(x.clone(), 2), cross).into(), bias.into());
    let source = graph(
        vec![sum(x), sum(mul(Role(Invariant(0)), expanded))],
        vec![result(1)],
    );
    let plan = solve(&source).unwrap();
    for c in [0., -0.5, 1.] {
        check(&plan, &[[1.], [3.], [5.]], &[c], &[8. * c]);
    }
}

#[test]
fn runtime_divisor_changes_the_center_on_the_same_inputs() {
    let mut source = squared_deviations(Role(Invariant(0)));
    source.domains.push((Invariant(0), POSITIVE));
    let plan = solve(&source).unwrap();
    let rows = [[1.], [3.], [5.]];
    check(&plan, &rows, &[3.], &[8., 9.]);
    check(&plan, &rows, &[2.], &[14.75, 9.]); // center 4.5
}

#[test]
fn variance_at_large_offsets_and_on_constant_rows() {
    let mut source = squared_deviations(number(2.));
    source.outputs = vec![div(result(1), number(2.))];
    let plan = solve(&source).unwrap();
    let a = 2f64.powi(45);
    check(&plan, &[[a], [a + 1.]], &[], &[0.25]);
    check(&plan, &[[a], [a]], &[], &[0.]);
}

#[test]
fn softmax_and_attention_share_the_final_maximum_and_denominator() {
    let score = Role(ElemInput(0));
    let value = Role(ElemInput(1));
    let weight = E::Exp(sub(score.clone(), result(0)).into());
    let mut source = graph(
        vec![maximum(score), sum(weight.clone())],
        vec![result(0), result(1)],
    );
    let softmax = solve(&source).unwrap();
    let mut ratio = source.clone();
    ratio.folds.push(sum(mul(weight.clone(), value.clone())));
    ratio.outputs = vec![div(result(2), result(1))];
    let normalize_at_end = solve(&ratio).unwrap();

    let probability = div(weight, result(1));
    source.folds.push(sum(mul(probability, value)));
    source.outputs.push(result(2));
    let attention = solve(&source).unwrap();
    let reused = graph(vec![attention.clone()], vec![Role(Producer(0, 2))]);
    let projected = solve(&reused).unwrap();

    for scores in [[1000., 999., 1001., 999.], [-3., 0., -8., 0.], [0.; 4]] {
        let values = [5., -2., 11., 4.];
        let rows: [_; 4] = std::array::from_fn(|i| [scores[i], values[i]]);
        let max = scores.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let weights = scores.map(|s| (s - max).exp());
        let z = weights.iter().sum::<f64>();
        let y = weights.iter().zip(values).map(|(w, v)| w / z * v).sum();
        check(&softmax, &rows, &[], &[max, z]);
        check(&normalize_at_end, &rows, &[], &[y]);
        check(&attention, &rows, &[], &[max, z, y]);
        check(&projected, &rows, &[], &[y]);
    }
}

#[test]
fn weighted_centering_and_covariance() {
    let x = Role(ElemInput(0));
    let y = Role(ElemInput(1));
    let dx = sub(x.clone(), div(result(0), number(3.)));
    let dy = sub(y.clone(), div(result(1), number(3.)));
    let source = graph(
        vec![
            sum(x),
            sum(y.clone()),
            sum(mul(y, dx.clone())),
            sum(mul(dx, dy)),
        ],
        vec![result(2), div(result(3), number(3.))],
    );
    // x - mean(x) = [-2, 0, 2]. The weighted sum is 10 and covariance is 10/3.
    check(
        &solve(&source).unwrap(),
        &[[1., -2.], [3., 0.5], [5., 3.]],
        &[],
        &[10., 10. / 3.],
    );
}

#[test]
fn third_and_fourth_central_moments() {
    let x = Role(ElemInput(0));
    let dx = sub(x.clone(), div(result(0), number(4.)));
    let source = graph(
        vec![sum(x), sum(pow(dx.clone(), 3)), sum(pow(dx, 4))],
        vec![div(result(1), number(4.)), div(result(2), number(4.))],
    );
    // The centered values are [-3, -2, -1, 6].
    check(
        &solve(&source).unwrap(),
        &[[1.], [2.], [3.], [10.]],
        &[],
        &[45., 348.5],
    );
}

#[test]
fn weighted_covariance_uses_the_sum_of_weights_for_both_centers() {
    let x = Role(ElemInput(0));
    let y = Role(ElemInput(1));
    let w = Role(ElemInput(2));
    let dx = sub(x.clone(), div(result(1), result(0)));
    let dy = sub(y.clone(), div(result(2), result(0)));
    let mut source = graph(
        vec![
            sum(w.clone()),
            sum(mul(w.clone(), x)),
            sum(mul(w.clone(), y)),
            sum(mul(w, mul(dx, dy))),
        ],
        vec![div(result(3), result(0))],
    );
    source.domains.push((ElemInput(2), POSITIVE));
    // The weights sum to 4. With centers (3, 1) the three contributions are -2, 0 and 6.
    check(
        &solve(&source).unwrap(),
        &[[1., 2., 1.], [3., -1., 2.], [5., 4., 1.]],
        &[],
        &[1.],
    );
}

#[test]
fn adding_the_maximum_shifts_every_sample() {
    let x = Role(ElemInput(0));
    let shifted = E::Add(x.clone().into(), result(0).into());
    let source = graph(vec![maximum(x), sum(shifted)], vec![result(1)]);
    check(
        &solve(&source).unwrap(),
        &[[1.], [3.], [5.]],
        &[],
        &[6. + 8. + 10.],
    );
}

#[test]
fn exponential_sum_uses_the_other_columns_maximum() {
    let x = Role(ElemInput(0));
    let y = Role(ElemInput(1));
    let term = E::Exp(sub(y, result(0)).into());
    let source = graph(vec![maximum(x), sum(term)], vec![result(1)]);
    // max(x) is 2, so the exponents are 0, 1 and -1.
    check(
        &solve(&source).unwrap(),
        &[[0., 2.], [1., 3.], [2., 1.]],
        &[],
        &[1. + 1f64.exp() + (-1f64).exp()],
    );
}
