use super::*;
use MonoidKind::{Max, Mean, Sum};
use VerifiedRepairKind::{AuxiliaryBasis, MultiplicativeAccumulator};

fn elem(i: u16) -> CoreExpr {
    CoreExpr::Role(VarRole::ElemInput(i))
}

fn old(i: u16) -> CoreExpr {
    CoreExpr::Role(VarRole::StateOld(i))
}

fn invariant(i: u16) -> CoreExpr {
    CoreExpr::Role(VarRole::Invariant(i))
}

fn sub(lhs: CoreExpr, rhs: CoreExpr) -> CoreExpr {
    CoreExpr::Sub(lhs.into(), rhs.into())
}

fn add(lhs: CoreExpr, rhs: CoreExpr) -> CoreExpr {
    CoreExpr::Add(lhs.into(), rhs.into())
}

fn mul(lhs: CoreExpr, rhs: CoreExpr) -> CoreExpr {
    CoreExpr::Mul(lhs.into(), rhs.into())
}

fn div(lhs: CoreExpr, rhs: CoreExpr) -> CoreExpr {
    CoreExpr::Div(lhs.into(), rhs.into())
}

fn powi(base: CoreExpr, power: i32) -> CoreExpr {
    CoreExpr::Powi(base.into(), power)
}

fn exp(arg: CoreExpr) -> CoreExpr {
    CoreExpr::Exp(arg.into())
}

fn declare_inputs(problem: &mut RepairProblem, ids: &[u16]) {
    for &id in ids {
        problem.declare_role(VarRole::ElemInput(id), ValueDomain::default());
    }
}

const POSITIVE: ValueDomain = ValueDomain {
    non_negative: true,
    strictly_positive: true,
    fp_provably_nonzero: true,
    monotonic_non_decreasing: false,
};

const NONNEGATIVE_INCREASING: ValueDomain = ValueDomain {
    non_negative: true,
    strictly_positive: false,
    fp_provably_nonzero: false,
    monotonic_non_decreasing: true,
};

const POSITIVE_INCREASING: ValueDomain = ValueDomain {
    monotonic_non_decreasing: true,
    ..POSITIVE
};

fn eval_tree_f64(tree: &CoreExpr, env: &impl Fn(VarRole) -> f64) -> f64 {
    use CoreExpr::*;
    let eval = |x: &CoreExpr| eval_tree_f64(x, env);
    match tree {
        Role(r) => env(*r),
        Lit(..) => tree.literal_f64().expect("exact machine literal"),
        Neg(a) => -eval(a),
        Recip(a) => eval(a).recip(),
        Exp(a) => eval(a).exp(),
        Ln(a) => eval(a).ln(),
        Sqrt(a) => eval(a).sqrt(),
        Rsqrt(a) => eval(a).sqrt().recip(),
        Abs(a) => eval(a).abs(),
        Add(a, b) => eval(a) + eval(b),
        Sub(a, b) => eval(a) - eval(b),
        Mul(a, b) => eval(a) * eval(b),
        Div(a, b) => eval(a) / eval(b),
        Max(a, b) => eval(a).max(eval(b)),
        Min(a, b) => eval(a).min(eval(b)),
        Lt(a, b) => f64::from(eval(a) < eval(b)),
        Le(a, b) => f64::from(eval(a) <= eval(b)),
        Powi(a, n) => eval(a).powi(*n),
        Select(p, t, f) => {
            if eval(p) != 0.0 {
                eval(t)
            } else {
                eval(f)
            }
        }
        Opaque(tag, args) => {
            let s: f64 = args
                .iter()
                .enumerate()
                .map(|(i, a)| (i + 1) as f64 * eval(a))
                .sum();
            if *tag == 1 { s.max(0.0) } else { s.tanh() }
        }
    }
}

/// Independent numerical cross-check, never an admission or proof procedure.
fn assert_8_trial_homomorphism_oracle(prob: &RepairProblem, repair: &CoreExpr) {
    let sample = |seed: usize, idx: u16, dom: ValueDomain| -> f64 {
        const BASES: [f64; 8] = [-1.7, 0.35, 1.25, -0.6, 2.1, -2.4, 0.85, 1.65];
        let raw = BASES[(seed + (idx as usize) * 3) % BASES.len()] + 0.11 * (idx as f64);
        if dom.strictly_positive {
            raw.abs() + 0.25
        } else if dom.non_negative {
            raw.abs() + 0.15
        } else {
            raw
        }
    };
    let dom_of = |role: VarRole| -> ValueDomain {
        prob.domains
            .iter()
            .find(|(r, _)| *r == role)
            .map(|(_, d)| *d)
            .unwrap_or_default()
    };
    let combine = |m: MonoidKind, a: f64, b: f64| match m {
        MonoidKind::Sum => a + b,
        MonoidKind::Max => a.max(b),
        MonoidKind::Min => a.min(b),
        MonoidKind::Prod => a * b,
        MonoidKind::Mean => unreachable!(),
    };

    for trial in 0..8usize {
        let state_old = |p: u16| sample(trial, p, dom_of(VarRole::StateOld(p)));
        let state_new = |p: u16| {
            let ro = state_old(p);
            let cand = sample(trial + 3, p + 5, dom_of(VarRole::StateOld(p)));
            if prob.producer_monoids.get(p as usize) == Some(&MonoidKind::Max) {
                ro + cand.abs() + 0.1
            } else {
                cand
            }
        };
        let g_old = eval_tree_f64(&prob.elem_expr, &|role| match role {
            VarRole::StateOld(p) => state_old(p),
            VarRole::ElemInput(q) => sample(trial + 1, q + 10, dom_of(role)),
            VarRole::Invariant(k) => sample(2, k + 20, dom_of(role)),
            _ => 1.0,
        });
        let g_new = eval_tree_f64(&prob.elem_expr, &|role| match role {
            VarRole::StateOld(p) => state_new(p),
            VarRole::ElemInput(q) => sample(trial + 1, q + 10, dom_of(role)),
            VarRole::Invariant(k) => sample(2, k + 20, dom_of(role)),
            _ => 1.0,
        });
        let h_on_g = eval_tree_f64(repair, &|role| match role {
            VarRole::Accumulator => g_old,
            VarRole::StateOld(p) => state_old(p),
            VarRole::StateNew(p) => state_new(p),
            VarRole::Invariant(k) => sample(2, k + 20, dom_of(role)),
            _ => 1.0,
        });
        let tol = 1e-8 * 1.0f64.max(g_new.abs());
        assert!(
            (h_on_g - g_new).abs() <= tol,
            "trial {trial}: h(g(r, c))={h_on_g} != g(r', c)={g_new}"
        );

        let x = sample(trial + 2, 31, ValueDomain::default());
        let y = sample(trial + 5, 37, ValueDomain::default());
        let eval_h = |acc: f64| {
            eval_tree_f64(repair, &|role| match role {
                VarRole::Accumulator => acc,
                VarRole::StateOld(p) => state_old(p),
                VarRole::StateNew(p) => state_new(p),
                VarRole::Invariant(k) => sample(2, k + 20, dom_of(role)),
                _ => 1.0,
            })
        };
        let lhs = eval_h(combine(prob.consumer_monoid, x, y));
        let rhs = combine(prob.consumer_monoid, eval_h(x), eval_h(y));
        let htol = 1e-8 * 1.0f64.max(rhs.abs());
        assert!(
            (lhs - rhs).abs() <= htol,
            "trial {trial}: homomorphism {lhs} != {rhs}"
        );
    }
}

#[track_caller]
fn expect_solved(problem: &RepairProblem) -> (CoreExpr, VerifiedRepairKind, Vec<SafeGuardKind>) {
    match solve_or_plan_repair(problem) {
        Ok(RepairPlan::Solved {
            repair,
            kind,
            safeguards,
        }) => (repair, kind, safeguards),
        other => panic!("expected a solved repair, got {other:?}"),
    }
}

#[test]
fn derives_online_softmax_and_safeguards() {
    let mut p = RepairProblem::new(Sum, vec![Max], exp(sub(elem(0), old(0))));
    declare_inputs(&mut p, &[0]);
    p.declare_role(
        VarRole::StateOld(0),
        ValueDomain {
            monotonic_non_decreasing: true,
            ..Default::default()
        },
    );
    let (repair, kind, guards) = expect_solved(&p);
    assert_eq!(kind, MultiplicativeAccumulator);
    assert!(guards.contains(&SafeGuardKind::ZeroDiffWhenEqual { state_idx: 0 }));
    assert!(guards.contains(&SafeGuardKind::ZeroElemAtAbsorbingIdentity { state_idx: 0 }));
    assert_8_trial_homomorphism_oracle(&p, &repair);
    let val = eval_tree_f64(&repair, &|role| match role {
        VarRole::Accumulator => 3.5,
        VarRole::StateOld(0) => 2.0,
        VarRole::StateNew(0) => 4.0,
        _ => unreachable!(),
    });
    assert!((val - 3.5 * (-2.0f64).exp()).abs() < 1e-12);
}

#[test]
fn derives_softcap_tanh_attention_via_subgraph_compression() {
    let tau = invariant(0);
    let tanh = CoreExpr::Opaque(0, vec![div(elem(0), tau.clone())]);
    let score = add(mul(tau, tanh), elem(1));
    let source = mul(exp(sub(score, old(0))), elem(2));
    let mut p = RepairProblem::new(Sum, vec![Max], source);
    declare_inputs(&mut p, &[0, 1, 2]);
    p.declare_role(VarRole::Invariant(0), POSITIVE);

    let (repair, kind, _) = expect_solved(&p);
    assert_eq!(kind, MultiplicativeAccumulator);
    assert_8_trial_homomorphism_oracle(&p, &repair);
}

#[test]
fn stable_l2_norm_requires_proven_positive_scale_without_zero_guard() {
    let mut p = RepairProblem::new(Sum, vec![Max], powi(div(elem(0), old(0)), 2));
    declare_inputs(&mut p, &[0]);
    p.declare_role(VarRole::StateOld(0), POSITIVE_INCREASING);
    let (repair, _, guards) = expect_solved(&p);
    assert!(guards.is_empty());
    assert_8_trial_homomorphism_oracle(&p, &repair);

    let val = eval_tree_f64(&repair, &|role| match role {
        VarRole::Accumulator => 8.0,
        VarRole::StateOld(0) => 2.0,
        VarRole::StateNew(0) => 4.0,
        _ => 1.0,
    });
    assert!((val - 2.0).abs() < 1e-12);

    p.declare_role(VarRole::StateOld(0), NONNEGATIVE_INCREASING);
    assert_eq!(solve_or_plan_repair(&p), Err(RejectReason::DomainViolation));
}

#[test]
fn regression_rejects_zero_factor_product_r_times_c() {
    let mut p = RepairProblem::new(Sum, vec![Max], mul(old(0), elem(0)));
    declare_inputs(&mut p, &[0]);
    p.declare_role(VarRole::StateOld(0), NONNEGATIVE_INCREASING);
    assert_eq!(
        solve_or_plan_repair(&p),
        Err(RejectReason::DomainViolation),
        "r * c must be rejected when old factor r is not proven nonzero"
    );
}

#[test]
fn regression_accepts_strictly_positive_denominator_one_plus_r_sq_without_zero_guard() {
    let one_plus_r_sq = add(CoreExpr::Lit(1, 0), powi(old(0), 2));
    let mut p = RepairProblem::new(Sum, vec![Max], mul(one_plus_r_sq, elem(0)));
    declare_inputs(&mut p, &[0]);
    let (repair, _, guards) = expect_solved(&p);
    assert!(guards.is_empty(), "unexpected safeguards {guards:?}");
    assert_8_trial_homomorphism_oracle(&p, &repair);

    // At `r_old = 0, r_new = 0`, `h(t, 0, 0) == t` (contribution preserved at r = 0!).
    let at_zero = eval_tree_f64(&repair, &|role| match role {
        VarRole::Accumulator => 7.5,
        VarRole::StateOld(0) => 0.0,
        VarRole::StateNew(0) => 0.0,
        _ => unreachable!(),
    });
    assert!((at_zero - 7.5).abs() < 1e-12);

    // Transition from `r_old = 0` (`t = 7.5`) to `r_new = 2` -> `7.5 * (1 + 4) / (1 + 0) = 37.5`!
    let to_two = eval_tree_f64(&repair, &|role| match role {
        VarRole::Accumulator => 7.5,
        VarRole::StateOld(0) => 0.0,
        VarRole::StateNew(0) => 2.0,
        _ => unreachable!(),
    });
    assert!((to_two - 37.5).abs() < 1e-12);
}

#[test]
fn derives_performer_two_producer_repair() {
    let weight = exp(sub(elem(0), old(0)));
    let source = div(mul(weight.clone(), elem(1)), old(1));
    let mut p = RepairProblem::new(Sum, vec![Max, Sum], source);
    declare_inputs(&mut p, &[0, 1]);
    p.declare_role(VarRole::StateOld(1), POSITIVE_INCREASING);
    let (repair, _, _) = expect_solved(&p);
    assert_8_trial_homomorphism_oracle(&p, &repair);
    let val = eval_tree_f64(&repair, &|role| match role {
        VarRole::Accumulator => 10.0,
        VarRole::StateOld(0) => 1.0,
        VarRole::StateNew(0) => 3.0,
        VarRole::StateOld(1) => 4.0,
        VarRole::StateNew(1) => 8.0,
        _ => 1.0,
    });
    let expected = 10.0 * (4.0 / 8.0) * (-2.0f64).exp();
    assert!((val - expected).abs() < 1e-12);

    // The positive real sum of a nonempty set of exponentials can underflow in f32.
    p.declare_role(
        VarRole::StateOld(1),
        ValueDomain {
            fp_provably_nonzero: false,
            ..POSITIVE_INCREASING
        },
    );
    assert_eq!(solve_or_plan_repair(&p), Err(RejectReason::DomainViolation));

    // With all scores masked, even real positivity is unavailable.
    p.elem_expr = mul(div(weight, old(1)), elem(1));
    p.declare_role(VarRole::StateOld(1), NONNEGATIVE_INCREASING);
    assert_eq!(solve_or_plan_repair(&p), Err(RejectReason::DomainViolation));
}

#[test]
fn auxiliary_covariance_requires_a_nonzero_denominator() {
    let cov = mul(sub(elem(0), old(0)), sub(elem(1), old(1)));
    let source = div(cov.clone(), old(2));
    let mut p = RepairProblem::new(Sum, vec![Mean, Mean, Sum], source);
    declare_inputs(&mut p, &[0, 1]);
    p.mark_verified_mean_sample(0, 0);
    p.mark_verified_mean_sample(1, 1);
    p.record_count_bounds(0, 16, 1);
    p.declare_role(VarRole::StateOld(2), NONNEGATIVE_INCREASING);
    assert_eq!(solve_or_plan_repair(&p), Err(RejectReason::DomainViolation));

    p.declare_role(VarRole::StateOld(2), ValueDomain::default());
    p.elem_expr = div(cov, add(CoreExpr::Lit(1, 0), powi(old(2), 2)));
    let (_, kind, _) = expect_solved(&p);
    assert_eq!(kind, AuxiliaryBasis);
}

#[test]
fn regression_chan_welford_accepts_same_source_and_rejects_heterogeneous_source() {
    let square = powi(sub(elem(0), old(0)), 2);
    let mut p = RepairProblem::new(Sum, vec![Mean], mul(invariant(0), square.clone()));
    declare_inputs(&mut p, &[0]);
    p.declare_role(VarRole::Invariant(0), ValueDomain::default());
    p.record_count_bounds(0, 16, 1);
    p.mark_verified_mean_sample(0, 0);
    let (repair, kind, _) = expect_solved(&p);
    assert_eq!(kind, AuxiliaryBasis);
    let val = eval_tree_f64(&repair, &|role| match role {
        VarRole::Accumulator => 1.5,
        VarRole::StateCountOld(0) => 16.0,
        VarRole::StateOld(0) => 2.0,
        VarRole::StateNew(0) => 2.5,
        VarRole::Invariant(0) => 0.0625,
        _ => 1.0,
    });
    assert!((val - 1.75).abs() < 1e-12);

    // x² − 2xμ + μ² uses the same sample and count evidence.
    let two_x_mu = mul(CoreExpr::Lit(1, 1), mul(elem(0), old(0)));
    p.elem_expr = add(sub(powi(elem(0), 2), two_x_mu), powi(old(0), 2));
    let (_, kind, _) = expect_solved(&p);
    assert_eq!(kind, AuxiliaryBasis);

    p.elem_expr = div(square.clone(), invariant(0));
    assert_eq!(solve_or_plan_repair(&p), Err(RejectReason::DomainViolation));
    p.elem_expr = square;
    p.verified_mean_samples.clear();
    assert!(
        solve_or_plan_repair(&p).is_err(),
        "sum((y - mean(x))^2) without same-sample evidence must be rejected"
    );
}

#[test]
fn derives_max_consumer_shift_and_rmsnorm_scale_but_rejects_sign_flip() {
    let mut shift = RepairProblem::new(Max, vec![Max], sub(elem(0), old(0)));
    declare_inputs(&mut shift, &[0]);
    let (repair, _, _) = expect_solved(&shift);
    assert_8_trial_homomorphism_oracle(&shift, &repair);

    let eps = CoreExpr::from_f64(f64::from(1e-5f32)).unwrap();
    let denom = CoreExpr::Sqrt(add(old(0), eps).into());
    let mut rms = RepairProblem::new(Max, vec![Mean], div(elem(0), denom));
    declare_inputs(&mut rms, &[0]);
    rms.declare_role(
        VarRole::StateOld(0),
        ValueDomain {
            non_negative: true,
            ..Default::default()
        },
    );
    let (repair, _, _) = expect_solved(&rms);
    assert_8_trial_homomorphism_oracle(&rms, &repair);

    shift.elem_expr = mul(old(0), elem(0));
    assert_eq!(
        solve_or_plan_repair(&shift),
        Err(RejectReason::DomainViolation)
    );
}

#[test]
fn scalar_solver_solves_repeated_compressed_variable_and_checks_multiroot_and_domain() {
    let relu = CoreExpr::Opaque(1, vec![elem(0)]);
    let one = CoreExpr::Lit(1, 0);
    let source = add(
        div(relu.clone(), old(0)),
        div(relu, add(old(0), one.clone())),
    );
    let mut repeated = RepairProblem::new(Sum, vec![Sum], source);
    declare_inputs(&mut repeated, &[0]);
    repeated.declare_role(VarRole::StateOld(0), POSITIVE_INCREASING);
    let (repair, kind, _) = expect_solved(&repeated);
    assert_eq!(kind, MultiplicativeAccumulator);
    assert_8_trial_homomorphism_oracle(&repeated, &repair);

    let diff = sub(elem(0), old(0));
    let mut p = RepairProblem::new(Sum, vec![Max], mul(invariant(0), exp(diff.clone())));
    declare_inputs(&mut p, &[0]);
    p.declare_role(VarRole::Invariant(0), ValueDomain::default());
    let (repair, kind, _) = expect_solved(&p);
    assert_eq!(kind, MultiplicativeAccumulator);
    assert_8_trial_homomorphism_oracle(&p, &repair);

    p.elem_expr = powi(diff.clone(), 2);
    assert_eq!(solve_or_plan_repair(&p), Err(RejectReason::AmbiguousRoot));

    // Positivity of r leaves r - 1 free to vanish.
    p.elem_expr = div(elem(0), sub(old(0), one.clone()));
    p.declare_role(VarRole::StateOld(0), POSITIVE_INCREASING);
    assert_eq!(solve_or_plan_repair(&p), Err(RejectReason::DomainViolation));

    p.elem_expr = CoreExpr::Ln(add(one, exp(diff)).into());
    p.declare_role(VarRole::StateOld(0), ValueDomain::default());
    assert!(matches!(
        solve_or_plan_repair(&p),
        Err(RejectReason::DomainViolation
            | RejectReason::ImpureRepairCandidate
            | RejectReason::HomomorphismCheckFailed)
    ));
}

#[test]
fn exact_dyadic_float_preserves_tiny_fp32_constant() {
    let tiny = 2.0f64.powi(-41);
    let ex = CoreExpr::from_f64(tiny).expect("finite dyadic float");
    assert_eq!(ex, CoreExpr::Lit(1, -41));
    let value = ex.literal_f64().unwrap();
    assert!(value > 0.0);
    assert_ne!(value, 0.0);
    assert_eq!(value, tiny);
}

#[test]
fn dyadics_round_trip_at_machine_boundaries() {
    for x in [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(3),
        f64::MIN_POSITIVE,
        f64::MAX,
        -f64::MAX,
        f64::from(1e-5_f32),
    ] {
        assert_eq!(CoreExpr::from_f64(x).unwrap().literal_f64(), Some(x));
    }
    assert_eq!(CoreExpr::from_f64(-0.0), Some(CoreExpr::Lit(0, 0)));
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(CoreExpr::from_f64(x).is_none());
    }
    for bad in [
        CoreExpr::Lit(0, 1),
        CoreExpr::Lit(2, -1),
        CoreExpr::Lit(1, -1075),
        CoreExpr::Lit(3, 1023),
    ] {
        assert!(bad.literal_f64().is_none());
    }
}

#[test]
fn count_evidence_is_separate_from_same_sample_evidence() {
    let mut p = RepairProblem::new(Sum, vec![Mean], powi(sub(elem(0), old(0)), 2));
    declare_inputs(&mut p, &[0]);
    p.mark_verified_mean_sample(0, 0);
    assert!(!p.count_exact_bound_ok);
    assert!(
        solve_or_plan_repair(&p).is_err(),
        "a checked count repair needs a bound independently of its sample identity"
    );
    let limit = 1 << 24;
    assert!(define::exact_count_range(7, 7 + 2 * limit, 2));
    assert!(!define::exact_count_range(7, 8 + 2 * limit, 2));
    assert!(!define::exact_count_range(9, 8, 1));
    assert!(!define::exact_count_range(0, 10, 0));
}

#[test]
fn raw_source_preserves_division_obligations_and_select_arms() {
    let quot = div(old(0), old(0));
    let selected = CoreExpr::Select(
        invariant(0).into(),
        CoreExpr::Lit(0, 0).into(),
        quot.clone().into(),
    );
    let mut p = RepairProblem::new(Sum, vec![Max], selected);
    p.declare_role(VarRole::Invariant(0), ValueDomain::default());
    assert_eq!(
        p.elem_expr,
        CoreExpr::Select(
            invariant(0).into(),
            CoreExpr::Lit(0, 0).into(),
            CoreExpr::Div(old(0).into(), old(0).into()).into(),
        )
    );
    assert_eq!(
        eval_tree_f64(&p.elem_expr, &|r| if matches!(r, VarRole::Invariant(0)) {
            1.0
        } else {
            0.0
        }),
        0.0
    );
    assert!(eval_tree_f64(&p.elem_expr, &|_| 0.0).is_nan());
    p.elem_expr = mul(elem(0), quot);
    declare_inputs(&mut p, &[0]);
    assert_eq!(solve_or_plan_repair(&p), Err(RejectReason::DomainViolation));
}

#[test]
fn weighted_centering_requests_weight_sum_and_repairs_each_block() {
    let source = mul(elem(1), sub(elem(0), old(0)));
    let problem = |producers| {
        let mut p = RepairProblem::new(Sum, producers, source.clone());
        declare_inputs(&mut p, &[0, 1]);
        p.record_count_bounds(0, 16, 1);
        p.mark_verified_mean_sample(0, 0);
        p
    };
    let missing = problem(vec![Mean]);
    let RepairPlan::NeedsAuxiliary(terms) = solve_or_plan_repair(&missing).unwrap() else {
        panic!("weighted centering requires the weight sum");
    };
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].tree, elem(1));
    assert_eq!((terms[0].centered_degree, terms[0].total_degree), (0, 1));

    let mut p = problem(vec![Mean, Sum]);
    p.mark_verified_sum_term(1, elem(1));
    let (repair, kind, _) = expect_solved(&p);
    assert_eq!(kind, AuxiliaryBasis);

    let xs = [10001.25_f64, 9998.5, 10000.75, 9999.0, 10002.5];
    let qs = [0.7_f64, -1.3, 2.1, -0.4, 1.1];
    let split = 2;
    let mu_a = xs[..split].iter().sum::<f64>() / split as f64;
    let q_a: f64 = qs[..split].iter().sum();
    let u_a: f64 = xs[..split]
        .iter()
        .zip(&qs[..split])
        .map(|(xi, qi)| qi * (xi - mu_a))
        .sum();
    let mu_b = xs[split..].iter().sum::<f64>() / (xs.len() - split) as f64;
    let q_b: f64 = qs[split..].iter().sum();
    let u_b: f64 = xs[split..]
        .iter()
        .zip(&qs[split..])
        .map(|(xi, qi)| qi * (xi - mu_b))
        .sum();
    let mu_ab = xs.iter().sum::<f64>() / xs.len() as f64;
    let u_a_rep = eval_tree_f64(&repair, &|r| match r {
        VarRole::Accumulator => u_a,
        VarRole::StateOld(0) => mu_a,
        VarRole::StateNew(0) => mu_ab,
        VarRole::StateOld(1) => q_a,
        VarRole::StateNew(1) => q_a + q_b,
        VarRole::StateCountOld(0) => split as f64,
        other => panic!("unexpected role {other:?}"),
    });
    let u_b_rep = eval_tree_f64(&repair, &|r| match r {
        VarRole::Accumulator => u_b,
        VarRole::StateOld(0) => mu_b,
        VarRole::StateNew(0) => mu_ab,
        VarRole::StateOld(1) => q_b,
        VarRole::StateNew(1) => q_a + q_b,
        VarRole::StateCountOld(0) => (xs.len() - split) as f64,
        other => panic!("unexpected role {other:?}"),
    });
    let u_exact: f64 = xs.iter().zip(&qs).map(|(xi, qi)| qi * (xi - mu_ab)).sum();
    assert!(((u_a_rep + u_b_rep) - u_exact).abs() < 1e-11);
}

#[test]
fn unweighted_and_weighted_covariance_repair_with_existing_statistics() {
    let source = mul(sub(elem(0), old(0)), sub(elem(1), old(1)));
    let mut p = RepairProblem::new(Sum, vec![Mean, Mean], source);
    declare_inputs(&mut p, &[0, 1]);
    p.record_count_bounds(0, 16, 1);
    p.mark_verified_mean_sample(0, 0);
    p.mark_verified_mean_sample(1, 1);
    let (_, kind, _) = expect_solved(&p);
    assert_eq!(kind, AuxiliaryBasis);

    let w = elem(0);
    let x = elem(1);
    let y = elem(2);
    let dx = sub(x.clone(), div(old(1), old(0)));
    let dy = sub(y.clone(), div(old(2), old(0)));
    let mut weighted = RepairProblem::new(Sum, vec![Sum, Sum, Sum], mul(w.clone(), mul(dx, dy)));
    weighted.declare_role(VarRole::ElemInput(0), POSITIVE);
    declare_inputs(&mut weighted, &[1, 2]);
    weighted.declare_role(VarRole::StateOld(0), POSITIVE_INCREASING);
    weighted.mark_verified_sum_term(0, w.clone());
    weighted.mark_verified_sum_term(1, mul(w.clone(), x));
    weighted.mark_verified_sum_term(2, mul(w, y));
    let (_, kind, guards) = expect_solved(&weighted);
    assert_eq!(kind, AuxiliaryBasis);
    assert!(guards.is_empty());
}

#[test]
fn central_moments_require_lower_degree_sums() {
    let moment = |degree| powi(sub(elem(0), old(0)), degree);
    let problem = |producers, degree| {
        let mut p = RepairProblem::new(Sum, producers, moment(degree));
        declare_inputs(&mut p, &[0]);
        p.record_count_bounds(0, 16, 1);
        p.mark_verified_mean_sample(0, 0);
        p
    };
    let missing = problem(vec![Mean], 3);
    let RepairPlan::NeedsAuxiliary(terms) = solve_or_plan_repair(&missing).unwrap() else {
        panic!("standalone M3 must request M2");
    };
    assert_eq!(terms.len(), 1);
    assert_eq!(terms[0].centered_degree, 2);

    let mut m3 = problem(vec![Mean, Sum], 3);
    m3.mark_verified_sum_term(1, moment(2));
    let (_, kind, _) = expect_solved(&m3);
    assert_eq!(kind, AuxiliaryBasis);

    let mut m4 = problem(vec![Mean, Sum, Sum], 4);
    m4.mark_verified_sum_term(1, moment(2));
    m4.mark_verified_sum_term(2, moment(3));
    let (_, kind, _) = expect_solved(&m4);
    assert_eq!(kind, AuxiliaryBasis);
}

#[test]
fn centered_softmax_entropy_emits_exponential_safeguards() {
    let centered = sub(elem(0), old(0));
    let weight = exp(centered.clone());
    let mut p = RepairProblem::new(Sum, vec![Max, Sum], mul(weight.clone(), centered));
    declare_inputs(&mut p, &[0]);
    p.declare_role(
        VarRole::StateOld(0),
        ValueDomain {
            monotonic_non_decreasing: true,
            ..Default::default()
        },
    );
    p.mark_verified_max_sample(0, 0);
    p.mark_verified_sum_term(1, weight);
    let (_, kind, guards) = expect_solved(&p);
    assert_eq!(kind, AuxiliaryBasis);
    assert!(guards.contains(&SafeGuardKind::ZeroExpProducts));
    assert!(guards.contains(&SafeGuardKind::ZeroDiffWhenEqual { state_idx: 0 }));
}

#[test]
fn layernorm_linear_requests_scale_and_bias_weight_sums() {
    let centered = sub(elem(0), old(0));
    let var = add(div(old(1), invariant(0)), invariant(1));
    let normalized = mul(centered.clone(), CoreExpr::Rsqrt(var.into()));
    let source = mul(add(mul(elem(1), normalized), elem(2)), elem(3));
    let problem = |producers| {
        let mut p = RepairProblem::new(Sum, producers, source.clone());
        declare_inputs(&mut p, &[0, 1, 2, 3]);
        p.declare_role(VarRole::Invariant(0), POSITIVE);
        p.declare_role(VarRole::Invariant(1), POSITIVE);
        p.declare_role(VarRole::StateOld(1), NONNEGATIVE_INCREASING);
        p.record_count_bounds(0, 16, 1);
        p.mark_verified_mean_sample(0, 0);
        p.mark_verified_sum_term(1, powi(centered.clone(), 2));
        p
    };
    let missing = problem(vec![Mean, Sum]);
    let RepairPlan::NeedsAuxiliary(terms) = solve_or_plan_repair(&missing).unwrap() else {
        panic!("LN->Linear without V, B must request two auxiliary sums");
    };
    assert_eq!(terms.len(), 2, "must request V = gamma*w and B = beta*w");
    assert!(terms.iter().all(|term| term.centered_degree == 0));

    let mut p = problem(vec![Mean, Sum, Sum, Sum]);
    p.mark_verified_sum_term(2, mul(elem(1), elem(3)));
    p.mark_verified_sum_term(3, mul(elem(2), elem(3)));
    let (_, kind, _) = expect_solved(&p);
    assert_eq!(kind, AuxiliaryBasis);
}

mod wire {
    use crate::*;
    use CoreExpr as E;
    use VarRole as R;

    fn problem() -> RepairProblem {
        let src = super::exp(super::sub(super::elem(42), super::old(0)));
        let mut p = RepairProblem::new(MonoidKind::Sum, vec![MonoidKind::Max], src);
        p.declare_role(R::ElemInput(42), ValueDomain::default());
        p
    }

    #[test]
    fn exact_request_fixture() {
        let mut p = problem();
        let f = ValueDomain {
            non_negative: true,
            strictly_positive: true,
            monotonic_non_decreasing: true,
            ..Default::default()
        };
        p.domains = vec![
            (R::StateOld(0), f),
            (R::StateNew(0), f),
            (
                R::ElemInput(42),
                ValueDomain {
                    fp_provably_nonzero: true,
                    ..Default::default()
                },
            ),
            (
                R::Invariant(4660),
                ValueDomain {
                    strictly_positive: true,
                    ..Default::default()
                },
            ),
        ];
        let row = E::Role(R::ElemInput(42));
        p.elem_expr = E::Select(
            E::Role(R::Invariant(4660)).into(),
            E::Opaque(0x89abcdef, vec![row.clone(), E::Lit(-3, -1074)]).into(),
            E::Sub(row.into(), E::Role(R::StateOld(0)).into()).into(),
        );
        p.verified_max_samples = vec![(0, 42)];
        // Independently decoded in lean/Tests/Wire.lean.
        assert_eq!(
            encode(&p).unwrap(),
            [
                78, 81, 1, 0, 0, 1, 0, 2, 0, 4, 0, 0, 0, 0, 11, 1, 0, 0, 11, 3, 42, 0, 4, 4, 52,
                18, 2, 16, 0, 4, 52, 18, 17, 2, 239, 205, 171, 137, 0, 3, 42, 0, 1, 253, 255, 255,
                255, 255, 255, 255, 255, 206, 251, 255, 255, 10, 0, 3, 42, 0, 0, 0, 0, 0, 0, 0, 1,
                0, 0, 0, 42, 0, 0, 0
            ]
        );
    }

    #[test]
    fn ordered_comparisons_preserve_operands_and_remain_source_only() {
        let lhs = E::Role(R::StateOld(0));
        let rhs = E::Role(R::ElemInput(42));
        for (tag, expr) in [
            (18, E::Lt(lhs.clone().into(), rhs.clone().into())),
            (19, E::Le(lhs.into(), rhs.into())),
        ] {
            let mut p = problem();
            p.elem_expr = expr.clone();
            assert!(encode(&p).is_ok());
            let bytes = [tag, 0, 0, 0, 0, 0, 3, 42, 0];
            let mut w = Writer {
                bytes: vec![],
                fuel: NODES,
            };
            w.expr(&expr, DEPTH, &|_| true).unwrap();
            assert_eq!(w.bytes, bytes);
            let mut r = Reader {
                rest: &bytes,
                fuel: NODES,
            };
            assert_eq!(r.expr(DEPTH).unwrap(), expr);
            assert!(r.rest.is_empty());
            assert_eq!(
                expr.roles(),
                BTreeSet::from([R::ElemInput(42), R::StateOld(0)])
            );
            assert!(!expr.is_lowerable());
        }
    }

    #[test]
    fn rejects_ambiguous_evidence_and_bad_role_scopes() {
        let mut p = problem();
        p.producer_monoids.push(MonoidKind::Sum);
        for edit in [
            |p: &mut RepairProblem| p.domains.push(p.domains[0]),
            |p: &mut RepairProblem| p.domains[0].1.strictly_positive = true,
            |p: &mut RepairProblem| {
                p.domains
                    .push((R::StateCountOld(1), ValueDomain::default()))
            },
            |p: &mut RepairProblem| p.domains.push((R::StateNew(2), ValueDomain::default())),
            |p: &mut RepairProblem| p.count_exact_bound_ok = true,
            |p: &mut RepairProblem| p.verified_max_samples = vec![(0, 42), (0, 42)],
            |p: &mut RepairProblem| {
                p.domains.push((R::ElemInput(8), ValueDomain::default()));
                p.verified_max_samples = vec![(0, 42), (0, 8)];
            },
            |p: &mut RepairProblem| p.verified_mean_samples = vec![(0, 42)],
            |p: &mut RepairProblem| p.verified_max_samples = vec![(0, 8)],
            |p: &mut RepairProblem| p.verified_sum_terms = vec![(2, E::Lit(1, 0))],
            |p: &mut RepairProblem| {
                p.verified_sum_terms = vec![(1, E::Lit(1, 0)), (1, E::Lit(3, 0))]
            },
            |p: &mut RepairProblem| p.verified_sum_terms = vec![(1, E::Role(R::StateOld(1)))],
        ] {
            let mut bad = p.clone();
            edit(&mut bad);
            assert!(encode(&bad).is_err(), "{bad:?}");
        }
        for e in [
            E::Role(R::StateOld(2)),
            E::Role(R::StateNew(0)),
            E::Role(R::ElemInput(0)),
            E::Role(R::Invariant(42)),
            E::Role(R::Accumulator),
            E::Opaque(1, vec![]),
            E::Opaque(1, vec![E::Lit(1, 0); 3]),
            E::Lit(0, 1),
            E::Lit(2, -1),
            E::Lit(1, -1075),
            E::Powi(E::Lit(1, 0).into(), i32::MIN),
        ] {
            p.elem_expr = e;
            assert!(encode(&p).is_err(), "{:?}", p.elem_expr);
        }
    }

    #[test]
    fn bounded_before_recursive_helpers() {
        let mut p = problem();
        p.elem_expr = E::Role(R::StateOld(0));
        for _ in 1..DEPTH {
            p.elem_expr = E::Neg(p.elem_expr.into());
        }
        assert!(encode(&p).is_ok());
        p.elem_expr = E::Neg(p.elem_expr.into());
        assert!(encode(&p).is_err());
        let mut e = E::Role(R::ElemInput(42));
        for _ in 0..7 {
            e = E::Add(e.clone().into(), e.into());
        } // 255 nodes
        p.elem_expr = E::Role(R::StateOld(0));
        p.producer_monoids = vec![MonoidKind::Sum; 33];
        p.verified_sum_terms = (0..32).map(|i| (i, e.clone())).collect();
        assert!(encode(&p).is_ok());
        p.verified_sum_terms.push((32, e.clone()));
        assert!(encode(&p).is_err());
        p.verified_sum_terms.clear();
        p.elem_expr = E::Add(e.clone().into(), e.into());
        assert!(encode(&p).is_err());
    }

    const H: &[u8] = &[11, 0, 5, 4, 10, 0, 0, 0, 0, 0, 1, 0, 0];
    const SOURCE: &[u8] = &[4, 10, 0, 3, 42, 0, 0, 0, 0, 0];
    const GUARDS: &[u8] = &[2, 0, 0, 0, 0, 1, 0, 0];
    fn solved(kind: &[u8], reducers: &[u8], h: &[u8], source: &[u8], guards: &[u8]) -> Vec<u8> {
        [b"NR\x01\x01", kind, reducers, h, source, guards].concat()
    }

    #[test]
    fn checked_reply_framing_kind_roles_and_request_identity() {
        let p = problem();
        let ps = &[0, 1, 0, 2];
        let reply = solved(&[1], ps, H, SOURCE, GUARDS);
        let read = |bs: &[u8]| decode(&p, bs);
        let RepairPlan::Solved {
            repair,
            kind,
            safeguards,
        } = read(&reply).unwrap()
        else {
            panic!("expected a solved reply");
        };
        assert_eq!(kind, VerifiedRepairKind::MultiplicativeAccumulator);
        assert_eq!(
            repair,
            super::mul(
                E::Role(R::Accumulator),
                super::exp(super::sub(super::old(0), E::Role(R::StateNew(0))))
            )
        );
        assert_eq!(
            safeguards,
            [
                SafeGuardKind::ZeroDiffWhenEqual { state_idx: 0 },
                SafeGuardKind::ZeroElemAtAbsorbingIdentity { state_idx: 0 },
            ]
        );
        let mut other_version = reply.clone();
        other_version[2] = 2;
        assert_eq!(read(&other_version), Err(RejectReason::InvalidProblem));
        for n in 0..reply.len() {
            assert!(read(&reply[..n]).is_err());
        }
        assert_eq!(read(b"NR\x01\x00\x07"), Err(RejectReason::DomainViolation));
        for bad in [
            b"NR\x01\x00\x07\x00".to_vec(),
            b"NR\x01\x00\xff".to_vec(),
            b"NR\x01\xff".to_vec(),
            b"NR\x02\x00\x07".to_vec(),
            [reply.as_slice(), &[0]].concat(),
            vec![0; BYTE_LIMIT + 1],
            solved(&[0], ps, H, SOURCE, GUARDS),
            solved(&[3], ps, H, SOURCE, GUARDS),
            solved(&[4], ps, H, SOURCE, GUARDS),
            solved(&[1], &[0, 1, 0, 0], H, SOURCE, GUARDS),
            solved(&[1], ps, H, H, GUARDS),
            solved(&[1], ps, &[0, 4, 9, 0], SOURCE, GUARDS),
            solved(&[1], ps, &[0, 0, 1, 0], SOURCE, GUARDS),
            solved(&[1], ps, &[0, 1, 1, 0], SOURCE, GUARDS),
            solved(&[1], ps, &[0, 3, 42, 0], SOURCE, GUARDS),
            solved(&[1], ps, &[0, 2, 0, 0], SOURCE, GUARDS),
            solved(&[1], ps, &[17, 1, 0, 0, 0, 0, 0, 5], SOURCE, GUARDS),
            solved(&[1], ps, &[0, 6, 0, 0], SOURCE, GUARDS), // retired compressed role
            solved(&[1], ps, &[0, 9], SOURCE, GUARDS),
            solved(&[1], ps, &[18], SOURCE, GUARDS),
            solved(&[1], ps, &[18, 0, 5, 0, 5], SOURCE, GUARDS),
            solved(&[1], ps, &[19, 0, 5, 0, 5], SOURCE, GUARDS),
            solved(&[1], ps, &[20], SOURCE, GUARDS),
            solved(
                &[1],
                ps,
                &[17, 3, 0, 0, 0, 0, 0, 5, 0, 5, 0, 5],
                SOURCE,
                GUARDS,
            ),
            solved(&[1], ps, H, SOURCE, &[1, 0, 0, 1, 0]),
            solved(&[1], ps, H, SOURCE, &[2, 0, 0, 0, 0, 0, 0, 0]),
            solved(&[1], ps, H, SOURCE, &[1, 0, 99]),
            solved(&[1], ps, H, SOURCE, &[1, 0, 1, 0, 0]),
            solved(&[1], ps, H, SOURCE, &[2, 0, 1, 0, 0, 0, 0, 0]), // reversed guards
            solved(
                &[1],
                ps,
                &[vec![2; DEPTH], vec![0, 5]].concat(),
                SOURCE,
                GUARDS,
            ),
            solved(
                &[1],
                ps,
                &[&[1][..], &3_i64.to_le_bytes(), &1023_i32.to_le_bytes()].concat(),
                SOURCE,
                GUARDS,
            ),
        ] {
            assert_eq!(read(&bad), Err(RejectReason::InvalidProblem));
        }
    }

    #[test]
    fn solved_reply_must_echo_the_exact_source_and_reducers() {
        let mut p = problem();
        p.consumer_monoid = MonoidKind::Max;
        let decode_fields = |reducers: &[u8], source: &[u8]| {
            decode(&p, &solved(&[0], reducers, H, source, &[0, 0]))
        };
        let max_max = [2, 1, 0, 2];
        assert!(decode_fields(&max_max, SOURCE).is_ok());
        // Each replacement is a valid field for a different well-formed request.
        for (reducers, source) in [
            (&[3, 1, 0, 2][..], SOURCE),
            (&[2, 1, 0, 3][..], SOURCE),
            (&[2, 2, 0, 2, 0][..], SOURCE),
            (&max_max, &[0, 0, 0, 0][..]),
        ] {
            assert_eq!(
                decode_fields(reducers, source),
                Err(RejectReason::InvalidProblem)
            );
        }
    }

    #[test]
    fn repair_roles_require_the_declared_invariant_or_exact_mean_count() {
        let mut p = problem();
        let inv = solved(&[1], &[0, 1, 0, 2], &[0, 4, 9, 0], SOURCE, &[0, 0]);
        assert_eq!(decode(&p, &inv), Err(RejectReason::InvalidProblem));
        p.declare_role(R::Invariant(9), ValueDomain::default());
        assert!(decode(&p, &inv).is_ok());

        let mut mean = RepairProblem::new(
            MonoidKind::Sum,
            vec![MonoidKind::Mean, MonoidKind::Sum],
            p.elem_expr,
        );
        mean.declare_role(R::ElemInput(42), ValueDomain::default());
        let count_reply = |kind, producer| {
            solved(
                &[kind],
                &[0, 2, 0, 4, 0],
                &[0, 2, producer, 0],
                SOURCE,
                &[0, 0],
            )
        };
        assert_eq!(
            decode(&mean, &count_reply(2, 0)),
            Err(RejectReason::InvalidProblem)
        );
        mean.record_count_bounds(0, 16, 1);
        assert!(decode(&mean, &count_reply(2, 0)).is_ok());
        assert_eq!(
            decode(&mean, &count_reply(1, 0)),
            Err(RejectReason::InvalidProblem)
        );
        assert_eq!(
            decode(&mean, &count_reply(2, 1)),
            Err(RejectReason::InvalidProblem)
        );
    }

    #[test]
    fn guards_require_compatible_reducers() {
        let decode_guards = |consumer, producer, kind, reducer_tags: &[u8], guards: &[u8]| {
            let mut p = problem();
            p.consumer_monoid = consumer;
            p.producer_monoids[0] = producer;
            decode(&p, &solved(&[kind], reducer_tags, H, SOURCE, guards))
        };
        let diff = [1, 0, 0, 0, 0];
        let zero_exp = [1, 0, 2];
        // Min supports guarding an equal-state difference, but only Max/Sum
        // supports zeroing a contribution at the absorbing identity.
        assert!(decode_guards(MonoidKind::Sum, MonoidKind::Min, 1, &[0, 1, 0, 3], &diff).is_ok());
        for result in [
            decode_guards(MonoidKind::Sum, MonoidKind::Sum, 1, &[0, 1, 0, 0], &diff),
            decode_guards(MonoidKind::Sum, MonoidKind::Min, 1, &[0, 1, 0, 3], GUARDS),
            decode_guards(MonoidKind::Max, MonoidKind::Max, 0, &[2, 1, 0, 2], GUARDS),
            decode_guards(
                MonoidKind::Sum,
                MonoidKind::Min,
                1,
                &[0, 1, 0, 3],
                &zero_exp,
            ),
            decode_guards(
                MonoidKind::Max,
                MonoidKind::Max,
                0,
                &[2, 1, 0, 2],
                &zero_exp,
            ),
        ] {
            assert_eq!(result, Err(RejectReason::InvalidProblem));
        }
    }

    #[test]
    fn missing_terms_match_the_sum_problem() {
        let p = problem();
        let needs = b"NR\x01\x02\x01\x00\x00\x00\x01\x00\x00\x03\x2a\x00";
        let read = |bs: &[u8]| decode(&p, bs);
        let RepairPlan::NeedsAuxiliary(rs) = read(needs).unwrap() else {
            panic!()
        };
        assert_eq!(rs.len(), 1);
        assert_eq!(rs[0].tree, E::Role(R::ElemInput(42)));
        assert_eq!((rs[0].centered_degree, rs[0].total_degree), (0, 1));
        for (i, byte) in [(4, 0), (6, 2), (8, 0), (8, 33), (11, 1), (12, 43)] {
            let mut bad = *needs;
            bad[i] = byte;
            assert!(read(&bad).is_err());
        }
        // Two requested powers of the same row, with degrees (0, 1) and (0, 2).
        let first = &needs[6..];
        let second = &[0, 0, 2, 0, 15, 2, 0, 0, 0, 0, 3, 42, 0][..];
        let pair = |a: &[u8], b: &[u8]| [b"NR\x01\x02\x02\x00", a, b].concat();
        assert!(read(&pair(first, second)).is_ok());
        assert_eq!(
            read(&pair(second, first)),
            Err(RejectReason::InvalidProblem)
        );
        assert_eq!(read(&pair(first, first)), Err(RejectReason::InvalidProblem));
        let mut other = p;
        other.consumer_monoid = MonoidKind::Prod;
        assert_eq!(decode(&other, needs), Err(RejectReason::InvalidProblem));
    }
}
