//! Evaluate the public fold expressions in f64. Only finished values are compared.
use neptune_cas::{CoreExpr as E, FoldPlan, VarRole, VarRole::*};

fn eval(e: &E, read: &impl Fn(VarRole) -> f64) -> f64 {
    use E::*;
    let value = |x| eval(x, read);
    match e {
        Role(r) => read(*r),
        Lit(..) => e.literal_f64().unwrap(),
        Neg(a) => -value(a),
        Recip(a) => value(a).recip(),
        Exp(a) => value(a).exp(),
        Ln(a) => value(a).ln(),
        Sqrt(a) => value(a).sqrt(),
        Rsqrt(a) => value(a).sqrt().recip(),
        Abs(a) => value(a).abs(),
        Add(a, b) => value(a) + value(b),
        Sub(a, b) => value(a) - value(b),
        Mul(a, b) => value(a) * value(b),
        Div(a, b) => value(a) / value(b),
        Max(a, b) => value(a).max(value(b)),
        Min(a, b) => value(a).min(value(b)),
        Powi(a, k) => value(a).powi(*k),
        Lt(a, b) => f64::from(value(a) < value(b)),
        Le(a, b) => f64::from(value(a) <= value(b)),
        Select(c, a, b) => value(if value(c) != 0. { a } else { b }),
        Opaque(..) => panic!("cannot evaluate {e:?}"),
    }
}

#[track_caller]
pub fn check<const N: usize>(plan: &FoldPlan, rows: &[[f64; N]], inv: &[f64], expected: &[f64]) {
    let run =
        |exprs: &[E], row: &[f64], (left, n): (&[f64], usize), (right, m): (&[f64], usize)| {
            let read = |r| match r {
                ElemInput(i) => row[i as usize],
                Invariant(i) => inv[i as usize],
                Left(i) => left[i as usize],
                Right(i) => right[i as usize],
                LeftCount => n as f64,
                RightCount => m as f64,
                Producer(..) => panic!("a single fold has no upstream results"),
            };
            exprs.iter().map(|e| eval(e, &read)).collect::<Vec<_>>()
        };
    let block = |rows: &[[f64; N]]| {
        let mut state = run(&plan.singleton, &rows[0], (&[], 0), (&[], 0));
        for (n, row) in rows.iter().enumerate().skip(1) {
            let next = run(&plan.singleton, row, (&[], 0), (&[], 0));
            state = run(&plan.merge, &[], (&state, n), (&next, 1));
        }
        state
    };

    // Compare a single pass and each split into two nonempty blocks.
    for split in 1..=rows.len() {
        let (a, b) = rows.split_at(split);
        let mut state = block(a);
        if !b.is_empty() {
            state = run(&plan.merge, &[], (&state, a.len()), (&block(b), b.len()));
        }
        let actual = run(&plan.finish, &[], (&state, rows.len()), (&[], 0));
        assert_eq!(actual.len(), expected.len());
        for (&got, &want) in actual.iter().zip(expected) {
            assert!(
                (got - want).abs() <= 1e-10 * want.abs().max(1.),
                "split {split}, inputs {rows:?}, got {actual:?}, expected {expected:?}"
            );
        }
    }
}
