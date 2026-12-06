//! Rust definitions for repair requests, checked plans, and their common expression language.
//! The source tree retains the operations and evidence extracted from Linalg.

use std::collections::BTreeSet;

/// Associative reduction monoid kinds supported by Neptune.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MonoidKind {
    /// Additive monoid `(+, 0)`.
    Sum,
    /// Maximum monoid `(max, -inf)`.
    Max,
    /// Minimum monoid `(min, +inf)`.
    Min,
    /// Multiplicative monoid `(*, 1)`.
    Prod,
    /// Sample-counted mean monoid `((n, μ), (0, 0))` enabling Chan/Welford second-moment shifts.
    Mean,
}

/// Typed variable roles distinguishing reduction states, invariants, and elementwise inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VarRole {
    /// Upstream producer reduction old state `r_p`.
    StateOld(u16),
    /// Upstream producer reduction new state `r'_p`.
    StateNew(u16),
    /// Companion sample count `n_p` of a `Mean` producer reduction.
    StateCountOld(u16),
    /// Per-element input atom `c_q`.
    ElemInput(u16),
    /// Loop-invariant runtime/compile-time scalar (e.g., `scale`, `eps`).
    Invariant(u16),
    /// Consumer partial accumulator `t` to be repaired.
    Accumulator,
}

/// Abstract domain facts propagated from IR operations and upstream monoids.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ValueDomain {
    /// Proven `>= 0` (e.g., `x * x`, `abs(x)`, `Sum` of non-negatives).
    pub non_negative: bool,
    /// Proven `> 0` (e.g., `exp(x)`, `sum_sq + eps` with `eps > 0`).
    pub strictly_positive: bool,
    /// Independent evidence against rounding or flushing to zero in the device arithmetic.
    /// For a runtime f32 scalar, require `is_normal()`, not `!= 0.0`. A positive real
    /// result (notably `exp`) may still round or flush to zero.
    pub fp_provably_nonzero: bool,
    /// Proven `r'_p >= r_p` along reduction progression (e.g., `Max` monoid).
    pub monotonic_non_decreasing: bool,
}

/// Common source/repair language. A literal denotes `mantissa * 2^exponent`, with an odd
/// signed mantissa except for zero, whose only encoding is `Lit(0, 0)`. Opaque applications
/// and ordered comparisons are source atoms, not executable repair instructions.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CoreExpr {
    Role(VarRole),
    Lit(i64, i32),
    Neg(Box<Self>),
    Recip(Box<Self>),
    Exp(Box<Self>),
    Ln(Box<Self>),
    Sqrt(Box<Self>),
    Rsqrt(Box<Self>),
    Abs(Box<Self>),
    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),
    Div(Box<Self>, Box<Self>),
    Max(Box<Self>, Box<Self>),
    Min(Box<Self>, Box<Self>),
    Powi(Box<Self>, i32),
    Select(Box<Self>, Box<Self>, Box<Self>),
    Opaque(u32, Vec<Self>),
    /// Ordered `lhs < rhs`, yielding one for true and zero for false.
    Lt(Box<Self>, Box<Self>),
    /// Ordered `lhs <= rhs`, yielding one for true and zero for false.
    Le(Box<Self>, Box<Self>),
}

impl CoreExpr {
    /// Decode the bits of a finite machine literal without an intermediate decimal or a
    /// denominator of bounded width. Both floating-point zeros denote the same exact zero.
    pub fn from_f64(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        if value == 0.0 {
            return Some(Self::Lit(0, 0));
        }
        let bits = value.to_bits();
        let biased_exp = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1 << 52) - 1);
        let (mantissa, exponent) = if biased_exp == 0 {
            (fraction, -1074)
        } else {
            (fraction | (1 << 52), biased_exp - 1023 - 52)
        };
        let shift = mantissa.trailing_zeros();
        let odd = (mantissa >> shift) as i64;
        Some(Self::Lit(
            if bits >> 63 == 0 { odd } else { -odd },
            exponent + shift as i32,
        ))
    }

    /// Recover an exactly representable `f64` for SSA constant emission. Reject malformed,
    /// noncanonical or out-of-range literals rather than emitting a rounded zero/infinity.
    pub fn literal_f64(&self) -> Option<f64> {
        let &Self::Lit(m, e) = self else { return None };
        if m == 0 {
            return (e == 0).then_some(0.0);
        }
        let width = m.unsigned_abs().ilog2() as i32 + 1;
        if m & 1 == 0 || width > 53 || !(-1074..=1024 - width).contains(&e) {
            return None;
        }
        let scale_bits = if e < -1022 {
            1 << (e + 1074)
        } else {
            ((e + 1023) as u64) << 52
        };
        Some(m as f64 * f64::from_bits(scale_bits))
    }

    pub(crate) fn any(&self, mut pred: impl FnMut(&Self) -> bool) -> bool {
        fn walk(e: &CoreExpr, pred: &mut impl FnMut(&CoreExpr) -> bool) -> bool {
            use CoreExpr::*;
            pred(e)
                || match e {
                    Role(_) | Lit(..) => false,
                    Neg(a)
                    | Recip(a)
                    | Exp(a)
                    | Ln(a)
                    | Sqrt(a)
                    | Rsqrt(a)
                    | Abs(a)
                    | Powi(a, _) => walk(a, pred),
                    Add(a, b)
                    | Sub(a, b)
                    | Mul(a, b)
                    | Div(a, b)
                    | Max(a, b)
                    | Min(a, b)
                    | Lt(a, b)
                    | Le(a, b) => walk(a, pred) || walk(b, pred),
                    Select(p, t, f) => walk(p, pred) || walk(t, pred) || walk(f, pred),
                    Opaque(_, args) => args.iter().any(|a| walk(a, pred)),
                }
        }
        walk(self, &mut pred)
    }

    /// Distinct roles actually occurring in this expression, in `VarRole` order.
    pub(crate) fn roles(&self) -> BTreeSet<VarRole> {
        let mut roles = BTreeSet::new();
        self.any(|node| {
            if let Self::Role(r) = node {
                roles.insert(*r);
            }
            false
        });
        roles
    }

    pub(crate) fn is_lowerable(&self) -> bool {
        !self.any(|node| {
            matches!(node, Self::Opaque(..) | Self::Lt(..) | Self::Le(..))
                || matches!(node, Self::Lit(..) if node.literal_f64().is_none())
        })
    }
}

/// Source expression and the evidence established by the IR extractor. No operation in
/// `elem_expr` or `verified_sum_terms` is simplified on the Rust side of the proof boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepairProblem {
    pub consumer_monoid: MonoidKind,
    pub producer_monoids: Vec<MonoidKind>,
    pub elem_expr: CoreExpr,
    pub domains: Vec<(VarRole, ValueDomain)>,
    pub verified_mean_samples: Vec<(u16, u16)>,
    pub verified_max_samples: Vec<(u16, u16)>,
    pub verified_sum_terms: Vec<(u16, CoreExpr)>,
    /// Every possible prefix and merged count is representable exactly in the `f32` count slot.
    pub count_exact_bound_ok: bool,
}

/// All prefix counts and their pairwise sums in the same half-open iteration domain
/// are integers no larger than its trip count. `2^24` itself is still exact in f32.
pub(crate) fn exact_count_range(start: u64, end_bound: u64, step: u64) -> bool {
    step != 0
        && end_bound
            .checked_sub(start)
            .is_some_and(|n| n.div_ceil(step) <= 1 << f32::MANTISSA_DIGITS)
}

impl RepairProblem {
    /// Declare the producer slots, including the historical count of each mean.
    /// The caller declares element inputs and invariants with `declare_role`.
    pub fn new(
        consumer_monoid: MonoidKind,
        producer_monoids: Vec<MonoidKind>,
        elem_expr: CoreExpr,
    ) -> Self {
        let mut domains = vec![(VarRole::Accumulator, ValueDomain::default())];
        for (p, monoid) in (0..=u16::MAX).zip(&producer_monoids) {
            domains.push((VarRole::StateOld(p), ValueDomain::default()));
            domains.push((VarRole::StateNew(p), ValueDomain::default()));
            if *monoid == MonoidKind::Mean {
                domains.push((
                    VarRole::StateCountOld(p),
                    ValueDomain {
                        non_negative: true,
                        monotonic_non_decreasing: true,
                        ..Default::default()
                    },
                ));
            }
        }
        domains.sort_unstable_by_key(|&(role, _)| role);
        Self {
            consumer_monoid,
            producer_monoids,
            elem_expr,
            domains,
            verified_mean_samples: vec![],
            verified_max_samples: vec![],
            verified_sum_terms: vec![],
            count_exact_bound_ok: false,
        }
    }

    /// Record the established facts for a role. An old-state declaration applies
    /// to any materialized prefix, whether it occupies the old or new slot.
    pub fn declare_role(&mut self, role: VarRole, domain: ValueDomain) {
        let mut set = |role| {
            if let Some((_, facts)) = self.domains.iter_mut().find(|(r, _)| *r == role) {
                *facts = domain;
            } else {
                self.domains.push((role, domain));
                self.domains.sort_unstable_by_key(|&(r, _)| r);
            }
        };
        set(role);
        if let VarRole::StateOld(p) = role {
            set(VarRole::StateNew(p));
        }
    }

    /// Supply bounds of the common scalar sample loop, not just the sign of its extent.
    pub fn record_count_bounds(&mut self, start: u64, end: u64, step: u64) {
        self.count_exact_bound_ok = self.producer_monoids.contains(&MonoidKind::Mean)
            && exact_count_range(start, end, step);
    }

    pub fn mark_verified_mean_sample(&mut self, producer: u16, elem: u16) {
        if !self.verified_mean_samples.contains(&(producer, elem)) {
            self.verified_mean_samples.push((producer, elem));
        }
    }

    pub fn mark_verified_max_sample(&mut self, producer: u16, elem: u16) {
        if !self.verified_max_samples.contains(&(producer, elem)) {
            self.verified_max_samples.push((producer, elem));
        }
    }

    pub fn mark_verified_sum_term(&mut self, producer: u16, term: CoreExpr) {
        self.verified_sum_terms.push((producer, term));
    }
}

/// Safeguards proposed by the solver for evaluation of a repair. The caller must
/// check their effect on the source operation's observable floating-point semantics.
#[allow(clippy::enum_variant_names)]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SafeGuardKind {
    /// Rewrites `(r_old - r_new)` as `select(r_old == r_new, 0.0, r_old - r_new)` to prevent
    /// `(-inf) - (-inf) = NaN` and `(+inf) - (+inf) = NaN`.
    ZeroDiffWhenEqual {
        /// Producer index in [`RepairProblem::producer_monoids`] whose old/new difference is guarded.
        state_idx: u16,
    },
    /// Rewrites element contributions as `select(r_new == identity, 0.0, elem)` when an entire tile
    /// or row is masked to the absorbing identity (such as `-inf` under [`MonoidKind::Max`]).
    ZeroElemAtAbsorbingIdentity {
        /// Producer index in [`RepairProblem::producer_monoids`] checked against its monoid identity.
        state_idx: u16,
    },
    /// Rewrites products `exp(u) * other` as `exp(u) * select(exp(u) == 0.0, 0.0, other)` so
    /// masked `-inf` inputs (`exp(-inf) * (-inf)`) evaluate to `0.0` instead of IEEE-754 `NaN`.
    ZeroExpProducts,
}

/// Classification of the returned formula used by Linalg rewrite admission.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum VerifiedRepairKind {
    /// General verified repair `h(t, r_old, r_new, ...)` lowered directly from the checked `repair` tree.
    General,
    /// Verified multiplicative scaling of the consumer accumulator `h(t, r, r') = t * scale(r, r')`
    /// (`h(0) == 0` and `h(t) == t * h(1)` proven symbolically).
    MultiplicativeAccumulator,
    /// Verified multi-statistic or homogeneous-centered affine-basis repair `h(t, r_old, r_new, A_old)`
    /// checked against the block repair contract.
    AuxiliaryBasis,
}

/// Missing additive basis term `A_k = sum_{i in A} tree(r_old, c_i, inv)` requested when
/// [`super::solve_or_plan_repair`] identifies a strictly lower-degree centered basis statistic.
#[derive(Clone, Debug, PartialEq)]
pub struct AuxBasisExpr {
    /// Checked per-element auxiliary `Sum` term to materialize.
    pub tree: CoreExpr,
    /// Total degree in centered anchor atoms (`x - mu`, `z - m`, `exp(z - m)`).
    pub centered_degree: usize,
    /// Total polynomial degree across both centered and uncentered element atoms.
    pub total_degree: usize,
}

/// A checked formula using the input problem's roles, or missing additive statistics.
#[derive(Clone, Debug, PartialEq)]
pub enum RepairPlan {
    Solved {
        repair: CoreExpr,
        kind: VerifiedRepairKind,
        safeguards: Vec<SafeGuardKind>,
    },
    NeedsAuxiliary(Vec<AuxBasisExpr>),
}

/// Structured rejection reasons when an expression cannot be proven to admit a valid online repair.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RejectReason {
    /// The native Lean bridge did not return a response. This is a host-side result.
    Unavailable,
    /// Element expression does not depend on any upstream reduction state.
    NoStateDependency,
    /// Expression contains invalid/new-state symbols or unsupported consumer monoid.
    InvalidProblem,
    /// Expression exceeds node budget or uses operations outside the GPU-lowerable language.
    UnsupportedExpression,
    /// Equation inversion encountered multiple roots (e.g. even power without sign proof).
    AmbiguousRoot,
    /// Equation solver proved no solution or returned no roots in the declared domain.
    NoSolution,
    /// Multiple coupled element subgraphs could not be separated or inverted.
    NonSeparableExpression,
    /// Candidate still references per-element symbols or bare accumulator logarithms.
    ImpureRepairCandidate,
    /// Denominator nonzero, radicand positivity, or logarithm positivity proof failed/unknown.
    DomainViolation,
    /// Symbolic replacement identity, reducer homomorphism, or identity preservation failed/unknown.
    HomomorphismCheckFailed,
}
