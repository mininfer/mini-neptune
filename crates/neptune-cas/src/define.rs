//! Expressions, input facts and errors shared by fold graphs and the Lean solver.
//! The source tree retains the operations and evidence extracted from Linalg.

/// Fold input references. All indices are zero-based.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VarRole {
    /// A finish output of an earlier fold (fold index, output index).
    Producer(u16, u16),
    /// State slot in the left block (or completed block in finish).
    Left(u16),
    /// State slot in the right block during merge.
    Right(u16),
    /// Sample count of the left or completed block.
    LeftCount,
    /// Sample count of the right block during merge.
    RightCount,
    /// Per-element input atom `c_q`.
    ElemInput(u16),
    /// Loop-invariant runtime/compile-time scalar (e.g., `scale`, `eps`).
    Invariant(u16),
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
    /// Proven nondecreasing along the sample domain.
    pub monotonic_non_decreasing: bool,
}

/// Common expression language for source folds and returned plans. A literal denotes `mantissa * 2^exponent`, with an odd
/// signed mantissa except for zero, whose only encoding is `Lit(0, 0)`. Opaque applications
/// and ordered comparisons are restricted to input expressions.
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
}

/// A reduction over a nonempty block. Evaluate each vector against the same inputs,
/// then assign all its outputs together. Skip empty blocks when merging.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldPlan {
    /// One state slot per expression, initialized from a single row.
    pub singleton: Vec<CoreExpr>,
    /// Combine two blocks into the same number of state slots.
    pub merge: Vec<CoreExpr>,
    /// Read the completed block as Left, with its sample count in LeftCount.
    pub finish: Vec<CoreExpr>,
}

/// A topologically ordered graph of folds over the same rows. Producer(i, k)
/// reads finish output k of fold i, which must precede the referencing fold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldProblem {
    pub folds: Vec<FoldPlan>,
    /// Requested results, in order. Each expression may read producers and invariants.
    pub outputs: Vec<CoreExpr>,
    /// Optional facts about element inputs and invariants. Omitted facts are unknown.
    pub domains: Vec<(VarRole, ValueDomain)>,
}

/// Structured rejections for an invalid graph or an unsupported fusion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RejectReason {
    /// The native Lean bridge did not return a response. This is a host-side result.
    Unavailable,
    /// A reference, fold width, domain declaration or packet is invalid.
    InvalidProblem,
    /// Expression exceeds node budget or uses operations outside the GPU-lowerable language.
    UnsupportedExpression,
    /// Multiple coupled element subgraphs could not be separated or inverted.
    NonSeparableExpression,
    /// Denominator nonzero, radicand positivity, or logarithm positivity proof failed/unknown.
    DomainViolation,
    /// The solver could not establish the required merge or equivalence laws.
    HomomorphismCheckFailed,
}
