import Define.Fold
import Init.Grind.Ring.CommSolver
import Lean.Data.RArray

/-!
# Arithmetic for proof-producing graph rewrites

Scalar side conditions and bounded polynomial reflection provide reusable
lemmas. Expansion at the end of this file is a search heuristic only.

## Scalar domains
-/

namespace NeptuneCAS

namespace DomainPos

/-- Charge visits, not depth: a shared binary DAG cannot force its exponential unfolding
before a static query fails closed. The sign pass itself never unrolls a power. -/
private def fits : Nat → List RawExpr → Bool
  | _, [] => true
  | 0, _ :: _ => false
  | n+1, e :: es => match e with
    | .var _ | .lit .. => fits n es
    | .un _ a | .powi a _ => fits n (a :: es)
    | .bin _ a b => fits n (a :: b :: es)
    | .select c t f => fits n (c :: t :: f :: es)

private def withinBudget (e : RawExpr) := fits 4096 [e]

structure Signs where
  nn : Bool := false
  np : Bool := false
  nz : Bool := false

def Signs.pos (s : Signs) := s.nn && s.nz
def Signs.strictPos : Signs := ⟨true, false, true⟩
def Signs.neg (s : Signs) : Signs := ⟨s.np, s.nn, s.nz⟩
def Signs.sqrt (s : Signs) : Signs := ⟨s.nn, false, s.pos⟩
def Signs.add (s t : Signs) : Signs :=
  let nn := s.nn && t.nn
  let np := s.np && t.np
  ⟨nn, np, (nn || np) && (s.nz || t.nz)⟩
def Signs.mul (s t : Signs) : Signs :=
  ⟨(s.nn && t.nn) || (s.np && t.np), (s.nn && t.np) || (s.np && t.nn), s.nz && t.nz⟩
def Signs.common (s t : Signs) : Signs := ⟨s.nn && t.nn, s.np && t.np, s.nz && t.nz⟩
def Signs.pow (s : Signs) (n : Nat) : Signs :=
  if n = 0 then .strictPos else if n % 2 = 0 then ⟨true, false, s.nz⟩ else s

def signs (ctx : Domains) : RawExpr → Signs
  | .var r =>
    let d := (ctx.lookup r).getD {}
    ⟨d.nonNegative || d.mathPositive, false, d.mathPositive⟩
  | .lit m _ => ⟨decide (0 ≤ m), decide (m ≤ 0), decide (m ≠ 0)⟩
  | .un op a =>
    let s := signs ctx a
    match op with
    | .neg => s.neg
    | .recip => s
    | .sqrt | .rsqrt => s.sqrt
    | .exp => .strictPos
    | .abs => ⟨true, false, s.nz⟩
    | .ln | .opaque _ => {}
  | .bin op a b =>
    let s := signs ctx a
    let t := signs ctx b
    match op with
    | .add => s.add t
    | .sub => s.add t.neg
    | .mul => if a = b then ⟨true, false, s.nz⟩ else s.mul t
    | .div => s.mul t -- inversion preserves all three signs, even for totalized zero
    | .min | .max => s.common t
    | .lt | .le | .opaque _ => {}
  | .powi a k => (signs ctx a).pow k.natAbs
  | .select _ t f => (signs ctx t).common (signs ctx f)

end DomainPos
open DomainPos

/-- Sufficient real facts about the total denotation, not eager domain checks. -/
def nonZero (ctx : Domains) (e : RawExpr) : Bool := withinBudget e && (signs ctx e).nz
def positive (ctx : Domains) (e : RawExpr) : Bool := withinBudget e && (signs ctx e).pos
def nonNegative (ctx : Domains) (e : RawExpr) : Bool := withinBudget e && (signs ctx e).nn

/-- A negative power retains its magnitude: a device may divide by the *powered*
operand, not just by the base. Mathematically both need the same nonzero base. -/
inductive DomainNeed where
  | nonzero | nonnegative | positive | negPower (magnitude : Nat)
  deriving DecidableEq, Repr

abbrev DomainObligation := DomainNeed × RawExpr

namespace DomainPos

def unaryNeed : Unary → Option DomainNeed
  | .recip => some .nonzero
  | .sqrt => some .nonnegative
  | .rsqrt | .ln => some .positive
  | _ => none

def binaryNeed : Binary → Option DomainNeed
  | .div => some .nonzero
  | _ => none

def powerNeed : Int → Option DomainNeed
  | .negSucc n => some (.negPower (n+1))
  | .ofNat _ => none

def emit (need : Option DomainNeed) (e : RawExpr) (rest : List DomainObligation) :=
  match need with
  | some q => (q, e) :: rest
  | none => rest

/-- Postorder difference-list traversal: no simplification, deduplication or branch pruning. -/
def collectInto : RawExpr → List DomainObligation → List DomainObligation
  | .lit .., rest | .var _, rest => rest
  | .un op a, rest => collectInto a (emit (unaryNeed op) a rest)
  | .powi a k, rest => collectInto a (emit (powerNeed k) a rest)
  | .bin op a b, rest => collectInto a (collectInto b (emit (binaryNeed op) b rest))
  | .select c t f, rest => collectInto c (collectInto t (collectInto f rest))

def realCheck (ctx : Domains) (q : DomainObligation) : Bool :=
  let s := signs ctx q.2
  match q.1 with
  | .nonnegative => s.nn
  | .positive => s.pos
  | .nonzero | .negPower _ => s.nz

end DomainPos

/-- Collect all primitive domain obligations from the original tree. `none` means the
visit budget was exceeded, never an empty set of obligations. -/
def collectDomains (e : RawExpr) : Option (List DomainObligation) :=
  if withinBudget e then some (collectInto e []) else none

def domainOK (ctx : Domains) (e : RawExpr) : Bool :=
  (collectDomains e).any (·.all (realCheck ctx))

namespace DomainPos

/-- Sufficient literal test, without conversion through a host float or materializing `2^e`.
The leading bit must be in the normal binades and all bits below the f32 significand zero.
Reject dyadics that only *round* to a normal, rather than guessing a conversion mode. -/
private def normalF32 (m e : Int) : Bool :=
  let a := m.natAbs
  let hi := a.log2
  let top := (hi : Int) + e
  let drop := hi - 23
  a != 0 && -126 ≤ top && top ≤ 127 && ((a >>> drop) <<< drop) == a

/-- A magnitude floor (at least min-normal) *if finite*, not a finiteness or error bound. -/
private structure Machine where
  nn : Bool := false
  floor : Bool := false

private def Machine.common (a b : Machine) : Machine := ⟨a.nn && b.nn, a.floor && b.floor⟩

private def machine (ctx : Domains) : RawExpr → Machine
  | .var r => let d := (ctx.lookup r).getD {}; ⟨d.nonNegative, d.fpNonZero⟩
  | .lit m e => ⟨decide (0 ≤ m), normalF32 m e⟩
  | .un op a =>
    let s := machine ctx a
    match op with
    | .neg => ⟨false, s.floor⟩
    | .abs => ⟨true, s.floor⟩
    | .sqrt | .rsqrt => ⟨s.nn, s.nn && s.floor⟩
    | .exp => ⟨true, false⟩
    | .recip => ⟨s.nn, false⟩
    | .ln | .opaque _ => {}
  | .bin op a b =>
    let s := machine ctx a
    let t := machine ctx b
    let nn := s.nn && t.nn
    match op with
    -- Adding a nonnegative magnitude cannot flush a positive normal addend to zero.
    | .add => ⟨nn, nn && (s.floor || t.floor)⟩
    | .mul => ⟨nn || decide (a = b), false⟩
    | .div => ⟨nn, false⟩
    | .min | .max => s.common t
    | .sub | .lt | .le | .opaque _ => {}
  | .powi a k =>
    let s := machine ctx a
    if k = 0 then ⟨true, true⟩ else if k = 1 then s else ⟨s.nn || k.natAbs % 2 == 0, false⟩
  | .select _ t f => (machine ctx t).common (machine ctx f)

/-- If lowering forms `1 / a^n`, a normal `a` alone does not protect that division.
Beyond the first power recognize only exact powers of two that stay in the normal binades. -/
private def poweredFloor (ctx : Domains) (a : RawExpr) (n : Nat) : Bool :=
  if n = 1 then (machine ctx a).floor else match a with
    | .lit m e =>
      let hi := m.natAbs.log2
      let top := ((hi : Int) + e) * n
      normalF32 m e && m.natAbs == 1 <<< hi && -126 ≤ top && top ≤ 127
    | _ => false

def machineCheck (ctx : Domains) (q : DomainObligation) : Bool :=
  match q.1 with
  | .nonzero => (machine ctx q.2).floor
  | .nonnegative => (machine ctx q.2).nn
  | .positive => let s := machine ctx q.2; s.nn && s.floor
  | .negPower n => poweredFloor ctx q.2 n

end DomainPos

/-- Independent preflight for the *actual syntax* to be evaluated in f32. Call on each
source or emitted expression in addition to `domainOK`. It checks divisors, reciprocals and negative
powers, and checks the arguments of sqrt/rsqrt/ln. It does not read `mathPositive`.

This is a conservative underflow/flush-to-zero filter for finite f32 inputs **and
intermediates**, assuming the supplied machine facts hold for those values. It does not
establish those premises, exclude overflow/NaN, verify a device's approximate math or
lowering, or prove IEEE equality of a rewrite. `domainOK_sound` is not an FP theorem. -/
def fpSafe (ctx : Domains) (e : RawExpr) : Bool :=
  (collectDomains e).any (·.all (machineCheck ctx))

end NeptuneCAS

/-!
## Symbolic equality

Both sides share a table of structural atoms. Arithmetic is reflected into a
pair of integer polynomials; division, reciprocals and negative powers require
nonzero evidence before their denominators can be cleared. Within `exp` only
addition, subtraction, negation, literal zero and small natural multiples are
split. Other functions
need no algebraic or injectivity assumptions: their entire applications are
atoms. `false` is inconclusive, including when a resource bound is exceeded.
-/

namespace NeptuneCAS
namespace RatTransRing

abbrev Expr := Lean.Grind.CommRing.Expr

/-! Cross multiplication can duplicate denominator subtrees, and a tiny power can
stand for a huge expanded polynomial. Cache bounds *as the DAG is built*, not
by traversing its unfolding. No call to `toPoly` occurs before the final check.
`terms` counts terms before collection; `weight` bounds both monomial degree
and the log size of the sum of absolute coefficients (including constants). -/
private def termLimit := 256
private def workLimit := 8192
private def weightLimit := 8192

structure Piece where
  expr : Expr
  work : Nat
  terms : Nat
  weight : Nat

private def Piece.small (p : Piece) : Bool :=
  p.work ≤ workLimit && p.terms ≤ termLimit && p.weight ≤ weightLimit

private def Piece.coeff (k : Int) : Piece := ⟨.intCast k, 1, 1, k.natAbs.log2 + 1⟩
def Piece.var (i : Nat) : Piece := ⟨.var i, 1, 1, 1⟩
def Piece.one := Piece.coeff 1
private def Piece.neg (a : Piece) : Piece := { a with expr := .neg a.expr, work := a.work + 1 }
private def Piece.sum (op : Expr → Expr → Expr) (a b : Piece) : Piece :=
  ⟨op a.expr b.expr, a.work + b.work + 1, min (termLimit + 1) (a.terms + b.terms),
   max a.weight b.weight + 1⟩

def isOne : Expr → Bool
  | .intCast k => k == 1
  | _ => false

def Piece.mul (a b : Piece) : Piece :=
  if isOne a.expr then b else if isOne b.expr then a else
    ⟨.mul a.expr b.expr, a.work + b.work + 1, min (termLimit + 1) (a.terms * b.terms),
     a.weight + b.weight⟩

def Piece.pow (a : Piece) (n : Nat) : Piece :=
  if n == 0 then .one else if n == 1 || isOne a.expr then a else
    -- 2^9 already exceeds termLimit. Never exponentiate an unbounded estimate.
    let terms := if a.terms == 1 then 1 else if n > 8 then termLimit + 1
                 else min (termLimit + 1) (a.terms ^ n)
    ⟨.pow a.expr n, a.work + n + 1, terms, a.weight * n⟩

structure Frac where
  num : Piece
  den : Piece

def Frac.ofPiece (p : Piece) : Frac := ⟨p, .one⟩
def Frac.neg (a : Frac) : Frac := ⟨a.num.neg, a.den⟩
def Frac.sum (op : Expr → Expr → Expr) (a b : Frac) : Frac :=
  ⟨(a.num.mul b.den).sum op (b.num.mul a.den), a.den.mul b.den⟩
def Frac.mul (a b : Frac) : Frac := ⟨a.num.mul b.num, a.den.mul b.den⟩
def Frac.inv (a : Frac) : Frac := ⟨a.den, a.num⟩
def Frac.pow (a : Frac) (n : Nat) : Frac := ⟨a.num.pow n, a.den.pow n⟩

def compareFrac (a b : Frac) : Bool :=
  let l := a.num.mul b.den
  let r := b.num.mul a.den
  l.small && r.small && (l.expr.toPoly == r.expr.toPoly)

/-- The intermediate fragment records the side test on each inversion. A failed
side test cannot disappear through multiplication by zero or raising to zero. -/
inductive Form (α : Type) where
  | atom (a : α)
  | coeff (k : Int)
  | neg (a : Form α)
  | add (a b : Form α)
  | sub (a b : Form α)
  | mul (a b : Form α)
  | inv (ok : Bool) (a : Form α)
  | pow (a : Form α) (n : Nat)

private def Form.collect [DecidableEq α] : Form α → List α → List α
  | .atom a, acc => if a ∈ acc then acc else a :: acc
  | .coeff _, acc => acc
  | .neg a, acc | .inv _ a, acc | .pow a _, acc => a.collect acc
  | .add a b, acc | .sub a b, acc | .mul a b, acc => a.collect (b.collect acc)

private def lift₂ (f : Frac → Frac → Frac) (a b : Option Frac) : Option Frac :=
  a.bind fun x => b.map (f x)

def reify [DecidableEq α] (atoms : List α) : Form α → Option Frac
  | .atom a => (atoms.findFinIdx? (fun b => decide (b = a))).map fun i => .ofPiece (.var i.val)
  | .coeff k => some (.ofPiece (.coeff k))
  | .neg a => (reify atoms a).map Frac.neg
  | .add a b => lift₂ (Frac.sum .add) (reify atoms a) (reify atoms b)
  | .sub a b => lift₂ (Frac.sum .sub) (reify atoms a) (reify atoms b)
  | .mul a b => lift₂ Frac.mul (reify atoms a) (reify atoms b)
  | .inv ok a => if ok then (reify atoms a).map Frac.inv else none
  | .pow a n => (reify atoms a).map (fun p => p.pow n)

def checkForms [DecidableEq α] (seed : α) (a b : Form α) : Bool :=
  let atoms := seed :: a.collect (b.collect [])
  match reify atoms a, reify atoms b with
  | some p, some q => compareFrac p q
  | _, _ => false

def intPow (t : Form α) (ok : Unit → Bool) : Int → Form α
  | .ofNat n => .pow t n
  | .negSucc n => .inv (ok ()) (.pow t (n + 1))

/-- Count visits, not just depth: even a deeply shared input DAG is inspected at
most `fuel` times. This gate also precedes atom comparison and domain tests. -/
private def admissible : Nat → List RawExpr → Bool
  | _, [] => true
  | 0, _ :: _ => false
  | fuel + 1, t :: ts =>
    match t with
    | .var _ => admissible fuel ts
    | .lit m e => m.natAbs < 2^256 && e.natAbs ≤ 2048 && admissible fuel ts
    | .un _ a => admissible fuel (a :: ts)
    | .bin _ a b => admissible fuel (a :: b :: ts)
    | .powi a k => k.natAbs ≤ 64 && admissible fuel (a :: ts)
    | .select c t f => admissible fuel (c :: t :: f :: ts)

def smallScale? : RawExpr → Option Nat
  | .lit (.ofNat n) 0 => if n ≤ 8 then some n else none
  | _ => none

def lowerExp : RawExpr → Form RawExpr
  | .lit 0 _ => .coeff 1
  | .un .neg a => .inv true (lowerExp a)
  | .bin .add a b => .mul (lowerExp a) (lowerExp b)
  | .bin .sub a b => .mul (lowerExp a) (.inv true (lowerExp b))
  | .bin .mul a b =>
    match smallScale? a with
    | some n => .pow (lowerExp b) n
    | none => match smallScale? b with
      | some n => .pow (lowerExp a) n
      | none => .atom (.un .exp (.bin .mul a b))
  | a => .atom (.un .exp a)

-- Unknown divisors may be shared as uninterpreted reciprocals, but cannot
-- be cancelled. The strict comparison still rejects them at reification.
private def inverse (formal : Bool) (ctx : Domains) (a : RawExpr) (f : Form RawExpr) : Form RawExpr :=
  if formal && !nonZero ctx a then .atom (.un .recip a) else .inv (nonZero ctx a) f

private def lowerWith (formal : Bool) (ctx : Domains) : RawExpr → Form RawExpr
  | .lit m e => .mul (.coeff m) (intPow (.coeff 2) (fun _ => nonZero ctx (.lit 2 0)) e)
  | .un .neg a => .neg (lowerWith formal ctx a)
  | .un .recip a => inverse formal ctx a (lowerWith formal ctx a)
  | .un .exp a => lowerExp a
  | .bin .add a b => .add (lowerWith formal ctx a) (lowerWith formal ctx b)
  | .bin .sub a b => .sub (lowerWith formal ctx a) (lowerWith formal ctx b)
  | .bin .mul a b => .mul (lowerWith formal ctx a) (lowerWith formal ctx b)
  | .bin .div a b => .mul (lowerWith formal ctx a) (inverse formal ctx b (lowerWith formal ctx b))
  | .powi a k => intPow (lowerWith formal ctx a) (fun _ => nonZero ctx a) k
  | a => .atom a

def lower := lowerWith false

end RatTransRing

open RatTransRing in
/-- A sufficient, not necessary, equality test. Resource budgets apply to both
inputs together, and to *each* final cross product before expansion. -/
def ratEq (ctx : Domains) (a b : RawExpr) : Bool :=
  if admissible 512 [a, b] then checkForms (.lit 0 0) (lower ctx a) (lower ctx b) else false

open RatTransRing in
/-- Compare formal expressions without assuming that unknown divisors are nonzero.
The caller must still validate the domains of both expressions before execution. -/
def formalEq (ctx : Domains) (a b : RawExpr) : Bool :=
  if admissible 512 [a, b] then
    checkForms (.lit 0 0) (lowerWith true ctx a) (lowerWith true ctx b)
  else false

end NeptuneCAS

/-!
## Soundness of domain checks

`RawExpr.eval` is total. A sign fact describes that denotation; it does **not** discharge
obligations inside the expression whose sign was inferred. `evalReal` checks actual operand
values, independently of any context. `domainOK` is a sufficient static check for it.
All three are about finite exact arithmetic, not IEEE arithmetic or empty-reduction sentinels.
-/
namespace NeptuneCAS
open DomainPos

theorem RawExpr.eval_subst [ExactReal R] (ρ : Role → R) (f : Role → RawExpr) (e : RawExpr) :
    (e.subst f).eval ρ = e.eval (fun r => (f r).eval ρ) := by
  induction e <;> simp_all [subst, eval]

open Lean.Grind
attribute [local instance] Ring.intCast Semiring.natCast

namespace DomainPos

section Sound
variable {R : Type} [ExactReal R] {x y : R} {s t : Signs}

private structure Holds (s : Signs) (x : R) : Prop where
  nn : s.nn = true → 0 ≤ x
  np : s.np = true → x ≤ 0
  nz : s.nz = true → x ≠ 0

private theorem holds_unknown (x : R) : Holds {} x := ⟨nofun, nofun, nofun⟩
private theorem holds_pos (h : 0 < x) : Holds .strictPos x :=
  ⟨fun _ => Preorder.le_of_lt h, nofun, fun _ => Preorder.ne_of_gt h⟩

private theorem Holds.pos (hs : Holds s x) (h : s.pos = true) : 0 < x := by
  obtain ⟨hn, hz⟩ := Bool.and_eq_true_iff.mp h
  exact (PartialOrder.le_iff_lt_or_eq.mp (hs.nn hn)).resolve_right (Ne.symm (hs.nz hz))

private theorem Holds.neg (hs : Holds s x) : Holds s.neg (-x) := by
  refine ⟨fun h => OrderedAdd.neg_nonneg_iff.mpr (hs.np h), ?_, ?_⟩
  · intro h; have := hs.nn h; grind only
  · exact fun h he => hs.nz h ((AddCommGroup.neg_eq_zero x).mp he)

private theorem Holds.inv (hs : Holds s x) : Holds s x⁻¹ :=
  ⟨fun h => Field.IsOrdered.inv_nonneg_iff.mpr (hs.nn h),
   fun h => Field.IsOrdered.inv_nonpos_iff.mpr (hs.np h),
   fun h he => hs.nz h (Field.inv_eq_zero_iff.mp he)⟩

private theorem Holds.add (hs : Holds s x) (ht : Holds t y) : Holds (s.add t) (x + y) := by
  obtain ⟨sn, sp, sz⟩ := hs
  obtain ⟨tn, tp, tz⟩ := ht
  constructor <;> simp only [Signs.add, Bool.and_eq_true, Bool.or_eq_true] <;> grind only

private theorem Holds.mul (hs : Holds s x) (ht : Holds t y) : Holds (s.mul t) (x * y) := by
  constructor <;> simp only [Signs.mul, Bool.or_eq_true, Bool.and_eq_true]
  · rintro (⟨h,k⟩ | ⟨h,k⟩)
    · exact OrderedRing.mul_nonneg (hs.nn h) (ht.nn k)
    · exact OrderedRing.mul_nonneg_of_nonpos_of_nonpos (hs.np h) (ht.np k)
  · rintro (⟨h,k⟩ | ⟨h,k⟩)
    · exact OrderedRing.mul_nonpos_of_nonneg_of_nonpos (hs.nn h) (ht.np k)
    · exact OrderedRing.mul_nonpos_of_nonpos_of_nonneg (hs.np h) (ht.nn k)
  · exact fun ⟨h,k⟩ he => (Field.of_mul_eq_zero he).elim (hs.nz h) (ht.nz k)

private theorem Holds.common {p : Prop} [Decidable p] (hs : Holds s x) (ht : Holds t y) :
    Holds (s.common t) (if p then x else y) := by
  split <;> constructor <;> simp only [Signs.common, Bool.and_eq_true] <;>
    first | exact fun h => hs.nn h.1 | exact fun h => hs.np h.1 | exact fun h => hs.nz h.1
          | exact fun h => ht.nn h.2 | exact fun h => ht.np h.2 | exact fun h => ht.nz h.2

private theorem Holds.sqrt (hs : Holds s x) : Holds s.sqrt (ExactReal.sqrt x) :=
  ⟨fun h => ExactReal.sqrt_nonneg _ (hs.nn h), nofun,
   fun h => Preorder.ne_of_gt (ExactReal.sqrt_pos _ (hs.pos h))⟩

private theorem natPowNN (h : 0 ≤ x) (n : Nat) : 0 ≤ x ^ n := by
  induction n with
  | zero => rw [Semiring.pow_zero]; exact Preorder.le_of_lt OrderedRing.zero_lt_one
  | succ _ ih => rw [Semiring.pow_succ]; exact OrderedRing.mul_nonneg ih h

private theorem selfMulNN (x : R) : 0 ≤ x * x := by
  rw [← Semiring.pow_two]; exact OrderedRing.sq_nonneg

private theorem Holds.natPow (hs : Holds s x) (n : Nat) : Holds (s.pow n) (x ^ n) := by
  have nz (h : s.nz = true) := fun he => hs.nz h (Field.of_pow_eq_zero x n he)
  unfold Signs.pow
  split
  · next h => subst n; rw [Semiring.pow_zero]; exact holds_pos OrderedRing.zero_lt_one
  split
  · next h =>
      refine ⟨fun _ => ?_, nofun, nz⟩
      rw [show n = n/2 + n/2 by omega, Semiring.pow_add]; exact selfMulNN _
  · next h =>
      refine ⟨fun hn => natPowNN (hs.nn hn) _, fun hp => ?_, nz⟩
      rw [show n = (n/2 + n/2) + 1 by omega, Semiring.pow_succ, Semiring.pow_add]
      exact OrderedRing.mul_nonpos_of_nonneg_of_nonpos (selfMulNN _) (hs.np hp)

private theorem Holds.intPow (hs : Holds s x) (k : Int) : Holds (s.pow k.natAbs) (x ^ k) := by
  cases k with
  | ofNat n => rw [Int.ofNat_eq_natCast, Field.zpow_natCast]; exact hs.natPow n
  | negSucc n =>
    change Holds (s.pow (n+1)) (x ^ (-((n+1 : Nat) : Int)))
    rw [Field.zpow_neg, Field.zpow_natCast]; exact (hs.natPow (n+1)).inv

private theorem lit_sound (m e : Int) : Holds (signs ctx (.lit m e)) (Dyadic.value (R := R) m e) := by
  have two : 0 < (2 : R) := by
    rw [← Ring.intCast_ofNat 2]; exact OrderedRing.pos_intCast_of_pos _ (by decide)
  have factor : 0 < (2 : R) ^ e := by
    apply ((holds_pos two).intPow e).pos
    simp [Signs.pow, Signs.pos, Signs.strictPos]
  unfold Dyadic.value
  constructor <;> simp only [signs, decide_eq_true_eq]
  · exact fun h => OrderedRing.mul_nonneg (OrderedRing.nonneg_intCast_of_nonneg _ h) (Preorder.le_of_lt factor)
  · exact fun h => OrderedRing.mul_nonpos_of_nonpos_of_nonneg (OrderedRing.nonpos_intCast_of_nonpos _ h) (Preorder.le_of_lt factor)
  · intro h he
    rcases Field.of_mul_eq_zero he with hm | hf
    · rcases Int.lt_or_gt_of_ne h with hn | hp
      · exact Preorder.ne_of_lt (OrderedRing.neg_intCast_of_neg _ hn) hm
      · exact Preorder.ne_of_gt (OrderedRing.pos_intCast_of_pos _ hp) hm
    · exact Preorder.ne_of_gt factor hf

private theorem signs_sound {ctx : Domains} {ρ : Role → R} (hv : ValidEnv ctx ρ) (e : RawExpr) :
    Holds (signs ctx e) (e.eval ρ) := by
  induction e with
  | var r =>
    cases h : ctx.lookup r with
    | none => simp only [signs, h, Option.getD_none]; exact ⟨nofun, nofun, nofun⟩
    | some d =>
      obtain ⟨hn,hp⟩ := hv r d h
      simp only [signs, h, Option.getD_some, RawExpr.eval]
      exact ⟨fun w => (Bool.or_eq_true_iff.mp w).elim hn (fun q => Preorder.le_of_lt (hp q)),
        nofun, fun q => Preorder.ne_of_gt (hp q)⟩
  | lit m e => exact lit_sound m e
  | un op a ha =>
    cases op with
    | neg => exact ha.neg
    | recip => exact ha.inv
    | sqrt => exact ha.sqrt
    | rsqrt => exact ha.sqrt.inv
    | exp => exact holds_pos (ExactReal.exp_pos _)
    | ln | «opaque» => exact holds_unknown _
    | abs =>
      simp only [signs, RawExpr.eval, Unary.apply]
      split
      · next h => exact ⟨fun _ => h, nofun, ha.nz⟩
      · next h => exact ⟨fun _ => OrderedAdd.neg_nonneg_iff.mpr (Preorder.le_of_lt (LinearOrder.lt_of_not_le h)),
                          nofun, ha.neg.nz⟩
  | bin op a b ha hb =>
    cases op with
    | add => exact ha.add hb
    | sub => simp only [RawExpr.eval, Binary.apply, AddCommGroup.sub_eq_add_neg]; exact ha.add hb.neg
    | mul =>
      simp only [signs, RawExpr.eval, Binary.apply]; split
      · next he => subst b; exact ⟨fun _ => selfMulNN _, nofun, fun h hz => (Field.of_mul_eq_zero hz).elim (ha.nz h) (ha.nz h)⟩
      · exact ha.mul hb
    | div => simp only [RawExpr.eval, Binary.apply, Field.div_eq_mul_inv]; exact ha.mul hb.inv
    | min => exact ha.common hb
    | max =>
      simp only [RawExpr.eval, Binary.apply]; rw [← ite_not]
      exact ha.common hb
    | lt | le | «opaque» => exact holds_unknown _
  | powi _ k ha => exact ha.intPow k
  | select _ _ _ _ ht hf =>
    simp only [RawExpr.eval]; rw [← ite_not]; exact ht.common hf

end Sound
end DomainPos
open DomainPos

theorem nonZero_sound [ExactReal R] {ctx : Domains} {ρ : Role → R} {e : RawExpr}
    (hc : ValidEnv ctx ρ) (h : nonZero ctx e = true) : e.eval ρ ≠ 0 :=
  (signs_sound hc e).nz (Bool.and_eq_true_iff.mp h).2

theorem positive_sound [ExactReal R] {ctx : Domains} {ρ : Role → R} {e : RawExpr}
    (hc : ValidEnv ctx ρ) (h : positive ctx e = true) : 0 < e.eval ρ :=
  (signs_sound hc e).pos (Bool.and_eq_true_iff.mp h).2

theorem nonNegative_sound [ExactReal R] {ctx : Domains} {ρ : Role → R} {e : RawExpr}
    (hc : ValidEnv ctx ρ) (h : nonNegative ctx e = true) : 0 ≤ e.eval ρ :=
  (signs_sound hc e).nn (Bool.and_eq_true_iff.mp h).2

namespace DomainPos

private def atValue [ExactReal R] (x : R) : DomainNeed → Bool
  | .nonnegative => decide (0 ≤ x)
  | .positive => decide (¬ x ≤ 0)
  | .nonzero | .negPower _ => decide (x ≠ 0)

end DomainPos

/-- Eager partial reference semantics. Unlike the admission checks this has no search
budget and takes no facts. Each operand is evaluated once per occurrence; in particular
both select arms must succeed before the condition chooses the result. -/
def evalReal [ExactReal R] (ρ : Role → R) : RawExpr → Option R
  | .var r => some (ρ r)
  | .lit m e => some (Dyadic.value m e)
  | .un op a => do
    let x ← evalReal ρ a
    if (unaryNeed op).all (atValue x) then some (op.apply x) else none
  | .bin op a b => do
    let x ← evalReal ρ a
    let y ← evalReal ρ b
    if (binaryNeed op).all (atValue y) then some (op.apply x y) else none
  | .powi a k => do
    let x ← evalReal ρ a
    if (powerNeed k).all (atValue x) then some (x ^ k) else none
  | .select c t f => do
    let v ← evalReal ρ c
    let x ← evalReal ρ t
    let y ← evalReal ρ f
    some (if v = 0 then y else x)

namespace DomainPos
variable {R : Type} [ExactReal R] {ctx : Domains} {ρ : Role → R}

private theorem emit_sound (hv : ValidEnv ctx ρ) (q : Option DomainNeed) (a : RawExpr)
    (rest : List DomainObligation) (h : (emit q a rest).all (realCheck ctx) = true) :
    q.all (atValue (a.eval ρ)) = true ∧ rest.all (realCheck ctx) = true := by
  cases q with
  | none => exact ⟨rfl, h⟩
  | some need =>
    obtain ⟨test, tail⟩ := Bool.and_eq_true_iff.mp h
    refine ⟨?_, tail⟩
    have hs := signs_sound hv a
    cases need with
    | nonnegative => exact decide_eq_true (hs.nn test)
    | positive => exact decide_eq_true (Preorder.not_ge_of_lt (hs.pos test))
    | nonzero | negPower => exact decide_eq_true (hs.nz test)

private theorem collect_sound (hv : ValidEnv ctx ρ) (e : RawExpr) (rest : List DomainObligation)
    (h : (collectInto e rest).all (realCheck ctx) = true) :
    evalReal ρ e = some (e.eval ρ) ∧ rest.all (realCheck ctx) = true := by
  induction e generalizing rest with
  | var | lit => exact ⟨rfl, h⟩
  | un op a ih =>
    obtain ⟨ha, nextChecks⟩ := ih _ h
    obtain ⟨ok, tail⟩ := emit_sound hv (unaryNeed op) a rest nextChecks
    exact ⟨by simp [evalReal, ha, ok, RawExpr.eval], tail⟩
  | bin op a b iha ihb =>
    obtain ⟨ha, nextChecks⟩ := iha _ h
    obtain ⟨hb, lastChecks⟩ := ihb _ nextChecks
    obtain ⟨ok, tail⟩ := emit_sound hv (binaryNeed op) b rest lastChecks
    exact ⟨by simp [evalReal, ha, hb, ok, RawExpr.eval], tail⟩
  | powi a k ih =>
    obtain ⟨ha, nextChecks⟩ := ih _ h
    obtain ⟨ok, tail⟩ := emit_sound hv (powerNeed k) a rest nextChecks
    exact ⟨by simp [evalReal, ha, ok, RawExpr.eval], tail⟩
  | select c t f ihc iht ihf =>
    obtain ⟨hc, nextChecks⟩ := ihc _ h
    obtain ⟨ht, lastChecks⟩ := iht _ nextChecks
    obtain ⟨hf, tail⟩ := ihf _ lastChecks
    exact ⟨by simp [evalReal, hc, ht, hf, RawExpr.eval], tail⟩

end DomainPos

theorem domainOK_sound [ExactReal R] {ctx : Domains} {ρ : Role → R} {e : RawExpr}
    (hv : ValidEnv ctx ρ) (h : domainOK ctx e = true) : evalReal ρ e = some (e.eval ρ) := by
  unfold domainOK collectDomains at h
  split at h
  · exact (collect_sound hv e [] h).1
  · contradiction

end NeptuneCAS

/-! ## Soundness of symbolic equality -/
namespace NeptuneCAS
namespace RatTransRing

open Lean.Grind (Field Ring Semiring CommSemiring)
attribute [local instance] Ring.intCast Semiring.natCast

private abbrev Ctx := Lean.Grind.CommRing.Context

private noncomputable abbrev Piece.val [Field R] (a : Piece) (c : Ctx R) := a.expr.denote c

private theorem val_one [Field R] (c : Ctx R) : Piece.one.val c = 1 := Ring.intCast_one

private theorem val_isOne [Field R] (c : Ctx R) {e : Expr} (h : isOne e) : e.denote c = 1 := by
  cases e <;> try contradiction
  rename_i k
  have hk : k = 1 := eq_of_beq h
  subst k
  exact Ring.intCast_one

private theorem val_mul [Field R] (c : Ctx R) (a b : Piece) :
    (a.mul b).val c = a.val c * b.val c := by
  unfold Piece.mul
  split
  · rename_i h; rw [show a.val c = 1 from val_isOne c h, Semiring.one_mul]
  split
  · rename_i h; rw [show b.val c = 1 from val_isOne c h, Semiring.mul_one]
  · rfl

private theorem val_pow [Field R] (c : Ctx R) (a : Piece) (n : Nat) :
    (a.pow n).val c = a.val c ^ n := by
  unfold Piece.pow
  split
  · rename_i h; simp only [beq_iff_eq] at h; subst n; rw [val_one, Semiring.pow_zero]
  split
  · rename_i h; rcases Bool.or_eq_true_iff.mp h with h | h
    · simp only [beq_iff_eq] at h; subst n; rw [Semiring.pow_one]
    · rw [show a.val c = 1 from val_isOne c h, Semiring.one_pow]
  · rfl

private structure Models [Field R] (c : Ctx R) (q : Frac) (x : R) : Prop where
  nz : q.den.val c ≠ 0
  eqn : x * q.den.val c = q.num.val c

private theorem mulNZ [Field R] {x y : R} (hx : x ≠ 0) (hy : y ≠ 0) : x * y ≠ 0 :=
  fun h => (Field.of_mul_eq_zero h).elim hx hy

private theorem models_piece [Field R] (c : Ctx R) (p : Piece) : Models c (.ofPiece p) (p.val c) :=
  ⟨by change Piece.one.val c ≠ 0; rw [val_one]; exact Ne.symm Field.zero_ne_one,
   by change p.val c * Piece.one.val c = p.val c; rw [val_one, Semiring.mul_one]⟩

section
private variable {R : Type u} [Field R] {c : Ctx R} {a b : Frac} {x y : R}

private theorem Models.neg (ha : Models c a x) : Models c a.neg (-x) := by
  refine ⟨ha.nz, ?_⟩
  change -x * a.den.val c = -a.num.val c
  rw [Ring.neg_mul, ha.eqn]

private theorem Models.add (ha : Models c a x) (hb : Models c b y) :
    Models c (a.sum .add b) (x + y) := by
  refine ⟨by change (a.den.mul b.den).val c ≠ 0; rw [val_mul]; exact mulNZ ha.nz hb.nz, ?_⟩
  change (x + y) * (a.den.mul b.den).val c = (a.num.mul b.den).val c + (b.num.mul a.den).val c
  simp only [val_mul, ← ha.eqn, ← hb.eqn]
  grind only

private theorem Models.sub (ha : Models c a x) (hb : Models c b y) :
    Models c (a.sum .sub b) (x - y) := by
  refine ⟨by change (a.den.mul b.den).val c ≠ 0; rw [val_mul]; exact mulNZ ha.nz hb.nz, ?_⟩
  change (x - y) * (a.den.mul b.den).val c = (a.num.mul b.den).val c - (b.num.mul a.den).val c
  simp only [val_mul, ← ha.eqn, ← hb.eqn]
  grind only

private theorem Models.mul (ha : Models c a x) (hb : Models c b y) : Models c (a.mul b) (x * y) := by
  refine ⟨by change (a.den.mul b.den).val c ≠ 0; rw [val_mul]; exact mulNZ ha.nz hb.nz, ?_⟩
  change x * y * (a.den.mul b.den).val c = (a.num.mul b.num).val c
  simp only [val_mul, ← ha.eqn, ← hb.eqn]
  grind only

private theorem Models.inv (ha : Models c a x) (hx : x ≠ 0) : Models c a.inv x⁻¹ := by
  constructor
  · change a.num.val c ≠ 0; rw [← ha.eqn]; exact mulNZ hx ha.nz
  · change x⁻¹ * a.num.val c = a.den.val c
    rw [← ha.eqn, ← Semiring.mul_assoc, Field.inv_mul_cancel hx, Semiring.one_mul]

private theorem Models.pow (ha : Models c a x) (n : Nat) : Models c (a.pow n) (x ^ n) := by
  constructor
  · change (a.den.pow n).val c ≠ 0; rw [val_pow]; exact fun h => ha.nz (Field.of_pow_eq_zero _ _ h)
  · change x ^ n * (a.den.pow n).val c = (a.num.pow n).val c
    rw [val_pow, val_pow, ← CommSemiring.mul_pow, ha.eqn]

private theorem compareFrac_sound (ha : Models c a x) (hb : Models c b y) (h : compareFrac a b) :
    x = y := by
  have hp := Lean.Grind.CommRing.Expr.eq_of_toPoly_eq c _ _ (Bool.and_eq_true_iff.mp h).2
  change (a.num.mul b.den).val c = (b.num.mul a.den).val c at hp
  simp only [val_mul, ← ha.eqn, ← hb.eqn, Semiring.mul_assoc] at hp
  rw [CommSemiring.mul_comm (b.den.val c) (a.den.val c)] at hp
  have hn := mulNZ ha.nz hb.nz
  have ht := congrArg (fun z => z * (a.den.val c * b.den.val c)⁻¹) hp
  simpa only [Semiring.mul_assoc, Field.mul_inv_cancel hn, Semiring.mul_one] using ht

end

private inductive Interp [Field R] (v : α → R) : Form α → R → Prop where
  | atom (a : α) : Interp v (.atom a) (v a)
  | coeff (k : Int) : Interp v (.coeff k) (k : R)
  | neg : Interp v a x → Interp v (.neg a) (-x)
  | add : Interp v a x → Interp v b y → Interp v (.add a b) (x + y)
  | sub : Interp v a x → Interp v b y → Interp v (.sub a b) (x - y)
  | mul : Interp v a x → Interp v b y → Interp v (.mul a b) (x * y)
  | inv : Interp v a x → (ok = true → x ≠ 0) → Interp v (.inv ok a) x⁻¹
  | pow : Interp v a x → (n : Nat) → Interp v (.pow a n) (x ^ n)

private def context (atoms : List α) (ne : 0 < atoms.length) (v : α → R) : Ctx R :=
  Lean.RArray.ofFn (fun i : Fin atoms.length => v atoms[i]) ne

private theorem reify_sound [Field R] [DecidableEq α] (atoms : List α) (ne : 0 < atoms.length)
    {v : α → R} {t : Form α} {x : R} (ht : Interp v t x) {q : Frac}
    (h : reify atoms t = some q) : Models (context atoms ne v) q x := by
  induction ht generalizing q with
  | atom a =>
    obtain ⟨i, hi, rfl⟩ := Option.map_eq_some_iff.mp h
    have hv : atoms[i] = a := of_decide_eq_true (List.findFinIdx?_eq_some_iff.mp hi).1
    have he : (Piece.var i.val).val (context atoms ne v) = v a := by
      change (Lean.RArray.ofFn _ ne).get i.val = v a
      rw [Lean.RArray.get_ofFn, hv]
    rw [← he]
    exact models_piece _ _
  | coeff k => cases h; exact models_piece _ _
  | neg _ ih =>
    obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp h
    exact (ih hp).neg
  | pow _ n ih =>
    obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp h
    exact (ih hp).pow n
  | inv _ hn ih =>
    simp only [reify] at h
    split at h <;> try contradiction
    next hok =>
      obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp h
      exact (ih hp).inv (hn hok)
  | add _ _ ihx ihy | sub _ _ ihx ihy | mul _ _ ihx ihy =>
    obtain ⟨p, hp, hmap⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.mp hmap
    first | exact (ihx hp).add (ihy hr) | exact (ihx hp).sub (ihy hr) | exact (ihx hp).mul (ihy hr)

private theorem checkForms_sound [Field R] [DecidableEq α] {v : α → R} {a b : Form α} {x y : R}
    (ha : Interp v a x) (hb : Interp v b y) (seed : α) (h : checkForms seed a b) : x = y := by
  simp only [checkForms] at h
  split at h <;> try contradiction
  next p q hp hq =>
    exact compareFrac_sound (reify_sound _ (by simp) ha hp) (reify_sound _ (by simp) hb hq) h

private theorem intPow_sound [Field R] {v : α → R} {t : Form α} {x : R} (ht : Interp v t x)
    (ok : Unit → Bool) (hn : ok () = true → x ≠ 0) (k : Int) : Interp v (intPow t ok k) (x ^ k) := by
  cases k with
  | ofNat n =>
    change Interp v (.pow t n) (x ^ (n : Int))
    rw [Field.zpow_natCast]; exact ht.pow n
  | negSucc n =>
    change Interp v (.inv (ok ()) (.pow t (n+1))) (x ^ (-((n+1 : Nat) : Int)))
    rw [Field.zpow_neg, Field.zpow_natCast]
    exact .inv (ht.pow _) fun h hp => hn h (Field.of_pow_eq_zero _ _ hp)

private noncomputable abbrev evalAt [ExactReal R] (ρ : Role → R) (a : RawExpr) := a.eval ρ

private theorem exp_pair [ExactReal R] (x : R) : ExactReal.exp (-x) * ExactReal.exp x = 1 := by
  rw [← ExactReal.exp_add, Lean.Grind.AddCommGroup.neg_add_cancel, ExactReal.exp_zero]

private theorem expNZ [ExactReal R] (x : R) : ExactReal.exp x ≠ 0 := by
  intro h
  have hp := exp_pair x
  rw [h, Semiring.mul_zero] at hp
  exact Field.zero_ne_one hp

private theorem smallScale?_sound [ExactReal R] (ρ : Role → R) {a : RawExpr} {n : Nat}
    (h : smallScale? a = some n) : a.eval ρ = (n : R) := by
  unfold smallScale? at h
  split at h <;> try contradiction
  next =>
    split at h <;> cases h
    change _ * (2 : R) ^ (0 : Int) = _
    rw [Field.zpow_zero, Semiring.mul_one]
    exact Ring.intCast_natCast _

private theorem exp_nat_mul [ExactReal R] (n : Nat) (x : R) :
    ExactReal.exp ((n : R) * x) = ExactReal.exp x ^ n := by
  induction n with
  | zero => rw [Semiring.natCast_zero, Semiring.zero_mul, ExactReal.exp_zero, Semiring.pow_zero]
  | succ n ih =>
    rw [Semiring.natCast_succ, Semiring.right_distrib, Semiring.one_mul, ExactReal.exp_add, ih,
      Semiring.pow_succ]

private theorem lowerExp_sound [ExactReal R] (ρ : Role → R) (t : RawExpr) :
    Interp (evalAt ρ) (lowerExp t) (ExactReal.exp (t.eval ρ)) := by
  induction t with
  | var | powi | select => exact .atom _
  | lit m e =>
    cases m with
    | negSucc _ => exact .atom _
    | ofNat n =>
      cases n with
      | succ _ => exact .atom _
      | zero =>
        have hz : (RawExpr.lit 0 e).eval ρ = 0 := by
          simp [RawExpr.eval, Dyadic.value, Ring.intCast_zero, Semiring.zero_mul]
        change Interp _ (.coeff 1) (ExactReal.exp ((RawExpr.lit 0 e).eval ρ))
        rw [hz, ExactReal.exp_zero]
        exact (Ring.intCast_one (α := R)) ▸ (Interp.coeff (v := evalAt ρ) 1)
  | un op a ha =>
    cases op <;> try exact .atom _
    change Interp _ (.inv true _) (ExactReal.exp (-a.eval ρ))
    rw [Field.eq_inv_of_mul_eq_one (exp_pair (a.eval ρ))]
    exact .inv ha (fun _ => expNZ _)
  | bin op a b ha hb =>
    cases op <;> try exact .atom _
    · change Interp _ (.mul _ _) (ExactReal.exp (a.eval ρ + b.eval ρ))
      rw [ExactReal.exp_add]; exact .mul ha hb
    · change Interp _ (.mul _ _) (ExactReal.exp (a.eval ρ - b.eval ρ))
      rw [Lean.Grind.AddCommGroup.sub_eq_add_neg, ExactReal.exp_add,
        Field.eq_inv_of_mul_eq_one (exp_pair (b.eval ρ))]
      exact .mul ha (.inv hb (fun _ => expNZ _))
    · change Interp _ (lowerExp (.bin .mul a b)) (ExactReal.exp (a.eval ρ * b.eval ρ))
      cases hl : smallScale? a with
      | some n =>
        simp only [lowerExp, hl]; rw [smallScale?_sound ρ hl, exp_nat_mul]; exact hb.pow n
      | none =>
        cases hr : smallScale? b with
        | some n =>
          simp only [lowerExp, hl, hr]
          rw [smallScale?_sound ρ hr, CommSemiring.mul_comm (a.eval ρ), exp_nat_mul]; exact ha.pow n
        | none => simp only [lowerExp, hl, hr]; exact .atom _

private theorem inverse_sound [ExactReal R] {ctx : Domains} {ρ : Role → R} (hc : ValidEnv ctx ρ)
    (formal : Bool) {a : RawExpr} {f : Form RawExpr} (ha : Interp (evalAt ρ) f (a.eval ρ)) :
    Interp (evalAt ρ) (inverse formal ctx a f) (a.eval ρ)⁻¹ := by
  unfold inverse
  split
  · exact .atom _
  · exact .inv ha (nonZero_sound hc)

private theorem lower_sound [ExactReal R] {ctx : Domains} {ρ : Role → R} (hc : ValidEnv ctx ρ)
    (formal : Bool) (t : RawExpr) : Interp (evalAt ρ) (lowerWith formal ctx t) (t.eval ρ) := by
  induction t with
  | var | select => exact .atom _
  | lit m e =>
    have castTwo : ((2 : Int) : R) = (2 : R) := Ring.intCast_ofNat 2
    have h₂ : Interp (evalAt ρ) (.coeff 2) (2 : R) := by rw [← castTwo]; exact .coeff 2
    change Interp _ (.mul _ _) ((m : R) * (2 : R) ^ e)
    apply Interp.mul (.coeff m)
    apply intPow_sound h₂
    intro h
    have hbase : (RawExpr.lit 2 0).eval ρ ≠ 0 := nonZero_sound hc h
    change ((2 : Int) : R) * (2 : R) ^ (0 : Int) ≠ 0 at hbase
    rwa [castTwo, Field.zpow_zero, Semiring.mul_one] at hbase
  | un op a ha =>
    cases op with
    | neg => exact ha.neg
    | recip => exact inverse_sound hc formal ha
    | exp => exact lowerExp_sound ρ a
    | sqrt | rsqrt | ln | abs | «opaque» => exact .atom _
  | bin op a b ha hb =>
    cases op with
    | add => exact ha.add hb
    | sub => exact ha.sub hb
    | mul => exact ha.mul hb
    | div =>
      change Interp _ (.mul _ _) (a.eval ρ / b.eval ρ)
      rw [Field.div_eq_mul_inv]; exact .mul ha (inverse_sound hc formal hb)
    | max | min | lt | le | «opaque» => exact .atom _
  | powi a k ha => exact intPow_sound ha _ (nonZero_sound hc) k

end RatTransRing

open RatTransRing in
theorem ratEq_sound [ExactReal R] {ctx : Domains} {ρ : Role → R} {a b : RawExpr}
    (hc : ValidEnv ctx ρ) (h : ratEq ctx a b = true) : a.eval ρ = b.eval ρ := by
  unfold ratEq at h
  split at h <;> try contradiction
  exact checkForms_sound (lower_sound hc false a) (lower_sound hc false b) _ h

open RatTransRing in
theorem formalEq_sound [ExactReal R] {ctx : Domains} {ρ : Role → R} {a b : RawExpr}
    (hc : ValidEnv ctx ρ) (h : formalEq ctx a b = true) : a.eval ρ = b.eval ρ := by
  unfold formalEq at h
  split at h <;> try contradiction
  exact checkForms_sound (lower_sound hc true a) (lower_sound hc true b) _ h

end NeptuneCAS

/-! Expand only in row inputs. Producers and loop invariants are coefficients.
The final block equations are checked independently of this search. -/
namespace NeptuneCAS.Polynomial

abbrev E := RawExpr
def zero : E := .lit 0 0
def one : E := .lit 1 0
def elem (q : Nat) : E := .var (.elem q)
def noElem : Role → Bool | .elem _ => false | _ => true
def independent (e : E) := e.allRoles fun | .producer .. => false | _ => true

-- The native emitter expects odd mantissas (with a unique zero).
private def literal (m e : Int) : E := match _root_.Dyadic.ofIntWithPrec m (-e) with
  | .zero => zero
  | .ofOdd n prec _ => .lit n (-prec)

def neg : E → E
  | .lit m e => literal (-m) e
  | .un .neg a => a
  | a => .un .neg a

def add (a b : E) : E :=
  if a == zero then b else if b == zero then a else
  match a, b with
  | .lit m e, .lit n f => if e == f then literal (m+n) e else .bin .add a b
  | _, .un .neg d => if a == d then zero else .bin .sub a d
  | .un .neg c, _ => if c == b then zero else .bin .sub b c
  | _, _ => .bin .add a b

def mul (a b : E) : E :=
  if a == zero || b == zero then zero else if a == one then b else if b == one then a else
  match a, b with
  | .lit m e, .lit n f => literal (m*n) (e+f)
  | _, _ => .bin .mul a b

def divide (a b : E) : E := if b == one then a else .bin .div a b

def eqC (ctx : Domains) (a b : E) : Bool := a == b || formalEq ctx a b

abbrev Key := List E
abbrev Poly := List (Key × E)
abbrev Search := Except RejectReason

private def tooLarge {α : Type} : Search α := .error .nonSeparableExpression

def sameKey (a b : Key) : Bool := a.isPerm b

private def insert (ctx : Domains) (p : Poly) (m : Key) (c : E) : Search Poly := do
  if m.length > 32 || !(collectDomains c).isSome then return ← tooLarge
  if eqC ctx c zero then return p
  match p.find? (fun t => sameKey t.1 m) with
  | none =>
    if p.length ≥ 96 then return ← tooLarge
    return (m,c) :: p
  | some (key,a) =>
    let rest := p.filter (fun t => !sameKey t.1 m)
    let s := if a == c then mul (.lit 1 1) a else add a c
    if !(collectDomains s).isSome then return ← tooLarge
    return if eqC ctx s zero then rest else (key,s) :: rest

private def scalar (ctx : Domains) (e : E) : Poly := if eqC ctx e zero then [] else [([],e)]
private def atom (a : E) : Poly := [([a],one)]

private def plus (ctx : Domains) (a b : Poly) : Search Poly :=
  b.foldlM (fun p t => insert ctx p t.1 t.2) a

private def times (ctx : Domains) (a b : Poly) : Search Poly := do
  if a.length * b.length > 1024 then return ← tooLarge
  a.foldlM (fun out x => b.foldlM (fun acc y =>
    insert ctx acc (x.1 ++ y.1) (mul x.2 y.2)) out) []

private def power (ctx : Domains) (p : Poly) : Nat → Search Poly
  | 0 => .ok [([],one)]
  | n+1 => do times ctx (← power ctx p n) p

def keyExpr (m : Key) : E := m.foldr mul one

def coefficient (p : Poly) (m : Key) : E :=
  ((p.find? (fun t => sameKey t.1 m)).map Prod.snd).getD zero

private def feature (e : E) : Search Poly :=
  if independent e then .ok (atom e) else tooLarge

def expand (ctx : Domains) (e : E) : Search Poly :=
  if e.allRoles noElem then .ok (scalar ctx e) else
  match e with
  | .bin .add a b => do plus ctx (← expand ctx a) (← expand ctx b)
  | .bin .sub a b => do plus ctx (← expand ctx a) ((← expand ctx b).map (fun (m,c) => (m,neg c)))
  | .un .neg a => do return (← expand ctx a).map (fun (m,c) => (m,neg c))
  | .bin .mul a b => do times ctx (← expand ctx a) (← expand ctx b)
  | .bin .div a b => if b.allRoles noElem then do
      times ctx (← expand ctx a) (scalar ctx (divide one b))
    else feature e
  | .powi a (.ofNat n) => if n ≤ 8 then do power ctx (← expand ctx a) n else feature e
  | _ => feature e

end NeptuneCAS.Polynomial
