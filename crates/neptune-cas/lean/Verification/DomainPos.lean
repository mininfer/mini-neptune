import Define.DomainPos
import Define.Semantics

/-!
# Domains of the unsimplified, eager expression

`RawExpr.eval` is total. A sign fact describes that denotation; it does **not** discharge
obligations inside the expression whose sign was inferred. `evalReal` checks actual operand
values, independently of any context. `domainOK` is a sufficient static check for it.
All three are about finite exact arithmetic, not IEEE arithmetic or empty-reduction sentinels.
-/
namespace NeptuneCAS

theorem RawExpr.eval_subst [ExactReal R] (ρ : Role → R) (f : Role → RawExpr) (e : RawExpr) :
    (e.subst f).eval ρ = e.eval (fun r => (f r).eval ρ) := by
  induction e <;> simp_all [subst, eval]

open Lean.Grind
attribute [local instance] Ring.intCast Semiring.natCast

/-- Only the two real sign fields of the explicitly bound role constrain `ρ`. Lookup uses the
first binding. In particular there is no implicit count, old/new, FP, or monotonicity premise. -/
def ValidEnv [ExactReal R] (ctx : Domains) (ρ : Role → R) : Prop :=
  ∀ r d, ctx.lookup r = some d →
    (d.nonNegative = true → 0 ≤ ρ r) ∧ (d.mathPositive = true → 0 < ρ r)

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
