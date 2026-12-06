import Verification.FloatSafety
import Verification.DomainPos

namespace NeptuneCAS.DomainPosTests

private abbrev E := RawExpr
private def x : E := .var (.elem 0)
private def d : E := .var (.old 0)
private def zero : E := .lit 0 0
private def one : E := .lit 1 0
private def eps : E := .lit 2748779 (-38) -- exact f32 1e-5
private def add : E → E → E := .bin .add
private def mul : E → E → E := .bin .mul
private def divE : E → E → E := .bin .div
private def recip : E → E := .un .recip
private def bad := divE x d

private def nn : DomainFacts := { nonNegative := true }
private def pos : DomainFacts := { mathPositive := true }
private def fp : DomainFacts := { fpNonZero := true }

-- The analytical checks use exactly the role named; neither counts nor the new state
-- inherit data from anywhere else. A negative (even arbitrarily tiny) dyadic is nonzero.
example : positive [] (.var (.count 0)) = false := rfl
example : nonZero [(.old 0, { monotonicNonDec := true })] d = false := rfl
example : nonZero [(.old 0, nn)] d = false := rfl
example : positive [(.old 0, pos)] d = true := rfl
example : positive [(.old 0, pos)] d.atNew = false := rfl
example : nonZero [] (.lit (-1) (-1000000000)) = true := rfl
example : positive [] (.lit (-1) (-1000000000)) = false := rfl
example : positive [] (.lit 1 (-1074)) = true := rfl
example : nonZero [] (.lit 0 1000000000) = false := rfl
example : domainOK [] (.un .ln (.lit (-3) 1)) = false := rfl
example : domainOK [] (recip (.lit (-3) 1)) = true := rfl

private def neg := RawExpr.lit (-3) (-2)
example : positive [] (mul neg neg) = true := rfl
example : positive [] (divE neg (.lit (-7) 2)) = true := rfl
example : positive [] (divE one neg) = false := rfl
example : nonZero [] (recip (add neg neg)) = true := rfl
example : positive [] (.powi neg (-4)) = true := rfl
example : positive [] (.powi neg (-3)) = false := rfl
example : nonZero [] (.powi neg (-3)) = true := rfl
example : nonNegative [] (.powi x (-1000000000)) = true := rfl
example : domainOK [] (.powi x (-2)) = false := rfl
example : domainOK [] (.un .sqrt (mul x x)) = true := rfl
example : domainOK [] (.un .rsqrt (mul x x)) = false := rfl
example : domainOK [] (.un .sqrt zero) = true := rfl
example : domainOK [] (.un .rsqrt zero) = false := rfl
example : domainOK [] (.un .ln zero) = false := rfl
example : nonZero [] (.select x one neg) = true := rfl
example : positive [] (.select x one neg) = false := rfl

-- RMSNorm (both source forms) and the old/new scale used for the monotone repair.
private def rmsD := RawExpr.un .sqrt (add d eps)
private def rmsInv := RawExpr.un .rsqrt (add d eps)
private def rmsCtx : Domains := [(.old 0, nn), (.new 0, nn)]
example : domainOK rmsCtx (divE x rmsD) && domainOK rmsCtx (divE x rmsD).atNew := rfl
example : domainOK rmsCtx (mul x rmsInv) && domainOK rmsCtx (mul x rmsInv).atNew := rfl
example : positive rmsCtx (divE rmsD rmsD.atNew) = true := rfl
example : positive rmsCtx (divE rmsInv.atNew rmsInv) = true := rfl
example : domainOK [(.old 0, nn)] (divE rmsD rmsD.atNew) = false := rfl

private def lnInv := RawExpr.un .rsqrt (add (divE d (.var (.inv 0))) (.var (.inv 1)))
private def lnCtx : Domains := rmsCtx ++ [(.inv 0, pos), (.inv 1, pos)]
example : domainOK lnCtx lnInv && domainOK lnCtx lnInv.atNew := rfl
example : positive lnCtx lnInv = true := rfl
example : domainOK rmsCtx lnInv = false := rfl

-- Collection is on the raw tree, including nested and repeated obligations. Even an
-- unconditionally positive *result* is not an admission certificate for its operands.
example : collectDomains (.select (recip x) (mul zero bad) (.powi bad (-4))) =
    some [(.nonzero, x), (.nonzero, d), (.nonzero, d), (.negPower 4, bad)] := rfl
example : nonZero [] (.powi bad 0) = true := rfl
example : domainOK [] (.powi bad 0) = false := rfl
example : domainOK [] (mul zero bad) = false := rfl
example : domainOK [] (divE zero zero) = false := rfl
example : domainOK [] (.select zero bad one) = false := rfl
example : domainOK [] (.select one zero bad) = false := rfl
example : domainOK [] (.select bad one one) = false := rfl
example : domainOK [] (.un (.opaque 3) (.un .sqrt neg)) = false := rfl
example : domainOK [] (.bin (.opaque 4) one (.un .ln neg)) = false := rfl

section Semantics
variable {R : Type} [ExactReal R] {ρ : Role → R}

example : ValidEnv [] ρ := by simp [ValidEnv]
example : ValidEnv [(.old 0, {fp with monotonicNonDec := true})] ρ := by
  intro r f h
  simp only [List.lookup_cons, List.lookup_nil] at h
  split at h <;> cases h
  exact ⟨nofun, nofun⟩

example (hv : ValidEnv rmsCtx ρ) : evalReal ρ (divE x rmsD) = some ((divE x rmsD).eval ρ) :=
  domainOK_sound hv (by rfl)
example (hv : ValidEnv rmsCtx ρ) : 0 < (divE rmsD rmsD.atNew).eval ρ := positive_sound hv (by rfl)
example (hv : ValidEnv [] ρ) : neg.eval ρ ≠ 0 := nonZero_sound hv (by rfl)

private theorem bad_none (h : ρ (.old 0) = 0) : evalReal ρ bad = none := by
  change (if decide (ρ (.old 0) ≠ 0) then some _ else none) = none
  simp [h]

-- Dynamic failure depends on the values, not on failure of a static check.
example (h : ρ (.old 0) < 0) : evalReal ρ bad = some (bad.eval ρ) := by
  change (if decide (ρ (.old 0) ≠ 0) then some _ else none) = some _
  rw [ite_eq_left (decide_eq_true (Lean.Grind.Preorder.ne_of_lt h))]; rfl
example (h : ρ (.old 0) = 0) : evalReal ρ (.powi d (-2)) = none := by
  change (if decide (ρ (.old 0) ≠ 0) then some _ else none) = none
  simp [h]
example (h : ρ (.old 0) = 0) : evalReal ρ (recip d) = none := by
  change (if decide (ρ (.old 0) ≠ 0) then some _ else none) = none
  simp [h]
example (h : ρ (.old 0) < 0) : evalReal ρ (.un .sqrt d) = none := by
  change (if decide (0 ≤ ρ (.old 0)) then some _ else none) = none
  simp [Lean.Grind.Preorder.not_ge_of_lt h]
example (h : ρ (.old 0) ≤ 0) : evalReal ρ (.un .ln d) = none := by
  change (if decide (¬ ρ (.old 0) ≤ 0) then some _ else none) = none
  simp [h]
example (h : ρ (.old 0) ≤ 0) : evalReal ρ (.un .rsqrt d) = none := by
  change (if decide (¬ ρ (.old 0) ≤ 0) then some _ else none) = none
  simp [h]
example (h : ρ (.old 0) = 0) : evalReal ρ (mul zero bad) = none := by
  rw [mul, evalReal, bad_none h]; rfl
example (h : ρ (.old 0) = 0) : evalReal ρ (.powi bad 0) = none := by
  rw [evalReal, bad_none h]; rfl
example (h : ρ (.old 0) = 0) : evalReal ρ (.select zero bad one) = none := by
  rw [evalReal, bad_none h]; rfl
example (h : ρ (.old 0) = 0) : evalReal ρ (.select one zero bad) = none := by
  rw [evalReal, bad_none h]; rfl
example (h : ρ (.old 0) = 0) : evalReal ρ (.select bad one one) = none := by
  rw [evalReal, bad_none h]; rfl
end Semantics

-- Preflight is about division *sites*, not the sign of the result. Either check can
-- pass without the other. In particular a negative normal is a usable f32 divisor.
example : domainOK [(.old 0, pos)] bad = true := rfl
example : fpSafe [(.old 0, pos)] bad = false := rfl
example : domainOK [(.old 0, fp)] bad = false := rfl
example : fpSafe [(.old 0, fp)] bad = true := rfl
example : fpSafe [(.old 0, fp)] bad.atNew = false := rfl
example : domainOK [] (recip (.un .exp x)) = true := rfl
example : fpSafe [] (recip (.un .exp x)) = false := rfl
example : fpSafe [] (.un .exp x) = true := rfl
example : fpSafe [] (recip (.lit (-1) (-126))) = true := rfl
example : fpSafe [] (recip (.lit 1 (-127))) = false := rfl
example : fpSafe [] (recip (.lit 1 (-149))) = false := rfl
example : fpSafe [] (recip (.lit 0 125)) = false := rfl
example : fpSafe [] (recip (.lit 16777215 104)) = true := rfl
example : fpSafe [] (recip (.lit 1 128)) = false := rfl
example : fpSafe [] (recip (.lit 16777217 0)) = false := rfl
example : fpSafe [] (recip (.lit 33554432 (-25))) = true := rfl
example : fpSafe rmsCtx (divE x rmsD) && fpSafe rmsCtx (mul x rmsInv).atNew := rfl
example : fpSafe [] (recip (add eps (mul x x))) = true := rfl
example : fpSafe [] (recip (mul (.lit 1 (-100)) (.lit 1 (-100)))) = false := rfl
example : fpSafe [] (recip (divE (.lit 1 (-100)) (.lit 1 100))) = false := rfl
example : fpSafe [] (.powi (.lit (-2) 0) (-3)) = true := rfl
example : fpSafe [] (.powi (.lit 1 (-100)) (-2)) = false := rfl
example : fpSafe [(.old 0, fp)] (.powi d (-2)) = false := rfl
example : fpSafe [] (.select one x (mul zero bad)) = false := rfl

private def fork : Nat → E
  | 0 => x
  | n+1 => let a := fork n; add a a
#guard (collectDomains (fork 30)).isNone
#guard !(domainOK [] (fork 30))
#guard !(nonZero [] (.powi (fork 30) 0))
#guard !(positive [] (.un .exp (fork 30)))
#guard !(fpSafe [] (fork 30))

end NeptuneCAS.DomainPosTests
