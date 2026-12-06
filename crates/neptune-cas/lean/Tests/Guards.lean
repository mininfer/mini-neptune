import Verification.GuardsSound

namespace NeptuneCAS
namespace Guard

section Examples

private def old : RawExpr := .var (.old 0)
private def newState : RawExpr := .var (.new 0)
private def dz : RawExpr := .bin .sub (.var (.elem 3)) old
private def expDz : RawExpr := .un .exp dz
private def delta : RawExpr := .bin .sub old newState
private def fixup : RawExpr := .bin .mul (.var .acc) (.un .exp delta)
private def problem (p : RepairProblem) (src : RawExpr) : RepairProblem :=
  {p with consumer := .sum, producers := [.max], source := src}

example (p : RepairProblem) : guards (problem p expDz) fixup = [.zeroDiff 0, .zeroElem 0] := by rfl
example (p : RepairProblem) : guards (problem p (.bin .mul dz expDz)) fixup =
    [.zeroDiff 0, .zeroElem 0, .zeroExpProducts] := by rfl
example (p : RepairProblem) : guards (problem p (.bin .add (.lit 1 0) expDz)) fixup = [.zeroDiff 0] := by rfl
example (p : RepairProblem) : guards {problem p expDz with producers := [.min]} fixup = [.zeroDiff 0] := by rfl
example (p : RepairProblem) : guards {problem p expDz with producers := [.mean]} fixup = [] := by rfl

example : difference 0 (.bin .add (.bin .mul (.lit 6 (-3)) old)
    (.bin .mul newState (.lit (-3) (-2)))) = true := by decide +kernel
-- `1 + (-1 - 2^-42)` would pass an absolute epsilon of 1e-12. It does not cancel.
example : difference 0 (.bin .add old (.bin .mul (.lit (-4398046511105) (-42)) newState)) = false := by decide +kernel
example : difference 0 (.bin .sub (.bin .mul (.var (.inv 2)) old)
    (.bin .mul newState (.var (.inv 2)))) = true := by rfl
example : difference 0 (.bin .sub (.bin .mul (.var (.inv 2)) old)
    (.bin .mul newState (.var (.inv 1)))) = false := by rfl
example : difference 0 (.bin .sub old (.var (.new 1))) = false := by rfl

-- Coefficients must cancel exactly and be nonzero, even across nested literal products.
private def scale (m e : Int) (x : RawExpr) := RawExpr.bin .mul (.lit m e) x

example : difference 0 (.bin .add newState (.un .neg old)) = true := by decide +kernel
example : difference 0 (.bin .sub (scale 0 0 old) (scale 0 0 newState)) = false := by decide +kernel
example : let big : Int := 2^53 - 1
    let a := scale big 5 (scale big (-15) (scale big 7 old))
    let b := scale (-big) (-7) (scale big 3 (scale big 1 newState))
    difference 0 (.bin .add a b) = true ∧ difference 0 (.bin .sub a b) = false := by decide +kernel

-- Only a shared outer invariant licenses the scaled difference guard.
example : let a := RawExpr.bin .mul (.var (.inv 1)) old
    let b := RawExpr.bin .mul newState (.var (.inv 1))
    difference 0 (.bin .add a b) = false ∧ difference 0 (.bin .sub a newState) = false ∧
      difference 0 (.bin .sub (.un .neg a) (.un .neg b)) = false := by decide +kernel

end Examples
end Guard
end NeptuneCAS
