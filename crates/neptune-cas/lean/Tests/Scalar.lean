import Solver.Scalar
import Verification.ScalarSound

/-! Kernel-reduced admission regressions, not sampled real-valued oracles. -/
namespace NeptuneCAS.Tests.Scalar

private def solveScalar (p : RepairProblem) : Except RejectReason RawExpr := do
  let sourceOK ← NeptuneCAS.Scalar.checkSource p
  let q ← NeptuneCAS.Scalar.propose p.consumer p.source
  verifyScalar p sourceOK q

set_option maxRecDepth 4096

private def prob (k : Reducer) (g : RawExpr) (d : Domains := default)
    (ps : List Reducer := [.max]) : RepairProblem :=
  { consumer := k, producers := ps, source := g, domains := d,
    means := [], maxs := [], sums := [], countExact := false }

private def x : RawExpr := .var (.elem 0)
private def v : RawExpr := .var (.elem 1)
private def r : RawExpr := .var (.old 0)
private def r' : RawExpr := .var (.new 0)
private def inv : RawExpr := .var (.inv 0)
private def acc : RawExpr := .var .acc
private def zero : RawExpr := .lit 0 0
private def one : RawExpr := .lit 1 0
private def softmax (score : RawExpr) : RawExpr := .un .exp (.bin .sub score r)
private def softmaxRepair : RawExpr := .bin .mul acc (.un .exp (.bin .sub r r'))

-- Demand the stable formula itself, not a quotient of old and new exponentials.
private theorem softmax_solves : solveScalar (prob .sum (softmax x)) = .ok softmaxRepair := by rfl

-- The numerator can be zero; neither the value, the score subgraph nor the
-- unconstrained invariant needs to be inverted.
example : solveScalar (prob .sum (.bin .mul inv (softmax x))) = .ok softmaxRepair := by rfl

private def score : RawExpr := .select (.var (.elem 2)) (.un (.opaque 9) x) (.bin .add v inv)
example : solveScalar (prob .sum (.bin .mul (softmax score) v)) = .ok softmaxRepair := by rfl

example : solveScalar (prob .sum (.un .exp (.bin .sub x (.bin .mul inv r)))) =
    .ok (.bin .mul acc (.un .exp (.bin .sub (.bin .mul inv r) (.bin .mul inv r')))) := by rfl

-- No facts about r are needed for 1 + r² > 0.
private def safeScale : RawExpr := .bin .add one (.powi r 2)
example : (solveScalar (prob .sum (.bin .mul safeScale x))).isOk = true := by rfl

private def repeated (c m : RawExpr) : RawExpr :=
  .bin .add (.bin .div c m) (.bin .div c (.bin .add m one))
private def box : RawExpr := .un (.opaque 1) x
example : (solveScalar (prob .sum (repeated box (.un .exp r)))).isOk = true := by rfl

private def l2 (m : RawExpr) : RawExpr := .powi (.bin .div x m) 2
example : solveScalar (prob .sum (l2 safeScale)) =
    .ok (.bin .mul acc (.powi (.bin .div safeScale safeScale.atNew) 2)) := by rfl
example : solveScalar (prob .sum (l2 r)) = .error .domainViolation := by rfl

-- Exact f32 1e-5. Both sqrt/div and rsqrt/mul occur in reduction subtrees.
private def eps : RawExpr := .lit 2748779 (-38)
private def radicand : RawExpr := .bin .add (.powi r 2) eps
example : (solveScalar (prob .max (.bin .div x (.un .sqrt radicand)))).isOk = true := by rfl
example : (solveScalar (prob .max (.bin .mul x (.un .rsqrt radicand)))).isOk = true := by rfl

private def performer (den : RawExpr) : RawExpr := .bin .div (.bin .mul (softmax x) v) den
private def den₂ : RawExpr := .bin .add one (.powi (.var (.old 1)) 2)
example : (solveScalar (prob .sum (performer den₂) default [.max, .sum])).isOk = true := by rfl

example : solveScalar (prob .max (.bin .sub x r)) = .ok (.bin .add acc (.bin .sub r r')) := by rfl
example : solveScalar (prob .min (.bin .sub x r)) = .ok (.bin .add acc (.bin .sub r r')) := by rfl
-- Both the slope and the offset can change for Max, not just one at a time.
example : (solveScalar (prob .max (.bin .add (.bin .mul (.un .exp r) x) r))).isOk = true := by rfl
example : solveScalar (prob .sum (.bin .sub x r)) = .error .homomorphismCheckFailed := by rfl
example : solveScalar (prob .sum (.powi (.bin .sub x r) 2)) = .error .ambiguousRoot := by rfl
example : solveScalar (prob .max (.bin .mul r x)) = .error .domainViolation := by rfl
example : solveScalar (prob .sum (.un .ln (.bin .add one (softmax x)))) =
    .error .homomorphismCheckFailed := by rfl

-- Even an obviously dead/cancelled branch cannot erase a source obligation.
example : solveScalar (prob .sum (.bin .mul zero (.bin .div x r))) = .error .domainViolation := by rfl
example : solveScalar (prob .sum (.bin .mul x (.bin .div r r))) = .error .domainViolation := by rfl

-- Product is not Sum: per-row scaling would multiply the product by scale^length.
example : solveScalar (prob .prod (softmax x)) = .error .homomorphismCheckFailed := by rfl
example : solveScalar (prob .prod (.bin .add x (.bin .sub r r))) = .ok acc := by rfl
example : solveScalar (prob .mean (softmax x)) = .error .invalidProblem := by rfl
example : solveScalar (prob .max (.bin .sub x (.un (.opaque 1) r))) = .error .unsupportedExpression := by rfl
example : solveScalar (prob .sum r') = .error .invalidProblem := by rfl
example : solveScalar (prob .sum (.var (.old 1))) = .error .invalidProblem := by rfl
example : solveScalar (prob .sum x) = .error .noStateDependency := by rfl

-- Direct submissions exercise the checker independently of candidate search.
private def softProblem := prob .sum (softmax x)
private def validated : NeptuneCAS.Scalar.CheckedSource softProblem :=
  (NeptuneCAS.Scalar.checkSource softProblem).toOption.get (by decide)
private def softRecipe : NeptuneCAS.Scalar.Recipe softProblem.consumer :=
  .sumScale (.un .exp (.bin .sub r r'))

private theorem softmax_verified : verifyScalar softProblem validated softRecipe = .ok softmaxRepair := by rfl
example : verifyScalar softProblem validated (.sumScale one) =
    .error .homomorphismCheckFailed := by rfl
example : verifyScalar softProblem validated (.sumScale x) =
    .error .impureRepairCandidate := by rfl
example : verifyScalar softProblem validated (.sumScale (.un (.opaque 3) r)) =
    .error .unsupportedExpression := by rfl
example : verifyScalar softProblem validated (.sumScale (.bin .div one r)) =
    .error .domainViolation := by rfl
example : (NeptuneCAS.Scalar.checkSource (prob .sum (l2 r))).map (fun _ => ()) =
    .error .domainViolation := by rfl

-- A reversal preserves the value of this zero source but cannot preserve order for Max.
private def zeroMax := prob .max (.bin .mul zero r)
example : verifyScalar zeroMax ((NeptuneCAS.Scalar.checkSource zeroMax).toOption.get (by decide))
    (.maxAffine (.lit (-1) 0) zero) = .error .domainViolation := by rfl

-- The general refinement proof specializes to an actually accepted program.
section Fold
variable {R : Type} [ExactReal R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [Lean.Grind.OrderedRing R]

example (ρ : Role → R) (rows : List (Nat → R))
    (hv : ∀ row ∈ rows, ValidEnv (prob .sum (softmax x)).domains (scalarRowEnv ρ row)) :
    (scalarFold .sum (rows.map fun row => (softmax x).eval (scalarRowEnv ρ row))).map
        (fun t => softmaxRepair.eval (scalarAccEnv ρ t)) =
      scalarFold .sum (rows.map fun row => (softmax x).atNew.eval (scalarRowEnv ρ row)) :=
  verifyScalar_refines softmax_verified ρ rows hv

-- No valid dummy row, product nonzero hypothesis, or real-valued max sentinel.
example (ρ : Role → R) {p src q h} (ok : verifyScalar p src q = .ok h)
    (k : p.consumer = .sum) : h.eval (scalarAccEnv ρ 0) = 0 := by
  simpa [k, scalarFold] using verifyScalar_refines ok ρ [] (by simp)
example (ρ : Role → R) {p src q h} (ok : verifyScalar p src q = .ok h)
    (k : p.consumer = .prod) : h.eval (scalarAccEnv ρ 1) = 1 := by
  simpa [k, scalarFold] using verifyScalar_refines ok ρ [] (by simp)
end Fold

example {R : Type} [ExactReal R] : scalarFold .max ([] : List R) = none := rfl
example {R : Type} [ExactReal R] : scalarFold .min ([] : List R) = none := rfl

end NeptuneCAS.Tests.Scalar
