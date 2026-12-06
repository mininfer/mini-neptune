import Runtime.Pipeline
import Verification.Soundness

namespace NeptuneCAS

/-- Instantiates the independent verifier's guarantee for the actual FFI pipeline. -/
theorem solveOrPlanRepair_sound [ExactReal R] {p plan}
    (ok : solveOrPlanRepair p = .ok plan) (ρ : Role → R) (rows : List (Nat → R))
    (states : ValidEnv p.domains ρ) (valid : ∀ x ∈ rows, ValidEnv p.domains (scalarRowEnv ρ x)) :
    Refines p ρ rows plan := by
  cases hc : Pipeline.checked p with
  | error reason => simp [solveOrPlanRepair, hc, Except.map] at ok
  | ok cert =>
    have he : cert.plan = plan := by simpa [solveOrPlanRepair, hc, Except.map] using ok
    exact he ▸ certifiedPlan_sound cert ρ rows states valid

end NeptuneCAS
