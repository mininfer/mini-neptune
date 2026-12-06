import Verification.Plan
import Verification.ScalarSound
import Verification.AuxBasisSound

namespace NeptuneCAS

/-- The statement distinguishes an empty extremum from a finite sentry and uses historical
producer facts only on the multi-statistic path. It refers to the actual returned expression.
Domain checks concern finite exact reals, not an equivalence between two FP reductions. -/
def Refines [ExactReal R] (p : RepairProblem) (ρ : Role → R) (rows : List (Nat → R)) : Plan → Prop
  | .scalar h =>
    (scalarFold p.consumer (rows.map fun x => p.source.eval (scalarRowEnv ρ x))).map
      (fun t => h.eval (scalarAccEnv ρ t)) =
      scalarFold p.consumer (rows.map fun x => p.source.atNew.eval (scalarRowEnv ρ x)) ∧
    ∀ t, ValidEnv p.domains (scalarAccEnv ρ t) → evalReal (scalarAccEnv ρ t) h = some (h.eval (scalarAccEnv ρ t))
  | .auxiliary h => AuxBasis.BlockFacts p ρ rows → evalReal ρ h = some (AuxBasis.blockSum ρ rows p.source.atNew)
  | .needs rs => rs ≠ [] ∧ ∀ r ∈ rs, AuxBasis.sourceRank (AuxBasis.child p r) < AuxBasis.sourceRank p

/-- Any plan admitted by verification refines its source, regardless of who supplied the candidate. -/
theorem certifiedPlan_sound [ExactReal R] {p} (cert : Admission.Certified p)
    (ρ : Role → R) (rows : List (Nat → R)) (states : ValidEnv p.domains ρ)
    (valid : ∀ x ∈ rows, ValidEnv p.domains (scalarRowEnv ρ x)) :
    Refines p ρ rows cert.plan := by
  cases cert with
  | scalar h ok hd =>
    obtain ⟨sourceOK, q, hs⟩ := ok
    exact ⟨verifyScalar_refines hs ρ rows valid, fun _ hv => domainOK_sound hv hd⟩
  | auxiliary h ok hd =>
    obtain ⟨candidate, ha⟩ := ok
    intro facts
    rw [domainOK_sound states hd, planAux_refines ha states valid facts]
  | needs rs ok =>
    obtain ⟨candidate, hn⟩ := ok
    obtain ⟨hne, _, _, lower⟩ := AuxBasis.needs_decreases hn
    exact ⟨hne, fun r hr => (lower r hr).2.2⟩

end NeptuneCAS
