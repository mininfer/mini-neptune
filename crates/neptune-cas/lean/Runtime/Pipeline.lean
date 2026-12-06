import Solver.All
import Verification.Plan

namespace NeptuneCAS
namespace Pipeline

private def scalar (p : RepairProblem) : Except RejectReason { h // Admission.ScalarAccepted p h } := do
  let sourceOK ← Scalar.checkSource p
  let recipe ← Scalar.propose p.consumer p.source
  match ok : verifyScalar p sourceOK recipe with
  | .ok h => return ⟨h, sourceOK, recipe, ok⟩
  | .error reason => throw reason

private def auxiliary (p : RepairProblem) : Except RejectReason (Admission.Certified p) := do
  AuxBasis.checkSource p
  let candidate ← AuxBasis.draft p
  Admission.checkAux p candidate

def checked (p : RepairProblem) : Except RejectReason (Admission.Certified p) := do
  Admission.checkSource p
  match scalar p with
  | .ok ⟨h, ok⟩ => Admission.finishScalar p h ok
  | .error scalarReason =>
    if p.consumer != .sum then throw scalarReason
    match auxiliary p with
    | .ok result => return result
    | .error .domainViolation => throw .domainViolation
    | .error _ => throw scalarReason

end Pipeline

/-- The Rust entry point receives only plans accepted by the independent checker. -/
def solveOrPlanRepair (p : RepairProblem) : Except RejectReason Plan :=
  (Pipeline.checked p).map Admission.Certified.plan

end NeptuneCAS
