import Verification.Scalar
import Verification.AuxBasis
import Verification.FloatSafety

namespace NeptuneCAS.Admission

/-- Evidence attached to an accepted formula until the FFI drops the proof. -/
def ScalarAccepted (p : RepairProblem) (h : RawExpr) : Prop :=
  ∃ sourceOK recipe, verifyScalar p sourceOK recipe = .ok h

inductive Certified (p : RepairProblem) where
  | scalar (h : RawExpr) (ok : ScalarAccepted p h) (defined : domainOK p.domains h)
  | auxiliary (h : RawExpr) (ok : ∃ c, verifyAux p c = .ok (.solved h)) (defined : domainOK p.domains h)
  | needs (rs : List AuxReq) (ok : ∃ c, verifyAux p c = .ok (.needs rs))

def Certified.plan {p} : Certified p → Plan
  | .scalar h .. => .scalar h
  | .auxiliary h .. => .auxiliary h
  | .needs rs .. => .needs rs

private def safe (p : RepairProblem) (e : RawExpr) := domainOK p.domains e && fpSafe p.domains e

def checkSource (p : RepairProblem) : Except RejectReason Unit :=
  if p.consumer == .mean then .error .invalidProblem
  else if safe p p.source && safe p p.source.atNew then .ok ()
  else .error .domainViolation

def finishScalar (p : RepairProblem) (h : RawExpr) (ok : ScalarAccepted p h) :
    Except RejectReason (Certified p) :=
  if hd : safe p h then .ok (.scalar h ok (Bool.and_eq_true_iff.mp hd).1)
  else .error .domainViolation

def checkAux (p : RepairProblem) (candidate : AuxBasis.Draft) : Except RejectReason (Certified p) :=
  match ok : verifyAux p candidate with
  | .ok (.solved h) =>
    if hd : safe p h then .ok (.auxiliary h ⟨candidate, ok⟩ (Bool.and_eq_true_iff.mp hd).1)
    else .error .domainViolation
  | .ok (.needs rs) =>
    if rs.all (fun r => safe p r.term && safe p r.term.atNew) then .ok (.needs rs ⟨candidate, ok⟩)
    else .error .domainViolation
  | .error r => .error r

end NeptuneCAS.Admission
