import Define.AuxBasisDegree

/-! Check a proposed block repair or a list of lower-degree statistics against the source
and declared producers. The drafter supplies data to these checks. -/

namespace NeptuneCAS
namespace AuxBasis
open Basis

def repairRole (p : RepairProblem) : Role → Bool
  | .old i | .new i => i < p.producers.length
  | .count i => p.countExact && kind p i .mean
  | .acc | .inv _ => true
  | .elem _ => false

def scalarRole (p : RepairProblem) (r : Role) : Bool := r != .acc && repairRole p r

-- Opaque row transforms may be admitted as historical Sum inputs, never emitted in a repair.
private def repairOK (p : RepairProblem) : E → Bool
  | .var r => repairRole p r
  | .lit .. => true
  | .un (.opaque _) _ | .bin (.opaque _) _ _ | .bin .lt _ _ | .bin .le _ _ => false
  | .un _ a | .powi a _ => repairOK p a
  | .bin _ a b => repairOK p a && repairOK p b
  | .select c t f => repairOK p c && repairOK p t && repairOK p f

def Feature.allowed (p : RepairProblem) : Feature → Bool
  | .acc => true
  | .unit i => p.countExact && decide (p.producers[i]? = some .mean)
  -- TODO: Check fpSafe on the recorded sum term before reusing it. A real-valued
  -- cancellation can hide a division by zero in the original FP32 expression.
  | .sum i e => usableSum p i e && p.sums.any (fun t => decide (t = (i,e)))
  | .meanTotal i q => p.countExact && decide (p.producers[i]? = some .mean ∧ (i,q) ∈ p.means)
  | .meanZero i q => decide (p.producers[i]? = some .mean ∧ (i,q) ∈ p.means)

def checkSource (p : RepairProblem) : Except RejectReason Unit :=
  if p.consumer ≠ .sum then .error .invalidProblem
  else if !withinBudget p || !p.source.comparisonsOK true then .error .unsupportedExpression
  else if !p.source.allRoles (sourceRole p.producers.length) then .error .invalidProblem
  else if p.source.allRoles (fun | .old _ => false | _ => true) then .error .noStateDependency
  else if !domainOK p.domains p.source || !domainOK p.domains p.source.atNew then .error .domainViolation
  else .ok ()

/-- A requested statistic must be a single monomial in the parent's coordinates.
A max difference may appear only alongside its matching exponential. -/
private def admissibleTerm (p : RepairProblem) (as : List Center) (r : AuxReq) : Bool := Id.run do
  if !fits 256 [r.term] || !r.term.allRoles (sourceRole p.producers.length) || !r.term.comparisonsOK false ||
     !domainOK p.domains r.term || !domainOK p.domains r.term.atNew then return false
  let .ok [(m,c)] := expand p.domains as r.term | return false
  return eqC p.domains c one && guarded m

private def requestListOK (p : RepairProblem) (rs : List AuxReq) : Bool :=
  let as := anchors p
  let order (r t : AuxReq) := degreeCode (r.centeredDeg,r.totalDeg) ≤ degreeCode (t.centeredDeg,t.totalDeg)
  rs.length ≤ 256 && decide ((rs.map (·.term)).Nodup) && decide (rs.Pairwise order) && rs.all (admissibleTerm p as)

def decreases (p : RepairProblem) (d : Nat × Nat) (r : AuxReq) : Bool :=
  sourceDegree (child p r) == some (r.centeredDeg,r.totalDeg) &&
  decide (r.centeredDeg < d.1 ∨ (r.centeredDeg = d.1 ∧ r.totalDeg < d.2)) &&
  degreeCode (r.centeredDeg,r.totalDeg) < degreeCode d

def checkNeeds (p : RepairProblem) (rs : List AuxReq) : Except RejectReason AuxPlan :=
  match sourceDegree p with
  | some d =>
    if (!rs.isEmpty && requestListOK p rs) && rs.all (decreases p d) then .ok (.needs rs)
    else .error .nonSeparableExpression
  | none => .error .nonSeparableExpression

def checkCandidate (p : RepairProblem) (c : Candidate) : Except RejectReason AuxPlan :=
  if (c.pieces.all fun (k,f) => k.allRoles (scalarRole p) && f.allowed p) &&
     c.divisor.all (·.allRoles (scalarRole p)) && repairOK p c.repair then
    if fits 4096 [c.repair] && domainOK p.domains c.repair then
      if ratEq p.domains p.source.atNew (c.form (Feature.point p)) &&
         ratEq p.domains c.repair (c.form Feature.block) then .ok (.solved c.repair)
      else .error .homomorphismCheckFailed
    else .error .domainViolation
  else .error .impureRepairCandidate

end AuxBasis

open AuxBasis in
def verifyAux (p : RepairProblem) (candidate : Draft) : Except RejectReason AuxPlan :=
  match checkSource p with
  | .error r => .error r
  | .ok () => match candidate with
    | .needs rs => checkNeeds p rs
    | .solved c => checkCandidate p c

end NeptuneCAS
