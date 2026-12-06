import Runtime.Pipeline
import Verification.AuxBasisSound

/-! Admission/shape regressions for the Rust auxiliary solver examples. They do not sample any
real values; block exactness is `planAux_refines`, not an inference from these cases. -/
namespace NeptuneCAS.AuxBasisTests

private def solveScalar (p : RepairProblem) : Except RejectReason RawExpr := do
  let sourceOK ← Scalar.checkSource p
  let recipe ← Scalar.propose p.consumer p.source
  verifyScalar p sourceOK recipe

private def planAux (p : RepairProblem) : Except RejectReason AuxPlan := do
  AuxBasis.checkSource p
  verifyAux p (← AuxBasis.draft p)

private abbrev E := RawExpr
private def x (q : Nat) : E := .var (.elem q)
private def s (i : Nat) : E := .var (.old i)
private def add : E → E → E := .bin .add
private def sub : E → E → E := .bin .sub
private def mul : E → E → E := .bin .mul
private def divE : E → E → E := .bin .div
private def d (q i : Nat) := sub (x q) (s i)
private def moment (n : Nat) : E := .powi (d 0 0) n

private def meanProblem (e : E) : RepairProblem :=
  { consumer := .sum, producers := [.mean], source := e, domains := default,
    means := [(0,0)], maxs := [], sums := [], countExact := true }

private def solved (p : RepairProblem) : Bool := match solveOrPlanRepair p with
  | .ok (.auxiliary _) => true
  | _ => false

private def wants (p : RepairProblem) (terms : List (E × Nat × Nat)) : Bool := match solveOrPlanRepair p with
  | .ok (.needs rs) => (rs.map fun r => (r.term,r.centeredDeg,r.totalDeg)).isPerm terms
  | _ => false

private def admits (p : RepairProblem) (t : E) : RepairProblem :=
  { p with producers := p.producers ++ [.sum], sums := p.sums ++ [(p.producers.length,t)] }

private def delta := sub (s 0) (.var (.new 0))
private def varianceRepair := add (.var .acc) (mul (mul delta delta) (.var (.count 0)))
private def varianceCandidate : AuxBasis.Candidate := {
  pieces := [(.lit 1 0,.acc), (mul (.lit 1 1) delta,.meanZero 0 0), (mul delta delta,.unit 0)],
  repair := varianceRepair }
private theorem variance_plan :
    verifyAux (meanProblem (moment 2)) (.solved varianceCandidate) = .ok (.solved varianceRepair) := by rfl
example : planAux (meanProblem (moment 2)) = .ok (.solved varianceRepair) := by rfl

open AuxBasis in
example {R : Type} [ExactReal R] {ρ : Role → R} {rows : List (Nat → R)}
    (hs : ValidEnv (meanProblem (moment 2)).domains ρ)
    (hr : ∀ row ∈ rows, ValidEnv (meanProblem (moment 2)).domains (rowEnv ρ row))
    (v : BlockFacts (meanProblem (moment 2)) ρ rows) :
    varianceRepair.eval ρ = blockSum ρ rows (moment 2).atNew := planAux_refines variance_plan hs hr v

-- The unchanged (possibly zero) invariant scale must not become a divisor.
#guard solved (meanProblem (mul (.var (.inv 0)) (moment 2)))
#guard solved (meanProblem (add (sub (.powi (x 0) 2) (mul (.lit 1 1) (mul (x 0) (s 0)))) (.powi (s 0) 2)))
#guard (planAux { meanProblem (moment 2) with means := [] }).isOk == false
#guard (planAux { meanProblem (moment 2) with countExact := false }).isOk == false

private def backward := meanProblem (mul (x 1) (d 0 0))
#guard wants backward [(x 1,0,1)]
#guard solved (admits backward (x 1))
-- A raw Mean of the same dot-product weight also suffices, as does a scaled Sum.
#guard solved { backward with producers := [.mean,.mean], means := [(0,0),(1,1)] }
#guard solved (admits backward (mul (.lit 3 0) (x 1)))
#guard wants (admits backward (mul (.var (.inv 0)) (x 1))) [(x 1,0,1)]

private def covariance : RepairProblem :=
  { meanProblem (mul (d 0 0) (d 1 1)) with producers := [.mean,.mean], means := [(0,0),(1,1)] }
#guard solved covariance
private def scaledCov (den : E) : RepairProblem :=
  { covariance with producers := [.mean,.mean,.sum], source := divE covariance.source den }
#guard solved (scaledCov (add (.lit 1 0) (.powi (s 2) 2)))
#guard match planAux (scaledCov (s 2)) with | .error .domainViolation => true | _ => false

private def weighted (ds : Domains) : RepairProblem :=
  let dx := sub (x 1) (divE (s 1) (s 0))
  let dy := sub (x 2) (divE (s 2) (s 0))
  { consumer := .sum, producers := [.sum,.sum,.sum], source := mul (x 0) (mul dx dy),
    domains := ds, means := [], maxs := [], countExact := false,
    sums := [(0,x 0),(1,mul (x 0) (x 1)),(2,mul (x 0) (x 2))] }
#guard match planAux (weighted default) with | .error .domainViolation => true | _ => false

#guard wants (meanProblem (moment 3)) [(moment 2,2,2)]
#guard solved (admits (meanProblem (moment 3)) (moment 2))
#guard wants (meanProblem (moment 4)) [(moment 2,2,2),(moment 3,3,3)]
#guard solved (admits (admits (meanProblem (moment 4)) (moment 2)) (moment 3))

private def expDiff : E := .un .exp (d 0 0)
private def entropy : RepairProblem :=
  { meanProblem (mul expDiff (d 0 0)) with producers := [.max], means := [], maxs := [(0,0)], countExact := false }
#guard wants entropy [(expDiff,1,1)]
#guard solved (admits entropy expDiff)
-- No request for a naked max difference, even if a count is otherwise available.
#guard (planAux { entropy with source := moment 2, producers := [.max,.mean], countExact := true }).isOk == false

private def linearHead (stdInv : E) : E := mul (add (mul (x 1) (mul (d 0 0) stdInv)) (x 2)) (x 3)

private def lnLinear (ds : Domains) : RepairProblem :=
  let stdInv := RawExpr.un .rsqrt (add (divE (s 1) (.var (.inv 0))) (.var (.inv 1)))
  { admits (meanProblem (linearHead stdInv)) (moment 2) with domains := ds }

private def v := mul (x 1) (x 3)
private def bias := mul (x 2) (x 3)
#guard match planAux (lnLinear default) with | .error .domainViolation => true | _ => false

/-- The exact signed Rust fixtures (positive W; positive K and epsilon, nonnegative M2). -/
def signedRegressions (weightFacts lnFacts : Domains) : Bool :=
  solved (weighted weightFacts) && wants (lnLinear lnFacts) [(v,0,2),(bias,0,2)] &&
    solved (admits (admits (lnLinear lnFacts) v) bias)

-- The frontend divides by sqrt. Check both cases through the public solver, including
-- a positive epsilon with no machine magnitude floor.
private def lnDiv (epsNormal : Bool) : RepairProblem :=
  let pos : DomainFacts := { nonNegative := true, mathPositive := true, fpNonZero := true }
  let std := RawExpr.un .sqrt (add (divE (s 1) (.var (.inv 0))) (.var (.inv 1)))
  let p := lnLinear [(.inv 0,pos),(.inv 1,{pos with fpNonZero := epsNormal}),
                     (.old 1,{ nonNegative := true }),(.new 1,{ nonNegative := true })]
  admits (admits {p with source := mul (add (mul (divE (d 0 0) std) (x 1)) (x 2)) (x 3)} v) bias

#guard match solveOrPlanRepair (lnDiv true) with
  | .ok (.auxiliary _) => true | _ => false
#guard match solveOrPlanRepair (lnDiv false) with
  | .error .domainViolation => true | _ => false

-- Also exercise the changed scale without any role sign assumptions.
private def positiveHead : RepairProblem :=
  { lnLinear default with source := linearHead (.un .rsqrt (add (.lit 1 0) (.powi (s 1) 2))) }
#guard wants positiveHead [(v,0,2),(bias,0,2)]
#guard solved (admits (admits positiveHead v) bias)

-- State-free nonpolynomial features can be supplied, but a state-dependent opaque operation
-- cannot be treated as an invariant atom. Equal leading bidegrees do not pick an arbitrary pivot.
private def box : E := .un (.opaque 7) (x 1)
#guard wants (meanProblem (mul box (d 0 0))) [(box,0,1)]
#guard (planAux (meanProblem (.un (.opaque 7) (d 0 0)))).isOk == false
#guard (planAux { covariance with source := add (moment 2) (.powi (d 1 1) 2) }).isOk == false
#guard (planAux (meanProblem (.powi (d 0 0) 9))).isOk == false
#guard (planAux (meanProblem (.powi (moment 8) 8))).isOk == false
#guard (planAux { backward with source := .var (.new 0) }).isOk == false
#guard (planAux { backward with consumer := .prod }).isOk == false
#guard match planAux (meanProblem (add (moment 2) (mul (.lit 0 0) (divE (x 0) (s 0))))) with
  | .error .domainViolation => true | _ => false

-- The moving max can exclude a previously retained row. The old sum alone
-- does not reveal how much mass to remove for either tie convention.
private def thresholdProblem (op : Binary) : RepairProblem :=
  let cutoff := add (s 0) (.var (.inv 0))
  { entropy with source := .select (.bin op cutoff (x 0)) expDiff (.lit 0 0) }
#guard [Binary.lt, Binary.le].all fun op =>
  !(solveScalar (thresholdProblem op)).isOk && !(planAux (thresholdProblem op)).isOk

-- A predicate whose entire subtree depends only on the row can still be carried
-- verbatim while a separate exponential weight is repaired.
#guard [Binary.lt, Binary.le].all fun op =>
  let feature := RawExpr.select (.bin op (x 0) (x 1)) (x 2) (.lit 0 0)
  (solveScalar { entropy with source := mul (.un .exp (d 0 0)) feature }).isOk

-- Supply candidate values directly to the verifier.
private def cubic := meanProblem (moment 3)
private def quadratic : AuxReq := ⟨moment 2,2,2⟩
#guard (verifyAux cubic (.needs [quadratic])).isOk
#guard !(verifyAux cubic (.needs [{quadratic with centeredDeg := 1}])).isOk
#guard !(verifyAux cubic (.needs [quadratic,quadratic])).isOk
#guard !(verifyAux entropy (.needs [⟨d 0 0,1,1⟩])).isOk
#guard !(verifyAux cubic (.needs [⟨mul (x 0) (.var (.new 0)),0,1⟩])).isOk

-- Even an algebraically zero source must have valid producer references.
#guard match verifyAux (meanProblem (mul (s 9) (.lit 0 0))) (.solved {}) with
  | .error .invalidProblem => true | _ => false

-- A zero coefficient cannot introduce an undeclared block statistic into a certificate.
#guard match verifyAux (meanProblem (moment 2)) (.solved {varianceCandidate with
    pieces := (.lit 0 0, .sum 0 (x 0)) :: varianceCandidate.pieces}) with
  | .error .impureRepairCandidate => true | _ => false

end NeptuneCAS.AuxBasisTests
