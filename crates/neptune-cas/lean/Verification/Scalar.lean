import Define.Scalar
import Define.DomainPos
import Define.RatTransRing

/-! Admit a scalar recipe only after checking its substituted expression against the
original source. -/
namespace NeptuneCAS
namespace Scalar

private def sourceRole (n : Nat) : Role → Bool
  | .old i => i < n
  | .elem _ | .inv _ => true
  | _ => false

/-- A coefficient is independent both of the row and of the current accumulator. -/
def paramRole (n : Nat) : Role → Bool
  | .old i | .new i => i < n
  | .inv _ => true
  | _ => false

def Recipe.pureParams {k} (q : Recipe k) (n : Nat) : Bool :=
  match q with
  | .sumScale s => s.allRoles (paramRole n)
  | .prodId => true
  | .maxAffine s b | .minAffine s b => s.allRoles (paramRole n) && b.allRoles (paramRole n)

def Recipe.orderOK {k} (q : Recipe k) (ctx : Domains) : Bool :=
  match q with
  | .maxAffine s _ | .minAffine s _ => positive ctx s
  | _ => true

/-- Budget before recursing in extraction or domain analysis. Opaque applications
are allowed as source atoms, never as executable repair instructions. -/
private def withinBudget (allowOpaque : Bool) : Nat → List RawExpr → Bool
  | _, [] => true
  | 0, _ :: _ => false
  | n + 1, e :: es =>
    match e with
    | .var _ | .lit .. => withinBudget allowOpaque n es
    | .un (.opaque _) a => allowOpaque && withinBudget allowOpaque n (a :: es)
    | .bin (.opaque _) a b => allowOpaque && withinBudget allowOpaque n (a :: b :: es)
    | .un _ a | .powi a _ => withinBudget allowOpaque n (a :: es)
    | .bin _ a b => withinBudget allowOpaque n (a :: b :: es)
    | .select c t f => withinBudget allowOpaque n (c :: t :: f :: es)

private def requireFact (b : Bool) (reason : RejectReason) : Except RejectReason (PLift (b = true)) :=
  if hb : b then .ok ⟨hb⟩ else .error reason

/-- Evidence that the original source and its new-state form passed scalar input validation. -/
structure CheckedSource (p : RepairProblem) : Type where
  budget : withinBudget true 256 [p.source] = true
  roles : (!(p.consumer == .mean || !p.source.allRoles (sourceRole p.producers.length))) = true
  dependsOnState : (!stateFree p.source) = true
  comparisons : p.source.comparisonsOK true = true
  domains : (domainOK p.domains p.source && domainOK p.domains p.source.atNew) = true

def checkSource (p : RepairProblem) : Except RejectReason (CheckedSource p) := do
  let ⟨budget⟩ ← requireFact (withinBudget true 256 [p.source]) .unsupportedExpression
  let ⟨roles⟩ ← requireFact
    (!(p.consumer == .mean || !p.source.allRoles (sourceRole p.producers.length))) .invalidProblem
  let ⟨depends⟩ ← requireFact (!stateFree p.source) .noStateDependency
  let ⟨comparisons⟩ ← requireFact (p.source.comparisonsOK true) .unsupportedExpression
  let ⟨domains⟩ ← requireFact
    (domainOK p.domains p.source && domainOK p.domains p.source.atNew) .domainViolation
  return ⟨budget, roles, depends, comparisons, domains⟩

structure CheckedRecipe (p : RepairProblem) (q : Recipe p.consumer) : Type where
  pureParams : q.pureParams p.producers.length = true
  repairDomain : domainOK p.domains (q.plug (.var .acc)) = true
  orderOK : q.orderOK p.domains = true
  replacement : ratEq p.domains (q.plug p.source) p.source.atNew = true

def checkRecipe (p : RepairProblem) (q : Recipe p.consumer) :
    Except RejectReason (CheckedRecipe p q) := do
  let h := q.plug (.var .acc)
  if !withinBudget false 256 [h] || !h.comparisonsOK false then throw .unsupportedExpression
  let ⟨hp⟩ ← requireFact (q.pureParams p.producers.length) .impureRepairCandidate
  let ⟨hd⟩ ← requireFact (domainOK p.domains h) .domainViolation
  let ⟨ho⟩ ← requireFact (q.orderOK p.domains) .domainViolation
  let ⟨hr⟩ ← requireFact (ratEq p.domains (q.plug p.source) p.source.atNew) .homomorphismCheckFailed
  return ⟨hp, hd, ho, hr⟩

end Scalar

/-- Check a submitted recipe against its validated source. -/
def verifyScalar (p : RepairProblem) (_sourceOK : Scalar.CheckedSource p) (q : Scalar.Recipe p.consumer) :
    Except RejectReason RawExpr :=
  (Scalar.checkRecipe p q).map fun _ => q.plug (.var .acc)

end NeptuneCAS
