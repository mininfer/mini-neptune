import Define.Syntax

/-! Generate local numerical guard tags from the actual source and repair syntax. -/

namespace NeptuneCAS
namespace Guard

/-- Use normalized dyadics on the admission path. A large exponent is not a
request to materialize a numerator or denominator with that many bits. -/
def litCoeff (m e : Int) := _root_.Dyadic.ofIntWithPrec m (-e)

def literal? : RawExpr → Option _root_.Dyadic
  | .lit m e => some (litCoeff m e)
  | _ => none

/-- Only literal scaling and negation of the requested *same role* are transparent. -/
def coefficient? (r : Role) : RawExpr → Option _root_.Dyadic
  | .var s => if r = s then some 1 else none
  | .un .neg a => (coefficient? r a).map (- ·)
  | .bin .mul a b =>
    match literal? a with
    | some k => (coefficient? r b).map (k * ·)
    | none => (literal? b).bind (fun k => (coefficient? r a).map (· * k))
  | _ => none

def cancels (sub : Bool) (r s : Role) (a b : RawExpr) : Bool :=
  match coefficient? r a, coefficient? s b with
  | some c, some d => decide (c ≠ 0) && (if sub then decide (c = d) else decide (c = -d))
  | _, _ => false

def opposite (sub : Bool) (i : Nat) (a b : RawExpr) : Bool :=
  cancels sub (.old i) (.new i) a b || cancels sub (.new i) (.old i) a b

/-- Some scalar repairs emit `inv[k]*old - inv[k]*new`, not `inv[k]*(old-new)`.
Keep the invariant binding itself, rather than substituting a sampled coefficient. -/
def splitInv : RawExpr → Option (Nat × RawExpr)
  | .bin .mul (.var (.inv k)) a | .bin .mul a (.var (.inv k)) => some (k, a)
  | _ => none

def matched (sub : Bool) (i : Nat) (a b : RawExpr) : Bool :=
  opposite sub i a b || match splitInv a, splitInv b with
    | some (k, x), some (j, y) => decide (k = j) && opposite sub i x y
    | _, _ => false

/-- Prefer explicit `sub`; also recognize a binary sum of exactly opposite scaled roles. -/
def difference (i : Nat) : RawExpr → Bool
  | .bin .sub a b => matched true i a b
  | .bin .add a b => matched false i a b
  | _ => false

def anyNode (test : RawExpr → Bool) (e : RawExpr) : Bool := test e || match e with
  | .var _ | .lit .. => false
  | .un _ a | .powi a _ => anyNode test a
  | .bin _ a b => anyNode test a || anyNode test b
  | .select c t f => anyNode test c || anyNode test t || anyNode test f

def mentions (r : Role) : RawExpr → Bool := anyNode fun
  | .var s => decide (r = s)
  | _ => false

def stateIn (i : Nat) (e : RawExpr) := mentions (.old i) e || mentions (.new i) e

def isExp : RawExpr → Bool | .un .exp _ => true | _ => false
private def isZeroLit : RawExpr → Bool | .lit 0 _ => true | _ => false

/-- Only mask a complete exponential summand (possibly weighted or selected
against zero). Merely finding an exp underneath e.g. `1 + exp(...)` is not enough. -/
def emptySummand (i : Nat) : RawExpr → Bool
  | .un .exp a => mentions (.old i) a
  | .bin .mul a b => emptySummand i a || emptySummand i b
  | .select _ t f => (emptySummand i t && (isZeroLit f || emptySummand i f)) ||
                       (isZeroLit t && emptySummand i f)
  | _ => false

def expPartner (i : Nat) : RawExpr → RawExpr → Bool
  | .un .exp arg, other => !isExp other && stateIn i arg && stateIn i other
  | _, _ => false

/-- The triggering exp and its non-exp partner must mention the same Max
producer in this product. An exp elsewhere in the tree cannot trigger it. -/
def expProduct (i : Nat) : RawExpr → Bool
  | .bin .mul a b => expPartner i a b || expPartner i b a
  | _ => false

def needsDiff (p : RepairProblem) (repair : RawExpr) (i : Nat) : Bool :=
  (p.producers[i]? == some .max || p.producers[i]? == some .min) && anyNode (difference i) repair

def needsElem (p : RepairProblem) (repair : RawExpr) (i : Nat) : Bool :=
  p.consumer == .sum && p.producers[i]? == some .max && needsDiff p repair i && emptySummand i p.source

def needsProduct (p : RepairProblem) (repair : RawExpr) (i : Nat) : Bool :=
  p.consumer == .sum && p.producers[i]? == some .max &&
    (anyNode (expProduct i) p.source || anyNode (expProduct i) repair)

def stateTags (p : RepairProblem) (repair : RawExpr) (i : Nat) : List GuardKind :=
  (if needsDiff p repair i then [.zeroDiff i] else []) ++
  (if needsElem p repair i then [.zeroElem i] else [])

end Guard

/-- Deterministic producer order; the unindexed product tag is emitted at most once. -/
def guards (p : RepairProblem) (repair : RawExpr) : List GuardKind :=
  let ids := List.range p.producers.length
  ids.flatMap (Guard.stateTags p repair) ++
    (if ids.any (Guard.needsProduct p repair) then [.zeroExpProducts] else [])

end NeptuneCAS
