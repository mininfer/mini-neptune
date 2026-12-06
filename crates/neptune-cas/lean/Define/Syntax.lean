import Std

/-! The problem and source-expression language shared by search and verification. -/

namespace NeptuneCAS

inductive Role where
  | old (p : Nat) | new (p : Nat) | count (p : Nat) | elem (q : Nat) | inv (i : Nat) | acc
  deriving DecidableEq, Repr, Inhabited

inductive Reducer where | sum | prod | max | min | mean
  deriving DecidableEq, Repr, Inhabited

inductive Unary where | neg | recip | sqrt | rsqrt | exp | ln | abs | «opaque» (tag : Nat)
  deriving DecidableEq, Repr
inductive Binary where | add | sub | mul | div | max | min | lt | le | «opaque» (tag : Nat)
  deriving DecidableEq, Repr

inductive RawExpr where
  | var (role : Role)
  | lit (mantissa exp2 : Int)
  | un (op : Unary) (a : RawExpr)
  | bin (op : Binary) (a b : RawExpr)
  | powi (a : RawExpr) (k : Int)
  | select (cond onTrue onFalse : RawExpr)
  deriving DecidableEq, Repr, Inhabited

structure DomainFacts where
  nonNegative : Bool := false
  mathPositive : Bool := false
  fpNonZero : Bool := false
  monotonicNonDec : Bool := false
  deriving DecidableEq, Repr, Inhabited

abbrev Domains := List (Role × DomainFacts)

structure RepairProblem where
  consumer : Reducer
  producers : List Reducer
  source : RawExpr
  domains : Domains := []
  means : List (Nat × Nat) := []
  maxs : List (Nat × Nat) := []
  sums : List (Nat × RawExpr) := []
  countExact : Bool := false
  deriving Repr, Inhabited

inductive RejectReason where
  | invalidProblem | noStateDependency | unsupportedExpression | ambiguousRoot | noSolution
  | nonSeparableExpression | impureRepairCandidate | domainViolation | homomorphismCheckFailed
  deriving DecidableEq, Repr

structure AuxReq where
  term : RawExpr
  centeredDeg : Nat
  totalDeg : Nat
  deriving DecidableEq, Repr

inductive AuxPlan where
  | solved (repair : RawExpr)
  | needs (reqs : List AuxReq)
  deriving DecidableEq, Repr

inductive GuardKind where | zeroDiff (p : Nat) | zeroElem (p : Nat) | zeroExpProducts
  deriving DecidableEq, Repr

def RawExpr.allRoles (f : Role → Bool) : RawExpr → Bool
  | .var r => f r
  | .lit .. => true
  | .un _ a | .powi a _ => a.allRoles f
  | .bin _ a b => a.allRoles f && b.allRoles f
  | .select c t e => c.allRoles f && t.allRoles f && e.allRoles f

/-- A generic repair can reuse a comparison on row inputs and invariants in the
original source. A comparison that reads the old state can change which rows
survive at the new state. There is no generic floating-point proof for that change. -/
def RawExpr.comparisonsOK (allowRowPredicate : Bool) : RawExpr → Bool
  | .var _ | .lit .. => true
  | .un _ a | .powi a _ => a.comparisonsOK allowRowPredicate
  | .bin .lt a b | .bin .le a b =>
    let rowRole : Role → Bool := fun | .elem _ | .inv _ => true | _ => false
    allowRowPredicate && a.allRoles rowRole && b.allRoles rowRole
  | .bin _ a b => a.comparisonsOK allowRowPredicate && b.comparisonsOK allowRowPredicate
  | .select c t f =>
    c.comparisonsOK allowRowPredicate && t.comparisonsOK allowRowPredicate && f.comparisonsOK allowRowPredicate

def RawExpr.subst (f : Role → RawExpr) : RawExpr → RawExpr
  | .var r => f r
  | .lit m e => .lit m e
  | .un op a => .un op (a.subst f)
  | .bin op a b => .bin op (a.subst f) (b.subst f)
  | .powi a k => .powi (a.subst f) k
  | .select c t e => .select (c.subst f) (t.subst f) (e.subst f)

def RawExpr.atNew := RawExpr.subst fun | .old p => .var (.new p) | r => .var r

inductive Plan where
  | scalar (repair : RawExpr)
  | auxiliary (repair : RawExpr)
  | needs (terms : List AuxReq)
  deriving DecidableEq, Repr

end NeptuneCAS
