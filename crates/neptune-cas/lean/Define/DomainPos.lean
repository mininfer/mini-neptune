import Define.Syntax

/-! Static sign, domain and f32 checks over the original eager expression. -/

namespace NeptuneCAS

namespace DomainPos

/-- Charge visits, not depth: a shared binary DAG cannot force its exponential unfolding
before a static query fails closed. The sign pass itself never unrolls a power. -/
private def fits : Nat → List RawExpr → Bool
  | _, [] => true
  | 0, _ :: _ => false
  | n+1, e :: es => match e with
    | .var _ | .lit .. => fits n es
    | .un _ a | .powi a _ => fits n (a :: es)
    | .bin _ a b => fits n (a :: b :: es)
    | .select c t f => fits n (c :: t :: f :: es)

private def withinBudget (e : RawExpr) := fits 4096 [e]

structure Signs where
  nn : Bool := false
  np : Bool := false
  nz : Bool := false

def Signs.pos (s : Signs) := s.nn && s.nz
def Signs.strictPos : Signs := ⟨true, false, true⟩
def Signs.neg (s : Signs) : Signs := ⟨s.np, s.nn, s.nz⟩
def Signs.sqrt (s : Signs) : Signs := ⟨s.nn, false, s.pos⟩
def Signs.add (s t : Signs) : Signs :=
  let nn := s.nn && t.nn
  let np := s.np && t.np
  ⟨nn, np, (nn || np) && (s.nz || t.nz)⟩
def Signs.mul (s t : Signs) : Signs :=
  ⟨(s.nn && t.nn) || (s.np && t.np), (s.nn && t.np) || (s.np && t.nn), s.nz && t.nz⟩
def Signs.common (s t : Signs) : Signs := ⟨s.nn && t.nn, s.np && t.np, s.nz && t.nz⟩
def Signs.pow (s : Signs) (n : Nat) : Signs :=
  if n = 0 then .strictPos else if n % 2 = 0 then ⟨true, false, s.nz⟩ else s

def signs (ctx : Domains) : RawExpr → Signs
  | .var r =>
    let d := (ctx.lookup r).getD {}
    ⟨d.nonNegative || d.mathPositive, false, d.mathPositive⟩
  | .lit m _ => ⟨decide (0 ≤ m), decide (m ≤ 0), decide (m ≠ 0)⟩
  | .un op a =>
    let s := signs ctx a
    match op with
    | .neg => s.neg
    | .recip => s
    | .sqrt | .rsqrt => s.sqrt
    | .exp => .strictPos
    | .abs => ⟨true, false, s.nz⟩
    | .ln | .opaque _ => {}
  | .bin op a b =>
    let s := signs ctx a
    let t := signs ctx b
    match op with
    | .add => s.add t
    | .sub => s.add t.neg
    | .mul => if a = b then ⟨true, false, s.nz⟩ else s.mul t
    | .div => s.mul t -- inversion preserves all three signs, even for totalized zero
    | .min | .max => s.common t
    | .lt | .le | .opaque _ => {}
  | .powi a k => (signs ctx a).pow k.natAbs
  | .select _ t f => (signs ctx t).common (signs ctx f)

end DomainPos
open DomainPos

/-- Sufficient real facts about the total denotation, not eager domain checks. -/
def nonZero (ctx : Domains) (e : RawExpr) : Bool := withinBudget e && (signs ctx e).nz
def positive (ctx : Domains) (e : RawExpr) : Bool := withinBudget e && (signs ctx e).pos
def nonNegative (ctx : Domains) (e : RawExpr) : Bool := withinBudget e && (signs ctx e).nn

/-- A negative power retains its magnitude: a device may divide by the *powered*
operand, not just by the base. Mathematically both need the same nonzero base. -/
inductive DomainNeed where
  | nonzero | nonnegative | positive | negPower (magnitude : Nat)
  deriving DecidableEq, Repr

abbrev DomainObligation := DomainNeed × RawExpr

namespace DomainPos

def unaryNeed : Unary → Option DomainNeed
  | .recip => some .nonzero
  | .sqrt => some .nonnegative
  | .rsqrt | .ln => some .positive
  | _ => none

def binaryNeed : Binary → Option DomainNeed
  | .div => some .nonzero
  | _ => none

def powerNeed : Int → Option DomainNeed
  | .negSucc n => some (.negPower (n+1))
  | .ofNat _ => none

def emit (need : Option DomainNeed) (e : RawExpr) (rest : List DomainObligation) :=
  match need with
  | some q => (q, e) :: rest
  | none => rest

/-- Postorder difference-list traversal: no simplification, deduplication or branch pruning. -/
def collectInto : RawExpr → List DomainObligation → List DomainObligation
  | .lit .., rest | .var _, rest => rest
  | .un op a, rest => collectInto a (emit (unaryNeed op) a rest)
  | .powi a k, rest => collectInto a (emit (powerNeed k) a rest)
  | .bin op a b, rest => collectInto a (collectInto b (emit (binaryNeed op) b rest))
  | .select c t f, rest => collectInto c (collectInto t (collectInto f rest))

def realCheck (ctx : Domains) (q : DomainObligation) : Bool :=
  let s := signs ctx q.2
  match q.1 with
  | .nonnegative => s.nn
  | .positive => s.pos
  | .nonzero | .negPower _ => s.nz

end DomainPos

/-- Collect all primitive domain obligations from the original tree. `none` means the
visit budget was exceeded, never an empty set of obligations. -/
def collectDomains (e : RawExpr) : Option (List DomainObligation) :=
  if withinBudget e then some (collectInto e []) else none

def domainOK (ctx : Domains) (e : RawExpr) : Bool :=
  (collectDomains e).any (·.all (realCheck ctx))

end NeptuneCAS
