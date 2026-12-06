import Define.RatTransRing
import Define.AuxBasis

/-! Source degree in the old block's coordinates. Expand the actual expression and check
its reconstruction before using its leading degree in a recursive request. The draft
generator uses these same coordinates when constructing residual terms. -/

namespace NeptuneCAS.AuxBasis
namespace Basis

abbrev E := RawExpr
def zero : E := .lit 0 0
def one : E := .lit 1 0
def elem (q : Nat) : E := .var (.elem q)
def old (i : Nat) : E := .var (.old i)

-- The native emitter expects odd mantissas (with a unique zero).
private def literal (m e : Int) : E := match _root_.Dyadic.ofIntWithPrec m (-e) with
  | .zero => zero
  | .ofOdd n prec _ => .lit n (-prec)

def neg : E → E
  | .lit m e => literal (-m) e
  | .un .neg a => a
  | a => .un .neg a

def add (a b : E) : E :=
  if a == zero then b else if b == zero then a else
  match a, b with
  | .lit m e, .lit n f => if e == f then literal (m+n) e else .bin .add a b
  | _, .un .neg d => if a == d then zero else .bin .sub a d
  | .un .neg c, _ => if c == b then zero else .bin .sub b c
  | _, _ => .bin .add a b

def mul (a b : E) : E :=
  if a == zero || b == zero then zero else if a == one then b else if b == one then a else
  match a, b with
  | .lit m e, .lit n f => literal (m*n) (e+f)
  | _, _ => .bin .mul a b

def divide (a b : E) : E :=
  if b == one then a else
  match a, b with
  -- Emit oldStd / newStd for a ratio of inverse scales. Introducing an intermediate
  -- reciprocal as the divisor would need an additional machine nonzero premise.
  | .bin .div (.lit 1 0) x, .bin .div (.lit 1 0) y => .bin .div y x
  | _, _ => .bin .div a b

def eqC (ctx : Domains) (a b : E) : Bool := a == b || ratEq ctx a b
def fits : Nat → List E → Bool
  | _, [] => true
  | 0, _ :: _ => false
  | n+1, e :: es => match e with
    | .var _ => fits n es
    | .lit m k => m.natAbs < 2^256 && k.natAbs ≤ 2048 && fits n es
    | .un _ a => fits n (a :: es)
    | .powi a k => k.natAbs ≤ 64 && fits n (a :: es)
    | .bin _ a b => fits n (a :: b :: es)
    | .select c t f => fits n (c :: t :: f :: es)

private def samples : E → List Nat
  | .var (.elem q) => [q]
  | .var _ | .lit .. => []
  | .un _ a | .powi a _ => samples a
  | .bin _ a b => samples a ++ samples b
  | .select c t f => samples c ++ samples t ++ samples f

private def uses (e : E) (i : Nat) : Bool := !e.allRoles (· != .old i)
def noElem : Role → Bool | .elem _ => false | _ => true

def sourceRole (n : Nat) : Role → Bool
  | .old i => i < n
  | .elem _ | .inv _ => true
  | _ => false

def kind (p : RepairProblem) (i : Nat) (k : Reducer) : Bool :=
  p.producers[i]? == some k

def usableSum (p : RepairProblem) (i : Nat) (e : E) : Bool :=
  kind p i .sum && e.allRoles (sourceRole p.producers.length) && domainOK p.domains e

inductive Center where
  | mean (i q : Nat)
  | weighted (wi xi w q : Nat) (wTerm wxTerm : E)
  | max (i q : Nat)
  deriving BEq

private def Center.sample : Center → Nat
  | .mean _ q | .weighted _ _ _ q .. | .max _ q => q

private def Center.value : Center → E
  | .mean i _ | .max i _ => old i
  | .weighted wi xi .. => .bin .div (old xi) (old wi)

private def Center.diff (a : Center) : E := .bin .sub (elem a.sample) a.value

def anchors (p : RepairProblem) : List Center := Id.run do
  let mut as : List Center := []
  for (i,q) in p.means do
    if kind p i .mean && uses p.source i && !as.any (·.sample == q) then
      as := .mean i q :: as
  let active := p.sums.filter fun (i,t) => uses p.source i && usableSum p i t
  for (wi,wTerm) in active do
    if !nonZero p.domains (old wi) then continue
    let some w := (samples wTerm).eraseDups.find? (fun q => eqC p.domains wTerm (elem q)) | continue
    for (xi,wxTerm) in active do
      if wi == xi then continue
      let some q := (samples wxTerm).eraseDups.find? (fun q => q != w && !as.any (·.sample == q) &&
        eqC p.domains wxTerm (mul (elem w) (elem q))) | continue
      as := .weighted wi xi w q wTerm wxTerm :: as
  for (i,q) in p.maxs do
    if kind p i .max && uses p.source i && !as.any (·.sample == q) then
      as := .max i q :: as
  return as

inductive Atom where
  | raw (e : E)
  | delta (a : Center)
  | maxExp (i q : Nat)
  deriving BEq

private def Atom.expr : Atom → E
  | .raw e => e
  | .delta a => a.diff
  | .maxExp i q => .un .exp (Center.max i q).diff

abbrev Key := List Atom
abbrev Poly := List (Key × E)
abbrev Search := Except RejectReason

def degree (m : Key) : Nat × Nat :=
  (m.countP (fun | .raw _ => false | _ => true), m.length)

-- In addition to the power bound, cap intermediate products, degree, terms and coefficient ASTs.
-- Nested powers and products of many disjoint binomials must not circumvent the expansion budget.
private def maxDegree := 32
def degreeCode (d : Nat × Nat) : Nat := (maxDegree + 1) * d.1 + d.2
private def tooLarge {α : Type} : Search α := .error .nonSeparableExpression

def sameKey (a b : Key) : Bool := a.isPerm b

private def insert (ctx : Domains) (p : Poly) (m : Key) (c : E) : Search Poly := do
  if m.length > maxDegree || !fits 1024 [c] then return ← tooLarge
  if eqC ctx c zero then return p
  match p.find? (fun t => sameKey t.1 m) with
  | none =>
    if p.length ≥ 96 then return ← tooLarge
    return (m,c) :: p
  | some (key,a) =>
    let rest := p.filter (fun t => !sameKey t.1 m)
    let s := if a == c then mul (.lit 1 1) a else add a c
    if !fits 1024 [s] then return ← tooLarge
    return if eqC ctx s zero then rest else (key,s) :: rest

private def scalar (ctx : Domains) (e : E) : Poly := if eqC ctx e zero then [] else [([],e)]
private def atom (a : Atom) : Poly := [([a],one)]

private def plus (ctx : Domains) (a b : Poly) : Search Poly :=
  b.foldlM (fun p t => insert ctx p t.1 t.2) a

private def times (ctx : Domains) (a b : Poly) : Search Poly := do
  if a.length * b.length > 1024 then return ← tooLarge
  a.foldlM (fun out x => b.foldlM (fun acc y =>
    insert ctx acc (x.1 ++ y.1) (mul x.2 y.2)) out) []

private def power (ctx : Domains) (p : Poly) : Nat → Search Poly
  | 0 => .ok [([],one)]
  | n+1 => do times ctx (← power ctx p n) p

private def atomPower (a : Atom) (n : Nat) : E :=
  if n == 1 then a.expr else .powi a.expr n

private def bump (a : Atom) : List (Atom × Nat) → List (Atom × Nat)
  | [] => [(a,1)]
  | (b,n)::xs => if a == b then (b,n+1)::xs else (b,n)::bump a xs

def keyExpr (m : Key) : E :=
  (m.foldl (fun xs a => bump a xs) []).foldr (fun t b => mul (atomPower t.1 t.2) b) one

/-- A max difference can be requested alongside its matching exponential. -/
def guarded (m : Key) : Bool := m.all fun
  | .delta (.max i q) => m.contains (.maxExp i q)
  | _ => true

def coefficient (p : Poly) (m : Key) : E :=
  ((p.find? (fun t => sameKey t.1 m)).map Prod.snd).getD zero

/-- `exp(k*d + rest)` in old max coordinates, with positive bounded integral multiplicities. -/
private def expPoly (ctx : Domains) (p : Poly) : Search Poly := do
  let mut key : Key := []
  for (m,c) in p do
    if m.isEmpty then continue
    let [.delta (.max i q)] := m | return ← tooLarge
    let some k := (List.range 9).find? (fun k => k != 0 && eqC ctx c (.lit (.ofNat k) 0)) | return ← tooLarge
    if key.length + k > maxDegree then return ← tooLarge
    key := key ++ List.replicate k (.maxExp i q)
  let rest := coefficient p []
  return [(key, if eqC ctx rest zero then one else .un .exp rest)]

/-- Opaque/non-polynomial point features may not conceal a state or a centered coordinate. -/
private def rawAtom (as : List Center) (e : E) : Search Poly :=
  if e.allRoles (fun | .inv _ => true | .elem q => !as.any (·.sample == q) | _ => false)
  then .ok (atom (.raw e)) else tooLarge

def expand (ctx : Domains) (as : List Center) (e : E) : Search Poly :=
  if e.allRoles noElem then .ok (scalar ctx e) else
  match e with
  | .var (.elem q) => match as.find? (·.sample == q) with
    | none => .ok (atom (.raw (elem q)))
    | some a => plus ctx (atom (.delta a)) (scalar ctx a.value)
  | .bin .add a b => do plus ctx (← expand ctx as a) (← expand ctx as b)
  | .bin .sub a b => do plus ctx (← expand ctx as a) ((← expand ctx as b).map (fun (m,c) => (m,neg c)))
  | .un .neg a => do return (← expand ctx as a).map (fun (m,c) => (m,neg c))
  | .bin .mul a b => do times ctx (← expand ctx as a) (← expand ctx as b)
  | .bin .div a b => if b.allRoles noElem then do
      times ctx (← expand ctx as a) (scalar ctx (divide one b))
    else rawAtom as e
  | .powi a (.ofNat n) => if n ≤ 8 then do power ctx (← expand ctx as a) n else rawAtom as e
  | .un .exp a => match rawAtom as e with
    | .ok p => .ok p
    | .error _ => do expPoly ctx (← expand ctx as a)
  | _ => rawAtom as e

def leading (p : Poly) : Option (Key × E) := do
  let top := p.foldl (fun n t => max n (degreeCode (degree t.1))) 0
  let [t] := p.filter (fun t => degreeCode (degree t.1) == top) | none
  if t.1.isEmpty then none else some t

def withinBudget (p : RepairProblem) : Bool :=
  fits 256 [p.source] && p.producers.length ≤ 64 && p.means.length + p.maxs.length ≤ 64 &&
  p.sums.length ≤ 64 && p.sums.all (fun t => fits 256 [t.2])

end Basis

open Basis

structure Expansion (p : RepairProblem) where
  body : RawExpr
  leadingDegree : Nat × Nat
  checked : ratEq p.domains p.source body = true

/-- Reconstruct in the original roles. Even a `needs` result measures only expansions whose
polynomial interpretation checks against the actual expression, in both parent and child. -/
def oldExpansion (p : RepairProblem) : Option (Expansion p) := do
  guard (withinBudget p)
  let a ← (expand p.domains (anchors p) p.source).toOption
  let d := degree (← leading a).1
  let b := a.foldr (fun t z => add (mul t.2 (keyExpr t.1)) z) zero
  if h : ratEq p.domains p.source b then return ⟨b,d,h⟩ else none

/-- Formal bidegree of the unique nonconstant leading key, not a claim that its coefficient
is nonzero in every environment. State-free requests are measured too. -/
def sourceDegree (p : RepairProblem) : Option (Nat × Nat) := (oldExpansion p).map (·.leadingDegree)

def sourceRank (p : RepairProblem) : Nat := ((sourceDegree p).map degreeCode).getD 0

end NeptuneCAS.AuxBasis
