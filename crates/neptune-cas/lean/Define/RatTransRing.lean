import Define.DomainPos
import Init.Grind.Ring.CommSolver

/-!
# Bounded rational-polynomial comparison

Both sides share a table of structural atoms. Arithmetic is reflected into a
pair of integer polynomials; division, reciprocals and negative powers require
nonzero evidence before their denominators can be cleared. Within `exp` only
addition, subtraction, negation, literal zero and small natural multiples are
split. Other functions
need no algebraic or injectivity assumptions: their entire applications are
atoms. `false` is inconclusive, including when a resource bound is exceeded.
-/

namespace NeptuneCAS
namespace RatTransRing

abbrev Expr := Lean.Grind.CommRing.Expr

/-! Cross multiplication can duplicate denominator subtrees, and a tiny power can
stand for a huge expanded polynomial. Cache bounds *as the DAG is built*, not
by traversing its unfolding. No call to `toPoly` occurs before the final check.
`terms` counts terms before collection; `weight` bounds both monomial degree
and the log size of the sum of absolute coefficients (including constants). -/
private def termLimit := 256
private def workLimit := 8192
private def weightLimit := 8192

structure Piece where
  expr : Expr
  work : Nat
  terms : Nat
  weight : Nat

private def Piece.small (p : Piece) : Bool :=
  p.work ≤ workLimit && p.terms ≤ termLimit && p.weight ≤ weightLimit

private def Piece.coeff (k : Int) : Piece := ⟨.intCast k, 1, 1, k.natAbs.log2 + 1⟩
def Piece.var (i : Nat) : Piece := ⟨.var i, 1, 1, 1⟩
def Piece.one := Piece.coeff 1
private def Piece.neg (a : Piece) : Piece := { a with expr := .neg a.expr, work := a.work + 1 }
private def Piece.sum (op : Expr → Expr → Expr) (a b : Piece) : Piece :=
  ⟨op a.expr b.expr, a.work + b.work + 1, min (termLimit + 1) (a.terms + b.terms),
   max a.weight b.weight + 1⟩

def isOne : Expr → Bool
  | .intCast k => k == 1
  | _ => false

def Piece.mul (a b : Piece) : Piece :=
  if isOne a.expr then b else if isOne b.expr then a else
    ⟨.mul a.expr b.expr, a.work + b.work + 1, min (termLimit + 1) (a.terms * b.terms),
     a.weight + b.weight⟩

def Piece.pow (a : Piece) (n : Nat) : Piece :=
  if n == 0 then .one else if n == 1 || isOne a.expr then a else
    -- 2^9 already exceeds termLimit. Never exponentiate an unbounded estimate.
    let terms := if a.terms == 1 then 1 else if n > 8 then termLimit + 1
                 else min (termLimit + 1) (a.terms ^ n)
    ⟨.pow a.expr n, a.work + n + 1, terms, a.weight * n⟩

structure Frac where
  num : Piece
  den : Piece

def Frac.ofPiece (p : Piece) : Frac := ⟨p, .one⟩
def Frac.neg (a : Frac) : Frac := ⟨a.num.neg, a.den⟩
def Frac.sum (op : Expr → Expr → Expr) (a b : Frac) : Frac :=
  ⟨(a.num.mul b.den).sum op (b.num.mul a.den), a.den.mul b.den⟩
def Frac.mul (a b : Frac) : Frac := ⟨a.num.mul b.num, a.den.mul b.den⟩
def Frac.inv (a : Frac) : Frac := ⟨a.den, a.num⟩
def Frac.pow (a : Frac) (n : Nat) : Frac := ⟨a.num.pow n, a.den.pow n⟩

def compareFrac (a b : Frac) : Bool :=
  let l := a.num.mul b.den
  let r := b.num.mul a.den
  l.small && r.small && (l.expr.toPoly == r.expr.toPoly)

/-- The intermediate fragment records the side test on each inversion. A failed
side test cannot disappear through multiplication by zero or raising to zero. -/
inductive Form (α : Type) where
  | atom (a : α)
  | coeff (k : Int)
  | neg (a : Form α)
  | add (a b : Form α)
  | sub (a b : Form α)
  | mul (a b : Form α)
  | inv (ok : Bool) (a : Form α)
  | pow (a : Form α) (n : Nat)

private def Form.collect [DecidableEq α] : Form α → List α → List α
  | .atom a, acc => if a ∈ acc then acc else a :: acc
  | .coeff _, acc => acc
  | .neg a, acc | .inv _ a, acc | .pow a _, acc => a.collect acc
  | .add a b, acc | .sub a b, acc | .mul a b, acc => a.collect (b.collect acc)

private def lift₂ (f : Frac → Frac → Frac) (a b : Option Frac) : Option Frac :=
  a.bind fun x => b.map (f x)

def reify [DecidableEq α] (atoms : List α) : Form α → Option Frac
  | .atom a => (atoms.findFinIdx? (fun b => decide (b = a))).map fun i => .ofPiece (.var i.val)
  | .coeff k => some (.ofPiece (.coeff k))
  | .neg a => (reify atoms a).map Frac.neg
  | .add a b => lift₂ (Frac.sum .add) (reify atoms a) (reify atoms b)
  | .sub a b => lift₂ (Frac.sum .sub) (reify atoms a) (reify atoms b)
  | .mul a b => lift₂ Frac.mul (reify atoms a) (reify atoms b)
  | .inv ok a => if ok then (reify atoms a).map Frac.inv else none
  | .pow a n => (reify atoms a).map (fun p => p.pow n)

def checkForms [DecidableEq α] (seed : α) (a b : Form α) : Bool :=
  let atoms := seed :: a.collect (b.collect [])
  match reify atoms a, reify atoms b with
  | some p, some q => compareFrac p q
  | _, _ => false

def intPow (t : Form α) (ok : Unit → Bool) : Int → Form α
  | .ofNat n => .pow t n
  | .negSucc n => .inv (ok ()) (.pow t (n + 1))

/-- Count visits, not just depth: even a deeply shared input DAG is inspected at
most `fuel` times. This gate also precedes atom comparison and domain tests. -/
private def admissible : Nat → List RawExpr → Bool
  | _, [] => true
  | 0, _ :: _ => false
  | fuel + 1, t :: ts =>
    match t with
    | .var _ => admissible fuel ts
    | .lit m e => m.natAbs < 2^256 && e.natAbs ≤ 2048 && admissible fuel ts
    | .un _ a => admissible fuel (a :: ts)
    | .bin _ a b => admissible fuel (a :: b :: ts)
    | .powi a k => k.natAbs ≤ 64 && admissible fuel (a :: ts)
    | .select c t f => admissible fuel (c :: t :: f :: ts)

def smallScale? : RawExpr → Option Nat
  | .lit (.ofNat n) 0 => if n ≤ 8 then some n else none
  | _ => none

def lowerExp : RawExpr → Form RawExpr
  | .lit 0 _ => .coeff 1
  | .un .neg a => .inv true (lowerExp a)
  | .bin .add a b => .mul (lowerExp a) (lowerExp b)
  | .bin .sub a b => .mul (lowerExp a) (.inv true (lowerExp b))
  | .bin .mul a b =>
    match smallScale? a with
    | some n => .pow (lowerExp b) n
    | none => match smallScale? b with
      | some n => .pow (lowerExp a) n
      | none => .atom (.un .exp (.bin .mul a b))
  | a => .atom (.un .exp a)

def lower (ctx : Domains) : RawExpr → Form RawExpr
  | .lit m e => .mul (.coeff m) (intPow (.coeff 2) (fun _ => nonZero ctx (.lit 2 0)) e)
  | .un .neg a => .neg (lower ctx a)
  | .un .recip a => .inv (nonZero ctx a) (lower ctx a)
  | .un .exp a => lowerExp a
  | .bin .add a b => .add (lower ctx a) (lower ctx b)
  | .bin .sub a b => .sub (lower ctx a) (lower ctx b)
  | .bin .mul a b => .mul (lower ctx a) (lower ctx b)
  | .bin .div a b => .mul (lower ctx a) (.inv (nonZero ctx b) (lower ctx b))
  | .powi a k => intPow (lower ctx a) (fun _ => nonZero ctx a) k
  | a => .atom a

end RatTransRing

open RatTransRing in
/-- A sufficient, not necessary, equality test. Resource budgets apply to both
inputs together, and to *each* final cross product before expansion. -/
def ratEq (ctx : Domains) (a b : RawExpr) : Bool :=
  if admissible 512 [a, b] then checkForms (.lit 0 0) (lower ctx a) (lower ctx b) else false

end NeptuneCAS
