import Std
import Init.Grind.Ordered.Field

/-! One input graph, one nonempty sample tree, one output fold. An expression
reads an earlier fold's *output*, never its private state. Each phase reads
all its inputs before updating any slot. Empty partitions are skipped. -/
namespace NeptuneCAS

inductive Role where
  | elem (i : Nat)
  | inv (i : Nat)
  | producer (fold output : Nat)
  | left (slot : Nat)
  | right (slot : Nat)
  | leftCount
  | rightCount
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

/-- A fixed-size state determined by the program, independent of the row count.
All slots in a phase are evaluated simultaneously. Empty blocks are skipped. -/
structure FoldPlan where
  singleton : Array RawExpr
  merge : Array RawExpr
  finish : Array RawExpr
  deriving Repr, DecidableEq, Inhabited

/-- All folds see the same ordered sample domain. References to previous
outputs form a DAG. The last array describes the requested scalar epilogue. -/
structure FoldProblem where
  folds : Array FoldPlan
  outputs : Array RawExpr
  domains : Domains := []
  deriving Repr, DecidableEq, Inhabited

inductive RejectReason where
  | invalidProblem | unsupportedExpression | nonSeparableExpression
  | domainViolation | homomorphismCheckFailed
  deriving DecidableEq, Repr

def RawExpr.allRoles (f : Role → Bool) : RawExpr → Bool
  | .var r => f r
  | .lit .. => true
  | .un _ a | .powi a _ => a.allRoles f
  | .bin _ a b => a.allRoles f && b.allRoles f
  | .select c t e => c.allRoles f && t.allRoles f && e.allRoles f

def RawExpr.subst (f : Role → RawExpr) : RawExpr → RawExpr
  | .var r => f r
  | .lit m e => .lit m e
  | .un op a => .un op (a.subst f)
  | .bin op a b => .bin op (a.subst f) (b.subst f)
  | .powi a k => .powi (a.subst f) k
  | .select c t e => .select (c.subst f) (t.subst f) (e.subst f)

open Lean.Grind
attribute [local instance] Ring.intCast Semiring.natCast

class ExactReal (R : Type) extends Field R, LE R, LT R where
  [linearOrder : Std.IsLinearOrder R]
  [lawfulLT : Std.LawfulOrderLT R]
  [orderedRing : OrderedRing R]
  [decLE : DecidableLE R]
  [decEq : DecidableEq R]
  exp : R → R
  exp_zero : exp 0 = 1
  exp_add (x y : R) : exp (x + y) = exp x * exp y
  exp_pos (x : R) : 0 < exp x
  sqrt : R → R
  sqrt_nonneg (x : R) : 0 ≤ x → 0 ≤ sqrt x
  sqrt_pos (x : R) : 0 < x → 0 < sqrt x
  sqrt_sq_of_nonneg (x : R) : 0 ≤ x → sqrt x * sqrt x = x
  ln : R → R
  opaque₁ : Nat → R → R
  opaque₂ : Nat → R → R → R

attribute [instance_reducible] ExactReal.decLE ExactReal.decEq
attribute [instance] ExactReal.linearOrder ExactReal.lawfulLT ExactReal.orderedRing
  ExactReal.decLE ExactReal.decEq

/-- Exact finite machine literal; the integer exponent is not a floating exponent. -/
def Dyadic.value {R : Type} [Field R] (m e : Int) : R := (m : R) * (2 : R) ^ e

def Unary.apply [ExactReal R] : Unary → R → R
  | .neg, a => -a
  | .recip, a => a⁻¹
  | .sqrt, a => ExactReal.sqrt a
  | .rsqrt, a => (ExactReal.sqrt a)⁻¹
  | .exp, a => ExactReal.exp a
  | .ln, a => ExactReal.ln a
  | .abs, a => if 0 ≤ a then a else -a
  | .opaque tag, a => ExactReal.opaque₁ tag a

def Binary.apply [ExactReal R] : Binary → R → R → R
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .mul, a, b => a * b
  | .div, a, b => a / b
  | .max, a, b => if a ≤ b then b else a
  | .min, a, b => if a ≤ b then a else b
  | .lt, a, b =>
    letI : DecidableLT R := Std.FactoryInstances.decidableLTOfLE
    if a < b then 1 else 0
  | .le, a, b => if a ≤ b then 1 else 0
  | .opaque tag, a, b => ExactReal.opaque₂ tag a b

def RawExpr.eval [ExactReal R] (ρ : Role → R) : RawExpr → R
  | .var r => ρ r
  | .lit m e => Dyadic.value m e
  | .un op a => op.apply (a.eval ρ)
  | .bin op a b => op.apply (a.eval ρ) (b.eval ρ)
  | .powi a k => a.eval ρ ^ k
  | .select c t f => if c.eval ρ = 0 then f.eval ρ else t.eval ρ

/-- A domain claim is an assumption about a row or an invariant. Machine
range evidence is checked separately from this exact-arithmetic model. -/
def ValidEnv [ExactReal R] (ctx : Domains) (ρ : Role → R) : Prop :=
  ∀ r d, ctx.lookup r = some d →
    (d.nonNegative = true → 0 ≤ ρ r) ∧ (d.mathPositive = true → 0 < ρ r)

namespace Graph

inductive Tree (R : Type) where
  | leaf (row : Nat → R)
  | join (a b : Tree R)

def Tree.rows : Tree R → List (Nat → R)
  | .leaf x => [x]
  | .join a b => a.rows ++ b.rows

def Tree.size : Tree R → Nat
  | .leaf _ => 1
  | .join a b => a.size + b.size

variable {R : Type} [ExactReal R]

def row (ρ : Role → R) (x : Nat → R) : Role → R
  | .elem i => x i
  | q => ρ q

def Tree.valid (ds : Domains) (ρ : Role → R) : Tree R → Prop
  | .leaf x => ValidEnv ds (row ρ x)
  | .join a b => a.valid ds ρ ∧ b.valid ds ρ

/-- A well-scoped expression cannot observe the default for an absent slot. -/
def inputs (ρ : Role → R) (a b : List R) (n m : Nat) : Role → R
  | .left i => a[i]?.getD 0
  | .right i => b[i]?.getD 0
  | .leftCount => n
  | .rightCount => m
  | .elem _ => 0
  | q => ρ q

def evalVector (ρ : Role → R) (es : Array RawExpr) := es.toList.map (·.eval ρ)

def reduce (f : FoldPlan) (ρ : Role → R) : Tree R → List R
  | .leaf x => evalVector (row ρ x) f.singleton
  | .join a b =>
    let env := inputs ρ (reduce f ρ a) (reduce f ρ b) a.size b.size
    evalVector env f.merge

def evalPlan (f : FoldPlan) (ρ : Role → R) (xs : Tree R) : List R :=
  evalVector (inputs ρ (reduce f ρ xs) [] xs.size 0) f.finish

def outputsEnv (ρ : Role → R) (out : List (List R)) : Role → R
  | .producer i j => (out[i]?.bind (·[j]?)).getD 0
  | q => ρ q

def evalProblem (p : FoldProblem) (ρ : Role → R) (xs : Tree R) : List R :=
  let out := p.folds.toList.foldl (fun prev f =>
    prev ++ [evalPlan f (outputsEnv ρ prev) xs]) []
  evalVector (outputsEnv ρ out) p.outputs

end Graph

/-- Fusion preserves every requested output for every legal partition. -/
def Equivalent (p : FoldProblem) (f : FoldPlan) : Prop :=
  ∀ {R : Type} [ExactReal R] (ρ : Role → R) (xs : Graph.Tree R),
    xs.valid p.domains ρ → Graph.evalPlan f ρ xs = Graph.evalProblem p ρ xs

/-- Only finished outputs of earlier folds may be referenced. The array
records their output arities. A standalone fold has no such bindings. -/
def Graph.stageRole (prev : Array Nat) (width : Nat) (row left right : Bool) : Role → Bool
  | .inv _ => true
  | .elem _ => row
  | .left i => left && i < width
  | .right i => right && i < width
  | .leftCount => left
  | .rightCount => right
  | .producer p i => i < prev[p]?.getD 0

/-- All three phases are self-contained and read only available inputs.
In particular there are no producer references or out-of-range state slots. -/
def Closed (f : FoldPlan) : Prop :=
  let n := f.singleton.size
  0 < n ∧ f.merge.size = n ∧ 0 < f.finish.size ∧
    f.singleton.all (·.allRoles (Graph.stageRole #[] n true false false)) = true ∧
    f.merge.all (·.allRoles (Graph.stageRole #[] n false true true)) = true ∧
    f.finish.all (·.allRoles (Graph.stageRole #[] n false true false)) = true

/-- Combine arbitrary states of two nonempty blocks. Their counts add. -/
def Graph.combine [ExactReal R] (f : FoldPlan) (ρ : Role → R)
    (a b : List R) (j k : Nat) : List R :=
  Graph.evalVector (Graph.inputs ρ a b j k) f.merge

def Associative (f : FoldPlan) : Prop :=
  ∀ {R : Type} [ExactReal R] (ρ : Role → R) (a b c : List R) (i j k : Nat),
    i ≠ 0 → j ≠ 0 → k ≠ 0 →
    Graph.combine f ρ (Graph.combine f ρ a b i j) c (i+j) k =
    Graph.combine f ρ a (Graph.combine f ρ b c j k) i (j+k)

def Commutative (f : FoldPlan) : Prop :=
  ∀ {R : Type} [ExactReal R] (ρ : Role → R) (a b : List R) (i j : Nat),
    i ≠ 0 → j ≠ 0 → Graph.combine f ρ a b i j = Graph.combine f ρ b a j i

/-- Only the plan is computational data. Each proof is about this exact
plan, and the output equality is indexed by the original problem. -/
structure Solution (p : FoldProblem) where
  plan : FoldPlan
  closed : Closed plan
  equivalent : Equivalent p plan
  associative : Associative plan
  commutative : Commutative plan

end NeptuneCAS
