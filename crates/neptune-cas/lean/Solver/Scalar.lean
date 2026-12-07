import Solver.Polynomial

/-! Scalar factors, slot scoping, and the additive and exponential merge laws. -/

namespace NeptuneCAS.Graph

abbrev E := RawExpr
def l (i : Nat) : E := .var (.left i)
def r (i : Nat) : E := .var (.right i)
def lc : E := .var .leftCount
def rc : E := .var .rightCount
def one : E := .lit 1 0

def free (e : E) := e.allRoles fun | .producer .. => false | _ => true

def shapeOK (prev : Array Nat) (f : FoldPlan) : Bool :=
  let n := f.singleton.size
  0 < n && n ≤ 64 && f.merge.size == n && 0 < f.finish.size && f.finish.size ≤ 64 &&
    f.singleton.all (·.allRoles (stageRole prev n true false false)) &&
    f.merge.all (·.allRoles (stageRole prev n false true true)) &&
    f.finish.all (·.allRoles (stageRole prev n false true false))

theorem closed_of_shape {f : FoldPlan} (h : shapeOK #[] f) : Closed f := by
  simp only [shapeOK, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨pos,_⟩,width⟩,out⟩,_⟩,hs⟩,hm⟩,hf⟩ := h
  exact ⟨pos,width,out,hs,hm,hf⟩

def wellFormed (p : FoldProblem) : Bool := Id.run do
  if p.folds.isEmpty || p.folds.size > 64 || p.outputs.isEmpty || p.outputs.size > 64 ||
     p.domains.length > 64 || !(p.domains.map Prod.fst).Nodup ||
     !p.domains.all (fun (r,_) => match r with | .elem _ | .inv _ => true | _ => false) then
    return false
  let mut prev := #[]
  for f in p.folds do
    if !shapeOK prev f then return false
    prev := prev.push f.finish.size
  return p.outputs.all (·.allRoles (stageRole prev 0 false false false))

def zero : E := .lit 0 0
def add : E → E → E := .bin .add
def sub : E → E → E := .bin .sub
def mul : E → E → E := .bin .mul
def div : E → E → E := .bin .div
def square (a : E) : E := mul a a

def mirror (e : E) := e.subst fun
  | .left i => r i
  | .right i => l i
  | .leftCount => rc
  | .rightCount => lc
  | q => .var q

def allExprs (f : FoldPlan) := f.singleton ++ f.merge ++ f.finish

def positiveCount : DomainFacts := { nonNegative := true, mathPositive := true, fpNonZero := true }
def counts : Domains := [(.leftCount,positiveCount),(.rightCount,positiveCount)]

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

def arithmetic : E → Bool
  | .un (.opaque _) _ | .bin (.opaque _) _ _ | .bin .lt _ _ | .bin .le _ _ => false
  | .un _ a | .powi a _ => arithmetic a
  | .bin _ a b => arithmetic a && arithmetic b
  | .select q a b => arithmetic q && arithmetic a && arithmetic b
  | _ => true

private def facts (ds : Domains) (e : E) : DomainFacts :=
  { nonNegative := nonNegative ds e, mathPositive := positive ds e }

/-- Inductive sign invariant. A state property must hold at a leaf and
survive a simultaneous merge. Unknown signs are safe to forget. -/
private def slots (ds : Domains) (f : FoldPlan) : Domains := Id.run do
  let mut row := f.singleton.map (facts ds)
  let bindings := fun (row : Array DomainFacts) =>
    row.toList.zipIdx.flatMap fun (d,i) => [(Role.left i,d),(.right i,d)]
  for _ in [:2 * row.size + 1] do
    let ctx := bindings row ++ ds
    let next := row.zipWith (fun d e =>
      { nonNegative := d.nonNegative && nonNegative ctx e
        mathPositive := d.mathPositive && positive ctx e : DomainFacts }) f.merge
    if next == row then break
    row := next
  return bindings row

-- Input scalars retain their FP nonzero obligations. Synthesized block
-- statistics instead use their inductive signs in exact arithmetic.
private def defined (ds : Domains) (e : E) : Bool :=
  domainOK ds e && (collectDomains e).any fun obligations => obligations.all fun q =>
    !q.2.allRoles (fun | .inv _ | .elem _ | .leftCount | .rightCount => true | _ => false) ||
    DomainPos.machineCheck ds q

def domainsOK (p : FoldProblem) : Bool := Id.run do
  let mut ds := counts ++ p.domains
  for i in [:p.folds.size] do
    let f := p.folds[i]!
    if !f.singleton.all (defined ds) then return false
    let block := slots ds f ++ ds
    if !f.merge.all (defined block) || !f.finish.all (defined block) then return false
    for j in [:f.finish.size] do
      ds := (.producer i j, facts block f.finish[j]!) :: ds
  return p.outputs.all (defined ds)

def boundedPlan (f : FoldPlan) := fits 8192 (allExprs f).toList

def atSlot (es : Array E) (i : Nat) : E := es.toList[i]?.getD zero

def SlotLaws (f : FoldPlan) (e : RawExpr) : Prop :=
  (∀ {R : Type} [ExactReal R] (ρ : Role → R) (a b : List R) (i j : Nat),
    i ≠ 0 → j ≠ 0 → e.eval (inputs ρ a b i j) = e.eval (inputs ρ b a j i)) ∧
  (∀ {R : Type} [ExactReal R] (ρ : Role → R) (a b c : List R) (i j k : Nat),
    i ≠ 0 → j ≠ 0 → k ≠ 0 →
    e.eval (inputs ρ (combine f ρ a b i j) c (i+j) k) =
    e.eval (inputs ρ a (combine f ρ b c j k) i (j+k)))

def validate (p : FoldProblem) : Except RejectReason Unit := do
  if !wellFormed p then throw .invalidProblem
  if !fits 8192 ((p.folds.toList.flatMap fun f => (allExprs f).toList) ++ p.outputs.toList) then
    throw .unsupportedExpression
  if !domainsOK p then throw .domainViolation

end NeptuneCAS.Graph

/-! For a separable sum, translate both partial accumulators to the same
producer value. Differences stay inside exp so large scores are never
exponentiated separately. A proposed multiplier needs a block proof. -/
namespace NeptuneCAS.Scalar
open Polynomial

private def sub (a b : E) := if a == b then zero else add a (neg b)

private def delta (e : E) (a b : E) : Option E := do
  if independent e then return zero
  match e with
  | .bin .add x y => return add (← delta x a b) (← delta y a b)
  | .bin .sub x y => return add (← delta x a b) (← delta y b a)
  | .un .neg x => delta x b a
  | _ =>
    guard (e.allRoles noElem)
    let replace := fun t => e.subst fun | .producer .. => t | q => .var q
    return sub (replace b) (replace a)

/-- Factor out denominators which are uniform on the full input domain.
For example, two attention outputs can share their normalization sum. -/
def factor : E → E × E
  | .bin .div v d =>
    if d.allRoles noElem then (v,d) else (.bin .div v d,one)
  | .bin .mul x y =>
    let (a,b) := factor x
    let (c,d) := factor y
    (mul a c,mul b d)
  | e => (e,one)

def scale (e a b : E) : Option E := do
  if independent e then return one
  match e with
  | .un .exp x => return .un .exp (← delta x a b)
  | .un .neg x => scale x a b
  | .bin .mul x y => return mul (← scale x a b) (← scale y a b)
  | .bin .div x y => return mul (← scale x a b) (← scale y b a)
  | .bin .add x y | .bin .sub x y =>
    let sx ← scale x a b
    guard (sx == (← scale y a b))
    return sx
  | _ => none

end NeptuneCAS.Scalar

namespace NeptuneCAS.Scalar
open Graph Lean.Grind

/-- A standalone optimization with its own proof. The common coefficient
can be zero or negative. No inverse, intermediate witness or equivalence
decision procedure is required. -/
private def scaleInput (ds : Domains) (a x : RawExpr) : FoldProblem :=
  { folds := #[⟨#[.bin .mul a x],#[.bin .add (l 0) (r 0)],#[l 0]⟩]
    outputs := #[.var (.producer 0 0)]
    domains := ds }

private def scalePlan (a x : RawExpr) : FoldPlan :=
  ⟨#[x],#[.bin .add (l 0) (r 0)],#[.bin .mul a (l 0)]⟩

private theorem agrees {R : Type} [ExactReal R] {σ ρ : Role → R} {e : RawExpr}
    {allow : Role → Bool} (ok : e.allRoles allow) (same : ∀ i, allow i → σ i = ρ i) :
    e.eval σ = e.eval ρ := by
  induction e with
  | var i => exact same i ok
  | lit => rfl
  | un _ _ ih | powi _ _ ih => simp_all [RawExpr.allRoles,RawExpr.eval]
  | bin _ _ _ ih ig => simp_all [RawExpr.allRoles,RawExpr.eval]
  | select _ _ _ ic it ie => simp_all [RawExpr.allRoles,RawExpr.eval]

private def uniform : Role → Bool | .inv _ => true | _ => false
private def sample : Role → Bool | .elem _ | .inv _ => true | _ => false

private theorem factorSound (ds : Domains) {a x : RawExpr}
    (ha : a.allRoles uniform) (hx : x.allRoles sample) :
    Equivalent (scaleInput ds a x) (scalePlan a x) := by
  intro R inst ρ xs _
  let src := (scaleInput ds a x).folds[0]!
  have state (t : Tree R) : ∃ y : R, reduce (scalePlan a x) ρ t = [y] ∧
      reduce src (outputsEnv ρ []) t = [a.eval ρ * y] := by
    induction t with
    | leaf v =>
      refine ⟨x.eval (row ρ v),rfl,?_⟩
      change [a.eval (row (outputsEnv ρ []) v) * x.eval (row (outputsEnv ρ []) v)] = _
      have a' : a.eval (row (outputsEnv ρ []) v) = a.eval ρ :=
        agrees ha (by intro i h; cases i <;> first | rfl | contradiction)
      have x' : x.eval (row (outputsEnv ρ []) v) = x.eval (row ρ v) :=
        agrees hx (by intro i h; cases i <;> first | rfl | contradiction)
      rw [a',x']
    | join l r ih ig =>
      obtain ⟨b,hb,hb'⟩ := ih
      obtain ⟨c,hc,hc'⟩ := ig
      refine ⟨b+c,?_,?_⟩
      · rw [reduce,hb,hc]; rfl
      · rw [reduce,hb',hc',Semiring.left_distrib]; rfl
  obtain ⟨y,h,h'⟩ := state xs
  have coef : a.eval (inputs ρ [y] [] xs.size 0) = a.eval ρ :=
    agrees ha (by intro i hi; cases i <;> first | rfl | contradiction)
  have orig : evalPlan src (outputsEnv ρ []) xs = [a.eval ρ * y] := by
    rw [evalPlan,h']; rfl
  change evalPlan (scalePlan a x) ρ xs =
    [(evalPlan src (outputsEnv ρ []) xs)[0]?.getD 0]
  rw [orig,evalPlan,h]
  change [a.eval (inputs ρ [y] [] xs.size 0) * y] = _
  rw [coef]; rfl

def factorConstant? (p : FoldProblem) : Option (Solution p) := do
  let #[src] := p.folds | none
  let #[.bin .mul a x] := src.singleton | none
  if ha : a.allRoles uniform then
    if hx : x.allRoles sample then
      if same : p = scaleInput p.domains a x then
        let f := scalePlan a x
        if hc : shapeOK #[] f then
          let sol : Solution (scaleInput p.domains a x) :=
            ⟨f, closed_of_shape hc, factorSound p.domains ha hx, by
              intro R inst ρ l r t i j k _ _ _
              change [((l[0]?.getD 0 + r[0]?.getD 0) + t[0]?.getD 0)] =
                [l[0]?.getD 0 + (r[0]?.getD 0 + t[0]?.getD 0)]
              rw [Semiring.add_assoc], by
              intro R inst ρ l r i j _ _
              change [l[0]?.getD 0 + r[0]?.getD 0] = [r[0]?.getD 0 + l[0]?.getD 0]
              rw [Semiring.add_comm]⟩
          return same.symm ▸ sol
  none

end NeptuneCAS.Scalar

/-! Prove individual merge slots by recovering additive statistics.
All reads of intermediate slots are tied to the actual merge vector. -/
namespace NeptuneCAS.Graph
namespace Merge
open Lean.Grind
attribute [local instance] Semiring.natCast
variable {R : Type} [ExactReal R] {f : FoldPlan} {i : Nat} {e : E}

def slot (i : Nat) (a : List R) := a[i]?.getD 0

theorem read (h : f.merge[i]? = some e) (ρ : Role → R)
    (a b : List R) (j k : Nat) :
    slot i (combine f ρ a b j k) = e.eval (inputs ρ a b j k) := by
  simp [slot, combine, evalVector, h]

/-- Express the laws on a readout of the joint state, including its length. -/
def Laws (f : FoldPlan) (ρ : Role → R) (g : Nat → List R → R) : Prop :=
  (∀ a b j k, j ≠ 0 → k ≠ 0 →
    g (j+k) (combine f ρ a b j k) = g (k+j) (combine f ρ b a k j)) ∧
  (∀ a b c j k n, j ≠ 0 → k ≠ 0 → n ≠ 0 →
    g (j+k+n) (combine f ρ (combine f ρ a b j k) c (j+k) n) =
    g (j+(k+n)) (combine f ρ a (combine f ρ b c k n) j (k+n)))

private theorem transport (ρ : Role → R) (g : Nat → List R → R) (op : R → R → R)
    (comm : ∀ a b, op a b = op b a)
    (assoc : ∀ a b c, op (op a b) c = op a (op b c))
    (merge : ∀ a b j k, j ≠ 0 → k ≠ 0 →
      g (j+k) (combine f ρ a b j k) = op (g j a) (g k b)) :
    Laws f ρ g := by
  constructor
  · intro a b j k hj hk
    rw [merge a b j k hj hk, merge b a k j hk hj, comm]
  · intro a b c j k n hj hk hn
    rw [merge _ c (j+k) n (by omega) hn, merge a _ j (k+n) hj (by omega),
      merge a b j k hj hk, merge b c k n hk hn, assoc]

theorem additive (ρ : Role → R) (g : Nat → List R → R)
    (merge : ∀ a b j k, j ≠ 0 → k ≠ 0 →
      g (j+k) (combine f ρ a b j k) = g j a + g k b) :
    Laws f ρ g := transport ρ g (· + ·) Semiring.add_comm Semiring.add_assoc merge

/-- Two readouts which agree on the result of either ordering determine the slot. -/
theorem recover {ρ : Role → R} {g h : Nat → List R → R}
    (hg : Laws f ρ g) (hh : Laws f ρ h)
    (unique : ∀ j k a b, j ≠ 0 → j = k → g j a = g k b → h j a = h k b → slot i a = slot i b) :
    Laws f ρ (fun _ => slot i) := by
  constructor
  · intro a b j k hj hk
    exact unique _ _ _ _ (by omega) (Nat.add_comm j k) (hg.1 a b j k hj hk) (hh.1 a b j k hj hk)
  · intro a b c j k n hj hk hn
    exact unique _ _ _ _ (by omega) (Nat.add_assoc j k n)
      (hg.2 a b c j k n hj hk hn) (hh.2 a b c j k n hj hk hn)

theorem slotLaws (h : f.merge[i]? = some e)
    (ok : ∀ {R : Type} [ExactReal R] (ρ : Role → R), Laws f ρ (fun _ => slot i)) :
    SlotLaws f e := by
  constructor
  · intro R _ ρ a b j k hj hk
    rw [← read h, ← read h]
    exact (ok ρ).1 a b j k hj hk
  · intro R _ ρ a b c j k n hj hk hn
    rw [← read h, ← read h]
    exact (ok ρ).2 a b c j k n hj hk hn

private def simple (op : Binary) : Bool :=
  op == .add || op == .mul || op == .min || op == .max

private theorem simpleLaws (op : Binary) (h : simple op) :
    (∀ a b : R, op.apply a b = op.apply b a) ∧
    (∀ a b c : R, op.apply (op.apply a b) c = op.apply a (op.apply b c)) := by
  cases op <;> try contradiction
  · exact ⟨Semiring.add_comm, Semiring.add_assoc⟩
  · exact ⟨CommSemiring.mul_comm, Semiring.mul_assoc⟩
  all_goals simp only [Binary.apply]; constructor <;> intros <;> grind only

private def component (i : Nat) : E → Bool
  | .bin op a b => simple op && ((a == l i && b == r i) || (a == r i && b == l i))
  | _ => false

private theorem componentLaws (h : f.merge[i]? = some e) (hc : component i e)
    (ρ : Role → R) : Laws f ρ (fun _ => slot i) := by
  cases e <;> try contradiction
  case bin op a b =>
    simp only [component, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hc
    obtain ⟨comm,assoc⟩ := simpleLaws (R := R) op hc.1
    apply transport ρ _ op.apply comm assoc
    intro A B j k _ _
    rw [read h]
    rcases hc.2 with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
    · rfl
    · exact comm _ _

theorem cancel {a b c : R} (nz : c ≠ 0) (h : a*c = b*c) : a = b := by
  have hz : (a-b)*c = 0 := by grind only
  have := (Field.of_mul_eq_zero hz).resolve_right nz
  grind only

private def exponential (i n : Nat) (m : E) : E :=
  let term := fun (side : Nat → E) => mul (side i) (.un .exp (sub (side n) m))
  add (term l) (term r)

private theorem shiftExp (a b m n u : R) :
    (a * ExactReal.exp (m-u) + b * ExactReal.exp (n-u)) * ExactReal.exp u =
      a * ExactReal.exp m + b * ExactReal.exp n := by
  rw [Semiring.right_distrib, Semiring.mul_assoc, Semiring.mul_assoc,
    ← ExactReal.exp_add, ← ExactReal.exp_add, show m-u+u = m by grind only,
    show n-u+u = n by grind only]

-- The mass at center zero is t*exp(m). The center is the actual result
-- of the companion slot, so rescaling cancels at every internal node.
private theorem expLaws {m : E} {n : Nat}
    (hm : f.merge[n]? = some m) (hc : component n m)
    (he : f.merge[i]? = some (exponential i n m)) (ρ : Role → R) :
    Laws f ρ (fun _ => slot i) := by
  let mass := fun (_ : Nat) (a : List R) => slot i a * ExactReal.exp (slot n a)
  have hs : Laws f ρ mass := by
    apply additive
    intro a b j k _ _
    dsimp only [mass]
    rw [read he, read hm]
    exact shiftExp (slot i a) (slot i b) (slot n a) (slot n b) (m.eval (inputs ρ a b j k))
  apply recover (componentLaws hm hc ρ) hs
  intro j k a b _ _ same equal
  dsimp only [mass] at equal
  rw [same] at equal
  exact cancel (Preorder.ne_of_gt (ExactReal.exp_pos _)) equal

private def extremumSlot : E → Option Nat
  | .bin .add (.bin .mul _ (.un .exp (.bin .sub (.var (.left n)) _))) _ => some n
  | _ => none

private def extremum : E → Bool
  | .bin .max .. | .bin .min .. => true
  | _ => false

private def exp? (h : f.merge[i]? = some e) : Option (PLift (SlotLaws f e)) := do
  let n ← extremumSlot e
  match hm : f.merge[n]? with
  | none => none
  | some m =>
    guard (extremum m)
    if hc : component n m then
      if he : e = exponential i n m then
        return ⟨by subst e; exact slotLaws h (expLaws hm hc h)⟩
    none

end Merge

open Merge in
def scalarSlot? (f : FoldPlan) (i : Nat) (e : RawExpr) : Option (PLift (SlotLaws f e)) := do
  if h : f.merge[i]? = some e then
    if hc : component i e then
      return ⟨slotLaws h (componentLaws h hc)⟩
    return ← exp? h
  none

end NeptuneCAS.Graph
