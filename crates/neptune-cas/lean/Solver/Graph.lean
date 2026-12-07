import Solver.Quadratic

/-!
# Composition of certified folds

`Prefix` records the original folds covered so far. `Prefix.append`
extends the result with a local proof. `parallel?` derives the remaining
merge laws and `solveGraph` packages the final `Solution`.
-/

/-! Proof combinators for a graph under construction. A branch can use
symbolic identities or supply a direct proof of the same semantic invariant.
There is no graph-wide certificate to store or check at the end. -/
namespace NeptuneCAS.Graph

abbrev Results := List (Array E)

def bind (prev : Results) (e : E) := e.subst fun
  | .producer i j => atSlot (prev[i]?.getD #[]) j
  | q => .var q

/-- Interpret a source state using the specified slots and cardinality. -/
def atState (slots : Nat → E) (size : E) (e : E) := e.subst fun
  | .left i => slots i
  | .leftCount => size
  | .elem _ | .right _ | .rightCount => zero
  | q => .var q

def atChildren (state : Array E) (e : E) := e.subst fun
  | .left i => atState l lc (atSlot state i)
  | .right i => atState r rc (atSlot state i)
  | q => .var q

def equal (ds : Domains) (a b : Array E) : Bool :=
  fits 8192 (a ++ b).toList && a.size == b.size &&
    (a.toList.zip b.toList).all fun (x,y) => x == y || formalEq ds x y

open Lean.Grind
attribute [local instance] Semiring.natCast
variable {R : Type} [ExactReal R]

private theorem evalZero (ρ : Role → R) : zero.eval ρ = 0 := by
  simp only [zero, RawExpr.eval, Dyadic.value, Ring.intCast_zero, Semiring.zero_mul]

private theorem evalOne (ρ : Role → R) : one.eval ρ = 1 := by
  simp only [one, RawExpr.eval, Dyadic.value, Ring.intCast_one, Field.zpow_zero, Semiring.one_mul]

private theorem evalSlot (ρ : Role → R) (es : Array E) (i : Nat) :
    (atSlot es i).eval ρ = (evalVector ρ es)[i]?.getD 0 := by
  simp only [atSlot, evalVector, List.getElem?_map]
  cases es.toList[i]? <;> simp [evalZero]

private theorem evalBind (ρ : Role → R) (prev : Results) (e : E) :
    (bind prev e).eval ρ = e.eval (outputsEnv ρ (prev.map (evalVector ρ))) := by
  rw [bind, RawExpr.eval_subst]
  apply congrArg e.eval
  funext q
  cases q with
  | producer i j =>
    simp only [outputsEnv, List.getElem?_map, evalSlot]
    cases prev[i]? <;> rfl
  | _ => rfl

private theorem evalAt (ρ σ : Role → R) (a : List R) (n : Nat) (slots : Nat → E) (size : E)
    (hs : ∀ i, (slots i).eval ρ = a[i]?.getD 0) (hn : size.eval ρ = (n:R))
    (hi : ∀ i, ρ (.inv i) = σ (.inv i)) (hp : ∀ i j, ρ (.producer i j) = σ (.producer i j))
    (e : E) : (atState slots size e).eval ρ = e.eval (inputs σ a [] n 0) := by
  rw [atState, RawExpr.eval_subst]
  apply congrArg e.eval
  funext q
  cases q with
  | left i => exact hs i
  | leftCount => exact hn
  | inv i => exact hi i
  | producer i j => exact hp i j
  | elem _ | right _ => exact evalZero ρ
  | rightCount => exact (evalZero ρ).trans Semiring.natCast_zero.symm

private theorem evalChildren (σ : Role → R) (a b : List R) (j k : Nat) (v : Array E) (e : E) :
    (atChildren v e).eval (inputs σ a b j k) = e.eval (inputs σ
      (evalVector (inputs σ a [] j 0) v) (evalVector (inputs σ b [] k 0) v) j k) := by
  rw [atChildren, RawExpr.eval_subst]
  apply congrArg e.eval
  funext q
  cases q with
  | left i =>
    exact (evalAt (inputs σ a b j k) σ a j l lc (fun _ => rfl) rfl
      (fun _ => rfl) (fun _ _ => rfl) (atSlot v i)).trans (evalSlot _ _ _)
  | right i =>
    exact (evalAt (inputs σ a b j k) σ b k r rc (fun _ => rfl) rfl
      (fun _ => rfl) (fun _ _ => rfl) (atSlot v i)).trans (evalSlot _ _ _)
  | _ => rfl

private theorem equal_sound {ds : Domains} {ρ : Role → R} {a b : Array E}
    (hv : ValidEnv ds ρ) (h : equal ds a b) : evalVector ρ a = evalVector ρ b := by
  have go (xs ys : List E) (len : xs.length = ys.length)
      (ok : (xs.zip ys).all fun (x,y) => x == y || formalEq ds x y) :
      xs.map (·.eval ρ) = ys.map (·.eval ρ) := by
    induction xs generalizing ys with
    | nil => cases ys <;> simp_all
    | cons x xs ih =>
      cases ys with
      | nil => simp at len
      | cons y ys =>
        simp only [List.zip_cons_cons, List.all_cons, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at ok
        rw [List.map_cons,List.map_cons,ih ys (by simpa using len) ok.2]
        rcases ok.1 with rfl | he
        · rfl
        · rw [formalEq_sound hv he]
  simp only [equal, Bool.and_eq_true, beq_iff_eq] at h
  exact go _ _ (by simpa using h.1.2) h.2

private theorem unbound (ρ : Role → R) : ValidEnv [] ρ := by
  intro q d h; simp at h

omit [ExactReal R] in
private theorem nonempty (xs : Tree R) : xs.size ≠ 0 := by
  induction xs <;> simp_all [Tree.size]

private theorem validCounts (σ : Role → R) (a b : List R) (x y : Tree R) :
    ValidEnv counts (inputs σ a b x.size y.size) := by
  have pos (xs : Tree R) : 0 < (xs.size:R) :=
    (PartialOrder.le_iff_lt_or_eq.mp OrderedRing.natCast_nonneg).resolve_right
      (Ne.symm (Field.natCast_ne_zero (nonempty xs)))
  intro q d h
  simp only [counts,List.lookup] at h
  split at h
  · rename_i _ he
    have heq : q = Role.leftCount := beq_iff_eq.mp he
    subst q
    cases h
    exact ⟨fun _ => Preorder.le_of_lt (pos x), fun _ => pos x⟩
  · split at h
    · rename_i _ he
      have heq : q = Role.rightCount := beq_iff_eq.mp he
      subst q
      cases h
      exact ⟨fun _ => Preorder.le_of_lt (pos y), fun _ => pos y⟩
    · contradiction

private theorem evalMap (es : Array E) (f : E → E) (ρ σ : Role → R)
    (h : ∀ e, (f e).eval ρ = e.eval σ) :
    evalVector ρ (es.map f) = evalVector σ es := by
  simp only [evalVector, Array.toList_map, List.map_map, Function.comp_def, h]

def Represents (f src : FoldPlan) (state : Array E) : Prop :=
  ∀ {R : Type} [ExactReal R] (σ : Role → R) (xs : Tree R),
    evalVector (inputs σ (reduce f σ xs) [] xs.size 0) state = reduce src σ xs

/-- Prove a local representation by induction. Only the two symbolic
equalities are computed at runtime. -/
def represent? (f src : FoldPlan) (state : Array E) :
    Option (PLift (Represents f src state)) := do
  if leaf : equal [] (state.map (atState (atSlot f.singleton) one)) src.singleton then
    if merge : equal counts (state.map (atState (atSlot f.merge) (add lc rc)))
        (src.merge.map (atChildren state)) then
      return ⟨by
        intro R inst σ xs
        induction xs with
        | leaf x =>
          have he := equal_sound (unbound (row σ x)) leaf
          rw [evalMap _ _ _ _ (evalAt (row σ x) σ (evalVector (row σ x) f.singleton) 1
            (atSlot f.singleton) one (evalSlot _ _) (by rw [evalOne, Semiring.natCast_one])
            (fun _ => rfl) (fun _ _ => rfl))] at he
          exact he
        | join x y ix iy =>
          have he := equal_sound (validCounts σ (reduce f σ x) (reduce f σ y) x y) merge
          let env := inputs σ (reduce f σ x) (reduce f σ y) x.size y.size
          rw [evalMap _ _ _ _ (evalAt env σ (evalVector env f.merge) (x.size + y.size)
                (atSlot f.merge) (add lc rc) (evalSlot _ _) (Semiring.natCast_add _ _).symm
                (fun _ => rfl) (fun _ _ => rfl)),
              evalMap _ _ _ _ (evalChildren σ _ _ _ _ state), ix, iy] at he
          exact he⟩
  none

-- Changing upstream output bindings cannot affect a closed state's evaluation.
private theorem evalFree {e : E} (h : free e) (ρ : Role → R) (prev : List (List R)) :
    e.eval (outputsEnv ρ prev) = e.eval ρ := by
  unfold free at h
  induction e with
  | var q => cases q <;> simp_all [RawExpr.allRoles, RawExpr.eval, outputsEnv]
  | lit => rfl
  | un _ _ ih | powi _ _ ih => simp_all [RawExpr.allRoles, RawExpr.eval]
  | bin _ _ _ ia ib => simp_all [RawExpr.allRoles, RawExpr.eval]
  | select _ _ _ ic it ie => simp_all [RawExpr.allRoles, RawExpr.eval]

private theorem vectorFree {es : Array E} (h : es.all free) (ρ : Role → R) (prev : List (List R)) :
    evalVector (outputsEnv ρ prev) es = evalVector ρ es := by
  apply List.map_congr_left
  intro e he
  exact evalFree (Array.all_eq_true_iff_forall_mem.mp h e (by simpa using he)) ρ prev

private theorem inputs_outputs (ρ : Role → R) (prev : List (List R)) (a b : List R) (n m : Nat) :
    inputs (outputsEnv ρ prev) a b n m = outputsEnv (inputs ρ a b n m) prev := by
  funext q
  cases q <;> rfl

private theorem reduceFree {f : FoldPlan} (hi : f.singleton.all free) (hm : f.merge.all free)
    (ρ : Role → R) (prev : List (List R)) (xs : Tree R) :
    reduce f (outputsEnv ρ prev) xs = reduce f ρ xs := by
  induction xs with
  | leaf x =>
    have hr : row (outputsEnv ρ prev) x = outputsEnv (row ρ x) prev := by
      funext q; cases q <;> rfl
    rw [reduce, reduce, hr, vectorFree hi]
  | join _ _ ia ib => rw [reduce, reduce, ia, ib, inputs_outputs, vectorFree hm]

def finalEnv (f : FoldPlan) (ρ : Role → R) (xs : Tree R) :=
  inputs ρ (reduce f ρ xs) [] xs.size 0

def Readout (f src : FoldPlan) (prev : Results) (out : Array E) : Prop :=
  ∀ {R : Type} [ExactReal R] (ρ : Role → R) (xs : Tree R),
    let env := finalEnv f ρ xs
    evalVector env out = evalPlan src (outputsEnv ρ (prev.map (evalVector env))) xs

private theorem readout {f src : FoldPlan} {prev : Results} {state out : Array E}
    (hi : f.singleton.all free) (hm : f.merge.all free)
    (repr : Represents f src state)
    (h : equal [] out (src.finish.map fun e => bind prev (atState (atSlot state) lc e))) :
    Readout f src prev out := by
  intro R inst ρ xs
  let env := finalEnv f ρ xs
  let values := prev.map (evalVector env)
  let σ := outputsEnv ρ values
  let bound := outputsEnv env values
  have reconstructed : evalVector bound state = reduce src σ xs := by
    have hs := repr σ xs
    rw [reduceFree hi hm ρ values, inputs_outputs] at hs
    exact hs
  have he := equal_sound (unbound env) h
  have read (e : E) : (bind prev (atState (atSlot state) lc e)).eval env =
      e.eval (inputs σ (reduce src σ xs) [] xs.size 0) := by
    rw [evalBind, ← reconstructed]
    exact evalAt bound σ (evalVector bound state) xs.size (atSlot state) lc
      (evalSlot bound _) rfl (fun _ => rfl) (fun _ _ => rfl) e
  exact he.trans (evalMap _ _ _ _ read)

private theorem outputRoles {e : E} {sizes : Array Nat}
    (h : e.allRoles (stageRole sizes 0 false false false))
    (ρ : Role → R) (a : List R) (n : Nat) (prev : List (List R)) :
    e.eval (outputsEnv (inputs ρ a [] n 0) prev) = e.eval (outputsEnv ρ prev) := by
  induction e with
  | var q => cases q <;> simp_all [RawExpr.allRoles, RawExpr.eval, outputsEnv, stageRole, inputs]
  | lit => rfl
  | un _ _ ih | powi _ _ ih => simp_all [RawExpr.allRoles, RawExpr.eval]
  | bin _ _ _ ia ib => simp_all [RawExpr.allRoles, RawExpr.eval]
  | select _ _ _ ic it ie => simp_all [RawExpr.allRoles, RawExpr.eval]

-- Existing slots cannot observe newly appended components.
private def localRole (n : Nat) : Role → Bool
  | .left i | .right i => i < n
  | _ => true

private theorem agree {σ ρ : Role → R} {n : Nat}
    (hs : ∀ q, localRole n q → σ q = ρ q)
    {e : E} (he : e.allRoles (localRole n)) : e.eval σ = e.eval ρ := by
  induction e with
  | var q => exact hs _ he
  | lit => rfl
  | un _ _ ih | powi _ _ ih => simp_all [RawExpr.allRoles,RawExpr.eval]
  | bin _ _ _ ia ib => simp_all [RawExpr.allRoles,RawExpr.eval]
  | select _ _ _ ic it ie => simp_all [RawExpr.allRoles,RawExpr.eval]

private theorem appended {σ ρ : Role → R} {es : Array E} (more : Array E) (n : Nat)
    (hs : ∀ q, localRole n q → σ q = ρ q) (he : es.all (·.allRoles (localRole n)))
    {i : Nat} (hi : i < es.size) :
    (evalVector σ (es ++ more))[i]? = (evalVector ρ es)[i]? := by
  have h : evalVector σ es = evalVector ρ es := by
    apply List.map_congr_left
    intro e mem
    exact agree hs (Array.all_eq_true_iff_forall_mem.mp he e (by simpa using mem))
  rw [show evalVector σ (es ++ more) = evalVector σ es ++ evalVector σ more by
        simp [evalVector], h, List.getElem?_append_left]
  simpa [evalVector] using hi

private def extend (f : FoldPlan) (xs ms : Array E) : FoldPlan :=
  ⟨f.singleton ++ xs, f.merge ++ ms, #[]⟩

private theorem prefixState {f : FoldPlan} (xs ms : Array E)
    (size : f.merge.size = f.singleton.size)
    (scope : f.merge.all (·.allRoles (localRole f.singleton.size)))
    (ρ : Role → R) (tree : Tree R) (i : Nat) (hi : i < f.singleton.size) :
    (reduce (extend f xs ms) ρ tree)[i]? = (reduce f ρ tree)[i]? := by
  induction tree generalizing i with
  | leaf x =>
    simp only [reduce, extend, evalVector, Array.toList_append, List.map_append]
    exact List.getElem?_append_left (by simpa using hi)
  | join a b ia ib =>
    rw [reduce, reduce]
    apply appended ms f.singleton.size _ scope (size.symm ▸ hi)
    intro q hq
    cases q with
    | left j => simp only [inputs,ia j (of_decide_eq_true hq)]
    | right j => simp only [inputs,ib j (of_decide_eq_true hq)]
    | _ => rfl

def original (srcs : List FoldPlan) (ρ : Role → R) (tree : Tree R) : List (List R) :=
  srcs.foldl (fun prev f => prev ++ [evalPlan f (outputsEnv ρ prev) tree]) []

/-- Only the state and the expressions for previous outputs survive in
native code. The type records exactly which source folds have been compiled. -/
structure Prefix (srcs : List FoldPlan) where
  block : FoldPlan
  results : Results
  width : block.merge.size = block.singleton.size
  localMerge : block.merge.all (·.allRoles (localRole block.singleton.size))
  localResults : results.all (·.all (·.allRoles (localRole block.singleton.size)))
  correct : ∀ {R : Type} [ExactReal R] (ρ : Role → R) (xs : Tree R),
    results.map (evalVector (finalEnv block ρ xs)) = original srcs ρ xs

def empty : Prefix [] :=
  ⟨⟨#[],#[],#[]⟩,[],rfl,by simp,rfl,by intros; rfl⟩

variable {done : List FoldPlan}

private theorem carry (a : Prefix done) (xs ms : Array E) (ρ : Role → R) (tree : Tree R) :
    a.results.map (evalVector (finalEnv (extend a.block xs ms) ρ tree)) = original done ρ tree := by
  rw [← a.correct]
  apply List.map_congr_left
  intro es mem
  have h := List.all_eq_true.mp a.localResults es mem
  apply List.map_congr_left
  intro e he
  apply agree _ (Array.all_eq_true_iff_forall_mem.mp h e (by simpa using he))
  intro q hq
  cases q with
  | left j =>
    simp only [finalEnv, inputs,
      prefixState xs ms a.width a.localMerge ρ tree j (of_decide_eq_true hq)]
  | _ => rfl

/-- Compositional rule. The branch supplies just the new fold's proof.
All previously proved results are transported unchanged. -/
def Prefix.append (a : Prefix done) (src : FoldPlan) (xs ms out : Array E)
    (proof : Readout (extend a.block xs ms) src a.results out) :
    Except RejectReason (Prefix (done ++ [src])) := do
  let f := extend a.block xs ms
  let results := a.results ++ [out]
  if f.singleton.size > 64 || !fits 8192 (f.singleton ++ f.merge ++ out).toList then
    throw .unsupportedExpression
  if width : f.merge.size = f.singleton.size then
    if localMerge : f.merge.all (·.allRoles (localRole f.singleton.size)) then
      if localResults : results.all (·.all (·.allRoles (localRole f.singleton.size))) then
        return ⟨f, results, width, localMerge, localResults, by
          intro R inst ρ tree
          have keep := carry a xs ms ρ tree
          change a.results.map (evalVector (finalEnv f ρ tree)) = _ at keep
          dsimp only [results]
          rw [List.map_append,List.map_singleton,proof ρ tree,keep]
          simp only [original,List.foldl_append,List.foldl_cons,List.foldl_nil]⟩
  throw .invalidProblem

/-- A reusable way to derive an extension for row, scalar and polynomial
rules. The symbolic state is discarded immediately after this operation. -/
def Prefix.derive (a : Prefix done) (src : FoldPlan) (xs ms state : Array E)
    (closed : Option (Array E) := none) : Except RejectReason (Prefix (done ++ [src])) := do
  let f := extend a.block xs ms
  if !fits 8192 (xs ++ ms ++ state).toList then throw .unsupportedExpression
  let read := closed.getD (state.map (bind a.results))
  let out := src.finish.map fun e => e.subst fun
    | .left i => atSlot read i
    | .producer i j => atSlot (a.results[i]?.getD #[]) j
    | q => .var q
  if hi : f.singleton.all free then
    if hm : f.merge.all free then
      let some repr := represent? f src state | throw .homomorphismCheckFailed
      if ho : equal [] out (src.finish.map fun e => bind a.results (atState (atSlot state) lc e)) then
        return ← a.append src xs ms out (readout hi hm repr.down ho)
  throw .homomorphismCheckFailed

def outputsOK (p : FoldProblem) := p.outputs.all (·.allRoles (stageRole (p.folds.map (·.finish.size)) 0 false false false))

def Prefix.finish {p : FoldProblem} (a : Prefix p.folds.toList)
    (ho : outputsOK p) :
    {f : FoldPlan // Equivalent p f} :=
  ⟨{a.block with finish := p.outputs.map (bind a.results)}, by
    intro R inst ρ tree _
    unfold outputsOK at ho
    let env := finalEnv a.block ρ tree
    have same : ∀ xs, reduce {a.block with finish := p.outputs.map (bind a.results)} ρ xs =
        reduce a.block ρ xs := by
      intro xs
      induction xs with
      | leaf => rfl
      | join x y hx hy => rw [reduce,reduce,hx,hy]
    rw [evalPlan, same]
    change evalVector env (p.outputs.map (bind a.results)) =
      evalVector (outputsEnv ρ (original p.folds.toList ρ tree)) p.outputs
    rw [evalMap _ _ _ _ (evalBind env a.results), ← a.correct ρ tree]
    apply List.map_congr_left
    intro e he
    exact outputRoles (Array.all_eq_true_iff_forall_mem.mp ho e (by simpa using he))
      ρ (reduce a.block ρ tree) tree.size _⟩

end NeptuneCAS.Graph

/-! Check a merge one output at a time. Both parenthesizations substitute the
entire child state, including any cross-slot dependencies. -/
namespace NeptuneCAS.Graph
open Lean.Grind
attribute [local instance] Semiring.natCast

namespace Parallel

/-- The third input uses the otherwise unavailable sample namespace. Its count
has index zero and its state has indices starting at one. -/
private structure Block where
  slot : Nat → E
  count : E

private def first : Block := ⟨l, lc⟩
private def second : Block := ⟨r, rc⟩
private def third : Block := ⟨fun i => .var (.elem (i+1)), .var (.elem 0)⟩

private def applyTo (a b : Block) (e : E) : E := e.subst fun
  | .left i => a.slot i
  | .right i => b.slot i
  | .leftCount => a.count
  | .rightCount => b.count
  | .elem _ => zero
  | q => .var q

private def join (f : FoldPlan) (a b : Block) : Block :=
  -- A parent may read one child slot repeatedly. Substitute it only once.
  let slots := f.merge.map (applyTo a b)
  ⟨atSlot slots, add a.count b.count⟩

private def threeCounts : Domains := (.elem 0, positiveCount) :: counts

variable {R : Type} [ExactReal R]

private def env (ρ : Role → R) (a b c : List R) (i j k : Nat) : Role → R
  | .elem 0 => k
  | .elem (s+1) => c[s]?.getD 0
  | q => inputs ρ a b i j q

private theorem valid (ρ : Role → R) (a b c : List R) {i j k : Nat}
    (hi : i ≠ 0) (hj : j ≠ 0) (hk : k ≠ 0) :
    ValidEnv threeCounts (env ρ a b c i j k) := by
  have pos {n : Nat} (hn : n ≠ 0) : 0 < (n : R) :=
    (PartialOrder.le_iff_lt_or_eq.mp OrderedRing.natCast_nonneg).resolve_right
      (Ne.symm (Field.natCast_ne_zero hn))
  intro q d h
  simp only [threeCounts, counts, List.lookup] at h
  split at h
  · rename_i _ eq
    cases beq_iff_eq.mp eq
    exact ⟨fun _ => Preorder.le_of_lt (pos hk), fun _ => pos hk⟩
  split at h
  · rename_i _ eq
    cases beq_iff_eq.mp eq
    exact ⟨fun _ => Preorder.le_of_lt (pos hi), fun _ => pos hi⟩
  split at h
  · rename_i _ eq
    cases beq_iff_eq.mp eq
    exact ⟨fun _ => Preorder.le_of_lt (pos hj), fun _ => pos hj⟩
  contradiction

private def Models (σ : Role → R) (x : Block) (a : List R) (i : Nat) : Prop :=
  (∀ s, (x.slot s).eval σ = a[s]?.getD 0) ∧ x.count.eval σ = (i : R)

private theorem evalZero (σ : Role → R) : zero.eval σ = 0 := by
  simp only [zero, RawExpr.eval, Dyadic.value, Ring.intCast_zero, Semiring.zero_mul]

section
variable {ρ : Role → R} {a b c : List R} {i j k : Nat}
  {x y : Block} {u v : List R} {n m : Nat}

private theorem evalApply (e : E)
    (hx : Models (env ρ a b c i j k) x u n) (hy : Models (env ρ a b c i j k) y v m) :
    (applyTo x y e).eval (env ρ a b c i j k) = e.eval (inputs ρ u v n m) := by
  rw [applyTo, RawExpr.eval_subst]
  apply congrArg e.eval
  funext q
  cases q with
  | left s => exact hx.1 s
  | right s => exact hy.1 s
  | leftCount => exact hx.2
  | rightCount => exact hy.2
  | elem _ => exact evalZero _
  | inv _ | producer _ _ => rfl

private theorem modelJoin (f : FoldPlan)
    (hx : Models (env ρ a b c i j k) x u n) (hy : Models (env ρ a b c i j k) y v m) :
    Models (env ρ a b c i j k) (join f x y) (combine f ρ u v n m) (n+m) := by
  constructor
  · intro s
    simp only [join, combine, atSlot, evalVector, Array.toList_map, List.getElem?_map]
    cases f.merge.toList[s]? <;> simp [evalZero, evalApply _ hx hy]
  · change (add x.count y.count).eval _ = _
    simp only [add, RawExpr.eval, Binary.apply, hx.2, hy.2, Semiring.natCast_add]

end

private def generic? (f : FoldPlan) (e : E) : Option (PLift (SlotLaws f e)) := do
  guard (fits 512 [e])
  if comm : ratEq threeCounts (applyTo first second e) (applyTo second first e) then
    if assoc : ratEq threeCounts (applyTo (join f first second) third e)
        (applyTo first (join f second third) e) then
      return ⟨by
        constructor
        · intro R inst ρ a b i j hi hj
          have x : Models (env ρ a b [] i j 1) first a i := ⟨fun _ => rfl, rfl⟩
          have y : Models (env ρ a b [] i j 1) second b j := ⟨fun _ => rfl, rfl⟩
          have h := ratEq_sound (valid ρ a b [] hi hj Nat.one_ne_zero) comm
          rwa [evalApply e x y, evalApply e y x] at h
        · intro R inst ρ a b c i j k hi hj hk
          have x : Models (env ρ a b c i j k) first a i := ⟨fun _ => rfl, rfl⟩
          have y : Models (env ρ a b c i j k) second b j := ⟨fun _ => rfl, rfl⟩
          have z : Models (env ρ a b c i j k) third c k := ⟨fun _ => rfl, rfl⟩
          have h := ratEq_sound (valid ρ a b c hi hj hk) assoc
          rwa [evalApply e (modelJoin f x y) z, evalApply e x (modelJoin f y z)] at h⟩
  none

private def allSlots? (f : FoldPlan) (i : Nat) (xs : List E) :
    Option (PLift (∀ e ∈ xs, SlotLaws f e)) :=
  match xs with
  | [] => some ⟨by simp⟩
  | e :: es => do
    let h ← (scalarSlot? f i e).orElse fun _ =>
      (quadraticSlot? f i e).orElse fun _ => generic? f e
    let hs ← allSlots? f (i+1) es
    return ⟨by
      intro q hq
      rcases List.mem_cons.mp hq with rfl | tail
      · exact h.down
      · exact hs.down q tail⟩

end Parallel

/-- A component equality for every merge slot proves equality of the complete
simultaneous update, even when slots depend on one another. -/
def parallel? (f : FoldPlan) : Option (PLift (Associative f ∧ Commutative f)) := do
  guard (0 < f.merge.size && f.merge.size == f.singleton.size && f.merge.size ≤ 64)
  guard (fits 8192 f.merge.toList)
  guard (f.merge.all fun e => e.allRoles fun
    | .left i | .right i => i < f.merge.size
    | .elem _ => false
    | _ => true)
  let h ← Parallel.allSlots? f 0 f.merge.toList
  return ⟨by
    constructor
    · intro R inst ρ a b c i j k hi hj hk
      apply List.map_congr_left
      exact fun e he => (h.down e he).2 ρ a b c i j k hi hj hk
    · intro R inst ρ a b i j hi hj
      apply List.map_congr_left
      exact fun e he => (h.down e he).1 ρ a b i j hi hj⟩

end NeptuneCAS.Graph

/-! Each rule extends the proof for exactly the folds already consumed.
The final projection specializes that proof to the requested output list. -/
namespace NeptuneCAS.Graph
variable {done : List FoldPlan}

private def offset (n : Nat) (e : E) := e.subst fun
  | .left i => l (n+i)
  | .right i => r (n+i)
  | q => .var q

private def independent (a : Prefix done) (f : FoldPlan) :=
  a.derive f f.singleton (f.merge.map (offset a.block.singleton.size))
    ((Array.range f.singleton.size).map fun i => l (a.block.singleton.size+i))

private def soleProducer (e : E) : Option (Nat × Nat) := do
  let rec first : E → Option (Nat × Nat)
    | .var (.producer p i) => some (p,i)
    | .un _ x | .powi x _ => first x
    | .bin _ x y => (first x).orElse fun _ => first y
    | _ => none
  let (i,j) ← first e
  guard (e.allRoles fun | .producer p q => p == i && q == j | _ => true)
  return (i,j)

private def quadratic (p : FoldProblem) (a : Prefix done) (f : FoldPlan) (e : E) :
    Option (Except RejectReason (Prefix (done ++ [f]))) := do
  let (i,_) ← soleProducer e
  let prod ← p.folds[i]?
  let #[sample] := prod.singleton | none
  guard (free sample)
  let (weight,cost,view) ← Quadratic.propose p.domains sample e
  let n := a.block.singleton.size
  let d := sub (r n) (l n)
  let center := add (l n) (mul d weight)
  let total := add (add (l (n+1)) (r (n+1))) (mul (square d) cost)
  return a.derive f #[sample,zero] #[center,total] #[offset n view]

private def scalarSum (a : Prefix done) (f : FoldPlan) (e den : E) :
    Option (Except RejectReason (Prefix (done ++ [f]))) := do
  let (i,j) ← soleProducer e
  let prev ← a.results[i]?.bind (·[j]?)
  let target := RawExpr.var (.producer i j)
  let merged := atState (atSlot a.block.merge) (add lc rc) prev
  let leaf := atState (atSlot a.block.singleton) one prev
  let init := e.subst fun | .producer .. => leaf | q => .var q
  let n := a.block.singleton.size
  let lhs ← Scalar.scale e prev merged
  let rhs ← Scalar.scale e (mirror prev) merged
  let toTarget ← Scalar.scale e prev target
  let m := add (Polynomial.mul (l n) lhs) (Polynomial.mul (r n) rhs)
  let state := Polynomial.divide (Polynomial.mul (l n) toTarget) den
  let actual := Polynomial.divide (l n) (bind a.results den)
  return a.derive f #[init] #[m] #[state] (some #[actual])

-- Keep one accumulated sum per row monomial. A constant term needs only
-- the block length. All producer-dependent coefficients stay in the readout.
private def separate (p : FoldProblem) (a : Prefix done) (f : FoldPlan) (e den : E) :
    Except RejectReason (Prefix (done ++ [f])) := do
  let poly ← Polynomial.expand p.domains e
  let mut xs := #[]
  let mut ms := #[]
  let mut value := zero
  for (key,coeff) in poly do
    let term := Polynomial.keyExpr key
    if !free term || !coeff.allRoles Polynomial.noElem then throw .nonSeparableExpression
    let mut slot := lc
    if !key.isEmpty then
      let idx := a.block.singleton.size + xs.size
      xs := xs.push term
      ms := ms.push (add (l idx) (r idx))
      slot := l idx
    value := Polynomial.add value (Polynomial.mul coeff slot)
  a.derive f xs ms #[Polynomial.divide value den]

private def append (p : FoldProblem) (a : Prefix done) (f : FoldPlan) : Except RejectReason (Prefix (done ++ [f])) := do
  if f.singleton.all free && f.merge.all free then return ← independent a f
  let #[.bin .add u v] := f.merge | throw .unsupportedExpression
  if !((u == l 0 && v == r 0) || (u == r 0 && v == l 0)) then throw .unsupportedExpression
  let e := f.singleton[0]!
  if let some next := quadratic p a f e then return ← next
  let (body,den) := Scalar.factor e
  if let some next := scalarSum a f body den then return ← next
  separate p a f body den

private def compile (p : FoldProblem) {done : List FoldPlan} (acc : Prefix done) :
    (rest : List FoldPlan) → Except RejectReason (Prefix (done ++ rest))
  | [] => .ok (by simpa using acc)
  | src :: rest => do
    let next ← append p acc src
    let finished ← compile p next rest
    return (by simpa only [List.append_assoc,List.singleton_append] using finished)

/-- Any solver with its own equivalence proof can also use this constructor.
The returned value contains the proofs, not just the Boolean search results. -/
def complete (p : FoldProblem) (f : FoldPlan) (eq : Equivalent p f) :
    Except RejectReason (Solution p) := do
  if hc : shapeOK #[] f then
    let some laws := parallel? f | throw .homomorphismCheckFailed
    return ⟨f,closed_of_shape hc,eq,laws.down.1,laws.down.2⟩
  throw .invalidProblem

def solveGraph (p : FoldProblem) : Except RejectReason (Solution p) := do
  let result ← compile p empty p.folds.toList
  let a : Prefix p.folds.toList := (List.nil_append p.folds.toList) ▸ result
  if ho : outputsOK p then
    let result := Prefix.finish (p := p) a ho
    complete p result.val result.property
  else throw .invalidProblem

end NeptuneCAS.Graph

namespace NeptuneCAS.Solver

/-- Each strategy must provide all four proofs. New strategies can use
their own argument or share the typed prefix combinators above. -/
def solve (p : FoldProblem) : Except RejectReason (Solution p) :=
  match Scalar.factorConstant? p with
  | some s => .ok s
  | none => Graph.solveGraph p

end NeptuneCAS.Solver

/-! ## Changing the reduction tree and sample order -/
namespace NeptuneCAS.Solution
open Graph
variable {R : Type} [ExactReal R] {p : FoldProblem}

/-- Add an empty identity for the list induction only. No merge is run
with a zero count, even when the initial accumulator is empty. -/
private structure Block (R : Type) where
  data : List R
  count : Nat
  positive : count ≠ 0

private def plus (s : Solution p) (ρ : Role → R) :
    Option (Block R) → Option (Block R) → Option (Block R)
  | none, b => b
  | a, none => a
  | some a, some b =>
    some ⟨combine s.plan ρ a.data b.data a.count b.count, a.count + b.count,
      by have := a.positive; omega⟩

private theorem plusComm (s : Solution p) (ρ : Role → R) (a b : Option (Block R)) :
    plus s ρ a b = plus s ρ b a := by
  cases a <;> cases b <;> try rfl
  case some.some x y =>
    simp only [plus]
    congr 2
    · exact s.commutative ρ _ _ _ _ x.positive y.positive
    · exact Nat.add_comm _ _

private theorem plusAssoc (s : Solution p) (ρ : Role → R) (a b c : Option (Block R)) :
    plus s ρ (plus s ρ a b) c = plus s ρ a (plus s ρ b c) := by
  cases a <;> cases b <;> cases c <;> try rfl
  case some.some.some x y z =>
    simp only [plus]
    congr 2
    · exact s.associative ρ _ _ _ _ _ _ x.positive y.positive z.positive
    · exact Nat.add_assoc _ _ _

omit [ExactReal R] in
private theorem positive (t : Tree R) : t.size ≠ 0 := by
  induction t <;> simp_all [Tree.size]

private def leaf (s : Solution p) (ρ : Role → R) (x : Nat → R) : Option (Block R) :=
  some ⟨evalVector (row ρ x) s.plan.singleton, 1, Nat.one_ne_zero⟩

private theorem flatten (s : Solution p) (ρ : Role → R) (t : Tree R) (z : Option (Block R)) :
    (t.rows.map (leaf s ρ)).foldr (plus s ρ) z =
      plus s ρ (some ⟨reduce s.plan ρ t,t.size,positive t⟩) z := by
  induction t generalizing z with
  | leaf x => rfl
  | join x y ix iy =>
    rw [Tree.rows, List.map_append, List.foldr_append, ix, iy, ← plusAssoc]
    rfl

/-- A returned fold may change both the binary partition and the order of
the leaves. The permutation preserves sample multiplicities. -/
theorem reordered (s : Solution p) (ρ : Role → R) (source target : Tree R)
    (valid : source.valid p.domains ρ) (perm : target.rows.Perm source.rows) :
    evalPlan s.plan ρ target = evalProblem p ρ source := by
  have h := (perm.map (leaf s ρ)).foldr_eq' (f := plus s ρ) (by
    intro x _ y _ z
    rw [← plusAssoc, plusComm s ρ y x, plusAssoc]) none
  rw [flatten, flatten] at h
  simp only [plus] at h
  have blocks := Option.some.inj h
  have data := congrArg Block.data blocks
  have size := congrArg Block.count blocks
  change reduce s.plan ρ target = reduce s.plan ρ source at data
  change target.size = source.size at size
  rw [← s.equivalent ρ source valid, evalPlan, evalPlan, data, size]

end NeptuneCAS.Solution
