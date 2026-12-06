import Verification.Guards
import Define.Semantics
import Init.Grind.FieldNormNum

/-!
Synthesis is on the binary `RawExpr` actually sent to the emitter. No epsilon,
flattening, reassociation, or approximate cancellation. A tag is permission
for a *local* guarded operation, not permission to replace the whole repair.
`zeroElem` alone wraps the whole element summand. Its boundary value is the
Sum identity for a masked/empty Max prefix, not a limit of an arbitrary real
function and not equality with an unguarded NaN.

The triggers are indexed Max/Min differences in the repair, whole Max/Sum
exponential summands, and Max/Sum exp × state-dependent partner sites. The
binary matches (including the exact dyadic and invariant binding checks) must
be preserved in lowering. The older epsilon-based Symplex sum matcher is not
certified by this file. The finite theorem is over characteristic-zero fields;
the boundary theorems concern the selected result, not FP exceptions, signed
zero, arbitrary NaN propagation, or the other guards in `lower_scan.rs`.
-/

namespace NeptuneCAS
namespace Guard

private theorem stateTags_mem (p : RepairProblem) (repair : RawExpr) (i : Nat) (g : GuardKind) :
    g ∈ stateTags p repair i ↔
      (g = .zeroDiff i ∧ needsDiff p repair i = true) ∨ (g = .zeroElem i ∧ needsElem p repair i = true) := by
  cases hd : needsDiff p repair i <;> cases he : needsElem p repair i <;> simp [stateTags, hd, he]

/-- Exact characterization of the tags returned to dispatch, including their producer indices. -/
theorem mem_guards (p : RepairProblem) (repair : RawExpr) (g : GuardKind) :
    g ∈ guards p repair ↔ match g with
      | .zeroDiff i => i < p.producers.length ∧ needsDiff p repair i = true
      | .zeroElem i => i < p.producers.length ∧ needsElem p repair i = true
      | .zeroExpProducts => ∃ i, i < p.producers.length ∧ needsProduct p repair i = true := by
  cases g <;> simp only [guards, List.mem_append, List.mem_flatMap, List.mem_range, stateTags_mem]
  all_goals split <;> simp_all [List.any_eq_true] <;> grind

/-- Abstract result tags for the guarded sites. No floating-point arithmetic is hidden
inside `finite`; NaN is deliberately *not* equal to itself for the selects. -/
inductive Edge (R : Type) where
  | finite (v : R) | negInf | posInf | nan
  deriving DecidableEq, Repr

namespace Edge

def same [DecidableEq R] : Edge R → Edge R → Bool
  | .finite x, .finite y => decide (x = y)
  | .negInf, .negInf | .posInf, .posInf => true
  | _, _ => false

def isNegInf : Edge R → Bool | .negInf => true | _ => false

end Edge

/-- The emitter can select *after* computing `raw`: an unselected NaN need not
have been avoided. Only an exact matched pair compares the two state bindings. -/
def guardDifference [DecidableEq R] [OfNat R 0] (gs : List GuardKind) (e : RawExpr)
    (ρ : Role → Edge R) (raw : Edge R) : Edge R :=
  if gs.any (fun | .zeroDiff i => difference i e && (ρ (.old i)).same (ρ (.new i)) | _ => false)
  then .finite 0 else raw

def scaledState (i : Nat) (e : RawExpr) : Bool :=
  let base := (splitInv e).map Prod.snd |>.getD e
  (coefficient? (.old i) base).isSome || (coefficient? (.new i) base).isSome

/-- Explicit element subtractions compare the *operands*, not the old and new producer. -/
def guardSub [DecidableEq R] [OfNat R 0] (gs : List GuardKind) (a b : RawExpr)
    (x y raw : Edge R) : Edge R :=
  if gs.any (fun | .zeroDiff i => scaledState i a || scaledState i b | _ => false) && x.same y
  then .finite 0 else raw

/-- In a source expression `old i` names the producer parameter. The element
adapter supplies the *current* running max for it (`next_tuple` in `lower_scan.rs`). -/
def guardElement [OfNat R 0] (gs : List GuardKind) (current : Nat → Edge R) (raw : Edge R) : Edge R :=
  if gs.any (fun | .zeroElem i => (current i).isNegInf | _ => false) then .finite 0 else raw

private def hasProduct (gs : List GuardKind) := gs.any fun | .zeroExpProducts => true | _ => false

private theorem hasProduct_iff (gs : List GuardKind) : hasProduct gs = true ↔ .zeroExpProducts ∈ gs := by
  constructor
  · intro h; obtain ⟨g, hg, h⟩ := List.any_eq_true.mp h; cases g <;> first | contradiction | exact hg
  · intro h; exact List.any_eq_true.mpr ⟨.zeroExpProducts, h, rfl⟩

/-- Return the factors to pass to multiplication. Preserve orientation and do
not regroup nested products; two exp children have no non-exp partner. -/
def productArgs [DecidableEq R] [OfNat R 0] (gs : List GuardKind) (a b : RawExpr)
    (x y : Edge R) : Edge R × Edge R :=
  if hasProduct gs then
    if isExp a && !isExp b && x.same (.finite 0) then (x, .finite 0)
    else if isExp b && !isExp a && y.same (.finite 0) then (.finite 0, y)
    else (x, y)
  else (x, y)

/-- Interpret the guarded multiply with the emitter's multiplication, on the actual selected factors. -/
def guardProduct [DecidableEq R] [OfNat R 0] (gs : List GuardKind) (a b : RawExpr)
    (mul : Edge R → Edge R → Edge R) (x y : Edge R) : Edge R :=
  let args := productArgs gs a b x y
  mul args.1 args.2

open Lean.Grind (Field Ring Semiring CommSemiring IsCharP)
attribute [local instance] Ring.intCast Semiring.natCast

/-- These operators are left parametric: the selects must preserve *any* interpretation of
unrelated nodes (including opaque operators). Only exact neg/add/sub/mul and dyadic literals
are inspected by the cancellation proof. No transcendental or domain assumption is needed. -/
structure Ops (V : Type) where
  un : Unary → V → V
  bin : Binary → V → V → V
  powi : V → Int → V
  select : V → V → V → V

private def unary [Neg R] (I : Ops R) : Unary → R → R
  | .neg => (- ·)
  | op => I.un op

private def binary [Add R] [Sub R] [Mul R] (I : Ops R) : Binary → R → R → R
  | .add => (· + ·) | .sub => (· - ·) | .mul => (· * ·)
  | op => I.bin op

noncomputable def evalFinite [Field R] (I : Ops R) (ρ : Role → R) : RawExpr → R
  | .var r => ρ r
  | .lit m e => (m : R) * 2 ^ e
  | .un op a => unary I op (evalFinite I ρ a)
  | .bin op a b => binary I op (evalFinite I ρ a) (evalFinite I ρ b)
  | .powi a k => I.powi (evalFinite I ρ a) k
  | .select c t f => I.select (evalFinite I ρ c) (evalFinite I ρ t) (evalFinite I ρ f)

/-- The boundary interpretation supplies raw results involving non-finite inputs. In particular,
the proof does not postulate that unguarded `∞ - ∞` or `0 * ∞` equals zero. -/
private def liftOps [Field R] (I : Ops R) (B : Ops (Edge R)) : Ops (Edge R) where
  un op x := match x with | .finite v => .finite (unary I op v) | _ => B.un op x
  bin op x y := match x, y with | .finite v, .finite w => .finite (binary I op v w) | _, _ => B.bin op x y
  powi x k := match x with | .finite v => .finite (I.powi v k) | _ => B.powi x k
  select c t f := match c, t, f with
    | .finite x, .finite y, .finite z => .finite (I.select x y z)
    | _, _, _ => B.select c t f

noncomputable def evalGuarded [Field R] [DecidableEq R] (I : Ops R) (B : Ops (Edge R))
    (gs : List GuardKind) (ρ : Role → Edge R) : RawExpr → Edge R
  | .var r => ρ r
  | .lit m e => .finite ((m : R) * 2 ^ e)
  | .un op a => (liftOps I B).un op (evalGuarded I B gs ρ a)
  | .bin op a b =>
    let x := evalGuarded I B gs ρ a
    let y := evalGuarded I B gs ρ b
    let emit := (liftOps I B).bin op
    let raw := match op with
      | .sub => guardSub gs a b x y (emit x y)
      | .mul => guardProduct gs a b emit x y
      | _ => emit x y
    guardDifference gs (.bin op a b) ρ raw
  | .powi a k => (liftOps I B).powi (evalGuarded I B gs ρ a) k
  | .select c t f => (liftOps I B).select (evalGuarded I B gs ρ c) (evalGuarded I B gs ρ t) (evalGuarded I B gs ρ f)

noncomputable def evalElement [Field R] [DecidableEq R] (I : Ops R) (B : Ops (Edge R))
    (gs : List GuardKind) (ρ : Role → Edge R) (e : RawExpr) : Edge R :=
  guardElement gs (fun i => ρ (.old i)) (evalGuarded I B gs ρ e)

section Finite

open Lean.Grind.Field.NormNum

variable {R : Type} [Field R] [IsCharP R 0] (I : Ops R)

/-- Interpret the canonical dyadic coefficient in the exact finite field. -/
noncomputable def coeffVal (d : _root_.Dyadic) : R := ofRat d.toRat

private theorem coeffVal_lit (m e : Int) : coeffVal (R := R) (litCoeff m e) = (m : R) * 2 ^ e := by
  rw [coeffVal, litCoeff, _root_.Dyadic.toRat_ofIntWithPrec_eq_mul_two_pow, Int.neg_neg, ofRat_mul, ofRat_zpow]
  have two : (ofRat (2 : Rat) : R) = 2 := (ofNat_eq 2).symm
  rw [← intCast_eq, two]

omit [IsCharP R 0] in
private theorem coeffVal_neg (d : _root_.Dyadic) : coeffVal (R := R) (-d) = -coeffVal d := by
  simp only [coeffVal, _root_.Dyadic.toRat_neg, ofRat_neg]

private theorem coeffVal_mul (a b : _root_.Dyadic) : coeffVal (R := R) (a*b) = coeffVal a * coeffVal b := by
  simp only [coeffVal, _root_.Dyadic.toRat_mul, ofRat_mul]

omit [IsCharP R 0] in
private theorem coeffVal_one : coeffVal (R := R) 1 = 1 := by
  change ofRat (1 : Rat) = (1 : R)
  exact (ofNat_eq 1).symm

private theorem literal_sound (e : RawExpr) (ρ : Role → R) (h : literal? e = some c) :
    evalFinite I ρ e = coeffVal c := by
  cases e <;> simp [literal?] at h
  subst c; exact (coeffVal_lit ..).symm

/-- The executable matcher returns the coefficient of the actual input subexpression. -/
theorem coefficient_sound (r : Role) (e : RawExpr) (ρ : Role → R) (h : coefficient? r e = some c) :
    evalFinite I ρ e = coeffVal c * ρ r := by
  induction e generalizing c with
  | var s =>
    by_cases hrs : r = s
    · subst s; simp [coefficient?] at h; subst c; rw [coeffVal_one, Semiring.one_mul]; rfl
    · simp [coefficient?, hrs] at h
  | lit _ _ | powi _ _ _ | select _ _ _ _ _ _ => contradiction
  | un op a ih =>
    cases op <;> try contradiction
    obtain ⟨k, hk, rfl⟩ := Option.map_eq_some_iff.mp h
    change -evalFinite I ρ a = _
    rw [ih hk, coeffVal_neg, Ring.neg_mul]
  | bin op a b ia ib =>
    cases op <;> try contradiction
    change evalFinite I ρ a * evalFinite I ρ b = _
    cases ha : literal? a with
    | some k =>
      simp only [coefficient?, ha, Option.map_eq_some_iff] at h
      obtain ⟨v, hv, rfl⟩ := h
      rw [literal_sound I a ρ ha, ib hv, coeffVal_mul]
      exact (Semiring.mul_assoc ..).symm
    | none =>
      cases hb : literal? b <;> simp only [coefficient?, ha, hb, Option.bind_none, Option.bind_some,
        Option.map_eq_some_iff, reduceCtorEq] at h
      obtain ⟨v, hv, rfl⟩ := h
      rw [ia hv, literal_sound I b ρ hb, coeffVal_mul]; grind only

private theorem cancels_sound (sub : Bool) (r s : Role) (a b : RawExpr) (ρ : Role → R)
    (h : cancels sub r s a b = true) (eq : ρ r = ρ s) :
    (if sub then evalFinite I ρ a - evalFinite I ρ b else evalFinite I ρ a + evalFinite I ρ b) = 0 := by
  cases ha : coefficient? r a <;> cases hb : coefficient? s b <;> simp [cancels, ha, hb] at h
  rw [coefficient_sound I r a ρ ha, coefficient_sound I s b ρ hb, eq]
  cases sub <;> simp_all [coeffVal, _root_.Dyadic.toRat_neg, ofRat_neg] <;> grind only

private theorem opposite_sound (sub : Bool) (i : Nat) (a b : RawExpr) (ρ : Role → R)
    (h : opposite sub i a b = true) (eq : ρ (.old i) = ρ (.new i)) :
    (if sub then evalFinite I ρ a - evalFinite I ρ b else evalFinite I ρ a + evalFinite I ρ b) = 0 := by
  rcases Bool.or_eq_true_iff.mp h with h | h
  · exact cancels_sound I sub _ _ a b ρ h eq
  · exact cancels_sound I sub _ _ a b ρ h eq.symm

omit [IsCharP R 0] in
private theorem splitInv_sound (e : RawExpr) (ρ : Role → R) (h : splitInv e = some (k, x)) :
    evalFinite I ρ e = ρ (.inv k) * evalFinite I ρ x := by
  unfold splitInv at h
  split at h <;> cases h
  · rfl
  · exact CommSemiring.mul_comm ..

private theorem matched_sound (sub : Bool) (i : Nat) (a b : RawExpr) (ρ : Role → R)
    (h : matched sub i a b = true) (eq : ρ (.old i) = ρ (.new i)) :
    (if sub then evalFinite I ρ a - evalFinite I ρ b else evalFinite I ρ a + evalFinite I ρ b) = 0 := by
  rcases Bool.or_eq_true_iff.mp h with direct | scaled
  · exact opposite_sound I sub i a b ρ direct eq
  · cases ha : splitInv a with
    | none => simp [ha] at scaled
    | some f =>
      cases hb : splitInv b with
      | none => simp [ha, hb] at scaled
      | some g =>
        obtain ⟨k, x⟩ := f; obtain ⟨j, y⟩ := g
        simp [ha, hb] at scaled
        obtain ⟨rfl, pair⟩ := scaled

        have zero := opposite_sound I sub i x y ρ pair eq
        rw [splitInv_sound I a ρ ha, splitInv_sound I b ρ hb]
        cases sub <;> simp at zero ⊢ <;> grind only

theorem difference_sound (i : Nat) (e : RawExpr) (ρ : Role → R) (h : difference i e = true)
    (eq : ρ (.old i) = ρ (.new i)) : evalFinite I ρ e = 0 := by
  cases e <;> try contradiction
  rename_i op a b
  cases op <;> try contradiction
  all_goals exact matched_sound I _ i a b ρ h eq

variable [DecidableEq R]

theorem guardDifference_finite (gs : List GuardKind) (e : RawExpr) (ρ : Role → R) :
    guardDifference gs e (fun r => .finite (ρ r)) (.finite (evalFinite I ρ e)) = .finite (evalFinite I ρ e) := by
  unfold guardDifference
  split
  · rename_i h
    obtain ⟨g, _, hg⟩ := List.any_eq_true.mp h
    cases g with
    | zeroDiff i =>
      obtain ⟨hd, eq⟩ := Bool.and_eq_true_iff.mp hg
      rw [difference_sound I i e ρ hd (of_decide_eq_true eq)]
    | _ => contradiction
  · rfl

omit [IsCharP R 0] in
theorem guardSub_finite (gs : List GuardKind) (a b : RawExpr) (x y : R) :
    guardSub gs a b (.finite x) (.finite y) (.finite (x-y)) = .finite (x-y) := by
  simp only [guardSub]
  split
  · rename_i h
    have eq : x = y := of_decide_eq_true (Bool.and_eq_true_iff.mp h).2
    subst y; congr 1; grind only
  · rfl

omit [IsCharP R 0] in
theorem guardProduct_finite (gs : List GuardKind) (a b : RawExpr) (x y : R)
    (mul : Edge R → Edge R → Edge R) (hm : ∀ u v, mul (.finite u) (.finite v) = .finite (u*v)) :
    guardProduct gs a b mul (.finite x) (.finite y) = .finite (x*y) := by
  unfold guardProduct productArgs
  split
  · split
    · rename_i h
      have eq : x = 0 := of_decide_eq_true (Bool.and_eq_true_iff.mp h).2
      simp [eq, hm, Semiring.zero_mul]
    · split
      · rename_i h
        have eq : y = 0 := of_decide_eq_true (Bool.and_eq_true_iff.mp h).2
        simp [eq, hm, Semiring.mul_zero]
      · exact hm x y
  · exact hm x y

/-- Whole-tree composition: every guarded node preserves the exact finite value, including
inside unsupported operators or unselected branches. The boundary callbacks are arbitrary. -/
theorem evalGuarded_finite (B : Ops (Edge R)) (gs : List GuardKind) (ρ : Role → R) (e : RawExpr) :
    evalGuarded I B gs (fun r => .finite (ρ r)) e = .finite (evalFinite I ρ e) := by
  induction e with
  | var _ | lit _ _ => rfl
  | un _ _ ih | powi _ _ ih => simp only [evalGuarded, ih]; rfl
  | select _ _ _ hc ht hf => simp only [evalGuarded, hc, ht, hf]; rfl
  | bin op a b ha hb =>
    simp only [evalGuarded, ha, hb]
    refine Eq.trans ?_ (guardDifference_finite I gs (.bin op a b) ρ)
    apply congrArg (guardDifference gs (.bin op a b) _)
    cases op <;> first | rfl | exact guardSub_finite .. | exact guardProduct_finite _ _ _ _ _ _ (fun _ _ => rfl)

end Finite

theorem guardElement_finite [OfNat R 0] (gs : List GuardKind) (m : Nat → R) (raw : Edge R) :
    guardElement gs (fun i => .finite (m i)) raw = raw := by
  have hn (g : GuardKind) : (match g with | .zeroElem i => (Edge.finite (m i)).isNegInf | _ => false) = false := by
    cases g <;> rfl
  simp [guardElement, hn]

/-- Finite equivalence for the actual pair of trees and tag list delivered to the adapter. -/
theorem synthesized_finite [Field R] [IsCharP R 0] [DecidableEq R] (I : Ops R) (B : Ops (Edge R))
    (p : RepairProblem) (repair : RawExpr) (ρ : Role → R) :
    let gs := guards p repair
    let env := fun r => Edge.finite (ρ r)
    evalGuarded I B gs env repair = .finite (evalFinite I ρ repair) ∧
    evalElement I B gs env p.source = .finite (evalFinite I ρ p.source) := by
  exact ⟨evalGuarded_finite .., (guardElement_finite ..).trans (evalGuarded_finite ..)⟩

/-- Covers both `-∞ - -∞` and `+∞ - +∞` even if the raw subtree produced NaN. -/
theorem guardDifference_boundary [DecidableEq R] [OfNat R 0] (gs : List GuardKind) (e : RawExpr)
    (ρ : Role → Edge R) (raw : Edge R) (tag : .zeroDiff i ∈ gs) (site : difference i e = true)
    (equalInf : (ρ (.old i) = .negInf ∧ ρ (.new i) = .negInf) ∨
                (ρ (.old i) = .posInf ∧ ρ (.new i) = .posInf)) :
    guardDifference gs e ρ raw = .finite 0 := by
  unfold guardDifference
  apply ite_eq_left_iff.mpr; intro h
  exfalso; apply h; apply List.any_eq_true.mpr
  refine ⟨.zeroDiff i, tag, ?_⟩; rcases equalInf with h | h <;> simp [site, h.1, h.2, Edge.same]

theorem guardSub_boundary [DecidableEq R] [OfNat R 0] (gs : List GuardKind) (a b : RawExpr)
    (x y raw : Edge R) (tag : .zeroDiff i ∈ gs) (site : (scaledState i a || scaledState i b) = true)
    (eq : x.same y = true) : guardSub gs a b x y raw = .finite 0 := by
  have hit : gs.any (fun | .zeroDiff j => scaledState j a || scaledState j b | _ => false) = true :=
    List.any_eq_true.mpr ⟨.zeroDiff i, tag, site⟩
  simp [guardSub, hit, eq]

theorem guardElement_boundary [OfNat R 0] (gs : List GuardKind) (m : Nat → Edge R) (raw : Edge R)
    (tag : .zeroElem i ∈ gs) (empty : m i = .negInf) : guardElement gs m raw = .finite 0 := by
  unfold guardElement
  have hit : gs.any (fun | .zeroElem k => (m k).isNegInf | _ => false) = true :=
    List.any_eq_true.mpr ⟨.zeroElem i, tag, by simp [empty, Edge.isNegInf]⟩
  simp [hit]

/-- The other argument can be either infinity or even NaN. Only the local law
`0 * 0 = 0` is needed, not the false IEEE law `0 * anything = 0`. -/
theorem guardProduct_boundary [DecidableEq R] [OfNat R 0] (gs : List GuardKind) (a b : RawExpr)
    (mul : Edge R → Edge R → Edge R) (h00 : mul (.finite 0) (.finite 0) = .finite 0)
    (tag : .zeroExpProducts ∈ gs) (x y : Edge R)
    (underflow : (isExp a = true ∧ isExp b = false ∧ x = .finite 0) ∨
                 (isExp b = true ∧ isExp a = false ∧ y = .finite 0)) :
    guardProduct gs a b mul x y = .finite 0 := by
  have enabled := (hasProduct_iff gs).mpr tag
  rcases underflow with ⟨ha, hb, rfl⟩ | ⟨hb, ha, rfl⟩ <;>
    simp [guardProduct, productArgs, enabled, ha, hb, Edge.same, h00]

/-- Boundary behavior of a matched node in the compositional interpreter. This is a
local guarantee: it says nothing about NaNs produced by unrelated enclosing nodes. -/
theorem evalGuarded_equalInf [Field R] [DecidableEq R] (I : Ops R) (B : Ops (Edge R))
    (gs : List GuardKind) (ρ : Role → Edge R) (e : RawExpr) (tag : .zeroDiff i ∈ gs)
    (site : difference i e = true) (eq : (ρ (.old i) = .negInf ∧ ρ (.new i) = .negInf) ∨
      (ρ (.old i) = .posInf ∧ ρ (.new i) = .posInf)) : evalGuarded I B gs ρ e = .finite 0 := by
  cases e <;> try contradiction
  exact guardDifference_boundary _ _ _ _ tag site eq

theorem evalElement_empty [Field R] [DecidableEq R] (I : Ops R) (B : Ops (Edge R))
    (p : RepairProblem) (repair : RawExpr) (ρ : Role → Edge R) (tag : .zeroElem i ∈ guards p repair)
    (empty : ρ (.old i) = .negInf) : evalElement I B (guards p repair) ρ p.source = .finite 0 :=
  guardElement_boundary _ _ _ tag empty

/-- The sentinel test is precise when this producer is the maximum of these very rows.
`none` here means a masked score, not a finite score that happens to be very negative. -/
def prefixMax [Max R] (scores : List (Option R)) : Edge R :=
  match (scores.filterMap id).max? with | none => .negInf | some x => .finite x

theorem prefixMax_empty_iff [Max R] (scores : List (Option R)) :
    prefixMax scores = .negInf ↔ ∀ x ∈ scores, x = none := by
  have h : (scores.filterMap id).max? = none ↔ ∀ x ∈ scores, x = none :=
    List.max?_eq_none_iff.trans List.filterMap_eq_nil_iff
  rw [← h]; unfold prefixMax; cases (scores.filterMap id).max? <;> simp

theorem evalElement_masked_prefix [Field R] [DecidableEq R] [Max R] (I : Ops R) (B : Ops (Edge R))
    (p : RepairProblem) (repair : RawExpr) (ρ : Role → Edge R) (tag : .zeroElem i ∈ guards p repair)
    (scores : List (Option R)) (samePrefix : ρ (.old i) = prefixMax scores) (masked : ∀ x ∈ scores, x = none) :
    evalElement I B (guards p repair) ρ p.source = .finite 0 :=
  evalElement_empty I B p repair ρ tag (samePrefix.trans ((prefixMax_empty_iff scores).mpr masked))

theorem evalGuarded_zeroProduct [Field R] [DecidableEq R] (I : Ops R) (B : Ops (Edge R))
    (gs : List GuardKind) (ρ : Role → Edge R) (a b : RawExpr) (tag : .zeroExpProducts ∈ gs)
    (underflow : (isExp a = true ∧ isExp b = false ∧ evalGuarded I B gs ρ a = .finite 0) ∨
                 (isExp b = true ∧ isExp a = false ∧ evalGuarded I B gs ρ b = .finite 0)) :
    evalGuarded I B gs ρ (.bin .mul a b) = .finite 0 := by
  have hit := guardProduct_boundary gs a b ((liftOps I B).bin .mul)
    (congrArg Edge.finite (Semiring.zero_mul (0 : R))) tag _ _ underflow
  simp [evalGuarded, hit, guardDifference]

end Guard
end NeptuneCAS
