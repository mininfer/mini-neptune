import Define.RatTransRing
import Verification.DomainPos
import Lean.Data.RArray

/-! Soundness of bounded rational-polynomial comparison in an exact-real environment. -/

namespace NeptuneCAS
namespace RatTransRing

open Lean.Grind (Field Ring Semiring CommSemiring)
attribute [local instance] Ring.intCast Semiring.natCast

private abbrev Ctx := Lean.Grind.CommRing.Context

private noncomputable abbrev Piece.val [Field R] (a : Piece) (c : Ctx R) := a.expr.denote c

private theorem val_one [Field R] (c : Ctx R) : Piece.one.val c = 1 := Ring.intCast_one

private theorem val_isOne [Field R] (c : Ctx R) {e : Expr} (h : isOne e) : e.denote c = 1 := by
  cases e <;> try contradiction
  rename_i k
  have hk : k = 1 := eq_of_beq h
  subst k
  exact Ring.intCast_one

private theorem val_mul [Field R] (c : Ctx R) (a b : Piece) :
    (a.mul b).val c = a.val c * b.val c := by
  unfold Piece.mul
  split
  · rename_i h; rw [show a.val c = 1 from val_isOne c h, Semiring.one_mul]
  split
  · rename_i h; rw [show b.val c = 1 from val_isOne c h, Semiring.mul_one]
  · rfl

private theorem val_pow [Field R] (c : Ctx R) (a : Piece) (n : Nat) :
    (a.pow n).val c = a.val c ^ n := by
  unfold Piece.pow
  split
  · rename_i h; simp only [beq_iff_eq] at h; subst n; rw [val_one, Semiring.pow_zero]
  split
  · rename_i h; rcases Bool.or_eq_true_iff.mp h with h | h
    · simp only [beq_iff_eq] at h; subst n; rw [Semiring.pow_one]
    · rw [show a.val c = 1 from val_isOne c h, Semiring.one_pow]
  · rfl

private structure Models [Field R] (c : Ctx R) (q : Frac) (x : R) : Prop where
  nz : q.den.val c ≠ 0
  eqn : x * q.den.val c = q.num.val c

private theorem mulNZ [Field R] {x y : R} (hx : x ≠ 0) (hy : y ≠ 0) : x * y ≠ 0 :=
  fun h => (Field.of_mul_eq_zero h).elim hx hy

private theorem models_piece [Field R] (c : Ctx R) (p : Piece) : Models c (.ofPiece p) (p.val c) :=
  ⟨by change Piece.one.val c ≠ 0; rw [val_one]; exact Ne.symm Field.zero_ne_one,
   by change p.val c * Piece.one.val c = p.val c; rw [val_one, Semiring.mul_one]⟩

section
private variable {R : Type u} [Field R] {c : Ctx R} {a b : Frac} {x y : R}

private theorem Models.neg (ha : Models c a x) : Models c a.neg (-x) := by
  refine ⟨ha.nz, ?_⟩
  change -x * a.den.val c = -a.num.val c
  rw [Ring.neg_mul, ha.eqn]

private theorem Models.add (ha : Models c a x) (hb : Models c b y) :
    Models c (a.sum .add b) (x + y) := by
  refine ⟨by change (a.den.mul b.den).val c ≠ 0; rw [val_mul]; exact mulNZ ha.nz hb.nz, ?_⟩
  change (x + y) * (a.den.mul b.den).val c = (a.num.mul b.den).val c + (b.num.mul a.den).val c
  simp only [val_mul, ← ha.eqn, ← hb.eqn]
  grind only

private theorem Models.sub (ha : Models c a x) (hb : Models c b y) :
    Models c (a.sum .sub b) (x - y) := by
  refine ⟨by change (a.den.mul b.den).val c ≠ 0; rw [val_mul]; exact mulNZ ha.nz hb.nz, ?_⟩
  change (x - y) * (a.den.mul b.den).val c = (a.num.mul b.den).val c - (b.num.mul a.den).val c
  simp only [val_mul, ← ha.eqn, ← hb.eqn]
  grind only

private theorem Models.mul (ha : Models c a x) (hb : Models c b y) : Models c (a.mul b) (x * y) := by
  refine ⟨by change (a.den.mul b.den).val c ≠ 0; rw [val_mul]; exact mulNZ ha.nz hb.nz, ?_⟩
  change x * y * (a.den.mul b.den).val c = (a.num.mul b.num).val c
  simp only [val_mul, ← ha.eqn, ← hb.eqn]
  grind only

private theorem Models.inv (ha : Models c a x) (hx : x ≠ 0) : Models c a.inv x⁻¹ := by
  constructor
  · change a.num.val c ≠ 0; rw [← ha.eqn]; exact mulNZ hx ha.nz
  · change x⁻¹ * a.num.val c = a.den.val c
    rw [← ha.eqn, ← Semiring.mul_assoc, Field.inv_mul_cancel hx, Semiring.one_mul]

private theorem Models.pow (ha : Models c a x) (n : Nat) : Models c (a.pow n) (x ^ n) := by
  constructor
  · change (a.den.pow n).val c ≠ 0; rw [val_pow]; exact fun h => ha.nz (Field.of_pow_eq_zero _ _ h)
  · change x ^ n * (a.den.pow n).val c = (a.num.pow n).val c
    rw [val_pow, val_pow, ← CommSemiring.mul_pow, ha.eqn]

private theorem compareFrac_sound (ha : Models c a x) (hb : Models c b y) (h : compareFrac a b) :
    x = y := by
  have hp := Lean.Grind.CommRing.Expr.eq_of_toPoly_eq c _ _ (Bool.and_eq_true_iff.mp h).2
  change (a.num.mul b.den).val c = (b.num.mul a.den).val c at hp
  simp only [val_mul, ← ha.eqn, ← hb.eqn, Semiring.mul_assoc] at hp
  rw [CommSemiring.mul_comm (b.den.val c) (a.den.val c)] at hp
  have hn := mulNZ ha.nz hb.nz
  have ht := congrArg (fun z => z * (a.den.val c * b.den.val c)⁻¹) hp
  simpa only [Semiring.mul_assoc, Field.mul_inv_cancel hn, Semiring.mul_one] using ht

end

private inductive Interp [Field R] (v : α → R) : Form α → R → Prop where
  | atom (a : α) : Interp v (.atom a) (v a)
  | coeff (k : Int) : Interp v (.coeff k) (k : R)
  | neg : Interp v a x → Interp v (.neg a) (-x)
  | add : Interp v a x → Interp v b y → Interp v (.add a b) (x + y)
  | sub : Interp v a x → Interp v b y → Interp v (.sub a b) (x - y)
  | mul : Interp v a x → Interp v b y → Interp v (.mul a b) (x * y)
  | inv : Interp v a x → (ok = true → x ≠ 0) → Interp v (.inv ok a) x⁻¹
  | pow : Interp v a x → (n : Nat) → Interp v (.pow a n) (x ^ n)

private def context (atoms : List α) (ne : 0 < atoms.length) (v : α → R) : Ctx R :=
  Lean.RArray.ofFn (fun i : Fin atoms.length => v atoms[i]) ne

private theorem reify_sound [Field R] [DecidableEq α] (atoms : List α) (ne : 0 < atoms.length)
    {v : α → R} {t : Form α} {x : R} (ht : Interp v t x) {q : Frac}
    (h : reify atoms t = some q) : Models (context atoms ne v) q x := by
  induction ht generalizing q with
  | atom a =>
    obtain ⟨i, hi, rfl⟩ := Option.map_eq_some_iff.mp h
    have hv : atoms[i] = a := of_decide_eq_true (List.findFinIdx?_eq_some_iff.mp hi).1
    have he : (Piece.var i.val).val (context atoms ne v) = v a := by
      change (Lean.RArray.ofFn _ ne).get i.val = v a
      rw [Lean.RArray.get_ofFn, hv]
    rw [← he]
    exact models_piece _ _
  | coeff k => cases h; exact models_piece _ _
  | neg _ ih =>
    obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp h
    exact (ih hp).neg
  | pow _ n ih =>
    obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp h
    exact (ih hp).pow n
  | inv _ hn ih =>
    simp only [reify] at h
    split at h <;> try contradiction
    next hok =>
      obtain ⟨p, hp, rfl⟩ := Option.map_eq_some_iff.mp h
      exact (ih hp).inv (hn hok)
  | add _ _ ihx ihy | sub _ _ ihx ihy | mul _ _ ihx ihy =>
    obtain ⟨p, hp, hmap⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.mp hmap
    first | exact (ihx hp).add (ihy hr) | exact (ihx hp).sub (ihy hr) | exact (ihx hp).mul (ihy hr)

private theorem checkForms_sound [Field R] [DecidableEq α] {v : α → R} {a b : Form α} {x y : R}
    (ha : Interp v a x) (hb : Interp v b y) (seed : α) (h : checkForms seed a b) : x = y := by
  simp only [checkForms] at h
  split at h <;> try contradiction
  next p q hp hq =>
    exact compareFrac_sound (reify_sound _ (by simp) ha hp) (reify_sound _ (by simp) hb hq) h

private theorem intPow_sound [Field R] {v : α → R} {t : Form α} {x : R} (ht : Interp v t x)
    (ok : Unit → Bool) (hn : ok () = true → x ≠ 0) (k : Int) : Interp v (intPow t ok k) (x ^ k) := by
  cases k with
  | ofNat n =>
    change Interp v (.pow t n) (x ^ (n : Int))
    rw [Field.zpow_natCast]; exact ht.pow n
  | negSucc n =>
    change Interp v (.inv (ok ()) (.pow t (n+1))) (x ^ (-((n+1 : Nat) : Int)))
    rw [Field.zpow_neg, Field.zpow_natCast]
    exact .inv (ht.pow _) fun h hp => hn h (Field.of_pow_eq_zero _ _ hp)

private noncomputable abbrev evalAt [ExactReal R] (ρ : Role → R) (a : RawExpr) := a.eval ρ

private theorem exp_pair [ExactReal R] (x : R) : ExactReal.exp (-x) * ExactReal.exp x = 1 := by
  rw [← ExactReal.exp_add, Lean.Grind.AddCommGroup.neg_add_cancel, ExactReal.exp_zero]

private theorem expNZ [ExactReal R] (x : R) : ExactReal.exp x ≠ 0 := by
  intro h
  have hp := exp_pair x
  rw [h, Semiring.mul_zero] at hp
  exact Field.zero_ne_one hp

private theorem smallScale?_sound [ExactReal R] (ρ : Role → R) {a : RawExpr} {n : Nat}
    (h : smallScale? a = some n) : a.eval ρ = (n : R) := by
  unfold smallScale? at h
  split at h <;> try contradiction
  next =>
    split at h <;> cases h
    change _ * (2 : R) ^ (0 : Int) = _
    rw [Field.zpow_zero, Semiring.mul_one]
    exact Ring.intCast_natCast _

private theorem exp_nat_mul [ExactReal R] (n : Nat) (x : R) :
    ExactReal.exp ((n : R) * x) = ExactReal.exp x ^ n := by
  induction n with
  | zero => rw [Semiring.natCast_zero, Semiring.zero_mul, ExactReal.exp_zero, Semiring.pow_zero]
  | succ n ih =>
    rw [Semiring.natCast_succ, Semiring.right_distrib, Semiring.one_mul, ExactReal.exp_add, ih,
      Semiring.pow_succ]

private theorem lowerExp_sound [ExactReal R] (ρ : Role → R) (t : RawExpr) :
    Interp (evalAt ρ) (lowerExp t) (ExactReal.exp (t.eval ρ)) := by
  induction t with
  | var | powi | select => exact .atom _
  | lit m e =>
    cases m with
    | negSucc _ => exact .atom _
    | ofNat n =>
      cases n with
      | succ _ => exact .atom _
      | zero =>
        have hz : (RawExpr.lit 0 e).eval ρ = 0 := by
          simp [RawExpr.eval, Dyadic.value, Ring.intCast_zero, Semiring.zero_mul]
        change Interp _ (.coeff 1) (ExactReal.exp ((RawExpr.lit 0 e).eval ρ))
        rw [hz, ExactReal.exp_zero]
        exact (Ring.intCast_one (α := R)) ▸ (Interp.coeff (v := evalAt ρ) 1)
  | un op a ha =>
    cases op <;> try exact .atom _
    change Interp _ (.inv true _) (ExactReal.exp (-a.eval ρ))
    rw [Field.eq_inv_of_mul_eq_one (exp_pair (a.eval ρ))]
    exact .inv ha (fun _ => expNZ _)
  | bin op a b ha hb =>
    cases op <;> try exact .atom _
    · change Interp _ (.mul _ _) (ExactReal.exp (a.eval ρ + b.eval ρ))
      rw [ExactReal.exp_add]; exact .mul ha hb
    · change Interp _ (.mul _ _) (ExactReal.exp (a.eval ρ - b.eval ρ))
      rw [Lean.Grind.AddCommGroup.sub_eq_add_neg, ExactReal.exp_add,
        Field.eq_inv_of_mul_eq_one (exp_pair (b.eval ρ))]
      exact .mul ha (.inv hb (fun _ => expNZ _))
    · change Interp _ (lowerExp (.bin .mul a b)) (ExactReal.exp (a.eval ρ * b.eval ρ))
      cases hl : smallScale? a with
      | some n =>
        simp only [lowerExp, hl]; rw [smallScale?_sound ρ hl, exp_nat_mul]; exact hb.pow n
      | none =>
        cases hr : smallScale? b with
        | some n =>
          simp only [lowerExp, hl, hr]
          rw [smallScale?_sound ρ hr, CommSemiring.mul_comm (a.eval ρ), exp_nat_mul]; exact ha.pow n
        | none => simp only [lowerExp, hl, hr]; exact .atom _

private theorem lower_sound [ExactReal R] {ctx : Domains} {ρ : Role → R} (hc : ValidEnv ctx ρ)
    (t : RawExpr) : Interp (evalAt ρ) (lower ctx t) (t.eval ρ) := by
  induction t with
  | var | select => exact .atom _
  | lit m e =>
    have castTwo : ((2 : Int) : R) = (2 : R) := Ring.intCast_ofNat 2
    have h₂ : Interp (evalAt ρ) (.coeff 2) (2 : R) := by rw [← castTwo]; exact .coeff 2
    change Interp _ (.mul _ _) ((m : R) * (2 : R) ^ e)
    apply Interp.mul (.coeff m)
    apply intPow_sound h₂
    intro h
    have hbase : (RawExpr.lit 2 0).eval ρ ≠ 0 := nonZero_sound hc h
    change ((2 : Int) : R) * (2 : R) ^ (0 : Int) ≠ 0 at hbase
    rwa [castTwo, Field.zpow_zero, Semiring.mul_one] at hbase
  | un op a ha =>
    cases op with
    | neg => exact ha.neg
    | recip => exact .inv ha (nonZero_sound hc)
    | exp => exact lowerExp_sound ρ a
    | sqrt | rsqrt | ln | abs | «opaque» => exact .atom _
  | bin op a b ha hb =>
    cases op with
    | add => exact ha.add hb
    | sub => exact ha.sub hb
    | mul => exact ha.mul hb
    | div =>
      change Interp _ (.mul _ _) (a.eval ρ / b.eval ρ)
      rw [Field.div_eq_mul_inv]; exact .mul ha (.inv hb (nonZero_sound hc))
    | max | min | lt | le | «opaque» => exact .atom _
  | powi a k ha => exact intPow_sound ha _ (nonZero_sound hc) k

end RatTransRing

open RatTransRing in
theorem ratEq_sound [ExactReal R] {ctx : Domains} {ρ : Role → R} {a b : RawExpr}
    (hc : ValidEnv ctx ρ) (h : ratEq ctx a b = true) : a.eval ρ = b.eval ρ := by
  unfold ratEq at h
  split at h <;> try contradiction
  exact checkForms_sound (lower_sound hc a) (lower_sound hc b) _ h

end NeptuneCAS
