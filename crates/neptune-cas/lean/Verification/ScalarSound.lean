import Define.ScalarSemantics
import Verification.Scalar
import Verification.DomainPos
import Verification.RatTransRing

/-! Exact finite-real soundness of the submitted scalar recipe. -/
namespace NeptuneCAS
namespace Scalar

open Lean.Grind

variable {R : Type} [ExactReal R]

private theorem eval_on {f : Role → Bool} {σ ρ : Role → R} (e : RawExpr)
    (hp : e.allRoles f = true) (hag : ∀ r, f r = true → σ r = ρ r) : e.eval σ = e.eval ρ := by
  induction e with
  | var r => exact hag r hp
  | lit _ _ => rfl
  | un op x ih => simp_all [RawExpr.allRoles, RawExpr.eval]
  | bin op x y ix iy => simp_all [RawExpr.allRoles, RawExpr.eval]
  | powi x k ih => simp_all [RawExpr.allRoles, RawExpr.eval]
  | select c t f ic it iff' => simp_all [RawExpr.allRoles, RawExpr.eval]

private noncomputable def Recipe.run {k} (q : Recipe k) (ρ : Role → R) (t : R) : R :=
  match q with
  | .sumScale s => t * s.eval ρ
  | .prodId => t
  | .maxAffine s b | .minAffine s b => t * s.eval ρ + b.eval ρ

private theorem eval_scaleBy (s t : RawExpr) (ρ : Role → R) :
    (scaleBy s t).eval ρ = t.eval ρ * s.eval ρ := by
  unfold scaleBy; split
  · subst s
    simp [one, RawExpr.eval, Dyadic.value, Ring.intCast_one, Field.zpow_zero, Semiring.mul_one]
  · rfl

private theorem eval_shiftBy (b t : RawExpr) (ρ : Role → R) :
    (shiftBy b t).eval ρ = t.eval ρ + b.eval ρ := by
  unfold shiftBy; split
  · subst b
    simp [zero, RawExpr.eval, Dyadic.value, Ring.intCast_zero, Semiring.zero_mul, Semiring.add_zero]
  · rfl

private theorem Recipe.eval_plug {k} (q : Recipe k) (e : RawExpr) (ρ : Role → R) :
    (q.plug e).eval ρ = q.run ρ (e.eval ρ) := by
  cases q <;> simp only [Recipe.plug, Recipe.run, eval_scaleBy, eval_shiftBy]

private theorem Recipe.run_congr {k n} (q : Recipe k) (hp : q.pureParams n = true)
    {σ ρ : Role → R} (hag : ∀ r, paramRole n r = true → σ r = ρ r) (t : R) :
    q.run σ t = q.run ρ t := by
  cases q with
  | prodId => rfl
  | sumScale s => exact congrArg (t * ·) (eval_on s hp hag)
  | maxAffine s b | minAffine s b =>
    obtain ⟨hs, hb⟩ := Bool.and_eq_true_iff.mp hp
    change t * s.eval σ + b.eval σ = t * s.eval ρ + b.eval ρ
    rw [eval_on s hs hag, eval_on b hb hag]

private theorem Recipe.eval_acc {k n} (q : Recipe k) (hp : q.pureParams n = true)
    (ρ : Role → R) (t : R) : (q.plug (.var .acc)).eval (scalarAccEnv ρ t) = q.run ρ t := by
  rw [q.eval_plug]
  exact q.run_congr hp (by intro r h; cases r <;> simp_all [paramRole, scalarAccEnv]) t

private def Recipe.OrderAt {k} (q : Recipe k) (ρ : Role → R) : Prop :=
  match q with
  | .maxAffine s _ | .minAffine s _ => 0 < s.eval ρ
  | _ => True

private theorem Recipe.orderAt_of_valid {k n ctx} (q : Recipe k) (hp : q.pureParams n = true)
    (ho : q.orderOK ctx = true) {σ ρ : Role → R} (hv : ValidEnv ctx σ)
    (hag : ∀ r, paramRole n r = true → σ r = ρ r) : q.OrderAt ρ := by
  cases q with
  | sumScale _ | prodId => trivial
  | maxAffine s b | minAffine s b =>
    change 0 < s.eval ρ
    rw [← eval_on s (Bool.and_eq_true_iff.mp hp).1 hag]
    exact positive_sound hv ho

private theorem extFold_map {α : Type u} (op : α → α → α) (f : α → α)
    (hf : ∀ x y, f (op x y) = op (f x) (f y)) (xs : List α) :
    (extFold op xs).map f = extFold op (xs.map f) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.map_cons, extFold, ← ih]
    cases extFold op xs with
    | none => rfl
    | some y => exact congrArg some (hf x y)

private theorem pick_affine [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    (upper : Bool) (s b : R) (hs : 0 < s) (x y : R) :
    pick upper x y * s + b = pick upper (x * s + b) (y * s + b) := by
  classical
  have transport : x * s + b ≤ y * s + b ↔ x ≤ y :=
    (OrderedAdd.add_le_left_iff b).symm.trans (Field.IsOrdered.mul_le_mul_iff_of_pos_right hs)
  simp only [pick, transport]
  split <;> cases upper <;> rfl

private theorem sum_scale (s : R) (xs : List R) :
    xs.foldr (· + ·) 0 * s = (xs.map (· * s)).foldr (· + ·) 0 := by
  induction xs with
  | nil => exact Semiring.zero_mul s
  | cons x xs ih => simp only [List.map_cons, List.foldr_cons, Semiring.right_distrib, ih]

private theorem Recipe.fold_map [Std.LawfulOrderLT R] [Std.IsLinearOrder R] [OrderedRing R]
    {k} (q : Recipe k) (ρ : Role → R) (xs : List R)
    (ho : xs ≠ [] → q.OrderAt ρ) :
    (scalarFold k xs).map (q.run ρ) = scalarFold k (xs.map (q.run ρ)) := by
  cases q with
  | sumScale s => exact congrArg some (sum_scale (s.eval ρ) xs)
  | prodId =>
    change some (xs.foldr (· * ·) 1) = some ((xs.map id).foldr (· * ·) 1)
    rw [List.map_id]
  | maxAffine s b | minAffine s b =>
    cases xs with
    | nil => rfl
    | cons x xs => exact extFold_map _ _ (pick_affine _ _ _ (ho (by simp))) _

private theorem result_recipe {p : RepairProblem} {src : CheckedSource p} {q : Recipe p.consumer}
    {h : RawExpr} (ok : verifyScalar p src q = .ok h) :
    ∃ _ : CheckedRecipe p q, q.plug (.var .acc) = h := by
  cases hc : checkRecipe p q with
  | error reason => simp [verifyScalar, hc, Except.map] at ok
  | ok c => exact ⟨c, by simpa [verifyScalar, hc, Except.map] using ok⟩

end Scalar

/-- Every accepted scalar recipe targets Sum, Prod, Max, or Min. -/
theorem verifyScalar_not_mean {p : RepairProblem} {sourceOK : Scalar.CheckedSource p}
    {q : Scalar.Recipe p.consumer} {h : RawExpr} (_ok : verifyScalar p sourceOK q = .ok h) :
    p.consumer ≠ .mean := by
  intro he
  rw [he] at q
  cases q

/-- Domain checking includes both unsimplified sources and the emitted program. -/
theorem verifyScalar_domainOK {p : RepairProblem} {sourceOK : Scalar.CheckedSource p}
    {q : Scalar.Recipe p.consumer} {h : RawExpr} (ok : verifyScalar p sourceOK q = .ok h) :
    domainOK p.domains p.source = true ∧ domainOK p.domains p.source.atNew = true ∧
      domainOK p.domains h = true := by
  obtain ⟨c, rfl⟩ := Scalar.result_recipe ok
  obtain ⟨hs, hn⟩ := Bool.and_eq_true_iff.mp sourceOK.domains
  exact ⟨hs, hn, c.repairDomain⟩

/-- Single-row replacement, for the expression actually returned to the caller. -/
theorem verifyScalar_replaces {R : Type} [ExactReal R] {p : RepairProblem}
    {sourceOK : Scalar.CheckedSource p} {q : Scalar.Recipe p.consumer} {h : RawExpr}
    (ok : verifyScalar p sourceOK q = .ok h) {ρ : Role → R} (hv : ValidEnv p.domains ρ) :
    h.eval (scalarAccEnv ρ (p.source.eval ρ)) = p.source.atNew.eval ρ := by
  obtain ⟨c, rfl⟩ := Scalar.result_recipe ok
  rw [q.eval_acc c.pureParams, ← q.eval_plug]
  exact ratEq_sound hv c.replacement

/-- The returned repair refines recomputation over any finite list in a linearly ordered
exact-real field. Each row must satisfy the declared domains. On empty input extrema
are absent, Sum applies the repair to zero, and Prod applies it to one. -/
theorem verifyScalar_refines {R : Type} [ExactReal R] [Std.LawfulOrderLT R] [Std.IsLinearOrder R]
    [Lean.Grind.OrderedRing R] {p : RepairProblem} {sourceOK : Scalar.CheckedSource p}
    {q : Scalar.Recipe p.consumer} {h : RawExpr} (ok : verifyScalar p sourceOK q = .ok h)
    (ρ : Role → R) (rows : List (Nat → R))
    (valid : ∀ row ∈ rows, ValidEnv p.domains (scalarRowEnv ρ row)) :
    (scalarFold p.consumer (rows.map fun row => p.source.eval (scalarRowEnv ρ row))).map
        (fun t => h.eval (scalarAccEnv ρ t)) =
      scalarFold p.consumer (rows.map fun row => p.source.atNew.eval (scalarRowEnv ρ row)) := by
  obtain ⟨c, rfl⟩ := Scalar.result_recipe ok
  have agree (row : Nat → R) : ∀ r, Scalar.paramRole p.producers.length r = true →
      scalarRowEnv ρ row r = ρ r := by
    intro r hr; cases r <;> simp_all [scalarRowEnv, Scalar.paramRole]
  simp only [q.eval_acc c.pureParams]
  rw [q.fold_map]
  · apply congrArg (scalarFold p.consumer)
    rw [List.map_map]
    apply List.map_congr_left
    intro row hm
    simp only [Function.comp_apply, ← q.run_congr c.pureParams (agree row),
      ← q.eval_plug]
    exact ratEq_sound (valid row hm) c.replacement
  · intro nonempty
    cases rows with
    | nil => exact (nonempty rfl).elim
    | cons row rest =>
      exact q.orderAt_of_valid c.pureParams c.orderOK (valid row (.head _)) (agree row)

end NeptuneCAS
