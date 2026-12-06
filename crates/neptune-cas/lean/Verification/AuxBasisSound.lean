import Verification.AuxBasis
import Define.AuxBasisSemantics
import Verification.RatTransRing

/-!
# Arbitrary-block semantics of `verifyAux`

`BlockFacts` describes the data the IR adapter must actually supply: an old accumulator, the
counts it marks exact, and the same-slice `Mean`/`Sum` readouts. There is no hypothesis about a
repair, a polynomial decomposition, a synthetic moment, or independence of different columns.
A max anchor is only a change of variables: its max property isn't needed for this identity.
-/

namespace NeptuneCAS

theorem planAux_consumer {candidate : AuxBasis.Draft} {p : RepairProblem} {result : AuxPlan}
    (h : verifyAux p candidate = .ok result) :
    p.consumer = .sum := by
  by_cases hk : p.consumer = .sum
  · exact hk
  · simp [verifyAux, AuxBasis.checkSource, hk] at h

namespace AuxBasis

private theorem notNeeds (h : checkCandidate p c = .ok (.needs rs)) : False := by
  unfold checkCandidate at h
  split at h <;> first | contradiction | skip
  split at h <;> first | contradiction | skip
  split at h <;> cases h

/-- Every member of the actual returned list strictly descends, including when re-planned in
its own anchor basis. The labels on the request agree with that child's recomputed degree. -/
theorem needs_decreases {candidate : Draft} {p : RepairProblem} {rs : List AuxReq}
    (h : verifyAux p candidate = .ok (.needs rs)) :
    rs ≠ [] ∧ ∃ d, sourceDegree p = some d ∧ ∀ r ∈ rs,
      sourceDegree (child p r) = some (r.centeredDeg,r.totalDeg) ∧
      (r.centeredDeg < d.1 ∨ (r.centeredDeg = d.1 ∧ r.totalDeg < d.2)) ∧
      sourceRank (child p r) < sourceRank p := by
  unfold verifyAux at h
  split at h <;> try contradiction
  cases candidate with
  | solved _ => exact False.elim (notNeeds h)
  | needs pending =>
    change checkNeeds p pending = .ok (.needs rs) at h
    unfold checkNeeds at h
    split at h <;> try contradiction
    next d hd =>
      split at h <;> try contradiction
      next hg =>
        cases h
        obtain ⟨hok,hall⟩ := Bool.and_eq_true_iff.mp hg
        have hne := (Bool.and_eq_true_iff.mp hok).1
        refine ⟨by simpa using hne, d, hd, ?_⟩
        intro r hr
        have hm := List.all_eq_true.mp hall r hr
        simp only [decreases, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hm
        exact ⟨hm.1.1, hm.1.2, by simpa [sourceRank, hm.1.1, hd] using hm.2⟩

/-- Well-founded on problems, rather than on annotations supplied by an untrusted caller. -/
def Requests (c p : RepairProblem) : Prop :=
  ∃ candidate rs r, verifyAux p candidate = .ok (.needs rs) ∧ r ∈ rs ∧ c = child p r

theorem requests_wf : WellFounded Requests := by
  apply Subrelation.wf (r := (measure sourceRank).rel) _ (measure sourceRank).wf
  intro c p ⟨_,_,r,h,hr,hc⟩
  obtain ⟨_,_,hm⟩ := (needs_decreases h).2
  exact hc ▸ (hm r hr).2.2

/-- The witnesses consumed by the arbitrary-block soundness theorem in `AuxBasisSound`. -/
theorem solved_certificate {candidate : Draft} {p : RepairProblem} {h : RawExpr}
    (hp : verifyAux p candidate = .ok (.solved h)) :
    ∃ c : Candidate, checkCandidate p c = .ok (.solved h) := by
  unfold verifyAux at hp
  split at hp <;> try contradiction
  cases candidate with
  | solved c => exact ⟨c, hp⟩
  | needs pending =>
    change checkNeeds p pending = .ok (.solved h) at hp
    unfold checkNeeds at hp
    split at hp <;> try contradiction
    split at hp <;> cases hp

open Lean.Grind
attribute [local instance] Semiring.natCast

variable {R : Type} [ExactReal R]

theorem Expansion.eval_eq {p : RepairProblem} (e : Expansion p) {ρ : Role → R}
    (hv : ValidEnv p.domains ρ) : p.source.eval ρ = e.body.eval ρ := ratEq_sound hv e.checked

private theorem sum_congr (xs : List α) {f g : α → R} (h : ∀ x ∈ xs, f x = g x) :
    sumBy xs f = sumBy xs g := by rw [sumBy, sumBy, List.map_congr_left h]

private theorem sum_add (xs : List α) (f g : α → R) :
    sumBy xs (fun x => f x + g x) = sumBy xs f + sumBy xs g := by
  induction xs with
  | nil => change 0 = (0:R) + 0; grind only
  | cons x xs ih => change _ + sumBy xs _ = (_ + sumBy xs _) + (_ + sumBy xs _); rw [ih]; grind only

private theorem sum_sub (xs : List α) (f g : α → R) :
    sumBy xs (fun x => f x - g x) = sumBy xs f - sumBy xs g := by
  induction xs with
  | nil => change 0 = (0:R) - 0; grind only
  | cons x xs ih => change _ + sumBy xs _ = (_ + sumBy xs _) - (_ + sumBy xs _); rw [ih]; grind only

private theorem sum_const (xs : List α) (c : R) : sumBy xs (fun _ => c) = (xs.length : R) * c := by
  induction xs with
  | nil => change 0 = ((0:Nat) : R) * c; rw [Semiring.natCast_zero, Semiring.zero_mul]
  | cons x xs ih =>
    change c + sumBy xs _ = ((xs.length + 1 : Nat) : R) * c
    rw [ih, Semiring.natCast_succ]; grind only

private theorem sum_scale (xs : List α) (c : R) (f : α → R) :
    sumBy xs (fun x => c * f x) = c * sumBy xs f := by
  induction xs with
  | nil => exact (Semiring.mul_zero c).symm
  | cons x xs ih => change c * f x + sumBy xs _ = c * (f x + sumBy xs f); rw [ih, Semiring.left_distrib]

private theorem sum_div (xs : List α) (c : R) (f : α → R) :
    sumBy xs (fun x => f x / c) = sumBy xs f / c := by
  induction xs with
  | nil => change 0 = 0 / c; rw [Field.div_eq_mul_inv, Semiring.zero_mul]
  | cons x xs ih =>
    change f x / c + sumBy xs _ = (f x + sumBy xs f) / c
    rw [ih]; simp only [Field.div_eq_mul_inv, Semiring.right_distrib]

private theorem eval_row {p : RepairProblem} (e : RawExpr) (he : e.allRoles (scalarRole p) = true) (ρ : Role → R) (x : Nat → R) :
    e.eval (rowEnv ρ x) = e.eval ρ := by
  induction e with
  | var r => cases r <;> simp_all [RawExpr.eval, RawExpr.allRoles, scalarRole, repairRole, rowEnv]
  | lit => rfl
  | un _ _ ih | powi _ _ ih => simp_all [RawExpr.eval, RawExpr.allRoles]
  | bin _ _ _ ia ib => simp_all [RawExpr.eval, RawExpr.allRoles]
  | select _ _ _ ic it ie => simp_all [RawExpr.eval, RawExpr.allRoles]

private theorem lit_zero (ρ : Role → R) : (RawExpr.lit 0 0).eval ρ = 0 := by
  simp only [RawExpr.eval, Dyadic.value, Ring.intCast_zero, Semiring.zero_mul]

private theorem lit_one (ρ : Role → R) : (RawExpr.lit 1 0).eval ρ = 1 := by
  simp only [RawExpr.eval, Dyadic.value, Ring.intCast_one, Field.zpow_zero, Semiring.one_mul]

private theorem Feature.integrates {p : RepairProblem} {ρ : Role → R} {xs}
    (v : BlockFacts p ρ xs) (f : Feature) (hf : f.allowed p = true) :
    f.block.eval ρ = blockSum ρ xs (f.point p) := by
  cases f with
  | acc => exact v.acc
  | sum i t =>
    simp [Feature.allowed, List.any_eq_true] at hf
    simp only [Basis.usableSum, Basis.kind, Bool.and_eq_true, beq_iff_eq] at hf
    exact v.sum i t hf.1.1.1 hf.2
  | unit i =>
    obtain ⟨hc,hi⟩ := Bool.and_eq_true_iff.mp hf
    rw [show (Feature.unit i).block.eval ρ = (xs.length : R) from v.count i hc (of_decide_eq_true hi)]
    change _ = sumBy xs (fun row => (RawExpr.lit 1 0).eval (rowEnv ρ row))
    simp only [lit_one, sum_const, Semiring.mul_one]
  | meanTotal i q =>
    obtain ⟨hc,hi⟩ := Bool.and_eq_true_iff.mp hf
    obtain ⟨hk,hm⟩ := _root_.of_decide_eq_true hi
    change ρ (.count i) * ρ (.old i) = sumBy xs (fun row => row q)
    rw [v.count i hc hk, v.mean i q hk hm]
  | meanZero i q =>
    obtain ⟨hk,hm⟩ := _root_.of_decide_eq_true hf
    change (RawExpr.lit 0 0).eval ρ = sumBy xs (fun row => row q - ρ (.old i))
    rw [lit_zero, sum_sub xs (fun row => row q) (fun _ => ρ (.old i)), sum_const, v.mean i q hk hm]
    grind only

private theorem linear_integrates {p : RepairProblem} {ρ : Role → R} {xs}
    (v : BlockFacts p ρ xs) (ps : List Piece)
    (hp : ps.all (fun (c,f) => c.allRoles (scalarRole p) && f.allowed p) = true) :
    (linear Feature.block ps).eval ρ = blockSum ρ xs (linear (Feature.point p) ps) := by
  induction ps with
  | nil =>
    change (RawExpr.lit 0 0).eval ρ = sumBy xs (fun row => (RawExpr.lit 0 0).eval (rowEnv ρ row))
    simp only [lit_zero, sum_const, Semiring.mul_zero]
  | cons cf ps ih =>
    obtain ⟨c,f⟩ := cf
    obtain ⟨hcf,hps⟩ := Bool.and_eq_true_iff.mp hp
    obtain ⟨hc,hf⟩ := Bool.and_eq_true_iff.mp hcf
    change c.eval ρ * f.block.eval ρ + (linear Feature.block ps).eval ρ =
      sumBy xs (fun x => c.eval (rowEnv ρ x) * (f.point p).eval (rowEnv ρ x) +
          (linear (Feature.point p) ps).eval (rowEnv ρ x))
    simp only [eval_row c hc, sum_add, sum_scale, f.integrates v hf, ih hps, blockSum]

private theorem form_integrates {p : RepairProblem} {ρ : Role → R} {xs}
    (v : BlockFacts p ρ xs) (c : Candidate)
    (hp : c.pieces.all (fun (k,f) => k.allRoles (scalarRole p) && f.allowed p) = true)
    (hd : c.divisor.all (·.allRoles (scalarRole p)) = true) :
    (c.form Feature.block).eval ρ = blockSum ρ xs (c.form (Feature.point p)) := by
  cases h : c.divisor with
  | none => simpa [Candidate.form, h] using linear_integrates v c.pieces hp
  | some d =>
    have hd' : d.allRoles (scalarRole p) = true := by simpa [h] using hd
    simp only [Candidate.form, h]
    change (linear Feature.block c.pieces).eval ρ / d.eval ρ = sumBy xs (fun x =>
      (linear (Feature.point p) c.pieces).eval (rowEnv ρ x) / d.eval (rowEnv ρ x))
    simp only [eval_row d hd', sum_div, linear_integrates v c.pieces hp, blockSum]

end AuxBasis

open AuxBasis in
/-- Exact A1 for the **returned expression**, on any finite historical block (including the
empty block whenever the declared domains hold). `new` need not be the readout of this block. -/
theorem planAux_refines {candidate : Draft} {R : Type} [ExactReal R] {p : RepairProblem} {h : RawExpr}
    (ok : verifyAux p candidate = .ok (.solved h)) {ρ : Role → R} {rows : List (Nat → R)}
    (states : ValidEnv p.domains ρ) (valid : ∀ row ∈ rows, ValidEnv p.domains (rowEnv ρ row))
    (facts : BlockFacts p ρ rows) : h.eval ρ = blockSum ρ rows p.source.atNew := by
  obtain ⟨c,hc⟩ := solved_certificate ok
  unfold checkCandidate at hc
  split at hc <;> first | contradiction | skip
  next hp =>
    split at hc <;> first | contradiction | skip
    split at hc <;> first | contradiction | skip
    next he =>
      cases hc
      obtain ⟨hpieces,hden⟩ := Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp hp).1
      obtain ⟨hpoint,hblock⟩ := Bool.and_eq_true_iff.mp he
      rw [ratEq_sound states hblock, form_integrates facts c hpieces hden]
      exact sum_congr rows (fun row hm => (ratEq_sound (valid row hm) hpoint).symm)

open AuxBasis in
theorem planAux_empty {candidate : Draft} {R : Type} [ExactReal R] {p : RepairProblem} {h : RawExpr}
    (ok : verifyAux p candidate = .ok (.solved h)) {ρ : Role → R} (states : ValidEnv p.domains ρ)
    (facts : BlockFacts p ρ []) : h.eval ρ = 0 := planAux_refines ok states (by simp) facts

end NeptuneCAS
