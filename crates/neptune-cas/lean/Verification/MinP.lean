import Std

/-!
This standalone model uses first-free candidate slots, the union of sibling
thresholds, their maximum capacity clamped to `[1,16]`, and a group-wide
rescan on overflow. Executable examples for both branches are in `Tests/MinP.lean`.

Scores are linearly ordered; `none` represents a masked `-∞` sample, empty
maximum, or empty register. Each cutoff must be monotone; `threshold` proves
this for exact `m + delta`. No NaN or `+∞` arithmetic is modeled. We prove
multiplicities, not register order. The sum corollary needs associative,
commutative addition and works for *any* weight of `z - m`, including exp.
The bound is on persistent candidate registers **per lane**, not on the
number of qualifiers, the cost of rescanning, or storage of the input. We do
not verify f32 rounding, the SSA recognizer/cloner, memory stability between
passes, lane partitioning, or GPU code generation.
-/

namespace NeptuneCAS

/-- Capacity range for a bounded candidate summary. -/
def minpValid (cap : Nat) (_strict : Bool) : Bool := decide (0 < cap ∧ cap ≤ 65535)

@[simp] theorem minpValid_iff (cap : Nat) (strict : Bool) :
    minpValid cap strict = true ↔ 0 < cap ∧ cap ≤ 65535 := by simp [minpValid]

structure CheckedMinP where
  cap : Nat
  strict : Bool
  valid : minpValid cap strict = true

def checkedMinP (cap : Nat) (strict : Bool) : Option CheckedMinP :=
  if h : minpValid cap strict then some ⟨cap, strict, h⟩ else none

@[simp] theorem checkedMinP_isSome (cap : Nat) (strict : Bool) :
    (checkedMinP cap strict).isSome = true ↔ 0 < cap ∧ cap ≤ 65535 := by
  simp [checkedMinP, minpValid]

namespace MinP

/-- Per-lane register count shared by all thresholds in the model. -/
def runtimeCap : List Nat → Nat
  | [] => 8
  | c :: cs => cs.foldl (fun n k => max n (min 16 (max 1 k))) (min 16 (max 1 c))

theorem runtimeCap_bounds (caps : List Nat) : 1 ≤ runtimeCap caps ∧ runtimeCap caps ≤ 16 := by
  cases caps with
  | nil => decide
  | cons c cs =>
    have aux (k : Nat) : 1 ≤ min 16 (max 1 k) ∧ min 16 (max 1 k) ≤ 16 := by omega
    exact cs.foldlRecOn (motive := fun n => 1 ≤ n ∧ n ≤ 16) _ (aux c)
      (fun n hn k _ => by have := aux k; omega)

/-- Exponential weight transport under a maximum update. The register model below
recomputes weights at the final maximum. -/
theorem weight_transport {A V : Type} [Lean.Grind.Ring A] [Mul V] (E : A → V)
    (addLaw : ∀ a b, E (a+b) = E a * E b) (z m g : A) : E (z-m) * E (m-g) = E (z-g) := by
  rw [← addLaw]; congr 1; grind only

abbrev Score (F : Type) := Option F

/-- The comparison boundary may itself be rounded; only monotonicity in the running maximum is required. -/
structure Rule (F : Type) [LE F] where
  strict : Bool
  cutoff : F → F
  mono : ∀ {lo hi}, lo ≤ hi → cutoff lo ≤ cutoff hi

variable {F : Type} [Std.LinearOrderPackage F]

/-- A loop-invariant additive shift in exact arithmetic. For rounded cutoffs, instantiate
`Rule.cutoff` directly and establish monotonicity of that particular arithmetic. -/
def threshold [Add F] [Lean.Grind.OrderedAdd F] (strict : Bool) (delta : F) : Rule F :=
  ⟨strict, (· + delta), (Lean.Grind.OrderedAdd.add_le_left_iff delta).mp⟩

/-- The same polarity and shift are used for insertion, pruning and final evaluation. -/
def passes (q : Rule F) : Score F → Score F → Bool
  | some m, some z => if q.strict then decide (q.cutoff m < z) else decide (q.cutoff m ≤ z)
  | _, _ => false

@[simp] theorem passes_mask (q : Rule F) (m : Score F) : passes q m none = false := by cases m <;> rfl

@[simp] theorem passes_tie (q : Rule F) (m : F) :
    passes q (some m) (some (q.cutoff m)) = !q.strict := by
  cases h : q.strict <;> simp [passes, h, Std.lt_irrefl, Std.le_refl]

/-- Order with bottom for the masked/empty maximum. -/
def Below : Score F → Score F → Prop
  | none, _ => True
  | some _, none => False
  | some a, some b => a ≤ b

def bump (m : Score F) (z : F) : F := m.elim z (fun a => max a z)

def join (m : Score F) : Score F → Score F
  | none => m
  | some z => some (bump m z)

theorem below_join_iff (a b g : Score F) : Below (join a b) g ↔ Below a g ∧ Below b g := by
  cases a <;> cases b <;> cases g <;> simp [join, bump, Below, Std.LawfulOrderSup.max_le_iff]

private theorem below_refl (m : Score F) : Below m m := by cases m <;> simp [Below, Std.le_refl]

/-- A higher global cutoff cannot recover a rejected finite score, including at ties. -/
theorem passes_earlier (q : Rule F) (m : F) (g z : Score F) (hg : Below (some m) g)
    (hz : passes q g z = true) : passes q (some m) z = true := by
  cases g with
  | none => contradiction
  | some g =>
    cases z with
    | none => simp at hz
    | some z =>
      change m ≤ g at hg
      have hm := q.mono hg
      cases h : q.strict <;> simp [passes, h] at hz ⊢ <;> grind

def anyPass (qs : List (Rule F)) (m z : Score F) : Bool := qs.any (fun q => passes q m z)

private theorem needed {q : Rule F} {qs : List (Rule F)} (hq : q ∈ qs) (hg : Below (some m) g) (hz : passes q g z = true) :
    anyPass qs (some m) z = true :=
  List.any_eq_true.mpr ⟨q, hq, passes_earlier q m g z hg hz⟩

section Slots
omit [Std.LinearOrderPackage F]

structure State (F : Type) where
  peak : Score F
  slots : List (Score F)
  overflow : Bool
  deriving Repr

def empty (cap : Nat) : State F := ⟨none, List.replicate cap none, false⟩

/-- Write exactly the first hole; the second result is the unconsumed write request. -/
def put (z : Score F) : List (Score F) → List (Score F) × Bool
  | [] => ([], true)
  | none :: cs => (z :: cs, false)
  | some a :: cs => let (rest, miss) := put z cs; (some a :: rest, miss)

theorem put_full (z : Score F) (cs : List (Score F)) : (put z cs).2 = true ↔ none ∉ cs := by
  induction cs with
  | nil => simp [put]
  | cons a cs ih => cases a <;> simp [put, ih]

private theorem put_length (z : Score F) (cs : List (Score F)) : (put z cs).1.length = cs.length := by
  induction cs with
  | nil => rfl
  | cons a cs ih => cases a <;> simp [put, ih]

/-- On success exactly one hole was exchanged for the input; duplicates are not collapsed. -/
private theorem put_perm {z : Score F} {cs : List (Score F)} (h : (put z cs).2 = false) :
    ((put z cs).1 ++ [none]).Perm (z :: cs) := by
  induction cs with
  | nil => contradiction
  | cons a cs ih =>
    cases a with
    | none => exact .cons z List.perm_append_comm
    | some a => exact ((ih h).cons (some a)).trans (.swap z (some a) cs)

private theorem mem_put {z c : Score F} {cs : List (Score F)} (h : c ∈ (put z cs).1) :
    c = z ∨ c ∈ cs := by
  induction cs with
  | nil => contradiction
  | cons a cs ih =>
    cases a <;> simp only [put, List.mem_cons] at h ⊢
    · exact h.imp_right Or.inr
    · rcases h with h | h
      · exact .inr (.inl h)
      · exact (ih h).imp_right Or.inr

end Slots

def pruned (qs : List (Rule F)) (s : State F) (m : F) : List (Score F) :=
  if s.peak == some m then s.slots
  else s.slots.map (fun c => if anyPass qs (some m) c then c else none)

def offer (request : Bool) (z : Score F) (cs : List (Score F)) : List (Score F) × Bool :=
  if request then put z cs else (cs, false)

def step (qs : List (Rule F)) (s : State F) : Score F → (State F)
  | none => s
  | some z =>
    let m := bump s.peak z
    let write := offer (anyPass qs (some m) (some z)) (some z) (pruned qs s m)
    ⟨some m, write.1, s.overflow || write.2⟩

def run (qs : List (Rule F)) (cap : Nat) (xs : List (Score F)) : State F := xs.foldl (step qs) (empty cap)

theorem step_peak (qs : List (Rule F)) (s : State F) (z : Score F) :
    (step qs s z).peak = join s.peak z := by cases z <;> rfl

theorem step_slots_length (qs : List (Rule F)) (s : State F) (z : Score F) :
    (step qs s z).slots.length = s.slots.length := by
  cases z with
  | none => rfl
  | some z =>
    have hp : (pruned qs s (bump s.peak z)).length = s.slots.length := by
      unfold pruned; split <;> simp
    cases hr : anyPass qs (some (bump s.peak z)) (some z) <;> simp [step, offer, hr, put_length, hp]

/-- Overflow is an event in the history, not a property recomputed from the final slots. -/
theorem step_overflow (qs : List (Rule F)) (s : State F) (z : F) :
    (step qs s (some z)).overflow = true ↔ s.overflow = true ∨
      (anyPass qs (some (bump s.peak z)) (some z) = true ∧ none ∉ pruned qs s (bump s.peak z)) := by
  cases h : anyPass qs (some (bump s.peak z)) (some z) <;> simp [step, offer, h, put_full]

theorem overflow_sticks (qs : List (Rule F)) (s : State F) (xs : List (Score F)) (h : s.overflow = true) :
    (xs.foldl (step qs) s).overflow = true := by
  induction xs generalizing s with
  | nil => exact h
  | cons x xs ih =>
    apply ih
    cases x with
    | none => exact h
    | some x => exact (step_overflow ..).mpr (.inl h)

omit [Std.LinearOrderPackage F] in
private theorem filter_mask (keep f : Score F → Bool) (hn : f none = false)
    (h : ∀ c, f c = true → keep c = true) (cs : List (Score F)) :
    ((cs.map (fun c => if keep c then c else none)).filter f) = cs.filter f := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    cases hk : keep c with
    | true => simp [hk, ih, List.filter_cons]
    | false =>
      have hf : f c = false := by cases he : f c <;> simp_all
      simp [hk, hf, hn, ih]

private theorem pruned_filter (qs : List (Rule F)) (s : State F) (m : F) (hg : Below (some m) g)
    (hq : q ∈ qs) : (pruned qs s m).filter (passes q g) = s.slots.filter (passes q g) := by
  unfold pruned
  split
  · rfl
  · exact filter_mask _ _ (passes_mask ..) (fun _ => needed hq hg) _

omit [Std.LinearOrderPackage F] in
private theorem offer_filter (f : Score F → Bool) (hn : f none = false) (z : Score F) (cs : List (Score F))
    (req : Bool) (need : f z = true → req = true) (ok : (offer req z cs).2 = false) :
    ((offer req z cs).1.filter f).Perm ((cs ++ [z]).filter f) := by
  cases req with
  | false =>
    have hf : f z = false := by cases he : f z <;> simp_all
    simp [offer, hf]
  | true =>
    have h := (put_perm ok).filter f
    have t : ((put z cs).1.filter f).Perm ((z :: cs).filter f) := by simpa [hn] using h
    exact t.trans ((List.perm_append_comm (l₁ := [z]) (l₂ := cs)).filter f)

/-- Single-step refinement at every later admissible maximum and for each sibling separately. -/
private theorem step_filter (qs : List (Rule F)) (s : State F) (z g : Score F) (q : Rule F) (hq : q ∈ qs)
    (hg : Below (step qs s z).peak g) (ok : (step qs s z).overflow = false) :
    ((step qs s z).slots.filter (passes q g)).Perm ((s.slots ++ [z]).filter (passes q g)) := by
  cases z with
  | none => simp [step]
  | some z =>
    let m := bump s.peak z
    have miss : (offer (anyPass qs (some m) (some z)) (some z) (pruned qs s m)).2 = false :=
      (Bool.or_eq_false_iff.mp ok).2
    have h := offer_filter (passes q g) (passes_mask ..) (some z) (pruned qs s m) _
      (needed hq hg) miss
    change ((offer (anyPass qs (some m) (some z)) (some z) (pruned qs s m)).1.filter _).Perm _
    simpa only [List.filter_append, pruned_filter qs s m hg hq] using h

/-- No occupied register is stale, even after an earlier miss. -/
def Live (qs : List (Rule F)) (s : State F) : Prop :=
  ∀ z, some z ∈ s.slots → anyPass qs s.peak (some z) = true

private theorem pruned_live (hs : Live qs s) (v m : F) (hv : some v ∈ pruned qs s m) :
    anyPass qs (some m) (some v) = true := by
  unfold pruned at hv
  split at hv
  · rename_i h; rw [← eq_of_beq h]; exact hs v hv
  · obtain ⟨c, _, hc⟩ := List.mem_map.mp hv
    split at hc <;> cases hc; assumption

private theorem step_live (hs : Live qs s) (z : Score F) : Live qs (step qs s z) := by
  cases z with
  | none => exact hs
  | some z =>
    intro v hv
    cases hz : anyPass qs (some (bump s.peak z)) (some z) with
    | false => exact pruned_live hs v _ (by simpa [step, offer, hz] using hv)
    | true =>
      simp only [step, offer, hz, ite_true] at hv
      rcases mem_put hv with heq | h
      · rw [heq]; exact hz
      · exact pruned_live hs v _ h

/-- Maximum, physical size, and survivor simulation invariant for a whole lane. -/
structure Invariant (qs : List (Rule F)) (cap : Nat) (xs : List (Score F)) (s : State F) : Prop where
  bounded : s.slots.length = cap
  live : Live qs s
  maximum : s.peak = xs.foldl join none
  exactAt : s.overflow = false → ∀ g, Below s.peak g → ∀ q ∈ qs,
    (s.slots.filter (passes q g)).Perm (xs.filter (passes q g))

private theorem extend (h : Invariant qs cap xs s) (z : Score F) :
    Invariant qs cap (xs ++ [z]) (step qs s z) := by
  refine ⟨(step_slots_length ..).trans h.bounded, step_live h.live z, ?_, ?_⟩
  · simp [List.foldl_append, step_peak, h.maximum]
  · intro ok g hg q hq
    have oldOk : s.overflow = false := by
      cases z with
      | none => exact ok
      | some z => exact (Bool.or_eq_false_iff.mp ok).1
    have oldLe := (below_join_iff s.peak z g).mp (step_peak qs s z ▸ hg)
    refine (step_filter qs s z g q hq hg ok).trans ?_
    simp only [List.filter_append]
    exact (h.exactAt oldOk g oldLe.1 q hq).append_right _

theorem run_invariant (qs : List (Rule F)) (cap : Nat) (xs : List (Score F)) :
    Invariant qs cap xs (run qs cap xs) := by
  have go (ys : List (Score F)) : Invariant qs cap ys.reverse (run qs cap ys.reverse) := by
    induction ys with
    | nil =>
      refine ⟨by simp [run, empty], ?_, rfl, ?_⟩
      · intro z hz; simp [run, empty] at hz
      · intro _ g _ q _; simp [run, empty]
    | cons z ys ih => simpa [List.reverse_cons, run, List.foldl_append] using extend ih z
  simpa using go xs.reverse

/-- For the single-consumer test summary, the occupied slots themselves (not merely a
filtered subset) are exactly the qualifying prefix, with multiplicity, until overflow. -/
theorem occupied_exact (q : Rule F) (cap : Nat) (xs : List (Score F))
    (ok : (run [q] cap xs).overflow = false) :
    ((run [q] cap xs).slots.filter Option.isSome).Perm (xs.filter (passes q (run [q] cap xs).peak)) := by
  have h := run_invariant [q] cap xs
  have hf : (run [q] cap xs).slots.filter (passes q (run [q] cap xs).peak) =
      (run [q] cap xs).slots.filter Option.isSome := List.filter_congr (by
    intro x hx
    cases x with
    | none => simp
    | some z => simpa [anyPass] using h.live z hx)
  rw [← hf]; exact h.exactAt ok _ (below_refl _) q (by simp)

/-- The max reduction over the original input is an upper bound for each lane peak. -/
private theorem fold_join_below (xs : List (Score F)) (a g : Score F) :
    Below (xs.foldl join a) g ↔ Below a g ∧ ∀ z ∈ xs, Below z g := by
  induction xs generalizing a with
  | nil => simp
  | cons z xs ih => simp only [List.foldl_cons, ih, below_join_iff, List.forall_mem_cons, and_assoc]

def globalMax (lanes : List (List (Score F))) : Score F := lanes.flatten.foldl join none

theorem lane_below_global (lanes : List (List (Score F))) (hx : xs ∈ lanes) :
    Below (xs.foldl join none) (globalMax lanes) := by
  have h := ((fold_join_below lanes.flatten none _).mp (below_refl (globalMax lanes))).2
  exact (fold_join_below ..).mpr ⟨by trivial, fun z hz => h z (List.mem_flatten.mpr ⟨xs, hx, hz⟩)⟩

/-- The actual maximum reduced across the per-lane outputs, independent of overflow. -/
def reducedMax (qs : List (Rule F)) (cap : Nat) (lanes : List (List (Score F))) : Score F :=
  (lanes.map (fun xs => (run qs cap xs).peak)).foldl join none

theorem reducedMax_eq (qs : List (Rule F)) (cap : Nat) (lanes : List (List (Score F))) :
    reducedMax qs cap lanes = globalMax lanes := by
  have antisymm (a b : Score F) (h : Below a b) (k : Below b a) : a = b := by
    cases a <;> cases b <;> simp_all [Below] <;> grind
  apply antisymm
  · apply (fold_join_below ..).mpr
    refine ⟨trivial, fun z hz => ?_⟩
    obtain ⟨xs, hx, rfl⟩ := List.mem_map.mp hz
    rw [(run_invariant ..).maximum]; exact lane_below_global lanes hx
  · apply (fold_join_below ..).mpr
    refine ⟨trivial, fun z hz => ?_⟩
    obtain ⟨xs, hx, hz⟩ := List.mem_flatten.mp hz
    have h := ((fold_join_below _ none _).mp (below_refl (reducedMax qs cap lanes))).2
      _ (List.mem_map.mpr ⟨xs, hx, rfl⟩)
    rw [(run_invariant ..).maximum] at h
    exact ((fold_join_below ..).mp h).2 z hz

section Weights

variable {W : Type} [Zero W] [Add W] [Sub F]

private def weight (E : F → W) : Score F → Score F → W
  | some m, some z => E (z - m)
  | _, _ => 0

/-- Reference: select original occurrences, then weight and sum them. -/
def sumAt (E : F → W) (q : Rule F) (g : Score F) (xs : List (Score F)) : W :=
  ((xs.filter (passes q g)).map (weight E g)).sum

/-- A second left-to-right pass at a fixed maximum, **not** a read of the summary. -/
def rescan (E : F → W) (q : Rule F) (g : Score F) (xs : List (Score F)) : W :=
  xs.foldl (fun acc z => if passes q g z then acc + weight E g z else acc) 0

def anyOverflow (qs : List (Rule F)) (cap : Nat) (lanes : List (List (Score F))) : Bool :=
  lanes.any (fun xs => (run qs cap xs).overflow)

/-- One uniform branch across all lanes, then reduce lane sums for this sibling. -/
def evaluateAt (E : F → W) (qs : List (Rule F)) (cap : Nat) (lanes : List (List (Score F)))
    (q : Rule F) (g : Score F) : W :=
  if anyOverflow qs cap lanes then (lanes.map (fun xs => rescan E q g xs)).sum
  else (lanes.map (fun xs => sumAt E q g (run qs cap xs).slots)).sum

variable [Std.LawfulIdentity (α := W) (· + ·) 0] [Std.Associative (α := W) (· + ·)]

theorem rescan_exact (E : F → W) (q : Rule F) (g : Score F) (xs : List (Score F)) :
    rescan E q g xs = sumAt E q g xs := by
  have aux (a : W) : xs.foldl (fun acc z => if passes q g z then acc + weight E g z else acc) a =
      a + sumAt E q g xs := by
    induction xs generalizing a with
    | nil => simp [sumAt, Std.LawfulRightIdentity.right_id]
    | cons z xs ih =>
      cases h : passes q g z <;> simp [h, List.foldl_cons, ih, sumAt, Std.Associative.assoc]
  exact (aux 0).trans (Std.LawfulLeftIdentity.left_id _)

private theorem sumAt_flatten (E : F → W) (q : Rule F) (g : Score F) (lanes : List (List (Score F))) :
    (lanes.map (fun xs => sumAt E q g xs)).sum = sumAt E q g lanes.flatten := by
  induction lanes with
  | nil => rfl
  | cons xs lanes ih =>
    simp only [List.map_cons, List.sum_cons, ih, List.flatten_cons]
    simp only [sumAt, List.filter_append, List.map_append, List.sum_append]

/-- On group overflow there is *no* upper-bound assumption on `g` and no capacity premise. -/
theorem overflow_rescan_exact (E : F → W) (qs : List (Rule F)) (cap : Nat) (lanes : List (List (Score F)))
    (q : Rule F) (g : Score F) (h : anyOverflow qs cap lanes = true) :
    evaluateAt E qs cap lanes q g = sumAt E q g lanes.flatten := by
  simpa only [evaluateAt, h, ite_true, rescan_exact] using sumAt_flatten E q g lanes

variable [Std.Commutative (α := W) (· + ·)]

omit [Std.LawfulIdentity (α := W) (· + ·) 0] in
private theorem sum_perm {as bs : List W} (h : as.Perm bs) : as.sum = bs.sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [ih]
  | swap x y l => simp only [List.sum_cons, ← Std.Associative.assoc]; rw [Std.Commutative.comm (op := (· + ·)) y x]
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

/-- Any cap, either polarity, arbitrary siblings, any global upper bound (not necessarily attained).
The bound is essential on the register branch: pruning is not reversible for a *lower* query. -/
theorem evaluateAt_exact (E : F → W) (qs : List (Rule F)) (cap : Nat) (lanes : List (List (Score F)))
    (q : Rule F) (hq : q ∈ qs) (g : Score F) (hg : ∀ xs ∈ lanes, Below (xs.foldl join none) g) :
    evaluateAt E qs cap lanes q g = sumAt E q g lanes.flatten := by
  cases ho : anyOverflow qs cap lanes with
  | true => exact overflow_rescan_exact E qs cap lanes q g ho
  | false =>
    simp only [evaluateAt, ho, Bool.false_eq_true, ite_false]; rw [← sumAt_flatten]
    apply congrArg List.sum (List.map_congr_left ?_)
    intro xs hx
    have inv := run_invariant qs cap xs
    have ok : (run qs cap xs).overflow = false := by
      have := (List.any_eq_false.mp ho) xs hx
      simpa using this
    exact sum_perm ((inv.exactAt ok g (inv.maximum ▸ hg xs hx) q hq).map _)

theorem at_reducedMax_exact (E : F → W) (qs : List (Rule F)) (cap : Nat) (lanes : List (List (Score F)))
    (q : Rule F) (hq : q ∈ qs) : evaluateAt E qs cap lanes q (reducedMax qs cap lanes) =
      sumAt E q (globalMax lanes) lanes.flatten := by
  rw [reducedMax_eq]; exact evaluateAt_exact E qs cap lanes q hq _ (fun _ => lane_below_global lanes)

/-- Specialization to bounded `(capacity, polarity, delta)` consumers sharing a register pool.
The rescan reads the same lane inputs as the first pass. -/
theorem production_exact [Add F] [Lean.Grind.OrderedAdd F] (E : F → W)
    (consumers : List (CheckedMinP × F)) (c : CheckedMinP × F) (hc : c ∈ consumers)
    (lanes : List (List (Score F))) :
    let qs := consumers.map (fun k => threshold k.1.strict k.2)
    let cap := runtimeCap (consumers.map (fun k => k.1.cap))
    let q := threshold c.1.strict c.2
    evaluateAt E qs cap lanes q (reducedMax qs cap lanes) = sumAt E q (globalMax lanes) lanes.flatten :=
  at_reducedMax_exact _ _ _ _ _ (List.mem_map.mpr ⟨c, hc, rfl⟩)

end Weights

end MinP
end NeptuneCAS
