import Define.Semantics

/-! Per-row evaluation and same-slice facts for auxiliary Sum repair. -/

namespace NeptuneCAS.AuxBasis

open Lean.Grind
attribute [local instance] Semiring.natCast

variable {R : Type} [ExactReal R]

def rowEnv (ρ : Role → R) (row : Nat → R) : Role → R
  | .elem q => row q
  | r => ρ r

def sumBy [Add A] [OfNat A 0] (xs : List α) (f : α → A) : A := (xs.map f).foldr (· + ·) 0

noncomputable def blockSum (ρ : Role → R) (xs : List (Nat → R)) (e : RawExpr) : R :=
  sumBy xs (fun x => e.eval (rowEnv ρ x))

structure BlockFacts (p : RepairProblem) (ρ : Role → R) (xs : List (Nat → R)) : Prop where
  acc : ρ .acc = blockSum ρ xs p.source
  count : ∀ i, p.countExact = true → p.producers[i]? = some .mean → ρ (.count i) = (xs.length : R)
  mean : ∀ i q, p.producers[i]? = some .mean → (i,q) ∈ p.means →
    sumBy xs (fun row => row q) = (xs.length : R) * ρ (.old i)
  sum : ∀ i t, p.producers[i]? = some .sum → (i,t) ∈ p.sums → ρ (.old i) = blockSum ρ xs t

end NeptuneCAS.AuxBasis
