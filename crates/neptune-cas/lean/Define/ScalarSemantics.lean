import Define.Scalar
import Define.Semantics

namespace NeptuneCAS

/-- A row supplies element inputs only. The old and new producer tuples and all
invariants are shared across the list. -/
def scalarRowEnv (ρ : Role → R) (row : Nat → R) : Role → R
  | .elem i => row i
  | r => ρ r

/-- Install the value actually being repaired, without changing any parameter. -/
def scalarAccEnv (ρ : Role → R) (t : R) : Role → R
  | .acc => t
  | r => ρ r

namespace Scalar

def extFold (op : R → R → R) : List R → Option R
  | [] => none
  | x :: xs => some (match extFold op xs with | none => x | some y => op x y)

noncomputable def pick [LE R] (upper : Bool) (x y : R) : R := by
  classical
  exact if x ≤ y then (if upper then y else x) else (if upper then x else y)

end Scalar

/-- Finite exact-real scalar reducers. `none` is the empty extremum, not a
fabricated real-valued sentinel. Sum and Prod retain their actual identities.
Mean has no scalar interpretation here and `solveScalar` never admits it. -/
noncomputable def scalarFold {R : Type} [ExactReal R] (k : Reducer) (xs : List R) : Option R :=
  match k with
  | .sum => some (xs.foldr (· + ·) 0)
  | .prod => some (xs.foldr (· * ·) 1)
  | .max => Scalar.extFold (Scalar.pick true) xs
  | .min => Scalar.extFold (Scalar.pick false) xs
  | .mean => none

end NeptuneCAS
