import Define.Syntax
import Init.Grind.Ordered.Field

/-! Denotation of the source and repair expressions over finite exact reals. -/

namespace NeptuneCAS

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

end NeptuneCAS
