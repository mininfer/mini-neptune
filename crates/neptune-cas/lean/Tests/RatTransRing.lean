import Verification.RatTransRing

namespace NeptuneCAS.RatTransRingTests

private abbrev E := RawExpr
private def x : E := .var (.old 0)
private def y : E := .var (.new 0)
private def z : E := .var (.elem 0)
private def one : E := .lit 1 0
private def add : E → E → E := .bin .add
private def sub : E → E → E := .bin .sub
private def mul : E → E → E := .bin .mul
private def ex : E → E := .un .exp
private def divE : E → E → E := .bin .div

example : ratEq default (.lit 6 (-3)) (.lit 3 (-2)) = true := by rfl
example : ratEq default (.lit 6 (-3)) (.lit 3 (-1)) = false := by rfl
example : ratEq default (.powi (.lit 2 0) (-3)) (.lit 1 (-3)) = true := by rfl
example : ratEq default (divE (add x y) (.lit 3 0))
    (add (mul x (.un .recip (.lit 3 0))) (divE y (.lit 3 0))) = true := by rfl
example : ratEq default (divE (mul y x) x) y = nonZero default x := by rfl
private def den := add one (.powi x 2)
example : ratEq default (divE (mul y den) den) y = nonZero default den := by rfl
example : ratEq default (divE (.lit 0 0) (.lit 0 0)) one = false := by rfl
example : ratEq default (mul (.lit 0 0) (divE x (.lit 0 0))) (.lit 0 0) = false := by rfl
example : ratEq default (.powi (.un .recip (.lit 0 0)) 0) one = false := by rfl

example (d : Domains) : ratEq d (.powi (add x y) 2)
    (add (add (mul x x) (mul (.lit 1 1) (mul x y))) (mul y y)) = true := by rfl

private def chain := mul (ex (sub x y)) (ex (sub y z))
example (d : Domains) : ratEq d chain (ex (sub x z)) = true := by rfl
example [ExactReal R] {d : Domains} {ρ : Role → R} (hc : ValidEnv d ρ) :
    chain.eval ρ = (ex (sub x z)).eval ρ := ratEq_sound hc (by rfl)
example (d : Domains) : ratEq d chain (ex (sub z x)) = false := by rfl
example (d : Domains) : ratEq d (ex (mul (.lit 3 0) (sub x y))) (.powi (ex (sub x y)) 3) = true := by rfl
example (d : Domains) : ratEq d (ex (mul (sub x y) (.lit 3 0))) (.powi (ex (sub x y)) 3) = true := by rfl
example (d : Domains) : ratEq d (ex (mul x y)) (mul (ex x) (ex y)) = false := by rfl
example (d : Domains) : ratEq d (ex (.lit 0 (-1074))) one = true := by rfl
example (d : Domains) : ratEq d (mul (ex x) (ex (.un .neg x))) one = true := by rfl

private def box (k : Nat) (a : E) : E := .un (.opaque k) (.select z a y)
example (d : Domains) : ratEq d (sub (add (box 7 x) y) (box 7 x)) y = true := by rfl
example (d : Domains) : ratEq d (box 7 x) (box 8 x) = false := by rfl
example (d : Domains) : ratEq d (box 7 x) (box 7 y) = false := by rfl

-- Small raw inputs with a large expansion, coefficient, exponent, or DAG unfolding.
private def wide := RawExpr.powi (sub x x) 64
private def bigCoeff := RawExpr.powi (.powi (.lit 127 0) 64) 64
example (d : Domains) : ratEq d wide (.lit 0 0) = false := by rfl
example (d : Domains) : ratEq d (.lit 0 0) wide = false := by rfl
example (d : Domains) : ratEq d bigCoeff bigCoeff = false := by rfl
example (d : Domains) : ratEq d x (.powi x 1000000000) = false := by rfl
example (d : Domains) : ratEq d (.lit 1 (-1000000000)) x = false := by rfl
private def fork : Nat → E
  | 0 => x
  | n+1 => let t := fork n; add t t
set_option maxRecDepth 4096 in
example (d : Domains) : ratEq d (fork 24) (fork 24) = false := by rfl
#guard !(ratEq default (fork 30) (fork 30))

end NeptuneCAS.RatTransRingTests
