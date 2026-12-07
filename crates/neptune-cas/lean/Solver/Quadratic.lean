import Solver.Scalar

/-! Complete the square in the sample variable. Apply the same operation
to the sum of the two block costs to derive their merge coefficients. -/
namespace NeptuneCAS.Quadratic
open Polynomial

private def sq (a : E) := mul a a
private def invariant : Role → Bool | .inv _ => true | _ => false

-- Treat the entire producer term as one indeterminate, including transformed
-- samples such as x². A second independent row input cannot be silently aliased.
private def abstractSample (sample : E) (e : E) : Option E := do
  if e == sample then return elem 0
  match e with
  | .var (.elem _) => none
  | .var _ | .lit .. => return e
  | .un op a => return .un op (← abstractSample sample a)
  | .bin op a b => return .bin op (← abstractSample sample a) (← abstractSample sample b)
  | .powi a k => return .powi (← abstractSample sample a) k
  | .select .. => none

/-- For a*u² + b*u + c, translating by h gives (2*a*u+b)*h + a*h².
Solve for u, then check that no other powers or unaccounted atoms remain. -/
private def vertex (ds : Domains) (e : E) : Option (E × E) := do
  let u := elem 0
  let p ← (expand ds e).toOption
  let a := coefficient p [u,u]
  let b := coefficient p [u]
  let c := coefficient p []
  guard (nonZero ds a && !eqC ds b zero)
  guard (formalEq ds e (add (mul a (sq u)) (add (mul b u) c)))
  let root := divide (mul (.lit (-1) (-1)) b) a
  guard (formalEq ds (add (mul (mul (.lit 1 1) a) root) b) zero)
  return (a,root)

-- Recover a smaller equivalent expression when the source already computes
-- the solved coordinate. This also avoids creating new FP divisors.
private def reuse (ds : Domains) (root : E) (e : E) : Option E :=
  if e.allRoles noElem && eqC ds root e then some e else
  match e with
  | .un _ x | .powi x _ => reuse ds root x
  | .bin _ x y => (reuse ds root x).orElse fun _ => reuse ds root y
  | _ => none

/-- Normalize the separation of the two centers to one. In the basis
{1,u,u²}, minimizing j*u² + k*(1-u)² yields the fraction of the
separation to move, and the cost per squared separation. Restore the
actual separation only after simplifying both rational expressions. -/
private def combine : Option (E × E) := do
  let pos : DomainFacts := { nonNegative := true, mathPositive := true }
  let ds := [(Role.leftCount,pos),(.rightCount,pos)]
  let j := RawExpr.var .leftCount
  let k := RawExpr.var .rightCount
  let u := elem 0
  let objective := add (mul j (sq u)) (mul k (sq (.bin .sub one u)))
  let (a,root) ← vertex ds objective
  let w := divide k a
  guard (ratEq ds root w)
  let minCost := objective.subst fun | .elem 0 => w | q => .var q
  let charge := mul j w
  guard (ratEq ds minCost charge)
  return (w,charge)

-- A common multiplier can vanish or have either sign. Leave it outside
-- the minimization rather than depending on an inverse of the multiplier.
private def factor : E → E × E
  | .bin .mul a b =>
    if a.allRoles invariant then (a,b)
    else if b.allRoles invariant then (b,a)
    else (one,.bin .mul a b)
  | .bin .div a b =>
    if b.allRoles invariant then (divide one b,a) else (one,.bin .div a b)
  | e => (one,e)

def propose (domains : Domains) (sample source : E) : Option (E × E × E) := do
  guard (!sample.allRoles noElem)
  let e ← abstractSample sample source
  let ds := domains.filter fun (r,_) => invariant r
  let (scale,body) := factor e
  let (a,root) ← vertex ds body
  guard (a.allRoles invariant)
  let target := (reuse ds root e).getD root
  guard (!independent target)
  let coefficient := mul scale a
  guard (formalEq ds source (mul coefficient (sq (.bin .sub sample target))))
  let (w,charge) ← combine
  let view := mul coefficient (add (.var (.left 1))
    (mul (.var .leftCount) (sq (.bin .sub (.var (.left 0)) target))))
  return (w,charge,view)

end NeptuneCAS.Quadratic

/-! ## Recover the first two raw moments to prove the parallel laws -/
namespace NeptuneCAS.Graph
namespace Merge
open Lean.Grind
attribute [local instance] Semiring.natCast
variable {R : Type} [ExactReal R] {f : FoldPlan} {i : Nat}

private def center (i : Nat) := add (l i) (mul (sub (r i) (l i)) (div rc (add lc rc)))
private def moment (i : Nat) :=
  add (add (l (i+1)) (r (i+1))) (mul (square (sub (r i) (l i))) (mul lc (div rc (add lc rc))))

-- Multiplying the new center by its block length recovers the sum.
private theorem centerLaws (h : f.merge[i]? = some (center i)) (ρ : Role → R) :
    Laws f ρ (fun _ => slot i) := by
  let total := fun (n : Nat) (a : List R) => slot i a * (n:R)
  have ht : Laws f ρ total := by
    apply additive
    intro a b j k hj hk
    dsimp only [total]
    rw [read h, Semiring.natCast_add]
    have hn : (j:R) + (k:R) ≠ 0 := by
      rw [← Semiring.natCast_add]
      exact Field.natCast_ne_zero (by omega)
    have d : (k:R) / ((j:R) + (k:R)) * ((j:R) + (k:R)) = (k:R) := Field.div_mul_cancel hn
    change (slot i a + (slot i b - slot i a)*((k:R)/((j:R)+(k:R)))) * _ = _
    grind only
  apply recover ht ht
  intro j k a b hj hje he _
  subst k
  exact cancel (Field.natCast_ne_zero hj) he

-- The sum of squares is t + n*r². Its additivity holds for arbitrary
-- centers and accumulators, even those not obtained from actual samples.
private theorem second (j k x y t b : R) (hn : j+k ≠ 0) :
    t+b+(y-x)*(y-x)*(j*(k/(j+k))) +
      (j+k)*((x+(y-x)*(k/(j+k)))*(x+(y-x)*(k/(j+k)))) =
    (t+j*(x*x)) + (b+k*(y*y)) := by
  have d : k/(j+k)*(j+k) = k := Field.div_mul_cancel hn
  grind only

private theorem momentLaws (hc : f.merge[i]? = some (center i))
    (ht : f.merge[i+1]? = some (moment i)) (ρ : Role → R) :
    Laws f ρ (fun _ => slot (i+1)) := by
  let raw := fun (n : Nat) (a : List R) => slot (i+1) a + (n:R)*(slot i a * slot i a)
  have hm : Laws f ρ raw := by
    apply additive
    intro a b j k hj hk
    dsimp only [raw]
    rw [read ht, read hc, Semiring.natCast_add]
    exact second (j:R) (k:R) (slot i a) (slot i b) (slot (i+1) a) (slot (i+1) b)
      (by rw [← Semiring.natCast_add]; exact Field.natCast_ne_zero (by omega))
  apply recover (centerLaws hc ρ) hm
  intro j k a b _ hje same equal
  subst k
  dsimp only [raw] at equal
  rw [same] at equal
  grind only

private def moment? (f : FoldPlan) (i : Nat) (e : E) : Option (PLift (SlotLaws f e)) := do
  match i with
  | 0 => none
  | n+1 =>
    if hc : f.merge[n]? = some (center n) then
      if ht : f.merge[n+1]? = some (moment n) then
        if he : e = moment n then
          return ⟨by subst e; exact slotLaws ht (momentLaws hc ht)⟩
    none

end Merge

open Merge in
def quadraticSlot? (f : FoldPlan) (i : Nat) (e : RawExpr) : Option (PLift (SlotLaws f e)) := do
  if h : f.merge[i]? = some e then
    if he : e = center i then
      return ⟨by subst e; exact slotLaws h (centerLaws h)⟩
    return ← moment? f i e
  none

end NeptuneCAS.Graph
