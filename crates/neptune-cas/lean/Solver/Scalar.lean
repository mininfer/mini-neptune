import Define.Scalar

/-! Search for a rank-one decomposition `a(old) * C(row) + b(old)` and propose the
corresponding accumulator action. The basis can be any state-free computation. -/
namespace NeptuneCAS.Scalar

private def rowFree (e : RawExpr) : Bool :=
  e.allRoles fun | .elem _ => false | _ => true

-- These small constructors are used only to propose coefficients. In particular,
-- simplifying `0 / d` here never discharges the original source's domain check.
private def neg : RawExpr → RawExpr
  | .lit 0 _ => zero
  | .un .neg a => a
  | a => .un .neg a

private def add (a b : RawExpr) : RawExpr :=
  if a == zero then b else if b == zero then a else .bin .add a b

private def sub (a b : RawExpr) : RawExpr :=
  if a == b then zero else if b == zero then a else if a == zero then neg b else .bin .sub a b

private def mul (a b : RawExpr) : RawExpr :=
  if a == zero || b == zero then zero else if a == one then b else if b == one then a
  else .bin .mul a b

private def quot (a b : RawExpr) : RawExpr :=
  if a == zero then zero else if b == one then a else if a == b then one else .bin .div a b

private def power (a : RawExpr) (k : Int) : RawExpr :=
  if a == one || k == 0 then one else if k == 1 then a else .powi a k

private def expo (a : RawExpr) : RawExpr := if a == zero then one else .un .exp a

/-- Form the difference *inside* an exponential. Reverse direction under a
negation, so `exp(c - m)` produces `exp(m_old - m_new)`, not a quotient of
potentially enormous exponentials. Shared invariants are not divided out. -/
private def delta (e : RawExpr) (reverse : Bool := false) : RawExpr :=
  if stateFree e then zero else
    match e with
    | .un .neg a => delta a (!reverse)
    | .bin .add a b => add (delta a reverse) (delta b reverse)
    | .bin .sub a b => add (delta a reverse) (delta b (!reverse))
    -- Keep e.g. `α*m` intact: it is the same atom under exp in the original
    -- source and in `exp(α*m_old - α*m_new)`. No unverified rewrite under exp.
    | _ => if reverse then sub e e.atNew else sub e.atNew e

/-- Factor-wise transport. An unchanged factor contributes 1 without any
nonzero assumption; reversing the transport at a denominator gives `old/new`
directly. For a repeated-basis sum we take the ratio of the *combined* slope. -/
private def change (e : RawExpr) (reverse : Bool := false) : RawExpr :=
  if stateFree e then one else
    match e with
    | .un .exp a => expo (delta a reverse)
    | .un .neg a => change a reverse
    | .un .recip a => change a (!reverse)
    | .bin .mul a b => mul (change a reverse) (change b reverse)
    | .bin .div a b => mul (change a reverse) (change b (!reverse))
    | .bin .add (.bin .div x a) (.bin .div y b) =>
      if x == one && y == one then
        -- 1/a + 1/b = (1 + a/b)/a. Never emit a reciprocal of a sum of
        -- underflow-prone reciprocals. `ratEq` checks the resulting candidate.
        let w := add one (quot a b)
        if reverse then mul (quot w w.atNew) (quot a.atNew a)
        else mul (quot w.atNew w) (quot a a.atNew)
      else if reverse then quot e e.atNew else quot e.atNew e
    | .powi a k => power (change a reverse) k
    | _ => if reverse then quot e e.atNew else quot e.atNew e

private inductive Rank where
  | scalar (b : RawExpr)
  | affine (basis slope bias : RawExpr)

private abbrev Attempt := Except RejectReason Rank

private def plus (minus : Bool) (l r : Rank) : Attempt := do
  let op := if minus then sub else add
  match l, r with
  | .scalar x, .scalar y => return .scalar (op x y)
  | .affine c a b, .scalar y => return .affine c a (op b y)
  | .scalar x, .affine c a b => return .affine c (if minus then neg a else a) (op x b)
  | .affine c a b, .affine d u v =>
    if c == d then return .affine c (op a u) (op b v)
    if a == u then return .affine (op c d) a (op b v)
    throw .nonSeparableExpression

private def times : Rank → Rank → Attempt
  | .scalar x, .scalar y => .ok (.scalar (mul x y))
  | .scalar x, .affine c a b | .affine c a b, .scalar x =>
    -- Keep an invariant (possibly zero) on the basis side even if the result
    -- later participates in a sum of several different state coefficients.
    if stateFree x then .ok (.affine (mul x c) a (mul x b))
    else .ok (.affine c (mul x a) (mul x b))
  | .affine c a b, .affine d u v =>
    if b == zero && v == zero then .ok (.affine (mul c d) (mul a u) zero)
    else .error .nonSeparableExpression

private def over : Rank → Rank → Attempt
  | .scalar x, .scalar y => .ok (.scalar (quot x y))
  | .affine c a b, .scalar y =>
    if stateFree y then .ok (.affine (quot c y) a (quot b y))
    else .ok (.affine c (quot a y) (quot b y))
  | .scalar x, .affine d u v =>
    if v == zero then .ok (.affine (quot one d) (quot x u) zero)
    else .error .nonSeparableExpression
  | .affine c a b, .affine d u v =>
    if b == zero && v == zero then .ok (.affine (quot c d) (quot a u) zero)
    else .error .nonSeparableExpression

private def raised (r : Rank) (k : Int) : Attempt := do
  if k == 0 then return .scalar one
  if k == 1 then return r
  match r with
  | .scalar x => return .scalar (power x k)
  | .affine c a b =>
    if b == zero then return .affine (power c k) (power a k) zero
    throw (if k % 2 == 0 then .ambiguousRoot else .nonSeparableExpression)

private def extract (e : RawExpr) : Attempt := do
  if rowFree e then return .scalar e
  if stateFree e then return .affine e one zero
  match e with
  | .bin .add x y => plus false (← extract x) (← extract y)
  | .bin .sub x y => plus true (← extract x) (← extract y)
  | .bin .mul x y => times (← extract x) (← extract y)
  | .bin .div x y => over (← extract x) (← extract y)
  | .un .neg x => plus true (.scalar zero) (← extract x)
  | .un .recip x => over (.scalar one) (← extract x)
  | .powi x k => raised (← extract x) k
  | .un .exp x =>
    match ← extract x with
    | .scalar b => return .scalar (expo b)
    | .affine c a b =>
      if stateFree a then return .affine (expo (mul a c)) (expo b) zero
      throw .nonSeparableExpression
  | .un .ln _ => throw .homomorphismCheckFailed
  | _ => throw .unsupportedExpression

private def affineChange : Rank → RawExpr × RawExpr
  | .scalar b => (one, delta b)
  | .affine _ a b =>
    let s := change a
    (s, if s == one then delta b else sub b.atNew (mul s b))

def propose (k : Reducer) (g : RawExpr) : Except RejectReason (Recipe k) :=
  match k with
  | .sum => do
    match ← extract g with
    | .scalar x => return .sumScale (change x)
    | .affine _ a _ => return .sumScale (change a)
  | .prod => .ok .prodId
  | .max => do
    let (s, b) := affineChange (← extract g)
    return .maxAffine s b
  | .min => do
    let (s, b) := affineChange (← extract g)
    return .minAffine s b
  | .mean => .error .invalidProblem

end NeptuneCAS.Scalar
