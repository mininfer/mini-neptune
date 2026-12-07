import Solver.Graph

namespace NeptuneCAS

/-- Public Lean contract. The native boundary serializes only the plan. -/
def solve (p : FoldProblem) : Except RejectReason (Solution p) := do
  Graph.validate p
  let solution ← Solver.solve p
  let f := solution.plan
  if !Graph.boundedPlan f || f.finish.size != p.outputs.size ||
      !(Graph.allExprs f).all Graph.arithmetic then throw .unsupportedExpression
  if !Graph.domainsOK {folds := #[f], outputs := #[], domains := p.domains} then
    throw .domainViolation
  return solution

end NeptuneCAS

/-! Fold graph FFI, wire version 4. The caller provides a single bounded byte
array with little-endian fields. All expressions share one node budget. -/
namespace NeptuneCAS.Wire

private def byteLimit := 1048576
private def nodeLimit := 8192
private def depthLimit := 64
private def graphLimit := 64

private structure Input where
  bytes : ByteArray
  pos : Nat := 0
  fuel : Nat := nodeLimit
private abbrev Read := StateT Input Option

private def byte : Read Nat := fun s => do
  let b ← s.bytes[s.pos]?
  return (b.toNat, { s with pos := s.pos + 1 })

private def uint (width : Nat) : Read Nat := do
  let mut value := 0
  for i in [:width] do
    value := value ||| ((← byte) <<< (8*i))
  return value

private def sint (width : Nat) : Read Int := do
  let n ← uint width
  let modulus := 2 ^ (8*width)
  return if n < modulus / 2 then (n : Int) else (n : Int) - modulus

private def list (maxLen : Nat) (item : Read α) : Read (List α) := do
  let n ← uint 2
  let s ← get
  guard (n ≤ maxLen && s.pos + n ≤ s.bytes.size) -- every item has at least one byte
  let mut xs := []
  for _ in [:n] do xs := (← item) :: xs
  return xs.reverse

private def role : Read Role := do
  match ← byte with
  | 3 => return .elem (← uint 2)
  | 4 => return .inv (← uint 2)
  | 6 => return .producer (← uint 2) (← uint 2)
  | 7 => return .left (← uint 2)
  | 8 => return .right (← uint 2)
  | 9 => return .leftCount
  | 10 => return .rightCount
  | _ => failure

/-- Canonical exact binary64 values, *including* subnormals. Never compute `2^e`
from an unchecked exponent or round via a floating-point intermediate. -/
private def literalOK (m e : Int) : Bool :=
  if m == 0 then e == 0 else
    m.natAbs % 2 == 1 && m.natAbs < 2^53 && -1074 ≤ e && e + (m.natAbs.log2 : Int) ≤ 1023

private def expr : Nat → Read RawExpr
  | 0 => failure
  | d+1 => do
    let s ← get
    guard (s.fuel > 0)
    set { s with fuel := s.fuel - 1 }
    let child := expr d
    match ← byte with
    | 0 => return .var (← role)
    | 1 =>
      let m ← sint 8
      let e ← sint 4
      guard (literalOK m e)
      return .lit m e
    | 2 => return .un .neg (← child) | 3 => return .un .recip (← child)
    | 4 => return .un .exp (← child) | 5 => return .un .ln (← child)
    | 6 => return .un .sqrt (← child) | 7 => return .un .rsqrt (← child)
    | 8 => return .un .abs (← child)
    | 9 => return .bin .add (← child) (← child) | 10 => return .bin .sub (← child) (← child)
    | 11 => return .bin .mul (← child) (← child) | 12 => return .bin .div (← child) (← child)
    | 13 => return .bin .max (← child) (← child) | 14 => return .bin .min (← child) (← child)
    | 15 =>
      let k ← sint 4
      guard (k.natAbs ≤ 64)
      return .powi (← child) k
    | 16 => return .select (← child) (← child) (← child)
    | 17 =>
      let arity ← byte
      let id ← uint 4
      match arity with
      | 1 => return .un (.opaque id) (← child)
      | 2 => return .bin (.opaque id) (← child) (← child)
      | _ => failure
    | 18 => return .bin .lt (← child) (← child)
    | 19 => return .bin .le (← child) (← child)
    | _ => failure

private def domain : Read (Role × DomainFacts) := do
  let r ← role
  let f ← byte
  guard (f < 16)
  return (r, ⟨f.testBit 0, f.testBit 1, f.testBit 2, f.testBit 3⟩)

private def graphExprs : Read (Array RawExpr) := do
  return (← list graphLimit (expr depthLimit)).toArray

private def graphPlan : Read FoldPlan := do
  return { singleton := ← graphExprs, merge := ← graphExprs, finish := ← graphExprs }

/-- Graph syntax uses one shared expression budget across all folds and outputs.
Unspecified input facts are unknown. Graph scope checks belong to the solver. -/
def decodeGraph (bytes : ByteArray) : Option FoldProblem := do
  guard (bytes.size ≤ byteLimit)
  let request : Read FoldProblem := do
    guard ((← byte) == 78 && (← byte) == 81 && (← byte) == 4 && (← byte) == 0)
    let domains ← list graphLimit domain
    guard ((domains.map Prod.fst).Nodup && domains.all (fun (r,_) =>
      match r with | .elem _ | .inv _ => true | _ => false))
    let folds ← list graphLimit graphPlan
    return { folds := folds.toArray, outputs := ← graphExprs, domains }
  let (req, s) ← request.run { bytes }
  guard (s.pos == bytes.size)
  return req

private def reasonCode : RejectReason → UInt8
  | .invalidProblem => 0
  | .unsupportedExpression => 2
  | .nonSeparableExpression => 5
  | .domainViolation => 7
  | .homomorphismCheckFailed => 8

def rejectGraph (r : RejectReason) : ByteArray := ⟨#[78, 82, 4, 0, reasonCode r]⟩

private structure Output where
  bytes : ByteArray
  fuel : Nat := nodeLimit
private abbrev Write := StateT Output Option

private def putU (width n : Nat) : Write Unit := fun s => do
  guard (n < 2^(8*width) && s.bytes.size + width ≤ byteLimit)
  let mut bs := s.bytes
  for i in [:width] do bs := bs.push ((n >>> (8*i)).toUInt8)
  return ((), { s with bytes := bs })

private def putI (width : Nat) (v : Int) : Write Unit := do
  let modulus : Nat := 2^(8*width)
  let half : Int := (modulus / 2 : Nat)
  guard (-half ≤ v && v < half)
  putU width (if v < 0 then modulus - v.natAbs else v.toNat)

private def putRole (r : Role) : Write Unit := do
  match r with
  | .elem i => putU 1 3; putU 2 i
  | .inv i => putU 1 4; putU 2 i
  | .left i => putU 1 7; putU 2 i
  | .right i => putU 1 8; putU 2 i
  | .leftCount => putU 1 9
  | .rightCount => putU 1 10
  | .producer .. => failure

private def putExpr : Nat → RawExpr → Write Unit
  | 0, _ => failure
  | d+1, e => do
    let s ← get
    guard (s.fuel > 0)
    set { s with fuel := s.fuel - 1 }
    let child := putExpr d
    match e with
    | .var r => putU 1 0; putRole r
    | .lit m k =>
      guard (literalOK m k)
      putU 1 1; putI 8 m; putI 4 k
    | .un op a =>
      match op with
      | .neg => putU 1 2 | .recip => putU 1 3 | .exp => putU 1 4 | .ln => putU 1 5
      | .sqrt => putU 1 6 | .rsqrt => putU 1 7 | .abs => putU 1 8
      | .opaque _ => failure
      child a
    | .bin op a b =>
      match op with
      | .add => putU 1 9 | .sub => putU 1 10 | .mul => putU 1 11
      | .div => putU 1 12 | .max => putU 1 13 | .min => putU 1 14
      | .lt | .le | .opaque _ => failure
      child a; child b
    | .powi a k =>
      guard (k.natAbs ≤ 64)
      putU 1 15; putI 4 k; child a
    | .select c t f => putU 1 16; child c; child t; child f

/-- A successful reply echoes the validated request, including its domain facts.
Encoding failure discards the entire partial result. -/
def graphReply (req : ByteArray) (f : FoldPlan) : ByteArray :=
  let body : Write Unit := do
    for xs in [f.singleton, f.merge, f.finish] do
      guard (xs.size ≤ graphLimit)
      putU 2 xs.size
      xs.forM (putExpr depthLimit)
  if req.size + 4 > byteLimit then rejectGraph .unsupportedExpression else
  match body.run { bytes := (⟨#[78, 82, 4, 1]⟩ : ByteArray) ++ req } with
  | some (_, s) => s.bytes
  | none => rejectGraph .unsupportedExpression

end NeptuneCAS.Wire

namespace NeptuneCAS

@[export neptune_cas_solve_v4] def solveGraphBytes (req : ByteArray) : ByteArray :=
  match Wire.decodeGraph req with
  | none => Wire.rejectGraph .invalidProblem
  | some p => match solve p with
    | .error reason => Wire.rejectGraph reason
    | .ok solution => Wire.graphReply req solution.plan

end NeptuneCAS
