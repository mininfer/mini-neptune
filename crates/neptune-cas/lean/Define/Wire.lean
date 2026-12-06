import Define.Syntax

/-! NeptuneCAS wire v1; see `src/lib.rs` for the peer. A ByteArray frames one
message. There is no text parser, role-name convention, host `usize`, or derived enum
serialization in this interface. All lengths are checked *before* iteration/allocation. -/
namespace NeptuneCAS.Wire

private def byteLimit := 1048576
private def nodeLimit := 8192
private def sourceLimit := 256
private def depthLimit := 64
private def producerLimit := 64
private def domainLimit := 1024
private def auxLimit := 256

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

private def boolean : Read Bool := do
  match ← byte with
  | 0 => return false
  | 1 => return true
  | _ => failure

private def list (maxLen : Nat) (item : Read α) : Read (List α) := do
  let n ← uint 2
  let s ← get
  guard (n ≤ maxLen && s.pos + n ≤ s.bytes.size) -- every item has at least one byte
  let mut xs := []
  for _ in [:n] do xs := (← item) :: xs
  return xs.reverse

private def reducer : Read Reducer := do
  match ← byte with
  | 0 => return .sum | 1 => return .prod | 2 => return .max
  | 3 => return .min | 4 => return .mean | _ => failure

private def role : Read Role := do
  match ← byte with
  | 0 => return .old (← uint 2) | 1 => return .new (← uint 2)
  | 2 => return .count (← uint 2) | 3 => return .elem (← uint 2)
  | 4 => return .inv (← uint 2) | 5 => return .acc | _ => failure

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

private def source : Read RawExpr := do
  let s ← get
  let reserve := s.fuel - sourceLimit
  set { s with fuel := s.fuel - reserve }
  let e ← expr depthLimit
  modify fun t => { t with fuel := t.fuel + reserve }
  return e

private def domain : Read (Role × DomainFacts) := do
  let r ← role
  let f ← byte
  guard (f < 16)
  return (r, ⟨f.testBit 0, f.testBit 1, f.testBit 2, f.testBit 3⟩)

private def declared (p : RepairProblem) (r : Role) := (p.domains.lookup r).isSome

private def sourceRole (p : RepairProblem) (oldLimit : Nat) : Role → Bool
  | .old i => i < oldLimit
  | r@(.elem _) | r@(.inv _) => declared p r
  | _ => false

private def domainOK (p : RepairProblem) (r : Role) (d : DomainFacts) : Bool :=
  match r with
  | .old i | .new i => i < p.producers.length
  | .count i => p.producers[i]? == some .mean && !d.mathPositive && !d.fpNonZero
  | .acc => d == {}
  | .elem _ | .inv _ => true

private def wellFormed (p : RepairProblem) : Bool := Id.run do
  let ps := p.producers
  let facts := fun r => (p.domains.lookup r).getD {}
  let samplesOK := fun (rows : List (Nat × Nat)) (kind : Reducer) =>
    rows.all fun (i,q) => ps[i]? == some kind && declared p (.elem q)
  -- A producer has one attested definition, not a list of alternatives to try.
  let witnesses := p.means.map Prod.fst ++ p.maxs.map Prod.fst ++ p.sums.map Prod.fst
  return p.consumer != .mean && (!p.countExact || ps.contains .mean) &&
    (p.domains.map Prod.fst).Nodup && p.domains.all (fun (r,d) => domainOK p r d) &&
    (List.range ps.length).all (fun i => facts (.old i) == facts (.new i)) &&
    p.source.allRoles (sourceRole p ps.length) && witnesses.Nodup &&
    samplesOK p.means .mean && samplesOK p.maxs .max &&
    p.sums.all (fun (i,t) => ps[i]? == some .sum && t.allRoles (sourceRole p i))

private def sample : Read (Nat × Nat) := do return (← uint 2, ← uint 2)

private def problem : Read RepairProblem := do
  let consumer ← reducer
  let producers ← list producerLimit reducer
  let countExact ← boolean
  let domains ← list domainLimit domain
  let body ← source
  let means ← list producers.length sample
  let maxs ← list producers.length sample
  let sums ← list producers.length (do return (← uint 2, ← source))
  let p : RepairProblem := ⟨consumer, producers, body, domains, means, maxs, sums, countExact⟩
  guard (wellFormed p)
  return p

def decodeRequest (bytes : ByteArray) : Option RepairProblem := do
  guard (bytes.size ≤ byteLimit)
  let request : Read RepairProblem := do
    guard ((← byte) == 78 && (← byte) == 81 && (← byte) == 1 && (← byte) == 0)
    problem
  let (req, s) ← request.run { bytes }
  guard (s.pos == bytes.size)
  return req

inductive Kind where
  | general | multiplicative | auxiliary

private def reasonCode : RejectReason → UInt8
  | .invalidProblem => 0 | .noStateDependency => 1 | .unsupportedExpression => 2
  | .ambiguousRoot => 3 | .noSolution => 4 | .nonSeparableExpression => 5
  | .impureRepairCandidate => 6 | .domainViolation => 7 | .homomorphismCheckFailed => 8

def reject (r : RejectReason) : ByteArray := ⟨#[78, 82, 1, 0, reasonCode r]⟩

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

private def putList (maxLen : Nat) (item : α → Write Unit) (xs : List α) : Write Unit := do
  guard (xs.length ≤ maxLen)
  putU 2 xs.length
  xs.forM item

private def putReducer (r : Reducer) : Write Unit := putU 1 <| match r with
  | .sum => 0 | .prod => 1 | .max => 2 | .min => 3 | .mean => 4

private def putRole (r : Role) : Write Unit := do
  let (tag,i) := match r with
    | .old i => (0,i) | .new i => (1,i) | .count i => (2,i) | .elem i => (3,i)
    | .inv i => (4,i) | .acc => (5,0)
  putU 1 tag
  if tag != 5 then putU 2 i

private def putOpaque (allowOpaque : Bool) (arity id : Nat) : Write Unit := do
  guard allowOpaque
  putU 1 17; putU 1 arity; putU 4 id

private def putExpr (allowSourceOnly : Bool) : Nat → RawExpr → Write Unit
  | 0, _ => failure
  | d+1, e => do
    let s ← get
    guard (s.fuel > 0)
    set { s with fuel := s.fuel - 1 }
    let child := putExpr allowSourceOnly d
    match e with
    | .var r => putU 1 0; putRole r
    | .lit m k =>
      guard (literalOK m k)
      putU 1 1; putI 8 m; putI 4 k
    | .un op a =>
      match op with
      | .neg => putU 1 2 | .recip => putU 1 3 | .exp => putU 1 4 | .ln => putU 1 5
      | .sqrt => putU 1 6 | .rsqrt => putU 1 7 | .abs => putU 1 8
      | .opaque id => putOpaque allowSourceOnly 1 id
      child a
    | .bin op a b =>
      match op with
      | .add => putU 1 9 | .sub => putU 1 10 | .mul => putU 1 11
      | .div => putU 1 12 | .max => putU 1 13 | .min => putU 1 14
      | .lt => guard allowSourceOnly; putU 1 18
      | .le => guard allowSourceOnly; putU 1 19
      | .opaque id => putOpaque allowSourceOnly 2 id
      child a; child b
    | .powi a k =>
      guard (k.natAbs ≤ 64)
      putU 1 15; putI 4 k; child a
    | .select c t f => putU 1 16; child c; child t; child f

private def putKind : Kind → Write Unit
  | .general => putU 1 0 | .multiplicative => putU 1 1 | .auxiliary => putU 1 2

private def putGuard : GuardKind → Write Unit
  | .zeroDiff i => do putU 1 0; putU 2 i
  | .zeroElem i => do putU 1 1; putU 2 i
  | .zeroExpProducts => putU 1 2

private def response (status : UInt8) (body : Write Unit) : ByteArray :=
  match body.run { bytes := ⟨#[78, 82, 1, status]⟩ } with
  | some (_, s) => s.bytes
  | none => reject .unsupportedExpression -- never return a partial/truncated success

def solved (kind : Kind) (p : RepairProblem) (h : RawExpr) (gs : List GuardKind) : ByteArray :=
  response 1 do
    putKind kind; putReducer p.consumer; putList producerLimit putReducer p.producers
    putExpr false depthLimit h; putExpr true depthLimit p.source
    putList (2*p.producers.length+1) putGuard gs

def needs (terms : List AuxReq) : ByteArray := response 2 do
  guard (!terms.isEmpty)
  putList auxLimit (fun r => do
    guard (0 < r.totalDeg && r.totalDeg ≤ 32 && r.centeredDeg ≤ r.totalDeg)
    putU 2 r.centeredDeg; putU 2 r.totalDeg; putExpr false depthLimit r.term) terms

end NeptuneCAS.Wire
