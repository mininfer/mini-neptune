import Define.DomainPos

namespace NeptuneCAS
open DomainPos

namespace DomainPos

/-- Sufficient literal test, without conversion through a host float or materializing `2^e`.
The leading bit must be in the normal binades and all bits below the f32 significand zero.
Reject dyadics that only *round* to a normal, rather than guessing a conversion mode. -/
private def normalF32 (m e : Int) : Bool :=
  let a := m.natAbs
  let hi := a.log2
  let top := (hi : Int) + e
  let drop := hi - 23
  a != 0 && -126 ≤ top && top ≤ 127 && ((a >>> drop) <<< drop) == a

/-- A magnitude floor (at least min-normal) *if finite*, not a finiteness or error bound. -/
private structure Machine where
  nn : Bool := false
  floor : Bool := false

private def Machine.common (a b : Machine) : Machine := ⟨a.nn && b.nn, a.floor && b.floor⟩

private def machine (ctx : Domains) : RawExpr → Machine
  | .var r => let d := (ctx.lookup r).getD {}; ⟨d.nonNegative, d.fpNonZero⟩
  | .lit m e => ⟨decide (0 ≤ m), normalF32 m e⟩
  | .un op a =>
    let s := machine ctx a
    match op with
    | .neg => ⟨false, s.floor⟩
    | .abs => ⟨true, s.floor⟩
    | .sqrt | .rsqrt => ⟨s.nn, s.nn && s.floor⟩
    | .exp => ⟨true, false⟩
    | .recip => ⟨s.nn, false⟩
    | .ln | .opaque _ => {}
  | .bin op a b =>
    let s := machine ctx a
    let t := machine ctx b
    let nn := s.nn && t.nn
    match op with
    -- Adding a nonnegative magnitude cannot flush a positive normal addend to zero.
    | .add => ⟨nn, nn && (s.floor || t.floor)⟩
    | .mul => ⟨nn || decide (a = b), false⟩
    | .div => ⟨nn, false⟩
    | .min | .max => s.common t
    | .sub | .lt | .le | .opaque _ => {}
  | .powi a k =>
    let s := machine ctx a
    if k = 0 then ⟨true, true⟩ else if k = 1 then s else ⟨s.nn || k.natAbs % 2 == 0, false⟩
  | .select _ t f => (machine ctx t).common (machine ctx f)

/-- If lowering forms `1 / a^n`, a normal `a` alone does not protect that division.
Beyond the first power recognize only exact powers of two that stay in the normal binades. -/
private def poweredFloor (ctx : Domains) (a : RawExpr) (n : Nat) : Bool :=
  if n = 1 then (machine ctx a).floor else match a with
    | .lit m e =>
      let hi := m.natAbs.log2
      let top := ((hi : Int) + e) * n
      normalF32 m e && m.natAbs == 1 <<< hi && -126 ≤ top && top ≤ 127
    | _ => false

private def machineCheck (ctx : Domains) (q : DomainObligation) : Bool :=
  match q.1 with
  | .nonzero => (machine ctx q.2).floor
  | .nonnegative => (machine ctx q.2).nn
  | .positive => let s := machine ctx q.2; s.nn && s.floor
  | .negPower n => poweredFloor ctx q.2 n

end DomainPos

/-- Independent preflight for the *actual syntax* to be evaluated in f32. Call on each
source/repair in addition to `domainOK`. It checks divisors, reciprocals and negative
powers, and checks the arguments of sqrt/rsqrt/ln. It does not read `mathPositive`.

This is a conservative underflow/flush-to-zero filter for finite f32 inputs **and
intermediates**, assuming the supplied machine facts hold for those values. It does not
establish those premises, exclude overflow/NaN, verify a device's approximate math or
lowering, or prove IEEE equality of a repair. `domainOK_sound` is not an FP theorem. -/
def fpSafe (ctx : Domains) (e : RawExpr) : Bool :=
  (collectDomains e).any (·.all (machineCheck ctx))

end NeptuneCAS
