import Define.AuxBasisDegree

/-! Expand the old and new source in the same coordinates. Choose a multiplier for the
accumulator, then express residual monomials using available block statistics or request
missing terms of smaller degree. -/

namespace NeptuneCAS.AuxBasis
open Basis

private def sub (ctx : Domains) (a b : E) : E :=
  if eqC ctx a b then zero else add a (neg b)

private def Candidate.use (s : Candidate) (c : E) (f : Feature) : Candidate :=
  { s with pieces := (c,f) :: s.pieces, repair := add s.repair (mul c f.block) }

/-- A weighted zero is justified by the two *original* admitted sums. After summation the
checker must establish `S_wx - (S_wx / W)*W = 0`; it cannot just discard a weighted delta. -/
private def weightedZero (s : Candidate) (γ : E) : Atom → Atom → Option Candidate
  | .delta (.weighted wi xi w _ wt wxt), .raw (.var (.elem v)) =>
    if v != w then none else
    let μ := divide (old xi) (old wi)
    some { s with pieces := (γ,.sum xi wxt) :: (neg (mul γ μ),.sum wi wt) :: s.pieces }
  | _, _ => none

def draft (p : RepairProblem) : Search Draft := do
  if !withinBudget p then throw .unsupportedExpression
  let as := anchors p
  let (src,den) := match p.source with
    | .bin .div t d => if d.allRoles noElem then (t,some d) else (p.source,none)
    | _ => (p.source,none)
  let α ← expand p.domains as src
  let β ← expand p.domains as src.atNew
  let some (lead,a) := leading α | throw .nonSeparableExpression
  let b := coefficient β lead
  let ratio ← if eqC p.domains a b then pure one else do
    if !nonZero p.domains a then throw .domainViolation
    pure (divide b a)
  let available := p.sums.filterMap fun (i,e) => do
    guard (usableSum p i e)
    let [(m,k)] ← (expand p.domains as e).toOption | none
    return (i,e,m,k)
  let keys := (α ++ β).foldl (fun ks t => if ks.any (sameKey t.1) then ks else t.1 :: ks) ([] : List Key)
  let mut s : Candidate := ({} : Candidate).use (mul ratio (den.getD one)) .acc
  let mut rs : List AuxReq := []
  for m in keys do
    if sameKey m lead then continue
    let γ := sub p.domains (coefficient β m) (mul ratio (coefficient α m))
    if eqC p.domains γ zero then continue
    if let [.delta (.mean i q)] := m then
      s := s.use γ (.meanZero i q)
      continue
    if let [u,v] := m then
      if let some s' := (weightedZero s γ u v).orElse (fun _ => weightedZero s γ v u) then
        s := s'
        continue
    if m.isEmpty then
      let some i := (List.range p.producers.length).find? (fun i => kind p i .mean) |
        throw .nonSeparableExpression
      if !p.countExact then throw .invalidProblem
      s := s.use γ (.unit i)
      continue
    if let some (i,e,_,k) := available.find? (fun (_,_,m',k) => sameKey m m' && nonZero p.domains k) then
      s := s.use (divide γ k) (.sum i e)
      continue
    if let [.raw (.var (.elem q))] := m then
      if let some (i,_) := p.means.find? (fun (i,z) => q == z && kind p i .mean && p.countExact) then
        s := s.use γ (.meanTotal i q)
        continue
    let d := degree m
    if (degree lead).1 == 0 || degreeCode (degree lead) ≤ degreeCode d || !guarded m then
      throw .nonSeparableExpression
    let term := keyExpr m
    if !term.comparisonsOK false then throw .unsupportedExpression
    if !domainOK p.domains term || !domainOK p.domains term.atNew then throw .domainViolation
    rs := ⟨term,d.1,d.2⟩ :: rs
  if rs.isEmpty then
    let dd := den.map RawExpr.atNew
    return .solved { s with divisor := dd, repair := dd.elim s.repair (divide s.repair) }
  return .needs (rs.mergeSort (fun r t => degreeCode (r.centeredDeg,r.totalDeg) ≤ degreeCode (t.centeredDeg,t.totalDeg)))

end NeptuneCAS.AuxBasis
