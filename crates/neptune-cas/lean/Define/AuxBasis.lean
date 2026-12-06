import Define.Syntax

/-! Certificates proposed for a Sum repair. A feature has both a value per historical row
and a block readout. A candidate specifies the same affine combination of both. -/

namespace NeptuneCAS.AuxBasis

/-- Primitive historical statistics. An absent moment is never modeled as a free scalar in a
solved certificate. `meanZero` is the exact same-slice centered identity, not a per-row zero. -/
inductive Feature where
  | acc
  | unit (i : Nat)
  | sum (i : Nat) (term : RawExpr)
  | meanTotal (i q : Nat)
  | meanZero (i q : Nat)

def Feature.point (p : RepairProblem) : Feature → RawExpr
  | .acc => p.source
  | .unit _ => .lit 1 0
  | .sum _ e => e
  | .meanTotal _ q => .var (.elem q)
  | .meanZero i q => .bin .sub (.var (.elem q)) (.var (.old i))

def Feature.block : Feature → RawExpr
  | .acc => .var .acc
  | .unit i => .var (.count i)
  | .sum i _ => .var (.old i)
  | .meanTotal i _ => .bin .mul (.var (.count i)) (.var (.old i))
  | .meanZero .. => .lit 0 0

abbrev Piece := RawExpr × Feature

/-- Do not simplify this transcription. Equality to these literal affine combinations of
original expressions is what the checker establishes at the row and block levels. -/
def linear (get : Feature → RawExpr) : List Piece → RawExpr
  | [] => .lit 0 0
  | (c,f)::xs => .bin .add (.bin .mul c (get f)) (linear get xs)

structure Candidate where
  pieces : List Piece := []
  repair : RawExpr := .lit 0 0
  divisor : Option RawExpr := none

/-- Keep an outer row-independent divisor outside the sum. Cross-multiplying one copy per
moment instead can exceed the ring checker's budget even for a quadratic covariance. -/
def Candidate.form (c : Candidate) (get : Feature → RawExpr) : RawExpr :=
  match c.divisor with
  | none => linear get c.pieces
  | some d => .bin .div (linear get c.pieces) d

inductive Draft where
  | solved (c : Candidate)
  | needs (rs : List AuxReq)

/-- A recursive subproblem changes the *source*, not just a pair of numbers on the request. -/
def child (p : RepairProblem) (r : AuxReq) : RepairProblem := { p with source := r.term }

end NeptuneCAS.AuxBasis
