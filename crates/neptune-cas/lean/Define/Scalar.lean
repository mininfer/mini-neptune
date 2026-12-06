import Define.Syntax

/-! Reducer-indexed scalar repair templates and their source expressions. -/
namespace NeptuneCAS
namespace Scalar

def zero : RawExpr := .lit 0 0
def one : RawExpr := .lit 1 0

def stateFree (e : RawExpr) : Bool :=
  e.allRoles fun | .old _ | .new _ => false | _ => true

/-- The reducer index rules out applying a Sum action to a Prod (and there is
no scalar Mean action). Product admits identity only, still subject to replacement. -/
inductive Recipe : Reducer → Type where
  | sumScale (s : RawExpr) : Recipe .sum
  | prodId : Recipe .prod
  | maxAffine (s b : RawExpr) : Recipe .max
  | minAffine (s b : RawExpr) : Recipe .min

def scaleBy (s t : RawExpr) : RawExpr := if s = one then t else .bin .mul t s
def shiftBy (b t : RawExpr) : RawExpr := if b = zero then t else .bin .add t b

def Recipe.plug {k} (q : Recipe k) (t : RawExpr) : RawExpr :=
  match q with
  | .sumScale s => scaleBy s t
  | .prodId => t
  | .maxAffine s b | .minAffine s b => shiftBy b (scaleBy s t)

end Scalar
end NeptuneCAS
