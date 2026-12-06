import Define.Wire
import Runtime.Pipeline
import Verification.Guards

namespace NeptuneCAS

private def planReply (p : RepairProblem) : Except RejectReason Plan → ByteArray
  | .error r => Wire.reject r
  | .ok (.scalar h) =>
    -- Only the scalar Sum recipe is a scale by construction. In particular Prod
    -- identity is not a general license to multiply a product accumulator.
    Wire.solved (if p.consumer == .sum then .multiplicative else .general) p h (guards p h)
  | .ok (.auxiliary h) => Wire.solved .auxiliary p h (guards p h)
  | .ok (.needs terms) => Wire.needs terms

/-- Owned request and result; the native shim supplies the single-message framing. -/
@[export neptune_cas_solve_v1] def solveBytes (req : ByteArray) : ByteArray :=
  match Wire.decodeRequest req with
  | none => Wire.reject .invalidProblem
  | some p => planReply p (solveOrPlanRepair p)

end NeptuneCAS
