import NeptuneCAS
import Lean.Elab.BuiltinCommand
import Lean.Util.CollectAxioms
import Lean.Util.Sorry
import Lean.Compiler.ImplementedByAttr
import Lean.Compiler.ExternAttr
import Lean.Compiler.ExportAttr
import Lean.Compiler.CSimpAttr
import Lean.Meta.Constructions.CtorIdx

/-! This module runs only at build time. The native archive imports no elaborator. -/
open Lean NeptuneCAS

private def checkedSolve : (p : FoldProblem) → Except RejectReason (Solution p) :=
  NeptuneCAS.solve

private theorem contract (p : FoldProblem) (s : Solution p) :
    checkedSolve p = .ok s →
    Equivalent p s.plan ∧ Closed s.plan ∧ Associative s.plan ∧ Commutative s.plan :=
  fun _ => ⟨s.equivalent, s.closed, s.associative, s.commutative⟩

private theorem wireContract (req : ByteArray) (p : FoldProblem) (s : Solution p)
    (decoded : Wire.decodeGraph req = some p) (solved : solve p = .ok s) :
    solveGraphBytes req = Wire.graphReply req s.plan := by
  simp only [solveGraphBytes, decoded, solved]

run_cmd do
  let env ← getEnv
  let entry := ``NeptuneCAS.solveGraphBytes
  unless getExportNameFor? env entry == some `neptune_cas_solve_v4 do
    throwError "unexpected NeptuneCAS export"
  let audit := fun (root : Name) => do
    for ax in ← collectAxioms root do
      unless #[``propext, ``Classical.choice, ``Quot.sound].contains ax do
        throwError "{root} depends on unapproved axiom {ax}"
  audit ``NeptuneCAS.solve
  audit ``NeptuneCAS.Solution.reordered
  audit ``contract
  audit entry
  audit ``wireContract

  -- Also reject dormant proof holes, including private declarations that
  -- no current solution happens to use.
  let dir := (System.FilePath.mk (← getFileName)).parent.getD "."
  for root in ["Define", "Solver"] do
    for file in ← (dir / root).walkDir do
      if file.extension != some "lean" then continue
      let parts := (file.withExtension "").components.drop dir.components.length
      let mod := parts.foldl Name.str .anonymous
      unless (env.getModuleIdx? mod).isSome do
        throwError "CAS module {mod} is outside the audited import graph"
  let project := fun mod => #[`NeptuneCAS, `Define, `Solver].any (·.isPrefixOf mod)
  for mod in env.header.moduleNames, data in env.header.moduleData do
    unless project mod do continue
    for info in data.constants do
      if info.isAxiom then throwError "project axiom {info.name} in {mod}"
      if info.type.hasSorry || (info.value? (allowOpaque := true)).any Expr.hasSorry then
        throwError "declaration {info.name} in {mod} uses sorryAx"

  -- Kernel proofs do not constrain compiler-only replacements. Check the
  -- project-owned definitions reachable from the actual exported function.
  let localDecl := fun n => (env.getModuleIdxFor? n).any fun idx =>
    project env.header.moduleNames[idx.toNat]!
  let replacements := (Compiler.CSimp.ext.getState env).map
  let mut seen : NameSet := {}
  let mut todo := #[entry]
  while let some name := todo.back? do
    todo := todo.pop
    if seen.contains name then continue
    seen := seen.insert name
    if let some rewrite := replacements.find? name then
      if localDecl rewrite.thmName then
        audit rewrite.thmName
        todo := todo.push rewrite.thmName
    unless localDecl name do continue
    let info ← getConstInfo name
    if info.isUnsafe || info.isPartial || isExtern env name then
      throwError "unverified runtime implementation for {name}"
    if let some impl := Compiler.getImplementedBy? env name then
      -- Lean generates T.ctorIdx for derived equality on inductive types.
      -- Admit only its own constructor-tag primitive, never a name suffix alone.
      let some body := (← getConstInfo impl).value? | throwError "missing body for {impl}"
      let tag := body.getLambdaBody
      unless (isCtorIdxCore? env name).isSome && impl == name.str "_impl" &&
          tag.isAppOfArity ``getObjTagNat 2 && tag.appArg! == .bvar 0 do
        throwError "unverified implemented_by for {name}: {impl}"
    for dep in info.getUsedConstantsAsSet do
      todo := todo.push dep
  unless seen.contains ``NeptuneCAS.solve do
    throwError "exported NeptuneCAS entry does not call solve"
