import Verification.MinP

namespace NeptuneCAS.MinP

section Examples

local instance : Std.LinearOrderPackage Rat := .ofLE Rat

-- Repeated cutoff ties occupy distinct registers; a later rise can free a slot but not clear overflow.
example : (run [threshold false (0 : Rat)] 1 [some 2, some 2, some 3]).overflow = true := by decide +kernel
example : (run [threshold true (0 : Rat)] 1 [some 2, some 2, some 3]).slots = [none] := by decide +kernel
example : (run [threshold false (0 : Rat)] 0 [none, none]).overflow = false := by decide
-- The looser sibling fills the common pool even though a strict cutoff at the max accepts nothing.
example : anyOverflow [threshold true (0 : Rat), threshold false (-1)] 1
    [[some 3], [some 2, some 2]] = true := by decide +kernel
example : runtimeCap [1, 65535, 8] = 16 := rfl
example : minpValid 0 true = false ∧ minpValid 65535 false = true ∧ minpValid 65536 true = false := by decide
-- Both lanes fit. Re-evaluate survivors at the common maximum, keeping repeated ties.
example : let q := threshold false (-2 : Rat)
    let lanes : List (List (Score Rat)) := [[some 2, some 0, none, some 4], [some 3, some 5, some 3]]
    let g := reducedMax [q] 8 lanes
    let w := fun d : Rat => (2 : Rat) ^ d.floor
    g = some 5 ∧ anyOverflow [q] 8 lanes = false ∧
      evaluateAt w [q] 8 lanes q g = sumAt w q g lanes.flatten ∧
      sumAt w q g lanes.flatten = 2 := by decide +kernel

-- The ninth equal score overflows eight slots; the rescan must include all nine.
example : let q := threshold false (0 : Rat)
    let lanes := [List.replicate 9 (some (1 : Rat))]
    anyOverflow [q] 8 lanes = true ∧
      evaluateAt (fun _ => (1 : Nat)) [q] 8 lanes q (reducedMax [q] 8 lanes) = 9 := by decide +kernel

-- A query below the actual maximum cannot in general use the register branch.
example : let q := threshold false (0 : Rat); let xs : List (Score Rat) := [some 2, some 1]
    sumAt (fun _ => (1 : Nat)) q (some 1) (run [q] 1 xs).slots ≠
      sumAt (fun _ => (1 : Nat)) q (some 1) xs := by decide +kernel

end Examples

end NeptuneCAS.MinP
