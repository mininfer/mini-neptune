import Define.Wire

/-! Hand-written packets, not encode/decode of the same representation. The first fixture
is also asserted by the Rust writer. These tests need only the real syntax and wire types. -/
namespace NeptuneCAS.WireTests
open Wire

private abbrev Bytes := List UInt8
private def ba (xs : Bytes) : ByteArray := ⟨xs.toArray⟩
private def accepted (xs : Bytes) := (decodeRequest (ba xs)).isSome
private def old : Bytes := [0,0,0,0]
private def row : Bytes := [0,3,42,0]

private def fixture : Bytes := [78,81,1,0, 0,1,0,2, 0, 4,0,
  0,0,0,11, 1,0,0,11, 3,42,0,4, 4,52,18,2,
  16, 0,4,52,18, 17,2,239,205,171,137, 0,3,42,0,
  1,253,255,255,255,255,255,255,255,206,251,255,255,
  10,0,3,42,0,0,0,0,0, 0,0, 1,0,0,0,42,0, 0,0]

#guard match decodeRequest (ba fixture) with
  | some p => p.consumer == .sum && p.producers == [.max] && !p.countExact &&
      p.means.isEmpty && p.sums.isEmpty && p.maxs == [(0,42)] &&
      p.domains.lookup (.inv 4660) == some { mathPositive := true } &&
      p.domains.lookup (.elem 42) == some { fpNonZero := true } &&
      p.domains.lookup (.old 0) == some ⟨true,true,false,true⟩ &&
      p.source == .select (.var (.inv 4660))
        (.bin (.opaque 0x89abcdef) (.var (.elem 42)) (.lit (-3) (-1074)))
        (.bin .sub (.var (.elem 42)) (.var (.old 0)))
  | _ => false
#guard (List.range fixture.length).all (fun n => !accepted (fixture.take n))
#guard !accepted (fixture ++ [0])
#guard !accepted (fixture.set 2 2)
#guard !accepted (fixture.set 3 1)
#guard !accepted [78,81,1,2,255,255,1]
#guard !accepted (fixture.set 3 3)

-- One Max, one declared row. Each section below includes its own count.
private def packet (body : Bytes := old) (domains : Bytes := [1,0,3,42,0,0])
    (facts : Bytes := [0,0,0,0,0,0]) (producer : UInt8 := 2) (count : UInt8 := 0) : Bytes :=
  [78,81,1,0,0,1,0,producer,count] ++ domains ++ body ++ facts

#guard accepted (packet row) && accepted (packet ([17,1,0,0,0,0] ++ row))
#guard !accepted (packet [255]) && !accepted (packet [0,6,0,0])
#guard !accepted (packet old (producer := 5)) && !accepted (packet old (count := 2))
#guard !accepted (packet old (count := 1)) -- no Mean whose count could be bounded
#guard !accepted (packet old [1,0,3,42,0,16]) -- unknown domain bit
#guard !accepted (packet old [2,0,3,42,0,1,3,42,0,1]) -- even identical duplicates fail
#guard !accepted (packet old [2,0,0,0,0,0,1,0,0,7]) -- new slot claims stronger facts
#guard !accepted (packet old [1,0,2,0,0,1]) -- count of a non-Mean
#guard !accepted (packet old [1,0,5,7]) -- an arbitrary accumulator has no supplied sign
#guard !accepted (packet old [255,255]) && !accepted (packet old [1,0,0,1,0,0])
#guard !accepted (packet [0,0,1,0]) && !accepted (packet [0,4,42,0])
#guard !accepted (packet [0,1,0,0]) && !accepted (packet [0,2,0,0]) && !accepted (packet [0,5])
#guard !accepted (packet (facts := [1,0,0,0,42,0,0,0,0,0])) -- wrong witness reducer
#guard !accepted (packet (facts := [0,0,1,0,0,0,43,0,0,0])) -- undeclared sample
#guard !accepted (packet (facts := [0,0,1,0,1,0,42,0,0,0])) -- no such producer
#guard !accepted (packet (producer := 0) (facts := [0,0,0,0,1,0,0,0] ++ old)) -- cyclic sum
#guard accepted (packet (producer := 0) (facts := [0,0,0,0,1,0,0,0] ++ row))
#guard !accepted ([78,81,1,0,0,2,0,2,2,0,2,0,3,42,0,0,3,43,0,0] ++ old ++
  [0,0,2,0,0,0,42,0,0,0,43,0,0,0]) -- one producer, two conflicting samples
#guard !accepted (packet [17,0,0,0,0,0]) && !accepted (packet ([17,3,0,0,0,0] ++ row ++ row ++ row))
#guard !accepted (packet ([15,65,0,0,0] ++ old))
#guard accepted (packet ([15,192,255,255,255] ++ old)) -- signed -64, not uint32

private def lit (m e : Bytes) : Bytes := [1] ++ m ++ e
private def one : Bytes := [1,0,0,0,0,0,0,0]
#guard accepted (packet (lit one [206,251,255,255])) -- smallest positive subnormal
#guard !accepted (packet (lit one [205,251,255,255])) -- underflow
#guard !accepted (packet (lit one [0,4,0,0])) -- overflow
#guard !accepted (packet (lit [0,0,0,0,0,0,0,0] [1,0,0,0]))
#guard !accepted (packet (lit [2,0,0,0,0,0,0,0] [255,255,255,255]))
#guard !accepted (packet (lit [1,0,0,0,0,0,32,0] [0,0,0,0])) -- not exact at this width
#guard accepted (packet (List.replicate 63 2 ++ old)) && !accepted (packet (List.replicate 64 2 ++ old))

private def tree : Nat → Bytes
  | 0 => row
  | n+1 => let a := tree n; [9] ++ a ++ a
#guard accepted (packet (tree 7)) && !accepted (packet (tree 8))

-- 255 nodes per definition, all valid sums. The budget does not reset at a list boundary.
private def wide (n : Nat) : Bytes :=
  [78,81,1,0,0,n.toUInt8,0] ++ List.replicate n 0 ++ [0,1,0,3,42,0,0] ++ old ++
  [0,0,0,0,n.toUInt8,0] ++ (List.range n).flatMap (fun i => [i.toUInt8,0] ++ tree 7)
#guard accepted (wide 32) && !accepted (wide 33)
#guard (decodeRequest ⟨Array.replicate 1048577 0⟩).isNone

private def p : RepairProblem := { consumer := .sum, producers := [.max], source := .var (.old 0) }
#guard (solved .multiplicative p (.var .acc) [.zeroDiff 0]).data ==
  #[78,82,1,1,1,0,1,0,2,0,5,0,0,0,0,1,0,0,0,0]
#guard (needs [⟨.var (.elem 42),0,1⟩]).data == #[78,82,1,2,1,0,0,0,1,0,0,3,42,0]
#guard (reject .domainViolation).data == #[78,82,1,0,7]
#guard (solved .general p (.lit (-3) (-1074)) []).data ==
  #[78,82,1,1,0,0,1,0,2,1,253,255,255,255,255,255,255,255,206,251,255,255,0,0,0,0,0,0]
#guard (solved .general p (.var (.inv 65536)) []).data == (reject .unsupportedExpression).data
#guard (solved .general p (.un (.opaque 0) (.var .acc)) []).data == (reject .unsupportedExpression).data
#guard (needs [⟨.lit 1 1024,0,1⟩]).data == (reject .unsupportedExpression).data

-- Ordered operands are independent of the strictness bit. Source syntax survives
-- decoding, while the same operation cannot be emitted as a scalar or auxiliary instruction.
private def comparisonPacket (tag : UInt8) := packet ([tag] ++ old ++ row)
#guard match decodeRequest (ba (comparisonPacket 18)), decodeRequest (ba (comparisonPacket 19)) with
  | some a, some b =>
      a.source == .bin .lt (.var (.old 0)) (.var (.elem 42)) &&
      b.source == .bin .le (.var (.old 0)) (.var (.elem 42))
  | _, _ => false
#guard [Binary.lt, Binary.le].all fun op =>
  let cmp := RawExpr.bin op (.var (.old 0)) (.var (.elem 42))
  (solved .general p cmp []).data == (reject .unsupportedExpression).data &&
  (needs [⟨cmp,0,1⟩]).data == (reject .unsupportedExpression).data

end NeptuneCAS.WireTests
