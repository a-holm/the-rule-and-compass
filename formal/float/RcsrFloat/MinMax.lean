import RcsrFloat.Basic

/-!
`f64::min` and `f64::max` on bit patterns and the laws X1 and X2 of `ArithLaws`.

Limits: `natMin` and `natMax` restate `f64::min` and `f64::max` by hand through the order key: a NaN operand is
ignored, two non-NaN operands give the one with the smaller (larger) key, the left one on equal keys. Which zero a
tie of `+0.0` and `-0.0` returns is not stated. The tie to Rust is the test fields `min_key` and `max_key` of
`ieee_order_laws`.
-/

namespace Rcsr.FloatLaws

/-- `f64::min` on bit patterns. -/
def natMin (a b : BitVec 64) : BitVec 64 :=
  if Prim.isNaN a then b else if Prim.isNaN b then a else if Prim.key b < Prim.key a then b else a

/-- `f64::max` on bit patterns. -/
def natMax (a b : BitVec 64) : BitVec 64 :=
  if Prim.isNaN a then b else if Prim.isNaN b then a else if Prim.key a < Prim.key b then b else a

/-- X1. On non-NaN operands the result is not NaN and has the smaller key. -/
theorem natMin_key (a b : BitVec 64) (ha : Prim.isNaN a = false) (hb : Prim.isNaN b = false) :
    Prim.isNaN (natMin a b) = false ∧ Prim.key (natMin a b) = min (Prim.key a) (Prim.key b) := by
  unfold natMin
  simp only [ha, hb, Bool.false_eq_true, ite_false]
  split
  · exact ⟨hb, by omega⟩
  · exact ⟨ha, by omega⟩

/-- X2. On non-NaN operands the result is not NaN and has the larger key. -/
theorem natMax_key (a b : BitVec 64) (ha : Prim.isNaN a = false) (hb : Prim.isNaN b = false) :
    Prim.isNaN (natMax a b) = false ∧ Prim.key (natMax a b) = max (Prim.key a) (Prim.key b) := by
  unfold natMax
  simp only [ha, hb, Bool.false_eq_true, ite_false]
  split
  · exact ⟨hb, by omega⟩
  · exact ⟨ha, by omega⟩

end Rcsr.FloatLaws
