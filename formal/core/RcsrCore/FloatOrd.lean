import RcsrCore.Prim

/-!
The order skeleton of binary64 that the book and interval models read, and its instance on bit patterns.

A carrier `F` has a NaN test and an integer order key. Two non-NaN values compare as their keys do. `+0.0` and
`-0.0` share one key, so no statement over this class can see the sign of a zero. The comparisons `gt`, `le`,
`feq` and the test `fin` are definitions, false on NaN as the Rust and C operators are.

Limits: that the key order on `BitVec 64` is the value order of doubles is `Rcsr.FloatOrder.key_lt_iff_sval_lt`.
That Rust compares two `f64` this way is the definition of the IEEE 754 comparison, not a theorem here.
-/

namespace Rcsr

/-- Order skeleton of binary64. -/
class FloatOrd (F : Type) where
  isNaN : F → Bool
  key : F → Int
  top : Int
  top_pos : 0 < top
  key_le : ∀ x, isNaN x = false → key x ≤ top
  key_ge : ∀ x, isNaN x = false → -top ≤ key x

namespace FloatOrd
variable {F : Type} [FloatOrd F]

/-- `x.is_finite()`. -/
def fin (x : F) : Bool := !isNaN x && decide (-(top F) < key x) && decide (key x < top F)
/-- `x > y`. -/
def gt (x y : F) : Bool := !isNaN x && !isNaN y && decide (key y < key x)
/-- `x <= y`. -/
def le (x y : F) : Bool := !isNaN x && !isNaN y && decide (key x ≤ key y)
/-- `x == y`. -/
def feq (x y : F) : Bool := !isNaN x && !isNaN y && decide (key x = key y)

theorem fin_not_nan (x : F) (h : fin x = true) : isNaN x = false := by
  simp only [fin, Bool.and_eq_true, Bool.not_eq_true'] at h
  exact h.1.1

theorem fin_key (x : F) (h : fin x = true) : -(top F) < key x ∧ key x < top F := by
  simp only [fin, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.2, h.2⟩

theorem gt_key (x y : F) (h : gt x y = true) : isNaN x = false ∧ isNaN y = false ∧ key y < key x := by
  simp only [gt, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

theorem le_key (x y : F) (h : le x y = true) : isNaN x = false ∧ isNaN y = false ∧ key x ≤ key y := by
  simp only [le, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

/-- On two non-NaN values `<=` is the negation of `>`. -/
theorem le_eq_not_gt (x y : F) (hx : isNaN x = false) (hy : isNaN y = false) : le x y = !gt x y := by
  simp only [le, gt, hx, hy, Bool.not_false, Bool.true_and]
  by_cases h : key x ≤ key y
  · have h' : ¬ key y < key x := by omega
    simp [h, h']
  · have h' : key y < key x := by omega
    simp [h, h']

end FloatOrd

open Rcsr.Prim in
/-- A non-NaN bit pattern has a key in `[-TOPi, TOPi]`. -/
theorem Prim.key_range (b : W) (h : Prim.isNaN b = false) : -TOPi ≤ key b ∧ key b ≤ TOPi := by
  have h1 : ((-TOP).sle (fold b) && (fold b).sle TOP) = true := by
    simp only [Prim.isNaN, fold, TOP, SIGN] at *
    rcsr_bv
  simp only [Bool.and_eq_true, BitVec.sle_iff_toInt_le] at h1
  have hT : TOP.toInt = TOPi := by decide
  have hnT : (-TOP).toInt = -TOPi := by decide
  simp only [key]
  omega

open Rcsr.Prim in
/-- `is_finite` on bits is "not NaN and the key is strictly inside `(-TOPi, TOPi)`". -/
theorem Prim.isFinite_iff_key (b : W) :
    Prim.isFinite b = (!Prim.isNaN b && decide (-TOPi < key b) && decide (key b < TOPi)) := by
  have h1 : Prim.isFinite b = (!Prim.isNaN b && (-TOP).slt (fold b) && (fold b).slt TOP) := by
    simp only [Prim.isNaN, Prim.isFinite, fold, TOP, SIGN] at *
    rcsr_bv
  have hT : TOP.toInt = TOPi := by decide
  have hnT : (-TOP).toInt = -TOPi := by decide
  rw [h1, BitVec.slt_eq_decide, BitVec.slt_eq_decide, hT, hnT]
  rfl

open Rcsr.Prim in
/-- Bit patterns of `f64` with the key of `Prim`. -/
instance instFloatOrdW : FloatOrd W where
  isNaN := Prim.isNaN
  key := Prim.key
  top := TOPi
  top_pos := by decide
  key_le := fun x h => (Prim.key_range x h).2
  key_ge := fun x h => (Prim.key_range x h).1

open Rcsr.Prim in
/-- The class test `fin` on bits is `f64::is_finite` of `Prim`. -/
theorem FloatOrd.fin_bits (b : W) : FloatOrd.fin b = Prim.isFinite b := by
  rw [Prim.isFinite_iff_key]; rfl

end Rcsr
