import RcsrCore.FlatBound.Rows

/-!
Order layer of the row intervals of `rcsr-engine/src/flat_bound/rows.rs`: the NaN state, `RowIv`, the comparisons
of doubles through the order key, containment, the constants of the rules, negation, absolute value and the three
step laws of `ulps_step`.

Every order statement is linear integer arithmetic on `Prim.key`. `+0.0` and `-0.0` share the key 0, so no statement
can see the sign of a zero. Infinities have the keys `TOPi` and `-TOPi`. A NaN pattern has a key outside
`[-TOPi, TOPi]`.

Limits: `feq`, `flt` and `fle` restate the IEEE comparisons of Rust and C by hand (false when an operand is NaN,
equal zeros). `fneg` and `fabs` restate the sign-bit operations `-x` and `f64::abs`. The tie to the code is the
vector check.
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim Rcsr.FlatBound.Rows

/-- `NAN_NO`, `NAN_MAYBE`, `NAN_CERTAIN`. -/
inductive NanSt where
  | no
  | maybe
  | certain
  deriving DecidableEq, Repr

/-- `RowIv { lo, hi, nan }`. -/
structure RowIv where
  lo : W
  hi : W
  nan : NanSt
  deriving DecidableEq, Repr

/-- `f64::INFINITY`. -/
def PINF : W := TOP
/-- `f64::NEG_INFINITY`. -/
def NINF : W := TOP ||| SIGN
def ZERO : W := 0#64
/-- `1.0`. -/
def ONE : W := 0x3ff0000000000000#64
/-- `-1.0`. -/
def NEG_ONE : W := 0xbff0000000000000#64
/-- `GUARD = 1e-12`. -/
def GUARD : W := 0x3d719799812dea11#64
/-- `-GUARD`. -/
def NEG_GUARD : W := 0xbd719799812dea11#64
/-- `EXP_LIMIT = 700.0`. -/
def EXP_LIMIT : W := 0x4085e00000000000#64
/-- `f64::NAN`. -/
def NAN : W := 0x7ff8000000000000#64

/-- IEEE `==`: false when an operand is NaN; the two zeros are equal. -/
def feq (x y : W) : Bool := !isNaN x && !isNaN y && decide (key x = key y)
/-- IEEE `<`. -/
def flt (x y : W) : Bool := !isNaN x && !isNaN y && decide (key x < key y)
/-- IEEE `<=`. -/
def fle (x y : W) : Bool := !isNaN x && !isNaN y && decide (key x ≤ key y)

/-- Unary minus of a double: the sign bit flips. -/
def fneg (x : W) : W := x ^^^ SIGN
/-- `f64::abs`: the sign bit is cleared. -/
def fabs (x : W) : W := x &&& 0x7fffffffffffffff#64

/-- `v` bounds `p`: the NaN state is right, and a non-NaN `p` lies between the endpoints in the key order. -/
def Contains (v : RowIv) (p : W) : Prop :=
  (isNaN p = true → v.nan ≠ .no) ∧ (v.nan = .certain → isNaN p = true) ∧
  (isNaN p = false → key v.lo ≤ key p ∧ key p ≤ key v.hi)

/-- Endpoints are never NaN. -/
def WF (v : RowIv) : Prop := isNaN v.lo = false ∧ isNaN v.hi = false

/-- Two doubles no decision can tell apart: both NaN, or equal keys. -/
def Same (p q : W) : Prop := (isNaN p = true ∧ isNaN q = true) ∨ (isNaN p = false ∧ isNaN q = false ∧ key p = key q)

theorem key_PINF : key PINF = TOPi := by decide
theorem key_NINF : key NINF = -TOPi := by decide
theorem key_ZERO : key ZERO = 0 := by decide
theorem key_ONE : key ONE = 4607182418800017408 := by decide
theorem key_NEG_ONE : key NEG_ONE = -4607182418800017408 := by decide
theorem key_GUARD : key GUARD = 4427486594234968593 := by decide
theorem key_NEG_GUARD : key NEG_GUARD = -4427486594234968593 := by decide
theorem key_EXP_LIMIT : key EXP_LIMIT = 4649368480934526976 := by decide
theorem TOPi_val : TOPi = 9218868437227405312 := rfl
theorem consts_not_nan : isNaN PINF = false ∧ isNaN NINF = false ∧ isNaN ZERO = false ∧ isNaN ONE = false ∧
    isNaN NEG_ONE = false ∧ isNaN GUARD = false ∧ isNaN NEG_GUARD = false ∧ isNaN EXP_LIMIT = false := by decide

theorem isNaN_PINF : isNaN PINF = false := by decide
theorem isNaN_NINF : isNaN NINF = false := by decide
theorem isNaN_ZERO : isNaN ZERO = false := by decide
theorem isNaN_ONE : isNaN ONE = false := by decide
theorem isNaN_NEG_ONE : isNaN NEG_ONE = false := by decide
theorem isNaN_GUARD : isNaN GUARD = false := by decide
theorem isNaN_NEG_GUARD : isNaN NEG_GUARD = false := by decide
theorem isNaN_EXP_LIMIT : isNaN EXP_LIMIT = false := by decide
theorem isNaN_NAN : isNaN NAN = true := by decide

/-- A non-NaN double has its key in `[-TOPi, TOPi]`. -/
theorem key_range (x : W) (h : isNaN x = false) : -TOPi ≤ key x ∧ key x ≤ TOPi := by
  have h1 : ((-TOP).sle (fold x) && (fold x).sle TOP) = true := by
    simp only [isNaN, fold, TOP, SIGN] at *
    rcsr_bv
  have hT : TOP.toInt = 9218868437227405312 := by decide
  have hnT : (-TOP).toInt = -9218868437227405312 := by decide
  simp only [Bool.and_eq_true, BitVec.sle_iff_toInt_le, hT, hnT] at h1
  simp only [key, TOPi]; omega

/-- A NaN pattern has its key outside `[-TOPi, TOPi]`. -/
theorem key_nan (x : W) (h : isNaN x = true) : key x < -TOPi ∨ TOPi < key x := by
  have h1 : ((fold x).slt (-TOP) || TOP.slt (fold x)) = true := by
    simp only [isNaN, fold, TOP, SIGN] at *
    rcsr_bv
  have hT : TOP.toInt = 9218868437227405312 := by decide
  have hnT : (-TOP).toInt = -9218868437227405312 := by decide
  simp only [Bool.or_eq_true, BitVec.slt_iff_toInt_lt, hT, hnT] at h1
  simp only [key, TOPi]; omega

/-- `key (-x) = -key x`, for every bit pattern. -/
theorem key_fneg (x : W) : key (fneg x) = -key x := by
  have h1 : fold (x ^^^ SIGN) = -fold x := by simp only [fold, SIGN]; rcsr_bv
  have h2 : (fold x == SIGN) = false := by simp only [fold, SIGN]; rcsr_bv
  have h3 : (fold x).toInt ≠ -9223372036854775808 := by
    intro hc
    have : fold x = SIGN := BitVec.toInt_inj.mp (by rw [hc]; decide)
    simp [this] at h2
  have hb1 := BitVec.toInt_lt (x := fold x)
  have hb2 := BitVec.le_toInt (x := fold x)
  simp only [key, fneg, h1, BitVec.toInt_neg]
  apply Int.bmod_eq_of_le <;> omega

theorem isNaN_fneg (x : W) : isNaN (fneg x) = isNaN x := by
  simp only [isNaN, fneg, TOP, SIGN]; rcsr_bv

/-- `key |x|` is the absolute value of `key x`, for every bit pattern. -/
theorem key_fabs (x : W) : key (fabs x) = if key x < 0 then -key x else key x := by
  have h1 : fold (x &&& 0x7fffffffffffffff#64) = (if (fold x).slt 0#64 then -fold x else fold x) := by
    simp only [fold, SIGN]; rcsr_bv
  have h2 : (fold x == SIGN) = false := by simp only [fold, SIGN]; rcsr_bv
  have h3 : (fold x).toInt ≠ -9223372036854775808 := by
    intro hc
    have : fold x = SIGN := BitVec.toInt_inj.mp (by rw [hc]; decide)
    simp [this] at h2
  have hb1 := BitVec.toInt_lt (x := fold x)
  have hb2 := BitVec.le_toInt (x := fold x)
  simp only [key, fabs, h1, BitVec.slt_iff_toInt_lt]
  have h0 : (0#64).toInt = 0 := by decide
  rw [h0]
  by_cases hneg : (fold x).toInt < 0
  · simp only [hneg, ↓reduceIte, BitVec.toInt_neg]
    apply Int.bmod_eq_of_le <;> omega
  · simp only [hneg, ↓reduceIte]

theorem isNaN_fabs (x : W) : isNaN (fabs x) = isNaN x := by
  simp only [isNaN, fabs, TOP]; rcsr_bv

/-- Step law 1: `ulps_step` keeps NaN-ness. -/
theorem step_nan (v k : W) : isNaN (ulpsStep v k) = isNaN v := by
  simp only [ulpsStep, isNaN, fold, clampTop, satAdd, isFinite, TOP, SIGN]
  rcsr_bv

theorem finite_of_key (v : W) (h : isNaN v = false) (h1 : -TOPi < key v) (h2 : key v < TOPi) :
    isFinite v = true := by
  have hb : (isFinite v || (fold v == TOP) || (fold v == -TOP)) = true := by
    simp only [isNaN, isFinite, fold, TOP, SIGN] at *
    rcsr_bv
  simp only [Bool.or_eq_true, beq_iff_eq] at hb
  rcases hb with (hb | hb) | hb
  · exact hb
  · have : key v = TOPi := by simp only [key, hb]; decide
    omega
  · have : key v = -TOPi := by simp only [key, hb]; decide
    omega

/-- Step law 2: on a finite double the key moves by `k` and saturates at the infinities. -/
theorem step_key (v k : W) (h : isNaN v = false) (h1 : -TOPi < key v) (h2 : key v < TOPi) :
    key (ulpsStep v k) = max (-TOPi) (min TOPi (key v + k.toInt)) :=
  key_int v k (finite_of_key v h h1 h2)

/-- Step law 3: an infinity is returned unchanged. -/
theorem step_inf (v k : W) (h : key v = TOPi ∨ key v = -TOPi) : ulpsStep v k = v := by
  apply inf_fixed
  have hb : ((fold v == TOP) || (fold v == -TOP)) = true → isFinite v = false := by
    simp only [isFinite, fold, TOP, SIGN]
    rcsr_bv
  apply hb
  simp only [Bool.or_eq_true, beq_iff_eq]
  rcases h with h | h
  · left; exact BitVec.toInt_inj.mp (by simpa [key] using h.trans (by decide : TOPi = TOP.toInt))
  · right; exact BitVec.toInt_inj.mp (by simpa [key] using h.trans (by decide : -TOPi = (-TOP).toInt))

end Rcsr.FlatBound.Interval
