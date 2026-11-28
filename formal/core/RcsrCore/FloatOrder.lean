import RcsrCore.Prim

/-!
Bridge from the folded order key to the value order of doubles.

`mag x` is the value of a non-negative double times 2^1074, read from its magnitude bits `x`. `sval` adds the sign.
For finite inputs `sval` is the exact value scaled by 2^1074. For infinities and NaN bit patterns it is an
order-preserving stand-in.

Limits: that `sval` is the IEEE 754 value of a finite double is the definition of binary64, checked by reading the
standard, not by a theorem.
-/

namespace Rcsr.FloatOrder
open Rcsr.Prim

/-- The value of a non-negative double times 2^1074, from its magnitude bits (sign bit clear). -/
def mag (x : Nat) : Nat :=
  if x / 2^52 = 0 then x % 2^52 else (2^52 + x % 2^52) * 2^(x / 2^52 - 1)

/-- The bit pattern order of non-negative doubles is the value order. -/
theorem mag_strictMono (x y : Nat) (h : x < y) : mag x < mag y := by
  unfold mag
  have hx := Nat.mod_lt x (show 0 < 2^52 by decide)
  have hy := Nat.mod_lt y (show 0 < 2^52 by decide)
  have hle : x / 2^52 ≤ y / 2^52 := Nat.div_le_div_right (Nat.le_of_lt h)
  rcases Nat.lt_or_eq_of_le hle with hlt | heq
  · have hy0 : ¬ y / 2^52 = 0 := by omega
    simp only [hy0, ↓reduceIte]
    have hy1 : 2^52 * 2^(y/2^52 - 1) ≤ (2^52 + y % 2^52) * 2^(y/2^52 - 1) :=
      Nat.mul_le_mul_right _ (by omega)
    by_cases hx0 : x / 2^52 = 0
    · simp only [hx0, ↓reduceIte]
      have h1 : 1 ≤ 2^(y/2^52 - 1) := Nat.one_le_two_pow
      have h2 : 2^52 * 1 ≤ 2^52 * 2^(y/2^52 - 1) := Nat.mul_le_mul_left _ h1
      omega
    · simp only [hx0, ↓reduceIte]
      have h1 : (2^52 + x % 2^52) * 2^(x/2^52 - 1) < (2^52 + 2^52) * 2^(x/2^52 - 1) :=
        Nat.mul_lt_mul_of_pos_right (by omega) (Nat.two_pow_pos _)
      have h3 : 2^(x/2^52 - 1) * 2 ≤ 2^(y/2^52 - 1) := by
        rw [← Nat.pow_succ]
        exact Nat.pow_le_pow_right (by decide) (by omega)
      have h4 : 2^52 * (2^(x/2^52 - 1) * 2) ≤ 2^52 * 2^(y/2^52 - 1) := Nat.mul_le_mul_left _ h3
      omega
  · have hm : x % 2^52 < y % 2^52 := by omega
    rw [← heq]
    by_cases hx0 : x / 2^52 = 0
    · simp only [hx0, ↓reduceIte]; exact hm
    · simp only [hx0, ↓reduceIte]
      exact Nat.mul_lt_mul_of_pos_right (by omega) (Nat.two_pow_pos _)

theorem mag_lt_iff (x y : Nat) : mag x < mag y ↔ x < y := by
  constructor
  · intro h
    rcases Nat.lt_trichotomy x y with h1 | h1 | h1
    · exact h1
    · subst h1; omega
    · have := mag_strictMono y x h1; omega
  · exact mag_strictMono x y

theorem mag_zero : mag 0 = 0 := by decide

/-- The magnitude bits of a double: the sign bit cleared. -/
def magBits (b : W) : W := b &&& 0x7fffffffffffffff#64
/-- The value of a finite double times 2^1074. -/
def sval (b : W) : Int := if b.msb then -(mag (magBits b).toNat : Int) else (mag (magBits b).toNat : Int)

theorem magBits_lt (b : W) : (magBits b).toNat < 2^63 := by
  have h : (magBits b).msb = false := by simp only [magBits]; rcsr_bv
  have := (BitVec.msb_eq_false_iff_two_mul_lt (x := magBits b)).mp h
  omega

theorem key_eq (b : W) :
    key b = if b.msb then -((magBits b).toNat : Int) else ((magBits b).toNat : Int) := by
  have h1 : b.msb = true → fold b = -(magBits b) := by
    simp only [fold, magBits, SIGN]; rcsr_bv
  have h2 : b.msb = false → fold b = magBits b := by
    simp only [fold, magBits, SIGN]; rcsr_bv
  have h3 : (magBits b).msb = false := by simp only [magBits]; rcsr_bv
  have h4 := magBits_lt b
  cases hm : b.msb
  · simp only [key, h2 hm, BitVec.toInt_eq_toNat_of_msb h3]; simp
  · simp only [key, h1 hm, ↓reduceIte]
    rw [BitVec.toInt_neg, BitVec.toInt_eq_toNat_of_msb h3]
    apply Int.bmod_eq_of_le <;> omega

/-- The key order is the value order, strictly and in both directions. -/
theorem key_lt_iff_sval_lt (a b : W) : key a < key b ↔ sval a < sval b := by
  rw [key_eq, key_eq]
  unfold sval
  generalize (magBits a).toNat = x
  generalize (magBits b).toNat = y
  have hxy := mag_lt_iff x y
  have hyx := mag_lt_iff y x
  have hx0 := mag_lt_iff 0 x
  have hy0 := mag_lt_iff 0 y
  rw [mag_zero] at hx0 hy0
  cases a.msb <;> cases b.msb <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega

/-- Two bit patterns share a key exactly when they are equal or both are zeros. -/
theorem key_eq_iff (a b : W) : key a = key b ↔ a = b ∨ (magBits a = 0#64 ∧ magBits b = 0#64) := by
  have h : (fold a == fold b) = (a == b || (magBits a == 0#64 && magBits b == 0#64)) := by
    simp only [fold, magBits, SIGN]; rcsr_bv
  simp only [key, BitVec.toInt_inj]
  simpa using congrArg (· = true) h

end Rcsr.FloatOrder

