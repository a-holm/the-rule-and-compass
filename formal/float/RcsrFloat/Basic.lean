import RcsrCore.FlatBound.Interval.Laws
import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.LeanModel.AddSub
import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.LeanModel.MulDiv
import FloatLib.Floats.Formats.BinaryInterchange.Rounding.Policy.Grid
import FloatLib.Floats.Formats.BinaryInterchange.Operations.Adjacent.Proof.Order
import FloatLib.Floats.Formats.IEEE754.Native.Model.Representation
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.NonNaN

/-!
Bit patterns of `RcsrCore` against FloatLib words of the format `binary64`: the order key, the NaN test, the three
classes of a word (NaN, infinity, finite), zeros and the sign-bit flip `fneg`.

Limits: the words are FloatLib's `Model binary64`; the tie to Lean's `Float` goes through `Float.ofBits`, which maps
every NaN pattern to one NaN. Only definitions of `RcsrCore/Prim.lean` and of the interval layer are used, no theorem
of `formal/core`.
-/

namespace Rcsr.FloatLaws

open FloatLib.Floats.Formats.BinaryInterchange
open Float.Model (UnpackedFloat)

def F : FloatFormat := FloatFormat.binary64

theorem hF : F.isIEEE = true := by decide

/-- The FloatLib word of a bit pattern. -/
def X (b : BitVec 64) : Model F := Model.ofBits b

/-- The bit pattern of a FloatLib word. -/
def bitsOf (m : Model F) : BitVec 64 := m.bits

theorem X_bitsOf (m : Model F) : X (bitsOf m) = m := rfl

theorem bitsOf_X (b : BitVec 64) : bitsOf (X b) = b := rfl

/-! ## Bit patterns -/

theorem slt0 (b : BitVec 64) : b.slt 0#64 = decide (2 ^ 63 ≤ b.toNat) := by
  rw [BitVec.slt_zero_eq_msb, BitVec.msb_eq_decide]

theorem toInt_nat (b : BitVec 64) :
    b.toInt = if b.toNat < 2 ^ 63 then (b.toNat : Int) else (b.toNat : Int) - 2 ^ 64 := by
  rw [BitVec.toInt_eq_toNat_cond]
  split <;> split <;> omega

theorem key_nat (b : BitVec 64) :
    Prim.key b = if b.toNat < 2 ^ 63 then (b.toNat : Int) else 2 ^ 63 - (b.toNat : Int) := by
  have hb := b.isLt
  have hsign : Prim.SIGN.toNat = 2 ^ 63 := by simp [Prim.SIGN]
  unfold Prim.key Prim.fold
  rw [slt0, toInt_nat]
  by_cases h : b.toNat < 2 ^ 63
  · have h' : ¬ 2 ^ 63 ≤ b.toNat := by omega
    simp only [h, h', decide_false, Bool.false_eq_true, ite_false, ite_true]
  · have h' : 2 ^ 63 ≤ b.toNat := by omega
    simp only [h, h', decide_true, ite_true, ite_false]
    rw [BitVec.toNat_sub, hsign]
    split <;> omega

theorem rank_key (b : BitVec 64) : (Model.adjacencyRank (X b) : Int) = Prim.key b + 2 ^ 63 := by
  have hb := b.isLt
  have hw : 2 ^ F.bitWidth = 2 ^ 64 := rfl
  have hm : F.signMaskNat = 2 ^ 63 := by decide
  have ht : (X b).toNatBits = b.toNat := rfl
  rw [key_nat, Model.adjacencyRank, Model.signBit_eq_msb, hw, hm, ht]
  have hmsb : (X b).bits.msb = decide (2 ^ 63 ≤ b.toNat) := BitVec.msb_eq_decide b
  rw [hmsb]
  by_cases h : b.toNat < 2 ^ 63
  · have h' : ¬ 2 ^ 63 ≤ b.toNat := by omega
    simp only [h, h', decide_false, Bool.false_eq_true, ite_false, ite_true]
    omega
  · have h' : 2 ^ 63 ≤ b.toNat := by omega
    simp only [h, h', decide_true, ite_true, ite_false]
    omega

theorem and_shift (n m k : Nat) : n &&& (m <<< k) = ((n >>> k) &&& m) <<< k := by
  apply Nat.eq_of_testBit_eq
  intro i
  simp only [Nat.testBit_and, Nat.testBit_shiftLeft, Nat.testBit_shiftRight]
  by_cases h : k ≤ i
  · simp [h, Nat.add_sub_cancel' h]
  · simp [h]

theorem key_top (b : BitVec 64) : Prim.key b = Prim.TOPi ↔ b = 0x7ff0000000000000#64 := by
  have hb := b.isLt
  rw [key_nat, ← BitVec.toNat_inj]
  simp only [Prim.TOPi, BitVec.toNat_ofNat]
  split <;> omega

theorem key_negTop (b : BitVec 64) : Prim.key b = -Prim.TOPi ↔ b = 0xfff0000000000000#64 := by
  have hb := b.isLt
  rw [key_nat, ← BitVec.toNat_inj]
  simp only [Prim.TOPi, BitVec.toNat_ofNat]
  split <;> omega

theorem key_zero_iff (b : BitVec 64) : Prim.key b = 0 ↔ b = 0#64 ∨ b = 0x8000000000000000#64 := by
  have hb := b.isLt
  rw [key_nat, ← BitVec.toNat_inj, ← BitVec.toNat_inj]
  simp only [BitVec.toNat_ofNat]
  split <;> omega

theorem isNaN_bridge (b : BitVec 64) : Prim.isNaN b = Model.isNaN (X b) := by
  have hE : (b &&& Prim.TOP = Prim.TOP) ↔ Model.expField (X b) = 2047 := by
    have h1 : Model.expField (X b) = ((b >>> 52) &&& 2047#64).toNat := rfl
    have h2 : Prim.TOP.toNat = 2047 <<< 52 := by simp [Prim.TOP]
    have h3 : (2047#64).toNat = 2047 := by simp
    rw [h1, ← BitVec.toNat_inj, BitVec.toNat_and, BitVec.toNat_and, BitVec.toNat_ushiftRight, h2, h3,
      and_shift, Nat.shiftLeft_eq, Nat.shiftLeft_eq]
    omega
  have hFr : (b &&& 0x000fffffffffffff#64 ≠ 0#64) ↔ Model.fracField (X b) ≠ 0 := by
    have h1 : Model.fracField (X b) = (b &&& 0x000fffffffffffff#64).toNat := rfl
    rw [h1, Ne, Ne, ← BitVec.toNat_inj]
    rfl
  have hN : Model.isNaN (X b) = (Model.expField (X b) == 2047 && Model.fracField (X b) != 0) := rfl
  rw [hN, Prim.isNaN, Bool.eq_iff_iff]
  simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne]
  rw [hE, hFr]

/-! ## The sign-bit flip -/

theorem xor_sign_nat (n : Nat) (hn : n < 2 ^ 64) :
    n ^^^ 2 ^ 63 = if n < 2 ^ 63 then n + 2 ^ 63 else n - 2 ^ 63 := by
  have key (m : Nat) (hm : m < 2 ^ 63) : m ^^^ 2 ^ 63 = 2 ^ 63 + m := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_xor, Nat.testBit_two_pow]
    rcases Nat.lt_trichotomy i 63 with h | h | h
    · rw [Nat.testBit_two_pow_add_gt h]
      simp [show (63 = i) = False from propext ⟨fun e => by omega, False.elim⟩]
    · subst h
      rw [Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow hm]
      simp
    · have h1 : m.testBit i = false := Nat.testBit_lt_two_pow (lt_of_lt_of_le hm (Nat.pow_le_pow_right (by decide) h.le))
      have h2 : (2 ^ 63 + m).testBit i = false := Nat.testBit_lt_two_pow (by
        have : 2 ^ 64 ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) h
        omega)
      rw [h1, h2]
      simp [show (63 = i) = False from propext ⟨fun e => by omega, False.elim⟩]
  split
  · rw [key n (by assumption)]; omega
  · have hm : n - 2 ^ 63 < 2 ^ 63 := by omega
    have e : n = (n - 2 ^ 63) ^^^ 2 ^ 63 := by rw [key _ hm]; omega
    conv => lhs; rw [e]
    rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem toNat_fneg (b : BitVec 64) :
    (FlatBound.Interval.fneg b).toNat = if b.toNat < 2 ^ 63 then b.toNat + 2 ^ 63 else b.toNat - 2 ^ 63 := by
  have hs : Prim.SIGN.toNat = 2 ^ 63 := by simp [Prim.SIGN]
  rw [FlatBound.Interval.fneg, BitVec.toNat_xor, hs]
  exact xor_sign_nat _ b.isLt

theorem key_fneg (b : BitVec 64) : Prim.key (FlatBound.Interval.fneg b) = -Prim.key b := by
  have hb := b.isLt
  rw [key_nat, key_nat, toNat_fneg]
  split <;> split <;> omega

theorem X_fneg (b : BitVec 64) : X (FlatBound.Interval.fneg b) = Model.toggleSign (X b) := by
  have hm : FloatFormat.signMask F = Prim.SIGN := rfl
  simp only [X, Model.toggleSign, FlatBound.Interval.fneg, hm]
  rfl

theorem isNaN_fneg (b : BitVec 64) : Prim.isNaN (FlatBound.Interval.fneg b) = Prim.isNaN b := by
  have hN (m : Model F) : Model.isNaN m = (Model.expField m == 2047 && Model.fracField m != 0) := rfl
  rw [isNaN_bridge, isNaN_bridge, X_fneg, hN, hN, Model.expField_toggleSign, Model.fracField_toggleSign]

/-! ## Classes of a word -/

theorem isNaN_iff (x : Model F) : Model.isNaN x = true ↔ Model.toModel x = .notANumber :=
  (Model.toModel_eq_notANumber_iff x).symm

theorem canon (x : Model F) (h : Model.isNaN x = false) : Model.ofModel F (Model.toModel x) = x := by
  apply Model.canonicalizeModel_eq_self
  constructor
  intro he hm
  have hn : Model.toModel x = .notANumber := by
    simp only [Model.toModel, UnpackedFloat.unpack, he, hm, ite_true, ite_false]
  rw [← isNaN_iff, h] at hn
  cases hn

theorem isFinite_toModel (x : Model F) : (Model.toModel x).isFinite = Model.isFinite x :=
  Model.isFinite_toModel hF x

theorem class3 (x : Model F) (h : Model.isNaN x = false) :
    (∃ s, Model.toModel x = .infinity s ∧ x = Model.ofModel F (.infinity s)) ∨
      (Model.isFinite x = true ∧ (Model.toModel x).isFinite = true) := by
  have hc := canon x h
  have hf := isFinite_toModel x
  cases hu : Model.toModel x with
  | notANumber => rw [(isNaN_iff x).2 hu] at h; cases h
  | infinity s => exact Or.inl ⟨s, rfl, by rw [← hc, hu]⟩
  | zero s => rw [hu] at hf; exact Or.inr ⟨hf.symm.trans rfl, rfl⟩
  | finite s m e hm => rw [hu] at hf; exact Or.inr ⟨hf.symm.trans rfl, rfl⟩

theorem isNaN_ofModel_nan : Model.isNaN (Model.ofModel F .notANumber) = true :=
  (isNaN_iff _).2 (by simp [Model.toModel, Model.ofModel])

theorem isNaN_ofModel_inf (s : UnpackedFloat.Sign) : Model.isNaN (Model.ofModel F (.infinity s)) = false := by
  cases h : Model.isNaN (Model.ofModel F (.infinity s))
  · rfl
  · have := (isNaN_iff _).1 h
    rw [Model.toModel_ofModel_infinity] at this
    cases this

theorem isNaN_ofModel_zero (s : UnpackedFloat.Sign) : Model.isNaN (Model.ofModel F (.zero s)) = false := by
  cases s <;> rfl

theorem not_nan_of_toModel {b : BitVec 64} {u : UnpackedFloat} (h : Model.toModel (X b) = u)
    (hu : u ≠ .notANumber) : Model.isNaN (X b) = false := by
  cases hh : Model.isNaN (X b)
  · rfl
  · exact absurd (h.symm.trans ((isNaN_iff _).1 hh)) hu

theorem key_posInf (b : BitVec 64) : Prim.key b = Prim.TOPi ↔ Model.toModel (X b) = .infinity .positive := by
  rw [key_top]
  constructor
  · rintro rfl
    exact Model.toModel_posInf F
  · intro h
    have hc := canon (X b) (not_nan_of_toModel h (by simp))
    rw [h, ← Model.posInf_eq_ofModel_infinity] at hc
    exact (congrArg bitsOf hc).symm

theorem key_negInf (b : BitVec 64) : Prim.key b = -Prim.TOPi ↔ Model.toModel (X b) = .infinity .negative := by
  rw [key_negTop]
  constructor
  · rintro rfl
    exact Model.toModel_negInf F
  · intro h
    have hc := canon (X b) (not_nan_of_toModel h (by simp))
    rw [h, ← Model.negInf_eq_ofModel_infinity] at hc
    exact (congrArg bitsOf hc).symm

theorem key_inf (b : BitVec 64) :
    (Prim.key b = Prim.TOPi ∨ Prim.key b = -Prim.TOPi) ↔ ∃ s, Model.toModel (X b) = .infinity s := by
  rw [key_posInf, key_negInf]
  constructor
  · rintro (h | h)
    · exact ⟨_, h⟩
    · exact ⟨_, h⟩
  · rintro ⟨s, h⟩
    cases s
    · exact Or.inr h
    · exact Or.inl h

theorem key_zero (b : BitVec 64) : Prim.key b = 0 ↔ ∃ s, Model.toModel (X b) = .zero s := by
  rw [key_zero_iff]
  constructor
  · rintro (rfl | rfl)
    · exact ⟨.positive, rfl⟩
    · exact ⟨.negative, rfl⟩
  · rintro ⟨s, h⟩
    have hc := canon (X b) (not_nan_of_toModel h (by simp))
    rw [h] at hc
    have hb := congrArg bitsOf hc
    rw [bitsOf_X] at hb
    cases s
    · exact Or.inr (hb.symm.trans rfl)
    · exact Or.inl (hb.symm.trans rfl)

theorem key_le_iff (a b : BitVec 64) (ha : Model.isNaN (X a) = false) (hb : Model.isNaN (X b) = false) :
    Prim.key a ≤ Prim.key b ↔ Model.toEReal (X a) ≤ Model.toEReal (X b) := by
  rw [← Model.adjacencyRank_le_adjacencyRank_iff ha hb]
  have h1 := rank_key a
  have h2 := rank_key b
  omega

theorem key_eq_iff (a b : BitVec 64) (ha : Model.isNaN (X a) = false) (hb : Model.isNaN (X b) = false) :
    Prim.key a = Prim.key b ↔ Model.toEReal (X a) = Model.toEReal (X b) := by
  rw [le_antisymm_iff, le_antisymm_iff, key_le_iff a b ha hb, key_le_iff b a hb ha]

theorem toEReal_X_zero : Model.toEReal (X 0#64) = 0 := by
  have h : X 0#64 = Model.ofModel F (.zero .positive) := rfl
  rw [h]
  exact Model.toEReal_ofModel_zero F (FloatFormat.supportsSignedZero_eq_true_of_isIEEE F hF) _

theorem key_nonneg_iff (b : BitVec 64) (hb : Model.isNaN (X b) = false) :
    0 ≤ Prim.key b ↔ 0 ≤ Model.toEReal (X b) := by
  have h := key_le_iff 0#64 b rfl hb
  rw [toEReal_X_zero] at h
  rw [← h]
  rfl

theorem key_nonpos_iff (b : BitVec 64) (hb : Model.isNaN (X b) = false) :
    Prim.key b ≤ 0 ↔ Model.toEReal (X b) ≤ 0 := by
  have h := key_le_iff b 0#64 hb rfl
  rw [toEReal_X_zero] at h
  rw [← h]
  rfl

theorem key_pos_iff (b : BitVec 64) (hb : Model.isNaN (X b) = false) :
    0 < Prim.key b ↔ 0 < Model.toEReal (X b) := by
  rw [lt_iff_not_ge, lt_iff_not_ge, key_nonpos_iff b hb]

theorem key_neg_iff (b : BitVec 64) (hb : Model.isNaN (X b) = false) :
    Prim.key b < 0 ↔ Model.toEReal (X b) < 0 := by
  rw [lt_iff_not_ge, lt_iff_not_ge, key_nonneg_iff b hb]

end Rcsr.FloatLaws
