import RcsrCore.Prim
import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.LeanModel.AddSub
import FloatLib.Floats.Formats.BinaryInterchange.Rounding.Policy.Grid
import FloatLib.Floats.Formats.BinaryInterchange.Operations.Adjacent.Proof.Order
import FloatLib.Floats.Formats.IEEE754.Native.Model.Representation
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.NonNaN

/-!
Spike of #1502: the laws A1 and A2 of `ArithLaws` for the addition of Lean's `Float`, through FloatLib.

Limits: addition only. The theorems are about Lean's logical model of `Float` (`Float.Model`); that the
compiled addition equals the model is not proven here. `natAdd` reads its operands with `Float.ofBits`,
which maps every NaN pattern to one NaN.
-/

namespace Rcsr.Spike

open FloatLib.Floats.Formats.BinaryInterchange
open Float.Model (UnpackedFloat)

/-- The native addition on bit patterns. -/
def natAdd (a b : BitVec 64) : BitVec 64 := (Float.ofBits ⟨a⟩ + Float.ofBits ⟨b⟩).toBits.toBitVec

def F : FloatFormat := FloatFormat.binary64

theorem hF : F.isIEEE = true := by decide

/-- The FloatLib word of a bit pattern. -/
def X (b : BitVec 64) : Model F := Model.ofBits b

/-- The bit pattern of a FloatLib word. -/
def bitsOf (m : Model F) : BitVec 64 := m.bits

/-- The FloatLib word of the sum of two words in Lean's model. -/
def sumWord (x y : Model F) : Model F :=
  Model.ofModel F (UnpackedFloat.add (FloatFormat.toModel F) (Model.toModel x) (Model.toModel y))

theorem X_bitsOf (m : Model F) : X (bitsOf m) = m := rfl

/-! ## The native sum as a FloatLib word -/

theorem natAdd_eq (x y : BitVec 64) : natAdd x y = bitsOf (sumWord (X x) (X y)) := by
  have hx := Model.unpack_pack_unpack (FloatFormat.toModel F) x
  have hy := Model.unpack_pack_unpack (FloatFormat.toModel F) y
  unfold natAdd sumWord bitsOf
  simp only [HAdd.hAdd, Add.add, Float.add, Float.ofBits, Float.toBits, Float.Model.add, Float.Model.ofBits,
    Float.Model.unpack, Float.Model.pack, Model.ofModel, Model.toModel, X, Model.ofBits, Model.toModelBits,
    Model.ofModelBits]
  rw [← hx, ← hy]
  rfl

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

theorem isFinite_toModel (x : Model F) : (Model.toModel x).isFinite = Model.isFinite x := by
  rw [← Model.toDyadic?_isSome_eq_isFinite, Model.toDyadic?_ieee_eq_model F hF x]
  cases Model.toModel x <;> rfl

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

theorem add_inf_fin (s : UnpackedFloat.Sign) (u : UnpackedFloat) (hu : u.isFinite = true) :
    UnpackedFloat.add (FloatFormat.toModel F) (.infinity s) u = .infinity s := by
  cases u <;> first | rfl | cases hu

theorem add_fin_inf (s : UnpackedFloat.Sign) (u : UnpackedFloat) (hu : u.isFinite = true) :
    UnpackedFloat.add (FloatFormat.toModel F) u (.infinity s) = .infinity s := by
  cases u <;> first | rfl | cases hu

theorem add_nan_right (u : UnpackedFloat) :
    UnpackedFloat.add (FloatFormat.toModel F) u .notANumber = .notANumber := by
  cases u <;> rfl

theorem add_inf_inf (s t : UnpackedFloat.Sign) :
    UnpackedFloat.add (FloatFormat.toModel F) (.infinity s) (.infinity t) =
      if s = t then .infinity s else .notANumber := by
  cases s <;> cases t <;> rfl

/-
The two lemmas below (round_decoded, add_eq_ofModel_add) are adapted from FloatLib.
FloatLib is distributed under the following licence:

MIT License

Copyright (c) 2026 FloatLib

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
-/

open Float.Model.UnpackedFloat in
/-- Adapted from `FloatLib/Floats/Formats/IEEE754/Native/AddSub.lean` (MIT, FloatLib Team). -/
theorem round_decoded {x : Model F} {d : FloatLib.Numerics.Dyadic} (hd : Model.toDyadic? x = some d) :
    Model.roundDyadic F d = Model.ofModel F (Model.toModel x) := by
  have hcanonical : Model.IsModelCanonical x := by
    constructor
    intro he hm
    have hnan : Model.toModel x = .notANumber := by
      simp only [Model.toModel, unpack, he, hm, ite_true, ite_false]
    rw [Model.toDyadic?_ieee_eq_model F hF x, hnan] at hd
    cases hd
  change Model.Internal.Directed.roundDyadic F .nearest d = Model.canonicalizeModel x
  rw [Model.Internal.Directed.roundDyadic_toDyadic? hF .nearest hd, Model.canonicalizeModel_eq_self x hcanonical]

open Float.Model.UnpackedFloat Model in
/-- Adapted from `FloatLib/Floats/Formats/IEEE754/Native/AddSub.lean` (MIT, FloatLib Team). -/
theorem add_eq_ofModel_add (x y : Model F) (hx : (toModel x).isFinite = true) (hy : (toModel y).isFinite = true) :
    Model.add x y = ofModel F (Float.Model.UnpackedFloat.add (FloatFormat.toModel F) (toModel x) (toModel y)) := by
  cases hxmodel : toModel x <;> cases hymodel : toModel y <;>
    simp only [hxmodel, hymodel, Float.Model.UnpackedFloat.isFinite, Bool.false_eq_true] at hx hy
  case zero.zero sign₁ sign₂ =>
    rw [Proof.add_eq_spec, Spec.add, toDyadic?_ieee_eq_model F hF x, toDyadic?_ieee_eq_model F hF y, hxmodel, hymodel]
    cases sign₁ <;> cases sign₂ <;>
      simp [unpackedToDyadic?, addDyadic, roundDyadic, hF, ieeeRoundDyadic, Float.Model.UnpackedFloat.add,
        modelSignBit, modelSign]
  case zero.finite sign₁ sign₂ mantissa₂ exponent₂ hmantissa₂ =>
    have hd : toDyadic? y = some ⟨modelSignBit sign₂, mantissa₂, exponent₂⟩ := by
      rw [toDyadic?_ieee_eq_model F hF y, hymodel]; rfl
    have hr := round_decoded hd
    rw [hymodel] at hr
    rw [Proof.add_eq_spec, Spec.add, toDyadic?_ieee_eq_model F hF x, hxmodel, hd]
    simp only [unpackedToDyadic?, addDyadic, Float.Model.UnpackedFloat.add]
    rw [FloatLib.Numerics.Dyadic.add_of_left_significand_eq_zero _ _ rfl]
    simpa only [hmantissa₂.ne', ite_false] using hr
  case finite.zero sign₁ mantissa₁ exponent₁ hmantissa₁ sign₂ =>
    have hd : toDyadic? x = some ⟨modelSignBit sign₁, mantissa₁, exponent₁⟩ := by
      rw [toDyadic?_ieee_eq_model F hF x, hxmodel]; rfl
    have hr := round_decoded hd
    rw [hxmodel] at hr
    rw [Proof.add_eq_spec, Spec.add, hd, toDyadic?_ieee_eq_model F hF y, hymodel]
    simp only [unpackedToDyadic?, addDyadic, Float.Model.UnpackedFloat.add]
    rw [FloatLib.Numerics.Dyadic.add_of_right_significand_eq_zero _ _ rfl]
    simpa only [hmantissa₁.ne', ite_false] using hr
  case finite.finite sign₁ mantissa₁ exponent₁ hmantissa₁ sign₂ mantissa₂ exponent₂ hmantissa₂ =>
    simpa only [hxmodel, hymodel] using add_eq_ofModel_add_of_toModel_finite hF x y
      sign₁ sign₂ mantissa₁ mantissa₂ exponent₁ exponent₂ hmantissa₁ hmantissa₂ hxmodel hymodel

/-! ## A1 on words -/

theorem isNaN_sumWord_iff (x y : Model F) :
    Model.isNaN (sumWord x y) = true ↔
      (Model.isNaN x = true ∨ Model.isNaN y = true ∨
        (Model.toModel x = .infinity .positive ∧ Model.toModel y = .infinity .negative) ∨
        (Model.toModel x = .infinity .negative ∧ Model.toModel y = .infinity .positive)) := by
  unfold sumWord
  cases hx : Model.isNaN x
  swap
  · rw [(isNaN_iff x).1 hx]
    exact ⟨fun _ => Or.inl rfl, fun _ => isNaN_ofModel_nan⟩
  cases hy : Model.isNaN y
  swap
  · rw [(isNaN_iff y).1 hy, add_nan_right]
    exact ⟨fun _ => Or.inr (Or.inl rfl), fun _ => isNaN_ofModel_nan⟩
  rcases class3 x hx with ⟨s1, h1, -⟩ | ⟨-, g1⟩ <;> rcases class3 y hy with ⟨s2, h2, -⟩ | ⟨-, g2⟩
  · rw [h1, h2, add_inf_inf]
    cases s1 <;> cases s2 <;> simp [isNaN_ofModel_nan]
  · rw [h1, add_inf_fin _ _ g2, isNaN_ofModel_inf]
    constructor
    · intro h; cases h
    · rintro (h | h | ⟨-, h⟩ | ⟨-, h⟩)
      · cases h
      · cases h
      · rw [h] at g2; cases g2
      · rw [h] at g2; cases g2
  · rw [h2, add_fin_inf _ _ g1, isNaN_ofModel_inf]
    constructor
    · intro h; cases h
    · rintro (h | h | ⟨h, -⟩ | ⟨h, -⟩)
      · cases h
      · cases h
      · rw [h] at g1; cases g1
      · rw [h] at g1; cases g1
  · rw [← add_eq_ofModel_add x y g1 g2,
      Model.isNaN_add_eq_false_of_isFinite x y .nearest hF
        ((isFinite_toModel x).symm.trans g1) ((isFinite_toModel y).symm.trans g2)]
    constructor
    · intro h; cases h
    · rintro (h | h | ⟨h, -⟩ | ⟨h, -⟩)
      · cases h
      · cases h
      · rw [h] at g1; cases g1
      · rw [h] at g1; cases g1

/-! ## A2 on words -/

/-- The overflow rule on a rounded real. -/
noncomputable def ov (fmt : FloatFormat) (q : ℝ) : EReal :=
  if Model.toReal (Model.posMaxFinite fmt) < q then ⊤
  else if q < -Model.toReal (Model.posMaxFinite fmt) then ⊥ else (q : EReal)

/-- The value of a sum as a function of the exact extended-real sum. -/
noncomputable def G (fmt : FloatFormat) (s : EReal) : EReal :=
  if s = ⊤ then ⊤ else if s = ⊥ then ⊥ else ov fmt (Model.roundAt fmt s.toReal)

theorem ov_mono (fmt : FloatFormat) {p q : ℝ} (h : p ≤ q) : ov fmt p ≤ ov fmt q := by
  unfold ov
  split_ifs <;> first
    | exact le_top
    | exact bot_le
    | exact EReal.coe_le_coe_iff.2 h
    | (exfalso; linarith)

theorem G_mono (fmt : FloatFormat) {s t : EReal} (h : s ≤ t) : G fmt s ≤ G fmt t := by
  by_cases ht : t = ⊤
  · subst ht; simp [G]
  by_cases hs : s = ⊥
  · subst hs; simp [G]
  have hs' : s ≠ ⊤ := fun e => ht (top_le_iff.1 (e ▸ h))
  have ht' : t ≠ ⊥ := fun e => hs (le_bot_iff.1 (e ▸ h))
  simp only [G, hs', hs, ht, ht', ite_false]
  exact ov_mono fmt (Model.roundAt_mono fmt (EReal.toReal_le_toReal h hs ht))

theorem G_coe (fmt : FloatFormat) (r : ℝ) : G fmt (r : EReal) = ov fmt (Model.roundAt fmt r) := by
  simp [G]

theorem dyadic_sign_pos {d : FloatLib.Numerics.Dyadic} (h : 0 < d.toReal) : d.negative = false := by
  rcases d with ⟨s, m, e⟩
  cases s
  · rfl
  · exfalso
    have habs := Model.Dyadic.abs_toReal ⟨true, m, e⟩
    have hnn : (0 : ℝ) ≤ |(FloatLib.Numerics.Dyadic.mk true m e).toReal| := abs_nonneg _
    rw [habs] at hnn
    rw [Model.Dyadic.toReal_mk] at h
    simp only [ite_true] at h hnn
    nlinarith

theorem dyadic_sign_neg {d : FloatLib.Numerics.Dyadic} (h : d.toReal < 0) : d.negative = true := by
  rcases d with ⟨s, m, e⟩
  cases s
  · exfalso
    have habs := Model.Dyadic.abs_toReal ⟨false, m, e⟩
    have hnn : (0 : ℝ) ≤ |(FloatLib.Numerics.Dyadic.mk false m e).toReal| := abs_nonneg _
    rw [habs] at hnn
    rw [Model.Dyadic.toReal_mk] at h
    simp only [Bool.false_eq_true, ite_false] at h hnn
    nlinarith
  · rfl

theorem toEReal_round {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) (d : FloatLib.Numerics.Dyadic)
    (hM : 0 ≤ Model.toReal (Model.posMaxFinite fmt)) :
    Model.toEReal (Model.roundDyadic fmt d) = ov fmt (Model.roundAt fmt d.toReal) := by
  obtain ⟨hfin, hov⟩ := Model.roundDyadic_spec fmt d
  have hno := Model.nativeOverflow_eq_signedInf_of_isIEEE fmt hfmt d.negative
  rcases le_or_gt |Model.roundAt fmt d.toReal| (Model.toReal (Model.posMaxFinite fmt)) with h | hlt
  · obtain ⟨hf, hr⟩ := hfin h
    have hb := abs_le.1 h
    have h1 : ¬ Model.toReal (Model.posMaxFinite fmt) < Model.roundAt fmt d.toReal := by linarith
    have h2 : ¬ Model.roundAt fmt d.toReal < -Model.toReal (Model.posMaxFinite fmt) := by linarith
    rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hf, hr]
    simp only [ov, h1, h2, ite_false]
  · have hinf := (hov hlt).trans hno
    rcases lt_abs.1 hlt with hp | hn
    · have hpos : 0 < d.toReal := by
        by_contra hc
        have h0 := Model.roundAt_mono fmt (not_lt.1 hc)
        rw [Model.roundAt_zero] at h0
        linarith
      have e : Model.roundDyadic fmt d = Model.posInf fmt := by simpa [dyadic_sign_pos hpos] using hinf
      rw [e, Model.toEReal_posInf fmt hfmt]
      simp [ov, hp]
    · have hneg : d.toReal < 0 := by
        by_contra hc
        have h0 := Model.roundAt_mono fmt (not_lt.1 hc)
        rw [Model.roundAt_zero] at h0
        linarith
      have h1 : ¬ Model.toReal (Model.posMaxFinite fmt) < Model.roundAt fmt d.toReal := by linarith
      have h2 : Model.roundAt fmt d.toReal < -Model.toReal (Model.posMaxFinite fmt) := by linarith
      have e : Model.roundDyadic fmt d = Model.negInf fmt := by simpa [dyadic_sign_neg hneg] using hinf
      rw [e, Model.toEReal_negInf fmt hfmt]
      simp [ov, h1, h2]

theorem toEReal_inf (s : UnpackedFloat.Sign) :
    Model.toEReal (Model.ofModel F (.infinity s)) = if s = .negative then (⊥ : EReal) else ⊤ := by
  rw [Model.toEReal_ofModel_infinity F hF s]
  cases s <;> rfl

theorem toEReal_sumWord (x y : Model F) (hx : Model.isNaN x = false) (hy : Model.isNaN y = false)
    (hr : Model.isNaN (sumWord x y) = false) :
    Model.toEReal (sumWord x y) = G F (Model.toEReal x + Model.toEReal y) := by
  unfold sumWord at hr ⊢
  rcases class3 x hx with ⟨s1, h1, e1⟩ | ⟨f1, g1⟩ <;> rcases class3 y hy with ⟨s2, h2, e2⟩ | ⟨f2, g2⟩
  · rw [h1, h2, add_inf_inf] at hr ⊢
    rw [e1, e2]
    cases s1 <;> cases s2 <;> simp [toEReal_inf, G, isNaN_ofModel_nan] at hr ⊢
  · rw [h1, add_inf_fin _ _ g2, e1, Model.toEReal_eq_coe_toReal_of_isFinite y f2]
    cases s1 <;> simp [toEReal_inf, G]
  · rw [h2, add_fin_inf _ _ g1, e2, Model.toEReal_eq_coe_toReal_of_isFinite x f1]
    cases s2 <;> simp [toEReal_inf, G]
  · obtain ⟨dx, hdx⟩ := Model.exists_toDyadic?_of_isFinite f1
    obtain ⟨dy, hdy⟩ := Model.exists_toDyadic?_of_isFinite f2
    have hsum := Model.toReal_addDyadic_of_toDyadic?_some hdx hdy
    have hadd : Model.add x y = Model.roundDyadic F (Model.addDyadic dx dy) := by
      simp [Model.Proof.add_eq_spec, Model.Spec.add, hdx, hdy]
    rw [← add_eq_ofModel_add x y g1 g2, hadd,
      toEReal_round hF _ ((abs_nonneg _).trans (Model.abs_toReal_le_posMaxFinite_of_isFinite x f1)), hsum,
      Model.toEReal_eq_coe_toReal_of_isFinite x f1, Model.toEReal_eq_coe_toReal_of_isFinite y f2,
      ← EReal.coe_add, G_coe]

/-! ## The two laws -/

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

theorem key_le_iff (a b : BitVec 64) (ha : Model.isNaN (X a) = false) (hb : Model.isNaN (X b) = false) :
    Prim.key a ≤ Prim.key b ↔ Model.toEReal (X a) ≤ Model.toEReal (X b) := by
  rw [← Model.adjacencyRank_le_adjacencyRank_iff ha hb]
  have h1 := rank_key a
  have h2 := rank_key b
  omega

/-- A1. NaN exactly for a NaN operand or for infinities of opposite sign. -/
theorem natAdd_nan_iff (x y : BitVec 64) :
    Prim.isNaN (natAdd x y) = true ↔
      (Prim.isNaN x = true ∨ Prim.isNaN y = true ∨ (Prim.key x = Prim.TOPi ∧ Prim.key y = -Prim.TOPi) ∨
        (Prim.key x = -Prim.TOPi ∧ Prim.key y = Prim.TOPi)) := by
  rw [natAdd_eq, isNaN_bridge, X_bitsOf, isNaN_sumWord_iff, isNaN_bridge x, isNaN_bridge y, key_posInf, key_negInf,
    key_posInf, key_negInf]

/-- A2. Monotone in both operands on the key order, when no result is NaN. -/
theorem natAdd_mono (x x' y y' : BitVec 64) :
    Prim.isNaN (natAdd x y) = false → Prim.isNaN (natAdd x' y') = false →
      Prim.key x ≤ Prim.key x' → Prim.key y ≤ Prim.key y' →
      Prim.key (natAdd x y) ≤ Prim.key (natAdd x' y') := by
  intro n1 n2 h1 h2
  have left : ∀ a b, Prim.isNaN (natAdd a b) = false → Model.isNaN (X a) = false := by
    intro a b n
    cases h : Model.isNaN (X a)
    · rfl
    · rw [(natAdd_nan_iff a b).2 (Or.inl (by rw [isNaN_bridge, h]))] at n; cases n
  have right : ∀ a b, Prim.isNaN (natAdd a b) = false → Model.isNaN (X b) = false := by
    intro a b n
    cases h : Model.isNaN (X b)
    · rfl
    · rw [(natAdd_nan_iff a b).2 (Or.inr (Or.inl (by rw [isNaN_bridge, h])))] at n; cases n
  have nx := left x y n1
  have ny := right x y n1
  have nx' := left x' y' n2
  have ny' := right x' y' n2
  rw [natAdd_eq, isNaN_bridge, X_bitsOf] at n1 n2
  rw [natAdd_eq, natAdd_eq, key_le_iff _ _ (by rw [X_bitsOf]; exact n1) (by rw [X_bitsOf]; exact n2), X_bitsOf,
    X_bitsOf, toEReal_sumWord _ _ nx ny n1, toEReal_sumWord _ _ nx' ny' n2]
  exact G_mono F (add_le_add ((key_le_iff x x' nx nx').1 h1) ((key_le_iff y y' ny ny').1 h2))

end Rcsr.Spike
