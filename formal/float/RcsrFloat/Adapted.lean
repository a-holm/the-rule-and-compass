import RcsrFloat.Value
import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.SqrtSemantics
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Rational.RoundingSemantics.Branches
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Rational.RoundingSemantics.RoundedReal
import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Rational.RoundingSemantics.Executable

/-!
Lemmas adapted from FloatLib's native bridges `FloatLib/Floats/Formats/IEEE754/Native/AddSub.lean` and
`FloatLib/Floats/Formats/IEEE754/Native/MulDiv.lean`. Importing those two modules raises the import closure above
400 FloatLib modules, so the steps that the laws need are restated here on the modules below them. Each lemma names
its source.

Limits: the proofs follow the FloatLib proofs step by step; only the statements are cut to what the laws use.
-/

/-
The lemmas below are adapted from FloatLib.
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

namespace Rcsr.FloatLaws

open FloatLib FloatLib.Floats FloatLib.Floats.Formats FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Floats.Formats.BinaryInterchange.Model
open Float.Model.UnpackedFloat
open FloatLib.Floats.Formats.Flocq (nearestEven)

/-! ## Addition (`Native/AddSub.lean`) -/

/-- Adapted from `round_decoded_eq_ofModel` in `Native/AddSub.lean` (MIT, FloatLib Team). -/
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

/-- Adapted from `add_eq_ofModel_add_of_isFinite` in `Native/AddSub.lean` (MIT, FloatLib Team). -/
theorem add_eq_ofModel_add (x y : Model F) (hx : (Model.toModel x).isFinite = true)
    (hy : (Model.toModel y).isFinite = true) :
    Model.add x y = Model.ofModel F (Float.Model.UnpackedFloat.add (FloatFormat.toModel F) (Model.toModel x)
      (Model.toModel y)) := by
  cases hxmodel : Model.toModel x <;> cases hymodel : Model.toModel y <;>
    simp only [hxmodel, hymodel, Float.Model.UnpackedFloat.isFinite, Bool.false_eq_true] at hx hy
  case zero.zero sign₁ sign₂ =>
    rw [Proof.add_eq_spec, Spec.add, Model.toDyadic?_ieee_eq_model F hF x, Model.toDyadic?_ieee_eq_model F hF y,
      hxmodel, hymodel]
    cases sign₁ <;> cases sign₂ <;>
      simp [unpackedToDyadic?, addDyadic, roundDyadic, hF, ieeeRoundDyadic, Float.Model.UnpackedFloat.add,
        modelSignBit, modelSign]
  case zero.finite sign₁ sign₂ mantissa₂ exponent₂ hmantissa₂ =>
    have hd : Model.toDyadic? y = some ⟨modelSignBit sign₂, mantissa₂, exponent₂⟩ := by
      rw [Model.toDyadic?_ieee_eq_model F hF y, hymodel]; rfl
    have hr := round_decoded hd
    rw [hymodel] at hr
    rw [Proof.add_eq_spec, Spec.add, Model.toDyadic?_ieee_eq_model F hF x, hxmodel, hd]
    simp only [unpackedToDyadic?, addDyadic, Float.Model.UnpackedFloat.add]
    rw [FloatLib.Numerics.Dyadic.add_of_left_significand_eq_zero _ _ rfl]
    simpa only [hmantissa₂.ne', ite_false] using hr
  case finite.zero sign₁ mantissa₁ exponent₁ hmantissa₁ sign₂ =>
    have hd : Model.toDyadic? x = some ⟨modelSignBit sign₁, mantissa₁, exponent₁⟩ := by
      rw [Model.toDyadic?_ieee_eq_model F hF x, hxmodel]; rfl
    have hr := round_decoded hd
    rw [hxmodel] at hr
    rw [Proof.add_eq_spec, Spec.add, hd, Model.toDyadic?_ieee_eq_model F hF y, hymodel]
    simp only [unpackedToDyadic?, addDyadic, Float.Model.UnpackedFloat.add]
    rw [FloatLib.Numerics.Dyadic.add_of_right_significand_eq_zero _ _ rfl]
    simpa only [hmantissa₁.ne', ite_false] using hr
  case finite.finite sign₁ mantissa₁ exponent₁ hmantissa₁ sign₂ mantissa₂ exponent₂ hmantissa₂ =>
    simpa only [hxmodel, hymodel] using add_eq_ofModel_add_of_toModel_finite hF x y
      sign₁ sign₂ mantissa₁ mantissa₂ exponent₁ exponent₂ hmantissa₁ hmantissa₂ hxmodel hymodel

/-- Adapted from `toModel_neg` in `Native/AddSub.lean` (MIT, FloatLib Team), for the sign toggle. -/
theorem toModel_toggleSign (x : Model F) :
    Model.toModel (Model.toggleSign x) = Float.Model.UnpackedFloat.neg (Model.toModel x) := by
  have hexponent :
      unpackExponent (toModelBits (toggleSign x)) = unpackExponent (toModelBits x) := by
    apply BitVec.eq_of_toNat_eq
    rw [unpackExponent_toNat, unpackExponent_toNat, expField_toggleSign]
  have hmantissa :
      unpackMantissa (toModelBits (toggleSign x)) = unpackMantissa (toModelBits x) := by
    apply BitVec.eq_of_toNat_eq
    rw [unpackMantissa_toNat, unpackMantissa_toNat, fracField_toggleSign]
  have hsign : Sign.ofBitVec (unpackSign (toModelBits (toggleSign x))) =
      -Sign.ofBitVec (unpackSign (toModelBits x)) := by
    have htoggled := modelSignBit_ofBitVec_unpackSign (toggleSign x)
    rw [signBit_toggleSign, ← modelSignBit_ofBitVec_unpackSign x] at htoggled
    revert htoggled
    cases Sign.ofBitVec (unpackSign (toModelBits (toggleSign x))) <;>
      cases Sign.ofBitVec (unpackSign (toModelBits x)) <;>
        simp only [modelSignBit, Bool.not_true, Bool.true_eq_false, reduceCtorEq, imp_self,
        Bool.not_false, forall_const, Bool.false_eq_true] <;> rfl
  unfold Model.toModel unpack
  simp only [hexponent, hmantissa, hsign]
  split_ifs <;> rfl

/-! ## Multiplication (`Native/MulDiv.lean`) -/

/-- Adapted from `modelSign_xor` in `Native/MulDiv.lean` (MIT, FloatLib Team). -/
theorem modelSign_xor (s₁ s₂ : Sign) :
    modelSign (Bool.xor (modelSignBit s₁) (modelSignBit s₂)) = s₁ * s₂ := by
  cases s₁ <;> cases s₂ <;> rfl

/-- Adapted from the finite case of `mul_eq_ofModel_mul_of_isFinite` in `Native/MulDiv.lean` (MIT, FloatLib Team):
the product of two finite nonzero words is one rounded dyadic. -/
theorem ofModel_mul_finite {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) (x y : Model fmt)
    {s₁ s₂ : Sign} {m₁ m₂ : Nat} {e₁ e₂ : Int} {hm₁ : 0 < m₁} {hm₂ : 0 < m₂}
    (hx : Model.toModel x = .finite s₁ m₁ e₁ hm₁) (hy : Model.toModel y = .finite s₂ m₂ e₂ hm₂) :
    Model.ofModel fmt (Float.Model.UnpackedFloat.mul (FloatFormat.toModel fmt) (Model.toModel x) (Model.toModel y)) =
      Model.roundDyadic fmt ⟨Bool.xor (modelSignBit s₁) (modelSignBit s₂), m₁ * m₂, e₁ + e₂⟩ := by
  rw [hx, hy]
  simp only [Float.Model.UnpackedFloat.mul, roundDyadic, hfmt, ite_true, ieeeRoundDyadic, modelSign_xor]
  rw [roundWithAccuracy_exact_eq_round_of_le_targetExponent _ _ _ _
    (add_le_targetExponent_totalExponent_mul _ hm₁ hm₂ (le_targetExponent_totalExponent_of_toModel_eq_finite x hx)
      (le_targetExponent_totalExponent_of_toModel_eq_finite y hy))]

/-! ## Division (`Native/MulDiv.lean`) -/

/-- Adapted from `roundRatScaled_false_isFinite_or` in `Native/MulDiv.lean` (MIT, FloatLib Team). -/
theorem roundRatScaled_false_isFinite_or
    (fmt : FloatFormat) (hfmt : fmt.isIEEE = true) (num den : Nat) (exponent : Int)
    (hnum : num ≠ 0) (hden : den ≠ 0) :
    isFinite (roundRatScaled fmt false num den exponent) = true ∨
      (roundRatScaled fmt false num den exponent = posInf fmt ∧
        bpow (fmt.maxNormalExponent + 1) ≤ roundAt fmt (scaledRatToReal num den exponent)) := by
  have hbounds := scaledRatToReal_floorLog2_bounds num den exponent hnum hden
  rw [roundRatScaled_false_eq_of_isIEEE fmt num den exponent hfmt hnum hden]
  dsimp only
  split_ifs with hover hunder hsub hzero hfull hcarry hcarryOver
  · refine Or.inr ⟨rfl, ?_⟩
    have hgeneric : roundAt fmt (bpow (fmt.maxNormalExponent + 1)) =
        bpow (fmt.maxNormalExponent + 1) := by
      apply roundAt_of_genericFormat fmt
      apply FloatLib.Floats.Formats.Flocq.genericRepresentable_bpow
      have := minNormalExponent_le_maxNormalExponent fmt
      simp only [fexpOf, FloatLib.Floats.Formats.Flocq.fltExp]
      refine max_le (by omega) ?_
      simp only [FloatFormat.minSubnormalExponent, Int.ofNat_eq_natCast]
      omega
    have hpow : bpow (fmt.maxNormalExponent + 1) ≤
        bpow (Numerics.RationalBinary.floorLog2 num den + exponent) :=
      bpow_le_bpow_of_le (by omega)
    rw [← hgeneric]
    exact roundAt_mono fmt (hpow.trans hbounds.1)
  · exact Or.inl (isFinite_posZero fmt)
  · exact Or.inl (isFinite_posZero fmt)
  · exact Or.inl (isFinite_ofFields_ieee fmt hfmt false 1 0 (FloatFormat.one_lt_expAllOnesNat fmt))
  · exact Or.inl (isFinite_ofFields_ieee fmt hfmt false 0 _ fmt.expAllOnesNat_pos)
  · refine Or.inr ⟨rfl, le_of_eq ?_⟩
    have hmax : Numerics.RationalBinary.floorLog2 num den + exponent = fmt.maxNormalExponent := by
      omega
    have hround := roundAt_scaledRat_eq fmt false num den exponent hden
    have htarget : fexpOf fmt (Numerics.RationalBinary.floorLog2 num den + exponent + 1) =
        fmt.maxNormalExponent - Int.ofNat fmt.fracWidth := by
      rw [hmax]
      exact fexpOf_total_eq_normal fmt _ (minNormalExponent_le_maxNormalExponent fmt)
    have hscaled : Numerics.RationalBinary.scaleByPowerOfTwo num den
          (exponent - (fmt.maxNormalExponent - Int.ofNat fmt.fracWidth)) =
        Numerics.RationalBinary.scaleByPowerOfTwo num den
          (Int.ofNat fmt.fracWidth - Numerics.RationalBinary.floorLog2 num den) := by
      congr 1
      omega
    simp only [Bool.false_eq_true, ite_false] at hround
    rw [htarget, hscaled, hcarry] at hround
    change _ = roundAt fmt (signedScaledRatToReal false num den exponent)
    rw [hround]
    change bpow (fmt.maxNormalExponent + 1) =
      (pow2 (fmt.fracWidth + 1) : Real) * bpow (fmt.maxNormalExponent - Int.ofNat fmt.fracWidth)
    rw [← bpow_ofNat (fmt.fracWidth + 1), ← bpow_add]
    congr 1
    simp only [Int.ofNat_eq_natCast, Int.natCast_add]
    omega
  · exact Or.inl (isFinite_ofFields_ieee fmt hfmt false _ 0
      (Directed.Internal.encodedExponent_lt_expAllOnes_ieee fmt hfmt _ (by omega)))
  · exact Or.inl (isFinite_ofFields_ieee fmt hfmt false _ _
      (Directed.Internal.encodedExponent_lt_expAllOnes_ieee fmt hfmt _ (by omega)))

/-- Adapted from `nearestEven_eq_of_sub_half_le` in `Native/MulDiv.lean` (MIT, FloatLib Team). -/
theorem nearestEven_eq_of_sub_half_le {N : ℤ} (hN : Even N) {s : ℝ}
    (hlow : (N : ℝ) - 1 / 2 ≤ s) (hhigh : s < N) : nearestEven s = N := by
  have hfloor : ⌊s⌋ = N - 1 := by
    rw [Int.floor_eq_iff]
    push_cast
    constructor <;> linarith
  have hodd : ¬Even (N - 1) := by
    rw [Int.not_even_iff_odd]
    exact hN.sub_odd odd_one
  unfold nearestEven
  simp only [hfloor, hodd, ite_false]
  push_cast
  split_ifs <;> linarith

/-- Adapted from `roundRatScaled_false_eq_posInf_of_le` in `Native/MulDiv.lean` (MIT, FloatLib Team). -/
theorem roundRatScaled_false_eq_posInf_of_le
    (fmt : FloatFormat) (hfmt : fmt.isIEEE = true) (num den : Nat) (exponent : Int)
    (hnum : num ≠ 0) (hden : den ≠ 0)
    (hbound : bpow (fmt.maxNormalExponent + 1) - bpow (fmt.maxNormalExponent - fmt.fracWidth - 1) ≤
      scaledRatToReal num den exponent) :
    roundRatScaled fmt false num den exponent = posInf fmt := by
  have hbounds := scaledRatToReal_floorLog2_bounds num den exponent hnum hden
  by_cases hover : fmt.maxNormalExponent < Numerics.RationalBinary.floorLog2 num den + exponent
  · exact roundRatScaled_false_eq_posInf_of_maxNormal_lt fmt num den exponent hfmt hnum hden hover
  have hf := fmt.fracWidth_pos
  set E := fmt.maxNormalExponent
  set f := fmt.fracWidth
  have hsmall : bpow (E - f - 1) < bpow E :=
    (FloatLib.Floats.Formats.Flocq.bpow_lt_bpow_iff Numerics.binaryRadix _ _).2 (by omega)
  have hsplit : bpow (E + 1) = 2 * bpow E := by rw [bpow_add, bpow_one]; ac_rfl
  have hk : Numerics.RationalBinary.floorLog2 num den + exponent = E := by
    have hlt : bpow E < bpow (Numerics.RationalBinary.floorLog2 num den + exponent + 1) := by
      linarith [hbounds.2]
    have := (FloatLib.Floats.Formats.Flocq.bpow_lt_bpow_iff Numerics.binaryRadix _ _).1 hlt
    omega
  apply roundRatScaled_false_eq_posInf_of_carry fmt num den exponent hfmt hnum hden (by omega) ?_
    (by omega)
  dsimp only
  set sc := Numerics.RationalBinary.scaleByPowerOfTwo num den
    (Int.ofNat f - Numerics.RationalBinary.floorLog2 num den) with hsc
  have hsnd : sc.2 ≠ 0 := Numerics.RationalBinary.scaleByPowerOfTwo_snd_ne_zero num den _ hden
  have hshift : Int.ofNat f - Numerics.RationalBinary.floorLog2 num den =
      exponent + (f - E) := by simp only [Int.ofNat_eq_natCast]; omega
  have hratio : (sc.1 : ℝ) / sc.2 = scaledRatToReal num den exponent * bpow (f - E) := by
    rw [hsc, scaleByPowerOfTwo_real, scaledRatToReal_mul_bpow, hshift]
  have hscale : bpow (E + 1) * bpow (f - E) = 2 ^ (f + 1) := by
    rw [← bpow_add, show E + 1 + (f - E) = ((f + 1 : Nat) : Int) by push_cast; ring, bpow_natCast]
  have hhalf : bpow (E - f - 1) * bpow (f - E) = 1 / 2 := by
    rw [← bpow_add, show E - f - 1 + (f - E) = -1 by omega]
    change FloatLib.Floats.Formats.Flocq.bpow Numerics.binaryRadix (-1) = 1 / 2
    rw [FloatLib.Floats.Formats.Flocq.bpow_binaryRadix]
    norm_num
  have hpos : 0 < bpow (f - E) := bpow_pos _
  have hlow : ((2 ^ (f + 1) : ℤ) : ℝ) - 1 / 2 ≤ (sc.1 : ℝ) / sc.2 := by
    rw [hratio]
    push_cast
    rw [← hscale, ← hhalf, ← sub_mul]
    exact mul_le_mul_of_nonneg_right hbound hpos.le
  have hhigh : (sc.1 : ℝ) / sc.2 < ((2 ^ (f + 1) : ℤ) : ℝ) := by
    rw [hratio]
    push_cast
    rw [← hscale]
    have := hbounds.2
    rw [hk] at this
    exact mul_lt_mul_of_pos_right this hpos
  have hround := nearestEven_eq_of_sub_half_le
    (by rw [Int.even_pow]; exact ⟨even_two, by omega⟩) hlow hhigh
  rw [nearestEven_div_eq_roundQuotientEven _ _ hsnd] at hround
  rw [pow2_eq_two_pow]
  have h : ((Numerics.roundQuotientEven sc.1 sc.2 : Nat) : Int) = ((2 ^ (f + 1) : Nat) : Int) := by
    simpa using hround
  exact_mod_cast h

/-- Adapted from `roundRatScaled_eq_nativeOverflow_of_le` in `Native/MulDiv.lean` (MIT, FloatLib Team). -/
theorem roundRatScaled_eq_nativeOverflow_of_le {fmt : FloatFormat}
    (hfmt : fmt.isIEEE = true) (sign : Bool) (num den : Nat) (exponent : Int) (hden : den ≠ 0)
    (hbound : bpow (fmt.maxNormalExponent + 1) - bpow (fmt.maxNormalExponent - fmt.fracWidth - 1) ≤
      |signedScaledRatToReal sign num den exponent|) :
    roundRatScaled fmt sign num den exponent = nativeOverflow fmt sign := by
  have hnum : num ≠ 0 := by
    rintro rfl
    have hsmall : bpow (fmt.maxNormalExponent - fmt.fracWidth - 1) <
        bpow (fmt.maxNormalExponent + 1) :=
      (FloatLib.Floats.Formats.Flocq.bpow_lt_bpow_iff Numerics.binaryRadix _ _).2 (by omega)
    have hzero : signedScaledRatToReal sign 0 den exponent = 0 := by
      cases sign <;> simp [signedScaledRatToReal, scaledRatToReal]
    rw [hzero, abs_zero] at hbound
    linarith
  rw [abs_signedScaledRatToReal] at hbound
  have h := roundRatScaled_false_eq_posInf_of_le fmt hfmt num den exponent hnum hden hbound
  cases sign
  · simp [h, nativeOverflow_eq_signedInf_of_isIEEE fmt hfmt]
  · simp [roundRatScaled_true_eq_neg_false fmt num den exponent hfmt hden, h,
      nativeOverflow_eq_signedInf_of_isIEEE fmt hfmt]

/-- Adapted from `roundRatScaled_isFinite_or` in `Native/MulDiv.lean` (MIT, FloatLib Team). -/
theorem roundRatScaled_isFinite_or {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (sign : Bool) (num den : Nat) (exponent : Int) (hden : den ≠ 0) :
    isFinite (roundRatScaled fmt sign num den exponent) = true ∨
      (roundRatScaled fmt sign num den exponent = nativeOverflow fmt sign ∧
        bpow (fmt.maxNormalExponent + 1) ≤
          |roundAt fmt (signedScaledRatToReal sign num den exponent)|) := by
  by_cases hnum : num = 0
  · subst hnum
    rw [roundRatScaled_num_zero fmt sign den exponent hden]
    exact Or.inl (isFinite_eq_true_of_isZero_eq_true _ (isZero_zero fmt sign))
  have hnonneg : 0 ≤ roundAt fmt (scaledRatToReal num den exponent) := by
    have h := roundAt_mono fmt (show (0 : ℝ) ≤ scaledRatToReal num den exponent by
      exact mul_nonneg (div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) (bpow_nonneg _))
    rwa [roundAt_zero] at h
  rcases roundRatScaled_false_isFinite_or fmt hfmt num den exponent hnum hden with h | ⟨h, hb⟩
  · cases sign
    · exact Or.inl h
    · rw [roundRatScaled_true_eq_neg_false fmt num den exponent hfmt hden, isFinite_neg]
      exact Or.inl h
  · right
    cases sign
    · refine ⟨by simp [h, nativeOverflow_eq_signedInf_of_isIEEE fmt hfmt], ?_⟩
      simpa [signedScaledRatToReal, abs_of_nonneg hnonneg] using hb
    · refine ⟨by simp [roundRatScaled_true_eq_neg_false fmt num den exponent hfmt hden, h,
        nativeOverflow_eq_signedInf_of_isIEEE fmt hfmt], ?_⟩
      simpa [signedScaledRatToReal, abs_of_nonneg hnonneg] using hb

/-- Adapted from `ofModel_roundWithAccuracy_eq_infinity` in `Native/MulDiv.lean` (MIT, FloatLib Team). -/
theorem ofModel_roundWithAccuracy_eq_infinity {fmt : FloatFormat}
    (hfmt : fmt.isIEEE = true) (sign : Sign) (mantissa : Nat) (exponent : Int)
    (accuracy : Accuracy)
    (h : isFinite (ofModel fmt (Float.Model.UnpackedFloat.roundWithAccuracy
      (FloatFormat.toModel fmt) sign mantissa exponent accuracy)) = false) :
    ofModel fmt (Float.Model.UnpackedFloat.roundWithAccuracy (FloatFormat.toModel fmt)
      sign mantissa exponent accuracy) = ofModel fmt (.infinity sign) := by
  rw [roundWithAccuracy_eq_finishRoundedMantissa] at h ⊢
  unfold finishRoundedMantissa at h ⊢
  dsimp only at h ⊢
  split at h
  · simp [isFinite_ofModel_zero fmt hfmt] at h
  · rename_i hzero
    simp only [hzero, ↓reduceDIte]
    exact ofModel_finite_eq_ofModel_infinity_of_isFinite_eq_false fmt hfmt _ _ _ _ h

/-- The overflow threshold of nearest-even rounding. -/
noncomputable def theta (fmt : FloatFormat) : ℝ :=
  bpow (fmt.maxNormalExponent + 1) - bpow (fmt.maxNormalExponent - fmt.fracWidth - 1)

/-- Adapted from `roundRatScaled_eq_ofModel_div` in `Native/MulDiv.lean` (MIT, FloatLib Team): Lean's quotient of two
finite nonzero values is one rounding of the exact quotient, finite below the overflow threshold. -/
theorem div_finite_shape {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (s₁ s₂ : Sign) (m₁ m₂ : Nat) (e₁ e₂ : Int) (hm₁ : 0 < m₁) (hm₂ : 0 < m₂) :
    ∃ (m : Nat) (e : Int) (acc : Accuracy),
      ofModel fmt (Float.Model.UnpackedFloat.div (FloatFormat.toModel fmt)
        (.finite s₁ m₁ e₁ hm₁) (.finite s₂ m₂ e₂ hm₂)) =
        ofModel fmt (Float.Model.UnpackedFloat.roundWithAccuracy (FloatFormat.toModel fmt) (s₁ / s₂) m e acc) ∧
      (|unpackedToReal (.finite s₁ m₁ e₁ hm₁) / unpackedToReal (.finite s₂ m₂ e₂ hm₂)| < theta fmt →
        isFinite (ofModel fmt (Float.Model.UnpackedFloat.div (FloatFormat.toModel fmt)
          (.finite s₁ m₁ e₁ hm₁) (.finite s₂ m₂ e₂ hm₂))) = true) := by
  have hden : m₂ ≠ 0 := hm₂.ne'
  let target := min (e₁ - e₂) ((FloatFormat.toModel fmt).targetExponent
    (Float.Model.totalExponent m₁ e₁ - Float.Model.totalExponent m₂ e₂))
  let numerator := m₁ <<< (e₁ - e₂ - target).toNat
  have hL : ofModel fmt (Float.Model.UnpackedFloat.div (FloatFormat.toModel fmt)
      (.finite s₁ m₁ e₁ hm₁) (.finite s₂ m₂ e₂ hm₂)) =
      ofModel fmt (Float.Model.UnpackedFloat.roundWithAccuracy (FloatFormat.toModel fmt)
        (s₁ / s₂) (numerator / m₂) target (accuracyOfFraction (numerator % m₂) m₂)) := rfl
  have haccuracy : AccuracyRepresents (numerator / m₂) (accuracyOfFraction (numerator % m₂) m₂)
      ((numerator : ℝ) / m₂) := accuracyRepresents_accuracyOfFraction numerator m₂ hden
  have hle : target ≤ (FloatFormat.toModel fmt).targetExponent
      (Float.Model.totalExponent (numerator / m₂) target) :=
    divCore_exponent_le_targetExponent (FloatFormat.toModel fmt) e₁ e₂ hm₁ hm₂
  have hvalue : |unpackedToReal (.finite s₁ m₁ e₁ hm₁) / unpackedToReal (.finite s₂ m₂ e₂ hm₂)| =
      (numerator : ℝ) / m₂ * bpow target := by
    rw [unpackedToReal_div_eq_shifted_quotient s₁ s₂ m₁ m₂ e₁ e₂ target hm₁ hm₂
      (min_le_left _ _), abs_mul, abs_of_nonneg (mul_nonneg (div_nonneg (Nat.cast_nonneg _)
        (Nat.cast_nonneg _)) (bpow_nonneg target))]
    split <;> simp [numerator]
  refine ⟨numerator / m₂, target, accuracyOfFraction (numerator % m₂) m₂, hL, fun hlt => ?_⟩
  rw [hL]
  apply isFinite_ofModel_roundWithAccuracy_of_lt_overflow fmt hfmt _ _ _ _ _ haccuracy hle
  rw [theta, hvalue, FloatFormat.maxNormalExponent_eq_ieee fmt hfmt] at hlt
  exact hlt

end Rcsr.FloatLaws
