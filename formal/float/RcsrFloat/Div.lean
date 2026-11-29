import RcsrFloat.Mul

/-!
The laws D1 to D5 of `ArithLaws` for the division of Lean's `Float` on bit patterns.

Limits: the theorems are about Lean's logical model of `Float` (`Float.Model`); that the compiled division equals
the model is not proven. `natDiv` reads its operands with `Float.ofBits`, which maps every NaN pattern to one NaN.
Every law has a divisor with a nonzero key, as in `ArithLaws`.
-/

namespace Rcsr.FloatLaws

open FloatLib.Floats.Formats.BinaryInterchange
open Float.Model (UnpackedFloat)

/-- The native division on bit patterns. -/
def natDiv (a b : BitVec 64) : BitVec 64 := (Float.ofBits ⟨a⟩ / Float.ofBits ⟨b⟩).toBits.toBitVec

/-- The FloatLib word of the quotient of two words in Lean's model. -/
def divWord (x y : Model F) : Model F :=
  Model.ofModel F (UnpackedFloat.div (FloatFormat.toModel F) (Model.toModel x) (Model.toModel y))

theorem natDiv_eq (x y : BitVec 64) : natDiv x y = bitsOf (divWord (X x) (X y)) := by
  have hx := Model.unpack_pack_unpack (FloatFormat.toModel F) x
  have hy := Model.unpack_pack_unpack (FloatFormat.toModel F) y
  unfold natDiv divWord bitsOf
  simp only [HDiv.hDiv, Div.div, Float.div, Float.ofBits, Float.toBits, Float.Model.div, Float.Model.ofBits,
    Float.Model.unpack, Float.Model.pack, Model.ofModel, Model.toModel, X, Model.ofBits, Model.toModelBits,
    Model.ofModelBits]
  rw [← hx, ← hy]
  rfl

/-! ## Two finite nonzero operands -/

theorem isNaN_div_finite (s₁ s₂ : UnpackedFloat.Sign) (m₁ m₂ : Nat) (e₁ e₂ : Int) (hm₁ : 0 < m₁) (hm₂ : 0 < m₂) :
    Model.isNaN (Model.ofModel F (UnpackedFloat.div (FloatFormat.toModel F) (.finite s₁ m₁ e₁ hm₁)
      (.finite s₂ m₂ e₂ hm₂))) = false := by
  obtain ⟨m, e, acc, hR, -⟩ := div_finite_shape hF s₁ s₂ m₁ m₂ e₁ e₂ hm₁ hm₂
  rw [hR]
  cases hfin : Model.isFinite (Model.ofModel F (UnpackedFloat.roundWithAccuracy (FloatFormat.toModel F) (s₁ / s₂)
    m e acc))
  · rw [ofModel_roundWithAccuracy_eq_infinity hF _ _ _ _ hfin]
    exact isNaN_ofModel_inf _
  · exact Model.isNaN_eq_false_of_isFinite_eq_true _ hfin

/-- The quotient of two finite nonzero values, overflow included, is `ov` of the rounded exact quotient. -/
theorem toEReal_div_finite {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) (s₁ s₂ : UnpackedFloat.Sign)
    (m₁ m₂ : Nat) (e₁ e₂ : Int) (hm₁ : 0 < m₁) (hm₂ : 0 < m₂) :
    Model.toEReal (Model.ofModel fmt (UnpackedFloat.div (FloatFormat.toModel fmt) (.finite s₁ m₁ e₁ hm₁)
      (.finite s₂ m₂ e₂ hm₂))) =
      ov fmt (Model.roundAt fmt (Model.unpackedToReal (.finite s₁ m₁ e₁ hm₁) /
        Model.unpackedToReal (.finite s₂ m₂ e₂ hm₂))) := by
  obtain ⟨m, e, acc, hR, hfin⟩ := div_finite_shape hfmt s₁ s₂ m₁ m₂ e₁ e₂ hm₁ hm₂
  by_cases hRf : Model.isFinite (Model.ofModel fmt (UnpackedFloat.div (FloatFormat.toModel fmt)
      (.finite s₁ m₁ e₁ hm₁) (.finite s₂ m₂ e₂ hm₂))) = true
  · have hr := Model.toReal_ofModel_div_finite_eq_roundAt fmt hfmt s₁ s₂ m₁ m₂ e₁ e₂ hm₁ hm₂ hRf
    have hb := Model.abs_toReal_le_posMaxFinite_of_isFinite _ hRf
    rw [hr] at hb
    rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hRf, hr, ov_of_abs_le fmt hb]
  · have hRf' := Bool.eq_false_iff.2 hRf
    have hbig : Model.toReal (Model.posMaxFinite fmt) < |Model.roundAt fmt (Model.unpackedToReal
        (.finite s₁ m₁ e₁ hm₁) / Model.unpackedToReal (.finite s₂ m₂ e₂ hm₂))| := by
      by_contra hle
      by_cases hlt : |Model.unpackedToReal (.finite s₁ m₁ e₁ hm₁) / Model.unpackedToReal (.finite s₂ m₂ e₂ hm₂)| <
          theta fmt
      · exact hRf (hfin hlt)
      · have hden : m₂ ≠ 0 := hm₂.ne'
        have hsq : Model.signedScaledRatToReal (Bool.xor (Model.modelSignBit s₁) (Model.modelSignBit s₂)) m₁ m₂
            (e₁ - e₂) = Model.unpackedToReal (.finite s₁ m₁ e₁ hm₁) / Model.unpackedToReal (.finite s₂ m₂ e₂ hm₂) :=
          Model.signedScaledRatToReal_eq_div_toReal ⟨Model.modelSignBit s₁, m₁, e₁⟩ ⟨Model.modelSignBit s₂, m₂, e₂⟩
        have hov := roundRatScaled_eq_nativeOverflow_of_le hfmt (Bool.xor (Model.modelSignBit s₁)
          (Model.modelSignBit s₂)) m₁ m₂ (e₁ - e₂) hden (by rw [hsq]; exact not_lt.1 hlt)
        rcases roundRatScaled_isFinite_or hfmt (Bool.xor (Model.modelSignBit s₁) (Model.modelSignBit s₂)) m₁ m₂
            (e₁ - e₂) hden with h | ⟨-, hb⟩
        · rw [hov, Model.isFinite_nativeOverflow hfmt] at h
          cases h
        · rw [hsq] at hb
          exact hle (lt_of_lt_of_le (Model.toReal_posMaxFinite_lt_bpow fmt) hb)
    have hinf : Model.ofModel fmt (UnpackedFloat.div (FloatFormat.toModel fmt) (.finite s₁ m₁ e₁ hm₁)
        (.finite s₂ m₂ e₂ hm₂)) = Model.ofModel fmt (.infinity (s₁ / s₂)) := by
      rw [hR] at hRf' ⊢
      exact ofModel_roundWithAccuracy_eq_infinity hfmt _ _ _ _ hRf'
    rw [hinf, Model.toEReal_ofModel_infinity fmt hfmt]
    have p1 := unpackedToReal_pos m₁ e₁ hm₁
    have n1 := unpackedToReal_neg m₁ e₁ hm₁
    have p2 := unpackedToReal_pos m₂ e₂ hm₂
    have n2 := unpackedToReal_neg m₂ e₂ hm₂
    cases s₁ <;> cases s₂
    · rw [ov_top fmt (div_pos_of_neg_of_neg n1 n2) hbig]; rfl
    · rw [ov_bot fmt (div_neg_of_neg_of_pos n1 p2) hbig]; rfl
    · rw [ov_bot fmt (div_neg_of_pos_of_neg p1 n2) hbig]; rfl
    · rw [ov_top fmt (div_pos p1 p2) hbig]; rfl

/-! ## D1 and the value on words -/

theorem isNaN_divWord_iff (x y : Model F) (hy0 : ¬ ∃ s, Model.toModel y = .zero s) :
    Model.isNaN (divWord x y) = true ↔
      (Model.isNaN x = true ∨ Model.isNaN y = true ∨
        ((∃ s, Model.toModel x = .infinity s) ∧ (∃ s, Model.toModel y = .infinity s))) := by
  unfold divWord
  cases hx : Model.isNaN x
  swap
  · rw [(isNaN_iff x).1 hx]
    exact ⟨fun _ => Or.inl rfl, fun _ => isNaN_ofModel_nan⟩
  cases hy : Model.isNaN y
  swap
  · have hu := (isNaN_iff y).1 hy
    rw [hu]
    refine ⟨fun _ => Or.inr (Or.inl rfl), fun _ => ?_⟩
    rcases class4 x hx with ⟨s, h⟩ | ⟨s, h⟩ | ⟨s, m, e, hm, h⟩ <;> rw [h] <;> exact isNaN_ofModel_nan
  rcases class4 y hy with ⟨s2, h2⟩ | ⟨s2, h2⟩ | ⟨s2, m2, e2, hm2, h2⟩
  · rcases class4 x hx with ⟨s1, h1⟩ | ⟨s1, h1⟩ | ⟨s1, m1, e1, hm1, h1⟩
    · rw [h1, h2]
      simp [UnpackedFloat.div, isNaN_ofModel_nan]
    · rw [h1, h2]
      simp [UnpackedFloat.div, isNaN_ofModel_zero]
    · rw [h1, h2]
      simp [UnpackedFloat.div, isNaN_ofModel_zero]
  · exact absurd ⟨s2, h2⟩ hy0
  · rcases class4 x hx with ⟨s1, h1⟩ | ⟨s1, h1⟩ | ⟨s1, m1, e1, hm1, h1⟩
    · rw [h1, h2]
      simp [UnpackedFloat.div]
    · rw [h1, h2]
      simp [UnpackedFloat.div, isNaN_ofModel_zero]
    · rw [h1, h2, isNaN_div_finite]
      simp

theorem toEReal_divWord (x y : Model F) (hx : Model.isNaN x = false) (hy : Model.isNaN y = false)
    (hy0 : ¬ ∃ s, Model.toModel y = .zero s) (hr : Model.isNaN (divWord x y) = false) :
    Model.toEReal (divWord x y) = G F (Model.toEReal x / Model.toEReal y) := by
  have hnan := hr
  unfold divWord at hnan ⊢
  rcases class4 y hy with ⟨s2, h2⟩ | ⟨s2, h2⟩ | ⟨s2, m2, e2, hm2, h2⟩
  · rcases class4 x hx with ⟨s1, h1⟩ | ⟨s1, h1⟩ | ⟨s1, m1, e1, hm1, h1⟩
    · rw [h1, h2] at hnan
      simp [UnpackedFloat.div, isNaN_ofModel_nan] at hnan
    · rw [toEReal_of_inf h2, div_sv, G_zero, h1, h2]
      exact toEReal_zero _
    · rw [toEReal_of_inf h2, div_sv, G_zero, h1, h2]
      exact toEReal_zero _
  · exact absurd ⟨s2, h2⟩ hy0
  · rcases class4 x hx with ⟨s1, h1⟩ | ⟨s1, h1⟩ | ⟨s1, m1, e1, hm1, h1⟩
    · rw [toEReal_of_inf h1, toEReal_of_finite h2, h1, h2, ← inf_div_fin, G_sv]
      exact toEReal_inf _
    · rw [toEReal_of_zero h1, EReal.zero_div, G_zero, h1, h2]
      exact toEReal_zero _
    · rw [toEReal_of_finite h1, toEReal_of_finite h2, h1, h2, toEReal_div_finite hF, ← EReal.coe_div, G_coe]

/-! ## The laws -/

theorem not_zero_of_key {b : BitVec 64} (h : Prim.key b ≠ 0) : ¬ ∃ s, Model.toModel (X b) = .zero s :=
  fun e => h ((key_zero b).2 e)

/-- D1. For a divisor with a nonzero key: NaN exactly for a NaN operand or for infinity over infinity. -/
theorem natDiv_nan_iff (x y : BitVec 64) (hy : Prim.key y ≠ 0) :
    Prim.isNaN (natDiv x y) = true ↔
      (Prim.isNaN x = true ∨ Prim.isNaN y = true ∨
        ((Prim.key x = Prim.TOPi ∨ Prim.key x = -Prim.TOPi) ∧ (Prim.key y = Prim.TOPi ∨ Prim.key y = -Prim.TOPi))) := by
  rw [natDiv_eq, isNaN_bridge, X_bitsOf, isNaN_divWord_iff _ _ (not_zero_of_key hy), isNaN_bridge x, isNaN_bridge y,
    key_inf, key_inf]

theorem natDiv_left (a b : BitVec 64) (hb : Prim.key b ≠ 0) (n : Prim.isNaN (natDiv a b) = false) :
    Model.isNaN (X a) = false := by
  cases h : Model.isNaN (X a)
  · rfl
  · rw [(natDiv_nan_iff a b hb).2 (Or.inl (by rw [isNaN_bridge, h]))] at n; cases n

theorem natDiv_right (a b : BitVec 64) (hb : Prim.key b ≠ 0) (n : Prim.isNaN (natDiv a b) = false) :
    Model.isNaN (X b) = false := by
  cases h : Model.isNaN (X b)
  · rfl
  · rw [(natDiv_nan_iff a b hb).2 (Or.inr (Or.inl (by rw [isNaN_bridge, h])))] at n; cases n

theorem toEReal_natDiv (a b : BitVec 64) (hb : Prim.key b ≠ 0) (n : Prim.isNaN (natDiv a b) = false) :
    Model.toEReal (X (natDiv a b)) = G F (Model.toEReal (X a) / Model.toEReal (X b)) := by
  have hr := n
  rw [natDiv_eq, isNaN_bridge, X_bitsOf] at hr
  rw [natDiv_eq, X_bitsOf,
    toEReal_divWord _ _ (natDiv_left a b hb n) (natDiv_right a b hb n) (not_zero_of_key hb) hr]

theorem natDiv_X (a b : BitVec 64) (n : Prim.isNaN (natDiv a b) = false) : Model.isNaN (X (natDiv a b)) = false := by
  rw [← isNaN_bridge]; exact n

/-- D2. Monotone in the numerator for a divisor with positive key. -/
theorem natDiv_mono_num (x x' y : BitVec 64) :
    Prim.isNaN (natDiv x y) = false → Prim.isNaN (natDiv x' y) = false →
      0 < Prim.key y → Prim.key x ≤ Prim.key x' → Prim.key (natDiv x y) ≤ Prim.key (natDiv x' y) := by
  intro n1 n2 hy h
  have hy0 : Prim.key y ≠ 0 := ne_of_gt hy
  rw [key_le_iff _ _ (natDiv_X _ _ n1) (natDiv_X _ _ n2), toEReal_natDiv _ _ hy0 n1, toEReal_natDiv _ _ hy0 n2]
  exact G_mono F (EReal.div_le_div_right_of_nonneg ((key_pos_iff y (natDiv_right x y hy0 n1)).1 hy).le
    ((key_le_iff x x' (natDiv_left x y hy0 n1) (natDiv_left x' y hy0 n2)).1 h))

/-- D3. Antitone in the numerator for a divisor with negative key. -/
theorem natDiv_anti_num (x x' y : BitVec 64) :
    Prim.isNaN (natDiv x y) = false → Prim.isNaN (natDiv x' y) = false →
      Prim.key y < 0 → Prim.key x ≤ Prim.key x' → Prim.key (natDiv x' y) ≤ Prim.key (natDiv x y) := by
  intro n1 n2 hy h
  have hy0 : Prim.key y ≠ 0 := ne_of_lt hy
  rw [key_le_iff _ _ (natDiv_X _ _ n2) (natDiv_X _ _ n1), toEReal_natDiv _ _ hy0 n1, toEReal_natDiv _ _ hy0 n2]
  exact G_mono F (EReal.div_le_div_right_of_nonpos ((key_neg_iff y (natDiv_right x y hy0 n1)).1 hy).le
    ((key_le_iff x x' (natDiv_left x y hy0 n1) (natDiv_left x' y hy0 n2)).1 h))

/-- Division by a larger divisor of the same sign: the step shared by D4 and D5. -/
theorem div_den_step (a b b' : EReal) (h : b'⁻¹ ≤ b⁻¹) :
    (0 ≤ a → a / b' ≤ a / b) ∧ (a ≤ 0 → a / b ≤ a / b') := by
  refine ⟨fun ha => ?_, fun ha => ?_⟩
  · rw [div_eq_mul_inv, div_eq_mul_inv]
    exact mul_le_mul_of_nonneg_left h ha
  · rw [div_eq_mul_inv, div_eq_mul_inv, mul_comm a, mul_comm a]
    exact EReal.mul_le_mul_of_nonpos_right h ha

/-- D4. For positive divisors, antitone in the divisor for a nonnegative numerator and monotone for a nonpositive
one. -/
theorem natDiv_den_pos (x y y' : BitVec 64) :
    Prim.isNaN (natDiv x y) = false → Prim.isNaN (natDiv x y') = false →
      0 < Prim.key y → Prim.key y ≤ Prim.key y' →
      (0 ≤ Prim.key x → Prim.key (natDiv x y') ≤ Prim.key (natDiv x y)) ∧
        (Prim.key x ≤ 0 → Prim.key (natDiv x y) ≤ Prim.key (natDiv x y')) := by
  intro n1 n2 hy hyy
  have hy0 : Prim.key y ≠ 0 := ne_of_gt hy
  have hy0' : Prim.key y' ≠ 0 := ne_of_gt (lt_of_lt_of_le hy hyy)
  have ny := natDiv_right x y hy0 n1
  have ny' := natDiv_right x y' hy0' n2
  have nx := natDiv_left x y hy0 n1
  have hb := (key_pos_iff y ny).1 hy
  have hbb := (key_le_iff y y' ny ny').1 hyy
  have hinv := EReal.inv_strictAntiOn.antitoneOn hb (lt_of_lt_of_le hb hbb) hbb
  have hs := div_den_step (Model.toEReal (X x)) _ _ hinv
  rw [key_le_iff _ _ (natDiv_X _ _ n2) (natDiv_X _ _ n1), key_le_iff _ _ (natDiv_X _ _ n1) (natDiv_X _ _ n2),
    toEReal_natDiv _ _ hy0 n1, toEReal_natDiv _ _ hy0' n2, key_nonneg_iff x nx, key_nonpos_iff x nx]
  exact ⟨fun h => G_mono F (hs.1 h), fun h => G_mono F (hs.2 h)⟩

/-- D5. For negative divisors, antitone in the divisor for a nonnegative numerator and monotone for a nonpositive
one. -/
theorem natDiv_den_neg (x y y' : BitVec 64) :
    Prim.isNaN (natDiv x y) = false → Prim.isNaN (natDiv x y') = false →
      Prim.key y ≤ Prim.key y' → Prim.key y' < 0 →
      (0 ≤ Prim.key x → Prim.key (natDiv x y') ≤ Prim.key (natDiv x y)) ∧
        (Prim.key x ≤ 0 → Prim.key (natDiv x y) ≤ Prim.key (natDiv x y')) := by
  intro n1 n2 hyy hy'
  have hy0 : Prim.key y ≠ 0 := ne_of_lt (lt_of_le_of_lt hyy hy')
  have hy0' : Prim.key y' ≠ 0 := ne_of_lt hy'
  have ny := natDiv_right x y hy0 n1
  have ny' := natDiv_right x y' hy0' n2
  have nx := natDiv_left x y hy0 n1
  have hb' := (key_neg_iff y' ny').1 hy'
  have hbb := (key_le_iff y y' ny ny').1 hyy
  have p1 : (0 : EReal) < -Model.toEReal (X y') := EReal.neg_pos.2 hb'
  have p2 : (0 : EReal) < -Model.toEReal (X y) := EReal.neg_pos.2 (lt_of_le_of_lt hbb hb')
  have hneg := EReal.inv_strictAntiOn.antitoneOn p1 p2 (EReal.neg_le_neg_iff.2 hbb)
  have hinv : (Model.toEReal (X y'))⁻¹ ≤ (Model.toEReal (X y))⁻¹ := by
    have e (a : EReal) : a⁻¹ = -(-a)⁻¹ := by rw [EReal.inv_neg, neg_neg]
    rw [e (Model.toEReal (X y')), e (Model.toEReal (X y)), EReal.neg_le_neg_iff]
    exact hneg
  have hs := div_den_step (Model.toEReal (X x)) _ _ hinv
  rw [key_le_iff _ _ (natDiv_X _ _ n2) (natDiv_X _ _ n1), key_le_iff _ _ (natDiv_X _ _ n1) (natDiv_X _ _ n2),
    toEReal_natDiv _ _ hy0 n1, toEReal_natDiv _ _ hy0' n2, key_nonneg_iff x nx, key_nonpos_iff x nx]
  exact ⟨fun h => G_mono F (hs.1 h), fun h => G_mono F (hs.2 h)⟩

end Rcsr.FloatLaws
