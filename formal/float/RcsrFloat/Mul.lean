import RcsrFloat.Add

/-!
The laws M1 to M6 of `ArithLaws` for the multiplication of Lean's `Float` on bit patterns.

Limits: the theorems are about Lean's logical model of `Float` (`Float.Model`); that the compiled multiplication
equals the model is not proven. `natMul` reads its operands with `Float.ofBits`, which maps every NaN pattern to one
NaN.
-/

namespace Rcsr.FloatLaws

open FloatLib.Floats.Formats.BinaryInterchange
open Float.Model (UnpackedFloat)

/-- The native multiplication on bit patterns. -/
def natMul (a b : BitVec 64) : BitVec 64 := (Float.ofBits ⟨a⟩ * Float.ofBits ⟨b⟩).toBits.toBitVec

/-- The FloatLib word of the product of two words in Lean's model. -/
def mulWord (x y : Model F) : Model F :=
  Model.ofModel F (UnpackedFloat.mul (FloatFormat.toModel F) (Model.toModel x) (Model.toModel y))

theorem natMul_eq (x y : BitVec 64) : natMul x y = bitsOf (mulWord (X x) (X y)) := by
  have hx := Model.unpack_pack_unpack (FloatFormat.toModel F) x
  have hy := Model.unpack_pack_unpack (FloatFormat.toModel F) y
  unfold natMul mulWord bitsOf
  simp only [HMul.hMul, Mul.mul, Float.mul, Float.ofBits, Float.toBits, Float.Model.mul, Float.Model.ofBits,
    Float.Model.unpack, Float.Model.pack, Model.ofModel, Model.toModel, X, Model.ofBits, Model.toModelBits,
    Model.ofModelBits]
  rw [← hx, ← hy]
  rfl

/-! ## M1 on words -/

theorem isNaN_mulWord_iff (x y : Model F) :
    Model.isNaN (mulWord x y) = true ↔
      (Model.isNaN x = true ∨ Model.isNaN y = true ∨
        ((∃ s, Model.toModel x = .zero s) ∧ (∃ s, Model.toModel y = .infinity s)) ∨
        ((∃ s, Model.toModel x = .infinity s) ∧ (∃ s, Model.toModel y = .zero s))) := by
  unfold mulWord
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
  rcases class4 x hx with ⟨s1, h1⟩ | ⟨s1, h1⟩ | ⟨s1, m1, e1, hm1, h1⟩ <;>
    rcases class4 y hy with ⟨s2, h2⟩ | ⟨s2, h2⟩ | ⟨s2, m2, e2, hm2, h2⟩
  · rw [h1, h2]
    simp [UnpackedFloat.mul]
  · rw [h1, h2]
    simp [UnpackedFloat.mul, isNaN_ofModel_nan]
  · rw [h1, h2]
    simp [UnpackedFloat.mul]
  · rw [h1, h2]
    simp [UnpackedFloat.mul, isNaN_ofModel_nan]
  · rw [h1, h2]
    simp [UnpackedFloat.mul, isNaN_ofModel_zero]
  · rw [h1, h2]
    simp [UnpackedFloat.mul, isNaN_ofModel_zero]
  · rw [h1, h2]
    simp [UnpackedFloat.mul]
  · rw [h1, h2]
    simp [UnpackedFloat.mul, isNaN_ofModel_zero]
  · rw [ofModel_mul_finite hF x y h1 h2, Model.isNaN_roundDyadic_eq_false F _ hF, h1, h2]
    simp

/-! ## M2 on words -/

theorem toEReal_mulWord (x y : Model F) (hx : Model.isNaN x = false) (hy : Model.isNaN y = false)
    (hr : Model.isNaN (mulWord x y) = false) :
    Model.toEReal (mulWord x y) = G F (Model.toEReal x * Model.toEReal y) := by
  have hnan := hr
  unfold mulWord at hnan ⊢
  rcases class4 x hx with ⟨s1, h1⟩ | ⟨s1, h1⟩ | ⟨s1, m1, e1, hm1, h1⟩ <;>
    rcases class4 y hy with ⟨s2, h2⟩ | ⟨s2, h2⟩ | ⟨s2, m2, e2, hm2, h2⟩
  · rw [toEReal_of_inf h1, toEReal_of_inf h2, h1, h2, sv_mul, G_sv]
    exact toEReal_inf _
  · rw [h1, h2] at hnan
    simp [UnpackedFloat.mul, isNaN_ofModel_nan] at hnan
  · rw [toEReal_of_inf h1, toEReal_of_finite h2, h1, h2, ← inf_mul_fin, G_sv]
    exact toEReal_inf _
  · rw [h1, h2] at hnan
    simp [UnpackedFloat.mul, isNaN_ofModel_nan] at hnan
  · rw [toEReal_of_zero h1, zero_mul, G_zero, h1, h2]
    exact toEReal_zero _
  · rw [toEReal_of_zero h1, zero_mul, G_zero, h1, h2]
    exact toEReal_zero _
  · rw [toEReal_of_finite h1, toEReal_of_inf h2, h1, h2, ← fin_mul_inf, G_sv]
    exact toEReal_inf _
  · rw [toEReal_of_zero h2, mul_zero, G_zero, h1, h2]
    exact toEReal_zero _
  · have hdx : Model.toDyadic? x = some ⟨Model.modelSignBit s1, m1, e1⟩ := by
      rw [Model.toDyadic?_ieee_eq_model F hF x, h1]; rfl
    have hdy : Model.toDyadic? y = some ⟨Model.modelSignBit s2, m2, e2⟩ := by
      rw [Model.toDyadic?_ieee_eq_model F hF y, h2]; rfl
    have hprod := Model.toReal_mulDyadic_of_toDyadic?_some hdx hdy
    rw [ofModel_mul_finite hF x y h1 h2, toEReal_round hF, hprod,
      toEReal_finite x hx (by rw [h1]; rfl), toEReal_finite y hy (by rw [h2]; rfl), ← EReal.coe_mul, G_coe]

/-! ## The laws -/

/-- M1. NaN exactly for a NaN operand or for zero times infinity. -/
theorem natMul_nan_iff (x y : BitVec 64) :
    Prim.isNaN (natMul x y) = true ↔
      (Prim.isNaN x = true ∨ Prim.isNaN y = true ∨
        (Prim.key x = 0 ∧ (Prim.key y = Prim.TOPi ∨ Prim.key y = -Prim.TOPi)) ∨
        ((Prim.key x = Prim.TOPi ∨ Prim.key x = -Prim.TOPi) ∧ Prim.key y = 0)) := by
  rw [natMul_eq, isNaN_bridge, X_bitsOf, isNaN_mulWord_iff, isNaN_bridge x, isNaN_bridge y, key_zero, key_zero,
    key_inf, key_inf]

theorem natMul_left (a b : BitVec 64) (n : Prim.isNaN (natMul a b) = false) : Model.isNaN (X a) = false := by
  cases h : Model.isNaN (X a)
  · rfl
  · rw [(natMul_nan_iff a b).2 (Or.inl (by rw [isNaN_bridge, h]))] at n; cases n

theorem natMul_right (a b : BitVec 64) (n : Prim.isNaN (natMul a b) = false) : Model.isNaN (X b) = false := by
  cases h : Model.isNaN (X b)
  · rfl
  · rw [(natMul_nan_iff a b).2 (Or.inr (Or.inl (by rw [isNaN_bridge, h])))] at n; cases n

theorem toEReal_natMul (a b : BitVec 64) (n : Prim.isNaN (natMul a b) = false) :
    Model.toEReal (X (natMul a b)) = G F (Model.toEReal (X a) * Model.toEReal (X b)) := by
  have hr := n
  rw [natMul_eq, isNaN_bridge, X_bitsOf] at hr
  rw [natMul_eq, X_bitsOf, toEReal_mulWord _ _ (natMul_left a b n) (natMul_right a b n) hr]

theorem natMul_X (a b : BitVec 64) (n : Prim.isNaN (natMul a b) = false) : Model.isNaN (X (natMul a b)) = false := by
  rw [← isNaN_bridge]; exact n

/-- M2. Monotone in the left operand for a right operand with nonnegative key. -/
theorem natMul_mono_left (x x' y : BitVec 64) :
    Prim.isNaN (natMul x y) = false → Prim.isNaN (natMul x' y) = false →
      0 ≤ Prim.key y → Prim.key x ≤ Prim.key x' → Prim.key (natMul x y) ≤ Prim.key (natMul x' y) := by
  intro n1 n2 hy h
  rw [key_le_iff _ _ (natMul_X _ _ n1) (natMul_X _ _ n2), toEReal_natMul _ _ n1, toEReal_natMul _ _ n2]
  exact G_mono F (mul_le_mul_of_nonneg_right ((key_le_iff x x' (natMul_left x y n1) (natMul_left x' y n2)).1 h)
    ((key_nonneg_iff y (natMul_right x y n1)).1 hy))

/-- M3. Antitone in the left operand for a right operand with nonpositive key. -/
theorem natMul_anti_left (x x' y : BitVec 64) :
    Prim.isNaN (natMul x y) = false → Prim.isNaN (natMul x' y) = false →
      Prim.key y ≤ 0 → Prim.key x ≤ Prim.key x' → Prim.key (natMul x' y) ≤ Prim.key (natMul x y) := by
  intro n1 n2 hy h
  rw [key_le_iff _ _ (natMul_X _ _ n2) (natMul_X _ _ n1), toEReal_natMul _ _ n1, toEReal_natMul _ _ n2]
  exact G_mono F (EReal.mul_le_mul_of_nonpos_right
    ((key_le_iff x x' (natMul_left x y n1) (natMul_left x' y n2)).1 h) ((key_nonpos_iff y (natMul_right x y n1)).1 hy))

/-- M4. Commutative, NaN result included. -/
theorem natMul_comm (x y : BitVec 64) :
    Prim.isNaN (natMul x y) = Prim.isNaN (natMul y x) ∧
      (Prim.isNaN (natMul x y) = false → Prim.key (natMul x y) = Prim.key (natMul y x)) := by
  have hn : Prim.isNaN (natMul x y) = Prim.isNaN (natMul y x) := by
    rw [Bool.eq_iff_iff, natMul_nan_iff, natMul_nan_iff]
    tauto
  refine ⟨hn, fun n1 => ?_⟩
  have n2 : Prim.isNaN (natMul y x) = false := hn ▸ n1
  rw [key_eq_iff _ _ (natMul_X _ _ n1) (natMul_X _ _ n2), toEReal_natMul _ _ n1, toEReal_natMul _ _ n2, mul_comm]

/-- M5. A square of a non-NaN operand is not NaN and has a nonnegative key. -/
theorem natMul_self_nonneg (x : BitVec 64) (hx : Prim.isNaN x = false) :
    Prim.isNaN (natMul x x) = false ∧ 0 ≤ Prim.key (natMul x x) := by
  have hT : Prim.TOPi ≠ 0 := by decide
  have n : Prim.isNaN (natMul x x) = false := by
    cases h : Prim.isNaN (natMul x x)
    · rfl
    · rcases (natMul_nan_iff x x).1 h with h | h | ⟨h0, h1 | h1⟩ | ⟨h1 | h1, h0⟩
      · rw [hx] at h; cases h
      · rw [hx] at h; cases h
      · exact absurd (h1.symm.trans h0) hT
      · rw [h0] at h1; omega
      · exact absurd (h1.symm.trans h0) hT
      · rw [h0] at h1; omega
  refine ⟨n, ?_⟩
  rw [key_nonneg_iff _ (natMul_X _ _ n), toEReal_natMul _ _ n, ← G_zero F]
  apply G_mono
  rcases le_total 0 (Model.toEReal (X x)) with h | h
  · exact mul_nonneg h h
  · have := EReal.mul_le_mul_of_nonpos_right h h
    rwa [zero_mul] at this

theorem toEReal_fneg (b : BitVec 64) (hb : Model.isNaN (X b) = false) :
    Model.toEReal (X (FlatBound.Interval.fneg b)) = -Model.toEReal (X b) := by
  have ht := toModel_toggleSign (X b)
  rw [← X_fneg] at ht
  rcases class4 (X b) hb with ⟨s, h⟩ | ⟨s, h⟩ | ⟨s, m, e, hm, h⟩
  · rw [h] at ht
    rw [toEReal_of_inf ht, toEReal_of_inf h]
    exact sv_neg s
  · rw [h] at ht
    rw [toEReal_of_zero ht, toEReal_of_zero h, neg_zero]
  · rw [h] at ht
    rw [toEReal_of_finite ht, toEReal_of_finite h, ← EReal.coe_neg, Model.unpackedToReal_finite,
      Model.unpackedToReal_finite]
    cases s <;> simp [Model.modelSignBit]

/-- M6. Flipping the sign of the left operand negates the key of the product. -/
theorem natMul_neg (x y : BitVec 64) :
    Prim.isNaN (natMul (FlatBound.Interval.fneg x) y) = Prim.isNaN (natMul x y) ∧
      (Prim.isNaN (natMul x y) = false →
        Prim.key (natMul (FlatBound.Interval.fneg x) y) = -Prim.key (natMul x y)) := by
  have hn : Prim.isNaN (natMul (FlatBound.Interval.fneg x) y) = Prim.isNaN (natMul x y) := by
    rw [Bool.eq_iff_iff, natMul_nan_iff, natMul_nan_iff, isNaN_fneg, key_fneg, neg_eq_zero, neg_inj,
      neg_eq_iff_eq_neg]
    tauto
  refine ⟨hn, fun n1 => ?_⟩
  have n2 : Prim.isNaN (natMul (FlatBound.Interval.fneg x) y) = false := hn.trans n1
  have n3 : Model.isNaN (X (FlatBound.Interval.fneg (natMul x y))) = false := by
    rw [← isNaN_bridge, isNaN_fneg]; exact n1
  rw [← key_fneg, key_eq_iff _ _ (natMul_X _ _ n2) n3, toEReal_fneg _ (natMul_X _ _ n1), toEReal_natMul _ _ n2,
    toEReal_natMul _ _ n1, toEReal_fneg _ (natMul_left x y n1), EReal.neg_mul, G_neg]

end Rcsr.FloatLaws
