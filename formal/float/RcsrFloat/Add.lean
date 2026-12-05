import RcsrFloat.Adapted

/-!
The laws A1 to A3, S1 and S2 of `ArithLaws` for the addition and subtraction of Lean's `Float` on bit patterns.

Limits: the theorems are about Lean's logical model of `Float` (`Float.Model`); that the compiled operations equal
the model is not proven. `natAdd` and `natSub` read their operands with `Float.ofBits`, which maps every NaN pattern
to one NaN.
-/

namespace Rcsr.FloatLaws

open FloatLib.Floats.Formats.BinaryInterchange
open Float.Model (UnpackedFloat)

/-- The native addition on bit patterns. -/
def natAdd (a b : BitVec 64) : BitVec 64 := (Float.ofBits ⟨a⟩ + Float.ofBits ⟨b⟩).toBits.toBitVec

/-- The native subtraction on bit patterns. -/
def natSub (a b : BitVec 64) : BitVec 64 := (Float.ofBits ⟨a⟩ - Float.ofBits ⟨b⟩).toBits.toBitVec

/-- The FloatLib word of the sum of two words in Lean's model. -/
def sumWord (x y : Model F) : Model F :=
  Model.ofModel F (UnpackedFloat.add (FloatFormat.toModel F) (Model.toModel x) (Model.toModel y))

theorem natAdd_eq (x y : BitVec 64) : natAdd x y = bitsOf (sumWord (X x) (X y)) := by
  have hx := Model.unpack_pack_unpack (FloatFormat.toModel F) x
  have hy := Model.unpack_pack_unpack (FloatFormat.toModel F) y
  unfold natAdd sumWord bitsOf
  simp only [HAdd.hAdd, Add.add, Float.add, Float.ofBits, Float.toBits, Float.Model.add, Float.Model.ofBits,
    Float.Model.unpack, Float.Model.pack, Model.ofModel, Model.toModel, X, Model.ofBits, Model.toModelBits,
    Model.ofModelBits]
  rw [← hx, ← hy]
  rfl

theorem natSub_eq (x y : BitVec 64) :
    natSub x y = bitsOf (Model.ofModel F (UnpackedFloat.sub (FloatFormat.toModel F) (Model.toModel (X x))
      (Model.toModel (X y)))) := by
  have hx := Model.unpack_pack_unpack (FloatFormat.toModel F) x
  have hy := Model.unpack_pack_unpack (FloatFormat.toModel F) y
  unfold natSub bitsOf
  simp only [HSub.hSub, Sub.sub, Float.sub, Float.ofBits, Float.toBits, Float.Model.sub, Float.Model.ofBits,
    Float.Model.unpack, Float.Model.pack, Model.ofModel, Model.toModel, X, Model.ofBits, Model.toModelBits,
    Model.ofModelBits]
  rw [← hx, ← hy]
  rfl

/-- Subtraction is the addition of the operand with the flipped sign bit. -/
theorem natSub_eq_natAdd (x y : BitVec 64) : natSub x y = natAdd x (FlatBound.Interval.fneg y) := by
  rw [natSub_eq, natAdd_eq, sumWord, X_fneg, toModel_toggleSign, Model.unpacked_sub_eq_add_neg]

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

theorem toEReal_sumWord (x y : Model F) (hx : Model.isNaN x = false) (hy : Model.isNaN y = false)
    (hr : Model.isNaN (sumWord x y) = false) :
    Model.toEReal (sumWord x y) = G F (Model.toEReal x + Model.toEReal y) := by
  unfold sumWord at hr ⊢
  rcases class3 x hx with ⟨s1, h1, e1⟩ | ⟨f1, g1⟩ <;> rcases class3 y hy with ⟨s2, h2, e2⟩ | ⟨f2, g2⟩
  · rw [h1, h2, add_inf_inf] at hr ⊢
    rw [e1, e2]
    cases s1 <;> cases s2 <;> simp [toEReal_inf, sv, G, isNaN_ofModel_nan] at hr ⊢
  · rw [h1, add_inf_fin _ _ g2, e1, Model.toEReal_eq_coe_toReal_of_isFinite y f2]
    cases s1 <;> simp [toEReal_inf, sv, G]
  · rw [h2, add_fin_inf _ _ g1, e2, Model.toEReal_eq_coe_toReal_of_isFinite x f1]
    cases s2 <;> simp [toEReal_inf, sv, G]
  · obtain ⟨dx, hdx⟩ := Model.exists_toDyadic?_of_isFinite f1
    obtain ⟨dy, hdy⟩ := Model.exists_toDyadic?_of_isFinite f2
    have hsum := Model.toReal_addDyadic_of_toDyadic?_some hdx hdy
    have hadd : Model.add x y = Model.roundDyadic F (Model.addDyadic dx dy) := by
      simp [Model.Proof.add_eq_spec, Model.Spec.add, hdx, hdy]
    rw [← add_eq_ofModel_add x y g1 g2, hadd, toEReal_round hF, hsum,
      Model.toEReal_eq_coe_toReal_of_isFinite x f1, Model.toEReal_eq_coe_toReal_of_isFinite y f2,
      ← EReal.coe_add, G_coe]

/-! ## The laws -/

/-- A1. NaN exactly for a NaN operand or for infinities of opposite sign. -/
theorem natAdd_nan_iff (x y : BitVec 64) :
    Prim.isNaN (natAdd x y) = true ↔
      (Prim.isNaN x = true ∨ Prim.isNaN y = true ∨ (Prim.key x = Prim.TOPi ∧ Prim.key y = -Prim.TOPi) ∨
        (Prim.key x = -Prim.TOPi ∧ Prim.key y = Prim.TOPi)) := by
  rw [natAdd_eq, isNaN_bridge, X_bitsOf, isNaN_sumWord_iff, isNaN_bridge x, isNaN_bridge y, key_posInf, key_negInf,
    key_posInf, key_negInf]

theorem natAdd_left (a b : BitVec 64) (n : Prim.isNaN (natAdd a b) = false) : Model.isNaN (X a) = false := by
  cases h : Model.isNaN (X a)
  · rfl
  · rw [(natAdd_nan_iff a b).2 (Or.inl (by rw [isNaN_bridge, h]))] at n; cases n

theorem natAdd_right (a b : BitVec 64) (n : Prim.isNaN (natAdd a b) = false) : Model.isNaN (X b) = false := by
  cases h : Model.isNaN (X b)
  · rfl
  · rw [(natAdd_nan_iff a b).2 (Or.inr (Or.inl (by rw [isNaN_bridge, h])))] at n; cases n

theorem toEReal_natAdd (a b : BitVec 64) (n : Prim.isNaN (natAdd a b) = false) :
    Model.toEReal (X (natAdd a b)) = G F (Model.toEReal (X a) + Model.toEReal (X b)) := by
  have hr := n
  rw [natAdd_eq, isNaN_bridge, X_bitsOf] at hr
  rw [natAdd_eq, X_bitsOf, toEReal_sumWord _ _ (natAdd_left a b n) (natAdd_right a b n) hr]

/-- A2. Monotone in both operands on the key order, when no result is NaN. -/
theorem natAdd_mono (x x' y y' : BitVec 64) :
    Prim.isNaN (natAdd x y) = false → Prim.isNaN (natAdd x' y') = false →
      Prim.key x ≤ Prim.key x' → Prim.key y ≤ Prim.key y' →
      Prim.key (natAdd x y) ≤ Prim.key (natAdd x' y') := by
  intro n1 n2 h1 h2
  rw [key_le_iff _ _ (by rw [← isNaN_bridge]; exact n1) (by rw [← isNaN_bridge]; exact n2), toEReal_natAdd _ _ n1,
    toEReal_natAdd _ _ n2]
  exact G_mono F (add_le_add ((key_le_iff x x' (natAdd_left x y n1) (natAdd_left x' y' n2)).1 h1)
    ((key_le_iff y y' (natAdd_right x y n1) (natAdd_right x' y' n2)).1 h2))

/-- A3. Adding `+0.0` keeps the key of a non-NaN operand. -/
theorem natAdd_zero (x : BitVec 64) (hx : Prim.isNaN x = false) :
    Prim.key (natAdd x FlatBound.Interval.ZERO) = Prim.key x := by
  have n : Prim.isNaN (natAdd x FlatBound.Interval.ZERO) = false := by
    cases h : Prim.isNaN (natAdd x FlatBound.Interval.ZERO)
    · rfl
    · rcases (natAdd_nan_iff _ _).1 h with h | h | ⟨-, h⟩ | ⟨-, h⟩
      · rw [hx] at h; cases h
      · cases h
      · cases h
      · cases h
  have hx' : Model.isNaN (X x) = false := by rw [← isNaN_bridge]; exact hx
  rw [key_eq_iff _ _ (by rw [← isNaN_bridge]; exact n) hx', toEReal_natAdd _ _ n]
  have hz : Model.toEReal (X FlatBound.Interval.ZERO) = 0 := toEReal_X_zero
  rw [hz, add_zero, G_toEReal _ hx']

/-- S1. NaN exactly for a NaN operand or for infinities of the same sign. -/
theorem natSub_nan_iff (x y : BitVec 64) :
    Prim.isNaN (natSub x y) = true ↔
      (Prim.isNaN x = true ∨ Prim.isNaN y = true ∨ (Prim.key x = Prim.TOPi ∧ Prim.key y = Prim.TOPi) ∨
        (Prim.key x = -Prim.TOPi ∧ Prim.key y = -Prim.TOPi)) := by
  rw [natSub_eq_natAdd, natAdd_nan_iff, isNaN_fneg, key_fneg, neg_inj, neg_eq_iff_eq_neg]

/-- S2. Monotone in the first operand and antitone in the second, when no result is NaN. -/
theorem natSub_mono (x x' y y' : BitVec 64) :
    Prim.isNaN (natSub x y) = false → Prim.isNaN (natSub x' y') = false →
      Prim.key x ≤ Prim.key x' → Prim.key y' ≤ Prim.key y →
      Prim.key (natSub x y) ≤ Prim.key (natSub x' y') := by
  intro n1 n2 h1 h2
  rw [natSub_eq_natAdd] at n1 n2 ⊢
  rw [natSub_eq_natAdd]
  exact natAdd_mono _ _ _ _ n1 n2 h1 (by rw [key_fneg, key_fneg]; exact neg_le_neg h2)

end Rcsr.FloatLaws
