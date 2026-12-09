import RcsrFloat.Basic

/-!
The value of a rounded result as a monotone function of the exact extended-real result: `ov` applies the overflow
rule to a rounded real, `G` extends it to `⊤` and `⊥`. The lemmas are stated over a format variable and used at
`binary64` last, because unification with the concrete format unfolds `Model.posMaxFinite` too far.

Limits: round to nearest, ties to even (`Model.roundAt` with its default mode) only.
-/

namespace Rcsr.FloatLaws

open FloatLib.Floats.Formats.BinaryInterchange
open Float.Model (UnpackedFloat)

/-- The overflow rule on a rounded real. -/
noncomputable def ov (fmt : FloatFormat) (q : ℝ) : EReal :=
  if Model.toReal (Model.posMaxFinite fmt) < q then ⊤
  else if q < -Model.toReal (Model.posMaxFinite fmt) then ⊥ else (q : EReal)

/-- The value of a result as a function of the exact extended-real result. -/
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

theorem G_top (fmt : FloatFormat) : G fmt ⊤ = ⊤ := by simp [G]

theorem G_bot (fmt : FloatFormat) : G fmt ⊥ = ⊥ := by simp [G]

theorem posMax_nonneg (fmt : FloatFormat) : 0 ≤ Model.toReal (Model.posMaxFinite fmt) :=
  (abs_nonneg _).trans (Model.abs_toReal_le_posMaxFinite_of_isFinite _ (Model.isFinite_posMaxFinite fmt))

theorem ov_of_abs_le (fmt : FloatFormat) {q : ℝ} (h : |q| ≤ Model.toReal (Model.posMaxFinite fmt)) :
    ov fmt q = (q : EReal) := by
  have hb := abs_le.1 h
  have h1 : ¬ Model.toReal (Model.posMaxFinite fmt) < q := by linarith
  have h2 : ¬ q < -Model.toReal (Model.posMaxFinite fmt) := by linarith
  simp only [ov, h1, h2, ite_false]

theorem ov_neg (fmt : FloatFormat) (q : ℝ) : ov fmt (-q) = -ov fmt q := by
  have hM := posMax_nonneg fmt
  unfold ov
  by_cases h1 : Model.toReal (Model.posMaxFinite fmt) < q
  · have h2 : ¬ Model.toReal (Model.posMaxFinite fmt) < -q := by linarith
    have h3 : -q < -Model.toReal (Model.posMaxFinite fmt) := by linarith
    simp [h1, h2, h3]
  · by_cases h4 : q < -Model.toReal (Model.posMaxFinite fmt)
    · have h5 : Model.toReal (Model.posMaxFinite fmt) < -q := by linarith
      simp [h1, h4, h5]
    · have h5 : ¬ Model.toReal (Model.posMaxFinite fmt) < -q := by linarith
      have h6 : ¬ -q < -Model.toReal (Model.posMaxFinite fmt) := by linarith
      simp [h1, h4, h5, h6]

theorem G_neg (fmt : FloatFormat) (s : EReal) : G fmt (-s) = -G fmt s := by
  induction s using EReal.rec with
  | bot => simp [G]
  | top => simp [G]
  | coe r =>
    rw [← EReal.coe_neg, G_coe, G_coe, Model.roundAt_neg, ov_neg]
    rfl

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

/-- A rounded dyadic, overflow included, is `ov` of the rounded real. -/
theorem toEReal_round {fmt : FloatFormat} (hfmt : fmt.isIEEE = true) (d : FloatLib.Numerics.Dyadic) :
    Model.toEReal (Model.roundDyadic fmt d) = ov fmt (Model.roundAt fmt d.toReal) := by
  have hM := posMax_nonneg fmt
  obtain ⟨hfin, hov⟩ := Model.roundDyadic_spec fmt d
  have hno := Model.nativeOverflow_eq_signedInf_of_isIEEE fmt hfmt d.negative
  rcases le_or_gt |Model.roundAt fmt d.toReal| (Model.toReal (Model.posMaxFinite fmt)) with h | hlt
  · obtain ⟨hf, hr⟩ := hfin h
    rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hf, hr, ov_of_abs_le fmt h]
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

/-- The extended real of an infinity with sign `s`. -/
noncomputable def sv (s : UnpackedFloat.Sign) : EReal := if s = .negative then ⊥ else ⊤

theorem G_sv (fmt : FloatFormat) (s : UnpackedFloat.Sign) : G fmt (sv s) = sv s := by
  cases s
  · exact G_bot fmt
  · exact G_top fmt

theorem sv_mul (s₁ s₂ : UnpackedFloat.Sign) : sv s₁ * sv s₂ = sv (s₁ * s₂) := by
  cases s₁ <;> cases s₂ <;> rfl

theorem sv_neg (s : UnpackedFloat.Sign) : sv (-s) = -sv s := by
  cases s <;> rfl

theorem toEReal_inf (s : UnpackedFloat.Sign) : Model.toEReal (Model.ofModel F (.infinity s)) = sv s := by
  rw [Model.toEReal_ofModel_infinity F hF s]
  cases s <;> rfl

theorem toEReal_zero (s : UnpackedFloat.Sign) : Model.toEReal (Model.ofModel F (.zero s)) = 0 :=
  Model.toEReal_ofModel_zero F (FloatFormat.supportsSignedZero_eq_true_of_isIEEE F hF) s

/-- `G` fixes the value of every non-NaN word. -/
theorem G_toEReal (x : Model F) (hx : Model.isNaN x = false) : G F (Model.toEReal x) = Model.toEReal x := by
  rcases class3 x hx with ⟨s, -, e⟩ | ⟨f, -⟩
  · rw [e, toEReal_inf, G_sv]
  · rw [Model.toEReal_eq_coe_toReal_of_isFinite x f, G_coe, Model.roundAt_toReal_eq x f,
      ov_of_abs_le F (Model.abs_toReal_le_posMaxFinite_of_isFinite x f)]

/-- The value of a word with a finite unpacked model is its real value. -/
theorem toEReal_finite (x : Model F) (hx : Model.isNaN x = false) (g : (Model.toModel x).isFinite = true) :
    Model.toEReal x = (Model.toReal x : EReal) := by
  rcases class3 x hx with ⟨s, h, -⟩ | ⟨f, -⟩
  · rw [h] at g; cases g
  · exact Model.toEReal_eq_coe_toReal_of_isFinite x f

/-! ## Unpacked classes -/

theorem isNaN_eq (x : Model F) : Model.isNaN x = (Model.toModel x).isNaN := by
  cases h : Model.isNaN x
  · cases hu : Model.toModel x <;> first | rfl | (rw [(isNaN_iff x).2 hu] at h; cases h)
  · rw [(isNaN_iff x).1 h]; rfl

/-- The unpacked classes of a non-NaN word. -/
theorem class4 (x : Model F) (hx : Model.isNaN x = false) :
    (∃ s, Model.toModel x = .infinity s) ∨ (∃ s, Model.toModel x = .zero s) ∨
      (∃ s m e h, Model.toModel x = .finite s m e h) := by
  cases hu : Model.toModel x with
  | notANumber => rw [(isNaN_iff x).2 hu] at hx; cases hx
  | infinity s => exact Or.inl ⟨s, rfl⟩
  | zero s => exact Or.inr (Or.inl ⟨s, rfl⟩)
  | finite s m e h => exact Or.inr (Or.inr ⟨s, m, e, h, rfl⟩)

theorem not_nan_of {x : Model F} {u : UnpackedFloat} (h : Model.toModel x = u) (hu : u.isNaN = false) :
    Model.isNaN x = false := by
  rw [isNaN_eq, h, hu]

theorem toEReal_of_inf {x : Model F} {s : UnpackedFloat.Sign} (h : Model.toModel x = .infinity s) :
    Model.toEReal x = sv s := by
  rw [← canon x (not_nan_of h rfl), h, toEReal_inf]

theorem toEReal_of_zero {x : Model F} {s : UnpackedFloat.Sign} (h : Model.toModel x = .zero s) :
    Model.toEReal x = 0 := by
  rw [← canon x (not_nan_of h rfl), h, toEReal_zero]

theorem toEReal_of_finite {x : Model F} {s : UnpackedFloat.Sign} {m : Nat} {e : Int} {hm : 0 < m}
    (h : Model.toModel x = .finite s m e hm) :
    Model.toEReal x = ((Model.unpackedToReal (.finite s m e hm) : ℝ) : EReal) := by
  rw [toEReal_finite x (not_nan_of h rfl) (by rw [h]; rfl), Model.toReal_eq_unpackedToReal_toModel hF x, h]

theorem unpackedToReal_pos (m : Nat) (e : Int) (hm : 0 < m) :
    0 < Model.unpackedToReal (.finite .positive m e hm) := by
  rw [Model.unpackedToReal_finite]
  have hb := Model.bpow_pos e
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  simp only [Model.modelSignBit, Bool.false_eq_true, ite_false, one_mul]
  exact mul_pos hm' hb

theorem unpackedToReal_neg (m : Nat) (e : Int) (hm : 0 < m) :
    Model.unpackedToReal (.finite .negative m e hm) < 0 := by
  rw [Model.unpackedToReal_finite]
  have hb := Model.bpow_pos e
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  simp only [Model.modelSignBit, ite_true]
  nlinarith

theorem G_zero (fmt : FloatFormat) : G fmt 0 = 0 := by
  rw [← EReal.coe_zero, G_coe, Model.roundAt_zero, ov_of_abs_le fmt (by rw [abs_zero]; exact posMax_nonneg fmt)]

/-! ## Signed infinities -/

theorem inf_mul_fin (s₁ s₂ : UnpackedFloat.Sign) (m : Nat) (e : Int) (hm : 0 < m) :
    sv (s₁ * s₂) = sv s₁ * ((Model.unpackedToReal (.finite s₂ m e hm) : ℝ) : EReal) := by
  have hp := unpackedToReal_pos m e hm
  have hn := unpackedToReal_neg m e hm
  cases s₁ <;> cases s₂
  · exact (EReal.bot_mul_of_neg (EReal.coe_neg'.2 hn)).symm
  · exact (EReal.bot_mul_of_pos (EReal.coe_pos.2 hp)).symm
  · exact (EReal.top_mul_of_neg (EReal.coe_neg'.2 hn)).symm
  · exact (EReal.top_mul_of_pos (EReal.coe_pos.2 hp)).symm

theorem fin_mul_inf (s₁ s₂ : UnpackedFloat.Sign) (m : Nat) (e : Int) (hm : 0 < m) :
    sv (s₁ * s₂) = ((Model.unpackedToReal (.finite s₁ m e hm) : ℝ) : EReal) * sv s₂ := by
  rw [mul_comm, ← inf_mul_fin]
  cases s₁ <;> cases s₂ <;> rfl

theorem inf_div_fin (s₁ s₂ : UnpackedFloat.Sign) (m : Nat) (e : Int) (hm : 0 < m) :
    sv (s₁ / s₂) = sv s₁ / ((Model.unpackedToReal (.finite s₂ m e hm) : ℝ) : EReal) := by
  have hp := unpackedToReal_pos m e hm
  have hn := unpackedToReal_neg m e hm
  cases s₁ <;> cases s₂
  · exact (EReal.bot_div_of_neg_ne_bot (EReal.coe_neg'.2 hn) (EReal.coe_ne_bot _)).symm
  · exact (EReal.bot_div_of_pos_ne_top (EReal.coe_pos.2 hp) (EReal.coe_ne_top _)).symm
  · exact (EReal.top_div_of_neg_ne_bot (EReal.coe_neg'.2 hn) (EReal.coe_ne_bot _)).symm
  · exact (EReal.top_div_of_pos_ne_top (EReal.coe_pos.2 hp) (EReal.coe_ne_top _)).symm

theorem div_sv (a : EReal) (s : UnpackedFloat.Sign) : a / sv s = 0 := by
  cases s
  · exact EReal.div_bot
  · exact EReal.div_top

theorem ov_top (fmt : FloatFormat) {q : ℝ} (hq : 0 < q)
    (hb : Model.toReal (Model.posMaxFinite fmt) < |Model.roundAt fmt q|) : ov fmt (Model.roundAt fmt q) = ⊤ := by
  have h0 := Model.roundAt_mono fmt hq.le
  rw [Model.roundAt_zero] at h0
  rw [abs_of_nonneg h0] at hb
  simp [ov, hb]

theorem ov_bot (fmt : FloatFormat) {q : ℝ} (hq : q < 0)
    (hb : Model.toReal (Model.posMaxFinite fmt) < |Model.roundAt fmt q|) : ov fmt (Model.roundAt fmt q) = ⊥ := by
  have hM := posMax_nonneg fmt
  have h0 := Model.roundAt_mono fmt hq.le
  rw [Model.roundAt_zero] at h0
  rw [abs_of_nonpos h0] at hb
  have h1 : ¬ Model.toReal (Model.posMaxFinite fmt) < Model.roundAt fmt q := by linarith
  have h2 : Model.roundAt fmt q < -Model.toReal (Model.posMaxFinite fmt) := by linarith
  simp [ov, h1, h2]

end Rcsr.FloatLaws
