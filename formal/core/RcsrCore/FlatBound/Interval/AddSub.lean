import RcsrCore.FlatBound.Interval.Basic

/-! Soundness of `add` and `sub` of `rows.rs`. -/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim

/-- The shared three-way split of `finish_nan`. `hnan`: when the CPU value is NaN, an operand is NaN or `possible`
holds. `hpt`: with two point operands and `possible`, the CPU value is NaN. `hout`: without `possible`, a non-NaN
CPU value lies in `out`. -/
theorem finishNan_sound (out a b : RowIv) (possible : Bool) (x y r : W)
    (ha : Contains a x) (hb : Contains b y)
    (hprop : isNaN x = true ∨ isNaN y = true → isNaN r = true)
    (hnan : isNaN r = true → isNaN x = false → isNaN y = false → possible = true)
    (hpt : possible = true → isPoint a = true → isPoint b = true → isNaN x = false → isNaN y = false →
      isNaN r = true)
    (hout : possible = false → isNaN r = false → key out.lo ≤ key r ∧ key r ≤ key out.hi) :
    Contains (finishNan out a b possible) r := by
  obtain ⟨ha1, ha2, _⟩ := ha
  obtain ⟨hb1, hb2, _⟩ := hb
  unfold finishNan
  by_cases hc : joinNan a.nan b.nan = .certain
  · simp only [hc, ite_true]
    apply contains_nanRow
    rcases (joinNan_certain _ _).1 hc with h | h
    · exact hprop (Or.inl (ha2 h))
    · exact hprop (Or.inr (hb2 h))
  · simp only [hc, ite_false]
    cases hp : possible with
    | true =>
      simp only [ite_true]
      by_cases hpts : (isPoint a && isPoint b) = true
      · simp only [hpts, ite_true]
        simp only [Bool.and_eq_true] at hpts
        apply contains_nanRow
        cases hx : isNaN x with
        | true => exact hprop (Or.inl hx)
        | false =>
          cases hy : isNaN y with
          | true => exact hprop (Or.inr hy)
          | false => exact hpt hp hpts.1 hpts.2 hx hy
      · simp only [hpts]
        exact contains_full r
    | false =>
      simp only [Bool.false_eq_true, ite_false]
      refine ⟨fun hr hj => ?_, fun h => absurd h hc, fun hr => hout hp hr⟩
      have hj' := (joinNan_no _ _).1 hj
      cases hx : isNaN x with
      | true => exact ha1 hx hj'.1
      | false =>
        cases hy : isNaN y with
        | true => exact hb1 hy hj'.2
        | false => have := hnan hr hx hy; simp [hp] at this

theorem finishNan_wf (out a b : RowIv) (possible : Bool) (h : WF out) : WF (finishNan out a b possible) := by
  unfold finishNan
  split
  · exact wf_nanRow
  · split
    · split
      · exact wf_nanRow
      · exact wf_full
    · exact h

theorem wf_clean (x y : W) : WF ⟨cleanLo x, cleanHi y, .no⟩ := by
  unfold WF cleanLo cleanHi
  constructor
  · cases h : isNaN x <;> simp [h, consts_not_nan]
  · cases h : isNaN y <;> simp [h, consts_not_nan]

theorem add_sound (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W)
    (wa : WF a) (wb : WF b) (ha : Contains a x) (hb : Contains b y) :
    Contains (addIv O a b) (O.add x y) ∧ WF (addIv O a b) := by
  refine ⟨?_, finishNan_wf _ _ _ _ (wf_clean _ _)⟩
  obtain ⟨wal, wah⟩ := wa
  obtain ⟨wbl, wbh⟩ := wb
  have ha3 := ha.2.2
  have hb3 := hb.2.2
  unfold addIv
  apply finishNan_sound _ a b _ x y _ ha hb
  · intro h
    rw [L.add_nan_iff]
    rcases h with h | h
    · exact Or.inl h
    · exact Or.inr (Or.inl h)
  · intro hr hx hy
    obtain ⟨hax1, hax2⟩ := ha3 hx
    obtain ⟨hby1, hby2⟩ := hb3 hy
    have k1 := key_range a.hi wah; have k2 := key_range a.lo wal
    have k3 := key_range b.hi wbh; have k4 := key_range b.lo wbl
    rcases (L.add_nan_iff x y).1 hr with h | h | h | h
    · simp [hx] at h
    · simp [hy] at h
    · simp [feq, wal, wah, wbl, wbh, consts_not_nan, key_PINF, key_NINF]; left; omega
    · simp [feq, wal, wah, wbl, wbh, consts_not_nan, key_PINF, key_NINF]; right; omega
  · intro hp hpa hpb hx hy
    obtain ⟨hax1, hax2⟩ := ha3 hx
    obtain ⟨hby1, hby2⟩ := hb3 hy
    rw [L.add_nan_iff]
    simp [isPoint, feq, wal, wah, wbl, wbh, consts_not_nan, key_PINF, key_NINF] at hp hpa hpb
    right; right
    omega
  · intro hp hr
    have hx : isNaN x = false := by
      cases h : isNaN x with
      | false => rfl
      | true => rw [(L.add_nan_iff x y).2 (Or.inl h)] at hr; simp at hr
    have hy : isNaN y = false := by
      cases h : isNaN y with
      | false => rfl
      | true => rw [(L.add_nan_iff x y).2 (Or.inr (Or.inl h))] at hr; simp at hr
    obtain ⟨hax1, hax2⟩ := ha3 hx
    obtain ⟨hby1, hby2⟩ := hb3 hy
    have kx := key_range x hx; have ky := key_range y hy
    have k1 := key_range a.hi wah; have k2 := key_range a.lo wal
    have k3 := key_range b.hi wbh; have k4 := key_range b.lo wbl
    simp [feq, wal, wah, wbl, wbh, consts_not_nan, key_PINF, key_NINF] at hp
    have nn : ∀ p q : W, isNaN p = false → isNaN q = false →
        ¬(key p = TOPi ∧ key q = -TOPi) → ¬(key p = -TOPi ∧ key q = TOPi) → isNaN (O.add p q) = false := by
      intro p q hp' hq' h1 h2
      cases h : isNaN (O.add p q) with
      | false => rfl
      | true =>
        rcases (L.add_nan_iff p q).1 h with h | h | h | h
        · simp [hp'] at h
        · simp [hq'] at h
        · exact absurd h h1
        · exact absurd h h2
    have slo : isNaN (O.add a.lo b.lo) = false := nn _ _ wal wbl (by omega) (by omega)
    have shi : isNaN (O.add a.hi b.hi) = false := nn _ _ wah wbh (by omega) (by omega)
    simp only [cleanLo, cleanHi, slo, shi]
    exact ⟨L.add_mono _ _ _ _ slo hr hax1 hby1, L.add_mono _ _ _ _ hr shi hax2 hby2⟩

theorem sub_sound (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W)
    (wa : WF a) (wb : WF b) (ha : Contains a x) (hb : Contains b y) :
    Contains (subIv O a b) (O.sub x y) ∧ WF (subIv O a b) := by
  refine ⟨?_, finishNan_wf _ _ _ _ (wf_clean _ _)⟩
  obtain ⟨wal, wah⟩ := wa
  obtain ⟨wbl, wbh⟩ := wb
  have ha3 := ha.2.2
  have hb3 := hb.2.2
  unfold subIv
  apply finishNan_sound _ a b _ x y _ ha hb
  · intro h
    rw [L.sub_nan_iff]
    rcases h with h | h
    · exact Or.inl h
    · exact Or.inr (Or.inl h)
  · intro hr hx hy
    obtain ⟨hax1, hax2⟩ := ha3 hx
    obtain ⟨hby1, hby2⟩ := hb3 hy
    have k1 := key_range a.hi wah; have k2 := key_range a.lo wal
    have k3 := key_range b.hi wbh; have k4 := key_range b.lo wbl
    rcases (L.sub_nan_iff x y).1 hr with h | h | h | h
    · simp [hx] at h
    · simp [hy] at h
    · simp [feq, wal, wah, wbl, wbh, consts_not_nan, key_PINF, key_NINF]; left; omega
    · simp [feq, wal, wah, wbl, wbh, consts_not_nan, key_PINF, key_NINF]; right; omega
  · intro hp hpa hpb hx hy
    obtain ⟨hax1, hax2⟩ := ha3 hx
    obtain ⟨hby1, hby2⟩ := hb3 hy
    rw [L.sub_nan_iff]
    simp [isPoint, feq, wal, wah, wbl, wbh, consts_not_nan, key_PINF, key_NINF] at hp hpa hpb
    right; right
    omega
  · intro hp hr
    have hx : isNaN x = false := by
      cases h : isNaN x with
      | false => rfl
      | true => rw [(L.sub_nan_iff x y).2 (Or.inl h)] at hr; simp at hr
    have hy : isNaN y = false := by
      cases h : isNaN y with
      | false => rfl
      | true => rw [(L.sub_nan_iff x y).2 (Or.inr (Or.inl h))] at hr; simp at hr
    obtain ⟨hax1, hax2⟩ := ha3 hx
    obtain ⟨hby1, hby2⟩ := hb3 hy
    have kx := key_range x hx; have ky := key_range y hy
    have k1 := key_range a.hi wah; have k2 := key_range a.lo wal
    have k3 := key_range b.hi wbh; have k4 := key_range b.lo wbl
    simp [feq, wal, wah, wbl, wbh, consts_not_nan, key_PINF, key_NINF] at hp
    have nn : ∀ p q : W, isNaN p = false → isNaN q = false →
        ¬(key p = TOPi ∧ key q = TOPi) → ¬(key p = -TOPi ∧ key q = -TOPi) → isNaN (O.sub p q) = false := by
      intro p q hp' hq' h1 h2
      cases h : isNaN (O.sub p q) with
      | false => rfl
      | true =>
        rcases (L.sub_nan_iff p q).1 h with h | h | h | h
        · simp [hp'] at h
        · simp [hq'] at h
        · exact absurd h h1
        · exact absurd h h2
    have slo : isNaN (O.sub a.lo b.hi) = false := nn _ _ wal wbh (by omega) (by omega)
    have shi : isNaN (O.sub a.hi b.lo) = false := nn _ _ wah wbl (by omega) (by omega)
    simp only [cleanLo, cleanHi, slo, shi]
    exact ⟨L.sub_mono _ _ _ _ slo hr hax1 hby2, L.sub_mono _ _ _ _ hr shi hax2 hby1⟩

end Rcsr.FlatBound.Interval
