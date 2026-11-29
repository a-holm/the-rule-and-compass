import RcsrCore.FlatBound.Interval.AddSub
import RcsrCore.FlatBound.Interval.Unary

/-! Soundness of `corners` and `mul` of `rows.rs`. -/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim

/-- `corners` returns non-NaN endpoints for every `f`. -/
theorem corners_wf (O : Ops) (L : ArithLaws O) (a b : RowIv) (f : W → W → W) :
    isNaN (corners O a b f).1 = false ∧ isNaN (corners O a b f).2 = false := by
  have k := consts_not_nan
  unfold corners
  by_cases h : (isNaN (f a.lo b.lo) || isNaN (f a.lo b.hi) || isNaN (f a.hi b.lo) || isNaN (f a.hi b.hi)) = true
  · simp only [h, ite_true]; exact ⟨k.2.1, k.1⟩
  · simp only [h]
    simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at h
    obtain ⟨⟨⟨h0, h1⟩, h2⟩, h3⟩ := h
    have m0 := L.min_key PINF _ k.1 h0
    have m1 := L.min_key _ _ m0.1 h1
    have m2 := L.min_key _ _ m1.1 h2
    have m3 := L.min_key _ _ m2.1 h3
    have x0 := L.max_key NINF _ k.2.1 h0
    have x1 := L.max_key _ _ x0.1 h1
    have x2 := L.max_key _ _ x1.1 h2
    have x3 := L.max_key _ _ x2.1 h3
    exact ⟨m3.1, x3.1⟩

/-- With four non-NaN corners, `corners` returns their smallest and largest key. -/
theorem corners_keys (O : Ops) (L : ArithLaws O) (a b : RowIv) (f : W → W → W)
    (h0 : isNaN (f a.lo b.lo) = false) (h1 : isNaN (f a.lo b.hi) = false)
    (h2 : isNaN (f a.hi b.lo) = false) (h3 : isNaN (f a.hi b.hi) = false) :
    key (corners O a b f).1 = min (min (min (key (f a.lo b.lo)) (key (f a.lo b.hi))) (key (f a.hi b.lo)))
        (key (f a.hi b.hi)) ∧
      key (corners O a b f).2 = max (max (max (key (f a.lo b.lo)) (key (f a.lo b.hi))) (key (f a.hi b.lo)))
        (key (f a.hi b.hi)) := by
  have k := consts_not_nan
  have r0 := key_range _ h0
  have m0 := L.min_key PINF _ k.1 h0
  have m1 := L.min_key _ _ m0.1 h1
  have m2 := L.min_key _ _ m1.1 h2
  have m3 := L.min_key _ _ m2.1 h3
  have x0 := L.max_key NINF _ k.2.1 h0
  have x1 := L.max_key _ _ x0.1 h1
  have x2 := L.max_key _ _ x1.1 h2
  have x3 := L.max_key _ _ x2.1 h3
  simp only [corners, h0, h1, h2, h3, Bool.or_self, Bool.false_eq_true, ite_false]
  rw [m3.2, m2.2, m1.2, m0.2, x3.2, x2.2, x1.2, x0.2, key_PINF, key_NINF]
  omega

/-- `e * y` lies between `e * bl` and `e * bh` when `y` lies between `bl` and `bh`. -/
theorem mul_between_right (O : Ops) (L : ArithLaws O) (e y bl bh : W)
    (s : isNaN (O.mul e y) = false) (sl : isNaN (O.mul e bl) = false) (sh : isNaN (O.mul e bh) = false)
    (h1 : key bl ≤ key y) (h2 : key y ≤ key bh) :
    min (key (O.mul e bl)) (key (O.mul e bh)) ≤ key (O.mul e y) ∧
      key (O.mul e y) ≤ max (key (O.mul e bl)) (key (O.mul e bh)) := by
  have c := (L.mul_comm e y)
  have cl := (L.mul_comm e bl)
  have ch := (L.mul_comm e bh)
  have s' : isNaN (O.mul y e) = false := by rw [← c.1]; exact s
  have sl' : isNaN (O.mul bl e) = false := by rw [← cl.1]; exact sl
  have sh' : isNaN (O.mul bh e) = false := by rw [← ch.1]; exact sh
  have e0 := c.2 s
  have e1 := cl.2 sl
  have e2 := ch.2 sh
  by_cases hs : 0 ≤ key e
  · have m1 := L.mul_mono_left bl y e sl' s' hs h1
    have m2 := L.mul_mono_left y bh e s' sh' hs h2
    omega
  · have m1 := L.mul_anti_left bl y e sl' s' (by omega) h1
    have m2 := L.mul_anti_left y bh e s' sh' (by omega) h2
    omega

/-- `x * y` lies between `al * y` and `ah * y` when `x` lies between `al` and `ah`. -/
theorem mul_between_left (O : Ops) (L : ArithLaws O) (x y al ah : W)
    (s : isNaN (O.mul x y) = false) (sl : isNaN (O.mul al y) = false) (sh : isNaN (O.mul ah y) = false)
    (h1 : key al ≤ key x) (h2 : key x ≤ key ah) :
    min (key (O.mul al y)) (key (O.mul ah y)) ≤ key (O.mul x y) ∧
      key (O.mul x y) ≤ max (key (O.mul al y)) (key (O.mul ah y)) := by
  by_cases hs : 0 ≤ key y
  · have m1 := L.mul_mono_left al x y sl s hs h1
    have m2 := L.mul_mono_left x ah y s sh hs h2
    omega
  · have m1 := L.mul_anti_left al x y sl s (by omega) h1
    have m2 := L.mul_anti_left x ah y s sh (by omega) h2
    omega

theorem mul_sound (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W)
    (wa : WF a) (wb : WF b) (ha : Contains a x) (hb : Contains b y) :
    Contains (mulIv O a b) (O.mul x y) ∧ WF (mulIv O a b) := by
  have cw := corners_wf O L a b O.mul
  refine ⟨?_, finishNan_wf _ _ _ _ ⟨cw.1, cw.2⟩⟩
  obtain ⟨wal, wah⟩ := wa
  obtain ⟨wbl, wbh⟩ := wb
  have ha3 := ha.2.2
  have hb3 := hb.2.2
  have k := consts_not_nan
  have k1 := key_range a.hi wah; have k2 := key_range a.lo wal
  have k3 := key_range b.hi wbh; have k4 := key_range b.lo wbl
  -- `possible` as a statement on keys
  have hposs : ((containsZero a && hasInf b) || (containsZero b && hasInf a)) = true ↔
      ((key a.lo ≤ 0 ∧ 0 ≤ key a.hi) ∧ (key b.lo = -TOPi ∨ key b.hi = TOPi)) ∨
      ((key b.lo ≤ 0 ∧ 0 ≤ key b.hi) ∧ (key a.lo = -TOPi ∨ key a.hi = TOPi)) := by
    simp [containsZero, hasInf, feq, fle, wal, wah, wbl, wbh, k, key_PINF, key_NINF, key_ZERO]
  unfold mulIv
  apply finishNan_sound _ a b _ x y _ ha hb
  · intro h
    rw [L.mul_nan_iff]
    rcases h with h | h
    · exact Or.inl h
    · exact Or.inr (Or.inl h)
  · intro hr hx hy
    obtain ⟨hax1, hax2⟩ := ha3 hx
    obtain ⟨hby1, hby2⟩ := hb3 hy
    rw [hposs]
    rcases (L.mul_nan_iff x y).1 hr with h | h | h | h
    · simp [hx] at h
    · simp [hy] at h
    · left; omega
    · right; omega
  · intro hp hpa hpb hx hy
    obtain ⟨hax1, hax2⟩ := ha3 hx
    obtain ⟨hby1, hby2⟩ := hb3 hy
    rw [hposs] at hp
    rw [L.mul_nan_iff]
    simp [isPoint, feq, wal, wah, wbl, wbh] at hpa hpb
    right; right
    omega
  · intro hp hr
    have hx : isNaN x = false := by
      cases h : isNaN x with
      | false => rfl
      | true => rw [(L.mul_nan_iff x y).2 (Or.inl h)] at hr; simp at hr
    have hy : isNaN y = false := by
      cases h : isNaN y with
      | false => rfl
      | true => rw [(L.mul_nan_iff x y).2 (Or.inr (Or.inl h))] at hr; simp at hr
    obtain ⟨hax1, hax2⟩ := ha3 hx
    obtain ⟨hby1, hby2⟩ := hb3 hy
    have kx := key_range x hx; have ky := key_range y hy
    have hp' : ¬ (((key a.lo ≤ 0 ∧ 0 ≤ key a.hi) ∧ (key b.lo = -TOPi ∨ key b.hi = TOPi)) ∨
        ((key b.lo ≤ 0 ∧ 0 ≤ key b.hi) ∧ (key a.lo = -TOPi ∨ key a.hi = TOPi))) := by
      rw [← hposs, hp]; simp
    -- every product of a point of `a` and a point of `b` is a number
    have nn : ∀ p q : W, isNaN p = false → isNaN q = false → key a.lo ≤ key p → key p ≤ key a.hi →
        key b.lo ≤ key q → key q ≤ key b.hi → isNaN (O.mul p q) = false := by
      intro p q hp1 hq1 h1 h2 h3 h4
      exact mul_num O L p q hp1 hq1 (by omega) (by omega)
    have c0 := nn a.lo b.lo wal wbl (by omega) (by omega) (by omega) (by omega)
    have c1 := nn a.lo b.hi wal wbh (by omega) (by omega) (by omega) (by omega)
    have c2 := nn a.hi b.lo wah wbl (by omega) (by omega) (by omega) (by omega)
    have c3 := nn a.hi b.hi wah wbh (by omega) (by omega) (by omega) (by omega)
    have cl := nn a.lo y wal hy (by omega) (by omega) hby1 hby2
    have ch := nn a.hi y wah hy (by omega) (by omega) hby1 hby2
    have ck := corners_keys O L a b O.mul c0 c1 c2 c3
    have b0 := mul_between_left O L x y a.lo a.hi hr cl ch hax1 hax2
    have b1 := mul_between_right O L a.lo y b.lo b.hi cl c0 c1 hby1 hby2
    have b2 := mul_between_right O L a.hi y b.lo b.hi ch c2 c3 hby1 hby2
    rw [ck.1, ck.2]
    omega

end Rcsr.FlatBound.Interval
