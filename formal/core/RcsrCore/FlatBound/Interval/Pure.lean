import RcsrCore.FlatBound.Interval.Congr

/-!
Points stay points: for a tree with no libm operator the interval of a row is the CPU value itself (both endpoints
have its key, state `no`) or the certain-NaN row. Such a row is always decided.
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim

/-- No `exp`, `tanh`, `logistic` or `gauss` node. -/
def Tree.libmFree : Tree → Bool
  | .const _ => true
  | .input _ => true
  | .un .neg k => k.libmFree
  | .un .abs k => k.libmFree
  | .un .square k => k.libmFree
  | .un _ _ => false
  | .bin _ a b => a.libmFree && b.libmFree
  | .ite c t e => c.libmFree && t.libmFree && e.libmFree

/-- `v` is exactly the value `p`: the certain-NaN state for a NaN, else a point with the key of `p`. -/
def PointOf (v : RowIv) (p : W) : Prop :=
  (isNaN p = true ∧ v.nan = .certain) ∨
  (isNaN p = false ∧ v.nan = .no ∧ isNaN v.lo = false ∧ isNaN v.hi = false ∧ key v.lo = key p ∧ key v.hi = key p)

theorem pointOf_nanRow (p : W) (h : isNaN p = true) : PointOf nanRow p := Or.inl ⟨h, rfl⟩

theorem point_exact (v : W) : PointOf (point v) v := by
  unfold point
  cases h : isNaN v with
  | true => simpa using pointOf_nanRow v h
  | false => exact Or.inr ⟨h, by simp, by simpa using h, by simpa using h, by simp, by simp⟩

theorem finishNan_exact (out a b : RowIv) (possible : Bool) (x y r : W) (pa : PointOf a x) (pb : PointOf b y)
    (hprop : isNaN x = true ∨ isNaN y = true → isNaN r = true)
    (hposs : isNaN x = false → isNaN y = false → (possible = true ↔ isNaN r = true))
    (hout : isNaN r = false →
      isNaN out.lo = false ∧ isNaN out.hi = false ∧ key out.lo = key r ∧ key out.hi = key r) :
    PointOf (finishNan out a b possible) r := by
  unfold finishNan
  rcases pa with ⟨hx, ha⟩ | ⟨hx, ha, wal, wah, kal, kah⟩
  · have hj : joinNan a.nan b.nan = .certain := (joinNan_certain _ _).2 (Or.inl ha)
    simp only [hj, ite_true]
    exact pointOf_nanRow r (hprop (Or.inl hx))
  · rcases pb with ⟨hy, hb⟩ | ⟨hy, hb, wbl, wbh, kbl, kbh⟩
    · have hj : joinNan a.nan b.nan = .certain := (joinNan_certain _ _).2 (Or.inr hb)
      simp only [hj, ite_true]
      exact pointOf_nanRow r (hprop (Or.inr hy))
    · have hj : joinNan a.nan b.nan = .no := (joinNan_no _ _).2 ⟨ha, hb⟩
      have hc : ¬ joinNan a.nan b.nan = .certain := by rw [hj]; decide
      have hpa : isPoint a = true := by rw [isPoint, feq_iff _ _ wal wah]; omega
      have hpb : isPoint b = true := by rw [isPoint, feq_iff _ _ wbl wbh]; omega
      simp only [hc, ite_false]
      cases hr : isNaN r with
      | true =>
        have hp := (hposs hx hy).2 hr
        simp only [hp, hpa, hpb, Bool.and_self, ite_true]
        exact pointOf_nanRow r hr
      | false =>
        have hp : possible = false := by
          cases hp : possible with
          | false => rfl
          | true => rw [(hposs hx hy).1 hp] at hr; cases hr
        simp only [hp, Bool.false_eq_true, ite_false]
        have o := hout hr
        exact Or.inr ⟨hr, hj, o.1, o.2.1, o.2.2.1, o.2.2.2⟩

/-- The endpoints of an exact non-NaN row are `Same` as the value. -/
theorem pointOf_same (a : RowIv) (x : W) (wal : isNaN a.lo = false) (wah : isNaN a.hi = false)
    (hx : isNaN x = false) (kal : key a.lo = key x) (kah : key a.hi = key x) : Same a.lo x ∧ Same a.hi x :=
  ⟨Or.inr ⟨wal, hx, kal⟩, Or.inr ⟨wah, hx, kah⟩⟩

theorem add_exact (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W) (pa : PointOf a x) (pb : PointOf b y) :
    PointOf (addIv O a b) (O.add x y) := by
  unfold addIv
  apply finishNan_exact _ a b _ x y _ pa pb
  · intro h
    rcases h with h | h
    · exact (L.add_nan_iff _ _).2 (Or.inl h)
    · exact (L.add_nan_iff _ _).2 (Or.inr (Or.inl h))
  · intro hx hy
    rcases pa with ⟨h, _⟩ | ⟨_, _, wal, wah, kal, kah⟩
    · rw [hx] at h; cases h
    rcases pb with ⟨h, _⟩ | ⟨_, _, wbl, wbh, kbl, kbh⟩
    · rw [hy] at h; cases h
    rw [L.add_nan_iff]
    simp only [feq, wal, wah, wbl, wbh, isNaN_PINF, isNaN_NINF, key_PINF, key_NINF, hx, hy, Bool.or_eq_true,
      Bool.and_eq_true, Bool.not_false, true_and, decide_eq_true_eq, Bool.false_eq_true, false_or]
    omega
  · intro hr
    have hx : isNaN x = false := by
      cases h : isNaN x with
      | false => rfl
      | true => rw [(L.add_nan_iff x y).2 (Or.inl h)] at hr; cases hr
    have hy : isNaN y = false := by
      cases h : isNaN y with
      | false => rfl
      | true => rw [(L.add_nan_iff x y).2 (Or.inr (Or.inl h))] at hr; cases hr
    rcases pa with ⟨h, _⟩ | ⟨_, _, wal, wah, kal, kah⟩
    · rw [hx] at h; cases h
    rcases pb with ⟨h, _⟩ | ⟨_, _, wbl, wbh, kbl, kbh⟩
    · rw [hy] at h; cases h
    have sa := pointOf_same a x wal wah hx kal kah
    have sb := pointOf_same b y wbl wbh hy kbl kbh
    have s1 := add_congr O L _ _ _ _ sa.1 sb.1
    have s2 := add_congr O L _ _ _ _ sa.2 sb.2
    have n1 : isNaN (O.add a.lo b.lo) = false := by rw [same_nan _ _ s1]; exact hr
    have n2 : isNaN (O.add a.hi b.hi) = false := by rw [same_nan _ _ s2]; exact hr
    have c1 : cleanLo (O.add a.lo b.lo) = O.add a.lo b.lo := by simp [cleanLo, n1]
    have c2 : cleanHi (O.add a.hi b.hi) = O.add a.hi b.hi := by simp [cleanHi, n2]
    rw [c1, c2]
    exact ⟨n1, n2, (same_key _ _ s1 n1).2, (same_key _ _ s2 n2).2⟩

theorem sub_exact (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W) (pa : PointOf a x) (pb : PointOf b y) :
    PointOf (subIv O a b) (O.sub x y) := by
  unfold subIv
  apply finishNan_exact _ a b _ x y _ pa pb
  · intro h
    rcases h with h | h
    · exact (L.sub_nan_iff _ _).2 (Or.inl h)
    · exact (L.sub_nan_iff _ _).2 (Or.inr (Or.inl h))
  · intro hx hy
    rcases pa with ⟨h, _⟩ | ⟨_, _, wal, wah, kal, kah⟩
    · rw [hx] at h; cases h
    rcases pb with ⟨h, _⟩ | ⟨_, _, wbl, wbh, kbl, kbh⟩
    · rw [hy] at h; cases h
    rw [L.sub_nan_iff]
    simp only [feq, wal, wah, wbl, wbh, isNaN_PINF, isNaN_NINF, key_PINF, key_NINF, hx, hy, Bool.or_eq_true,
      Bool.and_eq_true, Bool.not_false, true_and, decide_eq_true_eq, Bool.false_eq_true, false_or]
    omega
  · intro hr
    have hx : isNaN x = false := by
      cases h : isNaN x with
      | false => rfl
      | true => rw [(L.sub_nan_iff x y).2 (Or.inl h)] at hr; cases hr
    have hy : isNaN y = false := by
      cases h : isNaN y with
      | false => rfl
      | true => rw [(L.sub_nan_iff x y).2 (Or.inr (Or.inl h))] at hr; cases hr
    rcases pa with ⟨h, _⟩ | ⟨_, _, wal, wah, kal, kah⟩
    · rw [hx] at h; cases h
    rcases pb with ⟨h, _⟩ | ⟨_, _, wbl, wbh, kbl, kbh⟩
    · rw [hy] at h; cases h
    have sa := pointOf_same a x wal wah hx kal kah
    have sb := pointOf_same b y wbl wbh hy kbl kbh
    have s1 := sub_congr O L _ _ _ _ sa.1 sb.2
    have s2 := sub_congr O L _ _ _ _ sa.2 sb.1
    have n1 : isNaN (O.sub a.lo b.hi) = false := by rw [same_nan _ _ s1]; exact hr
    have n2 : isNaN (O.sub a.hi b.lo) = false := by rw [same_nan _ _ s2]; exact hr
    have c1 : cleanLo (O.sub a.lo b.hi) = O.sub a.lo b.hi := by simp [cleanLo, n1]
    have c2 : cleanHi (O.sub a.hi b.lo) = O.sub a.hi b.lo := by simp [cleanHi, n2]
    rw [c1, c2]
    exact ⟨n1, n2, (same_key _ _ s1 n1).2, (same_key _ _ s2 n2).2⟩

/-- Four corners that are all `Same` as a non-NaN `r` give the point `r`. -/
theorem corners_exact (O : Ops) (L : ArithLaws O) (a b : RowIv) (f : W → W → W) (r : W)
    (hr : isNaN r = false) (s0 : Same (f a.lo b.lo) r) (s1 : Same (f a.lo b.hi) r)
    (s2 : Same (f a.hi b.lo) r) (s3 : Same (f a.hi b.hi) r) :
    isNaN (corners O a b f).1 = false ∧ isNaN (corners O a b f).2 = false ∧
      key (corners O a b f).1 = key r ∧ key (corners O a b f).2 = key r := by
  have n0 : isNaN (f a.lo b.lo) = false := by rw [same_nan _ _ s0]; exact hr
  have n1 : isNaN (f a.lo b.hi) = false := by rw [same_nan _ _ s1]; exact hr
  have n2 : isNaN (f a.hi b.lo) = false := by rw [same_nan _ _ s2]; exact hr
  have n3 : isNaN (f a.hi b.hi) = false := by rw [same_nan _ _ s3]; exact hr
  have ck := corners_keys O L a b f n0 n1 n2 n3
  have cw := corners_wf O L a b f
  have e0 := (same_key _ _ s0 n0).2
  have e1 := (same_key _ _ s1 n1).2
  have e2 := (same_key _ _ s2 n2).2
  have e3 := (same_key _ _ s3 n3).2
  refine ⟨cw.1, cw.2, ?_, ?_⟩
  · rw [ck.1]; omega
  · rw [ck.2]; omega

theorem mul_exact (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W) (pa : PointOf a x) (pb : PointOf b y) :
    PointOf (mulIv O a b) (O.mul x y) := by
  unfold mulIv
  apply finishNan_exact _ a b _ x y _ pa pb
  · intro h
    rcases h with h | h
    · exact (L.mul_nan_iff _ _).2 (Or.inl h)
    · exact (L.mul_nan_iff _ _).2 (Or.inr (Or.inl h))
  · intro hx hy
    rcases pa with ⟨h, _⟩ | ⟨_, _, wal, wah, kal, kah⟩
    · rw [hx] at h; cases h
    rcases pb with ⟨h, _⟩ | ⟨_, _, wbl, wbh, kbl, kbh⟩
    · rw [hy] at h; cases h
    rw [L.mul_nan_iff]
    simp only [containsZero, hasInf, feq, fle, wal, wah, wbl, wbh, isNaN_PINF, isNaN_NINF, isNaN_ZERO, key_PINF,
      key_NINF, key_ZERO, hx, hy, Bool.or_eq_true, Bool.and_eq_true, Bool.not_false, true_and, decide_eq_true_eq,
      Bool.false_eq_true, false_or]
    omega
  · intro hr
    have hx : isNaN x = false := by
      cases h : isNaN x with
      | false => rfl
      | true => rw [(L.mul_nan_iff x y).2 (Or.inl h)] at hr; cases hr
    have hy : isNaN y = false := by
      cases h : isNaN y with
      | false => rfl
      | true => rw [(L.mul_nan_iff x y).2 (Or.inr (Or.inl h))] at hr; cases hr
    rcases pa with ⟨h, _⟩ | ⟨_, _, wal, wah, kal, kah⟩
    · rw [hx] at h; cases h
    rcases pb with ⟨h, _⟩ | ⟨_, _, wbl, wbh, kbl, kbh⟩
    · rw [hy] at h; cases h
    have sa := pointOf_same a x wal wah hx kal kah
    have sb := pointOf_same b y wbl wbh hy kbl kbh
    exact corners_exact O L a b O.mul _ hr (mul_congr O L _ _ _ _ sa.1 sb.1) (mul_congr O L _ _ _ _ sa.1 sb.2)
      (mul_congr O L _ _ _ _ sa.2 sb.1) (mul_congr O L _ _ _ _ sa.2 sb.2)

theorem div_exact (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W) (pa : PointOf a x) (pb : PointOf b y) :
    PointOf (divIv O a b) (evalDiv O x y) := by
  have kg := key_GUARD
  have kng := key_NEG_GUARD
  have kT := TOPi_val
  unfold divIv
  rcases pa with ⟨hx, ha⟩ | ⟨hx, ha, wal, wah, kal, kah⟩
  · have hj : joinNan a.nan b.nan = .certain := (joinNan_certain _ _).2 (Or.inl ha)
    simp only [hj, ite_true]
    exact pointOf_nanRow _ (evalDiv_nan_of_nan O L x y (Or.inl hx))
  rcases pb with ⟨hy, hb⟩ | ⟨hy, hb, wbl, wbh, kbl, kbh⟩
  · have hj : joinNan a.nan b.nan = .certain := (joinNan_certain _ _).2 (Or.inr hb)
    simp only [hj, ite_true]
    exact pointOf_nanRow _ (evalDiv_nan_of_nan O L x y (Or.inr hy))
  have hj : joinNan a.nan b.nan = .no := (joinNan_no _ _).2 ⟨ha, hb⟩
  have hc : ¬ joinNan a.nan b.nan = .certain := by rw [hj]; decide
  simp only [hc, ite_false]
  by_cases hin : -4427486594234968593 < key y ∧ key y < 4427486594234968593
  · have hg : (flt NEG_GUARD b.lo && flt b.hi GUARD) = true := by
      simp only [Bool.and_eq_true, flt_iff _ _ isNaN_NEG_GUARD wbl, flt_iff _ _ wbh isNaN_GUARD, kg, kng]
      omega
    simp only [hg, ite_true]
    exact pointOf_nanRow _ (evalDiv_guard O x y hy hin.1 hin.2)
  · have ho : key y ≤ -4427486594234968593 ∨ 4427486594234968593 ≤ key y := by omega
    have hg : (flt NEG_GUARD b.lo && flt b.hi GUARD) = false := by
      rcases ho with h | h
      · rw [flt_false NEG_GUARD b.lo isNaN_NEG_GUARD wbl (by omega)]; simp
      · rw [flt_false b.hi GUARD wbh isNaN_GUARD (by omega)]; simp
    simp only [hg, Bool.false_eq_true, ite_false]
    rw [evalDiv_out O x y hy ho]
    have y0 : key y ≠ 0 := by omega
    have hflag := divS2_flag_keys O L a b ⟨wal, wah⟩ ⟨wbl, wbh⟩
    have hzone : divZone b = false := by
      unfold divZone
      rcases ho with h | h
      · rw [flt_false NEG_GUARD b.hi isNaN_NEG_GUARD wbh (by omega)]; simp
      · rw [flt_false b.lo GUARD wbl isNaN_GUARD (by omega)]; simp
    have hpa : isPoint a = true := by rw [isPoint, feq_iff _ _ wal wah]; omega
    have hpb : isPoint b = true := by rw [isPoint, feq_iff _ _ wbl wbh]; omega
    have sa := pointOf_same a x wal wah hx kal kah
    cases hr : isNaN (O.div x y) with
    | true =>
      have hf : (divS2 O a b).2.2 = true := by
        rw [hflag]
        rcases (L.div_nan_iff x y y0).1 hr with h | h | h
        · rw [hx] at h; cases h
        · rw [hy] at h; cases h
        · omega
      simp only [hpa, hpb, hf, hzone, Bool.not_false, Bool.and_self, ite_true]
      exact pointOf_nanRow _ hr
    | false =>
      have hf : (divS2 O a b).2.2 = false := by
        apply Bool.eq_false_iff.mpr
        intro h
        rw [hflag] at h
        have : isNaN (O.div x y) = true := by
          rw [L.div_nan_iff x y y0]
          right; right
          omega
        rw [this] at hr; cases hr
      simp only [hf, Bool.and_false, Bool.false_and, Bool.false_eq_true, ite_false]
      refine Or.inr ⟨hr, hj, ?_⟩
      have s2n := divS2_num O L a b
      refine ⟨s2n.1, s2n.2, ?_⟩
      rcases ho with hneg | hpos
      · -- only the negative part exists, and it is the point `y`
        have hN : fle b.lo NEG_GUARD = true := by rw [fle_iff _ _ wbl isNaN_NEG_GUARD]; omega
        have hP : fle GUARD b.hi = false := fle_false _ _ isNaN_GUARD wbh (by omega)
        have mn := L.min_key b.hi NEG_GUARD wbh isNaN_NEG_GUARD
        have sp : Same (O.min b.hi NEG_GUARD) y := Or.inr ⟨mn.1, hy, by rw [mn.2]; omega⟩
        have sl : Same b.lo y := Or.inr ⟨wbl, hy, kbl⟩
        have pl0 : key b.lo ≠ 0 := by omega
        have ph0 : key (O.min b.hi NEG_GUARD) ≠ 0 := by rw [mn.2]; omega
        have ce := corners_exact O L a ⟨b.lo, O.min b.hi NEG_GUARD, .no⟩ O.div _ hr
          (div_congr O L _ _ _ _ sa.1 sl pl0 y0) (div_congr O L _ _ _ _ sa.1 sp ph0 y0)
          (div_congr O L _ _ _ _ sa.2 sl pl0 y0) (div_congr O L _ _ _ _ sa.2 sp ph0 y0)
        have st := divStep_num O L a ⟨b.lo, O.min b.hi NEG_GUARD, .no⟩ (PINF, NINF, divZone b) isNaN_PINF isNaN_NINF
        have rr := key_range _ hr
        simp only [divS2, divS1, hN, hP, Bool.false_eq_true, ite_false, ite_true]
        rw [st.2.2.1, st.2.2.2, ce.2.2.1, ce.2.2.2, key_PINF, key_NINF]
        omega
      · have hN : fle b.lo NEG_GUARD = false := fle_false _ _ wbl isNaN_NEG_GUARD (by omega)
        have hP : fle GUARD b.hi = true := by rw [fle_iff _ _ isNaN_GUARD wbh]; omega
        have mx := L.max_key b.lo GUARD wbl isNaN_GUARD
        have sp : Same (O.max b.lo GUARD) y := Or.inr ⟨mx.1, hy, by rw [mx.2]; omega⟩
        have sh : Same b.hi y := Or.inr ⟨wbh, hy, kbh⟩
        have pl0 : key (O.max b.lo GUARD) ≠ 0 := by rw [mx.2]; omega
        have ph0 : key b.hi ≠ 0 := by omega
        have ce := corners_exact O L a ⟨O.max b.lo GUARD, b.hi, .no⟩ O.div _ hr
          (div_congr O L _ _ _ _ sa.1 sp pl0 y0) (div_congr O L _ _ _ _ sa.1 sh ph0 y0)
          (div_congr O L _ _ _ _ sa.2 sp pl0 y0) (div_congr O L _ _ _ _ sa.2 sh ph0 y0)
        have st := divStep_num O L a ⟨O.max b.lo GUARD, b.hi, .no⟩ (PINF, NINF, divZone b) isNaN_PINF isNaN_NINF
        have rr := key_range _ hr
        simp only [divS2, divS1, hN, hP, Bool.false_eq_true, ite_false, ite_true]
        rw [st.2.2.1, st.2.2.2, ce.2.2.1, ce.2.2.2, key_PINF, key_NINF]
        omega

theorem unaryNan_exact (a : RowIv) (f : RowIv → RowIv) (x r : W) (pa : PointOf a x)
    (hnan : isNaN r = isNaN x)
    (hval : isNaN x = false → isNaN a.lo = false → isNaN a.hi = false → key a.lo = key x → key a.hi = key x →
      isNaN (f a).lo = false ∧ isNaN (f a).hi = false ∧ key (f a).lo = key r ∧ key (f a).hi = key r) :
    PointOf (unaryNan a f) r := by
  unfold unaryNan
  rcases pa with ⟨hx, ha⟩ | ⟨hx, ha, wal, wah, kal, kah⟩
  · simp only [ha, ite_true]
    exact pointOf_nanRow r (by rw [hnan]; exact hx)
  · have hc : ¬ a.nan = .certain := by rw [ha]; decide
    simp only [hc, ite_false]
    have v := hval hx wal wah kal kah
    exact Or.inr ⟨by rw [hnan]; exact hx, ha, v.1, v.2.1, v.2.2.1, v.2.2.2⟩

theorem neg_exact (a : RowIv) (x : W) (pa : PointOf a x) : PointOf (unaryNan a negBody) (fneg x) := by
  apply unaryNan_exact a _ x _ pa (isNaN_fneg x)
  intro hx wal wah kal kah
  simp only [negBody, isNaN_fneg, key_fneg]
  exact ⟨wah, wal, by omega, by omega⟩

theorem abs_exact (O : Ops) (a : RowIv) (x : W) (pa : PointOf a x) :
    PointOf (unaryNan a (absBody O)) (fabs x) := by
  apply unaryNan_exact a _ x _ pa (isNaN_fabs x)
  intro hx wal wah kal kah
  rw [key_fabs]
  unfold absBody
  split
  next h1 =>
    rw [fle_iff _ _ isNaN_ZERO wal, key_ZERO] at h1
    refine ⟨wal, wah, ?_, ?_⟩ <;> split <;> omega
  next h1 =>
    rw [fle_iff _ _ isNaN_ZERO wal, key_ZERO] at h1
    split
    next h2 =>
      rw [fle_iff _ _ wah isNaN_ZERO, key_ZERO] at h2
      simp only [isNaN_fneg, key_fneg]
      refine ⟨wah, wal, ?_, ?_⟩ <;> split <;> omega
    next h2 =>
      rw [fle_iff _ _ wah isNaN_ZERO, key_ZERO] at h2
      omega

theorem square_exact (O : Ops) (L : ArithLaws O) (a : RowIv) (x : W) (pa : PointOf a x) :
    PointOf (unaryNan a (squareBody O)) (O.mul x x) := by
  apply unaryNan_exact a _ x _ pa (isNaN_square O L x)
  intro hx wal wah kal kah
  have sa := pointOf_same a x wal wah hx kal kah
  have sx := (L.mul_self_nonneg x hx).1
  have s1 := mul_congr O L _ _ _ _ sa.1 sa.1
  have s2 := mul_congr O L _ _ _ _ sa.2 sa.2
  have n1 : isNaN (O.mul a.lo a.lo) = false := by rw [same_nan _ _ s1]; exact sx
  have n2 : isNaN (O.mul a.hi a.hi) = false := by rw [same_nan _ _ s2]; exact sx
  have e1 := (same_key _ _ s1 n1).2
  have e2 := (same_key _ _ s2 n2).2
  simp only [squareBody, squareIv]
  split
  · exact ⟨n1, n2, e1, e2⟩
  next h1 =>
    rw [fle_iff _ _ isNaN_ZERO wal, key_ZERO] at h1
    split
    · exact ⟨n2, n1, e2, e1⟩
    next h2 =>
      rw [fle_iff _ _ wah isNaN_ZERO, key_ZERO] at h2
      omega

theorem minMax_exact (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W) (isMin : Bool)
    (pa : PointOf a x) (pb : PointOf b y) :
    PointOf (minMaxIv O a b isMin) (if isMin then evalMin O x y else evalMax O x y) := by
  unfold minMaxIv
  rcases pa with ⟨hx, ha⟩ | ⟨hx, ha, wal, wah, kal, kah⟩
  · have hj : joinNan a.nan b.nan = .certain := (joinNan_certain _ _).2 (Or.inl ha)
    simp only [hj, ite_true]
    apply pointOf_nanRow
    cases isMin <;> simp [evalMin, evalMax, hx, isNaN_NAN]
  rcases pb with ⟨hy, hb⟩ | ⟨hy, hb, wbl, wbh, kbl, kbh⟩
  · have hj : joinNan a.nan b.nan = .certain := (joinNan_certain _ _).2 (Or.inr hb)
    simp only [hj, ite_true]
    apply pointOf_nanRow
    cases isMin <;> simp [evalMin, evalMax, hy, isNaN_NAN]
  have hj : joinNan a.nan b.nan = .no := (joinNan_no _ _).2 ⟨ha, hb⟩
  have hc : ¬ joinNan a.nan b.nan = .certain := by rw [hj]; decide
  simp only [hc, ite_false]
  cases isMin with
  | true =>
    have m := L.min_key x y hx hy
    have m1 := L.min_key _ _ wal wbl
    have m2 := L.min_key _ _ wah wbh
    simp only [ite_true, evalMin, hx, hy, Bool.or_self, Bool.false_eq_true, ite_false]
    exact Or.inr ⟨m.1, hj, m1.1, m2.1, by rw [m1.2, m.2]; omega, by rw [m2.2, m.2]; omega⟩
  | false =>
    have m := L.max_key x y hx hy
    have m1 := L.max_key _ _ wal wbl
    have m2 := L.max_key _ _ wah wbh
    simp only [evalMax, hx, hy, Bool.or_self, Bool.false_eq_true, ite_false]
    exact Or.inr ⟨m.1, hj, m1.1, m2.1, by rw [m1.2, m.2]; omega, by rw [m2.2, m.2]; omega⟩

theorem greater_exact (a b : RowIv) (x y : W) (pa : PointOf a x) (pb : PointOf b y) :
    PointOf (greaterIv a b) (evalGreater x y) := by
  unfold greaterIv
  rcases pa with ⟨hx, ha⟩ | ⟨hx, ha, wal, wah, kal, kah⟩
  · have hj : joinNan a.nan b.nan = .certain := (joinNan_certain _ _).2 (Or.inl ha)
    simp only [hj, ite_true]
    exact pointOf_nanRow _ (by simp [evalGreater, hx, isNaN_NAN])
  rcases pb with ⟨hy, hb⟩ | ⟨hy, hb, wbl, wbh, kbl, kbh⟩
  · have hj : joinNan a.nan b.nan = .certain := (joinNan_certain _ _).2 (Or.inr hb)
    simp only [hj, ite_true]
    exact pointOf_nanRow _ (by simp [evalGreater, hy, isNaN_NAN])
  have hj : joinNan a.nan b.nan = .no := (joinNan_no _ _).2 ⟨ha, hb⟩
  have hc : ¬ joinNan a.nan b.nan = .certain := by rw [hj]; decide
  simp only [hc, ite_false, evalGreater, hx, hy, Bool.or_self, Bool.false_eq_true]
  by_cases hg : key y < key x
  · have h1 : flt b.hi a.lo = true := by rw [flt_iff _ _ wbh wal]; omega
    have h2 : flt y x = true := by rw [flt_iff _ _ hy hx]; exact hg
    simp only [h1, h2, ite_true]
    exact Or.inr ⟨isNaN_ONE, hj, isNaN_ONE, isNaN_ONE, rfl, rfl⟩
  · have h1 : flt b.hi a.lo = false := flt_false _ _ wbh wal (by omega)
    have h2 : flt y x = false := flt_false _ _ hy hx hg
    have h3 : fle a.hi b.lo = true := by rw [fle_iff _ _ wah wbl]; omega
    simp only [h1, h2, h3, Bool.false_eq_true, ite_false, ite_true]
    exact Or.inr ⟨isNaN_ZERO, hj, isNaN_ZERO, isNaN_ZERO, rfl, rfl⟩

theorem select_exact (O : Ops) (c t e : RowIv) (x y z : W) (pc : PointOf c x) (pt : PointOf t y)
    (pe : PointOf e z) : PointOf (selectIv O c t e) (evalIf x y z) := by
  unfold selectIv evalIf
  rcases pc with ⟨hx, hcn⟩ | ⟨hx, hcn, wcl, wch, kcl, kch⟩
  · have : flt ZERO x = false := by simp [flt, hx]
    simp only [hcn, true_or, ite_true, this, Bool.false_eq_true, ite_false]
    exact pe
  · by_cases hs : key x ≤ 0
    · have h1 : fle c.hi ZERO = true := by rw [fle_iff _ _ wch isNaN_ZERO, key_ZERO]; omega
      have h2 : flt ZERO x = false := flt_false _ _ isNaN_ZERO hx (by rw [key_ZERO]; omega)
      simp only [h1, or_true, ite_true, h2, Bool.false_eq_true, ite_false]
      exact pe
    · have hfle : fle c.hi ZERO = false := fle_false _ _ wch isNaN_ZERO (by rw [key_ZERO]; omega)
      have hflt : flt ZERO c.lo = true := (flt_iff _ _ isNaN_ZERO wcl).2 (by rw [key_ZERO]; omega)
      have h3 : flt ZERO x = true := (flt_iff _ _ isNaN_ZERO hx).2 (by rw [key_ZERO]; omega)
      simp only [hcn, hfle, hflt, h3, reduceCtorEq, false_or, Bool.false_eq_true, and_self, ↓reduceIte]
      exact pt

/-- Points stay points: a libm-free tree gives the CPU value itself or the certain-NaN row, for any endpoint libm
and any widening. -/
theorem pure_tree_point (O : Ops) (L : ArithLaws O) (ivExp cpuExp ivTanh cpuTanh : W → W) (u : W)
    (row : Nat → W) (t : Tree) (hp : t.libmFree = true) :
    PointOf (ivOfTree O ivExp ivTanh u row t) (eval O cpuExp cpuTanh row t) := by
  induction t with
  | const v => exact point_exact v
  | input i => exact point_exact (row i)
  | un op k ih =>
    cases op with
    | neg => exact neg_exact _ _ (ih hp)
    | abs => exact abs_exact O _ _ (ih hp)
    | square => exact square_exact O L _ _ (ih hp)
    | exp => simp [Tree.libmFree] at hp
    | tanh => simp [Tree.libmFree] at hp
    | logistic => simp [Tree.libmFree] at hp
    | gauss => simp [Tree.libmFree] at hp
  | bin op a b iha ihb =>
    simp only [Tree.libmFree, Bool.and_eq_true] at hp
    cases op with
    | add => exact add_exact O L _ _ _ _ (iha hp.1) (ihb hp.2)
    | sub => exact sub_exact O L _ _ _ _ (iha hp.1) (ihb hp.2)
    | mul => exact mul_exact O L _ _ _ _ (iha hp.1) (ihb hp.2)
    | div => exact div_exact O L _ _ _ _ (iha hp.1) (ihb hp.2)
    | min => exact minMax_exact O L _ _ _ _ true (iha hp.1) (ihb hp.2)
    | max => exact minMax_exact O L _ _ _ _ false (iha hp.1) (ihb hp.2)
    | greater => exact greater_exact _ _ _ _ (iha hp.1) (ihb hp.2)
  | ite c t e ihc iht ihe =>
    simp only [Tree.libmFree, Bool.and_eq_true] at hp
    exact select_exact O _ _ _ _ _ _ (ihc hp.1.1) (iht hp.1.2) (ihe hp.2)

end Rcsr.FlatBound.Interval
