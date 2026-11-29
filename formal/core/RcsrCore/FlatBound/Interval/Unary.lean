import RcsrCore.FlatBound.Interval.Basic

/-!
Soundness of `unary_nan` and of the `CK_NEG`, `CK_ABS` and `CK_SQUARE` arms of `row_iv` in `rows.rs`, against the
evaluator arms `Neg`, `Abs` and `Square` of `rcsr-engine/src/expr.rs`. Also the two derived laws of squares.
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim

/-- `unary_nan` for an operator that is NaN exactly when its operand is NaN. -/
theorem unaryNan_sound (a : RowIv) (f : RowIv → RowIv) (x r : W) (ha : Contains a x)
    (hnan : isNaN r = isNaN x)
    (hval : isNaN x = false → key (f a).lo ≤ key r ∧ key r ≤ key (f a).hi) :
    Contains (unaryNan a f) r := by
  unfold unaryNan
  by_cases hc : a.nan = .certain
  · simp only [hc, ite_true]
    exact contains_nanRow _ (by rw [hnan]; exact ha.2.1 hc)
  · simp only [hc, ite_false]
    exact ⟨fun h => ha.1 (by rw [← hnan]; exact h), fun h => absurd h hc, fun h => hval (by rw [← hnan]; exact h)⟩

theorem unaryNan_wf (a : RowIv) (f : RowIv → RowIv) (h : WF (f a)) : WF (unaryNan a f) := by
  unfold unaryNan
  split
  · exact wf_nanRow
  · exact h

theorem neg_sound (a : RowIv) (x : W) (wa : WF a) (ha : Contains a x) :
    Contains (unaryNan a negBody) (fneg x) ∧ WF (unaryNan a negBody) := by
  refine ⟨unaryNan_sound a _ x _ ha (isNaN_fneg x) (fun hx => ?_), unaryNan_wf a _ ?_⟩
  · have := ha.2.2 hx
    simp only [negBody, key_fneg]; omega
  · simp [WF, negBody, isNaN_fneg, wa.1, wa.2]

theorem abs_sound (O : Ops) (L : ArithLaws O) (a : RowIv) (x : W) (wa : WF a) (ha : Contains a x) :
    Contains (unaryNan a (absBody O)) (fabs x) ∧ WF (unaryNan a (absBody O)) := by
  obtain ⟨wal, wah⟩ := wa
  have k := consts_not_nan
  have mx := L.max_key (fneg a.lo) a.hi (by rw [isNaN_fneg]; exact wal) wah
  refine ⟨unaryNan_sound a _ x _ ha (isNaN_fabs x) (fun hx => ?_), unaryNan_wf a _ ?_⟩
  · have hk := ha.2.2 hx
    rw [key_fabs]
    unfold absBody
    split
    next h1 =>
      rw [fle_iff _ _ k.2.2.1 wal, key_ZERO] at h1
      split <;> omega
    next h1 =>
      rw [fle_iff _ _ k.2.2.1 wal, key_ZERO] at h1
      split
      next h2 =>
        rw [fle_iff _ _ wah k.2.2.1, key_ZERO] at h2
        simp only [key_fneg]
        split <;> omega
      next h2 =>
        simp only [key_ZERO, mx.2, key_fneg]
        split <;> omega
  · unfold absBody
    split
    · exact ⟨wal, wah⟩
    · split
      · simp [WF, isNaN_fneg, wal, wah]
      · exact ⟨k.2.2.1, mx.1⟩

/-- A product of two non-NaN doubles is not NaN unless it is `0 * inf`. -/
theorem mul_num (O : Ops) (L : ArithLaws O) (p q : W) (hp : isNaN p = false) (hq : isNaN q = false)
    (h1 : ¬(key p = 0 ∧ (key q = TOPi ∨ key q = -TOPi)))
    (h2 : ¬((key p = TOPi ∨ key p = -TOPi) ∧ key q = 0)) : isNaN (O.mul p q) = false := by
  cases h : isNaN (O.mul p q) with
  | false => rfl
  | true =>
    rcases (L.mul_nan_iff p q).1 h with h | h | h | h
    · simp [hp] at h
    · simp [hq] at h
    · exact absurd h h1
    · exact absurd h h2

/-- Squares grow with the operand on the non-negative side. -/
theorem sq_mono_nonneg (O : Ops) (L : ArithLaws O) (p q : W) (hp : isNaN p = false) (hq : isNaN q = false)
    (h0 : 0 ≤ key p) (h : key p ≤ key q) : key (O.mul p p) ≤ key (O.mul q q) := by
  have spp := (L.mul_self_nonneg p hp).1
  have sqq := (L.mul_self_nonneg q hq).1
  have rq := key_range q hq
  have k := consts_not_nan
  have k1 := key_ONE
  have kT := TOPi_val
  by_cases hbad : key p = 0 ∧ key q = TOPi
  · -- `0 * inf` is NaN: go through `1`
    have s1 : isNaN (O.mul ONE p) = false := mul_num O L _ _ k.2.2.2.1 hp (by omega) (by omega)
    have s2 : isNaN (O.mul p ONE) = false := mul_num O L _ _ hp k.2.2.2.1 (by omega) (by omega)
    have s3 : isNaN (O.mul ONE ONE) = false := mul_num O L _ _ k.2.2.2.1 k.2.2.2.1 (by omega) (by omega)
    have s4 : isNaN (O.mul q ONE) = false := mul_num O L _ _ hq k.2.2.2.1 (by omega) (by omega)
    have s5 : isNaN (O.mul ONE q) = false := mul_num O L _ _ k.2.2.2.1 hq (by omega) (by omega)
    have e1 := L.mul_mono_left p ONE p spp s1 h0 (by omega)
    have e2 := (L.mul_comm ONE p).2 s1
    have e3 := L.mul_mono_left p ONE ONE s2 s3 (by omega) (by omega)
    have e4 := L.mul_mono_left ONE q ONE s3 s4 (by omega) (by omega)
    have e5 := (L.mul_comm q ONE).2 s4
    have e6 := L.mul_mono_left ONE q q s5 sqq (by omega) (by omega)
    omega
  · have s1 : isNaN (O.mul q p) = false := mul_num O L _ _ hq hp (by omega) (by omega)
    have s2 : isNaN (O.mul p q) = false := mul_num O L _ _ hp hq (by omega) (by omega)
    have e1 := L.mul_mono_left p q p spp s1 h0 h
    have e2 := (L.mul_comm q p).2 s1
    have e3 := L.mul_mono_left p q q s2 sqq (by omega) h
    omega

/-- Squares shrink with the operand on the non-positive side. -/
theorem sq_anti_nonpos (O : Ops) (L : ArithLaws O) (p q : W) (hp : isNaN p = false) (hq : isNaN q = false)
    (h0 : key q ≤ 0) (h : key p ≤ key q) : key (O.mul q q) ≤ key (O.mul p p) := by
  have spp := (L.mul_self_nonneg p hp).1
  have sqq := (L.mul_self_nonneg q hq).1
  have rp := key_range p hp
  have k := consts_not_nan
  have k1 := key_NEG_ONE
  have kT := TOPi_val
  have kn := k.2.2.2.2.1
  by_cases hbad : key p = -TOPi ∧ key q = 0
  · have s1 : isNaN (O.mul NEG_ONE q) = false := mul_num O L _ _ kn hq (by omega) (by omega)
    have s2 : isNaN (O.mul q NEG_ONE) = false := mul_num O L _ _ hq kn (by omega) (by omega)
    have s3 : isNaN (O.mul NEG_ONE NEG_ONE) = false := mul_num O L _ _ kn kn (by omega) (by omega)
    have s4 : isNaN (O.mul p NEG_ONE) = false := mul_num O L _ _ hp kn (by omega) (by omega)
    have s5 : isNaN (O.mul NEG_ONE p) = false := mul_num O L _ _ kn hp (by omega) (by omega)
    have e1 := L.mul_anti_left NEG_ONE q q s1 sqq h0 (by omega)
    have e2 := (L.mul_comm NEG_ONE q).2 s1
    have e3 := L.mul_anti_left NEG_ONE q NEG_ONE s3 s2 (by omega) (by omega)
    have e4 := L.mul_anti_left p NEG_ONE NEG_ONE s4 s3 (by omega) (by omega)
    have e5 := (L.mul_comm p NEG_ONE).2 s4
    have e6 := L.mul_anti_left p NEG_ONE p spp s5 (by omega) (by omega)
    omega
  · have s1 : isNaN (O.mul p q) = false := mul_num O L _ _ hp hq (by omega) (by omega)
    have s2 : isNaN (O.mul q p) = false := mul_num O L _ _ hq hp (by omega) (by omega)
    have e1 := L.mul_anti_left p q q s1 sqq h0 h
    have e2 := (L.mul_comm p q).2 s1
    have e3 := L.mul_anti_left p q p spp s2 (by omega) h
    omega

/-- `square_iv` bounds `x * x` for every non-NaN `x` between the endpoints, with non-NaN results. -/
theorem squareIv_sound (O : Ops) (L : ArithLaws O) (lo hi x : W) (wl : isNaN lo = false) (wh : isNaN hi = false)
    (hx : isNaN x = false) (h1 : key lo ≤ key x) (h2 : key x ≤ key hi) :
    key (squareIv O lo hi).1 ≤ key (O.mul x x) ∧ key (O.mul x x) ≤ key (squareIv O lo hi).2 ∧
      0 ≤ key (squareIv O lo hi).1 ∧
      isNaN (squareIv O lo hi).1 = false ∧ isNaN (squareIv O lo hi).2 = false := by
  have k := consts_not_nan
  have sx := L.mul_self_nonneg x hx
  have sl := L.mul_self_nonneg lo wl
  have sh := L.mul_self_nonneg hi wh
  have mx := L.max_key _ _ sl.1 sh.1
  unfold squareIv
  split
  next c1 =>
    rw [fle_iff _ _ k.2.2.1 wl, key_ZERO] at c1
    exact ⟨sq_mono_nonneg O L lo x wl hx c1 h1, sq_mono_nonneg O L x hi hx wh (by omega) h2, sl.2, sl.1, sh.1⟩
  next c1 =>
    rw [fle_iff _ _ k.2.2.1 wl, key_ZERO] at c1
    split
    next c2 =>
      rw [fle_iff _ _ wh k.2.2.1, key_ZERO] at c2
      exact ⟨sq_anti_nonpos O L x hi hx wh c2 h2, sq_anti_nonpos O L lo x wl hx (by omega) h1, sh.2, sh.1, sl.1⟩
    next c2 =>
      rw [fle_iff _ _ wh k.2.2.1, key_ZERO] at c2
      refine ⟨by rw [key_ZERO]; exact sx.2, ?_, by rw [key_ZERO]; omega, k.2.2.1, mx.1⟩
      rw [mx.2]
      by_cases hs : 0 ≤ key x
      · have := sq_mono_nonneg O L x hi hx wh hs h2; omega
      · have := sq_anti_nonpos O L lo x wl hx (by omega) h1; omega

theorem isNaN_square (O : Ops) (L : ArithLaws O) (x : W) : isNaN (O.mul x x) = isNaN x := by
  cases hx : isNaN x with
  | true => exact (L.mul_nan_iff x x).2 (Or.inl hx)
  | false => exact (L.mul_self_nonneg x hx).1

theorem square_sound (O : Ops) (L : ArithLaws O) (a : RowIv) (x : W) (wa : WF a) (ha : Contains a x) :
    Contains (unaryNan a (squareBody O)) (O.mul x x) ∧ WF (unaryNan a (squareBody O)) := by
  have hw := squareIv_sound O L a.lo a.hi
  refine ⟨unaryNan_sound a _ x _ ha (isNaN_square O L x) (fun hx => ?_), unaryNan_wf a _ ?_⟩
  · have := hw x wa.1 wa.2 hx (ha.2.2 hx).1 (ha.2.2 hx).2
    exact ⟨this.1, this.2.1⟩
  · have := hw a.lo wa.1 wa.2 wa.1 (by omega)
    by_cases hle : key a.lo ≤ key a.hi
    · exact ⟨(this hle).2.2.2.1, (this hle).2.2.2.2⟩
    · -- an empty box: the endpoints are still products or zero, never NaN
      have k := consts_not_nan
      have sl := L.mul_self_nonneg a.lo wa.1
      have sh := L.mul_self_nonneg a.hi wa.2
      have mx := L.max_key _ _ sl.1 sh.1
      simp only [WF, squareBody, squareIv]
      split
      · exact ⟨sl.1, sh.1⟩
      · split
        · exact ⟨sh.1, sl.1⟩
        · exact ⟨k.2.2.1, mx.1⟩

end Rcsr.FlatBound.Interval
