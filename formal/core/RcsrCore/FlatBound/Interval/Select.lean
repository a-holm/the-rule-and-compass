import RcsrCore.FlatBound.Interval.Basic

/-!
Soundness of `min_max`, `greater` and `select` of `rows.rs`, against the evaluator arms `Min`, `Max`, `Greater`
and `If` of `rcsr-engine/src/expr.rs`.
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim

/-- The `Min` arm of `eval`: NaN when an operand is NaN. -/
def evalMin (O : Ops) (x y : W) : W := if isNaN x || isNaN y then NAN else O.min x y
/-- The `Max` arm of `eval`. -/
def evalMax (O : Ops) (x y : W) : W := if isNaN x || isNaN y then NAN else O.max x y
/-- `cmp(a, b, |a, b| a > b)`: NaN when an operand is NaN, else `1.0` or `0.0`. -/
def evalGreater (x y : W) : W := if isNaN x || isNaN y then NAN else if flt y x then ONE else ZERO
/-- The `If` arm of `eval`: a NaN condition takes the else branch. -/
def evalIf (c t e : W) : W := if flt ZERO c then t else e

/-- State part of a two-operand rule that is NaN exactly when an operand is NaN. -/
theorem strict_state (a b : RowIv) (x y r : W) (ha : Contains a x) (hb : Contains b y)
    (hr : isNaN r = (isNaN x || isNaN y)) (hc : joinNan a.nan b.nan ≠ .certain) :
    (isNaN r = true → joinNan a.nan b.nan ≠ .no) ∧ (joinNan a.nan b.nan = .certain → isNaN r = true) := by
  refine ⟨fun h hj => ?_, fun h => absurd h hc⟩
  have hj' := (joinNan_no _ _).1 hj
  rw [hr, Bool.or_eq_true] at h
  rcases h with h | h
  · exact ha.1 h hj'.1
  · exact hb.1 h hj'.2

theorem minMax_sound (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W) (isMin : Bool)
    (wa : WF a) (wb : WF b) (ha : Contains a x) (hb : Contains b y) :
    Contains (minMaxIv O a b isMin) (if isMin then evalMin O x y else evalMax O x y) ∧
      WF (minMaxIv O a b isMin) := by
  obtain ⟨wal, wah⟩ := wa
  obtain ⟨wbl, wbh⟩ := wb
  unfold minMaxIv
  by_cases hc : joinNan a.nan b.nan = .certain
  · simp only [hc, ite_true]
    refine ⟨contains_nanRow _ ?_, wf_nanRow⟩
    have : (isNaN x || isNaN y) = true := by
      rcases (joinNan_certain _ _).1 hc with h | h
      · simp [ha.2.1 h]
      · simp [hb.2.1 h]
    cases isMin <;> simp [evalMin, evalMax, this, isNaN_NAN]
  · simp only [hc, ite_false]
    cases isMin with
    | true =>
      simp only [ite_true]
      have hr : isNaN (evalMin O x y) = (isNaN x || isNaN y) := by
        unfold evalMin
        cases hx : isNaN x with
        | true => simp [isNaN_NAN]
        | false =>
          cases hy : isNaN y with
          | true => simp [isNaN_NAN]
          | false => simpa using (L.min_key x y hx hy).1
      have st := strict_state a b x y _ ha hb hr hc
      refine ⟨⟨st.1, st.2, fun hn => ?_⟩, ?_⟩
      · rw [hr] at hn
        simp only [Bool.or_eq_false_iff] at hn
        have hx := ha.2.2 hn.1
        have hy := hb.2.2 hn.2
        simp only [evalMin, hn.1, hn.2, Bool.or_self, Bool.false_eq_true, ite_false,
          (L.min_key x y hn.1 hn.2).2, (L.min_key _ _ wal wbl).2, (L.min_key _ _ wah wbh).2]
        omega
      · exact ⟨(L.min_key _ _ wal wbl).1, (L.min_key _ _ wah wbh).1⟩
    | false =>
      simp only [Bool.false_eq_true, ite_false]
      have hr : isNaN (evalMax O x y) = (isNaN x || isNaN y) := by
        unfold evalMax
        cases hx : isNaN x with
        | true => simp [isNaN_NAN]
        | false =>
          cases hy : isNaN y with
          | true => simp [isNaN_NAN]
          | false => simpa using (L.max_key x y hx hy).1
      have st := strict_state a b x y _ ha hb hr hc
      refine ⟨⟨st.1, st.2, fun hn => ?_⟩, ?_⟩
      · rw [hr] at hn
        simp only [Bool.or_eq_false_iff] at hn
        have hx := ha.2.2 hn.1
        have hy := hb.2.2 hn.2
        simp only [evalMax, hn.1, hn.2, Bool.or_self, Bool.false_eq_true, ite_false,
          (L.max_key x y hn.1 hn.2).2, (L.max_key _ _ wal wbl).2, (L.max_key _ _ wah wbh).2]
        omega
      · exact ⟨(L.max_key _ _ wal wbl).1, (L.max_key _ _ wah wbh).1⟩

theorem greater_sound (a b : RowIv) (x y : W)
    (wa : WF a) (wb : WF b) (ha : Contains a x) (hb : Contains b y) :
    Contains (greaterIv a b) (evalGreater x y) ∧ WF (greaterIv a b) := by
  obtain ⟨wal, wah⟩ := wa
  obtain ⟨wbl, wbh⟩ := wb
  have c := consts_not_nan
  unfold greaterIv
  by_cases hc : joinNan a.nan b.nan = .certain
  · simp only [hc, ite_true]
    refine ⟨contains_nanRow _ ?_, wf_nanRow⟩
    have : (isNaN x || isNaN y) = true := by
      rcases (joinNan_certain _ _).1 hc with h | h
      · simp [ha.2.1 h]
      · simp [hb.2.1 h]
    simp [evalGreater, this, isNaN_NAN]
  · simp only [hc, ite_false]
    have hr : isNaN (evalGreater x y) = (isNaN x || isNaN y) := by
      unfold evalGreater
      cases hx : isNaN x <;> cases hy : isNaN y <;> simp [isNaN_NAN]
      split <;> simp [c]
    have st := strict_state a b x y _ ha hb hr hc
    have val : isNaN (evalGreater x y) = false →
        (key a.lo ≤ key x ∧ key x ≤ key a.hi) ∧ (key b.lo ≤ key y ∧ key y ≤ key b.hi) ∧
        evalGreater x y = (if key y < key x then ONE else ZERO) := by
      intro hn
      rw [hr] at hn
      simp only [Bool.or_eq_false_iff] at hn
      refine ⟨ha.2.2 hn.1, hb.2.2 hn.2, ?_⟩
      simp [evalGreater, flt, hn.1, hn.2]
    split
    next h1 =>
      rw [flt_iff _ _ wbh wal] at h1
      refine ⟨⟨st.1, st.2, fun hn => ?_⟩, by simp [WF, c]⟩
      obtain ⟨hx, hy, he⟩ := val hn
      have : key y < key x := by omega
      simp [he, this]
    next h1 =>
      rw [flt_iff _ _ wbh wal] at h1
      split
      next h2 =>
        rw [fle_iff _ _ wah wbl] at h2
        refine ⟨⟨st.1, st.2, fun hn => ?_⟩, by simp [WF, c]⟩
        obtain ⟨hx, hy, he⟩ := val hn
        have : ¬ key y < key x := by omega
        simp [he, this]
      next h2 =>
        refine ⟨⟨st.1, st.2, fun hn => ?_⟩, by simp [WF, c]⟩
        obtain ⟨hx, hy, he⟩ := val hn
        rw [he]
        split <;> simp [key_ONE, key_ZERO]

theorem select_sound (O : Ops) (L : ArithLaws O) (c t e : RowIv) (x y z : W)
    (wc : WF c) (wt : WF t) (we : WF e)
    (hc : Contains c x) (ht : Contains t y) (he : Contains e z) :
    Contains (selectIv O c t e) (evalIf x y z) ∧ WF (selectIv O c t e) := by
  obtain ⟨hc1, hc2, hc3⟩ := hc
  obtain ⟨ht1, ht2, ht3⟩ := ht
  obtain ⟨he1, he2, he3⟩ := he
  obtain ⟨wcl, wch⟩ := wc
  have k := consts_not_nan
  unfold selectIv evalIf
  split
  next h1 =>
    -- the condition is NaN or not above zero: the CPU takes the else branch
    have : flt ZERO x = false := by
      rcases h1 with h | h
      · simp [flt, hc2 h]
      · rw [fle_iff _ _ wch k.2.2.1, key_ZERO] at h
        cases hx : isNaN x with
        | true => simp [flt, hx]
        | false => have := (hc3 hx).2; simp [flt, hx, k, key_ZERO]; omega
    simp only [this, Bool.false_eq_true, ite_false]
    exact ⟨⟨he1, he2, he3⟩, we⟩
  next h1 =>
    split
    next h2 =>
      have hx : isNaN x = false := by
        cases hx : isNaN x with
        | false => rfl
        | true => exact absurd h2.1 (hc1 hx)
      have h2' := h2.2
      rw [flt_iff _ _ k.2.2.1 wcl, key_ZERO] at h2'
      have : flt ZERO x = true := by
        have := (hc3 hx).1; simp [flt, hx, k, key_ZERO]; omega
      simp only [this, ite_true]
      exact ⟨⟨ht1, ht2, ht3⟩, wt⟩
    next h2 =>
      split
      next h3 =>
        refine ⟨contains_nanRow _ ?_, wf_nanRow⟩
        split
        · exact ht2 h3.1
        · exact he2 h3.2
      next h3 =>
        split
        next h4 =>
          refine ⟨?_, we⟩
          split
          · exact ⟨fun _ => by simp, fun h => by simp at h, fun h => by simp [ht2 h4] at h⟩
          · exact ⟨fun _ => by simp, fun h => by simp at h, he3⟩
        next h4 =>
          split
          next h5 =>
            refine ⟨?_, wt⟩
            split
            · exact ⟨fun _ => by simp, fun h => by simp at h, ht3⟩
            · exact ⟨fun _ => by simp, fun h => by simp at h, fun h => by simp [he2 h5] at h⟩
          next h5 =>
            have mn := L.min_key _ _ wt.1 we.1
            have mx := L.max_key _ _ wt.2 we.2
            refine ⟨?_, ⟨mn.1, mx.1⟩⟩
            have hn : nmax t.nan e.nan ≠ .certain := fun h => by
              rcases (nmax_certain _ _).1 h with h | h
              · exact h4 h
              · exact h5 h
            split
            · refine ⟨fun h hh => ht1 h ((nmax_no _ _).1 hh).1, fun h => absurd h hn, fun h => ?_⟩
              have := ht3 h
              simp only [mn.2, mx.2]; omega
            · refine ⟨fun h hh => he1 h ((nmax_no _ _).1 hh).2, fun h => absurd h hn, fun h => ?_⟩
              have := he3 h
              simp only [mn.2, mx.2]; omega

end Rcsr.FlatBound.Interval
