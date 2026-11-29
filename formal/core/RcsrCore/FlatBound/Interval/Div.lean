import RcsrCore.FlatBound.Interval.Mul

/-!
Soundness of `div` of `rows.rs` against the `Div` arm of `eval` in `rcsr-engine/src/expr.rs`: the evaluator gives
NaN for a divisor with `|b| < 1e-12` and divides otherwise.
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim

/-- The `Div` arm of `eval`. -/
def evalDiv (O : Ops) (x y : W) : W := if flt (fabs y) GUARD then NAN else O.div x y

theorem evalDiv_nan_of_nan (O : Ops) (L : ArithLaws O) (x y : W) (h : isNaN x = true ∨ isNaN y = true) :
    isNaN (evalDiv O x y) = true := by
  unfold evalDiv
  split
  · exact isNaN_NAN
  next hg =>
    cases hy : isNaN y with
    | true =>
      have hk := key_nan y hy
      have kT := TOPi_val
      exact (L.div_nan_iff x y (by omega)).2 (Or.inr (Or.inl hy))
    | false =>
      rcases h with h | h
      · -- the guard is off, so the divisor key is not zero
        have hg' : ¬ key (fabs y) < key GUARD := by
          rw [← flt_iff _ _ (by rw [isNaN_fabs]; exact hy) isNaN_GUARD]; exact hg
        rw [key_fabs, key_GUARD] at hg'
        have h0 : key y ≠ 0 := by
          intro h0; rw [h0] at hg'; simp at hg'
        exact (L.div_nan_iff x y h0).2 (Or.inl h)
      · rw [hy] at h; cases h

theorem evalDiv_guard (O : Ops) (x y : W) (hy : isNaN y = false)
    (h1 : -4427486594234968593 < key y) (h2 : key y < 4427486594234968593) : isNaN (evalDiv O x y) = true := by
  have : flt (fabs y) GUARD = true := by
    rw [flt_iff _ _ (by rw [isNaN_fabs]; exact hy) isNaN_GUARD, key_fabs, key_GUARD]
    split <;> omega
  simp [evalDiv, this, isNaN_NAN]

theorem evalDiv_out (O : Ops) (x y : W) (hy : isNaN y = false)
    (h : key y ≤ -4427486594234968593 ∨ 4427486594234968593 ≤ key y) : evalDiv O x y = O.div x y := by
  have : flt (fabs y) GUARD = false := by
    cases hf : flt (fabs y) GUARD with
    | false => rfl
    | true =>
      rw [flt_iff _ _ (by rw [isNaN_fabs]; exact hy) isNaN_GUARD, key_fabs, key_GUARD] at hf
      split at hf <;> omega
  simp [evalDiv, this]

/-- A quotient of two non-NaN doubles by a non-zero divisor is not NaN unless it is `inf / inf`. -/
theorem div_num (O : Ops) (L : ArithLaws O) (x y : W) (hx : isNaN x = false) (hy : isNaN y = false)
    (h0 : key y ≠ 0) (h : ¬((key x = TOPi ∨ key x = -TOPi) ∧ (key y = TOPi ∨ key y = -TOPi))) :
    isNaN (O.div x y) = false := by
  cases hd : isNaN (O.div x y) with
  | false => rfl
  | true =>
    rcases (L.div_nan_iff x y h0).1 hd with h' | h' | h'
    · simp [hx] at h'
    · simp [hy] at h'
    · exact absurd h' h

/-- `x / y` lies between `al / y` and `ah / y` when `x` lies between `al` and `ah`. -/
theorem div_between_left (O : Ops) (L : ArithLaws O) (x y al ah : W) (h0 : key y ≠ 0)
    (s : isNaN (O.div x y) = false) (sl : isNaN (O.div al y) = false) (sh : isNaN (O.div ah y) = false)
    (h1 : key al ≤ key x) (h2 : key x ≤ key ah) :
    min (key (O.div al y)) (key (O.div ah y)) ≤ key (O.div x y) ∧
      key (O.div x y) ≤ max (key (O.div al y)) (key (O.div ah y)) := by
  by_cases hs : 0 < key y
  · have m1 := L.div_mono_num al x y sl s hs h1
    have m2 := L.div_mono_num x ah y s sh hs h2
    omega
  · have m1 := L.div_anti_num al x y sl s (by omega) h1
    have m2 := L.div_anti_num x ah y s sh (by omega) h2
    omega

/-- `e / y` lies between `e / pl` and `e / ph` when `y` lies between `pl` and `ph` and the part has one sign. -/
theorem div_between_right (O : Ops) (L : ArithLaws O) (e y pl ph : W) (hsign : 0 < key pl ∨ key ph < 0)
    (s : isNaN (O.div e y) = false) (sl : isNaN (O.div e pl) = false) (sh : isNaN (O.div e ph) = false)
    (h1 : key pl ≤ key y) (h2 : key y ≤ key ph) :
    min (key (O.div e pl)) (key (O.div e ph)) ≤ key (O.div e y) ∧
      key (O.div e y) ≤ max (key (O.div e pl)) (key (O.div e ph)) := by
  rcases hsign with hp | hn
  · have d1 := L.div_den_pos e pl y sl s hp h1
    have d2 := L.div_den_pos e y ph s sh (by omega) h2
    by_cases he : 0 ≤ key e
    · have := d1.1 he; have := d2.1 he; omega
    · have := d1.2 (by omega); have := d2.2 (by omega); omega
  · have d1 := L.div_den_neg e pl y sl s h1 (by omega)
    have d2 := L.div_den_neg e y ph s sh h2 hn
    by_cases he : 0 ≤ key e
    · have := d1.1 he; have := d2.1 he; omega
    · have := d1.2 (by omega); have := d2.2 (by omega); omega

theorem corners_nan (O : Ops) (a b : RowIv) (f : W → W → W)
    (h : (isNaN (f a.lo b.lo) || isNaN (f a.lo b.hi) || isNaN (f a.hi b.lo) || isNaN (f a.hi b.hi)) = true) :
    corners O a b f = (NINF, PINF) := by
  simp [corners, h]

/-- The corner hull of one divisor part of one sign bounds every non-NaN quotient of the part. -/
theorem div_part_sound (O : Ops) (L : ArithLaws O) (a p : RowIv) (x y : W) (wa : WF a) (wp : WF p)
    (hsign : 0 < key p.lo ∨ key p.hi < 0) (hy : isNaN y = false)
    (hax : key a.lo ≤ key x ∧ key x ≤ key a.hi) (hpy : key p.lo ≤ key y ∧ key y ≤ key p.hi)
    (s : isNaN (O.div x y) = false) :
    key (corners O a p O.div).1 ≤ key (O.div x y) ∧ key (O.div x y) ≤ key (corners O a p O.div).2 := by
  by_cases h : (isNaN (O.div a.lo p.lo) || isNaN (O.div a.lo p.hi) || isNaN (O.div a.hi p.lo) ||
      isNaN (O.div a.hi p.hi)) = true
  · rw [corners_nan O a p O.div h]
    have := key_range _ s
    simp only [key_NINF, key_PINF]; omega
  · simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at h
    obtain ⟨⟨⟨c0, c1⟩, c2⟩, c3⟩ := h
    have ck := corners_keys O L a p O.div c0 c1 c2 c3
    have y0 : key y ≠ 0 := by omega
    have pl0 : key p.lo ≠ 0 := by omega
    have ph0 : key p.hi ≠ 0 := by omega
    have rl := key_range p.lo wp.1
    have rh := key_range p.hi wp.2
    -- `e / y` is a number: an infinite `y` has the key of an endpoint of the part, and that corner is a number
    have ny : ∀ e : W, isNaN e = false → isNaN (O.div e p.lo) = false → isNaN (O.div e p.hi) = false →
        isNaN (O.div e y) = false := by
      intro e he hl hh
      apply div_num O L e y he hy y0
      intro hc
      rcases hc.2 with hT | hT
      · have : isNaN (O.div e p.hi) = true :=
          (L.div_nan_iff e p.hi ph0).2 (Or.inr (Or.inr ⟨hc.1, Or.inl (by omega)⟩))
        rw [this] at hh; cases hh
      · have : isNaN (O.div e p.lo) = true :=
          (L.div_nan_iff e p.lo pl0).2 (Or.inr (Or.inr ⟨hc.1, Or.inr (by omega)⟩))
        rw [this] at hl; cases hl
    have cl := ny a.lo wa.1 c0 c1
    have ch := ny a.hi wa.2 c2 c3
    have b0 := div_between_left O L x y a.lo a.hi y0 s cl ch hax.1 hax.2
    have b1 := div_between_right O L a.lo y p.lo p.hi hsign cl c0 c1 hpy.1 hpy.2
    have b2 := div_between_right O L a.hi y p.lo p.hi hsign ch c2 c3 hpy.1 hpy.2
    rw [ck.1, ck.2]
    omega

theorem divStep_num (O : Ops) (L : ArithLaws O) (a p : RowIv) (s : W × W × Bool)
    (h1 : isNaN s.1 = false) (h2 : isNaN s.2.1 = false) :
    isNaN (divStep O a p s).1 = false ∧ isNaN (divStep O a p s).2.1 = false ∧
      key (divStep O a p s).1 = min (key s.1) (key (corners O a p O.div).1) ∧
      key (divStep O a p s).2.1 = max (key s.2.1) (key (corners O a p O.div).2) := by
  have cw := corners_wf O L a p O.div
  have mn := L.min_key _ _ h1 cw.1
  have mx := L.max_key _ _ h2 cw.2
  exact ⟨mn.1, mx.1, mn.2, mx.2⟩

theorem divS1_num (O : Ops) (L : ArithLaws O) (a b : RowIv) :
    isNaN (divS1 O a b).1 = false ∧ isNaN (divS1 O a b).2.1 = false := by
  unfold divS1
  split
  · have := divStep_num O L a ⟨b.lo, O.min b.hi NEG_GUARD, .no⟩ (PINF, NINF, divZone b) isNaN_PINF isNaN_NINF
    exact ⟨this.1, this.2.1⟩
  · exact ⟨isNaN_PINF, isNaN_NINF⟩

theorem divS2_num (O : Ops) (L : ArithLaws O) (a b : RowIv) :
    isNaN (divS2 O a b).1 = false ∧ isNaN (divS2 O a b).2.1 = false := by
  have s1 := divS1_num O L a b
  unfold divS2
  split
  · have := divStep_num O L a ⟨O.max b.lo GUARD, b.hi, .no⟩ (divS1 O a b) s1.1 s1.2
    exact ⟨this.1, this.2.1⟩
  · exact s1

/-- The NaN flag of `div` after both blocks. -/
theorem divS2_flag (O : Ops) (a b : RowIv) :
    (divS2 O a b).2.2 = (divZone b ||
      (fle b.lo NEG_GUARD && (hasInf a && hasInf ⟨b.lo, O.min b.hi NEG_GUARD, .no⟩)) ||
      (fle GUARD b.hi && (hasInf a && hasInf ⟨O.max b.lo GUARD, b.hi, .no⟩))) := by
  unfold divS2 divS1 divStep
  cases fle b.lo NEG_GUARD <;> cases fle GUARD b.hi <;> simp

/-- Every non-NaN quotient with the divisor outside the guard lies between the bounds after both blocks. -/
theorem divS2_cov (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W) (wa : WF a) (wb : WF b)
    (hy : isNaN y = false) (hax : key a.lo ≤ key x ∧ key x ≤ key a.hi)
    (hby : key b.lo ≤ key y ∧ key y ≤ key b.hi)
    (hout : key y ≤ -4427486594234968593 ∨ 4427486594234968593 ≤ key y)
    (s : isNaN (O.div x y) = false) :
    key (divS2 O a b).1 ≤ key (O.div x y) ∧ key (O.div x y) ≤ key (divS2 O a b).2.1 := by
  have kg := key_GUARD
  have kng := key_NEG_GUARD
  have s1n := divS1_num O L a b
  rcases hout with hneg | hpos
  · -- the negative part holds `y`
    have hN : fle b.lo NEG_GUARD = true := by rw [fle_iff _ _ wb.1 isNaN_NEG_GUARD]; omega
    have mn := L.min_key b.hi NEG_GUARD wb.2 isNaN_NEG_GUARD
    have ps := div_part_sound O L a ⟨b.lo, O.min b.hi NEG_GUARD, .no⟩ x y wa ⟨wb.1, mn.1⟩
      (Or.inr (by show key (O.min b.hi NEG_GUARD) < 0; rw [mn.2]; omega)) hy hax
      ⟨hby.1, by show key y ≤ key (O.min b.hi NEG_GUARD); rw [mn.2]; omega⟩ s
    have st := divStep_num O L a ⟨b.lo, O.min b.hi NEG_GUARD, .no⟩ (PINF, NINF, divZone b) isNaN_PINF isNaN_NINF
    have c1 : key (divS1 O a b).1 ≤ key (O.div x y) ∧ key (O.div x y) ≤ key (divS1 O a b).2.1 := by
      simp only [divS1, hN, ite_true]
      rw [st.2.2.1, st.2.2.2]; omega
    unfold divS2
    split
    · have st2 := divStep_num O L a ⟨O.max b.lo GUARD, b.hi, .no⟩ (divS1 O a b) s1n.1 s1n.2
      rw [st2.2.2.1, st2.2.2.2]; omega
    · exact c1
  · have hP : fle GUARD b.hi = true := by rw [fle_iff _ _ isNaN_GUARD wb.2]; omega
    have mx := L.max_key b.lo GUARD wb.1 isNaN_GUARD
    have ps := div_part_sound O L a ⟨O.max b.lo GUARD, b.hi, .no⟩ x y wa ⟨mx.1, wb.2⟩
      (Or.inl (by show 0 < key (O.max b.lo GUARD); rw [mx.2]; omega)) hy hax
      ⟨by show key (O.max b.lo GUARD) ≤ key y; rw [mx.2]; omega, hby.2⟩ s
    have st2 := divStep_num O L a ⟨O.max b.lo GUARD, b.hi, .no⟩ (divS1 O a b) s1n.1 s1n.2
    simp only [divS2, hP, ite_true]
    rw [st2.2.2.1, st2.2.2.2]; omega

/-- The NaN flag of `div` as a statement on keys. -/
theorem divS2_flag_keys (O : Ops) (L : ArithLaws O) (a b : RowIv) (wa : WF a) (wb : WF b) :
    (divS2 O a b).2.2 = true ↔
      ((key b.lo < 4427486594234968593 ∧ -4427486594234968593 < key b.hi) ∨
       (key b.lo ≤ -4427486594234968593 ∧ (key a.lo = -TOPi ∨ key a.hi = TOPi) ∧ key b.lo = -TOPi) ∨
       (4427486594234968593 ≤ key b.hi ∧ (key a.lo = -TOPi ∨ key a.hi = TOPi) ∧ key b.hi = TOPi)) := by
  have wal := wa.1; have wah := wa.2; have wbl := wb.1; have wbh := wb.2
  have kg := key_GUARD
  have kng := key_NEG_GUARD
  have kT := TOPi_val
  have mn := L.min_key b.hi NEG_GUARD wbh isNaN_NEG_GUARD
  have mx := L.max_key b.lo GUARD wbl isNaN_GUARD
  have hzone : divZone b = true ↔ (key b.lo < 4427486594234968593 ∧ -4427486594234968593 < key b.hi) := by
    simp [divZone, flt, wbl, wbh, isNaN_GUARD, isNaN_NEG_GUARD, kg, kng]
  have hinfa : hasInf a = true ↔ (key a.lo = -TOPi ∨ key a.hi = TOPi) := by
    simp [hasInf, feq, wal, wah, isNaN_PINF, isNaN_NINF, key_PINF, key_NINF]
  have hinfN : hasInf ⟨b.lo, O.min b.hi NEG_GUARD, .no⟩ = true ↔ key b.lo = -TOPi := by
    simp only [hasInf, feq, wbl, mn.1, isNaN_PINF, isNaN_NINF, key_PINF, key_NINF, mn.2, kng, Bool.or_eq_true,
      Bool.and_eq_true, Bool.not_false, true_and, decide_eq_true_eq]
    omega
  have hinfP : hasInf ⟨O.max b.lo GUARD, b.hi, .no⟩ = true ↔ key b.hi = TOPi := by
    simp only [hasInf, feq, wbh, mx.1, isNaN_PINF, isNaN_NINF, key_PINF, key_NINF, mx.2, kg, Bool.or_eq_true,
      Bool.and_eq_true, Bool.not_false, true_and, decide_eq_true_eq]
    omega
  have hfN : fle b.lo NEG_GUARD = true ↔ key b.lo ≤ -4427486594234968593 := by
    rw [fle_iff _ _ wbl isNaN_NEG_GUARD, kng]
  have hfP : fle GUARD b.hi = true ↔ 4427486594234968593 ≤ key b.hi := by
    rw [fle_iff _ _ isNaN_GUARD wbh, kg]
  rw [divS2_flag O a b]
  simp only [Bool.or_eq_true, Bool.and_eq_true, hzone, hinfa, hinfN, hinfP, hfN, hfP]
  omega

theorem div_sound (O : Ops) (L : ArithLaws O) (a b : RowIv) (x y : W)
    (wa : WF a) (wb : WF b) (ha : Contains a x) (hb : Contains b y) :
    Contains (divIv O a b) (evalDiv O x y) ∧ WF (divIv O a b) := by
  have wal := wa.1; have wah := wa.2; have wbl := wb.1; have wbh := wb.2
  have kg := key_GUARD
  have kng := key_NEG_GUARD
  have kT := TOPi_val
  have ra1 := key_range a.lo wal; have ra2 := key_range a.hi wah
  have rb1 := key_range b.lo wbl; have rb2 := key_range b.hi wbh
  have s2n := divS2_num O L a b
  have hzone : divZone b = true ↔ (key b.lo < 4427486594234968593 ∧ -4427486594234968593 < key b.hi) := by
    simp [divZone, flt, wbl, wbh, isNaN_GUARD, isNaN_NEG_GUARD, kg, kng]
  have hflag := divS2_flag_keys O L a b wa wb
  unfold divIv
  by_cases hc : joinNan a.nan b.nan = .certain
  · simp only [hc, ite_true]
    refine ⟨contains_nanRow _ ?_, wf_nanRow⟩
    apply evalDiv_nan_of_nan O L
    rcases (joinNan_certain _ _).1 hc with h | h
    · exact Or.inl (ha.2.1 h)
    · exact Or.inr (hb.2.1 h)
  · simp only [hc, ite_false]
    by_cases hg : (flt NEG_GUARD b.lo && flt b.hi GUARD) = true
    · simp only [hg, ite_true]
      refine ⟨contains_nanRow _ ?_, wf_nanRow⟩
      simp only [Bool.and_eq_true, flt_iff _ _ isNaN_NEG_GUARD wbl, flt_iff _ _ wbh isNaN_GUARD, kg, kng] at hg
      cases hy : isNaN y with
      | true => exact evalDiv_nan_of_nan O L x y (Or.inr hy)
      | false =>
        have := hb.2.2 hy
        exact evalDiv_guard O x y hy (by omega) (by omega)
    · have hg' := Bool.eq_false_iff.mpr hg
      simp only [hg', Bool.false_eq_true, ite_false]
      have hgk : ¬(-4427486594234968593 < key b.lo ∧ key b.hi < 4427486594234968593) := by
        intro h
        apply hg
        simp only [Bool.and_eq_true, flt_iff _ _ isNaN_NEG_GUARD wbl, flt_iff _ _ wbh isNaN_GUARD, kg, kng]
        exact h
      -- facts about the CPU value
      have vnum : isNaN (evalDiv O x y) = false →
          isNaN x = false ∧ isNaN y = false ∧
          (key y ≤ -4427486594234968593 ∨ 4427486594234968593 ≤ key y) ∧ evalDiv O x y = O.div x y := by
        intro hv
        have hx : isNaN x = false := by
          cases h : isNaN x with
          | false => rfl
          | true => rw [evalDiv_nan_of_nan O L x y (Or.inl h)] at hv; cases hv
        have hy : isNaN y = false := by
          cases h : isNaN y with
          | false => rfl
          | true => rw [evalDiv_nan_of_nan O L x y (Or.inr h)] at hv; cases hv
        have ho : key y ≤ -4427486594234968593 ∨ 4427486594234968593 ≤ key y := by
          by_cases h1 : key y ≤ -4427486594234968593
          · exact Or.inl h1
          · by_cases h2 : 4427486594234968593 ≤ key y
            · exact Or.inr h2
            · rw [evalDiv_guard O x y hy (by omega) (by omega)] at hv; cases hv
        exact ⟨hx, hy, ho, evalDiv_out O x y hy ho⟩
      by_cases hpt : (isPoint a && isPoint b && (divS2 O a b).2.2 && !divZone b) = true
      · simp only [hpt, ite_true]
        refine ⟨contains_nanRow _ ?_, wf_nanRow⟩
        cases hv : isNaN (evalDiv O x y) with
        | true => rfl
        | false =>
          obtain ⟨hx, hy, ho, he⟩ := vnum hv
          have hax := ha.2.2 hx
          have hby := hb.2.2 hy
          simp only [Bool.and_eq_true, Bool.not_eq_true', isPoint, feq_iff _ _ wal wah, feq_iff _ _ wbl wbh] at hpt
          obtain ⟨⟨⟨pa, pb⟩, pf⟩, pz⟩ := hpt
          have nz : ¬(key b.lo < 4427486594234968593 ∧ -4427486594234968593 < key b.hi) := by
            rw [← hzone, pz]; simp
          rw [hflag] at pf
          have y0 : key y ≠ 0 := by omega
          have : isNaN (O.div x y) = true := by
            rw [L.div_nan_iff x y y0]
            right; right
            omega
          rw [he, this] at hv; cases hv
      · have hpt' := Bool.eq_false_iff.mpr hpt
        simp only [hpt', Bool.false_eq_true, ite_false]
        refine ⟨⟨fun hv => ?_, fun hs => ?_, fun hv => ?_⟩, ⟨s2n.1, s2n.2⟩⟩
        · -- the value is NaN: the state is not `no`
          show (if (divS2 O a b).2.2 = true then nmax NanSt.maybe (joinNan a.nan b.nan) else joinNan a.nan b.nan) ≠ .no
          by_cases hf : (divS2 O a b).2.2 = true
          · simp only [hf, ite_true]
            intro h; have := (nmax_no _ _).1 h; simp at this
          · simp only [hf]
            intro hj
            have hj' := (joinNan_no _ _).1 hj
            cases hx : isNaN x with
            | true => exact ha.1 hx hj'.1
            | false =>
              cases hy : isNaN y with
              | true => exact hb.1 hy hj'.2
              | false =>
                have hax := ha.2.2 hx
                have hby := hb.2.2 hy
                apply hf
                rw [hflag]
                by_cases hin : -4427486594234968593 < key y ∧ key y < 4427486594234968593
                · left; omega
                · have ho : key y ≤ -4427486594234968593 ∨ 4427486594234968593 ≤ key y := by omega
                  rw [evalDiv_out O x y hy ho] at hv
                  have y0 : key y ≠ 0 := by omega
                  rcases (L.div_nan_iff x y y0).1 hv with h | h | h
                  · rw [hx] at h; cases h
                  · rw [hy] at h; cases h
                  · omega
        · -- the state is `certain` only by inheritance, which is excluded
          have hs' : (if (divS2 O a b).2.2 = true then nmax NanSt.maybe (joinNan a.nan b.nan) else joinNan a.nan b.nan)
              = .certain := hs
          by_cases hf : (divS2 O a b).2.2 = true
          · simp only [hf, ite_true] at hs'
            rcases (nmax_certain _ _).1 hs' with h | h
            · cases h
            · exact absurd h hc
          · simp only [hf] at hs'
            exact absurd hs' hc
        · obtain ⟨hx, hy, ho, he⟩ := vnum hv
          rw [he] at hv ⊢
          exact divS2_cov O L a b x y wa wb hy (ha.2.2 hx) (hb.2.2 hy) ho hv

end Rcsr.FlatBound.Interval
