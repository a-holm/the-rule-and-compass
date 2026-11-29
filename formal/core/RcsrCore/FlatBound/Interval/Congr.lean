import RcsrCore.FlatBound.Interval.Tree

/-!
Congruence of the evaluator under `Same`: two rows that differ only in the sign of zeros and in which NaN they
hold give values that differ only in that way. So the sign of a zero and the payload of a NaN cannot reach a
containment statement or a decision on keys.

Limits: the `zero_sign` field of `CpuFn` is an assumption about the CPU libm (two evaluations per function: `+0.0`
and `-0.0`).
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim

/-- What the congruence needs from a CPU libm function. -/
structure CpuFn (cpuf : W → W) : Prop where
  nan : ∀ x, isNaN (cpuf x) = isNaN x
  zero_sign : ∀ x x', isNaN x = false → isNaN x' = false → key x = key x' → key (cpuf x) = key (cpuf x')

theorem same_refl (p : W) : Same p p := by
  cases h : isNaN p with
  | true => exact Or.inl ⟨h, h⟩
  | false => exact Or.inr ⟨h, h, rfl⟩

theorem same_nan (p q : W) (h : Same p q) : isNaN p = isNaN q := by
  rcases h with ⟨h1, h2⟩ | ⟨h1, h2, _⟩ <;> rw [h1, h2]

theorem same_key (p q : W) (h : Same p q) (hp : isNaN p = false) : isNaN q = false ∧ key p = key q := by
  rcases h with ⟨h1, _⟩ | ⟨_, h2, h3⟩
  · rw [hp] at h1; cases h1
  · exact ⟨h2, h3⟩

/-- `Same` from equal NaN-ness and equal keys of non-NaN values. -/
theorem same_of (r r' : W) (hn : isNaN r = isNaN r') (hk : isNaN r = false → key r = key r') : Same r r' := by
  cases h : isNaN r with
  | true => exact Or.inl ⟨h, by rw [← hn]; exact h⟩
  | false => exact Or.inr ⟨h, by rw [← hn]; exact h, hk h⟩

theorem same_of_nan (r r' : W) (h1 : isNaN r = true) (h2 : isNaN r' = true) : Same r r' := Or.inl ⟨h1, h2⟩

theorem contains_congr (v : RowIv) (p q : W) (h : Same p q) (hc : Contains v p) : Contains v q := by
  have hn := same_nan p q h
  refine ⟨fun hq => hc.1 (by rw [hn]; exact hq), fun hv => by rw [← hn]; exact hc.2.1 hv, fun hq => ?_⟩
  have hp : isNaN p = false := by rw [hn]; exact hq
  have := (same_key p q h hp).2
  have := hc.2.2 hp
  omega

theorem fneg_congr (x x' : W) (h : Same x x') : Same (fneg x) (fneg x') := by
  apply same_of
  · rw [isNaN_fneg, isNaN_fneg]; exact same_nan x x' h
  · intro hn
    rw [isNaN_fneg] at hn
    rw [key_fneg, key_fneg, (same_key x x' h hn).2]

theorem fabs_congr (x x' : W) (h : Same x x') : Same (fabs x) (fabs x') := by
  apply same_of
  · rw [isNaN_fabs, isNaN_fabs]; exact same_nan x x' h
  · intro hn
    rw [isNaN_fabs] at hn
    rw [key_fabs, key_fabs, (same_key x x' h hn).2]

theorem add_congr (O : Ops) (L : ArithLaws O) (x x' y y' : W) (hx : Same x x') (hy : Same y y') :
    Same (O.add x y) (O.add x' y') := by
  have nx := same_nan x x' hx
  have ny := same_nan y y' hy
  cases hxn : isNaN x with
  | true => exact same_of_nan _ _ ((L.add_nan_iff _ _).2 (Or.inl hxn)) ((L.add_nan_iff _ _).2 (Or.inl (by rw [← nx]; exact hxn)))
  | false =>
    cases hyn : isNaN y with
    | true =>
      exact same_of_nan _ _ ((L.add_nan_iff _ _).2 (Or.inr (Or.inl hyn)))
        ((L.add_nan_iff _ _).2 (Or.inr (Or.inl (by rw [← ny]; exact hyn))))
    | false =>
      have kx := same_key x x' hx hxn
      have ky := same_key y y' hy hyn
      have hn : isNaN (O.add x y) = isNaN (O.add x' y') := by
        apply Bool.eq_iff_iff.mpr
        rw [L.add_nan_iff, L.add_nan_iff, hxn, hyn, kx.1, ky.1, kx.2, ky.2]
      apply same_of _ _ hn
      intro h
      have h' : isNaN (O.add x' y') = false := by rw [← hn]; exact h
      have m1 := L.add_mono x x' y y' h h' (by omega) (by omega)
      have m2 := L.add_mono x' x y' y h' h (by omega) (by omega)
      omega

theorem sub_congr (O : Ops) (L : ArithLaws O) (x x' y y' : W) (hx : Same x x') (hy : Same y y') :
    Same (O.sub x y) (O.sub x' y') := by
  have nx := same_nan x x' hx
  have ny := same_nan y y' hy
  cases hxn : isNaN x with
  | true => exact same_of_nan _ _ ((L.sub_nan_iff _ _).2 (Or.inl hxn)) ((L.sub_nan_iff _ _).2 (Or.inl (by rw [← nx]; exact hxn)))
  | false =>
    cases hyn : isNaN y with
    | true =>
      exact same_of_nan _ _ ((L.sub_nan_iff _ _).2 (Or.inr (Or.inl hyn)))
        ((L.sub_nan_iff _ _).2 (Or.inr (Or.inl (by rw [← ny]; exact hyn))))
    | false =>
      have kx := same_key x x' hx hxn
      have ky := same_key y y' hy hyn
      have hn : isNaN (O.sub x y) = isNaN (O.sub x' y') := by
        apply Bool.eq_iff_iff.mpr
        rw [L.sub_nan_iff, L.sub_nan_iff, hxn, hyn, kx.1, ky.1, kx.2, ky.2]
      apply same_of _ _ hn
      intro h
      have h' : isNaN (O.sub x' y') = false := by rw [← hn]; exact h
      have m1 := L.sub_mono x x' y y' h h' (by omega) (by omega)
      have m2 := L.sub_mono x' x y' y h' h (by omega) (by omega)
      omega

/-- `mul` in the left operand, for any right operand. -/
theorem mul_congr_left (O : Ops) (L : ArithLaws O) (x x' y : W) (hx : Same x x') :
    Same (O.mul x y) (O.mul x' y) := by
  have nx := same_nan x x' hx
  cases hxn : isNaN x with
  | true => exact same_of_nan _ _ ((L.mul_nan_iff _ _).2 (Or.inl hxn)) ((L.mul_nan_iff _ _).2 (Or.inl (by rw [← nx]; exact hxn)))
  | false =>
    have kx := same_key x x' hx hxn
    have hn : isNaN (O.mul x y) = isNaN (O.mul x' y) := by
      apply Bool.eq_iff_iff.mpr
      rw [L.mul_nan_iff, L.mul_nan_iff, hxn, kx.1, kx.2]
    apply same_of _ _ hn
    intro h
    have h' : isNaN (O.mul x' y) = false := by rw [← hn]; exact h
    by_cases hs : 0 ≤ key y
    · have m1 := L.mul_mono_left x x' y h h' hs (by omega)
      have m2 := L.mul_mono_left x' x y h' h hs (by omega)
      omega
    · have m1 := L.mul_anti_left x x' y h h' (by omega) (by omega)
      have m2 := L.mul_anti_left x' x y h' h (by omega) (by omega)
      omega

theorem same_trans (p q r : W) (h1 : Same p q) (h2 : Same q r) : Same p r := by
  apply same_of
  · rw [same_nan p q h1, same_nan q r h2]
  · intro hp
    have a := same_key p q h1 hp
    have b := same_key q r h2 a.1
    omega

theorem mul_comm_same (O : Ops) (L : ArithLaws O) (x y : W) : Same (O.mul x y) (O.mul y x) :=
  same_of _ _ (L.mul_comm x y).1 (L.mul_comm x y).2

theorem mul_congr (O : Ops) (L : ArithLaws O) (x x' y y' : W) (hx : Same x x') (hy : Same y y') :
    Same (O.mul x y) (O.mul x' y') :=
  same_trans _ _ _ (mul_congr_left O L x x' y hx)
    (same_trans _ _ _ (mul_comm_same O L x' y)
      (same_trans _ _ _ (mul_congr_left O L y y' x' hy) (mul_comm_same O L y' x')))

/-- `div` for a divisor whose key is not zero. -/
theorem div_congr (O : Ops) (L : ArithLaws O) (x x' y y' : W) (hx : Same x x') (hy : Same y y')
    (h0 : key y ≠ 0) (h0' : key y' ≠ 0) : Same (O.div x y) (O.div x' y') := by
  have nx := same_nan x x' hx
  have ny := same_nan y y' hy
  cases hxn : isNaN x with
  | true =>
    exact same_of_nan _ _ ((L.div_nan_iff _ _ h0).2 (Or.inl hxn))
      ((L.div_nan_iff _ _ h0').2 (Or.inl (by rw [← nx]; exact hxn)))
  | false =>
    cases hyn : isNaN y with
    | true =>
      exact same_of_nan _ _ ((L.div_nan_iff _ _ h0).2 (Or.inr (Or.inl hyn)))
        ((L.div_nan_iff _ _ h0').2 (Or.inr (Or.inl (by rw [← ny]; exact hyn))))
    | false =>
      have kx := same_key x x' hx hxn
      have ky := same_key y y' hy hyn
      have hn : isNaN (O.div x y) = isNaN (O.div x' y') := by
        apply Bool.eq_iff_iff.mpr
        rw [L.div_nan_iff _ _ h0, L.div_nan_iff _ _ h0', hxn, hyn, kx.1, ky.1, kx.2, ky.2]
      have hm : isNaN (O.div x y) = isNaN (O.div x' y) := by
        apply Bool.eq_iff_iff.mpr
        rw [L.div_nan_iff _ _ h0, L.div_nan_iff _ _ h0, hxn, kx.1, kx.2]
      apply same_of _ _ hn
      intro h
      have h' : isNaN (O.div x' y') = false := by rw [← hn]; exact h
      have hmid : isNaN (O.div x' y) = false := by rw [← hm]; exact h
      have e1 : key (O.div x y) = key (O.div x' y) := by
        by_cases hs : 0 < key y
        · have m1 := L.div_mono_num x x' y h hmid hs (by omega)
          have m2 := L.div_mono_num x' x y hmid h hs (by omega)
          omega
        · have m1 := L.div_anti_num x x' y h hmid (by omega) (by omega)
          have m2 := L.div_anti_num x' x y hmid h (by omega) (by omega)
          omega
      have e2 : key (O.div x' y) = key (O.div x' y') := by
        by_cases hs : 0 < key y
        · have d1 := L.div_den_pos x' y y' hmid h' hs (by omega)
          have d2 := L.div_den_pos x' y' y h' hmid (by omega) (by omega)
          by_cases he : 0 ≤ key x'
          · have := d1.1 he; have := d2.1 he; omega
          · have := d1.2 (by omega); have := d2.2 (by omega); omega
        · have d1 := L.div_den_neg x' y y' hmid h' (by omega) (by omega)
          have d2 := L.div_den_neg x' y' y h' hmid (by omega) (by omega)
          by_cases he : 0 ≤ key x'
          · have := d1.1 he; have := d2.1 he; omega
          · have := d1.2 (by omega); have := d2.2 (by omega); omega
      omega

theorem evalDiv_congr (O : Ops) (L : ArithLaws O) (x x' y y' : W) (hx : Same x x') (hy : Same y y') :
    Same (evalDiv O x y) (evalDiv O x' y') := by
  have nx := same_nan x x' hx
  have ny := same_nan y y' hy
  cases hxn : isNaN x with
  | true =>
    exact same_of_nan _ _ (evalDiv_nan_of_nan O L x y (Or.inl hxn))
      (evalDiv_nan_of_nan O L x' y' (Or.inl (by rw [← nx]; exact hxn)))
  | false =>
    cases hyn : isNaN y with
    | true =>
      exact same_of_nan _ _ (evalDiv_nan_of_nan O L x y (Or.inr hyn))
        (evalDiv_nan_of_nan O L x' y' (Or.inr (by rw [← ny]; exact hyn)))
    | false =>
      have ky := same_key y y' hy hyn
      by_cases hin : -4427486594234968593 < key y ∧ key y < 4427486594234968593
      · exact same_of_nan _ _ (evalDiv_guard O x y hyn hin.1 hin.2)
          (evalDiv_guard O x' y' ky.1 (by omega) (by omega))
      · have ho : key y ≤ -4427486594234968593 ∨ 4427486594234968593 ≤ key y := by omega
        rw [evalDiv_out O x y hyn ho, evalDiv_out O x' y' ky.1 (by omega)]
        exact div_congr O L x x' y y' hx hy (by omega) (by omega)

theorem evalMin_congr (O : Ops) (L : ArithLaws O) (x x' y y' : W) (hx : Same x x') (hy : Same y y') :
    Same (evalMin O x y) (evalMin O x' y') := by
  have nx := same_nan x x' hx
  have ny := same_nan y y' hy
  unfold evalMin
  rw [← nx, ← ny]
  cases hxn : isNaN x with
  | true => simp only [Bool.true_or, ite_true]; exact same_refl NAN
  | false =>
    cases hyn : isNaN y with
    | true => simp only [Bool.or_true, ite_true]; exact same_refl NAN
    | false =>
      simp only [Bool.or_self, Bool.false_eq_true, ite_false]
      have kx := same_key x x' hx hxn
      have ky := same_key y y' hy hyn
      have m := L.min_key x y hxn hyn
      have m' := L.min_key x' y' kx.1 ky.1
      exact Or.inr ⟨m.1, m'.1, by rw [m.2, m'.2, kx.2, ky.2]⟩

theorem evalMax_congr (O : Ops) (L : ArithLaws O) (x x' y y' : W) (hx : Same x x') (hy : Same y y') :
    Same (evalMax O x y) (evalMax O x' y') := by
  have nx := same_nan x x' hx
  have ny := same_nan y y' hy
  unfold evalMax
  rw [← nx, ← ny]
  cases hxn : isNaN x with
  | true => simp only [Bool.true_or, ite_true]; exact same_refl NAN
  | false =>
    cases hyn : isNaN y with
    | true => simp only [Bool.or_true, ite_true]; exact same_refl NAN
    | false =>
      simp only [Bool.or_self, Bool.false_eq_true, ite_false]
      have kx := same_key x x' hx hxn
      have ky := same_key y y' hy hyn
      have m := L.max_key x y hxn hyn
      have m' := L.max_key x' y' kx.1 ky.1
      exact Or.inr ⟨m.1, m'.1, by rw [m.2, m'.2, kx.2, ky.2]⟩

/-- A comparison through keys sees only `Same`. -/
theorem flt_congr (x x' y y' : W) (hx : Same x x') (hy : Same y y') : flt x y = flt x' y' := by
  have nx := same_nan x x' hx
  have ny := same_nan y y' hy
  unfold flt
  rw [← nx, ← ny]
  cases hxn : isNaN x with
  | true => simp
  | false =>
    cases hyn : isNaN y with
    | true => simp
    | false => rw [(same_key x x' hx hxn).2, (same_key y y' hy hyn).2]

theorem evalGreater_congr (x x' y y' : W) (hx : Same x x') (hy : Same y y') :
    Same (evalGreater x y) (evalGreater x' y') := by
  unfold evalGreater
  rw [← same_nan x x' hx, ← same_nan y y' hy, flt_congr y y' x x' hy hx]
  exact same_refl _

theorem evalIf_congr (c c' t t' e e' : W) (hc : Same c c') (ht : Same t t') (he : Same e e') :
    Same (evalIf c t e) (evalIf c' t' e') := by
  unfold evalIf
  rw [flt_congr ZERO ZERO c c' (same_refl ZERO) hc]
  split
  · exact ht
  · exact he

theorem cpu_congr (cpuf : W → W) (C : CpuFn cpuf) (x x' : W) (h : Same x x') : Same (cpuf x) (cpuf x') := by
  apply same_of
  · rw [C.nan, C.nan]; exact same_nan x x' h
  · intro hn
    rw [C.nan] at hn
    have k := same_key x x' h hn
    exact C.zero_sign x x' hn k.1 k.2

theorem evalUn_congr (O : Ops) (L : ArithLaws O) (cpuExp cpuTanh : W → W) (Ce : CpuFn cpuExp)
    (Ct : CpuFn cpuTanh) (Re : ExpRange cpuExp) (op : UnOp) (x x' : W) (h : Same x x') :
    Same (evalUn O cpuExp cpuTanh op x) (evalUn O cpuExp cpuTanh op x') := by
  cases op with
  | neg => exact fneg_congr x x' h
  | abs => exact fabs_congr x x' h
  | square => exact mul_congr O L x x' x x' h h
  | exp =>
    simp only [evalUn, evalExp]
    rw [flt_congr EXP_LIMIT EXP_LIMIT x x' (same_refl _) h]
    split
    · exact same_refl _
    · exact cpu_congr cpuExp Ce x x' h
  | tanh => exact cpu_congr cpuTanh Ct x x' h
  | logistic =>
    simp only [evalUn, evalLogistic]
    have hc := cpu_congr cpuExp Ce _ _ (fneg_congr x x' h)
    have hs := add_congr O L ONE ONE _ _ (same_refl ONE) hc
    have k1 := key_ONE
    -- the divisor `1 + exp(-x)` is NaN or at least `1`, so its key is not zero
    have nz : ∀ z : W, key (O.add ONE (cpuExp (fneg z))) ≠ 0 := by
      intro z
      cases hz : isNaN z with
      | true =>
        have : isNaN (O.add ONE (cpuExp (fneg z))) = true :=
          (L.add_nan_iff _ _).2 (Or.inr (Or.inl (by rw [Ce.nan, isNaN_fneg]; exact hz)))
        have := key_nan _ this
        have kT := TOPi_val
        omega
      | false =>
        have hnz : isNaN (fneg z) = false := by rw [isNaN_fneg]; exact hz
        have := one_add_ge_one O L _ (by rw [Ce.nan]; exact hnz) (Re.nonneg _ hnz)
        omega
    exact div_congr O L ONE ONE _ _ (same_refl ONE) hs (nz x) (nz x')
  | gauss =>
    simp only [evalUn, evalGauss]
    exact cpu_congr cpuExp Ce _ _ (mul_congr O L _ _ _ _ (fneg_congr x x' h) h)

theorem evalBin_congr (O : Ops) (L : ArithLaws O) (op : BinOp) (x x' y y' : W) (hx : Same x x')
    (hy : Same y y') : Same (evalBin O op x y) (evalBin O op x' y') := by
  cases op with
  | add => exact add_congr O L x x' y y' hx hy
  | sub => exact sub_congr O L x x' y y' hx hy
  | mul => exact mul_congr O L x x' y y' hx hy
  | div => exact evalDiv_congr O L x x' y y' hx hy
  | min => exact evalMin_congr O L x x' y y' hx hy
  | max => exact evalMax_congr O L x x' y y' hx hy
  | greater => exact evalGreater_congr x x' y y' hx hy

/-- Two rows that differ only in zero signs and NaN payloads give values that differ only in that way. -/
theorem eval_congr (O : Ops) (L : ArithLaws O) (cpuExp cpuTanh : W → W) (Ce : CpuFn cpuExp)
    (Ct : CpuFn cpuTanh) (Re : ExpRange cpuExp) (row row' : Nat → W) (h : ∀ i, Same (row i) (row' i))
    (t : Tree) : Same (eval O cpuExp cpuTanh row t) (eval O cpuExp cpuTanh row' t) := by
  induction t with
  | const v => exact same_refl v
  | input i => exact h i
  | un op k ih => exact evalUn_congr O L cpuExp cpuTanh Ce Ct Re op _ _ ih
  | bin op a b iha ihb => exact evalBin_congr O L op _ _ _ _ iha ihb
  | ite c t e ihc iht ihe => exact evalIf_congr _ _ _ _ _ _ ihc iht ihe

end Rcsr.FlatBound.Interval
