import RcsrCore.FlatBound.Interval.Unary

/-!
The libm hypotheses and soundness of `exp_guarded`, `tanh`, `logistic` and `gauss` of `rows.rs`, against the
evaluator arms `Exp`, `Tanh`, `Logistic` and `Gauss` of `rcsr-engine/src/expr.rs`.

`ivf` computes the endpoints (the device libm on the device, the host libm in the mirror). `cpuf` is the function
the CPU evaluator calls. The mirror is the case `ivf = cpuf`.

Limits: `LibmPair`, `ExpRange` and `TanhRange` are assumptions about closed or unverified library code. The
evidence is a measurement per field. No theorem here says that a libm satisfies them.
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim Rcsr.FlatBound.Rows

/-- What the proofs need from an endpoint function and a CPU function of one monotone real function. `U` is the
cross-monotonicity defect in steps of the order key. -/
structure LibmPair (ivf cpuf : W → W) (U : Int) : Prop where
  /-- The CPU function is NaN exactly on NaN. -/
  nan_cpu : ∀ x, isNaN (cpuf x) = isNaN x
  /-- The endpoint function gives a number on a number. -/
  num_iv : ∀ x, isNaN x = false → isNaN (ivf x) = false
  /-- Lower defect: an endpoint value at `l` is at most `U` steps above the CPU value at any `x >= l`. -/
  lo : ∀ l x, isNaN l = false → isNaN x = false → key l ≤ key x → key (ivf l) ≤ key (cpuf x) + U
  /-- Upper defect. -/
  hi : ∀ x h, isNaN x = false → isNaN h = false → key x ≤ key h → key (cpuf x) ≤ key (ivf h) + U
  /-- Overflow agreement: where the endpoint function gives `+inf`, the CPU function gives `+inf` from there on. -/
  ovf : ∀ l x, isNaN l = false → isNaN x = false → key l ≤ key x → key (ivf l) = TOPi → key (cpuf x) = TOPi
  /-- The endpoint function never gives `-inf`. -/
  no_neg_inf : ∀ x, isNaN x = false → -TOPi < key (ivf x)

/-- Range of the CPU `exp`: the clamps at `0` and at `1`. -/
structure ExpRange (cpuExp : W → W) : Prop where
  nonneg : ∀ x, isNaN x = false → 0 ≤ key (cpuExp x)
  le_one : ∀ x, isNaN x = false → key x ≤ 0 → key (cpuExp x) ≤ key ONE

/-- Range of the CPU `tanh`: the clamps at `-1` and at `1`. -/
structure TanhRange (cpuTanh : W → W) : Prop where
  bound : ∀ x, isNaN x = false → key NEG_ONE ≤ key (cpuTanh x) ∧ key (cpuTanh x) ≤ key ONE

theorem toInt_neg_of_nonneg (u : W) (hu : 0 ≤ u.toInt) : (-u).toInt = -u.toInt := by
  have hb := BitVec.toInt_lt (x := u)
  rw [BitVec.toInt_neg]
  apply Int.bmod_eq_of_le <;> omega

/-- Lower endpoint: `dn (ivf l)` is at or below the CPU value at any `x >= l`. The `+inf` case uses `ovf`. -/
theorem dn_le_value (ivf cpuf : W → W) (u : W) (hu : 0 ≤ u.toInt) (P : LibmPair ivf cpuf u.toInt)
    (l x : W) (hl : isNaN l = false) (hx : isNaN x = false) (hlx : key l ≤ key x) :
    key (dn u (ivf l)) ≤ key (cpuf x) ∧ isNaN (dn u (ivf l)) = false := by
  have n1 := P.num_iv l hl
  have n2 : isNaN (cpuf x) = false := by rw [P.nan_cpu]; exact hx
  have r1 := key_range (ivf l) n1
  have r2 := key_range (cpuf x) n2
  have h1 := P.lo l x hl hx hlx
  refine ⟨?_, by rw [dn, step_nan]; exact n1⟩
  unfold dn
  by_cases ht : key (ivf l) = TOPi
  · rw [step_inf _ _ (Or.inl ht), ht, P.ovf l x hl hx hlx ht]; omega
  · by_cases hb : key (ivf l) = -TOPi
    · rw [step_inf _ _ (Or.inr hb)]; omega
    · rw [step_key _ _ n1 (by omega) (by omega), toInt_neg_of_nonneg u hu]; omega

/-- Upper endpoint: the CPU value at any `x <= h` is at or below `up (ivf h)`. -/
theorem value_le_up (ivf cpuf : W → W) (u : W) (hu : 0 ≤ u.toInt) (P : LibmPair ivf cpuf u.toInt)
    (x h : W) (hx : isNaN x = false) (hh : isNaN h = false) (hxh : key x ≤ key h) :
    key (cpuf x) ≤ key (up u (ivf h)) ∧ isNaN (up u (ivf h)) = false := by
  have n1 := P.num_iv h hh
  have n2 : isNaN (cpuf x) = false := by rw [P.nan_cpu]; exact hx
  have r1 := key_range (ivf h) n1
  have r2 := key_range (cpuf x) n2
  have h1 := P.hi x h hx hh hxh
  have h2 := P.no_neg_inf h hh
  refine ⟨?_, by rw [up, step_nan]; exact n1⟩
  unfold up
  by_cases ht : key (ivf h) = TOPi
  · rw [step_inf _ _ (Or.inl ht)]; omega
  · rw [step_key _ _ n1 h2 (by omega)]; omega

/-- `exp_raw` bounds the CPU `exp` on a box of arguments, with non-NaN endpoints and a non-negative lower one. -/
theorem expRaw_sound (O : Ops) (L : ArithLaws O) (ivExp cpuExp : W → W) (u : W) (hu : 0 ≤ u.toInt)
    (P : LibmPair ivExp cpuExp u.toInt) (R : ExpRange cpuExp) (lo hi x : W)
    (wl : isNaN lo = false) (wh : isNaN hi = false) (hx : isNaN x = false)
    (h1 : key lo ≤ key x) (h2 : key x ≤ key hi) :
    key (expRaw O ivExp u lo hi).1 ≤ key (cpuExp x) ∧ key (cpuExp x) ≤ key (expRaw O ivExp u lo hi).2 ∧
      0 ≤ key (expRaw O ivExp u lo hi).1 ∧
      isNaN (expRaw O ivExp u lo hi).1 = false ∧ isNaN (expRaw O ivExp u lo hi).2 = false := by
  have k := consts_not_nan
  have d := dn_le_value ivExp cpuExp u hu P lo x wl hx h1
  have v := value_le_up ivExp cpuExp u hu P x hi hx wh h2
  have mx := L.max_key _ _ d.2 k.2.2.1
  have nn := R.nonneg x hx
  simp only [expRaw, mx.2, key_ZERO]
  exact ⟨by omega, v.1, by omega, mx.1, v.2⟩

/-- The `Exp` arm of `eval`: `+inf` above 700. -/
def evalExp (cpuExp : W → W) (x : W) : W := if flt EXP_LIMIT x then PINF else cpuExp x

theorem exp_sound (O : Ops) (L : ArithLaws O) (ivExp cpuExp : W → W) (u : W) (hu : 0 ≤ u.toInt)
    (P : LibmPair ivExp cpuExp u.toInt) (R : ExpRange cpuExp) (a : RowIv) (x : W)
    (wa : WF a) (ha : Contains a x) :
    Contains (unaryNan a (expGuarded O ivExp u)) (evalExp cpuExp x) ∧ WF (unaryNan a (expGuarded O ivExp u)) := by
  obtain ⟨wal, wah⟩ := wa
  have k := consts_not_nan
  have kl := key_EXP_LIMIT
  have dl := dn_le_value ivExp cpuExp u hu P a.lo
  have mxl := L.max_key (dn u (ivExp a.lo)) ZERO (by rw [dn, step_nan]; exact P.num_iv _ wal) k.2.2.1
  have wfb : WF (expGuarded O ivExp u a) := by
    constructor
    · simp only [expGuarded]; split
      · exact k.1
      · exact mxl.1
    · simp only [expGuarded]; split
      · exact k.1
      · rw [up, step_nan]; exact P.num_iv _ wah
  refine ⟨unaryNan_sound a _ x _ ha ?_ (fun hx => ?_), unaryNan_wf a _ wfb⟩
  · unfold evalExp
    cases hx : isNaN x with
    | true => simp [flt, hx, P.nan_cpu]
    | false => split
               · exact k.1
               · rw [P.nan_cpu]; exact hx
  · obtain ⟨hx1, hx2⟩ := ha.2.2 hx
    have rx := key_range x hx
    have ncx : isNaN (cpuExp x) = false := by rw [P.nan_cpu]; exact hx
    have rc := key_range (cpuExp x) ncx
    unfold evalExp
    by_cases hg : flt EXP_LIMIT x = true
    · -- the evaluator returns `+inf`
      simp only [hg, ite_true, key_PINF]
      rw [flt_iff _ _ k.2.2.2.2.2.2.2 hx] at hg
      constructor
      · simp only [expGuarded]; split
        · rw [key_PINF]; omega
        · have := key_range _ mxl.1; omega
      · have : flt EXP_LIMIT a.hi = true := by rw [flt_iff _ _ k.2.2.2.2.2.2.2 wah]; omega
        simp only [expGuarded, this, ite_true, key_PINF]; omega
    · have hg2 : flt EXP_LIMIT x = false := by simpa using hg
      simp only [hg2, Bool.false_eq_true, ite_false]
      have hg' : ¬ key EXP_LIMIT < key x := by rw [← flt_iff _ _ k.2.2.2.2.2.2.2 hx]; exact hg
      have hlo : flt EXP_LIMIT a.lo = false := by
        cases h : flt EXP_LIMIT a.lo with
        | false => rfl
        | true => rw [flt_iff _ _ k.2.2.2.2.2.2.2 wal] at h; omega
      constructor
      · simp only [expGuarded, hlo, Bool.false_eq_true, ite_false, mxl.2, key_ZERO]
        have := (dl x wal hx hx1).1
        have := R.nonneg x hx
        omega
      · cases hh : flt EXP_LIMIT a.hi with
        | true => simp only [expGuarded, hh, ite_true, key_PINF]; omega
        | false =>
          simp only [expGuarded, hh, Bool.false_eq_true, ite_false]
          exact (value_le_up ivExp cpuExp u hu P x a.hi hx wah hx2).1

theorem tanh_sound (O : Ops) (L : ArithLaws O) (ivTanh cpuTanh : W → W) (u : W) (hu : 0 ≤ u.toInt)
    (P : LibmPair ivTanh cpuTanh u.toInt) (R : TanhRange cpuTanh) (a : RowIv) (x : W)
    (wa : WF a) (ha : Contains a x) :
    Contains (unaryNan a (tanhBody O ivTanh u)) (cpuTanh x) ∧ WF (unaryNan a (tanhBody O ivTanh u)) := by
  obtain ⟨wal, wah⟩ := wa
  have k := consts_not_nan
  have nl : isNaN (dn u (ivTanh a.lo)) = false := by rw [dn, step_nan]; exact P.num_iv _ wal
  have nh : isNaN (up u (ivTanh a.hi)) = false := by rw [up, step_nan]; exact P.num_iv _ wah
  have mx := L.max_key _ _ nl k.2.2.2.2.1
  have mn := L.min_key _ _ nh k.2.2.2.1
  refine ⟨unaryNan_sound a _ x _ ha (P.nan_cpu x) (fun hx => ?_), unaryNan_wf a _ ⟨mx.1, mn.1⟩⟩
  obtain ⟨hx1, hx2⟩ := ha.2.2 hx
  have d := (dn_le_value ivTanh cpuTanh u hu P a.lo x wal hx hx1).1
  have v := (value_le_up ivTanh cpuTanh u hu P x a.hi hx wah hx2).1
  have r := R.bound x hx
  simp only [tanhBody, mx.2, mn.2]
  omega

/-- The `Logistic` arm of `eval`: `1.0 / (1.0 + (-a).exp())`. -/
def evalLogistic (O : Ops) (cpuExp : W → W) (x : W) : W := O.div ONE (O.add ONE (cpuExp (fneg x)))

/-- `1 + e` for a non-NaN `e >= 0`: not NaN and at least `1`. -/
theorem one_add_ge_one (O : Ops) (L : ArithLaws O) (e : W) (he : isNaN e = false) (h0 : 0 ≤ key e) :
    isNaN (O.add ONE e) = false ∧ key ONE ≤ key (O.add ONE e) := by
  have k := consts_not_nan
  have k1 := key_ONE
  have kT := TOPi_val
  have nn : ∀ q : W, isNaN q = false → isNaN (O.add ONE q) = false := by
    intro q hq
    cases h : isNaN (O.add ONE q) with
    | false => rfl
    | true =>
      rcases (L.add_nan_iff ONE q).1 h with h | h | h | h
      · simp [k] at h
      · simp [hq] at h
      · omega
      · omega
  have s := nn e he
  have s0 := nn ZERO k.2.2.1
  have m := L.add_mono ONE ONE ZERO e s0 s (by omega) (by rw [key_ZERO]; exact h0)
  rw [L.add_zero ONE k.2.2.2.1] at m
  exact ⟨s, m⟩

theorem logistic_sound (O : Ops) (L : ArithLaws O) (ivExp cpuExp : W → W) (u : W) (hu : 0 ≤ u.toInt)
    (P : LibmPair ivExp cpuExp u.toInt) (R : ExpRange cpuExp) (a : RowIv) (x : W)
    (wa : WF a) (ha : Contains a x) :
    Contains (unaryNan a (logisticBody O ivExp u)) (evalLogistic O cpuExp x) ∧
      WF (unaryNan a (logisticBody O ivExp u)) := by
  obtain ⟨wal, wah⟩ := wa
  have k := consts_not_nan
  have k1 := key_ONE
  have kT := TOPi_val
  have nfl : isNaN (fneg a.lo) = false := by rw [isNaN_fneg]; exact wal
  have nfh : isNaN (fneg a.hi) = false := by rw [isNaN_fneg]; exact wah
  -- `1 / d` for a non-NaN `d >= 1` is not NaN
  have dnum : ∀ d : W, isNaN d = false → key ONE ≤ key d → isNaN (O.div ONE d) = false := by
    intro d hd h1
    cases h : isNaN (O.div ONE d) with
    | false => rfl
    | true =>
      rcases (L.div_nan_iff ONE d (by omega)).1 h with h | h | h
      · simp [k] at h
      · simp [hd] at h
      · omega
  -- the endpoints of `exp_raw`, from any point of the box; used for the WF part with `x := -a.hi`
  have raw := expRaw_sound O L ivExp cpuExp u hu P R (fneg a.hi) (fneg a.lo)
  have e1n : isNaN (expRaw O ivExp u (fneg a.hi) (fneg a.lo)).1 = false := by
    have nl : isNaN (dn u (ivExp (fneg a.hi))) = false := by rw [dn, step_nan]; exact P.num_iv _ nfh
    exact (L.max_key _ _ nl k.2.2.1).1
  have e1p : 0 ≤ key (expRaw O ivExp u (fneg a.hi) (fneg a.lo)).1 := by
    have nl : isNaN (dn u (ivExp (fneg a.hi))) = false := by rw [dn, step_nan]; exact P.num_iv _ nfh
    simp only [expRaw, (L.max_key _ _ nl k.2.2.1).2, key_ZERO]; omega
  have e2n : isNaN (expRaw O ivExp u (fneg a.hi) (fneg a.lo)).2 = false := by
    simp only [expRaw]; rw [up, step_nan]; exact P.num_iv _ nfl
  have a1 := one_add_ge_one O L _ e1n e1p
  refine ⟨unaryNan_sound a _ x _ ha ?_ (fun hx => ?_), unaryNan_wf a _ ?_⟩
  · -- NaN exactly on NaN
    unfold evalLogistic
    cases hx : isNaN x with
    | true =>
      have hc : isNaN (cpuExp (fneg x)) = true := by rw [P.nan_cpu, isNaN_fneg]; exact hx
      have hs : isNaN (O.add ONE (cpuExp (fneg x))) = true := (L.add_nan_iff _ _).2 (Or.inr (Or.inl hc))
      cases hd : isNaN (O.div ONE (O.add ONE (cpuExp (fneg x)))) with
      | true => rfl
      | false =>
        -- a NaN divisor has a non-zero key, so D1 applies
        have hk := key_nan _ hs
        have := (L.div_nan_iff ONE (O.add ONE (cpuExp (fneg x))) (by omega)).2 (Or.inr (Or.inl hs))
        rw [this] at hd; cases hd
    | false =>
      have hnx : isNaN (fneg x) = false := by rw [isNaN_fneg]; exact hx
      have hc : isNaN (cpuExp (fneg x)) = false := by rw [P.nan_cpu]; exact hnx
      have s := one_add_ge_one O L _ hc (R.nonneg _ hnx)
      exact dnum _ s.1 s.2
  · obtain ⟨hx1, hx2⟩ := ha.2.2 hx
    have hnx : isNaN (fneg x) = false := by rw [isNaN_fneg]; exact hx
    have r := raw (fneg x) nfh nfl hnx (by simp only [key_fneg]; omega) (by simp only [key_fneg]; omega)
    have hc : isNaN (cpuExp (fneg x)) = false := by rw [P.nan_cpu]; exact hnx
    have sc := one_add_ge_one O L _ hc (R.nonneg _ hnx)
    have s2 := one_add_ge_one O L _ r.2.2.2.2 (by omega)
    have m1 := L.add_mono ONE ONE _ _ a1.1 sc.1 (by omega) r.1
    have m2 := L.add_mono ONE ONE _ _ sc.1 s2.1 (by omega) r.2.1
    have d1 := dnum _ a1.1 a1.2
    have dc := dnum _ sc.1 sc.2
    have d2 := dnum _ s2.1 s2.2
    simp only [logisticBody, evalLogistic]
    exact ⟨(L.div_den_pos ONE _ _ dc d2 (by omega) m2).1 (by omega),
           (L.div_den_pos ONE _ _ d1 dc (by omega) m1).1 (by omega)⟩
  · have s2 := one_add_ge_one O L _ e2n (by
      have nfl' := P.num_iv _ nfl
      have h2 := P.no_neg_inf _ nfl
      have r := key_range _ nfl'
      -- `up` of a number above `-inf`: the CPU value at the same point is below it, and that value is `>= 0`
      have v := (value_le_up ivExp cpuExp u hu P (fneg a.lo) (fneg a.lo) nfl nfl (by omega)).1
      have := R.nonneg _ nfl
      simp only [expRaw]; omega)
    exact ⟨dnum _ s2.1 s2.2, dnum _ a1.1 a1.2⟩

/-- The `Gauss` arm of `eval`: `(-a * a).exp()`. -/
def evalGauss (O : Ops) (cpuExp : W → W) (x : W) : W := cpuExp (O.mul (fneg x) x)

theorem gauss_sound (O : Ops) (L : ArithLaws O) (ivExp cpuExp : W → W) (u : W) (hu : 0 ≤ u.toInt)
    (P : LibmPair ivExp cpuExp u.toInt) (R : ExpRange cpuExp) (a : RowIv) (x : W)
    (wa : WF a) (ha : Contains a x) :
    Contains (unaryNan a (gaussBody O ivExp u)) (evalGauss O cpuExp x) ∧
      WF (unaryNan a (gaussBody O ivExp u)) := by
  obtain ⟨wal, wah⟩ := wa
  have k := consts_not_nan
  -- the square endpoints are never NaN, also for an empty box
  have sl := L.mul_self_nonneg a.lo wal
  have sh := L.mul_self_nonneg a.hi wah
  have smx := L.max_key _ _ sl.1 sh.1
  have sqn : isNaN (squareIv O a.lo a.hi).1 = false ∧ isNaN (squareIv O a.lo a.hi).2 = false := by
    simp only [squareIv]
    split
    · exact ⟨sl.1, sh.1⟩
    · split
      · exact ⟨sh.1, sl.1⟩
      · exact ⟨k.2.2.1, smx.1⟩
  have n1 : isNaN (fneg (squareIv O a.lo a.hi).2) = false := by rw [isNaN_fneg]; exact sqn.2
  have n2 : isNaN (fneg (squareIv O a.lo a.hi).1) = false := by rw [isNaN_fneg]; exact sqn.1
  have dl : isNaN (dn u (ivExp (fneg (squareIv O a.lo a.hi).2))) = false := by
    rw [dn, step_nan]; exact P.num_iv _ n1
  have e1 := L.max_key _ _ dl k.2.2.1
  have e2n : isNaN (up u (ivExp (fneg (squareIv O a.lo a.hi).1))) = false := by
    rw [up, step_nan]; exact P.num_iv _ n2
  have o1 := L.max_key _ _ e1.1 k.2.2.1
  have o2 := L.min_key _ _ e2n k.2.2.2.1
  refine ⟨unaryNan_sound a _ x _ ha ?_ (fun hx => ?_), unaryNan_wf a _ ⟨o1.1, o2.1⟩⟩
  · unfold evalGauss
    rw [P.nan_cpu, (L.neg_mul x x).1, isNaN_square O L x]
  · obtain ⟨hx1, hx2⟩ := ha.2.2 hx
    have sq := squareIv_sound O L a.lo a.hi x wal wah hx hx1 hx2
    have sx := L.mul_self_nonneg x hx
    have nm := L.neg_mul x x
    have hm : isNaN (O.mul (fneg x) x) = false := by rw [nm.1]; exact sx.1
    have km := nm.2 sx.1
    have r := expRaw_sound O L ivExp cpuExp u hu P R _ _ (O.mul (fneg x) x) n1 n2 hm
      (by simp only [key_fneg]; omega) (by simp only [key_fneg]; omega)
    have le1 := R.le_one _ hm (by omega)
    simp only [gaussBody, evalGauss]
    simp only [expRaw] at r o1 o2 ⊢
    rw [o1.2, o2.2, key_ZERO]
    omega

end Rcsr.FlatBound.Interval
