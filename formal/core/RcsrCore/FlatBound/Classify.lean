import RcsrCore.TradingGpu.Band

/-!
Models of `RowIv`, `Thresholds::new`, `classify` and `class_of_value` in `rcsr-engine/src/flat_bound/rows.rs`,
and the interface between the book check (P3) and the interval rules (P4).

`classify_sound`: a row interval that contains the CPU value and is decided gives the class of the CPU value.
The theorem needs `stay <= enter`. `classify_unsound_without_order` is a counterexample without it.

Limits: `Contains` is a hypothesis here. The interval rules that establish it are proven elsewhere.
That the Rust functions equal these definitions on bit patterns rests on the vectors and the source hashes.
-/

namespace Rcsr.FlatBound.Rows
open Rcsr Rcsr.FloatOrd Rcsr.TradingGpu

/-- NaN state of a row interval: `NAN_NO`, `NAN_MAYBE`, `NAN_CERTAIN`. -/
inductive NanSt | no | maybe | certain
  deriving DecidableEq, Repr

/-- `RowIv`. -/
structure RowIv (F : Type) where
  lo : F
  hi : F
  nan : NanSt

/-- The decision a row gets against the thresholds: `RowClass`. -/
inductive RowClass | nonfinite | enter | stay | neither | undecided
  deriving DecidableEq, Repr

variable {F : Type} [FloatOrd F]

/-- The interval `v` describes the value `p`: NaN only if the state allows it, certainly NaN if the state says
so, and otherwise inside `[lo, hi]` in the key order. -/
def Contains (v : RowIv F) (p : F) : Prop :=
  (isNaN p = true → v.nan ≠ .no) ∧ (v.nan = .certain → isNaN p = true) ∧
  (isNaN p = false → key v.lo ≤ key p ∧ key p ≤ key v.hi)

/-- Endpoints are never NaN. -/
def WF (v : RowIv F) : Prop := isNaN v.lo = false ∧ isNaN v.hi = false

/-- `x == f64::INFINITY`. -/
def isPosInf (x : F) : Bool := !isNaN x && decide (key x = top F)
/-- `x == -f64::INFINITY`. -/
def isNegInf (x : F) : Bool := !isNaN x && decide (key x = -(top F))

/-- `classify`. -/
def classify (v : RowIv F) (t : Thr F) : RowClass :=
  if v.nan == .certain || isPosInf v.lo || isNegInf v.hi then .nonfinite
  else if v.nan != .no || isNegInf v.lo || isPosInf v.hi then .undecided
  else if gt v.lo t.enter then .enter
  else if le v.hi t.stay then .neither
  else if gt v.lo t.stay && le v.hi t.enter then .stay
  else .undecided

/-- `class_of_value`. -/
def classOfValue (t : Thr F) (p : F) : RowClass :=
  if !fin p then .nonfinite
  else if gt p t.enter then .enter
  else if gt p t.stay then .stay
  else .neither

/-- `Thresholds::new`: `zero` is `0.0`. -/
def thresholdsNew (A : Arith F) (zero threshold band : F) : Option (Thr F) :=
  let t := thrOf A threshold band
  if fin t.enter && fin t.stay && le zero band then some t else none

/-! ## The interface to the interval project (P4) -/

/-- What the book check assumes about a pair of thresholds. `Thresholds::new` tests the two finiteness facts.
`ordered` follows from them and `band >= 0` by the float laws of `ThrLaws`. -/
structure ThrOk (t : Thr F) : Prop where
  fin_enter : fin t.enter = true
  fin_stay : fin t.stay = true
  ordered : key t.stay ≤ key t.enter

/-- The float laws the book check needs of `+` and `-`. Delivered by the interval project: `ordered` is
`sub_mono` and `add_mono` of its arithmetic laws at a non-negative band, `add_zero` and `sub_zero` are its
zero laws. No theorem here proves them for `F64.add` and `F64.sub`. -/
structure ThrLaws (A : Arith F) (zero : F) : Prop where
  ordered : ∀ thr band : F, le zero band = true → fin (A.add thr band) = true → fin (A.sub thr band) = true →
    key (A.sub thr band) ≤ key (A.add thr band)
  add_zero : ∀ thr band : F, isNaN thr = false → feq band zero = true →
    isNaN (A.add thr band) = false ∧ key (A.add thr band) = key thr
  sub_zero : ∀ thr band : F, isNaN thr = false → feq band zero = true →
    isNaN (A.sub thr band) = false ∧ key (A.sub thr band) = key thr

/-- What the book check assumes about the row intervals of one slot: `iv r` is the interval of row `r` and
`val r` the CPU value. Delivered by the interval project (rule soundness composed with the stack machine). -/
structure RowsSound (n : Nat) (iv : Nat → RowIv F) (val : Nat → F) : Prop where
  contains : ∀ r, r < n → Contains (iv r) (val r)
  wf : ∀ r, r < n → WF (iv r)

/-- Thresholds that `Thresholds::new` returns satisfy `ThrOk`, given the float laws. -/
theorem thresholdsNew_ok (A : Arith F) (zero : F) (L : ThrLaws A zero) (threshold band : F) (t : Thr F)
    (h : thresholdsNew A zero threshold band = some t) : ThrOk t := by
  simp only [thresholdsNew, thrOf] at h
  by_cases hc : (fin (A.add threshold band) && fin (A.sub threshold band) && le zero band) = true
  · simp only [hc, ↓reduceIte, Option.some.injEq] at h
    subst h
    simp only [Bool.and_eq_true] at hc
    exact ⟨hc.1.1, hc.1.2, L.ordered threshold band hc.2 hc.1.1 hc.1.2⟩
  · simp [hc] at h

/-! ## Soundness of `classify` -/

/-- A decided interval gives the class of every value it contains, when `stay <= enter`. -/
theorem classify_sound (v : RowIv F) (t : Thr F) (p : F) (hc : Contains v p) (hw : WF v)
    (hord : key t.stay ≤ key t.enter) (hd : classify v t ≠ .undecided) :
    classify v t = classOfValue t p := by
  obtain ⟨h1, h2, h3⟩ := hc
  obtain ⟨wl, wh⟩ := hw
  have bl := key_le v.lo wl
  have bl' := key_ge v.lo wl
  have bh := key_le v.hi wh
  have bh' := key_ge v.hi wh
  unfold classify at hd ⊢
  by_cases c1 : (v.nan == .certain || isPosInf v.lo || isNegInf v.hi) = true
  · simp only [c1, ↓reduceIte]
    have hf : fin p = false := by
      cases hp : isNaN p
      · obtain ⟨a, b⟩ := h3 hp
        have kp := key_le p hp
        have kp' := key_ge p hp
        simp only [Bool.or_eq_true, beq_iff_eq, isPosInf, isNegInf, wl, wh, Bool.not_false, Bool.true_and,
          decide_eq_true_eq] at c1
        rcases c1 with (c | c) | c
        · have := h2 c; simp [hp] at this
        · simp only [fin, hp, Bool.not_false, Bool.true_and, Bool.and_eq_false_iff, decide_eq_false_iff_not]; omega
        · simp only [fin, hp, Bool.not_false, Bool.true_and, Bool.and_eq_false_iff, decide_eq_false_iff_not]; omega
      · simp [fin, hp]
    simp [classOfValue, hf]
  · simp only [c1] at hd ⊢
    by_cases c2 : (v.nan != .no || isNegInf v.lo || isPosInf v.hi) = true
    · simp only [c2, ↓reduceIte] at hd; exact absurd rfl hd
    · simp only [c2] at hd ⊢
      simp only [Bool.or_eq_true, beq_iff_eq, isPosInf, isNegInf, wl, wh, Bool.not_false, Bool.true_and,
        decide_eq_true_eq, not_or, bne_iff_ne, ne_eq, Decidable.not_not] at c1 c2
      have hp : isNaN p = false := by
        cases hp : isNaN p
        · rfl
        · exact absurd c2.1.1 (h1 hp)
      obtain ⟨a, b⟩ := h3 hp
      have hfin : fin p = true := by
        simp only [fin, hp, Bool.not_false, Bool.true_and, Bool.and_eq_true, decide_eq_true_eq]; omega
      by_cases c3 : gt v.lo t.enter = true
      · simp only [c3, ↓reduceIte]
        obtain ⟨_, ne, k⟩ := gt_key _ _ c3
        have g : gt p t.enter = true := by
          simp only [gt, hp, ne, Bool.not_false, Bool.true_and, decide_eq_true_eq]; omega
        simp [classOfValue, hfin, g]
      · simp only [c3] at hd ⊢
        by_cases c4 : le v.hi t.stay = true
        · simp only [c4, ↓reduceIte]
          obtain ⟨_, ns, k⟩ := le_key _ _ c4
          have g1 : gt p t.enter = false := by
            simp only [gt, hp, Bool.not_false, Bool.true_and, Bool.and_eq_false_iff, decide_eq_false_iff_not]
            right; omega
          have g2 : gt p t.stay = false := by
            simp only [gt, hp, Bool.not_false, Bool.true_and, Bool.and_eq_false_iff, decide_eq_false_iff_not]
            right; omega
          simp [classOfValue, hfin, g1, g2]
        · simp only [c4] at hd ⊢
          by_cases c5 : (gt v.lo t.stay && le v.hi t.enter) = true
          · simp only [c5, ↓reduceIte]
            simp only [Bool.and_eq_true] at c5
            obtain ⟨_, ns, k1⟩ := gt_key _ _ c5.1
            obtain ⟨_, ne, k2⟩ := le_key _ _ c5.2
            have g1 : gt p t.enter = false := by
              simp only [gt, hp, Bool.not_false, Bool.true_and, Bool.and_eq_false_iff, decide_eq_false_iff_not]
              right; omega
            have g2 : gt p t.stay = true := by
              simp only [gt, hp, ns, Bool.not_false, Bool.true_and, decide_eq_true_eq]; omega
            simp [classOfValue, hfin, g1, g2]
          · simp only [c5] at hd; exact absurd rfl hd

/-- The class of a value never is `undecided`. -/
theorem classOfValue_ne_undecided (t : Thr F) (p : F) : classOfValue t p ≠ .undecided := by
  unfold classOfValue
  split
  · simp
  · split
    · simp
    · split <;> simp

/-- The class of a value is `nonfinite` exactly when the value is not finite. -/
theorem classOfValue_nonfinite_iff (t : Thr F) (p : F) : classOfValue t p = .nonfinite ↔ fin p = false := by
  unfold classOfValue
  cases fin p
  · simp
  · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, reduceCtorEq, iff_false]
    split
    · simp
    · split <;> simp

/-- The plane bits of a class: `(enter, stay)`. -/
def classBits : RowClass → Bool × Bool
  | .enter => (true, true)
  | .stay => (false, true)
  | _ => (false, false)

/-- The three bits the automaton reads are the finiteness and the plane bits of the class, when
`stay <= enter` and the stay threshold is not NaN. -/
theorem obs3_eq_classBits (t : Thr F) (p : F) (hs : isNaN t.stay = false) (hord : key t.stay ≤ key t.enter) :
    obs3 t p = (fin p, (classBits (classOfValue t p)).1, (classBits (classOfValue t p)).2) := by
  unfold obs3 classOfValue
  cases hf : fin p
  · simp [classBits]
  · cases he : gt p t.enter
    · cases hg : gt p t.stay <;> simp [classBits]
    · obtain ⟨hp, ne, k⟩ := gt_key _ _ he
      have g2 : gt p t.stay = true := by
        simp only [gt, hp, hs, Bool.not_false, Bool.true_and, decide_eq_true_eq]; omega
      simp [classBits, g2]

/-- Two scores of the same class drive the automaton alike, when `stay <= enter`. -/
theorem next_factors_class (t : Thr F) (m : Nat) (st : BandState) (x y : F) (hs : isNaN t.stay = false)
    (hord : key t.stay ≤ key t.enter) (h : classOfValue t x = classOfValue t y) :
    nextThr t m st x = nextThr t m st y := by
  apply next_factors_obs3
  have hf : fin x = fin y := by
    have a := classOfValue_nonfinite_iff t x
    have b := classOfValue_nonfinite_iff t y
    rw [h] at a
    cases hx : fin x <;> cases hy : fin y <;> simp_all
  rw [obs3_eq_classBits t x hs hord, obs3_eq_classBits t y hs hord, h, hf]

/-! ## Counterexamples on bit patterns: the order hypothesis is needed

`0.0` is `0x0000000000000000`, `5.0` is `0x4014000000000000`, `10.0` is `0x4024000000000000`,
`20.0` is `0x4034000000000000`, `-1.0` is `0xbff0000000000000`. -/

/-- Without `stay <= enter` the rule for `neither` is wrong: the interval `[-1, 5]` contains `5`, the thresholds
are `enter = 0`, `stay = 10`, `classify` says `neither` and the class of `5` is `enter`. -/
theorem classify_unsound_without_order :
    Contains (⟨0xbff0000000000000#64, 0x4014000000000000#64, .no⟩ : RowIv Prim.W) 0x4014000000000000#64 ∧
    WF (⟨0xbff0000000000000#64, 0x4014000000000000#64, .no⟩ : RowIv Prim.W) ∧
    classify (⟨0xbff0000000000000#64, 0x4014000000000000#64, .no⟩ : RowIv Prim.W)
      ⟨0x0000000000000000#64, 0x4024000000000000#64⟩ = .neither ∧
    classOfValue (⟨0x0000000000000000#64, 0x4024000000000000#64⟩ : Thr Prim.W) 0x4014000000000000#64 = .enter := by
  refine ⟨⟨by decide, by decide, by decide⟩, ⟨by decide, by decide⟩, by decide, by decide⟩

/-- Without `stay <= enter` the class does not determine the transition: `5` and `20` are both `enter` for
`enter = 0`, `stay = 10`; a long state exits on `5` and holds on `20`. -/
theorem next_class_counterexample :
    let t : Thr Prim.W := ⟨0x0000000000000000#64, 0x4024000000000000#64⟩
    classOfValue t 0x4014000000000000#64 = classOfValue t 0x4034000000000000#64 ∧
      nextThr t 1 ⟨true, 1⟩ 0x4014000000000000#64 ≠ nextThr t 1 ⟨true, 1⟩ 0x4034000000000000#64 := by
  decide

end Rcsr.FlatBound.Rows
