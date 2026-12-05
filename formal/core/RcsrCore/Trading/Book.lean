import RcsrCore.TradingGpu.Band
import RcsrCore.FlatBound.Classify
import RcsrCore.Fold

/-!
Model of the three reductions of `FitnessBook` in `rcsr-engine/src/trading.rs`: `totals`, `block_totals` and
`band_pass_forced` (reached through `band_pass`).

The three Rust loops share one shape: segments of `FITNESS_SEGMENT_ROWS` rows, 32 lanes per segment folded by
halving, 8 warps folded by halving, and per row a decision "long or flat". `pass` is that shape with the
decision as a parameter (`Decider`). The plain loops decide by `p.is_finite() && p > threshold`, the band loop
by the automaton `BandParams::next`.

Scope: a book without a position layer and without a regime mask (`force_flat` returns the prediction
unchanged), with the band in score units (`resolve_band` returns `band`).

`pass_congr` and `bandPass_factors`: the reduction reads a prediction only through `is_finite` and the
decision, so two prediction vectors with the same three bits per row give the same totals, `gross` included,
for every addition. `totals_eq_bandPass` and `blockTotals_eq_bandPass`: the plain loops are the band loop at
`band == 0.0` and `min_hold == 1`.

Limits: the theorems are about `pass`. That each Rust function equals its instance of `pass` rests on the
vectors of the models `book_totals`, `book_block_totals`, `book_band_pass` and on the source hashes.
-/

namespace Rcsr.Trading
open Rcsr Rcsr.FloatOrd Rcsr.TradingGpu Rcsr.FlatBound.Rows

/-- `FITNESS_SEGMENT_ROWS`. -/
def SEG : Nat := 8192
/-- `FITNESS_LANES`. -/
def LANES : Nat := 32
/-- `FITNESS_WARPS`. -/
def WARPS : Nat := 8

/-- `FitnessTotals`. -/
structure Totals (G : Type) where
  gross : G
  flips : Nat
  exits : Nat
  longRows : Nat
  nonfinite : Bool

/-- The integer part of `FitnessTotals` for one block. -/
structure Counts where
  flips : Nat
  exits : Nat
  longRows : Nat
  nonfinite : Bool

/-- What a reduction reads of a `FitnessBook`. `flags k` is the seam byte of row `k` (`FIRST` is 1, `LAST`
is 2), `blockOf k` is `block_of(k)`, `blocks` is `blocks()`. -/
structure Book (F G : Type) where
  n : Nat
  excess : Nat → G
  flags : Nat → Nat
  blockOf : Nat → Nat
  blocks : Nat
  threshold : F
  band : F
  minHold : Nat

/-- The zero and the addition of `gross`: `0.0` and `+` on `f64`. -/
structure GOps (G : Type) where
  zero : G
  add : G → G → G

/-- A row decision with state: the plain rule or the band automaton. -/
structure Decider (S F : Type) where
  init : S
  step : S → F → S
  long : S → Bool

variable {F G S : Type} [FloatOrd F]

/-- `for i in 0..half { a[i] += a[i + half] }`. -/
def halve (O : GOps G) (a : Array G) (half : Nat) : Array G :=
  (List.range half).foldl
    (fun a i => a.setIfInBounds i (O.add (a.getD i O.zero) (a.getD (i + half) O.zero))) a

/-- `while half >= 1 { ...; half /= 2 }`. -/
def foldHalves (O : GOps G) (a : Array G) (half : Nat) : Array G :=
  if h : half = 0 then a else foldHalves O (halve O a half) (half / 2)
termination_by half
decreasing_by omega

/-- The counters of block `b` after one row. -/
def bump (out : Array Counts) (b : Nat) (nonfin flip long exit : Bool) : Array Counts :=
  out.modify b (fun c =>
    { flips := c.flips + (if flip then 1 else 0),
      exits := c.exits + (if exit then 1 else 0),
      longRows := c.longRows + (if long then 1 else 0),
      nonfinite := c.nonfinite || nonfin })

/-- State of the row loop inside one segment. -/
structure Acc (S G : Type) where
  st : S
  prev : Bool
  out : Array Counts
  lanes : Array (Array G)

/-- One row. `segStart` is the first row of the segment. -/
def rowStep (O : GOps G) (D : Decider S F) (bk : Book F G) (perBlock : Bool) (pred : Nat → F) (segStart : Nat)
    (a : Acc S G) (k : Nat) : Acc S G :=
  let first := bk.flags k % 2 == 1
  let last := bk.flags k / 2 % 2 == 1
  let b := if perBlock then bk.blockOf k else 0
  let st := D.step (if first then D.init else a.st) (pred k)
  let prev := if first then false else a.prev
  let long := D.long st
  { st := st,
    prev := long,
    out := bump a.out b (!fin (pred k)) (long != prev) long (long && last),
    lanes := if long then
        a.lanes.modify b (fun l => l.modify ((k - segStart) % LANES) (fun x => O.add x (bk.excess k)))
      else a.lanes }

/-- State of the segment loop. -/
structure Outer (S G : Type) where
  st : S
  prev : Bool
  out : Array Counts
  warps : Array (Array G)

/-- One segment: its rows, then the lane fold of every block into warp `seg % 8`. -/
def segStep (O : GOps G) (D : Decider S F) (bk : Book F G) (perBlock : Bool) (pred : Nat → F) (nb : Nat)
    (o : Outer S G) (seg : Nat) : Outer S G :=
  let segStart := seg * SEG
  let segEnd := min (segStart + SEG) bk.n
  let a := (List.range' segStart (segEnd - segStart)).foldl (rowStep O D bk perBlock pred segStart)
    ⟨o.st, o.prev, o.out, Array.replicate nb (Array.replicate LANES O.zero)⟩
  let warps := (List.range nb).foldl
    (fun w b =>
      let l := foldHalves O (a.lanes.getD b #[]) (LANES / 2)
      w.modify b (fun wb => wb.modify (seg % WARPS) (fun x => O.add x (l.getD 0 O.zero))))
    o.warps
  ⟨a.st, a.prev, a.out, warps⟩

/-- The segment loop. -/
def segLoop (O : GOps G) (D : Decider S F) (bk : Book F G) (perBlock : Bool) (pred : Nat → F) (nb : Nat) :
    Outer S G :=
  (List.range ((bk.n + SEG - 1) / SEG)).foldl (segStep O D bk perBlock pred nb)
    ⟨D.init, false, Array.replicate nb ⟨0, 0, 0, false⟩, Array.replicate nb (Array.replicate WARPS O.zero)⟩

/-- One reduction: one `Totals` per block when `perBlock`, else one for the whole book. -/
def pass (O : GOps G) (D : Decider S F) (bk : Book F G) (perBlock : Bool) (pred : Nat → F) : List (Totals G) :=
  let nb := if perBlock then bk.blocks else 1
  let o := segLoop O D bk perBlock pred nb
  (List.range nb).map (fun b =>
    let w := foldHalves O (o.warps.getD b #[]) (WARPS / 2)
    let c := o.out.getD b ⟨0, 0, 0, false⟩
    ⟨w.getD 0 O.zero, c.flips, c.exits, c.longRows, c.nonfinite⟩)

/-- The plain rule: long exactly when the score is finite and above the threshold. -/
def plainDecider (thr : F) : Decider Bool F := ⟨false, fun _ p => fin p && gt p thr, id⟩

/-- The band automaton with thresholds `t` and minimum hold `m`. -/
def bandDecider (t : Thr F) (m : Nat) : Decider BandState F := ⟨BandState.flat, nextThr t m, fun s => s.long⟩

/-- `is_plain`: `band == 0.0 && min_hold == 1`. -/
def isPlain (zero : F) (bk : Book F G) : Bool := feq bk.band zero && bk.minHold == 1

/-- `band_pass_forced`, and `band_pass` on a book without mask and layer. -/
def bandPass (A : Arith F) (O : GOps G) (bk : Book F G) (band : F) (perBlock : Bool) (pred : Nat → F) :
    List (Totals G) :=
  pass O (bandDecider (thrOf A bk.threshold band) bk.minHold) bk perBlock pred

/-- `totals` on a book without mask and layer, band in score units. -/
def totals (A : Arith F) (O : GOps G) (zero : F) (bk : Book F G) (pred : Nat → F) : Totals G :=
  if !isPlain zero bk then (bandPass A O bk bk.band false pred).headD ⟨O.zero, 0, 0, 0, false⟩
  else (pass O (plainDecider bk.threshold) bk false pred).headD ⟨O.zero, 0, 0, 0, false⟩

/-- `block_totals` on a book without mask and layer, band in score units. -/
def blockTotals (A : Arith F) (O : GOps G) (zero : F) (bk : Book F G) (pred : Nat → F) : List (Totals G) :=
  if !isPlain zero bk then bandPass A O bk bk.band true pred
  else pass O (plainDecider bk.threshold) bk true pred

/-! ## The reduction reads a prediction through `is_finite` and the decision only -/

theorem rowStep_congr (O : GOps G) (D : Decider S F) (bk : Book F G) (pb : Bool) (p q : Nat → F)
    (segStart : Nat) (a : Acc S G) (k : Nat) (hf : fin (p k) = fin (q k))
    (hs : ∀ s, D.step s (p k) = D.step s (q k)) :
    rowStep O D bk pb p segStart a k = rowStep O D bk pb q segStart a k := by
  simp only [rowStep, hf, hs]

theorem segStep_congr (O : GOps G) (D : Decider S F) (bk : Book F G) (pb : Bool) (p q : Nat → F) (nb : Nat)
    (h : ∀ k, k < bk.n → fin (p k) = fin (q k) ∧ ∀ s, D.step s (p k) = D.step s (q k))
    (o : Outer S G) (seg : Nat) : segStep O D bk pb p nb o seg = segStep O D bk pb q nb o seg := by
  unfold segStep
  have e : ∀ a0 : Acc S G,
      (List.range' (seg * SEG) (min (seg * SEG + SEG) bk.n - seg * SEG)).foldl
          (rowStep O D bk pb p (seg * SEG)) a0 =
      (List.range' (seg * SEG) (min (seg * SEG + SEG) bk.n - seg * SEG)).foldl
          (rowStep O D bk pb q (seg * SEG)) a0 := by
    intro a0
    apply Fold.foldl_congr_mem
    intro a k hk
    have hk' := List.mem_range'_1.mp hk
    have hlt : k < bk.n := by omega
    exact rowStep_congr O D bk pb p q (seg * SEG) a k (h k hlt).1 (h k hlt).2
  simp only [e]

/-- Two prediction vectors that agree, on every row of the book, in `is_finite` and in the decision step give
the same reduction. -/
theorem pass_congr (O : GOps G) (D : Decider S F) (bk : Book F G) (pb : Bool) (p q : Nat → F)
    (h : ∀ k, k < bk.n → fin (p k) = fin (q k) ∧ ∀ s, D.step s (p k) = D.step s (q k)) :
    pass O D bk pb p = pass O D bk pb q := by
  unfold pass segLoop
  have e : segStep O D bk pb p (if pb then bk.blocks else 1) = segStep O D bk pb q (if pb then bk.blocks else 1) := by
    funext o seg
    exact segStep_congr O D bk pb p q _ h o seg
  simp only [e]

/-- Factorisation: the band reduction is a function of the three bits `obs3` of every row. `gross` is equal
bit for bit, for every addition `O.add`. -/
theorem bandPass_factors (A : Arith F) (O : GOps G) (bk : Book F G) (band : F) (pb : Bool) (p q : Nat → F)
    (h : ∀ k, k < bk.n → obs3 (thrOf A bk.threshold band) (p k) = obs3 (thrOf A bk.threshold band) (q k)) :
    bandPass A O bk band pb p = bandPass A O bk band pb q := by
  unfold bandPass
  apply pass_congr
  intro k hk
  have hk' := h k hk
  refine ⟨?_, fun s => next_factors_obs3 _ _ s _ _ hk'⟩
  simp only [obs3, Prod.mk.injEq] at hk'
  exact hk'.1

/-! ## Two deciders that simulate each other give the same reduction -/

theorem rowStep_sim {S₁ S₂ : Type} (O : GOps G) (D₁ : Decider S₁ F) (D₂ : Decider S₂ F) (R : S₁ → S₂ → Prop)
    (hinit : R D₁.init D₂.init) (hstep : ∀ s₁ s₂ p, R s₁ s₂ → R (D₁.step s₁ p) (D₂.step s₂ p))
    (hlong : ∀ s₁ s₂, R s₁ s₂ → D₁.long s₁ = D₂.long s₂)
    (bk : Book F G) (pb : Bool) (pred : Nat → F) (segStart : Nat) (a : Acc S₁ G) (a' : Acc S₂ G) (k : Nat)
    (h : R a.st a'.st ∧ a.prev = a'.prev ∧ a.out = a'.out ∧ a.lanes = a'.lanes) :
    R (rowStep O D₁ bk pb pred segStart a k).st (rowStep O D₂ bk pb pred segStart a' k).st ∧
    (rowStep O D₁ bk pb pred segStart a k).prev = (rowStep O D₂ bk pb pred segStart a' k).prev ∧
    (rowStep O D₁ bk pb pred segStart a k).out = (rowStep O D₂ bk pb pred segStart a' k).out ∧
    (rowStep O D₁ bk pb pred segStart a k).lanes = (rowStep O D₂ bk pb pred segStart a' k).lanes := by
  obtain ⟨hst, hprev, hout, hlanes⟩ := h
  have hr : R (D₁.step (if (bk.flags k % 2 == 1) = true then D₁.init else a.st) (pred k))
      (D₂.step (if (bk.flags k % 2 == 1) = true then D₂.init else a'.st) (pred k)) := by
    apply hstep
    split
    · exact hinit
    · exact hst
  have hl := hlong _ _ hr
  simp only [rowStep, hprev, hout, hlanes, hl]
  exact ⟨hr, trivial, trivial, trivial⟩

theorem segStep_sim {S₁ S₂ : Type} (O : GOps G) (D₁ : Decider S₁ F) (D₂ : Decider S₂ F) (R : S₁ → S₂ → Prop)
    (hinit : R D₁.init D₂.init) (hstep : ∀ s₁ s₂ p, R s₁ s₂ → R (D₁.step s₁ p) (D₂.step s₂ p))
    (hlong : ∀ s₁ s₂, R s₁ s₂ → D₁.long s₁ = D₂.long s₂)
    (bk : Book F G) (pb : Bool) (pred : Nat → F) (nb : Nat) (o : Outer S₁ G) (o' : Outer S₂ G) (seg : Nat)
    (h : R o.st o'.st ∧ o.prev = o'.prev ∧ o.out = o'.out ∧ o.warps = o'.warps) :
    R (segStep O D₁ bk pb pred nb o seg).st (segStep O D₂ bk pb pred nb o' seg).st ∧
    (segStep O D₁ bk pb pred nb o seg).prev = (segStep O D₂ bk pb pred nb o' seg).prev ∧
    (segStep O D₁ bk pb pred nb o seg).out = (segStep O D₂ bk pb pred nb o' seg).out ∧
    (segStep O D₁ bk pb pred nb o seg).warps = (segStep O D₂ bk pb pred nb o' seg).warps := by
  obtain ⟨hst, hprev, hout, hwarps⟩ := h
  have hrows := Fold.foldl_rel
    (fun (a : Acc S₁ G) (a' : Acc S₂ G) => R a.st a'.st ∧ a.prev = a'.prev ∧ a.out = a'.out ∧ a.lanes = a'.lanes)
    (rowStep O D₁ bk pb pred (seg * SEG)) (rowStep O D₂ bk pb pred (seg * SEG))
    (List.range' (seg * SEG) (min (seg * SEG + SEG) bk.n - seg * SEG))
    ⟨o.st, o.prev, o.out, Array.replicate nb (Array.replicate LANES O.zero)⟩
    ⟨o'.st, o'.prev, o'.out, Array.replicate nb (Array.replicate LANES O.zero)⟩
    ⟨hst, hprev, hout, rfl⟩
    (fun a a' k _ h => rowStep_sim O D₁ D₂ R hinit hstep hlong bk pb pred (seg * SEG) a a' k h)
  obtain ⟨r1, r2, r3, r4⟩ := hrows
  simp only [segStep, hwarps, r4]
  exact ⟨r1, r2, r3, trivial⟩

/-- Two deciders related by a simulation give the same reduction. -/
theorem pass_sim {S₁ S₂ : Type} (O : GOps G) (D₁ : Decider S₁ F) (D₂ : Decider S₂ F) (R : S₁ → S₂ → Prop)
    (hinit : R D₁.init D₂.init) (hstep : ∀ s₁ s₂ p, R s₁ s₂ → R (D₁.step s₁ p) (D₂.step s₂ p))
    (hlong : ∀ s₁ s₂, R s₁ s₂ → D₁.long s₁ = D₂.long s₂)
    (bk : Book F G) (pb : Bool) (pred : Nat → F) : pass O D₁ bk pb pred = pass O D₂ bk pb pred := by
  have hsegs := Fold.foldl_rel
    (fun (o : Outer S₁ G) (o' : Outer S₂ G) => R o.st o'.st ∧ o.prev = o'.prev ∧ o.out = o'.out ∧ o.warps = o'.warps)
    (segStep O D₁ bk pb pred (if pb then bk.blocks else 1)) (segStep O D₂ bk pb pred (if pb then bk.blocks else 1))
    (List.range ((bk.n + SEG - 1) / SEG))
    ⟨D₁.init, false, Array.replicate (if pb then bk.blocks else 1) ⟨0, 0, 0, false⟩,
      Array.replicate (if pb then bk.blocks else 1) (Array.replicate WARPS O.zero)⟩
    ⟨D₂.init, false, Array.replicate (if pb then bk.blocks else 1) ⟨0, 0, 0, false⟩,
      Array.replicate (if pb then bk.blocks else 1) (Array.replicate WARPS O.zero)⟩
    ⟨hinit, rfl, rfl, rfl⟩
    (fun o o' seg _ h => segStep_sim O D₁ D₂ R hinit hstep hlong bk pb pred _ o o' seg h)
  obtain ⟨_, _, r3, r4⟩ := hsegs
  simp only [pass, segLoop, r3, r4]

/-! ## The plain loops are the band loop at `band == 0.0`, `min_hold == 1` -/

/-- A band equal to zero does not move a non-NaN threshold, in every comparison. -/
theorem thr_plain (A : Arith F) (zero : F) (L : ThrLaws A zero) (thr band : F) (hthr : isNaN thr = false)
    (hb : feq band zero = true) :
    (∀ q : F, gt q (thrOf A thr band).enter = gt q thr) ∧ (∀ q : F, le q (thrOf A thr band).stay = le q thr) := by
  obtain ⟨a1, a2⟩ := L.add_zero thr band hthr hb
  obtain ⟨s1, s2⟩ := L.sub_zero thr band hthr hb
  constructor
  · intro q; simp only [thrOf, gt, a1, a2, hthr]
  · intro q; simp only [thrOf, le, s1, s2, hthr]

/-- The plain decision and the band automaton give the same reduction on a plain book. -/
theorem plain_eq_band (A : Arith F) (O : GOps G) (zero : F) (L : ThrLaws A zero) (bk : Book F G)
    (hp : isPlain zero bk = true) (hthr : isNaN bk.threshold = false) (pb : Bool) (pred : Nat → F) :
    pass O (plainDecider bk.threshold) bk pb pred = bandPass A O bk bk.band pb pred := by
  simp only [isPlain, Bool.and_eq_true, beq_iff_eq] at hp
  obtain ⟨he, hs⟩ := thr_plain A zero L bk.threshold bk.band hthr hp.1
  unfold bandPass
  rw [hp.2]
  apply pass_sim O (plainDecider bk.threshold) (bandDecider (thrOf A bk.threshold bk.band) 1)
    (fun (l : Bool) (st : BandState) => Reach st ∧ st.long = l)
  · exact ⟨reach_flat, rfl⟩
  · intro s₁ s₂ p h
    exact ⟨reach_nextThr _ _ _ _, nextThr_plain _ bk.threshold s₂ p h.1 hthr he hs⟩
  · intro s₁ s₂ h
    exact h.2.symm

/-- `totals` is the first entry of the band reduction, on every book in scope. -/
theorem totals_eq_bandPass (A : Arith F) (O : GOps G) (zero : F) (L : ThrLaws A zero) (bk : Book F G)
    (hthr : isNaN bk.threshold = false) (pred : Nat → F) :
    totals A O zero bk pred = (bandPass A O bk bk.band false pred).headD ⟨O.zero, 0, 0, 0, false⟩ := by
  unfold totals
  cases hp : isPlain zero bk
  · rfl
  · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    rw [plain_eq_band A O zero L bk hp hthr]

/-- `block_totals` is the per-block band reduction, on every book in scope. -/
theorem blockTotals_eq_bandPass (A : Arith F) (O : GOps G) (zero : F) (L : ThrLaws A zero) (bk : Book F G)
    (hthr : isNaN bk.threshold = false) (pred : Nat → F) :
    blockTotals A O zero bk pred = bandPass A O bk bk.band true pred := by
  unfold blockTotals
  cases hp : isPlain zero bk
  · rfl
  · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    rw [plain_eq_band A O zero L bk hp hthr]

/-! ## A non-finite prediction sets the `nonfinite` flag of a block -/

/-- The `nonfinite` flag of block `b`; `false` for a block that does not exist. -/
def nf (out : Array Counts) (b : Nat) : Bool := (out.getD b ⟨0, 0, 0, false⟩).nonfinite

theorem nf_bump_keep (out : Array Counts) (b b' : Nat) (x f l e : Bool) (h : nf out b' = true) :
    nf (bump out b x f l e) b' = true := by
  unfold nf bump at *
  by_cases hb : b = b'
  · subst hb
    by_cases hs : b < out.size
    · simp only [Array.getD_eq_getD_getElem?, Array.getElem?_modify, ↓reduceIte] at h ⊢
      simp only [Array.getElem?_eq_getElem hs, Option.map_some, Option.getD_some] at h ⊢
      simp [h]
    · simp only [Array.getD_eq_getD_getElem?, Array.getElem?_modify, ↓reduceIte] at h ⊢
      simp [Array.getElem?_eq_none (Nat.le_of_not_lt hs)] at h
  · simp only [Array.getD_eq_getD_getElem?, Array.getElem?_modify, hb, ↓reduceIte] at h ⊢
    exact h

theorem nf_bump_set (out : Array Counts) (b : Nat) (f l e : Bool) (hb : b < out.size) :
    nf (bump out b true f l e) b = true := by
  unfold nf bump
  simp [Array.getD_eq_getD_getElem?, Array.getElem?_modify, Array.getElem?_eq_getElem hb]

@[simp] theorem size_bump (out : Array Counts) (b : Nat) (x f l e : Bool) : (bump out b x f l e).size = out.size := by
  simp [bump]

theorem segStep_out_size (O : GOps G) (D : Decider S F) (bk : Book F G) (pb : Bool) (pred : Nat → F)
    (nb : Nat) (o : Outer S G) (seg : Nat) : (segStep O D bk pb pred nb o seg).out.size = o.out.size := by
  unfold segStep
  simp only
  exact Fold.foldl_invariant (fun a : Acc S G => a.out.size = o.out.size) _ _ _ rfl
    (fun a k _ h => by simp [rowStep, h])

theorem segStep_nf_keep (O : GOps G) (D : Decider S F) (bk : Book F G) (pb : Bool) (pred : Nat → F)
    (nb : Nat) (o : Outer S G) (seg : Nat) (h : ∃ b, nf o.out b = true) :
    ∃ b, nf (segStep O D bk pb pred nb o seg).out b = true := by
  unfold segStep
  simp only
  exact Fold.foldl_invariant (fun a : Acc S G => ∃ b, nf a.out b = true) _ _ _ h
    (fun a k _ ⟨b, hb⟩ => ⟨b, by simp only [rowStep]; exact nf_bump_keep _ _ _ _ _ _ _ hb⟩)

/-- A row with a non-finite prediction sets the flag of its block, and the flag stays set. -/
theorem pass_nonfinite (O : GOps G) (D : Decider S F) (bk : Book F G) (pb : Bool) (pred : Nat → F)
    (hblk : ∀ k, k < bk.n → bk.blockOf k < bk.blocks) (k : Nat) (hk : k < bk.n) (hf : fin (pred k) = false) :
    (pass O D bk pb pred).any (fun t => t.nonfinite) = true := by
  have hb : (if pb then bk.blockOf k else 0) < (if pb then bk.blocks else 1) := by
    cases pb
    · simp
    · simpa using hblk k hk
  have hseg : k / SEG ∈ List.range ((bk.n + SEG - 1) / SEG) := by
    simp only [List.mem_range, SEG]; omega
  have hloop : ∃ b, nf (segLoop O D bk pb pred (if pb then bk.blocks else 1)).out b = true := by
    unfold segLoop
    refine Fold.foldl_establish
      (fun o : Outer S G => o.out.size = (if pb then bk.blocks else 1))
      (fun o : Outer S G => ∃ b, nf o.out b = true) _ _ _ (k / SEG) hseg (by simp) ?_ ?_ ?_
    · intro o y h; rw [segStep_out_size]; exact h
    · intro o ho
      unfold segStep
      simp only
      refine Fold.foldl_establish
        (fun a : Acc S G => a.out.size = (if pb then bk.blocks else 1))
        (fun a : Acc S G => ∃ b, nf a.out b = true) _ _ _ k ?_ ho ?_ ?_ ?_
      · simp only [List.mem_range'_1, SEG]; omega
      · intro a y h; simp [rowStep, h]
      · intro a ha
        refine ⟨if pb then bk.blockOf k else 0, ?_⟩
        simp only [rowStep, hf, Bool.not_false]
        exact nf_bump_set _ _ _ _ _ (by rw [ha]; exact hb)
      · intro a y ⟨b, hb'⟩
        exact ⟨b, by simp only [rowStep]; exact nf_bump_keep _ _ _ _ _ _ _ hb'⟩
    · intro o y h; exact segStep_nf_keep O D bk pb pred _ o y h
  obtain ⟨b, hb'⟩ := hloop
  have hsize : (segLoop O D bk pb pred (if pb then bk.blocks else 1)).out.size = (if pb then bk.blocks else 1) := by
    unfold segLoop
    exact Fold.foldl_invariant (fun o : Outer S G => o.out.size = (if pb then bk.blocks else 1)) _ _ _ (by simp)
      (fun o y _ h => by rw [segStep_out_size]; exact h)
  have hlt : b < (if pb then bk.blocks else 1) := by
    rw [← hsize]
    cases hc : decide (b < (segLoop O D bk pb pred (if pb then bk.blocks else 1)).out.size)
    · simp only [decide_eq_false_iff_not] at hc
      simp [nf, Array.getD_eq_getD_getElem?, Array.getElem?_eq_none (Nat.le_of_not_lt hc)] at hb'
    · simpa using hc
  simp only [pass, List.any_map, List.any_eq_true, List.mem_range]
  exact ⟨b, hlt, hb'⟩

end Rcsr.Trading
