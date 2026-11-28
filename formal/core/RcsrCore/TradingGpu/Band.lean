import RcsrCore.FloatOrd
import RcsrCore.F64

/-!
Model of the band automaton `BandParams::next` in `rcsr-engine/src/trading_gpu.rs`.

The automaton reads a score through three bits only: finite, above the enter threshold, above the stay
threshold (`obs3`). `next_factors_obs3` is that statement. It is the reason a device check that returns
two bit planes can stand in for the prediction vector.

Limits: the theorems are about `nextThr` and `next`. That the Rust function equals `next` on bit patterns
rests on the vectors of the model `band_next` and on the source hash.
-/

namespace Rcsr.TradingGpu
open Rcsr Rcsr.FloatOrd

/-- The two float operations `BandParams::next` applies to its parameters. -/
structure Arith (F : Type) where
  add : F → F → F
  sub : F → F → F

/-- Rust `+` and `-` on `f64` bit patterns. -/
def bitsArith : Arith Prim.W := ⟨F64.add, F64.sub⟩

/-- `BandState`. `held` is a `usize`. -/
structure BandState where
  long : Bool
  held : Nat
  deriving DecidableEq, Repr

/-- `BandState::default()`. -/
def BandState.flat : BandState := ⟨false, 0⟩

/-- `BandParams`. -/
structure BandParams (F : Type) where
  threshold : F
  band : F
  minHold : Nat

/-- The two thresholds a score is compared with: `threshold + band` and `threshold - band`. -/
structure Thr (F : Type) where
  enter : F
  stay : F

def thrOf {F : Type} (A : Arith F) (threshold band : F) : Thr F :=
  ⟨A.add threshold band, A.sub threshold band⟩

/-- `usize::saturating_add(1)`. -/
def satSucc (h : Nat) : Nat := if h + 1 < 2^64 then h + 1 else 2^64 - 1

variable {F : Type} [FloatOrd F]

/-- `BandParams::next` with the two thresholds already computed. -/
def nextThr (t : Thr F) (minHold : Nat) (st : BandState) (score : F) : BandState :=
  if st.long then
    if (!fin score || le score t.stay) && decide (minHold ≤ st.held) then ⟨false, 0⟩
    else ⟨true, satSucc st.held⟩
  else if fin score && gt score t.enter then ⟨true, 1⟩
  else ⟨false, 0⟩

/-- `BandParams::next`. -/
def next (A : Arith F) (p : BandParams F) (st : BandState) (score : F) : BandState :=
  nextThr (thrOf A p.threshold p.band) p.minHold st score

/-- The three bits the automaton reads of a score. -/
def obs3 (t : Thr F) (p : F) : Bool × Bool × Bool :=
  (fin p, fin p && gt p t.enter, fin p && gt p t.stay)

/-- The automaton on the three bits. -/
def nextObs (minHold : Nat) (st : BandState) (o : Bool × Bool × Bool) : BandState :=
  if st.long then
    if (!o.1 || !o.2.2) && decide (minHold ≤ st.held) then ⟨false, 0⟩
    else ⟨true, satSucc st.held⟩
  else if o.2.1 then ⟨true, 1⟩
  else ⟨false, 0⟩

/-- The automaton is a function of the three bits, when the stay threshold is not NaN. -/
theorem nextThr_eq_nextObs (t : Thr F) (m : Nat) (st : BandState) (p : F) (hs : isNaN t.stay = false) :
    nextThr t m st p = nextObs m st (obs3 t p) := by
  unfold nextThr nextObs obs3
  cases hf : fin p
  · simp
  · have hp := fin_not_nan p hf
    rw [le_eq_not_gt p t.stay hp hs]
    simp

/-- Two scores with the same three bits drive the automaton alike, from every state and for every pair of
thresholds, NaN included. -/
theorem next_factors_obs3 (t : Thr F) (m : Nat) (st : BandState) (x y : F)
    (h : obs3 t x = obs3 t y) : nextThr t m st x = nextThr t m st y := by
  cases hs : isNaN t.stay
  · rw [nextThr_eq_nextObs t m st x hs, nextThr_eq_nextObs t m st y hs, h]
  · have hl : ∀ q : F, le q t.stay = false := by intro q; simp [le, hs]
    simp only [obs3, Prod.mk.injEq] at h
    unfold nextThr
    rw [hl, hl, h.2.1, h.1]

/-- A state the automaton returns as long has held at least one row. -/
theorem inv_nextThr (t : Thr F) (m : Nat) (st : BandState) (p : F) :
    (nextThr t m st p).long = true → 1 ≤ (nextThr t m st p).held := by
  unfold nextThr satSucc
  split
  · split
    · simp
    · intro _; simp only; split <;> omega
  · split <;> simp

/-- A long state that the automaton produced has held at least one row. -/
def Reach (st : BandState) : Prop := st.long = true → 1 ≤ st.held

theorem reach_flat : Reach BandState.flat := by simp [Reach, BandState.flat]

theorem reach_nextThr (t : Thr F) (m : Nat) (st : BandState) (p : F) : Reach (nextThr t m st p) :=
  inv_nextThr t m st p

/-- A plain book (`band == 0.0`, `min_hold == 1`): from a reachable state the automaton is long exactly when
the score is finite and above the threshold. `he` and `hs` say that the band does not move the thresholds. -/
theorem nextThr_plain (t : Thr F) (thr : F) (st : BandState) (p : F) (hr : Reach st)
    (hthr : isNaN thr = false)
    (he : ∀ q : F, gt q t.enter = gt q thr) (hs : ∀ q : F, le q t.stay = le q thr) :
    (nextThr t 1 st p).long = (fin p && gt p thr) := by
  unfold nextThr
  rw [he, hs]
  cases hl : st.long
  · simp only [Bool.false_eq_true, ↓reduceIte]
    split <;> simp_all
  · have h1 : 1 ≤ st.held := hr hl
    simp only [↓reduceIte, h1, decide_true, Bool.and_true]
    cases hf : fin p
    · simp
    · have hp := fin_not_nan p hf
      rw [le_eq_not_gt p thr hp hthr]
      cases gt p thr <;> simp

/-- The transition reads `held` only through the test `min_hold <= held`. -/
theorem nextThr_long_congr (t : Thr F) (m : Nat) (a b : BandState) (p : F) (hl : a.long = b.long)
    (hh : (m ≤ a.held) ↔ (m ≤ b.held)) : (nextThr t m a p).long = (nextThr t m b p).long := by
  unfold nextThr
  rw [hl]
  cases b.long
  · simp only [Bool.false_eq_true, ↓reduceIte]
  · simp only [↓reduceIte, hh]
    split <;> rfl

end Rcsr.TradingGpu
