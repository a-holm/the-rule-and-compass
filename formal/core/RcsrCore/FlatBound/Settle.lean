import RcsrCore.FlatBound.Classify
import RcsrCore.FlatBound.Planes
import RcsrCore.Fold

/-!
Model of `settle_slot` in `rcsr-engine/src/flat_bound/rows.rs`: decide every row from its interval, then
resolve each undecided row with the CPU value.

`settleSlot` follows the two loops of the Rust function; an early exit is a flag that makes the remaining
steps do nothing. The row decisions enter as two functions: `cls r` is the class of the interval of row `r`
and `cov r` is the class of the CPU value of row `r`. The theorems give the state and the planes in closed
form. `settle_planes_cpu` composes them with `classify_sound`.

Limits: the theorems are about `settleSlot`. That the Rust function equals it rests on the vectors of the
model `settle_slot` and on the source hash.
-/

namespace Rcsr.FlatBound.Rows
open Rcsr Rcsr.FloatOrd Rcsr.TradingGpu Rcsr.FlatBound.Planes

/-- `SlotState`. -/
inductive SlotState | inf | settled | unsettled
  deriving DecidableEq, Repr

/-- `SlotPlanes`. -/
structure SlotPlanes where
  state : SlotState
  enter : Plane
  stay : Plane
  undecided : List Nat
  patchedNonfinite : Nat

/-- State of the first loop: the planes, the undecided rows and the `bad` flag. -/
structure Decide where
  enter : Plane
  stay : Plane
  undecided : List Nat
  bad : Bool

/-- One row of the first loop. After `bad` the loop has left (`break`). -/
def decideStep (cls : Nat → RowClass) (a : Decide) (row : Nat) : Decide :=
  if a.bad then a else
    match cls row with
    | .nonfinite => { a with bad := true }
    | .enter => { a with enter := setRow a.enter row, stay := setRow a.stay row }
    | .stay => { a with stay := setRow a.stay row }
    | .neither => a
    | .undecided => { a with undecided := a.undecided ++ [row] }

/-- State of the patch loop: the planes and whether a patched row was non-finite (`return`). -/
structure Patch where
  enter : Plane
  stay : Plane
  hit : Bool

/-- One undecided row of the patch loop. -/
def patchStep (cov : Nat → RowClass) (a : Patch) (row : Nat) : Patch :=
  if a.hit then a else
    match cov row with
    | .nonfinite => { a with hit := true }
    | .enter => { a with enter := setRow a.enter row, stay := setRow a.stay row }
    | .stay => { a with stay := setRow a.stay row }
    | _ => a

/-- `settle_slot`. `cap` is `SLOT_UNDECIDED_CAP`. -/
def settleSlot (cap n : Nat) (cls cov : Nat → RowClass) : SlotPlanes :=
  let a := (List.range n).foldl (decideStep cls) ⟨zeros (nWords n), zeros (nWords n), [], false⟩
  if a.bad then ⟨.inf, a.enter, a.stay, a.undecided, 0⟩
  else if cap < a.undecided.length then ⟨.unsettled, a.enter, a.stay, a.undecided, 0⟩
  else
    let b := a.undecided.foldl (patchStep cov) ⟨a.enter, a.stay, false⟩
    if b.hit then ⟨.inf, b.enter, b.stay, a.undecided, 1⟩ else ⟨.settled, b.enter, b.stay, a.undecided, 0⟩

/-- The class a row ends with: the interval class when decided, else the class of the CPU value. -/
def resolved (cls cov : Nat → RowClass) (r : Nat) : RowClass :=
  if cls r == .undecided then cov r else cls r

/-- The rows the intervals leave undecided, ascending. -/
def undecidedRows (n : Nat) (cls : Nat → RowClass) : List Nat :=
  (List.range n).filter (fun r => cls r == .undecided)

/-! ## The two loops in closed form -/

theorem decide_fold_bad (cls : Nat → RowClass) (l : List Nat) (a : Decide) :
    (l.foldl (decideStep cls) a).bad = (a.bad || l.any (fun r => cls r == .nonfinite)) := by
  induction l generalizing a with
  | nil => simp
  | cons r rs ih =>
    rw [List.foldl_cons, ih]
    unfold decideStep
    cases hb : a.bad
    · cases hc : cls r <;> simp [hb, hc]
    · simp [hb]

theorem decide_fold_clean (cls : Nat → RowClass) (l : List Nat) (a : Decide) (ha : a.bad = false)
    (h : l.any (fun r => cls r == .nonfinite) = false) :
    l.foldl (decideStep cls) a =
      ⟨setRows a.enter (l.filter (fun r => cls r == .enter)),
       setRows a.stay (l.filter (fun r => cls r == .enter || cls r == .stay)),
       a.undecided ++ l.filter (fun r => cls r == .undecided), false⟩ := by
  induction l generalizing a with
  | nil => cases a; simp_all
  | cons r rs ih =>
    simp only [List.any_cons, Bool.or_eq_false_iff] at h
    rw [List.foldl_cons]
    have hstep : (decideStep cls a r).bad = false := by
      unfold decideStep
      cases hc : cls r <;> simp_all
    rw [ih _ hstep h.2]
    unfold decideStep
    cases hc : cls r <;> simp_all [setRows_cons]

theorem patch_fold_hit (cov : Nat → RowClass) (l : List Nat) (a : Patch) :
    (l.foldl (patchStep cov) a).hit = (a.hit || l.any (fun r => cov r == .nonfinite)) := by
  induction l generalizing a with
  | nil => simp
  | cons r rs ih =>
    rw [List.foldl_cons, ih]
    unfold patchStep
    cases hb : a.hit
    · cases hc : cov r <;> simp [hb, hc]
    · simp [hb]

theorem patch_fold_clean (cov : Nat → RowClass) (l : List Nat) (a : Patch) (ha : a.hit = false)
    (h : l.any (fun r => cov r == .nonfinite) = false) :
    l.foldl (patchStep cov) a =
      ⟨setRows a.enter (l.filter (fun r => cov r == .enter)),
       setRows a.stay (l.filter (fun r => cov r == .enter || cov r == .stay)), false⟩ := by
  induction l generalizing a with
  | nil => cases a; simp_all
  | cons r rs ih =>
    simp only [List.any_cons, Bool.or_eq_false_iff] at h
    rw [List.foldl_cons]
    have hstep : (patchStep cov a r).hit = false := by
      unfold patchStep
      cases hc : cov r <;> simp_all
    rw [ih _ hstep h.2]
    unfold patchStep
    cases hc : cov r <;> simp_all [setRows_cons]

/-! ## Shape of the planes in every state -/

/-- Shape of a pair of planes for `n` rows: the sizes, `enter` implies `stay`, no bit at or past row `n`. -/
structure PlInv (n : Nat) (e s : Plane) : Prop where
  size_e : e.size = nWords n
  size_s : s.size = nWords n
  sub : ∀ r, bitAt e r = true → bitAt s r = true
  pad : ∀ r, bitAt s r = true → r < n

theorem plInv_zeros (n : Nat) : PlInv n (zeros (nWords n)) (zeros (nWords n)) :=
  ⟨by simp, by simp, by simp [bitAt_zeros], by simp [bitAt_zeros]⟩

theorem plInv_set_both (n r : Nat) (e s : Plane) (h : PlInv n e s) (hr : r < n) :
    PlInv n (setRow e r) (setRow s r) := by
  have he : r / 32 < e.size := by rw [h.size_e]; exact word_lt r n hr
  have hs : r / 32 < s.size := by rw [h.size_s]; exact word_lt r n hr
  refine ⟨by simp [h.size_e], by simp [h.size_s], ?_, ?_⟩
  · intro x
    rw [bitAt_setRow e r x he, bitAt_setRow s r x hs]
    by_cases hx : x = r
    · simp [hx]
    · simpa [hx] using h.sub x
  · intro x
    rw [bitAt_setRow s r x hs]
    by_cases hx : x = r
    · intro _; omega
    · simpa [hx] using h.pad x

theorem plInv_set_stay (n r : Nat) (e s : Plane) (h : PlInv n e s) (hr : r < n) :
    PlInv n e (setRow s r) := by
  have hs : r / 32 < s.size := by rw [h.size_s]; exact word_lt r n hr
  refine ⟨h.size_e, by simp [h.size_s], ?_, ?_⟩
  · intro x hx
    rw [bitAt_setRow s r x hs, h.sub x hx]; simp
  · intro x
    rw [bitAt_setRow s r x hs]
    by_cases hx : x = r
    · intro _; omega
    · simpa [hx] using h.pad x

theorem decideStep_inv (n : Nat) (cls : Nat → RowClass) (a : Decide) (r : Nat) (hr : r < n)
    (h : PlInv n a.enter a.stay) : PlInv n (decideStep cls a r).enter (decideStep cls a r).stay := by
  unfold decideStep
  cases hb : a.bad
  · cases hc : cls r <;> simp only [Bool.false_eq_true, ↓reduceIte]
    · exact h
    · exact plInv_set_both n r _ _ h hr
    · exact plInv_set_stay n r _ _ h hr
    · exact h
    · exact h
  · simpa using h

theorem patchStep_inv (n : Nat) (cov : Nat → RowClass) (a : Patch) (r : Nat) (hr : r < n)
    (h : PlInv n a.enter a.stay) : PlInv n (patchStep cov a r).enter (patchStep cov a r).stay := by
  unfold patchStep
  cases hb : a.hit
  · cases hc : cov r <;> simp only [Bool.false_eq_true, ↓reduceIte]
    · exact h
    · exact plInv_set_both n r _ _ h hr
    · exact plInv_set_stay n r _ _ h hr
    · exact h
    · exact h
  · simpa using h

/-- The undecided list of the first loop holds rows below `n` only. -/
theorem decide_fold_und_lt (n : Nat) (cls : Nat → RowClass) (l : List Nat) (a : Decide)
    (hl : ∀ r ∈ l, r < n) (ha : ∀ r ∈ a.undecided, r < n) :
    ∀ r ∈ (l.foldl (decideStep cls) a).undecided, r < n := by
  refine Fold.foldl_invariant (fun a : Decide => ∀ r ∈ a.undecided, r < n) _ l a ha ?_
  intro a x hx h
  unfold decideStep
  cases hb : a.bad
  · cases hc : cls x <;> simp only [Bool.false_eq_true, ↓reduceIte]
    · exact h
    · exact h
    · exact h
    · exact h
    · intro r hr
      simp only [List.mem_append, List.mem_singleton] at hr
      rcases hr with hr | hr
      · exact h r hr
      · rw [hr]; exact hl x hx
  · simpa using h

/-- In every state: the planes have `nWords n` words, `enter` implies `stay`, and no bit at or past row `n`
is set. -/
theorem settle_shape (cap n : Nat) (cls cov : Nat → RowClass) :
    PlInv n (settleSlot cap n cls cov).enter (settleSlot cap n cls cov).stay := by
  have hrange : ∀ r ∈ List.range n, r < n := fun r hr => List.mem_range.mp hr
  have h1 : PlInv n ((List.range n).foldl (decideStep cls) ⟨zeros (nWords n), zeros (nWords n), [], false⟩).enter
      ((List.range n).foldl (decideStep cls) ⟨zeros (nWords n), zeros (nWords n), [], false⟩).stay :=
    Fold.foldl_invariant (fun a : Decide => PlInv n a.enter a.stay) _ _ _ (plInv_zeros n)
      (fun a x hx h => decideStep_inv n cls a x (hrange x hx) h)
  have hu := decide_fold_und_lt n cls (List.range n) ⟨zeros (nWords n), zeros (nWords n), [], false⟩ hrange
    (by simp)
  unfold settleSlot
  simp only
  split
  · exact h1
  · split
    · exact h1
    · have h2 := Fold.foldl_invariant (fun b : Patch => PlInv n b.enter b.stay) (patchStep cov) _
        (⟨_, _, false⟩ : Patch) h1 (fun a x hx h => patchStep_inv n cov a x (hu x hx) h)
      split <;> exact h2

/-! ## State and planes in closed form -/

/-- `settle_slot` when no interval is certainly non-finite. -/
theorem settleSlot_clean (cap n : Nat) (cls cov : Nat → RowClass)
    (h : (List.range n).any (fun r => cls r == .nonfinite) = false) :
    settleSlot cap n cls cov =
      (let e0 := setRows (zeros (nWords n)) ((List.range n).filter (fun r => cls r == .enter))
       let s0 := setRows (zeros (nWords n)) ((List.range n).filter (fun r => cls r == .enter || cls r == .stay))
       let und := undecidedRows n cls
       if cap < und.length then ⟨.unsettled, e0, s0, und, 0⟩
       else
         let b := und.foldl (patchStep cov) ⟨e0, s0, false⟩
         if b.hit then ⟨.inf, b.enter, b.stay, und, 1⟩ else ⟨.settled, b.enter, b.stay, und, 0⟩) := by
  unfold settleSlot undecidedRows
  rw [decide_fold_clean cls _ _ rfl h]
  simp

/-- The state of a slot. -/
theorem settle_state (cap n : Nat) (cls cov : Nat → RowClass) :
    (settleSlot cap n cls cov).state =
      if (List.range n).any (fun r => cls r == .nonfinite) then .inf
      else if cap < (undecidedRows n cls).length then .unsettled
      else if (undecidedRows n cls).any (fun r => cov r == .nonfinite) then .inf
      else .settled := by
  cases h : (List.range n).any (fun r => cls r == .nonfinite)
  · rw [settleSlot_clean cap n cls cov h]
    simp only [Bool.false_eq_true, ↓reduceIte]
    split
    · rfl
    · rw [patch_fold_hit]
      simp only [Bool.false_or]
      split <;> rfl
  · have hb := decide_fold_bad cls (List.range n) ⟨zeros (nWords n), zeros (nWords n), [], false⟩
    rw [h] at hb
    unfold settleSlot
    simp [hb]

/-- Without a certainly non-finite interval the list holds exactly the undecided rows, ascending. -/
theorem settle_undecided (cap n : Nat) (cls cov : Nat → RowClass)
    (h : (List.range n).any (fun r => cls r == .nonfinite) = false) :
    (settleSlot cap n cls cov).undecided = undecidedRows n cls := by
  rw [settleSlot_clean cap n cls cov h]
  simp only
  split
  · rfl
  · split <;> rfl

/-- A settled slot: no interval was certainly non-finite, at most `cap` rows were undecided, and no
undecided row has a non-finite CPU class. -/
theorem settled_facts (cap n : Nat) (cls cov : Nat → RowClass)
    (h : (settleSlot cap n cls cov).state = .settled) :
    (List.range n).any (fun r => cls r == .nonfinite) = false ∧
    (undecidedRows n cls).length ≤ cap ∧
    (undecidedRows n cls).any (fun r => cov r == .nonfinite) = false := by
  rw [settle_state] at h
  cases h1 : (List.range n).any (fun r => cls r == .nonfinite)
  · simp only [h1, Bool.false_eq_true, ↓reduceIte] at h
    by_cases h2 : cap < (undecidedRows n cls).length
    · simp [h2] at h
    · simp only [h2, ↓reduceIte] at h
      cases h3 : (undecidedRows n cls).any (fun r => cov r == .nonfinite)
      · exact ⟨rfl, by omega, rfl⟩
      · simp [h3] at h
  · simp [h1] at h

/-- The planes of a settled slot are the plane bits of the resolved class of every row. -/
theorem settle_planes (cap n : Nat) (cls cov : Nat → RowClass)
    (h : (settleSlot cap n cls cov).state = .settled) (r : Nat) (hr : r < n) :
    bitAt (settleSlot cap n cls cov).enter r = (resolved cls cov r == .enter) ∧
    bitAt (settleSlot cap n cls cov).stay r =
      (resolved cls cov r == .enter || resolved cls cov r == .stay) := by
  obtain ⟨h1, h2, h3⟩ := settled_facts cap n cls cov h
  rw [settleSlot_clean cap n cls cov h1]
  have h2' : ¬ cap < (undecidedRows n cls).length := by omega
  simp only [h2', ↓reduceIte]
  have hhit := patch_fold_hit cov (undecidedRows n cls)
    ⟨setRows (zeros (nWords n)) ((List.range n).filter (fun r => cls r == .enter)),
     setRows (zeros (nWords n)) ((List.range n).filter (fun r => cls r == .enter || cls r == .stay)), false⟩
  rw [h3] at hhit
  simp only [Bool.or_self] at hhit
  simp only [hhit, Bool.false_eq_true, ↓reduceIte]
  rw [patch_fold_clean cov _ _ rfl h3]
  simp only
  have hw : ∀ (p : Nat → Bool) (x : Nat), x ∈ (List.range n).filter p → x / 32 < nWords n := by
    intro p x hx
    exact word_lt x n (List.mem_range.mp (List.mem_filter.mp hx).1)
  have hwu : ∀ (p : Nat → Bool) (x : Nat), x ∈ (undecidedRows n cls).filter p → x / 32 < nWords n := by
    intro p x hx
    exact word_lt x n (List.mem_range.mp (List.mem_filter.mp (List.mem_filter.mp hx).1).1)
  rw [bitAt_setRows _ _ r (by intro x hx; rw [size_setRows, size_zeros]; exact hwu _ x hx),
    bitAt_setRows _ _ r (by intro x hx; rw [size_zeros]; exact hw _ x hx),
    bitAt_setRows _ _ r (by intro x hx; rw [size_setRows, size_zeros]; exact hwu _ x hx),
    bitAt_setRows _ _ r (by intro x hx; rw [size_zeros]; exact hw _ x hx)]
  have hmem : r ∈ List.range n := List.mem_range.mpr hr
  simp only [bitAt_zeros, Bool.or_false, undecidedRows, List.mem_filter, hmem, true_and, resolved]
  cases hc : cls r <;> cases hv : cov r <;> simp

/-- In a settled slot no row resolves to `nonfinite`. -/
theorem settle_resolved_finite (cap n : Nat) (cls cov : Nat → RowClass)
    (h : (settleSlot cap n cls cov).state = .settled) (r : Nat) (hr : r < n) :
    resolved cls cov r ≠ .nonfinite := by
  obtain ⟨h1, _, h3⟩ := settled_facts cap n cls cov h
  have hmem : r ∈ List.range n := List.mem_range.mpr hr
  have a := List.any_eq_false.mp h1 r hmem
  unfold resolved
  cases hc : cls r
  all_goals simp only [hc] at a ⊢
  all_goals try simp at a
  all_goals try simp
  have b := List.any_eq_false.mp h3 r (by simp [undecidedRows, hmem, hc])
  simpa using b

/-- An `Inf` slot has a certainly non-finite interval or an undecided row with a non-finite CPU class. -/
theorem settle_inf (cap n : Nat) (cls cov : Nat → RowClass)
    (h : (settleSlot cap n cls cov).state = .inf) :
    (∃ r, r < n ∧ cls r = .nonfinite) ∨ (∃ r, r < n ∧ cls r = .undecided ∧ cov r = .nonfinite) := by
  rw [settle_state] at h
  cases h1 : (List.range n).any (fun r => cls r == .nonfinite)
  · simp only [h1, Bool.false_eq_true, ↓reduceIte] at h
    by_cases h2 : cap < (undecidedRows n cls).length
    · simp [h2] at h
    · simp only [h2, ↓reduceIte] at h
      cases h3 : (undecidedRows n cls).any (fun r => cov r == .nonfinite)
      · simp [h3] at h
      · right
        obtain ⟨r, hr, hv⟩ := List.any_eq_true.mp h3
        simp only [undecidedRows, List.mem_filter, List.mem_range, beq_iff_eq] at hr
        exact ⟨r, hr.1, hr.2, by simpa using hv⟩
  · left
    obtain ⟨r, hr, hv⟩ := List.any_eq_true.mp h1
    exact ⟨r, List.mem_range.mp hr, by simpa using hv⟩

/-- Exactly `cap` undecided rows still settle: the cap test is strict. -/
theorem settle_cap_boundary (cap n : Nat) (cls cov : Nat → RowClass)
    (hc : (undecidedRows n cls).length = cap) : (settleSlot cap n cls cov).state ≠ .unsettled := by
  rw [settle_state]
  have : ¬ cap < (undecidedRows n cls).length := by omega
  simp only [this, ↓reduceIte]
  split
  · simp
  · split <;> simp

theorem settle_patched_le_one (cap n : Nat) (cls cov : Nat → RowClass) :
    (settleSlot cap n cls cov).patchedNonfinite ≤ 1 := by
  unfold settleSlot
  simp only
  split
  · simp
  · split
    · simp
    · split <;> simp

/-! ## Composition with `classify_sound` -/

variable {F : Type} [FloatOrd F]

/-- With sound intervals and ordered thresholds, a settled slot holds the plane bits of the class of the CPU
value of every row, and every CPU value is finite. -/
theorem settle_planes_cpu (cap n : Nat) (t : Thr F) (iv : Nat → RowIv F) (val : Nat → F)
    (hrow : RowsSound n iv val) (ht : ThrOk t)
    (h : (settleSlot cap n (fun r => classify (iv r) t) (fun r => classOfValue t (val r))).state = .settled)
    (r : Nat) (hr : r < n) :
    fin (val r) = true ∧
    bitAt (settleSlot cap n (fun r => classify (iv r) t) (fun r => classOfValue t (val r))).enter r =
      (classBits (classOfValue t (val r))).1 ∧
    bitAt (settleSlot cap n (fun r => classify (iv r) t) (fun r => classOfValue t (val r))).stay r =
      (classBits (classOfValue t (val r))).2 := by
  have hres : resolved (fun r => classify (iv r) t) (fun r => classOfValue t (val r)) r
      = classOfValue t (val r) := by
    unfold resolved
    by_cases hu : classify (iv r) t = .undecided
    · simp [hu]
    · have := classify_sound (iv r) t (val r) (hrow.contains r hr) (hrow.wf r hr) ht.ordered hu
      simp [this]
  have hfin := settle_resolved_finite cap n _ _ h r hr
  have hpl := settle_planes cap n _ _ h r hr
  rw [hres] at hfin hpl
  refine ⟨?_, ?_, ?_⟩
  · cases hf : fin (val r)
    · exact absurd ((classOfValue_nonfinite_iff t (val r)).mpr hf) hfin
    · rfl
  · rw [hpl.1]; cases classOfValue t (val r) <;> rfl
  · rw [hpl.2]; cases classOfValue t (val r) <;> rfl

/-- With sound intervals and ordered thresholds, an `Inf` slot has a row whose CPU value is not finite. -/
theorem settle_inf_cpu (cap n : Nat) (t : Thr F) (iv : Nat → RowIv F) (val : Nat → F)
    (hrow : RowsSound n iv val) (ht : ThrOk t)
    (h : (settleSlot cap n (fun r => classify (iv r) t) (fun r => classOfValue t (val r))).state = .inf) :
    ∃ r, r < n ∧ fin (val r) = false := by
  rcases settle_inf cap n _ _ h with ⟨r, hr, hc⟩ | ⟨r, hr, _, hv⟩
  · refine ⟨r, hr, ?_⟩
    have hu : classify (iv r) t ≠ .undecided := by rw [hc]; simp
    have := classify_sound (iv r) t (val r) (hrow.contains r hr) (hrow.wf r hr) ht.ordered hu
    rw [hc] at this
    exact (classOfValue_nonfinite_iff t (val r)).mp this.symm
  · exact ⟨r, hr, (classOfValue_nonfinite_iff t (val r)).mp hv⟩

end Rcsr.FlatBound.Rows
