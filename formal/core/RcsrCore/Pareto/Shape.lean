import RcsrCore.Pareto.Canonical

/-!
Shape of the result of `Archive::canonicalize` (`rcsr-engine/src/pareto.rs`): it is a sublist of the sorted input,
its costs are pairwise different under `==`, its errors fall strictly, it is at most `max cap 1` long, and a second
call changes nothing. The two trim index rules (the one at `ad228547` and the one of #1463) are compared.

Limits: the theorems are about the model `canonicalizeBy` of `Canonical.lean`.
-/

namespace Rcsr.Pareto
open Rcsr.Prim

/-! ### Float facts used by the staircase -/

theorem flt_trans (a b c : W) (h1 : flt a b = true) (h2 : flt b c = true) : flt a c = true := by
  simp only [flt, fltLt, fold, isNaN, TOP, SIGN] at *; rcsr_bv
/-- A cost between two `==`-equal costs in the `total_cmp` order is `==`-equal to the first. -/
theorem feq_between (a b c : W) (h1 : totalLe a b = true) (h2 : totalLe b c = true) (h3 : feq a c = true) :
    feq a b = true := by
  simp only [totalLe, tcBits, feq, fltEq, fold, isNaN, TOP, SIGN] at *; rcsr_bv
theorem flt_nan_right (a n : W) (h : isNaN n = true) : flt a n = false := by
  simp only [flt, fltLt, fold, isNaN, TOP, SIGN] at *; rcsr_bv

/-! ### The staircase pass -/

section Stair
variable {α : Type} (ce el : α → α → Bool)

theorem stairGo_sublist (p : α) (xs : List α) : (stairGo ce el p xs).Sublist xs := by
  induction xs generalizing p with
  | nil => exact List.Sublist.slnil
  | cons s t ih =>
    simp only [stairGo]
    split
    · exact (ih p).cons s
    · split
      · exact (ih s).cons_cons s
      · exact (ih p).cons s

theorem staircase_sublist (xs : List α) : (staircase ce el xs).Sublist xs := by
  cases xs with
  | nil => exact List.Sublist.slnil
  | cons s t => exact (stairGo_sublist ce el s t).cons_cons s

theorem staircase_head? (xs : List α) : (staircase ce el xs).head? = xs.head? := by
  cases xs <;> rfl

/-- A list whose members are pairwise of different cost and of falling error is a fixed point. -/
theorem stairGo_id (p : α) (xs : List α)
    (h : (p :: xs).Pairwise (fun a b => ce a b = false ∧ el b a = true)) : stairGo ce el p xs = xs := by
  induction xs generalizing p with
  | nil => rfl
  | cons s t ih =>
    have hp := List.pairwise_cons.mp h
    have hps := hp.1 s (by simp)
    simp only [stairGo, hps.1, hps.2, Bool.false_eq_true, ↓reduceIte]
    rw [ih s hp.2]

theorem staircase_id (xs : List α)
    (h : xs.Pairwise (fun a b => ce a b = false ∧ el b a = true)) : staircase ce el xs = xs := by
  cases xs with
  | nil => rfl
  | cons s t => simp only [staircase]; rw [stairGo_id ce el s t h]

end Stair

/-- The relation between an earlier and a later member of a canonical front. -/
def Step (a b : Mem) : Prop := feq a.cost b.cost = false ∧ flt b.err a.err = true

theorem stairGo_pairwise (p : Mem) (xs : List Mem) (hs : (p :: xs).Pairwise (fun a b => costLe a b = true)) :
    (p :: stairGo (fun a b => feq a.cost b.cost) (fun a b => flt a.err b.err) p xs).Pairwise Step := by
  induction xs generalizing p with
  | nil => simp [stairGo]
  | cons s t ih =>
    have hp := List.pairwise_cons.mp hs
    have hst := List.pairwise_cons.mp hp.2
    have hpt : (p :: t).Pairwise (fun a b => costLe a b = true) :=
      List.pairwise_cons.mpr ⟨fun x hx => hp.1 x (List.mem_cons_of_mem _ hx), hst.2⟩
    simp only [stairGo]
    split
    · exact ih p hpt
    · rename_i hce
      split
      · rename_i hel
        have ihs := ih s hp.2
        refine List.pairwise_cons.mpr ⟨?_, ihs⟩
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · exact ⟨by simpa using hce, hel⟩
        · have hsx := (List.pairwise_cons.mp ihs).1 x hx
          have hxt : x ∈ t := (stairGo_sublist _ _ s t).subset hx
          refine ⟨?_, flt_trans _ _ _ hsx.2 hel⟩
          cases hf : feq p.cost x.cost
          · rfl
          · have := feq_between p.cost s.cost x.cost (hp.1 s (by simp)) (hst.1 x hxt) hf
            simp [this] at hce
      · exact ih p hpt

/-- On a list sorted by cost the staircase pass gives pairwise different costs and strictly falling errors. -/
theorem staircase_pairwise (xs : List Mem) (hs : xs.Pairwise (fun a b => costLe a b = true)) :
    (staircase (fun a b => feq a.cost b.cost) (fun a b => flt a.err b.err) xs).Pairwise Step := by
  cases xs with
  | nil => simp [staircase]
  | cons s t => exact stairGo_pairwise s t hs

/-- A NaN error in the first sorted member stops the pass: nothing else is kept. -/
theorem stairGo_nan (p : Mem) (xs : List Mem) (h : isNaN p.err = true) :
    stairGo (fun a b => feq a.cost b.cost) (fun a b => flt a.err b.err) p xs = [] := by
  induction xs with
  | nil => rfl
  | cons s t ih => simp only [stairGo, flt_nan_right s.err p.err h, Bool.false_eq_true, ↓reduceIte, ih, ite_self]

/-! ### The trim -/

section Trim
variable {α : Type}

theorem trimBy_length (idx : Nat → Nat → Nat → Nat) (cap : Nat) (xs : List α) :
    (trimBy idx cap xs).length ≤ max cap 1 := by
  unfold trimBy
  split
  · exact Nat.le_trans (List.length_filterMap_le _ _) (by simp)
  · omega

theorem trimBy_of_le (idx : Nat → Nat → Nat → Nat) (cap : Nat) (xs : List α) (h : xs.length ≤ cap) :
    trimBy idx cap xs = xs := by
  unfold trimBy
  split
  · omega
  · rfl

/-- Reading a list at strictly rising positions gives a sublist. -/
theorem filterMap_getElem?_sublist (xs : List α) (is : List Nat) (h : is.Pairwise (· < ·)) :
    (is.filterMap (fun i => xs[i]?)).Sublist xs := by
  let g : Nat → Option (Fin xs.length) := fun i => if h : i < xs.length then some ⟨i, h⟩ else none
  have e : is.filterMap (fun i => xs[i]?) = (is.filterMap g).map (fun x => xs[x]) := by
    rw [List.map_filterMap]
    congr 1
    funext i
    simp only [g]
    split <;> simp_all
  rw [e]
  refine List.map_getElem_sublist (List.Pairwise.filterMap g ?_ h)
  intro a a' haa b hb b' hb'
  simp only [g] at hb hb'
  split at hb <;> split at hb' <;> simp_all
  rw [← hb, ← hb']; exact haa

/-- An index rule is usable when it rises strictly in `k` whenever the trim runs. -/
def IdxRises (idx : Nat → Nat → Nat → Nat) : Prop :=
  ∀ n cap j k, 0 < cap → cap < n → j < k → k < cap → idx j n cap < idx k n cap

theorem trimBy_sublist (idx : Nat → Nat → Nat → Nat) (hidx : IdxRises idx) (cap : Nat) (xs : List α) :
    (trimBy idx cap xs).Sublist xs := by
  unfold trimBy
  split
  · rename_i hlen
    have e : (List.range (max cap 1)).filterMap (fun k => xs[idx k xs.length (max cap 1)]?) =
        ((List.range (max cap 1)).map (fun k => idx k xs.length (max cap 1))).filterMap (fun i => xs[i]?) := by
      rw [List.filterMap_map]; rfl
    rw [e]
    refine filterMap_getElem?_sublist xs _ (List.pairwise_map.mpr ?_)
    have hr : (List.range (max cap 1)).Pairwise (fun j k => j < k ∧ k < max cap 1) := by
      refine List.Pairwise.imp_of_mem ?_ (List.pairwise_lt_range (n := max cap 1))
      intro j k _ hk hjk
      exact ⟨hjk, List.mem_range.mp hk⟩
    refine hr.imp ?_
    intro j k ⟨hjk, hk⟩
    by_cases hc : cap = 0
    · subst hc; simp at hk; omega
    · have hm : max cap 1 = cap := by omega
      rw [hm] at hk ⊢
      exact hidx xs.length cap j k (by omega) hlen hjk hk
  · exact List.Sublist.refl xs

end Trim

theorem trim_idx_strict (n cap k : Nat) (hc : 0 < cap) (h : cap ≤ n) : k * n / cap < (k + 1) * n / cap := by
  have h1 : (k * n / cap + 1) * cap ≤ (k + 1) * n := by
    have := Nat.div_mul_le_self (k * n) cap
    rw [Nat.add_mul, Nat.add_mul, Nat.one_mul, Nat.one_mul]; omega
  exact Nat.lt_of_lt_of_le (Nat.lt_succ_self _) ((Nat.le_div_iff_mul_le hc).mpr h1)

theorem div_rises (n cap j k : Nat) (hc : 0 < cap) (h : cap ≤ n) (hjk : j < k) : j * n / cap < k * n / cap := by
  induction k with
  | zero => omega
  | succ m ih =>
    have hs := trim_idx_strict n cap m hc h
    by_cases hjm : j < m
    · exact Nat.lt_trans (ih hjm) hs
    · have : j = m := by omega
      subst this; exact hs

theorem trimIdx_rises : IdxRises trimIdx :=
  fun n cap j k hc h hjk _ => div_rises n cap j k hc (Nat.le_of_lt h) hjk

theorem trimIdxEnds_rises : IdxRises trimIdxEnds := by
  intro n cap j k hc h hjk hk
  unfold trimIdxEnds
  have h1 : ¬ cap ≤ 1 := by omega
  simp only [h1, ↓reduceIte]
  exact div_rises (n - 1) (cap - 1) j k (by omega) (by omega) hjk

/-- The rule at `ad228547` never keeps the last member, which holds the lowest error. -/
theorem trimIdx_drops_last (n cap k : Nat) (hc : 0 < cap) (h : cap < n) (hk : k < cap) : trimIdx k n cap < n - 1 := by
  unfold trimIdx
  have hle : k * n / cap ≤ (cap - 1) * n / cap := Nat.div_le_div_right (Nat.mul_le_mul_right n (by omega))
  refine Nat.lt_of_le_of_lt hle ?_
  rw [Nat.div_lt_iff_lt_mul hc]
  obtain ⟨c, rfl⟩ : ∃ c, cap = c + 1 := ⟨cap - 1, by omega⟩
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  rw [Nat.mul_add, Nat.mul_add, Nat.mul_one, Nat.mul_one, Nat.mul_comm m c]
  omega

/-- Both rules keep the first member. -/
theorem trimIdx_first (n cap : Nat) : trimIdx 0 n cap = 0 := by simp [trimIdx]
theorem trimIdxEnds_first (n cap : Nat) : trimIdxEnds 0 n cap = 0 := by
  unfold trimIdxEnds; split <;> simp

/-- The rule of #1463 keeps the last member for every cap of two or more. -/
theorem trimIdxEnds_last (n cap : Nat) (hc : 2 ≤ cap) : trimIdxEnds (cap - 1) n cap = n - 1 := by
  unfold trimIdxEnds
  have h1 : ¬ cap ≤ 1 := by omega
  simp only [h1, ↓reduceIte]
  exact Nat.mul_div_cancel_left (n - 1) (by omega)

/-- With the rule of #1463 and a cap of two or more the trim keeps the last member, which holds the lowest error. -/
theorem trimBy_trimIdxEnds_getLast? {α : Type} (cap : Nat) (hc : 2 ≤ cap) (xs : List α) :
    (trimBy trimIdxEnds cap xs).getLast? = xs.getLast? := by
  unfold trimBy
  split
  · rename_i hlen
    have hm : max cap 1 = (cap - 1) + 1 := by omega
    rw [hm, List.range_succ, List.filterMap_append]
    have hl : trimIdxEnds (cap - 1) xs.length (cap - 1 + 1) = xs.length - 1 := by
      have := trimIdxEnds_last xs.length cap hc
      rwa [show cap - 1 + 1 = cap by omega]
    have hx : xs[xs.length - 1]? = some (xs[xs.length - 1]'(by omega)) := List.getElem?_eq_getElem (by omega)
    simp only [List.filterMap_cons, hl, hx, List.filterMap_nil, List.getLast?_append, List.getLast?_singleton,
      Option.some_or]
    rw [List.getLast?_eq_getElem?, hx]
  · rfl

/-! ### The result of `canonicalizeBy` -/

section Result
variable (le : Mem → Mem → Bool)
  (htot : ∀ a b, (le a b || le b a) = true) (htr : ∀ a b c, le a b = true → le b c = true → le a c = true)
  (hcost : ∀ a b, le a b = true → costLe a b = true)
  (idx : Nat → Nat → Nat → Nat) (hidx : IdxRises idx)

include hidx in
theorem canonicalizeBy_sublist (cap : Nat) (xs : List Mem) :
    (canonicalizeBy le idx cap xs).Sublist (xs.mergeSort le) :=
  (trimBy_sublist idx hidx cap _).trans (staircase_sublist _ _ _)

theorem canonicalizeBy_length (cap : Nat) (xs : List Mem) : (canonicalizeBy le idx cap xs).length ≤ max cap 1 :=
  trimBy_length idx cap _

include htot htr hcost hidx in
/-- Pairwise different costs under `==` and strictly falling errors, with no hypothesis on NaN. -/
theorem canonicalizeBy_step (cap : Nat) (xs : List Mem) : (canonicalizeBy le idx cap xs).Pairwise Step := by
  refine List.Pairwise.sublist (trimBy_sublist idx hidx cap _) (staircase_pairwise _ ?_)
  exact (List.pairwise_mergeSort htr htot xs).imp (fun {a b} h => hcost a b h)

include htot htr hidx in
theorem canonicalizeBy_sorted (cap : Nat) (xs : List Mem) :
    (canonicalizeBy le idx cap xs).Pairwise (fun a b => le a b = true) :=
  List.Pairwise.sublist (canonicalizeBy_sublist le idx hidx cap xs) (List.pairwise_mergeSort htr htot xs)

include htot htr hcost hidx in
/-- A second call changes nothing. `h0` says the index rule reads position 0 of a one-member list. -/
theorem canonicalizeBy_idempotent (h0 : idx 0 1 1 = 0) (cap : Nat) (xs : List Mem) :
    canonicalizeBy le idx cap (canonicalizeBy le idx cap xs) = canonicalizeBy le idx cap xs := by
  have hsorted := canonicalizeBy_sorted le htot htr idx hidx cap xs
  have hstep := canonicalizeBy_step le htot htr hcost idx hidx cap xs
  have hlen := canonicalizeBy_length le idx cap xs
  generalize canonicalizeBy le idx cap xs = ys at hsorted hstep hlen
  unfold canonicalizeBy
  rw [List.mergeSort_of_pairwise hsorted, staircase_id _ _ ys hstep]
  by_cases hc : ys.length ≤ cap
  · exact trimBy_of_le idx cap ys hc
  · have hcap : cap = 0 := by omega
    subst hcap
    match ys, hlen, hc with
    | [y], _, _ => simp [trimBy, h0]

/-- The first member of the result is the first member of the sorted input, when the rule keeps position 0. -/
theorem canonicalizeBy_head? (h0 : ∀ n cap, idx 0 n cap = 0) (cap : Nat) (xs : List Mem) :
    (canonicalizeBy le idx cap xs).head? = (xs.mergeSort le).head? := by
  unfold canonicalizeBy
  rw [← staircase_head? (fun a b => feq a.cost b.cost) (fun a b => flt a.err b.err) (xs.mergeSort le)]
  generalize staircase (fun a b : Mem => feq a.cost b.cost) (fun a b => flt a.err b.err) (xs.mergeSort le) = zs
  unfold trimBy
  split
  · cases zs with
    | nil => simp at *
    | cons z t =>
      have hr : List.range (max cap 1) = 0 :: (List.range (max cap 1 - 1)).map Nat.succ := by
        rw [← List.range_succ_eq_map]; congr 1; omega
      rw [hr]; simp [h0]
  · rfl

/-- When the first sorted member has a NaN error the staircase holds that member alone. -/
theorem canonicalizeBy_nan_head (cap : Nat) (xs : List Mem) (p : Mem) (t : List Mem)
    (hs : xs.mergeSort le = p :: t) (hn : isNaN p.err = true) :
    canonicalizeBy le idx cap xs = trimBy idx cap [p] := by
  unfold canonicalizeBy
  rw [hs]; simp only [staircase, stairGo_nan p t hn]

end Result

theorem sortLe_costLe (a b : Mem) (h : sortLe a b = true) : costLe a b = true := by
  simp only [sortLe, lexLe, Bool.and_eq_true] at h; exact h.1
theorem canonLe_costLe (a b : Mem) (h : canonLe a b = true) : costLe a b = true := by
  simp only [canonLe, lexLe, Bool.and_eq_true] at h; exact h.1

/-! ### The instance that models the Rust text -/

theorem canonicalize_sublist (cap : Nat) (xs : List Mem) : (canonicalize cap xs).Sublist (xs.mergeSort canonLe) :=
  canonicalizeBy_sublist canonLe trimIdxEnds trimIdxEnds_rises cap xs
theorem canonicalize_length (cap : Nat) (xs : List Mem) : (canonicalize cap xs).length ≤ max cap 1 :=
  canonicalizeBy_length canonLe trimIdxEnds cap xs
theorem canonicalize_step (cap : Nat) (xs : List Mem) : (canonicalize cap xs).Pairwise Step :=
  canonicalizeBy_step canonLe canonLe_total canonLe_trans canonLe_costLe trimIdxEnds trimIdxEnds_rises cap xs
theorem canonicalize_idempotent (cap : Nat) (xs : List Mem) :
    canonicalize cap (canonicalize cap xs) = canonicalize cap xs :=
  canonicalizeBy_idempotent canonLe canonLe_total canonLe_trans canonLe_costLe trimIdxEnds trimIdxEnds_rises
    (trimIdxEnds_first 1 1) cap xs
theorem canonicalize_head? (cap : Nat) (xs : List Mem) : (canonicalize cap xs).head? = (xs.mergeSort canonLe).head? :=
  canonicalizeBy_head? canonLe trimIdxEnds trimIdxEnds_first cap xs

end Rcsr.Pareto
