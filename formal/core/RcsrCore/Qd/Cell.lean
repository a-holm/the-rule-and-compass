import RcsrCore.Pareto.Insert

/-!
Model of the entry list of `QdCell::insert` and of `QdCell::dominates` in `rcsr-engine/src/qd.rs`.

A cell entry is read through the same three words as an archive member (`Rcsr.Pareto.Mem`): cost bits, error bits
and the structural hash. The insertion is the skeleton `Rcsr.Pareto.insertWith` with the cell trim: a stable sort by
the three-key order and removal of middle entries.

Limits: the `bool` that `QdCell::insert` returns is not modelled (#1464 defines it, tests cover it). The tolerance
comparison of `QdCell::dominates` at different costs is the parameter `eps`. No order independence is claimed: a cell
depends on arrival order by design.
-/

namespace Rcsr.Qd
open Rcsr.Prim Rcsr.Pareto

/-- The cell trim: `sort_by` the three keys, then `remove(len / 2)` while the cell is longer than `cap`. -/
def cellShrink (cap : Nat) (entries : List Mem) : List Mem :=
  dropMid cap entries.length (entries.mergeSort sortLe)

/-- The first test of `QdCell::insert`: a NaN cost. -/
def rejectNanCost (e : Mem) : Bool := isNaN e.cost

/-- The entry list after `QdCell::insert(entry, cap)`. The loop uses `cap.max(1)`. -/
def cellInsertBy (reject : Mem → Bool) (dom near : Mem → Mem → Bool) (cap : Nat) : List Mem → Mem → List Mem :=
  insertWith reject dom near (max cap 1) (cellShrink (max cap 1))

/-- The entry list as the Rust text has it. -/
def cellInsert := cellInsertBy rejectNanCost

/-- `QdCell::dominates`. `eps a b` stands for `a.error <= b.error + tol`. A NaN cost takes the last branch. -/
def cellDom (eps : Mem → Mem → Bool) (a b : Mem) : Bool :=
  if flt b.cost a.cost then false
  else if flt a.cost b.cost then eps a b
  else flt a.err b.err || (feq a.err b.err && a.hash.ult b.hash)

theorem cellShrink_subset (cap : Nat) (l : List Mem) (m : Mem) (h : m ∈ cellShrink cap l) : m ∈ l := by
  unfold cellShrink at h
  exact List.mem_mergeSort.mp ((dropMid_sublist _ _ _).subset h)

theorem cellShrink_length (cap : Nat) (l : List Mem) : (cellShrink cap l).length ≤ cap := by
  unfold cellShrink
  exact dropMid_length cap _ _ (by rw [List.length_mergeSort]; omega)

section Cell
variable (reject : Mem → Bool) (dom near : Mem → Mem → Bool) (cap : Nat) (entries : List Mem) (e : Mem)

/-- A cell within `max cap 1` entries stays within it. -/
theorem cellInsertBy_length (h : entries.length ≤ max cap 1) :
    (cellInsertBy reject dom near cap entries e).length ≤ max cap 1 :=
  insertWith_length reject dom near _ _ entries e (cellShrink_length _) h

theorem cellInsertBy_subset (m : Mem) (h : m ∈ cellInsertBy reject dom near cap entries e) : m ∈ entries ∨ m = e :=
  insertWith_subset reject dom near _ _ entries e (cellShrink_subset _) m h

/-- No entry dominates another, before and after, for every dominance predicate. -/
theorem cellInsertBy_antichain (h : entries.Pairwise (fun a b => dom a b = false ∧ dom b a = false)) :
    (cellInsertBy reject dom near cap entries e).Pairwise (fun a b => dom a b = false ∧ dom b a = false) := by
  refine insertWith_antichain reject dom near _ _ entries e ?_ h
  intro l hl
  unfold cellShrink
  exact List.Pairwise.sublist (dropMid_sublist _ _ _)
    ((List.mergeSort_perm l sortLe).symm.pairwise hl (fun hxy => ⟨hxy.2, hxy.1⟩))

end Cell

/-- No entry of a cell built by `QdCell::insert` has a NaN cost. -/
theorem cellInsert_no_nan_cost (dom near : Mem → Mem → Bool) (cap : Nat) (entries : List Mem) (e : Mem)
    (h : ∀ m, m ∈ entries → isNaN m.cost = false) (m : Mem) (hm : m ∈ cellInsert dom near cap entries e) :
    isNaN m.cost = false :=
  insertWith_forall rejectNanCost dom near _ _ entries e (cellShrink_subset _) (fun m => isNaN m.cost = false) h
    (fun hr => by simpa [rejectNanCost] using hr) m hm

/-- At one cost, two entries with finite errors that differ in error value or in hash are ordered by `cellDom`:
one dominates the other. So a cell holds at most one entry per `(cost, error value, hash)`. -/
theorem cellDom_equal_cost_total (eps : Mem → Mem → Bool) (a b : Mem) (hc : a.cost = b.cost)
    (ha : isNaN a.err = false) (hb : isNaN b.err = false) (hne : feq a.err b.err = false ∨ a.hash ≠ b.hash) :
    cellDom eps a b = true ∨ cellDom eps b a = true := by
  have hirr : flt b.cost b.cost = false := by simp only [flt, fltLt, fold, isNaN, TOP, SIGN]; rcsr_bv
  have htri : (flt a.err b.err || flt b.err a.err || feq a.err b.err) = true := by
    simp only [flt, feq, fltLt, fltEq, fold, isNaN, TOP, SIGN] at *; rcsr_bv
  have hsym : feq a.err b.err = feq b.err a.err := by
    simp only [feq, fltEq, fold, isNaN, TOP, SIGN]; rcsr_bv
  have hh : a.hash ≠ b.hash → (a.hash.ult b.hash || b.hash.ult a.hash) = true := by
    intro hn
    have : (a.hash == b.hash) = false := by simpa using hn
    rcsr_bv
  simp only [cellDom, hc, hirr, Bool.false_eq_true, ↓reduceIte]
  rcases hne with h1 | h1
  · rw [h1] at htri; rw [← hsym, h1]
    cases h2 : flt a.err b.err <;> cases h3 : flt b.err a.err <;> simp_all
  · have := hh h1
    cases h2 : flt a.err b.err <;> cases h3 : flt b.err a.err <;> cases h4 : feq a.err b.err <;>
      cases h5 : a.hash.ult b.hash <;> cases h6 : b.hash.ult a.hash <;> simp_all

end Rcsr.Qd
