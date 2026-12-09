import RcsrCore.Pareto.Canonical
import RcsrCore.Pareto.Insert

/-!
Model of `canonical_front` in `rcsr-engine/src/search.rs`: sort the scored candidates, insert them in that order into
an empty archive, then canonicalize.

The comparator, the trim index rule, the first test of the insertion, epsilon-dominance and the duplicate test are
parameters. The permutation theorems hold for every dominance predicate, so the tolerance arithmetic of
`Archive::dominates` needs no model.

Limits: the theorems say the front is a function of the multiset of `(cost bits, error bits, structural hash)`.
That two runs build the same multiset is a property of the search loop and is not stated here.
-/

namespace Rcsr.Search
open Rcsr.Prim Rcsr.Pareto

/-- `canonical_front(cap, scored)` on member lists. `Archive::new` raises a cap of 0 to 1. -/
def canonicalFrontBy (le : Mem → Mem → Bool) (idx : Nat → Nat → Nat → Nat) (reject : Mem → Bool)
    (dom near : Mem → Mem → Bool) (cap : Nat) (xs : List Mem) : List Mem :=
  canonicalizeBy le idx (max cap 1) ((xs.mergeSort le).foldl (tryInsertBy reject dom near (max cap 1)) [])

/-- A permutation of the candidates changes nothing when no two different candidates are tied under `le`. -/
theorem canonicalFrontBy_perm_of_noTie (le : Mem → Mem → Bool)
    (htot : ∀ a b, (le a b || le b a) = true) (htr : ∀ a b c, le a b = true → le b c = true → le a c = true)
    (idx : Nat → Nat → Nat → Nat) (reject : Mem → Bool) (dom near : Mem → Mem → Bool) (cap : Nat)
    (xs ys : List Mem) (h : xs.Perm ys) (hx : NoTie le xs) :
    canonicalFrontBy le idx reject dom near cap xs = canonicalFrontBy le idx reject dom near cap ys := by
  unfold canonicalFrontBy
  rw [mergeSort_eq_of_perm le htot htr xs ys h hx]

/-- With the four-key order of #1465 the front is a function of the multiset of candidates, for every bit pattern,
every dominance predicate, every duplicate test, every first test and every trim rule. -/
theorem canonicalFrontBy_canonLe_perm (idx : Nat → Nat → Nat → Nat) (reject : Mem → Bool)
    (dom near : Mem → Mem → Bool) (cap : Nat) (xs ys : List Mem) (h : xs.Perm ys) :
    canonicalFrontBy canonLe idx reject dom near cap xs = canonicalFrontBy canonLe idx reject dom near cap ys :=
  canonicalFrontBy_perm_of_noTie canonLe canonLe_total canonLe_trans idx reject dom near cap xs ys h (noTie_canonLe xs)

/-- Every member of the front is a candidate. -/
theorem foldl_tryInsertBy_subset (reject : Mem → Bool) (dom near : Mem → Mem → Bool) (cap : Nat)
    (cands acc : List Mem) (m : Mem) (h : m ∈ cands.foldl (tryInsertBy reject dom near cap) acc) :
    m ∈ acc ∨ m ∈ cands := by
  induction cands generalizing acc with
  | nil => exact Or.inl h
  | cons c t ih =>
    rcases ih _ h with h1 | h1
    · rcases tryInsertBy_subset reject dom near cap acc c m h1 with h2 | h2
      · exact Or.inl h2
      · exact Or.inr (h2 ▸ List.mem_cons_self)
    · exact Or.inr (List.mem_cons_of_mem _ h1)

/-- The archive stays within the cap through the whole insertion loop. -/
theorem foldl_tryInsertBy_length (reject : Mem → Bool) (dom near : Mem → Mem → Bool) (cap : Nat)
    (cands acc : List Mem) (h : acc.length ≤ cap) :
    (cands.foldl (tryInsertBy reject dom near cap) acc).length ≤ cap := by
  induction cands generalizing acc with
  | nil => exact h
  | cons c t ih => exact ih _ (tryInsertBy_length reject dom near cap acc c h)

/-- Epsilon-dominance over exact integers. Errors are in units of `1e-7`, so `1.0` is `10^7` units, and
`a_e <= b_e + 1e-6 * (1 + max |a_e| |b_e|)` is multiplied by `10^6`. Arguments: error and cost of `a`, then of `b`. -/
def epsDomZ (ae ac be bc : Int) : Bool :=
  if ac > bc then false
  else if ac < bc then decide (1000000 * ae ≤ 1000000 * be + (10000000 + max ae.natAbs be.natAbs))
  else decide (ae < be)

/-- The formula is not transitive: `(1, 1.000003)`, `(2, 1.0000015)`, `(3, 1.0)` as `(cost, error)`. -/
theorem epsDomZ_not_transitive :
    epsDomZ 10000030 1 10000015 2 = true ∧ epsDomZ 10000015 2 10000000 3 = true ∧
    epsDomZ 10000030 1 10000000 3 = false := by decide

/-! ### The instance that models the Rust text

The three parameters follow the same rule as `Rcsr.Pareto.canonicalize` and `Rcsr.Pareto.tryInsert`. -/

/-- `canonical_front`. -/
def canonicalFront := canonicalFrontBy sortLe trimIdxEnds rejectNonFinite

/-- A permutation of the candidates changes nothing when no two different candidates are tied. -/
theorem canonicalFront_perm_of_noTie (dom near : Mem → Mem → Bool) (cap : Nat) (xs ys : List Mem)
    (h : xs.Perm ys) (hx : NoTie sortLe xs) : canonicalFront dom near cap xs = canonicalFront dom near cap ys :=
  canonicalFrontBy_perm_of_noTie sortLe sortLe_total sortLe_trans trimIdxEnds rejectNonFinite dom near cap xs ys h hx

end Rcsr.Search
