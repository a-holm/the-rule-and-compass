import RcsrCore.FlatBound.Interval.Rules

/-!
Shared lemmas of the soundness proofs: the NaN-state algebra, the comparisons as key facts, and containment in the
rows every rule can return.
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim

theorem nmax_certain (s t : NanSt) : nmax s t = .certain ↔ s = .certain ∨ t = .certain := by
  cases s <;> cases t <;> simp [nmax]

theorem nmax_no (s t : NanSt) : nmax s t = .no ↔ s = .no ∧ t = .no := by
  cases s <;> cases t <;> simp [nmax]

theorem joinNan_eq_nmax (s t : NanSt) : joinNan s t = nmax s t := by
  cases s <;> cases t <;> simp [joinNan, nmax]

theorem joinNan_certain (s t : NanSt) : joinNan s t = .certain ↔ s = .certain ∨ t = .certain := by
  rw [joinNan_eq_nmax]; exact nmax_certain s t

theorem joinNan_no (s t : NanSt) : joinNan s t = .no ↔ s = .no ∧ t = .no := by
  rw [joinNan_eq_nmax]; exact nmax_no s t

theorem feq_iff (x y : W) (hx : isNaN x = false) (hy : isNaN y = false) : feq x y = true ↔ key x = key y := by
  simp [feq, hx, hy]

theorem flt_iff (x y : W) (hx : isNaN x = false) (hy : isNaN y = false) : flt x y = true ↔ key x < key y := by
  simp [flt, hx, hy]

theorem fle_iff (x y : W) (hx : isNaN x = false) (hy : isNaN y = false) : fle x y = true ↔ key x ≤ key y := by
  simp [fle, hx, hy]

theorem flt_false (x y : W) (hx : isNaN x = false) (hy : isNaN y = false) (h : ¬ key x < key y) :
    flt x y = false := by
  simp [flt, hx, hy, h]

theorem fle_false (x y : W) (hx : isNaN x = false) (hy : isNaN y = false) (h : ¬ key x ≤ key y) :
    fle x y = false := by
  simp [fle, hx, hy, h]

theorem wf_nanRow : WF nanRow := by
  simp [WF, nanRow, consts_not_nan]

theorem contains_nanRow (p : W) (h : isNaN p = true) : Contains nanRow p := by
  refine ⟨fun _ => by simp [nanRow], fun _ => h, fun h' => ?_⟩
  simp [h] at h'

/-- The full line with state `maybe` contains every double. -/
theorem contains_full (p : W) : Contains ⟨NINF, PINF, .maybe⟩ p := by
  refine ⟨fun _ => by simp, fun h => by simp at h, fun h => ?_⟩
  have := key_range p h
  simp only [key_NINF, key_PINF]; omega

theorem wf_full : WF ⟨NINF, PINF, .maybe⟩ := by
  simp [WF, consts_not_nan]

theorem point_sound (v : W) : Contains (point v) v ∧ WF (point v) := by
  unfold point
  cases h : isNaN v with
  | true => simpa using ⟨contains_nanRow v h, wf_nanRow⟩
  | false =>
    refine ⟨⟨fun h' => by simp [h] at h', fun h' => by simp at h', fun _ => ?_⟩, ?_⟩
    · simp
    · simp [WF, h]

end Rcsr.FlatBound.Interval
