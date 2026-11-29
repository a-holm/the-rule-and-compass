import Mathlib
import RcsrCore.Prim

/-!
Link check of the `rcsr_math` package: one fact that needs Mathlib and one that needs `rcsr_core`.

Limits: these two theorems say nothing about rcsr. They show that both dependencies resolve.
-/

namespace Rcsr.Math

/-- Needs the reals and a Mathlib tactic. -/
theorem sum_of_squares_nonneg (x y : ℝ) : 0 ≤ x ^ 2 + y ^ 2 := by positivity

/-- Needs the core package. -/
theorem top_is_not_finite : Rcsr.Prim.isFinite Rcsr.Prim.TOP = false := by decide

end Rcsr.Math
