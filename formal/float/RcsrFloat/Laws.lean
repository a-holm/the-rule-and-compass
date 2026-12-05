import RcsrFloat.Div
import RcsrFloat.MinMax

/-!
The operations of Lean's `Float` as an instance of `Ops`, and the theorem `nativeLaws : ArithLaws nativeOps`: the 18
arithmetic hypotheses of the interval soundness proofs hold for it.

Limits: `+ - * /` are Lean's `Float` operations read through `Float.ofBits`; the theorem is about Lean's logical
model of `Float` (`Float.Model`), and that compiled Rust, CUDA or Lean arithmetic equals that model is not proven.
`min` and `max` restate `f64::min` and `f64::max` through the order key (`natMin`, `natMax`).
-/

namespace Rcsr.FloatLaws

open Rcsr.FlatBound.Interval

/-- `+ - * /` of Lean's `Float` and `f64::min`, `f64::max` on bit patterns. -/
def nativeOps : Ops := ⟨natAdd, natSub, natMul, natDiv, natMin, natMax⟩

/-- The 18 arithmetic laws hold for Lean's `Float` operations. -/
theorem nativeLaws : ArithLaws nativeOps where
  add_nan_iff := natAdd_nan_iff
  add_mono := natAdd_mono
  add_zero := natAdd_zero
  sub_nan_iff := natSub_nan_iff
  sub_mono := natSub_mono
  mul_nan_iff := natMul_nan_iff
  mul_mono_left := natMul_mono_left
  mul_anti_left := natMul_anti_left
  mul_comm := natMul_comm
  mul_self_nonneg := natMul_self_nonneg
  neg_mul := natMul_neg
  div_nan_iff := natDiv_nan_iff
  div_mono_num := natDiv_mono_num
  div_anti_num := natDiv_anti_num
  div_den_pos := natDiv_den_pos
  div_den_neg := natDiv_den_neg
  min_key := natMin_key
  max_key := natMax_key

end Rcsr.FloatLaws
