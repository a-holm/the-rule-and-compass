import RcsrCore.FlatBound.Interval.Order

/-!
The arithmetic of the CPU evaluator as parameters, and the order-level laws the soundness proofs use.

`Ops` holds `+ - * /`, `f64::min` and `f64::max` on bit patterns. `ArithLaws O` is a structure of hypotheses: every
theorem that needs a law takes `L : ArithLaws O`, so the law is visible in the theorem statement. No law fixes the
sign of a zero result or the payload of a NaN result. Division by a zero is absent: the evaluator and the rules never
divide by a value with `|b| < 1e-12`.

Limits: the laws are assumptions about IEEE 754 round-to-nearest arithmetic. The evidence is the Rust test
`ieee_order_laws`, one assertion block per field.
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim

/-- The six two-operand operations of the evaluator on bit patterns. -/
structure Ops where
  add : W → W → W
  sub : W → W → W
  mul : W → W → W
  div : W → W → W
  min : W → W → W
  max : W → W → W

structure ArithLaws (O : Ops) : Prop where
  /-- A1 -/
  add_nan_iff : ∀ x y, isNaN (O.add x y) = true ↔
    (isNaN x = true ∨ isNaN y = true ∨ (key x = TOPi ∧ key y = -TOPi) ∨ (key x = -TOPi ∧ key y = TOPi))
  /-- A2 -/
  add_mono : ∀ x x' y y', isNaN (O.add x y) = false → isNaN (O.add x' y') = false →
    key x ≤ key x' → key y ≤ key y' → key (O.add x y) ≤ key (O.add x' y')
  /-- A3 -/
  add_zero : ∀ x, isNaN x = false → key (O.add x ZERO) = key x
  /-- S1 -/
  sub_nan_iff : ∀ x y, isNaN (O.sub x y) = true ↔
    (isNaN x = true ∨ isNaN y = true ∨ (key x = TOPi ∧ key y = TOPi) ∨ (key x = -TOPi ∧ key y = -TOPi))
  /-- S2 -/
  sub_mono : ∀ x x' y y', isNaN (O.sub x y) = false → isNaN (O.sub x' y') = false →
    key x ≤ key x' → key y' ≤ key y → key (O.sub x y) ≤ key (O.sub x' y')
  /-- M1 -/
  mul_nan_iff : ∀ x y, isNaN (O.mul x y) = true ↔
    (isNaN x = true ∨ isNaN y = true ∨ (key x = 0 ∧ (key y = TOPi ∨ key y = -TOPi)) ∨
      ((key x = TOPi ∨ key x = -TOPi) ∧ key y = 0))
  /-- M2 -/
  mul_mono_left : ∀ x x' y, isNaN (O.mul x y) = false → isNaN (O.mul x' y) = false →
    0 ≤ key y → key x ≤ key x' → key (O.mul x y) ≤ key (O.mul x' y)
  /-- M3 -/
  mul_anti_left : ∀ x x' y, isNaN (O.mul x y) = false → isNaN (O.mul x' y) = false →
    key y ≤ 0 → key x ≤ key x' → key (O.mul x' y) ≤ key (O.mul x y)
  /-- M4 -/
  mul_comm : ∀ x y, isNaN (O.mul x y) = isNaN (O.mul y x) ∧
    (isNaN (O.mul x y) = false → key (O.mul x y) = key (O.mul y x))
  /-- M5 -/
  mul_self_nonneg : ∀ x, isNaN x = false → isNaN (O.mul x x) = false ∧ 0 ≤ key (O.mul x x)
  /-- M6 -/
  neg_mul : ∀ x y, isNaN (O.mul (fneg x) y) = isNaN (O.mul x y) ∧
    (isNaN (O.mul x y) = false → key (O.mul (fneg x) y) = -key (O.mul x y))
  /-- D1 -/
  div_nan_iff : ∀ x y, key y ≠ 0 → (isNaN (O.div x y) = true ↔
    (isNaN x = true ∨ isNaN y = true ∨ ((key x = TOPi ∨ key x = -TOPi) ∧ (key y = TOPi ∨ key y = -TOPi))))
  /-- D2 -/
  div_mono_num : ∀ x x' y, isNaN (O.div x y) = false → isNaN (O.div x' y) = false →
    0 < key y → key x ≤ key x' → key (O.div x y) ≤ key (O.div x' y)
  /-- D3 -/
  div_anti_num : ∀ x x' y, isNaN (O.div x y) = false → isNaN (O.div x' y) = false →
    key y < 0 → key x ≤ key x' → key (O.div x' y) ≤ key (O.div x y)
  /-- D4 -/
  div_den_pos : ∀ x y y', isNaN (O.div x y) = false → isNaN (O.div x y') = false →
    0 < key y → key y ≤ key y' →
    (0 ≤ key x → key (O.div x y') ≤ key (O.div x y)) ∧ (key x ≤ 0 → key (O.div x y) ≤ key (O.div x y'))
  /-- D5 -/
  div_den_neg : ∀ x y y', isNaN (O.div x y) = false → isNaN (O.div x y') = false →
    key y ≤ key y' → key y' < 0 →
    (0 ≤ key x → key (O.div x y') ≤ key (O.div x y)) ∧ (key x ≤ 0 → key (O.div x y) ≤ key (O.div x y'))
  /-- X1 -/
  min_key : ∀ a b, isNaN a = false → isNaN b = false →
    isNaN (O.min a b) = false ∧ key (O.min a b) = min (key a) (key b)
  /-- X2 -/
  max_key : ∀ a b, isNaN a = false → isNaN b = false →
    isNaN (O.max a b) = false ∧ key (O.max a b) = max (key a) (key b)

end Rcsr.FlatBound.Interval
