import RcsrCore.FlatBound.Interval.Div
import RcsrCore.FlatBound.Interval.Select
import RcsrCore.FlatBound.Interval.Libm

/-!
The tree of the check operators, the CPU evaluator `eval` of `rcsr-engine/src/expr.rs` restricted to them, the
interval of a tree by recursion (`ivOfTree`), and the soundness theorem of one row.

`ivOfTree` is the recursion the stack machine `row_iv` of `rows.rs` computes for the words of
`compile_check_program`. That the machine equals the recursion is the encoder project (P5), not this file.

Limits: `eval` restates 17 arms of the Rust `eval` by hand. A missing column is whatever `row` returns for that
index; the encoder refuses such trees.
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim

/-- The 7 one-operand check operators. -/
inductive UnOp where
  | neg | abs | square | exp | tanh | logistic | gauss
  deriving DecidableEq, Repr

/-- The 7 two-operand check operators. -/
inductive BinOp where
  | add | sub | mul | div | min | max | greater
  deriving DecidableEq, Repr

/-- A tree the encoder accepts: 15 operators, `Const` and `Input`. -/
inductive Tree where
  | const (v : W)
  | input (i : Nat)
  | un (op : UnOp) (k : Tree)
  | bin (op : BinOp) (a b : Tree)
  | ite (c t e : Tree)
  deriving Repr

/-- `CHECK_ULPS = 64` as an `i64`. -/
def CHECK_ULPS : W := 64#64

theorem CHECK_ULPS_toInt : CHECK_ULPS.toInt = 64 := by decide

/-- The one-operand arms of `eval`. -/
def evalUn (O : Ops) (cpuExp cpuTanh : W → W) : UnOp → W → W
  | .neg, x => fneg x
  | .abs, x => fabs x
  | .square, x => O.mul x x
  | .exp, x => evalExp cpuExp x
  | .tanh, x => cpuTanh x
  | .logistic, x => evalLogistic O cpuExp x
  | .gauss, x => evalGauss O cpuExp x

/-- The two-operand arms of `eval`. -/
def evalBin (O : Ops) : BinOp → W → W → W
  | .add, x, y => O.add x y
  | .sub, x, y => O.sub x y
  | .mul, x, y => O.mul x y
  | .div, x, y => evalDiv O x y
  | .min, x, y => evalMin O x y
  | .max, x, y => evalMax O x y
  | .greater, x, y => evalGreater x y

/-- `eval` of `expr.rs` on the check operators. `row i` is column `i` of the row. -/
def eval (O : Ops) (cpuExp cpuTanh : W → W) (row : Nat → W) : Tree → W
  | .const v => v
  | .input i => row i
  | .un op k => evalUn O cpuExp cpuTanh op (eval O cpuExp cpuTanh row k)
  | .bin op a b => evalBin O op (eval O cpuExp cpuTanh row a) (eval O cpuExp cpuTanh row b)
  | .ite c t e => evalIf (eval O cpuExp cpuTanh row c) (eval O cpuExp cpuTanh row t) (eval O cpuExp cpuTanh row e)

/-- The one-operand arms of `row_iv`. -/
def ivUn (O : Ops) (ivExp ivTanh : W → W) (u : W) : UnOp → RowIv → RowIv
  | .neg, a => unaryNan a negBody
  | .abs, a => unaryNan a (absBody O)
  | .square, a => unaryNan a (squareBody O)
  | .exp, a => unaryNan a (expGuarded O ivExp u)
  | .tanh, a => unaryNan a (tanhBody O ivTanh u)
  | .logistic, a => unaryNan a (logisticBody O ivExp u)
  | .gauss, a => unaryNan a (gaussBody O ivExp u)

/-- The two-operand arms of `row_iv`. -/
def ivBin (O : Ops) : BinOp → RowIv → RowIv → RowIv
  | .add, a, b => addIv O a b
  | .sub, a, b => subIv O a b
  | .mul, a, b => mulIv O a b
  | .div, a, b => divIv O a b
  | .min, a, b => minMaxIv O a b true
  | .max, a, b => minMaxIv O a b false
  | .greater, a, b => greaterIv a b

/-- The interval and NaN state of a tree at one row, by recursion on the tree. -/
def ivOfTree (O : Ops) (ivExp ivTanh : W → W) (u : W) (row : Nat → W) : Tree → RowIv
  | .const v => point v
  | .input i => point (row i)
  | .un op k => ivUn O ivExp ivTanh u op (ivOfTree O ivExp ivTanh u row k)
  | .bin op a b => ivBin O op (ivOfTree O ivExp ivTanh u row a) (ivOfTree O ivExp ivTanh u row b)
  | .ite c t e => selectIv O (ivOfTree O ivExp ivTanh u row c) (ivOfTree O ivExp ivTanh u row t)
      (ivOfTree O ivExp ivTanh u row e)

/-- Soundness of one row for every widening `u >= 0` the libm hypotheses hold for: the interval of a tree contains
the value the CPU evaluator gives, NaN state included, and its endpoints are never NaN. -/
theorem ivOfTree_sound (O : Ops) (L : ArithLaws O) (ivExp cpuExp ivTanh cpuTanh : W → W) (u : W)
    (hu : 0 ≤ u.toInt) (Pe : LibmPair ivExp cpuExp u.toInt) (Pt : LibmPair ivTanh cpuTanh u.toInt)
    (Re : ExpRange cpuExp) (Rt : TanhRange cpuTanh) (row : Nat → W) (t : Tree) :
    Contains (ivOfTree O ivExp ivTanh u row t) (eval O cpuExp cpuTanh row t) ∧
      WF (ivOfTree O ivExp ivTanh u row t) := by
  induction t with
  | const v => exact point_sound v
  | input i => exact point_sound (row i)
  | un op k ih =>
    cases op with
    | neg => exact neg_sound _ _ ih.2 ih.1
    | abs => exact abs_sound O L _ _ ih.2 ih.1
    | square => exact square_sound O L _ _ ih.2 ih.1
    | exp => exact exp_sound O L ivExp cpuExp u hu Pe Re _ _ ih.2 ih.1
    | tanh => exact tanh_sound O L ivTanh cpuTanh u hu Pt Rt _ _ ih.2 ih.1
    | logistic => exact logistic_sound O L ivExp cpuExp u hu Pe Re _ _ ih.2 ih.1
    | gauss => exact gauss_sound O L ivExp cpuExp u hu Pe Re _ _ ih.2 ih.1
  | bin op a b iha ihb =>
    cases op with
    | add => exact add_sound O L _ _ _ _ iha.2 ihb.2 iha.1 ihb.1
    | sub => exact sub_sound O L _ _ _ _ iha.2 ihb.2 iha.1 ihb.1
    | mul => exact mul_sound O L _ _ _ _ iha.2 ihb.2 iha.1 ihb.1
    | div => exact div_sound O L _ _ _ _ iha.2 ihb.2 iha.1 ihb.1
    | min => exact minMax_sound O L _ _ _ _ true iha.2 ihb.2 iha.1 ihb.1
    | max => exact minMax_sound O L _ _ _ _ false iha.2 ihb.2 iha.1 ihb.1
    | greater => exact greater_sound _ _ _ _ iha.2 ihb.2 iha.1 ihb.1
  | ite c t e ihc iht ihe => exact select_sound O L _ _ _ _ _ _ ihc.2 iht.2 ihe.2 ihc.1 iht.1 ihe.1

/-- The device check: endpoints from the device libm, value from the CPU libm, widening `CHECK_ULPS`. -/
theorem device_sound (O : Ops) (L : ArithLaws O) (devExp cpuExp devTanh cpuTanh : W → W)
    (Pe : LibmPair devExp cpuExp 64) (Pt : LibmPair devTanh cpuTanh 64)
    (Re : ExpRange cpuExp) (Rt : TanhRange cpuTanh) (row : Nat → W) (t : Tree) :
    Contains (ivOfTree O devExp devTanh CHECK_ULPS row t) (eval O cpuExp cpuTanh row t) ∧
      WF (ivOfTree O devExp devTanh CHECK_ULPS row t) :=
  ivOfTree_sound O L devExp cpuExp devTanh cpuTanh CHECK_ULPS (by decide)
    (by rw [CHECK_ULPS_toInt]; exact Pe) (by rw [CHECK_ULPS_toInt]; exact Pt) Re Rt row t

/-- The host mirror: one libm on both sides. -/
theorem mirror_sound (O : Ops) (L : ArithLaws O) (cpuExp cpuTanh : W → W)
    (Pe : LibmPair cpuExp cpuExp 64) (Pt : LibmPair cpuTanh cpuTanh 64)
    (Re : ExpRange cpuExp) (Rt : TanhRange cpuTanh) (row : Nat → W) (t : Tree) :
    Contains (ivOfTree O cpuExp cpuTanh CHECK_ULPS row t) (eval O cpuExp cpuTanh row t) ∧
      WF (ivOfTree O cpuExp cpuTanh CHECK_ULPS row t) :=
  device_sound O L cpuExp cpuExp cpuTanh cpuTanh Pe Pt Re Rt row t

end Rcsr.FlatBound.Interval
