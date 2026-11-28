import RcsrCore.FlatBound.Interval.Laws

/-!
Lean copy of the interval rules of `rcsr-engine/src/flat_bound/rows.rs`, one definition per Rust function, in the
branch order of the Rust text. The rules take the operations `O`, the endpoint libm function (`ivExp`, `ivTanh`:
the device libm on the device, the host libm in the mirror) and the widening `u` (`CHECK_ULPS`) as parameters.

Limits: every definition restates a Rust function by hand. The ties are the span hashes and the rule vectors. The
CUDA copy in `rcsr-engine/src/cuda/check_rows.h` is line by line the same and has only a mirror hash.
-/

namespace Rcsr.FlatBound.Interval
open Rcsr.Prim Rcsr.FlatBound.Rows

/-- `NAN_ROW`. -/
def nanRow : RowIv := ⟨NINF, PINF, .certain⟩

/-- `point`. -/
def point (v : W) : RowIv := if isNaN v then nanRow else ⟨v, v, .no⟩

/-- `is_point`. -/
def isPoint (a : RowIv) : Bool := feq a.lo a.hi

/-- `dn` with the widening `u`. -/
def dn (u v : W) : W := ulpsStep v (-u)
/-- `up` with the widening `u`. -/
def up (u v : W) : W := ulpsStep v u

/-- `u8::max` on the NaN states (`no < maybe < certain`). -/
def nmax : NanSt → NanSt → NanSt
  | .certain, _ => .certain
  | _, .certain => .certain
  | .maybe, _ => .maybe
  | _, .maybe => .maybe
  | .no, .no => .no

/-- `join_nan`. Equal to `nmax`; kept apart because the Rust text has two forms. -/
def joinNan (a b : NanSt) : NanSt := if a = .certain ∨ b = .certain then .certain else nmax a b

/-- `has_inf`. -/
def hasInf (a : RowIv) : Bool := feq a.lo NINF || feq a.hi PINF

/-- `contains_zero`. -/
def containsZero (a : RowIv) : Bool := fle a.lo ZERO && fle ZERO a.hi

/-- `clean`, lower half. -/
def cleanLo (x : W) : W := if isNaN x then NINF else x
/-- `clean`, upper half. -/
def cleanHi (x : W) : W := if isNaN x then PINF else x

/-- `finish_nan`. -/
def finishNan (out a b : RowIv) (possible : Bool) : RowIv :=
  if joinNan a.nan b.nan = .certain then nanRow
  else if possible then (if isPoint a && isPoint b then nanRow else ⟨NINF, PINF, .maybe⟩)
  else { out with nan := joinNan a.nan b.nan }

/-- `add`. -/
def addIv (O : Ops) (a b : RowIv) : RowIv :=
  let lo := cleanLo (O.add a.lo b.lo)
  let hi := cleanHi (O.add a.hi b.hi)
  let possible := (feq a.hi PINF && feq b.lo NINF) || (feq a.lo NINF && feq b.hi PINF)
  finishNan ⟨lo, hi, .no⟩ a b possible

/-- `sub`. -/
def subIv (O : Ops) (a b : RowIv) : RowIv :=
  let lo := cleanLo (O.sub a.lo b.hi)
  let hi := cleanHi (O.sub a.hi b.lo)
  let possible := (feq a.hi PINF && feq b.hi PINF) || (feq a.lo NINF && feq b.lo NINF)
  finishNan ⟨lo, hi, .no⟩ a b possible

/-- `corners`: the hull of the four corner values, or the full line when a corner is NaN. -/
def corners (O : Ops) (a b : RowIv) (f : W → W → W) : W × W :=
  let c0 := f a.lo b.lo
  let c1 := f a.lo b.hi
  let c2 := f a.hi b.lo
  let c3 := f a.hi b.hi
  if isNaN c0 || isNaN c1 || isNaN c2 || isNaN c3 then (NINF, PINF)
  else (O.min (O.min (O.min (O.min PINF c0) c1) c2) c3, O.max (O.max (O.max (O.max NINF c0) c1) c2) c3)

/-- `mul`. -/
def mulIv (O : Ops) (a b : RowIv) : RowIv :=
  let possible := (containsZero a && hasInf b) || (containsZero b && hasInf a)
  let c := corners O a b O.mul
  finishNan ⟨c.1, c.2, .no⟩ a b possible

/-- One divisor part of `div`: the corner hull joins the bounds, and `inf / inf` joins the NaN flag. -/
def divStep (O : Ops) (a part : RowIv) (s : W × W × Bool) : W × W × Bool :=
  let c := corners O a part O.div
  (O.min s.1 c.1, O.max s.2.1 c.2, s.2.2 || (hasInf a && hasInf part))

/-- `zone` of `div`: the divisor box reaches into the guard. -/
def divZone (b : RowIv) : Bool := flt b.lo GUARD && flt NEG_GUARD b.hi

/-- `(lo, hi, nan_possible)` of `div` after the block `if b.lo <= -GUARD`. -/
def divS1 (O : Ops) (a b : RowIv) : W × W × Bool :=
  if fle b.lo NEG_GUARD then divStep O a ⟨b.lo, O.min b.hi NEG_GUARD, .no⟩ (PINF, NINF, divZone b)
  else (PINF, NINF, divZone b)

/-- `(lo, hi, nan_possible)` of `div` after the block `if b.hi >= GUARD`. -/
def divS2 (O : Ops) (a b : RowIv) : W × W × Bool :=
  if fle GUARD b.hi then divStep O a ⟨O.max b.lo GUARD, b.hi, .no⟩ (divS1 O a b) else divS1 O a b

/-- `div`, with the guard of the evaluator at `1e-12`. -/
def divIv (O : Ops) (a b : RowIv) : RowIv :=
  let inherited := joinNan a.nan b.nan
  if inherited = .certain then nanRow
  else if flt NEG_GUARD b.lo && flt b.hi GUARD then nanRow
  else
    let s := divS2 O a b
    if isPoint a && isPoint b && s.2.2 && !divZone b then nanRow
    else ⟨s.1, s.2.1, if s.2.2 then nmax .maybe inherited else inherited⟩

/-- `square_iv`. -/
def squareIv (O : Ops) (lo hi : W) : W × W :=
  if fle ZERO lo then (O.mul lo lo, O.mul hi hi)
  else if fle hi ZERO then (O.mul hi hi, O.mul lo lo)
  else (ZERO, O.max (O.mul lo lo) (O.mul hi hi))

/-- `unary_nan`. -/
def unaryNan (a : RowIv) (f : RowIv → RowIv) : RowIv :=
  if a.nan = .certain then nanRow else { f a with nan := a.nan }

/-- The `CK_NEG` arm of `row_iv`, inside `unary_nan`. -/
def negBody (a : RowIv) : RowIv := ⟨fneg a.hi, fneg a.lo, .no⟩

/-- The `CK_ABS` arm of `row_iv`, inside `unary_nan`. -/
def absBody (O : Ops) (a : RowIv) : RowIv :=
  if fle ZERO a.lo then a
  else if fle a.hi ZERO then ⟨fneg a.hi, fneg a.lo, .no⟩
  else ⟨ZERO, O.max (fneg a.lo) a.hi, .no⟩

/-- The `CK_SQUARE` arm of `row_iv`, inside `unary_nan`. -/
def squareBody (O : Ops) (a : RowIv) : RowIv :=
  let s := squareIv O a.lo a.hi
  ⟨s.1, s.2, .no⟩

/-- `exp_guarded`. -/
def expGuarded (O : Ops) (ivExp : W → W) (u : W) (a : RowIv) : RowIv :=
  ⟨if flt EXP_LIMIT a.lo then PINF else O.max (dn u (ivExp a.lo)) ZERO,
   if flt EXP_LIMIT a.hi then PINF else up u (ivExp a.hi), .no⟩

/-- `exp_raw`: no argument guard. -/
def expRaw (O : Ops) (ivExp : W → W) (u : W) (lo hi : W) : W × W :=
  (O.max (dn u (ivExp lo)) ZERO, up u (ivExp hi))

/-- `tanh`. -/
def tanhBody (O : Ops) (ivTanh : W → W) (u : W) (a : RowIv) : RowIv :=
  ⟨O.max (dn u (ivTanh a.lo)) NEG_ONE, O.min (up u (ivTanh a.hi)) ONE, .no⟩

/-- `logistic`. -/
def logisticBody (O : Ops) (ivExp : W → W) (u : W) (a : RowIv) : RowIv :=
  let e := expRaw O ivExp u (fneg a.hi) (fneg a.lo)
  ⟨O.div ONE (O.add ONE e.2), O.div ONE (O.add ONE e.1), .no⟩

/-- `gauss`. -/
def gaussBody (O : Ops) (ivExp : W → W) (u : W) (a : RowIv) : RowIv :=
  let s := squareIv O a.lo a.hi
  let e := expRaw O ivExp u (fneg s.2) (fneg s.1)
  ⟨O.max e.1 ZERO, O.min e.2 ONE, .no⟩

/-- `min_max`. -/
def minMaxIv (O : Ops) (a b : RowIv) (isMin : Bool) : RowIv :=
  let inherited := joinNan a.nan b.nan
  if inherited = .certain then nanRow
  else if isMin then ⟨O.min a.lo b.lo, O.min a.hi b.hi, inherited⟩
  else ⟨O.max a.lo b.lo, O.max a.hi b.hi, inherited⟩

/-- `greater`. -/
def greaterIv (a b : RowIv) : RowIv :=
  let inherited := joinNan a.nan b.nan
  if inherited = .certain then nanRow
  else if flt b.hi a.lo then ⟨ONE, ONE, inherited⟩
  else if fle a.hi b.lo then ⟨ZERO, ZERO, inherited⟩
  else ⟨ZERO, ONE, inherited⟩

/-- `select`. -/
def selectIv (O : Ops) (c t e : RowIv) : RowIv :=
  if c.nan = .certain ∨ fle c.hi ZERO = true then e
  else if c.nan = .no ∧ flt ZERO c.lo = true then t
  else if t.nan = .certain ∧ e.nan = .certain then nanRow
  else if t.nan = .certain then { e with nan := .maybe }
  else if e.nan = .certain then { t with nan := .maybe }
  else ⟨O.min t.lo e.lo, O.max t.hi e.hi, nmax t.nan e.nan⟩

end Rcsr.FlatBound.Interval
