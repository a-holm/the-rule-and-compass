import RcsrCore
open Rcsr Rcsr.Prim

def hexVal (c : Char) : Option Nat :=
  if '0' ≤ c ∧ c ≤ '9' then some (c.toNat - '0'.toNat)
  else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10) else none

def parseWord (s : String) : Option W :=
  if s.length != 16 then none else
    s.foldl (fun acc c => do let a ← acc; let d ← hexVal c; pure (a * 16 + d)) (some 0) |>.map (BitVec.ofNat 64)

def ordCode : Ordering → W
  | .lt => 0 | .eq => 1 | .gt => 2

/-- A field of a vector line: a word (`w`) or a list of words (`[w]`). -/
inductive Field where
  | w (x : W)
  | l (xs : List W)
deriving BEq

def Field.text : Field → String
  | .w x => x.toHex
  | .l xs => "[" ++ String.join (xs.map (fun x => " " ++ x.toHex)) ++ " ]"

/-- The field kinds of one side of a signature: `false` for `w`, `true` for `[w]`. -/
def parseKinds (s : String) : Option (List Bool) :=
  (s.splitOn ",").mapM (fun k => if k == "w" then some false else if k == "[w]" then some true else none)

/-- The tokens of a line as fields of the given kinds. A list field is `[`, words, `]`. -/
def parseFields : List Bool → List String → Option (List Field)
  | [], [] => some []
  | [], _ :: _ => none
  | false :: ks, t :: ts => do
    let x ← parseWord t
    let r ← parseFields ks ts
    pure (Field.w x :: r)
  | true :: ks, "[" :: ts =>
    match ts.span (· != "]") with
    | (ws, _ :: rest) => do
      let xs ← ws.mapM parseWord
      let r ← parseFields ks rest
      pure (Field.l xs :: r)
    | (_, []) => none
  | _, _ => none

/-! Replay of the interval rules: the model `Ops` instantiated on the native binary64 operations. -/

open Rcsr.FlatBound.Interval in
def nat2 (f : Float → Float → Float) (a b : W) : W :=
  (f (Float.ofBits ⟨a⟩) (Float.ofBits ⟨b⟩)).toBits.toBitVec

/-- `f64::min` and `f64::max`: a NaN operand is ignored. -/
def natMin (a b : Float) : Float := if a.isNaN then b else if b.isNaN then a else if b < a then b else a
def natMax (a b : Float) : Float := if a.isNaN then b else if b.isNaN then a else if a < b then b else a

open Rcsr.FlatBound.Interval in
def nativeOps : Ops :=
  ⟨nat2 (· + ·), nat2 (· - ·), nat2 (· * ·), nat2 (· / ·), nat2 natMin, nat2 natMax⟩

open Rcsr.FlatBound.Interval in
def stOf (w : W) : NanSt := if w = 0 then .no else if w = 1 then .maybe else .certain

open Rcsr.FlatBound.Interval in
def stCode : NanSt → W
  | .no => 0 | .maybe => 1 | .certain => 2

/-- Zero of either sign prints as `+0.0`; the generator does the same. -/
def normZero (w : W) : W := if key w = 0 then 0 else w

/-- `CHECK_ULPS`. -/
def checkUlps : W := 64#64

open Rcsr.FlatBound.Interval in
/-- One rule at the device widening. Fields: opcode, three operand rows (lo, hi, state), the two libm values the
rule reads at its first and second libm argument. -/
def runRule (x : Array W) : Array W :=
  let a : RowIv := ⟨x[1]!, x[2]!, stOf x[3]!⟩
  let b : RowIv := ⟨x[4]!, x[5]!, stOf x[6]!⟩
  let c : RowIv := ⟨x[7]!, x[8]!, stOf x[9]!⟩
  let O := nativeOps
  let u := checkUlps
  let lib (first : W) : W → W := fun v => if v = first then x[10]! else x[11]!
  let r : RowIv :=
    match x[0]!.toNat with
    | 2 => addIv O a b
    | 3 => subIv O a b
    | 4 => mulIv O a b
    | 5 => divIv O a b
    | 9 => unaryNan a (expGuarded O (lib a.lo) u)
    | 12 => unaryNan a (absBody O)
    | 13 => unaryNan a (tanhBody O (lib a.lo) u)
    | 14 => unaryNan a (logisticBody O (lib (fneg a.hi)) u)
    | 15 => unaryNan a (squareBody O)
    | 17 => unaryNan a negBody
    | 18 => unaryNan a (gaussBody O (lib (fneg (squareIv O a.lo a.hi).2)) u)
    | 30 => minMaxIv O a b true
    | 31 => minMaxIv O a b false
    | 32 => selectIv O a b c
    | 37 => greaterIv a b
    | _ => nanRow
  #[normZero r.lo, normZero r.hi, stCode r.nan]

structure Model where
  sig : String
  run : List Field → Option (List Field)

/-- A model whose fields are all words. -/
def words (sig : String) (f : Array W → Array W) : Model :=
  ⟨sig, fun fs => do
    let ws ← fs.mapM (fun | .w x => some x | .l _ => none)
    pure ((f ws.toArray).toList.map Field.w)⟩

def int (x : W) : Int := x.toInt
def word (i : Int) : W := BitVec.ofInt 64 i
def bit (b : Bool) : W := if b then 1#64 else 0#64
def flag (x : W) : Bool := x != 0#64

/-- A flat list `start end start end ...` as intervals. -/
def ivs : List W → Option (List Intervals.Iv)
  | [] => some []
  | [_] => none
  | a :: b :: rest => do let r ← ivs rest; pure ((int a, int b) :: r)

def unIvs (v : List Intervals.Iv) : Field := .l (v.flatMap (fun p => [word p.1, word p.2]))

def roleCode : Option Intervals.Role → W
  | none => 0#64 | some .train => 1#64 | some .validation => 2#64 | some .test => 3#64

def roleOf (x : W) : Intervals.Role :=
  if x == 1#64 then .train else if x == 2#64 then .validation else .test

def boxes (a : Lockbox.Box) (has : W) (b : Lockbox.Box) : List Lockbox.Box :=
  if flag has then [a, b] else [a]

def nanSt (x : W) : FlatBound.Rows.NanSt :=
  if x == 0 then .no else if x == 1 then .maybe else .certain

def classCode : FlatBound.Rows.RowClass → W
  | .nonfinite => 0 | .enter => 1 | .stay => 2 | .neither => 3 | .undecided => 4

def stateCode : FlatBound.Rows.SlotState → W
  | .inf => 0 | .settled => 1 | .unsettled => 2

def planeOut (p : FlatBound.Planes.Plane) : Field := .l (p.toList.map (·.setWidth 64))
def natList (xs : List Nat) : Field := .l (xs.map (BitVec.ofNat 64))

/-- Entry `k`; 0 past the end. `bookModel` turns each list field into an array once, before any row is read. -/
def at0 (a : Array W) (k : Nat) : W := a.getD k 0

def bookOf (thr band mh blocks : W) (excess flags blockOf : Array W) : Trading.Book W W :=
  { n := excess.size, excess := at0 excess, flags := fun k => (at0 flags k).toNat,
    blockOf := fun k => (at0 blockOf k).toNat, blocks := blocks.toNat,
    threshold := thr, band := band, minHold := mh.toNat }

def totalsOut (ts : List (Trading.Totals W)) : List Field :=
  [.l (ts.map (·.gross)), natList (ts.map (·.flips)), natList (ts.map (·.exits)), natList (ts.map (·.longRows)),
    .l (ts.map (fun t => bit t.nonfinite))]

def gOps : Trading.GOps W := ⟨0, F64.add⟩
def bookSig : String := "w,w,w,w,w,[w],[w],[w],[w]->[w],[w],[w],[w],[w]"

/-- A book model: `run book band per_block prediction` returns the totals of the Rust function. Fields:
threshold, band, min_hold, per_block, blocks, then the lists excess, flags, block_of and the prediction. -/
def bookModel (run : Trading.Book W W → W → Bool → (Nat → W) → List (Trading.Totals W)) : Model :=
  ⟨bookSig, fun
    | [.w thr, .w band, .w mh, .w pb, .w blocks, .l ex, .l fl, .l bo, .l pred] =>
      let (ex, fl, bo, pred) := (ex.toArray, fl.toArray, bo.toArray, pred.toArray)
      some (totalsOut (run (bookOf thr band mh blocks ex fl bo) band (flag pb) (at0 pred)))
    | _ => none⟩

/-- The registry: one line per model. `sig` is the text after `sig=` in the vector header. -/
def model (name : String) : Option Model :=
  match name with
  | "cmp_error" => some (words "w,w->w" fun a => #[ordCode (ErrorOrder.cmpError a[0]! a[1]!)])
  | "f64_add" => some (words "w,w->w" fun a => #[F64.add a[0]! a[1]!])
  | "f64_sub" => some (words "w,w->w" fun a => #[F64.sub a[0]! a[1]!])
  | "band_next" => some (words "w,w,w,w,w,w->w,w" fun a =>
      let s := TradingGpu.next TradingGpu.bitsArith ⟨a[0]!, a[1]!, a[2]!.toNat⟩ ⟨a[3]! != 0, a[4]!.toNat⟩ a[5]!
      #[if s.long then 1 else 0, BitVec.ofNat 64 s.held])
  | "ulps_step" => some (words "w,w->w" fun a => #[FlatBound.Rows.ulpsStep a[0]! a[1]!])
  | "thresholds_new" => some (words "w,w->w,w,w" fun a =>
      match FlatBound.Rows.thresholdsNew TradingGpu.bitsArith 0 a[0]! a[1]! with
      | some t => #[1, t.enter, t.stay]
      | none => #[0, 0, 0])
  | "classify" => some (words "w,w,w,w,w->w" fun a =>
      #[classCode (FlatBound.Rows.classify ⟨a[0]!, a[1]!, nanSt a[2]!⟩ ⟨a[3]!, a[4]!⟩)])
  | "class_of_value" => some (words "w,w,w->w" fun a =>
      #[classCode (FlatBound.Rows.classOfValue ⟨a[1]!, a[2]!⟩ a[0]!)])
  | "row_rule" => some (words "w,w,w,w,w,w,w,w,w,w,w,w->w,w,w" runRule)
  | "intervals_reaches" => some ⟨"w,w,w,w,w->w", fun
      | [.w s, .w e, .w t, .w p, .w m] =>
        some [.w (bit (decide (Intervals.reaches (int s) (int e) (int t) (int p) (int m))))]
      | _ => none⟩
  | "intervals_interval_reaches" => some ⟨"w,w,w,w,w,w->w", fun
      | [.w s, .w e, .w a, .w b, .w p, .w m] =>
        some [.w (bit (decide (Intervals.intervalReaches (int s) (int e) (int a) (int b) (int p) (int m))))]
      | _ => none⟩
  | "intervals_inside" => some ⟨"[w],w->w", fun
      | [.l v, .w t] => do let v ← ivs v; pure [.w (bit (Intervals.inside v (int t)))]
      | _ => none⟩
  | "intervals_role" => some ⟨"[w],[w],[w],w,w,w->w", fun
      | [.l tr, .l va, .l te, .w p, .w m, .w t] => do
        let sp := Intervals.Split.new (← ivs tr) (← ivs va) (← ivs te) (int p) (int m)
        pure [.w (roleCode (Intervals.role Intervals.inside sp (int t)))]
      | _ => none⟩
  | "intervals_effective" => some ⟨"[w],[w],[w],w,w,w->[w]", fun
      | [.l tr, .l va, .l te, .w p, .w m, .w r] => do
        let sp := Intervals.Split.new (← ivs tr) (← ivs va) (← ivs te) (int p) (int m)
        pure [unIvs (Intervals.effective sp (roleOf r))]
      | _ => none⟩
  | "intervals_window_in_sample" => some ⟨"[w],w,w,w,w->w", fun
      | [.l kept, .w s, .w e, .w p, .w m] => do
        pure [.w (bit (Intervals.windowInSample (← ivs kept) (int s) (int e) (int p) (int m)))]
      | _ => none⟩
  | "lockbox_box" => some ⟨"w,w,w,w,w,w,w->w,w,w,w", fun
      | [.w s, .w e, .w t, .w p, .w m, .w ws, .w we] =>
        let l : Lockbox.Box := ⟨int s, int e⟩
        some [.w (bit (decide (l.reaches (int t) (int p) (int m)))), .w (word (l.firstReaching (int p))),
          .w (bit (l.contains (int t))), .w (bit (l.check (int ws) (int we)))]
      | _ => none⟩
  | "lockbox_guard" => some ⟨"w,w,w,w,w,w,w,w,w,[w]->w,w", fun
      | [.w s, .w e, .w has, .w s2, .w e2, .w allow, .w ro, .w ws, .w we, .l ts] =>
        let g : Lockbox.Guard := ⟨boxes ⟨int s, int e⟩ has ⟨int s2, int e2⟩, flag allow, flag ro⟩
        some [.w (bit (g.check (int ws) (int we))), .w (bit (g.checkTimes (ts.map int)))]
      | _ => none⟩
  | "lockbox_declared" => some ⟨"w,w,w,w,w,w,w,[w]->w", fun
      | [.w s, .w e, .w has, .w s2, .w e2, .w m, .w p, .l ts] =>
        let d : Lockbox.Declared := ⟨⟨int s, int e⟩, if flag has then some ⟨int s2, int e2⟩ else none, int m⟩
        some [.w (bit (d.checkTimes (ts.map int) (int p)))]
      | _ => none⟩
  | "cpcv_hole" => some ⟨"w,w,w,w->w,w", fun
      | [.w s, .w e, .w m, .w p] =>
        let h := Cpcv.hole ⟨int s, int e, int m⟩ (int p)
        some [.w (word h.1), .w (word h.2)]
      | _ => none⟩
  | "cpcv_usable" => some ⟨"w,w,[w]->[w]", fun
      | [.w s, .w e, .l holes] => do pure [unIvs (Cpcv.usable (int s) (int e) (← ivs holes))]
      | _ => none⟩
  | "cpcv_slice" => some ⟨"[w],w,w->[w]", fun
      | [.l pieces, .w lo, .w hi] => do pure [unIvs (Cpcv.slice (← ivs pieces) (int lo) (int hi))]
      | _ => none⟩
  | "settle_slot" => some ⟨"w,w,w,[w],[w],[w],[w]->w,[w],[w],[w],w", fun
      | [.w n, .w e, .w s, .l lo, .l hi, .l nan, .l val] =>
        let (lo, hi, nan, val) := (lo.toArray, hi.toArray, nan.toArray, val.toArray)
        let t : TradingGpu.Thr W := ⟨e, s⟩
        let cls := fun r => FlatBound.Rows.classify ⟨lo.getD r 0, hi.getD r 0, nanSt (nan.getD r 0)⟩ t
        let cov := fun r => FlatBound.Rows.classOfValue t (val.getD r 0)
        let o := FlatBound.Rows.settleSlot 4096 n.toNat cls cov
        some [.w (stateCode o.state), planeOut o.enter, planeOut o.stay, natList o.undecided,
          .w (BitVec.ofNat 64 o.patchedNonfinite)]
      | _ => none⟩
  | "book_totals" => some (bookModel fun bk _ _ p => [Trading.totals TradingGpu.bitsArith gOps 0 bk p])
  | "book_block_totals" => some (bookModel fun bk _ _ p => Trading.blockTotals TradingGpu.bitsArith gOps 0 bk p)
  | "book_band_pass" => some (bookModel fun bk band pb p => Trading.bandPass TradingGpu.bitsArith gOps bk band pb p)
  | _ => none

def checkFile (path : String) : IO Bool := do
  let lines ← IO.FS.lines path
  if lines.size < 2 then IO.eprintln s!"{path}: too short"; return false
  let head := lines[0]!.splitOn " "
  if head.length != 4 || head[0]! != "rcsr-vec" || head[1]! != "1" then
    IO.eprintln s!"{path}: bad header"; return false
  let some m := model head[2]! | IO.eprintln s!"{path}: unknown model {head[2]!}"; return false
  if head[3]! != s!"sig={m.sig}" then
    IO.eprintln s!"{path}: signature differs from the model, want sig={m.sig}"; return false
  let sides := m.sig.splitOn "->"
  let some kin := parseKinds sides[0]! | IO.eprintln s!"{path}: bad signature in the registry"; return false
  let some kout := parseKinds sides[1]! | IO.eprintln s!"{path}: bad signature in the registry"; return false
  let n := lines.size - 2
  if lines[lines.size - 1]! != s!"end {n}" then IO.eprintln s!"{path}: missing or wrong end line"; return false
  let mut bad := 0
  for i in [1:lines.size - 1] do
    let some fs := parseFields (kin ++ kout) (lines[i]!.splitOn " ")
      | IO.eprintln s!"{path}:{i+1}: malformed"; return false
    let some got := m.run (fs.take kin.length)
      | IO.eprintln s!"{path}:{i+1}: malformed"; return false
    if got != fs.drop kin.length then
      bad := bad + 1
      if bad ≤ 5 then IO.eprintln s!"{path}:{i+1}: model gives {got.map Field.text}, file {lines[i]!}"
  IO.println s!"{head[2]!}: {n} vectors, {bad} mismatches"
  return bad == 0

def main (args : List String) : IO UInt32 := do
  if args.isEmpty then IO.eprintln "usage: rcsr_model_check <file.vec>..."; return 2
  let mut ok := true
  for a in args do
    if !(← checkFile a) then ok := false
  return if ok then 0 else 1
