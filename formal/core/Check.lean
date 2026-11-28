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
