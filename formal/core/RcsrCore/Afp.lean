import RcsrCore.Pareto.Order

/-!
Model of `dominates` and `fronts` in `rcsr-engine/src/afp.rs` (age-fitness Pareto, non-dominated sorting).

A point is three `f64` bit patterns compared with `total_cmp`. The precondition of the caller is outside the model:
`afp_points` (`rcsr-engine/src/search.rs`) maps a NaN error to `+inf` before any `total_cmp`.

Limits: the counter loop is modelled on lists with a fuel argument equal to the number of points. A counter that
would go below zero makes the model return `none`. `crowding`, `survivors` and `tournament` are not modelled.
The tie to the Rust code is the vector check.
-/

namespace Rcsr.Afp
open Rcsr.Prim Rcsr.Pareto

/-- An objective vector: error, complexity, age. -/
structure Point where
  e : W
  c : W
  a : W
deriving DecidableEq, Repr

/-- `x.total_cmp(&y) == Less`. -/
def totalLt (x y : W) : Bool := totalLe x y && !totalLe y x

/-- `dominates(a, ia, b, ib)`: no objective `Greater`, and one `Less` or the lower index. -/
def dom (a : Point) (ia : Nat) (b : Point) (ib : Nat) : Bool :=
  totalLe a.e b.e && totalLe a.c b.c && totalLe a.a b.a &&
    (totalLt a.e b.e || totalLt a.c b.c || totalLt a.a b.a || decide (ia < ib))

/-- `dominates` on the integer keys of `total_cmp`. -/
def Dom (a : Point) (ia : Nat) (b : Point) (ib : Nat) : Prop :=
  (totalKey a.e ≤ totalKey b.e ∧ totalKey a.c ≤ totalKey b.c ∧ totalKey a.a ≤ totalKey b.a) ∧
    ((totalKey a.e < totalKey b.e ∨ totalKey a.c < totalKey b.c ∨ totalKey a.a < totalKey b.a) ∨ ia < ib)

theorem totalLt_iff_key (x y : W) : totalLt x y = true ↔ totalKey x < totalKey y := by
  simp only [totalLt, Bool.and_eq_true, Bool.not_eq_true', totalLe_iff_key]
  have := totalLe_iff_key y x
  cases h : totalLe y x <;> simp_all <;> omega

theorem dom_iff (a : Point) (ia : Nat) (b : Point) (ib : Nat) : dom a ia b ib = true ↔ Dom a ia b ib := by
  simp only [dom, Dom, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, totalLe_iff_key, totalLt_iff_key]
  constructor
  · rintro ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩; exact ⟨⟨h1, h2, h3⟩, by omega⟩
  · rintro ⟨⟨h1, h2, h3⟩, h4⟩; exact ⟨⟨⟨h1, h2⟩, h3⟩, by omega⟩

/-- The relation is a strict partial order on indexed points. -/
theorem Dom_irrefl (a : Point) (i : Nat) : ¬ Dom a i a i := by
  rintro ⟨_, h⟩; omega

theorem Dom_trans {a b c : Point} {i j l : Nat} (h1 : Dom a i b j) (h2 : Dom b j c l) : Dom a i c l := by
  obtain ⟨⟨h11, h12, h13⟩, h14⟩ := h1
  obtain ⟨⟨h21, h22, h23⟩, h24⟩ := h2
  exact ⟨⟨by omega, by omega, by omega⟩, by omega⟩

theorem Dom_asymm {a b : Point} {i j : Nat} (h1 : Dom a i b j) : ¬ Dom b j a i :=
  fun h2 => Dom_irrefl a i (Dom_trans h1 h2)

/-- Two different indices are always comparable when the points are equal: the lower index dominates. -/
theorem Dom_equal_points (a : Point) (i j : Nat) (h : i < j) : Dom a i a j :=
  ⟨⟨Int.le_refl _, Int.le_refl _, Int.le_refl _⟩, Or.inr h⟩

/-- The edge `i -> j` that the pair loop records. For `i < j` the loop tests `dominates(i, j)` first and
`dominates(j, i)` only when the first test fails. -/
def edge (p : List Point) (i j : Nat) : Bool :=
  let pi := p.getD i ⟨0, 0, 0⟩
  let pj := p.getD j ⟨0, 0, 0⟩
  if i < j then dom pi i pj j
  else if j < i then !dom pj j pi i && dom pi i pj j
  else false

/-- `dominating[i]`: the indices `i` dominates, in rising order. -/
def dominating (p : List Point) (i : Nat) : List Nat := (List.range p.length).filter (fun j => edge p i j)
/-- `dominated_by[j]` after the pair loop: the number of indices that dominate `j`. -/
def dominatedBy (p : List Point) (j : Nat) : Nat := ((List.range p.length).filter (fun i => edge p i j)).length

/-- The `else if` of the pair loop loses nothing: the recorded edge is `dominates`. -/
theorem edge_iff (p : List Point) (i j : Nat) (hij : i ≠ j) :
    edge p i j = dom (p.getD i ⟨0, 0, 0⟩) i (p.getD j ⟨0, 0, 0⟩) j := by
  unfold edge
  simp only
  by_cases h1 : i < j
  · simp [h1]
  · have h2 : j < i := by omega
    simp only [h1, h2, ↓reduceIte]
    cases hd : dom (p.getD i ⟨0, 0, 0⟩) i (p.getD j ⟨0, 0, 0⟩) j
    · simp
    · have hf : dom (p.getD j ⟨0, 0, 0⟩) j (p.getD i ⟨0, 0, 0⟩) i = false := by
        cases h : dom (p.getD j ⟨0, 0, 0⟩) j (p.getD i ⟨0, 0, 0⟩) i
        · rfl
        · exact absurd ((dom_iff _ _ _ _).mp h) (Dom_asymm ((dom_iff _ _ _ _).mp hd))
      rw [hf]; rfl

/-- `sort_unstable` on indices: insertion into a rising list. -/
def insNat (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: t => if x ≤ y then x :: y :: t else y :: insNat x t
def sortNat (xs : List Nat) : List Nat := xs.foldr insNat []

/-- One decrement `dominated_by[j] -= 1`; `none` when the counter is already zero. Returns the counters and whether
the counter reached zero. -/
def dec (cnt : List Nat) (j : Nat) : Option (List Nat × Bool) :=
  match cnt[j]? with
  | some (n + 1) => some (cnt.set j n, n == 0)
  | _ => none

/-- The inner loops of one round: for `i` in `current`, for `j` in `dominating[i]`. -/
def round (p : List Point) (cnt : List Nat) (cur : List Nat) : Option (List Nat × List Nat) :=
  cur.foldlM (fun (st : List Nat × List Nat) i =>
    (dominating p i).foldlM (fun (st : List Nat × List Nat) j => do
      let (c, z) ← dec st.1 j
      pure (c, if z then st.2 ++ [j] else st.2)) st) (cnt, [])

/-- The `while` loop: at most `fuel` rounds. -/
def peel (p : List Point) : Nat → List Nat → List Nat → Option (List (List Nat))
  | 0, _, cur => if cur.isEmpty then some [] else none
  | fuel + 1, cnt, cur =>
    if cur.isEmpty then some []
    else do
      let (c, next) ← round p cnt cur
      let rest ← peel p fuel c (sortNat next)
      pure (cur :: rest)

/-- `fronts(points)`. `none` stands for a counter underflow or a loop that outlives the fuel. -/
def fronts (p : List Point) : Option (List (List Nat)) :=
  let cnt := (List.range p.length).map (dominatedBy p)
  peel p p.length cnt ((List.range p.length).filter (fun i => dominatedBy p i == 0))

/-- The specification of the front number: one plus the largest front number of a dominator. -/
def rank (p : List Point) : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, i =>
    ((List.range p.length).filter (fun j => edge p j i)).foldl (fun m j => max m (rank p fuel j + 1)) 0

/-- Three points: the first dominates the second by error and the third by index; the third dominates the second. -/
example : fronts [⟨0, 0, 0⟩, ⟨1, 0, 0⟩, ⟨0, 0, 0⟩] = some [[0], [2], [1]] := by decide
example : fronts [] = some [] := by decide
example : (List.range 3).map (rank [⟨0, 0, 0⟩, ⟨1, 0, 0⟩, ⟨0, 0, 0⟩] 3) = [0, 2, 1] := by decide

end Rcsr.Afp
