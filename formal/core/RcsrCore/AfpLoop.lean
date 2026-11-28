import RcsrCore.Afp

/-!
Loop proofs of `fronts` in `rcsr-engine/src/afp.rs` on the model of `RcsrCore/Afp.lean`.

The front number of index `i` is `rank p p.length i`. At the start of round `k` the counter loop keeps this invariant:
the counter of every index of rank at least `k` is the number of its dominators of rank at least `k`, and `current` is
the rising list of the indices of rank `k`. One round removes the dominators of rank `k`, so no counter goes below zero,
and the indices whose counter reaches zero are the indices of rank `k + 1`. Every rank is below the number of points,
so `p.length` rounds are enough.

Limits: the theorems are about the model of `RcsrCore/Afp.lean` (manifest model `afp_fronts`); the tie to the Rust code
is the span hash and the vector check of that model. `rank` with a fuel of `p.length` is the specification of the front
number.
-/

namespace Rcsr.Afp
open Rcsr.Prim Rcsr.Pareto

/-! ### Lists -/

theorem length_filter_mono {α : Type} (l : List α) (p q : α → Bool) (h : ∀ x ∈ l, p x = true → q x = true) :
    (l.filter p).length ≤ (l.filter q).length := by
  induction l with
  | nil => simp
  | cons a t ih =>
    have ht := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    have ha := h a (List.mem_cons_self ..)
    by_cases hp : p a = true
    · simp [hp, ha hp]; omega
    · by_cases hq : q a = true <;> simp [hp, hq] <;> omega

theorem length_filter_lt {α : Type} (l : List α) (p q : α → Bool) (h : ∀ x ∈ l, p x = true → q x = true)
    (x : α) (hx : x ∈ l) (hq : q x = true) (hp : p x = false) : (l.filter p).length < (l.filter q).length := by
  induction l with
  | nil => simp at hx
  | cons a t ih =>
    have hmono := length_filter_mono t p q (fun y hy => h y (List.mem_cons_of_mem _ hy))
    rcases List.mem_cons.1 hx with rfl | hxt
    · simp [hp, hq]; omega
    · have ht := ih (fun y hy => h y (List.mem_cons_of_mem _ hy)) hxt
      have ha := h a (List.mem_cons_self ..)
      by_cases hpa : p a = true
      · simp [hpa, ha hpa]; omega
      · by_cases hqa : q a = true <;> simp [hpa, hqa] <;> omega

theorem length_filter_split {α : Type} (l : List α) (p q : α → Bool) :
    (l.filter p).length = (l.filter (fun x => p x && q x)).length + (l.filter (fun x => p x && !q x)).length := by
  induction l with
  | nil => simp
  | cons a t ih => cases hp : p a <;> cases hq : q a <;> simp [hp, hq] <;> omega

theorem foldl_max_le (g : Nat → Nat) (l : List Nat) (a k : Nat) :
    l.foldl (fun m j => max m (g j)) a ≤ k ↔ a ≤ k ∧ ∀ j ∈ l, g j ≤ k := by
  induction l generalizing a with
  | nil => simp
  | cons x t ih => simp [ih, Nat.max_le, and_assoc]

theorem foldl_max_congr (g g' : Nat → Nat) (l : List Nat) (a : Nat) (h : ∀ j ∈ l, g j = g' j) :
    l.foldl (fun m j => max m (g j)) a = l.foldl (fun m j => max m (g' j)) a := by
  induction l generalizing a with
  | nil => rfl
  | cons x t ih =>
    simp only [List.foldl_cons]
    rw [h x (List.mem_cons_self ..)]
    exact ih _ (fun j hj => h j (List.mem_cons_of_mem _ hj))

/-! ### Sorting -/

theorem insNat_perm (x : Nat) (l : List Nat) : (insNat x l).Perm (x :: l) := by
  induction l with
  | nil => exact List.Perm.refl _
  | cons y t ih =>
    show (if x ≤ y then x :: y :: t else y :: insNat x t).Perm (x :: y :: t)
    split
    · exact List.Perm.refl _
    · exact (ih.cons y).trans (List.Perm.swap x y t)

theorem sortNat_perm (xs : List Nat) : (sortNat xs).Perm xs := by
  induction xs with
  | nil => exact List.Perm.refl _
  | cons x t ih =>
    show (insNat x (sortNat t)).Perm (x :: t)
    exact (insNat_perm x (sortNat t)).trans (ih.cons x)

theorem insNat_sorted (x : Nat) (l : List Nat) (h : l.Pairwise (· ≤ ·)) : (insNat x l).Pairwise (· ≤ ·) := by
  induction l with
  | nil => exact List.pairwise_singleton _ x
  | cons y t ih =>
    rw [List.pairwise_cons] at h
    show (if x ≤ y then x :: y :: t else y :: insNat x t).Pairwise (· ≤ ·)
    split
    · rename_i hxy
      rw [List.pairwise_cons]
      refine ⟨fun z hz => ?_, List.pairwise_cons.2 h⟩
      rcases List.mem_cons.1 hz with rfl | hz
      · exact hxy
      · exact Nat.le_trans hxy (h.1 z hz)
    · rename_i hxy
      rw [List.pairwise_cons]
      refine ⟨fun z hz => ?_, ih h.2⟩
      rcases List.mem_cons.1 ((insNat_perm x t).mem_iff.1 hz) with rfl | hz
      · omega
      · exact h.1 z hz

theorem sortNat_sorted (xs : List Nat) : (sortNat xs).Pairwise (· ≤ ·) := by
  induction xs with
  | nil => exact List.Pairwise.nil
  | cons x t ih => exact insNat_sorted x (sortNat t) ih

/-! ### Edges and counters -/

theorem edge_self (p : List Point) (i : Nat) : edge p i i = false := by
  simp [edge]

theorem edge_trans (p : List Point) {i j l : Nat} (h1 : edge p i j = true) (h2 : edge p j l = true) :
    edge p i l = true := by
  have hij : i ≠ j := by rintro rfl; rw [edge_self] at h1; cases h1
  have hjl : j ≠ l := by rintro rfl; rw [edge_self] at h2; cases h2
  rw [edge_iff p i j hij, dom_iff] at h1
  rw [edge_iff p j l hjl, dom_iff] at h2
  have h3 := Dom_trans h1 h2
  have hil : i ≠ l := by rintro rfl; exact Dom_irrefl _ _ h3
  rw [edge_iff p i l hil, dom_iff]
  exact h3

/-- The counter of `j` after the pair loop is the number of indices that dominate `j`. -/
theorem dominatedBy_spec (p : List Point) (j : Nat) :
    dominatedBy p j = ((List.range p.length).filter
      (fun i => i != j && dom (p.getD i ⟨0, 0, 0⟩) i (p.getD j ⟨0, 0, 0⟩) j)).length := by
  unfold dominatedBy
  congr 1
  apply List.filter_congr
  intro i _
  by_cases hij : i = j
  · subst hij; simp [edge_self]
  · rw [edge_iff p i j hij]; simp [hij]

theorem dominatedBy_lt_of_edge (p : List Point) {i j : Nat} (hj : j < p.length) (h : edge p j i = true) :
    dominatedBy p j < dominatedBy p i :=
  length_filter_lt (List.range p.length) (fun x => edge p x j) (fun x => edge p x i)
    (fun _ _ hx => edge_trans p hx h) j (List.mem_range.2 hj) h (edge_self p j)

theorem dominatedBy_lt_length (p : List Point) {i : Nat} (hi : i < p.length) : dominatedBy p i < p.length := by
  have h := length_filter_lt (List.range p.length) (fun x => edge p x i) (fun _ => true) (fun _ _ _ => rfl) i
    (List.mem_range.2 hi) rfl (edge_self p i)
  have hall : (List.range p.length).filter (fun _ => true) = List.range p.length := List.filter_eq_self.2 (fun _ _ => rfl)
  rw [hall, List.length_range] at h
  exact h

theorem dominatedBy_eq_zero_iff (p : List Point) (i : Nat) :
    dominatedBy p i = 0 ↔ ∀ j, j < p.length → edge p j i = false := by
  unfold dominatedBy
  rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]
  simp [List.mem_range]

/-! ### Rank -/

theorem rank_succ (p : List Point) (f i : Nat) :
    rank p (f + 1) i =
      ((List.range p.length).filter (fun j => edge p j i)).foldl (fun m j => max m (rank p f j + 1)) 0 := rfl

theorem rank_le_dominatedBy (p : List Point) : ∀ f i, rank p f i ≤ dominatedBy p i
  | 0, _ => Nat.zero_le _
  | f + 1, i => by
    rw [rank_succ, foldl_max_le]
    refine ⟨Nat.zero_le _, fun j hj => ?_⟩
    rw [List.mem_filter, List.mem_range] at hj
    have h1 := rank_le_dominatedBy p f j
    have h2 := dominatedBy_lt_of_edge p hj.1 hj.2
    omega

theorem rank_of_dominatedBy_zero (p : List Point) {i : Nat} (h : dominatedBy p i = 0) (f : Nat) : rank p f i = 0 := by
  cases f with
  | zero => rfl
  | succ f =>
    have hnil : (List.range p.length).filter (fun j => edge p j i) = [] := List.length_eq_zero_iff.1 h
    rw [rank_succ, hnil]
    rfl

/-- The rank does not depend on the fuel once the fuel reaches the number of dominators. -/
theorem rank_stable (p : List Point) (d : Nat) :
    ∀ i, dominatedBy p i ≤ d → ∀ f f', dominatedBy p i ≤ f → dominatedBy p i ≤ f' → rank p f i = rank p f' i := by
  induction d with
  | zero =>
    intro i hd f f' _ _
    rw [rank_of_dominatedBy_zero p (by omega) f, rank_of_dominatedBy_zero p (by omega) f']
  | succ d ih =>
    intro i hd f f' hf hf'
    cases f with
    | zero => rw [rank_of_dominatedBy_zero p (by omega) 0, rank_of_dominatedBy_zero p (by omega) f']
    | succ f =>
      cases f' with
      | zero => rw [rank_of_dominatedBy_zero p (by omega) (f + 1), rank_of_dominatedBy_zero p (by omega) 0]
      | succ f' =>
        rw [rank_succ, rank_succ]
        apply foldl_max_congr
        intro j hj
        rw [List.mem_filter, List.mem_range] at hj
        have hdj := dominatedBy_lt_of_edge p hj.1 hj.2
        rw [ih j (by omega) f f' (by omega) (by omega)]

theorem rank_le_iff (p : List Point) {i : Nat} (hi : i < p.length) (k : Nat) :
    rank p p.length i ≤ k ↔ ∀ j, j < p.length → edge p j i = true → rank p p.length j < k := by
  obtain ⟨m, hm⟩ : ∃ m, p.length = m + 1 := ⟨p.length - 1, by omega⟩
  have hdi := dominatedBy_lt_length p hi
  have e : rank p p.length i = rank p (m + 1) i := by rw [← hm]
  rw [e, rank_succ, foldl_max_le]
  simp only [Nat.zero_le, true_and, List.mem_filter, List.mem_range]
  constructor
  · intro h j hj he
    have h1 := h j ⟨hj, he⟩
    have hdj := dominatedBy_lt_of_edge p hj he
    rw [rank_stable p (dominatedBy p j) j (Nat.le_refl _) p.length m (by omega) (by omega)]
    omega
  · intro h j hj
    have h1 := h j hj.1 hj.2
    have hdj := dominatedBy_lt_of_edge p hj.1 hj.2
    rw [rank_stable p (dominatedBy p j) j (Nat.le_refl _) p.length m (by omega) (by omega)] at h1
    omega

theorem rank_lt_length (p : List Point) {i : Nat} (hi : i < p.length) : rank p p.length i < p.length :=
  Nat.lt_of_le_of_lt (rank_le_dominatedBy p p.length i) (dominatedBy_lt_length p hi)

theorem rank_lt_of_edge (p : List Point) {i j : Nat} (hj : j < p.length) (hi : i < p.length)
    (h : edge p j i = true) : rank p p.length j < rank p p.length i :=
  (rank_le_iff p hi _).1 (Nat.le_refl _) j hj h

theorem rank_gt (p : List Point) {i k : Nat} (hi : i < p.length) (h : k < rank p p.length i) :
    ∃ j, j < p.length ∧ edge p j i = true ∧ k ≤ rank p p.length j := by
  have hn : ¬ rank p p.length i ≤ k := by omega
  rw [rank_le_iff p hi] at hn
  exact Classical.byContradiction fun hne =>
    hn (fun j hj he => Nat.lt_of_not_le (fun hk => hne ⟨j, hj, he, hk⟩))

theorem rank_eq_zero_iff (p : List Point) {i : Nat} (hi : i < p.length) :
    rank p p.length i = 0 ↔ ∀ j, j < p.length → edge p j i = false := by
  have h := rank_le_iff p hi 0
  constructor
  · intro h0 j hj
    cases he : edge p j i
    · rfl
    · have := h.1 (by omega) j hj he
      omega
  · intro hz
    have : rank p p.length i ≤ 0 := h.2 (fun j hj he => by rw [hz j hj] at he; cases he)
    omega

/-- Ranks have no gaps: below every rank of an index there is an index of each smaller rank. -/
theorem rank_reach (p : List Point) (k : Nat) :
    ∀ m j, j < p.length → k ≤ rank p p.length j → rank p p.length j ≤ k + m →
      ∃ i, i < p.length ∧ rank p p.length i = k := by
  intro m
  induction m with
  | zero => intro j hj h1 h2; exact ⟨j, hj, by omega⟩
  | succ m ih =>
    intro j hj h1 h2
    by_cases h : rank p p.length j ≤ k + m
    · exact ih j hj h1 h
    · obtain ⟨i, hi, he, hk⟩ := rank_gt p hj (show k < rank p p.length j by omega)
      have := rank_lt_of_edge p hi hj he
      exact ih i hi hk (by omega)

/-! ### One round -/

/-- One step of the inner loop: `dominated_by[j] -= 1` and the push of `j` when the counter reaches zero. -/
def stepJ (st : List Nat × List Nat) (j : Nat) : Option (List Nat × List Nat) := do
  let (c, z) ← dec st.1 j
  pure (c, if z then st.2 ++ [j] else st.2)

theorem round_eq (p : List Point) (cnt cur : List Nat) :
    round p cnt cur = cur.foldlM (fun st i => (dominating p i).foldlM stepJ st) (cnt, []) := rfl

/-- Counter `j` of a counter list; `0` past the end. -/
def ctr (c : List Nat) (j : Nat) : Nat := c.getD j 0

theorem ctr_set (c : List Nat) (j v x : Nat) (h : j < c.length) :
    ctr (c.set j v) x = if x = j then v else ctr c x := by
  unfold ctr
  simp only [List.getD_eq_getElem?_getD, List.getElem?_set]
  by_cases hx : x = j
  · subst hx; simp [h]
  · simp [hx, Ne.symm hx]

theorem dec_eq (c : List Nat) (j : Nat) (h : j < c.length) (hv : 1 ≤ ctr c j) :
    dec c j = some (c.set j (ctr c j - 1), ctr c j - 1 == 0) := by
  have hg : c[j]? = some (ctr c j) := by
    unfold ctr
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]
    rfl
  obtain ⟨v, hv'⟩ : ∃ v, ctr c j = v + 1 := ⟨ctr c j - 1, by omega⟩
  unfold dec
  rw [hg, hv']
  simp

theorem stepJ_eq (c z : List Nat) (j : Nat) (h : j < c.length) (hv : 1 ≤ ctr c j) :
    stepJ (c, z) j = some (c.set j (ctr c j - 1), if ctr c j - 1 == 0 then z ++ [j] else z) := by
  simp [stepJ, dec_eq c j h hv]

/-- The inner loop over a list without duplicates: each listed counter drops by one. -/
theorem inner_fold (J : List Nat) (hJ : J.Nodup) (c z : List Nat) (h : ∀ j ∈ J, j < c.length ∧ 1 ≤ ctr c j) :
    ∃ c', J.foldlM stepJ (c, z) = some (c', z ++ J.filter (fun j => ctr c j == 1)) ∧ c'.length = c.length ∧
      ∀ x, ctr c' x = if x ∈ J then ctr c x - 1 else ctr c x := by
  induction J generalizing c z with
  | nil => exact ⟨c, by simp, rfl, by simp⟩
  | cons j J ih =>
    rw [List.nodup_cons] at hJ
    obtain ⟨hjJ, hJ⟩ := hJ
    obtain ⟨hjl, hjv⟩ := h j (List.mem_cons_self ..)
    have hne : ∀ x ∈ J, x ≠ j := fun x hx e => hjJ (e ▸ hx)
    have h1 : ∀ x ∈ J, x < (c.set j (ctr c j - 1)).length ∧ 1 ≤ ctr (c.set j (ctr c j - 1)) x := by
      intro x hx
      rw [List.length_set, ctr_set c j _ x hjl, ite_eq_right (hne x hx)]
      exact h x (List.mem_cons_of_mem _ hx)
    obtain ⟨c', hf, hl, hv⟩ := ih hJ (c.set j (ctr c j - 1)) (if ctr c j - 1 == 0 then z ++ [j] else z) h1
    have hfil : J.filter (fun x => ctr (c.set j (ctr c j - 1)) x == 1) = J.filter (fun x => ctr c x == 1) := by
      apply List.filter_congr
      intro x hx
      rw [ctr_set c j _ x hjl, ite_eq_right (hne x hx)]
    refine ⟨c', ?_, ?_, ?_⟩
    · rw [List.foldlM_cons, stepJ_eq c z j hjl hjv]
      simp only [Option.bind_eq_bind, Option.bind_some]
      rw [hf, hfil]
      by_cases h1 : ctr c j = 1
      · have h2 : (ctr c j - 1 == 0) = true := by rw [h1]; rfl
        have h3 : (ctr c j == 1) = true := by rw [h1]; rfl
        rw [ite_eq_left h2, List.filter_cons_of_pos (p := fun x => ctr c x == 1) h3, List.append_assoc, List.singleton_append]
      · have h2 : ¬ (ctr c j - 1 == 0) = true := by simp only [beq_iff_eq]; omega
        have h3 : ¬ (ctr c j == 1) = true := by simp only [beq_iff_eq]; omega
        rw [ite_eq_right h2, List.filter_cons_of_neg (p := fun x => ctr c x == 1) h3]
    · rw [hl, List.length_set]
    · intro x
      rw [hv x, ctr_set c j _ x hjl]
      by_cases hxj : x = j
      · subst hxj
        simp [hjJ]
      · by_cases hxJ : x ∈ J <;> simp [hxJ, hxj]

/-- The two loops of one round: counter `x` drops by the number of listed `i` with `x ∈ D i`; the pushed indices
are the ones whose counter reaches zero, each once. -/
theorem outer_fold (D : Nat → List Nat) (I : List Nat) (c z : List Nat)
    (hD : ∀ i ∈ I, (D i).Nodup ∧ ∀ j ∈ D i, j < c.length)
    (hc : ∀ j, (I.filter (fun i => decide (j ∈ D i))).length ≤ ctr c j) :
    ∃ c' Z, I.foldlM (fun st i => (D i).foldlM stepJ st) (c, z) = some (c', z ++ Z) ∧ c'.length = c.length ∧
      (∀ x, ctr c' x = ctr c x - (I.filter (fun i => decide (x ∈ D i))).length) ∧ Z.Nodup ∧
      (∀ x, x ∈ Z ↔ 0 < (I.filter (fun i => decide (x ∈ D i))).length ∧
        ctr c x = (I.filter (fun i => decide (x ∈ D i))).length) := by
  induction I generalizing c z with
  | nil => exact ⟨c, [], by simp, rfl, by simp, List.nodup_nil, by simp⟩
  | cons i I ih =>
    obtain ⟨hnd, hlt⟩ := hD i (List.mem_cons_self ..)
    have hcnt : ∀ x, ((i :: I).filter (fun i => decide (x ∈ D i))).length =
        (I.filter (fun i => decide (x ∈ D i))).length + (if x ∈ D i then 1 else 0) := by
      intro x
      by_cases hx : x ∈ D i <;> simp [hx]
    have hin : ∀ j ∈ D i, j < c.length ∧ 1 ≤ ctr c j := by
      intro j hj
      refine ⟨hlt j hj, ?_⟩
      have := hc j
      rw [hcnt j, ite_eq_left hj] at this
      omega
    obtain ⟨c1, hf1, hl1, hv1⟩ := inner_fold (D i) hnd c z hin
    have hD' : ∀ i' ∈ I, (D i').Nodup ∧ ∀ j ∈ D i', j < c1.length := by
      intro i' hi'
      rw [hl1]
      exact hD i' (List.mem_cons_of_mem _ hi')
    have hc' : ∀ j, (I.filter (fun i => decide (j ∈ D i))).length ≤ ctr c1 j := by
      intro j
      have := hc j
      rw [hcnt j] at this
      rw [hv1 j]
      by_cases hj : j ∈ D i
      · simp only [hj, ↓reduceIte] at this ⊢
        omega
      · simp only [hj, ↓reduceIte] at this ⊢
        omega
    obtain ⟨c', Z, hf, hl, hv, hnZ, hmZ⟩ := ih c1 (z ++ (D i).filter (fun j => ctr c j == 1)) hD' hc'
    refine ⟨c', (D i).filter (fun j => ctr c j == 1) ++ Z, ?_, ?_, ?_, ?_, ?_⟩
    · rw [List.foldlM_cons, hf1]
      simp only [Option.bind_eq_bind, Option.bind_some]
      rw [hf, List.append_assoc]
    · rw [hl, hl1]
    · intro x
      rw [hv x, hv1 x, hcnt x]
      by_cases hx : x ∈ D i
      · simp only [hx, ↓reduceIte]
        omega
      · simp only [hx, ↓reduceIte]
        omega
    · rw [List.nodup_append]
      refine ⟨List.Pairwise.filter _ hnd, hnZ, ?_⟩
      intro a ha b hb hab
      subst hab
      rw [List.mem_filter] at ha
      have h1 := (hmZ a).1 hb
      rw [hv1 a, ite_eq_left ha.1] at h1
      have h2 : ctr c a = 1 := by simpa using ha.2
      omega
    · intro x
      rw [List.mem_append, List.mem_filter, hmZ x, hv1 x, hcnt x]
      have hcx := hc x
      rw [hcnt x] at hcx
      by_cases hx : x ∈ D i
      · simp only [hx, ↓reduceIte] at hcx ⊢
        simp only [true_and, beq_iff_eq]
        omega
      · simp only [hx, ↓reduceIte] at hcx ⊢
        simp only [false_and, false_or, Nat.add_zero]

/-! ### The invariant of the counter loop -/

/-- The indices of rank `k`, in rising order. -/
def layer (p : List Point) (k : Nat) : List Nat := (List.range p.length).filter (fun i => rank p p.length i == k)

/-- The number of dominators of `j` of rank at least `k`. -/
def above (p : List Point) (k j : Nat) : Nat :=
  ((List.range p.length).filter (fun i => edge p i j && decide (k ≤ rank p p.length i))).length

theorem mem_layer (p : List Point) (k i : Nat) : i ∈ layer p k ↔ i < p.length ∧ rank p p.length i = k := by
  simp [layer, List.mem_filter, List.mem_range]

theorem layer_nodup (p : List Point) (k : Nat) : (layer p k).Nodup :=
  List.Pairwise.filter _ List.nodup_range

theorem layer_sorted (p : List Point) (k : Nat) : (layer p k).Pairwise (· < ·) :=
  List.Pairwise.filter _ List.pairwise_lt_range

theorem layer_eq_nil (p : List Point) (k : Nat) (h : layer p k = []) :
    ∀ i, i < p.length → rank p p.length i < k := by
  intro i hi
  apply Nat.lt_of_not_le
  intro hk
  obtain ⟨j, hj, hr⟩ := rank_reach p k (rank p p.length i) i hi hk (by omega)
  have := (mem_layer p k j).2 ⟨hj, hr⟩
  rw [h] at this
  simp at this

theorem above_split (p : List Point) (k j : Nat) :
    above p k j =
      ((List.range p.length).filter (fun i => edge p i j && (rank p p.length i == k))).length + above p (k + 1) j := by
  unfold above
  rw [length_filter_split _ _ (fun i => rank p p.length i == k)]
  congr 1
  · congr 1
    apply List.filter_congr
    intro i _
    rw [Bool.eq_iff_iff]
    cases edge p i j <;> simp <;> omega
  · congr 1
    apply List.filter_congr
    intro i _
    rw [Bool.eq_iff_iff]
    cases edge p i j <;> simp <;> omega

theorem above_eq_zero (p : List Point) (k j : Nat) :
    above p k j = 0 ↔ ∀ i, i < p.length → edge p i j = true → rank p p.length i < k := by
  unfold above
  rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]
  simp only [List.mem_range, Bool.and_eq_true, decide_eq_true_eq, not_and, Nat.not_le]

theorem count_layer (p : List Point) (k x : Nat) :
    ((layer p k).filter (fun i => decide (x ∈ dominating p i))).length =
      if x < p.length then ((List.range p.length).filter (fun i => edge p i x && (rank p p.length i == k))).length
      else 0 := by
  unfold layer
  rw [List.filter_filter]
  split
  · rename_i hx
    congr 1
    apply List.filter_congr
    intro i _
    simp [dominating, List.mem_filter, List.mem_range, hx]
  · rename_i hx
    rw [List.length_eq_zero_iff, List.filter_eq_nil_iff]
    intro i _
    simp [dominating, List.mem_filter, List.mem_range, hx]

/-- Counters of round `k`: one per point, and every index of rank at least `k` counts its dominators of rank at
least `k`. -/
def CountersAt (p : List Point) (k : Nat) (cnt : List Nat) : Prop :=
  cnt.length = p.length ∧ ∀ j, j < p.length → k ≤ rank p p.length j → ctr cnt j = above p k j

theorem round_spec (p : List Point) (k : Nat) (cnt : List Nat) (hinv : CountersAt p k cnt) :
    ∃ cnt' next, round p cnt (layer p k) = some (cnt', next) ∧ CountersAt p (k + 1) cnt' ∧
      sortNat next = layer p (k + 1) := by
  obtain ⟨hlen, hval⟩ := hinv
  have hD : ∀ i ∈ layer p k, (dominating p i).Nodup ∧ ∀ j ∈ dominating p i, j < cnt.length := by
    intro i _
    refine ⟨List.Pairwise.filter _ List.nodup_range, fun j hj => ?_⟩
    rw [hlen]
    exact List.mem_range.1 (List.mem_filter.1 hj).1
  have hc : ∀ j, ((layer p k).filter (fun i => decide (j ∈ dominating p i))).length ≤ ctr cnt j := by
    intro j
    rw [count_layer]
    split
    · rename_i hj
      by_cases hk : k ≤ rank p p.length j
      · rw [hval j hj hk, above_split]
        omega
      · have hnil : (List.range p.length).filter (fun i => edge p i j && (rank p p.length i == k)) = [] := by
          rw [List.filter_eq_nil_iff]
          intro i hi
          simp only [Bool.and_eq_true, beq_iff_eq, not_and]
          intro he hr
          have := rank_lt_of_edge p (List.mem_range.1 hi) hj he
          omega
        rw [hnil]
        exact Nat.zero_le _
    · exact Nat.zero_le _
  obtain ⟨c', Z, hf, hl, hv, hnZ, hmZ⟩ := outer_fold (dominating p) (layer p k) cnt [] hD hc
  have hmem : ∀ x, x ∈ Z ↔ x ∈ layer p (k + 1) := by
    intro x
    rw [hmZ x, count_layer, mem_layer]
    constructor
    · rintro ⟨hpos, heq⟩
      by_cases hx : x < p.length
      · rw [ite_eq_left hx] at hpos heq
        obtain ⟨i, hi⟩ := List.exists_mem_of_length_pos hpos
        rw [List.mem_filter, List.mem_range] at hi
        simp only [Bool.and_eq_true, beq_iff_eq] at hi
        have hlt := rank_lt_of_edge p hi.1 hx hi.2.1
        rw [hval x hx (by omega), above_split] at heq
        have h0 : above p (k + 1) x = 0 := by omega
        have hle := (rank_le_iff p hx (k + 1)).2 ((above_eq_zero p (k + 1) x).1 h0)
        exact ⟨hx, by omega⟩
      · rw [ite_eq_right hx] at hpos
        omega
    · rintro ⟨hx, hr⟩
      rw [ite_eq_left hx]
      obtain ⟨i, hi, he, hk⟩ := rank_gt p hx (show k < rank p p.length x by omega)
      have hlt := rank_lt_of_edge p hi hx he
      have hpos : 0 < ((List.range p.length).filter (fun i => edge p i x && (rank p p.length i == k))).length := by
        apply List.length_pos_of_mem (a := i)
        rw [List.mem_filter, List.mem_range]
        simp only [Bool.and_eq_true, beq_iff_eq]
        exact ⟨hi, he, by omega⟩
      have h0 : above p (k + 1) x = 0 :=
        (above_eq_zero p (k + 1) x).2 (fun i' hi' he' => by have := rank_lt_of_edge p hi' hx he'; omega)
      refine ⟨hpos, ?_⟩
      rw [hval x hx (by omega), above_split]
      omega
  refine ⟨c', [] ++ Z, ?_, ⟨by rw [hl, hlen], ?_⟩, ?_⟩
  · rw [round_eq]; exact hf
  · intro j hj hk
    rw [hv j, count_layer, ite_eq_left hj, hval j hj (by omega), above_split]
    omega
  · rw [List.nil_append]
    apply List.Perm.eq_of_pairwise (le := (· ≤ ·))
    · intro a b _ _ hab hba; omega
    · exact sortNat_sorted Z
    · exact (layer_sorted p (k + 1)).imp Nat.le_of_lt
    · exact (sortNat_perm Z).trans ((List.perm_ext_iff_of_nodup hnZ (layer_nodup p (k + 1))).2 hmem)

/-! ### The loop -/

/-- What the loop returns from round `k` on: front `t` is the set of indices of rank `k + t`; each front is rising
and not empty; the fronts together list each index of rank at least `k` once. -/
def FrontsFrom (p : List Point) (k : Nat) (fs : List (List Nat)) : Prop :=
  (∀ t i, i ∈ fs.getD t [] ↔ i < p.length ∧ rank p p.length i = k + t) ∧
    (∀ f ∈ fs, f.Pairwise (· < ·) ∧ f ≠ []) ∧
    fs.flatten.Perm ((List.range p.length).filter (fun i => decide (k ≤ rank p p.length i)))

theorem frontsFrom_nil (p : List Point) (k : Nat) (h : ∀ i, i < p.length → rank p p.length i < k) :
    FrontsFrom p k [] := by
  refine ⟨fun t i => ?_, by simp, ?_⟩
  · simp only [List.getD_nil, List.not_mem_nil, false_iff, not_and]
    intro hi
    have := h i hi
    omega
  · have : (List.range p.length).filter (fun i => decide (k ≤ rank p p.length i)) = [] := by
      rw [List.filter_eq_nil_iff]
      intro i hi
      have := h i (List.mem_range.1 hi)
      simp only [decide_eq_true_eq]
      omega
    rw [this]
    exact List.Perm.refl _

theorem peel_spec (p : List Point) (fuel : Nat) :
    ∀ k cnt, k + fuel = p.length → CountersAt p k cnt →
      ∃ fs, peel p fuel cnt (layer p k) = some fs ∧ FrontsFrom p k fs := by
  induction fuel with
  | zero =>
    intro k cnt hk _
    have hall : ∀ i, i < p.length → rank p p.length i < k := fun i hi => by
      have := rank_lt_length p hi
      omega
    have hnil : layer p k = [] := by
      rw [List.eq_nil_iff_forall_not_mem]
      intro i hi
      rw [mem_layer] at hi
      have := hall i hi.1
      omega
    rw [hnil]
    exact ⟨[], rfl, frontsFrom_nil p k hall⟩
  | succ fuel ih =>
    intro k cnt hk hinv
    by_cases hc : layer p k = []
    · rw [hc]
      exact ⟨[], rfl, frontsFrom_nil p k (layer_eq_nil p k hc)⟩
    · obtain ⟨cnt', next, hr, hinv', hsort⟩ := round_spec p k cnt hinv
      obtain ⟨rest, hrest, hout⟩ := ih (k + 1) cnt' (by omega) hinv'
      refine ⟨layer p k :: rest, ?_, ?_⟩
      · have he : (layer p k).isEmpty = false := by
          cases h : layer p k with
          | nil => exact absurd h hc
          | cons _ _ => rfl
        simp [peel, he, hr, hsort, hrest]
      · obtain ⟨h1, h2, h3⟩ := hout
        refine ⟨fun t i => ?_, fun f hf => ?_, ?_⟩
        · cases t with
          | zero => rw [List.getD_cons_zero, mem_layer, Nat.add_zero]
          | succ t => rw [List.getD_cons_succ, h1 t i, show k + 1 + t = k + (t + 1) by omega]
        · rcases List.mem_cons.1 hf with rfl | hf
          · exact ⟨layer_sorted p k, hc⟩
          · exact h2 f hf
        · rw [List.flatten_cons]
          have hnd : (List.range p.length).filter (fun i => decide (k + 1 ≤ rank p p.length i)) |>.Nodup :=
            List.Pairwise.filter _ List.nodup_range
          apply (List.perm_ext_iff_of_nodup ?_ (List.Pairwise.filter _ List.nodup_range)).2
          · intro a
            rw [List.mem_append, mem_layer, h3.mem_iff, List.mem_filter, List.mem_filter, List.mem_range]
            simp only [decide_eq_true_eq]
            omega
          · rw [List.nodup_append]
            refine ⟨layer_nodup p k, h3.nodup_iff.2 hnd, ?_⟩
            intro a ha b hb hab
            subst hab
            rw [mem_layer] at ha
            rw [h3.mem_iff, List.mem_filter] at hb
            simp only [decide_eq_true_eq] at hb
            omega

theorem fronts_spec (p : List Point) : ∃ fs, fronts p = some fs ∧ FrontsFrom p 0 fs := by
  have hcur : (List.range p.length).filter (fun i => dominatedBy p i == 0) = layer p 0 := by
    unfold layer
    apply List.filter_congr
    intro i hi
    have hi' := List.mem_range.1 hi
    rw [Bool.eq_iff_iff, beq_iff_eq, beq_iff_eq, dominatedBy_eq_zero_iff, rank_eq_zero_iff p hi']
  have hinv : CountersAt p 0 ((List.range p.length).map (dominatedBy p)) := by
    refine ⟨by simp, fun j hj _ => ?_⟩
    rw [ctr, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hj]
    simp [above, dominatedBy]
  obtain ⟨fs, h, hout⟩ := peel_spec p p.length 0 _ (Nat.zero_add _) hinv
  refine ⟨fs, ?_, hout⟩
  unfold fronts
  rw [hcur]
  exact h

/-! ### The properties of `fronts` -/

/-- No counter goes below zero and the loop ends inside the fuel. -/
theorem fronts_isSome (p : List Point) : (fronts p).isSome = true := by
  obtain ⟨fs, h, _⟩ := fronts_spec p
  rw [h]
  rfl

theorem fronts_eq (p : List Point) (fs : List (List Nat)) (h : fronts p = some fs) : FrontsFrom p 0 fs := by
  obtain ⟨fs', h', hout⟩ := fronts_spec p
  rw [h] at h'
  cases h'
  exact hout

/-- Every index is in exactly one front. -/
theorem fronts_partition (p : List Point) (fs : List (List Nat)) (h : fronts p = some fs) :
    fs.flatten.Perm (List.range p.length) := by
  have h3 := (fronts_eq p fs h).2.2
  have hall : (List.range p.length).filter (fun i => decide (0 ≤ rank p p.length i)) = List.range p.length :=
    List.filter_eq_self.2 (fun _ _ => by simp)
  rw [hall] at h3
  exact h3

/-- Each front is in strictly rising index order (the doc comment of `fronts`). -/
theorem fronts_sorted (p : List Point) (fs : List (List Nat)) (h : fronts p = some fs) :
    ∀ f, f ∈ fs → f.Pairwise (· < ·) :=
  fun f hf => ((fronts_eq p fs h).2.1 f hf).1

/-- No front is empty: the result has no trailing or inner empty list. -/
theorem fronts_nonempty (p : List Point) (fs : List (List Nat)) (h : fronts p = some fs) :
    ∀ f, f ∈ fs → f ≠ [] :=
  fun f hf => ((fronts_eq p fs h).2.1 f hf).2

/-- Front `k` is the set of indices of rank `k`. -/
theorem fronts_rank (p : List Point) (fs : List (List Nat)) (h : fronts p = some fs) (k i : Nat) :
    i ∈ fs.getD k [] ↔ i < p.length ∧ rank p p.length i = k := by
  rw [(fronts_eq p fs h).1 k i, Nat.zero_add]

/-- The first front is the set of indices that nothing dominates. -/
theorem fronts_first (p : List Point) (fs : List (List Nat)) (h : fronts p = some fs) (i : Nat) :
    i ∈ fs.getD 0 [] ↔ i < p.length ∧ ∀ j, j < p.length → edge p j i = false := by
  rw [fronts_rank p fs h 0 i]
  constructor
  · rintro ⟨hi, hr⟩
    exact ⟨hi, (rank_eq_zero_iff p hi).1 hr⟩
  · rintro ⟨hi, hz⟩
    exact ⟨hi, (rank_eq_zero_iff p hi).2 hz⟩

end Rcsr.Afp
