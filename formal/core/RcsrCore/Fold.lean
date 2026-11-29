/-!
Three facts about `List.foldl` that the loop models share: an invariant, a congruence on the members of the
list, and a relation carried through two folds.
-/

namespace Rcsr.Fold

/-- A property that holds at the start and is kept by every step on a member of the list holds at the end. -/
theorem foldl_invariant {α β : Type} (P : α → Prop) (f : α → β → α) (l : List β) (a : α) (h0 : P a)
    (hs : ∀ a x, x ∈ l → P a → P (f a x)) : P (l.foldl f a) := by
  induction l generalizing a with
  | nil => exact h0
  | cons x xs ih =>
    rw [List.foldl_cons]
    exact ih (f a x) (hs a x (by simp) h0) (fun a y hy => hs a y (by simp [hy]))

/-- Two step functions that agree on the members of the list give the same fold. -/
theorem foldl_congr_mem {α β : Type} (f g : α → β → α) (l : List β) (a : α)
    (h : ∀ a x, x ∈ l → f a x = g a x) : l.foldl f a = l.foldl g a := by
  induction l generalizing a with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldl_cons, List.foldl_cons, h a x (by simp)]
    exact ih (g a x) (fun a y hy => h a y (by simp [hy]))

/-- A relation between two accumulators that every pair of steps keeps relates the two folds. -/
theorem foldl_rel {α α' β : Type} (R : α → α' → Prop) (f : α → β → α) (g : α' → β → α') (l : List β)
    (a : α) (a' : α') (h0 : R a a') (hs : ∀ a a' x, x ∈ l → R a a' → R (f a x) (g a' x)) :
    R (l.foldl f a) (l.foldl g a') := by
  induction l generalizing a a' with
  | nil => exact h0
  | cons x xs ih =>
    rw [List.foldl_cons, List.foldl_cons]
    exact ih (f a x) (g a' x) (hs a a' x (by simp) h0) (fun a a' y hy => hs a a' y (by simp [hy]))

/-- A property that the step on one member `x` establishes (from a state with `Q`) and every step keeps
holds at the end, when `Q` holds at the start and every step keeps `Q`. -/
theorem foldl_establish {α β : Type} (Q P : α → Prop) (f : α → β → α) (l : List β) (a : α) (x : β)
    (hx : x ∈ l) (hQ0 : Q a) (hQ : ∀ a y, Q a → Q (f a y)) (hest : ∀ a, Q a → P (f a x))
    (hkeep : ∀ a y, P a → P (f a y)) : P (l.foldl f a) := by
  induction l generalizing a with
  | nil => simp at hx
  | cons y ys ih =>
    rw [List.foldl_cons]
    rcases List.mem_cons.mp hx with h | h
    · subst h
      exact foldl_invariant P f ys (f a x) (hest a hQ0) (fun a y _ hp => hkeep a y hp)
    · exact ih (f a y) h (hQ a y hQ0)

end Rcsr.Fold
