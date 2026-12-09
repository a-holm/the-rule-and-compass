//! Multi-objective archive: the error/complexity Pareto front.

use crate::expr::Node;

#[derive(Clone, Debug)]
pub struct Sol {
    pub tree: Node,
    pub error: f64,
    /// Structural node count. Retained as a stable, integer measure for
    /// callers that report tree size (bench and stability summaries).
    pub complexity: usize,
    /// The configured complexity from
    /// [`crate::complexity::ComplexityModel`]. This is the value the front is
    /// ranked and pruned on, and the value the CLI reports.
    pub cost: f64,
}

/// The canonical member order (#122): cost in the IEEE total order, error by
/// [`crate::error_order::cmp_error`], structural hash, then the error bits.
/// The last key separates members the first three call equal (`+0.0` against
/// `-0.0`, two NaN payloads), so the order is total on
/// `(cost bits, error bits, structural hash)`.
pub(crate) fn canonical_order(a: &Sol, b: &Sol) -> std::cmp::Ordering {
    a.cost
        .total_cmp(&b.cost)
        .then(crate::error_order::cmp_error(a.error, b.error))
        .then(crate::expr::structural_hash(&a.tree).cmp(&crate::expr::structural_hash(&b.tree)))
        .then(a.error.to_bits().cmp(&b.error.to_bits()))
}

#[derive(Clone, Debug)]
pub struct Archive {
    pub items: Vec<Sol>,
    pub cap: usize,
}

impl Archive {
    pub fn new(cap: usize) -> Self {
        Archive {
            items: Vec::new(),
            cap: cap.max(1),
        }
    }

    /// ε-dominance (Laumanns et al. 2002): errors within a relative tolerance
    /// count as equal, so a marginally smaller error no longer justifies a much
    /// larger expression. This keeps the front small, well-spread and readable
    /// instead of filling it with numerically-equivalent, bloated variants.
    fn dominates(a_e: f64, a_c: f64, b_e: f64, b_c: f64) -> bool {
        if a_c > b_c {
            return false;
        }
        let tol = 1e-6 * (1.0 + a_e.abs().max(b_e.abs()));
        if a_c < b_c {
            a_e <= b_e + tol
        } else {
            a_e < b_e
        }
    }

    pub fn try_insert(&mut self, s: Sol) {
        let Sol {
            tree,
            error,
            complexity,
            cost,
        } = s;
        self.try_insert_view(&tree, error, complexity, cost);
    }

    /// The same insertion as [`Archive::try_insert`], but borrowing the tree.
    ///
    /// The search visits every individual of every generation. Most are
    /// dominated immediately; cloning their trees first was pure waste. This
    /// clones only the candidate that actually enters the front, so the
    /// resulting archive is bit-identical to the owned-tree path.
    pub fn try_insert_view(
        &mut self,
        tree: &Node,
        error: f64,
        complexity: usize,
        cost: f64,
    ) {
        if !error.is_finite() || cost.is_nan() {
            return;
        }
        for it in &self.items {
            if Self::dominates(it.error, it.cost, error, cost) {
                return;
            }
        }
        self.items
            .retain(|it| !Self::dominates(error, cost, it.error, it.cost));
        if self
            .items
            .iter()
            .any(|it| it.cost == cost && (it.error - error).abs() < 1e-12)
        {
            return;
        }
        self.items.push(Sol {
            tree: tree.clone(),
            error,
            complexity,
            cost,
        });
        if self.items.len() > self.cap {
            self.prune();
        }
    }

    /// Keep the front readable: one entry per complexity level, then trim.
    fn prune(&mut self) {
        self.items.sort_by(|a, b| {
            a.cost
                .total_cmp(&b.cost)
                .then(crate::error_order::cmp_error(a.error, b.error))
        });
        self.items.dedup_by(|a, b| a.cost == b.cost);
        while self.items.len() > self.cap {
            self.items.remove(self.items.len() / 2);
        }
    }

    /// Whether `(error, cost)` would survive the dominance test.
    ///
    /// The postfix generation path calls this before spending a tree rebuild
    /// on a candidate: the archive only ever stores survivors, so the common
    /// case costs two comparisons per front member and no allocation.
    /// A non-finite error or a NaN cost is never admitted, as in
    /// [`Archive::try_insert_view`].
    pub fn admits(&self, error: f64, cost: f64) -> bool {
        if !error.is_finite() || cost.is_nan() {
            return false;
        }
        !self
            .items
            .iter()
            .any(|it| Self::dominates(it.error, it.cost, error, cost))
    }

    /// Rebuild the front in the canonical staircase order (#122).
    ///
    /// Epsilon-dominance is not transitive, so a front built by incremental
    /// insertion depends on arrival order. This pass sorts by
    /// [`canonical_order`], keeps the first entry per cost and
    /// then keeps only entries whose error strictly improves as cost rises.
    /// The result is a monotone staircase and a function of the multiset of
    /// `(cost bits, error bits, structural hash)`, which makes the archive hash
    /// a valid determinism gate.
    pub fn canonicalize(&mut self) {
        self.items.sort_by(canonical_order);
        let mut staircase: Vec<Sol> = Vec::with_capacity(self.items.len());
        for sol in self.items.drain(..) {
            let keep = match staircase.last() {
                None => true,
                Some(prev) => {
                    if prev.cost == sol.cost {
                        // One entry per cost: the sorted order already put the
                        // lowest error first.
                        false
                    } else {
                        sol.error < prev.error
                    }
                }
            };
            if keep {
                staircase.push(sol);
            }
        }
        // The cap trims deterministically: an even spread that always keeps the
        // lowest-cost member and, for a cap of two or more, the lowest-error
        // member. A cap of one keeps the lowest-cost member, as `prune` does.
        if staircase.len() > self.cap {
            let cap = self.cap.max(1);
            let n = staircase.len();
            let mut trimmed = Vec::with_capacity(cap);
            if cap == 1 {
                trimmed.push(staircase[0].clone());
            } else {
                for k in 0..cap {
                    trimmed.push(staircase[k * (n - 1) / (cap - 1)].clone());
                }
            }
            staircase = trimmed;
        }
        self.items = staircase;
    }

    /// FNV-1a over the canonical staircase: cost bits, error bits and the
    /// structural hash of each tree, in [`canonical_order`]. Two archives with
    /// the same multiset of members hash identically, independent of the
    /// order of `items`.
    ///
    /// # Contract (#122)
    ///
    /// * **Same-path determinism.** Two runs with the same seed, build and
    ///   configuration produce the same hash. This also holds when the same
    ///   islands are evolved alone or beside others, and across a
    ///   checkpoint/resume trip (`tests/postfix_loop.rs`).
    /// * **Content equivalence.** Feed a fixed candidate stream to two
    ///   archives, canonicalize both, and the hash is a function of the
    ///   surviving `(cost, error, structural hash, error bits)` staircase
    ///   only. The sort plus one-entry-per-cost rule makes it independent of
    ///   insertion order.
    /// * **Not the pre-#122 tree trajectory.** The old owned-tree archive was
    ///   updated by order-dependent ε-dominance and, once over capacity,
    ///   `prune` removed `items[len/2]`. Both decisions depend on arrival
    ///   order, so there is no canonical old hash to compare against. The flat
    ///   engine also uses a counter-based RNG, so equality with the old
    ///   trajectory is ill-posed by construction and is not claimed.
    pub fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut order: Vec<&Sol> = self.items.iter().collect();
        order.sort_by(|a, b| canonical_order(a, b));
        for sol in order {
            for word in [
                sol.cost.to_bits(),
                sol.error.to_bits(),
                crate::expr::structural_hash(&sol.tree),
            ] {
                h ^= word;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    pub fn sorted(&self) -> Vec<Sol> {
        let mut v = self.items.clone();
        v.sort_by(|a, b| {
            a.cost
                .total_cmp(&b.cost)
                .then(crate::error_order::cmp_error(a.error, b.error))
        });
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{constant, input};

    fn sol(cost: f64, error: f64, v: f64) -> Sol {
        Sol {
            tree: crate::expr::node(
                crate::expr::Op::Add,
                vec![input(0), constant(v)],
            ),
            error,
            complexity: cost as usize,
            cost,
        }
    }

    #[test]
    fn canonical_staircase_is_order_independent() {
        let members = vec![
            sol(1.0, 0.9, 1.0),
            sol(2.0, 0.7, 2.0),
            sol(2.0, 0.6, 3.0),
            sol(3.0, 0.8, 4.0),
            sol(4.0, 0.5, 5.0),
        ];
        let mut a = Archive::new(100);
        a.items = members.clone();
        a.canonicalize();
        let mut b = Archive::new(100);
        b.items = members.into_iter().rev().collect();
        b.canonicalize();
        assert_eq!(a.items.len(), 3, "one per cost, then a monotone staircase");
        assert_eq!(a.items.len(), b.items.len());
        for (x, y) in a.items.iter().zip(&b.items) {
            assert_eq!((x.cost, x.error.to_bits()), (y.cost, y.error.to_bits()));
        }
        assert_eq!(a.hash(), b.hash());
        // Strictly improving errors as cost rises.
        for pair in a.items.windows(2) {
            assert!(pair[1].cost > pair[0].cost);
            assert!(pair[1].error < pair[0].error);
        }
    }

    #[test]
    fn hash_is_content_equivalent_for_a_fixed_candidate_stream() {
        // A fixed stream: strictly improving error as cost rises, so every
        // candidate survives on content regardless of arrival order.
        let stream: Vec<Sol> = (0..12)
            .map(|k| {
                let cost = 1.0 + k as f64;
                sol(cost, 1.0 / cost, cost + 0.5)
            })
            .collect();
        let mut forward = Archive::new(100);
        for s in stream.iter().cloned() {
            forward.try_insert(s);
        }
        let mut reverse = Archive::new(100);
        for s in stream.iter().rev().cloned() {
            reverse.try_insert(s);
        }
        forward.canonicalize();
        reverse.canonicalize();
        assert_eq!(forward.hash(), reverse.hash(), "hash depends on content");
        assert_eq!(forward.items.len(), reverse.items.len());
        for (a, b) in forward.items.iter().zip(&reverse.items) {
            assert_eq!(a.cost.to_bits(), b.cost.to_bits());
            assert_eq!(a.error.to_bits(), b.error.to_bits());
            assert_eq!(
                crate::expr::structural_hash(&a.tree),
                crate::expr::structural_hash(&b.tree)
            );
        }

        // Membership matters: dropping one candidate changes the hash.
        let mut fewer = Archive::new(100);
        for s in stream.iter().take(11).cloned() {
            fewer.try_insert(s);
        }
        fewer.canonicalize();
        assert_ne!(forward.hash(), fewer.hash());
    }

    #[test]
    fn admits_matches_the_insertion_test() {
        let mut a = Archive::new(100);
        a.try_insert(sol(1.0, 0.5, 1.0));
        assert!(!a.admits(0.6, 2.0), "dominated by (1, 0.5)");
        assert!(!a.admits(f64::NAN, 0.1));
        assert!(a.admits(0.4, 2.0));
    }

    /// #1466: a NaN cost of either sign never enters the archive.
    #[test]
    fn try_insert_rejects_a_nan_cost() {
        for nan in [f64::NAN, -f64::NAN] {
            let mut a = Archive::new(100);
            a.try_insert(sol(1.0, 0.5, 1.0));
            a.try_insert(sol(5.0, 0.1, 2.0));
            let before = a.hash();
            a.try_insert(sol(nan, 0.05, 3.0));
            let costs: Vec<f64> = a.sorted().iter().map(|s| s.cost).collect();
            assert_eq!(costs, [1.0, 5.0]);
            assert_eq!(a.hash(), before);
            let mut empty = Archive::new(100);
            empty.try_insert(sol(nan, 0.05, 3.0));
            assert!(empty.sorted().is_empty());
        }
    }

    /// #1466: `admits` agrees with the insertion test on a NaN cost.
    #[test]
    fn admits_rejects_a_nan_cost() {
        let mut a = Archive::new(100);
        a.try_insert(sol(1.0, 0.5, 1.0));
        a.try_insert(sol(5.0, 0.1, 2.0));
        assert!(!a.admits(0.05, f64::NAN));
        assert!(!a.admits(0.05, -f64::NAN));
        assert!(a.admits(0.05, 6.0));
    }


    /// #622: sorting a front that holds a NaN error does not panic and puts it last.
    #[test]
    fn sorted_places_nan_last_without_panic() {
        let mut a = Archive::new(100);
        a.items = vec![sol(2.0, f64::NAN, 1.0), sol(2.0, 0.5, 2.0), sol(1.0, 0.9, 3.0)];
        let s = a.sorted();
        let errors: Vec<f64> = s.iter().map(|x| x.error).collect();
        assert_eq!(&errors[..2], &[0.9, 0.5]);
        assert!(errors[2].is_nan());
    }

    fn trim_fixture(cap: usize, n: usize) -> Archive {
        let mut a = Archive::new(cap);
        a.items = (1..=n)
            .map(|k| sol(k as f64, 1.0 / k as f64, k as f64))
            .collect();
        a
    }

    #[test]
    fn canonicalize_trim_keeps_both_ends() {
        for (cap, n) in [(2, 5), (3, 7), (20, 21), (100, 101), (4000, 4001)] {
            let mut a = trim_fixture(cap, n);
            a.canonicalize();
            assert_eq!(a.items.len(), cap, "cap {cap} n {n}");
            assert_eq!(a.items[0].cost, 1.0, "cap {cap} n {n}");
            assert_eq!(a.items[cap - 1].cost, n as f64, "cap {cap} n {n}");
            for pair in a.items.windows(2) {
                assert!(pair[1].cost > pair[0].cost, "cap {cap} n {n}");
                assert!(pair[1].error < pair[0].error, "cap {cap} n {n}");
            }
        }
        let mut a = trim_fixture(2, 5);
        a.canonicalize();
        let costs: Vec<f64> = a.items.iter().map(|s| s.cost).collect();
        assert_eq!(costs, vec![1.0, 5.0]);
    }

    #[test]
    fn canonicalize_trim_cap_one_keeps_the_lowest_cost() {
        let mut a = trim_fixture(1, 3);
        a.canonicalize();
        assert_eq!(a.items.len(), 1);
        assert_eq!(a.items[0].cost, 1.0);
    }

    #[test]
    fn canonicalize_trim_is_idempotent() {
        let bits = |a: &Archive| -> Vec<(u64, u64)> {
            a.items
                .iter()
                .map(|s| (s.cost.to_bits(), s.error.to_bits()))
                .collect()
        };
        let mut a = trim_fixture(3, 7);
        a.canonicalize();
        let first = bits(&a);
        let hash = a.hash();
        a.canonicalize();
        assert_eq!(bits(&a), first);
        assert_eq!(a.hash(), hash);
    }

    #[test]
    fn canonicalize_without_a_binding_cap_keeps_every_member() {
        for (cap, n) in [(5, 5), (6, 5)] {
            let mut a = trim_fixture(cap, n);
            a.canonicalize();
            assert_eq!(a.items.len(), n, "cap {cap} n {n}");
        }
        let mut a = Archive::new(3);
        a.canonicalize();
        assert!(a.items.is_empty());
    }

    #[test]
    fn try_insert_never_exceeds_the_cap() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for cap in 1..=6usize {
            for _ in 0..2000 {
                let mut a = Archive::new(cap);
                let count = 1 + next() % 30;
                for i in 0..count {
                    let r = next();
                    let cost = (1 + r % 12) as f64;
                    let error = ((r >> 8) % 1000) as f64 / 1000.0;
                    a.try_insert(sol(cost, error, i as f64));
                    assert!(a.items.len() <= cap, "cap {cap}");
                }
                let best = a.items.iter().map(|s| s.error).fold(f64::INFINITY, f64::min);
                a.canonicalize();
                assert!(a.items.len() <= cap, "cap {cap}");
                let kept = a.items.iter().map(|s| s.error).fold(f64::INFINITY, f64::min);
                assert_eq!(kept.to_bits(), best.to_bits(), "cap {cap}");
            }
        }
    }

    /// #1082: one long/flat book has one error, so the dominance test already
    /// keeps a single member per book: the strictly simplest, the first one at
    /// equal cost. The search needs no separate same-book guard on the archive.
    #[test]
    fn the_archive_keeps_one_member_per_book() {
        let e = 0.812_345_678_9;
        let mut a = Archive::new(100);
        for (cost, v) in [(5.0, 1.0), (3.0, 2.0), (3.0, 3.0), (7.0, 4.0)] {
            a.try_insert(sol(cost, e, v));
        }
        assert_eq!(a.items.len(), 1);
        assert_eq!(a.items[0].cost, 3.0);
        assert_eq!(a.items[0].error.to_bits(), e.to_bits());
        assert_eq!(
            crate::expr::structural_hash(&a.items[0].tree),
            crate::expr::structural_hash(&sol(3.0, e, 2.0).tree),
            "the first member at the lowest cost holds the book"
        );
    }

    fn tie_pair() -> (Sol, Sol) {
        (sol(1.0, 0.0, 7.0), sol(1.0, -0.0, 7.0))
    }

    fn canonicalized(items: Vec<Sol>) -> Archive {
        let mut a = Archive::new(100);
        a.items = items;
        a.canonicalize();
        a
    }

    /// #1465: members the three-key comparator calls equal keep their arrival
    /// order unless the error bits break the tie.
    #[test]
    fn canonicalize_signed_zero_tie_is_order_independent() {
        let (pz, nz) = tie_pair();
        let fwd = canonicalized(vec![pz.clone(), nz.clone()]);
        let rev = canonicalized(vec![nz, pz]);
        for a in [&fwd, &rev] {
            assert_eq!(a.items.len(), 1);
            assert_eq!(a.items[0].error.to_bits(), 0);
        }
        assert_eq!(fwd.hash(), rev.hash());
    }

    #[test]
    fn hash_orders_comparator_ties_by_error_bits() {
        let (pz, nz) = tie_pair();
        let nan_a = sol(1.0, f64::from_bits(0x7ff8_0000_0000_0000), 7.0);
        let nan_b = sol(1.0, f64::from_bits(0x7ff8_0000_0000_0001), 7.0);
        for (x, y) in [(pz, nz), (nan_a, nan_b)] {
            let mut fwd = Archive::new(100);
            fwd.items = vec![x.clone(), y.clone()];
            let mut rev = Archive::new(100);
            rev.items = vec![y, x];
            assert_eq!(fwd.hash(), rev.hash());
        }
    }

    fn key_of(s: &Sol) -> (u64, u64, u64) {
        (s.cost.to_bits(), s.error.to_bits(), crate::expr::structural_hash(&s.tree))
    }

    fn grid() -> Vec<Sol> {
        let errors = [
            0.0,
            -0.0,
            1e-300,
            -1e-300,
            0.5,
            1.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7ff8_0000_0000_0001),
        ];
        let mut out = Vec::new();
        for cost in [1.0, 0.0, -0.0] {
            for v in [7.0, 8.0] {
                for e in errors {
                    out.push(sol(cost, e, v));
                }
            }
        }
        out
    }

    /// #1465: a total order on `(cost bits, error bits, structural hash)`.
    #[test]
    fn canonical_order_is_total_on_the_key() {
        use std::cmp::Ordering::{Equal, Greater, Less};
        let all = grid();
        assert_eq!(all.len(), 72);
        for a in &all {
            for b in &all {
                assert_eq!(canonical_order(a, b), canonical_order(b, a).reverse());
                assert_eq!(canonical_order(a, b) == Equal, key_of(a) == key_of(b));
            }
        }
        let some: Vec<&Sol> = all.iter().step_by(3).collect();
        assert_eq!(some.len(), 24);
        for a in &some {
            for b in &some {
                for c in &some {
                    if canonical_order(a, b) != Greater && canonical_order(b, c) != Greater {
                        assert_ne!(canonical_order(a, c), Greater);
                    }
                }
            }
        }
        let rank = |e: f64| if e.is_nan() { 2 } else if e == f64::INFINITY { 1 } else { 0 };
        for a in &all {
            for b in &all {
                let same_row = a.cost.to_bits() == b.cost.to_bits()
                    && crate::expr::structural_hash(&a.tree) == crate::expr::structural_hash(&b.tree);
                if same_row && rank(a.error) < rank(b.error) {
                    assert_eq!(canonical_order(a, b), Less, "{} before {}", a.error, b.error);
                }
            }
        }
        let sample: Vec<Sol> = [0, 1, 9, 10, 11, 31, 70].iter().map(|&i| all[i].clone()).collect();
        let mut keys: Option<Vec<(u64, u64, u64)>> = None;
        for flip in [false, true] {
            for shift in 0..sample.len() {
                let mut v = sample.clone();
                if flip {
                    v.reverse();
                }
                v.rotate_left(shift);
                v.sort_by(canonical_order);
                let got: Vec<_> = v.iter().map(key_of).collect();
                match &keys {
                    None => keys = Some(got),
                    Some(first) => assert_eq!(first, &got),
                }
            }
        }
    }

    /// #1465: the dominance test does not see the sign of a zero error.
    #[test]
    fn dominates_ignores_zero_sign() {
        let errors = [0.0, -0.0, 1e-300, -1e-300, 1e-12, 0.5, 1.0, -1.0, 1e6, -1e6];
        let flip = |e: f64| if e == 0.0 { -e } else { e };
        let mut n = 0;
        for a_e in errors {
            for b_e in errors {
                for a_c in [1.0, 2.0] {
                    for b_c in [1.0, 2.0] {
                        let base = Archive::dominates(a_e, a_c, b_e, b_c);
                        assert_eq!(base, Archive::dominates(flip(a_e), a_c, b_e, b_c));
                        assert_eq!(base, Archive::dominates(a_e, a_c, flip(b_e), b_c));
                        assert_eq!(base, Archive::dominates(flip(a_e), a_c, flip(b_e), b_c));
                        n += 1;
                    }
                }
            }
        }
        assert_eq!(n, 400);
    }
}
