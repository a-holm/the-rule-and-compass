# Making the search faster, and why it works

This document is in four parts:

1. **The shape of the problem** — a plain-language account of what the search is
   actually searching over, and a mathematical (category-theoretic) framing that
   tells us *where the wasted work is*.
2. **What the literature says** — the techniques that are known to reduce
   evaluations and wall-clock time, with citations.
3. **What this engine now does**, and the measured before/after numbers.
4. **Hardware** — what to do on the machine we have, and what to do on an
   NVIDIA DGX Spark.

Throughout, claims are labelled **[measured]**, **[implemented]**,
**[literature]**, or **[planned]**.

---

## 1. The shape of the problem

### 1.1 In plain language

We want a short formula `f` such that `f(x) ≈ y` for a table of data. "Short" and
"accurate" pull against each other, so there is no single right answer — there is
a *trade-off curve* of formulas, from tiny ones that are a bit wrong to large
ones that are nearly exact. The engine's job is to walk that curve down.

Two things make this hard:

* **The space is enormous.** With ~15 operators and ~5 variables there are more
  distinct expressions of 20 nodes than there are atoms in the visible universe.
* **Most expressions are useless.** Nearly all of them are far worse than "just
  predict the average".

So the goal is not "search harder". It is "spend every evaluation where it can
still matter, and never evaluate the same thing twice".

### 1.2 The mathematical framing

This is not decoration — each piece of the framing below corresponds directly to
a speed-up in the code.

**Syntax is a free algebra.** Expressions are terms built from a signature
`Σ` (the operators: `+`, `×`, `sin`, …) and a set of variables `X`. The set of
all expressions is the *free algebra* `T(Σ, X)`: it is "free" because it imposes
no laws beyond the formal construction — `x + 1` and `1 + x` are different
elements of it.

**Semantics is an algebra, and evaluation is its unique homomorphism.** A
dataset fixes an algebra `A` (real numbers with real functions). By the universal
property of the free algebra there is exactly one *homomorphism* of `Σ`-algebras

```
eval : T(Σ, X) ──▶ A
```

sending each formal term to the function it computes. This map is the bridge
from syntax (`x + 1`) to semantics (the function `x ↦ x + 1`).

Free ⊣ forgetful: `T(Σ, ·)` is left adjoint to the forgetful functor from
`Σ`-algebras to sets. The unit of this adjunction is "regard a variable as a
term"; this is precisely why *any* choice of meaning for the variables extends
uniquely to a meaning for every term.

**All of the waste lives in the kernel of `eval`.** The kernel is the set of
pairs of terms that mean the same function:

```
ker(eval) = { (s, t) : eval(s) = eval(t) as functions }
```

`x + 1` and `1 + x` are in it. `sin(x)² + cos(x)²` and `1` are in it. Every pair
in the kernel is *redundant work*: if you evaluate both, you have paid twice for
the same information. The quotient `T(Σ, X)/ker(eval)` — the **coequalizer** of
the two projections — is the set of *distinct behaviours*, which is what the
search should really be exploring.

That single observation motivates three of the optimisations below:

| Framing | Concrete optimisation |
|---|---|
| Kernel of `eval` is waste | structural hashing + de-duplication **[implemented]** |
| Coequalizer = distinct behaviours | semantic hashing, e-graphs / equality saturation **[planned]** |
| `eval` is a homomorphism | evaluate shared sub-terms once; cache sub-term columns **[planned]** |

**The trade-off curve is an antichain.** Order formulas by two criteria:
error (lower is better) and complexity (lower is better). This is a *product
order*. The useful answers are the maximal elements — an **antichain**, the
Pareto front. Anything dominated by another point is strictly useless and need
not be stored or bred from. Keeping an archive of the front is therefore not
bookkeeping, it is the search's memory of "what is still worth exploring".

**Mutation and crossover are endomorphisms.** The operators act on `T(Σ, X)`.
They are *random*, not structure-preserving, which is why the population drifts.
Two consequences:

* because operators act on *syntax*, they can easily produce semantically equal
  terms (walking straight into the kernel again) — hence de-duplication;
* because fitness is measured in *semantics*, the operators are "blind": this is
  the gap that semantic operators (below) try to close.

**Simplification is a rewriting system and a proof obligation.** The engine has
two relations with different jobs:

* **`expr::simplify` — the sound normal form (N_core).** It is used for scoring,
  de-duplication and CSE. Every rule is value-preserving on IEEE-754 values,
  including `NaN`, `±inf` and signed zero; a rule that needs a side condition is
  applied only when the non-relational definedness/range analysis
  (`expr::analyze_total`, O(nodes)) proves it. The rules are: constant folding
  when the result is finite; `-(-x) → x`; `x + -0 → x` (and `x + +0 → x` only
  when `x` is provably non-zero); `x - +0 → x`; `x - x → 0` only when `x` is
  finite; `x * 1 → x`, `x / 1 → x`, `pow(x,1) → x`, `pow(x,0) → 1`;
  `x / x → 1` only when `x` is finite and non-zero; `0 * x → ±0` only when `x`
  is finite with a known sign (the sign follows `x`); and branch pruning for a
  constant `If` condition. `Add` and `Mul` children are ordered by a total
  structural key (`op index`, value bits, arity, children, block definition),
  so `a+b` and `b+a` share one normal form. There is **no** associativity,
  distributivity or affine re-association: f64 `+` and `*` are not associative,
  and those rules belong to display only.
* **`expr::simplify_display` — the display relation (R_approx).** It adds affine
  normalisation (`x/1.1839 → 0.8447*x`), branch pruning and tolerance-based
  identity absorption for a readable printed equation. It may change a value at
  an IEEE edge case and is **never** used for scoring, dedup, CSE or a
  checkpoint hash.

The sound core terminates (every rule either shrinks the tree or folds it) and
is confluent on its guarded fragment: it is applied bottom-up in one pass, the
commutative orientation is a total order, and the result is idempotent
(`simplify(simplify(t)) = simplify(t)`). The tests exercise idempotence,
critical pairs, a 10k-tree differential corpus over edge values, and a 10k-tree
soundness/precision check of the analysis. Equality saturation with an e-graph
would compute a larger quotient by searching the theory directly **[planned]**.


---

## 2. What the literature says

### 2.1 Constants are the biggest single lever

Random constants almost never land on the right values; the shape can be right
while the numbers are hopelessly wrong. The standard fix is to treat the leaves
as the parameters of a nonlinear least-squares problem and solve it:

* **Levenberg–Marquardt / Gauss–Newton** — the workhorse. Benchmarking eight
  constant-optimisation schemes over ten problems, dos Reis, Caminha & Penna
  (2024) report mean squared error ≈ **117 with no optimisation** versus ≈ **6.5
  with Levenberg–Marquardt**, and conclude that "symbolic regression without
  optimisation does not converge". Kommenda et al. (2013) report the same
  direction at a modest per-evaluation cost.
* **Linear scaling** (Keijzer 2003/2004) — solve `y = a·f(x) + b` in closed form
  with two dot products. Nearly free, and it "relieves the search from
  coefficient learning" (Chen, Xue, Banzhaf & Zhang, GECCO 2023). Best
  accuracy-per-unit-effort trick there is.
* **Ephemeral random constants** — random constants at each leaf. Cheap, weak;
  best used as seeds for the methods above.

### 2.2 Semantic operators

Pawlak, Wieloch & Krawiec (IEEE TEVC 2015) propose **semantic backpropagation**:
decompose a tree into a sub-program and its context, compute the *desired*
semantics of the sub-tree, and replace it with the library member closest to that
target. Reported: shorter programs and significantly lower test error than
forward-propagation operators. **Geometric semantic operators** (Moraglio,
Krawiec & Johnson, PPSN 2012) guarantee the offspring lies between the parents in
semantic space, smoothing the landscape — at the cost of heavy bloat, so they
need slack control. Survey: Vanneschi, Castelli & Silva (GPEM 2014).

### 2.3 Multi-objective search

For two objectives, **NSGA-II** (Deb et al. 2002) — fast non-dominated sort plus
**crowding distance** — is still the sweet spot. Two cheap additions matter:

* **ε-dominance** (Laumanns, Thiele, Deb & Zitzler 2002): treat errors within a
  tolerance as equal. This bounds the archive, removes near-duplicate error
  levels and stops the front filling with numerically-equivalent variants.
* **ParetoPG** (Smits & Kotanchek 2005): exploit the front to accelerate the
  search directly.

Many-objective variants (NSGA-III, MOEA/D) only pay off with three or more
objectives.

### 2.4 Bloat control

Bloat multiplies evaluation cost and hurts generalisation. The best-return,
lowest-risk options (Luke & Panait 2006) are:

* **lexicographic parsimony pressure** — pick on fitness, break ties by size;
* **double tournament** — first tournament on fitness, second on size;
* **ALPS / age-layering** (Hornby 2006) — new material competes only within its
  own age layer, which also fights premature convergence.

All three change only the selection step; no new tuning parameter is introduced.

### 2.5 Strong ideas from other systems

* **Linear-tree encoding + cached sub-trees** (Burlacu, Kronberger & Kommenda
  2020) — cache a sub-tree's output so re-evaluation after a local change touches
  only the path to the root.
* **Simplification rules, per-operator complexity weights, warm starts**
  (Cranmer 2023) — restart from a saved front rather than from nothing.
* **FFX** (McConaghy 2011), **SINDy** (Brunton, Proctor & Kutz 2016, PNAS) —
  cast the problem as *sparse regression over a fixed library*; selection becomes
  convex and cheap. Excellent when a sensible library exists; weak otherwise.
* **AI Feynman** (Udrescu & Tegmark, Science 2020 / NeurIPS 2020) — use
  dimensional analysis, symmetry, separability and modularity to *decompose* a
  hard multivariate problem into small univariate ones before searching.
* **Hash-based best-first search** (Kahlmeyer, Giesen et al., IJCAI 2024) and
  **MCTS with sub-tree reuse** (Kamienny et al., ICML 2023; NeurIPS 2025) —
  credit partial expressions so the same sub-expression is never recomputed.

### 2.6 Where the state of the art stands

**SRBench** (La Cava et al., arXiv:2107.14351) evaluates 14 symbolic-regression
and 7 machine-learning methods on 252 problems and reports that *genetic
programming with nonlinear least-squares constant optimisation plus parsimony*
remains the most accurate family on noisy, real-world tasks. Neural and
reinforcement-learning methods (DSO; EQL) are strongest at exact recovery on
synthetic data. The practical conclusion for this engine: keep the GP core,
invest in constant optimisation, parsimony and the front — and use neural or
library methods only to *seed* or *pre-process*.

---

## 3. What this engine does now

**[implemented]** — all of the following are in the code and covered by tests:

| Change | Why |
|---|---|
| Adjoint-based **Levenberg–Marquardt** constant fitting | One backward sweep gives the whole Jacobian: O(nodes) per row, independent of the number of constants. An undamped Gauss–Newton polish reaches machine precision on well-conditioned fits. |
| **Sound normal form** in scoring/dedup/CSE, **affine normalisation** in display | `simplify` preserves every IEEE value (including NaN/±inf/±0) and applies guarded cancellations only with a definedness proof; `simplify_display` keeps the readable affine forms. Smaller printed forms *and* deterministic dedup keys. |
| **ε-dominance** archiving | Removes numerically-equivalent, larger expressions from the front. |
| **Structural hashing + de-duplication** | Never evaluate two identical candidates in a generation. |
| **Lexicographic parsimony pressure** | No size-penalty coefficient to tune; bloat is controlled at selection time. |
| **Parallel islands** | Islands are independent, so they evolve on separate threads. |
| **Parallel fit and score** (`--threads`, #463) | Inside an island, variation draws every offspring serially from the island RNG. The constant fits and scores of the batch then run on a pool of `std::thread::scope` workers, and the results are committed in draw order. Neither the fit nor the score touches the RNG, so the archive, populations and RNG states are bit-identical for every thread count. |
| **Convergence / time-budget stopping** | Stop when there is nothing left to gain, or when a caller's deadline arrives. |

### 3.0 Constants are fitted to the scoring loss

The constants of a candidate are fitted against the **configured `--metric`**,
not always against squared error (issue #117). The objective that ranks the
front and the objective that moves the constants are now the same wherever that
is mathematically well posed:

| metric | fitting strategy |
|---|---|
| `squared`, `aic`, `aicc`, `bic` | the exact historical Levenberg–Marquardt least-squares path, bit for bit, unless a damped-phase `JᵀJ` diagonal is below the solve's absolute `1e-12` floor (#990). That floor freezes such a constant (a divisor near `1e6` has a column of about `x²/c²`), so a second LM run then continues from the historical result with the floor and the pivot limit scaled by `min(Aᵢᵢ, 1)`. It accepts only steps that lower the SSE, so the fit is never worse than the historical one. The IRLS arms below keep the historical run for every weighted solve. Trial constants stay clamped to `[-1e6, 1e6]`, so every trial of a constant that starts outside the box lies on its edge |
| `absolute` | IRLS with weights `1 / max(|r|, 1e-6)`, each weighted solve on the same LM/QR solver; `--fit-irls` (#611) selects the nested rounds or the reweighted L1 schedule |
| `implicit_residual` (#396) | on an `--implicit` sample the target is 0, so `Σ w|f| / Σ w` is the `absolute` objective: the same L1 IRLS arm, scored by the finite residual (`score_with_constants` and `score_weighted` share the `absolute` branch). The level-set metric `implicit` keeps its own fit, `implicit::fit` |
| `implicit` (#398) | `implicit::fit`: Levenberg–Marquardt on the signed geometric residual `f/||∇f||`, CPU `f64` only (no device arm; the measured cost is allocation, not arithmetic). `fit_weighted_metric` routes it there for every caller. The tree is flattened once per fit and per score, the constants are swapped in place per probe, and the Jacobian costs three sweeps per row (a directional difference of the constant adjoint along the unit normal, `ε = 1e-6·(1 + ||p||∞)`) instead of `1 + 2p` |
| `log_squashed` | IRLS with weights `1 / (1 + r²)`, the derivative of `ln(1 + r²)` |
| `auc`, `log_loss`, `brier`, `hinge` | logistic IRLS on the two-class label, with the model output as a logit; `auc`/Brier/`hinge` use the smooth logistic surrogate and the configured metric accepts or rejects each step. For `log_loss` the surrogate **is** the metric: Newton/Fisher scoring on `Σ ln(1 + exp(-t·p))` with `q(1-q)` row weights. Brier's probability optimum is the same logit `ln(n₊/n₋)` and the exact Brier value is the gate |
| `hinge_ordinary` | the logistic IRLS rounds while they lower the hinge, then majorise-minimise (MM) rounds for the rest of the round budget `clamp(iters, 1, 16)` and one final MM solve. With `z = 1 − t·p` and `a = max(|z|, 1e-6)` at the current constants, `max(0, z) ≤ (z + a)²/(4a)`, tight at the current point: an MM round is weighted least squares to the target `t(1 + a)` with weight `1/(2a)`. Every round is kept only on a strictly lower hinge, so the arm is never worse than the logistic rounds alone |
| `hinge_squared` | generalized Gauss-Newton: `max(0, 1 − t·p)² = (p − t)²` on the active rows `t·p < 1`, so a round is weighted least squares to the target `t` with weight `[t·p < 1]`, re-derived every round; the same round budget and final solve, every round kept only on a strictly lower squared hinge |
| `log_loss` with `--fit-strategy gpu` (#234) | the same Fisher scoring in the batched kernel (uploaded label sign, `q(1-q)` weights, `t/q` pseudo-response, `softplus` trial objective, `ln det Ã` gate). The exact CPU `f64` log-loss judges every proposal and refits every finalist; since #289 the **fitness** is native too (log_loss/Brier/hinge), so the search no longer pays a CPU rescoring pass |
| `hinge`, `hinge_ordinary`, `hinge_squared` with `--fit-strategy gpu` | the same schedules in the batched kernel on the uploaded label sign (fit codes 6-8): `hinge_squared` Gauss-Newton steps with the active set re-derived at every assembly; `hinge_ordinary` logistic Fisher steps until the first rejected trial, then MM steps with two true-hinge Armijo halvings and an MM `f64` polish; `hinge` the logistic Fisher step. The kernel's loss statistic and every trial are the configured hinge form, the device scorer ranks on it, there is no per-candidate host gate, and finalists are refit by the CPU arm above. A single-class sample is labelled `single_class` and never fitted. See `gpu-backend.md`, section "Hinge on the batched kernel" |
| `signed` | squared fit, then a **constrained least-squares projection** onto the zero-mean-residual manifold in exact `f64` (see §3.0.1); the coordinate polish runs only when the projection is declined |
| `correlation`, `correlation_signed` | exact analytic gradient and Gauss–Newton curvature of `ρ` with weighted centred moments; an affine-in-constants tree uses the closed-form weighted least-squares/rank-one GEVP optimum, and an outer `a·T+b` gauge is frozen and renormalised. Degenerate variance scores exactly `1.0` |
| `rank_correlation`, `median`, `maximum`, `interquartile` | squared fit, then a deterministic coordinate polish on the configured metric (no least-squares normal equations exist for rank/order statistics) |
| `slope` (#236) | squared fit, then IRLS on the first differences of the sample's slope pairs, then the coordinate polish on the pair slope. A pair `[a, b]` gives the row `√u·(∇f_b − ∇f_a)` with response `√u·g`, `g = (f_b − f_a) − (y_b − y_a)` and `u = 1/max(|g|, 1e-6)`; `min(iters, 4)` rounds of damped LM sweeps take two halvings judged on the true slope sum, and four undamped steps with one halving follow (`fit::slope_irls`). The squared fit sets the **level**: a constant that only shifts every prediction has a differenced column of exactly zero, so its step is zero and it keeps the squared-fit value. Kept only on a strictly lower slope |
| `slope` with `--fit-strategy gpu` (#236) | the same squared start and the same IRLS in the batched kernel (fit code 9) on the consecutive rows of the resident sample, `f32` rounds and an `f64` polish; the kernel returns the incoming constants unless its answer is strictly lower on the `f64` slope sum. The device scorer ranks on slope, and finalists are refit by the CPU arm above. Only a sample whose slope pairs are its consecutive rows is admitted. See `gpu-backend.md`, section "Slope on the batched kernel" |
| `rank_correlation`, `rank_correlation_signed` with `--fit-strategy gpu` (#230, signed: #231) | the same squared start and the same polish on the device: segmented radix sort, exact integer rank sums, first-improver ladder; `rank_correlation_signed` scores `1 − ρ` and can never accept a reflected model or an SSE/`|ρ|` proxy (#231); the fitness and the finalist refit stay on the CPU |
| `median` with `--fit-strategy gpu` (#226) | the same squared start and the same ladder on the device: a segmented radix sort of the `|r|` bit patterns selects the exact `f64` median, two middle values averaged for even `n`; every trial is scored on that median, never on SSE. Fit-only: the fitness and the finalist refit stay on the CPU. Needs `n >= 4096` rows (the measured cost-model crossover) |
| `interquartile` with `--fit-strategy gpu` (#232) | the same squared start and the same ladder on the same sort, averaging ranks `[⌊n/4⌋, ⌊3n/4⌋)` of `|r|` (all rows below `n = 4`) — the window is by rank, so a repeated boundary value cannot change it. Every trial is scored on that window mean, never on SSE. Fit-only, `n >= 4096` rows, and the score agrees with the CPU to `1e-12` relative (a fixed tree reduction, not bit-identical like the median) |
| `maximum` with `--fit-strategy gpu` (#227) | the same squared start, then the **exact one-dimensional minimiser per constant**: with `rᵢ(δ) = aᵢ + bᵢ·δ` and the exact adjoint, the level `t` is attainable iff `max loᵢ <= min hiᵢ`, so a bisection on the error level `t ∈ [0, J(c)]` (at most 32 rounds, `1e-9` relative) finds the exact coordinate minimum with no step ladder. Steps are accepted only on a strictly lower exact `max |r|`, and every finalist keeps `min(J_device, J_cpu_polish)` with zero tolerance. Fit-only: the fitness and the finalist refit stay on the CPU. Needs `n >= 512` rows (the floor); the cost model prefers the device above about 3 300 / p rows (#733) |
| information criteria | least squares for the constants, with the parameter penalty applied at scoring time |

The correlation family is no longer a squared fit plus polish (issue #224).
For `ρ = S_fy / √(S_ff·S_yy)` the fit uses the exact gradient
`∂ρ/∂c_j = B_j/√(S_ff S_yy) − ρ·A_j/S_ff` and the `y`-free Gauss–Newton matrix
`H_jk = (C_jk − A_j A_k/S_ff)/S_ff`. A free `a·T+b` pair is an exact
two-dimensional null space; the outer pair is frozen at `a = ±1, b = 0`, which
removes it without losing a shape direction. A tree affine in every constant
uses the closed-form weighted least-squares optimum (the rank-one GEVP), and a
constant prediction or target scores exactly the metric's worst value `1.0`,
matching `metrics::correlation`. The remaining polish metrics are monotone too:
the squared pre-fit runs on a clone, so a polish that finds no improvement keeps
the incoming constants.

Every strategy is deterministic, uses the same adjoint/Jacobian and QR solve,
and writes a trial back only when the configured loss improves. `squared`
results are bit-identical to the pre-#117 engine (`tests` pin the constants and
SSE). The weighted normal equations now scale **both** the Jacobian and the
residual by `sqrt(w)`; before this change the weighted fit mixed a weighted
Jacobian with a half-weighted gradient, which is corrected as part of the same
work.

#### 3.0.0 The `absolute` schedule: `--fit-irls` (#611)

`--fit-irls nested|reweighted|reweighted-final` (default `nested`) picks the schedule of the CPU constant fit for `absolute` and `implicit_residual` inside the search.

| value | schedule |
|---|---|
| `nested` | today's IRLS (`irls_rounds`): up to 4 rounds, each a weighted LM at the round-start weights and kept only on a strictly lower MAE, then a final weighted solve with `max(--fit-iters, 4)` trials |
| `reweighted` | one LM over the true L1 loss `Σ w|r|`, the CPU twin of the device kernel: weights `w / max(|r|, 1e-6)` rebuilt at every assembly, trials judged on the true loss with up to two halvings, damping carried across rounds, then up to 4 undamped steps with one halving. About half the row passes of `nested` |
| `reweighted-final` | `reweighted`, then the final weighted solve of `nested` at the weights of the end point, kept only on a strictly lower MAE |

Both non-default values change the fitted constants, so the setting is saved in the checkpoint and a resume refuses a different value. It is read only inside the search's candidate fit (`fit_constants_with_iters`): the CPU search then rebuilds the reported archive through the exact band refit (`--refit-band`) on `nested` IRLS, warm-started from the carried constants, so every reported member is a `nested` refit. The finalist refit, the CPU fallback refits, the host gate, the walk-forward refits and direct `fit::*` calls stay on `nested`. Other metrics ignore the flag (a note is printed); `--fit-iters 0` runs no fit. Both schedules are deterministic and independent of `--threads`. `--json` reports `search.fit_irls` and `fitting.irls_reweighted`, `--fit-report` prints the count, and `cpu_bench --mode metric --fit-irls` and `rcsr-bench --fit-irls` measure and A/B them.

#### 3.0.0a Comparison and `if` thresholds: `--fit-thresholds` (#1024)

A constant that is an operand of a comparison (`greater`, `less`, `greater_or_equal`, `less_or_equal`, `equal`) or sits in the condition of `if` has a zero adjoint almost everywhere, so the LM never moves it. It keeps the value the variation gave it. `--fit-thresholds` (default off, a saved search setting) adds an exact 1-D search for these constants after the LM iterations.

Which constants. A `Const` qualifies when its parent is a comparison and the other operand reads an input (`greater(x, c)`, `greater(c, x)`), or when its parent is `sub` or `add` whose other operand reads an input and whose parent is a comparison against a constant or the first child of `if` (`if(c - x, a, b)`, `greater(x + c, 0.5)`). At most 2 constants per tree are fitted, in pre-order; the rest keep their value. A constant under an aggregate, a custom block or a meta operator never qualifies.

The search. The loss is piecewise constant in `c` and changes only where the compared quantity crosses its bound, at `c = bound_sign * k + scale * x_i` for the operand values `x_i`. The operand subtree is evaluated once on the fit rows, the finite breakpoints are sorted with `total_cmp` and the midpoints between consecutive distinct breakpoints are the candidates. A level scores at most 64 midpoints (every `ceil(k / 64)`-th of the `k` in its range), plus the start value. The next level narrows the range to the midpoints between the neighbours of the best one and repeats until every midpoint of the range is scored, so the best midpoint of the whole range is found when the loss has a single basin. A range of `k` midpoints shrinks to at most `2 * ceil(k / 64) - 1`, so there are about `log32(m / 64) + 2` levels: at most 3 levels and 192 evaluations per threshold and round for up to 65,535 midpoints (65,536 fit rows), 64 evaluations for 64 midpoints or fewer. A tree costs at most 2 thresholds times 2 rounds of that. The loss is the one the constants are fitted on: the weighted residual sum of squares for the squared family and for `--fitness pnl` (constants are fitted on squared error, see 3.5), the configured metric otherwise. The start value is kept unless a candidate is strictly better, ties keep the start, then the smaller absolute threshold. There is no RNG: the result is a pure function of the tree, the fit rows and the loss.

How a cut is scored. For the squared family the tree depends on `c` only through one decision per row: the comparison (1 or 0, NaN for a NaN operand) or the `if` condition. Once per round and threshold the tree is evaluated twice with that decision forced (the comparison replaced by `1` and by `0`, or `if` replaced by its first and by its second branch), and the squared term of every row is kept for both sides. A cut `t` is then scored as the sum, in row order from `0.0`, of the term of the side the row takes: the same `x - t`, `t + x` or direct comparison as the tree, and `> 0` for `if`. These are the same f64 additions in the same order as the full evaluation, so every objective has the same bits and the search path, the constants and `threshold_moves` do not change. Rows where the comparison is NaN for every cut (a NaN operand or bound) take their term from the unforced tree; zero-weight rows are skipped as before. A cut costs one pass over the rows with no tree evaluation. Full evaluations remain for: the start objective, the objective after a refit and the LM refit; a metric outside the least-squares family; any length mismatch (rows, weights, operand); a threshold in a shape outside the three forms (direct comparison, comparison of `x +- c` against a constant, `if` on `x +- c`). Per row, the unforced prediction is used on NaN-operand rows under a comparison, and on all rows when the bound is NaN. Each forced tree is evaluated on columns gathered for that tree (the SoA evaluator when it compiles, the row walk otherwise), which agree bit for bit with the full evaluation.

After a threshold moves, the LM runs once more on a copy so the other constants follow the new partition; the copy is kept when its loss is not worse. At most 2 rounds of search and refit. A tree with no qualifying constant, an operand with fewer than 2 distinct finite values, a non-finite loss at every candidate and `--fit-iters 0` leave the tree untouched, and the fit value is returned bit for bit.

Where it runs. Inside `fit_weighted_strategy_metric` (the search fit and the prune refit) and in the exact finalist refit (`refit_exact`). With the flag on, `gpu_fit_plan_reason` rejects a tree with a qualifying constant (`GpuFitReject::ThresholdConstant`), so it takes the exact CPU arm and the ledger counts it under the fallback cause `threshold_constant`; the device never fits these trees. The development log reports `fit.threshold_moves`, the thresholds moved since process start, only with the flag. Without the flag nothing changes.

#### 3.0.1 Signed bias: a projection, not an optimiser (#228)

`signed` scores `J₀(c) = |Σ wᵢ rᵢ| / Σ wᵢ`, the absolute weighted mean residual.
It is a norm of an affine functional of the residual, and that has three
consequences no optimiser can escape:

1. **The optimal set is a manifold.** Wherever the weighted mean residual is
   representable in the constants, `Σ wᵢ rᵢ = 0` is one equation in `p`
   unknowns: the minimiser set is `p − 1` dimensional and every point of it is
   a global minimum at value exactly 0.
2. **The gradient carries no direction along it.** Away from the kink the
   subgradient is the single vector `(σ/W)·Σ wᵢ gᵢ`; orthogonal to it the
   objective is exactly flat, so first-order optimality certifies nothing.
3. **Strict-improvement descent stops dead.** A polish that accepts only
   `score < best` cannot move from 0 to 0, so it halts at the *first* manifold
   point it reaches, and the constants it reports are an artefact of the
   squared start.

The arm therefore **constrains instead of optimising**. From the squared fit it
solves

```text
min_δ  ‖W^{1/2}(r + Jδ)‖²      subject to   Σ wᵢ (rᵢ + gᵢᵀδ) = 0
```

through its KKT system, with two right-hand sides on the *same* SPD normal
matrix `M = JᵀWJ` (`c = Σ wᵢ gᵢ`, `s = Σ wᵢ rᵢ`):

```text
[ M   c ] [ δ ]   [ −JᵀWr ]
[ cᵀ  0 ] [ μ ] = [ −s    ]
```

```text
δ = δ₀ − μ·M⁻¹c,   δ₀ = −M⁻¹JᵀWr,   μ = (s + cᵀδ₀) / (cᵀM⁻¹c)
```

That is one assembly pass, one undamped Cholesky factorisation and two
substitutions — **two passes, no generic optimiser, no step-size search, no
randomness**. On an affine tree (every constant enters linearly) the step is
the exact constrained minimiser, so `|Σ wᵢ rᵢ|` lands at its `f64` rounding
scale in one round; the second round exists only for nonlinear trees, where the
constraint is linearised.

**What "exact zero" means.** The objective is a sum, so the arm never claims
bit-identical constants. It certifies `Projected` when the achieved objective is
at or below `4·κ·u·(Σ wᵢ(|predᵢ|+|yᵢ|) + Σ wᵢ|rᵢ|) / Σ wᵢ`, where `u` is the
`f64` unit roundoff and `κ` is the measured conditioning of the normal matrix
(capped at `1e6`): every residual is a rounded difference of two `f64`
magnitudes, and the constants themselves come from an `f64` solve. The numerator
is accumulated with Neumaier compensation, so the `n`-term summation bound is
not part of the floor. On the well-conditioned fixtures the certified bias is
`~1e-16 · max|y|`; on a near-collinear design it is `κ` times larger, and if it
cannot be certified at all the outcome is `not_converged` with the improved
constants kept.

**The degeneracy is reported, not hidden.** If no constant moves the mean —
`Σ wᵢ gᵢ = 0`, or `c` outside the range of `M` — the projection cannot exist.
The bias is then a property of the *shape*, and the arm declines, keeps the
starting constants and labels the outcome `unidentifiable`; the objective it
returns is the residual bias of the model, never a substituted loss. A singular
normal matrix is labelled `ill_conditioned`, a non-finite weight, prediction,
residual or derivative `non_finite`, a tree without constants `no_constants`,
and a nonlinear tree that exhausts its rounds `not_converged`. The labels are
counted by `--fit-report` (`# fit: signed projection [...]`) and are pinned in
`tests/signed_gpu.rs`.

**The tie-break, and why zero scores are not a bug.** Among zero-bias constant
sets the arm returns the one closest to the squared fit in the `M` metric — for
affine trees, exactly the least-squares optimum subject to zero bias. So the
tie-break is *minimum SSE on the manifold*, it is closed-form, and it is
reproducible. It is **not** a ranking signal: once several candidates sit at
exactly 0, selection falls back to the deterministic complexity/parsimony order,
as it always has for equal scores. Do not read a `signed` front as
"discriminating" when the top of it is all zeros.

**Weights.** The constraint is the *weighted* mean `Σ wᵢ rᵢ = 0` with the raw
weights, matching `metrics::score_weighted`, and a zero-weight row is invisible
to both the fit and the bias, so the weighted manifold is a different manifold
from the unweighted one.

**`--no-fit`.** `--fit-iters 0` (and `--no-fit`) returns before any arm runs:
the constants are untouched and the reported value is the exact objective at
the generated constants.

**On the GPU.** The device's only role in this arm is the warm start: the
batched LM kernel proposes constants, and the exact `f64` projection then
completes them on the host and decides what is kept
(`fit::fit_batch_verified(..., Metric::Signed)`). The gate is metric-aware — a proposal is accepted when
the exact `|Σ wᵢ rᵢ| / Σ wᵢ` is finite and no worse than the start, never on SSE,
because a projection onto the manifold *raises* SSE. A backend that answers a
signed request with a squared proposal is declined by construction
(`BatchedFitter::fit_batch_metric`), which is the difference between "the
device cannot do this" and "the device quietly did something else".
The search defers the fit under `--fit-strategy gpu --metric signed`: the
squared device LM is the warm start of the CPU arm (`fit_loss(signed)` is the
squared objective), the exact `f64` gate projects every proposal, and a
non-identifiable model goes to the CPU arm, which runs the polish. Scoring is
the native signed objective, so the ranking is the configured bias.

**Measured (#228).** `cargo test --release --test signed_gpu signed_cost_model
-- --ignored --nocapture`, `n = 20 000` rows, `--fit-iters 8`, on a shared
development machine (indicative, not a quiet-box number). The old path is
measured as a *proxy*: a metric that still runs the coordinate polish pays the
same `min(iters,12)·p·6` full-row probes on the same tree, and `maximum` costs
`O(n)` per probe exactly like `signed`.

| p | squared fit | new signed arm | of which projection | polish proxy (old path) | arm vs old |
|---:|---:|---:|---:|---:|---:|
| 2 | 17.2 ms | 22.9 ms | 4.7 ms | 44.5 ms | 1.9× |
| 3 | 60.1 ms | 70.1 ms | 6.4 ms | 230.3 ms | 3.3× |
| 4 | 110.1 ms | 125.3 ms | 11.2 ms | 824.6 ms | 6.6× |
| 8 | 162.8 ms | 238.6 ms | 56.8 ms | 3 648.3 ms | 15.3× |

Quality on the same fixtures: the arm never *worsens* the bias (exact
dominance), it repaired a squared fit that left `5.85e-13` (p=2) to
`1.28e-16`, and on the hardest fixture (p=8, near-collinear basis) it cut
`4.37e-4` to `1.08e-8` and reported `not_converged` — two rounds were not
enough, and the arm does not pretend otherwise. The polish proxy in that case
cost 15× the whole arm and left the bias at `4.37e-4`.



The fitted loss is reported in `--json` under `fitting` (`loss` names the
objective, `value` is the best fitted training loss). A non-smooth metric whose
polish cannot improve on the squared fit keeps the squared constants and the same
reported score.

The rank polish uses the **exact integer** form of Spearman's ρ internally
(twice-centred average ranks, `i128` sums) on both the CPU and, when
`--fit-strategy gpu` is selected, the device. That form agrees with the
f64 Pearson-on-ranks value to a few ulps; it is used for the accept/reject
decision because it is order-independent, which is what makes CPU and GPU
trajectories identical. The *reported* score is still produced by the metric
implementation (`metrics::score_weighted`) on the fitted constants, and every
finalist is refit by the exact CPU arm before reporting. See
[`gpu-backend.md`](gpu-backend.md#exact-rank-correlation-fitting-issue-230) for
the pipeline, fallback labels and the measured 4–11× polish speed-up at
`n = 5k…154k`.

For `rank_correlation_signed` (#231) the same stage scores `1 − ρ`, so the
direction matters: a reflected model scores `2 − score(f)` instead of the same
value, and the gate rejects it. The orientation is a single sign on the shared
integer sums — no second kernel, no extra sort — and the proposal gate compares
the **exact** oriented score, never SSE and never `|ρ|`. A proposal that is
worse in SSE but better in signed ρ is accepted; a reflection is not. See
[`gpu-backend.md`](gpu-backend.md#signed-rank-correlation-issue-231).

### 3.0.2 Worker threads: `--threads` (#463)

`--threads N` sets the worker budget (default: the CPU cores available to the process, which follows the affinity mask; `1` is the serial path). Islands share the budget: each gets `N / islands` workers, at least 1. The workers fit and score offspring, the generation 0 population, the screened refits and the final archive rescore.

The loop is three phases. Phase A draws candidates with the island RNG until the batch is full (complexity and duplicate checks run here). Phase B fits, simplifies and scores the batch on the workers; work is handed out one candidate at a time, so uneven fit costs balance. Phase C commits the results in draw order and drops any candidate whose fitted tree exceeds `--max-complexity`; the island then returns to phase A for the missing slots. Phase C is rare (simplification after a fit folds constants); `--dev-log` reports the count as `variation.post_fit_drops` and the wall time of phase B as `phases.phase_b` (summed over islands). Batches of cheap fits (under 2048 training rows) use one worker per 16 candidates at most, because spawning workers costs more than the fits.

`--threads` is not a saved search setting: a run checkpointed with `--threads 8` resumes with `--threads 1` to the same archive.

### 3.1 Measured results

Same seeds, same generations, same population; wall-clock on the development
machine (4 physical cores; details in §4). Errors are the best **training** error
reached (`squared` metric unless noted).

| Problem | Rows | Baseline error | Baseline time | Now | Now time | Generations used |
|---|---|---|---|---|---|---|
| `y = 3x² − 2x + 1` | 100 | 2.13 × 10⁻¹ | 9.91 s | **9.4 × 10⁻²⁰** | **2.83 s** | 50 / 400 |
| `y = sin(x₁) + x₂²` | 400 | 1.59 × 10⁻³ | 62.9 s | **5.7 × 10⁻²¹** | **44.9 s** | 180 / 500 |
| `y = e^{−0.4x}·cos(3x)` | 120 | 2.59 × 10⁻² | 12.0 s | **2.47 × 10⁻⁵** | 12.6 s | 155 / 400 |
| `y = 2x + 1` | 40 | — | — | **5.3 × 10⁻⁷** (rounding floor) | 1.8 s | 200 |
| `y = sin x` | 60 | — | — | **3 × 10⁻³⁰** | 2.2 s | 300 |

### 3.2 The constant-fitting budget

`--fit-iters N` sets the Levenberg–Marquardt budget for every candidate, and the
budget is honoured literally: `--fit-iters 0` (the same as `--no-fit`) performs
**no fitting at all** — no damped LM iteration, no IRLS/logistic IRLS round,
no coordinate polish, no undamped Gauss–Newton polish and no closed-form
least-squares solve under `--fit-strategy auto|linear` — so the constants stay
exactly as the tree was generated for every metric. Earlier
releases silently ran five steps per candidate under `--no-fit` (one forced LM
iteration plus a four-step polish); after the #135 fix the same daily-panel
search went from about 3 200 to 7 240 candidate evaluations per second. With the
default `--fit-iters 8` the fit is bit-for-bit unchanged.

The device fit kernel (`--fit-strategy gpu`) has a second budget on its squared
arm, `--fit-max-iters N` (default `4 x --fit-iters`, `0` means the default).
After `--fit-iters` damped trials it tests convergence (the Gauss-Newton model
drop at the current constants against `1e-3` of the loss) and continues the
same damped run while the test fails, up to `N` trials in all, before the
undamped polish. `--fit-iters` stays the cost knob: the damped work of one fit
is at most `N` trials, and `N = --fit-iters` runs no test and no extra trial.
The CPU fits and the other device arms ignore it. See
[the GPU backend](gpu-backend.md#batched-constant-fitting-issue-169).

Three effects are visible. First, **accuracy**: constant fitting turns
"approximately right" into "exact", which is why the errors drop by 13–20 orders
of magnitude on the first two problems. Second, **speed**: the third problem is
solved with 10⁻² → 10⁻⁵ error in the *same* time; the first is 3.5× faster
because the engine converges and stops early instead of burning all 400
generations. Third, **parsimony**: recovered formulas print as `1 + 2·x` and
`sin(x)` rather than as a hairball of nested divisions.

### 3.2 What is left on the algorithm side

Ordered by expected gain per unit effort **[planned]**:

1. **Column-oriented (SoA) evaluation with cached sub-terms.** Move the data
   matrix to one contiguous array per variable and evaluate node-by-node over
   whole columns, caching each node's column. Re-evaluation after a local
   mutation then touches only the path to the root. The evaluator is implemented,
   wired into the search and measured in §3.3; caching sub-term columns is the
   remaining step.
2. **Crowding distance** on top of ε-dominance, for a better-spread front.
3. **Node-level memoisation** across generations (a hash map from sub-term to
   column), which is the practical, incremental version of "quotient by the
   kernel".
4. **Semantic backpropagation mutation** (replace a sub-tree with the library
   member whose semantics is closest to the desired one).
5. **Warm starts from a persisted front**: save the archive and restart from
   it, so later runs begin with the best shapes found so far, rather than
   rediscovering them. (Pareto-front parent feedback *within* a run is
   implemented and measured in §3.2.1.)

### 3.2.1 Pareto-front parent feedback (#76)

The archive used to be write-only: updated every generation and read only to
decide whether an island was stagnant. A shape found on another island, or ten
generations earlier, survived only if its own lineage did.

Now, with probability **15%**, one of the two parents is drawn uniformly from
the current Pareto front instead of the island tournament; the other still comes
from the island. The draw is seeded, so a run remains reproducible. The front is
copied once per generation into the island threads (a small `Vec` of front
members), so the islands stay independent.

Measured on the known-truth suite (seed 1/7/42, full documented budget), off vs
on:

| seed | off | on | `pythagoras` R² at 0% / 1% / 10% (off → on) | wall |
|---|---:|---:|---|---:|
| 1 | 72/75 | **74/75** | 0.987 / 0.721 / 0.987 → **0.993 / 0.987 / 1.000** | 272 → 288 s |
| 7 | 72/75 | **75/75** | 0.955 / 0.962 / 0.957 → **0.998 / 1.000 / 1.000** | 263 → 278 s |
| 42 | 72/75 | **74/75** | 0.942 / 0.766 / 0.952 → **0.996 / 1.000 / 0.981** | 286 → 289 s |

`pythagoras` was the suite's only miss, and it is recovered in **7 of 9** cells
with the feedback versus **0 of 9** without. The cost is about 5% wall time.

This changes the default search trajectory, so it is a **quality change, not an
optimisation**: the exactness hashes from before this feature no longer apply to
a default run. `--no-front-parents` restores the previous trajectory exactly
(both pinned hashes hold with it), and a checkpoint records the setting and
refuses to resume across a change of it.

### 3.2.2 Front prune (#466)

The sound simplifier keeps code that is neutral only on the data, so a run that stops at the first exact hit can report an exact law wrapped in introns (`q1 ^ tan(if(exp(r), -0, q1))`). The prune removes them by measurement, after the generation loop and the full-data rebuild, on the CPU in f64. For each front member, in ascending error order, it builds every one-step replacement of an internal node by one of its children or by a constant (the mean of the subtree on the fit rows), refits the constants with the exact arm at `--fit-iters`, simplifies, and accepts the lowest-cost result whose error is at most `e0 + 1e-6 * (1 + |e0|)`, with `e0` the error of the member being pruned. It repeats on the accepted tree. Ties break on lower error, then pre-order position. There is no RNG, so the result is a function of the tree and the data and does not depend on `--threads`. Every accepted tree is scored on all training rows and the front is rebuilt with the canonical epsilon-dominance, so a smaller exact tree removes the bloated one.

The prune is off by default; `--prune` enables it. `--prune-rows N` (default 20000) fits on a deterministic subsample of a larger training set. Under `--fitness pnl` the subsample only refits constants; every candidate is scored on all training rows with the training book, because the P&L book is bound to those rows. `--prune-budget N` (default 20000) caps the candidate fits per run; `0` disables the pass. Without `--prune` the front is bit for bit the unpruned one. `--json` reports `prune.fits`, `prune.accepted` and `prune.seconds`; the development log `run_end` event and `--run-manifest` carry the same numbers and settings. The pass does not change the search trajectory or a checkpoint.

### 3.2.3 Book-space QD descriptor (#1084)

`--qd-descriptor book` (with `--fitness pnl` and `--qd` or `--qd-policy`) keys the quality-diversity archive by the log exposure and the log mean holding length of the long/flat book instead of variable usage and prediction skewness. The counts (long rows, flips, exits) come from `FitnessBook::regret_and_shape`, the reduction that already gives the regret, so a CPU-scored candidate gets its descriptor at the cost of a few integer sums and the archive reports `descriptor_fallbacks: 0`. `FitnessBook::regret` is that reduction with the shape dropped, so the regret bits do not move. A device-scored member carries no descriptor; the archive and the migration victim evaluate it once on the CPU with the same reduction (the archive caches it by structural hash), which is the cost the moments descriptor already pays on the device. Reading the kept device totals of #1082 instead would remove that pass; it is not done. Default runs and `--qd-descriptor moments` take the same code as before: the same descriptor calls, the same checkpoint bytes and the same `--json` keys. Whether the book cells improve the search is open: the issue's bench (book descriptor, plain search and `--qd-random` control, seeds 11, 12 and 13) is not run.

### 3.2.4 Epsilon-lexicase parent selection (#1023)

`--selection lexicase` replaces the island tournament, which compares one aggregate error, by semi-dynamic epsilon-lexicase [25, 26] on cases down-sampled per generation [27]. A formula that is best on some rows, symbols or time blocks then has a selection advantage even when it does not win the aggregate. Survivor selection stays generational with the elite, and the 15 % front draw stays in front of the island selection.

* Cases: `K = --lexicase-cases` (default 256, 2 to 4096). Under the metric fitness, `K` rows of the generation's sample, drawn with `generation_subset` and a salt of their own, so the case rows are a function of the seed and the generation and nest inside `--predictor-samples`. Under `--fitness pnl`, every `(group, time block)` run of the long/flat book with a positive hindsight bound; when there are more than `K`, `K` are drawn per generation the same way.
* Case errors: the metric's row loss on the case rows, or the sub-book regret `(B_c - net_c) / B_c`. The sub-book totals use the book's position rule (threshold, band, minimum hold) and the segment, lane and warp tree of `FitnessBook::totals` from the run's first row, so a run of a plain book totals as a separate book of its rows bit for bit (`case_totals_equal_separate_books`). They are computed in the `with_predictions` pass that scores the candidate and kept on the individual as `f32`; any new error drops them. The row losses are recomputed per generation by one pass over the `K` case rows per member; a row value depends on its own row only, so they are the bits of the fitness pass (`metric_cases_are_the_fitness_pass_row_losses`).
* Epsilon: per case, the median absolute deviation of the island's finite errors, once per generation. One selection draws the cases lazily in a random order with the island generator and keeps every survivor within epsilon of the best survivor on the case; it stops at one survivor. The final survivors are narrowed to the lowest complexity, then one is drawn uniformly. An island without a finite member falls back to the tournament of four.
* Cost: building the matrix is one pass over `K` rows per member (metric) or a read of the kept vectors (P&L); epsilon is `O(pop K log pop)` per island and generation; a selection is at most `pool x K` comparisons, usually far fewer because the pool shrinks with every case. `pop x K` above 2^24 and kept sub-book values above 2^28 (`islands x pop x sub-books`) exit 2.
* Determinism: no new draw happens outside phase A, and the case draw has its own salted stream, so a run is a function of the seed and does not depend on `--threads` (`lexicase_is_deterministic_and_independent_of_threads`). Nothing is added to the checkpoint except `lexicase_cases` off its default; a resumed member's sub-book errors are recomputed from its saved tree, so a resume equals the uninterrupted run (`tests/checkpoint.rs`).
* Scope: the CPU node path. `--gpu` exits 2 (the device returns no per-case errors; the metric device cases are #1169, the P&L ones #1031), a CUDA build without `--gpu` notes the reason and runs on the CPU, and `--variation postfix` exits 2. A metric without a per-row loss, a weighted sample, several targets and an implicit model exit 2.

Default, `lexicographic` and `afp` runs read no new field and draw nothing new. Whether lexicase improves the search is not measured: the bench and campaign-like comparisons of the issue are open.

### 3.3 Structure-of-arrays CPU evaluator (stages 1–2, wired)

**[implemented, wired into the search and measured]** — `src/eval_soa.rs`
compiles one expression to a flat postfix program and evaluates that program
over whole columns. It is the CPU counterpart of the postfix bytecode in
`src/gpu.rs`: the per-row pointer walk becomes one linear instruction stream
over a structure-of-arrays (SoA) buffer.

**Stage 2 wiring.** `search::eval_error` now compiles each candidate once and
evaluates its rows in batches. The sample is transposed to `cols[var][row]`
**once per sample** (per generation, and once for the test set), not once per
candidate, and the transpose is shared by every individual scored on it.
`Config::simd` selects the path; `--no-simd` forces the historical per-row
`expr::eval` walk. The flag is an escape hatch for debugging and A/B runs, not a
search setting: it is not saved in a checkpoint and a checkpoint written by one
path resumes under the other. Both paths are required to produce bit-identical
errors, so the choice cannot move the archive.

A tree with any operator outside the supported set below makes `compile` return
`None`, and **that tree** transparently falls back to the scalar walk. The
aggregates, meta operators, constraints, comparisons and user-defined blocks all
take this fallback. Multi-output samples (`Sample::ys`) and the implicit metrics
keep their own per-output fit/metric paths unchanged and do not use the SoA
kernel; the search's single-output, non-implicit fitness path does.

The API is deliberately small:

```rust
use rcsr::eval_soa::{columns, compile, eval_batch, eval_batch_into, eval_batch_scalar, Scratch, sse};

// cols[var][row], row-major inside each column.
let cols = columns(&x);                            // x[row][var] -> cols[var][row]
let program = compile(&tree).expect("supported tree"); // None => fall back
let mut out = vec![0.0; rows];
eval_batch(&program, &cols, rows, &mut out);        // column tiles, AVX if available
let mut scratch = Scratch::new();
eval_batch_into(&program, &cols, rows, &mut out, &mut scratch); // reuse the stack
eval_batch_scalar(&program, &cols, rows, &mut out); // portable SoA loop
let sum_sq = sse(&program, &cols, rows, &y);        // convenience
```

`compile` computes the postfix stream and its peak operand-stack depth once;
`eval_batch` allocates the tile stack once per call, not per row. `rows` is
clamped to `out.len()`, so zero rows and short buffers are safe. A row count that
is not a multiple of the tile size ends in a shorter tile, so any row count works.

**Supported operators.** Unary: `neg`, `exp`, `ln`, `abs`, `sqrt`, `sin`,
`cos`, `tan`, `sinh`, `cosh`, `tanh`, `logistic`, `step`, `gauss`, `square`,
`cube`, `floor`, `ceil`, `round`, `sign`. Binary: `add`, `sub`, `mul`, `div`,
`pow`, `min`, `max`. Ternary: `if`. This covers the whole default primitive set
plus `min`/`max`.

Everything else returns `None` from `compile` so the caller can fall back:
`mod`, `atan2`, `erf`, `erfc`, `asinh`, `acosh`, `atanh`, the comparisons and
logical operators, the constraint operators (`require`/`between`/`constrain`)
and the meta operators (`complexity`/`variables`/`constants`/`contains`/
`contains_op`).

**Domain guards.** The guards are copied from `expr::eval` verbatim:
`exp(a > 700) = +inf`, `ln(a <= 0) = NaN`, `sqrt(a < 0) = NaN`,
`div(|b| < 1e-12) = NaN`, `pow(negative, non-integer) = NaN`, `min`/`max`
propagate `NaN`, and `if` selects `cond > 0`. The tests compare every row of a
deterministic generated corpus against `expr::eval`; the measured maximum
relative difference is **0** (bit-identical) on the scalar and AVX paths.

**What vectorises.** The kernel is a column-tile interpreter. `compile` folds
the postfix stream into steps whose destination slot and operand sources are
fixed at compile time: an `Input` or `Const` leaf that feeds an operator is read
in place (a column slice or an immediate) and emits no step, so the value stack
is only `depth × TILE` doubles and `sp` is never tracked at run time. Each step
runs over a tile of `TILE = 64` rows in one loop; the dispatch is paid once per
tile, not once per four rows. On `x86_64` the loops are compiled under
`#[target_feature(enable = "avx")]` and selected at runtime with
`is_x86_feature_detected!("avx")`; the same source is the portable fallback. The
development CPU has AVX but no AVX2 and no FMA, so nothing requires either.
Nothing requires nightly.

Every per-row operation is `apply_unary`/`apply_binary`, the same `f64`
operations and guards as the scalar path, so the output is bit-identical to
`expr::eval` and to the previous four-row kernel, which stays as
`eval_batch_rows4` for the benchmark and the tests. Arithmetic, `div`, `sqrt`
and the `if` select auto-vectorise. The transcendental functions stay one libm
call per row: a vectorised approximation would change bits. A program whose
inputs are missing or shorter than `rows` takes the portable scalar loop, which
supplies the `NaN` rule.

`eval_batch_into(&program, cols, rows, out, &mut Scratch)` takes a
caller-owned `Scratch` (the tile stack); the search keeps one per worker thread
together with the prediction buffer, so scoring a candidate allocates nothing
once the buffers are sized. `eval_batch` allocates a scratch per call.

#### Measured: four-row AVX kernel vs column tile

`cpu_bench --mode eval --rows 20000,150000,1000000 --min-seconds 0.3`, one
thread, i7-3770K (AVX, no AVX2/FMA), run through the suite lock on a shared
host, so only ratios inside one run are evidence. `avx4` is
`eval_batch_rows4` (the previous kernel), `tile` is `eval_batch`. Times are µs
for one full pass. `tile/avx4` is `avx4 µs / tile µs`. The benchmark checks
every output bit-identical to the `expr::eval` walk.

| tree | rows | avx4 µs | tile µs | tile/avx4 |
|---|---:|---:|---:|---:|
| lin5 | 20000 | 131 | 40 | 3.27× |
| lin5 | 150000 | 992 | 411 | 2.41× |
| lin5 | 1000000 | 6683 | 4219 | 1.58× |
| trig9 | 20000 | 1453 | 1102 | 1.32× |
| trig9 | 150000 | 11378 | 7373 | 1.54× |
| trig9 | 1000000 | 75109 | 53999 | 1.39× |
| mix15 | 20000 | 3886 | 2506 | 1.55× |
| mix15 | 150000 | 21927 | 16918 | 1.30× |
| mix15 | 1000000 | 126990 | 112679 | 1.13× |
| mix25 | 20000 | 5037 | 3753 | 1.34× |
| mix25 | 150000 | 40180 | 28850 | 1.39× |
| mix25 | 1000000 | 247517 | 186271 | 1.33× |
| arith15 | 20000 | 921 | 160 | 5.75× |
| arith15 | 150000 | 8517 | 1762 | 4.83× |
| arith15 | 1000000 | 56065 | 11515 | 4.87× |
| trans13 | 20000 | 5649 | 2400 | 2.35× |
| trans13 | 150000 | 28178 | 16403 | 1.72× |
| trans13 | 1000000 | 252966 | 94811 | 2.67× |

Trees: `lin5` = `1.7*x0 + x1`; `trig9` = `sin(x0*x1 + 0.3) + cos(x2)`; `mix15` = `sin(x0*x1 + sqrt(abs(x2))) / (x1^2 + cos(x0))`; `mix25` = `mix15` plus `tanh(logistic(-x3)) * gauss(x4 + 0.7)`; `arith15` and `trans13` are the `cpu_bench` fit trees below. Trees with `sin`, `cos`, `exp` or `tanh` are bound by the libm calls, so they gain least.

Tile size: 64 rows is kept. `arith15` tile/avx4 at 20 000 / 150 000 / 1 000 000 rows was 5.75 / 4.83 / 4.87 at 64 rows, 6.22 / 3.79 / 3.11 at 128 and 6.71 / 3.32 / 5.86 at 256; `trans13` was 2.35 / 1.72 / 2.67, 2.05 / 2.16 / 2.21 and 2.01 / 2.72 / 2.20. The host is shared and the runs differ by load, so the choice rests on the 150 000 and 1 000 000 row `arith15` cells.

#### CPU benchmark fixture: `cpu_bench` modes (#472)

`cpu_bench` is the named fixture for CPU before/after numbers. It runs in one
process, reads no files and changes no engine code.

```sh
cargo run --release --bin cpu_bench -- --mode all --rows 20000 --tsv
```

| mode | what it measures | default rows |
|---|---|---|
| `eval` (default) | `expr::eval` walk, `eval_batch_scalar`, `eval_batch_rows4` (four-row AVX), `eval_batch` (column tile) on the 5/9/15/25-node trees plus `arith15` and `trans13`; one `tree` label column | 1000, 20000, 200000 |
| `fit` | `fit_weighted(.., 0)` (one SSE pass) and `fit_weighted(.., 8)` on `arith15` and `trans13` | 20000, 150000, 1000000 |
| `metric` | `fit_weighted_metric` on `arith15` for `squared`, `absolute`, `median`, `interquartile`, `rank_correlation`; `score_weighted` for `median` and `squared` | 20000, 150000 |
| `scale` | T scoped threads share the data, each runs its own `fit_weighted(.., 8)` and `eval_batch` jobs | 20000, 150000, 1000000 |
| `all` | the four above in turn | per mode |

Flags: `--rows LIST` (overrides every mode's default; `0` or an empty list exits
2), `--threads LIST` (`scale` only, default `1,2,4,8`, a value above
`available_parallelism` is skipped with a note on stderr), `--min-seconds S`
(per cell, default 0.3; `eval` keeps its 50 ms repetition batches unless set),
`--fit-iters N` (metric fits, default 8), `--tsv`.

Fixture. xorshift64 seeded with `0x9E3779B97F4A7C15`; 10 variables uniform in
[-2, 2); `y = 1.5 sin(x0 x1) + 0.7 x2² - 0.3 exp(0.2 x3) + noise` with noise
uniform in ±0.05. The `eval` mode keeps its own 5-variable generator so the
published table stays reproducible. Fixed trees, parsed from strings:

- `arith15`: `(1.1*x0 + 0.4*x1*x2) / (1.3 + x3*x3) - 0.2*x4` (4 constants)
- `trans13`: `1.5*sin(x0*x1) + 0.7*x2*x2 - 0.3*exp(0.2*x3)` (4 constants)

Timing. One warm-up, then the best of at least three runs, until
`--min-seconds` has passed (the 8-iteration fit and metric fits skip the
warm-up; the `scale` cells run once, as each cell is already many jobs).
`pass_mrows` is rows per second of the one-pass `fit_weighted(.., 0)`.
`scale` runs `max(8, 2_000_000 / rows)` fits and `max(8, 50_000_000 / rows)`
evaluations split evenly over T threads; the speed-up is against T = 1.

Hash. `hash` is FNV-1a 64 over the fitted constants' bits and the returned
score's bits. A later fitter change that must stay bit-identical keeps every
`fit` and `metric` hash. Two runs of the same binary print the same hashes. The
`squared` metric hash equals the `arith15` `fit` hash for the same rows.

##### Measured: full `--mode all --rows 20000`

Host: Intel i7-3770K (4 cores, 8 threads, AVX without AVX2/FMA), date
2026-11-01, load average 9.2 before and 9.1 after (shared host, other jobs
running), suite lock held. Read ratios, not absolutes.

| table | cell | value |
|---|---|---|
| eval | 5 nodes walk / SoA / AVX µs | 538.97 / 360.44 / 86.09 |
| eval | 9 nodes walk / SoA / AVX µs | 1436.40 / 1126.17 / 763.43 |
| eval | 15 nodes walk / SoA / AVX µs | 3142.44 / 2293.66 / 1633.46 |
| eval | 25 nodes walk / SoA / AVX µs | 6441.61 / 4604.90 / 3424.26 |
| fit | arith15: pass Mrow/s, 8-iteration fit s, hash | 11.13, 0.0976, `04a1faf819cb4481` |
| fit | trans13: pass Mrow/s, 8-iteration fit s, hash | 7.40, 0.0647, `959fcb4d6eed6507` |
| metric | squared fit s, hash | 0.0923, `04a1faf819cb4481` |
| metric | absolute fit s, hash | 0.2698, `0fa1072137284ea7` |
| metric | median fit s, hash | 0.2842, `afd265b8cf8152e2` |
| metric | interquartile fit s, hash | 0.3025, `e9ac6b3998321ca4` |
| metric | rank_correlation fit s, hash | 0.4801, `266b61b96788d729` |
| score | median / squared ms | 0.5279 / 0.0379 |
| scale | T = 1 / 2 / 4 / 8 fits/s | 10.27 / 19.46 / 29.46 / 37.40 |
| scale | T = 1 / 2 / 4 / 8 eval Mrow/s | 13.6 / 26.8 / 43.9 / 56.5 |
| scale | T = 8 speed-up, fits / eval | 3.64× / 4.16× |

Larger row counts, each mode run on its own through the suite lock (load
average 9 to 12):

| rows | arith15 pass Mrow/s / fit s | trans13 pass Mrow/s / fit s | median / squared score ms |
|---:|---|---|---|
| 150 000 | 10.19 / 0.4798 | 4.74 / 0.9171 | 6.16 / 0.340 |
| 1 000 000 | 7.99 / 5.7263 | 4.19 / 5.5664 | not run |

| rows (150 000) | squared | absolute | median | interquartile | rank_correlation |
|---|---:|---:|---:|---:|---:|
| metric fit s | 0.6053 | 3.2224 | 4.8839 | 3.3800 | 7.2109 |

| rows | T = 1 / 2 / 4 / 8 fits/s | T = 8 speed-up | T = 1 / 8 eval Mrow/s |
|---:|---|---:|---|
| 150 000 | 1.77 / 3.33 / 4.24 / 5.34 | 3.01× | 11.3 / 39.0 |

`scale` at 1 000 000 rows was not run.

#### Constants behind `sign` and `step`

`sign` and `step` are piecewise constant: their derivative is zero almost
everywhere, and so is the adjoint that [`fit.rs`](../rcsr-engine/src/fit.rs)
uses to move constants. A constant that reaches the output only through one of
them therefore never changes during fitting; whatever threshold the search
happened to create is printed, but it is not an optimum. When the fitted Pareto
front contains such a constant the CLI prints a warning naming `sign`/`step`.

The workable pattern is **fit a smooth surrogate, threshold at inference**:
search and fit `logistic(k·(x - t))` or `tanh(k·(x - t))`, which have usable
gradients in `k` and `t`, then replace the surrogate with the hard switch only
when the final rule is written down. Alternatively pin the threshold as a
literal constant and do not ask the fitter to move it. A model using `sign` or
`step` is still valid as a *given* rule; it is only the joint fitting that is
ill-posed.

#### Measured: search-level effect

The kernel table measures one evaluation. In a real search the same candidate is
also fitted with Levenberg–Marquardt: with the default `--fit-iters 8`, every
offspring is walked roughly eight more times (value and adjoint gradient per
row) before its fitness is taken once. Simplification, structural hashing,
archive bookkeeping, RNG draws and migration add work that neither evaluator
touches. The end-to-end gain is therefore much smaller than the kernel gain.

Two reproducible tables, three inputs, `--islands 2 --seed 42 --patience 0`,
scalar (`--no-simd`) alternated with the SoA path, five runs each. The host was
shared (load average ~12 on 8 cores), so **wall-clock is noisy**; the table
reports median wall-clock and median user+sys CPU time, and the CPU ratio is the
stable number. Archives were byte-identical between the paths in every pair
(bit-for-bit `error`, `cost`, tree and test error are asserted by
`tests/search_simd.rs`).

| rows | generations × pop | fit | scalar wall | SoA wall | scalar CPU | SoA CPU | CPU speed-up |
|---:|---|---:|---:|---:|---:|---:|---:|
| 800 | 30 × 120 | off | 0.81 s | 0.64 s | 0.43 s | 0.33 s | **1.30×** |
| 5 000 | 15 × 100 | off | 1.61 s | 1.43 s | 1.67 s | 1.45 s | **1.15×** |
| 800 | 30 × 120 | 8 | 4.10 s | 4.55 s | 6.32 s | 6.28 s | **1.01×** |
| 5 000 | 15 × 100 | 8 | 9.23 s | 9.20 s | 14.34 s | 14.03 s | **1.02×** |

The first two rows are `--no-fit`, which isolates the part of the search the
evaluator actually owns: a **1.15–1.30×** end-to-end gain. The last two keep
the default LM fitter, and the gain collapses to **1.01–1.02×**. Archive
complexities were 1–12 (800 rows) and 1–10 (5 000 rows); stage-1 trees of 9–25
nodes gained 1.5–1.8× in isolation, but the search's small candidates carry more
constant-per-tree overhead and the fitter dwarfs the scored evaluation. The
5 000-row case gains less than the 800-row one because its columns no longer fit
in the same cache level.

Wiring the LM fitter's value/Jacobian passes onto the same SoA layout is the
next real win; it is deliberately out of scope here, where the requirement is
that every existing fit and metric path keeps its exact behaviour.

#### The exact final-SSE reuse (#87)

The fitter's final SSE is the score for a `squared` fit on the same rows, so the
search reuses it instead of scoring the fitted tree a second time. This changes
no fit and no trajectory. The **initial** SSE is deliberately still computed by
the standalone `sse(c)`: using the first `gn_step`'s residual sum as the
acceptance baseline changed the LM trajectory on guard-free trees, so that
reuse was reverted. `tests/trajectory.rs` pins the complete front for the
documented baseline command, so a future shift fails loudly.

The remaining final-reuse saving is small. The 12 `gn_step` sweeps also run the
adjoint `backward` pass and build `JᵀJ`/`Jᵀr`, so they cost several times a
forward `sse`; the one removed scoring sweep is the cheap kind. End-to-end it is
within measurement noise on `w2.csv` (the earlier 2.6–4.8 % figure included the
now-reverted initial reuse). The reuse is exact and applies to `squared` only —
this crate has no `rmse` metric — and is refused when the fit and score rows
differ, the tree folded constants, the sample is weighted/multi-output, or a
guard makes the fitted SSE non-finite. `fit.rs::value_of` now applies the two
guards that can leave a *finite* fitter value where the scorer rejects the
tree — `Exp > 700 → +inf` and `Div |denominator| < 1e-12 → NaN` — and the
fitter rejects `x.len() != y.len()`. The other operators already produce a
non-finite fitter value in the same cases (`Ln(0) → -inf`, `Sqrt(<0) → NaN`,
`Tan(inf) → NaN`, `Pow → NaN`, `Atan2 → NaN`), so guarding them too changed the
multi-output search trajectory without fixing a finite-vs-infinite divergence.

#### The exact linear least-squares arm (#116)

The default fitter is still the LM/adjoint path described above. Some trees do
not need iterations at all: when the value is **affine in every constant** —
`f(x; c) = f(x; c₀) + Σⱼ (cⱼ − c₀ⱼ)·gⱼ(x)` — the minimiser is the solution of a
linear least-squares problem. `--fit-strategy auto` (or `linear`) detects that
class structurally and solves it directly:

* the adjoint sweep at the current constants gives the coefficients `gⱼ(x)`
  exactly and independently of `c₀`;
* the weighted design matrix `√w·J` is solved by **column-scaled,
  column-pivoted Householder QR**, never the normal equations, so the condition
  number is not squared;
* the constants are written back only if the closed-form weighted SSE is finite
  and no worse than the starting point.

The classifier is structural, not a numerical test: a product of two
constant-dependent factors is bilinear and rejected; any nonlinear operator is
accepted only when its whole subtree is constant-free; `if` may choose between
affine branches only when its condition is constant-free. `a*x + b`,
`a*x² + b*sin(x) + c` and `a*f(x) + b*g(x) + c` qualify; `a*sin(b*x) + c`,
`a*(b + x)` and `exp(a*x)` do not.

**Exactness.** The arm is an exact global minimiser for its class, not an
approximation. The pre-registered acceptance rules are:

| rule | tolerance / behaviour |
|---|---|
| affine objective versus exact LM | QR SSE `<=` LM SSE × `(1 + 1e-12)` |
| constants versus exact LM | relative difference `<= 1e-8` on affine tests |
| rank test | column-scaled pivot norm `> 1e-12`; otherwise exact LM |
| size cap | `rows × constants <= 8e6` and `<= 64` constants; otherwise exact LM |
| ineligible, rank-deficient, non-finite or non-improving | exact LM, tree untouched, bit-identical |
| `--fit-strategy exact` (the CPU arm when no device arm is admissible) | historical LM, bit for bit; pinned constants and archive hashes unchanged |
| `--fit-strategy gpu` (#169) | kernel p ≤ 16, nodes ≤ 96, squared/AIC metrics; median constant error ≤ 1e-5 and SSE relative ≤ 1e-8 vs CPU LM on well-conditioned fixtures; every ill-conditioned/non-finite/unsupported candidate falls back and is labelled; finalists refit in exact CPU f64 |

With no `--fit-strategy`, or with `auto`, a run that qualifies resolves to the batched GPU LM with every candidate admitted (`docs/gpu-backend.md`, "Default fit arm"); every other run keeps `exact` (no flag) or the structural `auto`, so CPU-only runs are unchanged.

Because the linear arm reaches the optimum in one solve instead of iterating,
it **can** change the search trajectory (usually by fitting a linear candidate
better than an 8-iteration LM run). It is therefore opt-in, and it is saved in
checkpoints as search state.

#### Variable projection for separable models (#116)

`a*sin(b*x) + c` is not affine in all three constants, but it is affine in
`{a, c}` for every fixed `b`. `--fit-strategy varpro` (and `auto`) finds that
split structurally with the same affine classifier restricted to a candidate
constant set, then runs Golub–Pereyra variable projection:

* the inner problem is one column-scaled, column-pivoted QR solve for the
  linear block `beta` at fixed nonlinear `theta`;
* the outer problem optimises only `theta` on the **projected** residual: each
  `J_theta` column is orthogonalised against the span of `J_beta` (modified
  Gram–Schmidt with reorthogonalisation), so the outer step cannot undo the
  inner solve;
* damping is Levenberg-style (accepted steps shrink `lambda`, rejected steps
  grow it), and the arm writes constants only when the result is finite and no
  worse than the starting point.

For `a*sin(b*x) + c` that turns a 3-parameter LM problem into a 1-parameter
outer search plus an exact 2-parameter linear solve. `a*(b + x)` is admitted
with one factor linear and the other nonlinear; a product of two selected
constants is refused because it is bilinear. Rank deficiency, a non-finite row,
a failed inner solve or a non-improving result returns `None` and the tree goes
to exact LM untouched.

**`auto` cost eligibility (structural, deterministic).** The measured
`p = 3` separable cell (`q = 2`, `s = 1`) is 0.3–0.4× exact LM: VarPro's inner
QR and line-search trials cost more row sweeps than LM's three parameters, and
`auto` also paid the LM quality check. `auto` therefore selects VarPro only when
the partition satisfies `s >= 2` or `q >= 4` (`varpro::cost_eligible`); the
explicit `--fit-strategy varpro` override still runs it on every separable tree.
The gate reads only the tree structure, never wall-clock time, so a seed cannot
change path between runs. On the measured `p = 3` cells `auto` is now 0.97–1.04×
exact LM instead of 2.5–3× slower, and two runs from the same start are
bit-identical. Eligibility does not weaken the quality check: on an eligible
cell `auto` still keeps the lower of the VarPro and exact-LM objectives.

#### Out-of-core / row-sharded fitting (#116)

`--fit-strategy stream` keeps only the sufficient statistics of the weighted
problem — `S = Σ wᵢ gᵢgᵢᵀ`, `b = Σ wᵢ gᵢrᵢ` and `sse = Σ wᵢrᵢ²` — and builds
them in fixed 8,192-row blocks. Blocks merge by addition, so resident state is
`O(p²)` (231 doubles at `p = 20`), independent of `N`; the Jacobian is never
materialised. Sums use Neumaier compensation and a fixed block/merge order, so
the merger is numerically stable and deterministic. The public `RowSource`
trait feeds the same code from a resident slice, a disk-backed `.rcsb` reader,
a memory map or a generated stream; `fit_stream_with` never asks for more than
one row at a time. `--fit-strategy auto` does not select `stream` yet: the
dispatcher stays deterministic and does not guess that data is out of core.
Use `--fit-strategy stream` explicitly.

`StoreRows` is the disk-backed `RowSource`: it calls
`FileStore::load_group_with` into one reusable `GroupBuf` (one group, default
512 KiB per `f64` column), applies the same training-row subset and
centring/scaling the resident sample received, and visits weights and targets
from the same group. Concurrent islands each construct their own reader, so no
mutable buffer is shared and the `O(p²)` statistics are merged in a fixed
group/row order. On a resident `.rcsb` with `--fit-strategy stream` (squared
metric family, no `--fit-samples`/`--fit-rows` screen) the CLI resolves the
exact training row ids during preparation and the search fits from the store
instead of the resident `Sample`; smoothing, fill, filters, exclusions, lags,
multi-output and implicit runs fall back to the resident path, because their
rows or values no longer match the raw store. A read error, non-finite row, or
singular normal equation returns `None` and the exact resident arm runs. The
1e8-row probe in `tests/fit_stream_store.rs` (`#[ignore]`, pointed at a store
with `RCSR_STREAM_PROBE_STORE`) fitted 1e8×2 rows in 273 s with
`VmHWM ≈ 18.7 MB`; peak memory is independent of `N`, but **scoring and final
refit still need a resident sample**, so this is exact out-of-core *fitting*,
not a >RAM search.

#### Batched GPU fitting (#169)

The CUDA LM kernel is #169, not this change. #116 supplies the integration
point and the exactness gate in `src/fit/gpu.rs`:

* a `BatchedFitter` returns constants per candidate, or `None` for an
  unsupported/ill-conditioned/non-finite candidate;
* every proposal is applied to a clone and scored in exact `f64` on the same
  rows, and accepted only if it is finite and no worse than the starting
  constants;
* every rejection is refit by the exact CPU arm on the untouched tree;
* `refit_finalists_exact` reruns the historical LM before reporting.

`--fit-strategy gpu` without a batch backend (a direct call, a checkpoint
resume, a non-CUDA build) uses the exact CPU arms and records the fallback; it
is never a silent no-op. A metric with no native device objective is a
different matter: an explicit `--fit-strategy gpu` with it is refused as a usage
error before the run (#223, #229, #222), because the CPU arms would fit a
different objective. The kernel's native objectives are squared/AIC (least
squares), `log_squashed` (weighted IRLS) and `absolute` (Lawson/L1 IRLS with
true-MAE acceptance); `rank_correlation`, `rank_correlation_signed`, `median`
and `interquartile` are **fit-only** device arms (#230, #226, #232) whose
fitness is still the CPU objective, as `maximum` is (#227). `--fit-report` prints
GPU accepted/fallback/refit counts and whether a CUDA build is present; the
fallback ledger names `median_declined` for a median call the device could not
complete (#226), `interquartile_declined` for the interquartile arm (#232) and
`maximum_declined` for a maximum scan the device could not complete (#227).

#### Exactness and fallbacks

| rule | tolerance / behaviour |
|---|---|
| `--fit-strategy exact` (the CPU arm when no device arm is admissible) | historical LM, bit for bit; pinned constants, fixtures and archive hashes unchanged |
| linear objective versus exact LM | QR SSE `<=` LM SSE × `(1 + 1e-12)` |
| linear constants versus exact LM | relative difference `<= 1e-8` on affine tests |
| VarPro objective versus exact LM | projected SSE `<=` LM SSE × `(1 + 1e-9)` on separable tests |
| `auto` VarPro eligibility | structural only: `s >= 2` or `q >= 4`; otherwise exact LM (explicit `varpro` bypasses the gate) |
| rank test | column-scaled pivot norm `> 1e-12`; otherwise exact LM |
| size cap | `rows × constants <= 8e6` and `<= 64` constants; otherwise exact LM |
| non-finite, rank-deficient, ineligible, non-improving | exact LM, tree untouched, bit-identical |
| streaming merge | block-size independent to `1e-9` relative; non-finite source rejects the arm |
| GPU proposal | finite, right length, exact `f64` score no worse than the start; otherwise CPU fallback |
| GPU scoring metric (#236) | the device sums squared error, so only `--metric squared` and `log_squashed` are ranked there; every other metric keeps the CPU evaluator, prints the label and records `backend_reason`, never a silent MSE ranking. The rank, median and interquartile arms are fit-only: the device moves constants, the CPU scores every candidate with the configured objective and refits every finalist (#230, #226, #232) |

`auto` is deterministic: it chooses by tree structure and size only, never by
wall-clock timing, so a seed cannot change path between runs. For separable
trees `auto` also runs the exact LM reference from the same starting tree and
keeps the lower objective, so the adaptive path is never worse than the
reference; the explicit `varpro` arm skips that verification. The default
`exact` remains the reference arm and is byte-identical to the pre-#116 path.

`--fit-report` prints the arm counts for the run. On the daily panel
(`panel_daily_100.csv`, 154,675 rows, target `y1`, inputs `r1,r3,r7,ma7`,
`--seed 3 --islands 1 --pop 200 --generations 5 --patience 0`), two alternating
pairs on a shared host:

| strategy | linear / exact calls | user CPU | wall (median) |
|---|---:|---:|---:|
| `exact` | 0 / 995 | 80.0 s | 110.6 s |
| `auto` | 491 / 504 (49.3 %) | 53.4 s | 66.9 s |

That is **1.50× user-CPU** and **1.65× wall-clock** for the run. The HOURLY panel
(`panel_hourly_compact.csv`, 3.9M rows, target `y60`, `--fill drop --pop 100
--generations 2`) measured 513.6 s → 402.9 s user CPU (**1.28×**, 49.0 % linear
calls) and 631 s → 437 s wall. The archive improvements on the daily run were
strictly non-worse: `auto` reported two extra Pareto members with lower train
and test error (`0.30848993 / 0.31136481` versus the `exact` front's best
`0.30861096 / 0.31146704` at a larger complexity), because the linear arm
solved candidates that LM's eight iterations left short of the optimum.

Synthetic fit-only cells (`cargo test --release --test fit_portfolio_bench --
--ignored`, median of three, `--fit-iters 8`, one shared host) show where each
new arm pays:

| cell | exact LM | portfolio arm | ratio |
|---|---:|---:|---:|
| affine `N=1e3, p=8` | 33.8 ms | 3.4 ms (auto/QR) | **10.1×** |
| affine `N=1e4, p=4` | 103.4 ms | 12.7 ms (auto/QR) | **8.2×** |
| affine `N=1e5, p=8` | 1.75 s | 0.32 s (auto/QR) | **5.4×** |
| affine `N=1e5, p=16` | 1.99 s | 1.42 s (auto/QR) | **1.4×** |
| separable `N=1e3, p=3` | 7.8 ms | 4.2 ms (VarPro) | **1.9×** |
| separable `N=1e4, p=3` | 14.1 ms | 41.2 ms (VarPro) | 0.3× |
| separable `N=1e5, p=3` | 171 ms | 478 ms (VarPro) | 0.4× |
| separable `N=1e3, p=3` | 0.90 ms | 0.90 ms (`auto`) | 0.99× |
| separable `N=1e4, p=3` | 8.41 ms | 8.63 ms (`auto`) | 0.97× |
| separable `N=1e5, p=3` | 90.5 ms | 87.4 ms (`auto`) | 1.04× |
| streamed `N=1e6` generated rows | 3.99 s | 2.56 s (stream) | **1.56×** |
| streamed `N=1e8, d=2, p=3` `.rcsb` | not run | 273 s (stream) | RSS 18.7 MB |

All VarPro cells reached `sse = 0` at 8 iterations. On a three-constant problem
the inner beta solve and its line-search trials cost more sweeps than LM's
three parameters, so VarPro is a correctness/conditioning arm there rather than
a speed win; it is the structural choice that matters for larger nonlinear
blocks. The `auto` rows are the post-gate measurement: the structural rule keeps
the historical LM arm on that cell, so the adaptive path is within measurement
noise of the reference instead of 2.5–3× slower. The stream arm is 0.83× the
resident fit at 1e5 rows (setup dominates) and 1.56× faster at 1e6 while keeping
only `O(p²)` state. The 1e8-row and 100-input **search** cells in the issue's
matrix were not run on this shared host; the single-candidate 1e8 stream probe is
fit-only evidence. The implementation does not depend on `N`, but the
measurement claim stops here.

#### `--fit-rows`: fit on a subsample, score and archive on all rows

`--fit-rows N` draws a fresh deterministic `N`-row subset each generation and
fits constants there, while every candidate is scored on the generation's full
sample. With the device fit arm (`--fit-strategy gpu` on a CUDA build) the
subset is drawn once per run, uploaded to the device once, and the device
evaluator scores every row (see `docs/gpu-backend.md`, "Fit subsample on the
device"). The archive is refit on every training row before it is reported, so a
reported constant or error is never the subsample estimate. `N >= train rows`
(and `N = 0`) is an exact no-op, and `--fit-rows` takes precedence over
`--fit-samples` when both are set. It is a screening lever like
`--fit-samples`, not an optimisation: the summary says how many rows were used
and that the archive was refit. On `examples/sine.csv` (`--metric squared
--generations 8 --pop 200 --fit-iters 8 --seed 3`, three runs) `--fit-rows 10`
took 0.04–0.05 s user CPU against 0.10 s for the full 45-row fit; the reported
archive was the same shape class and was refit on all rows. The subsample fit
can change the *ranking* during the generation, so the final constants are the
full-row refit, not the screen's numbers.

Row-count default (#602; the A/B evidence is on that issue): a GPU run with the device fit arm and more than 262144
training rows uses `--fit-rows 65536` when the flag is absent. The rule reads
only the training row count, so a seed stays reproducible. `--fit-rows 0` fits
every row. A run that cannot keep the GPU with the
subsample (for example `--metric slope`), a CPU run and a resumed run keep
their full-row fit or the saved value. The startup line `# fit-rows:` names the
default and `--run-manifest` records `fit_subsample.source` (`default` or
`flag`).

The issue cost model goes beyond this deterministic structural dispatch:
timing-calibrated path selection was not adopted, because a
wall-clock-dependent choice would make a seed non-reproducible. The
measured cells below justify keeping the dispatcher structural.


**Batched GPU LM (#169, opt-in `--fit-strategy gpu`).** A CUDA build can move
the constants of a whole generation with one block per candidate: value and
reverse-mode Jacobian for the p constants, `JᵀJ`/`Jᵀr`/SSE accumulation, a
damped f64 Cholesky solve with a conditioning gate, and ordered trial steps.
The search phase uses f32 row arithmetic with f64 accumulators and the solve;
the final undamped polish runs in f64 on an exact f64 copy of the training rows.
The conditioning gate is the scale-free `ln det(D^{-1/2}AD^{-1/2})` test with a
relative pivot floor, and the step is Jacobi-equilibrated (`D = diag(JᵀJ)`); the
old absolute `1e-18` floor and `hi/lo ≤ 1e4` ratio compared derivative-column
units. A finite rank-deficient answer, a recovered last iterate, a start that did
not improve, and a non-finite start are returned as statuses `4`–`7` with labels
(`rank_deficient`, `recovered`, `no_improvement`, `start_unusable`) and are **not**
CPU fallbacks. A non-finite *gradient* row at a finite prediction is skipped, not
fatal. The f64 assembly and loss no longer impose the f32 `1e30` bound.
Candidates with no analytic GPU derivative, more than 20 constants, more than
96 nodes, or no finite step at all are refit by the exact CPU arm and counted as
fallbacks. Before fitting, every
unfitted offspring is screened on the GPU with its seed constants and only the
best `max(32, pop/4)` of each island enter the fitted LM batch; the rest keep
their screening score, so the evaluation count is unchanged while the fit
volume falls. At or above **1 048 576 training rows** the screen stops being a
useful proxy for the fitted ranking, so every candidate with constants is
admitted instead: the 3.9M hourly cell lost its quality gate when only `pop/4`
were fitted, while the batched kernel is still 17–25× faster per candidate, so
full admission preserves both exact-arm coverage and a large speed-up. Every CPU fallback is labelled by cause (`unsupported_plan`,
`too_few_rows`, `too_many_constants`, `metric_not_native`, `ill_conditioned`,
`non_finite`, `launch`, `rank_declined`, `median_declined`,
`interquartile_declined`, `single_class`, `log_loss_worse`,
`maximum_declined`, `worse`, `not_identifiable`) in
`gpu.fit.fallback_by_cause`.

**Deferred-fit contract.** The deferred arm does per candidate what the CPU arm does. (1) Gate: for `log_loss`, `correlation`, `correlation_signed` and `signed` (`fit::device_fit_is_gated`) every device proposal passes the exact `f64` gate `fit::gate_device_proposal` on the configured metric, the same entry point as `fit_batch_verified`. A worse proposal restores the incoming constants and the exact CPU arm refits, labelled `worse` (`log_loss_worse` for `log_loss`); a non-finite proposal or objective does the same, labelled `non_finite`; a `signed` proposal that cannot represent the mean is labelled `not_identifiable`. (2) Refresh: after the device write-back, the CPU fallback batch and the pipeline write-back, each fitted tree is simplified and its complexity recomputed (`refresh_after_fit`), as `evolve_island` does after `fit_counted`. (3) Pipeline exclusion: a gated metric never takes the ungated pipeline write-back (`pipeline_fit_safe`). (4) Wide admission: with at least 1 048 576 training rows, or for `correlation`, `correlation_signed` and `signed` (`fit::admits_every_candidate`) at any size, every candidate with constants is fitted and only constant-free candidates are screened; other metrics keep `max(32, pop/4)` below the threshold.

**Correlation arm.** `correlation` and `correlation_signed` fit on the device with the exact `1 − |ρ|` or `1 − ρ` objective and a frozen affine gauge. The signed kernel refines both gauge orientations and keeps the better one; a tree affine in every constant takes the CPU weighted least-squares closed form (label `affine_closed_form`); every proposal passes the exact gate. See `gpu-backend.md`, section "Correlation arm".

`--fit-strategy gpu`
applies to metrics with a native device objective: the squared/AIC family,
`log_squashed` (#229) with per-row IRLS weights `2/(1 + r²)` and an f64 loss
accumulator, `absolute` (#222) with per-row Lawson weights
`1/max(|r|, 1e-6)`, true-`|r|` acceptance and Armijo half-steps,
`log_loss` (#234) with per-row Fisher weights `q(1-q)`, the uploaded label sign
`t = 2[y > (min+max)/2] - 1`, the pseudo-response offset `t/q` and a
`softplus(-t·p)` trial objective, and the three hinge forms on the same sign
(Gauss-Newton for `hinge_squared`, logistic then majorise-minimise steps for
`hinge_ordinary`, the logistic step for `hinge`, every trial judged on the
configured hinge). The robust, logistic and hinge arms are gated by a
scale-free `ln det Ã` test instead of the squared arm's Cholesky-diagonal ratio.
The rank, median, interquartile and maximum families remain fit-only (#230,
#226, #232, #227): the device moves the constants, while the exact CPU objective
judges every proposal (reverted and labelled when worse), scores every candidate
and refits every finalist. `log_loss` used to share that shape; since #289 it
has a native label-aware scorer (with Brier and the hinge forms), so its fitness
also runs on the device and only the reported numbers are the exact CPU rebuild.
Its measured fit share was 97.5 % of a `log_loss` run's CPU work, which is why
the #234 arm attacked the dominant cost where the #233 AUC arm could not
(3.0–3.5 %); the remaining 8.1 % CPU fitness share is what #289 removes. The median and interquartile arms also require at least
4 096 training rows, the measured crossover of the batched selection, and the
maximum arm at least 512 rows (the floor; the cost model prefers the device above about 3 300 / p rows, #733); below either bound the exact CPU arm runs with a labelled reason. An explicit `gpu` with any other
metric is a usage error (exit 2) naming `--metric squared`,
`--metric log_squashed`, `--metric absolute`, `--metric log_loss`, a hinge form, a rank
metric, `--metric median`, `--metric interquartile`, `--metric maximum` or a
CPU strategy (exact,
auto, linear, varpro, stream), never a silent CPU fit of a different objective
(#223). Every finalist is refit
exactly on all training rows in CPU f64 *for
the configured metric* before it is scored and reported, so reported constants
and metrics never come from f32. The arm is opt-in and saved in checkpoints;
`exact` remains the default, bit for bit.

#### Subsampled scoring: `--predictor-samples`

`--predictor-samples N` draws a fresh `N`-row subset every generation and uses
it for both the constant fit and the score. #86 made two changes to the original
implementation:

* **Carried individuals are refitted before they are scored.** Previously the
  carried population was only re-scored, so it competed as `fit(S_{g-1}) ->
  score(S_g)` against offspring on `fit(S_g) -> score(S_g)`, and the elite was
  never refitted at all. The refit uses one warm-started LM iteration (plus the
  fitter's four polish iterations) because the constants already come from the
  previous subset; a cold refit doubled the generation's fit cost and erased
  the win at 750/1500.
* **Near-full requests are widened to the full sample.** The fitter-only
  break-even, `m/n < (24 - 1/G)/25 ~ 0.96`, assumed that only a scoring sweep
  was saved for carried individuals. With the refit the model is about
  `(26 + 6) m` against `26 n`, i.e. `m/n < 0.81` before the sample rebuild and
  the extra final archive pass. On the `w2.csv` workload (1 500 train rows,
  `--fit-iters 8`, 10 generations, min of three `%U`) `900/1500 = 0.60` still
  wins but `1000/1500 = 0.67` is slower than full data, so the measured rule is
  `m <= 3/5 n`. `750/1500` stays active; `1400/1500` is an exact no-op that
  uses the full sample. The text header and the `--json`/NDJSON output report
  the requested and effective sizes, and whether the request was widened.

#### Screening the fit rows: `--fit-samples`

The fitter reads every training row on each LM sweep, so the cheapest way to
make it smaller is to spend those sweeps on fewer rows. `--fit-samples N` is a
**within-generation successive-halving** screen (Karnin et al. 2013; Jamieson &
Talwalkar 2016), not just a cheaper refit:

1. every offspring is fitted and scored on a **fresh deterministic** `N`-row
   subset of the generation's sample (a salted stream, independent of
   `--predictor-samples`; the subset is redrawn every generation);
2. the top **1/16** of that screening ranking is promoted;
3. each promoted candidate is **refitted and re-scored on all training rows**;
4. the next population is selected from the full-data parents plus the promoted
   offspring, and only full-data scores enter the archive.

There is no Hyperband schedule across generations: candidates are replaced, not
trained longer, so one promotion round per generation is the relevant
algorithm. `0` (the default) is the historical full-data path bit for bit; a
request at least as large as the sample, or `--no-fit`, is an exact no-op. The
flag is orthogonal to `--predictor-samples`, which also changes the scoring
rows.

This is a **throughput-for-statistics trade, not a free win**. Screening `P`
offspring on `N` rows and keeping the best is optimistically biased (the
winner's curse); promotion and full-data selection reduce that bias but cannot
remove it, because the candidates that never make the top 1/16 are still lost.
On **deterministic, noiseless data the screen is a pure loss**: there is no
noise for the extra rows to average out, so it only spends fewer rows on a
problem a full fit would solve exactly. Use it when the fitter dominates the
run and the data are noisy enough that an `N`-row subset is representative.

Re-measured on **current `main` (`c4c1d9d`) on 2026-10-20**, on the same
`w2.csv` fixture (2 000 rows, 1 500 train, md5
`bcb67700757cebf79ecc26dd954e006e`), 30 generations, pop 100, seed 1,
`--fit-iters 8`, min and median of four **interleaved** `%U` runs. Host:
`i7-3770K` (4 cores / 8 threads), load average 18–29 from other agents on the
same machine, so absolute seconds carry roughly a 10–20 % penalty; every row is
paired with its full-data run in the same window.

The recorded 2026-10-18 numbers predate #76, which made archive-supplied parents
the default. The row labelled **recorded workload** therefore passes
`--no-front-parents`, reproducing the search the target was set on; the
**current default** row is the same command without that flag:

| config | full data | `--fit-samples 200` | speed-up | best train error |
|---|---:|---:|---:|---|
| recorded workload, G=30, squared | 4.50 s / 4.76 s | **1.59 s / 1.66 s** | **2.83×** | 0.026243 → **0.001723** |
| current default, G=30, squared | 5.78 s / 5.85 s | **3.93 s / 4.09 s** | **1.47×** | 0.026243 → **0.004474** |

The first figure is the minimum, the second the median. The **≤2.0 s** box is
met on the recorded workload (four runs: 1.59, 1.64, 1.67, 1.75 s) and the
promoted error is far below the `≤0.05` bound. The binary is also faster there
than the commit that first shipped the screen (`6bf6679`: 2.17–2.33 s, same
fixture, same `%U` method), so later work has not regressed this path.

With the **current default** the same command takes 3.93–4.29 s and misses the
2.0 s bound. That is a different search, not screening overhead: #76's
archive-supplied parents move the front to promoted trees up to complexity 23
(the recorded workload's best is complexity 9), and the fitter is ~96 % of the
run with the 6-per-generation full-data refits about 45 % of the fitting. The
promoted screen is still 1.47× faster than its **own** full-data baseline on
this fixture; comparing its absolute seconds with a pre-#76 target would charge
the trajectory change to the screen. `--fit-samples` remains opt-in.

The **absolute** metric is no longer comparable with the 2026-10-18 `2.11 s`
row: since #117 the fitter minimises the configured loss, so `absolute` now
runs IRLS on `|r|` instead of least-squares LM. On this fixture it measures
10.1 s on the recorded workload (best error 0.015333, well under 0.05); at
G=10 it is 1.29 s (recorded workload) / 1.17 s (current default) with best
errors 0.128976 / 0.187767, still under the 0.25 bound. The squared metric
keeps the exact historical LM path and is therefore the row used for the speed
re-measurement above. The earlier one-seed quality deltas
(`0.0259 → 0.0398` etc.) belong to the pre-#76 trajectory and are not
reproduced here; the current screen recovers a better squared model than the
full run on this seed (0.001723 vs 0.026243), which is a seed-specific outcome,
not a general quality claim.

Promoted survivors now also reuse the fitter's final SSE on the squared path
(#87's exact reuse, applied in `refit_survivor`), removing one full-data scoring
sweep per survivor. Its measured effect is inside the run-to-run noise; it is
kept because it removes work without changing a single bit of the reported
score.

#### Opt-in codegen: `target-cpu=native` and PGO

Neither flag is forced in the repository; the default build is portable. Both
are worth trying on the machine that will run the search.

```sh
# Native code generation (may produce a binary that only runs on this CPU).
cd rcsr-engine
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin cpu_bench
./target/release/cpu_bench
```

Across the twelve tree/row cells, `target-cpu=native` changed the AVX
evaluation time by between −2 % and +8 % relative to the default build, with no
consistent direction (for example 15 nodes × 200 000 rows: 16.51 ms default vs
15.86 ms native; 5 nodes × 1 000 rows: 3.56 µs vs 3.64 µs). The explicit
intrinsics are selected at runtime, so this flag mostly affects the surrounding
scalar code. Keep it as an opt-in recipe rather than a requirement; it did not
change the agreement result (still exactly zero difference).

PGO needs the `llvm-tools` component (`rustup component add llvm-tools-preview`).
Instrument with a representative workload, merge the profiles, then rebuild
with the merged profile; combine with `target-cpu=native` if desired:

```sh
cd rcsr-engine
PROFDATA=$(find "$(rustc --print sysroot)" -name llvm-profdata | head -1)
PGO=/mnt/lager/tmp/opencode/pgo
rm -rf "$PGO" && mkdir -p "$PGO"

RUSTFLAGS="-Cprofile-generate=$PGO" cargo build --release --bin cpu_bench
./target/release/cpu_bench >/dev/null

"$PROFDATA" merge -o "$PGO/merged.profdata" "$PGO"
RUSTFLAGS="-Cprofile-use=$PGO/merged.profdata \
           -Cllvm-args=-pgo-warn-missing-function" \
    cargo build --release --bin cpu_bench
```

The benchmark is a small, branch-heavy interpreter, so PGO mainly helps the
instruction dispatch; the explicit AVX intrinsics do not depend on it. As with
`target-cpu=native`, keep these flags in the build recipe rather than in a
committed configuration, so a release built on one machine still runs on
another.

### 3.4 Dehosting stage 1: pool, canonical hash, parallel fallback (#122)

The fit-free search is host-bound: at `N = 5 000`, `P = 10 000` the evaluation
kernel is ~2 % of a generation, and the rest is variation, simplification,
hashing and — with the default operator set — the **serial** CPU scoring of
`if` programs the kernel cannot compile. Stage 1 of #122 attacks the parts that
do not change the search trajectory:

* `genome::GenomePool` — a fixed-capacity, double-buffered postfix arena with
  SoA metadata. Width is `2*max_complexity + 4` words (64 words = 256 B at the
  default), so slots never move and peak memory is constant (2.6 MB per 10 000
  genomes per buffer).
* a persistent CUDA arena with the same layout (`rc_pool_reserve`,
  `rc_pool_upload`, `rc_pool_eval`): no `cudaMalloc`/`cudaFree` inside the
  generation loop;
* a device canonical hash (`rc_pool_hash`) matching `genome::postfix_hash`, and
  Philox4x32-10 with the positional `(seed, island, generation, slot, draw)`
  contract, both tested;
* a bounded CPU pool for unsupported programs, replacing the serial tail
  (`RCSR_CPU_FALLBACK_THREADS`, default `min(cores, 8)`);
* `Archive::try_insert_view`, which clones a tree only after it survives the
  dominance test.

Measured (RTX 3060, i7-3770K, `N = 5 000`, `--no-fit`, `--gpu`, default
operators, `P = 10 000`, 10 generations, three interleaved runs):
**18.3/22.8 s → 8.8/10.7 s (min/median, 2.1–2.4×)**. The unsupported tail
alone fell from 2.15 s to 0.73 s for 8 521 trees (3.0× on four physical cores);
without `if` the same cell is flat (5.44 s → 5.34 s), since variation and the
startup population dominate there. The JSON report for a 5-generation
`P = 2 000` run is byte-identical to the pre-#122 build apart from
`elapsed_seconds`. Device variation and a device archive remain the next
stages; fitting and all f64 reporting stay on the CPU.

---

### 3.5 Selecting finalists on a trading objective

`--objective pnl|sharpe|log_growth` separates the loss the fitter minimises from the value that picks the finalist.

* The fitter, the archive and every dominance test keep `--metric` unless `--fitness pnl` is given (below). A surrogate error and a P&L value are never compared in one dominance test.
* After the exact finalist refit, each Pareto member's prediction vector on the validation slice is scored by the exact CPU `f64` long/flat book of [`docs/walkforward.md`](walkforward.md). The member with the lowest objective value is reported first. There is no complexity penalty term: ties keep the archive order, which is complexity first.
* `--gpu` may speed up the fit. It does not change the finalist, which is always rebuilt on the CPU. Without `--fitness pnl` the device has no P&L arm.
* The book earns the full per-row return on every long row and charges one cost per position change. That is only right when the returns of one group do not overlap, so `rcsr` refuses (exit 2, `overlapping returns`) a validation or test slice whose rows of one group are closer than the target spec's `horizon_seconds`. Use a label stride of at least the horizon (`long:<h>,stride=<h>`) or a one-bar label. The JSON `objective.spec` carries `min_group_step_seconds` and `horizon_seconds`.
* Without `--fitness pnl` the objective only chooses among archived members.

```sh
rcsr --data bars.csv --target y --time t --split temporal --validation-frac 0.3 \
     --target-spec bars.targets.json --objective sharpe --cost-bps 5 --json
```

The JSON `objective` block carries the fit error, the validation and test books, the cash and buy-and-hold comparisons, the number of candidates and usable candidates, and `backend_reason`.

#### `--fitness pnl`: rank every candidate by the exact P&L regret

`--fitness metric|pnl` (default `metric`, the behaviour above) chooses the value that ranks candidates in the search. `--fitness pnl` needs a trading `--objective` and all of its refusals (temporal split, forward-return target spec, cost, `--validation-frac`).

```text
e_i     = r_i - funding_i - cash_return               (excess return of row i, canonical (group, time) order)
p_i     = 1 if isfinite(pred_i) and pred_i > threshold else 0
flips   = sum_i [p_i != p_prev(i)]                    (p_prev = 0 at the first row of a group)
exits   = sum_i p_i * [i is the last row of its group]
net     = sum_i p_i * e_i - c_side * (flips + exits)
B       = hindsight DP bound on e at the same c_side
regret  = (B - net) / B                               lower is better; all-flat is exactly 1
```

* `regret` is non-negative and scale-free, so the archive, hypervolume, progress and patience logic work unchanged. It is never "solved": the solved stop is off.
* A non-finite prediction on a row scores `+inf`. Fewer than `--min-trades` flips scores `+inf`.
* Constants keep the `--metric` fit (squared LM by default). The P&L is piecewise constant in the constants, so it has no gradient to follow; the book only ranks. `--weight` weights that fit only. For a squared metric the fit's SSE is not reused as the score, so every fitted candidate costs one more evaluation pass plus the book.
* The finalist rebuild after a device-fit search refits every member by squared error, which can change a tree's book: for `a * (b - z)` on a weak signal the fit sets `a * b` to the label mean and moves `b` outside the range of `z`, and the position turns constant. Under `--fitness pnl` the rebuild therefore also scores every archive member with the constants the search selected, and a carried version joins the front when it beats the refit front on exact regret at its cost (an equal regret keeps the refit version). Every reported member is scored exactly in f64; a member may keep its carried constants. `gpu.fit.carried_kept` counts the front members that did (#850). `--fitness metric` is unchanged.
* The training rows are prepared in canonical `(group, time)` order (`SplitSpec.canonical_train_order`). `gross` is summed in fixed 8,192-row segments, 32 lanes per segment and 8 warp sums, each merged with a halving tree, so a device implementation can reproduce the totals bit for bit. The integer counts are order-free.
* Exit 2 with a named reason for `--predictor-samples`, `--fit-samples`, multiple targets, `--implicit`, `--max-position` other than 1, `--cv`, `--stability`, `--null-runs`, `--null-block` (a fold, resample or shuffle is not the row set the book prices; use walk-forward for out-of-sample P&L, #264), rows closer than the label horizon, and a training slice with no profitable long/flat path (`B <= 0`).
* On the GPU backend the device scores every candidate with the score objective `long_pnl_regret` (#481, code 16): the regret kernel is fused with the program interpreter, takes positions from warp ballots, counts flips and exits as integers and sums `gross` in the tree above. Its value equals this book applied to the device's own `f32` predictions, bit for bit; a prediction within an `f32` rounding of the threshold can take the other position than the CPU `f64` evaluation, so the generations are ranked on the device predictions and every reported number (the archive, `fitness`, the objective) is the exact CPU `f64` rebuild. `--metric` keeps its device fit arm (the batched squared LM by default). Tiled residency keeps the CPU scorer with `backend_reason` `long_pnl fitness needs resident training rows (tiled residency: #293)`, and a refused book allocation falls back to the CPU with the refusal as `backend_reason`. See `gpu-backend.md`, section "Long/flat P&L regret on the device".
* On the device the long/flat rule runs in `f32`. At threshold 0 an `f32` underflow can flip the position of a tree whose output range does not cross 0, and the device can rank such a tree above every other member; at a nonzero threshold the formats differ only within an `f32` rounding of the threshold. What `--threshold 1e-30` and `--reject-fixed-position` do about it, and what the rebuild recovers, is in `docs/gpu-backend.md` (Threshold 0 and nonzero thresholds).
* The checkpoint stores the kind and the book hash (rows, cost, threshold, `--min-trades`, and the band, its units and `--min-holding` when they are not `0`, `score` and `1`; with `--band-units sd` also the sd algorithm, so an sd-unit checkpoint written before the one-pass sd of #945 does not resume). Resuming with a different book exits 2, and so does resuming a `--fitness pnl` checkpoint without the flag.
* `--json` carries `search_fitness` (`kind`, `rows`, `groups`, `cost_per_side`, `threshold`, `bound`, `min_trades`, `band`, `band_units`, `min_holding`, `backend` (`cpu_f64`: the reported values), `book_hash`, `scorer` (`long_pnl_regret`), `scorer_backend` (`cuda` or `cpu`: what ranked the generations) and `scorer_values` (`screening_f32_predictions` or `exact_f64`); `{"kind":"metric"}` without the flag). Each Pareto member gains `fitness: {train_regret, train_net, train_flips, train_exits, train_exposure}` in exact CPU `f64` (`train_net` is the excess net over cash), `train_error` stays the metric, and `objective.finalist.search_fitness` names `long_pnl_regret`.

#### `--select-require-edge`: skip front members the search scored no better than flat

Under `--fitness pnl` the all-flat book scores exactly 1, so a member with `fitness.train_regret >= 1` is one the search itself rates no better than staying flat on the whole training period. The validation selection reads the validation book alone, and the front always carries low-complexity members whatever their fitness. `--select-require-edge` (off by default, a post-loop option like `--select-rule`: not saved search state, outside `config_hash`, so a resume or re-selection may set or drop it) gates them out.

* A member is gated when its training fitness is not below 1: `!(train_fitness < 1)`, so `+inf` and NaN are gated as well. The all-flat book is gated. With `--pnl-blocks 1` a member is gated exactly when its training net is not positive.
* Under `validation_objective` a gated member's objective is `+inf`, the same path as `--reject-fixed-position`: it sorts last, `objective.usable_candidates` counts it out and the finalist is the best validation member with an edge. Under `--select-rule robust` a gated member is not usable, so it is never eligible.
* Needs `--fitness pnl` and a trading `--objective`; exit 2 otherwise.
* When every member is gated the finalist is the first member in archive order, `objective.usable_candidates` is 0 and `objective.selection_rule.verdict` is `no_edge`.
* `--reselect` and `--reselect-run` recompute the fitness from the data and fitness flags; an old run.json re-selects the same way.
* `--json` adds `pareto[].validation_book.edge_rejected`, `objective.selection_rule.require_edge` and `objective.edge_rejected` (the number of gated members) only with the flag; without it the run JSON is unchanged.

#### `--reject-fixed-position`: keep trees with a fixed position out of the search

Under `--fitness pnl` the position is `1[pred > threshold]`. `expr::fixed_position` fixes the position of a tree from its output range over all real inputs: flat when the range ends at or below the threshold, long when it starts above it, and, for a range that starts on the threshold and ends above it, long under the touch rule below; otherwise it gives no answer. A tree with an answer is a fixed-position tree. At threshold 0 this covers `gauss(c * x)`, `exp(c * x)`, `logistic(c * x)`, `abs(x)`, `square(x)` and `c / exp(x)`; at threshold `1e-30` `gauss(x)`, `exp(x)` and `logistic(x)` cross it (their range reaches 0), so the formula test catches fewer of the trees that hold one position on the rows. Such a tree prices buy and hold, which the ladder already reports, or it takes flat rows from float underflow: the squared-error fit of a positive-root tree pushes its inner constant into the underflow range, and the `f32` device program underflows earlier than `f64`. Neither is a signal.

`--reject-fixed-position` (off by default, a saved search setting) rejects such trees:

* `expr::output_range` computes an interval for the output of a tree over all real inputs, one visit per node, and `expr::fixed_position(tree, threshold)` reads the position from it. An operator without a rule counts as unbounded. The touch rule: a range that starts on the threshold is long only when the tree is taken to equal the threshold on a set of inputs of measure zero. The rule takes it so when none of `step`, `sign`, `floor`, `ceil`, `round`, `min`, `max`, `if`, the comparisons, the logical operators and the custom slots is among the operators the value is computed from and no operator has two operands that read a common input, or when the lower end is a limit of the real function and not a value of it (`gauss(x)` at 0); otherwise `fixed_position` does not call it long. The list is not every operator that takes one value on a set of inputs of positive measure: `atan2(0, x)` and `mod(1, x)` do, and are not on it. `atan2`, `pow`, `div`, `mod` and `between` set the flag when an operand reads no input and is a value that makes the operator constant on a region (0 for `atan2`; 0 or 1 as the base of `pow`; 0 as its exponent; 0 as the numerator of `div`; any value as the first operand of `mod` and of `between`; a non-finite value), or, before the constant fit, is a free `Const`. So `fixed_position` at threshold 0 gives no answer for `abs(atan2(0, x))`, `abs(x ^ 0 - 1)`, `abs(mod(1, x) - 1)`, `abs(0 / x)` and `abs(between(0, x, y))`, and also for `abs(atan2(x, 0))` and `abs(mod(1, x))`, so these are lost rejections; `abs(atan2(0.5, x))` and `abs(1 / x)` stay long. Before the constant fit a subtree that reads no input, holds a free `Const` and has a lower end that is a value of the function and not a limit sets the flag too, because a value of the constant may put the subtree on that end on every row: `fixed_position_for_any_constants` gives no answer for `sqrt(c)` at threshold 0 and `cosh(c)` at threshold 1, while `fixed_position` of `sqrt(0)` at threshold 0 is flat. A `mul` with a factor that reads no input, holds a free `Const` and has 0 as a value sets the flag too, because a value of the constant may make the product 0 on every row: `fixed_position_for_any_constants` gives no answer for `abs(erf(c * x))` at threshold 0, while `fixed_position` of `abs(erf(0 * x))` is flat, and `abs(gauss(c) * x)` stays long. Two operands that read a common input can be related, as `abs(x)` and `x` are, so `abs(abs(x) - x)` and `square(abs(x) + x)` are kept; so is `abs(x + x)`, which is long except at 0, and the rule loses that rejection. A `Sub` of two identical subtrees has the range [0, 0] and reads no input: `abs(x - x)` is rejected as flat. Before the constant fit the constants of the two subtrees are free parameters, so `x * c - x * c` is flat for `fixed_position` and unknown for `fixed_position_for_any_constants`. So `abs(x)` and `square(x)` at threshold 0 are rejected, and `abs(step(x))`, `abs(floor(x))` and `abs(abs(x) - x)` are kept. `erf`, `erfc` and `tanh` give exactly their limit in f64 for a large argument, so a finite argument end at such an argument sets the flag, as the cut of `exp` does below; an infinite end does not, and `fixed_position` at threshold 0 stays long for `1 - erf(1000 * x)`, `erfc(1000 * x)` and `1 - tanh(1000 * x)`.
* The range of `exp` follows the cut of `eval` (`exp(a)` is `+inf` for `a > 700`, `docs/operator-semantics.md`): an argument end above 700 gives the end `+inf`. So `1 / exp(700.5)` has the range `[0, 0]` and is flat at threshold 0. An `exp` whose argument range has a finite end above 700 also joins the operators of the touch rule, because a parent can map its `+inf` to one value: `1 / exp(699.5 + logistic(x))` is 0 at some inputs and positive at others, and `fixed_position` at threshold 0 gives no answer for it. An infinite argument end sets no region: `fixed_position` at threshold 0 returns `Some(true)` for `exp(x)`, `1 / exp(x)` and `1 / exp(x + 700.5)`. Before the constant fit the constants are free: an infinite argument end that holds a constant sets the flag, so `fixed_position_for_any_constants` gives no answer for `gauss(y) / exp(c + logistic(x))`.
* Offspring are tested after `simplify` and before the constant fit (`variation.fixed_position_rejected` in the development log). A fit moves constants, so the test before the fit takes every constant as the whole real line and rejects a tree only when no constant values could make its position depend on the inputs: `gauss(c * x)` and `exp(c * x)` are rejected, `c + abs(x)` and `c * gauss(x)` go to the fit, and a tree with no input is rejected. Archive admission and the rebuilt front test the fitted values. Random fill, restarts and the initial population redraw up to 8 times. Seeds and migrants are not filtered.
* Archive admission and the rebuilt front also test the tree and the form it prints as (`x / x` prints as `1`), because a fit can move a tree into the class after the test and a fixed member at cost 1 sets a buy-and-hold bar that dominates every costlier member with a higher regret. When every candidate is fixed the front keeps them and `search.fixed_position_front_fallback` is true.
* On the device-resident postfix path offspring are generated and fitted on the device, so there is no host tree to test before the fit: only archive admission is filtered, `variation.fixed_position_rejected` stays 0 there, and when admission keeps nothing the skipped fixed candidates become the front with `search.fixed_position_front_fallback` true.
* The threshold is the book's `--threshold`. At `--threshold 1e-30` the range of `gauss(x)` still crosses it, so the tree is not fixed there.
* The search effect needs `--fitness pnl` and input variables. The finalist rule below applies under `--fitness metric` too. With the flag off no candidate, random draw or archive decision changes.
* With a trading `--objective`, the flag also refuses a member with a fixed position, or whose validation book was long on every row or on none (`fixed_position_realised`), as finalist (#849): its validation objective is `+inf`, it sorts last under `--select-by validation`, and `objective.usable_candidates` counts it out. A squared-error front then cannot hand the P&L choice an always-long member. `run.json` reports `validation_book.fixed_position` for every member and `objective.finalist.fixed_position` whether or not the flag is given; see `docs/reports.md`.

#### `--band B` and `--min-holding K`: price the no-trade band in the fitness (#925)

A fast signal with a real edge loses to costs when the book flips on every crossing of the threshold. A buy/hold spread with a stricter entry than exit is the most effective cost mitigation for most anomalies (Novy-Marx and Velikov 2016), and with costs a book should trade only partially toward a persistent signal (Gârleanu and Pedersen 2013). `--band B` (finite, `>= 0`, default 0) and `--min-holding K` (`>= 1`, default 1) give the fitness, the validation book and the test book the band book of `walkforward --policy band` (docs/walkforward.md):

```text
enter  (flat -> long):  isfinite(pred) and pred > threshold + b
stay   (long):          isfinite(pred) and pred > threshold - b, or held < K   (held counts the entry row)
exit   (long -> flat):  otherwise
every group, and every --pnl-blocks block, starts flat; the final exit of a run is charged
```

* `B = 0, K = 1` is the plain rule above bit for bit: the book hash, the archive and `run.json` equal a run without the flags. A tie at exactly `threshold + b` does not enter; a group shorter than `K` holds to its end and pays the exit.
* The regret keeps the hindsight bound `B_dp` of the plain book at the same cost. A band book is a 0/1 path, so `B_dp` stays an upper bound, the regret stays `>= 0` and all-flat scores 1.
* `--band-units score` (default) reads `b = B` in score units. `--band-units sd` reads `B` as a multiple of the candidate's training-score standard deviation: `b = B * sd_train`, the sample sd (`n - 1`, `f64`) of the candidate's finite predictions on the fitness rows, in one pass over the rows (#945): in the 8,192-row segment, 32-lane, 8-warp tree of `gross`, each lane sums its scores of a segment shifted by its first one (`x - k` and `(x - k)^2`, which give its count, mean and centred sum of squares), and the lanes, then the segments of a warp in ascending order, then the warps merge these pairwise (Chan, Golub and LeVeque 1983). It agrees with the two-pass sd of #925 (the mean, then the centred sum of squares) to a relative 1e-12 on the test fixtures; a score within a rounding of a band edge can take the other side. A least-squares fitted score has a standard deviation near `sqrt(R^2) * sd(y)`, so a fixed score-unit band blocks entry for clean candidates and favours exploding outputs; the sd units make the band scale-free (multiplying every score by 1000 at threshold 0 gives the same book). Under `--pnl-blocks` the sd is taken over the whole training slice. Fewer than 2 finite scores, a zero or a non-finite sd give `b = 0`.
* The sd is causal. The search computes it on the training rows only; each member's validation book, `--select-rule robust` and the finalist's validation and test books take the `b` resolved on the training rows and never compute an sd from their own rows. `--band-units` without `--band` exits 2. With `--pnl-mask` the sd reads the finite scores of the gate-on training rows in row order (off rows are holes), in the training fitness, the validation and test books and `run.json` `band_sd`, so `walkforward --from-run` prices the training band (#1246). The book hash of a masked sd-unit book carries one more word, so an earlier masked sd-unit checkpoint exits 2 on resume.
* Exit 2 for a negative or non-finite `B`, `B > 0` with `--position top_tercile`, `K = 0`, and `K > 32` with `--gpu`. The device carries `K + 1` automaton states and holds at most 32 rows; with the automatic backend a longer hold scores on the CPU with the reason in `backend_reason`.
* The device scores the band book fused with the interpreter. Each warp walks its segments in rounds of eight: phase 1 runs the interpreter once per row, keeps the enter and stay ballots of every 32-row step in a device buffer and folds its segment into a transition table over the `K + 1` start states (with `K = 1`, the type of its last decisive row); the warps compose the tables of the earlier segments of the round onto the state carried into it, and phase 2 replays the ballots from the known state with the plain kernel's counts and `gross` tree. With `--band-units sd` a reduction kernel computes every candidate's sd in one interpreter pass in the same tree before the scorer. Totals and sd equal the CPU book on the device's own `f32` predictions bit for bit.
* `--json`: `search_fitness.band`, `band_units` and `min_holding`; `objective.spec` gains `band` (the multiple `B`), `band_units`, `band_sd` (null in score units or when degenerate), `band_resolved` (`b`), `band_sd_rows`, `band_sd_max_time` (the latest training time in the sd, an audit field below the training end) and `band_sd_degenerate` (null in score units). With `--band-units sd` each Pareto member's `validation_book` gains its own `band_sd` and `band_resolved`.
* `B` and `K` are pre-registered grid values, not fitted per candidate. `walkforward --select-band` selects among candidates with its own band protocol.

#### `--pnl-blocks K`: a time-block consistency term

`--pnl-blocks K` (1 to 64, default 1 = off) and `--pnl-block-lambda L` (finite, `>= 0`, default 1.0) need `--fitness pnl` and exit 2 without it. With `K = 1` and the default statistic the fitness is the regret above bit for bit: the book, the archive and `run.json` do not change.

With `K > 1` the sorted distinct training timestamps are cut into `K` runs of equal count (the last takes the remainder), so equal timestamps never straddle a cut. Every `(group, block)` run is its own long/flat book: the first row of a block inside a group starts flat, its last row pays the exit. Per block `k`:

```text
net_k     = gross_k - c_side * (flips_k + exits_k)
B_k       = hindsight DP bound on the rows of block k (runs are (group, block))
regret_k  = (B_k - net_k) / B_k = 1 - c_k        (c_k = net_k / B_k, the capture of block k)
fitness   = stat_k(regret_k)                      (--pnl-stat, below)
```

`--pnl-stat` (#1178, default `mean-sd`) picks the statistic of the block regrets:

| `--pnl-stat` | fitness | reads |
|---|---|---|
| `mean-sd` | `mean(r) + L * sd(r)` (sample sd, ddof 1; one block is the plain regret) | dispersion of the captures, a Sharpe-like trade-off |
| `mean-semi` | `mean(r) + L * sqrt(mean_k(max(r_k - 1, 0)^2))` | only blocks that lose against cash (`c_k < 0`) cost, a Sortino-like trade-off |
| `cvar` | the mean of the `m = ceil(q K)` largest `r_k` (`--pnl-cvar-q q`, default 0.25) | the worst captures, a CVaR of the blocks |

* A formula that earns everything in one block and loses in the others scores worse than one that wins moderately everywhere. `L = 0` is the equal-weight mean of the block regrets.
* `mean-semi` with no losing block is `mean(r)` exactly. Its downside term is taken on the regrets, `max(r_k - 1, 0) = -min(c_k, 0)`.
* `cvar` chooses the `m` largest regrets with ties to the lower block index and sums them in block order, so `q = 1` is the mean bit for bit (`cvar_q1_is_the_mean`). `q K` within `1e-9` of an integer counts as that integer (`q = 0.3` of 10 blocks is 3), and `m >= 1`. `--pnl-cvar-q` outside `(0, 1]` or without `--pnl-stat cvar`, and `--pnl-block-lambda` under `cvar`, exit 2. A pure worst-block statistic (`m = 1`) has a degenerate optimum for a long-only book: the flat book scores 0 capture in every block, so prefer a share of several blocks.
* The statistics apply to any `K` from 1 to 64; with one block `cvar` is the regret and `mean-semi` the regret plus `L * max(r - 1, 0)`.
* **Many blocks and lambda.** `mean-sd` beats the all-flat fitness 1 exactly when `mean(c) > L * sd(c)`, that is when the one-sample t statistic of the block captures `sqrt(K) mean(c) / sd(c)` exceeds `L sqrt(K)`. So `--pnl-blocks 48 --pnl-block-lambda 1` asks for `t > 6.9`, a much stricter test than `--pnl-blocks 4 --pnl-block-lambda 1` (`t > 2`), not a finer version of it. `L = t / sqrt(K)` keeps the test level `t` across block counts: about `2 / sqrt(K)` (`0.29` at 48 blocks, `0.25` at 64). The same statistic is the chi-square distributionally robust mean over block weights (Duchi and Namkoong, "Variance-based regularization with convex objectives", JMLR 20, 2019), so `L` also sets the radius of the block-weight uncertainty.
* A block with `B_k <= 0`, fewer distinct timestamps than blocks, or an invalid flag exits 2 with the reason. A group absent from a block adds nothing to it.
* A non-finite prediction, a non-finite block regret, or fewer than `--min-trades` flips summed over the blocks scores `+inf` under every statistic (`inf_rules_hold_under_every_statistic`). The search book prices no missing score: `--missing-score` belongs to the walk-forward book.
* Each block keeps the fixed 8,192-row segment, 32-lane, 8-warp tree for its own `gross`. Up to 8 blocks the block id sits in the flags byte; with more, the book keeps one id byte per row beside the flags (`FitnessBook::block_ids`). The device runs the same trees per block (counts from ballots restricted to the block's rows) and computes the statistic with `_rn` intrinsics in the CPU order (`trading::block_stat`), so it equals the CPU on the device's own `f32` predictions bit for bit for every `K` and statistic (`device_block_stat_parity`). Results do not depend on `--threads`.
* Interval segments (`--split-table`) and `--pnl-mask` compose with any block count: every block of a segmented or masked book equals its rows priced as a separate book with the same segments and mask (`wide_blocks_compose_with_segments_and_a_mask`).
* The block count, `L`, every `B_k`, the block ids above 8 blocks, the statistic and its `q` enter the book hash; resuming with other values exits 2 (`book_hash_covers_block_stat`).
* `--json` `search_fitness` gains `blocks`, `lambda` and `block_bounds` when `K > 1` or the statistic is not `mean-sd`, and `stat` (and `cvar_q` under `cvar`) when the statistic is not `mean-sd` or `K > 8`; a run without `--pnl-stat` and with at most 8 blocks reports exactly what it did before. Each Pareto member's `fitness` gains `block_regret` (the regret of each block; `train_regret` is the fitness, `train_net`, `train_flips` and `train_exits` sum the blocks) under the same condition as `blocks`.
* `rcsr switch` reports every cut's fitness under the statistic (`book.stat`). `rcsr compose` takes pools searched under another statistic with the same `--pnl-stat` and `--pnl-cvar-q` (`search_fitness.stat`, exit 2 on a difference); its choice ranks absolute net and alpha and reads no statistic. The gate search ranks its gates by the statistic.
* The blocks are a ranking term inside one training period. They do not refit constants per block; the walk-forward of the front is the out-of-sample test.

#### `--pnl-mask`: regime-masked fitness for specialists

`--pnl-mask <expr>` prices only the rows inside a causal regime gate, so a bull specialist and a bear specialist can be searched on the same panel. It needs `--fitness pnl` (exit 2 otherwise). `--pnl-mask-band h` (default 0, finite, `>= 0`) and `--pnl-mask-dwell D` (default 1, an integer `>= 1`) need `--pnl-mask`.

```sh
rcsr --data panel.rcsb --target lbl_h24a_y --fitness pnl --pnl-blocks 8 \
  --pnl-mask "btc_r672" --pnl-mask-band 0.02 --pnl-mask-dwell 168 --save bull.ckpt --json > bull.run.json
rcsr ... --pnl-mask "0 - btc_r672" --pnl-mask-band 0.02 --pnl-mask-dwell 168 --save bear.ckpt --json > bear.run.json
```

The gate (`src/regime_gate.rs`, one function for the mask, `rcsr compose` and the gate search):

* The expression reads columns of the row only (any numeric column of the data, `--vars` or not). Aggregate, meta and building-block operators are refused (exit 2): an aggregate reads the whole column, future rows included. A label-family column, the target, the target's return column or a construction column exits 5 (D13a); a column that is not in the data exits 3.
* The raw state of a row is on when the value is `> 0` (`h = 0`); with `h > 0` it is on above `+h`, off below `-h`, else the previous state. A non-finite value is off. The state starts off at the first row of a group and takes the raw state of that row at once.
* A state change waits until the current state has held `D` rows (the entry row counts), per group, from the group's first row. The state of row `t` reads only rows `0..=t` of its group; the unit test `the_state_of_a_row_reads_only_earlier_rows` shows that a prefix of the rows gives the prefix of the states. Rows of a group must be in time order.
* `D` counts rows of the data file in every slice: every row with a finite time, also a row without a label and a row that a row filter or the missing-cell drop removes from the slices. On hourly rows `D = 168` holds a state for a week in the training fitness, the validation and test books, `rcsr compose` and walk-forward alike, whatever the label stride (a stride-24 label keeps one training row per symbol and day, and the state still counts hours).

The book under a mask:

* A row with the gate off is flat: it earns nothing, pays nothing, and its score is ignored (a non-finite score there does not make the fitness `+inf`).
* Every maximal run of on rows of a group is a book segment like a group or a time block: it starts flat (the band and the minimum hold restart there) and pays its exit at its last row. Entering at the first on row costs one side, leaving at the last on row costs one side. With the slow gate of the composition, the composite `if(gate, A, B)` pays the same costs apart from the seam identity of the plan: `net(composite) = net(A masked on) + net(B masked off) + 2 side J`, with `J` the number of rows at a gate flip that are long on both sides; the masked books pay `side (a + b)` at a flip where the composite pays `side [a != b]`.
* The masked book has one definition over the rows it does not price (#1278). A row without a finite return, such as an unlabelled row of a strided label, carries no position and neither starts nor ends an on-run, whatever its gate state: the on-run of a group is the maximal run of rows that are on or unpriced, bounded by priced off rows and by group changes. The dwell already counts every row of the data file (`rcsr-gate-state/1`, below), so the unpriced rows do not count again in the run. The training fitness (every training row has a return), the validation and test books (`regime_gate::masked_groups`), `walkforward --from-run` and `--front` and the sealed read price this one book, so a walk-forward window equal to the run's test block reproduces `objective.test` on a strided label (`strided_masked_walkforward_reproduces_objective_test`, `sealed_read_prices_the_strided_masked_book`). `objective.validation.mask` and `objective.test.mask` count the priced rows: `on_share` is the share of priced rows on and `runs` the on-runs of this definition.
* For a plain threshold book the masked net equals the net of the unmasked book with the scores outside the mask replaced by a flat score (a flip to flat in the unmasked book is the exit of the masked one); `masked_book_is_the_plain_book_with_the_rows_outside_forced_flat` checks it bit for bit. With a band or a minimum hold the segments restart, so the equivalent book is the sum of the separately priced on-runs (`mask_runs_are_book_segments`, to 1e-12).
* The hindsight bound is computed on the same segments (`masked_bound_matches_brute_force`), so the regret measures the capture of what is reachable inside the regime. A block (`--pnl-blocks`) without a profitable on row exits 2 and names the block. An all-on mask is the plain book: same flags, bounds, hash and regrets (`all_on_mask_book_is_the_plain_book`, `all_on_mask_is_the_plain_run`).
* Sub-book cases of `--selection lexicase` are the on-runs inside each `(group, time block)`; an off row is never part of a case. `--band-units sd` reads the sd of the scores of the on rows only.
* The mask expression, band, dwell and the number of off rows enter the book hash when a row is off, and the off bit of every row enters it through the row flags; a resume with another mask exits 2 like another cost or band. So the hash is a function of the training states: a checkpoint whose training states differ, such as one whose mask came from the kernel over the training rows alone (other off rows under a strided label, dropped rows or a gap between training intervals), exits 2 on resume and the message names `--pnl-mask` (`a_masked_checkpoint_of_the_training_row_rule_refuses_resume`).
* The training fitness and the validation and test books of `--objective` and `--select-rule robust` read one gate state, the evaluation rule `rcsr-gate-state/1` (#1214, #1268, `docs/compose.md` section "The gate menu"): the state of a row comes from the kernel over every row of the data file with a finite time, per group from its first row, never from the first row of the slice and never read through a label, a row filter or the missing-cell drop. The training and validation rows never read a test interval (with the split's embargo) and no slice reads a locked range the command does not open (with its lookback embargo); the state restarts at the first readable row after such a barrier. So a specialist trains under the mask that selects and prices it: the training mask equals the evaluation states of the same rows (`training_mask_equals_the_evaluation_states_on_a_strided_label`). In the validation and test books every on-run is its own group and the rows outside are dropped. `objective.spec.pnl_mask` records `{expr, band, dwell, state_rule, train_state_rule}`, `objective.validation.mask` and `objective.test.mask` record `{expr, band, dwell, on_share, runs}` and `unmasked_net_pnl`, the net of the same formula without the mask, for reference. `search_fitness.mask` records `{expr, band, dwell, off_rows}` when a row is off. A training or validation row inside a barrier (a split whose training and validation rows do not all precede its test rows or lie outside its test intervals) exits 3.
* `--sample-rows` with `--pnl-mask` exits 2 before any row is read (#1247): gate state runs row to row over every row of the data file, and a hash sample changes every state after the first dropped row. `rcsr compose` and `rcsr switch` exit 2 on the flag too.
* The device scores the masked book (#1244): the mask bit rides in the flags byte of the device book, a row outside the mask is never interpreted and never long, and a non-finite score there is ignored. `--pnl-mask` with `--gpu` ranks on the device, bit for bit with the CPU masked book on the device's own `f32` predictions, and the reported values stay the exact CPU masked book (`docs/gpu-backend.md`). The exception is `--band-units sd`: the device sd reads every row and the CPU sd the on rows only, so `--pnl-mask` with `--band-units sd` and `--gpu` exits 2, and the automatic backend prices that book on the CPU and names the reason in `backend_reason`. `--position top_tercile` with a mask exits 2.
* Under `--split temporal-intervals` every `(group, training interval segment)` is also cut at the mask on-runs, and the book restarts flat at each training interval segment. The gate state restarts only after a barrier: after a test interval with the split's embargo it takes the raw state of the first readable row (`the_gate_restarts_after_a_test_interval`), while across a data gap or a validation interval between two training segments it carries on over the rows of the data file in between (`training_states_follow_the_evaluation_rule_across_a_data_gap`). The gate columns join `--vars` in `--embargo auto`, so a gate with a long lookback lengthens the embargo after each test interval.
* `rcsr walkforward --from-run` and `--front` of a masked run price the masked book on each test window (see `docs/walkforward.md`).

Why the constants keep the metric fit. A fixed linear structure (`[1, tanh z24, tanh z3, vol]`, `h = 4`, stride 4, 5 bp per side) fitted five ways and priced exactly (net train / validation / test):

| fit of the constants | 5 bp | 10 bp |
|---|---|---|
| OLS on the vol-scaled label (`--metric squared`) | 25.52 / **2.87** / 7.17 | 20.83 / **1.89** / 6.16 |
| `\|r\|`-weighted logistic on `1[r > 0]` | 28.47 / 1.96 / 6.91 | 23.80 / 0.96 / 5.90 |
| `\|A\|`-weighted logistic on `1[A > 0]` (hindsight-DP advantage) | 26.19 / 2.03 / **7.25** | 18.43 / 0.26 / 6.16 |
| exact coordinate search on train net | 28.65 / 1.83 / 6.89 | **24.80** / 0.52 / 5.91 |
| smooth P&L (sigmoid positions) | **29.06** / 1.35 / 7.00 | 24.41 / 0.17 / 6.04 |

The P&L-aligned fits raise train net but not validation net. Turnover is set by the structure, not by the constants, so the leverage is in ranking structures by exact P&L.

#### `--pnl-excess xs-mean`: the excess over the cross-section (#1179)

The long/flat net pays for market beta. With `p_i` the position and `e_i` the excess return, `sum p e = n (mean(p) mean(e) + cov(p, e))`: in a rising training sample a book earns the first term by being long, with no timing skill. `--cash-return m` removes a constant drift; it cannot remove a market that rises in one block and falls in the next. `--pnl-excess none|xs-mean` (default `none`, the book above bit for bit) chooses the benchmark of the fitness excess:

```text
none     e_i = r_i - funding_i - cash_return
xs-mean  e_i = (r_i - m_t) - funding_i      m_t = mean of r_j over the book's rows j with t_j = t_i
```

* `m_t` is the equal-weight mean of the finite returns of the training rows at the row's timestamp (exact time equality), summed in row order: the return of the equal-weight universe the book can trade. Under `--pnl-mask` the universe is the rows with the gate on, in the training book and in the masked validation and test books alike. A timestamp with one row gives that row a relative return of exactly 0 (its excess is `-funding`).
* A book that holds every symbol or none at each timestamp earns no gross under `xs-mean`, so a pure market-timing tree never scores below 1 (`xs_mean_removes_common_drift`); a symbol that beats its cross-section scores its relative edge (`xs_mean_rewards_relative_edge`).
* The hindsight bound, every `--pnl-blocks` block bound, the interval segments of `--split temporal-intervals` and the mask on-runs are all taken on the same excess (`xs_mean_bound_matches_brute_force`, `xs_mean_composes_with_the_mask_and_interval_segments`). A training slice or block with no profitable path exits 2, for example a panel with one symbol, where every relative return is 0.
* Needs `--fitness pnl` and `--cash-return 0` (exit 2 otherwise): the benchmark is the cross-section, never a cash or interest rate. `rcsr switch` reports its gate-cut profile, fitness and bound on the excess (`excess: xs_mean`; [`walkforward.md`](walkforward.md#two-books-and-a-gate-rcsr-switch-1185)). `rcsr compose` takes pools searched under the flag with the same flag: it prunes on the training excess, ranks composites on absolute net and alpha and reports `xs_excess_net` ([`compose.md`](compose.md)). `--gate-search` exits 2 on it.
* The fitness alone changes. The validation and test books, `--select-rule robust`, the finalist choice and walk-forward keep the absolute net; `walkforward --from-run` of an `xs-mean` run reproduces `objective.test.net_pnl` (`xs_mean_reports_absolute_net`). The positions stay long-only.
* `objective.validation` and `objective.test` gain `xs_excess_net` beside `net_pnl`: the net minus `sum_t p_t m_t`, with `m_t` the timestamp mean of the usable rows of that slice (a row without a score still counts in the mean). Under the missing-score rule of the book it is the net of the same book on `r - m` (`xs_excess_net_is_the_net_over_the_timestamp_mean`); on training rows it equals the fitness net.

#### `--cash-return train-mean`: the drift of the training rows (#1273)

`--cash-return train-mean` (needs `--fitness pnl`) sets `m` to the mean return of the book's training rows and prices the fitness excess as `e_i = r_i - funding_i - m`. `m` is the drift of the assets' own returns (buy-and-hold), never an interest, bond or T-bill rate. It removes the constant market drift from the regret, so the fitness measures timing over the average move of the traded assets.

* `m` is the mean of the return column over the training book rows of the split, in simple-return units, after the row filters and the missing-cell drop. Under `--pnl-mask` it is the mean over the rows with the gate on, the rows the book can trade. It reads the training rows only (`cash_return_train_mean_reads_training_rows_only`) and is computed once, before generation 0.
* Only the fitness reads `m`. The validation and test books, `--select-rule robust`, `objective.spec.cash_return` and walk-forward keep cash at 0, so every reported net, Sharpe and alpha is measured against non-interest cash at 0 or buy-and-hold (`cash_return_train_mean_keeps_reports_at_cash_zero`).
* `search_fitness` gains `cash_return` (the number) and `cash_return_source: "train_mean"`; both are omitted for a constant. The book hash covers the mode, so a resume with another value exits 2.
* `--pnl-excess xs-mean`, `rcsr compose`, `--gate-search` and `rcsr enumerate` exit 2 with `--cash-return`.
* The device scores the uploaded CPU excess, so `--gpu` ranks on the same excess.
* The device scores the excess the CPU built and uploaded, so a `--gpu` run ranks on the same excess; `device_xs_mean_parity` checks the totals and the regret bit for bit on the device's own `f32` predictions.
* The mode enters the book hash: a resume with another `--pnl-excess` exits 2. `--json`: `search_fitness.excess` and `objective.spec.pnl_excess` (`xs_mean`), and `xs_excess_net`; all are omitted under `none`, so a run without the flag is byte-identical.

#### The seam identity of a two-branch gate (`rcsr switch`, #1185)

A composite `if(greater(g, c), A, B)` of two fixed books holds `A` on the rows whose gate value is above `c` and `B` on the others. Let `masked_a` be the book that holds `A` on the rows in state `A` and is flat elsewhere, every run of those rows starting flat and paying its exit (the `--pnl-mask` book of `A` under that state), and `masked_b` likewise for `B`. The gross terms add up. At a row pair of one book run whose state changes, with `a` the position of the row in state `A` and `b` that of the row in state `B`, the masked books pay `side (a + b)` and the composite pays `side [a != b] = side (a + b - 2 a b)`. Every other pair costs the same in both. Hence

```text
net(composite) = masked_a + masked_b + 2 side J,   J = state changes of one run with a long row on both sides
0 <= net(composite) - masked_a - masked_b <= 2 side N K   for N groups and K gate flips per group
```

The identity holds for any row state; for a slow gate the best composite is, up to the seam term, the pair of masked optima, so the branches can be searched separately and the gate couples them only through `J`. `rcsr switch` reports the identity at the best cut (`gates[].best.seam`), and `the_seam_identity_holds` (`src/switch.rs`) checks it on 200 random panels against the masked `FitnessBook` to `1e-9`. The same command gives the exact net of the composite at every cut in one sort and one sweep, and the k-switch hindsight bound of the pair; see [`walkforward.md`](walkforward.md#two-books-and-a-gate-rcsr-switch-1185).

#### `--fit-accept fitness`: keep a fit only when the fitness is not worse (#1078)

Under `--fitness pnl` a candidate is changed by two objectives in a row: the fit minimises `--metric` (squared error on the label), then the long/flat regret scores the tree. The position is `1[pred > threshold]`, so only the sign boundary of the prediction matters to the score, and the squared-error fit puts it where the regression wants it. `--fit-accept fitness` scores the candidate with its pre-fit constants too and keeps the fitted tree unless the unfitted one has a strictly lower error (or a finite error against a non-finite one). A tie keeps the fitted tree, so under the metric fitness on the scoring rows, where the fit does not raise the error, the rule changes nothing except the extra score. The comparison is exact (`<` on the stored errors) and a pure function of the two scores, so it draws no random number and does not depend on `--threads`.

After a device failure that follows the fit, the loss path (`finish_on_cpu`) compares the CPU fit with the pre-fit tree, not with the fitted tree it starts from; the decision is counted once under `lost_batch`.

Where it runs: the CPU offspring fit, the restart fill, `refit_and_reeval` (the carried members under `--predictor-samples`), `GpuSearch::score` (the pre-fit score is the screening score of every candidate, the snapshot is taken before the redundant-constant fold, so the device fit, the CPU tail and the fallback fits all pass through it), the CPU refit after a lost device batch, `refit_survivor` (screening survivors), `refit_exact` (finalists) and the prune refit. A CPU fit under a device score is scored on the CPU under `fitness`. The overlap pipeline has no pre-fit score; `pipeline_fit_safe` is false under `fitness` and the synchronous fit batches run. The setting travels with `FitSettings` (`src/search/fit_route.rs`) and `Config`, never in a thread-local, so pool threads and scoped threads see it.

Seeds (#1117). `prepare_seeds` binds, simplifies and folds each seed, fits it on the full training sample and scores it before generation 1. Under `fitness` it keeps the pre-fit seed (after `fold_constants`) and passes both trees through the same `simplify`, `canonicalize_seed`, `simplify`. The seed with the lower error on the training rows wins by the same rule (`accept_fit`); a tie keeps the fit. Under `--fitness pnl` a seed that comes from an earlier run keeps the sign boundary that run selected. The cost is one extra score per seed, once per run. `seeds[].fit_kept` in `--json` is `true` when the fit is kept, also when nothing was fitted or the fit moved nothing, and `false` when the pre-fit seed won. It is absent under `always`.

Counters (#1117). Under `fitness` only, every decision between two scored trees is counted by path: `offspring`, `restart`, `carried`, `device`, `lost_batch`, `survivor`, `finalist`, `prune`, `seed`. A fit that moved nothing (the pre-fit and fitted trees hash equal) is not a decision. The development log fit record has `fit.accepted` and `fit.rejected` for the generation (`docs/dev-log.md`). The run JSON has `search.fit_accept`: `{"accepted":A,"rejected":R,"by_path":{"offspring":[a,r],...}}`, with `A` and `R` the sums over `by_path`. The counts cover the whole run: the checkpoint carries the totals (`fit_accept` record, `docs/checkpoint.md`) and a `--resume` continues them. A checkpoint without the record restarts the counts at zero. They are a pure function of the gate results, so they do not depend on `--threads`. The `finalist` path counts per distinct finalist of the reported archive rebuild: under `--reject-fixed-position` with a book, the #848 fallback runs a second rebuild when the first front is empty, and only the rebuild whose front is returned is counted. The QD refit after the generation loop (`--qd-policy`, survivor path) and the finalist, prune and seed paths reach the run JSON only, never a development log record. Under `always` nothing is written.

#### `--book-target COL`: fit on one label, price the book on another

`--book-target COL` names a second `forward_return` label of the `--target-spec` file. The constants are fitted with `--metric` on `--target`; the long/flat book (the `--fitness pnl` regret, the validation and test books) is priced on `COL`.

```sh
rcsr --data dev.rcsb --target lbl_h24_y --book-target lbl_h1_y --target-spec dev.targets.json \
  --time ts --group-by symbol --split temporal --validation-frac 0.3 --objective sharpe \
  --position long_only --threshold 1e-30 --cost-bps 5 --fitness pnl
```

* The book label must declare a `return_column`; without one the run exits 2 naming the book column, because the book would be priced on the fit label.
* The book spec supplies `return_column`, `horizon_seconds`, `entry_offset_seconds`, `cost_bps` and `cost_in_label`. Rows of one group closer than the book horizon exit 2, so an hourly book can sit on a daily fit label. Without the flag the same command exits 2 on the overlap of the daily label.
* The book rows are the rows with a finite book return. A row with a NaN fit label stays in the fitness, validation and test books and gets a position. The constant fit, `--weight` and `--fit-rows` read only the rows with a finite fit label, and the centre and scale statistics use those rows. `train_rows`, `validation_rows` and `test_rows` count fit rows; `search_fitness.rows` counts book rows. A block whose fit labels are all NaN exits 2 and names the block. The device search keeps such rows on the GPU: it fits the rows with a finite fit label (or the `--fit-rows` draw from them) in a fit context of their own and scores every book row (`docs/gpu-backend.md`, Fit rows of `--book-target`). `--metric slope` with the device fit arm keeps the CPU search with a backend reason.
* `pareto[].fitness` (and the `--select-require-edge` gate that reads it) scores the member on the book rows, the same rows the search ranks. `FitnessBook::totals`, `block_totals` and `band_pass` panic on a prediction vector of another length.
* The purge at the test boundary and the validation boundary is the larger `required_purge_seconds` of the two specs, so no training row has a fit or book label window that reaches the validation or test block.
* `--book-target` equal to `--target` is the plain run. A column missing from the spec file, a label that is not `forward_return`, multiple targets or no trading `--objective` exit 2. A book label or its construction columns in `--vars` exit 5 like the fit label.
* `--json` adds `objective.book_target`, `objective.book_target_spec` (the book label's spec entry) and `search_fitness.book_target` only when the book label differs from `--target`. The book hash covers the book returns, so resuming with another book column exits 2. `walkforward --from-run` and `--front` read `objective.book_target_spec` and price the same rows: every row with a finite book return, under the book label's return column, horizon and stride (#1291, `docs/walkforward.md`, Labelled rows); `ladder --sr-run` and `ablation score` price the same book (#1311).
* The interaction with `--band` and `--min-holding` is not specified or tested for this flag. The book spec prices whatever rule those flags set; no test covers the pair.

### 3.6 Exhaustive enumeration of small classes (`rcsr enumerate`, #1183)

One search run behaves as one trial: seeds of one configuration end on different training bests. The campaign finalists have 1 to 6 nodes, and at those sizes the class is small enough to score completely. `rcsr enumerate` scores every expression of a small class exactly once on the training book of a `--fitness pnl` run and reports what the evolutionary search cannot: the certified best fitness of the class per size, the gap of a finished search to it, and one family-wise p-value for the whole class (docs/overfitting.md 3.12). Exhaustive symbolic regression has a published precedent: Bartlett, Desmond and Ferreira, "Exhaustive Symbolic Regression", IEEE Transactions on Evolutionary Computation 28(4), 2024.

```sh
rcsr enumerate --data dev.rcsb --target lbl_h1_y --target-spec dev.targets.json \
  --time ts --group-by symbol --split temporal --validation-frac 0.3 \
  --objective sharpe --position long_only --cost-bps 10 --pnl-blocks 4 \
  --vars "$VIEW" --ops add,sub,mul,div,abs,exp,square,tanh,logistic,gauss \
  --max-size 4 --cuts 16 --top 50 --null-shifts 99 --seed 20260101 \
  --compare-run run.json --emit-seeds seeds.txt --json --out enumerate.json
```

The command takes the flags of the run (`--fitness pnl` and `--cpu` are implied), builds its training book through the search parser, with its lockbox and target guards, and stops before any search.

**Class.** Every tree of at most `--max-size` nodes over the normalised `--vars` and the unary and binary `--ops`, with no constant leaf. Variables are standardised, so the root cut is the only constant a threshold rule needs. Trees are generated by size, bottom up: operator position in `--ops`, then child sizes, then child positions. The class and its order depend on `--vars`, `--ops` and `--max-size` only.

**Canonical forms.** A tree is left out when an earlier tree has the same book at every cut of the rank grid: the right child of `add` and `mul` never precedes the left one; `sub(a, a)` and `div(a, a)` are left out at every node; at the root, `exp`, `tanh` and `logistic` (strictly increasing, and the grid is defined on ranks) are left out, and so are `square` (the order of `abs`) and `gauss` (the reversed order of `abs`) when `abs` is an operator. `class.raw` counts every ordered tree and `class.canonical` the scored trees. `canonical_forms_keep_every_book` checks that the skips lose no book at `--max-size 3` on a random panel. With 32 variables and the ten campaign operators:

| size | raw | after the child skips | canonical | cumulative canonical |
|---:|---:|---:|---:|---:|
| 1 | 32 | 32 | 32 | 32 |
| 2 | 192 | 192 | 32 | 64 |
| 3 | 5,248 | 4,192 | 3,232 | 3,296 |
| 4 | 80,640 | 62,016 | 41,056 | 44,352 |

**Cuts.** `--cuts Q` (even, 2 to 64, default 16). The cuts of a tree are quantiles of its own training predictions: long-row shares `0.5 * 0.7^j`, `j < Q/2`, for `tree > cut` and the same shares for `tree < cut`, the tail-dense grid #1094 recommends over the exact cut. A cut lies between the order statistics around rank `n - round(s n)` (above) or `round(s n)` (below). A tree with fewer than `Q` distinct values uses every midpoint between its distinct values, on both sides. The grid reads predictions only, never returns. The order statistics come from the 16 high bits of the `total_cmp` order key: only the bins that hold a wanted rank are gathered and selected, and a position of the total order is one bit pattern, so the values are those of a full sort (`grid_selection_equals_a_full_sort`).

**Score.** Every cut is priced by `FitnessBook::block_totals` and `fitness_of` on the explicit prediction `tree - c` (above) or `c - tree` (below), with `c` the cut moved by the run's `--threshold`: the reduction and the fitness the search ranks by, with its blocks, lambda, statistic, cost, `--min-trades` and `--pnl-excess`. The reported fitness equals `FitnessBook::regret` of the printed expression evaluated by `expr::eval`, bit for bit (`enumerated_fitness_is_the_book_of_the_printed_expression`). `FitnessBook::cut_sweep` is not used: it sums the gross in rank order, and its test (`cut_sweep_equals_the_book_at_every_cut`) holds it to the book within a relative 1e-9, not bit for bit. A tree with a non-finite training prediction is dropped and counted in `class.non_finite`; a tree with one distinct value has no cut (`class.constant`). Trees are scored in work units on `--threads` workers and merged by class position, so the report does not depend on the thread count.

**One pass per tree (#1257).** The cuts of one tree differ only in the long bit of each row, and the shifted books of the family null have the seam flags, block ids and threshold of the observed book: only `excess` and the block bounds differ. `BookFamily::cut_totals` walks each 8,192-row segment once per tree. It computes `tree - c` (or `c - tree`) for every cut exactly as the explicit prediction, keeps the long bits of a row in one `u64` (at most 64 cuts per pass; a tree with more cuts, up to 124 at `--cuts 64`, is priced in chunks of 64 in cut order), and counts flips, exits, long rows and non-finite rows once per cut. Then each book adds its `excess` into the lanes of `FitnessBook::block_totals` in ascending row order, lane `(row - segment start) % 32` per block, and folds lanes and warps as `block_totals` does. With AVX the long bits come four cuts at a time where no `tree - c` can overflow (elsewhere the scalar path also flags non-finite rows), and two books share one lane-major pass: the rows of one lane add into registers, sixteen cuts at a time, in ascending row order. A short row adds `+0.0`, which leaves a lane unchanged: a sum that starts at `+0.0` is never `-0.0` under round to nearest. Every `(book, cut, block)` sum sees the same additions in the same order as `block_totals` on the explicit prediction, so the totals are equal bit for bit (`book_family_cut_totals_equal_block_totals`). The #1183 loop stays as the test reference `pass_reference` (`fused_pass_equals_the_reference_pass`), and `enumerate_report_is_unchanged` pins the report byte for byte against the #1183 output after deleting `timing` and `work`.

**Reuse.** The class keeps trees whose predictions equal those of another scored tree bit for bit. Such a tree keeps its place in the class, its counts and its books; only its work disappears. The proofs use IEEE 754 binary64 with round to nearest even and no fused multiply-add, and every class operator maps NaN to NaN, so twins also share the non-finite rule.

| rule | pattern | twin | why the bits are equal |
|---|---|---|---|
| `abs_of_nonnegative` | `abs(u)`, `u` rooted at `abs`, `exp`, `square`, `gauss` or `logistic` | `u` | the five operators return `+0` or more for every non-NaN input (`exp` is `+inf` above 700, `square` is `a * a`, `gauss` is `exp((-a) * a)`, `logistic` is `1 / (1 + exp(-a))`), and `abs` clears a sign bit that is already 0 |
| `even_of_reversed_sub` | `f(sub(b, a))`, `f` in `abs`, `square`, `gauss`, `sub(a, b)` earlier | `f(sub(a, b))` | rounding to nearest is symmetric, so `b - a` is `-(a - b)` bit for bit (both `+0` when `a == b`), and the three operators are even bit for bit: `abs`; `x * x`; `(-x) * x` is `-(x * x)` for either sign of `x` |
| `even_of_abs` | `square(abs(y))`, `gauss(abs(y))` | `square(y)`, `gauss(y)` | `abs(y) * abs(y)` and `y * y` have the same magnitude and sign; `(-abs(y)) * abs(y)` and `(-y) * y` are both `-(y * y)` |
| `self_product` | `mul(a, a)` when `square` is an operator | `square(a)` | the same instruction, `a * a` |
| `root_mirror` | `sub(b, a)` at the root, `sub(a, b)` earlier | `sub(a, b)`, cut by cut | below |

`add` and `mul` are commutative bit for bit up to NaN payloads, so after a substitution the children go back into class order. `Class::build` computes the canonical form of every entry bottom up, applying the rules at each node until none applies; every rule moves to an earlier entry. A scored tree whose canonical form is another scored tree copies that tree's outcome after the parallel phase. When the canonical form is not scored (a root skip, for example `exp(y)` for `abs(exp(y))`) or is a left-out self pair such as `sub(p, p)`, the tree is priced as before. A reused tree counts once, under the first rule of the table that its canonical form applied. With 32 variables, the ten campaign operators and max size 4 the copies are 96 (`abs_of_nonnegative`: `abs(abs(x))`, `abs(abs(abs(x)))`, `abs(abs(tanh(x)))`) and 496 (`even_of_reversed_sub`: `abs(sub(b, a))`); `even_of_abs` and `self_product` copy nothing at that size because their twins are root skips. Inside larger trees all four rules apply (`reuse_counts_match_a_brute_force_rewrite` holds the counts to a rewriter over expression trees).

A root `sub(b, a)` is the negation of `sub(a, b)`, not a copy: 6,640 such mirrors at 32 variables and max size 4. The work unit evaluates the mirror and its cut grid after pricing the twin. When every mirror cut has a twin cut on the other side at the exact negated value, each mirror constant is the negated twin constant (`Cut::constant` is `value - t` or `value + t`, and rounding commutes with negation), so the mirror's `tree - c` and the twin's `c' - tree'` are the same `f64` up to the sign of a zero, and every row has the same long bit at any threshold, 1e-30 included. The mirror's fitness at each cut is then the twin's at the paired cut on every book, and its chosen cut is the first minimum in its own cut order. Two adjacent order statistics of opposite sign can give midpoints that differ in the last bit; then the guard fails and the mirror is priced in full (`work.mirror_priced`). The guard result of the first batch of books holds for the later batches. `reused_outcomes_equal_priced_outcomes` holds every reused outcome to the outcome of pricing that tree alone, on a panel with a mirror that fails the guard.

**Shared children.** A work unit holds the scored trees that share their larger child, for example `add(x, u)`, `mul(x, u)`, and `sub` and `div` in both orders over one `u`. The unit evaluates `u` once and each tree as its root operation over `u` and a column, with the same `f64` operation per row as the column evaluator (`apply_rows_matches_the_whole_tree`).

**Report** (`rcsr-enumerate/1`): `book` (rows, groups, blocks, statistic, threshold, cost, bound, `book_hash`), `split`, `class` (counts per size, `cuts_scored`, `books`: distinct books by a hash of the per-block totals, `bits = log2(canonical x Q)`), `best[]` per size and `top[]` (the `--top` best trees at their own best cut, ties in class order) with fitness, net, exposure, entries, entry timestamps, the tree, the side, the cut and its share, and the expression `(tree - c)` or `(c - tree)` in original units with every constant exact (through `expr::denormalize`), so the position rule `pred > threshold` of the run applies unchanged. `top[].validation` prices the frozen expression on the validation rows (objective, net, Sharpe, trades, exposure), and `top[].p_family` is its family-wise p-value under `--null-shifts`. `work` counts the trees `reused` per rule of the reuse table, `mirror_priced` (root mirrors whose grids do not pair), `priced` (the scored trees not reused) and `book_batches` (passes over the class, one per 20 books). `arm` is `cpu`, or `device` under `--gpu`.

**Device arm (#1258).** `--gpu` scores the class on the device. Every scored tree is evaluated in `f32` on the resident training columns, in batches of up to 256 trees, and cut on the grid of its own `f32` predictions (exact order statistics on the device, then `rank_grid` or `midpoint_grid` on the widened values); one kernel prices every cut of every tree of a batch on every book. Each `(tree, cut, book)` total equals `FitnessBook::block_totals` of `tree - c` on the widened `f32` prediction vector bit for bit, so the two arms differ only through the `f32` predictions. The device fitness ranks the class and gives the family null (`null.best`, `null.observed`, `top[].p_family`). The CPU then prices in `f64` the `max(4 --top, 200)` best trees at their device cut and the device best of each size; `best[]` and `top[]` rank by that CPU fitness, and each member reports its `device_fitness`. The device prices every scored tree (`work.reused` is 0). A device refusal or failure exits 1, with no CPU fallback. Kernels, parity rule, memory plan and measured throughput: `docs/gpu-backend.md`, enumerate device arm.

**Gap to a search.** `--compare-run run.json` reads `pareto[]` (`expression_exact`, `complexity`, `k_constants`, `fitness.train_regret`) of a `--fitness pnl` run and prints, per front member, `search_fitness`, `class_size`, `class_best` and `gap = search_fitness - class_best`. A member with a constant is `tree - c` or larger, so its tree has `class_size = complexity - 2` nodes (the cut and the subtraction add 2); a member with no constant uses the run threshold as its cut, so its tree has `class_size = complexity` nodes (`cut` says which). `class_best` is the best class member with at most `class_size` nodes: a smaller tree under a strictly increasing root (`exp`, `tanh`, `logistic`) has the same book, so with one of those operators in `--ops` this is the class optimum at that node count. A positive gap is fitness the search left inside the class; a negative gap means the search used a constant or an operator outside the class. A run whose `search_fitness.book_hash` differs from this book exits 2.

**Seeds.** `--emit-seeds FILE` writes the `top[]` expressions, best first, one per line; `--seed-file`, `walkforward --expr` and `protocol seal` read them.

**Refusals.** Exit 2: a band or minimum-hold book, `--pnl-mask`, `--sample-rows` (the certified optimum and the shared-shift null are claims about every training row of a contiguous series; refused before any row is read), a non-zero `--cash-return` (the benchmark is cash at 0, with no interest input), `--missing-score`, `--seed-expr`, `--seed-file`, `--eval-expr`, `--resume`, `--save`, `--reselect`, `--reselect-run`, `--gate-search` and its flags, an operator that is not unary or binary, `--max-size` above 4 without `--allow-large` (the message gives the class count and the number of book passes), `--null-shifts` from 1 to 18 and fewer distinct shifts than `R`. A class with no finite member exits 1.

**Cost.** One tree costs one evaluation (its root operation when its unit shares a child), one binned selection for the grid, one walk over the rows for the long bits of every cut, and per book one pass that adds the excess of the long rows; up to 20 books share one pass over the class. The ignored test `enumerate_cost_per_tree` measures CPU seconds per scored tree at the campaign training shape (306 groups x 7,403 hours, 2,265,318 rows, 4 blocks, 16 cuts) on 4 threads at idle priority on cores 0, 1, 4 and 5 of the i7-3770K, load average 3.0 to 8.9:

| pass | 1 book | 5 books | 20 books |
|---|---:|---:|---:|
| #1183 loop (`pass_reference`), the 504 trees over 3 variables, ten operators, max size 4 | 0.491 | 1.718 | not run |
| fused pass, the same 504 trees | 0.109 | 0.157 | 0.341 |
| fused pass, every 64th tree of the 32-variable class (693 trees), one unit per tree | | | 0.397 |

The stride sample shares no child and reuses no tree, so it bounds the class from above: 32 variables, the ten campaign operators, max size 4 and `--null-shifts 19` (20 books in one pass) cost at most 44,352 x 0.397 = 17,600 CPU seconds (4.9 CPU hours) per cell. The device arm (`--gpu`, #1258) takes 0.98 ms per tree on 1 book and 9.64 ms per tree on 20 books at the same shape, 428 s for that cell and 1,001 s for max size 5 on 1 book (`docs/gpu-backend.md`, enumerate device arm).

## 4. Hardware

### 4.1 The machine we have

| | |
|---|---|
| CPU | Intel Core i7-3770K, 4 cores / 8 threads, 3.5 GHz |
| Vector ISA | **SSE4.2 + AVX (128/256-bit), no AVX2, no FMA** |
| RAM | 31 GB |
| GPU | NVIDIA RTX 3060 (Ampere, `sm_86`, 12 GB) |
| Toolchain | rustc 1.99 (pure `std`, no dependencies), CUDA 13.0 runtime, `nvcc` 12.0 |

What this implies:

* **Only 4 physical cores**, so island parallelism tops out around 4×; the
  measured 3.5× on the first problem is close to that ceiling.
* **No AVX2/FMA**, so 4-wide `f64` and 8-wide `f32` are the practical SIMD
  widths, and hand-written SIMD is needed (the compiler will not vectorise a
  tree walk — LLVM refuses to vectorise loops containing a `switch`).
* **FP64 on the RTX 3060 is 1/64 of FP32** (~0.2 vs ~12.7 TFLOPS), so any GPU
  work must be FP32 to be worthwhile.

### 4.2 The NVIDIA DGX Spark (GB10)

| | |
|---|---|
| SoC | GB10 Grace Blackwell, CPU and GPU dies joined by NVLink-C2C |
| CPU | 20 Arm cores (10× Cortex-X925 + 10× Cortex-A725), SVE2 |
| GPU | 48 SMs, 6 144 CUDA cores, ~2.5 GHz → **≈ 31 TFLOPS FP32** |
| Compute capability | **`sm_121`** (consumer Blackwell, not datacentre `sm_100`) |
| FP64 | **1/64 of FP32 ≈ 0.5 TFLOPS** |
| Memory | **128 GB LPDDR5X, ~273 GB/s, coherent and unified** |
| Software | DGX OS (Ubuntu, aarch64), CUDA 13.0+ |

Sources: NVIDIA DGX Spark hardware guide; Chips and Cheese's GB10 analysis;
NVIDIA RTX Blackwell whitepaper (FP64 = 1/32 or 1/64 of FP32).

The two facts that matter: **unified memory** (the dataset and the whole
population can stay resident — no per-generation upload) and **weak FP64** (the
GPU path must be FP32, with FP64 reserved for final verification of survivors).

### 4.3 Plan

**On this machine [partly implemented]**

1. Keep the CPU search authoritative and dependency-free (**done**).
2. Parallel islands with `std::thread` (**done**).
3. De-duplication and early stopping (**done**).
4. A batched **GPU evaluator** (`--features cuda`) with a measured 274–715×
   speed-up over the reference `f64` tree walk on the RTX 3060 (**done**;
   see `docs/gpu-backend.md`). Wiring it into the generation loop is the next
   step.
5. SoA data + column-oriented evaluation: the evaluator with explicit 4-wide
   `f64` AVX is implemented, wired into the search (`--no-simd` to disable) and
   measured in §3.3; caching sub-term columns is the remaining step.
   **[wired]**
6. `-C target-cpu=native` and PGO recipes are documented and measured once in
   §3.3; neither is forced in the repository. **[recipes documented]**

**On the DGX Spark [planned]**

The kernel already has the right shape (postfix programs, block-per-expression,
FP32, fused reduction); the work is to scale and target it:

1. Build for **`sm_121`** with CUDA 13 (`RCSR_CUDA_ARCH=sm_121`). This is a
   consumer Blackwell target, so datacentre flags such as `sm_100` will not run.
2. Move to **unified memory** (`cudaMallocManaged`) so the dataset and bytecode
   need no explicit copy — 128 GB of coherent memory is the point of the GB10.
3. Batch the **whole population** (all islands) into a single launch, so launch
   latency disappears at ~10⁶ evaluations per launch.
4. Use larger blocks and consider splitting very wide datasets across several
   blocks per expression with a two-pass reduction.
5. Keep **FP64 for the final check** of the surviving front only: FP64 on GB10 is
   1/64 of FP32 (~0.5 TFLOPS).
6. **Do not oversubscribe the 273 GB/s** memory bus: hand off between CPU
   evolution and GPU evaluation rather than running both flat out.

The status of the GPU path in this repository is in
`docs/gpu-backend.md`.

---

## Bibliography

1. dos Reis, Caminha & Penna (2024). *Benchmarking symbolic regression constant
   optimization schemes.* arXiv:2412.02126.
2. Kommenda, Kronberger et al. (2013). *Effects of constant optimization by
   nonlinear least squares in symbolic regression.* EUROCAST.
3. Keijzer (2003). *Improving symbolic regression with interval arithmetic and
   linear scaling.* EuroGP.
4. Chen, Xue, Banzhaf & Zhang (2023). *Relieving genetic programming from
   coefficient learning via correlation and linear scaling.* GECCO.
5. Pawlak, Wieloch & Krawiec (2015). *Semantic backpropagation for designing
   search operators in genetic programming.* IEEE TEVC 19(3).
6. Moraglio, Krawiec & Johnson (2012). *Geometric semantic genetic programming.*
   PPSN.
7. Vanneschi, Castelli & Silva (2014). *A survey of semantic methods in genetic
   programming.* GPEM.
8. Deb, Pratap, Agarwal & Meyarivan (2002). *A fast and elitist multi-objective
   genetic algorithm: NSGA-II.* IEEE TEVC 6(2).
9. Laumanns, Thiele, Deb & Zitzler (2002). *Combining convergence and diversity
   in evolutionary multi-objective optimization.* Evolutionary Computation 10(3).
10. Smits & Kotanchek (2005). *Pareto-front exploitation in symbolic regression.*
    GPTP II.
11. Luke & Panait (2006). *A comparison of bloat control methods for genetic
    programming.* Evolutionary Computation 14(3).
12. Hornby (2006). *ALPS: the age-layered population structure.* GECCO.
13. Burlacu, Kronberger & Kommenda (2020). *Operon C++: an efficient genetic
    programming framework.* GECCO Companion.
14. Cranmer (2023). *Interpretable machine learning for science with PySR and
    SymbolicRegression.jl.* arXiv:2305.01582.
15. McConaghy (2011). *FFX: fast, scalable, deterministic symbolic regression
    technology.* GPTP IX.
16. Brunton, Proctor & Kutz (2016). *Discovering governing equations from data
    by sparse identification of nonlinear dynamical systems.* PNAS 113(15).
17. Udrescu & Tegmark (2020). *AI Feynman: a physics-inspired method for
    symbolic regression.* Science Advances 6(16).
18. Kahlmeyer, Giesen et al. (2024). *Scaling up unbiased search-based symbolic
    regression.* IJCAI.
19. Kamienny et al. (2023). *Deep generative symbolic regression with
    Monte-Carlo tree search.* ICML.
20. La Cava, Orzechowski, Burlacu, de França, Virgolin, Jin, Kommenda & Moore
    (2021). *Contemporary symbolic regression methods and their relative
    performance (SRBench).* arXiv:2107.14351.
21. Laumanns et al. — see 9. Deb & Jain (2014). *NSGA-III.* IEEE TEVC 18(4).
22. NVIDIA. *DGX Spark hardware guide.*
23. Chips and Cheese. *Analyzing NVIDIA GB10's GPU.*
24. NVIDIA. *RTX Blackwell GPU architecture whitepaper.*
25. La Cava, Spector & Danai (2016). *Epsilon-lexicase selection for
    regression.* GECCO. arXiv:1905.13266.
26. La Cava, Helmuth, Spector & Moore (2019). *A probabilistic and
    multi-objective analysis of lexicase selection and epsilon-lexicase
    selection.* Evolutionary Computation 27(3). arXiv:1709.05394.
27. Hernandez, Lalejini, Dolson & Ofria (2019). *Random subsampling improves
    performance in lexicase selection.* GECCO Companion.
    doi:10.1145/3319619.3326900.

## Structural identification of reported constants (#257)

The CPU `constant_errors` report (not the GPU fit kernel) tests the rank of the correlation-scaled Gram matrix of the Jacobian by cyclic Jacobi eigendecomposition. A member with `rank < k` has `ill_conditioned: true` and `null` standard errors for the constants that carry the lost direction (`involved`). Runs with the validation gates add `rank`, `condition_index`, `involved`, `std_errors_robust` and `relative_robust`. The GPU fit's `ill_conditioned` label (hi/lo 1e4) is a separate kernel gate. See `docs/overfitting.md` section 3.10.
