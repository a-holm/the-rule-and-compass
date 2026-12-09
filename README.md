# rule-and-compass (🎻 `rcsr`)

A **symbolic-regression** engine written in Rust.

Given a table of numeric columns, `rcsr` searches for short closed-form
expressions `y = f(x1, x2, ...)` that fit the data, trading **error** against
**complexity**, and reports the non-dominated set (the *Pareto front*).

> The name is an old-fashioned English pub sign (1700s style, like *The Three
> Compasses*): the **rule** is the law/equation we recover, the **compass** is
> the measurement — the instrument that finds it.

## What it does

Symbolic regression finds formulas, not just fitted parameters. `rcsr` evolves a
population of expression trees, scores each on **two axes (error and
complexity)**, and returns the front of non-dominated equations — the most
accurate equation at each level of complexity.

Constants inside a candidate are not guessed: each candidate's constants are
fitted by **Levenberg–Marquardt** against the configured `--metric`, so a
candidate with the right *shape* is immediately usable even if its numbers
started out wrong, and the fitted numbers minimise the same loss that ranks the
front. The search may instead use the exact solver portfolio
(`--fit-strategy auto`): closed-form column-pivoted QR when the candidate is
affine in every constant, variable projection (Golub–Pereyra) when it is
separable, and the historical LM path for everything else. `varpro`, `stream`
(out-of-core f64 sufficient statistics) and `gpu` (the #169 batched kernel with
an exact CPU verifier, which fits candidates with at most 20 constants on the
device — least squares for the squared/AIC family, IRLS for `log_squashed`
(#229), L1 IRLS with true-MAE acceptance for `absolute` (#222), Fisher scoring
on the binary label for `log_loss` (#234; the device proposes the constants
and the exact CPU `f64` log-loss judges the proposal and refits every finalist,
and since #289 the search also scores log-loss, Brier and the three hinge forms
with a native label-aware kernel — `hinge` is explicitly the bounded sigmoid
surrogate, not the SVM hinge), the three hinge forms on the same label sign
(`hinge_squared` by Gauss-Newton on the active set, `hinge_ordinary` by
logistic steps while they lower the hinge and then majorise-minimise steps,
`hinge` by the logistic step judged on the sigmoid hinge; every trial is
judged on the configured hinge, a single-class sample is labelled
`single_class`, and finalists are refit by the same schedule in CPU `f64`),
`slope` by the squared warm start and then IRLS on the first differences of
consecutive rows, keeping the incoming constants unless the slope improves
(#236; the additive level stays at the squared fit),
and the exact correlation objective with
a frozen affine gauge
(#224) — and labels every larger or unsupported candidate for the exact CPU
arm; the correlation *scorer* is native on the device since #287;
below 1 048 576 training rows it fits the screened top
`max(32, pop/4)` of each island, and at or above that size every candidate with
constants, so the seed-constant screen cannot cost quality at large `N`) can be
forced individually. With no `--fit-strategy`, or with `auto`, a run on the GPU
evaluator with `squared`, `aic`, `aicc` or `bic`, fitting on, device memory for
the f64 fit rows and a run-level cost model that predicts a win resolves to the
batched kernel with every candidate with constants admitted; every other run
keeps `exact` (no flag) or the structural `auto`, so CPU-only runs are
unchanged, and each resolution is labelled with its reason. For `--metric rank_correlation`/`rank_correlation_signed`
the same arm fits the exact integer rank polish on the device; the same exact
integer sums also **score** every candidate on the device from 4 096 training
rows (#288), and finalists are still rebuilt in CPU `f64`; `rank_correlation_signed`
is the same stage under `1 - rho`, so a reflected model is rejected and a
proposal is judged on the exact oriented score, never on SSE or `|rho|` (#231);
`--metric median` does the same with the exact `f64` median and
`--metric interquartile` with the middle-50 % window mean of `|r|` (fit and
native scoring from 4 096 training rows — the measured crossover of the batched
selection, #226, #232 and #288), and `--metric maximum` fits the Chebyshev
objective by **exact bisection on the error level** per constant (floor 512
training rows; the cost model puts the device ahead above about 3 300 / p rows for p constants, #227, #733) and is scored natively by
the #287 maximum reducer. An explicit `gpu` with a metric that has no device fit
objective is a usage error, because the kernel would otherwise fit a different
loss; use `--metric squared`, `--metric log_squashed`, `--metric absolute`,
`--metric log_loss`, a rank metric, `--metric median`, `--metric
interquartile`, `--metric maximum` or a CPU strategy.
Dispatch is planned per stage, not per run: a calibrated cost model returns
`device`, `cpu` or `split` plus a machine reason, with hysteresis at the
crossover and a route ledger in `--json`/`--run-manifest`. Structural and
arithmetic refusals are a cause set, never a timing test. The routes come from a
pinned calibration (`rcsr calibrate` writes it; `--calibration anchors|probe|<path>`
selects it; the fixed corpus anchors apply when no file exists), so one seed gives
one route and one front in every process. `--dispatch device` skips the cost
comparison only (reason `forced`). `rcsr calibrate` also times the enrich
planner on a synthetic panel (schema `rcsr-calibration/2`, skip with
`--no-enrich`), and `rcsr enrich --calibration anchors|<path>` prices
`--gpu auto` with those rates. See
[`docs/dispatch.md`](docs/dispatch.md).
Every arm falls back to the default LM path when it cannot prove a safe result,
and the default remains the historical LM path bit for bit. `--metric signed`
(the absolute mean residual) is the one non-squared metric with an exact closed
form: its constants are projected in f64 onto the zero-mean-residual manifold by
a constrained least-squares step (two passes, no optimiser), and when no
constant can move the mean the arm says so instead of fabricating a fit. With `--fit-strategy gpu` the squared device LM is the warm start and the exact f64 gate projects each proposal. See
[`docs/optimisation.md`](docs/optimisation.md) §3.0.1.

See [`docs/how-symbolic-regression-works.md`](docs/how-symbolic-regression-works.md)
for a plain-language walkthrough,
[`docs/optimisation.md`](docs/optimisation.md) for the theory and measurements
behind the search strategy, and [`SPEC.md`](SPEC.md) for the precise behaviour.

### Implicit relations

Some laws are level sets rather than functions: a circle `x² + y² = 1` has no
single-valued `y = g(x)`. `--implicit` appends the target as one more input and
searches `f(x1, …, xn, y) = 0`. `--metric implicit` (or the shorthand
`--implicit-derivative`) scores the distance to the level set,
`|f| / ||∇f||`, using the adjoint gradient the fitter already computes. See
[`docs/implicit.md`](docs/implicit.md) for the model, both implicit metrics, the
zero-gradient guard and a worked unit-circle example.

## Build & run

Requires a Rust toolchain (`rustup` recommended). No third-party crates are used.

```sh
cd rcsr-engine
cargo build --release

# demo on the bundled sample: recover y = 2x + 1
cargo run --release -- \
  --data examples/line.csv --target y --vars x \
  --generations 200 --islands 4 --pop 200 --metric absolute
```

Output (human-readable form):

```
  1  complexity=1   train_err=1.455120      test_err=1.216192       y = (0.8446 * x)
  2  complexity=2   train_err=1.096793      test_err=0.609935       y = exp((0.8446 * x))
  3  complexity=3   train_err=0.999970      test_err=1.000090       y = (2.0044 * x)
  4  complexity=4   train_err=0.651494      test_err=0.423752       y = (exp((0.8446 * x)) + (0.8446 * x))
  5  complexity=5   train_err=0.000001      test_err=0.000001       y = (1 + (2 * x))
```

The last row is the answer: `y = 1 + 2x`, exact to the rounding of the data, and
the smaller rows are the cheaper approximations it beat along the way.

```sh
# a trigonometric example: recover y = sin(x)
cargo run --release -- --data examples/sine.csv --target y --vars x \
  --generations 300 --islands 4 --pop 300 --metric squared
```

### Score a formula without searching

`--eval-expr` parses a formula, scores it on the split and exits — no search. It
is the inverse of the printed output, so a printed right-hand side can be pasted
straight back in to re-check it:

```sh
# original units: variables by name, *, ^, sin(...), if(...), ...
cargo run --release -- --data examples/line.csv --target y --vars x \
  --eval-expr "2*x + 1"
#   1  complexity=5   k_constants=2   train_err=0.000000      test_err=0.000000      y = ((2 * x) + 1)
```

With one test block `test_err` is the error on that block; `--json-out FILE`
writes the JSON result to the file.

A syntax error names the offending column:
`--eval-expr "2 * (x + )"` fails with
`expected a number, variable, function or '(' (column 10)` and exit code 2.

### Walk-forward evaluation and backtest

`rcsr walkforward` evaluates one supplied expression over time windows on a
`.rcsb` store (CSV is also accepted), applies a long/flat rule and charges costs
on position changes. It reads the store group by group, uses the same f64
evaluator as `--eval-expr`, and reports per-window and pooled Sharpe, CAGR, max
drawdown, turnover, exposure, hit rate, break-even hit rate, trades and rows as
JSON or Markdown:

```sh
rcsr walkforward --data panel_daily_long.rcsb --target fwd1 \
  --expr 'logistic(r60) - tanh(r120)' --vars r60,r120 \
  --time ts --group-by symbol --horizon 172800 \
  --window '2019,0,1546128000,1546300800,1577836800' \
  --cost-bps 10 --threshold-quantile 0.7 --json
```

Test windows are defined only by time; the purge gap must be at least the
horizon, and the threshold comes from training (or an optional trailing
validation slice), never from the test block. Per-window metrics start every
group flat; pooled P&L carries each group's ending position across a window
boundary and charges the seam term `|p_end - q_start|` (pass
`--pool-reset-flat` for the historical reset). A row with a finite target and
no finite score ends the group's run: the run pays its exit at its last
priced row and the next priced row starts flat (`--missing-score flat`, the
default; `hold` keeps the position and prices the row). The search's
validation and test books use the same rule, and the report names it in
`book.missing_score`. Repeat `--expr` to select among
candidates by their validation error; the test block is never a selection
input. `--select-band` selects those repeated candidates with the long-only P&L
band instead: a screening score admits a measured `epsilon` band, the admitted
set is rescored on full validation rows in exact CPU `f64`, and a deterministic
`(net, turnover, complexity, index)` tie-break picks the finalist; the JSON
carries the surrogate/exact ranks, band width and recall audit. The fold sign
test is reported as not applicable for expanding folds
because `test_k` lies inside `train_{k+1}`. Pass `--device-pnl` to recompute
each test block through the fused f64 long-only reduction (`src/trading_gpu.rs`
plus the CUDA kernel `src/cuda/pnl.cu`) and report it with cash and
buy-and-hold benchmarks; the scalar evaluator stays the reported authority.
Every window also lists the long-only controls (cash, buy-and-hold, constant
long/flat from the training mean, matched-exposure random long seeded by
`--control-seed`) with exposure, turnover, beta and excess over cash; see
`src/baselines.rs`.
`--front run.json` takes the candidates from the Pareto front of a run, carries the run's threshold and per-side cost, defaults `--trials` to the front size (the search trials only when a window is in sample; `--from-run` uses one trial for an out-of-sample book) and refuses a window that tests rows the run trained or selected on (`docs/walkforward.md`).
`--front run.json --all-members` (#1176) also prices every front member alone, with its own carried threshold and band, into `members[]` (per-window and pooled metrics, cost ladder, entry timestamps and per-period series) without changing the selection; `--emit-series` writes the per-period gross, cost, exposure, entries, entry stamps and buy-and-hold net beside `pooled.period_net`, and `rcsr trials --members all` reads one series per member (`docs/walkforward.md`).
`--book-target COL` (#1212) prices the book of a formula fitted on `--target` on another label of the `--target-spec` file, for example a weekly fit traded on a daily book: the book label's return column, horizon, stride and cost set the priced rows, the period grid and the annualisation, the purge of every window is the larger of the two labels' `entry_offset + horizon + delay` (a shorter gap exits 2 and names the label that binds), and the report's `book` block names the book label (`target`), the fit label (`fit_target`) and the `source`: `flag`, or `run` for a `--from-run` or `--front` run searched with `--book-target`, which needs no flag. The candidate id binds both labels; `--device-pnl` and `--batch-pnl` exit 2 with a book label.
Pass `--batch-pnl` to score every candidate on every window in one batch (`src/wf_batch.rs`, kernel `src/cuda/wf_batch.cu`), per window and pooled, with the baseline ladder; finalist values stay exact CPU f64 and batch values are labelled `gpu_proxy`. Its timings are printed in a separate `batch_timings` object, outside `report_sha256`.
`--policy top-tercile` holds the top `floor(n/3)` finite scores of each timestamp long and the rest flat (no threshold); it prices the book of a search run with `--position top_tercile` on an `xs_rank` target made by `rcsr panel rank` (`docs/time-series.md`).

A `.rcsb` walk-forward reads only the columns the run uses (the variables a candidate names, the target, an `f64` time column, a numeric group column) and skips a group in which the current pass wants no row; the printed JSON reports the reads in a `scan` object (`store_columns`, `named_variables`, `projected_columns`, `groups_read`, `groups_skipped`, `value_bytes`), outside `report_sha256`.
`--policy vote --quorum Q` builds one long/flat book from the K repeated `--expr` members: long when at least `ceil(Q x K)` members have `score > own threshold`; `--band` counts votes (`docs/walkforward.md`). When `Q x K` lies up to 0.05 above a whole number (`0.67` of 3 members needs 3 votes), stderr carries a `warning:` naming the votes and a lower quorum; the report is unchanged. `--locked-test --sealed` reads a sealed vote book once (members, quorum, band and thresholds are bound by the candidate id).
`--threshold-fit fitness` fits the cut of every window on its validation slice (training rows without one) by one sort and one sweep of the block fitness (`--cut-min-entries`, default 30 distinct entry timestamps; `--cut-blocks`, default 4; `--cut-lambda`, default 1) and freezes it on the test block. `--threshold-fixed` or the `--from-run` threshold is the reference cut and the fallback. Each window reports a `cut` object with the source-row fitness, the reference cut, the plateau and a 32-cut profile; the trial count is unchanged and the cut rule is part of the sealed candidate (`docs/walkforward.md`).

`rcsr panel spread` prints the market-neutral bucket spread of a feature (for example `clv1` against `lbl_h1_fwd`) in bp with a block-bootstrap interval, on a `--range` that must not reach the declared locked test (`docs/time-series.md`).
`rcsr panel permute-labels --label NAME --block ROWS --seed N` writes the search-capacity null store: the label family `lbl_NAME_*` moves per symbol by one seeded circular-block order over the rows with a finite `y` (and, in a pool of their own, the rows with a NaN `y` and a finite return), while time, symbol, `t1`, `weight` and every feature keep their bytes; its store header carries the `null_store` marker (it survives a copy of the store bytes, and `rcsr enrich`, `rcsr panel rank` and `rcsr panel append` with it as `--data` or `--family` mark their output; `panel append` refuses two different markers), its walk-forward reports carry `null_store`, `walkforward --ledger`, `ladder --locked-test` and `protocol regimes --after-read` refuse it (exit 2), and `rcsr trials` reads its reports only with `--table --null-wf` (`docs/panel.md`).
`--policy band` adds a long-only no-trade band (`--band`, `--min-hold`) whose
associative `Carry2`/`CooldownCarry` is chunk-invariant, and `--policy dp`
adds the exact `O(2n)` hindsight DP as a labelled bound, never as the
strategy's P&L. `--gpu` runs both scans on the CUDA device, bit-identical to the
CPU scans, and names the reason when it falls back to the CPU. See [`docs/walkforward.md`](docs/walkforward.md) for the
semantics and metric definitions, and [`docs/eval-benchmark.md`](docs/eval-benchmark.md) for
the pinned 4M-row benchmark protocol and the measured wall time.

The long-only evaluation protocol builds on it: the UTC windows table `protocol/windows.csv`, a purge of `--entry-offset + --horizon + --delay`, an economics block (Sortino, Calmar, CVaR, break-even cost (null with a `break_even_status` when gross is not positive or no cost was paid), cost ladder, cash, buy-and-hold and equal-weight benchmarks with exposure and beta), a circular block bootstrap with a design effect (`--bootstrap`), block-permutation and matched-exposure nulls (`--null-draws`), DSR, PBO, SPA and BH-FDR, and a candidate ledger with a sealed list and a one-read locked test (`--ledger`, `--locked-test`, `rcsr protocol`). A candidate id binds the procedure, the data hash and the build commit; the procedure binds every input of the row rule in one `rows=` line (the fit label column, the run's `preparation.fill`, the book label, #1312), so a sealed candidate read under another fit label, or a list sealed by another build, exits 3 and the refusal names the cause. `rcsr protocol freeze` records the files the sealed-read verdict uses (the candidate table with its frozen thresholds, a development table, the subwindows and years calendars) in the ledger before the final seal, and `rcsr protocol verdict` (#1238) judges the sealed reads against them: gates S1-S5, R1, R2, P1 and D1-D3, the verdict good, promising, not confirmed or falsified, Holm for the secondaries when the primary is good, and report-only parts, years and strata ([`docs/overfitting.md`](docs/overfitting.md#315-sealed-read-verdict-rcsr-protocol-verdict-1238)). See the "Long-only evaluation protocol" section of [`docs/walkforward.md`](docs/walkforward.md).

A walk-forward period is one label horizon `S` wide, or one label stride when the target spec carries a wider `stride_seconds` (`rcsr enrich` writes it for `stride=` above the horizon; the bucket `floor(t / S)`, equal-weight mean of its rows; without a declared horizon a period is one timestamp) and `periods_per_year = 31536000 / S`, so 8760 for hourly labels, 365 for daily and 52.14 for 168 h. `S` comes from the target spec (a spec without `stride_seconds` whose labelled rows of one group are 2 horizons or more apart exits 2), else `--horizon`, else the median step of labelled rows. `annualization.source` and `annualization.period_seconds` say which. A `--periods-per-year` that conflicts with the target spec exits 2. `rcsr ladder`, `rcsr ablation score` and the search objective use the same width and refuse a spec without `stride_seconds` over sparse labels, and a `stride_seconds` wider than the measured per-group step (exit 2); the ladder JSON carries `annualization {source, period_seconds}`. The search objective uses the same period rule and reports `net_per_row_annualised`.

The search objective, `walkforward`, `ablation score` and `ladder` price one book: the cost (`cost_bps / 2` per side), the return units (`log` is converted with `exp_m1`) and the label window come from the target spec, and `rcsr walkforward --from-run run.json` / `rcsr ablation score --from-run run.json` take the expression, the fixed threshold and the cost of the book the search selected. A `--cost-bps` that differs from the spec is refused; `--cost-override` prices another cost on purpose. Every report carries `cost: {per_side_bps, source, return_units}`, and `rcsr enrich --label long:<h>` needs an explicit `fee=`. `walkforward`, `ladder` and `ablation score` price the rows of the search's books (#1291), named in `split.labelled_rows` (`labelled_rows` in the `ablation score` report). A threshold book needs a finite return and a finite fit label (the spec's label column). Every finite return counts for a top-tercile book (walk-forward `--policy top-tercile`; in the ladder a `--target` spec of kind `xs_rank`, which the search prices only as the top-tercile book), for a run whose `--fill` filled missing labels (mean, median, zero, previous or interpolate; drop and none fill nothing) and for a ladder without a target spec. A run searched with `--book-target` prices every finite return of its book label (`objective.book_target_spec`): `walkforward --from-run` and `--front`, `ladder --sr-run` and `ablation score` (#1311) price it on the book label's return column, horizon, stride and cost, with the larger of the two labels' purge, and a run without `objective.book_target_spec` exits 2. See the "One book from search to evaluation" section of [`docs/walkforward.md`](docs/walkforward.md).

Grammar: `+ - * / ^` (`^` is right-associative and binds tighter than unary
minus), function calls with any arity (`sin(x)`, `min(x, y)`, `if(c, a, b)`),
comparisons (`x > 0`, `x <= y`, `x == 0`), the logical operators
`and`/`or`/`xor`/`not`, the positional constraint `between(x, lo, hi)`,
`require`/`constrain` (a violated constraint makes the candidate infeasible
rather than merely wrong), the opt-in meta operators `complexity`,
`variables`, `constants`, `contains` and `contains_op` (see
[`docs/meta-operators.md`](docs/meta-operators.md)), the opt-in dataset
aggregates `mean(x1)`, `std(x1)`, `median(x1)`, `iqr(x1)`, `sum(x1)`,
`amin(x1)`, `amax(x1)` and `count()` (see
[`docs/aggregation.md`](docs/aggregation.md)), parentheses, the constants
`pi` and `e`, and variable names from your table (the `x0`, `x1`, … fallback
also works). Comparisons are non-associative, so write
`(a < b) and (b < c)`.

`cargo test` runs the unit tests and the end-to-end recovery tests
(`y = x`, `y = x²`, `y = x1·x2`), plus a regression test that constant fitting
reaches machine precision.

### Baseline ladder and add-one-family ablation

`rcsr ladder` prices a long-only baseline ladder on one panel, one set of folds and one cost model, so a searched formula is compared with the right opponents. Every rung is long or flat: cash, buy-and-hold, equal-weight universe, constant long/flat, the zero-parameter target structure, OLS/ridge on the full projection, the best single feature (selection counted), the 20-bin `E[y|vol]`, a naive long-only reversal, a cross-sectional top-tercile basket, `1[f > tau]`, a tuned GBM with the same tree budget per fold, the symbolic-regression score and a matched-exposure random long book. Cash, buy-and-hold and the equal-weight universe are in every table with exposure and beta. The report carries wall seconds and candidate evaluations per rung, net P&L at a cost grid, break-even bp, rank IC with a block interval, MSE in return space, fold and symbol sign agreement, BH-FDR, SPA, DSR, PBO and `N_trials`.

```sh
rcsr ladder --data panel.rcsb --target y60 --return-col fwd60 --time ts --group symbol \
  --windows protocol/windows.csv --scheme expanding --target-spec panel.targets.json \
  --vol-col vol96 --reversal-col ret_1 --signal-col trend96 --sr-run pilot/A2.run.json --out ladder.json --markdown ladder.md
```

`--sr-run` scores the finalist of one search run on every fold; a fold that starts before the run's last seen row plus purge is refused (exit 3) unless `--allow-in-sample`, which labels it `oof:false` and drops it from every pooled statistic. `rcsr ablation score` applies the same check. A run that searched under `--pnl-mask` (`objective.spec.pnl_mask`) exits 2 naming `pnl_mask`: the rung prices the raw formula and cannot price a mask; `walkforward --from-run` prices it.

`rcsr ablation` runs the add-one-family ablation under the decision rule committed in `protocol/ablation.json`: arms `A0` (B0) to `A5`, a fixed generation budget, 3 seeds per arm (5 with `--finalist`), one manifest per arm, a placebo arm and a circular-block-permuted arm. `rcsr ablation prepare` builds the null columns separately per segment of every guarded locked range and its purge band (`--purge-seconds`, `--target-spec`, default 219,600 s) and lists the segments in `<csv>.lockbox.json`. `rcsr --arm A1` writes the arm, the feature-list hash, the generation budget and the generations reached into run.json.

```sh
rcsr ablation plan --definition protocol/ablation.json --data panel.rcsb --target y60 --time ts --group symbol \
  --return-col fwd60 --windows protocol/windows.csv --out ablation \
  --search-args "--objective pnl --cost-bps 12 --validation-frac 0.2 --target-spec panel.targets.json --split temporal"
bash ablation/commands.sh   # prepare, one search and one score per arm and seed, then the verdict
```

The verdict (`ablation/verdict.json`, `ablation/verdict.md`) says ship or drop per family. See [`docs/overfitting.md`](docs/overfitting.md#313-baseline-ladder-and-add-one-family-ablation-implemented).

### Campaign trial accounting

`rcsr trials --wf <reports...> --baseline ladder.json` counts the finalists of a campaign from the pooled out-of-fold series (`pooled.period_net`) of their walk-forward reports: distinct books, single-linkage clusters at `|rho| >= --cluster-rho` as the effective trial count, the DSR at that count, at 10x and at the nominal count, SPA against the best long-only baseline (`rcsr ladder --emit-series`), PBO by CSCV and MinBTL. `rcsr trials --compare A B` compares two runs, or two sets of seeds, with a paired stationary block bootstrap of the per-period difference and a seed-spread z. Reports must agree on the threshold rule, including the fitted-cut fields (`threshold.fit`, `threshold.cut_min_entries`, `threshold.cut_blocks`, `threshold.cut_lambda`); `--threshold-arms` lets a fitted-cut and a fixed-cut report be compared as separate arms. A report whose `annualization.periods_per_year` is more than 1 % off `31536000 / annualization.period_seconds` or (with a period grid, or without `period_seconds`) `31536000 / the median step of pooled.period_time` exits 2 naming both values (#1208, #1328). `rcsr trials --wf <reports...> --table --rule rule.json` (#1177) builds the multi-metric candidate table: one row per series with net at each cost multiple, Sharpe, Sortino, Calmar, drawdown, exposure, entry times, exposure-matched alpha, PSR, positive groups, regime strata and the null quantile; hard gates, then the Pareto front, the average rank with the Friedman statistic and a diversity cap pick the candidates, and every pick gets DSR at `N_eff`, `10 N_eff` and the nominal count (`--prior-trials` adds earlier trials), MinBTL, the Harvey-Liu haircut and StepM and BH-FDR verdicts; `--baseline-wf <path reports...>` (#1271) takes the SPA benchmark from walk-forward or CPCV path reports (rungs `cash` at 0, `buy_and_hold` and one per report; the best by mean feeds SPA, StepM, BH-FDR and `baseline_excess`) instead of a ladder file; `--family-table` (#1269) adds the trials of the sibling horizon tables to the DSR and MinBTL and writes `spa.p_family`, the SPA p times the number of tables (at most 1), which the verdict D2 reads. The rule file is hashed into the output, and a report with a locked read or locked-range periods exits 2. With `freeze` in the rule and `--freeze-map` (#1237) every pick also gets its frozen sealed-read thresholds, the S4 floor, the P1 floor and the D9 drawdown cap, as nearest-rank percentiles of rolling windows over every CPCV path of its configuration, and `max_composites` caps the picks from the composition family (walk-forward reports of `rcsr compose` runs carry `selection.composite`). See [`docs/overfitting.md`](docs/overfitting.md#314-campaign-trial-accounting-rcsr-trials).

Regime strata (#1175): `rcsr protocol regimes` writes a bull, bear and sideways calendar from daily closes (ex-post by default, `--mode causal` for a causal label; locked ranges are written `not_dated`). `rcsr walkforward --regimes calendar.csv --regime-expr <expr>` and `rcsr trials --regimes calendar.csv` report the pooled periods per stratum with switch counts, exposure and alpha against the equal-weight series. Without the flags the output is byte-identical. See [`docs/walkforward.md`](docs/walkforward.md) and [`docs/time-series.md`](docs/time-series.md).

### Two books and a gate (`rcsr switch`)

`rcsr switch` takes the flags of a `--fitness pnl` run, builds that run's training book and stops before any search. For two fixed books `--a` and `--b` (an expression or `flat`) and each `--gate`, it gives the net, cost counts and block fitness of `if(greater(g, c), A, B)` at every cut `c` from one sort and one sweep, the best cut over all cuts and over a grid of `--cuts Q` quantiles with its plateau, the seam identity at that cut and the composite as one exact expression that `walkforward --expr` accepts. It also gives the k-switch bound: the best net of any time-level switch between A and B with at most k switches (`--switches 2,8,32`), which no time-level gate with at most k flips can beat. The bound is a pruning bound, not evidence of an edge, and every number is a training-row value. Gate columns pass the `--pnl-mask` column checks. `--pnl-stat` sets the block statistic of the fitness; under `--pnl-excess xs-mean` net, gross, fitness and the bound are on the excess over the equal-weight timestamp mean (`excess: xs_mean`), with the same flip, exit and seam counts as the absolute book.

```sh
rcsr switch --data dev.rcsb --target lbl_h1_y --target-spec dev.targets.json --vars "$VIEW" \
  --time ts --group-by symbol --split temporal --validation-frac 0.3 \
  --objective sharpe --threshold 1e-30 --cost-bps 10 --pnl-blocks 4 \
  --a "<expression>" --b flat --gate btc_r672 --gate mtf_1d_ma_ratio --cuts 16 --switches 2,8,32 --json --out switch.json
```

See [`docs/walkforward.md`](docs/walkforward.md#two-books-and-a-gate-rcsr-switch-1185).

### Regime-switching composition (`rcsr compose`)

`rcsr compose` takes the flags of the pool searches, a pre-registered gate menu (`--gates`, at most 8 gates with fixed 3-bit codewords, bands and dwells) and the run.json files of a bull pool, a bear pool and an all-weather pool. From the top `--top K` members of each run it builds every composite of the menu: an all-weather member alone (C0), a bull member with cash in the gate-off state and a bear member with cash in the gate-on state (C1), and every bull and bear pair `if(greater(gate, 0), f_bull, f_bear)` (C2). Every composite is one exact expression priced by the long/flat book code, counted in `search.candidates_evaluated` and listed with its description length under the composite code. The choice reads the training and validation rows only (the robust rule plus a non-negative alpha in each gate state); the test rows are priced once the finalist is fixed. The output is a run.json with the per-state net, exposure and alpha, the gate switches per year and the cost paid in switch periods. Every composite whose gate decides between two branches is a switch: the run carries `objective.finalist.switch` and `pareto[].switch`, and walk-forward (`--from-run`, `--front`), `ladder --sr-run`, `--reselect-run`, the seal and the sealed read price it as one book. Its training, validation and test rows, the `--pnl-mask` training fitness, validation and test books and every out-of-sample reader take the gate state of one rule, `rcsr-gate-state/1`: the kernel over the whole readable prefix of the data file, never reading a label, a row filter, a locked range the command does not open or (for a selection read) a test interval. Pools searched with `--pnl-excess xs-mean` or another `--pnl-stat` compose with the same flags (a pool with other flags exits 2): the choice still ranks absolute net and alpha, the pruning bound reads the training excess, and every priced book reports `xs_excess_net` under xs-mean.

```sh
rcsr compose --data dev.rcsb --target lbl_h24a_y --target-spec dev.targets.json --vars "$VIEW" \
  --time ts --group-by symbol --split-table cpcv61/splits.csv --split-id s07 \
  --objective sharpe --cost-bps 10 --gates menu.json --bull bull_s07.run.json --bear bear_s07.run.json \
  --all-weather f1_s07.run.json --top 5 --json --out compose_s07.run.json
```

See [`docs/compose.md`](docs/compose.md).

### Every small formula, scored exactly (`rcsr enumerate`)

`rcsr enumerate` takes the flags of a `--fitness pnl` run, builds that run's training book and stops before any search. It scores every tree of at most `--max-size` nodes over the normalised `--vars` and the unary and binary `--ops` (no constant leaf, canonical forms only) at `--cuts Q` quantiles of each tree's own training predictions, with the same book code the search ranks by. The report gives the class counts, the best member of every size (the certified class optimum), the `--top` members with their validation book, and the expression of each member in original units. `--compare-run run.json` gives the gap of a finished search to the class optimum at each complexity, `--null-shifts R` the family-wise p-value of the class under R shared circular shifts of the returns (White 2000; Romano and Wolf 2005), and `--emit-seeds` writes the top members for `--seed-file` and `walkforward --expr`. One walk over the training rows prices every cut of a tree on up to 20 books at once, and a tree whose predictions equal an earlier tree's bit for bit reuses its outcome (`work` in the report; docs/optimisation.md section 3.6 gives the rules and the measured cost). Above 4 nodes the command needs `--allow-large`. `--gpu` (#1258) scores the class on the device: batched `f32` evaluation, the cut grid from exact order statistics on the device and one kernel for every cut and book, bit for bit the CPU book on the device's `f32` predictions; the device fitness ranks the class and gives the family null, and the CPU prices the reported members again in `f64` (docs/gpu-backend.md, enumerate device arm).

```sh
rcsr enumerate --data dev.rcsb --target lbl_h1_y --target-spec dev.targets.json --vars "$VIEW" \
  --ops add,sub,mul,div,abs,exp,square,tanh,logistic,gauss --time ts --group-by symbol \
  --split temporal --validation-frac 0.3 --objective sharpe --cost-bps 10 --pnl-blocks 4 \
  --max-size 4 --null-shifts 19 --compare-run run.json --emit-seeds seeds.txt --json --out enumerate.json
```

See [`docs/optimisation.md`](docs/optimisation.md) section 3.6 and [`docs/overfitting.md`](docs/overfitting.md) section 3.12.

### Gate search between frozen branches (`--gate-search`)

`--gate-search` searches the gate of a switch itself. The genome is one formula `g` over `--vars`; the two branches are frozen: the finalist of a run (with its threshold folded in), an expression, or cash. A candidate gate is scored at its best cut of the 16-quantile grid of its training values by the `--fitness pnl` book of the one composite that holds `--branch-on` where the gate state is on and `--branch-off` elsewhere (the state is the `--pnl-mask` kernel over `g - c` with `--gate-band` and `--gate-dwell`, under `rcsr-gate-state/1` over every data row, read on the training rows). The front goes to the choice and the pricing of `rcsr compose`: every member is a searched gate with one composite, chosen on the validation rows by the robust rule with a non-negative alpha in each gate state, and the run.json carries the switch of every composite, so walk-forward, `ladder --sr-run`, `--reselect-run`, the seal and the sealed read price it unchanged. Every candidate counts in `search.candidates_evaluated` and every composite pays its full description length (the gate tree under the composite code plus the 4-bit cut).

```sh
rcsr --data dev.rcsb --target lbl_h24a_y --target-spec dev.targets.json --vars btc_r96,btc_r672,mkt_breadth \
  --time ts --group-by symbol --split-table cpcv61/splits.csv --split-id s07 --objective sharpe --cost-bps 10 \
  --gate-search --branch-on bull_s07.run.json --branch-off bear_s07.run.json --gate-dwell 24 \
  --pop 64 --islands 4 --generations 300 --max-complexity 7 --ops add,sub,mul,min,max --json > gate_s07.run.json
```

### Combinatorial purged cross-validation (CPCV)

`rcsr protocol cpcv --start 2017-12-15 --end 2023-11-01 --groups 6 --test-groups 2 --purge-seconds 7200 --embargo-seconds auto --vars "$VIEW" --bar-seconds 3600 --validation-share 0.2 --out cpcv62` writes the C(N, k) splits of N equal calendar groups as a `--split-table` (training and validation intervals already purged before and embargoed after every test group, locked ranges as holes), one walk-forward windows file per split and `cpcv.json`. After one search and one `walkforward --pool-reset-flat --period-grid target` per split (the target grid gives every split the same periods on a group, whatever NaN coverage or gate its formula has; a period where the book prices no row books net 0), `rcsr trials --cpcv-assemble wf_s*.json --splits cpcv62/splits.csv --out-dir paths` joins the test series into C(N-1, k-1) complete backtest paths (López de Prado 2018, ch. 12): path j of group g takes the j-th split that tests g, and every group starts flat and pays its final exit. The paths are walk-forward-schema reports, so `rcsr trials --wf` gives `N_eff`, DSR, SPA and PBO across configurations; the summary gives the path Sharpe distribution. Split reports written with `--emit-series` give every path their per-period series and `entry_times` (#1236), so `rcsr trials --table` gates path rows on net at twice the cost, exposure, entry times and the alpha over buy-and-hold. See [`docs/walkforward.md`](docs/walkforward.md#cpcv).

## GUI

A local web front end ships as a second binary. It is a self-contained
single-page app embedded in the executable, so it has no CDN, framework or
network dependency at runtime and binds loopback only:

```sh
cd rcsr-engine
cargo build --release
./target/release/rcsr_serve --port 8080 --open
# open http://127.0.0.1:8080
```

The tour: paste or open a CSV/TSV and give each column a role (input, target,
time, group, weight, ignore); the Search pane is generated from `rcsr schema`,
with metric, generations, population, islands, complexity cap and seed pinned
and every other flag under **More options**; Run streams NDJSON and grows a
log-scale Pareto chart as solutions arrive; Solutions lists the front and the
selected row shows the formula, constants ± standard errors, train/test error,
AICc/BIC, Durbin–Watson, residual checks, baselines, bootstrap and
cross-validation; **Copy as CLI** emits the exact `rcsr` invocation (including a
here-document when the table was pasted). The page consumes only the JSON
contract: `/api/schema`, `/api/example` and the `/api/run` event stream. See
[`docs/gui.md`](docs/gui.md) for the as-built notes, the event shapes and what
is deferred.
### Start from what you already know

`--seed-expr` (repeatable) and `--seed-file` inject prior solutions into the
search instead of making it start from random trees alone:

```sh
cargo run --release -- --data examples/sine.csv --target y --vars x \
  --seed-expr "sin(x)" --generations 15
```

and reports the processed seed on stderr:

```text
# seeded: complexity=... train_error=0.000000  y = sin(x)
```

Each seed is parsed in original units, simplified, its constants fitted on the
training sample, then inserted into the archive and the initial population of
**every** island. A seed is an elite: it is kept even above `--max-complexity`,
which limits generated offspring, and the run prints a `# note:` when that
happens. `--seed-file` takes one expression per line, skipping `#` comments and
blank lines; both flags can be combined. A malformed seed is a usage error
(exit 2) naming the flag, text and parser column; an unreadable file is an
input error (exit 3). `--json` reports a `seeds` array and `--ndjson` a `seed`
event per seed. See [`docs/seeds.md`](docs/seeds.md) for the processing order,
the elite rule, the file format and the measured before/after numbers.

Every user-written formula (seeds, `--eval-expr`, filters, `--function` bodies
and the HTTP body) is bounded to **4096 nodes** and a root-to-leaf **depth of
256** (a single node has depth 1), and checkpoint tree decoding uses the same
limits. An over-limit or pathologically nested input is rejected with a normal
parser/checkpoint error that names the limit and, for text, the 1-based column;
it never overflows the process stack. `rcsr schema` reports the limits as
`expression_limits`.

## Building blocks

`--function` (repeatable, up to four) supplies a sub-formula the search may
reuse as an operator of its own:

```sh
cargo run --release -- --data examples/sine.csv --target y --vars x \
  --function "wave(a)=sin(a)" --generations 100
```

A definition is `name(a,b)=<expr>` or `name=<expr>` (parameters inferred from
the free variables). The recovered model prints the name, e.g. `y = wave(x)`,
and the definition's constants are shared by every call.
A block costs 1 by default and can be priced with
`--op-complexity "wave=2"` (or `custom0=2`); the Pareto front ranks on that
cost. See [`docs/building-blocks.md`](docs/building-blocks.md) for the syntax,
parameter inference, shared-constant fitting and limits.

## Choosing what "complexity" means

By default complexity is the node count. `--op-complexity "pow=2,sin=1.5"`,
`--complexity-weights "var=1,const=3"` and `--depth-weight 0.5` price
operators, terminals and nesting instead. The configured value is what the
Pareto front is ranked on, what `--max-complexity` limits, and what every row
reports; the defaults reproduce the node count exactly. See
[`docs/complexity.md`](docs/complexity.md) for the formula and worked examples.

## Dimensional constraints

`--units 'x=m,t=s,y=m/s'` declares the dimensions of the inputs and the target;
`--require-dimensions` then rejects every candidate whose dimensions cannot be
reconciled with the target's with an infinite error. The algebra knows the SI
names `m`, `s`, `kg`, `A`, `K`, `mol` and `cd`, and **any other identifier is
its own base dimension**, so `price=USD,volume=shares` catches `price + volume`.
It models dimensions only, not unit identity or scale: declare `volume=m^3`, not
`litre`. Fitted constants are allowed to carry dimensions (a coefficient absorbs
a unit ratio, an intercept absorbs the target's), and each solution reports their
apparent dimensions as a plausibility check. Undeclared names are dimensionless
and column names are never inspected. Units are strictly optional in three
layers: no `--units` changes nothing and adds no output fields; `--units` alone
only reports and never rejects; `--require-dimensions` turns the hard filter on
and is a usage error without `--units`. See
[`docs/units.md`](docs/units.md) for the operator table, the radian/degree and
dB/pH caveats, a worked example and the limitations of a hard filter.

## Meta operators

`complexity(e)`, `variables(e)`, `constants(e)`, `contains(e)` and
`contains_op(e)` describe the shape of a subexpression: node count, distinct
input variables, constant leaves, and whether an input or an operator is
present. They are opt-in (`--ops complexity,...`), return one value per model
rather than one per row, and are cached when the node is built. Because they
describe the model rather than the data, they are useful for self-describing
models and structural conditions, not as a source of row-level signal. See
[`docs/meta-operators.md`](docs/meta-operators.md) for the semantics table and
the caching rule.

## Dataset aggregates

`mean(x1)`, `std(x1)`, `median(x1)`, `iqr(x1)`, `sum(x1)`, `amin(x1)`,
`amax(x1)` and `count()` reduce one input column over the training rows. They
are opt-in (`--ops mean,std,...`), computed once into a small per-column table
before the search and cached in the node, so per-row evaluation cost does not
grow. They are dataset facts, not fitted parameters: no constant slot, no
gradient and no `k_constants`; and the table is built from the training rows
only, never the test split. See
[`docs/aggregation.md`](docs/aggregation.md) for the semantics table, the cache
and leakage rules, and a worked recovery example.

## Save and resume a run

A long search can be checkpointed and continued later. The checkpoint carries
the complete search state — configuration, backend (`cpu`/`gpu`), canonical
config hash, populations, per-island RNG states, stagnation and patience
counters, archive, convergence tracker and a data fingerprint — so a resumed run follows the
identical trajectory:

```sh
rcsr --data examples/line.csv --target y --vars x \
     --generations 20 --seed 7 --save run.rcsr
rcsr --data examples/line.csv --target y --vars x \
     --generations 40 --seed 7 --resume run.rcsr
```

`--save-every <N>` sets the interval (default 25 generations); a checkpoint is
also written after 15 minutes of wall time without one, and always on exit. The
exit checkpoint carries the exact f64 post-refit archive and its `archive_hash`
beside the search archive (labelled `error_kind`). A `--time-budget` stop is
resumable: `--resume` continues it and may set a new budget. The checkpoint
records version, build commit, binary SHA-256, device, driver and threads;
`--resume` refuses a mismatch unless `--allow-build-change` is given. A different CPU count (`threads`) is reported and never refused. It also refuses a different target spec (sha256 recorded in the checkpoint), exit 2. Saves are crash-safe: temp file, `fsync`, atomic rename,
with the previous good generation kept as `run.rcsr.prev`. Saving does not
consume randomness, so it cannot change the result. The saved search settings
win on resume (an explicit flag that differs from the saved value, including `--variation`, `--qd*`, `--units` and `--require-dimensions`, exits 2); only the generation budget may be raised, and data that does not
match the saved fingerprint is refused. A CPU checkpoint is never silently
continued on the GPU (or vice versa): `--resume` refuses the backend change
unless `--allow-backend-change` is explicit. See
[`docs/checkpoint.md`](docs/checkpoint.md) for the versioned text format, the
determinism guarantee and its limits.

`--refit-band` (default `inf`) refits every finalist exactly after a device-fit search. `--refit-band 0.001` refits only the trees near the lowest error and is opt-in (#495: 6 of 26 paired runs reported a different front with `0.001`). Under `--fitness pnl` a reported member may keep its carried constants when the refit changes its book (#850).

`--run-manifest <path>` records the evidence needed to reproduce a long run:
the commit recorded when the binary was built, the SHA-256 of the running binary, the CUDA toolkit it was built with (`binary.cuda_build`, `null` in a CPU build), the data file
checksum and sample fingerprints, the resolved configuration, seed, backend,
device/driver/CUDA, process UTC start/end and phase timings; `total` equals
`timing.total_seconds` in the result JSON. `rcsr verify-manifest` re-checks it
against the current binary (or `--binary <file>` for a preserved one), data and
config and exits non-zero on any mismatch. `--json-out <path>` publishes the final JSON result
atomically instead of streaming it. See
[`docs/run-integrity.md`](docs/run-integrity.md).

## Using it from other programs

`rcsr` is built to be driven by scripts and agents.

* **stdout carries only the result; stderr carries the human log.** So
  `rcsr ... --json > result.json` and `rcsr ... --json | jq .pareto[0]` do the
  right thing.
* **`rcsr schema`** prints a self-describing JSON document (every option, its
  type, default and meaning; plus the exit codes). An agent can discover the
  interface without reading the source.
* **`--json`** emits one JSON object; **`--ndjson`** streams one object per line
  (`start`, `progress`…, `solution`…, `done`) for long runs.
* **Deterministic**: the same `--seed` gives the same answer, and the seed is
  echoed in the output.
* **Bounded time**: `--time-budget <seconds>` guarantees the process returns. `--interim-chunk` skips the end-of-run report of a chunk that stops on it ([docs/checkpoint.md](docs/checkpoint.md#interim-chunks)). `--wall-budget <seconds>` stops on the process clock, which includes the table load and the preparation, and `--final-reserve <seconds>` defers the final refit of a chunk that reaches the generation limit with too little wall budget left ([docs/checkpoint.md](docs/checkpoint.md#wall-budget)). A chunked run totals its search seconds in `search.cumulative` of `run.json`; `elapsed_seconds` stays the last process ([cost of a chunked run](docs/checkpoint.md#cost-of-a-chunked-run)).
* **stdin**: `--data -` reads the table from standard input.
* **Bounded memory**: `--max-memory 2GB` refuses an input whose estimated
  footprint would exceed the budget, with exit 3 and a fix, instead of being
  SIGABRT/SIGKILL'ed. A CSV is estimated from its measured rows × columns plus
  preparation (calibrated on 6- and 90-column runs, never a multiple of the file
  size). A `.rcsb` store is estimated exactly from its header: resident dtypes
  (values only for numeric columns, the extra `i64` copy, 4-byte codes),
  dictionaries, row groups, the used-column projection and GPU/fit copies, plus
  25 % slack. The full rows load whenever that fits — on the 3.9M × 56 panel the
  estimate is 7.83 GB against a 7.26 GB measured peak, instead of the old
  61.71 GiB that produced a 577k-row sample. A store that does not fit is
  refused; sampling is explicit via `--sample-rows N` (mutually exclusive with
  `--force`, still budget-guarded, and refused with `--pnl-mask`, `rcsr compose`, `rcsr switch` and `--gate-search`, whose gate states need every row) and is recorded as `full_rows=false` in
  the preparation block, manifest and dev log. When a store is read with
  `--vars` and `--time`, the default **projects the read** to those variables,
  targets, `--weight`, `--time` and `--group-by`: only those blocks are read,
  the guard charges only them, and the resolved hash and column list go into
  `--run-manifest` (`--no-project` restores the full-column load for an A/B
  run). `rcsr
  import` writes a versioned `.rcsb` store (format v2: per-column
  `f64`/`i64`/`u32` dtypes, 4-byte dictionary codes, nanosecond-safe i64 time);
  v1 stores still load. See [`docs/data-format.md`](docs/data-format.md).
* **Market data as a typed layer**: `rcsr::ohlcv` resamples OHLCV exactly
  (open=first, high=max, low=min, close=last, flows summed), keeps gaps and
  flags zero-volume/partial bars, understands crypto 24/7 and NYSE/LSE
  sessions with holidays, half-days and DST, applies splits/dividends while
  keeping raw prices, verifies symbol splices, and joins higher timeframes
  only after their bucket has closed. `rcsr::features` supplies causal
  `ta:core`/`ta:full`/`exotic:cheap`/`candle:geometry`/`cross:btc` features and
  a next-open forward label with symmetric cost. See
  [`docs/ohlcv.md`](docs/ohlcv.md).
* **Incremental feature enrichment**: `rcsr enrich --data old.rcsb --out
  new.rcsb --features returns,ma,vol,atr,rsi,bollinger,vz,range,candle,donchian,calendar,lags,xs,btc,cross,mtf`
  appends pre-computed columns without rebuilding rows: existing value/code
  blocks are copied byte for byte, dtypes and dictionaries survive, a duplicate
  name needs an explicit `--replace`, and every change is chunk-size stable.
  Windows are causal and gap-aware, warm-up is reported per column, and the
  `py15m` group reproduces the 35 legacy enrichment columns on a committed
  parity fixture, the `compact` group emits the exact 52-column smoke/parity
  subset at the 15 m base, the `flow` group materialises `vwap` plus the nine
  derived OHLCV/flow columns (taker ratios, trade intensity, average trade
  size, Amihud illiquidity, zero-return share, OBV z-score, CVD proxy and VWAP
  deviation) with the documented zero-volume/zero-trade and gap policies, the
  `mtf` group emits all 36 multi-timeframe columns
  (`mtf_<1h|4h|1d>_<leaf>`), joined only after the higher bar has closed with
  explicit `bar_age` staleness (the same resample and causal join dispatch to
  the device under `--features cuda` and `--gpu on`), the engine-tail kernels
  cover return/MA parameters, `don20`/`don96`, stochastic, ATR/ADX/DI,
  Bollinger and the registered exotic statistics with `O(n)` blocked extrema
  and one shared gap policy (`r16`, `r96` and `don96` no longer fall through
  the compact guard), the benchmark family (`btc_*`, `eth_*`, `rel_*`,
  `beta_*`, `cross_ret1`, `cross_beta20`, `beta384`) joins the BTC and ETH
  series by exact timestamp on the device and the per-timestamp market means
  (`mkt_*`, `breadth`, `dispersion`, `rel_mkt*`, `avg_corr`,
  `btc_volume_share`) run one thread per timestamp in the CPU addition order
  (`--features cuda`, tiers per column in `rcsr schema` `gpu_feature_parity`),
  the point-in-time membership as-of join (`src/cuda/pit.cu`: an `as_of <= t` merge with chain
  resets and `lookahead_violations`; bitwise vs the CPU reference, membership decisions stay on
  the CPU, `rcsr panel build --gpu auto|on|off` runs it),
  the `price_action` group adds the continuous
  candle geometry and multi-bar structure of #261 (`clv16 body16 rng_atr
  prev_range_pos inside_s outside_s engulf_s harami_s run8 nr4 trend96`;
  `batr` is shared with `compact`) with strict zero-range/zero-volume and gap
  masks, the opt-in `trend` group (#932, not in the default set) adds 27
  long-term columns on closed UTC days (20/50/100/200-day MA ratios and
  slopes, the 52-week Donchian position and distances, 4 to 52 week momentum
  and their `_z` versions scaled by the 20-day volatility; daily bars are
  the `mtf_1d_*` bars and a window over a missing day is `NaN`,
  a store with the family declares a 366-day lookback
  embargo, and the device path shares the MTF daily resample and join), and
  the `cross` group adds the complete #273 BTC/ETH benchmark
  context, equal-weight market state, breadth, dispersion, average-correlation
  proxy, ex-self relative returns and `[-1,1]` PIT cross-sectional ranks. On
  the CUDA path one device `(time,symbol,row)` permutation serves every rank
  column, with non-members and NaN keyed last. The
  fused flow and price-action device producers materialise their twelve and
  eleven derived columns from one base pass per family, with a declared
  `bitwise`/`1e-12` tier per column (`feature_registry.parity_tier`). The
  default financial feature set is registered in `rcsr schema`
  (`feature_registry`): every available column has a tested producer, and
  registered-but-unavailable derivative columns fail closed with the missing
  dependency instead of being silently dropped; `availability_matrix` counts available and
  unavailable columns per family and `docs/default_financial_features.json` lists every
  registry column with its PIT rule, dtype, unit and proving tests. The `engine_catalogue` block
  enumerates all 254 engine names (216 in
  `all,py15m,ta:full,exotic:cheap,cross:btc` plus 38 compact-only names) with
  family, warm-up, availability, exact formula and the explicit canonical
  mapping for every name shared by several groups. The CPU path is always
  available; a per-family cost model

  decides CPU vs GPU and records the reason, GPU builds read only the required
  source blocks into a bounded pinned ring and copy them straight to the device
  (no full `Table`), report the GPU column share, and the 3.9M-row measurement
  keeps only the families that actually beat the CPU on the GPU. On the
  16.1M-row OHLCV panel the GPU feature phase is **1.49x** the CPU (72.1 % of
  columns dispatched, zero fallbacks) while end-to-end wall is decided by the
  append write; the output checksum is computed while the blocks stream, so a
  multi-gigabyte store is never read twice. GPU output blocks share a 64 MiB
  arena and a pinned chunked D2H copy, and cost model v2 charges the measured
  `BW_write` separately from kernel and transfer time. See
  [`docs/ohlcv.md`](docs/ohlcv.md#incremental-enrichment-rcsr-enrich-issue-200).
* **Point-in-time panels**: `rcsr panel membership|build|audit` ranks coins by
  trailing liquidity **as of** each rebalance, keeps delisted names while they
  trade, never forward-fills across a listing/delisting/migration, verifies
  splice ratios, charges both sides and the final exit, supplies a
  matched-exposure random-long benchmark, refuses 2026H2 in every runner, and
  emits a checksummed provenance manifest with a lockbox-coverage block.
  `panel build --resume` caches one atomic **binary** part per symbol, keyed by
  the input store SHA-256, the membership decisions and the settings; a fully
  warm run reads the parts only (it does not parse the store) and reproduces a
  byte-identical panel. `panel membership --cache` keys the membership table the
  same way. `prep --resume` caches one checksum-keyed spool per symbol;
  `--snapshot` embeds a verified archive snapshot. See
  [`docs/panel.md`](docs/panel.md).
* **Default hourly PIT panel v2**: `rcsr panel snapshot|base|membership|build|validate`
  builds `panel_hourly_default.rcsb` in staged, cacheable steps. `snapshot` hashes
  every archive and lists the duplicate and invalid-OHLC bars. `base` keeps only
  full four-bar hours (`cov15m`), collapses identical duplicate instants, flags
  differing ones and stores the unit of each source. `--symbols <file>` on
  `snapshot` and `base` keeps only a pinned symbol universe (for example the
  output of `rcsr-acquire universe`). `build` keeps point-in-time
  members, numbers listings, fails on an undeclared level jump and refuses the
  lockbox. `validate` runs V1-V12 and exits 3 on a failure. See
  [`docs/panel.md`](docs/panel.md#default-hourly-panel-v2-259).
* **Stable exit codes**: `0` success, `2` usage error, `3` input error,
  `4` no finite solution, `6` device failure under an explicit `--gpu` (#604).

```sh
# machine-readable
rcsr --data examples/sine.csv --target y --json | jq '.pareto[-1].expression'

# discover the interface
rcsr schema

# stream progress as NDJSON while it runs
rcsr --data examples/sine.csv --target y --ndjson --progress --time-budget 5

# read the table from a pipe
cat examples/line.csv | rcsr --data - --target y --top 3
```

```jsonc
// rcsr --data examples/line.csv --target y --json
{
  "tool": "rcsr", "version": "0.1.0", "seed": 0, "metric": "absolute",
  "target": "y", "variables": ["x"], "train_rows": 30, "test_rows": 10,
  "generations_run": 200, "converged_early": false, "elapsed_seconds": 1.9,
  "null_control": null,
  "baselines": {
    "mean":   { "train_error": 2.0034, "test_error": 2.2496 },
    "linear": { "train_error": 4.8e-7, "test_error": 7.6e-7 },
    "knn":    { "k": 5, "train_error": 0.1299, "test_error": 0.2503,
                "reference_rows": 30, "train_query_rows": 30,
                "train_query_sem": null, "test_query_rows": 10,
                "test_query_sem": null, "capped": false }
  },
  "residual_tests": {
    "n": 30, "lags": 6, "durbin_watson": 2.0,
    "ljung_box":     { "statistic": 2.01, "df": 6, "p_value": 0.919 },
    "breusch_pagan": { "statistic": 0.159, "df": 1, "p_value": 0.690 },
    "skewness": 0.008, "kurtosis": -0.667
  },
  "pareto": [
    { "rank": 5, "complexity": 5, "train_error": 5.3e-7,
      "test_error": 5.2e-7,
      "constant_errors": {
        "dof": 28, "ill_conditioned": false,
        "constants": [ { "value": 1.0, "std_error": 4.1e-7, "relative": 4.1e-7 },
                       { "value": 2.0, "std_error": 3.2e-7, "relative": 1.6e-7 } ] },
      "expression": "(1 + (2 * x))",
      "expression_exact": "(1.0 + (2.0 * x))" }
  ]
}
```

A graphical front end for the same contract is designed in
[`docs/gui.md`](docs/gui.md): schema-driven forms, a live Pareto plot, the
split made visible on the grid, and a "Copy as CLI" action on every search.

### Full option list

```
rcsr --data <file|-> --target <col> [--vars a,b,..]
     [--max-memory size] [--force] [--sample-rows N] [--skip-malformed]
     [--dtype col=continuous|boolean|categorical,..] [--max-levels N]
     [--weight col]
     [--metric <name>] [--generations N] [--islands I]
     [--pop P] [--max-complexity K] [--seed S] [--test-frac f] [--ops list]
     [--seed-expr expr] [--seed-file path]
     [--implicit] [--implicit-derivative] [--function def]
     [--op-complexity spec] [--complexity-weights spec] [--depth-weight w]
     [--split random|temporal|group|temporal-group|temporal-intervals|auto] [--time col]
     [--split-table csv --split-id id] [--embargo seconds|auto]
     [--date-only error|utc-midnight|session-close] [--time-unit s|ms|us|ns] [--tz offset]
     [--group-by col] [--no-project] [--project n|auto] [--view k] [--gap N] [--folds K]
     [--lags K | --lag-set k,..|default] [--history-frac f]
     [--validation-frac f] [--select-by train|validation|aicc] [--require-validation]
     [--objective mse|pnl|sharpe|log_growth] [--position long_only|top_tercile] [--threshold f]
     [--cost-bps f | --cost-override f] [--slippage-bps f] [--cash-return f|train-mean] [--funding col]
     [--max-position f] [--min-trades n] [--min-holding n] [--band B] [--band-units score|sd] [--allow-short]
     [--fitness metric|pnl] [--pnl-blocks K] [--pnl-block-lambda L] [--pnl-stat mean-sd|mean-semi|cvar] [--pnl-cvar-q q] [--pnl-mask expr] [--pnl-mask-band h] [--pnl-mask-dwell D] [--gate-search --branch-on run.json|expr|cash --branch-off run.json|expr|cash] [--gate-band h] [--gate-dwell D] [--pnl-excess none|xs-mean] [--book-target col]
     [--equivalence-z z] [--noise-lag n|auto]
     [--allow-lockbox] [--lockbox START,END|none] [--lockbox-embargo SECONDS] [--retired retired.json] [--ledger file] [--arm name] [--target-spec file] [--allow-target-structure] [--require-clean-inputs]
     [--gap-break f] [--fill method] [--allow-interpolate] [--outlier-iqr k]
     [--smooth k] [--smooth-centred k]
     [--center mean|median|min|max|none] [--scale std|iqr|range|none]
     [--filter expr] [--exclude expr] [--train-select expr] [--test-select expr]
     [--null-runs N] [--null-block N] [--baseline-samples N] [--bootstrap-error N] [--cv mode] [--cv-k K]
     [--stability B] [--eval-expr expr]
     [--units name=unit,..] [--require-dimensions]
     [--fit-iters N] [--fit-strategy exact|auto|linear|varpro|stream|gpu] [--fit-report] [--fit-rows N] [--fit-fallback-max N] [--fit-polish f64|f32|off] [--fit-max-iters N] [--fit-irls nested|reweighted|reweighted-final] [--fit-thresholds] [--fit-accept always|fitness] [--refit-band F|inf] [--no-fit]
     [--no-dedup] [--no-simd] [--predictor-samples N]
     [--pipeline-depth N] [--threads N] [--variation auto|node|postfix]
     [--no-front-parents] [--prune] [--no-prune] [--prune-rows N] [--prune-budget N] [--reject-constant-offspring] [--reject-fixed-position]
     [--selection lexicographic|afp|lexicase] [--lexicase-cases K] [--same-book-guard] [--migration-interval N] [--restart-interval N] [--restart-policy archive|island] [--restart-isolation N] [--explore-islands K] [--front-scope global|island] [--migration-policy ring|ring-tournament]
     [--mutation-mix classic|extended] [--crossover-internal P] [--adaptive-mix]
     [--fit-samples N]
     [--patience N]
     [--gpu] [--gpu-memory size] [--dispatch auto|device] [--calibration anchors|probe|PATH] [--no-gpu|--cpu] [--qd] [--qd-cells N] [--qd-cell-cap N]
     [--qd-cvt] [--qd-policy] [--qd-uniform] [--qd-random] [--qd-descriptor moments|book]
     [--time-budget seconds] [--wall-budget seconds] [--final-reserve seconds] [--interim-chunk] [--save file] [--save-every N] [--resume file]
     [--allow-backend-change] [--allow-build-change] [--run-manifest file] [--json-out file]
     [--select-rule validation_objective|robust|occam] [--select-blocks K|intervals] [--select-se Z] [--select-block-len L] [--select-delta D] [--select-min-entries E] [--select-require-edge]
     [--reselect checkpoint] [--reselect-run run.json]
     [--format text|json|ndjson] [--json] [--ndjson] [--progress]
     [--dev-log-level summary|full] [--dev-log file.ndjson] [--no-dev-log]
     [--dev-log-every N] [--dev-log-max-bytes size]
     [--top N] [--quiet] [--out file.tsv]
     [--report summary|sensitivity|benchmark] [--report-out file.md]
     [--report-repeats N]
```

Subcommands (`rcsr import`, `rcsr prep`, `rcsr enrich`, `rcsr panel`, `rcsr
walkforward`, `rcsr verify-manifest`, `rcsr dev-report`) carry their own option
lists in `rcsr schema`; the block above is the root search command. The data
pipeline is described in [`docs/data-pipeline.md`](docs/data-pipeline.md):
the documented path is these Rust commands plus the acquisition tool
[`rcsr-acquire`](#acquiring-the-binance-vision-archive). `rcsr dev-report` summarises the optional `--dev-log` NDJSON record.

Input may be CSV, TSV, or whitespace-delimited, with a header row. Numeric
columns can be used as inputs or target; text columns (dates, ticker symbols)
are kept and can be used for splitting. Blank lines and `#` comment lines are
ignored. A data row with a different number of fields from the header is
refused with an input error (exit 3) naming the 1-based line and both counts;
`--skip-malformed` drops such rows instead and reports how many it skipped.
A numeric cell may be missing (empty,
`NA`, `NaN` or `null`, case-insensitively); `--fill` chooses whether those rows
are dropped or filled, and the default leaves them untouched.

## Acquiring the Binance Vision archive

`rcsr-acquire` is a separate pure-std crate in `tools/acquire/`. It has no dependencies and uses `curl` as the transport, so `rcsr` itself holds no HTTP client. It reads the spot monthly kline archive at `data.binance.vision` and has four subcommands.

```sh
cargo build --release --manifest-path tools/acquire/Cargo.toml
A=tools/acquire/target/release/rcsr-acquire

$A list   --out archive --interval 15m             # archive/all_symbols_archive.txt, archive/keys_15m.json
$A fetch  --symbols-file archive/all_symbols_archive.txt --interval 15m \
          --from 2017-08 --to 2026-06 --out data --jobs 4
$A verify --dir data --interval 15m --through 2026-12-31 --snapshot snapshot.json
 universe --archive archive/all_symbols_archive.txt --products prod.json \
          --equities nasdaqlisted.txt,otherlisted.txt --out universe
```

* `list` pages through the bucket listing. Without `--symbols` it writes `all_symbols_archive.txt`. With `--interval` it also writes `keys_<iv>.json`, the published months per symbol. Use `--symbols A,B` to index a few symbols with one request each.
* `fetch` writes `<out>/raw_<iv>/<SYM>/<SYM>-<iv>-YYYY-MM.zip`, the layout `rcsr prep --input` reads. A zip larger than 1000 bytes is never requested again. Every request appends one row to `<out>/downloads_<iv>.csv` (`symbol,interval,month,http_status,bytes,fetched_at`). A 404 is a row too: it marks the listing or delisting month. `--skip-404` does not repeat months an earlier run recorded as 404. `--to` defaults to the previous month, and a month that is not published yet is refused. `--jobs` defaults to 4. Each request retries 3 times.
* `verify` downloads the `.CHECKSUM` sibling of every zip under `<dir>/raw_<iv>/`, compares it with the local SHA-256 and writes the snapshot JSON that `rcsr panel build --snapshot` embeds (`docs/panel.md`, "Snapshot provenance"). Per file it records `vendor_url`, `http_status`, `etag`, `last_modified`, `vendor_sha256`, `local_sha256`, `bytes`, `verified` and `fetched_at`. `coverage_last` is the last day of the newest verified month. `complete` is true only when every zip verifies and `coverage_last` reaches `--through`. The exit code is 1 when any zip is not verified.

* `universe` filters the USDT symbols of the archive list to genuine crypto pairs. Every input is a file, so two runs on the same files give byte-identical output and the command makes no request. It writes `universe_all_usdt_pit.txt` (sorted, one symbol per line) and `symbol_exclusions.csv` (`symbol,rule,detail`, one row per matched rule). Rules: `non-ascii`, `tokenised-stock`, `stablecoin`, `commodity-token`, `fiat`, `leveraged-token` (suffix UP, DOWN, BULL or BEAR, with exceptions such as JUP) and `stablecoin-legacy`. `--products` is the exchange product list (JSON `{"data":[{"s":"BTCUSDT","tags":[..]}]}`): tags `bStocks`, `stablecoin` and `tCommodities` trigger a rule, and a symbol listed there skips the equity name heuristic. A symbol with no entry, such as a delisted one, is a tokenised stock when its base minus a trailing `B` is a ticker in `--equities` (comma-separated NASDAQ-format files: header line, ticker in the first `|` field) or when the base is a single-letter equity. `--config` is a TOML-like file of `key = ["A", "B"]` lists that replaces the matching keys of the defaults in `tools/acquire/universe-defaults.toml`. `--tickers` (JSON array of `{symbol,quoteVolume}`) with `--top-by-quote-volume N` also writes `universe_top_N_by_quote_volume.txt`: the N kept symbols by quote volume (ties by symbol), skipping bases shorter than `top_min_base_len` and bases in `top_exclude`. Point-in-time membership by ADV stays in `rcsr panel`.

Exit codes: 0 success, 1 failed requests or unverified zips, 2 usage error. The data is spot only.

## Choosing how rows are split

Which rows go to training and which to testing is the difference between a
number you can trust and one you cannot. `--split` selects the rule:

| `--split` | training rows | test rows | use when |
|---|---|---|---|
| `random` (default) | a random 75% | the rest | rows are exchangeable (i.i.d. samples) |
| `temporal` | the **first** rows | the **last** rows | one time series; the future must stay unseen |
| `group` | whole groups | other whole groups | you must generalise to *unseen* entities |
| `temporal-group` | the past of every group | the future of every group | panel data: many series measured over one period |
| `auto` | inferred from the columns, and printed | | you want the tool to decide and say why |

A random split of a time series lets the model see the future, and a random
split of panel data puts the same stock on both sides. `rcsr` warns when the
rows look non-exchangeable and a random split was requested.

```sh
# One series: train on the past, test on the future, with a 5-row embargo
# between them so autocorrelation cannot leak across the boundary.
rcsr --data prices.csv --target y --split temporal --time date --gap 5

# Panel data (OHLC for several symbols over the same period): train on the
# past of every symbol, test on its future.
rcsr --data panel.csv --target next_close --split temporal-group \
     --time date --group-by symbol

# Generalise to unseen symbols: hold out whole symbols.
rcsr --data panel.csv --target next_close --group-by symbol

# Let it decide, and report the choice:
rcsr --data panel.csv --target next_close --split auto

# You know exactly which rows belong where: say so.
rcsr --data d.csv --target y --vars x1,x2 \
     --train-select "year < 2020" --test-select "year >= 2020"

# Drop rows first, then let a mode split the rest.
rcsr --data d.csv --target y --vars x1,x2 --exclude "warmup == 1"
```

* `--time <col>` may be a number or a date (`2024-01-31`, `2024/01/31`,
  `2024-01-31T09:30:00`).
* `--group-by <col>` may be text (tickers) or a low-cardinality number.
* `--gap N` drops `N` rows after the train/test boundary (an *embargo*), per
  series in `temporal-group` mode.
* `--folds K` splits the test region into `K` contiguous blocks and reports the
  error of each block next to the mean, so an unstable model cannot hide behind
  a lucky pooled number.
* `--validation-frac f` holds out the last `f` of the training period as a
  chronological validation slice (with a `--gap` purge either side) and
  `--select-by train|validation|aicc` chooses the display order; the test
  block is a scoring-only lockbox and is never used to select. See
  [`docs/overfitting.md`](docs/overfitting.md) for the lockbox argument.
* `--split-table <csv> --split-id <id>` (#1173) assigns training, validation and test from UTC half-open intervals (`split_id,role,start,end`), so a model can train before and after a test interval (the base of combinatorial purged cross-validation; `rcsr protocol cpcv` writes such tables, #1174). A training or validation row is left out when its label window reaches a test interval (the purge of the `--target-spec`) or when it lies within `--embargo` after one; `--embargo auto` is the larger of the label purge and the longest lookback of the `--vars` columns. Training rows are also purged on both sides of every validation interval. Under `--fitness pnl` every contiguous training interval is its own book segment; `--select-blocks intervals` gives the robust rule one block per validation interval; `walkforward --from-run` compares intervals, so a test interval before later training rows is out of sample. A table stamp beyond ±1099511627776 s (2^40 s, `MAX_SECONDS`) and an `--embargo` or label purge above 1099511627776 s exit 2. See [`docs/data-splitting.md`](docs/data-splitting.md#interval-list-splits) and [`docs/time-series.md`](docs/time-series.md).
* `--objective pnl|sharpe|log_growth` chooses the finalist on the validation
  slice by an exact long/flat book (position 0 or 1, never short, cost per side
  on `|delta p|` including the exit, daily `sqrt(365)` Sharpe) instead of the
  fit error. The fit and, unless `--fitness pnl` is given, the archive keep `--metric`. It needs a temporal
  split, `--validation-frac`, a `forward_return` `--target-spec` and
  `--cost-bps` (or a target spec `cost_bps`, which gives `cost_bps / 2` per side; a different flag is refused, `--cost-override` prices another cost on purpose). Rows of one group closer than the label horizon overlap, so the per-row return would be earned several times against one cost: such a book is refused (exit 2); use `long:<h>,stride=<h>` or `long:1`. `--json` adds an `objective` block with the validation and test
  books, cash and buy-and-hold comparisons and the break-even cost.
  With a trading objective every `pareto[i]` in `run.json` also carries `validation_book`: `objective` (the selection score, lower is better), `net_pnl`, `sharpe`, `trades`, `exposure` and `constant`, from the same exact CPU `f64` validation book that ranks the member; `null` when the member has no usable book. Without a trading objective the field is absent.
  Every `pareto[i]` and `objective.finalist` carries two strings for the same tree: `expression` rounds constants to 4 decimals for people, and `expression_exact` prints each constant as the shortest decimal that parses back to the same bits. `walkforward --front/--from-run`, `ladder --sr-run` and `ablation score` price `expression_exact` and say `expression_source` `exact`; a run without it is priced from the rounded string (`rounded`), and `walkforward --locked-test` and `ladder --locked-test` refuse that (exit 3).
* `--fitness pnl` (default `metric`) ranks every candidate in the search by the exact long/flat net
  regret `(B - net) / B` on the training rows, `B` the hindsight DP bound at the same cost
  (lower is better, all-flat is 1). Constants are still fitted with `--metric`. It needs a
  trading `--objective` and exits 2 with `--predictor-samples`, `--fit-samples`, `--implicit`,
  `--max-position` other than 1, multiple targets or overlapping rows. `--band B` and
  `--min-holding K` price the no-trade band of `walkforward --policy band` in the fitness and in
  the validation and test books (#925); `--band-units sd` reads `B` as a multiple of each
  candidate's training-score sd, resolved on the training rows only (with `--pnl-mask`, the gate-on training rows; `objective.spec.band_sd`,
  `band_resolved`). The device holds at most 32 rows (`--gpu` exits 2 above that).
  On the GPU the device scores the regret natively, fused with the program interpreter
  (`search_fitness.scorer_backend` `cuda`); it equals the CPU book on the device's own `f32`
  predictions bit for bit, and every reported value stays exact CPU `f64`. Resume needs every input of
  the book hash (cost, cash, funding, threshold, band, hold, blocks, statistic, mask, split table, rows); the conflict message lists the flags and those given now (an sd-unit checkpoint written
  before the one-pass sd of #945 does not resume). `--pnl-blocks K` (1 to 64, default 1 = off) cuts the training
  timestamps into `K` blocks, scores each as its own long/flat book and ranks by a statistic of
  the block regrets, so a formula that earns in one regime only scores worse. `--pnl-stat`
  picks it: `mean-sd` (default) the mean plus `--pnl-block-lambda` (default 1.0) times their
  standard deviation, `mean-semi` the mean plus lambda times the downside semi-deviation of the
  block captures (only blocks that lose against cash cost), `cvar` the mean of the worst
  `ceil(q K)` blocks (`--pnl-cvar-q q`, default 0.25). With many blocks use lambda about
  `2 / sqrt(K)`: lambda `t / sqrt(K)` keeps the t-statistic test level `t` across block counts.
  The device computes every statistic bit for bit like the CPU.
  `--pnl-mask <expr>` (with `--pnl-mask-band h` and `--pnl-mask-dwell D`) scores only the rows inside a causal regime gate, so bull and bear specialists can be searched: rows outside are flat, every run of on rows starts flat and pays its exit, a row without a return (an unlabelled row of a strided label) neither starts nor ends a run in any book or walk-forward window, and the training fitness and the validation and test books read one gate state, `rcsr-gate-state/1` (the whole readable prefix of the data file; `--pnl-mask-dwell` counts rows of the data file in every slice, so 168 is a week on hourly rows under any label stride; `--gpu` scores it on the device, except with `--band-units sd`, which exits 2; `docs/optimisation.md`).
  `--gate-search` (with `--branch-on`, `--branch-off`, `--gate-band h` and `--gate-dwell D`) searches a regime gate over `--vars` between two frozen branches: each candidate is scored at its best 16-quantile cut by the composite book, and the front is chosen and priced by `rcsr compose` (CPU only; `docs/compose.md`).
  `--pnl-excess xs-mean` (default `none`) scores the excess over the equal-weight mean return of the training rows at each timestamp instead of over cash, so the fitness pays for timing and selection relative to the cross-section, not for market beta; the validation and test books, robust selection and walk-forward stay absolute and `objective.validation` and `objective.test` gain `xs_excess_net` (needs `--fitness pnl` and `--cash-return 0`; `docs/optimisation.md`).
  `--cash-return train-mean` (with `--fitness pnl`) credits the fitness book with the mean return of its training rows, the assets' own drift and never an interest rate; validation, test, reports and walk-forward keep cash at 0 (`docs/optimisation.md`).
  `--book-target COL` prices the book on another label of the same target spec (fit on `--target`); a row with a NaN fit label and a finite book return stays in the book and leaves the constant fit.
  `--reject-fixed-position` (off by default) rejects trees whose position cannot depend on the
  inputs, such as `gauss(c * x)` or `exp(c * x)` at threshold 0, before the constant fit and keeps them
  off the front, and with a trading `--objective` refuses such a member as finalist; `run.json` reports `validation_book.fixed_position` for every member. See [`docs/optimisation.md`](docs/optimisation.md).
  `--json` adds `search_fitness` and a `fitness` block per
  Pareto member (`block_regret` with blocks). See
  [`docs/walkforward.md`](docs/walkforward.md) and
  [`docs/optimisation.md`](docs/optimisation.md).
* Time-ordered runs, runs with a target spec and runs with `--require-validation`
  run the **validation gates** (section 3.10b of `docs/overfitting.md`): a
  noise-scaled supported front on the validation slice (`--equivalence-z`,
  `--noise-lag`), per-member comparisons against the mean, linear and
  target-structure rungs, a structural identification flag, and a verdict
  `signal | no_signal | unvalidated | not_gated`. Without a validation slice the
  verdict is `unvalidated` and nothing is selected; `--require-validation`
  refuses such a run (exit 2).
* Normalisation statistics are computed from the **training rows only**; the
  test set never influences the model's input scaling.
* A split whose training **or** test rows fall inside the guarded box is refused (exit 3). Resolution order: a lock declared by `--lockbox`, `--locked-test` or the store sidecar is the guarded box; undeclared data, the protocol default and `--lockbox none` keep the legacy 2026H2 box (`2026-07-01 .. 2027-01-01`). `--allow-lockbox` opens the legacy box only; a run never opens a declared lock. Builders (`prep --label`, `panel base`, `panel build`, `panel append`) refuse rows inside a declared lock (exit 3) unless `--allow-lockbox`.
  The same central guard covers `rcsr run`, `rcsr walkforward`, an explicit
  `rcsr panel build` window and a labelled `rcsr prep`; see
  [`docs/panel.md`](docs/panel.md#the-2026h2-lockbox).
* The protocol locked test (2025-07-01..2026-07-01, or the range declared with the data) guards every evaluator: search, `walkforward`, `ladder`, `ablation`, `enrich` and `audit`. Undeclared data gets the default. `--lockbox none` is the only opt-out and the report records `"source":"none"`. A flag that narrows a stored declaration, and conflicting declaration files, are refused. See [`docs/panel.md`](docs/panel.md#the-declared-locked-test).
* A lock record (`--lock-record record.json` on `rcsr panel snapshot|base|build|validate|schema|append` and `rcsr enrich`) keeps the rows of its range out of every sidecar summary; the store keeps them. `rcsr lock check --record record.json PATH...` counts range hits in `.json` and `.csv` sidecars (exit 4 on a hit). See [`docs/panel.md`](docs/panel.md#lock-record-sidecars-without-locked-range-information).
* The protocol locked test is declared once, with the data
  (`rcsr panel base`, `prep` or `panel build --locked-test START,END`; `panel build`,
  `panel append`, `enrich` and `ablation prepare` copy it, and a writer never drops or
  changes it silently: exit 2 unless the flag repeats it or says `none`). The search, `walkforward`, `ladder` and
  `ablation score` then refuse any split or window that touches it (exit 3).
  Only `walkforward --locked-test` and `ladder --locked-test`, both with
  `--ledger` and `--sealed`, read it, once each; both write `--out` and `--markdown` before the
  read is recorded and take `--verify-read` to recompute a recorded read (both refuse a verify with no recorded read, with a different window set or another setting that binds the report, and a read recorded without a binding digest or by another build line, before any locked row is scored and without printing a report hash; the ladder also refuses a store whose data hash differs from the recorded read or that has no read marker, and `--expect-report-sha256` needs `--verify-read`) (see
  [`docs/walkforward.md`](docs/walkforward.md#report-files-of-a-locked-read)); see
  [`docs/panel.md`](docs/panel.md#the-declared-locked-test).
* `--train-select` / `--test-select` assign rows by expression (`> 0` is true)
  and override `--split`; `--exclude` drops rows and composes with any mode.
  A row matching both selections goes to training, one matching neither is
  unused, and both counts are reported — nothing is discarded silently.

See [`docs/data-splitting.md`](docs/data-splitting.md) for the reasoning and the
worked examples, and [`docs/time-series.md`](docs/time-series.md) for the full
time-series and panel audit (purge/embargo, overlapping labels, look-ahead
preparation, lockboxes, per-group reporting, multiple testing and costs).

## Cleaning and preparing data

Real tables have gaps, spikes and rows that should never be scored. Every
preparation option is opt-in, and the defaults are exactly the plain mean/std
run:

| flag | effect |
|---|---|
| `--fill <method>` | what to do with a missing cell: `none` (default), `drop`, `mean`, `median`, `zero`, `previous`, `interpolate` |
| `--outlier-iqr k` | drop rows beyond `k` interquartile ranges from the column median |
| `--smooth k` | `k`-wide **trailing** moving average per column (row `i` reads only itself and earlier rows); edges shrink |
| `--smooth-centred k` | the old **centred** window; reads future bars, is opt-in, and is reported as look-ahead |
| `--allow-interpolate` | permit `--fill interpolate` on time-ordered data (it reads the next bar; otherwise refused) |
| `--allow-lockbox` | permit rows in the legacy 2026H2 box (undeclared data, protocol default, `--lockbox none`; declared final test only). A declared lock (`--lockbox`, the store sidecar) replaces that box and is never opened by this flag; builders (`prep`, `panel base/build/append`) use `--allow-lockbox` to accept rows inside their declared lock |
| `--lockbox START,END` | declared locked test (UTC, half-open). START and END are epoch seconds or `YYYY-MM-DD[THH:MM:SS][Z]` (UTC); an impossible date or clock, another form, or an 8-digit compact date such as 20300601 is refused (exit 2). Overrides the range declared with the data (`rcsr panel build --locked-test`). Train, validation and test rows inside it are refused (exit 3). The run.json `lockbox` object reports rows, date range, read count, `declared`, `source` (`store` or `flag`), `rows_in_scope` and `evaluated` |
| `--lockbox-embargo SECONDS` | widen the lookback embargo after the end of every locked range (default: `lockbox_embargo` declared with the data, else 10972800). Rows in `[start - purge, end + embargo)` are refused; a smaller value or one above 1099511627776 is refused (exit 2). The `lockbox` object reports `embargo_seconds` and `embargo_source` (`store`, `flag` or `protocol_default`) |
| `--retired retired.json` | retirement record from `rcsr protocol retire`: its range had its one sealed read and no longer guards next to a `--lockbox` range on undeclared data. The ledger it names is re-hashed (a mismatch exits 3); a `--lockbox` range or data declaration that overlaps the retired range exits 2. The `lockbox` object gains `retired` (`range`, `ledger_sha256`, `read_event`) |
| `--ledger file` | candidate ledger whose locked reads run.json counts |
| `--arm name` | ablation arm label; run.json gains an `ablation` object with the arm, the SHA-256 of the ordered variable list, the generation budget and the generations reached |
| `--target-spec <file>` | declared target spec (`rcsr-target-spec/1`, default `<data stem>.targets.json`; `long_only` is always true): refuses a label whose zero-return prediction depends on a column (D13c, exit 5), the future return as an input (D13a) and a look-ahead scale (D13b); purges training rows within the label end offset of every validation and test row; reports `baselines.target_structure` |
| `--allow-target-structure` | run a D13c target for a diagnostic replay (warns, records `check.status = overridden` and a proxy table) |
| `--require-clean-inputs` | refuse (exit 5) a run whose inputs include a construction column of the target spec; default off, the column is only recorded in `check.construction_in_vars` |
| `--calibration anchors` or `--calibration <path>` (`rcsr enrich`) | planner rates for `--gpu auto`: the measured anchors, or the `enrich` object of a `rcsr calibrate` file (schema `rcsr-calibration/2`, each value limited to 0.25x to 4x of its anchor). Default: the default calibration file when it exists, else the anchors. An invalid or other-device file exits 2. `--json` `plan_rates` and `<out>.enrich.json` record `source` (`anchors` or `file`), `file_path`, `file_sha256` and `schema`; `--write-bw` overrides the file's bandwidth. Every `plan[]` entry carries `benchmark_present` (the store holds the `--cross-symbol` series), which selects the compact-pass cost |
| `--threads <n>` (`rcsr enrich`) | feature-pass workers, default the CPUs the process may run on (a taskset mask is honoured). Segments are computed in parallel and committed in segment order, so every per-feature hash and the store checksum are identical for every `n` (tested). At most `2 x n` segment outputs are held at once (one output is the segment rows times the feature columns times 8 bytes). `--chunk-rows` then bounds each batch per worker. `--json` and `<out>.enrich.json` record `threads`. The planner divides its CPU estimates by `min(n, symbol segments)`. |
| `--min-cross-members <n>` (`rcsr enrich`) | member floor of the cross-section mean, share, sd and sum-ratio columns (`mkt_*`, `breadth`, `dispersion`, `rel_mkt*`, `btc_volume_share`, `mkt_trend_*`): a timestamp with fewer finite point-in-time members is `NaN`. Integer in `5..=200`, default 20 (exit 2 otherwise); the default keeps every output byte-identical. Recorded as `cross_floor` and `min_members` in `<out>.enrich.json` and copied into `<panel>.schema.json` by `rcsr panel append`. `enrich` exits 2 and `panel append` exits 3 when the floors differ from those already in the store or panel (a store without the record counts as 20). See [`docs/ohlcv.md`](docs/ohlcv.md) |
| `--min-cross-members-rank <m>` (`rcsr enrich`) | the same floor for the rank columns (`xs_rank_*`, `cs_rank_r60`) and `avg_corr`; default the value of `--min-cross-members` |
| `--no-enrich` (`rcsr calibrate`) | skip the enrich planner probe; the file then carries `enrich: null` and `rcsr enrich` uses its anchors |
| `--allow-overlap` (`rcsr enrich`, `rcsr prep`) | permit a `--label` stride below the horizon for horizons of 4 h and longer; without it such a label is refused. `--side short` and `--allow-short` are always refused: labels are long-only (action `{0,+1}`, long-side barriers, see [`docs/time-series.md`](docs/time-series.md#3b-long-only-labels-and-their-purge)) |
| `--label long:<horizon>,fee=<bp>,...[,stride=<n>[,anchor=<ISO date\|epoch>]]` (`rcsr enrich`; `fee=` is required, `fee=0` for none; `anchor` aligns the stride of every symbol to the same stamps) | long-only label family `lbl_<name>_{fwd,y,long_net,action,t1,exit_ret,m_net,m_barrier,weight}`, the label report with hash and top 10 absolute moves in `<out>.labels.json` (rows reaching the declared locked test, `--locked-test` or the input declaration, are left out of its statistics and counted; `<out>.enrich.json` leaves them out of every per-column statistic the same way and reports `rows_left_out`), the enrich report and `run.json` (`target_spec.label_report`), and `split.fit_label` in `walkforward` and `ladder` reports; the store embargo is at least the longest label purge; label columns are never `--vars` inputs (exit 5), see [`docs/time-series.md`](docs/time-series.md#3b-long-only-labels-and-their-purge) |
| `--center <how>` | what to subtract before the search: `mean` (default), `median`, `min`, `max`, `none` |
| `--scale <how>` | what to divide by: `std` (default), `iqr`, `range`, `none` |
| `--filter expr` | keep rows where the expression is `> 0`, e.g. `"volume > 1e5 and close > 0"` |
| `--weight col` | per-row weight column (finite, `>= 0`, at least one positive); a weight of 2 means "this row twice" |
| `--skip-malformed` | drop rows whose field count differs from the header and report the count (default: refuse the file with exit 3) |

```sh
# Robust preparation: fill gaps with the training median, drop extreme
# points, smooth a 3-row window and scale by median/IQR.
rcsr --data panel.csv --target y --vars x1,x2 --split temporal --time date \
     --fill median --outlier-iqr 1.5 --smooth 3 --center median --scale iqr

# Only score rows that pass a condition:
rcsr --data panel.csv --target next_close --filter "volume > 100000"
```

The report says what ran, one commented line per active transformation:

```
# preparation: fill=median rows_filled=12 rows_dropped_missing=0
# preparation: outlier-iqr=1.5 rows_dropped_outlier=2
# preparation: center=median scale=iqr
```

`--json` carries the same numbers in a `preparation` object (methods, filled /
dropped / smoothed / filtered counts), and `--ndjson` emits a `preparation`
event when something is active.

### Boolean and categorical variables

Real tables mix continuous measurements with switches and labels. `--dtype`
says what each input is:

| kind | meaning |
|---|---|
| `continuous` (default) | a number, centred and scaled on the training rows |
| `boolean` | a `0`/`1` switch; validated, and **never** standardised |
| `categorical` | a text or low-cardinality numeric label; expanded to one-hot `col=value` boolean indicators |

```sh
# x1 AND NOT x2, from two 0/1 switches
rcsr --data and_not.csv --target y --dtype x1=boolean,x2=boolean \
     --ops and,not

# One indicator per symbol, all levels kept and sorted
rcsr --data panel.csv --target next_close --dtype symbol=categorical
```

A boolean column must contain only `0`/`1`; any other value is a usage-level
data error naming the row and the value. It is not centred or scaled, because
the evaluator's truthiness rule (`> 0` is true) and comparisons such as
`flag == 1` depend on the literal `0`/`1`. Categorical levels are the distinct
values in the **whole table**, sorted (numerically when they are numbers,
lexicographically otherwise), with missing cells as the final
`col=<missing>` level. `--max-levels N` (default 16) refuses a column with too
many levels rather than silently creating a huge input set. All levels are
kept: the search selects terms, so it does not need a dropped reference level.

`--json` reports the result as
`"variables_detail":[{"name":"flag","dtype":"boolean","source":null}, ...]`,
and the text log prints `# variables: flag (boolean), ...`. See
[`docs/variable-types.md`](docs/variable-types.md) for the exact rules, why
boolean columns bypass normalisation, and the `x1 AND NOT x2` truth table.

### Weighing rows

`--weight <col>` gives every row its own weight. The weight says **how much a
row counts**, not how large its target is: recent measurements, reliable sensors
or duplicated observations can be emphasised, and a row given weight zero has no
influence on the fit or the error.

```sh
# y = 2x + 1, with the second observation counted twice
rcsr --data d.csv --target y --vars x --weight w --metric squared
```

`absolute`, `squared`, `signed`, `log_squashed`, `log_loss`, `brier`, the
three hinge forms, `correlation` and `correlation_signed` become weighted means
(weighted Pearson for the correlations; the weighted classification midpoint
and class counts use positive-weight rows only); `aic`, `aicc` and `bic`
use the weighted RSS and the number of positive-weight rows as `n`. A weight of
2 is exactly a duplicated row because the normalisation is `Σwᵢ·lossᵢ / Σwᵢ`,
not division by the row count. The fitter solves the weighted least-squares
problem (`sqrt(w)` on every residual), and the standard errors use the weighted
`JᵀWJ` with `dof = #positive weights − k`.

Metrics with no standard weighted form (`median`, `maximum`, `interquartile`,
`slope`, `rank_correlation`, `auc`) **refuse** `--weight`
with a usage error that lists the supported ones: weights are never silently
ignored. The text report says

```
# weights: column w, sum 12.5 over 20 rows (2 zero-weight)
```

and `--json` echoes `"weight_column"`, `"weight_sum"` and `"weight_rows"`.
Stability resamples carry the weights with their rows; cross-validation and
`--eval-expr` are weighted too. Null baselines and residual tests remain
unweighted, and the report says so. See
[`docs/weights.md`](docs/weights.md) for the formulas, the doubling proof, why
the other metrics refuse weights, and a worked example.

**No leakage:** filling statistics, outlier bounds and centre/scale are all
computed from the **training rows only** and applied to both sides; smoothing
and `previous`/`interpolate` never cross the train/test boundary. See
[`docs/data-preparation.md`](docs/data-preparation.md) for each method, when
*not* to use it, and a worked example.

### Checking for leakage

Leakage is caught differentially, not by a significance test. The
[`leakage` suite](docs/leakage.md) implements the Tier-A auditors D0–D2 and
D8–D11 (spec/time/resample, universe, corporate actions, join cardinality and
determinism), the differential D5 learner, truncation replay (recompute at cut
points; every completed row must be bit-identical), canaries, as-of joins, the
wall-time `--gap` conversion and `N_eff` for overlapping labels.

```sh
rcsr audit --data panel.csv --target y --time ts --horizon 24 --json
```

`rcsr audit` writes a machine-readable report and exits **5** on any finding.
The same detectors run in `cargo test --release --test leakage` and can be
pointed at your own panel with `Panel::from_csv`; `assert_clean()` panics on a
real leak instead of logging it, naming the detector, column and row.

### Forecasting: history and delayed variables

A forecast usually needs *history*: today's value may depend on yesterday's.
`--lags K` materialises `x_lag1 … x_lagK` for every input, computed inside each
series (group boundary, time order and time gaps respected), so the search can
use them like any other column:

```sh
# y_t = 1 + 3·x_{t-1}:  let the engine look one step back
rcsr --data lag.csv --target y --vars x --split temporal --time t --lags 1
```

`--lag-set 1,4,24,96` (or `default`, the same menu) replaces the blanket `--lags K`: it adds `x_lag<k>` only for the listed bar counts, which keeps the variable count and the mutation dilution down on a wide store. The two flags are alternatives. Stderr and the split report give `nvars` before and after (`nvars 2 -> 10` for two variables and four lags). The first `max(k)` rows of each series are history, as with `--lags`; no normalisation or centred window is involved.

`--project n|auto` (with `--view k`) selects `--vars` from the feature registry instead: a deterministic family-stratified view of 24-48 columns (research cell 96-128), rotated by `--seed` and `--view`, of exactly `n` columns (a store with fewer than `n` candidate columns exits 2), recorded in `--run-manifest`.

`--history-frac f` keeps the first share of every series as *history*: those
rows provide the past for later rows but are not scored, so a delay near the
start of a series never reaches before it. `--gap-break f` cuts a series when
the time step exceeds `f` times the median step, which stops a lag from jumping
a hole in the data.

## Is it real, or is it overfitting?

A symbolic search can fit noise, so a small error proves nothing on its own.
Every solution therefore comes with the checks below, and `--null-runs` adds the
decisive one:

```sh
rcsr --data data.csv --target y --vars x1,x2 --null-runs 19
#  3  complexity=4  train_err=0.0004  test_err=0.0009  aicc=-402.1
# diagnostics: n=90 k=3 constants | overfit index (test/train)=2.25 | Durbin-Watson=2.01
# residual tests (best solution): Ljung-Box h=10 Q=9.4 p=0.494 | Breusch-Pagan LM=1.1 p=0.290 | skewness=0.02 excess kurtosis=-0.41
# null baselines (absolute): mean train=0.88 test=0.91 | linear train=0.42 test=0.46 | 5-NN train=0.31 test=0.35
# null control (19 shuffled-target runs): best=0.61 median=0.72 p=0.05 — the real fit beats the noise control
```

For autocorrelated series or overlapping labels, add `--null-block N` (N at
least the label horizon) to permute contiguous blocks instead of rows; the
report names the method, block length and block count, and the i.i.d. shuffle is
anti-conservative there. See [`docs/overfitting.md`](docs/overfitting.md).

| check | question it answers |
|---|---|
| `train_error` vs `test_error` | does it survive data it never saw? |
| `overfit_index` | how much worse does it get off-sample? |
| `fold_errors` | is the fit stable across blocks of the test set? |
| `k_constants` | how many free parameters did it really earn? |
| `aicc`, `bic` | is the extra complexity paid for by the fit? |
| `durbin_watson` | did anything get left in the residuals? |
| `constant_errors` | are the constants well determined, or do they trade off? |
| `baselines` | does it beat the mean, a straight line and a 5-NN learner? |
| `residual_tests` | Ljung–Box autocorrelation, Breusch–Pagan changing variance, residual skew/kurtosis |
| `null_control` | could the search have produced this from noise? |
| `bootstrap_error` | apparent, out-of-bag and .632+ error estimates (`--bootstrap-error`) |
| `cross_validation` | mean and spread of held-out error over `k` folds (`--cv`) |
| `stability` | how often each form and variable is selected on resampled rows (`--stability`) |

The null baselines are fit on the training rows and scored on the training rows
and the test folds in the search's own metric: a model that does not beat the
5-nearest-neighbour learner has found no structure the data did not already
contain. The k-NN baseline's reference set is always all training rows; for up
to eight inputs a k-d tree answers exact queries, and above that the exact
brute-force path reuses one buffer (still `O(query_rows × reference_rows × d)`,
so the 200k-under-a-minute result is a `d <= 8` claim). Only query rows can be
sampled, with `--baseline-samples N` (any metric; default: every row up to
20,000 training rows, a seeded sample of 512 above; `0` = every row). The
default sample keeps the exact `O(train²·d)` query bounded on large panels; the
JSON reports reference/query rows, `capped`, `sample_size`, `sample_seed`, SEMs
and seconds. That is an unbiased estimate of the row-average
loss, and `--json` reports train/test query rows and SEMs with the
finite-population correction. The residual tests (Ljung–Box, Breusch–Pagan,
skewness, excess kurtosis) are reported for the best solution; a small p-value
means the model left autocorrelation or changing variance behind.

The null control shuffles the target, runs the *identical* search, and repeats:
if shuffled targets fit as well as the real one, the "law" is manufactured. With
`r` runs the smallest attainable p-value is `1/(r+1)`, so use at least 19.

On a small sample, `--bootstrap-error n` refits each solution's constants on `n`
bootstrap resamples of the training rows and reports the **apparent**, the
**out-of-bag** and the **.632+** error (Efron & Tibshirani 1997) per solution;
the `.632+` estimate interpolates the optimistic and pessimistic numbers and
always lies between them. Above `n^0.7 >= 1000` rows (about 19 300) the draw is
bounded with a bag-of-little-bootstraps subsample of `b = n^0.7` rows, and the
resample size is reported in text and `--json`.

`--cv k-fold|rolling|purged` goes further: it rebuilds the split as `k` folds,
re-runs the whole search on each fold's training rows (normalised on those rows
alone) and reports the mean and spread of the held-out error, so a single lucky
split cannot flatter the answer. Use `rolling` for time series (it never trains
on the future) and `purged` to embargo `--gap` rows around each test block. It
costs about `k` extra searches. The folds are drawn from the rows left by `--exclude` and `--filter`. With a declared locked test (see `docs/time-series.md`) every such row is checked, also with `--allow-lockbox`.

`--stability B` asks the question that matters most: **does the same law come
back?** It bootstraps the training rows `B` times, re-runs the identical search
on each resample and ranks the structural forms and input variables by how often
they are selected. A variable at 100% is one the data insists on; one near 0% is
noise the search only sometimes needed. Cost: `B` extra searches. The same BLB
cap as `--bootstrap-error` applies above about 19 300 rows, and the resample size
is reported.

See [`docs/overfitting.md`](docs/overfitting.md) for the full checklist, the
formulas, what is still missing, and the literature.

## Reports for other people

`--report` turns a completed run into a Markdown document. One report per run;
a later flag replaces an earlier one. Use `--report-out` for a file, or let a
text run print it to stdout. In `--json`/`--ndjson` the report goes to stderr so
the machine-readable stream is never corrupted.

```sh
# everything a reader needs: command, data, law, constants + errors, diagnostics,
# baselines, the whole Pareto front and a trust verdict
rcsr --data data.csv --target y --report summary --report-out summary.md

# which input actually moves the prediction? analytic d f / d x per row
rcsr --data data.csv --target y --report sensitivity --report-out sensitivity.md

# repeat the search N times and report median/IQR error and wall-clock time
rcsr --data data.csv --target y --report benchmark --report-repeats 9 \
     --report-out benchmark.md
```

The summary's closing paragraph is derived from the statistics in the document
(it counts the baselines beaten, reads the overfit index, the permutation
p-value and the residual tests), so it states what the run does *not* establish
as well as what it does. The sensitivity report uses the **analytic** adjoint
derivative and ranks inputs by `mean(|∂f/∂x_i| · σ_x_i / σ_f)`, which is
scale-free and therefore comparable across columns with different units. The
benchmark honours the same `--generations`, `--pop` and `--time-budget`, derives
its seeds from `--seed`, and reports Hyndman–Fan type-7 quartiles.

See [`docs/reports.md`](docs/reports.md) for one worked example of each report,
with real output, the seed derivation and the stdout/stderr rules.

## Known-truth benchmarks

To check that the engine *recovers* laws rather than overfitting samples, a
separate harness runs it on a suite of **25 problems whose true formula is
known** — small Feynman-style physics laws and elementary dynamical systems —
with and without noise:

```sh
cd rcsr-engine
cargo run --release --bin rcsr-bench -- --suite known-truth --noise 0.0,0.01,0.1
cargo run --release --bin rcsr-bench -- --tiny          # fast CI subset, seconds
cargo run --release --bin rcsr-bench -- --tiny --json   # machine-readable
cargo run --release --bin rcsr-bench -- --list          # the problem table
```

A problem counts as **recovered** when the engine's Pareto front contains an
expression reaching test R² ≥ 0.99 on fresh *noiseless* data. The harness prints
a per-run table and a summary (recovery rate overall and per noise level, median
complexity) in text or with `--json`, and a run is reproducible from `--seed`.
See [`docs/benchmarks.md`](docs/benchmarks.md) for the criterion, the problem
list and the recorded results.

Two more suites make the bench able to rank a search change. `--suite hard` holds
20 harder laws (Nguyen, Keijzer, Vladislavleva, Pagie, Korns, Feynman) and
`--suite signal` holds 3 finance-like low-SNR tasks with Student-t noise,
distractor columns and autocorrelated inputs. The oracle criterion
(`oracle_recovered`) demands what the true structure can reach on the training
rows, `hit_s` and `hit_evals` give the time to the first recovery, and
`--seeds 1-10` repeats every run. `--ndjson` streams one JSON line per run, and
`rcsr-bench compare` pairs two result sets by seed and gives Wilson intervals
and an exact McNemar p-value:

```sh
cargo run --release --bin rcsr-bench -- --suite hard --noise 0 --seeds 1-3 --cpu --ndjson > base.ndjson
cargo run --release --bin rcsr-bench -- --suite hard --noise 0 --seeds 1-3 --cpu --patience 20 --ndjson > treat.ndjson
cargo run --release --bin rcsr-bench -- compare --base base.ndjson --treat treat.ndjson --criterion oracle_recovered
```

## Features

- expression trees over a broad primitive set (`+ - * / ^`, `exp ln sqrt abs
  sin cos tan sinh cosh tanh logistic gauss square cube`, `if`), plus the
  opt-in `floor ceil round mod min max sign step erf erfc atan2 asinh acosh
  atanh`, the conditional family
  `equal less less_or_equal greater greater_or_equal and or xor not require
  between constrain`, the meta operators
  `complexity variables constants contains contains_op` and the dataset
  aggregates `mean std median iqr sum amin amax count` selected with `--ops`
  (all with domain guards; the meta operators describe a subexpression's shape
  and are evaluated once per candidate, not per row — see
  [`docs/meta-operators.md`](docs/meta-operators.md); the aggregates are
  training-column statistics cached once per search — see
  [`docs/aggregation.md`](docs/aggregation.md));
fitted by **Levenberg–Marquardt** against the configured `--metric`, so a
candidate with the right *shape* is immediately usable even if its numbers
started out wrong, and the fitted numbers minimise the same loss that ranks the
front. The search may instead use the exact solver portfolio
(`--fit-strategy auto`): closed-form column-pivoted QR when the candidate is
affine in every constant, variable projection (Golub–Pereyra) when it is
separable, and the historical LM path for everything else. `varpro`, `stream`
(out-of-core f64 sufficient statistics) and `gpu` (the #169 batched kernel with
an exact CPU verifier, which fits candidates with at most 20 constants on the
device — least squares for the squared/AIC family, IRLS for `log_squashed`
(#229), L1 IRLS with true-MAE acceptance for `absolute` (#222), Fisher scoring
on the binary label for `log_loss` (#234; the device proposes the constants
and the exact CPU `f64` log-loss judges the proposal and refits every finalist,
and since #289 the search also scores log-loss, Brier and the three hinge forms
with a native label-aware kernel — `hinge` is explicitly the bounded sigmoid
surrogate, not the SVM hinge), the three hinge forms on the same label sign
(`hinge_squared` by Gauss-Newton on the active set, `hinge_ordinary` by
logistic steps while they lower the hinge and then majorise-minimise steps,
`hinge` by the logistic step judged on the sigmoid hinge; every trial is
judged on the configured hinge, a single-class sample is labelled
`single_class`, and finalists are refit by the same schedule in CPU `f64`),
`slope` by the squared warm start and then IRLS on the first differences of
consecutive rows, keeping the incoming constants unless the slope improves
(#236; the additive level stays at the squared fit),
and the exact correlation objective with
a frozen affine gauge
(#224) — and labels every larger or unsupported candidate for the exact CPU
arm; the correlation *scorer* is native on the device since #287;
below 1 048 576 training rows it fits the screened top
`max(32, pop/4)` of each island, and at or above that size every candidate with
constants, so the seed-constant screen cannot cost quality at large `N`) can be
forced individually. For `--metric rank_correlation`/`rank_correlation_signed`
the same arm fits the exact integer rank polish on the device; the same exact
integer sums also **score** every candidate on the device from 4 096 training
rows (#288), and finalists are still rebuilt in CPU `f64`; `rank_correlation_signed`
is the same stage under `1 - rho`, so a reflected model is rejected and a
proposal is judged on the exact oriented score, never on SSE or `|rho|` (#231);
`--metric median` does the same with the exact `f64` median and
`--metric interquartile` with the middle-50 % window mean of `|r|` (fit and
native scoring from 4 096 training rows — the measured crossover of the batched
selection, #226, #232 and #288), and `--metric maximum` fits the Chebyshev
objective by **exact bisection on the error level** per constant (floor 512
training rows; the cost model puts the device ahead above about 3 300 / p rows for p constants, #227, #733) and is scored natively by
the #287 maximum reducer. An explicit `gpu` with a metric that has no device fit
objective is a usage error, because the kernel would otherwise fit a different
loss; use `--metric squared`, `--metric log_squashed`, `--metric absolute`,
`--metric log_loss`, a rank metric, `--metric median`, `--metric
interquartile`, `--metric maximum` or a CPU strategy.
Every arm falls back to the default LM path when it cannot prove a safe result,
and the default remains the historical LM path bit for bit. `--metric signed`
(the absolute mean residual) is the one non-squared metric with an exact closed
form: its constants are projected in f64 onto the zero-mean-residual manifold by
a constrained least-squares step (two passes, no optimiser), and when no
constant can move the mean the arm says so instead of fabricating a fit. With `--fit-strategy gpu` the squared device LM is the warm start and the exact f64 gate projects each proposal. See
[`docs/optimisation.md`](docs/optimisation.md) §3.0.1.
  analytic derivatives for every differentiable primitive (`erf`/`erfc`,
  `atan2`, `asinh`/`acosh`/`atanh`, and documented subgradients for
  `mod`/`min`/`max` and `and`/`or`/`xor`; `0` a.e. for the piecewise-constant
  `floor`/`ceil`/`round`/`sign`/`step`, the comparisons and `not`);
- an **island-model, multi-objective** evolutionary search over an
  error/complexity **Pareto front**, with mutation, crossover, migration and
  restarts, run in parallel across islands;
- **ε-dominance** archiving and **lexicographic parsimony pressure**, so the
  front stays small and expressions stay short;
- **Pareto-front parent feedback** (15%): one parent in six is drawn from the
  global archive instead of the island tournament, so a shape found on another
  island or generations earlier can be recombined rather than lost.
  Measured on the known-truth suite at three seeds: **72 → 74/75**, **72 → 75/75**
  and **72 → 74/75**, with `pythagoras` recovered in **7/9** cells instead of
  **0/9**, for about 5% more wall time. `--no-front-parents` disables it and
  restores the previous trajectory exactly;
- **opt-in age-fitness Pareto survivor selection** (`--selection afp`): parents and
  offspring compete on (error, complexity, age) by non-dominated sorting with
  crowding distance, a few random immigrants join each generation, and parents
  are drawn by Pareto rank. Small correct shapes and new lineages survive next
  to large approximations. Node path only; the default stays `lexicographic`;
- **opt-in epsilon-lexicase parent selection** (`--selection lexicase`, `--lexicase-cases K`): the
  island tournament on the aggregate error is replaced by semi-dynamic epsilon-lexicase (La Cava et al.
  2016, 2019) on `K` cases drawn per generation (down-sampled lexicase, Hernandez et al. 2019): row
  losses under the metric fitness, `(group, time block)` sub-book regrets under `--fitness pnl`. A
  formula that is best on some rows, symbols or periods gets parents even when it does not win the
  aggregate. CPU node path; needs a metric with a per-row loss; the default stays `lexicographic`;
- **distinct long/flat books** under `--fitness pnl`: every scored candidate carries a
  book signature (per-block gross bits, flips and exits and the long rows of the book
  the regret prices, masked and blocked as `--pnl-mask` and `--pnl-blocks` set it, from
  the totals the scorer already reduces on the CPU and the device), the development log
  and run.json `search.books` count the distinct books per island and over all
  islands, and the opt-in `--same-book-guard` draws parent tournaments over distinct
  books (one entrant per book, its simplest holder) instead of members. Node path
  and lexicographic selection only; saved search setting; off by default;
- **opt-in island-local restarts** (`--restart-policy island`, `--restart-isolation W`):
  the default rule restarts an island only while its best is worse than the
  archive best, which ring migration makes false for every island within a few
  migration intervals. `island` restarts an island whose own best error has not
  improved for one restart interval (never the keeper that holds the archive
  best) and keeps it from front parents and migrants for `W` generations
  (default 25). Node and flat postfix paths. Saved search setting; the default
  stays `archive`;
- **opt-in scheduled explore tier** (`--explore-islands K`): the highest `K`
  islands take no front parent and no `--qd-policy` parent, send and receive no
  migrant, and restart at the end of each lifetime of a Luby schedule (1, 1, 2,
  1, 1, 2, 4, ... units of the 60-generation restart interval, spread over the
  explore islands), so a run holds many independent trials instead of one. The
  other islands keep the restart rule and a ring of their own and see explore
  results only through the archive. Node and flat postfix paths. Saved search
  setting; the default stays 0;
- **opt-in island-local fronts** (`--front-scope island`): each island draws
  its 15 % front parents from its own error/complexity front instead of the
  global one, so a new best no longer reaches every island in about one
  generation. A front moves only with a migrant (the destination front becomes
  the front of both) and a restart empties it; the reported archive stays
  global. Node and flat postfix paths; not with `--qd-policy`. Saved search
  setting; the default stays `global`;
- **opt-in tournament migrant** (`--migration-policy ring-tournament`): the
  migrant is the winner of a tournament of 8 draws over the source island
  instead of its best member, drawn with the destination island's own
  generator, so the source island's trajectory does not depend on who migrates
  from it. A source without a finite member sends nothing, and a destination
  that already holds a member with the migrant's error bits skips the
  migration. The best then spreads far slower than under the default `ring`.
  The development log counts `migrants` and `migrants_skipped`. Node and flat
  postfix paths. Saved search setting; the default stays `ring`;
- **opt-in quality-diversity search** (`--qd`, `--qd-cvt`, `--qd-policy`,
  `--qd-cells`, `--qd-cell-cap`): CVT-MAP-Elites over variable usage ×
  prediction skewness, with deterministic Halton initialisation, Lloyd
  centroid updates, a bounded local `(error, cost)` front per cell, UCB1
  parent selection, stratified migration and least-occupied restarts. The
  passive layer reports reachable-support coverage, occupancy entropy and a
  QD-score in text and `--json` without changing the Pareto front; every run
  also reports a fixed-reference validation hypervolume that is comparable
  across arms. `--qd-policy` is the opt-in search change. Under `--fitness pnl`,
  `--qd-descriptor book` keys the archive by the log exposure and the log mean
  holding length of the long/flat book the fitness prices, from the same
  reduction as the regret (#1084); `--json` `qd.descriptor` is then `book`.
  Under `--qd-policy` the archive is search state: `--save` writes it and
  `--resume` restores it, so a resumed run equals the uninterrupted one (#1166). See
  [`docs/qd.md`](docs/qd.md);
- **configurable complexity** (`--op-complexity`, `--complexity-weights`,
  `--depth-weight`): per-operator costs, variable/constant weights and a
  nesting-depth penalty, with the node-count default preserved exactly;
- **structural de-duplication** and **convergence/time-budget stopping**, so the
  same expression is never evaluated twice and the search stops when there is
  nothing left to gain;
- **subsampled fitness** (`--predictor-samples N`): each generation scores and
  fits candidates on `N` training rows drawn without replacement, while the
  archive and every reported error are re-scored on the full training set.
  Carried individuals are refitted on the generation's subset before they are
  scored, so everyone is compared as `fit(S_g) -> score(S_g)` rather than with
  stale constants. A request at least the training size is an exact no-op, and
  a request above the measured break-even (3/5 of the rows) is widened to the
  full sample, because rebuilding the sample and refitting the carried
  population cost more than the rows saved;
- **device fit subsample** (`--fit-rows N`, default 65536 on the GPU fit path
  above 262144 training rows, #602): the device fits constants on a fixed
  `N`-row subsample, scores every training row and refits the archive on all
  rows. `--fit-rows 0` keeps every row; a CPU run is unchanged. The A/B
  evidence is on #602;
- **redundant constants folded before the device fit** (#982): a constant
  that trades off against another constant of the same `add`/`sub`/`mul`/
  `div`/`neg` chain (`c1*(c2*x)`, `c1 + (c2 + x)`, a standardised
  `--seed-expr`) is merged into it before the device fit, so the device does
  not report the tree rank deficient and hand it to the CPU fit. The folded
  tree is the same function and replaces the candidate; `gpu.fit.fold_count`
  and `gpu.fit.folded` count the folds. Seeds are folded before their CPU
  fit on both backends; a CPU run folds nothing else;
- **screened constant fitting** (`--fit-samples N`): within each generation,
  all offspring are fitted and scored on a fresh deterministic `N`-row subset,
  the top 1/16 are promoted to a full-data refit and re-score, and the next
  population and archive are selected from those full-data scores. This is a
  throughput-for-statistics trade, not a free win: the sampled best is
  optimistically biased (the winner's curse), promotion reduces but does not
  remove it, and on deterministic, noiseless data the screen is a pure loss.
  `0` (the default) keeps the historical path; the flag is independent of
  `--predictor-samples`;
- **a cheaper `absolute` fit** (`--fit-irls reweighted|reweighted-final`, default `nested`): the CPU twin of the device L1 kernel, one Levenberg-Marquardt over the true L1 loss with the weights rebuilt at every assembly, needing about half the row passes of today's nested IRLS. It changes the fitted constants, so it is off by default and saved in the checkpoint; every reported front member is refit on `nested` IRLS (see `docs/optimisation.md`);
- **device fit convergence** (`--fit-max-iters N`, default `4 x --fit-iters`): after `--fit-iters` damped trials the device fit kernel tests convergence on the squared arm (the Gauss-Newton model drop at the current constants against `1e-3` of the loss) and takes more damped trials while it fails, up to `N` in all, before the polish. `N = --fit-iters` runs no extra trial. `gpu.fit.fallback_device_kept_by_cause` counts routed fits whose device answer beat the CPU refit (see `docs/gpu-backend.md`);
- **exact threshold fit** (`--fit-thresholds`, default off): the LM never moves a constant that is an operand of a comparison or sits in the condition of `if` (its gradient is zero), so it keeps its random grid value. The flag adds an exact 1-D search over the midpoints between sorted operand values after the LM, on the loss the constants are fitted on. Trees with such a constant take the CPU fit arm. Details in `docs/optimisation.md` section 3.0.0a;
- **fit acceptance** (`--fit-accept always|fitness`, default `always`): under `--fitness pnl` the fit minimises squared error and the score is the long/flat regret, so the fit can move a profitable sign boundary. With `fitness` a candidate keeps its fitted constants only when its search fitness, scored on the scoring rows, is not worse than with the constants it had before the fit. A strictly lower unfitted error keeps the unfitted tree; a tie keeps the fit. The rule covers the offspring fit, the restart fill, the carried-member refit (`--predictor-samples`), the device fit with its CPU tail and fallback fits, the screening-survivor refit, the finalist refit, the prune refit and the seed fit before generation 1 (`seeds[].fit_kept` in `--json`). It costs one extra score per candidate whose fit moved a constant, and the overlap pipeline does not fit under it (the synchronous batches run instead). Under `fitness` the development log fit record carries `accepted` and `rejected` per generation and `--json` carries `search.fit_accept` with the totals and a `by_path` breakdown; nothing is written under `always`. Saved search setting.
- **seeded starts** (`--seed-expr`, `--seed-file`): prior solutions are parsed,
  simplified, fitted and inserted into the archive and every island before
  generation 1; a seed is an elite, kept even above `--max-complexity`;
- **split modes for time series and panel data** (`random`, `temporal`, `group`,
  `temporal-group`, `auto`) with an embargo gap, per-block test errors and
  **delayed variables** (`--lags`, `--history-frac`, `--gap-break`), so a
  forecast is never scored on data it has already seen;
- **opt-in data preparation** — missing-value fills (`--fill`, missing marked
  by an empty cell, `NA`, `NaN` or `null`), IQR outlier removal, moving-average
  smoothing, median/IQR/range scaling and expression row filters (`--filter`) —
  with every statistic computed from the training rows only and a preparation
  report in text, JSON and NDJSON;
- **multi-output regression** (`--target y1,y2,...`): one shared tree shape,
  one fitted constant vector per output, combined error = mean per-output
  error; see [`docs/multi-output.md`](docs/multi-output.md);
- **overfitting diagnostics** on every solution (AICc, BIC, Durbin–Watson,
  overfit index, and per-constant **standard errors** from the Gauss–Newton
  Jacobian that flag constants the data cannot pin down), **null baselines**
  (mean, least-squares line, 5-NN) and **residual tests** (Ljung–Box,
  Breusch–Pagan, skewness/kurtosis) reported automatically, plus a
  `--null-runs` permutation control that runs the identical search on shuffled
  targets, a `--bootstrap-error` `.632+` bootstrap estimate that refits each
  solution's constants on resamples, `--cv` cross-validation (`k-fold`,
  `rolling`, `purged`) that reports the mean and spread of the held-out error,
  and `--stability` bootstrap selection that ranks forms and variables by how
  often they are rediscovered;
- **Markdown reports** (`--report summary|sensitivity|benchmark`): a
  self-contained model summary with a statistics-driven trust verdict, an
  analytic per-input sensitivity ranking (`mean(|∂f/∂x_i| · σ_x_i / σ_f)`, no
  finite differences), and a repeated-search benchmark with per-complexity
  median/IQR error and wall-clock time;
- a sound, value-preserving bottom-up normal form for scoring/dedup/CSE
  (`expr::simplify`) plus an aggressive display relation with affine
  normalisation (`expr::simplify_display`), and denormalisation back to original
  units.

See [`docs/optimisation.md`](docs/optimisation.md) for the measured before/after
numbers and the hardware plan.

## Backends: the GPU when the metric is scored on the device

A binary built with `--features cuda` probes the device once at startup and uses
the GPU to guide the search whenever one is available **and the run's metric is
scored on the device**; a build without the feature, or a machine with no usable
device, falls back to the CPU and records the reason. `--gpu` asserts that a
device must exist (exit 2 otherwise), `--no-gpu`/`--cpu` forces the CPU without probing the device (no CUDA call), and
`RCSR_GPU=0` simulates a missing device. `--dispatch device` (needs `--gpu`) forces the device route past the cost model; refusals still win. `--calibration anchors|probe|<path>` selects the rates Auto dispatch prices with (default: `$XDG_CACHE_HOME/rcsr/calibration.json` if it exists, else the fixed corpus anchors); `rcsr calibrate` writes that file and a search run never does. Non-quiet runs print one resource line
with the backend, device, available threads and training rows/columns, and
`--json` records `backend`, `search_backend` (the backend that scored the generations over all chunks of a resume chain; a run check reads it), `process_backend`, `backend_reason`, `device` and `device_probed` (`false` under `--cpu`, which does not probe).
`RCSR_FIT_RECORD=<empty dir>` records every device fit launch for `rcsr-gpu-bench --fit-replay` (see `docs/gpu-backend.md`, "Comparing toolkits and fit kernel variants").
`RCSR_DEVICE_PTR_CHECK=0` turns off the per-launch pointer check (#744): by default every kernel launch refuses an argument that is host memory (see `docs/gpu-backend.md`, "Kernel arguments are device memory").

The kernel scores the configured metric natively through the #287
`Metric -> ScoreDispatch` table. The objective kernel covers `squared`,
`absolute`, `log_squashed`, `signed`, `maximum`, `correlation`,
`correlation_signed`, `aic`/`aicc`/`bic`, the classification family
(`log_loss`, `brier`, `hinge*`, #289) and `slope` when the training sample's
slope pairs are its consecutive rows (#236; a `--split temporal` single series,
not a shuffled split or a `--group-by` panel). The exact `f64` order-statistic/rank
batch entry point (#288) covers `median`, `interquartile`, `rank_correlation`,
`rank_correlation_signed` and `auc` from 4 096 training rows (`auc` also needs a
two-valued target). Every other metric, and the order/rank metrics below their
floor, keep the CPU evaluator, print the *named* reason and record it in
`backend_reason`; a device run is never ranked by a substitute loss.

Cross-backend runs are **not bit-identical**: objective-kernel fitness is `f32`,
so it can change the search trajectory. The #288 statistics are exact `f64` and
match the CPU bit for bit for the same prediction vector (median and
interquartile through a radix select from 4 096 and 65 536 rows, rank and AUC
through a sort), but the prediction itself may round differently on the two
devices. Reported metrics, constants and diagnostics are always rebuilt on the
CPU in exact `f64`; use `--cpu` for a byte-identical reproduction. A metric may
use the GPU only when the score table names a native scorer for it, so no run is
ever ranked by a proxy loss (#236). Native scoring returns `f64` plus a status; a
non-finite prediction is `+inf` on both CPU and device, never a finite sentinel
(#287, #288). A GPU run also reports a
measured `gpu` block (allocation, H2D, launch, sync, D2H, wall, throughput,
evaluator-window kernel duty, quality per GPU-hour) and a run-scoped
`gpu.ledger`: exclusive stage seconds, device-busy as the **union** of device
intervals over run wall (never their sum), fit/eval/fallback seconds with
labelled causes, fit kernel versus CPU-fallback time, and
numerator/denominator/units/scope on every derived ratio. `Σ stage_s +
unaccounted_s = wall_s` within 1 %; `gpu.eval_kernel_duty` (with `gpu.eval_window_s`) is explicitly the evaluator
window, while `gpu.ledger.duty_run` is the run-level headline. `gpu.device_seconds_incl_fit`,
`gpu.device_fraction_of_run` and `gpu.eval_fraction_of_run` give the device
seconds including the fit kernels and their share of `timing.total_seconds`,
the one runtime of the process; `gpu.batches_per_s` counts evaluator batches,
not generations (#256). The packed batch
path allocates a persistent device arena once, stages host bytes in a <=64 MiB
pinned ring and copies on `S_h2d`/`S_d2h` with event dependencies, so `alloc_s`
is ~0 in steady state; `RCSR_GPU_SYNC=1` forces the labelled blocking fallback
(#285). The fit, rank, order-statistic and maximum batches use persistent device and
pinned regions grown at the high-water mark and one event synchronisation per
batch; `gpu.ledger.fit.alloc.steady_alloc_calls` is 0 in steady state (#334). See
[`docs/gpu-backend.md`](docs/gpu-backend.md#measuring-the-full-gpu-path-issue-118).
`sm_occupancy` is `null` unless measured separately with `ncu`; `nvidia-smi`
sampled utilisation is not occupancy. See
[`docs/gpu-backend.md`](docs/gpu-backend.md).

## Is the search converging?

`--progress` reports four bounded numbers every generation — **confidence**
(the best error stopped moving), **stability** (the front's structural forms
survive), **maturity** (the oldest surviving form's age) and **percent
converged** (their weighted headline) — and the final `--json`/NDJSON output
carries the same `"convergence"` object. They are computed from the archive
alone, cost O(front size) and never touch a training row. See
[`docs/convergence.md`](docs/convergence.md) for the exact formulas, the
20-generation window, how to read them and the easy/hard evidence.

## Why did the run behave like that?

Every run writes a bounded NDJSON **development log** — on by default at
`summary` level, the in-engine replacement for an external run monitor.
`run_start`, one generation event every few generations (generation, elapsed,
best/median error, Pareto size, phase times, fit/GPU/fallback counts, GPU duty,
convergence), `checkpoint` events and `run_end`. `--dev-log-level full` writes
every generation with the complete record (all error quantiles, archive
hypervolume/hash, de-duplication rate, admissions, fallback-by-cause, QD
coverage/entropy, per-island best, RNG key). The file is `rcsr.dev.ndjson` next
to `--json-out`/`--save`, else in the working directory; `--no-dev-log` turns it
off. It never changes the archive, the results or the configuration hash, each
event is one atomic line, and the file is bounded by `--dev-log-max-bytes`.
`rcsr dev-report <log>` turns the file into a phase table,
a fit-versus-evaluation share, fallback causes, convergence and archive growth,
and a ranked list of bottlenecks. See [`docs/dev-log.md`](docs/dev-log.md).

## Layout

How the parts fit together: [`docs/how-it-works.md`](docs/how-it-works.md).

The agent workshop: the routes in [`AGENTS.md`](AGENTS.md), then `verksted/`.

```
SPEC.md                       behaviour specification
docs/how-it-works.md          how the engine, GPU backend, data pipeline, protocol and agent workflow fit together
docs/how-symbolic-regression-works.md   plain-language explainer
docs/optimisation.md          theory, literature and measurements behind the search
docs/data-splitting.md        train/test splitting for time series and panel data
docs/time-series.md           time-series/panel checklist: purge, look-ahead, lockbox, costs
docs/data-preparation.md      missing values, outliers, smoothing, scaling and filters
docs/memory-model.md          bytes per cell, dictionary encoding and row selectors
docs/data-format.md           versioned .rcsb column store, import and the memory guard
docs/walkforward.md           walk-forward evaluation, costs, metrics and the long/flat rule
docs/compose.md               regime-switching composition of specialist pools (rcsr compose) and the gate search (--gate-search)
docs/variable-types.md        boolean and categorical inputs, one-hot encoding
docs/weights.md               per-row weights, weighted metrics and weighted least squares
docs/implicit.md              implicit relations f(x, y) = 0 and the level-set metric
docs/overfitting.md           avoiding and detecting overfitting, with references
docs/meta-operators.md        structural meta operators and their cache rule
docs/operator-semantics.md    domain and out-of-domain result of every operator, both f64 evaluators
docs/aggregation.md           dataset aggregates: semantics, cache and leakage rules
docs/seeds.md                 start the search from a known formula (--seed-expr/--seed-file)
docs/checkpoint.md            save/resume state, atomic writes and backend identity
docs/run-integrity.md         run manifests, verification and reproducible launchers
docs/building-blocks.md       user-defined reusable sub-formulas (--function)
docs/multi-output.md          one shared shape, per-output constants (--target y1,y2)
docs/benchmarks.md            known-truth recovery benchmarks and recorded results
docs/convergence.md           confidence, stability, maturity and percent converged
docs/dev-log.md               optional per-generation development log and `dev-report`
docs/qd.md                    opt-in CVT-MAP-Elites quality-diversity layer (--qd/--qd-policy)
docs/gui.md                   design for a GUI over the JSON/NDJSON contract
docs/gpu-backend.md           the optional CUDA evaluator and the DGX Spark plan
rcsr-engine/
  Cargo.toml
  build.rs      compiles the CUDA backend (static archive, no RUNPATH) when --features cuda is used
  src/
    rng.rs        MT19937 RNG for reproducible runs
    expr.rs       expression trees, primitives, evaluator, mutation, simplification
    fit.rs        Levenberg–Marquardt constant fitting
    metrics.rs    error metrics
    pareto.rs     the error/complexity Pareto front
    data.rs       table loading, split modes, normalisation
    bench.rs      benchmark runner: known-truth problems, generators, scoring, reports
    bench_suites.rs  the hard and signal suites
    bench_stats.rs   Wilson, McNemar, front hypervolume, NDJSON reader, compare
    search.rs     island-model GP loop
    gpu.rs        bytecode compiler + FFI for the optional GPU evaluator
    cuda/eval.cu  the CUDA kernel
    main.rs       the `rcsr` CLI
    bin/
      gpu_bench.rs  GPU vs CPU evaluation benchmark (--features cuda)
      rcsr_bench.rs the `rcsr-bench` benchmark harness and `compare` command
      rcsr_formal_vectors.rs  the `rcsr-formal-vectors` writer of the vector files that the Lean checker replays
  tests/
    recover.rs    end-to-end recovery tests + unit tests
    split.rs      split-mode tests (temporal, group, panel, folds)
    prep.rs       data-preparation tests (fill, outliers, smoothing, scaling, filters)
    weights.rs    row weights, weighted metrics and weighted least squares
    bench.rs      known-truth benchmark harness tests
    bench_cli.rs  rcsr-bench NDJSON, multi-seed and compare tests
  examples/
    line.csv, sine.csv
```

## License

MIT.
