//! `rule-and-compass` — a symbolic-regression engine.
//!
//! See ../SPEC.md for the behaviour spec and ../docs/ for an overview.

pub mod atomic;
pub mod attach; // #353: opt-in ptrace attach for hang diagnosis
pub mod backend;
pub mod bench;
pub mod bench_stats;
pub mod afp; // #465: age-fitness Pareto survivor selection
pub mod bench_suites;
pub mod checkpoint;
pub mod column;
pub mod complexity;
pub mod data;
pub mod diagnostics;
pub mod dispatch; // #290: per-stage CPU/GPU cost model and route ledger
pub mod dispatch_plan; // #861: route plan of a calibration over a size grid
pub mod enrich; // #200: append-only OHLCV feature enrichment
pub mod enrich_probe; // #778: enrich planner probe for `rcsr calibrate`
pub mod cross_floor; // #1274: member floor of the cross-section columns
#[cfg(feature = "cuda")]
pub mod enrich_gpu; // #200: resident CUDA enrichment kernels
#[cfg(feature = "cuda")]
pub mod dispatch_gpu; // #290: device calibration probe
#[cfg(feature = "cuda")]
pub mod projected_ring; // #294: bounded pinned ring and direct projected upload
#[cfg(feature = "cuda")]
pub mod mtf_gpu; // #296: device MTF resample and causal join
#[cfg(feature = "cuda")]
pub mod panel_prep_gpu; // #301: fused device duplicate/resample/gap pass
pub mod panel_pit; // #302: exact CPU reference for the PIT membership/MTF as-of joins
#[cfg(feature = "cuda")]
pub mod panel_pit_gpu; // #302: device PIT as-of merge joins
pub mod panel_prep; // #301: exact CPU reference for the panel prep policy
pub mod panel_v2; // #259: default hourly point-in-time panel (snapshot, base, build, validate)
pub mod panel_append; // #260: schema sidecar and time-major family append
pub mod panel_rank; // #493: per-timestamp rank target of a time-major panel
pub mod permute_labels; // #1272: per-symbol circular-block permuted-label store (search-capacity null)
pub mod panel_spread; // #261: market-neutral bucket spread of a feature
pub mod registry; // #260: versioned feature registry, schema sidecar, views
pub mod derivatives; // reserved, gated funding/OI/basis family
pub mod devlog; // #211: optional development log
#[cfg(test)]
mod test_scratch; // #775: drop-removing temp dirs for the unit tests
#[cfg(test)]
mod op_coverage_tests; // #1458: operator-coverage matrix over every evaluator and analyser
pub mod devreport; // #211: `rcsr dev-report`
pub mod eval_soa;
pub mod flat_bound;
pub mod formal_vectors; // #1476: vectors for the Lean models under formal/
pub mod fold; // #982: fold redundant constants before the device fit
pub mod expr;
pub mod features;
pub mod labels; // #262: long-only horizon, action and triple-barrier labels
pub mod bench_gpu; // #299: device benchmark joins, beta and cross means
pub mod features_gpu; // #297: fused flow / price-action device producers
pub mod fit;
pub mod fit_record; // #704: recorded fit batches for replay
pub mod genome;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod gpu_stats;
pub mod inference; // #264: block bootstrap, DSR, PBO, SPA, BH-FDR
pub mod intervals; // #1173: interval-list splits, purge, lookback embargo and the interval guard
pub mod cpcv; // #1174: CPCV splits and backtest-path assembly
pub mod gui;
pub mod implicit;
pub mod leakage; // #129: differential leakage detectors
pub mod lockbox; // #145: the 2026H2 holdout
pub mod lockrec; // #1130: the campaign lock record and `rcsr lock check`
pub mod manifest;
pub mod memory;
pub mod metrics;
pub mod multi;
pub mod noise; // #257: Driscoll-Kraay paired-loss noise
pub mod gates; // #257: noise-scaled supported front and verdict
pub mod gate_run; // #257: gates glue for the CLI report
pub mod target_structure; // #257: affine, binned and OLS rungs on the declared structure
pub mod ohlcv;
pub mod error_order; // #622: finite, then +inf, then NaN
pub mod pareto;
#[cfg(feature = "cuda")]
pub mod postfix;
pub mod panel; // #145: point-in-time membership and panel
pub mod parse;
pub mod regime_gate; // #1180: causal regime gate and the masks it gives
pub mod regimes; // #1175: regime strata of the per-period series, calendars
pub mod regime_dating; // #1175: rcsr protocol regimes: threshold dating of development rows
pub mod provenance; // #256: build-time commit, binary hash, device identity
pub mod pipeline; // #119: bounded producer/scorer overlap
pub mod prep; // #123: raw archives -> column store
pub mod progress_stats;
pub mod qd; // #120: quality-diversity descriptor grid
pub mod resample; // #92: index-based resampling with a BLB cap
pub mod risk; // #307: exact risk monoids (Sharpe, Sortino, log-growth, drawdown, beta/alpha)
pub mod rng;
pub mod mix; // #471: adaptive edit weights
pub mod run_json; // #482: reader for the parts of run.json later commands use
pub mod resume_cost; // #923: cumulative cost of a chunked search, kept beside the checkpoint
pub mod reselect; // #928: re-select a finished front without a search
pub mod schema;
pub mod search;
pub mod settings; // #1083: one table row per search setting
pub mod selection; // #111: select on train/validation, never the test lockbox
pub mod occam; // #1184: description length and the Occam-adjusted p-value
pub mod stability;
pub mod store;
pub mod baselines; // #310: long-only baseline ladder (cash, buy-and-hold, constant, matched-exposure random long)
pub mod ablation; // #266: add-one-family ablation arms, manifests, null columns and verdict
pub mod ladder; // #266: long-only baseline ladder on one panel and one set of folds
pub mod target; // #254: declared target spec
pub mod run_book; // #487: the book a search run selected, read back by the evaluators
pub mod switch; // #1185: gate-cut profile of if(greater(g, c), A, B) and the k-switch bound
pub mod compose; // #1181: regime-switching composition of specialist pools into one exact formula
pub mod enumerate; // #1183: exhaustive scoring of a small class, its optimum, the gap of a search and the family null
#[cfg(feature = "cuda")]
pub mod enumerate_gpu; // #1258: the device arm of rcsr enumerate
#[cfg(feature = "cuda")]
pub mod check_rows_gpu; // #1051: exact device row decisions of the book check
pub mod gate_search; // #1182: gate search between two frozen branches (--gate-search)
pub mod trading; // #263: exact long/flat P&L, Sharpe and log-growth objective
pub mod trading_gpu; // #304/#305: fused long-only P&L, exact threshold and shared mask
pub mod units;
pub mod wall_budget; // #1019: --wall-budget, a stop on the process clock
pub mod walkforward;
pub mod wf_protocol; // #264: economics, block inference and nulls for the walk-forward report
pub mod trials; // #926: campaign trial accounting and paired run comparison
pub mod trials_table; // #1177: multi-metric candidate table of rcsr trials --table
pub mod trials_freeze; // #1237: frozen sealed-read thresholds of the candidate table picks
pub mod verdict; // #1238: rcsr protocol verdict of the sealed reads against frozen files
pub mod wf_batch; // #309: batch walk-forward P&L over (candidate, window)
pub mod protocol; // #264: windows table, candidate ledger, sealed list, one-read lockbox
pub mod retire; // #924: retire a locked range after its one sealed read
pub mod trend; // #932: long-term daily trend family
pub mod window_stats;
pub mod zip; // #123: minimal stored/deflate ZIP reader
