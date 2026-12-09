//! Island-model, multi-objective evolutionary search.
//!
//! A population of expression individuals evolves on separate islands, tracked
//! against a global Pareto front over (error, complexity), with generations,
//! migration and restarts.
//!
//! Optimisation notes (see `docs/optimisation.md`):
//! * offspring constants are fitted with Levenberg–Marquardt, not perturbed
//!   randomly, so a good *shape* is immediately usable;
//! * each island evolves on its own thread, so islands scale across cores;
//! * structurally identical offspring are discarded before evaluation, so the
//!   engine never pays twice for the same expression;
//! * selection uses lexicographic parsimony pressure (error first, size as a
//!   tie-break) so bloat is controlled without a hand-tuned penalty;
//! * the loop stops early when it has converged, or when a time budget is hit.

use crate::afp;
use crate::checkpoint::{Backend, Checkpoint, Individual, IslandState};
use crate::mix::{MixCounts, MixWindow};
use crate::complexity::ComplexityModel;
use crate::data::Sample;
use crate::expr::{
    self, crossover_with_opts, eval, mutate_with_opts, random_tree_with, AggTable, Node, Op,
};
use crate::metrics::{score_weighted, Metric};
// #15: multi-output combined error and per-output constant fitting.
use crate::multi;
use crate::pareto::{Archive, Sol};
#[cfg(feature = "cuda")]
use crate::postfix::{unique_slots, Arena, FrontParents, Variation};
// #18: convergence statistics live in their own module; the search only calls
// `ProgressStats::observe` once per generation.
use crate::progress_stats::{Convergence, ProgressSnapshot, ProgressStats};
// #120: the opt-in quality-diversity archive.
use crate::qd::{self, QdArchive, QdReport};
use crate::rng::Mt;
// #25: the dimensional algebra lives in its own module; the search only asks
// `Config::accepts_dimensions`.
use crate::units::Units;
use std::collections::BTreeMap;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VariationMode {
    /// Use the flat postfix engine when the run qualifies, else the `Node` path.
    #[default]
    Auto,
    /// Always use the historical owned-tree loop.
    Node,
    /// Require the flat postfix engine; refuse the run when it does not qualify.
    Postfix,
}

impl VariationMode {
    pub fn as_str(self) -> &'static str {
        match self {
            VariationMode::Auto => "auto",
            VariationMode::Node => "node",
            VariationMode::Postfix => "postfix",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(VariationMode::Auto),
            "node" => Ok(VariationMode::Node),
            "postfix" => Ok(VariationMode::Postfix),
            other => Err(format!(
                "variation must be 'auto', 'node' or 'postfix', got '{}'",
                other
            )),
        }
    }
}

/// #465: how an island chooses its next population.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Selection {
    /// Generational replacement with lexicographic parsimony tournaments.
    #[default]
    Lexicographic,
    /// Age-fitness Pareto survivor selection over parents and offspring.
    Afp,
    /// #1023: generational replacement with epsilon-lexicase parent selection.
    Lexicase,
}

impl Selection {
    pub fn as_str(self) -> &'static str {
        match self {
            Selection::Lexicographic => "lexicographic",
            Selection::Afp => "afp",
            Selection::Lexicase => "lexicase",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "lexicographic" => Ok(Selection::Lexicographic),
            "afp" => Ok(Selection::Afp),
            "lexicase" => Ok(Selection::Lexicase),
            other => Err(format!(
                "selection must be 'lexicographic', 'afp' or 'lexicase', got '{}'",
                other
            )),
        }
    }
}

/// #1022: which stall rule restarts an island.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RestartPolicy {
    /// An island restarts after two checks 60 generations apart in which its
    /// best error is worse than the archive's.
    #[default]
    Archive,
    /// An island restarts when its own best error has not improved for one
    /// restart interval, unless it is the keeper; a restarted island is
    /// isolated from front parents and migrants.
    Island,
}

impl RestartPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            RestartPolicy::Archive => "archive",
            RestartPolicy::Island => "island",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "archive" => Ok(RestartPolicy::Archive),
            "island" => Ok(RestartPolicy::Island),
            other => Err(format!(
                "restart policy must be 'archive' or 'island', got '{}'",
                other
            )),
        }
    }
}

/// #1070: where an island draws its front parents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FrontScope {
    /// The global Pareto front of every island's members.
    #[default]
    Global,
    /// The island's own error/complexity front; fronts travel along the
    /// migration moves only.
    Island,
}

impl FrontScope {
    pub fn as_str(self) -> &'static str {
        match self {
            FrontScope::Global => "global",
            FrontScope::Island => "island",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "global" => Ok(FrontScope::Global),
            "island" => Ok(FrontScope::Island),
            other => Err(format!("front scope must be 'global' or 'island', got '{}'", other)),
        }
    }
}

/// #1029: which member an island sends at a migration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MigrationPolicy {
    /// The best member of the source island.
    #[default]
    Ring,
    /// The winner of a tournament of [`MIGRANT_TOURNAMENT`] draws over the
    /// source island, skipped when the destination already holds its error.
    RingTournament,
}

/// #1029: draws of the migrant tournament under `--migration-policy
/// ring-tournament`.
pub const MIGRANT_TOURNAMENT: usize = 8;

impl MigrationPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            MigrationPolicy::Ring => "ring",
            MigrationPolicy::RingTournament => "ring-tournament",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "ring" => Ok(MigrationPolicy::Ring),
            "ring-tournament" => Ok(MigrationPolicy::RingTournament),
            other => Err(format!("migration policy must be 'ring' or 'ring-tournament', got '{}'", other)),
        }
    }
}

/// #1078: when a candidate keeps its fitted constants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FitAccept {
    /// Always.
    #[default]
    Always,
    /// Only when the search fitness is not worse than with the constants the
    /// candidate had before the fit.
    Fitness,
}

impl FitAccept {
    pub fn as_str(self) -> &'static str {
        match self {
            FitAccept::Always => "always",
            FitAccept::Fitness => "fitness",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "always" => Ok(FitAccept::Always),
            "fitness" => Ok(FitAccept::Fitness),
            other => Err(format!("--fit-accept must be 'always' or 'fitness', got '{}'", other)),
        }
    }
}

/// #471: which edit kinds the node-path mutation draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MutationMix {
    /// Point 25 %, terminal 35 %, subtree 40 %.
    #[default]
    Classic,
    /// Adds insert, delete, swap and rotate.
    Extended,
}

impl MutationMix {
    pub fn as_str(self) -> &'static str {
        match self {
            MutationMix::Classic => "classic",
            MutationMix::Extended => "extended",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "classic" => Ok(MutationMix::Classic),
            "extended" => Ok(MutationMix::Extended),
            other => Err(format!(
                "mutation mix must be 'classic' or 'extended', got '{}'",
                other
            )),
        }
    }

    pub fn weights(self) -> expr::MixWeights {
        match self {
            MutationMix::Classic => expr::CLASSIC_MIX,
            MutationMix::Extended => expr::EXTENDED_MIX,
        }
    }
}

/// #480: what ranks a candidate. Constants are always fitted with the configured
/// metric; this chooses only the value the archive and selection compare.
#[derive(Clone, Default)]
pub enum Fitness {
    /// The configured `--metric` on the training sample.
    #[default]
    Metric,
    /// The exact long/flat net regret on the canonical training rows.
    LongPnl(std::sync::Arc<crate::trading::FitnessBook>),
    /// Read from a checkpoint: only the book hash is known. The CLI replaces
    /// it with the rebuilt book before the search starts.
    SavedLongPnl(u64),
}

impl Fitness {
    /// The comparison and checkpoint key: kind plus book hash.
    pub fn key(&self) -> String {
        match self {
            Fitness::Metric => "metric".to_string(),
            Fitness::LongPnl(book) => format!("long_pnl:{:016x}", book.hash()),
            Fitness::SavedLongPnl(hash) => format!("long_pnl:{:016x}", hash),
        }
    }

    pub fn is_metric(&self) -> bool {
        matches!(self, Fitness::Metric)
    }

    fn book(&self) -> Option<&crate::trading::FitnessBook> {
        match self {
            Fitness::LongPnl(book) => Some(book),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct Config {
    pub generations: usize,
    pub islands: usize,
    pub pop: usize,
    /// Maximum configured complexity (see [`ComplexityModel`]).
    pub max_complexity: usize,
    /// How a candidate's complexity is measured and ranked on the front.
    pub complexity_model: ComplexityModel,
    pub metric: Metric,
    /// #480: the value candidates are ranked by. Saved search state.
    pub fitness: Fitness,
    pub seed: u32,
    pub ops: Vec<Op>,
    pub migration_interval: usize,
    pub restart_interval: usize,
    pub init_depth: usize,
    /// Levenberg–Marquardt iterations for constant fitting (0 disables).
    pub fit_iters: usize,
    /// #1042: damped trial budget of the device fit kernel's squared arm; `0`
    /// means `4 * fit_iters` (see [`Config::fit_max_iters_effective`]). Saved
    /// search state.
    pub fit_max_iters: usize,
    /// #116: exact constant-fitting arm. `Exact` is the historical CPU LM;
    /// `Auto`/`Linear` use the closed-form linear least-squares arm for trees
    /// affine in every constant and fall back to LM otherwise. Changing it
    /// changes the trajectory, so it is a saved search setting.
    pub fit_strategy: crate::fit::FitStrategy,
    /// #611: schedule of the CPU `absolute` and `implicit_residual` constant
    /// fit inside the search. A non-`nested` value changes the fitted constants,
    /// so it is a saved search setting; reported members are refit on `nested`.
    pub fit_irls: crate::fit::FitIrls,
    /// #496: arithmetic of the device fit kernel's polish. Saved search state.
    pub fit_polish: crate::fit::FitPolish,
    /// #223: which offspring the deferred GPU fit admits. A resolved default
    /// or `auto` GPU arm admits every candidate with constants; an explicit
    /// `gpu` arm keeps the screened fraction. Saved search state.
    pub fit_admission: crate::fit::FitAdmission,
    /// #116: print one `# fit:` line with the arm counts. Reporting only; it is
    /// not saved in a checkpoint and is ignored by the search settings check.
    pub fit_report: bool,
    /// Discard structurally duplicated offspring before evaluating them.
    pub dedup: bool,
    /// #477: reject offspring and random trees with no row-dependent input
    /// before the constant fit, except the first constant of an island.
    /// Saved search state.
    pub reject_constant_offspring: bool,
    /// #848: under the long/flat fitness, reject trees whose position cannot
    /// depend on the inputs before the constant fit and keep them out of the
    /// archive. Saved search state.
    pub reject_fixed_position: bool,
    /// #1024: fit the constants that only reach the root through a comparison
    /// or an `if` condition by an exact 1-D search after the LM. Saved search
    /// state.
    pub fit_thresholds: bool,
    /// #1078: when a candidate keeps its fitted constants. Saved search state.
    pub fit_accept: FitAccept,
    /// Wall-clock budget in seconds; `None` means no limit.
    pub time_budget: Option<f64>,
    /// #1019: the stop and the final-refit reserve on the process clock.
    /// Execution setting: not saved, not hashed.
    pub wall_budget: Option<crate::wall_budget::WallBudget>,
    /// #855: a chunk that stops on `time_budget` saves its search state and
    /// skips the end-of-run report. Execution setting: not saved, not hashed.
    pub interim_chunk: bool,
    /// Stop after this many generations with no improvement (0 disables).
    pub patience: usize,
    /// Number of training rows used to score and fit candidates in a
    /// generation. `None` scores the full training sample. #86: a request at
    /// least the training size is an exact no-op, and a request above the
    /// measured break-even (`3/5` of the rows) is widened to the full sample
    /// because the per-generation rebuild and carried-individual refit cost
    /// more than the rows saved. Values below 2 are rejected by the CLI.
    pub predictor_samples: Option<usize>,
    /// #85: number of rows used to **fit** constants in a generation. `0`
    /// disables screening (today's behaviour); any value at least the
    /// generation's sample size is a no-op. Candidates are still scored on the
    /// generation's full sample and the surviving archive is refit on every
    /// training row before it is reported. Values below 2 are rejected by the
    /// CLI.
    pub fit_samples: usize,
    /// #116: `--fit-rows N`. Like [`fit_samples`](Self::fit_samples), fit
    /// constants on a deterministic `N`-row subsample and score on all rows;
    /// `0` keeps the historical path and `N` at least the sample size is an
    /// exact no-op. When both are set, `fit_rows` wins and is reported as such.
    pub fit_rows: usize,
    /// #948: the fit rows when the training sample also holds book rows without a
    /// fit label. Every constant fit and `--fit-rows` draw reads these rows only;
    /// scoring reads the full training sample.
    pub fit_view: Option<std::sync::Arc<Sample>>,
    /// #255: hard bound on how many admitted candidates one generation may
    /// refit with the exact CPU fallback arm. The first `N` fallbacks in the
    /// rotated prefix order (#1125: group, then island from a start island that
    /// moves with the seed and the generation) are refit; any remainder keeps the finite
    /// constants the device produced and is reported in `fit_fallback_bounded`.
    /// `0` disables the bound. The default is high enough not to fire on the
    /// recorded cell, so normal runs are bit-identical to the serial loop.
    pub fit_fallback_max: usize,
    /// #495: finalist refit band. After a device-fit search only trees whose
    /// full-data error is within this relative distance of the lowest error at
    /// no greater cost, plus every reported front member, get the exact CPU
    /// refit. `inf` refits every unique tree.
    pub refit_band: f64,
    /// #116: disk-backed rows for the streaming fit arm. `Some` only when the
    /// CLI resolved a resident `.rcsb` store whose prepared training rows can be
    /// re-read exactly; it is read by `--fit-strategy stream` and never changes
    /// selection or scoring. Like [`simd`](Self::simd), it is a path choice and
    /// is not saved in a checkpoint.
    pub fit_stream_source: Option<std::sync::Arc<crate::fit::StoreSpec>>,
    /// #76: let the global Pareto front supply a fraction of parents. `false`
    /// is the pre-#76 algorithm, bit for bit; `true` (the default when it is
    /// measured to help) draws a parent from the front with probability
    /// [`FRONT_PARENT_P`] instead of the island tournament.
    pub front_parents: bool,
    /// #25: declared units for the inputs (in input order) and the target.
    /// `None` disables dimensional analysis entirely.
    pub units: Option<Units>,
    /// #25: reject a candidate whose root dimension differs from the target's
    /// (infinite error) instead of merely noting the mismatch.
    pub require_dimensions: bool,
    /// #120: bins per descriptor axis for the opt-in quality-diversity archive.
    /// `0` disables it (the default), so every existing trajectory and pinned
    /// archive is unchanged.
    pub qd_bins: usize,
    /// #120: maximum local Pareto front per descriptor cell.
    pub qd_cell_cap: usize,
    /// #120: use a CVT-MAP-Elites archive (K centroids) instead of the
    /// rectangular grid. `qd_bins` is then the number of centroids.
    pub qd_cvt: bool,
    /// #120: feed the archive back into parent selection, migration and
    /// restarts (UCB1, stratified cells, least-occupied reseeding). Off means
    /// the layer is passive and the trajectory is unchanged.
    pub qd_policy: bool,
    /// #120 control: `0` is the UCB1 mix, `1` selects cells uniformly and `2`
    /// hashes descriptors to random cells. Only the first is the proposed
    /// method; the other two are equal-budget controls.
    pub qd_control: u8,
    /// #1084: what the QD descriptor axes measure. `Book` reads the long/flat
    /// fitness book and needs `--fitness pnl`; `Moments` is the original pair.
    pub qd_descriptor: qd::DescriptorKind,
    /// Optional progress callback, invoked once per generation.
    pub progress: Option<ProgressFn>,
    /// #211: optional development-log callback, invoked once per generation
    /// with the measured record. Like [`progress`](Self::progress) it is a
    /// reporting hook: it is not search state, is ignored by
    /// [`search_setting_differences`](Self::search_setting_differences), and
    /// `None` (the default) skips every measurement the log would need.
    pub dev_log: Option<DevFn>,
    /// #462: optional front observer, invoked once per generation after the
    /// archive update with the 1-based generation, the elapsed search seconds
    /// and the archive. Reporting only: not search state, not saved in a
    /// checkpoint, ignored by [`search_setting_differences`](Self::search_setting_differences).
    pub front_observer: Option<FrontFn>,
    /// #466: prune neutral code from the front members after the generation
    /// loop. It runs after the loop, so it is not search state: it is not
    /// saved in a checkpoint and is ignored by
    /// [`search_setting_differences`](Self::search_setting_differences).
    pub prune: bool,
    /// #466: training rows the prune fits on; a larger sample is subsampled.
    pub prune_rows: usize,
    /// #466: cap on candidate fits per run (0 disables the prune).
    pub prune_budget: usize,
    // #27: use the SoA/AVX evaluator for candidate predictions. This is a
    // path choice, not a search setting: both paths must produce the same
    // errors, so it is ignored by `search_setting_differences`.
    pub simd: bool,
    /// #26: allow the batched GPU evaluator when the crate is built with
    /// `--features cuda` and a device is present. This is a performance choice
    /// only: it is not part of the checkpoint settings, and the numbers the
    /// user reads are always re-scored on the CPU in `f64`.
    pub gpu: bool,
    /// #604: an explicit `--gpu` (or `--dispatch device`). A device failure
    /// after the start-up probe ends the run with an error instead of
    /// continuing on the CPU. The two start-up refusals the CLI turns into
    /// exit 2 (lexicase selection, refused by the search up front, and a masked
    /// sd-unit book) end the run too. Not a search setting.
    pub gpu_required: bool,
    /// #26: print the one-line `# gpu: ...` note. The CLI clears this with
    /// `--quiet`, which promises an empty stderr for machine-readable output.
    pub gpu_notes: bool,
    /// #293: `--gpu-memory`, an upper bound on the device memory the run may
    /// plan on. Not a search setting: it is ignored by the checkpoint check.
    pub gpu_memory: Option<u64>,
    /// #438: `--dispatch`. `Device` skips the per-stage timing comparison only;
    /// refusals and CPU-contract stages still route to the CPU. Not a search
    /// setting.
    pub dispatch: crate::dispatch::DispatchMode,
    /// #733: where Auto dispatch takes its rates from: the corpus anchors, a
    /// calibration file, or the per-process probe. Not a search setting.
    pub calibration: crate::dispatch::CalibrationSource,
    /// #119: bounded producer/scorer overlap depth in batches (`0` disables).
    /// While the GPU scores a batch, the CPU keeps generating and fitting the
    /// next candidates. This is a scheduling choice only: the scored values,
    /// candidate order and archive are identical to the synchronous path, so it
    /// is not saved in a checkpoint.
    pub pipeline_depth: usize,
    /// #463: worker threads for fitting and scoring offspring. Scheduling
    /// only: results are bit-identical for every value, so it is not saved in
    /// a checkpoint. `1` runs every phase serially on the island thread.
    pub threads: usize,
    /// #733: `--threads` was given. Only then do the fit cost checks use
    /// `threads`; otherwise they use [`DEFAULT_FIT_COST_CORES`], so the default
    /// resolution does not follow the CPU affinity of the process.
    pub threads_explicit: bool,
    /// #958: run the exact CPU fallback fits of the device fit stage on the
    /// fallback pool beside the device work. Scheduling only: the trees and
    /// errors equal the serial arm bit for bit, so it is not saved in a
    /// checkpoint. `false` keeps the serial arm after the device batch.
    pub fit_tail_overlap: bool,
    /// #1075: release the device fit answers of the synchronous fit stage in
    /// this many ordered device calls, so the exact fits of released fallbacks
    /// start while later calls run. Scheduling only: the outcome equals one
    /// call bit for bit, so it is not saved in a checkpoint. `0` and `1` keep
    /// one call; `RCSR_FIT_RELEASE_WAVES` sets it from the command line.
    pub fit_release_waves: usize,
    /// #122: which variation engine to use. `auto` selects the flat postfix
    /// engine only for a large, fit-free GPU run.
    pub variation: VariationMode,
    /// #465: survivor and parent selection inside an island.
    pub selection: Selection,
    /// #1023: cases one `--selection lexicase` generation selects on (rows
    /// under the metric fitness, sub-books under `--fitness pnl`). Saved search
    /// setting, read only under lexicase.
    pub lexicase_cases: usize,
    /// #1082: parent tournaments draw over the book representatives of an
    /// island (`--same-book-guard`). Saved search setting.
    pub same_book_guard: bool,
    /// #1022: which stall rule restarts an island. Saved search setting.
    pub restart_policy: RestartPolicy,
    /// #1022: generations a restarted island takes no front parent and no
    /// migrant. Read only under `--restart-policy island`.
    pub restart_isolation: usize,
    /// #1100: the highest this many islands form the explore tier (0: none).
    /// Saved search setting.
    pub explore_islands: usize,
    /// #1070: where front parents come from. Saved search setting.
    pub front_scope: FrontScope,
    /// #1029: which member an island sends at a migration. Saved search
    /// setting.
    pub migration_policy: MigrationPolicy,
    /// #471: the node-path edit weights. Changes the trajectory, so it is a
    /// saved search setting.
    pub mutation_mix: MutationMix,
    /// #471: probability that a crossover cut point is an internal node.
    pub crossover_internal: f64,
    /// #471: per-island edit weights learned from success rates.
    pub adaptive_mix: bool,
}

/// A per-generation progress report.
#[derive(Clone, Debug)]
pub struct Progress {
    pub generation: usize,
    pub total_generations: usize,
    pub best_error: f64,
    pub pareto_members: usize,
    // #18: confidence, stability, maturity and percent_converged.
    pub convergence: Convergence,
}

/// Progress callback type. `Send + Sync` so islands can report concurrently.
pub type ProgressFn = std::sync::Arc<dyn Fn(Progress) + Send + Sync>;

/// #211: development-log callback type. Called once per completed generation on
/// the search's main thread with a fully measured
/// [`GenRecord`](crate::devlog::GenRecord); the CLI formats it as one NDJSON
/// line. Not called at all when no log is attached.
pub type DevFn = std::sync::Arc<dyn Fn(&crate::devlog::GenRecord) + Send + Sync>;

/// #462: front observer callback type. Called once per generation with the
/// 1-based generation, the elapsed search seconds and the archive.
pub type FrontFn = std::sync::Arc<dyn Fn(usize, f64, &Archive) + Send + Sync>;

/// #211: per-generation counters shared by the island threads.
///
/// Every increment is a relaxed atomic add on a counter that only exists when a
/// development log is attached, so the search pays one predictable branch per
/// counted event and nothing else. Nothing here feeds back into variation,
/// fitting or selection: the counters are write-only for the whole generation.
#[derive(Debug, Default)]
pub struct GenCounters {
    pub attempts: std::sync::atomic::AtomicU64,
    pub duplicates: std::sync::atomic::AtomicU64,
    pub too_complex: std::sync::atomic::AtomicU64,
    pub offspring: std::sync::atomic::AtomicU64,
    pub fitted: std::sync::atomic::AtomicU64,
    /// Constant-fitting CPU time, nanoseconds, summed over threads.
    pub fit_ns: std::sync::atomic::AtomicU64,
    /// Candidate-evaluation CPU time, nanoseconds, summed over threads.
    pub eval_ns: std::sync::atomic::AtomicU64,
    /// #463: wall time of the parallel fit-and-score phase, nanoseconds,
    /// summed over islands.
    pub batch_ns: std::sync::atomic::AtomicU64,
    /// #463: candidates dropped after the fit because they exceeded the
    /// complexity cap; each one re-enters variation.
    pub post_fit_drops: std::sync::atomic::AtomicU64,
    /// #500: carried individuals re-scored at the start of a generation.
    pub reevals: std::sync::atomic::AtomicU64,
    /// #477: offspring rejected before the fit because no input reaches the
    /// rows outside an aggregate or meta operator.
    pub constant: std::sync::atomic::AtomicU64,
    /// #848: offspring rejected before the fit because their position cannot
    /// depend on the inputs.
    pub fixed_position: std::sync::atomic::AtomicU64,
    /// #1078 #1117: the `--fit-accept fitness` decisions by path. The island
    /// loop shares one run-level set with every generation, so a record reads
    /// the change between two snapshots.
    pub fit_paths: std::sync::Arc<FitAcceptCounts>,
    /// Whether the fit, eval and batch timers read the clock. Off outside a
    /// development log; the counts are kept either way.
    pub timed: bool,
}

impl GenCounters {
    fn add(slot: &std::sync::atomic::AtomicU64, by: u64) {
        slot.fetch_add(by, std::sync::atomic::Ordering::Relaxed);
    }

    fn get(slot: &std::sync::atomic::AtomicU64) -> u64 {
        slot.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Increment `field` on `self` when a log is attached.
    fn count(c: Option<&GenCounters>, field: fn(&GenCounters) -> &std::sync::atomic::AtomicU64) {
        if let Some(c) = c {
            Self::add(field(c), 1);
        }
    }

    /// Total of `field` across the generation's threads.
    fn total(
        c: Option<&GenCounters>,
        field: fn(&GenCounters) -> &std::sync::atomic::AtomicU64,
    ) -> u64 {
        c.map(|c| Self::get(field(c))).unwrap_or(0)
    }

    /// Total of `field` in seconds.
    fn seconds(
        c: Option<&GenCounters>,
        field: fn(&GenCounters) -> &std::sync::atomic::AtomicU64,
    ) -> f64 {
        Self::total(c, field) as f64 / 1e9
    }
}

/// #211: `fit_constants`, timed and counted only when a log is attached.
#[inline]
fn fit_counted(
    counters: Option<&GenCounters>,
    tree: &mut Node,
    cfg: &Config,
    fit: &Sample,
    score: &Sample,
) -> Option<FitResult> {
    let t = counters.filter(|c| c.timed).map(|_| std::time::Instant::now());
    let out = fit_constants(tree, cfg, fit, score);
    if let (Some(c), Some(t)) = (counters, t) {
        GenCounters::add(&c.fitted, 1);
        GenCounters::add(&c.fit_ns, t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
    }
    out
}

/// #211: an evaluated individual, timed only when a log is attached.
#[inline]
fn eval_counted(counters: Option<&GenCounters>, make: impl FnOnce() -> Ind) -> Ind {
    let t = counters.filter(|c| c.timed).map(|_| std::time::Instant::now());
    let ind = make();
    if let (Some(c), Some(t)) = (counters, t) {
        GenCounters::add(&c.eval_ns, t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
    }
    ind
}

/// #1078: the tree before a fit, for the `--fit-accept fitness` gate. `None`
/// under `always`.
fn pre_fit_tree(cfg: &Config, tree: &Node) -> Option<Node> {
    (cfg.fit_accept == FitAccept::Fitness).then(|| expr::simplify(tree))
}

/// #1078: keep `fitted` unless the candidate scored with its pre-fit tree
/// `before` (from [`pre_fit_tree`]) has a lower error on `train`. A fit that
/// moved nothing costs no second score. `None` keeps `fitted`.
fn gate_fit(
    counters: Option<&GenCounters>,
    counts: Option<&FitAcceptCounts>,
    path: FitPath,
    before: Option<Node>,
    fitted: Ind,
    train: &EvalSample,
    cfg: &Config,
) -> Ind {
    let Some(before) = before else { return fitted };
    if expr::structural_hash(&before) == expr::structural_hash(&fitted.tree) {
        return fitted;
    }
    let unfitted = eval_counted(counters, || Ind::evaluated(before, train, cfg));
    let (ind, kept) = accept_fit(unfitted, fitted);
    if let Some(counts) = counts {
        counts.record(path, kept);
    }
    ind
}

/// #463: candidates per worker below which a batch of cheap fits runs
/// serially, because spawning the workers costs more than the fits.
const MIN_BATCH_PER_WORKER: usize = 16;

/// #463: training rows from which one fit is expensive enough that a worker
/// pays off for a single candidate.
const HEAVY_FIT_ROWS: usize = 2048;

/// #463: workers worth spawning for `n` candidates of `rows` rows.
fn batch_workers(workers: usize, n: usize, rows: usize) -> usize {
    let per = if rows >= HEAVY_FIT_ROWS { 1 } else { MIN_BATCH_PER_WORKER };
    workers.min(n / per).max(1)
}

/// #463: map `f` over `items` on up to `workers` threads and return the
/// results in input order. Work is handed out one item at a time, so uneven
/// fit costs balance. `f` must not touch shared mutable state that changes
/// the result, so the output is independent of `workers`.
pub(crate) fn par_map<T: Send, R: Send>(workers: usize, items: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let n = items.len();
    let workers = workers.min(n);
    if workers <= 1 {
        return items.into_iter().map(f).collect();
    }
    let slots: Vec<Mutex<Option<T>>> = items.into_iter().map(|t| Mutex::new(Some(t))).collect();
    let out: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let blocks = expr::current_blocks();
    let run = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        let item = slots[i].lock().unwrap().take().expect("each slot is taken once");
        let r = f(item);
        *out[i].lock().unwrap() = Some(r);
    };
    std::thread::scope(|s| {
        for _ in 1..workers {
            let blocks = blocks.clone();
            let run = &run;
            s.spawn(move || {
                expr::set_blocks(blocks);
                run();
            });
        }
        run();
    });
    out.into_iter()
        .map(|m| m.into_inner().unwrap().expect("every slot is filled"))
        .collect()
}

/// #463: phase B of an island generation. Fit (when `fit`), simplify and score
/// `trees` on `workers` threads; results keep the input order. Neither the fit
/// nor the score draws from the RNG, so the output does not depend on
/// `workers`.
fn fit_and_score(
    trees: Vec<Node>,
    workers: usize,
    cfg: &Config,
    train: &EvalSample,
    fit_sample: &Sample,
    fit: bool,
    defer_gpu: bool,
    counters: Option<&GenCounters>,
    rows: Option<u64>, // #500: rows version of `train`, `None` for a subset
) -> Vec<Ind> {
    let t = counters.filter(|c| c.timed).map(|_| std::time::Instant::now());
    let workers = batch_workers(workers, trees.len(), train.sample.len());
    let out = par_map(workers, trees, |mut tree| {
        let mut fitted = None;
        let before = if fit { pre_fit_tree(cfg, &tree) } else { None }; // #1078: a CPU fit under a device score is scored on the CPU
        if fit {
            fitted = fit_counted(counters, &mut tree, cfg, fit_sample, train.sample); // #85 #87 #211
            tree = expr::simplify(&tree);
        }
        // #26: with the GPU batch active the fitness is filled in later.
        let mut ind = if defer_gpu && before.is_none() {
            Ind::pending(tree, cfg)
        } else {
            let ind = eval_counted(counters, || Ind::evaluated_fitted(tree, fitted, train, cfg)); // #25 #87 #211
            gate_fit(counters, counters.map(|c| &*c.fit_paths), FitPath::Offspring, before, ind, train, cfg) // #1078
        };
        ind.confirm_inf(rows);
        ind
    });
    if let (Some(c), Some(t)) = (counters, t) {
        GenCounters::add(&c.batch_ns, t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
    }
    out
}

/// #255: default per-generation cap on exact CPU fallback refits. It is a
/// safety bound, not a tuning knob: a generation would have to send more than
/// this many candidates to the CPU before it changes any result. The recorded
/// cell admitted at most 540 per generation.
pub const DEFAULT_FIT_FALLBACK_MAX: usize = 4096;

/// #1032: chunks a submission can queue without blocking the submitter; the
/// largest per-generation tail is `--fit-fallback-max` (4096) and a generation
/// never checks more slots than it has candidates.
#[cfg(feature = "cuda")]
const FALLBACK_QUEUE_CHUNKS: usize = 4096;

/// #466: default `--prune-rows`.
pub const DEFAULT_PRUNE_ROWS: usize = 20_000;
/// #466: default `--prune-budget`.
pub const DEFAULT_PRUNE_BUDGET: usize = 20_000;

mod island_policy;
#[cfg(feature = "cuda")]
use island_policy::ArenaIslands;
use island_policy::{IslandPolicy, ParentSource, TreeIslands};
mod prune;
pub use prune::PruneReport;
mod fit_route; // #1091: the fit route of both device fit schedules
mod fit_accept; // #1117: the fit-accept decision counts
pub use fit_accept::{FitAcceptCounts, FitAcceptReport, FitPath};
mod lexicase; // #1023: epsilon-lexicase parent selection
pub use lexicase::{limit_refusal as lexicase_limit_refusal, metric_refusal as lexicase_metric_refusal, DEFAULT_LEXICASE_CASES, MAX_LEXICASE_CASES};
use fit_route::{accept_fit, unfitted_wins};
#[cfg(feature = "cuda")]
use fit_route::{DeviceArm, ExactFits, FitRoute, FitSettings, Rotation, RouteCounts};
#[cfg(all(test, feature = "cuda"))]
pub(crate) use fit_route::route_capped_on_device;
/// #495: default relative band of the finalist refit (`inf`: refit every unique tree).
pub const DEFAULT_REFIT_BAND: f64 = f64::INFINITY;

impl Default for Config {
    fn default() -> Self {
        Config {
            generations: 200,
            islands: 1,
            pop: 200,
            max_complexity: 30,
            complexity_model: ComplexityModel::default(),
            metric: Metric::Absolute,
            fitness: Fitness::Metric,
            seed: 0,
            ops: Op::default_set(),
            migration_interval: 25,
            restart_interval: 60,
            init_depth: 3,
            fit_iters: 8,
            fit_max_iters: 0, // #1042: 4 * fit_iters
            fit_strategy: crate::fit::FitStrategy::Exact, // #116
            fit_irls: crate::fit::FitIrls::Nested,
            fit_polish: crate::fit::FitPolish::F64,
            fit_admission: crate::fit::FitAdmission::Screened,
            fit_report: false,
            dedup: true,
            reject_constant_offspring: false,
            reject_fixed_position: false,
            fit_thresholds: false,
            fit_accept: FitAccept::Always,
            time_budget: None,
            wall_budget: None,
            interim_chunk: false,
            patience: 40,
            predictor_samples: None,
            fit_samples: 0, // #85: off by default
            fit_rows: 0,    // #116: off by default
            fit_view: None,
            fit_fallback_max: DEFAULT_FIT_FALLBACK_MAX, // #255
            refit_band: DEFAULT_REFIT_BAND, // #495
            fit_stream_source: None,
            front_parents: true, // #76: measured on the known-truth suite
            units: None,
            require_dimensions: false,
            qd_bins: 0, // #120: off
            qd_cell_cap: 4,
            qd_cvt: false,
            qd_policy: false,
            qd_control: 0,
            qd_descriptor: qd::DescriptorKind::Moments,
            progress: None,
            dev_log: None, // #211: off unless --dev-log is given
            front_observer: None, // #462
            prune: false,         // #466: opt in with --prune
            prune_rows: DEFAULT_PRUNE_ROWS,
            prune_budget: DEFAULT_PRUNE_BUDGET,
            simd: true, // #27
            // #141: the GPU is the default backend when the binary is built
            // with CUDA and a device is available. The probe happens once at
            // startup; a non-CUDA build, a missing device or an unsupported
            // objective falls back to the CPU. `--no-gpu`/`--cpu` is the
            // deliberate override and `--gpu` asserts that a device exists.
            gpu: cfg!(feature = "cuda"),
            gpu_required: false,
            gpu_notes: true,
            gpu_memory: None,
            dispatch: crate::dispatch::DispatchMode::Auto,
            calibration: crate::dispatch::CalibrationSource::Anchors,
            pipeline_depth: 2, // #119: only used when the GPU path is active
            threads: 1,
            threads_explicit: false,
            fit_tail_overlap: true,
            fit_release_waves: 0,
            variation: VariationMode::Auto,
            selection: Selection::Lexicographic,
            lexicase_cases: DEFAULT_LEXICASE_CASES,
            same_book_guard: false, // #1082
            restart_policy: RestartPolicy::Archive,
            restart_isolation: 25,
            explore_islands: 0,
            front_scope: FrontScope::Global,
            migration_policy: MigrationPolicy::Ring,
            mutation_mix: MutationMix::Classic,
            crossover_internal: 0.0,
            adaptive_mix: false,
        }
    }
}

/// #1042: the damped trial budget of the device fit kernel for `fit_iters`
/// and a requested `fit_max_iters`: `0` means `4 * fit_iters`, and the
/// budget is never below `fit_iters`.
pub fn fit_max_iters_budget(fit_iters: usize, fit_max_iters: usize) -> usize {
    let asked = if fit_max_iters == 0 { 4 * fit_iters } else { fit_max_iters };
    asked.max(fit_iters)
}

impl Config {
    /// #1042: the damped trial budget the device fit kernel runs with.
    pub fn fit_max_iters_effective(&self) -> usize {
        fit_max_iters_budget(self.fit_iters, self.fit_max_iters)
    }

    /// #611: whether the candidate fit runs a reweighted L1 schedule.
    pub fn fit_irls_active(&self) -> bool {
        self.fit_irls != crate::fit::FitIrls::Nested
            && self.fit_iters > 0
            && matches!(self.metric, Metric::Absolute | Metric::ImplicitResidual)
    }

    /// The names of search settings that differ between two configurations.
    ///
    /// `generations` is deliberately excluded: it is a **budget**, not a
    /// property of the trajectory. Resuming may extend it (never shorten it),
    /// and every other setting must match the checkpoint exactly. `progress`
    /// and `dev_log` (#211) are reporting callbacks, not search state, and are
    /// ignored.
    pub fn search_setting_differences(&self, other: &Config) -> Vec<&'static str> {
        use crate::settings::{self, Group};
        let mut diff = Vec::new();
        macro_rules! compare {
            ($field:ident, $name:expr) => {
                if self.$field != other.$field {
                    diff.push($name);
                }
            };
        }
        compare!(islands, "islands");
        compare!(pop, "pop");
        compare!(max_complexity, "max_complexity");
        compare!(complexity_model, "complexity model");
        compare!(metric, "metric");
        if self.fitness.key() != other.fitness.key() {
            diff.push("fitness"); // #480
        }
        compare!(seed, "seed");
        compare!(ops, "ops");
        settings::differences(Group::Schedule, self, other, &mut diff); // #1109
        settings::differences(Group::Filter, self, other, &mut diff); // #1083
        settings::differences(Group::Fit, self, other, &mut diff);
        compare!(init_depth, "init_depth");
        compare!(fit_iters, "fit_iters");
        // #1042: `0` and `4 * fit_iters` are the same budget.
        if self.fit_max_iters_effective() != other.fit_max_iters_effective() {
            diff.push("fit_max_iters");
        }
        compare!(fit_strategy, "fit_strategy"); // #116
        compare!(fit_polish, "fit_polish");
        compare!(fit_irls, "fit_irls"); // #611
        compare!(fit_admission, "fit_admission");
        settings::differences(Group::Engine, self, other, &mut diff);
        settings::differences(Group::Variation, self, other, &mut diff);
        settings::differences(Group::Dedup, self, other, &mut diff);
        // #256: `time_budget` is a per-process limit, not search state; a resumed
        // run may set a new one.
        settings::differences(Group::Stop, self, other, &mut diff);
        compare!(predictor_samples, "predictor_samples");
        compare!(fit_samples, "fit_samples"); // #85
        compare!(fit_rows, "fit_rows"); // #116
        compare!(fit_fallback_max, "fit_fallback_max"); // #255
        compare!(refit_band, "refit_band"); // #495
        settings::differences(Group::FrontParents, self, other, &mut diff);
        settings::differences(Group::Island, self, other, &mut diff);
        compare!(qd_bins, "qd_bins"); // #120
        compare!(qd_cell_cap, "qd_cell_cap"); // #120
        compare!(qd_cvt, "qd_cvt"); // #120
        compare!(qd_policy, "qd_policy"); // #120
        compare!(qd_control, "qd_control"); // #120
        settings::differences(Group::Qd, self, other, &mut diff); // #1084
        // #25: units only change the trajectory when they are required; the
        // declaration itself is still part of the saved configuration.
        compare!(units, "units");
        compare!(require_dimensions, "require_dimensions");
        diff
    }

    /// True when both configurations describe the same search trajectory.
    /// The generation budget is excluded (see [`Config::search_setting_differences`]).
    pub fn same_search_settings(&self, other: &Config) -> bool {
        self.search_setting_differences(other).is_empty()
    }

    /// #25: the only dimensional question the search asks.
    ///
    /// A tree is accepted when no units are declared, when dimensional
    /// constraints are not required, or when its inferred root dimension
    /// equals the target's. Everything else is rejected.
    pub fn accepts_dimensions(&self, tree: &Node) -> bool {
        match &self.units {
            Some(units) if self.require_dimensions => units.accepts(tree),
            _ => true,
        }
    }

    /// #471: the variation options of the node path.
    pub fn variation_opts(&self) -> expr::VariationOpts {
        expr::VariationOpts {
            mix: self.mutation_mix.weights(),
            crossover_internal: self.crossover_internal,
        }
    }

    /// #471: the name of a node-path variation flag that is set. The postfix
    /// engine has its own edits and refuses these.
    pub fn node_variation_flag(&self) -> Option<&'static str> {
        if self.mutation_mix != MutationMix::Classic {
            Some("--mutation-mix")
        } else if self.crossover_internal > 0.0 {
            Some("--crossover-internal")
        } else if self.adaptive_mix {
            Some("--adaptive-mix")
        } else {
            None
        }
    }
}

#[derive(Clone)]
struct Ind {
    tree: Node,
    error: f64,
    /// Configured complexity from [`Config::complexity_model`].
    complexity: f64,
    /// #120: behaviour descriptor accumulated from the same prediction vector
    /// that produced `error`. `None` when the QD layer is off, when the tree
    /// was scored on the GPU, on a row subset, with a metric that has no
    /// prediction vector, or before it has been evaluated. The QD archive also
    /// cross-checks a descriptor against the sample it was computed on before
    /// trusting it.
    descriptor: Option<qd::Descriptor>,
    /// #465: generations since the lineage began; only `--selection afp` reads it.
    age: u32,
    /// #500: the rows version on which the CPU confirmed this individual's
    /// `+inf` (a CPU score, a CPU check of a device `+inf`, or a dimension
    /// rejection). `None` means unconfirmed. Any write of `error` clears it.
    inf_rows: Option<u64>,
    /// #1079: under `--adaptive-mix` with a deferred score, the first parent's
    /// error and the bit set of edit kinds that made this offspring. Consumed
    /// by `learn_mix_at_barrier` in the generation that set it; never saved.
    edit: Option<(f64, u8)>,
    /// #1023: under `--selection lexicase --fitness pnl`, the regret of every
    /// kept sub-book from the prediction vector that produced `error`. Any
    /// write of `error` clears it; never saved.
    cases: Option<std::sync::Arc<[f32]>>,
    /// #1082: the long/flat book of the evaluation that produced `error`
    /// under `--fitness pnl`; `None` for a non-finite error, a metric fitness,
    /// or a route that reported no book totals. Any write of `error` clears it.
    book: Option<crate::trading::BookSig>,
}

impl Ind {
    fn set_error(&mut self, error: f64) {
        self.error = error;
        self.inf_rows = None;
        self.cases = None;
        self.book = None;
    }

    /// #1082: `set_error` with the book signature of the same evaluation.
    fn set_scored(&mut self, error: f64, book: Option<crate::trading::BookSig>) {
        self.set_error(error);
        self.book = book.filter(|_| error.is_finite());
    }

    /// #500: mark a `+inf` error as confirmed on the CPU for rows `rows`.
    fn confirm_inf(&mut self, rows: Option<u64>) {
        if self.error == f64::INFINITY {
            self.inf_rows = rows;
        }
    }

    // #15: `fit_iters` lets a multi-output sample fit one constant vector per
    // output. #25: a dimensionally inconsistent candidate is rejected outright
    // when units are required (the predicate is a no-op otherwise).
    // #27: `train` carries the sample and its cached SoA columns.
    fn evaluated(tree: Node, train: &EvalSample, cfg: &Config) -> Self {
        Ind::evaluated_fitted(tree, None, train, cfg)
    }

    /// #87: [`Ind::evaluated`] with the fitter's own SSE available.
    ///
    /// When the metric is `squared`, the fit ran on the same rows that score
    /// the candidate, and simplification folded nothing, the fitted SSE *is*
    /// the score (divided by the row count, exactly as `mean_sq` does), so the
    /// separate scoring sweep is skipped. Every other case keeps the ordinary
    /// evaluation path bit for bit.
    fn evaluated_fitted(
        tree: Node,
        fitted: Option<FitResult>,
        train: &EvalSample,
        cfg: &Config,
    ) -> Self {
        let tree = expr::simplify(&tree);
        let hash = expr::structural_hash(&tree);
        let complexity = cfg.complexity_model.complexity(&tree);
        // #120: when the QD layer is on, obtain the descriptor from the same
        // prediction sweep that scores the candidate. If the fitter's SSE is
        // reused, that sweep does not happen; the error is still reused
        // bit-for-bit (the passive layer must not change the trajectory) and
        // the descriptor costs one separate prediction pass, exactly the old
        // fallback. The folded path applies whenever scoring already produces
        // predictions, which is every metric except the squared reuse case.
        let want_descriptor = cfg.qd_bins > 0 && !train.sample.is_multi();
        let (error, descriptor, cases, book) = if cfg.accepts_dimensions(&tree) {
            match fitted {
                Some(fit) if can_reuse_sse(cfg, train, &fit, hash) => {
                    let d = want_descriptor.then(|| qd_descriptor_of(&tree, train, cfg)); // #1084
                    (fit.sse / train.sample.len() as f64, d, None, None)
                }
                _ => fitness_scored(&tree, train, cfg, want_descriptor, lexicase::stores_cases(cfg)), // #27 #480 #1023 #1082
            }
        } else {
            (f64::INFINITY, None, None, None)
        };
        Ind {
            tree,
            error,
            complexity,
            descriptor,
            age: 0,
            inf_rows: None,
            edit: None,
            cases,
            book,
        }
    }

    /// #26: prepare an individual for a batched GPU score.
    ///
    /// Everything that depends on the CPU (simplification, complexity, the
    /// dimensional filter) happens here; only the fitness is left `NaN` for
    /// [`GpuSearch::score`](GpuSearch) to fill in. A candidate rejected by the
    /// dimensional filter keeps an infinite error, so the batching never
    /// resurrects it. NaN is the explicit "pending" marker used by the search.
    fn pending(tree: Node, cfg: &Config) -> Self {
        let tree = expr::simplify(&tree);
        let complexity = cfg.complexity_model.complexity(&tree);
        let error = if cfg.accepts_dimensions(&tree) {
            f64::NAN
        } else {
            f64::INFINITY
        };
        Ind {
            tree,
            error,
            complexity,
            // A GPU batch returns the error, not the prediction vector, so the
            // descriptor is filled by the archive's fallback path.
            descriptor: None,
            age: 0,
            inf_rows: None,
            edit: None,
            cases: None,
            book: None,
        }
    }

    fn reeval(&mut self, train: &EvalSample, cfg: &Config) {
        self.tree = expr::simplify(&self.tree);
        self.complexity = cfg.complexity_model.complexity(&self.tree);
        self.score_in_place(train, cfg);
    }

    fn score_in_place(&mut self, train: &EvalSample, cfg: &Config) {
        // #25: re-evaluation must not resurrect a rejected candidate.
        let want_descriptor = cfg.qd_bins > 0 && !train.sample.is_multi();
        let (error, descriptor, cases, book) = if cfg.accepts_dimensions(&self.tree) {
            fitness_scored(&self.tree, train, cfg, want_descriptor, lexicase::stores_cases(cfg)) // #27 #480 #1023 #1082
        } else {
            (f64::INFINITY, None, None, None)
        };
        self.set_scored(error, book);
        self.descriptor = descriptor;
        self.cases = cases;
    }

    /// #500: `reeval` for an individual with a non-finite error. A `+inf` error
    /// stays `+inf`, without a pass over every row, when the dimension filter
    /// rejects the tree or a leading slice of the rows already holds a
    /// non-finite prediction. Returns whether a full scoring pass ran.
    fn reeval_probing(&mut self, train: &EvalSample, cfg: &Config) -> bool {
        self.tree = expr::simplify(&self.tree);
        self.complexity = cfg.complexity_model.complexity(&self.tree);
        if self.error == f64::INFINITY
            && (!cfg.accepts_dimensions(&self.tree) || prefix_is_non_finite(&self.tree, train, cfg))
        {
            self.descriptor = None;
            return false;
        }
        self.score_in_place(train, cfg);
        true
    }

    /// #500: `reeval_probing` for a carried individual whose `+inf` the CPU
    /// already confirmed on these rows. The score is kept without a pass when
    /// simplification leaves the tree unchanged. Records the confirmation after
    /// any CPU probe or score.
    fn reeval_carried(&mut self, train: &EvalSample, cfg: &Config, rows: Option<u64>) -> bool {
        if rows.is_some() && self.inf_rows == rows && self.error == f64::INFINITY {
            let simplified = expr::simplify(&self.tree);
            if simplified == self.tree {
                self.complexity = cfg.complexity_model.complexity(&simplified);
                self.descriptor = None;
                return false;
            }
        }
        let scored = self.reeval_probing(train, cfg);
        self.confirm_inf(rows);
        scored
    }

    // #86: re-fit the constants on the current generation's fit rows *before*
    // scoring, so a carried individual follows the same `fit(S_g) -> score(S_g)`
    // path as an offspring. Re-scoring alone left it as `fit(S_{g-1}) ->
    // score(S_g)`: stale constants were compared against freshly fitted ones,
    // and the elite — the longest-lived individual — was never refitted at all.
    // The fit sample always equals the scoring sample in this path, so the
    // final-SSE reuse stays exact (see `fit_constants`).
    fn refit_and_reeval(
        &mut self,
        train: &EvalSample,
        fit_sample: &Sample,
        cfg: &Config,
        counts: Option<&FitAcceptCounts>,
    ) {
        let mut tree = expr::simplify(&self.tree);
        let before = pre_fit_tree(cfg, &tree); // #1078
        let fitted = if cfg.fit_iters > 0 && !train.sample.is_multi() {
            // One warm-started LM iteration is enough to move constants that
            // were already fitted to a different subset; a cold full fit here
            // would double the generation's fit cost and erase the 750/1500
            // win. Offspring below keep the full `cfg.fit_iters` budget.
            fit_constants_with_iters(&mut tree, cfg, fit_sample, train.sample, 1)
        } else {
            None
        };
        let age = self.age;
        let ind = Ind::evaluated_fitted(tree, fitted, train, cfg); // #25 #87
        *self = gate_fit(None, counts, FitPath::Carried, before, ind, train, cfg); // #1078
        self.age = age;
    }

    fn to_checkpoint(&self) -> Individual {
        Individual {
            tree: self.tree.clone(),
            error: self.error,
            complexity: self.complexity,
            age: self.age,
            book: self.book,
        }
    }

    fn from_checkpoint(ind: Individual) -> Self {
        Ind {
            tree: ind.tree,
            error: ind.error,
            complexity: ind.complexity,
            // A checkpoint stores the tree and score, not the descriptor. A CPU
            // resume re-scores the population, which recomputes it through the
            // scoring pass; otherwise the QD archive (saved under --qd-policy,
            // #1166) takes it from its descriptor cache or one evaluation.
            descriptor: None,
            age: ind.age,
            inf_rows: None,
            edit: None,
            cases: None,
            // #1082: stored under a book fitness.
            book: ind.book.filter(|_| ind.error.is_finite()),
        }
    }
}

/// #26: the optional batched evaluator used by the search loop.
///
/// The dataset is uploaded once per run (the full training sample), and one
/// [`Population`](crate::gpu::Population) is scored per generation in a single
/// kernel launch. Constants are still fitted on the CPU *before* the batch: the
/// GPU only supplies the fitness that selection consumes.
///
/// The kernel accumulates one objective per row (`f32` per row, `f64`
/// accumulator) and returns the sum; the search divides it by `Σw` (or the row
/// count) so it sees the configured metric's mean. Native objectives are
/// squared, log_squashed (#229), absolute (#222), and the label-aware
/// classification family log_loss/Brier/hinge/hinge_ordinary/hinge_squared
/// (#289); every other metric keeps the CPU evaluator with a named reason
/// (#236). The value is only used to guide the search: the archive and every
/// reported number are rebuilt on the full training sample with the CPU `f64`
/// evaluator.
#[cfg(feature = "cuda")]
struct GpuSearch {
    /// #1080: the device book check of the run. Declared before `ev`: it
    /// frees device memory of the context of `ev`, so it must drop first.
    device_check: DeviceCheckState,
    ev: crate::gpu::GpuEvaluator,
    /// #265: the fixed fit subsample, its own device context (f32 rows, f64
    /// twin, weights) and the row hash. `None` fits on the rows of `ev`.
    fit_sub: Option<FitSubsample>,
    /// #122: the fixed-capacity, double-buffered postfix arena. It is allocated
    /// once (grown only if a later batch is larger) and reused every generation,
    /// so a generation never calls `cudaMalloc` for its programs.
    pool: Option<crate::genome::GenomePool>,
    /// #131: per-generation opcode/fallback counts.
    stats: BTreeMap<usize, GpuGenStats>,
    /// #733: workers of the CPU fallback fit; the pool is sized with it.
    fallback_workers: usize,
    /// #500: rows version of the sample the next `score` call scores on, set
    /// by the caller; a CPU-confirmed `+inf` is recorded against it.
    rows_version: u64,
    /// #895: column pieces for the flat bound, built once per rows version.
    check_pieces: Option<(CheckPiecesKey, crate::flat_bound::ColumnPieces)>,
    /// #121: persistent bounded CPU pool for unsupported programs.
    fallback: Option<FallbackPool>,
    /// #169: batched GPU-fit outcomes for this run.
    fit_attempts: usize,
    fit_gpu: usize,
    fit_fallback: usize,
    /// #169: pending offspring screened before the fit batch (admission).
    fit_screened: usize,
    /// #1142: the pre-fit clones of the admitted slots, kept only after a
    /// failed re-score so the loss path can gate the CPU fit against them.
    prefit: Vec<((usize, usize), Ind)>,
    /// #448: candidates with constants admitted without a screening score (wide admission).
    fit_admitted_wide: usize,
    /// #169: CPU fallback counts labelled by cause.
    fit_fallback_by_cause: BTreeMap<String, usize>,
    /// #265: fallbacks whose CPU refit lowered the exact error, by cause.
    fit_fallback_improved_by_cause: BTreeMap<String, usize>,
    /// #1042: routed fallbacks whose device answer beat the CPU refit, by cause.
    fit_fallback_device_kept_by_cause: BTreeMap<String, usize>,
    /// #286: finite device answers grouped by label (`rank_deficient`,
    /// `recovered`, `no_improvement`, `start_unusable`,
    /// `recovered_skipped`). None of these is a CPU fallback.
    fit_status_by_label: BTreeMap<String, usize>,
    /// #982: constants removed by the fold before the fit, and the candidates
    /// whose tree the fold changed.
    fit_fold_count: usize,
    fit_folded: usize,
    /// #988: fallback refits skipped because the exact start loss was non-finite, by cause.
    fit_fallback_skipped_by_cause: BTreeMap<String, usize>,
    /// #169: wall time spent in the batched fit kernels, milliseconds.
    fit_ms: f64,
    /// #496: the polish-phase part of `fit_ms`, apportioned by cycle ratio.
    fit_polish_ms: f64,
    /// #601: device fit launches, candidates they carried, longest launch (ms).
    fit_calls: usize,
    fit_call_candidates: usize,
    fit_call_ms_max: f64,
    /// #169: wall time spent in the fit stage windows (kernel, launch, write-back,
    /// join wait for CPU fallbacks), milliseconds.
    fit_host_ms: f64,
    /// #284/#255: summed pool seconds of CPU fallback fits (overlap plus join wait), milliseconds.
    /// It can exceed `fit_host_ms`; only the join wait lies inside it.
    fit_fallback_ms: f64,
    fit_gate_ms: f64,
    /// #600: main-thread milliseconds of the overlap drain spent in scoring and
    /// in the fit stage. The fit part is a subset of `fit_host_ms`.
    drain_eval_ms: f64,
    drain_fit_ms: f64,
    /// #255: candidates left at their finite device constants because the
    /// per-generation fallback bound was reached.
    fit_fallback_bounded: usize,
    /// #255: largest number of scoped workers the fallback batch used.
    fit_fallback_workers: usize,
    /// #284: run clock for device intervals.
    ledger_origin: std::time::Instant,
    /// #284: device intervals and fit sub-ledger. The search adds the exclusive
    /// main-thread stages; this ledger owns what only the evaluator/fitter sees.
    ledger: crate::gpu_stats::RunLedger,
    /// #857: when set, the evaluate calls keep their device `+inf` slots in
    /// `deferred_check` instead of checking them, so `score` can run the check
    /// beside the fit kernel.
    defer_check: bool,
    deferred_check: Option<(Vec<(usize, usize)>, Vec<(usize, usize)>)>,
    /// #958: the exact CPU fallback fits run on the pool beside the device
    /// work; `false` keeps the serial arm after the device batch (#936).
    tail_overlap: bool,
    /// #1075: ordered device calls of the synchronous fit (`0` is one call),
    /// and the fallbacks whose exact fit started from a released answer.
    release_waves: usize,
    fit_tail_early: usize,
    /// #230: true only when the CUDA evaluator scores this run's metric
    /// itself through the objective kernel. False for an exact order/rank run,
    /// which is scored through [`crate::gpu::GpuEvaluator::score_stat_batch`]
    /// instead (#288), and for a fit-only arm (log-loss fit, rank polish on a
    /// small sample), which the CPU scores; either way the population is never
    /// ranked by a proxy.
    native_metric: bool,
    /// #288: the exact order-statistic/rank statistic this run is scored on,
    /// or `None` when the run uses the objective kernel (`native_metric`) or
    /// is fit-only. The #287 dispatch table names it.
    native_stat: Option<crate::metrics::ScoreStat>,
    /// #287: the exact native statistic the objective kernel computes. `None`
    /// for a fit-only arm and for an order/rank run. `score_pool` uses this,
    /// never the fit objective, so a `correlation` run cannot be ranked by SSE.
    score: Option<crate::metrics::ScoreObjective>,
    /// #1082: time blocks of the uploaded long/flat book; 0 without one.
    pnl_blocks: usize,
    /// #290: true once at least one batch actually ran on the device. The
    /// route planner can keep a tiny batch on the CPU even in a GPU run, so the
    /// backend claim must come from what ran, not from the capability flag.
    device_eval_used: bool,
    /// #290: true once at least one fit batch actually ran on the device.
    device_fit_used: bool,
    /// #293: the device memory plan this evaluator was built under.
    memory_plan: Option<crate::memory::DevicePlan>,
    /// #293: the tile stream of a tiled run, `None` when the rows are resident.
    tile_stream: Option<TileStream>,
}

/// #293: what one scored batch streams to the device in a tiled run.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct TileStream {
    tile_bytes: u64,
    tiles: u64,
    /// Candidates per wave.
    wave: usize,
}

/// Column-major `f64` copy of the feature rows, `cols[var * rows + row]`.
#[cfg(feature = "cuda")]
fn column_major(sample: &Sample, n_vars: usize) -> Vec<f64> {
    let n = sample.len();
    let mut cols = vec![0.0f64; n * n_vars];
    for (r, row) in sample.x.iter().enumerate() {
        for (v, &x) in row.iter().enumerate().take(n_vars) {
            cols[v * n + r] = x;
        }
    }
    cols
}

/// A fixed fit subsample resident on the device next to the full-row scorer.
#[cfg(feature = "cuda")]
struct FitSubsample {
    /// The subsample rows, for the exact checks and CPU fallbacks that must
    /// see the rows the device fitted.
    sample: Sample,
    /// Its own context: f32 rows, the f64 twin and the weights of these rows.
    ev: crate::gpu::GpuEvaluator,
    /// FNV-1a of the ascending row indices; `None` when the context holds every
    /// row of a fit view (#971).
    hash: Option<u64>,
}

#[cfg(feature = "cuda")]
impl FitSubsample {
    /// `rows` index `train`; empty takes every row of `train`.
    fn new(
        train: &Sample,
        rows: &[usize],
        n_vars: usize,
        loss: crate::fit::DeviceLoss,
        logistic_fit: bool,
        budget: Option<u64>,
        run_start: std::time::Instant,
    ) -> Result<Self, String> {
        let sample = if rows.is_empty() { train.clone() } else { subset_sample(train, rows) };
        let n = sample.len();
        let cols64 = column_major(&sample, n_vars);
        let cols32: Vec<f32> = cols64.iter().map(|&v| v as f32).collect();
        let y32: Vec<f32> = sample.y.iter().map(|&v| v as f32).collect();
        let Some(mut ev) =
            crate::gpu::GpuEvaluator::with_budget(&cols32, n, n_vars, &y32, budget)
        else {
            return Err(device_refusal("the fit subsample rows"));
        };
        ev.set_run_start(run_start);
        ev.set_loss(loss);
        if logistic_fit || loss == crate::fit::DeviceLoss::Logistic {
            let sign = crate::fit::classification_signs_weighted(&sample.y, &sample.w);
            if !ev.set_fit_sign(&sign) {
                return Err(device_refusal("the fit subsample label sign"));
            }
        }
        if !ev.set_fit_data(&cols64, &sample.y, &sample.w) {
            return Err(device_refusal("the f64 fit subsample"));
        }
        Ok(FitSubsample {
            sample,
            ev,
            hash: (!rows.is_empty()).then(|| subsample_hash(rows)),
        })
    }
}

#[cfg(feature = "cuda")]
impl GpuSearch {
    /// #293: host-to-device bytes one batch of `candidates` streams in a tiled
    /// run. Every wave sweeps all tiles, twice for the correlation family.
    fn streamed_bytes(&self, candidates: usize) -> u64 {
        let Some(t) = self.tile_stream else {
            return 0;
        };
        let passes = match self.score {
            Some(
                crate::metrics::ScoreObjective::Correlation
                | crate::metrics::ScoreObjective::CorrelationSigned,
            ) => 2,
            _ => 1,
        };
        let waves = candidates.div_ceil(t.wave).max(1) as u64;
        waves * passes * t.tiles * t.tile_bytes
    }

    fn new(
        train: &Sample,
        fit_data: bool,
        loss: crate::fit::DeviceLoss,
        native_metric: bool,
        // #288: the exact order-statistic/rank statistic this run is scored on.
        native_stat: Option<crate::metrics::ScoreStat>,
        score: Option<crate::metrics::ScoreObjective>,
        // #234/#289: the device fit or classification score needs the label
        // sign for a log-loss run.
        logistic_fit: bool,
        // #284: the run clock every device interval is placed on.
        run_start: std::time::Instant,
        // #293: the device plan: its budget is the ceiling on the live device
        // allocations, and a tiled plan streams the rows instead of holding them.
        // #265: the fixed rows the device fit runs on (ascending row indices of
        // `fit_view`, else of the training sample), or empty to fit on every row.
        fit_rows: &[usize],
        // #971: the rows with a fit label when the training sample also holds
        // book rows without one. The device fits them in their own context.
        fit_view: Option<&Sample>,
        plan: Option<&crate::memory::DevicePlan>,
        // #481: the long/flat book `ScoreObjective::LongPnl` reads.
        pnl_book: Option<&crate::trading::FitnessBook>,
        // #733: size of the CPU fallback pool.
        fallback_threads: usize,
    ) -> Result<Self, String> {
        let budget = plan.map(|p| p.budget);
        let tiled = plan.filter(|p| p.mode == crate::memory::Residency::Tiled);
        // A test/diagnostic switch: `RCSR_GPU=0` makes a CUDA build behave as
        // if no device were present, so the fallback path can be exercised on
        // a machine that has one.
        if matches!(
            std::env::var("RCSR_GPU").as_deref(),
            Ok("0") | Ok("false") | Ok("off") | Ok("no")
        ) {
            return Err("RCSR_GPU=0 (device use disabled)".to_string());
        }
        let n_rows = train.len();
        let n_vars = train.x.first().map(|r| r.len()).unwrap_or(0);
        if n_rows == 0 || n_vars == 0 {
            return Err("empty training sample".to_string());
        }
        // The kernel wants column-major f32; the sample is row-major f64.
        let mut cols = vec![0.0f32; n_rows * n_vars];
        for (r, row) in train.x.iter().enumerate() {
            for (v, &x) in row.iter().enumerate().take(n_vars) {
                cols[v * n_rows + r] = x as f32;
            }
        }
        let y: Vec<f32> = train.y.iter().map(|&v| v as f32).collect();
        let created = match tiled {
            Some(p) => {
                if fit_data {
                    return Err("device_memory: tiled residency has no device fit or exact statistic scorer".to_string());
                }
                if score == Some(crate::metrics::ScoreObjective::Slope) {
                    return Err("device_memory: tiled residency refuses slope scoring: row r - 1 of a tile's first row is not resident".to_string());
                }
                if score == Some(crate::metrics::ScoreObjective::LongPnl) {
                    return Err(crate::gpu::LONG_PNL_TILED.to_string());
                }
                crate::gpu::GpuEvaluator::new_tiled(
                    cols,
                    n_rows,
                    n_vars,
                    &y,
                    p.tile_rows,
                    budget,
                    Some(p.partials_cap_bytes()),
                )
            }
            None => crate::gpu::GpuEvaluator::with_budget(&cols, n_rows, n_vars, &y, budget),
        };
        match created {
            Some(mut ev) => {
                // #284: one clock for evaluator and fit intervals.
                ev.set_run_start(run_start);
                // #229: the legacy evaluator accumulates the fit objective the
                // run ranks on; `gpu_blocker` has already refused any metric
                // without a native kernel objective.
                ev.set_loss(loss);
                // #481: the book is the first allocation after the rows, once
                // per run.
                let long_pnl = score == Some(crate::metrics::ScoreObjective::LongPnl);
                let pnl_blocks = if long_pnl { pnl_book.map_or(0, |b| b.blocks()) } else { 0 };
                if long_pnl {
                    let Some(book) = pnl_book else {
                        return Err("the long_pnl fitness book was not rebuilt".to_string());
                    };
                    ev.set_pnl_book(book)?;
                    // #1082: the book totals of every long_pnl batch give the signatures.
                    ev.keep_pnl_totals(true);
                }
                // #289: a classification score uploads its label sign once per
                // sample, whether or not the device also fits constants. The
                // fit-only log-loss arm needs the same vector for the fit
                // kernel, so it is uploaded once and shared.
                if (score.is_some() && !long_pnl) || logistic_fit {
                    let sign =
                        crate::fit::classification_signs_weighted(&train.y, &train.w);
                    if !ev.set_fit_sign(&sign) {
                        return Err(device_refusal("the classification label sign"));
                    }
                }
                // #169: the batched fit's final polish runs on the exact f64
                // rows, so its constants are not limited by the f32 evaluator
                // copy. Only the GPU-fit arm pays this second resident copy.
                //
                // With a fit subsample or a fit view the twin lives in a second
                // context that holds only those rows; this context keeps a full
                // twin just for the exact order/rank scorer.
                let sub = fit_data
                    && (fit_view.is_some() || (!fit_rows.is_empty() && fit_rows.len() < n_rows));
                if fit_data && (!sub || native_stat.is_some()) {
                    let cols64 = column_major(train, n_vars);
                    if !ev.set_fit_data(&cols64, &train.y, &train.w) {
                        return Err(device_refusal("the f64 fit rows"));
                    }
                } else if !train.w.is_empty() {
                    // #289: a weighted run whose fit stays on the CPU still
                    // needs the per-row weights for the native score.
                    if !ev.set_score_weights(&train.w) {
                        return Err(device_refusal("the row weights"));
                    }
                }
                // #508: a panel's slope pairs skip the group boundaries; the
                // device reads them as a per-row mask.
                let mask = slope_pair_mask(train).unwrap_or(SlopePairMask { bits: Vec::new(), pairs: 0 });
                if !ev.set_slope_pairs(&mask.bits, mask.pairs) {
                    return Err(device_refusal("the slope pair mask"));
                }
                let fit_sub = if sub {
                    Some(FitSubsample::new(
                        fit_view.unwrap_or(train), fit_rows, n_vars, loss, logistic_fit, budget, run_start,
                    )?)
                } else {
                    None
                };
                Ok(GpuSearch {
                    device_check: DeviceCheckState::Unset,
                    ev,
                    fit_sub,
                    pool: None,
                    stats: BTreeMap::new(),
                    rows_version: 0,
                    check_pieces: None,
                    fallback: Some(FallbackPool::new(
                        fallback_workers(fallback_threads),
                        FALLBACK_QUEUE_CHUNKS,
                    )),
                    fallback_workers: fallback_workers(fallback_threads),
                    fit_attempts: 0,
                    fit_gpu: 0,
                    fit_fallback: 0,
                    fit_screened: 0,
                    prefit: Vec::new(),
                    fit_admitted_wide: 0,
                    fit_fallback_by_cause: BTreeMap::new(),
                    fit_fallback_improved_by_cause: BTreeMap::new(),
                    fit_fallback_device_kept_by_cause: BTreeMap::new(),
                    fit_status_by_label: BTreeMap::new(),
                    fit_fold_count: 0,
                    fit_fallback_skipped_by_cause: BTreeMap::new(),
                    fit_folded: 0,
                    fit_ms: 0.0,
                    fit_polish_ms: 0.0,
                    fit_calls: 0,
                    fit_call_candidates: 0,
                    fit_call_ms_max: 0.0,
                    fit_host_ms: 0.0,
                    fit_fallback_ms: 0.0,
                    fit_gate_ms: 0.0,
                    drain_eval_ms: 0.0,
                    drain_fit_ms: 0.0,
                    fit_fallback_bounded: 0,
                    fit_fallback_workers: 0,
                    ledger_origin: run_start,
                    ledger: crate::gpu_stats::RunLedger::new(),
                    defer_check: false,
                    deferred_check: None,
                    tail_overlap: true,
                    release_waves: 0,
                    fit_tail_early: 0,
                    native_metric,
                    native_stat,
                    score,
                    pnl_blocks,
                    device_eval_used: false,
                    device_fit_used: false,
                    memory_plan: None,
                    tile_stream: tiled.map(|p| TileStream {
                        tile_bytes: p.tile_rows as u64 * n_vars as u64 * 4,
                        tiles: n_rows.div_ceil(p.tile_rows.max(1)) as u64,
                        wave: p.wave_candidates.max(1),
                    }),
                })
            }
            None => Err(match crate::gpu::last_alloc_failure() {
                Some(bytes) => format!(
                    "device_memory: the device refused an allocation of {} bytes{} for the resident rows ({})",
                    bytes,
                    alloc_tag_note(),
                    crate::memory::human(bytes)
                ),
                None => format!(
                    "no usable CUDA device ({})",
                    crate::gpu::GpuEvaluator::device_name()
                ),
            }),
        }
    }

    /// #288: whether the run's fitness comes from this evaluator, so the
    /// backend may report `gpu`. True for both scoring shapes: the objective
    /// kernel (`native_metric`) and the exact order/rank batch scorer.
    fn claims_device(&self) -> bool {
        self.native_metric || self.native_stat.is_some()
    }

    /// #284: current position on the run clock, for device intervals.
    fn ledger_offset_s(&self) -> f64 {
        self.ledger_origin.elapsed().as_secs_f64()
    }

    /// #169: move the constants of the **admitted** pending candidates with
    /// the batched GPU Levenberg–Marquardt kernel.
    ///
    /// The caller screens every unfitted offspring on the GPU with its seed
    /// constants and promotes only the best fraction of each island, so a
    /// generation no longer pays a fitted LM attempt for candidates that lose
    /// the screening round. A candidate is offered to the kernel only when its
    /// tree has an analytic GPU derivative, at most
    /// [`crate::fit::GPU_FIT_MAX_CONSTANTS`] constants, at most
    /// [`crate::fit::GPU_FIT_MAX_NODES`] nodes, and at least `32p` rows.
    /// Everything else — and every result the kernel marks ill-conditioned or
    /// non-finite — is refit by the exact CPU f64 arm, seeded with whatever
    /// constants the kernel produced. Each CPU fallback is labelled by cause
    /// (`unsupported_plan`, `too_few_rows`, `too_many_constants`,
    /// `ill_conditioned`, `non_finite`, `launch`).
    fn fit_pending(
        &mut self,
        islands: &mut [Vec<Ind>],
        admitted: &[(usize, usize)],
        train: &Sample,
        cfg: &Config,
        generation: usize,
        dispatcher: &mut crate::dispatch::Dispatcher,
    ) {
        let (fit_sample, mut fit_ev, fit_hash) = match self.fit_sub.take() {
            Some(FitSubsample { sample, ev, hash }) => (Some(sample), Some(ev), hash),
            None => (None, None, None),
        };
        // Everything that judges or refits a device proposal sees the rows the
        // device fitted; the caller re-scores on every row afterwards.
        let fit_train: &Sample = fit_sample.as_ref().unwrap_or(train);
        // #1091: the fit route decides the arm, the triage, the cap and the tail.
        // Its refit prefix is the admission order only for a sorted `admitted`.
        debug_assert!(admitted.windows(2).all(|w| w[0] < w[1]), "admitted is sorted by (island, slot)");
        let settings = FitSettings::of(cfg);
        let arm = DeviceArm::for_metric(cfg.metric, fit_train.len(), cfg.fit_iters);
        let single_class = fit_route::single_class(cfg.metric, fit_train);
        let mut route = FitRoute::new(settings, self.tail_overlap).with_rotation(Rotation::of(cfg.seed, generation, islands.len()));
        let mut planned: Vec<(usize, usize, crate::fit::GpuFitPlan)> = Vec::new();
        for &(i, j) in admitted {
            route.fold(&mut islands[i][j].tree);
            if let Some(plan) = route.admit(i, j, &islands[i][j].tree, arm, single_class) {
                planned.push((i, j, plan));
            }
        }
        // #453: the device runs the admitted candidates as one batch, so the
        // cost model plans the batch once, not each candidate alone.
        let batch = route.plan_batch(dispatcher, fit_train.len(), planned, islands);
        self.fit_attempts += admitted.len();
        let stats = self.stats.entry(generation).or_default();
        stats.generation = generation;
        stats.fit_attempts += admitted.len();
        // #958: the exact CPU fits run on the fallback pool while the device
        // works: the plan rejects before the launch, the device fallbacks as
        // soon as the batch is read.
        let mut pending = PendingTail::default();
        route.submit_early(&mut self.pool_fits(&mut pending, fit_train, &settings));
        let jobs: Vec<((usize, usize), crate::fit::GpuFitPlan)> =
            batch.jobs.into_iter().map(|(i, j, plan)| ((i, j), plan)).collect();
        if !jobs.is_empty() {
            let arm = arm.expect("a planned candidate has a device arm");
            let fit_device_start = self.ledger_offset_s();
            // The fit subsample has its own context; without one the fit runs
            // on the scoring context's rows.
            let dev = match fit_ev.as_mut() {
                Some(ev) => ev,
                None => &mut self.ev,
            };
            // #1075: the device answers may reach the route in waves, so the
            // pool starts the exact fits of released fallbacks under the launch.
            let pool = self.fallback.as_ref().expect("a GPU search owns its fallback pool");
            let mut exact = PoolFits::new(pool, &mut pending, fit_train, &settings, self.fallback_workers);
            let step =
                route.fit_on_device_released(dev, arm, &jobs, islands, fit_train, cfg.threads, &mut exact, self.release_waves);
            self.fit_tail_early += step.early;
            self.book_fit_kernel(&step, fit_device_start);
            if step.ok {
                // #290: a successful batch is what makes this run device-used.
                self.device_fit_used = true;
            }
            if let Some(gate_seconds) = step.gate_seconds {
                self.fit_gate_ms += gate_seconds * 1000.0;
                self.stats.entry(generation).or_default().fit_gate_seconds += gate_seconds;
            }
            // #290: attribute the measured batch time to the one planned batch
            // decision (#453).
            if let Some(decision) = batch.decision {
                dispatcher.record(decision, step.ms.max(0.0) as f64 / 1000.0, jobs.len(), batch.bytes);
            }
        }
        route.submit_early(&mut self.pool_fits(&mut pending, fit_train, &settings));
        // #255: the refit prefix in the route's key order, written back by slot.
        let done = route.finish(&mut self.pool_fits(&mut pending, fit_train, &settings));
        for s in done.settled {
            islands[s.island][s.slot].tree = s.tree;
        }
        self.book_fallback_seconds(generation, done.overlap_s, done.wait_s, done.workers);
        self.absorb_fit_counts(generation, done.counts);
        if let (Some(sample), Some(ev)) = (fit_sample, fit_ev) {
            self.fit_sub = Some(FitSubsample {
                sample,
                ev,
                hash: fit_hash,
            });
        }
        for &(i, j) in admitted {
            refresh_after_fit(&mut islands[i][j], cfg);
        }
    }

    /// #1091: the fallback pool as the fit route's exact CPU adapter.
    fn pool_fits<'a>(&'a self, pending: &'a mut PendingTail, rows: &'a Sample, settings: &FitSettings) -> PoolFits<'a> {
        let pool = self.fallback.as_ref().expect("a GPU search owns its fallback pool");
        PoolFits::new(pool, pending, rows, settings, self.fallback_workers)
    }

    /// #284/#600: book the launches of one fit call. Each kernel is one device
    /// interval on the run clock; its duration is the raw event time, not the
    /// host envelope. Without event times the launches are placed back to back
    /// from `launch_start_s` (#1075).
    fn book_fit_kernel<K>(&mut self, step: &fit_route::DeviceStep<K>, launch_start_s: f64) {
        let mut host_s = launch_start_s;
        for launch in &step.launches {
            let ms = launch.ms;
            if ms > 0.0 {
                self.fit_ms += ms as f64;
                self.fit_polish_ms += launch.polish_ms;
                self.fit_calls += 1;
                self.fit_call_candidates += launch.candidates;
                self.fit_call_ms_max = self.fit_call_ms_max.max(ms as f64);
                match launch.span_start_s {
                    Some(start_s) => self.ledger.record_fit_kernel_event(0, start_s, ms as f64 / 1000.0),
                    None => self.ledger.record_fit_kernel_interval(0, host_s, ms as f64 / 1000.0),
                }
                host_s += ms as f64 / 1000.0;
            }
        }
    }

    /// #1091: add the counters of a fit route to the run and generation
    /// ledgers and to the process-wide `--fit-report` counts (#169, #265,
    /// #286, #255, #982, #988).
    fn absorb_fit_counts(&mut self, generation: usize, counts: RouteCounts) {
        self.fit_fold_count += counts.fold_removed;
        self.fit_folded += counts.folded;
        for (cause, n) in counts.fallback {
            let label = cause.label().to_string();
            self.fit_fallback += n;
            *self.fit_fallback_by_cause.entry(label.clone()).or_default() += n;
            let stats = self.stats.entry(generation).or_default();
            stats.fit_fallback += n;
            *stats.fit_fallback_by_cause.entry(label).or_default() += n;
            for _ in 0..n {
                crate::fit::note_gpu_fit(false);
            }
        }
        for (cause, n) in counts.improved {
            for _ in 0..n {
                count_improved(&mut self.fit_fallback_improved_by_cause, cause);
                count_improved(&mut self.stats.entry(generation).or_default().fit_fallback_improved_by_cause, cause);
            }
        }
        for (cause, n) in counts.device_kept {
            for _ in 0..n {
                count_improved(&mut self.fit_fallback_device_kept_by_cause, cause);
                count_improved(&mut self.stats.entry(generation).or_default().fit_fallback_device_kept_by_cause, cause);
            }
        }
        for (cause, n) in counts.skipped {
            *self.fit_fallback_skipped_by_cause.entry(cause.label().to_string()).or_default() += n;
        }
        if counts.device_fits > 0 {
            self.fit_gpu += counts.device_fits;
            self.stats.entry(generation).or_default().fit_gpu += counts.device_fits;
            for _ in 0..counts.device_fits {
                crate::fit::note_gpu_fit(true);
            }
        }
        for (label, n) in counts.labels {
            *self.fit_status_by_label.entry(label.to_string()).or_default() += n;
        }
        if counts.bounded > 0 {
            self.fit_fallback_bounded += counts.bounded;
            self.stats.entry(generation).or_default().fit_fallback_bounded += counts.bounded;
        }
    }

    /// #958: book the exact CPU fallback seconds of one fit stage: `overlap_s`
    /// ran beside other work, `wait_s` held the main thread.
    fn book_fallback_seconds(&mut self, generation: usize, overlap_s: f64, wait_s: f64, workers: usize) {
        let seconds = overlap_s + wait_s;
        self.fit_fallback_ms += seconds * 1000.0;
        self.fit_fallback_workers = self.fit_fallback_workers.max(workers);
        let stats = self.stats.entry(generation).or_default();
        stats.fit_fallback_seconds += seconds;
        stats.fit_fallback_workers = stats.fit_fallback_workers.max(workers);
        self.ledger.record_fit_tail(overlap_s, wait_s);
    }

    /// Score every pending (`error.is_nan()`) individual in every island in one
    /// batched call. Candidates the kernel cannot compile (an operator with no
    /// GPU opcode) are scored on the CPU instead, so they never lose fitness.
    ///
    /// Any CUDA failure returns `Err`; the caller switches the backend off and
    /// re-scores the whole batch on the CPU, so a failed batch can never leave
    /// a wrong number behind.
    fn score(
        &mut self,
        islands: &mut [Vec<Ind>],
        data: &EvalSample,
        cfg: &Config,
        generation: usize,
        dispatcher: &mut crate::dispatch::Dispatcher,
        counts: Option<&FitAcceptCounts>, // #1117
    ) -> Result<(), String> {
        let train = data.sample;
        if generation >= 2 && crate::gpu::injected_fault("batch") {
            return Err(format!("{}the generation batch", crate::gpu::INJECTED_REFUSAL));
        }
        let pending: Vec<(usize, usize)> = islands
            .iter()
            .enumerate()
            .flat_map(|(i, isl)| {
                isl.iter()
                    .enumerate()
                    .filter(|(_, ind)| ind.error.is_nan())
                    .map(move |(j, _)| (i, j))
            })
            .collect();
        if pending.is_empty() {
            return Ok(());
        }

        // #288: an exact order-statistic/rank run is scored by the batch
        // scorer over flattened plans, not by the objective (SSE/absolute/
        // log-squashed) kernel. Routing it through `eval_pool` would rank the
        // population by a proxy the metric is not defined on — the #236 bug.
        if defers_fit_to_gpu(cfg, true) {
            // #169 admission: screen every unfitted offspring with its seed
            // constants first, then fit only the best fraction of each island.
            // The non-promoted offspring keep this screening score, so the
            // generation evaluates every candidate once and only survivors a
            // second time after the fit.
            let wide = admits_all(cfg, train.len());
            // #1078: the gate compares the fit with the pre-fit score of every
            // candidate, so a wide run screens all of them as a narrow one does.
            let gate = cfg.fit_accept == FitAccept::Fitness;
            // #393: with wide admission every candidate with constants is
            // fitted and scored once after the fit, so only the constant-free
            // ones need the screening score.
            let screened: Vec<(usize, usize)> = if wide && !gate {
                pending
                    .iter()
                    .copied()
                    .filter(|&(i, j)| crate::fit::has_no_fit_constants(&islands[i][j].tree))
                    .collect()
            } else {
                pending.clone()
            };
            self.fit_screened += screened.len();
            self.stats.entry(generation).or_default().fit_screened += screened.len();
            let unscreened = pending.len() - screened.len();
            self.fit_admitted_wide += unscreened;
            self.stats.entry(generation).or_default().fit_admitted_wide += unscreened;
            // #857: with wide admission the fit reads no screening error, and
            // the screened and admitted slots are disjoint, so the CPU check of
            // the screened batch runs while the fit kernel runs. A narrow run
            // promotes by the checked screening errors and keeps the order.
            self.defer_check = wide && !gate;
            let screened_scored = if screened.is_empty() {
                Ok(())
            } else {
                self.evaluate_the_batch(islands, &screened, data, cfg, generation, dispatcher)
            };
            self.defer_check = false;
            screened_scored?;
            let deferred = self.deferred_check.take();
            let admitted = select_promoted(islands, &pending, wide);
            let begun = deferred.and_then(|(status2, floor)| {
                self.check_begin(islands, &status2, &floor, data, cfg, generation)
            });
            let before: Vec<Ind> = if gate {
                admitted.iter().map(|&(i, j)| islands[i][j].clone()).collect()
            } else {
                Vec::new()
            };
            let fit_start = std::time::Instant::now();
            self.fit_pending(islands, &admitted, train, cfg, generation, dispatcher);
            self.fit_host_ms += fit_start.elapsed().as_secs_f64() * 1000.0;
            if let Some(pending_check) = begun {
                self.check_end(islands, pending_check, generation);
            }
            let rescored = if generation >= 2 && crate::gpu::injected_fault("rescore") {
                Err(format!("{}the re-score after the fit", crate::gpu::INJECTED_REFUSAL))
            } else {
                // Re-score the survivors so selection sees their fitted constants.
                self.evaluate_the_batch(islands, &admitted, data, cfg, generation, dispatcher)
            };
            if let Err(e) = rescored {
                if gate {
                    self.prefit = admitted.iter().copied().zip(before).collect();
                }
                return Err(e);
            }
            // #1078: a slot keeps the fit only when it is not worse than its
            // pre-fit score; this covers the fold, the device fit and the CPU tail.
            for (&(i, j), unfitted) in admitted.iter().zip(before) {
                let fitted = islands[i][j].clone();
                let moved = expr::structural_hash(&unfitted.tree) != expr::structural_hash(&fitted.tree);
                let (ind, kept) = accept_fit(unfitted, fitted);
                islands[i][j] = ind;
                if let (Some(counts), true) = (counts, moved) {
                    counts.record(FitPath::Device, kept);
                }
            }
            return Ok(());
        }

        self.evaluate_the_batch(islands, &pending, data, cfg, generation, dispatcher)
    }

    /// #288: dispatch one batch to the scorer that can rank this run's metric.
    ///
    /// Both arms return the same value contract: the configured objective's
    /// mean/statistic, and `+inf` for a candidate with a non-finite prediction.
    /// A device decline is an `Err`, which turns the whole generation back to
    /// the exact CPU scorer rather than leaving a proxy or a missing value.
    fn evaluate_the_batch(
        &mut self,
        islands: &mut [Vec<Ind>],
        pending: &[(usize, usize)],
        data: &EvalSample,
        cfg: &Config,
        generation: usize,
        dispatcher: &mut crate::dispatch::Dispatcher,
    ) -> Result<(), String> {
        if self.native_stat.is_some() {
            self.evaluate_pending_stat(islands, pending, data, cfg, generation, dispatcher)
        } else {
            self.evaluate_pending(islands, pending, data, cfg, generation, dispatcher)
        }
    }

    /// #589: replace every device `+inf` of `slots` (status 2: the f32 program
    /// left the f32 range) by the exact CPU score, before promotion, the
    /// archive or migration read it. The f64 prefix probe settles a candidate
    /// that is non-finite there; the others get a full pass on the fallback
    /// pool.
    ///
    /// #640: `floor` lists the slots whose device `+inf` has status 0: the
    /// long/flat book found fewer entries than `--min-trades` in f32 positions.
    /// The CPU counts f64 positions, so the same check applies.
    fn check_device_nonfinite(
        &mut self,
        islands: &mut [Vec<Ind>],
        slots: &[(usize, usize)],
        floor: &[(usize, usize)],
        data: &EvalSample,
        cfg: &Config,
        generation: usize,
    ) {
        if let Some(pending) = self.check_begin(islands, slots, floor, data, cfg, generation) {
            self.check_end(islands, pending, generation);
        }
    }

    /// #857: the first half of [`Self::check_device_nonfinite`]. The prefix
    /// probe and the dimension and constant filters run here, and the slots
    /// that need a full f64 pass are submitted to the pool. The pool reads
    /// `data` and `cfg` through raw pointers, so the caller keeps both alive
    /// and in place until [`Self::check_end`] returns. `None` when no slot
    /// needs a pass.
    fn check_begin(
        &mut self,
        islands: &mut [Vec<Ind>],
        slots: &[(usize, usize)],
        floor: &[(usize, usize)],
        data: &EvalSample,
        cfg: &Config,
        generation: usize,
    ) -> Option<PendingCheck> {
        let train = data.sample;
        let (status2, slots) = (slots.len(), [slots, floor].concat());
        if slots.is_empty() {
            return None;
        }
        let rows = EvalSample { sample: train, cols: None };
        let prefix_start = std::time::Instant::now();
        let bound_rule = flat_bound_rule(train, cfg, self.pool_is_gradual());
        if bound_rule.is_some() {
            self.ensure_check_pieces(data);
        }
        let pieces = self.check_pieces.as_ref().map(|c| &c.1);
        let mut flat = 0usize;
        let mut bound = 0usize;
        let full: Vec<(usize, usize)> = slots
            .iter()
            .copied()
            .filter(|&(i, j)| {
                let tree = &islands[i][j].tree;
                if !cfg.accepts_dimensions(tree) {
                    return false;
                }
                if constant_is_floored(tree, train, cfg) {
                    flat += 1;
                    return false;
                }
                if let (Some(threshold), Some(pieces)) = (bound_rule, pieces) {
                    if crate::flat_bound::flat(tree, pieces, threshold) {
                        bound += 1;
                        return false;
                    }
                }
                nonfinite_prefix(tree, &rows, cfg) != Some(true)
            })
            .collect();
        // Every slot outside `full` is `+inf` on the CPU: rejected by the
        // dimension filter, a flat bare constant, flat by the interval bound
        // or non-finite in the probed prefix.
        for &(i, j) in &slots {
            islands[i][j].confirm_inf(Some(self.rows_version));
        }
        let stats = self.stats.entry(generation).or_default();
        stats.nonfinite += status2;
        stats.nonfinite_trade_floor += floor.len();
        stats.nonfinite_constant += flat;
        stats.nonfinite_bound += bound;
        stats.nonfinite_full += full.len();
        let mut check = crate::gpu_stats::EvalCheckLedger {
            prefix_s: prefix_start.elapsed().as_secs_f64(),
            slots: slots.len() as u64,
            trade_floor_slots: floor.len() as u64,
            bound_flat: bound as u64,
            full_passes: full.len() as u64,
            ..Default::default()
        };
        if full.is_empty() {
            self.ledger.record_eval_check(check);
            return None;
        }
        let device_start = std::time::Instant::now();
        let (full, device) = self.device_check_slots(islands, full, data, cfg, generation);
        check.device_s = device_start.elapsed().as_secs_f64();
        check.device_settled = device.len() as u64;
        let ticket = (!full.is_empty()).then(|| {
            let submit_start = std::time::Instant::now();
            let jobs: Vec<(usize, Node)> = full
                .iter()
                .map(|&(i, j)| (0, islands[i][j].tree.clone()))
                .collect();
            let ticket = self
                .fallback
                .as_ref()
                .expect("a GPU search owns its fallback pool")
                .submit_checked(jobs, data, cfg);
            check.pool_s = submit_start.elapsed().as_secs_f64();
            ticket
        });
        Some(PendingCheck { full, ticket, device, check })
    }

    /// #1080: settle on the device what it can of the slots that need a full
    /// pass; the rest stay in the returned list for the pool. A settled slot
    /// gets what the pool pass gives: `+inf` for a certainly non-finite row,
    /// else the CPU book priced from the exact planes (the device decisions
    /// with each undecided row resolved by `expr::eval`). A slot without a
    /// check program or with more undecided rows than the list holds stays in
    /// the list, and so does every slot of a run whose check is off. The check
    /// is decided once per run, at the first slot that reaches it; a refusal
    /// counts once in `nonfinite_device_refused`.
    fn device_check_slots(
        &mut self,
        islands: &[Vec<Ind>],
        full: Vec<(usize, usize)>,
        data: &EvalSample,
        cfg: &Config,
        generation: usize,
    ) -> (Vec<(usize, usize)>, Vec<DeviceSettled>) {
        use crate::flat_bound::rows::{SlotState, Thresholds, CHECK_SLOT_CAP};
        let Some(book) = cfg.fitness.book() else {
            return (full, Vec::new());
        };
        let train = data.sample;
        let key = (self.rows_version, train as *const Sample as usize, train.x.len());
        if matches!(self.device_check, DeviceCheckState::Unset) {
            let planned = self.memory_plan.as_ref().map_or(true, |p| p.check_route == crate::memory::StageRoute::Device);
            let fits = planned && self.tile_stream.is_none() && train.len() == self.ev.rows();
            let cols = data.cols.as_ref().filter(|c| !c.is_empty() && fits);
            self.device_check = DeviceCheckState::Off;
            if let Some(cols) = cols.filter(|_| device_check_rule(train, cfg, self.pool_is_gradual())) {
                // SAFETY: the check lives in `self.device_check`, which drops before `self.ev`.
                match unsafe { self.ev.device_check(cols, CHECK_WORD_CAP) } {
                    Ok(rows) => self.device_check = DeviceCheckState::On { key, rows },
                    Err(e) if cfg.gpu_notes => eprintln!("# gpu: the device book check is off: {e}"),
                    Err(_) => {}
                }
            }
            if matches!(self.device_check, DeviceCheckState::Off) {
                self.stats.entry(generation).or_default().nonfinite_device_refused += 1;
            }
        }
        let DeviceCheckState::On { key: uploaded, rows } = &mut self.device_check else {
            return (full, Vec::new());
        };
        let Some(t) = Thresholds::new(book.threshold(), book.band()).filter(|_| *uploaded == key) else {
            return (full, Vec::new());
        };
        let mut pool = Vec::new();
        let (mut slots, mut programs) = (Vec::new(), Vec::new());
        for &(i, j) in &full {
            match rows.compile(&islands[i][j].tree).filter(|p| p.len() <= CHECK_WORD_CAP) {
                Some(p) => {
                    slots.push((i, j));
                    programs.push(p);
                }
                None => pool.push((i, j)),
            }
        }
        let mut settled = Vec::new();
        let mut undecided = 0usize;
        let mut failed = None;
        let mut start = 0;
        while start < slots.len() {
            let (mut end, mut words) = (start, 0usize);
            while end < slots.len() && end - start < CHECK_SLOT_CAP && words + programs[end].len() <= CHECK_WORD_CAP {
                words += programs[end].len();
                end += 1;
            }
            let device = match rows.check_batch(&programs[start..end], t) {
                Ok(device) => device,
                Err(e) => {
                    failed = Some(e);
                    pool.extend_from_slice(&slots[start..]);
                    break;
                }
            };
            for (&(i, j), d) in slots[start..end].iter().zip(device) {
                let tree = &islands[i][j].tree;
                let s = rows.settle(d, t, |row| crate::expr::eval(tree, &train.x[row]));
                match s.state {
                    SlotState::Inf => settled.push(((i, j), f64::INFINITY, None)),
                    SlotState::Settled => match book.regret_shape_signed_planes(&s.enter, &s.stay) {
                        Some((error, _, sig)) => settled.push(((i, j), error, sig)),
                        None => pool.push((i, j)),
                    },
                    SlotState::Unsettled => {
                        undecided += 1;
                        pool.push((i, j));
                    }
                }
            }
            start = end;
        }
        let stats = self.stats.entry(generation).or_default();
        stats.nonfinite_device += settled.len();
        stats.nonfinite_device_undecided += undecided;
        if let Some(e) = failed {
            stats.nonfinite_device_refused += 1;
            if cfg.gpu_notes {
                eprintln!("# gpu: the device book check is off: {e}");
            }
            self.device_check = DeviceCheckState::Off;
        }
        (pool, settled)
    }

    /// #1082: the book signature of each of the `n` candidates of the last
    /// `long_pnl` batch; all `None` without a book or when the device kept no
    /// totals.
    fn kept_books(
        ev: &mut crate::gpu::GpuEvaluator,
        pnl_blocks: usize,
        score: Option<crate::metrics::ScoreObjective>,
        n: usize,
    ) -> Vec<Option<crate::trading::BookSig>> {
        let kept = (pnl_blocks > 0 && score == Some(crate::metrics::ScoreObjective::LongPnl))
            .then(|| ev.kept_pnl_signatures(n, pnl_blocks))
            .flatten();
        kept.unwrap_or_else(|| vec![None; n])
    }

    /// #895: the calling thread and every pool worker round subnormals as IEEE does.
    fn pool_is_gradual(&self) -> bool {
        let workers = self.fallback.as_ref().map_or(&[false][..], |p| &p.worker_gradual);
        crate::flat_bound::gate(crate::flat_bound::gradual_underflow(), workers)
    }

    /// #895: build the column pieces of `data` unless they are cached for this
    /// rows version. The key also names the sample, so a different table never
    /// reads another table's pieces.
    fn ensure_check_pieces(&mut self, data: &EvalSample) {
        let key = (self.rows_version, data.sample as *const Sample as usize, data.sample.x.len());
        if self.check_pieces.as_ref().is_some_and(|c| c.0 == key) {
            return;
        }
        let pieces = match &data.cols {
            Some(cols) => crate::flat_bound::ColumnPieces::from_columns(cols),
            None => crate::flat_bound::ColumnPieces::from_rows(&data.sample.x),
        };
        self.check_pieces = Some((key, pieces));
    }

    /// #857: the second half: wait for the submitted passes and write their
    /// scores. `pool_s` counts the host time spent submitting and waiting, not
    /// the time the passes ran beside other work.
    fn check_end(&mut self, islands: &mut [Vec<Ind>], pending: PendingCheck, generation: usize) {
        let PendingCheck { full, ticket, device, mut check } = pending;
        let stats = self.stats.entry(generation).or_default();
        for ((i, j), e, book) in device {
            stats.nonfinite_cpu_finite += e.is_finite() as usize;
            check.finite += e.is_finite() as u64;
            islands[i][j].set_scored(e, book);
            islands[i][j].confirm_inf(Some(self.rows_version));
        }
        if let Some(ticket) = ticket {
            let wait_start = std::time::Instant::now();
            let (errors, books, seconds, work) = self
                .fallback
                .as_ref()
                .expect("a GPU search owns its fallback pool")
                .finish_signed(ticket);
            check.pool_s += wait_start.elapsed().as_secs_f64();
            check.early_rows = work.early_rows;
            let stats = self.stats.entry(generation).or_default();
            stats.nonfinite_early += work.early as usize;
            stats.nonfinite_no_book += work.no_book as usize;
            for ((&(i, j), e), book) in full.iter().zip(errors).zip(books) {
                stats.nonfinite_cpu_finite += e.is_finite() as usize;
                check.finite += e.is_finite() as u64;
                islands[i][j].set_scored(e, book);
                islands[i][j].confirm_inf(Some(self.rows_version));
            }
            stats.nonfinite_seconds += seconds;
            self.ledger.record_eval_fallback(full.len() as u64, seconds);
        }
        self.ledger.record_eval_check(check);
    }

    /// #288: score one explicit set of pending candidates through the exact
    /// order-statistic/rank batch entry point.
    ///
    /// Each candidate is flattened to a [`crate::fit::GpuFitPlan`] with its
    /// current constants. A tree the flattening cannot represent is scored by
    /// the bounded CPU pool, so it never loses fitness; its cause is the same
    /// conservative `unsupported_plan` family the fit arm uses. The GPU and
    /// the CPU fallback overlap exactly as in [`Self::evaluate_pending`].
    fn evaluate_pending_stat(
        &mut self,
        islands: &mut [Vec<Ind>],
        pending: &[(usize, usize)],
        data: &EvalSample,
        cfg: &Config,
        generation: usize,
        dispatcher: &mut crate::dispatch::Dispatcher,
    ) -> Result<(), String> {
        let train = data.sample;
        let stage_start = std::time::Instant::now();
        let nodes = pending
            .iter()
            .map(|&(i, j)| islands[i][j].complexity.max(1.0))
            .fold(1.0f64, f64::max) as usize;
        let eval_workload = crate::dispatch::Workload::eval(pending.len(), train.len(), nodes);
        let eval_decision = dispatcher.plan(crate::dispatch::Stage::Eval, &eval_workload);
        let force_cpu = eval_decision.route == crate::dispatch::Route::Cpu;
        let stat = self
            .native_stat
            .expect("evaluate_pending_stat is only called for a native score stat");
        let mut plans: Vec<crate::fit::GpuFitPlan> = Vec::with_capacity(pending.len());
        let mut slots: Vec<(usize, usize)> = Vec::with_capacity(pending.len());
        let mut on_cpu: Vec<(usize, usize)> = Vec::new();
        let stats = self.stats.entry(generation).or_default();
        stats.generation = generation;
        for &(i, j) in pending {
            if force_cpu {
                on_cpu.push((i, j));
                continue;
            }
            match crate::fit::gpu_fit_plan_reason(&islands[i][j].tree, cfg.fit_thresholds) {
                Ok(plan) => {
                    plans.push(plan);
                    slots.push((i, j));
                }
                Err(_) => on_cpu.push((i, j)),
            }
        }
        stats.programs += plans.len();
        stats.native += plans.len();
        stats.fallbacks += on_cpu.len();
        stats.unsupported_programs += on_cpu.len();
        stats.fallback_workers = self
            .fallback
            .as_ref()
            .expect("a GPU search owns its fallback pool")
            .workers();

        let cpu_view = if on_cpu.is_empty() { None } else { Some(data) };
        let ticket = cpu_view.map(|view| {
            let jobs: Vec<(usize, Node)> = on_cpu
                .iter()
                .map(|&(i, j)| (0, islands[i][j].tree.clone()))
                .collect();
            self.fallback
                .as_ref()
                .expect("a GPU search owns its fallback pool")
                .submit(jobs, view, cfg)
        });

        let mut nonfinite: Vec<(usize, usize)> = Vec::new();
        let mut gpu_error: Option<String> = None;
        if !plans.is_empty() {
            let refs: Vec<&crate::fit::GpuFitPlan> = plans.iter().collect();
            let constants: Vec<Vec<f64>> = refs.iter().map(|p| p.c0.clone()).collect();
            match self.ev.score_stat_batch(&refs, &constants, stat) {
                Some(values) if values.len() == refs.len() => {
                    for (&(i, j), value) in slots.iter().zip(values) {
                        if value.is_none() {
                            nonfinite.push((i, j));
                        }
                        islands[i][j].set_error(value.unwrap_or(f64::INFINITY));
                    }
                    self.device_eval_used = true;
                }
                _ => {
                    gpu_error = Some(format!(
                        "CUDA {} batch scoring failed",
                        stat.name()
                    ));
                }
            }
        }
        if let Some(ticket) = ticket {
            let (errors, seconds) = self
                .fallback
                .as_ref()
                .expect("a GPU search owns its fallback pool")
                .finish(ticket);
            if gpu_error.is_none() {
                for (&(i, j), e) in on_cpu.iter().zip(errors.iter()) {
                    islands[i][j].set_error(*e);
                    islands[i][j].confirm_inf(Some(self.rows_version));
                }
            }
            let stats = self.stats.entry(generation).or_default();
            stats.fallback_seconds += seconds;
            self.ledger
                .record_eval_fallback(on_cpu.len() as u64, seconds);
        }
        dispatcher.record(
            eval_decision,
            stage_start.elapsed().as_secs_f64(),
            pending.len(),
            eval_workload.bytes,
        );
        if let Some(e) = gpu_error {
            return Err(e);
        }
        if self.defer_check {
            self.deferred_check = Some((nonfinite, Vec::new()));
            return Ok(());
        }
        self.check_device_nonfinite(islands, &nonfinite, &[], data, cfg, generation);
        Ok(())
    }

    /// #169: compile and score one explicit set of pending candidates in a
    /// single GPU batch, with their current constants. Candidates the kernel
    /// cannot compile are scored on the CPU instead, so they never lose
    /// fitness.
    ///
    /// Any CUDA failure returns `Err`; the caller switches the backend off and
    /// re-scores the pending batch on the CPU, so a failed batch can never
    /// leave a wrong number behind.
    fn evaluate_pending(
        &mut self,
        islands: &mut [Vec<Ind>],
        pending: &[(usize, usize)],
        data: &EvalSample,
        cfg: &Config,
        generation: usize,
        dispatcher: &mut crate::dispatch::Dispatcher,
    ) -> Result<(), String> {
        let train = data.sample;
        let stage_start = std::time::Instant::now();
        let nodes = pending
            .iter()
            .map(|&(i, j)| islands[i][j].complexity.max(1.0))
            .fold(1.0f64, f64::max) as usize;
        let eval_workload = crate::dispatch::Workload::eval(pending.len(), train.len(), nodes);
        let eval_workload = eval_workload
            .with_bytes(eval_workload.bytes + self.streamed_bytes(pending.len()));
        // #290: a fit-only device run has no native scorer, so the evaluator is
        // CPU by contract and the plan says so. A native run lets the model
        // choose; a small batch keeps the CPU when launch dominates.
        let eval_decision = if self.native_metric {
            dispatcher.plan(crate::dispatch::Stage::Eval, &eval_workload)
        } else {
            dispatcher.plan(
                crate::dispatch::Stage::Eval,
                &eval_workload.with_refusal(crate::dispatch::FallbackCause::MetricNotNative),
            )
        };
        let force_cpu = eval_decision.route == crate::dispatch::Route::Cpu;
        let mut slots: Vec<(usize, usize)> = Vec::with_capacity(pending.len());
        let mut on_cpu: Vec<(usize, usize)> = Vec::new();
        // #131: record what the batch actually emitted. Several calls can belong
        // to one generation (initial screening, refit, restarts); merge them.
        // The counts come from `compile_program`, i.e. from the words that were
        // uploaded to the device, so an opcode is reported only if it ran.
        let stats = self.stats.entry(generation).or_default();
        stats.generation = generation;
        // #122: one fixed-width slot per genome. A tree whose postfix exceeds
        // the configured bound is scored on the CPU (the existing fallback), so
        // a wide seed can never truncate or corrupt the arena.
        let width = crate::genome::width_for(cfg.max_complexity);
        let reuse = self
            .pool
            .as_ref()
            .map_or(false, |p| p.capacity() >= pending.len() && p.width() == width);
        if !reuse {
            self.pool = Some(crate::genome::GenomePool::new(pending.len().max(1), width));
        }
        let pool = self.pool.as_mut().expect("a pool was just allocated");
        pool.begin_generation();
        let mut pcount: Vec<i32> = Vec::with_capacity(pending.len());
        for &(i, j) in pending {
            let meta = crate::genome::GenomeMeta {
                island: i as u16,
                tag: j as u32,
                ..Default::default()
            };
            // #230: the rank family is fitted on the device but scored on the
            // CPU, so its fitness never comes from the squared-error kernel.
            let compiled = if self.native_metric && !force_cpu {
                crate::gpu::compile_program(&islands[i][j].tree).ok()
            } else {
                None
            };
            let pushed = compiled
                .as_ref()
                .map_or(false, |c| c.words().len() <= width && pool.push(c.words(), meta));
            match compiled {
                Some(c) if pushed => {
                    for (name, n) in c.opcodes() {
                        *stats.opcodes.entry(name.clone()).or_default() += *n;
                    }
                    pcount.push(crate::expr::count_constants(&islands[i][j].tree) as i32);
                    slots.push((i, j));
                }
                _ => on_cpu.push((i, j)),
            }
        }

        stats.programs += pool.len();
        stats.native += pool.len();
        stats.fallbacks += on_cpu.len();
        stats.unsupported_programs += on_cpu.len();
        stats.fallback_workers = self
            .fallback
            .as_ref()
            .expect("a GPU search owns its fallback pool")
            .workers();

        // #121: hand the unsupported trees to the worker pool *before* the
        // kernel launch, so CPU fallback and GPU evaluation overlap. The view
        // must outlive the ticket; `finish` below waits for every chunk before
        // it is dropped.
        let scalar_rows;
        let cpu_view: Option<&EvalSample> = if on_cpu.is_empty() {
            None
        } else {
            // #290: a whole batch routed to the CPU by the cost model does not
            // need another SoA transpose. The scalar view scores exactly the
            // same rows without paying (or counting) a full-train transpose;
            // the run's SoA view serves the mixed supported/unsupported case.
            if force_cpu && slots.is_empty() {
                scalar_rows = EvalSample {
                    sample: train,
                    cols: None,
                };
                Some(&scalar_rows)
            } else {
                Some(data)
            }
        };
        let ticket = cpu_view.map(|view| {
            let jobs: Vec<(usize, Node)> = on_cpu
                .iter()
                .map(|&(i, j)| (0, islands[i][j].tree.clone()))
                .collect();
            self.fallback
                .as_ref()
                .expect("a GPU search owns its fallback pool")
                .submit(jobs, view, cfg)
        });

        let mut nonfinite: Vec<(usize, usize)> = Vec::new();
        let mut floor: Vec<(usize, usize)> = Vec::new();
        let mut gpu_error: Option<String> = None;
        if !pool.is_empty() {
            let objective = self
                .score
                .expect("a native GPU search owns a ScoreObjective");
            let batch = self.ev.score_pool(pool, objective, &pcount);
            if batch.ms < 0.0 || !batch.is_consistent() || batch.values.len() != pool.len() {
                // Do not return before the submitted fallback batch is drained:
                // a stale result would be read by the next call.
                gpu_error = Some("CUDA batch evaluation failed".to_string());
            } else {
                let books = Self::kept_books(&mut self.ev, self.pnl_blocks, self.score, slots.len());
                for ((&(i, j), (&value, &status)), &book) in slots
                    .iter()
                    .zip(batch.values.iter().zip(batch.status.iter()))
                    .zip(books.iter())
                {
                    // #287/#289: a non-finite row is `+inf` with a status; an
                    // Ok value is already the configured statistic (mean, RSS +
                    // penalty, max, 1-rho or a weighted classification mean),
                    // never an SSE to divide by n.
                    let error = if status.is_ok() {
                        if value == f64::INFINITY && objective == crate::metrics::ScoreObjective::LongPnl {
                            floor.push((i, j));
                        }
                        value
                    } else {
                        nonfinite.push((i, j));
                        f64::INFINITY
                    };
                    islands[i][j].set_scored(error, book);
                }
                // The generation is complete: the just-evaluated arena becomes
                // the readable front, and the next generation writes into the
                // other one.
                pool.commit();
                // #290: only a batch that actually ran on the device sets this.
                self.device_eval_used = true;
            }
        }
        if let Some(ticket) = ticket {
            // #121: the persistent bounded pool scored these off this thread;
            // errors are merged in candidate order, independent of completion
            // order and worker count. The results are discarded on a failed
            // batch, which the caller re-scores in full.
            let (errors, books, seconds, _) = self
                .fallback
                .as_ref()
                .expect("a GPU search owns its fallback pool")
                .finish_signed(ticket);
            if gpu_error.is_none() {
                for ((&(i, j), &e), &book) in on_cpu.iter().zip(errors.iter()).zip(books.iter()) {
                    islands[i][j].set_scored(e, book);
                    islands[i][j].confirm_inf(Some(self.rows_version));
                }
            }
            let stats = self.stats.entry(generation).or_default();
            stats.fallback_seconds += seconds;
            // #284: evaluator fallback is a separate measured leaf; its programs
            // are already counted in `stats.fallbacks`.
            self.ledger
                .record_eval_fallback(on_cpu.len() as u64, seconds);
        }
        if let Some(e) = gpu_error {
            // Record the failed call before returning: a failed launch is still
            // a measured stage with a route and an actual, not a silent gap.
            dispatcher.record(
                eval_decision,
                stage_start.elapsed().as_secs_f64(),
                pending.len(),
                eval_workload.bytes,
            );
            return Err(e);
        }
        dispatcher.record(
            eval_decision,
            stage_start.elapsed().as_secs_f64(),
            pending.len(),
            eval_workload.bytes,
        );
        if self.defer_check {
            self.deferred_check = Some((nonfinite, floor));
            return Ok(());
        }
        self.check_device_nonfinite(islands, &nonfinite, &floor, data, cfg, generation);
        Ok(())
    }

    /// #131: the per-generation report, in generation order. #118 adds the
    /// accumulated full-path accounting from the same evaluator.
    fn run_stats(&self) -> GpuRunStats {
        // #284: the evaluator/fitter side of the run ledger. The exclusive
        // main-thread stages are added by the caller; this half owns the device
        // intervals and the fit leaves.
        let mut ledger = self.ev.ledger().clone();
        ledger.set_eval_window(self.ev.stats().wall_s);
        ledger.absorb(&self.ledger);
        // The fit kernels run in the subsample context when there is one.
        let fit_ev = self.fit_sub.as_ref().map_or(&self.ev, |s| &s.ev);
        let arena = fit_ev.arena_report();
        ledger.set_fit_alloc(crate::gpu_stats::FitAlloc {
            alloc_calls: arena.fit_alloc_calls,
            growths: arena.fit_growths,
            steady_alloc_calls: arena.fit_steady_alloc_calls,
            batches: arena.fit_batches,
        });
        ledger.record_fit(
            self.fit_host_ms / 1000.0,
            self.fit_ms / 1000.0,
            self.fit_fallback_ms / 1000.0,
        );
        ledger.record_fit_polish_split(self.fit_polish_ms / 1000.0);
        ledger.record_fit_gate(self.fit_gate_ms / 1000.0);
        ledger.record_fit_counters(
            self.fit_attempts as u64,
            self.fit_gpu as u64,
            self.fit_fallback as u64,
            self.fit_fallback_by_cause.clone(),
            self.fit_fallback_improved_by_cause.clone(),
        );
        ledger.record_fit_device_kept(self.fit_fallback_device_kept_by_cause.clone());
        GpuRunStats {
            generations: self
                .stats
                .values()
                .cloned()
                .collect(),
            accounting: self.ev.stats(),
            fit_attempts: self.fit_attempts,
            fit_gpu: self.fit_gpu,
            fit_fallback: self.fit_fallback,
            fit_screened: self.fit_screened,
            fit_admitted_wide: self.fit_admitted_wide,
            fit_fallback_by_cause: self.fit_fallback_by_cause.clone(),
            fit_fallback_improved_by_cause: self.fit_fallback_improved_by_cause.clone(),
            fit_fallback_device_kept_by_cause: self.fit_fallback_device_kept_by_cause.clone(),
            fit_status_by_label: self.fit_status_by_label.clone(),
            fit_fold_count: self.fit_fold_count,
            fit_fallback_skipped_by_cause: self.fit_fallback_skipped_by_cause.clone(),
            fit_folded: self.fit_folded,
            fit_refits: 0,
            fit_refit_candidates: 0,
            fit_carried_kept: 0,
            fit_refit_s: 0.0,
            fit_rescore_s: 0.0,
            fit_ms: self.fit_ms,
            fit_polish_ms: self.fit_polish_ms,
            fit_calls: self.fit_calls,
            fit_call_candidates: self.fit_call_candidates,
            fit_call_ms_max: self.fit_call_ms_max,
            fit_release_waves: if self.release_waves >= 2 { self.release_waves } else { 0 },
            fit_tail_early: self.fit_tail_early,
            fit_host_ms: self.fit_host_ms,
            fit_fallback_ms: self.fit_fallback_ms,
            fit_gate_ms: self.fit_gate_ms,
fit_fallback_bounded: self.fit_fallback_bounded,
            fit_fallback_workers: self.fit_fallback_workers,
            fit_fallback_max: DEFAULT_FIT_FALLBACK_MAX,
            fit_rows: fit_ev.fit_twin().0 as usize,
            score_rows: self.ev.rows(),
            fit_twin_bytes: fit_ev.fit_twin().1,
            fit_subsample_hash: self.fit_sub.as_ref().and_then(|s| s.hash),
            fit_polish: crate::fit::FitPolish::F64,
            fit_max_iters: 0,
            fit_admission: crate::fit::FitAdmission::Screened,
            ledger,
            memory_plan: self.memory_plan.clone(),
            observed: Some(self.ev.alloc_report().observed()),
            score_objective: self.score,
        }
    }

    /// #211: a cheap snapshot of this evaluator's ledger for the development
    /// log. The run-level counters are monotone; the caller subtracts the
    /// previous generation's snapshot. The per-batch fields come from the stats
    /// this generation recorded, so they are already that generation's alone.
    fn dev_snapshot(&self, generation: usize) -> GpuSnapshot {
        let batch = self.stats.get(&generation);
        GpuSnapshot {
            accounting: self.ev.stats(),
            fit_attempts: self.fit_attempts,
            fit_gpu: self.fit_gpu,
            fit_fallback: self.fit_fallback,
            fit_fallback_by_cause: self.fit_fallback_by_cause.clone(),
            fit_fallback_improved_by_cause: self.fit_fallback_improved_by_cause.clone(),
            fallback_s: batch.map(|b| b.fallback_seconds).unwrap_or(0.0),
            fallback_workers: batch.map(|b| b.fallback_workers).unwrap_or(0),
            programs: batch.map(|b| b.programs).unwrap_or(0),
            native: batch.map(|b| b.native).unwrap_or(0),
            fallbacks: batch.map(|b| b.fallbacks).unwrap_or(0),
            nonfinite: batch.map(|b| b.nonfinite).unwrap_or(0),
            nonfinite_trade_floor: batch.map(|b| b.nonfinite_trade_floor).unwrap_or(0),
            nonfinite_constant: batch.map(|b| b.nonfinite_constant).unwrap_or(0),
            nonfinite_bound: batch.map(|b| b.nonfinite_bound).unwrap_or(0),
            nonfinite_early: batch.map(|b| b.nonfinite_early).unwrap_or(0),
            nonfinite_no_book: batch.map(|b| b.nonfinite_no_book).unwrap_or(0),
            nonfinite_full: batch.map(|b| b.nonfinite_full).unwrap_or(0),
            nonfinite_cpu_finite: batch.map(|b| b.nonfinite_cpu_finite).unwrap_or(0),
            nonfinite_device: batch.map(|b| b.nonfinite_device).unwrap_or(0),
            nonfinite_device_undecided: batch.map(|b| b.nonfinite_device_undecided).unwrap_or(0),
            nonfinite_device_refused: batch.map(|b| b.nonfinite_device_refused).unwrap_or(0),
            nonfinite_seconds: batch.map(|b| b.nonfinite_seconds).unwrap_or(0.0),
            fit_host_s: self.fit_host_ms / 1000.0,
            fit_fallback_s: self.fit_fallback_ms / 1000.0,
            fit_gate_s: self.fit_gate_ms / 1000.0,
            fit_fallback_workers: self.fit_fallback_workers,
        }
    }

    /// #121: move the fallback pool out before the evaluator is dropped, so a
    /// failed CUDA batch can still use it for the CPU rescore.
    fn take_fallback(&mut self) -> FallbackPool {
        self.fallback
            .take()
            .expect("the fallback pool is taken at most once")
    }

    /// #1142: hand the pre-fit clones of a failed call to the loss path.
    fn take_prefit(&mut self) -> Vec<((usize, usize), Ind)> {
        std::mem::take(&mut self.prefit)
    }
}

/// The configured metric at the tree's current constants, in exact f64.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn exact_error(tree: &Node, x: &[Vec<f64>], y: &[f64], w: &[f64], metric: Metric) -> f64 {
    let pred: Vec<f64> = x.iter().map(|row| expr::eval(tree, row)).collect();
    score_weighted(&pred, y, w, metric, expr::count_constants(tree))
}

/// #265: run the exact CPU fit and report whether it lowered the exact error
/// compared with the constants the tree held on entry (the device constants, or
/// the incoming ones when the device produced none).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn refit_lowers_error(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
    metric: Metric,
    thresholds: bool,
) -> bool {
    let before = exact_error(tree, x, y, w, metric);
    crate::fit::fit_weighted_metric_thresholds(tree, x, y, w, iters, metric, thresholds);
    let after = exact_error(tree, x, y, w, metric);
    after.is_finite() && (before.is_nan() || after < before)
}

/// #988: whether the exact f64 objective at the tree's current constants is
/// finite on the fit rows. A non-finite prediction on a row that counts makes
/// the objective non-finite, so the scan stops there.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn exact_start_finite(tree: &Node, x: &[Vec<f64>], y: &[f64], w: &[f64], metric: Metric) -> bool {
    let mut pred = Vec::with_capacity(x.len());
    for (i, row) in x.iter().enumerate() {
        let p = expr::eval(tree, row);
        if !p.is_finite() && (w.is_empty() || w.get(i).is_none_or(|&wi| wi > 0.0)) {
            return false;
        }
        pred.push(p);
    }
    score_weighted(&pred, y, w, metric, expr::count_constants(tree)).is_finite()
}

/// #988: a refit cannot change the kept answer when the objective is non-finite
/// at the starting constants both in the exact scorer and in the fit's own row
/// pass, and no finite device answer competes with it.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn refit_cannot_win(job: &FallbackFitJob, x: &[Vec<f64>], y: &[f64], w: &[f64], metric: Metric) -> bool {
    if exact_start_finite(&job.tree, x, y, w, metric) {
        return false;
    }
    let mut probe = job.tree.clone();
    if crate::fit::fit_weighted_metric(&mut probe, x, y, w, 0, metric).is_finite() {
        return false;
    }
    job.device.as_ref().is_none_or(|device| !exact_start_finite(device, x, y, w, metric))
}

/// #968: one exact CPU fallback fit. A job that carries its device constants
/// (a routed tail status) keeps the lower exact error of the two answers; a tie
/// keeps the CPU fit, and a non-finite device error never wins.
/// #1042: `device_kept` records that the device answer won.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn run_fallback_fit(
    job: &mut FallbackFitJob,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
    metric: Metric,
) {
    if job.cause == Some(FitFallbackCause::NonFiniteStart) && refit_cannot_win(job, x, y, w, metric) {
        job.skipped = true;
        return;
    }
    job.improved = refit_lowers_error(&mut job.tree, x, y, w, iters, metric, job.thresholds);
    if let Some(device) = job.device.take() {
        let cpu = exact_error(&job.tree, x, y, w, metric);
        let dev = exact_error(&device, x, y, w, metric);
        if dev.is_finite() && (cpu.is_nan() || dev < cpu) {
            job.tree = device;
            job.device_kept = true;
        }
    }
}

/// #968: the answer a routed tail fit keeps: the exact CPU fit from `start`, or
/// `device` when its exact error is lower.
#[cfg(all(feature = "cuda", test))]
pub(crate) fn keep_better_tail_fit(
    start: &Node,
    device: Node,
    sample: &Sample,
    iters: usize,
    metric: Metric,
) -> Node {
    routed_tail_fit(start, device, sample, iters, metric, None).0
}

/// #988: as [`keep_better_tail_fit`] for a fit of `cause`; the flag tells whether the refit was skipped.
#[cfg(all(feature = "cuda", test))]
pub(crate) fn routed_tail_fit(
    start: &Node,
    device: Node,
    sample: &Sample,
    iters: usize,
    metric: Metric,
    cause: Option<FitFallbackCause>,
) -> (Node, bool) {
    let mut job = FallbackFitJob::new(0, 0, start.clone()).with_device(Some(device));
    job.cause = cause;
    run_fallback_fit(&mut job, &sample.x, &sample.y, &sample.w, iters, metric);
    (job.tree, job.skipped)
}

/// #265: count one improved refit under its fallback cause.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn count_improved(map: &mut BTreeMap<String, usize>, cause: FitFallbackCause) {
    *map.entry(cause.label().to_string()).or_default() += 1;
}

/// #255: split a fallback batch into the part that is refit and the part held
/// at its finite device constants by the per-generation bound.
///
/// A cap of `0` means unbounded. The split is a pure function of the admitted
/// count and the configured cap, so the same seed and configuration always
/// choose the same prefix; the caller keeps the first `refit` entries in the
/// route's rotated key order (#1125).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn fallback_batch_split(total: usize, cap: usize) -> (usize, usize) {
    if cap == 0 {
        (total, 0)
    } else {
        (total.min(cap), total.saturating_sub(cap))
    }
}

/// #255: one exact CPU fallback fit, owned so the batch can be split across
/// scoped workers without aliasing the islands.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct FallbackFitJob {
    island: usize,
    slot: usize,
    tree: Node,
    improved: bool,
    /// #988: the cause of this fallback.
    cause: Option<FitFallbackCause>,
    /// #988: the refit was skipped: the exact start loss is non-finite and no
    /// finite device answer competes.
    skipped: bool,
    /// #968: the tree at its device constants, for a routed tail status. The
    /// job keeps the lower error of this and the exact CPU fit.
    device: Option<Node>,
    /// #1042: the device answer of a routed tail fit had the lower exact
    /// error and replaced the CPU fit. `improved` still compares the CPU fit
    /// with the start.
    device_kept: bool,
    /// #1024: run the threshold step after the LM; carried by the job so a pool
    /// thread needs no scope.
    thresholds: bool,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl FallbackFitJob {
    fn new(island: usize, slot: usize, tree: Node) -> Self {
        FallbackFitJob {
            island,
            slot,
            tree,
            improved: false,
            cause: None,
            skipped: false,
            device: None,
            device_kept: false,
            thresholds: false,
        }
    }

    fn with_cause(mut self, cause: FitFallbackCause) -> Self {
        self.cause = Some(cause);
        self
    }

    fn with_device(mut self, device: Option<Node>) -> Self {
        self.device = device;
        self
    }

    fn with_thresholds(mut self, on: bool) -> Self {
        self.thresholds = on;
        self
    }
}

/// #255: run the exact CPU fallback fits across at most `workers` scoped
/// threads, in fixed order. Each candidate is independent and writes only its
/// own tree, so the outcome does not depend on which worker finishes first.
/// Returns the number of workers that actually received a chunk.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn fit_fallback_jobs(
    jobs: &mut [FallbackFitJob],
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
    metric: Metric,
    workers: usize,
) -> usize {
    if jobs.is_empty() {
        return 0;
    }
    let workers = workers.max(1).min(jobs.len());
    if workers == 1 {
        for job in jobs.iter_mut() {
            run_fallback_fit(job, x, y, w, iters, metric);
        }
        return 1;
    }
    let per = jobs.len().div_ceil(workers);
    let chunks = jobs.len().div_ceil(per);
    let blocks = expr::current_blocks();
    std::thread::scope(|scope| {
        for chunk in jobs.chunks_mut(per) {
            let blocks = blocks.clone();
            scope.spawn(move || {
                expr::set_blocks(blocks);
                for job in chunk.iter_mut() {
                    run_fallback_fit(job, x, y, w, iters, metric);
                }
            });
        }
    });
    chunks
}

/// #498: judge device proposals with the exact gate on up to `workers`
/// threads. Each job is `(position, tree, proposal)`; the result keeps the job
/// order and carries the tree as the gate left it, so the outcome does not
/// depend on `workers`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn gate_proposals(
    jobs: Vec<(usize, Node, Vec<f64>)>,
    sample: &Sample,
    metric: Metric,
    workers: usize,
) -> Vec<(usize, (crate::fit::Verdict, Node))> {
    par_map(workers.max(1), jobs, |(k, mut tree, proposal)| {
        let verdict = crate::fit::gate_device_proposal(
            &mut tree, &proposal, &sample.x, &sample.y, &sample.w, metric,
        );
        (k, (verdict, tree))
    })
}

/// Score every still-pending (`error.is_nan()`) individual on the CPU.
///
/// A tree's error depends only on the tree and the sample, never on a neighbour
/// or on completion order, so the parallel and serial paths return the same
/// bits. The worker count is a function parameter in the unit tests so one and
/// many threads can be compared without touching the process environment.
#[cfg(feature = "cuda")]
fn rescore_pending_cpu(
    islands: &mut [Vec<Ind>],
    train: &EvalSample,
    cfg: &Config,
    pool: &FallbackPool,
) -> f64 {
    let jobs: Vec<(usize, Node)> = islands
        .iter()
        .flat_map(|pop| {
            pop.iter()
                .filter(|ind| ind.error.is_nan())
                .map(|ind| ind.tree.clone())
        })
        .enumerate()
        .collect();
    if jobs.is_empty() {
        return 0.0;
    }
    let ticket = pool.submit(jobs, train, cfg);
    let (errors, books, seconds, _) = pool.finish_signed(ticket);
    // Deterministic merge: `errors` is indexed by the (island, slot) order the
    // jobs were collected in, independent of which worker finished first or
    // how many workers there were. The tree and complexity were already set by
    // `Ind::pending`; only the pending fitness is filled in, exactly as the
    // serial `reeval` path would.
    let mut k = 0;
    for pop in islands.iter_mut() {
        for ind in pop.iter_mut() {
            if ind.error.is_nan() {
                ind.set_scored(errors[k], books[k]);
                k += 1;
            }
        }
    }
    debug_assert_eq!(k, errors.len());
    seconds
}

/// #121: a persistent, bounded CPU fallback pool.
///
/// Unsupported programs used to be scored serially on the calling (broker)
/// thread after every GPU batch; one `if` stalled the whole generation. This
/// pool is created once per GPU run, never evaluates on the calling thread, and
/// keeps at most `workers` chunks queued (a `sync_channel`), so a burst cannot
/// grow memory without bound.
///
/// Jobs carry owned, simplified trees. Results come back tagged with their
/// absolute index and the caller merges them in index order, so the archive and
/// every error bit are identical to the serial walk for any worker count.
#[cfg(feature = "cuda")]
struct FallbackPool {
    tx: std::sync::mpsc::SyncSender<FallbackChunk>,
    workers: usize,
    queue: usize,
    /// Number of worker threads that have executed at least one chunk. Used by
    /// the tests to prove the scoring ran on the pool, not the caller.
    busy: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// #895: whether each worker thread rounds subnormals as IEEE does,
    /// read on the worker itself when it starts.
    worker_gradual: Vec<bool>,
}

/// Borrowed scoring context for one [`FallbackPool::submit`] call. The raw
/// pointers are only dereferenced by workers between `submit` sending the
/// chunks and the ticket receiving the last result; the caller collects the
/// ticket before the borrow ends, so they cannot outlive `train`/`cfg`.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct ScoreContext(*const EvalSample<'static>, *const Config);

// SAFETY: the pointees are read-only for the duration of the call and the
// caller joins every chunk before returning; see the type comment.
#[cfg(feature = "cuda")]
unsafe impl Send for ScoreContext {}
#[cfg(feature = "cuda")]
unsafe impl Sync for ScoreContext {}

/// #958: borrowed rows of one batch of exact CPU fits. The slices point at the
/// heap buffers of the fit sample, so moving the `Sample` that owns them keeps
/// them valid; the submitter keeps the buffers alive and unchanged until the
/// ticket is collected or dropped (a dropped ticket waits for its chunks).
#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
struct FitContext {
    x: *const [Vec<f64>],
    y: *const [f64],
    w: *const [f64],
    iters: usize,
    metric: Metric,
}

// SAFETY: the rows are read-only while any chunk of the ticket is in flight;
// see the type comment.
#[cfg(feature = "cuda")]
unsafe impl Send for FitContext {}
#[cfg(feature = "cuda")]
unsafe impl Sync for FitContext {}

#[cfg(feature = "cuda")]
enum ChunkWork {
    /// #896: `checked` jobs belong to the device `+inf` check and run through
    /// [`score_tree_checked_signed`].
    Score { jobs: Vec<(usize, Node)>, ctx: ScoreContext, checked: bool },
    /// #958: exact CPU fallback fits.
    Fit { jobs: Vec<FallbackFitJob>, ctx: FitContext },
}

#[cfg(feature = "cuda")]
struct FallbackChunk {
    start: usize,
    work: ChunkWork,
    blocks: Vec<expr::Block>,
    /// #958: the result channel of the chunk's own ticket, so several tickets
    /// can be in flight at once.
    done: std::sync::mpsc::Sender<FallbackResult>,
}

#[cfg(feature = "cuda")]
enum ChunkOutput {
    Errors(Vec<f64>, Vec<Option<crate::trading::BookSig>>, CheckWork),
    Fits(Vec<FallbackFitJob>),
}

#[cfg(feature = "cuda")]
struct FallbackResult {
    start: usize,
    out: ChunkOutput,
    /// #958: when the worker finished the chunk.
    finished: std::time::Instant,
}

#[cfg(feature = "cuda")]
impl FallbackPool {
    /// Spawn `workers` named worker threads. `queue` chunks can wait in the
    /// channel; a submission blocks only above it.
    fn new(workers: usize, queue: usize) -> Self {
        let workers = workers.max(1);
        let queue = queue.max(1);
        let (tx, rx) = std::sync::mpsc::sync_channel::<FallbackChunk>(queue);
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let busy = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (gradual_tx, gradual_rx) = std::sync::mpsc::channel::<bool>();
        for i in 0..workers {
            let rx = std::sync::Arc::clone(&rx);
            let busy = std::sync::Arc::clone(&busy);
            let gradual_tx = gradual_tx.clone();
            std::thread::Builder::new()
                .name(format!("rcsr-fallback-{i}"))
                .spawn(move || {
                    let _ = gradual_tx.send(crate::flat_bound::gradual_underflow());
                    let mut counted = false;
                    loop {
                        let chunk = {
                            let guard = rx.lock().expect("the fallback queue is not poisoned");
                            guard.recv()
                        };
                        let Ok(chunk) = chunk else { break };
                        if !counted {
                            busy.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            counted = true;
                        }
                        // #10: custom blocks are thread-local.
                        expr::set_blocks(chunk.blocks);
                        let out = match chunk.work {
                            ChunkWork::Score { jobs, ctx, checked } => {
                                // SAFETY: the context borrows `train`/`cfg`
                                // from the submitter, whose ticket waits for
                                // this result before the borrow ends.
                                let (train, cfg) = unsafe { (&*ctx.0, &*ctx.1) };
                                let mut errors = Vec::with_capacity(jobs.len());
                                let mut books = Vec::with_capacity(jobs.len());
                                let mut work = CheckWork::default();
                                for (_, tree) in &jobs {
                                    let (error, book) = if checked {
                                        let (error, book, w) = score_tree_checked_signed(tree, train, cfg);
                                        work.add(w);
                                        (error, book)
                                    } else {
                                        score_tree_signed(tree, train, cfg)
                                    };
                                    errors.push(error);
                                    books.push(book);
                                }
                                ChunkOutput::Errors(errors, books, work)
                            }
                            ChunkWork::Fit { mut jobs, ctx } => {
                                // SAFETY: see `FitContext`.
                                let (x, y, w) = unsafe { (&*ctx.x, &*ctx.y, &*ctx.w) };
                                for job in jobs.iter_mut() {
                                    run_fallback_fit(job, x, y, w, ctx.iters, ctx.metric);
                                }
                                ChunkOutput::Fits(jobs)
                            }
                        };
                        // A ticket receives every chunk before its receiver
                        // goes away, so the result is never lost.
                        let _ = chunk.done.send(FallbackResult {
                            start: chunk.start,
                            out,
                            finished: std::time::Instant::now(),
                        });
                    }
                })
                .expect("spawn a CPU fallback worker");
        }
        drop(gradual_tx);
        let worker_gradual: Vec<bool> = (0..workers).map(|_| gradual_rx.recv().unwrap_or(false)).collect();
        FallbackPool {
            tx,
            workers,
            queue,
            busy,
            worker_gradual,
        }
    }

    /// Send `jobs` to the worker pool and return a ticket. Sending blocks only
    /// while the bounded channel is full, so this returns as soon as every
    /// chunk is queued or running; [`FallbackPool::finish`] waits for the
    /// results. Splitting submit from finish lets the caller overlap the CPU
    /// fallback with the GPU kernel instead of paying a serial tail.
    fn submit(&self, jobs: Vec<(usize, Node)>, train: &EvalSample, cfg: &Config) -> FallbackTicket {
        self.submit_jobs(jobs, train, cfg, false)
    }

    /// #896: [`Self::submit`] for the jobs of the device `+inf` check, which
    /// run through [`score_tree_checked_signed`].
    fn submit_checked(&self, jobs: Vec<(usize, Node)>, train: &EvalSample, cfg: &Config) -> FallbackTicket {
        self.submit_jobs(jobs, train, cfg, true)
    }

    fn submit_jobs(
        &self,
        jobs: Vec<(usize, Node)>,
        train: &EvalSample,
        cfg: &Config,
        checked: bool,
    ) -> FallbackTicket {
        let ctx = ScoreContext(
            train as *const EvalSample as *const EvalSample<'static>,
            cfg as *const Config,
        );
        self.send_chunks(jobs, |jobs| ChunkWork::Score { jobs, ctx, checked })
    }

    /// #958: submit exact CPU fallback fits on `rows`. The rows must stay alive
    /// and unchanged until the ticket is collected with
    /// [`Self::finish_fits`] or dropped.
    fn submit_fits(
        &self,
        jobs: Vec<FallbackFitJob>,
        rows: &Sample,
        iters: usize,
        metric: Metric,
    ) -> FallbackTicket {
        let ctx = FitContext {
            x: &rows.x[..] as *const [Vec<f64>],
            y: &rows.y[..] as *const [f64],
            w: &rows.w[..] as *const [f64],
            iters,
            metric,
        };
        self.send_chunks(jobs, |jobs| ChunkWork::Fit { jobs, ctx })
    }

    fn send_chunks<J>(&self, jobs: Vec<J>, work: impl Fn(Vec<J>) -> ChunkWork) -> FallbackTicket {
        debug_assert!(self.queue >= 1, "the fallback queue is bounded but non-empty");
        debug_assert!(
            self.busy.load(std::sync::atomic::Ordering::Relaxed) <= self.workers,
            "more worker threads ran than the pool owns"
        );
        let total = jobs.len();
        let started = std::time::Instant::now();
        let chunk_len = 1;
        let blocks = expr::current_blocks();
        let (done_tx, done) = std::sync::mpsc::channel::<FallbackResult>();
        let mut ticket = FallbackTicket {
            done,
            chunks: 0,
            received: 0,
            chunk_len,
            total,
            started,
        };
        let mut pending = jobs.into_iter().peekable();
        while pending.peek().is_some() {
            let start = ticket.chunks;
            let jobs: Vec<J> = pending.by_ref().take(chunk_len).collect();
            self.tx
                .send(FallbackChunk {
                    start,
                    work: work(jobs),
                    blocks: blocks.clone(),
                    done: done_tx.clone(),
                })
                .expect("the fallback pool is alive");
            ticket.chunks += 1;
        }
        ticket
    }

    /// Wait for a submitted batch and return errors in job order plus the
    /// wall-clock seconds since submission.
    fn finish(&self, ticket: FallbackTicket) -> (Vec<f64>, f64) {
        let (out, seconds, _) = self.finish_checked(ticket);
        (out, seconds)
    }

    /// #896: [`Self::finish`] plus the work the early-exit passes did.
    fn finish_checked(&self, ticket: FallbackTicket) -> (Vec<f64>, f64, CheckWork) {
        let (out, _, seconds, work) = self.finish_signed(ticket);
        (out, seconds, work)
    }

    /// #1082: [`Self::finish_checked`] with the book signature of each error.
    fn finish_signed(
        &self,
        mut ticket: FallbackTicket,
    ) -> (Vec<f64>, Vec<Option<crate::trading::BookSig>>, f64, CheckWork) {
        let mut work = CheckWork::default();
        let mut out = vec![f64::NAN; ticket.total];
        let mut books = vec![None; ticket.total];
        while let Some(result) = ticket.next_result() {
            let ChunkOutput::Errors(errors, sigs, w) = result.out else {
                unreachable!("a scoring ticket returns errors")
            };
            work.add(w);
            for (offset, (error, book)) in errors.into_iter().zip(sigs).enumerate() {
                // `start` is the chunk ordinal; the absolute job index is
                // recomputed from the chunk's own position in the job list.
                let idx = result.start * ticket.chunk_len + offset;
                if idx < ticket.total {
                    out[idx] = error;
                    books[idx] = book;
                }
            }
        }
        (out, books, ticket.started.elapsed().as_secs_f64(), work)
    }

    /// #958: collect a fit ticket: the jobs in submission order and the instant
    /// the last chunk finished.
    fn finish_fits(&self, mut ticket: FallbackTicket) -> (Vec<FallbackFitJob>, std::time::Instant) {
        let mut slots: Vec<Option<FallbackFitJob>> = (0..ticket.total).map(|_| None).collect();
        let mut last = ticket.started;
        while let Some(result) = ticket.next_result() {
            last = last.max(result.finished);
            let ChunkOutput::Fits(jobs) = result.out else {
                unreachable!("a fit ticket returns fits")
            };
            for (offset, job) in jobs.into_iter().enumerate() {
                slots[result.start * ticket.chunk_len + offset] = Some(job);
            }
        }
        let jobs = slots
            .into_iter()
            .map(|job| job.expect("every submitted fit came back"))
            .collect();
        (jobs, last)
    }

    fn workers(&self) -> usize {
        self.workers
    }
}

/// #857: the full passes of a device `+inf` check that were submitted and not
/// yet collected.
#[cfg(feature = "cuda")]
struct PendingCheck {
    full: Vec<(usize, usize)>,
    /// `None` when the device check settled every slot.
    ticket: Option<FallbackTicket>,
    /// #1080: the slots the device check settled, with the value and book
    /// signature the pool pass would give.
    device: Vec<DeviceSettled>,
    check: crate::gpu_stats::EvalCheckLedger,
}

/// #1080: a slot, its error and its book signature.
#[cfg(feature = "cuda")]
type DeviceSettled = ((usize, usize), f64, Option<crate::trading::BookSig>);

/// #1080: program words of one device check call.
#[cfg(feature = "cuda")]
const CHECK_WORD_CAP: usize = crate::flat_bound::rows::CHECK_SLOT_CAP * 512;

/// #1080: the device book check of a GPU search.
#[cfg(feature = "cuda")]
enum DeviceCheckState {
    /// Decided at the first check slot that needs a full pass.
    Unset,
    /// Off for the run: every slot takes the pool pass.
    Off,
    /// The exact columns of the sample with this key are on the device.
    On { key: CheckPiecesKey, rows: crate::check_rows_gpu::DeviceCheck },
}

/// #958: exact CPU fallback fits submitted to the pool and not yet collected,
/// one ticket per submitted batch, in submission order.
#[cfg(feature = "cuda")]
#[derive(Default)]
struct PendingTail {
    /// Each batch with the instant its submission returned.
    batches: Vec<(FallbackTicket, std::time::Instant)>,
    /// Jobs submitted so far, over every batch.
    jobs: usize,
    /// Seconds the submitter blocked on a full pool queue.
    submit_wait_s: f64,
}

#[cfg(feature = "cuda")]
impl PendingTail {
    /// Submit `jobs` to `pool` as one more batch. The rows must stay alive and
    /// unchanged until the tail is joined or dropped.
    fn submit(
        &mut self,
        pool: &FallbackPool,
        jobs: Vec<FallbackFitJob>,
        rows: &Sample,
        iters: usize,
        metric: Metric,
    ) {
        if jobs.is_empty() {
            return;
        }
        self.jobs += jobs.len();
        let ticket = pool.submit_fits(jobs, rows, iters, metric);
        let returned = std::time::Instant::now();
        self.submit_wait_s += returned.saturating_duration_since(ticket.started).as_secs_f64();
        self.batches.push((ticket, returned));
    }

    /// Wait for every batch. With no batch this returns at once. The overlap
    /// counts a batch from the return of its submission, so time blocked on a
    /// full queue (behind the `+inf` check, #857) is wait, not overlap.
    fn join(self, pool: &FallbackPool) -> TailJoin {
        let join_start = std::time::Instant::now();
        let origin = self.batches.first().map_or(join_start, |b| b.1);
        let since = |t: std::time::Instant| t.saturating_duration_since(origin).as_secs_f64();
        let mut jobs = Vec::with_capacity(self.jobs);
        let mut spans = Vec::new();
        let mut workers = 0usize;
        for (ticket, returned) in self.batches {
            workers = workers.max(ticket.chunks.min(pool.workers()));
            let (batch, last) = pool.finish_fits(ticket);
            spans.push((since(returned), since(last.min(join_start))));
            jobs.extend(batch);
        }
        TailJoin {
            jobs,
            overlap_s: span_union_s(spans),
            wait_s: self.submit_wait_s + join_start.elapsed().as_secs_f64(),
            workers,
        }
    }
}

/// #958: a collected [`PendingTail`].
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct TailJoin {
    /// The fitted jobs in submission order.
    jobs: Vec<FallbackFitJob>,
    /// Seconds at least one batch was in flight, between the return of its
    /// submission and the start of the join.
    overlap_s: f64,
    /// Main-thread seconds spent waiting for the pool: blocked submissions
    /// and the join.
    wait_s: f64,
    /// Largest number of pool workers one batch could occupy.
    workers: usize,
}

/// #1091: the fallback pool as the fit route's exact CPU adapter. Submitted
/// jobs run on the pool beside other work; `run` is the scoped serial arm.
/// The rows must stay alive and unchanged until the tail is joined or dropped.
#[cfg(feature = "cuda")]
struct PoolFits<'a> {
    pool: &'a FallbackPool,
    pending: &'a mut PendingTail,
    rows: &'a Sample,
    iters: usize,
    metric: Metric,
    workers: usize,
}

#[cfg(feature = "cuda")]
impl<'a> PoolFits<'a> {
    fn new(pool: &'a FallbackPool, pending: &'a mut PendingTail, rows: &'a Sample, settings: &FitSettings, workers: usize) -> Self {
        PoolFits { pool, pending, rows, iters: settings.iters, metric: settings.metric, workers }
    }
}

#[cfg(feature = "cuda")]
impl ExactFits for PoolFits<'_> {
    fn submit(&mut self, jobs: Vec<FallbackFitJob>) {
        self.pending.submit(self.pool, jobs, self.rows, self.iters, self.metric);
    }

    fn run(&mut self, jobs: &mut [FallbackFitJob]) -> usize {
        fit_fallback_jobs(jobs, &self.rows.x, &self.rows.y, &self.rows.w, self.iters, self.metric, self.workers)
    }

    fn join(&mut self) -> TailJoin {
        std::mem::take(&mut *self.pending).join(self.pool)
    }
}

/// #958: total length of the union of `[start, end]` spans.
#[cfg(any(feature = "cuda", test))]
fn span_union_s(mut spans: Vec<(f64, f64)>) -> f64 {
    spans.retain(|&(a, b)| b > a);
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut total = 0.0;
    let mut open: Option<(f64, f64)> = None;
    for (a, b) in spans {
        open = match open {
            Some((s, e)) if a <= e => Some((s, e.max(b))),
            Some((s, e)) => {
                total += e - s;
                Some((a, b))
            }
            None => Some((a, b)),
        };
    }
    if let Some((s, e)) = open {
        total += e - s;
    }
    total
}

/// #121: a submitted fallback batch, waiting to be collected.
#[cfg(feature = "cuda")]
struct FallbackTicket {
    /// #958: this batch's own result channel.
    done: std::sync::mpsc::Receiver<FallbackResult>,
    chunks: usize,
    received: usize,
    chunk_len: usize,
    total: usize,
    started: std::time::Instant,
}

#[cfg(feature = "cuda")]
impl FallbackTicket {
    /// The next chunk result, or `None` once every chunk has come back.
    fn next_result(&mut self) -> Option<FallbackResult> {
        if self.received == self.chunks {
            return None;
        }
        let result = self.done.recv().expect("the fallback pool returned a result");
        self.received += 1;
        Some(result)
    }
}

/// #958: the workers read the submitter's rows through raw pointers until
/// their chunk is done, so a ticket that is not collected (an error path or a
/// panic) waits for every chunk before the borrow can end.
#[cfg(feature = "cuda")]
impl Drop for FallbackTicket {
    fn drop(&mut self) {
        while self.received < self.chunks && self.done.recv().is_ok() {
            self.received += 1;
        }
    }
}

/// #958: whether the exact CPU fallback fits overlap the device work. The
/// config field is the test switch; `RCSR_FIT_TAIL_SERIAL=1` selects the serial
/// arm from the command line for an A/B run.
#[cfg(feature = "cuda")]
fn fit_tail_overlap(cfg: &Config) -> bool {
    cfg.fit_tail_overlap
        && !matches!(
            std::env::var("RCSR_FIT_TAIL_SERIAL").as_deref(),
            Ok("1") | Ok("true") | Ok("on") | Ok("yes")
        )
}

/// #1075: ordered device calls of the synchronous fit stage:
/// `RCSR_FIT_RELEASE_WAVES` (an integer from 0 to 64) for an A/B run, else the
/// config field, the test switch. A value outside that range keeps the config
/// field and prints one note.
#[cfg(feature = "cuda")]
fn fit_release_waves(cfg: &Config) -> usize {
    match std::env::var("RCSR_FIT_RELEASE_WAVES") {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(k) if k <= 64 => k,
            _ => {
                eprintln!("# gpu-fit: RCSR_FIT_RELEASE_WAVES={raw} ignored (an integer from 0 to 64)");
                cfg.fit_release_waves
            }
        },
        Err(_) => cfg.fit_release_waves,
    }
}

/// #121: size of the bounded CPU fallback pool: `RCSR_CPU_FALLBACK_THREADS`,
/// else `min(threads, 8)`.
#[cfg(feature = "cuda")]
fn fallback_workers(threads: usize) -> usize {
    const MAX: usize = 8;
    if let Ok(v) = std::env::var("RCSR_CPU_FALLBACK_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            return n.clamp(1, 64);
        }
    }
    threads.clamp(1, MAX)
}

/// #733: cores the fit cost checks assume when `--threads` is not given. A
/// fixed number, so the default fit resolution does not follow the CPU
/// affinity of the process.
pub const DEFAULT_FIT_COST_CORES: usize = 8;

/// #733: the thread count the fit cost checks use.
#[cfg(feature = "cuda")]
fn fit_cost_cores(cfg: &Config) -> usize {
    if cfg.threads_explicit {
        cfg.threads.max(1)
    } else {
        DEFAULT_FIT_COST_CORES
    }
}

/// #604: the prefix of the error a run returns when `--gpu` was explicit and
/// the device failed after the start-up probe. The CLI maps it to an exit code.
pub const GPU_REQUIRED_PREFIX: &str = "--gpu was requested but the device search failed: ";

/// #604: the one place a device failure after the probe is decided. Under an
/// explicit `--gpu` the run fails; in auto mode the failure is noted and
/// recorded as the backend reason, and the caller continues on the CPU.
#[cfg(feature = "cuda")]
fn gpu_lost(
    cfg: &Config,
    reason: String,
    backend_reason: &mut Option<String>,
) -> Result<(), String> {
    if cfg.gpu_notes {
        eprintln!("# gpu: unavailable ({})", reason);
    }
    if cfg.gpu_required {
        return Err(format!("{}{}", GPU_REQUIRED_PREFIX, reason));
    }
    *backend_reason = Some(reason);
    Ok(())
}

/// #1245: a start-up refusal. `fails_required` marks the refusals that an
/// explicit `--gpu` turns into exit 2 on the CLI; under `gpu_required` they end
/// the run like a lost device. Every other refusal keeps the labelled CPU path.
#[cfg(feature = "cuda")]
fn gpu_refused(
    cfg: &Config,
    reason: &str,
    fails_required: bool,
    backend_reason: &mut Option<String>,
) -> Result<(), String> {
    if fails_required && cfg.gpu_required {
        return Err(format!("{}{}", GPU_REQUIRED_PREFIX, reason));
    }
    if cfg.gpu_notes {
        eprintln!("# gpu: off ({})", reason);
    }
    *backend_reason = Some(reason.to_string());
    Ok(())
}

/// #1089: the `(island, slot)` pairs still pending (`error.is_nan()`), in
/// island then slot order.
#[cfg(feature = "cuda")]
fn pending_slots(islands: &[Vec<Ind>]) -> Vec<(usize, usize)> {
    islands
        .iter()
        .enumerate()
        .flat_map(|(i, pop)| {
            pop.iter()
                .enumerate()
                .filter(|(_, ind)| ind.error.is_nan())
                .map(move |(j, _)| (i, j))
        })
        .collect()
}

/// #1089: the one loss path. Finish a generation on the CPU after a device
/// failure: every slot of `entry` is pending again, gets the exact CPU fit when
/// `refit`, and the exact CPU score on `rows`. A tree the fit made
/// dimension-inconsistent keeps `+inf`.
/// #1078: under `--fit-accept fitness` each fitted slot is compared with its
/// score before the CPU fit. #1142: a slot in `prefit` is
/// compared with its pre-fit tree instead of its current one.
#[cfg(feature = "cuda")]
fn finish_on_cpu(
    islands: &mut [Vec<Ind>],
    entry: &[(usize, usize)],
    rows: &EvalSample,
    cfg: &Config,
    pool: &FallbackPool,
    refit: bool,
    prefit: &[((usize, usize), Ind)],
    counts: Option<&FitAcceptCounts>,
) {
    let train = rows.sample;
    for &(i, j) in entry {
        let ind = &mut islands[i][j];
        ind.set_error(if cfg.accepts_dimensions(&ind.tree) { f64::NAN } else { f64::INFINITY });
    }
    let mut unfitted: Vec<(usize, usize, Ind)> = Vec::new();
    if refit {
        for &(i, j) in entry {
            let ind = &mut islands[i][j];
            if ind.error.is_nan() {
                if cfg.fit_accept == FitAccept::Fitness {
                    // #1142: a slot whose fit ran before the failure is gated against its pre-fit tree.
                    let baseline = prefit.iter().find(|(slot, _)| *slot == (i, j)).map_or(&ind.tree, |(_, pre)| &pre.tree);
                    unfitted.push((i, j, Ind::evaluated(baseline.clone(), rows, cfg)));
                }
                crate::fit::fit_weighted_metric_thresholds(
                    &mut ind.tree,
                    &train.x,
                    &train.y,
                    &train.w,
                    cfg.fit_iters,
                    cfg.metric,
                    cfg.fit_thresholds,
                );
            }
        }
    }
    // #27: re-scoring the pending batch goes through the SoA view.
    // #121: the same bounded worker pool as the per-batch fallback.
    rescore_pending_cpu(islands, rows, cfg, pool);
    for (i, j, mut before) in unfitted {
        before.age = islands[i][j].age;
        before.edit = islands[i][j].edit; // #1079
        let fitted = islands[i][j].clone();
        let moved = expr::structural_hash(&before.tree) != expr::structural_hash(&fitted.tree);
        let (ind, kept) = accept_fit(before, fitted);
        islands[i][j] = ind;
        if let (Some(counts), true) = (counts, moved) {
            counts.record(FitPath::LostBatch, kept);
        }
    }
}

/// #26: score the pending individuals, falling back to the CPU on any error.
///
/// Returns whether the GPU remains usable. On failure the whole pending batch
/// is re-scored by [`Ind::reeval`], so the search continues with correct `f64`
/// numbers and a single visible `# gpu: unavailable (...)` note.
#[cfg(feature = "cuda")]
fn score_generation(
    gpu: &mut Option<GpuSearch>,
    used: &mut bool,
    islands: &mut [Vec<Ind>],
    data: &EvalSample,
    cfg: &Config,
    backend_reason: &mut Option<String>,
    generation: usize,
    dispatcher: &mut crate::dispatch::Dispatcher,
    rows_version: u64, // #500
    counts: Option<&FitAcceptCounts>, // #1117
) -> Result<bool, String> {
    let Some(g) = gpu.as_mut() else {
        return Ok(false);
    };
    g.rows_version = rows_version;
    let entry = pending_slots(islands);
    match g.score(islands, data, cfg, generation, dispatcher, counts) {
        Ok(()) => {
            // #230: a fit-only evaluator scores on the CPU, so it must not make
            // the run claim `backend = gpu`. The device use is reported through
            // `fit_only_device` and the `gpu.fit` counters instead. #290: a
            // native run claims the GPU only when a batch actually ran there;
            // the cost model may have kept every small batch on the CPU.
            // #288: an exact order/rank run is scored on the device too.
            // Preserve a `used` already set by the overlap pipeline: this call
            // only scores the leftovers and must not clear a prior device use.
            *used = *used || (g.claims_device() && (g.device_eval_used || g.device_fit_used));
            Ok(true)
        }
        Err(e) => {
            // #141: the backend report must record the runtime fallback, not
            // just the startup choice.
            gpu_lost(cfg, e, backend_reason)?;
            // #121: keep the fallback pool alive for the rescore below.
            let fallback = g.take_fallback();
            let prefit = g.take_prefit(); // #1142
            *gpu = None;
            finish_on_cpu(islands, &entry, data, cfg, &fallback, defers_fit_to_gpu(cfg, true), &prefit, counts);
            Ok(false)
        }
    }
}

/// #119: score one overlap batch, writing each result into its fixed
/// `(island, slot)` destination. Candidates the kernel cannot compile are left
/// `None` and scored by the normal barrier path afterwards. A CUDA failure is
/// returned to the caller, which stops the GPU and re-scores the whole
/// generation on the CPU.
#[cfg(feature = "cuda")]
fn eval_pipeline_jobs(
    g: &mut GpuSearch,
    jobs: &[PipelineJob],
    generation: usize,
) -> Result<(Vec<usize>, Vec<(f64, DeviceInf, Option<crate::trading::BookSig>)>), String> {
    if generation >= 2 && crate::gpu::injected_fault("pipeline") {
        return Err(format!("{}the pipeline batch", crate::gpu::INJECTED_REFUSAL));
    }
    let mut pop = crate::gpu::Population::new();
    let mut kept: Vec<usize> = Vec::with_capacity(jobs.len());
    let mut pcount: Vec<i32> = Vec::with_capacity(jobs.len());
    for (k, (_, _, tree)) in jobs.iter().enumerate() {
        if pop.add(tree) {
            kept.push(k);
            pcount.push(crate::expr::count_constants(tree) as i32);
        }
    }
    if pop.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    // #121: the overlap path reports the same native/unsupported split as the
    // synchronous path.
    // #131: it also reports the opcodes of the programs actually uploaded.
    let stats = g.stats.entry(generation).or_default();
    stats.generation = generation;
    stats.programs += pop.len();
    stats.native += pop.native();
    stats.fallbacks += pop.unsupported();
    stats.unsupported_programs += pop.unsupported();
    for (name, n) in pop.opcode_usage() {
        *stats.opcodes.entry(name).or_default() += n;
    }
    let objective = g
        .score
        .ok_or_else(|| "pipeline scoring without a native ScoreObjective".to_string())?;
    let batch = g.ev.score_population(&pop, objective, &pcount);
    if batch.ms < 0.0 || !batch.is_consistent() || batch.values.len() != pop.len() {
        return Err("CUDA batch evaluation failed".to_string());
    }
    let books = GpuSearch::kept_books(&mut g.ev, g.pnl_blocks, g.score, pop.len());
    let errs = batch
        .values
        .iter()
        .zip(batch.status.iter())
        .zip(books)
        .map(|((&value, &status), book)| {
            if !status.is_ok() {
                (f64::INFINITY, DeviceInf::Range, None)
            } else if value == f64::INFINITY && objective == crate::metrics::ScoreObjective::LongPnl {
                (value, DeviceInf::TradeFloor, None)
            } else {
                (value, DeviceInf::None, book)
            }
        })
        .collect();
    Ok((kept, errs))
}

#[cfg(feature = "cuda")]
fn score_pipeline_batch(
    jobs: Vec<PipelineJob>,
    gpu: &mut Option<GpuSearch>,
    results: &mut [Vec<Option<PipelineResult>>],
    generation: usize,
    fit: Option<DeviceArm>,
    pending: &mut PipelineFitQueue,
    route: &mut FitRoute,
    tail: &mut PipelineTail,
) -> Result<(), String> {
    let Some(g) = gpu.as_mut() else {
        return Err("pipeline scoring without a GPU evaluator".to_string());
    };
    let offered_hash: Vec<u64> = jobs.iter().map(|(_, _, t)| expr::structural_hash(t)).collect();
    let eval_start = std::time::Instant::now();
    let (kept, errs) = eval_pipeline_jobs(g, &jobs, generation)?;
    g.drain_eval_ms += eval_start.elapsed().as_secs_f64() * 1000.0;
    if !kept.is_empty() {
        // #290: the overlap pipeline is a real device batch too; record it so
        // the route ledger and the backend claim come from what ran.
        g.device_eval_used = true;
    }
    for (&k, &(e, bad, book)) in kept.iter().zip(&errs) {
        let (i, j) = (jobs[k].0, jobs[k].1);
        results[i][j] = Some(PipelineResult {
            error: e,
            nonfinite: bad,
            offered: offered_hash[k],
            tree: None,
            book,
        });
    }
    let Some(arm) = fit else {
        return Ok(());
    };

    // #601: the candidates with constants wait in the queue until a device
    // call is big enough to fill the GPU (`FIT_BATCH_MIN`).
    for (k, mut job) in jobs.into_iter().enumerate() {
        route.fold(&mut job.2);
        match crate::fit::gpu_fit_plan_reason(&job.2, route.settings().thresholds) {
            Err(crate::fit::GpuFitReject::NoConstants) => {}
            plan => pending.push(job, offered_hash[k], plan),
        }
    }
    g.absorb_fit_counts(generation, route.take_counts());
    if pending.planned() >= FIT_BATCH_MIN {
        fit_pipeline_queue(pending, gpu, results, generation, arm, route, tail)?;
    }
    Ok(())
}

/// #601: fit everything the queue holds in one device call, then score the
/// fitted trees. Called when the queue reaches `FIT_BATCH_MIN` planned
/// candidates and once more when the generation's queue closes.
#[cfg(feature = "cuda")]
fn fit_pipeline_queue(
    pending: &mut PipelineFitQueue,
    gpu: &mut Option<GpuSearch>,
    results: &mut [Vec<Option<PipelineResult>>],
    generation: usize,
    arm: DeviceArm,
    route: &mut FitRoute,
    tail: &mut PipelineTail,
) -> Result<(), String> {
    let Some(g) = gpu.as_mut() else {
        return Err("pipeline scoring without a GPU evaluator".to_string());
    };
    let (mut jobs, offered_hash, entries) = pending.take();
    let mut plans: Vec<(usize, crate::fit::GpuFitPlan)> = Vec::new();
    let mut rejects: Vec<(usize, crate::fit::GpuFitReject)> = Vec::new();
    for (k, entry) in entries.into_iter().enumerate() {
        match entry {
            Ok(plan) => plans.push((k, plan)),
            Err(reason) => rejects.push((k, reason)),
        }
    }
    let offered = plans.len() + rejects.len();
    if offered == 0 {
        return Ok(());
    }
    let fit_start = std::time::Instant::now();
    g.fit_attempts += offered;
    {
        let stats = g.stats.entry(generation).or_default();
        stats.generation = generation;
        stats.fit_attempts += offered;
    }
    // #1091: a plan reject carries the label of the synchronous stage.
    for &(k, reason) in &rejects {
        let (i, j, tree) = &jobs[k];
        route.reject(*i, *j, fit_route::PLAN, plan_fallback_cause(reason), tree, offered_hash[k]);
    }
    let mut fitted: Vec<usize> = Vec::new();
    if !plans.is_empty() {
        if generation >= 2 && crate::gpu::injected_fault("pipeline_fit") {
            return Err(format!("{}the pipeline fit", crate::gpu::INJECTED_REFUSAL));
        }
        let fit_device_start = g.ledger_offset_s();
        let mut slots = fit_route::QueueSlots { jobs: &mut jobs, offered: &offered_hash };
        let step = route.fit_on_device(&mut g.ev, arm, &plans, &mut slots, tail.rows, 1);
        // #600: the fit kernel is one device interval on the run clock.
        g.book_fit_kernel(&step, fit_device_start);
        fitted = step.fitted;
    }
    g.absorb_fit_counts(generation, route.take_counts());
    // #958: the exact CPU fits of this call's fallbacks start now, beside the
    // rest of the generation; the barrier joins them in its own order.
    let settings = *route.settings();
    route.submit_early(&mut g.pool_fits(&mut tail.pending, tail.rows, &settings));

    let fit_ms_elapsed = fit_start.elapsed().as_secs_f64() * 1000.0;
    g.fit_host_ms += fit_ms_elapsed;
    g.drain_fit_ms += fit_ms_elapsed;
    if !fitted.is_empty() {
        // #560: score the fitted tree after the post-fit simplify, as the
        // synchronous path does, and hand that tree to the barrier.
        let refit: Vec<PipelineJob> = fitted
            .iter()
            .map(|&k| {
                let (i, j, tree) = &jobs[k];
                (*i, *j, expr::simplify(tree))
            })
            .collect();
        let rescore_start = std::time::Instant::now();
        let (kept2, errs2) = eval_pipeline_jobs(g, &refit, generation)?;
        g.drain_eval_ms += rescore_start.elapsed().as_secs_f64() * 1000.0;
        for (&pos, &(err, bad, book)) in kept2.iter().zip(&errs2) {
            let (i, j, tree) = &refit[pos];
            results[*i][*j] = Some(PipelineResult {
                error: err,
                nonfinite: bad,
                offered: offered_hash[fitted[pos]],
                tree: Some(tree.clone()),
                book,
            });
        }
    }
    Ok(())
}

/// #958: the overlap pipeline's exact CPU fits, started as each device call
/// is read and joined at the generation barrier. `rows` are the rows the
/// barrier refits on.
#[cfg(feature = "cuda")]
struct PipelineTail<'a> {
    rows: &'a Sample,
    pending: PendingTail,
}

/// #1089: the pipeline's loss branch. The results of the failed generation are
/// dropped and every slot that was pending when the overlap
/// began is fitted and scored by the exact CPU arm on the generation's rows.
#[cfg(feature = "cuda")]
fn finish_pipeline_loss(
    islands: &mut [Vec<Ind>],
    results: &mut [Vec<Option<PipelineResult>>],
    rows: &EvalSample,
    cfg: &Config,
    pool: &FallbackPool,
    counts: Option<&FitAcceptCounts>,
) {
    let entry = pending_slots(islands);
    for slots in results.iter_mut() {
        slots.iter_mut().for_each(|r| *r = None);
    }
    finish_on_cpu(islands, &entry, rows, cfg, pool, defers_fit_to_gpu(cfg, true), &[], counts);
}

/// #578: refit the first `--fit-fallback-max` fallbacks of the generation on
/// the CPU in the route's key order, hold the rest, then simplify and score
/// every fallback tree on the device, as `fit_pending` and its re-score do.
/// #958: a fallback whose exact fit started early on the pool takes that
/// result; one past the prefix drops it.
#[cfg(feature = "cuda")]
fn finish_pipeline_fallbacks(
    g: &mut GpuSearch,
    route: &mut FitRoute,
    results: &mut [Vec<Option<PipelineResult>>],
    tail: &mut PipelineTail,
    generation: usize,
) -> Result<(), String> {
    if route.is_empty() {
        return Ok(());
    }
    let settings = *route.settings();
    let start = std::time::Instant::now();
    let done = route.finish(&mut g.pool_fits(&mut tail.pending, tail.rows, &settings));
    g.fit_host_ms += start.elapsed().as_secs_f64() * 1000.0;
    g.book_fallback_seconds(generation, done.overlap_s, done.wait_s, done.workers);
    g.absorb_fit_counts(generation, done.counts);

    let scored: Vec<PipelineJob> = done
        .settled
        .iter()
        .map(|s| (s.island, s.slot, expr::simplify(&s.tree)))
        .collect();
    let (kept, errs) = eval_pipeline_jobs(g, &scored, generation)?;
    for (&pos, &(err, bad, book)) in kept.iter().zip(&errs) {
        let (i, j, tree) = &scored[pos];
        results[*i][*j] = Some(PipelineResult {
            error: err,
            nonfinite: bad,
            offered: done.settled[pos].tag,
            tree: Some(tree.clone()),
            book,
        });
    }
    Ok(())
}

/// #26: whether a run may use the GPU at all.
///
/// Restricted to the single-output, full-sample path with a **native device
/// objective**: multi-output and implicit objectives need more than one
/// prediction per row, `--predictor-samples` changes the rows every generation,
/// and every metric without a native kernel objective would be ranked by a
/// proxy it is not defined on. Each of those keeps the CPU evaluator.
///
/// The native scorers carry the per-row weights, so `--weight` is admitted for
/// every native metric with a weighted form (`metrics::weights_supported`):
/// the regression family and the classification objectives. `maximum` refuses
/// weights.
///
/// #288: the order/rank family and `auc` are `ScoreDispatch::Exact` rows scored
/// by the plan batch entry point; this gate admits them from their measured row
/// floor. Below the floor the **fit** stage is admitted separately by
/// [`rank_fit_only`], which creates a fit-only evaluator (`native_metric =
/// false`) whose every fitness value is scored by the CPU.
#[cfg(feature = "cuda")]
fn gpu_blocker(cfg: &Config, train: &Sample) -> Option<&'static str> {
    if !cfg.fitness.is_metric() {
        return long_pnl_blocker(cfg, train); // #481
    }
    if train.is_multi() {
        return Some("multi-output objective");
    }
    // Weighted rows run on the device only through a native scorer that has a
    // weighted form; every other metric keeps the exact CPU evaluator rather
    // than dropping the weights.
    if !train.w.is_empty() {
        match crate::metrics::native_score_objective(cfg.metric) {
            Some(crate::metrics::ScoreObjective::Maximum) => {
                return Some("weighted rows: maximum has no weighted form");
            }
            Some(_) if crate::metrics::weights_supported(cfg.metric) => {}
            _ => return Some("weighted rows need a native scorer with a weighted form"),
        }
    }
    // #236/#287/#288: a metric may use the device only when the score-dispatch
    // table names a native statistic for it; otherwise the *named* refusal is
    // the reason, and no run can be silently ranked by MSE.
    if let Some(reason) = crate::metrics::score_refusal(cfg.metric) {
        return Some(reason);
    }
    if cfg.metric == crate::metrics::Metric::ImplicitResidual
        && train.y.iter().any(|&v| v != 0.0)
    {
        return Some("implicit_residual needs an all-zero training target");
    }
    // #236: the device differences row r against row r - 1 of the resident
    // sample. A pair list with any other shape (a shuffled split, a group
    // boundary, a row missing from the side) keeps the exact CPU scorer.
    if cfg.metric == crate::metrics::Metric::Slope && slope_pair_mask(train).is_none() {
        return Some("slope pairs are not the consecutive rows of the training sample");
    }
    // A fit subsample keeps only the pairs whose two rows it drew, and those
    // are not its consecutive rows.
    if cfg.metric == crate::metrics::Metric::Slope && effective_fit_rows(cfg, train) > 0 {
        return Some("slope pairs are not the consecutive rows of a --fit-rows/--fit-samples subsample");
    }
    // #288: AUC needs exactly two distinct target values; the label rule is
    // the CPU midpoint rule, so any other target is refused, never collapsed.
    if cfg.metric == crate::metrics::Metric::Auc
        && crate::metrics::classification_target_error(&train.y).is_some()
    {
        return Some("auc needs a two-valued target");
    }
    // #288: below the measured crossover the exact CPU statistic is cheaper
    // than the device launch and sort. The run keeps the CPU scorer (and may
    // still fit constants on the device through the fit-only arm); the reason
    // is named, never silent.
    if let Some(stat) = crate::metrics::ScoreStat::for_metric(cfg.metric) {
        if train.len() < stat.min_rows() {
            return Some(stat.small_sample_reason());
        }
    }
    if subsampling_active(cfg, train) {
        return Some("--predictor-samples changes the rows per generation");
    }
    // #85/#116: the CPU screened path scores offspring on a per-generation
    // subset, which the resident full-sample GPU evaluator cannot represent.
    // The device fit arm instead fits on a fixed subsample and scores every
    // row, so only a run without that arm is refused.
    if effective_fit_rows(cfg, train) > 0 && !defers_fit_to_gpu(cfg, true) {
        return Some(
            "--fit-samples/--fit-rows scores on all rows only with the device fit arm (--fit-strategy gpu)",
        );
    }
    None
}

/// #481: the objective the device ranks candidates by: the long/flat regret
/// under `--fitness pnl`, else the metric's native objective. Every device
/// scoring path (`GpuSearch::score`, the overlap pipeline, the flat postfix
/// arena) reads it through `GpuSearch::score`.
#[cfg(feature = "cuda")]
fn search_score_objective(cfg: &Config) -> Option<crate::metrics::ScoreObjective> {
    match cfg.fitness {
        Fitness::LongPnl(_) => Some(crate::metrics::ScoreObjective::LongPnl),
        Fitness::SavedLongPnl(_) => None,
        Fitness::Metric => crate::metrics::native_score_objective(cfg.metric),
    }
}

/// #481: [`gpu_blocker`] under `--fitness pnl`. The device scores the
/// long/flat regret itself and `--metric` only fits constants, so the metric's
/// score refusals do not apply; what remains are the sample shapes the
/// resident book cannot represent and the fit arm's own row contract.
#[cfg(feature = "cuda")]
fn long_pnl_blocker(cfg: &Config, train: &Sample) -> Option<&'static str> {
    let Some(book) = cfg.fitness.book() else {
        return Some("the long_pnl fitness book was not rebuilt");
    };
    if book.is_masked() && book.band_units() == crate::trading::BandUnits::Sd {
        return Some(crate::gpu::LONG_PNL_MASKED_SD);
    }
    if book.has_layer() {
        return Some("--gate-search is priced on the CPU: the device book carries no gate layer");
    }
    if train.is_multi() {
        return Some("multi-output objective");
    }
    if book.len() != train.len() {
        return Some("the long_pnl fitness book does not cover the training rows");
    }
    if subsampling_active(cfg, train) {
        return Some("--predictor-samples changes the rows per generation");
    }
    if effective_fit_rows(cfg, train) > 0 && !defers_fit_to_gpu(cfg, true) {
        return Some(
            "--fit-samples/--fit-rows scores on all rows only with the device fit arm (--fit-strategy gpu)",
        );
    }
    // #971: the fit context of a fit view holds no slope pair mask.
    if cfg.metric == crate::metrics::Metric::Slope
        && defers_fit_to_gpu(cfg, true)
        && (device_fit_view(cfg, train).is_some()
            || slope_pair_mask(train).is_none()
            || effective_fit_rows(cfg, train) > 0)
    {
        return Some("slope pairs are not the consecutive rows of the device fit sample");
    }
    None
}

/// #508: the slope pair mask of a training sample (see [`slope_pair_mask`]).
#[cfg(feature = "cuda")]
pub(crate) struct SlopePairMask {
    /// `ceil(n / 32)` words, bit `r` set when row `r` pairs with row `r - 1`.
    /// Empty when every row `r >= 1` pairs with its predecessor.
    pub(crate) bits: Vec<u32>,
    pub(crate) pairs: usize,
}

/// #236/#508: the device differences row `r` against row `r - 1` of the
/// resident sample, so the sample's slope pairs must be a set of `[k - 1, k]`
/// pairs with distinct `k` in `1..n`. A missing pair list is the full
/// consecutive set (empty mask). A pair list of any other shape (a shuffled
/// split, a repeated, backward or non-adjacent pair) is `None` and keeps the
/// exact CPU scorer.
#[cfg(feature = "cuda")]
pub(crate) fn slope_pair_mask(train: &Sample) -> Option<SlopePairMask> {
    let Some(pairs) = &train.pairs else {
        return Some(SlopePairMask { bits: Vec::new(), pairs: train.len().saturating_sub(1) });
    };
    let n = train.len();
    let mut bits = vec![0u32; n.div_ceil(32)];
    for &[a, b] in pairs {
        let (a, b) = (a as usize, b as usize);
        if b == 0 || b >= n || a + 1 != b || bits[b / 32] >> (b % 32) & 1 == 1 {
            return None;
        }
        bits[b / 32] |= 1 << (b % 32);
    }
    if n >= 2 && pairs.len() == n - 1 {
        bits.clear();
    }
    Some(SlopePairMask { bits, pairs: pairs.len() })
}

/// #230: `Some(signed)` when the device may run this run's **fit stage only**,
/// even though [`gpu_blocker`] refuses its *scoring* objective.
///
/// The rank family has an exact device fit (squared LM start plus the batched
/// integer rank polish) and no native device scorer yet, so this returns
/// `Some` only when every other blocker already allows the resident full-sample
/// path. The evaluator it authorises has `native_metric = false`: the CPU scores
/// every candidate, and the backend report stays `cpu` with the open-scorer
/// reason.
#[cfg(feature = "cuda")]
fn rank_fit_only_arm(cfg: &Config, train: &Sample) -> Option<bool> {
    let signed = crate::fit::rank_fit_only(cfg.metric)?;
    if !cfg.fit_strategy.defers_to_gpu() || cfg.fit_iters == 0 {
        return None;
    }
    if train.is_multi()
        || !train.w.is_empty()
        || cfg.metric.is_implicit()
        || cfg.metric.is_classification()
        || cfg.metric.is_parameter_aware()
        || subsampling_active(cfg, train)
    {
        return None;
    }
    Some(signed)
}

/// #226/#232: `Some(reason)` when a `--metric median` or `--metric
/// interquartile` run with `--fit-strategy gpu` must keep the exact CPU fit arm
/// for this run.
///
/// The device order-statistic polish is a **fit-only** arm (`native_metric =
/// false`: the evaluator cannot score a median or an interquartile mean), so it
/// reuses the rank arm's gates and adds one measured cost-model check per
/// metric: below [`crate::fit::MEDIAN_GPU_MIN_ROWS`] (median) or
/// [`crate::fit::INTERQUARTILE_GPU_MIN_ROWS`] (interquartile) the per-call
/// latency of the batched selection is not repaid by a small sample, and the
/// CPU polish stays. The reason is recorded in the backend note and the run's
/// `backend_reason`, so a CPU fallback here is labelled, never silent. `None`
/// for a run that is not an order-statistic GPU-fit run at all.
#[cfg(feature = "cuda")]
fn order_stat_fit_only_blocker(cfg: &Config, train: &Sample) -> Option<&'static str> {
    let want = match crate::fit::OrderStat::for_metric(cfg.metric) {
        Some(want) if cfg.fit_strategy.defers_to_gpu() && cfg.fit_iters > 0 => want,
        _ => return None,
    };
    if train.is_multi() {
        return Some("multi-output objective");
    }
    if !train.w.is_empty() {
        return Some("weighted rows");
    }
    if subsampling_active(cfg, train) {
        return Some("--predictor-samples changes the rows per generation");
    }
    let fit_n = device_fit_rows(cfg, train);
    let (worthwhile, why) = match want {
        crate::fit::OrderStat::Median => (
            crate::fit::median_gpu_fit_worthwhile(fit_n, 1, cfg.fit_iters),
            "median fit arm: the sample is too small for the device polish",
        ),
        crate::fit::OrderStat::Interquartile => (
            crate::fit::interquartile_gpu_fit_worthwhile(fit_n, 1, cfg.fit_iters),
            "interquartile fit arm: the sample is too small for the device polish",
        ),
    };
    if !worthwhile {
        return Some(why);
    }
    None
}

/// #227: `Some(reason)` when a `--metric maximum` run with
/// `--fit-strategy gpu` must keep the exact CPU fit arm for this run.
///
/// The device maximum-error polish is a **fit-only** arm (`native_metric =
/// false`: the evaluator cannot score a maximum), so it reuses the rank and
/// order-statistic gates and adds one measured cost-model check: below
/// [`crate::fit::MAXIMUM_GPU_MIN_ROWS`] the per-call latency of the bisection
/// on the error level is not repaid by a small sample, and the CPU polish
/// stays. The reason is recorded in the backend note and the run's
/// `backend_reason`, so this CPU fallback is labelled, never silent. `None`
/// for a run that is not a maximum GPU-fit run at all.
#[cfg(feature = "cuda")]
fn maximum_fit_only_blocker(cfg: &Config, train: &Sample) -> Option<&'static str> {
    if !crate::fit::maximum_fit_only(cfg.metric)
        || !cfg.fit_strategy.defers_to_gpu()
        || cfg.fit_iters == 0
    {
        return None;
    }
    if train.is_multi() {
        return Some("multi-output objective");
    }
    if !train.w.is_empty() {
        return Some("weighted rows");
    }
    if subsampling_active(cfg, train) {
        return Some("--predictor-samples changes the rows per generation");
    }
    if !crate::fit::maximum_gpu_fit_worthwhile(device_fit_rows(cfg, train), 1, cfg.fit_iters) {
        return Some("maximum fit arm: the sample is too small for the device polish");
    }
    None
}

/// The backend this configuration and sample will use in this build
/// (issue #140).
///
/// This mirrors the capability checks in [`run_search`] and is used by the CLI
/// to refuse a backend-changing `--resume` before the search starts. An actual
/// device failure still falls back to the CPU inside the search.
pub fn effective_backend(cfg: &Config, train: &Sample) -> Backend {
    #[cfg(feature = "cuda")]
    {
        if cfg.gpu
            && !matches!(
                std::env::var("RCSR_GPU").as_deref(),
                Ok("0") | Ok("false") | Ok("off") | Ok("no")
            )
            && gpu_blocker(cfg, train).is_none()
        {
            return Backend::Gpu;
        }
    }
    let _ = (cfg, train);
    Backend::Cpu
}

/// #236: the labelled cause a requested GPU run will actually be scored on the
/// CPU, or `None` when the device is usable (or `--gpu` was not requested).
///
/// This is the same decision [`effective_backend`] makes. The CLI prints it in
/// the resource line and records it in the development log, so a run whose
/// objective the kernel cannot score never claims the GPU in its own evidence
/// record.
pub fn backend_blocker_reason(cfg: &Config, train: &Sample) -> Option<&'static str> {
    #[cfg(feature = "cuda")]
    {
        if cfg.gpu
            && !matches!(
                std::env::var("RCSR_GPU").as_deref(),
                Ok("0") | Ok("false") | Ok("off") | Ok("no")
            )
        {
            return gpu_blocker(cfg, train);
        }
    }
    let _ = (cfg, train);
    None
}

/// #230/#234/#288: which device shapes this run can use. One decision shared
/// by the evaluator construction and the memory plan.
#[cfg(feature = "cuda")]
struct GpuPlanShape {
    score_stat: Option<crate::metrics::ScoreStat>,
    /// The exact order/rank scorer runs on the device.
    score_admitted: bool,
    /// The device moves constants only; the CPU scores.
    fit_only: bool,
    logistic_fit: bool,
}

#[cfg(feature = "cuda")]
fn gpu_plan_shape(cfg: &Config, train: &Sample) -> GpuPlanShape {
    let order_stat_blocker = order_stat_fit_only_blocker(cfg, train);
    // #227: `--metric maximum` uses the same fit-only shape with the batched
    // exact maximum-error polish and its own measured cost-model gate.
    let maximum_blocker = maximum_fit_only_blocker(cfg, train);
    // `--no-fit` (or a non-gpu strategy) has nothing to fit on the device,
    // so the fit-only evaluator must not be created for it.
    let order_stat_fit = cfg.fit_strategy.defers_to_gpu()
        && cfg.fit_iters > 0
        && crate::fit::order_stat_fit_only(cfg.metric);
    // #234: `log_loss` has a native *fit* objective (the batched LM
    // kernel) and no native fitness, so it uses the same fit-only shape:
    // the device moves constants, the exact CPU log-loss scores.
    let logistic_fit = cfg.fit_strategy.defers_to_gpu()
        && cfg.fit_iters > 0
        && crate::fit::fit_only_loss(cfg.metric).is_some();
    let maximum_fit = cfg.fit_strategy.defers_to_gpu()
        && cfg.fit_iters > 0
        && crate::fit::maximum_fit_only(cfg.metric);
    // #288: an exact order-statistic/rank metric has a native *scoring*
    // entry point named by the #287 dispatch table, so it is admitted
    // through the same gate as the objective kernel and is not fit-only.
    // #481: under the long/flat fitness the metric only fits, so no exact
    // statistic scores the run.
    let score_stat = crate::metrics::ScoreStat::for_metric(cfg.metric)
        .filter(|_| cfg.fitness.is_metric());
    let score_admitted = score_stat.is_some() && gpu_blocker(cfg, train).is_none();
    // #287: maximum has a native objective, so it is never fit-only.
    let maximum_fit_only = maximum_fit
        && maximum_blocker.is_none()
        && crate::metrics::native_score_objective(cfg.metric).is_none();
    let fit_only = !score_admitted
        && cfg.fitness.is_metric() // #480: the CPU scores the long_pnl fitness
        && (rank_fit_only_arm(cfg, train).is_some()
            || (order_stat_fit && order_stat_blocker.is_none())
            || logistic_fit
            || maximum_fit_only);
    GpuPlanShape {
        score_stat,
        score_admitted,
        fit_only,
        logistic_fit,
    }
}

/// #293: the device memory plan for this run, or `None` when the run does not
/// build a device evaluator or the device cannot be queried.
#[cfg(feature = "cuda")]
pub fn device_plan_for(cfg: &Config, train: &Sample) -> Option<crate::memory::DevicePlan> {
    if !cfg.gpu
        || matches!(
            std::env::var("RCSR_GPU").as_deref(),
            Ok("0") | Ok("false") | Ok("off") | Ok("no")
        )
    {
        return None;
    }
    let shape = gpu_plan_shape(cfg, train);
    if !(shape.score_admitted || shape.fit_only || gpu_blocker(cfg, train).is_none()) {
        return None;
    }
    let n_vars = train.x.first().map(|r| r.len()).unwrap_or(0);
    if train.is_empty() || n_vars == 0 {
        return None;
    }
    let info = crate::gpu::device_info()?;
    let device_fit = cfg.fit_strategy.defers_to_gpu() && cfg.fit_iters > 0;
    // #481: the long/flat scorer reads its book, not the label sign.
    let long_pnl = !cfg.fitness.is_metric();
    let label_sign = (!long_pnl && !shape.score_admitted && !shape.fit_only) || shape.logistic_fit;
    let workload = crate::memory::DeviceWorkload {
        rows: train.len(),
        vars: n_vars,
        candidates: cfg.pop.saturating_mul(cfg.islands.max(1)),
        program_words: crate::genome::width_for(cfg.max_complexity),
        device_fit,
        fit_rows: if device_fit { device_fit_context_rows(cfg, train) } else { 0 },
        stat: shape.score_admitted,
        weights: !train.w.is_empty(),
        label_sign,
        pnl_book: long_pnl,
        pnl_block_ids: cfg.fitness.book().is_some_and(|b| b.blocks() > crate::trading::FITNESS_MAX_BLOCKS),
        check_exact: device_check_book(train, cfg),
    };
    let caps = crate::memory::DeviceCaps::from_env(cfg.gpu_memory);
    Some(crate::memory::device_plan(&workload, &info, &caps))
}

/// #223: resolve the fit arm of a run that did not name one (`Unset`) or named
/// `auto`. Run once before generation 0, never on a resume. The CPU arm it
/// keeps when the device is not admissible is the arm the request names, so a
/// CPU-only run is unchanged.
pub fn resolve_fit_strategy(
    cfg: &Config,
    train: &Sample,
    request: crate::fit::FitRequest,
) -> crate::fit::FitResolution {
    // The device arm is what the run would switch to, so a fit subsample is
    // judged as the device arm fits it.
    let mut probe = cfg.clone();
    probe.fit_strategy = crate::fit::FitStrategy::Gpu;
    let backend_ok = if effective_backend(&probe, train) == Backend::Gpu {
        Ok(())
    } else if !cfg.gpu {
        Err("--cpu/--no-gpu".to_string())
    } else if let Some(why) = backend_blocker_reason(&probe, train) {
        Err(why.to_string())
    } else if cfg!(feature = "cuda") {
        Err("no usable CUDA device".to_string())
    } else {
        Err("built without --features cuda".to_string())
    };
    let memory_ok = fit_memory_check(cfg, train);
    let cost_ok = fit_cost_check(cfg);
    crate::fit::resolve_fit_arm(
        request,
        cfg.metric,
        cfg.fit_iters,
        backend_ok,
        memory_ok,
        cost_ok,
    )
}

#[cfg(feature = "cuda")]
fn fit_memory_check(cfg: &Config, train: &Sample) -> Result<(), String> {
    let mut probe = cfg.clone();
    probe.fit_strategy = crate::fit::FitStrategy::Gpu;
    match device_plan_for(&probe, train) {
        Some(plan) if plan.refusal.as_ref().map_or(false, |r| r.stage == "fit") => {
            Err("device_memory".to_string())
        }
        _ => Ok(()),
    }
}

#[cfg(not(feature = "cuda"))]
fn fit_memory_check(_cfg: &Config, _train: &Sample) -> Result<(), String> {
    Ok(())
}

#[cfg(feature = "cuda")]
fn fit_cost_check(cfg: &Config) -> bool {
    let cores = fit_cost_cores(cfg);
    let full = crate::fit::gpu_fit_op_coverage(&cfg.ops, !expr::current_blocks().is_empty());
    crate::fit::ls_gpu_fit_worthwhile(cfg.islands.max(1), cores, fallback_workers(cores), full)
}

#[cfg(not(feature = "cuda"))]
fn fit_cost_check(_cfg: &Config) -> bool {
    false
}

/// #293: why a device plan cannot run, or `None` when it can. A stat scorer
/// routed to the CPU leaves the run without a device scorer.
#[cfg(feature = "cuda")]
fn plan_blocker(plan: &crate::memory::DevicePlan, gpu_required: bool) -> Option<String> {
    if let Some(reason) = plan.refusal_reason() {
        return Some(reason);
    }
    if plan.workload.stat && plan.stat_route != crate::memory::StageRoute::Device {
        return Some(format!(
            "device_memory: the exact {} scorer needs {} bytes of device memory, budget {} bytes{}",
            "order/rank",
            (plan.workload.rows as u64)
                .saturating_mul(plan.workload.vars as u64 + 1)
                .saturating_mul(4)
                .saturating_add(plan.terms.side_vectors + plan.terms.buffers),
            plan.budget,
            if plan.mode == crate::memory::Residency::Tiled && !gpu_required {
                format!("; the rows stream in tiles of {}, so the scorer runs on the CPU", plan.tile_rows)
            } else {
                String::new()
            }
        ));
    }
    None
}

#[cfg(feature = "cuda")]
fn device_refusal(what: &str) -> String {
    match crate::gpu::last_alloc_failure() {
        Some(bytes) => format!(
            "device_memory: the device refused an allocation of {} bytes{} for {}",
            bytes,
            alloc_tag_note(),
            what
        ),
        None => format!("the device refused {}", what),
    }
}

/// ` (tag cols_f64)` for the most recent refused allocation, or nothing.
#[cfg(feature = "cuda")]
fn alloc_tag_note() -> String {
    match crate::gpu::last_alloc_failure_tag() {
        Some(tag) => format!(" (tag {})", tag),
        None => String::new(),
    }
}

pub fn eval_error(tree: &Node, s: &Sample, metric: Metric) -> f64 {
    // #27: keep the public entry point on the fast path; `--no-simd` goes
    // through a scalar `EvalSample` inside the search.
    eval_error_with(tree, s, metric, true)
}

/// #27: [`eval_error`] with an explicit evaluator choice.
///
/// `simd` compiles the tree once and evaluates whole SoA columns, falling back
/// to the scalar walk when [`crate::eval_soa::compile`] rejects an operator.
/// `simd = false` is exactly the historical per-row [`expr::eval`] walk. Both
/// paths return bit-identical errors for a supported tree; the choice cannot
/// change the search trajectory.
fn eval_error_with(tree: &Node, s: &Sample, metric: Metric, simd: bool) -> f64 {
    let data = EvalSample {
        sample: s,
        cols: if simd {
            Some(crate::eval_soa::columns(&s.x))
        } else {
            None
        },
    };
    eval_error_on(tree, &data, metric)
}

/// #27: a sample plus its SoA transpose.
///
/// The transpose is O(rows × vars) and is paid **once per sample**, not once
/// per candidate: every individual scored on the same table shares it. `cols`
/// is `None` when `--no-simd` asks for the scalar walk.
struct EvalSample<'a> {
    sample: &'a Sample,
    cols: Option<Vec<Vec<f64>>>,
}

impl<'a> EvalSample<'a> {
    fn new(sample: &'a Sample, cfg: &Config) -> Self {
        #[cfg(test)]
        note_transpose();
        EvalSample {
            sample,
            cols: if cfg.simd {
                Some(crate::eval_soa::columns(&sample.x))
            } else {
                None
            },
        }
    }
}

// #133: test-only count of SoA transposes on this thread. The search builds
// these views on the main thread (island threads share the view), so a unit
// test can assert "once per distinct sample" instead of "once per use".
#[cfg(test)]
thread_local! {
    static TRANSPOSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn note_transpose() {
    TRANSPOSES.with(|n| n.set(n.get() + 1));
}

#[cfg(test)]
fn transpose_count() -> usize {
    TRANSPOSES.with(|n| n.get())
}

#[cfg(test)]
fn reset_transpose_count() {
    TRANSPOSES.with(|n| n.set(0));
}

fn eval_error_on(tree: &Node, data: &EvalSample, metric: Metric) -> f64 {
    eval_error_and_descriptor(tree, data, metric, false).0
}

/// #480: [`eval_error_and_descriptor`] under the configured fitness. The long/flat
/// regret reads the same prediction vector the descriptor does.
fn fitness_error_and_descriptor(
    tree: &Node,
    data: &EvalSample,
    cfg: &Config,
    want_descriptor: bool,
) -> (f64, Option<qd::Descriptor>) {
    let (error, descriptor, _, _) = fitness_scored(tree, data, cfg, want_descriptor, false);
    (error, descriptor)
}

/// #1023: [`fitness_error_and_descriptor`] and, when `want_cases` and the
/// regret is finite, the sub-book regrets of the same prediction vector.
/// #1082: the fourth value is the book signature of the regret (`None` under a
/// metric fitness or for a non-finite regret).
#[allow(clippy::type_complexity)]
fn fitness_scored(
    tree: &Node,
    data: &EvalSample,
    cfg: &Config,
    want_descriptor: bool,
    want_cases: bool,
) -> (f64, Option<qd::Descriptor>, Option<std::sync::Arc<[f32]>>, Option<crate::trading::BookSig>) {
    let Some(book) = cfg.fitness.book() else {
        let (error, descriptor) = eval_error_and_descriptor(tree, data, cfg.metric, want_descriptor);
        return (error, descriptor, None, None);
    };
    let s = data.sample;
    if s.is_empty() || s.len() != book.len() {
        debug_assert!(false, "fitness book has {} rows, the sample {}", book.len(), s.len());
        return (f64::INFINITY, None, None, None);
    }
    let nvars = s.x.first().map(Vec::len).unwrap_or(0);
    let run = || with_predictions(tree, data, |pred| {
        // #1084, #1082: the book descriptor and the signature read the
        // reduction that gives the regret.
        let (error, shape, sig) = book.regret_shape_signed(pred);
        let descriptor = if want_descriptor && cfg.qd_descriptor == qd::DescriptorKind::Book {
            Some(qd::book_descriptor(&shape))
        } else {
            want_descriptor.then(|| qd::descriptor_from_prediction(tree, pred, nvars))
        };
        let cases = (want_cases && error.is_finite()).then(|| book.case_errors(pred).into());
        (error, descriptor, cases, sig)
    });
    if book.has_layer() {
        crate::gate_search::with_candidate(tree, run)
    } else {
        run()
    }
}

/// #1084: the configured QD descriptor of `tree` on `data` by one evaluation,
/// for a tree that has none from its scoring pass (device-scored, a random
/// probe, or unknown to the archive). The moments kind is [`qd::descriptor`];
/// the book kind is the scoring path's own book reduction.
fn qd_descriptor_of(tree: &Node, data: &EvalSample, cfg: &Config) -> qd::Descriptor {
    match cfg.qd_descriptor {
        qd::DescriptorKind::Moments => qd::descriptor(tree, data.sample),
        qd::DescriptorKind::Book => fitness_error_and_descriptor(tree, data, cfg, true)
            .1
            .unwrap_or_else(|| qd::book_descriptor(&crate::trading::BookShape::default())),
    }
}

/// #120: score a candidate and, when asked, accumulate its behaviour
/// descriptor from the *same* prediction vector.
///
/// This is the one-pass contract: the scoring reduction already visits every
/// row of `pred`, so the usage count (a tree walk) and the prediction moments
/// (`PredictionStats`) are computed without a second tree evaluation. The QD
/// layer therefore costs the search nothing beyond the statistics themselves
/// on the CPU scoring path.
///
/// Two shapes deliberately have no descriptor: the implicit metric evaluates
/// per row through the gradient (the fallback evaluates once more), and a
/// multi-output objective has one prediction vector per output and keeps its
/// own path. Both are reported by the QD archive's fallback.
fn eval_error_and_descriptor(
    tree: &Node,
    data: &EvalSample,
    metric: Metric,
    want_descriptor: bool,
) -> (f64, Option<qd::Descriptor>) {
    let s = data.sample;
    if s.is_empty() {
        return (f64::INFINITY, None);
    }
    let nvars = s.x.first().map(Vec::len).unwrap_or(0);
    // #14: an implicit metric measures the distance to the level set
    // |f| / ||grad f||. That needs f and its gradient at each row, so it is
    // scored from the tree and the row instead of a prediction vector. Every
    // other metric takes the original path, bit for bit.
    if metric.is_implicit() {
        let error = crate::implicit::score(tree, s, metric);
        let descriptor = want_descriptor.then(|| qd::descriptor(tree, s));
        return (error, descriptor);
    }
    // The parameter count lets the information criteria (AIC/AICc/BIC) work as
    // search metrics; it is ignored by every other metric. The weight vector is
    // empty for an unweighted sample, which takes the identical unweighted path.
    with_predictions(tree, data, |pred| {
        let error = crate::metrics::score_sample(pred, s, metric, expr::count_constants(tree));
        let descriptor = want_descriptor.then(|| qd::descriptor_from_prediction(tree, pred, nvars));
        (error, descriptor)
    })
}

/// #500: rows probed for a non-finite prediction before a full re-score.
const INF_PROBE_ROWS: usize = 2048;

/// #856: a bare constant at or below the book's threshold is flat on every row
/// in f64, so the long/flat book counts no flip and scores `+inf` (fewer flips
/// than `min_trades`); a non-finite constant scores `+inf` as well. The rule
/// reads the CPU arithmetic only: the device value cannot change it.
#[cfg(any(feature = "cuda", test))]
fn constant_is_floored(tree: &Node, train: &Sample, cfg: &Config) -> bool {
    let Some(book) = cfg.fitness.book() else {
        return false;
    };
    tree.op == Op::Const
        && !train.is_multi()
        && book.min_trades() >= 1
        && (!tree.val.is_finite() || !(tree.val > book.threshold()))
}

/// #895: the key of cached column pieces: rows version, sample address, rows.
#[cfg(feature = "cuda")]
type CheckPiecesKey = (u64, usize, usize);

/// #895: the book threshold when an f64 interval bound can settle a device
/// `+inf` slot: a book with `min_trades >= 1` scores `+inf` when no row has a
/// finite prediction above the threshold, and when a prediction is non-finite.
/// The bound runs on this thread, the passes on pool threads; a flush-to-zero
/// mode on either would make an upper bound unsound, so `threads_gradual` must
/// hold for the calling thread and every worker.
#[cfg(any(feature = "cuda", test))]
fn flat_bound_rule(train: &Sample, cfg: &Config, threads_gradual: bool) -> Option<f64> {
    let book = cfg.fitness.book()?;
    (!train.is_multi()
        && !train.is_empty()
        && book.len() == train.len()
        && book.min_trades() >= 1
        && threads_gradual)
    .then(|| book.threshold())
}

/// #1080: whether the run's book lets the device check settle a slot: a
/// single unweighted sample and a book over every row whose value is a function
/// of the enter and stay planes of a finite prediction (no regime mask, no
/// position layer, a band in score units), with a hold the device scorer takes
/// and finite thresholds. Any other book takes the pool pass.
#[cfg(any(feature = "cuda", test))]
fn device_check_book(train: &Sample, cfg: &Config) -> bool {
    cfg.fitness.book().is_some_and(|book| {
        !train.is_multi()
            && !train.is_empty()
            && train.w.is_empty()
            && train.x.len() == train.len()
            && book.len() == train.len()
            && book.masked_rows() == 0
            && !book.has_layer()
            && book.band_units() == crate::trading::BandUnits::Score
            && book.min_hold() <= crate::trading::FITNESS_DEVICE_MAX_HOLD
            && crate::flat_bound::rows::Thresholds::new(book.threshold(), book.band()).is_some()
    })
}

/// #1080: [`device_check_book`] and IEEE underflow on the calling thread and
/// every pool worker: the row intervals bound the CPU value only when no
/// thread flushes subnormals, as for the host flat bound (#895).
#[cfg(any(feature = "cuda", test))]
fn device_check_rule(train: &Sample, cfg: &Config, threads_gradual: bool) -> bool {
    device_check_book(train, cfg) && threads_gradual
}

/// #896: work the early-exit passes of a check batch did.
#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CheckWork {
    /// Passes stopped at a non-finite row.
    early: u64,
    /// Rows evaluated by those passes.
    early_rows: u64,
    /// Flat passes that skipped the book.
    no_book: u64,
}

#[cfg(feature = "cuda")]
impl CheckWork {
    fn add(&mut self, o: CheckWork) {
        self.early += o.early;
        self.early_rows += o.early_rows;
        self.no_book += o.no_book;
    }
}

/// #896: rows evaluated between two scans of a check pass.
#[cfg(any(feature = "cuda", test))]
const CHECK_CHUNK: usize = 16_384;

/// #896: [`score_tree`] for a slot of the device `+inf` check. The same bits,
/// cheaper for a `+inf` result.
#[cfg(test)]
fn score_tree_checked(tree: &Node, data: &EvalSample, cfg: &Config) -> f64 {
    score_tree_checked_work(tree, data, cfg).0
}

/// #896: [`score_tree_checked`] and the work it saved.
#[cfg(test)]
fn score_tree_checked_work(tree: &Node, data: &EvalSample, cfg: &Config) -> (f64, CheckWork) {
    let (error, _, work) = score_tree_checked_signed(tree, data, cfg);
    (error, work)
}

/// #896: [`score_tree`] for a slot of the device `+inf` check and the work it
/// saved; #1082: with the book signature of the error.
///
/// The compiled program and the tile kernel are the ones [`PredBuf::fill`]
/// uses, and every row value depends on its own row only, so a row range gives
/// the bits of the full call. The book and the plain metric read the same
/// buffer through the same functions. A non-finite prediction (#1244: on a row
/// inside the regime mask of a masked book) makes the book
/// score `+inf` (`totals` sets `nonfinite`) and every plain unweighted metric
/// too (`score_with_constants`). With `min_trades >= 1` and no row above the
/// threshold the book counts no flip, so the score is `+inf` without it.
/// Anything else, and every shape this does not model, takes [`score_tree`].
#[cfg(any(feature = "cuda", test))]
fn score_tree_checked_signed(
    tree: &Node,
    data: &EvalSample,
    cfg: &Config,
) -> (f64, Option<crate::trading::BookSig>, CheckWork) {
    let mut work = CheckWork::default();
    let s = data.sample;
    let (Some(cols), Some(program)) = (&data.cols, crate::eval_soa::compile(tree)) else {
        let (error, book) = score_tree_signed(tree, data, cfg);
        return (error, book, work);
    };
    let book = cfg.fitness.book();
    let modelled = !s.is_multi()
        && !s.is_empty()
        && s.x.len() == s.len()
        && s.w.is_empty()
        && match book {
            Some(b) => b.len() == s.len() && !b.has_layer(),
            None => !cfg.metric.is_implicit(),
        };
    if !modelled {
        let (error, book) = score_tree_signed(tree, data, cfg);
        return (error, book, work);
    }
    PRED_BUF.with(|cell| {
        let Ok(mut buf) = cell.try_borrow_mut() else {
            let (error, book) = score_tree_signed(tree, data, cfg);
            return (error, book, CheckWork::default());
        };
        let PredBuf { pred, scratch } = &mut *buf;
        pred.clear();
        pred.resize(s.len(), 0.0);
        let mask = mask_flags(cfg);
        let mut long = false;
        let mut start = 0;
        while start < s.len() {
            let end = (start + CHECK_CHUNK).min(s.len());
            crate::eval_soa::eval_rows_into(&program, cols, start, end, pred, scratch);
            for (k, &p) in pred[start..end].iter().enumerate() {
                if !p.is_finite() && decides(mask, start + k) {
                    work.early = 1;
                    work.early_rows = end as u64;
                    return (f64::INFINITY, None, work);
                }
                long |= book.is_some_and(|b| p > b.threshold());
            }
            start = end;
        }
        let (error, sig) = match book {
            Some(b) if !long && b.min_trades() >= 1 => {
                work.no_book = 1;
                (f64::INFINITY, None)
            }
            Some(b) => b.regret_signed(pred),
            None => (crate::metrics::score_sample(pred, s, cfg.metric, expr::count_constants(tree)), None),
        };
        (error, sig, work)
    })
}

/// #1244: the flags of a regime-masked fitness book; `None` without a mask.
fn mask_flags(cfg: &Config) -> Option<&[u8]> {
    cfg.fitness.book().filter(|b| b.is_masked()).map(|b| b.flags())
}

/// #1244: whether the prediction of row `i` can decide the score: every row
/// without a mask, the rows inside the regime mask with one.
fn decides(mask: Option<&[u8]>, i: usize) -> bool {
    mask.map_or(true, |f| f.get(i).map_or(true, |&b| b & crate::trading::FITNESS_MASK_OFF == 0))
}

/// #500/#589: whether a non-finite prediction in the first rows decides the
/// score. `Some(true)`: the first rows hold one (#1244: on a row inside the
/// regime mask of a masked book), which makes the full score `+inf` for the
/// plain metrics and the P&L book. `Some(false)`: the prefix is finite and the
/// full pass decides. `None`: the score does not follow that rule (implicit,
/// weighted, multi-output), so the full pass always runs.
fn nonfinite_prefix(tree: &Node, data: &EvalSample, cfg: &Config) -> Option<bool> {
    let s = data.sample;
    if s.is_empty()
        || s.is_multi()
        || !s.w.is_empty()
        || (cfg.fitness.book().is_none() && cfg.metric.is_implicit())
    {
        return None;
    }
    let mask = mask_flags(cfg);
    let rows = s.x.len().min(INF_PROBE_ROWS);
    if let Some(cols) = &data.cols {
        if let Some(program) = crate::eval_soa::compile(tree) {
            let mut pred = vec![0.0; rows];
            crate::eval_soa::eval_batch(&program, cols, rows, &mut pred);
            return Some(pred.iter().enumerate().any(|(i, p)| !p.is_finite() && decides(mask, i)));
        }
    }
    Some(s.x.iter().take(rows).enumerate().any(|(i, row)| decides(mask, i) && !eval(tree, row).is_finite()))
}

/// #500: the prefix decides the score and the run keeps no descriptor
/// (`--qd-bins`) that a full re-score would have to rebuild.
fn prefix_is_non_finite(tree: &Node, data: &EvalSample, cfg: &Config) -> bool {
    cfg.qd_bins == 0 && nonfinite_prefix(tree, data, cfg) == Some(true)
}

/// #475: one candidate's prediction vector, owned.
///
/// The fast path compiles the tree once and evaluates all rows in tiles over
/// the sample's cached SoA columns. An unsupported operator anywhere in the
/// tree makes `compile` return `None`, and this call then takes the scalar
/// walk, transparently, for that tree only.
fn predictions(tree: &Node, data: &EvalSample) -> Vec<f64> {
    let mut buf = PredBuf::default();
    buf.fill(tree, data);
    buf.pred
}

/// #475: the prediction buffer and the evaluator scratch of one worker.
#[derive(Default)]
struct PredBuf {
    pred: Vec<f64>,
    scratch: crate::eval_soa::Scratch,
}

impl PredBuf {
    fn fill(&mut self, tree: &Node, data: &EvalSample) {
        let rows = data.sample.x.len();
        #[cfg(test)]
        if self.pred.capacity() < rows {
            PRED_ALLOCS.with(|n| n.set(n.get() + 1));
        }
        if let Some(cols) = &data.cols {
            if let Some(program) = crate::eval_soa::compile(tree) {
                self.pred.clear();
                self.pred.resize(rows, 0.0);
                crate::eval_soa::eval_batch_into(&program, cols, rows, &mut self.pred, &mut self.scratch);
                return;
            }
        }
        self.pred.clear();
        self.pred.extend(data.sample.x.iter().map(|row| eval(tree, row)));
    }
}

thread_local! {
    static PRED_BUF: std::cell::RefCell<PredBuf> = std::cell::RefCell::new(PredBuf::default());
}

#[cfg(test)]
thread_local! {
    static PRED_ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// #475: run `f` on a candidate's predictions, held in this thread's reusable
/// buffer. A nested call on the same thread gets its own buffer.
fn with_predictions<R>(tree: &Node, data: &EvalSample, f: impl FnOnce(&[f64]) -> R) -> R {
    PRED_BUF.with(|cell| match cell.try_borrow_mut() {
        Ok(mut buf) => {
            buf.fill(tree, data);
            f(&buf.pred)
        }
        Err(_) => f(&predictions(tree, data)),
    })
}

/// #14, #117: fit a candidate's constants on the objective its metric actually
/// scores.
///
/// The implicit-derivative metric is scale-free. Fitting `f` against the zero
/// target with ordinary least squares would shrink every multiplicative
/// constant towards zero, collapsing the level set into the trivial `f == 0`;
/// the guard rightly rejects that candidate, so a good shape would be destroyed
/// before it could be scored. In this one case [`crate::implicit::fit`]
/// minimises the signed geometric residual `f / ||grad f||` instead.
///
/// Every explicit metric goes through [`crate::fit::fit_weighted_metric`], which
/// keeps `squared`/AIC/AICc/BIC on the exact historical least-squares path and
/// fits the configured loss for the others (IRLS, logistic IRLS, or a
/// documented coordinate polish for rank/order losses).
///
/// #85: `fit` is the (possibly screening) sample the constants are fitted on;
/// `score` is the sample that will score the candidate. They are the same
/// reference in the default path.
fn fit_constants(
    tree: &mut Node,
    cfg: &Config,
    fit: &Sample,
    score: &Sample,
) -> Option<FitResult> {
    fit_constants_with_iters(tree, cfg, fit, score, cfg.fit_iters)
}

/// #86: [`fit_constants`] with an explicit iteration budget. Carried
/// individuals are warm-started from constants already fitted on the previous
/// subset, so one LM iteration refreshes them on the new rows; offspring keep
/// the full `--fit-iters` budget.
fn fit_constants_with_iters(
    tree: &mut Node,
    cfg: &Config,
    fit: &Sample,
    score: &Sample,
    iters: usize,
) -> Option<FitResult> {
    let same_rows = std::ptr::eq(fit, score) && cfg.fit_view.is_none();
    let full_fit = std::ptr::eq(fit, score);
    let fit = match &cfg.fit_view {
        Some(view) if full_fit => view.as_ref(),
        _ => fit,
    };
    if cfg.metric.is_implicit_derivative() {
        crate::implicit::fit(tree, &fit.x, &fit.w, iters);
        None
    } else {
        // #116: when the CLI resolved a disk-backed source for exactly these
        // training rows, the stream arm reads them group by group instead of
        // the resident `Sample`. This is the same exact f64 sufficient-
        // statistic merge; a read/conditioning failure falls through to the
        // resident strategy below.
        let squared_family = matches!(
            cfg.metric,
            Metric::Squared | Metric::Aic | Metric::Aicc | Metric::Bic
        );
        let full_training_rows = same_rows
            && cfg.fit_samples == 0
            && cfg.fit_rows == 0
            && cfg.predictor_samples.is_none();
        if cfg.fit_strategy == crate::fit::FitStrategy::Stream
            && squared_family
            && full_training_rows
        {
            if let Some(spec) = &cfg.fit_stream_source {
                let source = crate::fit::StoreRows::new(spec.clone());
                if let Some(sse) = crate::fit::fit_stream_source(tree, &source, iters) {
                    return Some(FitResult {
                        sse,
                        hash: expr::structural_hash(tree),
                        same_rows: true,
                    });
                }
            }
        }
        if let (Metric::Slope, Some(pairs)) = (cfg.metric, &fit.pairs) {
            let sse = crate::fit::fit_slope_pairs(tree, &fit.x, &fit.y, pairs, iters);
            return Some(FitResult {
                sse,
                hash: expr::structural_hash(tree),
                same_rows,
            });
        }
        // #116 + #117: strategy and metric together.
        let sse = crate::fit::with_fit_irls(cfg.fit_irls, || {
            crate::fit::fit_weighted_strategy_metric(
                tree,
                &fit.x,
                &fit.y,
                &fit.w,
                iters,
                cfg.fit_strategy,
                cfg.metric,
                cfg.fit_thresholds,
            )
        });
        Some(FitResult {
            sse,
            hash: expr::structural_hash(tree),
            // #85: an SSE fitted on a screening subset is not the score of the
            // full sample, so the reuse below must stay off.
            same_rows,
        })
    }
}

/// #87: the fitter's own value at the constants it wrote back (the residual
/// sum of squares for the squared family, the configured loss otherwise), plus
/// the structural hash of the tree at that moment.
struct FitResult {
    sse: f64,
    hash: u64,
    /// #85: whether the fit used the same rows that will score the candidate.
    same_rows: bool,
}

/// #87: whether `fit`'s SSE is provably the score of `tree` on `train`.
///
/// The fitter sums `Σ (f(xᵢ) − yᵢ)²` in row order; `Metric::Squared` on an
/// unweighted, single-output sample divides the same sum by the row count. A
/// different metric, weights (whose `sqrt(w)` residual squares differently),
/// a multi-output objective, an empty sample, or a simplification that folded
/// anything all keep the ordinary evaluation path.
fn can_reuse_sse(cfg: &Config, train: &EvalSample, fit: &FitResult, hash: u64) -> bool {
    cfg.metric == Metric::Squared
        && cfg.fitness.is_metric() // #480: the SSE is not the long/flat regret
        && fit.same_rows // #85
        && fit.hash == hash
        && fit.sse.is_finite()
        && !train.sample.is_multi()
        && train.sample.w.is_empty()
        && !train.sample.is_empty()
}

#[cfg(test)]
thread_local! {
    /// #85: how many times [`refit_survivor`] reused the fitter's final SSE
    /// instead of scoring the promoted tree again.
    static REFIT_SSE_REUSED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// #15: score a candidate on `s`, dispatching to the shared-shape multi-output
/// objective when more than one target is present. Single-output samples take
/// the SoA/scalar pair in [`eval_error_on`].
// #27: `data` carries the evaluator choice and the cached SoA columns; the
// multi-output path has its own per-output fit/metric and keeps its existing
// scalar walk.
fn score_tree(tree: &Node, data: &EvalSample, cfg: &Config) -> f64 {
    score_tree_signed(tree, data, cfg).0
}

/// #1082: [`score_tree`] and the book signature of its error.
fn score_tree_signed(tree: &Node, data: &EvalSample, cfg: &Config) -> (f64, Option<crate::trading::BookSig>) {
    if data.sample.is_multi() {
        (multi::combined_error(tree, data.sample, cfg.metric, cfg.fit_iters), None)
    } else {
        let (error, _, _, book) = fitness_scored(tree, data, cfg, false, false);
        (error, book)
    }
}

/// #86: the largest fraction of the training rows a screened generation must
/// save before the subset is activated, as `NUM / DEN` = 3/5.
///
/// The fitter-only break-even `(24 - 1/G) / 25 ~ 0.96` assumed that only the
/// scoring sweep was saved for the carried population. Refitting those
/// individuals (one warm-started LM iteration plus the four-iteration polish,
/// about six sweeps) changes the model to roughly `(26 + 6) m` against `26 n`
/// per generation, i.e. `m/n < 0.81` before the per-generation sample rebuild
/// and the extra final archive pass. On `w2.csv` (1500 train rows, 10
/// generations, `--fit-iters 8`) `900/1500 = 0.60` still wins but `1000/1500 =
/// 0.67` is slower than full data, so the measured rule is 3/5. `750/1500`
/// stays active; `1400/1500` is widened to the full sample.
const PREDICTOR_BREAK_EVEN_NUM: usize = 3;
const PREDICTOR_BREAK_EVEN_DEN: usize = 5;

/// #86: the effective per-generation subset size, or `None` when the full
/// training sample must be used.
///
/// `n >= train.len()` is an exact no-op (the full sample, original order,
/// bit-identical to leaving the option unset). A request above the measured
/// break-even is widened to the full sample for the same reason, with a note
/// printed by the CLI; this keeps the near-full regime from being a
/// pessimization while still accepting the measured wins at 750/1500 and below.
pub fn effective_predictor_samples(cfg: &Config, train: &Sample) -> Option<usize> {
    let requested = cfg.predictor_samples?;
    let rows = train.len();
    // The CLI rejects values below 2; a direct `Config` sees them as "off"
    // rather than as a one-row sample.
    if rows == 0 || requested < 2 || requested >= rows {
        return None;
    }
    if requested * PREDICTOR_BREAK_EVEN_DEN > rows * PREDICTOR_BREAK_EVEN_NUM {
        return None;
    }
    Some(requested)
}

/// True when candidate scoring should use a per-generation subset of the
/// training rows.
fn subsampling_active(cfg: &Config, train: &Sample) -> bool {
    effective_predictor_samples(cfg, train).is_some()
}

/// Seed of the dedicated RNG stream for one generation's row subset.
///
/// Kept separate from every other RNG in the engine: turning subsampling on or
/// off therefore changes only how candidates are scored, never the search's own
/// mutation, crossover or restart decisions.
fn subset_seed(seed: u32, generation: usize) -> u32 {
    seed ^ 0x9E37_79B9u32.wrapping_mul((generation as u32).wrapping_add(0x7F4A_7C15))
}

/// Draw `n` distinct row indices from `0 .. rows` without replacement.
///
/// The subset is a pure function of `(seed, generation)`: the same arguments
/// always return the same sorted indices, and consecutive generations draw a
/// fresh subset. A partial Fisher–Yates shuffle keeps the cost at O(n) in the
/// number of rows actually scored.
///
/// This is public so the sampling contract (distinct rows, deterministic for a
/// given seed and generation) can be tested directly.
pub fn generation_subset(rows: usize, n: usize, seed: u32, generation: usize) -> Vec<usize> {
    let n = n.min(rows);
    if n == 0 {
        return Vec::new();
    }
    let mut idx: Vec<usize> = (0..rows).collect();
    let mut rng = Mt::new(subset_seed(seed, generation));
    for i in (rows - n..rows).rev() {
        let j = rng.usize_below(i + 1);
        idx.swap(i, j);
    }
    let mut chosen = idx[rows - n..].to_vec();
    chosen.sort_unstable();
    chosen
}

/// Copy the rows named by `idx` into a fresh sample, preserving their order.
fn subset_sample(train: &Sample, idx: &[usize]) -> Sample {
    Sample {
        x: idx.iter().map(|&i| train.x[i].clone()).collect(),
        y: idx.iter().map(|&i| train.y[i]).collect(),
        w: if train.w.is_empty() {
            Vec::new()
        } else {
            idx.iter().map(|&i| train.w[i]).collect()
        },
        // #15: subset every output column, not just the first, so a
        // multi-output generation scores the same rows for every target.
        ys: if train.ys.is_empty() {
            Vec::new()
        } else {
            train
                .ys
                .iter()
                .map(|col| idx.iter().map(|&i| col[i]).collect())
                .collect()
        },
        pairs: train.pairs.as_ref().map(|pairs| {
            let mut at = vec![u32::MAX; train.len()];
            for (k, &i) in idx.iter().enumerate() {
                at[i] = k as u32;
            }
            pairs
                .iter()
                .filter_map(|&[a, b]| {
                    let (a, b) = (at[a as usize], at[b as usize]);
                    (a != u32::MAX && b != u32::MAX).then_some([a, b])
                })
                .collect()
        }),
    }
}

/// Build the sample a generation evolves on, or `None` when the full training
/// sample must be used. The caller passes the full sample in that case, which
/// preserves the original row order and floating-point summation.
fn training_for_generation(cfg: &Config, train: &Sample, generation: usize) -> Option<Sample> {
    // #86: use the effective size, not the raw request, so a near-full request
    // resolves to the full sample here as well.
    let n = effective_predictor_samples(cfg, train)?;
    let idx = generation_subset(train.len(), n, cfg.seed, generation);
    Some(subset_sample(train, &idx))
}

/// #85: salt that separates the screening stream from `--predictor-samples`
/// (and from every other RNG), so asking for a fit subset never changes which
/// rows a generation is scored on.
const FIT_SUBSET_SALT: u32 = 0x85F1_7A5B;

/// #948: the rows constants are fitted on and drawn from.
fn fit_base<'a>(cfg: &'a Config, sample: &'a Sample) -> &'a Sample {
    cfg.fit_view.as_deref().unwrap_or(sample)
}

/// #85/#116: rows requested for the fit screen. `--fit-rows` takes precedence
/// when both are set (the CLI says so), and both ignore a request at or above
/// the sample size so that `--fit-rows N` with `N >= train` is an exact full
/// fit.
fn effective_fit_rows(cfg: &Config, sample: &Sample) -> usize {
    let request = if cfg.fit_rows >= 2 {
        cfg.fit_rows
    } else {
        cfg.fit_samples
    };
    if cfg.fit_iters == 0 || request < 2 || request >= fit_base(cfg, sample).len() {
        0
    } else {
        request
    }
}

/// #602: fit subsample size used when the training rows exceed
/// [`DEFAULT_FIT_ROWS_ABOVE`] and the user gave no `--fit-rows`.
pub const DEFAULT_FIT_ROWS: usize = 65_536;
/// #602: the default applies when the training rows exceed this count.
pub const DEFAULT_FIT_ROWS_ABOVE: usize = 4 * DEFAULT_FIT_ROWS;

/// #602: the pure threshold rule of the default fit subsample.
pub fn default_fit_rows_for(train_rows: usize, device_fit: bool) -> Option<usize> {
    (device_fit && train_rows > DEFAULT_FIT_ROWS_ABOVE).then_some(DEFAULT_FIT_ROWS)
}

/// #602: the fit subsample a run takes when `--fit-rows` is absent: the device
/// fit arm on a large training set. `None` keeps the full-row fit. The run
/// must stay on the GPU with the subsample set, exactly as for an explicit flag.
pub fn default_fit_rows(cfg: &Config, train: &Sample) -> Option<usize> {
    if cfg.fit_rows != 0 || cfg.fit_samples != 0 || cfg.fit_iters == 0 {
        return None;
    }
    let rows = default_fit_rows_for(train.len(), defers_fit_to_gpu(cfg, true))?;
    if effective_backend(cfg, train) != Backend::Gpu {
        return None;
    }
    let mut with_rows = cfg.clone();
    with_rows.fit_rows = rows;
    (effective_backend(&with_rows, train) == Backend::Gpu).then_some(rows)
}

/// Rows the device fit arm sees: the fixed fit subsample when one is requested,
/// every fit row otherwise. Scoring always uses every row.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn device_fit_rows(cfg: &Config, sample: &Sample) -> usize {
    match effective_fit_rows(cfg, sample) {
        0 => fit_base(cfg, sample).len(),
        n => n,
    }
}

/// #971: the fit rows when the training sample also holds book rows without a
/// fit label. The device fits them in their own context; `None` fits on the
/// scoring rows.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn device_fit_view<'a>(cfg: &'a Config, sample: &Sample) -> Option<&'a Sample> {
    cfg.fit_view.as_deref().filter(|view| view.len() < sample.len())
}

/// #971: rows of the device fit context when it is not the scoring context: the
/// fixed fit subsample, else the fit view; `0` fits on the scoring rows.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn device_fit_context_rows(cfg: &Config, sample: &Sample) -> usize {
    match effective_fit_rows(cfg, sample) {
        0 => device_fit_view(cfg, sample).map_or(0, |view| view.len()),
        n => n,
    }
}

/// True when a requested fit subsample is fitted on the device (fixed rows,
/// uploaded once) while the evaluator scores every row.
fn fit_subsample_on_device(cfg: &Config, sample: &Sample) -> bool {
    effective_fit_rows(cfg, sample) > 0 && defers_fit_to_gpu(cfg, true)
}

/// The fixed row indices of the device fit subsample, ascending.
fn device_fit_indices(cfg: &Config, sample: &Sample) -> Vec<usize> {
    generation_subset(
        fit_base(cfg, sample).len(),
        effective_fit_rows(cfg, sample),
        cfg.seed ^ FIT_SUBSET_SALT,
        0,
    )
}

/// FNV-1a over the little-endian `u64` row indices.
fn subsample_hash(indices: &[usize]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &i in indices {
        for b in (i as u64).to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// The run's fit subsample as `(rows, hash, fixed)`, or `None` for a full fit.
/// `fixed` is true when the device arm fits the same rows for the whole run.
/// The CPU screened path draws a fresh subset each generation, so its hash is
/// that of generation 0.
pub fn fit_subsample_record(cfg: &Config, sample: &Sample) -> Option<(usize, u64, bool)> {
    let rows = effective_fit_rows(cfg, sample);
    if rows == 0 {
        return None;
    }
    let fixed =
        effective_backend(cfg, sample) == Backend::Gpu && fit_subsample_on_device(cfg, sample);
    let draw = device_fit_indices(cfg, sample);
    Some((rows, subsample_hash(&draw), fixed))
}

/// #169: why an admitted candidate still needed the exact CPU fit arm.
///
/// The labels are stable: they appear in `gpu.fit.fallback_by_cause`, in each
/// generation's ledger and in `--fit-report`/docs. Structural rejections are
/// grouped into `unsupported_plan` except the explicit `p > 20` cap, which has
/// its own label because it is the only limit the kernel could lift.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FitFallbackCause {
    /// No analytic GPU derivative, too many nodes, shared block constants, or
    /// no constants at all.
    UnsupportedPlan,
    /// Fewer than `32p` rows, so the normal-equation system is underdetermined.
    TooFewRows,
    /// More than [`crate::fit::GPU_FIT_MAX_CONSTANTS`] constants (`p > 20`).
    TooManyConstants,
    /// #229/#222/#234: the metric has no native device fit objective (only
    /// `squared`, `log_squashed`, `absolute` and the fit-only `log_loss` do),
    /// so the exact CPU arm owns the fit.
    MetricNotNative,
    /// The kernel's conditioning gate rejected the normal equations (status 1).
    IllConditioned,
    /// A non-finite value, derivative or residual (status 2).
    NonFinite,
    /// The CUDA fit launch failed; the whole batch went to the CPU.
    Launch,
    /// #230: the device rank stage declined (allocation, launch or an
    /// inconsistent score) and the exact CPU rank arm took over.
    RankDeclined,
    /// #226: the device median stage declined (allocation, launch or an
    /// inconsistent score) and the exact CPU median arm took over.
    MedianDeclined,
    /// #232: the device interquartile stage declined (allocation, launch or an
    /// inconsistent score) and the exact CPU interquartile arm took over.
    InterquartileDeclined,
    /// #234: the fit sample holds one class, so the unconstrained log-loss has
    /// no finite minimiser. The exact CPU arm keeps the candidate rather than
    /// fitting a sign no row supports.
    SingleClass,
    /// #234: the kernel's log-loss constants scored strictly worse than the
    /// starting constants in exact `f64` `log_loss`, so the start was kept.
    LogLossWorse,
    /// #393: the exact gate judged the device proposal on the configured metric
    /// and it scored worse (or non-finite) than the starting constants, so the
    /// start was kept and the exact CPU arm refits.
    Worse,
    /// #393: `signed` only. No constant can move the mean, so the proposal has
    /// no justification on the bias; the exact CPU arm refits.
    NotIdentifiable,
    /// A correlation tree that is affine in every constant has a global closed
    /// form (weighted least squares). It is a route, not a failure: the CPU arm
    /// solves it directly and the device never sees it.
    AffineClosedForm,
    /// #227: the device maximum-error stage declined (allocation, launch or an
    /// inconsistent scan) and the exact CPU maximum arm took over.
    MaximumDeclined,
    /// #290: the measured dispatch model predicted the CPU as cheaper for this
    /// candidate's fit shape. This is a policy route, not an arithmetic
    /// failure, and it carries its own label so it is never confused with
    /// `ill_conditioned` or `non_finite`.
    DispatchCost,
    /// #936: the LM kernel finished rank deficient (status 4); the exact CPU
    /// fit decides, because the device optimum can sit above the CPU one.
    RankDeficient,
    /// #936: the LM kernel returned its last iterate after a failed step
    /// (status 5); the exact CPU fit decides.
    RecoveredIterate,
    /// #936: the f32 start was non-finite while the f64 start is finite
    /// (status 7); the exact CPU fit decides.
    NonFiniteStart,
    /// #959: the squared-loss polish rejected an undamped step whose model
    /// predicted a drop above `1e-3` of the loss (status 9), so the answer is
    /// not a stationary point; the exact CPU fit decides.
    Unconverged,
    /// #1024: the tree has a comparison or `if` threshold constant and
    /// `--fit-thresholds` is on, so the exact CPU arm fits it.
    ThresholdConstant,
}

impl FitFallbackCause {
    /// Every cause, in reporting order.
    pub const ALL: [FitFallbackCause; 22] = [
        FitFallbackCause::UnsupportedPlan,
        FitFallbackCause::TooFewRows,
        FitFallbackCause::TooManyConstants,
        FitFallbackCause::MetricNotNative,
        FitFallbackCause::IllConditioned,
        FitFallbackCause::NonFinite,
        FitFallbackCause::Launch,
        FitFallbackCause::RankDeclined,
        FitFallbackCause::MedianDeclined,
        FitFallbackCause::InterquartileDeclined,
        FitFallbackCause::SingleClass,
        FitFallbackCause::LogLossWorse,
        FitFallbackCause::MaximumDeclined,
        FitFallbackCause::DispatchCost,
        FitFallbackCause::Worse,
        FitFallbackCause::NotIdentifiable,
        FitFallbackCause::AffineClosedForm,
        FitFallbackCause::RankDeficient,
        FitFallbackCause::RecoveredIterate,
        FitFallbackCause::NonFiniteStart,
        FitFallbackCause::Unconverged,
        FitFallbackCause::ThresholdConstant,
    ];

    /// Stable JSON label.
    pub fn label(self) -> &'static str {
        match self {
            FitFallbackCause::UnsupportedPlan => "unsupported_plan",
            FitFallbackCause::TooFewRows => "too_few_rows",
            FitFallbackCause::TooManyConstants => "too_many_constants",
            FitFallbackCause::MetricNotNative => "metric_not_native",
            FitFallbackCause::IllConditioned => "ill_conditioned",
            FitFallbackCause::NonFinite => "non_finite",
            FitFallbackCause::Launch => "launch",
            FitFallbackCause::RankDeclined => "rank_declined",
            FitFallbackCause::MedianDeclined => "median_declined",
            FitFallbackCause::InterquartileDeclined => "interquartile_declined",
            FitFallbackCause::SingleClass => "single_class",
            FitFallbackCause::LogLossWorse => "log_loss_worse",
            FitFallbackCause::MaximumDeclined => "maximum_declined",
            FitFallbackCause::DispatchCost => "dispatch_cost",
            FitFallbackCause::Worse => "worse",
            FitFallbackCause::NotIdentifiable => "not_identifiable",
            FitFallbackCause::AffineClosedForm => "affine_closed_form",
            FitFallbackCause::RankDeficient => "rank_deficient",
            FitFallbackCause::RecoveredIterate => "recovered_iterate",
            FitFallbackCause::NonFiniteStart => "non_finite_start",
            FitFallbackCause::Unconverged => "unconverged",
            FitFallbackCause::ThresholdConstant => "threshold_constant",
        }
    }
}

/// #453: the outcome of planning one fit batch.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct FitBatch {
    /// Candidates the device will fit together.
    jobs: Vec<(usize, usize, crate::fit::GpuFitPlan)>,
    /// The batch decision; `None` when no candidate passed the row floor.
    decision: Option<crate::dispatch::Decision>,
    /// Workload bytes of the batch decision.
    bytes: u64,
    /// Candidates refused, with the cause each reports: the row floor first,
    /// then the dispatcher's refusal of the rest of the batch.
    refused: Vec<(usize, usize, FitFallbackCause)>,
    /// #1091: `refused[..floor]` are the row-floor refusals.
    floor: usize,
}

/// #453: plan the fit stage once for the whole batch.
///
/// Each candidate keeps its structural row floor (`32 * nconst` rows). The
/// candidates that pass it form one workload of `W` fits with the largest
/// constant count, because the device runs them as one launch with one
/// transfer. The decision applies to every candidate in the batch.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn plan_fit_batch(
    dispatcher: &mut crate::dispatch::Dispatcher,
    rows: usize,
    sweeps: usize,
    loss: Option<crate::fit::DeviceLoss>,
    plans: Vec<(usize, usize, crate::fit::GpuFitPlan)>,
) -> FitBatch {
    let mut refused = Vec::new();
    let mut valid = Vec::with_capacity(plans.len());
    for (i, j, plan) in plans {
        if rows < 32 * plan.nconst {
            refused.push((i, j, FitFallbackCause::TooFewRows));
        } else {
            valid.push((i, j, plan));
        }
    }
    let floor = refused.len();
    if valid.is_empty() {
        return FitBatch { jobs: valid, decision: None, bytes: 0, refused, floor };
    }
    let widest = valid.iter().map(|(_, _, p)| p.nconst).max().unwrap_or(1);
    let workload = crate::dispatch::Workload::fit(valid.len(), rows, widest, sweeps)
        .with_min_rows(32 * widest);
    let workload = match loss {
        Some(loss) => workload.with_objective(loss),
        None => workload,
    };
    let decision = dispatcher.plan(crate::dispatch::Stage::Fit, &workload);
    if decision.route == crate::dispatch::Route::Device {
        return FitBatch { jobs: valid, decision: Some(decision), bytes: workload.bytes, refused, floor };
    }
    // A cost-model refusal is a policy route, not an arithmetic fallback:
    // label it `dispatch_cost`.
    let cause = match decision.reason {
        crate::dispatch::Reason::TooFewRows => FitFallbackCause::TooFewRows,
        crate::dispatch::Reason::TooManyConstants => FitFallbackCause::TooManyConstants,
        crate::dispatch::Reason::UnsupportedPlan => FitFallbackCause::UnsupportedPlan,
        _ => FitFallbackCause::DispatchCost,
    };
    refused.extend(valid.iter().map(|(i, j, _)| (*i, *j, cause)));
    dispatcher.record(decision, 0.0, valid.len(), workload.bytes);
    FitBatch { jobs: Vec::new(), decision: Some(decision), bytes: workload.bytes, refused, floor }
}

/// #169: map a structural fit-plan rejection to its reported cause.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn plan_fallback_cause(reason: crate::fit::GpuFitReject) -> FitFallbackCause {
    match reason {
        crate::fit::GpuFitReject::TooManyConstants => FitFallbackCause::TooManyConstants,
        crate::fit::GpuFitReject::ThresholdConstant => FitFallbackCause::ThresholdConstant,
        _ => FitFallbackCause::UnsupportedPlan,
    }
}

/// #286: the label a finite, device-handled fit carries in the ledger.
///
/// These statuses are **not** fallbacks: the exact CPU finalist refit still
/// owns every reported number, and the search's post-fit re-score owns
/// selection. Status 0 is the unlabelled success and returns `None`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn gpu_status_label(status: i32) -> Option<&'static str> {
    match status {
        4 => Some("rank_deficient"),
        5 => Some("recovered"),
        6 => Some("no_improvement"),
        7 => Some("start_unusable"),
        8 => Some("recovered_skipped"),
        9 => Some("unconverged"),
        _ => None,
    }
}

/// #936: the LM kernel statuses whose result is not kept: 4 (rank deficient),
/// 5 (recovered last iterate), 7 (non-finite f32 start) and (#959) 9
/// (unconverged). The exact CPU fit refits them from the starting constants.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn tail_status_cause(status: i32) -> Option<FitFallbackCause> {
    match status {
        4 => Some(FitFallbackCause::RankDeficient),
        5 => Some(FitFallbackCause::RecoveredIterate),
        7 => Some(FitFallbackCause::NonFiniteStart),
        9 => Some(FitFallbackCause::Unconverged),
        _ => None,
    }
}

/// #169: map the kernel's runtime status to its reported cause.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn status_fallback_cause(status: i32) -> FitFallbackCause {
    match status {
        1 => FitFallbackCause::IllConditioned,
        2 => FitFallbackCause::NonFinite,
        3 => FitFallbackCause::RankDeclined,
        _ => FitFallbackCause::UnsupportedPlan,
    }
}

/// #226/#232: the order-statistic arm's status 3 is its own labelled cause, so
/// a declined median polish is never reported as a declined rank polish, and a
/// declined interquartile polish is never reported as a declined median one.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn order_stat_status_fallback_cause(
    status: i32,
    want: crate::fit::OrderStat,
) -> FitFallbackCause {
    match status {
        1 => FitFallbackCause::IllConditioned,
        2 => FitFallbackCause::NonFinite,
        3 => match want {
            crate::fit::OrderStat::Median => FitFallbackCause::MedianDeclined,
            crate::fit::OrderStat::Interquartile => FitFallbackCause::InterquartileDeclined,
        },
        _ => FitFallbackCause::UnsupportedPlan,
    }
}

/// #227: the maximum arm's status 3 is its own labelled cause, so a declined
/// minimax polish is never reported as a declined rank or order-statistic one.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn maximum_status_fallback_cause(status: i32) -> FitFallbackCause {
    match status {
        1 => FitFallbackCause::IllConditioned,
        2 => FitFallbackCause::NonFinite,
        3 => FitFallbackCause::MaximumDeclined,
        _ => FitFallbackCause::UnsupportedPlan,
    }
}

/// #169: training size at which the seed-constant screen stops paying for
/// itself.
///
/// Below this many rows the screen is a useful proxy: it ranks offspring by
/// their inherited/parent-fitted constants, which is close to what the LM will
/// produce, and cutting the fitted fraction keeps the fit volume down. At
/// `N >= 1 048 576` the same screen becomes almost uninformative while the
/// exact CPU fit dominates the generation: the 3.9M hourly probe admitted only
/// `pop/4` and reached best error 0.4753 against 0.1612 for the exact arm at
/// equal evaluations. Widening admission to every candidate with constants
/// restores the exact arm's fit coverage; the batched kernel is still 17-25x
/// faster per candidate, so the arm remains a speed-up. The threshold is a row
/// count, never a timing measurement, so the admission set stays reproducible.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) const WIDE_ADMISSION_ROWS: usize = 1 << 20;

/// #393: the CPU path simplifies the tree and recomputes its complexity after a
/// fit (`evolve_island`). `fit_pending` calls this for every candidate whose
/// constants a device fit or a CPU fallback replaced, so tie-breaks and the
/// in-search archive see the fitted tree; the overlap pipeline simplifies before
/// it scores (`score_pipeline_batch`). A candidate the dimensional filter
/// rejects keeps an infinite error, as in [`Ind::pending`].
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn refresh_after_fit(ind: &mut Ind, cfg: &Config) {
    ind.tree = expr::simplify(&ind.tree);
    ind.complexity = cfg.complexity_model.complexity(&ind.tree);
    if !cfg.accepts_dimensions(&ind.tree) {
        ind.error = f64::INFINITY;
        ind.book = None;
    }
}

/// #393: true when every candidate with constants is fitted: the row count is at
/// or above [`WIDE_ADMISSION_ROWS`], or the metric is gated and fitted by the CPU
/// arm on every candidate ([`crate::fit::admits_every_candidate`]).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn wide_admission(metric: Metric, train_rows: usize) -> bool {
    train_rows >= WIDE_ADMISSION_ROWS || crate::fit::admits_every_candidate(metric)
}

/// #223: true when this run's deferred fit admits every candidate with
/// constants: wide rows, a gated metric or a resolved `All` admission.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn admits_all(cfg: &Config, train_rows: usize) -> bool {
    wide_admission(cfg.metric, train_rows) || cfg.fit_admission == crate::fit::FitAdmission::All
}

/// #169: how many offspring of one island are admitted to the fitted LM batch.
///
/// Below [`WIDE_ADMISSION_ROWS`] the fixed fraction `pop/4` is floored at 32 so
/// a small island still admits the candidates the kernel is best at, and capped
/// at the island size so the default and the tiny test configurations are exact
/// no-ops. At and above the threshold every candidate with constants is
/// admitted, because the seed-constant screen no longer predicts the fitted
/// ranking well enough to leave three quarters of the offspring unfitted (the
/// 3.9M hourly cell failed its quality gate that way). The choice uses only the
/// population size and the row count, never timing, so it is reproducible.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn admission_count(island_pop: usize, wide: bool) -> usize {
    if wide {
        return island_pop.max(1);
    }
    ((island_pop / 4).max(32)).min(island_pop).max(1)
}

/// #169: deterministic admission of pending offspring to the fitted LM batch.
///
/// Every pending (`error.is_nan()`) individual is screened with its seed
/// constants first. Per island, the best `admission_count(island_pop,
/// wide)` are promoted; ties break on complexity and then on the
/// population index, so the set depends only on the screened errors, the row
/// count and the fixed island/population order. Non-promoted offspring keep
/// their screening score. When `wide` is set (see [`wide_admission`]) every
/// candidate with constants is promoted, so the screen can only exclude trees
/// that have nothing to fit.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn select_promoted(
    islands: &[Vec<Ind>],
    pending: &[(usize, usize)],
    wide: bool,
) -> Vec<(usize, usize)> {
    let mut promoted = Vec::with_capacity(pending.len());
    for (i, pop) in islands.iter().enumerate() {
        let mut ranked: Vec<(usize, f64, f64)> = pending
            .iter()
            .filter(|(island, _)| *island == i)
            .map(|&(_, j)| (j, pop[j].error, pop[j].complexity))
            // #169: a candidate with no constants has nothing to fit. Keep its
            // screening score and do not spend an admission slot or bill a
            // meaningless CPU fallback for it.
            .filter(|&(j, _, _)| !crate::fit::has_no_fit_constants(&pop[j].tree))
            .collect();
        ranked.sort_by(|a, b| {
            crate::error_order::cmp_error(a.1, b.1)
                .then(
                    a.2.partial_cmp(&b.2)
                        .unwrap_or(std::cmp::Ordering::Equal),
                )
                .then(a.0.cmp(&b.0))
        });
        let take = admission_count(pop.len(), wide).min(ranked.len());
        promoted.extend(ranked[..take].iter().map(|&(j, _, _)| (i, j)));
    }
    // Fitting order is deterministic; the candidates are independent, but a
    // stable order keeps the ledger and any debugging output reproducible.
    promoted.sort_unstable();
    promoted
}

/// #169: true when this generation's offspring are left unfitted for the
/// batched GPU LM arm. The kernel minimises one objective per launch, so only a
/// metric with a native device objective qualifies (#229: `squared`, the
/// information criteria via [`Metric::is_least_squares`], and `log_squashed`
/// with its IRLS weights; #222: `absolute` with L1/IRLS weights and true-MAE
/// acceptance); every other configuration keeps the CPU fit path it had before.
///
/// #228: `signed` is deliberately not deferred — [`crate::fit::fit_loss`] is
/// `None` for it. Its fit arm (the exact `f64` constrained-LS projection) is a
/// host step over the same rows, and #236's correctness gate keeps every
/// non-squared metric on the CPU evaluator until the device has a native,
/// tested scorer for it. Deferring the fit while the offspring are ranked by
/// MSE is exactly the silent substitution that gate exists to prevent; on main
/// this configuration is already refused up front by
/// [`crate::fit::gpu_fit_metric_error`], and `--metric signed` uses the exact
/// CPU arm (including the projection). The device-warm-start form of the same
/// arm (`BatchedGpu` + [`crate::fit::fit_batch_verified`]) is tested directly; it
/// becomes reachable from the search as soon as a native signed loss lands.
fn defers_fit_to_gpu(cfg: &Config, defer_gpu: bool) -> bool {
    defer_gpu
        && cfg.fit_strategy.defers_to_gpu()
        && cfg.fit_iters > 0
        && (crate::fit::fit_loss(cfg.metric).is_some()
            || crate::fit::rank_fit_only(cfg.metric).is_some()
            || crate::fit::order_stat_fit_only(cfg.metric)
            || crate::fit::maximum_fit_only(cfg.metric))
}

/// #451: why `--fit-strategy gpu` does not defer the fit to the device, or
/// `None` when it does (or the strategy is not `gpu`).
#[cfg(any(feature = "cuda", test))]
fn gpu_fit_off_reason(cfg: &Config) -> Option<String> {
    if !cfg.fit_strategy.defers_to_gpu() || defers_fit_to_gpu(cfg, true) {
        return None;
    }
    if cfg.fit_iters == 0 {
        return Some("--fit-iters 0: nothing to fit".to_string());
    }
    crate::fit::gpu_fit_metric_error(cfg.metric)
}

/// #85: true when constants are fitted on fewer rows than the generation's
/// scoring sample. A request at least as large as the sample is a no-op.
fn fit_sampling_active(cfg: &Config, sample: &Sample) -> bool {
    effective_fit_rows(cfg, sample) > 0
}

/// #85: the rows used to fit constants in one generation.
///
/// The subset is drawn fresh per generation from the current generation's
/// sample with [`generation_subset`], using a salted seed so it is independent
/// of `--predictor-samples`. `None` means "fit on the whole sample", which
/// keeps the default path bit for bit.
fn fit_for_generation(cfg: &Config, sample: &Sample, generation: usize) -> Option<Sample> {
    if !fit_sampling_active(cfg, sample) {
        return None;
    }
    let base = fit_base(cfg, sample);
    let idx = generation_subset(
        base.len(),
        effective_fit_rows(cfg, sample),
        cfg.seed ^ FIT_SUBSET_SALT,
        generation,
    );
    Some(subset_sample(base, &idx))
}

/// #85: refit one screening survivor on the full training sample and score it
/// there, ready to enter the archive.
fn refit_survivor(tree: &Node, train: &EvalSample, cfg: &Config, counts: Option<&FitAcceptCounts>) -> Sol {
    let mut tree = expr::simplify(tree);
    // #85/#87: the promoted tree is fitted on exactly the rows that will score
    // it, so for the squared metric the fitter's final SSE is the score.
    // Reusing it removes one full-data sweep per survivor; the score is the
    // same bit pattern (see `Ind::evaluated_fitted`).
    let mut fitted = None;
    let mut before = None; // #1078
    if cfg.fit_iters > 0 && !train.sample.is_multi() {
        before = pre_fit_tree(cfg, &tree);
        fitted = fit_constants(&mut tree, cfg, train.sample, train.sample);
        tree = expr::simplify(&tree);
    }
    let hash = expr::structural_hash(&tree);
    let mut error = if cfg.accepts_dimensions(&tree) {
        match fitted {
            Some(fit) if can_reuse_sse(cfg, train, &fit, hash) => {
                #[cfg(test)]
                REFIT_SSE_REUSED.with(|n| n.set(n.get() + 1));
                fit.sse / train.sample.len() as f64
            }
            _ => score_tree(&tree, train, cfg), // #27
        }
    } else {
        f64::INFINITY
    };
    if let Some(before) = before.filter(|b| expr::structural_hash(b) != hash) {
        let unfitted = full_data_error(&before, train, cfg);
        let wins = unfitted_wins(unfitted, error);
        if let Some(counts) = counts {
            counts.record(FitPath::Survivor, !wins);
        }
        if wins {
            (tree, error) = (before, unfitted);
        }
    }
    Sol {
        complexity: expr::complexity(&tree),
        cost: cfg.complexity_model.complexity(&tree),
        tree,
        error,
    }
}

/// #85: successive halving promotes one offspring in this many. With the
/// default `--pop 100` that is the top quarter; the fraction is deliberately
/// fixed (no Hyperband-style schedule across generations, because candidates
/// are replaced rather than trained longer).
const PROMOTE_ONE_IN: usize = 16;

/// #85: how many of `pop` screened offspring advance to a full-data refit.
fn promoted_count(pop: usize) -> usize {
    (pop / PROMOTE_ONE_IN).max(1).min(pop)
}

/// #85: keep the best `pop` full-data candidates. The population keeps its
/// fixed size (checkpoints and the next generation assume `pop`); structural
/// duplicates are removed by the archive, not here.
fn select_population(candidates: &mut Vec<Ind>, pop: usize) {
    candidates.sort_by(|a, b| {
        crate::error_order::cmp_error(a.error, b.error)
            .then(
                a.complexity
                    .partial_cmp(&b.complexity)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
    });
    candidates.truncate(pop);
}

/// The canonical front of a scored candidate set (#330). Epsilon-dominance is
/// not transitive, so arrival order would decide membership. The candidates are
/// first put in the canonical `(cost, error, structural hash)` order, which
/// makes the insertion sequence, and so the front, a function of the set.
fn canonical_front(cap: usize, mut scored: Vec<Sol>) -> Archive {
    scored.sort_by(|a, b| {
        a.cost
            .total_cmp(&b.cost)
            .then(crate::error_order::cmp_error(a.error, b.error))
            .then(expr::structural_hash(&a.tree).cmp(&expr::structural_hash(&b.tree)))
    });
    let mut out = Archive::new(cap);
    for sol in scored {
        out.try_insert(sol);
    }
    out.canonicalize();
    out
}

/// #495: what the finalist rebuild did, for the ledger and `--json`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default)]
struct RefitReport {
    /// Unique trees of the archive and the final populations.
    candidates: usize,
    /// Exact CPU f64 refits performed.
    refits: usize,
    /// Wall seconds in the exact refit windows.
    refit_s: f64,
    /// #1438: refit worker busy seconds, least and most loaded, summed over refit calls.
    refit_busy_min_s: f64,
    refit_busy_max_s: f64,
    /// Wall seconds in full-data scoring of the unique trees.
    rescore_s: f64,
    /// #848: every candidate had a fixed position, so the front keeps them.
    fixed_position_fallback: bool,
    /// #850: members of the rebuilt front that kept their carried constants.
    carried_kept: usize,
}

/// #850: under the long/flat fitness the squared-error refit can change a
/// tree's book, so the rebuild also prices every archive member with the
/// constants the search selected. A carried version joins the front only when
/// it would survive insertion against the refit front; an equal book keeps
/// the refit version. Returns the front and the carried members it holds.
fn keep_carried(front: Archive, carried: Vec<Sol>) -> (Archive, usize) {
    let cap = front.cap;
    let admitted: Vec<Sol> = carried
        .into_iter()
        .filter(|s| {
            front.admits(s.error, s.cost)
                && !front
                    .items
                    .iter()
                    .any(|it| it.cost == s.cost && (it.error - s.error).abs() < 1e-12)
        })
        .collect();
    if admitted.is_empty() {
        return (front, 0);
    }
    let hashes: HashSet<u64> = admitted.iter().map(|s| expr::structural_hash(&s.tree)).collect();
    let mut all = front.items;
    all.extend(admitted);
    let front = canonical_front(cap, all);
    let kept = front
        .items
        .iter()
        .filter(|s| hashes.contains(&expr::structural_hash(&s.tree)))
        .count();
    (front, kept)
}

/// #848: the members the admission filter kept, or, when it kept none, the
/// fixed-position candidates it skipped (flagged), so a run never ends with an
/// empty front because of the filter.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn survivors_or_fixed(kept: Vec<Sol>, skipped: Vec<Sol>) -> (Vec<Sol>, bool) {
    if kept.is_empty() && !skipped.is_empty() {
        (skipped, true)
    } else {
        (kept, false)
    }
}

/// #495: indices of the trees worth an exact refit. `pre` are the pre-refit
/// full-data errors and `costs` the complexity costs. A tree qualifies when its
/// error is within `band` (relative) of the lowest finite error among trees of
/// no greater cost. The set depends only on errors and costs.
fn refit_band_selection(pre: &[f64], costs: &[f64], band: f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..pre.len()).collect();
    order.sort_by(|&a, &b| costs[a].total_cmp(&costs[b]).then(a.cmp(&b)));
    let mut picked = Vec::new();
    let mut env = f64::INFINITY;
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && costs[order[end]] == costs[order[start]] {
            end += 1;
        }
        for &i in &order[start..end] {
            if pre[i].is_finite() && pre[i] < env {
                env = pre[i];
            }
        }
        for &i in &order[start..end] {
            if pre[i].is_finite() && pre[i] <= env + band * env.abs() {
                picked.push(i);
            }
        }
        start = end;
    }
    picked.sort_unstable();
    picked
}

/// #169: exact CPU f64 refit of `trees` on all training rows, a warm start from
/// the carried constants. Trees are independent, so the work is split across
/// workers; the result order is unchanged.
fn refit_exact(trees: &mut [Node], train: &EvalSample, cfg: &Config, counts: Option<&FitAcceptCounts>) -> RefitBusy {
    let fit_one = |t: &mut Node| {
        let (x, y, w) = (&train.sample.x, &train.sample.y, &train.sample.w);
        let (iters, metric) = (cfg.fit_iters, cfg.metric);
        let before = pre_fit_tree(cfg, t); // #1078
        crate::fit::fit_weighted_metric_thresholds(t, x, y, w, iters, metric, cfg.fit_thresholds);
        *t = expr::simplify(t);
        if let Some(before) = before.filter(|b| expr::structural_hash(b) != expr::structural_hash(t)) {
            let wins = unfitted_wins(full_data_error(&before, train, cfg), full_data_error(t, train, cfg));
            if let Some(counts) = counts {
                counts.record(FitPath::Finalist, !wins);
            }
            if wins {
                *t = before;
            }
        }
        crate::fit::note_gpu_refit();
    };
    let workers = cfg.threads.max(1).min(trees.len().max(1)); // #463
    let blocks = expr::current_blocks();
    if workers > 1 && trees.len() > 1 {
        // #1438: one tree per claim; each tree is refit in place at its own index.
        let slots: Vec<std::sync::Mutex<&mut Node>> = trees.iter_mut().map(std::sync::Mutex::new).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let busy = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let blocks = blocks.clone();
                    let (fit_one, slots, next) = (&fit_one, &slots, &next);
                    scope.spawn(move || {
                        expr::set_blocks(blocks);
                        let start = std::time::Instant::now();
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(slot) = slots.get(i) else { break };
                            fit_one(&mut slot.lock().unwrap());
                        }
                        start.elapsed().as_secs_f64()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect::<Vec<f64>>()
        });
        RefitBusy {
            min_s: busy.iter().copied().fold(f64::INFINITY, f64::min),
            max_s: busy.iter().copied().fold(0.0, f64::max),
        }
    } else {
        let start = std::time::Instant::now();
        for t in trees.iter_mut() {
            fit_one(t);
        }
        let s = start.elapsed().as_secs_f64();
        RefitBusy { min_s: s, max_s: s }
    }
}

/// #1438: busy seconds of the least and the most loaded refit worker.
#[derive(Clone, Copy, Debug, Default)]
struct RefitBusy {
    min_s: f64,
    max_s: f64,
}

/// #15/#25/#27: full-data error of one tree; a dimensionally rejected
/// candidate must not sneak back in on the rebuild.
fn full_data_error(tree: &Node, train: &EvalSample, cfg: &Config) -> f64 {
    if cfg.accepts_dimensions(tree) {
        score_tree(tree, train, cfg)
    } else {
        f64::INFINITY
    }
}

fn full_data_sol(tree: Node, error: f64, cfg: &Config) -> Sol {
    Sol {
        complexity: expr::complexity(&tree),
        cost: cfg.complexity_model.complexity(&tree),
        tree,
        error,
    }
}

/// Rebuild an archive from its members and the final populations, scoring every
/// expression on the **full** training sample. Used only when the generations
/// ran on subsets, so the returned front and every error derived from it are
/// full-data even though fitness was estimated.
fn full_data_archive(
    archive: &Archive,
    islands: &[Vec<Ind>],
    train: &EvalSample, // #27 sample + cached SoA columns
    cfg: &Config,       // #15 refit per-output constants; #25 dimensional filter
    // #169: refit the finalists with the exact CPU f64 arm because the search
    // used the batched GPU constants.
    refit_gpu_fit: bool,
    counts: Option<&FitAcceptCounts>, // #1117
) -> (Archive, RefitReport) {
    let nvars = train.sample.x.first().map_or(0, |r| r.len());
    if !fixed_position_filter(cfg, nvars) {
        return full_data_archive_with(archive, islands, train, cfg, refit_gpu_fit, false, counts);
    }
    // #848: fixed-position trees stay off the front unless nothing else is left.
    // #1124: each pass counts into its own tally; only the reported pass joins the run counts.
    let first = FitAcceptCounts::default();
    let (front, report) = full_data_archive_with(archive, islands, train, cfg, refit_gpu_fit, true, counts.map(|_| &first));
    if !front.items.is_empty() {
        if let Some(c) = counts {
            c.absorb(&first);
        }
        return (front, report);
    }
    let second = FitAcceptCounts::default();
    let (front, mut report) = full_data_archive_with(archive, islands, train, cfg, refit_gpu_fit, false, counts.map(|_| &second));
    if let Some(c) = counts {
        c.absorb(&second);
    }
    report.fixed_position_fallback = true;
    (front, report)
}

fn full_data_archive_with(
    archive: &Archive,
    islands: &[Vec<Ind>],
    train: &EvalSample,
    cfg: &Config,
    refit_gpu_fit: bool,
    exclude_fixed: bool,
    counts: Option<&FitAcceptCounts>,
) -> (Archive, RefitReport) {
    let trees: Vec<&Node> = archive
        .items
        .iter()
        .map(|s| &s.tree)
        .chain(islands.iter().flat_map(|pop| pop.iter().map(|ind| &ind.tree)))
        .collect();
    let mut unique: Vec<Node> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    for tree in trees {
        if seen.insert(expr::structural_hash(tree)) {
            unique.push(expr::simplify(tree));
        }
    }
    let mut report = RefitReport {
        candidates: unique.len(),
        ..RefitReport::default()
    };
    let refit_on = refit_gpu_fit && cfg.fit_iters > 0 && !train.sample.is_multi();
    let carried: Vec<Node> = if refit_on && cfg.fitness.book().is_some() {
        archive.items.iter().map(|s| expr::simplify(&s.tree)).collect()
    } else {
        Vec::new()
    };
    let workers = |n: usize| batch_workers(cfg.threads, n, train.sample.len());
    // #463: scoring is independent per tree; results keep the order.
    let score_all = |trees: Vec<Node>| -> Vec<Sol> {
        par_map(workers(trees.len()), trees, |tree| {
            let error = if exclude_fixed && fixed_position_archived(&tree, cfg) {
                f64::INFINITY
            } else {
                full_data_error(&tree, train, cfg)
            };
            full_data_sol(tree, error, cfg)
        })
    };

    if !refit_on || cfg.refit_band.is_infinite() {
        // #284: only the exact CPU refit window, not the whole archive rebuild.
        if refit_on {
            let start = std::time::Instant::now();
            let busy = refit_exact(&mut unique, train, cfg, counts);
            report.refit_busy_min_s = busy.min_s;
            report.refit_busy_max_s = busy.max_s;
            report.refits = unique.len();
            report.refit_s = start.elapsed().as_secs_f64();
        }
        let start = std::time::Instant::now();
        let scored = score_all(unique);
        let mut front = canonical_front(archive.cap, scored);
        if !carried.is_empty() {
            let (kept_front, kept) = keep_carried(front, score_all(carried));
            front = kept_front;
            report.carried_kept = kept;
        }
        report.rescore_s = start.elapsed().as_secs_f64();
        return (front, report);
    }

    // #495: score with the carried constants, refit only the band around the
    // front, then refit every reported member that is still unrefit.
    let start = std::time::Instant::now();
    let scored = score_all(unique);
    report.rescore_s += start.elapsed().as_secs_f64();
    let costs: Vec<f64> = scored.iter().map(|s| s.cost).collect();
    let pre: Vec<f64> = scored.iter().map(|s| s.error).collect();
    let first = refit_band_selection(&pre, &costs, cfg.refit_band);
    let (front, refits) = refit_to_fixpoint(archive.cap, scored, first, |batch: Vec<Node>| {
        let start = std::time::Instant::now();
        let mut batch = batch;
        let busy = refit_exact(&mut batch, train, cfg, counts);
        report.refit_busy_min_s += busy.min_s;
        report.refit_busy_max_s += busy.max_s;
        report.refit_s += start.elapsed().as_secs_f64();
        let start = std::time::Instant::now();
        let rescored = score_all(batch);
        report.rescore_s += start.elapsed().as_secs_f64();
        rescored
    });
    report.refits = refits;
    if carried.is_empty() {
        return (front, report);
    }
    let start = std::time::Instant::now();
    let (front, kept) = keep_carried(front, score_all(carried));
    report.rescore_s += start.elapsed().as_secs_f64();
    report.carried_kept = kept;
    (front, report)
}

/// #495: refit the trees at `todo`, rebuild the front, and refit every front
/// member that was not refit, until none is left. `refit` maps trees to their
/// refit, scored solutions in the same order. Each round refits at least one
/// new tree, so the loop ends. Returns the front and the number of refits.
fn refit_to_fixpoint(
    cap: usize,
    mut scored: Vec<Sol>,
    mut todo: Vec<usize>,
    mut refit: impl FnMut(Vec<Node>) -> Vec<Sol>,
) -> (Archive, usize) {
    let mut done = vec![false; scored.len()];
    let mut refits = 0;
    loop {
        if !todo.is_empty() {
            let batch: Vec<Node> = todo.iter().map(|&i| scored[i].tree.clone()).collect();
            refits += batch.len();
            for (&i, sol) in todo.iter().zip(refit(batch)) {
                scored[i] = sol;
                done[i] = true;
            }
        }
        let front = canonical_front(cap, scored.clone());
        let refit_hashes: HashSet<u64> = scored
            .iter()
            .zip(&done)
            .filter(|(_, &d)| d)
            .map(|(s, _)| expr::structural_hash(&s.tree))
            .collect();
        todo = Vec::new();
        for member in &front.items {
            let h = expr::structural_hash(&member.tree);
            if refit_hashes.contains(&h) {
                continue;
            }
            if let Some(i) =
                (0..scored.len()).find(|&i| !done[i] && expr::structural_hash(&scored[i].tree) == h)
            {
                todo.push(i);
            }
        }
        if todo.is_empty() {
            return (front, refits);
        }
    }
}

/// Lexicographic parsimony pressure: better error wins; if the errors are equal
/// to within a relative tolerance, the smaller expression wins. This controls
/// bloat without a tunable penalty coefficient (Luke & Panait 2006).
/// A finite error always beats a non-finite one; two non-finite trees compare by
/// complexity.
fn better(a: &Ind, b: &Ind) -> bool {
    match (a.error.is_finite(), b.error.is_finite()) {
        (true, false) => return true,
        (false, true) => return false,
        (false, false) => return a.complexity < b.complexity,
        (true, true) => {}
    }
    let tol = 1e-9 * (1.0 + a.error.abs().max(b.error.abs()));
    if a.error < b.error - tol {
        return true;
    }
    if b.error < a.error - tol {
        return false;
    }
    a.complexity < b.complexity
}

fn tournament(island: &[Ind], rng: &mut Mt, k: usize) -> usize {
    let n = island.len();
    if n == 0 {
        return 0;
    }
    let mut best = rng.usize_below(n);
    for _ in 1..k {
        let c = rng.usize_below(n);
        if better(&island[c], &island[best]) {
            best = c;
        }
    }
    best
}

/// #1082: one island index per long/flat book: the holder [`better`] ranks
/// first (one book has one error, so the simplest; the first index on a tie).
/// A member without a signature is its own representative. Indices keep the
/// order of each book's first holder.
fn book_representatives(island: &[Ind]) -> Vec<usize> {
    let mut reps: Vec<usize> = Vec::with_capacity(island.len());
    let mut slot: std::collections::HashMap<crate::trading::BookSig, usize> = std::collections::HashMap::new();
    for (i, ind) in island.iter().enumerate() {
        match ind.book.filter(|_| ind.error.is_finite()) {
            Some(sig) => match slot.get(&sig) {
                Some(&k) => {
                    if better(ind, &island[reps[k]]) {
                        reps[k] = i;
                    }
                }
                None => {
                    slot.insert(sig, reps.len());
                    reps.push(i);
                }
            },
            None => reps.push(i),
        }
    }
    reps
}

/// #1082: [`tournament`] whose `k` entrants are drawn from the representatives
/// `reps` instead of the whole island, so a book with several copies enters as
/// often as a book with one. Empty `reps` is [`tournament`] exactly.
fn tournament_over(island: &[Ind], reps: &[usize], rng: &mut Mt, k: usize) -> usize {
    if reps.is_empty() {
        return tournament(island, rng, k);
    }
    let n = reps.len();
    let mut best = reps[rng.usize_below(n)];
    for _ in 1..k {
        let c = reps[rng.usize_below(n)];
        if better(&island[c], &island[best]) {
            best = c;
        }
    }
    best
}

/// #1082: distinct long/flat books among the finite members of every island
/// and over all islands; `None` without a fitness book. A reading only: it
/// draws nothing and writes nothing back.
fn book_counts(islands: &[Vec<Ind>], cfg: &Config) -> Option<crate::devlog::BookCounts> {
    cfg.fitness.book()?;
    let mut counts = crate::devlog::BookCounts::default();
    let mut all: HashSet<crate::trading::BookSig> = HashSet::new();
    for pop in islands {
        let mut mine: HashSet<crate::trading::BookSig> = HashSet::new();
        for ind in pop.iter().filter(|ind| ind.error.is_finite()) {
            match ind.book {
                Some(sig) => {
                    counts.signed += 1;
                    mine.insert(sig);
                    all.insert(sig);
                }
                None => counts.unsigned += 1,
            }
        }
        counts.islands.push(mine.len());
    }
    counts.distinct = all.len();
    Some(counts)
}

// #76: fraction of parent draws that come from the global Pareto front.
//
// The front is non-dominated, so every member is the best expression found at
// some complexity. Drawing uniformly over it keeps that spread: a complex but
// much more accurate shape is as likely as a small one, and the existing
// `max_complexity` check, simplification and de-duplication still reject a
// bloated offspring. Biasing toward low complexity would instead duplicate what
// the island tournament already does.
const FRONT_PARENT_P: f64 = 0.15;

/// #76: optionally draw a parent tree from the front.
///
/// Returns `None` without touching the RNG when the feature is off (`p == 0`)
/// or the front is empty, so an off run is bit-identical to the pre-#76 search.
/// The stored `Sol.error` is deliberately ignored: it may come from a
/// different row subset (`--predictor-samples`), and the child is always scored
/// on the generation's own sample anyway.
fn front_parent<'a>(front: &'a [Sol], rng: &mut Mt, p: f64) -> Option<&'a Node> {
    if p > 0.0 && !front.is_empty() && rng.bool(p) {
        Some(&front[rng.usize_below(front.len())].tree)
    } else {
        None
    }
}

/// #76: one parent, from the front with probability `p`, else the island
/// tournament. The draw uses the island's own RNG, so a run remains
/// deterministic for a given seed. #1082: the tournament draws over the book
/// representatives `reps` ([`tournament_over`]); empty `reps` is the plain
/// tournament.
fn pick_parent<'a>(island: &'a [Ind], reps: &[usize], front: &'a [Sol], rng: &mut Mt, p: f64) -> &'a Node {
    match front_parent(front, rng, p) {
        Some(tree) => tree,
        None => &island[tournament_over(island, reps, rng, 4)].tree,
    }
}

/// #1081: one island's parent pools for one generation and the island
/// policy's source for it. The pools are the previous generation's front and
/// QD archive, borrowed read-only for the island thread.
#[derive(Clone, Copy)]
struct Parents<'a> {
    front: &'a [Sol],
    /// `Some` under `--qd-policy` (#120): the QD archive snapshot and
    /// `qd_control`.
    qd: Option<(Option<&'a QdArchive>, u8)>,
    source: ParentSource,
    /// #1023: this generation's lexicase cases, set by the generation loop.
    cases: Option<&'a lexicase::CaseSet>,
    /// #1023: the island's lexicase pool, set by `evolve_island` from `cases`.
    lexicase: Option<&'a lexicase::Pool>,
}

/// #120: one parent under the QD policy or the original #76 draw.
///
/// The QD branch reads the archive snapshot only; it never mutates the archive
/// inside a generation. It keeps the 5% global-front draw that the issue
/// reserves for the diversity policy. An island whose source is not `shared`
/// (isolated after a restart, #1067) skips the QD branch. #1082: the island
/// tournament draws over the book representatives `reps`; empty `reps` is the
/// plain tournament.
fn pick_parent_policy(island: &[Ind], parents: &Parents<'_>, rng: &mut Mt, reps: &[usize]) -> Node {
    if let (Some((qd, qd_control)), true) = (parents.qd, parents.source.shared) {
        // The issue reserves 5 % of QD parent draws for the global front.
        if let Some(tree) = front_parent(parents.front, rng, 0.05) {
            return tree.clone();
        }
        let parent = qd.and_then(|q| {
            if qd_control == 1 {
                q.select_parent_uniform(rng)
            } else {
                q.select_parent(rng)
            }
        });
        if let Some(tree) = parent {
            return tree.clone();
        }
    }
    if let Some(pool) = parents.lexicase {
        // #1023: the front draw stays in front of the island selection.
        return match front_parent(parents.front, rng, parents.source.front_p) {
            Some(tree) => tree.clone(),
            None => island[pool.select(island, rng)].tree.clone(),
        };
    }
    pick_parent(island, reps, parents.front, rng, parents.source.front_p).clone()
}

// #465: age-fitness Pareto survivor selection (`--selection afp`).

/// #465: random immigrants added to every island each generation.
fn afp_immigrants(pop: usize) -> usize {
    (pop / 20).max(1)
}

/// #465: the minimised objectives of a population. A non-finite error sorts
/// last, so an all-infinite island falls back to `(complexity, age)`.
fn afp_points(inds: &[Ind]) -> Vec<afp::Point> {
    inds.iter()
        .map(|i| {
            let e = if i.error.is_nan() { f64::INFINITY } else { i.error };
            [e, i.complexity, i.age as f64]
        })
        .collect()
}

/// #465: survivors of parents + offspring + immigrants (in that order, which
/// is the tie-break order). Every survivor is one generation older.
fn afp_select(candidates: Vec<Ind>, pop: usize) -> Vec<Ind> {
    let keep = afp::survivors(&afp_points(&candidates), pop);
    let mut wanted = vec![false; candidates.len()];
    for i in keep {
        wanted[i] = true;
    }
    candidates
        .into_iter()
        .zip(wanted)
        .filter_map(|(mut ind, keep)| {
            keep.then(|| {
                ind.age += 1;
                ind
            })
        })
        .collect()
}

/// #465: the island member migration replaces: highest Pareto rank, then the
/// smallest crowding distance, then the highest index.
fn afp_worst(island: &[Ind]) -> Option<usize> {
    let (rank, crowd) = afp::rank_and_crowd(&afp_points(island));
    (0..island.len()).max_by(|&a, &b| {
        rank[a]
            .cmp(&rank[b])
            .then(crowd[b].total_cmp(&crowd[a]))
            .then(a.cmp(&b))
    })
}

/// #465: one parent and its age. Without AFP this is [`pick_parent_policy`]
/// with age 0, draw for draw. With AFP a front parent counts as age 0 and the
/// island tournament runs on rank and crowding distance.
fn pick_parent_aged(
    island: &[Ind],
    parents: &Parents<'_>,
    rng: &mut Mt,
    afp: bool,
    rank: &[u32],
    crowd: &[f64],
    reps: &[usize],
) -> (Node, u32) {
    if !afp || parents.qd.is_some() {
        return (pick_parent_policy(island, parents, rng, reps), 0);
    }
    match front_parent(parents.front, rng, parents.source.front_p) {
        Some(tree) => (tree.clone(), 0),
        None => {
            let i = afp::tournament(rank, crowd, rng, 4);
            (island[i].tree.clone(), island[i].age)
        }
    }
}

// #77: seed the per-generation duplicate set with the elite (`next`) and every
// parent (`isl`), so a child that is an unchanged parent is rejected before the
// expensive fit and score.
fn seed_seen(seen: &mut HashSet<u64>, next: &[Ind], parents: &[Ind]) {
    for ind in next.iter().chain(parents) {
        seen.insert(expr::structural_hash(&ind.tree));
    }
}

/// #119: one candidate job for the overlap queue: island, destination slot in
/// that island's `next` vector, and the tree to score.
type PipelineJob = (usize, usize, Node);

/// #589, #640: which device `+inf` a pipeline result carries.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceInf {
    None,
    /// Status 2: the f32 program left the f32 range.
    Range,
    /// Status 0: the long/flat book found too few f32 entries.
    TradeFloor,
}

/// #286: one candidate's result from an overlap batch. #560: `error` belongs
/// to `tree`, the fitted and simplified tree the barrier stores, or to the
/// offered tree when `tree` is `None`. `offered` is the structural hash of the
/// offered tree: a QD immigrant can replace an offered candidate in the same
/// slot, and a result must never land on a tree it was not computed for.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Debug)]
struct PipelineResult {
    error: f64,
    /// #589, #640: the error is a device `+inf` to be checked on the CPU.
    nonfinite: DeviceInf,
    offered: u64,
    tree: Option<Node>,
    /// #1082: the book signature of `error`.
    book: Option<crate::trading::BookSig>,
}

/// #601: the fewest planned candidates one overlap fit call carries. A fit
/// block owns a candidate for the whole pass over the rows, so a call with
/// fewer blocks than the device holds takes as long as a full one.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
const FIT_BATCH_MIN: usize = 128;

/// #601: candidates of the overlap queue that wait for a device fit call.
/// Each entry is the offered job, its structural hash and the fit plan or the
/// reason it has none.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Default)]
struct PipelineFitQueue {
    jobs: Vec<PipelineJob>,
    offered: Vec<u64>,
    entries: Vec<Result<crate::fit::GpuFitPlan, crate::fit::GpuFitReject>>,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl PipelineFitQueue {
    fn push(
        &mut self,
        job: PipelineJob,
        offered: u64,
        plan: Result<crate::fit::GpuFitPlan, crate::fit::GpuFitReject>,
    ) {
        self.jobs.push(job);
        self.offered.push(offered);
        self.entries.push(plan);
    }

    fn planned(&self) -> usize {
        self.entries.iter().filter(|e| e.is_ok()).count()
    }

    fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    #[allow(clippy::type_complexity)]
    fn take(
        &mut self,
    ) -> (
        Vec<PipelineJob>,
        Vec<u64>,
        Vec<Result<crate::fit::GpuFitPlan, crate::fit::GpuFitReject>>,
    ) {
        (
            std::mem::take(&mut self.jobs),
            std::mem::take(&mut self.offered),
            std::mem::take(&mut self.entries),
        )
    }
}

/// #286: overlap-with-fit is legal only where the serial admission set is
/// already "every pending candidate with constants". That is exactly
/// [`WIDE_ADMISSION_ROWS`], and only for the LM family (the rank/order/
/// maximum/logistic arms have their own gated policies and stay synchronous).
/// The label-sign codes stay synchronous too: the overlap batch has no
/// single-class decline.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn pipeline_fit_safe(cfg: &Config, train_rows: usize, screened: bool) -> bool {
    // #1078: the overlap queue has no pre-fit score to compare with.
    if cfg.fit_accept == FitAccept::Fitness {
        return false;
    }
    // The overlap queue fits on the scoring context's rows; a fit subsample or
    // a fit view (#971) has its own context and takes the synchronous batches.
    let request = if cfg.fit_rows >= 2 { cfg.fit_rows } else { cfg.fit_samples };
    let fit_subsample = request >= 2 && request < train_rows;
    let fit_view = cfg.fit_view.as_ref().is_some_and(|view| view.len() < train_rows);
    !screened
        && !fit_subsample
        && !fit_view
        && cfg.pipeline_depth > 0
        && defers_fit_to_gpu(cfg, true)
        && (train_rows >= WIDE_ADMISSION_ROWS || cfg.fit_admission == crate::fit::FitAdmission::All)
        && cfg.fit_iters > 0
        && crate::fit::fit_loss(cfg.metric).is_some_and(|loss| !loss.needs_label_sign())
        && !crate::fit::device_fit_is_gated(cfg.metric)
}

/// #119: offer a freshly generated candidate to the overlap queue. Sending is
/// best-effort by design: the consumer drains until every sender is dropped, so
/// a send can only fail if the whole pipeline has already stopped (it never
/// does while producers run). The candidate itself stays in the producer's
/// `next`, so a dropped job is simply scored at the barrier.
fn offer(sink: &Option<(&std::sync::mpsc::SyncSender<PipelineJob>, usize)>, slot: usize, ind: &Ind) {
    // A dimension-rejected candidate keeps its infinite error; the synchronous
    // path never scores it.
    if !ind.error.is_nan() {
        return;
    }
    if let Some((tx, island)) = sink {
        let _ = tx.send((*island, slot, ind.tree.clone()));
    }
}

/// #848: whether the fixed-position filter applies: the flag is on, the fitness
/// is the long/flat P&L and the data has input variables.
fn fixed_position_filter(cfg: &Config, nvars: usize) -> bool {
    cfg.reject_fixed_position && nvars > 0 && cfg.fitness.book().is_some()
}

/// #848: whether the output range of `t` fixes a position under the book's
/// threshold.
fn fixed_position_rejected(t: &Node, cfg: &Config) -> bool {
    cfg.fitness.book().is_some_and(|b| expr::fixed_position(t, b.threshold()).is_some())
}

/// #848: the test before the constant fit. The fit moves constants, so a tree
/// may only be rejected when no constant values could make its position depend
/// on the inputs (`c + abs(x)` goes to the fit, `gauss(c * x)` does not). A tree
/// with no input is always rejected. Without a fit the actual values count.
fn fixed_position_rejected_before_fit(t: &Node, cfg: &Config) -> bool {
    let Some(book) = cfg.fitness.book() else { return false };
    if !expr::row_dependent(t) {
        return true;
    }
    if cfg.fit_iters > 0 {
        expr::fixed_position_for_any_constants(t, book.threshold()).is_some()
    } else {
        expr::fixed_position(t, book.threshold()).is_some()
    }
}

/// #848: the archive test, applied to the tree and to the form it prints as,
/// because `x / x` is not fixed on the raw tree and prints as `1`.
fn fixed_position_archived(t: &Node, cfg: &Config) -> bool {
    fixed_position_rejected(t, cfg) || fixed_position_rejected(&expr::simplify_display(t), cfg)
}

/// #477, #848: draw `make()` again (up to 8 times) while it returns a tree with
/// no row-dependent input and `have_const` says the island already holds one,
/// or a tree whose position cannot depend on the inputs. The first constant
/// tree is kept and sets `have_const`. With both filters off, or with no input
/// variable, it is a single draw.
fn draw_row_dependent(
    cfg: &Config,
    nvars: usize,
    have_const: &mut bool,
    mut make: impl FnMut() -> Node,
) -> Node {
    let mut t = make();
    let constant_on = cfg.reject_constant_offspring && nvars > 0;
    let fixed_on = fixed_position_filter(cfg, nvars);
    if !constant_on && !fixed_on {
        return t;
    }
    for _ in 0..8 {
        if !(fixed_on && fixed_position_rejected_before_fit(&t, cfg)) {
            if !constant_on || expr::row_dependent(&t) {
                return t;
            }
            if !*have_const {
                *have_const = true;
                return t;
            }
        }
        t = make();
    }
    t
}

/// Evolve one island by a single generation. Pure with respect to the rest of
/// the world, so it can run on its own thread.
#[allow(clippy::too_many_arguments)]
fn evolve_island(
    isl: &mut Vec<Ind>,
    rng: &mut Mt,
    cfg: &Config,
    train: &EvalSample, // #27 sample + cached SoA columns
    // #85: the rows constants are fitted on (the screening subset, or the
    // whole scoring sample when screening is off).
    fit_sample: &Sample,
    nvars: usize,
    aggs: &AggTable,
    // #85: successive-halving phase one. Generate `pop` offspring and score
    // them on `train` (the screening sample); the caller promotes the top
    // fraction and selects against the full-data parents.
    screened: bool,
    // #26: leave the fitness pending when the caller will batch it on the GPU.
    defer_gpu: bool,
    // #76 #120 #1081: the previous generation's Pareto front and QD archive,
    // read-only and borrowed for the duration of the island thread, and where
    // the island policy lets this island draw from them.
    parents: Parents<'_>,
    // #119: when present, every pending candidate is also offered to the
    // bounded GPU queue as soon as it is fitted, so scoring overlaps the rest
    // of this generation. `None` is the synchronous path exactly.
    sink: Option<(&std::sync::mpsc::SyncSender<PipelineJob>, usize)>,
    // #211: per-generation development-log counters. `None` (the default) makes
    // every count and timer below a single branch with no effect.
    counters: Option<&GenCounters>,
    // #463: worker threads for the fit-and-score phase of this island.
    workers: usize,
    // #471: this island's window of edit success counts.
    mix: &mut MixWindow,
    // #500: rows version of `train` for confirming a CPU-scored `+inf`; `None`
    // when `train` is a screening subset.
    rows: Option<u64>,
) {
    if !screened {
        for ind in isl.iter_mut() {
            if !ind.error.is_finite() && ind.reeval_carried(train, cfg, rows) {
                GenCounters::count(counters, |c| &c.reevals); // #25 #500
            }
        }
    }

    // #1023: the island's lexicase pool on this generation's cases.
    let lex_pool = parents.cases.map(|set| lexicase::Pool::build(isl, set, cfg, train, workers));
    let parents = Parents { lexicase: lex_pool.as_ref(), ..parents };

    let afp = cfg.selection == Selection::Afp;
    // #465: Pareto rank and crowding of the parents drive the tournament.
    let (par_rank, par_crowd) = if afp {
        afp::rank_and_crowd(&afp_points(isl))
    } else {
        (Vec::new(), Vec::new())
    };
    // #1082: the parents' book representatives; empty leaves the tournament as is.
    let book_reps = if cfg.same_book_guard { book_representatives(isl) } else { Vec::new() };
    let pop = cfg.pop;
    let mut next: Vec<Ind> = Vec::with_capacity(pop);

    // Elitism: carry the best individual over unchanged. In the screened phase
    // the full-data parents are kept by the caller and compete at selection, so
    // the offspring vector stays a full `pop`.
    if !screened && !afp {
        if let Some(best) = isl
            .iter()
            .min_by(|a, b| crate::error_order::cmp_error(a.error, b.error))
        {
            next.push(best.clone());
        }
    }

    // #477: whether `next` already holds a constant individual. Only the
    // first constant of an island is kept when the filter is on.
    let filter_constant = cfg.reject_constant_offspring && nvars > 0;
    let filter_fixed = fixed_position_filter(cfg, nvars); // #848
    let mut have_const = filter_constant && next.iter().any(|i| !expr::row_dependent(&i.tree));
    let mut seen: HashSet<u64> = HashSet::with_capacity(pop * 2);
    // #77: parents are candidates too; seeding them here rejects an unchanged
    // child before it is fitted and scored.
    seed_seen(&mut seen, &next, isl);
    let mut attempts = 0usize;
    let max_attempts = pop * 50 + 50;

    // #471: edit weights and the adaptive window. Inline learning needs the
    // child's error now; a deferred GPU batch hands its edit records to
    // `learn_mix_at_barrier` (#1079); a screening subset never learns.
    let base_opts = cfg.variation_opts();
    let mut opts = base_opts;
    if cfg.adaptive_mix {
        opts.mix = mix.weights(&base_opts.mix);
    }
    let track = cfg.adaptive_mix && !screened;
    let learn = track && !defer_gpu;
    let parent_errors: std::collections::HashMap<u64, f64> = if track {
        isl.iter()
            .map(|i| (expr::structural_hash(&i.tree), i.error))
            .chain(parents.front.iter().map(|s| (expr::structural_hash(&s.tree), s.error)))
            .collect()
    } else {
        std::collections::HashMap::new()
    };
    let mut counts: MixCounts = [(0, 0); expr::EDIT_KINDS];

    let fit = cfg.fit_iters > 0 && !train.sample.is_multi() && !defers_fit_to_gpu(cfg, defer_gpu);

    // #463: variation is serial and owns the RNG (phase A); constant fitting
    // and scoring never draw from it, so they run on the worker pool in draw
    // order (phase B); the results are committed in draw order (phase C). The
    // trajectory is the serial loop's, whatever `workers` is.
    while next.len() < pop && attempts < max_attempts {
        let want = pop - next.len();
        let mut trees: Vec<Node> = Vec::with_capacity(want);
        let mut meta: Vec<Option<(f64, u8)>> = Vec::with_capacity(want);
        let mut ages: Vec<u32> = Vec::with_capacity(want);
        while trees.len() < want && attempts < max_attempts {
            attempts += 1;
            GenCounters::count(counters, |c| &c.attempts);
            // #120: with the policy on, a UCB/stratified cell elite supplies most
            // parents; 5% still come from the global Pareto front. With the policy
            // off this is exactly the #76 draw.
            let (p1, mut age) = pick_parent_aged(isl, &parents, rng, afp, &par_rank, &par_crowd, &book_reps);
            let parent_err = if track {
                parent_errors.get(&expr::structural_hash(&p1)).copied()
            } else {
                None
            };
            let mut used = 0u8; // #471: bit per edit kind applied to this child
            let mut child = p1;
            if rng.bool(0.5) {
                let (parent2, age2) = pick_parent_aged(isl, &parents, rng, afp, &par_rank, &par_crowd, &book_reps);
                age = age.max(age2);
                crossover_with_opts(&mut child, &parent2, rng, Some(aggs), opts.crossover_internal);
            }
            let edit = mutate_with_opts(&mut child, rng, nvars, &cfg.ops, Some(aggs), &opts);
            used |= edit.map_or(0, |k| 1 << k.index());
            if rng.bool(0.5) {
                let edit = mutate_with_opts(&mut child, rng, nvars, &cfg.ops, Some(aggs), &opts);
                used |= edit.map_or(0, |k| 1 << k.index());
            }

            let tree = expr::simplify(&child);
            if filter_fixed && fixed_position_rejected_before_fit(&tree, cfg) {
                GenCounters::count(counters, |c| &c.fixed_position); // #848
                continue;
            }
            if cfg.complexity_model.complexity(&tree) > cfg.max_complexity as f64 {
                GenCounters::count(counters, |c| &c.too_complex); // #211
                continue;
            }
            let is_const = filter_constant && !expr::row_dependent(&tree); // #477
            if is_const && have_const {
                GenCounters::count(counters, |c| &c.constant);
                continue;
            }
            if cfg.dedup && !seen.insert(expr::structural_hash(&tree)) {
                GenCounters::count(counters, |c| &c.duplicates); // #211
                continue;
            }
            have_const |= is_const;
            trees.push(tree);
            meta.push(parent_err.map(|e| (e, used)));
            ages.push(age);
        }
        let scored = fit_and_score(trees, workers, cfg, train, fit_sample, fit, defer_gpu, counters, rows);
        for (k, (mut ind, age)) in scored.into_iter().zip(ages).enumerate() {
            ind.age = age;
            if ind.complexity > cfg.max_complexity as f64 {
                GenCounters::count(counters, |c| &c.post_fit_drops); // #463
                continue;
            }
            if defer_gpu {
                ind.edit = meta[k];
            } else if let Some((parent, used)) = meta[k] {
                let won = ind.error.is_finite() && (!parent.is_finite() || ind.error < parent);
                for kind in expr::EditKind::ALL {
                    if used & (1 << kind.index()) != 0 {
                        counts[kind.index()].0 += 1;
                        counts[kind.index()].1 += won as u64;
                    }
                }
            }
            GenCounters::count(counters, |c| &c.offspring); // #211
            let slot = next.len();
            next.push(ind);
            offer(&sink, slot, &next[slot]); // #119
        }
    }

    if learn {
        mix.push(counts);
    }

    // Fill any remainder with fresh random trees.
    if next.len() < pop {
        let trees: Vec<Node> = (next.len()..pop)
            .map(|_| {
                draw_row_dependent(cfg, nvars, &mut have_const, || {
                    expr::simplify(&random_tree_with(
                        rng,
                        nvars,
                        &cfg.ops,
                        cfg.init_depth,
                        Some(aggs),
                    ))
                })
            })
            .collect();
        for ind in fit_and_score(trees, workers, cfg, train, fit_sample, fit, defer_gpu, counters, rows) {
            let slot = next.len();
            GenCounters::count(counters, |c| &c.offspring); // #211
            next.push(ind);
            offer(&sink, slot, &next[slot]); // #119
        }
    }

    // #120: a small niche-immigrant stream. Without it mutation keeps the
    // island in the same descriptor region even when parents are drawn from
    // the archive. The immigrants are aimed at the least-visited cell and are
    // scored exactly like any other offspring (the GPU batch defers them too).
    if let Some((qd, _)) = parents.qd {
        if let Some(target) = qd.and_then(|q| q.least_occupied_descriptor()) {
            let immigrants = (pop / 10).max(1).min(pop);
            let mut trees: Vec<Node> = Vec::with_capacity(immigrants);
            let mut have_const_imm = filter_constant
                && next[..pop - immigrants].iter().any(|i| !expr::row_dependent(&i.tree)); // #477
            for _ in 0..immigrants {
                let hc = have_const_imm;
                let t = draw_row_dependent(cfg, nvars, &mut have_const_imm, || {
                    let mut t = random_tree_with(
                        rng, nvars, &cfg.ops, cfg.init_depth, Some(aggs)
                    );
                    let mut best_score = if hc && !expr::row_dependent(&t) {
                        f64::INFINITY
                    } else {
                        let d = qd_descriptor_of(&t, train, cfg); // #1084
                        (d.usage - target.usage).powi(2) + (d.skew - target.skew).powi(2)
                    };
                    for _ in 0..3 {
                        let cand = random_tree_with(
                            rng, nvars, &cfg.ops, cfg.init_depth, Some(aggs)
                        );
                        let d = qd_descriptor_of(&cand, train, cfg); // #1084
                        let score = (d.usage - target.usage).powi(2) + (d.skew - target.skew).powi(2);
                        if score < best_score && !(hc && !expr::row_dependent(&cand)) {
                            t = cand;
                            best_score = score;
                        }
                    }
                    expr::simplify(&t)
                });
                trees.push(t);
            }
            // Immigrants are fitted even when the batch defers scoring.
            let fit_immigrants = cfg.fit_iters > 0 && !train.sample.is_multi();
            let inds = fit_and_score(
                trees, workers, cfg, train, fit_sample, fit_immigrants, defer_gpu, counters, rows,
            );
            for (k, ind) in inds.into_iter().enumerate() {
                let slot = pop - immigrants + k;
                GenCounters::count(counters, |c| &c.offspring); // #211
                next[slot] = ind;
                offer(&sink, slot, &next[slot]);
            }
        }
    }

    // #465: fresh lineages at age 0 compete with the older ones. They are scored
    // with the rest of the generation but never offered to the overlap queue,
    // whose result slots cover the first `pop` candidates only.
    if afp {
        let k = afp_immigrants(pop);
        let mut have_const_afp =
            filter_constant && next.iter().any(|i| !expr::row_dependent(&i.tree)); // #477
        let trees: Vec<Node> = (0..k)
            .map(|_| {
                draw_row_dependent(cfg, nvars, &mut have_const_afp, || {
                    expr::simplify(&random_tree_with(rng, nvars, &cfg.ops, cfg.init_depth, Some(aggs)))
                })
            })
            .collect();
        next.extend(fit_and_score(trees, workers, cfg, train, fit_sample, fit, defer_gpu, counters, rows));
    }

    *isl = next;
}

/// #1079: learn the edit success counts of a device-scored generation.
fn learn_mix_at_barrier(islands: &mut [Vec<Ind>], mixes: &mut [MixWindow]) {
    for (pop, mix) in islands.iter_mut().zip(mixes.iter_mut()) {
        let mut counts: MixCounts = [(0, 0); expr::EDIT_KINDS];
        for ind in pop.iter_mut() {
            let Some((parent, used)) = ind.edit.take() else { continue };
            let won = ind.error.is_finite() && (!parent.is_finite() || ind.error < parent);
            for kind in expr::EditKind::ALL {
                if used & (1 << kind.index()) != 0 {
                    counts[kind.index()].0 += 1;
                    counts[kind.index()].1 += won as u64;
                }
            }
        }
        mix.push(counts);
    }
}

/// A user-provided starting expression, after simplification, constant fitting
/// and evaluation on the training sample.
///
/// The tree is in the search's own (normalised input) space. Callers that show
/// formulas to a person should denormalise it first, exactly as they do for an
/// archive entry.
#[derive(Clone, Debug)]
pub struct SeedResult {
    pub tree: Node,
    /// Configured complexity from [`Config::complexity_model`].
    pub complexity: f64,
    /// Training error under [`Config::metric`].
    pub error: f64,
    /// #1117: under `--fit-accept fitness`, whether the seed kept its fitted
    /// constants (`true` also when nothing was fitted or the fit moved nothing).
    /// `None` under `always`.
    pub fit_kept: Option<bool>,
}

/// #131: one GPU scoring batch, reported in `--json` under `gpu.generations`.
#[derive(Clone, Debug, Default)]
pub struct GpuGenStats {
    /// Generation number this batch belongs to.
    pub generation: usize,
    /// Operator occurrences in the programs that ran on the GPU, sorted by
    /// opcode name. Empty only when the batch contained no operator words.
    pub opcodes: BTreeMap<String, usize>,
    /// Programs compiled into the batch.
    pub programs: usize,
    /// #121: compiled programs the kernel accepted verbatim.
    pub native: usize,
    /// Candidates sent to the CPU fallback in the same batch.
    pub fallbacks: usize,
    /// #121: alias of `fallbacks`, matching the issue's JSON name.
    pub unsupported_programs: usize,
    /// #121: wall-clock seconds the CPU fallback pool spent in this batch.
    pub fallback_seconds: f64,
    /// #121: worker threads in the fallback pool.
    pub fallback_workers: usize,
    /// #169: candidates offered to the batched GPU fit.
    pub fit_attempts: usize,
    /// #169: candidates the batched GPU fit returned usable constants for.
    pub fit_gpu: usize,
    /// #169: candidates sent to the exact CPU fallback arm (unsupported,
    /// ill-conditioned or non-finite). #255: the ones beyond
    /// `fit_fallback_bounded` keep their finite device constants and are not
    /// refit, but they are still fallbacks by cause.
    pub fit_fallback: usize,
    /// #169: pending offspring screened before admission.
    pub fit_screened: usize,
    /// #448: candidates with constants fitted without a screening score under
    /// wide admission; `fit_screened + fit_admitted_wide >= fit_attempts`.
    pub fit_admitted_wide: usize,
    /// #169: CPU fallback counts labelled by cause.
    pub fit_fallback_by_cause: BTreeMap<String, usize>,
    /// #265: fallbacks whose CPU refit lowered the exact error, by cause.
    pub fit_fallback_improved_by_cause: BTreeMap<String, usize>,
    /// #1042: routed fallbacks whose device answer beat the CPU refit, by cause.
    pub fit_fallback_device_kept_by_cause: BTreeMap<String, usize>,
    /// #255: wall seconds this generation spent in the exact CPU fallback
    /// fits. A subset of the run's `fit.host_seconds`.
    pub fit_fallback_seconds: f64,
    /// #498: wall seconds this generation spent in the exact host gate of
    /// device proposals. A subset of the run's `fit.host_seconds`.
    pub fit_gate_seconds: f64,
    /// #255: fallbacks held at their finite device constants because the
    /// per-generation bound was reached.
    pub fit_fallback_bounded: usize,
    /// #255: workers the fallback batch used.
    pub fit_fallback_workers: usize,
    /// #589: device results with status 2 (non-finite output) in this generation.
    pub nonfinite: usize,
    /// #640: device results with status 0 and `+inf` from the long/flat
    /// book (trade floor), checked on the CPU like the status-2 ones.
    pub nonfinite_trade_floor: usize,
    /// #856: flat bare constants settled without a pass (`+inf` on the CPU by
    /// the book's own rule), part of `nonfinite + nonfinite_trade_floor` (a slot is in one list or the other).
    pub nonfinite_constant: usize,
    /// #895: of the trade-floor and status-2 slots, those an exact f64 interval bound
    /// of the tree settled without a pass, part of `nonfinite + nonfinite_trade_floor` (a slot is in one list or the other).
    pub nonfinite_bound: usize,
    /// #896: full passes stopped at a non-finite row, and flat passes that skipped the book.
    pub nonfinite_early: usize,
    pub nonfinite_no_book: usize,
    /// #589: of those, the ones the f64 prefix probe did not settle, so a full
    /// CPU pass ran.
    pub nonfinite_full: usize,
    /// #589: of the full passes, the ones whose CPU score is finite.
    pub nonfinite_cpu_finite: usize,
    /// #1080: of `nonfinite_full`, the slots the device check settled
    /// without a pool pass, those it sent back to the pool with more
    /// undecided rows than its list holds, and the refusals of the check
    /// (at most one per run).
    pub nonfinite_device: usize,
    pub nonfinite_device_undecided: usize,
    pub nonfinite_device_refused: usize,
    /// #589: wall seconds of the full CPU passes.
    pub nonfinite_seconds: f64,
}

/// #131: aggregate GPU usage for a run.
#[derive(Clone, Debug, Default)]
pub struct GpuRunStats {
    pub generations: Vec<GpuGenStats>,
    /// #118: measured full-path accounting for every GPU batch in the run.
    /// Unlike `generations`, this is present even when the pipeline path (not
    /// the per-generation barrier) did the scoring.
    pub accounting: crate::gpu_stats::GpuStats,
    /// #169: batched GPU-fit totals for the run.
    pub fit_attempts: usize,
    pub fit_gpu: usize,
    pub fit_fallback: usize,
    /// #169: pending offspring screened before admission.
    pub fit_screened: usize,
    /// #448: candidates with constants fitted without a screening score under
    /// wide admission; `fit_screened + fit_admitted_wide >= fit_attempts`.
    pub fit_admitted_wide: usize,
    /// #169: CPU fallback counts labelled by cause.
    pub fit_fallback_by_cause: BTreeMap<String, usize>,
    /// #265: fallbacks whose CPU refit lowered the exact error, by cause.
    pub fit_fallback_improved_by_cause: BTreeMap<String, usize>,
    /// #1042: routed fallbacks whose device answer beat the CPU refit, by cause.
    pub fit_fallback_device_kept_by_cause: BTreeMap<String, usize>,
    /// #286: finite device answers by label; every entry is a non-fallback.
    pub fit_status_by_label: BTreeMap<String, usize>,
    /// #982: constants removed by the fold before the fit.
    pub fit_fold_count: usize,
    /// #988: fallback refits skipped because the exact f64 start loss was non-finite, by cause.
    pub fit_fallback_skipped_by_cause: BTreeMap<String, usize>,
    /// #982: candidates whose tree the fold changed.
    pub fit_folded: usize,
    /// #169: exact CPU f64 refits of finalists before reporting.
    pub fit_refits: usize,
    /// #495: unique trees considered for the finalist refit.
    pub fit_refit_candidates: usize,
    /// #495: wall seconds of the exact finalist refit windows.
    pub fit_refit_s: f64,
    /// #495: wall seconds of full-data scoring in the finalist rebuild.
    pub fit_rescore_s: f64,
    /// #850: front members that kept their carried constants at the rebuild.
    pub fit_carried_kept: usize,
    /// #169: wall time spent in the batched fit kernels, milliseconds.
    pub fit_ms: f64,
    /// #496: the polish-phase part of `fit_ms`, apportioned by per-block cycles.
    pub fit_polish_ms: f64,
    /// #601: device fit launches, the candidates they carried, longest launch (ms).
    pub fit_calls: usize,
    pub fit_call_candidates: usize,
    pub fit_call_ms_max: f64,
    /// #1075: ordered device calls the synchronous fit was set to (`0` is one
    /// call), and the fallbacks whose exact fit started from a released answer.
    pub fit_release_waves: usize,
    pub fit_tail_early: usize,
    /// #496: arithmetic of the device fit polish.
    pub fit_polish: crate::fit::FitPolish,
    /// #1042: the damped trial budget of the device fit kernel.
    pub fit_max_iters: usize,
    /// #169: wall time spent in the whole fit stage, milliseconds.
    pub fit_host_ms: f64,
    /// #284/#255: summed pool seconds of the CPU fallback fits (overlap plus join wait), milliseconds.
    /// It can exceed `fit_host_ms`; only the join wait lies inside it.
    pub fit_fallback_ms: f64,
    /// #498: wall time of the exact gate of device proposals, milliseconds.
    /// Already included in `fit_host_ms`; report it, never add it again.
    pub fit_gate_ms: f64,
    /// #255: fallbacks held at their finite device constants by the
    /// per-generation bound.
    pub fit_fallback_bounded: usize,
    /// #255: largest worker count the fallback batch used.
    pub fit_fallback_workers: usize,
    /// #255: configured per-generation fallback cap (`0` = unbounded).
    pub fit_fallback_max: usize,
    /// Rows of the device fit twin: the fit subsample, else the fit rows of a
    /// fit view (#971), else every row; `0` without a device fit.
    pub fit_rows: usize,
    /// Rows the device evaluator scores.
    pub score_rows: usize,
    /// Bytes of the f64 fit twin resident on the device; `0` without a
    /// device fit.
    pub fit_twin_bytes: u64,
    /// Hash of the fixed fit subsample rows, or `None` for a full fit.
    pub fit_subsample_hash: Option<u64>,
    /// #223: the admission the deferred fit ran under.
    pub fit_admission: crate::fit::FitAdmission,
    /// #284: run-scoped stage/device ledger. `Default` is an empty ledger, so
    /// every existing fixture that builds `GpuRunStats` still compiles.
    pub ledger: crate::gpu_stats::RunLedger,
    /// #293: the device memory plan the run was built under.
    pub memory_plan: Option<crate::memory::DevicePlan>,
    /// #293: the device allocation ledger at the end of the run.
    pub observed: Option<crate::memory::DeviceObserved>,
    /// #481: the objective the device scored candidates by, `None` for a
    /// fit-only or exact-statistic evaluator.
    pub score_objective: Option<crate::metrics::ScoreObjective>,
}

pub struct Outcome {
    pub archive: Archive,
    pub test_errors: Vec<f64>,
    pub generations: usize,
    /// #256: true only when the engine declared the run finished early (the
    /// `solved` or `patience` stop) **and** the final `percent_converged` is at
    /// least [`crate::progress_stats::CONVERGED_THRESHOLD`]. A `time_budget`
    /// stop is never convergence; read [`Outcome::stop_reason`] for why the
    /// loop ended.
    pub converged_early: bool,
    /// The seeds that were accepted, in command-line order. Empty when the run
    /// was not seeded.
    pub seeds: Vec<SeedResult>,
    // #18: convergence statistics at the end of the run.
    pub convergence: Convergence,
    /// #85: effective rows per generation used to fit constants, or `0` when
    /// screening is off. Never larger than the training sample.
    pub fit_samples: usize,
    /// #116: effective `--fit-rows` request used to fit constants, or `0` when
    /// the full training sample was used. This is the fit-only screen; every
    /// reported error and every archived constant is refit on all rows.
    pub fit_rows: usize,
    /// #85: whether the reported archive was refit on the full training sample.
    pub archive_refit: bool,
    /// #86: effective rows per generation used for scoring and fitting, or `0`
    /// when the full training sample was used (off, exact no-op, or a request
    /// widened above the break-even).
    pub predictor_samples: usize,
    /// #141: the backend that actually guided the generations, recorded from
    /// what ran rather than inferred from the flags. Reported errors are
    /// always rebuilt on the CPU in `f64` regardless of this value.
    pub backend: crate::backend::Kind,
    /// #141: why the CPU ran instead of the GPU (missing feature, no device,
    /// unsupported objective or a CUDA error).
    pub backend_reason: Option<String>,
    /// #141: the device that guided the search, when `backend` is `gpu`.
    pub device: Option<String>,
    /// #131: which native opcodes and how many CPU fallbacks each GPU batch
    /// used. `None` when the run did not use the GPU.
    pub gpu: Option<GpuRunStats>,
    /// #290: calibrated per-stage cost model and the route ledger for this run.
    pub dispatch: crate::dispatch::DispatchReport,
    /// #120: quality-diversity coverage report, or `None` when the layer is off.
    pub qd: Option<QdReport>,
    /// #211: why the generation loop stopped: `solved` (an error at or below
    /// the solved floor), `patience` (no improvement for `--patience`
    /// generations), `time_budget`, or `generations` (the
    /// budget ran out). Read
    /// by the development log's `run_end` event; it is not printed, so the
    /// default output is unchanged.
    pub stop_reason: &'static str,
    /// #466: what the front prune did; all zero unless `--prune` is given.
    pub prune: PruneReport,
    /// #482: offspring scored over the run, summed over islands and
    /// generations, including generations before a resume.
    pub candidates_evaluated: u64,
    /// #848: every candidate had a fixed position, so the front keeps them.
    pub fixed_position_fallback: bool,
    /// #1117: the `--fit-accept fitness` decisions of the whole run, by path,
    /// including the generations before a resume (#1450); `None` under `always`.
    pub fit_accept: Option<FitAcceptReport>,
    /// #855: the run stopped on `time_budget` under `--interim-chunk`, or
    /// #1019 reached the generation limit with too little wall budget left
    /// for the final refit (`wall.final_deferred`). The
    /// search state is saved; `archive` is the search archive at the last
    /// generation, `test_errors` is empty and no end-of-run report ran.
    pub interim: bool,
    /// #1019: what the process-clock budget did in this chunk.
    pub wall: crate::wall_budget::WallReport,
    /// #1348: the `convergence` readings continue every generation of the run.
    /// False only for a resume from a checkpoint that predates the saved tracker.
    pub convergence_exact: bool,
    /// #1082: distinct long/flat books of the final population under
    /// `--fitness pnl` on the node path; `None` otherwise.
    pub books: Option<crate::devlog::BookCounts>,
}

/// #256: the reported `converged_early`. `stopped` is the loop-control flag
/// (`solved`, `patience` or a terminal checkpoint); it stays separate so those
/// stops remain terminal in a checkpoint even when the run did not converge.
fn reported_converged_early(stopped: bool, convergence: &Convergence) -> bool {
    stopped && convergence.percent_converged >= crate::progress_stats::CONVERGED_THRESHOLD
}

impl Outcome {
    /// #256: the loop ended before the generation budget ran out, for any
    /// reason (`solved`, `patience`, `time_budget`, `already_stopped`).
    pub fn stopped_early(&self) -> bool {
        self.stop_reason != "generations"
    }
}

/// Run a search once, from a fresh start.
///
/// This is the historical entry point. It delegates to [`run_resumable`] with
/// no checkpoint and no callback, so its behaviour is unchanged bit for bit.
pub fn run(cfg: &Config, train: &Sample, test: &Sample) -> Outcome {
    run_search(cfg, train, test, None, 0, &[], None)
        .unwrap_or_else(|e| panic!("search failed: {}", e))
}

/// #604: [`run_seeded`] returning the error (a device failure under an explicit `--gpu`)
/// instead of panicking.
pub fn run_seeded_checked(
    cfg: &Config,
    train: &Sample,
    test: &Sample,
    seeds: &[Node],
) -> Result<Outcome, String> {
    run_search(cfg, train, test, None, 0, seeds, None)
}

/// Run a search from a fresh start with prior solutions injected.
///
/// Every seed is simplified, its constants are fitted on the training sample
/// and its error is evaluated before the first generation. It is then inserted
/// into the archive and into the initial population of **every** island, so an
/// island keeps the seed until migration even when it would not have found it
/// itself. Structurally identical seeds are inserted once.
///
/// A seed is an elite: it is inserted even when its complexity exceeds
/// `cfg.max_complexity`, which otherwise limits generated offspring only.
pub fn run_seeded(cfg: &Config, train: &Sample, test: &Sample, seeds: &[Node]) -> Outcome {
    run_seeded_checked(cfg, train, test, seeds)
        .unwrap_or_else(|e| panic!("search failed: {}", e))
}

/// Run a search, optionally continuing a checkpoint, and report snapshots.
///
/// A snapshot is handed to `on_checkpoint` after every `save_every`
/// generations (when non-zero) and once more before the final archive is
/// rebuilt, so a save always includes the state at a generation boundary.
/// The callback must not mutate the search; saving therefore cannot change the
/// result.
///
/// When `resume` is `Some`, the checkpoint's data fingerprint is checked
/// against `train`/`test` and its search settings must match `cfg`; the
/// generation budget in `cfg` may be larger than the saved one (to continue a
/// run), but never smaller. Any mismatch is a descriptive `Err`.
pub fn run_resumable(
    cfg: &Config,
    train: &Sample,
    test: &Sample,
    resume: Option<Checkpoint>,
    save_every: usize,
    on_checkpoint: impl FnMut(&Checkpoint),
) -> Result<Outcome, String> {
    run_resumable_seeded(
        cfg,
        train,
        test,
        resume,
        save_every,
        &[],
        on_checkpoint,
    )
}

/// [`run_resumable`] with prior solutions injected, exactly as
/// [`run_seeded`] describes.
///
/// Seeds are not part of the checkpoint format: on resume they are added to
/// the loaded populations and archive, so a caller that wants the identical
/// resumed trajectory should not pass them again.
pub fn run_resumable_seeded(
    cfg: &Config,
    train: &Sample,
    test: &Sample,
    resume: Option<Checkpoint>,
    save_every: usize,
    seeds: &[Node],
    mut on_checkpoint: impl FnMut(&Checkpoint),
) -> Result<Outcome, String> {
    run_search(
        cfg,
        train,
        test,
        resume,
        save_every,
        seeds,
        Some(&mut on_checkpoint),
    )
}

type CheckpointFn<'a> = &'a mut dyn FnMut(&Checkpoint);

/// #256: a checkpoint is also taken when this many wall seconds have passed
/// since the last one, so a run whose generations take minutes does not lose
/// hours to a crash between two `--save-every` boundaries. `RCSR_CHECKPOINT_INTERVAL_S`
/// overrides it (the tests use a tiny value).
const CHECKPOINT_MAX_INTERVAL_S: f64 = 900.0;

fn checkpoint_interval_s() -> f64 {
    std::env::var("RCSR_CHECKPOINT_INTERVAL_S")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(CHECKPOINT_MAX_INTERVAL_S)
}

/// Whether a boundary checkpoint is due after `gens_done` generations.
fn checkpoint_due(save_every: usize, gens_done: usize, since_last: f64, interval_s: f64) -> bool {
    save_every > 0 && (gens_done % save_every == 0 || since_last >= interval_s)
}

/// #1117: the run total for the run JSON, or `None` under `always`.
fn fit_accept_report(cfg: &Config, run: &FitAcceptCounts) -> Option<FitAcceptReport> {
    (cfg.fit_accept == FitAccept::Fitness).then(|| run.snapshot())
}

/// #1117: the `--fit-accept fitness` decisions made since the previous call, or
/// `None` under `always`. `mark` is the run total at that call.
fn fit_accept_delta(cfg: &Config, run: &FitAcceptCounts, mark: &mut FitAcceptReport) -> Option<(u64, u64)> {
    let now = run.snapshot();
    let (a0, r0) = mark.totals();
    let (a1, r1) = now.totals();
    *mark = now;
    (cfg.fit_accept == FitAccept::Fitness).then(|| (a1 - a0, r1 - r0))
}

/// #1022: report one generation's development-log record once its restarts are
/// known.
fn flush_dev_generation(
    cfg: &Config,
    rec: Option<crate::devlog::GenRecord>,
    restarts: usize,
    policy: &IslandPolicy,
    fit_accept: Option<(u64, u64)>,
) {
    if let (Some(report), Some(mut rec)) = (&cfg.dev_log, rec) {
        rec.fit.accept = fit_accept; // #1117
        rec.restarts = restarts;
        rec.restarts_total = policy.restarts_total();
        rec.isolated = policy.isolated_count();
        rec.migrants = policy.migrants().sent;
        rec.migrants_skipped = policy.migrants().skipped;
        report(&rec);
    }
}

/// #1090: join every island thread of one generation, then fail if any of them
/// panicked. A panicking island leaves its population, generator and mix
/// window half updated, so the generation must not reach the archive or a
/// checkpoint.
fn join_islands(handles: Vec<std::thread::ScopedJoinHandle<'_, ()>>, gen: usize) -> Result<(), String> {
    let panics: Vec<String> = handles
        .into_iter()
        .enumerate()
        .filter_map(|(i, h)| {
            let payload = h.join().err()?;
            Some(format!("island {i} panicked in generation {gen}: {}", panic_text(payload.as_ref())))
        })
        .collect();
    if panics.is_empty() {
        Ok(())
    } else {
        Err(panics.join("; "))
    }
}

/// #1090: the message of a panic payload.
fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(text) = payload.downcast_ref::<&str>() {
        text.to_string()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// Best error of one population.
fn population_best(pop: &[Ind]) -> f64 {
    pop.iter().map(|i| i.error).fold(f64::INFINITY, f64::min)
}

#[allow(clippy::too_many_arguments)]
fn snapshot(
    cfg: &Config,
    backend: Backend,
    process_backend: crate::backend::Kind,
    gens_done: usize,
    stopped_early: bool,
    best_prev: f64,
    no_improve: usize,
    archive: &Archive,
    islands: &[Vec<Ind>],
    rngs: &[Mt],
    policy: &IslandPolicy, // #1022 #1081
    mixes: &[MixWindow],
    main_rng: &Mt,
    train: &Sample,
    test: &Sample,
    final_archive: Option<&Archive>,
    candidates_evaluated: u64,
    qd: Option<&QdArchive>, // #1166
    progress: &ProgressStats, // #1348
    fit_accept: Option<FitAcceptReport>, // #1450
) -> Checkpoint {
    let (words, idx) = main_rng.state();
    Checkpoint {
        config: cfg.clone(),
        backend,
        process_backend: Some(process_backend),
        config_hash: crate::checkpoint::config_hash(cfg),
        refit_band_unknown: false,
        calibration_record: Some(crate::checkpoint::CalibrationRecord::of(&cfg.calibration)),
        generations: gens_done,
        stopped_early,
        best_prev,
        no_improve,
        train: crate::checkpoint::fingerprint(train),
        test: crate::checkpoint::fingerprint(test),
        archive: Archive {
            items: archive.items.clone(),
            cap: archive.cap,
        },
        islands: islands
            .iter()
            .zip(rngs.iter())
            .enumerate()
            .map(|(i, (pop, rng))| {
                let (words, idx) = rng.state();
                IslandState {
                    rng: Mt::from_state(*words, idx),
                    mix: mixes.get(i).cloned().unwrap_or_default(),
                    stall: policy.stall(i),
                    front: policy.island_front(i).to_vec(), // #1070
                    population: pop.iter().map(Ind::to_checkpoint).collect(),
                }
            })
            .collect(),
        stagnant: policy.stagnant().to_vec(),
        main_rng: Mt::from_state(*words, idx),
        // #256: the search state is f32 proxy fitness on the GPU. The refit
        // archive the run reports travels beside it, not instead of it.
        error_kind: crate::checkpoint::ErrorKind::for_backend(backend),
        final_archive: final_archive.map(|a| Archive {
            items: a.items.clone(),
            cap: a.cap,
        }),
        identity: Some(crate::provenance::BuildIdentity::current(
            backend == Backend::Gpu,
        )),
        target_spec: None,
        split_intervals: None,
        candidates_evaluated,
        // #1166: trajectory state only under the policy; a passive archive is
        // rebuilt on resume, so its checkpoint keeps its bytes.
        qd: qd.filter(|_| cfg.qd_policy).map(QdArchive::state),
        progress: Some(progress.snapshot()), // #1348
        fit_accept,
        books_saved: cfg.same_book_guard || !cfg.fitness.is_metric(),
    }
}

/// The backend that scored the generations of this process: what the outcome
/// and the cost sidecar report. A device that only fits (`defer_gpu`) does not
/// make it `Gpu`; the checkpoint identity field is a separate value.
fn scoring_kind(gpu_used: bool) -> crate::backend::Kind {
    if gpu_used {
        crate::backend::Kind::Gpu
    } else {
        crate::backend::Kind::Cpu
    }
}

/// The `backend` identity field of a checkpoint, the one value every snapshot of a
/// process writes. A device that only fits (`fit_only_device`) leaves the host
/// scoring, so such a run is a `cpu` run unless it scored on the device (`gpu_used`).
pub fn checkpoint_backend(defer_gpu: bool, fit_only_device: bool, gpu_used: bool) -> Backend {
    if (defer_gpu && !fit_only_device) || gpu_used {
        Backend::Gpu
    } else {
        Backend::Cpu
    }
}

fn emit(on_checkpoint: &mut Option<CheckpointFn<'_>>, cp: &Checkpoint) {
    if let Some(cb) = on_checkpoint.as_deref_mut() {
        cb(cp);
    }
}

/// #197: how close to `0` or `1` a fitted constant must be to count as a
/// neutral identity. This is the explicit seed-canonicalisation tolerance.
const SEED_IDENTITY_TOL: f64 = 1e-12;

/// #197: remove neutral identity nodes from a fitted seed.
///
/// A domain-safe simplifier may keep `0 + x`, `x - 0`, `1 * x`, `x / 1`,
/// `x ^ 1` and `-(-x)` because it cannot prove the operand finite, or because
/// it is preserving the sign of a zero. For a user-supplied seed those nodes
/// are noise: they make the seed's structural hash and complexity differ from
/// the identical expression the search itself generates. The search then finds
/// the smaller tree, which correctly dominates and removes the seed from the
/// Pareto front, and the seed appears to have been lost.
///
/// Seeds are canonicalised here, after fitting, so that `2 * sqrt(m / k) + 0`
/// is the same tree as `sqrt(m / k)` regardless of how conservative the
/// simplifier is. A neutral constant is one within [`SEED_IDENTITY_TOL`] of
/// `0` or `1`, because the fitter lands on `6e-18` rather than exact zero for
/// an offset it has driven to zero. That tolerance is an explicit, documented
/// approximation: the dropped term changes the seed's value by less than
/// `1e-12`, far below the error the search compares. The rewrite otherwise
/// preserves the value for finite inputs, `NaN` and the infinities.
fn canonicalize_seed(n: &Node) -> Node {
    use Op::*;
    let mut m = Node {
        op: n.op,
        val: n.val,
        kids: n.kids.iter().map(canonicalize_seed).collect(),
        block: n.block.clone(),
    };
    if m.op == Const || m.op == Input {
        return m;
    }
    if m.op.is_custom() {
        if let Some(block) = &mut m.block {
            block.body = canonicalize_seed(&block.body);
        }
        return m;
    }
    let zero = |k: &Node| k.op == Const && k.val.abs() < SEED_IDENTITY_TOL;
    let one = |k: &Node| k.op == Const && (k.val - 1.0).abs() < SEED_IDENTITY_TOL;
    match m.op {
        Add => {
            if zero(&m.kids[0]) {
                return m.kids[1].clone();
            }
            if zero(&m.kids[1]) {
                return m.kids[0].clone();
            }
        }
        Sub => {
            if zero(&m.kids[1]) {
                return m.kids[0].clone();
            }
        }
        Mul => {
            if one(&m.kids[0]) {
                return m.kids[1].clone();
            }
            if one(&m.kids[1]) {
                return m.kids[0].clone();
            }
        }
        Div => {
            if one(&m.kids[1]) {
                return m.kids[0].clone();
            }
        }
        Pow => {
            if one(&m.kids[1]) {
                return m.kids[0].clone();
            }
        }
        Neg => {
            if m.kids[0].op == Neg && m.kids[0].kids.len() == 1 {
                return m.kids[0].kids[0].clone();
            }
        }
        _ => {}
    }
    m
}

/// Simplify each seed, fit its constants on the training sample and evaluate
/// it, in that order. A seed that is structurally identical to an earlier one
/// (after simplification and again after fitting) is dropped: the archive and
/// every island need it once.
fn prepare_seeds(
    cfg: &Config,
    train: &EvalSample, // #27 sample + cached SoA columns
    seeds: &[Node],
    aggs: &AggTable,
    counts: Option<&FitAcceptCounts>, // #1117
) -> Vec<(Ind, Option<bool>)> {
    let mut out: Vec<(Ind, Option<bool>)> = Vec::new();
    // Two sets: one for the simplified input form (so a repeated line is
    // dropped even before fitting) and one for the fitted tree (so two
    // different starts that converge to the same expression count once).
    let mut seen_input: HashSet<u64> = HashSet::new();
    let mut seen_fitted: HashSet<u64> = HashSet::new();
    for seed in seeds {
        let mut tree = expr::simplify(seed);
        // A parsed seed carries unresolved aggregates (`val = NaN`); resolve
        // them against the training sample before anything evaluates it.
        if expr::bind_aggregates(&mut tree, aggs).is_err() {
            continue;
        }
        if !seen_input.insert(expr::structural_hash(&tree)) {
            continue;
        }
        // #15: multi-output fits per output inside the evaluator.
        // #14: otherwise fit on the objective the metric actually scores.
        let mut fitted = None;
        let mut before = None; // #1117
        if cfg.fit_iters > 0 && !train.sample.is_multi() {
            // #982: a seed in standardised inputs, `c*(x*s + m) + d`, has
            // redundant constants; fold them so the fit is identified.
            tree = crate::fold::fold_constants(&tree).0;
            before = (cfg.fit_accept == FitAccept::Fitness).then(|| tree.clone());
            fitted = fit_constants(&mut tree, cfg, train.sample, train.sample); // #85 #87
            tree = expr::simplify(&tree);
        }
        // #197: make the fitted seed the same canonical tree the search would
        // generate, so a neutral term in the user's text cannot make the seed
        // structurally distinct (and therefore dominated) later.
        tree = canonicalize_seed(&tree);
        tree = expr::simplify(&tree);
        let mut ind = Ind::evaluated_fitted(tree, fitted, train, cfg); // #25 #87
        // #1117: under `--fit-accept fitness` the seed keeps its fit only when
        // the pre-fit seed, canonicalised the same way, does not score better.
        let mut fit_kept = (cfg.fit_accept == FitAccept::Fitness).then_some(true);
        let before = before.map(|b| expr::simplify(&canonicalize_seed(&expr::simplify(&b))));
        if let Some(before) = before.filter(|b| expr::structural_hash(b) != expr::structural_hash(&ind.tree)) {
            let unfitted = Ind::evaluated(before, train, cfg);
            let (winner, kept) = accept_fit(unfitted, ind);
            if let Some(counts) = counts {
                counts.record(FitPath::Seed, kept);
            }
            ind = winner;
            fit_kept = Some(kept);
        }
        if !seen_fitted.insert(expr::structural_hash(&ind.tree)) {
            continue;
        }
        out.push((ind, fit_kept));
    }
    out
}


/// #122: whether a run can use the flat postfix variation engine.
///
/// The engine owns variation, structural hashing and duplicate rejection. It
/// deliberately refuses configurations whose semantics it cannot reproduce
/// exactly, rather than silently changing them:
///
/// * constant fitting (`--fit-iters > 0`) stays on the owned-tree path (#116);
/// * aggregates, custom blocks and dimension constraints need the full `Node`
///   machinery and fall back to it as a whole;
/// * a custom complexity model or a population below the 4 096-genome gate
///   keeps the historical loop, where it is already cheap.
#[cfg(feature = "cuda")]
fn postfix_variation_for(cfg: &Config, train: &Sample) -> Result<Variation, String> {
    if let Some(flag) = cfg.node_variation_flag() {
        return Err(format!("{} is a node-path setting", flag));
    }
    if cfg.selection == Selection::Afp {
        return Err("--selection afp runs on the node path".to_string());
    }
    if cfg.selection == Selection::Lexicase {
        return Err("--selection lexicase runs on the node path".to_string()); // #1023
    }
    if cfg.same_book_guard {
        return Err("--same-book-guard runs on the node path".to_string()); // #1082
    }
    if cfg.fit_iters != 0 {
        return Err("constant fitting is enabled".to_string());
    }
    // #288: the flat arena is scored by the objective kernel through
    // `eval_pool`; an exact order-statistic/rank run must use the tree scorer
    // over flattened plans, so it stays on the owned-tree loop rather than
    // being ranked by an SSE proxy.
    if crate::metrics::ScoreStat::for_metric(cfg.metric).is_some() {
        return Err("exact order/rank scoring uses the tree scorer".to_string());
    }
    if cfg.islands.max(1) * cfg.pop < 4096 {
        return Err(format!(
            "population {} is below the 4096-genome gate",
            cfg.islands.max(1) * cfg.pop
        ));
    }
    if train.is_multi() {
        return Err("multi-output objective".to_string());
    }
    if cfg.complexity_model != crate::complexity::ComplexityModel::default() {
        return Err("custom complexity model".to_string());
    }
    if cfg.units.is_some() || cfg.require_dimensions {
        return Err("dimension constraints".to_string());
    }
    if cfg.fit_samples > 0 || cfg.predictor_samples.is_some() {
        return Err("screening or predictor subsampling".to_string());
    }
    if cfg.qd_bins > 0 {
        return Err("quality-diversity archive".to_string());
    }
    if !expr::current_blocks().is_empty() {
        return Err("custom building blocks".to_string());
    }
    // #287: the flat arena carries programs, not the per-candidate constant
    // count the AIC family's penalty needs. Keep that family on the owned-tree
    // path, where `count_constants(tree)` is available for every candidate.
    if search_score_objective(cfg).is_some_and(|o| o.needs_constants()) {
        return Err("parameter-aware metric needs per-candidate constants".to_string());
    }
    // The pass-through path must never score a metric without a native
    // objective (the #236 defect). `gpu` is only built when this holds, but the
    // gate is asserted here so a future caller cannot bypass it. #481: under
    // `--fitness pnl` the objective is the long/flat regret.
    if search_score_objective(cfg).is_none() {
        return Err("metric has no native score objective".to_string());
    }
    let width = crate::genome::width_for(cfg.max_complexity);
    Variation::new(
        width,
        train.x.first().map(|r| r.len()).unwrap_or(0),
        cfg.max_complexity,
        cfg.seed,
        &cfg.ops,
        cfg.init_depth,
        cfg.dedup,
    )
}

/// #211: a cheap copy of the GPU ledger, used to take a per-generation delta.
///
/// The run-level counters are monotone, so subtracting a snapshot from the one
/// taken at the next generation boundary gives that generation's share without
/// adding a second accounting path. `programs`/`native`/`fallbacks`
/// come from the batch stats keyed by generation and are therefore not
/// subtracted.
#[derive(Clone, Debug, Default)]
pub struct GpuSnapshot {
    pub accounting: crate::gpu_stats::GpuStats,
    pub fit_attempts: usize,
    pub fit_gpu: usize,
    pub fit_fallback: usize,
    pub fit_fallback_by_cause: BTreeMap<String, usize>,
    /// #265: fallbacks whose CPU refit lowered the exact error, by cause.
    pub fit_fallback_improved_by_cause: BTreeMap<String, usize>,
    pub fallback_s: f64,
    pub fallback_workers: usize,
    pub programs: usize,
    pub native: usize,
    pub fallbacks: usize,
    /// #589: device status-2 results, the full CPU passes among them, those
    /// finite on the CPU, and the wall seconds of the passes.
    pub nonfinite: usize,
    pub nonfinite_trade_floor: usize,
    /// #856: flat bare constants settled without a pass (`+inf` on the CPU by
    /// the book's own rule), part of `nonfinite + nonfinite_trade_floor` (a slot is in one list or the other).
    pub nonfinite_constant: usize,
    /// #895: of the trade-floor and status-2 slots, those an exact f64 interval bound
    /// of the tree settled without a pass, part of `nonfinite + nonfinite_trade_floor` (a slot is in one list or the other).
    pub nonfinite_bound: usize,
    /// #896: full passes stopped at a non-finite row, and flat passes that skipped the book.
    pub nonfinite_early: usize,
    pub nonfinite_no_book: usize,
    pub nonfinite_full: usize,
    pub nonfinite_cpu_finite: usize,
    /// #1080: device check counters of the generation.
    pub nonfinite_device: usize,
    pub nonfinite_device_undecided: usize,
    pub nonfinite_device_refused: usize,
    pub nonfinite_seconds: f64,
    /// #256: host-clock wall of the fit stage windows (device call, gate, write-back, join wait for CPU fallbacks). Fallbacks that run on pool workers beside the device call are not part of it.
    pub fit_host_s: f64,
    /// #256: summed pool seconds of CPU fit fallbacks (overlap plus join wait). It can exceed `fit_host_s` because fallbacks run on parallel pool workers.
    pub fit_fallback_s: f64,
    /// #498: exact host gate wall, a subset of `fit_host_s`.
    pub fit_gate_s: f64,
    pub fit_fallback_workers: usize,
}

impl GpuSnapshot {
    /// Everything that happened after `earlier`.
    pub fn since(&self, earlier: &GpuSnapshot) -> GpuSnapshot {
        let mut causes = self.fit_fallback_by_cause.clone();
        for (name, count) in &earlier.fit_fallback_by_cause {
            let entry = causes.entry(name.clone()).or_insert(0);
            *entry = entry.saturating_sub(*count);
        }
        causes.retain(|_, v| *v > 0);
        let mut improved = self.fit_fallback_improved_by_cause.clone();
        for (name, count) in &earlier.fit_fallback_improved_by_cause {
            let entry = improved.entry(name.clone()).or_insert(0);
            *entry = entry.saturating_sub(*count);
        }
        improved.retain(|_, v| *v > 0);
        GpuSnapshot {
            accounting: self.accounting.since(&earlier.accounting),
            fit_attempts: self.fit_attempts.saturating_sub(earlier.fit_attempts),
            fit_gpu: self.fit_gpu.saturating_sub(earlier.fit_gpu),
            fit_fallback: self.fit_fallback.saturating_sub(earlier.fit_fallback),
            fit_fallback_by_cause: causes,
            fit_fallback_improved_by_cause: improved,
            fallback_s: (self.fallback_s - earlier.fallback_s).max(0.0),
            fallback_workers: self.fallback_workers.max(earlier.fallback_workers),
            programs: self.programs,
            native: self.native,
            fallbacks: self.fallbacks,
            nonfinite: self.nonfinite,
            nonfinite_trade_floor: self.nonfinite_trade_floor,
            nonfinite_constant: self.nonfinite_constant,
            nonfinite_bound: self.nonfinite_bound,
            nonfinite_early: self.nonfinite_early,
            nonfinite_no_book: self.nonfinite_no_book,
            nonfinite_full: self.nonfinite_full,
            nonfinite_cpu_finite: self.nonfinite_cpu_finite,
            nonfinite_device: self.nonfinite_device,
            nonfinite_device_undecided: self.nonfinite_device_undecided,
            nonfinite_device_refused: self.nonfinite_device_refused,
            nonfinite_seconds: self.nonfinite_seconds,
            fit_host_s: (self.fit_host_s - earlier.fit_host_s).max(0.0),
            fit_fallback_s: (self.fit_fallback_s - earlier.fit_fallback_s).max(0.0),
            fit_gate_s: (self.fit_gate_s - earlier.fit_gate_s).max(0.0),
            fit_fallback_workers: self.fit_fallback_workers.max(earlier.fit_fallback_workers),
        }
    }
}

/// #284: read the always-on stage clock and reset the mark.
fn stage_lap(mark: &mut std::time::Instant) -> f64 {
    let now = std::time::Instant::now();
    let d = now.duration_since(*mark).as_secs_f64();
    *mark = now;
    d
}

/// #256: take `fit_s` seconds of fit-stage wall out of the windows it ran in,
/// in the given order (`[eval, prep, search]`), never below zero. Returns the
/// reduced windows and the fit seconds actually placed, so the windows plus the
/// fit phase still add up to what they added up to before.
fn split_fit_window(mut windows: [f64; 3], fit_s: f64) -> ([f64; 3], f64) {
    let mut placed = 0.0;
    let mut remaining = if fit_s.is_finite() { fit_s.max(0.0) } else { 0.0 };
    for w in windows.iter_mut() {
        let take = remaining.min(*w);
        *w -= take;
        placed += take;
        remaining -= take;
    }
    (windows, placed)
}

/// #211: read the clock and reset the mark. A no-op (0.0) with no log attached.
fn dev_lap(mark: &mut Option<std::time::Instant>) -> f64 {
    match mark.as_mut() {
        Some(t) => {
            let now = std::time::Instant::now();
            let d = now.duration_since(*t).as_secs_f64();
            *t = now;
            d
        }
        None => 0.0,
    }
}

/// #211: hash of the island RNG states at a generation boundary.
///
/// Two runs that agree on this key at the same generation saw the same random
/// stream; a comparison between logs can therefore tell "different data" from
/// "different randomness".
fn dev_rng_key(rngs: &[Mt], main: &Mt) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut mix = |w: u32| {
        h ^= w as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for r in rngs {
        let (words, idx) = r.state();
        mix(idx as u32);
        for &w in words.iter() {
            mix(w);
        }
    }
    let (words, idx) = main.state();
    mix(idx as u32);
    for &w in words.iter() {
        mix(w);
    }
    h
}

/// #211: assemble one generation's development record.
///
/// Called only when a development log is attached, so the quantile sorts below
/// never run on a normal search. `errors` are this generation's finite
/// population errors and `island_best` its per-island minima, both measured by
/// the caller (the owned-tree and flat-arena loops read different state).
#[allow(clippy::too_many_arguments)]
fn dev_generation(
    generation: usize,
    cfg: &Config,
    errors: Vec<f64>,
    island_best: Vec<f64>,
    archive: &Archive,
    convergence: Convergence,
    rng_key: u64,
    t: f64,
    phases: [f64; 5],
    counters: Option<&GenCounters>,
    offers: usize,
    admissions: usize,
    refits: usize,
    gpu: Option<GpuSnapshot>,
    qd: Option<crate::devlog::QdGen>,
) -> crate::devlog::GenRecord {
    let q = |p: f64| crate::diagnostics::quantile(&errors, p);
    let best_error = errors.iter().copied().fold(f64::INFINITY, f64::min);
    let points: Vec<(f64, f64)> = archive.items.iter().map(|s| (s.cost, s.error)).collect();
    let (fit, fallback_s, fallback_workers) = match &gpu {
        Some(g) => (
            crate::devlog::FitGen {
                attempts: g.fit_attempts,
                gpu: g.fit_gpu,
                fallback: g.fit_fallback,
                refits,
                fallback_by_cause: g
                    .fit_fallback_by_cause
                    .iter()
                    .map(|(k, v)| (k.clone(), *v))
                    .collect(),
                fallback_improved_by_cause: g
                    .fit_fallback_improved_by_cause
                    .iter()
                    .map(|(k, v)| (k.clone(), *v))
                    .collect(),
                host_seconds: g.fit_host_s,
                fallback_seconds: g.fit_fallback_s,
                gate_seconds: g.fit_gate_s,
                fallback_workers: g.fit_fallback_workers,
                threshold_moves: cfg.fit_thresholds.then(crate::fit::threshold_moves),
                accept: None,
            },
            g.fallback_s,
            g.fallback_workers,
        ),
        None => (
            crate::devlog::FitGen {
                refits,
                threshold_moves: cfg.fit_thresholds.then(crate::fit::threshold_moves),
                accept: None,
                ..Default::default()
            },
            0.0,
            0,
        ),
    };
    let gpu_rec = gpu.as_ref().map(|g| crate::devlog::GpuGen {
        batches: g.accounting.batches,
        programs: g.programs.max(g.accounting.programs as usize) as u64,
        kernel_s: g.accounting.kernel_s,
        wall_s: g.accounting.wall_s,
        duty: g.accounting.duty_cycle(),
        native: g.native,
        fallbacks: g.fallbacks,
        fallback_s: g.fallback_s,
        fallback_workers: g.fallback_workers,
        nonfinite: g.nonfinite,
        nonfinite_trade_floor: g.nonfinite_trade_floor,
        nonfinite_constant: g.nonfinite_constant,
        nonfinite_bound: g.nonfinite_bound,
        nonfinite_early: g.nonfinite_early,
        nonfinite_no_book: g.nonfinite_no_book,
        nonfinite_full: g.nonfinite_full,
        nonfinite_cpu_finite: g.nonfinite_cpu_finite,
        nonfinite_device: g.nonfinite_device,
        nonfinite_device_undecided: g.nonfinite_device_undecided,
        nonfinite_device_refused: g.nonfinite_device_refused,
        nonfinite_seconds: g.nonfinite_seconds,
    });
    // #256: the GPU fit stage runs inside the evaluator window (and, with
    // screening, inside the carried-refit and island windows). It is its own
    // phase, taken out of those windows in that order, so the phases still sum
    // to the generation wall and `eval` is evaluation alone.
    let (windows, fit_s) = split_fit_window([phases[2], phases[0], phases[1]], fit.host_seconds);
    crate::devlog::GenRecord {
        generation,
        total_generations: cfg.generations,
        t,
        wall_s: phases.iter().sum(),
        prep_s: windows[1],
        search_s: windows[2],
        eval_s: windows[0],
        select_s: phases[3],
        archive_s: phases[4],
        fit_s,
        // Island-thread fitting plus the exact CPU fallback fits, which run on
        // the pool and are otherwise invisible to the counters (wall seconds).
        fit_cpu_s: GenCounters::seconds(counters, |c| &c.fit_ns) + fit.fallback_seconds,
        // Candidate scoring plus the evaluator's CPU fallback pool (wall).
        eval_cpu_s: GenCounters::seconds(counters, |c| &c.eval_ns) + fallback_s,
        phase_b_s: GenCounters::seconds(counters, |c| &c.batch_ns),
        post_fit_drops: GenCounters::total(counters, |c| &c.post_fit_drops) as usize,
        reevals: GenCounters::total(counters, |c| &c.reevals) as usize,
        constant_rejected: GenCounters::total(counters, |c| &c.constant) as usize,
        fixed_position_rejected: GenCounters::total(counters, |c| &c.fixed_position) as usize,
        best_error,
        p05: q(0.05),
        p25: q(0.25),
        median: q(0.5),
        p75: q(0.75),
        p95: q(0.95),
        pareto_size: archive.items.len(),
        hypervolume: crate::qd::fixed_reference_hypervolume(&points, 1.0),
        archive_hash: archive.hash(),
        offers,
        admissions,
        attempts: GenCounters::total(counters, |c| &c.attempts) as usize,
        duplicates: GenCounters::total(counters, |c| &c.duplicates) as usize,
        too_complex: GenCounters::total(counters, |c| &c.too_complex) as usize,
        offspring: GenCounters::total(counters, |c| &c.offspring) as usize,
        fitted: GenCounters::total(counters, |c| &c.fitted) as usize,
        refits,
        gpu: gpu_rec,
        fit,
        fallback_s,
        fallback_workers,
        qd,
        confidence: convergence.confidence,
        stability: convergence.stability,
        maturity: convergence.maturity,
        percent_converged: convergence.percent_converged,
        island_best,
        rng_key,
        restarts: 0,
        restarts_total: 0,
        isolated: 0,
        migrants: 0,
        migrants_skipped: 0,
        lexicase_cases: None,
        books: None,
    }
}

/// #122: the generation loop over the flat postfix arena.
/// The device evaluates the whole arena in one upload and one launch; the host
/// only varies compact arrays, tests the archive with `(error, cost)` and
/// rebuilds an owned tree for a candidate that actually enters the front.
/// Fitting, simplification of reported expressions, checkpoints and every
/// reported number remain on the CPU in `f64`.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_postfix_search(
    cfg: &Config,
    train: &Sample,
    test: &Sample,
    train_data: &EvalSample,
    variation: Variation,
    mut gpu: GpuSearch,
    mut archive: Archive,
    islands: Vec<Vec<Ind>>,
    rngs: Vec<Mt>,
    main_rng: Mt,
    mut policy: IslandPolicy, // #1022 #1081
    mut gens_done: usize,
    mut converged_early: bool,
    mut best_prev: f64,
    mut no_improve: usize,
    mut candidates: u64,
    saved_progress: Option<ProgressSnapshot>, // #1348
    saved_fit_accept: Option<FitAcceptReport>, // #1450
    save_every: usize,
    mut on_checkpoint: Option<CheckpointFn<'_>>,
    backend_reason: Option<String>,
    device: Option<String>,
    dispatcher: &mut crate::dispatch::Dispatcher,
) -> Result<Outcome, String> {
    let run_fit = FitAcceptCounts::default(); // #1117: the postfix loop does not fit; the final prune may
    if let Some(saved) = &saved_fit_accept {
        run_fit.restore(saved); // #1450
    }
    // #848: fixed-position candidates the admission filter skipped; the front falls back to them when it would be empty.
    let mut fixed_shadow = Archive::new(archive.cap);
    let pop = cfg.pop;
    let n_islands = cfg.islands.max(1);
    let trees: Vec<Vec<crate::expr::Node>> = islands
        .iter()
        .map(|p| p.iter().map(|ind| ind.tree.clone()).collect())
        .collect();
    let errors: Vec<Vec<f64>> = islands
        .iter()
        .map(|p| p.iter().map(|ind| ind.error).collect())
        .collect();
    let mut pool = Arena::from_trees(&trees, &errors, variation.width)?;
    let (mut progress_stats, convergence_exact) = ProgressStats::resume(
        saved_progress.as_ref(),
        crate::progress_stats::DEFAULT_WINDOW,
        gens_done,
    ); // #1348
    let mut gpu_stats: Vec<GpuGenStats> = Vec::new();
    let mut restart_flags = vec![false; n_islands];
    let t0 = std::time::Instant::now();
    // #284: run clock and ledger for the flat path.
    let mut run_ledger = crate::gpu_stats::RunLedger::new();
    run_ledger.record_stage(
        crate::gpu_stats::Stage::HostOther,
        t0.elapsed().as_secs_f64(),
    );
    let mut eval_stage_total = 0.0f64;
    let mut io_stage_total = 0.0f64;
    let mut last_save = std::time::Instant::now();
    let save_interval_s = checkpoint_interval_s();
    // #211: why the loop ends, for the development log's run_end event.
    let mut stop_reason: &'static str = if converged_early {
        "already_stopped"
    } else {
        "generations"
    };

    let gens_at_entry = gens_done;
    let mut wall = crate::wall_budget::WallReport {
        exceeded_in_prep: cfg.wall_budget.map_or(false, |w| w.exceeded_in_prep()),
        ..Default::default()
    };
    let mut last_ckpt_s = 0.0f64;
    for gen in gens_done..cfg.generations {
        // A checkpoint saved after an early stop stays stopped even when the
        // generation budget is raised, exactly like the owned-tree loop.
        if converged_early {
            break;
        }
        gens_done = gen + 1;
        let gen_wall_mark = std::time::Instant::now();
        // #211: development-log clock and counters. `None` without --dev-log, so
        // this loop is the one it always was.
        let mut dev_mark = cfg.dev_log.is_some().then(std::time::Instant::now);
        let mut stage_mark = std::time::Instant::now();
        let mut dev_offers = 0usize;
        let mut dev_admissions = 0usize;
        let dev_gpu_before = if dev_mark.is_some() {
            Some(gpu.dev_snapshot(gen))
        } else {
            None
        };
        // #76/#122: compile the previous generation's front once, then let the
        // flat engine draw 15 % of parents from it. With the feature off the
        // pool is empty and `front_p` is 0.0, so the draw consumes no RNG and
        // the trajectory is exactly the pre-#76 one.
        // #1070: one compiled front per island under --front-scope island; every
        // island shares the global one otherwise.
        let fronts: Vec<FrontParents> = if !cfg.front_parents {
            vec![FrontParents::empty()]
        } else if cfg.front_scope == FrontScope::Island {
            (0..n_islands)
                .map(|i| FrontParents::from_front(policy.front(i, &archive.items), variation.width, cfg.max_complexity))
                .collect()
        } else {
            vec![FrontParents::from_front(&archive.items, variation.width, cfg.max_complexity)]
        };
        let front_of: Vec<&FrontParents> = (0..n_islands).map(|i| fronts.get(i).unwrap_or(&fronts[0])).collect();
        // #1022 #1081: the island policy sets each island's front probability.
        let front_ps: Vec<f64> = (0..n_islands).map(|i| policy.parent_source(i).front_p).collect();
        let mut next = variation.next_generation_with_fronts(
            &pool,
            gen as u32,
            &restart_flags,
            &front_of,
            &front_ps,
        );
        let dev_generate = dev_lap(&mut dev_mark); // #211
        let stage_generate = stage_lap(&mut stage_mark); // #284
        next.evaluate(
            &mut gpu.ev,
            gpu.score
                .expect("the pass-through postfix path only runs native score objectives"),
        )?;
        let dev_eval = dev_lap(&mut dev_mark); // #211
        let stage_eval = stage_lap(&mut stage_mark); // #284
        restart_flags = vec![false; n_islands];

        let filter_fixed_archive =
            fixed_position_filter(cfg, train.x.first().map_or(0, |r| r.len())); // #848
        // Archive: test `(error, cost)` first and rebuild a tree only for a
        // candidate that survives. This is the survivor-only hand-off.
        let mut gen_best = f64::INFINITY;
        for i in 0..n_islands {
            for j in 0..pop {
                let idx = next.slot_index(i, j);
                let error = next.err[idx];
                if error < gen_best {
                    gen_best = error;
                }
                let cost = next.cost[idx] as f64;
                if dev_mark.is_some() {
                    dev_offers += 1; // #211
                }
                if !archive.admits(error, cost) {
                    continue;
                }
                if dev_mark.is_some() {
                    dev_admissions += 1; // #211
                }
                let Some(tree) = next.decode(idx) else { continue };
                if filter_fixed_archive && fixed_position_archived(&tree, cfg) {
                    fixed_shadow.try_insert_view(&tree, error, expr::complexity(&tree), cost); // #848
                    continue;
                }
                archive.try_insert_view(&tree, error, expr::complexity(&tree), cost);
            }
        }
        let mut fit_mark = FitAcceptReport::default(); // #1117
        let mut dev_rec: Option<crate::devlog::GenRecord> = None; // #1022: reported after the restart step
        let dev_archive = dev_lap(&mut dev_mark); // #211
        let stage_archive = stage_lap(&mut stage_mark); // #284
        policy.offer(&next, &|t| !(filter_fixed_archive && fixed_position_archived(t, cfg))); // #1070
        policy.observe(&next); // #1022: each island's own stall, after the archive update
        run_ledger.record_stage(crate::gpu_stats::Stage::Vary, stage_generate);
        run_ledger.record_stage(crate::gpu_stats::Stage::Archive, stage_archive);
        eval_stage_total += stage_eval;
        candidates += (n_islands * pop) as u64;
        gpu_stats.push(GpuGenStats {
            generation: gen,
            opcodes: Default::default(),
            programs: n_islands * pop,
            native: n_islands * pop,
            fallbacks: 0,
            unsupported_programs: 0,
            fallback_seconds: 0.0,
            fallback_workers: 0,
            fit_attempts: 0,
            fit_gpu: 0,
            fit_fallback: 0,
            fit_screened: 0,
            fit_admitted_wide: 0,
            fit_fallback_by_cause: Default::default(),
            fit_fallback_improved_by_cause: Default::default(),
            fit_fallback_device_kept_by_cause: Default::default(),
            fit_fallback_seconds: 0.0,
            fit_gate_seconds: 0.0,
            fit_fallback_bounded: 0,
            fit_fallback_workers: 0,
            nonfinite: 0,
            nonfinite_trade_floor: 0,
            nonfinite_constant: 0,
            nonfinite_bound: 0,
            nonfinite_early: 0,
            nonfinite_no_book: 0,
            nonfinite_full: 0,
            nonfinite_cpu_finite: 0,
            nonfinite_device: 0,
            nonfinite_device_undecided: 0,
            nonfinite_device_refused: 0,
            nonfinite_seconds: 0.0,
        });

        // #256: a time-budget stop is not convergence and not terminal. The
        // generation completes (progress event, bookkeeping, checkpoint) and
        // the loop ends after it.
        // #1019: the process-clock budget stops the loop the same way.
        let wall_hit = cfg.wall_budget.map_or(false, |w| {
            w.stops_at(
                gen_wall_mark.elapsed().as_secs_f64(),
                last_ckpt_s,
                gen + 1 == cfg.generations,
                cfg.interim_chunk && on_checkpoint.is_some(),
            )
        });
        let budget_hit = wall_hit
            || cfg
                .time_budget
                .map_or(false, |budget| t0.elapsed().as_secs_f64() >= budget);

        let convergence = progress_stats.observe(gens_done, gen_best, &archive);
        if let Some(report) = &cfg.progress {
            report(Progress {
                generation: gens_done,
                total_generations: cfg.generations,
                best_error: gen_best,
                pareto_members: archive.items.len(),
                convergence,
            });
        }
        // #211: same boundary as `--progress`. The flat arena has its own
        // de-duplication pass, so the duplicate count is read from the arena
        // (programs that share a canonical postfix hash) instead of a rejected
        // attempt counter; `fit_*` stays zero because this path is fit-free by
        // construction.
        if let Some(observe) = &cfg.front_observer {
            observe(gens_done, t0.elapsed().as_secs_f64(), &archive);
        }
        if cfg.dev_log.is_some() {
            let mut dev_errors: Vec<f64> = Vec::with_capacity(n_islands * pop);
            let mut dev_island_best: Vec<f64> = Vec::with_capacity(n_islands);
            for i in 0..n_islands {
                let mut best = f64::INFINITY;
                for j in 0..pop {
                    let e = next.err[next.slot_index(i, j)];
                    if e.is_finite() {
                        dev_errors.push(e);
                        best = best.min(e);
                    }
                }
                dev_island_best.push(best);
            }
            let unique = unique_slots(&next).len();
            let programs = n_islands * pop;
            let gpu_now = gpu.dev_snapshot(gen);
            let counters = GenCounters::default();
            GenCounters::add(&counters.attempts, programs as u64);
            GenCounters::add(&counters.offspring, programs as u64);
            GenCounters::add(&counters.duplicates, programs.saturating_sub(unique) as u64);
            let mut rec = dev_generation(
                gens_done,
                cfg,
                dev_errors,
                dev_island_best,
                &archive,
                convergence,
                {
                    let mut h = 0xcbf2_9ce4_8422_2325u64;
                    for w in [cfg.seed, gen as u32] {
                        h ^= w as u64;
                        h = h.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                    h
                },
                t0.elapsed().as_secs_f64(),
                [0.0, dev_generate, dev_eval, 0.0, dev_archive],
                Some(&counters),
                dev_offers,
                dev_admissions,
                0,
                dev_gpu_before.map(|b| gpu_now.since(&b)),
                None,
            );
            // The flat arena compiles the whole batch for the kernel and
            // records its own synthesis of the per-generation counters; that
            // entry, not the (empty) node-path one, describes this batch.
            if let (Some(g), Some(gs)) = (rec.gpu.as_mut(), gpu_stats.last()) {
                g.native = gs.native;
                g.fallbacks = gs.fallbacks;
            }
            dev_rec = Some(rec);
        }

        if gen_best.is_finite() {
            if cfg.fitness.is_metric() && cfg.metric.is_solved(gen_best) {
                converged_early = true;
                stop_reason = "solved"; // #211
            }
            if crate::progress_stats::no_improvement(best_prev, gen_best) {
                no_improve += 1;
            } else {
                no_improve = 0;
            }
            best_prev = best_prev.min(gen_best);
            if cfg.patience > 0 && no_improve >= cfg.patience {
                converged_early = true;
                stop_reason = "patience"; // #211
            }
        }

        // Migration, stagnation and restart, exactly as the owned-tree loop:
        // decided by the island policy at the generation boundary, applied
        // before the checkpoint so a saved state never carries the pre-restart
        // population.
        let restarts = policy.barrier(
            gen,
            &archive.items,
            &mut ArenaIslands { arena: &mut next, variation: &variation, gen: gen as u32 },
        );
        if !restarts.is_empty() {
            next.evaluate(
                &mut gpu.ev,
                gpu.score.expect("the pass-through postfix path only runs native score objectives"),
            )?;
        }

        flush_dev_generation(cfg, dev_rec.take(), restarts.len(), &policy, fit_accept_delta(cfg, &run_fit, &mut fit_mark));

        if checkpoint_due(save_every, gens_done, last_save.elapsed().as_secs_f64(), save_interval_s) {
            last_save = std::time::Instant::now();
            let io_mark = std::time::Instant::now();
            let trees = next
                .to_trees()
                .ok_or_else(|| "postfix pool could not be decoded for a checkpoint".to_string())?;
            let islands_now: Vec<Vec<Ind>> = trees
                .into_iter()
                .enumerate()
                .map(|(i, pop_trees)| {
                    pop_trees
                        .into_iter()
                        .enumerate()
                        .map(|(j, tree)| Ind {
                            error: next.err[next.slot_index(i, j)],
                            complexity: next.cost[next.slot_index(i, j)] as f64,
                            tree,
                            descriptor: None,
                            age: 0,
                            inf_rows: None,
                            edit: None,
                            cases: None,
                            book: None,
                        })
                        .collect()
                })
                .collect();
            let cp = snapshot(
                cfg,
                Backend::Gpu,
                crate::backend::Kind::Gpu,
                gens_done,
                converged_early,
                best_prev,
                no_improve,
                &archive,
                &islands_now,
                &rngs,
                &policy, // #1022 #1081
                &[],
                &main_rng,
                train,
                test,
                None,
                candidates,
                None, // #1166: the flat path refuses a QD archive
                &progress_stats, // #1348
                fit_accept_report(cfg, &run_fit), // #1450
            );
            emit(&mut on_checkpoint, &cp);
            last_ckpt_s = io_mark.elapsed().as_secs_f64();
            io_stage_total += last_ckpt_s;
        }

        pool = next;
        if converged_early {
            break;
        }
        let defers_at_limit = cfg.wall_budget.map_or(false, |w| {
            w.defers_at_limit(gen + 1 == cfg.generations, cfg.interim_chunk && on_checkpoint.is_some())
        });
        if budget_hit && !defers_at_limit {
            stop_reason = "time_budget"; // #211
            wall.process_clock_stop = wall_hit;
            break;
        }
    }

    // #284: close measured generation stages to the run clock. The evaluator
    // window joins the ledger first so the fit reclassification can subtract
    // from it rather than add a second stage.
    run_ledger.record_stage(crate::gpu_stats::Stage::Io, io_stage_total);
    run_ledger.record_stage(crate::gpu_stats::Stage::Eval, eval_stage_total);
    let tail_start = std::time::Instant::now();
    let pre_tail_elapsed = tail_start.duration_since(t0).as_secs_f64();
    let accounted_before_tail = run_ledger.stage_sum_s();
    if pre_tail_elapsed > accounted_before_tail {
        run_ledger.record_stage(
            crate::gpu_stats::Stage::HostOther,
            pre_tail_elapsed - accounted_before_tail,
        );
    }

    // #256: the exit checkpoint is emitted after the exact f64 rebuild so it
    // carries the archive the run reports.
    // #855: an interim chunk saves the search state and skips the report.
    // #1019: a chunk that reaches the generation limit with too little wall
    // budget left for the final refit also ends as an interim chunk. A process
    // that ran no generation always finalizes, so a resume at the limit ends.
    wall.final_deferred = cfg.interim_chunk
        && on_checkpoint.is_some()
        && stop_reason == "generations"
        && gens_done > gens_at_entry
        && cfg.wall_budget.map_or(false, |w| w.defers_final());
    let interim = cfg.interim_chunk
        && (stop_reason == "time_budget" || wall.final_deferred)
        && on_checkpoint.is_some();
    let mut io_final_s = 0.0f64;
    let io_mark = std::time::Instant::now();
    let pending_cp: Option<Checkpoint> = if on_checkpoint.is_some() {
        let trees = pool
            .to_trees()
            .ok_or_else(|| "postfix pool could not be decoded for the final checkpoint".to_string())?;
        let islands_now: Vec<Vec<Ind>> = trees
            .into_iter()
            .enumerate()
            .map(|(i, pop_trees)| {
                pop_trees
                    .into_iter()
                    .enumerate()
                    .map(|(j, tree)| Ind {
                        error: pool.err[pool.slot_index(i, j)],
                        complexity: pool.cost[pool.slot_index(i, j)] as f64,
                        tree,
                        descriptor: None,
                        age: 0,
                        inf_rows: None,
                        edit: None,
                        cases: None,
                        book: None,
                    })
                    .collect()
            })
            .collect();
        let cp = snapshot(
            cfg,
            Backend::Gpu,
            crate::backend::Kind::Gpu,
            gens_done,
            converged_early,
            best_prev,
            no_improve,
            &archive,
            &islands_now,
            &rngs,
            &policy, // #1022 #1081
            &[],
            &main_rng,
            train,
            test,
            None,
            candidates,
            None, // #1166
            &progress_stats, // #1348
            fit_accept_report(cfg, &run_fit), // #1450
        );
        Some(cp)
    } else {
        None
    };
    io_final_s += io_mark.elapsed().as_secs_f64();

    // Exact f64 rebuild over the surviving front only. The generation errors
    // were the f32 kernel proxy; every number the user reads comes from here.
    let mut final_archive = Archive::new(archive.cap);
    let (survivors, fixed_position_fallback) =
        survivors_or_fixed(std::mem::take(&mut archive.items), std::mem::take(&mut fixed_shadow.items));
    if interim {
        final_archive.items = survivors;
    } else {
        for sol in survivors {
            let tree = expr::simplify(&sol.tree);
            let error = if cfg.accepts_dimensions(&tree) {
                score_tree(&tree, train_data, cfg)
            } else {
                f64::INFINITY
            };
            final_archive.try_insert(Sol {
                complexity: expr::complexity(&tree),
                cost: cfg.complexity_model.complexity(&tree),
                tree,
                error,
            });
        }
        final_archive.canonicalize();
    }
    let (final_archive, prune_report) = if interim {
        (final_archive, PruneReport::default())
    } else {
        prune::prune_archive(final_archive, train, train_data, cfg, Some(&run_fit))
    };
    let sorted = final_archive.sorted();
    let test_data = if interim { None } else { Some(EvalSample::new(test, cfg)) };
    let test_errors: Vec<f64> = sorted
        .iter()
        .filter_map(|s| Some(eval_error_on(&s.tree, test_data.as_ref()?, cfg.metric)))
        .collect();
    let mut final_archive = Archive::new(final_archive.cap);
    final_archive.items = sorted;
    if let Some(mut cp) = pending_cp {
        if !interim {
            cp.final_archive = Some(Archive {
                items: final_archive.items.clone(),
                cap: final_archive.cap,
            });
        }
        let io_mark = std::time::Instant::now();
        emit(&mut on_checkpoint, &cp);
        io_final_s += io_mark.elapsed().as_secs_f64();
    }

    let best = final_archive
        .items
        .iter()
        .map(|s| s.error)
        .fold(f64::INFINITY, f64::min);
    let convergence = if interim {
        progress_stats.current()
    } else {
        progress_stats.observe(gens_done, best, &final_archive)
    };

    // #284: the remaining tail is one measured host window (final f64 rebuild,
    // test scoring and archive canonicalisation).
    let end_s = t0.elapsed().as_secs_f64();
    let tail_total = (end_s - pre_tail_elapsed).max(0.0);
    run_ledger.record_stage(crate::gpu_stats::Stage::Io, io_final_s);
    run_ledger.record_stage(
        crate::gpu_stats::Stage::HostOther,
        (tail_total - io_final_s).max(0.0),
    );
    run_ledger.set_wall(end_s);

    let mut stats = gpu.run_stats();
    let mut ledger = run_ledger;
    ledger.absorb(&stats.ledger);
    // The flat path is fit-free (no per-candidate constants), but keep the
    // same reclassification rule for a future fit arm.
    ledger.reclassify_eval_to_fit(stats.fit_host_ms / 1000.0);
    ledger.close_at(end_s, t0.elapsed().as_secs_f64());
    stats.ledger = ledger;
    stats.fit_fallback_max = cfg.fit_fallback_max;
    stats.fit_admission = cfg.fit_admission;
    stats.fit_polish = cfg.fit_polish;
    stats.fit_max_iters = cfg.fit_max_iters_effective();

    Ok(Outcome {
        archive: final_archive,
        test_errors,
        generations: gens_done,
        converged_early: reported_converged_early(converged_early, &convergence),
        seeds: Vec::new(),
        convergence,
        convergence_exact,
        fit_samples: 0,
        fit_rows: 0,
        archive_refit: false,
        predictor_samples: 0,
        backend: crate::backend::Kind::Gpu,
        backend_reason,
        device,
        gpu: Some(stats),
        dispatch: dispatcher.snapshot(),
        qd: None,
        stop_reason,
        prune: prune_report,
        candidates_evaluated: candidates,
        fixed_position_fallback,
        interim,
        wall,
        fit_accept: fit_accept_report(cfg, &run_fit),
        books: None, // #1082: the flat path carries no book signature
    })
}

fn run_search(
    cfg: &Config,
    train: &Sample,
    test: &Sample,
    resume: Option<Checkpoint>,
    save_every: usize,
    seeds: &[Node],
    mut on_checkpoint: Option<CheckpointFn<'_>>,
) -> Result<Outcome, String> {
    if let Some(book) = cfg.fitness.book() {
        if book.len() != train.len() {
            return Err(format!(
                "the long_pnl fitness book has {} rows, the training sample {}",
                book.len(),
                train.len()
            ));
        }
    }
    if cfg.explore_islands > 0 && cfg.explore_islands >= cfg.islands.max(1) {
        return Err(format!(
            "--explore-islands {} needs at least one exploit island (--islands {})",
            cfg.explore_islands,
            cfg.islands.max(1)
        )); // #1100
    }
    if cfg.front_scope == FrontScope::Island && cfg.qd_policy {
        return Err(
            "--front-scope island with --qd-policy: the QD archive is one parent pool shared by every island"
                .to_string(),
        ); // #1070
    }
    if cfg.qd_bins > 0 && cfg.qd_descriptor == qd::DescriptorKind::Book && cfg.fitness.book().is_none() {
        return Err("--qd-descriptor book needs --fitness pnl: the book descriptor reads the long/flat fitness book".to_string()); // #1084
    }
    if let Some(reason) = lexicase::refusal(cfg, train) {
        return Err(reason); // #1023
    }
    #[cfg(feature = "cuda")]
    crate::gpu::note_search_start();
    let nvars = train.x.first().map(|r| r.len()).unwrap_or(0);
    // #26: a checkpoint written during a GPU run stores the f32 proxy fitness,
    // so a run resumed from it must rebuild the reported front on the CPU even
    // when it is resumed with `--no-gpu`. #1171: an exact (f64) checkpoint needs
    // no rebuild; the reported front then does not depend on where the run was cut.
    let resumed = resume.is_some();
    let resumed_inexact = resume
        .as_ref()
        .map_or(false, |cp| cp.error_kind != crate::checkpoint::ErrorKind::F64);
    // The aggregates are a property of the training rows, computed once. They
    // are deliberately **not** rebuilt for a generation's row subset and never
    // read the test sample: a subset changes which rows score a candidate, not
    // what the dataset's statistics are.
    let aggs = AggTable::from_sample(train);
    let t0 = std::time::Instant::now();
    // #284: one run clock and one ledger for the search phase. The ledger is
    // filled by the exclusive main-thread windows below; the device intervals
    // and fit leaves are absorbed from `GpuSearch` at the end.
    let mut run_ledger = crate::gpu_stats::RunLedger::new();
    // #10: user-defined blocks are thread-local. Snapshot the registry here so
    // every island thread (and the initial population below) sees the same
    // definitions; the list is empty unless --function was supplied.
    let blocks = expr::current_blocks();

    // #290: one calibration and one route ledger per run. The probe is the
    // startup cost model; contract stages (variation, selection, archive, I/O,
    // features, P&L and exact refit) are planned once and recorded so the
    // ledger answers for every stage, not only the two that can move.
    // #733: the rates come from the pinned source. Only `Probe` reads a clock.
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut calibration = crate::dispatch::Calibration::pinned(&cfg.calibration);
    #[cfg(feature = "cuda")]
    if cfg.gpu && cfg.calibration == crate::dispatch::CalibrationSource::Probe {
        if let Some(rates) = crate::dispatch_gpu::device_rates() {
            calibration = calibration.with_device_rates(rates);
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        calibration = calibration.host_terms_only();
    }
    let mut dispatcher = crate::dispatch::Dispatcher::new(calibration)
        .with_mode(cfg.dispatch)
        .with_origin(cfg.calibration.origin());
    for stage in [
        crate::dispatch::Stage::Vary,
        crate::dispatch::Stage::Select,
        crate::dispatch::Stage::Archive,
        crate::dispatch::Stage::Features,
        crate::dispatch::Stage::Pnl,
        crate::dispatch::Stage::Io,
        crate::dispatch::Stage::Refit,
    ] {
        let decision = dispatcher.plan(stage, &crate::dispatch::Workload::contract());
        dispatcher.record_plan(decision, 1, 0);
    }

    // #26/#141: one resident evaluator for the full training sample, used for
    // whole generations. With the default `exact` arm constants are fitted on
    // the CPU before the batch; `--fit-strategy gpu` adds a fit batch (#169). The backend report below records
    // what actually ran: a missing feature, a missing device, an unsupported
    // objective or a runtime CUDA error leaves the CPU path and a reason.
    #[cfg(feature = "cuda")]
    let mut backend_device: Option<String> = None;
    #[cfg(not(feature = "cuda"))]
    let backend_device: Option<String> = None;
    // #230: the device exists only because the rank **fit** arm needs it; the
    // fitness is still CPU f64, so `backend` stays `cpu` but the gpu report and
    // the finalist rebuild must still happen.
    #[cfg(feature = "cuda")]
    let mut fit_only_device = false;
    #[cfg(not(feature = "cuda"))]
    let fit_only_device = false;
    let mut backend_reason: Option<String> = None;
    #[cfg(feature = "cuda")]
    let mut gpu: Option<GpuSearch> = if !cfg.gpu {
        None
    } else if cfg.selection == Selection::Lexicase {
        // #1023: the device returns no per-case errors; lexicase runs on the CPU.
        let reason = "--selection lexicase reads per-case errors the device scorer does not return";
        if cfg.gpu_notes {
            eprintln!("# gpu: off ({})", reason);
        }
        backend_reason = Some(reason.to_string());
        None
    } else {
        // #230: the evaluator still has no native rank scorer, but the exact
        // rank polish is a device *fit* objective. When that is the only thing
        // standing between the run and the device, build a **fit-only**
        // evaluator: it moves constants on the GPU, and every fitness value is
        // scored by the CPU (`native_metric = false`). The backend itself stays
        // `cpu`, and `backend_reason` names the open native scorer.
        //
        // #226/#232: `--metric median` and `--metric interquartile` use the
        // same fit-only shape with the batched exact order-statistic polish.
        // Their measured cost-model gate can decline the arm for a small
        // sample; that refusal is recorded as the reason.
        let GpuPlanShape {
            score_stat,
            score_admitted,
            fit_only,
            logistic_fit,
        } = gpu_plan_shape(cfg, train);
        let plan: Option<(
            crate::fit::DeviceLoss,
            bool,
            Option<crate::metrics::ScoreStat>,
        )> = if score_admitted {
            Some((crate::fit::DeviceLoss::Squared, false, score_stat))
        } else if fit_only {
            // #288: a fit-only evaluator for an order/rank metric exists
            // because the *scoring* floor (or another named gate) refused the
            // native scorer; record that reason rather than the generic one.
            let floor_reason = score_stat
                .filter(|s| train.len() < s.min_rows())
                .map(|s| s.small_sample_reason().to_string());
            backend_reason = Some(if let Some(reason) = floor_reason {
                reason
            } else if logistic_fit {
                format!(
                    "{} is scored exactly on the CPU; the device fits constants only",
                    cfg.metric.name()
                )
            } else {
                "metric is not scored natively on the GPU".to_string()
            });
            Some((crate::fit::DeviceLoss::Squared, false, None))
        } else {
            match gpu_blocker(cfg, train) {
                Some(reason) => {
                    gpu_refused(cfg, reason, reason == crate::gpu::LONG_PNL_MASKED_SD, &mut backend_reason)?;
                    None
                }
                None => {
                    // #287/#289: the score gate is independent of the fit
                    // objective. The evaluator gets a `ScoreObjective`; `loss`
                    // only seeds the legacy fit/eval field and is `Squared`
                    // when the metric has no device LM loss (correlation,
                    // signed, maximum, Brier, hinge).
                    let _objective = search_score_objective(cfg)
                        .expect("gpu_blocker admits only native score objectives");
                    let loss = crate::fit::fit_loss(cfg.metric)
                        .unwrap_or(crate::fit::DeviceLoss::Squared);
                    Some((loss, true, None))
                }
            }
        };
        match plan {
            None => None,
            Some((loss, native, stat)) => {
                let score = if native {
                    Some(
                        search_score_objective(cfg)
                            .expect("native GPU plan owns a score objective"),
                    )
                } else {
                    None
                };
                let fit_rows = if fit_subsample_on_device(cfg, train) {
                    device_fit_indices(cfg, train)
                } else {
                    Vec::new()
                };
                // #293: the plan runs before the first allocation.
                let memory_plan = device_plan_for(cfg, train);
                let created = match memory_plan.as_ref().and_then(|p| plan_blocker(p, cfg.gpu_required)) {
                    Some(reason) => Err(reason),
                    None => GpuSearch::new(
                        train,
                        (cfg.fit_strategy.defers_to_gpu() && cfg.fit_iters > 0) || stat.is_some(),
                        loss,
                        native,
                        stat,
                        score,
                        logistic_fit,
                        t0,
                        &fit_rows,
                        device_fit_view(cfg, train),
                        memory_plan.as_ref(),
                        cfg.fitness.book(),
                        cfg.threads,
                    ),
                };
                match created {
                    Ok(mut g) => {
                        g.memory_plan = memory_plan;
                        g.tail_overlap = fit_tail_overlap(cfg);
                        g.release_waves = fit_release_waves(cfg);
                        let device = crate::gpu::GpuEvaluator::device_name();
                        if cfg.gpu_notes {
                            // #169: the GPU-fit arm runs at the generation
                            // barrier, so the overlap pipeline is off for it.
                            let scheduling = if stat.is_some() {
                                "synchronous exact plan batches (#288)".to_string()
                            } else if cfg.fit_strategy.defers_to_gpu()
                                && defers_fit_to_gpu(cfg, true)
                            {
                                if pipeline_fit_safe(cfg, train.len(), false) {
                                    format!(
                                        "GPU-fit overlap depth {} (batches of {})",
                                        cfg.pipeline_depth,
                                        (cfg.pop / cfg.pipeline_depth.max(1)).max(1)
                                    )
                                } else {
                                    "GPU-fit batches (synchronous)".to_string()
                                }
                            } else if cfg.variation != VariationMode::Node
                                && postfix_variation_for(cfg, train).is_ok()
                            {
                                "flat postfix variation".to_string()
                            } else if cfg.pipeline_depth == 0 {
                                "synchronous batches".to_string()
                            } else {
                                format!(
                                    "overlap depth {} (batches of {})",
                                    cfg.pipeline_depth,
                                    (cfg.pop / cfg.pipeline_depth.max(1)).max(1)
                                )
                            };
                            if native {
                                let fitness = if !cfg.fitness.is_metric() {
                                    "long_pnl regret of the f32 predictions, reported numbers stay f64"
                                } else if cfg.metric == crate::metrics::Metric::Squared {
                                    "f32 fitness, reported numbers stay f64"
                                } else {
                                    "native device loss, f32 fitness"
                                };
                                eprintln!("# gpu: {} ({}; {})", device, scheduling, fitness);
                            } else if let Some(stat) = stat {
                                eprintln!(
                                    "# gpu: {} ({}; exact {} device statistic, f64 fitness \
                                     and finalists, #288)",
                                    device,
                                    scheduling,
                                    stat.name()
                                );
                            } else if logistic_fit {
                                eprintln!(
                                    "# gpu-fit: {} ({}; exact log-loss fit, CPU f64 fitness and \
                                     finalists — the evaluator has no label semantics, #234)",
                                    device, scheduling
                                );
                            } else if let Some(want) =
                                crate::fit::OrderStat::for_metric(cfg.metric)
                            {
                                eprintln!(
                                    "# gpu-fit: {} ({}; exact {} polish, CPU f64 \
                                     fitness — native {} scoring is open, #{})",
                                    device,
                                    scheduling,
                                    want.label(),
                                    want.label(),
                                    if want == crate::fit::OrderStat::Median {
                                        "226"
                                    } else {
                                        "232"
                                    }
                                );
                            } else if crate::fit::maximum_fit_only(cfg.metric) {
                                eprintln!(
                                    "# gpu-fit: {} ({}; exact maximum-error polish, CPU f64 \
                                     fitness — native maximum scoring is open, #227)",
                                    device, scheduling
                                );
                            } else {
                                eprintln!(
                                    "# gpu-fit: {} ({}; exact rank polish, CPU f64 \
                                     fitness — native rank scoring is open, #230)",
                                    device, scheduling
                                );
                            }
                        }
                        if cfg.gpu_notes {
                            if let Some(p) = g
                                .memory_plan
                                .as_ref()
                                .filter(|p| p.mode == crate::memory::Residency::Tiled)
                            {
                                eprintln!(
                                    "# gpu: tiled residency (tile {} rows, {} wave(s) of up to {} candidates; \
                                     the rows stream from the host, fit and exact statistics stay on the CPU, device_memory)",
                                    p.tile_rows, p.waves, p.wave_candidates
                                );
                            }
                        }
                        if !native && stat.is_none() {
                            fit_only_device = true;
                        }
                        backend_device = Some(device);
                        Some(g)
                    }
                    Err(e) => {
                        gpu_lost(cfg, e, &mut backend_reason)?;
                        None
                    }
                }
            }
        }
    };
    #[cfg(not(feature = "cuda"))]
    {
        if cfg.variation == VariationMode::Postfix {
            return Err("--variation postfix needs a build with --features cuda".to_string());
        }
        if cfg.gpu {
            backend_reason = Some("built without --features cuda".to_string());
            if cfg.gpu_notes {
                eprintln!("# gpu: unavailable (built without --features cuda)");
            }
        }
    }
    #[cfg(feature = "cuda")]
    if cfg.gpu_notes {
        if let Some(why) = gpu_fit_off_reason(cfg) {
            eprintln!("# gpu-fit: off ({})", why);
        }
    }
    // #226/#232: only a run that actually asked for the device fit arm can be
    // refused by it. `--no-fit` (or a CPU strategy) has nothing to fit, so it
    // must not borrow this label.
    #[cfg(feature = "cuda")]
    if cfg.gpu_notes
        && cfg.fit_strategy.defers_to_gpu()
        && cfg.fit_iters > 0
        && crate::fit::order_stat_fit_only(cfg.metric)
        && gpu.is_none()
    {
        let why = order_stat_fit_only_blocker(cfg, train).unwrap_or("no usable device");
        let stat = crate::fit::OrderStat::for_metric(cfg.metric)
            .map(|w| w.label())
            .unwrap_or("median");
        eprintln!("# gpu-fit: off ({}); the exact CPU {} arm runs", why, stat);
        if backend_reason.is_none() {
            backend_reason = Some(why.to_string());
        }
    }
    #[cfg(feature = "cuda")]
    if cfg.gpu_notes && crate::fit::maximum_fit_only(cfg.metric) && gpu.is_none() {
        let why = maximum_fit_only_blocker(cfg, train).unwrap_or("no usable device");
        eprintln!("# gpu-fit: off ({}); the exact CPU maximum arm runs", why);
        if backend_reason.is_none() {
            backend_reason = Some(why.to_string());
        }
    }
    #[cfg(feature = "cuda")]
    let gpu_available = gpu.is_some();
    #[cfg(not(feature = "cuda"))]
    let gpu_available = false;
    if !gpu_available {
        // No device: the two movable stages still answer for themselves with
        // the named cause, instead of looking like CPU-contract stages.
        let cause = if backend_reason
            .as_deref()
            .map_or(false, |r| r.starts_with("device_memory"))
        {
            crate::dispatch::FallbackCause::DeviceMemory
        } else {
            crate::dispatch::FallbackCause::NoDevice
        };
        let eval = crate::dispatch::Workload::eval(
            cfg.pop.saturating_mul(cfg.islands.max(1)),
            train.len(),
            cfg.max_complexity.max(1),
        )
        .with_refusal(cause);
        let decision = dispatcher.plan(crate::dispatch::Stage::Eval, &eval);
        dispatcher.record_plan(decision, eval.candidates, eval.bytes);
        let fit = crate::dispatch::Workload::fit(
            cfg.pop.saturating_mul(cfg.islands.max(1)),
            train.len(),
            4,
            cfg.fit_iters.max(1),
        )
        .with_refusal(cause);
        let decision = dispatcher.plan(crate::dispatch::Stage::Fit, &fit);
        dispatcher.record_plan(decision, fit.candidates, fit.bytes);
    }
    #[cfg(feature = "cuda")]
    let mut defer_gpu = gpu.is_some();
    #[cfg(not(feature = "cuda"))]
    let defer_gpu = false;
    #[cfg(feature = "cuda")]
    let mut gpu_used = false;
    #[cfg(not(feature = "cuda"))]
    let gpu_used = false;

    let mut rng: Mt;
    let mut archive: Archive;
    let mut rngs: Vec<Mt>;
    let mut islands: Vec<Vec<Ind>>;
    let mut mixes: Vec<MixWindow>;
    let mut policy: IslandPolicy; // #1022 #1081
    let mut gens_done: usize;
    let mut converged_early: bool;
    let mut best_prev: f64;
    let mut no_improve: usize;
    let mut candidates: u64;
    let mut saved_qd: Option<qd::QdState> = None; // #1166
    let mut saved_progress: Option<ProgressSnapshot> = None; // #1348
    let mut saved_fit_accept: Option<FitAcceptReport> = None; // #1450
    let mut saved_books = false; // #1450
    // #85: did any generation fit on a screening subset? Only then may the
    // final archive be refit; a request at least as large as the sample, or
    // `--no-fit`, stays an exact no-op.
    // The device fit arm fits a fixed subsample while the evaluator scores every
    // row, so the CPU screening draw below stays off for it.
    let device_fit_sub = defer_gpu && fit_subsample_on_device(cfg, train);
    let mut fit_screened = resumed && fit_sampling_active(cfg, train);
    // #27/#85: the full-data view is needed by the seeds, the screened
    // generation's promotion step and the final rebuild. Build it once.
    let train_data = EvalSample::new(train, cfg);

    if let Some(cp) = resume {
        cp.check_data(train, test)?;
        let mut saved_settings = cp.config.clone();
        if cp.refit_band_unknown {
            saved_settings.refit_band = cfg.refit_band;
        }
        if !cfg.same_search_settings(&saved_settings) {
            let diff = cfg.search_setting_differences(&saved_settings);
            return Err(format!(
                "checkpoint search settings do not match ({})",
                diff.join(", ")
            ));
        }
        if let Some(saved) = &cp.calibration_record {
            let now = crate::checkpoint::CalibrationRecord::of(&cfg.calibration);
            if *saved != now {
                return Err(format!(
                    "cannot resume: the checkpoint was written with calibration {} but this run uses {}",
                    saved.describe(),
                    now.describe()
                ));
            }
        }
        if cfg.generations < cp.config.generations || cfg.generations < cp.generations {
            return Err(format!(
                "cannot resume: {} generation(s) are complete and the saved budget is {}, \
                 but the requested budget is {} (the budget may be raised, not lowered)",
                cp.generations, cp.config.generations, cfg.generations
            ));
        }
        let Checkpoint {
            generations,
            stopped_early,
            best_prev: saved_best,
            no_improve: saved_no_improve,
            archive: saved_archive,
            islands: saved_islands,
            stagnant: saved_stagnant,
            candidates_evaluated: saved_candidates,
            main_rng,
            qd: qd_state,
            progress: cp_progress,
            fit_accept: cp_fit_accept,
            books_saved: cp_books_saved,
            ..
        } = cp;
        saved_progress = cp_progress; // #1348
        saved_fit_accept = cp_fit_accept; // #1450
        saved_books = cp_books_saved; // #1450
        // #1166: under the policy the archive chose this trajectory's parents;
        // an empty one would continue a different search.
        if cfg.qd_policy {
            saved_qd = Some(qd_state.ok_or_else(|| crate::checkpoint::QD_ARCHIVE_MISSING.to_string())?);
        }
        gens_done = generations;
        candidates = saved_candidates;
        converged_early = stopped_early;
        best_prev = saved_best;
        no_improve = saved_no_improve;
        archive = saved_archive;
        rng = main_rng;
        rngs = Vec::with_capacity(saved_islands.len());
        islands = Vec::with_capacity(saved_islands.len());
        let mut saved_stalls = Vec::with_capacity(saved_islands.len());
        let mut saved_fronts = Vec::with_capacity(saved_islands.len()); // #1070
        mixes = Vec::with_capacity(saved_islands.len());
        for isl in saved_islands {
            rngs.push(isl.rng);
            saved_stalls.push(isl.stall);
            saved_fronts.push(isl.front);
            mixes.push(isl.mix);
            islands.push(
                isl.population
                    .into_iter()
                    .map(Ind::from_checkpoint)
                    .collect(),
            );
        }
        policy = IslandPolicy::resume(cfg, saved_stagnant, &saved_stalls, saved_fronts)?;
        let want = cfg.islands.max(1);
        if islands.len() != want || rngs.len() != want || policy.stagnant().len() != want {
            return Err(format!(
                "checkpoint has {} island(s), {} rng state(s) and {} counter(s), \
                 but this configuration needs {}",
                islands.len(),
                rngs.len(),
                policy.stagnant().len(),
                want
            ));
        }
        if islands.iter().any(|pop| pop.len() != cfg.pop) {
            return Err(format!(
                "checkpoint population size does not match the saved pop {}",
                cfg.pop
            ));
        }
    } else {
        rng = Mt::new(cfg.seed);
        archive = Archive::new(4000);

        // Distinct, reproducible streams per island.
        rngs = (0..cfg.islands.max(1))
            .map(|i| Mt::new(cfg.seed ^ (0x9E37_79B9u32.wrapping_mul(i as u32 + 1))))
            .collect();

        islands = Vec::with_capacity(cfg.islands.max(1));
        mixes = vec![MixWindow::new(); cfg.islands.max(1)];
        policy = IslandPolicy::new(cfg);
        // Generation 0's subset also scores the initial population, so nothing
        // is evaluated on the full table before the first generation.
        let init_sample = training_for_generation(cfg, train, 0);
        // #133: with no predictor subset, generation 0 scores the full training
        // sample whose SoA view already exists; do not transpose it again.
        let init_data_owned;
        let init_data = match &init_sample {
            Some(sample) => {
                init_data_owned = EvalSample::new(sample, cfg);
                &init_data_owned
            }
            None => &train_data,
        };
        // #85: with screening on, the initial population is the first set of
        // full-data parents, so it must not start on a predictor subset.
        let init_eval = if fit_sampling_active(cfg, train) && !device_fit_sub {
            &train_data
        } else {
            init_data
        };
        // #500: rows version 0 is the full training sample.
        let init_rows = std::ptr::eq(init_eval, &train_data).then_some(0u64);
        // #463: the trees are drawn serially (the RNG order is fixed); scoring
        // them does not touch the RNG and runs on the worker pool.
        let mut init_trees: Vec<Node> = Vec::new();
        for isl in 0..cfg.islands.max(1) {
            let depth = cfg.init_depth.min(1 + isl % 3);
            for _ in 0..cfg.pop {
                let mut tree = random_tree_with(&mut rng, nvars, &cfg.ops, depth, Some(&aggs));
                if fixed_position_filter(cfg, nvars) {
                    // #848: redraw a tree whose position cannot depend on the inputs.
                    for _ in 0..8 {
                        if !fixed_position_rejected_before_fit(&tree, cfg)
                            && !fixed_position_rejected_before_fit(&expr::simplify(&tree), cfg)
                        {
                            break;
                        }
                        tree = random_tree_with(&mut rng, nvars, &cfg.ops, depth, Some(&aggs));
                    }
                }
                init_trees.push(tree);
            }
        }
        let mut init_inds = par_map(
            batch_workers(cfg.threads, init_trees.len(), init_eval.sample.len()),
            init_trees,
            |tree| {
                // #26: generation 0 is a whole generation too; defer it to the
                // same batch as the first real generation.
                if defer_gpu {
                    Ind::pending(tree, cfg)
                } else {
                    let mut ind = Ind::evaluated(tree, init_eval, cfg); // #25 #85
                    ind.confirm_inf(init_rows);
                    ind
                }
            },
        )
        .into_iter();
        for _ in 0..cfg.islands.max(1) {
            islands.push(init_inds.by_ref().take(cfg.pop).collect());
        }

        gens_done = 0;
        converged_early = false;
        best_prev = f64::INFINITY;
        no_improve = 0;
        candidates = 0;
    }

    // #26: a checkpoint from a GPU run carries the f32 proxy, and a run forced
    // onto the CPU must not select against the wrong objective. Re-scoring the
    // loaded populations is deterministic, so an ordinary CPU resume keeps the
    // exact same trajectory.
    if resumed && !defer_gpu {
        // #27/#133: re-scoring shares the SoA view built once above.
        for pop in islands.iter_mut() {
            for ind in pop.iter_mut() {
                let (error, book) = (ind.error.to_bits(), ind.book);
                ind.reeval(&train_data, cfg); // #25
                if saved_books && ind.error.to_bits() == error {
                    ind.book = book; // #1450: the reading of the run, not of this re-scoring
                }
            }
        }
    }

    // ---- seeded solutions (issue #16) ---------------------------------
    // Process every seed once: simplify, fit constants on the training
    // sample, evaluate its error, then insert it into the archive and into
    // every island's initial population. Seeds are elites: they are inserted
    // even above `max_complexity`, which only limits generated offspring.
    let mut seed_results: Vec<SeedResult> = Vec::new();
    // #1117: every `--fit-accept fitness` decision of this process, by path.
    let run_fit = std::sync::Arc::new(FitAcceptCounts::default());
    // #27: seeds are fitted on the full training sample and re-scored (when a
    // generation-0 subset exists) on the same rows as the initial population.
    if !seeds.is_empty() {
        // The population is being inserted before generation 0, whose subset
        // (if any) already scores the initial individuals; use the same sample
        // so every individual competes on identical rows.
        let seed_sample = training_for_generation(cfg, train, 0);
        // #133: no subset means the full-data view already exists.
        let seed_data_owned;
        let seed_data = match &seed_sample {
            Some(sample) => {
                seed_data_owned = EvalSample::new(sample, cfg);
                &seed_data_owned
            }
            None => &train_data,
        };
        for (k, (ind, fit_kept)) in prepare_seeds(cfg, &train_data, seeds, &aggs, Some(&run_fit))
            .into_iter()
            .enumerate()
        {
            archive.try_insert(Sol {
                complexity: expr::complexity(&ind.tree),
                cost: ind.complexity,
                tree: ind.tree.clone(),
                error: ind.error,
            });
            if k < cfg.pop {
                let in_pop = if seed_sample.is_some() {
                    Ind::evaluated(ind.tree.clone(), seed_data, cfg) // #25
                } else if defer_gpu {
                    // #26: the archive keeps the CPU error; the population copy
                    // is scored with the rest of generation 0.
                    Ind::pending(ind.tree.clone(), cfg)
                } else {
                    ind.clone()
                };
                if cfg.qd_policy {
                    // #120: a seed occupies one niche rather than being cloned
                    // into every island. The QD layer later records it at its
                    // own descriptor.
                    let ii = k % islands.len();
                    if k < islands[ii].len() {
                        islands[ii][k] = in_pop;
                    }
                } else {
                    for pop in islands.iter_mut() {
                        if k < pop.len() {
                            pop[k] = in_pop.clone();
                        }
                    }
                }
            }
            seed_results.push(SeedResult {
                tree: ind.tree,
                complexity: ind.complexity,
                error: ind.error,
                fit_kept,
            });
        }
    }

    // #1450: a resume continues the saved totals. They already hold the seed
    // fits, which this process just repeated.
    if let Some(saved) = &saved_fit_accept {
        run_fit.restore(saved);
    }

    // #26: score generation 0 (and any seed population copies) in one batch
    // before the first selection step reads an error.
    #[cfg(feature = "cuda")]
    {
        defer_gpu = score_generation(&mut gpu, &mut gpu_used, &mut islands, &train_data, cfg, &mut backend_reason, gens_done, &mut dispatcher, 0, Some(&run_fit))?;
    }

    // #122: the flat postfix generation loop. It is selected before the first
    // generation and never changes mid-run; everything it cannot represent
    // stays on the historical owned-tree path.
    #[cfg(feature = "cuda")]
    if cfg.variation != VariationMode::Node {
        if let Some(g) = gpu.take() {
            match postfix_variation_for(cfg, train) {
                Ok(variation) if seeds.is_empty() => {
                    return run_postfix_search(
                        cfg,
                        train,
                        test,
                        &train_data,
                        variation,
                        g,
                        archive,
                        islands,
                        rngs,
                        rng,
                        policy,
                        gens_done,
                        converged_early,
                        best_prev,
                        no_improve,
                        candidates,
                        saved_progress.take(), // #1348
                        saved_fit_accept.take(), // #1450
                        save_every,
                        on_checkpoint,
                        backend_reason,
                        backend_device.clone(),
                        &mut dispatcher,
                    );
                }
                Ok(_) => {
                    gpu = Some(g);
                    if cfg.variation == VariationMode::Postfix {
                        return Err(
                            "--variation postfix cannot carry --seed-expr/--seed-file; \
                             use --variation auto"
                                .to_string(),
                        );
                    }
                    if cfg.gpu_notes {
                        eprintln!("# gpu: node variation (seeded start)");
                    }
                }
                Err(reason) => {
                    if cfg.variation == VariationMode::Postfix {
                        return Err(format!("--variation postfix: {}", reason));
                    }
                    gpu = Some(g);
                    if cfg.gpu_notes {
                        eprintln!("# gpu: node variation ({})", reason);
                    }
                }
            }
        } else if cfg.variation == VariationMode::Postfix {
            return Err("--variation postfix needs a usable CUDA device".to_string());
        }
    }

    // #18: one tracker, updated once per generation from the archive. It holds
    // no population state, so it cannot affect the search trajectory.
    let (mut progress_stats, convergence_exact) = ProgressStats::resume(
        saved_progress.as_ref(),
        crate::progress_stats::DEFAULT_WINDOW,
        gens_done,
    ); // #1348
    let restored = saved_progress.is_some() && convergence_exact;
    let mut stats_observed = progress_stats.has_observed();
    // #120: the descriptor archive. Under the passive `--qd` it observes
    // evaluated individuals and never feeds back into selection, so turning it
    // on cannot change the trajectory or the Pareto front, and a resume rebuilds
    // it. Under `--qd-policy` it chooses parents, migration victims and restart
    // aims, so a resume continues the saved archive (#1166).
    let mut qd_archive = if cfg.qd_bins > 0 {
        let archive = if cfg.qd_control == 2 {
            QdArchive::new_random(cfg.qd_bins, cfg.qd_cell_cap)
        } else if cfg.qd_cvt {
            QdArchive::new_cvt(cfg.qd_bins, cfg.qd_cell_cap)
        } else {
            QdArchive::new(cfg.qd_bins, cfg.qd_cell_cap)
        };
        let mut archive = archive.with_nvars(nvars).with_kind(cfg.qd_descriptor).with_workers(cfg.threads); // #1084
        if let Some(state) = saved_qd.take() {
            archive.restore(state).map_err(|e| format!("cannot resume: {e}"))?; // #1166
        }
        Some(archive)
    } else {
        None
    };

    // #211: why the generation loop ends, for the development log's run_end.
    let mut stop_reason: &'static str = if converged_early {
        "already_stopped"
    } else {
        "generations"
    };
    let gens_at_entry = gens_done;
    let mut wall = crate::wall_budget::WallReport {
        exceeded_in_prep: cfg.wall_budget.map_or(false, |w| w.exceeded_in_prep()),
        ..Default::default()
    };
    let mut last_ckpt_s = 0.0f64;

    // #284: everything before the first generation is an exclusive host window:
    // evaluator construction, initial population, seeded solutions and the
    // generation-0 screening/fit. Any fit inside it is moved from host_other to
    // the fit stage, never counted twice.
    let setup_s = t0.elapsed().as_secs_f64();
    #[cfg(feature = "cuda")]
    let setup_fit_s = gpu.as_ref().map(|g| g.fit_host_ms / 1000.0).unwrap_or(0.0);
    #[cfg(not(feature = "cuda"))]
    let setup_fit_s = 0.0;
    run_ledger.record_stage(crate::gpu_stats::Stage::Fit, setup_fit_s);
    run_ledger.record_stage(
        crate::gpu_stats::Stage::HostOther,
        (setup_s - setup_fit_s).max(0.0),
    );
    #[cfg_attr(not(feature = "cuda"), allow(unused_variables, unused_assignments))]
    let mut io_stage_total = 0.0f64;
    let mut eval_stage_total = 0.0f64;
    let mut last_save = std::time::Instant::now();
    let save_interval_s = checkpoint_interval_s();
    if !converged_early {
        let mut fit_mark = run_fit.snapshot(); // #1117: records read the change since the last flush
        let mut dev_rec: Option<crate::devlog::GenRecord> = None; // #1022: reported after the restart step
        for gen in gens_done..cfg.generations {
            gens_done = gen + 1;
            let gen_wall_mark = std::time::Instant::now();

            // #211: development-log scaffolding. With no log attached `dev_mark`
            // is `None`, the counter block is `None`, and every `dev_lap` below
            // returns 0.0 without reading a clock, so the generation is the one
            // it always was.
            let mut dev_mark = cfg.dev_log.is_some().then(std::time::Instant::now);
            let mut stage_mark = std::time::Instant::now();
            let dev_counters = Some(GenCounters {
                timed: cfg.dev_log.is_some() || cfg.gpu,
                fit_paths: run_fit.clone(),
                ..GenCounters::default()
            });
            // The island threads take `Option<&GenCounters>`, which is `Copy`;
            // the owning `Option` stays here for the readout below.
            let dev_counters_ref = dev_counters.as_ref();
            let fit_counts = dev_counters_ref.map(|c| &*c.fit_paths);
            let mut dev_refits = 0usize;
            let mut dev_offers = 0usize;
            let mut dev_admissions = 0usize;
            #[cfg(feature = "cuda")]
            let dev_gpu_before = if dev_mark.is_some() {
                gpu.as_ref().map(|g| g.dev_snapshot(gen))
            } else {
                None
            };
            #[cfg(not(feature = "cuda"))]
            let dev_gpu_before: Option<GpuSnapshot> = None;

            // One fixed subset for the whole generation; a fresh draw next time.
            // `None` means the full training sample, exactly as before.
            let gen_sample = training_for_generation(cfg, train, gen);
            let gen_train = gen_sample.as_ref().unwrap_or(train);
            // #500: rows version of this generation's scoring rows: 0 is the full
            // training sample, a predictor subset gets a version of its own.
            let rows_version: u64 = if gen_sample.is_some() { gen as u64 + 1 } else { 0 };
            // #133: transpose once per distinct sample, not once per use. With
            // no predictor subset the generation shares the full-data view.
            let gen_data_owned;
            let gen_data: &EvalSample = match &gen_sample {
                Some(sample) => {
                    gen_data_owned = EvalSample::new(sample, cfg);
                    &gen_data_owned
                }
                None => &train_data,
            };
            // #85: a fresh screening subset for constant fitting, drawn from
            // this generation's sample. `None` keeps the whole sample.
            let device_fit_sub = defer_gpu && fit_subsample_on_device(cfg, train);
            let fit_sample = if device_fit_sub {
                fit_screened = true;
                None
            } else {
                fit_for_generation(cfg, gen_train, gen)
            };
            let fit_train = fit_sample.as_ref().unwrap_or(gen_train);
            let screened = fit_sample.is_some();
            let island_rows = if screened { None } else { Some(rows_version) };
            if screened {
                fit_screened = true;
            }
            // #85: successive halving phase one scores offspring on the
            // screening sample; phase two promotes the top fraction to a
            // full-data refit and selects against the full-data parents.
            let screen_data = if screened {
                Some(EvalSample::new(fit_train, cfg))
            } else {
                None
            };
            let eval_data = screen_data.as_ref().unwrap_or(gen_data);
            // #120: an `Ind` descriptor is accumulated from the prediction that
            // scored `eval_data`. It describes `gen_train` only when those are
            // the same rows: no per-generation subset and no screening subset.
            let cached_descriptors_valid = gen_sample.is_none() && !screened;
            // #1023: the generation's lexicase cases, from the seed and `gen` alone.
            let lex_cases = (cfg.selection == Selection::Lexicase).then(|| lexicase::CaseSet::for_generation(cfg, gen_train, gen));

            // #86: with predictor subsampling active (and no screening), refit
            // the carried-over population on this generation's fit rows, then
            // score it on the same rows. Re-scoring alone compared constants
            // fitted on the previous generation's subset against freshly fitted
            // offspring and never refitted the elite. In the screened path the
            // parents are already full-data and stay so.
            if gen > 0 && gen_sample.is_some() && !screened {
                for pop in islands.iter_mut() {
                    for ind in pop.iter_mut() {
                        ind.refit_and_reeval(gen_data, fit_train, cfg, fit_counts); // #25
                        if dev_mark.is_some() {
                            dev_refits += 1; // #211
                        }
                    }
                }
            }

            // #85: keep the full-data parents for the selection step.
            let parents: Option<Vec<Vec<Ind>>> = if screened || cfg.selection == Selection::Afp {
                Some(islands.clone())
            } else {
                None
            };
            let dev_prep = dev_lap(&mut dev_mark); // #211
            let stage_prep = stage_lap(&mut stage_mark); // #284

            // ---- parallel generation across islands ---------------------
            let aggs_ref = &aggs;
            let eval_view = eval_data; // #27
            // #463: islands share the thread budget.
            let island_workers = (cfg.threads / islands.len().max(1)).max(1);
            // #76: the front from the previous generation is borrowed, not
            // copied, and the scope ends before this generation updates the
            // archive below. At generation 0 (or with the feature off) it is
            // empty or unused and the search is unchanged.
            let front: &[Sol] = &archive.items;
            // #120: the archive as of the previous generation, borrowed exactly
            // like the Pareto front. It is updated only after the barrier.
            let qd_parents = cfg.qd_policy.then_some((qd_archive.as_ref(), cfg.qd_control));
            // #119: overlap the GPU with the rest of this generation. The CPU
            // threads keep generating and fitting; the main thread drains a
            // bounded queue and scores batches. Selection still waits for every
            // result at the barrier, so the trajectory is unchanged.
            #[cfg(feature = "cuda")]
            // #286: the overlap queue now carries the fit arm too, but only on
            // the wide panels where the serial admission set is every pending
            // candidate with constants. Then fitting an earlier candidate
            // overlaps the island threads' generation of later ones, instead
            // of one evaluate → fit → re-evaluate barrier per generation.
            let pipeline_fit = pipeline_fit_safe(cfg, train.len(), screened).then(|| {
                DeviceArm::Lm(crate::fit::fit_loss(cfg.metric).expect("pipeline_fit_safe admits only LM objectives"))
            });
            #[cfg(feature = "cuda")]
            let pipeline_active = !screened
                && defer_gpu
                && cfg.pipeline_depth > 0
                && (!defers_fit_to_gpu(cfg, defer_gpu) || pipeline_fit.is_some())
                // #288: the overlap batches score compiled programs through the
                // objective kernel; an exact order/rank run must use the plan
                // scorer, so it takes the synchronous (tree) batch instead.
                && crate::metrics::ScoreStat::for_metric(cfg.metric).is_none();
            #[cfg(not(feature = "cuda"))]
            let pipeline_active = false;
            #[cfg(not(feature = "cuda"))]
            #[allow(unused_variables)]
            let pipeline_fit: Option<fit_route::DeviceArm> = None;
            // One batch is `pop / depth` candidates, so `depth` batches queue
            // ahead of the scorer; live memory is at most `(depth + 1) * batch`
            // candidate trees plus their compiled programs.
            let batch_size = (cfg.pop / cfg.pipeline_depth.max(1)).max(1);
            let queue_capacity = cfg.pipeline_depth.max(1) * batch_size;
            #[cfg(not(feature = "cuda"))]
            let _ = (pipeline_active, batch_size, queue_capacity);
            #[cfg(feature = "cuda")]
            let mut pipeline_results: Vec<Vec<Option<PipelineResult>>> =
                vec![vec![None; cfg.pop.max(1)]; islands.len()];
            #[cfg(feature = "cuda")]
            let mut pipeline_error: Option<String> = None;
            #[cfg(feature = "cuda")]
            let drain_before = gpu
                .as_ref()
                .map_or((0.0, 0.0), |g| (g.drain_eval_ms, g.drain_fit_ms));
            #[cfg(feature = "cuda")]
            let mut pipeline_scored = false;
            #[cfg(feature = "cuda")]
            let mut pipeline_route = FitRoute::new(FitSettings::of(cfg), gpu.as_ref().is_some_and(|g| g.tail_overlap))
                .with_rotation(Rotation::of(cfg.seed, gen, islands.len()));
            #[cfg(feature = "cuda")]
            let mut pipeline_tail = PipelineTail { rows: gen_train, pending: PendingTail::default() };
            #[cfg(feature = "cuda")]
            let mut fit_queue = PipelineFitQueue::default();
            let deferred = defer_gpu && !screened; // #1079: `score_generation` may clear `defer_gpu`
            std::thread::scope(|s| {
                // The queue lives in the scope: producers take a clone of the
                // sender, and `drain` consumes the original so it can end.
                #[cfg(feature = "cuda")]
                let queue = if pipeline_active {
                    Some(crate::pipeline::JobQueue::new(queue_capacity))
                } else {
                    None
                };
                #[cfg(feature = "cuda")]
                let senders: Vec<Option<std::sync::mpsc::SyncSender<PipelineJob>>> =
                    (0..islands.len())
                        .map(|_| queue.as_ref().map(|q| q.sender()))
                        .collect();
                #[cfg(not(feature = "cuda"))]
                let senders: Vec<Option<std::sync::mpsc::SyncSender<PipelineJob>>> =
                    vec![None; islands.len()];

                let handles: Vec<_> = islands
                    .iter_mut()
                    .zip(rngs.iter_mut())
                    .zip(mixes.iter_mut())
                    .zip(senders.into_iter())
                    .enumerate()
                    .map(|(i, (((isl, r), mix), sender))| {
                        // #10: carry the block registry into the island thread.
                        let blocks = blocks.clone();
                        let parents = Parents { front: policy.front(i, front), qd: qd_parents, source: policy.parent_source(i), cases: lex_cases.as_ref(), lexicase: None }; // #76 #120 #1081 #1070 #1023
                        s.spawn(move || {
                            expr::set_blocks(blocks);
                            #[cfg(feature = "cuda")]
                            if crate::gpu::injected_fault("island_panic") {
                                panic!("injected island panic"); // #1090: test hook
                            }
                            evolve_island(
                                isl,
                                r,
                                cfg,
                                &eval_view,
                                fit_train,
                                nvars,
                                aggs_ref,
                                screened,
                                defer_gpu && !screened,
                                parents,
                                sender.as_ref().map(|t| (t, i)), // #119
                                dev_counters_ref, // #211
                                island_workers, // #463
                                mix, // #471
                                island_rows, // #500
                            ) // #85
                        })
                    })
                    .collect();

                #[cfg(feature = "cuda")]
                if let Some(queue) = queue {
                    pipeline_error = queue.drain(batch_size, |jobs| {
                        pipeline_scored = true;
                        score_pipeline_batch(
                            jobs,
                            &mut gpu,
                            &mut pipeline_results,
                            gen,
                            pipeline_fit,
                            &mut fit_queue,
                            &mut pipeline_route,
                            &mut pipeline_tail,
                        )
                    });
                    if pipeline_error.is_none() {
                        if let (Some(fit), false) = (pipeline_fit, fit_queue.is_empty()) {
                            pipeline_error = fit_pipeline_queue(
                                &mut fit_queue,
                                &mut gpu,
                                &mut pipeline_results,
                                gen,
                                fit,
                                &mut pipeline_route,
                                &mut pipeline_tail,
                            )
                            .err();
                        }
                    }
                }

                join_islands(handles, gen)
            })?;
            let dev_search = dev_lap(&mut dev_mark); // #211: island scope
            candidates += GenCounters::total(dev_counters_ref, |c| &c.offspring);
            let stage_search = stage_lap(&mut stage_mark); // #284: see note below

            #[cfg(feature = "cuda")]
            {
                if pipeline_active {
                    if pipeline_error.is_none() {
                        if let (Some(g), Some(_)) = (gpu.as_mut(), pipeline_fit) {
                            pipeline_error =
                                finish_pipeline_fallbacks(g, &mut pipeline_route, &mut pipeline_results, &mut pipeline_tail, gen)
                                    .err();
                        }
                    }
                    if pipeline_error.is_none() {
                        // Results are keyed by (island, slot), so the arrival order
                        // across concurrent island threads cannot change them.
                        // #560: a result for a replaced candidate is dropped, which
                        // leaves the slot pending for `score_generation` below; a
                        // rejected dimension keeps its infinite error.
                        let mut nonfinite_slots: Vec<(usize, usize)> = Vec::new();
                        let mut floor_slots: Vec<(usize, usize)> = Vec::new();
                        for (i, slots) in pipeline_results.iter_mut().enumerate() {
                            for (j, value) in slots.iter_mut().enumerate() {
                                let Some(r) = value.take() else { continue };
                                let ind = &mut islands[i][j];
                                if expr::structural_hash(&ind.tree) != r.offered {
                                    continue;
                                }
                                if let Some(tree) = r.tree {
                                    ind.complexity = cfg.complexity_model.complexity(&tree);
                                    ind.tree = tree;
                                }
                                if cfg.accepts_dimensions(&ind.tree) {
                                    ind.set_scored(r.error, r.book); // #1082
                                } else {
                                    ind.set_error(f64::INFINITY);
                                }
                                match r.nonfinite {
                                    DeviceInf::None => {}
                                    DeviceInf::Range => nonfinite_slots.push((i, j)),
                                    DeviceInf::TradeFloor => floor_slots.push((i, j)),
                                }
                            }
                        }
                        if let Some(g) = gpu.as_mut() {
                            g.rows_version = rows_version;
                            g.check_device_nonfinite(&mut islands, &nonfinite_slots, &floor_slots, gen_data, cfg, gen);
                        }
                        if pipeline_scored {
                            gpu_used = true;
                        }
                        // Score anything the kernel could not compile (left
                        // pending) through the normal CPU fallback.
                        defer_gpu =
                            score_generation(&mut gpu, &mut gpu_used, &mut islands, gen_data, cfg, &mut backend_reason, gen, &mut dispatcher, rows_version, fit_counts)?;
                    } else {
                        // Stop the GPU and finish the generation on the CPU; a
                        // failed batch must never leave a wrong (or missing)
                        // number behind. The merge above did not run: the
                        // pending slots still hold the offered trees.
                        if let Some(e) = pipeline_error.take() {
                            gpu_lost(cfg, e, &mut backend_reason)?;
                        }
                        // #958: the early fits are discarded; their tickets
                        // wait for the workers before the pool moves.
                        drop(std::mem::take(&mut pipeline_tail.pending));
                        // #121: keep the pool for the rescore, then drop the
                        // evaluator; a failed batch also scores via the pool.
                        let fallback = gpu
                            .as_mut()
                            .map(|g| g.take_fallback())
                            .unwrap_or_else(|| {
                                FallbackPool::new(
                                    fallback_workers(cfg.threads),
                                    FALLBACK_QUEUE_CHUNKS,
                                )
                            });
                        gpu = None;
                        finish_pipeline_loss(&mut islands, &mut pipeline_results, gen_data, cfg, &fallback, fit_counts);
                        defer_gpu = false;
                    }
                } else if !screened {
                    // #26: one batched call covers every candidate of the
                    // generation (the pre-#119 synchronous path).
                    defer_gpu =
                        score_generation(&mut gpu, &mut gpu_used, &mut islands, gen_data, cfg, &mut backend_reason, gen, &mut dispatcher, rows_version, fit_counts)?;
                }
            }
            if cfg.adaptive_mix && deferred {
                learn_mix_at_barrier(&mut islands, &mut mixes); // #1079
            }
            let dev_eval = dev_lap(&mut dev_mark); // #211: evaluator batch
            let stage_eval = stage_lap(&mut stage_mark); // #284

            // #85: successive halving phase two. Promote the top fraction of
            // the screening offspring, refit and re-score them on every
            // training row, then select the next population against the
            // full-data parents. The archive only ever sees full-data scores.
            if let Some(parents) = parents {
                let promote = promoted_count(cfg.pop);
                for (pop, parents) in islands.iter_mut().zip(parents) {
                    if !screened {
                        // #465: survivors of parents + offspring + immigrants.
                        let mut combined = parents;
                        combined.extend(std::mem::take(pop));
                        *pop = afp_select(combined, cfg.pop);
                        continue;
                    }
                    let mut offspring = std::mem::take(pop);
                    offspring.sort_by(|a, b| {
                        crate::error_order::cmp_error(a.error, b.error)
                    });
                    let top: Vec<Ind> = offspring.into_iter().take(promote).collect();
                    // #463: the refits are independent; results keep the order.
                    let promoted: Vec<Ind> = par_map(
                        batch_workers(cfg.threads, top.len(), train_data.sample.len()),
                        top,
                        |mut ind| {
                            let sol = refit_survivor(&ind.tree, &train_data, cfg, fit_counts);
                            ind.tree = sol.tree;
                            ind.set_error(sol.error);
                            ind.complexity = sol.cost;
                            ind
                        },
                    );
                    if dev_mark.is_some() {
                        dev_refits += promoted.len(); // #211
                    }
                    let mut combined = parents;
                    combined.extend(promoted);
                    if cfg.selection == Selection::Afp {
                        combined = afp_select(combined, cfg.pop);
                    } else {
                        select_population(&mut combined, cfg.pop);
                    }
                    *pop = combined;
                }
            }
            let dev_select = dev_lap(&mut dev_mark); // #211
            let stage_select = stage_lap(&mut stage_mark); // #284

            // ---- archive + convergence bookkeeping ----------------------
            let filter_fixed_archive = fixed_position_filter(cfg, nvars); // #848
            let mut gen_best = f64::INFINITY;
            for pop in &islands {
                for ind in pop {
                    if ind.error < gen_best {
                        gen_best = ind.error;
                    }
                    if dev_mark.is_some() {
                        // #211: "admission" is the archive's own dominance test,
                        // asked before the insert so the count is a property of
                        // the offer, not of the insertion order.
                        dev_offers += 1;
                        if archive.admits(ind.error, ind.complexity) {
                            dev_admissions += 1;
                        }
                    }
                    if filter_fixed_archive
                        && archive.admits(ind.error, ind.complexity)
                        && fixed_position_archived(&ind.tree, cfg)
                    {
                        continue; // #848
                    }
                    archive.try_insert_view(
                        &ind.tree,
                        ind.error,
                        expr::complexity(&ind.tree),
                        ind.complexity,
                    );
                }
            }
            let dev_archive = dev_lap(&mut dev_mark); // #211
            let stage_archive = stage_lap(&mut stage_mark); // #284

            policy.offer(&islands[..], &|t| !(filter_fixed_archive && fixed_position_archived(t, cfg))); // #1070
            policy.observe(&islands[..]); // #1022: each island's own stall, after the archive update

            #[cfg(feature = "cuda")]
            let (drain_eval_s, drain_fit_s) = gpu.as_ref().map_or((0.0, 0.0), |g| {
                (
                    (g.drain_eval_ms - drain_before.0) / 1000.0,
                    (g.drain_fit_ms - drain_before.1) / 1000.0,
                )
            });
            #[cfg(not(feature = "cuda"))]
            let (drain_eval_s, drain_fit_s) = (0.0f64, 0.0f64);
            // #284: exclusive main-thread stages. `prep` is the generation
            // setup/carried refit window, which has no dedicated name in the
            // stage enum, so it is `host_other`. The evaluator window is
            // accumulated and partitioned with the nested fit window after the
            // loop, so fit is never counted twice.
            run_ledger.record_stage(crate::gpu_stats::Stage::HostOther, stage_prep);
            run_ledger.record_island_window_overlap(
                stage_search,
                GenCounters::seconds(dev_counters_ref, |c| &c.fit_ns),
                islands.len().max(1) * island_workers,
                drain_eval_s,
                drain_fit_s,
            );
            run_ledger.record_stage(crate::gpu_stats::Stage::Select, stage_select);
            run_ledger.record_stage(crate::gpu_stats::Stage::Archive, stage_archive);
            eval_stage_total += stage_eval;

            // #256: a time-budget stop is not convergence and not terminal.
            // The generation finishes (progress event, bookkeeping, migration,
            // checkpoint) and the loop ends after it.
            // #1019: the process-clock budget stops the loop the same way.
            let wall_hit = cfg.wall_budget.map_or(false, |w| {
                w.stops_at(
                    gen_wall_mark.elapsed().as_secs_f64(),
                    last_ckpt_s,
                    gen + 1 == cfg.generations,
                    cfg.interim_chunk && on_checkpoint.is_some(),
                )
            });
            let budget_hit = wall_hit
                || cfg
                    .time_budget
                    .map_or(false, |budget| t0.elapsed().as_secs_f64() >= budget);

            // #18: convergence is a pure reading of the archive; O(front size).
            let convergence = progress_stats.observe(gens_done, gen_best, &archive);
            stats_observed = true;

            if let Some(report) = &cfg.progress {
                report(Progress {
                    generation: gens_done,
                    total_generations: cfg.generations,
                    best_error: gen_best,
                    pareto_members: archive.items.len(),
                    // #18: every progress event carries the four numbers.
                    convergence,
                });
            }

            // #211: one development-log record per completed generation, written
            // at the same boundary `--progress` reports. Everything here is a
            // reading of state the search already holds; nothing is drawn from
            // the RNG and nothing is written back.
            if let Some(observe) = &cfg.front_observer {
                observe(gens_done, t0.elapsed().as_secs_f64(), &archive);
            }
            if cfg.dev_log.is_some() {
                #[cfg(feature = "cuda")]
                let gpu_now = gpu.as_ref().map(|g| g.dev_snapshot(gen));
                #[cfg(not(feature = "cuda"))]
                let gpu_now: Option<GpuSnapshot> = None;
                // The population error vector and per-island best are read here,
                // once, rather than inside the helper: the log pays for them
                // only when it exists.
                let mut dev_errors: Vec<f64> = Vec::with_capacity(cfg.pop * islands.len());
                let mut dev_island_best: Vec<f64> = Vec::with_capacity(islands.len());
                for pop in &islands {
                    let mut best = f64::INFINITY;
                    for ind in pop {
                        if ind.error.is_finite() {
                            dev_errors.push(ind.error);
                            best = best.min(ind.error);
                        }
                    }
                    dev_island_best.push(best);
                }
                let mut rec = dev_generation(
                    gens_done,
                    cfg,
                    dev_errors,
                    dev_island_best,
                    &archive,
                    convergence,
                    dev_rng_key(&rngs, &rng),
                    t0.elapsed().as_secs_f64(),
                    [dev_prep, dev_search, dev_eval, dev_select, dev_archive],
                    dev_counters_ref,
                    dev_offers,
                    dev_admissions,
                    dev_refits,
                    dev_gpu_before.zip(gpu_now).map(|(b, n)| n.since(&b)),
                    qd_archive.as_ref().map(|q| {
                        let r = q.report();
                        crate::devlog::QdGen {
                            occupied: r.occupied_reachable,
                            reachable: r.reachable,
                            coverage: r.reachable_coverage,
                            entropy: r.occupancy_entropy,
                        }
                    }),
                );
                rec.lexicase_cases = lex_cases.as_ref().map(|c| c.len()); // #1023
                rec.books = book_counts(&islands, cfg); // #1082
                dev_rec = Some(rec);
            }

            if gen_best.is_finite() {
                if cfg.fitness.is_metric() && cfg.metric.is_solved(gen_best) {
                    converged_early = true;
                    stop_reason = "solved"; // #211
                    flush_dev_generation(cfg, dev_rec.take(), 0, &policy, fit_accept_delta(cfg, &run_fit, &mut fit_mark));
                    break;
                }
                if crate::progress_stats::no_improvement(best_prev, gen_best) {
                    no_improve += 1;
                } else {
                    no_improve = 0;
                }
                best_prev = best_prev.min(gen_best);
                if cfg.patience > 0 && no_improve >= cfg.patience {
                    converged_early = true;
                    stop_reason = "patience"; // #211
                    flush_dev_generation(cfg, dev_rec.take(), 0, &policy, fit_accept_delta(cfg, &run_fit, &mut fit_mark));
                    break;
                }
            }

            // ---- migration and restarts (#1081: the island policy) --------
            let restarts = policy.barrier(
                gen,
                &archive.items,
                &mut TreeIslands {
                    islands: &mut islands,
                    rngs: &mut rngs,
                    cfg,
                    nvars,
                    aggs: &aggs,
                    gen_train,
                    gen_data,
                    fit_train,
                    defer_gpu,
                    qd: qd_archive.as_ref(),
                    cached_descriptors_valid,
                    fit_counts,
                },
            );
            flush_dev_generation(cfg, dev_rec.take(), restarts.len(), &policy, fit_accept_delta(cfg, &run_fit, &mut fit_mark));

            // #26: migration and restarts may have added pending individuals;
            // score them before the checkpoint so a saved state is never NaN.
            #[cfg(feature = "cuda")]
            {
                defer_gpu =
                    score_generation(&mut gpu, &mut gpu_used, &mut islands, gen_data, cfg, &mut backend_reason, gen, &mut dispatcher, rows_version, fit_counts)?;
            }

            // #120: record this generation's evaluated behaviours. The order
            // is fixed (island 0..I, population order, then the archive), so
            // the archive is a deterministic function of the trajectory.
            if let Some(qd) = qd_archive.as_mut() {
                let mut items = Vec::new();
                for pop in &islands {
                    for ind in pop {
                        if ind.error.is_finite() {
                            // #120: the descriptor the scoring pass already
                            // accumulated. `None` means the archive falls back
                            // to its known-descriptor cache or one evaluation
                            // (GPU-scored, subsampled or checkpointed trees).
                            let d = if cached_descriptors_valid {
                                ind.descriptor
                            } else {
                                None
                            };
                            items.push((ind.tree.clone(), ind.error, ind.complexity, d));
                        }
                    }
                }
                for s in &archive.items {
                    items.push((s.tree.clone(), s.error, s.cost, None));
                }
                qd.record_with_descriptors_by(items, gen_train, |t| qd_descriptor_of(t, gen_data, cfg)); // #1084
            }

            // A checkpoint is taken only at a generation boundary: all of the
            // generation's work, including migration and restarts, is done.
            if checkpoint_due(save_every, gens_done, last_save.elapsed().as_secs_f64(), save_interval_s) {
                last_save = std::time::Instant::now();
                let io_mark = std::time::Instant::now();
                let backend = checkpoint_backend(defer_gpu, fit_only_device, gpu_used);
                let cp = snapshot(
                    cfg,
                    backend,
                    scoring_kind(gpu_used),
                    gens_done,
                    converged_early,
                    best_prev,
                    no_improve,
                    &archive,
                    &islands,
                    &rngs,
                    &policy, // #1022 #1081
                    &mixes,
                    &rng,
                    train,
                    test,
                    None,
                    candidates,
                    qd_archive.as_ref(), // #1166
                    &progress_stats, // #1348
                    fit_accept_report(cfg, &run_fit), // #1450
                );
                emit(&mut on_checkpoint, &cp);
                last_ckpt_s = io_mark.elapsed().as_secs_f64();
                io_stage_total += last_ckpt_s;
            }

            let defers_at_limit = cfg.wall_budget.map_or(false, |w| {
                w.defers_at_limit(gen + 1 == cfg.generations, cfg.interim_chunk && on_checkpoint.is_some())
            });
            if budget_hit && !defers_at_limit {
                stop_reason = "time_budget"; // #211
                wall.process_clock_stop = wall_hit;
                break;
            }
        }
    }

    // #284: in a non-CUDA build the evaluator window is not emitted (there is
    // no GPU report), but the stage clock still runs so the code is identical.
    #[cfg(not(feature = "cuda"))]
    let _ = eval_stage_total;
    // The measured evaluator windows join the ledger before the closure check;
    // the fit part is reclassified below after the gadget's totals are known.
    run_ledger.record_stage(crate::gpu_stats::Stage::Io, io_stage_total);
    run_ledger.record_stage(crate::gpu_stats::Stage::Eval, eval_stage_total);

    // #284: close the generation loop's measured stages to the run clock. Any
    // gap between the last stage boundary and this mark is still host time.
    let tail_start = std::time::Instant::now();
    let pre_tail_elapsed = tail_start.duration_since(t0).as_secs_f64();
    let accounted_before_tail = run_ledger.stage_sum_s();
    if pre_tail_elapsed > accounted_before_tail {
        run_ledger.record_stage(
            crate::gpu_stats::Stage::HostOther,
            pre_tail_elapsed - accounted_before_tail,
        );
    }

    // #855: an interim chunk saves the search state and skips the report.
    // #1019: a chunk that reaches the generation limit with too little wall
    // budget left for the final refit also ends as an interim chunk. A process
    // that ran no generation always finalizes, so a resume at the limit ends.
    wall.final_deferred = cfg.interim_chunk
        && on_checkpoint.is_some()
        && stop_reason == "generations"
        && gens_done > gens_at_entry
        && cfg.wall_budget.map_or(false, |w| w.defers_final());
    let interim = cfg.interim_chunk
        && (stop_reason == "time_budget" || wall.final_deferred)
        && on_checkpoint.is_some();

    // Capture the exit state before the final full-data archive rebuild: the
    // saved search archive is the one at the last completed generation. It is
    // emitted after the rebuild (#256) so it also carries the archive the run
    // reports. #1166: the QD archive is captured before its refit below too.
    let mut io_final_s = 0.0f64;
    let io_mark = std::time::Instant::now();
    let pending_cp: Option<Checkpoint> = if on_checkpoint.is_some() {
        let backend = checkpoint_backend(defer_gpu, fit_only_device, gpu_used);
        let cp = snapshot(
            cfg,
            backend,
            scoring_kind(gpu_used),
            gens_done,
            converged_early,
            best_prev,
            no_improve,
            &archive,
            &islands,
            &rngs,
            &policy, // #1022 #1081
            &mixes,
            &rng,
            train,
            test,
            None,
            candidates,
            qd_archive.as_ref(), // #1166
            &progress_stats, // #1348
            fit_accept_report(cfg, &run_fit), // #1450
        );
        Some(cp)
    } else {
        None
    };
    io_final_s += io_mark.elapsed().as_secs_f64();

    // #120: promoted cell elites are rebuilt exactly on every training row in
    // f64 before they are reported. Screening and row subsets may guide the
    // search, but the QD report is never a subset estimate.
    if cfg.qd_policy && !interim {
        if let Some(qd) = qd_archive.as_mut() {
            qd.refit_all(|tree| {
                let sol = refit_survivor(tree, &train_data, cfg, Some(&run_fit));
                (sol.error, sol.cost)
            });
        }
    }

    // #169: with the GPU-fit arm every finalist is also refit by the exact CPU
    // f64 LM before it is scored on all training rows.
    let gpu_fit_used =
        cfg.fit_strategy.defers_to_gpu() && (gpu_used || fit_only_device);
    let mut refit_report = RefitReport::default();
    let mut fixed_position_fallback = false; // #848
    if !interim
        && (subsampling_active(cfg, train)
            || gpu_used
            || fit_only_device
            || resumed_inexact
            || fit_screened
            || cfg.fit_irls_active())
    {
        // Generation fitness was estimated on subsets, or on the GPU in f32, so
        // the front is rebuilt from the surviving trees and scored on every
        // training row with the CPU in f64. From here on the archive and every
        // number derived from it are full-data and match the CPU backend.
        let rebuilt = full_data_archive(
            &archive,
            &islands,
            &train_data,
            cfg,
            gpu_fit_used || cfg.fit_irls_active(),
            Some(&run_fit),
        );
        archive = rebuilt.0;
        refit_report = rebuilt.1;
        fixed_position_fallback = refit_report.fixed_position_fallback;
    } else if !interim {
        let filter_fixed_archive = fixed_position_filter(cfg, nvars); // #848
        for pop in &islands {
            for ind in pop {
                if filter_fixed_archive && fixed_position_archived(&ind.tree, cfg) {
                    continue; // #848
                }
                archive.try_insert(Sol {
                    complexity: expr::complexity(&ind.tree),
                    cost: ind.complexity,
                    tree: ind.tree.clone(),
                    error: ind.error,
                });
            }
        }
        if filter_fixed_archive && archive.items.is_empty() {
            fixed_position_fallback = true;
            for pop in &islands {
                for ind in pop {
                    archive.try_insert(Sol {
                        complexity: expr::complexity(&ind.tree),
                        cost: ind.complexity,
                        tree: ind.tree.clone(),
                        error: ind.error,
                    });
                }
            }
        }
    }
    let (archive, prune_report) = if interim {
        (archive, PruneReport::default())
    } else {
        prune::prune_archive(archive, train, &train_data, cfg, Some(&run_fit))
    };
    let sorted = archive.sorted();
    // #27: one transpose for the whole test sample, shared by every front
    // entry. Multi-output keeps its own scalar path.
    let test_data = if interim { None } else { Some(EvalSample::new(test, cfg)) };
    let test_errors: Vec<f64> = sorted
        .iter()
        .filter_map(|s| {
            let test_data = test_data.as_ref()?;
            // #15: fit the per-output constants on train, then score test.
            Some(if train.is_multi() {
                multi::combined_test_error(&s.tree, train, test, cfg.metric, cfg.fit_iters)
            } else {
                eval_error_on(&s.tree, test_data, cfg.metric)
            })
        })
        .collect();
    let mut final_archive = Archive::new(archive.cap);
    final_archive.items = sorted;
    if let Some(mut cp) = pending_cp {
        if !interim {
            cp.final_archive = Some(Archive {
                items: final_archive.items.clone(),
                cap: final_archive.cap,
            });
        }
        let io_mark = std::time::Instant::now();
        emit(&mut on_checkpoint, &cp);
        io_final_s += io_mark.elapsed().as_secs_f64();
    }

    // #18: the last in-loop reading describes the final generation. If no
    // generation ran (a resumed run that had already converged, or a zero
    // budget), take one reading of the final archive so the JSON is populated.
    let mut convergence = progress_stats.current();
    // #26: a GPU-guided run's in-loop readings are on the f32 proxy; take the
    // final reading from the rebuilt f64 archive so the reported statistics
    // describe the numbers the user sees.
    if !interim && (!stats_observed || gpu_used || (resumed && !restored)) {
        let best = final_archive
            .items
            .iter()
            .map(|s| s.error)
            .fold(f64::INFINITY, f64::min);
        convergence = progress_stats.observe(gens_done, best, &final_archive);
    }

    // #284: the exact finalist refit is a fit-stage leaf, and the remaining tail
    // (test scoring, report bookkeeping) is a measured host window.
    let gpu_fit_refits = refit_report.refits;
    let refit_tail_s = refit_report.refit_s;
    run_ledger.record_stage(crate::gpu_stats::Stage::Fit, refit_tail_s);
    run_ledger.record_refit(gpu_fit_refits as u64, refit_tail_s);
    run_ledger.record_refit_busy(refit_report.refit_busy_min_s, refit_report.refit_busy_max_s);
    let end_s = t0.elapsed().as_secs_f64();
    let tail_total = (end_s - pre_tail_elapsed).max(0.0);
    run_ledger.record_stage(crate::gpu_stats::Stage::Io, io_final_s);
    run_ledger.record_stage(
        crate::gpu_stats::Stage::HostOther,
        (tail_total - refit_tail_s - io_final_s).max(0.0),
    );
    run_ledger.set_wall(end_s);

    // #131: the GPU report is emitted only for a run that actually used the
    // device, so a CPU run's JSON is byte-identical to before.
    #[cfg(feature = "cuda")]
    let gpu_stats = if gpu_used || fit_only_device {
        gpu.as_ref().map(|g| {
            let mut s = g.run_stats();
            s.fit_refits = gpu_fit_refits;
            s.fit_refit_candidates = refit_report.candidates;
            s.fit_carried_kept = refit_report.carried_kept;
            s.fit_refit_s = refit_report.refit_s;
            s.fit_rescore_s = refit_report.rescore_s;
            s.fit_admission = cfg.fit_admission;
            s.fit_polish = cfg.fit_polish;
            s.fit_max_iters = cfg.fit_max_iters_effective();
// #284: absorb the device intervals and fit leaves, then add the
            // exclusive main-thread stages. Fit is a sub-window of the measured
            // eval window, so it is partitioned out exactly once.
            let mut ledger = run_ledger.clone();
            ledger.absorb(&s.ledger);
            // Fit is a sub-window of the measured eval window. The part before
            // the loop (generation 0) is already booked as Fit; only the loop's
            // share is reclassified, so the stage sum never grows.
            let fit_loop_s = ((s.fit_host_ms - g.drain_fit_ms) / 1000.0 - setup_fit_s).max(0.0);
            ledger.reclassify_eval_to_fit(fit_loop_s);
            ledger.close_at(end_s, t0.elapsed().as_secs_f64());
            s.ledger = ledger;
            s.fit_fallback_max = cfg.fit_fallback_max;
            s
        })
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_stats: Option<GpuRunStats> = {
        let _ = gpu_fit_refits;
        None
    };

    Ok(Outcome {
        archive: final_archive,
        test_errors,
        generations: gens_done,
        converged_early: reported_converged_early(converged_early, &convergence),
        seeds: seed_results,
        // #18: the four convergence numbers for the final --json output.
        convergence,
        // #85: the CLI states both numbers; `0` keeps the old output.
        fit_samples: if fit_screened {
            let rows = effective_fit_rows(cfg, train);
            if rows > 0 { rows.min(train.len()) } else { cfg.fit_samples.min(train.len()) }
        } else {
            0
        },
        fit_rows: if fit_screened && cfg.fit_rows >= 2 {
            cfg.fit_rows.min(train.len())
        } else {
            0
        },
        archive_refit: fit_screened,
        // #86: the effective subset actually used, after the break-even rule.
        predictor_samples: effective_predictor_samples(cfg, train).unwrap_or(0),
        backend: scoring_kind(gpu_used),
        backend_reason: if backend_reason.is_none() && dispatcher.ledger().cost_model_kept_cpu() {
            Some("dispatch: cost model kept every stage on the cpu".to_string())
        } else {
            backend_reason
        },
        device: if gpu_used || fit_only_device {
            backend_device
        } else {
            None
        },
        gpu: gpu_stats,
        // #290: calibrated model plus the per-stage route ledger.
        dispatch: dispatcher.snapshot(),
        // #120: coverage of the descriptor grid for this run.
        qd: qd_archive.as_ref().map(|q| q.report()),
        stop_reason, // #211
        prune: prune_report,
        candidates_evaluated: candidates,
        fixed_position_fallback,
        interim,
        wall,
        convergence_exact,
        fit_accept: fit_accept_report(cfg, &run_fit),
        books: book_counts(&islands, cfg), // #1082
    })
}

#[cfg(all(test, feature = "cuda"))]
#[path = "gpu_fold_tests.rs"]
mod gpu_fold_tests;

#[cfg(all(test, feature = "cuda"))]
#[path = "gpu_dead_start_tests.rs"]
mod gpu_dead_start_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// #1127: the exit rule of the checkpoint identity, a fit-only device run
    /// scores on the host, so both snapshot sites of its process say `cpu`.
    #[test]
    fn checkpoint_backend_of_a_fit_only_device_run_is_cpu() {
        let (defer_gpu, fit_only_device, gpu_used) = (true, true, false);
        assert_eq!(checkpoint_backend(defer_gpu, fit_only_device, gpu_used), Backend::Cpu);
        assert_eq!(checkpoint_backend(true, true, true), Backend::Gpu);
    }

    /// #1127: no run that is not fit-only changes a checkpoint byte, for every
    /// state either site can see.
    #[test]
    fn checkpoint_backend_is_unchanged_for_runs_that_are_not_fit_only() {
        for defer_gpu in [false, true] {
            for gpu_used in [false, true] {
                let old = if defer_gpu || gpu_used { Backend::Gpu } else { Backend::Cpu };
                assert_eq!(checkpoint_backend(defer_gpu, false, gpu_used), old);
            }
        }
    }

    /// #1060: a fit-only device run defers the fit to the device but scores every
    /// candidate on the host (`gpu_used` stays false), so the cost sidecar says `cpu`.
    #[test]
    fn the_sidecar_backend_of_a_fit_only_device_run_is_cpu() {
        let gpu_used = false;
        assert_eq!(scoring_kind(gpu_used), crate::backend::Kind::Cpu);
        assert_eq!(scoring_kind(true), crate::backend::Kind::Gpu);
    }

    /// #453: `n` eligible `c0 * x0 + c1` plans, one constant pair each.
    fn affine_plans(n: usize) -> Vec<(usize, usize, crate::fit::GpuFitPlan)> {
        use crate::expr::{constant, input, node, Op};
        (0..n)
            .map(|k| {
                let tree = node(
                    Op::Add,
                    vec![node(Op::Mul, vec![constant(1.0), input(0)]), constant(0.5)],
                );
                (0, k, crate::fit::gpu_fit_plan_reason(&tree, false).expect("an eligible plan"))
            })
            .collect()
    }

    /// #601: only candidates with a plan count toward the flush threshold, and
    /// `take` empties the queue.
    #[test]
    fn fit_queue_counts_planned_candidates_and_empties_on_take() {
        let mut q = PipelineFitQueue::default();
        assert!(q.is_empty());
        for (i, j, plan) in affine_plans(3) {
            q.push((i, j, crate::expr::input(0)), j as u64, Ok(plan));
        }
        q.push(
            (0, 9, crate::expr::input(0)),
            9,
            Err(crate::fit::GpuFitReject::UnsupportedOp),
        );
        assert_eq!(q.planned(), 3);
        assert!(!q.is_empty());
        let (jobs, offered, entries) = q.take();
        assert_eq!((jobs.len(), offered.len(), entries.len()), (4, 4, 4));
        assert!(q.is_empty());
        assert_eq!(q.planned(), 0);
    }

    /// A launch so expensive that one fit cannot amortise it but 64 can.
    fn costly_launch() -> crate::dispatch::Dispatcher {
        let mut cal = crate::dispatch::Calibration::default();
        cal.launch_s = 5.0;
        crate::dispatch::Dispatcher::new(cal)
    }

    /// #453: one candidate alone routes to the CPU, 64 together route to the
    /// device, and the admission sends all 64 to the device.
    #[test]
    fn fit_batch_plans_the_batch_not_each_candidate() {
        let rows = 2_456_306;
        let alone = plan_fit_batch(&mut costly_launch(), rows, 8, None, affine_plans(1));
        assert!(alone.jobs.is_empty(), "a batch of one pays the whole launch");
        assert_eq!(alone.refused.len(), 1);
        assert_eq!(alone.refused[0].2, FitFallbackCause::DispatchCost);

        let batch = plan_fit_batch(&mut costly_launch(), rows, 8, None, affine_plans(64));
        assert_eq!(batch.jobs.len(), 64);
        assert!(batch.refused.is_empty());
        let decision = batch.decision.expect("a batch decision");
        assert_eq!(decision.route, crate::dispatch::Route::Device);
    }

    /// #453: a CPU batch labels every candidate `dispatch_cost` and the ledger
    /// holds one fit call carrying all of them.
    #[test]
    fn fit_batch_ledger_has_one_decision_with_all_candidates() {
        let rows = 2_456_306;
        let mut d = crate::dispatch::Dispatcher::new(crate::dispatch::Calibration {
            launch_s: 1.0e9,
            ..crate::dispatch::Calibration::default()
        });
        let cpu = plan_fit_batch(&mut d, rows, 8, None, affine_plans(64));
        assert_eq!(cpu.refused.len(), 64);
        assert!(cpu.refused.iter().all(|r| r.2 == FitFallbackCause::DispatchCost));
        let entry = d.ledger().entry(crate::dispatch::Stage::Fit).expect("fit row");
        assert_eq!((entry.calls, entry.candidates), (1, 64));

        let mut d = costly_launch();
        let batch = plan_fit_batch(&mut d, rows, 8, None, affine_plans(64));
        d.record(batch.decision.unwrap(), 0.0, batch.jobs.len(), batch.bytes);
        let entry = d.ledger().entry(crate::dispatch::Stage::Fit).expect("fit row");
        assert_eq!((entry.calls, entry.candidates), (1, 64));
    }

    /// #453: a candidate below its own `32 * nconst` row floor keeps its
    /// structural `too_few_rows` cause and does not join the batch.
    #[test]
    fn fit_batch_keeps_the_per_candidate_row_floor() {
        let batch = plan_fit_batch(&mut costly_launch(), 40, 8, None, affine_plans(3));
        assert!(batch.jobs.is_empty());
        assert_eq!(batch.refused.len(), 3);
        assert!(batch.refused.iter().all(|r| r.2 == FitFallbackCause::TooFewRows));
        assert!(batch.decision.is_none());
    }

    #[test]
    fn gpu_fit_off_reason_follows_the_fit_decision() {
        use crate::fit::FitStrategy;
        use crate::metrics::Metric;
        for &metric in Metric::all() {
            let cfg = Config {
                metric,
                fit_strategy: FitStrategy::Gpu,
                fit_iters: 5,
                ..Config::default()
            };
            let reason = gpu_fit_off_reason(&cfg);
            assert_eq!(reason.is_none(), defers_fit_to_gpu(&cfg, true), "{}", metric.name());
            if crate::fit::gpu_fit_metric_error(metric).is_none() {
                assert_eq!(reason, None, "{}", metric.name());
            } else {
                assert_eq!(reason, crate::fit::gpu_fit_metric_error(metric));
            }
        }
        let cfg = Config {
            metric: Metric::Squared,
            fit_strategy: FitStrategy::Gpu,
            fit_iters: 0,
            ..Config::default()
        };
        assert_eq!(
            gpu_fit_off_reason(&cfg).as_deref(),
            Some("--fit-iters 0: nothing to fit")
        );
        let cfg = Config { fit_strategy: FitStrategy::Exact, ..cfg };
        assert_eq!(gpu_fit_off_reason(&cfg), None);
    }

    /// #256: the fit stage leaves the eval window first, then prep, then
    /// search, and the phases keep their total.
    #[test]
    fn the_fit_window_is_taken_out_of_eval_first() {
        let (w, fit) = split_fit_window([5.5, 0.5, 1.0], 5.0);
        assert_eq!(fit, 5.0);
        assert_eq!(w, [0.5, 0.5, 1.0]);
        let (w, fit) = split_fit_window([5.5, 0.5, 1.0], 6.25);
        assert_eq!(fit, 6.25);
        assert_eq!(w, [0.0, 0.0, 0.75]);
        let (w, fit) = split_fit_window([1.0, 1.0, 1.0], 10.0);
        assert_eq!((w, fit), ([0.0, 0.0, 0.0], 3.0));
        assert_eq!(split_fit_window([1.0, 2.0, 3.0], f64::NAN).1, 0.0);
    }
    use crate::expr::{constant, input, node, Op};
    use crate::metrics::Metric;

    /// `y = x0` on a small grid, two inputs.
    fn sample() -> Sample {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..21 {
            let a = -1.0 + 2.0 * i as f64 / 20.0;
            x.push(vec![a, 0.5 * a + 1.0]);
            y.push(a);
        }
        Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None }
    }

    /// `n` rows of a smooth one-variable target, for the large-sample gates.
    #[cfg(feature = "cuda")]
    fn sample_rows(n: usize) -> Sample {
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let a = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
            x.push(vec![a, 0.5 * a + 1.0]);
            y.push(a);
        }
        Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None }
    }

    /// #288: the dispatch gate admits exactly the metrics with an exact
    /// order/rank scorer and names every refusal.
    #[cfg(feature = "cuda")]
    #[test]
    fn order_and_rank_metrics_pass_the_native_stat_gate() {
        use crate::metrics::Metric;
        let mut s = sample_rows(crate::fit::MEDIAN_GPU_MIN_ROWS);
        for metric in [
            Metric::Median,
            Metric::Interquartile,
            Metric::Maximum,
            Metric::RankCorrelation,
            Metric::RankCorrelationSigned,
        ] {
            let cfg = Config { metric, ..Config::default() };
            assert_eq!(
                gpu_blocker(&cfg, &s),
                None,
                "{} must be admitted",
                metric.name()
            );
        }
        // AUC is the one classification metric with a native exact scorer; the
        // midpoint rule needs a two-valued target.
        for (i, y) in s.y.iter_mut().enumerate() {
            *y = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        let cfg = Config { metric: Metric::Auc, ..Config::default() };
        assert_eq!(gpu_blocker(&cfg, &s), None);
        s.y[0] = 2.0;
        s.y[1] = -2.0;
        assert_eq!(gpu_blocker(&cfg, &s), Some("auc needs a two-valued target"));
        // A metric outside the table keeps its named refusal, never MSE.
        let cfg = Config { metric: Metric::ImplicitDerivative, ..Config::default() };
        assert_eq!(
            gpu_blocker(&cfg, &s),
            crate::metrics::score_refusal(Metric::ImplicitDerivative)
        );
        assert!(gpu_blocker(&cfg, &s).is_some());
    }

    /// #288: below the measured crossover the exact CPU statistic stays, and
    /// the reason says so; the fit-only arm may still move constants.
    #[cfg(feature = "cuda")]
    #[test]
    fn order_and_rank_scoring_refuses_below_the_row_floor() {
        use crate::metrics::Metric;
        for (metric, stat) in [
            (Metric::Median, crate::metrics::ScoreStat::Median),
            (Metric::Interquartile, crate::metrics::ScoreStat::Interquartile),
            (Metric::RankCorrelation, crate::metrics::ScoreStat::RankCorrelation),
        ] {
            let cfg = Config { metric, ..Config::default() };
            let small = sample_rows(crate::fit::MEDIAN_GPU_MIN_ROWS - 1);
            assert_eq!(gpu_blocker(&cfg, &small), Some(stat.small_sample_reason()));
        }
        // #287: maximum is an objective-kernel row of the table, with no floor.
        let cfg = Config { metric: Metric::Maximum, ..Config::default() };
        assert_eq!(gpu_blocker(&cfg, &sample_rows(64)), None);
    }

    fn pending_ind(error: f64, complexity: f64) -> Ind {
        Ind {
            // One fittable constant, so admission does not filter the fixture
            // as a no-constant tree.
            tree: node(Op::Add, vec![input(0), constant(1.0)]),
            error,
            complexity,
            descriptor: None,
            age: 0,
            inf_rows: None,
            edit: None,
            cases: None,
            book: None,
        }
    }

    /// #587: a finite error beats a non-finite one whatever the complexity.
    #[test]
    fn better_prefers_finite_over_non_finite() {
        let finite = pending_ind(5.0, 40.0);
        for bad in [f64::INFINITY, f64::NAN] {
            let simple_bad = pending_ind(bad, 1.0);
            assert!(better(&finite, &simple_bad), "finite vs {bad}");
            assert!(!better(&simple_bad, &finite), "{bad} vs finite");
        }
    }

    /// #587: two non-finite trees still compare by complexity.
    #[test]
    fn better_orders_two_non_finite_by_complexity() {
        let small = pending_ind(f64::INFINITY, 2.0);
        let large = pending_ind(f64::INFINITY, 9.0);
        assert!(better(&small, &large));
        assert!(!better(&large, &small));
        assert!(!better(&small, &small));
    }

    /// #587: finite pairs keep the relative-tolerance parsimony rule.
    #[test]
    fn better_finite_pairs_keep_the_tolerance_band() {
        assert!(better(&pending_ind(1.0, 9.0), &pending_ind(2.0, 3.0)), "clear error win");
        assert!(!better(&pending_ind(2.0, 3.0), &pending_ind(1.0, 9.0)));
        let tol = 1e-9 * (1.0 + 2.0);
        let inside = pending_ind(2.0 - 0.5 * tol, 9.0);
        assert!(better(&pending_ind(2.0, 3.0), &inside), "inside the band the smaller wins");
        assert!(!better(&inside, &pending_ind(2.0, 3.0)));
        let outside = pending_ind(2.0 - 2.0 * tol, 9.0);
        assert!(better(&outside, &pending_ind(2.0, 3.0)), "outside the band the error wins");
    }

    /// #622: the sequence of (error class bits, complexity) after a sort.
    fn error_key(inds: &[Ind]) -> Vec<(u64, u64)> {
        inds.iter()
            .map(|i| {
                let e = if i.error.is_nan() { u64::MAX } else { i.error.to_bits() };
                (e, i.complexity.to_bits())
            })
            .collect()
    }

    /// #622: a NaN error gives the same population order for every input order.
    #[test]
    fn select_population_orders_nan_independent_of_input_order() {
        let base = vec![
            pending_ind(f64::NAN, 4.0),
            pending_ind(3.0, 5.0),
            pending_ind(f64::INFINITY, 7.0),
            pending_ind(1.0, 9.0),
            pending_ind(f64::INFINITY, 2.0),
            pending_ind(-f64::NAN, 3.0),
            pending_ind(2.0, 3.0),
        ];
        let mut reference: Option<Vec<(u64, u64)>> = None;
        for shift in 0..base.len() {
            for reversed in [false, true] {
                let mut v = base.clone();
                v.rotate_left(shift);
                if reversed {
                    v.reverse();
                }
                select_population(&mut v, 7);
                let key = error_key(&v);
                match &reference {
                    None => reference = Some(key),
                    Some(r) => assert_eq!(&key, r, "shift {shift} reversed {reversed}"),
                }
            }
        }
        let errors: Vec<f64> = {
            let mut v = base.clone();
            select_population(&mut v, 7);
            v.iter().map(|i| i.error).collect()
        };
        assert_eq!(&errors[..3], &[1.0, 2.0, 3.0]);
        assert_eq!(&errors[3..5], &[f64::INFINITY, f64::INFINITY]);
        assert!(errors[5].is_nan() && errors[6].is_nan());
    }


    /// #587: simple non-finite trees no longer win tournaments against complex
    /// finite ones.
    #[test]
    fn tournament_non_finite_winners_need_an_all_non_finite_draw() {
        let island: Vec<Ind> = (0..64)
            .map(|i| {
                if i % 2 == 0 {
                    pending_ind(f64::INFINITY, 1.0)
                } else {
                    pending_ind(1.0 + i as f64, 30.0)
                }
            })
            .collect();
        let mut rng = Mt::new(7);
        let wins = (0..2000)
            .filter(|_| !island[tournament(&island, &mut rng, 3)].error.is_finite())
            .count();
        // A non-finite winner needs all 3 draws non-finite: about 1 in 8. The old
        // comparator let any non-finite draw win.
        assert!(wins < 2000 / 5, "non-finite winners: {wins} of 2000");
    }

    /// #169: the admission fraction is a pure function of the population size
    /// and the training row count, and widens to every candidate at large `N`.
    #[test]
    fn admission_count_is_the_documented_fraction() {
        assert_eq!(admission_count(1, false), 1);
        assert_eq!(admission_count(24, false), 24, "small islands admit everyone");
        assert_eq!(admission_count(64, false), 32, "max(32, pop/4)");
        assert_eq!(admission_count(100, false), 32);
        assert_eq!(admission_count(128, false), 32);
        assert_eq!(admission_count(256, false), 64);
        // 154k, the pinned fit-heavy cell: the documented fraction is unchanged.
        assert_eq!(admission_count(256, false), 64);
        // The 3.9M hourly cell: every candidate with constants is admitted.
        assert_eq!(admission_count(128, true), 128);
        assert_eq!(admission_count(256, true), 256);
        assert_eq!(admission_count(1, true), 1);
    }

    /// #223: a resolved `All` admission fits every candidate with constants at
    /// any row count; the default and an explicit `gpu` arm stay screened.
    #[test]
    fn admit_all_admits_every_candidate_with_constants() {
        let screened = Config { metric: Metric::Squared, ..Config::default() };
        let all = Config { fit_admission: crate::fit::FitAdmission::All, ..screened.clone() };
        for rows in [10, 1_500, 115_500, WIDE_ADMISSION_ROWS - 1] {
            assert!(!admits_all(&screened, rows), "{rows}");
            assert!(admits_all(&all, rows), "{rows}");
        }
        assert!(admits_all(&screened, WIDE_ADMISSION_ROWS));
        assert_eq!(admission_count(256, admits_all(&screened, 1_500)), 64);
        assert_eq!(admission_count(256, admits_all(&all, 1_500)), 256);
    }

    /// #223: with the CPU evaluator the resolver keeps the CPU arm the request
    /// names and labels why.
    #[test]
    fn resolver_keeps_the_cpu_arm_without_a_device() {
        use crate::fit::{FitRequest, FitStrategy};
        let sample = Sample::new(vec![vec![1.0], vec![2.0]], vec![1.0, 2.0]);
        let cpu = Config { metric: Metric::Squared, gpu: false, ..Config::default() };
        let r = resolve_fit_strategy(&cpu, &sample, FitRequest::Unset);
        assert_eq!((r.strategy, r.reason.as_str()), (FitStrategy::Exact, "--cpu/--no-gpu"));
        let r = resolve_fit_strategy(&cpu, &sample, FitRequest::Auto);
        assert_eq!((r.strategy, r.reason.as_str()), (FitStrategy::Auto, "--cpu/--no-gpu"));
        let abs = Config { metric: Metric::Absolute, ..cpu.clone() };
        let r = resolve_fit_strategy(&abs, &sample, FitRequest::Unset);
        assert_eq!(r.reason, "metric_not_least_squares");
        let nofit = Config { fit_iters: 0, ..cpu };
        let r = resolve_fit_strategy(&nofit, &sample, FitRequest::Unset);
        assert_eq!(r.reason, "no_fit");
    }

    /// #169: promotion is deterministic, per island, and ranks on the same
    /// (error, complexity, index) key the selector uses. Non-promoted
    /// offspring keep their screening score because they are not returned.
    #[test]
    fn promotion_is_deterministic_and_selects_the_screened_best() {
        let n = 128;
        let mut islands = vec![Vec::new(), Vec::new()];
        for (i, pop) in islands.iter_mut().enumerate() {
            for j in 0..n {
                // A mix of pending (one of every 17) and already-scored
                // individuals. The finite, non-pending ones must never enter
                // the promotion set.
                let error = if j % 17 == 0 {
                    1e9 + j as f64
                } else {
                    (((j * 37 + i * 11) % n) as f64) + 0.5
                };
                pop.push(pending_ind(error, (j % 5) as f64));
            }
        }
        let pending: Vec<(usize, usize)> = (0..2)
            .flat_map(|i| (0..n).filter(|j| j % 17 != 0).map(move |j| (i, j)))
            .collect();
        let a = select_promoted(&islands, &pending, false);
        let b = select_promoted(&islands, &pending, false);
        assert_eq!(a, b, "the same screen must yield the same admission set");
        assert_eq!(a.len(), 64, "32 per island");

        for i in 0..2 {
            let mut expected: Vec<usize> = pending
                .iter()
                .filter(|(island, _)| *island == i)
                .map(|&(_, j)| j)
                .collect();
            expected.sort_by(|&x, &y| {
                islands[i][x]
                    .error
                    .partial_cmp(&islands[i][y].error)
                    .unwrap()
                    .then(
                        islands[i][x]
                            .complexity
                            .partial_cmp(&islands[i][y].complexity)
                            .unwrap(),
                    )
                    .then(x.cmp(&y))
            });
            let got: Vec<usize> = a
                .iter()
                .filter(|(island, _)| *island == i)
                .map(|&(_, j)| j)
                .collect();
            let mut expected_top = expected[..32].to_vec();
            expected_top.sort_unstable();
            assert_eq!(got, expected_top, "island {}", i);
        }
    }

    /// #169: equal screening errors break on complexity and then on the fixed
    /// population index, so a shuffled completion order cannot change admission.
    #[test]
    fn promotion_breaks_ties_by_complexity_then_index() {
        let mut islands = vec![Vec::new()];
        for j in 0..64 {
            islands[0].push(pending_ind(f64::NAN, if j < 40 { 2.0 } else { 1.0 }));
        }
        // Screen every candidate to the same error.
        for ind in islands[0].iter_mut() {
            ind.error = 5.0;
        }
        let pending: Vec<(usize, usize)> = (0..64).map(|j| (0, j)).collect();
        let got = select_promoted(&islands, &pending, false);
        let mut wanted: Vec<(usize, usize)> = (0..8).map(|j| (0, j)).collect();
        wanted.extend((40..64).map(|j| (0, j)));
        assert_eq!(got, wanted, "lower complexity wins an error tie");
    }

    /// #169: a tree with no constants is never admitted: there is nothing to
    /// fit, so it keeps its screening score and does not consume a slot.
    #[test]
    fn promotion_skips_trees_with_no_constants() {
        let mut islands = vec![Vec::new()];
        for j in 0..64 {
            let mut ind = pending_ind(1.0 + j as f64, 1.0);
            if j % 2 == 0 {
                ind.tree = input(0); // no constants
            }
            islands[0].push(ind);
        }
        let pending: Vec<(usize, usize)> = (0..64).map(|j| (0, j)).collect();
        let got = select_promoted(&islands, &pending, false);
        assert_eq!(got.len(), 32);
        assert!(
            got.iter().all(|&(_, j)| j % 2 == 1),
            "only trees with constants may be admitted: {:?}",
            got
        );
    }

    /// #169: at and above `WIDE_ADMISSION_ROWS` the seed-constant ranking must
    /// not leave a fittable offspring unfitted. Every candidate with constants
    /// is promoted, regardless of its screened error, while a tree with no
    /// constants is still skipped (there is nothing for the LM to fit).
    #[test]
    fn large_cells_admit_every_candidate_with_constants() {
        let mut islands = vec![Vec::new()];
        for j in 0..128 {
            let mut ind = pending_ind(1.0 + j as f64, 1.0);
            if j % 16 == 0 {
                ind.tree = input(0); // no constants
            }
            islands[0].push(ind);
        }
        let pending: Vec<(usize, usize)> = (0..128).map(|j| (0, j)).collect();
        let got = select_promoted(&islands, &pending, wide_admission(Metric::Squared, WIDE_ADMISSION_ROWS));
        let wanted: Vec<(usize, usize)> = (0..128).filter(|j| j % 16 != 0).map(|j| (0, j)).collect();
        assert_eq!(
            got, wanted,
            "every fittable candidate must be admitted at large N"
        );
        // Just below the threshold the old fraction still applies.
        let narrow = select_promoted(&islands, &pending, wide_admission(Metric::Squared, WIDE_ADMISSION_ROWS - 1));
        assert_eq!(
            narrow.len(),
            32,
            "below the threshold the pop/4 floor is unchanged"
        );
    }

    /// #393: the deferred path simplifies and recomputes complexity after a fit
    /// write-back, exactly as the CPU path does.
    #[test]
    fn refresh_after_fit_matches_the_cpu_write_back() {
        let cfg = Config::default();
        let tree = node(
            Op::Add,
            vec![
                constant(0.0),
                node(Op::Mul, vec![constant(1.0), node(Op::Sin, vec![input(0)])]),
            ],
        );
        let before = cfg.complexity_model.complexity(&tree);
        let mut ind = Ind {
            tree: tree.clone(),
            error: f64::NAN,
            complexity: before,
            descriptor: None,
            age: 0,
            inf_rows: None,
            edit: None,
            cases: None,
            book: None,
        };
        refresh_after_fit(&mut ind, &cfg);
        let want = expr::simplify(&tree);
        assert_eq!(expr::structural_hash(&ind.tree), expr::structural_hash(&want));
        assert_eq!(ind.complexity, cfg.complexity_model.complexity(&want));
        assert!(ind.complexity < before, "dead 0+ and 1* nodes carry no complexity");
    }

    /// `--fit-strategy gpu --metric signed` is accepted and defers the fit: the
    /// kernel is the squared warm start of the CPU arm.
    #[test]
    fn signed_defers_to_the_device_as_a_squared_warm_start() {
        assert!(crate::fit::gpu_fit_metric_error(Metric::Signed).is_none());
        assert_eq!(
            crate::fit::fit_loss(Metric::Signed),
            Some(crate::fit::DeviceLoss::Squared)
        );
        let cfg = Config {
            fit_strategy: crate::fit::FitStrategy::Gpu,
            fit_iters: 8,
            metric: Metric::Signed,
            ..Default::default()
        };
        assert!(defers_fit_to_gpu(&cfg, true));
        assert!(!defers_fit_to_gpu(&Config { fit_iters: 0, ..cfg }, true));
    }

    /// #393: the metrics whose proposals need the exact gate defer without the
    /// ungated pipeline write-back, and are fitted for every candidate.
    #[test]
    fn gated_arms_defer_and_stay_out_of_the_pipeline() {
        for metric in [
            Metric::Correlation,
            Metric::CorrelationSigned,
            Metric::Signed,
            Metric::LogLoss,
        ] {
            assert!(crate::fit::device_fit_is_gated(metric), "{metric:?}");
            let cfg = Config {
                fit_strategy: crate::fit::FitStrategy::Gpu,
                fit_iters: 8,
                metric,
                pipeline_depth: 2,
                ..Default::default()
            };
            assert!(!pipeline_fit_safe(&cfg, WIDE_ADMISSION_ROWS, false), "{metric:?}");
        }
        for metric in [Metric::Squared, Metric::LogSquashed, Metric::Absolute] {
            assert!(!crate::fit::device_fit_is_gated(metric), "{metric:?}");
        }
    }

    /// #393: the gated arms fit every candidate with constants at any row count,
    /// like the CPU arm; squared keeps `max(32, pop/4)` below the threshold.
    #[test]
    fn gated_arms_admit_every_candidate_with_constants() {
        let mut islands = vec![Vec::new()];
        for j in 0..128 {
            let mut ind = pending_ind(1.0 + j as f64, 1.0);
            if j % 16 == 0 {
                ind.tree = input(0);
            }
            islands[0].push(ind);
        }
        let pending: Vec<(usize, usize)> = (0..128).map(|j| (0, j)).collect();
        let wanted: Vec<(usize, usize)> =
            (0..128).filter(|j| j % 16 != 0).map(|j| (0, j)).collect();
        let rows = WIDE_ADMISSION_ROWS - 1;
        for metric in [Metric::Correlation, Metric::CorrelationSigned, Metric::Signed] {
            assert!(crate::fit::admits_every_candidate(metric));
            let got = select_promoted(&islands, &pending, wide_admission(metric, rows));
            assert_eq!(got, wanted, "{metric:?}");
        }
        let squared = select_promoted(&islands, &pending, wide_admission(Metric::Squared, rows));
        assert_eq!(squared.len(), 32);
        assert!(!crate::fit::admits_every_candidate(Metric::LogLoss));
    }

    /// #265: a forced fallback refit that lowers the exact error counts as
    /// improved; one that starts at the optimum does not.
    #[test]
    fn fallback_refit_counts_only_a_lowered_error() {
        let s = sample();
        let line = |a: f64| node(Op::Mul, vec![constant(a), input(0)]);
        let mut bad = line(0.25);
        assert!(refit_lowers_error(&mut bad, &s.x, &s.y, &s.w, 8, Metric::Squared, false));
        let mut exact = line(1.0);
        assert!(!refit_lowers_error(&mut exact, &s.x, &s.y, &s.w, 8, Metric::Squared, false));
    }

    /// #988: the start objective is finite exactly when the scorer would give a
    /// finite number at the current constants.
    #[test]
    fn exact_start_finite_follows_the_objective() {
        let s = sample();
        let dead = node(Op::Mul, vec![node(Op::Ln, vec![constant(-1.0)]), input(0)]);
        let fractional = node(Op::Pow, vec![constant(-0.5), input(0)]);
        let overflow_in_f32 = node(Op::Cosh, vec![node(Op::Mul, vec![constant(100.0), input(0)])]);
        let ok = node(Op::Mul, vec![constant(0.25), input(0)]);
        for (tree, finite) in [(&dead, false), (&fractional, false), (&overflow_in_f32, true), (&ok, true)] {
            assert_eq!(exact_start_finite(tree, &s.x, &s.y, &s.w, Metric::Squared), finite, "{tree:?}");
            let scored = exact_error(tree, &s.x, &s.y, &s.w, Metric::Squared).is_finite();
            assert_eq!(scored, finite, "{tree:?}");
        }
        let positive = node(Op::Ln, vec![input(0)]);
        let mut w: Vec<f64> = s.x.iter().map(|r| if r[0] > 0.0 { 1.0 } else { 0.0 }).collect();
        assert!(exact_start_finite(&positive, &s.x, &s.y, &w, Metric::Squared));
        w[0] = 1.0;
        assert!(!exact_start_finite(&positive, &s.x, &s.y, &w, Metric::Squared));
        assert!(!exact_start_finite(&positive, &s.x, &s.y, &[], Metric::Squared));
    }

    fn threshold_fixture() -> (Vec<Vec<f64>>, Vec<f64>, Node) {
        let x: Vec<Vec<f64>> = (0..200).map(|i| vec![(i as f64 + 0.37) / 200.0]).collect();
        let y: Vec<f64> = x.iter().map(|r| if r[0] > 0.3137 { 1.0 } else { 0.0 }).collect();
        let tree = node(
            Op::If,
            vec![node(Op::Sub, vec![input(0), constant(0.5)]), constant(1.0), constant(0.0)],
        );
        (x, y, tree)
    }

    fn threshold_value(t: &Node) -> f64 {
        t.kids[0].kids[1].val
    }

    /// #1024: the fallback refit runs the threshold step when it is asked to, with no
    /// thread-local scope.
    #[test]
    fn fallback_refit_fits_thresholds_when_asked() {
        let (x, y, tree) = threshold_fixture();
        let (mut off, mut on) = (tree.clone(), tree);
        refit_lowers_error(&mut off, &x, &y, &[], 8, Metric::Squared, false);
        assert_eq!(threshold_value(&off), 0.5);
        assert!(refit_lowers_error(&mut on, &x, &y, &[], 8, Metric::Squared, true));
        let c = threshold_value(&on);
        assert!(c > 0.3137 - 0.005 && c < 0.3137 + 0.005, "threshold {c}");
        assert!(exact_error(&on, &x, &y, &[], Metric::Squared) < 1e-18);
    }

    /// #1024: every job of a multi-worker fallback pool fits its threshold; a job
    /// without the flag keeps it. Runs on the host only.
    #[test]
    fn fallback_pool_fits_thresholds_on_every_worker() {
        let (x, y, tree) = threshold_fixture();
        let mut jobs: Vec<FallbackFitJob> = (0..5)
            .map(|k| FallbackFitJob::new(0, k, tree.clone()).with_thresholds(k != 4))
            .collect();
        let used = fit_fallback_jobs(&mut jobs, &x, &y, &[], 8, Metric::Squared, 3);
        assert!(used > 1, "the batch used {used} workers");
        for job in &jobs[..4] {
            let c = threshold_value(&job.tree);
            assert!(c > 0.3137 - 0.005 && c < 0.3137 + 0.005, "threshold {c}");
            assert!(job.improved);
        }
        assert_eq!(threshold_value(&jobs[4].tree), 0.5);
    }

    /// #988: only a `NonFiniteStart` job with a non-finite start skips its refit,
    /// and a skipped job keeps its tree.
    #[test]
    fn only_dead_non_finite_start_jobs_skip_the_refit() {
        let s = sample();
        let dead = node(Op::Add, vec![node(Op::Mul, vec![constant(0.5), input(0)]), node(Op::Ln, vec![constant(-1.0)])]);
        let live = node(Op::Mul, vec![constant(0.25), input(0)]);
        let run = |tree: &Node, cause: Option<FitFallbackCause>, device: Option<Node>| {
            let mut job = FallbackFitJob::new(0, 0, tree.clone()).with_device(device);
            job.cause = cause;
            run_fallback_fit(&mut job, &s.x, &s.y, &s.w, 8, Metric::Squared);
            job
        };
        let skipped = run(&dead, Some(FitFallbackCause::NonFiniteStart), None);
        assert!(skipped.skipped && !skipped.improved);
        assert_eq!(format!("{:?}", skipped.tree), format!("{dead:?}"));
        assert!(!run(&dead, Some(FitFallbackCause::Unconverged), None).skipped);
        assert!(!run(&dead, None, None).skipped);
        let fitted = run(&live, Some(FitFallbackCause::NonFiniteStart), None);
        assert!(!fitted.skipped && fitted.improved);
        let finite_device = node(Op::Mul, vec![constant(0.9), input(0)]);
        let beaten = run(&dead, Some(FitFallbackCause::NonFiniteStart), Some(finite_device));
        assert!(!beaten.skipped);
    }

    /// #265: improvements are tallied under the cause that sent the candidate
    /// to the CPU arm, and a non-improving fallback adds nothing.
    #[test]
    fn improved_fallbacks_are_counted_per_cause() {
        let s = sample();
        let mut map = BTreeMap::new();
        let runs = [
            (FitFallbackCause::IllConditioned, 0.25),
            (FitFallbackCause::IllConditioned, 1.0),
            (FitFallbackCause::NonFinite, 0.5),
            (FitFallbackCause::IllConditioned, -2.0),
        ];
        for (cause, start) in runs {
            let mut t = node(Op::Mul, vec![constant(start), input(0)]);
            if refit_lowers_error(&mut t, &s.x, &s.y, &s.w, 8, Metric::Squared, false) {
                count_improved(&mut map, cause);
            }
        }
        assert_eq!(map.get("ill_conditioned"), Some(&2));
        assert_eq!(map.get("non_finite"), Some(&1));
        assert_eq!(map.values().sum::<usize>(), 3);
    }

    /// #1042: a routed tail fit whose device constants have the lower exact
    /// error keeps them and counts once under its cause; one whose CPU refit
    /// wins counts nothing. `improved` compares the CPU fit with the start in
    /// both, exactly as in the same job without device constants.
    #[test]
    fn routed_tail_fit_counts_a_kept_device_answer() {
        let s = sample();
        let line = |a: f64| node(Op::Mul, vec![constant(a), input(0)]);
        let run = |iters: usize, device: Option<Node>| {
            let mut job = FallbackFitJob::new(0, 0, line(0.25))
                .with_cause(FitFallbackCause::Unconverged)
                .with_device(device);
            run_fallback_fit(&mut job, &s.x, &s.y, &s.w, iters, Metric::Squared);
            job
        };
        // `iters = 0` leaves the CPU answer at the start; the device holds the
        // exact constant (`y = x0` on these rows), so it wins.
        let kept = run(0, Some(line(1.0)));
        let alone = run(0, None);
        assert_eq!(exact_error(&kept.tree, &s.x, &s.y, &s.w, Metric::Squared), 0.0);
        assert!(kept.device_kept && !alone.device_kept);
        assert_eq!(kept.improved, alone.improved, "improved compares the CPU fit with the start");
        // A refit that lowers the error beats a device answer above the start.
        let lost = run(8, Some(line(0.0)));
        let alone = run(8, None);
        assert!(!lost.device_kept);
        assert!(lost.improved && alone.improved);
        let mut counter = BTreeMap::new();
        for job in [&kept, &lost] {
            if job.device_kept {
                count_improved(&mut counter, job.cause.expect("a routed cause"));
            }
        }
        assert_eq!(counter.get("unconverged"), Some(&1));
        assert_eq!(counter.values().sum::<usize>(), 1);
    }

    /// #1042: `0` means `4 * fit_iters`, the budget is never below `fit_iters`,
    /// and the two spellings of the default are the same search setting.
    #[test]
    fn fit_max_iters_resolves_to_four_times_fit_iters() {
        assert_eq!(fit_max_iters_budget(3, 0), 12);
        assert_eq!(fit_max_iters_budget(8, 0), 32);
        assert_eq!(fit_max_iters_budget(8, 20), 20);
        assert_eq!(fit_max_iters_budget(8, 5), 8);
        assert_eq!(fit_max_iters_budget(0, 0), 0);
        let base = Config { fit_iters: 3, ..Config::default() };
        assert_eq!(base.fit_max_iters, 0);
        assert_eq!(base.fit_max_iters_effective(), 12);
        let spelled = Config { fit_max_iters: 12, ..base.clone() };
        assert!(base.search_setting_differences(&spelled).is_empty());
        let other = Config { fit_max_iters: 13, ..base.clone() };
        assert_eq!(base.search_setting_differences(&other), vec!["fit_max_iters"]);
    }

    /// #968: a routed tail fit's cause is a function of the kernel status
    /// alone, so keeping the better answer cannot change a count.
    #[test]
    fn routed_tail_causes_follow_the_kernel_status() {
        for status in -1..=10 {
            let expected = match status {
                4 => Some("rank_deficient"),
                5 => Some("recovered_iterate"),
                7 => Some("non_finite_start"),
                9 => Some("unconverged"),
                _ => None,
            };
            assert_eq!(tail_status_cause(status).map(|c| c.label()), expected, "status {status}");
        }
    }

    /// #169: every CPU fallback cause has a stable label, and both the plan
    /// rejection and the kernel status map into the documented set.
    #[test]
    fn fallback_causes_are_labelled_and_classified() {
        use crate::fit::GpuFitReject;
        let labels: Vec<&str> = FitFallbackCause::ALL.iter().map(|c| c.label()).collect();
        assert_eq!(
            labels,
            vec![
                "unsupported_plan",
                "too_few_rows",
                "too_many_constants",
                "metric_not_native",
                "ill_conditioned",
                "non_finite",
                "launch",
                "rank_declined",
                "median_declined",
                "interquartile_declined",
                "single_class",
                "log_loss_worse",
                "maximum_declined",
                "dispatch_cost",
                "worse",
                "not_identifiable",
                "affine_closed_form",
                "rank_deficient",
                "recovered_iterate",
                "non_finite_start",
                "unconverged",
                "threshold_constant",
            ]
        );
        assert_eq!(
            plan_fallback_cause(GpuFitReject::TooManyConstants),
            FitFallbackCause::TooManyConstants
        );
        assert_eq!(
            plan_fallback_cause(GpuFitReject::ThresholdConstant),
            FitFallbackCause::ThresholdConstant
        );
        for reason in [
            GpuFitReject::TooManyNodes,
            GpuFitReject::NoConstants,
            GpuFitReject::SharedConstants,
            GpuFitReject::UnsupportedOp,
        ] {
            assert_eq!(
                plan_fallback_cause(reason),
                FitFallbackCause::UnsupportedPlan,
                "{}",
                reason.label()
            );
        }
        assert_eq!(
            status_fallback_cause(1),
            FitFallbackCause::IllConditioned
        );
        assert_eq!(status_fallback_cause(2), FitFallbackCause::NonFinite);
        assert_eq!(
            status_fallback_cause(3),
            FitFallbackCause::RankDeclined
        );
        assert_eq!(
            status_fallback_cause(0),
            FitFallbackCause::UnsupportedPlan
        );
        // #226/#232: each order-statistic arm's declined polish has its own
        // label and never borrows the rank or the other statistic's one.
        let median = crate::fit::OrderStat::Median;
        let iqr = crate::fit::OrderStat::Interquartile;
        assert_eq!(
            order_stat_status_fallback_cause(3, median),
            FitFallbackCause::MedianDeclined
        );
        assert_eq!(
            order_stat_status_fallback_cause(3, median).label(),
            "median_declined"
        );
        assert_eq!(
            order_stat_status_fallback_cause(3, iqr),
            FitFallbackCause::InterquartileDeclined
        );
        assert_eq!(
            order_stat_status_fallback_cause(3, iqr).label(),
            "interquartile_declined"
        );
        assert_ne!(
            order_stat_status_fallback_cause(3, iqr),
            order_stat_status_fallback_cause(3, median),
            "the two declined causes must stay distinguishable"
        );
        assert_eq!(
            order_stat_status_fallback_cause(1, iqr),
            FitFallbackCause::IllConditioned
        );
        assert_eq!(
            order_stat_status_fallback_cause(2, iqr),
            FitFallbackCause::NonFinite
        );
        assert_eq!(
            order_stat_status_fallback_cause(1, median),
            FitFallbackCause::IllConditioned
        );
        assert_eq!(
            order_stat_status_fallback_cause(2, median),
            FitFallbackCause::NonFinite
        );
        // #227: the maximum arm's declined polish has its own label too.
        assert_eq!(
            maximum_status_fallback_cause(3),
            FitFallbackCause::MaximumDeclined
        );
        assert_eq!(
            maximum_status_fallback_cause(3).label(),
            "maximum_declined"
        );
        assert_eq!(
            maximum_status_fallback_cause(1),
            FitFallbackCause::IllConditioned
        );
        assert_eq!(
            maximum_status_fallback_cause(2),
            FitFallbackCause::NonFinite
        );
    }

    /// #286: the overlap queue may carry the GPU fit arm only where serial
    /// admission already promotes every candidate with constants. Below that
    /// row floor, and for the metric-specific gated arms, the serial batch is
    /// the only trajectory-preserving schedule.
    #[test]
    fn pipeline_fit_only_where_admission_is_unconditional() {
        let cfg = Config {
            fit_strategy: crate::fit::FitStrategy::Gpu,
            fit_iters: 8,
            metric: Metric::Squared,
            pipeline_depth: 2,
            ..Default::default()
        };
        assert!(!pipeline_fit_safe(&cfg, WIDE_ADMISSION_ROWS - 1, false));
        assert!(pipeline_fit_safe(&cfg, WIDE_ADMISSION_ROWS, false));
        assert!(!pipeline_fit_safe(&cfg, WIDE_ADMISSION_ROWS, true));
        assert!(!pipeline_fit_safe(&Config { pipeline_depth: 0, ..cfg.clone() }, WIDE_ADMISSION_ROWS, false));
        assert!(!pipeline_fit_safe(
            &Config { metric: Metric::LogLoss, ..cfg.clone() },
            WIDE_ADMISSION_ROWS,
            false
        ));
        assert!(!pipeline_fit_safe(
            &Config { metric: Metric::RankCorrelation, ..cfg },
            WIDE_ADMISSION_ROWS,
            false
        ));
    }

    /// #286: statuses 4–8 are labels on a finite answer, never CPU fallbacks.
    #[test]
    fn finite_fit_statuses_are_labels_not_fallbacks() {
        for status in [4, 5, 6, 7, 8] {
            assert!(crate::fit::fit_status_usable(status));
            assert!(gpu_status_label(status).is_some(), "status {status}");
        }
        assert!(crate::fit::fit_status_usable(0));
        assert!(gpu_status_label(0).is_none());
        assert!(!crate::fit::fit_status_usable(1));
        assert!(!crate::fit::fit_status_usable(2));
        assert_eq!(gpu_status_label(4), Some("rank_deficient"));
        assert_eq!(gpu_status_label(5), Some("recovered"));
        assert_eq!(gpu_status_label(6), Some("no_improvement"));
        assert_eq!(gpu_status_label(7), Some("start_unusable"));
    }

    /// #236/#508: the device slope scorer differences row r against row r - 1
    /// under a per-row pair mask, so a pair list of any other shape keeps the
    /// CPU with a named reason.
    #[cfg(feature = "cuda")]
    #[test]
    fn slope_device_admits_only_consecutive_pairs() {
        let mut s = sample();
        let n = s.len();
        let cfg = Config { metric: Metric::Slope, ..Config::default() };
        assert_eq!(gpu_blocker(&cfg, &s), None, "no pair list is the consecutive set");
        s.pairs = Some(crate::fit::consecutive_pairs(n));
        assert_eq!(gpu_blocker(&cfg, &s), None);
        let reason = Some("slope pairs are not the consecutive rows of the training sample");
        let mut boundary = crate::fit::consecutive_pairs(n);
        boundary.remove(9);
        s.pairs = Some(boundary);
        assert_eq!(gpu_blocker(&cfg, &s), None, "#508: a group boundary is a masked pair");
        let mask = slope_pair_mask(&s).expect("a masked pair list");
        assert_eq!(mask.pairs, n - 2);
        assert_eq!(mask.bits[0] & (1 << 10), 0, "row 10 has no pair");
        assert_eq!(mask.bits[0] & (1 << 9), 1 << 9);
        assert_eq!(mask.bits[0] & 1, 0, "row 0 never pairs");
        let mut shuffled = crate::fit::consecutive_pairs(n);
        shuffled[3] = [2, 5];
        s.pairs = Some(shuffled);
        assert_eq!(gpu_blocker(&cfg, &s), reason, "a non-adjacent pair");
        let mut doubled = crate::fit::consecutive_pairs(n);
        doubled[4] = doubled[5];
        s.pairs = Some(doubled);
        assert_eq!(gpu_blocker(&cfg, &s), reason, "a repeated pair");
        let mut reversed = crate::fit::consecutive_pairs(n);
        reversed[0] = [1, 0];
        s.pairs = Some(reversed);
        assert_eq!(gpu_blocker(&cfg, &s), reason, "a backward pair");
        s.pairs = Some(crate::fit::consecutive_pairs(n));
        let subsample = Config {
            fit_rows: 10,
            fit_strategy: crate::fit::FitStrategy::Gpu,
            fit_iters: 4,
            ..cfg.clone()
        };
        assert_eq!(
            gpu_blocker(&subsample, &s),
            Some("slope pairs are not the consecutive rows of a --fit-rows/--fit-samples subsample")
        );
        s.w = vec![1.0; n];
        assert!(gpu_blocker(&cfg, &s).is_some(), "slope has no weighted form");
    }

    /// #229: a metric without a native device objective is labelled
    /// `metric_not_native`, and the gate keeps such a run off the fit path in
    /// the first place. `log_squashed` passes because the kernel fits it.
    #[test]
    fn the_fit_gate_admits_only_native_device_objectives() {
        assert!(FitFallbackCause::ALL.contains(&FitFallbackCause::MetricNotNative));
        assert_eq!(FitFallbackCause::MetricNotNative.label(), "metric_not_native");
        let gpu_fit = Config {
            fit_strategy: crate::fit::FitStrategy::Gpu,
            fit_iters: 8,
            metric: Metric::LogSquashed,
            ..Default::default()
        };
        assert!(defers_fit_to_gpu(&gpu_fit, true), "log_squashed is native");
        let absolute = Config {
            metric: Metric::Absolute,
            ..gpu_fit.clone()
        };
        assert!(defers_fit_to_gpu(&absolute, true), "#222: absolute is native");
        for metric in [Metric::Squared, Metric::Aic, Metric::Aicc, Metric::Bic] {
            let cfg = Config {
                metric,
                ..gpu_fit.clone()
            };
            assert!(defers_fit_to_gpu(&cfg, true), "{metric:?} fits by least squares");
        }
        // #236: slope fits on the device from the squared warm start.
        let slope = Config {
            metric: Metric::Slope,
            ..gpu_fit.clone()
        };
        assert!(defers_fit_to_gpu(&slope, true), "#236: slope is native");
        // #430: the correlation family defers its fit to the device.
        let correlation = Config {
            metric: Metric::Correlation,
            ..gpu_fit.clone()
        };
        assert!(defers_fit_to_gpu(&correlation, true), "#430: correlation is native");
        let implicit = Config {
            metric: Metric::ImplicitDerivative,
            ..gpu_fit.clone()
        };
        assert!(
            !defers_fit_to_gpu(&implicit, true),
            "implicit has no native device loss"
        );
        // #226: the median arm has its own exact device polish, so the fit is
        // deferred exactly like the rank family's.
        let median = Config {
            metric: Metric::Median,
            ..gpu_fit.clone()
        };
        assert!(defers_fit_to_gpu(&median, true), "median has an exact device polish");
        // #227: the maximum arm has its own exact device polish.
        let maximum = Config {
            metric: Metric::Maximum,
            ..gpu_fit.clone()
        };
        assert!(
            defers_fit_to_gpu(&maximum, true),
            "maximum has an exact device polish"
        );
        // `--no-fit` never reaches the kernel, whatever the metric.
        let no_fit = Config {
            fit_iters: 0,
            ..gpu_fit.clone()
        };
        assert!(!defers_fit_to_gpu(&no_fit, true));
        assert!(!defers_fit_to_gpu(&no_fit, false));
    }

    /// #169: the kernel's constant cap is 20, so the `too_many_constants`
    /// boundary is `p = 21`. Nothing else is labelled with that cause: `p <= 20`
    /// must be offered to the kernel instead of silently falling back.
    #[test]
    fn the_gpu_fit_constant_cap_is_twenty_at_the_search_boundary() {
        fn many_constants(p: usize) -> crate::expr::Node {
            let mut t = node(Op::Mul, vec![constant(0.1), input(0)]);
            for k in 1..p {
                t = node(
                    Op::Add,
                    vec![
                        t,
                        node(Op::Mul, vec![constant(0.1 + 0.01 * k as f64), input(k)]),
                    ],
                );
            }
            t
        }
        assert_eq!(crate::fit::GPU_FIT_MAX_CONSTANTS, 20);
        for p in 17..=20usize {
            assert!(
                crate::fit::gpu_fit_plan_reason(&many_constants(p), false).is_ok(),
                "p={} must be fitted on the device, not silently fallen back",
                p
            );
        }
        for p in 21..=22usize {
            let reason = match crate::fit::gpu_fit_plan_reason(&many_constants(p), false) {
                Err(reason) => reason,
                Ok(_) => panic!("p={} has no kernel instantiation", p),
            };
            assert_eq!(plan_fallback_cause(reason), FitFallbackCause::TooManyConstants);
        }
    }

    /// #141: the library default follows the build: a CUDA binary prefers the
    /// GPU, every other build is CPU. Selection still depends on the probe.
    #[test]
    fn gpu_default_follows_the_cuda_feature() {
        assert_eq!(Config::default().gpu, cfg!(feature = "cuda"));
    }

    /// #141: a CPU outcome reports the reason and never a stale device. The
    /// CPU is forced here so this test is deterministic on a GPU machine.
    #[test]
    fn cpu_outcome_reports_backend_and_reason() {
        let s = sample();
        let mut cfg = Config::default();
        cfg.gpu = false;
        cfg.generations = 2;
        cfg.pop = 12;
        cfg.patience = 0;
        let out = run(&cfg, &s, &s);
        assert_eq!(out.backend, crate::backend::Kind::Cpu);
        assert!(out.device.is_none());
    }

    /// #133: the full training view is built once for the run and reused by
    /// generation 0 and every generation that draws no predictor subset. The
    /// pooled test view is built once at the end.
    #[test]
    fn the_full_train_view_is_transposed_once_per_run() {
        let s = sample();
        let mut cfg = Config::default();
        cfg.generations = 4;
        cfg.pop = 8;
        cfg.fit_iters = 0;
        cfg.islands = 1;
        cfg.predictor_samples = None;
        assert!(cfg.simd);
        reset_transpose_count();
        let _ = run(&cfg, &s, &s);
        assert_eq!(
            transpose_count(),
            2,
            "expected one full-train and one test transpose, got {}",
            transpose_count()
        );
    }

    /// #475: scoring many candidates on one thread reuses one prediction
    /// buffer instead of allocating a vector per candidate.
    #[test]
    fn scoring_candidates_reuses_one_prediction_buffer() {
        let s = sample();
        let mut cfg = Config::default();
        cfg.simd = true;
        let view = EvalSample::new(&s, &cfg);
        let trees = [
            node(Op::Add, vec![input(0), constant(1.0)]),
            node(Op::Mul, vec![input(0), input(0)]),
            input(0),
            constant(2.0),
        ];
        let expected: Vec<u64> = trees
            .iter()
            .map(|t| eval_error_on(t, &view, Metric::Squared).to_bits())
            .collect();
        PRED_ALLOCS.with(|n| n.set(0));
        for _ in 0..25 {
            for (t, want) in trees.iter().zip(&expected) {
                assert_eq!(eval_error_on(t, &view, Metric::Squared).to_bits(), *want);
            }
        }
        assert_eq!(PRED_ALLOCS.with(|n| n.get()), 0, "the buffer is already sized");
        let fresh = std::thread::spawn({
            let s = s.clone();
            move || {
                let cfg = Config::default();
                let view = EvalSample::new(&s, &cfg);
                for _ in 0..25 {
                    let _ = eval_error_on(&input(0), &view, Metric::Squared);
                }
                PRED_ALLOCS.with(|n| n.get())
            }
        })
        .join()
        .unwrap();
        assert_eq!(fresh, 1, "one buffer per worker thread");
    }

    // #76: two distinguishable front members.
    /// No front, no QD archive: every parent comes from the island tournament.
    fn no_parents() -> Parents<'static> {
        Parents { front: &[], qd: None, source: ParentSource { front_p: 0.0, shared: true }, cases: None, lexicase: None }
    }

    fn two_member_front() -> Vec<Sol> {
        vec![
            Sol {
                tree: input(0),
                error: 0.1,
                complexity: 1,
                cost: 1.0,
            },
            Sol {
                tree: constant(2.0),
                error: 0.2,
                complexity: 1,
                cost: 1.0,
            },
        ]
    }

    /// #76: at p = 1 every parent comes from the front; at p = 0 every parent
    /// comes from the island. The front is non-dominated, so the draw is
    /// uniform and both members must appear.
    #[test]
    fn archive_parent_draws_from_front() {
        let front = two_member_front();
        // A tree that is in neither front member.
        let island = vec![Ind {
            tree: node(Op::Sin, vec![input(0)]),
            error: 1.0,
            complexity: 1.0,
            descriptor: None,
            age: 0,
            inf_rows: None,
            edit: None,
            cases: None,
            book: None,
        }];

        let mut rng = Mt::new(11);
        let mut seen = [0usize; 2];
        for _ in 0..100 {
            let t = pick_parent(&island, &[], &front, &mut rng, 1.0);
            let k = if t == &front[0].tree {
                0
            } else if t == &front[1].tree {
                1
            } else {
                panic!("p = 1.0 drew a parent that is not on the front");
            };
            seen[k] += 1;
        }
        assert!(seen[0] > 0 && seen[1] > 0, "uniform front draw: {seen:?}");

        let mut rng = Mt::new(11);
        for _ in 0..100 {
            assert!(
                pick_parent(&island, &[], &front, &mut rng, 0.0) == &island[0].tree,
                "p = 0.0 must use the island tournament"
            );
        }

        assert!(
            front_parent(&[], &mut Mt::new(1), 1.0).is_none(),
            "an empty front is a no-op"
        );
    }

    /// #76: with the feature off, a populated front changes nothing — same
    /// population and same RNG state as an empty front.
    #[test]
    fn front_snapshot_is_inert_when_off() {
        let s = sample();
        let aggs = AggTable::from_sample(&s);
        let mut cfg = Config::default();
        cfg.pop = 8;
        cfg.fit_iters = 0;
        let data = EvalSample::new(&s, &cfg);

        let base: Vec<Ind> = (0..8)
            .map(|i| {
                Ind::evaluated(
                    if i % 2 == 0 {
                        input(0)
                    } else {
                        node(Op::Add, vec![input(0), constant(i as f64)])
                    },
                    &data,
                    &cfg,
                )
            })
            .collect();

        let run = |front: &[Sol]| {
            let mut isl = base.clone();
            let mut rng = Mt::new(7);
            evolve_island(
                &mut isl,
                &mut rng,
                &cfg,
                &data,
                &s,
                1,
                &aggs,
                false,
                false,
                Parents { front, qd: None, source: ParentSource { front_p: 0.0, shared: true }, cases: None, lexicase: None },
                None,  // #119: synchronous test path
                None,  // #211: no development log in this test
                1,     // #463
                &mut MixWindow::new(), // #471
                None, // #500
            );
            let trees: Vec<Node> = isl.iter().map(|i| i.tree.clone()).collect();
            let errors: Vec<u64> = isl.iter().map(|i| i.error.to_bits()).collect();
            (trees, errors, *rng.state().0, rng.state().1)
        };

        let empty = run(&[]);
        let filled = run(&two_member_front());
        assert_eq!(empty.0, filled.0, "the front changed the population");
        assert_eq!(empty.1, filled.1, "the front changed the errors");
        assert_eq!(empty.2, filled.2, "the front consumed RNG draws");
        assert_eq!(empty.3, filled.3, "the front moved the RNG index");
    }

    /// #76: the feedback path runs end to end and never archives a non-finite
    /// error.
    #[test]
    fn front_feedback_run_is_finite() {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..40 {
            let v = i as f64 / 39.0;
            x.push(vec![v]);
            y.push(2.0 * v + 1.0);
        }
        let train = Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None };
        let test = train.clone();
        let cfg = Config {
            generations: 4,
            pop: 20,
            islands: 1,
            seed: 3,
            ..Config::default()
        };
        assert!(cfg.front_parents, "the feedback path must be on");
        let out = run(&cfg, &train, &test);
        assert!(!out.archive.items.is_empty(), "the archive is non-empty");
        assert!(
            out.archive.items.iter().all(|s| s.error.is_finite()),
            "every archived error is finite"
        );
    }

    fn stop_run(metric: crate::metrics::Metric, law: bool) -> Outcome {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for i in 0..40 {
            let a = -1.0 + 2.0 * i as f64 / 39.0;
            x.push(vec![a]);
            y.push(if law { 2.0 * a + 1.0 } else { a });
        }
        let train = Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None };
        let cfg = Config {
            metric,
            generations: 6,
            pop: 30,
            islands: 1,
            seed: 5,
            patience: 0,
            gpu: false,
            ..Config::default()
        };
        run(&cfg, &train, &train.clone())
    }

    /// #462: the front observer sees every generation and cannot change the
    /// trajectory.
    #[test]
    fn front_observer_does_not_change_the_archive() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for i in 0..40 {
            let a = -1.0 + 2.0 * i as f64 / 39.0;
            x.push(vec![a]);
            y.push((2.0 * a).sin() + a);
        }
        let train = Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None };
        let plain = Config {
            generations: 8,
            pop: 40,
            islands: 2,
            seed: 9,
            patience: 0,
            gpu: false,
            ..Config::default()
        };
        let calls = std::sync::Arc::new(AtomicUsize::new(0));
        let last = std::sync::Arc::new(AtomicUsize::new(0));
        let (c2, l2) = (calls.clone(), last.clone());
        let observed = Config {
            front_observer: Some(std::sync::Arc::new(move |g, secs, archive: &Archive| {
                assert!(secs >= 0.0 && !archive.items.is_empty());
                c2.fetch_add(1, Ordering::SeqCst);
                l2.store(g, Ordering::SeqCst);
            })),
            ..plain.clone()
        };
        let a = run(&plain, &train, &train.clone());
        let b = run(&observed, &train, &train.clone());
        assert_eq!(a.archive.hash(), b.archive.hash());
        assert_eq!(calls.load(Ordering::SeqCst), b.generations);
        assert_eq!(last.load(Ordering::SeqCst), b.generations);
        assert!(plain.search_setting_differences(&observed).is_empty());
    }

    /// #402: a negative information criterion is a good fit, not a solved run.
    #[test]
    fn information_criteria_run_every_generation() {
        for metric in [Metric::Aic, Metric::Aicc, Metric::Bic] {
            let out = stop_run(metric, true);
            assert_eq!(out.stop_reason, "generations", "{}", metric.name());
            assert_eq!(out.generations, 6, "{}", metric.name());
        }
    }

    /// #402: squared and absolute still stop when the error reaches zero.
    #[test]
    fn squared_and_absolute_still_stop_at_zero_error() {
        for metric in [Metric::Squared, Metric::Absolute] {
            let out = stop_run(metric, false);
            assert_eq!(out.stop_reason, "solved", "{}", metric.name());
            assert!(out.generations < 6, "{}", metric.name());
        }
    }

    #[test]
    fn prepare_seeds_simplifies_fits_and_dedupes() {
        let s = sample();
        let mut cfg = Config::default();
        cfg.fit_iters = 8;
        // A deliberately wrong constant on the right shape.
        let seed = node(Op::Mul, vec![constant(3.0), input(0)]);
        let aggs = AggTable::from_sample(&s);
        let data = EvalSample::new(&s, &cfg);
        let accepted = prepare_seeds(&cfg, &data, &[seed.clone(), seed], &aggs, None).into_iter().map(|(ind, _)| ind).collect::<Vec<_>>();
        assert_eq!(accepted.len(), 1, "a repeated seed is inserted once");
        assert!(
            accepted[0].error < 1e-12,
            "the constant must be fitted, error = {}",
            accepted[0].error
        );
        let shown = expr::to_string(&accepted[0].tree, &["x".to_string()]);
        assert!(
            !shown.contains("3 *"),
            "the fitted constant must replace 3, got {}",
            shown
        );
    }

    /// #982: a standardised seed `c*(x*s + m) + d` is folded to one scale and
    /// one offset before its CPU fit, and the fit reaches the line.
    #[test]
    fn prepare_seeds_folds_a_standardised_seed_before_the_fit() {
        let x: Vec<Vec<f64>> = (0..200).map(|i| vec![-1.0 + i as f64 / 100.0]).collect();
        let y: Vec<f64> = x.iter().map(|r| 0.0104 * r[0] - 0.0028).collect();
        let s = Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None };
        let cfg = Config { fit_iters: 8, metric: Metric::Squared, ..Config::default() };
        let affine = node(Op::Add, vec![node(Op::Mul, vec![input(0), constant(1.7)]), constant(0.3)]);
        let seed = node(Op::Add, vec![node(Op::Mul, vec![constant(0.5), affine]), constant(0.1)]);
        let aggs = AggTable::from_sample(&s);
        let data = EvalSample::new(&s, &cfg);
        let accepted = prepare_seeds(&cfg, &data, &[seed], &aggs, None).into_iter().map(|(ind, _)| ind).collect::<Vec<_>>();
        assert_eq!(accepted.len(), 1);
        assert_eq!(expr::count_constants(&accepted[0].tree), 2, "{:?}", accepted[0].tree);
        assert!(accepted[0].error < 1e-12, "error = {}", accepted[0].error);
    }

    /// #86: a carried individual must be refitted on the generation's rows
    /// before it is scored, not merely re-scored with stale constants.
    #[test]
    fn carried_individual_is_refitted_on_the_new_subset() {
        fn slope_sample(slope: f64, n: usize) -> Sample {
            let mut x = Vec::new();
            let mut y = Vec::new();
            for i in 0..n {
                let a = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
                x.push(vec![a]);
                y.push(slope * a);
            }
            Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None }
        }

        let mut cfg = Config::default();
        cfg.fit_iters = 8;
        // Slopes deliberately away from 1 so simplification cannot fold the
        // fitted `c * x` into the bare input between refits.
        let first = slope_sample(2.0, 40);
        let second = slope_sample(5.0, 40);
        let first_data = EvalSample::new(&first, &cfg);
        let second_data = EvalSample::new(&second, &cfg);
        let mut ind = Ind {
            tree: node(Op::Mul, vec![constant(2.0), input(0)]),
            error: f64::INFINITY,
            complexity: 0.0,
            descriptor: None,
            age: 0,
            inf_rows: None,
            edit: None,
            cases: None,
            book: None,
        };

        ind.refit_and_reeval(&first_data, &first, &cfg, None);
        let text_first = expr::to_string(&ind.tree, &["x".to_string()]);
        assert!(ind.error < 1e-12, "first refit error = {}", ind.error);

        ind.refit_and_reeval(&second_data, &second, &cfg, None);
        let text_second = expr::to_string(&ind.tree, &["x".to_string()]);
        assert!(ind.error < 1e-12, "second refit error = {}", ind.error);
        assert_ne!(
            text_first, text_second,
            "the carried constants must move with the subset"
        );
    }

    #[test]
    fn prepare_seeds_respects_no_fit() {
        let s = sample();
        let mut cfg = Config::default();
        cfg.fit_iters = 0;
        let seed = node(Op::Mul, vec![constant(3.0), input(0)]);
        let aggs = AggTable::from_sample(&s);
        let data = EvalSample::new(&s, &cfg);
        let accepted = prepare_seeds(&cfg, &data, &[seed], &aggs, None).into_iter().map(|(ind, _)| ind).collect::<Vec<_>>();
        assert!(accepted[0].error > 1e-3, "an unfitted 3*x is not exact");
    }

    /// #87: on an unweighted `squared` fit the fitter's SSE is the score, bit
    /// for bit, so the separate scoring sweep can be skipped.
    #[test]
    fn fitted_sse_matches_the_squared_score() {
        // 200 rows, as in the issue's measurement.
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..200 {
            let a = -1.0 + 2.0 * i as f64 / 199.0;
            x.push(vec![a]);
            y.push(0.7 * a);
        }
        let s = Sample {
            x,
            y,
            w: Vec::new(),
            ys: Vec::new(),
            pairs: None,
        };
        let mut cfg = Config::default();
        cfg.metric = Metric::Squared;
        cfg.fit_iters = 8;
        let data = EvalSample::new(&s, &cfg);

        let mut tree = node(Op::Mul, vec![constant(3.0), input(0)]);
        let fit = fit_constants(&mut tree, &cfg, &s, &s).expect("the ordinary fit path");
        let hash = expr::structural_hash(&tree);
        assert!(
            can_reuse_sse(&cfg, &data, &fit, hash),
            "a squared fit on the scoring rows with nothing folded must be reusable"
        );
        let fitted_error = fit.sse / s.len() as f64;

        let reused = Ind::evaluated_fitted(tree.clone(), Some(fit), &data, &cfg);
        let scored = Ind::evaluated(tree, &data, &cfg);
        assert_eq!(
            reused.error.to_bits(),
            scored.error.to_bits(),
            "the reused SSE must equal the fresh score bit for bit"
        );
        assert_eq!(fitted_error.to_bits(), scored.error.to_bits());
    }

    /// #948: rows without a fit label (NaN target) stay in the scoring sample; the constant
    /// fit and the `--fit-rows` draws read the rows with a label only, as on a pre-filtered sample.
    #[test]
    fn fit_view_keeps_label_free_rows_out_of_the_fit() {
        let labelled = |i: usize| i % 5 != 0;
        let (mut x, mut y, mut fx, mut fy) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..80usize {
            let a = (i as f64 * 0.37).sin();
            let target = 0.7 * a + 0.1 * (i as f64 * 1.3).cos();
            x.push(vec![a]);
            y.push(if labelled(i) { target } else { f64::NAN });
            if labelled(i) {
                fx.push(vec![a]);
                fy.push(target);
            }
        }
        let union = Sample::new(x, y);
        let fit = Sample::new(fx, fy);
        let mut plain = Config::default();
        plain.metric = Metric::Squared;
        plain.fit_iters = 8;
        let mut view = plain.clone();
        view.fit_view = Some(std::sync::Arc::new(fit.clone()));

        let mut a = node(Op::Mul, vec![constant(3.0), input(0)]);
        let mut b = a.clone();
        let with_view = fit_constants(&mut a, &view, &union, &union).expect("fit");
        let on_fit_rows = fit_constants(&mut b, &plain, &fit, &fit).expect("fit");
        assert!(with_view.sse.is_finite());
        assert_eq!(with_view.sse.to_bits(), on_fit_rows.sse.to_bits());
        assert!(!with_view.same_rows, "the SSE is over the fit rows, not the scoring rows");
        assert_eq!(expr::eval(&a, &[0.3]).to_bits(), expr::eval(&b, &[0.3]).to_bits());

        plain.fit_rows = 12;
        view.fit_rows = 12;
        for generation in 0..8 {
            let drawn = fit_for_generation(&view, &union, generation).expect("a subsample is requested");
            let control = fit_for_generation(&plain, &fit, generation).expect("a subsample is requested");
            assert_eq!(drawn.len(), 12);
            assert!(drawn.y.iter().all(|v| v.is_finite()), "generation {generation} drew a row without a label");
            let bits = |s: &Sample| s.y.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&drawn), bits(&control));
        }
        assert_eq!(
            fit_subsample_record(&view, &union).map(|r| (r.0, r.1)),
            fit_subsample_record(&plain, &fit).map(|r| (r.0, r.1))
        );
    }

    /// #87: when simplification folds a fitted constant, the stored SSE no
    /// longer describes the tree that is scored, so evaluation is used.
    #[test]
    fn folded_constants_fall_back_to_evaluation() {
        let s = sample(); // y = x0, so the additive constant fits to 0
        let mut cfg = Config::default();
        cfg.metric = Metric::Squared;
        cfg.fit_iters = 8;
        let data = EvalSample::new(&s, &cfg);

        let mut tree = node(Op::Add, vec![input(0), constant(3.0)]);
        let fit = fit_constants(&mut tree, &cfg, &s, &s).expect("the ordinary fit path");
        let simplified = expr::simplify(&tree);
        assert!(
            !can_reuse_sse(&cfg, &data, &fit, expr::structural_hash(&simplified)),
            "a simplification that folded the constant must force a fresh score"
        );

        let fitted = Ind::evaluated_fitted(tree.clone(), Some(fit), &data, &cfg);
        let scored = Ind::evaluated(tree, &data, &cfg);
        assert_eq!(fitted.error.to_bits(), scored.error.to_bits());
    }

    /// #85: the screening subset is redrawn every generation, not reused.
    #[test]
    fn fit_screen_is_redrawn_each_generation() {
        let s = sample();
        let cfg = Config {
            fit_samples: 5,
            ..Default::default()
        };
        let a = fit_for_generation(&cfg, &s, 0).expect("generation 0 screens");
        let b = fit_for_generation(&cfg, &s, 1).expect("generation 1 screens");
        assert_eq!(a.len(), 5);
        assert_ne!(a.x, b.x, "consecutive generations must draw fresh rows");
    }

    /// #116: `--fit-rows N` screens the fit only; `N >= train rows` is an
    /// exact no-op and `--fit-rows` wins over `--fit-samples`.
    #[test]
    fn fit_rows_is_a_full_fit_at_or_above_the_sample_size() {
        let s = sample(); // 21 rows
        let mut cfg = Config {
            fit_rows: s.len(),
            ..Default::default()
        };
        assert!(fit_for_generation(&cfg, &s, 0).is_none(), "N == rows is a full fit");
        cfg.fit_rows = s.len() + 25;
        assert!(fit_for_generation(&cfg, &s, 0).is_none(), "N > rows is a full fit");
        cfg.fit_rows = 8;
        let sub = fit_for_generation(&cfg, &s, 0).expect("8 rows screens");
        assert_eq!(sub.len(), 8);
        cfg.fit_samples = 5;
        let sub = fit_for_generation(&cfg, &s, 0).expect("fit_rows wins");
        assert_eq!(sub.len(), 8);
        assert_eq!(effective_fit_rows(&cfg, &s), 8);
    }

    /// #85: a survivor is refitted and scored on the full sample before it can
    /// enter the archive.
    #[test]
    fn refit_survivor_scores_on_the_full_sample() {
        let s = sample(); // y = x0
        let cfg = Config {
            metric: Metric::Squared,
            fit_iters: 8,
            ..Default::default()
        };
        // Fit on the first five rows only; the full-data refit must recover
        // the exact constant.
        let screening = subset_sample(&s, &[0, 1, 2, 3, 4]);
        let mut tree = node(Op::Mul, vec![constant(3.0), input(0)]);
        fit_constants(&mut tree, &cfg, &screening, &screening);
        let view = EvalSample::new(&s, &cfg);
        let sol = refit_survivor(&tree, &view, &cfg, None);
        let full = eval_error_with(&sol.tree, &s, Metric::Squared, true);
        assert_eq!(sol.error.to_bits(), full.to_bits());
        assert!(sol.error < 1e-12, "full-data error = {}", sol.error);
    }

    /// #85: the promoted tree is fitted on exactly the rows that score it, so
    /// the squared path reuses the fitter's final SSE instead of walking every
    /// row a second time. A metric with a different loss still scores afresh.
    #[test]
    fn refit_reuses_the_fit_sse_only_on_the_exact_squared_path() {
        let s = sample(); // y = x0
        let view = EvalSample::new(
            &s,
            &Config {
                metric: Metric::Squared,
                fit_iters: 8,
                ..Default::default()
            },
        );
        let mut squared = Config {
            metric: Metric::Squared,
            fit_iters: 8,
            ..Default::default()
        };
        // A constant under `sin` cannot fold into the expression, so the hash
        // at the fit and after simplification agree.
        let tree = node(
            Op::Sin,
            vec![node(Op::Mul, vec![constant(1.0), input(0)])],
        );
        let before = REFIT_SSE_REUSED.with(|n| n.get());
        refit_survivor(&tree, &view, &squared, None);
        assert_eq!(
            REFIT_SSE_REUSED.with(|n| n.get()),
            before + 1,
            "the squared refit must reuse the final SSE"
        );

        // The configured loss for `absolute` is not the fitter's squared SSE.
        squared.metric = Metric::Absolute;
        let before = REFIT_SSE_REUSED.with(|n| n.get());
        let view = EvalSample::new(&s, &squared);
        refit_survivor(&tree, &view, &squared, None);
        assert_eq!(
            REFIT_SSE_REUSED.with(|n| n.get()),
            before,
            "a non-squared metric must never reuse the squared SSE"
        );
    }

    /// #480: under the long/flat fitness a squared fit must not hand its SSE
    /// to the score, and the score is the regret of the same predictions.
    fn pnl_book(s: &Sample) -> std::sync::Arc<crate::trading::FitnessBook> {
        let rows = crate::trading::TradingRows {
            time: (0..s.len()).map(|i| 900.0 * i as f64).collect(),
            group: vec![0; s.len()],
            funding: Vec::new(),
        };
        let slice = crate::data::TradingSlice { rows, ret: s.y.clone() };
        let spec = crate::trading::TradingSpec {
            cost_bps: 1.0,
            min_trades: 0,
            ..Default::default()
        };
        std::sync::Arc::new(crate::trading::FitnessBook::new(&slice, &spec, 900.0).unwrap())
    }

    #[test]
    fn a_fitness_book_of_another_length_is_an_error_not_a_silent_run() {
        let s = sample();
        let mut longer = s.clone();
        longer.x.push(longer.x[0].clone());
        longer.y.push(longer.y[0]);
        let cfg = Config {
            fitness: Fitness::LongPnl(pnl_book(&s)),
            ..Default::default()
        };
        let err = run_seeded_checked(&cfg, &longer, &longer, &[]).err().expect("a length mismatch is refused");
        assert!(err.contains("fitness book has"), "{err}");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn long_pnl_fitness_names_why_the_device_is_off() {
        let s = sample();
        // #481: the device scores the regret; the metric only fits, so a
        // metric without a native scorer does not block it.
        let cfg = Config {
            fitness: Fitness::LongPnl(pnl_book(&s)),
            metric: Metric::Median,
            ..Default::default()
        };
        assert_eq!(gpu_blocker(&cfg, &s), None);
        assert_eq!(search_score_objective(&cfg), Some(crate::metrics::ScoreObjective::LongPnl));
        let shape = gpu_plan_shape(&cfg, &s);
        assert!(shape.score_stat.is_none() && !shape.score_admitted && !shape.fit_only);
        let saved = Config {
            fitness: Fitness::SavedLongPnl(7),
            ..Default::default()
        };
        assert_eq!(gpu_blocker(&saved, &s), Some("the long_pnl fitness book was not rebuilt"));
        assert_eq!(search_score_objective(&saved), None);
        let other_rows = Config {
            fitness: Fitness::LongPnl(pnl_book(&sample_rows(s.len() + 3))),
            ..Default::default()
        };
        assert_eq!(
            gpu_blocker(&other_rows, &s),
            Some("the long_pnl fitness book does not cover the training rows")
        );
    }

    #[test]
    fn long_pnl_fitness_never_reuses_the_fit_sse() {
        let s = sample(); // y = x0
        let book = pnl_book(&s);
        let cfg = Config {
            metric: Metric::Squared,
            fit_iters: 8,
            fitness: Fitness::LongPnl(book.clone()),
            ..Default::default()
        };
        let view = EvalSample::new(&s, &cfg);
        let tree = node(
            Op::Sin,
            vec![node(Op::Mul, vec![constant(1.0), input(0)])],
        );
        let before = REFIT_SSE_REUSED.with(|n| n.get());
        let sol = refit_survivor(&tree, &view, &cfg, None);
        assert_eq!(REFIT_SSE_REUSED.with(|n| n.get()), before);
        let pred = predictions(&sol.tree, &view);
        assert_eq!(sol.error.to_bits(), book.regret(&pred).to_bits());
        assert!(sol.error < 0.5, "x0 is the return, the fitted sign rule should be near the bound: {}", sol.error);
    }

    /// #87: guarded operators must not leave a finite fit SSE behind. The
    /// fitted value is infinite exactly when the scorer rejects the tree, so
    /// the reuse is refused and both paths agree bit for bit.
    #[test]
    fn guarded_trees_do_not_reuse_a_finite_fit_sse() {
        let cfg = Config {
            metric: Metric::Squared,
            fit_iters: 8,
            ..Default::default()
        };

        // 1/(x-c) at the data row: the denominator is zero.
        let s = Sample {
            x: vec![vec![0.5]],
            y: vec![0.0],
            w: Vec::new(),
            ys: Vec::new(),
            pairs: None,
        };
        let data = EvalSample::new(&s, &cfg);
        let mut tree = node(
            Op::Div,
            vec![
                constant(1.0),
                node(Op::Sub, vec![input(0), constant(0.5)]),
            ],
        );
        let fit = fit_constants(&mut tree, &cfg, &s, &s).expect("ordinary fit path");
        assert!(!fit.sse.is_finite(), "the guard must fire in the fitter");
        let reused = Ind::evaluated_fitted(tree.clone(), Some(fit), &data, &cfg);
        let scored = Ind::evaluated(tree, &data, &cfg);
        assert_eq!(reused.error.to_bits(), scored.error.to_bits());
        assert!(reused.error.is_infinite());

        // exp(701*x) at x=1: `expr::eval` says infinity, not exp(701).
        let s = Sample {
            x: vec![vec![1.0]],
            y: vec![0.0],
            w: Vec::new(),
            ys: Vec::new(),
            pairs: None,
        };
        let data = EvalSample::new(&s, &cfg);
        let mut tree = node(
            Op::Exp,
            vec![node(Op::Mul, vec![constant(701.0), input(0)])],
        );
        let fit = fit_constants(&mut tree, &cfg, &s, &s).expect("ordinary fit path");
        assert!(!fit.sse.is_finite(), "the guard must fire in the fitter");
        let reused = Ind::evaluated_fitted(tree.clone(), Some(fit), &data, &cfg);
        let scored = Ind::evaluated(tree, &data, &cfg);
        assert_eq!(reused.error.to_bits(), scored.error.to_bits());
        assert!(reused.error.is_infinite());
    }

    fn perms3<T: Clone>(v: &[T; 3]) -> Vec<[T; 3]> {
        [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
            .iter()
            .map(|p| [v[p[0]].clone(), v[p[1]].clone(), v[p[2]].clone()])
            .collect()
    }

    fn fake_sol(cost: f64, error: f64, k: f64) -> Sol {
        Sol {
            tree: node(Op::Add, vec![input(0), constant(k)]),
            error,
            complexity: cost as usize,
            cost,
        }
    }

    fn item_bits(a: &Archive) -> Vec<(u64, u64, u64)> {
        a.items
            .iter()
            .map(|s| (s.cost.to_bits(), s.error.to_bits(), expr::structural_hash(&s.tree)))
            .collect()
    }

    /// #330: a non-transitive epsilon-dominance triple gives one front for all
    /// six arrival orders on the rebuild path, while plain insertion does not.
    #[test]
    fn rebuild_front_is_order_independent_for_a_non_transitive_triple() {
        // a dominates b and b dominates c, but a does not dominate c.
        let triple = [
            fake_sol(1.0, 1.000_003_0, 1.0),
            fake_sol(2.0, 1.000_001_5, 2.0),
            fake_sol(3.0, 1.000_000_0, 3.0),
        ];
        let mut inserted = std::collections::BTreeSet::new();
        let mut rebuilt: Option<(Vec<(u64, u64, u64)>, u64)> = None;
        for order in perms3(&triple) {
            let mut plain = Archive::new(100);
            for s in order.iter().cloned() {
                plain.try_insert(s);
            }
            inserted.insert(item_bits(&plain));
            let front = canonical_front(100, order.to_vec());
            let got = (item_bits(&front), front.hash());
            match &rebuilt {
                None => rebuilt = Some(got),
                Some(first) => assert_eq!(first, &got),
            }
        }
        assert!(inserted.len() > 1, "the triple must expose the order dependence");
        assert_eq!(rebuilt.unwrap().0.len(), 2);
    }

    /// #495: the envelope is the lowest finite error at no greater cost; a tree
    /// is selected when it is within the relative band of it.
    #[test]
    fn refit_band_selection_uses_the_lower_envelope() {
        let costs = [1.0, 2.0, 2.0, 3.0, 4.0, 5.0];
        let pre = [10.0, 8.0, 8.02, 8.5, f64::NAN, f64::INFINITY];
        assert_eq!(refit_band_selection(&pre, &costs, 0.001), vec![0, 1]);
        assert_eq!(refit_band_selection(&pre, &costs, 0.01), vec![0, 1, 2]);
        assert_eq!(refit_band_selection(&pre, &costs, 0.0), vec![0, 1]);
        // A tree cheaper than the others sets the envelope for the dearer ones.
        let costs = [2.0, 1.0];
        assert_eq!(refit_band_selection(&[5.0, 1.0], &costs, 0.5), vec![1]);
        // A negative error (aic) is its own envelope.
        assert_eq!(refit_band_selection(&[-4.0, -3.0], &[1.0, 2.0], 0.001), vec![0]);
    }

    /// #495: a tree outside the band that enters the front after the band
    /// refits is refit before it is reported.
    #[test]
    fn fixpoint_refits_every_reported_member() {
        let scored = vec![
            fake_sol(1.0, 1.0, 1.0),
            fake_sol(2.0, 2.0, 2.0),
            fake_sol(3.0, 2.5, 3.0),
        ];
        let costs: Vec<f64> = scored.iter().map(|s| s.cost).collect();
        let pre: Vec<f64> = scored.iter().map(|s| s.error).collect();
        let first = refit_band_selection(&pre, &costs, 0.001);
        assert_eq!(first, vec![0], "only the cheapest tree is inside the band");
        let mut seen: Vec<Vec<u64>> = Vec::new();
        // The refit of the first tree worsens its error (a simplification that
        // changes the value), which uncovers the second.
        let (front, refits) = refit_to_fixpoint(10, scored, first, |batch| {
            seen.push(batch.iter().map(expr::structural_hash).collect());
            batch
                .into_iter()
                .map(|tree| {
                    let k = tree.kids[1].val;
                    let error = if k == 1.0 { 3.0 } else { 2.0 };
                    let tree = node(Op::Add, vec![input(0), constant(k + 0.5)]);
                    Sol { tree, error, complexity: 1, cost: k }
                })
                .collect()
        });
        assert_eq!(refits, 2);
        assert_eq!(seen.len(), 2, "the second round refits the exposed member");
        assert_eq!(front.items.len(), 2);
        let refit_ks: Vec<f64> = front.items.iter().map(|s| s.tree.kids[1].val).collect();
        assert_eq!(refit_ks, vec![1.5, 2.5], "every reported member is a refit");
    }

    fn refit_band_trees() -> Vec<Node> {
        let lin = |c: f64, d: f64| {
            node(Op::Add, vec![node(Op::Mul, vec![constant(c), input(0)]), constant(d)])
        };
        vec![
            input(0),
            node(Op::Mul, vec![constant(1.7), input(0)]),
            lin(1.9, 0.4),
            lin(2.0, 0.6),
            lin(0.3, -1.0),
            node(Op::Add, vec![input(0), constant(0.2)]),
            node(Op::Mul, vec![constant(0.4), input(1)]),
            node(Op::Sin, vec![node(Op::Mul, vec![constant(1.2), input(0)])]),
            node(Op::Add, vec![lin(2.0, 0.5), node(Op::Mul, vec![constant(0.01), input(1)])]),
            node(Op::Mul, vec![input(0), input(1)]),
        ]
    }

    fn refit_band_sample() -> Sample {
        let mut s = sample();
        for (row, y) in s.x.iter().zip(s.y.iter_mut()) {
            *y = 2.0 * row[0] + 0.5;
        }
        s
    }

    fn rebuild_with_band(band: f64) -> (Archive, RefitReport) {
        let s = refit_band_sample();
        let cfg = Config { refit_band: band, threads: 1, ..Config::default() };
        let view = EvalSample::new(&s, &cfg);
        let mut a = Archive::new(100);
        for t in refit_band_trees() {
            a.items.push(Sol {
                complexity: expr::complexity(&t),
                cost: cfg.complexity_model.complexity(&t),
                error: 0.0,
                tree: t,
            });
        }
        full_data_archive(&a, &[], &view, &cfg, true, None)
    }

    /// #495: `inf` is the historical path: refit every unique tree, score,
    /// take the canonical front.
    #[test]
    fn refit_band_inf_matches_the_full_refit() {
        let s = refit_band_sample();
        let cfg = Config { threads: 1, ..Config::default() };
        let view = EvalSample::new(&s, &cfg);
        let scored: Vec<Sol> = refit_band_trees()
            .into_iter()
            .map(|mut t| {
                crate::fit::fit_weighted_metric(
                    &mut t,
                    &view.sample.x,
                    &view.sample.y,
                    &view.sample.w,
                    cfg.fit_iters,
                    cfg.metric,
                );
                let t = expr::simplify(&t);
                let error = score_tree(&t, &view, &cfg);
                Sol {
                    complexity: expr::complexity(&t),
                    cost: cfg.complexity_model.complexity(&t),
                    error,
                    tree: t,
                }
            })
            .collect();
        let want = canonical_front(100, scored);
        let (got, report) = rebuild_with_band(f64::INFINITY);
        assert_eq!(item_bits(&got), item_bits(&want));
        assert_eq!(got.hash(), want.hash());
        assert_eq!(report.refits, report.candidates);
    }

    /// #495: the 0.001 band reports the same front costs and errors as the
    /// full refit with fewer refits, and every reported member is a refit.
    #[test]
    fn band_0_001_front_matches_the_full_refit() {
        let (want, full) = rebuild_with_band(f64::INFINITY);
        let (got, banded) = rebuild_with_band(0.001);
        assert_eq!(got.items.len(), want.items.len());
        for (g, w) in got.items.iter().zip(&want.items) {
            assert_eq!(g.cost.to_bits(), w.cost.to_bits());
            assert!((g.error - w.error).abs() <= 1e-9 * (1.0 + w.error.abs()), "{} vs {}", g.error, w.error);
        }
        assert_eq!(banded.candidates, full.candidates);
        assert!(banded.refits < full.refits, "{} of {}", banded.refits, full.refits);
        assert!(banded.refits >= got.items.len());
    }

    /// #848: a fixed-position tree stays off the rebuilt front, even when it
    /// beats every other member, and the front keeps it when nothing else is left.
    #[test]
    fn rebuild_keeps_fixed_position_trees_off_the_front() {
        let s = sample();
        let fixed = node(Op::Exp, vec![node(Op::Mul, vec![constant(0.1), input(0)])]);
        let free = node(Op::Neg, vec![input(0)]);
        let rebuild = |reject: bool, trees: &[Node]| {
            let cfg = Config {
                fitness: Fitness::LongPnl(pnl_book(&s)),
                reject_fixed_position: reject,
                threads: 1,
                ..Config::default()
            };
            let view = EvalSample::new(&s, &cfg);
            let mut a = Archive::new(100);
            for t in trees {
                a.items.push(Sol {
                    complexity: expr::complexity(t),
                    cost: cfg.complexity_model.complexity(t),
                    error: 0.0,
                    tree: t.clone(),
                });
            }
            full_data_archive(&a, &[], &view, &cfg, false, None)
        };
        let both = [fixed.clone(), free.clone()];
        let (control, _) = rebuild(false, &both);
        assert!(
            control.items.iter().any(|s| expr::fixed_position(&s.tree, 0.0).is_some()),
            "the control front holds the fixed tree"
        );
        let (front, report) = rebuild(true, &both);
        assert!(!report.fixed_position_fallback);
        assert!(!front.items.is_empty());
        assert!(front.items.iter().all(|s| expr::fixed_position(&s.tree, 0.0).is_none()));
        let (front, report) = rebuild(true, &[fixed]);
        assert!(report.fixed_position_fallback);
        assert_eq!(front.items.len(), 1);
    }

    /// #848: an admission filter that leaves nothing gives the skipped fixed
    /// candidates back, flagged, instead of an empty front.
    #[test]
    fn an_empty_filtered_front_falls_back_to_the_skipped_candidates() {
        let sol = |k: f64| Sol { tree: constant(k), error: k, complexity: 1, cost: 1.0 };
        let (front, fallback) = survivors_or_fixed(Vec::new(), vec![sol(0.5)]);
        assert!(fallback);
        assert_eq!(front.len(), 1);
        let (front, fallback) = survivors_or_fixed(vec![sol(0.25)], vec![sol(0.5)]);
        assert!(!fallback);
        assert_eq!(front.len(), 1);
        assert_eq!(front[0].error, 0.25);
        let (front, fallback) = survivors_or_fixed(Vec::new(), Vec::new());
        assert!(!fallback && front.is_empty());
    }

    /// #848: the test before the fit leaves `0.461 + abs(x)` to the fit (it can
    /// become `-1.1 + abs(x)`), still rejects `gauss(c * x)` and input-free trees,
    /// and judges the actual values when there is no fit.
    #[test]
    fn the_test_before_the_fit_judges_free_constants() {
        let s = sample();
        let cfg = Config { fitness: Fitness::LongPnl(pnl_book(&s)), threads: 1, ..Config::default() };
        assert!(cfg.fit_iters > 0);
        let shifted = node(Op::Add, vec![constant(0.461), node(Op::Abs, vec![input(0)])]);
        let g = node(Op::Gauss, vec![node(Op::Mul, vec![constant(3.0), input(0)])]);
        assert!(!fixed_position_rejected_before_fit(&shifted, &cfg));
        assert!(fixed_position_archived(&shifted, &cfg), "with its fitted constant it is still fixed");
        assert!(fixed_position_rejected_before_fit(&g, &cfg));
        assert!(fixed_position_rejected_before_fit(&constant(0.3), &cfg));
        let no_fit = Config { fit_iters: 0, ..cfg };
        assert!(fixed_position_rejected_before_fit(&shifted, &no_fit));
    }

    #[test]
    fn the_filter_keeps_trees_that_sit_on_the_threshold_on_a_region() {
        let s = sample();
        let cfg = Config { fitness: Fitness::LongPnl(pnl_book(&s)), threads: 1, ..Config::default() };
        let no_fit = Config { fit_iters: 0, fitness: Fitness::LongPnl(pnl_book(&s)), threads: 1, ..Config::default() };
        let abs_of = |op: Op| node(Op::Abs, vec![node(op, vec![input(0)])]);
        for tree in [abs_of(Op::Step), abs_of(Op::Floor)] {
            assert!(!fixed_position_rejected_before_fit(&tree, &cfg));
            assert!(!fixed_position_rejected_before_fit(&tree, &no_fit));
            assert!(!fixed_position_archived(&tree, &cfg));
        }
        let abs_x = node(Op::Abs, vec![input(0)]);
        assert!(fixed_position_rejected_before_fit(&abs_x, &cfg));
        assert!(fixed_position_archived(&abs_x, &cfg));
    }

    #[test]
    fn fixed_position_filter_judges_cancellation_trees() {
        let s = sample();
        let with_fit = Config { fitness: Fitness::LongPnl(pnl_book(&s)), threads: 1, ..Config::default() };
        let no_fit = Config { fit_iters: 0, fitness: Fitness::LongPnl(pnl_book(&s)), threads: 1, ..Config::default() };
        assert!(with_fit.fit_iters > 0);
        let x = || input(0);
        let un = |op: Op, a: Node| node(op, vec![a]);
        let bin = |op: Op, a: Node, b: Node| node(op, vec![a, b]);
        let rejected = [bin(Op::Sub, x(), x()), un(Op::Abs, bin(Op::Sub, x(), x()))];
        let kept = [
            un(Op::Abs, bin(Op::Sub, un(Op::Abs, x()), x())),
            un(Op::Square, bin(Op::Add, un(Op::Abs, x()), x())),
        ];
        for cfg in [&with_fit, &no_fit] {
            for tree in &rejected {
                assert!(fixed_position_rejected_before_fit(tree, cfg), "fit_iters {}", cfg.fit_iters);
                assert!(fixed_position_archived(tree, cfg));
            }
            for tree in &kept {
                assert!(!fixed_position_rejected_before_fit(tree, cfg), "fit_iters {}", cfg.fit_iters);
                assert!(!fixed_position_archived(tree, cfg));
            }
        }
    }

    /// #848: the filter is a saved search setting and off by default.
    #[test]
    fn reject_fixed_position_is_a_saved_search_setting() {
        let a = Config::default();
        let b = Config { reject_fixed_position: true, ..Config::default() };
        assert!(!a.reject_fixed_position);
        assert_eq!(a.search_setting_differences(&b), vec!["reject_fixed_position"]);
    }

    /// #850: long on `x < 0.9`, short loss above. The squared-error line through
    /// these returns crosses 0 at about 2, outside the range of `x`.
    fn step_returns() -> Sample {
        let n = 201;
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..n {
            let a = -1.0 + 2.0 * i as f64 / (n - 1) as f64;
            x.push(vec![a]);
            y.push(if a < 0.9 { 0.01 } else { -0.02 });
        }
        Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None }
    }

    fn cut_tree(a: f64, b: f64) -> Node {
        node(Op::Mul, vec![constant(a), node(Op::Sub, vec![constant(b), input(0)])])
    }

    fn pnl_rebuild(tree: Node, band: f64) -> (Archive, RefitReport, f64) {
        let s = step_returns();
        let cfg = Config {
            fitness: Fitness::LongPnl(pnl_book(&s)),
            refit_band: band,
            threads: 1,
            ..Config::default()
        };
        let view = EvalSample::new(&s, &cfg);
        let carried_error = score_tree(&tree, &view, &cfg);
        let mut a = Archive::new(100);
        a.items.push(Sol {
            complexity: expr::complexity(&tree),
            cost: cfg.complexity_model.complexity(&tree),
            error: carried_error,
            tree,
        });
        let (front, report) = full_data_archive(&a, &[], &view, &cfg, true, None);
        (front, report, carried_error)
    }

    /// #850: the refit moves the cut of `a * (b - x)` outside the data, the book
    /// turns buy and hold, and the rebuild must still report the carried tree.
    #[test]
    fn rebuild_keeps_carried_constants_when_the_refit_loses_the_book() {
        for band in [f64::INFINITY, 0.0] {
            let tree = cut_tree(1.0, 0.9);
            let (front, report, carried_error) = pnl_rebuild(tree.clone(), band);
            let s = step_returns();
            let cfg = Config { fitness: Fitness::LongPnl(pnl_book(&s)), threads: 1, ..Config::default() };
            let view = EvalSample::new(&s, &cfg);
            let mut refit = vec![tree.clone()];
            refit_exact(&mut refit, &view, &cfg, None);
            let refit_error = score_tree(&refit[0], &view, &cfg);
            assert!(refit[0].kids[1].kids[0].val > 1.0, "the refit cut leaves the data: {:?}", refit[0]);
            assert!(carried_error < refit_error, "{carried_error} vs {refit_error}");
            assert_eq!(front.items.len(), 1);
            assert_eq!(front.items[0].error.to_bits(), carried_error.to_bits());
            assert_eq!(expr::structural_hash(&front.items[0].tree), expr::structural_hash(&expr::simplify(&tree)));
            assert_eq!(report.carried_kept, 1);
        }
    }

    /// #850: where the refit keeps the book the rebuild is the refit alone.
    #[test]
    fn rebuild_with_an_unchanged_book_keeps_the_refit_version() {
        let s = step_returns();
        let cfg = Config { fitness: Fitness::LongPnl(pnl_book(&s)), threads: 1, ..Config::default() };
        let view = EvalSample::new(&s, &cfg);
        let mut refit = vec![expr::simplify(&cut_tree(1.0, 0.0))];
        refit_exact(&mut refit, &view, &cfg, None);
        let (front, report, _) = pnl_rebuild(cut_tree(1.0, 0.0), f64::INFINITY);
        assert_eq!(report.carried_kept, 0);
        assert_eq!(
            expr::structural_hash(&front.items[0].tree),
            expr::structural_hash(&refit[0])
        );
    }

    /// #850: under the metric fitness the rebuild is the refit alone.
    #[test]
    fn rebuild_under_the_metric_fitness_does_not_price_carried_constants() {
        let s = step_returns();
        let cfg = Config { threads: 1, ..Config::default() };
        let view = EvalSample::new(&s, &cfg);
        let mut a = Archive::new(100);
        let tree = cut_tree(1.0, 0.9);
        a.items.push(Sol {
            complexity: expr::complexity(&tree),
            cost: cfg.complexity_model.complexity(&tree),
            error: score_tree(&tree, &view, &cfg),
            tree,
        });
        let (_, report) = full_data_archive(&a, &[], &view, &cfg, true, None);
        assert_eq!(report.carried_kept, 0);
    }

    /// #495: the saved setting round-trips through the checkpoint config.
    #[test]
    fn refit_band_is_a_saved_search_setting() {
        let a = Config::default();
        let b = Config { refit_band: 0.001, ..Config::default() };
        assert_eq!(a.search_setting_differences(&b), vec!["refit_band"]);
        assert!(a.search_setting_differences(&a).is_empty());
    }

    /// #330: `full_data_archive` returns the same canonical archive hash for
    /// forward and reverse member order.
    #[test]
    fn full_data_archive_hash_is_independent_of_member_order() {
        let s = sample();
        let cfg = Config::default();
        let view = EvalSample::new(&s, &cfg);
        let trees = vec![
            input(0),
            node(Op::Add, vec![input(0), constant(0.0)]),
            node(Op::Mul, vec![input(0), constant(2.0)]),
            node(Op::Sin, vec![input(0)]),
            node(Op::Add, vec![input(1), constant(0.25)]),
            node(Op::Sub, vec![input(0), node(Op::Mul, vec![input(1), constant(1e-9)])]),
        ];
        let build = |order: &[Node]| {
            let mut a = Archive::new(100);
            for t in order {
                a.items.push(Sol {
                    tree: t.clone(),
                    error: 0.0,
                    complexity: expr::complexity(t),
                    cost: cfg.complexity_model.complexity(t),
                });
            }
            full_data_archive(&a, &[], &view, &cfg, false, None).0
        };
        let forward = build(&trees);
        let rev: Vec<Node> = trees.iter().rev().cloned().collect();
        let reverse = build(&rev);
        assert!(!forward.items.is_empty());
        assert_eq!(item_bits(&forward), item_bits(&reverse));
        assert_eq!(forward.hash(), reverse.hash());
        let mut again = Archive::new(forward.cap);
        again.items = forward.items.clone();
        again.canonicalize();
        assert_eq!(item_bits(&again), item_bits(&forward), "already canonical");
    }

    /// #77: a child identical to a parent must be caught by the dedup set, not
    /// fitted and scored as a new individual.
    #[test]
    fn parent_clones_are_rejected_before_evaluation() {
        let s = sample();
        let cfg = Config::default();
        // #27: evaluation goes through the SoA view.
        let view = EvalSample::new(&s, &cfg);
        let parent = Ind::evaluated(node(Op::Mul, vec![input(0), constant(2.0)]), &view, &cfg);
        let mut seen = HashSet::new();
        seed_seen(&mut seen, &[], std::slice::from_ref(&parent));
        assert!(
            !seen.insert(expr::structural_hash(&parent.tree)),
            "a clone of a parent must be a duplicate"
        );
    }

    /// #122/#121: the bounded CPU fallback must be a pure parallelisation, not
    /// a change of result. One thread and four threads score the same
    /// unsupported (`if`) and supported trees to the same bits.
    #[cfg(feature = "cuda")]
    #[test]
    fn cpu_fallback_is_identical_for_one_and_many_threads() {
        let s = sample();
        let cfg = Config::default();
        let view = EvalSample::new(&s, &cfg);
        let trees = vec![
            node(
                Op::If,
                vec![
                    node(Op::Mul, vec![input(0), constant(2.0)]),
                    input(1),
                    constant(0.5),
                ],
            ),
            node(Op::Sin, vec![input(0)]),
            node(Op::Div, vec![constant(1.0), input(0)]),
            node(
                Op::Add,
                vec![node(Op::Square, vec![input(1)]), constant(1.0)],
            ),
        ];
        let make = || {
            vec![
                trees
                    .iter()
                    .cloned()
                    .map(|t| Ind::pending(t, &cfg))
                    .collect::<Vec<_>>(),
                trees
                    .iter()
                    .cloned()
                    .map(|t| Ind::pending(t, &cfg))
                    .collect::<Vec<_>>(),
            ]
        };
        let mut one = make();
        let mut many = make();
        let single = FallbackPool::new(1, 1);
        let quad = FallbackPool::new(4, 4);
        rescore_pending_cpu(&mut one, &view, &cfg, &single);
        rescore_pending_cpu(&mut many, &view, &cfg, &quad);
        for (a, b) in one.iter().flatten().zip(many.iter().flatten()) {
            assert_eq!(a.error.to_bits(), b.error.to_bits());
            assert_eq!(a.complexity.to_bits(), b.complexity.to_bits());
            assert!(expr::same(&a.tree, &b.tree));
        }
        // The serial reference: the same trees scored in the calling thread.
        for (k, tree) in trees.iter().enumerate() {
            let serial = score_tree(tree, &view, &cfg);
            assert_eq!(
                one[k / 4][k % 4].error.to_bits(),
                serial.to_bits(),
                "worker result differs from the serial walk at job {k}"
            );
        }
        assert!(one[0][0].error.is_finite(), "the unsupported tree was scored");
        // The work ran on the pool's threads, not the caller.
        assert!(
            single.busy.load(std::sync::atomic::Ordering::Relaxed) > 0,
            "the fallback pool never ran a job"
        );
        assert!(
            quad.busy.load(std::sync::atomic::Ordering::Relaxed) > 0,
            "the four-worker pool never ran a job"
        );
    }

    /// #255: the per-generation bound is a deterministic prefix of the
    /// admission order: the first `cap` fallbacks are refit, the remainder are
    /// counted, and `0` means unbounded.
    #[test]
    fn fallback_batch_bound_is_a_deterministic_prefix() {
        assert_eq!(fallback_batch_split(0, 16), (0, 0));
        assert_eq!(fallback_batch_split(5, 16), (5, 0));
        assert_eq!(fallback_batch_split(16, 16), (16, 0));
        assert_eq!(fallback_batch_split(21, 16), (16, 5));
        assert_eq!(fallback_batch_split(21, 0), (21, 0));
        // The recorded cell's largest generation is far below the default, so
        // the bound never changes its result.
        assert_eq!(fallback_batch_split(540, DEFAULT_FIT_FALLBACK_MAX), (540, 0));
        for total in [1usize, 7, 64, 4096, 4097] {
            let (refit, bounded) = fallback_batch_split(total, DEFAULT_FIT_FALLBACK_MAX);
            assert_eq!(refit + bounded, total);
            assert_eq!(refit, total.min(DEFAULT_FIT_FALLBACK_MAX));
        }
    }

    /// #255: the exact CPU fallback batch is a pure parallelisation. One worker
    /// and eight workers must produce the same tree bits, in the same order,
    /// including the seeded constants the device already applied.
    #[test]
    fn fit_fallback_is_identical_for_one_and_many_workers() {
        let s = sample();
        let cfg = Config {
            fit_iters: 8,
            metric: Metric::Squared,
            ..Config::default()
        };
        // Distinct starting constants and shapes, so every worker has real work.
        let trees: Vec<Node> = (0..24u32)
            .map(|k| {
                let a = (k as f64 + 1.0) / 7.0;
                let b = 1.0 + (k % 5) as f64;
                node(
                    Op::Add,
                    vec![
                        node(Op::Mul, vec![constant(a), input(0)]),
                        node(Op::Sin, vec![node(Op::Mul, vec![constant(b), input(1)])]),
                    ],
                )
            })
            .collect();
        let make = || -> Vec<FallbackFitJob> {
            trees
                .iter()
                .enumerate()
                .map(|(k, t)| FallbackFitJob::new(k % 2, k, t.clone()))
                .collect()
        };
        let mut one = make();
        let mut many = make();
        let used_one = fit_fallback_jobs(
            &mut one,
            &s.x,
            &s.y,
            &s.w,
            cfg.fit_iters,
            cfg.metric,
            1,
        );
        let used_many = fit_fallback_jobs(
            &mut many,
            &s.x,
            &s.y,
            &s.w,
            cfg.fit_iters,
            cfg.metric,
            8,
        );
        assert_eq!(used_one, 1);
        assert_eq!(used_many, 8);
        assert_eq!(one.len(), many.len());
        for (a, b) in one.iter().zip(&many) {
            assert_eq!((a.island, a.slot), (b.island, b.slot));
            assert!(
                expr::same(&a.tree, &b.tree),
                "worker result differs at island {} slot {}",
                a.slot,
                b.slot
            );
        }
        // The parallel result is also the serial reference for each candidate.
        for (k, job) in many.iter().enumerate() {
            let mut serial = trees[k].clone();
            crate::fit::fit_weighted_metric(
                &mut serial,
                &s.x,
                &s.y,
                &s.w,
                cfg.fit_iters,
                cfg.metric,
            );
            assert!(
                expr::same(&job.tree, &serial),
                "parallel fit differs from the serial arm at job {k}"
            );
        }
    }

    /// #498: the exact host gate is a pure parallelisation. One worker and
    /// eight workers return the same verdict list and the same trees, with a
    /// mix of accepted, rejected and non-finite proposals.
    #[cfg(feature = "cuda")]
    #[test]
    fn gate_is_identical_for_one_and_many_workers() {
        let mut s = sample();
        for (i, y) in s.y.iter_mut().enumerate() {
            *y = if i % 3 == 0 { 0.0 } else { 1.0 };
        }
        let jobs = |metric: Metric| -> Vec<(usize, Node, Vec<f64>)> {
            (0..64usize)
                .map(|k| {
                    let start = 0.2 + (k % 7) as f64 / 10.0;
                    let tree = node(
                        Op::Add,
                        vec![node(Op::Mul, vec![constant(start), input(0)]), constant(0.1)],
                    );
                    let proposal = match k % 4 {
                        0 => vec![start + 1.0, 0.1],
                        1 => vec![-3.0 * start, 0.1],
                        2 => vec![f64::NAN, 0.1],
                        _ => vec![start, 0.1 + (k as f64) / 50.0],
                    };
                    let _ = metric;
                    (k, tree, proposal)
                })
                .collect()
        };
        for metric in [Metric::LogLoss, Metric::Correlation, Metric::Signed] {
            let one = gate_proposals(jobs(metric), &s, metric, 1);
            let many = gate_proposals(jobs(metric), &s, metric, 8);
            assert_eq!(one.len(), 64);
            assert_eq!(one.len(), many.len());
            for ((ka, (va, ta)), (kb, (vb, tb))) in one.iter().zip(&many) {
                assert_eq!(ka, kb);
                assert_eq!(va, vb, "{:?} verdict differs at {}", metric, ka);
                assert!(expr::same(ta, tb), "{:?} tree differs at {}", metric, ka);
            }
            let accepted = one
                .iter()
                .filter(|(_, (v, _))| matches!(v, crate::fit::Verdict::Accepted(_)))
                .count();
            assert!(accepted > 0 && accepted < 64, "{:?}: {} accepted", metric, accepted);
            assert!(one.iter().any(|(_, (v, _))| *v == crate::fit::Verdict::NonFinite));
        }
    }

    /// #1089: three entry slots hold a finite error that is not the score of
    /// their tree (a screening score of the unfitted tree) and two are pending.
    #[cfg(feature = "cuda")]
    fn loss_islands(cfg: &Config) -> (Vec<Vec<Ind>>, Vec<(usize, usize)>) {
        let trees = [
            node(Op::Sin, vec![input(0)]),
            node(Op::Add, vec![node(Op::Mul, vec![constant(0.3), input(0)]), constant(0.1)]),
            node(Op::Square, vec![input(1)]),
            node(Op::Mul, vec![constant(3.0), input(0)]),
            node(Op::Div, vec![constant(1.0), input(1)]),
            node(Op::Sub, vec![input(0), input(1)]),
        ];
        let mut islands: Vec<Vec<Ind>> = vec![
            trees[..3].iter().cloned().map(|t| Ind::pending(t, cfg)).collect(),
            trees[3..].iter().cloned().map(|t| Ind::pending(t, cfg)).collect(),
        ];
        // Slots 0/1, 0/2 and 1/0 carry a stale screening error, 1/1 and 1/2
        // are pending, 0/0 was scored before the generation began.
        islands[0][0].set_error(123.5);
        islands[0][1].set_error(0.25);
        islands[0][2].set_error(7.0);
        islands[1][0].set_error(0.75);
        let entry = vec![(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)];
        (islands, entry)
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn loss_rescores_fitted_slots_that_hold_a_screening_error() {
        let s = sample();
        let cfg = Config::default();
        let view = EvalSample::new(&s, &cfg);
        let (mut islands, entry) = loss_islands(&cfg);
        let untouched = (islands[0][0].tree.clone(), islands[0][0].error);
        finish_on_cpu(&mut islands, &entry, &view, &cfg, &FallbackPool::new(2, 2), false, &[], None);
        for &(i, j) in &entry {
            let want = score_tree(&islands[i][j].tree, &view, &cfg);
            assert_eq!(islands[i][j].error.to_bits(), want.to_bits(), "slot {i}/{j}");
        }
        assert!(expr::same(&islands[0][0].tree, &untouched.0));
        assert_eq!(islands[0][0].error.to_bits(), untouched.1.to_bits());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn loss_refits_every_entry_slot() {
        let s = sample();
        let cfg = Config::default();
        let view = EvalSample::new(&s, &cfg);
        let tree = node(Op::Mul, vec![constant(5.0), input(0)]);
        let mut islands = vec![vec![Ind::pending(tree.clone(), &cfg)]];
        islands[0][0].set_error(99.0);
        finish_on_cpu(&mut islands, &[(0, 0)], &view, &cfg, &FallbackPool::new(2, 2), true, &[], None);
        let mut want = Ind::pending(tree, &cfg).tree;
        crate::fit::fit_weighted_metric_thresholds(
            &mut want, &s.x, &s.y, &s.w, cfg.fit_iters, cfg.metric, cfg.fit_thresholds,
        );
        let error = score_tree(&want, &view, &cfg);
        assert!(expr::same(&islands[0][0].tree, &want), "the constants are the exact CPU fit");
        assert_eq!(islands[0][0].error.to_bits(), error.to_bits());
        assert!(error < 1e-9, "the fit moved the constant off its poor start");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn loss_keeps_a_dimension_reject_infinite() {
        let s = sample();
        let unit = |t: &str| crate::units::Unit::parse(t).unwrap();
        let cfg = Config {
            units: Some(Units::new(vec![unit("m"), unit("s")], unit("m"))),
            require_dimensions: true,
            ..Config::default()
        };
        let view = EvalSample::new(&s, &cfg);
        let bad = node(Op::Add, vec![input(0), input(1)]);
        let good = node(Op::Mul, vec![constant(2.0), input(0)]);
        assert!(!cfg.accepts_dimensions(&bad));
        assert!(cfg.accepts_dimensions(&good));
        let mut islands = vec![vec![Ind::pending(bad, &cfg), Ind::pending(good, &cfg)]];
        islands[0][0].set_error(0.5);
        islands[0][1].set_error(0.5);
        finish_on_cpu(&mut islands, &[(0, 0), (0, 1)], &view, &cfg, &FallbackPool::new(2, 2), false, &[], None);
        assert_eq!(islands[0][0].error, f64::INFINITY);
        assert_eq!(islands[0][1].error.to_bits(), score_tree(&islands[0][1].tree, &view, &cfg).to_bits());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn loss_is_identical_for_one_and_four_workers() {
        let s = sample();
        let cfg = Config::default();
        let view = EvalSample::new(&s, &cfg);
        let run = |pool: FallbackPool| {
            let (mut islands, entry) = loss_islands(&cfg);
            finish_on_cpu(&mut islands, &entry, &view, &cfg, &pool, true, &[], None);
            islands
        };
        let one = run(FallbackPool::new(1, 1));
        let four = run(FallbackPool::new(4, 4));
        for (a, b) in one.iter().flatten().zip(four.iter().flatten()) {
            assert_eq!(a.error.to_bits(), b.error.to_bits());
            assert!(expr::same(&a.tree, &b.tree));
        }
    }

    /// #1142: one entry slot whose current tree (`3 * x1`, a stand-in for a
    /// folded fit) differs from its pre-fit tree (`1 * x0`, exact on `sample()`).
    #[cfg(feature = "cuda")]
    fn loss_gate_run(counts: Option<&FitAcceptCounts>) -> (Ind, Ind) {
        let s = sample();
        let cfg = Config { fit_accept: FitAccept::Fitness, fit_iters: 4, ..Config::default() };
        let view = EvalSample::new(&s, &cfg);
        let current = node(Op::Mul, vec![constant(3.0), input(1)]);
        let pre = node(Op::Mul, vec![constant(1.0), input(0)]);
        let mut islands = vec![vec![Ind::pending(current, &cfg)]];
        islands[0][0].set_error(99.0);
        let prefit = vec![((0usize, 0usize), Ind::pending(pre.clone(), &cfg))];
        finish_on_cpu(&mut islands, &[(0, 0)], &view, &cfg, &FallbackPool::new(2, 2), true, &prefit, counts);
        (islands[0][0].clone(), Ind::evaluated(pre, &view, &cfg))
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn loss_gate_compares_with_the_pre_fit_tree() {
        let (slot, pre) = loss_gate_run(None);
        assert!(expr::same(&slot.tree, &pre.tree), "the pre-fit tree wins over the worse fit");
        assert_eq!(slot.error.to_bits(), pre.error.to_bits());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn loss_gate_counts_the_pre_fit_decision_once() {
        let counts = FitAcceptCounts::default();
        loss_gate_run(Some(&counts));
        let report = counts.snapshot();
        assert_eq!(report.path("lost_batch"), Some((0, 1)));
        assert_eq!(report.path("device"), Some((0, 0)));
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn pipeline_loss_scores_on_the_generation_rows() {
        let full = sample();
        let subset = Sample {
            x: full.x[..7].to_vec(),
            y: full.y[..7].to_vec(),
            w: Vec::new(),
            ys: Vec::new(),
            pairs: None,
        };
        let cfg = Config::default();
        let rows = EvalSample::new(&subset, &cfg);
        let all = EvalSample::new(&full, &cfg);
        let (mut islands, _) = loss_islands(&cfg);
        for pop in islands.iter_mut() {
            for ind in pop.iter_mut() {
                ind.set_error(f64::NAN);
            }
        }
        let mut results: Vec<Vec<Option<PipelineResult>>> = vec![vec![None; 3]; 2];
        results[0][0] = Some(PipelineResult { error: 42.0, nonfinite: DeviceInf::None, offered: 0, tree: None, book: None });
        finish_pipeline_loss(&mut islands, &mut results, &rows, &cfg, &FallbackPool::new(2, 2), None);
        assert!(results.iter().flatten().all(|r| r.is_none()), "device results are dropped");
        let mut differs = false;
        for ind in islands.iter().flatten() {
            let want = score_tree(&ind.tree, &rows, &cfg);
            assert_eq!(ind.error.to_bits(), want.to_bits());
            differs |= want.to_bits() != score_tree(&ind.tree, &all, &cfg).to_bits();
        }
        assert!(differs, "the subset rows are distinguishable from the full rows");
    }

    /// #121: the fallback queue is bounded by construction and the merge order
    /// does not depend on which worker finished first. Also checks that already
    /// scored individuals are skipped without shifting the pending results.
    #[cfg(feature = "cuda")]
    #[test]
    fn fallback_pool_is_bounded_and_merges_in_candidate_order() {
        let s = sample();
        let cfg = Config::default();
        let view = EvalSample::new(&s, &cfg);
        // 97 distinct trees: `sin(k*x)` scores differently for every k.
        let trees: Vec<Node> = (0..97)
            .map(|k| node(Op::Sin, vec![node(Op::Mul, vec![constant(k as f64), input(0)])]))
            .collect();
        let pool = FallbackPool::new(2, 2);
        assert_eq!(pool.workers(), 2);
        assert_eq!(pool.queue, 2, "the queue holds at most one chunk per worker");

        // Islands with every third individual already scored, so the pending
        // set is non-contiguous and a naive index would drift.
        let mut islands: Vec<Vec<Ind>> = trees
            .chunks(17)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        let mut ind = Ind::pending(t.clone(), &cfg);
                        if i % 3 == 1 {
                            ind.error = -1.0;
                        }
                        ind
                    })
                    .collect()
            })
            .collect();
        rescore_pending_cpu(&mut islands, &view, &cfg, &pool);
        let mut pending = 0usize;
        for pop in &islands {
            for ind in pop {
                if ind.error == -1.0 {
                    continue;
                }
                let want = score_tree(&ind.tree, &view, &cfg);
                assert_eq!(
                    ind.error.to_bits(),
                    want.to_bits(),
                    "the merged result shifted relative to its candidate"
                );
                pending += 1;
            }
        }
        assert!(pending > 60, "the fixture must actually exercise the pool");
        assert!(
            pool.busy.load(std::sync::atomic::Ordering::Relaxed) <= 2,
            "the pool ran more threads than it owns"
        );
    }

    /// #958: two tickets in flight on one pool each collect only their own
    /// results, whichever is collected first.
    #[cfg(feature = "cuda")]
    #[test]
    fn pool_keeps_two_tickets_apart() {
        let s = sample_rows(400);
        let cfg = Config::default();
        let view = EvalSample::new(&s, &cfg);
        let pool = FallbackPool::new(3, 3);
        let sin = |k: usize| node(Op::Sin, vec![node(Op::Mul, vec![constant(k as f64), input(0)])]);
        let cos = |k: usize| node(Op::Cos, vec![node(Op::Mul, vec![constant(k as f64), input(0)])]);
        let first: Vec<Node> = (0..40).map(sin).collect();
        let second: Vec<Node> = (0..7).map(cos).collect();
        let a = pool.submit(first.iter().cloned().enumerate().collect(), &view, &cfg);
        let b = pool.submit(second.iter().cloned().enumerate().collect(), &view, &cfg);
        let (errors_b, _) = pool.finish(b);
        let (errors_a, _) = pool.finish(a);
        for (trees, errors) in [(&first, &errors_a), (&second, &errors_b)] {
            assert_eq!(trees.len(), errors.len());
            for (k, (tree, e)) in trees.iter().zip(errors.iter()).enumerate() {
                let want = score_tree(tree, &view, &cfg);
                assert_eq!(e.to_bits(), want.to_bits(), "job {k} took another ticket's result");
            }
        }
    }

    /// #958: exact-fit jobs whose start constants are away from the optimum.
    #[cfg(feature = "cuda")]
    fn tail_jobs(n: usize) -> Vec<FallbackFitJob> {
        (0..n)
            .map(|k| {
                let wave = node(
                    Op::Sin,
                    vec![node(Op::Mul, vec![constant(1.0 + k as f64 / 7.0), input(0)])],
                );
                let tree = node(
                    Op::Add,
                    vec![node(Op::Mul, vec![constant(0.5 + k as f64 / 10.0), wave]), constant(-0.3)],
                );
                FallbackFitJob::new(k / 5, k % 5, tree)
            })
            .collect()
    }

    /// #958: the pending tail returns every fit in submission order, bit for
    /// bit equal to the serial scoped arm, across batches on several workers;
    /// an empty batch is not submitted.
    #[cfg(feature = "cuda")]
    #[test]
    fn pending_tail_returns_fits_in_submission_order() {
        let s = sample_rows(400);
        let pool = FallbackPool::new(4, 4);
        let mut serial = tail_jobs(23);
        fit_fallback_jobs(&mut serial, &s.x, &s.y, &s.w, 8, Metric::Squared, 1);
        assert!(serial.iter().any(|j| j.improved), "the fixture must move constants");
        let mut tail = PendingTail::default();
        let mut jobs = tail_jobs(23);
        let second = jobs.split_off(9);
        tail.submit(&pool, jobs, &s, 8, Metric::Squared);
        tail.submit(&pool, Vec::new(), &s, 8, Metric::Squared);
        tail.submit(&pool, second, &s, 8, Metric::Squared);
        assert_eq!((tail.batches.len(), tail.jobs), (2, 23));
        let joined = tail.join(&pool);
        assert_eq!(joined.jobs.len(), serial.len());
        for (k, (a, b)) in serial.iter().zip(&joined.jobs).enumerate() {
            assert_eq!((a.island, a.slot), (b.island, b.slot), "job {k} moved");
            assert!(expr::same(&a.tree, &b.tree), "job {k}: the pool fit differs from the serial arm");
            assert_eq!(a.improved, b.improved, "job {k}");
        }
        assert_eq!(joined.workers, 4);
        assert!(joined.overlap_s >= 0.0 && joined.wait_s >= 0.0);
        // A fit ticket and a scoring ticket in flight together stay apart.
        let cfg = Config::default();
        let view = EvalSample::new(&s, &cfg);
        let probe: Vec<Node> = (0..30).map(|k| node(Op::Sin, vec![node(Op::Mul, vec![constant(k as f64), input(0)])])).collect();
        let scores = pool.submit(probe.iter().cloned().enumerate().collect(), &view, &cfg);
        let fits = pool.submit_fits(tail_jobs(23), &s, 8, Metric::Squared);
        let (fitted, _) = pool.finish_fits(fits);
        let (errors, _) = pool.finish(scores);
        for (a, b) in serial.iter().zip(&fitted) {
            assert!(expr::same(&a.tree, &b.tree));
        }
        for (tree, e) in probe.iter().zip(&errors) {
            assert_eq!(e.to_bits(), score_tree(tree, &view, &cfg).to_bits());
        }
    }

    /// #958: a tail with no fits joins at once and starts no worker.
    #[cfg(feature = "cuda")]
    #[test]
    fn pending_tail_join_with_no_jobs_is_a_noop() {
        let pool = FallbackPool::new(2, 2);
        let joined = PendingTail::default().join(&pool);
        assert!(joined.jobs.is_empty());
        assert_eq!((joined.workers, joined.overlap_s), (0, 0.0));
        assert_eq!(pool.busy.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    /// #1032: every job is its own chunk, for fits, checked passes and plain
    /// scoring, and results still come back in job order.
    #[cfg(feature = "cuda")]
    #[test]
    fn fallback_pool_hands_out_one_job_per_chunk() {
        let s = sample_rows(400);
        let cfg = Config::default();
        let view = EvalSample::new(&s, &cfg);
        let pool = FallbackPool::new(4, FALLBACK_QUEUE_CHUNKS);
        let fits = pool.submit_fits(tail_jobs(37), &s, 8, Metric::Squared);
        assert_eq!((fits.chunks, fits.chunk_len, fits.total), (37, 1, 37));
        let (fitted, _) = pool.finish_fits(fits);
        let mut serial = tail_jobs(37);
        fit_fallback_jobs(&mut serial, &s.x, &s.y, &s.w, 8, Metric::Squared, 1);
        for (k, (a, b)) in serial.iter().zip(&fitted).enumerate() {
            assert_eq!((a.island, a.slot), (b.island, b.slot), "job {k} moved");
            assert!(expr::same(&a.tree, &b.tree), "job {k}: the pool fit differs from the serial arm");
        }
        let trees: Vec<Node> = (0..17)
            .map(|k| node(Op::Sin, vec![node(Op::Mul, vec![constant(k as f64), input(0)])]))
            .collect();
        let checked = pool.submit_checked(trees.iter().cloned().enumerate().collect(), &view, &cfg);
        assert_eq!((checked.chunks, checked.chunk_len), (17, 1));
        let (errors, _, _) = pool.finish_checked(checked);
        for (tree, e) in trees.iter().zip(&errors) {
            assert_eq!(e.to_bits(), score_tree(tree, &view, &cfg).to_bits());
        }
        let plain = pool.submit(trees.iter().cloned().enumerate().collect(), &view, &cfg);
        assert_eq!((plain.chunks, plain.chunk_len), (17, 1));
        let (errors, _) = pool.finish(plain);
        assert_eq!(errors.len(), 17);
        let none = pool.submit(Vec::new(), &view, &cfg);
        assert_eq!(none.chunks, 0);
        let _ = pool.finish(none);
    }

    /// #1032: the pool queue holds a generation of chunks and both
    /// constructions in the search use that capacity.
    #[cfg(feature = "cuda")]
    #[test]
    fn fallback_pool_queue_holds_a_generation() {
        assert_eq!(FALLBACK_QUEUE_CHUNKS, 4096);
        assert!(FALLBACK_QUEUE_CHUNKS >= DEFAULT_FIT_FALLBACK_MAX);
        assert_eq!(FallbackPool::new(4, FALLBACK_QUEUE_CHUNKS).queue, 4096);
        let source = include_str!("search.rs");
        let production = source.split("\nmod tests {").next().expect("source has a prefix");
        let sites: Vec<&str> = production.split("FallbackPool::new(").skip(1).collect();
        assert_eq!(sites.len(), 2, "the search builds its pool in two places");
        for site in sites {
            let second = site.split(',').nth(1).unwrap_or("");
            assert!(
                second.trim_start().starts_with("FALLBACK_QUEUE_CHUNKS"),
                "a search pool queue is not FALLBACK_QUEUE_CHUNKS: {site:.80}"
            );
        }
        let pool = FallbackPool::new(2, FALLBACK_QUEUE_CHUNKS);
        let s = sample_rows(400);
        let ticket = pool.submit_fits(tail_jobs(300), &s, 1, Metric::Squared);
        assert_eq!(ticket.chunks, 300, "a whole generation queues as single jobs");
        drop(ticket);
    }

    /// #958: the overlap is the union of the in-flight spans.
    #[test]
    fn span_union_merges_overlapping_spans() {
        assert_eq!(span_union_s(Vec::new()), 0.0);
        assert_eq!(span_union_s(vec![(0.0, 1.0), (0.5, 2.0), (3.0, 4.0), (5.0, 5.0)]), 3.0);
        assert_eq!(span_union_s(vec![(3.0, 4.0), (0.0, 1.0)]), 2.0);
    }

    /// #120: scoring a candidate with the QD layer on must not require the
    /// evaluating descriptor fallback, and must not change the error. This is
    /// the one-pass contract for the CPU scoring path.
    #[test]
    fn qd_descriptor_is_folded_into_the_scoring_pass() {
        let data = sample();
        let trees = [
            node(Op::Add, vec![input(0), constant(0.25)]),
            node(Op::Mul, vec![input(0), node(Op::Add, vec![input(1), constant(0.5)])]),
            node(Op::Sin, vec![node(Op::Mul, vec![constant(1.3), input(0)])]),
        ];
        let mut off = Config::default();
        off.fit_iters = 0;
        let mut on = off.clone();
        on.qd_bins = 16;
        let mut view_cfg = Config::default();
        view_cfg.fit_iters = 0;
        let off_data = EvalSample::new(&data, &view_cfg);
        let on_data = EvalSample::new(&data, &on);

        let before = crate::qd::fallback_descriptor_count();
        for t in &trees {
            let plain = Ind::evaluated(t.clone(), &off_data, &off);
            let qd = Ind::evaluated(t.clone(), &on_data, &on);
            assert_eq!(
                plain.error.to_bits(),
                qd.error.to_bits(),
                "the QD fold changed the reported error"
            );
            let want = crate::qd::descriptor_from_prediction(
                t,
                &data.x.iter().map(|row| expr::eval(t, row)).collect::<Vec<_>>(),
                2,
            );
            let got = qd.descriptor.expect("QD scoring must attach a descriptor");
            assert_eq!(got, want, "folded descriptor differs from the evaluating path");
            assert_eq!(plain.descriptor, None, "QD off must not accumulate moments");
        }
        assert_eq!(
            crate::qd::fallback_descriptor_count(),
            before,
            "QD scoring evaluated a tree a second time for its descriptor"
        );
    }

    /// #1084: under `--fitness pnl` the book descriptor comes from the same
    /// reduction as the regret, the regret bits do not move, and the evaluating
    /// fallback (the path of a device-scored member) gives the same point.
    #[test]
    fn qd_book_descriptor_is_folded_into_the_pnl_scoring_pass() {
        let s = sample();
        let book = pnl_book(&s);
        let trees = [
            node(Op::Add, vec![input(0), constant(0.25)]),
            node(Op::Sin, vec![node(Op::Mul, vec![constant(9.0), input(0)])]),
            node(Op::Sub, vec![input(1), constant(1.2)]),
        ];
        let off = Config { fitness: Fitness::LongPnl(book.clone()), fit_iters: 0, threads: 1, ..Config::default() };
        let moments = Config { qd_bins: 16, ..off.clone() };
        let on = Config { qd_descriptor: crate::qd::DescriptorKind::Book, ..moments.clone() };
        let data = EvalSample::new(&s, &off);
        let mut points = Vec::new();
        for t in &trees {
            let plain = Ind::evaluated(t.clone(), &data, &off);
            let ind = Ind::evaluated(t.clone(), &data, &on);
            assert_eq!(plain.error.to_bits(), ind.error.to_bits(), "the book descriptor changed the regret");
            let pred: Vec<f64> = s.x.iter().map(|row| expr::eval(t, row)).collect();
            let (regret, shape) = book.regret_and_shape(&pred);
            assert_eq!(regret.to_bits(), ind.error.to_bits());
            let got = ind.descriptor.expect("the pnl scoring pass attaches the book descriptor");
            assert_eq!(got, crate::qd::book_descriptor(&shape));
            assert_eq!(qd_descriptor_of(t, &data, &on), got, "the fallback differs from the scoring pass");
            let m = Ind::evaluated(t.clone(), &data, &moments).descriptor.expect("moments descriptor");
            assert_eq!(m, crate::qd::descriptor_from_prediction(t, &pred, 2), "the moments kind changed");
            assert_eq!(qd_descriptor_of(t, &data, &moments), crate::qd::descriptor(t, &s));
            points.push(got);
        }
        assert!(points.iter().all(|d| d.usage > 0.0), "{points:?}");
        assert!(points[0] != points[1] && points[1] != points[2], "{points:?}");
    }

    /// #1084: the book descriptor without a fitness book is refused, not run
    /// with the moments pair.
    #[test]
    fn the_book_descriptor_needs_the_fitness_book() {
        let s = sample();
        let cfg = Config {
            qd_bins: 8,
            qd_descriptor: crate::qd::DescriptorKind::Book,
            generations: 1,
            threads: 1,
            ..Config::default()
        };
        let err = run_seeded_checked(&cfg, &s, &s, &[]).err().expect("refused");
        assert!(err.contains("--qd-descriptor book needs --fitness pnl"), "{err}");
        let passive_off = Config { qd_bins: 0, ..cfg };
        assert!(run_seeded_checked(&passive_off, &s, &s, &[]).is_ok(), "no archive, nothing to describe");
    }

    fn aged_ind(tree: Node, error: f64, complexity: f64, age: u32) -> Ind {
        Ind { tree, error, complexity, descriptor: None, age, inf_rows: None, edit: None, cases: None, book: None }
    }

    /// #465: the lowest-error individual always survives, whatever its age or
    /// size.
    #[test]
    fn afp_keeps_best_error() {
        let mut all: Vec<Ind> = Vec::new();
        for i in 0..8 {
            // Parents: old and mid-sized, errors 1.0 .. 8.0.
            all.push(aged_ind(input(0), 1.0 + i as f64, 3.0 + i as f64, 20));
        }
        for i in 0..8 {
            // Offspring: young and small, errors 2.0 .. 9.0 except one best.
            let error = if i == 5 { 0.25 } else { 2.0 + i as f64 };
            let complexity = if i == 5 { 40.0 } else { 1.0 };
            all.push(aged_ind(input(0), error, complexity, if i == 5 { 30 } else { 0 }));
        }
        let kept = afp_select(all, 8);
        assert_eq!(kept.len(), 8);
        let best = kept.iter().map(|i| i.error).fold(f64::INFINITY, f64::min);
        assert_eq!(best, 0.25);
    }

    /// #465: survivors age by one; offspring inherit the older parent's age;
    /// immigrants and rebuilt individuals start at 0.
    #[test]
    fn afp_age_rules() {
        let kept = afp_select(
            vec![aged_ind(input(0), 1.0, 1.0, 4), aged_ind(input(0), 2.0, 2.0, 0)],
            2,
        );
        assert_eq!(kept.iter().map(|i| i.age).collect::<Vec<_>>(), vec![5, 1]);

        let s = sample();
        let aggs = AggTable::from_sample(&s);
        let mut cfg = Config::default();
        cfg.pop = 40;
        cfg.fit_iters = 0;
        cfg.selection = Selection::Afp;
        let data = EvalSample::new(&s, &cfg);
        let mut isl: Vec<Ind> = (0..40)
            .map(|i| {
                let mut ind = Ind::evaluated(
                    node(Op::Add, vec![input(0), constant(i as f64)]),
                    &data,
                    &cfg,
                );
                ind.age = if i % 2 == 0 { 2 } else { 9 };
                ind
            })
            .collect();
        let mut rng = Mt::new(11);
        evolve_island(
            &mut isl, &mut rng, &cfg, &data, &s, 1, &aggs, false, false, no_parents(), None, None, 1,
            &mut MixWindow::new(), None,
        );
        let immigrants = afp_immigrants(cfg.pop);
        assert_eq!(isl.len(), cfg.pop + immigrants);
        let (offspring, fresh) = isl.split_at(cfg.pop);
        assert!(fresh.iter().all(|i| i.age == 0), "immigrants start at age 0");
        assert!(offspring.iter().all(|i| i.age == 2 || i.age == 9));
        assert!(offspring.iter().any(|i| i.age == 9), "the older parent's age is inherited");

        let rebuilt = Ind::pending(input(0), &cfg);
        assert_eq!(rebuilt.age, 0);
        assert_eq!(Ind::evaluated(input(0), &data, &cfg).age, 0);
    }

    /// #500: trees whose predictions are non-finite on every row, one of them
    /// with a subtree that `expr::simplify` rewrites, mixed with finite ones.
    fn inf_population(data: &EvalSample, cfg: &Config) -> Vec<Ind> {
        (0..40)
            .map(|i| {
                let tree = match i % 4 {
                    0 => node(Op::Div, vec![input(0), constant(0.0)]),
                    1 => node(
                        Op::Add,
                        vec![
                            node(Op::Div, vec![input(0), constant(0.0)]),
                            node(Op::Add, vec![constant(1.0), constant(2.0)]),
                        ],
                    ),
                    _ => node(Op::Add, vec![input(0), constant(i as f64)]),
                };
                Ind::evaluated(tree, data, cfg)
            })
            .collect()
    }

    fn same_state(a: &Ind, b: &Ind) -> bool {
        a.tree == b.tree
            && a.error.to_bits() == b.error.to_bits()
            && a.complexity.to_bits() == b.complexity.to_bits()
            && a.descriptor == b.descriptor
    }

    /// #500: probing a `+inf` individual leaves exactly the state a full
    /// re-score leaves, and runs no scoring pass for a tree that is non-finite
    /// on the probed rows.
    #[test]
    fn skipping_inf_reeval_keeps_the_cpu_trajectory() {
        let s = sample();
        let cfg = Config::default();
        let data = EvalSample::new(&s, &cfg);
        let mut ran = 0;
        for ind in inf_population(&data, &cfg) {
            let mut full = ind.clone();
            full.reeval(&data, &cfg);
            let mut probed = ind.clone();
            if probed.reeval_probing(&data, &cfg) {
                ran += 1;
            }
            assert!(same_state(&full, &probed));
        }
        assert_eq!(ran, 20, "only the finite trees are scored again");
    }

    /// #500: a `+inf` error that the exact CPU score does not reproduce (a
    /// device overflow) and a pending `NaN` are scored in full.
    #[test]
    fn inf_reeval_runs_when_the_prediction_is_finite() {
        let s = sample();
        let cfg = Config::default();
        let data = EvalSample::new(&s, &cfg);
        let mut spurious = Ind::evaluated(input(0), &data, &cfg);
        spurious.error = f64::INFINITY;
        assert!(spurious.reeval_probing(&data, &cfg));
        assert!(spurious.error.is_finite());
        let mut pending = Ind::evaluated(input(0), &data, &cfg);
        pending.error = f64::NAN;
        assert!(pending.reeval_probing(&data, &cfg));
        assert!(pending.error.is_finite());
    }

    /// #500: shapes whose `+inf` rule differs from the plain metrics take the
    /// full pass, and the island counts the passes it runs.
    #[test]
    fn inf_probe_is_limited_to_the_plain_metrics() {
        let s = sample();
        let mut weighted = sample();
        weighted.w = vec![1.0; weighted.y.len()];
        let cfg = Config::default();
        let tree = node(Op::Div, vec![input(0), constant(0.0)]);
        let data = EvalSample::new(&s, &cfg);
        assert!(prefix_is_non_finite(&tree, &data, &cfg));
        assert!(!prefix_is_non_finite(&tree, &EvalSample::new(&weighted, &cfg), &cfg));
        let mut qd = Config::default();
        qd.qd_bins = 4;
        assert!(!prefix_is_non_finite(&tree, &EvalSample::new(&s, &qd), &qd));

        let aggs = AggTable::from_sample(&s);
        let mut cfg = Config::default();
        cfg.pop = 40;
        let data = EvalSample::new(&s, &cfg);
        let mut isl = inf_population(&data, &cfg);
        let counters = GenCounters::default();
        evolve_island(
            &mut isl, &mut Mt::new(5), &cfg, &data, &s, 1, &aggs, false, false, no_parents(), None,
            Some(&counters), 1, &mut MixWindow::new(), None,
        );
        assert_eq!(GenCounters::total(Some(&counters), |c| &c.reevals), 0);
    }

    /// #500, #1437: a `+inf` confirmed on the CPU for these rows is kept without
    /// a score, also under a descriptor run; unconfirmed and other rows take
    /// the full pass.
    #[test]
    fn confirmed_inf_is_kept_on_the_same_rows_only() {
        let s = sample();
        let cfg = Config::default();
        let data = EvalSample::new(&s, &cfg);
        let confirmed = |rows: Option<u64>| {
            let mut ind = Ind::evaluated(input(0), &data, &cfg);
            ind.error = f64::INFINITY;
            ind.inf_rows = rows;
            ind
        };
        let mut kept = confirmed(Some(0));
        assert!(!kept.reeval_carried(&data, &cfg, Some(0)));
        assert_eq!(kept.error, f64::INFINITY);
        assert_eq!(kept.inf_rows, Some(0));

        let mut changed = confirmed(Some(0));
        assert!(changed.reeval_carried(&data, &cfg, Some(1)), "other rows are scored");
        assert!(changed.error.is_finite());
        assert_eq!(changed.inf_rows, None);

        let mut unconfirmed = confirmed(None);
        assert!(unconfirmed.reeval_carried(&data, &cfg, Some(0)));
        assert!(unconfirmed.error.is_finite());

        let mut qd = Config::default();
        qd.qd_bins = 4;
        let qd_data = EvalSample::new(&s, &qd);
        let mut descriptor_run = confirmed(Some(0));
        assert!(!descriptor_run.reeval_carried(&qd_data, &qd, Some(0)), "a descriptor run keeps it too");
        assert_eq!(descriptor_run.error, f64::INFINITY);
        assert_eq!(descriptor_run.inf_rows, Some(0));
        assert!(descriptor_run.descriptor.is_none());

        for ind in inf_population(&qd_data, &qd) {
            let mut full = ind.clone();
            full.reeval(&qd_data, &qd);
            let mut carried = ind.clone();
            carried.inf_rows = ind.error.is_infinite().then_some(0);
            carried.reeval_carried(&qd_data, &qd, Some(0));
            assert_eq!(full.tree, carried.tree);
            assert_eq!(full.error.to_bits(), carried.error.to_bits());
            assert_eq!(full.complexity.to_bits(), carried.complexity.to_bits());
            if carried.error == f64::INFINITY {
                assert_eq!(
                    full.descriptor.or_else(|| Some(qd_descriptor_of(&full.tree, &qd_data, &qd))),
                    Some(qd_descriptor_of(&carried.tree, &qd_data, &qd)),
                    "the victim recompute gives the descriptor a pass would"
                );
            }
        }

        for ind in inf_population(&data, &cfg) {
            let mut full = ind.clone();
            full.reeval(&data, &cfg);
            let mut carried = ind.clone();
            carried.inf_rows = ind.error.is_infinite().then_some(0);
            carried.reeval_carried(&data, &cfg, Some(0));
            assert!(same_state(&full, &carried));
        }
    }

    /// #500: the island re-scores no confirmed `+inf` on unchanged rows and all
    /// of them when the rows change (a `--predictor-samples` redraw).
    #[test]
    fn island_skips_confirmed_inf_unless_the_rows_change() {
        let s = sample();
        let aggs = AggTable::from_sample(&s);
        let mut cfg = Config::default();
        cfg.pop = 40;
        let data = EvalSample::new(&s, &cfg);
        let run = |rows: Option<u64>| {
            let mut isl: Vec<Ind> = (0..40)
                .map(|i| {
                    let mut ind = Ind::evaluated(
                        node(Op::Add, vec![input(0), constant(i as f64)]),
                        &data,
                        &cfg,
                    );
                    ind.error = f64::INFINITY;
                    ind.inf_rows = Some(0);
                    ind
                })
                .collect();
            let counters = GenCounters::default();
            evolve_island(
                &mut isl, &mut Mt::new(5), &cfg, &data, &s, 1, &aggs, false, false, no_parents(), None,
                Some(&counters), 1, &mut MixWindow::new(), rows,
            );
            GenCounters::total(Some(&counters), |c| &c.reevals)
        };
        assert_eq!(run(Some(0)), 0);
        assert_eq!(run(Some(1)), 40);
    }

    /// #465: migration replaces the member of the highest Pareto rank.
    #[test]
    fn afp_worst_is_the_highest_rank() {
        let island = vec![
            aged_ind(input(0), 1.0, 1.0, 0),
            aged_ind(input(0), 5.0, 9.0, 7),
            aged_ind(input(0), 2.0, 2.0, 1),
        ];
        assert_eq!(afp_worst(&island), Some(1));
    }

    /// #589: `n` rows with `x0` negative except three rows at 4.9, and `x1`
    /// the row number.
    fn overflow_sample(n: usize) -> Sample {
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let a = if i + 3 >= n { 4.9 } else { -5.5 + 5.4 * i as f64 / (n - 4) as f64 };
            x.push(vec![a, i as f64]);
            y.push(0.003 * (0.1 * i as f64).sin());
        }
        Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None }
    }

    /// `1 / (x1 - row)`: non-finite on exactly one row.
    fn pole_at(row: usize) -> Node {
        node(Op::Div, vec![constant(1.0), node(Op::Sub, vec![input(1), constant(row as f64)])])
    }

    /// #589: the prefix probe also decides the long/flat book, which scores
    /// `+inf` on any non-finite prediction, and gives no answer for weights.
    #[test]
    fn nonfinite_prefix_covers_the_long_pnl_book() {
        let s = overflow_sample(3_000);
        let cfg = Config {
            fitness: Fitness::LongPnl(pnl_book(&s)),
            ..Config::default()
        };
        let data = EvalSample::new(&s, &cfg);
        let early = pole_at(10);
        let late = pole_at(2_500);
        assert_eq!(nonfinite_prefix(&early, &data, &cfg), Some(true));
        assert_eq!(nonfinite_prefix(&late, &data, &cfg), Some(false));
        assert_eq!(score_tree(&early, &data, &cfg), f64::INFINITY);
        assert_eq!(score_tree(&late, &data, &cfg), f64::INFINITY);
        let mut weighted = overflow_sample(3_000);
        weighted.w = vec![1.0; weighted.y.len()];
        let wdata = EvalSample::new(&weighted, &cfg);
        assert_eq!(nonfinite_prefix(&early, &wdata, &cfg), None);
    }

    /// #589: the device runs the program in f32. Every status-2 `+inf` is the
    /// exact CPU score after `GpuSearch::score`, before promotion reads it.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_nonfinite_is_checked_before_promotion() {
        if !crate::gpu::probe().available() {
            crate::backend::skip_without_device("skipping GPU test: no usable CUDA device");
            return;
        }
        let s = overflow_sample(300);
        let cfg = Config {
            metric: Metric::Squared,
            gpu: true,
            dispatch: crate::dispatch::DispatchMode::Device,
            ..Config::default()
        };
        let view = EvalSample::new(&s, &cfg);
        let x0 = || input(0);
        let trees = vec![
            node(Op::Sinh, vec![node(Op::Exp, vec![x0()])]),
            node(Op::Cos, vec![node(Op::Exp, vec![node(Op::Exp, vec![x0()])])]),
            node(Op::Ln, vec![node(Op::Logistic, vec![node(Op::Cube, vec![x0()])])]),
            node(Op::Ln, vec![x0()]),
        ];
        let mut island: Vec<Ind> = trees
            .iter()
            .map(|t| {
                let mut ind = Ind::evaluated(t.clone(), &view, &cfg);
                ind.error = f64::NAN;
                ind
            })
            .collect();
        let mut g = GpuSearch::new(
            &s,
            false,
            crate::fit::DeviceLoss::Squared,
            true,
            None,
            Some(crate::metrics::ScoreObjective::Squared),
            false,
            std::time::Instant::now(),
            &[],
            None,
            None,
            None,
            2,
        )
        .expect("a device search");
        let mut dispatcher = crate::dispatch::Dispatcher::new(crate::dispatch::Calibration::default())
            .with_mode(crate::dispatch::DispatchMode::Device);
        let mut islands = vec![std::mem::take(&mut island)];
        g.rows_version = 7;
        g.score(&mut islands, &view, &cfg, 0, &mut dispatcher, None).expect("device batch");
        for (k, ind) in islands[0].iter().enumerate() {
            let exact = score_tree(&ind.tree, &view, &cfg);
            assert_eq!(ind.error.to_bits(), exact.to_bits(), "tree {k}");
            assert_eq!(ind.error.is_finite(), k < 3, "tree {k}: {}", ind.error);
            // #500: the CPU check confirms the kept `+inf`, and only that one.
            assert_eq!(ind.inf_rows, (k == 3).then_some(7), "tree {k}");
        }
        let stats = &g.stats[&0];
        assert!(stats.nonfinite >= 3, "{:?}", stats);
        assert!(stats.nonfinite_cpu_finite >= 3, "{:?}", stats);
    }

    /// #640: the device compares the f32 prediction with the threshold, the CPU
    /// the f64 one. A prediction of 1e-46 is a long position in f64 and flat in
    /// f32, so the device sees no entries and scores the trade floor `+inf`
    /// with status 0. The CPU score replaces it before promotion reads it.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_trade_floor_inf_is_checked_before_promotion() {
        if !crate::gpu::probe().available() {
            crate::backend::skip_without_device("skipping GPU test: no usable CUDA device");
            return;
        }
        let n = 300;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let up = i % 2 == 0;
            x.push(vec![if up { 1e-46 } else { -1e-46 }, if up { 1.0 } else { -1.0 }]);
            y.push(if up { 0.003 } else { -0.001 });
        }
        let s = Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None };
        let rows = crate::trading::TradingRows {
            time: (0..n).map(|i| 900.0 * i as f64).collect(),
            group: vec![0; n],
            funding: Vec::new(),
        };
        let slice = crate::data::TradingSlice { rows, ret: s.y.clone() };
        let spec = crate::trading::TradingSpec {
            cost_bps: 1.0,
            min_trades: 5,
            ..Default::default()
        };
        let book = std::sync::Arc::new(crate::trading::FitnessBook::new(&slice, &spec, 900.0).unwrap());
        let cfg = Config {
            fitness: Fitness::LongPnl(book),
            gpu: true,
            dispatch: crate::dispatch::DispatchMode::Device,
            ..Config::default()
        };
        let view = EvalSample::new(&s, &cfg);
        let trees = vec![input(0), constant(-1.0), input(1)];
        let mut island: Vec<Ind> = trees
            .iter()
            .map(|t| {
                let mut ind = Ind::evaluated(t.clone(), &view, &cfg);
                ind.error = f64::NAN;
                ind
            })
            .collect();
        let mut g = GpuSearch::new(
            &s,
            false,
            crate::fit::DeviceLoss::Squared,
            true,
            None,
            Some(crate::metrics::ScoreObjective::LongPnl),
            false,
            std::time::Instant::now(),
            &[],
            None,
            None,
            cfg.fitness.book(),
            2,
        )
        .expect("a device search");
        let mut dispatcher = crate::dispatch::Dispatcher::new(crate::dispatch::Calibration::default())
            .with_mode(crate::dispatch::DispatchMode::Device);
        let mut islands = vec![std::mem::take(&mut island)];
        g.rows_version = 7;
        g.score(&mut islands, &view, &cfg, 0, &mut dispatcher, None).expect("device batch");
        let exact0 = score_tree(&islands[0][0].tree, &view, &cfg);
        assert!(exact0.is_finite(), "the f64 positions meet the floor: {exact0}");
        assert_eq!(islands[0][0].error.to_bits(), exact0.to_bits());
        assert_eq!(islands[0][0].inf_rows, None);
        // Too few entries in f64 as well: the CPU confirms the `+inf`.
        assert_eq!(score_tree(&islands[0][1].tree, &view, &cfg), f64::INFINITY);
        assert_eq!(islands[0][1].error, f64::INFINITY);
        assert_eq!(islands[0][1].inf_rows, Some(7));
        assert!(islands[0][2].error.is_finite());
        let stats = &g.stats[&0];
        assert_eq!(stats.nonfinite, 0, "{:?}", stats);
        assert_eq!(stats.nonfinite_trade_floor, 2, "{:?}", stats);
        assert_eq!(stats.nonfinite_cpu_finite, 1, "{:?}", stats);
        assert_eq!(stats.nonfinite_constant, 1, "{:?}", stats);
        assert_eq!(stats.nonfinite_full, 1, "{:?}", stats);
    }

    /// #1080: `n` rows in 8 groups and four columns: the signal, two wide
    /// uniform ones and one that reaches the `exp` guard on some rows.
    fn device_check_rows(n: usize) -> (Sample, crate::data::TradingSlice) {
        let mut r = crate::flat_bound::row_tests::Rng(17);
        let groups = 8;
        let per = n / groups;
        let mut rows = crate::trading::TradingRows::default();
        let (mut x, mut ret) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let g = (i / per).min(groups - 1);
            rows.group.push(g as u64);
            rows.time.push(1.6e9 + 900.0 * (i - g * per) as f64);
            let signal = r.f() - 0.5;
            let wide = if r.pick(50) == 0 { (r.f() - 0.2) * 900.0 } else { r.f() * 6.0 - 3.0 };
            x.push(vec![signal, r.f() * 4.0 - 2.0, r.f() * 4.0 - 2.0, wide]);
            ret.push(0.004 * signal + 0.003 * (r.f() - 0.5));
        }
        let s = Sample { x, y: ret.clone(), w: Vec::new(), ys: Vec::new(), pairs: None };
        (s, crate::data::TradingSlice { rows, ret })
    }

    /// #1080: the book options of the exactness cases.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum BookOption {
        None,
        XsMean,
        Slippage,
        TrainMeanCash,
    }

    fn device_check_book_of(
        slice: &crate::data::TradingSlice,
        band: f64,
        hold: usize,
        min_trades: usize,
        blocks: usize,
        o: BookOption,
    ) -> crate::trading::FitnessBook {
        use crate::trading::{BandSpec, BandUnits, CashMode, PnlExcess, TradingSpec};
        let spec = TradingSpec {
            cost_bps: 2.0,
            slippage_bps: if o == BookOption::Slippage { 3.5 } else { 0.0 },
            cash_mode: if o == BookOption::TrainMeanCash { CashMode::TrainMean } else { CashMode::Constant },
            pnl_excess: if o == BookOption::XsMean { PnlExcess::XsMean } else { PnlExcess::None },
            min_trades,
            band: BandSpec { units: BandUnits::Score, resolved: band, ..BandSpec::score(band) },
            min_holding: hold,
            ..Default::default()
        };
        crate::trading::FitnessBook::with_blocks(slice, &spec, 900.0, blocks, 1.0).expect("a profitable fixture book")
    }

    #[cfg(feature = "cuda")]
    fn device_check_search(s: &Sample, cfg: &Config) -> GpuSearch {
        // The device scorer refuses a layered book: that search scores squared
        // error and only its check reads the book.
        let book = cfg.fitness.book().filter(|b| !b.has_layer());
        let score = if book.is_some() { crate::metrics::ScoreObjective::LongPnl } else { crate::metrics::ScoreObjective::Squared };
        GpuSearch::new(
            s,
            false,
            crate::fit::DeviceLoss::Squared,
            true,
            None,
            Some(score),
            false,
            std::time::Instant::now(),
            &[],
            None,
            None,
            book,
            2,
        )
        .expect("a device search")
    }

    /// #1080: the trees run through the check of a GPU search as status-2
    /// slots; every slot ends with the error and book signature of
    /// `score_tree_signed`. Returns the generation counters.
    #[cfg(feature = "cuda")]
    fn device_check_run(s: &Sample, book: crate::trading::FitnessBook, trees: &[Node]) -> GpuGenStats {
        let cfg = device_check_cfg(book);
        let mut g = device_check_search(s, &cfg);
        device_check_on(&mut g, s, &cfg, trees)
    }

    #[cfg(feature = "cuda")]
    fn device_check_cfg(book: crate::trading::FitnessBook) -> Config {
        Config {
            fitness: Fitness::LongPnl(std::sync::Arc::new(book)),
            gpu: true,
            dispatch: crate::dispatch::DispatchMode::Device,
            ..Config::default()
        }
    }

    #[cfg(feature = "cuda")]
    fn device_check_on(g: &mut GpuSearch, s: &Sample, cfg: &Config, trees: &[Node]) -> GpuGenStats {
        let view = EvalSample::new(s, cfg);
        let mut island: Vec<Ind> = trees
            .iter()
            .map(|t| {
                let mut ind = Ind::evaluated(t.clone(), &view, cfg);
                ind.error = f64::INFINITY;
                ind.book = None;
                ind
            })
            .collect();
        let slots: Vec<(usize, usize)> = (0..island.len()).map(|j| (0, j)).collect();
        let mut islands = vec![std::mem::take(&mut island)];
        g.check_device_nonfinite(&mut islands, &slots, &[], &view, cfg, 0);
        for (k, ind) in islands[0].iter().enumerate() {
            let (want, sig) = score_tree_signed(&ind.tree, &view, cfg);
            assert_eq!(ind.error.to_bits(), want.to_bits(), "tree {k}: {:?}", ind.tree);
            assert_eq!(ind.book, sig.filter(|_| want.is_finite()), "tree {k}: {:?}", ind.tree);
        }
        g.stats.remove(&0).unwrap_or_default()
    }

    #[cfg(feature = "cuda")]
    fn device_check_trees(count: usize) -> Vec<Node> {
        use crate::flat_bound::row_tests::{tree14, Rng};
        let e = |x: Node| node(Op::Exp, vec![x]);
        let b = |op, x, y| node(op, vec![x, y]);
        let mut trees = vec![
            input(0),
            b(Op::Mul, constant(0.75), input(0)),
            node(Op::Gauss, vec![b(Op::Mul, constant(1e6), input(0))]),
            node(Op::Logistic, vec![b(Op::Sub, input(3), constant(3423.03))]),
            b(Op::Sub, input(1), input(1)),
            e(e(input(0))),
            b(Op::Sub, node(Op::Logistic, vec![b(Op::Sub, e(input(3)), e(input(2)))]), constant(2.0)),
            b(Op::Sub, constant(0.0), b(Op::Mul, e(input(3)), e(input(3)))),
            node(Op::Tanh, vec![b(Op::Div, input(0), b(Op::Sub, input(1), input(1)))]),
            node(Op::If, vec![b(Op::Greater, input(0), constant(0.1)), input(0), constant(-1.0)]),
            b(Op::Min, input(0), b(Op::Max, input(1), constant(0.2))),
            b(Op::Sub, node(Op::Logistic, vec![b(Op::Mul, constant(8.0), input(0))]), constant(0.5)),
            b(Op::Sub, input(0), constant(1e-3)),
            constant(-1.0),
        ];
        let mut r = Rng(0x1080_5eed);
        let named = trees.len();
        while trees.len() < named + count {
            let mut pool = Vec::new();
            let t = tree14(&mut r, 4, 4, &mut pool);
            if crate::flat_bound::rows::compile_check_program(&t, 4).is_some() {
                trees.push(t);
            }
        }
        trees
    }

    /// #1080: every slot the device check settles for a score-unit band book
    /// has the bits of `score_tree` and its book signature: band and hold
    /// pairs, 1, 8 and 48 blocks, three trade floors and the book options
    /// that change the book data. Prints the settled and undecided counts.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_check_settles_the_bits_of_score_tree_for_band_books() {
        if !crate::gpu::probe().available() {
            crate::backend::skip_without_device("skipping GPU test: no usable CUDA device");
            return;
        }
        let small = std::env::var_os("RCSR_UNDER_SANITIZER").is_some();
        let (s, slice) = device_check_rows(if small { 8_192 } else { 90_000 });
        let trees = device_check_trees(if small { 2 } else { 200 });
        let mut cases: Vec<((f64, usize), usize, usize, BookOption)> = Vec::new();
        for pair in [(0.0, 12), (0.0, 24), (0.0, 2), (1e-3, 8)] {
            for blocks in [1, 8] {
                for floor in [0, 1, 64] {
                    cases.push((pair, blocks, floor, BookOption::None));
                }
            }
        }
        for o in [BookOption::XsMean, BookOption::Slippage, BookOption::TrainMeanCash] {
            cases.push(((0.0, 12), 8, 1, o));
        }
        cases.push(((0.0, 12), 48, 1, BookOption::None));
        if small {
            cases.retain(|c| c.0 == (0.0, 12) && c.2 == 1);
        }
        let (mut device, mut undecided, mut full) = (0usize, 0usize, 0usize);
        for ((band, hold), blocks, floor, o) in cases {
            let st = device_check_run(&s, device_check_book_of(&slice, band, hold, floor, blocks, o), &trees);
            println!(
                "band {band} hold {hold} blocks {blocks} min_trades {floor} options {o:?}: device settled {} undecided {} of {} full passes",
                st.nonfinite_device, st.nonfinite_device_undecided, st.nonfinite_full
            );
            assert_eq!(st.nonfinite_device_refused, 0, "{st:?}");
            assert!(st.nonfinite_device > 0, "band {band} hold {hold} blocks {blocks} {o:?}: {st:?}");
            device += st.nonfinite_device;
            undecided += st.nonfinite_device_undecided;
            full += st.nonfinite_full;
        }
        println!("device check: {device} settled, {undecided} undecided, {full} full passes, {} trees per case", trees.len());
    }

    /// #1080: a refused check allocation turns the device check off for the
    /// run: the refusal counts once, every slot takes the pool pass with the
    /// bits of `score_tree`. A run whose plan leaves the check off (the check
    /// terms do not fit beside the others) stays resident, counts one refusal
    /// and ends with the archive of the run with the check on.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_check_refusal_keeps_the_cpu_path() {
        if !crate::gpu::probe().available() {
            crate::backend::skip_without_device("skipping GPU test: no usable CUDA device");
            return;
        }
        let (s, slice) = device_check_rows(8_192);
        let trees = device_check_trees(8);
        let cfg = device_check_cfg(device_check_book_of(&slice, 0.0, 12, 1, 8, BookOption::None));
        let live = device_check_search(&s, &cfg).ev.alloc_report().live_bytes;
        let need = (s.len() * 4 * 8) as u64;
        let mut plan = device_plan_for(&cfg, &s).expect("a device plan");
        plan.budget = live + need / 2;
        let book = cfg.fitness.book();
        let objective = Some(crate::metrics::ScoreObjective::LongPnl);
        let now = run_clock();
        let mut g = GpuSearch::new(&s, false, crate::fit::DeviceLoss::Squared, true, None, objective, false, now, &[], None, Some(&plan), book, 2)
            .expect("the resident rows fit the budget");
        let refused = device_check_on(&mut g, &s, &cfg, &trees);
        println!("refused allocation: {refused:?}");
        assert_eq!((refused.nonfinite_device, refused.nonfinite_device_refused), (0, 1), "{refused:?}");
        assert!(refused.nonfinite_full > 0, "{refused:?}");
        assert_eq!(g.ev.alloc_report().refused_tag, "check_f64");
        assert!(matches!(g.device_check, DeviceCheckState::Off));
        let run = |gpu_memory: Option<u64>| {
            let cfg = Config {
                generations: 6,
                islands: 2,
                pop: 48,
                seed: 11,
                gpu_memory,
                pipeline_depth: 0,
                ops: vec![Op::Add, Op::Sub, Op::Mul, Op::Div, Op::Exp, Op::Tanh, Op::Logistic, Op::Gauss, Op::Square, Op::Neg, Op::Abs, Op::Min, Op::Max],
                ..device_check_cfg(device_check_book_of(&slice, 0.0, 12, 64, 8, BookOption::None))
            };
            run_resumable(&cfg, &s, &s, None, 1, |_| {}).expect("search runs")
        };
        let floor = Config { pop: 48, islands: 2, ..device_check_cfg(device_check_book_of(&slice, 0.0, 12, 64, 8, BookOption::None)) };
        let plan = device_plan_for(&floor, &s).expect("a device plan");
        assert_eq!(plan.check_route, crate::memory::StageRoute::Device);
        let check = plan.terms.check_f64 + plan.terms.check_bits;
        let on = run(None);
        let off = run(Some(plan.required - check / 2));
        let sum = |o: &Outcome, f: fn(&GpuGenStats) -> usize| o.gpu.as_ref().map_or(0, |g| g.generations.iter().map(f).sum::<usize>());
        let (on_device, off_device) = (sum(&on, |g| g.nonfinite_device), sum(&off, |g| g.nonfinite_device));
        let (on_refused, off_refused) = (sum(&on, |g| g.nonfinite_device_refused), sum(&off, |g| g.nonfinite_device_refused));
        println!("check on: {on_device} settled, {on_refused} refused; plan off: {off_device} settled, {off_refused} refused");
        assert!(on_device > 0 && on_refused == 0, "{on_device} {on_refused}");
        assert_eq!((off_device, off_refused), (0, 1));
        assert_eq!(on.archive.hash(), off.archive.hash());
    }

    /// #1080: a position layer that ignores the prediction.
    #[derive(Debug)]
    struct FixedLayer(Vec<f64>);

    impl crate::trading::PositionLayer for FixedLayer {
        fn positions(&self, _pred: &[f64]) -> Vec<f64> {
            self.0.clone()
        }
        fn identity(&self) -> String {
            "fixed positions".to_string()
        }
    }

    /// #1080: a masked book, a layered book and an sd-unit book read more of
    /// a prediction than its planes, so the device check settles none of their
    /// slots, even for a tree that is non-finite on the masked rows or under
    /// the layer, and every value is the bits of `score_tree`.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_check_settles_nothing_for_masked_layered_and_sd_books() {
        use crate::trading::{BandSpec, BandUnits, BookMask, FitnessBook, TradingSpec};
        if !crate::gpu::probe().available() {
            crate::backend::skip_without_device("skipping GPU test: no usable CUDA device");
            return;
        }
        let (mut s, slice) = device_check_rows(8_192);
        let off = |i: usize| i >= 2 * INF_PROBE_ROWS && i % 9 == 4;
        for (i, row) in s.x.iter_mut().enumerate() {
            row[2] = if off(i) { 0.0 } else { 1.0 + row[2].abs() };
        }
        let gap = node(Op::Div, vec![input(0), input(2)]);
        let trees = vec![gap.clone(), node(Op::Add, vec![gap, constant(0.01)]), input(0)];
        let on: Vec<bool> = (0..s.len()).map(|i| !off(i)).collect();
        let spec = TradingSpec { cost_bps: 2.0, min_trades: 1, min_holding: 12, ..Default::default() };
        let masked = FitnessBook::with_segments(&slice, &spec, 900.0, 1, 1.0, &[], Some(BookMask { on: &on, identity: "every ninth row off" }))
            .expect("masked book");
        let plain = TradingSpec { cost_bps: 2.0, min_trades: 1, ..Default::default() };
        let positions: Vec<f64> = (0..s.len()).map(|i| if i % 5 == 0 { f64::MAX } else { f64::MIN }).collect();
        let layered = FitnessBook::with_blocks(&slice, &plain, 900.0, 1, 1.0)
            .and_then(|b| b.with_layer(std::sync::Arc::new(FixedLayer(positions))))
            .expect("layered book");
        let sd = TradingSpec {
            cost_bps: 2.0,
            min_trades: 1,
            min_holding: 12,
            band: BandSpec { units: BandUnits::Sd, multiple: 0.5, resolved: 0.5, ..BandSpec::score(0.5) },
            ..Default::default()
        };
        let sd = FitnessBook::with_blocks(&slice, &sd, 900.0, 1, 1.0).expect("sd book");
        for (name, book) in [("masked", masked), ("layered", layered), ("sd", sd)] {
            let st = device_check_run(&s, book, &trees);
            println!("{name}: {st:?}");
            assert_eq!(st.nonfinite_device, 0, "{name}: {st:?}");
            assert_eq!(st.nonfinite_device_refused, 1, "{name}: {st:?}");
            assert!(st.nonfinite_full > 0, "{name}: {st:?}");
        }
    }

    /// #1080: the device check needs IEEE underflow on every thread, and it
    /// covers only books whose value is a function of the planes.
    #[test]
    fn device_check_is_off_without_gradual_underflow() {
        use crate::trading::{BandSpec, BandUnits, BookMask, FitnessBook, TradingSpec};
        let (s, slice) = device_check_rows(4_096);
        let cfg_of = |b: FitnessBook| Config { fitness: Fitness::LongPnl(std::sync::Arc::new(b)), ..Config::default() };
        let band = device_check_book_of(&slice, 0.0, 12, 500, 8, BookOption::None);
        let cfg = cfg_of(band);
        assert!(device_check_rule(&s, &cfg, true));
        assert!(!device_check_rule(&s, &cfg, false));
        for o in [BookOption::XsMean, BookOption::Slippage, BookOption::TrainMeanCash] {
            assert!(device_check_rule(&s, &cfg_of(device_check_book_of(&slice, 0.0, 12, 1, 8, o)), true), "{o:?}");
        }
        let on: Vec<bool> = (0..s.len()).map(|i| i % 9 != 4).collect();
        let spec = TradingSpec { cost_bps: 2.0, min_holding: 12, ..Default::default() };
        let masked = FitnessBook::with_segments(&slice, &spec, 900.0, 1, 1.0, &[], Some(BookMask { on: &on, identity: "mask" })).unwrap();
        let layered = FitnessBook::with_blocks(&slice, &TradingSpec { cost_bps: 2.0, ..Default::default() }, 900.0, 1, 1.0)
            .and_then(|b| b.with_layer(std::sync::Arc::new(FixedLayer(vec![f64::MIN; s.len()]))))
            .unwrap();
        let sd = TradingSpec {
            cost_bps: 2.0,
            min_holding: 12,
            band: BandSpec { units: BandUnits::Sd, multiple: 0.5, resolved: 0.5, ..BandSpec::score(0.5) },
            ..Default::default()
        };
        let sd = FitnessBook::with_blocks(&slice, &sd, 900.0, 1, 1.0).unwrap();
        let long_hold = device_check_book_of(&slice, 0.0, 33, 1, 1, BookOption::None);
        for (name, book) in [("masked", masked), ("layered", layered), ("sd", sd), ("hold 33", long_hold)] {
            assert!(!device_check_rule(&s, &cfg_of(book), true), "{name}");
        }
        let weighted = Sample { w: vec![1.0; s.len()], ..s.clone() };
        assert!(!device_check_rule(&weighted, &cfg, true));
        assert!(!device_check_rule(&s, &Config::default(), true));
    }

    /// #971: a book sample whose rows `i % 7 == 3` and the last 24 rows have no fit label,
    /// its fit rows and a long/flat book over every row.
    fn label_free_book_rows(n: usize) -> (Sample, Sample, std::sync::Arc<crate::trading::FitnessBook>) {
        let (mut x, mut y, mut fx, mut fy) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut ret = Vec::with_capacity(n);
        for i in 0..n {
            let a = (i as f64 * 0.37).sin();
            let b = ((i * 13) % 101) as f64 / 101.0 - 0.5;
            let label = 0.8 * a - 0.3 * b + 0.05 + 0.01 * (i as f64 * 1.7).cos();
            if i % 7 == 3 || i + 24 >= n {
                y.push(f64::NAN);
            } else {
                y.push(label);
                fx.push(vec![a, b]);
                fy.push(label);
            }
            x.push(vec![a, b]);
            ret.push(0.002 * a + 0.0004 * (i as f64 * 0.91).cos());
        }
        let rows = crate::trading::TradingRows {
            time: (0..n).map(|i| 3600.0 * i as f64).collect(),
            group: vec![0; n],
            funding: Vec::new(),
        };
        let slice = crate::data::TradingSlice { rows, ret };
        let spec = crate::trading::TradingSpec { cost_bps: 2.0, ..Default::default() };
        let book = crate::trading::FitnessBook::new(&slice, &spec, 3600.0).expect("a profitable book");
        (Sample::new(x, y), Sample::new(fx, fy), std::sync::Arc::new(book))
    }

    fn label_free_config(view: &Sample, book: &std::sync::Arc<crate::trading::FitnessBook>) -> Config {
        Config {
            metric: Metric::Squared,
            fit_iters: 8,
            fitness: Fitness::LongPnl(book.clone()),
            fit_view: Some(std::sync::Arc::new(view.clone())),
            gpu: true,
            dispatch: crate::dispatch::DispatchMode::Device,
            fit_strategy: crate::fit::FitStrategy::Gpu,
            fit_admission: crate::fit::FitAdmission::All,
            ..Config::default()
        }
    }

    /// #971: the device fit context holds the fit rows (or the `--fit-rows` draw from them);
    /// a fit view with every scoring row, or none, fits on the scoring context.
    #[test]
    fn device_fit_context_follows_the_fit_view() {
        let (train, view, book) = label_free_book_rows(400);
        let cfg = label_free_config(&view, &book);
        assert_eq!(device_fit_view(&cfg, &train).map(|v| v.len()), Some(view.len()));
        assert_eq!(device_fit_context_rows(&cfg, &train), view.len());
        assert_eq!(device_fit_rows(&cfg, &train), view.len());
        let drawn = Config { fit_rows: 100, ..cfg.clone() };
        assert_eq!(device_fit_context_rows(&drawn, &train), 100);
        assert!(device_fit_indices(&drawn, &train).iter().all(|&i| i < view.len()));
        let none = Config { fit_view: None, ..cfg.clone() };
        assert_eq!(device_fit_view(&none, &train).map(|v| v.len()), None);
        assert_eq!(device_fit_context_rows(&none, &train), 0);
        let every_row = Config { fit_view: Some(std::sync::Arc::new(view.clone())), ..cfg.clone() };
        assert_eq!(device_fit_view(&every_row, &view).map(|v| v.len()), None, "a fit view with every row is the scoring sample");
        assert_eq!(device_fit_context_rows(&every_row, &view), 0);
        let overlap = Config { pipeline_depth: 2, ..cfg.clone() };
        assert!(!pipeline_fit_safe(&overlap, train.len(), false), "the overlap queue fits on the scoring rows");
        assert!(pipeline_fit_safe(&Config { fit_view: None, ..overlap.clone() }, train.len(), false));
        assert!(pipeline_fit_safe(&overlap, view.len(), false));
    }

    /// #971: the device fit runs with a fit view; the slope pair rule keeps a masked device fit on the CPU.
    #[cfg(feature = "cuda")]
    #[test]
    fn long_pnl_blocker_admits_a_fit_view_and_keeps_the_slope_pair_rule() {
        let (train, view, book) = label_free_book_rows(400);
        let cfg = label_free_config(&view, &book);
        assert_eq!(long_pnl_blocker(&cfg, &train), None);
        let slope = Config { metric: Metric::Slope, ..cfg.clone() };
        assert_eq!(long_pnl_blocker(&slope, &train), Some("slope pairs are not the consecutive rows of the device fit sample"));
        let slope_cpu_fit = Config { fit_strategy: crate::fit::FitStrategy::Exact, ..slope };
        assert_eq!(long_pnl_blocker(&slope_cpu_fit, &train), None);
    }

    /// #1244: the device scores a regime-masked book, so the mask adds no blocker to
    /// any configuration; only a masked sd-unit band names its own reason.
    #[cfg(feature = "cuda")]
    #[test]
    fn masked_book_adds_no_long_pnl_blocker() {
        use crate::trading::{BandSpec, BandUnits, BookMask, FitnessBook, TradingRows, TradingSpec};
        let (train, view, plain) = label_free_book_rows(400);
        let n = train.len();
        // The plain book has no cash and no funding, so its excess is the return.
        let slice = crate::data::TradingSlice {
            rows: TradingRows { time: (0..n).map(|i| 3600.0 * i as f64).collect(), group: vec![0; n], funding: Vec::new() },
            ret: plain.excess().to_vec(),
        };
        let on: Vec<bool> = (0..n).map(|i| (i / 25) % 2 == 0).collect();
        let build = |spec: &TradingSpec, masked: bool| {
            let mask = masked.then_some(BookMask { on: &on, identity: "unit" });
            std::sync::Arc::new(FitnessBook::with_segments(&slice, spec, 3600.0, 1, 1.0, &[], mask).expect("a profitable book"))
        };
        let spec = TradingSpec { cost_bps: 2.0, ..Default::default() };
        assert_eq!(build(&spec, false).hash(), plain.hash(), "the rebuild is the plain book");
        let masked = build(&spec, true);
        assert!(masked.is_masked());
        let base = label_free_config(&view, &plain);
        let configs = [
            base.clone(),
            Config { metric: Metric::Slope, ..base.clone() },
            Config { metric: Metric::Slope, fit_strategy: crate::fit::FitStrategy::Exact, ..base.clone() },
            Config { fit_view: None, ..base.clone() },
            Config { fit_view: None, metric: Metric::Median, ..base.clone() },
            Config { fit_view: None, fit_rows: 100, fit_strategy: crate::fit::FitStrategy::Exact, ..base.clone() },
            Config { fit_view: None, fit_rows: 100, ..base.clone() },
            Config { fit_view: None, predictor_samples: Some(40), ..base.clone() },
            Config { gpu: false, dispatch: crate::dispatch::DispatchMode::Auto, ..base.clone() },
        ];
        for (k, cfg) in configs.iter().enumerate() {
            let with = |b: &std::sync::Arc<FitnessBook>| Config { fitness: Fitness::LongPnl(b.clone()), ..cfg.clone() };
            for rows in [&train, &view] {
                assert_eq!(long_pnl_blocker(&with(&masked), rows), long_pnl_blocker(&with(&plain), rows), "config {k}, {} rows", rows.len());
                assert_eq!(gpu_blocker(&with(&masked), rows), gpu_blocker(&with(&plain), rows), "config {k}, {} rows", rows.len());
            }
        }
        let band = |units: BandUnits, hold: usize| TradingSpec {
            band: BandSpec { units, resolved: if units == BandUnits::Score { 0.3 } else { 0.0 }, ..BandSpec::score(0.3) },
            min_holding: hold,
            ..spec.clone()
        };
        let with = |b: std::sync::Arc<FitnessBook>| Config { fitness: Fitness::LongPnl(b), ..base.clone() };
        assert_eq!(long_pnl_blocker(&with(build(&band(BandUnits::Score, 12), true)), &train), None);
        assert_eq!(long_pnl_blocker(&with(build(&band(BandUnits::Sd, 12), false)), &train), None);
        assert_eq!(long_pnl_blocker(&with(build(&band(BandUnits::Sd, 12), true)), &train), Some(crate::gpu::LONG_PNL_MASKED_SD));
    }

    /// #971: with a fit view the device fits the CPU fit rows: the whole view, or the
    /// `--fit-rows` draw from it, and the constants equal the CPU fit on those rows.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_fit_on_a_fit_view_equals_the_cpu_fit_on_the_fit_rows() {
        if !crate::gpu::probe().available() {
            crate::backend::skip_without_device("skipping GPU test: no usable CUDA device");
            return;
        }
        let (train, view, book) = label_free_book_rows(3_000);
        let base = label_free_config(&view, &book);
        let trees = vec![
            node(Op::Add, vec![node(Op::Mul, vec![constant(0.3), input(0)]), node(Op::Mul, vec![constant(0.2), input(1)]), constant(0.1)]),
            node(
                Op::Add,
                vec![
                    node(Op::Mul, vec![constant(0.5), node(Op::Mul, vec![input(0), input(1)])]),
                    node(Op::Mul, vec![constant(0.4), node(Op::Sin, vec![input(0)])]),
                    constant(-0.2),
                ],
            ),
        ];
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
        let shape = |t: &Node| {
            fn zero(n: &Node) -> Node {
                let mut out = n.clone();
                if out.op == Op::Const {
                    out.val = 0.0;
                }
                out.kids = n.kids.iter().map(zero).collect();
                out
            }
            expr::structural_hash(&zero(t))
        };
        let consts = |t: &Node| {
            fn walk(n: &Node, out: &mut Vec<f64>) {
                if n.op == Op::Const {
                    out.push(n.val);
                }
                n.kids.iter().for_each(|k| walk(k, out));
            }
            let mut out = Vec::new();
            walk(t, &mut out);
            out
        };
        for fit_rows in [0usize, 700] {
            let cfg = Config { fit_rows, ..base.clone() };
            let rows = if fit_subsample_on_device(&cfg, &train) { device_fit_indices(&cfg, &train) } else { Vec::new() };
            assert_eq!(rows.len(), fit_rows);
            let mut g = GpuSearch::new(
                &train,
                true,
                crate::fit::DeviceLoss::Squared,
                true,
                None,
                Some(crate::metrics::ScoreObjective::LongPnl),
                false,
                run_clock(),
                &rows,
                device_fit_view(&cfg, &train),
                None,
                cfg.fitness.book(),
                2,
            )
            .expect("a device search");
            let cpu_rows = fit_for_generation(&cfg, &train, 0).unwrap_or_else(|| view.clone());
            let sub = g.fit_sub.as_ref().expect("the fit rows have their own context");
            assert_eq!(bits(&sub.sample.y), bits(&cpu_rows.y), "fit_rows {fit_rows}");
            assert!(sub.sample.x.iter().zip(&cpu_rows.x).all(|(a, b)| bits(a) == bits(b)));
            assert!(sub.sample.y.iter().all(|v| v.is_finite()));
            assert_eq!(sub.hash, (fit_rows > 0).then(|| fit_subsample_record(&cfg, &train).unwrap().1));
            let mut islands = vec![trees.iter().map(|t| Ind::pending(t.clone(), &cfg)).collect::<Vec<_>>()];
            let admitted: Vec<(usize, usize)> = (0..trees.len()).map(|j| (0, j)).collect();
            let mut dispatcher = crate::dispatch::Dispatcher::new(crate::dispatch::Calibration::default())
                .with_mode(crate::dispatch::DispatchMode::Device);
            g.fit_pending(&mut islands, &admitted, &train, &cfg, 0, &mut dispatcher);
            assert_eq!(g.fit_gpu, trees.len(), "fit_rows {fit_rows}: {:?}", g.fit_fallback_by_cause);
            let stats = g.run_stats();
            assert_eq!((stats.fit_rows, stats.score_rows), (cpu_rows.len(), train.len()));
            let plain = Config { fit_view: None, fit_rows: 0, ..cfg.clone() };
            for (k, t) in trees.iter().enumerate() {
                let mut cpu = expr::simplify(t);
                fit_constants(&mut cpu, &plain, &cpu_rows, &cpu_rows).expect("the CPU fit");
                let cpu = expr::simplify(&cpu);
                let device = &islands[0][k].tree;
                assert_eq!(shape(device), shape(&cpu), "tree {k}");
                for (d, c) in consts(device).iter().zip(consts(&cpu)) {
                    assert!((d - c).abs() <= 1e-5 * (1.0 + c.abs()), "fit_rows {fit_rows} tree {k}: device {d} vs CPU {c}");
                }
            }
        }
    }

    /// #895: wherever the interval bound fires, the exact CPU score is `+inf`,
    /// so the shortcut returns what the full pass returns. Checked on the
    /// scalar and the column view, one and four blocks, several thresholds.
    #[test]
    fn flat_bound_rule_matches_score_tree() {
        let un = |op: Op, a: Node| node(op, vec![a]);
        let bin = |op: Op, a: Node, b: Node| node(op, vec![a, b]);
        let flat_trees = vec![
            un(Op::Gauss, bin(Op::Mul, constant(1e6), input(0))),
            un(Op::Logistic, bin(Op::Sub, input(0), constant(3423.03))),
            un(Op::Exp, bin(Op::Sub, input(0), constant(1e6))),
            bin(Op::Mul, constant(-0.0034), un(Op::Exp, input(0))),
            bin(Op::Sub, input(0), input(0)),
            un(Op::Tanh, bin(Op::Sub, input(0), input(0))),
            bin(Op::Div, input(0), input(0)),
            constant(-1.0),
            bin(Op::Div, constant(1.0), constant(0.0)),
            bin(Op::Add, input(1), input(0)),
        ];
        let open_trees = vec![
            input(0),
            un(Op::Gauss, input(0)),
            bin(Op::Mul, constant(2.0), input(0)),
            un(Op::Exp, input(0)),
            un(Op::Logistic, input(0)),
            un(Op::Ln, input(0)),
        ];
        let mut fired = 0;
        for threshold in [0.0, 1e-30, 0.5, -1e-30] {
            for min_trades in [1usize, 5] {
                for blocks in [1usize, 4] {
                    let (s, cfg) = flat_book_fixture(threshold, min_trades, blocks);
                    let rule = flat_bound_rule(&s, &cfg, true);
                    assert_eq!(rule, Some(threshold));
                    let columns = EvalSample::new(&s, &cfg);
                    let scalar = EvalSample { sample: &s, cols: None };
                    for (view, from_columns) in [(&columns, true), (&scalar, false)] {
                        let pieces = if from_columns {
                            crate::flat_bound::ColumnPieces::from_columns(view.cols.as_ref().unwrap())
                        } else {
                            crate::flat_bound::ColumnPieces::from_rows(&s.x)
                        };
                        for tree in flat_trees.iter().chain(&open_trees) {
                            if crate::flat_bound::flat(tree, &pieces, threshold) {
                                fired += 1;
                                let exact = score_tree(tree, view, &cfg);
                                assert_eq!(exact.to_bits(), f64::INFINITY.to_bits(), "{tree:?} threshold={threshold:e}");
                            }
                        }
                    }
                }
            }
        }
        assert!(fired >= 150, "the bound fires on the planted flat trees: {fired}");
        let (s, cfg) = flat_book_fixture(1e-30, 0, 1);
        assert_eq!(flat_bound_rule(&s, &cfg, true), None, "a flat book scores 1 with --min-trades 0");
        let (s, cfg) = flat_book_fixture(1e-30, 1, 1);
        assert_eq!(flat_bound_rule(&s, &cfg, false), None, "a thread with flush-to-zero turns the rule off");
        let metric = Config { fitness: Fitness::Metric, ..cfg.clone() };
        assert_eq!(flat_bound_rule(&s, &metric, true), None, "no book, no rule");
        let mut multi = s.clone();
        multi.ys = vec![s.y.clone(), s.y.clone()];
        assert_eq!(flat_bound_rule(&multi, &cfg, true), None, "a multi-output sample");
        let short = Sample { x: s.x[..10].to_vec(), y: s.y[..10].to_vec(), ..s.clone() };
        assert_eq!(flat_bound_rule(&short, &cfg, true), None, "a sample the book does not cover");
    }

    /// #895: the device check settles a tree whose f64 predictions cannot
    /// exceed the threshold by the interval bound, and still runs the full
    /// pass for a floor slot whose f32 and f64 positions differ (#640).
    #[cfg(feature = "cuda")]
    #[test]
    fn device_inf_check_settles_flat_trees_by_bound() {
        if !crate::gpu::probe().available() {
            crate::backend::skip_without_device("skipping GPU test: no usable CUDA device");
            return;
        }
        let n = 300;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let up = i % 2 == 0;
            x.push(vec![if up { 0.5 + 1e-12 } else { -1.0 }, if up { 1.0 } else { -1.0 }]);
            y.push(if up { 0.003 } else { -0.001 });
        }
        let s = Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None };
        let rows = crate::trading::TradingRows {
            time: (0..n).map(|i| 900.0 * i as f64).collect(),
            group: vec![0; n],
            funding: Vec::new(),
        };
        let slice = crate::data::TradingSlice { rows, ret: s.y.clone() };
        let spec = crate::trading::TradingSpec {
            cost_bps: 1.0,
            min_trades: 5,
            threshold: 0.5,
            ..Default::default()
        };
        let book = std::sync::Arc::new(crate::trading::FitnessBook::new(&slice, &spec, 900.0).unwrap());
        let cfg = Config {
            fitness: Fitness::LongPnl(book),
            gpu: true,
            dispatch: crate::dispatch::DispatchMode::Device,
            ..Config::default()
        };
        let view = EvalSample::new(&s, &cfg);
        let flat_tree = node(Op::Gauss, vec![node(Op::Mul, vec![constant(1e6), input(1)])]);
        let trees = vec![flat_tree, input(0)];
        let mut island: Vec<Ind> = trees
            .iter()
            .map(|t| {
                let mut ind = Ind::evaluated(t.clone(), &view, &cfg);
                ind.error = f64::NAN;
                ind
            })
            .collect();
        let mut g = GpuSearch::new(
            &s,
            false,
            crate::fit::DeviceLoss::Squared,
            true,
            None,
            Some(crate::metrics::ScoreObjective::LongPnl),
            false,
            run_clock(),
            &[],
            None,
            None,
            cfg.fitness.book(),
            2,
        )
        .expect("a device search");
        let mut dispatcher = crate::dispatch::Dispatcher::new(crate::dispatch::Calibration::default())
            .with_mode(crate::dispatch::DispatchMode::Device);
        let mut islands = vec![std::mem::take(&mut island)];
        g.rows_version = 7;
        g.score(&mut islands, &view, &cfg, 0, &mut dispatcher, None).expect("device batch");
        let stats = &g.stats[&0];
        assert_eq!(stats.nonfinite_bound, 1, "{:?}", stats);
        assert_eq!(stats.nonfinite_trade_floor, 2, "{:?}", stats);
        assert_eq!(stats.nonfinite_full, 1, "only the f32/f64 flip slot needs a pass: {:?}", stats);
        assert_eq!(stats.nonfinite_cpu_finite, 1, "{:?}", stats);
        assert_eq!(islands[0][0].error, f64::INFINITY);
        assert_eq!(islands[0][0].inf_rows, Some(7));
        let exact = score_tree(&islands[0][1].tree, &view, &cfg);
        assert!(exact.is_finite(), "the f64 positions meet the floor: {exact}");
        assert_eq!(islands[0][1].error.to_bits(), exact.to_bits());
        assert_eq!(islands[0][1].inf_rows, None);
        let ledger = g.ledger.eval_check();
        assert_eq!((ledger.bound_flat, ledger.full_passes), (1, 1), "{ledger:?}");
        assert_eq!(score_tree(&islands[0][0].tree, &view, &cfg), f64::INFINITY);
    }

    /// #896: a sample of 40,000 rows with a column of finite values, a flat
    /// column and columns that are non-finite at one row each.
    fn checked_fixture(min_trades: usize, blocks: usize, book: bool) -> (Sample, Config) {
        let n = 40_000;
        let x: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                vec![
                    ((i * 7919) % 1000) as f64 / 1000.0 - 0.5,
                    -1.0,
                    if i == 0 { f64::NAN } else { 0.3 },
                    if i == 20_000 { f64::NAN } else { 0.3 },
                    if i == n - 1 { f64::NAN } else { 0.3 },
                    if i == 25_000 { 7.0 } else { 0.3 },
                ]
            })
            .collect();
        let y: Vec<f64> = x.iter().map(|r| 0.01 * r[0]).collect();
        let s = Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None };
        if !book {
            return (s, Config { metric: crate::metrics::Metric::Squared, ..Config::default() });
        }
        let rows = crate::trading::TradingRows {
            time: (0..n).map(|i| 900.0 * i as f64).collect(),
            group: vec![0; n],
            funding: Vec::new(),
        };
        let slice = crate::data::TradingSlice { rows, ret: s.y.clone() };
        let spec = crate::trading::TradingSpec { cost_bps: 1.0, min_trades, ..Default::default() };
        let book = crate::trading::FitnessBook::with_blocks(&slice, &spec, 900.0, blocks, 1.0).unwrap();
        (s, Config { fitness: Fitness::LongPnl(std::sync::Arc::new(book)), ..Config::default() })
    }

    /// #896: `score_tree_checked` returns the bits of `score_tree`: for long
    /// and finite trees, flat trees with `--min-trades` 1 and 0, trees that are
    /// non-finite at the first, a middle and the last row, a status-2 shape, a
    /// 4-block book and the squared metric. It stops at the first non-finite
    /// chunk and skips the book for a flat pass.
    #[test]
    fn checked_score_matches_score_tree() {
        let un = |op: Op, a: Node| node(op, vec![a]);
        let rows = 40_000usize;
        let stop = |row: usize| (((row / CHECK_CHUNK) + 1) * CHECK_CHUNK).min(rows) as u64;
        // (tree, row of the first non-finite value)
        let trees: Vec<(Node, Option<usize>)> = vec![
            (input(0), None),
            (un(Op::Logistic, input(0)), None),
            (un(Op::Exp, un(Op::Exp, input(0))), None),
            (input(1), None),
            (constant(-1.0), None),
            (input(2), Some(0)),
            (input(3), Some(20_000)),
            (input(4), Some(rows - 1)),
            (un(Op::Exp, un(Op::Exp, input(5))), Some(25_000)),
            (node(Op::Div, vec![input(0), constant(0.0)]), Some(0)),
        ];
        let cases = [(1usize, 1usize, true), (0, 1, true), (5, 4, true), (1, 1, false)];
        let (mut early, mut no_book, mut full) = (0, 0, 0);
        for (min_trades, blocks, book) in cases {
            let (s, cfg) = checked_fixture(min_trades, blocks, book);
            let view = EvalSample::new(&s, &cfg);
            let scalar = EvalSample { sample: &s, cols: None };
            for (tree, first_bad) in &trees {
                let exact = score_tree(tree, &view, &cfg);
                let (got, work) = score_tree_checked_work(tree, &view, &cfg);
                assert_eq!(got.to_bits(), exact.to_bits(), "{tree:?} min_trades={min_trades} blocks={blocks} book={book}");
                assert_eq!(score_tree_checked(tree, &view, &cfg).to_bits(), exact.to_bits());
                assert_eq!(score_tree_checked(tree, &scalar, &cfg).to_bits(), score_tree(tree, &scalar, &cfg).to_bits());
                match first_bad {
                    Some(row) => {
                        assert_eq!(got, f64::INFINITY);
                        assert_eq!(work, CheckWork { early: 1, early_rows: stop(*row), no_book: 0 }, "{tree:?}");
                        early += 1;
                    }
                    None => {
                        assert_eq!((work.early, work.early_rows), (0, 0), "{tree:?}");
                        no_book += work.no_book;
                        full += (work.no_book == 0) as u64;
                        let flat = matches!(tree.op, Op::Const) || tree.op == Op::Input && tree.val == 1.0;
                        assert_eq!(work.no_book == 1, flat && book && min_trades >= 1, "{tree:?} {min_trades} {book}");
                    }
                }
            }
        }
        assert_eq!((early, no_book), (20, 4), "full passes: {full}");
        let (s, cfg) = checked_fixture(1, 1, true);
        let view = EvalSample::new(&s, &cfg);
        let long = score_tree(&input(0), &view, &cfg);
        assert!(long.is_finite(), "a long tree scores finite: {long}");
        let weighted = Sample { w: vec![1.0; s.len()], ..s.clone() };
        let view = EvalSample::new(&weighted, &cfg);
        let (got, work) = score_tree_checked_work(&input(2), &view, &cfg);
        assert_eq!((got.to_bits(), work), (score_tree(&input(2), &view, &cfg).to_bits(), CheckWork::default()), "weights take score_tree");
    }

    /// #896: a sample whose `x` has one row more than `y` is not modelled by the
    /// checked pass: both paths give `+inf`.
    #[test]
    fn checked_score_takes_score_tree_when_x_and_y_differ() {
        let (s, cfg) = checked_fixture(1, 1, false);
        let mut x = s.x.clone();
        x.push(x[0].clone());
        let odd = Sample { x, ..s.clone() };
        assert_eq!(odd.x.len(), 40_001);
        assert_eq!(odd.y.len(), 40_000);
        let view = EvalSample::new(&odd, &cfg);
        let tree = input(0);
        assert_eq!(score_tree(&tree, &view, &cfg), f64::INFINITY);
        let (got, work) = score_tree_checked_work(&tree, &view, &cfg);
        assert_eq!(got.to_bits(), f64::INFINITY.to_bits());
        assert_eq!(work, CheckWork::default());
    }

    /// #1244: under a regime mask a non-finite prediction outside the mask
    /// decides nothing: the prefix probe and the checked pass read the rows
    /// inside the mask only, and give the bits of `score_tree`.
    #[test]
    fn masked_nonfinite_checks_read_the_rows_inside_the_mask() {
        let (s, plain) = checked_fixture(1, 1, true);
        let n = s.len();
        let on: Vec<bool> = (0..n).map(|i| !(i < 10 || (19_990..20_010).contains(&i) || i == n - 1)).collect();
        let slice = crate::data::TradingSlice {
            rows: crate::trading::TradingRows { time: (0..n).map(|i| 900.0 * i as f64).collect(), group: vec![0; n], funding: Vec::new() },
            ret: s.y.clone(),
        };
        let spec = crate::trading::TradingSpec { cost_bps: 1.0, min_trades: 1, ..Default::default() };
        let mask = crate::trading::BookMask { on: &on, identity: "unit" };
        let book = crate::trading::FitnessBook::with_segments(&slice, &spec, 900.0, 1, 1.0, &[], Some(mask)).unwrap();
        let cfg = Config { fitness: Fitness::LongPnl(std::sync::Arc::new(book)), ..plain };
        let view = EvalSample::new(&s, &cfg);
        let un = |op: Op, a: Node| node(op, vec![a]);
        // Non-finite at rows 0, 20,000 and the last row, each outside the mask.
        for tree in [input(2), input(3), input(4)] {
            let exact = score_tree(&tree, &view, &cfg);
            assert!(exact.is_finite(), "{tree:?}: {exact}");
            assert_eq!(nonfinite_prefix(&tree, &view, &cfg), Some(false), "{tree:?}");
            assert!(!prefix_is_non_finite(&tree, &view, &cfg), "{tree:?}");
            let (got, work) = score_tree_checked_work(&tree, &view, &cfg);
            assert_eq!(got.to_bits(), exact.to_bits(), "{tree:?}");
            assert_eq!(work, CheckWork::default(), "{tree:?}");
        }
        // Non-finite inside the mask: in the prefix, and at row 25,000.
        let ln = un(Op::Ln, input(0));
        assert_eq!(nonfinite_prefix(&ln, &view, &cfg), Some(true));
        assert_eq!(score_tree(&ln, &view, &cfg), f64::INFINITY);
        let late = un(Op::Exp, un(Op::Exp, input(5)));
        assert_eq!(nonfinite_prefix(&late, &view, &cfg), Some(false));
        assert_eq!(score_tree(&late, &view, &cfg), f64::INFINITY);
        let (got, work) = score_tree_checked_work(&late, &view, &cfg);
        assert_eq!((got, work.early), (f64::INFINITY, 1));
    }

    /// A run clock for the device searches built in tests (a clock read inside a
    /// gate test body is refused by `test_hygiene`).
    #[cfg(feature = "cuda")]
    fn run_clock() -> std::time::Instant {
        std::time::Instant::now()
    }

    /// #854: the CPU check of a device `+inf` reads the run's column view. It
    /// builds none of its own, for a status-2 slot and a trade-floor slot alike.
    #[cfg(feature = "cuda")]
    #[test]
    fn device_check_uses_the_run_view() {
        if !crate::gpu::probe().available() {
            crate::backend::skip_without_device("skipping GPU test: no usable CUDA device");
            return;
        }
        let n = 300;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let up = i % 2 == 0;
            x.push(vec![if up { 1e-46 } else { -1e-46 }, if up { 1.0 } else { -1.0 }]);
            y.push(if up { 0.003 } else { -0.001 });
        }
        let s = Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None };
        let rows = crate::trading::TradingRows {
            time: (0..n).map(|i| 900.0 * i as f64).collect(),
            group: vec![0; n],
            funding: Vec::new(),
        };
        let slice = crate::data::TradingSlice { rows, ret: s.y.clone() };
        let spec = crate::trading::TradingSpec {
            cost_bps: 1.0,
            min_trades: 5,
            ..Default::default()
        };
        let book = std::sync::Arc::new(crate::trading::FitnessBook::new(&slice, &spec, 900.0).unwrap());
        let cfg = Config {
            fitness: Fitness::LongPnl(book),
            gpu: true,
            dispatch: crate::dispatch::DispatchMode::Device,
            ..Config::default()
        };
        let view = EvalSample::new(&s, &cfg);
        assert!(view.cols.is_some(), "the run view is a column view");
        let overflow = (0..4).fold(input(1), |t, _| node(Op::Exp, vec![t]));
        let trees = vec![input(0), constant(-1.0), overflow];
        let mut island: Vec<Ind> = trees
            .iter()
            .map(|t| {
                let mut ind = Ind::evaluated(t.clone(), &view, &cfg);
                ind.error = f64::NAN;
                ind
            })
            .collect();
        let mut g = GpuSearch::new(
            &s,
            false,
            crate::fit::DeviceLoss::Squared,
            true,
            None,
            Some(crate::metrics::ScoreObjective::LongPnl),
            false,
            run_clock(),
            &[],
            None,
            None,
            cfg.fitness.book(),
            2,
        )
        .expect("a device search");
        let mut dispatcher = crate::dispatch::Dispatcher::new(crate::dispatch::Calibration::default())
            .with_mode(crate::dispatch::DispatchMode::Device);
        let mut islands = vec![std::mem::take(&mut island)];
        reset_transpose_count();
        g.score(&mut islands, &view, &cfg, 0, &mut dispatcher, None).expect("device batch");
        let stats = &g.stats[&0];
        assert!(stats.nonfinite >= 1, "a status-2 slot is checked: {:?}", stats);
        assert!(stats.nonfinite_trade_floor >= 1, "a floor slot is checked: {:?}", stats);
        assert!(stats.nonfinite_full >= 1, "a full pass ran: {:?}", stats);
        assert_eq!(transpose_count(), 0, "{:?}", stats);
        let exact = score_tree(&islands[0][0].tree, &view, &cfg);
        assert_eq!(islands[0][0].error.to_bits(), exact.to_bits());
    }

    /// #856: a long/flat book over 300 rows of one group with the given floor,
    /// threshold and block count, and the sample it scores.
    fn flat_book_fixture(threshold: f64, min_trades: usize, blocks: usize) -> (Sample, Config) {
        let n = 300;
        let x: Vec<Vec<f64>> = (0..n).map(|i| vec![if i % 2 == 0 { 1.0 } else { -1.0 }]).collect();
        let y: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.003 } else { -0.001 }).collect();
        let s = Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None };
        let rows = crate::trading::TradingRows {
            time: (0..n).map(|i| 900.0 * i as f64).collect(),
            group: vec![0; n],
            funding: Vec::new(),
        };
        let slice = crate::data::TradingSlice { rows, ret: s.y.clone() };
        let spec = crate::trading::TradingSpec {
            cost_bps: 1.0,
            min_trades,
            threshold,
            ..Default::default()
        };
        let book = crate::trading::FitnessBook::with_blocks(&slice, &spec, 900.0, blocks, 1.0).unwrap();
        let cfg = Config { fitness: Fitness::LongPnl(std::sync::Arc::new(book)), ..Config::default() };
        (s, cfg)
    }

    fn next_up(v: f64) -> f64 {
        f64::from_bits(v.to_bits() + 1)
    }

    /// #856: wherever the rule fires, the exact CPU score is `+inf`, so the
    /// shortcut returns what the full pass returns. Checked on the scalar and
    /// the column view, one and four blocks, and at the edge values: a
    /// subnormal, the 1e30 limit and a value exactly at the threshold.
    #[test]
    fn flat_constant_needs_no_pass() {
        let values = [
            -1.0,
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -5e-324,
            5e-324,
            1e-300,
            1.0,
            -1e30,
            1e30,
            next_up(1e30),
            -f64::MAX,
            f64::MAX,
            1e-30,
            next_up(1e-30),
            -1e-30,
        ];
        let mut fired = 0;
        for threshold in [0.0, 1e-30, -1e-30, 1e30, -1e30] {
            for min_trades in [1usize, 5] {
                for blocks in [1usize, 4] {
                    let (s, cfg) = flat_book_fixture(threshold, min_trades, blocks);
                    let columns = EvalSample::new(&s, &cfg);
                    let scalar = EvalSample { sample: &s, cols: None };
                    for v in values {
                        let tree = constant(v);
                        let floored = constant_is_floored(&tree, &s, &cfg);
                        let expect = !v.is_finite() || !(v > threshold);
                        assert_eq!(floored, expect, "v={v:e} threshold={threshold:e}");
                        if floored {
                            fired += 1;
                            for view in [&columns, &scalar] {
                                let score = score_tree(&tree, view, &cfg);
                                assert_eq!(score, f64::INFINITY, "v={v:e} threshold={threshold:e} blocks={blocks}");
                            }
                        }
                    }
                }
            }
        }
        assert!(fired > 100, "{fired}");
        let (s, cfg) = flat_book_fixture(1e-30, 1, 1);
        assert!(constant_is_floored(&constant(1e-30), &s, &cfg), "exactly at the threshold");
        assert!(!constant_is_floored(&constant(next_up(1e-30)), &s, &cfg), "one ulp above it");
        assert!(constant_is_floored(&constant(5e-324), &s, &cfg), "a positive subnormal is below 1e-30");
        let (zero, zcfg) = flat_book_fixture(0.0, 1, 1);
        assert!(!constant_is_floored(&constant(5e-324), &zero, &zcfg), "a positive subnormal is above 0");
    }

    /// #856: the rule is off without a trade floor, with a metric fitness, for
    /// anything but a bare constant and for a multi-output sample.
    #[test]
    fn flat_constant_rule_stays_off_outside_its_proof() {
        let (s, floorless) = flat_book_fixture(0.0, 0, 1);
        assert!(!constant_is_floored(&constant(-1.0), &s, &floorless));
        assert!(score_tree(&constant(-1.0), &EvalSample::new(&s, &floorless), &floorless).is_finite());
        let (_, cfg) = flat_book_fixture(0.0, 1, 1);
        let product = node(Op::Mul, vec![constant(-1.0), input(0)]);
        assert!(!constant_is_floored(&product, &s, &cfg));
        assert!(!constant_is_floored(&input(0), &s, &cfg));
        let metric = Config::default();
        assert!(!constant_is_floored(&constant(-1.0), &s, &metric));
        let multi = Sample { ys: vec![s.y.clone(), s.y.clone()], ..s.clone() };
        assert!(multi.is_multi());
        assert!(!constant_is_floored(&constant(-1.0), &multi, &cfg));
    }

    #[cfg(feature = "cuda")]
    fn bare() -> Node {
        node(Op::Cos, vec![node(Op::Exp, vec![node(Op::Exp, vec![input(0)])])])
    }

    #[cfg(feature = "cuda")]
    fn with_constant() -> Node {
        node(Op::Mul, vec![constant(0.5), bare()])
    }

    /// #857: a squared run on the device with `--fit-strategy gpu`. One island of
    /// 40 candidates: slot 0 is `cos(exp(exp(x0)))` (with a constant factor 0.5 when it must be
    /// promotable; a factor 1 is simplified away), which the f32 program
    /// overflows on the large rows (device `+inf`, status 2) but the f64 score
    /// of the data it reproduces is finite and best; slots 1..40 are `1e6 * x0`.
    /// Returns the search, the islands after `score`, the sample view's config
    /// and the number of fillers whose constant the device fit changed.
    #[cfg(feature = "cuda")]
    fn overflow_island_after_score(admission: crate::fit::FitAdmission, special: Node) -> (GpuSearch, Vec<Vec<Ind>>, Config, usize) {
        let n = 300;
        let x: Vec<Vec<f64>> = (0..n).map(|i| vec![5.0 * i as f64 / (n - 1) as f64]).collect();
        let y: Vec<f64> = x.iter().map(|r| eval(&special, r)).collect();
        let s = Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None };
        let cfg = Config {
            gpu: true,
            dispatch: crate::dispatch::DispatchMode::Device,
            fit_strategy: crate::fit::FitStrategy::Gpu,
            fit_iters: 3,
            fit_admission: admission,
            ..Config::default()
        };
        let view = EvalSample::new(&s, &cfg);
        let filler = || node(Op::Mul, vec![constant(1e6), input(0)]);
        let mut island: Vec<Ind> = std::iter::once(special.clone())
            .chain((1..40).map(|_| filler()))
            .map(|t| {
                let mut ind = Ind::evaluated(t, &view, &cfg);
                ind.error = f64::NAN;
                ind
            })
            .collect();
        for (k, ind) in island.iter_mut().enumerate().skip(1) {
            // Distinct trees keep the fillers apart; the value is irrelevant.
            ind.tree = node(Op::Mul, vec![constant(1e6 + k as f64), input(0)]);
        }
        let mut g = GpuSearch::new(
            &s,
            true,
            crate::fit::DeviceLoss::Squared,
            true,
            None,
            Some(crate::metrics::ScoreObjective::Squared),
            false,
            std::time::Instant::now(),
            &[],
            None,
            None,
            None,
            2,
        )
        .expect("a device search");
        let mut dispatcher = crate::dispatch::Dispatcher::new(crate::dispatch::Calibration::default())
            .with_mode(crate::dispatch::DispatchMode::Device);
        let mut islands = vec![island];
        g.rows_version = 3;
        g.score(&mut islands, &view, &cfg, 0, &mut dispatcher, None).expect("device batch");
        let changed = islands[0]
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(k, ind)| ind.tree != node(Op::Mul, vec![constant(1e6 + *k as f64), input(0)]))
            .count();
        let exact = score_tree(&islands[0][0].tree, &view, &cfg);
        assert_eq!(islands[0][0].error.to_bits(), exact.to_bits(), "the overflow slot holds its CPU score");
        assert!(islands[0][0].error.is_finite(), "{}", islands[0][0].error);
        assert!(g.stats[&0].nonfinite >= 1, "{:?}", g.stats[&0]);
        (g, islands, cfg, changed)
    }

    /// #857: narrow admission promotes by the checked screening errors. The
    /// overflow slot is finite and best on the CPU, so it takes one of the 32
    /// admission slots and only 31 fillers are fitted. Unchecked, its device
    /// `+inf` would rank it last and 32 fillers would be fitted.
    #[cfg(feature = "cuda")]
    #[test]
    fn narrow_admission_checks_before_promotion() {
        if !crate::gpu::probe().available() {
            crate::backend::skip_without_device("skipping GPU test: no usable CUDA device");
            return;
        }
        let (g, _, _, changed) = overflow_island_after_score(crate::fit::FitAdmission::Screened, with_constant());
        assert_eq!(changed, 31, "{:?}", g.stats[&0]);
    }

    /// #857: wide admission fits every candidate with constants and runs the
    /// check of the screening batch beside the fit. The scores are the CPU ones
    /// and every filler is fitted.
    #[cfg(feature = "cuda")]
    #[test]
    fn wide_admission_overlaps_the_check_and_keeps_the_scores() {
        if !crate::gpu::probe().available() {
            crate::backend::skip_without_device("skipping GPU test: no usable CUDA device");
            return;
        }
        let (g, islands, _, changed) = overflow_island_after_score(crate::fit::FitAdmission::All, bare());
        assert_eq!(changed, 39, "{:?}", g.stats[&0]);
        assert_eq!(islands[0][0].inf_rows, None, "a finite CPU score is not a confirmed +inf");
        assert!(g.deferred_check.is_none() && !g.defer_check);
    }

    #[test]
    fn fit_rows_default_applies_above_threshold() {
        let above = DEFAULT_FIT_ROWS_ABOVE + 1;
        assert_eq!(default_fit_rows_for(above, true), Some(DEFAULT_FIT_ROWS));
        assert_eq!(default_fit_rows_for(DEFAULT_FIT_ROWS_ABOVE, true), None);
        assert_eq!(default_fit_rows_for(10 * above, false), None);
        assert_eq!(default_fit_rows_for(1_000, true), None);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn fit_cost_check_follows_explicit_threads_and_ignores_the_machine() {
        let base = Config { islands: 12, ..Config::default() };
        let with = |threads: usize, explicit: bool| {
            fit_cost_check(&Config { threads, threads_explicit: explicit, ..base.clone() })
        };
        assert!(with(2, true), "2 threads: the device wins");
        assert!(!with(16, true), "16 threads: the CPU wins");
        for threads in [1, 2, 16, 64] {
            assert_eq!(
                with(threads, false),
                with(DEFAULT_FIT_COST_CORES, true),
                "without --threads the check uses {DEFAULT_FIT_COST_CORES} cores, not {threads}"
            );
        }
    }

    /// #1090: every island thread is joined, and each panic becomes part of one
    /// error with the island, the generation and the panic text.
    #[test]
    fn an_island_panic_is_an_error_naming_every_island_that_panicked() {
        let joined = std::thread::scope(|s| {
            let handles: Vec<_> = (0..4)
                .map(|i| {
                    s.spawn(move || match i {
                        1 => panic!("injected island panic"),
                        2 => std::panic::panic_any(7u8),
                        3 => panic!("island {i} broke"),
                        _ => {}
                    })
                })
                .collect();
            join_islands(handles, 5)
        });
        assert_eq!(
            joined,
            Err("island 1 panicked in generation 5: injected island panic; \
                 island 2 panicked in generation 5: non-string panic payload; \
                 island 3 panicked in generation 5: island 3 broke"
                .to_string())
        );
        let quiet = std::thread::scope(|s| join_islands((0..3).map(|_| s.spawn(|| {})).collect(), 0));
        assert_eq!(quiet, Ok(()));
    }

    fn restart_fixture() -> (Sample, Sample) {
        let p = crate::bench::known_truth()
            .into_iter()
            .find(|p| p.name == "pythagoras")
            .expect("pythagoras is in the known-truth suite");
        (p.noiseless(150), p.noiseless(60))
    }

    /// Search shapes that stall: the first two skip the constant fit, whose tiny
    /// gains keep resetting an island's stall counter.
    const RESTART_SHAPES: [(usize, usize); 6] = [(8, 0), (12, 0), (16, 0), (24, 0), (40, 0), (24, 4)];

    fn restart_config(policy: RestartPolicy, isolation: usize, shape: (usize, usize)) -> Config {
        Config {
            generations: 60,
            islands: 2,
            pop: shape.0,
            max_complexity: 20,
            fit_iters: shape.1,
            migration_interval: 5,
            restart_interval: 10,
            seed: 1,
            patience: 0,
            gpu: false,
            restart_policy: policy,
            restart_isolation: isolation,
            ..Default::default()
        }
    }

    type RestartRow = (usize, usize, u64, Vec<f64>);

    fn restart_log(cfg: Config, train: &Sample, test: &Sample) -> Vec<RestartRow> {
        let rows = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = rows.clone();
        let cfg = Config {
            dev_log: Some(std::sync::Arc::new(move |r: &crate::devlog::GenRecord| {
                sink.lock()
                    .unwrap()
                    .push((r.generation, r.restarts, r.restarts_total, r.island_best.clone()));
            })),
            ..cfg
        };
        run(&cfg, train, test);
        let out = rows.lock().unwrap().clone();
        out
    }

    #[test]
    fn island_policy_restarts_a_stalled_island_that_the_archive_policy_never_restarts() {
        let (train, test) = restart_fixture();
        let mut island_restarted = false;
        let mut seen: Vec<String> = Vec::new();
        for shape in RESTART_SHAPES {
            let archive = restart_log(restart_config(RestartPolicy::Archive, 25, shape), &train, &test);
            let island = restart_log(restart_config(RestartPolicy::Island, 25, shape), &train, &test);
            seen.push(format!("{:?}: archive {} island {}", shape, archive.last().unwrap().2, island.last().unwrap().2));
            let shared = archive
                .iter()
                .position(|(_, _, _, best)| best.len() == 2 && best[0].is_finite() && best[0] == best[1])
                .unwrap_or_else(|| panic!("shape {:?}: both islands share the best at some generation", shape));
            assert_eq!(
                archive.last().unwrap().2,
                archive[shared].2,
                "shape {:?}: the archive policy restarts nothing once both islands share the best (generation {})",
                shape,
                archive[shared].0
            );
            if island.last().unwrap().2 > 0 {
                island_restarted = true;
                assert!(island.iter().any(|r| r.1 > 0), "a per-generation restart count is reported");
            }
        }
        assert!(island_restarted, "the island policy restarts a stalled island in at least one shape: {:?}", seen);
    }

    /// #1078: a step panel. Return is +0.01 where `x0 < 0.5`, else -0.01, on
    /// ascending `x0`; the squared-error fit of `c - x0` to the return puts
    /// `c` near 0.005, so the profitable long region `[0.005, 0.5)` is lost.
    fn threshold_panel() -> Sample {
        let n = 400;
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let a = -1.0 + 2.0 * (i as f64 + 0.5) / n as f64;
            x.push(vec![a]);
            y.push(if a < 0.5 { 0.01 } else { -0.01 });
        }
        Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None }
    }

    fn accept_config(book: &Sample, accept: FitAccept) -> Config {
        Config {
            metric: Metric::Squared,
            fit_iters: 8,
            fit_accept: accept,
            fitness: Fitness::LongPnl(pnl_book(book)),
            ..Default::default()
        }
    }

    fn start_tree(c: f64) -> Node {
        use crate::expr::{constant, input, node};
        node(Op::Sub, vec![constant(c), input(0)])
    }

    #[test]
    fn fit_accept_keeps_the_unfitted_tree_when_the_fit_raises_the_regret() {
        let s = threshold_panel();
        let always = accept_config(&s, FitAccept::Always);
        let fitness = accept_config(&s, FitAccept::Fitness);
        let view = EvalSample::new(&s, &always);
        let run = |cfg: &Config| fit_and_score(vec![start_tree(0.5)], 1, cfg, &view, &s, true, false, None, None).remove(0);
        let kept = run(&fitness);
        let fitted = run(&always);
        let start = Ind::evaluated(start_tree(0.5), &view, &fitness);
        assert!(start.error.is_finite() && start.error < fitted.error, "start {} fitted {}", start.error, fitted.error);
        assert_eq!(expr::structural_hash(&kept.tree), expr::structural_hash(&start.tree));
        assert_eq!(kept.error.to_bits(), start.error.to_bits());
        assert_ne!(expr::structural_hash(&fitted.tree), expr::structural_hash(&start.tree));
    }

    #[test]
    fn fit_accept_ties_keep_the_fitted_tree() {
        let s = sample();
        let mut rng = Mt::new(17);
        let aggs = AggTable::from_sample(&s);
        let base = Config { metric: Metric::Squared, fit_iters: 8, ..Default::default() };
        let gated = Config { fit_accept: FitAccept::Fitness, ..base.clone() };
        let view = EvalSample::new(&s, &base);
        let trees: Vec<Node> = (0..50).map(|_| random_tree_with(&mut rng, 2, &base.ops, 3, Some(&aggs))).collect();
        let a = fit_and_score(trees.clone(), 1, &base, &view, &s, true, false, None, None);
        let b = fit_and_score(trees, 1, &gated, &view, &s, true, false, None, None);
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(expr::structural_hash(&a.tree), expr::structural_hash(&b.tree));
            assert_eq!(a.error.to_bits(), b.error.to_bits());
        }
    }

    /// The rule runs on the phase B workers with the setting taken from the
    /// configuration passed to them, so the result does not depend on how many.
    #[test]
    fn fit_accept_reaches_the_phase_b_workers() {
        let s = threshold_panel();
        let cfg = accept_config(&s, FitAccept::Fitness);
        let view = EvalSample::new(&s, &cfg);
        let trees: Vec<Node> = (0..96).map(|k| start_tree(0.1 + 0.8 * k as f64 / 96.0)).collect();
        let serial = GenCounters { timed: false, ..Default::default() };
        let pooled = GenCounters { timed: false, ..Default::default() };
        let one = fit_and_score(trees.clone(), 1, &cfg, &view, &s, true, false, Some(&serial), None);
        let four = fit_and_score(trees, 4, &cfg, &view, &s, true, false, Some(&pooled), None);
        assert!(batch_workers(4, 96, s.len()) > 1, "the batch must run on several workers");
        for (a, b) in one.iter().zip(&four) {
            assert_eq!(expr::structural_hash(&a.tree), expr::structural_hash(&b.tree));
            assert_eq!(a.error.to_bits(), b.error.to_bits());
        }
        let pooled = pooled.fit_paths.snapshot();
        assert!(pooled.totals().1 > 0, "the gate refused no fit on the workers");
        assert_eq!(pooled, serial.fit_paths.snapshot());
        assert_eq!(pooled.path("offspring"), Some(pooled.totals()), "the batch counts as the offspring path");
    }

    #[test]
    fn fit_accept_is_independent_of_threads() {
        let s = threshold_panel();
        let run_with = |threads: usize| {
            let cfg = Config {
                generations: 6,
                islands: 2,
                pop: 24,
                seed: 5,
                threads,
                gpu: false,
                max_complexity: 8,
                ..accept_config(&s, FitAccept::Fitness)
            };
            run_seeded(&cfg, &s, &s, &[]).archive.hash()
        };
        assert_eq!(run_with(1), run_with(8));
    }

    #[test]
    fn fit_accept_gates_the_carried_refit_the_survivor_refit_and_the_finalist_refit() {
        let s = threshold_panel();
        let always = accept_config(&s, FitAccept::Always);
        let fitness = accept_config(&s, FitAccept::Fitness);
        let view = EvalSample::new(&s, &always);
        let start = Ind::evaluated(start_tree(0.5), &view, &fitness);

        let counts = FitAcceptCounts::default();
        let mut carried = start.clone();
        carried.refit_and_reeval(&view, &s, &fitness, Some(&counts));
        assert_eq!(carried.error.to_bits(), start.error.to_bits());
        let mut moved = start.clone();
        moved.refit_and_reeval(&view, &s, &always, Some(&counts));
        assert!(moved.error > start.error);

        let survivor = refit_survivor(&start_tree(0.5), &view, &fitness, Some(&counts));
        assert_eq!(survivor.error.to_bits(), start.error.to_bits());
        assert!(refit_survivor(&start_tree(0.5), &view, &always, None).error > start.error);

        let mut trees = vec![start_tree(0.5)];
        refit_exact(&mut trees, &view, &fitness, Some(&counts));
        assert_eq!(expr::structural_hash(&trees[0]), expr::structural_hash(&start.tree));
        let mut trees = vec![start_tree(0.5)];
        refit_exact(&mut trees, &view, &always, Some(&counts));
        assert_ne!(expr::structural_hash(&trees[0]), expr::structural_hash(&start.tree));
        let report = counts.snapshot();
        assert_eq!(report.path("carried"), Some((0, 1)));
        assert_eq!(report.path("survivor"), Some((0, 1)));
        assert_eq!(report.path("finalist"), Some((0, 1)));
        assert_eq!(report.totals(), (0, 3), "the always arm counts nothing");
    }

    /// #1438: trees go to workers one at a time and land at their own index,
    /// so trees, counters and order do not depend on the worker count.
    #[test]
    fn refit_exact_is_independent_of_the_worker_count() {
        let s = threshold_panel();
        let base = accept_config(&s, FitAccept::Fitness);
        let view = EvalSample::new(&s, &base);
        let run = |threads: usize| {
            let mut cfg = accept_config(&s, FitAccept::Fitness);
            cfg.threads = threads;
            let counts = FitAcceptCounts::default();
            let mut trees: Vec<Node> = (0..13).map(|i| start_tree(0.1 + 0.07 * i as f64)).collect();
            let busy = refit_exact(&mut trees, &view, &cfg, Some(&counts));
            assert!(busy.min_s <= busy.max_s);
            let hashes: Vec<u64> = trees.iter().map(expr::structural_hash).collect();
            let bits: Vec<String> = trees.iter().map(|t| format!("{t:?}")).collect();
            (hashes, bits, counts.snapshot().totals())
        };
        let one = run(1);
        assert_eq!(run(2), one);
        assert_eq!(run(4), one);
    }

    /// #1117: one tiny CPU run on the threshold panel with a development log;
    /// returns the outcome and every generation's `(fit.accept, record json)`.
    fn counted_run(accept: FitAccept, threads: usize, seeds: &[Node]) -> (Outcome, Vec<(Option<(u64, u64)>, String)>) {
        let s = threshold_panel();
        let records = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = records.clone();
        let cfg = Config {
            generations: 6,
            islands: 2,
            pop: 24,
            seed: 5,
            threads,
            gpu: false,
            max_complexity: 8,
            dev_log: Some(std::sync::Arc::new(move |r: &crate::devlog::GenRecord| {
                sink.lock().unwrap().push((r.fit.accept, r.json()));
            })),
            ..accept_config(&s, accept)
        };
        let out = run_seeded(&cfg, &s, &s, seeds);
        let records = records.lock().unwrap().clone();
        (out, records)
    }

    #[test]
    fn fit_accept_counters_are_absent_by_default() {
        let (out, records) = counted_run(FitAccept::Always, 1, &[start_tree(0.3)]);
        assert_eq!(records.len(), 6);
        for (accept, json) in &records {
            assert_eq!(*accept, None);
            assert!(!json.contains("\"accepted\"") && !json.contains("\"rejected\""), "{}", json);
        }
        assert!(out.fit_accept.is_none());
        assert_eq!(out.seeds.len(), 1);
        assert_eq!(out.seeds[0].fit_kept, None);
    }

    #[test]
    fn fit_accept_counts_reach_the_dev_log() {
        let (_, records) = counted_run(FitAccept::Fitness, 1, &[]);
        assert_eq!(records.len(), 6);
        let mut rejected = 0;
        for (accept, json) in &records {
            let (_, r) = accept.expect("every record carries the counts under fitness");
            rejected += r;
            assert!(json.contains("\"accepted\":") && json.contains("\"rejected\":"), "{}", json);
        }
        assert!(rejected > 0, "the gate refused no fit in the log");
    }

    #[test]
    fn fit_accept_run_json_totals_match_the_paths() {
        let (out, records) = counted_run(FitAccept::Fitness, 1, &[]);
        let report = out.fit_accept.expect("counts under fitness");
        let (accepted, rejected) = report.totals();
        let mut sum = (0, 0);
        for name in ["offspring", "restart", "carried", "device", "lost_batch", "survivor", "finalist", "prune", "seed"] {
            let (a, r) = report.path(name).unwrap();
            sum = (sum.0 + a, sum.1 + r);
        }
        assert_eq!((accepted, rejected), sum);
        assert!(report.path("offspring").unwrap().1 > 0);
        // The generations carry every path but the finalist, prune and seed ones.
        let after_loop = ["finalist", "prune", "seed"].iter().fold((0, 0), |s, n| {
            let (a, r) = report.path(n).unwrap();
            (s.0 + a, s.1 + r)
        });
        let logged = records.iter().fold((0, 0), |s, (c, _)| {
            let (a, r) = c.unwrap();
            (s.0 + a, s.1 + r)
        });
        assert_eq!((logged.0 + after_loop.0, logged.1 + after_loop.1), (accepted, rejected));
        assert!(report.json().starts_with(&format!("{{\"accepted\":{},\"rejected\":{},\"by_path\":{{\"offspring\":[", accepted, rejected)));
    }

    #[test]
    fn fit_accept_counts_are_independent_of_threads() {
        let (one, one_log) = counted_run(FitAccept::Fitness, 1, &[start_tree(0.3)]);
        let (eight, eight_log) = counted_run(FitAccept::Fitness, 8, &[start_tree(0.3)]);
        assert!(one.fit_accept.unwrap().totals().1 > 0);
        assert_eq!(one.fit_accept, eight.fit_accept);
        let counts = |log: &[(Option<(u64, u64)>, String)]| log.iter().map(|(c, _)| *c).collect::<Vec<_>>();
        assert_eq!(counts(&one_log), counts(&eight_log));
    }

    #[test]
    fn fit_accept_gates_the_seed_fit() {
        let (gated, _) = counted_run(FitAccept::Fitness, 1, &[start_tree(0.3)]);
        let (plain, _) = counted_run(FitAccept::Always, 1, &[start_tree(0.3)]);
        assert_eq!(gated.seeds[0].fit_kept, Some(false));
        assert_eq!(gated.fit_accept.unwrap().path("seed"), Some((0, 1)));
        assert_eq!(plain.seeds[0].fit_kept, None);
        let s = threshold_panel();
        let cfg = accept_config(&s, FitAccept::Fitness);
        let view = EvalSample::new(&s, &cfg);
        let start = Ind::evaluated(start_tree(0.3), &view, &cfg);
        assert_eq!(gated.seeds[0].error.to_bits(), start.error.to_bits());
        assert_eq!(expr::structural_hash(&gated.seeds[0].tree), expr::structural_hash(&start.tree));
        assert!(plain.seeds[0].error > gated.seeds[0].error, "{} vs {}", plain.seeds[0].error, gated.seeds[0].error);
    }

    /// #1124: under the #848 fallback the finalist refit runs in two passes;
    /// only the pass whose front is reported is counted.
    #[test]
    fn fit_accept_finalist_counts_the_reported_pass() {
        use crate::expr::constant;
        let s = threshold_panel();
        let cfg = Config { reject_fixed_position: true, ..accept_config(&s, FitAccept::Fitness) };
        let view = EvalSample::new(&s, &cfg);
        let mut archive = Archive::new(10);
        let tree = constant(5.0);
        archive.items.push(Sol {
            complexity: expr::complexity(&tree),
            cost: cfg.complexity_model.complexity(&tree),
            error: 0.0,
            tree,
        });
        let counts = FitAcceptCounts::default();
        let (front, report) = full_data_archive(&archive, &[], &view, &cfg, true, Some(&counts));
        assert!(report.fixed_position_fallback, "the fixture reaches the fallback");
        assert!(!front.items.is_empty());
        let (kept, refused) = counts.snapshot().path("finalist").unwrap();
        assert_eq!(kept + refused, 1, "one finalist, one decision");
        assert!(((kept + refused) as usize) <= report.refits);
    }

    /// #1079: an island of scored offspring with edit records.
    fn edit_island(rows: &[(Option<(f64, u8)>, f64)], cfg: &Config) -> Vec<Ind> {
        rows.iter()
            .map(|&(edit, error)| {
                let mut ind = Ind::pending(input(0), cfg);
                ind.set_error(error);
                ind.edit = edit;
                ind
            })
            .collect()
    }

    #[test]
    fn barrier_learning_counts_like_the_inline_rule() {
        let cfg = Config::default();
        let inf = f64::INFINITY;
        let mut islands = vec![edit_island(
            &[
                (Some((1.0, 0b0000011)), 0.5),
                (Some((1.0, 0b0000110)), 2.0),
                (Some((inf, 0b0001100)), 3.0),
                (Some((1.0, 0b0011000)), inf),
                (Some((inf, 0b0110000)), inf),
                (None, 0.1),
            ],
            &cfg,
        )];
        let mut mixes = vec![MixWindow::new()];
        learn_mix_at_barrier(&mut islands, &mut mixes);
        let mut want: MixCounts = [(0, 0); expr::EDIT_KINDS];
        want[0] = (1, 1);
        want[1] = (2, 1);
        want[2] = (2, 1);
        want[3] = (2, 1);
        want[4] = (2, 0);
        want[5] = (1, 0);
        let mut expected = MixWindow::new();
        expected.push(want);
        assert_eq!(mixes[0], expected);
        assert!(islands[0].iter().all(|i| i.edit.is_none()));
    }

    /// #1079: `fit_iters = 0`, no QD policy: the barrier rule and the inline
    /// rule see the same offspring, so they learn the same window.
    fn adaptive_config() -> Config {
        let mut cfg = Config::default();
        cfg.pop = 40;
        cfg.fit_iters = 0;
        cfg.adaptive_mix = true;
        cfg
    }

    fn adaptive_island(data: &EvalSample, cfg: &Config) -> Vec<Ind> {
        (0..cfg.pop)
            .map(|i| Ind::evaluated(node(Op::Add, vec![input(0), constant(i as f64)]), data, cfg))
            .collect()
    }

    #[test]
    fn barrier_and_inline_learning_agree() {
        let s = sample();
        let aggs = AggTable::from_sample(&s);
        let cfg = adaptive_config();
        assert!(!cfg.qd_policy);
        let data = EvalSample::new(&s, &cfg);
        let mut inline = adaptive_island(&data, &cfg);
        let mut barrier = adaptive_island(&data, &cfg);
        let (mut inline_rng, mut barrier_rng) = (Mt::new(23), Mt::new(23));
        let (mut inline_mix, mut barrier_mix) = (MixWindow::new(), MixWindow::new());
        for _ in 0..3 {
            evolve_island(
                &mut inline, &mut inline_rng, &cfg, &data, &s, 1, &aggs, false, false, no_parents(), None, None, 1,
                &mut inline_mix, None,
            );
            evolve_island(
                &mut barrier, &mut barrier_rng, &cfg, &data, &s, 1, &aggs, false, true, no_parents(), None, None, 1,
                &mut barrier_mix, None,
            );
            for ind in barrier.iter_mut().filter(|i| i.error.is_nan()) {
                ind.score_in_place(&data, &cfg);
            }
            let mut islands = vec![std::mem::take(&mut barrier)];
            learn_mix_at_barrier(&mut islands, std::slice::from_mut(&mut barrier_mix));
            barrier = islands.pop().unwrap();
            assert_eq!(inline_mix, barrier_mix);
            let key = |p: &[Ind]| -> Vec<(u64, u64)> {
                p.iter().map(|i| (expr::structural_hash(&i.tree), i.error.to_bits())).collect()
            };
            assert_eq!(key(&inline), key(&barrier));
        }
        assert_eq!(inline_mix.len(), 3);
        assert!(inline_mix.encode().iter().any(|&n| n > 0));
    }

    #[test]
    fn no_edit_record_survives_a_generation() {
        let s = sample();
        let aggs = AggTable::from_sample(&s);
        let cfg = adaptive_config();
        let data = EvalSample::new(&s, &cfg);
        let mut isl = adaptive_island(&data, &cfg);
        let mut rng = Mt::new(5);
        let mut mix = MixWindow::new();
        for _ in 0..3 {
            evolve_island(
                &mut isl, &mut rng, &cfg, &data, &s, 1, &aggs, false, true, no_parents(), None, None, 1,
                &mut mix, None,
            );
            assert!(isl.iter().any(|i| i.edit.is_some()), "offspring carry their edit record");
            for ind in isl.iter_mut().filter(|i| i.error.is_nan()) {
                ind.score_in_place(&data, &cfg);
            }
            let mut islands = vec![std::mem::take(&mut isl)];
            learn_mix_at_barrier(&mut islands, std::slice::from_mut(&mut mix));
            isl = islands.pop().unwrap();
            assert!(isl.iter().all(|i| i.edit.is_none()));
        }
        assert_eq!(mix.len(), 3);
        let attempts: u64 = mix.encode().chunks(2).map(|c| c[0]).sum();
        assert!(attempts > 0);
    }

    // ---- #1082: book signatures, representatives and the distinct-book count ----

    fn book_rows(n: usize) -> Sample {
        let x: Vec<Vec<f64>> = (0..n).map(|i| vec![-1.0 + 2.0 * i as f64 / (n - 1) as f64]).collect();
        let y = x.iter().map(|r| r[0]).collect();
        Sample { x, y, w: Vec::new(), ys: Vec::new(), pairs: None }
    }

    fn booked(error: f64, complexity: f64, book: Option<u64>) -> Ind {
        let mut ind = aged_ind(crate::expr::input(0), error, complexity, 0);
        ind.book = book.and_then(crate::trading::BookSig::new);
        ind
    }

    #[test]
    fn set_error_clears_the_book_signature() {
        let mut ind = booked(0.5, 3.0, Some(7));
        ind.set_error(0.5);
        assert_eq!(ind.book, None, "a plain error write drops the book");
        ind.set_scored(0.25, crate::trading::BookSig::new(9));
        assert_eq!(ind.book.map(|b| b.get()), Some(9));
        ind.set_scored(f64::INFINITY, crate::trading::BookSig::new(9));
        assert_eq!(ind.book, None, "a non-finite error has no book");
    }

    #[test]
    fn book_representatives_keep_the_simplest_first_holder() {
        let island = vec![
            booked(0.4, 5.0, Some(1)),           // 0: book A
            booked(0.4, 3.0, Some(1)),           // 1: book A, simpler
            booked(0.6, 4.0, Some(2)),           // 2: book B
            booked(0.4, 3.0, Some(1)),           // 3: book A, tie with 1
            booked(0.7, 2.0, None),              // 4: unsigned
            booked(f64::INFINITY, 1.0, Some(1)), // 5: non-finite
            booked(0.6, 4.0, Some(2)),           // 6: book B, tie with 2
        ];
        assert_eq!(book_representatives(&island), vec![1, 2, 4, 5]);
        assert!(book_representatives(&[]).is_empty());
    }

    #[test]
    fn book_tournament_draws_only_representatives() {
        // Ten copies of book A, one of B, one of C.
        let mut island: Vec<Ind> = (0..10).map(|_| booked(0.5, 3.0, Some(1))).collect();
        island.push(booked(0.6, 3.0, Some(2)));
        island.push(booked(0.7, 3.0, Some(3)));
        let reps = book_representatives(&island);
        assert_eq!(reps, vec![0, 10, 11]);
        let mut rng = Mt::new(11);
        let mut guard = [0usize; 12];
        let mut plain = [0usize; 12];
        for _ in 0..1200 {
            guard[tournament_over(&island, &reps, &mut rng, 1)] += 1;
            plain[tournament(&island, &mut rng, 1)] += 1;
        }
        for (i, n) in guard.iter().enumerate() {
            if reps.contains(&i) {
                assert!(*n >= 300, "representative {i} drawn {n} times of 1200");
            } else {
                assert_eq!(*n, 0, "a copy is never an entrant");
            }
        }
        let copies_of_a: usize = plain[..10].iter().sum();
        assert!(copies_of_a >= 900, "the plain tournament draws book A {copies_of_a} times of 1200");
        for _ in 0..200 {
            assert!(reps.contains(&tournament_over(&island, &reps, &mut rng, 4)));
        }
    }

    #[test]
    fn book_tournament_without_representatives_is_the_plain_tournament() {
        let island: Vec<Ind> = (0..17)
            .map(|i| booked(0.1 * (i % 5) as f64, (i % 3) as f64, Some(1 + (i % 4) as u64)))
            .collect();
        let mut a = Mt::new(5);
        let mut b = Mt::new(5);
        for _ in 0..1000 {
            assert_eq!(tournament(&island, &mut a, 4), tournament_over(&island, &[], &mut b, 4));
        }
        assert_eq!(a.state(), b.state(), "the same draws in the same order");
    }

    #[test]
    fn book_counts_per_island_and_over_islands() {
        let s = book_rows(64);
        let cfg = Config { fitness: Fitness::LongPnl(pnl_book(&s)), ..Config::default() };
        let islands = vec![
            vec![
                booked(0.5, 3.0, Some(1)),
                booked(0.5, 4.0, Some(1)),
                booked(0.6, 3.0, Some(2)),
                booked(f64::INFINITY, 3.0, None),
                booked(0.8, 3.0, None),
            ],
            vec![booked(0.6, 3.0, Some(2)), booked(0.9, 3.0, Some(3))],
        ];
        let c = book_counts(&islands, &cfg).expect("a fitness book counts books");
        assert_eq!(c.islands, vec![2, 2]);
        assert_eq!((c.distinct, c.signed, c.unsigned), (3, 5, 1));
        assert!(book_counts(&islands, &Config::default()).is_none(), "a metric fitness counts nothing");
    }

    #[test]
    fn a_cpu_score_carries_the_book_of_its_regret() {
        let s = book_rows(64);
        let book = pnl_book(&s);
        let cfg = Config { fitness: Fitness::LongPnl(book.clone()), ..Config::default() };
        let view = EvalSample::new(&s, &cfg);
        let tree = crate::expr::input(0);
        let ind = Ind::evaluated(tree.clone(), &view, &cfg);
        let pred: Vec<f64> = s.x.iter().map(|r| r[0]).collect();
        let (regret, sig) = book.regret_signed(&pred);
        assert_eq!(ind.error.to_bits(), regret.to_bits());
        assert!(sig.is_some());
        assert_eq!(ind.book, sig);
        assert_eq!(score_tree_signed(&tree, &view, &cfg), (regret, sig));
        let metric = Config::default();
        let view = EvalSample::new(&s, &metric);
        assert_eq!(Ind::evaluated(tree, &view, &metric).book, None);
    }
}
