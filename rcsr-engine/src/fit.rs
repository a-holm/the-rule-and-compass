//! Analytic constant optimisation.
//!
//! Structures found by the evolutionary search are usually *almost* right: the
//! shape `a·sin(b·x) + c` is easy to find, but landing `a`, `b`, `c` on the
//! exact values by random perturbation is hopeless. Instead of perturbing
//! constants one at a time (coordinate descent), we treat the constants as the
//! parameters of a nonlinear least-squares problem and solve it with
//! Gauss–Newton / Levenberg–Marquardt.
//!
//! The Jacobian is obtained by **adjoint (backpropagation) differentiation** of
//! the expression tree, so all constants get their gradient in a single
//! backward sweep — cost O(nodes) per row, independent of how many constants
//! there are. This is the single biggest accuracy-per-unit-work win in the
//! engine.

use crate::expr::{self, Node, Op};
use crate::metrics::{self, Metric};

// #116: the solver portfolio's additional arms. Each child module uses the
// flattened tree, adjoint sweep and guarded QR from this module, so the arms
// share one arithmetic story and one fallback contract.
mod correlation;
mod gpu;
mod hinge;
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
mod interquartile;
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
mod median;
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
mod minimax;
mod rank;
mod reweighted;
mod stream;
mod thresholds;
mod tile;
mod varpro;

pub use gpu::{
    backend_description, exact_metric_score, fit_batch_verified, fit_status_usable,
    gate_device_proposal, gate_proposal, is_squared_family, maximum_finalist, refit_finalists_exact, signed_finalist, BatchStatus,
    BatchedFitter, ProposalGate, VerifiedBatch, Verdict,
};
#[cfg(feature = "cuda")]
pub use gpu::BatchedGpu;
pub use stream::{
    fit_stream, fit_stream_with, RowSource, SliceRows, StoreRows, StoreSpec, STREAM_BLOCK_ROWS,
};
// #226: the median polish tail is only wired into the CUDA arm; a CPU-only
// build keeps the module (its unit tests) without re-exporting anything.
#[cfg(any(feature = "cuda", test))]
#[allow(unused_imports)]
pub(crate) use median::{polish_median_batch, OrderStatTrialScorer};
// #232: the interquartile arm is the same ladder on the middle-50 % window
// mean; it shares the driver above and differs only in the statistic.
#[cfg(any(feature = "cuda", test))]
#[allow(unused_imports)]
pub(crate) use interquartile::polish_interquartile_batch;
// #227: the maximum-error (minimax) polish tail, likewise CUDA-only in
// production and unit-tested from a CPU reference scorer in a plain build.
#[cfg_attr(not(feature = "cuda"), allow(unused_imports))]
#[cfg(any(feature = "cuda", test))]
pub(crate) use minimax::{
    polish_minimax_batch, LevelInterval, MaxStat, MinimaxTrialScorer,
};
// The exact-rank stage is only wired into the CUDA arm; a CPU-only build keeps
// the module (its unit tests) without re-exporting anything.
#[cfg(any(feature = "cuda", test))]
#[cfg_attr(not(feature = "cuda"), allow(unused_imports))]
pub(crate) use rank::polish_rank_batch;
#[cfg(any(feature = "cuda", test))]
#[allow(unused_imports)]
pub(crate) use rank::{exact_rank_score, RankTrialScorer};
// #231: the exact, orientation-aware rank gate is shared by the CPU verifier,
// the batched verifier and the device arm, so it exists in every build.
#[cfg_attr(not(feature = "cuda"), allow(unused_imports))]
pub(crate) use rank::{choose_rank_fit, score_constants, RankFitChoice};
pub use varpro::{cost_eligible as varpro_cost_eligible, VarProPartition};
pub use reweighted::FitIrls;
pub use reweighted::with_schedule as with_fit_irls;
pub use thresholds::threshold_moves;
pub(crate) use thresholds::fit_thresholds;

/// `1/sqrt(pi)`, the constant in the error-function derivative.
const INV_SQRT_PI: f64 = 0.564_189_583_547_756_3;

/// #116: which exact constant-fitting arm the search may use.
///
/// All arms minimise the same weighted squared error on the same rows in
/// `f64`; they differ only in *how* they reach the minimum. `Exact` is the
/// historical Levenberg–Marquardt path, bit for bit. `Auto` dispatches by
/// structure: the closed-form linear arm when the tree is affine in every
/// constant, variable projection when it is separable, and the historical LM
/// otherwise. `Linear`, `VarPro`, `Stream` and `Gpu` force one arm and fall
/// back to `Exact` whenever the arm cannot prove a safe result.
///
/// #169: `Gpu` is the opt-in batched GPU arm. During a CUDA-guided search the
/// offspring may be left unfitted for a whole-generation batch and fitted in
/// one block-per-candidate kernel; the integration point and exact verifier
/// live in the [`gpu`] module. Every unsupported, ill-conditioned or
/// non-finite candidate is refit on the CPU, and every finalist is refit
/// exactly in `f64` before reporting. When no batch context exists (a direct
/// [`fit_weighted_strategy`] call, a checkpoint resume, a non-CUDA build) the
/// arm behaves like `Auto`; it is never silently a no-op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitStrategy {
    /// Today's CPU Levenberg–Marquardt.
    Exact,
    /// Structure-adaptive exact dispatch: linear, then VarPro, then LM.
    Auto,
    /// The linear arm with an `Exact` fallback when a tree is ineligible.
    Linear,
    /// Variable projection for separable models, `Exact` otherwise.
    VarPro,
    /// Out-of-core block LM with exact f64 sufficient-statistic merging.
    Stream,
    /// #169: batched GPU LM with a per-candidate CPU fallback.
    Gpu,
}

impl FitStrategy {
    /// Parse the CLI spelling. `cpu` is accepted as a synonym for `exact`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "exact" | "cpu" => Some(FitStrategy::Exact),
            "auto" => Some(FitStrategy::Auto),
            "linear" => Some(FitStrategy::Linear),
            "varpro" | "var_pro" => Some(FitStrategy::VarPro),
            "stream" | "out-of-core" | "outofcore" => Some(FitStrategy::Stream),
            "gpu" => Some(FitStrategy::Gpu),
            _ => None,
        }
    }

    /// The spelling used by the CLI, schema and checkpoints.
    pub fn name(self) -> &'static str {
        match self {
            FitStrategy::Exact => "exact",
            FitStrategy::Auto => "auto",
            FitStrategy::Linear => "linear",
            FitStrategy::VarPro => "varpro",
            FitStrategy::Stream => "stream",
            FitStrategy::Gpu => "gpu",
        }
    }

    /// #169: whether the search should leave offspring unfitted for the
    /// batched GPU arm instead of fitting each candidate on the CPU.
    pub fn defers_to_gpu(self) -> bool {
        matches!(self, FitStrategy::Gpu)
    }
}

/// #223: which candidates the deferred GPU fit admits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FitAdmission {
    /// `max(32, pop/4)` per island below the wide-row threshold.
    #[default]
    Screened,
    /// Every candidate with constants, at every row count.
    All,
}

impl FitAdmission {
    pub fn name(self) -> &'static str {
        match self {
            FitAdmission::Screened => "screened",
            FitAdmission::All => "all",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "screened" => Some(FitAdmission::Screened),
            "all" => Some(FitAdmission::All),
            _ => None,
        }
    }
}

/// #496: arithmetic of the undamped Gauss-Newton polish that ends the device
/// fit kernel. Changing it changes the proposed constants, so it is a saved
/// search setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FitPolish {
    /// f64 re-baseline and f64 Gauss-Newton steps on the exact rows.
    #[default]
    F64,
    /// The same steps on the f32 rows of the LM phase.
    F32,
    /// No re-baseline and no polish: the kernel returns after the LM phase.
    Off,
}

impl FitPolish {
    pub fn name(self) -> &'static str {
        match self {
            FitPolish::F64 => "f64",
            FitPolish::F32 => "f32",
            FitPolish::Off => "off",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "f64" => Some(FitPolish::F64),
            "f32" => Some(FitPolish::F32),
            "off" => Some(FitPolish::Off),
            _ => None,
        }
    }

    /// The kernel argument.
    pub fn code(self) -> i32 {
        match self {
            FitPolish::F64 => 0,
            FitPolish::F32 => 1,
            FitPolish::Off => 2,
        }
    }
}

/// #223: what the person asked for when the engine resolves the fit arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitRequest {
    /// No `--fit-strategy`.
    Unset,
    /// `--fit-strategy auto`.
    Auto,
}

impl FitRequest {
    /// The provenance label of a resolution made for this request.
    pub fn source(self) -> &'static str {
        match self {
            FitRequest::Unset => "default",
            FitRequest::Auto => "auto",
        }
    }

    /// The CPU arm this request keeps when the device arm is not admissible.
    pub fn cpu_arm(self) -> FitStrategy {
        match self {
            FitRequest::Unset => FitStrategy::Exact,
            FitRequest::Auto => FitStrategy::Auto,
        }
    }
}

/// #223: the resolved fit arm with its provenance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FitResolution {
    pub strategy: FitStrategy,
    pub admission: FitAdmission,
    /// `default` or `auto`.
    pub source: &'static str,
    /// `admissible`, or the first failing factor.
    pub reason: String,
}

/// #223: the pure decision. `backend_ok`, `memory_ok` and `cost_ok` are the
/// run's device facts; the first failing factor is the labelled reason.
pub fn resolve_fit_arm(
    request: FitRequest,
    metric: Metric,
    fit_iters: usize,
    backend_ok: Result<(), String>,
    memory_ok: Result<(), String>,
    cost_ok: bool,
) -> FitResolution {
    let refused = |reason: String| FitResolution {
        strategy: request.cpu_arm(),
        admission: FitAdmission::Screened,
        source: request.source(),
        reason,
    };
    if !metric.is_least_squares() {
        return refused("metric_not_least_squares".to_string());
    }
    if fit_iters == 0 {
        return refused("no_fit".to_string());
    }
    if let Err(why) = backend_ok {
        return refused(why);
    }
    if let Err(why) = memory_ok {
        return refused(why);
    }
    if !cost_ok {
        return refused("dispatch_cost".to_string());
    }
    FitResolution {
        strategy: FitStrategy::Gpu,
        admission: FitAdmission::All,
        source: request.source(),
        reason: "admissible".to_string(),
    }
}

/// #223: device cost of one fit-row relative to one CPU thread, the upper end
/// of the observed range.
pub const LS_FIT_DEVICE_ROW_RATIO: f64 = 0.05;
/// #223: overhead of the batched arm at the decision boundary (generation
/// barrier, seed-constant screen, finalist refits).
pub const LS_FIT_OVERHEAD: f64 = 1.32;
/// #223: the device arm must beat the CPU arm by this fraction.
pub const LS_FIT_MARGIN: f64 = 0.3;

/// #223: relative per-generation cost of the two arms, in units of one CPU
/// thread fitting every candidate. Pure: no timing is read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LsFitCost {
    pub cpu_s: f64,
    /// Includes the required margin.
    pub gpu_s: f64,
}

/// #223: `cpu = 1 / min(islands, cores)` and `gpu = (s * k + (1 - s) / W) * E *
/// (1 + h)`, with `s = 1` when every configured operator has a fit opcode.
pub fn ls_fit_cost(
    island_threads: usize,
    cores: usize,
    workers: usize,
    full_coverage: bool,
) -> LsFitCost {
    let parallel = island_threads.min(cores).max(1) as f64;
    let share = if full_coverage { 1.0 } else { 0.0 };
    let device = share * LS_FIT_DEVICE_ROW_RATIO + (1.0 - share) / workers.max(1) as f64;
    LsFitCost {
        cpu_s: 1.0 / parallel,
        gpu_s: device * LS_FIT_OVERHEAD * (1.0 + LS_FIT_MARGIN),
    }
}

/// #223: true when the cost model predicts the device arm wins.
pub fn ls_gpu_fit_worthwhile(
    island_threads: usize,
    cores: usize,
    workers: usize,
    full_coverage: bool,
) -> bool {
    let cost = ls_fit_cost(island_threads, cores, workers, full_coverage);
    cost.gpu_s < cost.cpu_s
}

/// #223: true when every configured operator has a fit opcode and no custom
/// block is defined (block constants are shared, so they fall back to the CPU).
pub fn gpu_fit_op_coverage(ops: &[Op], has_blocks: bool) -> bool {
    !has_blocks && ops.iter().all(|&op| gpu_fit_opcode(op).is_some())
}

/// #229: an objective a device kernel computes natively.
///
/// #236 closed the GPU evaluator to every non-squared metric because the
/// kernel only summed squared error: a `slope`/`absolute`/`rank` run was
/// silently ranked by MSE. A metric may use the device again only when this
/// enum names its objective *and* the kernel accumulates exactly that
/// objective. The discriminants are the `metric` argument of
/// `rc_eval`/`rc_pool_eval`/`rc_fit_batch` in `src/cuda/eval.cu`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitObjective {
    /// `Σ w·r²`.
    Squared,
    /// `Σ w·ln(1 + r²)`, minimised by IRLS with `2/(1 + r²)` row weights.
    LogSquashed,
    /// `1 − |ρ|`. [`fit_loss`] maps `correlation` to it; scoring is the separate
    /// [`crate::metrics::ScoreObjective::Correlation`] table, so
    /// [`DeviceLoss::for_metric`] does not.
    Correlation,
    /// `1 − ρ`. [`fit_loss`] maps `correlation_signed` to it; native scoring is
    /// [`crate::metrics::ScoreObjective::CorrelationSigned`].
    CorrelationSigned,
    /// #222: `Σ w·|r|`, minimised by per-row IRLS weights `1/max(|r|, 1e-6)`
    /// with true-`|r|` acceptance. Both the evaluator and the batched fit use
    /// this code, so a run can neither rank nor fit MAE with a squared-error
    /// surrogate.
    Absolute,
    /// #234: `Σ w·ln(1 + exp(-t·p))` on the binary label sign `t`, the model
    /// output read as a logit, minimised by Fisher scoring with `q(1-q)` row
    /// weights. A **fit-only** objective: [`DeviceLoss::for_metric`] does not
    /// map it, because the evaluator accumulates `ρ(pred − y)` and has no label
    /// or logit semantics. Reachable through [`fit_loss`] (fit dispatch) and
    /// the fit kernel's direct batch API only.
    Logistic,
    /// `Σ w·max(0, 1 − t·p)²` on the label sign `t`, minimised by Gauss-Newton
    /// on the active set `t·p < 1` (row weight `w·[t·p < 1]`, response `p − t`).
    HingeSquared,
    /// `Σ w·max(0, 1 − t·p)`: logistic Fisher steps while they lower the
    /// hinge, then majorise-minimise steps (row weight `w/(2a)`, response
    /// `p − t(1 + a)`, `a = max(|1 − t·p|, 1e-6)`). Every trial is judged on
    /// the hinge.
    HingeOrdinary,
    /// `Σ w·(1 − t(2σ(p) − 1))`, the bounded sigmoid hinge: the logistic
    /// Fisher step, every trial judged on the sigmoid hinge.
    HingeSigmoid,
    /// #236: `Σ |(pᵢ − pᵢ₋₁) − (yᵢ − yᵢ₋₁)|` over consecutive rows, minimised by
    /// IRLS on the differenced rows (row weight `1/max(|g|, 1e-6)`) with
    /// true-slope acceptance. Unweighted; the device runs it from the squared
    /// warm start (`GpuEvaluator::slope_fit_batch`).
    Slope,
}

/// Backwards-compatible name for the fit objective. New code should say
/// [`FitObjective`]: the scoring decision lives in
/// [`crate::metrics::ScoreObjective`] and is independent of this enum (#287).
pub type DeviceLoss = FitObjective;

impl FitObjective {
    /// The `metric` code the CUDA entry points take.
    pub fn code(self) -> i32 {
        match self {
            DeviceLoss::Squared => 0,
            DeviceLoss::LogSquashed => 1,
            DeviceLoss::Correlation => 2,
            DeviceLoss::CorrelationSigned => 3,
            DeviceLoss::Absolute => 4,
            DeviceLoss::Logistic => 5,
            DeviceLoss::HingeSquared => 6,
            DeviceLoss::HingeOrdinary => 7,
            DeviceLoss::HingeSigmoid => 8,
            DeviceLoss::Slope => 9,
        }
    }

    /// Whether the kernel reads the uploaded label sign for this objective.
    /// A launch without it is refused, and a single-class sample is declined
    /// before launch.
    pub fn needs_label_sign(self) -> bool {
        matches!(
            self,
            DeviceLoss::Logistic
                | DeviceLoss::HingeSquared
                | DeviceLoss::HingeOrdinary
                | DeviceLoss::HingeSigmoid
        )
    }

    /// Whether the legacy f32 evaluator entry points (`rc_eval`, `rc_pool_eval`)
    /// can accumulate this objective. Scoring itself is now driven by
    /// [`crate::metrics::ScoreObjective`] (#287); this flag only labels the
    /// fit-only arms.
    pub fn scores_on_device(self) -> bool {
        match self {
            DeviceLoss::Squared | DeviceLoss::LogSquashed | DeviceLoss::Absolute => true,
            DeviceLoss::Correlation
            | DeviceLoss::CorrelationSigned
            | DeviceLoss::Logistic
            | DeviceLoss::HingeSquared
            | DeviceLoss::HingeOrdinary
            | DeviceLoss::HingeSigmoid
            | DeviceLoss::Slope => false,
        }
    }

    /// The fit objective for a metric that shares the squared/log/absolute
    /// family, or `None` otherwise.
    ///
    /// #234/#287: `Logistic` is deliberately absent — a `log_loss` run scores
    /// every candidate on the exact CPU metric and only its constants come from
    /// the device. Scoring is decided separately by
    /// [`crate::metrics::score_dispatch`].
    pub fn for_metric(metric: Metric) -> Option<Self> {
        match metric {
            Metric::Squared => Some(DeviceLoss::Squared),
            Metric::LogSquashed => Some(DeviceLoss::LogSquashed),
            Metric::Absolute | Metric::ImplicitResidual => Some(DeviceLoss::Absolute),
            _ => None,
        }
    }
}

/// #229: the objective the **fit** kernel must minimise for a metric.
///
/// The information criteria fit by least squares and add their penalty when
/// scoring, so they share the squared objective; `log_squashed` uses the
/// robust arm; #222's `absolute` uses the L1/IRLS arm with true-`|r|`
/// acceptance; `signed` is the squared warm start of its projection arm.
/// Everything else returns `None` and keeps the exact CPU fit.
pub fn fit_loss(metric: Metric) -> Option<DeviceLoss> {
    match metric {
        Metric::Aic | Metric::Aicc | Metric::Bic => Some(DeviceLoss::Squared),
        // #234: a native fit objective with no native fitness. The search
        // admits it as a fit-only arm; every score is the exact CPU log-loss.
        Metric::LogLoss => Some(DeviceLoss::Logistic),
        Metric::Hinge => Some(DeviceLoss::HingeSigmoid),
        Metric::HingeOrdinary => Some(DeviceLoss::HingeOrdinary),
        Metric::HingeSquared => Some(DeviceLoss::HingeSquared),
        Metric::Correlation => Some(DeviceLoss::Correlation),
        Metric::CorrelationSigned => Some(DeviceLoss::CorrelationSigned),
        // #236: the squared warm start, then the differenced IRLS.
        Metric::Slope => Some(DeviceLoss::Slope),
        // Warm start only: the CPU arm runs `fit_weighted`, then `signed_projection`,
        // then the polish. The kernel replaces the first stage; the exact gate
        // projects every proposal.
        Metric::Signed => Some(DeviceLoss::Squared),
        m => DeviceLoss::for_metric(m),
    }
}

/// #234: `Some(loss)` when the device fits `metric` but the evaluator cannot
/// score it, so every fitness value and every finalist refit stays exact CPU
/// `f64`; `None` when the metric is scored natively on the device or has no
/// device fit objective at all.
///
/// `log_loss` was the first metric in this class whose fit is the batched LM
/// kernel's own objective. #289 gives it (and Brier/hinge) a native scorer, so
/// the predicate now returns `None` for it; the split still names itself once
/// and the search's gate, scoring path and fit dispatch all read it.
pub fn fit_only_loss(metric: Metric) -> Option<DeviceLoss> {
    let loss = fit_loss(metric)?;
    // #289: a metric is fit-only only when the evaluator has no native
    // **score** objective either. `log_loss` used to be the example; it now
    // has a native per-row scorer (`ScoreObjective::LogLoss`), so it is no
    // longer fit-only and the split stays a single predicate.
    if loss.scores_on_device() || crate::metrics::native_score_objective(metric).is_some() {
        None
    } else {
        Some(loss)
    }
}

/// #223 + #229: why an explicit `--fit-strategy gpu` cannot honour `metric`,
/// or `None` when it can.
///
/// The batched kernel (`src/cuda/eval.cu`, `fit_kernel`) minimises one
/// configured objective per launch: weighted squared error for the
/// least-squares family, `log_squashed` as weighted LM/IRLS since #229,
/// `absolute` as weighted LM/IRLS with true-`|r|` acceptance since #222, the
/// logistic cross-entropy on the binary label since #234, and the three hinge
/// forms on the same label with every trial judged on the configured hinge.
/// Every metric outside [`fit_loss`] fits on the CPU through logistic IRLS or
/// the coordinate polish, so accepting the combination would silently
/// substitute a different objective for the one the user asked to optimise.
/// The CLI and the web front end turn this into a usage error before any data
/// is read; the search's own dispatch requires the same predicate, so the
/// refusal and the dispatch can never disagree.
pub fn gpu_fit_metric_error(metric: Metric) -> Option<String> {
    if fit_loss(metric).is_some() {
        return None;
    }
    // #230: the rank family is honoured by the exact integer rank polish
    // (`rank_fit_only`), which is a **fit-only** device arm: the evaluator
    // still has no native rank scorer, so the fitness stays on the CPU.
    if rank_metric_signed(metric).is_some() {
        return None;
    }
    // #226: `median` is honoured by the batched exact median polish
    // (`median_fit_only`), also fit-only: the device sorts the residual bits,
    // the CPU scores every candidate with the configured median. #232: the
    // `interquartile` arm is the same stage on the middle-50 % window mean.
    if order_stat_fit_only(metric) {
        return None;
    }
    // #227: `maximum` is honoured by the batched exact maximum-error scan
    // (`maximum_fit_only`), also fit-only: the device reduces the exact
    // `max |r|` and drives the bisection on the error level, the CPU scores
    // every candidate with the configured maximum.
    if maximum_fit_only(metric) {
        return None;
    }
    Some(format!(
        "--fit-strategy gpu minimises squared error, log-squashed loss, mean \
         absolute error, the logistic log-loss, the three hinge forms, the \
         first-difference slope, the \
         exact correlation objectives or the exact rank, median, interquartile \
         and maximum objectives, plus the squared warm start of the \
         signed-bias projection, but --metric {} has no device \
         fit objective, so the GPU arms cannot fit it. Use --metric squared \
         (aic, aicc and bic also fit by least squares), --metric log_squashed, \
         --metric absolute, --metric log_loss, --metric hinge, hinge_ordinary \
         or hinge_squared, --metric slope, --metric correlation, \
         --metric correlation_signed, --metric rank_correlation or \
         rank_correlation_signed, --metric median, --metric interquartile, \
         --metric maximum, --metric signed, or a CPU fit strategy: --fit-strategy exact, auto, \
         linear, varpro or stream.",
        metric.name()
    ))
}

/// #230: `Some(signed)` when `--fit-strategy gpu` can fit `metric` on the
/// device through the batched exact rank polish, `None` otherwise.
///
/// This is deliberately **not** [`fit_loss`]: the batched LM kernel does not
/// minimise Spearman's rho, the rank stage does. It is also not
/// [`DeviceLoss::for_metric`]: the fit dispatch has no rho LM objective, so a run
/// using this arm keeps every fitness value on the CPU. Callers use this
/// predicate for the fit dispatch; the *scoring* gate remains
/// [`crate::metrics::ScoreObjective`] instead.
pub fn rank_fit_only(metric: Metric) -> Option<bool> {
    rank_metric_signed(metric)
}

/// #226/#232: which order statistic of `|r|` an arm scores.
///
/// The two members share the ladder, the batched driver and the device sort;
/// they differ only in the pick. `metric()` is the CPU objective that is the
/// authority for the arm, so a device score can never be compared with a
/// different loss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) enum OrderStat {
    /// `metrics::median_abs`: the middle value, or the mean of the two middles.
    Median,
    /// `metrics::interquartile_mean_abs`: the mean of ranks `[⌊n/4⌋, ⌊3n/4⌋)`.
    Interquartile,
}

impl OrderStat {
    /// The configured CPU metric this statistic is the definition of.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn metric(self) -> Metric {
        match self {
            OrderStat::Median => Metric::Median,
            OrderStat::Interquartile => Metric::Interquartile,
        }
    }

    /// The `what` code `rc_order_stat_score_batch` takes. Keep in sync with
    /// `src/cuda/eval.cu` (`k_order_stat_pick`).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn device_code(self) -> i32 {
        match self {
            OrderStat::Median => 0,
            OrderStat::Interquartile => 1,
        }
    }

    /// The statistic for a metric, or `None` for every other metric.
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    pub(crate) fn for_metric(metric: Metric) -> Option<Self> {
        match metric {
            Metric::Median => Some(OrderStat::Median),
            Metric::Interquartile => Some(OrderStat::Interquartile),
            _ => None,
        }
    }

    /// Stable label for the ledger, the docs and the fallback names.
    #[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
    pub(crate) fn label(self) -> &'static str {
        match self {
            OrderStat::Median => "median",
            OrderStat::Interquartile => "interquartile",
        }
    }
}

/// #226: `true` when `--fit-strategy gpu` can fit `median` on the device
/// through the batched exact median polish, `false` for every other metric.
///
/// Like [`rank_fit_only`] this is a **fit-only** arm, not a [`fit_loss`]: the
/// device selects the exact median of `|pred − y|` (a segmented sort of the
/// residual bits) and never accumulates an SSE. The evaluator cannot score a
/// median, so this predicate selects the fit stage only; the *scoring* gate
/// remains [`crate::metrics::score_dispatch`] and every fitness value stays CPU `f64`.
pub fn median_fit_only(metric: Metric) -> bool {
    metric == Metric::Median
}

/// #232: `true` when `--fit-strategy gpu` can fit `interquartile` on the
/// device through the batched middle-50 % window polish, `false` otherwise.
///
/// Like [`median_fit_only`] this is a **fit-only** arm, not a [`fit_loss`]: the
/// device sorts the `|r|` bit patterns, averages ranks `[⌊n/4⌋, ⌊3n/4⌋)` in
/// `f64` and never accumulates an SSE. The evaluator cannot score the
/// interquartile mean, so this predicate selects the fit stage only.
pub fn interquartile_fit_only(metric: Metric) -> bool {
    metric == Metric::Interquartile
}

/// #226/#232: `true` when `--fit-strategy gpu` fits `metric` through the
/// batched **order-statistic** polish (median or interquartile), the arm those
/// two metrics share.
///
/// Both are fit-only: the device moves constants, the CPU scores and refits.
/// Every dispatch site reads this one predicate, so the arm and the admission
/// gate cannot disagree about which metrics it covers.
pub fn order_stat_fit_only(metric: Metric) -> bool {
    median_fit_only(metric) || interquartile_fit_only(metric)
}

/// #290: route an arm-specific measured cost pair through the common dispatch
/// model. The old helpers answered `n >= floor && gpu_s < cpu_s`; that boolean
/// is now a zero-hysteresis [`crate::dispatch::Dispatcher`] decision, so the
/// arm gates and the generic model cannot drift apart. Zero launch and zero
/// transfer preserve the arm model exactly; the floor is expressed as a named
/// `too_few_rows` refusal instead of a bare comparison.
fn modelled_gpu_worthwhile(
    n: usize,
    p: usize,
    sweeps: usize,
    cpu_s: f64,
    gpu_s: f64,
    min_rows: usize,
) -> bool {
    let mut calibration = crate::dispatch::Calibration::default();
    calibration.hysteresis = 0.0;
    calibration.launch_s = 0.0;
    let mut dispatcher = crate::dispatch::Dispatcher::new(calibration);
    let workload = crate::dispatch::Workload::fit(1, n, p, sweeps)
        .with_costs(cpu_s, gpu_s)
        .with_min_rows(min_rows)
        .with_bytes(0);
    dispatcher.plan(crate::dispatch::Stage::Fit, &workload).route
        == crate::dispatch::Route::Device
}

/// #226: rows below which the device median polish is not worth its per-call
/// latency and the CPU arm stays.
///
/// Derived from [`median_fit_cost`] (measured on the RTX 3060, see
/// `docs/gpu-backend.md` §"Median absolute error fitting"): one call costs a
/// fixed launch/sort setup plus a per-row term, so a small batch of small
/// samples loses to the CPU's single sort. At and above it the modelled device
/// polish is cheaper for every constant count the kernel accepts (`p ≤ 20`). The
/// decision is a row count, never a timing measurement, so it is reproducible.
pub const MEDIAN_GPU_MIN_ROWS: usize = 4_096;

/// #226: modelled wall time of **one** candidate's median fit tail, in
/// seconds, for `sweeps` ladder sweeps and `p` constants.
///
/// Both sides run the same ladder: `sweeps · p` calls of six trials. The CPU
/// side pays one prediction sweep plus one `n log n` sort of `f64` residuals
/// per trial; the device pays one prediction sweep, one segmented radix sort of
/// `u64` keys and one pick per trial, plus a fixed per-call cost. The
/// coefficients are the median-arm measurement recorded in
/// `docs/gpu-backend.md`, not guesses:
///
/// ```text
/// cpu_s = sweeps·p·6·CPU_ROW_S·n
/// gpu_s = sweeps·p·(GPU_CALL_S + 6·GPU_ROW_S·n) + GPU_CALL_S
/// ```
///
/// The CPU term is linear in `n` at the measured sizes: the `n log n` sort is
/// partly paid for by the sequential pass that feeds it (the fit is a linear
/// upper bound from 5 000 to 154 000 rows). `gpu_s` charges the baseline call
/// once, hence the trailing `GPU_CALL_S`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MedianFitCost {
    /// Modelled CPU polish time, seconds.
    pub cpu_s: f64,
    /// Modelled device polish time, seconds.
    pub gpu_s: f64,
}

impl MedianFitCost {
    /// `cpu_s / gpu_s`, the modelled speed-up of the device tail.
    pub fn speedup(&self) -> f64 {
        if self.gpu_s > 0.0 {
            self.cpu_s / self.gpu_s
        } else {
            f64::INFINITY
        }
    }

    /// Whether the model prefers the device for this shape.
    pub fn prefers_gpu(&self) -> bool {
        self.gpu_s < self.cpu_s
    }
}

/// #226: per-row cost of one CPU trial (prediction sweep plus the `f64` sort
/// of the residuals), seconds. Measured mean over 5 000–154 000 rows.
const MEDIAN_CPU_ROW_S: f64 = 3.3e-8;
/// #226: fixed cost of one device call (uploads, CUB size query, buffer
/// allocation, launches and sync), seconds.
const MEDIAN_GPU_CALL_S: f64 = 3.5e-4;
/// #226: per-row cost of one device trial (f64 predict + segmented radix sort
/// of the keys + pick), seconds.
const MEDIAN_GPU_ROW_S: f64 = 3.95e-9;

/// #226: modelled CPU-vs-device cost of the median polish tail.
pub fn median_fit_cost(n: usize, p: usize, sweeps: usize) -> MedianFitCost {
    let nf = n.max(1) as f64;
    let trials = (sweeps.max(1) * p.max(1) * 6) as f64;
    let calls = (sweeps.max(1) * p.max(1)) as f64;
    MedianFitCost {
        cpu_s: trials * MEDIAN_CPU_ROW_S * nf,
        gpu_s: calls * (MEDIAN_GPU_CALL_S + 6.0 * MEDIAN_GPU_ROW_S * nf)
            + MEDIAN_GPU_CALL_S,
    }
}

/// #226: whether the device median polish is predicted to be faster than the
/// CPU polish for a sample of `n` rows and `p` constants.
pub fn median_gpu_fit_worthwhile(n: usize, p: usize, sweeps: usize) -> bool {
    let cost = median_fit_cost(n, p, sweeps);
    modelled_gpu_worthwhile(n, p, sweeps, cost.cpu_s, cost.gpu_s, MEDIAN_GPU_MIN_ROWS)
}

// --- #232: interquartile arm -------------------------------------------------

/// #232: rows below which the device interquartile polish is not worth its
/// per-call latency and the exact CPU arm stays.
///
/// Derived from [`interquartile_fit_cost`] (measured on the RTX 3060, see
/// `docs/gpu-backend.md` §"Interquartile absolute error fitting"): like the
/// median arm the device pays a fixed launch/sort cost per call and wins on
/// rows, so a small sample keeps the CPU's single sort. The decision is a row
/// count, never a timing measurement, so it is reproducible.
pub const INTERQUARTILE_GPU_MIN_ROWS: usize = 4_096;

/// #232: fixed cost of one device interquartile call (uploads, CUB size query,
/// buffer allocation, launches and sync), seconds. Measured: a six-trial call
/// costs 0.18 ms at 2 000 rows and 3.75 ms at 154 000, which is an intercept of
/// ~0.16 ms and a 6·3.9 ns/row slope.
const IQR_GPU_CALL_S: f64 = 1.6e-4;
/// #232: per-row cost of one device interquartile trial (f64 predict, segmented
/// radix sort of the keys, 256-thread window reduction), seconds. Measured
/// slope of the six-trial call: 3.9 ns/row — the parallel window sum is inside
/// the sort's noise, which is why it is below the median arm's 3.95 ns.
const IQR_GPU_ROW_S: f64 = 3.9e-9;

/// #232: modelled CPU-vs-device cost of the interquartile polish tail.
///
/// Both sides run `sweeps · p` calls of six trials. The CPU side is exactly the
/// median arm's per-trial work (one prediction sweep plus one `n log n` sort of
/// `f64` residuals, hence the shared [`MEDIAN_CPU_ROW_S`]); the device side is
/// the same sort as the median arm plus a **parallel** 256-thread window sum
/// over ~`n/2` keys, whose measured cost is inside the sort's noise (the
/// per-row coefficient is 3.9 ns, below the median's 3.95 ns). Both arms keep
/// the median arm's cost shape:
///
/// ```text
/// cpu_s = sweeps·p·6·MEDIAN_CPU_ROW_S·n
/// gpu_s = sweeps·p·(IQR_GPU_CALL_S + 6·IQR_GPU_ROW_S·n) + IQR_GPU_CALL_S
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterquartileFitCost {
    /// Modelled CPU polish time, seconds.
    pub cpu_s: f64,
    /// Modelled device polish time, seconds.
    pub gpu_s: f64,
}

impl InterquartileFitCost {
    /// `cpu_s / gpu_s`, the modelled speed-up of the device tail.
    pub fn speedup(&self) -> f64 {
        if self.gpu_s > 0.0 {
            self.cpu_s / self.gpu_s
        } else {
            f64::INFINITY
        }
    }

    /// Whether the model prefers the device for this shape.
    pub fn prefers_gpu(&self) -> bool {
        self.gpu_s < self.cpu_s
    }
}

/// #232: modelled CPU-vs-device cost of the interquartile polish tail, in
/// seconds.
///
/// The CPU side deliberately uses the median arm's per-trial coefficient: the
/// two metrics sort the same residual multiset, so the *shape* is identical.
/// The measured IQR runs (RTX 3060, see `docs/gpu-backend.md`) take longer per
/// trial because the IQR ladder more often improves on every sweep and so runs
/// all of them; charging the median's coefficient therefore under-counts the
/// CPU side and makes the admission model conservative.
pub fn interquartile_fit_cost(n: usize, p: usize, sweeps: usize) -> InterquartileFitCost {
    let nf = n.max(1) as f64;
    let trials = (sweeps.max(1) * p.max(1) * 6) as f64;
    let calls = (sweeps.max(1) * p.max(1)) as f64;
    InterquartileFitCost {
        cpu_s: trials * MEDIAN_CPU_ROW_S * nf,
        gpu_s: calls * (IQR_GPU_CALL_S + 6.0 * IQR_GPU_ROW_S * nf) + IQR_GPU_CALL_S,
    }
}

/// #232: whether the device interquartile polish is predicted to be faster
/// than the exact CPU arm for a sample of `n` rows and `p` constants.
pub fn interquartile_gpu_fit_worthwhile(n: usize, p: usize, sweeps: usize) -> bool {
    let cost = interquartile_fit_cost(n, p, sweeps);
    modelled_gpu_worthwhile(
        n,
        p,
        sweeps,
        cost.cpu_s,
        cost.gpu_s,
        INTERQUARTILE_GPU_MIN_ROWS,
    )
}

/// #227: `true` when `--fit-strategy gpu` can fit `maximum` on the device
/// through the batched exact maximum-error polish, `false` for every other
/// metric.
///
/// Like [`rank_fit_only`] and [`median_fit_only`] this is a **fit-only** arm,
/// not a [`fit_loss`]: the device reduces the exact `max |r|` (an order-free
/// integer max over the `|r|` bit patterns) and drives the bisection on the
/// error level, and the CPU scores every candidate with the configured
/// maximum. The *scoring* gate is [`crate::metrics::score_dispatch`] (#287), so a
/// `--metric maximum` run reports the `cpu` backend with that reason.
///
/// A **weighted** maximum is refused: `weights_supported` excludes `Maximum`
/// (`metrics::score_weighted` returns `+inf` for it), so there is no weighted
/// objective to fit and the device must not invent `max √wᵢ|rᵢ|`.
pub fn maximum_fit_only(metric: Metric) -> bool {
    metric == Metric::Maximum
}

/// True when every constant of `tree` enters affinely, so the correlation
/// optimum is the weighted least-squares solution computed on the CPU.
pub fn is_affine_correlation_tree(tree: &Node) -> bool {
    correlation::is_affine(&flatten(tree))
}

/// True when a device proposal for `metric` passes the exact `f64` gate
/// ([`gate_device_proposal`]) before it replaces the starting constants, and
/// so cannot run in the ungated pipeline write-back.
pub fn device_fit_is_gated(metric: Metric) -> bool {
    matches!(
        metric,
        Metric::LogLoss | Metric::Correlation | Metric::CorrelationSigned | Metric::Signed
    )
}

/// True when the deferred fit admits every candidate with constants at any row
/// count: the CPU arm fits each of them, so the `max(32, pop/4)` fraction would
/// leave the gated arms with a smaller fit set than the exact arm.
pub fn admits_every_candidate(metric: Metric) -> bool {
    matches!(
        metric,
        Metric::Correlation | Metric::CorrelationSigned | Metric::Signed
    )
}

/// #227: rows below which the device maximum-error polish is not worth its
/// per-call latency and the exact CPU arm stays.
///
/// Derived from [`maximum_fit_cost`] (measured on the RTX 3060, see
/// `docs/gpu-backend.md` §"Maximum absolute error fitting"): the bisection on
/// the error level calls the scan once per round, so a small sample pays more
/// in per-call latency than it saves in row work. The paired measurement with
/// the search's minimum admitted batch (32 candidates) shows the device ahead
/// even at 256 rows (2.6×), so 512 rows is the conservative floor: at or above
/// it the model predicts a speed-up for **every** constant count the kernel
/// accepts (`p = 1..=20`), not just the measured `p = 2`. The decision is a row
/// count, never a timing measurement, so it is reproducible.
pub const MAXIMUM_GPU_MIN_ROWS: usize = 512;

/// #227: modelled wall time of **one** candidate's maximum-error fit tail, in
/// seconds, for `sweeps` sweeps and `p` constants.
///
/// ```text
/// cpu_s = START_S + sweeps·p·6·CPU_PROBE_FRACTION·CPU_EVAL_ROW_S·n
/// gpu_s = START_S + calls·GPU_CALL_S + sweeps·ROUNDS·p·GPU_SCAN_ROW_S·n
/// calls = 2 + sweeps·(ROUNDS + 1)
/// ```
///
/// The CPU side is `coordinate_polish`: `sweeps·p` constants × six fixed
/// geometric probes, one full `f64` prediction sweep each. The device side is
/// the baseline scan plus, per sweep, `ROUNDS` level scans (each a forward plus
/// an adjoint sweep over the rows) and one batched proposal score; every
/// coordinate of a candidate rides in **one** call, which is why the device
/// term scales with `p` per row but not per call. `GPU_CALL_S` is the
/// per-candidate share of one call at the search's minimum admitted batch
/// (32 candidates).
///
/// `coordinate_polish` accepts the first improving rung of a constant and stops
/// at the first sweep without a gain, so on candidates that the squared fit has
/// already placed it makes only `CPU_PROBE_FRACTION` of the `sweeps·p·6` score
/// calls of the full ladder. That share is counted, not timed (see
/// `the_cpu_maximum_polish_makes_the_counted_share_of_the_full_ladder`). The
/// device coefficients are the paired measurement in `docs/gpu-backend.md`
/// §"Maximum absolute error fitting" (RTX 3060, p = 2, 32 candidates,
/// `--fit-iters 8`): 9.1 / 10.4 / 74.2 ms at 256 / 1 024 / 8 192 rows. The CPU
/// row cost is the `measure_the_cpu_maximum_polish_row_cost` measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaximumFitCost {
    /// Modelled CPU polish time, seconds.
    pub cpu_s: f64,
    /// Modelled device polish time, seconds.
    pub gpu_s: f64,
}

impl MaximumFitCost {
    /// `cpu_s / gpu_s`, the modelled speed-up of the device tail.
    pub fn speedup(&self) -> f64 {
        if self.gpu_s > 0.0 {
            self.cpu_s / self.gpu_s
        } else {
            f64::INFINITY
        }
    }

    /// Whether the model prefers the device for this shape.
    pub fn prefers_gpu(&self) -> bool {
        self.gpu_s < self.cpu_s
    }
}

/// #227: fixed cost of the squared LM warm start (both sides run one), seconds.
const MAXIMUM_START_S: f64 = 1.5e-4;
/// #227: per-row cost of one CPU score call of the polish (one prediction
/// sweep in `f64` plus the max fold), seconds.
const MAXIMUM_CPU_EVAL_ROW_S: f64 = 9.0e-9;
/// #733: share of the full ladder (`sweeps·p·6` score calls) that the CPU
/// polish makes on candidates the squared fit has already placed.
const MAXIMUM_CPU_PROBE_FRACTION: f64 = 0.45;
/// #227: per-candidate share of one device scan call (one packed upload, one
/// launch, one event synchronisation and one download), seconds.
const MAXIMUM_GPU_CALL_S: f64 = 8.2e-7;
/// #227: per-row, per-coordinate cost of one device level scan (the `f64`
/// forward plus the adjoint sweep), seconds.
const MAXIMUM_GPU_SCAN_ROW_S: f64 = 5.0e-10;

/// #227: modelled CPU-vs-device cost of the maximum-error polish tail.
pub fn maximum_fit_cost(n: usize, p: usize, sweeps: usize) -> MaximumFitCost {
    let nf = n.max(1) as f64;
    let sweeps = sweeps.max(1) as f64;
    let rounds = minimax::MINIMAX_BISECT_ROUNDS as f64;
    let p = p.max(1) as f64;
    let probes = sweeps * p * 6.0 * MAXIMUM_CPU_PROBE_FRACTION;
    let calls = 2.0 + sweeps * (rounds + 1.0);
    let scans = sweeps * rounds * p;
    MaximumFitCost {
        cpu_s: MAXIMUM_START_S + probes * MAXIMUM_CPU_EVAL_ROW_S * nf,
        gpu_s: MAXIMUM_START_S + calls * MAXIMUM_GPU_CALL_S + scans * MAXIMUM_GPU_SCAN_ROW_S * nf,
    }
}

/// #227: whether the device maximum-error polish is predicted to be faster
/// than the CPU polish for a sample of `n` rows and `p` constants.
pub fn maximum_gpu_fit_worthwhile(n: usize, p: usize, sweeps: usize) -> bool {
    let cost = maximum_fit_cost(n, p, sweeps);
    modelled_gpu_worthwhile(n, p, sweeps, cost.cpu_s, cost.gpu_s, MAXIMUM_GPU_MIN_ROWS)
}

/// #116: the largest design matrix (`rows × constants`) the linear arm will
/// materialise. Above it the exact LM path runs, so a large dataset never pays
/// an unbounded allocation. 8M cells is 64 MiB of `f64` at the cap.
const LINEAR_MAX_CELLS: usize = 8_000_000;

/// #116: largest number of constants the linear arm will solve for.
const LINEAR_MAX_CONSTANTS: usize = 64;

/// #116: pre-registered rank tolerance for the column-scaled QR. Every column
/// is normalised to unit 2-norm before factorisation, so a trailing pivot norm
/// at or below this is treated as rank-deficient and the tree falls back to the
/// exact LM path.
const LINEAR_RANK_TOL: f64 = 1e-12;

/// #116: process-wide counters for `--fit-report`. They are diagnostics only;
/// no search decision reads them, so they cannot change a trajectory.
static LINEAR_FITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VARPRO_FITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static STREAM_FITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static EXACT_FITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GPU_FITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GPU_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GPU_REFITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// #116: all arm counts since process start. Kept as a struct so new arms do
/// not change the meaning of older report fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FitArmCounts {
    pub linear: u64,
    pub varpro: u64,
    pub stream: u64,
    pub exact: u64,
    pub gpu: u64,
    pub gpu_fallbacks: u64,
    pub gpu_refits: u64,
    /// #611: fits that ran on a reweighted L1 schedule.
    pub irls_reweighted: u64,
}

impl FitArmCounts {
    /// Difference from an earlier reading (for one run in a reused process).
    pub fn since(self, before: FitArmCounts) -> FitArmCounts {
        FitArmCounts {
            linear: self.linear.saturating_sub(before.linear),
            varpro: self.varpro.saturating_sub(before.varpro),
            stream: self.stream.saturating_sub(before.stream),
            exact: self.exact.saturating_sub(before.exact),
            gpu: self.gpu.saturating_sub(before.gpu),
            gpu_fallbacks: self.gpu_fallbacks.saturating_sub(before.gpu_fallbacks),
            gpu_refits: self.gpu_refits.saturating_sub(before.gpu_refits),
            irls_reweighted: self.irls_reweighted.saturating_sub(before.irls_reweighted),
        }
    }

    pub fn total(self) -> u64 {
        self.linear + self.varpro + self.stream + self.exact
    }
}

/// #116: `(linear, exact-LM)` fit-arm calls since process start.
///
/// Retained for callers written before the portfolio grew. Use
/// [`fit_arm_counts_full`] to see VarPro, stream and GPU counts as well; the
/// second value here counts only calls that ended in the historical LM arm.
pub fn fit_arm_counts() -> (u64, u64) {
    let counts = fit_arm_counts_full();
    (counts.linear, counts.exact)
}

/// #116: all arm counts since process start.
pub fn fit_arm_counts_full() -> FitArmCounts {
    use std::sync::atomic::Ordering;
    FitArmCounts {
        linear: LINEAR_FITS.load(Ordering::Relaxed),
        varpro: VARPRO_FITS.load(Ordering::Relaxed),
        stream: STREAM_FITS.load(Ordering::Relaxed),
        exact: EXACT_FITS.load(Ordering::Relaxed),
        gpu: GPU_FITS.load(Ordering::Relaxed),
        gpu_fallbacks: GPU_FALLBACKS.load(Ordering::Relaxed),
        gpu_refits: GPU_REFITS.load(Ordering::Relaxed),
        irls_reweighted: reweighted::fits(),
    }
}

/// #169: record one batched-GPU outcome (`true` = usable, `false` = fallback).
pub(crate) fn note_gpu_fit(usable: bool) {
    use std::sync::atomic::Ordering;
    if usable {
        GPU_FITS.fetch_add(1, Ordering::Relaxed);
    } else {
        GPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
    }
}

/// #169: record one exact CPU `f64` finalist refit.
pub(crate) fn note_gpu_refit() {
    GPU_REFITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

// #169: batched-GPU fit accounting. `GPU_FITS` counts candidates the kernel
// completed with a usable result; `GPU_FALLBACKS` counts candidates the search
// then refit on the CPU (unsupported tree, non-finite row, ill-conditioned
// normal equations, or no device). `GPU_REFITS` counts the exact finalist
// refits performed before reporting. Diagnostics only; no decision reads them.
/// #169: `(gpu, fallback, exact_refit)` counts since process start.
pub fn gpu_fit_counts() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering;
    (
        GPU_FITS.load(Ordering::Relaxed),
        GPU_FALLBACKS.load(Ordering::Relaxed),
        GPU_REFITS.load(Ordering::Relaxed),
    )
}

/// #169: largest number of constants the batched GPU kernel fits.
///
/// The kernel is instantiated for 16 constants with a 256-row chunk (about
/// 39.7 KB of shared memory) and for 20 constants with a 128-row chunk (about
/// 38.1 KB). Both fit two blocks per SM on `sm_86`; the larger alternative,
/// 20 constants with a 256-row chunk, needs about 49.6 KB and only one block
/// per SM. Any candidate with more than this many constants is labelled
/// `too_many_constants` and refit by the exact CPU arm.
pub const GPU_FIT_MAX_CONSTANTS: usize = 20;

/// #169: largest flattened program (nodes) the batched GPU kernel fits.
pub const GPU_FIT_MAX_NODES: usize = 96;

/// #169: fit-plan opcodes, kept numerically identical to the evaluator
/// opcodes in `src/gpu.rs` / `src/cuda/eval.cu` so the two kernels share the
/// arithmetic cases.
pub(crate) mod gpu_op {
    pub const CONST: u32 = 0;
    pub const VAR: u32 = 1;
    pub const ADD: u32 = 2;
    pub const SUB: u32 = 3;
    pub const MUL: u32 = 4;
    pub const DIV: u32 = 5;
    pub const SIN: u32 = 6;
    pub const COS: u32 = 7;
    pub const TAN: u32 = 8;
    pub const EXP: u32 = 9;
    pub const LOG: u32 = 10;
    pub const SQRT: u32 = 11;
    pub const ABS: u32 = 12;
    pub const TANH: u32 = 13;
    pub const SIG: u32 = 14;
    pub const SQUARE: u32 = 15;
    pub const CUBE: u32 = 16;
    pub const NEG: u32 = 17;
    pub const GAUSS: u32 = 18;
    pub const POW: u32 = 20;
    pub const SINH: u32 = 21;
    pub const COSH: u32 = 22;
    pub const ERF: u32 = 28;
    pub const ERFC: u32 = 29;
    pub const IF: u32 = 32;
    pub const STEP: u32 = 19;
    pub const FLOOR: u32 = 23;
    pub const CEIL: u32 = 24;
    pub const ROUND: u32 = 25;
    pub const MOD: u32 = 26;
    pub const ATAN2: u32 = 27;
    pub const MIN: u32 = 30;
    pub const MAX: u32 = 31;
    pub const SIGN: u32 = 33;
    pub const EQUAL: u32 = 34;
    pub const LESS: u32 = 35;
    pub const LESS_OR_EQUAL: u32 = 36;
    pub const GREATER: u32 = 37;
    pub const GREATER_OR_EQUAL: u32 = 38;
    pub const AND: u32 = 39;
    pub const OR: u32 = 40;
    pub const XOR: u32 = 41;
    pub const NOT: u32 = 42;
}

/// #169: map an operator to the fit kernel's opcode. Only operators with a
/// value and adjoint sweep (a zero or piecewise subgradient counts) are
/// eligible; everything else (`asinh`, `acosh`, `atanh`, constraint, block,
/// aggregate and meta operators) makes the candidate fall back to the CPU.
fn gpu_fit_opcode(op: Op) -> Option<u32> {
    use gpu_op as g;
    use Op::*;
    Some(match op {
        Const => g::CONST,
        Input => g::VAR,
        Add => g::ADD,
        Sub => g::SUB,
        Mul => g::MUL,
        Div => g::DIV,
        Sin => g::SIN,
        Cos => g::COS,
        Tan => g::TAN,
        Exp => g::EXP,
        Ln => g::LOG,
        Sqrt => g::SQRT,
        Abs => g::ABS,
        Tanh => g::TANH,
        Logistic => g::SIG,
        Square => g::SQUARE,
        Cube => g::CUBE,
        Neg => g::NEG,
        Gauss => g::GAUSS,
        Pow => g::POW,
        If => g::IF,
        Step => g::STEP,
        Floor => g::FLOOR,
        Ceil => g::CEIL,
        Round => g::ROUND,
        Mod => g::MOD,
        Atan2 => g::ATAN2,
        Min => g::MIN,
        Max => g::MAX,
        Sign => g::SIGN,
        Equal => g::EQUAL,
        Less => g::LESS,
        LessOrEqual => g::LESS_OR_EQUAL,
        Greater => g::GREATER,
        GreaterOrEqual => g::GREATER_OR_EQUAL,
        And => g::AND,
        Or => g::OR,
        Xor => g::XOR,
        Not => g::NOT,
        Sinh => g::SINH,
        Cosh => g::COSH,
        Erf => g::ERF,
        Erfc => g::ERFC,
        Asinh => g::SINH,
        _ => return None,
    })
}

/// #169: a candidate flattened for the batched GPU fit kernel.
///
/// The program is a postorder array of `4`-word records `[op, kid0, kid1,
/// slot]` (`if` keeps its third child in the slot word); constants are kept in
/// `c0` so the kernel can move them, and `flat`
/// is retained so the fitted values can be written back into the tree exactly
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[cfg_attr(not(any(feature = "cuda", test)), allow(dead_code))]
pub(crate) struct GpuFitPlan {
    pub(crate) words: Vec<u32>,
    pub(crate) nconst: usize,
    pub(crate) c0: Vec<f64>,
    /// #230: slots in the order `const_positions` visits the constant nodes,
    /// which is the order the CPU coordinate polish moves them in. The CUDA
    /// rank polish walks this list so a batch commits the same first improver.
    pub(crate) order: Vec<usize>,
    /// #224: the free affine pair (`scale`, `offset`) as constant slots, `-1`
    /// when absent. The correlation kernel freezes these slots and
    /// renormalises them; other metrics ignore the field.
    pub(crate) gauge: [i32; 2],
    flat: Flat,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl GpuFitPlan {
    /// Write `c` back into `tree`'s constant slots.
    pub(crate) fn apply(&self, tree: &mut Node, c: &[f64]) {
        write_constants(tree, &self.flat, c);
    }
}

/// #169: why a candidate cannot be offered to the batched GPU fit kernel.
///
/// These are the structural rejection reasons the admission policy labels
/// separately from the kernel's runtime statuses (ill-conditioned/non-finite)
/// and from the search-level "too few rows" guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFitReject {
    /// Too many constants for the kernel's instantiations (`p > 20`).
    TooManyConstants,
    /// The flattened program exceeds [`GPU_FIT_MAX_NODES`].
    TooManyNodes,
    /// The tree has no constants to fit.
    NoConstants,
    /// Block bodies share constants; the CPU path owns those.
    SharedConstants,
    /// An operator without an analytic value/adjoint pair.
    UnsupportedOp,
    /// #1024: a threshold constant under `--fit-thresholds`; the exact CPU arm
    /// fits it so the device never returns a different answer.
    ThresholdConstant,
}

impl GpuFitReject {
    /// Stable label used by the JSON ledger and the docs.
    pub fn label(self) -> &'static str {
        match self {
            GpuFitReject::TooManyConstants => "too_many_constants",
            GpuFitReject::TooManyNodes => "too_many_nodes",
            GpuFitReject::NoConstants => "no_constants",
            GpuFitReject::SharedConstants => "shared_constants",
            GpuFitReject::UnsupportedOp => "unsupported_op",
            GpuFitReject::ThresholdConstant => "threshold_constant",
        }
    }
}

/// #169: build the GPU fit plan for `tree`, or say why it is ineligible.
/// #1024: with `thresholds` set, a tree with a threshold constant stays on the
/// CPU arm that fits it.
pub(crate) fn gpu_fit_plan_reason(tree: &Node, thresholds: bool) -> Result<GpuFitPlan, GpuFitReject> {
    let f = flatten(tree);
    if f.nconst == 0 {
        return Err(GpuFitReject::NoConstants);
    }
    if thresholds && !thresholds::threshold_constants(tree).is_empty() {
        return Err(GpuFitReject::ThresholdConstant);
    }
    if f.nconst > GPU_FIT_MAX_CONSTANTS {
        return Err(GpuFitReject::TooManyConstants);
    }
    if f.op.len() > GPU_FIT_MAX_NODES {
        return Err(GpuFitReject::TooManyNodes);
    }
    if !f.shared.is_empty() {
        return Err(GpuFitReject::SharedConstants); // the CPU path owns block bodies
    }
    let mut words = Vec::with_capacity(f.op.len() * 4);
    for i in 0..f.op.len() {
        let op = match gpu_fit_opcode(f.op[i]) {
            Some(op) => op,
            None => return Err(GpuFitReject::UnsupportedOp),
        };
        let kids = &f.kids[i];
        let k0 = kids.first().copied().unwrap_or(0) as u32;
        let k1 = kids.get(1).copied().unwrap_or(0) as u32;
        let slot = if f.op[i] == Op::If {
            kids.get(2).copied().unwrap_or(0) as u32
        } else if f.cslot[i] >= 0 {
            f.cslot[i] as u32
        } else if f.op[i] == Op::Input {
            f.val[i] as u32
        } else {
            u32::MAX
        };
        words.extend_from_slice(&[op, k0, k1, slot]);
    }
    let mut c0 = vec![0.0; f.nconst];
    for i in 0..f.op.len() {
        if f.cslot[i] >= 0 {
            c0[f.cslot[i] as usize] = f.val[i];
        }
    }
    // #230: map pre-order tree positions onto constant slots. A block body
    // aliases one slot from several tree positions, so the two orderings stop
    // being a permutation; such a tree is rejected by `SharedConstants` above.
    let mut positions = Vec::with_capacity(f.nconst);
    let mut counter = 0usize;
    const_positions(tree, &mut positions, &mut counter);
    if positions.len() != f.nconst {
        return Err(GpuFitReject::SharedConstants);
    }
    let mut slot_of_pos = vec![usize::MAX; counter.max(1)];
    for (slot, &pos) in f.slot_pos.iter().enumerate() {
        if pos >= slot_of_pos.len() || slot_of_pos[pos] != usize::MAX {
            return Err(GpuFitReject::SharedConstants);
        }
        slot_of_pos[pos] = slot;
    }
    let mut order = Vec::with_capacity(f.nconst);
    for &pos in &positions {
        let slot = slot_of_pos.get(pos).copied().unwrap_or(usize::MAX);
        if slot == usize::MAX {
            return Err(GpuFitReject::SharedConstants);
        }
        order.push(slot);
    }
    let gauge = correlation::gauge_of(&f).slots();
    Ok(GpuFitPlan {
        words,
        nconst: f.nconst,
        c0,
        order,
        gauge,
        flat: f,
    })
}

/// #169: build the GPU fit plan for `tree`, or `None` when the candidate must
/// stay on the CPU (non-affine block bodies, too many constants or nodes, or an
/// operator without an analytic GPU derivative).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn gpu_fit_plan(tree: &Node) -> Option<GpuFitPlan> {
    gpu_fit_plan_reason(tree, false).ok()
}

/// Whether `tree` has no constant to fit. The check precedes every other plan
/// reject, so it needs no settings.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn has_no_fit_constants(tree: &Node) -> bool {
    flatten(tree).nconst == 0
}

/// Flattened expression: children always precede parents, so index order is a
/// post-order and the backward (adjoint) sweep is a simple descending loop.
struct Flat {
    op: Vec<Op>,
    val: Vec<f64>,
    kids: Vec<Vec<usize>>,
    /// constant slot for `Const` nodes, `-1` otherwise
    cslot: Vec<i32>,
    root: usize,
    nconst: usize,
    /// Shared constant nodes inside block bodies, keyed by (block slot,
    /// constant ordinal in that body). Every use of a block maps its body
    /// constants to the same flat node, so one constant is fitted once and all
    /// uses follow.
    shared: std::collections::HashMap<(usize, usize), usize>,
    /// The constant slots of ordinary (non-body) constants, in the same order
    /// as `const_positions` visits them. Body constants are omitted.
    normal_order: Vec<usize>,
    /// #230: pre-order node index (`expr::nth` numbering) of each constant
    /// slot, indexed by slot. `slot_pos[s]` is the tree position that holds
    /// slot `s`, which is what maps the CUDA slot order onto the CPU polish's
    /// `const_positions` order.
    slot_pos: Vec<usize>,
    /// Pre-order counter used to fill `slot_pos`.
    next_pos: usize,
}

fn push_flat(f: &mut Flat, op: Op, val: f64, kids: Vec<usize>, cslot: i32) -> usize {
    f.op.push(op);
    f.val.push(val);
    f.kids.push(kids);
    f.cslot.push(cslot);
    f.op.len() - 1
}

fn build(n: &Node, f: &mut Flat) -> usize {
    let my_pos = f.next_pos;
    f.next_pos += 1;
    // A block call is inlined for the fit: the body is built in parameter
    // space, its parameter leaves are replaced by the argument sub-trees, and
    // its constants are shared (see `Flat::shared`).
    if let Some(slot) = n.op.custom_slot() {
        let args: Vec<usize> = n.kids.iter().map(|k| build(k, f)).collect();
        if let Some(block) = &n.block {
            let mut ordinal = 0;
            return build_body(&block.body, f, slot, &args, &mut ordinal);
        }
        return push_flat(f, Op::Const, f64::NAN, Vec::new(), -1);
    }
    let mut kids = Vec::with_capacity(n.kids.len());
    for k in &n.kids {
        kids.push(build(k, f));
    }
    let slot = if n.op == Op::Const {
        let s = f.nconst as i32;
        f.nconst += 1;
        f.normal_order.push(s as usize);
        f.slot_pos.push(my_pos);
        s
    } else {
        -1
    };
    push_flat(f, n.op, n.val, kids, slot)
}

/// Build one block body. `slot` identifies the block whose constants are
/// shared, `args` are the flat indices of the call's argument sub-trees (for
/// `Input(i)`) and `ordinal` counts the body's constants in traversal order.
fn build_body(
    n: &Node,
    f: &mut Flat,
    slot: usize,
    args: &[usize],
    ordinal: &mut usize,
) -> usize {
    if n.op == Op::Input {
        let i = n.val as usize;
        return args.get(i).copied().unwrap_or_else(|| {
            push_flat(f, Op::Const, f64::NAN, Vec::new(), -1)
        });
    }
    if n.op == Op::Const {
        let ord = *ordinal;
        *ordinal += 1;
        if let Some(&ix) = f.shared.get(&(slot, ord)) {
            return ix;
        }
        let s = f.nconst as i32;
        f.nconst += 1;
        let ix = push_flat(f, Op::Const, n.val, Vec::new(), s);
        f.shared.insert((slot, ord), ix);
        return ix;
    }
    if let Some(inner) = n.op.custom_slot() {
        // A block used inside another block: its arguments are in the outer
        // body's parameter space, then its own body gets a fresh ordinal.
        let arg_ix: Vec<usize> = n
            .kids
            .iter()
            .map(|k| build_body(k, f, slot, args, ordinal))
            .collect();
        if let Some(block) = &n.block {
            let mut inner_ord = 0;
            return build_body(&block.body, f, inner, &arg_ix, &mut inner_ord);
        }
        return push_flat(f, Op::Const, f64::NAN, Vec::new(), -1);
    }
    let kids: Vec<usize> = n
        .kids
        .iter()
        .map(|k| build_body(k, f, slot, args, ordinal))
        .collect();
    push_flat(f, n.op, n.val, kids, -1)
}

fn flatten(root: &Node) -> Flat {
    let mut f = Flat {
        op: Vec::new(),
        val: Vec::new(),
        kids: Vec::new(),
        cslot: Vec::new(),
        root: 0,
        nconst: 0,
        shared: std::collections::HashMap::new(),
        normal_order: Vec::new(),
        slot_pos: Vec::new(),
        next_pos: 0,
    };
    f.root = build(root, &mut f);
    f
}

/// Pre-order node indices of `Const` nodes, matching `expr::nth` indexing.
fn const_positions(n: &Node, out: &mut Vec<usize>, counter: &mut usize) {
    let mine = *counter;
    *counter += 1;
    if n.op == Op::Const {
        out.push(mine);
    }
    for k in &n.kids {
        const_positions(k, out, counter);
    }
}

#[inline]
fn value_of(op: Op, kids: &[usize], v: &[f64], node_val: f64) -> f64 {
    let x = |j: usize| kids.get(j).map_or(f64::NAN, |&k| v[k]);
    apply_op(op, x(0), x(1), x(2), node_val)
}

/// One operator on its operand values `a0..a2`. Shared by the row evaluator and
/// the column-tile forward pass.
#[inline(always)]
fn apply_op(op: Op, a0: f64, a1: f64, a2: f64, node_val: f64) -> f64 {
    use Op::*;
    let a = |j: usize| [a0, a1, a2][j];
    match op {
        Const => node_val,
        Input => node_val, // unused: inputs are folded in below
        Neg => -a(0),
        // Every operator follows the rule of `expr::eval` (docs/operator-semantics.md).
        Exp => {
            let x = a(0);
            if x > 700.0 {
                f64::INFINITY
            } else {
                x.exp()
            }
        }
        Ln => expr::ln(a(0)),
        Abs => a(0).abs(),
        Sqrt => a(0).sqrt(),
        Sin => a(0).sin(),
        Cos => a(0).cos(),
        Tan => a(0).tan(),
        Sinh => a(0).sinh(),
        Cosh => a(0).cosh(),
        Tanh => a(0).tanh(),
        Logistic => {
            let x = a(0);
            1.0 / (1.0 + (-x).exp())
        }
        Step => {
            if a(0) > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        Gauss => {
            let x = a(0);
            (-x * x).exp()
        }
        Square => a(0) * a(0),
        Cube => a(0) * a(0) * a(0),
        Floor => a(0).floor(),
        Ceil => a(0).ceil(),
        Round => a(0).round(),
        Sign => {
            let x = a(0);
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else if x == 0.0 {
                0.0
            } else {
                f64::NAN
            }
        }
        Erf => expr::erf(a(0)),
        Erfc => expr::erf(a(0)),
        Asinh => a(0).asinh(),
        Acosh => {
            let x = a(0);
            if x >= 1.0 {
                x.acosh()
            } else {
                f64::NAN
            }
        }
        Atanh => {
            let x = a(0);
            if x.abs() < 1.0 {
                x.atanh()
            } else {
                f64::NAN
            }
        }
        Add => a(0) + a(1),
        Sub => a(0) - a(1),
        Mul => a(0) * a(1),
        // #87: `expr::eval` rejects a near-zero denominator with NaN.
        Div => {
            let b = a(1);
            if b.abs() < 1e-12 {
                f64::NAN
            } else {
                a(0) / b
            }
        }
        Pow => expr::pow(a(0), a(1)),
        Mod => {
            let (x, b) = (a(0), a(1));
            if !x.is_finite() || !b.is_finite() || b.abs() < 1e-12 {
                f64::NAN
            } else {
                x - b * (x / b).floor()
            }
        }
        Min => {
            let (x, y) = (a(0), a(1));
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else {
                x.min(y)
            }
        }
        Max => {
            let (x, y) = (a(0), a(1));
            if x.is_nan() || y.is_nan() {
                f64::NAN
            } else {
                x.max(y)
            }
        }
        Atan2 => a(0).atan2(a(1)),
        If => {
            if a(0) > 0.0 {
                a(1)
            } else {
                a(2)
            }
        }
        Equal => cmp_f(a(0), a(1), |x, y| x == y),
        Less => cmp_f(a(0), a(1), |x, y| x < y),
        LessOrEqual => cmp_f(a(0), a(1), |x, y| x <= y),
        Greater => cmp_f(a(0), a(1), |x, y| x > y),
        GreaterOrEqual => cmp_f(a(0), a(1), |x, y| x >= y),
        And => logical(a(0), a(1), |x, y| x && y),
        Or => logical(a(0), a(1), |x, y| x || y),
        Xor => logical(a(0), a(1), |x, y| x != y),
        Not => match truth(a(0)) {
            Some(t) => {
                if t {
                    0.0
                } else {
                    1.0
                }
            }
            None => f64::NAN,
        },
        Require | Constrain => {
            if a(0) > 0.0 {
                a(0)
            } else {
                f64::NAN
            }
        }
        Between => {
            let (v, lo, hi) = (a(0), a(1), a(2));
            if lo <= v && v <= hi {
                v
            } else {
                f64::NAN
            }
        }
        // Meta operators return the structural value cached on the node. It is
        // row-independent by construction; the flat copy keeps it so a fitted
        // constant inside the argument cannot change it.
        Complexity | Variables | Constants | Contains | ContainsOp => node_val,
        // An aggregate's cached dataset value, likewise copied into the flat
        // representation and never recomputed per row.
        Agg(_) => node_val,
        // Block calls are inlined by `build`, so no custom operator reaches
        // the flat representation.
        Custom0 | Custom1 | Custom2 | Custom3 => f64::NAN,
    }
}

/// Truthiness of a value for the logical operators: `None` for `NaN`, otherwise
/// whether it is strictly positive.
#[inline]
fn truth(v: f64) -> Option<bool> {
    if v.is_nan() {
        None
    } else {
        Some(v > 0.0)
    }
}

/// 0/1 comparison, `NaN` if an operand is `NaN` (mirrors `expr::eval`).
#[inline]
fn cmp_f(a: f64, b: f64, f: impl Fn(f64, f64) -> bool) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if f(a, b) {
        1.0
    } else {
        0.0
    }
}

/// 0/1 logical operator on the truthiness of its arguments.
#[inline]
fn logical(a: f64, b: f64, f: impl Fn(bool, bool) -> bool) -> f64 {
    match (truth(a), truth(b)) {
        (Some(x), Some(y)) => {
            if f(x, y) {
                1.0
            } else {
                0.0
            }
        }
        _ => f64::NAN,
    }
}

/// Evaluate one row into `v` (length = number of flat nodes). Constants read
/// from `c[slot]`. Inputs are read from `x`.
fn eval_row(f: &Flat, x: &[f64], c: &[f64], v: &mut [f64]) {
    for i in 0..f.op.len() {
        v[i] = if f.cslot[i] >= 0 {
            c[f.cslot[i] as usize]
        } else if f.op[i] == Op::Input {
            let idx = f.val[i] as usize;
            if idx < x.len() {
                x[idx]
            } else {
                f64::NAN
            }
        } else {
            value_of(f.op[i], &f.kids[i], v, f.val[i])
        };
    }
}

/// Set the gradient of `out` w.r.t. the constants into `g`.
fn backward(f: &Flat, v: &[f64], adj: &mut [f64], g: &mut [f64]) {
    backward_impl(f, v, adj, Some(g), None);
}

/// The adjoint (reverse-mode) sweep shared by the constant fit and the
/// variable-sensitivity report.
///
/// Seeded with `adj[root] = 1`, it accumulates the derivative of the root into
/// either the constant slots (`const_grad`) or the input leaves (`input_grad`).
/// Passing only one of the two keeps the fitter's cost unchanged; passing both
/// would give the full Jacobian in one pass.
fn backward_impl(
    f: &Flat,
    v: &[f64],
    adj: &mut [f64],
    const_grad: Option<&mut [f64]>,
    input_grad: Option<&mut [f64]>,
) {
    let mut const_grad = const_grad;
    let mut input_grad = input_grad;
    for a in adj.iter_mut() {
        *a = 0.0;
    }
    if let Some(g) = const_grad.as_deref_mut() {
        for x in g.iter_mut() {
            *x = 0.0;
        }
    }
    if let Some(g) = input_grad.as_deref_mut() {
        for x in g.iter_mut() {
            *x = 0.0;
        }
    }
    adj[f.root] = 1.0;
    for i in (0..f.op.len()).rev() {
        let a = adj[i];
        if a == 0.0 {
            continue;
        }
        if f.op[i] == Op::Const {
            if let Some(g) = const_grad.as_deref_mut() {
                if let Some(slot) = g.get_mut(f.cslot[i] as usize) {
                    *slot += a;
                }
            }
            continue;
        }
        if f.op[i] == Op::Input {
            if let Some(g) = input_grad.as_deref_mut() {
                if let Some(slot) = g.get_mut(f.val[i] as usize) {
                    *slot += a;
                }
            }
            continue;
        }
        let ks = &f.kids[i];
        if ks.is_empty() {
            continue;
        }
        let x = |j: usize| ks.get(j).map_or(f64::NAN, |&k| v[k]);
        let (terms, mask) = adj_terms(f.op[i], a, x(0), x(1), x(2), v[i]);
        for (j, &k) in ks.iter().enumerate().take(3) {
            if mask >> j & 1 == 1 {
                adj[k] += terms[j];
            }
        }
    }
}

/// The adjoint contributions of one node: `a` is the node's adjoint, `x0..x2`
/// its operands' forward values and `vi` its own forward value. Returns the
/// term to add to each operand's adjoint and a bitmask of the operands that
/// receive one. Shared by the row sweep and the column-tile sweep.
#[inline(always)]
fn adj_terms(op: Op, a: f64, x0: f64, x1: f64, x2: f64, vi: f64) -> ([f64; 3], u8) {
    use Op::*;
    let get = |j: usize| [x0, x1, x2][j];
    let mut terms = [0.0; 3];
    let mut mask = 0u8;
    let mut put = |j: usize, d: f64| {
        terms[j] = d;
        mask |= 1 << j;
    };
    match op {
        Neg => put(0, -a),
        // `vi` is `exp(x)` unless the forward pass saturated at x > 700.
        Exp => put(0, a * if get(0) > 700.0 { get(0).exp() } else { vi }),
        Ln => put(0, a / get(0)),
        Abs => put(0, a * if get(0) >= 0.0 { 1.0 } else { -1.0 }),
        Sqrt => put(0, a / (2.0 * vi)),
        Sin => put(0, a * get(0).cos()),
        Cos => put(0, -a * get(0).sin()),
        Tan => {
            let t = get(0).cos();
            put(0, a / (t * t));
        }
        Sinh => put(0, a * get(0).cosh()),
        Cosh => put(0, a * get(0).sinh()),
        Tanh => put(0, a * (1.0 - vi * vi)),
        Logistic => put(0, a * vi * (1.0 - vi)),
        Step => {}
        Gauss => put(0, a * (-2.0 * get(0)) * vi),
        Square => put(0, a * 2.0 * get(0)),
        Cube => put(0, a * 3.0 * get(0) * get(0)),
        // floor/ceil/round/sign are piecewise constant, derivative 0 a.e.
        Floor | Ceil | Round | Sign => {}
        Erf => put(0, a * 2.0 * INV_SQRT_PI * (-get(0) * get(0)).exp()),
        Erfc => put(0, -a * 2.0 * INV_SQRT_PI * (-get(0) * get(0)).exp()),
        Asinh => put(0, a / (get(0) * get(0) + 1.0).sqrt()),
        Acosh => {
            let x = get(0);
            if x > 1.0 {
                put(0, a / (x * x - 1.0).sqrt());
            }
        }
        Atanh => {
            let x = get(0);
            if x.abs() < 1.0 {
                put(0, a / (1.0 - x * x));
            }
        }
        Add => {
            put(0, a);
            put(1, a);
        }
        Sub => {
            put(0, a);
            put(1, -a);
        }
        Mul => {
            put(0, a * get(1));
            put(1, a * get(0));
        }
        Div => {
            let d = get(1);
            put(0, a / d);
            put(1, -a * get(0) / (d * d));
        }
        Pow => {
            let (b, e) = (get(0), get(1));
            if b > 0.0 {
                put(0, a * e * b.powf(e - 1.0));
                put(1, a * b.powf(e) * b.ln());
            }
        }
        // `mod(a,b) = a - b*floor(a/b)`; subgradient 1 for `a`, `-floor(a/b)`
        // for `b`, undefined (0) where `b = 0`.
        Mod => {
            let b = get(1);
            if b.abs() >= 1e-12 {
                put(0, a);
                put(1, -a * (get(0) / b).floor());
            }
        }
        // `min`/`max` subgradient: all flow to the active argument, split
        // evenly on a tie (a documented, symmetric choice).
        Min => {
            let (x, y) = (get(0), get(1));
            if x < y {
                put(0, a);
            } else if y < x {
                put(1, a);
            } else {
                put(0, 0.5 * a);
                put(1, 0.5 * a);
            }
        }
        Max => {
            let (x, y) = (get(0), get(1));
            if x > y {
                put(0, a);
            } else if y > x {
                put(1, a);
            } else {
                put(0, 0.5 * a);
                put(1, 0.5 * a);
            }
        }
        Atan2 => {
            let (y, x) = (get(0), get(1));
            let d = x * x + y * y;
            if d > 0.0 {
                put(0, a * x / d);
                put(1, -a * y / d);
            }
        }
        If => {
            // derivative flows only to the taken branch; condition is
            // piecewise-constant.
            if get(0) > 0.0 {
                put(1, a);
            } else {
                put(2, a);
            }
        }
        // Comparisons are piecewise constant (0/1), so flat a.e.: the
        // subgradient is 0, like `step`. Same for `not`.
        Equal | Less | LessOrEqual | Greater | GreaterOrEqual | Not => {}
        // `and`/`or`/`xor` are flat a.e. too. Their documented subgradients
        // are the partials of the product surrogate over the truth values
        // `[a>0]`, `[b>0]`:
        //   and: [a>0][b>0]            -> d/da = [b>0], d/db = [a>0]
        //   or:  [a>0]+[b>0]-[a>0][b>0] -> d/da = 1-[b>0], d/db = 1-[a>0]
        //   xor: [a>0]+[b>0]-2[a>0][b>0] -> d/da = 1-2[b>0], d/db = 1-2[a>0]
        // These are bounded (|g| <= 2) and symmetric in the two arguments,
        // matching the min/max convention above.
        And => {
            put(0, a * ind(get(1)));
            put(1, a * ind(get(0)));
        }
        Or => {
            put(0, a * (1.0 - ind(get(1))));
            put(1, a * (1.0 - ind(get(0))));
        }
        Xor => {
            put(0, a * (1.0 - 2.0 * ind(get(1))));
            put(1, a * (1.0 - 2.0 * ind(get(0))));
        }
        // A constraint returns its argument while feasible, so the gradient
        // passes through with weight 1; once violated it is `NaN` and the
        // row is already rejected, so nothing is added.
        Require | Constrain => {
            if get(0) > 0.0 {
                put(0, a);
            }
        }
        // `between(v, lo, hi)` returns `v` when `lo <= v <= hi`; the bounds
        // are not part of the returned value, so they get no gradient.
        Between => {
            let (v, lo, hi) = (get(0), get(1), get(2));
            if lo <= v && v <= hi {
                put(0, a);
            }
        }
        // Meta operators are structural constants: the fitter must not
        // move them, so their gradient is zero (like `floor`/`step`).
        // Nothing flows into the argument either.
        Complexity | Variables | Constants | Contains | ContainsOp => {}
        // An aggregate is a dataset fact, not a fitted parameter: zero
        // gradient, and nothing flows into its column child.
        Agg(_) => {}
        // Block calls are inlined by `build`, so this is unreachable.
        Custom0 | Custom1 | Custom2 | Custom3 => {}
        Const | Input => {}
    }
    (terms, mask)
}

/// Indicator `[x > 0]` as 0/1, `NaN` when `x` is `NaN` (a rejected row).
#[inline]
fn ind(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        1.0
    } else {
        0.0
    }
}

/// The absolute diagonal floor of [`solve`]. A Jacobian column whose `JᵀJ`
/// diagonal is below it barely moves its constant.
const DIAG_FLOOR: f64 = 1e-12;

/// Solve `(A + λ·diag(A) + 1e-12·I) δ = b` for small symmetric `A` (Cholesky).
fn solve(a: &[Vec<f64>], b: &mut [f64], lambda: f64, k: usize) -> Option<Vec<f64>> {
    solve_floor(a, b, lambda, k, false)
}

/// [`solve`], with the floor and the pivot limit relative to a diagonal below
/// 1 when `relative` (#990): they are scaled by `min(Aᵢᵢ, 1)`, and by 1 for a
/// zero or non-finite `Aᵢᵢ`, so a zero column still gets a zero step.
fn solve_floor(a: &[Vec<f64>], b: &mut [f64], lambda: f64, k: usize, relative: bool) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let scale: Vec<f64> = (0..k)
        .map(|i| if relative && a[i][i] > 0.0 && a[i][i] < 1.0 { a[i][i] } else { 1.0 })
        .collect();
    for i in 0..k {
        m[i][i] = m[i][i] * (1.0 + lambda) + DIAG_FLOOR * scale[i];
    }
    // Cholesky
    let mut l = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..=i {
            let mut s = m[i][j];
            for p in 0..j {
                s -= l[i][p] * l[j][p];
            }
            if i == j {
                if s <= 1e-18 * scale[i] {
                    return None;
                }
                l[i][j] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    // forward/back substitution
    let mut y = vec![0.0; k];
    for i in 0..k {
        let mut s = b[i];
        for p in 0..i {
            s -= l[i][p] * y[p];
        }
        y[i] = s / l[i][i];
    }
    let mut d = vec![0.0; k];
    for i in (0..k).rev() {
        let mut s = y[i];
        for p in (i + 1)..k {
            s -= l[p][i] * d[p];
        }
        d[i] = s / l[i][i];
    }
    Some(d)
}

/// Weighted residual sum of squares. The residual is multiplied by `sqrt(wᵢ)`
/// so that minimising this is weighted least squares; an empty `w` leaves the
/// residual untouched (the unweighted path, bit for bit).
fn sse(
    f: &Flat,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    c: &[f64],
    v: &mut [f64],
) -> f64 {
    // #87: the scorer rejects a prediction/target length mismatch; the fitter
    // must not silently fit only the shorter of the two.
    if x.len() != y.len() {
        return f64::INFINITY;
    }
    if !w.is_empty() && w.len() != x.len() {
        return f64::INFINITY;
    }
    let mut s = 0.0;
    for (i, (row, &t)) in x.iter().zip(y).enumerate() {
        let sw = w.get(i).copied().unwrap_or(1.0);
        if sw == 0.0 {
            continue; // a zero-weight row never influences the fit
        }
        eval_row(f, row, c, v);
        let r = sw.sqrt() * (v[f.root] - t);
        if !r.is_finite() {
            return f64::INFINITY;
        }
        s += r * r;
    }
    s
}

/// The weighted normal equations at one set of constants: `JᵀWJ` and `JᵀWr`.
/// Neither depends on the damping `λ`, so one build serves every retry at the
/// same `c` (MINPACK's `lmdif` does the same).
struct NormalEquations {
    jtj: Vec<Vec<f64>>,
    jtr: Vec<f64>,
}

/// Build `JᵀWJ` and `JᵀWr` at `c`, one row sweep with the adjoint pass. The
/// row-at-a-time reference for the column-tile pass in `tile.rs`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn normal_equations(
    f: &Flat,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    c: &[f64],
    k: usize,
    v: &mut [f64],
    adj: &mut [f64],
    grad: &mut [f64],
) -> Option<NormalEquations> {
    // #87: mirror the scorer's length contract.
    if x.len() != y.len() {
        return None;
    }
    if !w.is_empty() && w.len() != x.len() {
        return None;
    }
    let mut jtj = vec![vec![0.0; k]; k];
    let mut jtr = vec![0.0; k];
    for (i, (row, &t)) in x.iter().zip(y).enumerate() {
        let sw = w.get(i).copied().unwrap_or(1.0);
        if sw == 0.0 {
            continue; // a zero-weight row contributes nothing to JᵀJ or Jᵀr
        }
        eval_row(f, row, c, v);
        // Scaling the residual by sqrt(w) makes JᵀJ and Jᵀr the weighted normal
        // equations: (JᵀWJ) δ = -JᵀWr.
        let r = sw.sqrt() * (v[f.root] - t);
        if !r.is_finite() {
            return None;
        }
        backward(f, v, adj, grad);
        // Both the Jacobian and the residual carry sqrt(w), so the accumulated
        // matrices are `JᵀWJ` and `JᵀWr` (not a half-weighted system).
        let jw = sw.sqrt();
        for i in 0..k {
            let gi = jw * grad[i];
            if !gi.is_finite() {
                return None;
            }
            jtr[i] += gi * r;
            for j in 0..=i {
                jtj[i][j] += gi * (jw * grad[j]);
            }
        }
    }
    for i in 0..k {
        for j in 0..i {
            jtj[j][i] = jtj[i][j];
        }
    }
    Some(NormalEquations { jtj, jtr })
}

// ---------------------------------------------------------------------------
// #228: the signed-bias arm — a constrained least-squares projection.
// ---------------------------------------------------------------------------

/// #228: the exact signed-bias statistics at one set of constants.
///
/// With `rᵢ = f(xᵢ; c) − yᵢ`, `gᵢ = ∇_c rᵢ` and the raw per-row weights `wᵢ`:
///
/// ```text
/// sum_r  = Σ wᵢ rᵢ          (the objective numerator: |sum_r| / weight)
/// weight = Σ wᵢ
/// grad   = Σ wᵢ gᵢ          (the gradient of sum_r, i.e. the constraint row)
/// jtj    = Σ wᵢ gᵢ gᵢᵀ      (weighted normal matrix, sqrt(w)-folded as in
/// jtr    = Σ wᵢ gᵢ rᵢ       `normal_equations`, so the two share one row sweep)
/// abs_sum= Σ |wᵢ rᵢ|        (the rounding scale of sum_r)
/// ```
///
/// `sum_r` is accumulated in the same row order and with the same operations as
/// `metrics::score_weighted`, so `|sum_r| / weight` is bit-identical to the
/// reported `signed` objective on the same rows.
struct SignedSystem {
    jtj: Vec<Vec<f64>>,
    jtr: Vec<f64>,
    grad: Vec<f64>,
    sum_r: f64,
    weight: f64,
    abs_sum: f64,
    /// `Σ wᵢ(|predᵢ| + |yᵢ|)`: the magnitudes whose rounded difference *is*
    /// every residual. See [`Self::noise`].
    mag_sum: f64,
}

impl SignedSystem {
    fn objective(&self) -> f64 {
        (self.sum_r / self.weight).abs()
    }

    /// #228: the rounding scale of the objective.
    ///
    /// Two independent `f64` effects set it, and neither is about the data
    /// scale alone:
    ///
    /// 1. every residual is a rounded difference, `|δrᵢ| ≲ u(|predᵢ| + |yᵢ|)`,
    ///    so the numerator inherits `u·Σ wᵢ(|predᵢ| + |yᵢ|)`;
    /// 2. the step itself is a `f64` solve of the normal matrix, so the
    ///    constants — and with them the reachable bias — carry a `κ(M)·u`
    ///    factor; the caller passes the measured conditioning.
    ///
    /// The numerator is accumulated with Neumaier compensation
    /// ([`Compensated`]), so the `n`-term summation bound is not part of the
    /// floor. An objective at or below `noise` cannot be distinguished from
    /// exact zero by a `f64` evaluation on these rows, which is why the arm
    /// certifies zero there instead of chasing the last bits — and why "exact
    /// zero bias" never means "bit-identical constants".
    fn noise(&self, kappa: f64) -> f64 {
        4.0 * kappa.clamp(1.0, SIGNED_NOISE_COND_CAP)
            * f64::EPSILON
            * (self.mag_sum + self.abs_sum)
            / self.weight
    }
}

/// Neumaier compensated summation. The signed objective *is* a sum, so its
/// numerator must not inherit the `n·u·Σ|r|` bound of a naive `f64` sum: with
/// `n = 10⁵` that bound would make "zero" unprovable on data where the true
/// sum is `1e-16`. The residual rounding (`u·(|pred| + |y|)` per row) remains
/// and is what [`SignedSystem::noise`] certifies against.
#[derive(Clone, Copy)]
struct Compensated {
    sum: f64,
    comp: f64,
}

impl Compensated {
    fn new() -> Self {
        Compensated { sum: 0.0, comp: 0.0 }
    }

    fn add(&mut self, v: f64) {
        let t = self.sum + v;
        if self.sum.abs() >= v.abs() {
            self.comp += (self.sum - t) + v;
        } else {
            self.comp += (v - t) + self.sum;
        }
        self.sum = t;
    }

    fn value(&self) -> f64 {
        self.sum + self.comp
    }
}

/// Build the [#228] statistics at `c` in one row sweep. `None` means the rows
/// and targets do not match, a weight is negative, or a prediction, residual or
/// derivative was not finite.
#[allow(clippy::too_many_arguments)]
fn signed_system(
    f: &Flat,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    c: &[f64],
    k: usize,
    v: &mut [f64],
    adj: &mut [f64],
    grad: &mut [f64],
) -> Option<SignedSystem> {
    if x.len() != y.len() || (!w.is_empty() && w.len() != x.len()) {
        return None;
    }
    let mut jtj = vec![vec![0.0; k]; k];
    let mut jtr = vec![0.0; k];
    let mut cgrad = vec![0.0; k];
    let (mut sum_r, mut weight, mut abs_sum) = (Compensated::new(), Compensated::new(), Compensated::new());
    let mut mag_sum = Compensated::new();
    for (i, (row, &t)) in x.iter().zip(y).enumerate() {
        let sw = w.get(i).copied().unwrap_or(1.0);
        if !sw.is_finite() || sw < 0.0 {
            return None;
        }
        if sw == 0.0 {
            continue; // a zero-weight row never influences the fit or the bias
        }
        eval_row(f, row, c, v);
        let pred = v[f.root];
        let r = pred - t;
        if !pred.is_finite() || !r.is_finite() {
            return None;
        }
        backward(f, v, adj, grad);
        let jw = sw.sqrt();
        sum_r.add(sw * r);
        abs_sum.add((sw * r).abs());
        weight.add(sw);
        mag_sum.add(sw * (pred.abs() + t.abs()));
        for a in 0..k {
            let gi = grad[a];
            if !gi.is_finite() {
                return None;
            }
            cgrad[a] += sw * gi;
            jtr[a] += jw * gi * (jw * r);
            for j in 0..=a {
                jtj[a][j] += jw * gi * (jw * grad[j]);
            }
        }
    }
    for i in 0..k {
        for j in 0..i {
            jtj[j][i] = jtj[i][j];
        }
    }
    let (sum_r, weight, abs_sum, mag_sum) =
        (sum_r.value(), weight.value(), abs_sum.value(), mag_sum.value());
    if !(weight > 0.0) || !sum_r.is_finite() || !abs_sum.is_finite() || !mag_sum.is_finite() {
        return None;
    }
    Some(SignedSystem {
        jtj,
        jtr,
        grad: cgrad,
        sum_r,
        weight,
        abs_sum,
        mag_sum,
    })
}

/// [SignedProjection::IllConditioned] threshold: the smallest Cholesky pivot
/// relative to its own diagonal, `min Lᵢᵢ² / (JᵀWJ)ᵢᵢ`. It is scale-free (a
/// column rescaling cannot change it) and it is the same pre-registered rank
/// tolerance the closed-form linear arm uses (`LINEAR_RANK_TOL`). A design whose
/// trailing pivot falls below it is rank-deficient, so the constrained step
/// would be amplified rounding and is declined. The GPU fit kernel gates the
/// *ratio* of the Cholesky diagonal (`1e4`) instead, because it runs in `f32`
/// rows and needs a wider margin.
const SIGNED_RANK_TOL: f64 = 1e-12;

/// [SignedProjection::Projected] stops scaling its rounding floor with the
/// design conditioning beyond this factor. A design whose conditioning is worse
/// is still fitted (the step is exact in exact arithmetic), but the arm does not
/// pretend that a bias of `1e-6` is "exact zero": the outcome is then
/// `not_converged`.
/// Every fitted constant is clamped to `[-FIT_CONSTANT_BOUND, FIT_CONSTANT_BOUND]`;
/// the device kernel clamps to the same box.
pub const FIT_CONSTANT_BOUND: f64 = 1e6;

const SIGNED_NOISE_COND_CAP: f64 = 1e6;

/// #228: why a signed-bias projection did or did not move the constants.
///
/// The labels are stable: they are counted by [`signed_fit_counts`], printed by
/// `--fit-report` and documented in `docs/optimisation.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignedProjection {
    /// The constants are on the zero-bias manifold, or were moved onto it: the
    /// exact objective is at or below its `f64` rounding scale.
    Projected,
    /// The model cannot represent the weighted mean residual (`Σ w g = 0` or
    /// `gradᵀ M⁻¹ grad = 0`): no constant moves the bias, so no projection
    /// exists and the starting constants are kept unchanged.
    Unidentifiable,
    /// The rounds ran but the exact objective did not reach its rounding scale
    /// (a nonlinear tree, or a clamp); any improvement that was proved is kept.
    NotConverged,
    /// The weighted normal matrix failed the conditioning gate.
    IllConditioned,
    /// A non-finite weight, prediction, residual or derivative, or a
    /// length/shape mismatch between rows, targets and weights.
    NonFinite,
    /// The tree has no constants to fit.
    NoConstants,
}

impl SignedProjection {
    /// Stable label for `--fit-report` and the docs.
    pub fn label(self) -> &'static str {
        match self {
            SignedProjection::Projected => "projected",
            SignedProjection::Unidentifiable => "unidentifiable",
            SignedProjection::NotConverged => "not_converged",
            SignedProjection::IllConditioned => "ill_conditioned",
            SignedProjection::NonFinite => "non_finite",
            SignedProjection::NoConstants => "no_constants",
        }
    }

    /// Every outcome, in reporting order.
    pub const ALL: [SignedProjection; 6] = [
        SignedProjection::Projected,
        SignedProjection::Unidentifiable,
        SignedProjection::NotConverged,
        SignedProjection::IllConditioned,
        SignedProjection::NonFinite,
        SignedProjection::NoConstants,
    ];

    /// Whether the constants were proved to sit on the zero-bias manifold.
    pub fn is_projected(self) -> bool {
        self == SignedProjection::Projected
    }
}

/// #228: process-wide counts of signed-bias projection outcomes, since process
/// start. Diagnostics only; no search decision reads them.
pub fn signed_fit_counts() -> [(&'static str, u64); 6] {
    use std::sync::atomic::Ordering;
    let mut out = [("", 0); 6];
    for (slot, outcome) in out.iter_mut().zip(SignedProjection::ALL) {
        *slot = (outcome.label(), SIGNED_COUNTS[outcome as usize].load(Ordering::Relaxed));
    }
    out
}

// #228: one counter per `SignedProjection` variant, indexed by its discriminant
// order (`Projected` = 0 … `NoConstants` = 5). Diagnostics only.
static SIGNED_COUNTS: [std::sync::atomic::AtomicU64; 6] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

fn note_signed_projection(outcome: SignedProjection) {
    SIGNED_COUNTS[outcome as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Undamped Cholesky factorisation of a symmetric positive-definite `a`
/// (`k × k` row-major). `None` on a non-positive or non-finite pivot.
fn chol(a: &[Vec<f64>], k: usize) -> Option<Vec<Vec<f64>>> {
    let mut l = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..=i {
            let mut s = a[i][j];
            for p in 0..j {
                s -= l[i][p] * l[j][p];
            }
            if i == j {
                if !(s > 0.0) || !s.is_finite() {
                    return None;
                }
                l[i][j] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    Some(l)
}

/// Solve `L Lᵀ x = b` in place for a Cholesky factor `l`.
fn chol_solve(l: &[Vec<f64>], b: &mut [f64], k: usize) {
    for i in 0..k {
        let mut s = b[i];
        for p in 0..i {
            s -= l[i][p] * b[p];
        }
        b[i] = s / l[i][i];
    }
    for i in (0..k).rev() {
        let mut s = b[i];
        for p in (i + 1)..k {
            s -= l[p][i] * b[p];
        }
        b[i] = s / l[i][i];
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// #228: move the constants onto the zero-mean-residual manifold by a
/// **constrained least-squares** step, and report why if they cannot be.
///
/// For the affine residual model `r(c + δ) = r(c) + J δ` the problem is
///
/// ```text
/// min_δ  || W^{1/2} (r + J δ) ||²      subject to   Σ wᵢ (rᵢ + gᵢᵀδ) = 0
/// ```
///
/// whose KKT system is the augmented saddle-point problem
///
/// ```text
/// [ JᵀWJ   cgrad ] [ δ ]   [ −JᵀWr ]
/// [ cgradᵀ   0   ] [ μ ] = [ −sum_r ]
/// ```
///
/// This solves it exactly as written, with two right-hand sides on the *same*
/// SPD normal matrix (the standard constrained-LS reduction, Scott & Tůma):
/// `δ = δ₀ − μ·M⁻¹cgrad`, `δ₀ = −M⁻¹JᵀWr`, `μ = (sum_r + cgradᵀδ₀) / cgradᵀM⁻¹cgrad`.
/// That is one assembly pass plus one factorisation and two substitutions —
/// two passes, no generic optimiser and no step-size search.
///
/// The geometry is why this, and not a descent rule, is the arm: `|mean
/// residual|` is a norm of an affine functional of `r` whose optimal set is the
/// codimension-1 manifold `Σ wᵢ rᵢ = 0`, all of it at value 0. A rule that
/// accepts only strict improvement halts at the first manifold point and says
/// nothing about where on the manifold to stop. The constrained LS says it:
/// among zero-bias constants it returns the one closest to the squared fit in
/// the `JᵀWJ` metric, i.e. the minimum weighted SSE point of the manifold
/// (exact for trees affine in their constants, since the squared fit is the
/// unconstrained minimiser; local otherwise, as the CPU polish is).
///
/// A trial is written back only when the exact objective `|Σ w r| / Σ w` does
/// not increase, so the arm can never make the configured loss worse. It stops
/// as soon as the objective is at or below its `f64` rounding scale (the
/// reported objective is then exactly what `metrics::score_weighted` returns).
/// `rounds` is the number of Newton rounds on the linearised constraint: one
/// is exact for affine trees, and at most two are used.
pub fn signed_projection(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    rounds: usize,
) -> SignedProjection {
    let outcome = signed_projection_inner(tree, x, y, w, rounds);
    note_signed_projection(outcome);
    outcome
}

fn signed_projection_inner(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    rounds: usize,
) -> SignedProjection {
    let f = flatten(tree);
    let k = f.nconst;
    if k == 0 || x.is_empty() {
        return SignedProjection::NoConstants;
    }
    let n = f.op.len();
    let mut c = vec![0.0; k];
    for i in 0..n {
        if f.cslot[i] >= 0 {
            c[f.cslot[i] as usize] = f.val[i];
        }
    }
    let mut v = vec![0.0; n];
    let mut adj = vec![0.0; n];
    let mut grad = vec![0.0; k];
    let Some(start) = signed_system(&f, x, y, w, &c, k, &mut v, &mut adj, &mut grad) else {
        return SignedProjection::NonFinite;
    };
    // Already on the manifold relative to the unconditional floor.
    let mut best = start.objective();
    if best <= start.noise(1.0) {
        // Already on the manifold: the squared fit is the minimum-SSE point of
        // it, so there is nothing to project and the constants stay untouched.
        return SignedProjection::Projected;
    }
    let mut system = Some(start);
    let mut moved = false;
    for _ in 0..rounds.max(1) {
        let sys = match system.take() {
            Some(sys) => sys,
            None => match signed_system(&f, x, y, w, &c, k, &mut v, &mut adj, &mut grad) {
                Some(sys) => sys,
                None => return SignedProjection::NonFinite,
            },
        };
        // The constraint row must be able to move the mean at all.
        if sys.grad.iter().all(|&g| g == 0.0) {
            return SignedProjection::Unidentifiable;
        }
        let Some(l) = chol(&sys.jtj, k) else {
            return SignedProjection::IllConditioned;
        };
        // Scale-free rank test and conditioning estimate: the ratio of the
        // largest to the smallest scaled Cholesky pivot is a lower bound on the
        // condition number of the normal matrix.
        let (mut lo_scaled, mut hi_scaled) = (f64::INFINITY, 0.0f64);
        for i in 0..k {
            let pivot = l[i][i] * l[i][i];
            let diag = sys.jtj[i][i];
            if !(pivot.is_finite()) || !(diag > 0.0) {
                return SignedProjection::IllConditioned;
            }
            let scaled = pivot / diag;
            lo_scaled = lo_scaled.min(scaled);
            hi_scaled = hi_scaled.max(scaled);
        }
        if lo_scaled < SIGNED_RANK_TOL {
            return SignedProjection::IllConditioned;
        }
        let kappa = (hi_scaled / lo_scaled).max(1.0);
        let mut step = sys.jtr.iter().map(|v| -v).collect::<Vec<f64>>();
        chol_solve(&l, &mut step, k);
        let mut dir = sys.grad.clone();
        chol_solve(&l, &mut dir, k);
        // `cgradᵀ M⁻¹ cgrad` is a squared norm, so it is non-negative and zero
        // exactly when the constraint row is outside the range of `M`.
        let cn = dot(&sys.grad, &dir);
        if !(cn > 0.0) || !cn.is_finite() {
            return SignedProjection::Unidentifiable;
        }
        let mu = (sys.sum_r + dot(&sys.grad, &step)) / cn;
        if !mu.is_finite() {
            return SignedProjection::NonFinite;
        }
        let trial: Vec<f64> = (0..k)
            .map(|i| (c[i] + step[i] - mu * dir[i]).clamp(-FIT_CONSTANT_BOUND, FIT_CONSTANT_BOUND))
            .collect();
        let Some(trial_system) =
            signed_system(&f, x, y, w, &trial, k, &mut v, &mut adj, &mut grad)
        else {
            return SignedProjection::NonFinite;
        };
        let trial_objective = trial_system.objective();
        if !(trial_objective <= best) {
            // The linearisation is no longer a descent direction (a clamp, or a
            // nonlinear tree): keep the best point proved so far.
            break;
        }
        let improved = trial_objective < best;
        c = trial;
        best = trial_objective;
        moved |= improved;
        if best <= trial_system.noise(kappa) {
            if improved {
                write_constants(tree, &f, &c);
            }
            return SignedProjection::Projected;
        }
        if !improved {
            break;
        }
        system = Some(trial_system);
    }
    // Not on the manifold after the round budget. Any proved improvement is
    // kept (it never makes the configured objective worse) and the outcome says
    // the exact zero was not certified.
    if moved {
        write_constants(tree, &f, &c);
    }
    SignedProjection::NotConverged
}

#[cfg(test)]
thread_local! {
    /// #135: number of LM/polish trial steps taken on this test thread.
    static FIT_STEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The two row passes of the exact LM fit: the SSE and the normal equations at
/// a set of constants. `tile::TileFit` is the production implementation.
trait LmPass {
    fn sse(&mut self, c: &[f64]) -> f64;
    fn normal(&mut self, c: &[f64]) -> Option<NormalEquations>;
}

impl LmPass for tile::TileFit<'_> {
    fn sse(&mut self, c: &[f64]) -> f64 {
        tile::TileFit::sse(self, c)
    }
    fn normal(&mut self, c: &[f64]) -> Option<NormalEquations> {
        tile::TileFit::normal(self, c)
    }
}

/// Solve the cached normal equations for one damping value and score the trial
/// constants. This is the old `gn_step` without the row sweep.
fn gn_trial(
    pass: &mut impl LmPass,
    c: &[f64],
    lambda: f64,
    k: usize,
    n: &NormalEquations,
    relative: bool,
) -> Option<(Vec<f64>, f64)> {
    #[cfg(test)]
    FIT_STEPS.with(|n| n.set(n.get() + 1));
    let mut rhs: Vec<f64> = n.jtr.iter().map(|v| -v).collect();
    let step = solve_floor(&n.jtj, &mut rhs, lambda, k, relative)?;
    let trial: Vec<f64> = (0..k)
        .map(|i| (c[i] + step[i]).clamp(-FIT_CONSTANT_BOUND, FIT_CONSTANT_BOUND))
        .collect();
    let s = pass.sse(&trial);
    Some((trial, s))
}

/// One Gauss–Newton/Levenberg–Marquardt step. Returns the trial constants and
/// their sum of squared errors, or `None` if the normal equations are singular.
fn gn_step(
    pass: &mut impl LmPass,
    c: &[f64],
    lambda: f64,
    k: usize,
    relative: bool,
) -> Option<(Vec<f64>, f64)> {
    let n = pass.normal(c)?;
    gn_trial(pass, c, lambda, k, &n, relative)
}

/// Fit all constants of `tree` to minimise squared error on `x`/`y`.
///
/// A damped Levenberg–Marquardt phase finds the basin, then a short undamped
/// Gauss–Newton polish drives the constants to machine precision on
/// well-conditioned problems. The tree is only modified if the fit improves it.
/// Returns the final sum of squared errors.
///
/// This is the unweighted entry point; it delegates to [`fit_weighted`] with an
/// empty weight vector, so existing results are bit-for-bit unchanged.
/// Piecewise-constant operators whose adjoint is zero almost everywhere.
///
/// A constant fitted through `sign` or `step` has no useful gradient: the
/// switch position stays wherever the search put it, so the printed threshold
/// is arbitrary. This function lists the operators found in a tree so the CLI
/// can warn when a fitted model contains one. `floor`, `ceil`, `round` and the
/// comparisons have the same zero derivative but are usually deliberate
/// rounding/structure, so they are not reported here.
pub fn zero_adjoint_ops(tree: &Node) -> Vec<&'static str> {
    fn walk(n: &Node, out: &mut Vec<&'static str>) {
        match n.op {
            Op::Sign => {
                if !out.contains(&"sign") {
                    out.push("sign");
                }
            }
            Op::Step => {
                if !out.contains(&"step") {
                    out.push("step");
                }
            }
            _ => {}
        }
        for k in &n.kids {
            walk(k, out);
        }
        if let Some(block) = &n.block {
            walk(&block.body, out);
        }
    }
    let mut out = Vec::new();
    walk(tree, &mut out);
    out
}

pub fn fit(tree: &mut Node, x: &[Vec<f64>], y: &[f64], iters: usize) -> f64 {
    fit_weighted(tree, x, y, &[], iters)
}

/// Weighted least squares: fit `tree`'s constants to minimise
/// `Σ wᵢ·(f(xᵢ) − yᵢ)²`.
///
/// Each residual is multiplied by `sqrt(wᵢ)` before it enters `JᵀJ` and `Jᵀr`,
/// so the Gauss–Newton step solves the weighted normal equations
/// `(JᵀWJ) δ = −JᵀWr`. An empty `w` is exactly [`fit`]; a zero weight removes
/// the row from the objective (it cannot influence the constants). Returns the
/// final weighted sum of squared errors.
pub fn fit_weighted(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
) -> f64 {
    fit_weighted_strategy(tree, x, y, w, iters, FitStrategy::Exact)
}

/// #116: weighted least squares through a selectable exact arm.
///
/// `FitStrategy::Exact` is exactly [`fit_weighted`] (the historical LM path),
/// so every existing caller, fixture and checkpoint trajectory is unchanged.
/// `Auto` tries the closed-form linear arm, then variable projection, and
/// falls back to LM for any tree those arms cannot solve exactly. The explicit
/// arms (`Linear`, `VarPro`, `Stream`) use only their own arm before the same
/// fallback.
pub fn fit_weighted_strategy(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
    strategy: FitStrategy,
) -> f64 {
    use std::sync::atomic::Ordering;
    // #87: the scorer rejects a prediction/target length mismatch; the fitter
    // must not silently fit only the shorter of the two.
    if x.len() != y.len() {
        return f64::INFINITY;
    }
    if !w.is_empty() && w.len() != x.len() {
        return f64::INFINITY;
    }
    // #135: zero iterations means `--no-fit` on *every* strategy. In
    // particular the closed-form linear arm is still a least-squares solve and
    // must not run; `fit_lm` returns the generated constants' SSE without
    // taking a step. This holds for `Gpu` too: no batch kernel is dispatched.
    if iters == 0 {
        return fit_lm(tree, x, y, w, 0);
    }
    // #169: `Gpu` only changes the search's *scheduling* (offspring are left
    // for the batched kernel). Any direct call lacks that batch context, so it
    // uses the same exact CPU arms as `Auto`: the linear minimiser when it
    // applies, otherwise the historical LM. It is never a no-op.
    if strategy != FitStrategy::Exact {
        // #169: a direct call has no batch context. Record the fallback and use
        // the same exact CPU arms as `Auto`, never a no-op.
        if strategy == FitStrategy::Gpu {
            GPU_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        }
        let try_linear = matches!(strategy, FitStrategy::Auto | FitStrategy::Linear | FitStrategy::Gpu);
        let try_varpro = matches!(strategy, FitStrategy::Auto | FitStrategy::VarPro | FitStrategy::Gpu);
        if try_linear {
            if let Some(s) = fit_linear(tree, x, y, w) {
                LINEAR_FITS.fetch_add(1, Ordering::Relaxed);
                return s;
            }
        }
        // #116: structural cost eligibility. `auto` and the direct-GPU fallback
        // only select VarPro when the partition is measured to amortise the
        // outer Jacobian (`s >= 2` or `q >= 4`); otherwise the exact LM arm is
        // both cheaper and the reference. The explicit `varpro` arm is a user
        // override and keeps the old behaviour.
        let auto_like = matches!(strategy, FitStrategy::Auto | FitStrategy::Gpu);
        let varpro_eligible = !auto_like
            || separable_partition(tree)
                .map(|part| varpro::cost_eligible(&part))
                .unwrap_or(false);
        if try_varpro && varpro_eligible {
            // `auto` promises never to be worse than the reference LM arm.
            // VarPro is not a global solver for a general separable problem,
            // so run the exact LM path from the same starting tree and keep
            // whichever objective is lower. The explicit `varpro` arm does not
            // pay this verification cost.
            let original = (strategy == FitStrategy::Auto).then(|| tree.clone());
            if let Some(s) = varpro::fit_varpro(tree, x, y, w, iters) {
                if let Some(mut lm_tree) = original {
                    let lm_sse = fit_lm(&mut lm_tree, x, y, w, iters);
                    if lm_sse < s {
                        *tree = lm_tree;
                        EXACT_FITS.fetch_add(1, Ordering::Relaxed);
                        return lm_sse;
                    }
                }
                VARPRO_FITS.fetch_add(1, Ordering::Relaxed);
                return s;
            }
        }
        if strategy == FitStrategy::Stream {
            if let Some(s) = stream::fit_stream(tree, x, y, w, iters) {
                STREAM_FITS.fetch_add(1, Ordering::Relaxed);
                return s;
            }
        }
    }
    EXACT_FITS.fetch_add(1, Ordering::Relaxed);
    fit_lm(tree, x, y, w, iters)
}

/// #116: run the streaming arm over an explicit row source and record the arm
/// count. This is the entry point the search uses when a disk-backed
/// [`StoreRows`] was resolved for the training rows. `None` means the caller
/// must fall back to the exact resident arm.
pub fn fit_stream_source<S: RowSource>(tree: &mut Node, source: &S, iters: usize) -> Option<f64> {
    let sse = stream::fit_stream_with(tree, source, iters)?;
    STREAM_FITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(sse)
}

/// #116: the structural partition VarPro would use, for tests and `--fit-report`.
/// `None` means the tree is affine in every constant (the linear arm owns it)
/// or has no constant block that can be eliminated exactly.
pub fn separable_partition(tree: &Node) -> Option<VarProPartition> {
    varpro::partition(&flatten(tree))
}

/// The historical Levenberg–Marquardt fitter (see [`fit_weighted`]).
fn fit_lm(tree: &mut Node, x: &[Vec<f64>], y: &[f64], w: &[f64], iters: usize) -> f64 {
    let f = flatten(tree);
    if x.is_empty() {
        let mut v = vec![0.0; f.op.len().max(1)];
        return sse(&f, x, y, w, &[], &mut v);
    }
    let mut core = tile::TileCore::new(&f, x);
    let mut pass = tile::TileFit::new(&mut core, y, w);
    fit_lm_with(tree, &f, iters, &mut pass)
}

/// The constants of a flat program, one per slot.
fn flat_constants(f: &Flat) -> Vec<f64> {
    let mut c = vec![0.0; f.nconst];
    for i in 0..f.op.len() {
        if f.cslot[i] >= 0 {
            c[f.cslot[i] as usize] = f.val[i];
        }
    }
    c
}

/// The LM loop over an interchangeable pair of row passes.
fn fit_lm_with(tree: &mut Node, f: &Flat, iters: usize, pass: &mut impl LmPass) -> f64 {
    let c = flat_constants(f);
    if c.is_empty() || iters == 0 {
        return lm_core(pass, &c, f.nconst, iters).1;
    }
    let (best_c, best_sse) = lm_core(pass, &c, f.nconst, iters);
    write_constants(tree, f, &best_c);
    best_sse
}

/// The LM loop from the constants `c`: the fitted constants and their SSE.
///
/// #990: the historical run's absolute diagonal floor freezes a constant whose
/// Jacobian column is below it (a large divisor), so the fit depended on how
/// the constants were written. When a damped-phase system has such a column, a
/// second run with the relative floor continues from the first run's result.
/// It accepts only steps that lower the SSE, so the fit is never worse than the
/// historical one, and a fit without such a column keeps its bits.
fn lm_core(pass: &mut impl LmPass, c: &[f64], k: usize, iters: usize) -> (Vec<f64>, f64) {
    let (c, sse, tiny) = lm_run(pass, c, k, iters, false);
    if !tiny {
        return (c, sse);
    }
    let (c, sse, _) = lm_run(pass, &c, k, iters, true);
    (c, sse)
}

/// One LM run with the floor of [`solve_floor`]. The flag is true when a
/// damped-phase system has a nonzero diagonal below [`DIAG_FLOOR`].
fn lm_run(pass: &mut impl LmPass, c: &[f64], k: usize, iters: usize, relative: bool) -> (Vec<f64>, f64, bool) {
    let mut c = c.to_vec();
    let mut tiny = false;
    if k == 0 {
        return (c, pass.sse(&[]), tiny);
    }
    let mut best_c = c.clone();
    // #135: `--no-fit` / `--fit-iters 0` must not fit at all. The LM loop
    // below runs `iters.max(1)` and a four-step polish, so without this early
    // return a "no fit" search still performs five LM iterations per candidate.
    if iters == 0 {
        let s = pass.sse(&c);
        return (c, s, tiny);
    }
    // #87: this standalone SSE is intentionally kept. The first `gn_step`
    // forms the same residuals, but using them as the acceptance baseline
    // changed the LM trajectory on guard-free trees; exactness beats the one
    // saved sweep. Only the *final* SSE is reused (and only for `squared`).
    let mut best_sse = pass.sse(&c);
    let mut lambda = 1e-3;
    // #95: `JᵀJ`/`Jᵀr` depend on `c`, not on `λ`. Build them once per outer
    // iteration and reuse the cached matrices for every damping retry; only a
    // change of `c` (an accepted step) invalidates them.
    let mut normal: Option<NormalEquations> = None;

    for _ in 0..iters.max(1) {
        if normal.is_none() {
            normal = pass.normal(&c);
            if let Some(n) = normal.as_ref() {
                tiny |= (0..k).any(|i| n.jtj[i][i] > 0.0 && n.jtj[i][i] < DIAG_FLOOR);
            }
        }
        let Some(n) = normal.as_ref() else { break };
        match gn_trial(pass, &c, lambda, k, n, relative) {
            Some((trial, tsse)) => {
                if tsse < best_sse {
                    c = trial;
                    best_sse = tsse;
                    best_c = c.clone();
                    lambda = (lambda / 8.0).max(1e-12);
                    normal = None; // `c` moved: rebuild on the next iteration
                    if best_sse == 0.0 {
                        break;
                    }
                } else {
                    lambda *= 6.0;
                    if lambda > 1e9 {
                        break;
                    }
                }
            }
            None => break,
        }
    }

    // Undamped Gauss–Newton polish: quadratic convergence to the optimum. When
    // the last damped trial was rejected, `normal` still holds the system at
    // `best_c`, which is the system the first polish step would build.
    let mut held = normal.take();
    for _ in 0..4 {
        if best_sse == 0.0 {
            break;
        }
        let step = match held.take() {
            Some(n) => gn_trial(pass, &best_c, 0.0, k, &n, relative),
            None => gn_step(pass, &best_c, 0.0, k, relative),
        };
        match step {
            Some((trial, tsse)) if tsse < best_sse => {
                best_c = trial;
                best_sse = tsse;
            }
            _ => break,
        }
    }

    (best_c, best_sse, tiny)
}

/// Write fitted constant values back into the tree, including constants shared
/// inside block bodies.
fn write_constants(tree: &mut Node, f: &Flat, best_c: &[f64]) {
    let mut positions = Vec::new();
    let mut counter = 0;
    const_positions(tree, &mut positions, &mut counter);
    for (pos, &slot) in positions.iter().zip(&f.normal_order) {
        if let Some(t) = expr::nth_mut(tree, *pos) {
            t.val = best_c[slot];
        }
    }
    // Shared constants live in block bodies, which `nth` does not traverse;
    // every use of a slot gets the same fitted value. `Flat::shared` holds the
    // reused *flat node* index, so translate it to the constant slot first.
    let shared_slots: std::collections::HashMap<(usize, usize), usize> = f
        .shared
        .iter()
        .map(|(key, &ix)| (*key, f.cslot[ix].max(0) as usize))
        .collect();
    apply_shared_constants(tree, &shared_slots, best_c);
}

/// #116: closed-form weighted least squares for a tree that is affine in every
/// constant.
///
/// For such a tree `f(x; c) = f(x; c₀) + Σⱼ (cⱼ − c₀ⱼ)·gⱼ(x)`, and the adjoint
/// sweep at `c₀` gives the coefficients `gⱼ` exactly and independently of `c₀`.
/// The arm builds the weighted design matrix `√w·J`, solves it with a
/// column-scaled, column-pivoted Householder QR (never the normal equations, so
/// the condition number is not squared), and returns the weighted SSE. It
/// returns `None` — leaving the tree untouched — when the tree is not affine,
/// when the design matrix is too large, when the system is rank-deficient, when
/// a value is non-finite, or when the closed-form solution does not improve on
/// the starting constants; the caller then runs the exact LM path.
fn fit_linear(tree: &mut Node, x: &[Vec<f64>], y: &[f64], w: &[f64]) -> Option<f64> {
    if x.len() != y.len() || (!w.is_empty() && w.len() != x.len()) || x.is_empty() {
        return None;
    }
    let f = flatten(tree);
    let k = f.nconst;
    if k == 0 || k > LINEAR_MAX_CONSTANTS || x.len().saturating_mul(k) > LINEAR_MAX_CELLS {
        return None;
    }
    if !affine_in_constants(&f) {
        return None;
    }

    let n = f.op.len();
    let mut c0 = vec![0.0; k];
    for i in 0..n {
        if f.cslot[i] >= 0 {
            c0[f.cslot[i] as usize] = f.val[i];
        }
    }
    let mut v = vec![0.0; n];
    let mut adj = vec![0.0; n];
    let mut grad = vec![0.0; k];

    // One row sweep: weighted Jacobian (row-major) and the negative weighted
    // residual at c0. Zero-weight rows contribute nothing, exactly as in `sse`.
    let mut jac = vec![0.0; x.len() * k];
    let mut rhs = vec![0.0; x.len()];
    let mut m = 0usize;
    for (i, (row, &t)) in x.iter().zip(y).enumerate() {
        let sw = w.get(i).copied().unwrap_or(1.0);
        if sw == 0.0 {
            continue;
        }
        if !(sw.is_finite() && sw > 0.0) {
            return None;
        }
        eval_row(&f, row, &c0, &mut v);
        let pred = v[f.root];
        if !pred.is_finite() {
            return None;
        }
        backward(&f, &v, &mut adj, &mut grad);
        let root_w = sw.sqrt();
        let base = m * k;
        for (j, &g) in grad.iter().enumerate() {
            if !g.is_finite() {
                return None;
            }
            jac[base + j] = root_w * g;
        }
        rhs[m] = -root_w * (pred - t);
        if !rhs[m].is_finite() {
            return None;
        }
        m += 1;
    }
    if m < k {
        return None;
    }

    // Column scaling makes the rank test independent of constant magnitude.
    let mut scale = vec![0.0; k];
    for j in 0..k {
        let mut s = 0.0;
        for i in 0..m {
            let a = jac[i * k + j];
            s += a * a;
        }
        let norm = s.sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return None;
        }
        scale[j] = norm;
        for i in 0..m {
            jac[i * k + j] /= norm;
        }
    }

    let scaled = qr_least_squares(&mut jac, m, k, &mut rhs[..m])?;

    let mut best_c = c0.clone();
    for j in 0..k {
        best_c[j] += scaled[j] / scale[j];
    }
    let trial_sse = sse(&f, x, y, w, &best_c, &mut v);
    if !trial_sse.is_finite() {
        return None;
    }
    // Never let a numerical edge case replace a better starting point; the
    // exact LM path gets the tree unchanged when this fails.
    let start_sse = sse(&f, x, y, w, &c0, &mut v);
    if trial_sse > start_sse {
        return None;
    }
    if !best_c.iter().all(|c| c.is_finite()) {
        return None;
    }

    write_constants(tree, &f, &best_c);
    Some(trial_sse)
}

/// #116: is the flattened tree affine in every constant?
///
/// `has_const[i]` is true when the subtree at `i` reads a constant. `affine[i]`
/// is true when that subtree's value is an affine function of all constants.
/// The rules are structural, not numerical: a product of two constant-dependent
/// factors is bilinear (rejected); every nonlinear operator is accepted only
/// when its whole subtree is constant-free. `if` may choose between affine
/// branches only when its condition is constant-free.
fn affine_in_constants(f: &Flat) -> bool {
    let n = f.op.len();
    let mut has_const = vec![false; n];
    let mut affine = vec![true; n];
    for i in 0..n {
        let ks = &f.kids[i];
        if f.cslot[i] >= 0 {
            has_const[i] = true;
            affine[i] = true;
            continue;
        }
        if f.op[i] == Op::Input {
            continue;
        }
        has_const[i] = ks.iter().any(|&j| has_const[j]);
        affine[i] = match f.op[i] {
            Op::Neg => affine[ks[0]],
            Op::Add | Op::Sub => affine[ks[0]] && affine[ks[1]],
            // Affine only when at most one factor depends on a constant.
            Op::Mul => {
                affine[ks[0]] && affine[ks[1]] && !(has_const[ks[0]] && has_const[ks[1]])
            }
            Op::Div => affine[ks[0]] && !has_const[ks[1]],
            Op::If => !has_const[ks[0]] && affine[ks[1]] && affine[ks[2]],
            // Every other operator is affine only when it ignores the
            // constants entirely: a function, product, comparison or
            // constraint applied to a constant-dependent argument is not.
            _ => !has_const[i],
        };
    }
    affine[f.root]
}

/// #116: solve `min ||A x − b||₂` by Householder QR with column pivoting.
///
/// `a` is row-major `m × n` and already column-scaled; `b` is overwritten. The
/// returned vector is in the scaled coordinate system (the caller divides by
/// the column scales). `None` means rank-deficient or non-finite.
fn qr_least_squares(a: &mut [f64], m: usize, n: usize, b: &mut [f64]) -> Option<Vec<f64>> {
    let mut piv: Vec<usize> = (0..n).collect();
    for k in 0..n {
        // Column pivoting on the trailing block. Columns start at unit norm, so
        // an absolute tolerance is a condition-number bound.
        let mut best = k;
        let mut best_norm = 0.0;
        for j in k..n {
            let mut s = 0.0;
            for i in k..m {
                let v = a[i * n + j];
                s += v * v;
            }
            let norm = s.sqrt();
            if norm > best_norm {
                best_norm = norm;
                best = j;
            }
        }
        if !(best_norm.is_finite() && best_norm > LINEAR_RANK_TOL) {
            return None;
        }
        if best != k {
            for i in 0..m {
                a.swap(i * n + k, i * n + best);
            }
            piv.swap(k, best);
        }

        // Householder reflector for column k below the diagonal.
        let mut nx = 0.0;
        for i in k..m {
            let v = a[i * n + k];
            nx += v * v;
        }
        let nx = nx.sqrt();
        if !(nx.is_finite() && nx > 0.0) {
            return None;
        }
        let alpha = if a[k * n + k] >= 0.0 { -nx } else { nx };
        let v0 = a[k * n + k] - alpha;
        let mut vtv = v0 * v0;
        for i in (k + 1)..m {
            let v = a[i * n + k];
            vtv += v * v;
        }
        if !(vtv.is_finite() && vtv > 0.0) {
            return None;
        }
        // Apply H = I − 2vvᵀ/vtv to the trailing columns and to b.
        for j in (k + 1)..n {
            let mut dot = v0 * a[k * n + j];
            for i in (k + 1)..m {
                dot += a[i * n + k] * a[i * n + j];
            }
            let f = 2.0 * dot / vtv;
            a[k * n + j] -= f * v0;
            for i in (k + 1)..m {
                a[i * n + j] -= f * a[i * n + k];
            }
        }
        let mut dot = v0 * b[k];
        for i in (k + 1)..m {
            dot += a[i * n + k] * b[i];
        }
        let f = 2.0 * dot / vtv;
        b[k] -= f * v0;
        for i in (k + 1)..m {
            b[i] -= f * a[i * n + k];
        }
        a[k * n + k] = alpha;
        for i in (k + 1)..m {
            a[i * n + k] = 0.0;
        }
    }

    // R z = Qᵀb, then undo the column permutation.
    let mut z = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i * n + j] * z[j];
        }
        let d = a[i * n + i];
        if !(d.is_finite() && d.abs() > LINEAR_RANK_TOL) {
            return None;
        }
        z[i] = s / d;
    }
    let mut out = vec![0.0; n];
    for k in 0..n {
        if !z[k].is_finite() {
            return None;
        }
        out[piv[k]] = z[k];
    }
    Some(out)
}

/// Fit constants against the **configured** metric (issue #117).
///
/// `fit_weighted` is the squared-error solver and remains the exact default:
/// `squared`, `aic`, `aicc` and `bic` delegate to it without a single changed
/// arithmetic operation. The other metrics use the same LM/QR machinery with a
/// deterministic outer reweighting:
///
/// * `absolute` — IRLS with weights `1 / max(|r|, ε)` (the L1 majoriser).
/// * `log_squashed` — IRLS with weights `1 / (1 + r²)`, the derivative of
///   `ln(1 + r²)` split over the residual.
/// * `auc`, `log_loss`, `hinge` — logistic IRLS on the binary label, with the
///   model output treated as a logit (the convention all three metrics use).
///   `auc` and `hinge` share the logistic surrogate because their own
///   objectives are piecewise constant or non-smooth; the surrogate is convex
///   and the scored metric decides whether a trial is accepted.
/// * `hinge_ordinary` — the same logistic rounds, then majorise-minimise
///   rounds for the rest of the round budget; `hinge_squared` — Gauss-Newton
///   rounds on the active set (see [`hinge`]). Every round is accepted only on
///   the configured hinge.
/// * `correlation`, `correlation_signed` — the exact analytic gradient and
///   Gauss–Newton curvature of the Pearson correlation, with a frozen affine
///   gauge (see [`correlation`]). No squared pre-fit is involved.
/// * `rank_correlation`, `signed`, `median`, `maximum`, `interquartile` and
///   `slope` — a squared fit followed by a deterministic coordinate polish on
///   the configured metric. These losses have no least-squares normal equations
///   (rank and order statistics are not differentiable); the polish is the
///   documented fallback, and it now runs on a clone so it can never replace a
///   better starting point.
///
/// A trial is written back only when it improves the configured loss, so the
/// result is never worse than the starting constants. The returned value is the
/// fitted **sum of squared errors** for the squared family (preserving #87's
/// exact reuse) and the configured loss otherwise.
pub fn fit_weighted_metric(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
    metric: Metric,
) -> f64 {
    use Metric::*;
    // #398: the level-set distance has its own fit; the generic score of this
    // metric is `+inf`, so every caller must reach `implicit::fit` here.
    if metric == ImplicitDerivative {
        crate::implicit::fit(tree, x, w, iters);
        return crate::implicit::score_rows(tree, x, w, metric);
    }
    // #135: `--no-fit` / `--fit-iters 0` must be a true no-op for every metric,
    // not only the squared family. IRLS, logistic IRLS and the coordinate
    // polish all force a minimum of one sweep, so return the current score
    // before reaching any of them. For the squared family this keeps the
    // historical weighted-SSE return value rather than the mean-squared score.
    if iters == 0 {
        if metric.is_least_squares() {
            return fit_weighted(tree, x, y, w, 0);
        }
        return metric_score(tree, x, y, w, metric);
    }
    // The exact historical path. Information criteria fit by least squares and
    // add their parameter penalty when scoring; they do not change the
    // constants' objective. #223 keeps the family in one predicate so the GPU
    // dispatch and the CLI refusal can never disagree with this fit.
    if metric.is_least_squares() {
        return fit_weighted(tree, x, y, w, iters);
    }
    match metric {
        // `Metric::is_least_squares` returned above for these.
        Squared | Aic | Aicc | Bic => {
            unreachable!("least-squares metrics are fitted by fit_weighted")
        }
        ImplicitDerivative => unreachable!("the level-set metric returned above"),
        Absolute | ImplicitResidual => match reweighted::current() {
            FitIrls::Nested => irls_fit(tree, x, y, w, iters, metric, |r, _| {
                1.0 / r.abs().max(1e-6)
            }),
            schedule => reweighted::l1_fit(tree, x, y, w, iters, metric, schedule),
        },
        LogSquashed => irls_fit(tree, x, y, w, iters, metric, |r, _| {
            1.0 / (1.0 + r * r)
        }),
        // #289: Brier and the SVM hinge forms have exact **scores** but no
        // exact least-squares/IRLS weight on the CPU. The logistic IRLS step is
        // a warm start and the configured metric decides whether it is kept, so
        // the arm never claims to minimise a different objective: the returned
        // value is always `metric_score` of the configured metric.
        Auc | LogLoss | Brier | Hinge => logistic_irls(tree, x, y, w, iters, metric),
        HingeOrdinary => hinge::fit_ordinary(tree, x, y, w, iters),
        HingeSquared => hinge::fit_squared(tree, x, y, w, iters),
        // #224: correlation has an exact objective, an analytic gradient and a
        // structural gauge handler; it never falls back to a squared fit.
        Correlation | CorrelationSigned => {
            correlation::fit(tree, x, y, w, iters, metric)
        }
        // The remaining smooth-but-not-least-squares and non-smooth order/rank
        // losses: start from the squared fit, then polish the actual objective.
        // The squared pre-fit runs on a clone, so a polish that finds no
        // improvement keeps the incoming constants (metric-monotone refit).
        // #236: consecutive pairs, the squared fit, the differenced IRLS and
        // the polish. Slope has no weighted form; a weighted call keeps the
        // generic path below.
        Slope if w.is_empty() => fit_slope_pairs(tree, x, y, &consecutive_pairs(x.len()), iters),
        RankCorrelation
        | RankCorrelationSigned
        | Median
        | Maximum
        | Interquartile
        | Slope => {
            let cols = FitCols::gather(tree, x);
            let start = metric_score_cols(tree, x, &cols, y, w, metric);
            let mut trial = tree.clone();
            fit_weighted(&mut trial, x, y, w, iters);
            coordinate_polish_cols(&mut trial, x, &cols, y, w, metric, iters.max(1));
            let score = metric_score_cols(&trial, x, &cols, y, w, metric);
            if improves(score, start) {
                *tree = trial;
                score
            } else {
                start
            }
        }
        // #228: signed bias is the one non-squared family with an exact
        // closed-form arm. The squared fit is the warm start; the arm is the
        // constrained-LS projection onto the zero-mean-residual manifold
        // (`signed_projection`), which is two passes and never a generic
        // optimiser. When the projection declines without moving the constants
        // (the model cannot represent the mean, a rank-deficient design, or a
        // non-finite row) the historical coordinate polish runs, exactly as
        // before, so no candidate loses the old behaviour. When it *did* move
        // the constants the arm stops there: the polish's fixed geometric
        // probes cost `48p` full row sweeps and its strict-improvement rule is
        // exactly the rule that cannot select a point on the zero-bias
        // manifold.
        Signed => {
            fit_weighted(tree, x, y, w, iters);
            let cols = FitCols::gather(tree, x);
            let before = metric_score_cols(tree, x, &cols, y, w, metric);
            let outcome = signed_projection(tree, x, y, w, 2);
            let after = metric_score_cols(tree, x, &cols, y, w, metric);
            let moved = after.is_finite() && before.is_finite() && after < before;
            if !outcome.is_projected() && !moved {
                coordinate_polish_cols(tree, x, &cols, y, w, metric, iters.max(1));
            }
            metric_score_cols(tree, x, &cols, y, w, metric)
        }
    }
}

/// #1024: [`fit_weighted_metric`], then the exact threshold step when
/// `thresholds` is set. The flag is explicit so a pool thread needs no scope.
pub fn fit_weighted_metric_thresholds(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
    metric: Metric,
    thresholds: bool,
) -> f64 {
    let fitted = fit_weighted_metric(tree, x, y, w, iters, metric);
    if !thresholds {
        return fitted;
    }
    fit_thresholds(tree, x, y, w, iters, metric, fitted, |t| {
        fit_weighted_metric(t, x, y, w, iters, metric)
    })
}

/// #116 + #117: strategy and metric together.
///
/// The closed-form linear arm minimises squared error only, so it is used for
/// the squared/AIC family. Every other metric keeps the IRLS/polish path from
/// #117, which is the exact objective for that metric.
#[allow(clippy::too_many_arguments)]
pub fn fit_weighted_strategy_metric(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
    strategy: FitStrategy,
    metric: Metric,
    thresholds: bool,
) -> f64 {
    let base = |t: &mut Node| {
        if matches!(metric, Metric::Squared | Metric::Aic | Metric::Aicc | Metric::Bic) {
            fit_weighted_strategy(t, x, y, w, iters, strategy)
        } else {
            fit_weighted_metric(t, x, y, w, iters, metric)
        }
    };
    let start = base(tree);
    if !thresholds {
        return start;
    }
    fit_thresholds(tree, x, y, w, iters, metric, start, base)
}

/// `slope` fit over explicit adjacent-row pairs: the squared fit, then the
/// differenced IRLS ([`slope_irls`], #236), then the coordinate polish on the
/// pair-based slope. Keeps the incumbent unless the trial improves it. Returns
/// the slope at the kept constants.
pub fn fit_slope_pairs(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    pairs: &[[u32; 2]],
    iters: usize,
) -> f64 {
    let cols = FitCols::gather(tree, x);
    let score_of = |t: &Node| {
        cols.with_predictions(t, x, |pred| metrics::score_slope_pairs(pred, y, pairs))
    };
    let start = score_of(tree);
    if iters == 0 {
        return start;
    }
    let mut trial = tree.clone();
    fit_weighted(&mut trial, x, y, &[], iters);
    slope_irls(&mut trial, x, y, pairs, iters);
    coordinate_polish_by(&mut trial, iters.max(1), &score_of);
    let score = score_of(&trial);
    if improves(score, start) {
        *tree = trial;
        score
    } else {
        start
    }
}

/// The consecutive pairs `[k − 1, k]` of an `n`-row sample: the pair set of a
/// sample without [`crate::data::Sample::pairs`].
pub fn consecutive_pairs(n: usize) -> Vec<[u32; 2]> {
    (1..n).map(|k| [(k - 1) as u32, k as u32]).collect()
}

/// `Σ |(f_b − f_a) − (y_b − y_a)|` over `pairs` at constants `c`, `+inf` when
/// any prediction is not finite (the rule of [`metrics::score_slope_pairs`]).
fn slope_sum(f: &Flat, x: &[Vec<f64>], y: &[f64], pairs: &[[u32; 2]], c: &[f64], v: &mut [f64]) -> f64 {
    let mut pred = Vec::with_capacity(x.len());
    for row in x {
        eval_row(f, row, c, v);
        let p = v[f.root];
        if !p.is_finite() {
            return f64::INFINITY;
        }
        pred.push(p);
    }
    let mut acc = 0.0;
    for &[a, b] in pairs {
        let (a, b) = (a as usize, b as usize);
        acc += ((pred[b] - pred[a]) - (y[b] - y[a])).abs();
    }
    acc
}

/// #236: the normal equations of one IRLS round on the first differences:
/// the row of pair `[a, b]` is `√u·(∇f_b − ∇f_a)` with response `√u·g`,
/// `g = (f_b − f_a) − (y_b − y_a)`, `u = 1/max(|g|, 1e-6)`. `None` when a
/// prediction or a derivative is not finite.
#[allow(clippy::too_many_arguments)]
fn slope_normal_equations(
    f: &Flat,
    x: &[Vec<f64>],
    y: &[f64],
    pairs: &[[u32; 2]],
    c: &[f64],
    v: &mut [f64],
    adj: &mut [f64],
    grad: &mut [f64],
) -> Option<(Vec<Vec<f64>>, Vec<f64>)> {
    let k = f.nconst;
    let mut pred = Vec::with_capacity(x.len());
    let mut jac = Vec::with_capacity(x.len() * k);
    for row in x {
        eval_row(f, row, c, v);
        let p = v[f.root];
        backward(f, v, adj, grad);
        if !p.is_finite() || grad.iter().any(|g| !g.is_finite()) {
            return None;
        }
        pred.push(p);
        jac.extend_from_slice(grad);
    }
    let mut jtj = vec![vec![0.0; k]; k];
    let mut jtr = vec![0.0; k];
    let mut d = vec![0.0; k];
    for &[a, b] in pairs {
        let (a, b) = (a as usize, b as usize);
        let g = (pred[b] - pred[a]) - (y[b] - y[a]);
        if !g.is_finite() {
            return None;
        }
        let s = (1.0 / g.abs().max(1e-6)).sqrt();
        for j in 0..k {
            d[j] = s * (jac[b * k + j] - jac[a * k + j]);
        }
        for i in 0..k {
            for j in 0..=i {
                jtj[i][j] += d[i] * d[j];
            }
            jtr[i] += d[i] * s * g;
        }
    }
    for i in 0..k {
        for j in 0..i {
            jtj[j][i] = jtj[i][j];
        }
    }
    Some((jtj, jtr))
}

/// #236: IRLS on the first differences, the CPU twin of the device slope arm
/// (`RC_LOSS_SLOPE` in `src/cuda/eval.cu`). `min(iters, 4)` rounds of damped
/// LM sweeps re-weight from the current differences; every trial is judged on
/// the true slope sum with two halvings, and up to four undamped steps with one
/// halving follow. A constant whose differenced column is zero (an additive
/// level) gets a zero step, so the level stays where the squared fit put it.
/// The tree changes only when the slope sum strictly improves. Returns the
/// slope sum at the kept constants.
pub(crate) fn slope_irls(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    pairs: &[[u32; 2]],
    iters: usize,
) -> f64 {
    let f = flatten(tree);
    let k = f.nconst;
    let mut v = vec![0.0; f.op.len().max(1)];
    let mut c = vec![0.0; k];
    for i in 0..f.op.len() {
        if f.cslot[i] >= 0 {
            c[f.cslot[i] as usize] = f.val[i];
        }
    }
    let mut best = slope_sum(&f, x, y, pairs, &c, &mut v);
    if k == 0 || iters == 0 || pairs.is_empty() || !best.is_finite() || x.len() != y.len() {
        return best;
    }
    let mut adj = vec![0.0; f.op.len()];
    let mut grad = vec![0.0; k];
    let start = best;
    let rounds = iters.clamp(1, 4);
    let inner = (iters / rounds).max(1);
    let mut lambda = 1e-3;
    let mut normal: Option<(Vec<Vec<f64>>, Vec<f64>)> = None;
    // A failed assembly or solve, or an exactly zero step, ends the fit
    // without the undamped polish, as on the device.
    let mut stop = false;
    let step = |c: &[f64], delta: &[f64]| -> Vec<f64> {
        (0..k).map(|i| (c[i] + delta[i]).clamp(-FIT_CONSTANT_BOUND, FIT_CONSTANT_BOUND)).collect()
    };
    'rounds: for round in 0..rounds {
        if best == 0.0 {
            break;
        }
        if round > 0 {
            normal = None;
        }
        for _ in 0..inner {
            if normal.is_none() {
                normal = slope_normal_equations(&f, x, y, pairs, &c, &mut v, &mut adj, &mut grad);
            }
            let Some((jtj, jtr)) = normal.as_ref() else {
                stop = true;
                break 'rounds;
            };
            let mut rhs: Vec<f64> = jtr.iter().map(|g| -g).collect();
            let Some(delta) = solve(jtj, &mut rhs, lambda, k) else {
                stop = true;
                break 'rounds;
            };
            if delta.iter().all(|&d| d == 0.0) {
                stop = true;
                break 'rounds;
            }
            let mut trial = step(&c, &delta);
            let mut t = slope_sum(&f, x, y, pairs, &trial, &mut v);
            for _ in 0..2 {
                if t < best {
                    break;
                }
                trial = (0..k).map(|i| c[i] + 0.5 * (trial[i] - c[i])).collect();
                t = slope_sum(&f, x, y, pairs, &trial, &mut v);
            }
            if t < best {
                c = trial;
                best = t;
                lambda = (lambda / 8.0).max(1e-12);
                normal = None;
                if best == 0.0 {
                    break 'rounds;
                }
            } else {
                lambda *= 6.0;
                if lambda > 1e9 {
                    break 'rounds;
                }
            }
        }
    }
    for _ in 0..4 {
        if best == 0.0 || stop {
            break;
        }
        let Some((jtj, jtr)) =
            slope_normal_equations(&f, x, y, pairs, &c, &mut v, &mut adj, &mut grad)
        else {
            break;
        };
        let mut rhs: Vec<f64> = jtr.iter().map(|g| -g).collect();
        let Some(delta) = solve(&jtj, &mut rhs, 0.0, k) else { break };
        let mut trial = step(&c, &delta);
        let mut t = slope_sum(&f, x, y, pairs, &trial, &mut v);
        if !(t < best) {
            trial = (0..k).map(|i| c[i] + 0.5 * (trial[i] - c[i])).collect();
            t = slope_sum(&f, x, y, pairs, &trial, &mut v);
        }
        if t < best {
            c = trial;
            best = t;
        } else {
            break;
        }
    }
    if best < start {
        write_constants(tree, &f, &c);
    }
    best
}

/// Unweighted entry point for [`fit_weighted_metric`].
pub fn fit_metric(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    iters: usize,
    metric: Metric,
) -> f64 {
    fit_weighted_metric(tree, x, y, &[], iters, metric)
}

/// Evaluate `tree` on every row.
fn predictions(tree: &Node, x: &[Vec<f64>]) -> Vec<f64> {
    x.iter().map(|row| expr::eval(tree, row)).collect()
}

/// The configured metric at the tree's current constants.
fn metric_score(tree: &Node, x: &[Vec<f64>], y: &[f64], w: &[f64], metric: Metric) -> f64 {
    if x.len() != y.len() || (!w.is_empty() && w.len() != x.len()) {
        return f64::INFINITY;
    }
    let pred = predictions(tree, x);
    metrics::score_weighted(&pred, y, w, metric, expr::count_constants(tree))
}

/// #473: the input columns a tree reads, gathered once per fit call so every
/// probe scores through the compiled evaluator instead of the pointer walk.
///
/// `cols[var][row]`; a variable the tree does not read stays empty, and a row
/// shorter than the variable index reads `NaN`, as in [`expr::eval`]. A tree
/// that [`crate::eval_soa::compile`] rejects gathers nothing and every
/// prediction takes the row walk.
pub(crate) struct FitCols {
    cols: Vec<Vec<f64>>,
    rows: usize,
    scratch: std::cell::RefCell<Vec<f64>>,
}

impl FitCols {
    pub(crate) fn gather(tree: &Node, x: &[Vec<f64>]) -> FitCols {
        fn used(n: &Node, out: &mut Vec<usize>) {
            if n.op == Op::Input {
                out.push(n.val as usize);
            }
            for k in &n.kids {
                used(k, out);
            }
        }
        let mut cols = Vec::new();
        if crate::eval_soa::compile(tree).is_some() {
            let mut vars = Vec::new();
            used(tree, &mut vars);
            vars.sort_unstable();
            vars.dedup();
            cols.resize_with(vars.last().map_or(0, |&v| v + 1), Vec::new);
            for var in vars {
                cols[var] = x
                    .iter()
                    .map(|row| row.get(var).copied().unwrap_or(f64::NAN))
                    .collect();
            }
        }
        FitCols {
            cols,
            rows: x.len(),
            scratch: std::cell::RefCell::new(Vec::new()),
        }
    }

    /// Fill `out` with the predictions of `tree`.
    fn predictions_into(&self, tree: &Node, x: &[Vec<f64>], out: &mut Vec<f64>) {
        out.clear();
        match crate::eval_soa::compile(tree) {
            Some(program) => {
                out.resize(self.rows, 0.0);
                crate::eval_soa::eval_batch(&program, &self.cols, self.rows, out);
            }
            None => out.extend(x.iter().map(|row| expr::eval(tree, row))),
        }
    }

    /// Run `f` on the predictions of `tree`, held in a buffer that lives as long
    /// as this view.
    fn with_predictions<R>(&self, tree: &Node, x: &[Vec<f64>], f: impl FnOnce(&[f64]) -> R) -> R {
        let mut out = self.scratch.borrow_mut();
        self.predictions_into(tree, x, &mut out);
        f(&out)
    }
}

/// [`metric_score`] on the compiled evaluator.
fn metric_score_cols(
    tree: &Node,
    x: &[Vec<f64>],
    cols: &FitCols,
    y: &[f64],
    w: &[f64],
    metric: Metric,
) -> f64 {
    if x.len() != y.len() || (!w.is_empty() && w.len() != x.len()) {
        return f64::INFINITY;
    }
    let k = expr::count_constants(tree);
    cols.with_predictions(tree, x, |pred| metrics::score_weighted(pred, y, w, metric, k))
}

/// The metric-monotone keep rule: a trial replaces the incumbent only when its
/// score is finite and strictly lower. Two infinite scores never compare as an
/// improvement.
fn improves(score: f64, incumbent: f64) -> bool {
    score.is_finite() && score < incumbent
}

/// One IRLS round: fit weighted least squares to `target` with per-row
/// `weights`, then keep the trial only if the configured metric improves.
///
/// `target` and `weights` have one entry per row; the base `w` vector (if any)
/// is folded into `weights` before the call.
fn irls_fit<F>(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
    metric: Metric,
    weight_of: F,
) -> f64
where
    F: Fn(f64, usize) -> f64,
{
    // Keep the total number of LM sweeps close to `--fit-iters`: four weight
    // updates with `iters/4` inner sweeps each for the default of 8.
    let rounds = iters.clamp(1, 4);
    let inner = (iters / rounds).max(1);
    irls_rounds(tree, x, y, w, metric, rounds, inner, iters.max(4), |p, i| {
        let r = p - y[i];
        r.is_finite().then(|| (weight_of(r, i), y[i]))
    })
}

/// The flat program and tile core one IRLS call reuses for every weighted
/// solve, with the constants of the incumbent tree.
struct IrlsSolver {
    flat: Flat,
    core: tile::TileCore,
    c: Vec<f64>,
}

impl IrlsSolver {
    fn new(tree: &Node, x: &[Vec<f64>]) -> IrlsSolver {
        let flat = flatten(tree);
        let core = tile::TileCore::new(&flat, x);
        let c = flat_constants(&flat);
        IrlsSolver { flat, core, c }
    }

    /// One weighted solve from the incumbent constants: the fitted copy of
    /// `tree` and its constants. The incumbent is not changed.
    fn solve(
        &mut self,
        tree: &Node,
        target: &[f64],
        weights: &[f64],
        iters: usize,
    ) -> (Node, Vec<f64>) {
        EXACT_FITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let k = self.flat.nconst;
        let mut pass = tile::TileFit::new(&mut self.core, target, weights);
        // #990: the historical run only. A lower weighted SSE here can still
        // fail the round's test on the configured metric and end the rounds
        // earlier, so the relative-floor run of `lm_core` is not used.
        let (fitted, _, _) = lm_run(&mut pass, &self.c, k, iters, false);
        let mut trial = tree.clone();
        if k > 0 && iters > 0 {
            write_constants(&mut trial, &self.flat, &fitted);
        }
        (trial, fitted)
    }
}

/// IRLS with a per-row `(weight, target)` pair derived from the prediction at
/// the current constants.
///
/// Each of at most `rounds` rounds fits weighted least squares to the targets
/// with `inner` LM sweeps and is kept only if the configured metric strictly
/// improves; the first round that does not ends the loop. `row` returning
/// `None` ends the fit at the incumbent. The base `w` multiplies the weight,
/// and a zero-weight row gets weight 0.
///
/// One flat program and one tile core serve every solve of the call, and the
/// predictions that scored an accepted trial are the next round's weight
/// source.
#[allow(clippy::too_many_arguments)]
fn irls_rounds<F>(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    metric: Metric,
    rounds: usize,
    inner: usize,
    last: usize,
    row: F,
) -> f64
where
    F: Fn(f64, usize) -> Option<(f64, f64)>,
{
    if x.len() != y.len() || (!w.is_empty() && w.len() != x.len()) {
        return f64::INFINITY;
    }
    let cols = FitCols::gather(tree, x);
    let nconst = expr::count_constants(tree);
    let mut pred = Vec::new();
    cols.predictions_into(tree, x, &mut pred);
    let mut best = metrics::score_weighted(&pred, y, w, metric, nconst);
    if !best.is_finite() {
        return best;
    }
    if x.is_empty() {
        // No rows: a solve changes nothing, the first round is rejected.
        if best != 0.0 {
            let solves = u64::from(rounds > 0) + 1;
            EXACT_FITS.fetch_add(solves, std::sync::atomic::Ordering::Relaxed);
        }
        return best;
    }
    let mut target = vec![0.0; x.len()];
    let mut weights = vec![0.0; x.len()];
    let fill = |pred: &[f64], target: &mut [f64], weights: &mut [f64]| -> bool {
        for (i, &p) in pred.iter().enumerate() {
            let Some((factor, t)) = row(p, i) else {
                return false;
            };
            let base = if w.is_empty() { 1.0 } else { w[i] };
            // A zero-weight row must stay invisible to the fit, exactly as in
            // `fit_weighted`.
            weights[i] = if base > 0.0 { base * factor.max(0.0) } else { 0.0 };
            target[i] = t;
        }
        true
    };
    let mut solver: Option<IrlsSolver> = None;
    let mut trial_pred = Vec::new();
    for _ in 0..rounds {
        if best == 0.0 {
            return best;
        }
        if !fill(&pred, &mut target, &mut weights) {
            return best;
        }
        let s = solver.get_or_insert_with(|| IrlsSolver::new(tree, x));
        let (trial, fitted) = s.solve(tree, &target, &weights, inner);
        cols.predictions_into(&trial, x, &mut trial_pred);
        let score = metrics::score_weighted(&trial_pred, y, w, metric, nconst);
        if improves(score, best) {
            best = score;
            *tree = trial;
            s.c = fitted;
            std::mem::swap(&mut pred, &mut trial_pred);
        } else {
            break; // the majoriser no longer moves the objective
        }
    }
    // A final weighted solve at the converged weights removes the LM damping
    // that the short inner solves deliberately leave behind. It is only kept
    // when the configured loss improves, so it cannot make the fit worse.
    if best == 0.0 {
        return best;
    }
    if fill(&pred, &mut target, &mut weights) {
        let s = solver.get_or_insert_with(|| IrlsSolver::new(tree, x));
        let (trial, _) = s.solve(tree, &target, &weights, last);
        cols.predictions_into(&trial, x, &mut trial_pred);
        let score = metrics::score_weighted(&trial_pred, y, w, metric, nconst);
        if improves(score, best) {
            best = score;
            *tree = trial;
        }
    }
    best
}

/// Binary labels at the target midpoint, matching [`Metric::is_classification`].
fn classification_labels(y: &[f64]) -> Vec<f64> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in y {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let mid = 0.5 * (lo + hi);
    y.iter().map(|&v| if v > mid { 1.0 } else { 0.0 }).collect()
}

/// #234: the label sign `t = 2·[y > (min y + max y)/2] − 1` the log-loss fit
/// optimises against.
///
/// This is exactly the rule [`logistic_irls`] uses, computed from the full
/// sample and uploaded once to the device (`GpuEvaluator::set_fit_sign`), so
/// the device row weights `q(1−q)` are built from the same margin the CPU arm
/// uses. It is subset-independent for a two-valued target, and a single-valued
/// target degenerates to all `−1` — the caller must refuse that case (see
/// [`class_counts`]) instead of fitting a sign no data supports.
pub fn classification_signs(y: &[f64]) -> Vec<f64> {
    classification_labels(y)
        .into_iter()
        .map(|l| 2.0 * l - 1.0)
        .collect()
}

/// #289: the label sign under the **weighted** midpoint rule.
///
/// The midpoint is taken over rows with `w > 0` only, matching
/// [`crate::metrics::score_weighted`]'s weighted classification branch: a
/// zero-weight row is invisible, so a wild or masked target in it cannot move
/// the label of a row that counts. Masked rows get `-1`, which no scorer or
/// fitter reads because it skips `w = 0` before the row.
pub fn classification_signs_weighted(y: &[f64], w: &[f64]) -> Vec<f64> {
    if w.is_empty() {
        return classification_signs(y);
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&v, &wi) in y.iter().zip(w) {
        if wi > 0.0 {
            if !v.is_finite() {
                // A positive-weight non-finite target is invalid, not a label.
                // NaN signs make the device reject the row instead of silently
                // assigning it to a class the CPU scorer refuses.
                return vec![f64::NAN; y.len()];
            }
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let mid = 0.5 * (lo + hi);
    y.iter()
        .zip(w)
        .map(|(&v, &wi)| if wi > 0.0 && v > mid { 1.0 } else { -1.0 })
        .collect()
}

/// #289: `(positives, negatives)` among rows with `w > 0`.
pub fn class_counts_weighted(y: &[f64], w: &[f64]) -> (usize, usize) {
    if !w.is_empty()
        && y.iter()
            .zip(w)
            .any(|(&v, &wi)| wi > 0.0 && !v.is_finite())
    {
        // No valid labels: the caller labels this sample `single_class` and
        // keeps the exact CPU arm rather than fitting a NaN sign.
        return (0, 0);
    }
    let signs = classification_signs_weighted(y, w);
    let pos = if w.is_empty() {
        signs.iter().filter(|&&t| t > 0.0).count()
    } else {
        signs
            .iter()
            .zip(w)
            .filter(|(&t, &wi)| wi > 0.0 && t > 0.0)
            .count()
    };
    let total = if w.is_empty() {
        y.len()
    } else {
        w.iter().filter(|&&v| v > 0.0).count()
    };
    (pos, total - pos)
}

/// #234: `(positives, negatives)` under the [`classification_signs`] rule.
///
/// A log-loss fit needs both classes: with one class the unconstrained
/// likelihood has no finite minimiser and the fit only drives the logit to the
/// clamp, which is not a calibration. The arm reports the counts so the search
/// can label a single-class candidate set instead of scoring it.
pub fn class_counts(y: &[f64]) -> (usize, usize) {
    let signs = classification_signs(y);
    let pos = signs.iter().filter(|&&t| t > 0.0).count();
    (pos, signs.len() - pos)
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Logistic IRLS for the classification metrics.
///
/// The model output is the logit `p`; the label is `t ∈ {-1, +1}`. Log loss is
/// `ln(1 + exp(-t·p))`, whose Newton step is the weighted least-squares problem
/// `min Σ q(1−q)·(p − z)²` with `q = sigmoid(t·p)` and `z = p + t/q`. The
/// pseudo-response `z` is bounded because `q` is clamped; every trial is judged
/// by the configured metric, so `auc` and `hinge` may accept or reject a step
/// on their own (non-smooth) criterion.
fn logistic_irls(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
    metric: Metric,
) -> f64 {
    logistic_irls_counted(tree, x, y, w, iters, metric).0
}

/// [`logistic_irls`] and the number of rounds it accepted.
fn logistic_irls_counted(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    iters: usize,
    metric: Metric,
) -> (f64, usize) {
    if x.len() != y.len() || (!w.is_empty() && w.len() != x.len()) {
        return (f64::INFINITY, 0);
    }
    let mut best = metric_score(tree, x, y, w, metric);
    if !best.is_finite() {
        return (best, 0);
    }
    let labels = classification_labels(y);
    let rounds = iters.max(1).min(16);
    let mut accepted = 0;
    for _ in 0..rounds {
        let pred = predictions(tree, x);
        if pred.iter().any(|p| !p.is_finite()) {
            break;
        }
        let mut target = Vec::with_capacity(x.len());
        let mut weights = Vec::with_capacity(x.len());
        for (i, &p) in pred.iter().enumerate() {
            let t = 2.0 * labels[i] - 1.0;
            let q = sigmoid(t * p).clamp(1e-9, 1.0 - 1e-9);
            let base = if w.is_empty() { 1.0 } else { w[i] };
            weights.push(if base > 0.0 { base * q * (1.0 - q) } else { 0.0 });
            target.push((p + t / q).clamp(-1e6, 1e6));
        }
        let mut trial = tree.clone();
        fit_weighted(&mut trial, x, &target, &weights, 2);
        let score = metric_score(&trial, x, y, w, metric);
        if improves(score, best) {
            best = score;
            *tree = trial;
            accepted += 1;
        } else {
            break;
        }
    }
    (best, accepted)
}

/// Deterministic coordinate polish on a metric without a least-squares form.
///
/// The squared fit supplies the starting point. Each constant is then moved by
/// one of six geometric steps (`±10%, ±3%, ±1%` of `max(|c|, 1)`) and the move
/// is kept only if the configured metric strictly improves. The **first**
/// improver in that fixed ladder order is committed, never a later or larger
/// one, so the trajectory is reproducible. Sweeps stop early when a full pass
/// makes no improvement. No randomness is involved.
///
/// #230: for `rank_correlation` and `rank_correlation_signed` the trial score is
/// the **exact integer** form from [`metrics::RankTarget`] instead of the f64
/// Pearson-on-ranks value. The two agree to a few ulps; the integer form is
/// order-independent, which is what lets the CUDA rank stage reproduce this
/// ladder constant for constant (see [`rank::polish_rank_batch`]). The target
/// ranks are computed once per call instead of once per trial.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn coordinate_polish(
    tree: &mut Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    metric: Metric,
    sweeps: usize,
) {
    let cols = FitCols::gather(tree, x);
    coordinate_polish_cols(tree, x, &cols, y, w, metric, sweeps);
}

/// [`coordinate_polish`] over columns gathered by the caller (#473).
fn coordinate_polish_cols(
    tree: &mut Node,
    x: &[Vec<f64>],
    cols: &FitCols,
    y: &[f64],
    w: &[f64],
    metric: Metric,
    sweeps: usize,
) {
    let signed = rank_metric_signed(metric);
    // The exact path is used only when it is defined (finite target, no
    // weights); otherwise the f64 metric stays the authority, exactly as before.
    let target = match signed {
        Some(_) if w.is_empty() && x.len() == y.len() => metrics::RankTarget::new(y),
        _ => None,
    };
    let score_of = |tree: &Node| match (&target, signed) {
        (Some(t), Some(signed)) => cols.with_predictions(tree, x, |pred| t.score(pred, signed)),
        _ => metric_score_cols(tree, x, cols, y, w, metric),
    };
    coordinate_polish_by(tree, sweeps, &score_of);
}

/// The ladder walk of [`coordinate_polish`] for an arbitrary score.
fn coordinate_polish_by(tree: &mut Node, sweeps: usize, score_of: &dyn Fn(&Node) -> f64) {
    let mut best = score_of(tree);
    if !best.is_finite() {
        return;
    }
    let mut positions = Vec::new();
    let mut counter = 0;
    const_positions(tree, &mut positions, &mut counter);
    if positions.is_empty() {
        return;
    }
    for _ in 0..sweeps.min(12) {
        let mut improved = false;
        for &pos in &positions {
            let Some(node) = expr::nth(tree, pos) else {
                continue;
            };
            let original = node.val;
            let scale = original.abs().max(1.0);
            let mut accepted = false;
            for (mul, sign) in LADDER {
                let trial_value = original + sign * mul * scale;
                if let Some(node) = expr::nth_mut(tree, pos) {
                    node.val = trial_value;
                }
                let score = score_of(tree);
                if score.is_finite() && score < best {
                    best = score;
                    improved = true;
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                // No candidate improved: put the original value back.
                if let Some(node) = expr::nth_mut(tree, pos) {
                    node.val = original;
                }
            }
        }
        if !improved {
            break;
        }
    }
}

/// #230: the tree's constants in `GpuFitPlan` slot order (test/debug helper).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn constants_slots(tree: &Node) -> Vec<f64> {
    let f = flatten(tree);
    let mut c = vec![0.0; f.nconst];
    for i in 0..f.op.len() {
        if f.cslot[i] >= 0 {
            c[f.cslot[i] as usize] = f.val[i];
        }
    }
    c
}

/// #230: `Some(signed)` when `metric` is one of the exact-rank objectives.
///
/// `signed` distinguishes `1 − ρ` (`RankCorrelationSigned`) from `1 − |ρ|`
/// (`RankCorrelation`); every other metric returns `None`.
pub(crate) fn rank_metric_signed(metric: Metric) -> Option<bool> {
    match metric {
        Metric::RankCorrelation => Some(false),
        Metric::RankCorrelationSigned => Some(true),
        _ => None,
    }
}

/// #230: the fixed coordinate-polish ladder, in acceptance order.
///
/// `(step fraction, sign)`: `+10%, −10%, +3%, −3%, +1%, −1%` of
/// `max(|c|, 1)`. The CPU polish, the CUDA rank stage and the tests all read
/// this one table, so "the first improver" cannot drift between them.
pub(crate) const LADDER: [(f64, f64); 6] = [
    (0.1, 1.0),
    (0.1, -1.0),
    (0.03, 1.0),
    (0.03, -1.0),
    (0.01, 1.0),
    (0.01, -1.0),
];

/// Write the fitted shared constants back into every block body in `tree`.
fn apply_shared_constants(
    n: &mut Node,
    shared: &std::collections::HashMap<(usize, usize), usize>,
    best: &[f64],
) {
    if let Some(slot) = n.op.custom_slot() {
        if let Some(block) = &mut n.block {
            let mut ordinal = 0;
            apply_shared_body(&mut block.body, slot, shared, best, &mut ordinal);
        }
    }
    for k in &mut n.kids {
        apply_shared_constants(k, shared, best);
    }
}

fn apply_shared_body(
    n: &mut Node,
    slot: usize,
    shared: &std::collections::HashMap<(usize, usize), usize>,
    best: &[f64],
    ordinal: &mut usize,
) {
    if n.op == Op::Input {
        return;
    }
    if n.op == Op::Const {
        let ord = *ordinal;
        *ordinal += 1;
        if let Some(&cs) = shared.get(&(slot, ord)) {
            n.val = best[cs];
        }
        return;
    }
    if let Some(inner) = n.op.custom_slot() {
        for k in &mut n.kids {
            apply_shared_body(k, slot, shared, best, ordinal);
        }
        if let Some(block) = &mut n.block {
            let mut inner_ord = 0;
            apply_shared_body(&mut block.body, inner, shared, best, &mut inner_ord);
        }
        return;
    }
    for k in &mut n.kids {
        apply_shared_body(k, slot, shared, best, ordinal);
    }
}

/// Standard errors of the fitted constants, from the Gauss–Newton Jacobian at
/// the solution.
///
/// Treating the fitted constants as the parameters of a nonlinear
/// least-squares problem, the parameter covariance is
///
/// ```text
/// cov = sigma^2 * (JᵀJ)^-1,     sigma^2 = RSS / (n - k)
/// ```
///
/// where `J` is the residual Jacobian w.r.t. the constants (one row per data
/// point, from the same adjoint sweep the fitter uses), `RSS` the residual sum
/// of squares and `n - k` the residual degrees of freedom. The square roots of
/// the diagonal of `cov` are the constants' standard errors; dividing by
/// `|value|` gives a unit-free relative uncertainty.
///
/// `JᵀJ` is scaled to a correlation-like matrix before inversion, so the
/// conditioning test does not depend on the magnitude of each constant, and
/// inverted by Gaussian elimination with partial pivoting. When the matrix is
/// (near-)singular the constants can trade off against one another:
/// `ill_conditioned` is set and the unidentified ones get infinite errors.
#[derive(Clone, Debug)]
pub struct ConstantErrors {
    /// Fitted value of each constant, left to right (the [`crate::expr::nth`]
    /// order).
    pub values: Vec<f64>,
    /// `sqrt(cov_ii)`; infinite when the constant is not identified.
    pub std_errors: Vec<f64>,
    /// `std_errors[i] / |values[i]|`; infinite for a zero or unidentified one.
    pub relative: Vec<f64>,
    /// Residual degrees of freedom `n - k`.
    pub dof: usize,
    /// `JᵀJ` is (near-)singular, or the Jacobian has lost rank: the constants
    /// are not separately determined.
    pub ill_conditioned: bool,
    /// #257: rank of the correlation-scaled Gram matrix of the Jacobian
    /// (eigenvalues above `IDENTIFICATION_TAU` times the largest).
    pub rank: usize,
    /// #257: `sqrt(lambda_max / lambda_min)` of that matrix; infinite when
    /// `lambda_min <= 0`.
    pub condition_index: f64,
    /// #257: constants that carry a rank-loss direction (Belsley variance
    /// decomposition proportion at least `VDP_INVOLVED`); their errors are
    /// infinite.
    pub involved: Vec<usize>,
    /// #257: Driscoll-Kraay sandwich standard errors, when requested.
    pub std_errors_robust: Option<Vec<f64>>,
    pub relative_robust: Option<Vec<f64>>,
}

impl ConstantErrors {
    /// Every constant is separately determined: the Jacobian has full rank.
    pub fn identified(&self) -> bool {
        self.rank == self.values.len()
    }

    /// Practical identification: every robust relative error is at most 1.
    /// `None` without robust errors.
    pub fn practically_identified(&self) -> Option<bool> {
        self.relative_robust
            .as_ref()
            .map(|r| r.iter().all(|v| *v <= 1.0))
    }
}

/// A Gram eigenvalue at or below this fraction of the largest is a lost rank
/// (condition index above 1e4).
pub const IDENTIFICATION_TAU: f64 = 1e-8;
/// Belsley variance-decomposition proportion that attributes a rank-loss
/// direction to a constant.
pub const VDP_INVOLVED: f64 = 0.5;

/// Eigen-decomposition of a symmetric matrix by cyclic Jacobi sweeps over
/// `p < q` in row-major order (at most 64 sweeps; stops when the off-diagonal
/// sum of squares is below `1e-30 * trace^2`). Returns the eigenvalues in
/// descending order and the eigenvectors as `v[row][column]`, column `l`
/// belonging to eigenvalue `l`. Deterministic.
pub fn jacobi_eigen_sym(a: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let k = a.len();
    let mut m: Vec<Vec<f64>> = a.to_vec();
    let mut v = vec![vec![0.0; k]; k];
    for i in 0..k {
        v[i][i] = 1.0;
    }
    let trace: f64 = (0..k).map(|i| m[i][i]).sum();
    for _ in 0..64 {
        let mut off = 0.0;
        for p in 0..k {
            for q in (p + 1)..k {
                off += m[p][q] * m[p][q];
            }
        }
        if off <= 1e-30 * trace * trace {
            break;
        }
        for p in 0..k {
            for q in (p + 1)..k {
                let apq = m[p][q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (m[q][q] - m[p][p]) / (2.0 * apq);
                let t = if theta.abs() > 1e150 {
                    0.5 / theta
                } else {
                    theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt())
                };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for r in 0..k {
                    let (arp, arq) = (m[r][p], m[r][q]);
                    m[r][p] = c * arp - s * arq;
                    m[r][q] = s * arp + c * arq;
                }
                for r in 0..k {
                    let (apr, aqr) = (m[p][r], m[q][r]);
                    m[p][r] = c * apr - s * aqr;
                    m[q][r] = s * apr + c * aqr;
                }
                for r in 0..k {
                    let (vrp, vrq) = (v[r][p], v[r][q]);
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&x, &y| m[y][y].total_cmp(&m[x][x]).then(x.cmp(&y)));
    let vals = order.iter().map(|&i| m[i][i]).collect();
    let vecs = (0..k)
        .map(|r| order.iter().map(|&l| v[r][l]).collect())
        .collect();
    (vals, vecs)
}

struct Ident {
    rank: usize,
    condition_index: f64,
    involved: Vec<usize>,
    /// Pseudo-inverse of the scaled Gram over the kept directions: the finite
    /// errors of the uninvolved constants of a rank-deficient model.
    pinv: Vec<Vec<f64>>,
}

fn identification(corr: &[Vec<f64>]) -> Ident {
    let k = corr.len();
    let (vals, vecs) = jacobi_eigen_sym(corr);
    let lmax = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let lmin = vals.iter().cloned().fold(f64::INFINITY, f64::min);
    let lost = |l: f64| !(l > IDENTIFICATION_TAU * lmax);
    let rank = vals.iter().filter(|&&l| !lost(l)).count();
    let condition_index = if lmin > 0.0 && lmax > 0.0 {
        (lmax / lmin).sqrt()
    } else {
        f64::INFINITY
    };
    let floor = f64::EPSILON * lmax;
    let mut involved = Vec::new();
    for j in 0..k {
        let phi: Vec<f64> = (0..k).map(|l| vecs[j][l] * vecs[j][l] / vals[l].max(floor)).collect();
        let total: f64 = phi.iter().sum();
        if total > 0.0 && (0..k).any(|l| lost(vals[l]) && phi[l] / total >= VDP_INVOLVED) {
            involved.push(j);
        }
    }
    let mut pinv = vec![vec![0.0; k]; k];
    for l in 0..k {
        if lost(vals[l]) {
            continue;
        }
        for a in 0..k {
            for b in 0..k {
                pinv[a][b] += vecs[a][l] * vecs[b][l] / vals[l];
            }
        }
    }
    Ident { rank, condition_index, involved, pinv }
}

/// Compute each fitted constant's standard error at `tree`'s current values.
///
/// Returns `None` when there is nothing to report: no constants, no rows, or no
/// residual degrees of freedom (`n <= k`, so `sigma^2` is undefined). The
/// returned values are in left-to-right constant order, matching
/// [`crate::expr::nth`].
pub fn constant_errors(tree: &Node, x: &[Vec<f64>], y: &[f64]) -> Option<ConstantErrors> {
    constant_errors_weighted(tree, x, y, &[])
}

/// Weighted standard errors. `JᵀJ` and the RSS are weighted (`Σ wᵢ·…`), and the
/// residual degrees of freedom are `#rows with wᵢ > 0 − k`: a weight is treated
/// as a frequency, so a zero-weight row does not buy a degree of freedom. An
/// empty `w` reproduces [`constant_errors`] exactly.
pub fn constant_errors_weighted(
    tree: &Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
) -> Option<ConstantErrors> {
    constant_errors_core(tree, x, y, w, None)
}

/// As [`constant_errors_weighted`], plus Driscoll-Kraay sandwich errors
/// `(JᵀJ)⁻¹ Ω (JᵀJ)⁻¹`, with `Ω` built from per-timestamp sums of
/// `wᵢ Jᵢ rᵢ` (`keys` has one time key per row) and Bartlett lag `lag`.
pub fn constant_errors_robust(
    tree: &Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    keys: &[f64],
    lag: usize,
) -> Option<ConstantErrors> {
    if keys.len() != x.len().min(y.len()) {
        return None;
    }
    constant_errors_core(tree, x, y, w, Some((keys, lag)))
}

fn constant_errors_core(
    tree: &Node,
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    robust: Option<(&[f64], usize)>,
) -> Option<ConstantErrors> {
    if !w.is_empty() && w.len() != x.len().min(y.len()) {
        return None;
    }
    let f = flatten(tree);
    let k = f.nconst;
    let n = x.len().min(y.len());
    let npos = if w.is_empty() {
        n
    } else {
        w.iter().filter(|&&v| v > 0.0).count()
    };
    if k == 0 || n == 0 || npos <= k {
        return None;
    }
    let mut c = vec![0.0; k];
    for i in 0..f.op.len() {
        if f.cslot[i] >= 0 {
            c[f.cslot[i] as usize] = f.val[i];
        }
    }
    let key_index = robust.map(|(keys, _)| crate::noise::KeyIndex::new(keys));
    let mut group_sums = key_index
        .as_ref()
        .map(|ix| vec![0.0; ix.groups * k])
        .unwrap_or_default();
    let mut v = vec![0.0; f.op.len()];
    let mut adj = vec![0.0; f.op.len()];
    let mut grad = vec![0.0; k];
    let mut jtj = vec![vec![0.0; k]; k];
    let mut rss = 0.0;
    for (row_i, (row, &t)) in x.iter().zip(y).enumerate() {
        let sw = w.get(row_i).copied().unwrap_or(1.0);
        if !sw.is_finite() || sw < 0.0 {
            return None;
        }
        if sw == 0.0 {
            continue;
        }
        eval_row(&f, row, &c, &mut v);
        let r = v[f.root] - t;
        if !r.is_finite() {
            return None;
        }
        backward(&f, &v, &mut adj, &mut grad);
        for i in 0..k {
            let gi = grad[i];
            if !gi.is_finite() {
                return None;
            }
            for j in 0..=i {
                jtj[i][j] += sw * gi * grad[j];
            }
        }
        if let Some(ix) = &key_index {
            let g = ix.group[row_i];
            for j in 0..k {
                group_sums[g * k + j] += sw * grad[j] * r;
            }
        }
        rss += sw * r * r;
    }
    for i in 0..k {
        for j in 0..i {
            jtj[j][i] = jtj[i][j];
        }
    }
    let dof = npos - k;
    // Scale to a correlation-like matrix so collinearity is judged
    // independently of each constant's magnitude. A constant with no gradient
    // at all (e.g. inside an untaken branch) is never determined.
    let mut scale = vec![0.0; k];
    let mut flat: Vec<usize> = Vec::new();
    for i in 0..k {
        if jtj[i][i] > 0.0 && jtj[i][i].is_finite() {
            scale[i] = jtj[i][i].sqrt();
        } else {
            flat.push(i);
        }
    }
    if !flat.is_empty() {
        return Some(unidentified(c, dof, flat, None));
    }
    let mut corr = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            corr[i][j] = jtj[i][j] / (scale[i] * scale[j]);
        }
    }
    let ident = identification(&corr);
    let (inv, pivot_ratio) = match invert(&corr, k) {
        Some(r) => r,
        // An exact singularity: a rank-deficient model still reports the
        // pseudo-inverse errors of its uninvolved constants.
        None if ident.rank < k => (ident.pinv.clone(), 0.0),
        None => return Some(unidentified(c, dof, (0..k).collect(), Some(ident))),
    };
    // Below this pivot ratio the columns of `J` are nearly collinear: the
    // constants can trade off and the standard errors are not meaningful.
    const ILL_CONDITIONED: f64 = 1e-12;
    let identified = ident.rank == k;
    // A rank-deficient model has no usable inverse; its uninvolved constants
    // take their errors from the pseudo-inverse over the kept directions.
    let inv = if identified { inv } else { ident.pinv.clone() };
    let ill_conditioned = pivot_ratio < ILL_CONDITIONED || !identified;
    let sigma2 = rss / dof as f64;
    let mut std_errors = vec![0.0; k];
    let mut relative = vec![0.0; k];
    for i in 0..k {
        let cov_ii = sigma2 * inv[i][i] / (scale[i] * scale[i]);
        let se = if ident.involved.contains(&i) {
            f64::INFINITY
        } else if cov_ii >= 0.0 {
            cov_ii.sqrt()
        } else {
            f64::INFINITY
        };
        std_errors[i] = se;
        relative[i] = if c[i] == 0.0 {
            f64::INFINITY
        } else {
            se / c[i].abs()
        };
    }
    let (std_errors_robust, relative_robust) = match (&key_index, robust) {
        (Some(ix), Some((_, lag))) => {
            let omega = crate::noise::dk_cov_from_group_sums(&group_sums, ix.groups, k, lag);
            // cov = D^-1 inv D^-1 Omega D^-1 inv D^-1 in scaled coordinates.
            let os: Vec<Vec<f64>> = (0..k)
                .map(|a| (0..k).map(|b| omega[a][b] / (scale[a] * scale[b])).collect())
                .collect();
            let mut se = vec![0.0; k];
            let mut rel = vec![0.0; k];
            for i in 0..k {
                let mut acc = 0.0;
                for a in 0..k {
                    for b in 0..k {
                        acc += inv[i][a] * os[a][b] * inv[b][i];
                    }
                }
                let cov_ii = acc / (scale[i] * scale[i]);
                se[i] = if ident.involved.contains(&i) || !(cov_ii >= 0.0) {
                    f64::INFINITY
                } else {
                    cov_ii.sqrt()
                };
                rel[i] = if c[i] == 0.0 { f64::INFINITY } else { se[i] / c[i].abs() };
            }
            (Some(se), Some(rel))
        }
        _ => (None, None),
    };
    Some(ConstantErrors {
        values: c,
        std_errors,
        relative,
        dof,
        ill_conditioned,
        rank: ident.rank,
        condition_index: ident.condition_index,
        involved: ident.involved,
        std_errors_robust,
        relative_robust,
    })
}

/// Fallback for an unidentified system: values kept, every error infinite.
fn unidentified(values: Vec<f64>, dof: usize, involved: Vec<usize>, ident: Option<Ident>) -> ConstantErrors {
    let k = values.len();
    let (rank, condition_index) = match ident {
        Some(i) => (i.rank, i.condition_index),
        None => (k - involved.len(), f64::INFINITY),
    };
    ConstantErrors {
        values,
        std_errors: vec![f64::INFINITY; k],
        relative: vec![f64::INFINITY; k],
        dof,
        ill_conditioned: true,
        rank,
        condition_index,
        involved,
        std_errors_robust: None,
        relative_robust: None,
    }
}

/// Invert a `k x k` matrix by Gauss–Jordan elimination with partial pivoting.
///
/// Returns the inverse together with `min|pivot| / max|pivot|`, a cheap
/// conditioning heuristic (near zero means nearly singular), or `None` when a
/// pivot is numerically zero.
fn invert(a: &[Vec<f64>], k: usize) -> Option<(Vec<Vec<f64>>, f64)> {
    let mut m = vec![vec![0.0; 2 * k]; k];
    for i in 0..k {
        for j in 0..k {
            m[i][j] = a[i][j];
        }
        m[i][k + i] = 1.0;
    }
    let mut max_pivot = 0.0f64;
    let mut min_pivot = f64::INFINITY;
    for col in 0..k {
        let mut piv = col;
        for r in (col + 1)..k {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        let p = m[piv][col].abs();
        if p < 1e-300 {
            return None;
        }
        max_pivot = max_pivot.max(p);
        min_pivot = min_pivot.min(p);
        m.swap(col, piv);
        let d = m[col][col];
        for j in 0..2 * k {
            m[col][j] /= d;
        }
        for r in 0..k {
            if r == col {
                continue;
            }
            let factor = m[r][col];
            if factor != 0.0 {
                for j in 0..2 * k {
                    m[r][j] -= factor * m[col][j];
                }
            }
        }
    }
    let ratio = if max_pivot > 0.0 {
        min_pivot / max_pivot
    } else {
        0.0
    };
    let inv: Vec<Vec<f64>> = (0..k)
        .map(|i| (0..k).map(|j| m[i][k + j]).collect())
        .collect();
    Some((inv, ratio))
}

/// Analytic derivative of the whole expression w.r.t. one input variable,
/// evaluated over `x` (used for implicit/derivative objectives and for
/// checking candidate solutions). Kept simple: central finite differences.
pub fn partial(tree: &Node, x: &[f64], var: usize) -> f64 {
    let h = 1e-6;
    let mut xp = x.to_vec();
    let mut xm = x.to_vec();
    xp[var] += h;
    xm[var] -= h;
    (expr::eval(tree, &xp) - expr::eval(tree, &xm)) / (2.0 * h)
}

/// Analytic derivative of the model output w.r.t. **every input** at `x`.
///
/// This is the same adjoint (reverse-mode) sweep the fitter uses for constants
/// ([`fit`], [`constant_errors`]), seeded at the root but accumulated at the
/// `Input` leaves instead. One backward pass gives every input's derivative at
/// once, so a sensitivity analysis over `n` rows costs `O(n · nodes)` rather
/// than `2 · vars · n · nodes` for central differences.
///
/// The returned vector has one entry per element of `x`. An input that does not
/// occur in `tree` receives `0`; an input index outside `x` is ignored (the
/// same row would evaluate to `NaN`).
pub fn input_gradients(tree: &Node, x: &[f64]) -> Vec<f64> {
    InputGradients::new(tree).gradient(x).to_vec()
}

/// One tree prepared for repeated input-gradient sweeps: the flat form, the
/// constant vector and the scratch buffers are built once and reused per row.
pub(crate) struct InputGradients {
    f: Flat,
    c: Vec<f64>,
    v: Vec<f64>,
    adj: Vec<f64>,
    grad: Vec<f64>,
    cgrad: Vec<f64>,
}

impl InputGradients {
    pub(crate) fn new(tree: &Node) -> Self {
        let f = flatten(tree);
        let n = f.op.len();
        let mut c = vec![0.0; f.nconst];
        for i in 0..n {
            if f.cslot[i] >= 0 {
                c[f.cslot[i] as usize] = f.val[i];
            }
        }
        InputGradients {
            f,
            c,
            v: vec![0.0; n],
            adj: vec![0.0; n],
            grad: Vec::new(),
            cgrad: Vec::new(),
        }
    }

    /// Replace the tree's own constants, in pre-order, with `values`.
    pub(crate) fn set_constants(&mut self, values: &[f64]) {
        for (&slot, &val) in self.f.normal_order.iter().zip(values) {
            self.c[slot] = val;
        }
    }

    /// `∇f` at `x`; one forward and one backward sweep, no allocation.
    pub(crate) fn gradient(&mut self, x: &[f64]) -> &[f64] {
        self.grad.clear();
        self.grad.resize(x.len(), 0.0);
        eval_row(&self.f, x, &self.c, &mut self.v);
        backward_impl(&self.f, &self.v, &mut self.adj, None, Some(&mut self.grad));
        &self.grad
    }

    /// `∂f/∂cⱼ` at `x` for the tree's own constants (pre-order), written to
    /// `out`; one forward and one backward sweep.
    pub(crate) fn constant_gradient(&mut self, x: &[f64], out: &mut [f64]) {
        self.cgrad.clear();
        self.cgrad.resize(self.f.nconst, 0.0);
        eval_row(&self.f, x, &self.c, &mut self.v);
        backward_impl(&self.f, &self.v, &mut self.adj, Some(&mut self.cgrad), None);
        for (o, &slot) in out.iter_mut().zip(&self.f.normal_order) {
            *o = self.cgrad[slot];
        }
    }

    /// [`Self::gradient`] and [`Self::constant_gradient`] from one sweep: returns
    /// `∇f` and writes `∂f/∂cⱼ` to `out`.
    pub(crate) fn both_gradients(&mut self, x: &[f64], out: &mut [f64]) -> &[f64] {
        self.grad.clear();
        self.grad.resize(x.len(), 0.0);
        self.cgrad.clear();
        self.cgrad.resize(self.f.nconst, 0.0);
        eval_row(&self.f, x, &self.c, &mut self.v);
        backward_impl(
            &self.f,
            &self.v,
            &mut self.adj,
            Some(&mut self.cgrad),
            Some(&mut self.grad),
        );
        for (o, &slot) in out.iter_mut().zip(&self.f.normal_order) {
            *o = self.cgrad[slot];
        }
        &self.grad
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::{constant, input, node};

    #[test]
    fn resolve_fit_arm_table() {
        let ok = || Ok(());
        let no = |s: &str| Err(s.to_string());
        for &metric in Metric::all() {
            for request in [FitRequest::Unset, FitRequest::Auto] {
                for backend in [ok(), no("built without --features cuda")] {
                    for memory in [ok(), no("device_memory")] {
                        for cost in [true, false] {
                            for iters in [0usize, 8] {
                                let r = resolve_fit_arm(
                                    request,
                                    metric,
                                    iters,
                                    backend.clone(),
                                    memory.clone(),
                                    cost,
                                );
                                let want_reason = if !metric.is_least_squares() {
                                    "metric_not_least_squares".to_string()
                                } else if iters == 0 {
                                    "no_fit".to_string()
                                } else if let Err(why) = &backend {
                                    why.clone()
                                } else if let Err(why) = &memory {
                                    why.clone()
                                } else if !cost {
                                    "dispatch_cost".to_string()
                                } else {
                                    "admissible".to_string()
                                };
                                let device = want_reason == "admissible";
                                let ctx = format!("{metric:?} {request:?} iters={iters} {want_reason}");
                                assert_eq!(r.reason, want_reason, "{ctx}");
                                assert_eq!(r.source, request.source(), "{ctx}");
                                if device {
                                    assert_eq!(r.strategy, FitStrategy::Gpu, "{ctx}");
                                    assert_eq!(r.admission, FitAdmission::All, "{ctx}");
                                } else {
                                    assert_eq!(r.strategy, request.cpu_arm(), "{ctx}");
                                    assert_eq!(r.admission, FitAdmission::Screened, "{ctx}");
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(FitRequest::Unset.cpu_arm(), FitStrategy::Exact);
        assert_eq!(FitRequest::Auto.cpu_arm(), FitStrategy::Auto);
    }

    #[test]
    fn ls_cost_model_is_monotone() {
        for full in [false, true] {
            let mut was_cpu = false;
            for islands in 1..=16 {
                let device = ls_gpu_fit_worthwhile(islands, 16, 8, full);
                assert!(!(was_cpu && device), "more islands moved towards the device");
                was_cpu = !device;
            }
        }
        for islands in 1..=16 {
            let partial = ls_gpu_fit_worthwhile(islands, 16, 8, false);
            let full = ls_gpu_fit_worthwhile(islands, 16, 8, true);
            assert!(full || !partial, "coverage moved towards the CPU at {islands}");
        }
        // The measured boundary with eight fallback workers.
        assert!(ls_gpu_fit_worthwhile(1, 8, 8, false));
        assert!(ls_gpu_fit_worthwhile(4, 8, 8, false));
        assert!(!ls_gpu_fit_worthwhile(5, 8, 8, false));
        assert!(ls_gpu_fit_worthwhile(8, 8, 8, true));
        assert!(ls_gpu_fit_worthwhile(11, 16, 8, true));
        assert!(!ls_gpu_fit_worthwhile(12, 16, 8, true));
        // Cores cap the CPU side.
        assert!(ls_gpu_fit_worthwhile(64, 4, 8, false));
    }

    #[test]
    fn op_coverage_needs_a_fit_opcode_for_every_operator() {
        use Op::*;
        assert!(gpu_fit_op_coverage(&Op::default_set(), false));
        assert!(gpu_fit_op_coverage(
            &[
                Add, Min, Max, Step, Sign, Floor, Ceil, Round, Mod, Atan2, Equal, Less,
                LessOrEqual, Greater, GreaterOrEqual, And, Or, Xor, Not
            ],
            false
        ));
        assert!(gpu_fit_op_coverage(&[Add, Mul, Sin], false));
        assert!(!gpu_fit_op_coverage(&[Add, Mul, Sin], true));
        let no_fit_opcode = [
            Asinh, Acosh, Atanh, Require, Between, Constrain, Complexity, Variables, Constants,
            Contains, ContainsOp,
        ];
        for name in Op::names() {
            let op = Op::from_name(name).expect("a listed operator parses");
            let listed = no_fit_opcode.contains(&op) || matches!(op, Agg(_));
            assert_eq!(gpu_fit_opcode(op).is_none(), listed, "`{name}`");
        }
    }

    #[test]
    fn fit_admission_names_round_trip() {
        for a in [FitAdmission::Screened, FitAdmission::All] {
            assert_eq!(FitAdmission::parse(a.name()), Some(a));
        }
        assert_eq!(FitAdmission::default(), FitAdmission::Screened);
        assert_eq!(FitAdmission::parse("half"), None);
    }

    fn implicit_circle() -> (Vec<Vec<f64>>, Vec<f64>) {
        let n = 60;
        let x = (0..n)
            .map(|i| {
                let a = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                let r = 1.0 + 0.1 * ((i * 7 % 11) as f64 - 5.0) / 5.0;
                vec![r * a.cos(), r * a.sin()]
            })
            .collect();
        (x, vec![0.0; n])
    }

    fn circle_tree(c: f64) -> Node {
        node(
            Op::Sub,
            vec![
                node(
                    Op::Add,
                    vec![
                        node(Op::Square, vec![input(0)]),
                        node(Op::Square, vec![input(1)]),
                    ],
                ),
                constant(c),
            ],
        )
    }

    /// #396: on an implicit sample (`y == 0`) `implicit_residual` is the
    /// `absolute` objective, so its fit moves the constant and matches the
    /// `absolute` fit bit for bit.
    #[test]
    fn implicit_residual_fit_matches_absolute_and_moves_constants() {
        let (x, y) = implicit_circle();
        let mut a = circle_tree(1.7);
        let mut r = circle_tree(1.7);
        let before = r.clone();
        let ea = fit_weighted_metric(&mut a, &x, &y, &[], 8, Metric::Absolute);
        let er = fit_weighted_metric(&mut r, &x, &y, &[], 8, Metric::ImplicitResidual);
        assert!(er.is_finite());
        assert_ne!(r, before, "constants must move");
        assert_eq!(er.to_bits(), ea.to_bits());
        assert_eq!(r, a);
    }

    #[test]
    fn keep_rule_never_compares_infinite_scores() {
        let inf = f64::INFINITY;
        assert!(!improves(inf, inf));
        assert!(!improves(f64::NAN, inf));
        assert!(!improves(inf, 1.0));
        assert!(improves(1.0, inf));
        assert!(improves(0.5, 1.0));
        assert!(!improves(1.0, 1.0));
    }

    /// #169: the GPU fit plan's constant cap is 20. `p <= 20` is offered to the
    /// kernel (no silent fallback) and `p = 21` is the first labelled
    /// `too_many_constants` rejection. CPU-only: the plan builder is shared by
    /// every build.
    #[test]
    fn the_gpu_fit_plan_accepts_twenty_constants_not_twenty_one() {
        fn many_constants(p: usize) -> Node {
            let mut t = node(Op::Mul, vec![constant(0.1), input(0)]);
            for k in 1..p {
                t = node(
                    Op::Add,
                    vec![
                        t,
                        node(Op::Mul, vec![constant(0.2 + 0.01 * k as f64), input(k)]),
                    ],
                );
            }
            t
        }
        assert_eq!(GPU_FIT_MAX_CONSTANTS, 20);
        for p in 17..=20usize {
            let plan = gpu_fit_plan_reason(&many_constants(p), false)
                .unwrap_or_else(|e| panic!("p={} must be accepted: {:?}", p, e));
            assert_eq!(plan.nconst, p);
        }
        assert_eq!(
            gpu_fit_plan_reason(&many_constants(21), false).err(),
            Some(GpuFitReject::TooManyConstants)
        );
    }

    /// Gradient of the root w.r.t. every constant, via the adjoint sweep.
    fn analytic_grad(tree: &Node, x: &[f64]) -> Vec<f64> {
        let f = flatten(tree);
        let n = f.op.len();
        let mut c = vec![0.0; f.nconst];
        for i in 0..n {
            if f.cslot[i] >= 0 {
                c[f.cslot[i] as usize] = f.val[i];
            }
        }
        let mut v = vec![0.0; n];
        let mut adj = vec![0.0; n];
        let mut g = vec![0.0; f.nconst];
        eval_row(&f, x, &c, &mut v);
        backward(&f, &v, &mut adj, &mut g);
        g
    }

    /// Compare the adjoint gradient against central finite differences of the
    /// evaluator, perturbing one constant at a time.
    fn check_grad<F: Fn(&[f64]) -> Node>(build: F, c: &[f64], x: &[f64]) {
        let tree = build(c);
        let g = analytic_grad(&tree, x);
        assert_eq!(g.len(), c.len());
        let h = 1e-6;
        for k in 0..c.len() {
            let mut cp = c.to_vec();
            let mut cm = c.to_vec();
            cp[k] += h;
            cm[k] -= h;
            let fd = (expr::eval(&build(&cp), x) - expr::eval(&build(&cm), x)) / (2.0 * h);
            assert!(
                (g[k] - fd).abs() <= 1e-4 * (1.0 + fd.abs()),
                "constant {k}: analytic {a} vs finite difference {fd}",
                a = g[k]
            );
        }
    }

    #[test]
    fn adjoint_matches_finite_differences() {
        let x = [0.4];
        // Modified Bessel-free special functions: erf, erfc, asinh.
        check_grad(
            |c| node(Op::Erf, vec![node(Op::Mul, vec![constant(c[0]), input(0)])]),
            &[1.3],
            &x,
        );
        check_grad(
            |c| node(Op::Erfc, vec![node(Op::Mul, vec![constant(c[0]), input(0)])]),
            &[1.3],
            &x,
        );
        check_grad(
            |c| node(Op::Asinh, vec![node(Op::Mul, vec![constant(c[0]), input(0)])]),
            &[0.7],
            &[0.5],
        );
        // acosh / atanh, evaluated strictly inside their domains.
        check_grad(
            |c| node(Op::Acosh, vec![node(Op::Add, vec![constant(c[0]), input(0)])]),
            &[2.0],
            &[0.5],
        );
        check_grad(
            |c| node(Op::Atanh, vec![node(Op::Mul, vec![constant(c[0]), input(0)])]),
            &[0.5],
            &[0.8],
        );
        // atan2(c, x): d/dc = x / (x^2 + c^2).
        check_grad(|c| node(Op::Atan2, vec![constant(c[0]), input(0)]), &[1.2], &[2.0]);
        // mod with both arguments movable: d/da = 1, d/db = -floor(a/b).
        check_grad(
            |c| {
                node(
                    Op::Mod,
                    vec![
                        node(Op::Mul, vec![constant(c[0]), input(0)]),
                        constant(c[1]),
                    ],
                )
            },
            &[3.0, 4.0],
            &[1.7],
        );
    }

    #[test]
    fn min_max_subgradient_flows_to_active_argument() {
        let x = [3.0];
        // c is the smaller argument: all of the gradient goes to it.
        check_grad(|c| node(Op::Min, vec![constant(c[0]), input(0)]), &[-1.0], &x);
        // c is the larger argument.
        check_grad(|c| node(Op::Max, vec![constant(c[0]), input(0)]), &[5.0], &x);

        // On a tie the subgradient is split evenly between the arguments.
        let tie = node(Op::Min, vec![constant(2.0), constant(2.0)]);
        assert_eq!(analytic_grad(&tie, &[0.0]), vec![0.5, 0.5]);
        let tie = node(Op::Max, vec![constant(2.0), constant(2.0)]);
        assert_eq!(analytic_grad(&tie, &[0.0]), vec![0.5, 0.5]);
    }

    #[test]
    fn floor_like_operators_have_zero_gradient() {
        // Piecewise-constant operators: derivative 0 away from the jumps.
        for op in [Op::Floor, Op::Ceil, Op::Round, Op::Sign, Op::Step] {
            let tree = node(op, vec![node(Op::Mul, vec![constant(1.3), input(0)])]);
            assert_eq!(analytic_grad(&tree, &[1.7]), vec![0.0]);
        }
    }

    #[test]
    fn zero_adjoint_warning_lists_only_sign_and_step() {
        let step = node(Op::Step, vec![node(Op::Mul, vec![constant(1.3), input(0)])]);
        assert_eq!(zero_adjoint_ops(&step), vec!["step"]);
        let sign = node(Op::Sign, vec![step.clone()]);
        assert_eq!(zero_adjoint_ops(&sign), vec!["sign", "step"]);
        // A smooth tree raises no warning, and rounding is not reported.
        let smooth = node(Op::Sin, vec![node(Op::Mul, vec![constant(1.3), input(0)])]);
        assert!(zero_adjoint_ops(&smooth).is_empty());
        let rounded = node(Op::Round, vec![node(Op::Mul, vec![constant(1.3), input(0)])]);
        assert!(zero_adjoint_ops(&rounded).is_empty());
    }

    #[test]
    fn comparisons_and_not_have_zero_gradient() {
        // Comparisons are piecewise constant (0/1) and `not` is too, so their
        // subgradient is 0 a.e., exactly like `step`.
        for op in [
            Op::Equal,
            Op::Less,
            Op::LessOrEqual,
            Op::Greater,
            Op::GreaterOrEqual,
        ] {
            let tree = node(op, vec![constant(1.3), input(0)]);
            assert_eq!(analytic_grad(&tree, &[1.7]), vec![0.0], "{op:?}");
        }
        let not = node(Op::Not, vec![node(Op::Mul, vec![constant(1.3), input(0)])]);
        assert_eq!(analytic_grad(&not, &[1.7]), vec![0.0]);
    }

    #[test]
    fn logical_subgradients_match_the_documented_surrogate() {
        let g = |op: Op, a: f64, b: f64| {
            analytic_grad(&node(op, vec![constant(a), constant(b)]), &[0.0])
        };
        // and: d/da = [b>0], d/db = [a>0].
        assert_eq!(g(Op::And, 1.0, 1.0), vec![1.0, 1.0]);
        assert_eq!(g(Op::And, 1.0, -1.0), vec![0.0, 1.0]);
        assert_eq!(g(Op::And, -1.0, -1.0), vec![0.0, 0.0]);
        // or: d/da = 1-[b>0], d/db = 1-[a>0].
        assert_eq!(g(Op::Or, 1.0, 1.0), vec![0.0, 0.0]);
        assert_eq!(g(Op::Or, 1.0, -1.0), vec![1.0, 0.0]);
        assert_eq!(g(Op::Or, -1.0, -1.0), vec![1.0, 1.0]);
        // xor: d/da = 1-2[b>0], d/db = 1-2[a>0].
        assert_eq!(g(Op::Xor, 1.0, 1.0), vec![-1.0, -1.0]);
        assert_eq!(g(Op::Xor, 1.0, -1.0), vec![1.0, -1.0]);
        assert_eq!(g(Op::Xor, -1.0, -1.0), vec![1.0, 1.0]);
    }

    #[test]
    fn constraint_gradients_pass_through_while_feasible() {
        // require/constrain return their argument, so d/da = 1 while feasible.
        assert_eq!(analytic_grad(&node(Op::Require, vec![constant(2.0)]), &[0.0]), vec![1.0]);
        assert_eq!(analytic_grad(&node(Op::Constrain, vec![constant(2.0)]), &[0.0]), vec![1.0]);
        // Violated: the value is NaN, so no gradient flows.
        assert_eq!(analytic_grad(&node(Op::Require, vec![constant(-1.0)]), &[0.0]), vec![0.0]);
        assert_eq!(analytic_grad(&node(Op::Constrain, vec![constant(0.0)]), &[0.0]), vec![0.0]);
        // between(v, lo, hi) returns v; the bounds get no gradient.
        let feasible =
            node(Op::Between, vec![constant(1.0), constant(0.0), constant(2.0)]);
        assert_eq!(analytic_grad(&feasible, &[0.0]), vec![1.0, 0.0, 0.0]);
        let violated =
            node(Op::Between, vec![constant(3.0), constant(0.0), constant(2.0)]);
        assert_eq!(analytic_grad(&violated, &[0.0]), vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn fit_value_of_matches_the_public_evaluator() {
        // The flat evaluator used by the fitter must agree with `expr::eval`
        // on every new primitive.
        let check = |tree: Node, x: &[f64]| {
            let f = flatten(&tree);
            let mut c = vec![0.0; f.nconst];
            for i in 0..f.op.len() {
                if f.cslot[i] >= 0 {
                    c[f.cslot[i] as usize] = f.val[i];
                }
            }
            let mut v = vec![0.0; f.op.len()];
            eval_row(&f, x, &c, &mut v);
            let got = v[f.root];
            let want = expr::eval(&tree, x);
            assert!(
                (got.is_nan() && want.is_nan()) || got == want,
                "flat {got} vs eval {want} for {tree:?}"
            );
        };
        check(node(Op::Equal, vec![constant(2.0), constant(2.0)]), &[0.0]);
        check(node(Op::Less, vec![constant(1.0), constant(2.0)]), &[0.0]);
        check(node(Op::LessOrEqual, vec![constant(2.0), constant(2.0)]), &[0.0]);
        check(node(Op::Greater, vec![constant(3.0), constant(2.0)]), &[0.0]);
        check(node(Op::GreaterOrEqual, vec![constant(2.0), constant(2.0)]), &[0.0]);
        check(node(Op::And, vec![constant(1.0), constant(-1.0)]), &[0.0]);
        check(node(Op::Or, vec![constant(1.0), constant(-1.0)]), &[0.0]);
        check(node(Op::Xor, vec![constant(1.0), constant(-1.0)]), &[0.0]);
        check(node(Op::Not, vec![constant(0.0)]), &[0.0]);
        check(node(Op::Require, vec![input(0)]), &[2.0]);
        check(node(Op::Require, vec![input(0)]), &[-2.0]);
        check(node(Op::Constrain, vec![input(0)]), &[2.0]);
        check(node(Op::Between, vec![input(0), constant(-1.0), constant(1.0)]), &[0.5]);
        check(node(Op::Between, vec![input(0), constant(-1.0), constant(1.0)]), &[2.0]);
    }

    /// Wrap scalars as single-input rows.
    fn rows(xs: &[f64]) -> Vec<Vec<f64>> {
        xs.iter().map(|&v| vec![v]).collect()
    }

    #[test]
    fn clean_law_has_small_relative_errors() {
        // y = a*x + b on well-spread x with a little noise: both constants are
        // pinned down tightly.
        let x = rows(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let noise = [0.01, -0.015, 0.008, -0.012, 0.02, -0.005, 0.006, -0.02, 0.011, -0.003];
        let y: Vec<f64> = x.iter().zip(noise).map(|(r, e)| 2.0 * r[0] + 1.0 + e).collect();

        let mut tree = node(
            Op::Add,
            vec![node(Op::Mul, vec![constant(1.0), input(0)]), constant(0.0)],
        );
        fit(&mut tree, &x, &y, 25);

        let e = constant_errors(&tree, &x, &y).expect("errors for a definite fit");
        assert!(!e.ill_conditioned, "a linear law is well conditioned");
        assert_eq!(e.std_errors.len(), 2);
        assert_eq!(e.dof, y.len() - 2);
        for r in &e.relative {
            assert!(
                r.is_finite() && *r < 0.05,
                "relative uncertainty should be small: {:?}",
                e.relative
            );
        }
    }

    #[test]
    fn degenerate_constants_are_flagged() {
        // a + b: both gradients are identically 1, so the two constants can
        // trade off and the data cannot tell them apart.
        let x = rows(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let y = vec![3.0, 2.7, 3.2, 2.9, 3.1, 3.05, 2.95, 3.0];
        let tree = node(Op::Add, vec![constant(2.0), constant(1.0)]);

        let e = constant_errors(&tree, &x, &y).expect("still reports the values");
        assert!(e.ill_conditioned, "a + b is unidentified");
        assert!(
            e.relative.iter().all(|r| !r.is_finite() || *r > 1.0),
            "unidentified constants have large/infinite relative uncertainty: {:?}",
            e.relative
        );
    }

    #[test]
    fn nearly_degenerate_model_reports_large_uncertainty() {
        // y = a*x + b with x almost constant: the design is nearly singular, so
        // at least one constant is very poorly determined.
        let x = rows(&[1.0, 1.0 + 1e-6, 1.0 + 2e-6, 1.0 + 3e-6, 1.0 + 4e-6, 1.0 + 5e-6]);
        let y = vec![3.0, 2.9, 3.1, 3.0, 2.95, 3.05];
        let tree = node(
            Op::Add,
            vec![node(Op::Mul, vec![constant(1.0), input(0)]), constant(2.0)],
        );

        let e = constant_errors(&tree, &x, &y).expect("reports the values");
        assert!(
            e.ill_conditioned || e.relative.iter().any(|r| *r > 1.0),
            "nearly collinear gradients must be flagged or show a large relative uncertainty: {:?}",
            e.relative
        );
    }

    #[test]
    fn constant_errors_returns_none_without_enough_information() {
        let x = rows(&[0.0, 1.0, 2.0, 3.0]);
        let y = vec![1.0, 2.0, 3.0, 4.0];

        // No constants at all.
        assert!(constant_errors(&input(0), &x, &y).is_none());
        // No data rows.
        let tree = node(Op::Add, vec![constant(1.0), input(0)]);
        assert!(constant_errors(&tree, &[], &[]).is_none());
        // No residual degrees of freedom (n <= k).
        let two = node(Op::Add, vec![constant(1.0), constant(2.0)]);
        assert!(constant_errors(&two, &rows(&[0.0]), &[1.0]).is_none());
    }

    /// Evaluate a tree through the fitter's flat representation, including the
    /// constants stored on its nodes.
    fn flat_value(tree: &Node, x: &[f64]) -> f64 {
        let f = flatten(tree);
        let n = f.op.len();
        let mut c = vec![0.0; f.nconst];
        for i in 0..n {
            if f.cslot[i] >= 0 {
                c[f.cslot[i] as usize] = f.val[i];
            }
        }
        let mut v = vec![0.0; n];
        eval_row(&f, x, &c, &mut v);
        v[f.root]
    }

    fn flat_sse(tree: &Node, x: &[Vec<f64>], y: &[f64]) -> f64 {
        let f = flatten(tree);
        let n = f.op.len();
        let mut c = vec![0.0; f.nconst];
        for i in 0..n {
            if f.cslot[i] >= 0 {
                c[f.cslot[i] as usize] = f.val[i];
            }
        }
        let mut v = vec![0.0; n];
        sse(&f, x, y, &[], &c, &mut v)
    }

    /// #87: the fitter's guarded operators must produce the same value as
    /// `expr::eval`, bit for bit. A finite fitter value where the scorer says
    /// NaN/infinity would make the reused SSE wrong.
    #[test]
    fn value_of_matches_expr_eval_on_guarded_operators() {
        let div = || {
            node(
                Op::Div,
                vec![
                    constant(1.0),
                    node(Op::Sub, vec![input(0), constant(0.5)]),
                ],
            )
        };
        let cases = vec![
            // Div: denominator exactly zero and just inside the guard.
            (div(), vec![0.5]),
            (div(), vec![0.5 + 1e-13]),
            // Exp: > 700 is +inf in `expr::eval`; 700 is still finite.
            (
                node(Op::Exp, vec![node(Op::Mul, vec![constant(701.0), input(0)])]),
                vec![1.0],
            ),
            (
                node(Op::Exp, vec![node(Op::Mul, vec![constant(700.0), input(0)])]),
                vec![1.0],
            ),
        ];
        for (tree, x) in cases {
            let want = expr::eval(&tree, &x);
            let got = flat_value(&tree, &x);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "flat value {got} vs expr::eval {want} for {tree:?}"
            );
        }
    }

    /// #87: a guard that fires makes the fitter's SSE infinite, exactly as the
    /// scorer rejects the candidate, so no finite SSE can be reused.
    #[test]
    fn sse_is_infinite_when_a_guard_fires() {
        let x = vec![vec![0.5]];
        let y = vec![0.0];
        let div = node(
            Op::Div,
            vec![
                constant(1.0),
                node(Op::Sub, vec![input(0), constant(0.5)]),
            ],
        );
        assert!(flat_sse(&div, &x, &y).is_infinite());

        let x = vec![vec![1.0]];
        let exp = node(Op::Exp, vec![node(Op::Mul, vec![constant(701.0), input(0)])]);
        assert!(flat_sse(&exp, &x, &y).is_infinite());
    }

    /// #87: the fitter must reject a prediction/target length mismatch instead
    /// of silently fitting the shorter of the two.
    fn line(a: f64, b: f64) -> Node {
        node(
            Op::Add,
            vec![node(Op::Mul, vec![constant(a), input(0)]), constant(b)],
        )
    }

    fn values(tree: &Node) -> Vec<f64> {
        let mut out = Vec::new();
        let mut counter = 0;
        let mut positions = Vec::new();
        const_positions(tree, &mut positions, &mut counter);
        for pos in positions {
            out.push(expr::nth(tree, pos).unwrap().val);
        }
        out
    }

    #[test]
    fn squared_metric_fitting_is_bit_identical_to_the_old_path() {
        let x: Vec<Vec<f64>> = (0..31)
            .map(|i| vec![-1.0 + 2.0 * i as f64 / 30.0])
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|r| 2.0 * r[0].sin() + 0.25 * r[0] * r[0])
            .collect();
        let mut old = line(0.5, 0.0);
        let mut new = old.clone();
        let old_sse = fit_weighted(&mut old, &x, &y, &[], 8);
        let new_sse = fit_weighted_metric(&mut new, &x, &y, &[], 8, Metric::Squared);
        assert_eq!(old_sse.to_bits(), new_sse.to_bits());
        let (a, b) = (values(&old), values(&new));
        assert_eq!(a.len(), b.len());
        for (u, v) in a.iter().zip(&b) {
            assert_eq!(u.to_bits(), v.to_bits(), "squared changed a constant");
        }
    }

    /// An outlier the squared loss chases and the L1 loss ignores.
    fn outlier_fixture() -> (Vec<Vec<f64>>, Vec<f64>) {
        let xs = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0];
        let mut x = Vec::new();
        let mut y = Vec::new();
        for (i, &v) in xs.iter().enumerate() {
            x.push(vec![v]);
            y.push(if i == xs.len() - 1 { 20.0 } else { 2.0 * v + 1.0 });
        }
        (x, y)
    }

    #[test]
    fn l1_fitting_beats_squared_fitting_on_the_l1_objective() {
        let (x, y) = outlier_fixture();
        let mut l1 = line(0.5, 0.0);
        let mut l2 = line(0.5, 0.0);
        let l1_loss = fit_weighted_metric(&mut l1, &x, &y, &[], 16, Metric::Absolute);
        fit_weighted_metric(&mut l2, &x, &y, &[], 16, Metric::Squared);
        let l1_at_l1 = metric_score(&l1, &x, &y, &[], Metric::Absolute);
        let l1_at_l2 = metric_score(&l2, &x, &y, &[], Metric::Absolute);
        assert!(l1_at_l1 <= l1_at_l2, "{l1_at_l1} vs {l1_at_l2}");
        assert!((l1_loss - l1_at_l1).abs() < 1e-12);
        // The two objectives really do have different optima.
        assert!(l1_at_l2 > 1e-3, "the fixture must be asymmetric");
        let sse_l1 = metric_score(&l1, &x, &y, &[], Metric::Squared);
        let sse_l2 = metric_score(&l2, &x, &y, &[], Metric::Squared);
        assert!(sse_l2 < sse_l1, "squared should still win on its own loss");
    }

    #[test]
    fn log_squashed_fitting_beats_squared_fitting_on_its_objective() {
        let (x, y) = outlier_fixture();
        let mut robust = line(0.5, 0.0);
        let mut l2 = line(0.5, 0.0);
        fit_weighted_metric(&mut robust, &x, &y, &[], 16, Metric::LogSquashed);
        fit_weighted_metric(&mut l2, &x, &y, &[], 16, Metric::Squared);
        let a = metric_score(&robust, &x, &y, &[], Metric::LogSquashed);
        let b = metric_score(&l2, &x, &y, &[], Metric::LogSquashed);
        assert!(a < b, "log_squashed fit {a} vs squared fit {b}");
    }

    #[test]
    fn logistic_fitting_beats_squared_fitting_on_log_loss() {
        let x: Vec<Vec<f64>> = (0..21)
            .map(|i| vec![-1.0 + 2.0 * i as f64 / 20.0])
            .collect();
        // A deliberately soft, separable label boundary.
        let y: Vec<f64> = x.iter().map(|r| if r[0] > 0.1 { 1.0 } else { 0.0 }).collect();
        let mut logistic = line(0.1, 0.0);
        let mut l2 = line(0.1, 0.0);
        fit_weighted_metric(&mut logistic, &x, &y, &[], 16, Metric::LogLoss);
        fit_weighted_metric(&mut l2, &x, &y, &[], 16, Metric::Squared);
        let a = metric_score(&logistic, &x, &y, &[], Metric::LogLoss);
        let b = metric_score(&l2, &x, &y, &[], Metric::LogLoss);
        assert!(a < b, "logistic fit {a} vs squared fit {b}");
        // The same fitted logit is also a better hinge classifier.
        let hinge_a = metric_score(&logistic, &x, &y, &[], Metric::Hinge);
        let hinge_b = metric_score(&l2, &x, &y, &[], Metric::Hinge);
        assert!(hinge_a <= hinge_b + 1e-12);
    }

    #[test]
    fn correlation_fitting_beats_squared_fitting_on_correlation() {
        let (x, y) = outlier_fixture();
        let mut corr = line(0.5, 0.0);
        let mut l2 = line(0.5, 0.0);
        fit_weighted_metric(&mut corr, &x, &y, &[], 12, Metric::Correlation);
        fit_weighted_metric(&mut l2, &x, &y, &[], 12, Metric::Squared);
        let a = metric_score(&corr, &x, &y, &[], Metric::Correlation);
        let b = metric_score(&l2, &x, &y, &[], Metric::Correlation);
        assert!(a < b, "correlation fit {a} vs squared fit {b}");
    }

    #[test]
    fn l1_fit_recovers_a_clean_proportional_law() {
        let x: Vec<Vec<f64>> = (0..21)
            .map(|i| vec![-1.0 + 2.0 * i as f64 / 20.0])
            .collect();
        let y: Vec<f64> = x.iter().map(|r| r[0]).collect();
        let mut tree = node(Op::Mul, vec![constant(3.0), input(0)]);
        let loss = fit_weighted_metric(&mut tree, &x, &y, &[], 8, Metric::Absolute);
        assert!(loss < 1e-12, "loss={loss}, values={:?}", values(&tree));
    }

    /// #222: for a scale-only model `a·x` on positive `x`, the L1 optimum is
    /// the (base-weight × x)-weighted median of `y_i / x_i` — an exact,
    /// independent oracle for the IRLS arm, not a comparison with another
    /// iteration of the same code.
    #[test]
    fn l1_fit_matches_the_weighted_median_on_a_scale_model() {
        let ratios = [
            2.0, 2.1, 1.9, 2.05, 1.95, 30.0, 2.02, 1.98, -12.0, 2.03, 1.97,
        ];
        let xs = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3, 2.5];
        let base = [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 0.75, 1.0, 1.0];
        let x: Vec<Vec<f64>> = xs.iter().map(|&v| vec![v]).collect();
        let y: Vec<f64> = xs.iter().zip(&ratios).map(|(x, r)| x * r).collect();
        let mut order: Vec<usize> = (0..xs.len()).collect();
        order.sort_by(|&a, &b| ratios[a].partial_cmp(&ratios[b]).unwrap());
        let total: f64 = order.iter().map(|&i| base[i] * xs[i]).sum();
        let mut acc = 0.0;
        let mut median = f64::NAN;
        for &i in &order {
            acc += base[i] * xs[i];
            if acc >= 0.5 * total {
                median = ratios[i];
                break;
            }
        }
        let mut tree = node(Op::Mul, vec![constant(1.0), input(0)]);
        let fitted_loss = fit_weighted_metric(&mut tree, &x, &y, &base, 64, Metric::Absolute);
        let a = fitted_constants(&tree)[0];
        assert!(
            (a - median).abs() <= 1e-2 * median.abs().max(1.0),
            "IRLS {a} vs weighted median {median}"
        );
        // The parity claim is on the objective: the IRLS endpoint must not be
        // worse than the exact weighted median of this scale model.
        let pred_at = |c: f64| -> Vec<f64> { x.iter().map(|r| c * r[0]).collect() };
        // Lawson IRLS approaches the kink asymptotically (one weight goes to
        // infinity at the median), so the honest quality gate is that the
        // endpoint is within 0.1 % of the exact oracle, not bit-equal to it.
        let at_median = metrics::score_weighted(&pred_at(median), &y, &base, Metric::Absolute, 1);
        assert!(
            fitted_loss <= at_median * (1.0 + 1e-3),
            "IRLS loss {fitted_loss} worse than the weighted-median oracle {at_median}"
        );
    }

    /// #222: the arm is deterministic (bit for bit) and a non-finite row is
    /// reported as an infinite loss without corrupting the constants.
    #[test]
    fn l1_fit_is_deterministic_and_rejects_non_finite_rows() {
        let (x, y) = outlier_fixture();
        let mut a = line(0.5, 0.0);
        let mut b = line(0.5, 0.0);
        let la = fit_weighted_metric(&mut a, &x, &y, &[], 8, Metric::Absolute);
        let lb = fit_weighted_metric(&mut b, &x, &y, &[], 8, Metric::Absolute);
        assert_eq!(la.to_bits(), lb.to_bits());
        assert_eq!(
            fitted_constants(&a).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            fitted_constants(&b).iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let mut bad_y = y.clone();
        bad_y[2] = f64::NAN;
        let mut t = line(0.5, 0.0);
        let loss = fit_weighted_metric(&mut t, &x, &bad_y, &[], 8, Metric::Absolute);
        assert!(!loss.is_finite(), "a non-finite metric score must not be reported as a fit: {loss}");
        assert!(fitted_constants(&t).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fit_rejects_a_length_mismatch() {
        let x = vec![vec![0.0], vec![1.0]];
        let y = vec![0.0];
        let mut tree = node(Op::Mul, vec![constant(2.0), input(0)]);
        assert!(fit_weighted(&mut tree, &x, &y, &[], 4).is_infinite());
        assert!(flat_sse(&tree, &x, &y).is_infinite());
    }

    /// Fitted constants in slot order, read back through the flat form so the
    /// result does not depend on the tree walk used for write-back.
    fn fitted_constants(tree: &Node) -> Vec<f64> {
        let f = flatten(tree);
        let mut c = vec![0.0; f.nconst];
        for i in 0..f.op.len() {
            if f.cslot[i] >= 0 {
                c[f.cslot[i] as usize] = f.val[i];
            }
        }
        c
    }

    /// #95: caching `JᵀJ`/`Jᵀr` across damping retries must be bit-identical to
    /// rebuilding them for every λ. These are the constants and SSE recorded
    /// from the per-retry implementation. The `exp` case starts badly scaled
    /// and rejects several steps before finding the basin.
    #[test]
    fn lm_cached_fit_matches_recorded_baseline() {
        let lin_x: Vec<Vec<f64>> =
            (0..41).map(|i| vec![-4.0 + 0.2 * i as f64]).collect();
        let lin_y: Vec<f64> = lin_x
            .iter()
            .map(|r| 2.0 * r[0] + 1.0 + 0.05 * (3.0 * r[0]).sin())
            .collect();

        let quad_x: Vec<Vec<f64>> =
            (0..31).map(|i| vec![-3.0 + 0.2 * i as f64]).collect();
        let quad_y: Vec<f64> = quad_x
            .iter()
            .map(|r| 0.5 * r[0] * r[0] - 2.0 * r[0] + 1.0 + 0.02 * (5.0 * r[0]).cos())
            .collect();

        let exp_x: Vec<Vec<f64>> =
            (0..41).map(|i| vec![-1.0 + 0.05 * i as f64]).collect();
        let exp_y: Vec<f64> = exp_x
            .iter()
            .map(|r| (1.5 * r[0]).exp() + 0.001 * (10.0 * r[0]).sin())
            .collect();

        let rat_x: Vec<Vec<f64>> =
            (0..19).map(|i| vec![0.5 + 0.25 * i as f64]).collect();
        let rat_y: Vec<f64> = rat_x.iter().map(|r| 2.0 / (r[0] - 0.2) + 0.5).collect();

        let sin_x: Vec<Vec<f64>> =
            (0..63).map(|i| vec![-3.1 + 0.1 * i as f64]).collect();
        let sin_y: Vec<f64> = sin_x
            .iter()
            .map(|r| 2.5 * (0.7 * r[0]).sin() + 0.3)
            .collect();

        let weighted_w: Vec<f64> = (0..41)
            .map(|i| match i % 5 {
                0 => 0.0,
                1 | 2 => 0.25,
                _ => 2.0,
            })
            .collect();

        let cases: Vec<(&str, Node, Vec<Vec<f64>>, Vec<f64>, Vec<f64>)> = vec![
            (
                "linear",
                node(
                    Op::Add,
                    vec![
                        node(Op::Mul, vec![constant(0.0), input(0)]),
                        constant(0.0),
                    ],
                ),
                lin_x.clone(),
                lin_y.clone(),
                vec![],
            ),
            (
                "quadratic",
                node(
                    Op::Add,
                    vec![
                        node(
                            Op::Mul,
                            vec![
                                constant(0.0),
                                node(Op::Mul, vec![input(0), input(0)]),
                            ],
                        ),
                        node(
                            Op::Add,
                            vec![
                                node(Op::Mul, vec![constant(0.0), input(0)]),
                                constant(0.0),
                            ],
                        ),
                    ],
                ),
                quad_x,
                quad_y,
                vec![],
            ),
            (
                // Badly scaled start: exp(3x) fitted to exp(1.5x). Damping
                // rejects step after step here, which is the path #95 caches.
                "exp_bad_scale",
                node(
                    Op::Add,
                    vec![
                        node(Op::Exp, vec![node(Op::Mul, vec![constant(3.0), input(0)])]),
                        constant(0.5),
                    ],
                ),
                exp_x,
                exp_y,
                vec![],
            ),
            (
                "rational",
                node(
                    Op::Add,
                    vec![
                        node(
                            Op::Div,
                            vec![
                                constant(1.0),
                                node(Op::Sub, vec![input(0), constant(0.0)]),
                            ],
                        ),
                        constant(0.0),
                    ],
                ),
                rat_x,
                rat_y,
                vec![],
            ),
            (
                "damped_sine",
                node(
                    Op::Add,
                    vec![
                        node(
                            Op::Mul,
                            vec![
                                constant(1.0),
                                node(Op::Sin, vec![node(Op::Mul, vec![
                                    constant(1.0),
                                    input(0),
                                ])]),
                            ],
                        ),
                        constant(0.0),
                    ],
                ),
                sin_x,
                sin_y,
                vec![],
            ),
            (
                "weighted_linear",
                node(
                    Op::Add,
                    vec![
                        node(Op::Mul, vec![constant(0.0), input(0)]),
                        constant(0.0),
                    ],
                ),
                lin_x,
                lin_y,
                weighted_w,
            ),
        ];

        let expected: Vec<(Vec<u64>, u64)> = vec![
            (vec![0x3ffff3cde812a095, 0x3fefffffffffffff], 0x3fa9c6058c8f6e1a),
            (
                vec![0x3fe000441da12855, 0xc000000000000000, 0x3ff000b65a9771ca],
                0x3f78fdaf8bfef98f,
            ),
            (vec![0x3ff8004d303015c9, 0xbf097785fa307cfa], 0x3ef4074508c02711),
            (
                vec![0x3ffffffffffffffe, 0x3fc999999999999d, 0x3fe0000000000001],
                0x39b8400000000000,
            ),
            (
                vec![0x4004000000000000, 0x3fe6666666666666, 0x3fd3333333333333],
                0x0000000000000000,
            ),
            // #117: the weighted normal equations now scale both Jacobian and
            // residual by sqrt(w), so this is a genuinely weighted solve.
            (vec![0x3ffff2ce37c38d91, 0x3feff88cc309f8c7], 0x3fab8577d7aab41d),
        ];
        let mut got = Vec::new();
        for (name, mut tree, x, y, w) in cases {
            let sse = fit_weighted(&mut tree, &x, &y, &w, 8);
            let c: Vec<u64> = fitted_constants(&tree).iter().map(|v| v.to_bits()).collect();
            println!("CASE {name} consts={c:x?} sse={:016x}", sse.to_bits());
            got.push((c, sse.to_bits()));
        }
        assert_eq!(got, expected, "constants/SSE changed");
    }

    /// #135: `--fit-iters 0` / `--no-fit` must leave the constants exactly as
    /// generated and perform no LM or polish step. The step counter is bumped
    /// by every trial, so zero proves `gn_trial`/`gn_step` were never reached.
    #[test]
    fn zero_iters_does_not_fit_or_take_a_step() {
        FIT_STEPS.with(|n| n.set(0));
        let x: Vec<Vec<f64>> = (0..21).map(|i| vec![i as f64 / 5.0]).collect();
        let y: Vec<f64> = x.iter().map(|r| 2.0 * r[0] + 1.0).collect();
        let mut tree = node(Op::Mul, vec![constant(3.0), input(0)]);
        let before = fitted_constants(&tree);
        let initial_sse = flat_sse(&tree, &x, &y);

        let sse = fit_weighted(&mut tree, &x, &y, &[], 0);

        assert_eq!(fitted_constants(&tree), before, "constants must not move");
        assert_eq!(sse.to_bits(), initial_sse.to_bits(), "SSE must be the generated one");
        assert_eq!(FIT_STEPS.with(|n| n.get()), 0, "no LM/polish step may run");

        // The same tree with the default budget must change the constants and
        // take steps; otherwise the counter assertion above would be vacuous.
        let fitted = fit_weighted(&mut tree, &x, &y, &[], 8);
        assert!(FIT_STEPS.with(|n| n.get()) > 0, "positive iters must take steps");
        assert_ne!(fitted_constants(&tree), before, "positive iters must fit");
        assert!(fitted < initial_sse, "positive iters must improve the SSE");
    }

    /// #135: zero iterations is a true no-op for *every* metric, including the
    /// IRLS/logistic paths that previously forced `iters.max(1)`, and for the
    /// closed-form linear arm that previously ran before the zero check.
    #[test]
    fn zero_iters_is_a_no_op_for_every_metric() {
        let x: Vec<Vec<f64>> = (0..41).map(|i| vec![-2.0 + 4.0 * i as f64 / 40.0]).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|r| 1.7 * r[0] * r[0] - 0.4 * r[0] + 0.8)
            .collect();
        let metrics = [
            Metric::Squared,
            Metric::Absolute,
            Metric::LogSquashed,
            Metric::Auc,
            Metric::LogLoss,
            Metric::Hinge,
            Metric::Correlation,
            Metric::CorrelationSigned,
            Metric::RankCorrelation,
            Metric::RankCorrelationSigned,
            Metric::Signed,
            Metric::Median,
            Metric::Maximum,
            Metric::Interquartile,
            Metric::Slope,
            Metric::Aic,
            Metric::Aicc,
            Metric::Bic,
        ];
        for metric in metrics {
            let mut tree = node(
                Op::Add,
                vec![
                    node(Op::Mul, vec![constant(3.0), input(0)]),
                    constant(0.5),
                ],
            );
            let before = fitted_constants(&tree);
            FIT_STEPS.with(|n| n.set(0));
            let score = fit_weighted_metric(&mut tree, &x, &y, &[], 0, metric);
            assert_eq!(
                fitted_constants(&tree),
                before,
                "{}: constants must stay as generated",
                metric.name()
            );
            assert!(
                score.is_finite(),
                "{}: the generated tree must still be scored, got {score}",
                metric.name()
            );
            assert_eq!(
                FIT_STEPS.with(|n| n.get()),
                0,
                "{}: no LM/polish step may run",
                metric.name()
            );

            // Positive iterations must still take steps, so the counter
            // assertion above cannot pass vacuously.
            FIT_STEPS.with(|n| n.set(0));
            fit_weighted_metric(&mut tree, &x, &y, &[], 8, metric);
            assert!(
                FIT_STEPS.with(|n| n.get()) > 0,
                "{}: positive iterations must take steps",
                metric.name()
            );
        }
    }

    /// #135: `auto`/`linear` must not take the closed-form least-squares arm
    /// when the budget is zero; on an exactly affine tree that arm would move
    /// the constants even though `--no-fit` was requested.
    #[test]
    fn zero_iters_skips_the_linear_arm_for_auto_and_linear() {
        let x: Vec<Vec<f64>> = (0..41).map(|i| vec![-2.0 + 4.0 * i as f64 / 40.0]).collect();
        let y: Vec<f64> = x.iter().map(|r| 3.0 * r[0] + 2.0).collect();
        for strategy in [FitStrategy::Auto, FitStrategy::Linear] {
            let mut tree = node(
                Op::Add,
                vec![
                    node(Op::Mul, vec![constant(1.0), input(0)]),
                    constant(0.0),
                ],
            );
            let before = fitted_constants(&tree);
            let initial_sse = flat_sse(&tree, &x, &y);
            FIT_STEPS.with(|n| n.set(0));
            let sse = fit_weighted_strategy(&mut tree, &x, &y, &[], 0, strategy);
            assert_eq!(
                fitted_constants(&tree),
                before,
                "{strategy:?}: constants must stay as generated"
            );
            assert_eq!(
                sse.to_bits(),
                initial_sse.to_bits(),
                "{strategy:?}: SSE must be the generated one"
            );
            assert_eq!(
                FIT_STEPS.with(|n| n.get()),
                0,
                "{strategy:?}: no least-squares or LM step may run"
            );
        }
    }

    /// #116: `a*x + b` is affine in both constants and the closed-form arm
    /// recovers the generating law to machine precision in one solve.
    #[test]
    fn linear_arm_recovers_an_exact_affine_law() {
        let x: Vec<Vec<f64>> = (0..64).map(|i| vec![-2.0 + 4.0 * i as f64 / 63.0]).collect();
        let y: Vec<f64> = x.iter().map(|r| 3.0 * r[0] + 2.0).collect();
        let mut tree = node(
            Op::Add,
            vec![node(Op::Mul, vec![constant(1.0), input(0)]), constant(0.0)],
        );
        assert!(affine_in_constants(&flatten(&tree)));

        let sse = fit_weighted_strategy(&mut tree, &x, &y, &[], 8, FitStrategy::Linear);
        let c = fitted_constants(&tree);
        assert!(sse < 1e-24, "an exact affine law should fit to rounding: {sse}");
        assert!((c[0] - 3.0).abs() < 1e-12, "slope {c:?}");
        assert!((c[1] - 2.0).abs() < 1e-12, "intercept {c:?}");
    }

    /// #116: on affine trees the closed-form objective is never worse than the
    /// exact LM objective, and the constants agree to a pre-registered 1e-8
    /// relative tolerance. The tolerance is deliberately loose for LM: its
    /// undamped polish stops at a relative SSE reduction rather than solving
    /// the linear system directly.
    #[test]
    fn linear_arm_agrees_with_exact_lm_on_affine_trees() {
        let x: Vec<Vec<f64>> = (0..101)
            .map(|i| {
                let t = -2.0 + 4.0 * i as f64 / 100.0;
                vec![t, (3.0 * t).sin()]
            })
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|r| 0.7 * r[0] * r[0] - 1.3 * r[1] + 2.5 + 0.01 * (7.0 * r[0]).cos())
            .collect();
        let build = || {
            node(
                Op::Add,
                vec![
                    node(
                        Op::Add,
                        vec![
                            node(
                                Op::Mul,
                                vec![constant(0.3), node(Op::Square, vec![input(0)])],
                            ),
                            node(Op::Mul, vec![constant(0.4), input(1)]),
                        ],
                    ),
                    constant(0.5),
                ],
            )
        };

        let mut lm = build();
        let lm_sse = fit_weighted(&mut lm, &x, &y, &[], 40);
        let mut qr = build();
        let qr_sse = fit_weighted_strategy(&mut qr, &x, &y, &[], 40, FitStrategy::Auto);
        assert!(
            qr_sse <= lm_sse * (1.0 + 1e-12),
            "QR {qr_sse} must not be worse than LM {lm_sse}"
        );
        let (a, b) = (fitted_constants(&lm), fitted_constants(&qr));
        for (i, (&u, &v)) in a.iter().zip(&b).enumerate() {
            let rel = (u - v).abs() / (1.0 + u.abs());
            assert!(rel <= 1e-8, "constant {i}: LM {u} vs QR {v} (relative {rel:e})");
        }
    }

    /// #116: a weighted affine fit ignores zero-weight rows exactly as the
    /// exact path does, and matches the closed-form weighted solution.
    #[test]
    fn linear_arm_is_weighted_least_squares() {
        let x: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64]).collect();
        let y: Vec<f64> = (0..20).map(|i| 2.0 * i as f64 + 1.0).collect();
        // Row 19 is a gross outlier with weight zero.
        let mut y = y;
        y[19] = 1.0e6;
        let mut w = vec![1.0; 20];
        w[19] = 0.0;
        // Row 0 and row 1 get larger weights, so the solution shifts slightly.
        w[0] = 4.0;
        w[1] = 9.0;
        let mut tree = node(
            Op::Add,
            vec![node(Op::Mul, vec![constant(1.0), input(0)]), constant(0.0)],
        );
        let sse = fit_weighted_strategy(&mut tree, &x, &y, &w, 8, FitStrategy::Linear);
        assert!(sse.is_finite());
        // Compute the same normal equations directly for the two-parameter model.
        let (mut sw, mut swx, mut swxx, mut swy, mut swxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..20 {
            let (xi, yi, wi) = (x[i][0], y[i], w[i]);
            sw += wi;
            swx += wi * xi;
            swxx += wi * xi * xi;
            swy += wi * yi;
            swxy += wi * xi * yi;
        }
        let det = sw * swxx - swx * swx;
        let b = (sw * swxy - swx * swy) / det;
        let a = (swy - b * swx) / sw;
        let c = fitted_constants(&tree);
        assert!((c[0] - b).abs() <= 1e-10 * (1.0 + b.abs()), "slope {} vs {b}", c[0]);
        assert!((c[1] - a).abs() <= 1e-10 * (1.0 + a.abs()), "intercept {} vs {a}", c[1]);
    }

    /// #116: nonlinear, bilinear and otherwise non-affine trees are not
    /// classified as affine and take the exact LM path unchanged, bit for bit.
    #[test]
    fn non_affine_trees_fall_back_to_exact_lm_bit_for_bit() {
        let x: Vec<Vec<f64>> = (0..41).map(|i| vec![-2.0 + 0.1 * i as f64]).collect();
        let y: Vec<f64> = x.iter().map(|r| 1.7 * (0.9 * r[0]).sin() + 0.4).collect();
        let cases = [
            // a*sin(b*x) + c: b is nonlinear.
            node(
                Op::Add,
                vec![
                    node(
                        Op::Mul,
                        vec![constant(0.5), node(Op::Sin, vec![node(Op::Mul, vec![constant(0.5), input(0)])])],
                    ),
                    constant(0.0),
                ],
            ),
            // a*(b + x): bilinear in a and b.
            node(
                Op::Mul,
                vec![constant(1.0), node(Op::Add, vec![constant(1.0), input(0)])],
            ),
            // exp(a*x): nonlinear in a.
            node(Op::Exp, vec![node(Op::Mul, vec![constant(0.5), input(0)])]),
        ];
        for (i, tree) in cases.iter().enumerate() {
            assert!(!affine_in_constants(&flatten(tree)), "case {i} must not be affine");
            let mut lm = tree.clone();
            let mut qr = tree.clone();
            let a = fit_weighted(&mut lm, &x, &y, &[], 8);
            let b = fit_weighted_strategy(&mut qr, &x, &y, &[], 8, FitStrategy::Linear);
            assert_eq!(a.to_bits(), b.to_bits(), "case {i}: SSE changed");
            let ca: Vec<u64> = fitted_constants(&lm).iter().map(|v| v.to_bits()).collect();
            let cb: Vec<u64> = fitted_constants(&qr).iter().map(|v| v.to_bits()).collect();
            assert_eq!(ca, cb, "case {i}: constants changed");
        }
    }

    /// #116: a rank-deficient affine system (two indistinguishable constants)
    /// cannot be solved by the linear arm; it falls back to exact LM without
    /// touching the tree, and the result is bit-identical.
    /// #116: every strategy has a stable CLI/schema/checkpoint spelling and
    /// `cpu` remains an alias for the historical arm.
    #[test]
    fn strategy_names_round_trip() {
        for (name, strategy) in [
            ("exact", FitStrategy::Exact),
            ("cpu", FitStrategy::Exact),
            ("auto", FitStrategy::Auto),
            ("linear", FitStrategy::Linear),
            ("varpro", FitStrategy::VarPro),
            ("stream", FitStrategy::Stream),
            ("gpu", FitStrategy::Gpu),
        ] {
            assert_eq!(FitStrategy::parse(name), Some(strategy), "{name}");
        }
        for s in [
            FitStrategy::Exact,
            FitStrategy::Auto,
            FitStrategy::Linear,
            FitStrategy::VarPro,
            FitStrategy::Stream,
            FitStrategy::Gpu,
        ] {
            assert_eq!(FitStrategy::parse(s.name()), Some(s));
        }
        assert!(FitStrategy::parse("convex").is_none());
        assert!(FitStrategy::Gpu.defers_to_gpu());
        assert!(!FitStrategy::Auto.defers_to_gpu());
    }

    /// The correlation family maps to its own device objective, is accepted
    /// for an explicit GPU request, and routes affine trees to the closed form.
    #[test]
    fn the_correlation_family_has_a_device_fit_objective() {
        assert_eq!(fit_loss(Metric::Correlation), Some(DeviceLoss::Correlation));
        assert_eq!(
            fit_loss(Metric::CorrelationSigned),
            Some(DeviceLoss::CorrelationSigned)
        );
        assert!(gpu_fit_metric_error(Metric::Correlation).is_none());
        assert!(gpu_fit_metric_error(Metric::CorrelationSigned).is_none());
        assert!(fit_only_loss(Metric::Correlation).is_none());
        assert!(fit_only_loss(Metric::CorrelationSigned).is_none());
        let affine = node(
            Op::Add,
            vec![node(Op::Mul, vec![constant(1.0), input(0)]), constant(0.0)],
        );
        assert!(is_affine_correlation_tree(&affine));
        let shaped = node(
            Op::Add,
            vec![
                node(Op::Mul, vec![constant(1.0), node(Op::Sin, vec![node(Op::Mul, vec![constant(1.0), input(0)])])]),
                constant(0.0),
            ],
        );
        assert!(!is_affine_correlation_tree(&shaped));
    }

    /// #223 + #229 + #230 + #226 + #222 + #227 + #232: an explicit GPU request
    /// is refused for every metric without a device fit objective, and the
    /// refusal says why and what to use instead. `squared`/`aic`/`aicc`/`bic`
    /// fit by least squares, `log_squashed` by weighted IRLS (#229), `absolute`
    /// by L1 IRLS (#222), the rank family by the exact integer polish (#230),
    /// `median`/`interquartile` by the exact order-statistic polish
    /// (#226/#232) and `maximum` by the exact maximum-error polish (#227), so
    /// every metric with a device fit objective is accepted.
    #[test]
    fn explicit_gpu_names_the_gpu_lm_and_a_way_out_for_other_metrics() {
        for m in Metric::all() {
            let why = gpu_fit_metric_error(*m);
            if fit_loss(*m).is_some()
                || rank_fit_only(*m).is_some()
                || order_stat_fit_only(*m)
                || maximum_fit_only(*m)
            {
                assert!(why.is_none(), "{} must stay accepted", m.name());
                continue;
            }
            let why = why.unwrap_or_else(|| panic!("{} must be refused", m.name()));
            assert!(
                why.contains("minimises squared error, log-squashed loss, mean"),
                "the refusal must name the device objectives: {why}"
            );
            assert!(
                why.contains(&format!("--metric {}", m.name())),
                "the refusal must name the metric: {why}"
            );
            assert!(
                why.contains("--metric squared"),
                "the refusal must point at --metric squared: {why}"
            );
            assert!(
                why.contains("--metric log_squashed"),
                "the refusal must point at the robust arm: {why}"
            );
            assert!(
                why.contains("--metric absolute"),
                "the refusal must point at the L1 arm: {why}"
            );
            for strategy in ["exact", "auto", "linear", "varpro", "stream"] {
                assert!(
                    why.contains(strategy),
                    "the refusal must offer the CPU strategy {strategy}: {why}"
                );
            }
        }
        // The robust arm is native since #229 and the rank arm fits since
        // #230: neither may be refused.
        assert!(gpu_fit_metric_error(Metric::LogSquashed).is_none());
        assert!(gpu_fit_metric_error(Metric::Squared).is_none());
        assert!(gpu_fit_metric_error(Metric::RankCorrelation).is_none());
        assert!(gpu_fit_metric_error(Metric::RankCorrelationSigned).is_none());
        assert!(gpu_fit_metric_error(Metric::Absolute).is_none());
        assert_eq!(rank_fit_only(Metric::RankCorrelation), Some(false));
        assert_eq!(rank_fit_only(Metric::RankCorrelationSigned), Some(true));
        assert_eq!(rank_fit_only(Metric::Squared), None);
        // #226: `median` has an exact device polish (fit-only), so an explicit
        // `--fit-strategy gpu` is no longer a usage error for it.
        assert!(gpu_fit_metric_error(Metric::Median).is_none());
        assert!(median_fit_only(Metric::Median));
        assert!(!median_fit_only(Metric::Absolute));
        assert!(!median_fit_only(Metric::RankCorrelation));
        // #232: `interquartile` is the same polish on the middle-50 % window
        // mean, so it is accepted and labelled as its own arm.
        assert!(gpu_fit_metric_error(Metric::Interquartile).is_none());
        assert!(interquartile_fit_only(Metric::Interquartile));
        assert!(!interquartile_fit_only(Metric::Median));
        assert!(order_stat_fit_only(Metric::Median));
        assert!(order_stat_fit_only(Metric::Interquartile));
        assert!(!order_stat_fit_only(Metric::Maximum));
        assert!(!order_stat_fit_only(Metric::Slope));
        assert!(!order_stat_fit_only(Metric::Absolute));
        // #227: `maximum` has an exact device polish (fit-only) as well.
        assert!(gpu_fit_metric_error(Metric::Maximum).is_none());
        assert!(maximum_fit_only(Metric::Maximum));
        assert!(!maximum_fit_only(Metric::Median));
        assert!(!maximum_fit_only(Metric::Absolute));
        assert!(!maximum_fit_only(Metric::Squared));
    }

    /// The #227 benchmark data: a smooth signal, duplicate targets and a gross
    /// outlier, so the squared start and the minimax optimum differ.
    fn maximum_bench_data(n: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / (n - 1) as f64 * 6.0 - 3.0;
            let s = ((i as u32).wrapping_mul(2_654_435_761) ^ 21) as f64 / u32::MAX as f64;
            x.push(vec![t, s * 2.0 - 1.0]);
            let mut v = 1.7 * t.sin() + 0.4 * t + 0.3 * s - 0.2;
            if i % 7 == 3 {
                v = 0.0;
            }
            if i % 151 == 5 {
                v += 9.0;
            }
            y.push(v);
        }
        (x, y)
    }

    /// Score evaluations the CPU maximum polish makes for `candidates` affine
    /// trees `a·x0 + b`, each pre-fitted by the squared fit, with `iters`
    /// sweeps. This is the work `fit_weighted_metric` does after its squared
    /// start, counted instead of timed.
    fn maximum_polish_score_calls(n: usize, candidates: usize, iters: usize) -> usize {
        let (x, y) = maximum_bench_data(n);
        let calls = std::cell::Cell::new(0usize);
        for k in 0..candidates {
            let a = 0.2 + 0.15 * k as f64;
            let mut t = node(
                Op::Add,
                vec![node(Op::Mul, vec![constant(a), input(0)]), constant(0.1 * k as f64)],
            );
            fit_weighted(&mut t, &x, &y, &[], 8);
            let cols = FitCols::gather(&t, &x);
            let score_of = |tree: &Node| {
                calls.set(calls.get() + 1);
                metric_score_cols(tree, &x, &cols, &y, &[], Metric::Maximum)
            };
            let mut trial = t.clone();
            fit_weighted(&mut trial, &x, &y, &[], iters);
            coordinate_polish_by(&mut trial, iters.max(1).min(12), &score_of);
        }
        calls.get()
    }

    /// The model charges `CPU_PROBE_FRACTION` of the full ladder. The count is
    /// work, not time, so it is the same on every run.
    #[test]
    fn the_cpu_maximum_polish_makes_the_counted_share_of_the_full_ladder() {
        let candidates = 24;
        let iters = 8;
        let calls = maximum_polish_score_calls(5_000, candidates, iters);
        // One score call per candidate is the start score, not a probe.
        let probes = (calls - candidates) as f64;
        let full = (candidates * iters * 2 * 6) as f64;
        let share = probes / full;
        assert!(
            (share - MAXIMUM_CPU_PROBE_FRACTION).abs() < 0.05,
            "polish made {probes} of {full} ladder probes ({share:.3}), the model charges {MAXIMUM_CPU_PROBE_FRACTION}"
        );
        for iters in [1usize, 2, 4] {
            let calls = maximum_polish_score_calls(5_000, candidates, iters);
            assert!(calls <= candidates * (1 + iters * 2 * 6), "iters {iters}: {calls}");
        }
    }

    #[test]
    #[ignore = "timing measurement of the CPU maximum polish"]
    fn measure_the_cpu_maximum_polish_row_cost() {
        for n in [1_000usize, 5_000, 20_000] {
            let (x, y) = maximum_bench_data(n);
            let calls = maximum_polish_score_calls(n, 24, 8);
            let mut reps = Vec::new();
            for _ in 0..5 {
                let mut trees: Vec<Node> = (0..24)
                    .map(|k| {
                        let a = 0.2 + 0.15 * k as f64;
                        let mut t = node(
                            Op::Add,
                            vec![node(Op::Mul, vec![constant(a), input(0)]), constant(0.1 * k as f64)],
                        );
                        fit_weighted(&mut t, &x, &y, &[], 8);
                        t
                    })
                    .collect();
                let start = std::time::Instant::now();
                for t in trees.iter_mut() {
                    fit_weighted_metric(t, &x, &y, &[], 8, Metric::Maximum);
                }
                reps.push(start.elapsed().as_secs_f64());
            }
            reps.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = reps[reps.len() / 2];
            eprintln!(
                "n={n}: 24 candidates {:.3} ms, {calls} score calls, {:.3e} s per call per row",
                median * 1e3,
                median / (calls as f64 * n as f64)
            );
        }
    }
    /// #227/#733: the maximum cost model, as a decision. Below the row floor the
    /// CPU polish stays. Above it the device wins once `n` passes a crossover
    /// that falls with the constant count (about 3 300 rows for one constant),
    /// and the model is monotone in `n` and in `p`.
    #[test]
    fn the_maximum_cost_model_prefers_the_device_only_above_its_crossover() {
        assert!(!maximum_gpu_fit_worthwhile(MAXIMUM_GPU_MIN_ROWS - 1, 4, 8));
        assert!(!maximum_gpu_fit_worthwhile(1_000, 1, 8), "one constant at 1 000 rows");
        assert!(maximum_gpu_fit_worthwhile(4_096, 1, 8), "one constant at 4 096 rows");
        assert!(maximum_gpu_fit_worthwhile(MAXIMUM_GPU_MIN_ROWS, 20, 8), "20 constants at the floor");
        for p in 1..=20 {
            assert!(
                maximum_gpu_fit_worthwhile(4_096, p, 8),
                "p={p} must be admitted at 4 096 rows"
            );
            assert!(
                maximum_gpu_fit_worthwhile(154_000, p, 8),
                "p={p} must be admitted at 154k rows"
            );
        }
        let small = maximum_fit_cost(5_000, 4, 8);
        let large = maximum_fit_cost(154_000, 4, 8);
        assert!(large.speedup() > small.speedup());
        assert!(large.speedup() > 1.0, "the model must show a speed-up at 154k");
        assert!(maximum_fit_cost(MAXIMUM_GPU_MIN_ROWS, 1, 8).cpu_s > 0.0);
        assert!(!maximum_fit_cost(MAXIMUM_GPU_MIN_ROWS, 1, 8).prefers_gpu());
        // More constants make the device relatively better, because every
        // coordinate of a candidate rides in the same batched call.
        for n in [MAXIMUM_GPU_MIN_ROWS, 5_000, 154_000] {
            let mut last = 0.0;
            for p in 1..=20 {
                let s = maximum_fit_cost(n, p, 8).speedup();
                assert!(s > last, "n={n}: the speed-up must grow with p ({s} vs {last})");
                last = s;
            }
        }
        // `--no-fit`/one iteration still has a well-defined model, and the
        // device never wins on zero information.
        assert!(maximum_fit_cost(0, 1, 8).cpu_s > 0.0);
    }

    /// #226: the measured cost model, as a decision. Below the row floor the
    /// CPU polish stays; above it the device wins for every constant count the
    /// kernel accepts, and the model is monotone in `n` and in `p`.
    #[test]
    fn the_median_cost_model_prefers_the_device_only_above_its_row_floor() {
        assert!(!median_gpu_fit_worthwhile(MEDIAN_GPU_MIN_ROWS - 1, 4, 8));
        for p in 1..=20 {
            assert!(
                median_gpu_fit_worthwhile(MEDIAN_GPU_MIN_ROWS, p, 8),
                "p={p} must be admitted at the floor"
            );
            assert!(
                median_gpu_fit_worthwhile(154_000, p, 8),
                "p={p} must be admitted at 154k rows"
            );
            assert!(
                median_fit_cost(154_000, p, 8).speedup() > 1.0,
                "p={p}: the model must show a speed-up at 154k rows"
            );
        }
        // Monotone in the sample size for a fixed shape.
        let small = median_fit_cost(5_000, 4, 8);
        let large = median_fit_cost(154_000, 4, 8);
        assert!(large.speedup() > small.speedup());
        // At 4k rows and p=4 the modelled device tail must still beat the CPU,
        // which is what makes the floor the *smallest* admitted count.
        let floor = median_fit_cost(MEDIAN_GPU_MIN_ROWS, 4, 8);
        assert!(floor.prefers_gpu(), "floor cost {floor:?}");
        let below = median_fit_cost(MEDIAN_GPU_MIN_ROWS - 1, 4, 8);
        assert!(!median_gpu_fit_worthwhile(MEDIAN_GPU_MIN_ROWS - 1, 4, 8));
        assert!(below.cpu_s > 0.0 && below.gpu_s > 0.0);
    }

    /// #232: the interquartile cost model is a decision, not a guess. Below the
    /// measured row floor the exact CPU arm stays; at and above it the device
    /// wins for every constant count the kernel accepts, the model is monotone
    /// in `n` and in `p`, and its CPU side is the median arm's per-trial cost
    /// (predict + sort) by construction.
    #[test]
    fn the_interquartile_cost_model_prefers_the_device_only_above_its_row_floor() {
        assert!(!interquartile_gpu_fit_worthwhile(
            INTERQUARTILE_GPU_MIN_ROWS - 1,
            4,
            8
        ));
        for p in 1..=20 {
            assert!(
                interquartile_gpu_fit_worthwhile(INTERQUARTILE_GPU_MIN_ROWS, p, 8),
                "p={p} must be admitted at the floor"
            );
            assert!(
                interquartile_gpu_fit_worthwhile(154_000, p, 8),
                "p={p} must be admitted at 154k rows"
            );
            assert!(
                interquartile_fit_cost(154_000, p, 8).speedup() > 1.0,
                "p={p}: the model must show a speed-up at 154k rows"
            );
        }
        // Monotone in the sample size and in the constant count.
        let small = interquartile_fit_cost(5_000, 4, 8);
        let large = interquartile_fit_cost(154_000, 4, 8);
        assert!(large.speedup() > small.speedup());
        assert!(
            interquartile_fit_cost(154_000, 8, 8).speedup()
                > interquartile_fit_cost(154_000, 1, 8).speedup()
        );
        // The floor itself is admitted and the row below it is not.
        let floor = interquartile_fit_cost(INTERQUARTILE_GPU_MIN_ROWS, 4, 8);
        assert!(floor.prefers_gpu(), "floor cost {floor:?}");
        assert!(floor.cpu_s > 0.0 && floor.gpu_s > 0.0);
        // The CPU side is the median arm's per-trial cost: the two metrics sort
        // the same residual multiset.
        let iqr = interquartile_fit_cost(154_000, 4, 8);
        let med = median_fit_cost(154_000, 4, 8);
        assert_eq!(iqr.cpu_s.to_bits(), med.cpu_s.to_bits());
        // Label and device code are distinct, so the C entry point cannot mix
        // the two statistics up.
        assert_eq!(OrderStat::for_metric(Metric::Interquartile), Some(OrderStat::Interquartile));
        assert_eq!(OrderStat::for_metric(Metric::Median), Some(OrderStat::Median));
        assert_eq!(OrderStat::for_metric(Metric::Absolute), None);
        assert_ne!(
            OrderStat::Interquartile.device_code(),
            OrderStat::Median.device_code()
        );
        assert_eq!(OrderStat::Interquartile.label(), "interquartile");
    }

    #[test]
    fn rank_deficient_affine_tree_falls_back_to_exact_lm() {
        let x: Vec<Vec<f64>> = (0..9).map(|i| vec![i as f64]).collect();
        let y = vec![3.0, 2.8, 3.1, 2.9, 3.2, 3.0, 3.1, 2.95, 3.05];
        let tree = node(Op::Add, vec![constant(2.0), constant(1.0)]);
        let mut lm = tree.clone();
        let mut linear = tree.clone();
        let a = fit_weighted(&mut lm, &x, &y, &[], 8);
        let b = fit_weighted_strategy(&mut linear, &x, &y, &[], 8, FitStrategy::Linear);
        assert_eq!(a.to_bits(), b.to_bits());
        let ca: Vec<u64> = fitted_constants(&lm).iter().map(|v| v.to_bits()).collect();
        let cb: Vec<u64> = fitted_constants(&linear).iter().map(|v| v.to_bits()).collect();
        assert_eq!(ca, cb);
    }

    // ---- #257: structural identification and robust errors ----

    fn wiggle(i: usize, salt: f64) -> f64 {
        ((i as f64 + 1.0) * 12.9898 + salt).sin() * 0.5
    }

    fn spread_rows(n: usize, cols: usize) -> Vec<Vec<f64>> {
        (0..n)
            .map(|i| (0..cols).map(|c| (i as f64) * 0.1 + wiggle(i, c as f64 * 3.0) + c as f64).collect())
            .collect()
    }

    #[test]
    fn exact_alias_of_two_offsets_is_rank_deficient() {
        // c0 + c1*(c2 + x): c0 and c1*c2 trade off exactly.
        let x = spread_rows(40, 1);
        let y: Vec<f64> = x.iter().enumerate().map(|(i, r)| 0.3 + 2.0 * (0.5 + r[0]) + 0.05 * wiggle(i, 1.0)).collect();
        let tree = node(
            Op::Add,
            vec![constant(0.3), node(Op::Mul, vec![constant(2.0), node(Op::Add, vec![constant(0.5), input(0)])])],
        );
        let e = constant_errors(&tree, &x, &y).expect("errors");
        assert_eq!(e.rank, 2);
        assert_eq!(e.involved, vec![0, 2]);
        assert!(e.std_errors[0].is_infinite() && e.std_errors[2].is_infinite());
        assert!(e.std_errors[1].is_finite());
        assert!(e.ill_conditioned);
        assert!(!e.identified());
    }

    #[test]
    fn rank_six_shape_is_flagged() {
        // c0 + c1/(c2 + exp(x1)) + c3*(c4 - x2): c0 and c4 alias.
        let x = spread_rows(60, 2);
        let tree = node(
            Op::Add,
            vec![
                node(
                    Op::Add,
                    vec![
                        constant(0.2),
                        node(Op::Div, vec![constant(1.5), node(Op::Add, vec![constant(2.0), node(Op::Exp, vec![input(0)])])]),
                    ],
                ),
                node(Op::Mul, vec![constant(0.7), node(Op::Sub, vec![constant(0.4), input(1)])]),
            ],
        );
        let y: Vec<f64> = x.iter().enumerate().map(|(i, r)| 0.1 * r[1] + 0.02 * wiggle(i, 2.0)).collect();
        let e = constant_errors(&tree, &x, &y).expect("errors");
        assert_eq!(e.rank, 4, "{e:?}");
        assert_eq!(e.involved, vec![0, 4]);
        assert!(e.ill_conditioned);
        assert!(e.std_errors[0].is_infinite() && e.std_errors[4].is_infinite());
    }

    #[test]
    fn printed_r6_law_with_its_five_constants_involves_the_bias_and_the_offset() {
        // The 10 h run's rank-6 law in the search's normalised inputs:
        // c0 + c1/(c2 + exp(z_vol96)) + c3*(c4 - z_macd_hist), with
        // df/dc0 = 1 and df/dc4 = c3. c0 and c4 only enter as c0 + c3*c4.
        let x = spread_rows(60, 2);
        let tree = node(
            Op::Add,
            vec![
                node(
                    Op::Add,
                    vec![
                        constant(-0.0252),
                        node(
                            Op::Div,
                            vec![constant(-0.0261), node(Op::Add, vec![constant(-0.2172), node(Op::Exp, vec![input(0)])])],
                        ),
                    ],
                ),
                node(Op::Mul, vec![constant(0.0074), node(Op::Sub, vec![constant(-0.0108), input(1)])]),
            ],
        );
        let y: Vec<f64> = x.iter().enumerate().map(|(i, r)| -0.0827 + 0.01 * r[0] + 0.02 * wiggle(i, 2.0)).collect();
        let e = constant_errors(&tree, &x, &y).expect("errors");
        assert_eq!(e.rank, 4, "{e:?}");
        assert_eq!(e.involved, vec![0, 4]);
        assert!(e.ill_conditioned && !e.identified());
        assert!(e.std_errors[0].is_infinite() && e.std_errors[4].is_infinite());
        assert!(e.std_errors[1].is_finite() && e.std_errors[2].is_finite() && e.std_errors[3].is_finite());
    }

    #[test]
    fn near_collinear_but_identified_reports_condition_index() {
        let rho: f64 = 1.0 - 1e-6;
        let s = (1.0 - rho * rho).sqrt();
        let x = vec![vec![1.0, rho], vec![0.0, s], vec![0.0, 0.0]];
        let y = vec![1.0, 2.0, 3.0];
        let tree = node(
            Op::Add,
            vec![node(Op::Mul, vec![constant(1.0), input(0)]), node(Op::Mul, vec![constant(1.0), input(1)])],
        );
        let e = constant_errors(&tree, &x, &y).expect("errors");
        assert!(e.identified() && e.involved.is_empty());
        let dot: f64 = x.iter().map(|r| r[0] * r[1]).sum();
        let n0: f64 = x.iter().map(|r| r[0] * r[0]).sum();
        let n1: f64 = x.iter().map(|r| r[1] * r[1]).sum();
        let r = dot / (n0 * n1).sqrt();
        let want = ((1.0 + r) / (1.0 - r)).sqrt();
        assert!(((e.condition_index - want) / want).abs() < 1e-9, "{} {}", e.condition_index, want);
        assert!((e.condition_index - 1414.2132).abs() < 1e-3, "{}", e.condition_index);
    }

    #[test]
    fn jacobi_eigen_matches_closed_form_2x2_and_is_deterministic() {
        let a = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
        let (vals, vecs) = jacobi_eigen_sym(&a);
        assert!((vals[0] - 3.0).abs() < 1e-14 && (vals[1] - 1.0).abs() < 1e-14);
        let norm: f64 = vecs[0][0] * vecs[0][0] + vecs[1][0] * vecs[1][0];
        assert!((norm - 1.0).abs() < 1e-14);
        let b = vec![vec![4.0, 1.0, 0.5], vec![1.0, 3.0, 0.2], vec![0.5, 0.2, 1.0]];
        let (v1, e1) = jacobi_eigen_sym(&b);
        let (v2, e2) = jacobi_eigen_sym(&b);
        for (p, q) in v1.iter().zip(&v2) {
            assert_eq!(p.to_bits(), q.to_bits());
        }
        for (r1, r2) in e1.iter().zip(&e2) {
            for (p, q) in r1.iter().zip(r2) {
                assert_eq!(p.to_bits(), q.to_bits());
            }
        }
        let trace: f64 = v1.iter().sum();
        assert!((trace - 8.0).abs() < 1e-13);
    }

    #[test]
    fn full_rank_std_errors_are_bit_identical() {
        // Reference: the Gauss-Jordan route the function has always used.
        let x = rows(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let noise = [0.01, -0.015, 0.008, -0.012, 0.02, -0.005, 0.006, -0.02, 0.011, -0.003];
        let y: Vec<f64> = x.iter().zip(noise).map(|(r, e)| 2.0 * r[0] + 1.0 + e).collect();
        let (a, b) = (1.9, 1.1);
        let tree = node(Op::Add, vec![node(Op::Mul, vec![constant(a), input(0)]), constant(b)]);
        let e = constant_errors(&tree, &x, &y).expect("errors");
        let mut jtj = vec![vec![0.0; 2]; 2];
        let mut rss = 0.0;
        for (r, t) in x.iter().zip(&y) {
            let g = [r[0], 1.0];
            for i in 0..2 {
                for j in 0..=i {
                    jtj[i][j] += g[i] * g[j];
                }
            }
            let res = a * r[0] + b - t;
            rss += res * res;
        }
        jtj[0][1] = jtj[1][0];
        let sc = [jtj[0][0].sqrt(), jtj[1][1].sqrt()];
        let corr: Vec<Vec<f64>> = (0..2).map(|i| (0..2).map(|j| jtj[i][j] / (sc[i] * sc[j])).collect()).collect();
        let (inv, _) = invert(&corr, 2).unwrap();
        let sigma2 = rss / (y.len() - 2) as f64;
        for i in 0..2 {
            let want = (sigma2 * inv[i][i] / (sc[i] * sc[i])).sqrt();
            assert_eq!(e.std_errors[i].to_bits(), want.to_bits());
        }
        assert!(e.identified() && !e.ill_conditioned);
    }

    #[test]
    fn duplicating_rows_within_a_timestamp_keeps_robust_se() {
        let n = 30;
        let x: Vec<Vec<f64>> = (0..n).map(|i| vec![i as f64 * 0.3 + wiggle(i, 0.0)]).collect();
        let y: Vec<f64> = x.iter().enumerate().map(|(i, r)| 2.0 * r[0] + 1.0 + 0.3 * wiggle(i, 5.0)).collect();
        let keys: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let tree = node(Op::Add, vec![node(Op::Mul, vec![constant(2.0), input(0)]), constant(1.0)]);
        let single = constant_errors_robust(&tree, &x, &y, &[], &keys, 2).unwrap();
        let x2: Vec<Vec<f64>> = x.iter().flat_map(|r| [r.clone(), r.clone()]).collect();
        let y2: Vec<f64> = y.iter().flat_map(|v| [*v, *v]).collect();
        let k2: Vec<f64> = keys.iter().flat_map(|v| [*v, *v]).collect();
        let double = constant_errors_robust(&tree, &x2, &y2, &[], &k2, 2).unwrap();
        let (r1, r2) = (single.std_errors_robust.unwrap(), double.std_errors_robust.unwrap());
        for i in 0..2 {
            assert!(((r1[i] - r2[i]) / r1[i]).abs() < 1e-12, "{} {}", r1[i], r2[i]);
            // iid: sigma^2 uses n - k, so the exact factor is sqrt((n-k)/(2n-k)).
            let factor = (((n - 2) as f64) / ((2 * n - 2) as f64)).sqrt();
            let want = single.std_errors[i] * factor;
            assert!(((double.std_errors[i] - want) / want).abs() < 1e-12);
        }
    }

    /// FNV-1a over the constants' bits then the score's bits.
    fn fit_fingerprint(tree: &Node, score: f64) -> u64 {
        fn walk(n: &Node, h: &mut u64) {
            if n.op == Op::Const {
                for b in n.val.to_bits().to_le_bytes() {
                    *h = (*h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
                }
            }
            for k in &n.kids {
                walk(k, h);
            }
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        walk(tree, &mut h);
        for b in score.to_bits().to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
        h
    }

    fn pinned_fixture() -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..2000 {
            let row: Vec<f64> = (0..5).map(|_| 4.0 * next() - 2.0).collect();
            let clean = (1.2 * row[0] + 0.5 * row[1] * row[2]) / (1.1 + row[3] * row[3]) - 0.3 * row[4];
            let noise = 0.05 * (next() - 0.5);
            let outlier = if i % 97 == 0 { 3.0 * (next() - 0.5) } else { 0.0 };
            y.push(clean + noise + outlier);
            x.push(row);
        }
        (x, y)
    }

    #[test]
    fn metric_fits_are_bit_identical_after_the_evaluator_switch() {
        let (x, y) = pinned_fixture();
        let vars: Vec<String> = (0..5).map(|i| format!("x{i}")).collect();
        let sources = [
            "1.1*x0 + 0.4*x1*x2 + 0.2",
            "(1.1*x0 + 0.4*x1*x2) / (1.3 + x3*x3) - 0.2*x4",
            "atan2(1.1*x0, 1.3 + x3*x3) + 0.4*x1*x2 - 0.2*x4",
        ];
        let metrics = [
            Metric::Absolute,
            Metric::LogSquashed,
            Metric::Median,
            Metric::Maximum,
            Metric::Interquartile,
            Metric::RankCorrelation,
            Metric::RankCorrelationSigned,
            Metric::Slope,
            Metric::Signed,
        ];
        let rejected = crate::parse::parse(sources[2], &vars).unwrap();
        assert!(crate::eval_soa::compile(&rejected).is_none());
        let mut got = Vec::new();
        for src in sources {
            for &m in &metrics {
                let mut tree = crate::parse::parse(src, &vars).unwrap();
                let score = fit_weighted_metric(&mut tree, &x, &y, &[], 8, m);
                got.push(fit_fingerprint(&tree, score));
            }
        }
        let pinned: [u64; 27] = [0x3c9276bf1c615d27, 0x9294d7602a3c3167, 0x15b8dd2bc7e89749, 0xafa0562facbfc842, 0x26ba0ddf4424a2e0, 0xa17c07db2474173c, 0xa17c07db2474173c, 0xcb94829dce1d26e3, 0x24434c6a996c9229, 0x23a970927fa60ca5, 0xe1c6b66d7f822d06, 0x451d1ef089f61505, 0x0374ecc179c28d13, 0xe6cad4afb716367e, 0xcbfa07bfbfbafb80, 0xcbfa07bfbfbafb80, 0x04f4b24b783f51c9, 0xd67f0e0db5df28f1, 0xf0baf5198f0be5ee, 0xdbfd0fea0481a991, 0x3d0b0848e99fccbc, 0xe3c3b66d8f3aca74, 0x5a6b313ff1818721, 0xc2f8defb6d1423d0, 0xc2f8defb6d1423d0, 0xf370ce07b2c3f2fb, 0xbd6156d48f9c3a62];
        assert_eq!(got.as_slice(), pinned.as_slice());
    }

    const REWEIGHTED: [FitIrls; 2] = [FitIrls::Reweighted, FitIrls::ReweightedFinal];

    /// #611: the reweighted schedules keep the incumbent unless the loss
    /// strictly drops, and report the metric of the tree they write back.
    #[test]
    fn l1_reweighted_never_worsens_the_start() {
        let (x, y) = pinned_fixture();
        let vars: Vec<String> = (0..5).map(|i| format!("x{i}")).collect();
        let sources = [
            "1.1*x0 + 0.4*x1*x2 + 0.2",
            "0.5*x0 + 2.0*x1*x2 - 1.0",
            "(1.1*x0 + 0.4*x1*x2) / (1.3 + x3*x3) - 0.2*x4",
            "(3.0*x0 - 0.7*x1*x2) / (0.4 + x3*x3) + 0.9*x4",
        ];
        let weights: Vec<f64> = (0..x.len())
            .map(|i| if i % 7 == 0 { 0.0 } else { 0.5 + (i % 5) as f64 * 0.25 })
            .collect();
        for w in [&[][..], &weights[..]] {
            for src in sources {
                for iters in [1usize, 2, 8, 16] {
                    for schedule in REWEIGHTED {
                        let mut tree = crate::parse::parse(src, &vars).unwrap();
                        let start = metric_score(&tree, &x, &y, w, Metric::Absolute);
                        let got = with_fit_irls(schedule, || {
                            fit_weighted_metric(&mut tree, &x, &y, w, iters, Metric::Absolute)
                        });
                        let written = metric_score(&tree, &x, &y, w, Metric::Absolute);
                        let ctx = format!("{src} iters={iters} {schedule:?} weighted={}", !w.is_empty());
                        assert!(got <= start, "{ctx}: {got} > start {start}");
                        assert!(
                            (got - written).abs() <= 1e-12 * written.abs().max(1.0),
                            "{ctx}: returned {got} vs written {written}"
                        );
                    }
                }
            }
        }
    }

    /// #611: the same property from wild starts on a curved model and an outlier
    /// table, where a damped step can overshoot.
    #[test]
    fn l1_reweighted_never_worsens_a_wild_start() {
        let (x, y) = outlier_fixture();
        let wild = |a: f64, b: f64| {
            node(
                Op::Mul,
                vec![constant(a), node(Op::Exp, vec![node(Op::Mul, vec![constant(b), input(0)])])],
            )
        };
        let starts = [wild(0.5, 3.0), wild(40.0, -2.0), wild(0.01, 6.0), line(100.0, -50.0), line(-7.0, 9.0)];
        for start_tree in &starts {
            for iters in [1usize, 2, 4, 8, 16] {
                for schedule in REWEIGHTED {
                    let mut tree = start_tree.clone();
                    let start = metric_score(&tree, &x, &y, &[], Metric::Absolute);
                    let got = with_fit_irls(schedule, || {
                        fit_weighted_metric(&mut tree, &x, &y, &[], iters, Metric::Absolute)
                    });
                    let written = metric_score(&tree, &x, &y, &[], Metric::Absolute);
                    let ctx = format!("{:?} iters={iters} {schedule:?}", values(start_tree));
                    assert!(!start.is_finite() || got <= start, "{ctx}: {got} > start {start}");
                    assert!(got.to_bits() == written.to_bits() || (got - written).abs() <= 1e-12 * written.abs().max(1.0), "{ctx}: {got} vs {written}");
                }
            }
        }
    }

    /// #611: the oracle and gates of `l1_fit_matches_the_weighted_median_on_a_scale_model`.
    #[test]
    fn l1_reweighted_matches_the_weighted_median_on_a_scale_model() {
        let ratios = [
            2.0, 2.1, 1.9, 2.05, 1.95, 30.0, 2.02, 1.98, -12.0, 2.03, 1.97,
        ];
        let xs = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3, 2.5];
        let base = [1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 0.75, 1.0, 1.0];
        let x: Vec<Vec<f64>> = xs.iter().map(|&v| vec![v]).collect();
        let y: Vec<f64> = xs.iter().zip(&ratios).map(|(x, r)| x * r).collect();
        let mut order: Vec<usize> = (0..xs.len()).collect();
        order.sort_by(|&a, &b| ratios[a].partial_cmp(&ratios[b]).unwrap());
        let total: f64 = order.iter().map(|&i| base[i] * xs[i]).sum();
        let mut acc = 0.0;
        let mut median = f64::NAN;
        for &i in &order {
            acc += base[i] * xs[i];
            if acc >= 0.5 * total {
                median = ratios[i];
                break;
            }
        }
        let pred_at = |c: f64| -> Vec<f64> { x.iter().map(|r| c * r[0]).collect() };
        let at_median = metrics::score_weighted(&pred_at(median), &y, &base, Metric::Absolute, 1);
        for schedule in REWEIGHTED {
            let mut tree = node(Op::Mul, vec![constant(1.0), input(0)]);
            let loss = with_fit_irls(schedule, || {
                fit_weighted_metric(&mut tree, &x, &y, &base, 64, Metric::Absolute)
            });
            let a = fitted_constants(&tree)[0];
            assert!(
                (a - median).abs() <= 1e-2 * median.abs().max(1.0),
                "{schedule:?}: {a} vs weighted median {median}"
            );
            assert!(
                loss <= at_median * (1.0 + 1e-3),
                "{schedule:?}: loss {loss} worse than the oracle {at_median}"
            );
        }
    }

    /// #611: the switch is a scope. A fit outside it, also after a panic
    /// inside it, is bit-identical to one that never saw it.
    #[test]
    fn fit_irls_switch_is_scoped() {
        let (x, y) = pinned_fixture();
        let vars: Vec<String> = (0..5).map(|i| format!("x{i}")).collect();
        let src = "1.1*x0 + 0.4*x1*x2 + 0.2";
        let fit_once = || {
            let mut tree = crate::parse::parse(src, &vars).unwrap();
            let score = fit_weighted_metric(&mut tree, &x, &y, &[], 8, Metric::Absolute);
            fit_fingerprint(&tree, score)
        };
        let before = reweighted::thread_fits();
        let never = fit_once();
        assert_eq!(reweighted::thread_fits(), before);
        let inside = with_fit_irls(FitIrls::Reweighted, fit_once);
        assert_eq!(reweighted::thread_fits(), before + 1);
        assert_ne!(inside, never, "the reweighted schedule must differ from the nested one here");
        assert_eq!(fit_once(), never);
        assert_eq!(reweighted::thread_fits(), before + 1);
        let caught = std::panic::catch_unwind(|| {
            with_fit_irls(FitIrls::ReweightedFinal, || panic!("inside the scope"))
        });
        assert!(caught.is_err());
        assert_eq!(reweighted::current(), FitIrls::Nested);
        assert_eq!(fit_once(), never);
        assert_eq!(reweighted::thread_fits(), before + 1);
        // A non-L1 metric never reads the switch.
        let squared = |scoped: bool| {
            let mut tree = crate::parse::parse(src, &vars).unwrap();
            let score = if scoped {
                with_fit_irls(FitIrls::Reweighted, || {
                    fit_weighted_metric(&mut tree, &x, &y, &[], 8, Metric::LogSquashed)
                })
            } else {
                fit_weighted_metric(&mut tree, &x, &y, &[], 8, Metric::LogSquashed)
            };
            fit_fingerprint(&tree, score)
        };
        assert_eq!(squared(true), squared(false));
        assert_eq!(reweighted::thread_fits(), before + 1);
    }

    /// The row-at-a-time passes, the reference for the column-tile passes.
    struct RowPass<'a> {
        f: &'a Flat,
        x: &'a [Vec<f64>],
        y: &'a [f64],
        w: &'a [f64],
        v: Vec<f64>,
        adj: Vec<f64>,
        grad: Vec<f64>,
    }

    impl LmPass for RowPass<'_> {
        fn sse(&mut self, c: &[f64]) -> f64 {
            sse(self.f, self.x, self.y, self.w, c, &mut self.v)
        }
        fn normal(&mut self, c: &[f64]) -> Option<NormalEquations> {
            let k = self.f.nconst;
            normal_equations(self.f, self.x, self.y, self.w, c, k, &mut self.v, &mut self.adj, &mut self.grad)
        }
    }

    fn row_pass<'a>(f: &'a Flat, x: &'a [Vec<f64>], y: &'a [f64], w: &'a [f64]) -> RowPass<'a> {
        RowPass {
            f,
            x,
            y,
            w,
            v: vec![0.0; f.op.len().max(1)],
            adj: vec![0.0; f.op.len()],
            grad: vec![0.0; f.nconst],
        }
    }

    fn fit_lm_rows(tree: &mut Node, x: &[Vec<f64>], y: &[f64], w: &[f64], iters: usize) -> f64 {
        let f = flatten(tree);
        let mut pass = row_pass(&f, x, y, w);
        fit_lm_with(tree, &f, iters, &mut pass)
    }

    struct CountingPass<'a> {
        inner: RowPass<'a>,
        normals: usize,
    }

    impl LmPass for CountingPass<'_> {
        fn sse(&mut self, c: &[f64]) -> f64 {
            self.inner.sse(c)
        }
        fn normal(&mut self, c: &[f64]) -> Option<NormalEquations> {
            self.normals += 1;
            self.inner.normal(c)
        }
    }

    /// The LM loop with the polish rebuilding its first system.
    fn lm_core_rebuilding_the_polish(
        pass: &mut impl LmPass,
        c: &[f64],
        k: usize,
        iters: usize,
    ) -> (Vec<f64>, f64) {
        let mut c = c.to_vec();
        let mut best_c = c.clone();
        let mut best_sse = pass.sse(&c);
        let mut lambda = 1e-3;
        let mut normal: Option<NormalEquations> = None;
        for _ in 0..iters.max(1) {
            if normal.is_none() {
                normal = pass.normal(&c);
            }
            let Some(n) = normal.as_ref() else { break };
            match gn_trial(pass, &c, lambda, k, n, false) {
                Some((trial, tsse)) => {
                    if tsse < best_sse {
                        c = trial;
                        best_sse = tsse;
                        best_c = c.clone();
                        lambda = (lambda / 8.0).max(1e-12);
                        normal = None;
                        if best_sse == 0.0 {
                            break;
                        }
                    } else {
                        lambda *= 6.0;
                        if lambda > 1e9 {
                            break;
                        }
                    }
                }
                None => break,
            }
        }
        for _ in 0..4 {
            if best_sse == 0.0 {
                break;
            }
            match gn_step(pass, &best_c, 0.0, k, false) {
                Some((trial, tsse)) if tsse < best_sse => {
                    best_c = trial;
                    best_sse = tsse;
                }
                _ => break,
            }
        }
        (best_c, best_sse)
    }

    #[test]
    fn polish_reuses_the_held_system() {
        let mut s = 0x2f6e_2b1c_9d3a_4e55u64;
        let (x, y) = tile_fixture(300, &mut s);
        let mut saved = 0;
        for t in 0..40 {
            let tree = random_tree(&mut s, 2);
            let f = flatten(&tree);
            if f.nconst == 0 {
                continue;
            }
            let c0 = fitted_constants(&tree);
            let mut held = CountingPass { inner: row_pass(&f, &x, &y, &[]), normals: 0 };
            let mut rebuilt = CountingPass { inner: row_pass(&f, &x, &y, &[]), normals: 0 };
            let (hc, hs, _) = lm_run(&mut held, &c0, f.nconst, 8, false);
            let (rc, rs) = lm_core_rebuilding_the_polish(&mut rebuilt, &c0, f.nconst, 8);
            assert!(same_bits(&hc, &rc), "constants of tree {t}");
            assert_eq!(hs.to_bits(), rs.to_bits(), "sse of tree {t}");
            assert!(held.normals <= rebuilt.normals, "tree {t}");
            assert!(rebuilt.normals - held.normals <= 1, "tree {t}");
            saved += rebuilt.normals - held.normals;
        }
        assert!(saved > 0, "no fixture ended its damped phase on a rejected trial");
    }

    /// `irls_rounds` as it was before the call shared one tile core.
    pub(super) fn irls_rounds_per_round_solves<F>(
        tree: &mut Node,
        x: &[Vec<f64>],
        y: &[f64],
        w: &[f64],
        metric: Metric,
        rounds: usize,
        inner: usize,
        last: usize,
        row: F,
    ) -> f64
    where
        F: Fn(f64, usize) -> Option<(f64, f64)>,
    {
        let cols = FitCols::gather(tree, x);
        let mut best = metric_score_cols(tree, x, &cols, y, w, metric);
        if !best.is_finite() {
            return best;
        }
        let pairs = |pred: &[f64]| -> Option<(Vec<f64>, Vec<f64>)> {
            let mut target = Vec::with_capacity(pred.len());
            let mut weights = Vec::with_capacity(pred.len());
            for (i, &p) in pred.iter().enumerate() {
                let (factor, t) = row(p, i)?;
                let base = if w.is_empty() { 1.0 } else { w[i] };
                weights.push(if base > 0.0 { base * factor.max(0.0) } else { 0.0 });
                target.push(t);
            }
            Some((target, weights))
        };
        for _ in 0..rounds {
            if best == 0.0 {
                return best;
            }
            let Some((target, weights)) = cols.with_predictions(tree, x, pairs) else {
                return best;
            };
            let mut trial = tree.clone();
            fit_weighted(&mut trial, x, &target, &weights, inner);
            let score = metric_score_cols(&trial, x, &cols, y, w, metric);
            if improves(score, best) {
                best = score;
                *tree = trial;
            } else {
                break;
            }
        }
        if best == 0.0 {
            return best;
        }
        if let Some((target, weights)) = cols.with_predictions(tree, x, pairs) {
            let mut trial = tree.clone();
            fit_weighted(&mut trial, x, &target, &weights, last);
            let score = metric_score_cols(&trial, x, &cols, y, w, metric);
            if improves(score, best) {
                best = score;
                *tree = trial;
            }
        }
        best
    }

    #[test]
    fn irls_reuse_is_bit_identical() {
        let (x, y) = pinned_fixture();
        let vars: Vec<String> = (0..5).map(|i| format!("x{i}")).collect();
        let sources = [
            "1.1*x0 + 0.4*x1*x2 + 0.2",
            "(1.1*x0 + 0.4*x1*x2) / (1.3 + x3*x3) - 0.2*x4",
            "atan2(1.1*x0, 1.3 + x3*x3) + 0.4*x1*x2 - 0.2*x4",
        ];
        let weights: Vec<f64> = (0..y.len())
            .map(|i| if i % 11 == 4 { 0.0 } else { 0.5 + (i % 7) as f64 * 0.25 })
            .collect();
        let mut cases = 0;
        for src in sources {
            for w in [&[][..], &weights[..]] {
                for iters in [1usize, 2, 8, 16] {
                    for metric in [Metric::Absolute, Metric::LogSquashed, Metric::ImplicitResidual] {
                        let rounds = iters.clamp(1, 4);
                        let inner = (iters / rounds).max(1);
                        let weight_of = |r: f64| match metric {
                            Metric::LogSquashed => 1.0 / (1.0 + r * r),
                            _ => 1.0 / r.abs().max(1e-6),
                        };
                        let row = |p: f64, i: usize| {
                            let r = p - y[i];
                            r.is_finite().then(|| (weight_of(r), y[i]))
                        };
                        let mut old = crate::parse::parse(src, &vars).unwrap();
                        let mut new = old.clone();
                        let so = irls_rounds_per_round_solves(
                            &mut old, &x, &y, w, metric, rounds, inner, iters.max(4), row,
                        );
                        let sn = irls_rounds(&mut new, &x, &y, w, metric, rounds, inner, iters.max(4), row);
                        let ctx = format!("{src} {metric:?} iters {iters} weighted {}", !w.is_empty());
                        assert_eq!(so.to_bits(), sn.to_bits(), "score {ctx}");
                        assert_eq!(fit_fingerprint(&old, so), fit_fingerprint(&new, sn), "constants {ctx}");
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 72);
    }

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    fn unit(s: &mut u64) -> f64 {
        (lcg(s) % 20000) as f64 / 10000.0 - 1.0
    }

    fn affine_arg(s: &mut u64) -> Node {
        node(
            Op::Add,
            vec![node(Op::Mul, vec![constant(unit(s) * 2.0), input((lcg(s) % 2) as usize)]), constant(unit(s))],
        )
    }

    fn wrap(s: &mut u64, inner: Node) -> Node {
        node(Op::Add, vec![node(Op::Mul, vec![constant(0.5 + unit(s).abs()), inner]), constant(unit(s))])
    }

    const UNARY_OPS: [Op; 28] = [
        Op::Neg, Op::Exp, Op::Ln, Op::Abs, Op::Sqrt, Op::Sin, Op::Cos, Op::Tan, Op::Sinh, Op::Cosh,
        Op::Tanh, Op::Logistic, Op::Step, Op::Gauss, Op::Square, Op::Cube, Op::Floor, Op::Ceil,
        Op::Round, Op::Sign, Op::Erf, Op::Erfc, Op::Asinh, Op::Acosh, Op::Atanh, Op::Not,
        Op::Require, Op::Constrain,
    ];
    const BINARY_OPS: [Op; 17] = [
        Op::Add, Op::Sub, Op::Mul, Op::Div, Op::Pow, Op::Mod, Op::Min, Op::Max, Op::Atan2,
        Op::Equal, Op::Less, Op::LessOrEqual, Op::Greater, Op::GreaterOrEqual, Op::And, Op::Or,
        Op::Xor,
    ];

    fn random_tree(s: &mut u64, depth: usize) -> Node {
        if depth == 0 {
            return affine_arg(s);
        }
        match lcg(s) % 6 {
            0 => node(UNARY_OPS[lcg(s) as usize % UNARY_OPS.len()], vec![random_tree(s, depth - 1)]),
            1 | 2 | 3 => node(
                BINARY_OPS[lcg(s) as usize % BINARY_OPS.len()],
                vec![random_tree(s, depth - 1), random_tree(s, depth - 1)],
            ),
            4 => node(
                if lcg(s) % 2 == 0 { Op::If } else { Op::Between },
                vec![random_tree(s, depth - 1), random_tree(s, depth - 1), random_tree(s, depth - 1)],
            ),
            _ => affine_arg(s),
        }
    }

    fn tile_fixture(rows: usize, s: &mut u64) -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut x = Vec::new();
        let mut y = Vec::new();
        for i in 0..rows {
            let a = if i % 7 == 3 { 0.0 } else { unit(s) * 3.0 };
            let b = 0.1 + unit(s).abs() * 2.0;
            y.push(a.sin() + 0.5 * b + 0.3);
            x.push(vec![a, b]);
        }
        (x, y)
    }

    fn same_bits(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits())
    }

    /// #474: the column-tile passes reproduce the row passes bit for bit, for
    /// every operator `value_of` supports, with and without weights.
    #[test]
    fn tile_lm_is_bit_identical_to_row_lm() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let mut trees = Vec::new();
        for &op in UNARY_OPS.iter() {
            let a = affine_arg(&mut s);
            trees.push(wrap(&mut s, node(op, vec![a])));
        }
        for &op in BINARY_OPS.iter() {
            let (a, b) = (affine_arg(&mut s), affine_arg(&mut s));
            trees.push(wrap(&mut s, node(op, vec![a, b])));
        }
        for op in [Op::If, Op::Between] {
            let (a, b, c) = (affine_arg(&mut s), affine_arg(&mut s), affine_arg(&mut s));
            trees.push(wrap(&mut s, node(op, vec![a, b, c])));
        }
        // A zero adjoint must never meet an infinite or undefined local derivative.
        let at_zero = |op: Op| node(op, vec![node(Op::Mul, vec![constant(1.3), input(0)])]);
        trees.push(node(
            Op::Add,
            vec![
                node(Op::Mul, vec![constant(0.0), at_zero(Op::Ln)]),
                node(Op::Mul, vec![constant(0.7), input(1)]),
            ],
        ));
        trees.push(node(
            Op::Add,
            vec![node(Op::Mul, vec![constant(0.0), at_zero(Op::Sqrt)]), constant(0.3)],
        ));
        trees.push(node(
            Op::If,
            vec![
                node(Op::Greater, vec![input(1), constant(5.0)]),
                node(Op::Div, vec![constant(1.0), node(Op::Mul, vec![constant(0.4), input(0)])]),
                node(Op::Mul, vec![constant(0.9), input(1)]),
            ],
        ));
        while trees.len() < 88 {
            trees.push(random_tree(&mut s, 3));
        }
        let mut fits = 0;
        for rows in [1usize, 63, 64, 65, 255, 256, 257, 2000] {
            let (x, y) = tile_fixture(rows, &mut s);
            let weights: Vec<f64> = (0..rows)
                .map(|i| if i % 5 == 2 { 0.0 } else { 0.5 + unit(&mut s).abs() })
                .collect();
            for (t, tree) in trees.iter().enumerate() {
                for w in [&[][..], &weights[..]] {
                    let f = flatten(tree);
                    let k = f.nconst;
                    let c0 = fitted_constants(tree);
                    let mut rp = row_pass(&f, &x, &y, w);
                    let mut core = tile::TileCore::new(&f, &x);
                    let mut tp = tile::TileFit::new(&mut core, &y, w);
                    let ctx = format!("tree {t} rows {rows} weighted {} {tree:?}", !w.is_empty());
                    assert_eq!(rp.sse(&c0).to_bits(), tp.sse(&c0).to_bits(), "sse {ctx}");
                    match (rp.normal(&c0), tp.normal(&c0)) {
                        (None, None) => {}
                        (Some(a), Some(b)) => {
                            assert!(same_bits(&a.jtr, &b.jtr), "jtr {ctx}");
                            for i in 0..k {
                                assert!(same_bits(&a.jtj[i], &b.jtj[i]), "jtj row {i} {ctx}");
                            }
                        }
                        _ => panic!("normal equations disagree on rejection: {ctx}"),
                    }
                    let (mut by_row, mut by_tile) = (tree.clone(), tree.clone());
                    let sr = fit_lm_rows(&mut by_row, &x, &y, w, 8);
                    let st = fit_lm(&mut by_tile, &x, &y, w, 8);
                    assert_eq!(sr.to_bits(), st.to_bits(), "fit sse {ctx}");
                    assert!(
                        same_bits(&fitted_constants(&by_row), &fitted_constants(&by_tile)),
                        "fit constants {ctx}"
                    );
                    fits += 1;
                }
            }
        }
        assert!(fits >= 1000, "{fits}");
    }

    /// #474: the adjoint reads the forward value instead of recomputing it
    /// only where that is the same bits.
    #[test]
    fn adjoint_reuse_is_bit_identical() {
        let xs = [
            -800.0, -710.0, -3.5, -1.0, -1e-300, -0.0, 0.0, 1e-300, 0.25, 1.0, 2.0, 30.0, 699.5,
            700.0, 700.0000000000001, 705.0, 709.7, 709.8, 710.0, 1e6, f64::INFINITY,
            f64::NEG_INFINITY, f64::NAN,
        ];
        let adjs = [1.0, -2.5, 0.5, 1e-200, -0.0, 3e8];
        for &x in &xs {
            for &a in &adjs {
                let reference = |op: Op| -> f64 {
                    match op {
                        Op::Exp => a * x.exp(),
                        Op::Tanh => {
                            let t = x.tanh();
                            a * (1.0 - t * t)
                        }
                        Op::Logistic => {
                            let s = 1.0 / (1.0 + (-x).exp());
                            a * s * (1.0 - s)
                        }
                        Op::Gauss => a * (-2.0 * x) * (-x * x).exp(),
                        Op::Sqrt => a / (2.0 * x.sqrt()),
                        _ => unreachable!(),
                    }
                };
                for op in [Op::Exp, Op::Tanh, Op::Logistic, Op::Gauss, Op::Sqrt] {
                    let vi = apply_op(op, x, f64::NAN, f64::NAN, 0.0);
                    let (t, mask) = adj_terms(op, a, x, f64::NAN, f64::NAN, vi);
                    assert_eq!(mask, 1, "{op:?}");
                    let want = reference(op);
                    assert_eq!(t[0].to_bits(), want.to_bits(), "{op:?} x={x:e} a={a:e}: {} vs {want}", t[0]);
                }
            }
        }
    }

    fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs()
    }

    /// #990: the least-squares optimum of `Σ (a·uᵢ + b·vᵢ − yᵢ)²`.
    fn two_column_ls(u: &[f64], v: &[f64], y: &[f64]) -> (f64, f64) {
        let (mut uu, mut uv, mut vv, mut uy, mut vy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..y.len() {
            uu += u[i] * u[i];
            uv += u[i] * v[i];
            vv += v[i] * v[i];
            uy += u[i] * y[i];
            vy += v[i] * y[i];
        }
        let det = uu * vv - uv * uv;
        ((uy * vv - vy * uv) / det, (vy * uu - uy * uv) / det)
    }

    /// #990: `(square(z)/c1)/c2` and its fold `square(z)/(c1·c2)` span the same
    /// functions, so their fits must reach the same SSE. The divisor's Jacobian
    /// column is `−z²/c²`, far below any absolute diagonal floor. The fitted
    /// constants are clamped to `[-1e6, 1e6]`, so the optimum is placed inside.
    #[test]
    fn cpu_fit_is_invariant_to_constant_scale() {
        let x: Vec<Vec<f64>> = (0..64).map(|i| vec![2.0 * (1.3 * i as f64 + 0.4).sin()]).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, r)| r[0] * r[0] / 8e5 * (1.0 + 0.05 * (2.1 * i as f64).cos()))
            .collect();
        let z2: Vec<f64> = x.iter().map(|r| r[0] * r[0]).collect();
        let inv = dot(&z2, &y) / dot(&z2, &z2);
        let sse_min: f64 = z2.iter().zip(&y).map(|(z, t)| (z * inv - t).powi(2)).sum();

        let (c1, c2) = (530.8156455944121, 9927.813354065755);
        let square = || node(Op::Square, vec![input(0)]);
        let mut folded = node(Op::Div, vec![square(), constant(c1 * c2)]);
        let mut unfolded = node(Op::Div, vec![node(Op::Div, vec![square(), constant(c1)]), constant(c2)]);
        let s_folded = fit(&mut folded, &x, &y, 200);
        let s_unfolded = fit(&mut unfolded, &x, &y, 200);
        let divisor = constants_slots(&folded)[0];
        let ctx = format!(
            "folded {s_folded:e} unfolded {s_unfolded:e} optimum {sse_min:e}; divisor {divisor} (optimum {}), unfolded {:?}",
            1.0 / inv,
            constants_slots(&unfolded)
        );
        assert!(divisor != c1 * c2, "{ctx}");
        assert!(rel(s_folded, s_unfolded) <= 1e-9, "{ctx}");
        assert!(rel(s_folded, sse_min) <= 1e-9, "{ctx}");
        assert!(rel(divisor, 1.0 / inv) <= 1e-6, "{ctx}");
    }

    /// #990: `square(x)/c0 + c1·z` on rows where `z = 0`: the column of `c1` is
    /// exactly zero and the divisor's column is tiny, so the relative-floor run
    /// solves a system with a zero diagonal. `c1` keeps its value and the
    /// divisor reaches the optimum.
    #[test]
    fn a_zero_jacobian_column_stays_frozen() {
        let x: Vec<Vec<f64>> = (0..40).map(|i| vec![1.5 * (0.6 * i as f64 + 0.2).cos(), 0.0]).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, r)| r[0] * r[0] / 7e5 * (1.0 + 0.05 * (2.3 * i as f64).sin()))
            .collect();
        let z2: Vec<f64> = x.iter().map(|r| r[0] * r[0]).collect();
        let inv = dot(&z2, &y) / dot(&z2, &z2);
        let mut tree = node(
            Op::Add,
            vec![
                node(Op::Div, vec![node(Op::Square, vec![input(0)]), constant(9e5)]),
                node(Op::Mul, vec![constant(3.0), input(1)]),
            ],
        );
        let s = fit(&mut tree, &x, &y, 50);
        let c = constants_slots(&tree);
        let ctx = format!("sse {s:e}, constants {c:?}, optimum divisor {}", 1.0 / inv);
        assert!(s.is_finite(), "{ctx}");
        assert_eq!(c.iter().filter(|v| v.to_bits() == 3.0f64.to_bits()).count(), 1, "{ctx}");
        assert_eq!(c.iter().filter(|v| rel(**v, 1.0 / inv) <= 1e-6).count(), 1, "{ctx}");
    }

    /// #990: `t·exp(c0 + c1·x)` with `t = 1e-9` scales every Jacobian column and
    /// the target by `1e-9`. The fitted constants match the unit-scale fit.
    #[test]
    fn a_fit_with_every_jacobian_column_tiny_matches_the_unit_scale_fit() {
        let fit_at = |t: f64| {
            let x: Vec<Vec<f64>> = (0..30).map(|i| vec![-1.0 + 0.07 * i as f64, t]).collect();
            let y: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(i, r)| t * ((0.3 + 1.2 * r[0]).exp() + 0.01 * (1.7 * i as f64).sin()))
                .collect();
            let mut tree = node(
                Op::Mul,
                vec![
                    input(1),
                    node(
                        Op::Exp,
                        vec![node(Op::Add, vec![constant(0.0), node(Op::Mul, vec![constant(1.0), input(0)])])],
                    ),
                ],
            );
            let s = fit(&mut tree, &x, &y, 200);
            (s, constants_slots(&tree))
        };
        let (s1, c1) = fit_at(1.0);
        let (st, ct) = fit_at(1e-9);
        let ctx = format!("unit {s1:e} {c1:?}, tiny {st:e} {ct:?}");
        assert!((c1[0] - 0.3).abs() < 0.05 && (c1[1] - 1.2).abs() < 0.05, "{ctx}");
        for k in 0..2 {
            assert!((c1[k] - ct[k]).abs() <= 1e-9, "{ctx}");
        }
        assert!(rel(st / 1e-18, s1) <= 1e-9, "{ctx}");
    }

    /// #990: `c0·h + square(z)/c1` with `h ~ 1e3` and `c1 ~ 7e5`: the columns
    /// are about `1e3` and `1e-12`. Both constants reach the least-squares
    /// optimum, which is linear in `(c0, 1/c1)`.
    #[test]
    fn a_fit_with_one_huge_and_one_tiny_jacobian_column_reaches_the_optimum() {
        let x: Vec<Vec<f64>> = (0..40)
            .map(|i| vec![1e3 * (1.0 + 0.5 * (0.9 * i as f64).sin()), 1.5 * (0.6 * i as f64 + 0.2).cos()])
            .collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, r)| 1.5e-9 * r[0] + r[1] * r[1] / 7e5 + 2e-8 * (2.3 * i as f64).sin())
            .collect();
        let h: Vec<f64> = x.iter().map(|r| r[0]).collect();
        let z2: Vec<f64> = x.iter().map(|r| r[1] * r[1]).collect();
        let (a, inv) = two_column_ls(&h, &z2, &y);
        let sse_min: f64 = (0..y.len()).map(|i| (a * h[i] + inv * z2[i] - y[i]).powi(2)).sum();

        let mut tree = node(
            Op::Add,
            vec![
                node(Op::Mul, vec![constant(1e-9), input(0)]),
                node(Op::Div, vec![node(Op::Square, vec![input(1)]), constant(9e5)]),
            ],
        );
        let s = fit(&mut tree, &x, &y, 200);
        let mut c = constants_slots(&tree);
        c.sort_by(|p, q| p.abs().total_cmp(&q.abs()));
        let ctx = format!("sse {s:e} optimum {sse_min:e}; constants {c:?}, optimum [{a}, {}]", 1.0 / inv);
        assert!(rel(s, sse_min) <= 1e-9, "{ctx}");
        assert!(rel(c[0], a) <= 1e-6 && rel(c[1], 1.0 / inv) <= 1e-6, "{ctx}");
    }
}

#[cfg(test)]
#[path = "fit_eval_agreement_tests.rs"]
pub(crate) mod eval_agreement_tests;
