//! Versioned, deterministic checkpoints for a search (issue #17).
//!
//! A checkpoint carries **everything that influences the trajectory** of a
//! search: the search configuration, the completed generation, the per-island
//! populations and RNG states, the per-island stagnation counters, the patience
//! bookkeeping, the Pareto archive and a fingerprint of the training and test
//! data. Resuming from it therefore continues the exact same stream of random
//! numbers and the exact same populations, not an approximation of them.
//!
//! The format is plain UTF-8 text (no third-party parser), versioned by its
//! first line:
//!
//! ```text
//! rcsr-checkpoint v1
//! ```
//!
//! Everything after that line is a sequence of records, one per line:
//!
//! | record | meaning |
//! |---|---|
//! | `config <key> <value>` | one search setting (see [`Config`]) |
//! | `generations <n>` | generations completed |
//! | `stopped_early <bool>` | the saved run had already stopped |
//! | `best_prev <f64>` / `no_improve <n>` | patience bookkeeping |
//! | `candidates_evaluated <n>` | #482: offspring scored so far |
//! | `data train|test <rows> <hash>` | data fingerprint |
//! | `archive <members> <cap>` | archive header |
//! | `sol <complexity> <cost> <error> <tree>` | one archive member |
//! | `error_kind f32_proxy|f64` | #256: what the `sol` and `ind` errors are |
//! | `archive_hash <hex>` | #256: `Archive::hash` of the `sol` members |
//! | `final <members> <cap> <hash>` | #256: the post-refit f64 archive header |
//! | `fsol <complexity> <cost> <error> <tree>` | #256: one post-refit member |
//! | `build <field> <value>` | #256: version, commit, binary_sha256, device, driver, threads |
//! | `island <i> <stagnant>` | per-island counter |
//! | `island_stall <i> <since_improve> <isolated> <best_prev>` | #1022: per-island stall counters, written only under `--restart-policy island` |
//! | `island_front <i> <complexity> <cost> <error> <tree>` | #1070: one member of island i's own front, written only under `--front-scope island` |
//! | `mix <i> <numbers>` | #471: adaptive edit counts of island i, 14 numbers per generation |
//! | `rng <i|main> <idx> <624 words>` | exact MT19937 state |
//! | `ind <i> <error> <complexity> <tree>` | one population member |
//! | `books <i> <sig|->...` | #1082: book signature of each member of island i (16 hex digits), written under a book fitness (`--fitness pnl`) and under `--same-book-guard` |
//! | `fit_accept 1 <a0> <r0> ... <a8> <r8>` | #1450: the `--fit-accept fitness` totals, `[accepted, rejected]` per path in `FitPath` order, written only under `--fit-accept fitness` |
//! | `qd_archive 1 <mode> <cells> <records> <fallbacks> <known_tag> <observed> <entries> <known>` | #1166: QD archive header, written only under `--qd-policy` |
//! | `qd_visits` / `qd_centroid` / `qd_observed` / `qd_entry` / `qd_known` | #1166: the archive's visit counts, centroids, Lloyd sample, cell fronts and descriptor cache |
//! | `progress 1 <window> <jaccard_sum> <confidence> <stability> <maturity> <percent> <best> <fronts> <jaccards> <seen>` | #1348: convergence tracker header, floats as 16 hex digits of their bit pattern |
//! | `progress_best` / `progress_front` / `progress_jaccard` / `progress_seen` | #1348: the tracker history (best errors, form sets, Jaccard values, first-seen generation of each form) |
//!
//! Trees are encoded recursively as `op_index val arity child...`, where
//! `op_index` is [`Op::index`] and `val` is the exact floating-point value
//! (`{:?}`, or `inf`/`-inf`/`NaN`). `expr::to_string` is deliberately not
//! used: it rounds constants, which would change the search.
//!
//! The loader is strict: an unknown version, a truncated file, a bad operator
//! index, an arity mismatch, a duplicate record, a missing field or a data
//! fingerprint mismatch is a clear error, never a panic.

use crate::complexity::ComplexityModel;
use crate::data::Sample;
use crate::expr::{AggKind, Node, Op};
use crate::metrics::Metric;
use crate::pareto::{Archive, Sol};
use crate::progress_stats::{Convergence, ProgressSnapshot};
use crate::provenance::BuildIdentity;
use crate::qd::{Descriptor, QdEntry, QdMode, QdState};
use crate::rng::Mt;
use crate::search::Config;
// #25: units are part of the saved search settings, so a resumed run keeps the
// same dimensional filter.
use crate::units::{Unit, Units};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// The exact first line of the format this build reads and writes.
pub const FORMAT_LINE: &str = "rcsr-checkpoint v1";

/// MT19937 state words carried by every `rng` record.
const STATE_WORDS: usize = 624;

/// #1166: the version field of the `qd_archive` header this build reads and writes.
const QD_ARCHIVE_VERSION: u32 = 1;

/// #1348: the version field of the `progress` header this build reads and writes.
const PROGRESS_VERSION: u32 = 1;

/// #1450: the version field of the `fit_accept` record this build reads and writes.
const FIT_ACCEPT_VERSION: u32 = 1;

/// #1166: why a `--qd-policy` checkpoint without the archive records does not resume.
pub const QD_ARCHIVE_MISSING: &str =
    "cannot resume: this --qd-policy checkpoint has no QD archive (written before #1166); rerun from generation 0";

/// One population member, as stored in a checkpoint.
#[derive(Clone, Debug)]
pub struct Individual {
    pub tree: Node,
    pub error: f64,
    /// Configured complexity under the saved [`Config::complexity_model`].
    pub complexity: f64,
    /// #465: generations since the lineage began. Written only by
    /// `--selection afp` runs; every other checkpoint reads back 0.
    pub age: u32,
    /// #1082: the book signature. Written by a book-fitness run (`--fitness pnl`)
    /// and by `--same-book-guard`; a checkpoint without the record reads back `None`.
    pub book: Option<crate::trading::BookSig>,
}

/// One island: its RNG stream and its population, in order.
pub struct IslandState {
    pub rng: Mt,
    pub population: Vec<Individual>,
    /// #471: the adaptive edit counts of the last generations. Empty unless
    /// `--adaptive-mix` is on.
    pub mix: crate::mix::MixWindow,
    /// #1022: the island's own stall counters. `Some` only under
    /// `--restart-policy island`.
    pub stall: Option<IslandStall>,
    /// #1070: the island's own front, in archive order. Empty unless
    /// `--front-scope island`.
    pub front: Vec<Sol>,
}

/// #1022: per-island restart bookkeeping under `--restart-policy island`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IslandStall {
    /// Generations since the island's best error last improved.
    pub since_improve: usize,
    /// Generations of isolation left after a restart.
    pub isolated: usize,
    /// The island's best error so far (`+inf` after a restart).
    pub best_prev: f64,
}

/// A fingerprint of a sample: its row count and a hash of every stored value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fingerprint {
    pub rows: usize,
    pub hash: u64,
}

/// The evaluator that produced a saved search state (issue #140).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Cpu,
    Gpu,
    /// A checkpoint written before the backend was recorded. Such a state is
    /// still resumable: there is no saved identity to check.
    Unknown,
}

impl Backend {
    pub fn as_str(self) -> &'static str {
        match self {
            Backend::Cpu => "cpu",
            Backend::Gpu => "gpu",
            Backend::Unknown => "unknown",
        }
    }

    pub fn parse(s: &str) -> Result<Backend, String> {
        match s {
            "cpu" => Ok(Backend::Cpu),
            "gpu" => Ok(Backend::Gpu),
            "unknown" => Ok(Backend::Unknown),
            other => Err(format!(
                "backend must be 'cpu', 'gpu' or 'unknown', got '{}'",
                other
            )),
        }
    }
}

/// #256: what the stored `sol` and `ind` errors are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// Scored by the f32 device kernel, optimistic by up to `3e-7` relative.
    F32Proxy,
    /// Exact CPU f64.
    F64,
    /// A checkpoint written before the kind was recorded.
    Unknown,
}

impl ErrorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ErrorKind::F32Proxy => "f32_proxy",
            ErrorKind::F64 => "f64",
            ErrorKind::Unknown => "unknown",
        }
    }

    pub fn parse(s: &str) -> Result<ErrorKind, String> {
        match s {
            "f32_proxy" => Ok(ErrorKind::F32Proxy),
            "f64" => Ok(ErrorKind::F64),
            "unknown" => Ok(ErrorKind::Unknown),
            other => Err(format!(
                "error_kind must be 'f32_proxy', 'f64' or 'unknown', got '{}'",
                other
            )),
        }
    }

    /// The kind a search on `backend` stores in its archive and populations.
    pub fn for_backend(backend: Backend) -> ErrorKind {
        match backend {
            Backend::Gpu => ErrorKind::F32Proxy,
            Backend::Cpu => ErrorKind::F64,
            Backend::Unknown => ErrorKind::Unknown,
        }
    }
}

/// A complete, resumable search state.
/// #733: where a run took its dispatch rates from, as a checkpoint records it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CalibrationRecord {
    /// `anchors`, `probe` or `file`.
    pub source: String,
    /// sha256 of the calibration file, for `file`.
    pub sha256: Option<String>,
}

impl CalibrationRecord {
    pub fn of(source: &crate::dispatch::CalibrationSource) -> Self {
        CalibrationRecord {
            source: source.label().to_string(),
            sha256: source.origin().map(|o| o.sha256),
        }
    }

    /// `anchors`, `probe` or `file <sha256>`, for messages.
    pub fn describe(&self) -> String {
        match &self.sha256 {
            Some(h) => format!("{} {}", self.source, h),
            None => self.source.clone(),
        }
    }
}

pub struct Checkpoint {
    /// #733: the calibration the run used, or `None` for a file written by an
    /// older binary. A resume must then name the source.
    pub calibration_record: Option<CalibrationRecord>,
    /// #495: true when the file has no `config refit_band` line, so the band
    /// of the run that wrote it is unknown. A resume must then name the band.
    pub refit_band_unknown: bool,
    /// The search settings that produced the saved state (including the
    /// generation budget).
    pub config: Config,
    /// The evaluator that produced this state: `cpu` or `gpu` (issue #140).
    pub backend: Backend,
    /// In memory only, never saved: the backend that scored the generations of
    /// the process that took this snapshot (what `Outcome.backend` reports).
    /// `None` for a loaded checkpoint.
    pub process_backend: Option<crate::backend::Kind>,
    /// FNV-1a hash of the canonical, trajectory-relevant configuration
    /// (issue #140). The generation budget is excluded because resuming may
    /// raise it.
    pub config_hash: u64,
    /// Generations completed, i.e. the next generation to run.
    pub generations: usize,
    /// True when the saved run declared itself finished (solved or patience).
    /// Resuming such a checkpoint does not run more generations. A time-budget
    /// stop is never terminal (#256): the budget is a property of one process.
    pub stopped_early: bool,
    /// Best error seen so far, for the patience comparison.
    pub best_prev: f64,
    /// Consecutive generations without improvement.
    pub no_improve: usize,
    pub train: Fingerprint,
    pub test: Fingerprint,
    pub archive: Archive,
    pub islands: Vec<IslandState>,
    /// Per-island stagnation counter (`stagnant[i]`).
    pub stagnant: Vec<usize>,
    /// The RNG used to build the initial populations. Kept for completeness;
    /// a resumed search never re-runs initialisation.
    pub main_rng: Mt,
    /// #256: whether `archive` and the populations hold f32 proxy errors.
    pub error_kind: ErrorKind,
    /// #256: the post-refit archive in exact f64, exactly as the run reported
    /// it. Absent in a mid-run checkpoint. A resume ignores it: the search
    /// continues from `archive`.
    pub final_archive: Option<Archive>,
    /// #256: the process that wrote the checkpoint. `None` for a file written
    /// before the identity was recorded.
    pub identity: Option<BuildIdentity>,
    /// #345: sha256 of the declared target spec the run used, or `None` for a
    /// run without one. A resume must present the same spec.
    pub target_spec: Option<String>,
    /// #1173: fingerprint of the resolved splits-table intervals, purge and
    /// embargo, or `None` for a run without `--split-table`. A resume must
    /// present the same intervals.
    pub split_intervals: Option<String>,
    /// #482: offspring scored up to this checkpoint, so a resumed run keeps
    /// counting. `0` for a file written before the count existed.
    pub candidates_evaluated: u64,
    /// #1166: the QD archive of a `--qd-policy` run, where it chooses parents,
    /// migration victims and restart aims. `None` for every other run, and for
    /// a `--qd-policy` file written before the archive was saved (a resume
    /// refuses that file).
    pub qd: Option<QdState>,
    /// #1348: the convergence tracker after the last observed generation, so a
    /// resume continues the readings of the run it continues. `None` for a file
    /// written before the tracker was saved (its readings restart at the resume).
    pub progress: Option<ProgressSnapshot>,
    /// #1450: the `--fit-accept fitness` totals up to this checkpoint, so a resume
    /// reports the whole run. `None` under `--fit-accept always`, and for a file
    /// written without the record (its counts restart at the resume).
    pub fit_accept: Option<crate::search::FitAcceptReport>,
    /// #1450: the file carries `books` records, so each member's `book` is the
    /// reading of the run and a resume keeps it where the re-scoring leaves the
    /// error unchanged.
    pub books_saved: bool,
}

/// The operators in [`Op::index`] order. The array index is exactly
/// `op.index()`.
const OP_BY_INDEX: [Op; Op::COUNT] = [
    Op::Const,
    Op::Input,
    Op::Neg,
    Op::Exp,
    Op::Ln,
    Op::Abs,
    Op::Sqrt,
    Op::Sin,
    Op::Cos,
    Op::Tan,
    Op::Sinh,
    Op::Cosh,
    Op::Tanh,
    Op::Logistic,
    Op::Step,
    Op::Gauss,
    Op::Square,
    Op::Cube,
    Op::Floor,
    Op::Ceil,
    Op::Round,
    Op::Sign,
    Op::Erf,
    Op::Erfc,
    Op::Asinh,
    Op::Acosh,
    Op::Atanh,
    Op::Add,
    Op::Sub,
    Op::Mul,
    Op::Div,
    Op::Pow,
    Op::Mod,
    Op::Min,
    Op::Max,
    Op::Atan2,
    Op::If,
    Op::Equal,
    Op::Less,
    Op::LessOrEqual,
    Op::Greater,
    Op::GreaterOrEqual,
    Op::And,
    Op::Or,
    Op::Xor,
    Op::Not,
    Op::Require,
    Op::Between,
    Op::Constrain,
    Op::Complexity,
    Op::Variables,
    Op::Constants,
    Op::Contains,
    Op::ContainsOp,
    Op::Agg(AggKind::Mean),
    Op::Agg(AggKind::Std),
    Op::Agg(AggKind::Median),
    Op::Agg(AggKind::Iqr),
    Op::Agg(AggKind::Sum),
    Op::Agg(AggKind::Min),
    Op::Agg(AggKind::Max),
    Op::Agg(AggKind::Count),
    Op::Custom0,
    Op::Custom1,
    Op::Custom2,
    Op::Custom3,
];

fn op_by_index(i: usize) -> Option<Op> {
    OP_BY_INDEX.get(i).copied()
}

/// Encode one tree exactly: `op_index val arity child...` (prefix order).
///
/// This is the inverse of [`decode_tree`] and preserves every bit of every
/// constant and input index. It is public so the round-trip contract can be
/// tested directly.
pub fn encode_tree(n: &Node) -> String {
    let mut out = String::new();
    write_tree(n, &mut out);
    out
}

fn write_tree(n: &Node, out: &mut String) {
    if !out.is_empty() {
        out.push(' ');
    }
    let _ = write!(
        out,
        "{} {} {}",
        n.op.index(),
        encode_f64(n.val),
        n.kids.len()
    );
    for k in &n.kids {
        write_tree(k, out);
    }
}

/// Decode a tree written by [`encode_tree`], checking every operator index and
/// every arity. Trailing tokens are an error, so a corrupt line cannot decode
/// into a plausible-looking tree.
///
/// The tree is subject to the same [`Limits`](crate::parse::Limits) as parsed
/// text: at most 4096 nodes and a root-to-leaf depth of 256 (issue #153).
pub fn decode_tree(text: &str) -> Result<Node, String> {
    decode_tree_with_limits(text, crate::parse::Limits::default())
}

/// [`decode_tree`] with explicit node and depth limits.
pub fn decode_tree_with_limits(
    text: &str,
    limits: crate::parse::Limits,
) -> Result<Node, String> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let mut pos = 0usize;
    let mut nodes = 0usize;
    let tree = parse_tree(&tokens, &mut pos, 1, &mut nodes, limits)?;
    if pos != tokens.len() {
        return Err(format!(
            "tree has {} trailing token(s) after the root",
            tokens.len() - pos
        ));
    }
    Ok(tree)
}

fn parse_tree(
    tokens: &[&str],
    pos: &mut usize,
    depth: usize,
    nodes: &mut usize,
    limits: crate::parse::Limits,
) -> Result<Node, String> {
    if depth > limits.depth {
        return Err(format!(
            "checkpoint tree depth {} exceeds the limit of {}",
            depth, limits.depth
        ));
    }
    *nodes += 1;
    if *nodes > limits.nodes {
        return Err(format!(
            "checkpoint tree has more than {} nodes",
            limits.nodes
        ));
    }
    let op_tok = next_token(tokens, pos, "operator index")?;
    let index: usize = op_tok
        .parse()
        .map_err(|_| format!("bad operator index '{}'", op_tok))?;
    let op = op_by_index(index).ok_or_else(|| {
        format!(
            "bad operator index {} (this build has {} operators, 0..={})",
            index,
            Op::COUNT,
            Op::COUNT - 1
        )
    })?;
    let val_tok = next_token(tokens, pos, "value")?;
    let val = decode_f64(val_tok)?;
    let arity_tok = next_token(tokens, pos, "arity")?;
    let arity: usize = arity_tok
        .parse()
        .map_err(|_| format!("bad arity '{}' for operator {}", arity_tok, op.symbol()))?;
    if arity != op.arity() {
        return Err(format!(
            "operator {} ({}) has arity {}, checkpoint says {}",
            index,
            op.symbol(),
            op.arity(),
            arity
        ));
    }
    let mut kids = Vec::with_capacity(arity);
    for _ in 0..arity {
        kids.push(parse_tree(tokens, pos, depth + 1, nodes, limits)?);
    }
    Ok(Node {
        op,
        val,
        kids,
        block: None,
    })
}

fn next_token<'a>(
    tokens: &[&'a str],
    pos: &mut usize,
    what: &str,
) -> Result<&'a str, String> {
    let token = tokens
        .get(*pos)
        .copied()
        .ok_or_else(|| format!("truncated tree: expected {}", what))?;
    *pos += 1;
    Ok(token)
}

/// #1082: a book signature as 16 hex digits, `-` for none.
fn encode_book(book: Option<crate::trading::BookSig>) -> String {
    book.map_or_else(|| "-".to_string(), |b| format!("{:016x}", b.get()))
}

fn decode_book(token: &str) -> Option<Option<crate::trading::BookSig>> {
    if token == "-" {
        return Some(None);
    }
    if token.len() != 16 {
        return None;
    }
    u64::from_str_radix(token, 16).ok().and_then(crate::trading::BookSig::new).map(Some)
}

pub(crate) fn encode_f64(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v == f64::INFINITY {
        "inf".to_string()
    } else if v == f64::NEG_INFINITY {
        "-inf".to_string()
    } else {
        // Rust's `Debug` for f64 is the shortest representation that parses
        // back to the identical bit pattern, including `-0.0`.
        format!("{:?}", v)
    }
}

pub(crate) fn decode_f64(s: &str) -> Result<f64, String> {
    match s {
        "NaN" => Ok(f64::NAN),
        "inf" => Ok(f64::INFINITY),
        "-inf" => Ok(f64::NEG_INFINITY),
        _ => s
            .parse::<f64>()
            .map_err(|_| format!("bad floating-point value '{}'", s)),
    }
}

/// Hash a sample with FNV-1a over its dimensions and every value's bit pattern.
///
/// Two samples have the same fingerprint exactly when they have the same shape
/// and the same stored `x`, `y` and weight bits. Row order matters, as it does
/// for the search.
pub fn fingerprint(s: &Sample) -> Fingerprint {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    fn mix(h: &mut u64, v: u64) {
        *h ^= v;
        *h = h.wrapping_mul(PRIME);
    }
    let mut h = OFFSET;
    mix(&mut h, s.x.len() as u64);
    mix(&mut h, s.y.len() as u64);
    mix(&mut h, s.w.len() as u64);
    for row in &s.x {
        mix(&mut h, row.len() as u64);
        for v in row {
            mix(&mut h, v.to_bits());
        }
    }
    for v in &s.y {
        mix(&mut h, v.to_bits());
    }
    // #15: extra targets are part of the data a checkpoint was fitted on.
    // Guarded so a single-output fingerprint stays byte-for-byte compatible.
    if !s.ys.is_empty() {
        mix(&mut h, s.ys.len() as u64);
        for col in &s.ys {
            mix(&mut h, col.len() as u64);
            for v in col {
                mix(&mut h, v.to_bits());
            }
        }
    }
    for v in &s.w {
        mix(&mut h, v.to_bits());
    }
    Fingerprint {
        rows: s.x.len(),
        hash: h,
    }
}

/// The canonical configuration text written into a checkpoint (issue #140).
///
/// This is the single source of truth for [`config_hash`]: both the writer and
/// the reader derive the hash from these exact bytes, so a field cannot be
/// saved without being hashed.
pub fn config_canonical(cfg: &Config) -> String {
    let mut out = String::new();
    write_config(cfg, &mut out);
    out
}

/// FNV-1a hash of the trajectory-relevant configuration.
///
/// `generations` is a budget, not a property of the trajectory (resuming may
/// raise it), so it is the one canonical line excluded from the hash.
pub fn config_hash(cfg: &Config) -> u64 {
    hash_config_text(&config_canonical(cfg))
}

/// Hash a canonical configuration block, excluding the `generations` budget
/// line (see [`config_hash`]) and the #733 calibration records, which a resume
/// checks against the resolved source instead.
pub fn hash_config_text(text: &str) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = OFFSET;
    for line in text.lines() {
        if line.starts_with("config generations ") || line.starts_with("config calibration_") {
            continue;
        }
        for &b in line.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(PRIME);
        }
        h ^= b'\n' as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}

impl Checkpoint {
    /// Serialise the checkpoint to the versioned text format.
    pub fn to_text(&self) -> String {
        self.to_text_with(self.target_spec.as_deref(), self.split_intervals.as_deref())
    }

    /// [`Checkpoint::to_text`] recording `target_spec` (the sha256 of the
    /// declared target spec of the writing run) instead of the stored one.
    pub fn to_text_for(&self, target_spec: Option<&str>) -> String {
        self.to_text_with(target_spec, None)
    }

    /// [`Checkpoint::to_text_for`] that also records the split intervals (#1173).
    pub fn to_text_with(&self, target_spec: Option<&str>, split_intervals: Option<&str>) -> String {
        let mut out = String::new();
        writeln!(out, "{}", FORMAT_LINE).unwrap();
        write_config(&self.config, &mut out);
        // #140: backend identity and the canonical config hash. Both are
        // optional on read so checkpoints written before this feature still
        // load; new checkpoints always carry them.
        writeln!(out, "backend {}", self.backend.as_str()).unwrap();
        writeln!(out, "config_hash {:016x}", self.config_hash).unwrap();

        writeln!(out, "generations {}", self.generations).unwrap();
        writeln!(out, "stopped_early {}", self.stopped_early).unwrap();
        writeln!(out, "best_prev {}", encode_f64(self.best_prev)).unwrap();
        writeln!(out, "no_improve {}", self.no_improve).unwrap();
        writeln!(out, "data train {} {}", self.train.rows, self.train.hash).unwrap();
        writeln!(out, "data test {} {}", self.test.rows, self.test.hash).unwrap();
        writeln!(out, "error_kind {}", self.error_kind.as_str()).unwrap();
        if let Some(id) = &self.identity {
            writeln!(out, "build version {}", id.version).unwrap();
            writeln!(out, "build commit {}", id.commit).unwrap();
            writeln!(out, "build binary_sha256 {}", id.binary_sha256).unwrap();
            writeln!(out, "build device {}", id.device).unwrap();
            writeln!(out, "build driver {}", id.driver).unwrap();
            writeln!(out, "build threads {}", id.threads).unwrap();
        }
        if let Some(sha) = target_spec {
            writeln!(out, "target_spec {}", sha).unwrap();
        }
        if let Some(fp) = split_intervals {
            writeln!(out, "split_intervals {}", fp).unwrap();
        }
        // #1207: the rule of the books that selection and re-selection price.
        writeln!(out, "book missing_score {}", crate::trading::MissingScore::default().name()).unwrap();
        writeln!(out, "candidates_evaluated {}", self.candidates_evaluated).unwrap();
        writeln!(out, "archive_hash {:016x}", self.archive.hash()).unwrap();
        writeln!(out, "archive {} {}", self.archive.items.len(), self.archive.cap).unwrap();
        for sol in &self.archive.items {
            writeln!(
                out,
                "sol {} {} {} {}",
                sol.complexity,
                encode_f64(sol.cost),
                encode_f64(sol.error),
                encode_tree(&sol.tree)
            )
            .unwrap();
        }
        if let Some(fin) = &self.final_archive {
            writeln!(out, "final {} {} {:016x}", fin.items.len(), fin.cap, fin.hash()).unwrap();
            for sol in &fin.items {
                writeln!(
                    out,
                    "fsol {} {} {} {}",
                    sol.complexity,
                    encode_f64(sol.cost),
                    encode_f64(sol.error),
                    encode_tree(&sol.tree)
                )
                .unwrap();
            }
        }

        let (words, idx) = self.main_rng.state();
        let mut line = format!("rng main {} ", idx);
        for (i, w) in words.iter().enumerate() {
            if i > 0 {
                line.push(' ');
            }
            let _ = write!(line, "{}", w);
        }
        writeln!(out, "{}", line).unwrap();

        for (i, isl) in self.islands.iter().enumerate() {
            writeln!(out, "island {} {}", i, self.stagnant.get(i).copied().unwrap_or(0)).unwrap();
            if let Some(stall) = &isl.stall {
                writeln!(
                    out,
                    "island_stall {} {} {} {:e}",
                    i, stall.since_improve, stall.isolated, stall.best_prev
                )
                .unwrap();
            }
            for sol in &isl.front {
                writeln!(
                    out,
                    "island_front {} {} {} {} {}",
                    i,
                    sol.complexity,
                    encode_f64(sol.cost),
                    encode_f64(sol.error),
                    encode_tree(&sol.tree)
                )
                .unwrap();
            }
            let (words, idx) = isl.rng.state();
            let mut line = format!("rng {} {} ", i, idx);
            for (j, w) in words.iter().enumerate() {
                if j > 0 {
                    line.push(' ');
                }
                let _ = write!(line, "{}", w);
            }
            writeln!(out, "{}", line).unwrap();
            if !isl.mix.is_empty() {
                let numbers: Vec<String> = isl.mix.encode().iter().map(|v| v.to_string()).collect();
                writeln!(out, "mix {} {}", i, numbers.join(" ")).unwrap();
            }
            for ind in &isl.population {
                writeln!(
                    out,
                    "ind {} {} {} {}",
                    i,
                    encode_f64(ind.error),
                    encode_f64(ind.complexity),
                    encode_tree(&ind.tree)
                )
                .unwrap();
            }
            if self.config.selection == crate::search::Selection::Afp {
                let ages: Vec<String> = isl.population.iter().map(|ind| ind.age.to_string()).collect();
                writeln!(out, "ages {} {}", i, ages.join(" ")).unwrap();
            }
            if self.config.same_book_guard || !self.config.fitness.is_metric() {
                let books: Vec<String> = isl.population.iter().map(|ind| encode_book(ind.book)).collect();
                writeln!(out, "books {} {}", i, books.join(" ")).unwrap();
            }
        }
        if let Some(q) = &self.qd {
            write_qd(q, &mut out); // #1166
        }
        if let Some(p) = &self.progress {
            write_progress(p, &mut out); // #1348
        }
        if let Some(report) = &self.fit_accept {
            write_fit_accept(report, &mut out); // #1450
        }
        out
    }

    /// Parse a checkpoint. Every failure mode is a descriptive `Err`.
    pub fn from_text(text: &str) -> Result<Checkpoint, String> {
        let mut lines = text.lines();
        let first = lines
            .next()
            .ok_or_else(|| "checkpoint is empty (expected 'rcsr-checkpoint v1')".to_string())?;
        if first != FORMAT_LINE {
            if first.starts_with("rcsr-checkpoint v") {
                return Err(format!(
                    "unsupported checkpoint version '{}'; this build reads '{}'",
                    first, FORMAT_LINE
                ));
            }
            return Err(format!(
                "not an rcsr checkpoint: expected first line '{}', got '{}'",
                FORMAT_LINE, first
            ));
        }

        let mut config_fields: BTreeMap<String, String> = BTreeMap::new();
        let mut backend = Backend::Unknown;
        let mut backend_seen = false;
        let mut stored_config_hash: Option<u64> = None;
        let mut generations: Option<usize> = None;
        let mut stopped_early: Option<bool> = None;
        let mut best_prev: Option<f64> = None;
        let mut no_improve: Option<usize> = None;
        let mut train: Option<Fingerprint> = None;
        let mut test: Option<Fingerprint> = None;
        let mut archive_header: Option<(usize, usize)> = None;
        let mut sols: Vec<Sol> = Vec::new();
        let mut island_stagnant: Vec<Option<usize>> = Vec::new();
        let mut island_stall: Vec<Option<IslandStall>> = Vec::new();
        let mut island_fronts: Vec<Vec<Sol>> = Vec::new();
        let mut island_rngs: Vec<Option<Mt>> = Vec::new();
        let mut island_mix: Vec<Option<crate::mix::MixWindow>> = Vec::new();
        let mut island_pops: Vec<Option<Vec<Individual>>> = Vec::new();
        let mut island_ages: Vec<Option<Vec<u32>>> = Vec::new();
        let mut island_books: Vec<Option<Vec<Option<crate::trading::BookSig>>>> = Vec::new();
        let mut main_rng: Option<Mt> = None;
        let mut error_kind: Option<ErrorKind> = None;
        let mut stored_archive_hash: Option<u64> = None;
        let mut build_fields: BTreeMap<String, String> = BTreeMap::new();
        let mut target_spec: Option<String> = None;
        let mut candidates_evaluated: Option<u64> = None;
        let mut split_intervals: Option<String> = None;
        let mut final_header: Option<(usize, usize, u64)> = None;
        let mut final_sols: Vec<Sol> = Vec::new();
        let mut qd = QdReader::default(); // #1166
        let mut fit_accept: Option<crate::search::FitAcceptReport> = None; // #1450
        let mut progress = ProgressReader::default(); // #1348

        for (lineno, line) in lines.enumerate() {
            let lineno = lineno + 2; // first line is line 1
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            match parts[0] {
                "config" => {
                    let rest = line
                        .strip_prefix("config ")
                        .ok_or_else(|| format!("line {}: malformed config record", lineno))?;
                    let (key, value) = rest.split_once(' ').ok_or_else(|| {
                        format!("line {}: config record '{}' has no value", lineno, key_hint(rest))
                    })?;
                    if config_fields
                        .insert(key.to_string(), value.trim().to_string())
                        .is_some()
                    {
                        return Err(format!("line {}: duplicate config field '{}'", lineno, key));
                    }
                }
                "backend" => {
                    if backend_seen {
                        return Err(format!("line {}: duplicate 'backend' record", lineno));
                    }
                    backend_seen = true;
                    let v = parts
                        .get(1)
                        .ok_or_else(|| format!("line {}: backend has no value", lineno))?;
                    backend = Backend::parse(v)
                        .map_err(|e| format!("line {}: {}", lineno, e))?;
                }
                "config_hash" => {
                    let v = parts
                        .get(1)
                        .ok_or_else(|| format!("line {}: config_hash has no value", lineno))?;
                    let h = u64::from_str_radix(v, 16)
                        .map_err(|_| format!("line {}: bad config_hash '{}'", lineno, v))?;
                    set_once(&mut stored_config_hash, h, "config_hash", lineno)?;
                }
                "generations" => {
                    set_once(
                        &mut generations,
                        parse_num::<usize>(&parts, 1, lineno, "generations")?,
                        "generations",
                        lineno,
                    )?;
                }
                "stopped_early" => {
                    let v = parts
                        .get(1)
                        .ok_or_else(|| format!("line {}: stopped_early has no value", lineno))?;
                    let b = match *v {
                        "true" => true,
                        "false" => false,
                        _ => {
                            return Err(format!(
                                "line {}: stopped_early must be true or false, got '{}'",
                                lineno, v
                            ))
                        }
                    };
                    set_once(&mut stopped_early, b, "stopped_early", lineno)?;
                }
                "best_prev" => {
                    let v = parts
                        .get(1)
                        .ok_or_else(|| format!("line {}: best_prev has no value", lineno))?;
                    set_once(&mut best_prev, decode_f64(v)?, "best_prev", lineno)?;
                }
                "no_improve" => {
                    set_once(
                        &mut no_improve,
                        parse_num::<usize>(&parts, 1, lineno, "no_improve")?,
                        "no_improve",
                        lineno,
                    )?;
                }
                "front_stable" => {
                    return Err(format!(
                        "line {}: the checkpoint was written with --stop-on front, which was removed (#464); it cannot be resumed",
                        lineno
                    ));
                }
                "data" => {
                    let kind = parts
                        .get(1)
                        .ok_or_else(|| format!("line {}: data record needs train|test", lineno))?;
                    let rows = parse_num::<usize>(&parts, 2, lineno, "data rows")?;
                    let hash = parse_num::<u64>(&parts, 3, lineno, "data hash")?;
                    let fp = Fingerprint { rows, hash };
                    match *kind {
                        "train" => set_once(&mut train, fp, "data train", lineno)?,
                        "test" => set_once(&mut test, fp, "data test", lineno)?,
                        other => {
                            return Err(format!(
                                "line {}: data record must be train or test, got '{}'",
                                lineno, other
                            ))
                        }
                    }
                }
                "archive" => {
                    let members = parse_num::<usize>(&parts, 1, lineno, "archive members")?;
                    let cap = parse_num::<usize>(&parts, 2, lineno, "archive cap")?;
                    if cap == 0 {
                        return Err(format!("line {}: archive cap must be at least 1", lineno));
                    }
                    set_once(&mut archive_header, (members, cap), "archive", lineno)?;
                }
                "error_kind" => {
                    let v = parts
                        .get(1)
                        .ok_or_else(|| format!("line {}: error_kind has no value", lineno))?;
                    let kind = ErrorKind::parse(v).map_err(|e| format!("line {}: {}", lineno, e))?;
                    set_once(&mut error_kind, kind, "error_kind", lineno)?;
                }
                "archive_hash" => {
                    let v = parts
                        .get(1)
                        .ok_or_else(|| format!("line {}: archive_hash has no value", lineno))?;
                    let h = u64::from_str_radix(v, 16)
                        .map_err(|_| format!("line {}: bad archive_hash '{}'", lineno, v))?;
                    set_once(&mut stored_archive_hash, h, "archive_hash", lineno)?;
                }
                "build" => {
                    let rest = line
                        .strip_prefix("build ")
                        .ok_or_else(|| format!("line {}: malformed build record", lineno))?;
                    let (key, value) = rest
                        .split_once(' ')
                        .ok_or_else(|| format!("line {}: build record '{}' has no value", lineno, key_hint(rest)))?;
                    if build_fields
                        .insert(key.to_string(), value.trim().to_string())
                        .is_some()
                    {
                        return Err(format!("line {}: duplicate build field '{}'", lineno, key));
                    }
                }
                "candidates_evaluated" => {
                    set_once(
                        &mut candidates_evaluated,
                        parse_num::<u64>(&parts, 1, lineno, "candidates_evaluated")?,
                        "candidates_evaluated",
                        lineno,
                    )?;
                }
                "target_spec" => {
                    let v = parts
                        .get(1)
                        .ok_or_else(|| format!("line {}: target_spec has no value", lineno))?;
                    set_once(&mut target_spec, v.to_string(), "target_spec", lineno)?;
                }
                "book" => {
                    if parts.get(1) != Some(&"missing_score") {
                        return Err(format!("line {}: unknown book record", lineno));
                    }
                    let v = parts.get(2).ok_or_else(|| format!("line {}: book missing_score has no value", lineno))?;
                    crate::trading::MissingScore::parse(v).map_err(|e| format!("line {}: book missing_score: {}", lineno, e))?;
                }
                "split_intervals" => {
                    let v = parts
                        .get(1)
                        .ok_or_else(|| format!("line {}: split_intervals has no value", lineno))?;
                    set_once(&mut split_intervals, v.to_string(), "split_intervals", lineno)?;
                }
                "final" => {
                    let members = parse_num::<usize>(&parts, 1, lineno, "final members")?;
                    let cap = parse_num::<usize>(&parts, 2, lineno, "final cap")?;
                    let hash = parts
                        .get(3)
                        .and_then(|v| u64::from_str_radix(v, 16).ok())
                        .ok_or_else(|| format!("line {}: bad final archive hash", lineno))?;
                    if cap == 0 {
                        return Err(format!("line {}: final cap must be at least 1", lineno));
                    }
                    set_once(&mut final_header, (members, cap, hash), "final", lineno)?;
                }
                "fsol" => {
                    if final_header.is_none() {
                        return Err(format!(
                            "line {}: fsol record before the final header",
                            lineno
                        ));
                    }
                    let complexity = parse_num::<usize>(&parts, 1, lineno, "fsol complexity")?;
                    let cost = parse_f64_at(&parts, 2, lineno, "fsol cost")?;
                    let error = parse_f64_at(&parts, 3, lineno, "fsol error")?;
                    let tree_text = parts.get(4..).filter(|t| !t.is_empty()).ok_or_else(|| {
                        format!("line {}: fsol record has no tree", lineno)
                    })?;
                    let tree = decode_tree(&tree_text.join(" "))
                        .map_err(|e| format!("line {}: {}", lineno, e))?;
                    final_sols.push(Sol { complexity, cost, error, tree });
                }
                "sol" => {
                    if archive_header.is_none() {
                        return Err(format!(
                            "line {}: sol record before the archive header",
                            lineno
                        ));
                    }
                    let complexity = parse_num::<usize>(&parts, 1, lineno, "sol complexity")?;
                    let cost = parse_f64_at(&parts, 2, lineno, "sol cost")?;
                    let error = parse_f64_at(&parts, 3, lineno, "sol error")?;
                    let tree_text = parts.get(4..).ok_or_else(|| {
                        format!("line {}: sol record has no tree", lineno)
                    })?;
                    if tree_text.is_empty() {
                        return Err(format!("line {}: sol record has no tree", lineno));
                    }
                    let tree = decode_tree(&tree_text.join(" "))
                        .map_err(|e| format!("line {}: {}", lineno, e))?;
                    sols.push(Sol {
                        complexity,
                        cost,
                        error,
                        tree,
                    });
                }
                "island" => {
                    let i = parse_num::<usize>(&parts, 1, lineno, "island index")?;
                    let stagnant = parse_num::<usize>(&parts, 2, lineno, "island stagnant")?;
                    set_slot(
                        &mut island_stagnant,
                        i,
                        stagnant,
                        "island",
                        lineno,
                    )?;
                }
                "island_stall" => {
                    let i = parse_num::<usize>(&parts, 1, lineno, "island_stall index")?;
                    let stall = IslandStall {
                        since_improve: parse_num::<usize>(&parts, 2, lineno, "island_stall since_improve")?,
                        isolated: parse_num::<usize>(&parts, 3, lineno, "island_stall isolated")?,
                        best_prev: parse_num::<f64>(&parts, 4, lineno, "island_stall best_prev")?,
                    };
                    set_slot(&mut island_stall, i, stall, "island_stall", lineno)?;
                }
                "island_front" => {
                    let i = parse_num::<usize>(&parts, 1, lineno, "island_front index")?;
                    let complexity = parse_num::<usize>(&parts, 2, lineno, "island_front complexity")?;
                    let cost = parse_f64_at(&parts, 3, lineno, "island_front cost")?;
                    let error = parse_f64_at(&parts, 4, lineno, "island_front error")?;
                    let tree_text = parts
                        .get(5..)
                        .filter(|t| !t.is_empty())
                        .ok_or_else(|| format!("line {}: island_front record has no tree", lineno))?;
                    let tree = decode_tree(&tree_text.join(" ")).map_err(|e| format!("line {}: {}", lineno, e))?;
                    if island_fronts.len() <= i {
                        island_fronts.resize(i + 1, Vec::new());
                    }
                    island_fronts[i].push(Sol { complexity, cost, error, tree });
                }
                "rng" => {
                    let target = parts
                        .get(1)
                        .ok_or_else(|| format!("line {}: rng record has no target", lineno))?;
                    let idx = parse_num::<usize>(&parts, 2, lineno, "rng index")?;
                    if idx > STATE_WORDS {
                        return Err(format!(
                            "line {}: rng index {} is outside 0..={}",
                            lineno, idx, STATE_WORDS
                        ));
                    }
                    let values = &parts[3.min(parts.len())..];
                    if values.len() != STATE_WORDS {
                        return Err(format!(
                            "line {}: rng record has {} state words, expected {}",
                            lineno,
                            values.len(),
                            STATE_WORDS
                        ));
                    }
                    let mut words = [0u32; STATE_WORDS];
                    for (k, v) in values.iter().enumerate() {
                        words[k] = v
                            .parse()
                            .map_err(|_| format!("line {}: bad rng word '{}'", lineno, v))?;
                    }
                    let rng = Mt::from_state(words, idx);
                    if *target == "main" {
                        if main_rng.is_some() {
                            return Err(format!("line {}: duplicate main rng record", lineno));
                        }
                        main_rng = Some(rng);
                    } else {
                        let i: usize = target.parse().map_err(|_| {
                            format!("line {}: rng target must be 'main' or an island index, got '{}'", lineno, target)
                        })?;
                        set_slot(&mut island_rngs, i, rng, "rng", lineno)?;
                    }
                }
                "mix" => {
                    let i = parse_num::<usize>(&parts, 1, lineno, "mix island")?;
                    let mut values = Vec::new();
                    for k in 2..parts.len() {
                        values.push(parse_num::<u64>(&parts, k, lineno, "mix count")?);
                    }
                    let window = crate::mix::MixWindow::decode(&values)
                        .map_err(|e| format!("line {}: {}", lineno, e))?;
                    set_slot(&mut island_mix, i, window, "mix", lineno)?;
                }
                "ind" => {
                    let i = parse_num::<usize>(&parts, 1, lineno, "ind island")?;
                    let error = parse_f64_at(&parts, 2, lineno, "ind error")?;
                    let complexity = parse_f64_at(&parts, 3, lineno, "ind complexity")?;
                    let tree_text = parts
                        .get(4..)
                        .ok_or_else(|| format!("line {}: ind record has no tree", lineno))?;
                    if tree_text.is_empty() {
                        return Err(format!("line {}: ind record has no tree", lineno));
                    }
                    let tree = decode_tree(&tree_text.join(" "))
                        .map_err(|e| format!("line {}: {}", lineno, e))?;
                    if island_pops.len() <= i {
                        island_pops.resize_with(i + 1, || None);
                    }
                    island_pops[i]
                        .get_or_insert_with(Vec::new)
                        .push(Individual {
                            tree,
                            error,
                            complexity,
                            age: 0,
                            book: None,
                        });
                }
                "ages" => {
                    let i = parse_num::<usize>(&parts, 1, lineno, "ages island")?;
                    let mut ages = Vec::with_capacity(parts.len().saturating_sub(2));
                    for k in 2..parts.len() {
                        ages.push(parse_num::<u32>(&parts, k, lineno, "ages value")?);
                    }
                    if island_ages.len() <= i {
                        island_ages.resize_with(i + 1, || None);
                    }
                    if island_ages[i].replace(ages).is_some() {
                        return Err(format!("line {}: duplicate ages record for island {}", lineno, i));
                    }
                }
                "books" => {
                    let i = parse_num::<usize>(&parts, 1, lineno, "books island")?;
                    let mut books = Vec::with_capacity(parts.len().saturating_sub(2));
                    for token in parts.iter().skip(2) {
                        books.push(
                            decode_book(token)
                                .ok_or_else(|| format!("line {}: books value '{}' is not 16 hex digits or -", lineno, token))?,
                        );
                    }
                    if island_books.len() <= i {
                        island_books.resize_with(i + 1, || None);
                    }
                    if island_books[i].replace(books).is_some() {
                        return Err(format!("line {}: duplicate books record for island {}", lineno, i));
                    }
                }
                "fit_accept" => {
                    if let Some(report) = parse_fit_accept(&parts, lineno)? {
                        if fit_accept.replace(report).is_some() {
                            return Err(format!("line {}: duplicate fit_accept record", lineno));
                        }
                    }
                }
                other if other.starts_with("qd_") => qd.record(&parts, lineno)?, // #1166
                other if other == "progress" || other.starts_with("progress_") => progress.record(&parts, lineno)?, // #1348
                other => {
                    return Err(format!(
                        "line {}: unknown checkpoint record '{}'",
                        lineno, other
                    ));
                }
            }
        }

        let config = build_config(&config_fields)?;
        let qd = qd.finish(config.qd_policy)?; // #1166
        let progress = progress.finish()?; // #1348
        let refit_band_unknown = !config_fields.contains_key("refit_band");
        let calibration_record = config_fields.get("calibration_source").map(|s| CalibrationRecord {
            source: s.clone(),
            sha256: config_fields.get("calibration_sha256").cloned(),
        });
        let computed_hash = if refit_band_unknown {
            let text = config_canonical(&config);
            let legacy: String = text
                .lines()
                .filter(|l| !l.starts_with("config refit_band "))
                .map(|l| format!("{l}\n"))
                .collect();
            hash_config_text(&legacy)
        } else {
            config_hash(&config)
        };
        if let Some(stored) = stored_config_hash {
            if stored != computed_hash {
                return Err(format!(
                    "checkpoint config_hash mismatch: file says {:016x}, the saved \
                     configuration hashes to {:016x}; the checkpoint was modified or \
                     was written by a build whose configuration encoding differs",
                    stored, computed_hash
                ));
            }
        }
        let generations = generations
            .ok_or_else(|| "checkpoint is incomplete: missing 'generations'".to_string())?;
        let stopped_early = stopped_early
            .ok_or_else(|| "checkpoint is incomplete: missing 'stopped_early'".to_string())?;
        let best_prev = best_prev
            .ok_or_else(|| "checkpoint is incomplete: missing 'best_prev'".to_string())?;
        let no_improve = no_improve
            .ok_or_else(|| "checkpoint is incomplete: missing 'no_improve'".to_string())?;
        let train = train.ok_or_else(|| "checkpoint is incomplete: missing 'data train'".to_string())?;
        let test = test.ok_or_else(|| "checkpoint is incomplete: missing 'data test'".to_string())?;
        let (members, cap) = archive_header
            .ok_or_else(|| "checkpoint is incomplete: missing 'archive' header".to_string())?;
        if sols.len() != members {
            return Err(format!(
                "checkpoint is truncated or inconsistent: archive header says {} member(s), found {}",
                members,
                sols.len()
            ));
        }
        if generations > config.generations {
            return Err(format!(
                "checkpoint is inconsistent: {} generations completed but the saved budget is {}",
                generations, config.generations
            ));
        }

        let books_saved = island_books.iter().any(Option::is_some); // #1450
        let expected_islands = config.islands.max(1);
        let mut islands = Vec::with_capacity(expected_islands);
        let mut stagnant = Vec::with_capacity(expected_islands);
        for i in 0..expected_islands {
            let rng = island_rngs
                .get_mut(i)
                .and_then(|s| s.take())
                .ok_or_else(|| format!("checkpoint is incomplete: island {} has no rng state", i))?;
            let mut population = island_pops
                .get_mut(i)
                .and_then(|s| s.take())
                .ok_or_else(|| format!("checkpoint is incomplete: island {} has no population", i))?;
            match island_ages.get_mut(i).and_then(|s| s.take()) {
                Some(ages) if ages.len() == population.len() => {
                    for (ind, age) in population.iter_mut().zip(ages) {
                        ind.age = age;
                    }
                }
                Some(ages) => {
                    return Err(format!(
                        "checkpoint is inconsistent: island {} has {} age(s) for {} individual(s)",
                        i,
                        ages.len(),
                        population.len()
                    ));
                }
                None if config.selection == crate::search::Selection::Afp => {
                    return Err(format!("checkpoint is incomplete: island {} has no ages", i));
                }
                None => {}
            }
            // #1082: the guard draws its tournaments from these signatures.
            match island_books.get_mut(i).and_then(|s| s.take()) {
                Some(books) if books.len() == population.len() => {
                    for (ind, book) in population.iter_mut().zip(books) {
                        ind.book = book;
                    }
                }
                Some(books) => {
                    return Err(format!(
                        "checkpoint is inconsistent: island {} has {} book signature(s) for {} individual(s)",
                        i,
                        books.len(),
                        population.len()
                    ));
                }
                None if config.same_book_guard => {
                    return Err(format!("checkpoint is incomplete: island {} has no books record", i));
                }
                None => {}
            }
            if population.len() != config.pop {
                return Err(format!(
                    "checkpoint is inconsistent: island {} has {} individual(s), saved pop is {}",
                    i,
                    population.len(),
                    config.pop
                ));
            }
            let st = island_stagnant
                .get_mut(i)
                .and_then(|s| s.take())
                .ok_or_else(|| format!("checkpoint is incomplete: island {} has no counter", i))?;
            let mix = island_mix.get_mut(i).and_then(|s| s.take()).unwrap_or_default();
            let stall = island_stall.get_mut(i).and_then(|s| s.take());
            match (config.restart_policy, stall.is_some()) {
                (crate::search::RestartPolicy::Island, false) => {
                    return Err(
                        "checkpoint has no island_stall records; it was written under --restart-policy archive"
                            .to_string(),
                    );
                }
                (crate::search::RestartPolicy::Archive, true) => {
                    return Err(
                        "checkpoint has island_stall records; it was written under --restart-policy island"
                            .to_string(),
                    );
                }
                _ => {}
            }
            let front = island_fronts.get_mut(i).map(std::mem::take).unwrap_or_default();
            if !front.is_empty() && config.front_scope != crate::search::FrontScope::Island {
                return Err(
                    "checkpoint has island_front records; it was written under --front-scope island".to_string(),
                );
            }
            islands.push(IslandState { rng, population, mix, stall, front });
            stagnant.push(st);
        }
        if island_rngs.iter().skip(expected_islands).any(|s| s.is_some())
            || island_pops.iter().skip(expected_islands).any(|s| s.is_some())
            || island_stagnant.iter().skip(expected_islands).any(|s| s.is_some())
            || island_stall.iter().skip(expected_islands).any(|s| s.is_some())
            || island_fronts.iter().skip(expected_islands).any(|f| !f.is_empty())
        {
            return Err(format!(
                "checkpoint has records for more than the saved {} island(s)",
                expected_islands
            ));
        }
        let main_rng =
            main_rng.ok_or_else(|| "checkpoint is incomplete: missing main rng state".to_string())?;

        let mut archive = Archive::new(cap);
        archive.items = sols;
        if let Some(stored) = stored_archive_hash {
            if stored != archive.hash() {
                return Err(format!(
                    "checkpoint is corrupt: archive_hash {:016x} but the stored members hash to {:016x}",
                    stored,
                    archive.hash()
                ));
            }
        }
        let final_archive = match final_header {
            Some((members, fcap, hash)) => {
                if final_sols.len() != members {
                    return Err(format!(
                        "checkpoint is truncated or inconsistent: final header says {} member(s), found {}",
                        members,
                        final_sols.len()
                    ));
                }
                let mut fin = Archive::new(fcap);
                fin.items = final_sols;
                if fin.hash() != hash {
                    return Err(format!(
                        "checkpoint is corrupt: final archive hash {:016x} but the stored members hash to {:016x}",
                        hash,
                        fin.hash()
                    ));
                }
                Some(fin)
            }
            None => None,
        };
        let identity = if build_fields.is_empty() {
            None
        } else {
            let field = |k: &str| -> Result<String, String> {
                build_fields
                    .get(k)
                    .cloned()
                    .ok_or_else(|| format!("checkpoint is incomplete: missing 'build {}'", k))
            };
            Some(BuildIdentity {
                version: field("version")?,
                commit: field("commit")?,
                binary_sha256: field("binary_sha256")?,
                device: field("device")?,
                driver: field("driver")?,
                threads: field("threads")?
                    .parse()
                    .map_err(|_| "checkpoint has a bad 'build threads' value".to_string())?,
            })
        };
        Ok(Checkpoint {
            target_spec,
            split_intervals,
            candidates_evaluated: candidates_evaluated.unwrap_or(0),
            config,
            backend,
            process_backend: None,
            config_hash: computed_hash,
            refit_band_unknown,
            calibration_record,
            generations,
            stopped_early,
            best_prev,
            no_improve,
            train,
            test,
            archive,
            islands,
            stagnant,
            main_rng,
            error_kind: error_kind.unwrap_or(ErrorKind::Unknown),
            final_archive,
            identity,
            qd,
            progress,
            fit_accept,
            books_saved,
        })
    }

    /// Read and parse a checkpoint file.
    pub fn load(path: impl AsRef<Path>) -> Result<Checkpoint, String> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|e| {
            format!(
                "cannot read checkpoint '{}': {}",
                path.display(),
                e
            )
        })?;
        Checkpoint::from_text(&text)
            .map_err(|e| format!("invalid checkpoint '{}': {}", path.display(), e))
    }

    /// Write the checkpoint atomically (temp file + fsync + rename).
    ///
    /// The previous good generation is retained as `<path>.prev`.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        self.save_with_fault(path, crate::atomic::Fault::None)
    }

    /// [`Checkpoint::save`] recording the target spec sha256 of the running
    /// process (#345).
    pub fn save_for(
        &self,
        path: impl AsRef<Path>,
        target_spec: Option<&str>,
    ) -> Result<(), String> {
        let path = path.as_ref();
        let text = self.to_text_for(target_spec);
        crate::atomic::write_atomic(path, text.as_bytes(), crate::atomic::Fault::None)
            .map_err(|e| format!("cannot write checkpoint '{}': {}", path.display(), e))
    }

    /// [`Checkpoint::save_for`] that also records the split intervals (#1173).
    pub fn save_with_split(&self, path: impl AsRef<Path>, target_spec: Option<&str>, split_intervals: Option<&str>) -> Result<(), String> {
        let path = path.as_ref();
        let text = self.to_text_with(target_spec, split_intervals);
        crate::atomic::write_atomic(path, text.as_bytes(), crate::atomic::Fault::None)
            .map_err(|e| format!("cannot write checkpoint '{}': {}", path.display(), e))
    }

    /// #1173: refuse a resume under other split intervals; `None` is a run
    /// without `--split-table`.
    pub fn check_split_intervals(&self, current: Option<&str>) -> Result<(), String> {
        if self.split_intervals.as_deref() == current {
            return Ok(());
        }
        Err(format!(
            "checkpoint split intervals mismatch: saved {}, this run {}; refusing to resume a search under other --split-table intervals, purge or embargo",
            self.split_intervals.as_deref().unwrap_or("none"),
            current.unwrap_or("none")
        ))
    }

    /// [`Checkpoint::save`] with a deliberate fault, for the crash-safety test.
    pub fn save_with_fault(
        &self,
        path: impl AsRef<Path>,
        fault: crate::atomic::Fault,
    ) -> Result<(), String> {
        let path = path.as_ref();
        let text = self.to_text();
        crate::atomic::write_atomic(path, text.as_bytes(), fault)
            .map_err(|e| format!("cannot write checkpoint '{}': {}", path.display(), e))
    }

    /// Refuse a resume onto a different backend unless the caller explicitly
    /// allows the change (issue #140).
    pub fn check_backend(&self, current: Backend, allow_change: bool) -> Result<(), String> {
        if self.backend == Backend::Unknown {
            // A checkpoint from before #140 cannot be checked; resuming is not
            // silently reinterpreted, because the backend is simply unknown.
            return Ok(());
        }
        if self.backend != current && !allow_change {
            return Err(format!(
                "checkpoint backend mismatch: saved run used '{}', this run uses '{}'; \
                 pass --allow-backend-change to resume across backends (the trajectory \
                 and reported errors will differ)",
                self.backend.as_str(),
                current.as_str()
            ));
        }
        Ok(())
    }

    /// Refuse a resume under a different binary, commit, version, device or
    /// driver unless the caller explicitly allows it (#256). A different CPU
    /// count is reported by the caller and never refused (#860). A checkpoint
    /// written before the identity was recorded cannot be checked.
    pub fn check_identity(
        &self,
        current: &BuildIdentity,
        allow_change: bool,
    ) -> Result<(), String> {
        let Some(saved) = &self.identity else {
            return Ok(());
        };
        let diff = saved.refusing_differences(current);
        if diff.is_empty() || allow_change {
            return Ok(());
        }
        Err(format!(
            "checkpoint build identity mismatch ({}); pass --allow-build-change to \
             resume under a different binary or device (the trajectory may differ)",
            diff.join("; ")
        ))
    }

    /// #345: refuse a resume under a different declared target spec. `current`
    /// is the sha256 of this run's spec, or `None` without one. Both hashes
    /// are named; an absent spec reads as `none`.
    pub fn check_target_spec(&self, current: Option<&str>) -> Result<(), String> {
        if self.target_spec.as_deref() == current {
            return Ok(());
        }
        Err(format!(
            "checkpoint target spec mismatch: saved sha256 {}, this run {}; refusing to \
             resume a search under a different target spec",
            self.target_spec.as_deref().unwrap_or("none"),
            current.unwrap_or("none")
        ))
    }

    /// Refuse a resume onto data other than the data that produced this state.
    pub fn check_data(&self, train: &Sample, test: &Sample) -> Result<(), String> {
        check_fingerprint("training", &self.train, train)?;
        check_fingerprint("test", &self.test, test)
    }
}

fn check_fingerprint(kind: &str, saved: &Fingerprint, sample: &Sample) -> Result<(), String> {
    let now = fingerprint(sample);
    if now != *saved {
        return Err(format!(
            "checkpoint {} data mismatch: saved {} row(s) with fingerprint {:016x}, \
             current data has {} row(s) with fingerprint {:016x}; refusing to resume \
             a search on different data",
            kind, saved.rows, saved.hash, now.rows, now.hash
        ));
    }
    Ok(())
}

fn key_hint(rest: &str) -> &str {
    rest.split_whitespace().next().unwrap_or(rest)
}

fn set_once<T>(
    slot: &mut Option<T>,
    value: T,
    what: &str,
    lineno: usize,
) -> Result<(), String> {
    if slot.is_some() {
        return Err(format!("line {}: duplicate '{}' record", lineno, what));
    }
    *slot = Some(value);
    Ok(())
}

fn set_slot<T>(
    slots: &mut Vec<Option<T>>,
    index: usize,
    value: T,
    what: &str,
    lineno: usize,
) -> Result<(), String> {
    if slots.len() <= index {
        slots.resize_with(index + 1, || None);
    }
    if slots[index].is_some() {
        return Err(format!(
            "line {}: duplicate {} record for index {}",
            lineno, what, index
        ));
    }
    slots[index] = Some(value);
    Ok(())
}

fn parse_num<T: std::str::FromStr>(
    parts: &[&str],
    at: usize,
    lineno: usize,
    what: &str,
) -> Result<T, String> {
    let raw = parts
        .get(at)
        .ok_or_else(|| format!("line {}: {} is missing", lineno, what))?;
    raw.parse()
        .map_err(|_| format!("line {}: bad {} '{}'", lineno, what, raw))
}

fn parse_f64_at(
    parts: &[&str],
    at: usize,
    lineno: usize,
    what: &str,
) -> Result<f64, String> {
    let raw = parts
        .get(at)
        .ok_or_else(|| format!("line {}: {} is missing", lineno, what))?;
    decode_f64(raw).map_err(|e| format!("line {}: {}: {}", lineno, what, e))
}

fn required<'a>(fields: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str, String> {
    fields.get(key).map(|s| s.as_str()).ok_or_else(|| {
        format!(
            "checkpoint is incomplete: missing config field '{}'",
            key
        )
    })
}

fn build_config(fields: &BTreeMap<String, String>) -> Result<Config, String> {
    const KEYS: &[&str] = &[
        "generations",
        "islands",
        "pop",
        "max_complexity",
        "complexity.op_costs",
        "complexity.var_weight",
        "complexity.const_weight",
        "complexity.depth_weight",
        "metric",
        "seed",
        "ops",
        "init_depth",
        "fit_iters",
        "time_budget",
        "predictor_samples",
    ];
    // #25: optional so a checkpoint written before units existed still loads,
    // and so a units-free run writes exactly the old checkpoint bytes.
    // #85: `fit_samples` is optional for the same reason: missing means 0 (off),
    // which is byte-identical to a checkpoint written before screening existed.
    const OPTIONAL_KEYS: &[&str] = &[
        "units",
        "units.target",
        "require_dimensions",
        "fit_samples",
        "fit_strategy",  // #116: missing means `exact`
        "fit_admission", // #223: missing means `screened`
        "fit_polish",    // #496: missing means `f64`
        "fit_max_iters", // #1042: missing means `4 * fit_iters`
        "fit_irls",      // #611: missing means `nested`
        "fitness",       // #480: missing means `metric`
        "fit_rows",      // #116: missing means 0 (off)
        "fit_fallback_max", // #255: missing means the default bound
        "refit_band",       // #495: missing means unknown, a resume must name the band
        "calibration_source", // #733: missing means unknown, a resume must name the source
        "calibration_sha256", // #733
        "qd_bins",       // #120
        "qd_cell_cap",   // #120
        "qd_cvt",        // #120
        "qd_policy",     // #120
        "qd_control",    // #120
    ];
    for key in KEYS {
        required(fields, key)?;
    }
    // #1083: the table rows carry their own required and optional keys.
    for row in crate::settings::rows().filter(|r| r.required()) {
        required(fields, row.key())?;
    }
    let extras: Vec<&str> = fields
        .keys()
        .map(|s| s.as_str())
        .filter(|k| !KEYS.contains(k) && !OPTIONAL_KEYS.contains(k) && crate::settings::find_key(k).is_none())
        .collect();
    if extras.contains(&"linear_scaling") {
        return Err(
            "checkpoint was written with --linear-scaling, which was removed (#470); it cannot be resumed"
                .to_string(),
        );
    }
    if extras.contains(&"tree_arity") {
        return Err(
            "checkpoint was written with --tree-arity balanced, which was removed (#471); it cannot be resumed"
                .to_string(),
        );
    }
    if extras.contains(&"patience_tol") || extras.contains(&"stop_front") {
        return Err(
            "checkpoint was written with --patience-tol or --stop-on front, which were removed (#464); it cannot be resumed"
                .to_string(),
        );
    }
    if !extras.is_empty() {
        return Err(format!(
            "checkpoint has unknown config field(s): {}",
            extras.join(", ")
        ));
    }

    let num_usize = |key: &str| -> Result<usize, String> {
        required(fields, key)?
            .parse()
            .map_err(|_| format!("bad config value for '{}': '{}'", key, required(fields, key).unwrap()))
    };
    let num_u32 = |key: &str| -> Result<u32, String> {
        required(fields, key)?
            .parse()
            .map_err(|_| format!("bad config value for '{}': '{}'", key, required(fields, key).unwrap()))
    };
    let num_f64 = |key: &str| -> Result<f64, String> {
        decode_f64(required(fields, key)?)
    };

    let metric = Metric::parse_opt(required(fields, "metric")?)
        .ok_or_else(|| format!("unknown metric '{}' in checkpoint", required(fields, "metric").unwrap()))?;

    let mut model = ComplexityModel::default();
    let costs: Vec<&str> = required(fields, "complexity.op_costs")?
        .split_whitespace()
        .collect();
    if costs.len() != Op::COUNT {
        return Err(format!(
            "config 'complexity.op_costs' has {} value(s), expected {}",
            costs.len(),
            Op::COUNT
        ));
    }
    for (i, raw) in costs.iter().enumerate() {
        let cost = decode_f64(raw)
            .map_err(|e| format!("bad op cost at index {}: {}", i, e))?;
        if !cost.is_finite() || cost <= 0.0 {
            return Err(format!(
                "op cost at index {} must be positive and finite, got '{}'",
                i, raw
            ));
        }
        model.set_op_cost(OP_BY_INDEX[i], cost);
    }
    let var = num_f64("complexity.var_weight")?;
    let con = num_f64("complexity.const_weight")?;
    let depth = num_f64("complexity.depth_weight")?;
    let spec = format!(
        "var={},const={},depth={}",
        encode_f64(var),
        encode_f64(con),
        encode_f64(depth)
    );
    model
        .apply_weights(&spec)
        .map_err(|e| format!("bad complexity weights in checkpoint: {}", e))?;

    let mut ops = Vec::new();
    let ops_text = required(fields, "ops")?;
    if !ops_text.is_empty() {
        for raw in ops_text.split(',') {
            let index: usize = raw
                .parse()
                .map_err(|_| format!("bad operator index '{}' in config 'ops'", raw))?;
            let op = op_by_index(index).ok_or_else(|| {
                format!(
                    "bad operator index {} in config 'ops' (0..={})",
                    index,
                    Op::COUNT - 1
                )
            })?;
            ops.push(op);
        }
    }
    if ops.is_empty() {
        return Err("config 'ops' is empty; the search needs at least one operator".to_string());
    }

    let time_budget = match required(fields, "time_budget")? {
        "none" => None,
        raw => Some(
            decode_f64(raw).map_err(|e| format!("bad config value for 'time_budget': {}", e))?,
        ),
    };
    let predictor_samples = match required(fields, "predictor_samples")? {
        "none" => None,
        raw => Some(
            raw.parse()
                .map_err(|_| format!("bad config value for 'predictor_samples': '{}'", raw))?,
        ),
    };
    if matches!(predictor_samples, Some(n) if n < 2) {
        return Err(format!(
            "config 'predictor_samples' must be none or at least 2, got {:?}",
            predictor_samples
        ));
    }
    // #85: missing means off. A present value must be 0 or at least 2, matching
    // the CLI; 1 cannot define a screening subset.
    let fit_samples = match fields.get("fit_samples").map(|s| s.as_str()) {
        None => 0,
        Some(raw) => {
            let n: usize = raw
                .parse()
                .map_err(|_| format!("bad config value for 'fit_samples': '{}'", raw))?;
            if n == 1 {
                return Err(
                    "config 'fit_samples' must be 0 (off) or at least 2, got 1".to_string(),
                );
            }
            n
        }
    };

    // #116: fit-only row screening; missing means off.
    let fit_rows = match fields.get("fit_rows").map(|s| s.as_str()) {
        None => 0,
        Some(raw) => {
            let n: usize = raw
                .parse()
                .map_err(|_| format!("bad config value for 'fit_rows': '{}'", raw))?;
            if n == 1 {
                return Err("config 'fit_rows' must be 0 (off) or at least 2, got 1".to_string());
            }
            n
        }
    };

    // #25: optional fields. Missing means "no units, no filter", which is
    // bit-identical to a checkpoint written before this feature existed.
    if fields.contains_key("units.target") && !fields.contains_key("units") {
        return Err(
            "checkpoint has 'units.target' without 'units'; both or neither are expected"
                .to_string(),
        );
    }
    let units = match fields.get("units").map(|s| s.as_str()) {
        None | Some("none") => None,
        Some(raw) => {
            let vars = Units::decode_vars(raw)
                .map_err(|e| format!("bad config value for 'units': {}", e))?;
            let target = Unit::parse(
                fields
                    .get("units.target")
                    .ok_or_else(|| "checkpoint has 'units' without 'units.target'".to_string())?,
            )
            .map_err(|e| format!("bad config value for 'units.target': {}", e))?;
            Some(Units::new(vars, target))
        }
    };
    let require_dimensions = match fields.get("require_dimensions").map(|s| s.as_str()) {
        None | Some("false") => false,
        Some("true") => true,
        Some(other) => {
            return Err(format!(
                "config 'require_dimensions' must be true or false, got '{}'",
                other
            ))
        }
    };
    // #116: missing means `exact`, byte-identical to a checkpoint written
    // before the solver portfolio existed.
    let fit_strategy = match fields.get("fit_strategy").map(|s| s.as_str()) {
        None => crate::fit::FitStrategy::Exact,
        Some(raw) => crate::fit::FitStrategy::parse(raw).ok_or_else(|| {
            format!(
                "config 'fit_strategy' must be exact, auto, linear, varpro, stream or gpu, got '{}'",
                raw
            )
        })?,
    };
    let fit_admission = match fields.get("fit_admission").map(|s| s.as_str()) {
        None => crate::fit::FitAdmission::Screened,
        Some(raw) => crate::fit::FitAdmission::parse(raw).ok_or_else(|| {
            format!("config 'fit_admission' must be screened or all, got '{}'", raw)
        })?,
    };
    let fit_polish = match fields.get("fit_polish").map(|s| s.as_str()) {
        None => crate::fit::FitPolish::F64,
        Some(raw) => crate::fit::FitPolish::parse(raw).ok_or_else(|| {
            format!("config 'fit_polish' must be f64, f32 or off, got '{}'", raw)
        })?,
    };
    // #1042: `0` (also when missing) means `4 * fit_iters`.
    let fit_max_iters = match fields.get("fit_max_iters") {
        None => 0,
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| format!("bad config value for 'fit_max_iters': '{}'", raw))?,
    };
    let fit_irls = match fields.get("fit_irls").map(|s| s.as_str()) {
        None => crate::fit::FitIrls::Nested,
        Some(raw) => crate::fit::FitIrls::parse(raw).ok_or_else(|| {
            format!("config 'fit_irls' must be nested, reweighted or reweighted-final, got '{}'", raw)
        })?,
    };
    if require_dimensions && units.is_none() {
        return Err(
            "config 'require_dimensions' is true but 'units' is none; \
             the filter needs declared units"
                .to_string(),
        );
    }
    // #120: absent means the QD layer was off.
    let qd_bins = match fields.get("qd_bins") {
        None => 0,
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| format!("bad config value for 'qd_bins': '{}'", raw))?,
    };
    let qd_cell_cap = match fields.get("qd_cell_cap") {
        None => 4,
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| format!("bad config value for 'qd_cell_cap': '{}'", raw))?,
    };
    if qd_cell_cap == 0 {
        return Err("config 'qd_cell_cap' must be at least 1".to_string());
    }
    let qd_cvt = match fields.get("qd_cvt").map(|s| s.as_str()) {
        None => false,
        Some("true") => true,
        Some("false") => false,
        Some(raw) => return Err(format!("config 'qd_cvt' must be true or false, got '{}'", raw)),
    };
    let qd_policy = match fields.get("qd_policy").map(|s| s.as_str()) {
        None => false,
        Some("true") => true,
        Some("false") => false,
        Some(raw) => {
            return Err(format!(
                "config 'qd_policy' must be true or false, got '{}'",
                raw
            ))
        }
    };
    let qd_control = match fields.get("qd_control") {
        None => 0,
        Some(raw) => raw
            .parse::<u8>()
            .map_err(|_| format!("bad config value for 'qd_control': '{}'", raw))?,
    };
    if qd_control > 2 {
        return Err(format!(
            "config 'qd_control' must be 0, 1 or 2, got {}",
            qd_control
        ));
    }
    // #255: absent means the default bound, matching checkpoints written
    // before the fallback batch was bounded and parallel.
    let fit_fallback_max = match fields.get("fit_fallback_max") {
        None => crate::search::DEFAULT_FIT_FALLBACK_MAX,
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| format!("bad config value for 'fit_fallback_max': '{}'", raw))?,
    };
    // #495: absent means unknown; the loader flags it and keeps the default.
    let refit_band = match fields.get("refit_band") {
        None => crate::search::DEFAULT_REFIT_BAND,
        Some(raw) => decode_f64(raw)
            .ok()
            .filter(|v| *v >= 0.0)
            .ok_or_else(|| format!("bad config value for 'refit_band': '{}'", raw))?,
    };
    // #480: absent means the metric fitness.
    let fitness = match fields.get("fitness").map(|s| s.as_str()) {
        None | Some("metric") => crate::search::Fitness::Metric,
        Some(raw) => match raw.strip_prefix("long_pnl:").and_then(|h| u64::from_str_radix(h, 16).ok()) {
            Some(hash) => crate::search::Fitness::SavedLongPnl(hash),
            None => return Err(format!("config 'fitness' must be metric or long_pnl:<hash>, got '{}'", raw)),
        },
    };
    let mut config = Config {
        generations: num_usize("generations")?,
        islands: num_usize("islands")?,
        pop: num_usize("pop")?,
        max_complexity: num_usize("max_complexity")?,
        complexity_model: model,
        metric,
        fitness, // #480
        seed: num_u32("seed")?,
        ops,
        init_depth: num_usize("init_depth")?,
        fit_iters: num_usize("fit_iters")?,
        fit_max_iters, // #1042
        fit_strategy, // #116
        fit_admission, // #223
        fit_polish, // #496
        fit_irls, // #611
        fit_report: false,
        time_budget,
        wall_budget: None,
        interim_chunk: false,
        predictor_samples,
        fit_samples, // #85
        fit_rows,     // #116
        fit_view: None, // #948: set by the caller from its own prepared rows
        fit_fallback_max, // #255
        refit_band, // #495
        // #116: a disk row source is a path choice, not saved search state.
        fit_stream_source: None,
        units,
        require_dimensions,
        qd_bins,
        qd_cell_cap,
        qd_cvt,
        qd_policy,
        qd_control,
        progress: None,
        dev_log: None, // #211: a reporting hook, never part of the saved state
        front_observer: None, // #462
        prune: false,         // #466: a post-loop pass, not saved state
        prune_rows: crate::search::DEFAULT_PRUNE_ROWS,
        prune_budget: crate::search::DEFAULT_PRUNE_BUDGET,
        // #27/#26: evaluator choices are not saved search state; a resumed run
        // picks the backend afresh from the current build/flags.
        simd: true,
        gpu: false,
        gpu_required: false,
        gpu_notes: true,
        gpu_memory: None,
        dispatch: crate::dispatch::DispatchMode::Auto,
        calibration: crate::dispatch::CalibrationSource::Anchors,
        // #119: scheduling only, not saved search state.
        pipeline_depth: 2,
        threads: 1,
        threads_explicit: false,
        fit_tail_overlap: true,
        // #1083: the table rows are read below.
        ..Config::default()
    };
    crate::settings::read(&mut config, fields)?;
    Ok(config)
}

fn write_config(cfg: &Config, out: &mut String) {
    writeln!(out, "config generations {}", cfg.generations).unwrap();
    writeln!(out, "config islands {}", cfg.islands).unwrap();
    writeln!(out, "config pop {}", cfg.pop).unwrap();
    writeln!(out, "config max_complexity {}", cfg.max_complexity).unwrap();
    let costs: Vec<String> = (0..Op::COUNT)
        .map(|i| encode_f64(cfg.complexity_model.op_cost(OP_BY_INDEX[i])))
        .collect();
    writeln!(out, "config complexity.op_costs {}", costs.join(" ")).unwrap();
    writeln!(
        out,
        "config complexity.var_weight {}",
        encode_f64(cfg.complexity_model.var_weight())
    )
    .unwrap();
    writeln!(
        out,
        "config complexity.const_weight {}",
        encode_f64(cfg.complexity_model.const_weight())
    )
    .unwrap();
    writeln!(
        out,
        "config complexity.depth_weight {}",
        encode_f64(cfg.complexity_model.depth_weight())
    )
    .unwrap();
    writeln!(out, "config metric {}", cfg.metric.name()).unwrap();
    writeln!(out, "config seed {}", cfg.seed).unwrap();
    let ops: Vec<String> = cfg.ops.iter().map(|op| op.index().to_string()).collect();
    writeln!(out, "config ops {}", ops.join(",")).unwrap();
    crate::settings::write(crate::settings::Group::Schedule, cfg, out); // #1109
    writeln!(out, "config init_depth {}", cfg.init_depth).unwrap();
    writeln!(out, "config fit_iters {}", cfg.fit_iters).unwrap();
    writeln!(out, "config fit_strategy {}", cfg.fit_strategy.name()).unwrap(); // #116
    // #223: written only when it differs from the default, so every other
    // checkpoint and config hash keeps its bytes.
    if cfg.fit_admission != crate::fit::FitAdmission::Screened {
        writeln!(out, "config fit_admission {}", cfg.fit_admission.name()).unwrap();
    }
    if cfg.fit_polish != crate::fit::FitPolish::F64 {
        writeln!(out, "config fit_polish {}", cfg.fit_polish.name()).unwrap();
    }
    // #1042: only a budget other than the default `4 * fit_iters`.
    if cfg.fit_max_iters_effective() != 4 * cfg.fit_iters {
        writeln!(out, "config fit_max_iters {}", cfg.fit_max_iters_effective()).unwrap();
    }
    if cfg.fit_irls != crate::fit::FitIrls::Nested {
        writeln!(out, "config fit_irls {}", cfg.fit_irls.name()).unwrap(); // #611
    }
    if !cfg.fitness.is_metric() {
        writeln!(out, "config fitness {}", cfg.fitness.key()).unwrap(); // #480
    }
    writeln!(out, "config fit_rows {}", cfg.fit_rows).unwrap(); // #116
    writeln!(out, "config fit_fallback_max {}", cfg.fit_fallback_max).unwrap(); // #255
    writeln!(out, "config refit_band {}", encode_f64(cfg.refit_band)).unwrap(); // #495
    // #733: not part of the config hash.
    writeln!(out, "config calibration_source {}", cfg.calibration.label()).unwrap();
    if let Some(o) = cfg.calibration.origin() {
        writeln!(out, "config calibration_sha256 {}", o.sha256).unwrap();
    }
    // #122: absent means auto (the historical path for every old checkpoint).
    crate::settings::write(crate::settings::Group::Engine, cfg, out);
    crate::settings::write(crate::settings::Group::Dedup, cfg, out);
    writeln!(
        out,
        "config time_budget {}",
        match cfg.time_budget {
            Some(v) => encode_f64(v),
            None => "none".to_string(),
        }
    )
    .unwrap();
    crate::settings::write(crate::settings::Group::Stop, cfg, out); // #1083
    writeln!(
        out,
        "config predictor_samples {}",
        match cfg.predictor_samples {
            Some(n) => n.to_string(),
            None => "none".to_string(),
        }
    )
    .unwrap();
    // #85: only write the field when screening is on, so an off run's
    // checkpoint stays byte-identical to one written before the flag existed.
    if cfg.fit_samples > 0 {
        writeln!(out, "config fit_samples {}", cfg.fit_samples).unwrap();
    }
    crate::settings::write(crate::settings::Group::Island, cfg, out); // #1083
    crate::settings::write(crate::settings::Group::Variation, cfg, out);
    crate::settings::write(crate::settings::Group::FrontParents, cfg, out);
    crate::settings::write(crate::settings::Group::Filter, cfg, out); // #1083
    crate::settings::write(crate::settings::Group::Fit, cfg, out);
    // #25: only write these when units are active, so a units-free checkpoint
    // is byte-identical to one written before this feature existed.
    if let Some(u) = &cfg.units {
        writeln!(out, "config units {}", u.encode_vars()).unwrap();
        writeln!(out, "config units.target {}", u.target).unwrap();
        writeln!(out, "config require_dimensions {}", cfg.require_dimensions).unwrap();
    }
    // #120: off is the historical default, so only write when enabled.
    if cfg.qd_bins > 0 {
        writeln!(out, "config qd_bins {}", cfg.qd_bins).unwrap();
        writeln!(out, "config qd_cell_cap {}", cfg.qd_cell_cap).unwrap();
        writeln!(out, "config qd_cvt {}", cfg.qd_cvt).unwrap();
        writeln!(out, "config qd_policy {}", cfg.qd_policy).unwrap();
        writeln!(out, "config qd_control {}", cfg.qd_control).unwrap();
    }
    crate::settings::write(crate::settings::Group::Qd, cfg, out); // #1084
}

/// #1166: the `qd_*` records of a `--qd-policy` checkpoint, header first.
fn write_qd(q: &QdState, out: &mut String) {
    let entries: usize = q.cells.iter().map(Vec::len).sum();
    writeln!(
        out,
        "qd_archive {} {} {} {} {} {:016x} {} {} {}",
        QD_ARCHIVE_VERSION,
        q.mode.name(),
        q.cells.len(),
        q.records,
        q.fallbacks,
        q.known_tag,
        q.observed.len(),
        entries,
        q.known.len()
    )
    .unwrap();
    let visits: Vec<String> = q.visits.iter().map(u64::to_string).collect();
    writeln!(out, "qd_visits {}", visits.join(" ")).unwrap();
    for (i, c) in q.centroids.iter().enumerate() {
        writeln!(out, "qd_centroid {} {} {}", i, encode_f64(c.usage), encode_f64(c.skew)).unwrap();
    }
    for d in &q.observed {
        writeln!(out, "qd_observed {} {}", encode_f64(d.usage), encode_f64(d.skew)).unwrap();
    }
    for (cell, list) in q.cells.iter().enumerate() {
        for e in list {
            writeln!(
                out,
                "qd_entry {} {} {} {} {} {}",
                cell,
                encode_f64(e.descriptor.usage),
                encode_f64(e.descriptor.skew),
                encode_f64(e.error),
                encode_f64(e.cost),
                encode_tree(&e.tree)
            )
            .unwrap();
        }
    }
    for (hash, d) in &q.known {
        writeln!(out, "qd_known {:016x} {} {}", hash, encode_f64(d.usage), encode_f64(d.skew)).unwrap();
    }
}

/// #1166: the `qd_archive` header fields.
struct QdHeader {
    mode: QdMode,
    cells: usize,
    records: usize,
    fallbacks: usize,
    known_tag: u64,
    observed: usize,
    entries: usize,
    known: usize,
}

/// #1166: collects the `qd_*` records of one checkpoint.
#[derive(Default)]
struct QdReader {
    header: Option<QdHeader>,
    visits: Option<Vec<u64>>,
    centroids: Vec<Option<Descriptor>>,
    observed: Vec<Descriptor>,
    entries: Vec<(usize, QdEntry)>,
    known: Vec<(u64, Descriptor)>,
}

fn parse_hex_at(parts: &[&str], at: usize, lineno: usize, what: &str) -> Result<u64, String> {
    let raw = parts.get(at).ok_or_else(|| format!("line {}: {} is missing", lineno, what))?;
    u64::from_str_radix(raw, 16).map_err(|_| format!("line {}: bad {} '{}'", lineno, what, raw))
}

fn parse_descriptor_at(parts: &[&str], at: usize, lineno: usize, what: &str) -> Result<Descriptor, String> {
    Ok(Descriptor {
        usage: parse_f64_at(parts, at, lineno, &format!("{} usage", what))?,
        skew: parse_f64_at(parts, at + 1, lineno, &format!("{} skew", what))?,
    })
}

impl QdReader {
    fn record(&mut self, parts: &[&str], lineno: usize) -> Result<(), String> {
        let kind = parts[0];
        if kind == "qd_archive" {
            let version = parse_num::<u32>(parts, 1, lineno, "qd_archive version")?;
            if version != QD_ARCHIVE_VERSION {
                return Err(format!(
                    "line {}: qd_archive version {} is not supported; this build reads version {}",
                    lineno, version, QD_ARCHIVE_VERSION
                ));
            }
            let mode_text = parts.get(2).ok_or_else(|| format!("line {}: qd_archive mode is missing", lineno))?;
            let mode = QdMode::parse(mode_text).ok_or_else(|| {
                format!("line {}: qd_archive mode must be grid, cvt or random, got '{}'", lineno, mode_text)
            })?;
            let header = QdHeader {
                mode,
                cells: parse_num(parts, 3, lineno, "qd_archive cells")?,
                records: parse_num(parts, 4, lineno, "qd_archive records")?,
                fallbacks: parse_num(parts, 5, lineno, "qd_archive fallbacks")?,
                known_tag: parse_hex_at(parts, 6, lineno, "qd_archive known_tag")?,
                observed: parse_num(parts, 7, lineno, "qd_archive observed")?,
                entries: parse_num(parts, 8, lineno, "qd_archive entries")?,
                known: parse_num(parts, 9, lineno, "qd_archive known")?,
            };
            return set_once(&mut self.header, header, "qd_archive", lineno);
        }
        let Some(header) = &self.header else {
            return Err(format!("line {}: {} record before the qd_archive header", lineno, kind));
        };
        match kind {
            "qd_visits" => {
                let mut visits = Vec::with_capacity(parts.len().saturating_sub(1));
                for k in 1..parts.len() {
                    visits.push(parse_num::<u64>(parts, k, lineno, "qd_visits count")?);
                }
                set_once(&mut self.visits, visits, "qd_visits", lineno)
            }
            "qd_centroid" => {
                let i = parse_num::<usize>(parts, 1, lineno, "qd_centroid index")?;
                let d = parse_descriptor_at(parts, 2, lineno, "qd_centroid")?;
                set_slot(&mut self.centroids, i, d, "qd_centroid", lineno)
            }
            "qd_observed" => {
                self.observed.push(parse_descriptor_at(parts, 1, lineno, "qd_observed")?);
                Ok(())
            }
            "qd_entry" => {
                let cell = parse_num::<usize>(parts, 1, lineno, "qd_entry cell")?;
                if cell >= header.cells {
                    return Err(format!(
                        "line {}: qd_entry cell {} is outside the {} cells of the archive",
                        lineno, cell, header.cells
                    ));
                }
                let descriptor = parse_descriptor_at(parts, 2, lineno, "qd_entry")?;
                let error = parse_f64_at(parts, 4, lineno, "qd_entry error")?;
                let cost = parse_f64_at(parts, 5, lineno, "qd_entry cost")?;
                let tree_text = parts
                    .get(6..)
                    .filter(|t| !t.is_empty())
                    .ok_or_else(|| format!("line {}: qd_entry record has no tree", lineno))?;
                let tree = decode_tree(&tree_text.join(" ")).map_err(|e| format!("line {}: {}", lineno, e))?;
                self.entries.push((cell, QdEntry { tree, error, cost, descriptor }));
                Ok(())
            }
            "qd_known" => {
                let hash = parse_hex_at(parts, 1, lineno, "qd_known hash")?;
                if self.known.last().is_some_and(|(prev, _)| *prev >= hash) {
                    return Err(format!("line {}: qd_known records must be in ascending hash order without duplicates", lineno));
                }
                self.known.push((hash, parse_descriptor_at(parts, 2, lineno, "qd_known")?));
                Ok(())
            }
            other => Err(format!("line {}: unknown checkpoint record '{}'", lineno, other)),
        }
    }

    /// The saved archive, or `None` when the file has no `qd_*` records.
    fn finish(self, qd_policy: bool) -> Result<Option<QdState>, String> {
        let Some(h) = self.header else {
            return Ok(None);
        };
        if !qd_policy {
            return Err("checkpoint has qd_archive records; they are written only under --qd-policy".to_string());
        }
        let visits = self
            .visits
            .ok_or_else(|| "checkpoint is incomplete: missing 'qd_visits'".to_string())?;
        if visits.len() != h.cells {
            return Err(format!(
                "checkpoint is inconsistent: qd_archive has {} cells but qd_visits {} count(s)",
                h.cells,
                visits.len()
            ));
        }
        let want_centroids = if h.mode == QdMode::Cvt { h.cells } else { 0 };
        let centroids: Vec<Descriptor> = self.centroids.iter().flatten().copied().collect();
        if self.centroids.len() != want_centroids || centroids.len() != want_centroids {
            return Err(format!(
                "checkpoint is truncated or inconsistent: a {} archive of {} cells has {} qd_centroid record(s), found {}",
                h.mode.name(),
                h.cells,
                want_centroids,
                centroids.len()
            ));
        }
        for (what, want, found) in [
            ("qd_observed", h.observed, self.observed.len()),
            ("qd_entry", h.entries, self.entries.len()),
            ("qd_known", h.known, self.known.len()),
        ] {
            if want != found {
                return Err(format!(
                    "checkpoint is truncated or inconsistent: qd_archive says {} {} record(s), found {}",
                    want, what, found
                ));
            }
        }
        let mut cells: Vec<Vec<QdEntry>> = vec![Vec::new(); h.cells];
        for (cell, entry) in self.entries {
            cells[cell].push(entry);
        }
        Ok(Some(QdState {
            mode: h.mode,
            cells,
            centroids,
            visits,
            observed: self.observed,
            records: h.records,
            fallbacks: h.fallbacks,
            known_tag: h.known_tag,
            known: self.known,
        }))
    }
}

/// #1207: the `book missing_score` rule recorded in checkpoint text, or `None`
/// for a file written before the line existed.
pub fn book_missing_score(text: &str) -> Option<String> {
    text.lines().find_map(|l| l.strip_prefix("book missing_score ").map(|v| v.trim().to_string()))
}

/// #1450: the `fit_accept` record, one `accepted rejected` pair per path.
fn write_fit_accept(report: &crate::search::FitAcceptReport, out: &mut String) {
    write!(out, "fit_accept {}", FIT_ACCEPT_VERSION).unwrap();
    for [accepted, rejected] in report.pairs() {
        write!(out, " {} {}", accepted, rejected).unwrap();
    }
    out.push('\n');
}

/// #1450: the counts of a `fit_accept` record. A version this build does not
/// read gives `None`, so its counts restart at zero.
fn parse_fit_accept(parts: &[&str], lineno: usize) -> Result<Option<crate::search::FitAcceptReport>, String> {
    let version = parse_num::<u32>(parts, 1, lineno, "fit_accept version")?;
    if version != FIT_ACCEPT_VERSION {
        return Ok(None);
    }
    let want = 2 + 2 * crate::search::FitPath::ALL.len();
    if parts.len() != want {
        return Err(format!("line {}: fit_accept has {} count(s), expected {}", lineno, parts.len() - 2, want - 2));
    }
    let mut pairs = [[0u64; 2]; 9];
    for (p, pair) in pairs.iter_mut().enumerate() {
        pair[0] = parse_num(parts, 2 + 2 * p, lineno, "fit_accept accepted count")?;
        pair[1] = parse_num(parts, 3 + 2 * p, lineno, "fit_accept rejected count")?;
    }
    Ok(Some(crate::search::FitAcceptReport::from_pairs(pairs)))
}

/// #1348: the `progress_*` records. Floats are written as 16 hex digits of
/// their bit pattern, never as decimal text.
fn write_progress(p: &ProgressSnapshot, out: &mut String) {
    let c = &p.current;
    writeln!(
        out,
        "progress {} {} {:016x} {:016x} {:016x} {:016x} {:016x} {} {} {} {}",
        PROGRESS_VERSION,
        p.window,
        p.jaccard_sum.to_bits(),
        c.confidence.to_bits(),
        c.stability.to_bits(),
        c.maturity.to_bits(),
        c.percent_converged.to_bits(),
        p.best.len(),
        p.fronts.len(),
        p.jaccards.len(),
        p.seen.len()
    )
    .unwrap();
    for (generation, error) in &p.best {
        writeln!(out, "progress_best {} {:016x}", generation, error.to_bits()).unwrap();
    }
    for forms in &p.fronts {
        let list: Vec<String> = forms.iter().map(|f| format!("{:016x}", f)).collect();
        writeln!(out, "progress_front {}", list.join(" ")).unwrap();
    }
    for j in &p.jaccards {
        writeln!(out, "progress_jaccard {:016x}", j.to_bits()).unwrap();
    }
    for (form, generation) in &p.seen {
        writeln!(out, "progress_seen {:016x} {}", form, generation).unwrap();
    }
}

/// #1348: collects the `progress_*` records of one checkpoint, header first.
#[derive(Default)]
struct ProgressReader {
    header: Option<ProgressHeader>,
    best: Vec<(usize, f64)>,
    fronts: Vec<Vec<u64>>,
    jaccards: Vec<f64>,
    seen: Vec<(u64, usize)>,
}

struct ProgressHeader {
    window: usize,
    jaccard_sum: f64,
    current: Convergence,
    best: usize,
    fronts: usize,
    jaccards: usize,
    seen: usize,
}

fn parse_bits_at(parts: &[&str], at: usize, lineno: usize, what: &str) -> Result<f64, String> {
    parse_hex_at(parts, at, lineno, what).map(f64::from_bits)
}

impl ProgressReader {
    fn record(&mut self, parts: &[&str], lineno: usize) -> Result<(), String> {
        let kind = parts[0];
        if kind == "progress" {
            let version = parse_num::<u32>(parts, 1, lineno, "progress version")?;
            if version != PROGRESS_VERSION {
                return Err(format!(
                    "line {}: progress version {} is not supported; this build reads version {}",
                    lineno, version, PROGRESS_VERSION
                ));
            }
            let header = ProgressHeader {
                window: parse_num(parts, 2, lineno, "progress window")?,
                jaccard_sum: parse_bits_at(parts, 3, lineno, "progress jaccard_sum")?,
                current: Convergence {
                    confidence: parse_bits_at(parts, 4, lineno, "progress confidence")?,
                    stability: parse_bits_at(parts, 5, lineno, "progress stability")?,
                    maturity: parse_bits_at(parts, 6, lineno, "progress maturity")?,
                    percent_converged: parse_bits_at(parts, 7, lineno, "progress percent_converged")?,
                },
                best: parse_num(parts, 8, lineno, "progress best count")?,
                fronts: parse_num(parts, 9, lineno, "progress front count")?,
                jaccards: parse_num(parts, 10, lineno, "progress jaccard count")?,
                seen: parse_num(parts, 11, lineno, "progress seen count")?,
            };
            return set_once(&mut self.header, header, "progress", lineno);
        }
        if self.header.is_none() {
            return Err(format!("line {}: {} record before the progress header", lineno, kind));
        }
        match kind {
            "progress_best" => self.best.push((
                parse_num(parts, 1, lineno, "progress_best generation")?,
                parse_bits_at(parts, 2, lineno, "progress_best error")?,
            )),
            "progress_front" => {
                let mut forms = Vec::with_capacity(parts.len() - 1);
                for at in 1..parts.len() {
                    forms.push(parse_hex_at(parts, at, lineno, "progress_front form")?);
                }
                self.fronts.push(forms);
            }
            "progress_jaccard" => self.jaccards.push(parse_bits_at(parts, 1, lineno, "progress_jaccard")?),
            "progress_seen" => self.seen.push((
                parse_hex_at(parts, 1, lineno, "progress_seen form")?,
                parse_num(parts, 2, lineno, "progress_seen generation")?,
            )),
            other => return Err(format!("line {}: unknown checkpoint record '{}'", lineno, other)),
        }
        Ok(())
    }

    fn finish(self) -> Result<Option<ProgressSnapshot>, String> {
        let Some(h) = self.header else {
            return Ok(None);
        };
        for (what, said, found) in [
            ("progress_best", h.best, self.best.len()),
            ("progress_front", h.fronts, self.fronts.len()),
            ("progress_jaccard", h.jaccards, self.jaccards.len()),
            ("progress_seen", h.seen, self.seen.len()),
        ] {
            if said != found {
                return Err(format!(
                    "checkpoint is truncated or inconsistent: progress says {} {} record(s), found {}",
                    said, what, found
                ));
            }
        }
        Ok(Some(ProgressSnapshot {
            window: h.window,
            best: self.best,
            fronts: self.fronts,
            jaccards: self.jaccards,
            jaccard_sum: h.jaccard_sum,
            seen: self.seen,
            current: h.current,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn op_index_table_matches_the_enum_discriminants() {
        // The text format stores `op.index()`; the decoding table must be in
        // exactly that order. A new or reordered variant fails here rather
        // than silently decoding into a different expression.
        for (i, op) in OP_BY_INDEX.iter().enumerate() {
            assert_eq!(op.index(), i, "OP_BY_INDEX is out of order at {}", i);
        }
        assert_eq!(OP_BY_INDEX.len(), Op::COUNT);
    }
}
