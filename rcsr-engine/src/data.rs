//! Data loading, splitting and normalisation.
//!
//! Rows are split into train/test in one of four ways:
//!
//! * `random` — shuffled i.i.d. holdout (the default; only correct when rows are
//!   exchangeable);
//! * `temporal` — chronological holdout: train on the past, test on the future,
//!   optionally with an **embargo** ([`SplitSpec::gap`] rows) between the two so
//!   that autocorrelation cannot leak the future into the training set;
//! * `group` — whole groups (a stock, a subject, a sensor) are assigned to one
//!   side only, so the test error measures generalisation to *unseen* groups;
//! * `temporal_group` — a chronological holdout performed inside every group:
//!   train on the past of every stock and test on its future, which is the
//!   realistic setting for panel data (OHLC for many symbols, over one period).
//!
//! Normalisation statistics are always computed from the **training rows only**.
//! Using the whole table would leak the test set into the model's input scaling.
//!
//! Time columns may be numbers or dates (`2024-01-31`, `2024/01/31`,
//! `2024-01-31T09:30:00`); anything unparseable falls back to a lexicographic
//! ordering, so the split is still well defined. Group columns may be text
//! (ticker symbols) — they are never used as model inputs, only for splitting.

use crate::column::RowSelector;
use crate::expr::{self, Node};
use crate::rng::Mt;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Tokens that stand for a missing cell. They are accepted in numeric columns;
/// anything else that does not parse as a number still makes the column
/// non-numeric (see [`parse_table`]).
pub fn is_missing_token(cell: &str) -> bool {
    let c = cell.trim();
    c.is_empty()
        || c.eq_ignore_ascii_case("na")
        || c.eq_ignore_ascii_case("nan")
        || c.eq_ignore_ascii_case("null")
}

#[derive(Clone, Default)]
pub struct Sample {
    /// x[row][variable]
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    /// Per-row weights. **Empty means every row weighs 1** (the behaviour
    /// before issue #1); otherwise `w[i]` is the weight of row `i`. Weights are
    /// finite, non-negative and relative: in the weighted mean
    /// `Σ wᵢ·lossᵢ / Σ wᵢ` only their ratios matter.
    pub w: Vec<f64>,
    /// Multi-output targets (issue #15). Empty for the historical single-output
    /// case, where `y` is the only target. When non-empty this holds **one
    /// column per target**, including the first one; `y` is a copy of
    /// `ys[0]` so every single-target diagnostic keeps working unchanged.
    pub ys: Vec<Vec<f64>>,
    /// Row pairs `[a, b]` (positions in this sample) that the order-dependent
    /// `slope` metric differences: `b` is the row that directly follows `a` in
    /// the original data order, within the same group. `None` means the rows
    /// are already in data order and every consecutive pair counts (the
    /// historical behaviour). Set by [`Prepared::require_slope_pairs`].
    pub pairs: Option<Vec<[u32; 2]>>,
}

impl Sample {
    /// An unweighted sample (every row weighs 1).
    pub fn new(x: Vec<Vec<f64>>, y: Vec<f64>) -> Self {
        Sample {
            x,
            y,
            w: Vec::new(),
            ys: Vec::new(),
            pairs: None,
        }
    }

    /// A sample with one weight per row.
    ///
    /// The caller is responsible for `w.len() == y.len()` and for the values
    /// being finite and non-negative; `prepare_full_weighted_with` validates a
    /// weight column before it gets this far.
    pub fn weighted(x: Vec<Vec<f64>>, y: Vec<f64>, w: Vec<f64>) -> Self {
        Sample {
            x,
            y,
            w,
            ys: Vec::new(),
            pairs: None,
        }
    }

    // ---- multi-output helpers (issue #15) -----------------------------
    /// True when more than one target column was requested.
    pub fn is_multi(&self) -> bool {
        self.ys.len() > 1
    }

    /// Number of targets: one for the historical single-output sample.
    pub fn target_count(&self) -> usize {
        if self.ys.is_empty() {
            1
        } else {
            self.ys.len()
        }
    }

    /// Target column `j` (0-based). Target 0 is `y` for a multi sample too.
    pub fn target(&self, j: usize) -> &[f64] {
        if self.ys.is_empty() {
            &self.y
        } else {
            &self.ys[j]
        }
    }

    pub fn len(&self) -> usize {
        self.y.len()
    }
    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }
    /// True when an explicit weight vector was supplied.
    pub fn has_weights(&self) -> bool {
        !self.w.is_empty()
    }
    /// Weight of row `i`; `1.0` when the sample is unweighted.
    pub fn weight(&self, i: usize) -> f64 {
        self.w.get(i).copied().unwrap_or(1.0)
    }
    /// Sum of the row weights (`len` for an unweighted sample).
    pub fn weight_sum(&self) -> f64 {
        if self.w.is_empty() {
            self.len() as f64
        } else {
            self.w.iter().sum()
        }
    }
    /// Number of rows with a strictly positive weight; the effective `n` for
    /// the information criteria and the residual degrees of freedom.
    pub fn positive_weight_rows(&self) -> usize {
        if self.w.is_empty() {
            self.len()
        } else {
            self.w.iter().filter(|&&v| v > 0.0).count()
        }
    }

    /// #14: turn an explicit sample into an implicit one.
    ///
    /// Every row gains the (normalised) target as one more input, and the target
    /// itself becomes the constant `0`: the search then fits
    /// `f(x1..xn, y) = 0`, the level set that the data should lie on. `mean` and
    /// `std` are the training target's normalisation constants (see
    /// [`implicit_target_stats`]), applied to both sides so the appended input
    /// lives on the same scale as the other inputs and denormalises back to the
    /// original units.
    pub fn with_target_as_input(&self, mean: f64, std: f64) -> Sample {
        let mut out = Sample::default();
        out.x = self
            .x
            .iter()
            .zip(&self.y)
            .map(|(row, &y)| {
                let mut r = row.clone();
                r.push((y - mean) / std);
                r
            })
            .collect();
        out.y = vec![0.0; self.len()];
        out.w = self.w.clone();
        out
    }
}

/// #14: the training-row mean and standard deviation of the target, used to
/// normalise it when it becomes an implicit input. A degenerate (zero-variance)
/// target gets `std = 1`, exactly like [`prepare_full_weighted_with`] for an
/// input column.
pub fn implicit_target_stats(train: &Sample) -> (f64, f64) {
    if train.y.is_empty() {
        return (0.0, 1.0);
    }
    let n = train.y.len() as f64;
    let mean = train.y.iter().sum::<f64>() / n;
    let var = train.y.iter().map(|y| (y - mean) * (y - mean)).sum::<f64>() / n;
    let std = var.sqrt();
    (mean, if std.abs() >= 1e-12 { std } else { 1.0 })
}

/// #14: rewrite prepared train/test/folds in place for `--implicit`.
///
/// The target column is appended as an extra input to every sample and every
/// target becomes `0`; `means`/`stds` grow by the target's normalisation
/// constants so the printed formula is in original units. Returns
/// `(mean, std)` for the report. Nothing else in the pipeline changes: the
/// search, the tree machinery and the archive see an ordinary sample with one
/// more input.
pub fn make_implicit(p: &mut Prepared) -> (f64, f64) {
    let (mean, std) = implicit_target_stats(&p.train);
    p.train = p.train.with_target_as_input(mean, std);
    p.test = p.test.with_target_as_input(mean, std);
    p.fold_samples = p
        .fold_samples
        .iter()
        .map(|f| f.with_target_as_input(mean, std))
        .collect();
    p.means.push(mean);
    p.stds.push(std);
    (mean, std)
}

/// Dictionary encoding for a text/categorical column: `u32` codes into one
/// level table. The per-row cost is 4 bytes, independent of the label length.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DictColumn {
    pub codes: Vec<u32>,
    pub levels: Vec<String>,
}

impl DictColumn {
    pub fn text(&self, row: usize) -> &str {
        &self.levels[self.codes[row] as usize]
    }

    pub fn len(&self) -> usize {
        self.codes.len()
    }
}

/// One column of a [`Table`].
///
/// Numeric columns keep one contiguous `f64` block (`values`). Text/categorical
/// columns keep `u32` codes and one label table (`dict`) and do **not** keep a
/// per-row `String`. A low-cardinality numeric column keeps both: the values
/// are the search's view, the dictionary preserves the exact source text for
/// dates, group labels and categorical levels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Column {
    pub values: Vec<f64>,
    /// Exact 64-bit integer cells, for columns whose source text is integral
    /// and whose name marks them as a time axis (`ts`, `timestamp`, ...).
    /// Nanosecond timestamps exceed binary64's 2^53 exact range, so ordering
    /// and round-tripping use this view, never `values`. `i64::MIN` marks a
    /// missing cell; the evaluator still sees `values` (and so never performs
    /// arithmetic on a time column by accident).
    pub ints: Option<Vec<i64>>,
    pub dict: Option<DictColumn>,
}

impl Column {
    pub fn text(&self, row: usize) -> Option<&str> {
        self.dict.as_ref().map(|d| d.text(row))
    }
}

/// A parsed table, stored column-major.
///
/// There is no `raw: Vec<Vec<String>>` copy: non-numeric cells are dictionary
/// codes, and numeric cells keep the source text only when the column has few
/// distinct values (where it is needed for dates/labels and costs 4 B/row).
#[derive(Clone, Debug, Default)]
pub struct Table {
    pub names: Vec<String>,
    /// `numeric[j]` is true when every non-empty cell in column `j` parses as a
    /// number.
    pub numeric: Vec<bool>,
    columns: Vec<Column>,
    n_rows: usize,
    /// Data rows dropped because their field count differed from the header.
    /// Non-zero only when the loader was explicitly asked to skip them
    /// (`--skip-malformed`); the default refuses the file instead.
    pub skipped_malformed: usize,
}

/// A numeric column keeps its exact source text in the dictionary up to this
/// many distinct values. Above it the column is high-cardinality and the text
/// is dropped: nothing in the pipeline needs it, and it would dominate memory.
pub const NUMERIC_DICT_MAX: usize = 4096;

impl Table {
    pub fn index_of(&self, name: &str) -> Result<usize, String> {
        self.names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("column '{}' not found in {:?}", name, self.names))
    }

    pub fn len(&self) -> usize {
        self.n_rows
    }

    pub fn is_empty(&self) -> bool {
        self.n_rows == 0
    }

    pub fn n_cols(&self) -> usize {
        self.columns.len()
    }

    /// The whole contiguous `f64` column (empty for a text column).
    pub fn col(&self, j: usize) -> &[f64] {
        &self.columns[j].values
    }

    pub fn col_mut(&mut self, j: usize) -> &mut [f64] {
        &mut self.columns[j].values
    }

    pub fn value(&self, row: usize, col: usize) -> f64 {
        self.columns
            .get(col)
            .and_then(|c| c.values.get(row))
            .copied()
            .unwrap_or(f64::NAN)
    }

    /// The exact source text of a cell, when the column retained it.
    pub fn text(&self, row: usize, col: usize) -> Option<&str> {
        self.columns.get(col).and_then(|c| c.text(row))
    }

    /// Source text as an owned string, formatting a high-cardinality numeric
    /// column when it no longer carries a dictionary. Only reporting and dtype
    /// validation use this; hot paths read [`Table::col`].
    pub fn cell_text(&self, row: usize, col: usize) -> String {
        if let Some(s) = self.text(row, col) {
            return s.to_string();
        }
        let v = self.value(row, col);
        if v.is_nan() {
            String::new()
        } else {
            format!("{}", v)
        }
    }

    pub fn dict(&self, col: usize) -> Option<&DictColumn> {
        self.columns.get(col).and_then(|c| c.dict.as_ref())
    }

    /// Exact integer cells for a time column (see [`Column::ints`]).
    pub fn ints(&self, col: usize) -> Option<&[i64]> {
        self.columns.get(col).and_then(|c| c.ints.as_deref())
    }

    /// Copy one row out. Hot loops use [`Table::col`] instead.
    pub fn row(&self, row: usize) -> Vec<f64> {
        self.columns.iter().map(|c| c.values.get(row).copied().unwrap_or(f64::NAN)).collect()
    }

    pub(crate) fn from_parts(
        names: Vec<String>,
        numeric: Vec<bool>,
        columns: Vec<Column>,
        n_rows: usize,
        skipped_malformed: usize,
    ) -> Self {
        Table {
            names,
            numeric,
            columns,
            n_rows,
            skipped_malformed,
        }
    }

    pub fn push_column(&mut self, name: String, numeric: bool, column: Column) {
        self.names.push(name);
        self.numeric.push(numeric);
        self.columns.push(column);
    }

    /// A new table with only the rows where `keep[r]` is true, preserving
    /// order. Columns stay contiguous; nothing is transposed.
    pub fn select(&self, keep: &[bool]) -> Table {
        let idx: Vec<usize> = (0..self.n_rows).filter(|&r| keep[r]).collect();
        self.select_indices(&idx)
    }

    pub fn select_indices(&self, idx: &[usize]) -> Table {
        let columns = self
            .columns
            .iter()
            .map(|c| Column {
                values: if c.values.is_empty() {
                    Vec::new()
                } else {
                    idx.iter().map(|&r| c.values[r]).collect()
                },
                ints: c.ints.as_ref().map(|v| idx.iter().map(|&r| v[r]).collect()),
                dict: c.dict.as_ref().map(|d| DictColumn {
                    codes: idx.iter().map(|&r| d.codes[r]).collect(),
                    levels: d.levels.clone(),
                }),
            })
            .collect();
        Table {
            names: self.names.clone(),
            numeric: self.numeric.clone(),
            columns,
            n_rows: idx.len(),
            skipped_malformed: self.skipped_malformed,
        }
    }

    /// Number of distinct values in a column (used by auto-detection).
    pub fn distinct_count(&self, col: usize) -> usize {
        if let Some(d) = self.dict(col) {
            return d.levels.len();
        }
        if self.numeric.get(col).copied().unwrap_or(false) {
            let mut seen: Vec<u64> = self
                .col(col)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            seen.sort_unstable();
            seen.dedup();
            return seen.len();
        }
        0
    }
}

/// The datatype of one search input (issue #5).
///
/// `Continuous` is the default and is standardised like every column before
/// issue #5. `Boolean` holds `0`/`1` and is **never** centred or scaled, so the
/// evaluator receives exactly the values from the file. `Categorical` is not a
/// value the search can use directly: [`apply_dtypes`] expands it into one-hot
/// `Boolean` columns named `column=value`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum DType {
    #[default]
    Continuous,
    Boolean,
    Categorical,
}

impl DType {
    pub fn name(self) -> &'static str {
        match self {
            DType::Continuous => "continuous",
            DType::Boolean => "boolean",
            DType::Categorical => "categorical",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "continuous" | "numeric" | "float" => Ok(DType::Continuous),
            "boolean" | "bool" | "binary" => Ok(DType::Boolean),
            "categorical" | "category" | "factor" => Ok(DType::Categorical),
            other => Err(format!(
                "unknown --dtype kind '{}' (expected continuous, boolean or categorical)",
                other
            )),
        }
    }
}

/// One row of the datatype report: an input variable as the search sees it.
#[derive(Clone, Debug)]
pub struct VariableDType {
    /// Name of the input (for a one-hot indicator, `column=value`).
    pub name: String,
    pub dtype: DType,
    /// Original column, when `name` is a one-hot indicator.
    pub source: Option<String>,
}

/// A table after [`apply_dtypes`]: the expanded table plus the input list the
/// rest of the pipeline must use.
#[derive(Clone)]
pub struct TypedTable {
    pub table: Table,
    pub vars: Vec<String>,
    /// Datatype per entry of `vars`; categorical never appears here.
    pub dtypes: Vec<DType>,
    /// Human-readable datatype of every input, for the text report and JSON.
    pub variables: Vec<VariableDType>,
}

/// Why a datatype request failed. `usage` separates a bad flag (exit 2) from
/// bad data (exit 3); both carry a complete message.
#[derive(Clone, Debug)]
pub struct DTypeError {
    pub usage: bool,
    pub message: String,
}

impl DTypeError {
    fn usage(message: impl Into<String>) -> Self {
        DTypeError {
            usage: true,
            message: message.into(),
        }
    }

    fn input(message: impl Into<String>) -> Self {
        DTypeError {
            usage: false,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for DTypeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DTypeError {}

/// Level name used for a missing/empty cell in a categorical column.
pub const MISSING_LEVEL: &str = "<missing>";

/// Parse `--dtype <col>=<kind>[,...]`. Kinds are validated here; column names
/// are validated against the table by [`apply_dtypes`].
pub fn parse_dtype_spec(s: &str) -> Result<Vec<(String, DType)>, String> {
    let mut out: Vec<(String, DType)> = Vec::new();
    for item in s.split(',') {
        let item = item.trim();
        if item.is_empty() {
            continue;
        }
        let (name, kind) = item.split_once('=').ok_or_else(|| {
            format!(
                "--dtype entry '{}' must be <column>=<kind>, e.g. flag=boolean",
                item
            )
        })?;
        let name = name.trim();
        if name.is_empty() {
            return Err(format!("--dtype entry '{}' has an empty column name", item));
        }
        let kind = DType::parse(kind)?;
        if out.iter().any(|(n, _)| n == name) {
            return Err(format!("--dtype names column '{}' more than once", name));
        }
        out.push((name.to_string(), kind));
    }
    if out.is_empty() {
        return Err("--dtype needs at least one <column>=<kind> entry".to_string());
    }
    Ok(out)
}

/// Apply the per-variable datatype plan to a table.
///
/// * `continuous` columns pass through unchanged;
/// * `boolean` columns are validated to contain only `0`/`1` (missing cells are
///   left for `--fill`) and pass through unchanged;
/// * `categorical` columns are expanded into one `0`/`1` indicator per distinct
///   value, appended to the table in sorted level order and named
///   `column=value`. Missing/empty cells become the level
///   [`MISSING_LEVEL`]. All levels are kept: the search selects terms, it does
///   not invert a design matrix, so dropping a reference level would only throw
///   information away.
///
/// `max_levels` bounds the number of distinct values in a categorical column;
/// exceeding it is a usage error naming the column, the count and the flag.
pub fn apply_dtypes(
    t: &Table,
    vars: &[String],
    spec: &[(String, DType)],
    max_levels: usize,
) -> Result<TypedTable, DTypeError> {
    let mut per_col: HashMap<usize, DType> = HashMap::new();
    for (name, kind) in spec {
        let j = t.names.iter().position(|n| n == name).ok_or_else(|| {
            DTypeError::usage(format!(
                "unknown --dtype column '{}' (columns: {:?})",
                name, t.names
            ))
        })?;
        if !vars.iter().any(|v| v == name) {
            return Err(DTypeError::usage(format!(
                "column '{}' is not an input variable; add it to --vars or drop it from --dtype",
                name
            )));
        }
        if per_col.insert(j, *kind).is_some() {
            return Err(DTypeError::usage(format!(
                "column '{}' has more than one --dtype entry",
                name
            )));
        }
    }

    let mut table = t.clone();
    let mut new_vars: Vec<String> = Vec::with_capacity(vars.len());
    let mut dtypes: Vec<DType> = Vec::with_capacity(vars.len());
    let mut variables: Vec<VariableDType> = Vec::new();

    for v in vars {
        let j = t.index_of(v).map_err(DTypeError::usage)?;
        match per_col.get(&j).copied().unwrap_or(DType::Continuous) {
            DType::Continuous => {
                new_vars.push(v.clone());
                dtypes.push(DType::Continuous);
                variables.push(VariableDType {
                    name: v.clone(),
                    dtype: DType::Continuous,
                    source: None,
                });
            }
            DType::Boolean => {
                validate_boolean(t, j)?;
                new_vars.push(v.clone());
                dtypes.push(DType::Boolean);
                variables.push(VariableDType {
                    name: v.clone(),
                    dtype: DType::Boolean,
                    source: None,
                });
            }
            DType::Categorical => {
                let levels = categorical_levels(t, j, max_levels)?;
                for level in levels {
                    let name = format!("{}={}", v, level);
                    if table.names.iter().any(|n| n == &name) {
                        return Err(DTypeError::usage(format!(
                            "categorical column '{}' would create '{}', which already exists; rename the column or the level",
                            v, name
                        )));
                    }
                    let mut values = Vec::with_capacity(t.len());
                    let mut codes = Vec::with_capacity(t.len());
                    for r in 0..t.len() {
                        let cell = t.cell_text(r, j);
                        let cell = cell.trim();
                        let hit = if is_missing_token(cell) {
                            level == MISSING_LEVEL
                        } else {
                            cell == level
                        };
                        values.push(if hit { 1.0 } else { 0.0 });
                        codes.push(if hit { 0 } else { 1 });
                    }
                    table.push_column(
                        name.clone(),
                        true,
                        Column {
                            values,
                            ints: None,
                            dict: Some(DictColumn {
                                codes,
                                levels: vec!["1".to_string(), "0".to_string()],
                            }),
                        },
                    );
                    new_vars.push(name.clone());
                    dtypes.push(DType::Boolean);
                    variables.push(VariableDType {
                        name,
                        dtype: DType::Boolean,
                        source: Some(v.clone()),
                    });
                }
            }
        }
    }

    Ok(TypedTable {
        table,
        vars: new_vars,
        dtypes,
        variables,
    })
}

/// A boolean column may contain only numeric `0` and `1`. Missing cells are
/// skipped here because `--fill` owns the decision about them (and rejects a
/// fill that would produce a fraction later).
fn validate_boolean(t: &Table, j: usize) -> Result<(), DTypeError> {
    let name = &t.names[j];
    for r in 0..t.len() {
        let cell = t.cell_text(r, j);
        let cell = cell.trim();
        if is_missing_token(cell) {
            continue;
        }
        match cell.parse::<f64>() {
            Ok(v) if v == 0.0 || v == 1.0 => {}
            _ => {
                return Err(DTypeError::input(format!(
                    "boolean column '{}' must contain only 0 and 1; row {} (1-based, header excluded) has '{}'",
                    name,
                    r + 1,
                    cell
                )))
            }
        }
    }
    Ok(())
}

/// Distinct values of a categorical column, sorted and independent of row
/// order. All-numeric levels sort by value (`1, 2, 10`); otherwise the level
/// text sorts lexicographically. A missing/empty cell becomes the final
/// [`MISSING_LEVEL`] level.
fn categorical_levels(
    t: &Table,
    j: usize,
    max_levels: usize,
) -> Result<Vec<String>, DTypeError> {
    let mut set: BTreeSet<String> = BTreeSet::new();
    for r in 0..t.len() {
        let cell = t.cell_text(r, j);
        let cell = cell.trim();
        if is_missing_token(cell) {
            set.insert(MISSING_LEVEL.to_string());
        } else if cell == MISSING_LEVEL {
            return Err(DTypeError::usage(format!(
                "categorical column '{}' contains the literal '{}', which is reserved for missing cells; rename that value",
                t.names[j], MISSING_LEVEL
            )));
        } else {
            set.insert(cell.to_string());
        }
    }
    let mut levels: Vec<String> = set.into_iter().collect();
    let has_missing = levels.iter().any(|l| l == MISSING_LEVEL);
    levels.retain(|l| l != MISSING_LEVEL);
    let count = levels.len() + if has_missing { 1 } else { 0 };
    if count > max_levels {
        return Err(DTypeError::usage(format!(
            "categorical column '{}' has {} distinct values, more than --max-levels {}; raise the limit (e.g. --max-levels {})",
            t.names[j],
            count,
            max_levels,
            count
        )));
    }
    let numeric = !levels.is_empty() && levels.iter().all(|l| l.parse::<f64>().is_ok());
    if numeric {
        levels.sort_by(|a, b| {
            let av = a.parse::<f64>().unwrap_or(f64::NAN);
            let bv = b.parse::<f64>().unwrap_or(f64::NAN);
            av.partial_cmp(&bv)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(b))
        });
    }
    if has_missing {
        levels.push(MISSING_LEVEL.to_string());
    }
    Ok(levels)
}

/// Shape of a delimited text table, measured without building the `Table`.
///
/// `parse_table_with` already scans the whole text twice (header plus column
/// typing); this scan counts header fields and data rows so the memory guard
/// can estimate from the table's shape rather than from file size (issue #112).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsvShape {
    /// Data rows (blank and `#` lines excluded).
    pub rows: usize,
    /// Header fields.
    pub cols: usize,
    /// Bytes of source text read (a resident `String` only when measured with
    /// [`csv_shape`]; the CLI measures the same field from a stream).
    pub bytes: u64,
}

/// Measure a delimited text buffer: delimiter, header width and data-row count.
///
/// The delimiter follows the loader (`\t` if the header contains a tab, else
/// `,`, else whitespace). The scan allocates nothing per line.
pub fn csv_shape(text: &str) -> CsvShape {
    let mut cols = 0usize;
    let mut rows = 0usize;
    let mut header_seen = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !header_seen {
            header_seen = true;
            let d = if line.contains('\t') {
                '\t'
            } else if line.contains(',') {
                ','
            } else {
                ' '
            };
            cols = if d == ' ' {
                line.split_whitespace().count()
            } else {
                line.bytes().filter(|&b| b == d as u8).count() + 1
            };
            continue;
        }
        rows += 1;
    }
    CsvShape {
        rows,
        cols,
        bytes: text.len() as u64,
    }
}

/// Measure a delimited source **while reading it**, with the same quote-aware
/// record reader that builds the table (issue #126).
///
/// The scan holds one logical record at a time. It returns the table shape and
/// the number of bytes consumed, so the memory guard no longer needs a
/// whole-file `String` (or a whole-file `read_to_string`) to estimate a run.
pub fn csv_shape_stream<'a, F>(mut open: F) -> Result<CsvShape, String>
where
    F: FnMut() -> Result<Box<dyn std::io::BufRead + 'a>, String>,
{
    let mut rd = CsvRecords::new(open()?);
    let header = match rd.next() {
        Some(Ok(record)) => record,
        Some(Err(e)) => return Err(e),
        None => {
            return Ok(CsvShape {
                rows: 0,
                cols: 0,
                bytes: 0,
            })
        }
    };
    let cols = header.fields.len();
    let mut rows = 0usize;
    for record in &mut rd {
        let record = record?;
        // A ragged row is still a record the source contains; counting it keeps
        // the fallback estimate an upper bound before the parser refuses it.
        if !record.fields.is_empty() {
            rows += 1;
        }
    }
    Ok(CsvShape {
        rows,
        cols,
        bytes: rd.bytes,
    })
}

/// [`csv_shape_stream`] for a path, opening the file a second time (the parser
/// reopens it for its typing and building passes as well).
pub fn csv_shape_path(path: &str) -> Result<CsvShape, String> {
    csv_shape_stream(|| {
        std::fs::File::open(path)
            .map(|f| Box::new(std::io::BufReader::new(f)) as Box<dyn std::io::BufRead>)
            .map_err(|e| format!("{}: {}", path, e))
    })
}

/// Resident bytes per table cell: one `f64` value plus the `u32` code that a
/// low-cardinality numeric or text column keeps alongside it.
pub const CSV_TABLE_BYTES_PER_CELL: u64 = 12;

/// Per-row preparation cost: one row header per sample row, selector
/// bookkeeping, and the per-row copies the search and diagnostics keep.
///
/// This was 72 B before the #112 calibration. The 1M-row x 6-column run peaked
/// at 552 MiB while the old model predicted 378 MiB, so the fixed term was
/// raised to 240 B/row. At that value both the 6-column and 90-column measured
/// peaks are covered without exceeding 1.5x (see `docs/data-format.md`).
pub const CSV_PREP_FIXED_BYTES_PER_ROW: u64 = 240;

/// Per-row, per-used-column preparation cost: one `f64` in each of the
/// `cells`, train and test copies, plus each row's `Vec<f64>` header.
pub const CSV_PREP_BYTES_PER_USED_CELL: u64 = 24;

/// One measured memory estimate and its terms (issue #112). Reporting the
/// basis, rather than only the total, lets the preparation block show that the
/// guard used `rows x columns` and not a multiple of the file size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsvEstimate {
    pub rows: usize,
    pub cols: usize,
    /// Columns used by the search (`--vars` + targets + weight); `cols` when no
    /// projection was supplied.
    pub used_cols: usize,
    pub text_bytes: u64,
    pub table_bytes: u64,
    pub prep_bytes: u64,
    /// The 25 % allocator slack included in `total_bytes`.
    pub slack_bytes: u64,
    pub total_bytes: u64,
}

impl CsvEstimate {
    /// Drop the resident text term. A streaming caller (issue #126) uses this;
    /// the terms stay the same so calibration still applies.
    pub fn without_text(mut self) -> Self {
        let base = self
            .table_bytes
            .saturating_add(self.prep_bytes);
        self.text_bytes = 0;
        self.total_bytes = base.saturating_mul(5) / 4;
        self.slack_bytes = self.total_bytes.saturating_sub(base);
        self
    }
}

/// Estimated peak resident bytes for loading and preparing a CSV (issue #112),
/// with the terms exposed.
///
/// The model is `text + rows x columns x 12 + rows x used_columns x 24` plus
/// `rows x 240 B` of fixed preparation overhead and 25 % allocator slack.
/// `used_cols` is the search's projection (variables plus targets); pass `0`
/// when it is not known yet and the whole header width is used. The text term
/// matters for a caller that holds the whole file, such as the current
/// `read_to_string` path; a streaming caller uses [`CsvEstimate::without_text`].
pub fn csv_estimate(shape: CsvShape, used_cols: usize) -> CsvEstimate {
    let (text, table, rows) = csv_terms(shape);
    let cols = shape.cols.max(1);
    let used = if used_cols == 0 {
        cols
    } else {
        used_cols.min(cols)
    };
    let prep = rows.saturating_mul(
        (used as u64)
            .saturating_mul(CSV_PREP_BYTES_PER_USED_CELL)
            .saturating_add(CSV_PREP_FIXED_BYTES_PER_ROW),
    );
    let base = text.saturating_add(table).saturating_add(prep);
    let total = base.saturating_mul(5) / 4;
    CsvEstimate {
        rows: shape.rows,
        cols: shape.cols,
        used_cols: used,
        text_bytes: text,
        table_bytes: table,
        prep_bytes: prep,
        slack_bytes: total.saturating_sub(base),
        total_bytes: total,
    }
}

/// Estimated peak resident bytes for the **streaming** CSV path (issue #126).
///
/// The CLI no longer keeps the file text in memory, so the text term is zero;
/// the shape is measured from the stream and the table/preparation terms are
/// the same as [`estimate_csv_bytes`]. `bytes` on the shape is still the number
/// of bytes read, for reporting, not a resident term.
pub fn estimate_csv_stream_bytes(shape: CsvShape, used_cols: usize) -> u64 {
    let (_text, table, rows) = csv_terms(shape);
    let cols = shape.cols.max(1) as u64;
    let used = if used_cols == 0 {
        cols
    } else {
        (used_cols as u64).min(cols)
    };
    let prep = rows.saturating_mul(
        used.saturating_mul(CSV_PREP_BYTES_PER_USED_CELL)
            .saturating_add(CSV_PREP_FIXED_BYTES_PER_ROW),
    );
    table.saturating_add(prep).saturating_mul(5) / 4
}

/// Estimated peak resident bytes for a streaming `rcsr import`: the resident
/// table plus allocator slack, with no whole-file text and no search sample.
pub fn estimate_csv_load_stream_bytes(shape: CsvShape) -> u64 {
    let (_text, table, _rows) = csv_terms(shape);
    table.saturating_mul(5) / 4
}

/// Estimated peak resident bytes for reading a CSV without preparing a search
/// sample (`rcsr import`): the text plus the resident table.
pub fn csv_load_estimate(shape: CsvShape) -> CsvEstimate {
    let (text, table, _) = csv_terms(shape);
    let base = text.saturating_add(table);
    let total = base.saturating_mul(5) / 4;
    CsvEstimate {
        rows: shape.rows,
        cols: shape.cols,
        used_cols: shape.cols,
        text_bytes: text,
        table_bytes: table,
        prep_bytes: 0,
        slack_bytes: total.saturating_sub(base),
        total_bytes: total,
    }
}

/// [`csv_estimate`]'s total, kept as the concise guard entry point.
pub fn estimate_csv_bytes(shape: CsvShape, used_cols: usize) -> u64 {
    csv_estimate(shape, used_cols).total_bytes
}

/// [`csv_load_estimate`]'s total, kept as the concise import guard entry point.
pub fn estimate_csv_load_bytes(shape: CsvShape) -> u64 {
    csv_load_estimate(shape).total_bytes
}

/// `(text, table, rows)`; `text` is the whole-file buffer, so an unmeasured
/// shape falls back to eight resident bytes per text byte.
fn csv_terms(shape: CsvShape) -> (u64, u64, u64) {
    let rows = shape.rows as u64;
    if rows == 0 || shape.cols == 0 {
        return (shape.bytes.saturating_mul(8), 0, 0);
    }
    let cols = shape.cols as u64;
    let table = rows
        .saturating_mul(cols)
        .saturating_mul(CSV_TABLE_BYTES_PER_CELL);
    (shape.bytes, table, rows)
}

pub fn read_table(path: &str) -> Result<Table, String> {
    read_table_with(path, false)
}

/// Like [`read_table`], but `skip_malformed` drops ragged rows instead of
/// refusing the file. The number dropped is kept on [`Table`].
pub fn read_table_with(path: &str, skip_malformed: bool) -> Result<Table, String> {
    parse_stream_with(
        || {
            std::fs::File::open(path)
                .map(|f| Box::new(std::io::BufReader::new(f)) as Box<dyn std::io::BufRead>)
                .map_err(|e| format!("{}: {}", path, e))
        },
        skip_malformed,
        None,
    )
}

/// Like [`read_table_with`], with an explicit time column name whose integral
/// cells are kept as an exact `i64` view even when the name is not time-like.
pub fn read_table_with_time(
    path: &str,
    skip_malformed: bool,
    time_col_name: Option<&str>,
) -> Result<Table, String> {
    parse_stream_with(
        || {
            std::fs::File::open(path)
                .map(|f| Box::new(std::io::BufReader::new(f)) as Box<dyn std::io::BufRead>)
                .map_err(|e| format!("{}: {}", path, e))
        },
        skip_malformed,
        time_col_name,
    )
}

/// One logical CSV record: the fields after quote-aware splitting and the
/// 1-based physical line on which the record starts.
struct Record {
    fields: Vec<String>,
    line: usize,
}

/// True when every `"` in `s` opens a quoted region that is closed again.
/// `""` inside a quoted region is an escaped quote, not a close.
fn quotes_balanced(s: &str) -> bool {
    let mut in_quotes = false;
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes && c == '"' {
            if chars.peek() == Some(&'"') {
                chars.next();
            } else {
                in_quotes = false;
            }
        } else if !in_quotes && c == '"' {
            in_quotes = true;
        }
    }
    !in_quotes
}

/// Split one logical record into fields, honouring RFC 4180 quoting.
///
/// * a delimiter inside quotes is literal;
/// * CR/LF inside quotes is literal (the caller joins physical lines with
///   `\n`, so a CRLF file and an LF file produce the same value);
/// * `""` inside a quoted field is one literal `"`;
/// * unquoted fields keep the historical trim; quoted fields are exact;
/// * whitespace-delimited input still collapses runs of spaces.
fn split_record(record: &str, delim: char) -> Vec<String> {
    if delim == ' ' {
        return record.split_whitespace().map(|s| s.to_string()).collect();
    }
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut after_quote = false;
    let mut quoted = false;
    let mut chars = record.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                    after_quote = true;
                }
            } else {
                field.push(c);
            }
        } else if after_quote {
            if c == delim {
                fields.push(std::mem::take(&mut field));
                after_quote = false;
                quoted = false;
            } else if !c.is_whitespace() {
                // Lenient with junk after a closing quote: keep it rather than
                // silently dropping data. (RFC 4180 calls this invalid.)
                field.push(c);
            }
        } else if c == '"' && field.trim().is_empty() {
            field.clear();
            in_quotes = true;
            quoted = true;
        } else if c == delim {
            fields.push(if quoted {
                std::mem::take(&mut field)
            } else {
                field.trim().to_string()
            });
            field.clear();
            quoted = false;
        } else {
            field.push(c);
        }
    }
    fields.push(if quoted {
        field
    } else {
        field.trim().to_string()
    });
    fields
}

/// Streaming record reader: one logical record in memory at a time.
struct CsvRecords<R: std::io::BufRead> {
    reader: R,
    /// 1-based number of the last physical line read.
    line: usize,
    /// Bytes consumed from the source, including record separators.
    bytes: u64,
    /// Chosen delimiter; `None` until the header has been sniffed.
    delim: Option<char>,
    /// A record read during sniffing that must be returned next.
    pending: Option<Record>,
}

impl<R: std::io::BufRead> CsvRecords<R> {
    fn new(reader: R) -> Self {
        CsvRecords {
            reader,
            line: 0,
            bytes: 0,
            delim: None,
            pending: None,
        }
    }

    /// Read one physical line without its `\n`/`\r\n`, advancing the line count.
    fn physical(&mut self) -> Option<Result<String, String>> {
        let mut bytes = Vec::new();
        match self.reader.read_until(b'\n', &mut bytes) {
            Ok(0) => None,
            Ok(n) => {
                self.bytes = self.bytes.saturating_add(n as u64);
                self.line += 1;
                while matches!(bytes.last(), Some(b'\n') | Some(b'\r')) {
                    bytes.pop();
                }
                match String::from_utf8(bytes) {
                    Ok(s) => Some(Ok(s)),
                    Err(_) => Some(Err(format!("line {}: input is not valid UTF-8", self.line))),
                }
            }
            Err(e) => Some(Err(format!("line {}: read error: {}", self.line + 1, e))),
        }
    }

    /// Read one logical record as raw text, joining physical lines while inside
    /// quotes. Blank lines and `#` comments between records are skipped.
    fn raw_record(&mut self) -> Option<Result<(String, usize), String>> {
        loop {
            let first = match self.physical()? {
                Ok(l) => l,
                Err(e) => return Some(Err(e)),
            };
            let trimmed = first.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let start = self.line;
            let mut raw = first;
            while !quotes_balanced(&raw) {
                match self.physical() {
                    Some(Ok(l)) => {
                        raw.push('\n');
                        raw.push_str(&l);
                    }
                    Some(Err(e)) => return Some(Err(e)),
                    None => {
                        return Some(Err(format!(
                            "line {}: unterminated quoted field (end of file inside quotes)",
                            start
                        )))
                    }
                }
            }
            return Some(Ok((raw, start)));
        }
    }

    /// Pick the delimiter from the first record (and, when present, the second).
    ///
    /// Candidates are tab, comma and semicolon; whitespace is the fallback. A
    /// delimiter that appears inside quotes does not count, and the second
    /// record breaks ties (a comma file whose header quotes a tab still gets a
    /// comma, because the counts agree for the comma and not for the tab).
    fn sniff(first: &str, second: Option<&str>) -> char {
        let mut best: Option<(char, usize)> = None;
        for &cand in &['\t', ',', ';'] {
            let n1 = split_record(first, cand).len();
            if n1 <= 1 {
                continue;
            }
            if let Some(second) = second {
                if split_record(second, cand).len() != n1 {
                    continue;
                }
            }
            match best {
                // `\t`, `,`, `;` in that order: ties keep the earlier one.
                Some((_, n)) if n >= n1 => {}
                _ => best = Some((cand, n1)),
            }
        }
        best.map(|(c, _)| c).unwrap_or(' ')
    }
}

impl<R: std::io::BufRead> Iterator for CsvRecords<R> {
    type Item = Result<Record, String>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(rec) = self.pending.take() {
            return Some(Ok(rec));
        }
        if self.delim.is_none() {
            let (first, line) = match self.raw_record()? {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            // Sniff with a one-record look-ahead. The look-ahead is at most one
            // record, so this stays streaming.
            let second = match self.raw_record() {
                Some(Ok((raw, line))) => Some((raw, line)),
                Some(Err(e)) => return Some(Err(e)),
                None => None,
            };
            let delim = CsvRecords::<std::io::Empty>::sniff(
                &first,
                second.as_ref().map(|(raw, _)| raw.as_str()),
            );
            self.delim = Some(delim);
            if let Some((raw, line)) = second {
                self.pending = Some(Record {
                    fields: split_record(&raw, delim),
                    line,
                });
            }
            return Some(Ok(Record {
                fields: split_record(&first, delim),
                line,
            }));
        }
        let delim = self.delim.unwrap();
        match self.raw_record()? {
            Ok((raw, line)) => Some(Ok(Record {
                fields: split_record(&raw, delim),
                line,
            })),
            Err(e) => Some(Err(e)),
        }
    }
}

/// Parse a delimited table (header row required, `,`/tab/whitespace detected).
///
/// A data row whose field count differs from the header is an error naming its
/// 1-based file line. Blank lines and lines whose first non-space character is
/// `#` are not data rows. Missing *cells* in a correct-width row are still
/// handled by `--fill`; this is about the wrong number of fields.
pub fn parse_table(text: &str) -> Result<Table, String> {
    parse_table_with(text, false)
}

/// [`parse_table`] with an explicit choice for ragged rows. With
/// `skip_malformed`, rows whose field count differs from the header are
/// dropped and counted (`Table::skipped_malformed`) instead of refused.
pub fn parse_table_with(text: &str, skip_malformed: bool) -> Result<Table, String> {
    parse_stream_with(
        || {
            Ok(Box::new(std::io::Cursor::new(text.as_bytes()))
                as Box<dyn std::io::BufRead + '_>)
        },
        skip_malformed,
        None,
    )
}

/// [`parse_table_with`] with an explicit time column name (for
/// `rcsr import --time <col>`). Integral cells in that column are retained as
/// exact `i64` values; a non-integral cell falls back to the f64-only layout.
pub fn parse_table_with_time(
    text: &str,
    skip_malformed: bool,
    time_col_name: Option<&str>,
) -> Result<Table, String> {
    parse_stream_with(
        || {
            Ok(Box::new(std::io::Cursor::new(text.as_bytes()))
                as Box<dyn std::io::BufRead + '_>)
        },
        skip_malformed,
        time_col_name,
    )
}

/// Two streaming passes over the same source: the first fixes the width,
/// counts ragged rows and decides each column's type; the second builds the
/// columns. The source is reopened instead of being held in memory.
fn parse_stream_with<'a, F>(
    mut open: F,
    skip_malformed: bool,
    time_col_name: Option<&str>,
) -> Result<Table, String>
where
    F: FnMut() -> Result<Box<dyn std::io::BufRead + 'a>, String>,
{
    // Pass 1: header, ragged rows, and numeric-vs-categorical.
    let mut rd = CsvRecords::new(open()?);
    let header = match rd.next() {
        Some(Ok(r)) => r,
        Some(Err(e)) => return Err(e),
        None => return Err("empty input".to_string()),
    };
    let names = header.fields;
    let nfields = names.len();
    let mut skipped_malformed = 0usize;
    let mut data_rows = 0usize;
    let mut any = vec![false; nfields];
    let mut all = vec![true; nfields];
    for rec in rd {
        let rec = rec?;
        if rec.fields.len() != nfields {
            if skip_malformed {
                skipped_malformed += 1;
                continue;
            }
            return Err(format!(
                "line {}: expected {} field(s), found {} (ragged row; pass \
                 --skip-malformed to drop such rows instead)",
                rec.line,
                nfields,
                rec.fields.len()
            ));
        }
        data_rows += 1;
        for (j, cell) in rec.fields.iter().enumerate() {
            let cell = cell.trim();
            if is_missing_token(cell) {
                continue;
            }
            any[j] = true;
            if cell.parse::<f64>().is_err() {
                all[j] = false;
            }
        }
    }
    if data_rows == 0 {
        return Err("no data rows".to_string());
    }
    // A column is numeric when every non-missing cell parses as a number.
    // Missing tokens (`''`, `NA`, `NaN`, `null`, case-insensitively) are skipped
    // and become `NaN` in the numeric view.
    let numeric: Vec<bool> = any.iter().zip(&all).map(|(&a, &b)| a && b).collect();

    // Pass 2: one contiguous `f64` block per numeric column and, where the
    // source text is worth keeping, one `u32` code per row plus a level table.
    let mut rd = CsvRecords::new(open()?);
    match rd.next() {
        Some(Ok(_header)) => {}
        Some(Err(e)) => return Err(e),
        None => return Err("empty input".to_string()),
    }
    let mut columns: Vec<Column> = (0..nfields).map(|_| Column::default()).collect();
    for (j, col) in columns.iter_mut().enumerate() {
        if numeric[j] {
            col.values.reserve(data_rows);
        }
    }
    let mut maps: Vec<HashMap<String, u32>> = (0..nfields).map(|_| HashMap::new()).collect();
    let mut level_lists: Vec<Vec<String>> = (0..nfields).map(|_| Vec::new()).collect();
    let mut codes: Vec<Vec<u32>> = (0..nfields).map(|_| Vec::with_capacity(data_rows)).collect();
    // A numeric column only keeps its dictionary while it stays low-cardinality.
    // Once it crosses the cap the map is dropped immediately, so a large random
    // column never builds one `String` key per distinct value.
    let mut dict_live: Vec<bool> = (0..nfields).map(|_| true).collect();
    // A time-like column whose cells are all integers keeps an exact `i64`
    // view alongside the `f64` evaluator view. Names are the only signal the
    // CSV reader has before `--time` is chosen, and a false negative is safe:
    // the column simply falls back to binary64 (the old behaviour).
    let mut int_candidate: Vec<bool> = (0..nfields)
        .map(|j| {
            numeric[j]
                && (time_name(&names[j])
                    || time_col_name.is_some_and(|t| t == names[j]))
        })
        .collect();
    let mut ints: Vec<Vec<i64>> = (0..nfields)
        .map(|j| {
            if int_candidate[j] {
                Vec::with_capacity(data_rows)
            } else {
                Vec::new()
            }
        })
        .collect();
    for rec in rd {
        let rec = rec?;
        if rec.fields.len() != nfields {
            continue; // accepted or skipped by pass 1
        }
        for (j, cell) in rec.fields.iter().enumerate() {
            let cell = cell.trim();
            if numeric[j] {
                columns[j].values.push(if is_missing_token(cell) {
                    f64::NAN
                } else {
                    cell.parse::<f64>().unwrap_or(f64::NAN)
                });
                if int_candidate[j] {
                    if is_missing_token(cell) {
                        ints[j].push(i64::MIN);
                    } else {
                        match cell.parse::<i64>() {
                            Ok(v) => ints[j].push(v),
                            Err(_) => {
                                int_candidate[j] = false;
                                ints[j] = Vec::new();
                            }
                        }
                    }
                }
            }
            if !dict_live[j] {
                continue;
            }
            let code = match maps[j].get(cell) {
                Some(&c) => c,
                None => {
                    if maps[j].len() >= NUMERIC_DICT_MAX && numeric[j] {
                        dict_live[j] = false;
                        maps[j] = HashMap::new();
                        level_lists[j] = Vec::new();
                        codes[j] = Vec::new();
                        continue;
                    }
                    let c = level_lists[j].len() as u32;
                    maps[j].insert(cell.to_string(), c);
                    level_lists[j].push(cell.to_string());
                    c
                }
            };
            codes[j].push(code);
        }
    }

    for (j, col) in columns.iter_mut().enumerate() {
        if int_candidate[j] {
            col.ints = Some(std::mem::take(&mut ints[j]));
        }
        if dict_live[j] {
            col.dict = Some(DictColumn {
                codes: std::mem::take(&mut codes[j]),
                levels: std::mem::take(&mut level_lists[j]),
            });
        }
    }

    Ok(Table::from_parts(
        names,
        numeric,
        columns,
        data_rows,
        skipped_malformed,
    ))
}

// ---------------------------------------------------------------------------
// Splitting
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SplitMode {
    Random,
    Temporal,
    Group,
    TemporalGroup,
    /// #1173: interval roles from a splits table (`--split-table`).
    TemporalIntervals,
}

impl SplitMode {
    pub fn name(self) -> &'static str {
        match self {
            SplitMode::Random => "random",
            SplitMode::Temporal => "temporal",
            SplitMode::Group => "group",
            SplitMode::TemporalGroup => "temporal-group",
            SplitMode::TemporalIntervals => "temporal-intervals",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "random" => Ok(SplitMode::Random),
            "temporal" | "time" => Ok(SplitMode::Temporal),
            "group" | "grouped" => Ok(SplitMode::Group),
            "temporal-group" | "temporal_group" | "panel" => Ok(SplitMode::TemporalGroup),
            "temporal-intervals" | "temporal_intervals" => Ok(SplitMode::TemporalIntervals),
            other => Err(format!(
                "unknown split mode '{}' (expected random, temporal, group, temporal-group or temporal-intervals)",
                other
            )),
        }
    }
}

#[derive(Clone)]
pub struct SplitSpec {
    pub mode: SplitMode,
    /// Index of the time/ordering column (`temporal*` modes).
    pub time_col: Option<usize>,
    /// Index of the group column (`group` and `temporal_group` modes).
    pub group_col: Option<usize>,
    pub test_frac: f64,
    /// Rows dropped immediately after the train/test boundary (embargo).
    pub gap: usize,
    /// Fraction of the training period held out as a **validation** slice,
    /// taken chronologically from its end (issue #111). `0` disables the slice.
    /// Model selection may read train and validation; the test block stays a
    /// lockbox.
    pub validation_frac: f64,
    /// Number of contiguous evaluation blocks in the test region.
    pub folds: usize,
    /// Rows where this expression is true are assigned to training (issue #3).
    /// When either selection is present it replaces the positional mode.
    pub train_select: Option<Filter>,
    /// Rows where this expression is true are assigned to test (issue #3).
    pub test_select: Option<Filter>,
    /// Rows where this expression is true are dropped before splitting (#3).
    pub exclude: Option<Filter>,
    /// #130: how the time column is parsed.
    pub time: TimeSpec,
    /// #145: permit a train or test row inside the 2026H2 lockbox. `false` is
    /// the safe default for every caller of [`prepare_full`].
    pub allow_lockbox: bool,
    /// #486, #517: the locked test resolved by `lockbox::resolve`: `--lockbox`, the
    /// declaration stored with the data or the protocol default; `None` only for
    /// `--lockbox none` and for library callers.
    /// Train, validation and test rows inside it are refused; `allow_lockbox`
    /// does not open it.
    pub declared_lockbox: Option<crate::lockbox::Declared>,
    /// #254: label end offset of the declared target, seconds. Training rows
    /// within this many seconds of a validation or test row are dropped.
    pub purge_seconds: Option<f64>,
    /// Seconds before a declared locked test whose rows are refused, when no
    /// single target spec sets `purge_seconds` (several targets: the largest
    /// required purge of the targets that have a spec entry).
    pub boundary_purge_seconds: Option<f64>,
    /// #254: the target spec's scale column. Its raw values for the prepared
    /// rows are returned in [`Prepared::target_scale`].
    pub scale_column: Option<String>,
    /// #263: the columns a long/flat P&L objective reads. `None` builds no
    /// trading rows.
    pub trading: Option<TradingColumns>,
    /// #469: sort the training rows by (group, time, row) after the centre and
    /// scale statistics are computed, so every train-aligned output is in
    /// canonical order.
    pub canonical_train_order: bool,
    /// #1173: the resolved splits-table intervals of mode `temporal-intervals`.
    pub intervals: Option<crate::intervals::IntervalSplit>,
}

impl SplitSpec {
    /// The declared locked test when it must fail closed: see [`crate::lockbox::Declared::strict`].
    pub fn strict_lockbox(&self) -> Option<&crate::lockbox::Declared> {
        self.declared_lockbox.as_ref().filter(|d| d.strict())
    }
}

impl Default for SplitSpec {
    fn default() -> Self {
        SplitSpec {
            mode: SplitMode::Random,
            time_col: None,
            group_col: None,
            test_frac: 0.25,
            gap: 0,
            validation_frac: 0.0,
            folds: 1,
            train_select: None,
            test_select: None,
            exclude: None,
            time: TimeSpec::default(),
            allow_lockbox: false,
            declared_lockbox: None,
            purge_seconds: None,
            boundary_purge_seconds: None,
            scale_column: None,
            trading: None,
            canonical_train_order: false,
            intervals: None,
        }
    }
}

/// What the split actually did, for reporting.
#[derive(Clone, Default)]
pub struct SplitReport {
    pub mode: &'static str,
    pub rows_total: usize,
    pub train_rows: usize,
    pub test_rows: usize,
    /// Rows carved out of the training period as the validation slice (#111).
    pub validation_rows: usize,
    /// Training rows dropped as a purge/embargo between fit-train and
    /// validation (#111).
    pub purged_validation_rows: usize,
    pub folds: usize,
    pub gap: usize,
    pub groups_total: usize,
    pub groups_train: usize,
    pub groups_test: usize,
    pub train_time_min: Option<f64>,
    pub train_time_max: Option<f64>,
    pub test_time_min: Option<f64>,
    pub test_time_max: Option<f64>,
    /// #145: whether the split's time ranges were checked against the lockbox
    /// (only possible when a time column exists and the values are Unix
    /// seconds).
    pub lockbox_checked: bool,
    /// Rows in the training side inside the lockbox (must be 0 unless the
    /// override is set).
    pub lockbox_train: crate::lockbox::Overlap,
    /// Rows in the test side inside the lockbox (must be 0 unless overridden).
    pub lockbox_test: crate::lockbox::Overlap,
    /// #345: rows in the validation slice inside the lockbox (must be 0 unless
    /// overridden).
    pub lockbox_validation: crate::lockbox::Overlap,
    /// Rows dropped by `--exclude` before splitting (issue #3).
    pub excluded_rows: usize,
    /// Rows matching both selections; they are assigned to training (#3).
    pub overlap_rows: usize,
    /// Rows matching neither selection; unused (#3).
    pub unassigned_rows: usize,
    /// Which [`RowSelector`] representation the train/fold rows use (#70):
    /// `all`, `range`, `hash` or `set`. Reported so a reader can see whether
    /// evaluation is a scan or a gather.
    pub selector: String,
    pub notes: Vec<String>,
    /// #254: label end offset the target spec requires, seconds.
    pub required_purge_seconds: Option<f64>,
    /// #254: smallest stamp distance between a retained training row and a
    /// test row, seconds. Recorded with or without a spec.
    pub purge_seconds: Option<f64>,
    /// #254: the same between retained fit rows and validation rows.
    pub validation_purge_seconds: Option<f64>,
    /// #254: training rows (fit and validation) dropped for being within the
    /// required purge of a test row.
    pub purged_test_boundary_rows: usize,
    /// #254: fit rows dropped for being within the required purge of a
    /// validation row.
    pub purged_validation_boundary_rows: usize,
    /// `target_spec` when a purge was derived from a spec, else `none`.
    pub purge_source: &'static str,
    /// #519: seconds before a declared locked test whose rows are refused,
    /// and where it came from (`target_spec` or `protocol_default`). Empty
    /// without a declared range.
    pub boundary_purge_seconds: f64,
    pub boundary_purge_source: &'static str,
    /// Seconds after the declared range end whose rows are refused, and where
    /// the value came from (`store`, `flag` or `protocol_default`).
    pub lockbox_embargo_seconds: i64,
    pub lockbox_embargo_source: &'static str,
    /// #1173: rows of the table intervals left out by the purge or the embargo,
    /// and rows outside every interval.
    pub interval_dropped_rows: usize,
    pub interval_outside_rows: usize,
}

pub struct Prepared {
    pub train: Sample,
    /// Chronological validation slice carved from the end of the training
    /// period (#111), when `SplitSpec::validation_frac > 0`. Selection may use
    /// it; the search never fits on it.
    pub validation: Option<Sample>,
    /// All test folds concatenated, in fold order (what the search evaluates on).
    pub test: Sample,
    /// One sample per evaluation block when there is more than one fold. With
    /// `folds == 1` this is empty and `test` is the single block (issue #133:
    /// the pooled block is not built twice).
    pub fold_samples: Vec<Sample>,
    /// Affine denormalisation constants: original = normalised * stds + means.
    /// With the default centre/scale these are the training mean and standard
    /// deviation, exactly as before.
    pub means: Vec<f64>,
    pub stds: Vec<f64>,
    pub report: SplitReport,
    /// What data preparation did (missing values, outliers, smoothing,
    /// normalisation, row filter).
    pub prep: PrepReport,
    /// #116: raw table row ids of [`Prepared::train`], in sample order. Empty
    /// unless the caller used [`prepare_full_targets_weighted_with_indices`];
    /// the ordinary preparation does not pay this `O(N)` allocation.
    pub train_indices: Vec<usize>,
    /// #254: raw values of [`SplitSpec::scale_column`] for the prepared rows,
    /// aligned with the samples. `None` unless the column was requested.
    pub target_scale: Option<TargetScale>,
    /// #257: raw time keys of the prepared rows, aligned with the samples.
    /// `None` without a time column.
    pub keys: Option<RowKeys>,
    /// #263: time, group, return and funding of the validation and test rows.
    pub trading: Option<TradingSplit>,
    /// #948: the book row sets when some rows have no fit label: every row with a
    /// finite book return. `None` when every book row has a fit label.
    pub book: Option<BookRows>,
    /// Adjacent-row pairs of every sample (see [`Sample::pairs`]), kept so the
    /// `slope` metric can adopt them through [`Prepared::require_slope_pairs`].
    pub slope_pairs: SlopePairs,
}

/// Columns of the long/flat P&L book (#263).
#[derive(Clone, Debug, Default)]
pub struct TradingColumns {
    /// Per-row simple or log return realised by a long position. `None`
    /// uses the target column itself.
    pub return_column: Option<String>,
    /// The return column holds log returns; they are converted to simple
    /// returns (`exp_m1`).
    pub log_returns: bool,
    pub funding_column: Option<String>,
    /// #469: also build the training slice.
    pub train: bool,
    /// #493: also build the cross-section context of the validation and test
    /// blocks: rows that only a missing label or return removed.
    pub cross_section: bool,
    /// #948: keep rows whose fit label is missing but whose return is finite; they
    /// join the book samples and leave every fit input. Needs `return_column`.
    pub book_rows: bool,
    /// #1180: the regime gate of `--pnl-mask`: the gate state of every slice row
    /// is built into [`TradingSplit::masks`].
    pub mask: Option<crate::regime_gate::GateSpec>,
    /// #1185: numeric columns whose raw values travel with the training rows
    /// into [`TradingSplit::train_values`] (`rcsr switch`).
    pub train_values: Vec<String>,
    /// #1181: the same columns also travel with the validation and test rows
    /// (`rcsr compose`).
    pub slice_values: bool,
    /// #1214: gates whose `rcsr-gate-state/1` states the validation and test
    /// slices carry in [`TradingSplit::gate_states`] (`rcsr compose`).
    pub state_gates: Vec<crate::regime_gate::GateSpec>,
    /// #1182: columns a gate found after the search may read; their raw values
    /// on every gate row travel in [`TradingSplit::gate_rows`].
    pub gate_rows: Vec<String>,
}

/// #1214: the `rcsr-gate-state/1` states of one gate on the slice rows, and the
/// warm-up the validation and test slices start from.
#[derive(Clone, Debug, Default)]
pub struct SliceGateStates {
    /// #1268: training rows, read with the selection barriers; `Some` exactly
    /// when the training slice was requested.
    pub train: Option<Vec<bool>>,
    pub validation: Option<Vec<bool>>,
    pub test: Vec<bool>,
    pub validation_start: Option<crate::regime_gate::WarmUp>,
    pub test_start: crate::regime_gate::WarmUp,
}

/// #1180: the regime mask of each slice, aligned with its trading rows.
#[derive(Clone, Debug, Default)]
pub struct TradingMasks {
    /// Training rows; `Some` exactly when [`TradingColumns::train`] is set.
    pub train: Option<Vec<bool>>,
    pub validation: Option<Vec<bool>>,
    pub test: Vec<bool>,
}

/// #948: the rows the books price, a superset of the fit rows. A row without a fit
/// label has `y = NaN`; the trading slices align with these samples.
#[derive(Clone, Default)]
pub struct BookRows {
    pub train: Sample,
    pub validation: Option<Sample>,
    pub test: Sample,
}

/// One slice of the trading rows, aligned with the sample rows.
#[derive(Clone, Debug, Default)]
pub struct TradingSlice {
    pub rows: crate::trading::TradingRows,
    pub ret: Vec<f64>,
}

impl TradingSlice {
    /// Refuses rows whose return is non-finite while the target is finite.
    pub fn check_finite_returns(&self, target: &[f64]) -> Result<(), String> {
        let bad = self
            .ret
            .iter()
            .zip(target)
            .filter(|(r, y)| !r.is_finite() && y.is_finite())
            .count();
        if bad > 0 {
            return Err(format!(
                "{} training rows have a non-finite return but a finite target",
                bad
            ));
        }
        Ok(())
    }
}

/// Trading rows of the validation slice and the pooled test block (#263).
#[derive(Clone, Debug, Default)]
pub struct TradingSplit {
    /// Training rows, aligned with `Prepared::train`. `Some` exactly when
    /// `TradingColumns::train` is set.
    pub train: Option<TradingSlice>,
    pub validation: Option<TradingSlice>,
    pub test: TradingSlice,
    /// #493: rows of the validation and test blocks that only a missing label
    /// removed, kept so a top-tercile book ranks the same cross-section as the
    /// walk-forward.
    pub validation_context: Option<TradingContext>,
    pub test_context: Option<TradingContext>,
    /// #1180: the regime mask of each slice under `--pnl-mask`.
    pub masks: Option<TradingMasks>,
    /// #1185: raw values of [`TradingColumns::train_values`] on the training
    /// rows, one vector per name; empty without names.
    pub train_values: Vec<Vec<f64>>,
    /// #1181: the same values on the validation and test rows under
    /// [`TradingColumns::slice_values`]; empty otherwise.
    pub validation_values: Vec<Vec<f64>>,
    pub test_values: Vec<Vec<f64>>,
    /// #1214: one entry per [`TradingColumns::state_gates`] gate.
    pub gate_states: Vec<SliceGateStates>,
    /// #1182: the gate rows of [`TradingColumns::gate_rows`]; `None` without names.
    pub gate_rows: Option<GateRows>,
}

/// Feature rows (as in [`Sample::x`]) and trading rows of a cross-section context.
#[derive(Clone, Debug, Default)]
pub struct TradingContext {
    pub x: Vec<Vec<f64>>,
    pub slice: TradingSlice,
}

/// The pair lists of [`Prepared`]'s samples, in the order of each sample.
#[derive(Clone, Debug, Default)]
pub struct SlopePairs {
    pub train: Vec<[u32; 2]>,
    pub validation: Option<Vec<[u32; 2]>>,
    pub test: Vec<[u32; 2]>,
    pub folds: Vec<Vec<[u32; 2]>>,
    pub split: &'static str,
}

impl Prepared {
    /// Hand the adjacent-row pairs to every sample, for the `slope` metric.
    /// Refuses when the training side keeps fewer than
    /// [`crate::metrics::SLOPE_MIN_PAIRS`] pairs. Returns the training pair
    /// count.
    pub fn require_slope_pairs(&mut self) -> Result<usize, String> {
        let found = self.slope_pairs.train.len();
        if found < crate::metrics::SLOPE_MIN_PAIRS {
            return Err(format!(
                "metric slope differences rows that are adjacent in the data order and in the same group; \
                 the {} split leaves {} such pair(s) among {} training row(s), fewer than the minimum {}. \
                 Use --split temporal (contiguous blocks keep adjacent rows together) or provide more rows",
                self.slope_pairs.split,
                found,
                self.train.len(),
                crate::metrics::SLOPE_MIN_PAIRS
            ));
        }
        let p = &self.slope_pairs;
        self.train.pairs = Some(p.train.clone());
        if let Some(v) = self.validation.as_mut() {
            v.pairs = p.validation.clone();
        }
        self.test.pairs = Some(p.test.clone());
        for (s, f) in self.fold_samples.iter_mut().zip(&p.folds) {
            s.pairs = Some(f.clone());
        }
        Ok(found)
    }
}

/// For every table row, the closest earlier row of the same group in data
/// order, or `usize::MAX` for the first row of a group. `order` lists the
/// rows from first to last (time order); `None` means table order. `group`
/// gives each row's group id; `None` means a single group.
pub fn row_predecessors(n: usize, order: Option<&[usize]>, group: Option<&[usize]>) -> Vec<usize> {
    let mut prev = vec![usize::MAX; n];
    let mut last: HashMap<usize, usize> = HashMap::new();
    let mut visit = |r: usize| {
        let g = group.map_or(0, |g| g[r]);
        if let Some(p) = last.insert(g, r) {
            prev[r] = p;
        }
    };
    match order {
        Some(o) => o.iter().for_each(|&r| visit(r)),
        None => (0..n).for_each(&mut visit),
    }
    prev
}

/// The pairs `[a, b]` of sample positions for the sample made of table `rows`:
/// `b` holds a row whose predecessor `prev[row]` is also in the sample, at
/// position `a`. Rows can be in any order (a shuffled training side); a pair
/// never crosses a group boundary or skips a row that is missing from the side.
pub fn adjacent_pairs(rows: &[usize], prev: &[usize]) -> Vec<[u32; 2]> {
    let mut at = vec![u32::MAX; prev.len()];
    for (k, &r) in rows.iter().enumerate() {
        at[r] = k as u32;
    }
    let mut out = Vec::new();
    for (k, &r) in rows.iter().enumerate() {
        let p = prev[r];
        if p != usize::MAX && at[p] != u32::MAX {
            out.push([at[p], k as u32]);
        }
    }
    out
}

/// Time keys of the prepared rows (#257). Equal keys are one timestamp.
#[derive(Clone, Debug, Default)]
pub struct RowKeys {
    pub train: Vec<f64>,
    pub validation: Option<Vec<f64>>,
    /// The pooled test block, in the order of [`Prepared::test`].
    pub test: Vec<f64>,
}

/// Raw scale-column values of the prepared rows (#254).
#[derive(Clone, Debug, Default)]
pub struct TargetScale {
    pub train: Vec<f64>,
    pub validation: Option<Vec<f64>>,
    /// The pooled test block, in the order of [`Prepared::test`].
    pub test: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Data preparation (issue #2)
// ---------------------------------------------------------------------------

/// How to handle a missing cell in a used column.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FillMethod {
    /// Leave it missing (today's behaviour; the default).
    None,
    /// Drop any row with a missing value in a used column.
    Drop,
    /// Column mean, computed from the training rows.
    Mean,
    /// Column median, computed from the training rows.
    Median,
    /// A literal zero.
    Zero,
    /// The previous non-missing value in the same side, in row order.
    Previous,
    /// Linear interpolation between the neighbouring non-missing values in the
    /// same side, in row order.
    Interpolate,
}

impl FillMethod {
    pub fn name(self) -> &'static str {
        match self {
            FillMethod::None => "none",
            FillMethod::Drop => "drop",
            FillMethod::Mean => "mean",
            FillMethod::Median => "median",
            FillMethod::Zero => "zero",
            FillMethod::Previous => "previous",
            FillMethod::Interpolate => "interpolate",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(FillMethod::None),
            "drop" | "ignore" => Ok(FillMethod::Drop),
            "mean" => Ok(FillMethod::Mean),
            "median" => Ok(FillMethod::Median),
            "zero" | "0" => Ok(FillMethod::Zero),
            "previous" | "prev" | "forward" => Ok(FillMethod::Previous),
            "interpolate" | "linear" | "interp" => Ok(FillMethod::Interpolate),
            other => Err(format!(
                "unknown --fill method '{}' (expected none, drop, mean, median, zero, previous or interpolate)",
                other
            )),
        }
    }
}

/// What to subtract before the search (the `--center` option).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Center {
    Mean,
    Median,
    Min,
    Max,
    None,
}

impl Center {
    pub fn name(self) -> &'static str {
        match self {
            Center::Mean => "mean",
            Center::Median => "median",
            Center::Min => "min",
            Center::Max => "max",
            Center::None => "none",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mean" => Ok(Center::Mean),
            "median" => Ok(Center::Median),
            "min" | "lower" => Ok(Center::Min),
            "max" | "upper" => Ok(Center::Max),
            "none" | "off" => Ok(Center::None),
            other => Err(format!(
                "unknown --center '{}' (expected mean, median, min, max or none)",
                other
            )),
        }
    }
}

/// What to divide by before the search (the `--scale` option).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Scale {
    Std,
    Iqr,
    Range,
    None,
}

impl Scale {
    pub fn name(self) -> &'static str {
        match self {
            Scale::Std => "std",
            Scale::Iqr => "iqr",
            Scale::Range => "range",
            Scale::None => "none",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "std" | "sd" | "standard-deviation" | "standard_deviation" => Ok(Scale::Std),
            "iqr" => Ok(Scale::Iqr),
            "range" | "minmax" | "min-max" => Ok(Scale::Range),
            "none" | "off" => Ok(Scale::None),
            other => Err(format!(
                "unknown --scale '{}' (expected std, iqr, range or none)",
                other
            )),
        }
    }
}

/// A parsed row filter. The tree was parsed against `vars`, so input indices in
/// the tree refer to positions in this slice.
#[derive(Clone)]
pub struct Filter {
    pub tree: Node,
    pub vars: Vec<String>,
    /// Human-readable form, for the report.
    pub expression: String,
}

/// Distinct `Input` indices of a row expression, in order of first use.
fn filter_inputs(node: &Node, out: &mut Vec<usize>) {
    if node.op == crate::expr::Op::Input && !out.contains(&(node.val as usize)) {
        out.push(node.val as usize);
    }
    for k in &node.kids {
        filter_inputs(k, out);
    }
}

/// Store columns a row expression reads, in order of first use. `Err` carries
/// the parse error when the expression does not parse against `names`.
pub fn row_expr_columns(src: &str, names: &[String]) -> Result<Vec<String>, String> {
    let tree = crate::expr::parse(src, names).map_err(|e| e.to_string())?;
    let mut idx = Vec::new();
    filter_inputs(&tree, &mut idx);
    Ok(idx.into_iter().map(|i| names[i].clone()).collect())
}

/// Opt-in data preparation. Every default reproduces the behaviour before
/// issue #2: no filling, no outlier removal, no smoothing, mean/std
/// normalisation and no row filter.
#[derive(Clone)]
pub struct PrepSpec {
    pub fill: FillMethod,
    /// Drop rows more than this many interquartile ranges from the column
    /// median (training rows define the bounds).
    pub outlier_iqr: Option<f64>,
    /// Moving-average window in rows (`0` disables it). Trailing by default.
    pub smooth: usize,
    /// #110: use the centred window (reads future bars). Explicit opt-in only.
    pub smooth_centred: bool,
    /// #110: allow `--fill interpolate` on time-ordered data (it reads the
    /// next bar). Off by default.
    pub allow_interpolate: bool,
    pub center: Center,
    pub scale: Scale,
    pub filter: Option<Filter>,
    /// Datatype per input variable, aligned with `vars` after [`apply_dtypes`]
    /// expansion. Empty means every input is continuous. A `Boolean` column is
    /// never centred or scaled (see `docs/variable-types.md`).
    pub dtypes: Vec<DType>,
}

impl Default for PrepSpec {
    fn default() -> Self {
        PrepSpec {
            fill: FillMethod::None,
            outlier_iqr: None,
            smooth: 0,
            smooth_centred: false,
            allow_interpolate: false,
            center: Center::Mean,
            scale: Scale::Std,
            filter: None,
            dtypes: Vec::new(),
        }
    }
}

/// Counts and methods actually used during preparation, for the report and the
/// `preparation` object in `--json` / `--ndjson`.
#[derive(Clone)]
pub struct PrepReport {
    pub fill: &'static str,
    /// Rows with at least one cell filled.
    pub rows_filled: usize,
    pub rows_dropped_missing: usize,
    pub rows_dropped_outlier: usize,
    /// Number of cells replaced by a smoothing window.
    pub smoothed: usize,
    pub center: &'static str,
    pub scale: &'static str,
    /// Rows removed by `--filter`.
    pub filtered: usize,
    /// Data rows dropped by `--skip-malformed` because their field count did
    /// not match the header.
    pub rows_skipped_malformed: usize,
    /// #110: smoothing window orientation (`trailing` or `centred`).
    pub smooth_mode: &'static str,
    /// #110: time-column hazards. Empty unit means no `--time` column.
    pub time_unit: String,
    pub time_rows: usize,
    /// Rows whose numeric instant repeats an earlier row (after unit scaling).
    pub time_duplicates: usize,
    /// Rows where the time value decreases relative to the previous row.
    pub time_non_monotonic: usize,
    /// The duplicate and non-monotonic counts are per group (a panel).
    pub time_grouped: bool,
    /// Numeric rows rescaled from ms/us/ns to seconds.
    pub time_converted: usize,
    /// #112: the memory guard's estimate for this CSV and its basis. `None`
    /// for a `.rcsb` store or when the source did not go through the CSV guard.
    pub memory_estimate: Option<CsvEstimate>,
    /// #112: the header-derived store estimate. `None` for a CSV source.
    pub store_estimate: Option<crate::memory::MemoryEstimate>,
    /// #490: `on` when the store read was projected, else the reason it was not.
    pub store_projection: Option<String>,
    /// #112: `Some(true)` when the full store/CSV rows were used, `Some(false)`
    /// for an explicit `--sample-rows` sample, `None` when not a store.
    pub full_rows: Option<bool>,
    /// #112: rows selected by an explicit `--sample-rows`.
    pub sampled_rows: Option<usize>,
}

impl Default for PrepReport {
    fn default() -> Self {
        PrepReport {
            fill: "none",
            rows_filled: 0,
            rows_dropped_missing: 0,
            rows_dropped_outlier: 0,
            smoothed: 0,
            center: "mean",
            scale: "std",
            filtered: 0,
            rows_skipped_malformed: 0,
            smooth_mode: "trailing",
            time_unit: String::new(),
            time_rows: 0,
            time_duplicates: 0,
            time_non_monotonic: 0,
            time_grouped: false,
            time_converted: 0,
            memory_estimate: None,
            store_estimate: None,
            store_projection: None,
            full_rows: None,
            sampled_rows: None,
        }
    }
}

impl PrepReport {
    /// True when at least one non-default transformation ran.
    pub fn active(&self) -> bool {
        self.fill != "none"
            || self.rows_dropped_missing > 0
            || self.rows_dropped_outlier > 0
            || self.smoothed > 0
            || self.center != "mean"
            || self.scale != "std"
            || self.filtered > 0
            || self.rows_skipped_malformed > 0
            || self.smoothed > 0
    }

    /// One short, commented line per active transformation. `params` carries
    /// the raw option values that are not part of the counts.
    pub fn text_lines(&self, outlier_iqr: Option<f64>, smooth: usize) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(m) = self.memory_estimate {
            out.push(format!(
                "# preparation: memory estimate {} B from {} rows x {} columns ({} used); \
                 basis: text {} B + table {} B + preparation {} B + slack {} B",
                m.total_bytes,
                m.rows,
                m.cols,
                m.used_cols,
                m.text_bytes,
                m.table_bytes,
                m.prep_bytes,
                m.slack_bytes
            ));
        }
        if let Some(m) = self.store_estimate {
            out.push(format!(
                "# preparation: memory estimate {} B from store header: {} rows x {} columns \
                 ({} search + {} scan used); basis: storage {} B + directory/group {} B + \
                 search {} B + fit {} B + fixed {} B + slack {} B{}",
                m.total_bytes,
                m.rows,
                m.cols,
                m.used_cols,
                m.scan_cols,
                m.storage_bytes,
                m.directory_bytes.saturating_add(m.group_buffer_bytes),
                m.search_bytes,
                m.fit_copy_bytes,
                m.fixed_bytes,
                m.slack_bytes,
                if m.saturated { " (saturated: at least)" } else { "" }
            ));
            if m.saturated {
                out.push(
                    "# preparation: warning: the store estimate saturated u64; the real \
                     footprint is at least this large"
                        .to_string(),
                );
            }
            if self.full_rows == Some(false) {
                out.push(format!(
                    "# preparation: warning: full_rows=false; used an explicit {}-row sample, \
                     not the full store",
                    self.sampled_rows.unwrap_or(m.rows)
                ));
            }
        }
        if self.fill != "none" || self.rows_dropped_missing > 0 {
            out.push(format!(
                "# preparation: fill={} rows_filled={} rows_dropped_missing={}",
                self.fill, self.rows_filled, self.rows_dropped_missing
            ));
        }
        if let Some(k) = outlier_iqr {
            if k > 0.0 {
                out.push(format!(
                    "# preparation: outlier-iqr={} rows_dropped_outlier={}",
                    k, self.rows_dropped_outlier
                ));
            }
        }
        if smooth > 0 {
            out.push(format!(
                "# preparation: smooth={} mode={} cells_smoothed={}",
                smooth, self.smooth_mode, self.smoothed
            ));
            if self.smooth_mode == "centred" {
                out.push(
                    "# preparation: warning: centred smoothing reads future bars (look-ahead)"
                        .to_string(),
                );
            }
        }
        if self.center != "mean" || self.scale != "std" {
            out.push(format!(
                "# preparation: center={} scale={}",
                self.center, self.scale
            ));
        }
        if self.filtered > 0 {
            out.push(format!(
                "# preparation: filter removed {} row(s)",
                self.filtered
            ));
        }
        if self.rows_skipped_malformed > 0 {
            out.push(format!(
                "# preparation: --skip-malformed dropped {} ragged row(s)",
                self.rows_skipped_malformed
            ));
        }
        if !self.time_unit.is_empty() {
            out.push(format!(
                "# preparation: time unit={} rows={} duplicates={} non_monotonic={} converted={}",
                self.time_unit,
                self.time_rows,
                self.time_duplicates,
                self.time_non_monotonic,
                self.time_converted
            ));
            if self.time_duplicates > 0 {
                let scope = if self.time_grouped { " within a group" } else { "" };
                out.push(format!(
                    "# preparation: warning: {} duplicate time instant(s){}; de-duplicate by \
                     instant before a temporal split",
                    self.time_duplicates, scope
                ));
            }
            if self.time_non_monotonic > 0 {
                let scope = if self.time_grouped { " within a group" } else { "" };
                out.push(format!(
                    "# preparation: warning: time is not monotonic{} in row order ({} step(s)); \
                     rows were ordered for the split, check the source",
                    scope, self.time_non_monotonic
                ));
            }
        }
        out
    }

    /// The `preparation` object shared by `--json` and `--ndjson`.
    pub fn json(&self) -> String {
        let memory = match self.memory_estimate {
            Some(m) => format!(
                "{{\"estimate_bytes\":{},\"rows\":{},\"columns\":{},\"used_columns\":{},\
                 \"text_bytes\":{},\"table_bytes\":{},\"preparation_bytes\":{},\
                 \"slack_bytes\":{},\"basis\":\"rows x columns\"}}",
                m.total_bytes,
                m.rows,
                m.cols,
                m.used_cols,
                m.text_bytes,
                m.table_bytes,
                m.prep_bytes,
                m.slack_bytes
            ),
            None => "null".to_string(),
        };
        let store = match self.store_estimate {
            Some(m) => format!(
                "{{\"estimate_bytes\":{},\"rows\":{},\"columns\":{},\"used_columns\":{},\
                 \"scan_columns\":{},\"projected_columns\":{},\"storage_bytes\":{},\
                 \"directory_bytes\":{},\"group_buffer_bytes\":{},\"search_bytes\":{},\
                 \"fit_copy_bytes\":{},\"ring_bytes\":{},\"device_tile_bytes\":{},\
                 \"fixed_bytes\":{},\"slack_bytes\":{},\"saturated\":{},\
                 \"projection\":\"{}\",\
                 \"basis\":\"store header: dtypes + row groups + projection\"}}",
                m.total_bytes,
                m.rows,
                m.cols,
                m.used_cols,
                m.scan_cols,
                m.projected_cols,
                m.storage_bytes,
                m.directory_bytes,
                m.group_buffer_bytes,
                m.search_bytes,
                m.fit_copy_bytes,
                m.ring_bytes,
                m.device_tile_bytes,
                m.fixed_bytes,
                m.slack_bytes,
                m.saturated,
                self.store_projection.as_deref().unwrap_or("none")
            ),
            None => "null".to_string(),
        };
        let full_rows = match self.full_rows {
            Some(v) => v.to_string(),
            None => "null".to_string(),
        };
        let sampled_rows = match self.sampled_rows {
            Some(v) => v.to_string(),
            None => "null".to_string(),
        };
        format!(
            "{{\"fill\":\"{}\",\"rows_filled\":{},\"rows_dropped_missing\":{},\"rows_dropped_outlier\":{},\"smoothed\":{},\"smooth_mode\":\"{}\",\"center\":\"{}\",\"scale\":\"{}\",\"filtered\":{},\"rows_skipped_malformed\":{},\"time_unit\":\"{}\",\"time_rows\":{},\"time_duplicates\":{},\"time_non_monotonic\":{},\"time_converted\":{},\"memory\":{},\"store_memory\":{},\"full_rows\":{},\"sampled_rows\":{}}}",
            self.fill,
            self.rows_filled,
            self.rows_dropped_missing,
            self.rows_dropped_outlier,
            self.smoothed,
            self.smooth_mode,
            self.center,
            self.scale,
            self.filtered,
            self.rows_skipped_malformed,
            self.time_unit,
            self.time_rows,
            self.time_duplicates,
            self.time_non_monotonic,
            self.time_converted,
            memory,
            store,
            full_rows,
            sampled_rows
        )
    }
}

/// #110: describe the time column without changing it: detected unit,
/// duplicate instants (by numeric instant, so `1673343780` and
/// `1673343780.0` collide) and non-monotonic steps in row order.
struct TimeHazards {
    unit: String,
    rows: usize,
    duplicates: usize,
    non_monotonic: usize,
    converted: usize,
    grouped: bool,
}

fn time_hazards(t: &Table, spec: &SplitSpec) -> TimeHazards {
    let mut out = TimeHazards {
        unit: String::new(),
        rows: 0,
        duplicates: 0,
        non_monotonic: 0,
        converted: 0,
        grouped: false,
    };
    let Some(col) = spec.time_col else {
        return out;
    };
    if col >= t.n_cols() {
        return out;
    }
    let n = t.len();
    let numeric = t.numeric[col];
    let mut vals: Vec<f64> = if numeric {
        t.col(col).to_vec()
    } else if let Some(d) = t.dict(col) {
        (0..n).map(|r| parse_time(d.text(r)).unwrap_or(f64::NAN)).collect()
    } else {
        t.col(col).to_vec()
    };
    out.rows = n;
    let mut unit = "s";
    let mut factor = 1.0;
    if numeric {
        let (lo, hi) = vals
            .iter()
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        // Same disjoint epoch windows as the strict parser in #130. Small
        // columns are a plain index/seconds axis and keep their meaning.
        let units = [
            ("s", 1.0, 1.0e8, 4.2e9),
            ("ms", 1e-3, 1.0e11, 4.2e12),
            ("us", 1e-6, 1.0e14, 4.2e15),
            ("ns", 1e-9, 1.0e17, 4.2e18),
        ];
        if lo >= 0.0 && hi < 1.0e8 {
            // index-like
        } else {
            for (name, f, a, b) in units {
                if lo >= a && hi <= b {
                    unit = name;
                    factor = f;
                    break;
                }
            }
        }
        if unit != "s" {
            out.converted = vals.iter().filter(|v| v.is_finite()).count();
        }
    }
    if factor != 1.0 {
        for v in vals.iter_mut() {
            if v.is_finite() {
                *v *= factor;
            }
        }
    }
    let groups: Option<Vec<usize>> = spec
        .group_col
        .filter(|&gc| gc < t.n_cols())
        .map(|gc| group_ids(t, gc).0);
    out.grouped = groups.is_some();
    let mut seen: HashSet<(usize, u64)> = HashSet::new();
    let mut prev: HashMap<usize, f64> = HashMap::new();
    for (r, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let g = groups.as_ref().map_or(0, |g| g[r]);
        if !seen.insert((g, v.to_bits())) {
            out.duplicates += 1;
        }
        if let Some(p) = prev.insert(g, v) {
            if v < p {
                out.non_monotonic += 1;
            }
        }
    }
    out.unit = unit.to_string();
    out
}

/// Build normalised train/test samples. Returns (train, test, means, stds).
///
/// Backwards-compatible wrapper around [`prepare_full`] using a random split.
pub fn prepare(
    t: &Table,
    vars: &[String],
    target: &str,
    test_frac: f64,
    rng: &mut Mt,
) -> Result<(Sample, Sample, Vec<f64>, Vec<f64>), String> {
    let spec = SplitSpec {
        test_frac,
        ..Default::default()
    };
    let p = prepare_full(t, vars, target, &spec, rng)?;
    Ok((p.train, p.test, p.means, p.stds))
}

/// Resolve the input columns and the target column, validating that they are
/// numeric and distinct. Shared by [`prepare_full`] and [`cv_folds`].
fn resolve_columns(t: &Table, vars: &[String], target: &str) -> Result<(Vec<usize>, usize), String> {
    let var_idx: Vec<usize> = vars
        .iter()
        .map(|v| {
            let j = t.index_of(v)?;
            if !t.numeric[j] {
                return Err(format!(
                    "column '{}' is not numeric and cannot be used as an input variable",
                    v
                ));
            }
            if v == target {
                return Err(format!("column '{}' is both the target and an input", v));
            }
            Ok(j)
        })
        .collect::<Result<_, _>>()?;
    let tgt_idx = t.index_of(target)?;
    if !t.numeric[tgt_idx] {
        return Err(format!("target column '{}' is not numeric", target));
    }
    Ok((var_idx, tgt_idx))
}

/// Multi-output variant of [`resolve_columns`] (issue #15): every named target
/// must be numeric, distinct and none may also be an input.
fn resolve_columns_multi(
    t: &Table,
    vars: &[String],
    targets: &[&str],
) -> Result<(Vec<usize>, Vec<usize>), String> {
    if targets.is_empty() {
        return Err("no target column was given".to_string());
    }
    let mut var_idx = Vec::with_capacity(vars.len());
    for v in vars {
        let j = t.index_of(v)?;
        if !t.numeric[j] {
            return Err(format!(
                "column '{}' is not numeric and cannot be used as an input variable",
                v
            ));
        }
        if targets.iter().any(|t| *t == v.as_str()) {
            return Err(format!("column '{}' is both a target and an input", v));
        }
        var_idx.push(j);
    }
    let mut tgt_idx = Vec::with_capacity(targets.len());
    for target in targets {
        let j = t.index_of(target)?;
        if !t.numeric[j] {
            return Err(format!("target column '{}' is not numeric", target));
        }
        if tgt_idx.contains(&j) {
            return Err(format!("target column '{}' was named more than once", target));
        }
        tgt_idx.push(j);
    }
    Ok((var_idx, tgt_idx))
}

/// Resolve and validate the `--weight` column. Returns its index, or `None`
/// when no weight column was requested.
fn resolve_weight_column(t: &Table, weight: Option<&str>) -> Result<Option<usize>, String> {
    let Some(name) = weight else {
        return Ok(None);
    };
    let j = match t.names.iter().position(|n| n == name) {
        Some(j) => j,
        None => {
            return Err(format!(
                "weight column '{}' not found (columns: {:?})",
                name, t.names
            ))
        }
    };
    if !t.numeric[j] {
        return Err(format!(
            "weight column '{}' is not numeric; weights must be finite and >= 0",
            name
        ));
    }
    Ok(Some(j))
}

/// Check the weight values as a whole: every value finite and `>= 0`, and at
/// least one strictly positive. The error names the column and the number of
/// offending rows.
fn validate_weights(name: &str, w: &[f64]) -> Result<(), String> {
    let non_finite = w.iter().filter(|v| !v.is_finite()).count();
    if non_finite > 0 {
        return Err(format!(
            "weight column '{}' has {} non-finite value(s); weights must be finite and >= 0",
            name, non_finite
        ));
    }
    let negative = w.iter().filter(|&&v| v < 0.0).count();
    if negative > 0 {
        return Err(format!(
            "weight column '{}' has {} negative value(s); weights must be finite and >= 0",
            name, negative
        ));
    }
    if w.iter().all(|&v| v == 0.0) {
        return Err(format!(
            "weight column '{}' is all zero; at least one row must have a positive weight",
            name
        ));
    }
    Ok(())
}

// #133: test-only count of row-major `cells` copies built by preparation.
#[cfg(test)]
thread_local! {
    static CELL_COPIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub fn prepare_full(
    t: &Table,
    vars: &[String],
    target: &str,
    spec: &SplitSpec,
    rng: &mut Mt,
) -> Result<Prepared, String> {
    prepare_full_with(t, vars, target, spec, rng, &PrepSpec::default())
}

/// Build normalised train/test samples after applying the opt-in preparation
/// in `prep`.
///
/// Order is what keeps the split honest:
///
/// 1. the row filter selects rows, then the train/test split is drawn;
/// 2. missing values are filled or dropped using statistics from the **training
///    rows only** (a `previous`/`interpolate` fill never crosses the boundary);
/// 3. outlier bounds are the training median and IQR;
/// 4. smoothing runs inside each side, so a training window never reads a test
///    value;
/// 5. centre/scale are computed from the surviving training rows and applied to
///    both sides. `means`/`stds` remain the affine denormalisation constants, so
///    a printed formula is always in original units.
pub fn prepare_full_with(
    t: &Table,
    vars: &[String],
    target: &str,
    spec: &SplitSpec,
    rng: &mut Mt,
    prep: &PrepSpec,
) -> Result<Prepared, String> {
    prepare_full_weighted_with(t, vars, target, None, spec, rng, prep)
}

/// Like [`prepare_full_with`], with an optional per-row weight column.
///
/// `weight` names a numeric column whose values become [`Sample::w`] on the
/// training sample, every test fold and the pooled test sample. The column is
/// never an input variable. Its values are validated **after** `--exclude` and
/// `--filter` have selected the population and must be finite, non-negative and
/// not all zero; the error names the column and the number of offending rows.
/// When `weight` is `None` the samples carry an empty `w` and every calculation
/// is bit-for-bit the unweighted one.
pub fn prepare_full_weighted_with(
    t: &Table,
    vars: &[String],
    target: &str,
    weight: Option<&str>,
    spec: &SplitSpec,
    rng: &mut Mt,
    prep: &PrepSpec,
) -> Result<Prepared, String> {
    prepare_full_targets_weighted_with(t, vars, &[target], weight, spec, rng, prep)
}

/// Multi-target preparation (issue #15). The split, missing-value handling,
/// outlier bounds, smoothing and input normalisation are computed **once** over
/// every target, so all outputs stay row-aligned by construction. The single
/// target wrapper above is the identical code path with a one-element slice.
pub fn prepare_full_targets_weighted_with(
    t: &Table,
    vars: &[String],
    targets: &[&str],
    weight: Option<&str>,
    spec: &SplitSpec,
    rng: &mut Mt,
    prep: &PrepSpec,
) -> Result<Prepared, String> {
    prepare_full_targets_weighted_inner(t, vars, targets, weight, spec, rng, prep, false)
}

/// Like [`prepare_full_targets_weighted_with`], also returning the raw table row
/// ids of the prepared training sample (`Prepared::train_indices`).
///
/// Collecting the ids costs one `usize` per training row, so it is opt-in: the
/// CLI requests it only for a resident `.rcsb` store under
/// `--fit-strategy stream`, where the ids let [`crate::fit::StoreRows`] re-read
/// the same training rows from disk without keeping the sample resident.
pub fn prepare_full_targets_weighted_with_indices(
    t: &Table,
    vars: &[String],
    targets: &[&str],
    weight: Option<&str>,
    spec: &SplitSpec,
    rng: &mut Mt,
    prep: &PrepSpec,
) -> Result<Prepared, String> {
    prepare_full_targets_weighted_inner(t, vars, targets, weight, spec, rng, prep, true)
}

// #1074: test-only count of cells a row expression reads.
#[cfg(test)]
thread_local! {
    static FILTER_CELL_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// A row expression bound to the columns it reads.
struct RowFilter<'a> {
    tree: &'a Node,
    /// (position in `Filter::vars`, column values) of every input the tree names.
    inputs: Vec<(usize, &'a [f64])>,
    /// One slot per `Filter::vars` entry; only the `inputs` positions are written.
    vals: Vec<f64>,
}

impl<'a> RowFilter<'a> {
    fn new(f: &'a Filter, t: &'a Table) -> Result<Self, String> {
        let cols: Vec<usize> = f
            .vars
            .iter()
            .map(|v| t.index_of(v))
            .collect::<Result<_, _>>()?;
        let mut used = Vec::new();
        filter_inputs(&f.tree, &mut used);
        let inputs = used
            .into_iter()
            .filter(|&p| p < cols.len())
            .map(|p| (p, t.col(cols[p])))
            .collect();
        Ok(RowFilter {
            tree: &f.tree,
            inputs,
            vals: vec![0.0; f.vars.len()],
        })
    }

    #[inline]
    fn holds(&mut self, r: usize) -> bool {
        for &(p, col) in &self.inputs {
            self.vals[p] = col.get(r).copied().unwrap_or(f64::NAN);
        }
        #[cfg(test)]
        FILTER_CELL_READS.with(|n| n.set(n.get() + self.inputs.len()));
        expr::eval(self.tree, &self.vals) > 0.0
    }
}

/// The rows that survive `--exclude` and then `--filter`: the population every
/// split and every cross-validation fold is drawn from.
pub fn population_mask(t: &Table, spec: &SplitSpec, prep: &PrepSpec) -> Result<Vec<bool>, String> {
    population_mask_counted(t, spec, prep).map(|(keep, _, _)| keep)
}

fn population_mask_counted(
    t: &Table,
    spec: &SplitSpec,
    prep: &PrepSpec,
) -> Result<(Vec<bool>, usize, usize), String> {
    let mut excluded_count = 0usize;
    let mut keep_row = vec![true; t.len()];
    if let Some(x) = &spec.exclude {
        let mut rf = RowFilter::new(x, t)?;
        for r in 0..t.len() {
            if rf.holds(r) {
                excluded_count += 1;
                keep_row[r] = false;
            }
        }
        if !keep_row.iter().any(|&b| b) {
            return Err("--exclude removed every row".to_string());
        }
    }
    let mut filtered_count = 0usize;
    if let Some(f) = &prep.filter {
        let mut rf = RowFilter::new(f, t)?;
        for r in 0..t.len() {
            if !keep_row[r] {
                continue;
            }
            let kept = rf.holds(r);
            if !kept {
                keep_row[r] = false;
                filtered_count += 1;
            }
        }
        if !keep_row.iter().any(|&b| b) {
            return Err("--filter kept no rows".to_string());
        }
    }
    Ok((keep_row, excluded_count, filtered_count))
}

/// Integer columns of the table whose finite values are plausible epoch seconds.
fn epoch_int_columns(t: &Table) -> Vec<usize> {
    (0..t.names.len())
        .filter(|&c| {
            let Some(v) = t.ints(c) else { return false };
            let (lo, hi) = v
                .iter()
                .copied()
                .filter(|&x| x != i64::MIN)
                .fold((i64::MAX, i64::MIN), |(a, b), x| (a.min(x), b.max(x)));
            lo <= hi && crate::lockbox::plausible_epoch_seconds(lo as f64, hi as f64)
        })
        .collect()
}

/// The single place that names the column holding the row time stamps for the
/// declared locked test. Without a declaration it is the `--time` column.
/// With a declaration and no `--time`, it is the one integer column of the
/// table that holds epoch seconds; zero or several is a usage error.
pub fn lockbox_time_column(t: &Table, spec: &SplitSpec) -> Result<Option<usize>, String> {
    let Some(d) = spec.strict_lockbox() else {
        return Ok(spec.time_col);
    };
    if spec.time_col.is_some() {
        return Ok(spec.time_col);
    }
    let found = epoch_int_columns(t);
    match found.as_slice() {
        [c] => Ok(Some(*c)),
        _ => Err(format!(
            "the data declares a locked test {}; pass --time <epoch-seconds column> so every split side can be checked{}",
            d.describe(),
            if found.is_empty() {
                " (no integer epoch-seconds column found)".to_string()
            } else {
                let names: Vec<&str> = found.iter().map(|&c| t.names[c].as_str()).collect();
                format!(" (candidates: {})", names.join(", "))
            }
        )),
    }
}

/// Row stamps for the declared-range checks, whole seconds, in table row
/// order. `None` when no declaration applies or no time column exists.
/// With a declaration the column must parse and hold epoch seconds.
pub fn lockbox_stamps(t: &Table, spec: &SplitSpec) -> Result<Option<(usize, Vec<f64>)>, String> {
    let Some(tc) = lockbox_time_column(t, spec)? else {
        return Ok(None);
    };
    let name = t.names.get(tc).map(String::as_str).unwrap_or("time");
    let keys = match time_keys_with(t, tc, &spec.time) {
        Ok((keys, _)) => keys,
        Err(e) => match spec.strict_lockbox() {
            Some(d) => {
                return Err(format!(
                    "the data declares a locked test {}; time column '{}' cannot be read: {}",
                    d.describe(),
                    name,
                    e
                ))
            }
            None => return Ok(None),
        },
    };
    if let Some(d) = spec.strict_lockbox() {
        let (lo, hi) = keys
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
        if !crate::lockbox::plausible_epoch_seconds(lo, hi) {
            let others: Vec<&str> = epoch_int_columns(t)
                .into_iter()
                .filter(|&c| c != tc)
                .map(|c| t.names[c].as_str())
                .collect();
            return Err(format!(
                "the data declares a locked test {}; time column '{}' is not epoch seconds{}",
                d.describe(),
                name,
                if others.is_empty() {
                    String::new()
                } else {
                    format!(" (the table has epoch-seconds column(s): {})", others.join(", "))
                }
            ));
        }
    }
    Ok(Some((tc, keys)))
}

/// Seconds before a declared locked test whose rows are refused: the target
/// spec's required purge, else the protocol default.
fn boundary_purge(spec: &SplitSpec) -> i64 {
    spec.purge_seconds
        .or(spec.boundary_purge_seconds)
        .unwrap_or(crate::protocol::DEFAULT_PURGE_SECONDS)
        .ceil() as i64
}

/// The declared range whose embargo is at least the target spec's purge: a row
/// within one label window after the end shares returns with the last locked
/// labels. Without a spec the declared embargo stands.
fn label_floored(d: &crate::lockbox::Declared, spec: &SplitSpec) -> crate::lockbox::Declared {
    let mut d = *d;
    if let Some(p) = spec.purge_seconds.or(spec.boundary_purge_seconds) {
        let p = p.ceil() as i64;
        if p > d.embargo.seconds {
            d.embargo = crate::lockbox::Embargo { seconds: p, source: crate::lockbox::EmbargoSource::LabelPurge };
        }
    }
    d
}

/// Cross-validation guard: every kept row is a potential training or test row
/// of some fold. The declared locked test is always checked, whatever
/// `allow_lockbox` says; the 2026H2 box only without it.
pub fn check_cv_lockbox(
    t: &Table,
    spec: &SplitSpec,
    keep: &[bool],
    allow_lockbox: bool,
) -> Result<(), String> {
    let Some((tc, keys)) = lockbox_stamps(t, spec)? else {
        return Ok(());
    };
    let name = t.names.get(tc).map(String::as_str).unwrap_or("time");
    let mut times: Vec<i64> = Vec::new();
    let mut unstamped = 0usize;
    for (i, k) in keys.iter().enumerate() {
        if !keep.get(i).copied().unwrap_or(true) {
            continue;
        }
        if k.is_finite() {
            times.push(k.floor() as i64);
        } else {
            unstamped += 1;
        }
    }
    if !allow_lockbox {
        crate::lockbox::Guard::for_run(spec.declared_lockbox.as_ref(), false).check_times("cross-validation rows", &times)?;
    }
    if let Some(d) = &spec.declared_lockbox {
        if unstamped > 0 && spec.strict_lockbox().is_some() {
            return Err(format!(
                "{} row(s) of the cross-validation rows have no time stamp; the declared locked test cannot be checked",
                unstamped
            ));
        }
        label_floored(d, spec).check_times("cross-validation rows", name, &times, boundary_purge(spec))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_full_targets_weighted_inner(
    t: &Table,
    vars: &[String],
    targets: &[&str],
    weight: Option<&str>,
    spec: &SplitSpec,
    rng: &mut Mt,
    prep: &PrepSpec,
    collect_train_indices: bool,
) -> Result<Prepared, String> {
    // With an explicit --fill method, a junk token in an otherwise numeric
    // column is treated as a missing value (and then filled or dropped).
    // Without it the column stays non-numeric, exactly as before. #133: only
    // clone/scan the table when a named input or target is actually non-numeric;
    // an all-numeric store must not pay for a second full columnar image.
    let needs_coerce = prep.fill != FillMethod::None
        && (targets.iter().any(|name| {
            t.index_of(name)
                .map(|j| !t.numeric[j])
                .unwrap_or(false)
        }) || vars.iter().any(|name| {
            t.index_of(name)
                .map(|j| !t.numeric[j])
                .unwrap_or(false)
        }));
    let coerced = if needs_coerce {
        Some(coerce_numeric(t))
    } else {
        None
    };
    let t = coerced.as_ref().unwrap_or(t);
    // Keep the historical single-target resolver (and its error text) exactly;
    // the multi resolver only runs when there really are several targets.
    let (var_idx, tgt_idx) = if targets.len() == 1 {
        let (v, tgt) = resolve_columns(t, vars, targets[0])?;
        (v, vec![tgt])
    } else {
        resolve_columns_multi(t, vars, targets)?
    };
    let nt = tgt_idx.len();
    let weight_idx = resolve_weight_column(t, weight)?;
    let nv = var_idx.len();
    if !prep.dtypes.is_empty() && prep.dtypes.len() != nv {
        return Err(format!(
            "internal datatype plan has {} entries for {} input variables",
            prep.dtypes.len(),
            nv
        ));
    }
    let dtype_at = |j: usize| prep.dtypes.get(j).copied().unwrap_or(DType::Continuous);

    // 0. Explicit exclusions remove rows from the population (issue #3). They
    // run before the row filter, so `--exclude` can never be undone by it.
    // The population is a boolean view over the column-major table: no second
    // copy of the cells (and no text copy) is made while filtering.
    let (keep_row, excluded_count, filtered_count) = population_mask_counted(t, spec, prep)?;
    // With no `--exclude`/`--filter` the population is the whole table: borrow
    // it rather than copy a second columnar image.
    let filtered_owned;
    let filtered: &Table = if keep_row.iter().all(|&b| b) {
        t
    } else {
        filtered_owned = t.select(&keep_row);
        &filtered_owned
    };

    // Weights follow the rows through the split; validate them on the surviving
    // population (after --exclude / --filter) rather than on discarded rows.
    let weights_raw: Option<Vec<f64>> = match weight_idx {
        Some(j) => {
            let name = weight.unwrap_or("");
            let w: Vec<f64> = filtered.col(j).to_vec();
            validate_weights(name, &w)?;
            Some(w)
        }
        None => None,
    };
    let (mut train_idx, mut fold_idx, mut report, interval_validation) = if spec.mode == SplitMode::TemporalIntervals {
        if spec.validation_frac > 0.0 {
            return Err("--split-table sets the validation intervals; drop --validation-frac".to_string());
        }
        let (train, validation, folds, report) = interval_split(filtered, spec)?;
        (train, folds, report, validation)
    } else {
        let (train, folds, report) = build_split(filtered, spec, rng)?;
        (train, folds, report, Vec::new())
    };
    report.excluded_rows = excluded_count;
    if train_idx.is_empty() {
        return Err("training split is empty (reduce --test-frac)".to_string());
    }

    // #111: carve a chronological validation slice from the **end** of the
    // training period. Selection may use train/validation; the test block is a
    // lockbox and never influences which candidate wins. A purge of `gap` rows
    // stands between fit-train and validation, mirroring the test embargo.
    let mut validation_idx: Vec<usize> = interval_validation;
    if spec.validation_frac > 0.0 {
        if !(spec.validation_frac < 1.0) {
            return Err("--validation-frac must be in (0, 1)".to_string());
        }
        let order_keys = spec.time_col.map(|tc| time_keys(filtered, tc));
        let order: Vec<usize> = if let Some(keys) = &order_keys {
            let mut v = train_idx.clone();
            v.sort_by(|&a, &b| keys.cmp(a, b).then(a.cmp(&b)));
            v
        } else {
            // Without a time column the file order is the chronological order.
            let mut v = train_idx.clone();
            v.sort_unstable();
            v
        };
        let m = order.len();
        if m >= 2 {
            let want = ((m as f64) * spec.validation_frac).round() as usize;
            let vn = want.clamp(1, m - 1);
            let mut cut = m - vn;
            // #257: a timestamp never straddles fit-train and validation.
            if let Some(keys) = &order_keys {
                while cut > 0 && keys.cmp(order[cut - 1], order[cut]) == std::cmp::Ordering::Equal {
                    cut -= 1;
                }
            }
            let vn = m - cut;
            let gap = spec.gap.min(cut.saturating_sub(1));
            let fit_cut = cut - gap;
            validation_idx = order[cut..].to_vec();
            train_idx = order[..fit_cut].to_vec();
            report.purged_validation_rows = gap;
            report.notes.push(format!(
                "validation: held out the last {} of {} training row(s){}",
                vn,
                m,
                if gap > 0 {
                    format!(" after a {}-row purge between fit-train and validation", gap)
                } else {
                    String::new()
                }
            ));
        } else {
            report.notes.push(
                "validation slice requested but the training period has fewer than 2 rows; \
                 all training rows are used to fit"
                    .to_string(),
            );
        }
        if train_idx.is_empty() {
            return Err("--validation-frac left no rows to fit on".to_string());
        }
    }

    // #254: purge by time with the label end offset of the declared target.
    // The time axis is global, so cross-symbol overlap and misaligned
    // temporal-group series are covered too.
    let stamps = if spec.time_col.is_some() || spec.purge_seconds.is_some() {
        split_stamps(filtered, spec)?
    } else {
        None
    };
    if let Some(l) = spec.purge_seconds {
        let Some(st) = &stamps else {
            return Err(
                "target spec: a purge in seconds needs a time column holding epoch seconds \
                 (pass --time <column>)"
                    .to_string(),
            );
        };
        report.required_purge_seconds = Some(l);
        report.purge_source = "target_spec";
        let test_idx: Vec<usize> = fold_idx.iter().flatten().copied().collect();
        let test_times = sorted_finite(st, &test_idx);
        let before = train_idx.len() + validation_idx.len();
        train_idx = purge_near(st, std::mem::take(&mut train_idx), &test_times, l);
        validation_idx = purge_near(st, std::mem::take(&mut validation_idx), &test_times, l);
        report.purged_test_boundary_rows = before - train_idx.len() - validation_idx.len();
        if !validation_idx.is_empty() {
            let val_times = sorted_finite(st, &validation_idx);
            let before = train_idx.len();
            train_idx = purge_near(st, std::mem::take(&mut train_idx), &val_times, l);
            report.purged_validation_boundary_rows = before - train_idx.len();
        }
        if train_idx.is_empty() {
            return Err(format!(
                "training split is empty after purging {} row(s) within {}s of the validation or test rows",
                report.purged_test_boundary_rows + report.purged_validation_boundary_rows,
                l
            ));
        }
    }

    // #145: the search trains and scores on these rows, so both sides must be
    // clear of the lockbox unless the caller declared a final test.
    check_split_lockbox(filtered, spec, &train_idx, &validation_idx, &fold_idx, &mut report)?;

    let n = filtered.len();
    // Used columns: every input, then every target (one target in the
    // single-output case; issue #15 keeps all of them row-aligned here).
    let used_cols: Vec<usize> = var_idx.iter().copied().chain(tgt_idx.iter().copied()).collect();
    let nc = used_cols.len();
    // #133: a full row-major `cells` copy is only needed when a preparation
    // stage mutates a cell (fill / outlier / smoothing). The default path
    // (no fill, no outlier rule, no smoothing) reads the table directly, so the
    // preparation no longer duplicates every used column before sampling.
    // `Drop` only reads cells to set the row mask; it never mutates one, so it
    // must not trigger the row-major copy either.
    let mutating = !matches!(prep.fill, FillMethod::None | FillMethod::Drop)
        || prep.outlier_iqr.is_some_and(|k| k > 0.0)
        || prep.smooth > 1;
    #[cfg(test)]
    if mutating {
        CELL_COPIES.with(|n| n.set(n.get() + 1));
    }
    let mut cells: Option<Vec<Vec<f64>>> = if mutating {
        Some(
            (0..filtered.len())
                .map(|r| used_cols.iter().map(|&c| filtered.value(r, c)).collect())
                .collect(),
        )
    } else {
        None
    };
    // #133: when no stage needs a mutable copy, keep direct slices of the
    // columnar table. Reads then avoid the per-cell `Table::value` bounds and
    // `Option` chain on every row of every column.
    let direct_cols: Vec<&[f64]> = if cells.is_none() {
        used_cols.iter().map(|&c| filtered.col(c)).collect()
    } else {
        Vec::new()
    };
    let cell = |cells: &Option<Vec<Vec<f64>>>, r: usize, k: usize| -> f64 {
        match cells {
            Some(c) => c[r][k],
            None => direct_cols[k][r],
        }
    };
    let mut keep = vec![true; n];
    let mut row_filled = vec![false; n];
    let mut rows_dropped_missing = 0usize;
    // #493: rows that `--fill drop` removed only for a missing label; they
    // stay in the cross-section of a top-tercile book.
    let mut label_only_drop = vec![false; n];

    // #110: interpolation reads the next bar in each side. On a time-ordered
    // table that is look-ahead, so it needs an explicit opt-in.
    if prep.fill == FillMethod::Interpolate
        && !prep.allow_interpolate
        && (spec.time_col.is_some()
            || matches!(spec.mode, SplitMode::Temporal | SplitMode::TemporalGroup))
    {
        return Err(
            "--fill interpolate reads the next bar, which is look-ahead on time-ordered \
             data; use --fill previous or --fill drop, or pass --allow-interpolate if the \
             rows are not a time series"
                .to_string(),
        );
    }

    // #948: rows whose fit label is the only missing cell and whose book return is
    // finite stay in the book. Only `--fill none` and `--fill drop` leave a label gap.
    let book_only: Vec<bool> = match book_return(spec, filtered) {
        Some(ret) if nt == 1 && matches!(prep.fill, FillMethod::None | FillMethod::Drop) => (0..n)
            .map(|r| ret[r].is_finite() && cell(&cells, r, nv).is_nan() && (0..nv).all(|k| cell(&cells, r, k).is_finite()))
            .collect(),
        _ => Vec::new(),
    };
    let label_gap_kept = |r: usize| book_only.get(r).copied().unwrap_or(false);

    // 2. Missing values.
    match prep.fill {
        FillMethod::None => {
            // Leaving a gap in a used column would poison every evaluation: the
            // search would return an empty front and report `inf`/`NaN`
            // baselines while still exiting 0. That reads as "no structure
            // found" when the real answer is "you have gaps". Fail loudly and
            // name the columns and the fix.
            let mut detail: Vec<String> = Vec::new();
            let mut total = 0usize;
            for (k, &c) in used_cols.iter().enumerate() {
                let missing = (0..n)
                    .filter(|&r| cell(&cells, r, k).is_nan() && !(k == nv && label_gap_kept(r)))
                    .count();
                if missing > 0 {
                    total += missing;
                    let name = t
                        .names
                        .get(c)
                        .cloned()
                        .unwrap_or_else(|| format!("column {}", c));
                    detail.push(format!("{}: {}", name, missing));
                }
            }
            if total > 0 {
                return Err(format!(
                    "{} missing cell(s) in used columns ({}); pass --fill \
                     drop|mean|median|zero|previous|interpolate",
                    total,
                    detail.join(", ")
                ));
            }
        }
        FillMethod::Drop => {
            for r in 0..n {
                if !label_gap_kept(r) && (0..nc).any(|k| cell(&cells, r, k).is_nan()) {
                    keep[r] = false;
                    rows_dropped_missing += 1;
                    label_only_drop[r] = (0..nv).all(|k| cell(&cells, r, k).is_finite());
                }
            }
        }
        method => {
            // Training-only summary statistics.
            let stats: Vec<f64> = (0..nc)
                .map(|k| {
                    let mut vals: Vec<f64> = train_idx
                        .iter()
                        .filter_map(|&r| {
                            let v = cell(&cells, r, k);
                            if v.is_finite() {
                                Some(v)
                            } else {
                                None
                            }
                        })
                        .collect();
                    match method {
                        FillMethod::Mean => {
                            if vals.is_empty() {
                                0.0
                            } else {
                                vals.iter().sum::<f64>() / vals.len() as f64
                            }
                        }
                        FillMethod::Median => {
                            vals.sort_by(|a, b| {
                                a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            if vals.is_empty() {
                                0.0
                            } else {
                                quantile(&vals, 0.5)
                            }
                        }
                        _ => 0.0,
                    }
                })
                .collect();

            match method {
                FillMethod::Mean | FillMethod::Median | FillMethod::Zero => {
                    let cells = cells.as_mut().expect("fill requires a mutable copy");
                    for r in 0..n {
                        for k in 0..nc {
                            if cells[r][k].is_nan() {
                                cells[r][k] = stats[k];
                                row_filled[r] = true;
                            }
                        }
                    }
                }
                FillMethod::Previous => {
                    let cells = cells.as_mut().expect("fill requires a mutable copy");
                    for side in split_sides(&train_idx, &fold_idx, &validation_idx) {
                        let mut last: Vec<Option<f64>> = vec![None; nc];
                        for &r in &side {
                            for k in 0..nc {
                                if cells[r][k].is_nan() {
                                    if let Some(v) = last[k] {
                                        cells[r][k] = v;
                                        row_filled[r] = true;
                                    }
                                } else {
                                    last[k] = Some(cells[r][k]);
                                }
                            }
                        }
                    }
                }
                FillMethod::Interpolate => {
                    let cells = cells.as_mut().expect("fill requires a mutable copy");
                    for side in split_sides(&train_idx, &fold_idx, &validation_idx) {
                        for k in 0..nc {
                            let mut p = 0usize;
                            while p < side.len() {
                                if !cells[side[p]][k].is_nan() {
                                    p += 1;
                                    continue;
                                }
                                let start = p;
                                while p < side.len() && cells[side[p]][k].is_nan() {
                                    p += 1;
                                }
                                let end = p;
                                if start > 0 && end < side.len() {
                                    let a = cells[side[start - 1]][k];
                                    let b = cells[side[end]][k];
                                    let span = (end - start + 1) as f64;
                                    for (q, &r) in side.iter().enumerate().take(end).skip(start) {
                                        let t = (q - start + 1) as f64 / span;
                                        cells[r][k] = a + (b - a) * t;
                                        row_filled[r] = true;
                                    }
                                }
                            }
                        }
                    }
                }
                FillMethod::None | FillMethod::Drop => {}
            }
        }
    }

    // A requested fill that could not reach an edge (previous at the start of a
    // side, interpolation outside its two neighbours) leaves the row missing;
    // it is dropped rather than silently passed to the search.
    if !matches!(prep.fill, FillMethod::None | FillMethod::Drop) {
        for r in 0..n {
            if keep[r] && (0..nc).any(|k| cell(&cells, r, k).is_nan()) {
                keep[r] = false;
                rows_dropped_missing += 1;
            }
        }
    }
    let rows_filled = row_filled.iter().filter(|&&b| b).count();

    // A boolean input must still be exactly 0/1 after preparation. Fill methods
    // such as mean/median/interpolate can average two truth values into a
    // fraction, which would silently change the semantics of every logical
    // operator (and of `if`), so refuse it and name the column and the fix.
    for j in 0..nv {
        if dtype_at(j) != DType::Boolean {
            continue;
        }
        for r in 0..n {
            if !keep[r] {
                continue;
            }
            let v = cell(&cells, r, j);
            if !(v == 0.0 || v == 1.0) {
                let name = t
                    .names
                    .get(var_idx[j])
                    .cloned()
                    .unwrap_or_else(|| format!("column {}", var_idx[j]));
                return Err(format!(
                    "--fill {} produced value {} in boolean column '{}' (row {}); \
                     use --fill zero|drop|previous so the column stays 0/1",
                    prep.fill.name(),
                    v,
                    name,
                    r + 1
                ));
            }
        }
    }

    // 3. Outlier removal. Bounds come from the training rows only.
    let mut rows_dropped_outlier = 0usize;
    if let Some(k) = prep.outlier_iqr {
        if k > 0.0 {
            let mut bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); nc];
            for (col, bound) in bounds.iter_mut().enumerate() {
                let mut vals: Vec<f64> = train_idx
                    .iter()
                    .filter_map(|&r| {
                        let v = cell(&cells, r, col);
                        if keep[r] && v.is_finite() {
                            Some(v)
                        } else {
                            None
                        }
                    })
                    .collect();
                if vals.len() < 2 {
                    continue;
                }
                vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let med = quantile(&vals, 0.5);
                let iqr = quantile(&vals, 0.75) - quantile(&vals, 0.25);
                *bound = (med - k * iqr, med + k * iqr);
            }
            for r in 0..n {
                if !keep[r] {
                    continue;
                }
                let out = (0..nc).any(|c| {
                    let v = cell(&cells, r, c);
                    v.is_finite() && (v < bounds[c].0 || v > bounds[c].1)
                });
                if out {
                    keep[r] = false;
                    rows_dropped_outlier += 1;
                }
            }
        }
    }

    // 4. Smoothing, one side at a time so a training window cannot read a test
    // value (and vice versa).
    let mut smoothed = 0usize;
    if prep.smooth > 1 {
        for side in split_sides(&train_idx, &fold_idx, &validation_idx) {
            let side: Vec<usize> = side.into_iter().filter(|&r| keep[r]).collect();
            for col in 0..nc {
                // Smoothing a 0/1 column would create fractions and break the
                // truthiness contract; it applies to continuous inputs and the
                // target only.
                if col < nv && dtype_at(col) == DType::Boolean {
                    continue;
                }
                let cells_mut = cells.as_mut().expect("smoothing requires a mutable copy");
                smoothed += smooth_cells(
                    cells_mut,
                    &side,
                    col,
                    prep.smooth,
                    prep.smooth_centred,
                );
            }
        }
    }

    let want_context = spec.trading.as_ref().is_some_and(|c| c.cross_section);
    let context_of = |idx: &[usize]| -> Vec<usize> {
        if want_context {
            idx.iter().copied().filter(|&i| !keep[i] && label_only_drop[i]).collect()
        } else {
            Vec::new()
        }
    };
    let validation_context_idx = context_of(&validation_idx);
    let test_context_idx = context_of(&fold_idx.iter().flatten().copied().collect::<Vec<_>>());
    // Rows dropped by preparation leave both the training and test sets.
    train_idx.retain(|&i| keep[i]);
    validation_idx.retain(|&i| keep[i]);
    for f in fold_idx.iter_mut() {
        f.retain(|&i| keep[i]);
    }
    fold_idx.retain(|f| !f.is_empty());
    if train_idx.is_empty() {
        return Err("preparation removed every training row".to_string());
    }
    report.train_rows = train_idx.len();
    report.validation_rows = validation_idx.len();
    report.test_rows = fold_idx.iter().map(|f| f.len()).sum();
    report.folds = fold_idx.len().max(1);
    if let Some(st) = &stamps {
        let test_idx: Vec<usize> = fold_idx.iter().flatten().copied().collect();
        let test_times = sorted_finite(st, &test_idx);
        report.purge_seconds = min_distance(st, &train_idx, &test_times);
        if !validation_idx.is_empty() {
            let val_times = sorted_finite(st, &validation_idx);
            report.validation_purge_seconds = min_distance(st, &train_idx, &val_times);
        }
    }

    // #948: the books price every row with a finite return; the fit and every
    // statistic below read only the rows that also have a fit label.
    let mut book_idx: Option<BookIdx> = None;
    if book_only.iter().any(|&b| b) {
        let fit_less: Vec<bool> = (0..n).map(|r| keep[r] && cell(&cells, r, nv).is_nan()).collect();
        let test_union: Vec<usize> = fold_idx.iter().flatten().copied().collect();
        if train_idx.iter().chain(&validation_idx).chain(&test_union).any(|&i| fit_less[i]) {
            book_idx = Some(BookIdx {
                train: train_idx.clone(),
                validation: validation_idx.clone(),
                test: test_union.clone(),
            });
            train_idx.retain(|&i| !fit_less[i]);
            validation_idx.retain(|&i| !fit_less[i]);
            for f in fold_idx.iter_mut() {
                f.retain(|&i| !fit_less[i]);
            }
            fold_idx.retain(|f| !f.is_empty());
            let b = book_idx.as_ref().expect("set above");
            for (block, book_rows, fit_rows) in [
                ("training", b.train.len(), train_idx.len()),
                ("validation", b.validation.len(), validation_idx.len()),
                ("test", b.test.len(), fold_idx.iter().map(|f| f.len()).sum()),
            ] {
                if book_rows > 0 && fit_rows == 0 {
                    return Err(format!(
                        "target spec: every fit label is NaN in the {} block ({} book rows have a finite return)",
                        block, book_rows
                    ));
                }
            }
            report.train_rows = train_idx.len();
            report.validation_rows = validation_idx.len();
            report.test_rows = fold_idx.iter().map(|f| f.len()).sum();
            report.folds = fold_idx.len().max(1);
        }
    }

    // `cells` is the single prepared copy: inputs in `0..nv`, targets after.
    // The samples below normalise out of it directly instead of keeping another
    // row-major copy (the old `x_vals`/`y_vals`).

    // 5. Centre/scale from the surviving training rows, applied to both sides.
    // The default (mean/std) is the same arithmetic as before issue #2.
    let mut means = vec![0.0; nv];
    let mut stds = vec![1.0; nv];
    for j in 0..nv {
        // Boolean inputs pass through unchanged: mean 0 / std 1 are the affine
        // identity, so `make` below hands the evaluator exactly the 0/1 from the
        // file and a denormalised formula is still in original units.
        if dtype_at(j) == DType::Boolean {
            means[j] = 0.0;
            stds[j] = 1.0;
            continue;
        }
        // #133: sum in the same training-row order without materialising a
        // per-column copy. The arithmetic (two passes, mean then squared
        // deviations) is unchanged, so selected rows and scores stay identical.
        let mut sum = 0.0f64;
        for &i in &train_idx {
            sum += cell(&cells, i, j);
        }
        let m = sum / train_idx.len() as f64;
        let mut var = 0.0f64;
        for &i in &train_idx {
            let d = cell(&cells, i, j) - m;
            var += d.powi(2);
        }
        var /= train_idx.len() as f64;
        let s = var.sqrt();
        // #133: median/min/max/IQR/range are the only modes that read an
        // ordered copy. The default mean/std path never clones or sorts.
        let need_sorted = !matches!(prep.center, Center::Mean | Center::None)
            || !matches!(prep.scale, Scale::Std | Scale::None);
        let sorted = if need_sorted {
            let mut sorted: Vec<f64> = train_idx.iter().map(|&i| cell(&cells, i, j)).collect();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            sorted
        } else {
            Vec::new()
        };
        means[j] = match prep.center {
            Center::Mean => m,
            Center::Median => quantile(&sorted, 0.5),
            Center::Min => sorted[0],
            Center::Max => sorted[sorted.len() - 1],
            Center::None => 0.0,
        };
        let factor = match prep.scale {
            Scale::Std => s,
            Scale::Iqr => quantile(&sorted, 0.75) - quantile(&sorted, 0.25),
            Scale::Range => sorted[sorted.len() - 1] - sorted[0],
            Scale::None => 1.0,
        };
        stds[j] = if !(factor.abs() >= 1e-12) { 1.0 } else { factor };
    }

    let make = |idx: &[usize]| -> Sample {
        let mut s = Sample::default();
        s.x.reserve(idx.len());
        s.y.reserve(idx.len());
        if cells.is_none() {
            // Default path: allocate the rows once, then fill them in
            // row-blocks. Reading 53 columns row-by-row streams from 53
            // distant cache lines; a 256-row block makes each column read
            // sequential and keeps the written rows in L2.
            const ROW_BLOCK: usize = 256;
            s.x = (0..idx.len())
                .map(|_| vec![0.0; nv])
                .collect();
            for rb in (0..idx.len()).step_by(ROW_BLOCK) {
                let re = (rb + ROW_BLOCK).min(idx.len());
                for j in 0..nv {
                    let src = direct_cols[j];
                    let m = means[j];
                    let sd = stds[j];
                    for r in rb..re {
                        s.x[r][j] = (src[idx[r]] - m) / sd;
                    }
                }
            }
            s.y = idx.iter().map(|&i| direct_cols[nv][i]).collect();
            if nt > 1 {
                s.ys = (0..nt)
                    .map(|j| idx.iter().map(|&i| direct_cols[nv + j][i]).collect())
                    .collect();
            }
        } else {
            for &i in idx {
                let mut row = Vec::with_capacity(nv);
                for j in 0..nv {
                    row.push((cell(&cells, i, j) - means[j]) / stds[j]);
                }
                s.x.push(row);
                s.y.push(cell(&cells, i, nv));
            }
            if nt > 1 {
                s.ys = (0..nt)
                    .map(|j| idx.iter().map(|&i| cell(&cells, i, nv + j)).collect())
                    .collect();
            }
        }
        if let Some(w) = &weights_raw {
            s.w = idx.iter().map(|&i| w[i]).collect();
        }
        s
    };

    if spec.canonical_train_order {
        let gid: Option<Vec<usize>> = spec.group_col.map(|gc| group_ids(filtered, gc).0);
        let tkeys = spec.time_col.map(|tc| time_keys(filtered, tc));
        let order = |a: usize, b: usize| {
            let ga = gid.as_ref().map_or(0, |g| g[a]);
            let gb = gid.as_ref().map_or(0, |g| g[b]);
            ga.cmp(&gb)
                .then_with(|| tkeys.as_ref().map_or(std::cmp::Ordering::Equal, |k| k.cmp(a, b)))
                .then(a.cmp(&b))
        };
        train_idx.sort_by(|&a, &b| order(a, b));
        if let Some(b) = book_idx.as_mut() {
            b.train.sort_by(|&x, &y| order(x, y));
        }
    }
    let train = make(&train_idx);
    let validation = if validation_idx.is_empty() {
        None
    } else {
        Some(make(&validation_idx))
    };
    if let (Some(w), Some(name)) = (&weights_raw, weight) {
        let positive = train_idx.iter().filter(|&&i| w[i] > 0.0).count();
        if positive == 0 {
            return Err(format!(
                "weight column '{}' has no positive weight in the training rows after preparation",
                name
            ));
        }
    }
    // #133: build the pooled test block once from the concatenated fold
    // indices. The old path built every fold sample and then cloned all of its
    // rows into `test`, doubling the test-side allocations. With a single fold
    // (the default) `fold_samples` stays empty and every consumer falls back to
    // `test`; with several folds the per-fold samples are still materialised.
    let test_idx: Vec<usize> = fold_idx.iter().flatten().copied().collect();
    let test = make(&test_idx);
    let validation_context = (!validation_context_idx.is_empty()).then(|| make(&validation_context_idx));
    let test_context = (!test_context_idx.is_empty()).then(|| make(&test_context_idx));
    let fold_samples: Vec<Sample> = if fold_idx.len() > 1 {
        fold_idx.iter().map(|f| make(f)).collect()
    } else {
        Vec::new()
    };

    let target_scale = match &spec.scale_column {
        Some(name) => {
            let j = filtered
                .index_of(name)
                .map_err(|e| format!("target spec: scale column: {}", e))?;
            if !filtered.numeric[j] {
                return Err(format!("target spec: scale column '{}' is not numeric", name));
            }
            let col = filtered.col(j);
            let pick = |idx: &[usize]| -> Vec<f64> { idx.iter().map(|&i| col[i]).collect() };
            Some(TargetScale {
                train: pick(&train_idx),
                validation: if validation_idx.is_empty() {
                    None
                } else {
                    Some(pick(&validation_idx))
                },
                test: pick(&test_idx),
            })
        }
        None => None,
    };

    let keys = spec.time_col.map(|tc| {
        let all = time_keys(filtered, tc).to_f64();
        let pick = |idx: &[usize]| -> Vec<f64> { idx.iter().map(|&i| all[i]).collect() };
        RowKeys {
            train: pick(&train_idx),
            validation: if validation_idx.is_empty() {
                None
            } else {
                Some(pick(&validation_idx))
            },
            test: pick(&test_idx),
        }
    });
    let book = book_idx.as_ref().map(|b| BookRows {
        train: make(&b.train),
        validation: (!b.validation.is_empty()).then(|| make(&b.validation)),
        test: make(&b.test),
    });
    let trading = match &spec.trading {
        Some(cols) => Some(build_trading(
            cols,
            spec,
            filtered,
            (t, &keep_row),
            match &book_idx {
                Some(b) => (&b.train[..], &b.validation[..], &b.test[..]),
                None => (&train_idx[..], &validation_idx[..], &test_idx[..]),
            },
            match &book {
                Some(b) => (&b.train, b.validation.as_ref(), &b.test),
                None => (&train, validation.as_ref(), &test),
            },
            (&validation_context_idx, validation_context.as_ref()),
            (&test_context_idx, test_context.as_ref()),
        )?),
        None => None,
    };
    let slope_pairs = {
        let order = spec.time_col.map(|tc| sorted_by(&time_keys(filtered, tc)));
        let groups = spec.group_col.map(|gc| group_ids(filtered, gc).0);
        let prev = row_predecessors(filtered.len(), order.as_deref(), groups.as_deref());
        SlopePairs {
            train: adjacent_pairs(&train_idx, &prev),
            validation: (!validation_idx.is_empty()).then(|| adjacent_pairs(&validation_idx, &prev)),
            test: adjacent_pairs(&test_idx, &prev),
            folds: if fold_idx.len() > 1 {
                fold_idx.iter().map(|f| adjacent_pairs(f, &prev)).collect()
            } else {
                Vec::new()
            },
            split: spec.mode.name(),
        }
    };
    let hazards = time_hazards(t, spec);
    Ok(Prepared {
        keys,
        trading,
        book,
        slope_pairs,
        target_scale,
        train,
        validation,
        test,
        fold_samples,
        means,
        stds,
        report,
        train_indices: if collect_train_indices {
            train_idx.clone()
        } else {
            Vec::new()
        },
        prep: PrepReport {
            fill: prep.fill.name(),
            rows_filled,
            rows_dropped_missing,
            rows_dropped_outlier,
            smoothed,
            center: prep.center.name(),
            scale: prep.scale.name(),
            filtered: filtered_count,
            rows_skipped_malformed: t.skipped_malformed,
            smooth_mode: if prep.smooth_centred { "centred" } else { "trailing" },
            time_unit: hazards.unit,
            time_rows: hazards.rows,
            time_duplicates: hazards.duplicates,
            time_non_monotonic: hazards.non_monotonic,
            time_grouped: hazards.grouped,
            time_converted: hazards.converted,
            memory_estimate: None,
            store_estimate: None,
            store_projection: None,
            full_rows: None,
            sampled_rows: None,
        },
    })
}

/// Mark columns numeric when they contain at least one number and every other
/// non-missing cell is either a number or a junk token. Junk tokens become
/// missing. Used only when `--fill` was given explicitly, so the default
/// loader keeps rejecting typo-ridden columns.
fn coerce_numeric(t: &Table) -> Table {
    let mut out = t.clone();
    for j in 0..t.names.len() {
        if out.numeric[j] {
            continue;
        }
        let mut any_number = false;
        for r in 0..t.len() {
            let cell = t.cell_text(r, j);
            let cell = cell.trim();
            if !is_missing_token(cell) && cell.parse::<f64>().is_ok() {
                any_number = true;
                break;
            }
        }
        if !any_number {
            continue;
        }
        out.numeric[j] = true;
        let values = &mut out.columns[j].values;
        values.reserve(t.len());
        for r in 0..t.len() {
            let cell = t.cell_text(r, j);
            let cell = cell.trim();
            values.push(if is_missing_token(cell) {
                f64::NAN
            } else {
                cell.parse::<f64>().unwrap_or(f64::NAN)
            });
        }
    }
    out
}

/// Linear-interpolation quantile (Hyndman–Fan type 7), on sorted values.
fn quantile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let h = (sorted.len() - 1) as f64 * p.clamp(0.0, 1.0);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (h - lo as f64) * (sorted[hi] - sorted[lo])
    }
}

/// The training and test rows in table order, for operations that walk a
/// column sequentially. Working per side is what keeps them leak-free.
fn split_sides(
    train: &[usize],
    folds: &[Vec<usize>],
    validation: &[usize],
) -> Vec<Vec<usize>> {
    let mut sides = Vec::new();
    let mut tr = train.to_vec();
    tr.sort_unstable();
    sides.push(tr);
    // Validation is its own side: a forward fill or smoother must not read
    // across the fit-train/validation boundary either (#111).
    let mut va = validation.to_vec();
    va.sort_unstable();
    if !va.is_empty() {
        sides.push(va);
    }
    let mut te: Vec<usize> = folds.iter().flatten().copied().collect();
    te.sort_unstable();
    te.dedup();
    sides.push(te);
    sides
}

/// Moving average over a `k`-wide window, shrinking at the edges of `side`.
///
/// #110: the default window is **trailing** (`p-k+1 ..= p`), so a row only
/// reads its own and earlier bars. `centred` keeps the old `p-k/2 ..= p+k/2`
/// behaviour and therefore reads future bars; it is an explicit opt-in.
/// Missing cells are skipped; a cell with no observed neighbours is left
/// missing. Returns the number of cells replaced.
fn smooth_cells(
    cells: &mut [Vec<f64>],
    side: &[usize],
    col: usize,
    k: usize,
    centred: bool,
) -> usize {
    if side.is_empty() || k < 2 {
        return 0;
    }
    let before = if centred { k / 2 } else { k - 1 };
    let after = if centred { k - 1 - k / 2 } else { 0 };
    let orig: Vec<f64> = side.iter().map(|&r| cells[r][col]).collect();
    let mut count = 0usize;
    for p in 0..side.len() {
        let a = p.saturating_sub(before);
        let b = (p + after + 1).min(side.len());
        let mut sum = 0.0;
        let mut used = 0usize;
        for v in &orig[a..b] {
            if v.is_finite() {
                sum += *v;
                used += 1;
            }
        }
        if used > 0 {
            cells[side[p]][col] = sum / used as f64;
            count += 1;
        }
    }
    count
}

/// Cross-validation scheme (see `docs/overfitting.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CvMode {
    /// A shuffled partition into `k` equal parts: i.i.d. data.
    KFold,
    /// Forward chaining: an expanding training window, the next contiguous
    /// block held out. The honest scheme for time-ordered data.
    Rolling,
    /// `k` contiguous parts with `gap` rows embargoed either side of each test
    /// block, so leaking neighbours (autocorrelation, look-ahead) cannot help.
    Purged,
}

impl CvMode {
    pub fn parse(s: &str) -> Result<CvMode, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "k-fold" | "kfold" | "k_fold" | "fold" | "k" => Ok(CvMode::KFold),
            "rolling" | "roll" | "forward" | "expanding" => Ok(CvMode::Rolling),
            "purged" | "purge" | "embargo" => Ok(CvMode::Purged),
            other => Err(format!(
                "unknown --cv mode '{}' (expected k-fold, rolling or purged)",
                other
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CvMode::KFold => "k-fold",
            CvMode::Rolling => "rolling",
            CvMode::Purged => "purged",
        }
    }
}

/// One cross-validation fold, normalised on its **own** training rows.
pub struct CvFold {
    pub train: Sample,
    pub test: Sample,
    /// Training-only normalisation statistics, so a fitted model can be
    /// denormalised back to the original units for display.
    pub means: Vec<f64>,
    pub stds: Vec<f64>,
}

/// Build `k` cross-validation folds from the raw table.
///
/// Normalisation statistics are computed from each fold's training rows only,
/// so nothing leaks from the held-out block. Folds that would be empty are
/// dropped; an error is returned if no usable fold remains.
pub fn cv_folds(
    t: &Table,
    vars: &[String],
    target: &str,
    mode: CvMode,
    k: usize,
    gap: usize,
    seed: u32,
) -> Result<Vec<CvFold>, String> {
    cv_folds_weighted(t, vars, target, None, mode, k, gap, seed)
}

/// Like [`cv_folds`], with an optional per-row weight column carried into each
/// fold's training and test samples. The column is validated once on the whole
/// table with the same rules as [`prepare_full_weighted_with`].
pub fn cv_folds_weighted(
    t: &Table,
    vars: &[String],
    target: &str,
    weight: Option<&str>,
    mode: CvMode,
    k: usize,
    gap: usize,
    seed: u32,
) -> Result<Vec<CvFold>, String> {
    cv_folds_typed(t, vars, target, weight, mode, k, gap, seed, &[], None)
}

/// Like [`cv_folds_weighted`], with the per-input datatypes produced by
/// [`apply_dtypes`]. A `Boolean` input is never centred or scaled, exactly as in
/// [`prepare_full_weighted_with`]; an empty slice means every input is
/// continuous. `keep` limits the folds to the rows of [`population_mask`].
#[allow(clippy::too_many_arguments)]
pub fn cv_folds_typed(
    t: &Table,
    vars: &[String],
    target: &str,
    weight: Option<&str>,
    mode: CvMode,
    k: usize,
    gap: usize,
    seed: u32,
    dtypes: &[DType],
    keep: Option<&[bool]>,
) -> Result<Vec<CvFold>, String> {
    if let Some(keep) = keep {
        if keep.len() != t.len() {
            return Err(format!(
                "internal population mask has {} entries for {} rows",
                keep.len(),
                t.len()
            ));
        }
        if !keep.iter().all(|&b| b) {
            let kept = t.select(keep);
            return cv_folds_typed(&kept, vars, target, weight, mode, k, gap, seed, dtypes, None);
        }
    }
    let (var_idx, tgt_idx) = resolve_columns(t, vars, target)?;
    let nv = var_idx.len();
    if !dtypes.is_empty() && dtypes.len() != nv {
        return Err(format!(
            "internal datatype plan has {} entries for {} input variables",
            dtypes.len(),
            nv
        ));
    }
    let dtype_at = |j: usize| dtypes.get(j).copied().unwrap_or(DType::Continuous);
    let weight_idx = resolve_weight_column(t, weight)?;
    let weights_raw: Option<Vec<f64>> = match weight_idx {
        Some(j) => {
            let name = weight.unwrap_or("");
            let w: Vec<f64> = t.col(j).to_vec();
            validate_weights(name, &w)?;
            Some(w)
        }
        None => None,
    };
    let n = t.len();
    let k = k.max(2);
    if n < k + 1 {
        return Err(format!(
            "cross-validation needs more than {} rows, got {}",
            k, n
        ));
    }
    let x_raw: Vec<Vec<f64>> = (0..n)
        .map(|r| var_idx.iter().map(|&i| t.value(r, i)).collect())
        .collect();
    let y: Vec<f64> = t.col(tgt_idx).to_vec();

    // (train indices, test indices) per fold.
    let splits: Vec<(Vec<usize>, Vec<usize>)> = match mode {
        CvMode::KFold => {
            let mut order: Vec<usize> = (0..n).collect();
            let mut rng = Mt::new(seed);
            for i in (1..n).rev() {
                let j = rng.usize_below(i + 1);
                order.swap(i, j);
            }
            (0..k)
                .map(|f| {
                    let lo = f * n / k;
                    let hi = (f + 1) * n / k;
                    let test = order[lo..hi].to_vec();
                    let mut train = order[..lo].to_vec();
                    train.extend_from_slice(&order[hi..]);
                    (train, test)
                })
                .collect()
        }
        CvMode::Purged => (0..k)
            .map(|f| {
                let lo = f * n / k;
                let hi = (f + 1) * n / k;
                let test: Vec<usize> = (lo..hi).collect();
                // Embargo `gap` rows on both sides of the test block.
                let a = lo.saturating_sub(gap);
                let b = (hi + gap).min(n);
                let train: Vec<usize> = (0..n).filter(|&i| i < a || i >= b).collect();
                (train, test)
            })
            .collect(),
        CvMode::Rolling => (0..k)
            .map(|f| {
                // `k + 1` contiguous blocks; fold `f` trains on 0..=f and tests
                // on f+1 (an expanding window).
                let train_end = (f + 1) * n / (k + 1);
                let test_end = (f + 2) * n / (k + 1);
                ((0..train_end).collect(), (train_end..test_end).collect())
            })
            .collect(),
    };

    let nv = var_idx.len();
    let mut folds = Vec::new();
    for (train_idx, test_idx) in splits {
        if train_idx.is_empty() || test_idx.is_empty() {
            continue;
        }
        let mut means = vec![0.0; nv];
        let mut stds = vec![1.0; nv];
        for j in 0..nv {
            if dtype_at(j) == DType::Boolean {
                means[j] = 0.0;
                stds[j] = 1.0;
                continue;
            }
            let m = train_idx.iter().map(|&i| x_raw[i][j]).sum::<f64>() / train_idx.len() as f64;
            let var = train_idx
                .iter()
                .map(|&i| (x_raw[i][j] - m).powi(2))
                .sum::<f64>()
                / train_idx.len() as f64;
            let s = var.sqrt();
            means[j] = m;
            stds[j] = if s < 1e-12 { 1.0 } else { s };
        }
        if let (Some(w), Some(name)) = (&weights_raw, weight) {
            if train_idx.iter().all(|&i| w[i] <= 0.0) {
                return Err(format!(
                    "weight column '{}' has no positive weight in a cross-validation training fold",
                    name
                ));
            }
        }
        let make = |idx: &[usize]| -> Sample {
            let mut s = Sample::default();
            for &i in idx {
                s.x.push(
                    (0..nv)
                        .map(|j| (x_raw[i][j] - means[j]) / stds[j])
                        .collect(),
                );
                s.y.push(y[i]);
            }
            if let Some(w) = &weights_raw {
                s.w = idx.iter().map(|&i| w[i]).collect();
            }
            s
        };
        folds.push(CvFold {
            train: make(&train_idx),
            test: make(&test_idx),
            means,
            stds,
        });
    }
    if folds.is_empty() {
        return Err("cross-validation produced no usable folds (data too small)".to_string());
    }
    Ok(folds)
}

/// A compact description of the selectors a split is stored as (#70).
fn describe_selector(n: usize, train: &[usize], test: &[usize]) -> String {
    let train_ids: Vec<u32> = train.iter().map(|&i| i as u32).collect();
    let test_ids: Vec<u32> = test.iter().map(|&i| i as u32).collect();
    let tr = RowSelector::from_rows(n, &train_ids);
    let te = RowSelector::from_rows(n, &test_ids);
    format!(
        "train {} | test {}",
        tr.describe(n),
        te.describe(n)
    )
}

/// #1173: training, validation and test rows from the splits-table intervals
/// of [`SplitSpec::intervals`], each in time order (ties by row id). The role is
/// a function of the stamp, so a timestamp never straddles a boundary. An
/// interval with no row after the purge and the embargo is refused.
fn interval_split(t: &Table, spec: &SplitSpec) -> Result<(Vec<usize>, Vec<usize>, Vec<Vec<usize>>, SplitReport), String> {
    use crate::intervals::Role;
    let iv = spec
        .intervals
        .as_ref()
        .ok_or("--split temporal-intervals needs --split-table <csv> --split-id <id>")?;
    let tc = spec.time_col.ok_or("--split-table needs a time column (--time <col>)")?;
    if let Some(dl) = &spec.declared_lockbox {
        let floored = label_floored(dl, spec);
        let purge = boundary_purge(spec);
        for range in std::iter::once(dl.lockbox).chain(dl.also) {
            let hit = iv.reaching(range.start, range.end, purge, floored.embargo.seconds);
            if !hit.is_empty() {
                return Err(format!(
                    "the split table interval(s) {} of split '{}' reach the declared locked test {}..{} ({}; label end = stamp + {} s, \
                     lookback embargo {} s after the end); end every interval at or before {} and start none before {}",
                    hit.join(", "),
                    iv.declared.split_id,
                    crate::protocol::iso(range.start as f64),
                    crate::protocol::iso(range.end as f64),
                    dl.origin(),
                    purge,
                    floored.embargo.seconds,
                    crate::protocol::iso(range.first_reaching(purge) as f64),
                    crate::protocol::iso((range.end + floored.embargo.seconds) as f64)
                ));
            }
        }
    }
    let n = t.len();
    let mut report = SplitReport {
        mode: spec.mode.name(),
        rows_total: n,
        folds: spec.folds.max(1),
        ..Default::default()
    };
    let (keys_f64, trep) = time_keys_with(t, tc, &spec.time)?;
    report.notes.extend(trep.text_lines());
    let (lo, hi) = keys_f64
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
    if !crate::lockbox::plausible_epoch_seconds(lo, hi) {
        return Err("--split-table: the time column is not epoch seconds; the table intervals are UTC seconds".to_string());
    }
    let keys = TimeKeys::F64(keys_f64);
    let order = sorted_by(&keys);
    let d = &iv.declared;
    let at = |v: &[(i64, i64)], ts: i64| v.partition_point(|&(a, _)| a <= ts) - 1;
    let mut hits = [vec![0usize; d.train.len()], vec![0usize; d.validation.len()], vec![0usize; d.test.len()]];
    let (mut train, mut validation, mut test) = (Vec::new(), Vec::new(), Vec::new());
    for &i in &order {
        let k = keys.value(i);
        if !k.is_finite() {
            report.interval_outside_rows += 1;
            continue;
        }
        let ts = k.floor() as i64;
        match iv.role(ts) {
            Some(Role::Train) => {
                hits[0][at(&d.train, ts)] += 1;
                train.push(i);
            }
            Some(Role::Validation) => {
                hits[1][at(&d.validation, ts)] += 1;
                validation.push(i);
            }
            Some(Role::Test) => {
                hits[2][at(&d.test, ts)] += 1;
                test.push(i);
            }
            None => {
                let held = |v: &[(i64, i64)]| v.iter().any(|&(a, b)| a <= ts && ts < b);
                if held(&d.train) || held(&d.validation) {
                    report.interval_dropped_rows += 1;
                } else {
                    report.interval_outside_rows += 1;
                }
            }
        }
    }
    for (role, v, h) in [(Role::Train, &d.train, &hits[0]), (Role::Validation, &d.validation, &hits[1]), (Role::Test, &d.test, &hits[2])] {
        if let Some(k) = h.iter().position(|&c| c == 0) {
            return Err(format!(
                "--split-table: the {} interval {}..{} of split '{}' has no rows after the purge ({} s) and the embargo ({} s)",
                role.as_str(),
                crate::protocol::iso(v[k].0 as f64),
                crate::protocol::iso(v[k].1 as f64),
                d.split_id,
                iv.purge,
                iv.embargo
            ));
        }
    }
    report.notes.push(format!(
        "split table '{}': {} train / {} validation / {} test row(s); {} row(s) purged or embargoed; {} row(s) outside every interval",
        d.split_id,
        train.len(),
        validation.len(),
        test.len(),
        report.interval_dropped_rows,
        report.interval_outside_rows
    ));
    report.train_time_max = train.last().map(|&i| keys.value(i));
    report.test_time_min = test.first().map(|&i| keys.value(i));
    let fold_idx = split_blocks(&test, spec.folds.max(1));
    report.train_rows = train.len();
    report.test_rows = test.len();
    report.folds = fold_idx.len();
    report.selector = describe_selector(n, &train, &test);
    Ok((train, validation, fold_idx, report))
}

/// Decide where each row goes. Returns `(train indices, test fold indices, report)`.
fn build_split(
    t: &Table,
    spec: &SplitSpec,
    rng: &mut Mt,
) -> Result<(Vec<usize>, Vec<Vec<usize>>, SplitReport), String> {
    let n = t.len();
    let folds = spec.folds.max(1);
    let mut notes: Vec<String> = Vec::new();
    let mut report = SplitReport {
        mode: spec.mode.name(),
        rows_total: n,
        folds,
        gap: spec.gap,
        ..Default::default()
    };

    // Explicit row selection (issue #3). The expressions assign rows to a side;
    // because they say exactly which rows belong where, they replace the
    // positional modes rather than competing with them.
    if spec.train_select.is_some() || spec.test_select.is_some() {
        let evaluate = |f: &Filter, t: &Table| -> Result<Vec<bool>, String> {
            let mut rf = RowFilter::new(f, t)?;
            Ok((0..n).map(|r| rf.holds(r)).collect())
        };
        let tr_mask = spec
            .train_select
            .as_ref()
            .map(|f| evaluate(f, t))
            .transpose()?;
        let te_mask = spec
            .test_select
            .as_ref()
            .map(|f| evaluate(f, t))
            .transpose()?;

        let mut train = Vec::new();
        let mut test = Vec::new();
        let mut overlap = 0usize;
        let mut unused = 0usize;
        for r in 0..n {
            let want_train = tr_mask.as_ref().map(|m| m[r]);
            let want_test = te_mask.as_ref().map(|m| m[r]);
            let (to_train, to_test) = match (want_train, want_test) {
                (Some(a), Some(b)) => match (a, b) {
                    // Both sides claim the row: training wins, and the overlap
                    // is reported rather than silently resolved.
                    (true, true) => {
                        overlap += 1;
                        (true, false)
                    }
                    (true, false) => (true, false),
                    (false, true) => (false, true),
                    (false, false) => {
                        unused += 1;
                        (false, false)
                    }
                },
                // Only one side was given: the other side is the complement.
                (Some(a), None) => (a, !a),
                (None, Some(b)) => (!b, b),
                (None, None) => unreachable!(),
            };
            if to_train {
                train.push(r);
            }
            if to_test {
                test.push(r);
            }
        }

        report.mode = "select";
        report.overlap_rows = overlap;
        report.unassigned_rows = unused;
        notes.push(format!(
            "row selection assigned {} train / {} test row(s)",
            train.len(),
            test.len()
        ));
        if overlap > 0 {
            notes.push(format!(
                "{} row(s) matched both selections; they were assigned to training",
                overlap
            ));
        }
        if unused > 0 {
            notes.push(format!(
                "{} row(s) matched neither selection and were left unused",
                unused
            ));
        }
        notes.push(format!(
            "row selection replaced the {} split",
            spec.mode.name()
        ));
        if spec.gap > 0 {
            notes.push("the embargo gap does not apply to a row selection".to_string());
        }
        report.notes = notes;
        report.selector = describe_selector(n, &train, &test);
        return Ok((train, split_blocks(&test, folds), report));
    }

    let (train, fold_idx) = match spec.mode {
        SplitMode::TemporalIntervals => {
            return Err("--split temporal-intervals assigns rows through the split table".to_string());
        }
        SplitMode::Random => {
            let mut idx: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = rng.usize_below(i + 1);
                idx.swap(i, j);
            }
            let test_n = ((n as f64) * spec.test_frac).round() as usize;
            let test_n = test_n.clamp(if spec.test_frac > 0.0 { 1 } else { 0 }, n.saturating_sub(1));
            let test = idx[..test_n].to_vec();
            let train = idx[test_n..].to_vec();
            (train, split_blocks(&test, folds))
        }
        SplitMode::Temporal => {
            let time_col = spec
                .time_col
                .ok_or("temporal split needs a time column (--time <col>)")?;
            let (keys_f64, trep) = time_keys_with(t, time_col, &spec.time)?;
            let keys = TimeKeys::F64(keys_f64);
            report.notes.extend(trep.text_lines());
            let order = sorted_by(&keys);
            match split_ordered(&order, spec, folds) {
                Some((tr, folds_idx)) => {
                    report.train_time_max = order
                        .get(tr.len().saturating_sub(1))
                        .map(|&i| keys.value(i));
                    report.test_time_min = folds_idx
                        .iter()
                        .flatten()
                        .map(|&i| keys.value(i))
                        .fold(None, |acc: Option<f64>, v| {
                            Some(acc.map_or(v, |a| a.min(v)))
                        });
                    (tr, folds_idx)
                }
                None => {
                    notes.push(format!(
                        "too few rows for a temporal split{}; all rows used for training",
                        if spec.gap > 0 {
                            " with this gap"
                        } else {
                            ""
                        }
                    ));
                    (order, Vec::new())
                }
            }
        }
        SplitMode::Group => {
            let group_col = spec
                .group_col
                .ok_or("group split needs a group column (--group-by <col>)")?;
            let (ids, names) = group_ids(t, group_col);
            report.groups_total = names.len();
            // Deterministic, balanced assignment: order groups by a hash of the
            // name, then move whole groups to the test side until it is big
            // enough. No group ever appears on both sides.
            let mut order: Vec<usize> = (0..names.len()).collect();
            let hashes: Vec<u64> = names.iter().map(|s| hash_str(s, 0x5eed_5eed)).collect();
            order.sort_by_key(|&g| hashes[g]);
            let target_test = ((n as f64) * spec.test_frac).round() as usize;
            let mut is_test = vec![false; names.len()];
            let mut acc = 0usize;
            let counts: Vec<usize> = (0..names.len())
                .map(|g| ids.iter().filter(|&&i| i == g).count())
                .collect();
            for &g in &order {
                if acc >= target_test {
                    break;
                }
                is_test[g] = true;
                acc += counts[g];
            }
            if is_test.iter().all(|&b| b) {
                if let Some(&g) = order.first() {
                    is_test[g] = false;
                    notes.push("only one group; kept it in training".to_string());
                }
            }
            if is_test.iter().all(|&b| !b) {
                if let Some(&g) = order.last() {
                    is_test[g] = true;
                    notes.push("kept at least one group for testing".to_string());
                }
            }
            let train: Vec<usize> = (0..n).filter(|&i| !is_test[ids[i]]).collect();
            let test_groups: Vec<usize> = order.iter().copied().filter(|&g| is_test[g]).collect();
            let ids = &ids;
            let test: Vec<usize> = test_groups
                .iter()
                .flat_map(|&g| (0..n).filter(move |&i| ids[i] == g))
                .collect();
            report.groups_train = names.len() - test_groups.len();
            report.groups_test = test_groups.len();
            (train, split_blocks(&test, folds))
        }
        SplitMode::TemporalGroup => {
            let time_col = spec
                .time_col
                .ok_or("temporal-group split needs a time column (--time <col>)")?;
            let group_col = spec
                .group_col
                .ok_or("temporal-group split needs a group column (--group-by <col>)")?;
            let (keys_f64, trep) = time_keys_with(t, time_col, &spec.time)?;
            let keys = TimeKeys::F64(keys_f64);
            report.notes.extend(trep.text_lines());
            let (ids, names) = group_ids(t, group_col);
            report.groups_total = names.len();
            let mut train: Vec<usize> = Vec::new();
            let mut blocks: Vec<Vec<usize>> = vec![Vec::new(); folds];
            let mut groups_train = 0usize;
            for g in 0..names.len() {
                let mut rows: Vec<usize> = (0..n).filter(|&i| ids[i] == g).collect();
                rows.sort_by(|&a, &b| {
                    keys.cmp(a, b).then(a.cmp(&b))
                });
                match split_ordered(&rows, spec, folds) {
                    Some((tr, folds_idx)) => {
                        if !tr.is_empty() {
                            groups_train += 1;
                        }
                        train.extend(tr);
                        for (k, blk) in folds_idx.into_iter().enumerate() {
                            if k < blocks.len() {
                                blocks[k].extend(blk);
                            }
                        }
                    }
                    None => {
                        notes.push(format!(
                            "group '{}' has too few rows for a temporal split; all of it is in training",
                            names[g]
                        ));
                        train.extend(rows);
                        groups_train += 1;
                    }
                }
            }
            let blocks: Vec<Vec<usize>> = blocks.into_iter().filter(|b| !b.is_empty()).collect();
            report.groups_train = groups_train;
            report.groups_test = names.len() - groups_train;
            report.folds = blocks.len().max(1);
            (train, blocks)
        }
    };

    report.train_rows = train.len();
    report.test_rows = fold_idx.iter().map(|f| f.len()).sum();
    report.folds = fold_idx.len();
    report.notes = notes;
    let all_folds: Vec<usize> = fold_idx.iter().flatten().copied().collect();
    report.selector = describe_selector(n, &train, &all_folds);
    Ok((train, fold_idx, report))
}

/// #145: refuse a split whose training, validation or test rows fall inside the 2026H2
/// lockbox. This is the guard behind `rcsr run` (the default search command),
/// not only `walkforward`. Without a declared locked test, a dataset without a
/// time column cannot be checked, and neither can a numeric time column that is
/// not Unix seconds, so the check is skipped rather than rejecting valid
/// non-crypto data. With a declared locked test (#486, #518) every split side
/// is checked or the run is refused.
fn check_split_lockbox(
    t: &Table,
    spec: &SplitSpec,
    train: &[usize],
    validation: &[usize],
    folds: &[Vec<usize>],
    report: &mut SplitReport,
) -> Result<(), String> {
    let Some((tc, keys)) = lockbox_stamps(t, spec)? else {
        return Ok(());
    };
    let declared = spec.strict_lockbox().is_some();
    let unstamped = |idx: &[usize]| -> usize {
        idx.iter()
            .filter(|&&i| !keys.get(i).copied().unwrap_or(f64::NAN).is_finite())
            .count()
    };
    let times = |idx: &[usize]| -> Vec<i64> {
        idx.iter()
            .map(|&i| keys.get(i).copied().unwrap_or(f64::NAN))
            .filter(|v| v.is_finite())
            .map(|v| v.floor() as i64)
            .collect()
    };
    let train_times = times(train);
    let validation_times = times(validation);
    let test_idx: Vec<usize> = folds.iter().flatten().copied().collect();
    let test_times = times(&test_idx);
    if declared {
        for (side, idx) in [("training", train), ("validation", validation), ("test", &test_idx[..])] {
            let n = unstamped(idx);
            if n > 0 {
                return Err(format!(
                    "{} row(s) of the {} split have no time stamp; the declared locked test cannot be checked",
                    n, side
                ));
            }
        }
    }
    let extent = |v: &[i64]| -> Option<(f64, f64)> {
        v.iter()
            .copied()
            .min()
            .zip(v.iter().copied().max())
            .map(|(a, b)| (a as f64, b as f64))
    };
    let span = extent(&train_times)
        .into_iter()
        .chain(extent(&validation_times))
        .chain(extent(&test_times))
        .fold(
        (f64::INFINITY, f64::NEG_INFINITY),
        |(lo, hi), (a, b)| (lo.min(a), hi.max(b)),
    );
    if !declared && !crate::lockbox::plausible_epoch_seconds(span.0, span.1) {
        return Ok(());
    }
    report.lockbox_checked = true;
    if let Some((a, b)) = extent(&train_times) {
        report.train_time_min = Some(a);
        report.train_time_max = Some(b);
    }
    if let Some((a, b)) = extent(&test_times) {
        report.test_time_min = Some(a);
        report.test_time_max = Some(b);
    }
    let guard = crate::lockbox::Guard::for_run(spec.declared_lockbox.as_ref(), spec.allow_lockbox);
    report.lockbox_train = guard.check_times("training split", &train_times)?;
    report.lockbox_validation = guard.check_times("validation split", &validation_times)?;
    report.lockbox_test = guard.check_times("test split", &test_times)?;
    if let Some(d) = &spec.declared_lockbox {
        let boundary_purge = boundary_purge(spec);
        report.boundary_purge_source = if spec.purge_seconds.or(spec.boundary_purge_seconds).is_some() { "target_spec" } else { "protocol_default" };
        report.boundary_purge_seconds = boundary_purge as f64;
        report.lockbox_embargo_seconds = d.embargo.seconds;
        report.lockbox_embargo_source = d.embargo.source.as_str();
        let name = t.names.get(tc).map(String::as_str).unwrap_or("time");
        let floored = label_floored(d, spec);
        floored.check_times("training split", name, &train_times, boundary_purge)?;
        floored.check_times("validation split", name, &validation_times, boundary_purge)?;
        floored.check_times("test split", name, &test_times, boundary_purge)?;
    }
    Ok(())
}

/// Row stamps in epoch seconds for the purge and the realised distances, or
/// `None` without a usable time column. A spec-derived purge (`purge_seconds`)
/// needs epoch seconds, so any other column is a usage error then.
fn split_stamps(t: &Table, spec: &SplitSpec) -> Result<Option<Vec<f64>>, String> {
    let Some(tc) = spec.time_col else {
        return Ok(None);
    };
    let needs = spec.purge_seconds.is_some();
    let keys = match time_keys_with(t, tc, &spec.time) {
        Ok((keys, _)) => keys,
        Err(e) if needs => return Err(format!("target spec: time column: {}", e)),
        Err(_) => return Ok(None),
    };
    let (lo, hi) = keys
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
    if !crate::lockbox::plausible_epoch_seconds(lo, hi) {
        if needs {
            return Err(
                "target spec: the time column is not epoch seconds; a horizon in seconds \
                 cannot be checked without a time axis"
                    .to_string(),
            );
        }
        return Ok(None);
    }
    Ok(Some(keys))
}

fn sorted_finite(stamps: &[f64], idx: &[usize]) -> Vec<f64> {
    let mut v: Vec<f64> = idx
        .iter()
        .map(|&i| stamps[i])
        .filter(|x| x.is_finite())
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v
}

/// Smallest `|stamp - other|` over the given sorted stamps, or `None` when
/// either side has no finite stamp.
fn nearest_distance(x: f64, sorted: &[f64]) -> f64 {
    let p = sorted.partition_point(|&v| v < x);
    let mut d = f64::INFINITY;
    if p < sorted.len() {
        d = d.min(sorted[p] - x);
    }
    if p > 0 {
        d = d.min(x - sorted[p - 1]);
    }
    d
}

/// Keep the rows whose stamp is at least `l` seconds from every stamp in
/// `sorted`. A row without a finite stamp is kept.
fn purge_near(stamps: &[f64], rows: Vec<usize>, sorted: &[f64], l: f64) -> Vec<usize> {
    if sorted.is_empty() {
        return rows;
    }
    rows.into_iter()
        .filter(|&i| {
            let x = stamps[i];
            !x.is_finite() || !(nearest_distance(x, sorted) < l)
        })
        .collect()
}

fn min_distance(stamps: &[f64], rows: &[usize], sorted: &[f64]) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let d = rows
        .iter()
        .map(|&i| stamps[i])
        .filter(|x| x.is_finite())
        .map(|x| nearest_distance(x, sorted))
        .fold(f64::INFINITY, f64::min);
    d.is_finite().then_some(d)
}

/// Split one time-ordered sequence into a training prefix and `folds`
/// contiguous test blocks, leaving `gap` rows as an embargo after the cut.
fn split_ordered(order: &[usize], spec: &SplitSpec, folds: usize) -> Option<(Vec<usize>, Vec<Vec<usize>>)> {
    let m = order.len();
    if m < 2 {
        return None;
    }
    let test_n = ((m as f64) * spec.test_frac).round() as usize;
    let test_n = test_n.clamp(1, m - 1);
    let train_n = m - test_n;
    let from = (train_n + spec.gap).min(m - 1);
    let tail = &order[from..];
    if tail.is_empty() {
        return None;
    }
    Some((order[..train_n].to_vec(), split_blocks(tail, folds)))
}

/// Chop a sequence into `folds` contiguous, near-equal, non-empty blocks.
fn split_blocks(idx: &[usize], folds: usize) -> Vec<Vec<usize>> {
    let folds = folds.max(1).min(idx.len().max(1));
    let mut out = Vec::with_capacity(folds);
    for k in 0..folds {
        let a = idx.len() * k / folds;
        let b = idx.len() * (k + 1) / folds;
        if b > a {
            out.push(idx[a..b].to_vec());
        }
    }
    if out.is_empty() {
        out.push(idx.to_vec());
    }
    out
}

/// Comparable ordering keys for a time column: exact `i64` when the table
/// carries one (nanosecond-safe), otherwise the historical `f64` seconds.
#[derive(Clone, Debug)]
pub enum TimeKeys {
    I64(Vec<i64>),
    F64(Vec<f64>),
}

impl TimeKeys {
    pub fn len(&self) -> usize {
        match self {
            TimeKeys::I64(v) => v.len(),
            TimeKeys::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total order with a row-stable tie break applied by the caller. A gap
    /// (`i64::MIN`) sorts last, matching the old `NaN -> +inf` rule.
    fn cmp(&self, a: usize, b: usize) -> std::cmp::Ordering {
        match self {
            TimeKeys::I64(v) => {
                let key = |i: i64| if i == i64::MIN { i64::MAX } else { i };
                key(v[a]).cmp(&key(v[b]))
            }
            TimeKeys::F64(v) => v[a]
                .partial_cmp(&v[b])
                .unwrap_or(std::cmp::Ordering::Equal),
        }
    }

    /// Display form for split reports (seconds or raw ticks, whichever unit the
    /// source used). Precision beyond binary64 is not claimed here.
    pub fn value(&self, i: usize) -> f64 {
        match self {
            TimeKeys::I64(v) => {
                if v[i] == i64::MIN {
                    f64::INFINITY
                } else {
                    v[i] as f64
                }
            }
            TimeKeys::F64(v) => v[i],
        }
    }

    /// Materialise the ordering key as f64 for consumers that only need a
    /// monotone time axis (values beyond 2^53 are approximate, as documented).
    pub fn to_f64(&self) -> Vec<f64> {
        (0..self.len()).map(|i| self.value(i)).collect()
    }

    fn difference(&self, a: usize, b: usize) -> f64 {
        match self {
            TimeKeys::I64(v) => {
                if v[a] == i64::MIN || v[b] == i64::MIN {
                    f64::INFINITY
                } else {
                    v[b].saturating_sub(v[a]) as f64
                }
            }
            TimeKeys::F64(v) => v[b] - v[a],
        }
    }
}

fn sorted_by(keys: &TimeKeys) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&a, &b| keys.cmp(a, b).then(a.cmp(&b)));
    order
}

/// #948: the row ids of the book samples.
struct BookIdx {
    train: Vec<usize>,
    validation: Vec<usize>,
    test: Vec<usize>,
}

/// #948: the book return column of the training table, when book rows are requested.
fn book_return(spec: &SplitSpec, t: &Table) -> Option<Vec<f64>> {
    let cols = spec.trading.as_ref().filter(|c| c.book_rows)?;
    let j = t.index_of(cols.return_column.as_deref()?).ok()?;
    t.numeric[j].then(|| t.col(j).to_vec())
}

/// Time, group, return and funding of the validation and test rows (#263).
#[allow(clippy::too_many_arguments)]
fn build_trading(
    cols: &TradingColumns,
    spec: &SplitSpec,
    filtered: &Table,
    gate_rows: (&Table, &[bool]),
    (train_idx, validation_idx, test_idx): (&[usize], &[usize], &[usize]),
    (train, validation, test): (&Sample, Option<&Sample>, &Sample),
    validation_context: (&[usize], Option<&Sample>),
    test_context: (&[usize], Option<&Sample>),
) -> Result<TradingSplit, String> {
    let tc = spec
        .time_col
        .ok_or("a P&L objective needs a time column (--time <col>)")?;
    let time = time_keys(filtered, tc).to_f64();
    let group: Vec<u64> = match spec.group_col {
        Some(gc) => group_ids(filtered, gc).0.into_iter().map(|g| g as u64).collect(),
        None => vec![0u64; filtered.len()],
    };
    let numeric = |name: &str, what: &str| -> Result<Vec<f64>, String> {
        let j = filtered
            .index_of(name)
            .map_err(|e| format!("{} column: {}", what, e))?;
        if !filtered.numeric[j] {
            return Err(format!("{} column '{}' is not numeric", what, name));
        }
        Ok(filtered.col(j).to_vec())
    };
    let ret_col = match &cols.return_column {
        Some(name) => Some(numeric(name, "return")?),
        None => None,
    };
    let fund_col = match &cols.funding_column {
        Some(name) => Some(numeric(name, "funding")?),
        None => None,
    };
    let slice = |idx: &[usize], sample: &Sample| -> TradingSlice {
        let ret: Vec<f64> = match &ret_col {
            Some(c) => idx.iter().map(|&i| c[i]).collect(),
            None => sample.y.clone(),
        };
        let ret = if cols.log_returns {
            ret.into_iter().map(f64::exp_m1).collect()
        } else {
            ret
        };
        TradingSlice {
            rows: crate::trading::TradingRows {
                time: idx.iter().map(|&i| time[i]).collect(),
                group: idx.iter().map(|&i| group[i]).collect(),
                funding: match &fund_col {
                    Some(c) => idx.iter().map(|&i| c[i]).collect(),
                    None => Vec::new(),
                },
            },
            ret,
        }
    };
    // #1214, #1268: every slice reads the evaluation rule, so a dwell counts
    // the same rows in the training fitness as in every priced book.
    let slices = (cols.train.then_some(train_idx), validation.is_some().then_some(validation_idx), test_idx);
    let masks = match &cols.mask {
        None => None,
        Some(gate) => {
            let s = evaluation_states(gate, spec, gate_rows, slices)?;
            Some(TradingMasks { train: s.train, validation: s.validation, test: s.test })
        }
    };
    let gate_states = cols.state_gates.iter().map(|g| evaluation_states(g, spec, gate_rows, slices)).collect::<Result<Vec<_>, _>>()?;
    let deferred_gate_rows = if cols.gate_rows.is_empty() {
        None
    } else {
        Some(GateRows::new(spec, gate_rows, &cols.gate_rows, slices)?)
    };
    let mut train_values = Vec::with_capacity(cols.train_values.len());
    if cols.train {
        for name in &cols.train_values {
            let c = numeric(name, if cols.slice_values { "compose" } else { "switch" })?;
            train_values.push(train_idx.iter().map(|&i| c[i]).collect());
        }
    }
    let (mut validation_values, mut test_values) = (Vec::new(), Vec::new());
    if cols.slice_values {
        for name in &cols.train_values {
            let c = numeric(name, "compose")?;
            if validation.is_some() {
                validation_values.push(validation_idx.iter().map(|&i| c[i]).collect());
            }
            test_values.push(test_idx.iter().map(|&i| c[i]).collect());
        }
    }
    Ok(TradingSplit {
        masks,
        train_values,
        validation_values,
        test_values,
        gate_states,
        gate_rows: deferred_gate_rows,
        train: cols.train.then(|| slice(train_idx, train)),
        validation: validation.map(|v| slice(validation_idx, v)),
        test: slice(test_idx, test),
        validation_context: validation_context.1.map(|s| TradingContext { x: s.x.clone(), slice: slice(validation_context.0, s) }),
        test_context: test_context.1.map(|s| TradingContext { x: s.x.clone(), slice: slice(test_context.0, s) }),
    })
}

/// #1214: the barriers of `rcsr-gate-state/1` for the search slices. The test
/// slice is priced: each declared locked range with its lookback embargo. The
/// validation slice is a selection read: the same plus every test interval of a
/// split table with the split's embargo, or the test block from its first row.
fn gate_barriers(spec: &SplitSpec, test_start: f64) -> (Vec<crate::regime_gate::Barrier>, Vec<crate::regime_gate::Barrier>) {
    use crate::regime_gate::{Barrier, BarrierKind};
    let mut pricing = Vec::new();
    if let Some(d) = &spec.declared_lockbox {
        let floored = label_floored(d, spec);
        for range in std::iter::once(d.lockbox).chain(d.also) {
            pricing.push(Barrier { start: range.start as f64, end: (range.end + floored.embargo.seconds) as f64, kind: BarrierKind::Locked });
        }
    }
    let mut selection = pricing.clone();
    match &spec.intervals {
        Some(iv) => {
            for &(s, e) in &iv.declared.test {
                selection.push(Barrier { start: s as f64, end: (e + iv.embargo) as f64, kind: BarrierKind::Test });
            }
        }
        None if test_start.is_finite() => selection.push(Barrier { start: test_start, end: f64::INFINITY, kind: BarrierKind::Test }),
        None => {}
    }
    (pricing, selection)
}

/// The row ids of the training (when requested), validation and test slices.
type SliceIdx<'a> = (Option<&'a [usize]>, Option<&'a [usize]>, &'a [usize]);

/// #1214, #1268: the `rcsr-gate-state/1` states of `gate` on the training and
/// validation rows (selection barriers) and the test rows (pricing barriers).
/// The gate rows are every row of the data file (`gate_rows.0`, before any row
/// filter) with a finite time; `gate_rows.1` marks the rows the filtered table
/// kept, so slice row `i` is the `i`-th kept row.
fn evaluation_states(gate: &crate::regime_gate::GateSpec, spec: &SplitSpec, gate_rows: (&Table, &[bool]), slices: SliceIdx) -> Result<SliceGateStates, String> {
    GateRows::new(spec, gate_rows, &gate.columns, slices)?.states(gate)
}

/// #1214, #1182: the gate rows of `rcsr-gate-state/1` with the raw values of
/// some columns, the barriers of the slices and the gate row of every slice
/// row, so the states of a gate known only later (a gate search finalist)
/// follow the same rule as a gate known before the rows.
#[derive(Clone, Debug, Default)]
pub struct GateRows {
    time: Vec<f64>,
    group: Vec<u64>,
    columns: Vec<String>,
    values: Vec<Vec<f64>>,
    pricing: Vec<crate::regime_gate::Barrier>,
    selection: Vec<crate::regime_gate::Barrier>,
    /// The gate row of every training, validation and test slice row.
    train: Option<Vec<usize>>,
    validation: Option<Vec<usize>>,
    test: Vec<usize>,
}

impl GateRows {
    fn new(spec: &SplitSpec, (table, keep): (&Table, &[bool]), columns: &[String], (train_idx, validation_idx, test_idx): SliceIdx) -> Result<GateRows, String> {
        let tc = spec.time_col.ok_or("the gate state needs a time column (--time <col>)")?;
        let n = table.len();
        let time = time_keys(table, tc).to_f64();
        let group: Vec<u64> = match spec.group_col {
            Some(gc) => group_ids(table, gc).0.into_iter().map(|g| g as u64).collect(),
            None => vec![0u64; n],
        };
        let mut values: Vec<Vec<f64>> = Vec::with_capacity(columns.len());
        for name in columns {
            let j = table.index_of(name).map_err(|e| format!("mask column: {}", e))?;
            if !table.numeric[j] {
                return Err(format!("mask column '{}' is not numeric", name));
            }
            values.push(table.col(j).to_vec());
        }
        let kept: Vec<usize> = (0..n).filter(|&r| keep.get(r).copied().unwrap_or(true)).collect();
        let rows = |idx: &[usize]| -> Vec<usize> { idx.iter().map(|&i| kept[i]).collect() };
        let test = rows(test_idx);
        let first = test.iter().map(|&r| time[r]).fold(f64::INFINITY, f64::min);
        let (pricing, selection) = gate_barriers(spec, first);
        Ok(GateRows { time, group, columns: columns.to_vec(), values, pricing, selection, train: train_idx.map(rows), validation: validation_idx.map(rows), test })
    }

    /// The states of `gate` on the slice rows and the warm-up of the validation
    /// and test slices. Every column of the gate must be one of the kept columns.
    pub fn states(&self, gate: &crate::regime_gate::GateSpec) -> Result<SliceGateStates, String> {
        use crate::regime_gate::GateTape;
        let n = self.time.len();
        let cols: Vec<&[f64]> = gate
            .columns
            .iter()
            .map(|name| {
                self.columns.iter().position(|c| c == name).map(|k| self.values[k].as_slice()).ok_or_else(|| format!("mask column: no column '{}' among the gate rows", name))
            })
            .collect::<Result<_, _>>()?;
        let first = |rows: &[usize]| rows.iter().map(|&r| self.time[r]).fold(f64::INFINITY, f64::min);
        // One pass over every gate row per barrier set: 2 marks a row not read.
        let pass = |barriers: &[crate::regime_gate::Barrier], starts: &[f64]| -> Result<(Vec<u8>, Vec<crate::regime_gate::WarmUp>), String> {
            let mut tape = GateTape::with_starts(gate, barriers.to_vec(), starts);
            let mut state: Vec<u8> = vec![2; n];
            let mut row = vec![0.0f64; cols.len()];
            for r in 0..n {
                let s = tape.step_with(self.group[r], self.time[r], || {
                    for (k, c) in cols.iter().enumerate() {
                        row[k] = c[r];
                    }
                    crate::expr::eval(&gate.tree, &row)
                })?;
                if let Some(on) = s {
                    state[r] = u8::from(on);
                }
            }
            Ok((state, tape.warm_ups()))
        };
        let pick = |state: &[u8], rows: &[usize], what: &str| -> Result<Vec<bool>, String> {
            rows.iter()
                .map(|&r| match state[r] {
                    2 => Err(barrier_error(what, self.time[r])),
                    s => Ok(s == 1),
                })
                .collect()
        };
        let (priced, priced_start) = pass(&self.pricing, &[first(&self.test)])?;
        let test = pick(&priced, &self.test, "test")?;
        let (mut train, mut validation, mut validation_start) = (None, None, None);
        if self.train.is_some() || self.validation.is_some() {
            let starts: Vec<f64> = self.validation.iter().map(|rows| first(rows)).collect();
            let (selected, selected_start) = pass(&self.selection, &starts)?;
            if let Some(rows) = &self.validation {
                validation = Some(pick(&selected, rows, "validation")?);
                validation_start = selected_start.first().copied();
            }
            if let Some(rows) = &self.train {
                train = Some(pick(&selected, rows, "training")?);
            }
        }
        Ok(SliceGateStates { train, validation, test, validation_start, test_start: priced_start[0] })
    }

    /// #1279: the readable gate rows under the selection barriers, for a search
    /// that scores many gates on the training rows.
    pub fn plan(&self) -> Result<GatePlan, String> {
        let train = self.train.as_ref().ok_or("the gate plan needs the training rows")?;
        struct Lane {
            seen: f64,
            last: f64,
            id: Option<u32>,
        }
        let barred = |t: f64| self.selection.iter().any(|b| b.contains(t));
        let restarts = |last: f64, t: f64| self.selection.iter().any(|b| last < b.start && b.start <= t);
        let mut lanes: std::collections::HashMap<u64, Lane> = std::collections::HashMap::new();
        let (mut rows, mut group, mut groups) = (Vec::new(), Vec::new(), 0u32);
        let mut at = vec![u32::MAX; self.time.len()];
        for r in 0..self.time.len() {
            let t = self.time[r];
            if !t.is_finite() {
                continue;
            }
            let lane = lanes.entry(self.group[r]).or_insert(Lane { seen: f64::NEG_INFINITY, last: f64::NEG_INFINITY, id: None });
            if t < lane.seen {
                return Err(format!("rows of group {} are not in time order at time {}", self.group[r], t));
            }
            lane.seen = t;
            if barred(t) {
                continue;
            }
            if lane.id.is_some() && restarts(lane.last, t) {
                lane.id = None;
            }
            let id = *lane.id.get_or_insert_with(|| {
                groups += 1;
                groups - 1
            });
            lane.last = t;
            at[r] = rows.len() as u32;
            rows.push(r);
            group.push(id);
        }
        let positions = train
            .iter()
            .map(|&r| match at[r] {
                u32::MAX => Err(barrier_error("training", self.time[r])),
                k => Ok(k as usize),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(GatePlan { rows, group, groups: groups as usize, train_rows: train.clone(), train: positions })
    }

    /// The gate value of every gate row.
    pub fn values(&self, gate: &crate::regime_gate::GateSpec) -> Result<Vec<f64>, String> {
        let cols = gate
            .columns
            .iter()
            .map(|name| self.column(name).map(<[f64]>::to_vec))
            .collect::<Result<Vec<_>, _>>()?;
        gate.values(&cols, self.time.len())
    }

    /// The raw values of column `name` on every gate row.
    pub fn column(&self, name: &str) -> Result<&[f64], String> {
        self.columns.iter().position(|c| c == name).map(|k| self.values[k].as_slice()).ok_or_else(|| format!("mask column: no column '{}' among the gate rows", name))
    }
}

/// #1279: the gate rows a gate state reads under the selection barriers, in file
/// order, with a state group per run of readable rows (a barrier restarts the
/// state of its group), and the position of every training row among them.
#[derive(Clone, Debug)]
pub struct GatePlan {
    /// Gate row of every readable row.
    rows: Vec<usize>,
    group: Vec<u32>,
    groups: usize,
    /// Gate row of every training row.
    train_rows: Vec<usize>,
    /// Position of every training row among the readable rows.
    train: Vec<usize>,
}

impl GatePlan {
    /// Gate rows that are exactly the `group.len()` training rows, all readable.
    pub fn dense(group: Vec<u32>) -> GatePlan {
        let n = group.len();
        GatePlan { rows: (0..n).collect(), groups: group.iter().map(|&g| g as usize + 1).max().unwrap_or(0), group, train_rows: (0..n).collect(), train: (0..n).collect() }
    }

    pub fn train_len(&self) -> usize {
        self.train.len()
    }

    /// The gate rows of the training rows.
    pub fn train_rows(&self) -> &[usize] {
        &self.train_rows
    }

    /// The `rcsr-gate-state/1` states of the training rows of the gate `value(r) - cut`
    /// over gate rows `r`, into `out` (one entry per training row). `scratch` holds
    /// the states of every readable row.
    pub fn train_states(&self, value: impl Fn(usize) -> f64, cut: f64, band: f64, dwell: usize, scratch: &mut Vec<bool>, out: &mut [bool]) {
        scratch.resize(self.rows.len(), false);
        crate::regime_gate::hysteresis_states_dense(|k| value(self.rows[k]) - cut, &self.group, self.groups, band, dwell, scratch);
        for (o, &p) in out.iter_mut().zip(&self.train) {
            *o = scratch[p];
        }
    }
}

fn barrier_error(what: &str, time: f64) -> String {
    format!(
        "the {} row at time {} lies inside a gate barrier: the gate state rule {} needs every training and validation row outside the test block and the test intervals with the split's embargo (a temporal split or a split table) and no slice row inside a locked range",
        what,
        time,
        crate::regime_gate::STATE_RULE
    )
}

/// Comparable ordering key for every row of a time column.
///
/// Integers are used exactly when the table has an `i64` view (a time-like
/// column parsed from integral text or loaded from an i64 store block), so
/// two nanosecond prints 1 ns apart stay distinct. Otherwise numbers and dates
/// are parsed to seconds; if any value cannot be parsed the whole column falls
/// back to lexicographic order, which is still a valid total order (and the
/// right one for zero-padded `YYYY-MM-DD`).
pub fn time_keys(t: &Table, col: usize) -> TimeKeys {
    let n = t.len();
    if let Some(ints) = t.ints(col) {
        return TimeKeys::I64(ints.to_vec());
    }
    // A numeric column without gaps is already in seconds: parsing its text
    // would only round-trip the same `f64`.
    if t.numeric[col] && !t.col(col).iter().any(|v| v.is_nan()) {
        return TimeKeys::F64(t.col(col).to_vec());
    }
    if let Some(d) = t.dict(col) {
        let parsed: Option<Vec<f64>> = (0..n).map(|r| parse_time(d.text(r))).collect();
        if let Some(v) = parsed {
            return TimeKeys::F64(v);
        }
        let mut pairs: Vec<(String, usize)> = (0..n)
            .map(|r| (d.text(r).trim().to_string(), r))
            .collect();
        pairs.sort();
        let mut key = vec![0.0; n];
        for (rank, (_s, r)) in pairs.into_iter().enumerate() {
            key[r] = rank as f64;
        }
        return TimeKeys::F64(key);
    }
    // High-cardinality numeric column with missing cells: compare the values
    // directly and sort gaps last.
    TimeKeys::F64(
        t.col(col)
            .iter()
            .map(|&v| if v.is_nan() { f64::INFINITY } else { v })
            .collect(),
    )
}

// ---------------------------------------------------------------------------
// #130: strict time parsing
// ---------------------------------------------------------------------------

/// What to do with a date-only value (`2024-01-02`, no clock).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DateOnlyPolicy {
    /// Refuse the file: the instant is under-specified. The default.
    Error,
    /// The value means 00:00:00 UTC.
    UtcMidnight,
    /// The value means the session close, 21:00 UTC (16:00 New York, EST).
    SessionClose,
}

impl DateOnlyPolicy {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "error" => Ok(DateOnlyPolicy::Error),
            "utc-midnight" => Ok(DateOnlyPolicy::UtcMidnight),
            "session-close" => Ok(DateOnlyPolicy::SessionClose),
            other => Err(format!(
                "unknown --date-only policy '{}' (expected error, utc-midnight or session-close)",
                other
            )),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            DateOnlyPolicy::Error => "error",
            DateOnlyPolicy::UtcMidnight => "utc-midnight",
            DateOnlyPolicy::SessionClose => "session-close",
        }
    }
}

/// Unit of a numeric time column.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TimeUnit {
    Seconds,
    Millis,
    Micros,
    Nanos,
}

impl TimeUnit {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "s" | "sec" | "seconds" => Ok(TimeUnit::Seconds),
            "ms" | "millis" | "milliseconds" => Ok(TimeUnit::Millis),
            "us" | "µs" | "micros" | "microseconds" => Ok(TimeUnit::Micros),
            "ns" | "nanos" | "nanoseconds" => Ok(TimeUnit::Nanos),
            other => Err(format!(
                "unknown --time-unit '{}' (expected s, ms, us or ns)",
                other
            )),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            TimeUnit::Seconds => "s",
            TimeUnit::Millis => "ms",
            TimeUnit::Micros => "us",
            TimeUnit::Nanos => "ns",
        }
    }
    /// Multiplier from this unit to seconds.
    fn to_seconds(self) -> f64 {
        match self {
            TimeUnit::Seconds => 1.0,
            TimeUnit::Millis => 1e-3,
            TimeUnit::Micros => 1e-6,
            TimeUnit::Nanos => 1e-9,
        }
    }
}

/// How to interpret a time column. The defaults are deliberately strict:
/// date-only values are an error and bare clock times are reported as UTC.
#[derive(Clone, Copy, Debug)]
pub struct TimeSpec {
    pub date_only: DateOnlyPolicy,
    /// Explicit unit for numeric columns; `None` auto-detects.
    pub unit: Option<TimeUnit>,
    /// Fixed UTC offset in seconds for timestamps without their own offset.
    /// `None` means UTC (and is reported, never silent).
    pub tz: Option<i64>,
}

impl Default for TimeSpec {
    fn default() -> Self {
        TimeSpec {
            date_only: DateOnlyPolicy::Error,
            unit: None,
            tz: None,
        }
    }
}

impl TimeSpec {
    /// Parse `--tz`: `UTC`/`Z` or a fixed offset such as `+02:00`, `-0500`.
    ///
    /// Named zones need a tz database (and DST rules); std has none, so they
    /// are refused with a suggestion rather than guessed.
    pub fn parse_tz(s: &str) -> Result<i64, String> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("utc") || t.eq_ignore_ascii_case("z") || t == "+00:00" {
            return Ok(0);
        }
        let (sign, rest) = match t.as_bytes().first() {
            Some(b'+') => (1i64, &t[1..]),
            Some(b'-') => (-1i64, &t[1..]),
            _ => {
                return Err(format!(
                    "--tz '{}': named time zones need a tz database; pass a fixed offset \
                     such as --tz -05:00 (or UTC)",
                    s
                ))
            }
        };
        let digits: String = rest.chars().filter(|c| *c != ':').collect();
        if digits.len() != 4 || !digits.chars().all(|c| c.is_ascii_digit()) {
            return Err(format!(
                "--tz '{}': expected a fixed offset such as -05:00 or +0530",
                s
            ));
        }
        let hh: i64 = digits[0..2].parse().unwrap_or(99);
        let mm: i64 = digits[2..4].parse().unwrap_or(99);
        if hh > 23 || mm > 59 {
            return Err(format!("--tz '{}': offset out of range", s));
        }
        Ok(sign * (hh * 3600 + mm * 60))
    }
}

/// What a time column contained and how it was converted, for the preparation
/// block and the split notes.
#[derive(Clone, Debug, Default)]
pub struct TimeReport {
    pub format: String,
    pub unit: String,
    pub date_only: String,
    pub rows: usize,
    /// Rows that carried their own UTC offset.
    pub offset_rows: usize,
    /// Numeric rows rescaled from ms/us/ns to seconds.
    pub scaled_rows: usize,
    pub notes: Vec<String>,
}

impl TimeReport {
    pub fn text_lines(&self) -> Vec<String> {
        let mut out = vec![format!(
            "# time: format={} unit={} date-only={} offset_rows={} scaled_rows={}",
            self.format, self.unit, self.date_only, self.offset_rows, self.scaled_rows
        )];
        out.extend(self.notes.iter().map(|n| format!("# time: {}", n)));
        out
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"format\":\"{}\",\"unit\":\"{}\",\"date_only\":\"{}\",\"rows\":{},\"offset_rows\":{},\"scaled_rows\":{},\"notes\":{}}}",
            self.format,
            self.unit,
            self.date_only,
            self.rows,
            self.offset_rows,
            self.scaled_rows,
            json_note_array(&self.notes)
        )
    }
}

fn json_note_array(notes: &[String]) -> String {
    let items: Vec<String> = notes
        .iter()
        .map(|n| format!("\"{}\"", n.replace('\\', "\\\\").replace('"', "\\\"")))
        .collect();
    format!("[{}]", items.join(","))
}

/// Numeric unit windows: the converted instant must land between 1973 and
/// 2103. The windows are disjoint by a factor of 1000, so realistic data is
/// unambiguous; tiny values (row indices) are handled separately.
const EPOCH_MIN_SECS: f64 = 1.0e8;
const EPOCH_MAX_SECS: f64 = 4.2e9;

fn unit_fits(vmin: f64, vmax: f64, unit: TimeUnit) -> bool {
    let inv = 1.0 / unit.to_seconds();
    let lo = EPOCH_MIN_SECS * inv;
    let hi = EPOCH_MAX_SECS * inv;
    vmin >= lo && vmax <= hi
}

fn detect_time_unit(values: &[f64], spec: &TimeSpec) -> Result<(TimeUnit, usize), String> {
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let mut finite = 0usize;
    for &v in values {
        if v.is_finite() {
            finite += 1;
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if finite == 0 {
        return Err("time column has no finite values".to_string());
    }
    if let Some(u) = spec.unit {
        return Ok((u, finite));
    }
    // Row-index-like columns: too small to be an epoch in any unit. Keep the
    // historical meaning (seconds) so synthetic integer time axes are
    // unchanged.
    if vmin >= 0.0 && vmax < EPOCH_MIN_SECS {
        return Ok((TimeUnit::Seconds, 0));
    }
    let fits: Vec<TimeUnit> = [TimeUnit::Seconds, TimeUnit::Millis, TimeUnit::Micros, TimeUnit::Nanos]
        .into_iter()
        .filter(|&u| unit_fits(vmin, vmax, u))
        .collect();
    match fits.as_slice() {
        [one] => Ok((*one, if *one == TimeUnit::Seconds { 0 } else { finite })),
        [] => Err(format!(
            "numeric time column spans [{} ..= {}] and fits no single epoch unit \
             (s/ms/us/ns); pass --time-unit s|ms|us|ns if you know the unit",
            vmin, vmax
        )),
        many => Err(format!(
            "numeric time column is ambiguous: it fits {} units ({}); pass --time-unit \
             s|ms|us|ns",
            many.len(),
            many.iter().map(|u| u.name()).collect::<Vec<_>>().join(", ")
        )),
    }
}

fn days_in_month(y: i64, m: i64) -> i64 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 => 29,
        2 => 28,
        _ => 0,
    }
}

struct ParsedTime {
    secs: f64,
    /// Comparable signature of the syntactic form: separator, date-only vs
    /// date-time, and whether the value carried an offset.
    signature: String,
    has_offset: bool,
    date_only: bool,
}

/// Parse one strict ISO 8601 / RFC 3339 value.
fn parse_iso(s: &str, spec: &TimeSpec) -> Result<ParsedTime, String> {
    let (date, clock) = match s.split_once(['T', ' ']) {
        Some((d, c)) => (d, Some(c.trim())),
        None => (s, None),
    };
    if date.is_empty() {
        return Err(format!("'{}' has no date", s));
    }
    let sep = if date.contains('/') {
        '/'
    } else {
        '-'
    };
    let parts: Vec<&str> = date.split(sep).collect();
    if parts.len() != 3 || parts.iter().any(|p| p.is_empty()) {
        return Err(format!(
            "'{}': expected YYYY-MM-DD (or YYYY/MM/DD){}",
            s,
            if clock.is_some() { " with an optional clock" } else { "" }
        ));
    }
    let digits = |p: &str, max: usize| p.len() <= max && !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit());
    if !(parts[0].len() == 4 && digits(parts[0], 4)) {
        return Err(format!(
            "'{}': the year must have four digits (YYYY-MM-DD), got '{}'",
            s, parts[0]
        ));
    }
    if !digits(parts[1], 2) {
        return Err(format!("'{}': bad month '{}'", s, parts[1]));
    }
    if !digits(parts[2], 2) {
        return Err(format!("'{}': bad day '{}'", s, parts[2]));
    }
    let y: i64 = parts[0].parse().map_err(|_| format!("'{}': bad year '{}'", s, parts[0]))?;
    let mo: i64 = parts[1].parse().map_err(|_| format!("'{}': bad month '{}'", s, parts[1]))?;
    let d: i64 = parts[2].parse().map_err(|_| format!("'{}': bad day '{}'", s, parts[2]))?;
    if !(1..=12).contains(&mo) {
        return Err(format!("'{}': month {} is out of range", s, mo));
    }
    if d < 1 || d > days_in_month(y, mo) {
        return Err(format!("'{}': day {} is out of range for {}-{:02}", s, d, y, mo));
    }
    let mut secs = days_from_civil(y, mo, d) as f64 * 86400.0;
    let mut has_offset = false;
    let mut has_clock = false;
    if let Some(mut c) = clock {
        if c.is_empty() {
            return Err(format!("'{}': empty clock after T/space", s));
        }
        has_clock = true;
        let mut offset = 0i64;
        if c.ends_with('Z') || c.ends_with('z') {
            has_offset = true;
            c = &c[..c.len() - 1];
        } else if let Some(pos) = c.rfind(['+', '-']) {
            if pos > 0 {
                has_offset = true;
                let sign = if c.as_bytes()[pos] == b'-' { -1 } else { 1 };
                let off = &c[pos + 1..];
                let digits: String = off.chars().filter(|ch| *ch != ':').collect();
                if digits.len() != 4 || !digits.chars().all(|ch| ch.is_ascii_digit()) {
                    return Err(format!("'{}': bad UTC offset '+{}'", s, &c[pos..]));
                }
                let oh: i64 = digits[0..2].parse().unwrap_or(99);
                let om: i64 = digits[2..4].parse().unwrap_or(99);
                if oh > 23 || om > 59 {
                    return Err(format!("'{}': UTC offset out of range", s));
                }
                offset = sign * (oh * 3600 + om * 60);
                c = &c[..pos];
            }
        }
        let tp: Vec<&str> = c.split(':').collect();
        if tp.len() < 2 || tp.len() > 3 {
            return Err(format!("'{}': expected HH:MM[:SS[.fff]]", s));
        }
        let hh: i64 = Some(tp[0].trim())
            .filter(|p| digits(p, 2))
            .and_then(|p| p.parse().ok())
            .ok_or_else(|| format!("'{}': bad hour '{}'", s, tp[0]))?;
        let mm: i64 = Some(tp[1].trim())
            .filter(|p| digits(p, 2))
            .and_then(|p| p.parse().ok())
            .ok_or_else(|| format!("'{}': bad minute '{}'", s, tp[1]))?;
        let ss: f64 = if tp.len() == 3 {
            let sec = tp[2].trim();
            let (whole, frac) = sec.split_once('.').map_or((sec, None), |(w, f)| (w, Some(f)));
            let frac_ok = frac.map_or(true, |f| digits(f, usize::MAX));
            Some(sec)
                .filter(|_| digits(whole, 2) && frac_ok)
                .and_then(|p| p.parse().ok())
                .ok_or_else(|| format!("'{}': bad second '{}'", s, tp[2]))?
        } else {
            0.0
        };
        if !(0..=23).contains(&hh) || !(0..=59).contains(&mm) || !(0.0..61.0).contains(&ss) {
            return Err(format!("'{}': clock component out of range", s));
        }
        secs += hh as f64 * 3600.0 + mm as f64 * 60.0 + ss;
        // An explicit offset converts to UTC. Without one, use --tz or UTC;
        // the caller records which assumption was used.
        let applied = if has_offset {
            offset
        } else {
            spec.tz.unwrap_or(0)
        };
        secs -= applied as f64;
    } else {
        match spec.date_only {
            DateOnlyPolicy::Error => {
                return Err(format!(
                    "'{}' is date-only: its instant is under-specified. Pass \
                     --date-only utc-midnight or --date-only session-close",
                    s
                ))
            }
            DateOnlyPolicy::UtcMidnight => {}
            DateOnlyPolicy::SessionClose => secs += 21.0 * 3600.0,
        }
    }
    // Widths catch the `2024-1-2` vs `2024-01-02` mix that a purely
    // lexicographic fallback would order wrongly. Offsets are compared
    // separately: with --tz a mixed offset/plain column is allowed.
    let signature = format!(
        "{}{}{}{}",
        sep,
        has_clock,
        parts[1].len(),
        parts[2].len()
    );
    Ok(ParsedTime {
        secs,
        signature,
        has_offset,
        date_only: !has_clock,
    })
}

/// Parse a timestamp to seconds with the strictest defaults.
///
/// Accepts plain numbers (returned unchanged), `YYYY-MM-DD` (as UTC midnight,
/// for backwards compatibility of this helper), `YYYY/MM/DD` and an optional
/// `T`/space separated `HH:MM[:SS[.fff]]` with `Z` or `±HH:MM` offsets.
/// The year has four digits; month, day, hour and minute have one or two digits;
/// seconds are digits with an optional fraction.
/// [`time_keys_with`] is the column-level entry point and enforces the
/// date-only policy.
pub fn parse_time(s: &str) -> Option<f64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(v) = s.parse::<f64>() {
        return Some(v);
    }
    let spec = TimeSpec {
        date_only: DateOnlyPolicy::UtcMidnight,
        ..Default::default()
    };
    parse_iso(s, &spec).ok().map(|p| p.secs)
}

/// Comparable ordering keys for a time column, with an explicit [`TimeSpec`].
///
/// Numeric columns are unit-detected (s/ms/us/ns) and normalised to seconds;
/// ISO 8601 columns are offset-aware and must share one format (and one
/// offset convention unless `--tz` overrides). Every conversion and assumption
/// is returned in [`TimeReport`].
pub fn time_keys_with(
    t: &Table,
    col: usize,
    spec: &TimeSpec,
) -> Result<(Vec<f64>, TimeReport), String> {
    let n = t.len();
    let mut report = TimeReport {
        date_only: spec.date_only.name().to_string(),
        ..Default::default()
    };
    // A full numeric column: detect and normalise its unit. A high-cardinality
    // numeric column with missing cells takes the same path (NaN is a gap).
    if t.numeric[col] || t.dict(col).is_none() {
        let values = t.col(col);
        let (unit, scaled) = detect_time_unit(values, spec)?;
        let factor = unit.to_seconds();
        let keys: Vec<f64> = values
            .iter()
            .map(|&v| {
                if v.is_nan() {
                    f64::INFINITY
                } else {
                    v * factor
                }
            })
            .collect();
        report.format = "numeric".to_string();
        report.unit = unit.name().to_string();
        report.rows = n;
        report.scaled_rows = scaled;
        if scaled > 0 {
            report.notes.push(format!(
                "numeric time column read as {} and scaled to seconds ({} row(s))",
                unit.name(),
                scaled
            ));
        } else {
            report
                .notes
                .push(format!("numeric time column read as {}", unit.name()));
        }
        return Ok((keys, report));
    }
    let dict = t.dict(col).expect("dictionary checked above");
    let mut keys = Vec::with_capacity(n);
    let mut signature: Option<String> = None;
    let mut first_has_offset: Option<bool> = None;
    let mut offset_rows = 0usize;
    let mut plain_rows = 0usize;
    let mut date_only_rows = 0usize;
    let mut assumed_utc = false;
    for r in 0..n {
        let raw = dict.text(r).trim();
        if raw.is_empty() || is_missing_token(raw) {
            keys.push(f64::INFINITY);
            continue;
        }
        let parsed = parse_iso(raw, spec)
            .map_err(|e| format!("data row {} (time column '{}'): {}", r + 1, t.names[col], e))?;
        if let Some(sig) = &signature {
            // Mixed formats are refused; an offset/plain mix is refused unless
            // --tz tells us what the plain values mean.
            if *sig != parsed.signature {
                return Err(format!(
                    "data row {} (time column '{}'): mixed time formats ('{}' after an earlier \
                     '{}'); normalise the column, or pass --tz/--date-only with one convention",
                    r + 1,
                    t.names[col],
                    raw,
                    dict.text(0)
                ));
            }
            if first_has_offset != Some(parsed.has_offset) && spec.tz.is_none() {
                return Err(format!(
                    "data row {} (time column '{}'): mixes offset-bearing and offset-less \
                     timestamps ('{}'); pass --tz UTC or a fixed offset to state what the \
                     offset-less values mean",
                    r + 1,
                    t.names[col],
                    raw
                ));
            }
        } else {
            signature = Some(parsed.signature.clone());
            first_has_offset = Some(parsed.has_offset);
        }
        if parsed.has_offset {
            offset_rows += 1;
        } else {
            plain_rows += 1;
        }
        if parsed.date_only {
            date_only_rows += 1;
        }
        if !parsed.has_offset && spec.tz.is_none() && !assumed_utc && !parsed.date_only {
            assumed_utc = true;
        }
        keys.push(parsed.secs);
    }
    let sig = signature.unwrap_or_else(|| "-".to_string());
    report.format = if sig.contains('/') { "iso8601-slash" } else { "iso8601" }.to_string();
    report.unit = "s".to_string();
    report.rows = n;
    report.offset_rows = offset_rows;
    if date_only_rows > 0 {
        report.notes.push(format!(
            "{} date-only value(s) read as {}",
            date_only_rows,
            spec.date_only.name()
        ));
    }
    if assumed_utc {
        report
            .notes
            .push("offset-less timestamps interpreted as UTC (no --tz given)".to_string());
    }
    if offset_rows > 0 {
        report
            .notes
            .push(format!("{} row(s) converted from their ISO 8601 offset to UTC", offset_rows));
    }
    if plain_rows > 0 && offset_rows > 0 {
        report
            .notes
            .push("mixed offset/offset-less input accepted because --tz was given".to_string());
    }
    Ok((keys, report))
}

/// Days since the Unix epoch (Howard Hinnant's `days_from_civil`).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Stable group ids (0..g) from a label or numeric column, plus the group names.
pub fn group_ids(t: &Table, col: usize) -> (Vec<usize>, Vec<String>) {
    let mut names: Vec<String> = Vec::new();
    let mut ids = Vec::with_capacity(t.len());
    if let Some(d) = t.dict(col) {
        let mut map: HashMap<&str, usize> = HashMap::new();
        for r in 0..t.len() {
            let key = d.text(r).trim();
            let id = match map.get(key) {
                Some(&i) => i,
                None => {
                    let i = names.len();
                    names.push(key.to_string());
                    map.insert(key, i);
                    i
                }
            };
            ids.push(id);
        }
        return (ids, names);
    }
    // A high-cardinality numeric group column: the value itself is the key.
    let mut map: HashMap<u64, usize> = HashMap::new();
    for r in 0..t.len() {
        let v = t.value(r, col);
        let key = v.to_bits();
        let id = match map.get(&key) {
            Some(&i) => i,
            None => {
                let i = names.len();
                names.push(format!("{}", v));
                map.insert(key, i);
                i
            }
        };
        ids.push(id);
    }
    (ids, names)
}

// ---------------------------------------------------------------------------
// History and delayed variables (time-delay embedding)
// ---------------------------------------------------------------------------

/// Options for turning a table into a time-delay embedding.
#[derive(Clone, Default)]
pub struct LagSpec {
    /// Number of delayed copies added per input variable (`x_lag1 .. x_lagN`).
    pub lags: usize,
    /// Fraction of each series kept as *history*: its leading rows are dropped
    /// from the scored data but still supply the past for later rows.
    pub history_frac: f64,
    /// Start a new series when the time step exceeds this multiple of the
    /// series' median step (`0` disables gap splitting).
    pub gap_break: f64,
    /// #130: how the time column is parsed.
    pub time: TimeSpec,
}

#[derive(Clone, Default)]
pub struct LagReport {
    pub lags: usize,
    /// The declared bar menu (`--lag-set`), or `1..=lags` for `--lags`.
    pub menu: Vec<usize>,
    /// Variables before and after the delayed copies are added.
    pub nvars_before: usize,
    pub nvars_after: usize,
    pub series: usize,
    pub rows_in: usize,
    pub rows_kept: usize,
    pub history_rows: usize,
    pub breaks: usize,
    pub notes: Vec<String>,
}

/// Append `x_lag1 .. x_lagK` columns for every input variable.
///
/// The past of a row is its predecessor **inside the same series**, where a
/// series is a group (when `--group-by` is set) broken further at time gaps.
/// The first `max(K, history_frac · series_length)` rows of every series are
/// dropped: they cannot be scored without looking before the start of the
/// series, and the rest of the history reserve is exactly the "Maximum History
/// Data" idea — rows that only exist to give later rows a past.
pub fn add_lags(
    t: &Table,
    vars: &[String],
    lag: &LagSpec,
    time_col: Option<usize>,
    group_col: Option<usize>,
) -> Result<(Table, Vec<String>, LagReport), String> {
    let menu: Vec<usize> = (1..=lag.lags).collect();
    add_lags_menu(t, vars, lag, &menu, time_col, group_col)
}

/// [`add_lags`] with a declared menu of delays in bars (`--lag-set 1,4,24,96`).
/// Column `x_lag<k>` is `x` delayed by `k` bars inside its series; `lag.lags` is
/// ignored. The report carries the variable count before and after.
pub fn add_lags_menu(
    t: &Table,
    vars: &[String],
    lag: &LagSpec,
    menu: &[usize],
    time_col: Option<usize>,
    group_col: Option<usize>,
) -> Result<(Table, Vec<String>, LagReport), String> {
    let n = t.len();
    let max_lag = menu.iter().copied().max().unwrap_or(0);
    let mut report = LagReport {
        lags: max_lag,
        menu: menu.to_vec(),
        nvars_before: vars.len(),
        nvars_after: vars.len() + vars.len() * menu.len(),
        rows_in: n,
        ..Default::default()
    };
    if menu.is_empty() && lag.history_frac <= 0.0 {
        report.nvars_after = vars.len();
        report.rows_kept = n;
        return Ok((t.clone(), vars.to_vec(), report));
    }
    let var_idx: Vec<usize> = vars
        .iter()
        .map(|v| t.index_of(v))
        .collect::<Result<_, _>>()?;

    // Series id per row, and the ordering key used inside a series.
    let (gid, group_count) = match group_col {
        Some(c) => {
            let (ids, names) = group_ids(t, c);
            (ids, names.len())
        }
        None => (vec![0usize; n], 1),
    };
    let keys: TimeKeys = match time_col {
        Some(c) => time_keys(t, c),
        None => TimeKeys::F64((0..n).map(|i| i as f64).collect()),
    };

    let mut by_series: Vec<Vec<usize>> = vec![Vec::new(); group_count];
    for i in 0..n {
        by_series[gid[i]].push(i);
    }

    // Walk each series in time order, cutting it into segments at big steps,
    // and record each row's segment and position inside it.
    let mut seg_id = vec![usize::MAX; n];
    let mut seg_pos = vec![0usize; n];
    let mut seg_rows: Vec<Vec<usize>> = Vec::new();
    for rows in by_series.iter_mut() {
        rows.sort_by(|&a, &b| keys.cmp(a, b).then(a.cmp(&b)));
        if rows.is_empty() {
            continue;
        }
        let dts: Vec<f64> = if lag.gap_break > 0.0 && rows.len() > 1 {
            rows.windows(2).map(|w| keys.difference(w[0], w[1])).collect()
        } else {
            Vec::new()
        };
        let threshold = {
            let mut sorted = dts.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            match sorted.get(sorted.len() / 2) {
                Some(&med) if med > 0.0 => Some(lag.gap_break * med),
                _ => None,
            }
        };
        let mut cur = usize::MAX;
        for (k, &r) in rows.iter().enumerate() {
            let starts = k == 0
                || match threshold {
                    Some(th) if dts[k - 1] > th => {
                        report.breaks += 1;
                        true
                    }
                    _ => false,
                };
            if starts {
                cur = seg_rows.len();
                seg_rows.push(Vec::new());
            }
            seg_id[r] = cur;
            seg_pos[r] = seg_rows[cur].len();
            seg_rows[cur].push(r);
        }
    }
    report.series = seg_rows.len();

    // Keep a row only once its segment has enough past for every lag and the
    // requested history reserve.
    let mut keep = vec![false; n];
    for i in 0..n {
        let len = seg_rows[seg_id[i]].len() as f64;
        let reserve = max_lag.max((lag.history_frac * len).ceil() as usize);
        if seg_pos[i] >= reserve {
            keep[i] = true;
        } else {
            report.history_rows += 1;
        }
    }

    // Names for the new columns, in the same variable order.
    let mut new_vars = vars.to_vec();
    let mut lag_names = Vec::new();
    for v in vars {
        for &k in menu {
            let name = format!("{}_lag{}", v, k);
            lag_names.push(name.clone());
            new_vars.push(name);
        }
    }

    let kept: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
    let mut out = t.select_indices(&kept);
    report.rows_kept = kept.len();
    if report.rows_kept == 0 {
        return Err("history/delays removed every row (reduce --lags/--history-frac)".to_string());
    }
    // Delayed copies are numeric and high-cardinality: values only, no text.
    let mut lag_values: Vec<Vec<f64>> = vec![Vec::with_capacity(kept.len()); lag_names.len()];
    for (r, &i) in kept.iter().enumerate() {
        let mut c = 0usize;
        for &j in &var_idx {
            for &k in menu {
                let v = if seg_pos[i] >= k {
                    let src = seg_rows[seg_id[i]][seg_pos[i] - k];
                    t.value(src, j)
                } else {
                    f64::NAN
                };
                lag_values[c].push(v);
                c += 1;
            }
        }
        let _ = r;
    }
    for (name, values) in lag_names.into_iter().zip(lag_values) {
        out.push_column(
            name,
            true,
            Column {
                values,
                ints: None,
                dict: None,
            },
        );
    }
    if report.breaks > 0 {
        report.notes.push(format!(
            "{} time gap(s) treated as series boundaries",
            report.breaks
        ));
    }
    report.notes.push(format!(
        "{} series, {} history row(s) dropped, {} delayed column(s) added",
        report.series,
        report.history_rows,
        menu.len() * vars.len()
    ));

    Ok((out, new_vars, report))
}

fn hash_str(s: &str, seed: u64) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ seed;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// True when a column name marks it as a time/ordering axis.
fn time_name(name: &str) -> bool {
    let name = name.to_lowercase();
    ["time", "date", "timestamp", "datetime", "ts", "day", "dt"]
        .iter()
        .any(|k| name == *k || name.contains(k))
}

/// True when column `j` looks like a time/ordering axis (by name, or because it
/// is monotone non-decreasing and almost all distinct).
pub fn is_time_like(t: &Table, j: usize) -> bool {
    if time_name(&t.names[j]) {
        return true;
    }
    if !t.numeric[j] {
        return false;
    }
    let col: Vec<f64> = t.col(j).to_vec();
    let mono = col.windows(2).all(|w| w[0] <= w[1]);
    mono && t.distinct_count(j) * 5 >= col.len() * 4
}

/// True when column `j` looks like a group label: text, or a low-cardinality
/// numeric column.
pub fn is_group_like(t: &Table, j: usize) -> bool {
    let d = t.distinct_count(j);
    if !t.numeric[j] {
        return d >= 2;
    }
    d >= 2 && d * 5 <= t.len().max(5) + 1
}

/// First column (excluding `exclude`) that looks like a time axis.
pub fn find_time_col(t: &Table, exclude: &[usize]) -> Option<usize> {
    (0..t.names.len())
        .find(|&j| !exclude.contains(&j) && is_time_like(t, j))
}

/// First column (excluding `exclude`) that looks like a group label.
pub fn find_group_col(t: &Table, exclude: &[usize]) -> Option<usize> {
    (0..t.names.len())
        .find(|&j| !exclude.contains(&j) && is_group_like(t, j))
}

/// Pick a split mode from the shape of the table.
///
/// Returns `(mode, time column, group column, notes)`. The caller decides
/// whether to accept it; nothing is changed silently.
pub fn suggest_split(
    t: &Table,
    target_idx: usize,
    var_idx: &[usize],
) -> (SplitMode, Option<usize>, Option<usize>, Vec<String>) {
    let mut notes: Vec<String> = Vec::new();
    let mut exclude: Vec<usize> = vec![target_idx];
    exclude.extend_from_slice(var_idx);

    let time_col = find_time_col(t, &exclude);
    if let Some(j) = time_col {
        exclude.push(j);
    }
    let group_col = find_group_col(t, &exclude);

    // Notes describe the *observation*, never the decision: the caller may be
    // the `--split auto` path (which adopts the mode) or the warning path
    // (which does not). Asserting "using a chronological split" here made the
    // warning contradict the `split=random` line it accompanied.
    let mode = match (time_col, group_col) {
        (Some(j), Some(g)) => {
            notes.push(format!(
                "found a time-like column '{}' and a group-like column '{}'",
                t.names[j], t.names[g]
            ));
            SplitMode::TemporalGroup
        }
        (Some(j), None) => {
            notes.push(format!("found a time-like column '{}'", t.names[j]));
            SplitMode::Temporal
        }
        (None, Some(g)) => {
            notes.push(format!("found a group-like column '{}'", t.names[g]));
            SplitMode::Group
        }
        (None, None) => {
            notes.push("found no time-like or group-like column".to_string());
            SplitMode::Random
        }
    };
    (mode, time_col, group_col, notes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(csv: &str) -> Table {
        parse_table(csv).unwrap()
    }

    fn temporal() -> SplitSpec {
        SplitSpec {
            mode: SplitMode::Temporal,
            time_col: Some(0),
            test_frac: 0.3,
            ..Default::default()
        }
    }

    #[test]
    fn missing_markers_are_parsed_as_gaps() {
        let t = table("x,y\n1,2\nNA,3\n,4\nnull,5\nNaN,6\n");
        assert!(t.numeric[0] && t.numeric[1]);
        assert_eq!(t.value(0, 0), 1.0);
        for r in 1..5 {
            assert!(t.value(r, 0).is_nan());
        }
        // A genuinely unparseable cell still makes the column non-numeric.
        let bad = table("x\n1\nnot-a-number\n");
        assert!(!bad.numeric[0]);
    }

    #[test]
    fn dtype_spec_parses_kinds_and_rejects_bad_entries() {
        let spec = parse_dtype_spec("flag=boolean, temp = continuous,sym=categorical").unwrap();
        assert_eq!(spec.len(), 3);
        assert_eq!(spec[0].0, "flag");
        assert_eq!(spec[0].1, DType::Boolean);
        assert_eq!(spec[2].1, DType::Categorical);
        assert!(parse_dtype_spec("flag=ordinal").unwrap_err().contains("boolean"));
        assert!(parse_dtype_spec("flag").unwrap_err().contains("<column>=<kind>"));
        assert!(parse_dtype_spec("flag=boolean,flag=continuous")
            .unwrap_err()
            .contains("more than once"));
    }

    #[test]
    fn apply_dtypes_expands_levels_and_keeps_boolean_raw() {
        let t = table("symbol,flag,y\nB,0,0\nA,1,1\nB,1,0\n");
        let typed = apply_dtypes(
            &t,
            &["symbol".into(), "flag".into()],
            &[
                ("symbol".into(), DType::Categorical),
                ("flag".into(), DType::Boolean),
            ],
            16,
        )
        .unwrap();
        assert_eq!(typed.vars, vec!["symbol=A", "symbol=B", "flag"]);
        assert_eq!(
            typed.dtypes,
            vec![DType::Boolean, DType::Boolean, DType::Boolean]
        );
        assert_eq!(typed.variables[1].source.as_deref(), Some("symbol"));
        let a = typed.table.index_of("symbol=A").unwrap();
        assert_eq!(
            typed.table.col(a).to_vec(),
            vec![0.0, 1.0, 0.0]
        );
    }

    #[test]
    fn quantile_interpolates_between_ranks() {
        let v = [0.0, 1.0, 2.0, 3.0];
        assert_eq!(quantile(&v, 0.0), 0.0);
        assert_eq!(quantile(&v, 1.0), 3.0);
        assert_eq!(quantile(&v, 0.5), 1.5);
        assert_eq!(quantile(&v, 0.25), 0.75);
        assert_eq!(quantile(&v, 0.75), 2.25);
        assert_eq!(quantile(&[7.0], 0.5), 7.0);
        assert!(quantile(&[], 0.5).is_nan());
    }

    /// `previous` walks each side in table order; its first missing row cannot
    /// look into the other side and is dropped instead.
    #[test]
    fn previous_fill_stays_inside_the_side() {
        let t = table("t,x,y\n0,1,0\n1,NA,0\n2,3,0\n3,NA,0\n4,NA,0\n5,6,0\n");
        let p = prepare_full_with(
            &t,
            &["x".into()],
            "y",
            &temporal(),
            &mut Mt::new(1),
            &PrepSpec {
                fill: FillMethod::Previous,
                center: Center::None,
                scale: Scale::None,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.train.x.iter().map(|r| r[0]).collect::<Vec<_>>(), vec![1.0, 1.0, 3.0, 3.0]);
        assert_eq!(p.prep.rows_filled, 2);
        // Test row 4 is the first row of its side and has no previous value.
        assert_eq!(p.prep.rows_dropped_missing, 1);
        assert_eq!(p.test.x.iter().map(|r| r[0]).collect::<Vec<_>>(), vec![6.0]);
    }

    /// `zero` is the literal fill, with no training statistic involved.
    #[test]
    fn zero_fill_sets_gaps_to_zero() {
        let t = table("t,x,y\n0,1,0\n1,NA,0\n2,3,0\n3,NA,0\n4,5,0\n5,6,0\n");
        let p = prepare_full_with(
            &t,
            &["x".into()],
            "y",
            &temporal(),
            &mut Mt::new(1),
            &PrepSpec {
                fill: FillMethod::Zero,
                center: Center::None,
                scale: Scale::None,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            p.train.x.iter().map(|r| r[0]).collect::<Vec<_>>(),
            vec![1.0, 0.0, 3.0, 0.0]
        );
        assert_eq!(
            p.test.x.iter().map(|r| r[0]).collect::<Vec<_>>(),
            vec![5.0, 6.0]
        );
        assert_eq!(p.prep.rows_filled, 2);
        assert_eq!(p.prep.rows_dropped_missing, 0);
    }

    /// `interpolate` uses the two observed neighbours inside a side and drops a
    /// gap at an edge rather than extrapolating.
    #[test]
    fn interpolate_uses_neighbours_and_drops_edges() {
        let t = table("t,x,y\n0,1,0\n1,NA,0\n2,3,0\n3,NA,0\n4,NA,0\n5,6,0\n");
        let p = prepare_full_with(
            &t,
            &["x".into()],
            "y",
            &temporal(),
            &mut Mt::new(1),
            &PrepSpec {
                fill: FillMethod::Interpolate,
                allow_interpolate: true,
                center: Center::None,
                scale: Scale::None,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(p.train.x.iter().map(|r| r[0]).collect::<Vec<_>>(), vec![1.0, 2.0, 3.0]);
        assert_eq!(p.prep.rows_filled, 1);
        // The trailing train gap and the leading test gap cannot interpolate.
        assert_eq!(p.prep.rows_dropped_missing, 2);
        assert_eq!(p.test.x.iter().map(|r| r[0]).collect::<Vec<_>>(), vec![6.0]);
    }

    /// #133: the default path (no fill, no outlier rule, no smoothing) reads
    /// the table directly. Only a mutating preparation copies the used columns.
    #[test]
    fn the_default_path_does_not_copy_the_used_columns() {
        let t = table("t,x,y\n0,1,2\n1,2,4\n2,3,6\n3,4,8\n4,5,10\n");
        let vars = ["x".to_string()];

        CELL_COPIES.with(|n| n.set(0));
        let p = prepare_full_with(
            &t,
            &vars,
            "y",
            &SplitSpec::default(),
            &mut Mt::new(1),
            &PrepSpec::default(),
        )
        .unwrap();
        assert_eq!(p.train.len() + p.test.len(), 5);
        assert_eq!(
            CELL_COPIES.with(|n| n.get()),
            0,
            "the default mean/std path must not materialise a row-major copy"
        );

        // #133: `drop` only reads cells to build the keep mask; it must not
        // trigger the row-major copy that mutating fills need.
        CELL_COPIES.with(|n| n.set(0));
        let _ = prepare_full_with(
            &t,
            &vars,
            "y",
            &SplitSpec::default(),
            &mut Mt::new(1),
            &PrepSpec {
                fill: FillMethod::Drop,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            CELL_COPIES.with(|n| n.get()),
            0,
            "a drop-only fill must not copy the used columns"
        );

        CELL_COPIES.with(|n| n.set(0));
        let _ = prepare_full_with(
            &t,
            &vars,
            "y",
            &SplitSpec::default(),
            &mut Mt::new(1),
            &PrepSpec {
                fill: FillMethod::Mean,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            CELL_COPIES.with(|n| n.get()),
            1,
            "a mutating fill needs one mutable copy"
        );
    }

    /// Rows `t,g,x,r,s,y` with `x` = row id. Time-major interleaves the three
    /// groups; symbol-major lists each group's rows together.
    fn trading_fixture(time_major: bool) -> Table {
        let (groups, steps) = (3usize, 50usize);
        let mut s = String::from("t,g,x,r,s,y\n");
        let mut id = 0;
        let mut push = |s: &mut String, g: usize, step: usize| {
            s.push_str(&format!(
                "{},g{},{},{},{},{}\n",
                step,
                g,
                id,
                0.001 * ((id * 7) % 11) as f64 - 0.004,
                1 + id % 5,
                (id as f64).sin()
            ));
            id += 1;
        };
        if time_major {
            for step in 0..steps {
                for g in 0..groups {
                    push(&mut s, g, step);
                }
            }
        } else {
            for g in 0..groups {
                for step in 0..steps {
                    push(&mut s, g, step);
                }
            }
        }
        table(&s)
    }

    fn trading_spec(canonical: bool, train: bool, t: &Table) -> SplitSpec {
        SplitSpec {
            mode: SplitMode::Temporal,
            time_col: Some(t.index_of("t").unwrap()),
            group_col: Some(t.index_of("g").unwrap()),
            test_frac: 0.2,
            scale_column: Some("s".into()),
            trading: Some(TradingColumns {
                return_column: Some("r".into()),
                log_returns: true,
                funding_column: None,
                train,
                cross_section: false,
                book_rows: false,
                mask: None,
                train_values: Vec::new(),
                slice_values: false,
                state_gates: Vec::new(),
                gate_rows: Vec::new(),
            }),
            canonical_train_order: canonical,
            ..Default::default()
        }
    }

    fn prepare_trading(t: &Table, spec: &SplitSpec) -> Prepared {
        let vars = vec!["x".to_string()];
        prepare_full_targets_weighted_with_indices(
            t,
            &vars,
            &["y"],
            None,
            spec,
            &mut Mt::new(3),
            &PrepSpec::default(),
        )
        .unwrap()
    }

    /// #948: fit label NaN where `id % 9 == 0`, book return NaN where `id % 18 == 0`.
    fn book_rows_fixture() -> Table {
        let (groups, steps) = (3usize, 50usize);
        let mut s = String::from("t,g,x,r,s,y\n");
        let mut id = 0usize;
        for step in 0..steps {
            for g in 0..groups {
                let r = if id % 18 == 0 { "nan".to_string() } else { format!("{}", 0.001 * ((id * 7) % 11) as f64 - 0.004) };
                let y = if id % 9 == 0 { "nan".to_string() } else { format!("{}", (id as f64).sin()) };
                s.push_str(&format!("{},g{},{},{},{},{}\n", step, g, id, r, 1 + id % 5, y));
                id += 1;
            }
        }
        table(&s)
    }

    fn book_rows_prepare(t: &Table, book_rows: bool) -> Prepared {
        let mut spec = trading_spec(true, true, t);
        spec.trading.as_mut().unwrap().book_rows = book_rows;
        let vars = vec!["x".to_string()];
        let prep = PrepSpec { fill: FillMethod::Drop, ..PrepSpec::default() };
        prepare_full_targets_weighted_with_indices(t, &vars, &["y"], None, &spec, &mut Mt::new(3), &prep).unwrap()
    }

    #[test]
    fn book_rows_are_the_finite_returns_and_fit_rows_the_finite_labels() {
        let t = book_rows_fixture();
        let plain = book_rows_prepare(&t, false);
        assert!(plain.book.is_none());
        let p = book_rows_prepare(&t, true);
        let book = p.book.as_ref().expect("fit-less rows with a finite return exist");
        let id_of = |sample: &Sample, k: usize| (sample.x[k][0] * p.stds[0] + p.means[0]).round() as usize;
        let slice = p.trading.as_ref().unwrap().train.as_ref().unwrap();
        assert_eq!(slice.ret.len(), book.train.len());
        assert_eq!(slice.rows.time.len(), book.train.len());
        let mut book_ids = Vec::new();
        for k in 0..book.train.len() {
            let id = id_of(&book.train, k);
            assert!(slice.ret[k].is_finite(), "book row {id} has a finite return");
            assert_ne!(id % 18, 0, "a row with neither label nor return is not a book row");
            assert_eq!(book.train.y[k].is_nan(), id % 9 == 0, "row {id}");
            book_ids.push(id);
        }
        let fit_ids: Vec<usize> = (0..p.train.len()).map(|k| id_of(&p.train, k)).collect();
        assert!(p.train.y.iter().all(|y| y.is_finite()));
        assert!(fit_ids.iter().all(|id| id % 9 != 0));
        let expected_fit: Vec<usize> = book_ids.iter().copied().filter(|id| id % 9 != 0).collect();
        assert_eq!(fit_ids, expected_fit, "the fit rows are the book rows with a label, in the same order");
        assert!(book_ids.len() > fit_ids.len());
        assert_eq!(p.report.train_rows, p.train.len());
        let plain_ids: Vec<usize> = (0..plain.train.len()).map(|k| (plain.train.x[k][0] * plain.stds[0] + plain.means[0]).round() as usize).collect();
        assert!(plain_ids.iter().all(|id| id % 9 != 0));
    }

    #[test]
    fn book_rows_leave_the_fit_samples_and_statistics_unchanged() {
        let t = book_rows_fixture();
        let plain = book_rows_prepare(&t, false);
        let p = book_rows_prepare(&t, true);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
        assert_eq!(bits(&plain.means), bits(&p.means));
        assert_eq!(bits(&plain.stds), bits(&p.stds));
        assert_eq!(bits(&plain.train.y), bits(&p.train.y));
        assert_eq!(plain.train.x.len(), p.train.x.len());
        for (a, b) in plain.train.x.iter().zip(&p.train.x) {
            assert_eq!(bits(a), bits(b));
        }
        assert_eq!(plain.train_indices, p.train_indices);
        assert_eq!(bits(&plain.test.y), bits(&p.test.y));
    }

    #[test]
    fn train_trading_slice_exists_only_when_requested_and_aligns() {
        let t = trading_fixture(true);
        let off = prepare_trading(&t, &trading_spec(false, false, &t));
        assert!(off.trading.unwrap().train.is_none());
        let p = prepare_trading(&t, &trading_spec(false, true, &t));
        let slice = p.trading.as_ref().unwrap().train.as_ref().unwrap();
        let n = p.train.y.len();
        assert_eq!(slice.ret.len(), n);
        assert_eq!(slice.rows.time.len(), n);
        assert_eq!(slice.rows.group.len(), n);
        let r = t.col(t.index_of("r").unwrap()).to_vec();
        let tt = t.col(t.index_of("t").unwrap()).to_vec();
        for (k, &row) in p.train_indices.iter().enumerate() {
            let id = (p.train.x[k][0] * p.stds[0] + p.means[0]).round() as usize;
            assert_eq!(id, row);
            assert_eq!(slice.ret[k], r[row].exp_m1());
            assert_eq!(slice.rows.time[k], tt[row]);
            assert_eq!(slice.rows.group[k], (row % 3) as u64);
        }
    }

    #[test]
    fn canonical_order_permutes_every_train_output_together() {
        let t = trading_fixture(true);
        let plain = prepare_trading(&t, &trading_spec(false, true, &t));
        assert!(!plain.trading.as_ref().unwrap().train.as_ref().unwrap().rows.is_canonical());
        let p = prepare_trading(&t, &trading_spec(true, true, &t));
        let slice = p.trading.as_ref().unwrap().train.as_ref().unwrap();
        assert!(slice.rows.is_canonical());
        assert_eq!(p.train_indices.len(), plain.train_indices.len());
        let mut a = p.train_indices.clone();
        let mut b = plain.train_indices.clone();
        a.sort();
        b.sort();
        assert_eq!(a, b);

        let col = |n: &str| t.col(t.index_of(n).unwrap()).to_vec();
        let (tt, s, r) = (col("t"), col("s"), col("r"));
        let idx = &p.train_indices;
        for (k, &row) in idx.iter().enumerate() {
            let id = (p.train.x[k][0] * p.stds[0] + p.means[0]).round() as usize;
            assert_eq!(id, row);
            assert_eq!(p.train.y[k], (row as f64).sin());
            assert_eq!(p.target_scale.as_ref().unwrap().train[k], s[row]);
            assert_eq!(p.keys.as_ref().unwrap().train[k], tt[row]);
            assert_eq!(slice.ret[k], r[row].exp_m1());
        }
        let gids = group_ids(&t, t.index_of("g").unwrap()).0;
        let mut order: Vec<usize> = (0..t.len()).collect();
        order.sort_by(|&a, &b| tt[a].partial_cmp(&tt[b]).unwrap().then(a.cmp(&b)));
        let prev = row_predecessors(t.len(), Some(&order), Some(&gids));
        assert_eq!(p.slope_pairs.train, adjacent_pairs(idx, &prev));
    }

    #[test]
    fn canonical_order_keeps_statistics_bit_identical() {
        let t = trading_fixture(true);
        let plain = prepare_trading(&t, &trading_spec(false, true, &t));
        let p = prepare_trading(&t, &trading_spec(true, true, &t));
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&p.means), bits(&plain.means));
        assert_eq!(bits(&p.stds), bits(&plain.stds));
    }

    #[test]
    fn canonical_order_is_a_no_op_on_a_symbol_major_store() {
        let t = trading_fixture(false);
        let group_split = |canonical| SplitSpec {
            mode: SplitMode::Group,
            test_frac: 0.2,
            ..trading_spec(canonical, true, &t)
        };
        let plain = prepare_trading(&t, &group_split(false));
        let p = prepare_trading(&t, &group_split(true));
        assert!(plain.train_indices.len() > 50);
        assert_eq!(p.train_indices, plain.train_indices);
        assert!(p.trading.unwrap().train.unwrap().rows.is_canonical());
    }

    #[test]
    fn check_finite_returns_names_the_count() {
        let slice = TradingSlice {
            rows: Default::default(),
            ret: vec![0.1, f64::NAN, f64::NAN, 0.2],
        };
        assert!(slice.check_finite_returns(&[1.0, f64::NAN, 1.0, 1.0]).unwrap_err().starts_with("1 "));
        assert!(slice.check_finite_returns(&[1.0, f64::NAN, f64::NAN, 1.0]).is_ok());
    }

    fn filter_over(src: &str, names: &[String]) -> Filter {
        Filter {
            tree: expr::parse(src, names).unwrap(),
            vars: names.to_vec(),
            expression: src.to_string(),
        }
    }

    /// The per-row copy of every `Filter::vars` column.
    fn full_row_holds(f: &Filter, t: &Table, r: usize) -> bool {
        let vals: Vec<f64> = f
            .vars
            .iter()
            .map(|v| t.value(r, t.index_of(v).unwrap()))
            .collect();
        expr::eval(&f.tree, &vals) > 0.0
    }

    #[test]
    fn row_filter_reads_only_the_named_columns() {
        let names: Vec<String> = (0..12).map(|j| format!("c{j}")).collect();
        let mut csv = names.join(",");
        csv.push_str(",y\n");
        for r in 0..1000usize {
            for j in 0..12usize {
                csv.push_str(&format!("{},", ((r * (j + 3) + j) % 11) as f64 - 4.0));
            }
            csv.push_str(&format!("{}\n", r as f64 * 0.5));
        }
        let t = table(&csv);
        let kept = (0..1000).filter(|&r| t.value(r, 3) <= 0.0).count();
        assert!(kept > 0 && kept < 1000);
        let spec = SplitSpec {
            exclude: Some(filter_over("c3 > 0", &names)),
            train_select: Some(filter_over("c0 < 5 and c7 > 1", &names)),
            test_select: Some(filter_over("c0 >= 5", &names)),
            ..Default::default()
        };
        FILTER_CELL_READS.with(|n| n.set(0));
        prepare_full_targets_weighted_with(
            &t,
            &names,
            &["y"],
            None,
            &spec,
            &mut Mt::new(1),
            &PrepSpec::default(),
        )
        .unwrap();
        let reads = FILTER_CELL_READS.with(|n| n.get());
        assert_eq!(reads, 1000 + kept * 2 + kept);
        assert!(reads < 12 * (1000 + 2 * kept) / 4);
    }

    #[test]
    fn row_filter_constant_and_repeated_inputs() {
        let t = table("a,b\n1,2\n3,4\n5,6\n");
        let names = vec!["a".to_string(), "b".to_string()];
        FILTER_CELL_READS.with(|n| n.set(0));
        let f = filter_over("1", &names);
        let mut rf = RowFilter::new(&f, &t).unwrap();
        assert!((0..3).all(|r| rf.holds(r)));
        assert_eq!(FILTER_CELL_READS.with(|n| n.get()), 0);
        let f = filter_over("a + a > 2 and a < 5", &names);
        let mut rf = RowFilter::new(&f, &t).unwrap();
        let got: Vec<bool> = (0..3).map(|r| rf.holds(r)).collect();
        assert_eq!(got, vec![false, true, false]);
        assert_eq!(FILTER_CELL_READS.with(|n| n.get()), 3);
        let missing = Filter {
            vars: vec!["a".to_string(), "nope".to_string()],
            ..filter_over("a > 0", &names)
        };
        assert!(RowFilter::new(&missing, &t).is_err());
    }

    #[test]
    fn row_filter_matches_the_full_row_evaluation() {
        // Unused-looking columns carry garbage; `sin` and `abs` collide with
        // function names; `label` is a text column.
        let mut csv = String::from("a,b,sin,abs,garbage,label,c\n");
        let cells = [
            "NaN", "inf", "-inf", "0", "1", "-2.5", "3", "1e300", "7", "-7", "0.5", "NA",
        ];
        for r in 0..200usize {
            let pick = |k: usize| cells[(r * k + k * k) % cells.len()];
            csv.push_str(&format!(
                "{},{},{},{},{},w{},{}\n",
                pick(3),
                pick(5),
                pick(7),
                pick(11),
                pick(13),
                r % 4,
                r as f64 - 90.0
            ));
        }
        let t = table(&csv);
        assert!(t.numeric[0] && t.numeric[1] && t.numeric[2] && t.numeric[3] && t.numeric[4]);
        assert!(!t.numeric[5]);
        let names: Vec<String> = ["a", "b", "sin", "abs", "garbage", "label", "c"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        // Two names beyond `Filter::vars` exercise the out-of-range input.
        let mut parse_names = names.clone();
        parse_names.push("x7".to_string());
        parse_names.push("x8".to_string());
        let atoms = [
            "a", "b", "sin", "abs", "c", "label", "x7", "x8", "0", "1", "2.5", "sin(a)",
            "abs(c)", "min(a, b)",
        ];
        let cmps = ["<", ">", "<=", ">=", "==", "!="];
        let mut rng = Mt::new(1074);
        let mut checked = 0usize;
        let mut rf_reads = 0usize;
        for _ in 0..300 {
            let mut parts = Vec::new();
            for _ in 0..(1 + rng.usize_below(3)) {
                let l = atoms[rng.usize_below(atoms.len())];
                let r = atoms[rng.usize_below(atoms.len())];
                let c = cmps[rng.usize_below(cmps.len())];
                let arith = ["+", "-", "*"][rng.usize_below(3)];
                let s = if rng.bool(0.5) {
                    format!("({l} {arith} {r}) {c} 1")
                } else {
                    format!("{l} {c} {r}")
                };
                parts.push(if rng.bool(0.3) { format!("not ({s})") } else { s });
            }
            let joined = parts.join(if rng.bool(0.5) { " and " } else { " or " });
            let Ok(tree) = expr::parse(&joined, &parse_names) else {
                continue;
            };
            let f = Filter {
                tree,
                vars: names.clone(),
                expression: joined.clone(),
            };
            let mut rf = RowFilter::new(&f, &t).unwrap();
            for r in 0..t.len() {
                assert_eq!(rf.holds(r), full_row_holds(&f, &t, r), "{joined} row {r}");
            }
            rf_reads += rf.inputs.len();
            checked += 1;
        }
        assert!(checked >= 200, "only {checked} expressions parsed");
        assert!(rf_reads > 0);
        // Zero-column, one-column and many-column expressions are all present.
        for src in ["1 > 0", "garbage > 0", "a < b and sin > abs or c > 0"] {
            let f = filter_over(src, &names);
            let mut rf = RowFilter::new(&f, &t).unwrap();
            for r in 0..t.len() {
                assert_eq!(rf.holds(r), full_row_holds(&f, &t, r), "{src} row {r}");
            }
        }
    }
}
