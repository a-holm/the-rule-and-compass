//! Expression trees: the search representation.
//!
//! The primitive set covers the usual building blocks of symbolic regression
//! (see ../SPEC.md section 4).

use crate::rng::Mt;

/// The expression parser, re-exported so callers can write [`crate::expr::parse`].
pub use crate::parse::{parse, parse_block, parse_blocks, parse_with, ParseError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Const,
    Input,
    Neg,
    Exp,
    Ln,
    Abs,
    Sqrt,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Tanh,
    Logistic,
    Step,
    Gauss,
    Square,
    Cube,
    Floor,
    Ceil,
    Round,
    Sign,
    Erf,
    Erfc,
    Asinh,
    Acosh,
    Atanh,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Mod,
    Min,
    Max,
    Atan2,
    If,
    // Comparisons (0/1), logical operators and feasibility constraints.
    Equal,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    And,
    Or,
    Xor,
    Not,
    Require,
    Between,
    Constrain,
    // Meta operators: they describe the *shape* of their argument, not a row.
    // Opt-in only, and their value is cached when the node is built.
    Complexity,
    Variables,
    Constants,
    Contains,
    ContainsOp,
    // Dataset aggregates: a reduction over one input column, computed once
    // from the training rows and cached when the node is built. Opt-in only.
    Agg(AggKind),
    // User-defined building blocks (issue #10). Appended after the aggregates so
    // the aggregate indices stay where issue #8 put them; the four slots keep
    // every earlier discriminant meaningful.
    Custom0,
    Custom1,
    Custom2,
    Custom3,
}

/// The dataset-wide reductions behind [`Op::Agg`] (issue #8).
///
/// Every variant except [`AggKind::Count`] takes one input column as its child;
/// `count` is zero-arity and returns the number of training rows. The value is
/// a property of the **training sample**, not of a row, so it is computed once
/// into an [`AggTable`] and cached in [`Node::val`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AggKind {
    Mean,
    Std,
    Median,
    Iqr,
    Sum,
    Min,
    Max,
    Count,
}

impl AggKind {
    /// Number of aggregate kinds; `Op::Agg` uses a dense index per kind.
    pub const COUNT: usize = 8;

    /// Every aggregate, in index order (the order of [`AggKind::index`]).
    pub const ALL: [AggKind; AggKind::COUNT] = [
        AggKind::Mean,
        AggKind::Std,
        AggKind::Median,
        AggKind::Iqr,
        AggKind::Sum,
        AggKind::Min,
        AggKind::Max,
        AggKind::Count,
    ];

    /// Canonical name used by `--ops`, the parser and `to_string`.
    ///
    /// `min` and `max` are already the binary primitives, so the column
    /// reductions are named `amin`/`amax`; the parser also accepts `min(x1)` /
    /// `max(x1)` with a single argument.
    pub fn name(self) -> &'static str {
        match self {
            AggKind::Mean => "mean",
            AggKind::Std => "std",
            AggKind::Median => "median",
            AggKind::Iqr => "iqr",
            AggKind::Sum => "sum",
            AggKind::Min => "amin",
            AggKind::Max => "amax",
            AggKind::Count => "count",
        }
    }

    pub fn arity(self) -> usize {
        if self == AggKind::Count {
            0
        } else {
            1
        }
    }

    /// Dense index in `0..COUNT`, stable for the checkpoint format.
    pub fn index(self) -> usize {
        match self {
            AggKind::Mean => 0,
            AggKind::Std => 1,
            AggKind::Median => 2,
            AggKind::Iqr => 3,
            AggKind::Sum => 4,
            AggKind::Min => 5,
            AggKind::Max => 6,
            AggKind::Count => 7,
        }
    }

    /// Map an `--ops` / parser name to an aggregate kind.
    pub fn from_name(s: &str) -> Option<AggKind> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "mean" => AggKind::Mean,
            "std" | "stddev" => AggKind::Std,
            "median" => AggKind::Median,
            "iqr" => AggKind::Iqr,
            "sum" => AggKind::Sum,
            "amin" | "agg_min" | "min_over" => AggKind::Min,
            "amax" | "agg_max" | "max_over" => AggKind::Max,
            "count" => AggKind::Count,
            _ => return None,
        })
    }
}

impl Op {
    /// Dense index into a cost table (`complexity::ComplexityModel`). Replaces
    /// the enum discriminant, which stopped being usable when [`Op::Agg`]
    /// gained a payload. A new variant must bump [`Op::COUNT`] (a test guards
    /// it) and must be appended to the checkpoint table in that order.
    pub const AGG_BASE: usize = 54;
    /// First user-defined building block (`Custom0`); the four slots are
    /// contiguous (issue #10).
    pub const CUSTOM_BASE: usize = Self::AGG_BASE + AggKind::COUNT;
    pub const COUNT: usize = Self::CUSTOM_BASE + 4;

    /// Dense index in `0..COUNT`; `Op::Agg(kind)` occupies one index per kind.
    pub fn index(self) -> usize {
        use Op::*;
        match self {
            Const => 0,
            Input => 1,
            Neg => 2,
            Exp => 3,
            Ln => 4,
            Abs => 5,
            Sqrt => 6,
            Sin => 7,
            Cos => 8,
            Tan => 9,
            Sinh => 10,
            Cosh => 11,
            Tanh => 12,
            Logistic => 13,
            Step => 14,
            Gauss => 15,
            Square => 16,
            Cube => 17,
            Floor => 18,
            Ceil => 19,
            Round => 20,
            Sign => 21,
            Erf => 22,
            Erfc => 23,
            Asinh => 24,
            Acosh => 25,
            Atanh => 26,
            Add => 27,
            Sub => 28,
            Mul => 29,
            Div => 30,
            Pow => 31,
            Mod => 32,
            Min => 33,
            Max => 34,
            Atan2 => 35,
            If => 36,
            Equal => 37,
            Less => 38,
            LessOrEqual => 39,
            Greater => 40,
            GreaterOrEqual => 41,
            And => 42,
            Or => 43,
            Xor => 44,
            Not => 45,
            Require => 46,
            Between => 47,
            Constrain => 48,
            Complexity => 49,
            Variables => 50,
            Constants => 51,
            Contains => 52,
            ContainsOp => 53,
            Agg(kind) => Self::AGG_BASE + kind.index(),
            Custom0 => Self::CUSTOM_BASE,
            Custom1 => Self::CUSTOM_BASE + 1,
            Custom2 => Self::CUSTOM_BASE + 2,
            Custom3 => Self::CUSTOM_BASE + 3,
        }
    }

    /// Whether this is a dataset aggregate. Like a meta operator it returns a
    /// cached value that does not depend on the row, but its cache comes from
    /// the data ([`AggTable`]) rather than from the tree's shape.
    pub fn is_agg(self) -> bool {
        matches!(self, Op::Agg(_))
    }

    /// The `Op::Custom(slot)` spelling used throughout the code for a
    /// user-defined building block; the slot is one of `0..=3`.
    ///
    /// The **arity** of a custom operator comes from the thread-local block
    /// registry installed with [`set_blocks`], because it is a property of the
    /// user's definition, not of the variant. A custom operator with no
    /// installed block has arity `0` and evaluates to `NaN`.
    #[allow(non_snake_case)]
    pub const fn Custom(slot: usize) -> Op {
        match slot {
            0 => Op::Custom0,
            1 => Op::Custom1,
            2 => Op::Custom2,
            _ => Op::Custom3,
        }
    }

    /// The slot of a user-defined block, or `None` for a primitive.
    pub fn custom_slot(self) -> Option<usize> {
        match self {
            Op::Custom0 => Some(0),
            Op::Custom1 => Some(1),
            Op::Custom2 => Some(2),
            Op::Custom3 => Some(3),
            _ => None,
        }
    }

    pub fn is_custom(self) -> bool {
        self.custom_slot().is_some()
    }

    /// Whether this operator inspects its argument's structure instead of
    /// evaluating it per row. Meta nodes cache their result in [`Node::val`];
    /// see [`meta`].
    pub fn is_meta(self) -> bool {
        use Op::*;
        matches!(
            self,
            Complexity | Variables | Constants | Contains | ContainsOp
        )
    }

    pub fn arity(self) -> usize {
        use Op::*;
        match self {
            Const | Input => 0,
            Agg(kind) => kind.arity(),
            Custom0 | Custom1 | Custom2 | Custom3 => {
                block_for_slot(self.custom_slot().unwrap())
                    .map(|b| b.params.len())
                    .unwrap_or(0)
            }
            Neg | Exp | Ln | Abs | Sqrt | Sin | Cos | Tan | Sinh | Cosh | Tanh | Logistic | Step
            | Gauss | Square | Cube | Floor | Ceil | Round | Sign | Erf | Erfc | Asinh | Acosh
            | Atanh | Not | Require | Constrain | Complexity | Variables | Constants | Contains
            | ContainsOp => 1,
            Add | Sub | Mul | Div | Pow | Mod | Min | Max | Atan2 | Equal | Less | LessOrEqual
            | Greater | GreaterOrEqual | And | Or | Xor => 2,
            If | Between => 3,
        }
    }

    pub fn symbol(self) -> &'static str {
        use Op::*;
        match self {
            Agg(kind) => kind.name(),
            Const => "c",
            Input => "x",
            Neg => "-",
            Exp => "exp",
            Ln => "ln",
            Abs => "abs",
            Sqrt => "sqrt",
            Sin => "sin",
            Cos => "cos",
            Tan => "tan",
            Sinh => "sinh",
            Cosh => "cosh",
            Tanh => "tanh",
            Logistic => "logistic",
            Step => "step",
            Gauss => "gauss",
            Square => "square",
            Cube => "cube",
            Floor => "floor",
            Ceil => "ceil",
            Round => "round",
            Sign => "sign",
            Erf => "erf",
            Erfc => "erfc",
            Asinh => "asinh",
            Acosh => "acosh",
            Atanh => "atanh",
            Add => "+",
            Sub => "-",
            Mul => "*",
            Div => "/",
            Pow => "^",
            Mod => "mod",
            Min => "min",
            Max => "max",
            Atan2 => "atan2",
            If => "if",
            Equal => "==",
            Less => "<",
            LessOrEqual => "<=",
            Greater => ">",
            GreaterOrEqual => ">=",
            And => "and",
            Or => "or",
            Xor => "xor",
            Not => "not",
            Require => "require",
            Between => "between",
            Constrain => "constrain",
            Complexity => "complexity",
            Variables => "variables",
            Constants => "constants",
            Contains => "contains",
            ContainsOp => "contains_op",
            Custom0 => "custom0",
            Custom1 => "custom1",
            Custom2 => "custom2",
            Custom3 => "custom3",
        }
    }

    /// Default operator set for a search (all non-terminal primitives).
    ///
    /// The extended primitives (`Floor`…`Atanh`, `Mod`/`Min`/`Max`/`Atan2`),
    /// the conditional family (comparisons, `and`/`or`/`xor`/`not`, and the
    /// constraints `require`/`between`/`constrain`) and the meta operators
    /// (`Complexity`…`ContainsOp`) are not in the default set: they are opt-in
    /// through `--ops` so that broad searches are not diluted by them. Use
    /// [`Op::names`] for the full vocabulary.
    pub fn default_set() -> Vec<Op> {
        use Op::*;
        vec![
            Neg, Exp, Ln, Abs, Sqrt, Sin, Cos, Tan, Sinh, Cosh, Tanh, Logistic, Gauss, Square,
            Cube, Add, Sub, Mul, Div, Pow, If,
        ]
    }

    /// Canonical names accepted by [`Op::parse_list`], in a stable order. Used by
    /// the `schema` output so callers can discover the full primitive set.
    ///
    /// The four `custom0..custom3` slots are deliberately absent: they are
    /// enabled by `--function` and their arity comes from the supplied
    /// definition, so they are not part of the static vocabulary.
    pub fn names() -> &'static [&'static str] {
        &[
            "neg", "exp", "ln", "abs", "sqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh",
            "logistic", "step", "gauss", "square", "cube", "floor", "ceil", "round", "sign",
            "erf", "erfc", "asinh", "acosh", "atanh", "mod", "min", "max", "atan2", "add", "sub",
            "mul", "div", "pow", "if", "equal", "less", "less_or_equal", "greater",
            "greater_or_equal", "and", "or", "xor", "not", "require", "between", "constrain",
            "complexity", "variables", "constants", "contains", "contains_op", "mean", "std",
            "median", "iqr", "sum", "amin", "amax", "count",
        ]
    }

    pub fn parse_list(s: &str) -> Vec<Op> {
        let mut out = Vec::new();
        for tok in s.split(|c| c == ',' || c == ' ') {
            if let Some(op) = Op::from_name(tok) {
                out.push(op);
            }
        }
        if out.is_empty() {
            Op::default_set()
        } else {
            out
        }
    }

    /// Strict variant of [`Op::parse_list`] for command-line parsing: every
    /// non-empty token must name an operator, otherwise the whole list is
    /// rejected. An empty list still means the default set.
    pub fn parse_list_checked(s: &str) -> Result<Vec<Op>, String> {
        let mut out = Vec::new();
        for tok in s.split(|c| c == ',' || c == ' ') {
            if tok.is_empty() {
                continue;
            }
            match Op::from_name(tok) {
                Some(op) => out.push(op),
                None => return Err(format!("unknown operator '{tok}'")),
            }
        }
        if out.is_empty() {
            Ok(Op::default_set())
        } else {
            Ok(out)
        }
    }

    /// Map a primitive name (canonical name or an accepted alias) to an [`Op`].
    ///
    /// The inverse of [`Op::symbol`] for the alphabetic primitives, plus the
    /// short aliases (`log`, `sig`, `-`, `+`, …) that `--ops` has always taken.
    /// Used by [`Op::parse_list`] and by the expression parser, so the two
    /// never disagree about what a name means.
    pub fn from_name(s: &str) -> Option<Op> {
        use Op::*;
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "neg" | "-" => Neg,
            "exp" => Exp,
            "ln" | "log" => Ln,
            "abs" => Abs,
            "sqrt" => Sqrt,
            "sin" => Sin,
            "cos" => Cos,
            "tan" => Tan,
            "sinh" => Sinh,
            "cosh" => Cosh,
            "tanh" => Tanh,
            "logistic" | "sig" => Logistic,
            "step" => Step,
            "gauss" => Gauss,
            "square" => Square,
            "cube" => Cube,
            "floor" => Floor,
            "ceil" => Ceil,
            "round" => Round,
            "sign" => Sign,
            "erf" => Erf,
            "erfc" => Erfc,
            "asinh" => Asinh,
            "acosh" => Acosh,
            "atanh" => Atanh,
            "add" | "+" => Add,
            "sub" => Sub,
            "mul" | "*" => Mul,
            "div" | "/" => Div,
            "pow" | "^" => Pow,
            "mod" => Mod,
            "min" => Min,
            "max" => Max,
            "atan2" => Atan2,
            "if" => If,
            "equal" | "eq" | "==" => Equal,
            "less" | "lt" | "<" => Less,
            "less_or_equal" | "le" | "<=" => LessOrEqual,
            "greater" | "gt" | ">" => Greater,
            "greater_or_equal" | "ge" | ">=" => GreaterOrEqual,
            "and" | "&&" => And,
            "or" | "||" => Or,
            "xor" => Xor,
            "not" | "!" => Not,
            "require" => Require,
            "between" => Between,
            "constrain" => Constrain,
            "complexity" => Complexity,
            "variables" => Variables,
            "constants" => Constants,
            "contains" => Contains,
            "contains_op" => ContainsOp,
            "custom0" => Custom0,
            "custom1" => Custom1,
            "custom2" => Custom2,
            "custom3" => Custom3,
            _ => {
                return AggKind::from_name(s).map(Op::Agg);
            }
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub op: Op,
    /// `Const` -> value; `Input` -> variable index; a meta operator -> its
    /// cached structural value; an aggregate -> its cached dataset value
    /// (`NaN` until [`bind_aggregates`] or the sampler resolves it). Build meta
    /// nodes through [`meta`] or [`node`], and aggregate nodes through
    /// [`aggregate`], never from a literal.
    pub val: f64,
    pub kids: Vec<Node>,
    /// For `Op::Custom(slot)` only: the user's definition. Every use of the
    /// block carries its own copy so a candidate can hold fitted constants
    /// without mutating a process-wide table; the fitter keeps the copies of
    /// one slot in step (see `docs/building-blocks.md`).
    pub block: Option<Box<Block>>,
}

/// A user-defined building block (`--function`).
///
/// `params` are the names used inside `body`; the body refers to them through
/// [`Op::Input`] with the parameter's index, exactly like a compiled function.
/// A use of the block is an [`Op::Custom`] node whose children are the argument
/// expressions; [`eval`] substitutes their values for the parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// The name the user wrote (or `customN` when the definition had no name).
    pub name: String,
    /// Parameter names, in order of first appearance for `name=expr`.
    pub params: Vec<String>,
    /// Body in parameter space (`Input(i)` is `params[i]`).
    pub body: Node,
}

impl Block {
    /// The canonical slot name, used when a definition omits a parameter list.
    pub fn slot_name(slot: usize) -> String {
        format!("custom{slot}")
    }
}

thread_local! {
    /// The blocks visible to the current thread. Search islands inherit a copy
    /// explicitly (they are new threads); the CLI installs the command-line
    /// definitions before the run. Empty means "no `--function`", which keeps
    /// every historical code path unchanged.
    static BLOCKS: std::cell::RefCell<Vec<Block>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Install the process's user-defined blocks on the current thread.
pub fn set_blocks(blocks: Vec<Block>) {
    BLOCKS.with(|cell| *cell.borrow_mut() = blocks);
}

/// A copy of the blocks visible on the current thread.
pub fn current_blocks() -> Vec<Block> {
    BLOCKS.with(|cell| cell.borrow().clone())
}

fn block_for_slot(slot: usize) -> Option<Block> {
    BLOCKS.with(|cell| cell.borrow().get(slot).cloned())
}

/// Arity of the custom operator in `slot` under the current thread's blocks.
pub fn block_arity(slot: usize) -> usize {
    block_for_slot(slot).map(|b| b.params.len()).unwrap_or(0)
}

fn block_arity_of(op: Op) -> usize {
    op.arity()
}

pub fn constant(v: f64) -> Node {
    Node {
        op: Op::Const,
        val: v,
        kids: Vec::new(),
        block: None,
    }
}

pub fn input(i: usize) -> Node {
    Node {
        op: Op::Input,
        val: i as f64,
        kids: Vec::new(),
        block: None,
    }
}

/// Build an operator node. For a meta operator the structural value is
/// computed immediately and stored in `val`, so every constructor path (the
/// parser, `random_tree`, mutation and crossover) produces a consistent node.
/// An aggregate starts **unresolved** (`val = NaN`): its value is data, so the
/// sampler or [`bind_aggregates`] must supply it.
///
/// An [`Op::Custom`] node automatically carries a copy of the current thread's
/// block definition, which is what makes a generated call evaluable.
pub fn node(op: Op, kids: Vec<Node>) -> Node {
    let val = if op.is_meta() {
        debug_assert_eq!(kids.len(), 1, "meta operators are unary");
        meta_value(op, &kids[0])
    } else if op.is_agg() {
        f64::NAN
    } else {
        0.0
    };
    let block = op
        .custom_slot()
        .and_then(block_for_slot)
        .map(Box::new);
    Node {
        op,
        val,
        kids,
        block,
    }
}

/// Build a custom call with an explicit definition, for the parser while it
/// validates a new `--function` (the new block is not yet on the thread).
pub fn custom_node(op: Op, kids: Vec<Node>, block: Block) -> Node {
    debug_assert!(op.is_custom(), "{op:?} is not a custom operator");
    Node {
        op,
        val: 0.0,
        kids,
        block: Some(Box::new(block)),
    }
}

/// Build an aggregate node with its cached value.
///
/// `kind.arity() == 1` requires `column`; `count` takes none. Passing `None`
/// for a columned aggregate (or a column for `count`) is a programming error
/// and produces the correct shape with an unresolved value.
pub fn aggregate(kind: AggKind, column: Option<usize>, value: f64) -> Node {
    let kids = match (kind.arity(), column) {
        (1, Some(i)) => vec![input(i)],
        _ => Vec::new(),
    };
    Node {
        op: Op::Agg(kind),
        val: value,
        kids,
        block: None,
    }
}

/// The per-column aggregate values a search computed from its **training**
/// sample, once, before the first generation (issue #8).
///
/// `values[column][kind.index()]` is the cached statistic; `count` is
/// `rows`. Missing/non-finite cells are ignored by every aggregate except
/// `count`; a column with no finite value at all yields `NaN`, which makes the
/// candidate infeasible through the ordinary domain guard.
#[derive(Clone, Debug, PartialEq)]
pub struct AggTable {
    values: Vec<[f64; AggKind::COUNT]>,
    rows: usize,
}

impl AggTable {
    /// Build the table from rows in the sample's own space. This is the only
    /// place an aggregate is ever computed; nothing downstream recomputes it
    /// per row or per test row.
    pub fn from_rows(rows: &[Vec<f64>]) -> Self {
        let nrows = rows.len();
        let nvars = rows.iter().map(|r| r.len()).max().unwrap_or(0);
        let mut values = Vec::with_capacity(nvars);
        for col in 0..nvars {
            let mut finite: Vec<f64> = rows
                .iter()
                .filter_map(|r| r.get(col).copied())
                .filter(|v| v.is_finite())
                .collect();
            let mut out = [f64::NAN; AggKind::COUNT];
            if !finite.is_empty() {
                let n = finite.len() as f64;
                let sum: f64 = finite.iter().sum();
                let mean = sum / n;
                let var = finite.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
                out[AggKind::Mean.index()] = mean;
                out[AggKind::Std.index()] = var.sqrt();
                out[AggKind::Sum.index()] = sum;
                finite.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                out[AggKind::Min.index()] = finite[0];
                out[AggKind::Max.index()] = finite[finite.len() - 1];
                out[AggKind::Median.index()] = quantile(&finite, 0.5);
                out[AggKind::Iqr.index()] =
                    quantile(&finite, 0.75) - quantile(&finite, 0.25);
            }
            values.push(out);
        }
        AggTable { values, rows: nrows }
    }

    /// Build the table from a [`crate::data::Sample`]'s input columns. Only the
    /// rows in `sample` contribute; test data never does.
    pub fn from_sample(sample: &crate::data::Sample) -> Self {
        Self::from_rows(&sample.x)
    }

    /// Cached value of `kind` on `column`; `NaN` when the column is unknown or
    /// has no finite value. `count` is always the number of rows.
    pub fn get(&self, kind: AggKind, column: usize) -> f64 {
        if kind == AggKind::Count {
            return self.rows as f64;
        }
        self.values
            .get(column)
            .map(|v| v[kind.index()])
            .unwrap_or(f64::NAN)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn nvars(&self) -> usize {
        self.values.len()
    }
}

/// Linear-interpolated quantile (`p` in `[0, 1]`) of a sorted slice, the same
/// convention as the data-preparation code. Empty slices return `NaN`.
fn quantile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * (n as f64 - 1.0);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let f = pos - lo as f64;
        sorted[lo] * (1.0 - f) + sorted[hi] * f
    }
}

/// Resolve every aggregate in `tree` against `table`, bottom-up.
///
/// The parser cannot know the data, so it leaves each aggregate with `val =
/// NaN`; this is the step that turns `mean(x1)` into a number. An aggregate
/// whose child is not a bare input column, or a column outside the table, is an
/// error: the value must never be invented.
pub fn bind_aggregates(tree: &mut Node, table: &AggTable) -> Result<(), String> {
    for k in &mut tree.kids {
        bind_aggregates(k, table)?;
    }
    if let Op::Agg(kind) = tree.op {
        if kind.arity() == 0 {
            tree.val = table.get(kind, 0);
            return Ok(());
        }
        let child = tree
            .kids
            .first()
            .ok_or_else(|| format!("{}() is missing its input column", kind.name()))?;
        if child.op != Op::Input {
            return Err(format!(
                "{}() takes a single input column (for example {}(x1)), not an expression",
                kind.name(),
                kind.name()
            ));
        }
        let column = child.val as usize;
        if column >= table.nvars() {
            return Err(format!(
                "{}() refers to column x{}, but the data has {} input column(s)",
                kind.name(),
                column,
                table.nvars()
            ));
        }
        tree.val = table.get(kind, column);
    }
    Ok(())
}

/// Recompute every aggregate's cached value after a structural edit. With no
/// table the cache is left alone (an unbound tree keeps its `NaN`).
///
/// A structural edit can also replace the column child itself. An aggregate
/// must reduce a real column, so a malformed child is repaired to the first
/// input column (the only well-formed child) rather than left behind.
fn refresh_aggregates(n: &mut Node, table: Option<&AggTable>) {
    for k in &mut n.kids {
        refresh_aggregates(k, table);
    }
    if let (Some(table), Op::Agg(kind)) = (table, n.op) {
        if kind.arity() == 0 {
            n.val = table.get(kind, 0);
            return;
        }
        let column = n
            .kids
            .first()
            .filter(|c| c.op == Op::Input)
            .map(|c| c.val as usize)
            .filter(|&c| c < table.nvars());
        match column {
            Some(c) => n.val = table.get(kind, c),
            None => {
                if table.nvars() > 0 {
                    n.kids = vec![input(0)];
                    n.val = table.get(kind, 0);
                } else {
                    n.val = f64::NAN;
                }
            }
        }
    }
}

/// Build a meta operator node from `kind` and its one child.
///
/// The returned node caches the structural value in [`Node::val`];
/// [`eval`] returns that cache without walking the child. The result depends
/// only on the child's shape (and, for `variables`, its input indices), never
/// on a data row.
pub fn meta(kind: Op, child: Node) -> Node {
    debug_assert!(kind.is_meta(), "{kind:?} is not a meta operator");
    node(kind, vec![child])
}

/// The cached structural value of `kind` applied to `child`.
///
/// | operator | value |
/// |---|---|
/// | `complexity(e)` | node count of `e` |
/// | `variables(e)` | number of distinct input variables in `e` |
/// | `constants(e)` | number of constant leaves in `e` |
/// | `contains(e)` | `1` if `e` contains an input variable, else `0` |
/// | `contains_op(e)` | `1` if `e` contains an operator node, else `0` |
fn meta_value(kind: Op, child: &Node) -> f64 {
    use Op::*;
    match kind {
        Complexity => complexity(child) as f64,
        Variables => distinct_variables(child) as f64,
        Constants => count_constants(child) as f64,
        Contains => {
            if has_input(child) {
                1.0
            } else {
                0.0
            }
        }
        ContainsOp => {
            if has_operator(child) {
                1.0
            } else {
                0.0
            }
        }
        _ => 0.0,
    }
}

/// Number of distinct input indices appearing in `n`.
fn distinct_variables(n: &Node) -> usize {
    fn collect(n: &Node, out: &mut Vec<usize>) {
        if n.op == Op::Input {
            out.push(n.val as usize);
        }
        for k in &n.kids {
            collect(k, out);
        }
    }
    let mut out = Vec::new();
    collect(n, &mut out);
    out.sort_unstable();
    out.dedup();
    out.len()
}

fn has_input(n: &Node) -> bool {
    n.op == Op::Input || n.kids.iter().any(has_input)
}

/// Whether the tree contains any operator node. A bare leaf (`Const` or
/// `Input`) has none; any other root is an operator.
fn has_operator(n: &Node) -> bool {
    n.op != Op::Const && n.op != Op::Input
}

/// Recompute the cached value of every meta node bottom-up. Used after a
/// structural edit (mutation, crossover) that may have changed a meta
/// argument's shape.
fn refresh_meta(n: &mut Node) {
    for k in &mut n.kids {
        refresh_meta(k);
    }
    if n.op.is_meta() {
        debug_assert_eq!(n.kids.len(), 1, "meta operators are unary");
        n.val = meta_value(n.op, &n.kids[0]);
    }
}

/// Taylor/continued-fraction accuracy target and the smallest representable
/// positive number for the continued fraction (nothing here is a hard domain
/// bound: the function is finite for every finite input).
const ERF_EPS: f64 = 1e-15;
const ERF_FPMIN: f64 = 1e-300;

/// Regularised lower incomplete gamma `P(1/2, x)` for `x >= 0`, which is
/// `erf(sqrt(x))`. Series for the small branch, continued fraction for the
/// large one (both converge to machine precision).
fn gammp_half(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return 1.0;
    }
    if x < 1.5 {
        let a = 0.5;
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..300 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * ERF_EPS {
                break;
            }
        }
        (sum * (-x + a * x.ln() - 0.5 * std::f64::consts::PI.ln()).exp()).clamp(0.0, 1.0)
    } else {
        (1.0 - gcf_half(x)).clamp(0.0, 1.0)
    }
}

/// Regularised upper incomplete gamma `Q(1/2, x) = 1 - P(1/2, x) = erfc(sqrt(x))`,
/// computed directly on the large branch so `erfc` never suffers cancellation.
fn gammq_half(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if !x.is_finite() {
        return 0.0;
    }
    if x < 1.5 {
        (1.0 - gammp_half(x)).clamp(0.0, 1.0)
    } else {
        gcf_half(x).clamp(0.0, 1.0)
    }
}

fn gcf_half(x: f64) -> f64 {
    let a = 0.5;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / ERF_FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..300 {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < ERF_FPMIN {
            d = ERF_FPMIN;
        }
        c = b + an / c;
        if c.abs() < ERF_FPMIN {
            c = ERF_FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < ERF_EPS {
            break;
        }
    }
    (-x + a * x.ln() - 0.5 * std::f64::consts::PI.ln()).exp() * h
}

/// The error function `erf(x) = 2/sqrt(pi) * integral_0^x e^{-t^2} dt`, finite
/// for every input; `erf(NaN) = NaN`, `erf(±inf) = ±1`.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let p = gammp_half(x * x);
    if x < 0.0 {
        -p
    } else {
        p
    }
}

/// The complementary error function `erfc(x) = 1 - erf(x)`, evaluated directly
/// on its tail so large `x` does not cancel; finite for every input.
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let q = gammq_half(x * x);
    if x < 0.0 {
        2.0 - q
    } else {
        q
    }
}

/// Comparison helper for the `equal`…`greater_or_equal` primitives: `1.0` when
/// `f(a, b)` holds, `0.0` otherwise, and `NaN` when either operand is `NaN`
/// (which the search treats as a hard failure).
fn cmp(a: f64, b: f64, f: impl Fn(f64, f64) -> bool) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if f(a, b) {
        1.0
    } else {
        0.0
    }
}

/// `ln` as both f64 evaluators define it (docs/operator-semantics.md): NaN for
/// every argument that is not strictly positive, `-0.0` and `0.0` included.
#[inline(always)]
pub(crate) fn ln(a: f64) -> f64 {
    if a > 0.0 {
        a.ln()
    } else {
        f64::NAN
    }
}

/// `pow` as both f64 evaluators define it (docs/operator-semantics.md): NaN for a
/// negative base with an exponent further than `1e-9` from an integer,
/// otherwise `powf` (so `pow(x, 0)` and `pow(1, y)` are 1 even for NaN).
#[inline(always)]
pub(crate) fn pow(a: f64, b: f64) -> f64 {
    if a < 0.0 && (b - b.round()).abs() > 1e-9 {
        f64::NAN
    } else {
        a.powf(b)
    }
}

/// Evaluate a tree against one input row.
pub fn eval(n: &Node, x: &[f64]) -> f64 {
    use Op::*;
    match n.op {
        Const => n.val,
        // A block call: evaluate the arguments, then evaluate the body with
        // `Input(i)` bound to argument `i`. The body is parameter space, so no
        // row is involved beyond the arguments' own inputs.
        Custom0 | Custom1 | Custom2 | Custom3 => {
            let Some(block) = &n.block else {
                return f64::NAN;
            };
            let args: Vec<f64> = n.kids.iter().map(|k| eval(k, x)).collect();
            eval(&block.body, &args)
        }
        Input => {
            let i = n.val as usize;
            if i < x.len() {
                x[i]
            } else {
                f64::NAN
            }
        }
        // Meta operators describe the tree, not the row: return the value
        // cached when the node was built. Never walk the child here; `eval` is
        // the innermost loop of the engine.
        Complexity | Variables | Constants | Contains | ContainsOp => {
            debug_assert_eq!(n.kids.len(), 1, "meta operators are unary");
            debug_assert!(
                n.val.is_finite(),
                "meta operator {op:?} has a non-finite cached value",
                op = n.op
            );
            n.val
        }
        // An aggregate is a dataset fact: return the value cached when the node
        // was built. Never walk the column child here, and never look at the
        // row. `NaN` means the statistic is undefined (e.g. an empty column),
        // which the metric turns into infeasible.
        Agg(_) => n.val,
        Neg => -eval(&n.kids[0], x),
        Exp => {
            let a = eval(&n.kids[0], x);
            if a > 700.0 {
                f64::INFINITY
            } else {
                a.exp()
            }
        }
        Ln => ln(eval(&n.kids[0], x)),
        Abs => eval(&n.kids[0], x).abs(),
        Sqrt => {
            let a = eval(&n.kids[0], x);
            if a >= 0.0 {
                a.sqrt()
            } else {
                f64::NAN
            }
        }
        Sin => eval(&n.kids[0], x).sin(),
        Cos => eval(&n.kids[0], x).cos(),
        Tan => {
            let t = eval(&n.kids[0], x).tan();
            if t.is_finite() {
                t
            } else {
                f64::NAN
            }
        }
        Sinh => eval(&n.kids[0], x).sinh(),
        Cosh => eval(&n.kids[0], x).cosh(),
        Tanh => eval(&n.kids[0], x).tanh(),
        Logistic => {
            let a = eval(&n.kids[0], x);
            1.0 / (1.0 + (-a).exp())
        }
        Step => {
            let a = eval(&n.kids[0], x);
            if a > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        Gauss => {
            let a = eval(&n.kids[0], x);
            (-a * a).exp()
        }
        Square => {
            let a = eval(&n.kids[0], x);
            a * a
        }
        Cube => {
            let a = eval(&n.kids[0], x);
            a * a * a
        }
        Floor => eval(&n.kids[0], x).floor(),
        Ceil => eval(&n.kids[0], x).ceil(),
        Round => eval(&n.kids[0], x).round(),
        Sign => {
            let a = eval(&n.kids[0], x);
            if a > 0.0 {
                1.0
            } else if a < 0.0 {
                -1.0
            } else if a == 0.0 {
                0.0
            } else {
                f64::NAN
            }
        }
        Erf => erf(eval(&n.kids[0], x)),
        Erfc => erfc(eval(&n.kids[0], x)),
        Asinh => eval(&n.kids[0], x).asinh(),
        Acosh => {
            let a = eval(&n.kids[0], x);
            if a >= 1.0 {
                a.acosh()
            } else {
                f64::NAN
            }
        }
        Atanh => {
            let a = eval(&n.kids[0], x);
            if a.abs() < 1.0 {
                a.atanh()
            } else {
                f64::NAN
            }
        }
        Add => eval(&n.kids[0], x) + eval(&n.kids[1], x),
        Sub => eval(&n.kids[0], x) - eval(&n.kids[1], x),
        Mul => eval(&n.kids[0], x) * eval(&n.kids[1], x),
        Div => {
            let b = eval(&n.kids[1], x);
            if b.abs() < 1e-12 {
                f64::NAN
            } else {
                eval(&n.kids[0], x) / b
            }
        }
        Pow => {
            let a = eval(&n.kids[0], x);
            pow(a, eval(&n.kids[1], x))
        }
        Mod => {
            let a = eval(&n.kids[0], x);
            let b = eval(&n.kids[1], x);
            if !a.is_finite() || !b.is_finite() || b.abs() < 1e-12 {
                f64::NAN
            } else {
                a - b * (a / b).floor()
            }
        }
        Min => {
            let a = eval(&n.kids[0], x);
            let b = eval(&n.kids[1], x);
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.min(b)
            }
        }
        Max => {
            let a = eval(&n.kids[0], x);
            let b = eval(&n.kids[1], x);
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.max(b)
            }
        }
        Atan2 => {
            let y = eval(&n.kids[0], x);
            let xx = eval(&n.kids[1], x);
            if y.is_nan() || xx.is_nan() {
                f64::NAN
            } else {
                y.atan2(xx)
            }
        }
        If => {
            let c = eval(&n.kids[0], x);
            if c > 0.0 {
                eval(&n.kids[1], x)
            } else {
                eval(&n.kids[2], x)
            }
        }
        // Comparisons: 1/0, `NaN` if an operand is `NaN`.
        Equal => cmp(eval(&n.kids[0], x), eval(&n.kids[1], x), |a, b| a == b),
        Less => cmp(eval(&n.kids[0], x), eval(&n.kids[1], x), |a, b| a < b),
        LessOrEqual => cmp(eval(&n.kids[0], x), eval(&n.kids[1], x), |a, b| a <= b),
        Greater => cmp(eval(&n.kids[0], x), eval(&n.kids[1], x), |a, b| a > b),
        GreaterOrEqual => cmp(eval(&n.kids[0], x), eval(&n.kids[1], x), |a, b| a >= b),
        // Logical: a value is true when it is strictly positive (`0` is false,
        // `NaN` propagates). `and`/`or`/`xor` return `1.0`/`0.0`.
        And => {
            let (a, b) = (eval(&n.kids[0], x), eval(&n.kids[1], x));
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if a > 0.0 && b > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        Or => {
            let (a, b) = (eval(&n.kids[0], x), eval(&n.kids[1], x));
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if a > 0.0 || b > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        Xor => {
            let (a, b) = (eval(&n.kids[0], x), eval(&n.kids[1], x));
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if (a > 0.0) != (b > 0.0) {
                1.0
            } else {
                0.0
            }
        }
        Not => {
            let a = eval(&n.kids[0], x);
            if a.is_nan() {
                f64::NAN
            } else if a > 0.0 {
                0.0
            } else {
                1.0
            }
        }
        // Constraints: return their argument when the condition holds, and a
        // non-finite value (a hard failure for the whole candidate) when it is
        // violated. See the module docs / SPEC.md 4.1 for the exact contract.
        Require | Constrain => {
            let a = eval(&n.kids[0], x);
            if a > 0.0 {
                a
            } else {
                f64::NAN
            }
        }
        Between => {
            let (v, lo, hi) = (
                eval(&n.kids[0], x),
                eval(&n.kids[1], x),
                eval(&n.kids[2], x),
            );
            if lo <= v && v <= hi {
                v
            } else {
                f64::NAN
            }
        }
    }
}

/// Complexity = node count. This is the default of
/// [`crate::complexity::ComplexityModel`], which supports per-operator costs
/// and variable/constant/depth weights; it stays the canonical structural
/// measure for tree traversal (`nth`, `mutate`, `crossover`).
pub fn complexity(n: &Node) -> usize {
    1 + n.kids.iter().map(complexity).sum::<usize>()
}

/// Number of constant nodes: the free parameters the fitter tunes. Used by the
/// information criteria in [`crate::diagnostics`].
///
/// A meta operator is never counted itself. Constant leaves *inside* its
/// argument are real leaves and stay counted, but the zero gradient through a
/// meta node means the fitter cannot identify them from the model output.
/// An aggregate has no constant leaf at all: it is a dataset fact, not a fitted
/// parameter, so it never contributes to `k`.
///
/// Constants inside a block body are **shared** by every use of that block, so
/// they are counted once per distinct slot no matter how many calls appear.
pub fn count_constants(n: &Node) -> usize {
    let mut seen = [false; 4];
    count_constants_seen(n, &mut seen)
}

fn count_constants_seen(n: &Node, seen: &mut [bool; 4]) -> usize {
    let mut total = usize::from(n.op == Op::Const);
    total += n
        .kids
        .iter()
        .map(|k| count_constants_seen(k, seen))
        .sum::<usize>();
    if let Some(slot) = n.op.custom_slot() {
        if !seen[slot] {
            seen[slot] = true;
            if let Some(block) = &n.block {
                total += count_constants_seen(&block.body, seen);
            }
        }
    }
    total
}

pub fn nth<'a>(n: &'a Node, i: usize) -> Option<&'a Node> {
    if i == 0 {
        return Some(n);
    }
    let mut idx = i - 1;
    for k in &n.kids {
        let c = complexity(k);
        if idx < c {
            return nth(k, idx);
        }
        idx -= c;
    }
    None
}

pub fn nth_mut<'a>(n: &'a mut Node, i: usize) -> Option<&'a mut Node> {
    if i == 0 {
        return Some(n);
    }
    let mut idx = i - 1;
    for k in n.kids.iter_mut() {
        let c = complexity(k);
        if idx < c {
            return nth_mut(k, idx);
        }
        idx -= c;
    }
    None
}

fn round_sig(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v * 1000.0).round() / 1000.0
}

fn random_terminal(rng: &mut Mt, nvars: usize) -> Node {
    if nvars > 0 && rng.bool(0.65) {
        input(rng.usize_below(nvars))
    } else {
        constant(round_sig(rng.range(-2.0, 2.0)))
    }
}

pub fn random_tree(rng: &mut Mt, nvars: usize, ops: &[Op], depth: usize) -> Node {
    random_tree_with(rng, nvars, ops, depth, None)
}

/// [`random_tree`] with the training-sample aggregate table.
///
/// When the sampler emits [`Op::Agg`] it reads the precomputed statistic from
/// `aggs` (one lookup, no pass over the rows). With no table the node is built
/// unresolved (`NaN`), which the metric treats as infeasible.
pub fn random_tree_with(
    rng: &mut Mt,
    nvars: usize,
    ops: &[Op],
    depth: usize,
    aggs: Option<&AggTable>,
) -> Node {
    if depth == 0 || rng.bool(0.15) {
        return random_terminal(rng, nvars);
    }
    let op = *rng.pick(ops);
    if let Op::Agg(kind) = op {
        return random_aggregate(rng, nvars, kind, aggs);
    }
    let k = op.arity();
    let kids = (0..k)
        .map(|_| random_tree_with(rng, nvars, ops, depth - 1, aggs))
        .collect();
    node(op, kids)
}

/// A column aggregate with its value read from `aggs`; `count()` needs none.
/// With no input column there is nothing to reduce, so the sampler falls back
/// to a constant rather than emitting a malformed node.
fn random_aggregate(
    rng: &mut Mt,
    nvars: usize,
    kind: AggKind,
    aggs: Option<&AggTable>,
) -> Node {
    if kind.arity() == 0 {
        return aggregate(
            kind,
            None,
            aggs.map(|t| t.get(kind, 0)).unwrap_or(f64::NAN),
        );
    }
    if nvars == 0 {
        return constant(0.0);
    }
    let column = rng.usize_below(nvars);
    aggregate(
        kind,
        Some(column),
        aggs.map(|t| t.get(kind, column)).unwrap_or(f64::NAN),
    )
}

fn perturb(rng: &mut Mt, v: f64) -> f64 {
    match rng.usize_below(4) {
        0 => round_sig(v * rng.range(0.3, 1.8).max(0.05)),
        1 => round_sig(v + rng.range(-1.0, 1.0)),
        2 => round_sig(rng.range(-2.0, 2.0)),
        _ => round_sig(v + rng.range(-0.2, 0.2)),
    }
}

/// A perturbed constant that is guaranteed to change its bits.
fn perturb_changed(rng: &mut Mt, v: f64) -> f64 {
    for _ in 0..4 {
        let w = perturb(rng, v);
        if w.to_bits() != v.to_bits() {
            return w;
        }
    }
    // Four draws can all round back to `v`; take a fresh value instead.
    let w = round_sig(rng.range(-2.0, 2.0));
    if w.to_bits() != v.to_bits() {
        w
    } else {
        round_sig(w + 1.0)
    }
}

/// One structural edit of the node-path mutation (#471).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditKind {
    Point,
    Terminal,
    Subtree,
    Insert,
    Delete,
    Swap,
    Rotate,
}

/// The number of edit kinds; the length of a [`MixWeights`] array.
pub const EDIT_KINDS: usize = 7;

/// Edit weights in [`EditKind::ALL`] order.
pub type MixWeights = [f64; EDIT_KINDS];

/// The historical draw: point 25 %, terminal 35 %, subtree 40 %.
pub const CLASSIC_MIX: MixWeights = [0.25, 0.35, 0.40, 0.0, 0.0, 0.0, 0.0];

/// `--mutation-mix extended`.
pub const EXTENDED_MIX: MixWeights = [0.20, 0.30, 0.20, 0.10, 0.10, 0.05, 0.05];

impl EditKind {
    pub const ALL: [EditKind; EDIT_KINDS] = [
        EditKind::Point,
        EditKind::Terminal,
        EditKind::Subtree,
        EditKind::Insert,
        EditKind::Delete,
        EditKind::Swap,
        EditKind::Rotate,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            EditKind::Point => "point",
            EditKind::Terminal => "terminal",
            EditKind::Subtree => "subtree",
            EditKind::Insert => "insert",
            EditKind::Delete => "delete",
            EditKind::Swap => "swap",
            EditKind::Rotate => "rotate",
        }
    }
}

/// How the node path varies a tree: edit weights and the crossover cut-point
/// bias. The default is the historical behaviour bit for bit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VariationOpts {
    pub mix: MixWeights,
    /// Probability that a crossover cut point is an internal node
    /// (`--crossover-internal`); `0` keeps the uniform choice.
    pub crossover_internal: f64,
}

impl Default for VariationOpts {
    fn default() -> Self {
        VariationOpts {
            mix: CLASSIC_MIX,
            crossover_internal: 0.0,
        }
    }
}

/// The kind a uniform draw `r` selects under `w`.
fn draw_kind(r: f64, w: &MixWeights) -> EditKind {
    let mut acc = 0.0;
    let mut last = EditKind::Subtree;
    for k in EditKind::ALL {
        let wk = w[k.index()];
        if wk <= 0.0 {
            continue;
        }
        acc += wk;
        last = k;
        if r < acc {
            return k;
        }
    }
    last
}

/// Operators that are not commutative, so swapping the operands changes the value.
fn noncommutative(op: Op) -> bool {
    matches!(
        op,
        Op::Sub
            | Op::Div
            | Op::Pow
            | Op::Mod
            | Op::Atan2
            | Op::Less
            | Op::LessOrEqual
            | Op::Greater
            | Op::GreaterOrEqual
    )
}

/// A built-in binary operator that rotate and swap may rebuild.
fn plain_binary(t: &Node) -> bool {
    t.kids.len() == 2 && t.op.arity() == 2 && !t.op.is_custom() && !t.op.is_agg()
}

/// Whether `op` may wrap `site` in an insert edit.
fn insertable(op: Op, site: &Node) -> bool {
    op.arity() >= 1
        && !op.is_agg()
        && !op.is_meta()
        && !(op == Op::Neg && site.op == Op::Neg)
}

/// Whether a point change can actually change this node: it must be an
/// operator and `ops` must offer another operator of the same arity.
fn point_changeable(t: &Node, nvars: usize, ops: &[Op]) -> bool {
    let ar = t.op.arity();
    ar > 0
        && ops.iter().any(|&o| {
            block_arity_of(o) == ar && o != t.op && !(o.is_agg() && nvars == 0)
        })
}

/// Whether a terminal edit can change this node. A univariate input has no
/// other column to move to, so it is handled by a point edit instead.
fn terminal_changeable(t: &Node, nvars: usize) -> bool {
    t.op == Op::Const || (t.op == Op::Input && nvars > 1)
}

/// Pre-order positions of the nodes `kind` can edit, in one pass. `mutate_with`
/// therefore still costs O(nodes), like [`nth_mut`].
fn mutation_sites(n: &Node, kind: EditKind, nvars: usize, ops: &[Op]) -> Vec<usize> {
    fn walk(
        n: &Node,
        under_agg: bool,
        kind: EditKind,
        nvars: usize,
        ops: &[Op],
        i: &mut usize,
        out: &mut Vec<usize>,
    ) {
        let editable = match kind {
            EditKind::Point => point_changeable(n, nvars, ops),
            EditKind::Terminal => terminal_changeable(n, nvars),
            EditKind::Subtree => true,
            // An aggregate keeps its input-column child.
            EditKind::Insert => !under_agg && ops.iter().any(|&o| insertable(o, n)),
            EditKind::Delete => !n.kids.is_empty() && !n.op.is_agg(),
            EditKind::Swap => {
                plain_binary(n) && noncommutative(n.op) && n.kids[0] != n.kids[1]
            }
            EditKind::Rotate => plain_binary(n) && plain_binary(&n.kids[1]),
        };
        if editable {
            out.push(*i);
        }
        *i += 1;
        for k in &n.kids {
            walk(k, n.op.is_agg(), kind, nvars, ops, i, out);
        }
    }
    let mut out = Vec::new();
    let mut i = 0;
    walk(n, false, kind, nvars, ops, &mut i, &mut out);
    out
}

/// Point-change an operator to a different operator of the same arity.
fn change_operator(
    t: &mut Node,
    rng: &mut Mt,
    nvars: usize,
    ops: &[Op],
    aggs: Option<&AggTable>,
) {
    let ar = t.op.arity();
    let cands: Vec<Op> = ops
        .iter()
        .copied()
        .filter(|o| block_arity_of(*o) == ar && *o != t.op)
        .filter(|o| !(o.is_agg() && nvars == 0))
        .collect();
    if cands.is_empty() {
        return;
    }
    let new_op = cands[rng.usize_below(cands.len())];
    if let Op::Agg(kind) = new_op {
        // An aggregate's single child is its column, never an arbitrary
        // expression.
        let column = rng.usize_below(nvars);
        t.op = new_op;
        t.kids = vec![input(column)];
        t.val = aggs
            .map(|a| a.get(kind, column))
            .unwrap_or(f64::NAN);
        t.block = None;
    } else {
        t.op = new_op;
        // `val` belongs to the old operator; meta operators get a fresh
        // structural value in the refresh below.
        t.val = 0.0;
        // #10: a custom operator carries its block definition.
        t.block = t.op.custom_slot().and_then(block_for_slot).map(Box::new);
        t.kids.truncate(t.op.arity());
        while t.kids.len() < t.op.arity() {
            t.kids.push(constant(1.0));
        }
    }
}

/// Perturb a constant, or move an input to a different column. Both paths
/// change the node whenever they are called; [`terminal_changeable`] only
/// offers sites where that is possible.
fn change_terminal(t: &mut Node, rng: &mut Mt, nvars: usize) {
    if t.op == Op::Const {
        t.val = perturb_changed(rng, t.val);
    } else if t.op == Op::Input && nvars > 1 {
        let cur = t.val as usize;
        let mut column = rng.usize_below(nvars - 1);
        if column >= cur {
            column += 1;
        }
        t.val = column as f64;
    }
}

/// A leaf that differs structurally from `t`.
fn different_leaf(t: &Node) -> Node {
    if t.op == Op::Const && t.val == 0.0 {
        constant(1.0)
    } else {
        constant(0.0)
    }
}

/// Replace `t` with a random subtree; retry rather than return the same shape.
fn replace_subtree(
    t: &mut Node,
    rng: &mut Mt,
    nvars: usize,
    ops: &[Op],
    aggs: Option<&AggTable>,
) {
    let old = structural_hash(t);
    let depth = if rng.next_f64() < 0.625 { 2 } else { 1 };
    for _ in 0..8 {
        let cand = if ops.is_empty() {
            different_leaf(t)
        } else {
            random_tree_with(rng, nvars, ops, depth, aggs)
        };
        if structural_hash(&cand) != old {
            *t = cand;
            return;
        }
    }
    *t = different_leaf(t);
}

/// Wrap `t` in a random operator, `o(t, new...)`, the other operands being
/// random terminals.
fn insert_operator(t: &mut Node, rng: &mut Mt, nvars: usize, ops: &[Op]) {
    let cands: Vec<Op> = ops.iter().copied().filter(|&o| insertable(o, t)).collect();
    if cands.is_empty() {
        return;
    }
    let op = cands[rng.usize_below(cands.len())];
    let arity = op.arity();
    let slot = rng.usize_below(arity);
    let site = std::mem::replace(t, constant(0.0));
    let mut site = Some(site);
    let kids = (0..arity)
        .map(|i| {
            if i == slot {
                site.take().expect("the site is placed once")
            } else {
                random_terminal(rng, nvars)
            }
        })
        .collect();
    *t = node(op, kids);
}

/// Replace `t` by one of its children, chosen uniformly.
fn delete_operator(t: &mut Node, rng: &mut Mt) {
    if t.kids.is_empty() {
        return;
    }
    let i = rng.usize_below(t.kids.len());
    let child = std::mem::replace(&mut t.kids[i], constant(0.0));
    *t = child;
}

/// `o1(a, o2(b, c))` becomes `o2(o1(a, b), c)`.
fn rotate_tree(t: &mut Node) {
    let o1 = t.op;
    let mut q = t.kids.pop().expect("a rotate site is binary");
    let a = t.kids.pop().expect("a rotate site is binary");
    let o2 = q.op;
    let c = q.kids.pop().expect("a rotate child is binary");
    let b = q.kids.pop().expect("a rotate child is binary");
    *t = node(o2, vec![node(o1, vec![a, b]), c]);
}

/// In-place mutation: point-change an operator, perturb a constant, or replace a
/// subtree (grow / shrink). [I]
pub fn mutate(n: &mut Node, rng: &mut Mt, nvars: usize, ops: &[Op]) {
    mutate_with(n, rng, nvars, ops, None)
}

/// [`mutate`] with the training-sample aggregate table, so a node switched to
/// [`Op::Agg`] (or an input column changed under one) gets the right cached
/// value immediately.
///
/// The edit kind is drawn first — point change (25 %), terminal perturb (35 %)
/// or subtree replacement (40 %) — and only nodes that kind can actually edit
/// are candidate sites, so a mutation never returns the parent unchanged. If a
/// kind has no compatible site, a fixed fallback order is used; subtree
/// replacement covers every non-empty tree.
pub fn mutate_with(
    n: &mut Node,
    rng: &mut Mt,
    nvars: usize,
    ops: &[Op],
    aggs: Option<&AggTable>,
) {
    mutate_with_opts(n, rng, nvars, ops, aggs, &VariationOpts::default());
}

/// [`mutate_with`] with the edit weights and tree draw of `opts`. Returns the
/// kind that changed the tree, or `None` when only the last-resort leaf
/// replacement (or nothing, for an empty tree) applied.
pub fn mutate_with_opts(
    n: &mut Node,
    rng: &mut Mt,
    nvars: usize,
    ops: &[Op],
    aggs: Option<&AggTable>,
    opts: &VariationOpts,
) -> Option<EditKind> {
    let total = complexity(n);
    if total == 0 {
        return None;
    }
    let before = structural_hash(n);
    let drawn = draw_kind(rng.next_f64(), &opts.mix);
    let order: &[EditKind] = match drawn {
        EditKind::Point => &[EditKind::Point, EditKind::Subtree],
        EditKind::Terminal => &[EditKind::Terminal, EditKind::Point, EditKind::Subtree],
        EditKind::Subtree => &[EditKind::Subtree, EditKind::Point, EditKind::Terminal],
        EditKind::Insert => &[EditKind::Insert, EditKind::Subtree, EditKind::Point, EditKind::Terminal],
        EditKind::Delete => &[EditKind::Delete, EditKind::Subtree, EditKind::Point, EditKind::Terminal],
        EditKind::Swap => &[EditKind::Swap, EditKind::Subtree, EditKind::Point, EditKind::Terminal],
        EditKind::Rotate => &[EditKind::Rotate, EditKind::Subtree, EditKind::Point, EditKind::Terminal],
    };
    for &kind in order {
        let sites = mutation_sites(n, kind, nvars, ops);
        if sites.is_empty() {
            continue;
        }
        let i = sites[rng.usize_below(sites.len())];
        if let Some(t) = nth_mut(n, i) {
            match kind {
                EditKind::Point => change_operator(t, rng, nvars, ops, aggs),
                EditKind::Terminal => change_terminal(t, rng, nvars),
                EditKind::Subtree => replace_subtree(t, rng, nvars, ops, aggs),
                EditKind::Insert => insert_operator(t, rng, nvars, ops),
                EditKind::Delete => delete_operator(t, rng),
                EditKind::Swap => t.kids.swap(0, 1),
                EditKind::Rotate => rotate_tree(t),
            }
        }
        // A structural edit anywhere below a meta node invalidates its cache.
        refresh_meta(n);
        // The same is true for an aggregate when the edit changed its column
        // (or replaced the node with a malformed child).
        refresh_aggregates(n, aggs);
        if structural_hash(n) != before {
            return Some(kind);
        }
    }
    // Every kind fell through, or an aggregate repair undid the edit. Replacing
    // the root with a different constant cannot be a no-op.
    let leaf = different_leaf(n);
    *n = leaf;
    None
}

/// Replace a random subtree of `a` with a random subtree of `b` (crossover). [I]
pub fn crossover(a: &mut Node, b: &Node, rng: &mut Mt) {
    crossover_with(a, b, rng, None)
}

/// [`crossover`] with the training-sample aggregate table.
pub fn crossover_with(a: &mut Node, b: &Node, rng: &mut Mt, aggs: Option<&AggTable>) {
    crossover_with_opts(a, b, rng, aggs, 0.0)
}

/// Pre-order positions of the internal nodes of `n`.
fn internal_sites(n: &Node) -> Vec<usize> {
    fn walk(n: &Node, i: &mut usize, out: &mut Vec<usize>) {
        if !n.kids.is_empty() {
            out.push(*i);
        }
        *i += 1;
        for k in &n.kids {
            walk(k, i, out);
        }
    }
    let mut out = Vec::new();
    let mut i = 0;
    walk(n, &mut i, &mut out);
    out
}

/// A cut point: an internal node with probability `internal` when the tree has
/// one, else uniform over all nodes. `internal == 0` draws exactly as the
/// uniform crossover does.
fn cut_point(n: &Node, total: usize, rng: &mut Mt, internal: f64) -> usize {
    if internal > 0.0 && rng.bool(internal) {
        let sites = internal_sites(n);
        if !sites.is_empty() {
            return sites[rng.usize_below(sites.len())];
        }
    }
    rng.usize_below(total)
}

/// [`crossover_with`] with `--crossover-internal`: the probability that each
/// cut point is an internal node.
pub fn crossover_with_opts(
    a: &mut Node,
    b: &Node,
    rng: &mut Mt,
    aggs: Option<&AggTable>,
    internal: f64,
) {
    let ta = complexity(a);
    let tb = complexity(b);
    if ta == 0 || tb == 0 {
        return;
    }
    let ia = cut_point(a, ta, rng, internal);
    let ib = cut_point(b, tb, rng, internal);
    if let Some(sub) = nth(b, ib).cloned() {
        if let Some(t) = nth_mut(a, ia) {
            *t = sub;
        }
    }
    // The graft may sit below a meta node, whose cached value must follow the
    // new shape.
    refresh_meta(a);
    // Likewise an aggregate whose column child was replaced.
    refresh_aggregates(a, aggs);
}

// ---------------- display & simplification ----------------

fn fmt_f(v: f64) -> String {
    if v == v.round() && v.abs() < 1e12 {
        format!("{}", v as i64)
    } else {
        let s = format!("{:.4}", v);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// The display form: constants rounded to 4 decimals, for people.
pub fn to_string(n: &Node, vars: &[String]) -> String {
    render(n, vars, &fmt_f)
}

/// Every constant as the shortest decimal that parses back to the same bits.
pub fn to_string_exact(n: &Node, vars: &[String]) -> String {
    render(n, vars, &|v| format!("{:?}", v))
}

fn render(n: &Node, vars: &[String], num: &dyn Fn(f64) -> String) -> String {
    use Op::*;
    match n.op {
        Const => num(n.val),
        // A block prints by the user's name (or `customN`), with its arguments.
        Custom0 | Custom1 | Custom2 | Custom3 => {
            let name = n
                .block
                .as_ref()
                .map(|b| b.name.clone())
                .unwrap_or_else(|| n.op.symbol().to_string());
            let args: Vec<String> = n.kids.iter().map(|k| render(k, vars, num)).collect();
            format!("{}({})", name, args.join(", "))
        }
        Input => {
            let i = n.val as usize;
            vars.get(i)
                .cloned()
                .unwrap_or_else(|| format!("x{}", i))
        }
        Neg => format!("(-{})", render(&n.kids[0], vars, num)),
        Op::Agg(kind) => {
            if kind.arity() == 0 {
                format!("{}()", kind.name())
            } else {
                format!("{}({})", kind.name(), render(&n.kids[0], vars, num))
            }
        }
        Add | Sub | Mul | Div | Pow => {
            let s = match n.op {
                Add => " + ",
                Sub => " - ",
                Mul => " * ",
                Div => " / ",
                _ => " ^ ",
            };
            format!(
                "({}{}{})",
                render(&n.kids[0], vars, num),
                s,
                render(&n.kids[1], vars, num)
            )
        }
        If => format!(
            "if({}, {}, {})",
            render(&n.kids[0], vars, num),
            render(&n.kids[1], vars, num),
            render(&n.kids[2], vars, num)
        ),
        Mod | Min | Max | Atan2 => format!(
            "{}({}, {})",
            n.op.symbol(),
            render(&n.kids[0], vars, num),
            render(&n.kids[1], vars, num)
        ),
        // Comparisons and the binary logical operators print infix inside
        // parentheses, so the printed form parses back unambiguously.
        Equal | Less | LessOrEqual | Greater | GreaterOrEqual | And | Or | Xor => {
            let s = match n.op {
                Equal => " == ",
                Less => " < ",
                LessOrEqual => " <= ",
                Greater => " > ",
                GreaterOrEqual => " >= ",
                And => " and ",
                Or => " or ",
                _ => " xor ",
            };
            format!(
                "({}{}{})",
                render(&n.kids[0], vars, num),
                s,
                render(&n.kids[1], vars, num)
            )
        }
        Not => format!("(not {})", render(&n.kids[0], vars, num)),
        Between => format!(
            "between({}, {}, {})",
            render(&n.kids[0], vars, num),
            render(&n.kids[1], vars, num),
            render(&n.kids[2], vars, num)
        ),
        _ => format!("{}({})", n.op.symbol(), render(&n.kids[0], vars, num)),
    }
}

fn cval(n: &Node) -> Option<f64> {
    if n.op == Op::Const {
        Some(n.val)
    } else {
        None
    }
}

fn is_val(n: &Node, v: f64) -> bool {
    cval(n).map(|c| (c - v).abs() < 1e-12).unwrap_or(false)
}

/// Relative comparison against a "nice" value (0, 1). Constants of a fitted
/// model differ from the ideal by more than machine epsilon whenever the data
/// is rounded, so multiplicative identity rules need a relative tolerance.
fn near_val(n: &Node, v: f64, rel: f64) -> bool {
    cval(n)
        .map(|c| (c - v).abs() <= rel * (1.0 + v.abs()))
        .unwrap_or(false)
}

/// Structural equality (exact shape, constant values and a custom block's
/// definition).
pub fn same(a: &Node, b: &Node) -> bool {
    a.op == b.op
        && a.val.to_bits() == b.val.to_bits()
        && a.kids.len() == b.kids.len()
        && a.kids.iter().zip(&b.kids).all(|(x, y)| same(x, y))
        && a.block == b.block
}

/// #477: whether the tree can depend on the row: an `Input` occurs outside
/// every aggregate and meta operator. Aggregates and meta operators evaluate to
/// constants, and a user-defined block is assumed to read the row.
pub fn row_dependent(n: &Node) -> bool {
    match n.op {
        Op::Input => true,
        op if op.is_agg() || op.is_meta() => false,
        _ => n.block.is_some() || n.kids.iter().any(row_dependent),
    }
}

/// #848: a closed interval for the output of a tree over all real inputs (`lo` and `hi` may
/// be infinite).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputRange {
    pub lo: f64,
    pub hi: f64,
}

const ANY_RANGE: OutputRange = OutputRange { lo: f64::NEG_INFINITY, hi: f64::INFINITY };

fn range_of(lo: f64, hi: f64) -> OutputRange {
    let lo = if lo.is_nan() { f64::NEG_INFINITY } else { lo };
    let hi = if hi.is_nan() { f64::INFINITY } else { hi };
    OutputRange { lo, hi }
}

/// #1641: an [`OutputRange`] with three facts. `region`: an operator of
/// [`takes_a_value_on_a_region`], or an `exp` with a finite argument end above 700 (under `free`
/// also an infinite one when the argument holds a free parameter), or an `atan2` or `pow` with a
/// constant operand that is, or under `free` may be, a value that makes it constant on a region,
/// or a `div`, `mod` or `between` with such a first operand (see `degenerate_operand`), or, under
/// `free`, a subtree that reads no input, holds a free parameter and has a lower end that is a
/// value of the function (see `free_touch`), or a `mul` with a factor that reads no input, holds a
/// free parameter and has 0 as a value (see `free_zero_factor`), is among the operators the value is
/// computed from.
/// `lo_open`, `hi_open`: the end is a limit of the real
/// function and not a value of it: an infinite end, `gauss` at 0, `logistic` at 0 and 1, and the
/// ends that follow them through the rules of `range_arm`. `classify_range` reads `region` and
/// `lo_open`.
#[derive(Clone, Copy, Debug)]
struct Bounds {
    range: OutputRange,
    region: bool,
    lo_open: bool,
    hi_open: bool,
}

impl Bounds {
    fn plain(range: OutputRange) -> Bounds {
        Bounds { range, region: false, lo_open: false, hi_open: false }
    }

    fn with_range(self, range: OutputRange) -> Bounds {
        Bounds { range, ..self }
    }

    fn closed(self, range: OutputRange) -> Bounds {
        Bounds { range, lo_open: false, hi_open: false, ..self }
    }
}

/// #1641: the operators that set `region`: `step` and `sign`, the roundings, `min`, `max` and
/// `if`, the comparisons, the logical operators and the custom slots, whose body may hold one of
/// them. `require`, `constrain` and `between` return their argument or NaN, so they are not on
/// the list. The list is not every operator that takes one value on a set of inputs of positive
/// measure: the operators with a constant operand do (`atan2(0, x)`, `mod(1, x)`), and are not on
/// it; `range_arm` sets `region` for them through `degenerate_operand`.
fn takes_a_value_on_a_region(op: Op) -> bool {
    use Op::*;
    matches!(
        op,
        Step | Sign
            | Floor
            | Ceil
            | Round
            | Min
            | Max
            | If
            | Equal
            | Less
            | LessOrEqual
            | Greater
            | GreaterOrEqual
            | And
            | Or
            | Xor
            | Not
            | Custom0
            | Custom1
            | Custom2
            | Custom3
    )
}

/// Hull of the four corner products; `0 * inf` counts as 0, because a finite
/// factor times a bounded zero is 0 and an infinite factor is a non-finite row.
fn range_product(a: OutputRange, b: OutputRange) -> OutputRange {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for c in [a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi] {
        let c = if c.is_nan() { 0.0 } else { c };
        lo = lo.min(c);
        hi = hi.max(c);
    }
    OutputRange { lo, hi }
}

/// Hull of the corner quotients of `a / b` when `b` has one sign. `eval` divides, f64 division
/// rounds correctly, and the quotient is monotone in each operand while `b` keeps its sign, so
/// the corners bound every quotient. `eval` returns NaN for `|b| < 1e-12`, so a zero end of `b`
/// is only approached: it takes the sign of `b` and gives an infinite corner. `0 / 0` and
/// `inf / inf` count as 0, as `0 * inf` does in `range_product`. `None` when `b` has both signs
/// or is exactly 0.
fn range_quotient(a: OutputRange, b: OutputRange) -> Option<OutputRange> {
    let (b_lo, b_hi) = if b.lo >= 0.0 && b.hi > 0.0 {
        (if b.lo == 0.0 { 0.0 } else { b.lo }, b.hi)
    } else if b.hi <= 0.0 && b.lo < 0.0 {
        (b.lo, if b.hi == 0.0 { -0.0 } else { b.hi })
    } else {
        return None;
    };
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for c in [a.lo / b_lo, a.lo / b_hi, a.hi / b_lo, a.hi / b_hi] {
        let c = if c.is_nan() { 0.0 } else { c };
        lo = lo.min(c);
        hi = hi.max(c);
    }
    Some(OutputRange { lo, hi })
}

/// Hull of `f` over the argument range `a` for a function that is even, or
/// whose minimum sits at 0: `at` maps `|v|` to the function value.
fn range_even(a: OutputRange, at: impl Fn(f64) -> f64) -> OutputRange {
    let (la, ha) = (at(a.lo.abs()), at(a.hi.abs()));
    if a.lo >= 0.0 {
        OutputRange { lo: at(a.lo), hi: at(a.hi) }
    } else if a.hi <= 0.0 {
        OutputRange { lo: at(-a.hi), hi: at(-a.lo) }
    } else {
        OutputRange { lo: at(0.0), hi: la.max(ha) }
    }
}

/// Hull of a rising `f` over the argument range `a`: `f` at the two ends, each moved out by
/// one ulp because the f64 library functions are not exactly monotone. An end at 0 stays,
/// since each of these functions keeps the sign of its exact value, and a one-point `a`
/// gives the exact value.
fn range_rising(a: OutputRange, f: impl Fn(f64) -> f64) -> OutputRange {
    let (lo, hi) = (f(a.lo), f(a.hi));
    if a.lo == a.hi {
        return range_of(lo, hi);
    }
    range_of(if lo == 0.0 { lo } else { next_down(lo) }, if hi == 0.0 { hi } else { next_up(hi) })
}

/// Each end of an `erf` or `erfc` range moves outward by this share of its value, then one ulp:
/// a larger argument can give a smaller `erf` or a larger `erfc`.
const ERF_RANGE_MARGIN: f64 = 64.0 * ERF_EPS;

/// Lower end of an `erf` or `erfc` range from `v`, the value at the lower or upper argument end.
/// A value in `keep` stays.
fn erf_lower(v: f64, keep: &[f64]) -> f64 {
    if keep.contains(&v) {
        v
    } else {
        next_down(v - v.abs() * ERF_RANGE_MARGIN)
    }
}

/// Upper end of an `erf` or `erfc` range from `v`, the value at the upper or lower argument end.
/// A value in `keep` stays.
fn erf_upper(v: f64, keep: &[f64]) -> f64 {
    if keep.contains(&v) {
        v
    } else {
        next_up(v + v.abs() * ERF_RANGE_MARGIN)
    }
}

/// Bound of `f64::atanh` for `v` in `(-1, 1)`: with `next_down` a lower bound over the
/// arguments at or above `v`, with `next_up` an upper bound over those at or below it.
/// `f64::atanh(v)` is `0.5 * ln_1p(2v / (1 - v))`; for a negative `v` the rounding of `1 - v`
/// lets it fall between neighbouring arguments, so the quotient first moves four ulps.
fn atanh_bound(v: f64, step: fn(f64) -> f64) -> f64 {
    let mut q = (2.0 * v) / (1.0 - v);
    if v < 0.0 {
        for _ in 0..4 {
            q = step(q);
        }
    }
    let b = 0.5 * q.ln_1p();
    if b == 0.0 {
        b
    } else {
        step(b)
    }
}

/// #848: range of `n` over all real inputs. One visit per node. An operator with no
/// rule returns the whole real line. Aggregates and meta operators are constants of the
/// training sample.
pub fn output_range(n: &Node) -> OutputRange {
    range_with(n, false).range
}

/// [`output_range`] with every `Const` taken as the whole real line: what holds for
/// every value a constant fit could give the constants.
pub fn output_range_free_constants(n: &Node) -> OutputRange {
    range_with(n, true).range
}

/// Whether `n` holds a `Const` or a custom call, whose block may hold constants. Under `free`
/// two identical copies of such a subtree hold separate parameters.
fn has_free_parameter(n: &Node) -> bool {
    n.op == Op::Const || n.op.custom_slot().is_some() || n.kids.iter().any(has_free_parameter)
}

/// Whether the `Sub` node `n` takes the exact range [0, 0]: its two subtrees are identical, and
/// under `free` they hold no free parameter.
fn cancels(n: &Node, free: bool) -> bool {
    same(&n.kids[0], &n.kids[1]) && !(free && has_free_parameter(&n.kids[0]))
}

/// The inputs `n` reads outside aggregates and meta operators, bit `i % 64` for input `i`. A `Sub`
/// that [`cancels`] reads none. `shared` is set when an operator has two operands that read a
/// common input.
fn input_reads(n: &Node, free: bool, shared: &mut bool) -> u64 {
    match n.op {
        Op::Input => 1u64 << (n.val as u32 % 64),
        op if op.is_agg() || op.is_meta() => 0,
        Op::Sub if cancels(n, free) => 0,
        _ => n.kids.iter().fold(0, |bits, k| {
            let reads = input_reads(k, free, shared);
            *shared |= bits & reads != 0;
            bits | reads
        }),
    }
}

/// Whether the operand `n` with range `r` reads no input and may take a value for which its
/// operator is constant on a set of inputs: its range is not one value, or the one value satisfies
/// `degenerate`. Under `free` a `Const` has the whole real line as its range.
fn degenerate_operand(n: &Node, free: bool, r: OutputRange, degenerate: impl Fn(f64) -> bool) -> bool {
    input_reads(n, free, &mut false) == 0 && (r.lo != r.hi || degenerate(r.lo))
}

/// Whether an operator of `n` has two operands that read a common input.
fn has_shared_input(n: &Node, free: bool) -> bool {
    let mut shared = false;
    input_reads(n, free, &mut shared);
    shared
}

fn range_with(n: &Node, free: bool) -> Bounds {
    let mut b = range_arm(n, free);
    b.lo_open |= b.range.lo.is_infinite();
    b.hi_open |= b.range.hi.is_infinite();
    b.region |= free_touch(n, free, &b);
    b
}

/// Whether, under `free`, the subtree `n` reads no input, holds a free parameter and has a lower end
/// that is a value of the function and not a limit. Where that end is the threshold, a value of the
/// constants may give the threshold on every row (`sqrt(c)` at c = 0, `cosh(c)` at c = 0).
fn free_touch(n: &Node, free: bool, b: &Bounds) -> bool {
    free
        && !b.lo_open
        && has_free_parameter(n)
        && input_reads(n, free, &mut false) == 0
}

/// Whether, under `free`, the `Mul` factor `n` with bounds `b` reads no input, holds a free
/// parameter and has 0 as a value of its range. A value of the constants may then make the product 0
/// on every row.
fn free_zero_factor(n: &Node, free: bool, b: &Bounds) -> bool {
    let (lo, hi) = (b.range.lo, b.range.hi);
    free
        && (lo < 0.0 || (lo == 0.0 && !b.lo_open))
        && (hi > 0.0 || (hi == 0.0 && !b.hi_open))
        && has_free_parameter(n)
        && input_reads(n, free, &mut false) == 0
}

fn range_arm(n: &Node, free: bool) -> Bounds {
    use Op::*;
    let k = |i: usize| range_with(&n.kids[i], free);
    match n.op {
        Const if free => Bounds::plain(ANY_RANGE),
        Const => Bounds::plain(range_of(n.val, n.val)),
        Complexity | Variables | Constants | Contains | ContainsOp | Agg(_) => Bounds::plain(range_of(n.val, n.val)),
        Neg => {
            let a = k(0);
            Bounds { range: range_of(-a.range.hi, -a.range.lo), lo_open: a.hi_open, hi_open: a.lo_open, ..a }
        }
        // `eval` gives `+inf` above 700. A finite argument end above 700 sets `region`. An
        // infinite end sets it only under `free` when the argument holds a free parameter, which
        // can put the argument end on either side of 700.
        Exp => {
            let a = k(0);
            let at = |v: f64| if v > 700.0 { f64::INFINITY } else { v.exp() };
            let cut = a.range.hi > 700.0 && a.range.hi.is_finite();
            let free_cut = free && a.range.hi == f64::INFINITY && has_free_parameter(&n.kids[0]);
            Bounds { range: range_of(at(a.range.lo), at(a.range.hi)), region: a.region || cut || free_cut, ..a }
        }
        Gauss => {
            let a = k(0);
            Bounds { range: OutputRange { lo: 0.0, hi: 1.0 }, region: a.region, lo_open: true, hi_open: false }
        }
        Logistic => {
            let a = k(0);
            Bounds { range: OutputRange { lo: 0.0, hi: 1.0 }, region: a.region, lo_open: true, hi_open: true }
        }
        // `eval` gives exactly -1 or 1 for a large argument. A finite argument end there sets
        // `region`; an infinite end does not.
        Tanh => {
            let a = k(0);
            let r = a.range;
            let cut = r.lo != r.hi
                && ((r.hi.is_finite() && r.hi.tanh() == 1.0) || (r.lo.is_finite() && r.lo.tanh() == -1.0));
            Bounds { region: a.region || cut, ..a.with_range(range_of(r.lo.tanh(), r.hi.tanh())) }
        }
        Abs => {
            let a = k(0);
            a.closed(range_even(a.range, |v| v))
        }
        Square => {
            let a = k(0);
            a.closed(range_even(a.range, |v| v * v))
        }
        Cube => {
            let a = k(0);
            a.with_range(range_of(a.range.lo * a.range.lo * a.range.lo, a.range.hi * a.range.hi * a.range.hi))
        }
        Cosh => {
            let a = k(0);
            a.closed(range_even(a.range, f64::cosh))
        }
        Sinh => {
            let a = k(0);
            a.closed(range_rising(a.range, f64::sinh))
        }
        Asinh => {
            let a = k(0);
            a.closed(range_rising(a.range, f64::asinh))
        }
        Atanh => {
            let a = k(0);
            let r = a.range;
            a.closed(if r.lo >= 1.0 || r.hi <= -1.0 {
                ANY_RANGE
            } else if r.lo == r.hi {
                range_of(r.lo.atanh(), r.lo.atanh())
            } else {
                let lo = if r.lo <= -1.0 { f64::NEG_INFINITY } else { atanh_bound(r.lo, next_down) };
                let hi = if r.hi >= 1.0 {
                    f64::INFINITY
                } else if r.hi < 0.0 {
                    atanh_bound(r.hi, next_up).min(0.0)
                } else {
                    atanh_bound(r.hi, next_up)
                };
                range_of(lo, hi)
            })
        }
        Acosh => {
            let a = k(0);
            let r = a.range;
            a.closed(if r.hi < 1.0 {
                ANY_RANGE
            } else {
                range_rising(OutputRange { lo: r.lo.max(1.0), hi: r.hi }, f64::acosh)
            })
        }
        Ln => {
            let a = k(0);
            let r = a.range;
            a.closed(if r.hi <= 0.0 {
                ANY_RANGE
            } else {
                range_rising(OutputRange { lo: r.lo.max(0.0), hi: r.hi }, f64::ln)
            })
        }
        Sin | Cos => {
            let a = k(0);
            let r = a.range;
            a.closed(if r.lo == r.hi && r.lo.is_finite() {
                let v = if n.op == Sin { r.lo.sin() } else { r.lo.cos() };
                range_of(v, v)
            } else {
                OutputRange { lo: -1.0, hi: 1.0 }
            })
        }
        // The f64 `PI` lies below pi.
        Atan2 => {
            let (a, b) = (k(0), k(1));
            let region = a.region
                || b.region
                || degenerate_operand(&n.kids[0], free, a.range, |v| v == 0.0 || !v.is_finite())
                || degenerate_operand(&n.kids[1], free, b.range, |v| v == 0.0 || !v.is_finite());
            Bounds {
                region,
                ..Bounds::plain(OutputRange {
                    lo: -std::f64::consts::PI.next_up(),
                    hi: std::f64::consts::PI.next_up(),
                })
            }
        }
        Sqrt => {
            let a = k(0);
            let r = a.range;
            a.closed(if r.hi < 0.0 { ANY_RANGE } else { range_of(r.lo.max(0.0).sqrt(), r.hi.sqrt()) })
        }
        // `erf` keeps the sign of its argument and stays at -1 and 1 once it reaches them, so an
        // end at -1, 0 or 1 holds every value on its side. A finite argument end where `eval`
        // gives exactly -1 or 1 sets `region`; an infinite end does not.
        Erf => {
            let a = k(0);
            let r = a.range;
            let at = |v: f64| if v == f64::INFINITY { 1.0 } else if v == f64::NEG_INFINITY { -1.0 } else { erf(v) };
            let cut = r.lo != r.hi && ((r.hi.is_finite() && at(r.hi) == 1.0) || (r.lo.is_finite() && at(r.lo) == -1.0));
            Bounds { region: a.region || cut, ..a }.with_range(if r.lo == r.hi {
                range_of(at(r.lo), at(r.lo))
            } else {
                let keep = [-1.0, 0.0, 1.0];
                range_of(erf_lower(at(r.lo), &keep).max(-1.0), erf_upper(at(r.hi), &keep).min(1.0))
            })
        }
        // `erfc` lies in [0, 1] at arguments from 0 up, is 1 on one interval around 0 and stays at
        // 0 and 2 once it reaches them, so an end at 0, 1 or 2 holds every value on its side. A
        // finite argument end where `eval` gives exactly 0 or 2 sets `region`; an infinite end
        // does not.
        Erfc => {
            let a = k(0);
            let r = a.range;
            let at = |v: f64| if v == f64::INFINITY { 0.0 } else if v == f64::NEG_INFINITY { 2.0 } else { erfc(v) };
            let cut = r.lo != r.hi && ((r.hi.is_finite() && at(r.hi) == 0.0) || (r.lo.is_finite() && at(r.lo) == 2.0));
            Bounds { region: a.region || cut, ..a }.closed(if r.lo == r.hi {
                range_of(at(r.lo), at(r.lo))
            } else {
                let keep = [0.0, 1.0, 2.0];
                let top = if r.lo >= 0.0 { 1.0 } else { 2.0 };
                range_of(erf_lower(at(r.hi), &keep), erf_upper(at(r.lo), &keep).min(top))
            })
        }
        // `eval` gives 0 for a NaN argument, and a step sits at the threshold 0 on a set
        // of inputs, not at a single input, so the boundary rule must never call it fixed:
        // the range reports a lower bound of -1 (sound, and below every threshold at 0).
        Step => {
            let a = k(0);
            Bounds { region: true, ..Bounds::plain(OutputRange { lo: -1.0, hi: if a.range.hi > 0.0 { 1.0 } else { 0.0 } }) }
        }
        Sign => {
            let a = k(0);
            let at = |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
            Bounds { region: true, ..Bounds::plain(OutputRange { lo: at(a.range.lo), hi: at(a.range.hi) }) }
        }
        // `eval` takes `a.powf(b)`. A constant base of 0, 1 or a non-finite value, or a constant
        // exponent of 0 or a non-finite value, makes the power constant on a set of inputs.
        Pow => {
            let (a, b) = (k(0), k(1));
            let region = a.region
                || b.region
                || degenerate_operand(&n.kids[0], free, a.range, |v| v == 0.0 || v == 1.0 || !v.is_finite())
                || degenerate_operand(&n.kids[1], free, b.range, |v| v == 0.0 || !v.is_finite());
            Bounds { region, ..Bounds::plain(ANY_RANGE) }
        }
        Add => {
            let (a, b) = (k(0), k(1));
            Bounds {
                range: range_of(a.range.lo + b.range.lo, a.range.hi + b.range.hi),
                region: a.region || b.region,
                lo_open: a.lo_open || b.lo_open,
                hi_open: a.hi_open || b.hi_open,
            }
        }
        Sub => {
            if cancels(n, free) {
                return Bounds::plain(range_of(0.0, 0.0));
            }
            let (a, b) = (k(0), k(1));
            Bounds {
                range: range_of(a.range.lo - b.range.hi, a.range.hi - b.range.lo),
                region: a.region || b.region,
                lo_open: a.lo_open || b.hi_open,
                hi_open: a.hi_open || b.lo_open,
            }
        }
        Mul => {
            let (a, b) = (k(0), k(1));
            let zeroed = free_zero_factor(&n.kids[0], free, &a) || free_zero_factor(&n.kids[1], free, &b);
            Bounds { region: a.region || b.region || zeroed, ..Bounds::plain(range_product(a.range, b.range)) }
        }
        // `eval` gives `a / b`. A constant numerator of 0 or a non-finite value makes the quotient
        // constant on a set of inputs; any other constant numerator does not.
        Div => {
            let (a, b) = (k(0), k(1));
            let region = a.region
                || b.region
                || degenerate_operand(&n.kids[0], free, a.range, |v| v == 0.0 || !v.is_finite());
            Bounds { region, ..Bounds::plain(range_quotient(a.range, b.range).unwrap_or(ANY_RANGE)) }
        }
        // A constant first operand of any value makes `mod` and `between` constant on a set of
        // inputs. `mod(x, c)` and a constant bound of `between` do not.
        Mod | Between => {
            let region = n.kids.iter().any(|c| range_with(c, free).region)
                || degenerate_operand(&n.kids[0], free, k(0).range, |_| true);
            Bounds { region, ..Bounds::plain(ANY_RANGE) }
        }
        _ => Bounds {
            region: takes_a_value_on_a_region(n.op) || n.kids.iter().any(|c| range_with(c, free).region),
            ..Bounds::plain(ANY_RANGE)
        },
    }
}

/// #848: the position `1[pred > threshold]` that the output range of a tree fixes.
/// `Some(false)`: the range ends at or below the threshold. `Some(true)`: the range starts
/// above the threshold, or starts on it, ends above it, and either its lower end is a limit of
/// the real function, or no operator of [`takes_a_value_on_a_region`] and no `exp` with a finite
/// argument end above 700 is among the operators the value is computed from and no operator has
/// two operands that read a common input. `None` otherwise. A range that starts on the threshold
/// is long only when the tree is taken to equal the threshold on a set of inputs of measure zero:
/// a convention, not a guarantee. A `Sub` of two identical subtrees has the range [0, 0] and
/// reads no input. So `abs(x)` and `square(x)` at threshold 0 are `Some(true)`, `abs(step(x))`,
/// `abs(floor(x))` and `abs(abs(x) - x)` are `None`, and `abs(x - x)` is `Some(false)`.
pub fn fixed_position(n: &Node, threshold: f64) -> Option<bool> {
    classify_range(range_with(n, false), threshold, || has_shared_input(n, false))
}

/// [`fixed_position`] for every value of the constants: `Some` only when no constant
/// values could make the position depend on the inputs. A constant fit moves the
/// constants, so a test before the fit may only claim this.
pub fn fixed_position_for_any_constants(n: &Node, threshold: f64) -> Option<bool> {
    classify_range(range_with(n, true), threshold, || has_shared_input(n, true))
}

fn classify_range(b: Bounds, threshold: f64, shared_input: impl FnOnce() -> bool) -> Option<bool> {
    let r = b.range;
    if r.hi <= threshold {
        Some(false)
    } else if r.lo > threshold || (r.lo == threshold && (b.lo_open || !(b.region || shared_input()))) {
        Some(true)
    } else {
        None
    }
}

/// FNV-1a structural hash, for de-duplicating equivalent candidates before
/// they are evaluated.
pub fn structural_hash(n: &Node) -> u64 {
    fn mix(h: &mut u64, x: u64) {
        *h ^= x;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    fn go(n: &Node, h: &mut u64) {
        mix(h, n.op.index() as u64);
        mix(h, n.val.to_bits());
        mix(h, n.kids.len() as u64);
        for k in &n.kids {
            go(k, h);
        }
        // A custom call's fitted body constants are part of its structure.
        if let Some(block) = &n.block {
            mix(h, 1);
            for b in block.name.bytes() {
                mix(h, b as u64);
            }
            mix(h, block.params.len() as u64);
            go(&block.body, h);
        } else {
            mix(h, 0);
        }
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    go(n, &mut h);
    h
}


// ---------------------------------------------------------------------------
// Definedness and range analysis (issue #143)
// ---------------------------------------------------------------------------

/// A conservative non-relational abstract domain. `Fin` means every value in
/// the interval is finite; `MayNaN` also covers infinities and failed guards.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Domain {
    Fin { lo: f64, hi: f64 },
    MayNaN,
}

/// Interval plus a proof that zero is outside the interval.
#[derive(Clone, Copy, Debug)]
struct Info {
    dom: Domain,
    nonzero: bool,
}

impl Info {
    fn unknown() -> Self {
        Info {
            dom: Domain::MayNaN,
            nonzero: false,
        }
    }

    fn fin(lo: f64, hi: f64) -> Option<Self> {
        if lo.is_finite() && hi.is_finite() && lo <= hi {
            Some(Info {
                dom: Domain::Fin { lo, hi },
                nonzero: lo > 0.0 || hi < 0.0,
            })
        } else {
            None
        }
    }

    fn total(self) -> bool {
        matches!(self.dom, Domain::Fin { .. })
    }

    fn bounds(self) -> Option<(f64, f64)> {
        match self.dom {
            Domain::Fin { lo, hi } => Some((lo, hi)),
            Domain::MayNaN => None,
        }
    }
}

fn next_down(x: f64) -> f64 {
    if x.is_finite() {
        x.next_down()
    } else {
        x
    }
}

fn next_up(x: f64) -> f64 {
    if x.is_finite() {
        x.next_up()
    } else {
        x
    }
}

fn add_bounds(a: (f64, f64), b: (f64, f64)) -> Option<(f64, f64)> {
    let lo = a.0 + b.0;
    let hi = a.1 + b.1;
    if lo.is_finite() && hi.is_finite() {
        Some((next_down(lo), next_up(hi)))
    } else {
        None
    }
}

fn sub_bounds(a: (f64, f64), b: (f64, f64)) -> Option<(f64, f64)> {
    add_bounds(a, (-b.1, -b.0))
}

fn mul_bounds(a: (f64, f64), b: (f64, f64)) -> Option<(f64, f64)> {
    let p = [a.0 * b.0, a.0 * b.1, a.1 * b.0, a.1 * b.1];
    if p.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let lo = p.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some((next_down(lo), next_up(hi)))
}

fn div_bounds(a: (f64, f64), b: (f64, f64)) -> Option<(f64, f64)> {
    // `eval` returns NaN when |denominator| < 1e-12, so a total division needs
    // the whole denominator interval on one side of that guard.
    if !(b.0 > 1e-12 || b.1 < -1e-12) {
        return None;
    }
    let q = [a.0 / b.0, a.0 / b.1, a.1 / b.0, a.1 / b.1];
    if q.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let lo = q.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some((next_down(lo), next_up(hi)))
}

fn pow_int_bounds(base: (f64, f64), n: i32) -> Option<(f64, f64)> {
    if n == 0 {
        return Some((1.0, 1.0));
    }
    let mut acc = (1.0, 1.0);
    let mut b = base;
    let mut k = n.unsigned_abs();
    while k > 0 {
        if k & 1 == 1 {
            acc = mul_bounds(acc, b)?;
        }
        k >>= 1;
        if k > 0 {
            b = mul_bounds(b, b)?;
        }
    }
    if n < 0 {
        div_bounds((1.0, 1.0), acc)
    } else {
        Some(acc)
    }
}

fn join(a: Info, b: Info) -> Info {
    match (a.dom, b.dom) {
        (Domain::Fin { lo: al, hi: ah }, Domain::Fin { lo: bl, hi: bh }) => {
            Info::fin(al.min(bl), ah.max(bh)).unwrap_or_else(Info::unknown)
        }
        _ => Info::unknown(),
    }
}

fn round_info(x: Info, lo: f64, hi: f64) -> Info {
    if x.total() {
        Info::fin(lo, hi).unwrap_or_else(Info::unknown)
    } else {
        Info::unknown()
    }
}

/// Abstract interpretation of definedness and ranges for one tree.
///
/// `bounds` supplies `[lo, hi]` for input columns; `None` treats an input as
/// possibly non-finite (the conservative choice for the no-data simplifier).
/// `env` supplies parameter intervals for a block body. The analysis is
/// non-relational and O(nodes): it is the proof obligation behind the guarded
/// cancellations in [`simplify`].
fn analyze(n: &Node, bounds: Option<&[(f64, f64)]>, env: Option<&[Domain]>) -> Info {
    use Op::*;
    if n.op.is_meta() || n.op.is_agg() {
        return if n.val.is_finite() {
            Info::fin(n.val, n.val).unwrap_or_else(Info::unknown)
        } else {
            Info::unknown()
        };
    }
    if n.op.is_custom() {
        let Some(block) = &n.block else {
            return Info::unknown();
        };
        let args: Vec<Domain> = n
            .kids
            .iter()
            .map(|k| analyze(k, bounds, env).dom)
            .collect();
        return analyze(&block.body, None, Some(&args));
    }
    match n.op {
        Const => {
            if n.val.is_finite() {
                Info::fin(n.val, n.val).unwrap_or_else(Info::unknown)
            } else {
                Info::unknown()
            }
        }
        Input => {
            let i = n.val as usize;
            if let Some(env) = env {
                return match env.get(i).copied().unwrap_or(Domain::MayNaN) {
                    Domain::Fin { lo, hi } => Info::fin(lo, hi).unwrap_or_else(Info::unknown),
                    Domain::MayNaN => Info::unknown(),
                };
            }
            let Some((lo, hi)) = bounds.and_then(|b| b.get(i)).copied() else {
                return Info::unknown();
            };
            Info::fin(lo, hi).unwrap_or_else(Info::unknown)
        }
        Neg => match analyze(&n.kids[0], bounds, env).bounds() {
            Some((lo, hi)) => Info::fin(-hi, -lo).unwrap_or_else(Info::unknown),
            None => Info::unknown(),
        },
        Abs => match analyze(&n.kids[0], bounds, env).bounds() {
            Some((lo, hi)) if hi < 0.0 => Info::fin(-hi, -lo).unwrap_or_else(Info::unknown),
            Some((lo, hi)) if lo > 0.0 => Info::fin(lo, hi).unwrap_or_else(Info::unknown),
            Some((lo, hi)) => Info::fin(0.0, (-lo).max(hi)).unwrap_or_else(Info::unknown),
            None => Info::unknown(),
        },
        Exp => {
            let a = analyze(&n.kids[0], bounds, env);
            match a.bounds() {
                Some((lo, hi)) if hi <= 700.0 => {
                    Info::fin(next_down(lo.exp()), next_up(hi.exp())).unwrap_or_else(Info::unknown)
                }
                _ => Info::unknown(),
            }
        }
        Ln => {
            let a = analyze(&n.kids[0], bounds, env);
            match a.bounds() {
                Some((lo, hi)) if lo > 0.0 => {
                    Info::fin(next_down(lo.ln()), next_up(hi.ln())).unwrap_or_else(Info::unknown)
                }
                _ => Info::unknown(),
            }
        }
        Sqrt => {
            let a = analyze(&n.kids[0], bounds, env);
            match a.bounds() {
                Some((lo, hi)) if lo >= 0.0 => {
                    Info::fin(0.0, next_up(hi.sqrt())).unwrap_or_else(Info::unknown)
                }
                _ => Info::unknown(),
            }
        }
        Sin | Cos => round_info(analyze(&n.kids[0], bounds, env), -1.0, 1.0),
        Tan => Info::unknown(),
        Sinh => match analyze(&n.kids[0], bounds, env).bounds() {
            Some((lo, hi)) if lo.abs() <= 700.0 && hi.abs() <= 700.0 => {
                Info::fin(next_down(lo.sinh()), next_up(hi.sinh())).unwrap_or_else(Info::unknown)
            }
            _ => Info::unknown(),
        },
        Cosh => match analyze(&n.kids[0], bounds, env).bounds() {
            Some((lo, hi)) if lo.abs() <= 700.0 && hi.abs() <= 700.0 => {
                let (a, b) = (lo.cosh(), hi.cosh());
                let min = if lo <= 0.0 && hi >= 0.0 { 1.0 } else { a.min(b) };
                Info::fin(next_down(min), next_up(a.max(b))).unwrap_or_else(Info::unknown)
            }
            _ => Info::unknown(),
        },
        Tanh => round_info(analyze(&n.kids[0], bounds, env), -1.0, 1.0),
        Logistic => round_info(analyze(&n.kids[0], bounds, env), 0.0, 1.0),
        // `step(NaN)` and `step(inf)` are both finite (0 or 1).
        Step => Info::fin(0.0, 1.0).unwrap(),
        Gauss => round_info(analyze(&n.kids[0], bounds, env), 0.0, 1.0),
        Erf => round_info(analyze(&n.kids[0], bounds, env), -1.0, 1.0),
        Erfc => round_info(analyze(&n.kids[0], bounds, env), 0.0, 2.0),
        Square => match analyze(&n.kids[0], bounds, env).bounds() {
            Some(v) => match mul_bounds(v, v) {
                Some((lo, hi)) => Info::fin(lo.max(0.0), hi).unwrap_or_else(Info::unknown),
                None => Info::unknown(),
            },
            None => Info::unknown(),
        },
        Cube => match analyze(&n.kids[0], bounds, env).bounds() {
            Some(v) => match mul_bounds(v, v).and_then(|(l, h)| mul_bounds((l, h), v)) {
                Some((lo, hi)) => Info::fin(lo, hi).unwrap_or_else(Info::unknown),
                None => Info::unknown(),
            },
            None => Info::unknown(),
        },
        Floor | Ceil | Round => {
            let a = analyze(&n.kids[0], bounds, env);
            match a.bounds() {
                Some((lo, hi)) => {
                    let (lo, hi) = match n.op {
                        Floor => (lo.floor(), hi.floor()),
                        Ceil => (lo.ceil(), hi.ceil()),
                        _ => (lo.round(), hi.round()),
                    };
                    Info::fin(lo, hi).unwrap_or_else(Info::unknown)
                }
                None => Info::unknown(),
            }
        }
        Sign => round_info(analyze(&n.kids[0], bounds, env), -1.0, 1.0),
        Asinh => match analyze(&n.kids[0], bounds, env).bounds() {
            Some((lo, hi)) => {
                Info::fin(next_down(lo.asinh()), next_up(hi.asinh())).unwrap_or_else(Info::unknown)
            }
            None => Info::unknown(),
        },
        Acosh => {
            let a = analyze(&n.kids[0], bounds, env);
            match a.bounds() {
                Some((lo, hi)) if lo >= 1.0 => {
                    Info::fin(next_down(lo.acosh()), next_up(hi.acosh())).unwrap_or_else(Info::unknown)
                }
                _ => Info::unknown(),
            }
        }
        Atanh => {
            let a = analyze(&n.kids[0], bounds, env);
            match a.bounds() {
                Some((lo, hi)) if lo > -1.0 && hi < 1.0 => {
                    Info::fin(next_down(lo.atanh()), next_up(hi.atanh())).unwrap_or_else(Info::unknown)
                }
                _ => Info::unknown(),
            }
        }
        Add => {
            let a = analyze(&n.kids[0], bounds, env);
            let b = analyze(&n.kids[1], bounds, env);
            match (a.bounds(), b.bounds()) {
                (Some(a), Some(b)) => match add_bounds(a, b) {
                    Some((lo, hi)) => Info::fin(lo, hi).unwrap_or_else(Info::unknown),
                    None => Info::unknown(),
                },
                _ => Info::unknown(),
            }
        }
        Sub => {
            let a = analyze(&n.kids[0], bounds, env);
            let b = analyze(&n.kids[1], bounds, env);
            match (a.bounds(), b.bounds()) {
                (Some(a), Some(b)) => match sub_bounds(a, b) {
                    Some((lo, hi)) => Info::fin(lo, hi).unwrap_or_else(Info::unknown),
                    None => Info::unknown(),
                },
                _ => Info::unknown(),
            }
        }
        Mul => {
            let a = analyze(&n.kids[0], bounds, env);
            let b = analyze(&n.kids[1], bounds, env);
            match (a.bounds(), b.bounds()) {
                (Some(a), Some(b)) => match mul_bounds(a, b) {
                    Some((lo, hi)) => Info::fin(lo, hi).unwrap_or_else(Info::unknown),
                    None => Info::unknown(),
                },
                _ => Info::unknown(),
            }
        }
        Div => {
            let a = analyze(&n.kids[0], bounds, env);
            let b = analyze(&n.kids[1], bounds, env);
            match (a.bounds(), b.bounds()) {
                (Some(a), Some(b)) => match div_bounds(a, b) {
                    Some((lo, hi)) => Info::fin(lo, hi).unwrap_or_else(Info::unknown),
                    None => Info::unknown(),
                },
                _ => Info::unknown(),
            }
        }
        Pow => {
            let b = &n.kids[1];
            // `pow(x, 0)` is 1 even for NaN and ±inf; `pow(x, 1)` is x.
            if b.op == Const && b.val.to_bits() == 0.0f64.to_bits() {
                return Info::fin(1.0, 1.0).unwrap();
            }
            if b.op == Const && b.val.to_bits() == 1.0f64.to_bits() {
                return analyze(&n.kids[0], bounds, env);
            }
            let a = analyze(&n.kids[0], bounds, env);
            if let (Some(ab), Some(n)) = (a.bounds(), b.op.eq(&Op::Const).then_some(b.val)) {
                if n.fract() == 0.0 && n.abs() <= 1024.0 {
                    if let Some((lo, hi)) = pow_int_bounds(ab, n as i32) {
                        return Info::fin(lo, hi).unwrap_or_else(Info::unknown);
                    }
                }
            }
            Info::unknown()
        }
        Mod => {
            let a = analyze(&n.kids[0], bounds, env);
            let b = analyze(&n.kids[1], bounds, env);
            match (a.bounds(), b.bounds()) {
                (Some(a), Some(b)) if div_bounds(a, b).is_some() => {
                    let m = b.0.abs().max(b.1.abs());
                    Info::fin(-m, m).unwrap_or_else(Info::unknown)
                }
                _ => Info::unknown(),
            }
        }
        Atan2 => {
            let a = analyze(&n.kids[0], bounds, env);
            let b = analyze(&n.kids[1], bounds, env);
            if a.total() && b.total() {
                Info::fin(
                    -std::f64::consts::PI,
                    std::f64::consts::PI,
                )
                .unwrap_or_else(Info::unknown)
            } else {
                Info::unknown()
            }
        }
        Min => {
            let a = analyze(&n.kids[0], bounds, env);
            let b = analyze(&n.kids[1], bounds, env);
            match (a.bounds(), b.bounds()) {
                (Some((al, ah)), Some((bl, bh))) => {
                    Info::fin(al.min(bl), ah.min(bh)).unwrap_or_else(Info::unknown)
                }
                _ => Info::unknown(),
            }
        }
        Max => {
            let a = analyze(&n.kids[0], bounds, env);
            let b = analyze(&n.kids[1], bounds, env);
            match (a.bounds(), b.bounds()) {
                (Some((al, ah)), Some((bl, bh))) => {
                    Info::fin(al.max(bl), ah.max(bh)).unwrap_or_else(Info::unknown)
                }
                _ => Info::unknown(),
            }
        }
        If => {
            let c = analyze(&n.kids[0], bounds, env);
            let a = analyze(&n.kids[1], bounds, env);
            let b = analyze(&n.kids[2], bounds, env);
            match c.bounds() {
                Some((lo, _)) if lo > 0.0 => a,
                Some((_, hi)) if hi <= 0.0 => b,
                Some(_) if a.total() && b.total() => join(a, b),
                _ => Info::unknown(),
            }
        }
        Equal | Less | LessOrEqual | Greater | GreaterOrEqual | And | Or | Xor | Not => {
            // Every comparison and logical operator propagates NaN, so all
            // operands must be finite for the result to be total.
            if n.kids.iter().all(|k| analyze(k, bounds, env).total()) {
                Info::fin(0.0, 1.0).unwrap()
            } else {
                Info::unknown()
            }
        }
        Require | Constrain => {
            let a = analyze(&n.kids[0], bounds, env);
            match a.bounds() {
                Some((lo, hi)) if lo > 0.0 => Info::fin(lo, hi).unwrap_or_else(Info::unknown),
                _ => Info::unknown(),
            }
        }
        Between => {
            let v = analyze(&n.kids[0], bounds, env);
            let lo = analyze(&n.kids[1], bounds, env);
            let hi = analyze(&n.kids[2], bounds, env);
            match (v.bounds(), lo.bounds(), hi.bounds()) {
                (Some((vl, vh)), Some((_, lh)), Some((hl, _))) if lh <= vl && vh <= hl => {
                    Info::fin(vl, vh).unwrap_or_else(Info::unknown)
                }
                _ => Info::unknown(),
            }
        }
        _ => Info::unknown(),
    }
}

/// Total and range analysis of `n`, using `bounds` for input columns.
/// `None` means an input may be non-finite.
pub fn analyze_total(n: &Node, bounds: Option<&[(f64, f64)]>) -> bool {
    analyze(n, bounds, None).total()
}

/// Canonical structural order, used to orient the commutative `Add`/`Mul`
/// children. It is a total order on nodes (op index, value bits, arity, children,
/// block definition), so the normal form is deterministic.
fn cmp_nodes(a: &Node, b: &Node) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    a.op
        .index()
        .cmp(&b.op.index())
        .then_with(|| a.val.to_bits().cmp(&b.val.to_bits()))
        .then_with(|| a.kids.len().cmp(&b.kids.len()))
        .then_with(|| {
            for (x, y) in a.kids.iter().zip(&b.kids) {
                let c = cmp_nodes(x, y);
                if c != Ordering::Equal {
                    return c;
                }
            }
            Ordering::Equal
        })
        .then_with(|| match (&a.block, &b.block) {
            (None, None) => Ordering::Equal,
            (None, Some(_)) => Ordering::Less,
            (Some(_), None) => Ordering::Greater,
            (Some(x), Some(y)) => x
                .name
                .cmp(&y.name)
                .then_with(|| x.params.len().cmp(&y.params.len()))
                .then_with(|| cmp_nodes(&x.body, &y.body)),
        })
}

fn exact_val(n: &Node, bits: u64) -> bool {
    n.op == Op::Const && n.val.to_bits() == bits
}

fn zero_literal(n: &Node) -> Option<f64> {
    if n.op == Op::Const && n.val == 0.0 {
        Some(n.val)
    } else {
        None
    }
}

/// Sound, value-preserving simplification: the normal form used for scoring,
/// de-duplication and CSE.
///
/// Every rule is exact on IEEE-754 values, including `NaN`, `±inf` and signed
/// zero. Cancellations that need a proof (`x-x`, `x/x`, `0*x`) are applied only
/// when [`analyze`] proves the operand finite (and, for `x/x`, non-zero); with
/// no data bounds an input is treated as possibly non-finite, so those rules
/// stay off. Associativity, distributivity and affine re-association are
/// deliberately absent: they change f64 rounding and belong to
/// [`simplify_display`].
pub fn simplify(n: &Node) -> Node {
    simplify_with_bounds(n, None)
}

/// [`simplify`] with per-input `[lo, hi]` bounds, which enable the guarded
/// cancellation rules for subtrees that contain inputs.
pub fn simplify_with_bounds(n: &Node, bounds: Option<&[(f64, f64)]>) -> Node {
    use Op::*;
    let mut m = Node {
        op: n.op,
        val: n.val,
        kids: n
            .kids
            .iter()
            .map(|k| simplify_with_bounds(k, bounds))
            .collect(),
        block: n.block.clone(),
    };
    if m.op == Const || m.op == Input {
        return m;
    }
    if m.op.is_custom() {
        if let Some(block) = &mut m.block {
            block.body = simplify(&block.body);
        }
        return m;
    }
    if m.op.is_meta() {
        m.val = meta_value(m.op, &m.kids[0]);
    }
    if !m.op.is_agg() && m.kids.iter().all(|k| k.op == Const) {
        let v = eval(&m, &[]);
        if v.is_finite() {
            return constant(v);
        }
    }
    match m.op {
        Neg => {
            if m.kids[0].op == Neg && m.kids[0].kids.len() == 1 {
                return m.kids[0].kids[0].clone();
            }
        }
        Add => {
            // `x + -0` is exactly `x` for every IEEE value (including -0).
            let neg_zero = (-0.0f64).to_bits();
            if exact_val(&m.kids[0], neg_zero) {
                return m.kids[1].clone();
            }
            if exact_val(&m.kids[1], neg_zero) {
                return m.kids[0].clone();
            }
            // `x + +0` is an identity unless x can be -0. A strictly signed
            // interval (or a concrete aggregate/meta value) proves that.
            for (zero, other) in [(&m.kids[0], &m.kids[1]), (&m.kids[1], &m.kids[0])] {
                if exact_val(zero, 0.0f64.to_bits()) {
                    if let Some((lo, hi)) = analyze(other, bounds, None).bounds() {
                        if lo > 0.0 || hi < 0.0 {
                            return other.clone();
                        }
                    }
                }
            }
        }
        Sub => {
            // `x - +0` is exactly `x`; `x - -0` is not (it turns -0 into +0).
            if exact_val(&m.kids[1], 0.0f64.to_bits()) {
                return m.kids[0].clone();
            }
            if same(&m.kids[0], &m.kids[1]) {
                let info = analyze(&m.kids[0], bounds, None);
                if info.total() {
                    return constant(0.0);
                }
            }
        }
        Mul => {
            if exact_val(&m.kids[0], 1.0f64.to_bits())
                || exact_val(&m.kids[1], 1.0f64.to_bits())
            {
                return if exact_val(&m.kids[0], 1.0f64.to_bits()) {
                    m.kids[1].clone()
                } else {
                    m.kids[0].clone()
                };
            }
            // `0 * x` is only a constant zero when x is finite and has a known
            // sign, because the sign of the zero result follows x.
            for (zero, other) in [(&m.kids[0], &m.kids[1]), (&m.kids[1], &m.kids[0])] {
                if let Some(z) = zero_literal(zero) {
                    let info = analyze(other, bounds, None);
                    if let Some((lo, hi)) = info.bounds() {
                        if lo > 0.0 || hi < 0.0 {
                            let negative = z.is_sign_negative() ^ (hi < 0.0);
                            return constant(if negative { -0.0 } else { 0.0 });
                        }
                    }
                }
            }
        }
        Div => {
            if exact_val(&m.kids[1], 1.0f64.to_bits()) {
                return m.kids[0].clone();
            }
            if same(&m.kids[0], &m.kids[1]) {
                let info = analyze(&m.kids[0], bounds, None);
                if info.total() && info.nonzero {
                    return constant(1.0);
                }
            }
        }
        Pow => {
            if m.kids[1].op == Const {
                if m.kids[1].val.to_bits() == 1.0f64.to_bits() {
                    return m.kids[0].clone();
                }
                if m.kids[1].val.to_bits() == 0.0f64.to_bits() {
                    return constant(1.0);
                }
            }
        }
        If => {
            if m.kids[0].op == Const {
                return if m.kids[0].val > 0.0 {
                    m.kids[1].clone()
                } else {
                    m.kids[2].clone()
                };
            }
        }
        _ => {}
    }
    if m.op == Add || m.op == Mul {
        m.kids.sort_by(cmp_nodes);
    }
    m
}

/// [`simplify`] plus the fold `if(c, a, a) -> a`.
///
/// `eval` returns the second or third child and both are `a`, so the fold
/// preserves every value, including a `NaN` or infinite condition. It is a
/// separate entry point because the search keys its trajectory on
/// [`simplify`]; only the front prune (#466) uses this one.
pub fn simplify_equal_branches(n: &Node) -> Node {
    fn fold(n: &Node) -> (Node, bool) {
        let mut changed = false;
        let kids: Vec<Node> = n
            .kids
            .iter()
            .map(|k| {
                let (k, c) = fold(k);
                changed |= c;
                k
            })
            .collect();
        if n.op == Op::If && same(&kids[1], &kids[2]) {
            return (kids[1].clone(), true);
        }
        (
            Node {
                op: n.op,
                val: n.val,
                kids,
                block: n.block.clone(),
            },
            changed,
        )
    }
    let s = simplify(n);
    let (f, changed) = fold(&s);
    if changed {
        simplify(&f)
    } else {
        s
    }
}

/// `k * u`, pulled into canonical form by absorbing any constant factor that
/// already sits at the top of `u`. Keeps `0.8447*(x)` rather than `x/1.1839`.
fn mul_const(k: f64, u: Node) -> Node {
    if k == 0.0 {
        return constant(0.0);
    }
    if (k - 1.0).abs() <= 1e-8 {
        return u;
    }
    if u.op == Op::Const {
        return constant(k * u.val);
    }
    if u.op == Op::Mul && u.kids[0].op == Op::Const {
        return mul_const(k * u.kids[0].val, u.kids[1].clone());
    }
    if u.op == Op::Div && u.kids[1].op == Op::Const {
        return mul_const(k / u.kids[1].val, u.kids[0].clone());
    }
    node(Op::Mul, vec![constant(k), u])
}

/// `k + u`, the additive counterpart of [`mul_const`].
fn add_const(k: f64, u: Node) -> Node {
    if k.abs() <= 1e-12 {
        return u;
    }
    if u.op == Op::Const {
        return constant(k + u.val);
    }
    if u.op == Op::Add && u.kids[0].op == Op::Const {
        return add_const(k + u.kids[0].val, u.kids[1].clone());
    }
    if u.op == Op::Sub && u.kids[1].op == Op::Const {
        return add_const(k - u.kids[1].val, u.kids[0].clone());
    }
    node(Op::Add, vec![constant(k), u])
}

/// Display-only aggressive simplification: constant folding, algebraic
/// identities and affine normalisation.
///
/// Equivalent expressions evaluate identically, so collapsing them removes work
/// that buys nothing (see `docs/optimisation.md`, "the kernel of evaluation").
/// Normalising constant factors also makes the printed equation readable:
/// `x/1.1839` becomes `0.8447*x`, and `(x/c1)/c2` becomes `1.6894*x`.
///
/// **This is not value-preserving at IEEE edge cases** (it applies
/// `x + 0 -> x`, `0*x -> 0`, tolerance-based identities and affine
/// re-association). Use [`simplify`] for scoring, dedup and CSE; use this only
/// when producing a human-readable equation.
pub fn simplify_display(n: &Node) -> Node {
    use Op::*;
    let mut m = Node {
        op: n.op,
        val: n.val,
        kids: n.kids.iter().map(simplify_display).collect(),
        block: n.block.clone(),
    };
    if m.op == Const || m.op == Input {
        return m;
    }
    // A block call is kept named (that is the point of supplying it), but its
    // body is simplified in parameter space. Its constants stay shared by every
    // use; the fitter synchronises the copies (see `docs/building-blocks.md`).
    if m.op.is_custom() {
        if let Some(block) = &mut m.block {
            block.body = simplify_display(&block.body);
        }
        return m;
    }
    // Simplifying the argument can change its shape, so a meta node must take
    // a fresh structural value before the fold check below reads it.
    if m.op.is_meta() {
        m.val = meta_value(m.op, &m.kids[0]);
    }
    // Fold any operator whose children are all constants. An aggregate is
    // never folded: its name is the point (and `count()` has no children at
    // all, so the test below would otherwise be vacuously true).
    if !m.op.is_agg() && m.kids.iter().all(|k| k.op == Const) {
        let v = eval(&m, &[]);
        if v.is_finite() {
            return constant(v);
        }
    }
    match m.op {
        Neg => {
            if m.kids[0].op == Neg && m.kids[0].kids.len() == 1 {
                return m.kids[0].kids[0].clone();
            }
        }
        Add => {
            if is_val(&m.kids[0], 0.0) {
                return m.kids[1].clone();
            }
            if is_val(&m.kids[1], 0.0) {
                return m.kids[0].clone();
            }
            if m.kids[0].op == Const {
                return add_const(m.kids[0].val, m.kids[1].clone());
            }
            if m.kids[1].op == Const {
                return add_const(m.kids[1].val, m.kids[0].clone());
            }
        }
        Sub => {
            if is_val(&m.kids[1], 0.0) {
                return m.kids[0].clone();
            }
            if same(&m.kids[0], &m.kids[1]) {
                return constant(0.0);
            }
            if m.kids[1].op == Const {
                return add_const(-m.kids[1].val, m.kids[0].clone());
            }
        }
        Mul => {
            if is_val(&m.kids[0], 0.0) || is_val(&m.kids[1], 0.0) {
                return constant(0.0);
            }
            if m.kids[0].op == Const {
                return mul_const(m.kids[0].val, m.kids[1].clone());
            }
            if m.kids[1].op == Const {
                return mul_const(m.kids[1].val, m.kids[0].clone());
            }
        }
        Div => {
            if near_val(&m.kids[1], 1.0, 1e-12) {
                return m.kids[0].clone();
            }
            if same(&m.kids[0], &m.kids[1]) && m.kids[0].op != Const {
                return constant(1.0);
            }
            if m.kids[1].op == Const {
                return mul_const(1.0 / m.kids[1].val, m.kids[0].clone());
            }
        }
        Pow => {
            if is_val(&m.kids[1], 1.0) {
                return m.kids[0].clone();
            }
            if is_val(&m.kids[1], 0.0) {
                return constant(1.0);
            }
        }
        If => {
            // A constant condition makes one branch dead code.
            if m.kids[0].op == Const {
                return if m.kids[0].val > 0.0 {
                    m.kids[1].clone()
                } else {
                    m.kids[2].clone()
                };
            }
        }
        _ => {}
    }
    m
}

/// Rewrite `Input(i)` from normalised space back to original units:
/// `X_i -> (x_i - mean_i) / std_i`. [C: Expression_denormalizer]
///
/// A meta operator or an aggregate is carried over verbatim: a meta value
/// describes the *searched* (normalised) tree, and an aggregate names a dataset
/// column whose cache came from the searched sample. Rewriting the inputs
/// inside either would change its meaning and make the printed value disagree
/// with the model. `to_string` still prints input names for the untouched
/// argument.
pub fn denormalize(n: &Node, means: &[f64], stds: &[f64]) -> Node {
    // A block body is in parameter space: parameter `Input(i)` is bound to an
    // argument, not to a data column, so only the calls' arguments are
    // rewritten. The definition is carried over unchanged.
    if n.op.is_custom() {
        return Node {
            op: n.op,
            val: n.val,
            kids: n.kids.iter().map(|k| denormalize(k, means, stds)).collect(),
            block: n.block.clone(),
        };
    }
    if n.op.is_meta() || n.op.is_agg() {
        return Node {
            op: n.op,
            val: n.val,
            kids: n.kids.clone(),
            block: None,
        };
    }
    match n.op {
        Op::Input => {
            let i = n.val as usize;
            let m = means.get(i).copied().unwrap_or(0.0);
            let s = stds.get(i).copied().unwrap_or(1.0);
            node(
                Op::Div,
                vec![node(Op::Sub, vec![input(i), constant(m)]), constant(s)],
            )
        }
        _ => Node {
            op: n.op,
            val: n.val,
            kids: n.kids.iter().map(|k| denormalize(k, means, stds)).collect(),
            block: n.block.clone(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_dependent_rules() {
        let x1 = || input(0);
        let x2 = || input(1);
        let mean = || aggregate(AggKind::Mean, Some(0), 0.5);
        assert!(row_dependent(&x1()));
        assert!(!row_dependent(&node(Op::Exp, vec![constant(1.3)])));
        let m = node(Op::Add, vec![mean(), constant(0.2)]);
        assert!(!row_dependent(&m));
        let m = node(Op::Mul, vec![mean(), x2()]);
        assert!(row_dependent(&m));
        assert!(!row_dependent(&meta(Op::Complexity, x1())));
    }

    /// Bit-exact value equality except that all NaNs compare equal.
    fn same_value(a: f64, b: f64) -> bool {
        (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
    }

    /// Evaluate a meta operator on `child`; `row` must not matter.
    fn meta_val(kind: Op, child: Node, row: &[f64]) -> f64 {
        eval(&meta(kind, child), row)
    }

    /// Assert all five operators against one known shape, on two very different
    /// rows (the value is structural, so both must agree at every operator).
    fn check_shape(child: Node, want: (f64, f64, f64, f64, f64)) {
        let rows = [[0.0, 0.0], [3.5, -7.25]];
        for row in rows {
            assert_eq!(meta_val(Op::Complexity, child.clone(), &row), want.0);
            assert_eq!(meta_val(Op::Variables, child.clone(), &row), want.1);
            assert_eq!(meta_val(Op::Constants, child.clone(), &row), want.2);
            assert_eq!(meta_val(Op::Contains, child.clone(), &row), want.3);
            assert_eq!(meta_val(Op::ContainsOp, child.clone(), &row), want.4);
        }
    }

    #[test]
    fn meta_operators_describe_the_shape_of_hand_built_trees() {
        // (complexity, variables, constants, contains, contains_op)

        // A bare input.
        check_shape(input(0), (1.0, 1.0, 0.0, 1.0, 0.0));
        // A bare constant.
        check_shape(constant(7.5), (1.0, 0.0, 1.0, 0.0, 0.0));

        // x1 * x1: the same variable twice still counts once.
        let repeated = node(Op::Mul, vec![input(0), input(0)]);
        check_shape(repeated, (3.0, 1.0, 0.0, 1.0, 1.0));

        // x1 * x2 + 3.5
        let mixed = node(
            Op::Add,
            vec![
                node(Op::Mul, vec![input(0), input(1)]),
                constant(3.5),
            ],
        );
        check_shape(mixed, (5.0, 2.0, 1.0, 1.0, 1.0));

        // sin(x1) ^ 2
        let nested = node(
            Op::Pow,
            vec![node(Op::Sin, vec![input(0)]), constant(2.0)],
        );
        check_shape(nested, (4.0, 1.0, 1.0, 1.0, 1.0));

        // A meta operator nested in another meta operator is counted like any
        // other operator node: complexity(complexity(x1*x2)) = 5 nodes (both
        // meta nodes, the product and its two inputs).
        let inner = meta(Op::Complexity, node(Op::Mul, vec![input(0), input(1)]));
        let nested_meta = meta(Op::Complexity, inner);
        check_shape(nested_meta, (5.0, 2.0, 0.0, 1.0, 1.0));
    }

    #[test]
    fn meta_values_are_cached_at_construction() {
        for kind in [
            Op::Complexity,
            Op::Variables,
            Op::Constants,
            Op::Contains,
            Op::ContainsOp,
        ] {
            let n = meta(kind, node(Op::Mul, vec![input(0), input(1)]));
            assert_eq!(n.val, eval(&n, &[1.0, 2.0]), "{kind:?}");
            assert!(n.val.is_finite());
        }

        // `eval` must return the cache without walking the child. Corrupting
        // the child's shape behind the constructor's back would change a fresh
        // walk (3 nodes); the cached value must stay at 1.
        let mut n = meta(Op::Complexity, input(0));
        n.kids[0] = node(Op::Add, vec![input(0), input(1)]);
        assert_eq!(eval(&n, &[]), 1.0);
    }

    #[test]
    fn simplify_refreshes_a_meta_value_after_the_argument_shrinks() {
        let tree = meta(
            Op::Complexity,
            node(Op::Add, vec![input(0), constant(0.0)]),
        );
        assert_eq!(tree.val, 3.0);
        let simple = simplify_display(&tree);
        assert_eq!(simple.op, Op::Complexity);
        // `x + 0` becomes `x` in the display normal form, so the argument is
        // one node.
        assert_eq!(simple.val, 1.0);
        assert_eq!(eval(&simple, &[4.0]), 1.0);
        // The sound core deliberately keeps `x + +0` (it is not an identity at
        // x = -0), so the cached shape stays at 3 nodes there.
        assert_eq!(simplify(&tree).val, 3.0);
    }

    #[test]
    fn constants_operator_counts_leaves_in_the_argument_only() {
        // constants(3) is 1, not 2: the meta node itself is not a constant.
        let n = meta(Op::Constants, constant(3.0));
        assert_eq!(n.val, 1.0);
        assert_eq!(count_constants(&n), 1);
        assert_eq!(count_constants(&meta(Op::Complexity, input(0))), 0);
    }

    #[test]
    fn denormalize_leaves_a_meta_argument_alone() {
        let tree = meta(Op::Complexity, node(Op::Mul, vec![input(0), constant(2.0)]));
        let den = denormalize(&tree, &[10.0], &[2.0]);
        assert_eq!(den.op, Op::Complexity);
        assert_eq!(den.val, 3.0, "the searched structural value is preserved");
        assert_eq!(den.kids[0].op, Op::Mul);
        assert_eq!(den.kids[0].kids[0].op, Op::Input);
    }

    #[test]
    fn meta_operators_are_unary_opt_in_and_named() {
        for op in [
            Op::Complexity,
            Op::Variables,
            Op::Constants,
            Op::Contains,
            Op::ContainsOp,
        ] {
            assert_eq!(op.arity(), 1, "{op:?}");
            assert!(op.is_meta(), "{op:?}");
            assert!(!Op::default_set().contains(&op), "{op:?} must be opt-in");
            assert!(Op::names().contains(&op.symbol()), "{op:?}");
            assert_eq!(Op::from_name(op.symbol()), Some(op));
        }
        // The five are the only meta operators.
        let count = Op::names()
            .iter()
            .filter(|n| Op::from_name(n).unwrap().is_meta())
            .count();
        assert_eq!(count, 5);
        assert_eq!(
            Op::parse_list_checked("complexity,variables"),
            Ok(vec![Op::Complexity, Op::Variables])
        );
        assert!(Op::parse_list_checked("complexity,nope").is_err());
    }

    /// One column, five rows: mean/median = 3, population std = sqrt(2),
    /// q1 = 2, q3 = 4, sum = 15, min = 1, max = 5, count = 5.
    fn hand_table() -> AggTable {
        AggTable::from_rows(&[
            vec![1.0],
            vec![2.0],
            vec![3.0],
            vec![4.0],
            vec![5.0],
        ])
    }

    #[test]
    fn aggregate_values_are_exact_and_row_independent() {
        let t = hand_table();
        let cases = [
            (AggKind::Mean, 3.0),
            (AggKind::Std, 2.0f64.sqrt()),
            (AggKind::Median, 3.0),
            (AggKind::Iqr, 2.0),
            (AggKind::Sum, 15.0),
            (AggKind::Min, 1.0),
            (AggKind::Max, 5.0),
        ];
        for (kind, want) in cases {
            let n = aggregate(kind, Some(0), t.get(kind, 0));
            assert!((eval(&n, &[1.0]) - want).abs() < 1e-12, "{kind:?}");
            assert!((eval(&n, &[999.0]) - want).abs() < 1e-12, "{kind:?}");
            assert_eq!(n.kids.len(), 1, "{kind:?} has one column child");
            assert_eq!(n.kids[0].op, Op::Input);
        }
        let c = aggregate(AggKind::Count, None, t.get(AggKind::Count, 0));
        assert!(c.kids.is_empty(), "count() is zero-arity");
        assert_eq!(eval(&c, &[]), 5.0);
        assert_eq!(eval(&c, &[1.0, 2.0]), 5.0);
    }

    #[test]
    fn aggregate_eval_returns_the_cache_without_walking_the_child() {
        let mut n = aggregate(AggKind::Mean, Some(0), 4.25);
        // Corrupting the child behind the constructor's back must not change
        // the value: `eval` may not touch the column or the row.
        n.kids[0] = node(Op::Add, vec![input(0), input(1)]);
        assert_eq!(eval(&n, &[0.0, 0.0]), 4.25);
        assert_eq!(eval(&n, &[1e30, -1e30]), 4.25);
    }

    #[test]
    fn aggregates_are_opt_in_unary_and_named() {
        for kind in AggKind::ALL {
            let op = Op::Agg(kind);
            assert_eq!(op.arity(), kind.arity(), "{kind:?}");
            assert!(op.is_agg() && !op.is_meta(), "{kind:?}");
            assert!(!Op::default_set().contains(&op), "{kind:?} must be opt-in");
            assert!(Op::names().contains(&op.symbol()), "{kind:?}");
            assert_eq!(Op::from_name(op.symbol()), Some(op));
        }
        assert_eq!(Op::Agg(AggKind::Std).arity(), 1);
        assert_eq!(Op::Agg(AggKind::Count).arity(), 0);
        // `min`/`max` stay binary in the shared name table; the column
        // reductions have their own canonical names.
        assert_eq!(Op::from_name("min"), Some(Op::Min));
        assert_eq!(Op::from_name("amax"), Some(Op::Agg(AggKind::Max)));
        assert_eq!(
            Op::parse_list_checked("mean,count"),
            Ok(vec![Op::Agg(AggKind::Mean), Op::Agg(AggKind::Count)])
        );
        assert!(Op::parse_list_checked("mean,nope").is_err());
        // Dense indices are unique and in `0..COUNT`.
        let mut seen = std::collections::HashSet::new();
        for kind in AggKind::ALL {
            let i = Op::Agg(kind).index();
            assert!(i < Op::COUNT);
            assert!(seen.insert(i), "duplicate operator index {i}");
        }
    }

    #[test]
    fn simplify_preserves_an_aggregate_cache_and_binds_correctly() {
        let t = hand_table();
        let mean = aggregate(AggKind::Mean, Some(0), t.get(AggKind::Mean, 0));
        let expr = node(Op::Add, vec![mean.clone(), constant(0.0)]);
        let simple = simplify(&expr);
        assert_eq!(simple.op, Op::Agg(AggKind::Mean));
        assert_eq!(simple.val, 3.0, "the cached value survives simplification");
        assert_eq!(eval(&simple, &[123.0]), 3.0);

        // `count()` has no children; simplification must not fold it into a
        // bare constant (which would lose the name and the zero-arity shape).
        let c = aggregate(AggKind::Count, None, 5.0);
        let simple = simplify(&c);
        assert_eq!(simple.op, Op::Agg(AggKind::Count));
        assert!(simple.kids.is_empty());
        assert_eq!(simple.val, 5.0);

        // Binding resolves a parser-built node against the table.
        let mut parsed = node(Op::Agg(AggKind::Iqr), vec![input(0)]);
        assert!(parsed.val.is_nan());
        bind_aggregates(&mut parsed, &t).unwrap();
        assert_eq!(parsed.val, 2.0);
    }

    #[test]
    fn bind_rejects_expressions_and_unknown_columns() {
        let t = hand_table();
        let mut not_a_column = node(
            Op::Agg(AggKind::Mean),
            vec![node(Op::Add, vec![input(0), constant(1.0)])],
        );
        assert!(bind_aggregates(&mut not_a_column, &t).is_err());
        let mut out_of_range = node(Op::Agg(AggKind::Mean), vec![input(3)]);
        assert!(bind_aggregates(&mut out_of_range, &t).is_err());
    }

    #[test]
    fn sound_core_keeps_unsafe_cancellations() {
        let x = input(0);
        let div_zero = node(Op::Div, vec![constant(1.0), constant(0.0)]);
        let cases = [
            node(Op::Sub, vec![x.clone(), x.clone()]),
            node(Op::Div, vec![x.clone(), x.clone()]),
            node(Op::Mul, vec![constant(0.0), x.clone()]),
            node(Op::Add, vec![x.clone(), constant(0.0)]),
            node(Op::Sub, vec![div_zero.clone(), div_zero.clone()]),
        ];
        for t in cases {
            let s = simplify(&t);
            // None of these may become a finite constant without a proof.
            assert!(
                !(s.op == Op::Const && s.val.is_finite()),
                "unsafe rewrite of {}",
                to_string(&t, &["x".to_string()])
            );
            for row in [[-0.0], [0.0], [1.0], [f64::INFINITY], [f64::NAN]] {
                assert!(
                    same_value(eval(&t, &row), eval(&s, &row)),
                    "{} at {:?}: {} -> {}",
                    to_string(&t, &["x".to_string()]),
                    row,
                    eval(&t, &row),
                    eval(&s, &row)
                );
            }
        }
        // `x - x` stays NaN at a non-finite input.
        let t = node(Op::Sub, vec![x.clone(), x.clone()]);
        assert!(eval(&simplify(&t), &[f64::INFINITY]).is_nan());
        // The display relation is allowed to make the aggressive rewrite.
        assert_eq!(simplify_display(&t).op, Op::Const);
    }

    #[test]
    fn sound_core_uses_proofs_to_enable_safe_cancellations() {
        let x = input(0);
        let bounds = [(-2.0, 2.0)];
        let exp_x = node(Op::Exp, vec![x.clone()]);
        // exp is finite and strictly positive on the bounded column.
        assert!(analyze_total(&exp_x, Some(&bounds)));
        assert_eq!(simplify_with_bounds(&node(Op::Sub, vec![exp_x.clone(), exp_x.clone()]), Some(&bounds)).op, Op::Const);
        assert_eq!(simplify_with_bounds(&node(Op::Div, vec![exp_x.clone(), exp_x.clone()]), Some(&bounds)).op, Op::Const);
        // 0*exp(x) is +0 because exp(x) > 0.
        let z = simplify_with_bounds(&node(Op::Mul, vec![constant(0.0), exp_x]), Some(&bounds));
        assert_eq!(z.op, Op::Const);
        assert_eq!(z.val.to_bits(), 0.0f64.to_bits());
        // Without bounds the same rewrites are withheld.
        let t = node(Op::Sub, vec![input(0), input(0)]);
        assert_eq!(simplify(&t).op, Op::Sub);
    }

    #[test]
    fn sound_core_is_signed_zero_exact() {
        let x = input(0);
        // x + -0 is an identity at every input, including -0.
        let t = node(Op::Add, vec![x.clone(), constant(-0.0)]);
        assert_eq!(simplify(&t).op, Op::Input);
        // x - +0 is an identity; x - -0 is not.
        assert_eq!(simplify(&node(Op::Sub, vec![x.clone(), constant(0.0)])).op, Op::Input);
        assert_ne!(simplify(&node(Op::Sub, vec![x.clone(), constant(-0.0)])).op, Op::Input);
        // x * 1 and x / 1 are exact for NaN, inf and both zeros.
        for t in [
            node(Op::Mul, vec![x.clone(), constant(1.0)]),
            node(Op::Div, vec![x.clone(), constant(1.0)]),
        ] {
            assert_eq!(simplify(&t).op, Op::Input);
        }
        // A constant one ulp away is not an identity.
        let almost_one = 1.0f64 + f64::EPSILON;
        assert_ne!(
            simplify(&node(Op::Mul, vec![x.clone(), constant(almost_one)])).op,
            Op::Input
        );
    }

    #[test]
    fn sound_core_canonicalises_add_and_mul_and_is_idempotent() {
        let x = input(0);
        let y = input(1);
        let z = node(Op::Sin, vec![input(0)]);
        for (a, b) in [
            (node(Op::Add, vec![x.clone(), y.clone()]), node(Op::Add, vec![y.clone(), x.clone()])),
            (node(Op::Mul, vec![x.clone(), y.clone()]), node(Op::Mul, vec![y.clone(), x.clone()])),
            (
                node(Op::Add, vec![x.clone(), node(Op::Add, vec![y.clone(), z.clone()])]),
                node(Op::Add, vec![node(Op::Add, vec![z.clone(), y.clone()]), x.clone()]),
            ),
        ] {
            let sa = simplify(&a);
            let sb = simplify(&b);
            assert_eq!(structural_hash(&sa), structural_hash(&sb));
            assert!(same(&sa, &sb));
            assert_eq!(structural_hash(&simplify(&sa)), structural_hash(&sa));
            assert_eq!(structural_hash(&simplify(&sb)), structural_hash(&sb));
        }
    }

    /// Each fixture is mutated with many seeds; a mutation that returns the
    /// parent unchanged (a wasted fit and score) is a failure. The table mixes
    /// hand-built univariate trees with generated univariate and bivariate
    /// ones, so both the terminal-edit fall-through and the ordinary paths are
    /// covered.
    #[test]
    fn mutation_always_changes_generated_trees() {
        let ops = Op::default_set();
        let mut fixtures: Vec<(usize, Node)> = vec![
            (
                1,
                node(
                    Op::Add,
                    vec![
                        node(Op::Sin, vec![input(0)]),
                        node(Op::Cos, vec![input(0)]),
                    ],
                ),
            ),
            (1, input(0)),
            (1, constant(0.5)),
        ];
        for tseed in 0..6u32 {
            for &nvars in &[1usize, 2] {
                let mut rng = crate::rng::Mt::new(0x7700 ^ (tseed << 4) ^ nvars as u32);
                fixtures.push((nvars, random_tree_with(&mut rng, nvars, &ops, 3, None)));
            }
        }
        for (k, (nvars, tree)) in fixtures.iter().enumerate() {
            for mseed in 0..128u32 {
                let mut rng = crate::rng::Mt::new(mseed.wrapping_mul(0x9E37_79B9) ^ k as u32);
                let mut t = tree.clone();
                let before = structural_hash(&t);
                mutate_with(&mut t, &mut rng, *nvars, &ops, None);
                assert_ne!(
                    structural_hash(&t),
                    before,
                    "fixture {k} (nvars {nvars}), mutation seed {mseed}: no change"
                );
            }
        }
    }

    fn signed_constants(n: &Node, sign: f64, out: &mut Vec<u64>) {
        match n.op {
            Op::Const => out.push((sign * n.val).to_bits()),
            Op::Neg => signed_constants(&n.kids[0], -sign, out),
            _ => n.kids.iter().for_each(|k| signed_constants(k, sign, out)),
        }
    }

    #[test]
    fn to_string_exact_round_trips_every_constant() {
        let vars = vec!["x".to_string()];
        let values = [
            5e-324,
            7.79843e-319,
            1e-46,
            1.1e-5,
            0.30000000000000004,
            -109066579.83882,
            32514.419123515898,
            1e300,
        ];
        for c in values {
            let tree = node(
                Op::Add,
                vec![node(Op::Mul, vec![constant(c), input(0)]), constant(-c)],
            );
            let text = to_string_exact(&tree, &vars);
            let back = crate::parse::parse(&text, &vars).unwrap_or_else(|e| panic!("{text}: {e:?}"));
            let (mut want, mut got) = (Vec::new(), Vec::new());
            signed_constants(&tree, 1.0, &mut want);
            signed_constants(&back, 1.0, &mut got);
            assert_eq!(want, got, "constants of {text}");
            for i in 0..1000 {
                let x = (i as f64 - 500.0) * 0.37;
                assert_eq!(
                    eval(&tree, &[x]).to_bits(),
                    eval(&back, &[x]).to_bits(),
                    "{text} at {x}"
                );
            }
        }
    }

    #[test]
    fn to_string_keeps_the_four_decimal_display() {
        let tree = node(Op::Mul, vec![constant(0.30000000000000004), input(0)]);
        assert_eq!(to_string(&tree, &["x".to_string()]), "(0.3 * x)");
        assert_eq!(
            to_string_exact(&tree, &["x".to_string()]),
            "(0.30000000000000004 * x)"
        );
    }

    fn un(op: Op, a: Node) -> Node {
        node(op, vec![a])
    }

    fn bin(op: Op, a: Node, b: Node) -> Node {
        node(op, vec![a, b])
    }

    fn range_is(n: &Node, lo: f64, hi: f64) {
        let r = output_range(n);
        assert!(
            r.lo == lo && r.hi == hi,
            "{}: got [{}, {}], want [{}, {}]",
            to_string_exact(n, &["x".to_string(), "y".to_string()]),
            r.lo,
            r.hi,
            lo,
            hi
        );
    }

    /// #848: the range of each operator in the table, end by end, and the position it fixes.
    #[test]
    fn output_range_table() {
        use Op::*;
        let (x, y) = (|| input(0), || input(1));
        let c = constant;
        let inf = f64::INFINITY;
        let e = 1.0f64.exp();
        let pi = std::f64::consts::PI.next_up();
        let cases: Vec<(Node, f64, f64, Option<bool>)> = vec![
            (c(2.0), 2.0, 2.0, Some(true)),
            (c(-1.0), -1.0, -1.0, Some(false)),
            (c(0.0), 0.0, 0.0, Some(false)),
            (x(), -inf, inf, None),
            (un(Neg, x()), -inf, inf, None),
            (un(Exp, x()), 0.0, inf, Some(true)),
            (un(Exp, c(1.0)), e, e, Some(true)),
            (un(Exp, bin(Mul, c(1000.0), x())), 0.0, inf, Some(true)),
            (un(Gauss, x()), 0.0, 1.0, Some(true)),
            (un(Logistic, x()), 0.0, 1.0, Some(true)),
            (un(Tanh, x()), -1.0, 1.0, None),
            (bin(Add, c(0.5), un(Tanh, x())), -0.5, 1.5, None),
            (bin(Add, c(2.0), un(Tanh, x())), 1.0, 3.0, Some(true)),
            (bin(Add, c(-2.0), un(Gauss, x())), -2.0, -1.0, Some(false)),
            (bin(Sub, un(Logistic, x()), c(1.0)), -1.0, 0.0, Some(false)),
            (bin(Sub, un(Exp, x()), c(1.0)), -1.0, inf, None),
            (bin(Sub, c(1.0), un(Exp, x())), -inf, 1.0, None),
            (un(Abs, x()), 0.0, inf, Some(true)),
            (un(Square, x()), 0.0, inf, Some(true)),
            (un(Abs, c(-3.0)), 3.0, 3.0, Some(true)),
            (un(Square, c(-3.0)), 9.0, 9.0, Some(true)),
            (un(Abs, bin(Sub, un(Gauss, x()), c(2.0))), 1.0, 2.0, Some(true)),
            (un(Square, bin(Add, un(Gauss, x()), c(1.0))), 1.0, 4.0, Some(true)),
            (bin(Div, c(2.0), un(Exp, x())), 0.0, inf, Some(true)),
            (bin(Div, c(-2.0), un(Exp, x())), -inf, 0.0, Some(false)),
            (bin(Div, c(1.0), un(Gauss, x())), 1.0, inf, Some(true)),
            (bin(Div, x(), x()), -inf, inf, None),
            (bin(Div, un(Exp, x()), x()), -inf, inf, None),
            (bin(Mul, un(Abs, x()), un(Gauss, y())), 0.0, inf, Some(true)),
            (bin(Mul, un(Gauss, x()), un(Gauss, y())), 0.0, 1.0, Some(true)),
            (bin(Mul, un(Exp, x()), c(-1.0)), -inf, 0.0, Some(false)),
            (bin(Sub, un(Gauss, x()), un(Gauss, y())), -1.0, 1.0, None),
            (bin(Sub, x(), x()), 0.0, 0.0, Some(false)),
            (un(Cube, c(-2.0)), -8.0, -8.0, Some(false)),
            (un(Cube, un(Exp, x())), 0.0, inf, Some(true)),
            (un(Cosh, x()), 1.0, inf, Some(true)),
            (un(Sqrt, un(Exp, x())), 0.0, inf, Some(true)),
            (un(Sqrt, c(-1.0)), -inf, inf, None),
            (un(Erf, x()), -1.0, 1.0, None),
            (un(Erfc, x()), 0.0, 2.0, Some(true)),
            (un(Step, x()), -1.0, 1.0, None),
            (un(Step, bin(Add, c(2.0), un(Gauss, x()))), -1.0, 1.0, None),
            (un(Sign, x()), -1.0, 1.0, None),
            (node(If, vec![x(), c(1.0), c(2.0)]), -inf, inf, None),
            (aggregate(AggKind::Mean, Some(0), 0.5), 0.5, 0.5, Some(true)),
            (constant(f64::NAN), -inf, inf, None),
            (un(Sinh, x()), -inf, inf, None),
            (un(Sinh, un(Gauss, x())), 0.0, 1.0f64.sinh().next_up(), Some(true)),
            (un(Sinh, c(0.5)), 0.5f64.sinh(), 0.5f64.sinh(), Some(true)),
            (un(Asinh, un(Exp, x())), 0.0, inf, Some(true)),
            (un(Asinh, un(Neg, un(Gauss, x()))), (-1.0f64).asinh().next_down(), 0.0, Some(false)),
            (un(Atanh, x()), -inf, inf, None),
            (un(Atanh, un(Gauss, x())), 0.0, inf, Some(true)),
            (un(Atanh, c(2.0)), -inf, inf, None),
            (un(Acosh, x()), 0.0, inf, Some(true)),
            (un(Acosh, un(Gauss, x())), 0.0, 0.0, Some(false)),
            (un(Acosh, c(0.5)), -inf, inf, None),
            (un(Ln, x()), -inf, inf, None),
            (un(Ln, un(Gauss, x())), -inf, 0.0, Some(false)),
            (un(Ln, bin(Add, c(1.0), un(Exp, x()))), 0.0, inf, Some(true)),
            (un(Ln, un(Neg, un(Gauss, x()))), -inf, inf, None),
            (un(Sin, x()), -1.0, 1.0, None),
            (bin(Add, un(Sin, x()), c(2.0)), 1.0, 3.0, Some(true)),
            (un(Sin, c(1.0)), 1.0f64.sin(), 1.0f64.sin(), Some(true)),
            (un(Cos, x()), -1.0, 1.0, None),
            (bin(Sub, un(Cos, x()), c(1.0)), -2.0, 0.0, Some(false)),
            (un(Cos, c(0.0)), 1.0, 1.0, Some(true)),
            (bin(Atan2, x(), y()), -pi, pi, None),
            (bin(Add, bin(Atan2, x(), y()), c(4.0)), 4.0 - pi, 4.0 + pi, Some(true)),
        ];
        assert!(cases.len() >= 25);
        for (tree, lo, hi, fixed) in &cases {
            range_is(tree, *lo, *hi);
            assert_eq!(fixed_position(tree, 0.0), *fixed, "{:?}", tree.op);
        }
    }

    /// #848: a test before the constant fit may only claim what holds for every
    /// value of the constants.
    #[test]
    fn fixed_position_for_any_constants_leaves_the_constants_free() {
        use Op::*;
        let x = || input(0);
        let c = constant;
        // 0.461 + abs(x): fixed long with its constant, selective once the fit moves it.
        let shifted = bin(Add, c(0.461), un(Abs, x()));
        assert_eq!(fixed_position(&shifted, 0.0), Some(true));
        assert_eq!(fixed_position_for_any_constants(&shifted, 0.0), None);
        // The constant inside the argument cannot change the range.
        let g = un(Gauss, bin(Mul, c(3.0), x()));
        assert_eq!(fixed_position_for_any_constants(&g, 0.0), Some(true));
        assert_eq!(fixed_position_for_any_constants(&un(Exp, bin(Mul, c(2.0), x())), 0.0), Some(true));
        assert_eq!(fixed_position_for_any_constants(&bin(Mul, c(2.0), un(Gauss, x())), 0.0), None);
        assert_eq!(fixed_position_for_any_constants(&bin(Div, c(2.0), un(Exp, x())), 0.0), None);
        let family = bin(Add, c(-15.508), un(Exp, un(Abs, bin(Mul, c(12.1686), bin(Add, c(0.0023), x())))));
        assert_eq!(fixed_position_for_any_constants(&family, 0.0), None);
        // A tree with no constant is judged as before.
        assert_eq!(fixed_position_for_any_constants(&un(Gauss, x()), 0.0), Some(true));
        assert_eq!(fixed_position_for_any_constants(&x(), 0.0), None);
    }

    /// #848: the threshold moves the boundary: `gauss(x)` is always long at 0,
    /// decided by the inputs at 1e-30 (underflow cannot flip it) and always
    /// flat at 1.
    #[test]
    fn fixed_position_depends_on_the_threshold() {
        let g = un(Op::Gauss, input(0));
        assert_eq!(fixed_position(&g, 0.0), Some(true));
        assert_eq!(fixed_position(&g, 1e-30), None);
        assert_eq!(fixed_position(&g, 1.0), Some(false));
        let shifted = bin(Op::Add, un(Op::Tanh, input(0)), constant(2.0));
        assert_eq!(fixed_position(&shifted, 0.5), Some(true));
        assert_eq!(fixed_position(&shifted, 1.0), Some(true));
        assert_eq!(fixed_position(&shifted, 1.5), None);
    }

    /// #848: a property check, not a proof: where the test claims a position,
    /// every finite value of random trees agrees with it on rows that include
    /// zero, tiny and huge magnitudes (underflow and overflow), over the pilot
    /// operators, the operators with their own range rules and aggregates.
    #[test]
    fn fixed_position_property_check_on_random_trees() {
        use Op::*;
        let ops = [
            Add, Sub, Mul, Div, Abs, Exp, Square, Tanh, Logistic, Gauss, Neg, Sqrt, Cube, Cosh, Erf, Erfc, Step,
            Sign, Agg(AggKind::Mean), Agg(AggKind::Std), Agg(AggKind::Median),
        ];
        let sample = crate::data::Sample {
            x: (0..32).map(|i| vec![(i as f64) * 0.25 - 4.0, ((i * 7) % 32) as f64 * 0.1 - 1.0]).collect(),
            y: (0..32).map(|i| i as f64).collect(),
            w: Vec::new(),
            ys: Vec::new(),
            pairs: None,
        };
        let aggs = AggTable::from_sample(&sample);
        let mut rng = Mt::new(848);
        let mut rows: Vec<[f64; 2]> = (0..16)
            .map(|_| [rng.range(-3.0, 3.0), rng.range(-3.0, 3.0)])
            .collect();
        let extreme = [
            0.0, 1e-300, -1e-300, 1e-12, -1e-12, 1e-8, 1e3, -1e3, 700.0, -700.0, 1e6, 1e150, -1e150, f64::MAX,
        ];
        for a in extreme {
            for b in extreme {
                rows.push([a, b]);
            }
        }
        let names = ["x".to_string(), "y".to_string()];
        let thresholds = [0.0, 1e-30, 0.5];
        let (mut long, mut flat) = (0usize, 0usize);
        for i in 0..100_000usize {
            let tree = random_tree_with(&mut rng, 2, &ops, 1 + i % 5, Some(&aggs));
            let t = thresholds[i % thresholds.len()];
            let Some(fixed) = fixed_position(&tree, t) else { continue };
            if fixed {
                long += 1;
            } else {
                flat += 1;
            }
            for row in &rows {
                let v = eval(&tree, row);
                if !v.is_finite() {
                    continue;
                }
                if fixed {
                    assert!(v >= t, "long claim broken: {v} < {t} at {row:?} for {}", to_string_exact(&tree, &names));
                } else {
                    assert!(v <= t, "flat claim broken: {v} > {t} at {row:?} for {}", to_string_exact(&tree, &names));
                }
            }
        }
        assert!(long >= 500 && flat >= 500, "the test claims too few trees: {long} long, {flat} flat");
    }

    /// An argument tree with an end near a domain edge of `sinh`, `asinh`, `atanh`, `acosh`,
    /// `ln`, `sin`, `cos` or `atan2`: a point, a closed interval, a half-line or the line.
    fn random_argument(rng: &mut Mt) -> Node {
        use Op::*;
        let edges = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 2.0, 268_435_456.0, -0.448_037_633_957_535_3];
        let end = |rng: &mut Mt| -> f64 {
            match rng.usize_below(4) {
                0 => *rng.pick(&edges),
                1 => {
                    let mut v = *rng.pick(&edges);
                    for _ in 0..1 + rng.usize_below(4) {
                        v = if rng.bool(0.5) { v.next_up() } else { v.next_down() };
                    }
                    v
                }
                2 => rng.range(-3.0, 3.0),
                _ => {
                    let m = 10f64.powf(rng.range(-300.0, 300.0));
                    if rng.bool(0.5) { m } else { -m }
                }
            }
        };
        let p = end(rng);
        match rng.usize_below(5) {
            0 => constant(p),
            1 => {
                let q = end(rng);
                let (lo, hi) = if p <= q { (p, q) } else { (q, p) };
                bin(Add, constant(lo), bin(Mul, constant(hi - lo), un(Logistic, input(0))))
            }
            2 => bin(Add, constant(p), un(Exp, input(0))),
            3 => bin(Sub, constant(p), un(Exp, input(0))),
            _ => input(0),
        }
    }

    /// Values inside `r`: each finite end and the four values after it toward the other end,
    /// then random values over the whole range.
    fn values_in(rng: &mut Mt, r: OutputRange) -> Vec<f64> {
        values_near_ends(rng, r, 4)
    }

    /// Values inside `r`: each finite end and the `next` values after it toward the other end,
    /// then random values over the whole range.
    fn values_near_ends(rng: &mut Mt, r: OutputRange, next: usize) -> Vec<f64> {
        let mut out = Vec::new();
        for (end, step) in [(r.lo, f64::next_up as fn(f64) -> f64), (r.hi, f64::next_down)] {
            let mut v = end;
            for _ in 0..=next {
                if !(v.is_finite() && r.lo <= v && v <= r.hi) {
                    break;
                }
                out.push(v);
                v = step(v);
            }
        }
        for _ in 0..8 {
            let m = 10f64.powf(rng.range(-300.0, 300.0));
            let v = match (r.lo.is_finite(), r.hi.is_finite()) {
                (true, true) => r.lo + (r.hi - r.lo) * rng.next_f64(),
                (true, false) => r.lo + m,
                (false, true) => r.hi - m,
                (false, false) => if rng.bool(0.5) { m } else { -m },
            };
            if v >= r.lo && v <= r.hi {
                out.push(v);
            }
        }
        out
    }

    /// #1640: every finite value of the operators with monotone and bounded range rules lies
    /// inside the range the rule gives, for argument values inside the argument range: the
    /// ends, the ulps next to them and random values. The draws include argument ends where
    /// the f64 functions fall: `acosh` at 2^28 and `atanh` after a negative end.
    #[test]
    fn output_range_holds_every_value_of_the_monotone_and_bounded_operators() {
        use Op::*;
        let two28 = 268_435_456.0f64;
        assert!(two28.next_down().acosh() > two28.acosh(), "f64::acosh rises at 2^28");
        let ops = [Sinh, Asinh, Atanh, Acosh, Ln, Sin, Cos, Atan2];
        let mut rng = Mt::new(1640);
        let mut finite = [0usize; 8];
        let mut bounded = [0usize; 8];
        let mut bad: Vec<String> = Vec::new();
        let names = ["x".to_string()];
        let lo = -0.448_037_633_957_535_3;
        let pinned = [(1.0, two28 - 1.0), (two28.next_down(), 1.0), (lo, -lo)];
        for i in 0..8000usize {
            let a = match pinned.get(i) {
                Some(&(p, w)) => bin(Add, constant(p), bin(Mul, constant(w), un(Logistic, input(0)))),
                None => random_argument(&mut rng),
            };
            let b = random_argument(&mut rng);
            let (ra, rb) = (output_range(&a), output_range(&b));
            let (va, vb) = (values_in(&mut rng, ra), values_in(&mut rng, rb));
            for (k, &op) in ops.iter().enumerate() {
                let tree = if op == Atan2 { bin(op, a.clone(), b.clone()) } else { un(op, a.clone()) };
                let r = output_range(&tree);
                if r.lo.is_finite() || r.hi.is_finite() {
                    bounded[k] += 1;
                }
                let pairs: Vec<(f64, f64)> = if op == Atan2 {
                    va.iter().flat_map(|&s| vb.iter().map(move |&t| (s, t))).collect()
                } else {
                    va.iter().map(|&s| (s, 0.0)).collect()
                };
                for (s, t) in pairs {
                    let point = if op == Atan2 { bin(op, constant(s), constant(t)) } else { un(op, constant(s)) };
                    let v = eval(&point, &[]);
                    if !v.is_finite() {
                        continue;
                    }
                    finite[k] += 1;
                    if !(r.lo <= v && v <= r.hi) && bad.len() < 20 {
                        bad.push(format!(
                            "{}: {v:e} outside [{:e}, {:e}] at argument {s:e}, {t:e}",
                            to_string_exact(&tree, &names),
                            r.lo,
                            r.hi
                        ));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "values outside the range: {bad:#?}");
        for (k, op) in ops.iter().enumerate() {
            assert!(finite[k] >= 10_000, "{op:?}: only {} finite values", finite[k]);
            assert!(bounded[k] >= 1000, "{op:?}: only {} ranges with a finite end", bounded[k]);
        }
    }

    /// #1640: the lower end of `atanh` over a negative argument range holds the neighbouring
    /// arguments where `f64::atanh` falls below its value at the end.
    #[test]
    fn atanh_range_holds_the_neighbours_of_a_negative_end() {
        use Op::*;
        let lo = -0.448_037_633_957_535_3f64;
        let mut above = std::iter::successors(Some(lo.next_up()), |v| Some(v.next_up())).take(16);
        assert!(above.any(|v| v.atanh() < lo.atanh()), "f64::atanh rises after {lo:e}");
        let tree = un(Atanh, bin(Mul, constant(-lo), bin(Sub, un(Gauss, input(0)), constant(1.0))));
        let r = output_range(&tree);
        assert_eq!(output_range(&tree.kids[0]), OutputRange { lo, hi: 0.0 });
        let mut v = lo;
        for _ in 0..64 {
            assert!(r.lo <= v.atanh(), "atanh({v:e}) = {:e} below {:e}", v.atanh(), r.lo);
            v = v.next_up();
        }
        assert!(r.lo > lo.atanh() - 1e-15 && r.hi == 0.0, "{r:?}");
    }

    /// #1640: `f64::atanh` is `0.5 * ln_1p(2v / (1 - v))`, the formula the bound for a
    /// negative argument end follows.
    #[test]
    fn atanh_is_the_ln_1p_formula() {
        let mut rng = Mt::new(1640);
        for _ in 0..100_000 {
            let v = rng.range(-1.0, 1.0);
            let w = 10f64.powf(rng.range(-300.0, 0.0)) * if rng.bool(0.5) { 1.0 } else { -1.0 };
            for v in [v, w] {
                assert_eq!(v.atanh().to_bits(), (0.5 * ((2.0 * v) / (1.0 - v)).ln_1p()).to_bits(), "{v:e}");
            }
        }
    }

    /// #1640: the property check of `fixed_position` over random trees of the operators with
    /// monotone and bounded range rules: where the test claims a position, every finite value on
    /// rows that include zero, tiny and huge magnitudes agrees with it.
    #[test]
    fn fixed_position_property_check_with_the_monotone_and_bounded_operators() {
        use Op::*;
        let ranged = [Sinh, Asinh, Atanh, Acosh, Ln, Sin, Cos, Atan2];
        let ops = [
            Add, Sub, Mul, Div, Neg, Abs, Square, Exp, Gauss, Sqrt, Sinh, Asinh, Atanh, Acosh, Ln, Sin, Cos, Atan2,
        ];
        fn has(n: &Node, ops: &[Op]) -> bool {
            ops.contains(&n.op) || n.kids.iter().any(|k| has(k, ops))
        }
        let mut rng = Mt::new(1640);
        let mut rows: Vec<[f64; 2]> = (0..16).map(|_| [rng.range(-3.0, 3.0), rng.range(-3.0, 3.0)]).collect();
        let extreme = [
            0.0, 1e-300, -1e-300, 1e-12, -1e-12, 0.5, -0.5, 1.0, -1.0, 2.0, 1e3, -1e3, 700.0, 1e150, -1e150, f64::MAX,
        ];
        for a in extreme {
            for b in extreme {
                rows.push([a, b]);
            }
        }
        let names = ["x".to_string(), "y".to_string()];
        let thresholds = [0.0, 1e-30, 0.5, -0.5, 1.0];
        let (mut long, mut flat) = (0usize, 0usize);
        for i in 0..100_000usize {
            let tree = random_tree_with(&mut rng, 2, &ops, 1 + i % 5, None);
            let t = thresholds[i % thresholds.len()];
            let Some(fixed) = fixed_position(&tree, t) else { continue };
            if !has(&tree, &ranged) {
                continue;
            }
            if fixed {
                long += 1;
            } else {
                flat += 1;
            }
            for row in &rows {
                let v = eval(&tree, row);
                if !v.is_finite() {
                    continue;
                }
                if fixed {
                    assert!(v >= t, "long claim broken: {v} < {t} at {row:?} for {}", to_string_exact(&tree, &names));
                } else {
                    assert!(v <= t, "flat claim broken: {v} > {t} at {row:?} for {}", to_string_exact(&tree, &names));
                }
            }
        }
        assert!(long >= 500 && flat >= 500, "the test claims too few trees: {long} long, {flat} flat");
    }

    /// An argument tree whose range ends lie near an argument where the crate's `erf` or `erfc`
    /// changes branch or leaves a value it holds on an interval: `sqrt(1.5)` (series to continued
    /// fraction), the first arguments where `erf` reaches 1, `erfc` reaches 2 and `erfc` reaches
    /// 0, the last ones where `erf` is 0 and `erfc` is 1, and a fall of `erf` near 1.34e-6. A
    /// point or a closed interval.
    fn argument_near_erf_edges(rng: &mut Mt) -> Node {
        use Op::*;
        let edges = [
            1.5f64.sqrt(),
            5.921_587_195_794_507,
            -5.863_584_748_755_168,
            27.226_035_834_270_63,
            1.571_727_784_702_628_5e-162,
            4.919_547_688_402_074e-17,
            -1.475_864_306_520_619e-16,
            1.341_104_507_446_289e-6,
        ];
        let end = |rng: &mut Mt| -> f64 {
            let e = *rng.pick(&edges) * if rng.bool(0.5) { 1.0 } else { -1.0 };
            if rng.bool(0.5) {
                e * (1.0 + 1e-9 * rng.range(-1.0, 1.0))
            } else {
                let mut v = e;
                for _ in 0..rng.usize_below(64) {
                    v = if rng.bool(0.5) { v.next_up() } else { v.next_down() };
                }
                v
            }
        };
        let p = end(rng);
        if rng.bool(0.25) {
            return constant(p);
        }
        let q = if rng.bool(0.5) { end(rng) } else { p * (1.0 + 1e-9 * rng.range(-1.0, 1.0)) };
        let (lo, hi) = if p <= q { (p, q) } else { (q, p) };
        bin(Add, constant(lo), bin(Mul, constant(hi - lo), un(Logistic, input(0))))
    }

    /// `v` without repeated values (bit for bit), so a one-point range counts once.
    fn distinct(mut v: Vec<f64>) -> Vec<f64> {
        v.sort_by(f64::total_cmp);
        v.dedup_by(|x, y| x.to_bits() == y.to_bits());
        v
    }

    /// A quotient of two constants: `scale * (1 + u)` over `1 + 9 * u`, each with a random sign.
    fn constant_quotient(rng: &mut Mt, scales: &[f64]) -> Node {
        let s = *rng.pick(scales);
        let a = s * (1.0 + rng.next_f64()) * if rng.bool(0.5) { 1.0 } else { -1.0 };
        let b = (1.0 + 9.0 * rng.next_f64()) * if rng.bool(0.5) { 1.0 } else { -1.0 };
        bin(Op::Div, constant(a), constant(b))
    }

    /// #1646: every finite value of `a / b`, `erf(a)` and `erfc(a)` lies inside the range the rule
    /// gives, for argument values inside the argument ranges: the ends, the 8 values next to each
    /// end, random values, arguments near the branch and saturation points of `erf` and `erfc`,
    /// and quotients of two constants.
    #[test]
    fn output_range_holds_every_value_of_div_erf_and_erfc() {
        use Op::*;
        let inf = f64::INFINITY;
        assert_eq!([erf(-inf), erf(inf), erfc(inf), erfc(-inf)], [-1.0, 1.0, 0.0, 2.0]);
        let (s, t) = (1.224_744_871_393_565_4f64, 1.224_744_871_408_243_2f64);
        assert!(erf(s) > erf(s.next_up()), "erf rises after {s:e}");
        assert!(erfc(t) < erfc(t.next_up()), "erfc falls after {t:e}");
        let ops = [Div, Erf, Erfc];
        let scales = [1.0, 1e-310, 1e-300, 1e-3, 1e3, 1e14, 1e300];
        let mut rng = Mt::new(1646);
        let mut finite = [0usize; 3];
        let mut narrower = [0usize; 3];
        let mut outside = [0usize; 3];
        let mut bad: Vec<String> = Vec::new();
        let names = ["x".to_string()];
        for i in 0..6000usize {
            let (a, b) = match i % 3 {
                0 => (random_argument(&mut rng), random_argument(&mut rng)),
                1 => (argument_near_erf_edges(&mut rng), random_argument(&mut rng)),
                _ => {
                    let q = constant_quotient(&mut rng, &scales);
                    (q.kids[0].clone(), q.kids[1].clone())
                }
            };
            let (ra, rb) = (output_range(&a), output_range(&b));
            let (va, vb) = (values_near_ends(&mut rng, ra, 8), values_near_ends(&mut rng, rb, 8));
            let (va, vb) = (distinct(va), distinct(vb));
            for (k, &op) in ops.iter().enumerate() {
                let (tree, image) = if op == Div {
                    (bin(op, a.clone(), b.clone()), output_range(&bin(op, input(0), input(0))))
                } else {
                    (un(op, a.clone()), output_range(&un(op, input(0))))
                };
                let r = output_range(&tree);
                if r.lo > image.lo || r.hi < image.hi {
                    narrower[k] += 1;
                }
                let pairs: Vec<(f64, f64)> = if op == Div {
                    va.iter().flat_map(|&s| vb.iter().map(move |&t| (s, t))).collect()
                } else {
                    va.iter().map(|&s| (s, 0.0)).collect()
                };
                for (s, t) in pairs {
                    let point = if op == Div { bin(op, constant(s), constant(t)) } else { un(op, constant(s)) };
                    let v = eval(&point, &[]);
                    if !v.is_finite() {
                        continue;
                    }
                    finite[k] += 1;
                    if !(r.lo <= v && v <= r.hi) {
                        outside[k] += 1;
                        if outside[k] <= 6 {
                            bad.push(format!(
                                "{}: {v:e} outside [{:e}, {:e}] at argument {s:e}, {t:e}",
                                to_string_exact(&tree, &names),
                                r.lo,
                                r.hi
                            ));
                        }
                    }
                }
            }
        }
        assert!(bad.is_empty(), "values outside the range, per operator {ops:?}: {outside:?}: {bad:#?}");
        for (k, op) in ops.iter().enumerate() {
            assert!(finite[k] >= 10_000, "{op:?}: only {} finite values", finite[k]);
            assert!(narrower[k] >= 1000, "{op:?}: only {} ranges narrower than the whole image", narrower[k]);
        }
    }

    /// #1646: `eval` divides, so the range of a quotient of two constants is that quotient,
    /// rounded once.
    #[test]
    fn div_constant_quotient_is_inside_its_range() {
        let tree = bin(Op::Div, constant(1.5000000000000002), constant(3.0));
        let v = eval(&tree, &[]);
        assert_eq!(v, 0.5000000000000001);
        let r = output_range(&tree);
        assert!(r.lo <= v && v <= r.hi, "{v:e} outside {r:?}");
        assert_eq!(r, OutputRange { lo: v, hi: v });
        assert_ne!(fixed_position(&tree, 0.5), Some(false));
    }

    /// #1646: for `op(child)` with `op` in `sinh`, `asinh`, `atanh`, `acosh`, `ln`, `sin`, `cos`,
    /// `exp` and `tanh`, and `child` a quotient of two constants up to about 2e14 or `erf` or
    /// `erfc` of a constant or of a random argument, every finite `eval` value the test draws
    /// lies inside the range of `op(child)`. `fixed_position` claims no position that a value
    /// contradicts.
    #[test]
    fn output_range_holds_over_div_erf_and_erfc_children() {
        use Op::*;
        let names = ["x".to_string()];
        let mut bad: Vec<String> = Vec::new();
        let sin_case = un(Sin, bin(Div, constant(1.929_780_330_508_947_5e14), constant(2.712_708_628_270_775)));
        assert!(eval(&sin_case, &[]) > 0.5);
        if fixed_position(&sin_case, 0.5) == Some(false) {
            let text = to_string_exact(&sin_case, &names);
            bad.push(format!("{text}: Some(false) at 0.5 from {:?}", output_range(&sin_case)));
        }
        let ops = [Sinh, Asinh, Atanh, Acosh, Ln, Sin, Cos, Exp, Tanh];
        let thresholds = [0.0, 1e-30, 0.5, -0.5, 1.0];
        let scales = [1e-3, 0.1, 0.4, 1.0, 1e3, 1e14];
        let mut rng = Mt::new(1646);
        let mut finite = [0usize; 9];
        let mut failed = [0usize; 9];
        for i in 0..12_000usize {
            let (child, points) = if i % 3 == 0 {
                let q = constant_quotient(&mut rng, &scales);
                (q.clone(), vec![q])
            } else {
                let f = if i % 3 == 1 { Erf } else { Erfc };
                let a = if rng.bool(0.5) { argument_near_erf_edges(&mut rng) } else { random_argument(&mut rng) };
                let values = distinct(values_near_ends(&mut rng, output_range(&a), 8));
                let points = values.into_iter().map(|s| un(f, constant(s))).collect();
                (un(f, a), points)
            };
            for (k, &op) in ops.iter().enumerate() {
                let tree = un(op, child.clone());
                let r = output_range(&tree);
                let claims = thresholds.map(|t| fixed_position(&tree, t));
                for p in &points {
                    let v = eval(&un(op, p.clone()), &[]);
                    if !v.is_finite() {
                        continue;
                    }
                    finite[k] += 1;
                    let text = || format!("{} at {}", to_string_exact(&tree, &names), to_string_exact(p, &names));
                    if !(r.lo <= v && v <= r.hi) {
                        failed[k] += 1;
                        if failed[k] <= 4 {
                            bad.push(format!("{}: {v:e} outside [{:e}, {:e}]", text(), r.lo, r.hi));
                        }
                    }
                    for (&t, &claim) in thresholds.iter().zip(&claims) {
                        let broken = match claim {
                            Some(true) => v < t,
                            Some(false) => v > t,
                            None => false,
                        };
                        if broken {
                            failed[k] += 1;
                            if failed[k] <= 4 {
                                bad.push(format!("{}: {claim:?} at {t:e} broken by {v:e}", text()));
                            }
                        }
                    }
                }
            }
        }
        assert!(bad.is_empty(), "values outside the range or against a claim, per operator {ops:?}: {failed:?} {bad:#?}");
        for (k, op) in ops.iter().enumerate() {
            assert!(finite[k] >= 10_000, "{op:?}: only {} finite values", finite[k]);
        }
    }

    /// #1646: an end of an `erf` or `erfc` range at a value the function holds on a whole
    /// interval stays at that value (`erf` -1, 0 and 1, `erfc` 0, 1 and 2), and the ends of
    /// both stay inside the image of the function.
    #[test]
    fn erf_and_erfc_ranges_keep_held_values_and_stay_inside_the_image() {
        use Op::*;
        let (x, c) = (|| input(0), constant);
        assert_eq!([erf(-6.0), erf(6.0), erfc(1e-17), erfc(28.0), erfc(-6.0)], [-1.0, 1.0, 1.0, 0.0, 2.0]);
        assert!(erf(5.5) < 1.0 && erf(-5.5) > -1.0 && erfc(1e-16) < 1.0 && erfc(-5.5) < 2.0);
        let above = |v: f64| bin(Add, c(v), un(Exp, x()));
        let below = |v: f64| bin(Sub, c(v), un(Exp, x()));
        range_is(&un(Erf, below(-6.0)), -1.0, -1.0);
        range_is(&un(Erf, un(Exp, x())), 0.0, 1.0);
        range_is(&un(Erf, above(6.0)), 1.0, 1.0);
        range_is(&un(Erfc, above(28.0)), 0.0, 0.0);
        range_is(&un(Erfc, bin(Mul, c(1e-17), un(Logistic, x()))), 1.0, 1.0);
        range_is(&un(Erfc, below(-6.0)), 2.0, 2.0);
        range_is(&un(Erf, below(5.5)), -1.0, 1.0);
        range_is(&un(Erf, above(-5.5)), -1.0, 1.0);
        range_is(&un(Erfc, above(-5.5)), 0.0, 2.0);
        range_is(&un(Erfc, above(1e-16)), 0.0, 1.0);
    }

    /// #1646: a one-point argument range of `erf` or `erfc` gives the one point the function
    /// returns, and the corner quotient `inf / inf` of two infinite constants counts as 0.
    #[test]
    fn one_point_arguments_give_one_point_ranges_and_inf_over_inf_counts_as_zero() {
        use Op::*;
        range_is(&un(Erf, constant(0.5)), erf(0.5), erf(0.5));
        range_is(&un(Erfc, constant(0.5)), erfc(0.5), erfc(0.5));
        range_is(&bin(Div, constant(f64::INFINITY), constant(f64::INFINITY)), 0.0, 0.0);
    }

    /// #1646: `erfc` rises between two neighbouring arguments near `sqrt(1.5)`, the largest
    /// step of a scan there. The range over the two arguments holds both values, and the margin
    /// of an `erf` or `erfc` range is at least 1.7 times the step.
    #[test]
    fn erfc_range_margin_covers_the_rise_between_neighbouring_arguments() {
        use Op::*;
        let lower = f64::from_bits(0x3ff3_988e_2262_bffa);
        let upper = lower.next_up();
        let (low, high) = (erfc(lower), erfc(upper));
        assert!(low < high);
        let step = (high - low) / low;
        assert!(ERF_RANGE_MARGIN >= 1.7 * step, "margin {ERF_RANGE_MARGIN:e} against a step of {step:e}");
        let argument = bin(Add, constant(lower), bin(Mul, constant(upper - lower), un(Logistic, input(0))));
        range_is(&argument, lower, upper);
        let r = output_range(&un(Erfc, argument));
        assert!(r.lo <= low && high <= r.hi, "{r:?} misses {low:e} or {high:e}");
    }

    /// #1648: `eval` gives `+inf` for an `exp` argument above 700, so `1 / exp(700.5)` is 0 and
    /// the range of `exp(700.5)` is the one point `+inf`.
    #[test]
    fn exp_range_follows_the_cut_at_700() {
        use Op::*;
        let inf = f64::INFINITY;
        let tree = bin(Div, constant(1.0), un(Exp, constant(700.5)));
        assert_eq!(eval(&tree, &[]), 0.0);
        range_is(&tree, 0.0, 0.0);
        assert_eq!(fixed_position(&tree, 0.0), Some(false));
        let above = un(Exp, constant(700.5));
        assert_eq!(eval(&above, &[]), inf);
        range_is(&above, inf, inf);
    }

    /// #1648: `1 / exp(699.5 + logistic(x))` is 0 at x = 10 and positive at x = -10, so
    /// `fixed_position` at threshold 0 gives no answer.
    #[test]
    fn fixed_position_of_one_over_exp_of_699_5_plus_logistic_is_none_at_0() {
        use Op::*;
        let argument = bin(Add, constant(699.5), un(Logistic, input(0)));
        let tree = bin(Div, constant(1.0), un(Exp, argument));
        assert_eq!(eval(&tree, &[10.0]), 0.0);
        assert!(eval(&tree, &[-10.0]) > 0.0);
        range_is(&tree, 0.0, 1.0 / 699.5f64.exp());
        assert_eq!(fixed_position(&tree, 0.0), None);
    }

    /// #1648: the range and flags of `exp` where its argument range has an end at 700, above it
    /// or infinite, and of a sum, a quotient and a negation over `exp(700.5)`. A finite argument
    /// end above 700 sets `region`; an infinite end does not.
    #[test]
    fn exp_range_flags_at_the_edges_of_the_cut() {
        use Op::*;
        let (x, c) = (|| input(0), constant);
        let (t, f) = (true, false);
        let inf = f64::INFINITY;
        let e700 = 700.0f64.exp();
        let e699 = 699.0f64.exp();
        let shifted = |v: f64| bin(Add, c(v), un(Logistic, x()));
        let rows: Vec<(Node, f64, f64, bool, bool, bool)> = vec![
            (un(Exp, c(700.0)), e700, e700, f, f, f),
            (un(Exp, c(700.0f64.next_up())), inf, inf, t, t, t),
            (un(Exp, c(701.0)), inf, inf, t, t, t),
            (un(Exp, shifted(699.0)), e699, e700, t, t, f),
            (un(Exp, shifted(700.0)), e700, inf, t, t, t),
            (un(Exp, bin(Sub, c(701.0), un(Exp, x()))), 0.0, inf, t, t, t),
            (un(Exp, x()), 0.0, inf, t, t, f),
            (un(Exp, bin(Add, c(700.5), x())), 0.0, inf, t, t, f),
            (bin(Div, c(1.0), bin(Add, un(Exp, c(700.5)), c(1.0))), 0.0, 0.0, f, f, t),
            (un(Exp, un(Neg, un(Exp, c(700.5)))), 0.0, 0.0, t, t, t),
        ];
        let names = ["x".to_string()];
        let mut bad: Vec<String> = Vec::new();
        for (tree, lo, hi, lo_open, hi_open, region) in &rows {
            let b = range_with(tree, false);
            let got = (b.range.lo, b.range.hi, b.lo_open, b.hi_open, b.region);
            if got != (*lo, *hi, *lo_open, *hi_open, *region) {
                bad.push(format!(
                    "{}: got {got:?}, want {:?}",
                    to_string_exact(tree, &names),
                    (lo, hi, lo_open, hi_open, region)
                ));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
        assert_eq!(eval(&un(Exp, c(700.0)), &[]), e700);
        assert_eq!(eval(&un(Exp, c(700.0f64.next_up())), &[]), inf);
        assert_eq!(eval(&rows[8].0, &[]), 0.0);
        assert_eq!(eval(&rows[9].0, &[]), 0.0);
    }

    /// #1660: an infinite `exp` argument end that comes from an input sets no region, so
    /// `fixed_position` at threshold 0 is long for `exp(x)` and for `1 / exp(a)` with `a` one of
    /// `x`, `x + 700.5`, `2 * x`, `-x`, and none at threshold 1e-30. The `eval` rows beside it
    /// are the inputs where those trees are not positive: underflow of `exp` below -745,
    /// overflow of `exp` above 700, and a denominator below 1e-12 (NaN).
    #[test]
    fn exp_with_an_infinite_argument_end_is_a_limit() {
        use Op::*;
        let x = || input(0);
        let one_over = |a: Node| bin(Div, constant(1.0), un(Exp, a));
        let trees = [
            ("1 / exp(x)", one_over(x())),
            ("1 / exp(x + 700.5)", one_over(bin(Add, x(), constant(700.5)))),
            ("1 / exp(2 * x)", one_over(bin(Mul, constant(2.0), x()))),
            ("1 / exp(-x)", one_over(un(Neg, x()))),
            ("exp(x)", un(Exp, x())),
        ];
        for (name, tree) in &trees {
            assert_eq!(fixed_position(tree, 0.0), Some(true), "{name} at threshold 0");
            assert_eq!(fixed_position(tree, 1e-30), None, "{name} at threshold 1e-30");
        }
        let at = |tree: &Node, v: f64| eval(tree, &[v]);
        assert_eq!(at(&trees[1].1, -1.0), 1.6255858439919856e-304);
        assert_eq!(at(&trees[1].1, 0.0), 0.0);
        assert_eq!(at(&trees[0].1, 700.0), 9.85967654375977e-305);
        assert_eq!(at(&trees[0].1, 700.5), 0.0);
        assert_eq!(at(&trees[4].1, -745.0), 5e-324);
        assert_eq!(at(&trees[4].1, -746.0), 0.0);
        assert!(at(&trees[0].1, -27.632).is_nan());
        assert!(at(&trees[0].1, -27.631).is_finite());
    }

    /// #1662: an `erf`, `erfc` or `tanh` whose finite argument end is past the point where `eval`
    /// gives the limit exactly has `region` set, so `fixed_position` gives no answer where the tree
    /// takes the threshold on part of the inputs. Each row is checked against `eval` on
    /// x = -4.000 to 4.000 in steps of 0.001: the `None` rows have inputs on the threshold, the
    /// controls are above it on all 8001. The last rows put the saturated end at the lower end of
    /// the argument range, through a negated argument.
    #[test]
    fn fixed_position_long_claim_over_a_finite_saturating_argument_has_no_threshold_value() {
        use Op::*;
        let (x, c) = (|| input(0), constant);
        let sine = |v: f64| bin(Add, c(v), un(Sin, x()));
        let negated = |v: f64| un(Neg, sine(v));
        let one_minus = |op: Op, a: Node| bin(Sub, c(1.0), un(op, a));
        let one_plus = |op: Op, a: Node| bin(Add, c(1.0), un(op, a));
        let mut rows: Vec<(String, Node, f64, bool)> = Vec::new();
        for v in [5.0, 5.5, 5.9, 6.0] {
            rows.push((format!("1 - erf({v} + sin(x))"), one_minus(Erf, sine(v)), 0.0, false));
        }
        for v in [19.0, 19.5] {
            rows.push((format!("1 - tanh({v} + sin(x))"), one_minus(Tanh, sine(v)), 0.0, false));
        }
        for v in [26.5, 27.0] {
            rows.push((format!("erfc({v} + sin(x))"), un(Erfc, sine(v)), 0.0, false));
        }
        rows.push(("2 - erf(5.5 + sin(x)) at 1".into(), bin(Sub, c(2.0), un(Erf, sine(5.5))), 1.0, false));
        for v in [5.5, 6.0] {
            rows.push((format!("1 + erf(-({v} + sin(x)))"), one_plus(Erf, negated(v)), 0.0, false));
        }
        rows.push(("1 + tanh(-(19.5 + sin(x)))".into(), one_plus(Tanh, negated(19.5)), 0.0, false));
        rows.push(("2 - erfc(-(5.5 + sin(x)))".into(), bin(Sub, c(2.0), un(Erfc, negated(5.5))), 0.0, false));
        rows.push(("1 - tanh(15.0 + sin(x))".into(), one_minus(Tanh, sine(15.0)), 0.0, true));
        rows.push(("erfc(26.0 + sin(x))".into(), un(Erfc, sine(26.0)), 0.0, true));
        rows.push(("2 - erf(5.5 + sin(x))".into(), bin(Sub, c(2.0), un(Erf, sine(5.5))), 0.0, true));
        let mut bad: Vec<String> = Vec::new();
        for (name, tree, threshold, control) in &rows {
            let (mut above, mut equal) = (0usize, 0usize);
            for i in -4000..=4000 {
                let v = eval(tree, &[i as f64 / 1000.0]);
                above += (v > *threshold) as usize;
                equal += (v == *threshold) as usize;
            }
            let claim = fixed_position(tree, *threshold);
            if *control {
                if claim != Some(true) || above != 8001 {
                    bad.push(format!("{name}: control, claim {claim:?}, above {above} of 8001"));
                }
            } else if claim.is_some() || equal == 0 {
                bad.push(format!("{name}: claim {claim:?}, {equal} inputs on the threshold"));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    /// #1662: an infinite argument end stays a limit of the real function, as for `gauss(x)`, so
    /// `fixed_position` at threshold 0 is long for `1 - erf(1000 * x)`, `erfc(1000 * x)` and
    /// `1 - tanh(1000 * x)`. `eval` of each is exactly 0 at x = 0.05, where the argument is 50.
    #[test]
    fn fixed_position_infinite_saturating_argument_keeps_the_open_end_convention() {
        use Op::*;
        let scaled = || bin(Mul, constant(1000.0), input(0));
        let rows = [
            ("1 - erf(1000 * x)", bin(Sub, constant(1.0), un(Erf, scaled()))),
            ("erfc(1000 * x)", un(Erfc, scaled())),
            ("1 - tanh(1000 * x)", bin(Sub, constant(1.0), un(Tanh, scaled()))),
        ];
        for (name, tree) in &rows {
            assert_eq!(fixed_position(tree, 0.0), Some(true), "{name} at threshold 0");
            assert_eq!(eval(tree, &[0.05]), 0.0, "{name} at x = 0.05");
        }
    }

    /// #1657: `gauss(g) / exp(c + logistic(x))` with a free `c`, where `g` is the input `y` or
    /// the input `x`. A `Some` from `fixed_position_for_any_constants` has to hold for every
    /// value of `c`, so the answer is `None` at thresholds 0 and 1e-30. The filled-in
    /// `fixed_position` at threshold 0 is not long for `c` from 699.1 to 700.5, and `eval` at
    /// `c` = 699.5 depends on `x`. With `g` = `x` the two operands share an input, which already
    /// gives `None` (#1642); with `g` = `y` only the `exp` rule can.
    #[test]
    fn any_constants_agrees_with_every_filled_in_constant_over_exp_of_constant_plus_logistic() {
        use Op::*;
        for numerator_input in [0, 1] {
            let tree = |c: f64| {
                let argument = bin(Add, constant(c), un(Logistic, input(0)));
                bin(Div, un(Gauss, input(numerator_input)), un(Exp, argument))
            };
            for threshold in [0.0, 1e-30] {
                for c in [-1.0, 0.0, 1.0, 699.0, 699.1, 699.5, 699.9, 700.0, 700.5] {
                    let got = fixed_position_for_any_constants(&tree(c), threshold);
                    assert_eq!(got, None, "gauss(input {numerator_input}), c = {c}, threshold {threshold}");
                }
            }
            for (c, filled_in) in [(699.1, None), (699.5, None), (699.9, None), (700.0, None), (700.5, Some(false))] {
                assert_eq!(fixed_position(&tree(c), 0.0), filled_in, "gauss(input {numerator_input}), c = {c}");
            }
            let t = tree(699.5);
            assert_eq!(eval(&t, &[0.0, 0.0]), 9.85967654375977e-305);
            assert_eq!(eval(&t, &[1.0, 0.0]), 0.0);
            assert!(eval(&t, &[-1.0, 0.0]) > 0.0);
        }
    }

    /// #1657: `exp` of an input, of an input scaled by a constant, and `abs(y) / exp(logistic(c))`
    /// (a constant in a finite argument) stay long for any constants at threshold 0. With the
    /// constants fixed, `abs(y) / exp(0 + x)` stays long.
    #[test]
    fn any_constants_keeps_exp_trees_without_a_free_cut_long_at_threshold_0() {
        use Op::*;
        let x = || input(0);
        assert_eq!(fixed_position_for_any_constants(&un(Exp, x()), 0.0), Some(true));
        assert_eq!(fixed_position_for_any_constants(&un(Exp, bin(Mul, constant(2.0), x())), 0.0), Some(true));
        assert_eq!(fixed_position_for_any_constants(&un(Abs, un(Exp, x())), 0.0), Some(true));
        let bounded = bin(Div, un(Abs, input(1)), un(Exp, un(Logistic, constant(0.0))));
        assert_eq!(fixed_position_for_any_constants(&bounded, 0.0), Some(true));
        let filled_in = bin(Div, un(Abs, input(1)), un(Exp, bin(Add, constant(0.0), x())));
        assert_eq!(fixed_position(&filled_in, 0.0), Some(true));
    }

    /// #1657: grid probe against `eval`. For the trees below, the constants -1 to 700.5 and the
    /// inputs x = -5.00, -4.99, ..., 5.00 (y = 0), a `Some` from `fixed_position_for_any_constants`
    /// at threshold 0 matches `eval` above or not above 0 at every grid point. A grid check, not a
    /// proof.
    #[test]
    fn any_constants_answer_matches_eval_on_a_grid_over_exp_of_constant_plus_input() {
        use Op::*;
        let cs = [-1.0, 0.0, 1.0, 699.0, 699.1, 699.5, 699.9, 700.0, 700.5];
        let shifted = |c: f64| bin(Add, constant(c), un(Logistic, input(0)));
        let builders: Vec<(&str, Box<dyn Fn(f64) -> Node>)> = vec![
            ("gauss(x) / exp(c + logistic(x))", Box::new(move |c| bin(Div, un(Gauss, input(0)), un(Exp, shifted(c))))),
            ("gauss(y) / exp(c + logistic(x))", Box::new(move |c| bin(Div, un(Gauss, input(1)), un(Exp, shifted(c))))),
            ("1 / exp(c + logistic(x))", Box::new(move |c| bin(Div, constant(1.0), un(Exp, shifted(c))))),
            ("gauss(x) * exp(c + logistic(x))", Box::new(move |c| bin(Mul, un(Gauss, input(0)), un(Exp, shifted(c))))),
            ("gauss(y) * exp(c + logistic(x))", Box::new(move |c| bin(Mul, un(Gauss, input(1)), un(Exp, shifted(c))))),
            ("exp(c + logistic(x))", Box::new(move |c| un(Exp, shifted(c)))),
            ("exp(2 * x)", Box::new(|_| un(Exp, bin(Mul, constant(2.0), input(0))))),
        ];
        let mut claims = Vec::new();
        for (name, build) in &builders {
            let Some(claim) = fixed_position_for_any_constants(&build(0.0), 0.0) else { continue };
            claims.push(*name);
            for c in cs {
                let t = build(c);
                for i in 0..=1000 {
                    let x = -5.0 + i as f64 * 0.01;
                    assert_eq!(eval(&t, &[x, 0.0]) > 0.0, claim, "{name}: c = {c}, x = {x}");
                }
            }
        }
        assert!(!claims.is_empty(), "no tree gave an answer");
    }

    /// #1648: an argument tree whose range is a point, a closed interval or a half-line. Each
    /// finite end is 699, 700, 700.5, 709.78 or 710, one of those moved by up to 8 ulps, or a
    /// random value between 698 and 711.
    fn exp_cut_argument(rng: &mut Mt) -> Node {
        use Op::*;
        let edges = [699.0, 700.0, 700.5, 709.78, 710.0];
        let end = |rng: &mut Mt| -> f64 {
            match rng.usize_below(3) {
                0 => *rng.pick(&edges),
                1 => {
                    let mut v = *rng.pick(&edges);
                    for _ in 0..1 + rng.usize_below(8) {
                        v = if rng.bool(0.5) { v.next_up() } else { v.next_down() };
                    }
                    v
                }
                _ => rng.range(698.0, 711.0),
            }
        };
        let p = end(rng);
        match rng.usize_below(5) {
            0 => constant(p),
            1 | 2 => {
                let q = end(rng);
                let (lo, hi) = if p <= q { (p, q) } else { (q, p) };
                bin(Add, constant(lo), bin(Mul, constant(hi - lo), un(Logistic, input(0))))
            }
            3 => bin(Add, constant(p), un(Exp, input(0))),
            _ => bin(Sub, constant(p), un(Exp, input(0))),
        }
    }

    /// #1648: each finite `eval` value drawn for `exp(a)`, `1 / exp(a)` and `1 / (exp(a) + 1)`
    /// lies inside the output range. The values of `a` lie inside its range: each finite end,
    /// the 8 values next to it and random values. `fixed_position` at 0, `1e-304`, `1e-300` and
    /// `1e300` claims no side that a drawn value contradicts, and where it says long at 0 over an
    /// argument range with two finite ends, each drawn finite value is above 0.
    #[test]
    fn output_range_holds_the_drawn_finite_values_of_exp_and_its_reciprocals_across_the_cut_at_700() {
        use Op::*;
        type Shape = fn(Node) -> Node;
        let shapes: [(&str, Shape); 3] = [
            ("exp(a)", |a| un(Exp, a)),
            ("1 / exp(a)", |a| bin(Div, constant(1.0), un(Exp, a))),
            ("1 / (exp(a) + 1)", |a| bin(Div, constant(1.0), bin(Add, un(Exp, a), constant(1.0)))),
        ];
        let thresholds = [0.0, 1e-304, 1e-300, 1e300];
        let names = ["x".to_string()];
        let mut rng = Mt::new(1648);
        let mut finite = [0usize; 3];
        let mut zeros = [0usize; 3];
        let mut cut = [0usize; 3];
        let mut strict = [0usize; 3];
        let mut bad: Vec<String> = Vec::new();
        for _ in 0..6000usize {
            let a = exp_cut_argument(&mut rng);
            let ra = output_range(&a);
            let values = distinct(values_near_ends(&mut rng, ra, 8));
            let finite_ends = ra.lo.is_finite() && ra.hi.is_finite();
            for (k, (name, shape)) in shapes.iter().enumerate() {
                let tree = shape(a.clone());
                let r = output_range(&tree);
                let claims = thresholds.map(|t| fixed_position(&tree, t));
                let long_at_zero = claims[0] == Some(true) && finite_ends;
                if ra.hi > 700.0 {
                    cut[k] += 1;
                }
                if long_at_zero {
                    strict[k] += 1;
                }
                for &s in &values {
                    let v = eval(&shape(constant(s)), &[]);
                    if !v.is_finite() {
                        continue;
                    }
                    finite[k] += 1;
                    if v == 0.0 {
                        zeros[k] += 1;
                    }
                    let mut broken = Vec::new();
                    if !(r.lo <= v && v <= r.hi) {
                        broken.push(format!("outside [{:e}, {:e}]", r.lo, r.hi));
                    }
                    for (&t, &claim) in thresholds.iter().zip(&claims) {
                        match claim {
                            Some(true) if v < t => broken.push(format!("long at {t:e}")),
                            Some(false) if v > t => broken.push(format!("flat at {t:e}")),
                            _ => {}
                        }
                    }
                    if long_at_zero && v <= 0.0 {
                        broken.push("long at 0 with a value at or below 0".to_string());
                    }
                    if !broken.is_empty() && bad.len() < 20 {
                        bad.push(format!(
                            "{name} over {}: {v:e} at {s:e}: {broken:?}",
                            to_string_exact(&a, &names)
                        ));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "values against the range or a claim: {bad:#?}");
        for (k, (name, _)) in shapes.iter().enumerate() {
            assert!(finite[k] >= 10_000, "{name}: only {} finite values", finite[k]);
            assert!(cut[k] >= 1000, "{name}: only {} argument ranges above 700", cut[k]);
            assert!(strict[k] >= 500, "{name}: only {} long claims at 0 over finite ends", strict[k]);
        }
        assert!(zeros[1] >= 1000 && zeros[2] >= 1000, "too few zero quotients: {zeros:?}");
    }

    /// A row of a plateau table: the tree, the threshold, an input row where the tree equals the
    /// threshold and an input row where it is above it.
    type PlateauRow = (Node, f64, [f64; 2], [f64; 2]);

    /// Trees that equal the threshold at one input row and exceed it at another.
    fn plateau_rows() -> Vec<PlateauRow> {
        use Op::*;
        let (x, y) = (|| input(0), || input(1));
        let c = constant;
        let (step_x, floor_x) = (|| un(Step, x()), || un(Floor, x()));
        let half_pi = std::f64::consts::FRAC_PI_2;
        let pi = std::f64::consts::PI;
        vec![
            (un(Abs, step_x()), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Square, step_x()), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Abs, floor_x()), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Sqrt, step_x()), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Abs, bin(Greater, x(), c(0.0))), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Abs, bin(Min, x(), c(0.0))), 0.0, [1.0, 0.0], [-1.0, 0.0]),
            (un(Abs, un(Sign, floor_x())), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Tanh, un(Abs, floor_x())), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (bin(Mul, un(Abs, step_x()), c(2.0)), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (bin(Sub, c(1.0), step_x()), 0.0, [1.0, 0.0], [-1.0, 0.0]),
            (bin(Add, c(1.0), un(Abs, step_x())), 1.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Cosh, step_x()), 1.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Exp, un(Abs, step_x())), 1.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Sign, x()), -1.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Abs, un(Ceil, x())), 0.0, [-0.5, 0.0], [0.5, 0.0]),
            (un(Abs, un(Round, x())), 0.0, [0.3, 0.0], [1.2, 0.0]),
            (un(Abs, bin(Max, x(), c(0.0))), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Abs, bin(Less, x(), c(0.0))), 0.0, [1.0, 0.0], [-1.0, 0.0]),
            (un(Abs, bin(LessOrEqual, x(), c(0.0))), 0.0, [1.0, 0.0], [-1.0, 0.0]),
            (un(Abs, bin(GreaterOrEqual, x(), c(0.0))), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Abs, bin(Equal, x(), c(1.0))), 0.0, [2.0, 0.0], [1.0, 0.0]),
            (un(Abs, bin(And, x(), y())), 0.0, [-1.0, 1.0], [1.0, 1.0]),
            (un(Abs, bin(Or, x(), y())), 0.0, [-1.0, -1.0], [1.0, -1.0]),
            (un(Abs, bin(Xor, x(), y())), 0.0, [1.0, 1.0], [1.0, -1.0]),
            (un(Abs, un(Not, x())), 0.0, [1.0, 0.0], [-1.0, 0.0]),
            (un(Abs, node(If, vec![x(), c(1.0), c(0.0)])), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Abs, un(Neg, floor_x())), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Abs, bin(Add, floor_x(), bin(Mul, y(), c(0.0)))), 0.0, [0.5, 1.0], [1.5, 1.0]),
            (un(Abs, bin(Sub, floor_x(), bin(Mul, y(), c(0.0)))), 0.0, [0.5, 1.0], [1.5, 1.0]),
            (un(Abs, bin(Mul, floor_x(), y())), 0.0, [0.5, 1.0], [1.5, 1.0]),
            (un(Abs, bin(Div, floor_x(), y())), 0.0, [0.5, 2.0], [1.5, 2.0]),
            (un(Sqrt, un(Abs, floor_x())), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Cube, un(Abs, floor_x())), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Sinh, un(Abs, floor_x())), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Asinh, un(Abs, floor_x())), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Atanh, un(Abs, bin(Mul, step_x(), c(0.5)))), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Acosh, bin(Add, c(1.0), un(Abs, step_x()))), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Ln, bin(Add, c(1.0), un(Abs, step_x()))), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (bin(Add, c(1.0), un(Sin, bin(Sub, un(Abs, step_x()), c(half_pi)))), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (bin(Add, c(1.0), un(Cos, bin(Add, un(Abs, step_x()), c(pi)))), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Abs, bin(Atan2, floor_x(), c(1.0))), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Erf, un(Abs, floor_x())), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (bin(Sub, c(1.0), un(Erfc, un(Abs, floor_x()))), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (bin(Sub, c(1.0), un(Gauss, step_x())), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Abs, bin(Sub, un(Logistic, step_x()), c(0.5))), 0.0, [-1.0, 0.0], [1.0, 0.0]),
            (un(Abs, bin(Mod, floor_x(), c(2.0))), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Abs, bin(Pow, floor_x(), c(2.0))), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Abs, un(Tan, floor_x())), 0.0, [0.5, 0.0], [1.5, 0.0]),
            (un(Abs, node(Between, vec![floor_x(), c(-1.0), c(1.0)])), 0.0, [0.5, 0.0], [1.5, 0.0]),
        ]
    }

    #[test]
    fn fixed_position_plateau_touch_is_not_fixed() {
        let names = ["x".to_string(), "y".to_string()];
        let rows = plateau_rows();
        assert!(rows.len() >= 14 + 12 + 20);
        let mut bad: Vec<String> = Vec::new();
        for (tree, t, at, above) in &rows {
            let text = to_string_exact(tree, &names);
            let (v_at, v_above) = (eval(tree, at), eval(tree, above));
            if v_at != *t || !(v_above > *t) {
                bad.push(format!("{text}: eval {v_at:e} at {at:?} and {v_above:e} at {above:?}, want {t:e} and above"));
            }
            for (entry, got) in [
                ("fixed_position", fixed_position(tree, *t)),
                ("fixed_position_for_any_constants", fixed_position_for_any_constants(tree, *t)),
            ] {
                if got.is_some() {
                    bad.push(format!("{text} at {t}: {entry} is {got:?}, want None"));
                }
            }
        }
        assert!(bad.is_empty(), "{} failures: {bad:#?}", bad.len());
    }

    #[test]
    fn fixed_position_custom_call_counts_as_a_plateau() {
        let names = ["x".to_string()];
        let defs = ["f0(a)=floor(a)", "f1(a)=floor(a)", "f2(a)=floor(a)", "f3(a)=floor(a)"].map(String::from);
        set_blocks(crate::parse::parse_blocks(&defs).unwrap());
        let mut got = Vec::new();
        for slot in [Op::Custom0, Op::Custom1, Op::Custom2, Op::Custom3] {
            let tree = un(Op::Abs, node(slot, vec![input(0)]));
            assert_eq!((eval(&tree, &[0.5]), eval(&tree, &[1.5])), (0.0, 1.0));
            let calls = (fixed_position(&tree, 0.0), fixed_position_for_any_constants(&tree, 0.0));
            got.push((to_string_exact(&tree, &names), calls));
        }
        set_blocks(Vec::new());
        for (text, calls) in got {
            assert_eq!(calls, (None, None), "{text}");
        }
    }

    #[test]
    fn fixed_position_isolated_touch_stays_fixed() {
        use Op::*;
        let (x, y, z) = (|| input(0), || input(1), || input(2));
        let c = constant;
        let names = ["x".to_string(), "y".to_string(), "z".to_string()];
        let long: Vec<Node> = vec![
            un(Abs, x()),
            un(Square, x()),
            un(Abs, un(Exp, x())),
            un(Gauss, un(Step, x())),
            un(Exp, un(Floor, x())),
            un(Abs, un(Require, x())),
            un(Abs, un(Constrain, x())),
            un(Abs, node(Between, vec![x(), y(), z()])),
            un(Abs, bin(Pow, x(), y())),
            un(Abs, bin(Mod, x(), y())),
            un(Abs, un(Tan, x())),
            un(Abs, bin(Atan2, x(), y())),
            un(Square, un(Sin, x())),
            un(Abs, un(Sinh, x())),
            un(Abs, bin(Sub, x(), y())),
        ];
        let mut bad: Vec<String> = Vec::new();
        for tree in &long {
            let text = to_string_exact(tree, &names);
            for (entry, got) in [
                ("fixed_position", fixed_position(tree, 0.0)),
                ("fixed_position_for_any_constants", fixed_position_for_any_constants(tree, 0.0)),
            ] {
                if got != Some(true) {
                    bad.push(format!("{text}: {entry} is {got:?}, want Some(true)"));
                }
            }
        }
        let flat = [(c(0.0), "0"), (un(Neg, un(Gauss, x())), "neg(gauss(x))")];
        assert_eq!(fixed_position(&flat[0].0, 0.0), Some(false), "{}", flat[0].1);
        for (tree, text) in &flat[1..] {
            for got in [fixed_position(tree, 0.0), fixed_position_for_any_constants(tree, 0.0)] {
                if got != Some(false) {
                    bad.push(format!("{text}: {got:?}, want Some(false)"));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn fixed_position_abs_sign_and_abs_floor_plus_y_are_none() {
        use Op::*;
        let (x, y) = (|| input(0), || input(1));
        let trees = [un(Abs, un(Sign, x())), un(Abs, bin(Add, un(Floor, x()), y()))];
        for tree in &trees {
            let text = to_string_exact(tree, &["x".to_string(), "y".to_string()]);
            assert_eq!(fixed_position(tree, 0.0), None, "{text}");
            assert_eq!(fixed_position_for_any_constants(tree, 0.0), None, "{text}");
        }
        assert_eq!(eval(&trees[0], &[0.0, 0.0]), 0.0);
        assert_eq!((eval(&trees[0], &[0.5, 0.0]), eval(&trees[0], &[-0.5, 0.0])), (1.0, 1.0));
        assert_eq!((eval(&trees[1], &[0.5, 0.0]), eval(&trees[1], &[0.5, 1.0])), (0.0, 1.0));
    }

    #[test]
    fn fixed_position_flat_claim_holds_where_a_plateau_sits_below() {
        use Op::*;
        let x = || input(0);
        let rows: Vec<(Node, f64)> = vec![
            (un(Neg, un(Abs, un(Step, x()))), 0.0),
            (un(Neg, un(Abs, un(Floor, x()))), 0.0),
            (un(Neg, un(Square, un(Step, x()))), 0.0),
            (un(Neg, un(Sqrt, un(Step, x()))), 0.0),
            (un(Neg, un(Cosh, un(Step, x()))), -1.0),
        ];
        let names = ["x".to_string()];
        for (tree, t) in &rows {
            let text = to_string_exact(tree, &names);
            assert_eq!(fixed_position(tree, *t), Some(false), "{text}");
            assert_eq!(fixed_position_for_any_constants(tree, *t), Some(false), "{text}");
            for v in [-1.0, 0.0, 0.5, 1.5, 2.5] {
                let value = eval(tree, &[v]);
                assert!(value <= *t, "{text} is {value} at {v}, above {t}");
            }
        }
    }

    /// The inputs that `n` reads outside aggregates and meta operators, bit `i % 64` for input `i`.
    fn input_bits(n: &Node) -> u64 {
        match n.op {
            Op::Input => 1u64 << (n.val as usize % 64),
            op if op.is_agg() || op.is_meta() => 0,
            _ => n.kids.iter().fold(0, |bits, k| bits | input_bits(k)),
        }
    }

    fn has_add_or_sub_over_a_shared_input(n: &Node) -> bool {
        (matches!(n.op, Op::Add | Op::Sub) && input_bits(&n.kids[0]) & input_bits(&n.kids[1]) != 0)
            || n.kids.iter().any(has_add_or_sub_over_a_shared_input)
    }

    #[test]
    fn fixed_position_long_claim_has_no_threshold_value_on_sampled_trees_with_a_region_operator_or_a_shared_input_add_or_sub()
    {
        use Op::*;
        // `erf` is not sampled: a long claim through an open argument end can still take the threshold value in
        // f64, because `erf` is exactly 1 or -1 for a large argument (#1662).
        let ops = [
            Add, Sub, Mul, Neg, Abs, Square, Tanh, Sqrt, Step, Sign, Floor, Ceil, Round, Min, Max, Greater, Less,
        ];
        let region = [Step, Sign, Floor, Ceil, Round, Min, Max, Greater, Less];
        fn has(n: &Node, ops: &[Op]) -> bool {
            ops.contains(&n.op) || n.kids.iter().any(|k| has(k, ops))
        }
        let mut rng = Mt::new(1641);
        let rows: Vec<[f64; 2]> = (0..16).map(|_| [rng.range(-3.0, 3.0), rng.range(-3.0, 3.0)]).collect();
        let names = ["x".to_string(), "y".to_string()];
        let thresholds = [0.0, 0.5, 1.0];
        let (mut seen_region, mut seen_shared_only, mut broken) = (0usize, 0usize, 0usize);
        let mut bad: Vec<String> = Vec::new();
        for i in 0..2_000_000usize {
            let tree = random_tree_with(&mut rng, 2, &ops, 1 + i % 5, None);
            let t = thresholds[i % thresholds.len()];
            if fixed_position(&tree, t) != Some(true) {
                continue;
            }
            let has_region = has(&tree, &region);
            if has_region {
                seen_region += 1;
            } else if has_add_or_sub_over_a_shared_input(&tree) {
                seen_shared_only += 1;
            } else {
                continue;
            }
            let hit = rows.iter().find(|row| {
                let v = eval(&tree, *row);
                v.is_finite() && v == t
            });
            if let Some(row) = hit {
                broken += 1;
                if bad.len() < 10 {
                    bad.push(format!("{} equals {t} at {row:?}", to_string_exact(&tree, &names)));
                }
            }
        }
        let seen = seen_region + seen_shared_only;
        assert!(broken == 0, "{broken} of {seen} long claims have a value on the threshold: {bad:#?}");
        assert!(seen_region >= 100, "only {seen_region} long claims over a tree with a region operator");
        assert!(seen_shared_only >= 100, "only {seen_shared_only} long claims over a shared-input add or sub alone");
    }

    /// Rows for the constant-operand tests: no row has an input at 0 or at a value that a tree of
    /// the tests maps to the threshold by rounding.
    fn constant_operand_rows() -> Vec<[f64; 2]> {
        let mut rows = Vec::new();
        for a in [-2.2, -1.31, -0.37, 0.37, 1.31, 2.2] {
            for b in [-2.2, -1.31, -0.37, 0.37, 1.31, 2.2] {
                rows.push([a, b]);
            }
        }
        rows
    }

    #[test]
    fn fixed_position_degenerate_constant_operand_is_not_fixed() {
        use Op::*;
        let (x, y) = (|| input(0), || input(1));
        let c = constant;
        let names = ["x".to_string(), "y".to_string()];
        let rows = constant_operand_rows();
        let trees: Vec<Node> = vec![
            un(Abs, bin(Atan2, c(0.0), x())),
            un(Abs, bin(Sub, bin(Pow, x(), c(0.0)), c(1.0))),
            un(Abs, bin(Atan2, bin(Sub, x(), x()), y())),
            un(Abs, bin(Sub, bin(Pow, c(1.0), x()), c(1.0))),
        ];
        let mut bad: Vec<String> = Vec::new();
        for tree in &trees {
            let text = to_string_exact(tree, &names);
            let hits = rows.iter().filter(|r| eval(tree, *r) == 0.0).count();
            if hits == 0 {
                bad.push(format!("{text}: no sampled row has the value 0"));
            }
            for (entry, got) in [
                ("fixed_position", fixed_position(tree, 0.0)),
                ("fixed_position_for_any_constants", fixed_position_for_any_constants(tree, 0.0)),
            ] {
                if got.is_some() {
                    bad.push(format!("{text}: {entry} is {got:?}, want None"));
                }
            }
        }
        let free: Vec<Node> = vec![
            un(Abs, bin(Atan2, c(0.7), x())),
            un(Abs, bin(Atan2, x(), c(0.7))),
            un(Abs, bin(Sub, bin(Pow, x(), c(0.7)), c(1.0))),
            un(Abs, bin(Sub, bin(Pow, c(0.7), x()), c(1.0))),
        ];
        for tree in &free {
            let got = fixed_position_for_any_constants(tree, 0.0);
            if got.is_some() {
                bad.push(format!("{}: free constant, fixed_position_for_any_constants is {got:?}", to_string_exact(tree, &names)));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn fixed_position_atan2_with_a_zero_second_operand_gives_no_answer_though_it_is_long() {
        use Op::*;
        let tree = un(Abs, bin(Atan2, input(0), constant(0.0)));
        for r in constant_operand_rows() {
            assert_eq!(eval(&tree, &r), std::f64::consts::FRAC_PI_2);
        }
        assert_eq!(fixed_position(&tree, 0.0), None);
    }

    #[test]
    fn fixed_position_constant_operand_controls_stay_fixed() {
        use Op::*;
        let (x, y) = (|| input(0), || input(1));
        let c = constant;
        let both: Vec<Node> = vec![
            un(Abs, x()),
            un(Square, x()),
            un(Abs, un(Exp, x())),
            un(Abs, bin(Atan2, x(), y())),
        ];
        let literal_operand: Vec<Node> = vec![
            un(Abs, bin(Atan2, c(0.5), x())),
            un(Abs, bin(Atan2, x(), c(0.5))),
            un(Abs, bin(Pow, x(), c(2.0))),
            un(Abs, bin(Pow, c(2.0), x())),
        ];
        let names = ["x".to_string(), "y".to_string()];
        let rows = constant_operand_rows();
        let mut bad: Vec<String> = Vec::new();
        for tree in both.iter().chain(&literal_operand) {
            let text = to_string_exact(tree, &names);
            if rows.iter().any(|r| eval(tree, r) <= 0.0) {
                bad.push(format!("{text}: a sampled row is at or below 0"));
            }
            if fixed_position(tree, 0.0) != Some(true) {
                bad.push(format!("{text}: fixed_position is {:?}", fixed_position(tree, 0.0)));
            }
        }
        for tree in &both {
            let got = fixed_position_for_any_constants(tree, 0.0);
            if got != Some(true) {
                bad.push(format!("{}: fixed_position_for_any_constants is {got:?}", to_string_exact(tree, &names)));
            }
        }
        assert_eq!(fixed_position(&c(0.0), 0.0), Some(false));
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn fixed_position_constant_operand_of_mod_div_between_is_not_fixed() {
        use Op::*;
        let (x, y) = (|| input(0), || input(1));
        let c = constant;
        let names = ["x".to_string(), "y".to_string()];
        let rows = constant_operand_rows();
        let selective = |k: f64| un(Abs, bin(Sub, bin(Mod, c(k), x()), c(k)));
        // (tree, true when the tree is 0 on every finite sampled row, else 0 on one and positive on another)
        let literal: Vec<(Node, bool)> = vec![
            (selective(1.0), false),
            (selective(2.0), false),
            (selective(0.5), false),
            (un(Abs, bin(Div, c(0.0), x())), true),
            (un(Abs, node(Between, vec![c(0.0), x(), y()])), true),
        ];
        let mut bad: Vec<String> = Vec::new();
        for (tree, always_zero) in &literal {
            let text = to_string_exact(tree, &names);
            let values: Vec<f64> = rows.iter().map(|r| eval(tree, r)).filter(|v| v.is_finite()).collect();
            let zeros = values.iter().filter(|v| **v == 0.0).count();
            let positives = values.iter().filter(|v| **v > 0.0).count();
            if values.is_empty() || zeros == 0 || (*always_zero && positives > 0) || (!*always_zero && positives == 0) {
                bad.push(format!("{text}: {zeros} zero and {positives} positive of {} finite rows", values.len()));
            }
            for (entry, got) in [
                ("fixed_position", fixed_position(tree, 0.0)),
                ("fixed_position_for_any_constants", fixed_position_for_any_constants(tree, 0.0)),
            ] {
                if got.is_some() {
                    bad.push(format!("{text}: {entry} is {got:?}, want None"));
                }
            }
        }
        let free: Vec<Node> = vec![
            un(Abs, bin(Sub, bin(Mod, c(0.7), x()), c(0.7))),
            un(Abs, bin(Div, c(0.7), x())),
            un(Abs, node(Between, vec![c(0.7), x(), y()])),
        ];
        for tree in &free {
            let got = fixed_position_for_any_constants(tree, 0.0);
            if got.is_some() {
                bad.push(format!("{}: free constant, fixed_position_for_any_constants is {got:?}", to_string_exact(tree, &names)));
            }
        }
        let inf = f64::INFINITY;
        let non_finite: Vec<Node> = vec![
            un(Abs, bin(Div, c(inf), x())),
            un(Abs, bin(Mod, c(inf), x())),
            un(Abs, node(Between, vec![c(inf), x(), y()])),
        ];
        for tree in &non_finite {
            let text = to_string_exact(tree, &names);
            if rows.iter().any(|r| eval(tree, r).is_finite() && eval(tree, r) > 0.0) {
                bad.push(format!("{text}: a sampled row is finite and above 0"));
            }
            for (entry, got) in [
                ("fixed_position", fixed_position(tree, 0.0)),
                ("fixed_position_for_any_constants", fixed_position_for_any_constants(tree, 0.0)),
            ] {
                if got.is_some() {
                    bad.push(format!("{text}: {entry} is {got:?}, want None"));
                }
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn fixed_position_mod_div_between_constant_operand_controls_stay_fixed() {
        use Op::*;
        let (x, y, z) = (|| input(0), || input(1), || input(2));
        let c = constant;
        let names = ["x".to_string(), "y".to_string(), "z".to_string()];
        let mut rows: Vec<[f64; 3]> = Vec::new();
        for a in [-2.2, -1.31, -0.37, 0.37, 1.31, 2.2] {
            for b in [-1.7, -0.83, 0.83, 1.7, 3.1] {
                for d in [-0.6, 0.6, 2.9] {
                    rows.push([a, b, a + d]);
                }
            }
        }
        let both: Vec<Node> = vec![
            un(Abs, bin(Mod, x(), y())),
            un(Abs, bin(Mod, x(), c(1.0))),
            un(Abs, bin(Div, x(), y())),
            un(Abs, node(Between, vec![x(), y(), z()])),
            un(Abs, bin(Div, x(), c(2.0))),
            un(Abs, node(Between, vec![x(), c(-5.0), c(5.0)])),
        ];
        let mut bad: Vec<String> = Vec::new();
        for tree in &both {
            let text = to_string_exact(tree, &names);
            let values: Vec<f64> = rows.iter().map(|r| eval(tree, r)).filter(|v| v.is_finite()).collect();
            if values.is_empty() || values.iter().any(|v| *v <= 0.0) {
                bad.push(format!("{text}: a finite sampled row is at or below 0, or none is finite"));
            }
            for (entry, got) in [
                ("fixed_position", fixed_position(tree, 0.0)),
                ("fixed_position_for_any_constants", fixed_position_for_any_constants(tree, 0.0)),
            ] {
                if got != Some(true) {
                    bad.push(format!("{text}: {entry} is {got:?}, want Some(true)"));
                }
            }
        }
        let one_over_x = un(Abs, bin(Div, c(1.0), x()));
        if rows.iter().any(|r| eval(&one_over_x, r) <= 0.0) {
            bad.push("abs(1 / x): a sampled row is at or below 0".to_string());
        }
        if fixed_position(&one_over_x, 0.0) != Some(true) {
            bad.push(format!("abs(1 / x): fixed_position is {:?}", fixed_position(&one_over_x, 0.0)));
        }
        assert_eq!(fixed_position(&c(0.0), 0.0), Some(false));
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn fixed_position_mod_with_a_constant_first_operand_gives_no_answer_though_it_is_long() {
        use Op::*;
        let tree = un(Abs, bin(Mod, constant(1.0), input(0)));
        for r in constant_operand_rows() {
            assert!(eval(&tree, &r) > 0.0);
        }
        assert_eq!(fixed_position(&tree, 0.0), None);
    }

    #[test]
    fn fixed_position_free_constant_touch_gives_no_answer_for_any_constants() {
        use Op::*;
        let (x, c) = (|| input(0), constant);
        let names = ["x".to_string(), "y".to_string()];
        let rows = constant_operand_rows();
        let pi = std::f64::consts::PI;
        // (tree written with the constant that puts it on the threshold, threshold)
        let table: Vec<(Node, f64)> = vec![
            (un(Sqrt, c(0.0)), 0.0),
            (un(Cosh, c(0.0)), 1.0),
            (un(Square, c(0.0)), 0.0),
            (un(Abs, c(0.0)), 0.0),
            (un(Acosh, c(1.0)), 0.0),
            (un(Cos, c(pi)), -1.0),
            (un(Sin, c(-pi / 2.0)), -1.0),
            (bin(Mul, un(Abs, x()), un(Square, c(0.0))), 0.0),
        ];
        let mut bad: Vec<String> = Vec::new();
        for (tree, threshold) in &table {
            let text = to_string_exact(tree, &names);
            if rows.iter().any(|r| eval(tree, r) != *threshold) {
                bad.push(format!("{text}: a sampled row is not {threshold}"));
            }
            let got = fixed_position(tree, *threshold);
            if got != Some(false) {
                bad.push(format!("{text}: fixed_position is {got:?}, want Some(false)"));
            }
            let got = fixed_position_for_any_constants(tree, *threshold);
            if got.is_some() {
                bad.push(format!("{text}: fixed_position_for_any_constants is {got:?}, want None"));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn fixed_position_free_zero_factor_gives_no_answer_for_any_constants() {
        use Op::*;
        let (x, c) = (|| input(0), constant);
        let names = ["x".to_string(), "y".to_string()];
        let rows = constant_operand_rows();
        // (tree written with the constants that put it on the threshold, threshold)
        let table: Vec<(Node, f64)> = vec![
            (un(Abs, bin(Mul, c(0.0), x())), 0.0),
            (un(Abs, un(Erf, bin(Mul, c(0.0), x()))), 0.0),
            (un(Abs, un(Erf, bin(Mul, x(), c(0.0)))), 0.0),
            (un(Abs, un(Tanh, un(Tanh, bin(Mul, c(0.0), x())))), 0.0),
            (un(Abs, bin(Add, bin(Mul, c(0.0), x()), c(0.0))), 0.0),
            (un(Abs, bin(Mul, bin(Sub, c(0.0), c(0.0)), x())), 0.0),
            (un(Cosh, bin(Mul, c(0.0), x())), 1.0),
            (un(Abs, bin(Mul, bin(Mul, c(0.0), c(0.7)), x())), 0.0),
        ];
        let mut bad: Vec<String> = Vec::new();
        for (tree, threshold) in &table {
            let text = to_string_exact(tree, &names);
            if rows.iter().any(|r| eval(tree, r) != *threshold) {
                bad.push(format!("{text}: a sampled row is not {threshold}"));
            }
            let got = fixed_position(tree, *threshold);
            if got != Some(false) {
                bad.push(format!("{text}: fixed_position is {got:?}, want Some(false)"));
            }
            let got = fixed_position_for_any_constants(tree, *threshold);
            if got.is_some() {
                bad.push(format!("{text}: fixed_position_for_any_constants is {got:?}, want None"));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn fixed_position_free_zero_factor_controls_stay_fixed() {
        use Op::*;
        let (x, y, c) = (|| input(0), || input(1), constant);
        let names = ["x".to_string(), "y".to_string()];
        let rows = constant_operand_rows();
        // (tree, threshold, `fixed_position_for_any_constants`)
        let table: Vec<(Node, f64, Option<bool>)> = vec![
            (un(Abs, bin(Mul, un(Gauss, c(0.7)), x())), 0.0, Some(true)),
            (un(Abs, bin(Mul, x(), un(Logistic, c(0.7)))), 0.0, Some(true)),
            (un(Abs, bin(Mul, un(Neg, un(Logistic, c(0.7))), x())), 0.0, Some(true)),
            (un(Abs, bin(Mul, x(), y())), 0.0, Some(true)),
            (un(Abs, bin(Mul, x(), bin(Add, y(), c(0.7)))), 0.0, Some(true)),
            (un(Abs, bin(Add, x(), c(0.7))), -1.0, Some(true)),
            (un(Abs, bin(Add, bin(Mul, aggregate(AggKind::Mean, Some(0), 0.0), x()), un(Abs, y()))), 0.0, Some(true)),
        ];
        let mut bad: Vec<String> = Vec::new();
        for (tree, threshold, want) in &table {
            let text = to_string_exact(tree, &names);
            let got = fixed_position_for_any_constants(tree, *threshold);
            if got != *want {
                bad.push(format!("{text} at {threshold}: fixed_position_for_any_constants is {got:?}, want {want:?}"));
            }
            if *want == Some(true) && rows.iter().any(|r| eval(tree, r) <= *threshold) {
                bad.push(format!("{text} at {threshold}: a sampled row is at or below the threshold"));
            }
        }
        let with_zero = un(Abs, bin(Add, bin(Mul, c(0.0), x()), un(Abs, y())));
        if rows.iter().any(|r| eval(&with_zero, r) <= 0.0) {
            bad.push("abs(0 * x + abs(y)): a sampled row is at or below 0".to_string());
        }
        if fixed_position(&with_zero, 0.0) != Some(true) {
            bad.push(format!("abs(0 * x + abs(y)): fixed_position is {:?}", fixed_position(&with_zero, 0.0)));
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn fixed_position_free_constant_touch_controls_stay_fixed() {
        use Op::*;
        let (x, c) = (|| input(0), constant);
        let names = ["x".to_string(), "y".to_string()];
        let rows = constant_operand_rows();
        // (tree, threshold, `fixed_position_for_any_constants`)
        let table: Vec<(Node, f64, Option<bool>)> = vec![
            (un(Cosh, c(0.7)), 0.0, Some(true)),
            (un(Abs, bin(Add, c(0.7), x())), -1.0, Some(true)),
            (un(Cosh, c(0.7)), 0.5, Some(true)),
            (un(Square, bin(Add, x(), c(0.7))), 0.0, Some(true)),
            (un(Abs, x()), 0.0, Some(true)),
            (un(Exp, c(0.7)), 0.0, Some(true)),
            (un(Gauss, c(0.7)), 0.0, Some(true)),
            (bin(Add, un(Abs, x()), meta(Complexity, x())), 1.0, Some(true)),
            (un(Sqrt, c(0.7)), 1.0, None),
        ];
        let mut bad: Vec<String> = Vec::new();
        for (tree, threshold, want) in &table {
            let text = to_string_exact(tree, &names);
            let got = fixed_position_for_any_constants(tree, *threshold);
            if got != *want {
                bad.push(format!("{text} at {threshold}: fixed_position_for_any_constants is {got:?}, want {want:?}"));
            }
            if *want == Some(true) && rows.iter().any(|r| eval(tree, r) <= *threshold) {
                bad.push(format!("{text} at {threshold}: a sampled row is at or below the threshold"));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");
    }

    #[test]
    fn fixed_position_cancellation_of_identical_subtrees_is_exact() {
        use Op::*;
        let (x, y) = (|| input(0), || input(1));
        let c = constant;
        let names = ["x".to_string(), "y".to_string()];
        let zero: Vec<Node> = vec![
            bin(Sub, x(), x()),
            bin(Sub, un(Abs, x()), un(Abs, x())),
            bin(Sub, un(Exp, x()), un(Exp, x())),
            bin(Sub, un(Tanh, x()), un(Tanh, x())),
        ];
        for tree in &zero {
            range_is(tree, 0.0, 0.0);
            let r = output_range_free_constants(tree);
            assert!(r.lo == 0.0 && r.hi == 0.0, "{}: free range [{}, {}]", to_string_exact(tree, &names), r.lo, r.hi);
        }
        let flat: Vec<(Node, f64)> = vec![
            (bin(Sub, x(), x()), 0.0),
            (bin(Sub, un(Abs, x()), un(Abs, x())), 0.0),
            (bin(Sub, un(Exp, x()), un(Exp, x())), 0.0),
            (un(Abs, bin(Sub, x(), x())), 0.0),
            (un(Square, bin(Sub, x(), x())), 0.0),
            (un(Sqrt, bin(Sub, x(), x())), 0.0),
            (un(Abs, bin(Sub, un(Abs, x()), un(Abs, x()))), 0.0),
            (un(Abs, bin(Sub, un(Exp, x()), un(Exp, x()))), 0.0),
            (un(Abs, bin(Sub, un(Tanh, x()), un(Tanh, x()))), 0.0),
            (un(Sign, bin(Sub, x(), x())), 0.0),
            (un(Cosh, bin(Sub, x(), x())), 1.0),
            (un(Exp, bin(Sub, x(), x())), 1.0),
            (un(Gauss, bin(Sub, x(), x())), 1.0),
            (un(Abs, bin(Sub, un(Floor, x()), un(Floor, x()))), 0.0),
        ];
        for (tree, t) in &flat {
            let text = to_string_exact(tree, &names);
            assert_eq!(fixed_position(tree, *t), Some(false), "{text} at {t}");
            assert_eq!(fixed_position_for_any_constants(tree, *t), Some(false), "{text} at {t}");
            for v in [-1.0, 0.0, 0.5, 2.0, 1e3] {
                let value = eval(tree, &[v, 0.5]);
                assert!(!(value > *t), "{text} is {value} at {v}, above {t}");
            }
        }
        let kept = |a: Node, b: Node| bin(Sub, a, b);
        let not_identical: Vec<Node> = vec![
            kept(x(), y()),
            kept(un(Exp, x()), un(Exp, y())),
            kept(un(Abs, x()), un(Abs, un(Neg, x()))),
            kept(bin(Mul, x(), c(0.5)), bin(Mul, x(), c(0.3))),
        ];
        for tree in &not_identical {
            range_is(tree, f64::NEG_INFINITY, f64::INFINITY);
        }

        let same_constant = || bin(Sub, bin(Mul, x(), c(0.7)), bin(Mul, x(), c(0.7)));
        for tree in [same_constant(), un(Abs, same_constant())] {
            let text = to_string_exact(&tree, &names);
            assert_eq!(fixed_position(&tree, 0.0), Some(false), "{text}");
            assert_eq!(fixed_position_for_any_constants(&tree, 0.0), None, "{text}");
        }
        let two_constants = un(Abs, bin(Sub, bin(Mul, x(), c(0.7)), bin(Mul, x(), c(0.3))));
        assert_eq!(fixed_position(&two_constants, 0.0), None);
        assert_eq!(fixed_position_for_any_constants(&two_constants, 0.0), None);
    }

    #[test]
    fn fixed_position_identical_custom_calls_cancel_with_their_current_constants_only() {
        let names = ["x".to_string()];
        set_blocks(crate::parse::parse_blocks(&["f0(a)=a*2".to_string()]).unwrap());
        let call = || node(Op::Custom0, vec![input(0)]);
        let tree = un(Op::Abs, bin(Op::Sub, call(), call()));
        let got = (output_range(&tree), fixed_position(&tree, 0.0), fixed_position_for_any_constants(&tree, 0.0));
        set_blocks(Vec::new());
        let text = to_string_exact(&tree, &names);
        assert_eq!((got.0.lo, got.0.hi), (0.0, 0.0), "{text}");
        assert_eq!((got.1, got.2), (Some(false), None), "{text}");
    }

    #[test]
    fn fixed_position_shared_input_touch_is_not_fixed() {
        use Op::*;
        let x = || input(0);
        let c = constant;
        let names = ["x".to_string()];
        let selective: Vec<Node> = vec![
            un(Abs, bin(Sub, un(Abs, x()), x())),
            un(Abs, bin(Sub, x(), un(Abs, x()))),
            un(Square, bin(Sub, un(Abs, x()), x())),
            un(Square, bin(Add, un(Abs, x()), x())),
            un(Sqrt, bin(Sub, un(Abs, x()), x())),
            un(Abs, bin(Add, x(), un(Abs, x()))),
            un(Abs, bin(Add, un(Neg, x()), un(Abs, x()))),
        ];
        let one_position: Vec<Node> = vec![
            un(Abs, bin(Sub, bin(Mul, x(), x()), un(Square, x()))),
            bin(Sub, bin(Add, x(), c(1.0)), x()),
            bin(Sub, bin(Mul, x(), x()), un(Square, x())),
            un(Abs, bin(Sub, bin(Div, x(), x()), c(1.0))),
        ];
        for tree in selective.iter().chain(&one_position) {
            let text = to_string_exact(tree, &names);
            assert_eq!(fixed_position(tree, 0.0), None, "{text}");
            assert_eq!(fixed_position_for_any_constants(tree, 0.0), None, "{text}");
        }
        for tree in &selective {
            let values: Vec<f64> = [-1.0, 1.0, 2.0].iter().map(|&v| eval(tree, &[v])).collect();
            let text = to_string_exact(tree, &names);
            assert!(values.contains(&0.0) && values.iter().any(|&v| v > 0.0), "{text}: {values:?}");
        }
    }

    #[test]
    fn fixed_position_unrelated_touch_stays_fixed() {
        use Op::*;
        let (x, y) = (|| input(0), || input(1));
        let mean = || aggregate(AggKind::Mean, Some(0), 0.5);
        let c = constant;
        let names = ["x".to_string(), "y".to_string()];
        // (tree, threshold, fixed_position, fixed_position_for_any_constants)
        let rows: Vec<(Node, f64, Option<bool>, Option<bool>)> = vec![
            (un(Abs, x()), 0.0, Some(true), Some(true)),
            (un(Abs, bin(Sub, x(), y())), 0.0, Some(true), Some(true)),
            (un(Abs, bin(Sub, un(Abs, x()), y())), 0.0, Some(true), Some(true)),
            (un(Abs, bin(Add, bin(Sub, x(), x()), x())), 0.0, Some(true), Some(true)),
            (un(Abs, bin(Sub, mean(), x())), 0.0, Some(true), Some(true)),
            (un(Abs, bin(Add, x(), c(1.0))), 0.0, Some(true), Some(true)),
            (bin(Add, un(Square, x()), un(Square, y())), 0.0, Some(true), Some(true)),
            (un(Exp, bin(Sub, x(), x())), 0.0, Some(true), Some(true)),
            (bin(Add, bin(Mul, x(), c(0.0)), c(1.0)), 0.0, Some(true), None),
            (bin(Mul, x(), c(0.0)), 0.0, Some(false), None),
            (un(Gauss, bin(Sub, x(), x())), 1.0, Some(false), Some(false)),
        ];
        for (tree, t, fixed, any) in &rows {
            let text = to_string_exact(tree, &names);
            assert_eq!(fixed_position(tree, *t), *fixed, "{text} at {t}");
            assert_eq!(fixed_position_for_any_constants(tree, *t), *any, "{text} at {t}");
        }
    }

    #[test]
    fn fixed_position_shared_input_is_conservative() {
        use Op::*;
        let x = || input(0);
        let c = constant;
        let names = ["x".to_string()];
        let long: Vec<Node> = vec![
            un(Abs, bin(Add, x(), x())),
            un(Abs, bin(Sub, bin(Mul, x(), c(2.0)), x())),
            un(Abs, bin(Sub, bin(Add, x(), c(1.0)), x())),
            un(Abs, bin(Mul, x(), x())),
        ];
        for tree in &long {
            let text = to_string_exact(tree, &names);
            assert_eq!(fixed_position(tree, 0.0), None, "{text}");
            assert_eq!(fixed_position_for_any_constants(tree, 0.0), None, "{text}");
            for v in [-1.0, 1.0, 2.0] {
                let value = eval(tree, &[v]);
                assert!(value > 0.0, "{text} is {value} at {v}");
            }
        }
    }

    #[test]
    fn range_flags_table() {
        use Op::*;
        let (x, y) = (|| input(0), || input(1));
        let c = constant;
        let (t, f) = (true, false);
        let inf = f64::INFINITY;
        let e = 1.0f64.exp();
        let pi = std::f64::consts::PI.next_up();
        let g = || un(Gauss, x());
        let step_x = || un(Step, x());
        // (tree, free constants, lo, hi, lo_open, hi_open, region)
        let rows: Vec<(Node, bool, f64, f64, bool, bool, bool)> = vec![
            (x(), f, -inf, inf, t, t, f),
            (c(2.0), f, 2.0, 2.0, f, f, f),
            (c(2.0), t, -inf, inf, t, t, f),
            (c(f64::NAN), f, -inf, inf, t, t, f),
            (aggregate(AggKind::Mean, Some(0), 0.5), f, 0.5, 0.5, f, f, f),
            (meta(Complexity, un(Floor, x())), f, 2.0, 2.0, f, f, f),
            (un(Floor, x()), f, -inf, inf, t, t, t),
            (un(Require, x()), f, -inf, inf, t, t, f),
            (un(Step, x()), f, -1.0, 1.0, f, f, t),
            (un(Step, c(-1.0)), f, -1.0, 0.0, f, f, t),
            (un(Sign, x()), f, -1.0, 1.0, f, f, t),
            (un(Exp, x()), f, 0.0, inf, t, t, f),
            (un(Exp, c(1.0)), f, e, e, f, f, f),
            (un(Exp, un(Abs, step_x())), f, 1.0, e, f, f, t),
            (g(), f, 0.0, 1.0, t, f, f),
            (un(Logistic, x()), f, 0.0, 1.0, t, t, f),
            (un(Tanh, x()), f, -1.0, 1.0, t, t, f),
            (un(Erf, x()), f, -1.0, 1.0, t, t, f),
            (un(Cube, un(Exp, x())), f, 0.0, inf, t, t, f),
            (un(Neg, un(Exp, x())), f, -inf, 0.0, t, t, f),
            (un(Neg, g()), f, -1.0, 0.0, f, t, f),
            (un(Neg, un(Neg, g())), f, 0.0, 1.0, t, f, f),
            (bin(Add, un(Abs, x()), g()), f, 0.0, inf, t, t, f),
            (bin(Add, g(), un(Abs, x())), f, 0.0, inf, t, t, f),
            (bin(Add, un(Logistic, x()), g()), f, 0.0, 2.0, t, t, f),
            (bin(Add, g(), un(Logistic, x())), f, 0.0, 2.0, t, t, f),
            (bin(Add, g(), un(Gauss, y())), f, 0.0, 2.0, t, f, f),
            (bin(Add, un(Abs, step_x()), un(Abs, un(Step, y()))), f, 0.0, 2.0, f, f, t),
            (bin(Sub, un(Abs, x()), un(Neg, g())), f, 0.0, inf, t, t, f),
            (bin(Sub, g(), un(Neg, un(Abs, x()))), f, 0.0, inf, t, t, f),
            (bin(Sub, g(), un(Gauss, y())), f, -1.0, 1.0, t, t, f),
            (bin(Sub, un(Logistic, x()), un(Abs, y())), f, -inf, 1.0, t, t, f),
            (bin(Sub, c(1.0), step_x()), f, 0.0, 2.0, f, f, t),
            (bin(Sub, c(1.0), g()), f, 0.0, 1.0, f, t, f),
            (bin(Mul, g(), c(2.0)), f, 0.0, 2.0, f, f, f),
            (bin(Div, c(1.0), g()), f, 1.0, inf, f, t, f),
            (un(Abs, g()), f, 0.0, 1.0, f, f, f),
            (un(Square, g()), f, 0.0, 1.0, f, f, f),
            (un(Cosh, g()), f, 1.0, 1.0f64.cosh(), f, f, f),
            (un(Sqrt, g()), f, 0.0, 1.0, f, f, f),
            (un(Sinh, g()), f, 0.0, 1.0f64.sinh().next_up(), f, f, f),
            (un(Asinh, g()), f, 0.0, 1.0f64.asinh().next_up(), f, f, f),
            (un(Atanh, g()), f, 0.0, inf, f, t, f),
            (un(Acosh, bin(Add, c(1.0), un(Exp, x()))), f, 0.0, inf, f, t, f),
            (un(Ln, bin(Add, c(1.0), un(Exp, x()))), f, 0.0, inf, f, t, f),
            (un(Sin, g()), f, -1.0, 1.0, f, f, f),
            (un(Cos, g()), f, -1.0, 1.0, f, f, f),
            (un(Erfc, x()), f, 0.0, 2.0, f, f, f),
            (bin(Atan2, x(), y()), f, -pi, pi, f, f, f),
        ];
        let names = ["x".to_string(), "y".to_string()];
        let mut bad: Vec<String> = Vec::new();
        for (tree, free, lo, hi, lo_open, hi_open, region) in &rows {
            let b = range_with(tree, *free);
            let got = (b.range.lo, b.range.hi, b.lo_open, b.hi_open, b.region);
            if got != (*lo, *hi, *lo_open, *hi_open, *region) {
                bad.push(format!(
                    "{}: got {got:?}, want {:?}",
                    to_string_exact(tree, &names),
                    (lo, hi, lo_open, hi_open, region)
                ));
            }
        }
        assert!(bad.is_empty(), "{bad:#?}");

        let sources = [
            Step, Sign, Floor, Ceil, Round, Min, Max, If, Equal, Less, LessOrEqual, Greater, GreaterOrEqual, And, Or,
            Xor, Not,
        ];
        let computing = [
            Neg, Exp, Ln, Abs, Sqrt, Sin, Cos, Tan, Sinh, Cosh, Tanh, Logistic, Step, Gauss, Square, Cube, Floor,
            Ceil, Round, Sign, Erf, Erfc, Asinh, Acosh, Atanh, Add, Sub, Mul, Div, Pow, Mod, Min, Max, Atan2, If,
            Equal, Less, LessOrEqual, Greater, GreaterOrEqual, And, Or, Xor, Not, Require, Between, Constrain,
        ];
        for op in computing {
            let plain: Vec<Node> = (0..op.arity()).map(input).collect();
            assert_eq!(range_with(&node(op, plain), false).region, sources.contains(&op), "{op:?}");
            for i in 0..op.arity() {
                let kids: Vec<Node> =
                    (0..op.arity()).map(|j| if j == i { un(Floor, x()) } else { input(j) }).collect();
                assert!(range_with(&node(op, kids), false).region, "{op:?} with a plateau in argument {i}");
            }
        }

        set_blocks(crate::parse::parse_blocks(&["f0(a)=a+1".to_string()]).unwrap());
        let call = node(Custom0, vec![x()]);
        let b = range_with(&call, false);
        set_blocks(Vec::new());
        assert_eq!((b.range, b.region), (OutputRange { lo: -inf, hi: inf }, true));
    }

    #[test]
    fn input_reads_table() {
        use Op::*;
        let (x, y) = (|| input(0), || input(1));
        let c = constant;
        let mean = || aggregate(AggKind::Mean, Some(0), 0.5);
        let half = || bin(Mul, x(), c(0.5));
        // (tree, free constants, reads, shared)
        let rows: Vec<(Node, bool, u64, bool)> = vec![
            (x(), false, 1, false),
            (y(), false, 2, false),
            (input(63), false, 1 << 63, false),
            (input(64), false, 1, false),
            (input(70), false, 1 << 6, false),
            (c(1.0), false, 0, false),
            (mean(), false, 0, false),
            (meta(Complexity, x()), false, 0, false),
            (bin(Add, x(), y()), false, 3, false),
            (bin(Add, mean(), y()), false, 2, false),
            (bin(Add, mean(), x()), false, 1, false),
            (bin(Add, meta(Complexity, x()), x()), false, 1, false),
            (un(Abs, bin(Sub, x(), y())), false, 3, false),
            (node(If, vec![x(), y(), input(2)]), false, 7, false),
            (node(Between, vec![x(), y(), input(2)]), false, 7, false),
            (bin(Add, bin(Add, x(), y()), input(2)), false, 7, false),
            (bin(Add, x(), x()), false, 1, true),
            (bin(Sub, x(), un(Abs, x())), false, 1, true),
            (bin(Mul, x(), x()), false, 1, true),
            (bin(Div, x(), x()), false, 1, true),
            (bin(Pow, x(), x()), false, 1, true),
            (bin(Atan2, x(), x()), false, 1, true),
            (node(Between, vec![x(), y(), x()]), false, 3, true),
            (bin(Add, bin(Add, x(), y()), x()), false, 3, true),
            (bin(Add, x(), input(64)), false, 1, true),
            (bin(Add, x(), input(65)), false, 3, false),
            (un(Exp, bin(Sub, un(Abs, x()), x())), false, 1, true),
            (bin(Add, y(), bin(Sub, un(Abs, x()), x())), false, 3, true),
            (bin(Sub, x(), x()), false, 0, false),
            (bin(Sub, x(), x()), true, 0, false),
            (bin(Sub, un(Exp, x()), un(Exp, x())), false, 0, false),
            (bin(Add, bin(Sub, x(), x()), x()), false, 1, false),
            (bin(Add, bin(Sub, x(), x()), y()), false, 2, false),
            (bin(Sub, half(), half()), false, 0, false),
            (bin(Sub, half(), half()), true, 1, true),
            (bin(Sub, half(), bin(Mul, x(), c(0.3))), false, 1, true),
        ];
        let names = ["x".to_string(), "y".to_string()];
        for (tree, free, reads, shared) in &rows {
            let mut got_shared = false;
            let got = input_reads(tree, *free, &mut got_shared);
            let text = to_string_exact(tree, &names);
            assert_eq!((got, got_shared), (*reads, *shared), "{text} with free constants {free}");
            assert_eq!(has_shared_input(tree, *free), *shared, "{text} with free constants {free}");
        }
    }

    #[test]
    fn shared_input_is_found_through_every_computing_operator() {
        use Op::*;
        let computing = [
            Neg, Exp, Ln, Abs, Sqrt, Sin, Cos, Tan, Sinh, Cosh, Tanh, Logistic, Step, Gauss, Square, Cube, Floor,
            Ceil, Round, Sign, Erf, Erfc, Asinh, Acosh, Atanh, Add, Sub, Mul, Div, Pow, Mod, Min, Max, Atan2, If,
            Equal, Less, LessOrEqual, Greater, GreaterOrEqual, And, Or, Xor, Not, Require, Between, Constrain,
        ];
        for op in computing {
            let arity = op.arity();
            let distinct: Vec<Node> = (0..arity).map(|j| input(5 + j)).collect();
            let bits = (0..arity).fold(0u64, |bits, j| bits | 1u64 << (5 + j));
            let mut shared = false;
            assert_eq!(input_reads(&node(op, distinct), false, &mut shared), bits, "{op:?}");
            assert!(!shared, "{op:?} over distinct inputs");
            if arity >= 2 {
                let alike: Vec<Node> = (0..arity).map(|j| if j == 1 { un(Abs, input(5)) } else { input(5) }).collect();
                assert!(has_shared_input(&node(op, alike), false), "{op:?} over one input and a function of it");
            } else {
                let beside = |other: usize| has_shared_input(&bin(Sub, node(op, vec![input(5)]), input(other)), false);
                assert!(!beside(6), "{op:?} beside another input");
                assert!(beside(5), "{op:?} beside its own input");
            }
        }
    }

    #[test]
    fn fixed_position_shared_input_keeps_long_where_the_lower_end_is_open_or_above_the_threshold() {
        use Op::*;
        let x = || input(0);
        let c = constant;
        let names = ["x".to_string()];
        let twice_abs = || bin(Add, un(Abs, x()), un(Abs, x()));
        // (tree, threshold, fixed_position)
        let rows: Vec<(Node, f64, Option<bool>)> = vec![
            (bin(Add, un(Gauss, x()), un(Gauss, x())), 0.0, Some(true)),
            (bin(Add, un(Abs, x()), un(Gauss, x())), 0.0, Some(true)),
            (bin(Add, un(Exp, x()), un(Exp, x())), 0.0, Some(true)),
            (bin(Add, twice_abs(), c(1.5)), 0.0, Some(true)),
            (bin(Add, twice_abs(), c(1.5)), 1.0, Some(true)),
            (twice_abs(), 0.0, None),
            (bin(Add, un(Square, x()), un(Square, x())), 0.0, None),
            (bin(Add, twice_abs(), c(1.5)), 1.5, None),
        ];
        for (tree, t, want) in &rows {
            let text = to_string_exact(tree, &names);
            assert_eq!(fixed_position(tree, *t), *want, "{text} at {t}");
        }
    }
}
