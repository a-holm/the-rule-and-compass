//! #1458: which evaluator and analyser handles each operator; one literal row per operator.

use crate::complexity::ComplexityModel;
use crate::expr::{self, AggKind, Node, Op};
use crate::{eval_soa, fit, flat_bound, units};

const ALL_OPS: [Op; Op::COUNT] = [
    Op::Const, Op::Input, Op::Neg, Op::Exp, Op::Ln, Op::Abs, Op::Sqrt, Op::Sin, Op::Cos, Op::Tan,
    Op::Sinh, Op::Cosh, Op::Tanh, Op::Logistic, Op::Step, Op::Gauss, Op::Square, Op::Cube,
    Op::Floor, Op::Ceil, Op::Round, Op::Sign, Op::Erf, Op::Erfc, Op::Asinh, Op::Acosh, Op::Atanh,
    Op::Add, Op::Sub, Op::Mul, Op::Div, Op::Pow, Op::Mod, Op::Min, Op::Max, Op::Atan2, Op::If,
    Op::Equal, Op::Less, Op::LessOrEqual, Op::Greater, Op::GreaterOrEqual, Op::And, Op::Or,
    Op::Xor, Op::Not, Op::Require, Op::Between, Op::Constrain, Op::Complexity, Op::Variables,
    Op::Constants, Op::Contains, Op::ContainsOp,
    Op::Agg(AggKind::Mean), Op::Agg(AggKind::Std), Op::Agg(AggKind::Median), Op::Agg(AggKind::Iqr),
    Op::Agg(AggKind::Sum), Op::Agg(AggKind::Min), Op::Agg(AggKind::Max), Op::Agg(AggKind::Count),
    Op::Custom0, Op::Custom1, Op::Custom2, Op::Custom3,
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Cell {
    Handled,
    Refused,
}
use Cell::{Handled as H, Refused as R};

struct Row {
    op: Op,
    soa: Cell,
    device: Cell,
    device_fit: Cell,
    bound: Cell,
    check: Cell,
    total: bool,
    ranged: Cell,
    units: Cell,
}

const MATRIX: [Row; Op::COUNT] = [
    Row { op: Op::Const, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Input, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: R, units: H },
    Row { op: Op::Neg, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Exp, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Ln, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Abs, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Sqrt, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Sin, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Cos, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Tan, soa: H, device: H, device_fit: H, bound: R, check: R, total: false, ranged: R, units: H },
    Row { op: Op::Sinh, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Cosh, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Tanh, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Logistic, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Step, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Gauss, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Square, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Cube, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Floor, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Ceil, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Round, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Sign, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Erf, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Erfc, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Asinh, soa: R, device: H, device_fit: R, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Acosh, soa: R, device: H, device_fit: R, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Atanh, soa: R, device: H, device_fit: R, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Add, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Sub, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Mul, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Div, soa: H, device: H, device_fit: H, bound: H, check: H, total: true, ranged: H, units: H },
    Row { op: Op::Pow, soa: H, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Mod, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Min, soa: H, device: H, device_fit: H, bound: R, check: H, total: true, ranged: R, units: H },
    Row { op: Op::Max, soa: H, device: H, device_fit: H, bound: R, check: H, total: true, ranged: R, units: H },
    Row { op: Op::Atan2, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::If, soa: H, device: H, device_fit: H, bound: R, check: H, total: true, ranged: R, units: H },
    Row { op: Op::Equal, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Less, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::LessOrEqual, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Greater, soa: R, device: H, device_fit: H, bound: R, check: H, total: true, ranged: R, units: H },
    Row { op: Op::GreaterOrEqual, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::And, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Or, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Xor, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Not, soa: R, device: H, device_fit: H, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Require, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Between, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Constrain, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: R, units: H },
    Row { op: Op::Complexity, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Variables, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Constants, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Contains, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::ContainsOp, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Agg(AggKind::Mean), soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Agg(AggKind::Std), soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Agg(AggKind::Median), soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Agg(AggKind::Iqr), soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Agg(AggKind::Sum), soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Agg(AggKind::Min), soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Agg(AggKind::Max), soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Agg(AggKind::Count), soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: H, units: H },
    Row { op: Op::Custom0, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: R, units: R },
    Row { op: Op::Custom1, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: R, units: R },
    Row { op: Op::Custom2, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: R, units: R },
    Row { op: Op::Custom3, soa: R, device: R, device_fit: R, bound: R, check: R, total: true, ranged: R, units: R },
];

fn args(op: Op) -> [f64; 3] {
    match op {
        Op::Acosh => [2.0, 0.0, 0.0],
        Op::If | Op::Between => [0.5, 0.25, 0.75],
        _ => [0.5, 2.0, 0.75],
    }
}

fn tree(op: Op, first: Node) -> Node {
    let a = args(op);
    match op {
        Op::Const => expr::constant(0.5),
        Op::Input => expr::input(0),
        Op::Agg(AggKind::Count) => expr::aggregate(AggKind::Count, None, 2.0),
        Op::Agg(kind) => expr::aggregate(kind, Some(0), 2.0),
        _ if op.is_meta() => {
            let child = expr::node(Op::Add, vec![expr::input(0), expr::constant(0.5)]);
            expr::node(op, vec![child])
        }
        _ => {
            let kids = (0..op.arity())
                .map(|i| if i == 0 { first.clone() } else { expr::constant(a[i]) })
                .collect();
            expr::node(op, kids)
        }
    }
}

fn const_tree(op: Op) -> Node {
    tree(op, expr::constant(args(op)[0]))
}

fn row_tree(op: Op) -> Node {
    tree(op, expr::input(0))
}

fn probe_row(op: Op) -> [f64; 1] {
    [args(op)[0]]
}

struct Blocks;

impl Drop for Blocks {
    fn drop(&mut self) {
        expr::set_blocks(Vec::new());
    }
}

fn install_blocks() -> Blocks {
    let defs = ["f0(a)=a+1", "f1(a,b)=a*b", "f2=2.5", "f3(a,b,c)=a+b*c"].map(String::from);
    expr::set_blocks(expr::parse_blocks(&defs).expect("blocks parse"));
    Blocks
}

fn unresolved_mean() -> Node {
    expr::aggregate(AggKind::Mean, Some(0), f64::NAN)
}

fn handled(cell: Cell) -> bool {
    cell == H
}

fn check_column(name: &str, got: impl Fn(Op) -> bool, want: impl Fn(&Row) -> bool) {
    let bad: Vec<String> = MATRIX
        .iter()
        .filter_map(|r| {
            let (w, g) = (want(r), got(r.op));
            (w != g).then(|| format!("{:?}: expected {w}, got {g}", r.op))
        })
        .collect();
    assert!(bad.is_empty(), "{name}: {bad:?}");
}

fn count(want: impl Fn(&Row) -> bool) -> usize {
    MATRIX.iter().filter(|r| want(r)).count()
}

#[test]
fn the_list_is_every_operator_in_index_order() {
    assert_eq!(ALL_OPS.len(), Op::COUNT);
    for (i, op) in ALL_OPS.iter().enumerate() {
        assert_eq!(op.index(), i, "{op:?}");
        assert_eq!(MATRIX[i].op, *op, "row {i}");
    }
}

#[test]
fn scalar_eval_handles_every_operator() {
    let _blocks = install_blocks();
    let bad: Vec<String> = ALL_OPS
        .iter()
        .filter(|&&op| !expr::eval(&row_tree(op), &probe_row(op)).is_finite())
        .map(|op| format!("{op:?}"))
        .collect();
    assert!(bad.is_empty(), "scalar eval not finite: {bad:?}");
    expr::set_blocks(Vec::new());
    assert!(expr::eval(&expr::node(Op::Custom0, vec![]), &[]).is_nan());
    assert!(expr::eval(&unresolved_mean(), &[0.5]).is_nan());
}

#[test]
fn flat_evaluator_agrees_with_eval_on_every_operator() {
    let _blocks = install_blocks();
    let bad: Vec<String> = ALL_OPS
        .iter()
        .filter_map(|&op| {
            let t = row_tree(op);
            let r = probe_row(op);
            let want = expr::eval(&t, &r);
            let got = fit::eval_agreement_tests::flat_trace(&t, &r).1;
            (want.to_bits() != got.to_bits()).then(|| format!("{op:?}: eval {want}, flat {got}"))
        })
        .collect();
    assert!(bad.is_empty(), "flat evaluator: {bad:?}");
}

#[test]
fn soa_supports_exactly_the_table() {
    let _blocks = install_blocks();
    check_column("soa supports", eval_soa::supports, |r| handled(r.soa));
    check_column(
        "soa compile",
        |op| eval_soa::compile(&row_tree(op)).is_some(),
        |r| handled(r.soa),
    );
}

#[test]
fn device_fit_opcodes_are_exactly_the_table() {
    check_column(
        "device fit opcode",
        |op| fit::gpu_fit_op_coverage(&[op], false),
        |r| handled(r.device_fit),
    );
}

#[test]
fn interval_bound_supports_exactly_the_table() {
    let _blocks = install_blocks();
    let cols = flat_bound::ColumnPieces::from_columns(&[vec![0.25, 0.5, 0.75]]);
    check_column(
        "interval bound",
        |op| flat_bound::bound(&row_tree(op), &cols).is_some(),
        |r| handled(r.bound),
    );
}

#[test]
fn check_program_supports_exactly_the_table() {
    let _blocks = install_blocks();
    check_column(
        "check program",
        |op| flat_bound::rows::compile_check_program(&row_tree(op), 1).is_some(),
        |r| handled(r.check),
    );
}

#[test]
fn definedness_analysis_is_total_exactly_per_the_table() {
    let _blocks = install_blocks();
    check_column(
        "definedness total",
        |op| expr::analyze_total(&const_tree(op), Some(&[(0.25, 0.75)])),
        |r| r.total,
    );
    assert!(!expr::analyze_total(&unresolved_mean(), Some(&[(0.25, 0.75)])));
}

#[test]
fn output_range_has_a_rule_exactly_per_the_table() {
    let _blocks = install_blocks();
    let whole = |r: expr::OutputRange| r.lo == f64::NEG_INFINITY && r.hi == f64::INFINITY;
    check_column(
        "output range",
        |op| !whole(expr::output_range(&const_tree(op))),
        |r| handled(r.ranged),
    );
    assert!(whole(expr::output_range(&unresolved_mean())));
}

#[test]
fn dimension_inference_refuses_exactly_the_table() {
    let _blocks = install_blocks();
    let vars = [units::Unit::DIMENSIONLESS];
    let bad: Vec<String> = MATRIX
        .iter()
        .filter_map(|r| {
            let got = units::infer(&row_tree(r.op), &vars);
            let ok = match (&got, r.units) {
                (Ok(_), H) => true,
                (Err(units::Inconsistency::Unsatisfiable { .. }), R) => true,
                _ => false,
            };
            (!ok).then(|| format!("{:?}: expected {:?}, got {got:?}", r.op, r.units))
        })
        .collect();
    assert!(bad.is_empty(), "dimension inference: {bad:?}");
}

#[test]
fn cost_model_prices_every_operator() {
    let _blocks = install_blocks();
    let bad: Vec<String> = ALL_OPS
        .iter()
        .filter_map(|&op| {
            let t = row_tree(op);
            let mut m = ComplexityModel::default();
            let base = m.complexity(&t);
            if base != expr::complexity(&t) as f64 {
                return Some(format!("{op:?}: default {base}, expr {}", expr::complexity(&t)));
            }
            m.set_op_cost(op, 3.0);
            let want = if matches!(op, Op::Const | Op::Input) { base } else { base + 2.0 };
            let got = m.complexity(&t);
            (got != want).then(|| format!("{op:?}: expected {want}, got {got}"))
        })
        .collect();
    assert!(bad.is_empty(), "cost model: {bad:?}");
}

#[test]
fn the_counts_match_the_documented_sets() {
    let got = [
        count(|r| handled(r.soa)),
        count(|r| handled(r.device)),
        count(|r| handled(r.device_fit)),
        count(|r| handled(r.bound)),
        count(|r| handled(r.check)),
        count(|r| r.total),
        count(|r| handled(r.ranged)),
        count(|r| handled(r.units)),
    ];
    assert_eq!(got, [30, 46, 43, 13, 17, 65, 32, 62]);
}

#[cfg(feature = "cuda")]
#[test]
fn device_compiler_supports_exactly_the_table() {
    use crate::gpu::{self, CompileError};
    let _blocks = install_blocks();
    let mut bad = Vec::new();
    for r in &MATRIX {
        let got = gpu::compile_program(&row_tree(r.op));
        match (r.device, got) {
            (H, Ok(_)) => {}
            (R, Err(e)) if e == CompileError::Unsupported(r.op.symbol()) => {}
            (want, got) => bad.push(format!("{:?}: expected {want:?}, got {:?}", r.op, got.err())),
        }
        if matches!(r.op, Op::Const | Op::Input) {
            if gpu::postfix_opcode(r.op).is_some() {
                bad.push(format!("{:?}: postfix opcode present", r.op));
            }
            continue;
        }
        match gpu::postfix_opcode(r.op) {
            Some((code, arity)) => {
                if r.device != H
                    || arity != r.op.arity()
                    || gpu::opcode_op(code) != Some(r.op)
                {
                    bad.push(format!("{:?}: postfix ({code}, {arity})", r.op));
                }
            }
            None => {
                if r.device == H {
                    bad.push(format!("{:?}: postfix opcode missing", r.op));
                }
            }
        }
    }
    assert!(bad.is_empty(), "device compiler: {bad:?}");
}
