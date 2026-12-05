//! Input and output vectors of the functions that have a Lean model under `formal/`.
//!
//! Each generator calls the real library function. `tests/formal_sync.rs` compares
//! [`golden`] with the committed files under `formal/vectors/golden/`, and the Lean
//! program `rcsr_model_check` replays the same files against the Lean model.
//! The text format is `rcsr-vec 1`, described in `docs/formal-verification.md`.

use std::cmp::Ordering;
use std::fmt::Write;

use crate::flat_bound::rows::{
    class_of_value, classify, compile_check_program, row_iv, rule, settle_slot, square_iv, RowClass, RowIv, SlotState,
    Thresholds, CK_ABS, CK_ADD, CK_DIV, CK_EXP, CK_GAUSS, CK_GREATER, CK_IF, CK_LOGISTIC, CK_MAX, CK_MIN, CK_MUL, CK_NEG,
    CK_SQUARE, CK_SUB, CK_TANH, NAN_CERTAIN, NAN_MAYBE, NAN_NO, SLOT_UNDECIDED_CAP,
};
use crate::trading::{BandSpec, FitnessBook, FitnessTotals, TradingRows, TradingSpec};

/// Lines of a committed golden file.
pub const GOLDEN_COUNT: usize = 4096;
/// Seed of the committed golden files.
pub const GOLDEN_SEED: u64 = 0x5eed_0001;
/// A list model of project P3 holds `count / LIST_SCALE` lines when `count` vectors are asked for.
pub const LIST_SCALE: usize = 64;
/// From this count on a file of a list model of project P3 also holds the large cases (bulk flow only).
pub const BULK_MIN: usize = 50_000;
/// Models with a generator, in file order.
pub const MODELS: &[&str] = &[
    "cmp_error",
    "ulps_step",
    "f64_add",
    "f64_sub",
    "band_next",
    "row_rule",
    "thresholds_new",
    "classify",
    "class_of_value",
    "intervals_reaches",
    "intervals_interval_reaches",
    "intervals_inside",
    "intervals_role",
    "intervals_effective",
    "intervals_window_in_sample",
    "lockbox_box",
    "lockbox_guard",
    "lockbox_declared",
    "cpcv_hole",
    "cpcv_usable",
    "cpcv_slice",
    "settle_slot",
    "book_totals",
    "book_block_totals",
    "book_band_pass",
];

mod split;

const SIGN: u64 = 0x8000_0000_0000_0000;
const TOP: u64 = 0x7ff0_0000_0000_0000;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn pick(&mut self, items: &[u64]) -> u64 {
        items[(self.next() % items.len() as u64) as usize]
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A value in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Bit patterns every float input is tried on: zeros, subnormal edges, 1, `MAX`, infinities,
/// quiet, signalling and all-ones NaN, each with both signs.
pub fn base_values() -> Vec<u64> {
    let magnitudes: [u64; 11] = [
        0,
        1,
        0x000f_ffff_ffff_ffff,
        0x0010_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x7fef_ffff_ffff_ffff,
        TOP,
        TOP + 1,
        0x7ff8_0000_0000_0000,
        0x7ff8_0000_0000_0001,
        0x7fff_ffff_ffff_ffff,
    ];
    let mut out = Vec::new();
    for m in magnitudes {
        out.push(m);
        out.push(m | SIGN);
    }
    out
}

/// [`base_values`] plus the 64 neighbours of zero and of `+inf` on each side, with both signs.
pub fn directed_values() -> Vec<u64> {
    let mut out = base_values();
    for d in 1..=64u64 {
        for m in [d, TOP - d, TOP + d] {
            out.push(m);
            out.push(m | SIGN);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn ordering_code(o: Ordering) -> u64 {
    match o {
        Ordering::Less => 0,
        Ordering::Equal => 1,
        Ordering::Greater => 2,
    }
}

fn cmp_error_row(a: u64, b: u64) -> [u64; 3] {
    [a, b, ordering_code(crate::error_order::cmp_error(f64::from_bits(a), f64::from_bits(b)))]
}

fn cmp_error_rows(count: usize, seed: u64) -> Vec<[u64; 3]> {
    let base = base_values();
    let directed = directed_values();
    let mut rows = Vec::new();
    for &a in &base {
        for &b in &base {
            rows.push(cmp_error_row(a, b));
        }
    }
    for &v in &directed {
        for anchor in [0, TOP] {
            rows.push(cmp_error_row(v, anchor));
            rows.push(cmp_error_row(anchor, v));
        }
    }
    let mut rng = SplitMix64(seed);
    while rows.len() < count {
        let a = if rng.next() % 3 == 0 { rng.pick(&directed) } else { rng.next() };
        let b = match rng.next() % 8 {
            0 => a ^ (1 << (rng.next() % 64)),
            1 | 2 => rng.pick(&directed),
            _ => rng.next(),
        };
        rows.push(cmp_error_row(a, b));
    }
    rows
}

/// A NaN result is written as this pattern: Rust does not fix the sign or the payload of a NaN result.
const QNAN: u64 = 0x7ff8_0000_0000_0000;

fn canon(v: f64) -> u64 {
    if v.is_nan() {
        QNAN
    } else {
        v.to_bits()
    }
}

fn f64_add_row(a: u64, b: u64) -> [u64; 3] {
    [a, b, canon(f64::from_bits(a) + f64::from_bits(b))]
}

fn f64_sub_row(a: u64, b: u64) -> [u64; 3] {
    [a, b, canon(f64::from_bits(a) - f64::from_bits(b))]
}

/// Second operands that make alignment shifts, cancellation and rounding ties likely for `a`.
fn near_operand(rng: &mut SplitMix64, a: u64, directed: &[u64]) -> u64 {
    match rng.next() % 8 {
        0 | 1 | 2 => {
            let ea = (a >> 52) & 0x7ff;
            let eb = (ea + rng.next() % 120 + 2047 - 60) % 2047;
            (rng.next() & 0x800f_ffff_ffff_ffff) | (eb << 52)
        }
        3 => a ^ (1 << (rng.next() % 64)),
        4 => a ^ SIGN,
        5 => rng.pick(directed),
        _ => rng.next(),
    }
}

fn f64_arith_rows(row: fn(u64, u64) -> [u64; 3], count: usize, seed: u64) -> Vec<[u64; 3]> {
    let base = base_values();
    let directed = directed_values();
    let mut rows = Vec::new();
    for &a in &base {
        for &b in &base {
            rows.push(row(a, b));
        }
    }
    for &v in &directed {
        for anchor in [0x3ff0_0000_0000_0000, 0x7fef_ffff_ffff_ffff] {
            rows.push(row(v, anchor));
            rows.push(row(anchor, v));
        }
    }
    let mut rng = SplitMix64(seed);
    while rows.len() < count {
        let a = if rng.next() % 4 == 0 { rng.pick(&directed) } else { rng.next() };
        let b = near_operand(&mut rng, a, &directed);
        rows.push(row(a, b));
    }
    rows
}

/// Steps every `ulps_step` input is tried with.
pub fn directed_steps() -> Vec<i64> {
    let top = TOP as i64;
    vec![
        0,
        1,
        -1,
        2,
        -2,
        63,
        -63,
        64,
        -64,
        65,
        -65,
        i32::MAX as i64,
        i32::MIN as i64,
        i64::MAX,
        i64::MIN,
        i64::MIN + 1,
        top,
        -top,
        top - 1,
        1 << 62,
        -(1 << 62),
    ]
}

fn ulps_step_row(v: u64, k: i64) -> [u64; 3] {
    [v, k as u64, crate::flat_bound::rows::ulps_step(f64::from_bits(v), k).to_bits()]
}

fn ulps_step_rows(count: usize, seed: u64) -> Vec<[u64; 3]> {
    let base = base_values();
    let directed = directed_values();
    let steps = directed_steps();
    let mut rows = Vec::new();
    for &v in &base {
        for &k in &steps {
            rows.push(ulps_step_row(v, k));
        }
    }
    for &v in &directed {
        for k in [64, -64, 1, -1] {
            rows.push(ulps_step_row(v, k));
        }
    }
    let mut rng = SplitMix64(seed);
    while rows.len() < count {
        let v = if rng.next() % 4 == 0 { rng.pick(&directed) } else { rng.next() };
        let k = match rng.next() % 4 {
            0 => steps[(rng.next() % steps.len() as u64) as usize],
            1 => (rng.next() % 257) as i64 - 128,
            2 => (rng.next() as i64) >> (rng.next() % 64),
            _ => rng.next() as i64,
        };
        rows.push(ulps_step_row(v, k));
    }
    rows
}

fn band_next_row(threshold: u64, band: u64, min_hold: u64, long: u64, held: u64, score: u64) -> Vec<u64> {
    let p = crate::trading_gpu::BandParams {
        threshold: f64::from_bits(threshold),
        band: f64::from_bits(band),
        min_hold: min_hold as usize,
    };
    let s = p.next(crate::trading_gpu::BandState { long: long != 0, held: held as usize }, f64::from_bits(score));
    vec![threshold, band, min_hold, long, held, score, s.long as u64, s.held as u64]
}

/// The two thresholds of a parameter pair and their neighbours, as scores.
fn threshold_scores(threshold: u64, band: u64) -> [u64; 6] {
    let (t, b) = (f64::from_bits(threshold), f64::from_bits(band));
    let (e, s) = (t + b, t - b);
    [e.to_bits(), e.next_up().to_bits(), e.next_down().to_bits(), s.to_bits(), s.next_up().to_bits(), s.next_down().to_bits()]
}

fn band_next_rows(count: usize, seed: u64) -> Vec<Vec<u64>> {
    let base = base_values();
    let thresholds = [0.0f64, 1.0, -1.5].map(f64::to_bits);
    let bands = [0.0f64, 0.5, 1e-320].map(f64::to_bits);
    let states: [(u64, u64); 3] = [(0, 0), (1, 1), (1, 2)];
    let mut rows = Vec::new();
    for &t in &thresholds {
        for &b in &bands {
            for hold in [1u64, 2] {
                for &(long, held) in &states {
                    for &score in base.iter().chain(threshold_scores(t, b).iter()) {
                        rows.push(band_next_row(t, b, hold, long, held, score));
                    }
                }
            }
        }
    }
    let wide_t = [0.0f64, -0.0, 1.0, -1.5, 1e300, f64::MAX, f64::INFINITY, f64::NAN].map(f64::to_bits);
    let wide_b = [0.0f64, -0.0, 0.5, 1e-320, 1e308, -1.0, f64::INFINITY, f64::NAN].map(f64::to_bits);
    let holds = [0u64, 1, 2, 12, u64::MAX];
    let helds = [0u64, 1, 2, 11, 12, 13, u64::MAX - 1, u64::MAX];
    let mut rng = SplitMix64(seed);
    while rows.len() < count {
        let (t, b) = if rng.next() % 4 == 0 { (rng.pick(&wide_t), rng.pick(&wide_b)) } else { (rng.pick(&thresholds), rng.pick(&bands)) };
        let hold = rng.pick(&holds);
        let (long, held) = (rng.next() % 2, rng.pick(&helds));
        let score = match rng.next() % 4 {
            0 => rng.pick(&base),
            1 | 2 => rng.pick(&threshold_scores(t, b)),
            _ => rng.next(),
        };
        rows.push(band_next_row(t, b, hold, long, held, score));
    }
    rows
}

/// Operator words of the one-operand rules, in file order.
const ROW_UNARY: [u32; 7] = [CK_NEG, CK_ABS, CK_SQUARE, CK_EXP, CK_TANH, CK_LOGISTIC, CK_GAUSS];
/// Operator words of all 15 rules.
const ROW_OPS: [u32; 15] = [
    CK_NEG, CK_ABS, CK_SQUARE, CK_EXP, CK_TANH, CK_LOGISTIC, CK_GAUSS, CK_ADD, CK_SUB, CK_MUL, CK_DIV, CK_MIN,
    CK_MAX, CK_GREATER, CK_IF,
];

/// 28 endpoint values: zeros, subnormal and normal limits, the division guard, 1, 700, the
/// largest finite value and the infinities, with the neighbours of the guard, 1 and 700.
pub fn row_endpoints() -> Vec<f64> {
    let mut v = Vec::new();
    for m in [0.0f64, 5e-324, f64::MIN_POSITIVE, 1e-12, 1.0, 700.0, f64::MAX, f64::INFINITY] {
        for s in [1.0f64, -1.0] {
            let x = m * s;
            v.push(x);
            if m == 1e-12 || m == 1.0 || m == 700.0 {
                v.push(x.next_up());
                v.push(x.next_down());
            }
        }
    }
    v
}

/// The two libm values the rule of `op` reads, at its first and second libm argument; zeros
/// for a rule without a libm call.
fn row_libm(op: u32, a: RowIv) -> (f64, f64) {
    match op {
        CK_EXP => (a.lo.exp(), a.hi.exp()),
        CK_TANH => (a.lo.tanh(), a.hi.tanh()),
        CK_LOGISTIC => ((-a.hi).exp(), (-a.lo).exp()),
        CK_GAUSS => {
            let (slo, shi) = square_iv(a.lo, a.hi);
            ((-shi).exp(), (-slo).exp())
        }
        _ => (0.0, 0.0),
    }
}

/// An output endpoint: never NaN, and a zero of either sign is written as `+0.0`.
fn row_endpoint_bits(v: f64) -> u64 {
    assert!(!v.is_nan(), "a rule returned a NaN endpoint");
    if v == 0.0 {
        0
    } else {
        v.to_bits()
    }
}

fn row_rule_row(op: u32, a: RowIv, b: RowIv, c: RowIv) -> [u64; 15] {
    let o = rule(op, a, b, c);
    let (l1, l2) = row_libm(op, a);
    [
        op as u64,
        a.lo.to_bits(),
        a.hi.to_bits(),
        a.nan as u64,
        b.lo.to_bits(),
        b.hi.to_bits(),
        b.nan as u64,
        c.lo.to_bits(),
        c.hi.to_bits(),
        c.nan as u64,
        l1.to_bits(),
        l2.to_bits(),
        row_endpoint_bits(o.lo),
        row_endpoint_bits(o.hi),
        o.nan as u64,
    ]
}

/// Directed rows: every one-operand rule on every endpoint value as a point, in each NaN state,
/// and `div` around the guard.
fn row_rule_directed() -> Vec<[u64; 15]> {
    let z = RowIv { lo: 0.0, hi: 0.0, nan: NAN_NO };
    let mut rows = Vec::new();
    for op in ROW_UNARY {
        for v in row_endpoints() {
            for nan in [NAN_NO, NAN_MAYBE, NAN_CERTAIN] {
                rows.push(row_rule_row(op, RowIv { lo: v, hi: v, nan }, z, z));
            }
        }
    }
    // `div` around the guard: every divisor interval with both ends within the guard zone
    // or next to it, for a point numerator and for the full line.
    let near: Vec<f64> = row_endpoints().into_iter().filter(|v| v.abs() <= 1e-12f64.next_up()).collect();
    for a in [RowIv { lo: 1.0, hi: 1.0, nan: NAN_NO }, RowIv { lo: f64::NEG_INFINITY, hi: f64::INFINITY, nan: NAN_NO }] {
        for &lo in &near {
            for &hi in &near {
                rows.push(row_rule_row(CK_DIV, a, RowIv { lo, hi, nan: NAN_NO }, z));
            }
        }
    }
    rows
}

fn row_rule_rows(count: usize, seed: u64) -> Vec<[u64; 15]> {
    let g = row_endpoints();
    let mut rows = row_rule_directed();
    let mut r = SplitMix64(seed);
    let pick = |r: &mut SplitMix64| RowIv {
        lo: g[(r.next() % g.len() as u64) as usize],
        hi: g[(r.next() % g.len() as u64) as usize],
        nan: (r.next() % 3) as u8,
    };
    while rows.len() < count {
        let op = ROW_OPS[(r.next() % 15) as usize];
        let (a, b, c) = (pick(&mut r), pick(&mut r), pick(&mut r));
        rows.push(row_rule_row(op, a, b, c));
    }
    rows
}

fn thresholds_new_row(threshold: u64, band: u64) -> Vec<u64> {
    match Thresholds::new(f64::from_bits(threshold), f64::from_bits(band)) {
        Some(t) => vec![threshold, band, 1, t.enter.to_bits(), t.stay.to_bits()],
        None => vec![threshold, band, 0, 0, 0],
    }
}

fn thresholds_new_rows(count: usize, seed: u64) -> Vec<Vec<u64>> {
    let base = base_values();
    let directed = directed_values();
    let mut rows = Vec::new();
    for &a in &base {
        for &b in &base {
            rows.push(thresholds_new_row(a, b));
        }
    }
    let mut rng = SplitMix64(seed);
    while rows.len() < count {
        let a = if rng.next() % 4 == 0 { rng.pick(&directed) } else { rng.next() };
        let b = near_operand(&mut rng, a, &directed) & if rng.next() % 4 == 0 { u64::MAX } else { !SIGN };
        rows.push(thresholds_new_row(a, b));
    }
    rows
}

fn class_code(c: RowClass) -> u64 {
    match c {
        RowClass::Nonfinite => 0,
        RowClass::Enter => 1,
        RowClass::Stay => 2,
        RowClass::Neither => 3,
        RowClass::Undecided => 4,
    }
}

fn classify_row(lo: u64, hi: u64, nan: u64, enter: u64, stay: u64) -> Vec<u64> {
    let v = RowIv { lo: f64::from_bits(lo), hi: f64::from_bits(hi), nan: nan as u8 };
    let t = Thresholds { enter: f64::from_bits(enter), stay: f64::from_bits(stay) };
    vec![lo, hi, nan, enter, stay, class_code(classify(v, t))]
}

fn class_of_value_row(p: u64, enter: u64, stay: u64) -> Vec<u64> {
    let t = Thresholds { enter: f64::from_bits(enter), stay: f64::from_bits(stay) };
    vec![p, enter, stay, class_code(class_of_value(f64::from_bits(p), t))]
}

/// Threshold pairs `(enter, stay)`: equal, ordered, reversed, the two zeros, the extremes, a NaN.
fn threshold_pairs() -> [(u64, u64); 6] {
    [(1.0f64, 1.0f64), (1.5, 0.5), (0.5, 1.5), (0.0, -0.0), (f64::MAX, f64::MIN), (f64::NAN, 0.0)].map(|(e, s)| (e.to_bits(), s.to_bits()))
}

fn classify_rows(count: usize, seed: u64) -> Vec<Vec<u64>> {
    let ends = [f64::NEG_INFINITY, f64::MIN, -1.0, -0.0, 0.0, 1e-310, 0.5, 1.0, 1.5, 2.0, f64::MAX, f64::INFINITY, f64::NAN].map(f64::to_bits);
    let pairs = threshold_pairs();
    let directed = directed_values();
    let mut rows = Vec::new();
    for &lo in &ends {
        for &hi in &ends {
            for nan in 0..3u64 {
                for &(e, s) in &pairs {
                    rows.push(classify_row(lo, hi, nan, e, s));
                }
            }
        }
    }
    let mut rng = SplitMix64(seed);
    while rows.len() < count {
        let (e, s) = if rng.next() % 2 == 0 { pairs[rng.below(pairs.len())] } else { (rng.next(), rng.next()) };
        let near = [e, s, f64::from_bits(e).next_up().to_bits(), f64::from_bits(e).next_down().to_bits(), f64::from_bits(s).next_up().to_bits(), f64::from_bits(s).next_down().to_bits()];
        let end = |rng: &mut SplitMix64| match rng.next() % 4 {
            0 => rng.pick(&ends),
            1 | 2 => rng.pick(&near),
            _ => if rng.next() % 2 == 0 { rng.pick(&directed) } else { rng.next() },
        };
        let (lo, hi) = (end(&mut rng), end(&mut rng));
        rows.push(classify_row(lo, hi, rng.next() % 3, e, s));
    }
    rows
}

fn class_of_value_rows(count: usize, seed: u64) -> Vec<Vec<u64>> {
    let pairs = threshold_pairs();
    let directed = directed_values();
    let mut rows = Vec::new();
    for &p in &directed {
        for &(e, s) in &pairs {
            rows.push(class_of_value_row(p, e, s));
        }
    }
    let mut rng = SplitMix64(seed);
    while rows.len() < count {
        let (e, s) = if rng.next() % 2 == 0 { pairs[rng.below(pairs.len())] } else { (rng.next(), rng.next()) };
        let near = [e, s, f64::from_bits(e).next_up().to_bits(), f64::from_bits(e).next_down().to_bits(), f64::from_bits(s).next_up().to_bits(), f64::from_bits(s).next_down().to_bits()];
        let p = match rng.next() % 4 {
            0 => rng.pick(&directed),
            1 | 2 => rng.pick(&near),
            _ => rng.next(),
        };
        rows.push(class_of_value_row(p, e, s));
    }
    rows
}

fn state_code(s: &SlotState) -> u64 {
    match s {
        SlotState::Inf => 0,
        SlotState::Settled => 1,
        SlotState::Unsettled => 2,
    }
}

/// One `settle_slot` vector over the program `exp(x0)`. `kinds[row]` picks the column value: 0 far below
/// both thresholds, 1 between them, 2 far above, 3 at the enter threshold (undecided), 4 at the stay
/// threshold (undecided), 5 NaN, 6 `+inf`. `values[row]` is what the patch reads for the row.
fn settle_slot_line(kinds: &[u8], values: &[u64]) -> String {
    use crate::expr::{input, node, Op};
    let n = kinds.len();
    let (x_enter, x_stay) = (1.0f64, 0.5f64);
    let t = Thresholds { enter: x_enter.exp(), stay: x_stay.exp() };
    let col: Vec<f64> = kinds
        .iter()
        .map(|k| match k {
            0 => -3.0,
            1 => 0.75,
            2 => 4.0,
            3 => x_enter,
            4 => x_stay,
            5 => f64::NAN,
            _ => f64::INFINITY,
        })
        .collect();
    let cols = vec![col];
    let words = compile_check_program(&node(Op::Exp, vec![input(0)]), 1).expect("exp(x0) has a check program");
    let ivs: Vec<RowIv> = (0..n).map(|row| row_iv(&words, &|k| cols[k][row])).collect();
    let out = settle_slot(&words, &cols, n, t, |row| f64::from_bits(values[row]));
    line(&[
        Field::W(n as u64),
        Field::W(t.enter.to_bits()),
        Field::W(t.stay.to_bits()),
        Field::L(ivs.iter().map(|v| v.lo.to_bits()).collect()),
        Field::L(ivs.iter().map(|v| v.hi.to_bits()).collect()),
        Field::L(ivs.iter().map(|v| v.nan as u64).collect()),
        Field::L(values.to_vec()),
        Field::W(state_code(&out.state)),
        Field::L(out.enter.iter().map(|&w| w as u64).collect()),
        Field::L(out.stay.iter().map(|&w| w as u64).collect()),
        Field::L(out.undecided.iter().map(|&r| r as u64).collect()),
        Field::W(out.patched_nonfinite as u64),
    ])
}

/// Values the patch may read: below, between and above the thresholds, at them, and non-finite ones.
fn patch_values() -> [u64; 9] {
    [-1.0f64, 2.0, 5.0, 1.0f64.exp(), 0.5f64.exp(), f64::MAX, f64::MIN, f64::NAN, f64::INFINITY].map(f64::to_bits)
}

fn settle_slot_lines(want: usize, large: bool, seed: u64) -> Vec<String> {
    let finite = &patch_values()[..7];
    let all = patch_values();
    let mut lines = Vec::new();
    // Directed: every row count around a word boundary, each with only decided rows, with undecided rows
    // patched finite, and with one non-finite patch value.
    for n in [0usize, 1, 31, 32, 33, 64, 65] {
        let decided: Vec<u8> = (0..n).map(|i| (i % 3) as u8).collect();
        let mixed: Vec<u8> = (0..n).map(|i| (i % 5) as u8).collect();
        let vals: Vec<u64> = (0..n).map(|i| finite[i % finite.len()]).collect();
        lines.push(settle_slot_line(&decided, &vals));
        lines.push(settle_slot_line(&mixed, &vals));
        let mut bad = vals.clone();
        if n > 4 {
            bad[4] = f64::NAN.to_bits();
        }
        lines.push(settle_slot_line(&mixed, &bad));
    }
    if large {
        // The cap: exactly SLOT_UNDECIDED_CAP undecided rows settle, one more does not.
        for n in [SLOT_UNDECIDED_CAP, SLOT_UNDECIDED_CAP + 1, 2 * SLOT_UNDECIDED_CAP + 1] {
            let und: Vec<u8> = vec![3; n];
            let vals: Vec<u64> = (0..n).map(|i| finite[i % finite.len()]).collect();
            lines.push(settle_slot_line(&und, &vals));
            let half: Vec<u8> = (0..n).map(|i| if i % 2 == 0 { 4 } else { 2 }).collect();
            lines.push(settle_slot_line(&half, &vals));
        }
    }
    let mut rng = SplitMix64(seed);
    while lines.len() < want {
        let n = 1 + rng.below(96);
        let nonfinite_rows = rng.next() % 4 == 0;
        let nonfinite_values = rng.next() % 4 == 0;
        let kinds: Vec<u8> = (0..n)
            .map(|_| if nonfinite_rows && rng.next() % 16 == 0 { 5 + (rng.next() % 2) as u8 } else { (rng.next() % 5) as u8 })
            .collect();
        let vals: Vec<u64> = (0..n).map(|_| if nonfinite_values && rng.next() % 8 == 0 { rng.pick(&all) } else { rng.pick(finite) }).collect();
        lines.push(settle_slot_line(&kinds, &vals));
    }
    lines
}

/// A training slice of `n` rows in `groups` groups with seeded returns, as a fitness book without mask and
/// layer and with a score-unit band. `None` when the constructor refuses it (no positive hindsight bound).
fn fixture_book(rng: &mut SplitMix64, n: usize, groups: usize, blocks: usize, threshold: f64, band: f64, hold: usize) -> Option<FitnessBook> {
    let per = (n / groups).max(1);
    let mut rows = TradingRows::default();
    let mut ret = Vec::with_capacity(n);
    for i in 0..n {
        let g = (i / per).min(groups - 1);
        rows.group.push(g as u64);
        rows.time.push(1.6e9 + 900.0 * (i - g * per) as f64);
        ret.push(0.004 * (rng.unit() - 0.5) + 0.003 * (rng.unit() - 0.5));
    }
    let spec = TradingSpec { cost_bps: 2.0, min_trades: 0, threshold, band: BandSpec::score(band), min_holding: hold, ..Default::default() };
    FitnessBook::with_blocks(&crate::data::TradingSlice { rows, ret }, &spec, 900.0, blocks, 1.0).ok()
}

/// A prediction vector for `book`: scores on the two thresholds, one step next to them, around them and,
/// when `nonfinite`, some NaN and infinite scores.
fn fixture_pred(rng: &mut SplitMix64, book: &FitnessBook, band: f64, nonfinite: bool) -> Vec<f64> {
    let t = book.threshold();
    let marks = [t + band, t - band, (t + band).next_up(), (t - band).next_down(), (t - band).next_up(), t];
    (0..book.len())
        .map(|_| match rng.next() % 16 {
            0 if nonfinite => [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][rng.below(3)],
            1..=3 => marks[rng.below(marks.len())],
            _ => t + (rng.unit() - 0.5) * (4.0 * band + 1.0),
        })
        .collect()
}

fn book_line(book: &FitnessBook, band: f64, per_block: bool, pred: &[f64], totals: &[FitnessTotals]) -> String {
    line(&[
        Field::W(book.threshold().to_bits()),
        Field::W(band.to_bits()),
        Field::W(book.min_hold() as u64),
        Field::W(per_block as u64),
        Field::W(book.blocks() as u64),
        Field::L(book.excess().iter().map(|e| e.to_bits()).collect()),
        Field::L(book.flags().iter().map(|&f| f as u64).collect()),
        Field::L((0..book.len()).map(|i| book.block_of(i) as u64).collect()),
        Field::L(pred.iter().map(|p| p.to_bits()).collect()),
        Field::L(totals.iter().map(|t| canon(t.gross)).collect()),
        Field::L(totals.iter().map(|t| t.flips).collect()),
        Field::L(totals.iter().map(|t| t.exits).collect()),
        Field::L(totals.iter().map(|t| t.long_rows).collect()),
        Field::L(totals.iter().map(|t| t.nonfinite as u64).collect()),
    ])
}

/// The `(band, min_hold)` pairs of the directed cases: plain, minimum hold only, band and hold, band only.
const BOOK_PAIRS: [(f64, usize); 4] = [(0.0, 1), (0.0, 12), (1e-3, 8), (0.25, 1)];
/// Draws of the returns for one directed or large case before it is left out.
const BOOK_TRIES: usize = 64;

fn book_lines(model: &str, want: usize, large: bool, seed: u64) -> Vec<String> {
    let mut rng = SplitMix64(seed);
    let mut lines = Vec::new();
    let case = |rng: &mut SplitMix64, n: usize, groups: usize, blocks: usize, pair: (f64, usize), nonfinite: bool| -> Option<String> {
        let threshold = [0.0, 0.0625, -0.03125][rng.below(3)];
        let book = fixture_book(rng, n, groups, blocks, threshold, pair.0, pair.1)?;
        Some(match model {
            "book_totals" => {
                let pred = fixture_pred(rng, &book, pair.0, nonfinite);
                book_line(&book, book.band(), false, &pred, &[book.totals(&pred)])
            }
            "book_block_totals" => {
                let pred = fixture_pred(rng, &book, pair.0, nonfinite);
                book_line(&book, book.band(), true, &pred, &book.block_totals(&pred))
            }
            _ => {
                // `band_pass` takes its band as an argument: half the cases draw it from three values, one of which can be the book's.
                let band = if rng.next() % 2 == 0 { pair.0 } else { [0.0, 1e-3, 0.125][rng.below(3)] };
                let per_block = rng.next() % 2 == 0;
                let pred = fixture_pred(rng, &book, band, nonfinite);
                book_line(&book, band, per_block, &pred, &book.band_pass(&pred, band, per_block))
            }
        })
    };
    for n in [1usize, 2, 31, 32, 33, 40] {
        for (i, &pair) in BOOK_PAIRS.iter().enumerate() {
            let (groups, blocks) = (1 + (n > 8) as usize * (i % 3), 1 + (n > 8) as usize * (i % 4));
            lines.extend((0..BOOK_TRIES).find_map(|_| case(&mut rng, n, groups, blocks, pair, i == 3)));
        }
    }
    if large {
        // The segment edges, six segments (more than half of the warps) and nine (the warp index wraps).
        for n in [8_191usize, 8_192, 8_193, 41_060, 70_000, 70_000, 70_000] {
            for &pair in &BOOK_PAIRS[..3] {
                lines.extend((0..BOOK_TRIES).find_map(|_| case(&mut rng, n, 8, 8, pair, false)));
            }
        }
    }
    while lines.len() < want {
        let n = 1 + rng.below(48);
        let groups = 1 + rng.below(3.min(n));
        let blocks = 1 + rng.below(4);
        let pair = BOOK_PAIRS[rng.below(BOOK_PAIRS.len())];
        let nonfinite = rng.next() % 4 == 0;
        lines.extend(case(&mut rng, n, groups, blocks, pair, nonfinite));
    }
    lines.truncate(want);
    lines
}

/// Rows a file of `model` always holds, whatever the count asked for.
pub fn directed_len(model: &str) -> Option<usize> {
    let (b, d) = (base_values().len(), directed_values().len());
    match model {
        "cmp_error" => Some(b * b + 4 * d),
        "f64_add" | "f64_sub" => Some(b * b + 4 * d),
        "ulps_step" => Some(b * directed_steps().len() + 4 * d),
        "band_next" => Some(3 * 3 * 2 * 3 * (b + 6)),
        "row_rule" => Some(row_rule_directed().len()),
        "thresholds_new" => Some(b * b),
        "classify" => Some(13 * 13 * 3 * 6),
        "class_of_value" => Some(d * 6),
        "settle_slot" => Some(21),
        "book_totals" | "book_block_totals" | "book_band_pass" => Some(24),
        _ => split::directed_len(model),
    }
}

/// The text after `sig=` in the header of a file of `model`.
pub fn sig(model: &str) -> Option<&'static str> {
    match model {
        "cmp_error" | "ulps_step" | "f64_add" | "f64_sub" => Some("w,w->w"),
        "band_next" => Some("w,w,w,w,w,w->w,w"),
        "row_rule" => Some("w,w,w,w,w,w,w,w,w,w,w,w->w,w,w"),
        "thresholds_new" => Some("w,w->w,w,w"),
        "classify" => Some("w,w,w,w,w->w"),
        "class_of_value" => Some("w,w,w->w"),
        "settle_slot" => Some("w,w,w,[w],[w],[w],[w]->w,[w],[w],[w],w"),
        "book_totals" | "book_block_totals" | "book_band_pass" => Some("w,w,w,w,w,[w],[w],[w],[w]->[w],[w],[w],[w],[w]"),
        _ => split::sig(model),
    }
}

/// Vector lines of the file of `model` when `count` vectors are asked for: `count / LIST_SCALE` for a
/// list model of project P3, whose lines hold whole slots or books, and `count` for every other model.
pub fn lines_for(model: &str, count: usize) -> Option<usize> {
    sig(model)?;
    Some(if matches!(model, "settle_slot" | "book_totals" | "book_block_totals" | "book_band_pass") { count / LIST_SCALE } else { count })
}

fn word_line(words: &[u64]) -> String {
    let words: Vec<String> = words.iter().map(|w| format!("{w:016x}")).collect();
    words.join(" ")
}

/// One field of a vector line: a word or a list of words.
enum Field {
    W(u64),
    L(Vec<u64>),
}

fn line(fields: &[Field]) -> String {
    let mut s = String::new();
    for f in fields {
        if !s.is_empty() {
            s.push(' ');
        }
        match f {
            Field::W(w) => write!(s, "{w:016x}").expect("write to a String"),
            Field::L(ws) => {
                s.push('[');
                for w in ws {
                    write!(s, " {w:016x}").expect("write to a String");
                }
                s.push_str(" ]");
            }
        }
    }
    s
}

/// The text of a vector file with exactly `lines_for(model, count)` vector lines. `None` for an
/// unknown model or when that is below [`directed_len`].
pub fn vectors(model: &str, count: usize, seed: u64) -> Option<String> {
    let want = lines_for(model, count)?;
    if want < directed_len(model)? {
        return None;
    }
    let large = count >= BULK_MIN;
    let rows: Vec<String> = match model {
        "cmp_error" => cmp_error_rows(count, seed).iter().map(|r| word_line(r)).collect(),
        "f64_add" => f64_arith_rows(f64_add_row, count, seed).iter().map(|r| word_line(r)).collect(),
        "f64_sub" => f64_arith_rows(f64_sub_row, count, seed).iter().map(|r| word_line(r)).collect(),
        "ulps_step" => ulps_step_rows(count, seed).iter().map(|r| word_line(r)).collect(),
        "band_next" => band_next_rows(count, seed).iter().map(|r| word_line(r)).collect(),
        "row_rule" => row_rule_rows(count, seed).iter().map(|r| word_line(r)).collect(),
        "thresholds_new" => thresholds_new_rows(count, seed).iter().map(|r| word_line(r)).collect(),
        "classify" => classify_rows(count, seed).iter().map(|r| word_line(r)).collect(),
        "class_of_value" => class_of_value_rows(count, seed).iter().map(|r| word_line(r)).collect(),
        "settle_slot" => settle_slot_lines(want, large, seed),
        "book_totals" | "book_block_totals" | "book_band_pass" => book_lines(model, want, large, seed),
        _ => split::lines(model, count, seed)?,
    };
    let mut text = format!("rcsr-vec 1 {model} sig={}\n", sig(model)?);
    for r in &rows {
        text.push_str(r);
        text.push('\n');
    }
    writeln!(text, "end {}", rows.len()).expect("write to a String");
    Some(text)
}

/// The text of the committed golden file of `model`.
pub fn golden(model: &str) -> Option<String> {
    vectors(model, GOLDEN_COUNT, GOLDEN_SEED)
}
