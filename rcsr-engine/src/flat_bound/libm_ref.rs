//! #1477: the host libm error of `exp` and `tanh`, measured against a
//! double-double reference that calls no libm function, and checked against
//! the widening condition `steps(E) <= ULPS` of the parent module.

use super::ULPS;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug)]
struct DD {
    hi: f64,
    lo: f64,
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

fn split(a: f64) -> (f64, f64) {
    let c = 134217729.0 * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

fn dd(a: f64) -> DD {
    DD { hi: a, lo: 0.0 }
}

fn add(a: DD, b: DD) -> DD {
    let (s1, s2) = two_sum(a.hi, b.hi);
    let (t1, t2) = two_sum(a.lo, b.lo);
    let (s1, s2) = quick_two_sum(s1, s2 + t1);
    let (hi, lo) = quick_two_sum(s1, s2 + t2);
    DD { hi, lo }
}

fn neg(a: DD) -> DD {
    DD { hi: -a.hi, lo: -a.lo }
}

fn sub(a: DD, b: DD) -> DD {
    add(a, neg(b))
}

fn mul(a: DD, b: DD) -> DD {
    let (p1, p2) = two_prod(a.hi, b.hi);
    let (hi, lo) = quick_two_sum(p1, p2 + (a.hi * b.lo + a.lo * b.hi));
    DD { hi, lo }
}

fn div(a: DD, b: DD) -> DD {
    let q1 = a.hi / b.hi;
    let r = sub(a, mul(b, dd(q1)));
    let q2 = r.hi / b.hi;
    let r = sub(r, mul(b, dd(q2)));
    let q3 = r.hi / b.hi;
    let (q1, q2) = quick_two_sum(q1, q2);
    add(DD { hi: q1, lo: q2 }, dd(q3))
}

fn pow2(n: i64) -> f64 {
    assert!((-1022..=1023).contains(&n));
    f64::from_bits(((n + 1023) as u64) << 52)
}

fn scale(a: DD, n: i64) -> DD {
    let (n1, n2) = (n / 2, n - n / 2);
    DD { hi: a.hi * pow2(n1) * pow2(n2), lo: a.lo * pow2(n1) * pow2(n2) }
}

const LN2: [f64; 3] = [6.931471805599452862e-01, 2.319046813846299558e-17, 5.707708438416212066e-34];
const INV_LN2: f64 = 1.4426950408889634;
const E_DD: DD = DD { hi: 2.718281828459045091e+00, lo: 1.445646891729250158e-16 };

/// `exp(x) = m * 2^k` with `m` a double-double near 1; `kshift` moves `k` for
/// the self-check of the three `ln 2` words.
fn exp_dd(x: f64, kshift: i64) -> (DD, i64) {
    let k = (x * INV_LN2 + 0.5).floor() as i64 + kshift;
    let kf = k as f64;
    let (p, e) = two_prod(kf, LN2[0]);
    let mut r = sub(dd(x), DD { hi: p, lo: e });
    let (p, e) = two_prod(kf, LN2[1]);
    r = sub(r, DD { hi: p, lo: e });
    r = sub(r, dd(kf * LN2[2]));
    r = DD { hi: r.hi / 256.0, lo: r.lo / 256.0 };
    let mut p = dd(1.0);
    for n in (1..=20).rev() {
        p = add(dd(1.0), div(mul(r, p), dd(n as f64)));
    }
    for _ in 0..8 {
        p = mul(p, p);
    }
    (p, k)
}

fn expm1_small(y: f64) -> DD {
    let mut p = dd(1.0);
    for n in (2..=36).rev() {
        p = add(dd(1.0), div(mul(dd(y), p), dd(n as f64)));
    }
    mul(dd(y), p)
}

/// `tanh(a)` for `0 < a <= 20`.
fn tanh_dd(a: f64) -> DD {
    let y = 2.0 * a;
    let em1 = if y < 0.5 {
        expm1_small(y)
    } else {
        let (m, k) = exp_dd(y, 0);
        sub(scale(m, k), dd(1.0))
    };
    div(em1, add(em1, dd(2.0)))
}

/// A second formula for `tanh`, through `1 - 2 / (exp(2a) + 1)`.
fn tanh_alt(a: f64) -> DD {
    let (m, k) = exp_dd(2.0 * a, 0);
    sub(dd(1.0), div(dd(2.0), add(scale(m, k), dd(1.0))))
}

/// `|y - z|` in ulps of `z`, the binade of the exact value.
fn err_ulps(y: f64, z: DD) -> f64 {
    if !y.is_finite() {
        return f64::INFINITY;
    }
    let a = z.hi.abs();
    let bits = a.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    if bits & ((1u64 << 52) - 1) == 0 && (z.lo != 0.0) && ((z.lo < 0.0) == (z.hi > 0.0)) {
        e -= 1;
    }
    let (d, de) = two_sum(y, -z.hi);
    ((d + (de - z.lo)) / pow2(e - 52)).abs()
}

#[derive(Clone, Copy, PartialEq)]
enum F {
    Exp,
    Tanh,
}

/// The one place the host libm is called.
fn lib(f: F, x: f64) -> f64 {
    match f {
        F::Exp => black_box(x).exp(),
        F::Tanh => black_box(x).tanh(),
    }
}

fn exp_err(x: f64) -> f64 {
    let y = lib(F::Exp, x);
    let (m, k) = exp_dd(x, 0);
    let (k1, k2) = (k / 2, k - k / 2);
    err_ulps(y * pow2(-k1) * pow2(-k2), m)
}

fn tanh_err(x: f64) -> f64 {
    let y = lib(F::Tanh, x);
    let t = tanh_dd(x.abs());
    err_ulps(y, if x < 0.0 { neg(t) } else { t })
}

/// Float steps one function needs: `3 floor(E) + c`, with `c` 0, 1, 2 for
/// `frac(E)` below 0.5, below 0.75, and from 0.75 up.
fn steps_needed(e: f64) -> u32 {
    let f = e - e.floor();
    3 * e.floor() as u32 + if f < 0.5 { 0 } else if f < 0.75 { 1 } else { 2 }
}

/// Ordered bit pattern of a float: adjacent floats differ by 1.
fn key(v: f64) -> i64 {
    let i = v.to_bits() as i64;
    if i < 0 { i64::MIN.wrapping_sub(i) } else { i }
}

struct Rng(u64);

impl Rng {
    fn u(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn unit(&mut self) -> f64 {
        (self.u() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Clone, Copy)]
struct Best {
    err: f64,
    x: f64,
    points: u64,
    brk: i64,
    brk_x: f64,
    clamp_viol: u64,
}

impl Best {
    fn new() -> Self {
        Best { err: 0.0, x: 0.0, points: 0, brk: 0, brk_x: 0.0, clamp_viol: 0 }
    }

    fn merge(&mut self, o: &Best) {
        if o.err > self.err {
            self.err = o.err;
            self.x = o.x;
        }
        if o.brk > self.brk {
            self.brk = o.brk;
            self.brk_x = o.brk_x;
        }
        self.points += o.points;
        self.clamp_viol += o.clamp_viol;
    }
}

fn in_domain(f: F, x: f64) -> bool {
    match f {
        F::Exp => (-708.0..=709.7).contains(&x),
        F::Tanh => x.abs() <= 20.0 && x.abs() >= 1e-12,
    }
}

fn observe(f: F, x: f64, b: &mut Best) {
    let e = match f {
        F::Exp => exp_err(x),
        F::Tanh => tanh_err(x),
    };
    b.points += 1;
    if e > b.err {
        b.err = e;
        b.x = x;
    }
    let y = lib(f, x);
    let bad = match f {
        F::Exp => (x <= 0.0 && y > 1.0) || y < 0.0,
        F::Tanh => y.abs() > 1.0,
    };
    b.clamp_viol += u64::from(bad);
}

/// Ascending run of consecutive doubles from `x0`. Also the largest drop of
/// the library value below its running maximum, in float steps.
fn sweep(f: F, x0: f64, len: u32, with_err: bool, b: &mut Best) {
    let mut x = x0;
    let mut top = i64::MIN;
    for _ in 0..len {
        if !in_domain(f, x) {
            break;
        }
        if with_err {
            observe(f, x, b);
        } else {
            b.points += 1;
        }
        let k = key(lib(f, x));
        if k > top {
            top = k;
        } else if top.saturating_sub(k) > b.brk {
            b.brk = top.saturating_sub(k);
            b.brk_x = x;
        }
        x = x.next_up();
    }
}

fn back(x: f64, n: u32) -> f64 {
    (0..n).fold(x, |v, _| v.next_down())
}

#[derive(Clone, Copy)]
enum Task {
    Random { f: F, exp2: i64, neg: bool, n: u64, seed: u64 },
    Sweeps { f: F, exp2: i64, neg: bool, runs: u32, len: u32, with_err: bool, seed: u64 },
    Around { f: F, x: f64, half: u32, with_err: bool },
}

fn run(t: Task) -> (F, Best) {
    let mut b = Best::new();
    match t {
        Task::Random { f, exp2, neg, n, seed } => {
            let mut r = Rng(seed);
            for _ in 0..n {
                let m = r.u() >> 12;
                let a = f64::from_bits((((exp2 + 1023) as u64) << 52) | m);
                let x = if neg { -a } else { a };
                if in_domain(f, x) {
                    observe(f, x, &mut b);
                }
            }
            (f, b)
        }
        Task::Sweeps { f, exp2, neg, runs, len, with_err, seed } => {
            let mut r = Rng(seed);
            for _ in 0..runs {
                let m = r.u() >> 12;
                let a = f64::from_bits((((exp2 + 1023) as u64) << 52) | m);
                sweep(f, if neg { -a } else { a }, len, with_err, &mut b);
            }
            (f, b)
        }
        Task::Around { f, x, half, with_err } => {
            sweep(f, back(x, half), 2 * half + 1, with_err, &mut b);
            (f, b)
        }
    }
}

const NAMED: &[(F, u64)] = &[
    (F::Exp, 0xC084_9F33_AD2C_1C58),
    (F::Exp, 0xC086_25F1_B359_729E),
    (F::Exp, 0x4072_E8F2_0CF3_CBE7),
    (F::Exp, 0xC051_8209_ECD1_9A8C),
    (F::Tanh, 0xBFCE_1102_5010_BA1C),
    (F::Tanh, 0xBFE1_9398_A9A2_4319),
    (F::Tanh, 0xBFCE_1345_5709_8E37),
    (F::Tanh, 0xBFCC_4164_4838_0DEB),
    (F::Tanh, 0xBFEF_DE5B_D276_9A01),
    (F::Tanh, 0xBFEF_B52E_C846_0D82),
    (F::Tanh, 0x4000_0CF9_F273_D840),
];

/// Sample sizes of one measurement. A zero count drops that kind of task.
#[derive(Clone, Copy)]
struct Plan {
    per_exp: u64,
    per_tanh: u64,
    runs: u32,
    len: u32,
    half: u32,
    with_err: bool,
}

fn tasks(p: Plan) -> Vec<Task> {
    let mut out = Vec::new();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        seed | 1
    };
    for neg in [false, true] {
        for e in -20..=9 {
            let (s1, s2) = (next(), next());
            if p.per_exp > 0 {
                out.push(Task::Random { f: F::Exp, exp2: e, neg, n: p.per_exp, seed: s1 });
            }
            if p.runs > 0 {
                out.push(Task::Sweeps { f: F::Exp, exp2: e, neg, runs: p.runs, len: p.len, with_err: p.with_err, seed: s2 });
            }
        }
        for e in -30..=4 {
            let n = if (-4..=1).contains(&e) { 4 * p.per_tanh } else { p.per_tanh };
            let (s1, s2) = (next(), next());
            if p.per_tanh > 0 {
                out.push(Task::Random { f: F::Tanh, exp2: e, neg, n, seed: s1 });
            }
            if p.runs > 0 {
                out.push(Task::Sweeps { f: F::Tanh, exp2: e, neg, runs: p.runs, len: p.len, with_err: p.with_err, seed: s2 });
            }
        }
    }
    if p.half > 0 {
        for &(f, bits) in NAMED {
            out.push(Task::Around { f, x: f64::from_bits(bits), half: p.half, with_err: p.with_err });
        }
    }
    out
}

/// Runs the tasks on `threads` threads and merges per function: `(exp, tanh)`.
fn measure(p: Plan, threads: usize) -> (Best, Best) {
    let list = tasks(p);
    let idx = AtomicUsize::new(0);
    let out = Mutex::new((Best::new(), Best::new()));
    let work = || loop {
        let i = idx.fetch_add(1, Ordering::Relaxed);
        if i >= list.len() {
            break;
        }
        let (f, b) = run(list[i]);
        let mut g = out.lock().unwrap();
        if f == F::Exp {
            g.0.merge(&b);
        } else {
            g.1.merge(&b);
        }
    };
    if threads <= 1 {
        work();
    } else {
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(work);
            }
        });
    }
    out.into_inner().unwrap()
}

fn report(name: &str, b: &Best) {
    eprintln!(
        "{name}: points {} max error {:.4} ulps at x bits {:#018x}; largest monotonicity drop {} steps at x bits {:#018x}; codomain violations {}",
        b.points,
        b.err,
        b.x.to_bits(),
        b.brk,
        b.brk_x.to_bits(),
        b.clamp_viol
    );
}

fn assert_within_budget(exp: &Best, tanh: &Best) {
    let e = exp.err.max(tanh.err);
    assert!(
        steps_needed(e) <= ULPS,
        "libm error E = {e:.4} ulps needs {} steps, ULPS = {ULPS}: exp {:.4} at {:#018x} over {} points, tanh {:.4} at {:#018x} over {} points",
        steps_needed(e),
        exp.err,
        exp.x.to_bits(),
        exp.points,
        tanh.err,
        tanh.x.to_bits(),
        tanh.points
    );
}

#[test]
fn reference_passes_its_self_checks() {
    let rel = |a: DD, b: DD| (sub(a, b).hi / b.hi).abs();
    let (m, k) = exp_dd(1.0, 0);
    assert!(rel(scale(m, k), E_DD) < 1e-29);
    let mut r = Rng(0x1234_5678_9abc_def1);
    for _ in 0..20_000 {
        let x = -708.0 + r.unit() * 1417.0;
        let (m0, k0) = exp_dd(x, 0);
        let (m1, k1) = exp_dd(x, 1);
        assert_eq!(k1, k0 + 1);
        assert!(rel(scale(m1, 1), m0) < 1e-28, "k-shift at {x:e}");
    }
    for _ in 0..5_000 {
        let a = 0.126 + r.unit() * 19.0;
        assert!(rel(tanh_dd(a), tanh_alt(a)) < 1e-27, "tanh formulas at {a:e}");
    }
    for _ in 0..20_000 {
        let s = r.unit() * 1e-3 + 1e-9;
        let s2 = s * s;
        let series = s * (1.0 - s2 / 3.0 + 2.0 * s2 * s2 / 15.0 - 17.0 * s2 * s2 * s2 / 315.0);
        assert!(((tanh_dd(s).hi - series) / series).abs() < 4e-16, "tanh series at {s:e}");
    }
}

/// Largest float step count from a high library value to a lower one across
/// one binade boundary, by brute force on a grid. `e100` is `E` in 1/100 ulp.
fn boundary_model(e100: i64) -> i64 {
    const G: i64 = 200;
    let span = 40 * G;
    let idx = |v: i64| if v >= 0 { v / (2 * G) } else { v / G };
    let tol = |z: i64| if z >= 0 { e100 * 2 * G / 100 } else { e100 * G / 100 };
    let hi = |z: i64| {
        let v = z + tol(z);
        if v >= 0 { v - v.rem_euclid(2 * G) } else { v - v.rem_euclid(G) }
    };
    let lo = |z: i64| {
        let v = z - tol(z);
        if v > 0 { v + (-v).rem_euclid(2 * G) } else { v + (-v).rem_euclid(G) }
    };
    let his: Vec<i64> = (-span..=span).map(hi).collect();
    let mut suffix_lo: Vec<i64> = (-span..=span).rev().scan(i64::MAX, |m, z| {
        *m = (*m).min(lo(z));
        Some(*m)
    }).collect();
    suffix_lo.reverse();
    let mut worst = 0;
    for (&l, &x) in his.iter().zip(&suffix_lo) {
        if x < l {
            worst = worst.max(idx(l) - idx(x));
        }
    }
    worst
}

#[test]
fn steps_needed_matches_the_binade_boundary_model() {
    for e100 in 100..=620i64 {
        let e = e100 as f64 / 100.0;
        assert_eq!(boundary_model(e100), i64::from(steps_needed(e)), "E = {e}");
    }
    let spot = [
        (1.0, 3),
        (2.0, 6),
        (2.21, 6),
        (2.5, 7),
        (2.74, 7),
        (2.75, 8),
        (2.99, 8),
        (3.0, 9),
        (4.0, 12),
        (5.74, 16),
        (5.75, 17),
    ];
    for (e, steps) in spot {
        assert_eq!(steps_needed(e), steps, "E = {e}");
    }
}

#[test]
fn libm_error_below_widening_budget() {
    let (exp, tanh) = measure(Plan { per_exp: 17_000, per_tanh: 10_000, runs: 0, len: 0, half: 500, with_err: true }, 1);
    report("exp", &exp);
    report("tanh", &tanh);
    assert!(exp.points >= 900_000, "exp points {}", exp.points);
    assert!(tanh.points >= 900_000, "tanh points {}", tanh.points);
    assert_eq!(exp.clamp_viol + tanh.clamp_viol, 0);
    assert_within_budget(&exp, &tanh);
}

#[test]
fn widening_covers_sampled_monotonicity_drops() {
    let (exp, tanh) = measure(Plan { per_exp: 0, per_tanh: 0, runs: 64, len: 4096, half: 1000, with_err: false }, 1);
    for (name, b) in [("exp", &exp), ("tanh", &tanh)] {
        assert!(b.points > 1_000_000, "{name} points {}", b.points);
        assert!(
            b.brk <= i64::from(ULPS),
            "{name}: library value drops {} steps below an earlier one at {:#018x}",
            b.brk,
            b.brk_x.to_bits()
        );
    }
}

#[test]
#[ignore = "measures 280 million points; run with --ignored --nocapture"]
fn libm_full_measurement() {
    let (exp, tanh) = measure(Plan { per_exp: 1_500_000, per_tanh: 1_500_000, runs: 64, len: 4096, half: 100_000, with_err: true }, 4);
    report("exp", &exp);
    report("tanh", &tanh);
    eprintln!(
        "special values: exp(-inf)={} exp(+inf)={} exp(NaN) is NaN: {} exp(700)={:e} tanh(-0.0) bits {:#x} tanh(inf)={} tanh(-inf)={} tanh(NaN) is NaN: {}",
        black_box(f64::NEG_INFINITY).exp(),
        black_box(f64::INFINITY).exp(),
        black_box(f64::NAN).exp().is_nan(),
        black_box(700.0f64).exp(),
        black_box(-0.0f64).tanh().to_bits(),
        black_box(f64::INFINITY).tanh(),
        black_box(f64::NEG_INFINITY).tanh(),
        black_box(f64::NAN).tanh().is_nan()
    );
    assert!(exp.points >= 100_000_000 && tanh.points >= 100_000_000);
    assert_eq!(exp.clamp_viol + tanh.clamp_viol, 0);
    assert!(exp.brk.max(tanh.brk) <= i64::from(ULPS));
    assert_within_budget(&exp, &tanh);
}
