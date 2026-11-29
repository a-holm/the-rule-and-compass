//! The order-level laws of binary64 arithmetic that the Lean interval proofs assume
//! (`formal/core/RcsrCore/FlatBound/Interval/Laws.lean`, structure `ArithLaws`). One test per
//! field, same name. Each runs the directed grid in full and `RANDOM` random cases.

const TOP: i64 = 0x7ff0_0000_0000_0000;
const RANDOM: usize = 1_000_000;

/// Position on the ordered line of doubles; both zeros map to 0. NaN is excluded by the callers.
fn key(v: f64) -> i64 {
    let i = v.to_bits() as i64;
    if i < 0 { i64::MIN.wrapping_sub(i) } else { i }
}

fn from_key(k: i64) -> f64 {
    f64::from_bits(if k < 0 { i64::MIN.wrapping_sub(k) as u64 } else { k as u64 })
}

struct SplitMix64(u64);
impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// 29 non-NaN values: zeros, subnormal and normal limits, the division guard, 1, 700, the
/// largest finite value and the infinities, with neighbours.
fn grid() -> Vec<f64> {
    let mut v = vec![0.0, -0.0];
    for m in [5e-324, f64::MIN_POSITIVE, 1e-12, 1.0, 700.0, f64::MAX, f64::INFINITY] {
        for s in [1.0f64, -1.0] {
            v.push(m * s);
        }
    }
    for m in [1e-12f64, 1.0, 700.0] {
        v.extend([m.next_up(), m.next_down(), -m.next_up(), -m.next_down()]);
    }
    v.push(f64::MIN_POSITIVE.next_down());
    assert_eq!(v.len(), 29);
    v
}

/// A random non-NaN double: half uniform over all keys, a quarter from the grid, a quarter
/// within 4 steps of a grid value.
fn any(r: &mut SplitMix64, g: &[f64]) -> f64 {
    let pick = g[(r.next() % g.len() as u64) as usize];
    match r.next() % 4 {
        0 | 1 => from_key((r.next() % (2 * TOP as u64 + 1)) as i64 - TOP),
        2 => pick,
        _ => from_key((key(pick) + (r.next() % 9) as i64 - 4).clamp(-TOP, TOP)),
    }
}

/// Calls `f` on every grid tuple of `N` values and on `RANDOM` random tuples.
fn cases<const N: usize>(seed: u64, mut f: impl FnMut([f64; N])) {
    let g = grid();
    let mut idx = [0usize; N];
    loop {
        f(idx.map(|i| g[i]));
        let mut d = 0;
        while d < N {
            idx[d] += 1;
            if idx[d] < g.len() { break; }
            idx[d] = 0;
            d += 1;
        }
        if d == N { break; }
    }
    let mut r = SplitMix64(seed);
    for _ in 0..RANDOM {
        f([(); N].map(|_| any(&mut r, &g)));
    }
}

fn inf(v: f64) -> bool { v.is_infinite() }
fn ord(a: f64, b: f64) -> (f64, f64) { if key(a) <= key(b) { (a, b) } else { (b, a) } }

#[test]
fn add_nan_iff() {
    cases(1, |[x, y]| assert_eq!((x + y).is_nan(), inf(x) && inf(y) && key(x) == -key(y), "{x:e} {y:e}"));
    for v in grid() { assert!((v + f64::NAN).is_nan() && (f64::NAN + v).is_nan()); }
}

#[test]
fn add_mono() {
    cases(2, |[a, b, c, d]| {
        let ((x, x2), (y, y2)) = (ord(a, b), ord(c, d));
        let (p, q) = (x + y, x2 + y2);
        if !p.is_nan() && !q.is_nan() { assert!(key(p) <= key(q), "{x:e} {x2:e} {y:e} {y2:e}"); }
    });
}

#[test]
fn add_zero() {
    cases(3, |[x]| assert_eq!(key(x + 0.0), key(x), "{x:e}"));
}

#[test]
fn sub_nan_iff() {
    cases(4, |[x, y]| assert_eq!((x - y).is_nan(), inf(x) && inf(y) && key(x) == key(y), "{x:e} {y:e}"));
    for v in grid() { assert!((v - f64::NAN).is_nan() && (f64::NAN - v).is_nan()); }
}

#[test]
fn sub_mono() {
    cases(5, |[a, b, c, d]| {
        let ((x, x2), (y2, y)) = (ord(a, b), ord(c, d));
        let (p, q) = (x - y, x2 - y2);
        if !p.is_nan() && !q.is_nan() { assert!(key(p) <= key(q), "{x:e} {x2:e} {y:e} {y2:e}"); }
    });
}

#[test]
fn mul_nan_iff() {
    cases(6, |[x, y]| {
        let want = (key(x) == 0 && inf(y)) || (inf(x) && key(y) == 0);
        assert_eq!((x * y).is_nan(), want, "{x:e} {y:e}");
    });
    for v in grid() { assert!((v * f64::NAN).is_nan() && (f64::NAN * v).is_nan()); }
}

#[test]
fn mul_mono_left() {
    cases(7, |[a, b, y]| {
        let (x, x2) = ord(a, b);
        let (p, q) = (x * y, x2 * y);
        if key(y) >= 0 && !p.is_nan() && !q.is_nan() { assert!(key(p) <= key(q), "{x:e} {x2:e} {y:e}"); }
    });
}

#[test]
fn mul_anti_left() {
    cases(8, |[a, b, y]| {
        let (x, x2) = ord(a, b);
        let (p, q) = (x * y, x2 * y);
        if key(y) <= 0 && !p.is_nan() && !q.is_nan() { assert!(key(q) <= key(p), "{x:e} {x2:e} {y:e}"); }
    });
}

#[test]
fn mul_comm() {
    cases(9, |[x, y]| {
        let (p, q) = (x * y, y * x);
        assert_eq!(p.is_nan(), q.is_nan());
        if !p.is_nan() { assert_eq!(key(p), key(q), "{x:e} {y:e}"); }
    });
}

#[test]
fn mul_self_nonneg() {
    cases(10, |[x]| assert!(!(x * x).is_nan() && key(x * x) >= 0, "{x:e}"));
}

#[test]
fn neg_mul() {
    cases(11, |[x, y]| {
        let (p, q) = ((-x) * y, x * y);
        assert_eq!(p.is_nan(), q.is_nan());
        if !q.is_nan() { assert_eq!(key(p), -key(q), "{x:e} {y:e}"); }
    });
    for v in grid() { assert!(((-f64::NAN) * v).is_nan()); }
}

#[test]
fn div_nan_iff() {
    cases(12, |[x, y]| {
        if key(y) != 0 { assert_eq!((x / y).is_nan(), inf(x) && inf(y), "{x:e} {y:e}"); }
    });
    for v in grid() {
        assert!((f64::NAN / v).is_nan());
        assert!((v / f64::NAN).is_nan());
    }
}

#[test]
fn div_mono_num() {
    cases(13, |[a, b, y]| {
        let (x, x2) = ord(a, b);
        let (p, q) = (x / y, x2 / y);
        if key(y) > 0 && !p.is_nan() && !q.is_nan() { assert!(key(p) <= key(q), "{x:e} {x2:e} {y:e}"); }
    });
}

#[test]
fn div_anti_num() {
    cases(14, |[a, b, y]| {
        let (x, x2) = ord(a, b);
        let (p, q) = (x / y, x2 / y);
        if key(y) < 0 && !p.is_nan() && !q.is_nan() { assert!(key(q) <= key(p), "{x:e} {x2:e} {y:e}"); }
    });
}

fn div_den(seed: u64, positive: bool) {
    cases(seed, |[x, c, d]| {
        let (y, y2) = ord(c, d);
        if (positive && key(y) <= 0) || (!positive && key(y2) >= 0) { return; }
        let (p, q) = (x / y, x / y2);
        if p.is_nan() || q.is_nan() { return; }
        if key(x) >= 0 { assert!(key(q) <= key(p), "{x:e} {y:e} {y2:e}"); }
        if key(x) <= 0 { assert!(key(p) <= key(q), "{x:e} {y:e} {y2:e}"); }
    });
}

#[test]
fn div_den_pos() { div_den(15, true); }

#[test]
fn div_den_neg() { div_den(16, false); }

#[test]
fn min_key() {
    cases(17, |[a, b]| {
        let m = a.min(b);
        assert!(!m.is_nan() && key(m) == key(a).min(key(b)), "{a:e} {b:e}");
    });
}

#[test]
fn max_key() {
    cases(18, |[a, b]| {
        let m = a.max(b);
        assert!(!m.is_nan() && key(m) == key(a).max(key(b)), "{a:e} {b:e}");
    });
}

/// The constants of the Lean model are the bits of the Rust literals.
#[test]
fn model_constants() {
    assert_eq!(1e-12f64.to_bits(), 0x3d71_9799_812d_ea11);
    assert_eq!(700.0f64.to_bits(), 0x4085_e000_0000_0000);
    assert_eq!(key(1.0), 4_607_182_418_800_017_408);
    assert_eq!(key(f64::INFINITY), TOP);
    assert_eq!(key(-0.0), 0);
}
