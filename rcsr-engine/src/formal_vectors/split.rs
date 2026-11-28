//! Vectors of the split-algebra functions: `intervals`, `lockbox` and the interval layer of `cpcv`.
//!
//! Every row calls the real function. An `i64` is written as its two's complement, a `bool` as
//! 0 or 1, an interval list as the flat list `start end start end ...`.

use super::SplitMix64;
use crate::cpcv::{self, Locked};
use crate::intervals::{self, Declared, EmbargoSource, IntervalSplit, Role};
use crate::lockbox::{self, Guard, Lockbox};

/// Models of this module with their signatures, in file order.
pub const MODELS: &[(&str, &str)] = &[
    ("intervals_reaches", "w,w,w,w,w->w"),
    ("intervals_interval_reaches", "w,w,w,w,w,w->w"),
    ("intervals_inside", "[w],w->w"),
    ("intervals_role", "[w],[w],[w],w,w,w->w"),
    ("intervals_effective", "[w],[w],[w],w,w,w->[w]"),
    ("intervals_window_in_sample", "[w],w,w,w,w->w"),
    ("lockbox_box", "w,w,w,w,w,w,w->w,w,w,w"),
    ("lockbox_guard", "w,w,w,w,w,w,w,w,w,[w]->w,w"),
    ("lockbox_declared", "w,w,w,w,w,w,w,[w]->w"),
    ("cpcv_hole", "w,w,w,w->w,w"),
    ("cpcv_usable", "w,w,[w]->[w]"),
    ("cpcv_slice", "[w],w,w->[w]"),
];

type Iv = (i64, i64);

/// The largest stamp, purge and embargo the vectors use. Sums of four such values are exact in `i64`.
const EDGE: i64 = 1 << 40;

fn w(v: i64) -> String {
    format!("{:016x}", v as u64)
}

fn b(v: bool) -> String {
    w(v as i64)
}

fn list(v: &[i64]) -> String {
    let mut s = String::from("[");
    for x in v {
        s.push(' ');
        s.push_str(&w(*x));
    }
    s.push_str(" ]");
    s
}

fn ivs(v: &[Iv]) -> String {
    let flat: Vec<i64> = v.iter().flat_map(|&(a, e)| [a, e]).collect();
    list(&flat)
}

fn role_code(r: Option<Role>) -> i64 {
    match r {
        None => 0,
        Some(Role::Train) => 1,
        Some(Role::Validation) => 2,
        Some(Role::Test) => 3,
    }
}

fn role_of(code: i64) -> Role {
    match code {
        1 => Role::Train,
        2 => Role::Validation,
        _ => Role::Test,
    }
}

/// One split of a world: three interval lists, purge and embargo.
#[derive(Clone)]
struct World {
    train: Vec<Iv>,
    validation: Vec<Iv>,
    test: Vec<Iv>,
    purge: i64,
    embargo: i64,
}

impl World {
    fn split(&self) -> IntervalSplit {
        let d = Declared {
            split_id: "v".to_string(),
            train: self.train.clone(),
            validation: self.validation.clone(),
            test: self.test.clone(),
        };
        IntervalSplit::new(d, self.purge, self.embargo, EmbargoSource::Flag, None)
    }

    fn all(&self) -> Vec<Iv> {
        let mut v = self.train.clone();
        v.extend(&self.validation);
        v.extend(&self.test);
        v
    }

    /// Every interval edge and zone edge with the offsets -2 to 2.
    fn edge_stamps(&self) -> Vec<i64> {
        let p1 = self.purge.max(1);
        let mut out = Vec::new();
        for (a, e) in self.all() {
            for base in [a, e, a - p1 + 1, e + self.embargo.max(0), e + self.purge.max(0)] {
                for d in -2..=2 {
                    out.push(base + d);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

fn world(train: &[Iv], validation: &[Iv], test: &[Iv], purge: i64, embargo: i64) -> World {
    World { train: train.to_vec(), validation: validation.to_vec(), test: test.to_vec(), purge, embargo }
}

/// Hand-written splits every file starts from: the unit-test fixtures of `intervals.rs`, an empty
/// split, touching intervals, a zone that swallows a whole piece, a negative purge and embargo, and
/// one split with overlapping training and validation intervals.
fn fixed_worlds() -> Vec<World> {
    vec![
        world(&[(0, 100), (200, 300)], &[(100, 200)], &[], 10, 30),
        world(&[(0, 1000), (2000, 3000)], &[], &[(1000, 2000)], 10, 300),
        world(&[(0, 100), (100, 200), (300, 400)], &[], &[(200, 300)], 1, 1),
        world(&[], &[], &[], 0, 0),
        world(&[(0, 10)], &[], &[], 0, 0),
        world(&[(0, 10), (20, 22), (30, 40)], &[(10, 20)], &[(22, 30)], 3, 5),
        world(&[(0, 10), (12, 20)], &[(40, 50)], &[(10, 12)], -4, -7),
        world(&[(0, 100)], &[(50, 150)], &[], 0, 0),
        world(&[(-50, -10), (5, 9)], &[(-10, 0)], &[(0, 5)], 0, 2),
    ]
}

/// A split with small numbers: contiguous or nearly contiguous intervals from stamp 0, each a
/// training, validation, test or unused interval. Sorted and disjoint.
fn small_world(rng: &mut SplitMix64) -> World {
    let mut wd = world(&[], &[], &[], (rng.next() % 5) as i64 - 1, (rng.next() % 5) as i64 - 1);
    let mut t = (rng.next() % 3) as i64;
    for _ in 0..(1 + rng.next() % 6) {
        let len = 1 + (rng.next() % 4) as i64;
        match rng.next() % 4 {
            0 => wd.validation.push((t, t + len)),
            1 => wd.test.push((t, t + len)),
            2 => {}
            _ => wd.train.push((t, t + len)),
        }
        t += len + (rng.next() % 3) as i64;
    }
    wd
}

/// A split in epoch seconds with hour and day lengths, or the same shape scaled to the edge of the
/// magnitude bound.
fn large_world(rng: &mut SplitMix64, edge: bool) -> World {
    let (unit, mut t) = if edge { (1i64 << 33, -EDGE) } else { (3600, 1_600_000_000) };
    let spans = [0, 1, unit, 24 * unit, if edge { EDGE } else { 30 * 24 * unit }];
    let mut wd = world(&[], &[], &[], rng.pick_i64(&spans), rng.pick_i64(&spans));
    for _ in 0..(2 + rng.next() % 6) {
        let len = (1 + (rng.next() % 40) as i64) * unit;
        match rng.next() % 4 {
            0 => wd.validation.push((t, t + len)),
            1 => wd.test.push((t, t + len)),
            2 => {}
            _ => wd.train.push((t, t + len)),
        }
        t += len + (rng.next() % 3) as i64 * unit;
    }
    wd
}

/// A split whose lists are not sorted and may overlap, for the functions that need no shape.
fn loose_world(rng: &mut SplitMix64) -> World {
    let mut wd = world(&[], &[], &[], (rng.next() % 5) as i64 - 1, (rng.next() % 5) as i64 - 1);
    for _ in 0..(rng.next() % 6) {
        let a = (rng.next() % 16) as i64 - 4;
        let iv = (a, a + (rng.next() % 6) as i64 - 1);
        match rng.next() % 3 {
            0 => wd.validation.push(iv),
            1 => wd.test.push(iv),
            _ => wd.train.push(iv),
        }
    }
    wd
}

impl SplitMix64 {
    fn pick_i64(&mut self, items: &[i64]) -> i64 {
        items[(self.next() % items.len() as u64) as usize]
    }
}

fn random_world(rng: &mut SplitMix64) -> World {
    match rng.next() % 8 {
        0 | 1 => large_world(rng, false),
        2 => large_world(rng, true),
        _ => small_world(rng),
    }
}

fn random_stamp(rng: &mut SplitMix64, wd: &World) -> i64 {
    let edges = wd.edge_stamps();
    if edges.is_empty() {
        (rng.next() % 16) as i64 - 4
    } else {
        rng.pick_i64(&edges)
    }
}

fn reaches_row(s: i64, e: i64, t: i64, p: i64, m: i64) -> String {
    format!("{} {} {} {} {} {}", w(s), w(e), w(t), w(p), w(m), b(intervals::reaches(s, e, t, p, m)))
}

fn interval_reaches_row(s: i64, e: i64, a: i64, z: i64, p: i64, m: i64) -> String {
    format!("{} {} {} {} {} {} {}", w(s), w(e), w(a), w(z), w(p), w(m), b(intervals::interval_reaches(s, e, a, z, p, m)))
}

fn inside_row(v: &[Iv], t: i64) -> String {
    format!("{} {} {}", ivs(v), w(t), b(intervals::inside(v, t)))
}

fn role_row(wd: &World, t: i64) -> String {
    format!(
        "{} {} {} {} {} {} {}",
        ivs(&wd.train),
        ivs(&wd.validation),
        ivs(&wd.test),
        w(wd.purge),
        w(wd.embargo),
        w(t),
        w(role_code(wd.split().role(t)))
    )
}

fn effective_row(wd: &World, role: i64) -> String {
    format!(
        "{} {} {} {} {} {} {}",
        ivs(&wd.train),
        ivs(&wd.validation),
        ivs(&wd.test),
        w(wd.purge),
        w(wd.embargo),
        w(role),
        ivs(&wd.split().effective(role_of(role)))
    )
}

fn window_row(kept: &[Iv], s: i64, e: i64, p: i64, m: i64) -> String {
    format!("{} {} {} {} {} {}", ivs(kept), w(s), w(e), w(p), w(m), b(intervals::window_in_sample(kept, s, e, p, m)))
}

fn box_row(s: i64, e: i64, t: i64, p: i64, m: i64, ws: i64, we: i64) -> String {
    let l = Lockbox { start: s, end: e };
    format!(
        "{} {} {} {} {} {} {} {} {} {} {}",
        w(s),
        w(e),
        w(t),
        w(p),
        w(m),
        w(ws),
        w(we),
        b(l.reaches(t, p, m)),
        w(l.first_reaching(p)),
        b(l.contains(t)),
        b(l.check(ws, we).is_ok())
    )
}

fn guard_row(a: Iv, also: Option<Iv>, allow: bool, report_only: bool, ws: i64, we: i64, times: &[i64]) -> String {
    let second = also.unwrap_or((0, 0));
    let first = Lockbox { start: a.0, end: a.1 };
    let also_box = also.map(|(s, e)| Lockbox { start: s, end: e });
    let g = if report_only {
        let d = lockbox::Declared { lockbox: first, source: "flag", also: also_box, embargo: lockbox::Embargo::none() };
        Guard::for_run(Some(&d), allow)
    } else {
        Guard::for_writer(Some(&first), also_box.as_ref(), "vectors", allow)
    };
    format!(
        "{} {} {} {} {} {} {} {} {} {} {} {}",
        w(a.0),
        w(a.1),
        b(also.is_some()),
        w(second.0),
        w(second.1),
        b(allow),
        b(report_only),
        w(ws),
        w(we),
        list(times),
        b(g.check("vectors", ws, we).is_ok()),
        b(g.check_times("vectors", times).is_ok())
    )
}

fn declared_row(a: Iv, also: Option<Iv>, embargo: i64, purge: i64, times: &[i64]) -> String {
    let second = also.unwrap_or((0, 0));
    let d = lockbox::Declared {
        lockbox: Lockbox { start: a.0, end: a.1 },
        source: "flag",
        also: also.map(|(s, e)| Lockbox { start: s, end: e }),
        embargo: lockbox::Embargo { seconds: embargo, source: lockbox::EmbargoSource::Flag },
    };
    format!(
        "{} {} {} {} {} {} {} {} {}",
        w(a.0),
        w(a.1),
        b(also.is_some()),
        w(second.0),
        w(second.1),
        w(embargo),
        w(purge),
        list(times),
        b(d.check_times("training split", "ts", times, purge).is_ok())
    )
}

fn hole_row(s: i64, e: i64, m: i64, p: i64) -> String {
    let h = cpcv::hole(&Locked { start: s, end: e, embargo: m }, p);
    format!("{} {} {} {} {} {}", w(s), w(e), w(m), w(p), w(h.0), w(h.1))
}

fn usable_row(s: i64, e: i64, holes: &[Iv]) -> String {
    format!("{} {} {} {}", w(s), w(e), ivs(holes), ivs(&cpcv::usable(s, e, holes)))
}

fn slice_row(pieces: &[Iv], lo: i64, hi: i64) -> String {
    format!("{} {} {} {}", ivs(pieces), w(lo), w(hi), ivs(&cpcv::slice(pieces, lo, hi)))
}

fn sorted(mut v: Vec<Iv>) -> Vec<Iv> {
    v.sort_unstable();
    v
}

/// The rows every file of `model` starts with.
fn directed(model: &str) -> Vec<String> {
    let mut rows = Vec::new();
    let worlds = fixed_worlds();
    match model {
        "intervals_reaches" => {
            for (s, e) in [(0, 5), (5, 5), (10, 5), (-3, 2)] {
                for t in -6..=12 {
                    for p in [-1, 0, 1, 3] {
                        for m in [-1, 0, 2] {
                            rows.push(reaches_row(s, e, t, p, m));
                        }
                    }
                }
            }
            for t in [-EDGE, -1, 0, EDGE - 1, EDGE] {
                rows.push(reaches_row(-EDGE, EDGE, t, EDGE, EDGE));
                rows.push(reaches_row(0, EDGE, t, 0, EDGE));
            }
        }
        "intervals_interval_reaches" => {
            for (s, e) in [(0, 5), (5, 5), (10, 5)] {
                for a in -4..=9 {
                    for len in [-1, 0, 1, 3] {
                        for p in [0, 1, 3] {
                            for m in [0, 2] {
                                rows.push(interval_reaches_row(s, e, a, a + len, p, m));
                            }
                        }
                    }
                }
            }
            rows.push(interval_reaches_row(10, 5, 0, 20, 0, 0));
        }
        "intervals_inside" => {
            for wd in &worlds {
                for v in [&wd.train, &wd.validation, &wd.test] {
                    for t in wd.edge_stamps() {
                        rows.push(inside_row(v, t));
                    }
                }
            }
        }
        "intervals_role" => {
            for wd in &worlds {
                for t in wd.edge_stamps() {
                    rows.push(role_row(wd, t));
                }
            }
        }
        "intervals_effective" => {
            for wd in &worlds {
                for role in 1..=3 {
                    rows.push(effective_row(wd, role));
                }
            }
        }
        "intervals_window_in_sample" => {
            for wd in &worlds {
                let s = wd.split();
                let mut kept = s.effective(Role::Train);
                kept.extend(s.effective(Role::Validation));
                for &(a, e) in &wd.test {
                    for (da, de) in [(0, 0), (-1, 0), (0, 1), (1, -1)] {
                        rows.push(window_row(&kept, a + da, e + de, s.purge, s.embargo));
                    }
                }
                rows.push(window_row(&kept, 10, 5, s.purge, s.embargo));
            }
        }
        "lockbox_box" => {
            for (s, e) in [(0, 5), (5, 5), (10, 5)] {
                for t in -5..=9 {
                    for p in [-1, 0, 1, 3] {
                        for m in [-1, 0, 2] {
                            rows.push(box_row(s, e, t, p, m, t, t + 2));
                            rows.push(box_row(s, e, t, p, m, t + 1, t));
                        }
                    }
                }
            }
        }
        "lockbox_guard" => {
            for also in [None, Some((20, 30)), Some((30, 20))] {
                for (allow, report_only) in [(false, false), (true, false), (false, true), (true, true)] {
                    for ws in -2..=32 {
                        rows.push(guard_row((0, 10), also, allow, report_only, ws, ws + 3, &[ws, ws + 1, ws + 2]));
                    }
                    rows.push(guard_row((0, 10), also, allow, report_only, 12, 12, &[]));
                }
            }
        }
        "lockbox_declared" => {
            for also in [None, Some((40, 50))] {
                for m in [-1, 0, 3] {
                    for p in [-1, 0, 1, 4] {
                        for t in -8..=56 {
                            rows.push(declared_row((0, 10), also, m, p, &[t]));
                        }
                        rows.push(declared_row((0, 10), also, m, p, &[]));
                        rows.push(declared_row((0, 10), also, m, p, &[-20, 60, 25]));
                    }
                }
            }
        }
        "cpcv_hole" => {
            let day = 86_400;
            for s in [-1, 0, 1, day - 1, day, day + 1, -day, -day - 1] {
                for len in [1, day, day + 1] {
                    for m in [-1, 0, 1, day, day + 1] {
                        for p in [-1, 0, 1, 2, day, day + 1] {
                            rows.push(hole_row(s, s + len, m, p));
                        }
                    }
                }
            }
        }
        "cpcv_usable" => {
            rows.push(usable_row(0, 100, &[]));
            rows.push(usable_row(0, 100, &[(10, 20)]));
            rows.push(usable_row(0, 100, &[(10, 20), (15, 40), (90, 200)]));
            rows.push(usable_row(0, 100, &[(-5, 0), (100, 110)]));
            rows.push(usable_row(0, 100, &[(-5, 200)]));
            rows.push(usable_row(0, 100, &[(50, 50)]));
            rows.push(usable_row(0, 100, &[(60, 40)]));
            rows.push(usable_row(100, 0, &[(10, 20)]));
            rows.push(usable_row(5, 5, &[]));
        }
        "cpcv_slice" => {
            let pieces = [(0, 10), (20, 25), (25, 40)];
            for lo in -2..=32 {
                for len in [0, 1, 7, 40] {
                    rows.push(slice_row(&pieces, lo, lo + len));
                }
            }
            rows.push(slice_row(&[], 0, 10));
        }
        _ => {}
    }
    rows
}

fn random_row(model: &str, rng: &mut SplitMix64) -> String {
    let wd = random_world(rng);
    let t = random_stamp(rng, &wd);
    let all = wd.all();
    let pick = |rng: &mut SplitMix64| if all.is_empty() { (0, 5) } else { all[(rng.next() % all.len() as u64) as usize] };
    match model {
        "intervals_reaches" => {
            let (s, e) = pick(rng);
            reaches_row(s, e, t, wd.purge, wd.embargo)
        }
        "intervals_interval_reaches" => {
            let (s, e) = pick(rng);
            let u = random_stamp(rng, &wd);
            interval_reaches_row(s, e, t, u, wd.purge, wd.embargo)
        }
        "intervals_inside" => {
            let v = if rng.next() % 2 == 0 { sorted(loose_world(rng).train) } else { sorted(all.clone()) };
            inside_row(&v, t)
        }
        "intervals_role" => role_row(&wd, t),
        "intervals_effective" => {
            let wd = if rng.next() % 4 == 0 { loose_world(rng) } else { wd };
            effective_row(&wd, 1 + (rng.next() % 3) as i64)
        }
        "intervals_window_in_sample" => {
            let s = wd.split();
            let mut kept = s.effective(Role::Train);
            kept.extend(s.effective(Role::Validation));
            let u = random_stamp(rng, &wd);
            window_row(&kept, t, u, wd.purge, wd.embargo)
        }
        "lockbox_box" => {
            let (s, e) = pick(rng);
            let u = random_stamp(rng, &wd);
            let v = random_stamp(rng, &wd);
            box_row(s, e, t, wd.purge, wd.embargo, u, v)
        }
        "lockbox_guard" => {
            let a = pick(rng);
            let also = if rng.next() % 2 == 0 { Some(pick(rng)) } else { None };
            let times: Vec<i64> = (0..rng.next() % 5).map(|_| random_stamp(rng, &wd)).collect();
            let u = random_stamp(rng, &wd);
            guard_row(a, also, rng.next() % 8 == 0, rng.next() % 8 == 0, t, u, &times)
        }
        "lockbox_declared" => {
            let a = pick(rng);
            let also = if rng.next() % 2 == 0 { Some(pick(rng)) } else { None };
            let times: Vec<i64> = (0..rng.next() % 5).map(|_| random_stamp(rng, &wd)).collect();
            declared_row(a, also, wd.embargo, wd.purge, &times)
        }
        "cpcv_hole" => {
            let (s, e) = pick(rng);
            hole_row(s, e, wd.embargo, wd.purge)
        }
        "cpcv_usable" => {
            let holes = if rng.next() % 4 == 0 { loose_world(rng).train } else { wd.test.clone() };
            let (lo, hi) = match (all.iter().map(|v| v.0).min(), all.iter().map(|v| v.1).max()) {
                (Some(lo), Some(hi)) => (lo, hi),
                _ => (0, 16),
            };
            usable_row(lo, hi, &holes)
        }
        _ => {
            let pieces = sorted(wd.train.clone());
            let total: i64 = pieces.iter().map(|&(a, e)| e - a).sum();
            let lo = if total > 0 { (rng.next() % (total as u64 + 3)) as i64 - 1 } else { 0 };
            let hi = if total > 0 { (rng.next() % (total as u64 + 3)) as i64 - 1 } else { 5 };
            slice_row(&pieces, lo, hi)
        }
    }
}

/// The signature of a model of this module.
pub fn sig(model: &str) -> Option<&'static str> {
    MODELS.iter().find(|(m, _)| *m == model).map(|(_, s)| *s)
}

/// Rows a file of `model` always holds.
pub fn directed_len(model: &str) -> Option<usize> {
    sig(model).map(|_| directed(model).len())
}

/// Exactly `count` vector lines of `model`: the directed rows, then rows from `seed`.
pub fn lines(model: &str, count: usize, seed: u64) -> Option<Vec<String>> {
    sig(model)?;
    let mut rows = directed(model);
    if count < rows.len() {
        return None;
    }
    let mut rng = SplitMix64(seed);
    while rows.len() < count {
        rows.push(random_row(model, &mut rng));
    }
    Some(rows)
}
