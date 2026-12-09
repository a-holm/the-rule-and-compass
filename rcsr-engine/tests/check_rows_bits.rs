//! #1051: the exact row decisions of the device book check, on the host mirror.
//!
//! A slot the row decisions settle gives bit planes (enter, stay) that equal the
//! planes of the CPU prediction vector. A book fed from the planes, through the
//! synthetic prediction that has exactly those planes, gives the CPU totals,
//! value, book shape and signature bit for bit.

use rcsr::data::TradingSlice;
use rcsr::expr::{constant, input, node, Node, Op};
use rcsr::flat_bound::rows::{compile_check_program, settle_slot, SlotState, Thresholds};
use rcsr::trading::{BandSpec, BandUnits, BookMask, CashMode, FitnessBook, PnlExcess, TradingRows, TradingSpec};

const VARS: usize = 4;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        self.next() as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

struct Fixture {
    n: usize,
    cols: Vec<Vec<f64>>,
    slice: TradingSlice,
}

/// 90,000 rows in 8 groups. Column 0 is the signal, column 1 and 2 are wide
/// uniform, column 3 reaches the `exp` guard on some rows.
fn fixture(n: usize, groups: usize, seed: u64) -> Fixture {
    let mut rng = Lcg(seed);
    let per = n / groups;
    let mut rows = TradingRows::default();
    let mut ret = Vec::with_capacity(n);
    let mut cols = vec![Vec::with_capacity(n); VARS];
    for i in 0..n {
        let g = (i / per).min(groups - 1);
        rows.group.push(g as u64);
        rows.time.push(1.6e9 + 900.0 * (i - g * per) as f64);
        let signal = rng.unit() - 0.5;
        cols[0].push(signal);
        cols[1].push(rng.unit() * 4.0 - 2.0);
        cols[2].push(rng.unit() * 4.0 - 2.0);
        cols[3].push(if rng.below(50) == 0 { (rng.unit() - 0.2) * 900.0 } else { rng.unit() * 6.0 - 3.0 });
        ret.push(0.004 * signal + 0.003 * (rng.unit() - 0.5));
    }
    Fixture { n, cols, slice: TradingSlice { rows, ret } }
}

fn book(f: &Fixture, band: f64, hold: usize, min_trades: usize, blocks: usize) -> FitnessBook {
    book_with(f, band, hold, min_trades, blocks, Options::None)
}

/// #1080: the book options whose data, not the prediction, they change.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Options {
    None,
    XsMean,
    Slippage,
    TrainMeanCash,
}

fn book_with(f: &Fixture, band: f64, hold: usize, min_trades: usize, blocks: usize, o: Options) -> FitnessBook {
    let spec = TradingSpec {
        cost_bps: 2.0,
        slippage_bps: if o == Options::Slippage { 3.5 } else { 0.0 },
        cash_mode: if o == Options::TrainMeanCash { CashMode::TrainMean } else { CashMode::Constant },
        pnl_excess: if o == Options::XsMean { PnlExcess::XsMean } else { PnlExcess::None },
        min_trades,
        band: BandSpec { units: BandUnits::Score, resolved: band, ..BandSpec::score(band) },
        min_holding: hold,
        ..Default::default()
    };
    FitnessBook::with_blocks(&f.slice, &spec, 900.0, blocks, 1.0).expect("a profitable fixture book")
}

fn un(op: Op, a: Node) -> Node {
    node(op, vec![a])
}

fn bin(op: Op, a: Node, b: Node) -> Node {
    node(op, vec![a, b])
}

fn random_tree(r: &mut Lcg, depth: usize) -> Node {
    if depth == 0 || r.below(4) == 0 {
        return if r.below(3) == 0 {
            constant(((r.unit() * 8.0).floor() - 4.0) / 2.0 + 0.25)
        } else {
            input(r.below(VARS))
        };
    }
    let k = |r: &mut Lcg| random_tree(r, depth - 1);
    match r.below(15) {
        0 => un(Op::Neg, k(r)),
        1 => un(Op::Abs, k(r)),
        2 => un(Op::Square, k(r)),
        3 => un(Op::Exp, k(r)),
        4 => un(Op::Tanh, k(r)),
        5 => un(Op::Logistic, k(r)),
        6 => un(Op::Gauss, k(r)),
        7 => bin(Op::Add, k(r), k(r)),
        8 => bin(Op::Sub, k(r), k(r)),
        9 => bin(Op::Mul, k(r), k(r)),
        10 => bin(Op::Div, k(r), k(r)),
        11 => bin(Op::Min, k(r), k(r)),
        12 => bin(Op::Max, k(r), k(r)),
        13 => bin(Op::Greater, k(r), k(r)),
        _ => node(Op::If, vec![k(r), k(r), k(r)]),
    }
}

fn named_trees() -> Vec<Node> {
    let e = |x: Node| un(Op::Exp, x);
    vec![
        input(0),
        bin(Op::Mul, constant(0.75), input(0)),
        bin(Op::Sub, un(Op::Tanh, input(1)), constant(0.05)),
        bin(Op::Mul, constant(0.3), bin(Op::Add, input(0), input(2))),
        un(Op::Gauss, bin(Op::Mul, constant(1e6), input(0))),
        un(Op::Logistic, bin(Op::Sub, input(3), constant(3423.03))),
        bin(Op::Sub, input(1), input(1)),
        e(e(input(0))),
        bin(Op::Sub, un(Op::Logistic, bin(Op::Sub, e(input(3)), e(input(2)))), constant(2.0)),
        bin(Op::Sub, constant(0.0), bin(Op::Mul, e(input(3)), e(input(3)))),
        un(Op::Tanh, bin(Op::Div, input(0), bin(Op::Sub, input(1), input(1)))),
        node(Op::If, vec![bin(Op::Greater, input(0), constant(0.1)), input(0), constant(-1.0)]),
        bin(Op::Min, input(0), bin(Op::Max, input(1), constant(0.2))),
        bin(Op::Sub, un(Op::Logistic, bin(Op::Mul, constant(8.0), input(0))), constant(0.5)),
        constant(-1.0),
        constant(1.0),
    ]
}

/// The synthetic prediction with the planes of `enter` and `stay` and no
/// non-finite row: every pricing function reads a prediction through the same
/// two comparisons, so it prices this vector as the plane-fed device book does.
fn synthetic(planes_enter: &[u32], planes_stay: &[u32], n: usize, t: Thresholds) -> Vec<f64> {
    (0..n)
        .map(|row| {
            let (e, s) = ((planes_enter[row >> 5] >> (row & 31)) & 1, (planes_stay[row >> 5] >> (row & 31)) & 1);
            assert!(e <= s, "enter implies stay");
            match (e, s) {
                (1, _) => f64::MAX,
                (0, 1) => t.enter(),
                _ => f64::MIN,
            }
        })
        .collect()
}

#[derive(Default, Debug)]
struct Counts {
    settled: usize,
    inf: usize,
    unsettled: usize,
    undecided_rows: usize,
    compared: usize,
    finite: usize,
}

fn run(f: &Fixture, trees: &[Node], pairs: &[(f64, usize)], floors: &[usize], blocks: &[usize], options: &[Options]) -> Counts {
    let mut counts = Counts::default();
    let mut books = Vec::new();
    for &(band, hold) in pairs {
        for &floor in floors {
            for &nb in blocks {
                for &o in options {
                    books.push(((band, hold), floor, nb, o, book_with(f, band, hold, floor, nb, o)));
                }
            }
        }
    }
    for tree in trees {
        let Some(words) = compile_check_program(tree, VARS) else {
            panic!("not encodable: {tree:?}");
        };
        let pred: Vec<f64> = (0..f.n)
            .map(|row| {
                let x: Vec<f64> = f.cols.iter().map(|c| c[row]).collect();
                rcsr::expr::eval(tree, &x)
            })
            .collect();
        for &(band, hold) in pairs {
            let probe = book(f, band, hold, 0, 1);
            let t = Thresholds::new(probe.threshold(), band).unwrap();
            let planes = settle_slot(&words, &f.cols, f.n, t, |row| pred[row]);
            counts.undecided_rows += planes.undecided.len();
            match planes.state {
                SlotState::Unsettled => counts.unsettled += 1,
                SlotState::Inf => {
                    counts.inf += 1;
                    assert!(pred.iter().any(|p| !p.is_finite()), "{tree:?}: Inf slot with an all-finite prediction");
                }
                SlotState::Settled => {
                    counts.settled += 1;
                    assert!(pred.iter().all(|p| p.is_finite()), "{tree:?}: settled slot with a non-finite row");
                    let synth = synthetic(&planes.enter, &planes.stay, f.n, t);
                    for (pair, floor, nb, o, b) in &books {
                        if *pair != (band, hold) {
                            continue;
                        }
                        let (want, shape, sig) = b.regret_shape_signed(&pred);
                        let (got, gshape, gsig) = b.regret_shape_signed(&synth);
                        let what = format!("{tree:?} band {band} hold {hold} floor {floor} blocks {nb} options {o:?}");
                        assert_eq!(got.to_bits(), want.to_bits(), "value {what}");
                        assert_eq!(gshape, shape, "shape {what}");
                        assert_eq!(gsig, sig, "signature {what}");
                        let (pv, pshape, psig) = b.regret_shape_signed_planes(&planes.enter, &planes.stay).expect("a plane-priced book");
                        assert_eq!(pv.to_bits(), want.to_bits(), "plane value {what}");
                        assert_eq!(pshape, shape, "plane shape {what}");
                        assert_eq!(psig, sig, "plane signature {what}");
                        counts.finite += want.is_finite() as usize;
                        let (w, g) = (b.band_pass(&pred, band, *nb > 1), b.band_pass(&synth, band, *nb > 1));
                        for (k, (a, c)) in w.iter().zip(&g).enumerate() {
                            assert_eq!(c.gross.to_bits(), a.gross.to_bits(), "gross block {k} {what}");
                            assert_eq!((c.flips, c.exits, c.long_rows), (a.flips, a.exits, a.long_rows), "counts block {k} {what}");
                            assert!(!c.nonfinite && !a.nonfinite);
                        }
                        counts.compared += 1;
                    }
                }
            }
        }
    }
    counts
}

#[test]
fn settled_planes_price_to_the_cpu_totals() {
    let f = fixture(90_000, 8, 17);
    let mut r = Lcg(0xdead_beef);
    let mut trees = named_trees();
    while trees.len() < 56 {
        let t = random_tree(&mut r, 4);
        if compile_check_program(&t, VARS).is_some() {
            trees.push(t);
        }
    }
    let pairs = [(0.0, 12), (0.0, 24), (0.0, 2), (1e-3, 8), (0.0, 1)];
    let c = run(&f, &trees, &pairs, &[0, 1, 64], &[1, 8], &[Options::None]);
    println!("{c:?}");
    assert!(c.compared >= 200, "{c:?}");
    assert!(c.inf > 0 && c.settled > 0, "{c:?}");
}

/// #1080: the plane pricer at the h1 block count of F6-F8 (48) and with the book
/// options that change the book data: `--pnl-excess xs-mean`, `--slippage-bps`
/// and `--cash-return train-mean`, each with band 0, hold 12 and 8 blocks.
#[test]
fn plane_pricer_equals_the_cpu_book_at_48_blocks_and_with_the_book_options() {
    let f = fixture(90_000, 8, 17);
    let mut r = Lcg(0x1080_0048);
    let mut trees = named_trees();
    while trees.len() < 40 {
        let t = random_tree(&mut r, 4);
        if compile_check_program(&t, VARS).is_some() {
            trees.push(t);
        }
    }
    let pairs = [(0.0, 12)];
    let wide = run(&f, &trees, &pairs, &[0, 1, 64], &[48], &[Options::None]);
    println!("48 blocks: {wide:?}");
    assert!(wide.compared >= 60 && wide.finite > 0, "{wide:?}");
    let opts = run(&f, &trees, &pairs, &[0, 1, 64], &[8], &[Options::XsMean, Options::Slippage, Options::TrainMeanCash]);
    println!("book options: {opts:?}");
    assert!(opts.compared >= 180 && opts.finite > 0, "{opts:?}");
}

/// #1080: a regime mask, a position layer or an sd-unit band reads more of a
/// prediction than its planes, so the plane pricer refuses those books.
#[test]
fn plane_pricer_refuses_masked_and_sd_books() {
    let f = fixture(9_000, 2, 5);
    let plain = book(&f, 0.0, 12, 1, 1);
    assert!(plain.prices_planes());
    let words = vec![0u32; f.n.div_ceil(32)];
    assert!(plain.regret_shape_signed_planes(&words, &words).is_some());
    let on: Vec<bool> = (0..f.n).map(|i| i % 7 != 0).collect();
    let spec = TradingSpec { cost_bps: 2.0, min_holding: 12, ..Default::default() };
    let masked = FitnessBook::with_segments(&f.slice, &spec, 900.0, 1, 1.0, &[], Some(BookMask { on: &on, identity: "every seventh row off" })).expect("masked book");
    assert!(masked.is_masked() && !masked.prices_planes());
    assert!(masked.regret_shape_signed_planes(&words, &words).is_none());
    let sd = TradingSpec {
        cost_bps: 2.0,
        min_holding: 12,
        band: BandSpec { units: BandUnits::Sd, resolved: 0.0, ..BandSpec::score(0.0) },
        ..Default::default()
    };
    let sd = FitnessBook::with_blocks(&f.slice, &sd, 900.0, 1, 1.0).expect("sd book");
    assert!(!sd.prices_planes() && sd.regret_shape_signed_planes(&words, &words).is_none());
}

/// #1080: host milliseconds per slot of the plane pricer and of the synthetic
/// prediction priced by the CPU book, at 1,996,201 rows, band 0, hold 12, 8
/// blocks and 500 trades, on the planes of encodable random trees.
#[test]
#[ignore = "cost measurement, run by hand"]
fn host_plane_pricing_cost_at_the_h1_shape() {
    let f = fixture(1_996_201, 40, 29);
    let b = book(&f, 0.0, 12, 500, 8);
    let t = Thresholds::new(b.threshold(), 0.0).unwrap();
    let mut r = Lcg(0x1080_c057);
    let words = f.n.div_ceil(32);
    let mut slots: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let mut long_share = Vec::new();
    while slots.len() < 24 {
        let tree = random_tree(&mut r, 4);
        if compile_check_program(&tree, VARS).is_none() {
            continue;
        }
        let mut x = vec![0.0; VARS];
        let mut enter = vec![0u32; words];
        let mut finite = true;
        for row in 0..f.n {
            for (k, c) in f.cols.iter().enumerate() {
                x[k] = c[row];
            }
            let p = rcsr::expr::eval(&tree, &x);
            finite &= p.is_finite();
            enter[row >> 5] |= ((p > t.enter()) as u32) << (row & 31);
        }
        if !finite {
            continue;
        }
        long_share.push(enter.iter().map(|w| w.count_ones() as f64).sum::<f64>() / f.n as f64);
        slots.push((enter.clone(), enter));
    }
    let _ = b.regret_shape_signed_planes(&slots[0].0, &slots[0].1);
    let start = std::time::Instant::now();
    let mut finite = 0usize;
    for (e, s) in &slots {
        finite += b.regret_shape_signed_planes(e, s).unwrap().0.is_finite() as usize;
    }
    let planes_ms = start.elapsed().as_secs_f64() * 1e3 / slots.len() as f64;
    let start = std::time::Instant::now();
    for (e, s) in &slots {
        let synth = synthetic(e, s, f.n, t);
        std::hint::black_box(b.regret_shape_signed(&synth));
    }
    let synth_ms = start.elapsed().as_secs_f64() * 1e3 / slots.len() as f64;
    for (e, s) in &slots {
        let synth = synthetic(e, s, f.n, t);
        let (want, shape, sig) = b.regret_shape_signed(&synth);
        let (got, gshape, gsig) = b.regret_shape_signed_planes(e, s).unwrap();
        assert_eq!((got.to_bits(), gshape, gsig), (want.to_bits(), shape, sig));
    }
    long_share.sort_by(f64::total_cmp);
    println!(
        "host pricing at {} rows: plane pricer {planes_ms:.3} ms per slot, synthetic prediction and CPU book {synth_ms:.3} ms per slot, {} slots, {finite} finite, enter share min {:.3} median {:.3} max {:.3}",
        f.n,
        slots.len(),
        long_share[0],
        long_share[long_share.len() / 2],
        long_share[long_share.len() - 1]
    );
}

fn size(n: &Node) -> usize {
    1 + n.kids.iter().map(size).sum::<usize>()
}

/// Settle share on check-like slots (CPU score `+inf`: a non-finite row or fewer
/// than 500 flips) of random trees up to 12 nodes, band 0, hold 12.
#[test]
#[ignore]
fn settle_share_band_hold_12_floor_500() {
    let f = fixture(90_000, 8, 17);
    let b = book(&f, 0.0, 12, 500, 8);
    let t = Thresholds::new(b.threshold(), 0.0).unwrap();
    let mut r = Lcg(0x5eed);
    let (mut total, mut inf, mut settled, mut unsettled) = (0usize, 0usize, 0usize, 0usize);
    let mut undecided: Vec<usize> = Vec::new();
    while total < 600 {
        let tree = random_tree(&mut r, 4);
        if size(&tree) > 12 || compile_check_program(&tree, VARS).is_none() {
            continue;
        }
        let pred: Vec<f64> = (0..f.n)
            .map(|row| rcsr::expr::eval(&tree, &f.cols.iter().map(|c| c[row]).collect::<Vec<_>>()))
            .collect();
        if b.regret(&pred).is_finite() {
            continue;
        }
        total += 1;
        let words = compile_check_program(&tree, VARS).unwrap();
        let p = settle_slot(&words, &f.cols, f.n, t, |row| pred[row]);
        undecided.push(p.undecided.len());
        match p.state {
            SlotState::Inf => inf += 1,
            SlotState::Settled => settled += 1,
            SlotState::Unsettled => unsettled += 1,
        }
    }
    undecided.sort_unstable();
    let q = |p: usize| undecided[(undecided.len() - 1) * p / 100];
    println!(
        "slots {total} inf {inf} settled {settled} unsettled {unsettled} share {:.3}; undecided rows p50 {} p90 {} p99 {} max {}",
        (inf + settled) as f64 / total as f64,
        q(50),
        q(90),
        q(99),
        undecided[undecided.len() - 1]
    );
}
