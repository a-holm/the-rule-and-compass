//! Block uncertainty and multiple-testing statistics, on fixtures whose answer
//! is known by hand or analytically.

use rcsr::inference::*;
use rcsr::rng::Mt;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn normal(rng: &mut Mt) -> f64 {
    let u1 = (rng.next_f64()).max(1e-300);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn ar1(n: usize, phi: f64, seed: u32) -> Vec<f64> {
    let mut rng = Mt::new(seed);
    let mut x = 0.0;
    let mut out = Vec::with_capacity(n);
    for i in 0..n + 200 {
        x = phi * x + normal(&mut rng);
        if i >= 200 {
            out.push(x);
        }
    }
    out
}

/// Overlapping labels: `y_t = e_t + ... + e_{t+h-1}` on iid innovations.
fn overlapping(n: usize, h: usize, seed: u32) -> Vec<f64> {
    let mut rng = Mt::new(seed);
    let e: Vec<f64> = (0..n + h).map(|_| normal(&mut rng)).collect();
    (0..n).map(|t| e[t..t + h].iter().sum()).collect()
}

#[test]
fn cvar_is_the_mean_of_the_worst_tail() {
    let r = [-0.05, -0.03, 0.01, 0.02, 0.04, -0.01, 0.03, 0.0, 0.02, 0.01];
    assert!(close(cvar(&r, 0.95), -0.05, 1e-15));
    assert!(close(cvar(&r, 0.90), -0.05, 1e-15));
    assert!(close(cvar(&r, 0.80), -0.04, 1e-15));
    assert!(close(cvar(&r, 0.70), (-0.05 - 0.03 - 0.01) / 3.0, 1e-15));
}

#[test]
fn calmar_is_cagr_over_drawdown() {
    assert!(close(calmar(0.30, -0.15), 2.0, 1e-15));
    assert!(calmar(0.30, 0.0).is_nan());
}

#[test]
fn break_even_and_cost_ladder_match_a_hand_fixture() {
    let gross = [0.02, 0.0, 0.01, -0.01];
    let cost = [0.0005, 0.0005, 0.0, 0.0005];
    let net: Vec<f64> = gross.iter().zip(&cost).map(|(g, c)| g - c).collect();
    // mean gross 0.005, mean cost 0.000375: break-even is 10 * 0.005 / 0.000375.
    assert!(close(break_even_bps(&net, &gross, 10.0), 133.333_333_333_333_3, 1e-9));
    let ladder = cost_ladder(&net, &gross, 10.0, &[0.5, 1.0, 2.0, 3.0], 4.0);
    let expect = [0.0048125, 0.004625, 0.00425, 0.003875];
    for (row, e) in ladder.iter().zip(expect) {
        assert!(close(row.mean_return, e, 1e-15), "{:?}", row);
    }
    assert_eq!(ladder[3].cost_bps_per_side, 30.0);
    // At the break-even cost the mean net return is zero.
    let at_break_even = cost_ladder(&net, &gross, 10.0, &[13.333_333_333_333_33], 4.0);
    assert!(at_break_even[0].mean_return.abs() < 1e-15);
}

#[test]
fn benjamini_hochberg_step_up() {
    let p = [0.04, 0.001, 0.5, 0.02];
    let bh = bh_fdr(&p, 0.10);
    // sorted 0.001, 0.02, 0.04, 0.5 against 0.025, 0.05, 0.075, 0.10
    assert_eq!(bh.rejected, vec![true, true, false, true]);
    assert_eq!(bh.n_rejected, 3);
    let adj = [0.16 / 3.0, 0.004, 0.5, 0.04];
    for (a, e) in bh.adjusted.iter().zip(adj) {
        assert!(close(*a, e, 1e-15), "{} vs {}", a, e);
    }
    assert_eq!(bh_fdr(&[0.2, 0.3], 0.10).n_rejected, 0);
}

#[test]
fn null_p_uses_one_plus_count_over_b_plus_one() {
    let null = [1.0, 2.0, 5.0, 6.0, 7.0];
    assert!(close(null_p(5.0, &null), 4.0 / 6.0, 1e-15));
    assert!(close(null_p(100.0, &null), 1.0 / 6.0, 1e-15));
    assert!(close(null_p(-1.0, &null), 1.0, 1e-15));
}

#[test]
fn participation_ratio_counts_independent_trials() {
    let identical = vec![vec![1.0, 1.0, 1.0], vec![1.0, 1.0, 1.0], vec![1.0, 1.0, 1.0]];
    assert!(close(participation_ratio(&identical), 1.0, 1e-15));
    let identity = vec![vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]];
    assert!(close(participation_ratio(&identity), 3.0, 1e-15));
    let rho = vec![vec![1.0, 0.5], vec![0.5, 1.0]];
    assert!(close(participation_ratio(&rho), 4.0 / 2.5, 1e-15));
    let cols = vec![
        vec![1.0, -1.0, 1.0, -1.0],
        vec![1.0, 1.0, -1.0, -1.0],
        vec![2.0, -2.0, 2.0, -2.0],
    ];
    let c = correlation_matrix(&cols);
    assert!(close(c[0][2], 1.0, 1e-12) && close(c[0][1], 0.0, 1e-12));
    // columns 0 and 2 are one trial, column 1 another
    assert!(close(participation_ratio(&c), 9.0 / 5.0, 1e-12));
}

#[test]
fn deflated_sharpe_matches_hand_values() {
    // One trial: PSR against zero. z = 0.1 * sqrt(100) / sqrt(1 + 0.1^2 * 2/4) = 1 / 1.0025.
    let psr = deflated_sharpe(0.1, 101.0, 0.0, 3.0, 1.0, 1.0);
    assert_eq!(psr.sr0, 0.0);
    assert!(close(psr.dsr, 0.840_740, 2e-5), "{}", psr.dsr);
    // 100 trials, unit trial variance: Phi^-1(0.99) = 2.3263479, Phi^-1(1 - 1/(100 e)) = 2.6807.
    let sr0 = expected_max_sharpe(100.0, 1.0);
    let hand = (1.0 - EULER_GAMMA) * 2.326_347_874 + EULER_GAMMA * 2.6807;
    assert!(close(sr0, hand, 2e-3), "{} vs {}", sr0, hand);
    // Deflation lowers the DSR and a larger trial count lowers it more.
    let a = deflated_sharpe(0.3, 250.0, -0.2, 4.5, 10.0, 0.01);
    let b = deflated_sharpe(0.3, 250.0, -0.2, 4.5, 100.0, 0.01);
    assert!(b.sr0 > a.sr0 && b.dsr < a.dsr);
    assert_eq!((a.t, a.skew, a.kurtosis, a.n_trials), (250.0, -0.2, 4.5, 10.0));
}

fn cols_from(a: &[f64], blocks: usize) -> usize {
    a.len() / blocks
}

#[test]
fn pbo_is_one_for_mirrored_candidates() {
    // Candidate A trends down block by block; B = -A. The in-sample winner is
    // always the out-of-sample loser.
    let rows = 6;
    let blocks = 4;
    let level = [4.0, 1.0, -2.0, -3.0];
    let mut a = Vec::new();
    for l in level {
        for i in 0..rows {
            a.push(l + if i % 2 == 0 { 0.5 } else { -0.5 });
        }
    }
    assert_eq!(cols_from(&a, blocks), rows);
    let b: Vec<f64> = a.iter().map(|v| -v).collect();
    let pbo = pbo_cscv(&[a.clone(), b], blocks).unwrap();
    assert_eq!(pbo.combinations, 6);
    assert_eq!(pbo.pbo, 1.0);
    // rank 1 of 2: omega = 1/3, logit = ln(0.5)
    assert!(pbo.logits.iter().all(|&l| close(l, 0.5f64.ln(), 1e-12)));

}

fn pbo_fixture(k: usize, rows: usize, blocks: usize, drift: &[f64], seed: u32) -> Vec<Vec<f64>> {
    let mut rng = Mt::new(seed);
    (0..k)
        .map(|c| {
            (0..rows * blocks)
                .map(|_| drift.get(c).copied().unwrap_or(0.0) + 0.01 * normal(&mut rng))
                .collect()
        })
        .collect()
}

#[test]
fn pbo_is_zero_for_a_noisy_candidate_with_a_real_edge() {
    let cols = pbo_fixture(8, 30, 8, &[0.01], 7);
    let p = pbo_cscv(&cols, 8).unwrap();
    assert_eq!(p.combinations, 70);
    assert_eq!(p.pbo, 0.0, "mean logit {}", p.mean_logit);
}

#[test]
fn pbo_is_near_one_half_for_iid_noise_candidates() {
    let cols = pbo_fixture(24, 30, 8, &[], 11);
    let p = pbo_cscv(&cols, 8).unwrap();
    assert!(p.pbo >= 0.3 && p.pbo <= 0.7, "pbo {}", p.pbo);
}

#[test]
fn pbo_counts_a_tie_with_the_winner_as_not_worse_than_it() {
    // rank = #{oos <= oos[best]}: identical candidates tie on every split,
    // the winner ranks last of k and no combination counts as overfit.
    let a: Vec<f64> = (0..48).map(|i| if i % 2 == 0 { 0.02 } else { -0.01 }).collect();
    let p = pbo_cscv(&[a.clone(), a.clone(), a], 4).unwrap();
    assert_eq!(p.pbo, 0.0);
    assert!(p.logits.iter().all(|&l| close(l, 3.0f64.ln(), 1e-12)));
}

#[test]
fn pbo_rejects_a_bad_block_count() {
    let c = vec![vec![0.0; 40], vec![0.0; 40]];
    assert!(pbo_cscv(&c, 3).is_err());
    assert!(pbo_cscv(&c[..1], 4).is_err());
}

#[test]
fn spa_separates_signal_from_noise() {
    let mut rng = Mt::new(11);
    let n = 600;
    let noise: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let mut rng2 = Mt::new(12);
    let noise2: Vec<f64> = (0..n).map(|_| normal(&mut rng2)).collect();
    let signal: Vec<f64> = noise2.iter().map(|v| v + 0.5).collect();
    let null_only = spa_test(&[noise.clone(), noise2.clone()], 5, 2000, 3).unwrap();
    assert!(null_only.p_consistent > 0.10, "{:?}", null_only);
    let with_signal = spa_test(&[noise, signal], 5, 2000, 3).unwrap();
    assert!(with_signal.p_consistent <= 0.01, "{:?}", with_signal);
    assert_eq!(with_signal.best_model, Some(1));
    assert!(with_signal.p_lower <= with_signal.p_consistent + 1e-12);
    assert!(with_signal.p_upper >= with_signal.p_consistent - 1e-12);
    // identical across runs
    let again = spa_test(&[vec![0.1, -0.2, 0.3, 0.0, 0.1, 0.2, -0.1, 0.05]], 2, 500, 9).unwrap();
    let twice = spa_test(&[vec![0.1, -0.2, 0.3, 0.0, 0.1, 0.2, -0.1, 0.05]], 2, 500, 9).unwrap();
    assert_eq!((again.statistic, again.p_consistent), (twice.statistic, twice.p_consistent));
}

#[test]
fn bootstrap_is_reproducible_and_matches_the_sample_mean() {
    let x = ar1(500, 0.3, 5);
    let a = block_bootstrap(&x, 10, 500, 7, 365.0, 0.95);
    let b = block_bootstrap(&x, 10, 500, 7, 365.0, 0.95);
    assert_eq!(a.mean_ci.lo, b.mean_ci.lo);
    assert_eq!(a.design_effect, b.design_effect);
    assert!(close(a.mean, x.iter().sum::<f64>() / 500.0, 1e-15));
    assert!(a.mean_ci.lo < a.mean && a.mean < a.mean_ci.hi);
    assert!(close(a.sharpe_annual, a.sharpe_per_period * 365f64.sqrt(), 1e-12));
}

#[test]
fn design_effect_recovers_the_ar1_variance_inflation() {
    // Var(mean) inflates by (1 + phi) / (1 - phi) = 17/3 for phi = 0.7.
    // The estimate of one series is noisy (about 10% at this length), so the
    // test averages eight independent series.
    let mut total = 0.0;
    for k in 0..8 {
        let x = ar1(40_000, 0.7, 21 + k);
        let s = block_bootstrap(&x, 300, 2000, 4 + k, 8760.0, 0.95);
        assert!(close(s.effective_n, 40_000.0 / s.design_effect, 1e-9));
        total += s.design_effect;
    }
    let de = total / 8.0;
    assert!((5.1..=6.2).contains(&de), "mean DE {}", de);
}

#[test]
fn design_effect_recovers_the_overlapping_label_inflation() {
    // Labels spanning h periods inflate Var(mean) by h against an iid view.
    let h = 12;
    let mut total = 0.0;
    for k in 0..8 {
        let x = overlapping(40_000, h, 31 + k);
        total += block_bootstrap(&x, 240, 2000, 4 + k, 8760.0, 0.95).design_effect;
    }
    let de = total / 8.0;
    assert!((10.8..=13.2).contains(&de), "mean DE {}", de);
    // The auto block length respects the label span and the holding period.
    assert_eq!(auto_block_len(40_000, h, 3), 35);
    assert_eq!(auto_block_len(1000, 5, 40), 40);
    assert_eq!(auto_block_len(8, 100, 100), 8);
}

#[test]
fn iid_over_rejects_on_ar1_and_the_block_does_not() {
    // The true mean is zero. A 95% interval should exclude zero about 5% of
    // the time.
    let trials = 200;
    let (mut iid_reject, mut block_reject) = (0, 0);
    for k in 0..trials {
        let x = ar1(400, 0.7, 1000 + k as u32);
        let iid = bootstrap_draws(&x, 1, 400, 17);
        let blk = bootstrap_draws(&x, 40, 400, 17);
        let excludes = |d: &Draws| {
            let mut m = d.means.clone();
            m.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let lo = quantile_sorted(&m, 0.025);
            let hi = quantile_sorted(&m, 0.975);
            lo > 0.0 || hi < 0.0
        };
        iid_reject += excludes(&iid) as usize;
        block_reject += excludes(&blk) as usize;
    }
    let iid_rate = iid_reject as f64 / trials as f64;
    let block_rate = block_reject as f64 / trials as f64;
    assert!(iid_rate >= 0.30, "iid rejection rate {}", iid_rate);
    assert!(block_rate <= 0.20, "block rejection rate {}", block_rate);
    assert!(block_rate + 0.15 < iid_rate);
}

#[test]
fn stationary_bootstrap_block_length() {
    let n = 100_000;
    for l in [5usize, 20, 50] {
        let mut rng = Mt::new(11);
        let (mut blocks, mut periods) = (0usize, 0usize);
        for _ in 0..10_000 {
            let b = stationary_blocks(n, l, &mut rng);
            assert_eq!(b.iter().map(|x| x.1).sum::<usize>(), n);
            blocks += b.len();
            periods += n;
        }
        let mean_len = periods as f64 / blocks as f64;
        assert!((mean_len - l as f64).abs() / l as f64 <= 0.05, "L {} mean {}", l, mean_len);
    }
}

#[test]
fn stationary_bootstrap_se_iid() {
    let mut rng = Mt::new(5);
    let x: Vec<f64> = (0..2_000).map(|_| normal(&mut rng)).collect();
    let d = stationary_bootstrap_draws(&x, 1, 10_000, 3);
    let se = sample_sd(&d.means);
    let expect = sample_sd(&x) / (x.len() as f64).sqrt();
    assert!((se - expect).abs() / expect <= 0.05, "se {} expect {}", se, expect);
}

#[test]
fn stationary_bootstrap_se_ar1() {
    let (n, phi, reps) = (2_000usize, 0.5f64, 50u32);
    let expect = ((1.0 / (1.0 - phi * phi)) / n as f64 * (1.0 + phi) / (1.0 - phi)).sqrt();
    for base in 1..=10u32 {
        let mut sum = 0.0;
        for r in 0..reps {
            let x = ar1(n, phi, base * 1_000 + r);
            sum += sample_sd(&stationary_bootstrap_draws(&x, 20, 400, base * 7 + r).means);
        }
        let se = sum / reps as f64;
        assert!((se - expect).abs() / expect <= 0.15, "base {} se {} expect {}", base, se, expect);
    }
}

#[test]
fn stationary_bootstrap_is_deterministic() {
    let x = ar1(500, 0.3, 2);
    let a = stationary_bootstrap_draws(&x, 10, 200, 7);
    let b = stationary_bootstrap_draws(&x, 10, 200, 7);
    assert_eq!(a.means, b.means);
    assert_ne!(a.means, stationary_bootstrap_draws(&x, 10, 200, 8).means);
}

#[test]
fn single_linkage_chains_and_isolates() {
    let c = vec![
        vec![1.0, 0.95, 0.0, 0.0],
        vec![0.95, 1.0, -0.92, 0.0],
        vec![0.0, -0.92, 1.0, 0.1],
        vec![0.0, 0.0, 0.1, 1.0],
    ];
    assert_eq!(single_linkage_clusters(&c, 0.9), vec![0, 0, 0, 1]);
    assert_eq!(single_linkage_clusters(&c, 0.99), vec![0, 1, 2, 3]);
}

#[test]
fn min_btl_matches_the_formula() {
    assert!(min_btl_years(1.0, 1.0).abs() < 1e-15);
    let e = expected_max_sharpe(30.0, 1.0);
    assert!(close(min_btl_years(1.0, 30.0), e * e, 1e-12));
    assert!(close(min_btl_years(2.0, 30.0), e * e / 4.0, 1e-12));
    assert!(min_btl_years(-0.5, 30.0).is_nan());
}

#[test]
fn break_even_nan_when_gross_nonpositive() {
    let gross = [-0.01, 0.0];
    let net = [-0.011, -0.001];
    assert!(break_even_bps(&net, &gross, 10.0).is_nan());
    assert_eq!(break_even_status(&net, &gross), "gross_nonpositive");
    // g == 0 exactly with a cost paid.
    assert!(break_even_bps(&[-0.001], &[0.0], 10.0).is_nan());
    assert_eq!(break_even_status(&[-0.001], &[0.0]), "gross_nonpositive");
    // g == 0 exactly and no cost: no_cost takes precedence.
    assert!(break_even_bps(&[0.0], &[0.0], 10.0).is_nan());
    assert_eq!(break_even_status(&[0.0], &[0.0]), "no_cost");
}

#[test]
fn break_even_positive_unchanged() {
    assert!(close(break_even_bps(&[0.019], &[0.02], 10.0), 200.0, 1e-9));
    assert_eq!(break_even_status(&[0.019], &[0.02]), "defined");
    assert_eq!(break_even_status(&[0.02], &[0.02]), "no_cost");
}

/// The unfloored closed form, written out independently of the library.
fn closed_form_emax(n: f64, v: f64) -> f64 {
    if !(n > 1.0) || !(v >= 0.0) {
        return 0.0;
    }
    use rcsr::noise::normal_quantile as z;
    v.sqrt() * ((1.0 - EULER_GAMMA) * z(1.0 - 1.0 / n) + EULER_GAMMA * z(1.0 - 1.0 / (n * std::f64::consts::E)))
}

fn n_grid() -> Vec<f64> {
    let mut g: Vec<f64> = vec![1.0, 1.0001, 1.001, 1.01, 1.1, 1.2, 1.25, 1.2835, 1.2836, 1.2837, 1.3, 1.5, 2.0, 3.0, 5.0, 10.0, 1e3, 1e6];
    let mut n = 1.0;
    while n <= 3.0 {
        g.push(n);
        n += 0.0005;
    }
    for i in 0..=20 {
        g.push(3.0 * (1e6f64 / 3.0).powf(i as f64 / 20.0));
    }
    g
}

#[test]
fn expected_max_sharpe_nonnegative_for_n_ge_1() {
    for n in n_grid() {
        for v in [0.0, 1e-6, 1.0, 4.0] {
            let e = expected_max_sharpe(n, v);
            assert!(e >= 0.0, "n={n} v={v} e={e}");
        }
    }
}

#[test]
fn expected_max_sharpe_monotone() {
    let mut g = n_grid();
    g.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut prev = expected_max_sharpe(g[0], 1.0);
    for &n in &g[1..] {
        let e = expected_max_sharpe(n, 1.0);
        assert!(e >= prev, "n={n} e={e} prev={prev}");
        prev = e;
    }
}

#[test]
fn expected_max_sharpe_unchanged_above_root() {
    let mut n_values = vec![1.2836 + 1e-9, 3.0, 10.0, 1000.0];
    for i in 0..200 {
        n_values.push(1.3 * (1e6f64 / 1.3).powf(i as f64 / 199.0));
    }
    for n in n_values {
        for v in [1e-6, 1.0, 4.0] {
            assert_eq!(expected_max_sharpe(n, v).to_bits(), closed_form_emax(n, v).to_bits(), "n={n} v={v}");
        }
    }
    for n in [-3.0, 0.0, 0.5, 1.0, f64::NAN] {
        assert_eq!(expected_max_sharpe(n, 1.0).to_bits(), closed_form_emax(n, 1.0).to_bits(), "n={n}");
    }
    assert_eq!(expected_max_sharpe(5.0, f64::NAN), 0.0);
    assert_eq!(expected_max_sharpe(5.0, -1.0), 0.0);
}

#[test]
fn dsr_not_above_psr_for_any_n_eff() {
    for sharpe in [-0.02, 0.01, 0.05] {
        let psr = deflated_sharpe(sharpe, 500.0, -0.1, 4.0, 1.0, 1e-4);
        for n in n_grid() {
            let d = deflated_sharpe(sharpe, 500.0, -0.1, 4.0, n, 1e-4);
            assert!(d.sr0 >= 0.0, "n={n}");
            assert!(d.dsr <= psr.dsr, "sharpe={sharpe} n={n} dsr={} psr={}", d.dsr, psr.dsr);
        }
    }
}

#[test]
fn min_btl_monotone_and_bounded() {
    assert_eq!(min_btl_years(1.0, 1.0001), 0.0);
    let mut g = n_grid();
    g.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut prev = min_btl_years(1.0, g[0]);
    for &n in &g[1..] {
        let y = min_btl_years(1.0, n);
        assert!(y >= prev, "n={n} y={y} prev={prev}");
        prev = y;
        if n >= 1.0767 {
            assert!(expected_max_sharpe(n, 1.0).powi(2) <= 2.0 * n.ln(), "n={n}");
        }
    }
}

#[test]
fn null_p_is_undefined_for_an_undefined_statistic() {
    let d: Vec<f64> = (0..99).map(|i| i as f64 / 99.0).collect();
    assert!(null_p(f64::NAN, &d).is_nan());
    assert!(null_p(f64::INFINITY, &d).is_nan());
    assert!(null_p(f64::NEG_INFINITY, &d).is_nan());
}

#[test]
fn null_p_skips_non_finite_draws() {
    assert_eq!(null_p(0.5, &[0.0, 1.0, f64::NAN, 2.0]), 3.0 / 4.0);
    assert!(null_p(0.0, &[f64::NAN; 99]).is_nan());
    assert!(null_p(0.0, &[]).is_nan());
}

#[test]
fn null_p_finite_inputs_are_unchanged() {
    let mut rng = Mt::new(1546);
    for case in 0..1000 {
        let b = 1 + (rng.next_f64() * 200.0) as usize % 200;
        let round = |v: f64| ((2.0 * v - 1.0) * 100.0).round() / 100.0;
        let draws: Vec<f64> = (0..b).map(|_| round(rng.next_f64())).collect();
        let observed = round(rng.next_f64());
        let count = draws.iter().filter(|&&v| v >= observed).count();
        let want = (1.0 + count as f64) / (b as f64 + 1.0);
        assert_eq!(null_p(observed, &draws).to_bits(), want.to_bits(), "case {case}");
    }
}

#[test]
fn bootstrap_p_is_undefined_for_a_non_finite_mean() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut x: Vec<f64> = (0..40).map(|i| ((i * 7) % 11) as f64 / 10.0 - 0.4).collect();
        x[13] = bad;
        let b = block_bootstrap(&x, 5, 999, 3, 365.0, 0.95);
        assert!(b.p_mean_positive.is_nan(), "{bad}: {}", b.p_mean_positive);
    }
}

#[test]
fn bootstrap_p_is_undefined_for_a_non_finite_mean_with_finite_draws() {
    let d = Draws { means: vec![0.1, -0.2, 0.3], sharpes: Vec::new() };
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(bootstrap_p_mean_positive(&[0.5, bad, 0.25], &d).is_nan(), "{bad}");
    }
    assert!(bootstrap_p_mean_positive(&[0.5, 0.25], &d).is_finite());
}

#[test]
fn bootstrap_p_skips_non_finite_draws() {
    let d = Draws { means: vec![0.1, f64::NAN, 0.3, -0.2], sharpes: Vec::new() };
    assert_eq!(bootstrap_p_mean_positive(&[0.5, 0.25], &d), 1.0 / 4.0);
}
