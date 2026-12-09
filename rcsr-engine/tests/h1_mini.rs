//! #1444: the h1-mini fixture panel is byte-deterministic, the strip list S is pinned, and the hash tool
//! prints hashes only. #1450: a run in one-generation chunks equals the straight run after S. The controls on
//! the pinned binary are `scripts/h1-mini/` runs (docs/h1-mini.md).

#[path = "common/h1_mini.rs"]
mod h1_mini;
#[path = "common/rcsr.rs"]
mod rcsr_cmd;
#[path = "common/scratch.rs"]
mod scratch;

use std::path::{Path, PathBuf};
use std::process::Command;

const STRIP_JQ: &str = "del(.timing, .elapsed_seconds, .gpu, .dispatch, .checkpoint, .tool, .device_probed, .backend_reason, .threads, .process_backend,\n    .baselines.knn.seconds, .fitting.gpu_batches, .preparation.store_memory,\n    .search.cumulative.chunks, .search.cumulative.device_hours, .search.cumulative.elapsed_seconds, .search.cumulative.ledger_wall_s)\n";

fn script_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("scripts").join("h1-mini")
}

fn jq(filter_file: &Path, input: &str) -> String {
    let dir = scratch::Scratch::new("h1-mini-jq");
    let file = dir.join("in.json");
    std::fs::write(&file, input).unwrap();
    let out = Command::new("jq").arg("-S").arg("-c").arg("-f").arg(filter_file).arg(&file).output().expect("run jq");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

#[test]
fn h1_mini_panel_is_byte_identical_for_the_same_seed() {
    let a = h1_mini::h1_mini_panel_csv(11);
    assert_eq!(a, h1_mini::h1_mini_panel_csv(11));
    assert_ne!(a, h1_mini::h1_mini_panel_csv(12));
    assert_eq!(a.iter().filter(|&&c| c == b'\n').count(), h1_mini::H1_MINI_SYMBOLS * h1_mini::H1_MINI_BARS + 1);
    assert!(h1_mini::H1_MINI_SYMBOLS >= 8);
    assert_eq!(rcsr::manifest::sha256_hex(&a), PANEL_11_SHA256);
}

const PANEL_11_SHA256: &str = "5cb7c9f18158220c44fa64bdadb1ff742e15b1b117203926def025577082fe4a";

#[test]
fn the_strip_list_is_pinned() {
    let text = std::fs::read_to_string(script_dir().join("strip.jq")).unwrap();
    assert_eq!(text, STRIP_JQ);
}

#[test]
fn the_strip_removes_exactly_the_listed_keys() {
    let input = r#"{
      "timing":{"total":1},"elapsed_seconds":2,"gpu":{"a":1},"dispatch":{"route_ledger":[1]},"checkpoint":{"saved_to":"x"},
      "tool":"t","device_probed":true,"backend_reason":"r","threads":4,"process_backend":"p",
      "baselines":{"knn":{"seconds":1.5,"error":0.25},"other":1},
      "fitting":{"gpu_batches":3,"iters":12},
      "preparation":{"store_memory":9,"rows":100},
      "search":{"cumulative":{"chunks":2,"device_hours":0.1,"elapsed_seconds":3,"ledger_wall_s":4,"generations":30},"islands":4},
      "pareto":[{"expression_exact":"x","error":0.5}],
      "wall_s":7,"search_seconds":8,"rows_per_s":9
    }"#;
    let kept = r#"{"baselines":{"knn":{"error":0.25},"other":1},"fitting":{"iters":12},"pareto":[{"error":0.5,"expression_exact":"x"}],"preparation":{"rows":100},"rows_per_s":9,"search":{"cumulative":{"generations":30},"islands":4},"search_seconds":8,"wall_s":7}"#;
    assert_eq!(jq(&script_dir().join("strip.jq"), input), kept);
}

fn fake_run(dir: &Path, marker: &str) {
    let ckpt = format!(
        "rcsr-checkpoint 1\nbuild commit {marker}\narchive 1 {marker}\narchive_hash {marker}\nfinal 1 4000 {marker}\nsol {marker}\nfsol {marker}\nind {marker}\nrng {marker}\nmix {marker}\nqd_known {marker}\n"
    );
    std::fs::write(dir.join("unit.ckpt"), ckpt).unwrap();
    let run = format!(
        "{{\"timing\":{{\"total\":{marker:?}}},\"objective\":{{\"finalist\":{{\"expression_exact\":\"f{marker}\"}}}},\"pareto\":[{{\"expression_exact\":\"x{marker}\"}}],\"split\":\"s{marker}\"}}"
    );
    std::fs::write(dir.join("run.json"), run).unwrap();
}

fn hash_tool(args: &[&Path]) -> (bool, String) {
    let out = Command::new("bash").arg(script_dir().join("hash.sh")).args(args).output().expect("run hash.sh");
    (out.status.success(), String::from_utf8(out.stdout).unwrap())
}

#[test]
fn the_hash_tool_prints_hashes_and_no_run_value() {
    let dir = scratch::Scratch::new("h1-mini-hash");
    let a = dir.join("a");
    let b = dir.join("b");
    std::fs::create_dir(&a).unwrap();
    std::fs::create_dir(&b).unwrap();
    fake_run(&a, "SECRETVALUE1");
    fake_run(&b, "SECRETVALUE1");
    let (ok, first) = hash_tool(&[&a]);
    assert!(ok);
    let names: Vec<&str> = first.lines().map(|l| l.split(' ').next().unwrap()).collect();
    assert_eq!(
        names,
        ["ckpt_front", "ckpt_ind", "ckpt_rng_mix", "ckpt_qd", "run_pareto", "run_pareto_expressions", "run_finalist", "run_stripped"]
    );
    for line in first.lines() {
        let (_, h) = line.split_once(' ').unwrap();
        assert_eq!(h.len(), 64, "{line}");
        assert!(h.bytes().all(|c| c.is_ascii_hexdigit()), "{line}");
    }
    assert!(!first.contains("SECRETVALUE1"));
    assert_eq!(hash_tool(&[&b]).1, first);
    fake_run(&b, "SECRETVALUE2");
    let (_, second) = hash_tool(&[&b]);
    for (x, y) in first.lines().zip(second.lines()) {
        assert_ne!(x, y);
    }
}

#[test]
fn the_keys_mode_names_differing_paths_and_no_value() {
    let dir = scratch::Scratch::new("h1-mini-keys");
    let a = dir.join("a");
    let b = dir.join("b");
    std::fs::create_dir(&a).unwrap();
    std::fs::create_dir(&b).unwrap();
    fake_run(&a, "SECRETVALUE1");
    fake_run(&b, "SECRETVALUE2");
    let (ok, out) = hash_tool(&[Path::new("keys"), &a, &b]);
    assert!(ok);
    assert_eq!(out.lines().collect::<Vec<_>>(), ["objective.finalist.expression_exact", "pareto.0.expression_exact", "split"]);
    assert!(!out.contains("SECRETVALUE"));
}

const VARS: &str = "r1,r3,r6,r12,r24,r48,vol20,vol60,ma20,ma50,rsi14,range1,clv1,body1,don20,vz96";
const OPS: &str = "add,sub,mul,div,abs,exp,square,tanh,logistic,gauss,min,max,greater,if";
const FEATURES: &str = "returns,ma,vol,rsi,range,candle,donchian,vz";

fn rcsr_ok(dir: &Path, args: &[&str]) {
    let out = rcsr_cmd::rcsr().current_dir(dir).args(args).output().expect("run rcsr");
    assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
}

/// The CPU arm of `scripts/h1-mini/h1-mini.sh run` in processes of one generation each: a zero
/// `--time-budget` stops every chunk after one generation, so the chunk boundaries do not depend on the
/// clock. `chunks` interim chunks run before the last process, which resumes and runs to generation 30.
fn h1_mini_run(store: &Path, seed: u32, chunks: usize) -> String {
    let feat = store.join("feat.rcsb");
    let targets = store.join("feat.targets.json");
    let out = store.join(format!("out-{seed}-{chunks}"));
    std::fs::create_dir(&out).unwrap();
    let ckpt = out.join("unit.ckpt");
    let json = out.join("run.json");
    let seed_arg = seed.to_string();
    let mut k = 0;
    loop {
        let resume = ckpt.exists();
        let interim = k < chunks;
        let mut args: Vec<&str> = vec![
            "--data", feat.to_str().unwrap(), "--target", "lbl_h1_y", "--target-spec", targets.to_str().unwrap(), "--vars", VARS,
            "--time", "ts", "--group-by", "symbol", "--split", "temporal", "--validation-frac", "0.2", "--test-frac", "0.2",
            "--metric", "squared", "--objective", "sharpe", "--cost-bps", "10", "--fill", "drop", "--require-clean-inputs",
            "--calibration", "anchors", "--max-memory", "16GiB", "--ops", OPS, "--max-complexity", "12", "--pop", "32",
            "--islands", "4", "--explore-islands", "1", "--migration-policy", "ring-tournament", "--qd-policy", "--qd-descriptor", "book",
            "--adaptive-mix", "--patience", "0", "--fit-accept", "fitness", "--fit-thresholds", "--fit-iters", "3", "--fit-rows", "1024",
            "--fitness", "pnl", "--pnl-blocks", "8", "--pnl-block-lambda", "1", "--position", "long_only", "--threshold", "1e-30",
            "--min-trades", "10", "--band", "0", "--min-holding", "12", "--migration-interval", "25", "--cpu", "--quiet",
            "--seed", &seed_arg, "--generations", "30", "--save", ckpt.to_str().unwrap(), "--save-every", "10", "--json-out", json.to_str().unwrap(),
        ];
        if resume {
            args.extend(["--resume", ckpt.to_str().unwrap()]);
        }
        if interim {
            args.extend(["--time-budget", "0", "--interim-chunk"]);
        }
        rcsr_ok(store, &args);
        let text = std::fs::read_to_string(&json).unwrap();
        if !text.contains("\"interim\":true") {
            assert!(k == chunks, "the run ended after {k} interim chunks, not {chunks}");
            return text;
        }
        k += 1;
    }
}

fn h1_mini_store(seed: u64) -> scratch::Scratch {
    let dir = scratch::Scratch::new("h1-mini-chunks");
    let csv = dir.join("panel.csv");
    std::fs::write(&csv, h1_mini::h1_mini_panel_csv(seed)).unwrap();
    rcsr_ok(dir.path(), &["import", csv.to_str().unwrap(), dir.join("panel.rcsb").to_str().unwrap(), "--time", "ts", "--quiet"]);
    rcsr_ok(
        dir.path(),
        &[
            "enrich", "--data", dir.join("panel.rcsb").to_str().unwrap(), "--out", dir.join("feat.rcsb").to_str().unwrap(),
            "--features", FEATURES, "--label", "long:1,name=h1,fee=10", "--cpu",
        ],
    );
    dir
}

fn assert_chunks_equal_straight(seed: u32) {
    let store = h1_mini_store(7);
    let strip = script_dir().join("strip.jq");
    let straight = h1_mini_run(store.path(), seed, 0);
    let stripped = jq(&strip, &straight);
    assert!(stripped.contains("\"fit_accept\":{\"accepted\":"), "S keeps search.fit_accept");
    assert!(stripped.contains("\"books\":{"), "S keeps search.books");
    for chunks in [2, 3] {
        let chunked = h1_mini_run(store.path(), seed, chunks);
        assert_eq!(jq(&strip, &chunked), stripped, "seed {seed}: {chunks} interim chunks against the straight run");
    }
}

#[test]
fn h1_mini_seed_11_in_chunks_equals_the_straight_run() {
    assert_chunks_equal_straight(11);
}

#[test]
fn h1_mini_seed_12_in_chunks_equals_the_straight_run() {
    assert_chunks_equal_straight(12);
}
