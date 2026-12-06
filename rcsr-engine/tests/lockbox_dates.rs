//! #1543: `rcsr audit --lockbox`, `rcsr prep --locked-test`, `rcsr panel build --start` and `--end`, and
//! `rcsr trials --table --locked-test` refuse the invalid values below with exit 2.

#[path = "common/rcsr.rs"]
mod rcsr_cmd;
#[path = "common/scratch.rs"]
mod scratch;

use scratch::Scratch;
use std::path::Path;
use std::process::Output;

/// 2030-01-01T00:00:00Z.
const T0: i64 = 1_893_456_000;

fn rcsr(args: &[&str]) -> Output {
    rcsr_cmd::rcsr().args(args).output().expect("run rcsr")
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn s(p: &Path) -> String {
    p.to_str().unwrap().to_string()
}

/// 400 daily rows from 2030-01-01: `x = sin(i / 7)`, `y = 2 x + 0.1`.
fn daily_csv(dir: &Path) -> String {
    let mut text = String::from("t,x,y\n");
    for i in 0..400i64 {
        let x = (i as f64 / 7.0).sin();
        text.push_str(&format!("{},{},{}\n", T0 + i * 86_400, x, 2.0 * x + 0.1));
    }
    let path = dir.join("daily.csv");
    std::fs::write(&path, text).unwrap();
    s(&path)
}

#[test]
fn audit_lockbox_flag_refuses_invalid_dates() {
    let sc = Scratch::new("lockbox-flag");
    let csv = daily_csv(sc.path());
    let audit = |lockbox: &str| rcsr(&["audit", "--data", &csv, "--target", "y", "--time", "t", "--lockbox", lockbox]);
    for bad in ["20300601,20300901", "2030-06-31,2030-09-01", "2030-13-01,2030-14-01"] {
        let o = audit(bad);
        assert_eq!(code(&o), 2, "{bad}: {}", stderr(&o));
        assert!(stderr(&o).contains("bad lockbox"), "{bad}: {}", stderr(&o));
    }
    let o = audit("2030-06-01,2030-09-01");
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    let text = format!("{}{}", stdout(&o), stderr(&o));
    assert!(text.contains("locked test 2030-06-01..2030-09-01"), "{text}");
}

#[test]
fn prep_locked_test_flag_refuses_invalid_dates() {
    let sc = Scratch::new("locked-test-flag");
    let input = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/prep/binance_1m.csv");
    let out = s(&sc.path().join("prep.rcsb"));
    let manifest = format!("{out}.manifest.json");
    let prep = |lock: &str| rcsr(&["prep", "--input", input, "--format", "binance", "--out", &out, "--locked-test", lock]);
    for bad in ["2030-02-30,2030-03-01", "2030-02-30,2030-04-01"] {
        let o = prep(bad);
        assert_eq!(code(&o), 2, "{bad}: {}", stderr(&o));
        assert!(
            stderr(&o).contains("--locked-test: bad lockbox start '2030-02-30': day 30 is out of range for 2030-02"),
            "{bad}: {}",
            stderr(&o)
        );
        assert!(!Path::new(&out).exists() && !Path::new(&manifest).exists(), "{bad}: a store was written");
    }
    let o = prep("2030-02-28,2030-04-01");
    assert_eq!(code(&o), 0, "{}", stderr(&o));
    assert!(Path::new(&out).exists() && Path::new(&manifest).exists());
}

/// A `panel build` with one date flag; the data and membership paths do not exist.
fn panel_build(dir: &Path, flag: &str, value: &str) -> Output {
    let (data, membership, out) = (s(&dir.join("absent.rcsb")), s(&dir.join("absent.csv")), s(&dir.join("panel.rcsb")));
    rcsr(&["panel", "build", "--data", &data, "--membership", &membership, "--out", &out, flag, value])
}

#[test]
fn panel_start_refuses_an_invalid_date() {
    let sc = Scratch::new("panel-start");
    let o = panel_build(sc.path(), "--start", "2030-02-30");
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert!(stderr(&o).contains("--start '2030-02-30': day 30 is out of range"), "{}", stderr(&o));
    let o = panel_build(sc.path(), "--start", "20300601");
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert!(stderr(&o).contains("--start '20300601': looks like a compact date"), "{}", stderr(&o));
    let o = panel_build(sc.path(), "--start", "2030-02-28");
    assert!(!stderr(&o).contains("--start"), "a valid date reached the refusal: {}", stderr(&o));
}

#[test]
fn panel_end_refuses_an_invalid_date() {
    let sc = Scratch::new("panel-end");
    let o = panel_build(sc.path(), "--end", "2030-13-01");
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert!(stderr(&o).contains("--end '2030-13-01': month 13 is out of range"), "{}", stderr(&o));
    let o = panel_build(sc.path(), "--end", "2030-02-28");
    assert!(!stderr(&o).contains("--end"), "a valid date reached the refusal: {}", stderr(&o));
}

#[test]
fn trials_locked_test_refuses_a_compact_date() {
    let o = rcsr(&["trials", "--table", "--locked-test", "20300601,20300901"]);
    assert_eq!(code(&o), 2, "{}", stderr(&o));
    assert!(stderr(&o).contains("looks like a compact date"), "{}", stderr(&o));
    let o = rcsr(&["trials", "--table", "--locked-test", "2030-06-01,2030-09-01"]);
    assert!(!stderr(&o).contains("--locked-test"), "a valid range reached the refusal: {}", stderr(&o));
}
