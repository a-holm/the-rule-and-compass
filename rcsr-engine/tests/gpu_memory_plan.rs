//! #293: the device memory plan, its named refusals and the allocation label.
//!
//! Device tests skip cleanly when no CUDA device is present.

#![cfg(feature = "cuda")]

#[path = "common/rcsr.rs"]
mod rcsr_cmd;
#[path = "common/launches.rs"]
mod launches;

use std::path::PathBuf;
use std::process::Output;

#[path = "common/scratch.rs"]
mod scratch;

use scratch::Scratch;

fn has_device() -> bool {
    let present = rcsr::gpu::probe().available();
    if !present {
        rcsr::backend::skip_without_device("skipping: no usable CUDA device");
    }
    present
}

fn tmp_csv(rows: usize) -> (Scratch, PathBuf) {
    let dir = Scratch::new("sine");
    let path = dir.join("sine.csv");
    let mut text = String::from("x,y\n");
    for i in 0..rows {
        let x = i as f64 * 0.001;
        text.push_str(&format!("{:.6},{:.9}\n", x, x.sin()));
    }
    std::fs::write(&path, text).unwrap();
    (dir, path)
}

fn rcsr(csv: &PathBuf, extra: &[&str]) -> Output {
    // Every test of this file needs the device, with and without `--gpu`.
    rcsr_cmd::rcsr_on_device()
        .args(["--data", csv.to_str().unwrap(), "--target", "y", "--vars", "x"])
        .args(["--generations", "2", "--seed", "1"])
        .args(extra)
        .output()
        .expect("run rcsr")
}

fn number_after(text: &str, key: &str) -> u64 {
    let at = text.find(key).unwrap_or_else(|| panic!("no {key} in {text}"));
    text[at + key.len()..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .parse()
        .unwrap()
}

#[test]
fn a_tiny_budget_under_gpu_exits_2_with_the_plan() {
    if !has_device() {
        return;
    }
    let (_dir, csv) = tmp_csv(2000);
    let out = rcsr(&csv, &["--gpu", "--gpu-memory", "1KiB"]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("GPU memory plan refused"), "{stderr}");
    assert!(stderr.contains("budget 1.00 KiB (1,024 bytes)"), "{stderr}");
    assert!(stderr.contains("smallest fix"), "{stderr}");
    let need = stderr.split("need ").nth(1).expect("need line");
    let bytes = need
        .split('(')
        .nth(1)
        .and_then(|s| s.split(" bytes").next())
        .expect("byte count")
        .replace(',', "");
    assert!(bytes.parse::<u64>().unwrap() > 1024, "{stderr}");
}

#[test]
fn a_tiny_budget_without_gpu_keeps_the_cpu_and_names_the_cause() {
    if !has_device() {
        return;
    }
    let (_dir, csv) = tmp_csv(2000);
    let out = rcsr(&csv, &["--gpu-memory", "1KiB", "--json", "--quiet"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("\"backend\":\"cpu\""), "{stdout}");
    assert!(stdout.contains("\"backend_reason\":\"device_memory"), "{stdout}");
}

#[test]
fn an_explicit_device_fit_that_does_not_fit_exits_2_at_the_fit_stage() {
    if !has_device() {
        return;
    }
    let rows = 100_000usize;
    let (_dir, csv) = tmp_csv(rows);
    let train = rows * 3 / 4;
    let budget = (train * 2 * 4 + (2 << 20)).to_string();
    let out = rcsr(
        &csv,
        &["--gpu", "--dispatch", "device", "--fit-strategy", "gpu", "--gpu-memory", budget.as_str()],
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("refused the fit stage"), "{stderr}");
    assert!(stderr.contains("--fit-strategy exact"), "{stderr}");
}

#[test]
fn a_normal_gpu_run_reports_a_resident_plan() {
    if !has_device() {
        return;
    }
    let (_dir, csv) = tmp_csv(5000);
    let out = rcsr(&csv, &["--gpu", "--dispatch", "device", "--json", "--quiet"]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    let launches = launches::device_launches(&stdout);
    eprintln!("forced device run: {launches} device launches counted");
    assert!(launches > 0, "a forced device run launched no kernel: {stdout}");
    assert!(stdout.contains("\"memory_plan\":{\"mode\":\"resident\""), "{stdout}");
    let plan = &stdout[stdout.find("\"memory_plan\"").unwrap()..];
    let required = number_after(plan, "\"required_bytes\":");
    let budget = number_after(plan, "\"budget_bytes\":");
    assert!(required > 0 && required <= budget, "{required} {budget}");
    let l2 = number_after(plan, "\"l2_bytes\":");
    assert!(l2 > 0);
    assert_eq!(l2, rcsr::gpu::device_info().unwrap().l2_bytes);
    assert!(plan.contains("\"refusal\":null"), "{plan}");
}

#[test]
fn a_refused_device_allocation_is_reported_with_its_bytes() {
    if !has_device() || rcsr::gpu::GpuEvaluator::unified_memory() {
        return;
    }
    let info = rcsr::gpu::device_info().expect("device info");
    let rows = 1usize << 30;
    let vars = (info.total / (4 * rows as u64)) as usize + 2;
    let cols = vec![0.0f32; 4];
    let y = vec![0.0f32; 4];
    assert!(rcsr::gpu::GpuEvaluator::new(&cols, rows, vars, &y).is_none());
    assert_eq!(rcsr::gpu::last_alloc_failure(), Some(rows as u64 * vars as u64 * 4));
}

fn frac(v: f64) -> f64 {
    v - v.floor()
}

/// #1080: a long/flat book fixture: `r = 0.01 x1 + noise` is the return, `y = r + 0.05 x2` the label.
fn pnl_fixture() -> (Scratch, String, String) {
    let dir = Scratch::new("check-plan");
    let mut text = String::from("t,x1,x2,r,y\n");
    for i in 0..600 {
        let f = i as f64;
        let x1 = frac(f * 0.618_033_988_749_894_9) - 0.5;
        let x2 = frac(f * 0.754_877_666_246_692_7) - 0.5;
        let noise = frac(f * 0.324_717_957_244_746) - 0.5;
        let r = 0.01 * x1 + 0.0005 * noise;
        text.push_str(&format!("{},{},{},{},{}\n", 1_600_000_000 + 900 * i, x1, x2, r, r + 0.05 * x2));
    }
    let data = dir.join("d.csv");
    std::fs::write(&data, text).unwrap();
    let spec = "{\"schema\":\"rcsr-target-spec/1\",\"targets\":[{\"column\":\"y\",\"name\":\"raw_target\",\
         \"kind\":\"forward_return\",\"deprecated\":false,\"return_column\":\"r\",\"return_units\":\"log\",\
         \"horizon_seconds\":900,\"entry_offset_seconds\":900,\"delay_seconds\":0,\
         \"entry_price\":\"next open\",\"exit_price\":\"close\",\"offset\":0.0,\
         \"scale\":{\"kind\":\"constant\",\"value\":1.0},\"clip\":null,\"units\":\"log_return\",\
         \"cost_bps\":null,\"cost_in_label\":false,\"construction_columns\":[],\"note\":null}]}";
    let spec_path = dir.join("s.json");
    std::fs::write(&spec_path, spec).unwrap();
    let (d, s) = (data.to_string_lossy().into_owned(), spec_path.to_string_lossy().into_owned());
    (dir, d, s)
}

fn pnl_run(data: &str, spec: &str, extra: &[&str]) -> (Output, Option<rcsr::devlog::Json>) {
    let out = rcsr_cmd::rcsr_on_device()
        .args([
            "--gpu", "--dispatch", "device", "--fit-strategy", "gpu", "--data", data, "--target", "y", "--vars", "x1,x2",
            "--time", "t", "--split", "temporal", "--target-spec", spec, "--no-dev-log", "--seed", "3", "--generations", "6",
            "--pop", "48", "--metric", "squared", "--json", "--quiet", "--objective", "pnl", "--cost-bps", "5",
            "--validation-frac", "0.3", "--fitness", "pnl", "--min-holding", "12", "--min-trades", "20",
        ])
        .args(extra)
        .output()
        .expect("run rcsr");
    let json = rcsr::devlog::Json::parse(String::from_utf8_lossy(&out.stdout).trim());
    (out, json)
}

fn generation_sum(run: &rcsr::devlog::Json, key: &str) -> usize {
    match run.get("gpu").and_then(|g| g.get("generations")) {
        Some(rcsr::devlog::Json::Arr(gens)) => gens.iter().map(|g| g.get(key).and_then(|v| v.as_usize()).unwrap_or(0)).sum(),
        _ => panic!("no gpu.generations"),
    }
}

/// #1080: with the budget at which every planned term fits and the check
/// columns and planes do not, an explicit device fit run exits 0, stays
/// resident with no refusal, and reports the check off: `check_route` cpu
/// with `device_memory`, no check terms and one `nonfinite_device_refused`.
#[test]
fn a_check_that_does_not_fit_leaves_the_run_resident_and_exits_0() {
    if !has_device() {
        return;
    }
    let (_dir, data, spec) = pnl_fixture();
    let (out, run) = pnl_run(&data, &spec, &[]);
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    let run = run.expect("json");
    let plan = run.get("gpu").and_then(|g| g.get("memory_plan")).expect("memory plan");
    assert_eq!(plan.get("check_route").and_then(|v| v.as_str()), Some("device"));
    let terms = plan.get("terms").unwrap();
    let check = terms.get("check_f64").and_then(|v| v.as_usize()).unwrap() + terms.get("check_bits").and_then(|v| v.as_usize()).unwrap();
    let required = plan.get("required_bytes").and_then(|v| v.as_usize()).unwrap();
    assert!(check > 0 && required > check, "{required} {check}");
    let slots = generation_sum(&run, "nonfinite") + generation_sum(&run, "nonfinite_trade_floor");
    println!(
        "check on: {} settled of {} full passes, {slots} check slots",
        generation_sum(&run, "nonfinite_device"),
        generation_sum(&run, "nonfinite_full")
    );
    assert!(generation_sum(&run, "nonfinite_full") > 0, "the fixture gives full check passes ({slots} check slots)");
    assert_eq!(generation_sum(&run, "nonfinite_device_refused"), 0);

    let budget = (required - check / 2).to_string();
    let (out, run) = pnl_run(&data, &spec, &["--gpu-memory", budget.as_str()]);
    assert_eq!(out.status.code(), Some(0), "{}", String::from_utf8_lossy(&out.stderr));
    let run = run.expect("json");
    let plan = run.get("gpu").and_then(|g| g.get("memory_plan")).expect("memory plan");
    assert_eq!(plan.get("mode").and_then(|v| v.as_str()), Some("resident"));
    assert_eq!(plan.get("fit_route").and_then(|v| v.as_str()), Some("device"));
    assert_eq!(plan.get("check_route").and_then(|v| v.as_str()), Some("cpu"));
    assert_eq!(plan.get("check_reason").and_then(|v| v.as_str()), Some("device_memory"));
    assert_eq!(plan.get("terms").and_then(|t| t.get("check_f64")).and_then(|v| v.as_usize()), Some(0));
    assert!(matches!(plan.get("refusal"), Some(rcsr::devlog::Json::Null)), "refusal is not null");
    assert_eq!(generation_sum(&run, "nonfinite_device_refused"), 1);
    assert_eq!(generation_sum(&run, "nonfinite_device"), 0);
}
