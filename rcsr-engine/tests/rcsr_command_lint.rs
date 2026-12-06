//! #822: a test builds its `rcsr` child through `tests/common/rcsr.rs`, which sets
//! `RCSR_GPU=0` unless the test calls `rcsr_on_device`. A bare
//! `Command::new(env!("CARGO_BIN_EXE_rcsr"))` makes a device call from the child in a CUDA
//! build, which crashes or hangs a compute-sanitizer pass (#805). Any use of the binary
//! path outside the helper fails here, except the entries below.
//!
//! #1651: a test that needs a program writes it through `tests/common/stub.rs`. A mode change
//! or a shebang literal in any other test file fails here, except the entries below.

use std::fs;
use std::path::{Path, PathBuf};

const HELPER: &str = "tests/common/rcsr.rs";
const STUB_HELPER: &str = "tests/common/stub.rs";

/// `(file, reason)`: files that use the binary path for something other than a plain child.
const ALLOWED: &[(&str, &str)] = &[
    ("tests/report_integrity.rs", "hashes and copies the binary; the child it starts goes through the manifest verifier"),
    ("tests/launchers.rs", "gives the path to rcsr-launch scripts that run with RCSR_GPU=0"),
    ("tests/cpu_makes_no_device_call.rs", "counts /dev/nvidia opens of rcsr under strace and must not set RCSR_GPU=0"),
    ("tests/rcsr_command_lint.rs", "names the token it searches for"),
];

fn uses_the_binary_path(line: &str) -> bool {
    let t = line.trim_start();
    !t.starts_with("//") && (t.contains("CARGO_BIN_EXE_rcsr\"") || t.contains("CARGO_BIN_EXE_rcsr-bench\""))
}

/// The tokens by which a test makes a program from a file: a mode change, the unix mode extension
/// traits and a shebang literal.
const EXECUTABLE_TOKENS: &[&str] = &["set_permissions", "PermissionsExt", "OpenOptionsExt", "from_mode(0o7", "\"#!/"];

/// `(file, reason)`: files that hold one of the tokens without writing a program.
const EXECUTABLE_ALLOWED: &[(&str, &str)] = &[
    ("tests/protocol.rs", "sets the mode of a directory to make a stat fail; no program is written"),
    ("tests/rcsr_command_lint.rs", "names the tokens it searches for"),
];

fn writes_an_executable(line: &str) -> bool {
    let t = line.trim_start();
    !t.starts_with("//") && EXECUTABLE_TOKENS.iter().any(|token| t.contains(token))
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The problems of one lint: a file under `tests/` other than `helper` with a line for which `hit`
/// holds and no entry in `allowed`, and an entry in `allowed` that has no such line.
fn files_outside_the_helper(helper: &str, allowed: &[(&str, &str)], hit: fn(&str) -> bool, advice: &str) -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    rust_files(&root.join("tests"), &mut files);
    files.sort();
    let mut problems = Vec::new();
    let mut used = Vec::new();
    for file in files {
        let rel = file.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
        if rel == helper {
            continue;
        }
        let hits: Vec<usize> = fs::read_to_string(&file)
            .unwrap()
            .lines()
            .enumerate()
            .filter(|(_, l)| hit(l))
            .map(|(n, _)| n + 1)
            .collect();
        if hits.is_empty() {
            continue;
        }
        if allowed.iter().any(|(path, _)| *path == rel) {
            used.push(rel);
        } else {
            problems.push(format!("{rel}: line(s) {hits:?} {advice}"));
        }
    }
    for (path, reason) in allowed {
        assert!(!reason.is_empty(), "{path} needs a reason");
        if *path != "tests/rcsr_command_lint.rs" && !used.iter().any(|u| u == path) {
            problems.push(format!("stale allowed entry {path}"));
        }
    }
    problems
}

#[test]
fn no_test_spawns_rcsr_outside_the_shared_helper() {
    let advice = "use CARGO_BIN_EXE_rcsr; build the child with common/rcsr.rs (rcsr() or rcsr_on_device())";
    let problems = files_outside_the_helper(HELPER, ALLOWED, uses_the_binary_path, advice);
    assert!(problems.is_empty(), "bare rcsr spawns:\n{}", problems.join("\n"));
}

#[test]
fn no_test_writes_an_executable_outside_the_stub_helper() {
    let advice = "change a file mode or hold a shebang literal; write the program with common/stub.rs (Stub::new, Stub::command)";
    let problems = files_outside_the_helper(STUB_HELPER, EXECUTABLE_ALLOWED, writes_an_executable, advice);
    assert!(problems.is_empty(), "executables written outside the stub helper:\n{}", problems.join("\n"));
}

#[test]
fn the_executable_matcher_flags_a_mode_change_and_a_shebang_and_not_a_comment() {
    assert!(writes_an_executable("    std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o755)).unwrap();"));
    assert!(writes_an_executable("set_permissions(&p, Permissions::from_mode(0o755))"));
    assert!(writes_an_executable("use std::os::unix::fs::PermissionsExt;"));
    assert!(writes_an_executable("use std::os::unix::fs::OpenOptionsExt;"));
    assert!(writes_an_executable("    std::fs::write(&p, \"#!/bin/sh\\nexit 0\\n\").unwrap();"));
    assert!(!writes_an_executable("    // set_permissions(&p, Permissions::from_mode(0o755))"));
    assert!(!writes_an_executable("    std::fs::write(&p, \"exit 0\\n\").unwrap();"));
}

#[test]
fn the_matcher_flags_a_bare_spawn_and_not_the_other_binaries() {
    assert!(uses_the_binary_path("    Command::new(env!(\"CARGO_BIN_EXE_rcsr\"))"));
    assert!(uses_the_binary_path("let bin = env!(\"CARGO_BIN_EXE_rcsr\");"));
    assert!(uses_the_binary_path("std::process::Command::new(env!(\"CARGO_BIN_EXE_rcsr\"))"));
    assert!(uses_the_binary_path("Command::new(env!(\"CARGO_BIN_EXE_rcsr-bench\"))"));
    assert!(!uses_the_binary_path("Command::new(env!(\"CARGO_BIN_EXE_rcsr-gpu-bench\"))"));
    assert!(!uses_the_binary_path("// Command::new(env!(\"CARGO_BIN_EXE_rcsr\"))"));
    assert!(!uses_the_binary_path("rcsr_cmd::rcsr()"));
}

/// The body of `fn child` in the helper source: from its signature to the next top-level `}`.
fn child_body(helper: &str) -> Option<&str> {
    let start = helper.find("fn child(")?;
    let rest = &helper[start..];
    let end = rest.find("\n}\n")?;
    Some(&rest[..end])
}

/// #1262: every spawn goes through `child()`, so a `current_dir` call there gives every child a
/// working directory that holds no stray file named like a relative argument.
#[test]
fn the_helper_child_sets_a_working_directory() {
    let helper = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(HELPER)).unwrap();
    let body = child_body(&helper).unwrap_or_else(|| panic!("{HELPER}: fn child not found"));
    assert!(body.contains(".current_dir("), "{HELPER}: fn child must call .current_dir( (#1262)");
}

#[test]
fn the_child_matcher_finds_the_body_and_its_cwd_call() {
    let with = "fn child(p: &str) -> Command {\n    let mut c = Command::new(p);\n    c.current_dir(d);\n    c\n}\n\nfn other() {}\n";
    let without = "fn child(p: &str) -> Command {\n    Command::new(p)\n}\n\nfn other() { x.current_dir(d); }\n";
    assert!(child_body(with).unwrap().contains(".current_dir("));
    assert!(!child_body(without).unwrap().contains(".current_dir("));
    assert!(child_body("fn other() {}\n").is_none());
}
