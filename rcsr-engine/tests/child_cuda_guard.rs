//! #1349: the guard that makes a CUDA test executable refuse a child `rcsr` built without CUDA.

use std::io::{ErrorKind, Read, Write};
use std::os::unix::process::CommandExt;
use std::panic::catch_unwind;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

#[path = "common/rcsr.rs"]
mod rcsr_cmd;
#[path = "common/stub.rs"]
mod stub;
use stub::Stub;

#[test]
fn only_a_version_text_with_a_cuda_line_reports_cuda() {
    assert!(!rcsr_cmd::child_reports_cuda("rcsr 0.0.0"));
    assert!(!rcsr_cmd::child_reports_cuda("rcsr 0.0.0\nnot cuda: x"));
    assert!(rcsr_cmd::child_reports_cuda("rcsr 0.0.0\ncuda: toolkit 13.0"));
}

#[test]
fn a_cpu_child_is_refused_with_the_guard_message() {
    let stub = Stub::new("cpu", "echo 'rcsr 0.0.0'");
    let cell = OnceLock::new();
    let probes = AtomicUsize::new(0);
    let err = catch_unwind(|| rcsr_cmd::assert_child_has_cuda_once(&|| stub.command(), "stub cpu", &cell, &probes))
        .expect_err("a CPU child must be refused");
    let msg = err.downcast_ref::<String>().cloned().unwrap_or_default();
    assert!(msg.contains("child rcsr built without cuda"), "message: {msg}");
}

#[test]
fn a_cuda_child_passes_and_is_probed_once() {
    let stub = Stub::new("cuda", "echo 'rcsr 0.0.0'; echo 'cuda: toolkit 13.0'");
    let cell = OnceLock::new();
    let probes = AtomicUsize::new(0);
    for _ in 0..3 {
        rcsr_cmd::assert_child_has_cuda_once(&|| stub.command(), "stub cuda", &cell, &probes);
    }
    assert_eq!(probes.load(Ordering::SeqCst), 1);
}

/// Writes one byte on drop, so the child blocked on the other end ends even when the test panics.
struct Release(std::io::PipeWriter);

impl Drop for Release {
    fn drop(&mut self) {
        let _ = self.0.write_all(&[1]);
    }
}

/// The state in which the stub race fails, built without timing: a second writable descriptor on the
/// script is open when another thread forks a child, and the child waits between fork and exec holding
/// its copy of that descriptor. Exec of the script then fails with ETXTBSY; `/bin/sh <script>` runs it.
#[test]
fn a_stub_runs_while_another_thread_holds_a_forked_child() {
    let stub = Stub::new("forked", "echo hi");
    let writer = std::fs::OpenOptions::new().write(true).open(stub.script()).expect("open the stub for writing");
    let (mut forked_rx, mut forked_tx) = std::io::pipe().expect("create the fork pipe");
    let (mut release_rx, release_tx) = std::io::pipe().expect("create the release pipe");
    let release = Release(release_tx);
    let spawner = std::thread::spawn(move || {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "exit 0"]);
        // SAFETY: the hook runs between fork and exec and only writes and reads pipe ends it owns.
        unsafe {
            cmd.pre_exec(move || {
                forked_tx.write_all(&[1])?;
                release_rx.read_exact(&mut [0u8])
            });
        }
        cmd.status().expect("run the held child")
    });
    forked_rx.read_exact(&mut [0u8]).expect("the held child reports that it forked");
    drop(writer);

    let out = stub.command().output().expect("run the stub while the held child has a copy of the write descriptor");
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "hi\n");
    let busy = stub.exec_directly().expect_err("exec of the script in the same state");
    assert_eq!(busy.kind(), ErrorKind::ExecutableFileBusy, "{busy}");

    drop(release);
    assert!(spawner.join().expect("the spawner thread ends").success());
}
