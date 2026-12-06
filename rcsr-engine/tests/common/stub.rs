//! #1651: the one place a test writes a stub program. `exec` of a file fails with ETXTBSY while a
//! process holds a write descriptor on it, and a child that another test thread forks keeps a copy of
//! every descriptor open at that moment until it execs. A stub therefore runs as `/bin/sh <script>`,
//! and `command` never execs the script. `tests/rcsr_command_lint.rs` refuses a mode change or a
//! shebang literal outside this file, except the entries it lists.
#![allow(dead_code)]

use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A shell script in a directory of its own, removed on drop.
pub struct Stub {
    dir: PathBuf,
    script: PathBuf,
}

impl Stub {
    /// Writes `body` as a `#!/bin/sh` script into a directory that is unique inside the process
    /// (counter), across processes (pid) and fresh (a stale directory of a reused pid is removed first).
    pub fn new(tag: &str, body: &str) -> Stub {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("rcsr-stub-{}-{n}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).expect("create the stub directory");
        let script = dir.join("stub.sh");
        std::fs::write(&script, format!("#!/bin/sh\n{body}\n")).expect("write the stub script");
        Stub { dir, script }
    }

    pub fn script(&self) -> &Path {
        &self.script
    }

    /// The command that runs the script: `/bin/sh <script>`. The path is absolute, so a test that
    /// changes `PATH` cannot redirect it.
    pub fn command(&self) -> Command {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg(&self.script);
        cmd
    }

    /// Makes the script executable and execs it. Only `a_stub_runs_while_another_thread_holds_a_forked_child`
    /// in `child_cuda_guard.rs` calls this, to show the failure that `command` avoids.
    pub fn exec_directly(&self) -> io::Result<Output> {
        std::fs::set_permissions(&self.script, std::fs::Permissions::from_mode(0o755)).expect("make the stub executable");
        Command::new(&self.script).output()
    }
}

impl Drop for Stub {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}
