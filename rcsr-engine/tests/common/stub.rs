//! #1651: the one place a test writes a stub program.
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
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).expect("make the stub executable");
        Stub { dir, script }
    }

    pub fn script(&self) -> &Path {
        &self.script
    }

    /// The command that runs the script as a program.
    pub fn command(&self) -> Command {
        Command::new(&self.script)
    }

    /// Makes the script executable and execs it.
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
