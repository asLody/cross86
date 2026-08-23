//! Reference runner trait and implementations.

mod local;
mod remote;

pub use local::LocalRunner;
pub use remote::RemoteRunner;

use std::collections::BTreeSet;
use std::io::Read;
use std::process::Child;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use iced_x86::Code;
use runtime::frontend::GuestMode;

use crate::features::X86Features;
use crate::probe::ReferenceRuntime;
use crate::state::{TestRequest, TestResponse};

/// Error from reference execution.
#[derive(Debug)]
pub enum RunError {
    /// I/O error communicating with harness.
    Io(std::io::Error),
    /// Harness process exited unexpectedly.
    ProcessExited(Option<i32>),
    /// Reference runner not available on this platform.
    NotAvailable(String),
    /// Reference runner does not implement the requested guest mode.
    UnsupportedGuestMode(GuestMode),
    /// Harness stopped responding before a response could be read.
    TimedOut(&'static str),
}

impl core::fmt::Display for RunError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            RunError::Io(e) => write!(f, "I/O error: {e}"),
            RunError::ProcessExited(code) => write!(f, "harness exited: {code:?}"),
            RunError::NotAvailable(msg) => write!(f, "not available: {msg}"),
            RunError::UnsupportedGuestMode(mode) => write!(f, "unsupported guest mode: {mode:?}"),
            RunError::TimedOut(what) => write!(f, "timed out: {what}"),
        }
    }
}

impl From<std::io::Error> for RunError {
    fn from(e: std::io::Error) -> Self {
        RunError::Io(e)
    }
}

/// Trait for executing x86-64 instructions on a reference implementation.
pub trait ReferenceRunner {
    /// Execute a single test case and return the result.
    fn run(&mut self, request: &TestRequest) -> Result<TestResponse, RunError>;

    /// Execute a batch of test cases and report each request before waiting for
    /// its response. This keeps pipelined runners observable when a harness
    /// stalls on one request.
    fn run_batch_with_progress(
        &mut self,
        requests: &[TestRequest],
        on_request: &mut dyn FnMut(usize, &TestRequest),
    ) -> Vec<Result<TestResponse, RunError>> {
        requests
            .iter()
            .enumerate()
            .map(|(index, request)| {
                on_request(index, request);
                self.run(request)
            })
            .collect()
    }

    /// Execute a batch of test cases. Default implementation calls `run` in a loop.
    /// Implementations may override for pipelined I/O.
    fn run_batch(&mut self, requests: &[TestRequest]) -> Vec<Result<TestResponse, RunError>> {
        let mut on_request = |_: usize, _: &TestRequest| {};
        self.run_batch_with_progress(requests, &mut on_request)
    }

    /// Feature set exposed by the reference x86 environment.
    fn features(&self, _guest_mode: GuestMode) -> X86Features {
        X86Features::empty()
    }

    /// Runtime used to execute the reference harness.
    fn runtime(&self, _guest_mode: GuestMode) -> ReferenceRuntime {
        ReferenceRuntime::Unknown
    }

    /// Canonicalize request state to the user-mode RFLAGS model of the reference.
    fn canonicalize_request(&self, _request: &mut TestRequest) {}

    /// Canonicalize retired state to the reference runtime's observable model.
    fn canonicalize_response(&self, _guest_mode: GuestMode, _response: &mut TestResponse) {}

    /// Opcodes known to be unreliable on this reference runtime.
    fn unsupported_codes(&self, _guest_mode: GuestMode) -> BTreeSet<Code> {
        BTreeSet::new()
    }

    /// Check if this runner can execute the requested guest mode.
    fn supports_guest_mode(&self, guest_mode: GuestMode) -> bool {
        guest_mode == GuestMode::X86_64
    }

    /// Check if this runner is available on the current platform.
    fn is_available(&self, guest_mode: GuestMode) -> bool;
}

pub(crate) const HARNESS_RESPONSE_TIMEOUT: Duration = Duration::from_secs(20);

#[cfg(unix)]
pub(crate) fn kill_child_process_tree(process: &mut Child) {
    let pid = process.id() as i32;
    if pid > 0 {
        let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
    }
    let _ = process.kill();
    let _ = process.wait();
}

#[cfg(not(unix))]
pub(crate) fn kill_child_process_tree(process: &mut Child) {
    let _ = process.kill();
    let _ = process.wait();
}

pub(crate) fn read_response_with_timeout<R: Read + Send>(
    reader: &mut R,
    process: &mut Child,
    timeout: Duration,
) -> Result<TestResponse, RunError> {
    thread::scope(|scope| -> Result<TestResponse, RunError> {
        let (tx, rx) = mpsc::sync_channel(1);
        thread::Builder::new()
            .name("crosscheck-ref-read".to_owned())
            .stack_size(16 * 1024 * 1024)
            .spawn_scoped(scope, move || {
                let _ = tx.send(TestResponse::read_from(reader).map_err(RunError::Io));
            })
            .map_err(RunError::Io)?;

        match rx.recv_timeout(timeout) {
            Ok(result) => result,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                kill_child_process_tree(process);
                Err(RunError::TimedOut("reference harness response"))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                kill_child_process_tree(process);
                Err(RunError::NotAvailable(
                    "reference harness response thread disconnected".to_owned(),
                ))
            }
        }
    })
}
