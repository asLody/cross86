//! Remote reference runner — executes harness on a remote x86-64 server via SSH.
//!
//! The binary protocol is identical to LocalRunner; SSH transparently forwards
//! stdin/stdout of the remote harness process.
//!
//! `run_batch` uses a pipelined approach: a writer thread sends all requests
//! while the main thread reads responses, eliminating per-request round-trip latency.

use std::collections::BTreeSet;
use std::io::{BufReader, BufWriter, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::process::{Child, Stdio};
use std::thread;

use iced_x86::Code;
use runtime::frontend::GuestMode;

use super::{
    HARNESS_RESPONSE_TIMEOUT, ReferenceRunner, RunError, kill_child_process_tree,
    read_response_with_timeout,
};
use crate::features::X86Features;
use crate::generate;
use crate::probe::{self, ReferenceRuntime};
use crate::state::{TestRequest, TestResponse};

#[derive(Clone, Debug)]
struct ModeProbe {
    features: X86Features,
    runtime: ReferenceRuntime,
    rflags_model: Option<probe::UserRflagsModel>,
    mxcsr_model: Option<probe::UserMxcsrModel>,
    protocol: Option<probe::HarnessProtocol>,
    unsupported_codes: BTreeSet<Code>,
}

/// Reference runner that communicates with a harness on a remote x86-64 host.
pub struct RemoteRunner {
    /// SSH destination, e.g. "user@host".
    ssh_dest: String,
    /// Path to the x86_64 harness on the remote host.
    remote_harness_x64_path: String,
    /// Path to the x86 harness on the remote host.
    remote_harness_x86_path: Option<String>,
    x64_probe: Option<ModeProbe>,
    x86_probe: Option<ModeProbe>,
    child: Option<RemoteHandle>,
    /// Open a dedicated SSH connection instead of sharing the control socket.
    dedicated_connection: bool,
}

struct RemoteHandle {
    guest_mode: GuestMode,
    process: Child,
    stdin: Option<BufWriter<std::process::ChildStdin>>,
    stdout: BufReader<std::process::ChildStdout>,
}

impl RemoteRunner {
    /// Create a new remote runner.
    ///
    /// `ssh_dest`: SSH destination (e.g. "user@host" or "ssh://user@host").
    /// `remote_harness_path`: Path to the harness binary on the remote host.
    pub fn new(ssh_dest: impl Into<String>, remote_harness_path: impl Into<String>) -> Self {
        Self::new_with_modes(ssh_dest, remote_harness_path, None::<String>)
    }

    pub fn new_with_modes(
        ssh_dest: impl Into<String>,
        remote_harness_x64_path: impl Into<String>,
        remote_harness_x86_path: Option<String>,
    ) -> Self {
        let mut dest = ssh_dest.into();
        // Strip ssh:// prefix if present.
        if let Some(stripped) = dest.strip_prefix("ssh://") {
            dest = stripped.to_owned();
        }
        let remote_harness_x64_path = remote_harness_x64_path.into();
        let x64_probe = probe_remote_mode(&dest, &remote_harness_x64_path, GuestMode::X86_64);
        let x86_probe = remote_harness_x86_path
            .as_deref()
            .and_then(|path| probe_remote_mode(&dest, path, GuestMode::X86));
        Self {
            ssh_dest: dest,
            remote_harness_x64_path,
            remote_harness_x86_path,
            x64_probe,
            x86_probe,
            child: None,
            dedicated_connection: false,
        }
    }

    pub fn new_with_modes_for_guest_mode(
        guest_mode: GuestMode,
        ssh_dest: impl Into<String>,
        remote_harness_x64_path: impl Into<String>,
        remote_harness_x86_path: Option<String>,
    ) -> Self {
        let mut dest = ssh_dest.into();
        if let Some(stripped) = dest.strip_prefix("ssh://") {
            dest = stripped.to_owned();
        }
        let remote_harness_x64_path = remote_harness_x64_path.into();
        let x64_probe = match guest_mode {
            GuestMode::X86_64 => {
                probe_remote_mode(&dest, &remote_harness_x64_path, GuestMode::X86_64)
            }
            GuestMode::X86 => None,
        };
        let x86_probe = match guest_mode {
            GuestMode::X86_64 => None,
            GuestMode::X86 => remote_harness_x86_path
                .as_deref()
                .and_then(|path| probe_remote_mode(&dest, path, GuestMode::X86)),
        };
        Self {
            ssh_dest: dest,
            remote_harness_x64_path,
            remote_harness_x86_path,
            x64_probe,
            x86_probe,
            child: None,
            dedicated_connection: false,
        }
    }

    fn harness_path_for_mode(&self, guest_mode: GuestMode) -> Option<&str> {
        match guest_mode {
            GuestMode::X86_64 => Some(self.remote_harness_x64_path.as_str()),
            GuestMode::X86 => self.remote_harness_x86_path.as_deref(),
        }
    }

    fn probe_for_mode(&self, guest_mode: GuestMode) -> Option<&ModeProbe> {
        match guest_mode {
            GuestMode::X86_64 => self.x64_probe.as_ref(),
            GuestMode::X86 => self.x86_probe.as_ref(),
        }
    }

    fn ensure_started(&mut self, guest_mode: GuestMode) -> Result<&mut RemoteHandle, RunError> {
        if let Some(ref handle) = self.child {
            if handle.guest_mode != guest_mode {
                self.reset_child();
            }
        }

        if let Some(ref mut handle) = self.child {
            match handle.process.try_wait() {
                Ok(Some(status)) => {
                    self.child = None;
                    return Err(RunError::ProcessExited(status.code()));
                }
                Ok(None) => {}
                Err(e) => {
                    self.child = None;
                    return Err(RunError::Io(e));
                }
            }
        }

        if self.child.is_none() {
            let Some(path) = self.harness_path_for_mode(guest_mode) else {
                return Err(RunError::UnsupportedGuestMode(guest_mode));
            };
            self.child = Some(self.spawn_remote(guest_mode, path)?);
        }

        match self.child.as_mut() {
            Some(handle) => Ok(handle),
            None => Err(RunError::NotAvailable("child not started".to_owned())),
        }
    }

    /// Use a dedicated SSH connection for the harness session instead of
    /// multiplexing over the shared control socket. Parallel reference
    /// sessions each need their own connection, or they serialize on a single
    /// SSH control master.
    pub fn with_dedicated_connection(mut self, dedicated: bool) -> Self {
        self.dedicated_connection = dedicated;
        self
    }

    fn spawn_remote(
        &self,
        guest_mode: GuestMode,
        remote_harness_path: &str,
    ) -> Result<RemoteHandle, RunError> {
        let mut command = probe::remote_ssh_command();
        #[cfg(unix)]
        command.process_group(0);
        if self.dedicated_connection {
            probe::apply_remote_ssh_options_dedicated(&mut command);
        } else {
            probe::apply_remote_ssh_options(&mut command);
        }
        command
            .arg(&self.ssh_dest)
            .arg(probe::remote_harness_session_command(remote_harness_path))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = command.spawn().map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                RunError::NotAvailable("ssh/sshpass not found in PATH".to_owned())
            } else {
                RunError::Io(e)
            }
        })?;

        let Some(stdin) = child.stdin.take() else {
            return Err(RunError::Io(std::io::Error::other("stdin not piped")));
        };
        let Some(stdout) = child.stdout.take() else {
            return Err(RunError::Io(std::io::Error::other("stdout not piped")));
        };

        Ok(RemoteHandle {
            guest_mode,
            process: child,
            stdin: Some(BufWriter::new(stdin)),
            stdout: BufReader::new(stdout),
        })
    }

    fn reset_child(&mut self) {
        if let Some(mut handle) = self.child.take() {
            kill_child_process_tree(&mut handle.process);
        }
    }
}

impl ReferenceRunner for RemoteRunner {
    fn run(&mut self, request: &TestRequest) -> Result<TestResponse, RunError> {
        if let Err(reason) = request.validate_arch_state() {
            return Err(RunError::NotAvailable(format!(
                "invalid request for {:?}: {reason}",
                request.guest_mode
            )));
        }
        if let Some(mode_probe) = self.probe_for_mode(request.guest_mode) {
            if !mode_probe
                .protocol
                .is_some_and(probe::HarnessProtocol::supports_required_capabilities)
            {
                let observed = mode_probe
                    .protocol
                    .map(|protocol| protocol.to_string())
                    .unwrap_or_else(|| "unavailable".to_owned());
                return Err(RunError::NotAvailable(format!(
                    "reference harness protocol mismatch for {:?}: expected {}, got {}",
                    request.guest_mode,
                    probe::HarnessProtocol::EXPECTED,
                    observed,
                )));
            }
        }
        let handle = self.ensure_started(request.guest_mode)?;
        let stdin = handle
            .stdin
            .as_mut()
            .ok_or_else(|| RunError::Io(std::io::Error::other("stdin taken by batch")))?;
        request.write_to(stdin)?;
        stdin.flush()?;
        let response = match read_response_with_timeout(
            &mut handle.stdout,
            &mut handle.process,
            HARNESS_RESPONSE_TIMEOUT,
        ) {
            Ok(response) => response,
            Err(err) => {
                self.reset_child();
                return Err(err);
            }
        };
        Ok(response)
    }

    fn run_batch_with_progress(
        &mut self,
        requests: &[TestRequest],
        on_request: &mut dyn FnMut(usize, &TestRequest),
    ) -> Vec<Result<TestResponse, RunError>> {
        let mut results = Vec::with_capacity(requests.len());
        let mut start = 0usize;

        while start < requests.len() {
            let guest_mode = requests[start].guest_mode;
            let mut end = start;
            while end < requests.len() && requests[end].guest_mode == guest_mode {
                end += 1;
            }

            if let Err(reason) = requests[start].validate_arch_state() {
                results.push(Err(RunError::NotAvailable(format!(
                    "invalid request for {:?}: {reason}",
                    requests[start].guest_mode
                ))));
                start += 1;
                continue;
            }

            if let Some(mode_probe) = self.probe_for_mode(guest_mode)
                && !mode_probe
                    .protocol
                    .is_some_and(probe::HarnessProtocol::supports_required_capabilities)
            {
                let observed = mode_probe
                    .protocol
                    .map(|protocol| protocol.to_string())
                    .unwrap_or_else(|| "unavailable".to_owned());
                for _ in start..end {
                    results.push(Err(RunError::NotAvailable(format!(
                        "reference harness protocol mismatch for {:?}: expected {}, got {}",
                        guest_mode,
                        probe::HarnessProtocol::EXPECTED,
                        observed,
                    ))));
                }
                start = end;
                continue;
            }

            end = start + 1;
            while end < requests.len()
                && requests[end].guest_mode == guest_mode
                && requests[end].validate_arch_state().is_ok()
            {
                end += 1;
            }
            let batch = &requests[start..end];

            let handle = match self.ensure_started(guest_mode) {
                Ok(handle) => handle,
                Err(err) => {
                    for _ in batch {
                        results.push(Err(RunError::NotAvailable(err.to_string())));
                    }
                    start = end;
                    continue;
                }
            };
            let stdin = match handle.stdin.as_mut() {
                Some(stdin) => stdin,
                None => {
                    for _ in batch {
                        results.push(Err(RunError::Io(std::io::Error::other(
                            "stdin taken by batch",
                        ))));
                    }
                    start = end;
                    continue;
                }
            };
            let stdout = &mut handle.stdout;
            let process = &mut handle.process;

            let result_base = results.len();
            let batch_len = batch.len();
            let mut stream_failed = false;
            let write_result = thread::scope(|scope| {
                let writer = scope.spawn(move || -> Result<(), RunError> {
                    for request in batch {
                        request.write_to(stdin)?;
                    }
                    stdin.flush()?;
                    Ok(())
                });

                for (batch_offset, request) in batch.iter().enumerate() {
                    on_request(start + batch_offset, request);
                    match read_response_with_timeout(stdout, process, HARNESS_RESPONSE_TIMEOUT) {
                        Ok(response) => {
                            results.push(Ok(response));
                        }
                        Err(err) => {
                            results.push(Err(err));
                            stream_failed = true;
                            kill_child_process_tree(process);
                            break;
                        }
                    }
                }

                writer.join().unwrap_or_else(|_| {
                    Err(RunError::NotAvailable(
                        "remote batch writer thread panicked".to_owned(),
                    ))
                })
            });
            let mut write_error = write_result.err();
            if stream_failed || write_error.is_some() {
                self.reset_child();
            }
            if !stream_failed
                && let Some(err) = write_error.take()
                && results.len() - result_base < batch_len
            {
                results.push(Err(err));
            }
            let produced = results.len() - result_base;
            if stream_failed || produced < batch_len {
                if !stream_failed && let Some(err) = write_error.take() {
                    results.push(Err(err));
                }
                if produced == 0 {
                    results.push(Err(RunError::NotAvailable(
                        "remote batch ended without a response".to_owned(),
                    )));
                }
                start += (results.len() - result_base).max(1);
                continue;
            }

            start = end;
        }

        results
    }

    fn supports_guest_mode(&self, guest_mode: GuestMode) -> bool {
        self.harness_path_for_mode(guest_mode).is_some()
    }

    fn is_available(&self, guest_mode: GuestMode) -> bool {
        self.probe_for_mode(guest_mode).is_some_and(|probe| {
            probe.runtime.supports_precise_crosscheck(guest_mode)
                && probe
                    .protocol
                    .is_some_and(probe::HarnessProtocol::supports_required_capabilities)
        })
    }

    fn features(&self, guest_mode: GuestMode) -> X86Features {
        self.probe_for_mode(guest_mode)
            .map(|probe| probe.features)
            .unwrap_or_else(X86Features::empty)
    }

    fn runtime(&self, guest_mode: GuestMode) -> ReferenceRuntime {
        self.probe_for_mode(guest_mode)
            .map(|probe| probe.runtime)
            .unwrap_or(ReferenceRuntime::Unknown)
    }

    fn canonicalize_request(&self, request: &mut TestRequest) {
        if let Some(probe) = self.probe_for_mode(request.guest_mode) {
            if let Some(model) = probe.rflags_model {
                generate::canonicalize_request_rflags(request, model.canonicalize(request.rflags));
            }
            if let Some(model) = probe.mxcsr_model {
                request.mxcsr = model.canonicalize(request.mxcsr);
            }
        }
    }

    fn canonicalize_response(&self, guest_mode: GuestMode, response: &mut TestResponse) {
        if let Some(probe) = self.probe_for_mode(guest_mode) {
            if let Some(model) = probe.mxcsr_model {
                response.mxcsr = model.canonicalize(response.mxcsr);
            }
            if !probe.features.contains(X86Features::AVX) {
                for reg in &mut response.ymm_hi {
                    *reg = [0; runtime::context::VECTOR_REG_SIZE];
                }
            }
        }
    }

    fn unsupported_codes(&self, guest_mode: GuestMode) -> BTreeSet<Code> {
        self.probe_for_mode(guest_mode)
            .map(|probe| probe.unsupported_codes.clone())
            .unwrap_or_default()
    }
}

impl Drop for RemoteRunner {
    fn drop(&mut self) {
        self.reset_child();
    }
}

fn probe_remote_mode(
    ssh_dest: &str,
    remote_harness_path: &str,
    guest_mode: GuestMode,
) -> Option<ModeProbe> {
    let basic = probe::probe_remote_basic(ssh_dest, remote_harness_path);
    let runtime = basic.runtime;
    let features = basic.features;
    let rflags_model = if runtime == ReferenceRuntime::Native {
        Some(probe::native_user_rflags_model())
    } else {
        probe::probe_remote_rflags_model(ssh_dest, remote_harness_path)
    };
    let protocol = basic.protocol;
    let (mxcsr_model, mut unsupported_codes) = if runtime == ReferenceRuntime::Native {
        (
            Some(probe::native_user_mxcsr_model()),
            probe::unsupported_codes_for_runtime(runtime),
        )
    } else {
        (
            probe::probe_remote_mxcsr_model(ssh_dest, remote_harness_path, guest_mode),
            probe::probe_remote_unsupported_codes(
                ssh_dest,
                remote_harness_path,
                guest_mode,
                runtime,
            ),
        )
    };
    unsupported_codes.extend(probe::unsupported_codes_for_reference_features(features));
    if runtime == ReferenceRuntime::Unknown
        && features == X86Features::empty()
        && rflags_model.is_none()
        && mxcsr_model.is_none()
        && protocol.is_none()
        && unsupported_codes.is_empty()
    {
        return None;
    }

    Some(ModeProbe {
        features,
        runtime,
        rflags_model,
        mxcsr_model,
        protocol,
        unsupported_codes,
    })
}
