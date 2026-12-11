//! Local reference runner — spawns harness as a child process.
//!
//! Works with Linux reference harnesses, usually via the Orb wrapper on ARM64
//! hosts so x86/x86_64 execution is provided by Orb's configured translator.

use std::collections::BTreeSet;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;

use iced_x86::Code;
use runtime::frontend::GuestMode;

use super::{HARNESS_RESPONSE_TIMEOUT, ReferenceRunner, RunError, read_response_with_timeout};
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

/// Reference runner that communicates with a local harness subprocess.
pub struct LocalRunner {
    harness_x64_path: PathBuf,
    harness_x86_path: Option<PathBuf>,
    x64_probe: Option<ModeProbe>,
    x86_probe: Option<ModeProbe>,
    child: Option<ChildHandle>,
}

struct ChildHandle {
    guest_mode: GuestMode,
    process: Child,
    stdin: BufWriter<std::process::ChildStdin>,
    stdout: BufReader<std::process::ChildStdout>,
}

impl LocalRunner {
    /// Create a new local runner with the given harness binary path.
    pub fn new(harness_path: impl Into<PathBuf>) -> Self {
        Self::new_with_modes(harness_path.into(), None::<PathBuf>)
    }

    pub fn new_with_modes(
        harness_x64_path: impl Into<PathBuf>,
        harness_x86_path: Option<PathBuf>,
    ) -> Self {
        let harness_x64_path = harness_x64_path.into();
        let x64_probe = probe_mode(harness_x64_path.as_path(), GuestMode::X86_64);
        let x86_probe = harness_x86_path
            .as_deref()
            .and_then(|path| probe_mode(path, GuestMode::X86));
        Self {
            harness_x64_path,
            harness_x86_path,
            x64_probe,
            x86_probe,
            child: None,
        }
    }

    /// Detect the default harness paths relative to the crosscheck binary.
    pub fn with_default_paths() -> Self {
        Self::with_default_paths_for_mode(GuestMode::X86_64)
    }

    /// Detect default harness paths, probing only what the current generation mode needs.
    pub fn with_default_paths_for_mode(guest_mode: GuestMode) -> Self {
        let x64_candidates = [
            PathBuf::from("crates/crosscheck/harness/harness-orb-x64"),
            PathBuf::from("crates/crosscheck/harness/harness-x64-linux"),
            PathBuf::from("harness/harness-orb-x64"),
            PathBuf::from("harness/harness-x64-linux"),
            PathBuf::from("crosscheck-harness-orb-x64"),
            PathBuf::from("crosscheck-harness-x64-linux"),
        ];
        let x86_candidates = [
            PathBuf::from("crates/crosscheck/harness/harness-orb-x86"),
            PathBuf::from("crates/crosscheck/harness/harness-x86"),
            PathBuf::from("crates/crosscheck/harness/harness-x86-linux"),
            PathBuf::from("harness/harness-orb-x86"),
            PathBuf::from("harness/harness-x86"),
            PathBuf::from("harness/harness-x86-linux"),
            PathBuf::from("crosscheck-harness-orb-x86"),
            PathBuf::from("crosscheck-harness-x86"),
        ];
        let (harness_x64_path, x64_probe) = select_default_harness(
            &x64_candidates,
            GuestMode::X86_64,
            PathBuf::from("crosscheck-harness"),
        );
        let (harness_x86_path, x86_probe) = if guest_mode == GuestMode::X86 {
            select_optional_harness(&x86_candidates, GuestMode::X86)
        } else {
            (None, None)
        };
        Self {
            harness_x64_path,
            harness_x86_path,
            x64_probe,
            x86_probe,
            child: None,
        }
    }

    fn harness_path_for_mode(&self, guest_mode: GuestMode) -> Option<&Path> {
        match guest_mode {
            GuestMode::X86_64 => Some(self.harness_x64_path.as_path()),
            GuestMode::X86 => self.harness_x86_path.as_deref(),
        }
    }

    fn probe_for_mode(&self, guest_mode: GuestMode) -> Option<&ModeProbe> {
        match guest_mode {
            GuestMode::X86_64 => self.x64_probe.as_ref(),
            GuestMode::X86 => self.x86_probe.as_ref(),
        }
    }

    fn ensure_started(&mut self, guest_mode: GuestMode) -> Result<&mut ChildHandle, RunError> {
        if let Some(ref handle) = self.child {
            if handle.guest_mode != guest_mode {
                self.reset_child();
            }
        }

        if self.child.is_some() {
            if let Some(ref mut handle) = self.child {
                match handle.process.try_wait() {
                    Ok(Some(status)) => {
                        self.child = None;
                        return Err(RunError::ProcessExited(status.code()));
                    }
                    Ok(None) => {} // Still running.
                    Err(e) => {
                        self.child = None;
                        return Err(RunError::Io(e));
                    }
                }
            }
        }

        if self.child.is_none() {
            let Some(path) = self.harness_path_for_mode(guest_mode) else {
                return Err(RunError::UnsupportedGuestMode(guest_mode));
            };
            self.child = Some(spawn_harness(path, guest_mode)?);
        }

        // SAFETY: we just ensured child is Some above.
        match self.child.as_mut() {
            Some(handle) => Ok(handle),
            None => Err(RunError::NotAvailable("child not started".to_owned())),
        }
    }

    fn reset_child(&mut self) {
        if let Some(mut handle) = self.child.take() {
            let _ = handle.process.kill();
            let _ = handle.process.wait();
        }
    }
}

impl ReferenceRunner for LocalRunner {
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
        request.write_to(&mut handle.stdin)?;
        handle.stdin.flush()?;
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

            let stdin = &mut handle.stdin;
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
                            let _ = process.kill();
                            break;
                        }
                    }
                }

                writer.join().unwrap_or_else(|_| {
                    Err(RunError::NotAvailable(
                        "local batch writer thread panicked".to_owned(),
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
                        "local batch ended without a response".to_owned(),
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
        self.harness_path_for_mode(guest_mode)
            .is_some_and(|path| Path::new(path).exists())
    }

    fn is_available(&self, guest_mode: GuestMode) -> bool {
        self.supports_guest_mode(guest_mode)
            && self.probe_for_mode(guest_mode).is_some_and(|probe| {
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

impl Drop for LocalRunner {
    fn drop(&mut self) {
        self.reset_child();
    }
}

fn spawn_harness(path: &Path, guest_mode: GuestMode) -> Result<ChildHandle, RunError> {
    let mut child = Command::new(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                RunError::NotAvailable(format!("harness binary not found at '{}'", path.display()))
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

    Ok(ChildHandle {
        guest_mode,
        process: child,
        stdin: BufWriter::new(stdin),
        stdout: BufReader::new(stdout),
    })
}

fn probe_mode(path: &Path, guest_mode: GuestMode) -> Option<ModeProbe> {
    if !path.exists() {
        return None;
    }

    let runtime = probe::probe_local_runtime(path);
    let features = probe::probe_local(path);
    let rflags_model = if runtime == ReferenceRuntime::Native {
        Some(probe::native_user_rflags_model())
    } else {
        probe::probe_local_rflags_model(path)
    };
    let mxcsr_model = probe::probe_local_mxcsr_model(path, guest_mode);
    let protocol = probe::probe_local_protocol(path);
    let mut unsupported_codes = probe::probe_local_unsupported_codes(path, guest_mode, runtime);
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

fn select_default_harness(
    candidates: &[PathBuf],
    guest_mode: GuestMode,
    fallback: PathBuf,
) -> (PathBuf, Option<ModeProbe>) {
    select_harness_candidate(candidates, guest_mode).unwrap_or((fallback, None))
}

fn select_optional_harness(
    candidates: &[PathBuf],
    guest_mode: GuestMode,
) -> (Option<PathBuf>, Option<ModeProbe>) {
    match select_harness_candidate(candidates, guest_mode) {
        Some((path, probe)) => (Some(path), probe),
        None => (None, None),
    }
}

fn select_harness_candidate(
    candidates: &[PathBuf],
    guest_mode: GuestMode,
) -> Option<(PathBuf, Option<ModeProbe>)> {
    let mut first_existing: Option<(PathBuf, Option<ModeProbe>)> = None;
    let mut first_probed: Option<(PathBuf, Option<ModeProbe>)> = None;
    for path in candidates {
        if !path.exists() {
            continue;
        }
        let probe = probe_mode(path.as_path(), guest_mode);
        if first_existing.is_none() {
            first_existing = Some((path.clone(), probe.clone()));
        }
        if let Some(mode_probe) = probe {
            let supports_precise = mode_probe.runtime.supports_precise_crosscheck(guest_mode);
            let entry = (path.clone(), Some(mode_probe));
            if first_probed.is_none() {
                first_probed = Some(entry.clone());
            }
            if supports_precise {
                return Some(entry);
            }
        }
    }
    first_probed.or(first_existing)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    use std::collections::BTreeSet;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::features::X86Features;
    use crate::state::{GPR_COUNT, TestRequest};

    const FAULT_MAGIC_GS_BASE: u64 = 0xc0de_fa11_dead_beef;

    struct TempHarness {
        dir: PathBuf,
        path: PathBuf,
    }

    impl TempHarness {
        fn new() -> Self {
            let unique = format!(
                "cross86-crosscheck-local-runner-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .expect("system time before unix epoch")
                    .as_nanos()
            );
            let dir = std::env::temp_dir().join(unique);
            fs::create_dir_all(&dir).expect("create temp harness dir");
            let path = dir.join("fake-harness.py");

            let protocol = probe::HarnessProtocol::EXPECTED;
            let req_mem_len_offset = protocol.req_header_size - 5;
            let script = format!(
                r#"#!/usr/bin/env python3
import struct
import sys

REQ_HEADER_SIZE = {req_header_size}
RESP_HEADER_SIZE = {resp_header_size}
STACK_WINDOW_SIZE = {stack_window_size}
GPR_COUNT = {gpr_count}
VECTOR_BYTES = {vector_bytes}
REQ_GPR0_OFFSET = 1
REQ_RFLAGS_OFFSET = {req_rflags_offset}
REQ_MXCSR_OFFSET = {req_mxcsr_offset}
REQ_GS_BASE_OFFSET = {req_gs_base_offset}
REQ_MEM_LEN_OFFSET = {req_mem_len_offset}
FAULT_MAGIC_GS_BASE = {fault_magic:#x}

def read_exact(count: int):
    data = sys.stdin.buffer.read(count)
    if len(data) != count:
        return None
    return data

def write_response(gpr0: int, sticky: int, rflags: int, mxcsr: int, faulted: bool):
    out = bytearray()
    for index in range(GPR_COUNT):
        value = 0
        if index == 0:
            value = gpr0
        elif index == 1:
            value = sticky
        out += struct.pack("<Q", value)
    out += struct.pack("<Q", rflags)
    out += struct.pack("<H", 0)
    out += struct.pack("<H", 0)
    out += struct.pack("<I", mxcsr)
    out += struct.pack("<Q", 0)
    out += struct.pack("<Q", 0)
    out += b"\x00" * (8 * 8)
    out += b"\x00"
    out += b"\x00"
    out += b"\x00" * VECTOR_BYTES
    out += b"\x00" * VECTOR_BYTES
    out += bytes([
        1 if faulted else 0,
        11 if faulted else 0,
        0,
        14 if faulted else 0,
        0,
    ])
    out += struct.pack("<H", 0)
    out += struct.pack("<Q", 0)
    out += struct.pack("<Q", 0)
    out += struct.pack("<Q", 0)
    out += struct.pack("<I", 0)
    out += b"\x00" * STACK_WINDOW_SIZE
    assert len(out) == RESP_HEADER_SIZE + STACK_WINDOW_SIZE
    sys.stdout.buffer.write(out)
    sys.stdout.buffer.flush()

def main():
    while True:
        header = read_exact(REQ_HEADER_SIZE)
        if header is None:
            return
        mem_len = struct.unpack_from("<I", header, REQ_MEM_LEN_OFFSET)[0]
        payload = read_exact(mem_len + STACK_WINDOW_SIZE)
        if payload is None:
            return
        gpr0 = struct.unpack_from("<Q", header, REQ_GPR0_OFFSET)[0]
        rflags = struct.unpack_from("<Q", header, REQ_RFLAGS_OFFSET)[0]
        mxcsr = struct.unpack_from("<I", header, REQ_MXCSR_OFFSET)[0]
        gs_base = struct.unpack_from("<Q", header, REQ_GS_BASE_OFFSET)[0]
        faulted = gs_base == FAULT_MAGIC_GS_BASE
        sticky = 1 if faulted else 0
        write_response(gpr0, sticky, rflags, mxcsr, faulted)

if __name__ == "__main__":
    main()
"#,
                req_header_size = protocol.req_header_size,
                resp_header_size = protocol.resp_header_size,
                stack_window_size = protocol.stack_window_size,
                gpr_count = protocol.gpr_count,
                vector_bytes =
                    runtime::context::VECTOR_REG_COUNT * runtime::context::VECTOR_REG_SIZE,
                req_rflags_offset = 1 + (GPR_COUNT * 8),
                req_mxcsr_offset = 1 + (GPR_COUNT * 8) + 8 + 2 + 2,
                req_gs_base_offset = 1 + (GPR_COUNT * 8) + 8 + 2 + 2 + 4 + 8,
                req_mem_len_offset = req_mem_len_offset,
                fault_magic = FAULT_MAGIC_GS_BASE,
            );
            fs::write(&path, script).expect("write fake harness");
            let mut perms = fs::metadata(&path)
                .expect("fake harness metadata")
                .permissions();
            perms.set_mode(0o755);
            fs::set_permissions(&path, perms).expect("chmod fake harness");

            Self { dir, path }
        }
    }

    impl Drop for TempHarness {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
            let _ = fs::remove_dir(&self.dir);
        }
    }

    fn request_with_gs_base(gs_base: u64) -> TestRequest {
        TestRequest {
            guest_mode: GuestMode::X86_64,
            gs_base,
            ..TestRequest::default()
        }
    }

    #[test]
    fn run_batch_keeps_forkserver_stream_after_faulted_response() {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let harness = TempHarness::new();
                let mut runner = LocalRunner {
                    harness_x64_path: harness.path.clone(),
                    harness_x86_path: None,
                    x64_probe: Some(ModeProbe {
                        features: X86Features::empty(),
                        runtime: ReferenceRuntime::Native,
                        rflags_model: None,
                        mxcsr_model: None,
                        protocol: Some(probe::HarnessProtocol::EXPECTED),
                        unsupported_codes: BTreeSet::new(),
                    }),
                    x86_probe: None,
                    child: None,
                };

                let fault_request = request_with_gs_base(FAULT_MAGIC_GS_BASE);
                let mut clean_request = request_with_gs_base(0);
                clean_request.gpr[0] = 0x1234_5678_9abc_def0;

                let results = runner.run_batch(&[fault_request.clone(), clean_request.clone()]);
                assert_eq!(results.len(), 2, "batch should produce two responses");

                let first = results[0].as_ref().expect("fault response");
                assert!(first.faulted, "first request should fault");

                let second = results[1].as_ref().expect("post-fault response");
                assert!(!second.faulted, "second request should complete");
                assert_eq!(second.gpr[0], clean_request.gpr[0]);
                assert_eq!(
                    second.gpr[1], 0,
                    "forkserver child state must not leak after a faulted batch response"
                );

                let serial_fault = runner.run(&fault_request).expect("serial fault response");
                assert!(serial_fault.faulted);
                let serial_clean = runner.run(&clean_request).expect("serial clean response");
                assert_eq!(
                    serial_clean.gpr[1], 0,
                    "single-request forkserver stream must not leak child state after faults"
                );
            })
            .expect("spawn local runner regression test")
            .join()
            .expect("local runner regression test completed");
    }
}
