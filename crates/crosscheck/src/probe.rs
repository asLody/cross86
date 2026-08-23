//! Probe x86 feature support and runtime kind from a reference harness binary.

use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::io::{BufReader, BufWriter, Write};
#[cfg(unix)]
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use iced_x86::Code;
use runtime::context::{RFLAGS_SYSTEM_MASK, RFLAGS_TF, VECTOR_REG_COUNT, VECTOR_REG_SIZE};
use runtime::frontend::GuestMode;

use crate::features::X86Features;
use crate::generate::{TEST_MEM_BASE_X64, TEST_MEM_BASE_X86, TEST_RSP_X64, TEST_RSP_X86};
use crate::state::{
    GPR_COUNT, MAX_CODE_LEN, MAX_MEM_BYTES, MemoryLayout, STACK_WINDOW_SIZE, TestRequest,
    TestResponse,
};

// TF stays outside this probe because the harness uses trap-driven single-stepping
// and deliberately strips guest-visible TF from the retired snapshot.
const PROBED_SYSTEM_RFLAGS_MASK: u64 = RFLAGS_SYSTEM_MASK & !RFLAGS_TF;
const RESERVED_RFLAGS_BIT: u64 = 0x2;
const PROBED_SYSTEM_BITS: [u32; 10] = [9, 12, 13, 14, 16, 17, 18, 19, 20, 21];
const PROBED_STATUS_FLAGS_MASK: u64 =
    (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 11);
const PROBED_MXCSR_BITS: [u32; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
// Remote harness feature/runtime probes can exceed 5s on high-latency VPS
// links even when the harness is healthy, which incorrectly degrades crosscheck
// into cross86-only mode. Keep the command timeout comfortably above the
// observed cold-path SSH + harness startup time while still bounding hangs.
const PROBE_COMMAND_TIMEOUT: Duration = Duration::from_secs(15);
const PROBE_SESSION_TIMEOUT: Duration = Duration::from_secs(20);
const PROBE_POLL_INTERVAL: Duration = Duration::from_millis(10);
pub(crate) const REMOTE_PASSWORD_ENV: &str = "CROSSCHECK_REMOTE_PASSWORD";
pub(crate) const REMOTE_PORT_ENV: &str = "CROSSCHECK_REMOTE_PORT";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReferenceRuntime {
    Unknown,
    Native,
    Rosetta2,
    QemuUser,
}

impl ReferenceRuntime {
    pub fn label(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::Native => "native",
            Self::Rosetta2 => "rosetta2",
            Self::QemuUser => "qemu-user",
        }
    }

    pub fn supports_precise_crosscheck(self, guest_mode: GuestMode) -> bool {
        let _ = guest_mode;
        true
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UserRflagsModel {
    follow_mask: u64,
    forced_ones: u64,
}

impl UserRflagsModel {
    pub fn canonicalize(self, requested: u64) -> u64 {
        let system = (requested & self.follow_mask) | self.forced_ones;
        (requested & !PROBED_SYSTEM_RFLAGS_MASK) | system | RESERVED_RFLAGS_BIT
    }

    pub fn follow_mask(self) -> u64 {
        self.follow_mask
    }

    pub fn forced_ones(self) -> u64 {
        self.forced_ones
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UserMxcsrModel {
    follow_mask: u32,
    forced_ones: u32,
}

impl UserMxcsrModel {
    pub fn canonicalize(self, requested: u32) -> u32 {
        ((requested & self.follow_mask) | self.forced_ones) & 0xffff
    }

    pub fn follow_mask(self) -> u32 {
        self.follow_mask
    }

    pub fn forced_ones(self) -> u32 {
        self.forced_ones
    }
}

pub(crate) fn native_user_mxcsr_model() -> UserMxcsrModel {
    UserMxcsrModel {
        follow_mask: 0xffff,
        forced_ones: 0,
    }
}

pub(crate) fn native_user_rflags_model() -> UserRflagsModel {
    // Linux/x86-64 user-mode POPFQ keeps IF set and lets NT, AC, and ID follow
    // the requested value. The remaining probed system bits are not writable
    // from ring 3. This matches the harness --roundtrip-rflags probe on native
    // x86 and avoids many startup SSH round-trips for remote native runners.
    UserRflagsModel {
        follow_mask: (1 << 14) | (1 << 18) | (1 << 21),
        forced_ones: 1 << 9,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HarnessProtocol {
    pub req_header_size: usize,
    pub resp_header_size: usize,
    pub stack_window_size: usize,
    pub max_mem_bytes: usize,
    pub gpr_count: usize,
    pub max_code_len: usize,
    pub capabilities: usize,
}

impl HarnessProtocol {
    pub const CAP_FORKSERVER: usize = 1 << 0;

    pub const EXPECTED: Self = Self {
        req_header_size: 1
            + GPR_COUNT * 8
            + 8
            + 2
            + 2
            + 4
            + 8
            + 8
            + 8 * 8
            + 1
            + 1
            + 1
            + VECTOR_REG_COUNT * VECTOR_REG_SIZE
            + VECTOR_REG_COUNT * VECTOR_REG_SIZE
            + MAX_CODE_LEN
            + 2
            + MAX_CODE_LEN
            + MAX_CODE_LEN
            + 8
            + 4
            + 1,
        resp_header_size: GPR_COUNT * 8
            + 8
            + 2
            + 2
            + 4
            + 8
            + 8
            + 8 * 8
            + 1
            + 1
            + VECTOR_REG_COUNT * VECTOR_REG_SIZE
            + VECTOR_REG_COUNT * VECTOR_REG_SIZE
            + 1
            + 1
            + 1
            + 1
            + 1
            + 2
            + 8
            + 8
            + 8
            + 4,
        stack_window_size: STACK_WINDOW_SIZE,
        max_mem_bytes: MAX_MEM_BYTES,
        gpr_count: GPR_COUNT,
        max_code_len: MAX_CODE_LEN,
        capabilities: Self::CAP_FORKSERVER,
    };

    pub const fn is_layout_compatible(self) -> bool {
        self.req_header_size == Self::EXPECTED.req_header_size
            && self.resp_header_size == Self::EXPECTED.resp_header_size
            && self.stack_window_size == Self::EXPECTED.stack_window_size
            && self.max_mem_bytes == Self::EXPECTED.max_mem_bytes
            && self.gpr_count == Self::EXPECTED.gpr_count
            && self.max_code_len == Self::EXPECTED.max_code_len
    }

    pub const fn supports_required_capabilities(self) -> bool {
        self.is_layout_compatible() && self.has_forkserver()
    }

    pub const fn has_forkserver(self) -> bool {
        (self.capabilities & Self::CAP_FORKSERVER) != 0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RemoteBasicProbe {
    pub runtime: ReferenceRuntime,
    pub features: X86Features,
    pub protocol: Option<HarnessProtocol>,
}

impl RemoteBasicProbe {
    fn empty() -> Self {
        Self {
            runtime: ReferenceRuntime::Unknown,
            features: X86Features::empty(),
            protocol: None,
        }
    }
}

impl core::fmt::Display for HarnessProtocol {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "req={} resp={} stack={} mem={} gprs={} code={} caps={:#x}",
            self.req_header_size,
            self.resp_header_size,
            self.stack_window_size,
            self.max_mem_bytes,
            self.gpr_count,
            self.max_code_len,
            self.capabilities
        )
    }
}

#[derive(Clone, Copy, Debug)]
struct SmallRotateProbe {
    code: Code,
    bytes: &'static [u8],
    primary_index: usize,
    primary_value: u64,
    secondary: Option<(usize, u64)>,
    rflags: u64,
}

#[derive(Clone, Copy, Debug)]
struct X87ObservableProbe {
    code: Code,
    bytes: &'static [u8],
    input_offset: Option<usize>,
    input_bits: u64,
    output_offset: Option<usize>,
    expected_output_bits: u64,
    expected_ax_low16: Option<u16>,
    fp_control: u16,
}

#[derive(Clone, Copy, Debug)]
struct RegisterObservableProbe {
    code: Code,
    bytes: &'static [u8],
    input_offset: usize,
    input_dword: u32,
    output_index: usize,
    initial_value: u64,
    expected_value: u64,
    rflags: u64,
}

#[derive(Clone, Copy, Debug)]
struct MemObservableProbe {
    code: Code,
    bytes: &'static [u8],
    output_offset: usize,
    output_len: usize,
    expected_qwords: [u64; 4],
    xmm_index: usize,
    xmm_qwords: [u64; 2],
    ymm_hi_qwords: [u64; 2],
}

#[derive(Clone, Copy, Debug)]
enum FaultOnlyProbeKind {
    Plain,
    Enter16Frame,
    X87Depth(usize),
}

#[derive(Clone, Copy, Debug)]
struct FaultOnlyProbe {
    code: Code,
    bytes: &'static [u8],
    kind: FaultOnlyProbeKind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct RemoteSshCommandSpec {
    program: &'static str,
    prefix_args: &'static [&'static str],
    use_batch_mode: bool,
    use_password_env: bool,
}

fn remote_ssh_command_spec_for_password(password: Option<&OsStr>) -> RemoteSshCommandSpec {
    if password.is_some() {
        RemoteSshCommandSpec {
            program: "sshpass",
            prefix_args: &["-e", "ssh"],
            use_batch_mode: false,
            use_password_env: true,
        }
    } else {
        RemoteSshCommandSpec {
            program: "ssh",
            prefix_args: &[],
            use_batch_mode: true,
            use_password_env: false,
        }
    }
}

fn build_remote_ssh_command(password: Option<&OsStr>) -> Command {
    let spec = remote_ssh_command_spec_for_password(password);
    let mut command = Command::new(spec.program);
    command.args(spec.prefix_args);
    command.env("LC_ALL", "C").env("LANG", "C");
    if spec.use_password_env {
        let Some(password) = password else {
            panic!("password env required for sshpass");
        };
        command.env("SSHPASS", password);
    }
    command
}

fn apply_remote_ssh_options_for_password<'a>(
    command: &'a mut Command,
    password: Option<&OsStr>,
    port: Option<&OsStr>,
    control_socket: bool,
) -> &'a mut Command {
    let spec = remote_ssh_command_spec_for_password(password);
    if spec.use_batch_mode {
        command.args(["-o", "BatchMode=yes"]);
    }
    if let Some(port) = port {
        command.arg("-p").arg(port);
    }
    command.args([
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
    ]);
    if control_socket {
        command.args([
            "-o",
            "ControlMaster=auto",
            "-o",
            "ControlPersist=600",
            "-o",
            "ControlPath=/tmp/cross86-crosscheck-%C",
        ]);
    } else {
        // Dedicated connection: opt out of the shared control socket so each
        // reference session gets its own SSH connection and remote harness,
        // letting parallel sessions run concurrently on the remote host.
        command.args(["-o", "ControlMaster=no", "-o", "ControlPath=none"]);
    }
    command
}

pub(crate) fn remote_ssh_command() -> Command {
    let password = std::env::var_os(REMOTE_PASSWORD_ENV);
    let mut command = build_remote_ssh_command(password.as_deref());
    #[cfg(unix)]
    command.process_group(0);
    command
}

pub(crate) fn apply_remote_ssh_options(command: &mut Command) -> &mut Command {
    let password = std::env::var_os(REMOTE_PASSWORD_ENV);
    let port = std::env::var_os(REMOTE_PORT_ENV);
    apply_remote_ssh_options_for_password(command, password.as_deref(), port.as_deref(), true)
}

/// Apply SSH options for a dedicated (non-multiplexed) connection. Used by
/// parallel reference sessions so they don't serialize on one control master.
pub(crate) fn apply_remote_ssh_options_dedicated(command: &mut Command) -> &mut Command {
    let password = std::env::var_os(REMOTE_PASSWORD_ENV);
    let port = std::env::var_os(REMOTE_PORT_ENV);
    apply_remote_ssh_options_for_password(command, password.as_deref(), port.as_deref(), false)
}

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\"'\"'"))
}

pub(crate) fn remote_harness_session_command(remote_harness_path: &str) -> String {
    let harness = shell_quote(remote_harness_path);
    format!(
        "sh -c 'h={harness}; export LC_ALL=C LANG=C; trap \"kill 0\" EXIT HUP INT TERM; exec \"$h\"'",
        harness = harness
    )
}

pub fn probe_local(path: &Path) -> X86Features {
    let Some(output) = command_output_with_timeout(
        Command::new(path)
            .arg("--features")
            .stdout(Stdio::piped())
            .stderr(Stdio::null()),
        PROBE_COMMAND_TIMEOUT,
    ) else {
        return X86Features::empty();
    };

    if !output.status.success() {
        return X86Features::empty();
    }

    X86Features::from_probe_output(&String::from_utf8_lossy(&output.stdout))
        .unwrap_or_else(X86Features::empty)
}

pub fn probe_remote(ssh_dest: &str, remote_harness_path: &str) -> X86Features {
    let mut command = remote_ssh_command();
    let Some(output) = command_output_with_timeout(
        apply_remote_ssh_options(&mut command)
            .arg(ssh_dest)
            .arg(remote_harness_path)
            .arg("--features")
            .stdout(Stdio::piped())
            .stderr(Stdio::null()),
        PROBE_COMMAND_TIMEOUT,
    ) else {
        return X86Features::empty();
    };

    if !output.status.success() {
        return X86Features::empty();
    }

    X86Features::from_probe_output(&String::from_utf8_lossy(&output.stdout))
        .unwrap_or_else(X86Features::empty)
}

pub fn probe_remote_basic(ssh_dest: &str, remote_harness_path: &str) -> RemoteBasicProbe {
    const MARKER: &str = "\n@@cross86-crosscheck-probe@@\n";

    let mut command = remote_ssh_command();
    let remote_command = format!(
        "h={}; \"$h\" --runtime; printf {}; \"$h\" --features; printf {}; \"$h\" --protocol",
        shell_quote(remote_harness_path),
        shell_quote(MARKER),
        shell_quote(MARKER),
    );
    let Some(output) = command_output_with_timeout(
        apply_remote_ssh_options(&mut command)
            .arg(ssh_dest)
            .arg(remote_command)
            .stdout(Stdio::piped())
            .stderr(Stdio::null()),
        PROBE_COMMAND_TIMEOUT,
    ) else {
        return probe_remote_basic_fallback(ssh_dest, remote_harness_path);
    };

    if !output.status.success() {
        return probe_remote_basic_fallback(ssh_dest, remote_harness_path);
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut parts = stdout.split(MARKER);
    let runtime = parts
        .next()
        .map(|part| parse_runtime_output(part.as_bytes()))
        .unwrap_or(ReferenceRuntime::Unknown);
    let features = parts
        .next()
        .and_then(X86Features::from_probe_output)
        .unwrap_or_else(X86Features::empty);
    let protocol = parts
        .next()
        .and_then(|part| parse_protocol_output(part.as_bytes()));

    let probe = RemoteBasicProbe {
        runtime,
        features,
        protocol,
    };
    if probe != RemoteBasicProbe::empty() {
        probe
    } else {
        probe_remote_basic_fallback(ssh_dest, remote_harness_path)
    }
}

fn probe_remote_basic_fallback(ssh_dest: &str, remote_harness_path: &str) -> RemoteBasicProbe {
    let runtime = probe_remote_runtime(ssh_dest, remote_harness_path);
    let features = probe_remote(ssh_dest, remote_harness_path);
    let protocol = probe_remote_protocol(ssh_dest, remote_harness_path);
    let probe = RemoteBasicProbe {
        runtime,
        features,
        protocol,
    };
    if probe == RemoteBasicProbe::empty() {
        RemoteBasicProbe::empty()
    } else {
        probe
    }
}

pub fn probe_local_runtime(path: &Path) -> ReferenceRuntime {
    let Some(output) = command_output_with_timeout(
        Command::new(path)
            .arg("--runtime")
            .stdout(Stdio::piped())
            .stderr(Stdio::null()),
        PROBE_COMMAND_TIMEOUT,
    ) else {
        return ReferenceRuntime::Unknown;
    };

    if !output.status.success() {
        return ReferenceRuntime::Unknown;
    }

    normalize_local_runtime(parse_runtime_output(&output.stdout))
}

pub fn probe_remote_runtime(ssh_dest: &str, remote_harness_path: &str) -> ReferenceRuntime {
    let mut command = remote_ssh_command();
    let Some(output) = command_output_with_timeout(
        apply_remote_ssh_options(&mut command)
            .arg(ssh_dest)
            .arg(remote_harness_path)
            .arg("--runtime")
            .stdout(Stdio::piped())
            .stderr(Stdio::null()),
        PROBE_COMMAND_TIMEOUT,
    ) else {
        return ReferenceRuntime::Unknown;
    };

    if !output.status.success() {
        return ReferenceRuntime::Unknown;
    }

    parse_runtime_output(&output.stdout)
}

pub fn probe_local_protocol(path: &Path) -> Option<HarnessProtocol> {
    let output = command_output_with_timeout(
        Command::new(path)
            .arg("--protocol")
            .stdout(Stdio::piped())
            .stderr(Stdio::null()),
        PROBE_COMMAND_TIMEOUT,
    )?;

    if !output.status.success() {
        return None;
    }

    parse_protocol_output(&output.stdout)
}

pub fn probe_remote_protocol(ssh_dest: &str, remote_harness_path: &str) -> Option<HarnessProtocol> {
    let mut command = remote_ssh_command();
    let output = command_output_with_timeout(
        apply_remote_ssh_options(&mut command)
            .arg(ssh_dest)
            .arg(remote_harness_path)
            .arg("--protocol")
            .stdout(Stdio::piped())
            .stderr(Stdio::null()),
        PROBE_COMMAND_TIMEOUT,
    )?;

    if !output.status.success() {
        return None;
    }

    parse_protocol_output(&output.stdout)
}

pub fn probe_local_rflags_model(path: &Path) -> Option<UserRflagsModel> {
    probe_rflags_model(|requested| probe_local_roundtrip_rflags(path, requested))
}

pub fn probe_remote_rflags_model(
    ssh_dest: &str,
    remote_harness_path: &str,
) -> Option<UserRflagsModel> {
    probe_rflags_model(|requested| {
        probe_remote_roundtrip_rflags(ssh_dest, remote_harness_path, requested)
    })
}

pub fn probe_local_mxcsr_model(path: &Path, guest_mode: GuestMode) -> Option<UserMxcsrModel> {
    let Ok(child) = Command::new(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return None;
    };
    probe_session_mxcsr_model_with_timeout(child, guest_mode)
}

pub fn probe_remote_mxcsr_model(
    ssh_dest: &str,
    remote_harness_path: &str,
    guest_mode: GuestMode,
) -> Option<UserMxcsrModel> {
    let mut command = remote_ssh_command();
    let Ok(child) = apply_remote_ssh_options(&mut command)
        .arg(ssh_dest)
        .arg(remote_harness_session_command(remote_harness_path))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return None;
    };
    probe_session_mxcsr_model_with_timeout(child, guest_mode)
}

pub fn probe_local_unsupported_codes(
    path: &Path,
    guest_mode: GuestMode,
    runtime: ReferenceRuntime,
) -> BTreeSet<Code> {
    let mut codes = unsupported_codes_for_runtime(runtime);
    codes.extend(probe_local_semantic_unsupported_codes(path, guest_mode));
    expand_unsupported_code_aliases(&mut codes);
    codes
}

pub fn probe_remote_unsupported_codes(
    ssh_dest: &str,
    remote_harness_path: &str,
    guest_mode: GuestMode,
    runtime: ReferenceRuntime,
) -> BTreeSet<Code> {
    let mut codes = unsupported_codes_for_runtime(runtime);
    codes.extend(probe_remote_semantic_unsupported_codes(
        ssh_dest,
        remote_harness_path,
        guest_mode,
    ));
    expand_unsupported_code_aliases(&mut codes);
    codes
}

pub fn unsupported_codes_for_runtime(runtime: ReferenceRuntime) -> BTreeSet<Code> {
    let mut codes = BTreeSet::new();

    // The current crosscheck harness doesn't model CET shadow-stack enablement or
    // SSP state. These instructions are exercised in real translated programs
    // for compatibility, but a raw single-step reference process can't provide
    // a stable architectural baseline for them yet.
    codes.extend([
        Code::Rdsspd_r32,
        Code::Rdsspq_r64,
        Code::Rstorssp_m64,
        Code::Saveprevssp,
        Code::Incsspd_r32,
        Code::Incsspq_r64,
        Code::Setssbsy,
        Code::Clrssbsy_m64,
        Code::Wrssd_m32_r32,
        Code::Wrssq_m64_r64,
        Code::Wrussd_m32_r32,
        Code::Wrussq_m64_r64,
        Code::Xabort_imm8,
        Code::Xbegin_rel16,
        Code::Xbegin_rel32,
        Code::Xend,
        Code::Xtest,
    ]);

    if runtime == ReferenceRuntime::Rosetta2 {
        // Rosetta 2 misexecutes non-REX.W 63 /r forms. o16 MOVSXD fails to
        // preserve the upper 48 bits, while the nominal r32 form sign-extends
        // the architectural destination to 64 bits instead of zero-extending it.
        codes.insert(Code::Movsxd_r16_rm16);
        codes.insert(Code::Movsxd_r32_rm32);

        // Under the crosscheck single-step harness, Rosetta also falls over on
        // 16-bit frame setup/teardown with an internal EmulateForward error and
        // reports SIGILL at the guest RIP before the instruction retires.
        codes.insert(Code::Enterw_imm16_imm8);
        codes.insert(Code::Leavew);

        // Privileged/system paths that should raise #GP in user mode instead
        // report a front-end SIGILL under the translated single-step harness.
        codes.insert(Code::Clts);
        codes.insert(Code::Sysenter);
        codes.insert(Code::Ltr_rm16);
        codes.insert(Code::Ltr_r32m16);
        codes.insert(Code::Ltr_r64m16);

        // Rosetta 2 also SIGILLs some reserved multi-byte NOP encodings that
        // decode as architectural no-ops elsewhere.
        codes.insert(Code::Reservednop_rm16_r16_0F1D);
        codes.insert(Code::Reservednop_rm32_r32_0F1D);
        codes.insert(Code::Reservednop_rm64_r64_0F1D);
    }
    expand_unsupported_code_aliases(&mut codes);
    codes
}

pub fn unsupported_codes_for_reference_features(features: X86Features) -> BTreeSet<Code> {
    let mut codes = BTreeSet::new();

    if !features.contains(X86Features::SSE4A) {
        codes.extend([
            Code::Extrq_xmm_imm8_imm8,
            Code::Extrq_xmm_xmm,
            Code::Insertq_xmm_xmm_imm8_imm8,
            Code::Insertq_xmm_xmm,
            Code::Movntss_m32_xmm,
            Code::Movntsd_m64_xmm,
        ]);
    }
    if !features.contains(X86Features::THREE_DNOW) {
        codes.insert(Code::Femms);
    }

    codes
}

fn expand_unsupported_code_aliases(codes: &mut BTreeSet<Code>) {
    for (nowait, waited) in [
        (Code::Fneni, Code::Feni),
        (Code::Fndisi, Code::Fdisi),
        (Code::Fnsetpm, Code::Fsetpm),
    ] {
        if codes.contains(&nowait) || codes.contains(&waited) {
            codes.insert(nowait);
            codes.insert(waited);
        }
    }
}

fn probe_rflags_model(mut roundtrip: impl FnMut(u64) -> Option<u64>) -> Option<UserRflagsModel> {
    let base = roundtrip(RESERVED_RFLAGS_BIT)?;
    let mut follow_mask = 0u64;
    let mut forced_ones = base & PROBED_SYSTEM_RFLAGS_MASK;

    for bit in PROBED_SYSTEM_BITS {
        let mask = 1u64 << bit;
        let bit_set = (roundtrip(RESERVED_RFLAGS_BIT | mask)? & mask) != 0;
        let bit_clear = (base & mask) != 0;
        if bit_set != bit_clear {
            follow_mask |= mask;
            forced_ones &= !mask;
        }
    }

    Some(UserRflagsModel {
        follow_mask,
        forced_ones,
    })
}

fn probe_mxcsr_model(mut roundtrip: impl FnMut(u32) -> Option<u32>) -> Option<UserMxcsrModel> {
    let base = roundtrip(0)?;
    let mut follow_mask = 0u32;
    let mut forced_ones = base & 0xffff;

    for bit in PROBED_MXCSR_BITS {
        let mask = 1u32 << bit;
        let bit_set = (roundtrip(mask)? & mask) != 0;
        let bit_clear = (base & mask) != 0;
        if bit_set != bit_clear {
            follow_mask |= mask;
            forced_ones &= !mask;
        }
    }

    Some(UserMxcsrModel {
        follow_mask,
        forced_ones,
    })
}

fn probe_local_roundtrip_rflags(path: &Path, requested: u64) -> Option<u64> {
    let output = command_output_with_timeout(
        Command::new(path)
            .arg("--roundtrip-rflags")
            .arg(format!("{requested:#x}"))
            .stdout(Stdio::piped())
            .stderr(Stdio::null()),
        PROBE_COMMAND_TIMEOUT,
    )?;

    if !output.status.success() {
        return None;
    }

    parse_hex_u64(&output.stdout)
}

fn probe_remote_roundtrip_rflags(
    ssh_dest: &str,
    remote_harness_path: &str,
    requested: u64,
) -> Option<u64> {
    let mut command = remote_ssh_command();
    let output = command_output_with_timeout(
        apply_remote_ssh_options(&mut command)
            .arg(ssh_dest)
            .arg(remote_harness_path)
            .arg("--roundtrip-rflags")
            .arg(format!("{requested:#x}"))
            .stdout(Stdio::piped())
            .stderr(Stdio::null()),
        PROBE_COMMAND_TIMEOUT,
    )?;

    if !output.status.success() {
        return None;
    }

    parse_hex_u64(&output.stdout)
}

fn probe_local_semantic_unsupported_codes(path: &Path, guest_mode: GuestMode) -> BTreeSet<Code> {
    let Ok(child) = Command::new(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return BTreeSet::new();
    };
    probe_semantic_unsupported_codes_with_timeout(child, guest_mode)
}

fn probe_remote_semantic_unsupported_codes(
    ssh_dest: &str,
    remote_harness_path: &str,
    guest_mode: GuestMode,
) -> BTreeSet<Code> {
    let mut command = remote_ssh_command();
    let Ok(child) = apply_remote_ssh_options(&mut command)
        .arg(ssh_dest)
        .arg(remote_harness_session_command(remote_harness_path))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return BTreeSet::new();
    };
    probe_semantic_unsupported_codes_with_timeout(child, guest_mode)
}

fn command_output_with_timeout(command: &mut Command, timeout: Duration) -> Option<Output> {
    let mut child = command.spawn().ok()?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return child.wait_with_output().ok(),
            Ok(None) if Instant::now() < deadline => thread::sleep(PROBE_POLL_INTERVAL),
            Ok(None) | Err(_) => {
                let pid = child.id() as i32;
                if pid > 0 {
                    let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
                }
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

fn probe_semantic_unsupported_codes_with_timeout(
    child: Child,
    guest_mode: GuestMode,
) -> BTreeSet<Code> {
    let child = Arc::new(Mutex::new(child));
    let (stdin, stdout) = {
        let Ok(mut locked) = child.lock() else {
            return BTreeSet::new();
        };
        let Some(stdin) = locked.stdin.take() else {
            let pid = locked.id() as i32;
            if pid > 0 {
                let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
            }
            let _ = locked.kill();
            let _ = locked.wait();
            return BTreeSet::new();
        };
        let Some(stdout) = locked.stdout.take() else {
            let pid = locked.id() as i32;
            if pid > 0 {
                let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
            }
            let _ = locked.kill();
            let _ = locked.wait();
            return BTreeSet::new();
        };
        (stdin, stdout)
    };

    let (tx, rx) = mpsc::sync_channel(1);
    let child_for_thread = Arc::clone(&child);
    let worker = thread::spawn(move || {
        let mut stdin = BufWriter::new(stdin);
        let mut stdout = BufReader::new(stdout);
        let codes = probe_semantic_unsupported_codes(
            |request| {
                if let Err(reason) = request.validate_arch_state() {
                    eprintln!("crosscheck probe produced invalid request: {reason}");
                    return None;
                }
                request.write_to(&mut stdin).ok()?;
                stdin.flush().ok()?;
                TestResponse::read_from(&mut stdout).ok()
            },
            guest_mode,
        );
        let _ = tx.send(codes);
        if let Ok(mut child) = child_for_thread.lock() {
            let pid = child.id() as i32;
            if pid > 0 {
                let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    });

    match rx.recv_timeout(PROBE_SESSION_TIMEOUT) {
        Ok(codes) => {
            let _ = worker.join();
            codes
        }
        Err(_) => {
            if let Ok(mut child) = child.lock() {
                let pid = child.id() as i32;
                if pid > 0 {
                    let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
                }
                let _ = child.kill();
                let _ = child.wait();
            }
            // The worker may still be blocked inside a pipe read while the SSH
            // transport unwinds. Dropping the handle keeps probe timeouts from
            // turning into process-wide hangs during remote initialization.
            drop(worker);
            BTreeSet::new()
        }
    }
}

fn probe_session_mxcsr_model_with_timeout(
    child: Child,
    guest_mode: GuestMode,
) -> Option<UserMxcsrModel> {
    let child = Arc::new(Mutex::new(child));
    let (stdin, stdout) = {
        let Ok(mut locked) = child.lock() else {
            return None;
        };
        let Some(stdin) = locked.stdin.take() else {
            let pid = locked.id() as i32;
            if pid > 0 {
                let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
            }
            let _ = locked.kill();
            let _ = locked.wait();
            return None;
        };
        let Some(stdout) = locked.stdout.take() else {
            let pid = locked.id() as i32;
            if pid > 0 {
                let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
            }
            let _ = locked.kill();
            let _ = locked.wait();
            return None;
        };
        (stdin, stdout)
    };

    let (tx, rx) = mpsc::sync_channel(1);
    let child_for_thread = Arc::clone(&child);
    let worker = thread::spawn(move || {
        let mut stdin = BufWriter::new(stdin);
        let mut stdout = BufReader::new(stdout);
        let model = probe_mxcsr_model(|requested| {
            let request = build_mxcsr_probe_request(guest_mode, requested);
            if request.validate_arch_state().is_err() {
                return None;
            }
            request.write_to(&mut stdin).ok()?;
            stdin.flush().ok()?;
            TestResponse::read_from(&mut stdout)
                .ok()
                .map(|response| response.mxcsr)
        });
        let _ = tx.send(model);
        if let Ok(mut child) = child_for_thread.lock() {
            let pid = child.id() as i32;
            if pid > 0 {
                let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    });

    match rx.recv_timeout(PROBE_SESSION_TIMEOUT) {
        Ok(model) => {
            let _ = worker.join();
            model
        }
        Err(_) => {
            if let Ok(mut child) = child.lock() {
                let pid = child.id() as i32;
                if pid > 0 {
                    let _ = unsafe { libc::kill(-pid, libc::SIGKILL) };
                }
                let _ = child.kill();
                let _ = child.wait();
            }
            // See semantic probe timeout path above: remote SSH teardown can
            // leave the worker blocked in a pipe read for a while, so do not
            // synchronously join on timeout.
            drop(worker);
            None
        }
    }
}

fn probe_semantic_unsupported_codes(
    mut run: impl FnMut(&TestRequest) -> Option<TestResponse>,
    guest_mode: GuestMode,
) -> BTreeSet<Code> {
    let mut codes = BTreeSet::new();
    for probe in smaller_rotate_zero_count_probes() {
        if matches!(
            probe_small_rotate_zero_count_case(&mut run, guest_mode, probe),
            Some(false)
        ) {
            codes.insert(probe.code);
        }
    }
    for probe in x87_observable_probes() {
        if matches!(
            probe_x87_observable_case(&mut run, guest_mode, probe),
            Some(false)
        ) {
            codes.insert(probe.code);
        }
    }
    for probe in register_observable_probes() {
        if matches!(
            probe_register_observable_case(&mut run, guest_mode, probe),
            Some(false)
        ) {
            codes.insert(probe.code);
        }
    }
    for probe in mem_observable_probes() {
        if matches!(
            probe_mem_observable_case(&mut run, guest_mode, probe),
            Some(false)
        ) {
            codes.insert(probe.code);
        }
    }
    for probe in fault_only_probes() {
        if matches!(
            probe_fault_only_case(&mut run, guest_mode, probe),
            Some(false)
        ) {
            codes.insert(probe.code);
        }
    }
    codes
}

fn smaller_rotate_zero_count_probes() -> [SmallRotateProbe; 8] {
    [
        SmallRotateProbe {
            code: Code::Rcl_rm8_imm8,
            bytes: b"\xC0\xD2\x12",
            primary_index: 2,
            primary_value: 0x0000_0000_db5c_6dd1,
            secondary: None,
            rflags: 0x243,
        },
        SmallRotateProbe {
            code: Code::Rcl_rm8_CL,
            bytes: b"\xD2\xD3",
            primary_index: 3,
            primary_value: 0x0000_0000_48bc_71ec,
            secondary: Some((1, 0x12)),
            rflags: 0x243,
        },
        SmallRotateProbe {
            code: Code::Rcl_rm16_imm8,
            bytes: b"\x66\xC1\xD2\xD1",
            primary_index: 2,
            primary_value: 0x0000_0000_db5c_6dd1,
            secondary: None,
            rflags: 0x0a43,
        },
        SmallRotateProbe {
            code: Code::Rcl_rm16_CL,
            bytes: b"\x66\xD3\xD2",
            primary_index: 2,
            primary_value: 0x0000_0000_db5c_6dd1,
            secondary: Some((1, 0x11)),
            rflags: 0x0a43,
        },
        SmallRotateProbe {
            code: Code::Rcr_rm8_imm8,
            bytes: b"\xC0\xD9\x72",
            primary_index: 1,
            primary_value: 0x0000_0000_5ffc_7484,
            secondary: None,
            rflags: 0x02d7,
        },
        SmallRotateProbe {
            code: Code::Rcr_rm8_CL,
            bytes: b"\xD2\xDB",
            primary_index: 3,
            primary_value: 0x0000_0000_48bc_71ec,
            secondary: Some((1, 0x12)),
            rflags: 0x02d7,
        },
        SmallRotateProbe {
            code: Code::Rcr_rm16_imm8,
            bytes: b"\x66\xC1\xDA\xD1",
            primary_index: 2,
            primary_value: 0x0000_0000_db5c_6dd1,
            secondary: None,
            rflags: 0x02d7,
        },
        SmallRotateProbe {
            code: Code::Rcr_rm16_CL,
            bytes: b"\x66\xD3\xDA",
            primary_index: 2,
            primary_value: 0x0000_0000_db5c_6dd1,
            secondary: Some((1, 0x11)),
            rflags: 0x02d7,
        },
    ]
}

fn x87_observable_probes() -> [X87ObservableProbe; 4] {
    [
        X87ObservableProbe {
            code: Code::Fstp_m64fp,
            bytes: b"\xDD\x47\x20\xDD\x5F\x40",
            input_offset: Some(0xA0),
            input_bits: 42.0f64.to_bits(),
            output_offset: Some(0xC0),
            expected_output_bits: 42.0f64.to_bits(),
            expected_ax_low16: None,
            fp_control: 0x037F,
        },
        X87ObservableProbe {
            code: Code::Fistp_m32int,
            bytes: b"\xDD\x47\x20\xDB\x5F\x40",
            input_offset: Some(0xA0),
            input_bits: 2.5f64.to_bits(),
            output_offset: Some(0xC0),
            expected_output_bits: 2u32 as u64,
            expected_ax_low16: None,
            fp_control: 0x037F,
        },
        X87ObservableProbe {
            code: Code::Fisttp_m32int,
            bytes: b"\xDD\x47\x20\xDB\x4F\x40",
            input_offset: Some(0xA0),
            input_bits: 1.75f64.to_bits(),
            output_offset: Some(0xC0),
            expected_output_bits: 1u32 as u64,
            expected_ax_low16: None,
            fp_control: 0x0B7F,
        },
        X87ObservableProbe {
            code: Code::Ftst,
            bytes: b"\xD9\xE8\xD9\xE4\xDF\xE0",
            input_offset: None,
            input_bits: 0,
            output_offset: None,
            expected_output_bits: 0,
            expected_ax_low16: Some(0x3800),
            fp_control: 0x037F,
        },
    ]
}

fn register_observable_probes() -> [RegisterObservableProbe; 2] {
    [
        RegisterObservableProbe {
            code: Code::Movsxd_r16_rm16,
            bytes: b"\x66\x44\x63\x17",
            input_offset: 0x80,
            input_dword: 0x309B_7459,
            output_index: 10,
            initial_value: 0x1122_3344_5566_7788,
            expected_value: 0x1122_3344_5566_7459,
            rflags: 0x02d3,
        },
        RegisterObservableProbe {
            code: Code::Movsxd_r32_rm32,
            bytes: b"\x44\x63\x17",
            input_offset: 0x80,
            input_dword: 0xF09B_7459,
            output_index: 10,
            initial_value: 0x1122_3344_5566_7788,
            expected_value: 0x0000_0000_F09B_7459,
            rflags: 0x02d3,
        },
    ]
}

fn mem_observable_probes() -> [MemObservableProbe; 4] {
    [
        MemObservableProbe {
            code: Code::Movntss_m32_xmm,
            bytes: b"\xF3\x0F\x2B\x4F\x20",
            output_offset: 0xA0,
            output_len: 4,
            expected_qwords: [0x1234_5678, 0, 0, 0],
            xmm_index: 1,
            xmm_qwords: [0x9ABC_DEF0_1234_5678, 0x1122_3344_5566_7788],
            ymm_hi_qwords: [0, 0],
        },
        MemObservableProbe {
            code: Code::VEX_Vmovntpd_m256_ymm,
            bytes: b"\xC5\xFD\x2B\x4F\x20",
            output_offset: 0xA0,
            output_len: 32,
            expected_qwords: [
                0x1111_2222_3333_4444,
                0x5555_6666_7777_8888,
                0x9999_AAAA_BBBB_CCCC,
                0xDDDD_EEEE_FFFF_0001,
            ],
            xmm_index: 1,
            xmm_qwords: [0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
            ymm_hi_qwords: [0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_0001],
        },
        MemObservableProbe {
            code: Code::Movntsd_m64_xmm,
            bytes: b"\xF2\x0F\x2B\x4F\x20",
            output_offset: 0xA0,
            output_len: 8,
            expected_qwords: [0x9ABC_DEF0_1234_5678, 0, 0, 0],
            xmm_index: 1,
            xmm_qwords: [0x9ABC_DEF0_1234_5678, 0x1122_3344_5566_7788],
            ymm_hi_qwords: [0, 0],
        },
        MemObservableProbe {
            code: Code::VEX_Vmovntps_m256_ymm,
            bytes: b"\xC5\xFC\x2B\x4F\x20",
            output_offset: 0xA0,
            output_len: 32,
            expected_qwords: [
                0x1111_2222_3333_4444,
                0x5555_6666_7777_8888,
                0x9999_AAAA_BBBB_CCCC,
                0xDDDD_EEEE_FFFF_0001,
            ],
            xmm_index: 1,
            xmm_qwords: [0x1111_2222_3333_4444, 0x5555_6666_7777_8888],
            ymm_hi_qwords: [0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_0001],
        },
    ]
}

fn fault_only_probes() -> [FaultOnlyProbe; 34] {
    [
        FaultOnlyProbe {
            code: Code::Fsetpm,
            bytes: b"\xDB\xE4",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Femms,
            bytes: b"\x0F\x0E",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Fstpnce_sti,
            bytes: b"\xD9\xD9",
            kind: FaultOnlyProbeKind::X87Depth(3),
        },
        FaultOnlyProbe {
            code: Code::Fcom_st0_sti_DCD0,
            bytes: b"\xDC\xD3",
            kind: FaultOnlyProbeKind::X87Depth(4),
        },
        FaultOnlyProbe {
            code: Code::Fcomp_st0_sti_DCD8,
            bytes: b"\xDC\xDA",
            kind: FaultOnlyProbeKind::X87Depth(4),
        },
        FaultOnlyProbe {
            code: Code::Fxch_st0_sti_DFC8,
            bytes: b"\xDF\xCB",
            kind: FaultOnlyProbeKind::X87Depth(4),
        },
        FaultOnlyProbe {
            code: Code::Fstp_sti_DFD8,
            bytes: b"\xDF\xDA",
            kind: FaultOnlyProbeKind::X87Depth(4),
        },
        FaultOnlyProbe {
            code: Code::Ffreep_sti,
            bytes: b"\xDF\xC2",
            kind: FaultOnlyProbeKind::X87Depth(3),
        },
        FaultOnlyProbe {
            code: Code::Fcomp_st0_sti_DED0,
            bytes: b"\xDE\xD2",
            kind: FaultOnlyProbeKind::X87Depth(3),
        },
        FaultOnlyProbe {
            code: Code::Fxch_st0_sti_DDC8,
            bytes: b"\xDD\xCB",
            kind: FaultOnlyProbeKind::X87Depth(4),
        },
        FaultOnlyProbe {
            code: Code::Fstp_sti_DFD0,
            bytes: b"\xDF\xD2",
            kind: FaultOnlyProbeKind::X87Depth(3),
        },
        FaultOnlyProbe {
            code: Code::Enterw_imm16_imm8,
            bytes: b"\x66\xC8\x03\x00\x02",
            kind: FaultOnlyProbeKind::Enter16Frame,
        },
        FaultOnlyProbe {
            code: Code::Leavew,
            bytes: b"\x66\xC9",
            kind: FaultOnlyProbeKind::Enter16Frame,
        },
        FaultOnlyProbe {
            code: Code::Mov_r64_cr,
            bytes: b"\x0F\x20\xC3",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Mov_cr_r64,
            bytes: b"\x0F\x22\xC3",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Mov_r64_dr,
            bytes: b"\x0F\x21\xC3",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Mov_dr_r64,
            bytes: b"\x0F\x23\xC3",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Sysenter,
            bytes: b"\x0F\x34",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Ltr_r32m16,
            bytes: b"\x0F\x00\xDB",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm16_r16_0F18,
            bytes: b"\x66\x0F\x18\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm32_r32_0F18,
            bytes: b"\x0F\x18\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm64_r64_0F18,
            bytes: b"\x48\x0F\x18\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm16_r16_0F19,
            bytes: b"\x66\x0F\x19\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm32_r32_0F19,
            bytes: b"\x0F\x19\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm64_r64_0F19,
            bytes: b"\x48\x0F\x19\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm16_r16_0F1E,
            bytes: b"\x66\x0F\x1E\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm32_r32_0F1E,
            bytes: b"\x0F\x1E\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm64_r64_0F1E,
            bytes: b"\x48\x0F\x1E\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm16_r16_0F1C,
            bytes: b"\x66\x0F\x1C\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm32_r32_0F1C,
            bytes: b"\x0F\x1C\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm64_r64_0F1C,
            bytes: b"\x48\x0F\x1C\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm16_r16_0F1D,
            bytes: b"\x66\x0F\x1D\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm32_r32_0F1D,
            bytes: b"\x0F\x1D\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
        FaultOnlyProbe {
            code: Code::Reservednop_rm64_r64_0F1D,
            bytes: b"\x48\x0F\x1D\xC0",
            kind: FaultOnlyProbeKind::Plain,
        },
    ]
}

fn probe_small_rotate_zero_count_case(
    run: &mut impl FnMut(&TestRequest) -> Option<TestResponse>,
    guest_mode: GuestMode,
    probe: SmallRotateProbe,
) -> Option<bool> {
    let request = build_probe_request(guest_mode, probe);
    let response = run(&request)?;
    if response.faulted {
        return Some(false);
    }

    if mask_guest_value(guest_mode, response.gpr[probe.primary_index])
        != mask_guest_value(guest_mode, probe.primary_value)
    {
        return Some(false);
    }
    if let Some((index, value)) = probe.secondary {
        if mask_guest_value(guest_mode, response.gpr[index]) != mask_guest_value(guest_mode, value)
        {
            return Some(false);
        }
    }
    if ((response.rflags ^ request.rflags) & PROBED_STATUS_FLAGS_MASK) != 0 {
        return Some(false);
    }

    Some(true)
}

fn probe_x87_observable_case(
    run: &mut impl FnMut(&TestRequest) -> Option<TestResponse>,
    guest_mode: GuestMode,
    probe: X87ObservableProbe,
) -> Option<bool> {
    let request = build_x87_probe_request(guest_mode, probe);
    let response = run(&request)?;
    if response.faulted {
        return Some(false);
    }

    if let Some(expected_ax_low16) = probe.expected_ax_low16 {
        if (response.gpr[0] & 0xFFFF) != u64::from(expected_ax_low16) {
            return Some(false);
        }
    }

    if let Some(output_offset) = probe.output_offset {
        let ok = match probe.code {
            Code::Fistp_m32int | Code::Fisttp_m32int => {
                let got = u32::from_le_bytes(
                    response.mem_out[output_offset..output_offset + 4]
                        .try_into()
                        .ok()?,
                );
                u64::from(got) == probe.expected_output_bits
            }
            _ => {
                let got = u64::from_le_bytes(
                    response.mem_out[output_offset..output_offset + 8]
                        .try_into()
                        .ok()?,
                );
                got == probe.expected_output_bits
            }
        };
        if !ok {
            return Some(false);
        }
    }

    Some(true)
}

fn probe_register_observable_case(
    run: &mut impl FnMut(&TestRequest) -> Option<TestResponse>,
    guest_mode: GuestMode,
    probe: RegisterObservableProbe,
) -> Option<bool> {
    if guest_mode != GuestMode::X86_64 {
        return Some(true);
    }

    let request = build_register_observable_probe_request(guest_mode, probe);
    let response = run(&request)?;
    if response.faulted {
        return Some(false);
    }
    if response.gpr[probe.output_index] != probe.expected_value {
        return Some(false);
    }
    if ((response.rflags ^ request.rflags) & PROBED_STATUS_FLAGS_MASK) != 0 {
        return Some(false);
    }
    Some(true)
}

fn probe_mem_observable_case(
    run: &mut impl FnMut(&TestRequest) -> Option<TestResponse>,
    guest_mode: GuestMode,
    probe: MemObservableProbe,
) -> Option<bool> {
    let request = build_mem_observable_probe_request(guest_mode, probe);
    let response = run(&request)?;
    if response.faulted {
        return Some(false);
    }

    let ok = match probe.output_len {
        4 => {
            let got = u32::from_le_bytes(
                response.mem_out[probe.output_offset..probe.output_offset + 4]
                    .try_into()
                    .ok()?,
            );
            u64::from(got) == probe.expected_qwords[0]
        }
        8 => {
            let got = u64::from_le_bytes(
                response.mem_out[probe.output_offset..probe.output_offset + 8]
                    .try_into()
                    .ok()?,
            );
            got == probe.expected_qwords[0]
        }
        16 => {
            let got0 = u64::from_le_bytes(
                response.mem_out[probe.output_offset..probe.output_offset + 8]
                    .try_into()
                    .ok()?,
            );
            let got1 = u64::from_le_bytes(
                response.mem_out[probe.output_offset + 8..probe.output_offset + 16]
                    .try_into()
                    .ok()?,
            );
            got0 == probe.expected_qwords[0] && got1 == probe.expected_qwords[1]
        }
        32 => {
            let got0 = u64::from_le_bytes(
                response.mem_out[probe.output_offset..probe.output_offset + 8]
                    .try_into()
                    .ok()?,
            );
            let got1 = u64::from_le_bytes(
                response.mem_out[probe.output_offset + 8..probe.output_offset + 16]
                    .try_into()
                    .ok()?,
            );
            let got2 = u64::from_le_bytes(
                response.mem_out[probe.output_offset + 16..probe.output_offset + 24]
                    .try_into()
                    .ok()?,
            );
            let got3 = u64::from_le_bytes(
                response.mem_out[probe.output_offset + 24..probe.output_offset + 32]
                    .try_into()
                    .ok()?,
            );
            got0 == probe.expected_qwords[0]
                && got1 == probe.expected_qwords[1]
                && got2 == probe.expected_qwords[2]
                && got3 == probe.expected_qwords[3]
        }
        _ => return Some(false),
    };
    Some(ok)
}

fn probe_fault_only_case(
    run: &mut impl FnMut(&TestRequest) -> Option<TestResponse>,
    guest_mode: GuestMode,
    probe: FaultOnlyProbe,
) -> Option<bool> {
    let request = build_fault_only_probe_request(guest_mode, probe);
    let response = run(&request)?;
    Some(!response.faulted)
}

fn build_probe_request(guest_mode: GuestMode, probe: SmallRotateProbe) -> TestRequest {
    let mut request = TestRequest {
        guest_mode,
        ..TestRequest::default()
    };
    request.gpr[4] = match guest_mode {
        GuestMode::X86_64 => TEST_RSP_X64,
        GuestMode::X86 => TEST_RSP_X86,
    };
    request.gpr[probe.primary_index] = mask_guest_value(guest_mode, probe.primary_value);
    if let Some((index, value)) = probe.secondary {
        request.gpr[index] = mask_guest_value(guest_mode, value);
    }
    request.rflags = probe.rflags | RESERVED_RFLAGS_BIT;
    request.code_len = probe.bytes.len() as u16;
    request.code_bytes[..probe.bytes.len()].copy_from_slice(probe.bytes);
    request.instruction_starts[0] = 1;
    request
}

fn build_x87_probe_request(guest_mode: GuestMode, probe: X87ObservableProbe) -> TestRequest {
    let mut request = TestRequest {
        guest_mode,
        mem_base: match guest_mode {
            GuestMode::X86_64 => TEST_MEM_BASE_X64,
            GuestMode::X86 => TEST_MEM_BASE_X86,
        },
        mem_len: 0x2000,
        mem_layout: MemoryLayout::ReadWrite,
        fp_control: probe.fp_control,
        fp_status: 0,
        ..TestRequest::default()
    };
    request.gpr[4] = match guest_mode {
        GuestMode::X86_64 => TEST_RSP_X64,
        GuestMode::X86 => TEST_RSP_X86,
    };
    match guest_mode {
        GuestMode::X86_64 => request.gpr[7] = request.mem_base + 0x80,
        GuestMode::X86 => request.gpr[7] = (request.mem_base + 0x80) & 0xFFFF_FFFF,
    }
    request.gpr[0] = match guest_mode {
        GuestMode::X86_64 => 0x1234_5678_9ABC_0000,
        GuestMode::X86 => 0x9ABC_0000,
    };
    request.code_len = probe.bytes.len() as u16;
    request.code_bytes[..probe.bytes.len()].copy_from_slice(probe.bytes);
    request.instruction_starts[0] = 1;
    if probe.bytes.len() > 3 {
        if probe.code == Code::Ftst {
            request.instruction_starts[2] = 1;
            request.instruction_starts[4] = 1;
        } else {
            request.instruction_starts[3] = 1;
        }
    }
    if let Some(input_offset) = probe.input_offset {
        request.mem_init[input_offset..input_offset + 8]
            .copy_from_slice(&probe.input_bits.to_le_bytes());
    }
    request
}

fn build_register_observable_probe_request(
    guest_mode: GuestMode,
    probe: RegisterObservableProbe,
) -> TestRequest {
    let mut request = TestRequest {
        guest_mode,
        mem_base: match guest_mode {
            GuestMode::X86_64 => TEST_MEM_BASE_X64,
            GuestMode::X86 => TEST_MEM_BASE_X86,
        },
        mem_len: 0x2000,
        mem_layout: MemoryLayout::ReadWrite,
        ..TestRequest::default()
    };
    request.gpr[4] = match guest_mode {
        GuestMode::X86_64 => TEST_RSP_X64,
        GuestMode::X86 => TEST_RSP_X86,
    };
    match guest_mode {
        GuestMode::X86_64 => request.gpr[7] = request.mem_base + probe.input_offset as u64,
        GuestMode::X86 => {
            request.gpr[7] = (request.mem_base + probe.input_offset as u64) & 0xFFFF_FFFF
        }
    }
    request.gpr[probe.output_index] = mask_guest_value(guest_mode, probe.initial_value);
    request.rflags = probe.rflags | RESERVED_RFLAGS_BIT;
    request.code_len = probe.bytes.len() as u16;
    request.code_bytes[..probe.bytes.len()].copy_from_slice(probe.bytes);
    request.instruction_starts[0] = 1;
    request.mem_init[probe.input_offset..probe.input_offset + 4]
        .copy_from_slice(&probe.input_dword.to_le_bytes());
    request
}

fn build_fault_only_probe_request(guest_mode: GuestMode, probe: FaultOnlyProbe) -> TestRequest {
    let mut request = TestRequest {
        guest_mode,
        fp_control: 0x037f,
        ..TestRequest::default()
    };
    request.gpr[4] = match guest_mode {
        GuestMode::X86_64 => TEST_RSP_X64,
        GuestMode::X86 => TEST_RSP_X86,
    };
    request.code_len = probe.bytes.len() as u16;
    request.code_bytes[..probe.bytes.len()].copy_from_slice(probe.bytes);
    request.instruction_starts[0] = 1;

    match probe.kind {
        FaultOnlyProbeKind::Plain => {}
        FaultOnlyProbeKind::Enter16Frame => {
            request.gpr[5] = mask_guest_value(guest_mode, request.gpr[4].wrapping_sub(0x80));
        }
        FaultOnlyProbeKind::X87Depth(depth) => {
            request.x87_top = 5;
            request.x87_tag_abridged = 0;
            for logical in 0..depth.min(8) {
                let physical = ((request.x87_top as usize) + logical) & 7;
                request.x87_stack[physical] = (1.5 + logical as f64).to_bits();
                request.x87_tag_abridged |= 1 << physical;
            }
            request.fp_status = (u16::from(request.x87_top) & 7) << 11;
        }
    }

    request
}

fn build_mem_observable_probe_request(
    guest_mode: GuestMode,
    probe: MemObservableProbe,
) -> TestRequest {
    let mut request = TestRequest {
        guest_mode,
        mem_base: match guest_mode {
            GuestMode::X86_64 => TEST_MEM_BASE_X64,
            GuestMode::X86 => TEST_MEM_BASE_X86,
        },
        mem_len: 0x2000,
        mem_layout: MemoryLayout::ReadWrite,
        ..TestRequest::default()
    };
    request.gpr[4] = match guest_mode {
        GuestMode::X86_64 => TEST_RSP_X64,
        GuestMode::X86 => TEST_RSP_X86,
    };
    match guest_mode {
        GuestMode::X86_64 => request.gpr[7] = request.mem_base + 0x80,
        GuestMode::X86 => request.gpr[7] = (request.mem_base + 0x80) & 0xFFFF_FFFF,
    }
    request.code_len = probe.bytes.len() as u16;
    request.code_bytes[..probe.bytes.len()].copy_from_slice(probe.bytes);
    request.instruction_starts[0] = 1;

    let xmm = &mut request.xmm[probe.xmm_index];
    xmm[..8].copy_from_slice(&probe.xmm_qwords[0].to_le_bytes());
    xmm[8..16].copy_from_slice(&probe.xmm_qwords[1].to_le_bytes());

    let ymm_hi = &mut request.ymm_hi[probe.xmm_index];
    ymm_hi[..8].copy_from_slice(&probe.ymm_hi_qwords[0].to_le_bytes());
    ymm_hi[8..16].copy_from_slice(&probe.ymm_hi_qwords[1].to_le_bytes());

    request
}

fn build_mxcsr_probe_request(guest_mode: GuestMode, requested: u32) -> TestRequest {
    let mut request = TestRequest {
        guest_mode,
        mxcsr: requested,
        ..TestRequest::default()
    };
    request.gpr[4] = match guest_mode {
        GuestMode::X86_64 => TEST_RSP_X64,
        GuestMode::X86 => TEST_RSP_X86,
    };
    request.code_len = 1;
    request.code_bytes[0] = 0x90; // nop
    request.instruction_starts[0] = 1;
    request
}

fn mask_guest_value(guest_mode: GuestMode, value: u64) -> u64 {
    match guest_mode {
        GuestMode::X86_64 => value,
        GuestMode::X86 => value & 0xffff_ffff,
    }
}

fn parse_runtime_output(output: &[u8]) -> ReferenceRuntime {
    match String::from_utf8_lossy(output).trim() {
        "native" => ReferenceRuntime::Native,
        "rosetta2" => ReferenceRuntime::Rosetta2,
        "qemu-user" => ReferenceRuntime::QemuUser,
        _ => ReferenceRuntime::Unknown,
    }
}

fn normalize_local_runtime(runtime: ReferenceRuntime) -> ReferenceRuntime {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        if runtime == ReferenceRuntime::Native {
            // Local x86/x86_64 harnesses on Apple Silicon run under Rosetta 2
            // even when the harness self-reports "native".
            return ReferenceRuntime::Rosetta2;
        }
    }

    runtime
}

fn parse_protocol_output(output: &[u8]) -> Option<HarnessProtocol> {
    let values = String::from_utf8_lossy(output)
        .split_whitespace()
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    if values.len() != 6 && values.len() != 7 {
        return None;
    }
    Some(HarnessProtocol {
        req_header_size: values[0],
        resp_header_size: values[1],
        stack_window_size: values[2],
        max_mem_bytes: values[3],
        gpr_count: values[4],
        max_code_len: values[5],
        capabilities: values.get(6).copied().unwrap_or(0),
    })
}

fn parse_hex_u64(output: &[u8]) -> Option<u64> {
    let text = String::from_utf8_lossy(output);
    let trimmed = text.trim();
    let digits = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u64::from_str_radix(digits, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ))]
    use crate::cross86_runner::run_cross86;

    #[test]
    fn user_rflags_model_tracks_followed_and_forced_bits() {
        let model = probe_rflags_model(|requested| {
            let if_mask = 1u64 << 9;
            let ac_mask = 1u64 << 18;
            Some((requested & ac_mask) | if_mask | RESERVED_RFLAGS_BIT)
        })
        .expect("model probes");

        assert_eq!(model.follow_mask(), 1u64 << 18);
        assert_eq!(model.forced_ones(), 1u64 << 9);
        assert_eq!(model.canonicalize(0), RESERVED_RFLAGS_BIT | (1u64 << 9));
        assert_eq!(
            model.canonicalize((1u64 << 18) | (1u64 << 21)),
            RESERVED_RFLAGS_BIT | (1u64 << 9) | (1u64 << 18)
        );
    }

    #[test]
    fn user_mxcsr_model_tracks_followed_and_forced_bits() {
        let model = probe_mxcsr_model(|requested| {
            let daz_mask = 1u32 << 6;
            let pm_mask = 1u32 << 12;
            Some((requested & daz_mask) | pm_mask)
        })
        .expect("mxcsr model probes");

        assert_eq!(model.follow_mask(), 1u32 << 6);
        assert_eq!(model.forced_ones(), 1u32 << 12);
        assert_eq!(model.canonicalize(0xffff), (1u32 << 6) | (1u32 << 12));
    }

    #[test]
    fn parse_runtime_output_recognizes_qemu_user() {
        assert_eq!(
            parse_runtime_output(
                b"qemu-user
"
            ),
            ReferenceRuntime::QemuUser
        );
    }

    #[test]
    fn parse_protocol_output_recognizes_expected_layout() {
        let line = format!(
            "{} {} {} {} {} {}\n",
            HarnessProtocol::EXPECTED.req_header_size,
            HarnessProtocol::EXPECTED.resp_header_size,
            HarnessProtocol::EXPECTED.stack_window_size,
            HarnessProtocol::EXPECTED.max_mem_bytes,
            HarnessProtocol::EXPECTED.gpr_count,
            HarnessProtocol::EXPECTED.max_code_len
        );
        let legacy_protocol = parse_protocol_output(line.as_bytes()).unwrap();
        assert!(legacy_protocol.is_layout_compatible());
        assert!(!legacy_protocol.supports_required_capabilities());
        let forkserver_line = format!(
            "{} {} {} {} {} {} {}\n",
            HarnessProtocol::EXPECTED.req_header_size,
            HarnessProtocol::EXPECTED.resp_header_size,
            HarnessProtocol::EXPECTED.stack_window_size,
            HarnessProtocol::EXPECTED.max_mem_bytes,
            HarnessProtocol::EXPECTED.gpr_count,
            HarnessProtocol::EXPECTED.max_code_len,
            HarnessProtocol::CAP_FORKSERVER
        );
        let protocol = parse_protocol_output(forkserver_line.as_bytes()).unwrap();
        assert_eq!(protocol, HarnessProtocol::EXPECTED);
        assert!(protocol.supports_required_capabilities());
    }

    #[test]
    fn remote_ssh_uses_batch_mode_without_password() {
        let spec = remote_ssh_command_spec_for_password(None);
        assert_eq!(spec.program, "ssh");
        assert_eq!(spec.prefix_args, &[] as &[&str]);
        assert!(spec.use_batch_mode);
        assert!(!spec.use_password_env);

        let mut command = build_remote_ssh_command(None);
        apply_remote_ssh_options_for_password(&mut command, None, None, true);
        let args: Vec<_> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["-o", "BatchMode=yes"]));
        assert!(
            args.windows(2)
                .any(|pair| pair == ["-o", "StrictHostKeyChecking=no"])
        );
        assert!(
            args.windows(2)
                .any(|pair| pair == ["-o", "UserKnownHostsFile=/dev/null"])
        );
    }

    #[test]
    fn remote_ssh_uses_sshpass_when_password_is_present() {
        let password = OsStr::new("secret");
        let spec = remote_ssh_command_spec_for_password(Some(password));
        assert_eq!(spec.program, "sshpass");
        assert_eq!(spec.prefix_args, ["-e", "ssh"]);
        assert!(!spec.use_batch_mode);
        assert!(spec.use_password_env);

        let mut command = build_remote_ssh_command(Some(password));
        apply_remote_ssh_options_for_password(&mut command, Some(password), None, true);
        let args: Vec<_> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert!(!args.windows(2).any(|pair| pair == ["-o", "BatchMode=yes"]));
        assert!(
            args.windows(2)
                .any(|pair| pair == ["-o", "StrictHostKeyChecking=no"])
        );
        assert!(
            args.windows(2)
                .any(|pair| pair == ["-o", "UserKnownHostsFile=/dev/null"])
        );
        let envs: Vec<_> = command
            .get_envs()
            .map(|(key, value)| {
                (
                    key.to_string_lossy().into_owned(),
                    value.map(|value| value.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert!(
            envs.iter()
                .any(|(key, value)| key == "SSHPASS" && value.as_deref() == Some("secret"))
        );
    }

    #[test]
    fn remote_ssh_uses_configured_port_when_present() {
        let mut command = build_remote_ssh_command(None);
        apply_remote_ssh_options_for_password(&mut command, None, Some(OsStr::new("2222")), true);
        let args: Vec<_> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert!(args.windows(2).any(|pair| pair == ["-p", "2222"]));
    }

    #[test]
    fn semantic_probe_accepts_correct_zero_effective_small_rotates() {
        let codes = probe_semantic_unsupported_codes(
            |request| {
                let mut response = TestResponse::default();
                response.gpr = request.gpr;
                response.rflags = request.rflags;
                response.mem_observe_len = request.mem_len;
                response.mem_out[..request.mem_len as usize]
                    .copy_from_slice(&request.mem_init[..request.mem_len as usize]);
                Some(response)
            },
            GuestMode::X86,
        );

        for probe in smaller_rotate_zero_count_probes() {
            assert!(
                !codes.contains(&probe.code),
                "rotate probe unexpectedly blacklisted: {:?} from {:?}",
                probe.code,
                codes
            );
        }
    }

    #[test]
    fn semantic_probe_blacklists_only_mismatching_zero_effective_rotates() {
        let codes = probe_semantic_unsupported_codes(
            |request| {
                let mut response = TestResponse::default();
                response.gpr = request.gpr;
                response.rflags = request.rflags;
                response.mem_observe_len = request.mem_len;
                response.mem_out[..request.mem_len as usize]
                    .copy_from_slice(&request.mem_init[..request.mem_len as usize]);
                let bytes = &request.code_bytes[..request.code_len as usize];
                if bytes == b"\x66\xC1\xD2\xD1" {
                    response.gpr[2] ^= 1;
                }
                Some(response)
            },
            GuestMode::X86,
        );

        assert!(codes.contains(&Code::Rcl_rm16_imm8));
        assert!(!codes.contains(&Code::Rcr_rm16_imm8));
        assert!(!codes.contains(&Code::Rcl_rm8_CL));
    }

    #[test]
    fn semantic_probe_blacklists_faulting_fsetpm() {
        let mut codes = probe_semantic_unsupported_codes(
            |request| {
                let mut response = TestResponse::default();
                let bytes = &request.code_bytes[..request.code_len as usize];
                if bytes == b"\xDB\xE4" {
                    response.faulted = true;
                    response.fault_signal = 4;
                    response.fault_si_code = 1;
                }
                Some(response)
            },
            GuestMode::X86_64,
        );

        expand_unsupported_code_aliases(&mut codes);
        assert!(codes.contains(&Code::Fnsetpm));
        assert!(codes.contains(&Code::Fsetpm));
    }

    #[test]
    fn semantic_probe_blacklists_misexecuted_movsxd_register_forms() {
        let codes = probe_semantic_unsupported_codes(
            |request| {
                let mut response = TestResponse::default();
                response.gpr = request.gpr;
                response.rflags = request.rflags;
                response.mem_observe_len = request.mem_len;
                response.mem_out[..request.mem_len as usize]
                    .copy_from_slice(&request.mem_init[..request.mem_len as usize]);
                let bytes = &request.code_bytes[..request.code_len as usize];
                if bytes == b"\x66\x44\x63\x17" || bytes == b"\x44\x63\x17" {
                    response.gpr[10] ^= 1;
                }
                Some(response)
            },
            GuestMode::X86_64,
        );

        assert!(codes.contains(&Code::Movsxd_r16_rm16));
        assert!(codes.contains(&Code::Movsxd_r32_rm32));
    }

    #[test]
    fn unsupported_codes_blacklist_cet_shadow_stack_state_ops() {
        let codes = unsupported_codes_for_runtime(ReferenceRuntime::Native);

        for code in [
            Code::Rdsspd_r32,
            Code::Rdsspq_r64,
            Code::Rstorssp_m64,
            Code::Saveprevssp,
            Code::Incsspd_r32,
            Code::Incsspq_r64,
            Code::Setssbsy,
            Code::Clrssbsy_m64,
            Code::Wrssd_m32_r32,
            Code::Wrssq_m64_r64,
            Code::Wrussd_m32_r32,
            Code::Wrussq_m64_r64,
        ] {
            assert!(codes.contains(&code), "expected {code:?} to be blacklisted");
        }
    }

    #[test]
    fn unsupported_codes_blacklist_rtm_state_ops() {
        let codes = unsupported_codes_for_runtime(ReferenceRuntime::Native);

        for code in [
            Code::Xabort_imm8,
            Code::Xbegin_rel16,
            Code::Xbegin_rel32,
            Code::Xend,
            Code::Xtest,
        ] {
            assert!(codes.contains(&code), "missing {code:?}");
        }
    }

    #[test]
    fn unsupported_codes_blacklist_amd_only_sse4a_and_3dnow_ops() {
        let codes = unsupported_codes_for_reference_features(X86Features::empty());

        for code in [
            Code::Extrq_xmm_imm8_imm8,
            Code::Extrq_xmm_xmm,
            Code::Insertq_xmm_xmm_imm8_imm8,
            Code::Insertq_xmm_xmm,
            Code::Movntss_m32_xmm,
            Code::Movntsd_m64_xmm,
            Code::Femms,
        ] {
            assert!(codes.contains(&code), "missing {code:?}");
        }
    }

    #[test]
    fn unsupported_codes_keep_amd_only_ops_when_reference_features_exist() {
        let codes =
            unsupported_codes_for_reference_features(X86Features::SSE4A | X86Features::THREE_DNOW);
        for code in [
            Code::Extrq_xmm_imm8_imm8,
            Code::Extrq_xmm_xmm,
            Code::Insertq_xmm_xmm_imm8_imm8,
            Code::Insertq_xmm_xmm,
            Code::Movntss_m32_xmm,
            Code::Movntsd_m64_xmm,
            Code::Femms,
        ] {
            assert!(!codes.contains(&code), "unexpected {code:?}");
        }
    }

    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "android")
    ))]
    #[test]
    fn x87_probe_requests_match_cross86_observable_results() {
        let _guard = crate::cross86_runner::cross86_test_guard();
        for probe in x87_observable_probes() {
            let request = build_x87_probe_request(GuestMode::X86_64, probe);
            let response = run_cross86(&request).expect("cross86 x87 probe");
            assert!(!response.faulted, "{:?} unexpectedly faulted", probe.code);

            if let Some(expected_ax_low16) = probe.expected_ax_low16 {
                assert_eq!(
                    response.gpr[0] & 0xFFFF,
                    u64::from(expected_ax_low16),
                    "{:?} ax observable mismatch",
                    probe.code
                );
            }

            if let Some(output_offset) = probe.output_offset {
                match probe.code {
                    Code::Fistp_m32int | Code::Fisttp_m32int => {
                        let got = u32::from_le_bytes(
                            response.mem_out[output_offset..output_offset + 4]
                                .try_into()
                                .expect("m32 output"),
                        );
                        assert_eq!(
                            u64::from(got),
                            probe.expected_output_bits,
                            "{:?} m32 observable mismatch",
                            probe.code
                        );
                    }
                    _ => {
                        let got = u64::from_le_bytes(
                            response.mem_out[output_offset..output_offset + 8]
                                .try_into()
                                .expect("m64 output"),
                        );
                        assert_eq!(
                            got, probe.expected_output_bits,
                            "{:?} m64 observable mismatch",
                            probe.code
                        );
                    }
                }
            }
        }
    }
}
