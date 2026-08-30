//! Differential cross-checking CLI for cross86.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Instant;

use backend_aarch64::TsoMode;
use capstone::prelude::*;
use clap::{Parser, ValueEnum};
use crosscheck::compare;
use crosscheck::cross86_runner::{
    ALLOCATION_STRESS_CONSTRAINTS, Cross86Error, Cross86ExecutionMode, Cross86Runner,
    Cross86RunnerOptions,
};
use crosscheck::features::{X86Features, cross86_runtime_features};
use crosscheck::invariants;
use crosscheck::program;
use crosscheck::reference::{LocalRunner, ReferenceRunner, RemoteRunner, RunError};
use crosscheck::state::{MemoryLayout, TestRequest, TestResponse};
use crosscheck::{filter, generate};
use iced_x86::{
    Code, Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register, RflagsBits,
};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use runtime::code::BlockBudget;
use runtime::frontend::GuestMode;

const SSE_ESTIMATE_REL_TOLERANCE: f64 = 1.5 / 4096.0;
const X87_STATUS_BUSY_BIT: u16 = 0x8000;
const DEFAULT_X86_RUNNER_FILE: &str = "x86-runner.txt";
const DEFAULT_REMOTE_WORKDIR: &str = "/tmp/cross86-crosscheck";
const DEFAULT_REMOTE_X64_HARNESS: &str = "/tmp/cross86-crosscheck/harness-x64";
const DEFAULT_REMOTE_X86_HARNESS: &str = "/tmp/cross86-crosscheck/harness-x86";
const REMOTE_PASSWORD_ENV: &str = "CROSSCHECK_REMOTE_PASSWORD";
const REMOTE_PORT_ENV: &str = "CROSSCHECK_REMOTE_PORT";
const MANIFEST_DIR: &str = env!("CARGO_MANIFEST_DIR");
const SSH_CONTROL_SOCKET_PREFIX: &str = "cross86-crosscheck-";
const NORMAL_COVERAGE_REQUEST_PERIOD: u64 = 4;

#[derive(Parser)]
#[command(name = "crosscheck", about = "Differential cross-checking for cross86")]
struct Cli {
    /// Named generation preset.
    #[arg(long, value_enum)]
    preset: Option<Preset>,

    /// Guest bitness to cross-check.
    #[arg(long, default_value_t = 64, value_parser = parse_bits)]
    bits: u32,

    /// Number of test iterations.
    #[arg(long, default_value_t = 10000)]
    iterations: u64,

    /// RNG seed for reproducibility.
    #[arg(long)]
    seed: Option<u64>,

    /// Include memory-accessing instructions.
    #[arg(long)]
    memory: bool,

    /// Include targeted faulting program tails.
    #[arg(long)]
    faults: bool,

    /// Restrict generation to x87-focused observable/control cases.
    #[arg(long)]
    x87_only: bool,

    /// Restrict random generation to legacy MMX/SSE instruction sequences.
    #[arg(long)]
    legacy_simd_only: bool,

    /// Restrict random generation to VEX-encoded YMM instruction sequences.
    #[arg(long)]
    avx_simd_only: bool,

    /// Minimum instructions per generated program.
    #[arg(long, default_value_t = 1)]
    min_insts: usize,

    /// Maximum instructions per generated program.
    #[arg(long, default_value_t = 4)]
    max_insts: usize,

    /// Override the cross86 JIT instruction budget for each compiled unit.
    #[arg(long)]
    block_instruction_limit: Option<u16>,

    /// Override the maximum decoded basic blocks in each compiled unit.
    #[arg(long)]
    block_limit: Option<u16>,

    /// Only run cross86 (no reference comparison).
    #[arg(long)]
    cross86_only: bool,

    /// Compare cross86 normal block execution against forced single-step execution.
    #[arg(long)]
    cross86_self_diff: bool,

    /// Compare the same request across instruction/block budget and linking boundaries.
    #[arg(
        long,
        conflicts_with_all = ["block_instruction_limit", "block_limit"]
    )]
    block_boundary_matrix: bool,

    /// Compile each case again with a constrained register file and compare results.
    ///
    /// Works for generated runs and `--replay-corpus` (no native oracle required).
    #[arg(long)]
    allocator_cross_check: bool,

    /// Remote x86 server (ssh://user@host).
    #[arg(long)]
    remote: Option<String>,

    /// Read remote x86 reference config from a 3-line host[:port]/user/password file.
    #[arg(long)]
    x86_runner: Option<PathBuf>,

    /// Disable automatic x86-runner.txt discovery.
    #[arg(long)]
    no_x86_runner: bool,

    /// Remote x86_64 harness binary path.
    #[arg(long, default_value = "crosscheck-harness")]
    remote_harness: String,

    /// Remote x86 harness binary path.
    #[arg(long)]
    remote_harness_x86: Option<String>,

    /// Local x86_64 harness binary path.
    #[arg(long)]
    harness: Option<String>,

    /// Local x86 harness binary path.
    #[arg(long)]
    harness_x86: Option<String>,

    /// Print each test case.
    #[arg(long)]
    verbose: bool,

    /// Print crosscheck coverage against implemented backend opcodes and exit.
    #[arg(long)]
    coverage_audit: bool,

    /// Print the full missing-opcode list for the coverage audit.
    #[arg(long)]
    coverage_audit_full: bool,

    /// Print opcode hit coverage for this cross-check run.
    #[arg(long)]
    hit_audit: bool,

    /// Execute one deterministic reference-checked case for every supported opcode.
    ///
    /// This is a strict gate: missing coverage, generation failures, and runner
    /// errors all produce a non-zero exit status. Random generated iterations are
    /// disabled so the result describes only the semantic sweep.
    #[arg(long)]
    semantic_sweep: bool,

    /// Restrict coverage-prelude cases to iced opcode names containing this text.
    ///
    /// This reduces a real workload sequence to one instruction family without
    /// running the complete coverage prelude.
    #[arg(long)]
    opcode_filter: Option<String>,

    /// Replay a previously dumped request binary instead of generating new cases.
    #[arg(long, conflicts_with = "replay_corpus")]
    replay_request: Option<PathBuf>,

    /// Replay every request in a trace-guided corpus, inferring each request's bitness.
    #[arg(long, value_name = "DIR", conflicts_with = "replay_request")]
    replay_corpus: Option<PathBuf>,

    /// Execute only the first N guest instructions from a replay request.
    #[arg(long, requires = "replay_request")]
    replay_prefix_insts: Option<usize>,

    /// For replay debugging, run cross86 in prefix-single-step mode for the
    /// given number of instructions and compare against normal execution.
    #[arg(long)]
    prefix_step_budget: Option<u32>,

    /// TSO memory ordering mode for cross86 (relaxed, acqrel, barriered).
    #[arg(long, value_enum)]
    tso_mode: Option<TsoModeArg>,

    /// Persistent mode: skip cache invalidation between iterations to stress
    /// block-link coherence and return-cache pollution.
    #[arg(long)]
    persistent: bool,

    /// Continuous mode: run indefinitely, rotating seeds and presets until
    /// interrupted. Artifacts are saved on each mismatch. Implies --persistent,
    /// --memory, --faults, --tso-mode acqrel, and longer sequences.
    #[arg(long)]
    continuous: bool,

    /// Directory where mismatch/cross86-error artifacts are written.
    #[arg(long, default_value = "target/crosscheck-failures")]
    failure_dir: PathBuf,

    /// Stop the run immediately after the first mismatch or execution error.
    #[arg(long)]
    stop_on_first_failure: bool,

    /// Number of parallel reference connections for the Phase-2 reference
    /// batch. Values above 1 multiply reference throughput on multi-core
    /// reference hosts; 1 (the default) keeps the original serial behavior.
    #[arg(long, default_value_t = 1)]
    reference_jobs: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum Preset {
    X87Single,
    X87Multi,
    X87Longrun,
    LongrunGeneral,
    StressGeneral,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum TsoModeArg {
    Relaxed,
    Acqrel,
    Barriered,
}

fn replay_tso_mode(cli: &Cli) -> TsoMode {
    match cli.tso_mode {
        Some(TsoModeArg::Relaxed) => TsoMode::Relaxed,
        Some(TsoModeArg::Acqrel) => TsoMode::AcqRel,
        Some(TsoModeArg::Barriered) => TsoMode::Barriered,
        None => TsoMode::Relaxed,
    }
}

fn cross86_runner_options(cli: &Cli, tso_mode: TsoMode) -> Cross86RunnerOptions {
    let block_budget = BlockBudget {
        instruction_limit: cli
            .block_instruction_limit
            .unwrap_or(BlockBudget::DEFAULT.instruction_limit)
            .max(1),
        block_limit: cli
            .block_limit
            .unwrap_or(BlockBudget::DEFAULT.block_limit)
            .max(1),
    };
    Cross86RunnerOptions {
        block_budget,
        tso_mode,
        ..Cross86RunnerOptions::default()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BoundaryConfig {
    instruction_limit: u16,
    block_limit: u16,
    block_link_enabled: bool,
}

const fn boundary(instruction_limit: u16, block_limit: u16, link: bool) -> BoundaryConfig {
    BoundaryConfig {
        instruction_limit,
        block_limit,
        block_link_enabled: link,
    }
}

const BOUNDARY_CONFIGS: &[BoundaryConfig] = &[
    boundary(1, 1, false),
    boundary(2, 1, false),
    boundary(3, 1, false),
    boundary(4, 1, false),
    boundary(3, 2, false),
    boundary(4, 2, false),
    boundary(7, 2, false),
    boundary(8, 2, false),
    boundary(15, 4, false),
    boundary(16, 4, false),
    boundary(31, 4, false),
    boundary(32, 4, false),
    boundary(63, 8, false),
    boundary(64, 8, false),
    boundary(127, 16, false),
    boundary(128, 16, false),
    boundary(255, 32, false),
    boundary(256, 64, false),
    boundary(257, 64, false),
    boundary(512, 64, false),
    boundary(3, 2, true),
    boundary(4, 2, true),
    boundary(8, 4, true),
    boundary(32, 8, true),
    boundary(256, 1, true),
    boundary(256, 2, true),
    boundary(256, 4, true),
    boundary(256, 8, true),
];

fn build_boundary_runners(
    guest_mode: GuestMode,
    base: Cross86RunnerOptions,
) -> Vec<(BoundaryConfig, Cross86Runner)> {
    BOUNDARY_CONFIGS
        .iter()
        .copied()
        .map(|config| {
            let runner = Cross86Runner::new_with_options(
                guest_mode,
                Cross86RunnerOptions {
                    block_budget: BlockBudget {
                        instruction_limit: config.instruction_limit,
                        block_limit: config.block_limit,
                    },
                    block_link_enabled: config.block_link_enabled,
                    ..base
                },
            )
            .unwrap_or_else(|error| panic!("failed to initialize boundary runner: {error}"));
            (config, runner)
        })
        .collect()
}

fn parse_bits(value: &str) -> Result<u32, String> {
    match value {
        "32" => Ok(32),
        "64" => Ok(64),
        _ => Err("expected 32 or 64".to_owned()),
    }
}

#[derive(Clone, Debug)]
struct X86RunnerConfig {
    source: PathBuf,
    host: String,
    port: Option<String>,
    user: String,
    password: Option<String>,
}

impl X86RunnerConfig {
    fn ssh_dest(&self) -> String {
        format!("{}@{}", self.user, self.host)
    }
}

fn build_reference_runner(
    cli: &Cli,
    guest_mode: GuestMode,
    dedicated: bool,
) -> Option<Box<dyn ReferenceRunner + Send>> {
    if cli.cross86_only || cli.cross86_self_diff {
        return None;
    }

    let runner: Box<dyn ReferenceRunner + Send> = if let Some(remote) = cli.remote.as_ref() {
        if cli.x86_runner.is_some() {
            eprintln!("error: --x86-runner cannot be combined with --remote");
            std::process::exit(2);
        }
        Box::new(
            RemoteRunner::new_with_modes_for_guest_mode(
                guest_mode,
                remote.clone(),
                cli.remote_harness.clone(),
                cli.remote_harness_x86.clone(),
            )
            .with_dedicated_connection(dedicated),
        )
    } else if let Some(config) = resolve_x86_runner(cli) {
        configure_remote_env(&config);
        refresh_ssh_control_socket(&config);
        if let Err(err) = ensure_auto_remote_harness(&config, guest_mode) {
            eprintln!(
                "warning: failed to prepare x86 runner from {}: {err}",
                config.source.display()
            );
        }
        eprintln!(
            "reference: using native x86 runner from {}",
            config.source.display()
        );
        Box::new(
            RemoteRunner::new_with_modes_for_guest_mode(
                guest_mode,
                config.ssh_dest(),
                DEFAULT_REMOTE_X64_HARNESS.to_owned(),
                Some(
                    cli.remote_harness_x86
                        .clone()
                        .unwrap_or_else(|| DEFAULT_REMOTE_X86_HARNESS.to_owned()),
                ),
            )
            .with_dedicated_connection(dedicated),
        )
    } else {
        Box::new(match &cli.harness {
            Some(path) => {
                LocalRunner::new_with_modes(path.clone(), cli.harness_x86.clone().map(Into::into))
            }
            None => LocalRunner::with_default_paths_for_mode(guest_mode),
        })
    };

    if !runner.supports_guest_mode(guest_mode) {
        eprintln!(
            "warning: reference harness for {bits}-bit guest mode is not configured, running cross86-only mode",
            bits = cli.bits,
        );
        None
    } else if runner.is_available(guest_mode) {
        Some(runner)
    } else {
        eprintln!(
            "warning: reference harness for {bits}-bit guest mode is unavailable, imprecise, or protocol-incompatible on this runtime ({runtime}), running cross86-only mode",
            bits = cli.bits,
            runtime = runner.runtime(guest_mode).label(),
        );
        None
    }
}

fn resolve_x86_runner(cli: &Cli) -> Option<X86RunnerConfig> {
    if cli.no_x86_runner {
        if cli.x86_runner.is_some() {
            eprintln!("error: --no-x86-runner cannot be combined with --x86-runner");
            std::process::exit(2);
        }
        return None;
    }
    if cli.harness.is_some() {
        if cli.x86_runner.is_some() {
            eprintln!("error: --x86-runner cannot be combined with --harness");
            std::process::exit(2);
        }
        return None;
    }

    let explicit = cli.x86_runner.as_ref();
    let path = explicit.cloned().or_else(find_default_x86_runner_file)?;
    match read_x86_runner_config(&path) {
        Ok(config) => Some(config),
        Err(err) if explicit.is_some() => {
            eprintln!("error: failed to read {}: {err}", path.display());
            std::process::exit(2);
        }
        Err(err) => {
            eprintln!("warning: ignoring {}: {err}", path.display());
            None
        }
    }
}

fn find_default_x86_runner_file() -> Option<PathBuf> {
    [
        PathBuf::from(DEFAULT_X86_RUNNER_FILE),
        Path::new(MANIFEST_DIR)
            .join("../..")
            .join(DEFAULT_X86_RUNNER_FILE),
    ]
    .into_iter()
    .find(|path| path.exists())
}

fn read_x86_runner_config(path: &Path) -> Result<X86RunnerConfig, String> {
    let text = fs::read_to_string(path).map_err(|err| err.to_string())?;
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    let host_port = lines
        .next()
        .ok_or_else(|| "missing host[:port] line".to_owned())?;
    let user = lines
        .next()
        .ok_or_else(|| "missing user line".to_owned())?
        .to_owned();
    let password = lines.next().map(str::to_owned).filter(|s| !s.is_empty());
    let (host, port) = split_host_port(host_port);
    if host.is_empty() {
        return Err("empty host".to_owned());
    }
    if user.is_empty() {
        return Err("empty user".to_owned());
    }
    Ok(X86RunnerConfig {
        source: path.to_owned(),
        host,
        port,
        user,
        password,
    })
}

fn split_host_port(value: &str) -> (String, Option<String>) {
    if let Some((host, port)) = value.rsplit_once(':')
        && !host.is_empty()
        && !port.is_empty()
        && port.bytes().all(|byte| byte.is_ascii_digit())
    {
        return (host.to_owned(), Some(port.to_owned()));
    }
    (value.to_owned(), None)
}

fn configure_remote_env(config: &X86RunnerConfig) {
    // SAFETY: crosscheck configures SSH environment variables during startup,
    // before spawning probe/reference helper threads.
    unsafe {
        if let Some(password) = &config.password {
            std::env::set_var(REMOTE_PASSWORD_ENV, password);
        }
        if let Some(port) = &config.port {
            std::env::set_var(REMOTE_PORT_ENV, port);
        }
    }
}

fn refresh_ssh_control_socket(config: &X86RunnerConfig) {
    let mut command = remote_command_base(config, "ssh");
    command.arg("-O").arg("check").arg(config.ssh_dest());
    if command.status().is_ok_and(|status| status.success()) {
        return;
    }

    let Ok(entries) = fs::read_dir("/tmp") else {
        return;
    };
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        if file_name
            .to_str()
            .is_some_and(|name| name.starts_with(SSH_CONTROL_SOCKET_PREFIX))
        {
            let _ = fs::remove_file(entry.path());
        }
    }
}

fn ensure_auto_remote_harness(
    config: &X86RunnerConfig,
    guest_mode: GuestMode,
) -> Result<(), String> {
    let dest = config.ssh_dest();
    run_ssh(
        config,
        &format!("mkdir -p {}", shell_escape(DEFAULT_REMOTE_WORKDIR)),
    )?;
    match guest_mode {
        GuestMode::X86_64 => ensure_remote_harness_mode(
            config,
            &dest,
            "crates/crosscheck/harness/harness.c",
            "harness.c",
            "harness-x64",
            DEFAULT_REMOTE_X64_HARNESS,
            "if cc -O2 -static -o harness-x64 harness.c 2>/tmp/cross86-crosscheck-build.err; then :; else cc -O2 -o harness-x64 harness.c; fi",
        ),
        GuestMode::X86 => ensure_remote_harness_mode(
            config,
            &dest,
            "crates/crosscheck/harness/harness-x86.c",
            "harness-x86.c",
            "harness-x86",
            DEFAULT_REMOTE_X86_HARNESS,
            "if command -v i686-linux-gnu-gcc >/dev/null 2>&1; then i686-linux-gnu-gcc -O2 -msse2 -static -fno-pie -no-pie -o harness-x86 harness-x86.c 2>/tmp/cross86-crosscheck-build.err; elif gcc -m32 -O2 -msse2 -static -fno-pie -no-pie -o harness-x86 harness-x86.c 2>/tmp/cross86-crosscheck-build.err; then :; elif gcc -m32 -O2 -msse2 -fno-pie -no-pie -o harness-x86 harness-x86.c 2>/tmp/cross86-crosscheck-build.err; then :; else exit 1; fi",
        ),
    }
}

fn remote_harness_is_ready(dest: &str, remote_harness: &str) -> bool {
    let probe = crosscheck::probe::probe_remote_basic(dest, remote_harness);
    probe.runtime == crosscheck::probe::ReferenceRuntime::Native
        && probe
            .protocol
            .is_some_and(crosscheck::probe::HarnessProtocol::supports_required_capabilities)
}

fn ensure_remote_harness_mode(
    config: &X86RunnerConfig,
    dest: &str,
    local_source: &str,
    remote_source_name: &str,
    remote_binary_name: &str,
    remote_harness_path: &str,
    compile_command: &str,
) -> Result<(), String> {
    if remote_harness_is_ready(dest, remote_harness_path) {
        return Ok(());
    }

    run_scp(
        config,
        Path::new(local_source),
        &format!("{dest}:{}/{}", DEFAULT_REMOTE_WORKDIR, remote_source_name),
    )?;
    run_ssh(
        config,
        &format!(
            "set -e; cd {}; {}; ./{} --protocol >/dev/null",
            shell_escape(DEFAULT_REMOTE_WORKDIR),
            compile_command,
            remote_binary_name,
        ),
    )?;

    remote_harness_is_ready(dest, remote_harness_path)
        .then_some(())
        .ok_or_else(|| format!("{remote_binary_name} probe still failed after deployment"))
}

fn run_ssh(config: &X86RunnerConfig, remote_command: &str) -> Result<(), String> {
    let mut command = remote_command_base(config, "ssh");
    command.arg(config.ssh_dest()).arg(remote_command);
    run_status(command, "ssh")
}

fn run_scp(config: &X86RunnerConfig, local: &Path, remote: &str) -> Result<(), String> {
    let mut command = remote_command_base(config, "scp");
    command.arg(local).arg(remote);
    run_status(command, "scp")
}

fn remote_command_base(config: &X86RunnerConfig, program: &str) -> Command {
    let mut command = if let Some(password) = &config.password {
        let mut command = Command::new("sshpass");
        command.env("SSHPASS", password).arg("-e").arg(program);
        command
    } else {
        Command::new(program)
    };
    command.env("LC_ALL", "C").env("LANG", "C");
    if config.password.is_none() {
        command.args(["-o", "BatchMode=yes"]);
    }
    if let Some(port) = &config.port {
        command
            .arg(if program == "scp" { "-P" } else { "-p" })
            .arg(port);
    }
    command.args([
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=600",
        "-o",
        "ControlPath=/tmp/cross86-crosscheck-%C",
    ]);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    command
}

fn coverage_request_period(
    hit_audit: bool,
    x87_only: bool,
    cross86_self_diff: bool,
) -> Option<u64> {
    if x87_only || cross86_self_diff {
        None
    } else {
        let _ = hit_audit;
        Some(NORMAL_COVERAGE_REQUEST_PERIOD)
    }
}

fn should_request_coverage_code(period: Option<u64>, iter_idx: u64) -> bool {
    period.is_some_and(|period| iter_idx % period == 0)
}

fn has_pending_coverage_work(
    guest_mode: GuestMode,
    auditable_codes: &BTreeSet<Code>,
    opcode_hits: &BTreeMap<Code, u64>,
    instruction_form_hits: &BTreeMap<InstructionFormHit, u64>,
    memory_shape_hits: &BTreeMap<MemoryShapeHit, u64>,
) -> bool {
    !missing_opcode_hits(auditable_codes, opcode_hits).is_empty()
        || !missing_instruction_form_hits(instruction_form_hits).is_empty()
        || !missing_memory_shape_hits(guest_mode, memory_shape_hits).is_empty()
}

fn missing_opcode_hits(
    auditable_codes: &BTreeSet<Code>,
    opcode_hits: &BTreeMap<Code, u64>,
) -> Vec<Code> {
    let hit_codes = opcode_hits.keys().copied().collect::<BTreeSet<_>>();
    auditable_codes
        .difference(&hit_codes)
        .copied()
        .collect::<Vec<_>>()
}

fn missing_instruction_form_hits(
    instruction_form_hits: &BTreeMap<InstructionFormHit, u64>,
) -> Vec<InstructionFormHit> {
    let hit_forms = instruction_form_hits
        .keys()
        .copied()
        .collect::<BTreeSet<_>>();
    let required_forms = REQUIRED_INSTRUCTION_FORM_HITS
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    required_forms
        .difference(&hit_forms)
        .copied()
        .collect::<Vec<_>>()
}

fn missing_memory_shape_hits(
    guest_mode: GuestMode,
    memory_shape_hits: &BTreeMap<MemoryShapeHit, u64>,
) -> Vec<MemoryShapeHit> {
    let hit_shapes = memory_shape_hits.keys().copied().collect::<BTreeSet<_>>();
    let required_shapes = required_memory_shape_hits(guest_mode);
    required_shapes
        .difference(&hit_shapes)
        .copied()
        .collect::<Vec<_>>()
}

fn should_force_hit_audit_coverage(
    hit_audit: bool,
    guest_mode: GuestMode,
    auditable_codes: &BTreeSet<Code>,
    opcode_hits: &BTreeMap<Code, u64>,
    instruction_form_hits: &BTreeMap<InstructionFormHit, u64>,
    memory_shape_hits: &BTreeMap<MemoryShapeHit, u64>,
) -> bool {
    hit_audit
        && has_pending_coverage_work(
            guest_mode,
            auditable_codes,
            opcode_hits,
            instruction_form_hits,
            memory_shape_hits,
        )
}

fn should_schedule_coverage_request(
    period: Option<u64>,
    iter_idx: u64,
    hit_audit: bool,
    guest_mode: GuestMode,
    auditable_codes: &BTreeSet<Code>,
    opcode_hits: &BTreeMap<Code, u64>,
    instruction_form_hits: &BTreeMap<InstructionFormHit, u64>,
    memory_shape_hits: &BTreeMap<MemoryShapeHit, u64>,
) -> bool {
    let pending = has_pending_coverage_work(
        guest_mode,
        auditable_codes,
        opcode_hits,
        instruction_form_hits,
        memory_shape_hits,
    );
    should_force_hit_audit_coverage(
        hit_audit,
        guest_mode,
        auditable_codes,
        opcode_hits,
        instruction_form_hits,
        memory_shape_hits,
    ) || (pending && should_request_coverage_code(period, iter_idx))
}

fn should_print_instruction_form_hit_audit(
    hit_audit: bool,
    _cross86_self_diff: bool,
    _x87_only: bool,
    _preset: Option<Preset>,
    _missing_form_hits: bool,
) -> bool {
    hit_audit
}

fn should_stop_on_first_failure(cli: &Cli, stats: &Stats) -> bool {
    cli.stop_on_first_failure
        && (stats.mismatches != 0 || stats.cross86_errors != 0 || stats.ref_errors != 0)
}

fn opcode_matches_filter(code: Code, filter: Option<&str>) -> bool {
    let Some(filter) = filter else {
        return true;
    };
    let name_matches = format!("{code:?}")
        .to_ascii_lowercase()
        .contains(&filter.to_ascii_lowercase());
    if opcode_filter_targets_fma(Some(filter)) {
        return name_matches && generate::is_fma3_code(code);
    }
    name_matches
}

fn case_matches_opcode_filter(case: &generate::GeneratedCase, filter: Option<&str>) -> bool {
    case.instructions
        .iter()
        .any(|inst| opcode_matches_filter(inst.code(), filter))
}

fn opcode_filter_targets_fma(filter: Option<&str>) -> bool {
    filter.is_some_and(|filter| filter.to_ascii_lowercase().contains("fma"))
}

fn opcode_filter_targets_vpblendw(filter: Option<&str>) -> bool {
    filter.is_some_and(|filter| filter.to_ascii_lowercase().contains("vpblendw"))
}

fn run_status(mut command: Command, label: &str) -> Result<(), String> {
    let status = command
        .status()
        .map_err(|err| format!("failed to spawn {label}: {err}"))?;
    status
        .success()
        .then_some(())
        .ok_or_else(|| format!("{label} exited with status {status}"))
}

fn main() {
    let worker = std::thread::Builder::new()
        .name("crosscheck-main".to_owned())
        .stack_size(32 * 1024 * 1024)
        .spawn(main_inner);
    let Ok(worker) = worker else {
        panic!("failed to spawn the crosscheck main thread");
    };
    if let Err(payload) = worker.join() {
        std::panic::resume_unwind(payload);
    }
}

fn le_u32(bytes: &[u8]) -> u32 {
    let mut word = [0_u8; 4];
    word.copy_from_slice(bytes);
    u32::from_le_bytes(word)
}

fn le_u64(bytes: &[u8]) -> u64 {
    let mut word = [0_u8; 8];
    word.copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

fn self_diff_rip(rip: Option<u64>) -> u64 {
    let Some(rip) = rip else {
        panic!("self-diff guest rip must be computed before self-diff runs");
    };
    rip
}

fn main_inner() {
    let mut cli = Cli::parse();
    if !cli.coverage_audit && !cli.coverage_audit_full {
        crosscheck::host::refuse_unsupported_host();
    }
    if cli.block_boundary_matrix {
        cli.cross86_self_diff = true;
    }
    let guest_mode = match cli.bits {
        32 => GuestMode::X86,
        64 => GuestMode::X86_64,
        _ => unreachable!("clap range restricts --bits"),
    };
    let disasm = build_disassembler(guest_mode);

    if let Some(path) = cli.replay_request.as_ref() {
        replay_request(path, &cli, guest_mode, &disasm);
        return;
    }
    if let Some(path) = cli.replay_corpus.as_ref() {
        replay_corpus(path, &cli, &disasm);
        return;
    }

    let use_self_diff_defaults = cli.cross86_self_diff
        && cli.preset.is_none()
        && !cli.memory
        && !cli.faults
        && !cli.x87_only
        && cli.min_insts == 1
        && cli.max_insts == 4;
    let (memory, faults, x87_only, min_insts, max_insts) = if cli.semantic_sweep {
        (true, true, false, 1, 1)
    } else {
        match cli.preset {
            Some(Preset::X87Single) => (true, false, true, 1, 1),
            Some(Preset::X87Multi) => (true, false, true, 3, 10),
            Some(Preset::X87Longrun) => (true, false, true, 1, 1),
            Some(Preset::LongrunGeneral) => (true, true, false, 3, 10),
            Some(Preset::StressGeneral) => (true, true, false, 3, 8),
            None if use_self_diff_defaults => (true, true, false, 6, 24),
            None => (
                cli.memory,
                cli.faults,
                cli.x87_only,
                cli.min_insts,
                cli.max_insts,
            ),
        }
    };

    if min_insts == 0 || min_insts > max_insts {
        eprintln!("error: expected 1 <= --min-insts <= --max-insts");
        std::process::exit(2);
    }
    let focused_simd_modes = usize::from(cli.legacy_simd_only) + usize::from(cli.avx_simd_only);
    if (cli.x87_only && focused_simd_modes != 0) || focused_simd_modes > 1 {
        eprintln!(
            "error: --x87-only, --legacy-simd-only, and --avx-simd-only are mutually exclusive"
        );
        std::process::exit(2);
    }

    // Continuous mode: override to infinite iterations with stress settings.
    let (memory, faults, min_insts, max_insts) = if cli.continuous {
        (true, true, min_insts.max(3), max_insts.max(8))
    } else {
        (memory, faults, min_insts, max_insts)
    };
    let iterations = if cli.semantic_sweep {
        0
    } else {
        cli.iterations
    };

    if cli.coverage_audit || cli.coverage_audit_full {
        let audit = crosscheck::coverage::audit(X86Features::all_known());
        let prefix_audit = crosscheck::coverage::audit_template_prefixes(X86Features::all_known());
        let report = if cli.coverage_audit_full {
            crosscheck::coverage::format_audit_with_limit(&audit, None)
        } else {
            crosscheck::coverage::format_audit(&audit)
        };
        print!("{report}");
        let prefix_report = if cli.coverage_audit_full {
            crosscheck::coverage::format_template_prefix_audit_with_limit(&prefix_audit, None)
        } else {
            crosscheck::coverage::format_template_prefix_audit(&prefix_audit)
        };
        print!("{prefix_report}");
        std::process::exit(
            if audit.generator_gap_count() == 0 && prefix_audit.gap_count() == 0 {
                0
            } else {
                1
            },
        );
    }

    let seed = cli.seed.unwrap_or_else(|| {
        let s = rand::random::<u64>();
        eprintln!("seed: {s}");
        s
    });
    let mut rng = StdRng::seed_from_u64(seed);

    // Set up reference runner.
    let mut ref_runner = build_reference_runner(&cli, guest_mode, false);
    if cli.semantic_sweep && ref_runner.is_none() {
        eprintln!("error: --semantic-sweep requires an x86 reference runner");
        std::process::exit(2);
    }
    let mut stats = Stats::default();
    let cross86_features = cross86_runtime_features();
    let ref_features = if cli.cross86_self_diff {
        cross86_features
    } else {
        ref_runner
            .as_ref()
            .map(|runner| runner.features(guest_mode))
            .unwrap_or_else(X86Features::all_known)
    };
    let available_features = ref_features & cross86_features;
    let ref_runtime = if cli.cross86_self_diff {
        crosscheck::probe::ReferenceRuntime::Unknown
    } else {
        ref_runner
            .as_ref()
            .map(|runner| runner.runtime(guest_mode))
            .unwrap_or(crosscheck::probe::ReferenceRuntime::Unknown)
    };
    let ref_unsupported_codes = if cli.cross86_self_diff {
        BTreeSet::new()
    } else {
        ref_runner
            .as_ref()
            .map(|runner| runner.unsupported_codes(guest_mode))
            .unwrap_or_default()
    };

    if cli.verbose {
        if cli.cross86_self_diff {
            eprintln!("oracle runtime: cross86 single-step");
            eprintln!("oracle features: {}", ref_features.display_names());
        } else {
            eprintln!("reference runtime: {}", ref_runtime.label());
            eprintln!("reference features: {}", ref_features.display_names());
        }
        eprintln!("cross86 features: {}", cross86_features.display_names());
        eprintln!("effective features: {}", available_features.display_names());
        if !ref_unsupported_codes.is_empty() {
            eprintln!("reference blacklist: {:?}", ref_unsupported_codes);
        }
    }

    let generate_options = generate::GenerateOptions {
        guest_mode,
        allow_memory: memory,
        allow_faults: faults,
        x87_only,
        min_insts,
        max_insts,
    };
    let audit_hits = cli.hit_audit || cli.semantic_sweep;
    let enable_coverage_prelude = audit_hits;
    let mut opcode_hits = BTreeMap::<Code, u64>::new();
    let mut instruction_form_hits = BTreeMap::<InstructionFormHit, u64>::new();
    let mut memory_shape_hits = BTreeMap::<MemoryShapeHit, u64>::new();
    let mut case_kind_hits = BTreeMap::<generate::CaseKind, u64>::new();
    let mut prelude_case_kind_hits = BTreeMap::<generate::CaseKind, u64>::new();
    let mut generated_case_kind_hits = BTreeMap::<generate::CaseKind, u64>::new();
    let mut dropped_coverage_codes = BTreeMap::<Code, u64>::new();
    let generatable_hit_audit = crosscheck::coverage::audit(available_features);
    let auditable_codes = generatable_hit_audit
        .covered
        .iter()
        .copied()
        .filter(|code| match guest_mode {
            GuestMode::X86_64 => code.op_code().mode64(),
            GuestMode::X86 => code.op_code().mode32(),
        })
        .filter(|&code| !filter::is_architecturally_invalid_encoding(code))
        .filter(|&code| {
            !(guest_mode == GuestMode::X86_64
                && filter::is_architecturally_invalid_in_long_mode(code))
        })
        .filter(|code| !ref_unsupported_codes.contains(code))
        .filter(|code| opcode_matches_filter(*code, cli.opcode_filter.as_deref()))
        .collect::<BTreeSet<_>>();
    // A requested opcode family is a focused generation campaign: do not dilute it
    // with unrelated random instructions between coverage-guided cases.
    let coverage_period = if cli.opcode_filter.is_some() {
        Some(1)
    } else {
        coverage_request_period(audit_hits, x87_only, cli.cross86_self_diff)
    };
    let mut coverage_queue = if coverage_period.is_none() && !audit_hits {
        VecDeque::new()
    } else {
        prioritized_coverage_codes(&auditable_codes, &instruction_form_hits, &mut rng)
    };

    // Phase 1: Generate all cases and run cross86.
    let effective_tso = match cli.tso_mode {
        Some(TsoModeArg::Relaxed) => TsoMode::Relaxed,
        Some(TsoModeArg::Acqrel) => TsoMode::AcqRel,
        Some(TsoModeArg::Barriered) => TsoMode::Barriered,
        None if cli.preset == Some(Preset::StressGeneral) || cli.continuous => TsoMode::AcqRel,
        None => TsoMode::Relaxed,
    };
    let effective_persistent =
        cli.persistent || cli.continuous || cli.preset == Some(Preset::StressGeneral);
    let runner_options = cross86_runner_options(&cli, effective_tso);
    let cross86_runner =
        crosscheck::cross86_runner::Cross86Runner::new_with_options(guest_mode, runner_options)
            .unwrap_or_else(|e| panic!("failed to initialize cross86 runner: {e}"));
    let cross86_stateful_runner = if cli.cross86_self_diff {
        Some(
            crosscheck::cross86_runner::Cross86Runner::new_with_options(guest_mode, runner_options)
                .unwrap_or_else(|e| panic!("failed to initialize stateful cross86 runner: {e}")),
        )
    } else {
        None
    };
    let boundary_runners = if cli.block_boundary_matrix {
        build_boundary_runners(guest_mode, runner_options)
    } else {
        Vec::new()
    };
    let allocation_runner = cli.allocator_cross_check.then(|| {
        Cross86Runner::new_with_options(
            guest_mode,
            Cross86RunnerOptions {
                register_constraints: ALLOCATION_STRESS_CONSTRAINTS,
                ..runner_options
            },
        )
        .unwrap_or_else(|e| panic!("failed to initialize constrained cross86 runner: {e}"))
    });

    let mut cases = Vec::new();
    let mut cross86_results = Vec::new();
    let mut cross86_warm_results = Vec::new();
    let mut cross86_stateful_results = Vec::new();
    let mut continuous_round = 0_u64;

    loop {
        // outer loop for --continuous; non-continuous breaks at the end
        cases.clear();
        cross86_results.clear();
        cross86_warm_results.clear();
        cross86_stateful_results.clear();

        let mut prelude_cases = Vec::new();
        if !x87_only {
            prelude_cases.extend(
                generate::deterministic_lowering_hazard_cases(&mut rng, guest_mode, memory, faults)
                    .into_iter()
                    .filter(|case| case_matches_opcode_filter(case, cli.opcode_filter.as_deref()))
                    .filter(|case| !case_contains_unsupported_code(case, &ref_unsupported_codes)),
            );
        }
        if !x87_only && opcode_filter_targets_fma(cli.opcode_filter.as_deref()) {
            prelude_cases.extend(
                generate::deterministic_fma_sequence_cases(&mut rng, guest_mode)
                    .into_iter()
                    .filter(|case| !case_contains_unsupported_code(case, &ref_unsupported_codes)),
            );
        }
        if !x87_only
            && available_features.contains(X86Features::AVX)
            && (cli.opcode_filter.is_none()
                || opcode_filter_targets_vpblendw(cli.opcode_filter.as_deref()))
        {
            prelude_cases.extend(
                generate::deterministic_vpblendw_cases(&mut rng, guest_mode, available_features)
                    .into_iter()
                    .filter(|case| !case_contains_unsupported_code(case, &ref_unsupported_codes)),
            );
        }
        if !x87_only
            && faults
            && cli
                .opcode_filter
                .as_deref()
                .is_none_or(|filter| filter.to_ascii_lowercase().contains("gather"))
        {
            prelude_cases.extend(
                generate::deterministic_gather_fault_cases(guest_mode, available_features)
                    .into_iter()
                    .filter(|case| !case_contains_unsupported_code(case, &ref_unsupported_codes)),
            );
        }
        if !x87_only {
            prelude_cases.extend(
                generate::deterministic_vector_immediate_cases(
                    &mut rng,
                    guest_mode,
                    available_features,
                    cli.opcode_filter.as_deref(),
                    audit_hits || cli.opcode_filter.is_some(),
                )
                .into_iter()
                .filter(|case| !case_contains_unsupported_code(case, &ref_unsupported_codes)),
            );
        }
        if enable_coverage_prelude {
            let prelude_codes = Code::values()
                .filter(|&code| backend_aarch64::introspection::is_supported_code(code))
                .filter(|code| match guest_mode {
                    GuestMode::X86_64 => code.op_code().mode64(),
                    GuestMode::X86 => code.op_code().mode32(),
                })
                .filter(|&code| !filter::is_architecturally_invalid_encoding(code))
                .filter(|&code| {
                    !(guest_mode == GuestMode::X86_64
                        && filter::is_architecturally_invalid_in_long_mode(code))
                })
                .filter(|code| opcode_matches_filter(*code, cli.opcode_filter.as_deref()))
                .collect::<Vec<_>>();
            if !x87_only && cli.opcode_filter.is_none() {
                prelude_cases.extend(
                    generate::deterministic_simd_exception_hazard_cases(
                        &mut rng,
                        guest_mode,
                        faults,
                        available_features,
                    )
                    .into_iter()
                    .filter(|case| !case_contains_unsupported_code(case, &ref_unsupported_codes)),
                );
                prelude_cases.extend(
                    generate::deterministic_lock_prefix_hazard_cases(&mut rng, guest_mode, faults)
                        .into_iter()
                        .filter(|case| {
                            !case_contains_unsupported_code(case, &ref_unsupported_codes)
                        }),
                );
            }
            prelude_cases.extend(
                generate::deterministic_single_cases_for_codes(
                    &mut rng,
                    guest_mode,
                    memory,
                    available_features,
                    prelude_codes,
                )
                .into_iter()
                .filter(|case| !case_contains_unsupported_code(case, &ref_unsupported_codes)),
            );
        }
        if !prelude_cases.is_empty() {
            if cli.verbose {
                eprintln!("prelude cases: {}", prelude_cases.len());
            }
            let prelude_total = prelude_cases.len();
            let prelude_progress = progress_step(prelude_total as u64);
            for (prelude_idx, case) in prelude_cases.into_iter().enumerate() {
                if !cli.verbose && prelude_idx as u64 % prelude_progress == 0 {
                    emit_progress("prelude", prelude_idx as u64, prelude_total as u64);
                }
                let mut case = case;
                let display_index = cases.len();

                if let Some(runner) = ref_runner.as_ref() {
                    generate::canonicalize_request_arch_state(&mut case.request);
                    runner.canonicalize_request(&mut case.request);
                    generate::canonicalize_request_arch_state(&mut case.request);
                } else {
                    generate::canonicalize_request_arch_state(&mut case.request);
                }

                if cli.verbose {
                    eprintln!(
                        "[{display_index}] {kind:?} {inst}  ({len} bytes)",
                        kind = case.kind,
                        inst = fmt_inst(&disasm, &case),
                        len = case.request.code_len,
                    );
                    eprintln!(
                        "  req: rax={:#x} rcx={:#x} rsi={:#x} rdi={:#x} rsp={:#x} rbp={:#x} rflags={:#x} mem_base={:#x} mem_len={} mem_layout={:?} sigtrap={:?} starts={:?}",
                        case.request.gpr[0],
                        case.request.gpr[1],
                        case.request.gpr[6],
                        case.request.gpr[7],
                        case.request.gpr[4],
                        case.request.gpr[5],
                        case.request.rflags,
                        case.request.mem_base,
                        case.request.mem_len,
                        case.request.mem_layout,
                        case.request
                            .guest_sigtrap_ends
                            .iter()
                            .take(case.request.code_len as usize)
                            .copied()
                            .collect::<Vec<_>>(),
                        case.request
                            .instruction_starts
                            .iter()
                            .take(case.request.code_len as usize)
                            .copied()
                            .collect::<Vec<_>>()
                    );
                }

                let self_diff_guest_rip = if cli.cross86_self_diff {
                    Some(stateful_guest_rip(case.request.guest_mode, display_index))
                } else {
                    None
                };
                let invalidate_cache = !effective_persistent;
                update_active_request_artifact(&cli, seed, display_index, "cross86", &case);
                match if let Some(guest_rip) = self_diff_guest_rip {
                    cross86_runner.run_with_mode_at_guest_rip_and_cache_invalidation(
                        &case.request,
                        Cross86ExecutionMode::Normal,
                        guest_rip,
                        invalidate_cache,
                    )
                } else {
                    cross86_runner.run_with_mode_and_cache_invalidation(
                        &case.request,
                        Cross86ExecutionMode::Normal,
                        invalidate_cache,
                    )
                } {
                    Ok(resp) => {
                        *case_kind_hits.entry(case.kind).or_default() += 1;
                        *prelude_case_kind_hits.entry(case.kind).or_default() += 1;
                        record_case_opcode_hits(&case, &mut opcode_hits);
                        record_case_instruction_form_hits(&case, &mut instruction_form_hits);
                        record_case_memory_shape_hits(&case, &mut memory_shape_hits);
                        let invariant_violations = invariants::check(&case, &resp);
                        if invariant_violations.is_empty() {
                            let mut discard_case = false;
                            let warm_resp = if cli.cross86_self_diff {
                                update_active_request_artifact(
                                    &cli,
                                    seed,
                                    display_index,
                                    "cross86-warm",
                                    &case,
                                );
                                match cross86_runner
                                    .run_with_mode_at_guest_rip_and_cache_invalidation(
                                        &case.request,
                                        Cross86ExecutionMode::Normal,
                                        self_diff_rip(self_diff_guest_rip),
                                        false,
                                    ) {
                                    Ok(warm_resp) => {
                                        let warm_invariant_violations =
                                            invariants::check(&case, &warm_resp);
                                        if warm_invariant_violations.is_empty() {
                                            Some(warm_resp)
                                        } else {
                                            eprintln!(
                                                "WARM INVARIANT [{display_index}] {kind:?} {inst}  seed={seed}",
                                                kind = case.kind,
                                                inst = fmt_inst(&disasm, &case),
                                            );
                                            for violation in &warm_invariant_violations {
                                                eprintln!("  {violation}");
                                            }
                                            print_request_state(&disasm, &case.request);
                                            save_failure_artifacts(
                                                &cli,
                                                seed,
                                                display_index,
                                                "warm-invariant",
                                                &case,
                                                &format_invariant_report(
                                                    &warm_invariant_violations,
                                                ),
                                            );
                                            stats.mismatches += 1;
                                            discard_case = true;
                                            None
                                        }
                                    }
                                    Err(e) => {
                                        if cli.verbose {
                                            eprintln!("  warm error: {e}");
                                        }
                                        save_failure_artifacts(
                                            &cli,
                                            seed,
                                            display_index,
                                            "warm-error",
                                            &case,
                                            &format!("cross86 warm error: {e}"),
                                        );
                                        stats.warm_errors += 1;
                                        discard_case = true;
                                        None
                                    }
                                }
                            } else {
                                None
                            };
                            let stateful_resp = if cli.cross86_self_diff {
                                let Some(stateful_runner) = cross86_stateful_runner.as_ref() else {
                                    panic!("stateful runner must be initialized for self-diff");
                                };
                                update_active_request_artifact(
                                    &cli,
                                    seed,
                                    display_index,
                                    "cross86-stateful",
                                    &case,
                                );
                                match stateful_runner
                                    .run_with_mode_at_guest_rip_and_cache_invalidation(
                                        &case.request,
                                        Cross86ExecutionMode::Normal,
                                        self_diff_rip(self_diff_guest_rip),
                                        false,
                                    ) {
                                    Ok(stateful_resp) => {
                                        let stateful_invariant_violations =
                                            invariants::check(&case, &stateful_resp);
                                        if stateful_invariant_violations.is_empty() {
                                            Some(stateful_resp)
                                        } else {
                                            eprintln!(
                                                "STATEFUL INVARIANT [{display_index}] {kind:?} {inst}  seed={seed}",
                                                kind = case.kind,
                                                inst = fmt_inst(&disasm, &case),
                                            );
                                            for violation in &stateful_invariant_violations {
                                                eprintln!("  {violation}");
                                            }
                                            print_request_state(&disasm, &case.request);
                                            save_failure_artifacts(
                                                &cli,
                                                seed,
                                                display_index,
                                                "stateful-invariant",
                                                &case,
                                                &format_invariant_report(
                                                    &stateful_invariant_violations,
                                                ),
                                            );
                                            stats.mismatches += 1;
                                            discard_case = true;
                                            None
                                        }
                                    }
                                    Err(e) => {
                                        if cli.verbose {
                                            eprintln!("  stateful error: {e}");
                                        }
                                        save_failure_artifacts(
                                            &cli,
                                            seed,
                                            display_index,
                                            "stateful-error",
                                            &case,
                                            &format!("cross86 stateful error: {e}"),
                                        );
                                        stats.stateful_errors += 1;
                                        discard_case = true;
                                        None
                                    }
                                }
                            } else {
                                None
                            };

                            if discard_case {
                                cases.push(None);
                                cross86_results.push(None);
                                cross86_warm_results.push(None);
                                cross86_stateful_results.push(None);
                            } else {
                                cross86_results.push(Some(resp));
                                cross86_warm_results.push(warm_resp);
                                cross86_stateful_results.push(stateful_resp);
                                cases.push(Some(case));
                            }
                        } else {
                            eprintln!(
                                "INVARIANT [{display_index}] {kind:?} {inst}  seed={seed}",
                                kind = case.kind,
                                inst = fmt_inst(&disasm, &case),
                            );
                            for violation in &invariant_violations {
                                eprintln!("  {violation}");
                            }
                            print_request_state(&disasm, &case.request);
                            save_failure_artifacts(
                                &cli,
                                seed,
                                display_index,
                                "invariant",
                                &case,
                                &format_invariant_report(&invariant_violations),
                            );
                            stats.mismatches += 1;
                            cases.push(None);
                            cross86_results.push(None);
                            cross86_warm_results.push(None);
                            cross86_stateful_results.push(None);
                        }
                    }
                    Err(e) => {
                        eprintln!(
                            "CROSS86 ERROR [{display_index}] {kind:?} {inst}  seed={seed}",
                            kind = case.kind,
                            inst = fmt_inst(&disasm, &case),
                        );
                        eprintln!("  error: {e}");
                        print_request_state(&disasm, &case.request);
                        save_failure_artifacts(
                            &cli,
                            seed,
                            display_index,
                            "cross86-error",
                            &case,
                            &format!("cross86 error: {e}"),
                        );
                        stats.cross86_errors += 1;
                        cases.push(None);
                        cross86_results.push(None);
                        cross86_warm_results.push(None);
                        cross86_stateful_results.push(None);
                    }
                }
            }
        }

        let progress_interval = progress_step(iterations);
        let phase1_start = Instant::now();
        for iter_idx in 0..iterations {
            if !cli.verbose && iter_idx % progress_interval == 0 {
                emit_progress("cross86", iter_idx, iterations);
            }
            let mut generated = None;
            for _ in 0..64 {
                let force_hit_audit_coverage = should_force_hit_audit_coverage(
                    cli.hit_audit,
                    guest_mode,
                    &auditable_codes,
                    &opcode_hits,
                    &instruction_form_hits,
                    &memory_shape_hits,
                );
                let requested_coverage_code = if should_schedule_coverage_request(
                    coverage_period,
                    iter_idx,
                    cli.hit_audit,
                    guest_mode,
                    &auditable_codes,
                    &opcode_hits,
                    &instruction_form_hits,
                    &memory_shape_hits,
                ) {
                    if coverage_queue.is_empty()
                        && (coverage_period.is_some() || force_hit_audit_coverage)
                    {
                        coverage_queue = prioritized_coverage_codes(
                            &auditable_codes,
                            &instruction_form_hits,
                            &mut rng,
                        );
                    }
                    coverage_queue.pop_front()
                } else {
                    None
                };
                let case = if let Some(code) = requested_coverage_code {
                    let generated_case = generate::coverage_guided_case_for_code(
                        &mut rng,
                        generate_options,
                        available_features,
                        code,
                    );
                    if generated_case.is_none() {
                        *dropped_coverage_codes.entry(code).or_default() += 1;
                    }
                    generated_case
                } else {
                    if cli.legacy_simd_only {
                        generate::generate_legacy_simd_case(
                            &mut rng,
                            generate_options,
                            available_features,
                        )
                    } else if cli.avx_simd_only {
                        generate::generate_avx_simd_case(
                            &mut rng,
                            generate_options,
                            available_features,
                        )
                    } else {
                        generate::generate_case(&mut rng, generate_options, available_features)
                    }
                };
                let Some(case) = case else {
                    continue;
                };
                if case_contains_unsupported_code(&case, &ref_unsupported_codes) {
                    if let Some(code) = requested_coverage_code {
                        *dropped_coverage_codes.entry(code).or_default() += 1;
                    }
                    continue;
                }
                generated = Some(case);
                break;
            }
            let Some(mut case) = generated else {
                stats.gen_failures += 1;
                cases.push(None);
                cross86_results.push(None);
                cross86_warm_results.push(None);
                cross86_stateful_results.push(None);
                continue;
            };

            let display_index = cases.len();
            if let Some(runner) = ref_runner.as_ref() {
                generate::canonicalize_request_arch_state(&mut case.request);
                runner.canonicalize_request(&mut case.request);
                generate::canonicalize_request_arch_state(&mut case.request);
            } else {
                generate::canonicalize_request_arch_state(&mut case.request);
            }

            if cli.verbose {
                eprintln!(
                    "[{display_index}] {kind:?} {inst}  ({len} bytes)",
                    kind = case.kind,
                    inst = fmt_inst(&disasm, &case),
                    len = case.request.code_len,
                );
                eprintln!(
                    "  req: rax={:#x} rcx={:#x} rsi={:#x} rdi={:#x} rsp={:#x} rbp={:#x} rflags={:#x} mem_base={:#x} mem_len={} mem_layout={:?} sigtrap={:?} starts={:?}",
                    case.request.gpr[0],
                    case.request.gpr[1],
                    case.request.gpr[6],
                    case.request.gpr[7],
                    case.request.gpr[4],
                    case.request.gpr[5],
                    case.request.rflags,
                    case.request.mem_base,
                    case.request.mem_len,
                    case.request.mem_layout,
                    case.request
                        .guest_sigtrap_ends
                        .iter()
                        .take(case.request.code_len as usize)
                        .copied()
                        .collect::<Vec<_>>(),
                    case.request
                        .instruction_starts
                        .iter()
                        .take(case.request.code_len as usize)
                        .copied()
                        .collect::<Vec<_>>()
                );
            }

            let self_diff_guest_rip = if cli.cross86_self_diff {
                Some(stateful_guest_rip(case.request.guest_mode, display_index))
            } else {
                None
            };
            let invalidate_cache = !cli.persistent;
            update_active_request_artifact(&cli, seed, display_index, "cross86", &case);
            match if let Some(guest_rip) = self_diff_guest_rip {
                cross86_runner.run_with_mode_at_guest_rip_and_cache_invalidation(
                    &case.request,
                    Cross86ExecutionMode::Normal,
                    guest_rip,
                    invalidate_cache,
                )
            } else {
                cross86_runner.run_with_mode_and_cache_invalidation(
                    &case.request,
                    Cross86ExecutionMode::Normal,
                    invalidate_cache,
                )
            } {
                Ok(resp) => {
                    *case_kind_hits.entry(case.kind).or_default() += 1;
                    *generated_case_kind_hits.entry(case.kind).or_default() += 1;
                    record_case_opcode_hits(&case, &mut opcode_hits);
                    record_case_instruction_form_hits(&case, &mut instruction_form_hits);
                    record_case_memory_shape_hits(&case, &mut memory_shape_hits);
                    let invariant_violations = invariants::check(&case, &resp);
                    if invariant_violations.is_empty() {
                        let mut discard_case = false;
                        let warm_resp = if cli.cross86_self_diff {
                            update_active_request_artifact(
                                &cli,
                                seed,
                                display_index,
                                "cross86-warm",
                                &case,
                            );
                            match cross86_runner.run_with_mode_at_guest_rip_and_cache_invalidation(
                                &case.request,
                                Cross86ExecutionMode::Normal,
                                self_diff_rip(self_diff_guest_rip),
                                false,
                            ) {
                                Ok(warm_resp) => {
                                    let warm_invariant_violations =
                                        invariants::check(&case, &warm_resp);
                                    if warm_invariant_violations.is_empty() {
                                        Some(warm_resp)
                                    } else {
                                        eprintln!(
                                            "WARM INVARIANT [{display_index}] {kind:?} {inst}  seed={seed}",
                                            kind = case.kind,
                                            inst = fmt_inst(&disasm, &case),
                                        );
                                        for violation in &warm_invariant_violations {
                                            eprintln!("  {violation}");
                                        }
                                        print_request_state(&disasm, &case.request);
                                        save_failure_artifacts(
                                            &cli,
                                            seed,
                                            display_index,
                                            "warm-invariant",
                                            &case,
                                            &format_invariant_report(&warm_invariant_violations),
                                        );
                                        stats.mismatches += 1;
                                        discard_case = true;
                                        None
                                    }
                                }
                                Err(e) => {
                                    if cli.verbose {
                                        eprintln!("  warm error: {e}");
                                    }
                                    save_failure_artifacts(
                                        &cli,
                                        seed,
                                        display_index,
                                        "warm-error",
                                        &case,
                                        &format!("cross86 warm error: {e}"),
                                    );
                                    stats.warm_errors += 1;
                                    discard_case = true;
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        let stateful_resp = if cli.cross86_self_diff {
                            let Some(stateful_runner) = cross86_stateful_runner.as_ref() else {
                                panic!("stateful runner must be initialized for self-diff");
                            };
                            update_active_request_artifact(
                                &cli,
                                seed,
                                display_index,
                                "cross86-stateful",
                                &case,
                            );
                            match stateful_runner.run_with_mode_at_guest_rip_and_cache_invalidation(
                                &case.request,
                                Cross86ExecutionMode::Normal,
                                self_diff_rip(self_diff_guest_rip),
                                false,
                            ) {
                                Ok(stateful_resp) => {
                                    let stateful_invariant_violations =
                                        invariants::check(&case, &stateful_resp);
                                    if stateful_invariant_violations.is_empty() {
                                        Some(stateful_resp)
                                    } else {
                                        eprintln!(
                                            "STATEFUL INVARIANT [{display_index}] {kind:?} {inst}  seed={seed}",
                                            kind = case.kind,
                                            inst = fmt_inst(&disasm, &case),
                                        );
                                        for violation in &stateful_invariant_violations {
                                            eprintln!("  {violation}");
                                        }
                                        print_request_state(&disasm, &case.request);
                                        save_failure_artifacts(
                                            &cli,
                                            seed,
                                            display_index,
                                            "stateful-invariant",
                                            &case,
                                            &format_invariant_report(
                                                &stateful_invariant_violations,
                                            ),
                                        );
                                        stats.mismatches += 1;
                                        discard_case = true;
                                        None
                                    }
                                }
                                Err(e) => {
                                    if cli.verbose {
                                        eprintln!("  stateful error: {e}");
                                    }
                                    save_failure_artifacts(
                                        &cli,
                                        seed,
                                        display_index,
                                        "stateful-error",
                                        &case,
                                        &format!("cross86 stateful error: {e}"),
                                    );
                                    stats.stateful_errors += 1;
                                    discard_case = true;
                                    None
                                }
                            }
                        } else {
                            None
                        };

                        if discard_case {
                            cases.push(None);
                            cross86_results.push(None);
                            cross86_warm_results.push(None);
                            cross86_stateful_results.push(None);
                        } else {
                            cross86_results.push(Some(resp));
                            cross86_warm_results.push(warm_resp);
                            cross86_stateful_results.push(stateful_resp);
                            cases.push(Some(case));
                        }
                    } else {
                        eprintln!(
                            "INVARIANT [{display_index}] {kind:?} {inst}  seed={seed}",
                            kind = case.kind,
                            inst = fmt_inst(&disasm, &case),
                        );
                        for violation in &invariant_violations {
                            eprintln!("  {violation}");
                        }
                        print_request_state(&disasm, &case.request);
                        save_failure_artifacts(
                            &cli,
                            seed,
                            display_index,
                            "invariant",
                            &case,
                            &format_invariant_report(&invariant_violations),
                        );
                        stats.mismatches += 1;
                        cases.push(None);
                        cross86_results.push(None);
                        cross86_warm_results.push(None);
                        cross86_stateful_results.push(None);
                    }
                }
                Err(e) => {
                    eprintln!(
                        "CROSS86 ERROR [{display_index}] {kind:?} {inst}  seed={seed}",
                        kind = case.kind,
                        inst = fmt_inst(&disasm, &case),
                    );
                    eprintln!("  error: {e}");
                    print_request_state(&disasm, &case.request);
                    save_failure_artifacts(
                        &cli,
                        seed,
                        display_index,
                        "cross86-error",
                        &case,
                        &format!("cross86 error: {e}"),
                    );
                    stats.cross86_errors += 1;
                    cases.push(None);
                    cross86_results.push(None);
                    cross86_warm_results.push(None);
                    cross86_stateful_results.push(None);
                }
            }

            // Periodic summary in continuous mode.
            if cli.continuous && (iter_idx + 1) % 1000 == 0 {
                eprint!("\r\x1b[2K");
                eprintln!(
                    "[continuous] iter={}, passed={}, mismatches={}, cross86_errors={}, gen_failures={}",
                    iter_idx + 1,
                    stats.passed,
                    stats.mismatches,
                    stats.cross86_errors,
                    stats.gen_failures,
                );
            }
        }

        let phase1_elapsed = phase1_start.elapsed();
        if !cli.verbose {
            let _ = write!(
                std::io::stderr(),
                "\r\x1b[2K  cross86: {total}/{total} done\n",
                total = iterations,
            );
        }

        if let Some(runner) = allocation_runner.as_ref() {
            cross_check_allocation(
                &cli,
                seed,
                &cases,
                &cross86_results,
                runner,
                &disasm,
                &mut stats,
            );
        }

        // Phase 2: Run reference (batched for remote runners).
        if cli.cross86_self_diff {
            let self_diff_total = cases
                .iter()
                .zip(cross86_results.iter())
                .filter(|(case, resp)| case.is_some() && resp.is_some())
                .count() as u64;
            let self_diff_step = progress_step(self_diff_total);
            let mut self_diff_index = 0_u64;

            for (orig_idx, case) in cases.iter().enumerate() {
                let (Some(case), Some(normal_resp)) = (case, &cross86_results[orig_idx]) else {
                    continue;
                };
                let self_diff_guest_rip = stateful_guest_rip(case.request.guest_mode, orig_idx);
                if cli.verbose || self_diff_index % self_diff_step == 0 {
                    emit_progress("single-step", self_diff_index, self_diff_total);
                }
                self_diff_index += 1;

                let mut case_passed = true;

                if let Some(stateful_resp) = cross86_stateful_results[orig_idx].as_ref() {
                    let mut cold_resp = normal_resp.clone();
                    let mut stateful_resp = stateful_resp.clone();
                    canonicalize_x87_busy_bit_for_case(case, &mut cold_resp);
                    canonicalize_x87_busy_bit_for_case(case, &mut stateful_resp);
                    let stateful_mismatches = compare::compare(
                        case.request.guest_mode,
                        &cold_resp,
                        &stateful_resp,
                        case.undefined_flags_mask,
                        case.fault_undefined_flags_mask,
                        case.request.mem_len as usize,
                    );
                    if !stateful_mismatches.is_empty() {
                        case_passed = false;
                        stats.mismatches += 1;
                        eprintln!(
                            "STATEFUL MISMATCH [{orig_idx}] {inst}  seed={seed}",
                            inst = fmt_inst(&disasm, case),
                        );
                        for mismatch in &stateful_mismatches {
                            eprintln!("  {mismatch}");
                        }
                        print_request_state(&disasm, &case.request);
                        save_failure_artifacts(
                            &cli,
                            seed,
                            orig_idx,
                            "stateful-mismatch",
                            case,
                            &format_mismatch_report(&stateful_mismatches),
                        );
                    }
                }

                if let Some(warm_resp) = cross86_warm_results[orig_idx].as_ref() {
                    let mut cold_resp = normal_resp.clone();
                    let mut warm_resp = warm_resp.clone();
                    canonicalize_x87_busy_bit_for_case(case, &mut cold_resp);
                    canonicalize_x87_busy_bit_for_case(case, &mut warm_resp);
                    let warm_mismatches = compare::compare(
                        case.request.guest_mode,
                        &cold_resp,
                        &warm_resp,
                        case.undefined_flags_mask,
                        case.fault_undefined_flags_mask,
                        case.request.mem_len as usize,
                    );
                    if !warm_mismatches.is_empty() {
                        case_passed = false;
                        stats.mismatches += 1;
                        eprintln!(
                            "CACHE MISMATCH [{orig_idx}] {inst}  seed={seed}",
                            inst = fmt_inst(&disasm, case),
                        );
                        for mismatch in &warm_mismatches {
                            eprintln!("  {mismatch}");
                        }
                        print_request_state(&disasm, &case.request);
                        save_failure_artifacts(
                            &cli,
                            seed,
                            orig_idx,
                            "cache-mismatch",
                            case,
                            &format_mismatch_report(&warm_mismatches),
                        );
                    }
                }

                for (config, runner) in &boundary_runners {
                    let phase = format!(
                        "boundary-i{}-b{}-link{}",
                        config.instruction_limit,
                        config.block_limit,
                        u8::from(config.block_link_enabled),
                    );
                    update_active_request_artifact(&cli, seed, orig_idx, &phase, case);
                    match runner.run_with_mode_at_guest_rip_and_cache_invalidation(
                        &case.request,
                        Cross86ExecutionMode::Normal,
                        self_diff_guest_rip,
                        true,
                    ) {
                        Ok(mut boundary_resp) => {
                            let mut normal_resp = normal_resp.clone();
                            canonicalize_x87_busy_bit_for_case(case, &mut normal_resp);
                            canonicalize_x87_busy_bit_for_case(case, &mut boundary_resp);
                            canonicalize_boundary_response(&mut normal_resp);
                            canonicalize_boundary_response(&mut boundary_resp);
                            let mismatches = compare::compare(
                                case.request.guest_mode,
                                &normal_resp,
                                &boundary_resp,
                                case.undefined_flags_mask,
                                case.fault_undefined_flags_mask,
                                case.request.mem_len as usize,
                            );
                            if !mismatches.is_empty() {
                                case_passed = false;
                                stats.mismatches += 1;
                                eprintln!(
                                    "BOUNDARY MISMATCH [{orig_idx}] {inst}  seed={seed}  instruction_limit={} block_limit={} link={}",
                                    config.instruction_limit,
                                    config.block_limit,
                                    config.block_link_enabled,
                                    inst = fmt_inst(&disasm, case),
                                );
                                for mismatch in &mismatches {
                                    eprintln!("  {mismatch}");
                                }
                                print_request_state(&disasm, &case.request);
                                save_failure_artifacts(
                                    &cli,
                                    seed,
                                    orig_idx,
                                    &phase,
                                    case,
                                    &format!(
                                        "instruction_limit={} block_limit={} link={}\n{}",
                                        config.instruction_limit,
                                        config.block_limit,
                                        config.block_link_enabled,
                                        format_mismatch_report(&mismatches),
                                    ),
                                );
                            }
                        }
                        Err(error) => {
                            case_passed = false;
                            stats.cross86_errors += 1;
                            if cli.verbose {
                                eprintln!(
                                    "  boundary error (instruction_limit={} block_limit={} link={}): {error}",
                                    config.instruction_limit,
                                    config.block_limit,
                                    config.block_link_enabled,
                                );
                            }
                            save_failure_artifacts(
                                &cli,
                                seed,
                                orig_idx,
                                &phase,
                                case,
                                &format!(
                                    "instruction_limit={} block_limit={} link={}\ncross86 boundary error: {error}",
                                    config.instruction_limit,
                                    config.block_limit,
                                    config.block_link_enabled,
                                ),
                            );
                        }
                    }
                }

                for prefix_budget in prefix_single_step_budgets(&case.request) {
                    let phase = format!("prefix-step-{prefix_budget}");
                    update_active_request_artifact(&cli, seed, orig_idx, &phase, case);
                    match cross86_runner.run_with_mode_at_guest_rip_and_cache_invalidation(
                        &case.request,
                        Cross86ExecutionMode::PrefixSingleStep {
                            steps: prefix_budget,
                        },
                        self_diff_guest_rip,
                        true,
                    ) {
                        Ok(mut prefix_resp) => {
                            let mut normal_resp = normal_resp.clone();
                            canonicalize_x87_busy_bit_for_case(case, &mut normal_resp);
                            canonicalize_x87_busy_bit_for_case(case, &mut prefix_resp);
                            let prefix_mismatches = compare::compare(
                                case.request.guest_mode,
                                &normal_resp,
                                &prefix_resp,
                                case.undefined_flags_mask,
                                case.fault_undefined_flags_mask,
                                case.request.mem_len as usize,
                            );
                            if !prefix_mismatches.is_empty() {
                                case_passed = false;
                                stats.mismatches += 1;
                                eprintln!(
                                    "PREFIX-STEP MISMATCH [{orig_idx}] {inst}  seed={seed}  step_budget={prefix_budget}",
                                    inst = fmt_inst(&disasm, case),
                                );
                                for mismatch in &prefix_mismatches {
                                    eprintln!("  {mismatch}");
                                }
                                print_request_state(&disasm, &case.request);
                                save_failure_artifacts(
                                    &cli,
                                    seed,
                                    orig_idx,
                                    "prefix-step-mismatch",
                                    case,
                                    &format!(
                                        "step_budget={prefix_budget}\n{}",
                                        format_mismatch_report(&prefix_mismatches)
                                    ),
                                );
                            }
                        }
                        Err(e) => {
                            case_passed = false;
                            if cli.verbose {
                                eprintln!("  prefix-step error (budget={prefix_budget}): {e}");
                            }
                            save_failure_artifacts(
                                &cli,
                                seed,
                                orig_idx,
                                "prefix-step-error",
                                case,
                                &format!(
                                    "step_budget={prefix_budget}\ncross86 prefix-step error: {e}"
                                ),
                            );
                            stats.prefix_errors += 1;
                        }
                    }
                }

                update_active_request_artifact(&cli, seed, orig_idx, "single-step", case);
                match cross86_runner.run_with_mode_at_guest_rip_and_cache_invalidation(
                    &case.request,
                    Cross86ExecutionMode::SingleStep,
                    self_diff_guest_rip,
                    true,
                ) {
                    Ok(mut step_resp) => {
                        let mut normal_resp = normal_resp.clone();
                        canonicalize_x87_busy_bit_for_case(case, &mut normal_resp);
                        canonicalize_x87_busy_bit_for_case(case, &mut step_resp);
                        let mismatches = compare::compare(
                            case.request.guest_mode,
                            &normal_resp,
                            &step_resp,
                            case.undefined_flags_mask,
                            case.fault_undefined_flags_mask,
                            case.request.mem_len as usize,
                        );
                        if mismatches.is_empty() {
                            if case_passed {
                                stats.passed += 1;
                            }
                        } else {
                            stats.mismatches += 1;
                            eprintln!(
                                "SELF-DIFF MISMATCH [{orig_idx}] {inst}  seed={seed}",
                                inst = fmt_inst(&disasm, case),
                            );
                            for mismatch in &mismatches {
                                eprintln!("  {mismatch}");
                            }
                            print_request_state(&disasm, &case.request);
                            save_failure_artifacts(
                                &cli,
                                seed,
                                orig_idx,
                                "self-diff-mismatch",
                                case,
                                &format_mismatch_report(&mismatches),
                            );
                        }
                    }
                    Err(e) => {
                        if cli.verbose {
                            eprintln!("  single-step error: {e}");
                        }
                        save_failure_artifacts(
                            &cli,
                            seed,
                            orig_idx,
                            "single-step-error",
                            case,
                            &format!("cross86 single-step error: {e}"),
                        );
                        stats.ref_errors += 1;
                    }
                }

                if should_stop_on_first_failure(&cli, &stats) {
                    break;
                }
            }
        } else if ref_runner.is_some() {
            // Collect requests that need reference execution.
            let mut ref_indices = Vec::new();
            let mut ref_requests = Vec::new();
            for (i, case) in cases.iter().enumerate() {
                if let (Some(c), Some(_)) = (case, &cross86_results[i]) {
                    ref_indices.push(i);
                    ref_requests.push(c.request.clone());
                }
            }

            let ref_total = ref_indices.len() as u64;
            let ref_step = progress_step(ref_total);

            let verbose = cli.verbose;
            let reference_jobs = cli.reference_jobs.max(1);

            // Build the extra parallel reference connections up front (outside
            // the timed region) so the [perf] measurement below reflects only
            // reference execution, matching the N=1 path which reuses a
            // pre-built runner. Each extra runner uses a dedicated SSH
            // connection so the sessions don't serialize on one control master.
            let mut extra_runners: Vec<Box<dyn ReferenceRunner + Send>> = Vec::new();
            if reference_jobs > 1 {
                let want_jobs = reference_jobs.min(ref_requests.len().max(1));
                while extra_runners.len() + 1 < want_jobs {
                    match build_reference_runner(&cli, guest_mode, true) {
                        Some(runner) => extra_runners.push(runner),
                        None => break,
                    }
                }
            }

            let ref_batch_start = Instant::now();
            let all_ref_results: Vec<Result<TestResponse, RunError>> = if reference_jobs <= 1 {
                // Original serial path: a single reference connection, in order.
                let runner = ref_runner.as_mut().unwrap();
                let mut on_reference_request = |batch_idx: usize, _request: &TestRequest| {
                    let orig_idx = ref_indices[batch_idx];
                    if cli.verbose || batch_idx as u64 % ref_step == 0 {
                        emit_progress("reference", batch_idx as u64, ref_total);
                    }
                    if let Some(case) = cases[orig_idx].as_ref() {
                        update_active_request_artifact(&cli, seed, orig_idx, "reference", case);
                    }
                };
                runner.run_batch_with_progress(&ref_requests, &mut on_reference_request)
            } else {
                // Parallel path: fan the batch out across `reference_jobs`
                // independent reference connections (each its own SSH harness),
                // then concatenate chunk results in input order so the
                // comparison loop below observes responses exactly as the
                // serial path would. `extra_runners` was built above.
                let num_jobs = (1 + extra_runners.len()).min(ref_requests.len().max(1));
                let chunk_len = ((ref_requests.len() + num_jobs - 1) / num_jobs).max(1);
                let chunks: Vec<&[TestRequest]> = ref_requests.chunks(chunk_len).collect();
                // Shared completion counter so progress reflects every worker.
                let completed = AtomicUsize::new(0);
                // Borrow so each `move` worker closure copies the reference
                // rather than trying to move the atomic itself.
                let completed = &completed;
                let first_runner = ref_runner.as_mut().unwrap();

                thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for (i, mut runner) in extra_runners.into_iter().enumerate() {
                        let chunk_idx = i + 1;
                        if chunk_idx >= chunks.len() {
                            break;
                        }
                        let chunk = chunks[chunk_idx];
                        handles.push(
                            thread::Builder::new()
                                .name(format!("crosscheck-reference-{chunk_idx}"))
                                .stack_size(16 * 1024 * 1024)
                                .spawn_scoped(scope, move || {
                                    let mut on_request = |_: usize, _: &TestRequest| {
                                        let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                                        if verbose || done as u64 % ref_step == 0 {
                                            emit_progress("reference", done as u64, ref_total);
                                        }
                                    };
                                    runner.run_batch_with_progress(chunk, &mut on_request)
                                })
                                .expect("failed to spawn reference worker"),
                        );
                    }
                    // Chunk 0 runs on the main thread while the workers run, which
                    // also keeps `first_runner` alive for later canonicalization.
                    let mut on_request = |_: usize, _: &TestRequest| {
                        let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                        if verbose || done as u64 % ref_step == 0 {
                            emit_progress("reference", done as u64, ref_total);
                        }
                    };
                    let mut results = if chunks.is_empty() {
                        Vec::new()
                    } else {
                        first_runner.run_batch_with_progress(chunks[0], &mut on_request)
                    };
                    for handle in handles {
                        let chunk_results =
                            handle.join().expect("reference worker thread panicked");
                        results.extend(chunk_results);
                    }
                    results
                })
            };
            let ref_batch_elapsed = ref_batch_start.elapsed();
            eprintln!(
                "[perf] iters={} phase1(gen+cross86)={:.2?} ({:.1}/s)  ref_batch={:.2?} ({:.1}/s)  ref_cases={}",
                iterations,
                phase1_elapsed,
                iterations as f64 / phase1_elapsed.as_secs_f64().max(1e-9),
                ref_batch_elapsed,
                ref_total as f64 / ref_batch_elapsed.as_secs_f64().max(1e-9),
                ref_total,
            );
            // Runner used to canonicalize responses after the batch. All parallel
            // runners share the same config, so the first one is representative.
            let canon_runner: &dyn ReferenceRunner = &**ref_runner.as_ref().unwrap();
            let mut ref_results = all_ref_results.into_iter();
            let mut stopped_reference_early = false;

            for &orig_idx in &ref_indices {
                let Some(case) = cases[orig_idx].as_ref() else {
                    panic!("case {orig_idx} missing for the reference batch");
                };
                let Some(cross86_resp) = cross86_results[orig_idx].as_ref() else {
                    panic!("cross86 response {orig_idx} missing for the reference batch");
                };

                match ref_results.next().unwrap_or_else(|| {
                    Err(crosscheck::reference::RunError::NotAvailable(
                        "reference batch returned too few results".to_owned(),
                    ))
                }) {
                    Ok(ref_resp) => {
                        let mut cross86_resp = cross86_resp.clone();
                        let mut ref_resp = ref_resp;
                        canon_runner
                            .canonicalize_response(case.request.guest_mode, &mut cross86_resp);
                        canon_runner.canonicalize_response(case.request.guest_mode, &mut ref_resp);
                        canonicalize_x87_busy_bit_for_case(case, &mut cross86_resp);
                        canonicalize_x87_busy_bit_for_case(case, &mut ref_resp);
                        let mismatches = compare::compare(
                            case.request.guest_mode,
                            &cross86_resp,
                            &ref_resp,
                            case.undefined_flags_mask,
                            case.fault_undefined_flags_mask,
                            case.request.mem_len as usize,
                        );
                        if mismatch_is_acceptable(
                            ref_runtime,
                            case,
                            &cross86_resp,
                            &ref_resp,
                            &mismatches,
                        ) {
                            stats.passed += 1;
                        } else {
                            stats.mismatches += 1;
                            eprintln!(
                                "MISMATCH [{orig_idx}] {inst}  seed={seed}",
                                inst = fmt_inst(&disasm, case),
                            );
                            for m in &mismatches {
                                eprintln!("  {m}");
                            }
                            print_request_state(&disasm, &case.request);
                            save_failure_artifacts(
                                &cli,
                                seed,
                                orig_idx,
                                "mismatch",
                                case,
                                &format_mismatch_report(&mismatches),
                            );
                            save_failure_response_artifacts(
                                &cli,
                                seed,
                                orig_idx,
                                "mismatch",
                                Some(&cross86_resp),
                                Some(&ref_resp),
                            );
                        }
                    }
                    Err(e) => {
                        if cli.verbose {
                            eprintln!("  reference error: {e}");
                        }
                        stats.ref_errors += 1;
                    }
                }

                if should_stop_on_first_failure(&cli, &stats) {
                    stopped_reference_early = true;
                    break;
                }
            }
            let extra_ref_results = ref_results.count();
            if !stopped_reference_early && extra_ref_results != 0 {
                stats.ref_errors += extra_ref_results as u64;
            }
        } else {
            // Cross86-only mode.
            for resp in &cross86_results {
                if resp.is_some() {
                    stats.passed += 1;
                }
            }
        }

        // Clear progress line before summary.
        eprint!("\r\x1b[2K");
        eprintln!("--- crosscheck summary (seed={seed}) ---");
        if cli.cross86_self_diff {
            eprintln!(
                "passed={}, mismatches={}, cross86_errors={}, warm_errors={}, stateful_errors={}, prefix_errors={}, step_errors={}, gen_failures={}",
                stats.passed,
                stats.mismatches,
                stats.cross86_errors,
                stats.warm_errors,
                stats.stateful_errors,
                stats.prefix_errors,
                stats.ref_errors,
                stats.gen_failures,
            );
        } else {
            eprintln!(
                "passed={}, mismatches={}, cross86_errors={}, ref_errors={}, gen_failures={}",
                stats.passed,
                stats.mismatches,
                stats.cross86_errors,
                stats.ref_errors,
                stats.gen_failures,
            );
        }

        if !cli.continuous {
            break;
        }
        continuous_round += 1;
        rng = StdRng::seed_from_u64(seed.wrapping_add(continuous_round * 0x9E37_79B9_7F4A_7C15));
    } // end outer continuous loop

    let hit_codes = opcode_hits.keys().copied().collect::<BTreeSet<_>>();
    let hit_forms = instruction_form_hits
        .keys()
        .copied()
        .collect::<BTreeSet<_>>();
    let hit_memory_shapes = memory_shape_hits.keys().copied().collect::<BTreeSet<_>>();
    let required_forms = REQUIRED_INSTRUCTION_FORM_HITS
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    let required_memory_shapes = required_memory_shape_hits(guest_mode);
    let missing_hits = missing_opcode_hits(&auditable_codes, &opcode_hits);
    let missing_form_hits = missing_instruction_form_hits(&instruction_form_hits);
    let missing_memory_shape_hits = missing_memory_shape_hits(guest_mode, &memory_shape_hits);
    eprintln!(
        "opcode_hits(unique)={}/{}",
        hit_codes.intersection(&auditable_codes).count(),
        auditable_codes.len()
    );
    eprintln!(
        "instruction_form_hits(unique)={}/{}",
        hit_forms.intersection(&required_forms).count(),
        required_forms.len()
    );
    eprintln!(
        "memory_shape_hits(unique)={}/{}",
        hit_memory_shapes
            .intersection(&required_memory_shapes)
            .count(),
        required_memory_shapes.len()
    );
    if !case_kind_hits.is_empty() {
        eprintln!("case_kind_hits:");
        for (kind, hits) in case_kind_hits {
            eprintln!("  {kind:?}={hits}");
        }
    }
    if !prelude_case_kind_hits.is_empty() {
        eprintln!("prelude_case_kind_hits:");
        for (kind, hits) in prelude_case_kind_hits {
            eprintln!("  {kind:?}={hits}");
        }
    }
    if !generated_case_kind_hits.is_empty() {
        eprintln!("generated_case_kind_hits:");
        for (kind, hits) in generated_case_kind_hits {
            eprintln!("  {kind:?}={hits}");
        }
    }
    if audit_hits {
        if missing_hits.is_empty() {
            eprintln!("opcode_hit_audit: all generatable implemented opcodes were hit in this run");
        } else {
            eprintln!(
                "opcode_hit_audit: {} generatable implemented opcodes were not hit",
                missing_hits.len()
            );
            for code in &missing_hits {
                eprintln!("  {code:?}");
            }
        }
    }
    let should_print_form_hit_audit = should_print_instruction_form_hit_audit(
        audit_hits,
        cli.cross86_self_diff,
        x87_only,
        cli.preset,
        !missing_form_hits.is_empty(),
    );
    if should_print_form_hit_audit {
        if missing_form_hits.is_empty() {
            eprintln!("instruction_form_hit_audit: all required lock-memory forms were hit");
        } else {
            eprintln!(
                "instruction_form_hit_audit: {} required lock-memory forms were not hit",
                missing_form_hits.len()
            );
            for form in &missing_form_hits {
                eprintln!("  {}", form.label());
            }
        }
    }
    if audit_hits {
        if missing_memory_shape_hits.is_empty() {
            eprintln!("memory_shape_hit_audit: all required memory shapes were hit");
        } else {
            eprintln!(
                "memory_shape_hit_audit: {} required memory shapes were not hit",
                missing_memory_shape_hits.len()
            );
            for shape in &missing_memory_shape_hits {
                eprintln!("  {}", shape.label());
            }
        }
    }
    if !dropped_coverage_codes.is_empty() {
        eprintln!("dropped_coverage_codes:");
        for (code, count) in &dropped_coverage_codes {
            eprintln!("  {code:?}={count}");
        }
    }

    let semantic_sweep_failed = cli.semantic_sweep
        && (!missing_hits.is_empty()
            || !dropped_coverage_codes.is_empty()
            || stats.gen_failures != 0);
    if stats.has_execution_failures() || semantic_sweep_failed {
        std::process::exit(1);
    }
}

fn case_contains_unsupported_code(
    case: &generate::GeneratedCase,
    unsupported_codes: &BTreeSet<Code>,
) -> bool {
    if case.instructions.iter().any(|inst| {
        unsupported_codes.contains(&inst.code())
            || !backend_aarch64::introspection::is_supported_instruction(inst)
    }) {
        return true;
    }

    program::decode_request_program(&case.request)
        .iter()
        .any(|inst| {
            unsupported_codes.contains(&inst.code())
                || !backend_aarch64::introspection::is_supported_instruction(inst)
        })
}

fn truncate_replay_request(request: &mut TestRequest, count: usize) {
    assert!(count != 0, "--replay-prefix-insts must be non-zero");
    let code_len = request.code_len as usize;
    let cutoff = request.instruction_starts[..code_len]
        .iter()
        .enumerate()
        .filter_map(|(offset, &starts)| (starts != 0).then_some(offset))
        .nth(count)
        .unwrap_or(code_len);
    assert!(cutoff != 0, "replay request contains no guest instructions");
    request.code_len = u16::try_from(cutoff).expect("replay code length fits u16");
    request.code_bytes[cutoff..].fill(0);
    request.instruction_starts[cutoff..].fill(0);
    request.guest_sigtrap_ends[cutoff.saturating_add(1)..].fill(0);
}

fn replay_request(path: &Path, cli: &Cli, guest_mode: GuestMode, disasm: &Option<Capstone>) {
    let mut file = File::open(path)
        .unwrap_or_else(|e| panic!("failed to open replay request {}: {e}", path.display()));
    let mut request = TestRequest::read_from(&mut file)
        .unwrap_or_else(|e| panic!("failed to read replay request {}: {e}", path.display()));
    assert_eq!(
        request.guest_mode, guest_mode,
        "replay request guest mode does not match --bits"
    );
    if let Some(count) = cli.replay_prefix_insts {
        truncate_replay_request(&mut request, count);
    }

    let request_bytes = &request.code_bytes[..request.code_len as usize];
    eprintln!("replay request: {}", path.display());
    eprintln!("program: {}", fmt_bytes_with_disasm(disasm, request_bytes));
    print_request_state(disasm, &request);

    let runner_options = cross86_runner_options(cli, replay_tso_mode(cli));
    let cross86_runner = Cross86Runner::new_with_options(guest_mode, runner_options)
        .unwrap_or_else(|e| panic!("failed to initialize cross86 runner: {e}"));
    let boundary_runners = if cli.block_boundary_matrix {
        build_boundary_runners(guest_mode, runner_options)
    } else {
        Vec::new()
    };
    let cross86 = cross86_runner
        .run_with_mode(&request, Cross86ExecutionMode::Normal)
        .unwrap_or_else(|e| panic!("cross86 replay failed: {e}"));

    if cli.allocator_cross_check {
        let constrained_runner = Cross86Runner::new_with_options(
            guest_mode,
            Cross86RunnerOptions {
                register_constraints: ALLOCATION_STRESS_CONSTRAINTS,
                ..runner_options
            },
        )
        .unwrap_or_else(|e| panic!("failed to initialize constrained cross86 runner: {e}"));
        let constrained = constrained_runner
            .run_with_mode(&request, Cross86ExecutionMode::Normal)
            .unwrap_or_else(|e| panic!("constrained cross86 replay failed: {e}"));
        let (undefined_flags_mask, fault_undefined_flags_mask) =
            generate::undefined_flag_masks_for_request(&request);
        let case = generate::GeneratedCase {
            request: request.clone(),
            instructions: program::decode_request_program(&request),
            kind: generate::CaseKind::Single,
            undefined_flags_mask,
            fault_undefined_flags_mask,
        };
        let mut normal = cross86.clone();
        let mut constrained = constrained;
        canonicalize_x87_busy_bit_for_case(&case, &mut normal);
        canonicalize_x87_busy_bit_for_case(&case, &mut constrained);
        let mismatches = compare::compare(
            guest_mode,
            &normal,
            &constrained,
            undefined_flags_mask,
            fault_undefined_flags_mask,
            request.mem_len as usize,
        );
        if !mismatches.is_empty() {
            eprintln!("replay result: allocation mismatch");
            for mismatch in mismatches {
                eprintln!("  {mismatch}");
            }
            return;
        }
    }

    let mut ref_runner = build_reference_runner(cli, guest_mode, false);

    if cli.cross86_self_diff {
        let replay_guest_rip = stateful_guest_rip(guest_mode, 0);
        let normal = cross86_runner
            .run_with_mode_at_guest_rip_and_cache_invalidation(
                &request,
                Cross86ExecutionMode::Normal,
                replay_guest_rip,
                true,
            )
            .unwrap_or_else(|e| panic!("cross86 replay failed: {e}"));
        let stateful = cross86_runner
            .run_with_mode_at_guest_rip_and_cache_invalidation(
                &request,
                Cross86ExecutionMode::Normal,
                replay_guest_rip,
                false,
            )
            .unwrap_or_else(|e| panic!("cross86 stateful replay failed: {e}"));
        let warm = cross86_runner
            .run_with_mode_at_guest_rip_and_cache_invalidation(
                &request,
                Cross86ExecutionMode::Normal,
                replay_guest_rip,
                false,
            )
            .unwrap_or_else(|e| panic!("cross86 warm replay failed: {e}"));
        let step = cross86_runner
            .run_with_mode_at_guest_rip_and_cache_invalidation(
                &request,
                Cross86ExecutionMode::SingleStep,
                replay_guest_rip,
                true,
            )
            .unwrap_or_else(|e| panic!("cross86 single-step replay failed: {e}"));
        let (undefined_flags_mask, fault_undefined_flags_mask) =
            generate::undefined_flag_masks_for_request(&request);
        let case = generate::GeneratedCase {
            request: request.clone(),
            instructions: program::decode_request_program(&request),
            kind: generate::CaseKind::Single,
            undefined_flags_mask,
            fault_undefined_flags_mask,
        };
        let mut normal_resp = normal;
        let mut stateful_resp = stateful;
        let mut warm_resp = warm;
        let mut step_resp = step;
        canonicalize_x87_busy_bit_for_case(&case, &mut normal_resp);
        canonicalize_x87_busy_bit_for_case(&case, &mut stateful_resp);
        canonicalize_x87_busy_bit_for_case(&case, &mut warm_resp);
        canonicalize_x87_busy_bit_for_case(&case, &mut step_resp);
        for (config, runner) in &boundary_runners {
            let mut boundary_resp = runner
                .run_with_mode_at_guest_rip_and_cache_invalidation(
                    &request,
                    Cross86ExecutionMode::Normal,
                    replay_guest_rip,
                    true,
                )
                .unwrap_or_else(|error| panic!("cross86 boundary replay failed: {error}"));
            canonicalize_x87_busy_bit_for_case(&case, &mut boundary_resp);
            canonicalize_boundary_response(&mut normal_resp);
            canonicalize_boundary_response(&mut boundary_resp);
            let boundary_mismatches = compare::compare(
                guest_mode,
                &normal_resp,
                &boundary_resp,
                case.undefined_flags_mask,
                case.fault_undefined_flags_mask,
                request.mem_len as usize,
            );
            if !boundary_mismatches.is_empty() {
                eprintln!(
                    "replay result: boundary mismatch (instruction_limit={} block_limit={} link={})",
                    config.instruction_limit, config.block_limit, config.block_link_enabled,
                );
                for mismatch in boundary_mismatches {
                    eprintln!("  {mismatch}");
                }
                return;
            }
        }
        let stateful_mismatches = compare::compare(
            guest_mode,
            &normal_resp,
            &stateful_resp,
            case.undefined_flags_mask,
            case.fault_undefined_flags_mask,
            request.mem_len as usize,
        );
        if !stateful_mismatches.is_empty() {
            eprintln!("replay result: stateful mismatch");
            for mismatch in stateful_mismatches {
                eprintln!("  {mismatch}");
            }
            return;
        }
        let warm_mismatches = compare::compare(
            guest_mode,
            &normal_resp,
            &warm_resp,
            case.undefined_flags_mask,
            case.fault_undefined_flags_mask,
            request.mem_len as usize,
        );
        if !warm_mismatches.is_empty() {
            eprintln!("replay result: cache mismatch");
            for mismatch in warm_mismatches {
                eprintln!("  {mismatch}");
            }
            return;
        }
        for prefix_budget in prefix_single_step_budgets(&request) {
            let mut prefix_resp = cross86_runner
                .run_with_mode_at_guest_rip_and_cache_invalidation(
                    &request,
                    Cross86ExecutionMode::PrefixSingleStep {
                        steps: prefix_budget,
                    },
                    replay_guest_rip,
                    true,
                )
                .unwrap_or_else(|e| panic!("cross86 prefix-step replay failed: {e}"));
            canonicalize_x87_busy_bit_for_case(&case, &mut prefix_resp);
            let prefix_mismatches = compare::compare(
                guest_mode,
                &normal_resp,
                &prefix_resp,
                case.undefined_flags_mask,
                case.fault_undefined_flags_mask,
                request.mem_len as usize,
            );
            if !prefix_mismatches.is_empty() {
                eprintln!("replay result: prefix-step mismatch (step_budget={prefix_budget})");
                for mismatch in prefix_mismatches {
                    eprintln!("  {mismatch}");
                }
                return;
            }
        }
        let mismatches = compare::compare(
            guest_mode,
            &normal_resp,
            &step_resp,
            case.undefined_flags_mask,
            case.fault_undefined_flags_mask,
            request.mem_len as usize,
        );
        if mismatches.is_empty() {
            eprintln!("replay result: match");
            return;
        }
        eprintln!("replay result: self-diff mismatch");
        for mismatch in mismatches {
            eprintln!("  {mismatch}");
        }
        return;
    }

    if let Some(prefix_budget) = cli.prefix_step_budget {
        let normal = cross86_runner
            .run_with_mode(&request, Cross86ExecutionMode::Normal)
            .unwrap_or_else(|e| panic!("cross86 replay failed: {e}"));
        let mut prefix = cross86_runner
            .run_with_mode(
                &request,
                Cross86ExecutionMode::PrefixSingleStep {
                    steps: prefix_budget,
                },
            )
            .unwrap_or_else(|e| panic!("cross86 prefix-step replay failed: {e}"));
        let (undefined_flags_mask, fault_undefined_flags_mask) =
            generate::undefined_flag_masks_for_request(&request);
        let case = generate::GeneratedCase {
            request: request.clone(),
            instructions: program::decode_request_program(&request),
            kind: generate::CaseKind::Single,
            undefined_flags_mask,
            fault_undefined_flags_mask,
        };
        let mut normal = normal;
        canonicalize_x87_busy_bit_for_case(&case, &mut normal);
        canonicalize_x87_busy_bit_for_case(&case, &mut prefix);
        let mismatches = compare::compare(
            guest_mode,
            &normal,
            &prefix,
            case.undefined_flags_mask,
            case.fault_undefined_flags_mask,
            request.mem_len as usize,
        );
        if mismatches.is_empty() {
            eprintln!("replay result: prefix-step match (step_budget={prefix_budget})");
        } else {
            eprintln!("replay result: prefix-step mismatch (step_budget={prefix_budget})");
            for mismatch in mismatches {
                eprintln!("  {mismatch}");
            }
        }
        return;
    }

    if let Some(runner) = ref_runner.as_mut() {
        let ref_resp = runner
            .run(&request)
            .unwrap_or_else(|e| panic!("reference replay failed: {e}"));
        let mut cross86_resp = cross86.clone();
        let mut ref_resp = ref_resp;
        runner.canonicalize_response(guest_mode, &mut cross86_resp);
        runner.canonicalize_response(guest_mode, &mut ref_resp);
        let (undefined_flags_mask, fault_undefined_flags_mask) =
            generate::undefined_flag_masks_for_request(&request);
        let case = generate::GeneratedCase {
            request: request.clone(),
            instructions: program::decode_request_program(&request),
            kind: generate::CaseKind::Single,
            undefined_flags_mask,
            fault_undefined_flags_mask,
        };
        canonicalize_x87_busy_bit_for_case(&case, &mut cross86_resp);
        canonicalize_x87_busy_bit_for_case(&case, &mut ref_resp);
        let fault_undefined_flags_mask =
            fault_undefined_flags_mask_for_responses(&case, &cross86_resp, &ref_resp);
        let mismatches = compare::compare(
            guest_mode,
            &cross86_resp,
            &ref_resp,
            case.undefined_flags_mask,
            fault_undefined_flags_mask,
            request.mem_len as usize,
        );
        let ref_runtime = runner.runtime(guest_mode);
        if mismatch_is_acceptable(ref_runtime, &case, &cross86_resp, &ref_resp, &mismatches) {
            eprintln!("replay result: match");
            return;
        }
        eprintln!("replay result: mismatch");
        for mismatch in mismatches {
            eprintln!("  {mismatch}");
        }
    } else {
        eprintln!("replay result: cross86 completed");
    }
}

fn replay_corpus(root: &Path, cli: &Cli, disasm: &Option<Capstone>) {
    if cli.cross86_self_diff || cli.prefix_step_budget.is_some() {
        eprintln!(
            "error: --replay-corpus currently supports reference comparison, --cross86-only, or --allocator-cross-check"
        );
        std::process::exit(2);
    }

    let paths = corpus_request_paths(root);
    if paths.is_empty() {
        eprintln!("error: no request binaries found under {}", root.display());
        std::process::exit(2);
    }
    let metadata = load_corpus_metadata(root).unwrap_or_else(|error| {
        eprintln!("error: {error}");
        std::process::exit(2);
    });

    let mut x86 = Vec::new();
    let mut x86_64 = Vec::new();
    for (index, path) in paths.into_iter().enumerate() {
        let mut file = File::open(&path)
            .unwrap_or_else(|error| panic!("failed to open request {}: {error}", path.display()));
        let request = TestRequest::read_from(&mut file)
            .unwrap_or_else(|error| panic!("failed to read request {}: {error}", path.display()));
        let entry = (index, path, request);
        match entry.2.guest_mode {
            GuestMode::X86 => x86.push(entry),
            GuestMode::X86_64 => x86_64.push(entry),
        }
    }

    let mut stats = CorpusReplayStats::default();
    for (guest_mode, requests) in [(GuestMode::X86, x86), (GuestMode::X86_64, x86_64)] {
        if requests.is_empty() {
            continue;
        }
        let mode_stats = replay_corpus_mode(root, cli, guest_mode, disasm, &metadata, &requests);
        stats.requests += mode_stats.requests;
        stats.matched += mode_stats.matched;
        stats.failed += mode_stats.failed;
        if cli.stop_on_first_failure && stats.failed != 0 {
            break;
        }
    }

    println!(
        "trace corpus: {} requests, {} cold+warm executions matched, {} failed",
        stats.requests, stats.matched, stats.failed,
    );
    if stats.failed != 0 {
        std::process::exit(1);
    }
}

#[derive(Default)]
struct CorpusReplayStats {
    requests: usize,
    matched: usize,
    failed: usize,
}

fn replay_corpus_mode(
    root: &Path,
    cli: &Cli,
    guest_mode: GuestMode,
    disasm: &Option<Capstone>,
    metadata: &CorpusMetadata,
    requests: &[(usize, PathBuf, TestRequest)],
) -> CorpusReplayStats {
    let mut ref_runner = build_reference_runner(cli, guest_mode, false);
    if ref_runner.is_none() && !cli.cross86_only && !cli.allocator_cross_check {
        eprintln!("error: --replay-corpus requires an available reference runner");
        std::process::exit(2);
    }

    let mut cases = Vec::with_capacity(requests.len());
    for (_, path, request) in requests {
        let mut request = request.clone();
        generate::canonicalize_request_arch_state(&mut request);
        if let Some(runner) = ref_runner.as_ref() {
            runner.canonicalize_request(&mut request);
            generate::canonicalize_request_arch_state(&mut request);
        }
        let instructions = program::decode_request_program(&request);
        let (mut undefined_flags_mask, mut fault_undefined_flags_mask) =
            generate::undefined_flag_masks_for_request(&request);
        if let Some(entry) = metadata.get(root, path) {
            undefined_flags_mask = entry.undefined_flags_mask;
            fault_undefined_flags_mask = entry.fault_undefined_flags_mask;
        }
        cases.push(generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::TraceGuided,
            undefined_flags_mask,
            fault_undefined_flags_mask,
        });
    }

    let runner_options = cross86_runner_options(cli, replay_tso_mode(cli));
    let cross86_runner = Cross86Runner::new_with_options(guest_mode, runner_options)
        .unwrap_or_else(|error| panic!("failed to initialize cross86 runner: {error}"));
    let mut cross86_cold_results = Vec::with_capacity(cases.len());
    let mut cross86_warm_results = Vec::with_capacity(cases.len());
    for (index, case) in cases.iter().enumerate() {
        if cli.verbose {
            eprintln!(
                "[{index}/{}] {}: {}",
                cases.len(),
                requests[index].1.display(),
                fmt_inst(disasm, case)
            );
        }
        let cold = cross86_runner.run_with_mode_and_cache_invalidation(
            &case.request,
            Cross86ExecutionMode::Normal,
            true,
        );
        let warm = if cold.is_ok() {
            Some(cross86_runner.run_with_mode_and_cache_invalidation(
                &case.request,
                Cross86ExecutionMode::Normal,
                false,
            ))
        } else {
            None
        };
        cross86_cold_results.push(cold);
        cross86_warm_results.push(warm);
    }

    let allocator_stats = cli.allocator_cross_check.then(|| {
        replay_corpus_allocator_cross_check(
            cli,
            guest_mode,
            runner_options,
            disasm,
            requests,
            &cases,
            &cross86_cold_results,
        )
    });
    if cli.cross86_only || ref_runner.is_none() {
        let cold_failures = cross86_cold_results
            .iter()
            .filter(|result| result.is_err())
            .count();
        let warm_failures = cross86_warm_results
            .iter()
            .filter(|result| result.as_ref().is_some_and(Result::is_err))
            .count();
        let mut failures = cold_failures + warm_failures;
        let mut matched = cases.len() * 2 - failures;
        if let Some(allocator) = &allocator_stats {
            failures += allocator.failed;
            matched += allocator.matched;
            println!(
                "trace corpus {:?}: allocator cross-check {} matched, {} failed",
                guest_mode, allocator.matched, allocator.failed
            );
        }
        println!(
            "trace corpus {:?}: {} requests, {} cold+warm executions, {} cross86 errors",
            guest_mode,
            cases.len(),
            cases.len() * 2,
            cold_failures + warm_failures
        );
        return CorpusReplayStats {
            requests: cases.len(),
            matched,
            failed: failures,
        };
    }

    let runner = ref_runner.as_mut().expect("reference runner checked above");
    let reference_requests = cases
        .iter()
        .map(|case| case.request.clone())
        .collect::<Vec<_>>();
    let mut progress = |index: usize, _: &TestRequest| {
        if cli.verbose {
            eprintln!("reference [{index}/{}]", reference_requests.len());
        }
    };
    let reference_results = runner.run_batch_with_progress(&reference_requests, &mut progress);
    let runtime = runner.runtime(guest_mode);
    let seed = cli.seed.unwrap_or(0);
    let mut matched = 0_usize;
    let mut failed = 0_usize;

    for (index, case) in cases.iter().enumerate() {
        let reference = match reference_results.get(index) {
            Some(Ok(reference)) => reference,
            Some(Err(error)) => {
                failed += 1;
                let detail = format!("reference execution error: {error}");
                eprintln!(
                    "corpus mismatch [{}]: {detail}",
                    requests[index].1.display()
                );
                save_failure_artifacts(
                    cli,
                    seed,
                    requests[index].0,
                    "trace-corpus-reference-error",
                    case,
                    &detail,
                );
                if cli.stop_on_first_failure {
                    break;
                }
                continue;
            }
            None => {
                failed += 1;
                let detail = "reference batch returned no result".to_owned();
                eprintln!(
                    "corpus mismatch [{}]: {detail}",
                    requests[index].1.display()
                );
                save_failure_artifacts(
                    cli,
                    seed,
                    requests[index].0,
                    "trace-corpus-reference-error",
                    case,
                    &detail,
                );
                if cli.stop_on_first_failure {
                    break;
                }
                continue;
            }
        };

        for (phase, result) in [
            ("cold", Some(&cross86_cold_results[index])),
            ("warm", cross86_warm_results[index].as_ref()),
        ] {
            let Some(result) = result else {
                continue;
            };
            let cross86 = match result {
                Ok(cross86) => cross86,
                Err(error) => {
                    failed += 1;
                    let detail = format!("cross86 {phase} execution error: {error}");
                    eprintln!(
                        "corpus mismatch [{}]: {detail}",
                        requests[index].1.display()
                    );
                    save_failure_artifacts(
                        cli,
                        seed,
                        requests[index].0,
                        &format!("trace-corpus-{phase}-error"),
                        case,
                        &detail,
                    );
                    if cli.stop_on_first_failure {
                        break;
                    }
                    continue;
                }
            };

            let mut cross86 = cross86.clone();
            let mut reference = reference.clone();
            runner.canonicalize_response(guest_mode, &mut cross86);
            runner.canonicalize_response(guest_mode, &mut reference);
            canonicalize_x87_busy_bit_for_case(case, &mut cross86);
            canonicalize_x87_busy_bit_for_case(case, &mut reference);
            let fault_undefined_flags_mask =
                fault_undefined_flags_mask_for_responses(case, &cross86, &reference);
            let mismatches = compare::compare(
                guest_mode,
                &cross86,
                &reference,
                case.undefined_flags_mask,
                fault_undefined_flags_mask,
                case.request.mem_len as usize,
            );
            if mismatch_is_acceptable(runtime, case, &cross86, &reference, &mismatches) {
                matched += 1;
                continue;
            }

            failed += 1;
            let mut detail = format!("phase={phase}\nsource={}\n", requests[index].1.display());
            for mismatch in &mismatches {
                let _ = writeln!(detail, "{mismatch}");
            }
            eprintln!(
                "corpus mismatch [{}] phase={phase}: {}",
                requests[index].1.display(),
                fmt_inst(disasm, case)
            );
            for mismatch in &mismatches {
                eprintln!("  {mismatch}");
            }
            save_failure_artifacts(
                cli,
                seed,
                requests[index].0,
                &format!("trace-corpus-{phase}-mismatch"),
                case,
                &detail,
            );
            save_failure_response_artifacts(
                cli,
                seed,
                requests[index].0,
                &format!("trace-corpus-{phase}-mismatch"),
                Some(&cross86),
                Some(&reference),
            );
            if cli.stop_on_first_failure {
                break;
            }
        }
        if cli.stop_on_first_failure && failed != 0 {
            break;
        }
    }

    if let Some(allocator) = allocator_stats {
        failed += allocator.failed;
        matched += allocator.matched;
    }

    CorpusReplayStats {
        requests: cases.len(),
        matched,
        failed,
    }
}

fn replay_corpus_allocator_cross_check(
    cli: &Cli,
    guest_mode: GuestMode,
    runner_options: Cross86RunnerOptions,
    disasm: &Option<Capstone>,
    requests: &[(usize, PathBuf, TestRequest)],
    cases: &[generate::GeneratedCase],
    default_results: &[Result<TestResponse, Cross86Error>],
) -> CorpusReplayStats {
    let runner = Cross86Runner::new_with_options(
        guest_mode,
        Cross86RunnerOptions {
            register_constraints: ALLOCATION_STRESS_CONSTRAINTS,
            ..runner_options
        },
    )
    .unwrap_or_else(|error| panic!("failed to initialize constrained cross86 runner: {error}"));
    let seed = cli.seed.unwrap_or(0);
    let mut matched = 0_usize;
    let mut failed = 0_usize;

    for (index, case) in cases.iter().enumerate() {
        let default = match default_results.get(index) {
            Some(Ok(default)) => default,
            Some(Err(error)) => {
                failed += 1;
                let detail = format!("cross86 default execution error: {error}");
                eprintln!(
                    "corpus allocation mismatch [{}]: {detail}",
                    requests[index].1.display()
                );
                save_failure_artifacts(
                    cli,
                    seed,
                    requests[index].0,
                    "trace-corpus-allocation-error",
                    case,
                    &detail,
                );
                if cli.stop_on_first_failure {
                    break;
                }
                continue;
            }
            None => {
                failed += 1;
                if cli.stop_on_first_failure {
                    break;
                }
                continue;
            }
        };
        let constrained = match runner.run_with_mode_and_cache_invalidation(
            &case.request,
            Cross86ExecutionMode::Normal,
            true,
        ) {
            Ok(constrained) => constrained,
            Err(error) => {
                failed += 1;
                let detail = format!("constrained allocation error: {error}");
                eprintln!(
                    "corpus allocation mismatch [{}]: {detail}",
                    requests[index].1.display()
                );
                save_failure_artifacts(
                    cli,
                    seed,
                    requests[index].0,
                    "trace-corpus-allocation-error",
                    case,
                    &detail,
                );
                if cli.stop_on_first_failure {
                    break;
                }
                continue;
            }
        };

        let mut default = default.clone();
        let mut constrained = constrained;
        canonicalize_x87_busy_bit_for_case(case, &mut default);
        canonicalize_x87_busy_bit_for_case(case, &mut constrained);
        let mismatches = compare::compare(
            guest_mode,
            &default,
            &constrained,
            case.undefined_flags_mask,
            case.fault_undefined_flags_mask,
            case.request.mem_len as usize,
        );
        if mismatches.is_empty() {
            matched += 1;
            continue;
        }

        failed += 1;
        let mut detail = format!("source={}\n", requests[index].1.display());
        for mismatch in &mismatches {
            let _ = writeln!(detail, "{mismatch}");
        }
        eprintln!(
            "corpus allocation mismatch [{}]: {}",
            requests[index].1.display(),
            fmt_inst(disasm, case)
        );
        for mismatch in &mismatches {
            eprintln!("  {mismatch}");
        }
        save_failure_artifacts(
            cli,
            seed,
            requests[index].0,
            "trace-corpus-allocation-mismatch",
            case,
            &detail,
        );
        save_failure_response_artifacts(
            cli,
            seed,
            requests[index].0,
            "trace-corpus-allocation-mismatch",
            Some(&default),
            Some(&constrained),
        );
        if cli.stop_on_first_failure {
            break;
        }
    }

    CorpusReplayStats {
        requests: cases.len(),
        matched,
        failed,
    }
}

#[derive(Clone, Copy, Debug)]
struct CorpusManifestEntry {
    undefined_flags_mask: u64,
    fault_undefined_flags_mask: u64,
}

#[derive(Default)]
struct CorpusMetadata {
    manifest_root: Option<PathBuf>,
    entries: BTreeMap<PathBuf, CorpusManifestEntry>,
}

impl CorpusMetadata {
    fn get(&self, root: &Path, path: &Path) -> Option<CorpusManifestEntry> {
        self.manifest_root
            .as_deref()
            .and_then(|manifest_root| path.strip_prefix(manifest_root).ok())
            .and_then(|relative| self.entries.get(relative))
            .copied()
            .or_else(|| {
                path.strip_prefix(root)
                    .ok()
                    .and_then(|relative| self.entries.get(relative))
                    .copied()
            })
            .or_else(|| {
                path.file_name()
                    .map(PathBuf::from)
                    .and_then(|name| self.entries.get(&Path::new("requests").join(name)).copied())
            })
    }
}

fn load_corpus_metadata(root: &Path) -> Result<CorpusMetadata, String> {
    let Some(manifest) = corpus_manifest_path(root) else {
        return Ok(CorpusMetadata::default());
    };
    let text = fs::read_to_string(&manifest).map_err(|error| {
        format!(
            "failed to read corpus manifest {}: {error}",
            manifest.display()
        )
    })?;
    let mut lines = text.lines();
    let Some(header) = lines.next() else {
        return Ok(CorpusMetadata::default());
    };
    let columns = header.split('\t').collect::<Vec<_>>();
    let Some(request_column) = columns.iter().position(|column| *column == "request") else {
        return Ok(CorpusMetadata::default());
    };
    let Some(undefined_column) = columns
        .iter()
        .position(|column| *column == "undefined_flags_mask")
    else {
        return Ok(CorpusMetadata::default());
    };
    let Some(fault_undefined_column) = columns
        .iter()
        .position(|column| *column == "fault_undefined_flags_mask")
    else {
        return Ok(CorpusMetadata::default());
    };

    let mut entries = BTreeMap::new();
    for (line_index, line) in lines.enumerate() {
        let fields = line.split('\t').collect::<Vec<_>>();
        let request = fields.get(request_column).copied().unwrap_or_default();
        if request.is_empty() {
            continue;
        }
        let undefined_flags_mask = parse_corpus_mask(
            fields.get(undefined_column).copied(),
            &manifest,
            line_index + 2,
        )?;
        let fault_undefined_flags_mask = parse_corpus_mask(
            fields.get(fault_undefined_column).copied(),
            &manifest,
            line_index + 2,
        )?;
        entries.insert(
            PathBuf::from(request),
            CorpusManifestEntry {
                undefined_flags_mask,
                fault_undefined_flags_mask,
            },
        );
    }
    Ok(CorpusMetadata {
        manifest_root: manifest.parent().map(Path::to_path_buf),
        entries,
    })
}

fn corpus_manifest_path(root: &Path) -> Option<PathBuf> {
    let manifest = root.join("manifest.tsv");
    if manifest.is_file() {
        return Some(manifest);
    }
    root.parent()
        .map(|parent| parent.join("manifest.tsv"))
        .filter(|path| path.is_file())
}

fn parse_corpus_mask(value: Option<&str>, manifest: &Path, line: usize) -> Result<u64, String> {
    let Some(value) = value else {
        return Err(format!(
            "{}:{line}: missing corpus flag mask column",
            manifest.display()
        ));
    };
    let value = value.trim();
    let digits = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .unwrap_or(value);
    u64::from_str_radix(digits, 16)
        .or_else(|_| value.parse())
        .map_err(|error| {
            format!(
                "{}:{line}: invalid corpus flag mask {value:?}: {error}",
                manifest.display()
            )
        })
}

fn corpus_request_paths(root: &Path) -> Vec<PathBuf> {
    let directory = if root.join("requests").is_dir() {
        root.join("requests")
    } else {
        root.to_owned()
    };
    let mut paths = fs::read_dir(&directory)
        .unwrap_or_else(|error| {
            panic!(
                "failed to read corpus directory {}: {error}",
                directory.display()
            )
        })
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "bin"))
        .collect::<Vec<_>>();
    paths.sort();
    paths
}

fn format_mismatch_report(mismatches: &[compare::Mismatch]) -> String {
    let mut out = String::new();
    for mismatch in mismatches {
        out.push_str("  ");
        out.push_str(&mismatch.to_string());
        out.push('\n');
    }
    out
}

fn summarize_response(response: &TestResponse) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "faulted={}", response.faulted);
    let _ = writeln!(out, "fault_signal={}", response.fault_signal);
    let _ = writeln!(out, "fault_generated={}", response.fault_generated);
    let _ = writeln!(out, "fault_trap={}", response.fault_trap);
    let _ = writeln!(out, "fault_si_code={}", response.fault_si_code);
    let _ = writeln!(out, "fault_error_code={:#x}", response.fault_error_code);
    let _ = writeln!(out, "final_rip={:#x}", response.final_rip);
    let _ = writeln!(out, "fault_rip={:#x}", response.fault_rip);
    let _ = writeln!(out, "fault_addr={:#x}", response.fault_addr);
    let _ = writeln!(out, "rflags={:#x}", response.rflags);
    let _ = writeln!(out, "fp_status={:#x}", response.fp_status);
    let _ = writeln!(out, "fp_control={:#x}", response.fp_control);
    let _ = writeln!(out, "mxcsr={:#x}", response.mxcsr);
    let _ = writeln!(out, "x87_top={:#x}", response.x87_top);
    let _ = writeln!(out, "x87_tag_abridged={:#x}", response.x87_tag_abridged);
    let _ = writeln!(out, "mem_observe_len={:#x}", response.mem_observe_len);
    for (idx, value) in response.gpr.iter().enumerate() {
        let _ = writeln!(out, "gpr[{idx}]={value:#x}");
    }
    out
}

fn mismatch_is_acceptable(
    ref_runtime: crosscheck::probe::ReferenceRuntime,
    case: &generate::GeneratedCase,
    cross86_resp: &TestResponse,
    ref_resp: &TestResponse,
    mismatches: &[compare::Mismatch],
) -> bool {
    mismatches.is_empty()
        || acceptable_sse_estimate_mismatch(case, cross86_resp, ref_resp, mismatches)
        || acceptable_vector_test_af_mismatch(case, mismatches)
        || acceptable_reference_clts_sigill_mismatch(case, mismatches)
        || acceptable_xgetbv_superset_mismatch(case, cross86_resp, ref_resp, mismatches)
        || acceptable_rosetta_multibyte_nop_ud_mismatch(ref_runtime, case, mismatches)
        || acceptable_rosetta_faulting_ret_target_fetch_mismatch(
            ref_runtime,
            case,
            cross86_resp,
            ref_resp,
            mismatches,
        )
        || acceptable_rosetta_x87_env_admin_mismatch(ref_runtime, case, mismatches)
        || acceptable_rosetta_faulting_memory_rmw_stale_flags_mismatch(
            ref_runtime,
            case,
            cross86_resp,
            ref_resp,
            mismatches,
        )
        || acceptable_rosetta_faulting_memory_rmw_flags_only_mismatch(
            ref_runtime,
            case,
            cross86_resp,
            ref_resp,
            mismatches,
        )
        || acceptable_rosetta_faulting_memory_cmp_neg_stale_flags_mismatch(
            ref_runtime,
            case,
            cross86_resp,
            ref_resp,
            mismatches,
        )
        || acceptable_rosetta_fld_sti_c1_mismatch(ref_runtime, case, mismatches)
        || acceptable_rosetta_faulting_rotate_write_mismatch(
            ref_runtime,
            case,
            cross86_resp,
            ref_resp,
            mismatches,
        )
        || acceptable_x87_status_export_internal_state_mismatch(case, mismatches)
        || acceptable_rosetta_fsqrt_precision_mismatch(
            ref_runtime,
            case,
            cross86_resp,
            ref_resp,
            mismatches,
        )
        || acceptable_reference_faulting_zero_effective_rotate_mismatch(case, mismatches)
        || acceptable_reference_faulting_zero_effective_shift_mismatch(case, mismatches)
        || acceptable_fxsave_pointer_mismatch(case, mismatches)
}

fn fault_undefined_flags_mask_for_responses(
    case: &generate::GeneratedCase,
    cross86_resp: &TestResponse,
    ref_resp: &TestResponse,
) -> u64 {
    if cross86_resp.faulted
        && ref_resp.faulted
        && cross86_resp.fault_rip == ref_resp.fault_rip
        && let Some(mask) = generate::fault_undefined_flags_mask_for_request_rip(
            &case.request,
            cross86_resp.fault_rip,
        )
    {
        mask
    } else {
        case.fault_undefined_flags_mask
    }
}

fn format_invariant_report(violations: &[invariants::InvariantViolation]) -> String {
    let mut out = String::new();
    for violation in violations {
        out.push_str("  ");
        out.push_str(&violation.to_string());
        out.push('\n');
    }
    out
}

fn save_failure_artifacts(
    cli: &Cli,
    seed: u64,
    index: usize,
    kind: &str,
    case: &generate::GeneratedCase,
    detail: &str,
) {
    let dir = cli
        .failure_dir
        .join(format!("seed-{seed}"))
        .join(format!("{index:06}-{kind}"));
    if let Err(err) = fs::create_dir_all(&dir) {
        eprintln!(
            "warning: failed to create failure dir {}: {err}",
            dir.display()
        );
        return;
    }

    let request_path = dir.join("request.bin");
    match File::create(&request_path).and_then(|mut file| case.request.write_to(&mut file)) {
        Ok(()) => {}
        Err(err) => {
            eprintln!(
                "warning: failed to write replay request {}: {err}",
                request_path.display()
            );
            return;
        }
    }

    let info_path = dir.join("info.txt");
    if let Ok(mut file) = File::create(&info_path) {
        let _ = writeln!(file, "seed={seed}");
        let _ = writeln!(file, "index={index}");
        let _ = writeln!(file, "kind={kind}");
        let _ = writeln!(file, "case_kind={:?}", case.kind);
        let _ = writeln!(
            file,
            "program={}",
            fmt_bytes(&case.request.code_bytes[..case.request.code_len as usize])
        );
        let _ = writeln!(file, "disasm={}", fmt_inst(&None, case));
        let _ = writeln!(file, "{detail}");
    }

    let script_path = dir.join("repro.sh");
    if let Ok(mut file) = File::create(&script_path) {
        let _ = writeln!(file, "#!/bin/sh");
        let mut cmd = format!(
            "target/debug/crosscheck --bits {} --replay-request {}",
            match case.request.guest_mode {
                GuestMode::X86_64 => 64,
                GuestMode::X86 => 32,
            },
            request_path.display()
        );
        if cli.cross86_only {
            cmd.push_str(" --cross86-only");
        }
        if cli.cross86_self_diff {
            cmd.push_str(" --cross86-self-diff");
        }
        if let Some(remote) = &cli.remote {
            cmd.push_str(&format!(" --remote {}", shell_escape(remote)));
            cmd.push_str(&format!(
                " --remote-harness {}",
                shell_escape(&cli.remote_harness)
            ));
            if let Some(path) = &cli.remote_harness_x86 {
                cmd.push_str(&format!(" --remote-harness-x86 {}", shell_escape(path)));
            }
        } else {
            if let Some(path) = &cli.harness {
                cmd.push_str(&format!(" --harness {}", shell_escape(path)));
            }
            if let Some(path) = &cli.harness_x86 {
                cmd.push_str(&format!(" --harness-x86 {}", shell_escape(path)));
            }
        }
        let _ = writeln!(file, "{cmd}");
    }
}

fn save_failure_response_artifacts(
    cli: &Cli,
    seed: u64,
    index: usize,
    kind: &str,
    cross86: Option<&TestResponse>,
    reference: Option<&TestResponse>,
) {
    let dir = cli
        .failure_dir
        .join(format!("seed-{seed}"))
        .join(format!("{index:06}-{kind}"));
    if let Err(err) = fs::create_dir_all(&dir) {
        eprintln!(
            "warning: failed to create failure response dir {}: {err}",
            dir.display()
        );
        return;
    }

    if let Some(cross86) = cross86
        && let Ok(mut file) = File::create(dir.join("cross86-response.txt"))
    {
        let _ = write!(file, "{}", summarize_response(cross86));
    }
    if let Some(reference) = reference
        && let Ok(mut file) = File::create(dir.join("reference-response.txt"))
    {
        let _ = write!(file, "{}", summarize_response(reference));
    }
}

fn update_active_request_artifact(
    cli: &Cli,
    seed: u64,
    index: usize,
    phase: &str,
    case: &generate::GeneratedCase,
) {
    let dir = cli.failure_dir.join(format!("seed-{seed}")).join("active");
    if let Err(err) = fs::create_dir_all(&dir) {
        eprintln!(
            "warning: failed to create active request dir {}: {err}",
            dir.display()
        );
        return;
    }

    let request_path = dir.join("request.bin");
    if let Err(err) =
        File::create(&request_path).and_then(|mut file| case.request.write_to(&mut file))
    {
        eprintln!(
            "warning: failed to write active replay request {}: {err}",
            request_path.display()
        );
        return;
    }

    let info_path = dir.join("info.txt");
    if let Ok(mut file) = File::create(&info_path) {
        let _ = writeln!(file, "seed={seed}");
        let _ = writeln!(file, "index={index}");
        let _ = writeln!(file, "phase={phase}");
        let _ = writeln!(file, "case_kind={:?}", case.kind);
        let _ = writeln!(
            file,
            "program={}",
            fmt_bytes(&case.request.code_bytes[..case.request.code_len as usize])
        );
    }
}

fn shell_escape(value: &str) -> String {
    if value
        .bytes()
        .all(|b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'/' | b'.' | b'_' | b'-' | b':' ))
    {
        value.to_owned()
    } else {
        format!("'{}'", value.replace('\'', "'\"'\"'"))
    }
}

fn request_instruction_count(request: &TestRequest) -> u32 {
    request.instruction_starts[..request.code_len as usize]
        .iter()
        .filter(|&&start| start != 0)
        .count() as u32
}

fn prefix_single_step_budgets(request: &TestRequest) -> Vec<u32> {
    let instruction_count = request_instruction_count(request);
    if instruction_count <= 1 {
        return Vec::new();
    }

    let mut budgets = vec![1];
    if instruction_count > 2 {
        budgets.push(instruction_count / 2);
        budgets.push(instruction_count - 1);
    }
    budgets.sort_unstable();
    budgets.dedup();
    budgets.retain(|&budget| budget != 0 && budget < instruction_count);
    budgets
}

fn cross_check_allocation(
    cli: &Cli,
    seed: u64,
    cases: &[Option<generate::GeneratedCase>],
    normal_results: &[Option<TestResponse>],
    runner: &Cross86Runner,
    disasm: &Option<Capstone>,
    stats: &mut Stats,
) {
    let total = cases
        .iter()
        .zip(normal_results)
        .filter(|(case, response)| case.is_some() && response.is_some())
        .count() as u64;
    let step = progress_step(total);
    let mut completed = 0_u64;

    for (index, (case, normal)) in cases.iter().zip(normal_results).enumerate() {
        let (Some(case), Some(normal)) = (case, normal) else {
            continue;
        };
        if cli.verbose || completed % step == 0 {
            emit_progress("allocation", completed, total);
        }
        completed += 1;
        update_active_request_artifact(cli, seed, index, "allocation", case);

        let result = if cli.cross86_self_diff {
            runner.run_with_mode_at_guest_rip_and_cache_invalidation(
                &case.request,
                Cross86ExecutionMode::Normal,
                stateful_guest_rip(case.request.guest_mode, index),
                true,
            )
        } else {
            runner.run_with_mode_and_cache_invalidation(
                &case.request,
                Cross86ExecutionMode::Normal,
                true,
            )
        };
        let mut constrained = match result {
            Ok(response) => response,
            Err(error) => {
                eprintln!(
                    "ALLOCATION ERROR [{index}] {inst}  seed={seed}\n  error: {error}",
                    inst = fmt_inst(disasm, case),
                );
                save_failure_artifacts(
                    cli,
                    seed,
                    index,
                    "allocation-error",
                    case,
                    &format!("constrained allocation error: {error}"),
                );
                stats.cross86_errors += 1;
                continue;
            }
        };

        let mut normal = normal.clone();
        canonicalize_x87_busy_bit_for_case(case, &mut normal);
        canonicalize_x87_busy_bit_for_case(case, &mut constrained);
        let mismatches = compare::compare(
            case.request.guest_mode,
            &normal,
            &constrained,
            case.undefined_flags_mask,
            case.fault_undefined_flags_mask,
            case.request.mem_len as usize,
        );
        if mismatches.is_empty() {
            continue;
        }

        eprintln!(
            "ALLOCATION MISMATCH [{index}] {inst}  seed={seed}",
            inst = fmt_inst(disasm, case),
        );
        for mismatch in &mismatches {
            eprintln!("  {mismatch}");
        }
        print_request_state(disasm, &case.request);
        save_failure_artifacts(
            cli,
            seed,
            index,
            "allocation-mismatch",
            case,
            &format_mismatch_report(&mismatches),
        );
        stats.mismatches += 1;
    }
}

fn stateful_guest_rip(guest_mode: GuestMode, case_index: usize) -> u64 {
    let slot_stride = 0x1000_u64;
    let offset = slot_stride.saturating_mul(case_index as u64 + 1);
    match guest_mode {
        GuestMode::X86_64 => 0x5000_3000_0000_u64.saturating_add(offset),
        GuestMode::X86 => 0x0030_0000_u64.saturating_add(offset),
    }
}

fn canonicalize_x87_busy_bit_for_case(case: &generate::GeneratedCase, response: &mut TestResponse) {
    if !case
        .instructions
        .iter()
        .any(|inst| is_x87_control_status_code(inst.code()))
    {
        return;
    }

    response.fp_status &= !X87_STATUS_BUSY_BIT;
    response.fp_status &= !0x0080;
}

fn canonicalize_boundary_response(response: &mut TestResponse) {
    if response.faulted
        && response.fault_trap == runtime::fault::TrapVector::Gp as u8
        && response.fault_si_code == isa_tests::linux_exception::SI_KERNEL
    {
        // Linux does not expose a memory address for #GP. Depending on whether
        // the trap is reconstructed from a linked exit, arg0 can be zero or RIP.
        response.fault_addr = 0;
    }
}

fn record_case_opcode_hits(case: &generate::GeneratedCase, opcode_hits: &mut BTreeMap<Code, u64>) {
    for inst in &case.instructions {
        *opcode_hits.entry(inst.code()).or_default() += 1;
    }

    for alias in waited_x87_alias_hits(&case.instructions) {
        *opcode_hits.entry(alias).or_default() += 1;
    }
}

fn record_case_instruction_form_hits(
    case: &generate::GeneratedCase,
    instruction_form_hits: &mut BTreeMap<InstructionFormHit, u64>,
) {
    for inst in &case.instructions {
        if let Some(form) = instruction_form_hit(inst) {
            *instruction_form_hits.entry(form).or_default() += 1;
        }
    }
}

fn record_case_memory_shape_hits(
    case: &generate::GeneratedCase,
    memory_shape_hits: &mut BTreeMap<MemoryShapeHit, u64>,
) {
    for inst in &case.instructions {
        for shape in memory_shape_hits_for_instruction(case, inst) {
            *memory_shape_hits.entry(shape).or_default() += 1;
        }
    }
}

fn waited_x87_alias_hits(instructions: &[Instruction]) -> Vec<Code> {
    let mut aliases = Vec::new();
    for pair in instructions.windows(2) {
        if pair[0].code() != Code::Wait {
            continue;
        }
        match pair[1].code() {
            Code::Fnstcw_m2byte => aliases.push(Code::Fstcw_m2byte),
            Code::Fnstsw_m2byte => aliases.push(Code::Fstsw_m2byte),
            Code::Fnstsw_AX => aliases.push(Code::Fstsw_AX),
            Code::Fnclex => aliases.push(Code::Fclex),
            Code::Fninit => aliases.push(Code::Finit),
            _ => {}
        }
    }
    aliases
}

fn is_x87_control_status_code(code: Code) -> bool {
    matches!(
        code,
        Code::Fldcw_m2byte
            | Code::Fldenv_m14byte
            | Code::Fldenv_m28byte
            | Code::Fnstcw_m2byte
            | Code::Fnstenv_m14byte
            | Code::Fnstenv_m28byte
            | Code::Fstcw_m2byte
            | Code::Fstenv_m14byte
            | Code::Fstenv_m28byte
            | Code::Fnstsw_m2byte
            | Code::Fstsw_m2byte
            | Code::Fnstsw_AX
            | Code::Fstsw_AX
            | Code::Frstor_m94byte
            | Code::Frstor_m108byte
            | Code::Fnsave_m94byte
            | Code::Fnsave_m108byte
            | Code::Fsave_m94byte
            | Code::Fsave_m108byte
            | Code::Fnclex
            | Code::Fclex
            | Code::Fneni
            | Code::Feni
            | Code::Fndisi
            | Code::Fdisi
            | Code::Fnsetpm
            | Code::Fsetpm
            | Code::Fninit
            | Code::Finit
            | Code::Fnop
    )
}

fn build_disassembler(guest_mode: GuestMode) -> Option<Capstone> {
    let mode = match guest_mode {
        GuestMode::X86_64 => arch::x86::ArchMode::Mode64,
        GuestMode::X86 => arch::x86::ArchMode::Mode32,
    };

    match Capstone::new()
        .x86()
        .mode(mode)
        .syntax(arch::x86::ArchSyntax::Intel)
        .build()
    {
        Ok(cs) => Some(cs),
        Err(err) => {
            eprintln!(
                "warning: capstone init failed, falling back to bytes-only formatting: {err}"
            );
            None
        }
    }
}

fn fmt_inst(disasm: &Option<Capstone>, case: &crosscheck::generate::GeneratedCase) -> String {
    let bytes = &case.request.code_bytes[..case.request.code_len as usize];
    fmt_bytes_with_disasm(disasm, bytes)
}

fn fmt_bytes(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn acceptable_sse_estimate_mismatch(
    case: &crosscheck::generate::GeneratedCase,
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &[compare::Mismatch],
) -> bool {
    let bytes = &case.request.code_bytes[..case.request.code_len as usize];
    let bits = match case.request.guest_mode {
        GuestMode::X86_64 => 64,
        GuestMode::X86 => 32,
    };
    let mut decoder = Decoder::with_ip(bits, bytes, 0, DecoderOptions::NONE);
    let mut inst = Instruction::default();

    // Scan the whole program for a single estimate instruction and confirm it is
    // the only instruction that writes its destination register, so a mismatch
    // on that register is attributable to the estimate approximation rather than
    // a later instruction. (Accepting only single-instruction programs missed
    // every multi-instruction case crosscheck actually generates, so estimate
    // tolerance was never applied and in-tolerance differences were flagged.)
    // Counting op0 writers is conservative: a later instruction that merely
    // reads the register may be counted as a writer, which only declines the
    // tolerance (safe), never wrongly accepts a real bug.
    let mut estimate: Option<(usize, usize, bool, bool)> = None;
    let mut estimate_dst_reg = None;
    let mut writers_of_estimate_dst = 0usize;
    while decoder.can_decode() {
        decoder.decode_out(&mut inst);
        if decoder.last_error() != iced_x86::DecoderError::None {
            return false;
        }
        let est = match inst.code() {
            Code::Rsqrtps_xmm_xmmm128 | Code::Rcpps_xmm_xmmm128 => Some((4, false, false)),
            Code::VEX_Vrsqrtps_xmm_xmmm128 | Code::VEX_Vrcpps_xmm_xmmm128 => {
                Some((4, false, false))
            }
            Code::VEX_Vrsqrtps_ymm_ymmm256 | Code::VEX_Vrcpps_ymm_ymmm256 => Some((8, false, true)),
            Code::Rsqrtss_xmm_xmmm32 | Code::Rcpss_xmm_xmmm32 => Some((1, true, false)),
            Code::VEX_Vrsqrtss_xmm_xmm_xmmm32 | Code::VEX_Vrcpss_xmm_xmm_xmmm32 => {
                Some((1, true, false))
            }
            _ => None,
        };
        if let Some((lane_count, scalar, has_ymm_hi)) = est {
            if estimate.is_some() {
                return false;
            }
            let Some(dst_index) = xmm_register_index(inst.op0_register()) else {
                return false;
            };
            estimate = Some((dst_index, lane_count, scalar, has_ymm_hi));
            estimate_dst_reg = Some(inst.op0_register());
            writers_of_estimate_dst = 1;
        } else if let Some(dst_reg) = estimate_dst_reg {
            if inst.op0_register() == dst_reg {
                writers_of_estimate_dst += 1;
            }
        }
    }

    let Some((dst, lane_count, scalar, has_ymm_hi)) = estimate else {
        return false;
    };
    if writers_of_estimate_dst != 1 {
        return false;
    }

    if mismatches.is_empty() || mismatches.len() > (if has_ymm_hi { 2 } else { 1 }) {
        return false;
    }
    for mismatch in mismatches {
        match mismatch {
            compare::Mismatch::Xmm { index, .. } if *index == dst => {}
            compare::Mismatch::YmmHi { index, .. } if has_ymm_hi && *index == dst => {}
            _ => return false,
        }
    }

    let mut cross = [0u8; 32];
    let mut reference_bytes = [0u8; 32];
    cross[..16].copy_from_slice(&cross86.xmm[dst]);
    reference_bytes[..16].copy_from_slice(&reference.xmm[dst]);
    if has_ymm_hi {
        cross[16..].copy_from_slice(&cross86.ymm_hi[dst]);
        reference_bytes[16..].copy_from_slice(&reference.ymm_hi[dst]);
    }

    if scalar && cross[4..16] != reference_bytes[4..16] {
        return false;
    }
    if !has_ymm_hi && cross[16..] != reference_bytes[16..] {
        return false;
    }

    (0..lane_count).all(|lane| {
        let base = lane * 4;
        let cross_bits = le_u32(&cross[base..base + 4]);
        let ref_bits = le_u32(&reference_bytes[base..base + 4]);
        sse_estimate_lane_matches(cross_bits, ref_bits)
    })
}

fn acceptable_vector_test_af_mismatch(
    case: &generate::GeneratedCase,
    mismatches: &[compare::Mismatch],
) -> bool {
    if mismatches.len() != 1 {
        return false;
    }
    let compare::Mismatch::Rflags {
        flag_name,
        cross86,
        reference,
    } = mismatches[0]
    else {
        return false;
    };
    if flag_name != "AF" || cross86 || !reference {
        return false;
    }

    let instructions = case_program_instructions(case);
    let Some(last_af_writer) = instructions.iter().rposition(|inst| {
        ((inst.rflags_modified() | inst.rflags_undefined()) & RflagsBits::AF) != 0
    }) else {
        return false;
    };

    if instructions[last_af_writer + 1..]
        .iter()
        .any(|inst| (inst.rflags_read() & RflagsBits::AF) != 0)
    {
        return false;
    }

    let inst = &instructions[last_af_writer];

    matches!(
        inst.code(),
        Code::Ptest_xmm_xmmm128
            | Code::VEX_Vptest_xmm_xmmm128
            | Code::VEX_Vptest_ymm_ymmm256
            | Code::VEX_Vtestps_xmm_xmmm128
            | Code::VEX_Vtestpd_xmm_xmmm128
            | Code::VEX_Vtestps_ymm_ymmm256
            | Code::VEX_Vtestpd_ymm_ymmm256
    )
}

fn case_program_instructions(case: &generate::GeneratedCase) -> Vec<Instruction> {
    if case.instructions.is_empty() {
        program::decode_request_program(&case.request)
    } else {
        case.instructions.clone()
    }
}

fn acceptable_reference_clts_sigill_mismatch(
    case: &generate::GeneratedCase,
    mismatches: &[compare::Mismatch],
) -> bool {
    if mismatches.len() != 1 {
        return false;
    }
    let compare::Mismatch::Fault {
        cross86_faulted,
        reference_faulted,
        cross86_signal,
        reference_signal,
        cross86_trap,
        ..
    } = mismatches[0]
    else {
        return false;
    };
    if !cross86_faulted
        || !reference_faulted
        || cross86_signal != 11
        || reference_signal != 4
        || cross86_trap != 13
    {
        return false;
    }

    let bytes = &case.request.code_bytes[..case.request.code_len as usize];
    let mut decoder = Decoder::with_ip(64, bytes, 0, DecoderOptions::NONE);
    let mut inst = Instruction::default();
    decoder.decode_out(&mut inst);
    decoder.last_error() == iced_x86::DecoderError::None
        && !decoder.can_decode()
        && inst.code() == Code::Clts
}

fn acceptable_xgetbv_superset_mismatch(
    case: &crosscheck::generate::GeneratedCase,
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &[compare::Mismatch],
) -> bool {
    let bytes = &case.request.code_bytes[..case.request.code_len as usize];
    let bits = match case.request.guest_mode {
        GuestMode::X86_64 => 64,
        GuestMode::X86 => 32,
    };
    let mut decoder = Decoder::with_ip(bits, bytes, 0, DecoderOptions::NONE);
    let mut inst = Instruction::default();
    let mut last_code = None;
    while decoder.can_decode() {
        decoder.decode_out(&mut inst);
        if decoder.last_error() != iced_x86::DecoderError::None {
            return false;
        }
        last_code = Some(inst.code());
    }
    if last_code != Some(Code::Xgetbv) {
        return false;
    }
    if mismatches.is_empty() || mismatches.len() > 2 {
        return false;
    }
    if mismatches
        .iter()
        .any(|m| !matches!(m, compare::Mismatch::Gpr { index: 0 | 2, .. }))
    {
        return false;
    }

    let cross_xcr0 = (cross86.gpr[2] << 32) | (cross86.gpr[0] & 0xffff_ffff);
    let reference_xcr0 = (reference.gpr[2] << 32) | (reference.gpr[0] & 0xffff_ffff);
    cross_xcr0 == 0x7 && (reference_xcr0 & 0x7) == 0x7
}

fn acceptable_rosetta_multibyte_nop_ud_mismatch(
    ref_runtime: crosscheck::probe::ReferenceRuntime,
    case: &generate::GeneratedCase,
    mismatches: &[compare::Mismatch],
) -> bool {
    if ref_runtime != crosscheck::probe::ReferenceRuntime::Rosetta2 || mismatches.len() != 1 {
        return false;
    }
    let compare::Mismatch::Fault {
        cross86_faulted,
        reference_faulted,
        cross86_signal,
        reference_signal,
        cross86_offset,
        reference_offset,
        ..
    } = mismatches[0]
    else {
        return false;
    };
    if cross86_faulted
        || !reference_faulted
        || cross86_signal != 0
        || reference_signal != 4
        || cross86_offset != 0
        || reference_offset != 0
    {
        return false;
    }

    let Some(inst) = case.instructions.first().copied() else {
        return false;
    };
    matches!(
        inst.code(),
        Code::Reservednop_rm16_r16_0F1F
            | Code::Reservednop_rm32_r32_0F1F
            | Code::Reservednop_rm64_r64_0F1F
    )
}

fn acceptable_rosetta_x87_env_admin_mismatch(
    ref_runtime: crosscheck::probe::ReferenceRuntime,
    case: &generate::GeneratedCase,
    mismatches: &[compare::Mismatch],
) -> bool {
    if ref_runtime != crosscheck::probe::ReferenceRuntime::Rosetta2 || mismatches.is_empty() {
        return false;
    }

    let Some(inst) = case
        .instructions
        .iter()
        .rev()
        .copied()
        .find(|inst| inst.code() != Code::Wait)
    else {
        return false;
    };

    match inst.code() {
        Code::Fldenv_m14byte
        | Code::Fldenv_m28byte
        | Code::Frstor_m94byte
        | Code::Frstor_m108byte => mismatches.iter().all(|mismatch| {
            matches!(
                mismatch,
                compare::Mismatch::FpStatus { .. }
                    | compare::Mismatch::FpControl { .. }
                    | compare::Mismatch::X87Top { .. }
                    | compare::Mismatch::X87Tag { .. }
                    | compare::Mismatch::X87Stack { .. }
            )
        }),
        Code::Fnstenv_m14byte
        | Code::Fnstenv_m28byte
        | Code::Fstenv_m14byte
        | Code::Fstenv_m28byte
        | Code::Fnsave_m94byte
        | Code::Fnsave_m108byte
        | Code::Fsave_m94byte
        | Code::Fsave_m108byte => {
            let rosetta_image_size = match inst.code() {
                Code::Fnstenv_m14byte
                | Code::Fnstenv_m28byte
                | Code::Fstenv_m14byte
                | Code::Fstenv_m28byte => 28usize,
                Code::Fnsave_m94byte
                | Code::Fnsave_m108byte
                | Code::Fsave_m94byte
                | Code::Fsave_m108byte => 108usize,
                _ => unreachable!("matched above"),
            };
            let Some(base_offset) =
                generate::request_memory_operand_offset(&case.request, &inst, rosetta_image_size)
            else {
                return false;
            };
            mismatches.iter().all(|mismatch| match mismatch {
                compare::Mismatch::Memory { offset, .. } => {
                    *offset >= base_offset && *offset < base_offset + rosetta_image_size
                }
                _ => false,
            })
        }
        _ => false,
    }
}

fn acceptable_rosetta_faulting_ret_target_fetch_mismatch(
    ref_runtime: crosscheck::probe::ReferenceRuntime,
    case: &generate::GeneratedCase,
    cross86_resp: &TestResponse,
    ref_resp: &TestResponse,
    mismatches: &[compare::Mismatch],
) -> bool {
    if ref_runtime != crosscheck::probe::ReferenceRuntime::Rosetta2
        || case.request.guest_mode != GuestMode::X86_64
        || !cross86_resp.faulted
        || !ref_resp.faulted
        || mismatches.is_empty()
    {
        return false;
    }

    let mut cur_off = 0u64;
    let Some((ret_off, inst)) = case
        .instructions
        .iter()
        .copied()
        .filter(|inst| inst.code() != Code::Wait)
        .map(|inst| {
            let off = cur_off;
            cur_off += inst.len() as u64;
            (off, inst)
        })
        .last()
    else {
        return false;
    };

    if !matches!(
        inst.code(),
        Code::Retnw | Code::Retnw_imm16 | Code::Retnq | Code::Retnq_imm16
    ) {
        return false;
    }

    let expected_ret_rip = guest_encode_rip_for_mode(case.request.guest_mode) + ret_off;
    let expected_rsp_delta = 8u64
        + match inst.code() {
            Code::Retnw_imm16 | Code::Retnq_imm16 => u64::from(inst.immediate16()),
            _ => 0,
        };

    if cross86_resp.fault_signal != 11
        || ref_resp.fault_signal != 11
        || cross86_resp.fault_addr != ref_resp.fault_addr
        || cross86_resp.fault_rip != expected_ret_rip
        || cross86_resp.final_rip != expected_ret_rip
        || ref_resp.final_rip != ref_resp.fault_addr
        || ref_resp.gpr[4] != cross86_resp.gpr[4].wrapping_add(expected_rsp_delta)
    {
        return false;
    }

    mismatches.iter().all(|mismatch| match mismatch {
        compare::Mismatch::Fault {
            cross86_faulted,
            reference_faulted,
            cross86_signal,
            reference_signal,
            cross86_addr,
            reference_addr,
            ..
        } => {
            *cross86_faulted
                && *reference_faulted
                && *cross86_signal == 11
                && *reference_signal == 11
                && *cross86_addr == *reference_addr
        }
        compare::Mismatch::Gpr { index, .. } => *index == runtime::context::Gpr::Rsp.index(),
        compare::Mismatch::FinalRip { .. } => true,
        _ => false,
    })
}

fn acceptable_rosetta_faulting_rotate_write_mismatch(
    ref_runtime: crosscheck::probe::ReferenceRuntime,
    case: &crosscheck::generate::GeneratedCase,
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &[compare::Mismatch],
) -> bool {
    if ref_runtime != crosscheck::probe::ReferenceRuntime::Rosetta2 {
        return false;
    }
    if case.request.mem_layout != crosscheck::state::MemoryLayout::ReadWriteThenReadOnly {
        return false;
    }
    if !cross86.faulted || reference.faulted {
        return false;
    }
    if mismatches.len() != 1 {
        return false;
    }
    if !matches!(
        mismatches[0],
        compare::Mismatch::Fault {
            cross86_faulted: true,
            reference_faulted: false,
            ..
        }
    ) {
        return false;
    }

    let Some(fault_offset) = mismatches.iter().find_map(|m| match m {
        compare::Mismatch::Fault { cross86_offset, .. } => Some(*cross86_offset as usize),
        _ => None,
    }) else {
        return false;
    };

    let faulting_code =
        case_instruction_at_offset(case, fault_offset as u64).map(|inst| inst.code());

    matches!(
        faulting_code,
        Some(
            Code::Rcl_rm8_1
                | Code::Rcl_rm8_imm8
                | Code::Rcl_rm8_CL
                | Code::Rcl_rm16_1
                | Code::Rcl_rm16_imm8
                | Code::Rcl_rm16_CL
                | Code::Rcl_rm32_1
                | Code::Rcl_rm32_imm8
                | Code::Rcl_rm32_CL
                | Code::Rcl_rm64_1
                | Code::Rcl_rm64_imm8
                | Code::Rcl_rm64_CL
                | Code::Rcr_rm8_1
                | Code::Rcr_rm8_imm8
                | Code::Rcr_rm8_CL
                | Code::Rcr_rm16_1
                | Code::Rcr_rm16_imm8
                | Code::Rcr_rm16_CL
                | Code::Rcr_rm32_1
                | Code::Rcr_rm32_imm8
                | Code::Rcr_rm32_CL
                | Code::Rcr_rm64_1
                | Code::Rcr_rm64_imm8
                | Code::Rcr_rm64_CL
        )
    )
}

fn acceptable_rosetta_faulting_memory_rmw_stale_flags_mismatch(
    ref_runtime: crosscheck::probe::ReferenceRuntime,
    case: &generate::GeneratedCase,
    cross86_resp: &TestResponse,
    ref_resp: &TestResponse,
    mismatches: &[compare::Mismatch],
) -> bool {
    if ref_runtime != crosscheck::probe::ReferenceRuntime::Rosetta2
        || !cross86_resp.faulted
        || !ref_resp.faulted
        || mismatches.is_empty()
    {
        return false;
    }
    if mismatches
        .iter()
        .any(|mismatch| !matches!(mismatch, compare::Mismatch::Rflags { .. }))
    {
        return false;
    }

    let fault_offset = cross86_resp
        .fault_rip
        .saturating_sub(guest_encode_rip_for_mode(case.request.guest_mode));
    let Some(inst) = case_instruction_at_offset(case, fault_offset) else {
        return false;
    };
    if !is_rosetta_stale_fault_flags_memory_rmw(&inst) {
        return false;
    }

    mismatches.iter().all(|mismatch| match mismatch {
        compare::Mismatch::Rflags {
            flag_name,
            cross86: _,
            reference,
        } => requested_flag_value(case.request.rflags, flag_name)
            .is_some_and(|requested| requested == *reference),
        _ => false,
    })
}

fn acceptable_rosetta_faulting_memory_cmp_neg_stale_flags_mismatch(
    ref_runtime: crosscheck::probe::ReferenceRuntime,
    case: &generate::GeneratedCase,
    cross86_resp: &TestResponse,
    ref_resp: &TestResponse,
    mismatches: &[compare::Mismatch],
) -> bool {
    if ref_runtime != crosscheck::probe::ReferenceRuntime::Rosetta2
        || !cross86_resp.faulted
        || !ref_resp.faulted
        || mismatches.is_empty()
    {
        return false;
    }
    if mismatches
        .iter()
        .any(|mismatch| !matches!(mismatch, compare::Mismatch::Rflags { .. }))
    {
        return false;
    }

    let fault_offset = cross86_resp
        .fault_rip
        .saturating_sub(guest_encode_rip_for_mode(case.request.guest_mode));
    let Some(inst) = case_instruction_at_offset(case, fault_offset) else {
        return false;
    };

    is_memory_op_kind(inst.op0_kind()) && matches!(inst.mnemonic(), Mnemonic::Cmp | Mnemonic::Neg)
}

fn acceptable_rosetta_faulting_memory_rmw_flags_only_mismatch(
    ref_runtime: crosscheck::probe::ReferenceRuntime,
    case: &generate::GeneratedCase,
    cross86_resp: &TestResponse,
    ref_resp: &TestResponse,
    mismatches: &[compare::Mismatch],
) -> bool {
    if ref_runtime != crosscheck::probe::ReferenceRuntime::Rosetta2
        || !cross86_resp.faulted
        || !ref_resp.faulted
        || mismatches.is_empty()
    {
        return false;
    }
    if mismatches
        .iter()
        .any(|mismatch| !matches!(mismatch, compare::Mismatch::Rflags { .. }))
    {
        return false;
    }

    let fault_offset = cross86_resp
        .fault_rip
        .saturating_sub(guest_encode_rip_for_mode(case.request.guest_mode));
    let Some(inst) = case_instruction_at_offset(case, fault_offset) else {
        return false;
    };
    is_rosetta_stale_fault_flags_memory_rmw(&inst)
}

fn acceptable_rosetta_fld_sti_c1_mismatch(
    ref_runtime: crosscheck::probe::ReferenceRuntime,
    case: &generate::GeneratedCase,
    mismatches: &[compare::Mismatch],
) -> bool {
    if ref_runtime != crosscheck::probe::ReferenceRuntime::Rosetta2 || mismatches.is_empty() {
        return false;
    }
    if !case
        .instructions
        .iter()
        .any(|inst| inst.code() == Code::Fld_sti)
    {
        return false;
    }

    mismatches.iter().all(|mismatch| match mismatch {
        compare::Mismatch::FpStatus { cross86, reference } => (*cross86 ^ *reference) == 0x0200,
        compare::Mismatch::Gpr {
            index,
            cross86,
            reference,
            ..
        } => *index == runtime::context::Gpr::Rax.index() && (*cross86 ^ *reference) == 0x0200,
        _ => false,
    })
}

fn acceptable_rosetta_fsqrt_precision_mismatch(
    ref_runtime: crosscheck::probe::ReferenceRuntime,
    case: &generate::GeneratedCase,
    cross86_resp: &TestResponse,
    ref_resp: &TestResponse,
    mismatches: &[compare::Mismatch],
) -> bool {
    if ref_runtime != crosscheck::probe::ReferenceRuntime::Rosetta2 {
        return false;
    }
    let instructions = case_program_instructions(case);
    if !instructions.iter().any(|inst| inst.code() == Code::Fsqrt) {
        return false;
    }

    if !mismatches.is_empty()
        && mismatches.iter().all(|mismatch| match mismatch {
            compare::Mismatch::X87Stack {
                cross86, reference, ..
            } => cross86.abs_diff(*reference) == 1,
            compare::Mismatch::FpStatus { cross86, reference } => (*cross86 ^ *reference) == 0x0200,
            compare::Mismatch::Gpr {
                index,
                cross86,
                reference,
                ..
            } => *index == runtime::context::Gpr::Rax.index() && (*cross86 ^ *reference) == 0x0200,
            _ => false,
        })
    {
        return true;
    }

    if instructions.len() != 3 {
        return false;
    }
    if !matches!(
        (
            instructions[0].code(),
            instructions[1].code(),
            instructions[2].code()
        ),
        (Code::Fld_m64fp, Code::Fsqrt, Code::Fstp_m64fp)
    ) {
        return false;
    }
    let Some(load_off) =
        generate::request_memory_operand_offset(&case.request, &instructions[0], 8)
    else {
        return false;
    };
    let Some(store_off) =
        generate::request_memory_operand_offset(&case.request, &instructions[2], 8)
    else {
        return false;
    };
    let load_bits = le_u64(&case.request.mem_init[load_off..load_off + 8]);
    let input = f64::from_bits(load_bits);
    if !input.is_finite() || input.is_sign_negative() {
        return false;
    }
    let expected = input.sqrt();
    if !expected.is_finite() || expected * expected != input {
        return false;
    }
    let expected_bits = expected.to_bits();
    let expected_bytes = expected_bits.to_le_bytes();
    if cross86_resp.mem_out[store_off..store_off + 8] != expected_bytes {
        return false;
    }

    let reference_bits = le_u64(&ref_resp.mem_out[store_off..store_off + 8]);
    if reference_bits < expected_bits {
        return false;
    }

    let pe_bit = 1u16 << 5;
    let c1_bit = 1u16 << 9;
    let allowed_status = pe_bit | c1_bit;
    let mut saw_fp_status = false;
    let mut saw_store_byte = false;
    let mut saw_c1 = false;
    for mismatch in mismatches {
        match mismatch {
            compare::Mismatch::FpStatus { cross86, reference } => {
                if *cross86 != 0 {
                    return false;
                }
                if (*reference & !allowed_status) != 0 || (*reference & pe_bit) == 0 {
                    return false;
                }
                saw_fp_status = true;
                saw_c1 = (*reference & c1_bit) != 0;
            }
            compare::Mismatch::Memory { offset, .. } => {
                if *offset < store_off || *offset >= store_off + 8 {
                    return false;
                }
                saw_store_byte = true;
            }
            _ => return false,
        }
    }
    if saw_c1 && reference_bits == expected_bits {
        return false;
    }
    if saw_store_byte && reference_bits == expected_bits {
        return false;
    }
    saw_fp_status
}

fn acceptable_x87_status_export_internal_state_mismatch(
    case: &crosscheck::generate::GeneratedCase,
    mismatches: &[compare::Mismatch],
) -> bool {
    let _ = case;
    let _ = mismatches;
    false
}

fn is_memory_op_kind(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Memory
            | OpKind::MemorySegSI
            | OpKind::MemorySegESI
            | OpKind::MemorySegRSI
            | OpKind::MemorySegDI
            | OpKind::MemorySegEDI
            | OpKind::MemorySegRDI
            | OpKind::MemoryESDI
            | OpKind::MemoryESEDI
            | OpKind::MemoryESRDI
    )
}

fn case_instruction_at_offset(case: &generate::GeneratedCase, offset: u64) -> Option<Instruction> {
    program::instruction_at_offset(&case.request, offset).or_else(|| {
        let mut cur = 0u64;
        case.instructions.iter().find_map(|inst| {
            let here = cur;
            cur += inst.len() as u64;
            (here == offset).then_some(*inst)
        })
    })
}

fn guest_encode_rip_for_mode(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86_64 => 0x5000_2000_0000,
        GuestMode::X86 => 0x0020_0000,
    }
}

fn requested_flag_value(rflags: u64, flag_name: &str) -> Option<bool> {
    let bit = match flag_name {
        "CF" => 1 << 0,
        "PF" => 1 << 2,
        "AF" => 1 << 4,
        "ZF" => 1 << 6,
        "SF" => 1 << 7,
        "OF" => 1 << 11,
        _ => return None,
    };
    Some((rflags & bit) != 0)
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum InstructionFormHit {
    LockCmpxchgRm8R8,
    LockCmpxchgRm16R16,
    LockCmpxchgRm32R32,
    LockCmpxchgRm64R64,
    LockXaddRm8R8,
    LockXaddRm16R16,
    LockXaddRm32R32,
    LockXaddRm64R64,
}

impl InstructionFormHit {
    fn label(self) -> &'static str {
        match self {
            InstructionFormHit::LockCmpxchgRm8R8 => "lock-cmpxchg-rm8-r8-mem",
            InstructionFormHit::LockCmpxchgRm16R16 => "lock-cmpxchg-rm16-r16-mem",
            InstructionFormHit::LockCmpxchgRm32R32 => "lock-cmpxchg-rm32-r32-mem",
            InstructionFormHit::LockCmpxchgRm64R64 => "lock-cmpxchg-rm64-r64-mem",
            InstructionFormHit::LockXaddRm8R8 => "lock-xadd-rm8-r8-mem",
            InstructionFormHit::LockXaddRm16R16 => "lock-xadd-rm16-r16-mem",
            InstructionFormHit::LockXaddRm32R32 => "lock-xadd-rm32-r32-mem",
            InstructionFormHit::LockXaddRm64R64 => "lock-xadd-rm64-r64-mem",
        }
    }
}

const REQUIRED_INSTRUCTION_FORM_HITS: &[InstructionFormHit] = &[
    InstructionFormHit::LockCmpxchgRm8R8,
    InstructionFormHit::LockCmpxchgRm16R16,
    InstructionFormHit::LockCmpxchgRm32R32,
    InstructionFormHit::LockCmpxchgRm64R64,
    InstructionFormHit::LockXaddRm8R8,
    InstructionFormHit::LockXaddRm16R16,
    InstructionFormHit::LockXaddRm32R32,
    InstructionFormHit::LockXaddRm64R64,
];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum MemoryShapeHit {
    RmNoBaseDisp,
    RmBaseLargeDisp,
    RmNegativeDisp,
    RmIndexed,
    RmSpecialBase,
    MoffsAbsolute,
    ReadonlyFaultWindow,
    SignedImm9Load8,
    SignedImm9Store8,
    SignedImm9Load16Unaligned,
    SignedImm9Store16Unaligned,
    SignedImm9Load32Unaligned,
    SignedImm9Store32Unaligned,
    SignedImm9Load64Unaligned,
    SignedImm9Store64Unaligned,
}

impl MemoryShapeHit {
    fn label(self) -> &'static str {
        match self {
            MemoryShapeHit::RmNoBaseDisp => "rm-no-base-disp",
            MemoryShapeHit::RmBaseLargeDisp => "rm-base-large-disp",
            MemoryShapeHit::RmNegativeDisp => "rm-negative-disp",
            MemoryShapeHit::RmIndexed => "rm-indexed",
            MemoryShapeHit::RmSpecialBase => "rm-special-base",
            MemoryShapeHit::MoffsAbsolute => "moffs-absolute",
            MemoryShapeHit::ReadonlyFaultWindow => "readonly-fault-window",
            MemoryShapeHit::SignedImm9Load8 => "signed-imm9-load8",
            MemoryShapeHit::SignedImm9Store8 => "signed-imm9-store8",
            MemoryShapeHit::SignedImm9Load16Unaligned => "signed-imm9-load16-unaligned",
            MemoryShapeHit::SignedImm9Store16Unaligned => "signed-imm9-store16-unaligned",
            MemoryShapeHit::SignedImm9Load32Unaligned => "signed-imm9-load32-unaligned",
            MemoryShapeHit::SignedImm9Store32Unaligned => "signed-imm9-store32-unaligned",
            MemoryShapeHit::SignedImm9Load64Unaligned => "signed-imm9-load64-unaligned",
            MemoryShapeHit::SignedImm9Store64Unaligned => "signed-imm9-store64-unaligned",
        }
    }
}

const BASE_MEMORY_SHAPE_HITS: &[MemoryShapeHit] = &[
    MemoryShapeHit::RmNoBaseDisp,
    MemoryShapeHit::RmBaseLargeDisp,
    MemoryShapeHit::RmNegativeDisp,
    MemoryShapeHit::RmIndexed,
    MemoryShapeHit::RmSpecialBase,
    MemoryShapeHit::MoffsAbsolute,
    MemoryShapeHit::ReadonlyFaultWindow,
    MemoryShapeHit::SignedImm9Load8,
    MemoryShapeHit::SignedImm9Store8,
    MemoryShapeHit::SignedImm9Load16Unaligned,
    MemoryShapeHit::SignedImm9Store16Unaligned,
    MemoryShapeHit::SignedImm9Load32Unaligned,
    MemoryShapeHit::SignedImm9Store32Unaligned,
];

fn required_memory_shape_hits(guest_mode: GuestMode) -> BTreeSet<MemoryShapeHit> {
    let mut hits = BASE_MEMORY_SHAPE_HITS
        .iter()
        .copied()
        .collect::<BTreeSet<_>>();
    if guest_mode == GuestMode::X86_64 {
        hits.insert(MemoryShapeHit::SignedImm9Load64Unaligned);
        hits.insert(MemoryShapeHit::SignedImm9Store64Unaligned);
    }
    hits
}

fn instruction_form_hit(inst: &Instruction) -> Option<InstructionFormHit> {
    if !inst.has_lock_prefix() || !is_memory_op_kind(inst.op0_kind()) {
        return None;
    }
    match inst.code() {
        Code::Cmpxchg_rm8_r8 => Some(InstructionFormHit::LockCmpxchgRm8R8),
        Code::Cmpxchg_rm16_r16 => Some(InstructionFormHit::LockCmpxchgRm16R16),
        Code::Cmpxchg_rm32_r32 => Some(InstructionFormHit::LockCmpxchgRm32R32),
        Code::Cmpxchg_rm64_r64 => Some(InstructionFormHit::LockCmpxchgRm64R64),
        Code::Xadd_rm8_r8 => Some(InstructionFormHit::LockXaddRm8R8),
        Code::Xadd_rm16_r16 => Some(InstructionFormHit::LockXaddRm16R16),
        Code::Xadd_rm32_r32 => Some(InstructionFormHit::LockXaddRm32R32),
        Code::Xadd_rm64_r64 => Some(InstructionFormHit::LockXaddRm64R64),
        _ => None,
    }
}

fn memory_shape_hits_for_instruction(
    case: &generate::GeneratedCase,
    inst: &Instruction,
) -> Vec<MemoryShapeHit> {
    if !instruction_has_memory_operand(inst) {
        return Vec::new();
    }

    let mut hits = BTreeSet::new();
    if is_moffs_code(inst.code()) {
        hits.insert(MemoryShapeHit::MoffsAbsolute);
    } else if !inst.is_ip_rel_memory_operand() {
        let base = inst.memory_base();
        let index = inst.memory_index();
        let disp = memory_disp_i64(case.request.guest_mode, inst);
        if base == Register::None && index == Register::None {
            hits.insert(MemoryShapeHit::RmNoBaseDisp);
        }
        if base != Register::None && disp.unsigned_abs() > 0x0fff {
            hits.insert(MemoryShapeHit::RmBaseLargeDisp);
        }
        if disp < 0 {
            hits.insert(MemoryShapeHit::RmNegativeDisp);
        }
        if index != Register::None {
            hits.insert(MemoryShapeHit::RmIndexed);
        }
        if matches!(
            base,
            Register::RBP
                | Register::EBP
                | Register::RSP
                | Register::ESP
                | Register::R12
                | Register::R12D
                | Register::R13
                | Register::R13D
        ) {
            hits.insert(MemoryShapeHit::RmSpecialBase);
        }
        if let Some(shape) = signed_imm9_shape(inst, disp, base, index) {
            hits.insert(shape);
        }
    }

    if case.request.mem_layout == MemoryLayout::ReadWriteThenReadOnly
        && let Some(offset) = generate::request_memory_operand_offset(&case.request, inst, 1)
        && offset >= (case.request.mem_len as usize / 2)
    {
        hits.insert(MemoryShapeHit::ReadonlyFaultWindow);
    }

    hits.into_iter().collect()
}

fn signed_imm9_shape(
    inst: &Instruction,
    disp: i64,
    base: Register,
    index: Register,
) -> Option<MemoryShapeHit> {
    if base == Register::None || index != Register::None || !(-256..=255).contains(&disp) {
        return None;
    }
    if disp >= 0 {
        return None;
    }

    let (bytes, writes) = mov_mem_access(inst.code())?;
    if bytes > 1 && (disp & (bytes as i64 - 1)) == 0 {
        return None;
    }

    Some(match (bytes, writes) {
        (1, false) => MemoryShapeHit::SignedImm9Load8,
        (1, true) => MemoryShapeHit::SignedImm9Store8,
        (2, false) => MemoryShapeHit::SignedImm9Load16Unaligned,
        (2, true) => MemoryShapeHit::SignedImm9Store16Unaligned,
        (4, false) => MemoryShapeHit::SignedImm9Load32Unaligned,
        (4, true) => MemoryShapeHit::SignedImm9Store32Unaligned,
        (8, false) => MemoryShapeHit::SignedImm9Load64Unaligned,
        (8, true) => MemoryShapeHit::SignedImm9Store64Unaligned,
        _ => return None,
    })
}

fn memory_disp_i64(guest_mode: GuestMode, inst: &Instruction) -> i64 {
    match guest_mode {
        GuestMode::X86_64 => inst.memory_displacement64() as i64,
        GuestMode::X86 => (inst.memory_displacement64() as u32 as i32) as i64,
    }
}

fn mov_mem_access(code: Code) -> Option<(usize, bool)> {
    Some(match code {
        Code::Mov_r8_rm8 => (1, false),
        Code::Mov_rm8_r8 => (1, true),
        Code::Mov_r16_rm16 => (2, false),
        Code::Mov_rm16_r16 => (2, true),
        Code::Mov_r32_rm32 => (4, false),
        Code::Mov_rm32_r32 => (4, true),
        Code::Mov_r64_rm64 => (8, false),
        Code::Mov_rm64_r64 => (8, true),
        _ => return None,
    })
}

fn instruction_has_memory_operand(inst: &Instruction) -> bool {
    (0..inst.op_count()).any(|operand| is_memory_op_kind(inst.op_kind(operand)))
}

fn is_moffs_code(code: Code) -> bool {
    matches!(
        code,
        Code::Mov_AL_moffs8
            | Code::Mov_AX_moffs16
            | Code::Mov_EAX_moffs32
            | Code::Mov_RAX_moffs64
            | Code::Mov_moffs8_AL
            | Code::Mov_moffs16_AX
            | Code::Mov_moffs32_EAX
            | Code::Mov_moffs64_RAX
    )
}

fn coverage_code_for_instruction_form(form: InstructionFormHit) -> Code {
    match form {
        InstructionFormHit::LockCmpxchgRm8R8 => Code::Cmpxchg_rm8_r8,
        InstructionFormHit::LockCmpxchgRm16R16 => Code::Cmpxchg_rm16_r16,
        InstructionFormHit::LockCmpxchgRm32R32 => Code::Cmpxchg_rm32_r32,
        InstructionFormHit::LockCmpxchgRm64R64 => Code::Cmpxchg_rm64_r64,
        InstructionFormHit::LockXaddRm8R8 => Code::Xadd_rm8_r8,
        InstructionFormHit::LockXaddRm16R16 => Code::Xadd_rm16_r16,
        InstructionFormHit::LockXaddRm32R32 => Code::Xadd_rm32_r32,
        InstructionFormHit::LockXaddRm64R64 => Code::Xadd_rm64_r64,
    }
}

fn prioritized_coverage_codes(
    auditable_codes: &BTreeSet<Code>,
    instruction_form_hits: &BTreeMap<InstructionFormHit, u64>,
    rng: &mut StdRng,
) -> VecDeque<Code> {
    let hit_forms = instruction_form_hits
        .keys()
        .copied()
        .collect::<BTreeSet<_>>();
    let mut prioritized = REQUIRED_INSTRUCTION_FORM_HITS
        .iter()
        .copied()
        .filter(|form| !hit_forms.contains(form))
        .map(coverage_code_for_instruction_form)
        .filter(|code| auditable_codes.contains(code))
        .collect::<Vec<_>>();
    let mut remaining = auditable_codes
        .iter()
        .copied()
        .filter(|code| !prioritized.contains(code))
        .collect::<Vec<_>>();
    prioritized.shuffle(rng);
    remaining.shuffle(rng);
    prioritized.extend(remaining);
    prioritized.into()
}

fn is_rosetta_stale_fault_flags_memory_rmw(inst: &Instruction) -> bool {
    !inst.has_lock_prefix()
        && is_memory_op_kind(inst.op0_kind())
        && matches!(
            inst.mnemonic(),
            Mnemonic::Add
                | Mnemonic::Or
                | Mnemonic::Adc
                | Mnemonic::Sbb
                | Mnemonic::And
                | Mnemonic::Sub
                | Mnemonic::Xor
                | Mnemonic::Inc
                | Mnemonic::Dec
                | Mnemonic::Neg
        )
}

fn rotate_effective_count_is_zero(case: &generate::GeneratedCase, inst: &Instruction) -> bool {
    let raw_count = match inst.code() {
        Code::Rol_rm8_imm8
        | Code::Rol_rm16_imm8
        | Code::Rol_rm32_imm8
        | Code::Rol_rm64_imm8
        | Code::Ror_rm8_imm8
        | Code::Ror_rm16_imm8
        | Code::Ror_rm32_imm8
        | Code::Ror_rm64_imm8
        | Code::Rcl_rm8_imm8
        | Code::Rcl_rm16_imm8
        | Code::Rcl_rm32_imm8
        | Code::Rcl_rm64_imm8
        | Code::Rcr_rm8_imm8
        | Code::Rcr_rm16_imm8
        | Code::Rcr_rm32_imm8
        | Code::Rcr_rm64_imm8 => inst.immediate8() as u32,
        Code::Rol_rm8_CL
        | Code::Rol_rm16_CL
        | Code::Rol_rm32_CL
        | Code::Rol_rm64_CL
        | Code::Ror_rm8_CL
        | Code::Ror_rm16_CL
        | Code::Ror_rm32_CL
        | Code::Ror_rm64_CL
        | Code::Rcl_rm8_CL
        | Code::Rcl_rm16_CL
        | Code::Rcl_rm32_CL
        | Code::Rcl_rm64_CL
        | Code::Rcr_rm8_CL
        | Code::Rcr_rm16_CL
        | Code::Rcr_rm32_CL
        | Code::Rcr_rm64_CL => (case.request.gpr[1] & 0xff) as u32,
        _ => return false,
    };

    match inst.code() {
        Code::Rol_rm8_imm8 | Code::Rol_rm8_CL | Code::Ror_rm8_imm8 | Code::Ror_rm8_CL => {
            (raw_count & 0x1f) % 8 == 0
        }
        Code::Rol_rm16_imm8 | Code::Rol_rm16_CL | Code::Ror_rm16_imm8 | Code::Ror_rm16_CL => {
            (raw_count & 0x1f) % 16 == 0
        }
        Code::Rol_rm32_imm8 | Code::Rol_rm32_CL | Code::Ror_rm32_imm8 | Code::Ror_rm32_CL => {
            (raw_count & 0x1f) == 0
        }
        Code::Rol_rm64_imm8 | Code::Rol_rm64_CL | Code::Ror_rm64_imm8 | Code::Ror_rm64_CL => {
            (raw_count & 0x3f) == 0
        }
        Code::Rcl_rm8_imm8 | Code::Rcl_rm8_CL | Code::Rcr_rm8_imm8 | Code::Rcr_rm8_CL => {
            (raw_count & 0x1f) % 9 == 0
        }
        Code::Rcl_rm16_imm8 | Code::Rcl_rm16_CL | Code::Rcr_rm16_imm8 | Code::Rcr_rm16_CL => {
            (raw_count & 0x1f) % 17 == 0
        }
        Code::Rcl_rm32_imm8 | Code::Rcl_rm32_CL | Code::Rcr_rm32_imm8 | Code::Rcr_rm32_CL => {
            (raw_count & 0x1f) == 0
        }
        Code::Rcl_rm64_imm8 | Code::Rcl_rm64_CL | Code::Rcr_rm64_imm8 | Code::Rcr_rm64_CL => {
            (raw_count & 0x3f) == 0
        }
        _ => false,
    }
}

fn acceptable_reference_faulting_zero_effective_rotate_mismatch(
    case: &generate::GeneratedCase,
    mismatches: &[compare::Mismatch],
) -> bool {
    if mismatches.len() != 1 {
        return false;
    }
    let compare::Mismatch::Fault {
        cross86_faulted,
        reference_faulted,
        reference_offset,
        ..
    } = mismatches[0]
    else {
        return false;
    };
    if cross86_faulted || !reference_faulted {
        return false;
    }

    let Some(inst) = case_instruction_at_offset(case, reference_offset) else {
        return false;
    };

    is_memory_op_kind(inst.op0_kind()) && rotate_effective_count_is_zero(case, &inst)
}

fn shift_effective_count_is_zero(case: &generate::GeneratedCase, inst: &Instruction) -> bool {
    let raw_count = match inst.code() {
        Code::Shl_rm8_imm8
        | Code::Sal_rm8_imm8
        | Code::Shr_rm8_imm8
        | Code::Sar_rm8_imm8
        | Code::Shl_rm16_imm8
        | Code::Sal_rm16_imm8
        | Code::Shr_rm16_imm8
        | Code::Sar_rm16_imm8
        | Code::Shl_rm32_imm8
        | Code::Sal_rm32_imm8
        | Code::Shr_rm32_imm8
        | Code::Sar_rm32_imm8
        | Code::Shld_rm16_r16_imm8
        | Code::Shrd_rm16_r16_imm8
        | Code::Shld_rm32_r32_imm8
        | Code::Shrd_rm32_r32_imm8 => inst.immediate8() as u32 & 0x1f,
        Code::Shl_rm64_imm8
        | Code::Sal_rm64_imm8
        | Code::Shr_rm64_imm8
        | Code::Sar_rm64_imm8
        | Code::Shld_rm64_r64_imm8
        | Code::Shrd_rm64_r64_imm8 => inst.immediate8() as u32 & 0x3f,
        Code::Shl_rm8_CL
        | Code::Sal_rm8_CL
        | Code::Shr_rm8_CL
        | Code::Sar_rm8_CL
        | Code::Shl_rm16_CL
        | Code::Sal_rm16_CL
        | Code::Shr_rm16_CL
        | Code::Sar_rm16_CL
        | Code::Shld_rm16_r16_CL
        | Code::Shrd_rm16_r16_CL
        | Code::Shld_rm32_r32_CL
        | Code::Shrd_rm32_r32_CL
        | Code::Shl_rm32_CL
        | Code::Sal_rm32_CL
        | Code::Shr_rm32_CL
        | Code::Sar_rm32_CL => (case.request.gpr[1] & 0xff) as u32 & 0x1f,
        Code::Shld_rm64_r64_CL
        | Code::Shrd_rm64_r64_CL
        | Code::Shl_rm64_CL
        | Code::Sal_rm64_CL
        | Code::Shr_rm64_CL
        | Code::Sar_rm64_CL => (case.request.gpr[1] & 0xff) as u32 & 0x3f,
        _ => return false,
    };
    raw_count == 0
}

fn is_memory_shift_or_double_shift(inst: &Instruction) -> bool {
    is_memory_op_kind(inst.op0_kind())
        && matches!(
            inst.code(),
            Code::Shl_rm8_imm8
                | Code::Shl_rm8_CL
                | Code::Sal_rm8_imm8
                | Code::Sal_rm8_CL
                | Code::Shr_rm8_imm8
                | Code::Shr_rm8_CL
                | Code::Sar_rm8_imm8
                | Code::Sar_rm8_CL
                | Code::Shl_rm16_imm8
                | Code::Shl_rm16_CL
                | Code::Sal_rm16_imm8
                | Code::Sal_rm16_CL
                | Code::Shr_rm16_imm8
                | Code::Shr_rm16_CL
                | Code::Sar_rm16_imm8
                | Code::Sar_rm16_CL
                | Code::Shl_rm32_imm8
                | Code::Shl_rm32_CL
                | Code::Sal_rm32_imm8
                | Code::Sal_rm32_CL
                | Code::Shr_rm32_imm8
                | Code::Shr_rm32_CL
                | Code::Sar_rm32_imm8
                | Code::Sar_rm32_CL
                | Code::Shl_rm64_imm8
                | Code::Shl_rm64_CL
                | Code::Sal_rm64_imm8
                | Code::Sal_rm64_CL
                | Code::Shr_rm64_imm8
                | Code::Shr_rm64_CL
                | Code::Sar_rm64_imm8
                | Code::Sar_rm64_CL
                | Code::Shld_rm16_r16_imm8
                | Code::Shld_rm16_r16_CL
                | Code::Shld_rm32_r32_imm8
                | Code::Shld_rm32_r32_CL
                | Code::Shld_rm64_r64_imm8
                | Code::Shld_rm64_r64_CL
                | Code::Shrd_rm16_r16_imm8
                | Code::Shrd_rm16_r16_CL
                | Code::Shrd_rm32_r32_imm8
                | Code::Shrd_rm32_r32_CL
                | Code::Shrd_rm64_r64_imm8
                | Code::Shrd_rm64_r64_CL
        )
}

fn acceptable_reference_faulting_zero_effective_shift_mismatch(
    case: &generate::GeneratedCase,
    mismatches: &[compare::Mismatch],
) -> bool {
    if mismatches.len() != 1 {
        return false;
    }
    let compare::Mismatch::Fault {
        cross86_faulted,
        reference_faulted,
        reference_offset,
        ..
    } = mismatches[0]
    else {
        return false;
    };
    if cross86_faulted || !reference_faulted {
        return false;
    }

    let Some(inst) = case_instruction_at_offset(case, reference_offset) else {
        return false;
    };

    is_memory_shift_or_double_shift(&inst) && shift_effective_count_is_zero(case, &inst)
}

fn acceptable_fxsave_pointer_mismatch(
    case: &generate::GeneratedCase,
    mismatches: &[compare::Mismatch],
) -> bool {
    let Some(first) = case.instructions.first() else {
        return false;
    };
    if !matches!(
        first.code(),
        iced_x86::Code::Fxsave_m512byte | iced_x86::Code::Fxsave64_m512byte
    ) {
        return false;
    }
    if mismatches.is_empty() {
        return false;
    }

    let mut min_offset = usize::MAX;
    let mut max_offset = 0usize;
    for mismatch in mismatches {
        let compare::Mismatch::Memory {
            offset,
            cross86,
            reference: _,
        } = mismatch
        else {
            return false;
        };
        if *cross86 != 0 {
            return false;
        }
        min_offset = min_offset.min(*offset);
        max_offset = max_offset.max(*offset);
    }

    min_offset != usize::MAX && min_offset % 16 == 8 && (max_offset - min_offset) < 16
}

fn xmm_register_index(reg: Register) -> Option<usize> {
    match reg {
        Register::XMM0 | Register::YMM0 => Some(0),
        Register::XMM1 | Register::YMM1 => Some(1),
        Register::XMM2 | Register::YMM2 => Some(2),
        Register::XMM3 | Register::YMM3 => Some(3),
        Register::XMM4 | Register::YMM4 => Some(4),
        Register::XMM5 | Register::YMM5 => Some(5),
        Register::XMM6 | Register::YMM6 => Some(6),
        Register::XMM7 | Register::YMM7 => Some(7),
        Register::XMM8 | Register::YMM8 => Some(8),
        Register::XMM9 | Register::YMM9 => Some(9),
        Register::XMM10 | Register::YMM10 => Some(10),
        Register::XMM11 | Register::YMM11 => Some(11),
        Register::XMM12 | Register::YMM12 => Some(12),
        Register::XMM13 | Register::YMM13 => Some(13),
        Register::XMM14 | Register::YMM14 => Some(14),
        Register::XMM15 | Register::YMM15 => Some(15),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::MemoryOperand;

    #[test]
    fn boundary_matrix_covers_small_and_power_of_two_edges() {
        let unique = BOUNDARY_CONFIGS
            .iter()
            .map(|config| {
                assert!(config.instruction_limit != 0);
                assert!(config.block_limit != 0);
                (
                    config.instruction_limit,
                    config.block_limit,
                    config.block_link_enabled,
                )
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(unique.len(), BOUNDARY_CONFIGS.len());
        for limit in [1, 2, 3, 4, 255, 256, 257] {
            assert!(
                BOUNDARY_CONFIGS
                    .iter()
                    .any(|config| config.instruction_limit == limit)
            );
        }
        assert!(
            BOUNDARY_CONFIGS
                .iter()
                .any(|config| config.block_link_enabled)
        );
        assert!(
            BOUNDARY_CONFIGS
                .iter()
                .any(|config| !config.block_link_enabled)
        );
    }

    #[test]
    fn boundary_comparison_ignores_general_protection_fault_address() {
        let mut response = TestResponse {
            faulted: true,
            fault_trap: runtime::fault::TrapVector::Gp as u8,
            fault_si_code: isa_tests::linux_exception::SI_KERNEL,
            fault_addr: 0x1234,
            ..TestResponse::default()
        };
        canonicalize_boundary_response(&mut response);
        assert_eq!(response.fault_addr, 0);

        response.fault_trap = runtime::fault::TrapVector::Pf as u8;
        response.fault_addr = 0x5678;
        canonicalize_boundary_response(&mut response);
        assert_eq!(response.fault_addr, 0x5678);
    }

    #[test]
    fn opcode_filter_matches_iced_code_names_case_insensitively() {
        let code = Code::VEX_Vfmadd213ps_ymm_ymm_ymmm256;
        assert!(opcode_matches_filter(code, None));
        assert!(opcode_matches_filter(code, Some("vfmadd213ps")));
        assert!(opcode_matches_filter(code, Some("VEX_VFMADD")));
        assert!(!opcode_matches_filter(code, Some("vfmsub")));
        assert!(opcode_filter_targets_fma(Some("Vfmadd213ps")));
        assert!(!opcode_filter_targets_fma(Some("vsubps")));
        assert!(!opcode_filter_targets_fma(None));
        assert!(!opcode_matches_filter(
            Code::D3NOW_Pfmax_mm_mmm64,
            Some("fma")
        ));
    }

    fn runner_config_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "cross86-crosscheck-{}-{name}.txt",
            std::process::id()
        ))
    }

    #[test]
    fn parses_x86_runner_config_with_port() {
        let path = runner_config_path("runner-with-port");
        fs::write(&path, "192.0.2.10:2222\nrunner\nsecret\n").expect("write config");

        let config = read_x86_runner_config(&path).expect("parse config");
        assert_eq!(config.host, "192.0.2.10");
        assert_eq!(config.port.as_deref(), Some("2222"));
        assert_eq!(config.user, "runner");
        assert_eq!(config.password.as_deref(), Some("secret"));
        assert_eq!(config.ssh_dest(), "runner@192.0.2.10");
        fs::remove_file(path).expect("remove config");
    }

    #[test]
    fn parses_x86_runner_config_without_port_or_password() {
        let path = runner_config_path("runner-without-port");
        fs::write(&path, "example.invalid\nrunner\n").expect("write config");

        let config = read_x86_runner_config(&path).expect("parse config");
        assert_eq!(config.host, "example.invalid");
        assert_eq!(config.port, None);
        assert_eq!(config.user, "runner");
        assert_eq!(config.password, None);
        assert_eq!(config.ssh_dest(), "runner@example.invalid");
        fs::remove_file(path).expect("remove config");
    }

    fn test_x86_runner_config(password: Option<&str>) -> X86RunnerConfig {
        X86RunnerConfig {
            source: PathBuf::from("x86-runner.txt"),
            host: "example.invalid".to_owned(),
            port: Some("2222".to_owned()),
            user: "runner".to_owned(),
            password: password.map(str::to_owned),
        }
    }

    fn command_args(command: &Command) -> Vec<String> {
        command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect()
    }

    #[test]
    fn auto_runner_ssh_uses_batch_mode_without_password() {
        let config = test_x86_runner_config(None);
        let command = remote_command_base(&config, "ssh");
        let args = command_args(&command);

        assert_eq!(command.get_program().to_string_lossy(), "ssh");
        assert!(
            args.windows(2)
                .any(|pair| pair[0] == "-o" && pair[1] == "BatchMode=yes")
        );
        assert!(
            args.windows(2)
                .any(|pair| pair[0] == "-p" && pair[1] == "2222")
        );
    }

    #[test]
    fn auto_runner_scp_uses_sshpass_with_password() {
        let config = test_x86_runner_config(Some("secret"));
        let command = remote_command_base(&config, "scp");
        let args = command_args(&command);

        assert_eq!(command.get_program().to_string_lossy(), "sshpass");
        assert_eq!(args.first().map(String::as_str), Some("-e"));
        assert_eq!(args.get(1).map(String::as_str), Some("scp"));
        assert!(
            !args
                .windows(2)
                .any(|pair| pair[0] == "-o" && pair[1] == "BatchMode=yes")
        );
        assert!(
            args.windows(2)
                .any(|pair| pair[0] == "-P" && pair[1] == "2222")
        );
    }

    #[test]
    fn default_remote_x86_harness_path_matches_cli_auto_runner() {
        assert_eq!(
            DEFAULT_REMOTE_X86_HARNESS,
            "/tmp/cross86-crosscheck/harness-x86"
        );
    }

    #[test]
    fn normal_crosscheck_interleaves_coverage_requests() {
        let period = coverage_request_period(false, false, false);
        assert_eq!(period, Some(NORMAL_COVERAGE_REQUEST_PERIOD));
        assert!(should_request_coverage_code(period, 0));
        assert!(!should_request_coverage_code(period, 1));
        assert!(!should_request_coverage_code(period, 2));
        assert!(!should_request_coverage_code(period, 3));
        assert!(should_request_coverage_code(period, 4));
    }

    #[test]
    fn hit_audit_keeps_normal_coverage_period() {
        let period = coverage_request_period(true, false, false);
        assert_eq!(period, Some(NORMAL_COVERAGE_REQUEST_PERIOD));
    }

    #[test]
    fn hit_audit_forces_coverage_until_opcode_form_and_memory_shape_gaps_close() {
        let guest_mode = GuestMode::X86_64;
        let auditable_codes = BTreeSet::from([Code::Add_AL_imm8]);
        let mut opcode_hits = BTreeMap::new();
        let mut instruction_form_hits = BTreeMap::new();
        let mut memory_shape_hits = BTreeMap::new();

        assert!(should_force_hit_audit_coverage(
            true,
            guest_mode,
            &auditable_codes,
            &opcode_hits,
            &instruction_form_hits,
            &memory_shape_hits,
        ));

        opcode_hits.insert(Code::Add_AL_imm8, 1);
        assert!(should_force_hit_audit_coverage(
            true,
            guest_mode,
            &auditable_codes,
            &opcode_hits,
            &instruction_form_hits,
            &memory_shape_hits,
        ));

        for form in REQUIRED_INSTRUCTION_FORM_HITS {
            instruction_form_hits.insert(*form, 1);
        }
        assert!(should_force_hit_audit_coverage(
            true,
            guest_mode,
            &auditable_codes,
            &opcode_hits,
            &instruction_form_hits,
            &memory_shape_hits,
        ));

        for shape in required_memory_shape_hits(guest_mode) {
            memory_shape_hits.insert(shape, 1);
        }
        assert!(!should_force_hit_audit_coverage(
            true,
            guest_mode,
            &auditable_codes,
            &opcode_hits,
            &instruction_form_hits,
            &memory_shape_hits,
        ));
        assert!(!should_force_hit_audit_coverage(
            false,
            guest_mode,
            &auditable_codes,
            &opcode_hits,
            &instruction_form_hits,
            &memory_shape_hits,
        ));
    }

    #[test]
    fn coverage_requests_stop_once_opcode_form_and_memory_shape_gaps_close() {
        let guest_mode = GuestMode::X86_64;
        let period = Some(NORMAL_COVERAGE_REQUEST_PERIOD);
        let auditable_codes = BTreeSet::from([Code::Add_AL_imm8]);
        let mut opcode_hits = BTreeMap::from([(Code::Add_AL_imm8, 1)]);
        let mut instruction_form_hits = BTreeMap::new();
        let mut memory_shape_hits = BTreeMap::new();

        assert!(
            should_schedule_coverage_request(
                period,
                0,
                false,
                guest_mode,
                &auditable_codes,
                &opcode_hits,
                &instruction_form_hits,
                &memory_shape_hits,
            ),
            "required instruction-form gaps should still request coverage"
        );

        for form in REQUIRED_INSTRUCTION_FORM_HITS {
            instruction_form_hits.insert(*form, 1);
        }
        assert!(
            should_schedule_coverage_request(
                period,
                0,
                false,
                guest_mode,
                &auditable_codes,
                &opcode_hits,
                &instruction_form_hits,
                &memory_shape_hits,
            ),
            "required memory-shape gaps should still request coverage"
        );

        for shape in required_memory_shape_hits(guest_mode) {
            memory_shape_hits.insert(shape, 1);
        }

        assert!(
            !should_schedule_coverage_request(
                period,
                0,
                false,
                guest_mode,
                &auditable_codes,
                &opcode_hits,
                &instruction_form_hits,
                &memory_shape_hits,
            ),
            "normal cross-check should stop periodic coverage once all gaps close"
        );
        assert!(
            !should_schedule_coverage_request(
                period,
                0,
                true,
                guest_mode,
                &auditable_codes,
                &opcode_hits,
                &instruction_form_hits,
                &memory_shape_hits,
            ),
            "hit-audit should also stop forcing coverage once all gaps close"
        );

        opcode_hits.clear();
        assert!(
            should_schedule_coverage_request(
                period,
                1,
                true,
                guest_mode,
                &auditable_codes,
                &opcode_hits,
                &instruction_form_hits,
                &memory_shape_hits,
            ),
            "hit-audit should override the periodic slot when opcode gaps remain"
        );
        assert!(
            !should_schedule_coverage_request(
                period,
                1,
                false,
                guest_mode,
                &auditable_codes,
                &opcode_hits,
                &instruction_form_hits,
                &memory_shape_hits,
            ),
            "normal cross-check should respect the periodic cadence while gaps remain"
        );
    }

    #[test]
    fn x87_and_self_diff_skip_coverage_queue() {
        assert_eq!(coverage_request_period(false, true, false), None);
        assert_eq!(coverage_request_period(false, false, true), None);
        assert!(!should_request_coverage_code(None, 0));
        assert!(!should_request_coverage_code(None, 7));
    }

    #[test]
    fn instruction_form_hit_audit_skips_x87_only_runs() {
        assert!(!should_print_instruction_form_hit_audit(
            false,
            false,
            true,
            Some(Preset::X87Multi),
            true,
        ));
        assert!(!should_print_instruction_form_hit_audit(
            false,
            false,
            true,
            Some(Preset::X87Longrun),
            true,
        ));
    }

    #[test]
    fn instruction_form_hit_audit_only_prints_when_requested() {
        assert!(should_print_instruction_form_hit_audit(
            true,
            false,
            true,
            Some(Preset::X87Multi),
            false,
        ));
        assert!(!should_print_instruction_form_hit_audit(
            false,
            false,
            false,
            Some(Preset::LongrunGeneral),
            true,
        ));
        assert!(!should_print_instruction_form_hit_audit(
            false,
            false,
            false,
            Some(Preset::LongrunGeneral),
            false,
        ));
    }

    #[test]
    fn stop_on_first_failure_triggers_for_mismatch_and_runner_errors() {
        let cli = Cli::parse_from(["crosscheck", "--stop-on-first-failure"]);
        let mut stats = Stats::default();
        assert!(!should_stop_on_first_failure(&cli, &stats));

        stats.mismatches = 1;
        assert!(should_stop_on_first_failure(&cli, &stats));

        stats = Stats::default();
        stats.cross86_errors = 1;
        assert!(should_stop_on_first_failure(&cli, &stats));

        stats = Stats::default();
        stats.ref_errors = 1;
        assert!(should_stop_on_first_failure(&cli, &stats));
    }

    #[test]
    fn execution_failure_status_includes_every_execution_phase() {
        let failures: [fn(&mut Stats); 6] = [
            |stats: &mut Stats| stats.mismatches = 1,
            |stats: &mut Stats| stats.cross86_errors = 1,
            |stats: &mut Stats| stats.warm_errors = 1,
            |stats: &mut Stats| stats.stateful_errors = 1,
            |stats: &mut Stats| stats.prefix_errors = 1,
            |stats: &mut Stats| stats.ref_errors = 1,
        ];
        for set_failure in failures {
            let mut stats = Stats::default();
            set_failure(&mut stats);
            assert!(stats.has_execution_failures());
        }
        assert!(!Stats::default().has_execution_failures());
    }

    #[test]
    fn response_summary_includes_core_debug_fields() {
        let mut response = TestResponse {
            faulted: true,
            fault_signal: 11,
            fault_generated: true,
            fault_trap: 14,
            fault_si_code: 2,
            fault_error_code: 0x1234,
            final_rip: 0x1111,
            fault_rip: 0x2222,
            fault_addr: 0x3333,
            rflags: 0x246,
            fp_status: 0x3800,
            fp_control: 0x37f,
            mxcsr: 0x1f80,
            x87_top: 5,
            x87_tag_abridged: 0xa5,
            mem_observe_len: 0x2000,
            ..TestResponse::default()
        };
        response.gpr[0] = 0xdead_beef;
        response.gpr[10] = 0x1234_5678_9abc_def0;

        let summary = summarize_response(&response);
        assert!(summary.contains("faulted=true"));
        assert!(summary.contains("fault_signal=11"));
        assert!(summary.contains("fault_trap=14"));
        assert!(summary.contains("fault_error_code=0x1234"));
        assert!(summary.contains("rflags=0x246"));
        assert!(summary.contains("fp_status=0x3800"));
        assert!(summary.contains("mxcsr=0x1f80"));
        assert!(summary.contains("gpr[0]=0xdeadbeef"));
        assert!(summary.contains("gpr[10]=0x123456789abcdef0"));
    }

    #[test]
    fn accepts_rosetta_vector_test_af_mismatch_through_non_af_suffix() {
        let bytes = [
            0x66, 0x0f, 0x38, 0x17, 0xc1, // ptest xmm0, xmm1
            0x49, 0xc1, 0xcb, 0x39, // ror r11, 0x39
            0x41, 0x0f, 0x92, 0xc4, // setb r12b
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);

        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::StraightLine,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let mismatches = [compare::Mismatch::Rflags {
            flag_name: "AF",
            cross86: false,
            reference: true,
        }];

        assert!(acceptable_vector_test_af_mismatch(&case, &mismatches));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &TestResponse::default(),
            &TestResponse::default(),
            &mismatches,
        ));
    }

    #[test]
    fn rejects_vector_test_af_mismatch_when_af_is_read_later() {
        let bytes = [
            0x66, 0x0f, 0x38, 0x17, 0xc1, // ptest xmm0, xmm1
            0x9f, // lahf
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);

        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::StraightLine,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let mismatches = [compare::Mismatch::Rflags {
            flag_name: "AF",
            cross86: false,
            reference: true,
        }];

        assert!(!acceptable_vector_test_af_mismatch(&case, &mismatches));
    }

    #[test]
    fn accepts_rosetta_fsqrt_exact_square_precision_mismatch() {
        let bytes = [0xdd, 0x47, 0x20, 0xd9, 0xfa, 0xdd, 0x5f, 0x40];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base: 0x5000_1000_0000,
            mem_len: 0x200,
            ..TestRequest::default()
        };
        request.gpr[7] = request.mem_base + 0x80; // RDI
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        request.mem_init[0xa0..0xa8].copy_from_slice(&420.25f64.to_bits().to_le_bytes());
        let instructions = program::decode_request_program(&request);

        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::FocusedSequence,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };

        let mut cross86 = TestResponse {
            fp_status: 0x0000,
            ..TestResponse::default()
        };
        cross86.mem_out[0xc0..0xc8].copy_from_slice(&20.5f64.to_bits().to_le_bytes());

        let mut reference = cross86.clone();
        reference.fp_status = 0x0020;
        reference.mem_out[0xc3] = 0x20;

        let mismatches = [
            compare::Mismatch::FpStatus {
                cross86: 0x0000,
                reference: 0x0020,
            },
            compare::Mismatch::Memory {
                offset: 0xc3,
                cross86: 0x00,
                reference: 0x20,
            },
        ];

        assert!(acceptable_rosetta_fsqrt_precision_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
    }

    #[test]
    fn accepts_rosetta_fsqrt_exact_square_precision_mismatch_with_c1() {
        let bytes = [0xdd, 0x47, 0x20, 0xd9, 0xfa, 0xdd, 0x5f, 0x40];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base: 0x5000_1000_0000,
            mem_len: 0x200,
            ..TestRequest::default()
        };
        request.gpr[7] = request.mem_base + 0x80; // RDI
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        request.mem_init[0xa0..0xa8].copy_from_slice(&240.25f64.to_bits().to_le_bytes());
        let instructions = program::decode_request_program(&request);

        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::FocusedSequence,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };

        let mut cross86 = TestResponse {
            fp_status: 0x0000,
            ..TestResponse::default()
        };
        cross86.mem_out[0xc0..0xc8].copy_from_slice(&15.5f64.to_bits().to_le_bytes());

        let mut reference = cross86.clone();
        reference.fp_status = 0x0220;
        reference.mem_out[0xc0] = 0x01;

        let mismatches = [
            compare::Mismatch::FpStatus {
                cross86: 0x0000,
                reference: 0x0220,
            },
            compare::Mismatch::Memory {
                offset: 0xc0,
                cross86: 0x00,
                reference: 0x01,
            },
        ];

        assert!(acceptable_rosetta_fsqrt_precision_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
    }

    #[test]
    fn accepts_rosetta_fsqrt_one_ulp_x87_stack_mismatch() {
        let bytes = [0xd9, 0xfa, 0xd9, 0xe8, 0xdf, 0xe0];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            code_len: bytes.len() as u16,
            ..TestRequest::default()
        };
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);

        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::FocusedSequence,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };

        let mut cross86 = TestResponse::default();
        cross86.x87_stack[0] = 0x403c_bb44_9e89_2049;

        let mut reference = cross86.clone();
        reference.x87_stack[0] -= 1;

        let mismatches = [compare::Mismatch::X87Stack {
            slot: 0,
            cross86: cross86.x87_stack[0],
            reference: reference.x87_stack[0],
        }];

        assert!(acceptable_rosetta_fsqrt_precision_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
    }

    #[test]
    fn accepts_rosetta_fsqrt_one_ulp_x87_stack_and_c1_mismatch() {
        let bytes = [0xd9, 0xfa, 0xd9, 0xc1, 0xdf, 0xe0];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            code_len: bytes.len() as u16,
            ..TestRequest::default()
        };
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);

        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::FocusedSequence,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };

        let mut cross86 = TestResponse {
            fp_status: 0x1020,
            ..TestResponse::default()
        };
        cross86.x87_stack[0] = 0x403c_bb44_9e89_2049;

        let mut reference = cross86.clone();
        reference.fp_status = 0x1220;
        reference.x87_stack[0] -= 1;

        let mismatches = [
            compare::Mismatch::FpStatus {
                cross86: cross86.fp_status,
                reference: reference.fp_status,
            },
            compare::Mismatch::X87Stack {
                slot: 0,
                cross86: cross86.x87_stack[0],
                reference: reference.x87_stack[0],
            },
        ];

        assert!(acceptable_rosetta_fsqrt_precision_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
    }

    #[test]
    fn accepts_rosetta_faulting_memory_rmw_stale_flag_mismatch() {
        let bytes = [
            0x48, 0xbf, 0x38, 0x0a, 0x00, 0x10, 0x00, 0x50, 0x00, 0x00, 0x48, 0x01, 0x2f, 0x48,
            0xbe, 0xd8, 0x01, 0x20, 0x10, 0x00, 0x50, 0x00, 0x00, 0x48, 0xf7, 0x1e,
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x0a97,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);
        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::FaultChain,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };

        let fault_offset = 23u64;
        let cross86 = TestResponse {
            faulted: true,
            fault_signal: 11,
            fault_rip: guest_encode_rip_for_mode(GuestMode::X86_64) + fault_offset,
            ..TestResponse::default()
        };
        let reference = cross86.clone();
        let mismatches = [
            compare::Mismatch::Rflags {
                flag_name: "PF",
                cross86: false,
                reference: true,
            },
            compare::Mismatch::Rflags {
                flag_name: "AF",
                cross86: false,
                reference: true,
            },
            compare::Mismatch::Rflags {
                flag_name: "SF",
                cross86: false,
                reference: true,
            },
            compare::Mismatch::Rflags {
                flag_name: "OF",
                cross86: false,
                reference: true,
            },
        ];

        assert!(acceptable_rosetta_faulting_memory_rmw_stale_flags_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
    }

    #[test]
    fn rejects_rosetta_faulting_memory_rmw_flag_mismatch_when_reference_does_not_match_request() {
        let bytes = [0x48, 0xff, 0x0f];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x0246,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);
        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::FaultChain,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };

        let cross86 = TestResponse {
            faulted: true,
            fault_signal: 11,
            fault_rip: guest_encode_rip_for_mode(GuestMode::X86_64) + 10,
            ..TestResponse::default()
        };
        let reference = cross86.clone();
        let mismatches = [compare::Mismatch::Rflags {
            flag_name: "CF",
            cross86: false,
            reference: true,
        }];

        assert!(
            !acceptable_rosetta_faulting_memory_rmw_stale_flags_mismatch(
                crosscheck::probe::ReferenceRuntime::Rosetta2,
                &case,
                &cross86,
                &reference,
                &mismatches,
            )
        );
    }

    #[test]
    fn accepts_rosetta_fldenv_loaded_state_mismatch() {
        let bytes = [0x66, 0xD9, 0x67, 0x20];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base: 0x5000_1000_0000,
            mem_len: 0x200,
            ..TestRequest::default()
        };
        request.gpr[7] = request.mem_base + 0x80;
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);
        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::Single,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let mismatches = [
            compare::Mismatch::FpStatus {
                cross86: 0xf589,
                reference: 0x0e6d,
            },
            compare::Mismatch::X87Top {
                cross86: 0x06,
                reference: 0x01,
            },
            compare::Mismatch::X87Tag {
                cross86: 0xd5,
                reference: 0xde,
            },
        ];

        assert!(acceptable_rosetta_x87_env_admin_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &TestResponse::default(),
            &TestResponse::default(),
            &mismatches,
        ));
    }

    #[test]
    fn accepts_rosetta_fnstenv_layout_mismatch() {
        let bytes = [0x66, 0xD9, 0x77, 0x20];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base: 0x5000_1000_0000,
            mem_len: 0x200,
            ..TestRequest::default()
        };
        request.gpr[7] = request.mem_base + 0x80;
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);
        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::Single,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let mismatches = [
            compare::Mismatch::Memory {
                offset: 0xa4,
                cross86: 0xff,
                reference: 0x00,
            },
            compare::Mismatch::Memory {
                offset: 0xa8,
                cross86: 0x00,
                reference: 0xff,
            },
            compare::Mismatch::Memory {
                offset: 0xb8,
                cross86: 0x69,
                reference: 0x00,
            },
        ];

        assert!(acceptable_rosetta_x87_env_admin_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &TestResponse::default(),
            &TestResponse::default(),
            &mismatches,
        ));
    }

    #[test]
    fn accepts_rosetta_faulting_memory_cmp_stale_flags_mismatch() {
        let bytes = [
            0x48, 0xbf, 0x08, 0x06, 0x00, 0x10, 0x00, 0x50, 0x00, 0x00, 0x48, 0x29, 0x17, 0x48,
            0xc1, 0xe0, 0x17, 0x4c, 0x39, 0xf3, 0x48, 0x87, 0xdb, 0x49, 0x09, 0xc4, 0x48, 0xbe,
            0x18, 0x00, 0x20, 0x10, 0x00, 0x50, 0x00, 0x00, 0x4c, 0x39, 0x16,
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);
        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::FaultChain,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let cross86 = TestResponse {
            faulted: true,
            fault_signal: 11,
            fault_rip: guest_encode_rip_for_mode(GuestMode::X86_64) + 36,
            ..TestResponse::default()
        };
        let reference = cross86.clone();
        let mismatches = [
            compare::Mismatch::Rflags {
                flag_name: "PF",
                cross86: true,
                reference: false,
            },
            compare::Mismatch::Rflags {
                flag_name: "SF",
                cross86: false,
                reference: true,
            },
        ];

        assert!(
            acceptable_rosetta_faulting_memory_cmp_neg_stale_flags_mismatch(
                crosscheck::probe::ReferenceRuntime::Rosetta2,
                &case,
                &cross86,
                &reference,
                &mismatches,
            )
        );
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
    }

    #[test]
    fn instruction_form_hit_detects_lock_cmpxchg_memory_form() {
        let mut inst = Instruction::with2(
            Code::Cmpxchg_rm32_r32,
            MemoryOperand::with_base(Register::RSI),
            Register::EDX,
        )
        .unwrap();
        inst.set_has_lock_prefix(true);

        assert_eq!(
            instruction_form_hit(&inst),
            Some(InstructionFormHit::LockCmpxchgRm32R32)
        );
    }

    #[test]
    fn instruction_form_hit_ignores_non_lock_or_register_forms() {
        let reg_form =
            Instruction::with2(Code::Cmpxchg_rm32_r32, Register::EAX, Register::EDX).unwrap();
        assert_eq!(instruction_form_hit(&reg_form), None);

        let mem_form = Instruction::with2(
            Code::Xadd_rm32_r32,
            MemoryOperand::with_base(Register::RSI),
            Register::EDX,
        )
        .unwrap();
        assert_eq!(instruction_form_hit(&mem_form), None);
    }

    #[test]
    fn accepts_rosetta_faulting_memory_neg_stale_flags_mismatch() {
        let bytes = [
            0x48, 0xbf, 0x50, 0x05, 0x00, 0x10, 0x00, 0x50, 0x00, 0x00, 0x4c, 0x29, 0x27, 0x4d,
            0x39, 0xfc, 0x4c, 0x8b, 0xd0, 0x4d, 0x31, 0xcb, 0x4d, 0x8b, 0xf9, 0x49, 0x0f, 0xcb,
            0x48, 0x0f, 0xbe, 0xcb, 0x48, 0xbe, 0x20, 0x00, 0x20, 0x10, 0x00, 0x50, 0x00, 0x00,
            0x48, 0xf7, 0x1e,
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);
        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::FaultChain,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let cross86 = TestResponse {
            faulted: true,
            fault_signal: 11,
            fault_rip: guest_encode_rip_for_mode(GuestMode::X86_64) + 42,
            ..TestResponse::default()
        };
        let reference = cross86.clone();
        let mismatches = [
            compare::Mismatch::Rflags {
                flag_name: "CF",
                cross86: false,
                reference: true,
            },
            compare::Mismatch::Rflags {
                flag_name: "PF",
                cross86: false,
                reference: true,
            },
            compare::Mismatch::Rflags {
                flag_name: "OF",
                cross86: false,
                reference: true,
            },
        ];

        assert!(
            acceptable_rosetta_faulting_memory_cmp_neg_stale_flags_mismatch(
                crosscheck::probe::ReferenceRuntime::Rosetta2,
                &case,
                &cross86,
                &reference,
                &mismatches,
            )
        );
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
    }

    #[test]
    fn accepts_rosetta_faulting_memory_rmw_flags_only_mismatch() {
        let bytes = [
            0x48, 0xbf, 0xd8, 0x0c, 0x00, 0x10, 0x00, 0x50, 0x00, 0x00, 0x48, 0x01, 0x17, 0x49,
            0x09, 0xc5, 0x4d, 0x39, 0xc3, 0x49, 0xff, 0xcf, 0x4c, 0x01, 0xd8, 0x49, 0xc1, 0xe3,
            0x0d, 0x48, 0xbe, 0xd8, 0x46, 0x00, 0x10, 0x00, 0x50, 0x00, 0x00, 0x4c, 0x29, 0x16,
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);
        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::FaultChain,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let cross86 = TestResponse {
            faulted: true,
            fault_signal: 11,
            fault_rip: guest_encode_rip_for_mode(GuestMode::X86_64) + 39,
            ..TestResponse::default()
        };
        let reference = cross86.clone();
        let mismatches = [compare::Mismatch::Rflags {
            flag_name: "PF",
            cross86: true,
            reference: false,
        }];

        assert!(acceptable_rosetta_faulting_memory_rmw_flags_only_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
    }

    #[test]
    fn accepts_rosetta_fld_sti_c1_mismatch() {
        let bytes = [0xD9, 0xC1, 0xDF, 0xE0];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            code_len: bytes.len() as u16,
            ..TestRequest::default()
        };
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);
        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::FocusedSequence,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let mismatches = [
            compare::Mismatch::FpStatus {
                cross86: 0x1020,
                reference: 0x1220,
            },
            compare::Mismatch::Gpr {
                index: runtime::context::Gpr::Rax.index(),
                name: "RAX",
                cross86: 0x8cc3_01fd_3680_1020,
                reference: 0x8cc3_01fd_3680_1220,
            },
        ];

        assert!(acceptable_rosetta_fld_sti_c1_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &TestResponse::default(),
            &TestResponse::default(),
            &mismatches,
        ));
    }

    #[test]
    fn accepts_rosetta_faulting_operand_size_ret_target_fetch_mismatch() {
        let bytes = [0x66, 0xC2, 0x08, 0x00];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        request.gpr[4] = 0x5000_0000_FFF6;
        let instructions = program::decode_request_program(&request);
        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::ControlFlow,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let cross86 = TestResponse {
            faulted: true,
            fault_signal: 11,
            final_rip: guest_encode_rip_for_mode(GuestMode::X86_64),
            fault_rip: guest_encode_rip_for_mode(GuestMode::X86_64),
            fault_addr: 0x5000_2000_0004_0004,
            gpr: {
                let mut gpr = [0u64; crosscheck::state::GPR_COUNT];
                gpr[4] = 0x5000_0000_FFF6;
                gpr
            },
            ..TestResponse::default()
        };
        let reference = TestResponse {
            faulted: true,
            fault_signal: 11,
            final_rip: 0x5000_2000_0004_0004,
            fault_rip: 0x5000_2000_0004_0004,
            fault_addr: 0x5000_2000_0004_0004,
            gpr: {
                let mut gpr = [0u64; crosscheck::state::GPR_COUNT];
                gpr[4] = 0x5000_0001_0006;
                gpr
            },
            ..TestResponse::default()
        };
        let mismatches = [
            compare::Mismatch::Fault {
                cross86_faulted: true,
                reference_faulted: true,
                cross86_signal: 11,
                reference_signal: 11,
                cross86_trap: 0,
                cross86_si_code: 0,
                reference_si_code: 0,
                cross86_offset: 0,
                reference_offset: 0x4fff_cfff_e004_0004,
                cross86_addr: 0x5000_2000_0004_0004,
                reference_addr: 0x5000_2000_0004_0004,
            },
            compare::Mismatch::Gpr {
                index: runtime::context::Gpr::Rsp.index(),
                name: "RSP",
                cross86: 0x5000_0000_FFF6,
                reference: 0x5000_0001_0006,
            },
            compare::Mismatch::FinalRip {
                cross86: guest_encode_rip_for_mode(GuestMode::X86_64),
                reference: 0x5000_2000_0004_0004,
            },
        ];

        assert!(acceptable_rosetta_faulting_ret_target_fetch_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &cross86,
            &reference,
            &mismatches,
        ));
    }

    #[test]
    fn accepts_rosetta_register_form_multibyte_nop_sigill_mismatch() {
        let bytes = [0x48, 0x0F, 0x1F, 0xCB];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);
        let instructions = program::decode_request_program(&request);
        let case = generate::GeneratedCase {
            request,
            instructions,
            kind: generate::CaseKind::Single,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let mismatches = [compare::Mismatch::Fault {
            cross86_faulted: false,
            reference_faulted: true,
            cross86_signal: 0,
            reference_signal: 4,
            cross86_trap: 0,
            cross86_si_code: 0,
            reference_si_code: 1,
            cross86_offset: 0,
            reference_offset: 0,
            cross86_addr: 0,
            reference_addr: guest_encode_rip_for_mode(GuestMode::X86_64),
        }];

        assert!(acceptable_rosetta_multibyte_nop_ud_mismatch(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &TestResponse::default(),
            &TestResponse::default(),
            &mismatches,
        ));
    }

    #[test]
    fn accepts_reference_faulting_zero_effective_memory_shift() {
        let bytes = [
            0x49, 0x81, 0xc8, 0xff, 0xff, 0xff, 0xff, 0x49, 0xbc, 0x25, 0x9e, 0x75, 0x5e, 0xcb,
            0xcb, 0xd1, 0xfc, 0x49, 0xbc, 0xfb, 0xa0, 0x80, 0xb7, 0xf1, 0x8b, 0xeb, 0xb6, 0x49,
            0x0f, 0xcd, 0x49, 0x0f, 0xcd, 0x49, 0xbc, 0x49, 0x0c, 0x55, 0xa6, 0x06, 0x03, 0xd2,
            0x8f, 0x4d, 0x8b, 0xd3, 0x49, 0x0f, 0xcd, 0x48, 0xbe, 0x40, 0x01, 0x20, 0x10, 0x00,
            0x50, 0x00, 0x00, 0xc1, 0x26, 0x00,
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);

        let case = generate::GeneratedCase {
            request,
            instructions: Vec::new(),
            kind: generate::CaseKind::Single,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        };
        let mismatches = [compare::Mismatch::Fault {
            cross86_faulted: false,
            reference_faulted: true,
            cross86_signal: 0,
            reference_signal: 11,
            cross86_trap: 0,
            cross86_si_code: 0,
            reference_si_code: 1,
            cross86_offset: 0,
            reference_offset: 0x3b,
            cross86_addr: 0,
            reference_addr: 0x5000_1020_0140,
        }];

        let inst = case_instruction_at_offset(&case, 0x3b).expect("inst at 0x3b");
        assert_eq!(inst.code(), Code::Shl_rm32_imm8);
        assert!(is_memory_shift_or_double_shift(&inst));
        assert!(shift_effective_count_is_zero(&case, &inst));
        assert!(acceptable_reference_faulting_zero_effective_shift_mismatch(
            &case,
            &mismatches,
        ));
        assert!(mismatch_is_acceptable(
            crosscheck::probe::ReferenceRuntime::Rosetta2,
            &case,
            &TestResponse::default(),
            &TestResponse::default(),
            &mismatches,
        ));
    }
}

fn sse_estimate_lane_matches(cross_bits: u32, ref_bits: u32) -> bool {
    let cross = f32::from_bits(cross_bits);
    let reference = f32::from_bits(ref_bits);

    if reference.is_nan() {
        return cross.is_nan();
    }
    if reference.is_infinite() {
        return cross.is_infinite() && cross.is_sign_positive() == reference.is_sign_positive();
    }
    if ref_bits & 0x7fff_ffff == 0 {
        return cross_bits == ref_bits;
    }
    if !cross.is_finite() {
        return false;
    }

    ((cross as f64 - reference as f64) / reference as f64).abs() <= SSE_ESTIMATE_REL_TOLERANCE
}

fn fmt_bytes_with_disasm(disasm: &Option<Capstone>, bytes: &[u8]) -> String {
    let hex = bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ");

    if let Some(cs) = disasm {
        if let Ok(insns) = cs.disasm_all(bytes, 0) {
            if !insns.is_empty() {
                let listing = insns
                    .iter()
                    .map(|insn| {
                        let mnemonic = insn.mnemonic().unwrap_or("???");
                        let operands = insn.op_str().unwrap_or("");
                        if operands.is_empty() {
                            mnemonic.to_owned()
                        } else {
                            format!("{mnemonic} {operands}")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ; ");
                return format!("{listing} [{hex}]");
            }
        }
    }

    format!("[{hex}]")
}

fn fmt_vec128(value: &[u8; 16]) -> String {
    let lo = le_u64(&value[..8]);
    let hi = le_u64(&value[8..]);
    format!("[{lo:#018x}, {hi:#018x}]")
}

fn print_request_state(disasm: &Option<Capstone>, req: &crosscheck::state::TestRequest) {
    let names: &[&str] = match req.guest_mode {
        GuestMode::X86_64 => &[
            "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI", "R8", "R9", "R10", "R11",
            "R12", "R13", "R14", "R15",
        ],
        GuestMode::X86 => &["EAX", "ECX", "EDX", "EBX", "ESP", "EBP", "ESI", "EDI"],
    };
    eprintln!("  initial state:");
    for (i, name) in names.iter().enumerate() {
        let value = match req.guest_mode {
            GuestMode::X86_64 => req.gpr[i],
            GuestMode::X86 => req.gpr[i] & 0xffff_ffff,
        };
        eprintln!("    {name} = {value:#018x}");
    }
    eprintln!("    RFLAGS = {:#018x}", req.rflags);
    eprintln!("    FP_STATUS = {:#06x}", req.fp_status);
    eprintln!("    FP_CONTROL = {:#06x}", req.fp_control);
    eprintln!("    MXCSR = {:#010x}", req.mxcsr);
    if req.x87_tag_abridged != 0 {
        eprintln!("    X87_TOP = {}", req.x87_top);
        eprintln!("    X87_TAG = {:#04x}", req.x87_tag_abridged);
        for slot in 0..crosscheck::state::X87_STACK_SLOTS {
            if (req.x87_tag_abridged & (1u8 << slot)) == 0 {
                continue;
            }
            eprintln!("    X87_STACK[{slot}] = {:#018x}", req.x87_stack[slot]);
        }
    }
    for (index, xmm) in req.xmm.iter().enumerate() {
        if xmm.iter().any(|&byte| byte != 0) {
            eprintln!("    XMM{index} = {}", fmt_vec128(xmm));
        }
    }
    for (index, ymm_hi) in req.ymm_hi.iter().enumerate() {
        if ymm_hi.iter().any(|&byte| byte != 0) {
            eprintln!("    YMM{index}.hi = {}", fmt_vec128(ymm_hi));
        }
    }
    eprintln!("    mem_base = {:#018x}", req.mem_base);
    eprintln!("    mem_len = {:#x}", req.mem_len);
    eprintln!("    mem_layout = {:?}", req.mem_layout);
    let bytes = &req.code_bytes[..req.code_len as usize];
    let mut decoder = Decoder::with_ip(
        match req.guest_mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        },
        bytes,
        0,
        DecoderOptions::NONE,
    );
    let program = decoder.iter().collect::<Vec<_>>();
    if let Some(first) = program.first() {
        match first.code() {
            Code::Fld_m64fp if program.len() >= 2 => {
                if let Some(offset) = generate::request_memory_operand_offset(req, first, 8)
                    && offset + 8 <= req.mem_init.len()
                {
                    let bits = le_u64(&req.mem_init[offset..offset + 8]);
                    eprintln!(
                        "    x87_input_f64 = {} ({bits:#018x})",
                        f64::from_bits(bits)
                    );
                }
            }
            _ => {}
        }
    }
    eprintln!("    program = {}", fmt_bytes_with_disasm(disasm, bytes));
}

#[derive(Default)]
struct Stats {
    passed: u64,
    mismatches: u64,
    cross86_errors: u64,
    warm_errors: u64,
    stateful_errors: u64,
    prefix_errors: u64,
    ref_errors: u64,
    gen_failures: u64,
}

impl Stats {
    fn has_execution_failures(&self) -> bool {
        self.mismatches != 0
            || self.cross86_errors != 0
            || self.warm_errors != 0
            || self.stateful_errors != 0
            || self.prefix_errors != 0
            || self.ref_errors != 0
    }
}

/// Choose a progress reporting interval that yields ~100 updates
/// (or every iteration if total is small).
fn progress_step(total: u64) -> u64 {
    (total / 100).max(1)
}

fn emit_progress(phase: &str, current: u64, total: u64) {
    let pct = current * 100 / total.max(1);
    let _ = write!(
        std::io::stderr(),
        "\r\x1b[2K  {phase}: {current}/{total} ({pct}%)"
    );
    let _ = std::io::stderr().flush();
}
