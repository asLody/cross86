//! Structured differential checks for published-entry prefix flag handling.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use clap::Parser;
use crosscheck::cross86_runner::{
    ALLOCATION_STRESS_CONSTRAINTS, Cross86ExecutionMode, Cross86Runner, Cross86RunnerOptions,
};
use crosscheck::entry_prefix::{
    ENTRY_PREFIX_GUEST_RIP_X64, EntryPrefixCase, PrefixExpectation, PrefixTopology,
};
use crosscheck::reference::{LocalRunner, ReferenceRunner, RemoteRunner};
use crosscheck::state::{MAX_CODE_LEN, STACK_WINDOW_SIZE, TestRequest, TestResponse};
use runtime::code::BlockBudget;
use runtime::frontend::GuestMode;

const DEFAULT_X86_RUNNER_FILE: &str = "x86-runner.txt";
const DEFAULT_REMOTE_X64_HARNESS: &str = "/tmp/cross86-crosscheck/harness-x64";
const REMOTE_PASSWORD_ENV: &str = "CROSSCHECK_REMOTE_PASSWORD";
const REMOTE_PORT_ENV: &str = "CROSSCHECK_REMOTE_PORT";
const OBSERVE_OFFSET: usize = 0x80;
const OBSERVE_LEN: usize = 0x20;

#[derive(Parser)]
#[command(
    name = "entry-prefix-crosscheck",
    about = "Structured differential cross-checking for published-entry prefix flag bugs"
)]
struct Cli {
    /// Remote x86 runner config file: host[:port], user, optional password.
    #[arg(long)]
    x86_runner: Option<PathBuf>,

    /// Local reference harness path. If omitted, default local paths are probed.
    #[arg(long)]
    harness: Option<PathBuf>,

    /// Remote x64 harness path when --x86-runner is used.
    #[arg(long, default_value = DEFAULT_REMOTE_X64_HARNESS)]
    remote_harness: String,

    /// Run cross86 twice per case and compare both cold and warm/cache-hit results.
    #[arg(long, default_value_t = true)]
    warm: bool,

    /// Stop immediately after the first mismatch or runner error.
    #[arg(long)]
    stop_on_first_failure: bool,

    /// Directory for failing request/response artifacts.
    #[arg(long, default_value = "target/entry-prefix-failures")]
    failure_dir: PathBuf,

    /// Only run cases whose generated name contains this string.
    #[arg(long)]
    case_filter: Option<String>,

    /// Only run cross86 profiles whose label contains this string.
    #[arg(long)]
    profile_filter: Option<String>,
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

#[derive(Clone, Default)]
struct CellStats {
    total: u64,
    passed: u64,
    failed: u64,
    errors: u64,
}

struct RunnerProfile {
    label: &'static str,
    runner: Cross86Runner,
}

#[derive(Clone, Copy)]
struct RunnerProfileSpec {
    label: &'static str,
    options: Cross86RunnerOptions,
}

fn main() {
    let worker = std::thread::Builder::new()
        .name("entry-prefix-crosscheck-main".to_owned())
        .stack_size(32 * 1024 * 1024)
        .spawn(main_inner);
    let Ok(worker) = worker else {
        panic!("failed to spawn entry-prefix-crosscheck main thread");
    };
    if let Err(payload) = worker.join() {
        std::panic::resume_unwind(payload);
    }
}

fn main_inner() {
    let cli = Cli::parse();
    crosscheck::host::refuse_unsupported_host();
    let mut reference = build_reference_runner(&cli);
    if !reference.supports_guest_mode(GuestMode::X86_64)
        || !reference.is_available(GuestMode::X86_64)
    {
        eprintln!("reference runner is unavailable or protocol-incompatible");
        std::process::exit(2);
    }

    let mut cases = crosscheck::entry_prefix::generate_entry_prefix_cases();
    if let Some(filter) = cli.case_filter.as_deref() {
        cases.retain(|case| case.name.contains(filter));
    }
    eprintln!("entry-prefix cases: {}", cases.len());
    let profiles = build_cross86_profiles(&cli);
    eprintln!(
        "cross86 profiles: {}",
        profiles
            .iter()
            .map(|profile| profile.label)
            .collect::<Vec<_>>()
            .join(", ")
    );

    let mut matrix = BTreeMap::<(PrefixExpectation, PrefixTopology), CellStats>::new();
    let mut failures = 0u64;
    let mut errors = 0u64;

    for (index, case) in cases.iter().enumerate() {
        let reference_response = match run_reference_case(reference.as_mut(), case) {
            Ok(response) => response,
            Err(report) => {
                let cell = matrix
                    .entry((case.prefix.expectation, case.topology))
                    .or_default();
                cell.total += profiles.len() as u64;
                cell.errors += profiles.len() as u64;
                errors += profiles.len() as u64;
                eprintln!("ERROR [{index:03}] {}: {report}", case.name);
                save_report_only(&cli, index, case, &report);
                if cli.stop_on_first_failure {
                    break;
                }
                continue;
            }
        };

        for profile in &profiles {
            let cell = matrix
                .entry((case.prefix.expectation, case.topology))
                .or_default();
            cell.total += 1;

            match run_case_profile(&cli, profile, reference.as_mut(), case, &reference_response) {
                Ok(()) => {
                    cell.passed += 1;
                    println!(
                        "PASS [{index:03}] {:<18} {:<18} {:<17} {}",
                        case.prefix.expectation.label(),
                        case.topology.label(),
                        profile.label,
                        case.prefix.name
                    );
                }
                Err(CaseFailure::Mismatch(mismatch)) => {
                    cell.failed += 1;
                    failures += 1;
                    eprintln!(
                        "MISMATCH [{index:03}] profile={} {}",
                        profile.label, case.name
                    );
                    for line in mismatch.report.lines() {
                        eprintln!("  {line}");
                    }
                    save_failure(&cli, index, case, &mismatch);
                    if cli.stop_on_first_failure {
                        break;
                    }
                }
                Err(CaseFailure::RunnerError(report)) => {
                    cell.errors += 1;
                    errors += 1;
                    eprintln!(
                        "ERROR [{index:03}] profile={} {}: {report}",
                        profile.label, case.name
                    );
                    save_report_only(&cli, index, case, &report);
                    if cli.stop_on_first_failure {
                        break;
                    }
                }
            }
        }

        if cli.stop_on_first_failure && (failures != 0 || errors != 0) {
            break;
        }
    }

    print_matrix(&matrix);
    println!(
        "summary: cases={} failures={} errors={}",
        cases.len(),
        failures,
        errors
    );
    if failures != 0 || errors != 0 {
        std::process::exit(1);
    }
}

enum CaseFailure {
    Mismatch(CaseMismatch),
    RunnerError(String),
}

struct CaseMismatch {
    profile: &'static str,
    report: String,
    cold: TestResponse,
    warm: Option<TestResponse>,
    secondary: Option<TestResponse>,
    secondary_reference: Option<TestResponse>,
    reference: TestResponse,
}

fn run_reference_case(
    reference: &mut dyn ReferenceRunner,
    case: &EntryPrefixCase,
) -> Result<TestResponse, String> {
    let mut request = case.request.clone();
    reference.canonicalize_request(&mut request);
    reference
        .run(&request)
        .map_err(|err| format!("reference: {err}"))
}

fn run_case_profile(
    cli: &Cli,
    profile: &RunnerProfile,
    reference: &mut dyn ReferenceRunner,
    case: &EntryPrefixCase,
    reference_response: &TestResponse,
) -> Result<(), CaseFailure> {
    let cold = profile
        .runner
        .run_with_mode_and_cache_invalidation(&case.request, Cross86ExecutionMode::Normal, true)
        .map_err(|err| CaseFailure::RunnerError(format!("cross86 cold: {err}")))?;
    let warm = if cli.warm {
        Some(
            profile
                .runner
                .run_with_mode_and_cache_invalidation(
                    &case.request,
                    Cross86ExecutionMode::Normal,
                    false,
                )
                .map_err(|err| CaseFailure::RunnerError(format!("cross86 warm: {err}")))?,
        )
    } else {
        None
    };
    let secondary = if cli.warm {
        run_secondary_case(profile, case)
            .map_err(|err| CaseFailure::RunnerError(format!("cross86 secondary: {err}")))?
    } else {
        None
    };
    let secondary_reference = if secondary.is_some() {
        Some(
            run_secondary_reference(reference, case)
                .map_err(|err| CaseFailure::RunnerError(format!("{err}")))?,
        )
    } else {
        None
    };

    let mut report = String::new();
    compare_phase(
        reference,
        case,
        profile.label,
        "cold",
        &cold,
        reference_response,
        &mut report,
    );
    if let Some(warm) = warm.as_ref() {
        compare_phase(
            reference,
            case,
            profile.label,
            "warm",
            warm,
            reference_response,
            &mut report,
        );
        let self_mismatches = entry_prefix_mismatches(case, &cold, warm);
        if !self_mismatches.is_empty() {
            report.push_str("phase=cold-vs-warm\n");
            for mismatch in self_mismatches {
                report.push_str(&mismatch);
                report.push('\n');
            }
        }
    }
    if let (Some(secondary), Some(secondary_reference)) =
        (secondary.as_ref(), secondary_reference.as_ref())
    {
        compare_phase(
            reference,
            case,
            profile.label,
            "secondary",
            secondary,
            secondary_reference,
            &mut report,
        );
    }

    if report.is_empty() {
        Ok(())
    } else {
        Err(CaseFailure::Mismatch(CaseMismatch {
            profile: profile.label,
            report,
            cold,
            warm,
            secondary,
            secondary_reference,
            reference: reference_response.clone(),
        }))
    }
}

fn run_secondary_case(
    profile: &RunnerProfile,
    case: &EntryPrefixCase,
) -> Result<Option<TestResponse>, String> {
    let Some(secondary_offset) = case.secondary_offset else {
        return Ok(None);
    };
    if case.topology != PrefixTopology::LinkedJumpTarget {
        return Ok(None);
    }

    profile
        .runner
        .run_with_mode_and_cache_invalidation(&case.request, Cross86ExecutionMode::Normal, true)
        .map_err(|err| format!("publish warmup: {err}"))?;

    let secondary_rip = ENTRY_PREFIX_GUEST_RIP_X64 + secondary_offset as u64;
    profile
        .runner
        .run_with_mode_at_entry_and_cache_invalidation(
            &case.request,
            Cross86ExecutionMode::Normal,
            ENTRY_PREFIX_GUEST_RIP_X64,
            secondary_rip,
            false,
        )
        .map(Some)
        .map_err(|err| format!("{err}"))
}

fn run_secondary_reference(
    reference: &mut dyn ReferenceRunner,
    case: &EntryPrefixCase,
) -> Result<TestResponse, String> {
    let request = secondary_request(case, ENTRY_PREFIX_GUEST_RIP_X64)
        .ok_or_else(|| "case has no secondary entry".to_owned())?;
    let mut request = request;
    reference.canonicalize_request(&mut request);
    reference
        .run(&request)
        .map_err(|err| format!("reference secondary: {err}"))
}

fn secondary_request(case: &EntryPrefixCase, code_base_rip: u64) -> Option<TestRequest> {
    let offset = case.secondary_offset?;
    let old_len = case.request.code_len as usize;
    if offset >= old_len {
        return None;
    }
    // The cross86 run intentionally keeps the warmup block cache alive so it
    // can enter the published secondary entry in the original full block. Keep
    // the suffix length aligned with that full block's end RIP; otherwise a
    // correct secondary-entry run reaches the original code end and is reported
    // as a spurious executable-range fault.
    let new_len = old_len - offset;
    if new_len > MAX_CODE_LEN {
        return None;
    }

    let mut request = case.request.clone();
    request.code_bytes = [0; MAX_CODE_LEN];
    request.code_bytes[..new_len].copy_from_slice(&case.request.code_bytes[offset..old_len]);
    request.code_len = new_len as u16;

    let mut starts = [0u8; MAX_CODE_LEN];
    for old_off in offset..old_len {
        if case.request.instruction_starts[old_off] != 0 {
            starts[old_off - offset] = 1;
        }
    }
    request.instruction_starts = starts;

    let mut traps = [0u8; MAX_CODE_LEN];
    for old_off in offset..old_len {
        if case.request.guest_sigtrap_ends[old_off] != 0 {
            traps[old_off - offset] = 1;
        }
    }
    request.guest_sigtrap_ends = traps;

    reseed_return_stack_for_suffix(&mut request, code_base_rip, new_len);
    Some(request)
}

fn reseed_return_stack_for_suffix(request: &mut TestRequest, code_base_rip: u64, code_len: usize) {
    request.stack_init = [0; STACK_WINDOW_SIZE];
    let return_rip = code_base_rip + code_len as u64;
    for chunk in request.stack_init.chunks_exact_mut(8) {
        chunk.copy_from_slice(&return_rip.to_le_bytes());
    }
}

fn compare_phase(
    reference: &dyn ReferenceRunner,
    case: &EntryPrefixCase,
    profile: &str,
    phase: &str,
    cross86_response: &TestResponse,
    reference_response: &TestResponse,
    report: &mut String,
) {
    let mut cross86_response = cross86_response.clone();
    let mut reference_response = reference_response.clone();
    reference.canonicalize_response(case.request.guest_mode, &mut cross86_response);
    reference.canonicalize_response(case.request.guest_mode, &mut reference_response);

    let mismatches = entry_prefix_mismatches(case, &cross86_response, &reference_response);
    if mismatches.is_empty() {
        return;
    }

    report.push_str(&format!("profile={profile} phase={phase}\n"));
    for mismatch in mismatches.iter().take(24) {
        report.push_str(mismatch);
        report.push('\n');
    }
    if mismatches.len() > 24 {
        report.push_str(&format!(
            "... {} additional mismatches omitted\n",
            mismatches.len() - 24
        ));
    }
}

fn entry_prefix_mismatches(
    case: &EntryPrefixCase,
    cross86: &TestResponse,
    reference: &TestResponse,
) -> Vec<String> {
    let mut mismatches = Vec::new();
    append_fault_mismatches(cross86, reference, &mut mismatches);
    if cross86.faulted || reference.faulted {
        return mismatches;
    }
    append_observe_window_mismatches(case, cross86, reference, &mut mismatches);
    mismatches
}

fn append_fault_mismatches(
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &mut Vec<String>,
) {
    if cross86.faulted != reference.faulted
        || cross86.fault_signal != reference.fault_signal
        || cross86.fault_trap != reference.fault_trap
        || cross86.fault_si_code != reference.fault_si_code
    {
        mismatches.push(format!(
            "fault: cross86={} sig={} trap={} si={} ref={} sig={} trap={} si={}",
            cross86.faulted,
            cross86.fault_signal,
            cross86.fault_trap,
            cross86.fault_si_code,
            reference.faulted,
            reference.fault_signal,
            reference.fault_trap,
            reference.fault_si_code
        ));
    }
}

fn append_observe_window_mismatches(
    case: &EntryPrefixCase,
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &mut Vec<String>,
) {
    for i in OBSERVE_OFFSET..OBSERVE_OFFSET + OBSERVE_LEN {
        let mut cross86 = cross86.mem_out[i];
        let mut reference = reference.mem_out[i];
        if i == OBSERVE_OFFSET + 1 && observer_af_is_undefined(case) {
            cross86 &= !0x10;
            reference &= !0x10;
        }
        if cross86 != reference {
            mismatches.push(format!(
                "observer[{:#x}]: cross86={:#04x} ref={:#04x}",
                i - OBSERVE_OFFSET,
                cross86,
                reference
            ));
            break;
        }
    }
}

fn observer_af_is_undefined(case: &EntryPrefixCase) -> bool {
    case.topology != PrefixTopology::DirectObserve || case.prefix.name == "test-rax-rax"
}

fn build_cross86_profiles(cli: &Cli) -> Vec<RunnerProfile> {
    cross86_profile_specs()
        .into_iter()
        .filter(|spec| {
            cli.profile_filter
                .as_deref()
                .is_none_or(|filter| spec.label.contains(filter))
        })
        .map(|spec| RunnerProfile {
            label: spec.label,
            runner: Cross86Runner::new_with_options(GuestMode::X86_64, spec.options)
                .unwrap_or_else(|err| {
                    panic!("failed to initialize cross86 profile {}: {err}", spec.label)
                }),
        })
        .collect()
}

fn cross86_profile_specs() -> Vec<RunnerProfileSpec> {
    vec![
        RunnerProfileSpec {
            label: "default-linked",
            options: Cross86RunnerOptions::default(),
        },
        RunnerProfileSpec {
            label: "instruction1-linked",
            options: Cross86RunnerOptions {
                block_budget: BlockBudget {
                    instruction_limit: 1,
                    block_limit: 1,
                },
                block_link_enabled: true,
                ..Cross86RunnerOptions::default()
            },
        },
        RunnerProfileSpec {
            label: "superblock-linked",
            options: Cross86RunnerOptions {
                block_budget: BlockBudget {
                    instruction_limit: 2048,
                    block_limit: 2048,
                },
                block_link_enabled: true,
                ..Cross86RunnerOptions::default()
            },
        },
        RunnerProfileSpec {
            label: "superblock-nolink",
            options: Cross86RunnerOptions {
                block_budget: BlockBudget {
                    instruction_limit: 2048,
                    block_limit: 2048,
                },
                block_link_enabled: false,
                ..Cross86RunnerOptions::default()
            },
        },
        RunnerProfileSpec {
            label: "allocation-stress",
            options: Cross86RunnerOptions {
                register_constraints: ALLOCATION_STRESS_CONSTRAINTS,
                ..Cross86RunnerOptions::default()
            },
        },
    ]
}

fn build_reference_runner(cli: &Cli) -> Box<dyn ReferenceRunner> {
    if let Some(config) = resolve_x86_runner(cli) {
        configure_remote_env(&config);
        eprintln!(
            "reference: remote native x86 from {}",
            config.source.display()
        );
        Box::new(RemoteRunner::new_with_modes_for_guest_mode(
            GuestMode::X86_64,
            config.ssh_dest(),
            cli.remote_harness.clone(),
            None,
        ))
    } else if let Some(path) = cli.harness.as_ref() {
        eprintln!("reference: local harness {}", path.display());
        Box::new(LocalRunner::new(path))
    } else {
        eprintln!("reference: default local harness");
        Box::new(LocalRunner::with_default_paths_for_mode(GuestMode::X86_64))
    }
}

fn resolve_x86_runner(cli: &Cli) -> Option<X86RunnerConfig> {
    if cli.x86_runner.is_none() && cli.harness.is_some() {
        return None;
    }
    let path = cli.x86_runner.clone().or_else(|| {
        PathBuf::from(DEFAULT_X86_RUNNER_FILE)
            .exists()
            .then(|| PathBuf::from(DEFAULT_X86_RUNNER_FILE))
    })?;
    match read_x86_runner_config(&path) {
        Ok(config) => Some(config),
        Err(err) => {
            eprintln!("failed to read {}: {err}", path.display());
            std::process::exit(2);
        }
    }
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
    unsafe {
        if let Some(password) = &config.password {
            std::env::set_var(REMOTE_PASSWORD_ENV, password);
        }
        if let Some(port) = &config.port {
            std::env::set_var(REMOTE_PORT_ENV, port);
        }
    }
}

fn save_failure(cli: &Cli, index: usize, case: &EntryPrefixCase, mismatch: &CaseMismatch) {
    if let Err(err) = fs::create_dir_all(&cli.failure_dir) {
        eprintln!(
            "warning: failed to create {}: {err}",
            cli.failure_dir.display()
        );
        return;
    }
    let stem = format!(
        "{index:03}-{}-{}-{}-{}",
        case.prefix.expectation.label(),
        case.topology.label(),
        case.prefix.name,
        mismatch.profile
    );
    let req_path = cli.failure_dir.join(format!("{stem}.request.bin"));
    if let Ok(mut file) = File::create(&req_path) {
        let _ = case.request.write_to(&mut file);
    }
    let report_path = cli.failure_dir.join(format!("{stem}.txt"));
    let _ = fs::write(&report_path, &mismatch.report);
    if let Ok(mut file) = File::create(cli.failure_dir.join(format!("{stem}.cross86-cold.bin"))) {
        let _ = mismatch.cold.write_to(&mut file);
    }
    if let Some(response) = mismatch.warm.as_ref()
        && let Ok(mut file) = File::create(cli.failure_dir.join(format!("{stem}.cross86-warm.bin")))
    {
        let _ = response.write_to(&mut file);
    }
    if let Some(response) = mismatch.secondary.as_ref()
        && let Ok(mut file) = File::create(
            cli.failure_dir
                .join(format!("{stem}.cross86-secondary.bin")),
        )
    {
        let _ = response.write_to(&mut file);
    }
    if let Ok(mut file) = File::create(cli.failure_dir.join(format!("{stem}.reference.bin"))) {
        let _ = mismatch.reference.write_to(&mut file);
    }
    if let Some(response) = mismatch.secondary_reference.as_ref()
        && let Ok(mut file) = File::create(
            cli.failure_dir
                .join(format!("{stem}.reference-secondary.bin")),
        )
    {
        let _ = response.write_to(&mut file);
    }
}

fn save_report_only(cli: &Cli, index: usize, case: &EntryPrefixCase, report: &str) {
    if let Err(err) = fs::create_dir_all(&cli.failure_dir) {
        eprintln!(
            "warning: failed to create {}: {err}",
            cli.failure_dir.display()
        );
        return;
    }
    let stem = format!(
        "{index:03}-{}-{}-{}",
        case.prefix.expectation.label(),
        case.topology.label(),
        case.prefix.name
    );
    let req_path = cli.failure_dir.join(format!("{stem}.request.bin"));
    if let Ok(mut file) = File::create(&req_path) {
        let _ = case.request.write_to(&mut file);
    }
    let report_path = cli.failure_dir.join(format!("{stem}.txt"));
    let _ = fs::write(&report_path, report);
}

fn print_matrix(matrix: &BTreeMap<(PrefixExpectation, PrefixTopology), CellStats>) {
    let expectations = matrix
        .keys()
        .map(|(expectation, _)| *expectation)
        .collect::<BTreeSet<_>>();
    let topologies = matrix
        .keys()
        .map(|(_, topology)| *topology)
        .collect::<BTreeSet<_>>();
    println!("coverage matrix:");
    print!("{:<18}", "expect/topology");
    for topology in &topologies {
        print!(" {:>18}", topology.label());
    }
    println!();
    for expectation in expectations {
        print!("{:<18}", expectation.label());
        for topology in &topologies {
            let cell = matrix
                .get(&(expectation, *topology))
                .cloned()
                .unwrap_or_default();
            let label = if cell.total == 0 {
                "missing".to_owned()
            } else if cell.failed != 0 || cell.errors != 0 {
                format!("FAIL {}/{}", cell.failed + cell.errors, cell.total)
            } else {
                format!("ok {}/{}", cell.passed, cell.total)
            };
            print!(" {:>18}", label);
        }
        println!();
    }
}
