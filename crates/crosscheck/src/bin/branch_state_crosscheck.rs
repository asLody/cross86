//! Structured transfer-state differential cross-checker.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

use clap::Parser;
use crosscheck::branch_state::{
    BranchStateCase, EventKind, LayoutKind, RewriteKind, StateKind, TransferKind,
};
use crosscheck::compare;
use crosscheck::cross86_runner::{
    ALLOCATION_STRESS_CONSTRAINTS, Cross86Runner, Cross86RunnerOptions,
};
use crosscheck::probe;
use crosscheck::reference::{LocalRunner, ReferenceRunner, RemoteRunner};
use crosscheck::state::TestResponse;
use runtime::code::BlockBudget;
use runtime::frontend::GuestMode;

const DEFAULT_X86_RUNNER_FILE: &str = "x86-runner.txt";
const DEFAULT_REMOTE_X64_HARNESS: &str = "/tmp/cross86-crosscheck/harness-x64";
const REMOTE_PASSWORD_ENV: &str = "CROSSCHECK_REMOTE_PASSWORD";
const REMOTE_PORT_ENV: &str = "CROSSCHECK_REMOTE_PORT";
const OBSERVE_OFFSET: usize = 0x80;
const OBSERVE_LEN: usize = 0x40;
const MAX_MISMATCHES_PER_PHASE: usize = 24;

#[derive(Parser)]
#[command(
    name = "branch-state-crosscheck",
    about = "Structured differential cross-checking for branch/transfer state bugs"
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
    #[arg(long, default_value = "target/branch-state-failures")]
    failure_dir: PathBuf,

    /// Only run cases whose generated name contains this substring.
    #[arg(long)]
    case_filter: Option<String>,

    /// Only run cases with this event label.
    #[arg(long)]
    event_filter: Option<String>,

    /// Only run cases with this layout label.
    #[arg(long)]
    layout_filter: Option<String>,

    /// Only run cases with this rewrite label.
    #[arg(long)]
    rewrite_filter: Option<String>,

    /// Only run cross86 profiles whose label contains this substring.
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
        .name("branch-state-crosscheck-main".to_owned())
        .stack_size(32 * 1024 * 1024)
        .spawn(main_inner);
    let Ok(worker) = worker else {
        panic!("failed to spawn branch-state-crosscheck main thread");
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

    let cases = filtered_cases(&cli);
    eprintln!("branch-state cases: {}", cases.len());
    print_factor_coverage(&cases);
    let profiles = build_cross86_profiles(&cli);
    if cases.is_empty() {
        eprintln!("no branch-state cases matched filter");
        std::process::exit(2);
    }
    if profiles.is_empty() {
        eprintln!("no cross86 profiles matched filter");
        std::process::exit(2);
    }
    eprintln!(
        "cross86 profiles: {}",
        profiles
            .iter()
            .map(|profile| profile.label)
            .collect::<Vec<_>>()
            .join(", ")
    );

    let mut matrix = BTreeMap::<(TransferKind, StateKind), CellStats>::new();
    let mut failures = 0u64;
    let mut errors = 0u64;

    for (index, case) in cases.iter().enumerate() {
        let reference_response = match run_reference_case(reference.as_mut(), case) {
            Ok(response) => response,
            Err(report) => {
                let cell = matrix
                    .entry((case.factors.transfer, case.factors.state))
                    .or_default();
                cell.total += profiles.len() as u64;
                cell.errors += profiles.len() as u64;
                errors += profiles.len() as u64;
                eprintln!(
                    "ERROR [{index:03}] transfer={} state={} {}: {report}",
                    case.factors.transfer.label(),
                    case.factors.state.label(),
                    case.name
                );
                save_report_only(&cli, index, case, &report);
                if cli.stop_on_first_failure {
                    break;
                }
                continue;
            }
        };

        for profile in &profiles {
            let cell = matrix
                .entry((case.factors.transfer, case.factors.state))
                .or_default();
            cell.total += 1;

            let result =
                run_case_profile(&cli, profile, reference.as_ref(), case, &reference_response);
            match result {
                Ok(()) => {
                    cell.passed += 1;
                    println!(
                        "PASS [{index:03}] {:<18} {:<12} {:<17} {}",
                        case.factors.transfer.label(),
                        case.factors.state.label(),
                        profile.label,
                        case.name
                    );
                }
                Err(CaseFailure::Mismatch(mismatch)) => {
                    cell.failed += 1;
                    failures += 1;
                    eprintln!(
                        "MISMATCH [{index:03}] transfer={} state={} profile={} {}",
                        case.factors.transfer.label(),
                        case.factors.state.label(),
                        profile.label,
                        case.name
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
                        "ERROR [{index:03}] transfer={} state={} profile={} {}: {report}",
                        case.factors.transfer.label(),
                        case.factors.state.label(),
                        profile.label,
                        case.name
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
        "summary: total={} failures={} errors={}",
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
    reference: TestResponse,
}

fn run_reference_case(
    reference: &mut dyn ReferenceRunner,
    case: &BranchStateCase,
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
    reference: &dyn ReferenceRunner,
    case: &BranchStateCase,
    reference_response: &TestResponse,
) -> Result<(), CaseFailure> {
    let cold = profile
        .runner
        .run_with_mode_and_cache_invalidation(
            &case.request,
            crosscheck::cross86_runner::Cross86ExecutionMode::Normal,
            true,
        )
        .map_err(|err| CaseFailure::RunnerError(format!("cross86 cold: {err}")))?;
    let warm = if cli.warm {
        Some(
            profile
                .runner
                .run_with_mode_and_cache_invalidation(
                    &case.request,
                    crosscheck::cross86_runner::Cross86ExecutionMode::Normal,
                    false,
                )
                .map_err(|err| CaseFailure::RunnerError(format!("cross86 warm: {err}")))?,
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
        let self_mismatches = compare::compare(
            case.request.guest_mode,
            &cold,
            warm,
            0,
            0,
            case.request.mem_len as usize,
        );
        if !self_mismatches.is_empty() {
            report.push_str("phase=cold-vs-warm\n");
            for mismatch in self_mismatches {
                report.push_str(&format!("{mismatch}\n"));
            }
        }
    }

    if report.is_empty() {
        Ok(())
    } else {
        Err(CaseFailure::Mismatch(CaseMismatch {
            profile: profile.label,
            report,
            cold,
            warm,
            reference: reference_response.clone(),
        }))
    }
}

fn compare_phase(
    reference: &dyn ReferenceRunner,
    case: &BranchStateCase,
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
    let mut cross86_compare = cross86_response.clone();
    let mut reference_compare = reference_response.clone();
    cross86_compare.mem_observe_len = 0;
    reference_compare.mem_observe_len = 0;
    cross86_compare.stack_out = [0; crosscheck::state::STACK_WINDOW_SIZE];
    reference_compare.stack_out = [0; crosscheck::state::STACK_WINDOW_SIZE];

    let mut mismatches = compare::compare(
        case.request.guest_mode,
        &cross86_compare,
        &reference_compare,
        0,
        if case.factors.event == EventKind::MemoryFault {
            compare::ARITHMETIC_FLAGS
        } else {
            0
        },
        0,
    );
    append_observe_window_mismatches(&cross86_response, &reference_response, &mut mismatches);
    if mismatches.is_empty() {
        return;
    }
    report.push_str(&format!("profile={profile} phase={phase}\n"));
    for mismatch in mismatches.iter().take(MAX_MISMATCHES_PER_PHASE) {
        report.push_str(&format!("{mismatch}\n"));
    }
    if mismatches.len() > MAX_MISMATCHES_PER_PHASE {
        report.push_str(&format!(
            "... {} additional mismatches omitted\n",
            mismatches.len() - MAX_MISMATCHES_PER_PHASE
        ));
    }
}

fn append_observe_window_mismatches(
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &mut Vec<compare::Mismatch>,
) {
    for i in OBSERVE_OFFSET..OBSERVE_OFFSET + OBSERVE_LEN {
        if cross86.mem_out[i] != reference.mem_out[i] {
            mismatches.push(compare::Mismatch::Memory {
                offset: i - OBSERVE_OFFSET,
                cross86: cross86.mem_out[i],
                reference: reference.mem_out[i],
            });
            break;
        }
    }
}

fn filtered_cases(cli: &Cli) -> Vec<BranchStateCase> {
    crosscheck::branch_state::generate_branch_state_cases()
        .into_iter()
        .filter(|case| {
            cli.case_filter
                .as_ref()
                .is_none_or(|needle| case.name.contains(needle))
                && cli
                    .event_filter
                    .as_deref()
                    .is_none_or(|label| case.factors.event.label() == label)
                && cli
                    .layout_filter
                    .as_deref()
                    .is_none_or(|label| case.factors.layout.label() == label)
                && cli
                    .rewrite_filter
                    .as_deref()
                    .is_none_or(|label| case.factors.rewrite.label() == label)
        })
        .collect()
}

fn print_factor_coverage(cases: &[BranchStateCase]) {
    let mut counts = BTreeMap::<(EventKind, LayoutKind, RewriteKind), usize>::new();
    for case in cases {
        *counts
            .entry((
                case.factors.event,
                case.factors.layout,
                case.factors.rewrite,
            ))
            .or_default() += 1;
    }
    for ((event, layout, rewrite), count) in counts {
        eprintln!(
            "factor event={} layout={} rewrite={} cases={count}",
            event.label(),
            layout.label(),
            rewrite.label(),
        );
    }
}

fn build_cross86_profiles(cli: &Cli) -> Vec<RunnerProfile> {
    cross86_profile_specs()
        .into_iter()
        .filter(|spec| {
            cli.profile_filter
                .as_ref()
                .is_none_or(|needle| spec.label.contains(needle))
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

fn save_failure(cli: &Cli, index: usize, case: &BranchStateCase, mismatch: &CaseMismatch) {
    if let Err(err) = fs::create_dir_all(&cli.failure_dir) {
        eprintln!(
            "warning: failed to create {}: {err}",
            cli.failure_dir.display()
        );
        return;
    }
    let stem = format!("{index:03}-{}-{}", case.factors.slug(), mismatch.profile);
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
    if let Ok(mut file) = File::create(cli.failure_dir.join(format!("{stem}.reference.bin"))) {
        let _ = mismatch.reference.write_to(&mut file);
    }
}

fn save_report_only(cli: &Cli, index: usize, case: &BranchStateCase, report: &str) {
    if let Err(err) = fs::create_dir_all(&cli.failure_dir) {
        eprintln!(
            "warning: failed to create {}: {err}",
            cli.failure_dir.display()
        );
        return;
    }
    let stem = format!("{index:03}-{}", case.factors.slug());
    let req_path = cli.failure_dir.join(format!("{stem}.request.bin"));
    if let Ok(mut file) = File::create(&req_path) {
        let _ = case.request.write_to(&mut file);
    }
    let report_path = cli.failure_dir.join(format!("{stem}.txt"));
    let _ = fs::write(&report_path, report);
}

fn print_matrix(matrix: &BTreeMap<(TransferKind, StateKind), CellStats>) {
    let transfers = matrix
        .keys()
        .map(|(transfer, _)| *transfer)
        .collect::<BTreeSet<_>>();
    let states = matrix
        .keys()
        .map(|(_, state)| *state)
        .collect::<BTreeSet<_>>();
    println!("coverage matrix:");
    print!("{:<18}", "transfer/state");
    for state in &states {
        print!(" {:>12}", state.label());
    }
    println!();
    for transfer in transfers {
        print!("{:<18}", transfer.label());
        for state in &states {
            let cell = matrix.get(&(transfer, *state)).cloned().unwrap_or_default();
            let label = if cell.total == 0 {
                "missing".to_owned()
            } else if cell.failed != 0 || cell.errors != 0 {
                format!("FAIL {}/{}", cell.failed + cell.errors, cell.total)
            } else {
                format!("ok {}/{}", cell.passed, cell.total)
            };
            print!(" {:>12}", label);
        }
        println!();
    }
}

#[allow(dead_code)]
fn remote_harness_ready(ssh_dest: &str, remote_harness: &str) -> bool {
    let probe = probe::probe_remote_basic(ssh_dest, remote_harness);
    probe.runtime == probe::ReferenceRuntime::Native
        && probe
            .protocol
            .is_some_and(probe::HarnessProtocol::supports_required_capabilities)
}
