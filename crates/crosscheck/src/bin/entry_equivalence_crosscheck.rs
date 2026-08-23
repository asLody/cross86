//! Differential checks for runtime-published entries inside compiled units.

use clap::Parser;
use crosscheck::compare;
use crosscheck::cross86_runner::{Cross86ExecutionMode, Cross86Runner, Cross86RunnerOptions};
use crosscheck::generate::generate_multiblock_case;
use rand::SeedableRng;
use rand::rngs::StdRng;
use runtime::code::BlockBudget;
use runtime::frontend::GuestMode;

const CODE_BASE: u64 = 0x5000_2000_0000;

#[derive(Parser)]
#[command(
    name = "entry-equivalence-crosscheck",
    about = "Compare cached multiblock entries with independent compilation"
)]
struct Cli {
    #[arg(long, default_value_t = 2_000)]
    iterations: u64,

    #[arg(long, default_value_t = 0x8df3_6e21_914a_c507)]
    seed: u64,

    #[arg(long, default_value_t = 8)]
    instruction_limit: u16,

    #[arg(long, default_value_t = 12)]
    case_instructions: usize,

    #[arg(long)]
    stop_on_first_failure: bool,
}

fn main() {
    let worker = std::thread::Builder::new()
        .name("entry-equivalence-crosscheck-main".to_owned())
        .stack_size(32 * 1024 * 1024)
        .spawn(run)
        .unwrap_or_else(|error| panic!("failed to start crosscheck worker: {error}"));
    if let Err(payload) = worker.join() {
        std::panic::resume_unwind(payload);
    }
}

fn run() {
    let cli = Cli::parse();
    crosscheck::host::refuse_unsupported_host();
    let subject = runner(cli.instruction_limit, true);
    let reference = runner(1, true);
    let mut rng = StdRng::seed_from_u64(cli.seed);
    let mut generated = 0_u64;
    let mut entries = 0_u64;
    let mut failures = 0_u64;

    while generated < cli.iterations {
        let Some(case) =
            generate_multiblock_case(&mut rng, GuestMode::X86_64, cli.case_instructions.max(1))
        else {
            continue;
        };
        generated += 1;

        let subject_primary = subject.run_with_mode_and_cache_invalidation(
            &case.request,
            Cross86ExecutionMode::Normal,
            true,
        );
        let reference_primary = reference.run_with_mode_and_cache_invalidation(
            &case.request,
            Cross86ExecutionMode::Normal,
            true,
        );
        let (Ok(subject_primary), Ok(reference_primary)) = (subject_primary, reference_primary)
        else {
            continue;
        };
        let primary_mismatches = compare::compare(
            GuestMode::X86_64,
            &subject_primary,
            &reference_primary,
            case.undefined_flags_mask,
            case.fault_undefined_flags_mask,
            case.request.mem_len as usize,
        );
        if !primary_mismatches.is_empty() {
            failures += 1;
            report_mismatch(
                cli.seed,
                generated - 1,
                "primary",
                &case,
                &subject_primary,
                &reference_primary,
                &primary_mismatches,
            );
            if cli.stop_on_first_failure {
                eprintln!(
                    "summary: generated={generated} cached_entries={entries} failures={failures}"
                );
                std::process::exit(1);
            }
        }
        debug_assert!(subject.is_cached(CODE_BASE));

        let code_len = usize::from(case.request.code_len);
        let cached: Vec<_> = (1..code_len)
            .filter(|&offset| case.request.instruction_starts[offset] != 0)
            .map(|offset| CODE_BASE + offset as u64)
            .filter(|&rip| subject.is_cached(rip))
            .collect();

        for entry_rip in cached {
            entries += 1;
            let subject_result = subject.run_with_mode_at_entry_and_cache_invalidation(
                &case.request,
                Cross86ExecutionMode::Normal,
                CODE_BASE,
                entry_rip,
                false,
            );
            let reference_result = reference.run_with_mode_at_entry_and_cache_invalidation(
                &case.request,
                Cross86ExecutionMode::Normal,
                CODE_BASE,
                entry_rip,
                true,
            );

            let (Ok(subject_result), Ok(reference_result)) = (subject_result, reference_result)
            else {
                continue;
            };
            let mismatches = compare::compare(
                GuestMode::X86_64,
                &subject_result,
                &reference_result,
                case.undefined_flags_mask,
                case.fault_undefined_flags_mask,
                case.request.mem_len as usize,
            );
            if mismatches.is_empty() {
                continue;
            }

            failures += 1;
            report_mismatch(
                cli.seed,
                generated - 1,
                &format!("entry+{:#x}", entry_rip - CODE_BASE),
                &case,
                &subject_result,
                &reference_result,
                &mismatches,
            );
            if cli.stop_on_first_failure {
                eprintln!(
                    "summary: generated={generated} cached_entries={entries} failures={failures}"
                );
                std::process::exit(1);
            }
        }
    }

    println!("summary: generated={generated} cached_entries={entries} failures={failures}");
    if failures != 0 {
        std::process::exit(1);
    }
}

fn report_mismatch(
    seed: u64,
    case_index: u64,
    entry: &str,
    case: &crosscheck::generate::GeneratedCase,
    subject: &crosscheck::state::TestResponse,
    reference: &crosscheck::state::TestResponse,
    mismatches: &[compare::Mismatch],
) {
    eprintln!(
        "MISMATCH seed={seed:#x} case={case_index} entry={entry} kind={:?}",
        case.kind
    );
    eprintln!(
        "code={}",
        hex(&case.request.code_bytes[..usize::from(case.request.code_len)])
    );
    eprintln!(
        "initial r9={:#018x} r10={:#018x} r11={:#018x}",
        case.request.gpr[9], case.request.gpr[10], case.request.gpr[11]
    );
    eprintln!(
        "subject r9={:#018x} r10={:#018x} r11={:#018x}",
        subject.gpr[9], subject.gpr[10], subject.gpr[11]
    );
    eprintln!(
        "reference r9={:#018x} r10={:#018x} r11={:#018x}",
        reference.gpr[9], reference.gpr[10], reference.gpr[11]
    );
    for mismatch in mismatches.iter().take(24) {
        eprintln!("  {mismatch:?}");
    }
}

fn runner(instruction_limit: u16, block_link_enabled: bool) -> Cross86Runner {
    Cross86Runner::new_with_options(
        GuestMode::X86_64,
        Cross86RunnerOptions {
            block_budget: BlockBudget {
                instruction_limit,
                ..BlockBudget::DEFAULT
            },
            block_link_enabled,
            ..Cross86RunnerOptions::default()
        },
    )
    .unwrap_or_else(|error| panic!("runner initialization failed: {error}"))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use core::fmt::Write;
        let _ = write!(out, "{byte:02x}");
    }
    out
}
