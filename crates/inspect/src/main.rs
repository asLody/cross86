//! Ad-hoc x86 to AArch64 codegen inspection CLI.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::PathBuf;

use backend_aarch64::RegisterConstraints;
use backend_aarch64::{HostFeatures, TsoMode};
use clap::Parser;
use iced_x86::Code;
use inspect::compile::{InspectConfig, compile_case};
use inspect::format::format_snapshot;
use inspect::snapshot::parse_inspect_case;
use inspect::supported_case::render_all_supported_mode64_case;
use runtime::frontend::GuestMode;

#[derive(Parser, Debug)]
#[command(
    name = "inspect",
    about = "Compile x86/x86-64 assembly with cross86 and print the generated AArch64 listing"
)]
struct Cli {
    /// Inline x86 assembly. Multi-line input is supported.
    #[arg(
        long,
        conflicts_with_all = ["file", "emit_supported_case", "emit_support_gaps"],
        value_name = "ASM"
    )]
    asm: Option<String>,

    /// Input file. Raw x86 asm and inspect case files are both supported.
    #[arg(
        long,
        conflicts_with_all = ["asm", "emit_supported_case", "emit_support_gaps"],
        value_name = "PATH"
    )]
    file: Option<PathBuf>,

    /// Print a generated inspect case covering every currently supported mode64 opcode.
    #[arg(long, conflicts_with_all = ["asm", "file"])]
    emit_supported_case: bool,

    /// Group unsupported long-mode opcode forms by x86 mnemonic.
    #[arg(long, conflicts_with_all = ["asm", "file", "emit_supported_case"])]
    emit_support_gaps: bool,

    /// Print a TSV map of iced_x86::Code discriminant → name.
    #[arg(
        long,
        conflicts_with_all = ["asm", "file", "emit_supported_case", "emit_support_gaps"]
    )]
    emit_code_id_map: bool,

    /// Override guest bitness for raw asm or inspect case files.
    #[arg(long, value_name = "32|64")]
    bits: Option<u8>,

    /// Override TSO mode: barriered, acqrel, relaxed.
    #[arg(long, value_name = "MODE")]
    tso: Option<String>,

    /// Override host features. Accepts comma or whitespace separated names.
    #[arg(long, value_name = "LIST")]
    features: Option<String>,

    /// Preserve architecturally precise state at faulting instructions.
    #[arg(long)]
    precise_faults: bool,

    /// Restrict lowering scratch banks to the ARM64EC register budget.
    #[arg(long)]
    arm64ec_scratch_budget: bool,

    /// Override the maximum guest instructions in one compiled superblock.
    #[arg(long, value_name = "N")]
    instruction_limit: Option<u16>,

    /// Override the maximum decoded basic blocks in one compiled superblock.
    #[arg(long, value_name = "N")]
    block_limit: Option<u16>,

    /// Annotate each emitted AArch64 instruction with its unit-relative offset.
    #[arg(long)]
    show_host_offsets: bool,

    /// Print lifted and optimized AArch64 IR before the generated assembly.
    #[arg(long)]
    show_ir: bool,

    /// Also dump the complete emitted unit, including prologue and exit glue
    #[arg(long)]
    show_unit: bool,
}

fn main() {
    let cli = Cli::parse();
    match run(cli) {
        Ok(output) => print!("{output}"),
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
}

fn emit_code_id_map() -> Result<String, String> {
    let mut out = String::new();
    for code in Code::values() {
        let id = code as u32;
        writeln!(out, "{id}\t{code:?}").unwrap();
    }
    Ok(out)
}

fn emit_support_gaps() -> Result<String, String> {
    let mut gaps = BTreeMap::<String, Vec<Code>>::new();
    for code in Code::values().filter(|code| code.op_code().mode64()) {
        if !backend_aarch64::introspection::is_supported_code(code) {
            gaps.entry(format!("{:?}", code.mnemonic()))
                .or_default()
                .push(code);
        }
    }

    let forms = gaps.values().map(Vec::len).sum::<usize>();
    let mut groups = gaps.into_iter().collect::<Vec<_>>();
    groups.sort_by(|(lhs_name, lhs), (rhs_name, rhs)| {
        rhs.len()
            .cmp(&lhs.len())
            .then_with(|| lhs_name.cmp(rhs_name))
    });

    let mut out = format!(
        "unsupported mode64 forms={forms} mnemonics={}\n",
        groups.len()
    );
    for (mnemonic, codes) in groups {
        writeln!(out, "{:>4}\t{mnemonic}", codes.len()).unwrap();
        for code in codes {
            writeln!(out, "\t{code:?}").unwrap();
        }
    }
    Ok(out)
}

fn run(cli: Cli) -> Result<String, String> {
    if cli.emit_code_id_map {
        return emit_code_id_map();
    }

    if cli.emit_support_gaps {
        return emit_support_gaps();
    }

    if cli.emit_supported_case {
        if let Some(bits) = cli.bits {
            if bits != 64 {
                return Err("--emit-supported-case currently emits the mode64 case only; use --bits 64 or omit --bits".to_owned());
            }
        }
        return render_all_supported_mode64_case();
    }

    let input = read_input(&cli)?;
    let (mut config, snippets) = parse_input_text(&input)?;

    if let Some(bits) = cli.bits {
        config.guest_mode = parse_guest_mode(bits)?;
    }
    if let Some(tso) = cli.tso.as_deref() {
        config.tso_mode =
            TsoMode::from_name(tso).ok_or_else(|| format!("unknown tso mode: {tso}"))?;
    }
    if let Some(features) = cli.features.as_deref() {
        config.host_features = parse_features_spec(features)?;
    }
    if cli.precise_faults {
        config.precise_faults = true;
    }
    if cli.arm64ec_scratch_budget {
        config.register_constraints = RegisterConstraints::ARM64EC_SCRATCH_BUDGET;
    }
    if let Some(instruction_limit) = cli.instruction_limit {
        if instruction_limit == 0 {
            return Err("--instruction-limit must be greater than zero".to_owned());
        }
        config.instruction_limit = instruction_limit;
    }
    if let Some(block_limit) = cli.block_limit {
        if block_limit == 0 {
            return Err("--block-limit must be greater than zero".to_owned());
        }
        config.block_limit = block_limit;
    }
    if cli.show_host_offsets {
        config.show_host_offsets = true;
    }
    if cli.show_ir {
        config.show_ir = true;
    }
    if cli.show_unit {
        config.show_unit = true;
    }

    let result = compile_case(&snippets, &config)?;
    let mut out = String::new();
    let _ = writeln!(out, "; bits: {}", config.guest_bits());
    out.push_str(&format_snapshot(&result)?);
    Ok(out)
}

fn read_input(cli: &Cli) -> Result<String, String> {
    if let Some(asm) = &cli.asm {
        return Ok(asm.clone());
    }

    if let Some(path) = &cli.file {
        return fs::read_to_string(path).map_err(|err| format!("read {}: {err}", path.display()));
    }

    let mut input = String::new();
    std::io::stdin()
        .read_to_string(&mut input)
        .map_err(|err| format!("read stdin: {err}"))?;

    if input.trim().is_empty() {
        return Err(
            "no x86 asm provided; pass --asm, --file, or pipe an asm snippet on stdin".to_owned(),
        );
    }

    Ok(input)
}

fn parse_input_text(input: &str) -> Result<(InspectConfig, Vec<String>), String> {
    if input.trim().is_empty() {
        return Err("assembly input is empty".to_owned());
    }

    if looks_like_case_file(input) {
        return parse_inspect_case(input);
    }

    Ok((InspectConfig::default(), vec![input.to_owned()]))
}

fn looks_like_case_file(input: &str) -> bool {
    input.lines().any(|line| line.trim() == "--------")
}

fn parse_guest_mode(bits: u8) -> Result<GuestMode, String> {
    match bits {
        64 => Ok(GuestMode::X86_64),
        32 => Ok(GuestMode::X86),
        _ => Err(format!(
            "unsupported guest bitness: {bits} (expected 32 or 64)"
        )),
    }
}

fn parse_features_spec(spec: &str) -> Result<HostFeatures, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed == "(none)" {
        return Ok(HostFeatures::empty());
    }

    let mut features = HostFeatures::empty();
    for name in trimmed.split(|ch: char| ch == ',' || ch.is_ascii_whitespace()) {
        if name.is_empty() {
            continue;
        }
        features |= HostFeatures::flag_by_name(name)
            .ok_or_else(|| format!("unknown host feature: {name}"))?;
    }
    Ok(features)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_feature_lists_with_commas_or_spaces() {
        let parsed = parse_features_spec("LSE, RCPC RCPC2").expect("feature list parses");
        assert!(parsed.contains(HostFeatures::LSE));
        assert!(parsed.contains(HostFeatures::RCPC));
        assert!(parsed.contains(HostFeatures::RCPC2));
    }

    #[test]
    fn raw_asm_stays_single_snippet() {
        let (_, snippets) = parse_input_text("add [rax], rbx\n").expect("raw asm parses");
        assert_eq!(snippets, vec!["add [rax], rbx\n"]);
    }

    #[test]
    fn case_input_uses_existing_parser() {
        let (config, snippets) =
            parse_input_text("bits = 32\nprecise_faults = true\n--------\ninc eax\n")
                .expect("case input parses");
        assert_eq!(config.guest_mode, GuestMode::X86);
        assert!(config.precise_faults);
        assert_eq!(snippets, vec!["inc eax"]);
    }

    #[test]
    fn guest_mode_only_accepts_32_or_64() {
        assert_eq!(parse_guest_mode(32).unwrap(), GuestMode::X86);
        assert_eq!(parse_guest_mode(64).unwrap(), GuestMode::X86_64);
        assert!(parse_guest_mode(16).is_err());
    }

    #[test]
    fn show_ir_prints_the_complete_compiler_pipeline() {
        let output = inspect_asm("add rax, rbx", true);

        assert!(output.contains("======== lifted IR\n"));
        assert!(output.contains("======== optimized IR\n"));
        assert!(output.contains("======== AArch64\n"));
        assert!(output.contains("add rax,rbx"));
    }

    #[test]
    fn default_output_does_not_include_ir() {
        let output = inspect_asm("add rax, rbx", false);

        assert!(!output.contains("======== lifted IR\n"));
        assert!(!output.contains("======== optimized IR\n"));
        assert!(output.contains("add rax,rbx"));
    }

    #[test]
    fn mixed_adx_chain_fits_runtime_register_pressure() {
        let output = inspect_asm(
            "mov rbx, r8\n\
             mulx r8, rax, [rsi]\n\
             adcx rbx, rax\n\
             adox r8, r9\n\
             mulx r9, rax, [rsi+8]\n\
             adcx r8, rax\n\
             nop",
            true,
        );

        assert!(output.contains("; x86_count: 6,"));
        assert!(output.contains("adc_with_flags"));
        assert!(output.contains("======== AArch64\n"));
    }

    #[test]
    fn zero_extended_high_byte_reuses_the_extract_result() {
        let output = inspect_asm("movzx ecx, ah\nmovsxd r15, ecx", false);

        assert_eq!(
            output.matches("ubfx ").count(),
            1,
            "the high-byte extract already has a zero-extended register representation"
        );
        assert!(output.contains("sxtw x29, w7"));
    }

    #[test]
    fn zero_extended_narrow_result_reuses_the_truncate() {
        let output = inspect_asm("cmp ax, bx\nret", false);

        assert_eq!(
            output.matches("uxth ").count(),
            3,
            "the truncated comparison result already has zeroed upper bits"
        );
    }

    #[test]
    fn scalar_fp_chain_writes_zero_upper_results_directly() {
        let output = inspect_asm(
            "pxor xmm0, xmm0\n\
             cvtsi2ss xmm0, rax\n\
             addss xmm0, xmm0\n\
             ret",
            false,
        );

        assert!(output.contains("scvtf s16, x4"));
        assert!(output.contains("fadd s16, s16, s16"));
        assert!(!output.contains("mov v16.s[0]"));
    }

    #[test]
    fn narrow_test_sets_nzcv_with_one_shifted_add() {
        let output = inspect_asm(
            "test al, al\n\
             jne taken\n\
             nop\n\
             taken:\n\
             ret",
            false,
        );

        assert!(output.contains("cmn wzr, w4, lsl #24"));
        assert!(!output.contains("lsl w0, w4, #0x18"));
    }

    #[test]
    fn instruction_limit_exposes_compilation_boundaries() {
        let output = inspect_asm_with_limit(
            "cmp rdi, rsi\n\
             jne target\n\
             nop\n\
             target:\n\
             setp cl",
            true,
            Some(1),
        );

        assert!(output.contains("; x86_count: 1,"));
        assert!(!output.contains("@ setp cl"));
    }

    fn inspect_asm(asm: &str, show_ir: bool) -> String {
        inspect_asm_with_limit(asm, show_ir, None)
    }

    fn inspect_asm_with_limit(asm: &str, show_ir: bool, instruction_limit: Option<u16>) -> String {
        run(Cli {
            asm: Some(asm.to_owned()),
            file: None,
            emit_supported_case: false,
            emit_support_gaps: false,
            emit_code_id_map: false,
            bits: None,
            tso: None,
            features: None,
            precise_faults: false,
            arm64ec_scratch_budget: false,
            instruction_limit,
            block_limit: None,
            show_host_offsets: false,
            show_ir,
            show_unit: false,
        })
        .expect("inspect compiles")
    }

    #[test]
    fn file_detection_is_separator_based() {
        assert!(looks_like_case_file("--------\ninc eax\n"));
        assert!(!looks_like_case_file("inc eax\n"));
    }
}
