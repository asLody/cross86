//! Extracts a real x86-64 binary window into a crosscheck oracle request.

use std::error::Error;
use std::fs::{self, File};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use clap::Parser;
use crosscheck::generate::{
    TEST_RSP_X64, TraceGuidedOptions, build_trace_guided_case_variant,
    canonicalize_request_rflags, trace_guided_program,
};
use crosscheck::state::{MAX_CODE_LEN, STACK_WINDOW_SIZE, TestRequest};
use iced_x86::{
    Code, Decoder, DecoderError, DecoderOptions, FlowControl, Formatter as _, Instruction,
    Mnemonic, NasmFormatter, OpKind, Register,
};
use object::{Architecture, Object, ObjectSection, SectionFlags, SectionKind};
use rand::SeedableRng;
use rand::rngs::StdRng;
use runtime::frontend::GuestMode;

const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const RFLAGS_IF: u64 = 1 << 9;
const MAX_HAZARD_INSTRUCTIONS: usize = 48;

#[derive(Debug, Parser)]
#[command(
    name = "binary-oracle-request",
    about = "Extract a self-contained x86-64 binary window into a crosscheck replay request"
)]
struct Args {
    /// PE/ELF/Mach-O image containing the source instructions.
    image: PathBuf,

    /// Virtual address of the first instruction, including the image base.
    #[arg(
        long,
        value_parser = parse_u64,
        required_unless_present_any = ["scan_wide_flag_homes", "scan_linear_windows", "va_file"]
    )]
    va: Option<u64>,

    /// Read FEX-observed basic-block entry VAs from a text file and emit a replay corpus.
    #[arg(long)]
    va_file: Option<PathBuf>,

    /// Number of instructions to copy from the source image.
    #[arg(long, default_value_t = 1)]
    instructions: usize,

    /// Scan executable sections for live 64-bit flag results later stored or consumed.
    #[arg(long)]
    scan_wide_flag_homes: bool,

    /// Scan executable sections linearly and emit basic-block replay requests.
    #[arg(long)]
    scan_linear_windows: bool,

    /// Write scan hits as request files under this directory.
    #[arg(long)]
    output_dir: Option<PathBuf>,

    /// Maximum number of scan hits to emit as request files.
    #[arg(long, default_value_t = 64)]
    limit: usize,

    /// Keep every Nth decoded instruction start when scanning linear windows.
    #[arg(long, default_value_t = 1, requires = "scan_linear_windows")]
    linear_stride: usize,

    /// Start offset within the linear scan stride.
    #[arg(long, default_value_t = 0, requires = "scan_linear_windows")]
    linear_offset: usize,

    /// Maximum instructions decoded for each FEX-observed basic block.
    #[arg(long, default_value_t = 32, requires = "va_file")]
    block_max_instructions: usize,

    /// Synthetic architectural-state variant used by the trace-guided generator.
    #[arg(long, default_value_t = 0)]
    variant: usize,

    /// Stable seed used to synthesize the initial state.
    #[arg(long, default_value_t = 0x6372_6f73_7338_366f)]
    seed: u64,

    /// Replace the top stack word with this target and start immediately below stack top.
    #[arg(long, value_parser = parse_u64)]
    return_target: Option<u64>,

    /// Allow trace-guided requests whose memory inputs cannot be made self-contained.
    #[arg(long)]
    allow_unconstrained_memory: bool,

    /// Output crosscheck request file.
    #[arg(
        long,
        required_unless_present_any = ["scan_wide_flag_homes", "scan_linear_windows", "va_file"]
    )]
    output: Option<PathBuf>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let image = fs::read(&args.image)?;
    let file = object::File::parse(image.as_slice())?;
    if file.architecture() != Architecture::X86_64 {
        return Err(format!("unsupported image architecture: {:?}", file.architecture()).into());
    }

    if args.scan_wide_flag_homes {
        return scan_image(&args, &file);
    }

    if args.scan_linear_windows {
        return scan_linear_image(&args, &file);
    }

    if let Some(va_file) = &args.va_file {
        return write_fex_corpus(&args, &file, va_file);
    }

    if args.instructions == 0 {
        return Err("--instructions must be non-zero".into());
    }
    let va = args
        .va
        .ok_or("--va is required unless scanning or --va-file is used")?;
    let output = args
        .output
        .as_ref()
        .ok_or("--output is required unless scanning or --va-file is used")?;
    let (section, code) = extract_window(&file, va, args.instructions)?;
    write_request(&args, va, &section, &code, output, false)?;
    Ok(())
}

fn write_fex_corpus(
    args: &Args,
    file: &object::File<'_>,
    va_file: &std::path::Path,
) -> Result<(), Box<dyn Error>> {
    if args.block_max_instructions == 0 {
        return Err("--block-max-instructions must be non-zero".into());
    }
    let output_dir = args
        .output_dir
        .as_ref()
        .ok_or("--output-dir is required with --va-file")?;
    fs::create_dir_all(output_dir)?;

    let entries = fs::read_to_string(va_file)?;
    let mut observed = 0_usize;
    let mut emitted = 0_usize;
    let mut rejected = 0_usize;
    for line in entries.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        observed += 1;
        if emitted >= args.limit {
            break;
        }
        let va = match parse_u64(line) {
            Ok(va) => va,
            Err(_) => {
                rejected += 1;
                continue;
            }
        };
        let (section, code) = match extract_basic_block(file, va, args.block_max_instructions) {
            Ok(window) => window,
            Err(_) => {
                rejected += 1;
                continue;
            }
        };
        let output = output_dir.join(format!("va-{va:x}.bin"));
        match write_request(args, va, &section, &code, &output, true) {
            Ok(()) => emitted += 1,
            Err(_) => rejected += 1,
        }
    }
    println!(
        "image={} observed={} emitted={} rejected={} output_dir={}",
        args.image.display(),
        observed,
        emitted,
        rejected,
        output_dir.display()
    );
    Ok(())
}

fn scan_image(args: &Args, file: &object::File<'_>) -> Result<(), Box<dyn Error>> {
    let mut hits = Vec::new();
    for section in file.sections() {
        if !section_is_executable(&section) {
            continue;
        }
        let start = section.address();
        let data = section.data()?;
        let name = section.name()?.to_owned();
        for window in scan_section(start, data) {
            hits.push((name.clone(), window));
        }
    }

    hits.sort_by(|left, right| {
        right
            .1
            .instruction_count
            .cmp(&left.1.instruction_count)
            .then_with(|| left.1.va.cmp(&right.1.va))
    });

    println!(
        "image={} wide-flag-home hits={}",
        args.image.display(),
        hits.len()
    );
    if let Some(dir) = &args.output_dir {
        fs::create_dir_all(dir)?;
    }

    let mut emitted = 0_usize;
    let mut rejected = 0_usize;
    for (index, (section, window)) in hits.iter().enumerate() {
        if index < 20 {
            println!(
                "  va={:#x} instructions={} section={} {}",
                window.va,
                window.instruction_count,
                section,
                format_code(window.va, &window.code)
            );
        } else if index == 20 {
            println!("  ... {} more hits", hits.len() - 20);
        }
        let Some(dir) = &args.output_dir else {
            continue;
        };
        if emitted >= args.limit {
            continue;
        }
        let output = dir.join(format!("va-{:x}.bin", window.va));
        match write_request(args, window.va, section, &window.code, &output, false) {
            Ok(()) => emitted += 1,
            Err(_) => rejected += 1,
        }
    }
    if args.output_dir.is_some() {
        println!("emitted={emitted} rejected={rejected}");
    }
    Ok(())
}

fn scan_linear_image(args: &Args, file: &object::File<'_>) -> Result<(), Box<dyn Error>> {
    if args.instructions == 0 {
        return Err("--instructions must be non-zero".into());
    }
    if args.linear_stride == 0 {
        return Err("--linear-stride must be non-zero".into());
    }
    if args.linear_offset >= args.linear_stride {
        return Err("--linear-offset must be smaller than --linear-stride".into());
    }
    let output_dir = args
        .output_dir
        .as_ref()
        .ok_or("--output-dir is required with --scan-linear-windows")?;
    fs::create_dir_all(output_dir)?;

    let mut starts = 0_usize;
    let mut sampled = 0_usize;
    let mut emitted = 0_usize;
    let mut rejected = 0_usize;
    let mut invalid = 0_usize;

    'sections: for section in file.sections() {
        if !section_is_executable(&section) {
            continue;
        }
        let start = section.address();
        let data = section.data()?;
        let section_name = section.name()?.to_owned();
        let mut offset = 0_usize;
        while offset < data.len() {
            let Some(va) = start.checked_add(offset as u64) else {
                break;
            };
            let mut decoder = Decoder::with_ip(64, &data[offset..], va, DecoderOptions::AMD);
            if !decoder.can_decode() {
                break;
            }
            let instruction = match catch_unwind(AssertUnwindSafe(|| decoder.decode())) {
                Ok(instruction) => instruction,
                Err(_) => {
                    invalid += 1;
                    offset += 1;
                    continue;
                }
            };
            let len = decoder.position();
            if decoder.last_error() != DecoderError::None || len == 0 {
                invalid += 1;
                offset += 1;
                continue;
            }

            let start_index = starts;
            starts += 1;
            if start_index % args.linear_stride == args.linear_offset {
                sampled += 1;
                if emitted < args.limit {
                    let output = output_dir.join(format!("va-{va:x}.bin"));
                    match decode_basic_block_bytes(&data[offset..], va, args.instructions).and_then(
                        |code| write_request(args, va, &section_name, &code, &output, true),
                    ) {
                        Ok(()) => emitted += 1,
                        Err(_) => rejected += 1,
                    }
                } else {
                    break 'sections;
                }
            }

            offset += len;
            if instruction.flow_control() != FlowControl::Next {
                // Keep scanning linearly after control-flow boundaries: obfuscated PE
                // sections often contain many independent block entries.
            }
        }
    }

    println!(
        "image={} linear-window starts={} sampled={} emitted={} rejected={} invalid={} output_dir={}",
        args.image.display(),
        starts,
        sampled,
        emitted,
        rejected,
        invalid,
        output_dir.display()
    );
    Ok(())
}

fn write_request(
    args: &Args,
    va: u64,
    section: &str,
    code: &[u8],
    output: &std::path::Path,
    quiet: bool,
) -> Result<(), Box<dyn Error>> {
    let program = trace_guided_program(
        GuestMode::X86_64,
        code,
        TraceGuidedOptions {
            allow_memory: true,
            allow_control: true,
            allow_unconstrained_memory: args.allow_unconstrained_memory,
        },
    )
    .ok_or("window cannot be represented as a self-contained crosscheck request")?;
    let mut rng = StdRng::seed_from_u64(args.seed ^ va);
    let mut case = build_trace_guided_case_variant(&mut rng, &program, args.variant)
        .ok_or("failed to synthesize architectural state for the selected window")?;
    // User-mode native runners cannot provide an IF=0 oracle: POPF cannot
    // clear IF at CPL3, and PUSHF observes the host's enabled interrupt flag.
    let rflags = case.request.rflags | RFLAGS_IF;
    canonicalize_request_rflags(&mut case.request, rflags);
    if let Some(target) = args.return_target {
        seed_return_target(&mut case.request, target);
    }

    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = File::create(output)?;
    case.request.write_to(&mut file)?;
    if !quiet {
        println!(
            "image={} section={} va={:#x} instructions={} bytes={} request={}",
            args.image.display(),
            section,
            va,
            program.instructions().len(),
            format_code(va, code),
            output.display(),
        );
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct HazardWindow {
    va: u64,
    instruction_count: usize,
    code: Vec<u8>,
}

#[derive(Clone, Copy)]
struct LiveWide {
    reg: Register,
    va: u64,
    offset: usize,
    since: usize,
}

fn scan_section(start: u64, data: &[u8]) -> Vec<HazardWindow> {
    let mut live = Vec::<LiveWide>::new();
    let mut windows = Vec::new();
    let mut offset = 0_usize;

    while offset < data.len() {
        let Some(inst_va) = start.checked_add(offset as u64) else {
            break;
        };
        let inst_offset = offset;
        let mut decoder = Decoder::with_ip(64, &data[offset..], inst_va, DecoderOptions::AMD);
        if !decoder.can_decode() {
            break;
        }
        let inst = match catch_unwind(AssertUnwindSafe(|| decoder.decode())) {
            Ok(inst) => inst,
            Err(_) => {
                live.clear();
                offset += 1;
                continue;
            }
        };
        if decoder.last_error() != DecoderError::None {
            live.clear();
            offset += 1;
            continue;
        }

        let end = offset + decoder.position();
        live.retain_mut(|value| {
            value.since += 1;
            if consumes_live_wide(&inst, value.reg) {
                if end > value.offset
                    && end - value.offset <= MAX_CODE_LEN
                    && value.since < MAX_HAZARD_INSTRUCTIONS
                {
                    windows.push(HazardWindow {
                        va: value.va,
                        instruction_count: value.since + 1,
                        code: data[value.offset..end].to_vec(),
                    });
                }
                return false;
            }
            !overwrites_register(&inst, value.reg) && value.since < MAX_HAZARD_INSTRUCTIONS
        });
        offset = end;

        if inst.flow_control() != FlowControl::Next {
            live.clear();
            continue;
        }

        if let Some(reg) = wide_flag_result(&inst) {
            live.retain(|value| value.reg != reg);
            live.push(LiveWide {
                reg,
                va: inst_va,
                offset: inst_offset,
                since: 0,
            });
        }
    }

    windows
}

fn wide_flag_result(inst: &Instruction) -> Option<Register> {
    if inst.op0_kind() != OpKind::Register {
        return None;
    }
    let dest = inst.op0_register();
    if dest.size() != 8 {
        return None;
    }
    matches!(
        inst.mnemonic(),
        Mnemonic::And
            | Mnemonic::Or
            | Mnemonic::Xor
            | Mnemonic::Add
            | Mnemonic::Adc
            | Mnemonic::Sub
            | Mnemonic::Sbb
            | Mnemonic::Inc
            | Mnemonic::Dec
            | Mnemonic::Neg
            | Mnemonic::Shl
            | Mnemonic::Shr
            | Mnemonic::Sar
            | Mnemonic::Rol
            | Mnemonic::Ror
            | Mnemonic::Andn
            | Mnemonic::Bzhi
            | Mnemonic::Blsi
            | Mnemonic::Blsr
            | Mnemonic::Blsmsk
    )
    .then_some(dest)
}

fn consumes_live_wide(inst: &Instruction, reg: Register) -> bool {
    inst.code() == Code::Mov_rm64_r64
        && inst.op0_kind() != OpKind::Register
        && inst.op1_register() == reg
}

fn overwrites_register(inst: &Instruction, reg: Register) -> bool {
    inst.op0_kind() == OpKind::Register && inst.op0_register() == reg && inst.op_count() > 0
}

fn section_is_executable(section: &object::Section<'_, '_>) -> bool {
    if section.kind() == SectionKind::Text {
        return true;
    }
    matches!(
        section.flags(),
        SectionFlags::Coff { characteristics } if characteristics & IMAGE_SCN_MEM_EXECUTE != 0
    )
}

fn extract_window(
    file: &object::File<'_>,
    va: u64,
    instruction_count: usize,
) -> Result<(String, Vec<u8>), Box<dyn Error>> {
    for section in file.sections() {
        if !section_is_executable(&section) {
            continue;
        }
        let start = section.address();
        let data = section.data()?;
        let Some(offset) = va
            .checked_sub(start)
            .and_then(|value| usize::try_from(value).ok())
        else {
            continue;
        };
        if offset >= data.len() {
            continue;
        }
        let code = decode_window(&data[offset..], va, instruction_count)?;
        return Ok((section.name()?.to_owned(), code));
    }
    Err(format!("virtual address {va:#x} is not inside an executable section").into())
}

fn extract_basic_block(
    file: &object::File<'_>,
    va: u64,
    instruction_limit: usize,
) -> Result<(String, Vec<u8>), Box<dyn Error>> {
    for section in file.sections() {
        if !section_is_executable(&section) {
            continue;
        }
        let start = section.address();
        let data = section.data()?;
        let Some(offset) = va
            .checked_sub(start)
            .and_then(|value| usize::try_from(value).ok())
        else {
            continue;
        };
        if offset >= data.len() {
            continue;
        }

        return Ok((
            section.name()?.to_owned(),
            decode_basic_block_bytes(&data[offset..], va, instruction_limit)?,
        ));
    }
    Err(format!("virtual address {va:#x} is not inside an executable section").into())
}

fn decode_basic_block_bytes(
    bytes: &[u8],
    va: u64,
    instruction_limit: usize,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut decoder = Decoder::with_ip(64, bytes, va, DecoderOptions::AMD);
    let mut end = 0_usize;
    for index in 0..instruction_limit {
        if !decoder.can_decode() {
            return Err(format!("image ended after {index} decoded instructions").into());
        }
        let instruction = decoder.decode();
        if decoder.last_error() != DecoderError::None {
            return Err(format!("invalid instruction at {:#x}", instruction.ip()).into());
        }
        if environment_dependent(&instruction) {
            return Err(format!(
                "environment-dependent instruction at {:#x}",
                instruction.ip()
            )
            .into());
        }
        if !x86_lifter::supports_instruction(&instruction) {
            return Err(format!(
                "unsupported cross86 instruction at {:#x}: {:?}",
                instruction.ip(),
                instruction.code()
            )
            .into());
        }
        if decoder.position() > MAX_CODE_LEN {
            break;
        }
        end = decoder.position();
        if instruction.flow_control() != FlowControl::Next {
            break;
        }
    }
    if end == 0 {
        return Err(format!("empty basic block at {va:#x}").into());
    }
    Ok(bytes[..end].to_vec())
}

fn environment_dependent(instruction: &Instruction) -> bool {
    matches!(
        instruction.mnemonic(),
        Mnemonic::Cpuid
            | Mnemonic::Rdpmc
            | Mnemonic::Rdtsc
            | Mnemonic::Rdtscp
            | Mnemonic::Rdpid
            | Mnemonic::Rdrand
            | Mnemonic::Rdseed
            | Mnemonic::Sgdt
            | Mnemonic::Sidt
            | Mnemonic::Sldt
            | Mnemonic::Smsw
            | Mnemonic::Str
            | Mnemonic::Xgetbv
    )
}

fn decode_window(
    bytes: &[u8],
    va: u64,
    instruction_count: usize,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut decoder = Decoder::with_ip(64, bytes, va, DecoderOptions::AMD);
    for index in 0..instruction_count {
        if !decoder.can_decode() {
            return Err(format!("image ended after {index} decoded instructions").into());
        }
        let _ = decoder.decode();
        if decoder.last_error() != DecoderError::None {
            return Err(format!("invalid instruction at {:#x}", decoder.ip()).into());
        }
    }
    Ok(bytes[..decoder.position()].to_vec())
}

fn seed_return_target(request: &mut TestRequest, target: u64) {
    request.gpr[4] = TEST_RSP_X64 - 8;
    request.stack_init[STACK_WINDOW_SIZE - 8..].copy_from_slice(&target.to_le_bytes());
}

fn format_code(va: u64, bytes: &[u8]) -> String {
    let mut decoder = Decoder::with_ip(64, bytes, va, DecoderOptions::AMD);
    let mut formatter = NasmFormatter::new();
    let mut formatted = Vec::new();
    while decoder.can_decode() {
        let instruction = decoder.decode();
        let mut text = String::new();
        formatter.format(&instruction, &mut text);
        formatted.push(text);
    }
    formatted.join(" ; ")
}

fn parse_u64(value: &str) -> Result<u64, String> {
    let value = value.trim();
    let (radix, digits) = value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .map_or((10, value), |digits| (16, digits));
    u64::from_str_radix(digits, radix).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_exact_instruction_window() {
        let bytes = [0x90, 0xC2, 0x10, 0x00, 0xCC];
        assert_eq!(decode_window(&bytes, 0x1000, 2).unwrap(), &bytes[..4]);
    }

    #[test]
    fn seeds_return_target_at_initial_rsp() {
        let mut request = TestRequest::default();
        seed_return_target(&mut request, 0x4E1C);
        assert_eq!(request.gpr[4], TEST_RSP_X64 - 8);
        assert_eq!(
            &request.stack_init[STACK_WINDOW_SIZE - 8..],
            &0x4E1C_u64.to_le_bytes()
        );
    }

    #[test]
    fn scans_and_store_and_adc_store_shapes() {
        let and_store = [0x48, 0x23, 0xc8, 0x48, 0x89, 0x0b];
        let windows = scan_section(0x1000, &and_store);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].instruction_count, 2);
        assert_eq!(windows[0].code, and_store);

        let adc_store = [
            0x48, 0x13, 0xfb, // adc rdi, rbx
            0x4a, 0x89, 0x7c, 0xc4, 0xe0, // mov [r12+r8*8-0x20], rdi
        ];
        let windows = scan_section(0x2000, &adc_store);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].va, 0x2000);
        assert_eq!(windows[0].code, adc_store);

        let and_jmp_store = [
            0x48, 0x23, 0xc8, // and rcx, rax
            0xeb, 0x03, // jmp $+5
            0x48, 0x89, 0x0b, // mov [rbx], rcx
        ];
        assert!(
            scan_section(0x3000, &and_jmp_store).is_empty(),
            "a jump between producer and store is not a live-wide hazard window"
        );
    }

    #[test]
    fn scans_voices38_adc_rdi_to_store() {
        const TAIL: &[u8] = &[
            0x48, 0xd3, 0xfd, 0x4a, 0x8b, 0x6c, 0x54, 0x10, 0xc0, 0xf8, 0x81, 0x48, 0xc1, 0xc1,
            0x55, 0x0f, 0x9a, 0xc0, 0x48, 0x63, 0xdb, 0x48, 0x13, 0xfb, 0x41, 0x86, 0xc2, 0x43,
            0x0f, 0xb6, 0x74, 0xd1, 0xfc, 0x4f, 0x8d, 0x4c, 0x0a, 0x04, 0x45, 0x03, 0xd0, 0x40,
            0x32, 0xf5, 0x66, 0xc1, 0xe1, 0x42, 0x66, 0x44, 0x13, 0xd2, 0xfe, 0xca, 0x40, 0x80,
            0xf6, 0xbb, 0x40, 0x32, 0xf2, 0x49, 0x8d, 0x9c, 0x0a, 0x88, 0x4e, 0xb3, 0x06, 0x42,
            0x0a, 0x94, 0x94, 0x9c, 0xc7, 0xfe, 0xff, 0x99, 0x40, 0xd0, 0xce, 0xf6, 0xd3, 0x40,
            0xfe, 0xce, 0x44, 0x0f, 0xc1, 0x54, 0x14, 0x09, 0x49, 0xc1, 0xe8, 0xe3, 0x0f, 0xb3,
            0xc9, 0x40, 0x32, 0xee, 0x48, 0x8d, 0x74, 0x34, 0x18, 0x80, 0x44, 0xd4, 0x0d, 0x09,
            0xc1, 0xe0, 0xcf, 0x41, 0x0f, 0x95, 0xc0, 0x48, 0x33, 0x04, 0x32, 0x00, 0x7c, 0x14,
            0x0d, 0x49, 0x89, 0x44, 0x93, 0x08, 0x48, 0xc1, 0xc3, 0x06, 0x48, 0xf7, 0x5c, 0x14,
            0x08, 0x48, 0xc7, 0x04, 0x54, 0x2f, 0xd9, 0x92, 0xcd, 0x4e, 0x8d, 0x5c, 0x1a, 0x08,
            0x66, 0x0f, 0xba, 0xf3, 0x35, 0x41, 0x80, 0xd0, 0x04, 0x48, 0x89, 0x54, 0x54, 0x10,
            0x4a, 0x89, 0x7c, 0xc4, 0xe0, 0xc2, 0x10, 0x00,
        ];
        let windows = scan_section(0x3b6e_6420, TAIL);
        assert!(
            windows.iter().any(|window| {
                window
                    .code
                    .windows(3)
                    .any(|inst| inst == [0x48, 0x13, 0xfb])
                    && window
                        .code
                        .windows(5)
                        .any(|inst| inst == [0x4a, 0x89, 0x7c, 0xc4, 0xe0])
            }),
            "voices38 tail must keep adc rdi live until the later qword store"
        );
    }
}
