//! Extracts a real x86-64 binary window into a crosscheck oracle request.

use std::error::Error;
use std::fs::{self, File};
use std::path::PathBuf;

use clap::Parser;
use crosscheck::generate::{
    TEST_RSP_X64, TraceGuidedOptions, build_trace_guided_case_variant, trace_guided_program,
};
use crosscheck::state::{STACK_WINDOW_SIZE, TestRequest};
use iced_x86::{Decoder, DecoderError, DecoderOptions, Formatter as _, NasmFormatter};
use object::{Architecture, Object, ObjectSection, SectionKind};
use rand::SeedableRng;
use rand::rngs::StdRng;
use runtime::frontend::GuestMode;

#[derive(Debug, Parser)]
#[command(
    name = "binary-oracle-request",
    about = "Extract a self-contained x86-64 binary window into a crosscheck replay request"
)]
struct Args {
    /// PE/ELF/Mach-O image containing the source instructions.
    image: PathBuf,

    /// Virtual address of the first instruction, including the image base.
    #[arg(long, value_parser = parse_u64)]
    va: u64,

    /// Number of instructions to copy from the source image.
    #[arg(long, default_value_t = 1)]
    instructions: usize,

    /// Synthetic architectural-state variant used by the trace-guided generator.
    #[arg(long, default_value_t = 0)]
    variant: usize,

    /// Stable seed used to synthesize the initial state.
    #[arg(long, default_value_t = 0x6372_6f73_7338_366f)]
    seed: u64,

    /// Replace the top stack word with this target and start immediately below stack top.
    #[arg(long, value_parser = parse_u64)]
    return_target: Option<u64>,

    /// Output crosscheck request file.
    #[arg(long)]
    output: PathBuf,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if args.instructions == 0 {
        return Err("--instructions must be non-zero".into());
    }

    let image = fs::read(&args.image)?;
    let file = object::File::parse(image.as_slice())?;
    if file.architecture() != Architecture::X86_64 {
        return Err(format!("unsupported image architecture: {:?}", file.architecture()).into());
    }
    let (section, code) = extract_window(&file, args.va, args.instructions)?;
    let program = trace_guided_program(
        GuestMode::X86_64,
        &code,
        TraceGuidedOptions {
            allow_memory: true,
            allow_control: true,
        },
    )
    .ok_or("window cannot be represented as a self-contained crosscheck request")?;
    let mut rng = StdRng::seed_from_u64(args.seed ^ args.va);
    let mut case = build_trace_guided_case_variant(&mut rng, &program, args.variant)
        .ok_or("failed to synthesize architectural state for the selected window")?;
    if let Some(target) = args.return_target {
        seed_return_target(&mut case.request, target);
    }

    let mut output = File::create(&args.output)?;
    case.request.write_to(&mut output)?;
    println!(
        "image={} section={} va={:#x} instructions={} bytes={} request={}",
        args.image.display(),
        section,
        args.va,
        args.instructions,
        format_code(args.va, &code),
        args.output.display(),
    );
    Ok(())
}

fn extract_window(
    file: &object::File<'_>,
    va: u64,
    instruction_count: usize,
) -> Result<(String, Vec<u8>), Box<dyn Error>> {
    for section in file.sections() {
        if section.kind() != SectionKind::Text {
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
}
