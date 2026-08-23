use std::fmt::Write as _;

use backend_aarch64::introspection::is_supported_code;
use crosscheck::{features::X86Features, filter, generate};
use iced_x86::{
    BlockEncoder, BlockEncoderOptions, Code, Decoder, DecoderOptions, Formatter as _, Instruction,
    InstructionBlock, NasmFormatter,
};

#[derive(Clone, Debug)]
struct SupportedSample {
    code: Code,
    instructions: Vec<Instruction>,
    encoded: Vec<u8>,
}

pub fn render_all_supported_mode64_case() -> Result<String, String> {
    let samples = collect_supported_mode64_samples()?;
    let mut out = String::new();
    out.push_str("bits = 64\n");
    out.push_str("features = AVX WFXT BMI1 BMI2\n\n");

    for sample in samples {
        out.push_str("--------\n");
        let _ = writeln!(out, "; {:?}", sample.code);
        for inst in &sample.instructions {
            let _ = writeln!(out, "; {}", format_instruction(inst));
        }
        let _ = writeln!(out, "{}", format_db(&sample.encoded));
    }

    Ok(out)
}

pub fn supported_mode64_codes() -> Result<Vec<Code>, String> {
    Ok(collect_supported_mode64_samples()?
        .into_iter()
        .map(|sample| sample.code)
        .collect())
}

fn collect_supported_mode64_samples() -> Result<Vec<SupportedSample>, String> {
    let mut samples = Vec::new();
    for code in Code::values().filter(|&code| is_supported_mode64(code)) {
        let instructions =
            generate::sample_instructions_for_inspect(code, X86Features::all_known())
                .ok_or_else(|| format!("missing inspect sample for supported code {code:?}"))?;
        let encoded =
            encode_instructions(&instructions).map_err(|err| format!("{code:?}: {err}"))?;
        if !roundtrips_under_default_mode64(code, &encoded) {
            continue;
        }
        samples.push(SupportedSample {
            code,
            instructions,
            encoded,
        });
    }
    Ok(samples)
}

fn is_supported_mode64(code: Code) -> bool {
    is_supported_code(code)
        && code.op_code().mode64()
        && !filter::is_architecturally_invalid_encoding(code)
        && !filter::is_architecturally_invalid_in_long_mode(code)
        && !is_pseudo(code)
}

fn is_pseudo(code: Code) -> bool {
    matches!(
        code,
        Code::DeclareByte
            | Code::DeclareWord
            | Code::DeclareDword
            | Code::DeclareQword
            | Code::INVALID
    )
}

fn encode_instructions(instructions: &[Instruction]) -> Result<Vec<u8>, String> {
    let block = InstructionBlock::new(instructions, generate::INSPECT_RIP);
    BlockEncoder::encode(64, block, BlockEncoderOptions::DONT_FIX_BRANCHES)
        .map(|result| result.code_buffer)
        .map_err(|err| format!("iced encode failed: {err:?}"))
}

fn roundtrips_under_default_mode64(expected: Code, encoded: &[u8]) -> bool {
    let mut decoder = Decoder::with_ip(64, encoded, generate::INSPECT_RIP, DecoderOptions::AMD);
    let inst = decoder.decode();
    !inst.is_invalid() && decoder.position() == encoded.len() && inst.code() == expected
}

fn format_instruction(inst: &Instruction) -> String {
    let mut formatter = NasmFormatter::new();
    let mut out = String::new();
    formatter.format(inst, &mut out);
    out
}

fn format_db(bytes: &[u8]) -> String {
    let payload = bytes
        .iter()
        .map(|byte| format!("0x{byte:02x}"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("db {payload}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode64_supported_case_covers_every_roundtrip_reachable_code() {
        let samples = collect_supported_mode64_samples().expect("collect supported samples");
        assert!(!samples.is_empty());
        for sample in &samples {
            assert!(
                !sample.instructions.is_empty(),
                "empty sample for {:?}",
                sample.code
            );
            assert_eq!(
                sample.instructions[0].code(),
                sample.code,
                "sample code mismatch for {:?}",
                sample.code
            );
            assert!(
                roundtrips_under_default_mode64(sample.code, &sample.encoded),
                "roundtrip decode mismatch for {:?}",
                sample.code
            );
        }
    }

    #[test]
    fn rendered_case_has_expected_snippet_count() {
        let rendered = render_all_supported_mode64_case().expect("render supported case");
        let count = rendered
            .lines()
            .filter(|line| line.trim() == "--------")
            .count();
        assert_eq!(
            count,
            supported_mode64_codes()
                .expect("collect supported mode64 codes")
                .len()
        );
    }

    #[test]
    fn excludes_amd_only_ud0_no_operand_form() {
        assert!(
            !supported_mode64_codes()
                .expect("collect supported mode64 codes")
                .contains(&Code::Ud0)
        );
    }
}
