//! Builds a full-state oracle request for the Black Myth: Wukong voices38 tail.
//!
//! The bytes are copied from voices38.dll (SHA-256
//! 645ba020cb688edf810866ef98f92d239270951b0434521d6ee141d31af4e13b),
//! VA 0x3b6e6420..0x3b6e64d0.  The source tail writes RDI to the return slot
//! immediately before `ret 0x10`.  Keeping the preceding `adc rdi, rbx` is
//! essential: it exercises a fixed-state write followed by PF/AF state writes.

use std::fs::{self, File};
use std::path::PathBuf;

use crosscheck::generate::TEST_RSP_X64;
use crosscheck::state::{MAX_CODE_LEN, STACK_WINDOW_SIZE, TestRequest};
use iced_x86::{Decoder, DecoderError, DecoderOptions, Instruction};
use runtime::frontend::GuestMode;

const SOURCE_VA: u64 = 0x3b6e_6420;
const CROSSCHECK_CODE_BASE_X64: u64 = 0x5000_2000_0000;

const VOICES38_TAIL: &[u8] = &[
    0x48, 0xd3, 0xfd, 0x4a, 0x8b, 0x6c, 0x54, 0x10, 0xc0, 0xf8, 0x81, 0x48, 0xc1, 0xc1, 0x55, 0x0f,
    0x9a, 0xc0, 0x48, 0x63, 0xdb, 0x48, 0x13, 0xfb, 0x41, 0x86, 0xc2, 0x43, 0x0f, 0xb6, 0x74, 0xd1,
    0xfc, 0x4f, 0x8d, 0x4c, 0x0a, 0x04, 0x45, 0x03, 0xd0, 0x40, 0x32, 0xf5, 0x66, 0xc1, 0xe1, 0x42,
    0x66, 0x44, 0x13, 0xd2, 0xfe, 0xca, 0x40, 0x80, 0xf6, 0xbb, 0x40, 0x32, 0xf2, 0x49, 0x8d, 0x9c,
    0x0a, 0x88, 0x4e, 0xb3, 0x06, 0x42, 0x0a, 0x94, 0x94, 0x9c, 0xc7, 0xfe, 0xff, 0x99, 0x40, 0xd0,
    0xce, 0xf6, 0xd3, 0x40, 0xfe, 0xce, 0x44, 0x0f, 0xc1, 0x54, 0x14, 0x09, 0x49, 0xc1, 0xe8, 0xe3,
    0x0f, 0xb3, 0xc9, 0x40, 0x32, 0xee, 0x48, 0x8d, 0x74, 0x34, 0x18, 0x80, 0x44, 0xd4, 0x0d, 0x09,
    0xc1, 0xe0, 0xcf, 0x41, 0x0f, 0x95, 0xc0, 0x48, 0x33, 0x04, 0x32, 0x00, 0x7c, 0x14, 0x0d, 0x49,
    0x89, 0x44, 0x93, 0x08, 0x48, 0xc1, 0xc3, 0x06, 0x48, 0xf7, 0x5c, 0x14, 0x08, 0x48, 0xc7, 0x04,
    0x54, 0x2f, 0xd9, 0x92, 0xcd, 0x4e, 0x8d, 0x5c, 0x1a, 0x08, 0x66, 0x0f, 0xba, 0xf3, 0x35, 0x41,
    0x80, 0xd0, 0x04, 0x48, 0x89, 0x54, 0x54, 0x10, 0x4a, 0x89, 0x7c, 0xc4, 0xe0, 0xc2, 0x10, 0x00,
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/voices38-tail.request"));
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }

    let request = build_request();
    let mut file = File::create(&output)?;
    request.write_to(&mut file)?;
    println!(
        "source_va={SOURCE_VA:#x} code_len={} output={}",
        request.code_len,
        output.display()
    );
    Ok(())
}

fn build_request() -> TestRequest {
    assert!(VOICES38_TAIL.len() <= MAX_CODE_LEN);
    let mut request = TestRequest {
        guest_mode: GuestMode::X86_64,
        rflags: 0x202,
        mxcsr: 0x1f80,
        ..TestRequest::default()
    };
    request.code_len = VOICES38_TAIL.len() as u16;
    request.code_bytes[..VOICES38_TAIL.len()].copy_from_slice(VOICES38_TAIL);
    mark_instruction_starts(&mut request);

    // This is the live-in state at 0x3b6e6420 used by the extracted repro.
    // R10's later 0x4e18 value makes the source's negative displacement land
    // at RSP-4, within the initialized stack image.
    request.gpr[4] = TEST_RSP_X64 - 0x200; // RSP
    request.gpr[7] = CROSSCHECK_CODE_BASE_X64 + VOICES38_TAIL.len() as u64; // RDI
    request.gpr[8] = 0x4e18; // R8
    request.gpr[9] = request.gpr[4] - 4; // R9
    request.gpr[11] = request.gpr[4] + 0x80; // R11

    write_stack_u64(&mut request, 0x00, 0x4e00);
    write_stack_u64(&mut request, 0x08, 1);
    write_stack_u64(&mut request, 0x10, 0);
    write_stack_u64(&mut request, 0x5c, 0);
    request
}

fn mark_instruction_starts(request: &mut TestRequest) {
    let code = &request.code_bytes[..request.code_len as usize];
    let mut decoder = Decoder::with_ip(64, code, SOURCE_VA, DecoderOptions::AMD);
    while decoder.can_decode() {
        let offset = decoder.position();
        let mut instruction = Instruction::default();
        decoder.decode_out(&mut instruction);
        assert_eq!(decoder.last_error(), DecoderError::None);
        request.instruction_starts[offset] = 1;
    }
}

fn write_stack_u64(request: &mut TestRequest, relative_to_rsp: i64, value: u64) {
    let stack_base = TEST_RSP_X64 - STACK_WINDOW_SIZE as u64;
    let address = request.gpr[4].wrapping_add_signed(relative_to_rsp);
    let offset = usize::try_from(address - stack_base).expect("stack address before window");
    request.stack_init[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_window_ends_in_ret_imm16() {
        let request = build_request();
        let code_len = request.code_len as usize;
        assert_eq!(
            &request.code_bytes[code_len - 3..code_len],
            &[0xc2, 0x10, 0x00]
        );
        assert_eq!(
            request
                .instruction_starts
                .iter()
                .filter(|&&start| start != 0)
                .count(),
            43
        );
    }
}
