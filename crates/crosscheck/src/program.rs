use iced_x86::{Decoder, DecoderError, DecoderOptions, Instruction};

use crate::state::TestRequest;

fn decoder_config(request: &TestRequest) -> (u32, u32) {
    match request.guest_mode {
        runtime::frontend::GuestMode::X86_64 => (64, DecoderOptions::AMD),
        runtime::frontend::GuestMode::X86 => (32, DecoderOptions::NONE),
    }
}

pub fn decode_request_program(request: &TestRequest) -> Vec<Instruction> {
    let (bits, options) = decoder_config(request);
    let mut decoder = Decoder::with_ip(
        bits,
        &request.code_bytes[..request.code_len as usize],
        0,
        options,
    );
    let mut out = Vec::new();
    while decoder.can_decode() {
        let mut inst = Instruction::default();
        decoder.decode_out(&mut inst);
        if decoder.last_error() != DecoderError::None {
            break;
        }
        out.push(inst);
    }
    out
}

pub fn instruction_at_offset(request: &TestRequest, offset: u64) -> Option<Instruction> {
    let mut cur = 0u64;
    let (bits, options) = decoder_config(request);
    let mut decoder = Decoder::with_ip(
        bits,
        &request.code_bytes[..request.code_len as usize],
        0,
        options,
    );
    while decoder.can_decode() {
        let mut inst = Instruction::default();
        decoder.decode_out(&mut inst);
        if decoder.last_error() != DecoderError::None {
            break;
        }
        let here = cur;
        cur += inst.len() as u64;
        if here == offset {
            return Some(inst);
        }
        if here > offset {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::TestRequest;
    use iced_x86::Code;
    use runtime::frontend::GuestMode;

    #[test]
    fn instruction_lookup_uses_encoded_offsets() {
        let bytes = [
            0x49, 0x81, 0xc8, 0xff, 0xff, 0xff, 0xff, 0x48, 0xbe, 0x40, 0x01, 0x20, 0x10, 0x00,
            0x50, 0x00, 0x00, 0xc1, 0x26, 0x00,
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.code_len = bytes.len() as u16;
        request.code_bytes[..bytes.len()].copy_from_slice(&bytes);

        let insts = decode_request_program(&request);
        assert_eq!(insts.len(), 3);
        assert_eq!(insts[0].code(), Code::Or_rm64_imm32);
        assert_eq!(insts[1].code(), Code::Mov_r64_imm64);
        assert_eq!(insts[2].code(), Code::Shl_rm32_imm8);

        let inst = instruction_at_offset(&request, 17).expect("inst at offset 17");
        assert_eq!(inst.code(), Code::Shl_rm32_imm8);
    }
}
