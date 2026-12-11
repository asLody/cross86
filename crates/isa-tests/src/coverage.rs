use iced_x86::{Decoder, DecoderError, DecoderOptions, Instruction, OpKind, Register};

#[inline]
fn decoder_options_for_bitness(bitness: u32) -> u32 {
    if bitness == 64 {
        DecoderOptions::AMD
    } else {
        DecoderOptions::NONE
    }
}

pub fn collect_coverage_keys(bytes: &[u8], rip: u64, bitness: u32) -> Result<Vec<String>, String> {
    let mut keys = Vec::new();
    let mut decoder = Decoder::with_ip(bitness, bytes, rip, decoder_options_for_bitness(bitness));

    while decoder.can_decode() {
        let mut inst = Instruction::default();
        decoder.decode_out(&mut inst);

        let decode_error = decoder.last_error();
        if decode_error == DecoderError::NoMoreBytes {
            break;
        }
        if !matches!(
            decode_error,
            DecoderError::None | DecoderError::InvalidInstruction
        ) {
            return Err(format!(
                "coverage decode failed at {:#x}: {decode_error:?}",
                inst.ip()
            ));
        }

        let code = format!("{:?}", inst.code()).to_ascii_lowercase();
        let mem_access = classify_memory_access(&inst);
        let key = match mem_access {
            MemoryAccess::RegOnly => format!("{code}.reg"),
            MemoryAccess::Load | MemoryAccess::Store | MemoryAccess::ReadWrite => {
                let access = match mem_access {
                    MemoryAccess::Load => "load",
                    MemoryAccess::Store => "store",
                    MemoryAccess::ReadWrite => "rmw",
                    MemoryAccess::RegOnly => "reg",
                };
                let addr_form = classify_address_form(&decoder, &inst);
                let segment = classify_segment(&inst);
                format!("{code}.{access}.{addr_form}.{segment}")
            }
        };

        keys.push(key);
    }

    Ok(keys)
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum MemoryAccess {
    RegOnly,
    Load,
    Store,
    ReadWrite,
}

fn classify_memory_access(inst: &Instruction) -> MemoryAccess {
    let op_count = inst.op_count();
    let mut mem_positions = [u32::MAX; 2];
    let mut mem_count = 0usize;
    let mut index = 0u32;
    while index < op_count {
        if is_memory_kind(inst.op_kind(index)) {
            if mem_count < mem_positions.len() {
                mem_positions[mem_count] = index;
            }
            mem_count += 1;
        }
        index += 1;
    }

    if mem_count == 0 {
        return MemoryAccess::RegOnly;
    }

    if mem_count > 1 {
        return MemoryAccess::ReadWrite;
    }

    if mem_positions[0] == 0 {
        MemoryAccess::Store
    } else if mem_positions[0] == 1 {
        MemoryAccess::Load
    } else {
        MemoryAccess::ReadWrite
    }
}

fn is_memory_kind(kind: OpKind) -> bool {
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

fn classify_address_form(decoder: &Decoder<'_>, inst: &Instruction) -> &'static str {
    if inst.is_ip_rel_memory_operand() {
        return "rip_rel";
    }

    let base = inst.memory_base();
    let index = inst.memory_index();
    let has_base = base != Register::None && base != Register::RIP && base != Register::EIP;
    let has_index = index != Register::None;
    let disp_size = decoder.get_constant_offsets(inst).displacement_size();
    let has_disp = disp_size != 0;

    if has_index {
        if has_disp { "sib_disp" } else { "sib" }
    } else if has_base {
        if has_disp { "base_disp" } else { "base" }
    } else if has_disp {
        "disp"
    } else {
        "mem"
    }
}

fn classify_segment(inst: &Instruction) -> &'static str {
    match inst.segment_prefix() {
        Register::FS => "fs",
        Register::GS => "gs",
        _ => "none",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_key_for_mov_store_has_expected_shape() {
        let keys = match collect_coverage_keys(&[0x48, 0x89, 0x07], 0x1000, 64) {
            Ok(value) => value,
            Err(err) => panic!("coverage parse failed: {err}"),
        };
        assert_eq!(keys.len(), 1);
        assert!(keys[0].starts_with("mov_rm64_r64."));
    }
}
