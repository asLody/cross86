use crate::writer::{AssembleError, CodeWriter};

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum BranchRelocKind {
    B26,
    BCond19,
    Cbz19,
    Imm19,
    Tbz14,
    Adr21,
    Adrp21,
}

#[inline]
fn field_mask(width: u8) -> u32 {
    if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    }
}

#[inline]
fn fits_signed(value: i64, bits: u8) -> bool {
    if bits == 0 {
        return value == 0;
    }
    let min = -(1i64 << (bits - 1));
    let max = (1i64 << (bits - 1)) - 1;
    value >= min && value <= max
}

#[inline]
fn patch_signed(
    word: u32,
    value: i64,
    bits: u8,
    lsb: u8,
    kind: BranchRelocKind,
    from: usize,
    to: usize,
) -> Result<u32, AssembleError> {
    if !fits_signed(value, bits) {
        return Err(AssembleError::RelocationOutOfRange {
            kind,
            from,
            to,
            value,
            bits,
        });
    }
    let m = field_mask(bits);
    let enc = (value as i32 as u32) & m;
    Ok((word & !(m << lsb)) | (enc << lsb))
}

pub fn patch_relocation(
    writer: &mut CodeWriter<'_>,
    from: usize,
    to: usize,
    kind: BranchRelocKind,
) -> Result<(), AssembleError> {
    let old = writer.read_u32_at(from)?;
    let fw = from as i64;
    let tw = to as i64;
    let patched = match kind {
        BranchRelocKind::B26 => patch_signed(old, tw - fw, 26, 0, kind, from, to)?,
        BranchRelocKind::BCond19 | BranchRelocKind::Cbz19 | BranchRelocKind::Imm19 => {
            patch_signed(old, tw - fw, 19, 5, kind, from, to)?
        }
        BranchRelocKind::Tbz14 => patch_signed(old, tw - fw, 14, 5, kind, from, to)?,
        BranchRelocKind::Adr21 | BranchRelocKind::Adrp21 => {
            let value = if kind == BranchRelocKind::Adr21 {
                (tw - fw) << 2
            } else {
                let fp = (fw << 2) >> 12;
                let tp = (tw << 2) >> 12;
                tp - fp
            };
            if !fits_signed(value, 21) {
                return Err(AssembleError::RelocationOutOfRange {
                    kind,
                    from,
                    to,
                    value,
                    bits: 21,
                });
            }
            let enc = (value as i32 as u32) & field_mask(21);
            let immlo = enc & 0b11;
            let immhi = (enc >> 2) & field_mask(19);
            (old & !((0b11 << 29) | (field_mask(19) << 5))) | (immlo << 29) | (immhi << 5)
        }
    };
    writer.write_u32_at(from, patched)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn address_relocations_preserve_opcode_and_register() {
        for (kind, opcode, to, expected) in [
            (BranchRelocKind::Adr21, 0x1000_0017, 0x3_ffff, 0x107f_fff7),
            (
                BranchRelocKind::Adrp21,
                0x9000_0017,
                0x3fff_fc00,
                0xf07f_fff7,
            ),
            (BranchRelocKind::Adrp21, 0x9000_0017, 0x400, 0xb000_0017),
        ] {
            let mut words = [0];
            let mut writer = CodeWriter::new(&mut words);
            writer
                .emit_word(opcode | (0b11 << 29) | (field_mask(19) << 5))
                .unwrap();
            patch_relocation(&mut writer, 0, to, kind).unwrap();
            assert_eq!(writer.read_u32_at(0).unwrap(), expected);
            patch_relocation(&mut writer, 0, 0, kind).unwrap();
            assert_eq!(writer.read_u32_at(0).unwrap(), opcode);
        }
    }

    #[test]
    fn address_relocations_encode_backward_offsets() {
        for (kind, opcode, from, expected) in [
            (BranchRelocKind::Adr21, 0x1000_0017, 0x4_0000, 0x1080_0017),
            (BranchRelocKind::Adrp21, 0x9000_0017, 0x400, 0xf0ff_fff7),
        ] {
            let mut words = alloc::vec![0; from + 1];
            let mut writer = CodeWriter::new(&mut words);
            for _ in 0..from {
                writer.emit_word(0).unwrap();
            }
            writer.emit_word(opcode).unwrap();
            patch_relocation(&mut writer, from, 0, kind).unwrap();
            assert_eq!(writer.read_u32_at(from).unwrap(), expected);
        }
    }

    #[test]
    fn address_relocation_overflow_leaves_instruction_unchanged() {
        for (kind, to, value) in [
            (BranchRelocKind::Adr21, 0x4_0000, 0x10_0000),
            (BranchRelocKind::Adrp21, 0x4000_0000, 0x10_0000),
        ] {
            let mut words = [0];
            let mut writer = CodeWriter::new(&mut words);
            writer.emit_word(0x1234_5678).unwrap();
            assert_eq!(
                patch_relocation(&mut writer, 0, to, kind),
                Err(AssembleError::RelocationOutOfRange {
                    kind,
                    from: 0,
                    to,
                    value,
                    bits: 21
                })
            );
            assert_eq!(writer.read_u32_at(0).unwrap(), 0x1234_5678);
            assert_eq!(writer.pos(), 1);
        }
    }
}
