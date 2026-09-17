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
fn fits_signed(value: i128, bits: u8) -> bool {
    if bits == 0 {
        return value == 0;
    }
    let min = -(1i128 << (bits - 1));
    let max = (1i128 << (bits - 1)) - 1;
    value >= min && value <= max
}

#[inline]
fn encode_signed(
    value: i128,
    bits: u8,
    kind: BranchRelocKind,
    from: usize,
    to: usize,
) -> Result<u32, AssembleError> {
    if !fits_signed(value, bits) {
        return Err(AssembleError::RelocationOutOfRange {
            kind,
            from,
            to,
            // Keep the public diagnostic type without wrapping large displacements.
            value: value.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
            bits,
        });
    }
    Ok((value as u32) & field_mask(bits))
}

#[inline]
fn patch_signed(
    word: u32,
    value: i128,
    bits: u8,
    lsb: u8,
    kind: BranchRelocKind,
    from: usize,
    to: usize,
) -> Result<u32, AssembleError> {
    let enc = encode_signed(value, bits, kind, from, to)?;
    let m = field_mask(bits);
    Ok((word & !(m << lsb)) | (enc << lsb))
}

pub fn patch_relocation(
    writer: &mut CodeWriter<'_>,
    from: usize,
    to: usize,
    kind: BranchRelocKind,
) -> Result<(), AssembleError> {
    let old = writer.read_u32_at(from)?;
    let fw = from as i128;
    let tw = to as i128;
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
            let enc = encode_signed(value, 21, kind, from, to)?;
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
    fn signed_fields_accept_only_their_exact_range() {
        for (kind, bits) in [
            (BranchRelocKind::B26, 26),
            (BranchRelocKind::BCond19, 19),
            (BranchRelocKind::Cbz19, 19),
            (BranchRelocKind::Imm19, 19),
            (BranchRelocKind::Tbz14, 14),
            (BranchRelocKind::Adr21, 21),
            (BranchRelocKind::Adrp21, 21),
        ] {
            let limit = 1_i128 << (bits - 1);
            for (value, expected) in [
                (-limit, 1_u32 << (bits - 1)),
                (-1, field_mask(bits)),
                (0, 0),
                (limit - 1, (1_u32 << (bits - 1)) - 1),
            ] {
                assert_eq!(encode_signed(value, bits, kind, 3, 7), Ok(expected));
            }
            for value in [-limit - 1, limit, -(1_i128 << 66), 1_i128 << 66] {
                assert_eq!(
                    encode_signed(value, bits, kind, 3, 7),
                    Err(AssembleError::RelocationOutOfRange {
                        kind,
                        from: 3,
                        to: 7,
                        value: i64::try_from(value).unwrap_or(if value < 0 {
                            i64::MIN
                        } else {
                            i64::MAX
                        }),
                        bits,
                    })
                );
            }
        }
    }

    #[test]
    fn oversized_targets_are_rejected_without_writes() {
        for kind in [
            BranchRelocKind::B26,
            BranchRelocKind::BCond19,
            BranchRelocKind::Cbz19,
            BranchRelocKind::Imm19,
            BranchRelocKind::Tbz14,
            BranchRelocKind::Adr21,
            BranchRelocKind::Adrp21,
        ] {
            for to in [usize::MAX, usize::MAX / 2 + 1, usize::MAX / 4 + 1] {
                let mut words = [0; 2];
                let mut writer = CodeWriter::new(&mut words);
                writer.emit_word(0x1234_5678).unwrap();
                writer.emit_word(0x8765_4321).unwrap();
                for from in [0, 1] {
                    assert!(
                        matches!(
                            patch_relocation(&mut writer, from, to, kind),
                            Err(AssembleError::RelocationOutOfRange { .. })
                        ),
                        "{kind:?}: {from} -> {to}"
                    );
                    assert_eq!(writer.read_u32_at(0).unwrap(), 0x1234_5678);
                    assert_eq!(writer.read_u32_at(1).unwrap(), 0x8765_4321);
                    assert_eq!(writer.pos(), 2);
                }
            }
        }
    }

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
