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
        BranchRelocKind::Adr21 => {
            let value = (tw - fw) << 2;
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
        BranchRelocKind::Adrp21 => {
            let fp = (fw << 2) >> 12;
            let tp = (tw << 2) >> 12;
            let value = tp - fp;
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
