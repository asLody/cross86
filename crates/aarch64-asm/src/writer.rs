use core::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum AssembleError {
    BufferOverflow {
        needed: usize,
        remaining: usize,
    },
    PositionOutOfBounds {
        position: usize,
        len: usize,
    },
    WriteOutOfBounds {
        at: usize,
        len: usize,
    },
    ReadOutOfBounds {
        at: usize,
        len: usize,
    },
    RelocationOutOfRange {
        kind: crate::BranchRelocKind,
        from: usize,
        to: usize,
        value: i64,
        bits: u8,
    },
    MovPseudoImmediateOutOfRange {
        value: i64,
    },
    InvalidImmediate {
        mnemonic: &'static str,
        value: u64,
    },
    InvalidLoadStoreRegisterOffsetShift {
        mnemonic: &'static str,
        shift: u32,
        expected: u32,
    },
    InvalidVectorRegister {
        mnemonic: &'static str,
        register: u32,
    },
    InvalidVectorRegisterList {
        mnemonic: &'static str,
        index: u8,
        register: u32,
        expected: u32,
    },
}

impl fmt::Display for AssembleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferOverflow { needed, remaining } => write!(
                f,
                "buffer overflow (needed={needed}, remaining={remaining})"
            ),
            Self::PositionOutOfBounds { position, len } => {
                write!(f, "position {position} outside emitted range (len={len})")
            }
            Self::WriteOutOfBounds { at, len } => {
                write!(f, "write index {at} outside emitted range (len={len})")
            }
            Self::ReadOutOfBounds { at, len } => {
                write!(f, "read index {at} outside emitted range (len={len})")
            }
            Self::RelocationOutOfRange {
                kind,
                from,
                to,
                value,
                bits,
            } => write!(
                f,
                "relocation {kind:?} out of range (from={from}, to={to}, value={value}, bits={bits})"
            ),
            Self::MovPseudoImmediateOutOfRange { value } => {
                write!(f, "MOV pseudo immediate out of range (value={value})")
            }
            Self::InvalidImmediate { mnemonic, value } => {
                write!(f, "{mnemonic} immediate 0x{value:x} is not encodable")
            }
            Self::InvalidLoadStoreRegisterOffsetShift {
                mnemonic,
                shift,
                expected,
            } => write!(
                f,
                "{mnemonic} register-offset shift #{shift} is invalid; expected #0 or #{expected}"
            ),
            Self::InvalidVectorRegister { mnemonic, register } => {
                write!(
                    f,
                    "{mnemonic} vector register V{register} is outside V0..V31"
                )
            }
            Self::InvalidVectorRegisterList {
                mnemonic,
                index,
                register,
                expected,
            } => write!(
                f,
                "{mnemonic} vector register list entry {index} is V{register}; expected V{expected}"
            ),
        }
    }
}

pub struct CodeWriter<'a> {
    buf: &'a mut [u32],
    pos: usize,
}

impl<'a> CodeWriter<'a> {
    #[must_use]
    pub fn new(buf: &'a mut [u32]) -> Self {
        Self { buf, pos: 0 }
    }

    #[must_use]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    pub fn set_position(&mut self, position: usize) -> Result<(), AssembleError> {
        if position > self.pos {
            return Err(AssembleError::PositionOutOfBounds {
                position,
                len: self.pos,
            });
        }
        self.pos = position;
        Ok(())
    }

    /// Appends one encoded instruction.
    ///
    /// JIT callers size the temporary buffer before emission. Optimized builds
    /// therefore write the cursor directly; debug builds retain the boundary
    /// check so an invalid capacity estimate fails at the emitting operation.
    #[inline(always)]
    #[allow(unsafe_code)]
    pub fn emit_word(&mut self, word: u32) -> Result<(), AssembleError> {
        if cfg!(debug_assertions) && self.remaining() == 0 {
            return Err(AssembleError::BufferOverflow {
                needed: 1,
                remaining: 0,
            });
        }

        // SAFETY: optimized JIT callers reserve their complete output range
        // before constructing the writer. The debug check above audits that
        // contract during development without adding a branch to every host
        // instruction emitted in production.
        unsafe {
            *self.buf.get_unchecked_mut(self.pos) = word;
        }
        self.pos += 1;
        Ok(())
    }

    pub fn read_u32_at(&self, at: usize) -> Result<u32, AssembleError> {
        if at >= self.pos {
            return Err(AssembleError::ReadOutOfBounds { at, len: self.pos });
        }
        Ok(self.buf[at])
    }

    pub fn write_u32_at(&mut self, at: usize, word: u32) -> Result<(), AssembleError> {
        if at >= self.pos {
            return Err(AssembleError::WriteOutOfBounds { at, len: self.pos });
        }
        self.buf[at] = word;
        Ok(())
    }

    pub fn emit_mov_imm(
        &mut self,
        rd: u8,
        sf64: bool,
        immediate: i64,
    ) -> Result<(), AssembleError> {
        write_mov_imm(self, rd, sf64, immediate)
    }

    pub fn emit_mov_imm_one(
        &mut self,
        rd: u8,
        sf64: bool,
        immediate: i64,
    ) -> Result<(), AssembleError> {
        let mut words = [0_u32; 4];
        let mut staging = CodeWriter::new(&mut words);
        if staging.emit_mov_imm(rd, sf64, immediate).is_err() || staging.pos() != 1 {
            return Err(AssembleError::InvalidImmediate {
                mnemonic: "mov",
                value: immediate as u64,
            });
        }
        let word = staging.read_u32_at(0)?;
        self.emit_word(word)
    }
}

fn write_mov_imm(
    writer: &mut CodeWriter<'_>,
    rd: u8,
    sf64: bool,
    immediate: i64,
) -> Result<(), AssembleError> {
    let (value, chunk_count) = if sf64 {
        (immediate as u64, 4)
    } else {
        if immediate > i64::from(u32::MAX) || immediate < i64::from(i32::MIN) {
            return Err(AssembleError::MovPseudoImmediateOutOfRange { value: immediate });
        }
        (immediate as i32 as u32 as u64, 2)
    };
    let sf = if sf64 { 1u32 } else { 0u32 };

    let mut chunks = [0u16; 4];
    for (i, c) in chunks.iter_mut().enumerate().take(chunk_count) {
        *c = ((value >> (i * 16)) & 0xffff) as u16;
    }

    let mut nz = [0usize; 4];
    let mut nz_count = 0usize;
    let mut no = [0usize; 4];
    let mut no_count = 0usize;
    for (i, &c) in chunks.iter().enumerate().take(chunk_count) {
        if c != 0 {
            nz[nz_count] = i;
            nz_count += 1;
        }
        if c != 0xffff {
            no[no_count] = i;
            no_count += 1;
        }
    }

    let cnt_z = if nz_count == 0 { 1 } else { nz_count };
    let cnt_n = if no_count == 0 { 1 } else { no_count };
    let wide_count = cnt_z.min(cnt_n);

    let bits = if sf64 { 64 } else { 32 };
    if wide_count > 1
        && let Some((n, immr, imms)) = crate::imm::encode_logical_imm(value, bits)
    {
        writer.emit_word(crate::enc::orr_imm(sf, rd as u32, 31, n, immr, imms))?;
        return Ok(());
    }

    let use_movn = cnt_n < cnt_z;

    let (base_idx, base_imm, base_is_movn) = if use_movn {
        let idx = if no_count == 0 { 0 } else { no[0] };
        (idx, !chunks[idx], true)
    } else {
        let idx = if nz_count == 0 { 0 } else { nz[0] };
        (idx, chunks[idx], false)
    };

    let rd = rd as u32;
    let hw = base_idx as u32;
    let base = if base_is_movn {
        crate::enc::movn(sf, rd, base_imm as u32, hw)
    } else {
        crate::enc::movz(sf, rd, base_imm as u32, hw)
    };
    writer.emit_word(base)?;

    for (i, &c) in chunks.iter().enumerate().take(chunk_count) {
        if i == base_idx {
            continue;
        }
        let target = if use_movn { !c } else { c };
        if target == 0 {
            continue;
        }
        let movk = crate::enc::movk(sf, rd, c as u32, i as u32);
        writer.emit_word(movk)?;
    }

    Ok(())
}

/// Returns the number of instructions emitted by [`CodeWriter::emit_mov_imm`].
///
/// Instruction selection can use this to compare a move-wide sequence with an
/// equivalent source without duplicating the immediate encoder's cost model.
pub fn mov_imm_word_count(sf64: bool, immediate: i64) -> Result<usize, AssembleError> {
    let mut words = [0_u32; 4];
    let mut writer = CodeWriter::new(&mut words);
    writer.emit_mov_imm(0, sf64, immediate)?;
    Ok(writer.pos())
}
