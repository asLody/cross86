use alloc::vec::Vec;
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
    LiteralOutOfRange {
        from: usize,
        to: usize,
    },
    LiteralPoolUnavailable,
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
            Self::LiteralOutOfRange { from, to } => {
                write!(f, "literal pool entry at {to} is out of range from {from}")
            }
            Self::LiteralPoolUnavailable => {
                write!(f, "literal pool is not enabled for this writer")
            }
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum Literal {
    U64(u64),
    U128([u8; 16]),
}

impl Literal {
    fn load_instruction(self, rd: u8, delta: i32) -> u32 {
        match self {
            Self::U64(_) => crate::enc::ldr_literal(1, u32::from(rd), delta),
            Self::U128(_) => crate::enc::ldr_simd_literal(2, u32::from(rd), delta),
        }
    }

    const fn alignment(self) -> usize {
        self.word_count()
    }

    const fn word_count(self) -> usize {
        match self {
            Self::U64(_) => 2,
            Self::U128(_) => 4,
        }
    }

    fn write(self, writer: &mut CodeWriter<'_>) -> Result<(), AssembleError> {
        writer.require_words(self.word_count())?;
        match self {
            Self::U64(value) => {
                writer.emit_word(value as u32)?;
                writer.emit_word((value >> 32) as u32)?;
            }
            Self::U128(value) => {
                for word in value.chunks_exact(4) {
                    writer.emit_word(u32::from_le_bytes([word[0], word[1], word[2], word[3]]))?;
                }
            }
        }
        Ok(())
    }
}

struct PendingLiteral {
    ldr_pos: usize,
    rd: u8,
    value: Literal,
}

impl PendingLiteral {
    fn instruction_at(&self, pool_pos: usize) -> Result<u32, AssembleError> {
        let delta = pool_pos as i128 - self.ldr_pos as i128;
        if !(-0x4_0000..0x4_0000).contains(&delta) {
            return Err(AssembleError::LiteralOutOfRange {
                from: self.ldr_pos,
                to: pool_pos,
            });
        }
        Ok(self.value.load_instruction(self.rd, delta as i32))
    }
}

pub struct CodeWriter<'a> {
    buf: &'a mut [u32],
    pos: usize,
    literals: Option<Vec<PendingLiteral>>,
}

impl<'a> CodeWriter<'a> {
    #[must_use]
    pub fn new(buf: &'a mut [u32]) -> Self {
        Self {
            buf,
            pos: 0,
            literals: None,
        }
    }

    /// Builds a writer that may emit `LDR Xt, literal` for 64-bit immediates
    /// that would otherwise take three or four MOVZ/MOVK instructions.
    ///
    /// Patch-site buffers that must stay sequential should keep using [`new`].
    #[must_use]
    pub fn with_literal_pool(buf: &'a mut [u32]) -> Self {
        Self {
            buf,
            pos: 0,
            literals: Some(Vec::new()),
        }
    }

    #[must_use]
    pub fn pos(&self) -> usize {
        self.pos
    }

    #[must_use]
    pub fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn require_words(&self, needed: usize) -> Result<(), AssembleError> {
        let remaining = self.remaining();
        if needed > remaining {
            return Err(AssembleError::BufferOverflow { needed, remaining });
        }
        Ok(())
    }

    pub fn set_position(&mut self, position: usize) -> Result<(), AssembleError> {
        if position > self.pos {
            return Err(AssembleError::PositionOutOfBounds {
                position,
                len: self.pos,
            });
        }
        if let Some(literals) = &mut self.literals {
            literals.retain(|literal| literal.ldr_pos < position);
        }
        self.pos = position;
        Ok(())
    }

    /// Appends one encoded instruction.
    ///
    /// Returns an error without advancing the cursor when the buffer is full.
    #[inline(always)]
    pub fn emit_word(&mut self, word: u32) -> Result<(), AssembleError> {
        let Some(slot) = self.buf.get_mut(self.pos) else {
            return Err(AssembleError::BufferOverflow {
                needed: 1,
                remaining: 0,
            });
        };
        *slot = word;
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
        if self.literals.is_some() && sf64 && mov_imm_word_count(true, immediate)? >= 3 {
            return self.emit_literal(rd, Literal::U64(immediate as u64));
        }
        write_mov_imm(self, rd, sf64, immediate)
    }

    /// Constructs an immediate in registers without reading the literal pool.
    pub fn emit_mov_imm_inline(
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

    fn emit_literal(&mut self, rd: u8, value: Literal) -> Result<(), AssembleError> {
        if self.literals.is_none() {
            return Err(AssembleError::LiteralPoolUnavailable);
        }
        let ldr_pos = self.pos;
        self.emit_word(value.load_instruction(rd, 0))?;
        if let Some(literals) = &mut self.literals {
            literals.push(PendingLiteral { ldr_pos, rd, value });
        }
        Ok(())
    }

    /// Emits `LDR Qt, literal` and schedules one immutable 128-bit value for
    /// the cold pool. Equal values share one pool entry.
    pub fn emit_vector_literal(&mut self, rd: u8, value: [u8; 16]) -> Result<(), AssembleError> {
        self.emit_literal(rd, Literal::U128(value))
    }

    /// Writes pending constants after the last emitted instruction and
    /// patches each `LDR` with a PC-relative offset.
    ///
    /// Returns the word index of the first pool word, or `None` when no
    /// immediates were pooled. The pool is never executed; callers should keep
    /// it out of hot-path size accounting.
    pub fn flush_literal_pool(&mut self) -> Result<Option<usize>, AssembleError> {
        let Some(pending) = self.literals.as_ref().filter(|pending| !pending.is_empty()) else {
            return Ok(None);
        };
        let pool_start = self.pos;
        let mut end = pool_start;
        let mut entries = Vec::<(Literal, usize)>::new();
        let mut patches = Vec::with_capacity(pending.len());
        for literal in pending {
            let pool_pos =
                if let Some((_, pos)) = entries.iter().find(|(value, _)| *value == literal.value) {
                    *pos
                } else {
                    let alignment = literal.value.alignment();
                    let padding = (alignment - end % alignment) % alignment;
                    let words = literal.value.word_count();
                    let needed = padding + words;
                    if needed > self.buf.len() - end {
                        return Err(AssembleError::BufferOverflow {
                            needed: end - pool_start + needed,
                            remaining: self.remaining(),
                        });
                    }
                    let pos = end + padding;
                    end = pos + words;
                    entries.push((literal.value, pos));
                    pos
                };
            let instruction = literal.instruction_at(pool_pos)?;
            if literal.ldr_pos >= pool_start {
                return Err(AssembleError::WriteOutOfBounds {
                    at: literal.ldr_pos,
                    len: pool_start,
                });
            }
            patches.push((literal.ldr_pos, instruction));
        }

        // Commit only after every constant and instruction patch has been checked.
        for (value, pos) in entries {
            while self.pos < pos {
                self.emit_word(crate::enc::nop())?;
            }
            value.write(self)?;
        }
        for (at, instruction) in patches {
            self.write_u32_at(at, instruction)?;
        }
        if let Some(pending) = &mut self.literals {
            pending.clear();
        }
        Ok(Some(pool_start))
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

    let mut nz_count = 0usize;
    let mut no_count = 0usize;
    for &c in &chunks[..chunk_count] {
        if c != 0 {
            nz_count += 1;
        }
        if c != 0xffff {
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

    writer.require_words(wide_count)?;
    let use_movn = cnt_n < cnt_z;

    let fill = if use_movn { 0xffff } else { 0 };
    let base_idx = chunks[..chunk_count]
        .iter()
        .position(|&chunk| chunk != fill)
        .unwrap_or(0);

    let rd = rd as u32;
    let hw = base_idx as u32;
    let base = if use_movn {
        crate::enc::movn(sf, rd, u32::from(!chunks[base_idx]), hw)
    } else {
        crate::enc::movz(sf, rd, u32::from(chunks[base_idx]), hw)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_wide_selection_preserves_first_halfword_and_order() {
        for (value, expected) in [
            (0_u64, alloc::vec![crate::enc::movz(1, 3, 0, 0)]),
            (u64::MAX, alloc::vec![crate::enc::movn(1, 3, 0, 0)]),
            (
                0x1234_0000_5678_0000,
                alloc::vec![
                    crate::enc::movz(1, 3, 0x5678, 1),
                    crate::enc::movk(1, 3, 0x1234, 3),
                ],
            ),
            (
                0x1234_ffff_5678_ffff,
                alloc::vec![
                    crate::enc::movn(1, 3, 0xa987, 1),
                    crate::enc::movk(1, 3, 0x1234, 3),
                ],
            ),
        ] {
            let mut storage = [0; 4];
            let mut writer = CodeWriter::new(&mut storage);
            writer.emit_mov_imm_inline(3, true, value as i64).unwrap();
            assert_eq!(&writer.buf[..writer.pos()], expected);
        }
    }

    #[test]
    fn literal_registration_requires_a_pool_and_available_code_word() {
        for value in [Literal::U64(0x1234), Literal::U128([0x5a; 16])] {
            let mut storage = [0xdead_beef; 1];
            let mut writer = CodeWriter::new(&mut storage);
            assert!(matches!(
                writer.emit_literal(3, value),
                Err(AssembleError::LiteralPoolUnavailable)
            ));
            assert_eq!(writer.pos(), 0);
            assert_eq!(writer.buf, &[0xdead_beef]);
            let mut writer = CodeWriter::with_literal_pool(&mut storage);
            writer.emit_literal(3, value).unwrap();
            let instruction = writer.read_u32_at(0).unwrap();
            assert!(matches!(
                writer.emit_literal(4, value),
                Err(AssembleError::BufferOverflow { .. })
            ));
            assert_eq!(writer.pos(), 1);
            assert_eq!(writer.read_u32_at(0).unwrap(), instruction);
            let pending = writer.literals.as_ref().unwrap();
            assert_eq!(pending.len(), 1);
            assert_eq!(pending[0].ldr_pos, 0);
            assert_eq!(pending[0].rd, 3);
            assert!(pending[0].value == value);
        }
    }

    #[test]
    fn mixed_literals_preserve_alignment_sharing_and_byte_order() {
        let mut storage = [0; 12];
        let mut writer = CodeWriter::with_literal_pool(&mut storage);
        let value = 0x1234_5678_9abc_def0;
        writer.emit_mov_imm(0, true, value).unwrap();
        writer
            .emit_vector_literal(1, core::array::from_fn(|index| index as u8))
            .unwrap();
        writer.emit_mov_imm(2, true, value).unwrap();
        assert_eq!(writer.flush_literal_pool().unwrap(), Some(3));
        assert_eq!(writer.pos(), 12);
        assert_eq!(
            writer.buf,
            &[
                crate::enc::ldr_literal(1, 0, 4),
                crate::enc::ldr_simd_literal(2, 1, 7),
                crate::enc::ldr_literal(1, 2, 2),
                crate::enc::nop(),
                0x9abc_def0,
                0x1234_5678,
                crate::enc::nop(),
                crate::enc::nop(),
                0x0302_0100,
                0x0706_0504,
                0x0b0a_0908,
                0x0f0e_0d0c,
            ]
        );
    }

    #[test]
    fn literal_displacements_do_not_depend_on_absolute_position() {
        for value in [Literal::U64(0), Literal::U128([0; 16])] {
            for start in [0x4_0001, i32::MAX as usize + 1, usize::MAX - 0x4_0000] {
                let pending = PendingLiteral {
                    ldr_pos: start,
                    rd: 11,
                    value,
                };
                for delta in [-0x4_0000_i32, -1, 0, 1, 0x3_ffff] {
                    let destination = (start as i128 + i128::from(delta)) as usize;
                    assert_eq!(
                        pending.instruction_at(destination),
                        Ok(value.load_instruction(11, delta)),
                        "start={start}, delta={delta}"
                    );
                }
                assert_eq!(
                    pending.instruction_at(start + 0x4_0000),
                    Err(AssembleError::LiteralOutOfRange {
                        from: start,
                        to: start + 0x4_0000
                    })
                );
                assert_eq!(
                    pending.instruction_at(start - 0x4_0001),
                    Err(AssembleError::LiteralOutOfRange {
                        from: start,
                        to: start - 0x4_0001
                    })
                );
            }
            for (from, to) in [(0, usize::MAX), (usize::MAX, 0)] {
                let pending = PendingLiteral {
                    ldr_pos: from,
                    rd: 11,
                    value,
                };
                assert_eq!(
                    pending.instruction_at(to),
                    Err(AssembleError::LiteralOutOfRange { from, to })
                );
            }
        }
    }

    #[test]
    fn literal_instructions_check_signed_word_offsets() {
        for value in [Literal::U64(0), Literal::U128([0; 16])] {
            let pending = PendingLiteral {
                ldr_pos: 0x4_0000,
                rd: 7,
                value,
            };
            for (destination, delta) in [(0, -0x4_0000), (0x4_0000, 0), (0x7_ffff, 0x3_ffff)] {
                let instruction = pending.instruction_at(destination).unwrap();
                assert_eq!(instruction & 31, 7);
                assert_eq!(((instruction >> 5) & 0x7_ffff) as i32, delta & 0x7_ffff);
                assert_eq!(
                    instruction >> 24,
                    match value {
                        Literal::U64(_) => 0x58,
                        Literal::U128(_) => 0x9c,
                    }
                );
            }
            assert!(pending.instruction_at(0x8_0000).is_err());
            assert!(pending.instruction_at(usize::MAX).is_err());
            let pending = PendingLiteral {
                ldr_pos: 0x4_0001,
                ..pending
            };
            assert!(pending.instruction_at(0).is_err());
        }
    }

    #[test]
    fn failed_pool_flush_preserves_pending_values_and_code() {
        let mut storage = [0xdead_beef; 5];
        let mut writer = CodeWriter::with_literal_pool(&mut storage);
        writer.emit_mov_imm(0, true, 0x1234_5678_9abc_def0).unwrap();
        writer.emit_mov_imm(1, true, 0x1234_5678_9abc_def1).unwrap();
        let before = writer.buf.to_vec();
        for _ in 0..2 {
            assert!(matches!(
                writer.flush_literal_pool(),
                Err(AssembleError::BufferOverflow { .. })
            ));
            assert_eq!(writer.pos(), 2);
            assert_eq!(writer.buf, before.as_slice());
            assert_eq!(writer.literals.as_ref().unwrap().len(), 2);
        }
        writer.set_position(1).unwrap();
        assert_eq!(writer.flush_literal_pool().unwrap(), Some(1));
        assert_eq!(writer.pos(), 4);
        assert_eq!(
            writer.read_u32_at(0).unwrap(),
            crate::enc::ldr_literal(1, 0, 2)
        );
        assert_eq!(writer.read_u32_at(2).unwrap(), 0x9abc_def0);
        assert_eq!(writer.read_u32_at(3).unwrap(), 0x1234_5678);
        assert_eq!(writer.flush_literal_pool().unwrap(), None);
    }

    #[test]
    fn distant_literal_failure_does_not_modify_the_pool() {
        let mut storage = alloc::vec![0; 0x4_0004];
        let mut writer = CodeWriter::with_literal_pool(&mut storage);
        writer.emit_mov_imm(0, true, 0x1234_5678_9abc_def0).unwrap();
        while writer.pos() < 0x4_0000 {
            writer.emit_word(crate::enc::nop()).unwrap();
        }
        let first = writer.read_u32_at(0).unwrap();
        assert!(matches!(
            writer.flush_literal_pool(),
            Err(AssembleError::LiteralOutOfRange { .. })
        ));
        assert_eq!(writer.pos(), 0x4_0000);
        assert_eq!(writer.read_u32_at(0).unwrap(), first);
        assert_eq!(writer.literals.as_ref().unwrap().len(), 1);
        assert!(writer.buf[0x4_0000..].iter().all(|&word| word == 0));
    }

    #[test]
    fn move_immediates_check_capacity_before_writing() {
        for (sf64, immediate, count) in [
            (true, 0x1234_5678_9abc_def0, 4),
            (false, 0x1234_5678, 2),
            (true, -1, 1),
            (true, 0x00ff_00ff_00ff_00ff, 1),
        ] {
            for capacity in 0..=count {
                let mut storage = [0xdead_beef; 6];
                let mut writer = CodeWriter::new(&mut storage[1..1 + capacity]);
                let result = writer.emit_mov_imm_inline(3, sf64, immediate);
                if capacity < count {
                    assert!(matches!(result, Err(AssembleError::BufferOverflow { .. })));
                    assert_eq!(writer.pos(), 0);
                    assert_eq!(storage, [0xdead_beef; 6]);
                } else {
                    result.unwrap();
                    assert_eq!(writer.pos(), count);
                    assert_eq!(storage[0], 0xdead_beef);
                    assert!(storage[1 + count..].iter().all(|&word| word == 0xdead_beef));
                }
            }
        }
    }
}
