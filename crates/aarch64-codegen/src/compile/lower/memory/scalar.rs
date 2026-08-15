use aarch64_asm::{AssembleError, CodeWriter, enc, jit};
use aarch64_ir::{AccessSize, Alignment, CachePolicy, ElementSize, MemoryAccess};

use super::super::integer::{Width, emit_constant};
use super::super::{LowerCtx, Scratch};
use super::AtomicOp;
use crate::compile::CompileError;
use crate::compile::selection::{AddressMode, MemoryAddress};
use crate::{Gpr, GprClass, RegisterSet, VectorRegister};

pub(super) fn needs_alignment_patch(access: MemoryAccess) -> bool {
    let bytes = access.size().bytes();
    if bytes == 1 {
        return false;
    }
    match access.alignment() {
        Alignment::Unknown => true,
        Alignment::Known(log2) => (1_u16 << log2) < bytes,
    }
}

pub(super) fn masked_element_size(access: MemoryAccess) -> Option<ScalarSize> {
    if access.cache() != CachePolicy::Temporal {
        return None;
    }
    match access.size() {
        AccessSize::Byte => Some(ScalarSize::Byte),
        AccessSize::Word => Some(ScalarSize::Word),
        AccessSize::Dword => Some(ScalarSize::Dword),
        AccessSize::Qword => Some(ScalarSize::Qword),
        _ => None,
    }
}

pub(super) fn access_element(size: AccessSize) -> ElementSize {
    match size {
        AccessSize::Dword => ElementSize::I32,
        AccessSize::Qword => ElementSize::I64,
        AccessSize::Byte | AccessSize::Word | AccessSize::Vec128 | AccessSize::Vec256 => {
            unreachable!("gather accepts only dword and qword elements")
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
pub(super) enum ScalarSize {
    Byte,
    Word,
    Dword,
    Qword,
}

#[derive(Copy, Clone)]
pub(super) enum StoreOperand {
    Register(Gpr),
    Zero,
}

impl StoreOperand {
    pub(super) const fn index(self) -> u8 {
        match self {
            Self::Register(register) => register.index(),
            Self::Zero => 31,
        }
    }

    pub(super) const fn register(self) -> Option<Gpr> {
        match self {
            Self::Register(register) => Some(register),
            Self::Zero => None,
        }
    }
}

impl From<Gpr> for StoreOperand {
    fn from(register: Gpr) -> Self {
        Self::Register(register)
    }
}

#[derive(Copy, Clone)]
pub(super) enum HostAddress {
    Base(Gpr),
    Scaled { base: Gpr, offset: u16 },
    Unscaled { base: Gpr, offset: i16 },
    Register { base: Gpr, index: Gpr, scaled: bool },
}

impl HostAddress {
    pub(super) fn resolve(
        ctx: &mut LowerCtx<'_, '_, '_>,
        address: MemoryAddress,
    ) -> Result<Self, CompileError> {
        let base = ctx.input(address.base(), Width::X64)?;
        Ok(match address.mode() {
            AddressMode::Base => Self::Base(base),
            AddressMode::Scaled(offset) => Self::Scaled { base, offset },
            AddressMode::Unscaled(offset) => Self::Unscaled { base, offset },
            AddressMode::Register { index, scaled } => Self::Register {
                base,
                index: ctx.input(index, Width::X64)?,
                scaled,
            },
        })
    }

    pub(super) fn rcpc2(self, size: ScalarSize) -> Option<(Gpr, i16)> {
        match self {
            Self::Base(base) => Some((base, 0)),
            Self::Scaled { base, offset } => {
                let offset = i32::from(offset) << size.shift();
                i16::try_from(offset)
                    .ok()
                    .filter(|offset| (-256..=255).contains(offset))
                    .map(|offset| (base, offset))
            }
            Self::Unscaled { base, offset } if (-256..=255).contains(&offset) => {
                Some((base, offset))
            }
            Self::Unscaled { .. } | Self::Register { .. } => None,
        }
    }

    pub(super) fn walking_base(
        self,
        ctx: &mut LowerCtx<'_, '_, '_>,
        size: ScalarSize,
    ) -> Result<Gpr, CompileError> {
        let address = ctx.scratch.take()?;
        let writer = &mut ctx.emitter.writer;
        match self {
            Self::Base(base) => jit!(writer; mov X(address.index()), X(base.index()))?,
            Self::Scaled { base, offset } => {
                let offset = i64::from(offset) << size.shift();
                emit_address(writer, address, base, offset)?;
            }
            Self::Unscaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset))?;
            }
            Self::Register {
                base,
                index,
                scaled,
            } => {
                let shift = if scaled { size.shift() } else { 0 };
                jit!(writer;
                    add X(address.index()), X(base.index()), X(index.index()), lsl #shift
                )?;
            }
        }
        Ok(address)
    }

    pub(super) fn pair_address(
        self,
        ctx: &mut LowerCtx<'_, '_, '_>,
    ) -> Result<(Gpr, i16), CompileError> {
        let direct = match self {
            Self::Base(base) => Some((base, 0)),
            Self::Scaled { base, offset } => {
                pair_offset(i32::from(offset) << 5).map(|offset| (base, offset))
            }
            Self::Unscaled { base, offset } => {
                pair_offset(i32::from(offset)).map(|offset| (base, offset))
            }
            Self::Register { .. } => None,
        };
        if let Some(address) = direct {
            return Ok(address);
        }

        let address = ctx.scratch.take()?;
        let writer = &mut ctx.emitter.writer;
        match self {
            Self::Base(_) => unreachable!("base pair address was handled directly"),
            Self::Scaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset) << 5)?;
            }
            Self::Unscaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset))?;
            }
            Self::Register {
                base,
                index,
                scaled,
            } => {
                let shift = if scaled { 5_u8 } else { 0_u8 };
                jit!(writer;
                    add X(address.index()), X(base.index()), X(index.index()), lsl #shift
                )?;
            }
        }
        Ok((address, 0))
    }

    pub(super) fn atomic_address(
        self,
        ctx: &mut LowerCtx<'_, '_, '_>,
        size: ScalarSize,
        clobbered: Option<Gpr>,
    ) -> Result<Gpr, CompileError> {
        if let Self::Base(base) = self
            && Some(base) != clobbered
        {
            return Ok(base);
        }

        let address = ctx.scratch.take()?;
        let writer = &mut ctx.emitter.writer;
        match self {
            Self::Base(base) => jit!(writer; mov X(address.index()), X(base.index()))?,
            Self::Scaled { base, offset } => {
                let offset = i64::from(offset) << size.shift();
                emit_address(writer, address, base, offset)?;
            }
            Self::Unscaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset))?;
            }
            Self::Register {
                base,
                index,
                scaled,
            } => {
                let shift = if scaled { size.shift() } else { 0 };
                jit!(writer;
                    add X(address.index()), X(base.index()), X(index.index()), lsl #shift
                )?;
            }
        }
        Ok(address)
    }

    pub(super) fn atomic_pair_address(
        self,
        ctx: &mut LowerCtx<'_, '_, '_>,
    ) -> Result<Gpr, CompileError> {
        if let Self::Base(base) = self {
            return Ok(base);
        }

        let address = ctx.scratch.take()?;
        let writer = &mut ctx.emitter.writer;
        match self {
            Self::Base(_) => unreachable!(),
            Self::Scaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset) << 4)?;
            }
            Self::Unscaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset))?;
            }
            Self::Register {
                base,
                index,
                scaled,
            } => {
                let shift = if scaled { 4_u8 } else { 0_u8 };
                jit!(writer;
                    add X(address.index()), X(base.index()), X(index.index()), lsl #shift
                )?;
            }
        }
        Ok(address)
    }

    pub(super) fn as_register(
        self,
        ctx: &mut LowerCtx<'_, '_, '_>,
        size: ScalarSize,
    ) -> Result<Gpr, CompileError> {
        if let Self::Base(base) = self {
            return Ok(base);
        }

        let address = ctx.scratch.take()?;
        let writer = &mut ctx.emitter.writer;
        match self {
            Self::Base(_) => unreachable!(),
            Self::Scaled { base, offset } => {
                let offset = i64::from(offset) << size.shift();
                emit_address(writer, address, base, offset)?;
            }
            Self::Unscaled { base, offset } => {
                emit_address(writer, address, base, i64::from(offset))?;
            }
            Self::Register {
                base,
                index,
                scaled,
            } => {
                let shift = if scaled { size.shift() } else { 0 };
                jit!(writer;
                    add X(address.index()), X(base.index()), X(index.index()), lsl #shift
                )?;
            }
        }
        Ok(address)
    }

    pub(super) fn load_vector(self, dst: VectorRegister, size: u32, opc: u32) -> u32 {
        let dst = u32::from(dst.index());
        match self {
            Self::Base(base) => enc::ldr_simd_uoff(size, opc, dst, u32::from(base.index()), 0),
            Self::Scaled { base, offset } => {
                enc::ldr_simd_uoff(size, opc, dst, u32::from(base.index()), u32::from(offset))
            }
            Self::Unscaled { base, offset } => {
                enc::ldur_simd(size, opc, dst, u32::from(base.index()), i32::from(offset))
            }
            Self::Register {
                base,
                index,
                scaled,
            } => enc::ldr_simd_reg(
                size,
                opc,
                dst,
                u32::from(base.index()),
                u32::from(index.index()),
                3,
                u32::from(scaled),
            ),
        }
    }

    pub(super) fn store_vector(self, value: VectorRegister, size: u32, opc: u32) -> u32 {
        let value = u32::from(value.index());
        match self {
            Self::Base(base) => enc::str_simd_uoff(size, opc, value, u32::from(base.index()), 0),
            Self::Scaled { base, offset } => {
                enc::str_simd_uoff(size, opc, value, u32::from(base.index()), u32::from(offset))
            }
            Self::Unscaled { base, offset } => {
                enc::stur_simd(size, opc, value, u32::from(base.index()), i32::from(offset))
            }
            Self::Register {
                base,
                index,
                scaled,
            } => enc::str_simd_reg(
                size,
                opc,
                value,
                u32::from(base.index()),
                u32::from(index.index()),
                3,
                u32::from(scaled),
            ),
        }
    }
}

const fn pair_offset(offset: i32) -> Option<i16> {
    if offset % 16 == 0 && offset >= -1_024 && offset <= 1_008 {
        Some(offset as i16)
    } else {
        None
    }
}

pub(super) fn emit_address(
    writer: &mut CodeWriter<'_>,
    dst: Gpr,
    base: Gpr,
    offset: i64,
) -> Result<(), AssembleError> {
    if (0..=4_095).contains(&offset) {
        jit!(writer; add X(dst.index()), X(base.index()), #offset)
    } else if (-4_095..0).contains(&offset) {
        let offset = -offset;
        jit!(writer; sub X(dst.index()), X(base.index()), #offset)
    } else {
        emit_constant(writer, Width::X64, dst, offset)?;
        jit!(writer; add X(dst.index()), X(base.index()), X(dst.index()))
    }
}

pub(super) const fn is_atomic_pair(pair: [Gpr; 2]) -> bool {
    pair[0].index() & 1 == 0 && pair[1].index() == pair[0].index() + 1
}

pub(super) fn reserve_aligned_pairs(
    available: RegisterSet<GprClass>,
    count: usize,
) -> Option<(RegisterSet<GprClass>, [Option<[Gpr; 2]>; 2])> {
    let mut scratch = Scratch::new(available);
    let mut pairs = [None; 2];
    for pair in pairs.iter_mut().take(count) {
        *pair = Some(scratch.take_aligned_pair().ok()?);
    }
    Some((scratch.checkpoint(), pairs))
}

pub(super) const fn vector_encoding(size: AccessSize) -> Option<(u32, u32)> {
    match size {
        AccessSize::Byte => Some((0, 0)),
        AccessSize::Word => Some((1, 0)),
        AccessSize::Dword => Some((2, 0)),
        AccessSize::Qword => Some((3, 0)),
        AccessSize::Vec128 => Some((0, 2)),
        AccessSize::Vec256 => None,
    }
}

impl ScalarSize {
    pub(super) const fn from_access(size: AccessSize) -> Option<Self> {
        match size {
            AccessSize::Byte => Some(Self::Byte),
            AccessSize::Word => Some(Self::Word),
            AccessSize::Dword => Some(Self::Dword),
            AccessSize::Qword => Some(Self::Qword),
            AccessSize::Vec128 | AccessSize::Vec256 => None,
        }
    }

    pub(super) const fn shift(self) -> u8 {
        match self {
            Self::Byte => 0,
            Self::Word => 1,
            Self::Dword => 2,
            Self::Qword => 3,
        }
    }

    pub(super) const fn bytes(self) -> u8 {
        match self {
            Self::Byte => 1,
            Self::Word => 2,
            Self::Dword => 4,
            Self::Qword => 8,
        }
    }

    pub(super) const fn operand_mask(self) -> Option<i64> {
        match self {
            Self::Byte => Some(0xff),
            Self::Word => Some(0xffff),
            Self::Dword => Some(0xffff_ffff),
            Self::Qword => None,
        }
    }

    pub(super) const fn insert_mask(self) -> i64 {
        match self {
            Self::Byte => 0xff,
            Self::Word => 0xffff,
            Self::Dword => 0xffff_ffff,
            Self::Qword => -1,
        }
    }

    pub(super) const fn vector_lanes(self) -> u8 {
        match self {
            Self::Byte => 16,
            Self::Word => 8,
            Self::Dword => 4,
            Self::Qword => 2,
        }
    }

    pub(super) fn extract_lane(
        self,
        writer: &mut CodeWriter<'_>,
        dst: Gpr,
        source: VectorRegister,
        lane: u8,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; umov W(dst.index()), V(source.index()).b[lane]),
            Self::Word => jit!(writer; umov W(dst.index()), V(source.index()).h[lane]),
            Self::Dword => jit!(writer; umov W(dst.index()), V(source.index()).s[lane]),
            Self::Qword => jit!(writer; umov X(dst.index()), V(source.index()).d[lane]),
        }
    }

    pub(super) fn masked_branch(self, predicate: Gpr) -> u32 {
        match self {
            Self::Byte => enc::tbz(0, 7, u32::from(predicate.index()), 0),
            Self::Word => enc::tbz(0, 15, u32::from(predicate.index()), 0),
            Self::Dword => enc::tbz(0, 31, u32::from(predicate.index()), 0),
            Self::Qword => enc::tbz(1, 31, u32::from(predicate.index()), 0),
        }
    }

    pub(super) fn load_lane(
        self,
        writer: &mut CodeWriter<'_>,
        dst: VectorRegister,
        address: Gpr,
        lane: u8,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; ld1 V(dst.index()).b[lane], [X(address.index())]),
            Self::Word => jit!(writer; ld1 V(dst.index()).h[lane], [X(address.index())]),
            Self::Dword => jit!(writer; ld1 V(dst.index()).s[lane], [X(address.index())]),
            Self::Qword => jit!(writer; ld1 V(dst.index()).d[lane], [X(address.index())]),
        }
    }

    pub(super) fn insert_lane(
        self,
        writer: &mut CodeWriter<'_>,
        dst: VectorRegister,
        value: Gpr,
        lane: u8,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; ins V(dst.index()).b[lane], W(value.index())),
            Self::Word => jit!(writer; ins V(dst.index()).h[lane], W(value.index())),
            Self::Dword => jit!(writer; ins V(dst.index()).s[lane], W(value.index())),
            Self::Qword => jit!(writer; ins V(dst.index()).d[lane], X(value.index())),
        }
    }

    pub(super) fn clear_lane(
        self,
        writer: &mut CodeWriter<'_>,
        dst: VectorRegister,
        lane: u8,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; ins V(dst.index()).b[lane], WZR),
            Self::Word => jit!(writer; ins V(dst.index()).h[lane], WZR),
            Self::Dword => jit!(writer; ins V(dst.index()).s[lane], WZR),
            Self::Qword => jit!(writer; ins V(dst.index()).d[lane], XZR),
        }
    }

    pub(super) fn store_lane(
        self,
        writer: &mut CodeWriter<'_>,
        source: VectorRegister,
        address: Gpr,
        lane: u8,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; st1 V(source.index()).b[lane], [X(address.index())]),
            Self::Word => jit!(writer; st1 V(source.index()).h[lane], [X(address.index())]),
            Self::Dword => jit!(writer; st1 V(source.index()).s[lane], [X(address.index())]),
            Self::Qword => jit!(writer; st1 V(source.index()).d[lane], [X(address.index())]),
        }
    }

    pub(super) fn emit_lse(
        self,
        writer: &mut CodeWriter<'_>,
        operation: AtomicOp,
        source: Gpr,
        old: Gpr,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        macro_rules! emit {
            ($byte:ident, $word:ident, $wide:ident) => {
                match self {
                    Self::Byte => jit!(writer;
                        $byte W(source.index()), W(old.index()), [X(base.index())]
                    ),
                    Self::Word => jit!(writer;
                        $word W(source.index()), W(old.index()), [X(base.index())]
                    ),
                    Self::Dword => jit!(writer;
                        $wide W(source.index()), W(old.index()), [X(base.index())]
                    ),
                    Self::Qword => jit!(writer;
                        $wide X(source.index()), X(old.index()), [X(base.index())]
                    ),
                }
            };
        }
        match operation {
            AtomicOp::Add | AtomicOp::Sub => emit!(ldaddalb, ldaddalh, ldaddal),
            AtomicOp::And => emit!(ldclralb, ldclralh, ldclral),
            AtomicOp::Or => emit!(ldsetalb, ldsetalh, ldsetal),
            AtomicOp::Xor => emit!(ldeoralb, ldeoralh, ldeoral),
        }
    }

    pub(super) fn exchange(
        self,
        writer: &mut CodeWriter<'_>,
        source: Gpr,
        old: Gpr,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer;
                swpalb W(source.index()), W(old.index()), [X(base.index())]
            ),
            Self::Word => jit!(writer;
                swpalh W(source.index()), W(old.index()), [X(base.index())]
            ),
            Self::Dword => jit!(writer;
                swpal W(source.index()), W(old.index()), [X(base.index())]
            ),
            Self::Qword => jit!(writer;
                swpal X(source.index()), X(old.index()), [X(base.index())]
            ),
        }
    }

    pub(super) fn load_exclusive(
        self,
        writer: &mut CodeWriter<'_>,
        old: Gpr,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; ldaxrb W(old.index()), X(base.index())),
            Self::Word => jit!(writer; ldaxrh W(old.index()), X(base.index())),
            Self::Dword => jit!(writer; ldaxr W(old.index()), X(base.index())),
            Self::Qword => jit!(writer; ldaxr X(old.index()), X(base.index())),
        }
    }

    pub(super) fn compare_exchange(
        self,
        writer: &mut CodeWriter<'_>,
        expected: Gpr,
        replacement: Gpr,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer;
                casalb W(expected.index()), W(replacement.index()), [X(base.index())]
            ),
            Self::Word => jit!(writer;
                casalh W(expected.index()), W(replacement.index()), [X(base.index())]
            ),
            Self::Dword => jit!(writer;
                casal W(expected.index()), W(replacement.index()), [X(base.index())]
            ),
            Self::Qword => jit!(writer;
                casal X(expected.index()), X(replacement.index()), [X(base.index())]
            ),
        }
    }

    pub(super) fn move_gpr(
        self,
        writer: &mut CodeWriter<'_>,
        dst: Gpr,
        src: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => {
                jit!(writer; mov W(dst.index()), W(src.index()))
            }
            Self::Qword => jit!(writer; mov X(dst.index()), X(src.index())),
        }
    }

    pub(super) fn difference(
        self,
        writer: &mut CodeWriter<'_>,
        result: Gpr,
        lhs: Gpr,
        rhs: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => jit!(writer;
                eor W(result.index()), W(lhs.index()), W(rhs.index())
            ),
            Self::Qword => jit!(writer;
                eor X(result.index()), X(lhs.index()), X(rhs.index())
            ),
        }
    }

    pub(super) fn compare(
        self,
        writer: &mut CodeWriter<'_>,
        lhs: Gpr,
        rhs: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => {
                jit!(writer; cmp W(lhs.index()), W(rhs.index()))
            }
            Self::Qword => jit!(writer; cmp X(lhs.index()), X(rhs.index())),
        }
    }

    pub(super) fn store_exclusive(
        self,
        writer: &mut CodeWriter<'_>,
        status: Gpr,
        value: Gpr,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer;
                stlxrb W(value.index()), X(base.index()), W(status.index())
            ),
            Self::Word => jit!(writer;
                stlxrh W(value.index()), X(base.index()), W(status.index())
            ),
            Self::Dword => jit!(writer;
                stlxr W(value.index()), X(base.index()), W(status.index())
            ),
            Self::Qword => jit!(writer;
                stlxr X(value.index()), X(base.index()), W(status.index())
            ),
        }
    }

    pub(super) fn negate(
        self,
        writer: &mut CodeWriter<'_>,
        result: Gpr,
        input: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => {
                jit!(writer; neg W(result.index()), W(input.index()))
            }
            Self::Qword => jit!(writer; neg X(result.index()), X(input.index())),
        }
    }

    pub(super) fn invert(
        self,
        writer: &mut CodeWriter<'_>,
        result: Gpr,
        input: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => {
                jit!(writer; mvn W(result.index()), W(input.index()))
            }
            Self::Qword => jit!(writer; mvn X(result.index()), X(input.index())),
        }
    }

    pub(super) fn combine(
        self,
        writer: &mut CodeWriter<'_>,
        operation: AtomicOp,
        result: Gpr,
        lhs: Gpr,
        rhs: Gpr,
    ) -> Result<(), AssembleError> {
        macro_rules! emit {
            ($register:ident) => {
                match operation {
                    AtomicOp::Add => jit!(writer;
                        add $register(result.index()), $register(lhs.index()), $register(rhs.index())
                    ),
                    AtomicOp::Sub => jit!(writer;
                        sub $register(result.index()), $register(lhs.index()), $register(rhs.index())
                    ),
                    AtomicOp::And => jit!(writer;
                        and $register(result.index()), $register(lhs.index()), $register(rhs.index())
                    ),
                    AtomicOp::Or => jit!(writer;
                        orr $register(result.index()), $register(lhs.index()), $register(rhs.index())
                    ),
                    AtomicOp::Xor => jit!(writer;
                        eor $register(result.index()), $register(lhs.index()), $register(rhs.index())
                    ),
                }
            };
        }
        match self {
            Self::Byte | Self::Word | Self::Dword => emit!(W),
            Self::Qword => emit!(X),
        }
    }

    pub(super) fn acquire(
        self,
        writer: &mut CodeWriter<'_>,
        dst: Gpr,
        base: Gpr,
        rcpc: bool,
    ) -> Result<(), AssembleError> {
        match (rcpc, self) {
            (true, Self::Byte) => jit!(writer; ldaprb W(dst.index()), [X(base.index())]),
            (true, Self::Word) => jit!(writer; ldaprh W(dst.index()), [X(base.index())]),
            (true, Self::Dword) => jit!(writer; ldapr W(dst.index()), [X(base.index())]),
            (true, Self::Qword) => jit!(writer; ldapr X(dst.index()), [X(base.index())]),
            (false, Self::Byte) => jit!(writer; ldarb W(dst.index()), [X(base.index())]),
            (false, Self::Word) => jit!(writer; ldarh W(dst.index()), [X(base.index())]),
            (false, Self::Dword) => jit!(writer; ldar W(dst.index()), [X(base.index())]),
            (false, Self::Qword) => jit!(writer; ldar X(dst.index()), [X(base.index())]),
        }
    }

    pub(super) fn acquire_unscaled(
        self,
        writer: &mut CodeWriter<'_>,
        dst: Gpr,
        base: Gpr,
        offset: i16,
    ) -> Result<(), AssembleError> {
        let offset = i64::from(offset);
        match self {
            Self::Byte => jit!(writer; ldapurb W(dst.index()), [X(base.index()), #offset]),
            Self::Word => jit!(writer; ldapurh W(dst.index()), [X(base.index()), #offset]),
            Self::Dword => jit!(writer; ldapur W(dst.index()), [X(base.index()), #offset]),
            Self::Qword => jit!(writer; ldapur X(dst.index()), [X(base.index()), #offset]),
        }
    }

    pub(super) fn release(
        self,
        writer: &mut CodeWriter<'_>,
        value: StoreOperand,
        base: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; stlrb W(value.index()), [X(base.index())]),
            Self::Word => jit!(writer; stlrh W(value.index()), [X(base.index())]),
            Self::Dword => jit!(writer; stlr W(value.index()), [X(base.index())]),
            Self::Qword => jit!(writer; stlr X(value.index()), [X(base.index())]),
        }
    }

    pub(super) fn release_unscaled(
        self,
        writer: &mut CodeWriter<'_>,
        value: StoreOperand,
        base: Gpr,
        offset: i16,
    ) -> Result<(), AssembleError> {
        let offset = i64::from(offset);
        match self {
            Self::Byte => jit!(writer; stlurb W(value.index()), [X(base.index()), #offset]),
            Self::Word => jit!(writer; stlurh W(value.index()), [X(base.index()), #offset]),
            Self::Dword => jit!(writer; stlur W(value.index()), [X(base.index()), #offset]),
            Self::Qword => jit!(writer; stlur X(value.index()), [X(base.index()), #offset]),
        }
    }

    pub(super) fn move_to_vector(
        self,
        writer: &mut CodeWriter<'_>,
        dst: VectorRegister,
        source: Gpr,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte | Self::Word | Self::Dword => {
                jit!(writer; fmov S(dst.index()), W(source.index()))
            }
            Self::Qword => jit!(writer; fmov D(dst.index()), X(source.index())),
        }
    }

    pub(super) fn move_from_vector(
        self,
        writer: &mut CodeWriter<'_>,
        dst: Gpr,
        source: VectorRegister,
    ) -> Result<(), AssembleError> {
        match self {
            Self::Byte => jit!(writer; umov W(dst.index()), V(source.index()).b[0]),
            Self::Word => jit!(writer; umov W(dst.index()), V(source.index()).h[0]),
            Self::Dword => jit!(writer; umov W(dst.index()), V(source.index()).s[0]),
            Self::Qword => jit!(writer; umov X(dst.index()), V(source.index()).d[0]),
        }
    }

    pub(super) fn load(self, dst: Gpr, address: HostAddress) -> u32 {
        match address {
            HostAddress::Base(base) => self.load_scaled(dst, base, 0),
            HostAddress::Scaled { base, offset } => self.load_scaled(dst, base, offset),
            HostAddress::Unscaled { base, offset } => self.load_unscaled(dst, base, offset),
            HostAddress::Register {
                base,
                index,
                scaled,
            } => self.load_register(dst, base, index, scaled),
        }
    }

    pub(super) fn store(self, value: StoreOperand, address: HostAddress) -> u32 {
        match address {
            HostAddress::Base(base) => self.store_scaled(value, base, 0),
            HostAddress::Scaled { base, offset } => self.store_scaled(value, base, offset),
            HostAddress::Unscaled { base, offset } => self.store_unscaled(value, base, offset),
            HostAddress::Register {
                base,
                index,
                scaled,
            } => self.store_register(value, base, index, scaled),
        }
    }

    pub(super) fn load_post(self, dst: Gpr, base: Gpr, offset: i32) -> u32 {
        let dst = u32::from(dst.index());
        let base = u32::from(base.index());
        match self {
            Self::Byte => enc::ldrb_post(dst, base, offset),
            Self::Word => enc::ldrh_post(dst, base, offset),
            Self::Dword => enc::ldr_post(0, dst, base, offset),
            Self::Qword => enc::ldr_post(1, dst, base, offset),
        }
    }

    pub(super) fn store_pre(self, value: Gpr, base: Gpr, offset: i32) -> u32 {
        let value = u32::from(value.index());
        let base = u32::from(base.index());
        match self {
            Self::Byte => enc::strb_pre(value, base, offset),
            Self::Word => enc::strh_pre(value, base, offset),
            Self::Dword => enc::str_pre(0, value, base, offset),
            Self::Qword => enc::str_pre(1, value, base, offset),
        }
    }

    pub(super) fn load_scaled(self, dst: Gpr, base: Gpr, offset: u16) -> u32 {
        let dst = u32::from(dst.index());
        let base = u32::from(base.index());
        let offset = u32::from(offset);
        match self {
            Self::Byte => enc::ldrb_uoff(dst, base, offset),
            Self::Word => enc::ldrh_uoff(dst, base, offset),
            Self::Dword => enc::ldr_uoff(0, dst, base, offset),
            Self::Qword => enc::ldr_uoff(1, dst, base, offset),
        }
    }

    pub(super) fn load_unscaled(self, dst: Gpr, base: Gpr, offset: i16) -> u32 {
        let dst = u32::from(dst.index());
        let base = u32::from(base.index());
        let offset = i32::from(offset);
        match self {
            Self::Byte => enc::ldurb(dst, base, offset),
            Self::Word => enc::ldurh(dst, base, offset),
            Self::Dword => enc::ldur(0, dst, base, offset),
            Self::Qword => enc::ldur(1, dst, base, offset),
        }
    }

    pub(super) fn load_register(self, dst: Gpr, base: Gpr, index: Gpr, scaled: bool) -> u32 {
        let dst = u32::from(dst.index());
        let base = u32::from(base.index());
        let index = u32::from(index.index());
        let scaled = u32::from(scaled);
        match self {
            Self::Byte => enc::ldrb_reg(dst, base, index, 3, scaled),
            Self::Word => enc::ldrh_reg(dst, base, index, 3, scaled),
            Self::Dword => enc::ldr_reg(0, dst, base, index, 3, scaled),
            Self::Qword => enc::ldr_reg(1, dst, base, index, 3, scaled),
        }
    }

    pub(super) fn store_scaled(self, value: StoreOperand, base: Gpr, offset: u16) -> u32 {
        let value = u32::from(value.index());
        let base = u32::from(base.index());
        let offset = u32::from(offset);
        match self {
            Self::Byte => enc::strb_uoff(value, base, offset),
            Self::Word => enc::strh_uoff(value, base, offset),
            Self::Dword => enc::str_uoff(0, value, base, offset),
            Self::Qword => enc::str_uoff(1, value, base, offset),
        }
    }

    pub(super) fn store_unscaled(self, value: StoreOperand, base: Gpr, offset: i16) -> u32 {
        let value = u32::from(value.index());
        let base = u32::from(base.index());
        let offset = i32::from(offset);
        match self {
            Self::Byte => enc::sturb(value, base, offset),
            Self::Word => enc::sturh(value, base, offset),
            Self::Dword => enc::stur(0, value, base, offset),
            Self::Qword => enc::stur(1, value, base, offset),
        }
    }

    pub(super) fn store_register(
        self,
        value: StoreOperand,
        base: Gpr,
        index: Gpr,
        scaled: bool,
    ) -> u32 {
        let value = u32::from(value.index());
        let base = u32::from(base.index());
        let index = u32::from(index.index());
        let scaled = u32::from(scaled);
        match self {
            Self::Byte => enc::strb_reg(value, base, index, 3, scaled),
            Self::Word => enc::strh_reg(value, base, index, 3, scaled),
            Self::Dword => enc::str_reg(0, value, base, index, 3, scaled),
            Self::Qword => enc::str_reg(1, value, base, index, 3, scaled),
        }
    }
}
