use aarch64_ir::{
    AccessSize, Alignment, AtomicCompareExchangeMemOperands, AtomicCompareExchangePairMemOperands,
    FaultMode, MemoryAccess, MemoryId, MemoryOffset, MemoryOperand, MemoryOrder, RestartMode,
    Shift, ShiftType, StateSlot, Type, ValueId, VectorElementMemory, VectorLane,
};
use iced_x86::{CodeSize, EncodingKind, Instruction, Mnemonic, OpKind, Register};

use crate::gpr::GprView;
use crate::vector::VectorView;
use crate::{BinarySem, LiftError};

use super::context::LiftCtx;

#[derive(Copy, Clone)]
pub(super) struct MemoryValue {
    address: AddressMode,
    ty: Type,
}

#[derive(Copy, Clone)]
pub(super) struct AddressMode {
    pub(super) base: ValueId,
    pub(super) index: ValueId,
    pub(super) operand: MemoryOperand,
}

#[derive(Copy, Clone)]
pub(super) enum Destination {
    Gpr(GprView),
    Vector(VectorView),
    Memory(MemoryValue),
}

impl Destination {
    pub(super) const fn is_memory(self) -> bool {
        matches!(self, Self::Memory(_))
    }

    pub(super) const fn ty(self) -> Type {
        match self {
            Self::Gpr(view) => view.ty(),
            Self::Vector(_) => Type::V128,
            Self::Memory(memory) => memory.ty,
        }
    }

    pub(super) fn read(self, ctx: &mut LiftCtx<'_, '_>) -> Result<ValueId, LiftError> {
        match self {
            Self::Gpr(view) => ctx.state.read_gpr(ctx.block, ctx.source, view),
            Self::Vector(view) => ctx.state.read_vector(ctx.block, view),
            Self::Memory(memory) => Ok(ctx.block.load_mem(
                ctx.source,
                memory.address.base,
                memory.address.index,
                memory.ty,
                memory.address.operand,
            )?),
        }
    }

    pub(super) fn write(self, ctx: &mut LiftCtx<'_, '_>, value: ValueId) -> Result<(), LiftError> {
        match self {
            Self::Gpr(view) => ctx.state.write_gpr(ctx.block, ctx.source, view, value),
            Self::Vector(view) => ctx.write_vector(view, value),
            Self::Memory(memory) => {
                ctx.block.store_mem(
                    ctx.source,
                    value,
                    memory.address.base,
                    memory.address.index,
                    memory.address.operand,
                )?;
                Ok(())
            }
        }
    }

    pub(super) fn write_if(
        self,
        ctx: &mut LiftCtx<'_, '_>,
        condition: ValueId,
        value: ValueId,
    ) -> Result<(), LiftError> {
        match self {
            Self::Gpr(view) => ctx
                .state
                .write_gpr_if(ctx.block, ctx.source, view, condition, value),
            Self::Vector(view) => {
                let previous = ctx.state.read_vector(ctx.block, view)?;
                let value = ctx
                    .block
                    .select(ctx.source, condition, value, previous, Type::V128)?;
                ctx.write_vector(view, value)
            }
            Self::Memory(memory) => {
                ctx.block.store_mem_if(
                    ctx.source,
                    condition,
                    value,
                    memory.address.base,
                    memory.address.index,
                    memory.address.operand,
                )?;
                Ok(())
            }
        }
    }

    /// Store a read-modify-write result. Memory destinations always write back:
    /// x86 performs the architectural RMW access even when the shift or rotate
    /// count is zero, so a conditional store would skip fault and dirty-bit
    /// side effects real hardware produces.
    pub(super) fn write_rmw(
        self,
        ctx: &mut LiftCtx<'_, '_>,
        result: ValueId,
    ) -> Result<(), LiftError> {
        self.write(ctx, result)
    }

    pub(super) fn atomic(
        self,
        ctx: &mut LiftCtx<'_, '_>,
        operation: BinarySem,
        value: ValueId,
    ) -> Result<ValueId, LiftError> {
        let Self::Memory(memory) = self else {
            return ctx.unsupported();
        };
        let old = match operation {
            BinarySem::Add | BinarySem::Adc => ctx.block.atomic_add_mem(
                ctx.source,
                value,
                memory.address.base,
                memory.address.index,
                memory.ty,
                memory.address.operand,
            )?,
            BinarySem::Sub | BinarySem::Sbb => ctx.block.atomic_sub_mem(
                ctx.source,
                value,
                memory.address.base,
                memory.address.index,
                memory.ty,
                memory.address.operand,
            )?,
            BinarySem::And => ctx.block.atomic_and_mem(
                ctx.source,
                value,
                memory.address.base,
                memory.address.index,
                memory.ty,
                memory.address.operand,
            )?,
            BinarySem::Or => ctx.block.atomic_or_mem(
                ctx.source,
                value,
                memory.address.base,
                memory.address.index,
                memory.ty,
                memory.address.operand,
            )?,
            BinarySem::Xor => ctx.block.atomic_xor_mem(
                ctx.source,
                value,
                memory.address.base,
                memory.address.index,
                memory.ty,
                memory.address.operand,
            )?,
            BinarySem::Cmp | BinarySem::Test => return ctx.unsupported(),
        };
        Ok(old)
    }

    pub(super) fn atomic_neg(self, ctx: &mut LiftCtx<'_, '_>) -> Result<ValueId, LiftError> {
        let Self::Memory(memory) = self else {
            return ctx.unsupported();
        };
        ctx.block
            .atomic_neg_mem(
                ctx.source,
                memory.address.base,
                memory.address.index,
                memory.ty,
                memory.address.operand,
            )
            .map_err(Into::into)
    }

    pub(super) fn compare_exchange(
        self,
        ctx: &mut LiftCtx<'_, '_>,
        expected: ValueId,
        replacement: ValueId,
    ) -> Result<ValueId, LiftError> {
        let Self::Memory(memory) = self else {
            return ctx.unsupported();
        };
        ctx.block
            .atomic_compare_exchange_mem(
                ctx.source,
                AtomicCompareExchangeMemOperands {
                    expected,
                    replacement,
                    base: memory.address.base,
                    index: memory.address.index,
                },
                memory.ty,
                memory.address.operand,
            )
            .map_err(Into::into)
    }

    pub(super) fn compare_exchange_pair(
        self,
        ctx: &mut LiftCtx<'_, '_>,
        expected: [ValueId; 2],
        replacement: [ValueId; 2],
    ) -> Result<[ValueId; 2], LiftError> {
        let Self::Memory(memory) = self else {
            return ctx.unsupported();
        };
        let results = ctx.block.atomic_compare_exchange_pair_mem(
            ctx.source,
            AtomicCompareExchangePairMemOperands {
                expected_low: expected[0],
                expected_high: expected[1],
                replacement_low: replacement[0],
                replacement_high: replacement[1],
                base: memory.address.base,
                index: memory.address.index,
            },
            memory.address.operand,
        )?;
        Ok(results.into_array())
    }

    pub(super) fn exchange(
        self,
        ctx: &mut LiftCtx<'_, '_>,
        value: ValueId,
    ) -> Result<ValueId, LiftError> {
        let Self::Memory(memory) = self else {
            return ctx.unsupported();
        };
        ctx.block
            .atomic_exchange_mem(
                ctx.source,
                value,
                memory.address.base,
                memory.address.index,
                memory.ty,
                memory.address.operand,
            )
            .map_err(Into::into)
    }
}

impl LiftCtx<'_, '_> {
    pub(super) fn guest_address_as(
        &mut self,
        address: u64,
        ty: Type,
    ) -> Result<ValueId, LiftError> {
        let address = self.block.guest_address(self.source, address)?;
        match ty {
            Type::I64 => Ok(address),
            Type::I16 | Type::I32 => Ok(self.block.truncate(self.source, address, ty)?),
            _ => Err(LiftError::UnsupportedType(ty)),
        }
    }

    pub(super) fn check_simd_alignment(&mut self) -> Result<(), LiftError> {
        if !self.strict_simd_alignment {
            return Ok(());
        }
        let Some(log2) = simd_memory_alignment(self.inst) else {
            return Ok(());
        };
        let Some(operand) =
            (0..self.inst.op_count()).find(|&operand| self.inst.op_kind(operand) == OpKind::Memory)
        else {
            return Ok(());
        };
        let address = self.effective_address(operand)?;
        self.block
            .alignment_check(self.source, address, Alignment::Known(log2))
            .map_err(Into::into)
    }

    pub(super) fn read_operand(&mut self, operand: u32, ty: Type) -> Result<ValueId, LiftError> {
        match self.inst.op_kind(operand) {
            OpKind::Register => {
                if ty == Type::V128 {
                    let view = self.vector_view(operand)?;
                    self.state.read_vector(self.block, view)
                } else {
                    let view = self.register_view(operand)?;
                    if view.ty() != ty {
                        return self.unsupported_operand(operand);
                    }
                    self.state.read_gpr(self.block, self.source, view)
                }
            }
            OpKind::Memory => {
                let memory = self.memory_value_unchecked(operand)?;
                let vector_load = ty == Type::V128
                    && matches!(
                        memory.ty,
                        Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::V128
                    );
                let float_load = matches!(
                    (ty, memory.ty),
                    (Type::F32, Type::I32) | (Type::F64, Type::I64)
                );
                if memory.ty != ty && !vector_load && !float_load {
                    return self.unsupported_operand(operand);
                }
                Ok(self.block.load_mem(
                    self.source,
                    memory.address.base,
                    memory.address.index,
                    ty,
                    memory.address.operand,
                )?)
            }
            kind if is_immediate(kind) => {
                Ok(self
                    .block
                    .immediate(self.source, ty, self.inst.immediate(operand))?)
            }
            _ => self.unsupported_operand(operand),
        }
    }

    pub(super) fn read_vector_element(
        &mut self,
        operand: u32,
        vector: ValueId,
        lane: VectorLane,
    ) -> Result<Option<ValueId>, LiftError> {
        if self.order != MemoryOrder::Relaxed || self.inst.op_kind(operand) != OpKind::Memory {
            return Ok(None);
        }
        let memory = self.memory_value(operand)?;
        if memory.ty.bit_width() != Some(8_u16 << lane.element().log2_bytes()) {
            return Ok(None);
        }
        let access = VectorElementMemory::new(memory.address.operand, lane);
        self.block
            .load_vector_element(
                self.source,
                vector,
                memory.address.base,
                memory.address.index,
                Type::V128,
                access,
            )
            .map(Some)
            .map_err(Into::into)
    }

    pub(super) fn destination(&mut self, operand: u32) -> Result<Destination, LiftError> {
        match self.inst.op_kind(operand) {
            OpKind::Register => {
                let reg = self.inst.op_register(operand);
                if let Some(view) = GprView::from_register(self.mode, reg) {
                    Ok(Destination::Gpr(view))
                } else if let Some(view) = VectorView::from_register(self.mode, reg) {
                    Ok(Destination::Vector(view))
                } else {
                    self.unsupported_operand(operand)
                }
            }
            OpKind::Memory => Ok(Destination::Memory(self.memory_value_unchecked(operand)?)),
            _ => self.unsupported_operand(operand),
        }
    }

    pub(super) fn operand_type(&self, operand: u32) -> Result<Type, LiftError> {
        match self.inst.op_kind(operand) {
            OpKind::Register => {
                let reg = self.inst.op_register(operand);
                if let Some(view) = GprView::from_register(self.mode, reg) {
                    Ok(view.ty())
                } else if VectorView::from_register(self.mode, reg).is_some() {
                    Ok(Type::V128)
                } else {
                    self.unsupported_operand(operand)
                }
            }
            OpKind::Memory => self.memory_type().ok_or(LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand,
            }),
            _ => self.unsupported_operand(operand),
        }
    }

    pub(super) fn effective_offset(&mut self, operand: u32) -> Result<(ValueId, Type), LiftError> {
        self.effective_offset_as(operand, None)
    }

    pub(super) fn effective_offset_as(
        &mut self,
        operand: u32,
        preferred: Option<Type>,
    ) -> Result<(ValueId, Type), LiftError> {
        if self.inst.op_kind(operand) == OpKind::MemorySegRDI {
            let register = match self.mode {
                aarch64_ir::GuestMode::X86 => Register::EDI,
                aarch64_ir::GuestMode::X86_64 => Register::RDI,
            };
            let view = GprView::from_register(self.mode, register)
                .unwrap_or_else(|| unreachable!("RDI view exists in both guest modes"));
            let value = self.state.read_gpr(self.block, self.source, view)?;
            return Ok((value, view.ty()));
        }
        if self.inst.op_kind(operand) != OpKind::Memory || self.inst.vsib().is_some() {
            return self.unsupported_operand(operand);
        }
        let address_ty = self.address_int_type(operand)?;
        let ty = match (address_ty, preferred) {
            (Type::I64, Some(Type::I32)) => Type::I32,
            (_, Some(preferred)) if preferred != address_ty => {
                return Err(LiftError::UnsupportedType(preferred));
            }
            _ => address_ty,
        };
        if self.inst.is_ip_rel_memory_operand() {
            let value = self.guest_address_as(self.inst.ip_rel_memory_address(), ty)?;
            return Ok((value, ty));
        }

        let mut value = None;
        let base = self.inst.memory_base();
        if !matches!(base, Register::None | Register::EIP | Register::RIP) {
            let view =
                GprView::from_register(self.mode, base).ok_or(LiftError::UnsupportedOperand {
                    ip: self.inst.ip(),
                    operand,
                })?;
            let component = self.state.read_gpr(self.block, self.source, view)?;
            value = Some(match (view.ty(), ty) {
                (actual, expected) if actual == expected => component,
                (Type::I64, Type::I32) => self.block.truncate(self.source, component, Type::I32)?,
                _ => return self.unsupported_operand(operand),
            });
        }

        let mut displacement = address_constant(self.inst.memory_displacement64(), ty);
        let index = self.inst.memory_index();
        if index != Register::None {
            let view =
                GprView::from_register(self.mode, index).ok_or(LiftError::UnsupportedOperand {
                    ip: self.inst.ip(),
                    operand,
                })?;
            let index_value = self.state.read_gpr(self.block, self.source, view)?;
            let index_value = match (view.ty(), ty) {
                (actual, expected) if actual == expected => index_value,
                (Type::I64, Type::I32) => {
                    self.block.truncate(self.source, index_value, Type::I32)?
                }
                _ => return self.unsupported_operand(operand),
            };
            let scale = self.inst.memory_index_scale();
            if !matches!(scale, 1 | 2 | 4 | 8) {
                return self.unsupported_operand(operand);
            }
            if ty == Type::I64
                && let Some(base) = value
                && displacement != 0
            {
                let signed_displacement = displacement as i64;
                if (signed_displacement < -256 || signed_displacement > 4095 * 16)
                    && is_addsub_immediate(signed_displacement)
                {
                    let offset = self.block.immediate(self.source, ty, displacement)?;
                    value = Some(self.block.add(self.source, base, offset, ty)?);
                    displacement = 0;
                }
            }
            value = Some(match (value, scale) {
                (Some(base), 1) => self.block.add(self.source, base, index_value, ty)?,
                (Some(base), _) => {
                    let shift = Shift::new(ShiftType::Lsl, scale.trailing_zeros() as u8)
                        .unwrap_or_else(|| unreachable!("x86 address scales fit AArch64 shifts"));
                    self.block
                        .add_shift(self.source, base, index_value, ty, shift)?
                }
                (None, 1) => index_value,
                (None, _) => {
                    if displacement != 0 {
                        let base = self.block.immediate(self.source, ty, displacement)?;
                        displacement = 0;
                        let shift = Shift::new(ShiftType::Lsl, scale.trailing_zeros() as u8)
                            .unwrap_or_else(|| {
                                unreachable!("x86 address scales fit AArch64 shifts")
                            });
                        self.block
                            .add_shift(self.source, base, index_value, ty, shift)?
                    } else {
                        let count = self.block.immediate(
                            self.source,
                            Type::I8,
                            scale.trailing_zeros() as u64,
                        )?;
                        self.block.shift_left(self.source, index_value, count, ty)?
                    }
                }
            });
        }

        if displacement != 0 || value.is_none() {
            let displacement = self.block.immediate(self.source, ty, displacement)?;
            value = Some(match value {
                Some(current) => self.block.add(self.source, current, displacement, ty)?,
                None => displacement,
            });
        }
        Ok((
            value.unwrap_or_else(|| unreachable!("effective address has a component")),
            ty,
        ))
    }

    pub(super) fn effective_address(&mut self, operand: u32) -> Result<ValueId, LiftError> {
        let (offset, int_ty) = self.effective_offset(operand)?;
        self.segment_address(offset, int_ty)
    }

    pub(super) fn offset_address(
        &mut self,
        address: ValueId,
        offset: u64,
    ) -> Result<ValueId, LiftError> {
        let ty = self
            .block
            .value_type(address)
            .ok_or(LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand: 0,
            })?;
        let int_ty = match ty {
            Type::Address32 => Type::I32,
            Type::Address64 => Type::I64,
            Type::I32 | Type::I64 => ty,
            _ => return Err(LiftError::UnsupportedType(ty)),
        };
        let offset = self.block.immediate(self.source, int_ty, offset)?;
        if ty.is_address() {
            self.block
                .address_add(self.source, address, offset, ty)
                .map_err(Into::into)
        } else {
            self.block
                .add(self.source, address, offset, ty)
                .map_err(Into::into)
        }
    }

    pub(super) fn gather_address(
        &mut self,
        operand: u32,
        index: ValueId,
        index_ty: Type,
        size: AccessSize,
    ) -> Result<AddressMode, LiftError> {
        if self.inst.op_kind(operand) != OpKind::Memory || self.inst.vsib().is_none() {
            return self.unsupported_operand(operand);
        }
        let int_ty = self.gather_address_type(operand)?;
        let narrow_index = index;
        let index = match (
            index_ty.bit_width().unwrap_or(0),
            int_ty.bit_width().unwrap_or(0),
        ) {
            (from, to) if from == to => index,
            (from, to) if from < to => self.block.sign_extend(self.source, index, int_ty)?,
            (from, to) if from > to => self.block.truncate(self.source, index, int_ty)?,
            _ => return self.unsupported_operand(operand),
        };
        let scale = self.inst.memory_index_scale();
        if !matches!(scale, 1 | 2 | 4 | 8) {
            return self.unsupported_operand(operand);
        }
        let base = self.inst.memory_base();
        if int_ty == Type::I64
            && !matches!(self.inst.memory_segment(), Register::FS | Register::GS)
            && !matches!(base, Register::None | Register::EIP | Register::RIP)
            && self.inst.memory_displacement64() == 0
            && (scale == 1 || scale == u32::from(size.bytes()))
        {
            let view =
                GprView::from_register(self.mode, base).ok_or(LiftError::UnsupportedOperand {
                    ip: self.inst.ip(),
                    operand,
                })?;
            if view.ty() == int_ty {
                let base = self.state.read_gpr(self.block, self.source, view)?;
                let access = MemoryAccess::temporal(
                    size,
                    Alignment::Unknown,
                    self.memory_order_for_operand(),
                    FaultMode::Guest,
                    RestartMode::Source,
                )?;
                let access = self.block.add_memory(access)?;
                let (index, offset) = if index_ty == Type::I32 {
                    (
                        narrow_index,
                        MemoryOffset::RegisterSigned32 { scaled: scale != 1 },
                    )
                } else {
                    (index, MemoryOffset::Register { scaled: scale != 1 })
                };
                return Ok(AddressMode {
                    base,
                    index,
                    operand: MemoryOperand::new(access, offset),
                });
            }
        }
        let index = if scale == 1 {
            index
        } else {
            let count =
                self.block
                    .immediate(self.source, Type::I8, scale.trailing_zeros() as u64)?;
            self.block.shift_left(self.source, index, count, int_ty)?
        };

        let mut offset = index;
        if !matches!(base, Register::None | Register::EIP | Register::RIP) {
            let view =
                GprView::from_register(self.mode, base).ok_or(LiftError::UnsupportedOperand {
                    ip: self.inst.ip(),
                    operand,
                })?;
            if view.ty() != int_ty {
                return self.unsupported_operand(operand);
            }
            let base = self.state.read_gpr(self.block, self.source, view)?;
            offset = self.block.add(self.source, base, offset, int_ty)?;
        }
        let displacement = address_constant(self.inst.memory_displacement64(), int_ty);
        if displacement != 0 {
            let displacement = self.block.immediate(self.source, int_ty, displacement)?;
            offset = self.block.add(self.source, offset, displacement, int_ty)?;
        }
        let address = self.segment_address(offset, int_ty)?;
        self.temporal_address_mode(address, size)
    }

    pub(super) fn segment_address(
        &mut self,
        offset: ValueId,
        int_ty: Type,
    ) -> Result<ValueId, LiftError> {
        match self.inst.memory_segment() {
            segment @ (Register::FS | Register::GS) => {
                let (slot, base_ty, offset_ty) = match (segment, self.mode) {
                    (Register::FS, aarch64_ir::GuestMode::X86) => {
                        (StateSlot::FsBase, Type::Address32, Type::I32)
                    }
                    (Register::GS, aarch64_ir::GuestMode::X86) => {
                        (StateSlot::GsBase, Type::Address32, Type::I32)
                    }
                    (Register::FS, aarch64_ir::GuestMode::X86_64) => {
                        (StateSlot::FsBase, Type::Address64, Type::I64)
                    }
                    (Register::GS, aarch64_ir::GuestMode::X86_64) => {
                        (StateSlot::GsBase, Type::Address64, Type::I64)
                    }
                    _ => unreachable!(),
                };
                let offset = self.resize(offset, int_ty, offset_ty)?;
                let base = self
                    .state
                    .segment_base(self.block, self.source, slot, base_ty)?;
                Ok(self.block.address_add(self.source, base, offset, base_ty)?)
            }
            _ => Ok(offset),
        }
    }

    fn gather_address_type(&self, operand: u32) -> Result<Type, LiftError> {
        let base = self.inst.memory_base();
        if !matches!(base, Register::None | Register::EIP | Register::RIP) {
            return GprView::from_register(self.mode, base)
                .map(GprView::ty)
                .ok_or(LiftError::UnsupportedOperand {
                    ip: self.inst.ip(),
                    operand,
                });
        }
        match self.inst.code_size() {
            CodeSize::Code32 => Ok(Type::I32),
            CodeSize::Code64 => Ok(Type::I64),
            _ => self.unsupported_operand(operand),
        }
    }

    pub(super) fn exit_address(&mut self, operand: u32) -> Result<ValueId, LiftError> {
        let address = self.effective_address(operand)?;
        match self.inst.memory_segment() {
            Register::FS | Register::GS => Ok(address),
            _ => {
                let ty = self.address_int_type(operand)?;
                Ok(self
                    .block
                    .int_to_address(self.source, address, address_type(ty))?)
            }
        }
    }

    #[inline(always)]
    pub(super) fn register_view(&self, operand: u32) -> Result<GprView, LiftError> {
        if self.inst.op_kind(operand) != OpKind::Register {
            return self.unsupported_operand(operand);
        }
        GprView::from_register(self.mode, self.inst.op_register(operand)).ok_or(
            LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand,
            },
        )
    }

    pub(super) fn vector_view(&self, operand: u32) -> Result<VectorView, LiftError> {
        if self.inst.op_kind(operand) != OpKind::Register {
            return self.unsupported_operand(operand);
        }
        VectorView::from_register(self.mode, self.inst.op_register(operand)).ok_or(
            LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand,
            },
        )
    }

    fn memory_value(&mut self, operand: u32) -> Result<MemoryValue, LiftError> {
        if self.inst.op_kind(operand) != OpKind::Memory {
            return self.unsupported_operand(operand);
        }
        self.memory_value_unchecked(operand)
    }

    pub(super) fn memory_order_for_operand(&self) -> MemoryOrder {
        if self.relax_stack_memory && self.order == MemoryOrder::AcqRel {
            let segment = self.inst.memory_segment();
            if matches!(segment, Register::FS | Register::GS) {
                if self.software_interrupt_abi == super::SoftwareInterruptAbi::Windows
                    && self.is_private_windows_teb_slot(segment)
                {
                    return MemoryOrder::Relaxed;
                }
                if self.software_interrupt_abi == super::SoftwareInterruptAbi::Linux
                    && self.is_private_linux_tcb_slot(segment)
                {
                    return MemoryOrder::Relaxed;
                }
                return self.order;
            }
            let base = self.inst.memory_base();
            if matches!(base, Register::RSP | Register::ESP)
                || GprView::from_register(self.mode, base)
                    .is_some_and(|view| self.state.is_stack_derived(view.index()))
            {
                return MemoryOrder::Relaxed;
            }
        }
        self.order
    }

    fn is_private_linux_tcb_slot(&self, segment: Register) -> bool {
        if self.mode != aarch64_ir::GuestMode::X86_64
            || segment != Register::FS
            || self.inst.has_lock_prefix()
            || self.inst.memory_base() != Register::None
            || self.inst.memory_index() != Register::None
        {
            return false;
        }
        let size = self.inst.memory_size().size() as u64;
        if size == 0 {
            return false;
        }
        let start = self.inst.memory_displacement64();
        let Some(end) = start.checked_add(size) else {
            return false;
        };
        end <= 0x08 || (start >= 0x28 && end <= 0x38)
    }

    fn is_private_windows_teb_slot(&self, segment: Register) -> bool {
        if self.inst.has_lock_prefix()
            || self.inst.memory_base() != Register::None
            || self.inst.memory_index() != Register::None
        {
            return false;
        }
        let size = self.inst.memory_size().size() as u64;
        if size == 0 {
            return false;
        }
        let start = self.inst.memory_displacement64();
        let Some(end) = start.checked_add(size) else {
            return false;
        };
        match (self.mode, segment) {
            (aarch64_ir::GuestMode::X86_64, Register::GS) => {
                end <= 0x38
                    || (start >= 0x40 && end <= 0x50)
                    || (start >= 0x58 && end <= 0x6c)
                    || (start >= 0x1480 && end <= 0x1680)
                    || (start >= 0x1780 && end <= 0x1788)
            }
            (aarch64_ir::GuestMode::X86, Register::FS) => {
                end <= 0x1c
                    || (start >= 0x20 && end <= 0x28)
                    || (start >= 0x2c && end <= 0x38)
                    || (start >= 0x0e10 && end <= 0x0f10)
                    || (start >= 0x0f94 && end <= 0x0f98)
            }
            _ => false,
        }
    }

    fn memory_value_unchecked(&mut self, operand: u32) -> Result<MemoryValue, LiftError> {
        let Some((ty, size)) = self.memory_type_and_size() else {
            return self.unsupported_operand(operand);
        };
        let order = self.memory_order_for_operand();
        let access = MemoryAccess::temporal(
            size,
            Alignment::Unknown,
            order,
            FaultMode::Guest,
            RestartMode::Source,
        )?;
        let address = if self.inst.mnemonic() == Mnemonic::Cmpxchg16b {
            // This alignment requirement applies independently of the SIMD policy.
            let address = self.effective_address(operand)?;
            self.block
                .alignment_check(self.source, address, Alignment::Known(4))?;
            self.select_address_mode(address, access)?
        } else if let Some(address) = self.direct_address_mode(operand, access)? {
            address
        } else {
            let address = self.effective_address(operand)?;
            self.select_address_mode(address, access)?
        };
        Ok(MemoryValue { address, ty })
    }

    fn direct_address_mode(
        &mut self,
        operand: u32,
        access: MemoryAccess,
    ) -> Result<Option<AddressMode>, LiftError> {
        let segment = self.inst.memory_segment();
        if matches!(segment, Register::FS | Register::GS) {
            if self.mode == aarch64_ir::GuestMode::X86_64
                && self.inst.memory_base() == Register::None
                && self.inst.memory_index() == Register::None
                && self.address_int_type(operand)? == Type::I64
            {
                let displacement = self.inst.memory_displacement64() as i64;
                if let Some(offset) = memory_offset(displacement, access.size()) {
                    let slot = if segment == Register::FS {
                        StateSlot::FsBase
                    } else {
                        StateSlot::GsBase
                    };
                    let base = self.state.segment_base(
                        self.block,
                        self.source,
                        slot,
                        Type::Address64,
                    )?;
                    let access = self.block.add_memory(access)?;
                    return Ok(Some(AddressMode {
                        base,
                        index: base,
                        operand: MemoryOperand::new(access, offset),
                    }));
                }
            }
            return Ok(None);
        }
        let base = self.inst.memory_base();
        if matches!(base, Register::None | Register::EIP | Register::RIP) {
            return Ok(None);
        }
        let view =
            GprView::from_register(self.mode, base).ok_or(LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand,
            })?;
        if view.ty() != Type::I64 {
            return Ok(None);
        }
        let displacement = self.inst.memory_displacement64() as i64;
        let index = self.inst.memory_index();
        if index != Register::None {
            let index_view =
                GprView::from_register(self.mode, index).ok_or(LiftError::UnsupportedOperand {
                    ip: self.inst.ip(),
                    operand,
                })?;
            if index_view.ty() != Type::I64 {
                return Ok(None);
            }
            let scale = self.inst.memory_index_scale();
            if !matches!(scale, 1 | 2 | 4 | 8) {
                return Ok(None);
            }
            let base = self.state.read_gpr(self.block, self.source, view)?;
            let index = self.state.read_gpr(self.block, self.source, index_view)?;
            if displacement == 0 && (scale == 1 || scale == u32::from(access.size().bytes())) {
                if access.order() == MemoryOrder::AcqRel && access.size() != AccessSize::Vec128 {
                    let sum = self
                        .state
                        .sib_address(self.block, self.source, base, index, scale)?;
                    let access = self.block.add_memory(access)?;
                    return Ok(Some(AddressMode {
                        base: sum,
                        index: sum,
                        operand: MemoryOperand::new(access, MemoryOffset::Base),
                    }));
                }
                let access = self.block.add_memory(access)?;
                return Ok(Some(AddressMode {
                    base,
                    index,
                    operand: MemoryOperand::new(
                        access,
                        MemoryOffset::Register { scaled: scale != 1 },
                    ),
                }));
            }
            let Some(offset) = memory_offset(displacement, access.size()) else {
                if (scale == 1 || scale == u32::from(access.size().bytes()))
                    && is_addsub_immediate(displacement)
                {
                    let offset = self
                        .block
                        .immediate(self.source, Type::I64, displacement as u64)?;
                    let base = self.block.add(self.source, base, offset, Type::I64)?;
                    let access = self.block.add_memory(access)?;
                    return Ok(Some(AddressMode {
                        base,
                        index,
                        operand: MemoryOperand::new(
                            access,
                            MemoryOffset::Register { scaled: scale != 1 },
                        ),
                    }));
                }
                return Ok(None);
            };
            let base = self
                .state
                .sib_address(self.block, self.source, base, index, scale)?;
            let access = self.block.add_memory(access)?;
            return Ok(Some(AddressMode {
                base,
                index: base,
                operand: MemoryOperand::new(access, offset),
            }));
        }
        let Some(offset) = memory_offset(displacement, access.size()) else {
            return Ok(None);
        };
        let base = self.state.read_gpr(self.block, self.source, view)?;
        let access = self.block.add_memory(access)?;
        Ok(Some(AddressMode {
            base,
            index: base,
            operand: MemoryOperand::new(access, offset),
        }))
    }

    pub(super) fn temporal_address_mode(
        &mut self,
        address: ValueId,
        size: AccessSize,
    ) -> Result<AddressMode, LiftError> {
        let access = MemoryAccess::temporal(
            size,
            Alignment::Unknown,
            self.order,
            FaultMode::Guest,
            RestartMode::Source,
        )?;
        self.select_address_mode(address, access)
    }

    pub(super) fn non_temporal_address_mode(
        &mut self,
        address: ValueId,
        size: AccessSize,
    ) -> Result<AddressMode, LiftError> {
        let access = MemoryAccess::non_temporal(
            size,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            FaultMode::Guest,
            RestartMode::Source,
        )?;
        self.select_address_mode(address, access)
    }

    fn select_address_mode(
        &mut self,
        address: ValueId,
        access: MemoryAccess,
    ) -> Result<AddressMode, LiftError> {
        let (base, index, offset) = self.block.select_memory(address, access);
        let access = self.block.add_memory(access)?;
        Ok(AddressMode {
            base,
            index,
            operand: MemoryOperand::new(access, offset),
        })
    }

    pub(super) fn memory_access(&mut self, size: AccessSize) -> Result<MemoryId, LiftError> {
        let access = MemoryAccess::temporal(
            size,
            Alignment::Unknown,
            self.order,
            FaultMode::Guest,
            RestartMode::Source,
        )?;
        self.block.add_memory(access).map_err(Into::into)
    }

    fn address_int_type(&self, operand: u32) -> Result<Type, LiftError> {
        let register_size = |reg| -> Result<u32, LiftError> {
            if reg == Register::None {
                return Ok(0);
            }
            if matches!(reg, Register::EIP | Register::RIP) {
                return Ok(reg.size() as u32);
            }
            GprView::from_register(self.mode, reg)
                .map(|view| view.ty().bit_width().unwrap_or(0) as u32 / 8)
                .ok_or(LiftError::UnsupportedOperand {
                    ip: self.inst.ip(),
                    operand,
                })
        };

        let base = register_size(self.inst.memory_base())?;
        let index = register_size(self.inst.memory_index())?;
        if base != 0 && index != 0 && base != index {
            return self.unsupported_operand(operand);
        }
        let bytes = if base != 0 {
            base
        } else if index != 0 {
            index
        } else if self.inst.memory_displ_size() >= 2 {
            self.inst.memory_displ_size()
        } else {
            match self.inst.code_size() {
                CodeSize::Code32 => 4,
                CodeSize::Code64 => 8,
                _ => return self.unsupported_operand(operand),
            }
        };
        match bytes {
            4 => Ok(Type::I32),
            8 => Ok(Type::I64),
            _ => self.unsupported_operand(operand),
        }
    }

    fn memory_type(&self) -> Option<Type> {
        self.memory_type_and_size().map(|(ty, _)| ty)
    }

    fn memory_type_and_size(&self) -> Option<(Type, AccessSize)> {
        Some(match self.inst.memory_size().size() {
            1 => (Type::I8, AccessSize::Byte),
            2 => (Type::I16, AccessSize::Word),
            4 => (Type::I32, AccessSize::Dword),
            8 => (Type::I64, AccessSize::Qword),
            16 => (Type::V128, AccessSize::Vec128),
            _ => return None,
        })
    }

    pub(super) fn resize(
        &mut self,
        value: ValueId,
        from: Type,
        to: Type,
    ) -> Result<ValueId, LiftError> {
        Ok(match (from.bit_width(), to.bit_width()) {
            (Some(from_width), Some(to_width)) if from_width == to_width => value,
            (Some(from_width), Some(to_width)) if from_width < to_width => {
                self.block.zero_extend(self.source, value, to)?
            }
            (Some(from_width), Some(to_width)) if from_width > to_width => {
                self.block.truncate(self.source, value, to)?
            }
            _ => unreachable!("integer operand widths are statically known"),
        })
    }
}

fn simd_memory_alignment(inst: &Instruction) -> Option<u8> {
    let size = inst.memory_size().size();
    let explicitly_aligned = matches!(
        inst.mnemonic(),
        Mnemonic::Movaps
            | Mnemonic::Movapd
            | Mnemonic::Movdqa
            | Mnemonic::Vmovaps
            | Mnemonic::Vmovapd
            | Mnemonic::Vmovdqa
            | Mnemonic::Vmovdqa32
            | Mnemonic::Vmovdqa64
            | Mnemonic::Movntps
            | Mnemonic::Movntpd
            | Mnemonic::Movntdq
            | Mnemonic::Vmovntps
            | Mnemonic::Vmovntpd
            | Mnemonic::Vmovntdq
            | Mnemonic::Movntdqa
            | Mnemonic::Vmovntdqa
    );
    if explicitly_aligned {
        return match size {
            16 => Some(4),
            32 => Some(5),
            _ => None,
        };
    }

    let explicitly_unaligned = matches!(
        inst.mnemonic(),
        Mnemonic::Movups
            | Mnemonic::Movupd
            | Mnemonic::Movdqu
            | Mnemonic::Lddqu
            | Mnemonic::Movsldup
            | Mnemonic::Movshdup
    );
    let has_xmm_operand = (0..inst.op_count()).any(|operand| inst.op_register(operand).is_xmm());
    (inst.encoding() == EncodingKind::Legacy
        && size == 16
        && has_xmm_operand
        && !explicitly_unaligned)
        .then_some(4)
}

fn memory_offset(displacement: i64, size: AccessSize) -> Option<MemoryOffset> {
    if displacement == 0 {
        return Some(MemoryOffset::Base);
    }
    let bytes = i64::from(size.bytes());
    if displacement >= 0 && displacement % bytes == 0 {
        let scaled = displacement / bytes;
        if scaled <= 4_095 {
            return Some(MemoryOffset::Scaled(scaled as u16));
        }
    }
    i16::try_from(displacement)
        .ok()
        .filter(|offset| (-256..=255).contains(offset))
        .map(MemoryOffset::Unscaled)
}

pub(super) const fn address_type(ty: Type) -> Type {
    match ty {
        Type::I32 => Type::Address32,
        Type::I64 => Type::Address64,
        _ => unreachable!(),
    }
}

pub(super) const fn access_size(ty: Type) -> AccessSize {
    match ty {
        Type::I8 => AccessSize::Byte,
        Type::I16 => AccessSize::Word,
        Type::I32 => AccessSize::Dword,
        Type::I64 => AccessSize::Qword,
        _ => unreachable!(),
    }
}

pub(super) fn address_constant(value: u64, ty: Type) -> u64 {
    match ty {
        Type::I16 => value as u16 as u64,
        Type::I32 => value as u32 as u64,
        Type::I64 => value,
        _ => unreachable!("address integer type must be I16, I32, or I64"),
    }
}

fn is_addsub_immediate(value: i64) -> bool {
    let abs = value.unsigned_abs();
    abs != 0 && (abs <= 0xfff || (abs & 0xfff == 0 && (abs >> 12) <= 0xfff))
}

fn is_immediate(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Immediate8
            | OpKind::Immediate8_2nd
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64
    )
}
