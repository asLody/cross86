use aarch64_ir::{
    AccessSize, ElementSize, FlagMask, GuestMode, NzcvCondition, StateSlot, Type, VectorLane,
};
use iced_x86::{Code, OpKind, Register};

use crate::gpr::GprView;
use crate::{DescriptorTableSem, LiftError};

use super::super::context::LiftCtx;
use super::super::operand::{Destination, access_size};
use super::super::state::segment_slot;

const DIRECTION_STEP_FORWARD: u32 = 0x0804_0201;
const DIRECTION_STEP_BACKWARD: u32 = 0xf8fc_feff;

impl LiftCtx<'_, '_> {
    pub(super) const fn nop(&mut self) -> Result<(), LiftError> {
        Ok(())
    }

    pub(super) fn processor_yield(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        self.block.processor_yield(self.source).map_err(Into::into)
    }

    pub(super) fn umonitor(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        self.block.user_monitor(self.source).map_err(Into::into)
    }

    pub(super) fn umwait(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        self.validate_waitpkg_control()?;
        self.block.user_wait(self.source)?;
        self.clear_waitpkg_flags()
    }

    pub(super) fn tpause(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        self.validate_waitpkg_control()?;

        let low = self
            .state
            .read_gpr(self.block, self.source, self.gpr(Register::EAX)?)?;
        let high = self
            .state
            .read_gpr(self.block, self.source, self.gpr(Register::EDX)?)?;
        let low = self.block.zero_extend(self.source, low, Type::I64)?;
        let high = self.block.zero_extend(self.source, high, Type::I64)?;
        let shift = self.block.immediate(self.source, Type::I8, 32)?;
        let high = self.block.shift_left(self.source, high, shift, Type::I64)?;
        let deadline = self.block.or(self.source, low, high, Type::I64)?;
        self.block.wait_for_event_timeout(self.source, deadline)?;
        self.clear_waitpkg_flags()
    }

    fn validate_waitpkg_control(&mut self) -> Result<(), LiftError> {
        let view = self.register_view(0)?;
        let control = self.state.read_gpr(self.block, self.source, view)?;
        let one = self.block.immediate(self.source, Type::I8, 1)?;
        let reserved = self
            .block
            .shift_right(self.source, control, one, view.ty())?;
        let zero = self.block.immediate(self.source, view.ty(), 0)?;
        let invalid = self.icmp(reserved, zero, NzcvCondition::NotEqual)?;
        self.block.trap_if(
            self.source,
            invalid,
            aarch64_ir::TrapKind::GeneralProtection { error_code: 0 },
        )?;
        Ok(())
    }

    fn clear_waitpkg_flags(&mut self) -> Result<(), LiftError> {
        let zero = self.block.immediate(self.source, Type::I32, 0)?;
        let always = self.true_condition()?;
        self.write_rflags(zero, always, FlagMask::ARITHMETIC)
    }

    pub(super) fn read_shadow_stack_pointer(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let destination = self.register_view(0)?;
        let zero = self.block.immediate(self.source, destination.ty(), 0)?;
        self.state
            .write_gpr(self.block, self.source, destination, zero)
    }

    pub(super) fn store_descriptor_table(
        &mut self,
        semantic: DescriptorTableSem,
    ) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let (base_size, limit, base) = match semantic {
            // Keep descriptor tables in the conventional x86 kernel ranges.
            // Software probes use these values to distinguish a supported x86
            // environment from an all-zero stub.
            DescriptorTableSem::Gdt32 => (AccessSize::Dword, 0_u16, 0xfffe_0000_u64),
            DescriptorTableSem::Idt32 => (AccessSize::Dword, 0x0fff_u16, 0_u64),
            DescriptorTableSem::Gdt64 => (AccessSize::Qword, 0_u16, 0xffff_ffff_fffe_0000_u64),
            DescriptorTableSem::Idt64 => (AccessSize::Qword, 0x0fff_u16, 0xffff_fe00_0000_0000_u64),
        };
        let address = self.effective_address(0)?;
        let limit = self
            .block
            .immediate(self.source, Type::I16, u64::from(limit))?;
        let limit_address = self.temporal_address_mode(address, AccessSize::Word)?;
        self.block.store_mem(
            self.source,
            limit,
            limit_address.base,
            limit_address.index,
            limit_address.operand,
        )?;

        let base_address = self.offset_address(address, 2)?;
        let base_ty = match base_size {
            AccessSize::Dword => Type::I32,
            AccessSize::Qword => Type::I64,
            _ => return self.unsupported(),
        };
        let base = self.block.immediate(self.source, base_ty, base)?;
        let base_address = self.temporal_address_mode(base_address, base_size)?;
        self.block
            .store_mem(
                self.source,
                base,
                base_address.base,
                base_address.index,
                base_address.operand,
            )
            .map_err(Into::into)
    }

    pub(super) fn arpl(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        if self.mode != GuestMode::X86 {
            return self.unsupported();
        }

        let destination = match self.destination(0)? {
            Destination::Gpr(view) => Destination::Gpr(view.low16()),
            destination if destination.ty() == Type::I16 => destination,
            _ => return self.unsupported(),
        };
        let source_view = self.register_view(1)?.low16();
        let value = destination.read(self)?;
        let source = self.state.read_gpr(self.block, self.source, source_view)?;
        let rpl_mask = self.block.immediate(self.source, Type::I16, 3)?;
        let destination_rpl = self.block.and(self.source, value, rpl_mask, Type::I16)?;
        let source_rpl = self.block.and(self.source, source, rpl_mask, Type::I16)?;
        let changed = self.icmp(destination_rpl, source_rpl, NzcvCondition::CarryClear)?;
        let selector_mask = self.block.immediate(self.source, Type::I16, 0xfffc)?;
        let selector = self
            .block
            .and(self.source, value, selector_mask, Type::I16)?;
        let selector = self
            .block
            .or(self.source, selector, source_rpl, Type::I16)?;
        destination.write_if(self, changed, selector)?;

        let shift = self.block.immediate(self.source, Type::I8, 6)?;
        let zero_flag = self.block.zero_extend(self.source, changed, Type::I32)?;
        let zero_flag = self
            .block
            .shift_left(self.source, zero_flag, shift, Type::I32)?;
        let always = self.block.immediate(self.source, Type::I32, 1)?;
        self.write_rflags(zero_flag, always, FlagMask::ZF)
    }

    pub(super) fn bound(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        if self.mode != GuestMode::X86 {
            return self.unsupported();
        }

        let ty = self.operand_type(0)?;
        let packed_ty = match ty {
            Type::I16 => Type::I32,
            Type::I32 => Type::I64,
            _ => return self.unsupported(),
        };
        let value = self.read_operand(0, ty)?;
        let packed = self.read_operand(1, packed_ty)?;
        let lower = self.block.truncate(self.source, packed, ty)?;
        let shift = self.block.immediate(
            self.source,
            Type::I8,
            u64::from(ty.bit_width().unwrap_or(0)),
        )?;
        let upper = self
            .block
            .shift_right(self.source, packed, shift, packed_ty)?;
        let upper = self.block.truncate(self.source, upper, ty)?;
        let below = self.icmp(value, lower, NzcvCondition::Less)?;
        let above = self.icmp(value, upper, NzcvCondition::Greater)?;
        let outside = self.block.or(self.source, below, above, Type::I32)?;
        self.block
            .trap_if(self.source, outside, aarch64_ir::TrapKind::BoundRange)
            .map_err(Into::into)
    }

    pub(super) fn fence(&mut self, kind: aarch64_ir::FenceKind) -> Result<(), LiftError> {
        self.require_operands(0)?;
        self.block.fence(self.source, kind).map_err(Into::into)
    }

    pub(super) fn prefetch(&mut self, kind: aarch64_ir::PrefetchKind) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let address = self.effective_address(0)?;
        self.block
            .prefetch(self.source, address, kind)
            .map_err(Into::into)
    }

    pub(super) fn cache_line(
        &mut self,
        operation: aarch64_ir::CacheLineOp,
    ) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let address = self.effective_address(0)?;
        let memory = self.memory_access(aarch64_ir::AccessSize::Byte)?;
        self.block
            .cache_line(
                self.source,
                address,
                aarch64_ir::CacheLineAccess::new(memory, operation),
            )
            .map_err(Into::into)
    }

    pub(super) fn read_timestamp(&mut self, kind: crate::TimestampSem) -> Result<(), LiftError> {
        let order = match kind {
            crate::TimestampSem::Counter => aarch64_ir::TimestampOrder::Relaxed,
            crate::TimestampSem::CounterAux => aarch64_ir::TimestampOrder::PriorLoads,
        };
        let timestamp = self.block.read_timestamp(self.source, Type::I64, order)?;
        let count = self.block.immediate(self.source, Type::I8, 32)?;
        let high = self
            .block
            .shift_right(self.source, timestamp, count, Type::I64)?;
        let low = self.block.truncate(self.source, timestamp, Type::I32)?;
        let high = self.block.truncate(self.source, high, Type::I32)?;
        let eax = self.gpr(Register::EAX)?;
        let edx = self.gpr(Register::EDX)?;
        self.state.write_gpr(self.block, self.source, eax, low)?;
        self.state.write_gpr(self.block, self.source, edx, high)?;
        if kind == crate::TimestampSem::CounterAux {
            let processor_id =
                self.block
                    .immediate(self.source, Type::I32, u64::from(self.processor_id))?;
            let ecx = self.gpr(Register::ECX)?;
            self.state
                .write_gpr(self.block, self.source, ecx, processor_id)?;
        }
        Ok(())
    }

    pub(super) fn xgetbv(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let xcr0 = self.block.read_xcr0(self.source)?;
        let zero64 = self.block.immediate(self.source, Type::I64, 0)?;
        let unavailable = self.icmp(xcr0, zero64, NzcvCondition::Equal)?;
        self.block.trap_if(
            self.source,
            unavailable,
            aarch64_ir::TrapKind::InvalidOpcode,
        )?;

        // Only XCR0 is architecturally defined here. Invalid selectors raise
        // #GP after the OSXSAVE availability check and before result writes.
        let selector = self
            .state
            .read_gpr(self.block, self.source, self.gpr(Register::ECX)?)?;
        let zero = self.block.immediate(self.source, Type::I32, 0)?;
        let invalid = self.icmp(selector, zero, NzcvCondition::NotEqual)?;
        self.block.trap_if(
            self.source,
            invalid,
            aarch64_ir::TrapKind::GeneralProtection { error_code: 0 },
        )?;
        let count = self.block.immediate(self.source, Type::I8, 32)?;
        let high = self
            .block
            .shift_right(self.source, xcr0, count, Type::I64)?;
        let low = self.block.truncate(self.source, xcr0, Type::I32)?;
        let high = self.block.truncate(self.source, high, Type::I32)?;
        let eax = self.gpr(Register::EAX)?;
        let edx = self.gpr(Register::EDX)?;
        self.state.write_gpr(self.block, self.source, eax, low)?;
        self.state.write_gpr(self.block, self.source, edx, high)
    }

    pub(super) fn read_processor_id(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let dst = self.register_view(0)?;
        let value = self
            .block
            .immediate(self.source, dst.ty(), u64::from(self.processor_id))?;
        self.state.write_gpr(self.block, self.source, dst, value)
    }

    pub(super) fn xlat(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        if self.inst.code() != iced_x86::Code::Xlat_m8 {
            return self.unsupported();
        }

        let base_view = self.gpr(self.inst.memory_base())?;
        let index_view = self.gpr(Register::AL)?;
        let base = self.state.read_gpr(self.block, self.source, base_view)?;
        let index = self.state.read_gpr(self.block, self.source, index_view)?;
        let index = self.resize(index, index_view.ty(), base_view.ty())?;
        let offset = self.block.add(self.source, base, index, base_view.ty())?;
        let address = self.segment_address(offset, base_view.ty())?;
        let address = self.temporal_address_mode(address, AccessSize::Byte)?;
        let value = self.block.load_mem(
            self.source,
            address.base,
            address.index,
            Type::I8,
            address.operand,
        )?;
        self.state
            .write_gpr(self.block, self.source, index_view, value)
    }

    pub(super) fn read_segment_base(&mut self, slot: StateSlot) -> Result<(), LiftError> {
        self.require_operands(1)?;
        if self.mode != GuestMode::X86_64 {
            return self.unsupported();
        }
        let dst = self.register_view(0)?;
        let base = self
            .state
            .segment_base(self.block, self.source, slot, Type::Address64)?;
        let value = self.block.register_view(base, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)
    }

    pub(super) fn write_segment_base(&mut self, slot: StateSlot) -> Result<(), LiftError> {
        self.require_operands(1)?;
        if self.mode != GuestMode::X86_64 {
            return self.unsupported();
        }
        let src = self.register_view(0)?;
        let value = self.state.read_gpr(self.block, self.source, src)?;
        let base = if src.ty() == Type::I32 {
            self.block
                .zero_extend(self.source, value, Type::Address64)?
        } else {
            let shift = self.block.immediate(self.source, Type::I8, 16)?;
            let low = self
                .block
                .shift_left(self.source, value, shift, Type::I64)?;
            let canonical = self
                .block
                .shift_right_signed(self.source, low, shift, Type::I64)?;
            let invalid = self.icmp(value, canonical, NzcvCondition::NotEqual)?;
            self.block.trap_if(
                self.source,
                invalid,
                aarch64_ir::TrapKind::GeneralProtection { error_code: 0 },
            )?;
            self.block.register_view(value, Type::Address64)?
        };
        self.state.set_segment_base(self.block, slot, base)
    }

    pub(super) fn read_random(&mut self, kind: aarch64_ir::RandomKind) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let dst = self.register_view(0)?;
        let [value, success] = self.block.read_random(self.source, kind)?.into_array();
        let value = self.resize(value, Type::I64, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        let condition = self.true_condition()?;
        self.write_rflags(success, condition, aarch64_ir::FlagMask::ARITHMETIC)
    }

    pub(super) fn lahf(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let direction = self.block.immediate(self.source, Type::I8, 0)?;
        let system = self.block.immediate(self.source, Type::I64, 0)?;
        let word = self.packed_flags(direction, system)?;
        let byte = self.block.truncate(self.source, word, Type::I8)?;
        let ah = self.gpr(Register::AH)?;
        self.state.write_gpr(self.block, self.source, ah, byte)
    }

    pub(super) fn sahf(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let ah = self.gpr(Register::AH)?;
        let byte = self.state.read_gpr(self.block, self.source, ah)?;
        self.load_status_byte(byte)
    }

    pub(super) fn set_carry(&mut self, value: bool) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let word = self
            .block
            .immediate(self.source, Type::I32, u64::from(value))?;
        self.replace_carry(word)
    }

    pub(super) fn complement_carry(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        self.invert_carry()
    }

    pub(super) fn set_direction(&mut self, backward: bool) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let direction = self
            .block
            .immediate(self.source, Type::I8, u64::from(backward))?;
        let step = self.block.immediate(
            self.source,
            Type::I32,
            u64::from(if backward {
                DIRECTION_STEP_BACKWARD
            } else {
                DIRECTION_STEP_FORWARD
            }),
        )?;
        self.state.set_direction(self.block, direction, step)
    }

    fn replace_carry(&mut self, word: aarch64_ir::ValueId) -> Result<(), LiftError> {
        self.write_carry(word)
    }

    pub(super) fn mov(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.destination(0)?;
        let ptr_ty = match self.mode {
            GuestMode::X86 => Type::I32,
            GuestMode::X86_64 => Type::I64,
        };
        let preserve_stack = self.inst.op_kind(0) == OpKind::Register
            && self.inst.op_kind(1) == OpKind::Register
            && dst.ty() == ptr_ty
            && self
                .register_view(1)
                .ok()
                .is_some_and(|src| self.state.is_stack_derived(src.index()));
        let value = self.read_operand(1, dst.ty())?;
        dst.write(self, value)?;
        if preserve_stack && let Destination::Gpr(view) = dst {
            self.state.mark_stack_derived(view.index());
        }
        Ok(())
    }

    pub(super) fn store_non_temporal(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        if self.inst.op_kind(0) != OpKind::Memory || self.inst.op_kind(1) != OpKind::Register {
            return self.unsupported();
        }
        let ty = match self.inst.code() {
            Code::Movntss_m32_xmm => Type::I32,
            Code::Movntsd_m64_xmm => Type::I64,
            _ => self.operand_type(1)?,
        };
        let value = if matches!(
            self.inst.code(),
            Code::Movntss_m32_xmm | Code::Movntsd_m64_xmm
        ) {
            let source = self.vector_view(1)?;
            let vector = self.state.read_vector(self.block, source)?;
            let element = match ty {
                Type::I32 => ElementSize::I32,
                Type::I64 => ElementSize::I64,
                _ => unreachable!("scalar non-temporal vector stores are dword or qword"),
            };
            let lane =
                VectorLane::new(element, 0).unwrap_or_else(|| unreachable!("low lane must fit"));
            self.block
                .vector_extract_element(self.source, vector, ty, lane)?
        } else {
            if !matches!(ty, Type::I32 | Type::I64) {
                return self.unsupported_operand(1);
            }
            self.read_operand(1, ty)?
        };
        let address = self.effective_address(0)?;
        let address = self.non_temporal_address_mode(address, access_size(ty))?;
        self.block
            .store_mem(
                self.source,
                value,
                address.base,
                address.index,
                address.operand,
            )
            .map_err(Into::into)
    }

    pub(super) fn read_segment_selector(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let slot = segment_slot(self.inst.op_register(1)).ok_or(LiftError::UnsupportedOperand {
            ip: self.inst.ip(),
            operand: 1,
        })?;
        let selector = self.state.segment_selector(self.block, slot)?;
        let destination = self.destination(0)?;
        let value = match destination.ty() {
            Type::I16 => selector,
            Type::I32 | Type::I64 => {
                self.block
                    .zero_extend(self.source, selector, destination.ty())?
            }
            _ => return self.unsupported_operand(0),
        };
        destination.write(self, value)
    }

    pub(super) fn load_segment_limit(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let destination = self.register_view(0)?;
        let selector_ty = self.operand_type(1)?;
        let selector = self.read_operand(1, selector_ty)?;
        let selector = if selector_ty == Type::I16 {
            selector
        } else {
            self.block.truncate(self.source, selector, Type::I16)?
        };
        let [limit, success] = self
            .block
            .load_segment_limit(self.source, selector)?
            .into_array();
        let limit = self.resize(limit, Type::I64, destination.ty())?;
        self.state
            .write_gpr_if(self.block, self.source, destination, success, limit)?;

        let one = self.block.immediate(self.source, Type::I32, 1)?;
        self.state
            .flags_mut()
            .compare_preserve_except_zero(self.block, self.source, success, one)
    }

    pub(super) fn exchange(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let lhs = self.destination(0)?;
        let rhs = self.destination(1)?;
        if lhs.ty() != rhs.ty() {
            return self.unsupported();
        }
        match (lhs.is_memory(), rhs.is_memory()) {
            (false, false) => {
                let lhs_value = lhs.read(self)?;
                let rhs_value = rhs.read(self)?;
                lhs.write(self, rhs_value)?;
                rhs.write(self, lhs_value)
            }
            (true, false) => {
                let value = rhs.read(self)?;
                let previous = lhs.exchange(self, value)?;
                rhs.write(self, previous)
            }
            (false, true) => {
                let value = lhs.read(self)?;
                let previous = rhs.exchange(self, value)?;
                lhs.write(self, previous)
            }
            (true, true) => self.unsupported(),
        }
    }

    pub(super) fn lea(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.register_view(0)?;
        let ptr_ty = match self.mode {
            GuestMode::X86 => Type::I32,
            GuestMode::X86_64 => Type::I64,
        };
        let preserve_stack = dst.ty() == ptr_ty
            && self.inst.memory_index() == Register::None
            && GprView::from_register(self.mode, self.inst.memory_base())
                .is_some_and(|base| self.state.is_stack_derived(base.index()));
        let preferred = (dst.ty() == Type::I32).then_some(Type::I32);
        let (value, ty) = self.effective_offset_as(1, preferred)?;
        let value = self.resize(value, ty, dst.ty())?;
        self.state.write_gpr(self.block, self.source, dst, value)?;
        if preserve_stack {
            self.state.mark_stack_derived(dst.index());
        }
        Ok(())
    }

    pub(super) fn movsx(&mut self) -> Result<(), LiftError> {
        self.extend(true)
    }

    pub(super) fn movzx(&mut self) -> Result<(), LiftError> {
        self.extend(false)
    }

    pub(super) fn bswap(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        if self.inst.code() == Code::Bswap_r16 {
            let dst = self.gpr(self.inst.op0_register().full_register32())?;
            let input = self.state.read_gpr(self.block, self.source, dst)?;
            let value = self.block.byte_swap(self.source, input, Type::I32)?;
            return self.state.write_gpr(self.block, self.source, dst, value);
        }
        let dst = self.destination(0)?;
        let input = dst.read(self)?;
        let value = self.block.byte_swap(self.source, input, dst.ty())?;
        dst.write(self, value)
    }

    pub(super) fn movbe(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.destination(0)?;
        let input = self.read_operand(1, dst.ty())?;
        let value = self.block.byte_swap(self.source, input, dst.ty())?;
        dst.write(self, value)
    }

    fn extend(&mut self, signed: bool) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let dst = self.register_view(0)?;
        let src_ty = self.operand_type(1)?;
        if src_ty.bit_width() > dst.ty().bit_width() {
            return self.unsupported_operand(1);
        }
        let value = if self.inst.op_kind(1) == OpKind::Register {
            let src = self.register_view(1)?;
            if src.index() == dst.index() {
                self.state
                    .read_recent_gpr_write(self.block, self.source, src)?
            } else {
                self.read_operand(1, src_ty)?
            }
        } else {
            self.read_operand(1, src_ty)?
        };
        let value = if src_ty == dst.ty() {
            value
        } else if signed {
            self.block.sign_extend(self.source, value, dst.ty())?
        } else {
            self.block.zero_extend(self.source, value, dst.ty())?
        };
        self.state.write_gpr(self.block, self.source, dst, value)
    }
}
