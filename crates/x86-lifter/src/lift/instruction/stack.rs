use aarch64_ir::{FlagMask, GuestMode, StateSlot, Type};
use iced_x86::{Code, Register};

use crate::LiftError;
use crate::gpr::GprView;

use super::super::context::LiftCtx;
use super::super::operand::access_size;
use super::super::state::{FS_BASE_DIRTY, GS_BASE_DIRTY};
use super::RFLAGS_DF_BIT;

const RFLAGS_USER_POP_MASK: u64 = (1 << 8) | (1 << 14) | (1 << 18) | (1 << 21);
const RFLAGS_USER_POP_MASK16: u64 = RFLAGS_USER_POP_MASK & u16::MAX as u64;
const DIRECTION_STEP_FORWARD: u64 = 0x0804_0201;
const DIRECTION_STEP_BYTE_BIAS: u64 = 0x0101_0101;

impl LiftCtx<'_, '_> {
    pub(super) fn push(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let ty = self.stack_operand_type()?;
        let value = self.read_operand(0, ty)?;
        self.push_value(value, ty).map(|_| ())
    }

    pub(super) fn pop(&mut self) -> Result<(), LiftError> {
        self.require_operands(1)?;
        let ty = self.stack_operand_type()?;
        let value = self.pop_value(ty, 0)?;
        let dst = self.destination(0)?;
        dst.write(self, value)
    }

    pub(super) fn push_all(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let ty = all_register_type(self.inst.code()).ok_or(LiftError::UnsupportedInstruction {
            ip: self.inst.ip(),
            code: self.inst.code(),
        })?;
        let registers = push_all_registers(ty);
        let values = [
            self.read_stack_gpr(registers[0])?,
            self.read_stack_gpr(registers[1])?,
            self.read_stack_gpr(registers[2])?,
            self.read_stack_gpr(registers[3])?,
            self.read_stack_gpr(registers[4])?,
            self.read_stack_gpr(registers[5])?,
            self.read_stack_gpr(registers[6])?,
            self.read_stack_gpr(registers[7])?,
        ];
        let stack = self.stack_pointer()?;
        let mut cursor = self.state.read_gpr(self.block, self.source, stack)?;
        for value in values {
            let access = self.memory_access(access_size(ty))?;
            let [next, _] = self
                .block
                .push(self.source, value, cursor, access)?
                .into_array();
            cursor = next;
        }
        self.state.write_gpr(self.block, self.source, stack, cursor)
    }

    pub(super) fn pop_all(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let ty = all_register_type(self.inst.code()).ok_or(LiftError::UnsupportedInstruction {
            ip: self.inst.ip(),
            code: self.inst.code(),
        })?;
        let stack = self.stack_pointer()?;
        let mut cursor = self.state.read_gpr(self.block, self.source, stack)?;
        let mut values = [None; 8];
        for value in &mut values {
            let access = self.memory_access(access_size(ty))?;
            let [next, loaded] = self
                .block
                .pop(self.source, cursor, ty, access)?
                .into_array();
            cursor = next;
            *value = Some(loaded);
        }
        for (register, value) in pop_all_registers(ty).into_iter().zip(values) {
            if let Some(register) = register {
                self.state.write_gpr(
                    self.block,
                    self.source,
                    self.gpr_view(register)?,
                    value.unwrap_or_else(|| unreachable!("all POPA values were loaded")),
                )?;
            }
        }
        self.state.write_gpr(self.block, self.source, stack, cursor)
    }

    pub(super) fn push_segment(
        &mut self,
        semantic: crate::SegmentStackSem,
    ) -> Result<(), LiftError> {
        self.check_segment_stack_form(semantic)?;
        let selector = self.state.segment_selector(self.block, semantic.slot())?;
        let value = self.resize(selector, Type::I16, semantic.ty())?;
        self.push_value(value, semantic.ty()).map(|_| ())
    }

    pub(in crate::lift) fn pop_segment(
        &mut self,
        semantic: crate::SegmentStackSem,
    ) -> Result<(), LiftError> {
        self.check_segment_stack_form(semantic)?;
        let value = self.pop_value(semantic.ty(), 0)?;
        let selector = self.resize(value, semantic.ty(), Type::I16)?;
        self.state
            .set_segment_selector(self.block, semantic.slot(), selector)?;
        let dirty = match semantic.slot() {
            StateSlot::Fs => FS_BASE_DIRTY,
            StateSlot::Gs => GS_BASE_DIRTY,
            _ => return Ok(()),
        };
        let dirty = self.block.immediate(self.source, Type::I8, dirty)?;
        self.state.set_segment_base_dirty(self.block, dirty)
    }

    fn check_segment_stack_form(&self, semantic: crate::SegmentStackSem) -> Result<(), LiftError> {
        if !semantic.supports(self.mode) {
            return self.unsupported();
        }
        self.require_operands(1)?;
        if super::super::state::segment_slot(self.inst.op0_register()) != Some(semantic.slot()) {
            return Err(LiftError::UnsupportedOperand {
                ip: self.inst.ip(),
                operand: 0,
            });
        }
        Ok(())
    }

    fn read_stack_gpr(&mut self, register: Register) -> Result<aarch64_ir::ValueId, LiftError> {
        self.state
            .read_gpr(self.block, self.source, self.gpr_view(register)?)
    }

    fn stack_pointer(&self) -> Result<GprView, LiftError> {
        // Long mode keeps the implicit stack address in RSP even when 67h is
        // present; that prefix only changes explicit memory operands.
        self.gpr_view(Register::ESP)
    }

    fn gpr_view(&self, register: Register) -> Result<GprView, LiftError> {
        GprView::from_register(self.mode, register)
            .ok_or(LiftError::StateInvariant(StateSlot::Gpr(4)))
    }

    pub(super) fn push_flags(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let ty = flags_type(self.inst.code()).ok_or(LiftError::UnsupportedInstruction {
            ip: self.inst.ip(),
            code: self.inst.code(),
        })?;
        let direction = self.state.direction_flag(self.block)?;
        let system = self.state.rflags_system(self.block)?;
        let value = self.packed_flags(direction, system)?;
        let value = self.resize(value, Type::I64, ty)?;
        self.push_value(value, ty).map(|_| ())
    }

    pub(super) fn pop_flags(&mut self) -> Result<(), LiftError> {
        self.require_operands(0)?;
        let ty = flags_type(self.inst.code()).ok_or(LiftError::UnsupportedInstruction {
            ip: self.inst.ip(),
            code: self.inst.code(),
        })?;
        let value = self.pop_value(ty, 0)?;
        let word = self.resize(value, ty, Type::I64)?;
        self.restore_flags_word(word, ty)
    }

    pub(in crate::lift) fn restore_flags_word(
        &mut self,
        word: aarch64_ir::ValueId,
        ty: Type,
    ) -> Result<(), LiftError> {
        let condition = self.true_condition()?;
        let arithmetic = self.block.truncate(self.source, word, Type::I32)?;
        self.write_rflags(arithmetic, condition, FlagMask::ARITHMETIC)?;
        self.load_direction(word)?;
        self.load_system_flags(word, ty)
    }

    pub(super) fn leave(&mut self) -> Result<(), LiftError> {
        let (frame, sp, previous, ty) = match (self.mode, self.inst.code()) {
            (GuestMode::X86, Code::Leavew) => {
                (Register::EBP, Register::ESP, Register::BP, Type::I16)
            }
            (GuestMode::X86, Code::Leaved) => {
                (Register::EBP, Register::ESP, Register::EBP, Type::I32)
            }
            (GuestMode::X86_64, Code::Leavew) => {
                (Register::RBP, Register::RSP, Register::BP, Type::I16)
            }
            (GuestMode::X86_64, Code::Leaveq) => {
                (Register::RBP, Register::RSP, Register::RBP, Type::I64)
            }
            _ => return self.unsupported(),
        };
        let frame = self.gpr(frame)?;
        let sp = self.gpr(sp)?;
        let frame = self.state.read_gpr(self.block, self.source, frame)?;
        self.state.write_gpr(self.block, self.source, sp, frame)?;
        let value = self.pop_value(ty, 0)?;
        let previous = self.gpr(previous)?;
        self.state
            .write_gpr(self.block, self.source, previous, value)
    }

    pub(super) fn enter(&mut self) -> Result<(), LiftError> {
        self.require_operands(2)?;
        let (stack_register, frame_register, operand_type) = match (self.mode, self.inst.code()) {
            (GuestMode::X86, Code::Enterw_imm16_imm8) => (Register::ESP, Register::EBP, Type::I16),
            (GuestMode::X86, Code::Enterd_imm16_imm8) => (Register::ESP, Register::EBP, Type::I32),
            (GuestMode::X86_64, Code::Enterw_imm16_imm8) => {
                (Register::RSP, Register::RBP, Type::I16)
            }
            (GuestMode::X86_64, Code::Enterq_imm16_imm8) => {
                (Register::RSP, Register::RBP, Type::I64)
            }
            _ => return self.unsupported(),
        };
        let operand_size = access_size(operand_type);
        let stack = self.gpr(stack_register)?;
        let frame = self.gpr(frame_register)?;
        let old_frame = self.state.read_gpr(self.block, self.source, frame)?;
        let saved_frame = self.resize(old_frame, frame.ty(), operand_type)?;
        self.push_value(saved_frame, operand_type)?;
        let new_frame = self.state.read_gpr(self.block, self.source, stack)?;

        let level = self.inst.immediate8_2nd() & 0x1f;
        for index in 1..level {
            let offset = u64::from(index) * u64::from(operand_size.bytes());
            let offset = self.block.immediate(self.source, frame.ty(), offset)?;
            let address = self.block.sub(self.source, old_frame, offset, frame.ty())?;
            let address = self.temporal_address_mode(address, operand_size)?;
            let value = self.block.load_mem(
                self.source,
                address.base,
                address.index,
                operand_type,
                address.operand,
            )?;
            self.push_value(value, operand_type)?;
        }
        if level != 0 {
            let value = self.resize(new_frame, stack.ty(), operand_type)?;
            self.push_value(value, operand_type)?;
        }

        let allocation = u64::from(self.inst.immediate16());
        if allocation != 0 {
            let current = self.state.read_gpr(self.block, self.source, stack)?;
            let allocation = self.block.immediate(self.source, stack.ty(), allocation)?;
            let next = self
                .block
                .sub(self.source, current, allocation, stack.ty())?;
            self.state.write_gpr(self.block, self.source, stack, next)?;
        }
        self.state
            .write_gpr(self.block, self.source, frame, new_frame)
    }

    fn load_direction(&mut self, word: aarch64_ir::ValueId) -> Result<(), LiftError> {
        let shift = self
            .block
            .immediate(self.source, Type::I64, RFLAGS_DF_BIT)?;
        let direction = self
            .block
            .shift_right(self.source, word, shift, Type::I64)?;
        let one = self.block.immediate(self.source, Type::I64, 1)?;
        let direction = self.block.and(self.source, direction, one, Type::I64)?;
        let direction8 = self.block.truncate(self.source, direction, Type::I8)?;
        let direction = self.block.zero_extend(self.source, direction8, Type::I32)?;
        let mask = self.block.neg(self.source, direction, Type::I32)?;
        let forward = self
            .block
            .immediate(self.source, Type::I32, DIRECTION_STEP_FORWARD)?;
        let step = self.block.xor(self.source, forward, mask, Type::I32)?;
        let byte_bias = self
            .block
            .immediate(self.source, Type::I32, DIRECTION_STEP_BYTE_BIAS)?;
        let correction = self.block.and(self.source, mask, byte_bias, Type::I32)?;
        let step = self.block.add(self.source, step, correction, Type::I32)?;
        self.state.set_direction(self.block, direction8, step)
    }

    fn load_system_flags(&mut self, word: aarch64_ir::ValueId, ty: Type) -> Result<(), LiftError> {
        let writable = if ty == Type::I16 {
            RFLAGS_USER_POP_MASK16
        } else {
            RFLAGS_USER_POP_MASK
        };
        let current = self.state.rflags_system(self.block)?;
        let changed = self.block.xor(self.source, current, word, Type::I64)?;
        let mask = self.block.immediate(self.source, Type::I64, writable)?;
        let changed = self.block.and(self.source, changed, mask, Type::I64)?;
        let system = self.block.xor(self.source, current, changed, Type::I64)?;
        self.state.set_rflags_system(self.block, system)
    }
}

fn all_register_type(code: Code) -> Option<Type> {
    match code {
        Code::Pushaw | Code::Popaw => Some(Type::I16),
        Code::Pushad | Code::Popad => Some(Type::I32),
        _ => None,
    }
}

fn push_all_registers(ty: Type) -> [Register; 8] {
    match ty {
        Type::I16 => [
            Register::AX,
            Register::CX,
            Register::DX,
            Register::BX,
            Register::SP,
            Register::BP,
            Register::SI,
            Register::DI,
        ],
        Type::I32 => [
            Register::EAX,
            Register::ECX,
            Register::EDX,
            Register::EBX,
            Register::ESP,
            Register::EBP,
            Register::ESI,
            Register::EDI,
        ],
        _ => unreachable!("PUSHA only has word and doubleword forms"),
    }
}

fn pop_all_registers(ty: Type) -> [Option<Register>; 8] {
    match ty {
        Type::I16 => [
            Some(Register::DI),
            Some(Register::SI),
            Some(Register::BP),
            None,
            Some(Register::BX),
            Some(Register::DX),
            Some(Register::CX),
            Some(Register::AX),
        ],
        Type::I32 => [
            Some(Register::EDI),
            Some(Register::ESI),
            Some(Register::EBP),
            None,
            Some(Register::EBX),
            Some(Register::EDX),
            Some(Register::ECX),
            Some(Register::EAX),
        ],
        _ => unreachable!("POPA only has word and doubleword forms"),
    }
}

fn flags_type(code: Code) -> Option<Type> {
    match code {
        Code::Pushfw | Code::Popfw => Some(Type::I16),
        Code::Pushfd | Code::Popfd => Some(Type::I32),
        Code::Pushfq | Code::Popfq => Some(Type::I64),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use aarch64_ir::{GuestMode, MemoryOrder, Opcode, StateSlot, SuperBlock, Type};
    use iced_x86::{Decoder, DecoderOptions};

    use crate::{DecodedBlock, LiftOptions, lift};

    #[test]
    fn segment_push_zero_extends_selector_to_the_stack_slot() {
        for (mode, bytes, expected) in [
            (GuestMode::X86, &[0x0f, 0xa0][..], Type::I32),
            (GuestMode::X86_64, &[0x0f, 0xa0][..], Type::I64),
        ] {
            let ir = lift_bytes(mode, bytes);
            let (id, _) = find_opcode(&ir, Opcode::Push);
            let value = ir.operands(id).unwrap()[0];
            assert_eq!(ir.value(value).unwrap().ty(), expected);
            assert!(
                ir.instructions()
                    .any(|(_, instruction)| instruction.opcode() == Opcode::ZeroExtend)
            );
        }
    }

    #[test]
    fn segment_pop_commits_low_selector_and_requests_fs_base_reload() {
        let ir = lift_bytes(GuestMode::X86_64, &[0x0f, 0xa1]);
        let (id, _) = find_opcode(&ir, Opcode::Pop);
        let value = ir.result_id(id, 1).unwrap();
        assert_eq!(ir.value(value).unwrap().ty(), Type::I64);

        let selector = state_write_value(&ir, StateSlot::Fs);
        assert_eq!(ir.value(selector).unwrap().ty(), Type::I16);
        state_write_value(&ir, StateSlot::SegmentBaseDirty);
        assert!(ir.display().to_string().contains("exit Direct 0x1002"));
    }

    #[test]
    fn ordinary_segment_pop_can_continue_in_the_same_block() {
        let ir = lift_bytes(GuestMode::X86, &[0x07]);
        assert!(
            ir.instructions()
                .any(|(_, inst)| inst.opcode() == Opcode::Pop)
        );
        state_write_value(&ir, StateSlot::Es);
        assert!(ir.display().to_string().contains("exit Direct 0x1001"));
    }

    #[test]
    fn address_size_prefix_keeps_the_long_mode_stack_in_rsp() {
        let ir = lift_bytes(GuestMode::X86_64, &[0x67, 0x50]); // addr32 push rax
        let stack = state_write_value(&ir, StateSlot::Gpr(4));
        assert_eq!(ir.value(stack).map(|value| value.ty()), Some(Type::I64));
        assert!(ir.display().to_string().contains("exit Direct 0x1002"));
    }

    fn lift_bytes(mode: GuestMode, bytes: &[u8]) -> SuperBlock {
        let bitness = match mode {
            GuestMode::X86 => 32,
            GuestMode::X86_64 => 64,
        };
        let instruction = Decoder::with_ip(bitness, bytes, 0x1000, DecoderOptions::NONE).decode();
        let instructions = [instruction];
        let blocks = [DecodedBlock::new(
            &instructions,
            crate::lift::BlockEntry::Primary,
        )];
        lift(
            mode,
            LiftOptions {
                memory_order: MemoryOrder::Relaxed,
                relax_stack_memory: false,
                processor_id: 0,
                precise_faults: false,
                reproduce_imul_parity: false,
                deliver_pending_x87_exceptions: true,
                strict_simd_alignment: false,
                interrupt_polling: false,
                software_interrupt_abi: crate::SoftwareInterruptAbi::Linux,
                x87_precision_guard: None,
                x87_fast_stack: false,
                x87_fast_stack_ext80: false,
            },
            &blocks,
        )
        .unwrap()
    }

    fn find_opcode(
        ir: &SuperBlock,
        opcode: Opcode,
    ) -> (aarch64_ir::InstId, &aarch64_ir::Instruction) {
        ir.instructions()
            .find(|(_, instruction)| instruction.opcode() == opcode)
            .unwrap_or_else(|| panic!("missing {opcode:?} in:\n{}", ir.display()))
    }

    fn state_write_value(ir: &SuperBlock, slot: StateSlot) -> aarch64_ir::ValueId {
        let (id, _) = ir
            .instructions()
            .find(|(_, instruction)| {
                instruction.opcode() == Opcode::WriteState
                    && StateSlot::decode(instruction.aux()) == Some(slot)
            })
            .unwrap_or_else(|| panic!("missing write to {slot:?} in:\n{}", ir.display()));
        ir.operands(id).unwrap()[0]
    }
}
