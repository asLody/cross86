use aarch64_ir::{ElementSize, FlagMask, PackedStringControl, Type, ValueId};
use iced_x86::{Code, Register};

use crate::LiftError;
use crate::lift::context::LiftCtx;
use crate::vector::VectorView;

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn packed_string_compare(
        &mut self,
        mask_output: bool,
    ) -> Result<(), LiftError> {
        self.require_operands(3)?;
        let lhs = self.read_operand(0, Type::V128)?;
        let rhs = self.read_operand(1, Type::V128)?;
        let immediate = self.inst.immediate8();
        let control = PackedStringControl::new(immediate);
        let packed = match explicit_length_type(self.inst.code()) {
            Some(ty) => {
                let (lhs_register, rhs_register) = match ty {
                    Type::I32 => (Register::EAX, Register::EDX),
                    Type::I64 => (Register::RAX, Register::RDX),
                    _ => unreachable!("packed-string lengths are 32-bit or 64-bit"),
                };
                let lhs_length =
                    self.state
                        .read_gpr(self.block, self.source, self.gpr(lhs_register)?)?;
                let rhs_length =
                    self.state
                        .read_gpr(self.block, self.source, self.gpr(rhs_register)?)?;
                self.block.packed_string_compare_explicit(
                    self.source,
                    lhs,
                    rhs,
                    lhs_length,
                    rhs_length,
                    control,
                )?
            }
            None => self
                .block
                .packed_string_compare_implicit(self.source, lhs, rhs, control)?,
        };

        let mask = self.packed_string_field(packed, 0)?;
        let flag_word = self.packed_string_field(packed, 2)?;
        if mask_output {
            self.write_packed_string_mask(mask, immediate, control)?;
        } else {
            self.write_packed_string_index(mask, immediate, control)?;
        }
        let condition = self.true_condition()?;
        self.write_rflags(flag_word, condition, FlagMask::ARITHMETIC)
    }

    fn packed_string_field(&mut self, packed: ValueId, byte: u64) -> Result<ValueId, LiftError> {
        let field = self.block.extract(self.source, packed, Type::I16, byte)?;
        self.block
            .zero_extend(self.source, field, Type::I32)
            .map_err(Into::into)
    }

    fn write_packed_string_index(
        &mut self,
        mask: ValueId,
        immediate: u8,
        control: PackedStringControl,
    ) -> Result<(), LiftError> {
        let candidate = if immediate & 0x40 == 0 {
            self.block.bit_scan_forward(self.source, mask, Type::I32)?
        } else {
            self.block.bit_scan_reverse(self.source, mask, Type::I32)?
        };
        let zero = self.block.immediate(self.source, Type::I32, 0)?;
        let empty = self.icmp(mask, zero, aarch64_ir::NzcvCondition::Equal)?;
        let limit =
            self.block
                .immediate(self.source, Type::I32, u64::from(control.lane_count()))?;
        let index = self
            .block
            .select(self.source, empty, limit, candidate, Type::I32)?;
        let destination = self.gpr(Register::ECX)?;
        self.state
            .write_gpr(self.block, self.source, destination, index)
    }

    fn write_packed_string_mask(
        &mut self,
        mask: ValueId,
        immediate: u8,
        control: PackedStringControl,
    ) -> Result<(), LiftError> {
        let value = if immediate & 0x40 == 0 {
            self.block
                .scalar_to_vector(self.source, mask, Type::V128, ElementSize::I32)?
        } else {
            self.block
                .vector_mask_from_bits(self.source, mask, control.element().size())?
        };
        let destination = VectorView::from_register(self.mode, Register::XMM0)
            .unwrap_or_else(|| unreachable!("xmm0 exists in every guest mode"));
        self.write_vector(destination, value)
    }
}

const fn explicit_length_type(code: Code) -> Option<Type> {
    match code {
        Code::Pcmpestri_xmm_xmmm128_imm8
        | Code::Pcmpestrm_xmm_xmmm128_imm8
        | Code::VEX_Vpcmpestri_xmm_xmmm128_imm8
        | Code::VEX_Vpcmpestrm_xmm_xmmm128_imm8 => Some(Type::I32),
        Code::Pcmpestri64_xmm_xmmm128_imm8
        | Code::Pcmpestrm64_xmm_xmmm128_imm8
        | Code::VEX_Vpcmpestri64_xmm_xmmm128_imm8
        | Code::VEX_Vpcmpestrm64_xmm_xmmm128_imm8 => Some(Type::I64),
        Code::Pcmpistri_xmm_xmmm128_imm8
        | Code::Pcmpistrm_xmm_xmmm128_imm8
        | Code::VEX_Vpcmpistri_xmm_xmmm128_imm8
        | Code::VEX_Vpcmpistrm_xmm_xmmm128_imm8 => None,
        _ => None,
    }
}
