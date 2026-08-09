use iced_x86::{EncodingKind, OpCodeInfo, OpCodeOperandKind};

#[derive(Copy, Clone)]
pub(super) struct Operands<'a> {
    info: &'a OpCodeInfo,
}

impl<'a> Operands<'a> {
    pub(super) const fn new(info: &'a OpCodeInfo) -> Self {
        Self { info }
    }

    pub(super) fn count(self) -> u32 {
        self.info.op_count()
    }

    pub(super) fn encoding(self) -> EncodingKind {
        self.info.encoding()
    }

    pub(super) fn kind(self, index: u32) -> Option<OpCodeOperandKind> {
        Some(match index {
            0 => self.info.op0_kind(),
            1 => self.info.op1_kind(),
            2 => self.info.op2_kind(),
            3 => self.info.op3_kind(),
            4 => self.info.op4_kind(),
            _ => return None,
        })
    }

    pub(super) fn register(self, index: u32) -> Option<u32> {
        scalar_register(self.kind(index)?)
    }

    pub(super) fn scalar(self, index: u32) -> Option<u32> {
        let kind = self.kind(index)?;
        scalar_register(kind).or_else(|| {
            self.is_memory(index)
                .then(|| {
                    u32::try_from(self.info.memory_size().size())
                        .ok()?
                        .checked_mul(8)
                })
                .flatten()
        })
    }

    pub(super) fn same_scalar_width(self, lhs: u32, rhs: u32) -> bool {
        self.scalar(lhs)
            .zip(self.scalar(rhs))
            .is_some_and(|(lhs, rhs)| lhs == rhs)
    }

    pub(super) fn is_memory(self, index: u32) -> bool {
        self.kind(index).is_some_and(memory_operand)
    }

    pub(super) fn is_string_memory(self, index: u32) -> bool {
        matches!(
            self.kind(index),
            Some(OpCodeOperandKind::seg_rSI | OpCodeOperandKind::es_rDI)
        )
    }

    pub(super) fn is_immediate(self, index: u32) -> bool {
        self.kind(index).is_some_and(immediate)
    }

    pub(super) fn is_near_branch(self, index: u32) -> bool {
        self.kind(index).is_some_and(near_branch)
    }

    pub(super) fn is_xmm_binary(self) -> bool {
        match self.info.encoding() {
            EncodingKind::Legacy => {
                self.count() == 2
                    && matches!(
                        (self.kind(0), self.kind(1)),
                        (
                            Some(OpCodeOperandKind::xmm_reg),
                            Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                        )
                    )
            }
            EncodingKind::VEX => {
                self.count() == 3
                    && matches!(
                        (self.kind(0), self.kind(1), self.kind(2)),
                        (
                            Some(OpCodeOperandKind::xmm_reg),
                            Some(OpCodeOperandKind::xmm_vvvv),
                            Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                        )
                    )
            }
            _ => false,
        }
    }

    pub(super) fn is_mmx_binary(self) -> bool {
        self.info.encoding() == EncodingKind::Legacy
            && self.count() == 2
            && matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::mm_reg),
                    Some(OpCodeOperandKind::mm_or_mem)
                )
            )
    }

    pub(super) fn is_mmx_binary_immediate(self) -> bool {
        self.info.encoding() == EncodingKind::Legacy
            && self.count() == 3
            && matches!(
                (self.kind(0), self.kind(1), self.kind(2)),
                (
                    Some(OpCodeOperandKind::mm_reg),
                    Some(OpCodeOperandKind::mm_or_mem),
                    Some(OpCodeOperandKind::imm8)
                )
            )
    }

    pub(super) fn is_mmx_shift(self) -> bool {
        self.info.encoding() == EncodingKind::Legacy
            && self.count() == 2
            && matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::mm_rm),
                    Some(OpCodeOperandKind::imm8)
                ) | (
                    Some(OpCodeOperandKind::mm_reg),
                    Some(OpCodeOperandKind::mm_or_mem)
                )
            )
    }

    pub(super) fn is_ymm_binary(self) -> bool {
        self.info.encoding() == EncodingKind::VEX
            && self.count() == 3
            && matches!(
                (self.kind(0), self.kind(1), self.kind(2)),
                (
                    Some(OpCodeOperandKind::ymm_reg),
                    Some(OpCodeOperandKind::ymm_vvvv),
                    Some(OpCodeOperandKind::ymm_or_mem | OpCodeOperandKind::ymm_rm)
                )
            )
    }

    pub(super) fn is_mmx_insert_word(self) -> bool {
        self.info.encoding() == EncodingKind::Legacy
            && self.count() == 3
            && self.kind(0) == Some(OpCodeOperandKind::mm_reg)
            && matches!(
                self.kind(1),
                Some(OpCodeOperandKind::r32_or_mem | OpCodeOperandKind::r64_or_mem)
            )
            && self.is_immediate(2)
    }

    pub(super) fn is_mmx_extract_word(self) -> bool {
        self.info.encoding() == EncodingKind::Legacy
            && self.count() == 3
            && matches!(self.register(0), Some(32 | 64))
            && matches!(
                self.kind(1),
                Some(OpCodeOperandKind::mm_reg | OpCodeOperandKind::mm_rm)
            )
            && self.is_immediate(2)
    }

    pub(super) fn is_mmx_byte_mask(self) -> bool {
        self.info.encoding() == EncodingKind::Legacy
            && self.count() == 2
            && matches!(self.register(0), Some(32 | 64))
            && matches!(
                self.kind(1),
                Some(OpCodeOperandKind::mm_reg | OpCodeOperandKind::mm_rm)
            )
    }

    pub(super) fn is_vector_unary(self) -> bool {
        if self.count() != 2 {
            return false;
        }
        match self.info.encoding() {
            EncodingKind::Legacy => matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::xmm_reg),
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                )
            ),
            EncodingKind::VEX => matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::xmm_reg),
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                ) | (
                    Some(OpCodeOperandKind::ymm_reg),
                    Some(OpCodeOperandKind::ymm_or_mem | OpCodeOperandKind::ymm_rm)
                )
            ),
            _ => false,
        }
    }

    pub(super) fn is_vector_fp_convert(self) -> bool {
        if self.count() != 2
            || !matches!(
                self.info.encoding(),
                EncodingKind::Legacy | EncodingKind::VEX
            )
        {
            return false;
        }
        let destination = self.kind(0);
        let source = self.kind(1);
        matches!(
            (destination, source),
            (
                Some(OpCodeOperandKind::xmm_reg),
                Some(
                    OpCodeOperandKind::xmm_or_mem
                        | OpCodeOperandKind::xmm_rm
                        | OpCodeOperandKind::ymm_or_mem
                        | OpCodeOperandKind::ymm_rm
                )
            ) | (
                Some(OpCodeOperandKind::ymm_reg),
                Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
            )
        )
    }

    pub(super) fn is_vector_fp16_narrow(self) -> bool {
        self.info.encoding() == EncodingKind::VEX
            && self.count() == 3
            && self.is_immediate(2)
            && matches!(
                self.kind(0),
                Some(
                    OpCodeOperandKind::xmm_reg
                        | OpCodeOperandKind::xmm_or_mem
                        | OpCodeOperandKind::xmm_rm
                )
            )
            && matches!(
                self.kind(1),
                Some(OpCodeOperandKind::xmm_reg | OpCodeOperandKind::ymm_reg)
            )
    }

    pub(super) fn is_vector_extension(self) -> bool {
        if self.count() != 2 {
            return false;
        }
        match self.info.encoding() {
            EncodingKind::Legacy => matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::xmm_reg),
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                )
            ),
            EncodingKind::VEX => matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::xmm_reg | OpCodeOperandKind::ymm_reg),
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                )
            ),
            _ => false,
        }
    }

    pub(super) fn is_vector_unary_immediate(self) -> bool {
        if self.count() != 3 || !self.is_immediate(2) {
            return false;
        }
        match self.info.encoding() {
            EncodingKind::Legacy => matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::xmm_reg),
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                )
            ),
            EncodingKind::VEX => matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::xmm_reg),
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                ) | (
                    Some(OpCodeOperandKind::ymm_reg),
                    Some(OpCodeOperandKind::ymm_or_mem | OpCodeOperandKind::ymm_rm)
                )
            ),
            _ => false,
        }
    }

    pub(super) fn is_scalar_signed_to_fp(self) -> bool {
        match self.info.encoding() {
            EncodingKind::Legacy => {
                self.count() == 2
                    && self.kind(0) == Some(OpCodeOperandKind::xmm_reg)
                    && matches!(self.scalar(1), Some(32 | 64))
            }
            EncodingKind::VEX => {
                self.count() == 3
                    && self.kind(0) == Some(OpCodeOperandKind::xmm_reg)
                    && self.kind(1) == Some(OpCodeOperandKind::xmm_vvvv)
                    && matches!(self.scalar(2), Some(32 | 64))
            }
            _ => false,
        }
    }

    pub(super) fn is_scalar_fp_convert(self) -> bool {
        match self.info.encoding() {
            EncodingKind::Legacy => {
                self.count() == 2
                    && self.kind(0) == Some(OpCodeOperandKind::xmm_reg)
                    && matches!(
                        self.kind(1),
                        Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                    )
            }
            EncodingKind::VEX => {
                self.count() == 3
                    && self.kind(0) == Some(OpCodeOperandKind::xmm_reg)
                    && self.kind(1) == Some(OpCodeOperandKind::xmm_vvvv)
                    && matches!(
                        self.kind(2),
                        Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                    )
            }
            _ => false,
        }
    }

    pub(super) fn is_scalar_fp_to_signed(self) -> bool {
        matches!(
            self.info.encoding(),
            EncodingKind::Legacy | EncodingKind::VEX
        ) && self.count() == 2
            && matches!(self.register(0), Some(32 | 64))
            && matches!(
                self.kind(1),
                Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
            )
    }

    pub(super) fn is_xmm_binary_immediate(self) -> bool {
        match self.info.encoding() {
            EncodingKind::Legacy => {
                self.count() == 3
                    && matches!(
                        (self.kind(0), self.kind(1), self.kind(2)),
                        (
                            Some(OpCodeOperandKind::xmm_reg),
                            Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm),
                            Some(OpCodeOperandKind::imm8)
                        )
                    )
            }
            EncodingKind::VEX => {
                self.count() == 4
                    && matches!(
                        (self.kind(0), self.kind(1), self.kind(2), self.kind(3)),
                        (
                            Some(OpCodeOperandKind::xmm_reg),
                            Some(OpCodeOperandKind::xmm_vvvv),
                            Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm),
                            Some(OpCodeOperandKind::imm8)
                        )
                    )
            }
            _ => false,
        }
    }

    pub(super) fn is_vector_binary_immediate(self) -> bool {
        self.is_xmm_binary_immediate()
            || (self.info.encoding() == EncodingKind::VEX
                && self.count() == 4
                && matches!(
                    (self.kind(0), self.kind(1), self.kind(2), self.kind(3)),
                    (
                        Some(OpCodeOperandKind::ymm_reg),
                        Some(OpCodeOperandKind::ymm_vvvv),
                        Some(OpCodeOperandKind::ymm_or_mem | OpCodeOperandKind::ymm_rm),
                        Some(OpCodeOperandKind::imm8)
                    )
                ))
    }

    pub(super) fn is_xmm_shift(self) -> bool {
        match self.info.encoding() {
            EncodingKind::Legacy => {
                self.count() == 2
                    && matches!(
                        self.kind(0),
                        Some(OpCodeOperandKind::xmm_reg | OpCodeOperandKind::xmm_rm)
                    )
                    && matches!(
                        self.kind(1),
                        Some(
                            OpCodeOperandKind::xmm_or_mem
                                | OpCodeOperandKind::xmm_rm
                                | OpCodeOperandKind::imm8
                        )
                    )
            }
            EncodingKind::VEX => {
                self.count() == 3
                    && matches!(
                        (self.kind(0), self.kind(1), self.kind(2)),
                        (
                            Some(OpCodeOperandKind::xmm_vvvv),
                            Some(OpCodeOperandKind::xmm_rm),
                            Some(OpCodeOperandKind::imm8)
                        ) | (
                            Some(OpCodeOperandKind::xmm_reg),
                            Some(OpCodeOperandKind::xmm_vvvv),
                            Some(OpCodeOperandKind::xmm_or_mem)
                        )
                    )
            }
            _ => false,
        }
    }

    pub(super) fn is_vector_shift(self) -> bool {
        self.is_xmm_shift()
            || (self.info.encoding() == EncodingKind::VEX
                && self.count() == 3
                && matches!(
                    (self.kind(0), self.kind(1), self.kind(2)),
                    (
                        Some(OpCodeOperandKind::ymm_vvvv),
                        Some(OpCodeOperandKind::ymm_rm),
                        Some(OpCodeOperandKind::imm8)
                    ) | (
                        Some(OpCodeOperandKind::ymm_reg),
                        Some(OpCodeOperandKind::ymm_vvvv),
                        Some(OpCodeOperandKind::xmm_or_mem)
                    )
                ))
    }

    pub(super) fn is_vector_scalar_move(self) -> bool {
        matches!(
            self.info.encoding(),
            EncodingKind::Legacy | EncodingKind::VEX
        ) && self.count() == 2
            && matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::xmm_reg),
                    Some(
                        OpCodeOperandKind::r32_or_mem
                            | OpCodeOperandKind::r64_or_mem
                            | OpCodeOperandKind::xmm_or_mem
                            | OpCodeOperandKind::xmm_rm
                    )
                ) | (
                    Some(
                        OpCodeOperandKind::r32_or_mem
                            | OpCodeOperandKind::r64_or_mem
                            | OpCodeOperandKind::xmm_or_mem
                            | OpCodeOperandKind::xmm_rm
                    ),
                    Some(OpCodeOperandKind::xmm_reg)
                )
            )
    }

    pub(super) fn is_vector_broadcast(self) -> bool {
        self.info.encoding() == EncodingKind::VEX
            && self.count() == 2
            && matches!(
                self.kind(0),
                Some(OpCodeOperandKind::xmm_reg | OpCodeOperandKind::ymm_reg)
            )
            && (self.is_memory(1)
                || matches!(
                    self.kind(1),
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                ))
    }

    pub(super) fn is_vector_variable_blend(self) -> bool {
        self.info.encoding() == EncodingKind::VEX
            && self.count() == 4
            && matches!(
                (self.kind(0), self.kind(1), self.kind(2), self.kind(3)),
                (
                    Some(OpCodeOperandKind::xmm_reg),
                    Some(OpCodeOperandKind::xmm_vvvv),
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm),
                    Some(OpCodeOperandKind::xmm_is4)
                ) | (
                    Some(OpCodeOperandKind::ymm_reg),
                    Some(OpCodeOperandKind::ymm_vvvv),
                    Some(OpCodeOperandKind::ymm_or_mem | OpCodeOperandKind::ymm_rm),
                    Some(OpCodeOperandKind::ymm_is4)
                )
            )
    }

    pub(super) fn is_vector_insert128(self) -> bool {
        self.info.encoding() == EncodingKind::VEX
            && self.count() == 4
            && matches!(
                (self.kind(0), self.kind(1), self.kind(2), self.kind(3)),
                (
                    Some(OpCodeOperandKind::ymm_reg),
                    Some(OpCodeOperandKind::ymm_vvvv),
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm),
                    Some(OpCodeOperandKind::imm8)
                )
            )
    }

    pub(super) fn is_vector_extract128(self) -> bool {
        self.info.encoding() == EncodingKind::VEX
            && self.count() == 3
            && matches!(
                (self.kind(0), self.kind(1), self.kind(2)),
                (
                    Some(
                        OpCodeOperandKind::xmm_reg
                            | OpCodeOperandKind::xmm_rm
                            | OpCodeOperandKind::xmm_or_mem
                    ),
                    Some(OpCodeOperandKind::ymm_reg),
                    Some(OpCodeOperandKind::imm8)
                )
            )
    }

    pub(super) fn is_vector_insert(self) -> bool {
        match self.info.encoding() {
            EncodingKind::Legacy => {
                self.count() == 3
                    && self.kind(0) == Some(OpCodeOperandKind::xmm_reg)
                    && self.scalar(1).is_some()
                    && self.is_immediate(2)
            }
            EncodingKind::VEX => {
                self.count() == 4
                    && self.kind(0) == Some(OpCodeOperandKind::xmm_reg)
                    && self.kind(1) == Some(OpCodeOperandKind::xmm_vvvv)
                    && self.scalar(2).is_some()
                    && self.is_immediate(3)
            }
            _ => false,
        }
    }

    pub(super) fn is_vector_extract(self) -> bool {
        matches!(
            self.info.encoding(),
            EncodingKind::Legacy | EncodingKind::VEX
        ) && self.count() == 3
            && self.scalar(0).is_some()
            && matches!(
                self.kind(1),
                Some(OpCodeOperandKind::xmm_reg | OpCodeOperandKind::xmm_rm)
            )
            && self.is_immediate(2)
    }

    pub(super) fn is_vector_byte_mask(self) -> bool {
        self.count() == 2
            && matches!(self.register(0), Some(32 | 64))
            && matches!(
                self.kind(1),
                Some(
                    OpCodeOperandKind::xmm_reg
                        | OpCodeOperandKind::xmm_rm
                        | OpCodeOperandKind::ymm_reg
                        | OpCodeOperandKind::ymm_rm
                )
            )
    }

    pub(super) fn is_vector_sign_mask(self) -> bool {
        matches!(
            self.info.encoding(),
            EncodingKind::Legacy | EncodingKind::VEX
        ) && self.count() == 2
            && matches!(self.register(0), Some(32 | 64))
            && matches!(
                self.kind(1),
                Some(
                    OpCodeOperandKind::xmm_reg
                        | OpCodeOperandKind::xmm_rm
                        | OpCodeOperandKind::ymm_reg
                        | OpCodeOperandKind::ymm_rm
                )
            )
    }

    pub(super) fn is_full_xmm_move(self) -> bool {
        matches!(
            self.info.encoding(),
            EncodingKind::Legacy | EncodingKind::VEX
        ) && self.count() == 2
            && matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::xmm_reg),
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm)
                ) | (
                    Some(OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm),
                    Some(OpCodeOperandKind::xmm_reg)
                )
            )
    }

    pub(super) fn is_full_ymm_move(self) -> bool {
        self.info.encoding() == EncodingKind::VEX
            && self.count() == 2
            && matches!(
                (self.kind(0), self.kind(1)),
                (
                    Some(OpCodeOperandKind::ymm_reg),
                    Some(OpCodeOperandKind::ymm_or_mem | OpCodeOperandKind::ymm_rm)
                ) | (
                    Some(OpCodeOperandKind::ymm_or_mem | OpCodeOperandKind::ymm_rm),
                    Some(OpCodeOperandKind::ymm_reg)
                )
            )
    }

    pub(super) fn is_xmm_memory_load(self) -> bool {
        matches!(
            self.info.encoding(),
            EncodingKind::Legacy | EncodingKind::VEX
        ) && self.count() == 2
            && self.kind(0) == Some(OpCodeOperandKind::xmm_reg)
            && self.is_memory(1)
            && self.scalar(1) == Some(128)
    }

    pub(super) fn is_ymm_memory_load(self) -> bool {
        self.info.encoding() == EncodingKind::VEX
            && self.count() == 2
            && self.kind(0) == Some(OpCodeOperandKind::ymm_reg)
            && self.is_memory(1)
            && self.scalar(1) == Some(256)
    }

    pub(super) fn is_vector_memory_store(self) -> bool {
        matches!(
            self.info.encoding(),
            EncodingKind::Legacy | EncodingKind::VEX
        ) && self.count() == 2
            && self.is_memory(0)
            && matches!(
                self.kind(1),
                Some(OpCodeOperandKind::xmm_reg | OpCodeOperandKind::ymm_reg)
            )
    }
}

fn scalar_register(kind: OpCodeOperandKind) -> Option<u32> {
    Some(match kind {
        OpCodeOperandKind::r8_or_mem
        | OpCodeOperandKind::r8_reg
        | OpCodeOperandKind::r8_opcode
        | OpCodeOperandKind::al
        | OpCodeOperandKind::cl => 8,
        OpCodeOperandKind::r16_or_mem
        | OpCodeOperandKind::r16_reg
        | OpCodeOperandKind::r16_reg_mem
        | OpCodeOperandKind::r16_rm
        | OpCodeOperandKind::r16_opcode
        | OpCodeOperandKind::ax
        | OpCodeOperandKind::dx => 16,
        OpCodeOperandKind::r32_or_mem
        | OpCodeOperandKind::r32_or_mem_mpx
        | OpCodeOperandKind::r32_reg
        | OpCodeOperandKind::r32_reg_mem
        | OpCodeOperandKind::r32_rm
        | OpCodeOperandKind::r32_opcode
        | OpCodeOperandKind::r32_vvvv
        | OpCodeOperandKind::eax => 32,
        OpCodeOperandKind::r64_or_mem
        | OpCodeOperandKind::r64_or_mem_mpx
        | OpCodeOperandKind::r64_reg
        | OpCodeOperandKind::r64_reg_mem
        | OpCodeOperandKind::r64_rm
        | OpCodeOperandKind::r64_opcode
        | OpCodeOperandKind::r64_vvvv
        | OpCodeOperandKind::rax => 64,
        _ => return None,
    })
}

fn memory_operand(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::mem_offs
            | OpCodeOperandKind::mem
            | OpCodeOperandKind::r8_or_mem
            | OpCodeOperandKind::r16_or_mem
            | OpCodeOperandKind::r32_or_mem
            | OpCodeOperandKind::r64_or_mem
    )
}

fn immediate(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::imm4_m2z
            | OpCodeOperandKind::imm8
            | OpCodeOperandKind::imm8_const_1
            | OpCodeOperandKind::imm8sex16
            | OpCodeOperandKind::imm8sex32
            | OpCodeOperandKind::imm8sex64
            | OpCodeOperandKind::imm16
            | OpCodeOperandKind::imm32
            | OpCodeOperandKind::imm32sex64
            | OpCodeOperandKind::imm64
    )
}

fn near_branch(kind: OpCodeOperandKind) -> bool {
    matches!(
        kind,
        OpCodeOperandKind::br16_1
            | OpCodeOperandKind::br32_1
            | OpCodeOperandKind::br64_1
            | OpCodeOperandKind::br16_2
            | OpCodeOperandKind::br32_4
            | OpCodeOperandKind::br64_4
    )
}
