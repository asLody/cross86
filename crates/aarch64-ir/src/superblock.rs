use alloc::vec::Vec;
use core::num::NonZeroU32;

use crate::FlagValue;
use crate::recovery::RecoveryRange;
use crate::state::StateWriteRange;
use crate::{
    AccessSize, Arena, ArenaId, BlockId, FlagMask, FlagRecovery, FpBinaryForm, FpBinaryKind,
    FpBinaryOp, GuestMode, GuestSource, InstId, MemoryAccess, MemoryId, NzcvControl, OpProperties,
    Opcode, RecoveryValue, SourceId, StateWrite, Type, ValueId,
};

pub(crate) mod hints {
    use crate::Opcode;

    pub(crate) const ALIGNMENT_CHECK: u32 = 1 << 0;
    pub(crate) const X87: u32 = 1 << 1;
    pub(crate) const YMM_HIGH: u32 = 1 << 2;
    pub(crate) const GUEST_ADDRESS: u32 = 1 << 3;
    pub(crate) const AND: u32 = 1 << 4;
    pub(crate) const ADD_SUB: u32 = 1 << 5;
    pub(crate) const SIGN_EXTEND: u32 = 1 << 6;
    pub(crate) const MULTIPLY_RECOVERY: u32 = 1 << 7;
    pub(crate) const BRANCH: u32 = 1 << 8;
    pub(crate) const BRANCH_EXIT: u32 = 1 << 9;
    pub(crate) const CARRY_INVERT: u32 = 1 << 10;
    pub(crate) const AUX_FLAG_STORE: u32 = 1 << 11;
    pub(crate) const WORD_OVERHEAD: u32 = 1 << 12;
    pub(crate) const SIGNED_MUL_RFLAGS: u32 = 1 << 13;
    pub(crate) const ALIAS: u32 = 1 << 14;
    pub(crate) const SHIFT: u32 = 1 << 15;
    pub(crate) const SIGNED_SHIFT_RIGHT: u32 = 1 << 16;

    pub(crate) const OPCODE_HINTS: [u32; Opcode::COUNT] = {
        let mut table = [0_u32; Opcode::COUNT];
        let mut index = 0;
        while index < Opcode::COUNT {
            let opcode = Opcode::ALL[index];
            table[opcode as usize] = match opcode {
                Opcode::AlignmentCheck => ALIGNMENT_CHECK,
                Opcode::X87ReadStack | Opcode::X87BinaryValue => X87 | WORD_OVERHEAD,
                Opcode::X87Push
                | Opcode::X87PushConstant
                | Opcode::X87LoadInteger
                | Opcode::X87CopyPush
                | Opcode::X87BinaryInteger
                | Opcode::X87StoreStack
                | Opcode::X87StoreMemory
                | Opcode::X87CompareStack
                | Opcode::X87CompareValue
                | Opcode::X87CompareInteger
                | Opcode::X87StoreInteger
                | Opcode::X87Unary
                | Opcode::X87Test
                | Opcode::X87ConditionalMove
                | Opcode::X87Stack
                | Opcode::X87SetCondition
                | Opcode::X87ClearTags
                | Opcode::X87ReadStatus
                | Opcode::X87ReadTagWord
                | Opcode::X87WriteControl
                | Opcode::X87CheckExceptions
                | Opcode::X87ClearExceptions
                | Opcode::X87Initialize
                | Opcode::X87Complex
                | Opcode::X87LoadExtended
                | Opcode::X87LoadPackedBcd
                | Opcode::X87StoreExtended
                | Opcode::X87StorePackedBcd
                | Opcode::X87LoadEnvironment
                | Opcode::ScalarF64Compare
                | Opcode::ScalarF64ToInt
                | Opcode::X87WindowGuard
                | Opcode::X87ReadRelative
                | Opcode::X87WriteRelative
                | Opcode::X87CommitMeta
                | Opcode::X87ReadRelativeExt80
                | Opcode::X87WriteRelativeExt80
                | Opcode::Ext80Const
                | Opcode::F64ToExt80
                | Opcode::I64ToExt80
                | Opcode::Ext80ToF32
                | Opcode::Ext80ToF64
                | Opcode::Ext80ToInt
                | Opcode::Ext80Unary
                | Opcode::Ext80Binary
                | Opcode::Ext80Compare
                | Opcode::Ext80Select
                | Opcode::ScalarF64FixNan
                | Opcode::PackedStringCompareImplicit
                | Opcode::PackedStringCompareExplicit
                | Opcode::AtomicAddMem
                | Opcode::AtomicSubMem
                | Opcode::AtomicAndMem
                | Opcode::AtomicOrMem
                | Opcode::AtomicXorMem
                | Opcode::AtomicNegMem
                | Opcode::AtomicExchangeMem
                | Opcode::AtomicCompareExchangeMem
                | Opcode::LoadSegmentLimit => WORD_OVERHEAD,
                Opcode::SignedMulRflags => SIGNED_MUL_RFLAGS,
                Opcode::GuestAddress => GUEST_ADDRESS,
                Opcode::And | Opcode::AndWithFlags => AND,
                Opcode::Add | Opcode::Sub | Opcode::AddWithFlags | Opcode::SubWithFlags => ADD_SUB,
                Opcode::SignExtend => SIGN_EXTEND,
                Opcode::CarryInvert => CARRY_INVERT,
                Opcode::StorePf | Opcode::StoreAf => AUX_FLAG_STORE,
                Opcode::ShiftLeft
                | Opcode::ShiftRight
                | Opcode::RotateLeft
                | Opcode::RotateRight => SHIFT,
                Opcode::ShiftRightSigned => SHIFT | SIGNED_SHIFT_RIGHT,
                _ => 0,
            };
            index += 1;
        }
        table
    };
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum BlockBuildState {
    Fresh,
    Open,
    Sealed,
}

/// One control-flow edge.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Edge {
    block: BlockId,
}

impl Edge {
    #[must_use]
    pub(crate) const fn new(block: BlockId) -> Self {
        Self { block }
    }

    #[must_use]
    pub const fn block(self) -> BlockId {
        self.block
    }
}

/// Reason translated execution leaves a superblock.
#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum TrapKind {
    DivideError,
    Breakpoint,
    Debug,
    BoundRange,
    Overflow,
    InvalidOpcode,
    GeneralProtection { error_code: u16 },
}

impl TrapKind {
    const GENERAL_PROTECTION: u64 = 1 << 16;

    #[must_use]
    pub const fn encode(self) -> u64 {
        match self {
            Self::DivideError => 0,
            Self::Breakpoint => 1,
            Self::Debug => 2,
            Self::BoundRange => 3,
            Self::Overflow => 4,
            Self::InvalidOpcode => 5,
            Self::GeneralProtection { error_code } => Self::GENERAL_PROTECTION | error_code as u64,
        }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        Some(match encoded {
            0 => Self::DivideError,
            1 => Self::Breakpoint,
            2 => Self::Debug,
            3 => Self::BoundRange,
            4 => Self::Overflow,
            5 => Self::InvalidOpcode,
            Self::GENERAL_PROTECTION..=0x1_ffff => Self::GeneralProtection {
                error_code: encoded as u16,
            },
            _ => return None,
        })
    }
}

/// Reason translated execution leaves a superblock.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ExitReason {
    Direct,
    /// Guest state changed how the next instruction must be executed.
    ///
    /// Unlike a direct transfer, this edge must return to the frontend instead
    /// of linking to translated code so execution policy can be resampled.
    StateChange,
    Indirect,
    Call,
    Return,
    Syscall(SyscallAbi),
    Cpuid,
    Xsave(XsaveFormat),
    Xrstor,
    StateSave(LegacyStateFormat),
    StateRestore(LegacyStateFormat),
    EnvironmentCall(u8),
    IntegerDivide {
        size: AccessSize,
        signedness: crate::Signedness,
    },
    Trap(TrapKind),
}

/// Architectural layout used by legacy x87/SSE state transfer instructions.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum LegacyStateFormat {
    Fx,
    X87Word,
    X87Dword,
}

/// XSAVE-family image format. XSAVEC uses the compacted header.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum XsaveFormat {
    Standard,
    Compact,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum SyscallAbi {
    X86,
    X86_64,
}

/// Target associated with a superblock exit.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ExitTarget {
    None,
    Guest(u64),
    Value(ValueId),
}

/// Destination of one conditional branch arm.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BranchTarget {
    Block(Edge),
    Exit {
        reason: ExitReason,
        target: ExitTarget,
    },
}

/// Condition consumed by a block terminator.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BranchCondition {
    /// Branch when a scalar condition value is non-zero.
    Value(ValueId),
    /// Branch from an integer comparison emitted at the terminator.
    Compare {
        lhs: ValueId,
        rhs: ValueId,
        condition: crate::NzcvCondition,
    },
    /// Branch directly from the current AArch64 NZCV state.
    Nzcv(crate::NzcvCondition),
    /// Compile-time branch condition.
    Constant(bool),
}

impl BranchCondition {
    #[must_use]
    pub fn clobbers_nzcv(self, superblock: &SuperBlock) -> bool {
        match self {
            Self::Compare {
                lhs,
                rhs,
                condition: crate::NzcvCondition::Equal | crate::NzcvCondition::NotEqual,
            } => {
                superblock.immediate_value(lhs) != Some(0)
                    && superblock.immediate_value(rhs) != Some(0)
            }
            Self::Compare { .. } => true,
            Self::Value(_) | Self::Nzcv(_) | Self::Constant(_) => false,
        }
    }
}

impl From<ValueId> for BranchCondition {
    fn from(value: ValueId) -> Self {
        Self::Value(value)
    }
}

impl BranchTarget {
    #[must_use]
    pub const fn edge(self) -> Option<Edge> {
        match self {
            Self::Block(edge) => Some(edge),
            Self::Exit { .. } => None,
        }
    }
}

/// Terminal operation of an IR block.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum TerminatorKind {
    Jump(Edge),
    Branch {
        condition: BranchCondition,
        taken: BranchTarget,
        skipped: BranchTarget,
    },
    Call {
        target: ExitTarget,
        return_address: ValueId,
    },
    Exit {
        reason: ExitReason,
        target: ExitTarget,
    },
}

impl TerminatorKind {
    /// Internal CFG edges in taken-then-skipped order, without deduplication.
    pub(crate) fn edges(self) -> impl Iterator<Item = Edge> {
        match self {
            Self::Jump(edge) => [Some(edge), None],
            Self::Branch { taken, skipped, .. } => [taken.edge(), skipped.edge()],
            Self::Call { .. } | Self::Exit { .. } => [None; 2],
        }
        .into_iter()
        .flatten()
    }

    /// SSA uses in condition-then-target order, including repeated values.
    pub(crate) fn values(self) -> impl Iterator<Item = ValueId> {
        let exit_value = |target| match target {
            ExitTarget::Value(value) => Some(value),
            ExitTarget::None | ExitTarget::Guest(_) => None,
        };
        let branch_value = |target| match target {
            BranchTarget::Exit { target, .. } => exit_value(target),
            BranchTarget::Block(_) => None,
        };
        match self {
            Self::Jump(_) => [None; 4],
            Self::Branch {
                condition,
                taken,
                skipped,
            } => {
                let [lhs, rhs] = match condition {
                    BranchCondition::Value(value) => [Some(value), None],
                    BranchCondition::Compare { lhs, rhs, .. } => [Some(lhs), Some(rhs)],
                    BranchCondition::Nzcv(_) | BranchCondition::Constant(_) => [None; 2],
                };
                [lhs, rhs, branch_value(taken), branch_value(skipped)]
            }
            Self::Call {
                target,
                return_address,
            } => [exit_value(target), Some(return_address), None, None],
            Self::Exit { target, .. } => [exit_value(target), None, None, None],
        }
        .into_iter()
        .flatten()
    }
}

/// Block terminator with its precise guest source.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Terminator {
    source: Option<SourceId>,
    kind: TerminatorKind,
    exit_carry_inverted: bool,
}

impl Terminator {
    #[must_use]
    pub(crate) const fn new(source: Option<SourceId>, kind: TerminatorKind) -> Self {
        Self {
            source,
            kind,
            exit_carry_inverted: false,
        }
    }

    #[must_use]
    pub const fn source(self) -> Option<SourceId> {
        self.source
    }

    #[must_use]
    pub const fn kind(self) -> TerminatorKind {
        self.kind
    }

    /// Whether an out-of-line exit edge must restore canonical x86 CF polarity.
    #[must_use]
    pub const fn exit_carry_inverted(self) -> bool {
        self.exit_carry_inverted
    }

    pub(crate) fn invert_exit_carry(&mut self) {
        self.exit_carry_inverted = !self.exit_carry_inverted;
    }

    pub(crate) fn kind_mut(&mut self) -> &mut TerminatorKind {
        &mut self.kind
    }
}

/// One basic block in superblock order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Block {
    pub(crate) first_inst: u32,
    pub(crate) inst_count: u32,
    pub(crate) entry_source: Option<SourceId>,
    pub(crate) terminator: Option<Terminator>,
    pub(crate) taken_pf: Option<FlagValue>,
    pub(crate) taken_af: Option<FlagValue>,
    pub(crate) skipped_pf: Option<FlagValue>,
    pub(crate) skipped_af: Option<FlagValue>,
    pub(crate) build_state: BlockBuildState,
}

impl Block {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            first_inst: 0,
            inst_count: 0,
            entry_source: None,
            terminator: None,
            taken_pf: None,
            taken_af: None,
            skipped_pf: None,
            skipped_af: None,
            build_state: BlockBuildState::Fresh,
        }
    }

    #[must_use]
    pub const fn instruction_count(&self) -> u32 {
        self.inst_count
    }

    #[must_use]
    pub const fn entry_source(&self) -> Option<SourceId> {
        self.entry_source
    }

    #[must_use]
    pub const fn terminator(&self) -> Option<Terminator> {
        self.terminator
    }
}

/// Compact semantic operation header.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct Instruction {
    opcode: Opcode,
    operand_count: u8,
    result_count: u8,
    operand_start: u32,
    result_start: u32,
    source: Option<SourceId>,
    inline_operands: [ValueId; 2],
    aux: u64,
}

impl Instruction {
    const INLINE_OPERANDS: u32 = u32::MAX;
    const EMPTY_VALUE: ValueId = ValueId::from_raw(NonZeroU32::MIN);

    #[must_use]
    pub(crate) fn new(
        opcode: Opcode,
        operands: &[ValueId],
        result_count: u8,
        operand_start: u32,
        result_start: u32,
        source: Option<SourceId>,
        aux: u64,
    ) -> Self {
        let inline = operands.len() <= 2;
        Self {
            opcode,
            operand_count: operands.len() as u8,
            result_count,
            operand_start: if inline {
                Self::INLINE_OPERANDS
            } else {
                operand_start
            },
            result_start,
            source,
            inline_operands: if inline {
                [
                    operands.first().copied().unwrap_or(Self::EMPTY_VALUE),
                    operands.get(1).copied().unwrap_or(Self::EMPTY_VALUE),
                ]
            } else {
                [Self::EMPTY_VALUE; 2]
            },
            aux,
        }
    }

    #[must_use]
    #[inline]
    pub const fn opcode(self) -> Opcode {
        self.opcode
    }

    #[must_use]
    #[inline]
    pub const fn properties(self) -> OpProperties {
        let properties = self.opcode.properties();
        if properties.contains(OpProperties::IMPLICIT_NZCV_CLOBBER) {
            if matches!(
                self.opcode,
                Opcode::Icmp | Opcode::SelectCmp | Opcode::SelectTest
            ) && let Some(control) = NzcvControl::decode(self.aux)
                && !control.preserve_nzcv()
            {
                return properties.without(OpProperties::IMPLICIT_NZCV_CLOBBER);
            }
            if matches!(self.opcode, Opcode::UnsignedDivideWide) && (self.aux & 1) != 0 {
                return properties.without(OpProperties::IMPLICIT_NZCV_CLOBBER);
            }
            if matches!(self.opcode, Opcode::Abs) && self.aux != 0 {
                return properties.without(OpProperties::IMPLICIT_NZCV_CLOBBER);
            }
            if self.opcode.is_ext80_discardable_nzcv()
                && (self.aux & crate::EXT80_DISCARD_NZCV_BIT) != 0
            {
                return properties.without(OpProperties::IMPLICIT_NZCV_CLOBBER);
            }
            if matches!(self.opcode, Opcode::Ext80Binary)
                && matches!(
                    crate::X87BinaryKind::decode_u64(self.aux & !crate::EXT80_DISCARD_NZCV_BIT),
                    Some(crate::X87BinaryKind::Divide)
                )
            {
                return properties.without(OpProperties::IMPLICIT_NZCV_CLOBBER);
            }
            if matches!(self.opcode, Opcode::VectorFpBinary)
                && let Some(operation) = FpBinaryOp::decode(self.aux)
                && !(matches!(operation.form(), FpBinaryForm::Scalar)
                    && matches!(operation.kind(), FpBinaryKind::Min | FpBinaryKind::Max))
            {
                return properties.without(OpProperties::IMPLICIT_NZCV_CLOBBER);
            }
        }
        properties
    }

    #[must_use]
    #[inline]
    pub const fn operand_count(self) -> u8 {
        self.operand_count
    }

    #[must_use]
    #[inline]
    pub const fn result_count(self) -> u8 {
        self.result_count
    }

    #[must_use]
    #[inline]
    pub const fn source(self) -> Option<SourceId> {
        self.source
    }

    #[must_use]
    #[inline]
    pub const fn aux(self) -> u64 {
        self.aux
    }

    #[must_use]
    #[inline]
    pub(crate) fn operands<'a>(&'a self, external: &'a [ValueId]) -> Option<&'a [ValueId]> {
        let count = self.operand_count as usize;
        if self.operand_start == Self::INLINE_OPERANDS {
            return self.inline_operands.get(..count);
        }
        slice(external, self.operand_start, self.operand_count as u16)
    }

    fn operands_mut<'a>(&'a mut self, external: &'a mut [ValueId]) -> Option<&'a mut [ValueId]> {
        let count = self.operand_count as usize;
        if self.operand_start == Self::INLINE_OPERANDS {
            return self.inline_operands.get_mut(..count);
        }
        let start = self.operand_start as usize;
        external.get_mut(start..start.checked_add(count)?)
    }

    #[must_use]
    pub const fn result_start(self) -> u32 {
        self.result_start
    }

    pub(crate) fn replace_opcode(&mut self, opcode: Opcode, aux: u64) {
        self.rewrite(opcode, self.operand_count, aux);
    }

    pub(crate) fn discard_results(&mut self, opcode: Opcode, aux: u64) {
        debug_assert_eq!(opcode.signature().results(), 0);
        debug_assert!(opcode.signature().accepts(self.operand_count, 0));
        self.opcode = opcode;
        self.result_count = 0;
        self.aux = aux;
    }

    pub(crate) fn rewrite(&mut self, opcode: Opcode, operand_count: u8, aux: u64) {
        debug_assert_eq!(
            opcode.signature().results(),
            self.opcode.signature().results()
        );
        debug_assert!(opcode.signature().accepts(operand_count, self.result_count));
        self.opcode = opcode;
        self.operand_count = operand_count;
        self.aux = aux;
    }

    pub(crate) fn remove(&mut self) {
        self.opcode = Opcode::Nop;
        self.operand_count = 0;
        self.aux = 0;
    }
}

/// Definition of an SSA value.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ValueDef {
    Instruction { inst: InstId, result: u16 },
    Alias { value: ValueId },
}

/// Compact SSA value record.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct Value {
    owner: NonZeroU32,
    metadata: u32,
    uses: u32,
}

impl Value {
    const RESULT_MASK: u32 = 0xff;
    const TYPE_SHIFT: u32 = 8;
    const TYPE_MASK: u32 = 0xf << Self::TYPE_SHIFT;
    const STATE_BOUND: u32 = 1 << 12;
    const ALIAS: u32 = 1 << 13;
    const IMMEDIATE: u32 = 1 << 14;
    const GUEST_ADDRESS: u32 = 1 << 15;
    const I32_VIEW: u32 = 1 << 16;
    const VIEW_OP: u32 = 1 << 17;
    const OPCODE_FLAGS: u32 =
        Self::IMMEDIATE | Self::GUEST_ADDRESS | Self::I32_VIEW | Self::VIEW_OP;

    #[must_use]
    #[inline(always)]
    pub(crate) const fn opcode_flags(opcode: Opcode, result: u16, ty: Type) -> u32 {
        if result != 0 {
            return 0;
        }
        match opcode {
            Opcode::Immediate => Self::IMMEDIATE,
            Opcode::GuestAddress => Self::GUEST_ADDRESS,
            Opcode::Copy
            | Opcode::Truncate
            | Opcode::Extract
            | Opcode::ZeroExtend
            | Opcode::SignExtend => {
                if matches!(ty, Type::I32 | Type::Address32) {
                    Self::I32_VIEW | Self::VIEW_OP
                } else {
                    Self::VIEW_OP
                }
            }
            _ => 0,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn instruction(inst: InstId, result: u16, ty: Type) -> Self {
        assert!(result as u32 <= Self::RESULT_MASK);
        Self {
            owner: inst.raw(),
            metadata: (result as u32) | ((ty as u32) << Self::TYPE_SHIFT),
            uses: 0,
        }
    }

    #[must_use]
    #[inline(always)]
    pub(crate) const fn for_opcode(inst: InstId, result: u16, ty: Type, opcode: Opcode) -> Self {
        assert!(result as u32 <= Self::RESULT_MASK);
        Self {
            owner: inst.raw(),
            metadata: (result as u32)
                | ((ty as u32) << Self::TYPE_SHIFT)
                | Self::opcode_flags(opcode, result, ty),
            uses: 0,
        }
    }

    #[must_use]
    pub(crate) const fn alias(value: ValueId, ty: Type) -> Self {
        Self {
            owner: value.raw(),
            metadata: ((ty as u32) << Self::TYPE_SHIFT) | Self::ALIAS,
            uses: 0,
        }
    }

    #[must_use]
    #[inline(always)]
    pub fn ty(self) -> Type {
        const TYPES: [Type; 16] = [
            Type::I8,
            Type::I16,
            Type::I32,
            Type::I64,
            Type::F32,
            Type::F64,
            Type::V128,
            Type::Flags,
            Type::Address32,
            Type::Address64,
            Type::I8,
            Type::I8,
            Type::I8,
            Type::I8,
            Type::I8,
            Type::I8,
        ];
        let tag = ((self.metadata & Self::TYPE_MASK) >> Self::TYPE_SHIFT) as usize;
        debug_assert!(tag <= 9);
        TYPES[tag]
    }

    #[must_use]
    #[inline]
    pub const fn definition(self) -> ValueDef {
        if self.metadata & Self::ALIAS != 0 {
            ValueDef::Alias {
                value: ValueId::from_raw(self.owner),
            }
        } else {
            ValueDef::Instruction {
                inst: InstId::from_raw(self.owner),
                result: (self.metadata & Self::RESULT_MASK) as u16,
            }
        }
    }

    #[must_use]
    #[inline]
    pub const fn is_alias(self) -> bool {
        self.metadata & Self::ALIAS != 0
    }

    #[must_use]
    #[inline]
    pub const fn is_immediate(self) -> bool {
        self.metadata & Self::IMMEDIATE != 0
    }

    #[must_use]
    #[inline]
    pub const fn is_guest_address(self) -> bool {
        self.metadata & Self::GUEST_ADDRESS != 0
    }

    #[must_use]
    #[inline]
    pub const fn needs_read_view(self) -> bool {
        self.metadata & Self::I32_VIEW != 0
    }

    #[must_use]
    #[inline]
    pub const fn is_view_op(self) -> bool {
        self.metadata & Self::VIEW_OP != 0
    }

    #[must_use]
    #[inline]
    pub const fn needs_low_input_resolution(self) -> bool {
        self.metadata & (Self::VIEW_OP | Self::ALIAS) != 0
    }

    #[inline]
    pub(crate) fn clear_opcode_flags(&mut self) {
        self.metadata &= !Self::OPCODE_FLAGS;
    }

    pub(crate) const fn is_state_bound(self) -> bool {
        self.metadata & Self::STATE_BOUND != 0
    }

    pub(crate) fn mark_state_bound(&mut self) {
        self.metadata |= Self::STATE_BOUND;
    }

    pub(crate) fn mark_immediate(&mut self) {
        self.metadata = (self.metadata & !Self::OPCODE_FLAGS) | Self::IMMEDIATE;
    }

    pub(crate) fn set_type(&mut self, ty: Type) {
        self.metadata = (self.metadata & !Self::TYPE_MASK) | ((ty as u32) << Self::TYPE_SHIFT);
    }

    pub(crate) fn set_alias(&mut self, value: ValueId) {
        self.owner = value.raw();
        self.metadata = (self.metadata & !(Self::RESULT_MASK | Self::OPCODE_FLAGS)) | Self::ALIAS;
    }

    #[must_use]
    pub const fn use_count(self) -> u32 {
        self.uses
    }

    fn retain(&mut self) {
        self.uses = self
            .uses
            .checked_add(1)
            .unwrap_or_else(|| panic!("SSA value use count overflow"));
    }

    fn release(&mut self) {
        self.uses = self
            .uses
            .checked_sub(1)
            .unwrap_or_else(|| panic!("SSA value use count underflow"));
    }
}

/// Complete, allocation-compact semantic superblock.
#[derive(Clone, Debug)]
pub struct SuperBlock {
    pub(crate) mode: GuestMode,
    pub(crate) blocks: Arena<Block, BlockId>,
    pub(crate) instructions: Arena<Instruction, InstId>,
    pub(crate) recoveries: Vec<Option<FlagRecovery>>,
    pub(crate) recovery_ranges: Vec<RecoveryRange>,
    pub(crate) recovery_values: Vec<RecoveryValue>,
    pub(crate) exit_state_ranges: Vec<StateWriteRange>,
    pub(crate) exit_state_writes: Vec<StateWrite>,
    pub(crate) values: Arena<Value, ValueId>,
    pub(crate) sources: Arena<GuestSource, SourceId>,
    pub(crate) memory: Arena<MemoryAccess, MemoryId>,
    pub(crate) operands: Vec<ValueId>,
    pub(crate) entry: BlockId,
    pub(crate) primary: BlockId,
    pub(crate) hints: u32,
}

impl SuperBlock {
    #[inline]
    pub(crate) const fn has_hint(&self, mask: u32) -> bool {
        self.hints & mask != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_aux_flag_store(&self) -> bool {
        self.has_hint(hints::AUX_FLAG_STORE)
    }

    #[inline]
    #[must_use]
    pub const fn has_word_overhead(&self) -> bool {
        self.has_hint(hints::WORD_OVERHEAD)
    }

    #[inline]
    #[must_use]
    pub const fn has_signed_mul_rflags(&self) -> bool {
        self.has_hint(hints::SIGNED_MUL_RFLAGS)
    }

    #[inline]
    #[must_use]
    pub const fn has_alias(&self) -> bool {
        self.has_hint(hints::ALIAS)
    }

    pub fn recycle(self, pool: &crate::BufferPool) {
        pool.give_ir_blocks(self.blocks.into_buffer());
        pool.give_ir_instructions(self.instructions.into_buffer());
        pool.give_ir_recoveries(self.recoveries);
        pool.give_ir_recovery_ranges(self.recovery_ranges);
        pool.give_ir_recovery_values(self.recovery_values);
        pool.give_ir_exit_state_ranges(self.exit_state_ranges);
        pool.give_ir_exit_state_writes(self.exit_state_writes);
        pool.give_ir_values(self.values.into_buffer());
        pool.give_ir_sources(self.sources.into_buffer());
        pool.give_ir_memory(self.memory.into_buffer());
        pool.give_values(self.operands);
    }

    #[must_use]
    pub const fn mode(&self) -> GuestMode {
        self.mode
    }

    #[must_use]
    pub const fn entry(&self) -> BlockId {
        self.entry
    }

    /// Returns the primary guest block.
    #[must_use]
    pub const fn primary_block(&self) -> BlockId {
        self.primary
    }

    /// Returns whether `block` starts an independent CFG component.
    ///
    /// Other decoded guest entries reconstruct state from the entry ABI and
    /// therefore form separate roots of the control-flow forest.
    #[must_use]
    pub fn is_cfg_root(&self, block: BlockId) -> bool {
        block == self.entry
            || (block != self.primary && self.block(block).and_then(Block::entry_source).is_some())
    }

    /// Iterates the roots of the control-flow forest, primary component first.
    pub fn cfg_roots(&self) -> impl Iterator<Item = BlockId> + '_ {
        core::iter::once(self.entry).chain(
            self.blocks()
                .map(|(block, _)| block)
                .filter(|&block| block != self.entry && self.is_cfg_root(block)),
        )
    }

    pub fn blocks(&self) -> impl Iterator<Item = (BlockId, &Block)> {
        self.blocks.iter_enumerated()
    }

    #[must_use]
    pub fn block(&self, id: BlockId) -> Option<&Block> {
        self.blocks.get(id)
    }

    #[must_use]
    pub fn exit_state(&self, block: BlockId) -> &[StateWrite] {
        let Some(range) = self.exit_state_ranges.get(block.index()).copied() else {
            return &[];
        };
        let Some((start, end)) = range.indices() else {
            return &[];
        };
        self.exit_state_writes.get(start..end).unwrap_or(&[])
    }

    pub fn branch_flags(
        &self,
        block: BlockId,
        taken: bool,
    ) -> impl Iterator<Item = (FlagMask, FlagValue)> + use<> {
        let flags = self.blocks.get(block).map_or((None, None), |block| {
            if taken {
                (block.taken_pf, block.taken_af)
            } else {
                (block.skipped_pf, block.skipped_af)
            }
        });
        [
            flags.0.map(|value| (FlagMask::PF, value)),
            flags.1.map(|value| (FlagMask::AF, value)),
        ]
        .into_iter()
        .flatten()
    }

    pub(crate) fn set_branch_flag(
        &mut self,
        block: BlockId,
        taken: bool,
        flag: FlagMask,
        value: FlagValue,
    ) {
        let block = self
            .blocks
            .get_mut(block)
            .unwrap_or_else(|| panic!("branch flag block must exist"));
        match (taken, flag) {
            (true, FlagMask::PF) => block.taken_pf = Some(value),
            (true, FlagMask::AF) => block.taken_af = Some(value),
            (false, FlagMask::PF) => block.skipped_pf = Some(value),
            (false, FlagMask::AF) => block.skipped_af = Some(value),
            _ => panic!("only PF and AF have auxiliary branch values"),
        }
    }

    pub fn instructions(&self) -> impl Iterator<Item = (InstId, &Instruction)> {
        self.instructions.iter_enumerated()
    }

    /// Dense instruction storage for consumers operating on verified IR.
    #[must_use]
    pub fn instruction_slice(&self) -> &[Instruction] {
        self.instructions.as_slice()
    }

    #[must_use]
    pub fn instruction_count(&self) -> usize {
        self.instructions.len()
    }

    #[must_use]
    pub fn block_instructions(&self, block: BlockId) -> Option<impl Iterator<Item = InstId>> {
        self.block_instruction_range(block).map(|range| {
            range.map(|index| {
                let Some(inst) = InstId::from_index(index) else {
                    unreachable!("verified instruction ranges are representable");
                };
                inst
            })
        })
    }

    pub fn block_instruction_range(&self, block: BlockId) -> Option<core::ops::Range<usize>> {
        let block = self.blocks.get(block)?;
        let start = block.first_inst as usize;
        let end = start.checked_add(block.inst_count as usize)?;
        (end <= self.instructions.len()).then_some(start..end)
    }

    /// Dense instruction span for a verified block, together with its first ID index.
    #[must_use]
    pub fn block_instruction_slice(&self, block: BlockId) -> Option<(usize, &[Instruction])> {
        let range = self.block_instruction_range(block)?;
        Some((range.start, &self.instructions.as_slice()[range]))
    }

    #[must_use]
    pub fn instruction(&self, id: InstId) -> Option<&Instruction> {
        self.instructions.get(id)
    }

    #[must_use]
    #[inline]
    pub fn recovery_flags(&self, id: InstId) -> Option<FlagRecovery> {
        let source = self.recovery_source(id)?;
        self.source_recovery(source)
    }

    #[must_use]
    #[inline]
    pub fn instruction_recovery_flags(&self, instruction: Instruction) -> Option<FlagRecovery> {
        let source = instruction.source()?;
        self.source_recovery(source)
    }

    #[must_use]
    #[inline]
    pub fn recovery_values(&self, id: InstId) -> &[RecoveryValue] {
        self.recovery_source(id)
            .map_or(&[], |source| self.source_recovery_values(source))
    }

    pub fn recovery_inputs(&self, id: InstId) -> impl Iterator<Item = ValueId> + '_ {
        let source = self.recovery_source(id);
        let flags = source.and_then(|source| self.source_recovery(source));
        let values = source.map_or(&[][..], |source| self.source_recovery_values(source));
        flags
            .into_iter()
            .flat_map(|flags| flags.values().into_iter().flatten())
            .chain(values.iter().filter_map(|value| value.source().as_value()))
    }

    #[must_use]
    #[inline]
    pub(crate) fn recovery_source(&self, id: InstId) -> Option<SourceId> {
        let instruction = self.instructions.get(id)?;
        instruction
            .properties()
            .contains(OpProperties::MAY_FAULT)
            .then(|| instruction.source())
            .flatten()
    }

    #[must_use]
    #[inline]
    pub(crate) fn source_recovery(&self, source: SourceId) -> Option<FlagRecovery> {
        self.recoveries.get(source.index()).copied().flatten()
    }

    #[must_use]
    #[inline]
    pub fn source_recovery_values(&self, source: SourceId) -> &[RecoveryValue] {
        let Some(range) = self.recovery_ranges.get(source.index()).copied() else {
            return &[];
        };
        let Some((start, end)) = range.indices() else {
            return &[];
        };
        self.recovery_values.get(start..end).unwrap_or(&[])
    }

    #[must_use]
    pub fn value_count(&self) -> usize {
        self.values.len()
    }

    /// Dense SSA value storage for consumers operating on verified IR.
    #[must_use]
    pub fn value_slice(&self) -> &[Value] {
        self.values.as_slice()
    }

    #[must_use]
    pub fn value(&self, id: ValueId) -> Option<&Value> {
        self.values.get(id)
    }

    /// Resolves a zero-code typed alias to its defining SSA value.
    #[must_use]
    pub fn resolve_alias(&self, mut value: ValueId) -> Option<ValueId> {
        loop {
            match self.value(value)?.definition() {
                ValueDef::Alias { value: source } => value = source,
                ValueDef::Instruction { .. } => return Some(value),
            }
        }
    }

    /// Returns the instruction that ultimately defines an SSA value.
    #[must_use]
    pub fn defining_instruction(&self, value: ValueId) -> Option<(InstId, u16)> {
        let value = self.resolve_alias(value)?;
        match self.value(value)?.definition() {
            ValueDef::Instruction { inst, result } => Some((inst, result)),
            ValueDef::Alias { .. } => unreachable!("aliases were resolved"),
        }
    }

    #[must_use]
    pub(crate) fn immediate_value(&self, value: ValueId) -> Option<u64> {
        let (inst, result) = self.defining_instruction(value)?;
        let instruction = self.instruction(inst)?;
        (result == 0 && instruction.opcode() == Opcode::Immediate).then(|| instruction.aux())
    }

    #[must_use]
    pub fn is_state_bound(&self, id: ValueId) -> bool {
        self.values
            .get(id)
            .is_some_and(|value| value.is_state_bound())
    }

    #[must_use]
    pub fn use_count(&self, id: ValueId) -> Option<u32> {
        self.values.get(id).map(|value| value.use_count())
    }

    #[must_use]
    pub fn source(&self, id: SourceId) -> Option<&GuestSource> {
        self.sources.get(id)
    }

    #[must_use]
    pub fn memory_access(&self, id: MemoryId) -> Option<&MemoryAccess> {
        self.memory.get(id)
    }

    #[must_use]
    pub fn operands(&self, inst: InstId) -> Option<&[ValueId]> {
        let instruction = self.instructions.get(inst)?;
        instruction.operands(&self.operands)
    }

    #[must_use]
    #[inline]
    pub fn instruction_operands<'a>(
        &'a self,
        instruction: &'a Instruction,
    ) -> Option<&'a [ValueId]> {
        instruction.operands(&self.operands)
    }

    pub(crate) fn replace_operand(
        &mut self,
        inst: InstId,
        index: usize,
        replacement: ValueId,
    ) -> bool {
        let Some(instruction) = self.instructions.get(inst).copied() else {
            return false;
        };
        let Some(&previous) = instruction
            .operands(&self.operands)
            .and_then(|x| x.get(index))
        else {
            return false;
        };
        if previous == replacement {
            return true;
        }

        self.retain_value(replacement);
        self.release_value(previous);
        let instruction = self
            .instructions
            .get_mut(inst)
            .unwrap_or_else(|| unreachable!("validated instruction remains present"));
        instruction
            .operands_mut(&mut self.operands)
            .unwrap_or_else(|| unreachable!("validated operands remain present"))[index] =
            replacement;
        true
    }

    pub(crate) fn replace_with_operands(
        &mut self,
        inst: InstId,
        opcode: Opcode,
        new_operands: &[ValueId],
        aux: u64,
    ) -> bool {
        let Some(instruction) = self.instructions.get(inst).copied() else {
            return false;
        };
        let Some(old_len) = instruction.operands(&self.operands).map(|ops| ops.len()) else {
            return false;
        };
        if new_operands.len() > usize::from(u8::MAX) {
            return false;
        }
        let external_start = if new_operands.len() > 2 {
            let Ok(start) = u32::try_from(self.operands.len()) else {
                return false;
            };
            self.operands.extend_from_slice(new_operands);
            start
        } else {
            Instruction::INLINE_OPERANDS
        };
        for &value in new_operands {
            self.retain_value(value);
        }
        for i in 0..old_len {
            let old = if instruction.operand_start == Instruction::INLINE_OPERANDS {
                instruction.inline_operands[i]
            } else {
                self.operands[instruction.operand_start as usize + i]
            };
            self.release_value(old);
        }
        let slot = self
            .instructions
            .get_mut(inst)
            .unwrap_or_else(|| unreachable!("validated instruction remains present"));
        slot.opcode = opcode;
        slot.operand_count = new_operands.len() as u8;
        slot.operand_start = external_start;
        if external_start == Instruction::INLINE_OPERANDS {
            slot.inline_operands = [
                new_operands
                    .first()
                    .copied()
                    .unwrap_or(Instruction::EMPTY_VALUE),
                new_operands
                    .get(1)
                    .copied()
                    .unwrap_or(Instruction::EMPTY_VALUE),
            ];
        } else {
            slot.inline_operands = [Instruction::EMPTY_VALUE; 2];
        }
        slot.aux = aux;
        true
    }

    #[inline]
    pub(crate) fn retain_value(&mut self, value: ValueId) {
        let record = self
            .values
            .get_mut(value)
            .unwrap_or_else(|| panic!("retained SSA value must exist"));
        record.retain();
        if let ValueDef::Alias { value: source } = record.definition() {
            self.retain_alias_chain(source);
        }
    }

    #[inline(never)]
    fn retain_alias_chain(&mut self, mut value: ValueId) {
        loop {
            let record = self
                .values
                .get_mut(value)
                .unwrap_or_else(|| panic!("retained SSA value must exist"));
            record.retain();
            let ValueDef::Alias { value: source } = record.definition() else {
                break;
            };
            value = source;
        }
    }

    #[inline]
    pub(crate) fn release_value(&mut self, value: ValueId) {
        let record = self
            .values
            .get_mut(value)
            .unwrap_or_else(|| panic!("released SSA value must exist"));
        record.release();
        if let ValueDef::Alias { value: source } = record.definition() {
            self.release_alias_chain(source);
        }
    }

    #[inline(never)]
    fn release_alias_chain(&mut self, mut value: ValueId) {
        loop {
            let record = self
                .values
                .get_mut(value)
                .unwrap_or_else(|| panic!("released SSA value must exist"));
            record.release();
            let ValueDef::Alias { value: source } = record.definition() else {
                break;
            };
            value = source;
        }
    }

    #[inline]
    pub(crate) fn update_source_recovery_uses<const RETAIN: bool>(&mut self, source: SourceId) {
        let source_index = source.index();
        if let Some(flags) = self.recoveries.get(source_index).copied().flatten()
            && !matches!(flags.recipe(), crate::RecoveryFlags::Native { .. })
        {
            for value in flags.values().into_iter().flatten() {
                if RETAIN {
                    self.retain_value(value);
                } else {
                    self.release_value(value);
                }
            }
        }
        if !self.recovery_values.is_empty()
            && let Some((start, end)) = self
                .recovery_ranges
                .get(source_index)
                .copied()
                .and_then(RecoveryRange::indices)
            && end <= self.recovery_values.len()
        {
            for index in start..end {
                if let Some(value) = self.recovery_values[index].source().as_value() {
                    if RETAIN {
                        self.retain_value(value);
                    } else {
                        self.release_value(value);
                    }
                }
            }
        }
    }

    pub(crate) fn update_recovery_uses<const RETAIN: bool>(&mut self, inst: InstId) {
        if let Some(source) = self.recovery_source(inst) {
            self.update_source_recovery_uses::<RETAIN>(source);
        }
    }

    /// Replace a single-result instruction with a reference to an earlier
    /// value. Its users keep their IDs, including uses in recovery records.
    pub(crate) fn replace_with_alias(
        &mut self,
        inst: InstId,
        result: ValueId,
        replacement: ValueId,
    ) {
        debug_assert_eq!(self.instructions[inst].result_count(), 1);
        debug_assert_eq!(self.result_id(inst, 0), Some(result));
        debug_assert!(replacement.index() < result.index());
        debug_assert_eq!(self.values[result].ty(), self.values[replacement].ty());
        self.remove_instruction(inst);
        for _ in 0..self.values[result].use_count() {
            self.retain_value(replacement);
        }
        self.values[result].set_alias(replacement);
        self.hints |= hints::ALIAS;
        self.instructions[inst].discard_results(Opcode::Nop, 0);
    }

    #[inline]
    pub(crate) fn remove_instruction(&mut self, inst: InstId) {
        let Some(instruction) = self.instructions.get(inst).copied() else {
            return;
        };
        if instruction.opcode() == Opcode::Nop {
            return;
        }
        let operand_count = instruction.operand_count as usize;
        if instruction.operand_start == Instruction::INLINE_OPERANDS {
            for &value in &instruction.inline_operands[..operand_count] {
                self.release_value(value);
            }
        } else {
            let start = instruction.operand_start as usize;
            for offset in 0..operand_count {
                let value = self.operands[start + offset];
                self.release_value(value);
            }
        }
        if instruction.properties().contains(OpProperties::MAY_FAULT) {
            self.update_recovery_uses::<false>(inst);
        }
        let result_start = instruction.result_start as usize;
        let result_count = usize::from(instruction.result_count);
        let values = self.values.as_mut_slice();
        if result_count == 1 {
            if let Some(record) = values.get_mut(result_start) {
                record.clear_opcode_flags();
            }
        } else if result_count != 0
            && let Some(slice) = values.get_mut(result_start..result_start + result_count)
        {
            for record in slice {
                record.clear_opcode_flags();
            }
        }
        self.instructions[inst].remove();
    }

    #[must_use]
    pub fn results(&self, inst: InstId) -> Option<&[Value]> {
        let instruction = self.instructions.get(inst)?;
        let start = instruction.result_start as usize;
        let end = start.checked_add(instruction.result_count as usize)?;
        self.values.as_slice().get(start..end)
    }

    /// Returns the identifier of one instruction result.
    #[must_use]
    pub fn result_id(&self, inst: InstId, result: u16) -> Option<ValueId> {
        let instruction = self.instructions.get(inst)?;
        if result >= u16::from(instruction.result_count) {
            return None;
        }
        let index = (instruction.result_start as usize).checked_add(result as usize)?;
        if index >= self.values.len() {
            return None;
        }
        ValueId::from_index(index)
    }

    /// Iterates the identifiers of all results produced by an instruction.
    pub fn result_ids(&self, inst: InstId) -> Option<impl ExactSizeIterator<Item = ValueId>> {
        let instruction = self.instructions.get(inst)?;
        let start = instruction.result_start as usize;
        let end = start.checked_add(instruction.result_count as usize)?;
        if end > self.values.len() {
            return None;
        }
        Some((start..end).map(|index| {
            ValueId::from_index(index)
                .unwrap_or_else(|| unreachable!("verified result indices are representable"))
        }))
    }
}

fn slice<T>(values: &[T], start: u32, len: u16) -> Option<&[T]> {
    let start = start as usize;
    let end = start.checked_add(len as usize)?;
    values.get(start..end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StateSlot, SuperBlockBuilder};
    use core::mem::size_of;

    #[test]
    fn branch_values_preserve_order_and_repeated_uses() {
        let a = ValueId::from_index(0).unwrap();
        let b = ValueId::from_index(1).unwrap();
        let edge = Edge::new(BlockId::from_index(0).unwrap());
        let targets = [
            (BranchTarget::Block(edge), None),
            (
                BranchTarget::Exit {
                    reason: ExitReason::Direct,
                    target: ExitTarget::None,
                },
                None,
            ),
            (
                BranchTarget::Exit {
                    reason: ExitReason::Direct,
                    target: ExitTarget::Guest(0x1000),
                },
                None,
            ),
            (
                BranchTarget::Exit {
                    reason: ExitReason::Direct,
                    target: ExitTarget::Value(a),
                },
                Some(a),
            ),
            (
                BranchTarget::Exit {
                    reason: ExitReason::Direct,
                    target: ExitTarget::Value(b),
                },
                Some(b),
            ),
        ];
        for (condition, inputs) in [
            (BranchCondition::Constant(false), &[][..]),
            (BranchCondition::Constant(true), &[][..]),
            (BranchCondition::Nzcv(crate::NzcvCondition::Equal), &[][..]),
            (BranchCondition::Value(a), &[a][..]),
            (
                BranchCondition::Compare {
                    lhs: a,
                    rhs: b,
                    condition: crate::NzcvCondition::Equal,
                },
                &[a, b][..],
            ),
            (
                BranchCondition::Compare {
                    lhs: a,
                    rhs: a,
                    condition: crate::NzcvCondition::Equal,
                },
                &[a, a][..],
            ),
        ] {
            for (taken, taken_value) in targets {
                for (skipped, skipped_value) in targets {
                    let kind = TerminatorKind::Branch {
                        condition,
                        taken,
                        skipped,
                    };
                    let mut expected = inputs.to_vec();
                    expected.extend(taken_value);
                    expected.extend(skipped_value);
                    assert_eq!(kind.values().collect::<Vec<_>>(), expected, "{kind:?}");
                }
            }
        }
    }

    #[test]
    fn call_exit_and_jump_values_exclude_static_targets() {
        let value = ValueId::from_index(0).unwrap();
        let edge = Edge::new(BlockId::from_index(0).unwrap());
        assert_eq!(TerminatorKind::Jump(edge).values().count(), 0);
        for (target, inputs) in [
            (ExitTarget::None, &[][..]),
            (ExitTarget::Guest(0x1000), &[][..]),
            (ExitTarget::Value(value), &[value][..]),
        ] {
            let exit = TerminatorKind::Exit {
                reason: ExitReason::Direct,
                target,
            };
            assert_eq!(exit.values().collect::<Vec<_>>(), inputs);
            let call = TerminatorKind::Call {
                target,
                return_address: value,
            };
            let mut expected = inputs.to_vec();
            expected.push(value);
            assert_eq!(call.values().collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn repeated_call_values_are_counted_and_checked() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let address = block.immediate(source, Type::I64, 0x2000).unwrap();
        block
            .call(Some(source), ExitTarget::Value(address), address)
            .unwrap();
        let mut ir = builder.finish().unwrap();
        assert_eq!(ir.values[address].use_count(), 2);
        crate::verify(&ir).unwrap();
        ir.values[address].retain();
        assert_eq!(
            crate::verify(&ir),
            Err(crate::VerifyError::BadUseCount(address))
        );
    }

    #[test]
    fn terminator_edges_preserve_order_and_duplicates() {
        let a = Edge::new(BlockId::from_index(0).unwrap());
        let b = Edge::new(BlockId::from_index(1).unwrap());
        let external = BranchTarget::Exit {
            reason: ExitReason::Direct,
            target: ExitTarget::Guest(0x1000),
        };
        for (taken, skipped, expected) in [
            (BranchTarget::Block(a), BranchTarget::Block(b), &[a, b][..]),
            (BranchTarget::Block(b), BranchTarget::Block(a), &[b, a][..]),
            (BranchTarget::Block(a), BranchTarget::Block(a), &[a, a][..]),
            (BranchTarget::Block(a), external, &[a][..]),
            (external, BranchTarget::Block(b), &[b][..]),
            (external, external, &[][..]),
        ] {
            let kind = TerminatorKind::Branch {
                condition: BranchCondition::Constant(true),
                taken,
                skipped,
            };
            assert_eq!(kind.edges().collect::<Vec<_>>(), expected);
        }
        assert_eq!(TerminatorKind::Jump(a).edges().collect::<Vec<_>>(), &[a]);
        let value = ValueId::from_index(0).unwrap();
        for target in [
            ExitTarget::None,
            ExitTarget::Guest(0x1000),
            ExitTarget::Value(value),
        ] {
            assert_eq!(
                TerminatorKind::Exit {
                    reason: ExitReason::Direct,
                    target
                }
                .edges()
                .count(),
                0
            );
            assert_eq!(
                TerminatorKind::Call {
                    target,
                    return_address: value
                }
                .edges()
                .count(),
                0
            );
        }
    }

    #[test]
    fn recovery_inputs_keep_flags_first_and_ignore_state_sources() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let fault_source = builder.add_source(GuestSource::new(0x1004)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let a = block.immediate(source, Type::I64, 1).unwrap();
        let b = block.immediate(source, Type::I64, 2).unwrap();
        block
            .set_statepoint(
                fault_source,
                FlagRecovery::new(
                    crate::RecoveryFlags::Shift {
                        input: a,
                        result: b,
                        count: a,
                        bits: 64,
                        shift: crate::ShiftType::Lsl,
                        native_carry_inverted: false,
                    },
                    false,
                ),
                [
                    RecoveryValue::new(StateSlot::Gpr(0), b),
                    RecoveryValue::from_state(StateSlot::Gpr(1), StateSlot::Gpr(2)),
                    RecoveryValue::new(StateSlot::Gpr(3), a),
                ],
            )
            .unwrap();
        block.interrupt_poll(fault_source).unwrap();
        let nonfault = block.immediate(fault_source, Type::I64, 3).unwrap();
        block
            .exit(
                Some(fault_source),
                ExitReason::Direct,
                ExitTarget::Guest(0x2000),
            )
            .unwrap();
        let ir = builder.finish().unwrap();
        let (poll, _) = ir
            .instructions()
            .find(|(_, inst)| inst.opcode() == Opcode::InterruptPoll)
            .unwrap();
        assert_eq!(
            ir.recovery_inputs(poll).collect::<Vec<_>>(),
            [a, b, a, b, a]
        );
        let (inst, _) = ir.defining_instruction(nonfault).unwrap();
        assert_eq!(ir.recovery_inputs(inst).count(), 0);
        assert_eq!(
            ir.recovery_inputs(InstId::from_index(ir.instruction_count()).unwrap())
                .count(),
            0
        );
        assert_eq!(ir.values[a].use_count(), 3);
        assert_eq!(ir.values[b].use_count(), 2);
    }

    #[test]
    fn removing_shared_recovery_keeps_alias_use_counts_balanced() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let fault_source = builder.add_source(GuestSource::new(0x1004)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let value = block.immediate(source, Type::I64, 1).unwrap();
        let alias = block.register_view(value, Type::I64).unwrap();
        block
            .set_statepoint(
                fault_source,
                FlagRecovery::new(
                    crate::RecoveryFlags::Bzhi {
                        result: alias,
                        index: alias,
                        bits: 64,
                    },
                    false,
                ),
                [
                    RecoveryValue::new(StateSlot::Gpr(0), alias),
                    RecoveryValue::from_state(StateSlot::Gpr(1), StateSlot::Gpr(2)),
                ],
            )
            .unwrap();
        block.interrupt_poll(fault_source).unwrap();
        block.interrupt_poll(fault_source).unwrap();
        block
            .exit(
                Some(fault_source),
                ExitReason::Direct,
                ExitTarget::Value(value),
            )
            .unwrap();
        let mut ir = builder.finish().unwrap();
        let polls: Vec<_> = ir
            .instructions()
            .filter_map(|(inst, record)| (record.opcode() == Opcode::InterruptPoll).then_some(inst))
            .collect();
        assert_eq!(polls.len(), 2);
        assert_eq!(ir.values[alias].use_count(), 6);
        assert_eq!(ir.values[value].use_count(), 7);
        for (position, inst) in polls.into_iter().enumerate() {
            ir.remove_instruction(inst);
            let remaining = (1 - position) as u32 * 3;
            assert_eq!(ir.values[alias].use_count(), remaining);
            assert_eq!(ir.values[value].use_count(), remaining + 1);
            crate::verify(&ir).unwrap();
            ir.remove_instruction(inst);
            assert_eq!(ir.values[alias].use_count(), remaining);
            assert_eq!(ir.values[value].use_count(), remaining + 1);
        }
    }

    #[test]
    fn hot_records_stay_compact() {
        assert_eq!(size_of::<Instruction>(), 32);
        assert_eq!(size_of::<Value>(), 12);
    }

    #[test]
    fn value_use_counts_exceed_u16_capacity() {
        let inst = InstId::from_index(0)
            .unwrap_or_else(|| panic!("first instruction ID must be representable"));
        let mut value = Value::instruction(inst, 0, Type::I64);
        for _ in 0..=u16::MAX {
            value.retain();
        }
        assert_eq!(value.use_count(), u32::from(u16::MAX) + 1);
    }

    #[test]
    fn instruction_results_keep_their_ssa_ids() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must fit: {error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let value = block
            .immediate(source, Type::I64, 7)
            .unwrap_or_else(|error| panic!("value must build: {error:?}"));
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Value(value))
            .unwrap_or_else(|error| panic!("entry must seal: {error:?}"));
        let superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
        let ValueDef::Instruction { inst, result: 0 } = superblock
            .value(value)
            .unwrap_or_else(|| panic!("value must exist"))
            .definition()
        else {
            panic!("immediate must be an instruction result");
        };

        assert_eq!(superblock.result_id(inst, 0), Some(value));
        assert_eq!(superblock.result_id(inst, 1), None);
        let results = superblock
            .result_ids(inst)
            .unwrap_or_else(|| panic!("instruction must have results"))
            .collect::<Vec<_>>();
        assert_eq!(results.as_slice(), &[value]);
    }
}
