#[cfg(test)]
use alloc::vec;
use alloc::vec::Vec;

mod expressions;
mod memory_selection;
use core::marker::PhantomData;
use core::ops::Index;
use expressions::ExpressionCache;
pub(crate) use expressions::ExpressionIndexSlot;
#[cfg(test)]
use expressions::IMMEDIATE_CACHE_SLOTS;

use crate::op::AuxValue;
use crate::pool::BufferPool;
use crate::recovery::RecoveryRange;
use crate::superblock::{BlockBuildState, hints};
#[cfg(any(debug_assertions, test))]
use crate::verify;
use crate::{
    Arena, ArenaError, ArenaId, Block, BlockId, BranchTarget, Edge, ExitReason, ExitTarget,
    FlagRecovery, GuestMode, GuestSource, InstId, Instruction, MemoryAccess, MemoryId,
    MemoryOffset, NzcvCondition, NzcvControl, OpProperties, OpSignature, Opcode, ParityControl,
    RecoveryFlags, RecoveryValue, SourceId, SuperBlock, Terminator, TerminatorKind, Type, Value,
    ValueDef, ValueId, VerifyError,
};

/// Marker for a block that still accepts instructions.
pub struct Open;

/// Superblock construction entry point.
pub struct SuperBlockBuilder {
    superblock: SuperBlock,
    expressions: ExpressionCache,
}

impl SuperBlockBuilder {
    pub fn new(mode: GuestMode) -> Result<Self, BuildError> {
        Self::with_capacity(mode, 0)
    }

    /// Builds with room for roughly `guest_instructions` worth of IR.
    ///
    /// The ratios are the shape one lifted guest instruction tends to take;
    /// they only decide how much is reserved, never what is built.
    pub fn with_capacity(mode: GuestMode, guest_instructions: usize) -> Result<Self, BuildError> {
        Self::pooled(mode, guest_instructions, None)
    }

    /// Builds with room for roughly `guest_instructions` worth of IR, taking
    /// the arena buffers from `pool` when one is supplied.
    ///
    /// The superblock's buffers are allocated and freed once per compiled
    /// unit, and a unit is only a few guest instructions, so recycling them
    /// matters as much as recycling the analysis buffers downstream.
    pub fn pooled(
        mode: GuestMode,
        guest_instructions: usize,
        pool: Option<&BufferPool>,
    ) -> Result<Self, BuildError> {
        let mut blocks = match pool {
            Some(pool) => Arena::from_buffer(pool.take_ir_blocks(), 8),
            None => Arena::with_capacity(8),
        };
        let entry = blocks.push(Block::new())?;
        let (
            instructions,
            recoveries,
            recovery_ranges,
            recovery_values,
            mut exit_state_ranges,
            exit_state_writes,
            values,
            sources,
            memory,
            operands,
        ) = match pool {
            Some(pool) => (
                Arena::from_buffer(pool.take_ir_instructions(), guest_instructions * 8),
                pool.take_ir_recoveries(),
                pool.take_ir_recovery_ranges(),
                pool.take_ir_recovery_values(),
                pool.take_ir_exit_state_ranges(),
                pool.take_ir_exit_state_writes(),
                Arena::from_buffer(pool.take_ir_values(), guest_instructions * 10),
                Arena::from_buffer(pool.take_ir_sources(), guest_instructions),
                Arena::from_buffer(pool.take_ir_memory(), guest_instructions),
                take_reserved(pool.take_values(), guest_instructions * 12),
            ),
            None => (
                Arena::with_capacity(guest_instructions * 8),
                Vec::with_capacity(guest_instructions),
                Vec::with_capacity(guest_instructions),
                Vec::with_capacity(guest_instructions * 2),
                Vec::with_capacity(8),
                Vec::with_capacity(guest_instructions),
                Arena::with_capacity(guest_instructions * 10),
                Arena::with_capacity(guest_instructions),
                Arena::with_capacity(guest_instructions),
                Vec::with_capacity(guest_instructions * 12),
            ),
        };
        exit_state_ranges.push(Default::default());
        Ok(Self {
            superblock: SuperBlock {
                mode,
                blocks,
                instructions,
                recoveries,
                recovery_ranges,
                recovery_values,
                exit_state_ranges,
                exit_state_writes,
                values,
                sources,
                memory,
                operands,
                entry,
                primary: entry,
                hints: 0,
            },
            expressions: match pool {
                Some(pool) => {
                    let (slots, stamp) = pool.take_expression_slots();
                    ExpressionCache::with_slots(slots, stamp)
                }
                None => ExpressionCache::default(),
            },
        })
    }

    #[must_use]
    pub const fn entry(&self) -> BlockId {
        self.superblock.entry
    }

    pub fn set_primary_block(&mut self, block: BlockId) -> Result<(), BuildError> {
        self.require_block(block)?;
        self.superblock.primary = block;
        Ok(())
    }

    pub fn create_block(&mut self) -> Result<BlockId, BuildError> {
        let block = self.superblock.blocks.push(Block::new())?;
        self.superblock.exit_state_ranges.push(Default::default());
        Ok(block)
    }

    pub fn add_source(&mut self, source: GuestSource) -> Result<SourceId, BuildError> {
        let id = self.superblock.sources.push(source)?;
        self.superblock.recoveries.push(None);
        self.superblock.recovery_ranges.push(Default::default());
        Ok(id)
    }

    pub fn add_memory(&mut self, access: MemoryAccess) -> Result<MemoryId, BuildError> {
        self.superblock.memory.push(access).map_err(Into::into)
    }

    pub fn block(&mut self, block: BlockId) -> Result<BlockBuilder<'_, Open>, BuildError> {
        self.require_block(block)?;
        let record = &mut self.superblock.blocks[block];
        if record.build_state != BlockBuildState::Fresh {
            return Err(BuildError::BlockAlreadyOpened(block));
        }
        record.build_state = BlockBuildState::Open;
        record.first_inst = list_start(self.superblock.instructions.len())?;
        self.expressions.reset();
        Ok(BlockBuilder {
            owner: self,
            block,
            properties: OpProperties::NONE,
            statepoint: None,
            marker: PhantomData,
        })
    }

    /// Finishes the superblock, verifying it in debug and unit-test builds.
    ///
    /// Verification is a compiler self-check over IR the lifter just built, not
    /// a guest-correctness check: a failure means a backend bug, and nothing
    /// downstream can recover from it at runtime. Running it on every JIT
    /// compile costs a significant share of compile time, so production release
    /// builds omit it while unit tests retain it to exercise invalid IR.
    pub fn finish(self) -> Result<SuperBlock, BuildError> {
        let superblock = self.finish_unchecked()?;
        #[cfg(any(debug_assertions, test))]
        verify(&superblock).map_err(BuildError::Verification)?;
        Ok(superblock)
    }

    pub fn finish_pooled(self, pool: &BufferPool) -> Result<SuperBlock, BuildError> {
        let expressions = self.expressions;
        let builder = Self {
            superblock: self.superblock,
            expressions: ExpressionCache::default(),
        };
        let (slots, stamp) = expressions.into_slots();
        if !slots.is_empty() {
            pool.give_expression_slots(slots, stamp);
        }
        builder.finish()
    }

    pub(crate) fn finish_unchecked(self) -> Result<SuperBlock, BuildError> {
        if let Some(index) = self
            .superblock
            .blocks
            .as_slice()
            .iter()
            .position(|record| record.build_state != BlockBuildState::Sealed)
        {
            let Some(block) = BlockId::from_index(index) else {
                unreachable!("builder block indices are representable");
            };
            return Err(BuildError::UnsealedBlock(block));
        }
        Ok(self.superblock)
    }

    pub fn set_block_entry_source(
        &mut self,
        block: BlockId,
        source: SourceId,
    ) -> Result<(), BuildError> {
        self.require_block(block)?;
        if self.superblock.sources.get(source).is_none() {
            return Err(BuildError::InvalidSource(source));
        }
        self.superblock.blocks[block].entry_source = Some(source);
        Ok(())
    }

    fn require_block(&self, block: BlockId) -> Result<(), BuildError> {
        if self.superblock.blocks.get(block).is_none() {
            Err(BuildError::InvalidBlock(block))
        } else {
            Ok(())
        }
    }

    fn require_value(&self, value: ValueId) -> Result<(), BuildError> {
        if self.superblock.values.get(value).is_none() {
            Err(BuildError::InvalidValue(value))
        } else {
            Ok(())
        }
    }

    pub(crate) fn value_type(&self, value: ValueId) -> Option<Type> {
        self.superblock.values.get(value).map(|value| value.ty())
    }

    fn append_recovery_values(
        &mut self,
        values: impl IntoIterator<Item = RecoveryValue>,
    ) -> Result<RecoveryRange, BuildError> {
        let start = self.superblock.recovery_values.len();
        let result = (|| {
            for recovery in values {
                if let Some(value) = recovery.source().as_value() {
                    self.require_value(value)?;
                }
                self.superblock.recovery_values.push(recovery);
            }
            RecoveryRange::new(start, self.superblock.recovery_values.len() - start)
                .ok_or(BuildError::Arena(ArenaError::CapacityExceeded))
        })();
        if result.is_err() {
            self.superblock.recovery_values.truncate(start);
        }
        result
    }
}

/// Builder whose type records whether a block still accepts operations.
pub struct BlockBuilder<'a, State> {
    pub(crate) owner: &'a mut SuperBlockBuilder,
    pub(crate) block: BlockId,
    properties: OpProperties,
    statepoint: Option<SourceId>,
    marker: PhantomData<State>,
}

impl<'a> BlockBuilder<'a, Open> {
    #[must_use]
    pub fn value_type(&self, value: ValueId) -> Option<Type> {
        self.owner.value_type(value)
    }

    pub fn add_memory(&mut self, access: MemoryAccess) -> Result<MemoryId, BuildError> {
        self.owner.add_memory(access)
    }

    pub fn add_source(&mut self, source: GuestSource) -> Result<SourceId, BuildError> {
        self.owner.add_source(source)
    }

    pub fn set_entry_source(&mut self, source: SourceId) -> Result<(), BuildError> {
        self.owner.set_block_entry_source(self.block, source)
    }

    pub fn mark_state_bound(&mut self, value: ValueId) -> Result<(), BuildError> {
        self.owner.require_value(value)?;
        self.owner.superblock.values[value].mark_state_bound();
        Ok(())
    }

    #[must_use]
    pub fn current_instruction_count(&self) -> usize {
        self.owner.superblock.instructions.len()
    }

    #[must_use]
    pub fn instructions_are_read_only(&self, start: usize) -> bool {
        self.owner.superblock.instructions.as_slice()[start..]
            .iter()
            .all(|instruction| {
                let opcode = instruction.opcode();
                !opcode
                    .properties()
                    .intersects(OpProperties::WRITES_MEMORY.union(OpProperties::BARRIER))
                    && opcode != Opcode::Pop
            })
    }

    /// Creates a typed register view without adding an executable IR operation.
    ///
    /// AArch64 reads of W registers select the low 32 bits and zero the upper
    /// half of the corresponding X register. Integer subregister reads and
    /// 32-to-64-bit guest register writes therefore share one physical SSA
    /// value; only their logical type differs.
    pub fn register_view(&mut self, value: ValueId, ty: Type) -> Result<ValueId, BuildError> {
        self.owner.require_value(value)?;
        let source_ty = self
            .owner
            .value_type(value)
            .ok_or(BuildError::InvalidValue(value))?;
        let source_bits = source_ty
            .bit_width()
            .ok_or(BuildError::OpcodeTypes(Opcode::Truncate))?;
        let result_bits = ty
            .bit_width()
            .ok_or(BuildError::OpcodeTypes(Opcode::Truncate))?;
        if (!source_ty.is_integer() && !source_ty.is_address())
            || (!ty.is_integer() && !ty.is_address())
            || (result_bits > source_bits && source_bits > 32)
        {
            return Err(BuildError::OpcodeTypes(Opcode::Truncate));
        }
        if ty == Type::I32
            && source_ty == Type::I64
            && let Some((opcode @ (Opcode::ZeroExtend | Opcode::SignExtend), inst)) =
                self.defining_instruction(value)
            && let Some(input) = self
                .owner
                .superblock
                .operands(inst)
                .and_then(|operands| operands.first())
                .copied()
            && self.value_type(input) == Some(Type::I32)
            && (opcode == Opcode::ZeroExtend
                || !matches!(self.defining_instruction(input), Some((Opcode::LoadMem, _))))
        {
            return Ok(input);
        }
        self.owner.superblock.hints |= crate::superblock::hints::ALIAS;
        self.owner
            .superblock
            .values
            .push(Value::alias(value, ty))
            .map_err(BuildError::Arena)
    }

    /// Returns whether an integer value already has the canonical AArch64
    /// zero-extended register representation of its type.
    #[must_use]
    pub fn is_zero_extended(&self, value: ValueId) -> bool {
        is_zero_extended(&self.owner.superblock, value)
    }

    /// Returns whether a vector value is the canonical all-zero producer.
    #[must_use]
    pub fn is_vector_zero(&self, value: ValueId) -> bool {
        self.owner
            .superblock
            .defining_instruction(value)
            .and_then(|(inst, result)| {
                (result == 0)
                    .then(|| self.owner.superblock.instruction(inst))
                    .flatten()
            })
            .is_some_and(|instruction| instruction.opcode() == Opcode::VectorZero)
    }

    /// Promotes a plain `and` producer into its NZCV-setting form when the
    /// producer belongs to the guest instruction currently being appended
    /// (`source`). The flag publication for a 32/64-bit logic result otherwise
    /// emits a compare against zero next to the operation; with the producer
    /// itself flag-setting, that compare is redundant. Restricted to the same
    /// guest instruction so the new NZCV clobber cannot cross another flag
    /// producer within the block.
    pub fn promote_and_with_flags(&mut self, value: ValueId, source: SourceId) -> bool {
        let Some(record) = self.owner.superblock.values.get(value) else {
            return false;
        };
        if !matches!(record.ty(), Type::I32 | Type::I64) {
            return false;
        }
        let ValueDef::Instruction { inst, result: 0 } = record.definition() else {
            return false;
        };
        let Some(instruction) = self.owner.superblock.instructions.get_mut(inst) else {
            return false;
        };
        if instruction.opcode() != Opcode::And || instruction.source() != Some(source) {
            return false;
        }
        instruction.replace_opcode(Opcode::AndWithFlags, instruction.aux());
        self.properties = self.properties.union(Opcode::AndWithFlags.properties());
        true
    }

    /// Selects the AArch64 addressing form while the guest memory operation is built.
    #[must_use]
    pub fn select_memory(
        &self,
        address: ValueId,
        access: MemoryAccess,
    ) -> (ValueId, ValueId, MemoryOffset) {
        memory_selection::select_memory(&self.owner.superblock, address, access)
    }

    pub fn edge(&mut self, block: BlockId) -> Result<Edge, BuildError> {
        self.owner.require_block(block)?;
        Ok(Edge::new(block))
    }

    /// Associates fault recovery metadata with operations appended from
    /// `source` until [`Self::clear_statepoint`] is called.
    pub fn set_statepoint(
        &mut self,
        source: SourceId,
        flags: FlagRecovery,
        values: impl IntoIterator<Item = RecoveryValue>,
    ) -> Result<(), BuildError> {
        if self.owner.superblock.sources.get(source).is_none() {
            return Err(BuildError::InvalidSource(source));
        }
        let Some(recovery) = self
            .owner
            .superblock
            .recoveries
            .get(source.index())
            .copied()
        else {
            return Err(BuildError::InvalidSource(source));
        };
        if let Some(current) = recovery {
            if current != flags
                || !self
                    .owner
                    .superblock
                    .source_recovery_values(source)
                    .iter()
                    .copied()
                    .eq(values)
            {
                return Err(BuildError::InvalidSource(source));
            }
        } else {
            let range = self.owner.append_recovery_values(values)?;
            self.owner.superblock.recovery_ranges[source.index()] = range;
            self.owner.superblock.recoveries[source.index()] = Some(flags);
            if matches!(
                flags.recipe(),
                RecoveryFlags::SignedMultiply { .. } | RecoveryFlags::UnsignedMultiply { .. }
            ) {
                self.owner.superblock.hints |= hints::MULTIPLY_RECOVERY;
            }
        }
        self.statepoint = Some(source);
        Ok(())
    }

    pub fn clear_statepoint(&mut self) {
        self.statepoint = None;
    }

    pub(crate) fn append_fixed<const O: usize, const R: usize>(
        &mut self,
        opcode: Opcode,
        source: SourceId,
        operands: [ValueId; O],
        result_types: [Type; R],
        aux: u64,
    ) -> Result<Results<R>, BuildError> {
        self.validate_references(Some(source), &operands)?;
        #[cfg(any(debug_assertions, test))]
        self.validate_signature(opcode, &operands, &result_types)?;
        let aux = immediate_aux(opcode, &result_types, aux);

        if R == 1
            && canonical_result_opcode(opcode)
            && let Some(value) =
                self.canonical_result(opcode, source, &operands, result_types[0], aux)?
        {
            return Ok(Results(core::array::from_fn(|_| value)));
        }
        let results = self.append_ir(opcode, Some(source), &operands, &result_types, aux)?;
        let first = match results.first {
            Some(value) => value.index(),
            None => 0,
        };
        Ok(Results(core::array::from_fn(|index| {
            ValueId::from_index(first + index)
                .unwrap_or_else(|| unreachable!("fixed result count was prevalidated"))
        })))
    }

    fn canonical_result(
        &mut self,
        opcode: Opcode,
        source: SourceId,
        operands: &[ValueId],
        result_type: Type,
        aux: u64,
    ) -> Result<Option<ValueId>, BuildError> {
        debug_assert!(canonical_result_opcode(opcode));
        match opcode {
            Opcode::Immediate => {
                if let Some(value) = self.cached_immediate(result_type, aux) {
                    return Ok(Some(value));
                }
            }
            Opcode::VectorExtend => {
                if let Some(value) = self.find_expression(opcode, operands, result_type, aux) {
                    return Ok(Some(value));
                }
            }
            Opcode::VectorInsertElement => {
                if let [base, input] = *operands
                    && let Some((Opcode::VectorExtractElement, extract)) =
                        self.defining_instruction(input)
                    && self.owner.superblock.instructions[extract].aux() == aux
                    && self.owner.superblock.operands(extract) == Some(&[base][..])
                {
                    return Ok(Some(base));
                }
            }
            Opcode::Add | Opcode::AddShift => {
                if let Some(value) = self.find_expression(opcode, operands, result_type, aux) {
                    return Ok(Some(value));
                }
                if opcode == Opcode::Add
                    && let [lhs, rhs] = *operands
                {
                    if self.immediate_value(rhs) == Some(0) {
                        return Ok(Some(lhs));
                    }
                    if self.immediate_value(lhs) == Some(0) {
                        return Ok(Some(rhs));
                    }
                }
            }
            Opcode::Copy => {
                if let [input] = *operands
                    && self.value_type(input) == Some(result_type)
                {
                    return Ok(Some(input));
                }
            }
            Opcode::ZeroExtend | Opcode::SignExtend | Opcode::Truncate => {
                if let [input] = *operands {
                    let input_type = self
                        .value_type(input)
                        .ok_or(BuildError::InvalidValue(input))?;
                    if input_type == result_type {
                        return Ok(Some(input));
                    }
                    if opcode == Opcode::Truncate && result_type == Type::I32 {
                        return self.register_view(input, result_type).map(Some);
                    }
                    if opcode == Opcode::ZeroExtend
                        && let Some(input_bits) = input_type.bit_width()
                        && result_type
                            .bit_width()
                            .is_some_and(|result_bits| result_bits > input_bits)
                        && input_bits <= 32
                        && self.is_zero_extended(input)
                    {
                        return self.register_view(input, result_type).map(Some);
                    }
                    if opcode == Opcode::Truncate
                        && let Some((inner, inst)) = self.defining_instruction(input)
                        && matches!(inner, Opcode::ZeroExtend | Opcode::SignExtend)
                        && let Some(original) = self
                            .owner
                            .superblock
                            .operands(inst)
                            .and_then(|operands| operands.first())
                            .copied()
                        && self.value_type(original) == Some(result_type)
                    {
                        return Ok(Some(original));
                    }
                    if let Some(value) = self.immediate_value(input) {
                        let value = match opcode {
                            Opcode::ZeroExtend | Opcode::Truncate => {
                                truncate_to(value, result_type)
                            }
                            Opcode::SignExtend => sign_extend_from(value, input_type, result_type),
                            _ => unreachable!(),
                        };
                        return self.append_immediate(source, result_type, value).map(Some);
                    }
                    if opcode == Opcode::SignExtend
                        && let Some(input_bits) = input_type.bit_width()
                        && result_type
                            .bit_width()
                            .is_some_and(|result_bits| result_bits > input_bits)
                        && is_non_negative(&self.owner.superblock, input, input_bits, 0)
                    {
                        if input_bits <= 32 && self.is_zero_extended(input) {
                            return self.register_view(input, result_type).map(Some);
                        }
                        if let Some(value) =
                            self.owner
                                .expressions
                                .extend(Opcode::ZeroExtend, input, result_type)
                        {
                            return Ok(Some(value));
                        }
                        return self
                            .append(
                                Opcode::ZeroExtend,
                                Some(source),
                                &[input],
                                &[result_type],
                                0,
                            )?
                            .get(0)
                            .ok_or(BuildError::OpcodeArity(Opcode::ZeroExtend))
                            .map(Some);
                    }
                    if matches!(opcode, Opcode::ZeroExtend | Opcode::SignExtend)
                        && let Some(value) =
                            self.owner.expressions.extend(opcode, input, result_type)
                    {
                        return Ok(Some(value));
                    }
                }
            }
            Opcode::IntToAddress | Opcode::AddressToInt => {
                if let [input] = *operands
                    && self.value_type(input).and_then(Type::bit_width) == result_type.bit_width()
                {
                    return self.register_view(input, result_type).map(Some);
                }
            }
            Opcode::Or | Opcode::Xor | Opcode::Sub | Opcode::Mul | Opcode::And => {
                if let [lhs, rhs] = *operands {
                    let lhs_constant = self.immediate_value(lhs);
                    let rhs_constant = self.immediate_value(rhs);
                    match opcode {
                        Opcode::Or | Opcode::Xor if rhs_constant == Some(0) => {
                            return Ok(Some(lhs));
                        }
                        Opcode::Or | Opcode::Xor if lhs_constant == Some(0) => {
                            return Ok(Some(rhs));
                        }
                        Opcode::Sub if rhs_constant == Some(0) => return Ok(Some(lhs)),
                        Opcode::Mul if rhs_constant == Some(1) => return Ok(Some(lhs)),
                        Opcode::Mul if lhs_constant == Some(1) => return Ok(Some(rhs)),
                        Opcode::Mul if lhs_constant == Some(0) || rhs_constant == Some(0) => {
                            return self.append_zero(source, result_type).map(Some);
                        }
                        Opcode::And if rhs_constant == all_ones(result_type) => {
                            return Ok(Some(lhs));
                        }
                        Opcode::And if lhs_constant == all_ones(result_type) => {
                            return Ok(Some(rhs));
                        }
                        Opcode::And if lhs_constant == Some(0) || rhs_constant == Some(0) => {
                            return self.append_zero(source, result_type).map(Some);
                        }
                        Opcode::And | Opcode::Or if lhs == rhs => return Ok(Some(lhs)),
                        Opcode::Sub | Opcode::Xor if lhs == rhs => {
                            return self.append_zero(source, result_type).map(Some);
                        }
                        _ => {}
                    }
                }
            }
            Opcode::Select => {
                if let [condition, taken, skipped] = *operands {
                    if taken == skipped {
                        return Ok(Some(taken));
                    }
                    if let Some((lhs, rhs, control)) = self.canonical_compare(condition) {
                        let (opcode, lhs, rhs) = match self.canonical_test(lhs, rhs, control) {
                            Some((lhs, rhs)) => (Opcode::SelectTest, lhs, rhs),
                            None => (Opcode::SelectCmp, lhs, rhs),
                        };
                        return self
                            .append(
                                opcode,
                                Some(source),
                                &[lhs, rhs, taken, skipped],
                                &[result_type],
                                control.encode(),
                            )?
                            .get(0)
                            .ok_or(BuildError::OpcodeArity(opcode))
                            .map(Some);
                    }
                    match self.canonical_condition(condition) {
                        crate::BranchCondition::Constant(condition) => {
                            return Ok(Some(if condition { taken } else { skipped }));
                        }
                        crate::BranchCondition::Compare { .. } => unreachable!(),
                        crate::BranchCondition::Nzcv(condition) => {
                            return self
                                .append(
                                    Opcode::SelectNzcv,
                                    Some(source),
                                    &[taken, skipped],
                                    &[result_type],
                                    condition as u64,
                                )?
                                .get(0)
                                .ok_or(BuildError::OpcodeArity(Opcode::SelectNzcv))
                                .map(Some);
                        }
                        crate::BranchCondition::Value(condition) => {
                            if let Some((Opcode::Parity, inst)) =
                                self.defining_instruction(condition)
                                && ParityControl::decode(
                                    self.owner.superblock.instructions[inst].aux(),
                                )
                                .is_some_and(ParityControl::mask)
                            {
                                return self
                                    .append(
                                        Opcode::SelectBool,
                                        Some(source),
                                        &[condition, taken, skipped],
                                        &[result_type],
                                        0,
                                    )?
                                    .get(0)
                                    .ok_or(BuildError::OpcodeArity(Opcode::SelectBool))
                                    .map(Some);
                            }
                        }
                    }
                }
            }
            Opcode::Not | Opcode::Neg => {
                if let [input] = *operands
                    && let Some(inner) = self.defining_instruction(input)
                    && inner.0 == opcode
                    && let Some(original) = self
                        .owner
                        .superblock
                        .operands(inner.1)
                        .and_then(|values| values.first())
                        .copied()
                {
                    return Ok(Some(original));
                }
            }
            _ => {}
        }
        Ok(None)
    }

    fn find_expression(
        &mut self,
        opcode: Opcode,
        operands: &[ValueId],
        result_type: Type,
        aux: u64,
    ) -> Option<ValueId> {
        self.owner.expressions.find(
            &self.owner.superblock,
            self.block,
            opcode,
            operands,
            result_type,
            aux,
        )
    }

    fn cached_immediate(&mut self, ty: Type, bits: u64) -> Option<ValueId> {
        self.owner
            .expressions
            .immediate(&self.owner.superblock, self.block, ty, bits)
    }

    /// Returns the bits carried by an immediate SSA value.
    #[must_use]
    #[inline]
    pub fn immediate_value(&self, value: ValueId) -> Option<u64> {
        let record = *self.owner.superblock.values.get(value)?;
        if !record.is_immediate() {
            return None;
        }
        let ValueDef::Instruction { inst, result: 0 } = record.definition() else {
            return None;
        };
        Some(self.owner.superblock.instructions[inst].aux())
    }

    #[must_use]
    pub fn defining_operands(&self, value: ValueId) -> Option<&[ValueId]> {
        let (_, inst) = self.defining_instruction(value)?;
        self.owner.superblock.operands(inst)
    }

    #[must_use]
    pub fn is_known_zero(&self, mut value: ValueId) -> bool {
        for _ in 0..8 {
            let Some(resolved) = self.owner.superblock.resolve_alias(value) else {
                return false;
            };
            let Some((inst, 0)) = self.owner.superblock.defining_instruction(resolved) else {
                return false;
            };
            let Some(instruction) = self.owner.superblock.instruction(inst) else {
                return false;
            };
            match instruction.opcode() {
                Opcode::Immediate => return instruction.aux() == 0,
                Opcode::ZeroExtend | Opcode::SignExtend | Opcode::Truncate | Opcode::Copy => {
                    let Some(&next) = self
                        .owner
                        .superblock
                        .operands(inst)
                        .and_then(|ops| ops.first())
                    else {
                        return false;
                    };
                    value = next;
                }
                Opcode::Sub | Opcode::SubWithFlags | Opcode::Xor => {
                    let Some([lhs, rhs]) = self.owner.superblock.operands(inst) else {
                        return false;
                    };
                    return self.owner.superblock.resolve_alias(*lhs)
                        == self.owner.superblock.resolve_alias(*rhs);
                }
                _ => return false,
            }
        }
        false
    }

    #[must_use]
    pub fn is_known_nonzero(&self, value: ValueId) -> bool {
        let Some(bits) = self
            .owner
            .superblock
            .value(value)
            .and_then(|record| record.ty().bit_width())
        else {
            return false;
        };
        self.is_known_nonzero_depth(value, bits, 4)
    }

    fn is_known_nonzero_depth(&self, mut value: ValueId, mut min_bits: u16, depth: u8) -> bool {
        for _ in 0..8 {
            let Some(record) = self.owner.superblock.value(value) else {
                return false;
            };
            let Some(bits) = record.ty().bit_width() else {
                return false;
            };
            min_bits = min_bits.min(bits);
            let inst = match record.definition() {
                ValueDef::Alias { value: next } => {
                    value = next;
                    continue;
                }
                ValueDef::Instruction { inst, result: 0 } => inst,
                ValueDef::Instruction { .. } => return false,
            };
            let Some(instruction) = self.owner.superblock.instruction(inst) else {
                return false;
            };
            let mask = if min_bits >= 64 {
                u64::MAX
            } else {
                (1_u64 << min_bits) - 1
            };
            match instruction.opcode() {
                Opcode::Immediate => return (instruction.aux() & mask) != 0,
                Opcode::ZeroExtend | Opcode::SignExtend | Opcode::Copy => {
                    let Some(&next) = self
                        .owner
                        .superblock
                        .operands(inst)
                        .and_then(|ops| ops.first())
                    else {
                        return false;
                    };
                    value = next;
                }
                Opcode::Or if depth > 0 => {
                    let Some([lhs, rhs]) = self.owner.superblock.operands(inst) else {
                        return false;
                    };
                    return self.is_known_nonzero_depth(*lhs, min_bits, depth - 1)
                        || self.is_known_nonzero_depth(*rhs, min_bits, depth - 1);
                }
                _ => return false,
            }
        }
        false
    }

    #[must_use]
    pub fn is_known_all_ones(&self, value: ValueId) -> bool {
        let Some(bits) = self
            .owner
            .superblock
            .value(value)
            .and_then(|record| record.ty().bit_width())
        else {
            return false;
        };
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1_u64 << bits) - 1
        };
        self.immediate_value(value)
            .is_some_and(|imm| (imm & mask) == mask)
    }

    #[must_use]
    pub fn is_shift_right_signed_by(&self, value: ValueId, input: ValueId, count: u64) -> bool {
        let Some((Opcode::ShiftRightSigned, inst)) = self.defining_instruction(value) else {
            return false;
        };
        let Some([shifted, shift]) = self.owner.superblock.operands(inst) else {
            return false;
        };
        self.owner.superblock.resolve_alias(*shifted) == self.owner.superblock.resolve_alias(input)
            && self.immediate_value(*shift) == Some(count)
    }

    #[must_use]
    pub fn recombine_u32_halves(&self, low: ValueId, high: ValueId) -> Option<ValueId> {
        let definition = |value| {
            let value = self.owner.superblock.resolve_alias(value)?;
            let (inst, result) = self.owner.superblock.defining_instruction(value)?;
            (result == 0).then_some((self.owner.superblock.instruction(inst)?.opcode(), inst))
        };
        let (Opcode::ZeroExtend, low_inst) = definition(low)? else {
            return None;
        };
        let [low] = self.owner.superblock.operands(low_inst)? else {
            return None;
        };
        let original = self.owner.superblock.resolve_alias(*low)?;
        if self.owner.value_type(original) != Some(Type::I64) {
            return None;
        }

        let (Opcode::ShiftLeft, high_inst) = definition(high)? else {
            return None;
        };
        let [high, left_count] = self.owner.superblock.operands(high_inst)? else {
            return None;
        };
        if self.immediate_value(*left_count) != Some(32) {
            return None;
        }
        let (Opcode::ZeroExtend, high_inst) = definition(*high)? else {
            return None;
        };
        let [high] = self.owner.superblock.operands(high_inst)? else {
            return None;
        };
        let (Opcode::ShiftRight, high_inst) = definition(*high)? else {
            return None;
        };
        let [high_source, right_count] = self.owner.superblock.operands(high_inst)? else {
            return None;
        };
        (self.immediate_value(*right_count) == Some(32)
            && self.owner.superblock.resolve_alias(*high_source) == Some(original))
        .then_some(original)
    }

    fn defining_instruction(&self, value: ValueId) -> Option<(Opcode, InstId)> {
        let ValueDef::Instruction { inst, result: 0 } =
            self.owner.superblock.value(value)?.definition()
        else {
            return None;
        };
        Some((self.owner.superblock.instruction(inst)?.opcode(), inst))
    }

    fn canonical_condition(&self, value: ValueId) -> crate::BranchCondition {
        let Some((opcode, inst)) = self.defining_instruction(value) else {
            return crate::BranchCondition::Value(value);
        };
        match opcode {
            Opcode::Immediate => crate::BranchCondition::Constant(
                self.owner.superblock.instructions[inst].aux() != 0,
            ),
            Opcode::Icmp => {
                let Some((lhs, rhs, control)) = self.canonical_compare(value) else {
                    return crate::BranchCondition::Value(value);
                };
                if control.preserve_nzcv() {
                    return crate::BranchCondition::Value(value);
                }
                crate::BranchCondition::Compare {
                    lhs,
                    rhs,
                    condition: control.condition(),
                }
            }
            Opcode::NzcvSelect => self
                .pstate_condition(inst)
                .map(crate::BranchCondition::Nzcv)
                .unwrap_or(crate::BranchCondition::Value(value)),
            _ => crate::BranchCondition::Value(value),
        }
    }

    fn canonical_compare(&self, value: ValueId) -> Option<(ValueId, ValueId, NzcvControl)> {
        let (Opcode::Icmp, inst) = self.defining_instruction(value)? else {
            return None;
        };
        let control = NzcvControl::decode(self.owner.superblock.instructions[inst].aux())?;
        let [lhs, rhs] = self.owner.superblock.operands(inst)? else {
            return None;
        };
        Some((*lhs, *rhs, control))
    }

    fn canonical_test(
        &self,
        lhs: ValueId,
        rhs: ValueId,
        control: NzcvControl,
    ) -> Option<(ValueId, ValueId)> {
        if !matches!(
            control.condition(),
            NzcvCondition::Equal | NzcvCondition::NotEqual
        ) {
            return None;
        }
        let value = if self.immediate_value(rhs) == Some(0) {
            lhs
        } else if self.immediate_value(lhs) == Some(0) {
            rhs
        } else {
            return None;
        };
        let (Opcode::And, inst) = self.defining_instruction(value)? else {
            return None;
        };
        if self
            .value_type(value)
            .and_then(Type::bit_width)
            .is_none_or(|bits| bits < 32)
        {
            return None;
        }
        let [lhs, rhs] = self.owner.superblock.operands(inst)? else {
            return None;
        };
        Some((*lhs, *rhs))
    }

    fn pstate_condition(&self, producer: InstId) -> Option<NzcvCondition> {
        let block = self.owner.superblock.block(self.block)?;
        let start = block.first_inst as usize;
        let end = self.owner.superblock.instructions.len();
        if producer.index() < start || producer.index() >= end {
            return None;
        }

        let mut condition =
            NzcvCondition::decode(self.owner.superblock.instruction(producer)?.aux())?;
        for index in producer.index() + 1..end {
            let inst = InstId::from_index(index)?;
            let instruction = self.owner.superblock.instruction(inst)?;
            if instruction.opcode() == Opcode::CarryInvert {
                condition = match condition {
                    NzcvCondition::CarrySet => NzcvCondition::CarryClear,
                    NzcvCondition::CarryClear => NzcvCondition::CarrySet,
                    NzcvCondition::Higher | NzcvCondition::LowerOrSame => return None,
                    condition => condition,
                };
            } else if instruction
                .properties()
                .contains(OpProperties::CLOBBERS_NZCV)
            {
                return None;
            }
        }
        Some(condition)
    }

    fn append_immediate(
        &mut self,
        source: SourceId,
        ty: Type,
        value: u64,
    ) -> Result<ValueId, BuildError> {
        self.append(Opcode::Immediate, Some(source), &[], &[ty], value)?
            .get(0)
            .ok_or(BuildError::OpcodeArity(Opcode::Immediate))
    }

    fn append_zero(&mut self, source: SourceId, ty: Type) -> Result<ValueId, BuildError> {
        if ty == Type::V128 {
            return self
                .append(Opcode::VectorZero, Some(source), &[], &[ty], 0)?
                .get(0)
                .ok_or(BuildError::OpcodeArity(Opcode::VectorZero));
        }
        self.append_immediate(source, ty, 0)
    }

    pub fn jump(self, source: Option<SourceId>, edge: Edge) -> Result<ClosedBlock, BuildError> {
        self.seal(source, TerminatorKind::Jump(edge))
    }

    pub fn branch(
        self,
        source: Option<SourceId>,
        condition: impl Into<crate::BranchCondition>,
        taken: Edge,
        skipped: Edge,
    ) -> Result<ClosedBlock, BuildError> {
        self.branch_targets(
            source,
            condition,
            crate::BranchTarget::Block(taken),
            crate::BranchTarget::Block(skipped),
        )
    }

    pub fn branch_targets(
        self,
        source: Option<SourceId>,
        condition: impl Into<crate::BranchCondition>,
        taken: crate::BranchTarget,
        skipped: crate::BranchTarget,
    ) -> Result<ClosedBlock, BuildError> {
        let condition = match condition.into() {
            crate::BranchCondition::Value(value) => self.canonical_condition(value),
            condition => condition,
        };
        if let crate::BranchCondition::Value(condition) = condition {
            let Some(value) = self.owner.superblock.values.get(condition) else {
                return Err(BuildError::InvalidValue(condition));
            };
            if !matches!(value.ty(), Type::I32 | Type::I64) {
                return Err(BuildError::BranchConditionType);
            }
        }
        self.seal(
            source,
            TerminatorKind::Branch {
                condition,
                taken,
                skipped,
            },
        )
    }

    pub fn branch_and_continue(
        mut self,
        source: Option<SourceId>,
        condition: impl Into<crate::BranchCondition>,
        taken: crate::BranchTarget,
        next_block: BlockId,
    ) -> Result<Self, BuildError> {
        let cont_edge = self.edge(next_block)?;
        let condition = match condition.into() {
            crate::BranchCondition::Value(value) => self.canonical_condition(value),
            condition => condition,
        };
        if let crate::BranchCondition::Value(condition) = condition {
            let Some(value) = self.owner.superblock.values.get(condition) else {
                return Err(BuildError::InvalidValue(condition));
            };
            if !matches!(value.ty(), Type::I32 | Type::I64) {
                return Err(BuildError::BranchConditionType);
            }
        }
        self.seal_ref(
            source,
            TerminatorKind::Branch {
                condition,
                taken,
                skipped: crate::BranchTarget::Block(cont_edge),
            },
        )?;
        self.owner.block(next_block)
    }

    pub fn exit(
        self,
        source: Option<SourceId>,
        reason: ExitReason,
        target: ExitTarget,
    ) -> Result<ClosedBlock, BuildError> {
        self.seal(source, TerminatorKind::Exit { reason, target })
    }

    pub fn call(
        self,
        source: Option<SourceId>,
        target: ExitTarget,
        return_address: ValueId,
    ) -> Result<ClosedBlock, BuildError> {
        if self.owner.superblock.values.get(return_address).is_none() {
            return Err(BuildError::InvalidValue(return_address));
        }
        self.seal(
            source,
            TerminatorKind::Call {
                target,
                return_address,
            },
        )
    }

    fn append(
        &mut self,
        opcode: Opcode,
        source: Option<SourceId>,
        operands: &[ValueId],
        result_types: &[Type],
        aux: u64,
    ) -> Result<AppendedValues, BuildError> {
        self.validate_append(opcode, source, operands, result_types)?;
        let aux = immediate_aux(opcode, result_types, aux);
        self.append_ir(opcode, source, operands, result_types, aux)
    }

    fn validate_append(
        &self,
        opcode: Opcode,
        source: Option<SourceId>,
        operands: &[ValueId],
        result_types: &[Type],
    ) -> Result<OpSignature, BuildError> {
        self.validate_references(source, operands)?;
        self.validate_signature(opcode, operands, result_types)
    }

    #[inline]
    fn validate_references(
        &self,
        source: Option<SourceId>,
        operands: &[ValueId],
    ) -> Result<(), BuildError> {
        if let Some(source) = source
            && source.index() >= self.owner.superblock.sources.len()
        {
            return Err(BuildError::InvalidSource(source));
        }
        let value_len = self.owner.superblock.values.len();
        for &value in operands {
            if value.index() >= value_len {
                return Err(BuildError::InvalidValue(value));
            }
        }
        Ok(())
    }

    fn validate_signature(
        &self,
        opcode: Opcode,
        operands: &[ValueId],
        result_types: &[Type],
    ) -> Result<OpSignature, BuildError> {
        let operand_count = u8::try_from(operands.len()).map_err(|_| BuildError::ListTooLong)?;
        let result_count = u8::try_from(result_types.len()).map_err(|_| BuildError::ListTooLong)?;
        let signature = opcode.signature();
        if !signature.accepts(operand_count, result_count) {
            return Err(BuildError::OpcodeArity(opcode));
        }
        if let Some(types) = signature.type_scheme()
            && !types.matches(
                |index| {
                    operands
                        .get(index)
                        .and_then(|&value| self.owner.value_type(value))
                },
                |index| result_types.get(index).copied(),
            )
        {
            return Err(BuildError::OpcodeTypes(opcode));
        }

        Ok(signature)
    }

    #[inline(always)]
    fn append_ir(
        &mut self,
        opcode: Opcode,
        source: Option<SourceId>,
        operands: &[ValueId],
        result_types: &[Type],
        aux: u64,
    ) -> Result<AppendedValues, BuildError> {
        let result_count = result_types.len() as u8;
        let inst = self
            .owner
            .superblock
            .instructions
            .next_id()
            .ok_or(BuildError::Arena(ArenaError::CapacityExceeded))?;
        let properties = opcode.properties();
        let may_fault = properties.intersects(OpProperties::MAY_FAULT);
        if may_fault {
            let Some(statepoint_source) = self.statepoint else {
                return Err(BuildError::MissingStatepoint(inst));
            };
            if source != Some(statepoint_source) {
                return Err(BuildError::InvalidInstruction(inst));
            }
        }
        let operand_start = if operands.len() > 2 {
            list_start(self.owner.superblock.operands.len())?
        } else {
            0
        };
        let result_start = list_start(self.owner.superblock.values.len())?;
        if self
            .owner
            .superblock
            .values
            .len()
            .checked_add(result_types.len())
            .is_none_or(|len| len > u32::MAX as usize)
        {
            return Err(BuildError::Arena(ArenaError::CapacityExceeded));
        }

        if operands.len() > 2 {
            self.owner.superblock.operands.extend_from_slice(operands);
        }
        let inserted = self.owner.superblock.instructions.push(Instruction::new(
            opcode,
            operands,
            result_count,
            operand_start,
            result_start,
            source,
            aux,
        ))?;
        debug_assert_eq!(inserted, inst);
        if result_count == 1 {
            self.owner.superblock.values.push(Value::for_opcode(
                inst,
                0,
                result_types[0],
                opcode,
            ))?;
        } else {
            for (index, &ty) in result_types.iter().enumerate() {
                self.owner.superblock.values.push(Value::for_opcode(
                    inst,
                    index as u16,
                    ty,
                    opcode,
                ))?;
            }
        }
        for &value in operands {
            self.owner.superblock.retain_value(value);
        }
        if may_fault && let Some(source) = source {
            self.owner
                .superblock
                .update_source_recovery_uses::<true>(source);
        }
        let mut hint = hints::OPCODE_HINTS[opcode as usize];
        match opcode {
            Opcode::VectorConstant if aux == crate::VectorConstantKind::ReverseDwords.encode() => {
                hint |= hints::REVERSE_DWORDS;
            }
            Opcode::Immediate | Opcode::Add | Opcode::AddShift | Opcode::VectorExtend
                if result_count == 1 =>
            {
                let value = ValueId::from_index(result_start as usize)
                    .unwrap_or_else(|| unreachable!("appended expression must have a result"));
                self.owner
                    .expressions
                    .record(opcode, operands, result_types[0], aux, value);
            }
            Opcode::ZeroExtend | Opcode::SignExtend if result_count == 1 => {
                if let Some(&input) = operands.first() {
                    let value = ValueId::from_index(result_start as usize)
                        .unwrap_or_else(|| unreachable!("appended expression must have a result"));
                    self.owner
                        .expressions
                        .record_extend(opcode, input, result_types[0], value);
                }
            }
            Opcode::WriteState => {
                if let Some(&value) = operands.first() {
                    self.owner
                        .superblock
                        .values
                        .get_mut(value)
                        .unwrap_or_else(|| unreachable!("operands were validated above"))
                        .mark_state_bound();
                }
                if (aux & !0xf) == 0x200 {
                    hint |= hints::YMM_HIGH;
                }
            }
            Opcode::ReadState if (aux & !0xf) == 0x200 => {
                hint |= hints::YMM_HIGH;
            }
            _ => {}
        }
        self.owner.superblock.hints |= hint;
        self.owner.superblock.blocks[self.block].inst_count += 1;
        self.properties = self.properties.union(properties);

        Ok(AppendedValues {
            first: if result_count == 0 {
                None
            } else {
                ValueId::from_index(result_start as usize)
            },
            len: result_count,
        })
    }

    fn seal(
        mut self,
        source: Option<SourceId>,
        kind: TerminatorKind,
    ) -> Result<ClosedBlock, BuildError> {
        self.seal_ref(source, kind)
    }

    fn seal_ref(
        &mut self,
        source: Option<SourceId>,
        kind: TerminatorKind,
    ) -> Result<ClosedBlock, BuildError> {
        if let Some(source) = source
            && self.owner.superblock.sources.get(source).is_none()
        {
            return Err(BuildError::InvalidSource(source));
        }
        for value in kind.values() {
            self.owner.superblock.retain_value(value);
        }
        if let TerminatorKind::Branch { taken, skipped, .. } = kind {
            let mut branch_hint = hints::BRANCH;
            if matches!(taken, BranchTarget::Exit { .. })
                || matches!(skipped, BranchTarget::Exit { .. })
            {
                branch_hint |= hints::BRANCH_EXIT;
            }
            self.owner.superblock.hints |= branch_hint;
        }
        let block = &mut self.owner.superblock.blocks[self.block];
        block.terminator = Some(Terminator::new(source, kind));
        block.build_state = BlockBuildState::Sealed;
        Ok(ClosedBlock(self.block))
    }
}

const fn canonical_result_opcode(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Immediate
            | Opcode::VectorExtend
            | Opcode::VectorInsertElement
            | Opcode::Copy
            | Opcode::ZeroExtend
            | Opcode::SignExtend
            | Opcode::Truncate
            | Opcode::IntToAddress
            | Opcode::AddressToInt
            | Opcode::Add
            | Opcode::AddShift
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Select
            | Opcode::Not
            | Opcode::Neg
    )
}

fn is_zero_extended(superblock: &SuperBlock, mut value: ValueId) -> bool {
    let Some(bits) = superblock
        .value(value)
        .and_then(|record| record.ty().bit_width())
    else {
        return false;
    };
    if bits > 32 {
        return false;
    }

    loop {
        let Some(record) = superblock.value(value) else {
            return false;
        };
        let inst = match record.definition() {
            ValueDef::Alias { value: source } => {
                value = source;
                continue;
            }
            ValueDef::Instruction { inst, result: 0 } => inst,
            ValueDef::Instruction { .. } => return false,
        };
        let Some(instruction) = superblock.instruction(inst) else {
            return false;
        };

        let value_bits = match record.ty().bit_width() {
            Some(value_bits) => value_bits,
            None => return false,
        };
        match instruction.opcode() {
            Opcode::LoadMem | Opcode::Extract | Opcode::Truncate if value_bits <= bits => {
                return true;
            }
            Opcode::NzcvSelect => {
                return true;
            }
            Opcode::Parity
                if ParityControl::decode(instruction.aux())
                    .is_some_and(|control| control.mask() && !control.boolean_input()) =>
            {
                return true;
            }
            Opcode::ZeroExtend => {
                return superblock
                    .operands(inst)
                    .and_then(|operands| operands.first())
                    .and_then(|&input| superblock.value(input))
                    .and_then(|input| input.ty().bit_width())
                    .is_some_and(|input_bits| input_bits <= bits);
            }
            Opcode::Copy => {
                let Some(input) = superblock
                    .operands(inst)
                    .and_then(|operands| operands.first())
                    .copied()
                else {
                    return false;
                };
                value = input;
                continue;
            }
            _ => {}
        }
        return bits == 32
            && record.ty() == Type::I32
            && !matches!(
                instruction.opcode(),
                Opcode::UnsignedMulWide | Opcode::SignedMulWide | Opcode::ReadState
            );
    }
}

fn is_non_negative(superblock: &SuperBlock, mut value: ValueId, bits: u16, depth: u8) -> bool {
    if depth >= 8 || bits == 0 || bits > 64 {
        return false;
    }
    let sign_bit = 1_u64 << (bits - 1);
    let mut hops = 0_u8;
    while hops < 8 {
        hops += 1;
        let Some(record) = superblock.value(value) else {
            return false;
        };
        let Some(value_bits) = record.ty().bit_width() else {
            return false;
        };
        if value_bits < bits {
            return is_zero_extended(superblock, value);
        }
        let inst = match record.definition() {
            ValueDef::Alias { value: source } => {
                value = source;
                continue;
            }
            ValueDef::Instruction { inst, result: 0 } => inst,
            ValueDef::Instruction { .. } => return false,
        };
        let Some(instruction) = superblock.instruction(inst) else {
            return false;
        };
        match instruction.opcode() {
            Opcode::Copy | Opcode::Truncate => {
                let Some(&input) = superblock
                    .operands(inst)
                    .and_then(|operands| operands.first())
                else {
                    return false;
                };
                value = input;
            }
            Opcode::ZeroExtend => {
                let Some(&input) = superblock
                    .operands(inst)
                    .and_then(|operands| operands.first())
                else {
                    return false;
                };
                let Some(input_bits) = superblock
                    .value(input)
                    .and_then(|record| record.ty().bit_width())
                else {
                    return false;
                };
                if input_bits < bits {
                    return true;
                }
                value = input;
            }
            Opcode::Immediate => {
                return instruction.aux() & sign_bit == 0;
            }
            Opcode::NzcvSelect => {
                return bits >= 2;
            }
            Opcode::Parity
                if ParityControl::decode(instruction.aux())
                    .is_some_and(|control| control.mask() && !control.boolean_input()) =>
            {
                return bits >= 2;
            }
            Opcode::And => {
                let Some([lhs, rhs]) = superblock.operands(inst) else {
                    return false;
                };
                return superblock
                    .immediate_value(*lhs)
                    .is_some_and(|imm| imm & sign_bit == 0)
                    || superblock
                        .immediate_value(*rhs)
                        .is_some_and(|imm| imm & sign_bit == 0)
                    || is_non_negative(superblock, *lhs, bits, depth + 1)
                    || is_non_negative(superblock, *rhs, bits, depth + 1);
            }
            Opcode::ShiftRight if value_bits == bits && bits >= 32 => {
                let Some([_, count]) = superblock.operands(inst) else {
                    return false;
                };
                return superblock
                    .immediate_value(*count)
                    .is_some_and(|shift| shift >= 1 && shift < u64::from(bits));
            }
            _ => return false,
        }
    }
    false
}

#[cfg(test)]
mod operand_edit_tests {
    use super::*;

    #[test]
    fn operand_edits_balance_aliases_in_both_storage_forms() {
        for external in [false, true] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
            let mut block = builder.block(builder.entry()).unwrap();
            let base = block
                .read_state(source, Type::I64, crate::StateSlot::Gpr(0))
                .unwrap();
            let other = block
                .read_state(source, Type::I64, crate::StateSlot::Gpr(1))
                .unwrap();
            let alias = block.register_view(base, Type::I64).unwrap();
            let condition = block.immediate(source, Type::I32, 1).unwrap();
            let operands = if external {
                vec![condition, base, other]
            } else {
                vec![base, other]
            };
            let opcode = if external {
                Opcode::SelectBool
            } else {
                Opcode::Add
            };
            let result = block
                .append(opcode, Some(source), &operands, &[Type::I64], 0)
                .unwrap()
                .get(0)
                .unwrap();
            block
                .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
                .unwrap();
            let mut ir = builder.finish().unwrap();
            let (inst, _) = ir.defining_instruction(result).unwrap();
            let index = operands.len() - 1;
            assert!(ir.replace_operand(inst, index, alias));
            assert_eq!(ir.operands(inst).unwrap()[index], alias);
            assert_eq!(ir.values[other].use_count(), 0);
            assert_eq!(ir.values[alias].use_count(), 1);
            assert_eq!(ir.values[base].use_count(), 2);
            assert!(ir.replace_operand(inst, index, alias));
            assert!(!ir.replace_operand(inst, operands.len(), other));
            assert_eq!(ir.values[alias].use_count(), 1);
            assert_eq!(ir.values[base].use_count(), 2);
            crate::verify(&ir).unwrap();
            ir.remove_instruction(inst);
            assert_eq!(ir.values[base].use_count(), 0);
            assert_eq!(ir.values[alias].use_count(), 0);
            assert_eq!(ir.values[condition].use_count(), 0);
            assert_eq!(ir.operands(inst), Some(&[][..]));
        }
    }
}

#[cfg(test)]
mod statepoint_tests {
    use super::*;

    #[test]
    fn failed_recovery_append_preserves_existing_state() {
        for overflow in [false, true] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let first = builder.add_source(GuestSource::new(0x1000)).unwrap();
            let second = builder.add_source(GuestSource::new(0x1004)).unwrap();
            let mut block = builder.block(builder.entry()).unwrap();
            let value = block.immediate(first, Type::I64, 1).unwrap();
            let flags = FlagRecovery::new(
                crate::RecoveryFlags::Native {
                    carry_inverted: false,
                },
                false,
            );
            let recovery = RecoveryValue::new(crate::StateSlot::Gpr(0), value);
            block.set_statepoint(first, flags, [recovery]).unwrap();
            let result = if overflow {
                block.set_statepoint(
                    second,
                    flags,
                    core::iter::repeat_n(recovery, usize::from(u16::MAX) + 1),
                )
            } else {
                let invalid = ValueId::from_index(block.owner.superblock.value_count()).unwrap();
                block.set_statepoint(
                    second,
                    flags,
                    [
                        recovery,
                        RecoveryValue::new(crate::StateSlot::Gpr(1), invalid),
                    ],
                )
            };
            assert!(matches!(
                result,
                Err(BuildError::InvalidValue(_))
                    | Err(BuildError::Arena(ArenaError::CapacityExceeded))
            ));
            assert_eq!(block.statepoint, Some(first));
            assert_eq!(block.owner.superblock.recovery_values, [recovery]);
            assert_eq!(block.owner.superblock.source_recovery(first), Some(flags));
            assert_eq!(
                block.owner.superblock.source_recovery_values(first),
                &[recovery]
            );
            assert_eq!(block.owner.superblock.source_recovery(second), None);
            assert!(
                block
                    .owner
                    .superblock
                    .source_recovery_values(second)
                    .is_empty()
            );
            block.set_statepoint(second, flags, [recovery]).unwrap();
            assert_eq!(block.statepoint, Some(second));
            assert_eq!(block.owner.superblock.recovery_values, [recovery, recovery]);
        }
    }
}

#[cfg(test)]
mod zero_extension_tests {
    use super::*;

    #[test]
    fn producer_width_and_opcode_determine_upper_bits() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        for (opcode, ty, expected) in [
            (Opcode::Immediate, Type::I8, false),
            (Opcode::Add, Type::I16, false),
            (Opcode::Extract, Type::I8, true),
            (Opcode::Truncate, Type::I16, true),
            (Opcode::Immediate, Type::I32, true),
            (Opcode::Add, Type::I32, true),
            (Opcode::ReadState, Type::I32, false),
            (Opcode::UnsignedMulWide, Type::I32, false),
            (Opcode::SignedMulWide, Type::I32, false),
            (Opcode::Add, Type::I64, false),
        ] {
            // Insert directly to test the producer without construction-time folding.
            let value = block
                .append_ir(opcode, None, &[], &[ty], 0)
                .unwrap()
                .get(0)
                .unwrap();
            assert_eq!(block.is_zero_extended(value), expected, "{opcode:?} {ty:?}");
        }
    }

    #[test]
    fn aliases_and_copies_keep_the_requested_width() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let value = block
            .append_ir(Opcode::Truncate, None, &[], &[Type::I16], 0)
            .unwrap()
            .get(0)
            .unwrap();
        let copied = block
            .append_ir(Opcode::Copy, None, &[value], &[Type::I16], 0)
            .unwrap()
            .get(0)
            .unwrap();
        for (ty, expected) in [
            (Type::I8, false),
            (Type::I16, true),
            (Type::I32, true),
            (Type::I64, false),
        ] {
            let view = block.register_view(copied, ty).unwrap();
            assert_eq!(block.is_zero_extended(view), expected, "{ty:?}");
        }
    }

    #[test]
    fn extensions_check_input_width_and_secondary_results_are_rejected() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let input = block
            .append_ir(Opcode::ReadState, None, &[], &[Type::I16], 0)
            .unwrap()
            .get(0)
            .unwrap();
        let extended = block
            .append_ir(Opcode::ZeroExtend, None, &[input], &[Type::I32], 0)
            .unwrap()
            .get(0)
            .unwrap();
        for (ty, expected) in [(Type::I8, false), (Type::I16, true), (Type::I32, true)] {
            let view = block.register_view(extended, ty).unwrap();
            assert_eq!(block.is_zero_extended(view), expected, "{ty:?}");
        }
        let results = block
            .append_ir(
                Opcode::UnsignedMulWide,
                None,
                &[input, input],
                &[Type::I32, Type::I32],
                0,
            )
            .unwrap();
        assert!(!block.is_zero_extended(results.get(0).unwrap()));
        assert!(!block.is_zero_extended(results.get(1).unwrap()));
    }

    #[test]
    fn sign_extend_folds_non_negative_and_keeps_negative_widths() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let raw = block
            .read_state(source, Type::I64, crate::StateSlot::Gpr(0))
            .unwrap();
        let high_byte = block.extract(source, raw, Type::I8, 1).unwrap();
        let widened = block.zero_extend(source, high_byte, Type::I64).unwrap();
        let widened_i32 = block.register_view(widened, Type::I32).unwrap();
        let signed = block.sign_extend(source, widened_i32, Type::I64).unwrap();
        assert_eq!(
            block.owner.superblock.resolve_alias(signed),
            Some(high_byte)
        );

        let byte_signed = block.sign_extend(source, high_byte, Type::I64).unwrap();
        assert_eq!(
            block.defining_instruction(byte_signed).map(|(op, _)| op),
            Some(Opcode::SignExtend)
        );

        let raw_i32 = block.register_view(raw, Type::I32).unwrap();
        let z1 = block.zero_extend(source, raw_i32, Type::I64).unwrap();
        let z2 = block.zero_extend(source, raw_i32, Type::I64).unwrap();
        assert_eq!(z1, z2);
        assert_eq!(block.register_view(z1, Type::I32).unwrap(), raw_i32);

        let mask = block.immediate(source, Type::I32, 0x7fff_ffff).unwrap();
        let masked = block.and(source, raw_i32, mask, Type::I32).unwrap();
        let masked_signed = block.sign_extend(source, masked, Type::I64).unwrap();
        assert_eq!(
            block.owner.superblock.resolve_alias(masked_signed),
            Some(masked)
        );

        let shift = block.immediate(source, Type::I8, 1).unwrap();
        let shifted = block
            .shift_right(source, raw_i32, shift, Type::I32)
            .unwrap();
        let shifted_signed = block.sign_extend(source, shifted, Type::I64).unwrap();
        assert_eq!(
            block.owner.superblock.resolve_alias(shifted_signed),
            Some(shifted)
        );
    }
}

fn truncate_to(value: u64, ty: Type) -> u64 {
    match ty.bit_width() {
        Some(bits) if bits < 64 => value & ((1_u64 << bits) - 1),
        Some(_) => value,
        None => value,
    }
}

fn immediate_aux(opcode: Opcode, result_types: &[Type], aux: u64) -> u64 {
    if opcode == Opcode::Immediate
        && let Some(&ty) = result_types.first()
    {
        truncate_to(aux, ty)
    } else {
        aux
    }
}

fn sign_extend_from(value: u64, from: Type, to: Type) -> u64 {
    let Some(bits) = from.bit_width() else {
        return truncate_to(value, to);
    };
    let extended = if bits < 64 {
        let shift = 64 - bits;
        ((value << shift) as i64 >> shift) as u64
    } else {
        value
    };
    truncate_to(extended, to)
}

fn all_ones(ty: Type) -> Option<u64> {
    ty.bit_width().map(|bits| {
        if bits < 64 {
            (1_u64 << bits) - 1
        } else {
            u64::MAX
        }
    })
}

#[cfg(test)]
mod memory_selection_tests {
    use super::*;
    use crate::{
        AccessSize, Alignment, FaultMode, MemoryOperand, MemoryOrder, RestartMode, StateSlot,
    };

    #[test]
    fn variable_offsets_respect_state_bound_addresses() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let base = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap();
        let offset = block
            .read_state(source, Type::I64, StateSlot::Gpr(1))
            .unwrap();
        let address = block.add(source, base, offset, Type::I64).unwrap();
        let access = MemoryAccess::temporal(
            AccessSize::Qword,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            FaultMode::Guest,
            RestartMode::Source,
        )
        .unwrap();
        assert_eq!(
            block.select_memory(address, access),
            (base, offset, MemoryOffset::Register { scaled: false })
        );
        block.mark_state_bound(address).unwrap();
        assert_eq!(
            block.select_memory(address, access),
            (address, address, MemoryOffset::Base)
        );
    }

    #[test]
    fn large_constant_displacement_uses_register_offset() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let base = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("base must build: {error:?}"));
        let displacement = block
            .immediate(source, Type::I64, 0x1_4280)
            .unwrap_or_else(|error| panic!("displacement must build: {error:?}"));
        let address = block
            .add(source, base, displacement, Type::I64)
            .unwrap_or_else(|error| panic!("address must build: {error:?}"));
        let access = MemoryAccess::temporal(
            AccessSize::Qword,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            FaultMode::Guest,
            RestartMode::Source,
        )
        .unwrap_or_else(|error| panic!("access must build: {error:?}"));

        assert_eq!(
            block.select_memory(address, access),
            (base, displacement, MemoryOffset::Register { scaled: false })
        );
    }

    #[test]
    fn ordered_scalar_displacement_keeps_encodable_address_arithmetic() {
        for (order, size, displacement, keep_add) in [
            (MemoryOrder::AcqRel, AccessSize::Qword, -0x230, true),
            (MemoryOrder::AcqRel, AccessSize::Qword, -0xfff, true),
            (MemoryOrder::AcqRel, AccessSize::Qword, -0x1000, true),
            (MemoryOrder::AcqRel, AccessSize::Qword, 0xfff000, true),
            (MemoryOrder::AcqRel, AccessSize::Qword, -0x1001, false),
            (MemoryOrder::AcqRel, AccessSize::Qword, i64::MIN, false),
            (MemoryOrder::Relaxed, AccessSize::Qword, -0x230, false),
            (MemoryOrder::AcqRel, AccessSize::Vec128, -0x230, false),
        ] {
            let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
            let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
            let entry = builder.entry();
            let mut block = builder.block(entry).unwrap();
            let base = block
                .read_state(source, Type::I64, StateSlot::Gpr(0))
                .unwrap();
            let offset = block
                .immediate(source, Type::I64, displacement as u64)
                .unwrap();
            let address = block.add(source, base, offset, Type::I64).unwrap();
            let access = MemoryAccess::temporal(
                size,
                Alignment::Unknown,
                order,
                FaultMode::Guest,
                RestartMode::Source,
            )
            .unwrap();
            let expected = if keep_add {
                (address, address, MemoryOffset::Base)
            } else {
                (base, offset, MemoryOffset::Register { scaled: false })
            };
            assert_eq!(
                block.select_memory(address, access),
                expected,
                "order={order:?} size={size:?} displacement={displacement}"
            );
        }
    }

    #[test]
    fn missing_statepoint_does_not_leave_an_instruction() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let access = builder
            .add_memory(
                MemoryAccess::temporal(
                    AccessSize::Qword,
                    Alignment::Unknown,
                    MemoryOrder::Relaxed,
                    FaultMode::Guest,
                    RestartMode::Source,
                )
                .unwrap_or_else(|error| panic!("access must build: {error:?}")),
            )
            .unwrap_or_else(|error| panic!("access must fit: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let address = block
            .immediate(source, Type::I64, 0x2000)
            .unwrap_or_else(|error| panic!("address must build: {error:?}"));

        assert!(matches!(
            block.load_mem(
                source,
                address,
                address,
                Type::I64,
                MemoryOperand::new(access, MemoryOffset::Base),
            ),
            Err(BuildError::MissingStatepoint(_))
        ));

        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Value(address))
            .unwrap_or_else(|error| panic!("entry must seal: {error:?}"));
        builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
    }
}

#[cfg(test)]
mod immediate_tests {
    use super::*;
    use crate::{Shift, ShiftType};

    #[test]
    fn immediate_value_ignores_narrow_aliases() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let wide = block.immediate(source, Type::I64, 0x1_0000_0000).unwrap();
        let narrow = block.register_view(wide, Type::I32).unwrap();
        assert_eq!(block.immediate_value(wide), Some(0x1_0000_0000));
        assert_eq!(block.immediate_value(narrow), None);
    }

    #[test]
    fn expression_index_matches_reverse_search() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let lhs = block
            .read_state(source, Type::I64, crate::StateSlot::Gpr(0))
            .unwrap();
        let rhs = block
            .read_state(source, Type::I64, crate::StateSlot::Gpr(1))
            .unwrap();
        for index in 0..128_u64 {
            // Raw insertion also tests that the newest equal definition wins.
            for (opcode, inputs, ty, aux) in [
                (Opcode::Immediate, &[][..], Type::I32, index % 37),
                (Opcode::Immediate, &[][..], Type::I64, index % 37),
                (Opcode::Add, &[lhs, rhs][..], Type::I64, 0),
                (Opcode::Add, &[rhs, lhs][..], Type::I64, 0),
                (
                    Opcode::AddShift,
                    &[lhs, rhs][..],
                    Type::I64,
                    Shift::new(ShiftType::Lsl, (index % 7) as u8)
                        .unwrap()
                        .encode(),
                ),
            ] {
                let value = block
                    .append_ir(opcode, Some(source), inputs, &[ty], aux)
                    .unwrap()
                    .get(0)
                    .unwrap();
                let indexed = block.find_expression(opcode, inputs, ty, aux);
                assert_eq!(indexed, Some(value));
                assert_eq!(
                    indexed,
                    ExpressionCache::find_linear(
                        &block.owner.superblock,
                        block.block,
                        opcode,
                        inputs,
                        ty,
                        aux
                    )
                );
            }
        }
        assert!(block.owner.expressions.is_indexed());
        assert_eq!(
            block.find_expression(Opcode::Immediate, &[], Type::I64, 999),
            None
        );
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
            .unwrap();
        builder.finish().unwrap();
    }

    #[test]
    fn expression_index_is_local_and_small_blocks_do_not_allocate_it() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let next = builder.create_block().unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        block.immediate(source, Type::I64, 0x1234).unwrap();
        assert!(!block.owner.expressions.is_indexed());
        for value in 0..128 {
            block.immediate(source, Type::I64, value).unwrap();
        }
        assert!(block.owner.expressions.is_indexed());
        let edge = block.edge(next).unwrap();
        block.jump(Some(source), edge).unwrap();
        let mut block = builder.block(next).unwrap();
        for value in 0..128 {
            block.immediate(source, Type::I64, value).unwrap();
        }
        assert!(block.owner.expressions.is_indexed());
        assert_eq!(
            block.find_expression(Opcode::Immediate, &[], Type::I64, 0x1234),
            None
        );
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
            .unwrap();
        builder.finish().unwrap();
    }

    #[test]
    fn expression_index_keeps_vector_extension_parameters() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let input = block
            .read_state(source, Type::V128, crate::StateSlot::Vector(0))
            .unwrap();
        for value in 0..128 {
            block.immediate(source, Type::I64, value).unwrap();
        }
        let mut definitions = Vec::new();
        for kind in [crate::VectorExtendKind::Sign, crate::VectorExtendKind::Zero] {
            for target in [crate::ElementSize::I16, crate::ElementSize::I32] {
                let aux = crate::VectorExtendOp::new(kind, crate::ElementSize::I8, target).encode();
                let value = block
                    .append_ir(
                        Opcode::VectorExtend,
                        Some(source),
                        &[input],
                        &[Type::V128],
                        aux,
                    )
                    .unwrap()
                    .get(0)
                    .unwrap();
                definitions.push((aux, value));
            }
        }
        for (aux, value) in definitions {
            assert_eq!(
                block.find_expression(Opcode::VectorExtend, &[input], Type::V128, aux),
                Some(value)
            );
            assert_eq!(
                ExpressionCache::find_linear(
                    &block.owner.superblock,
                    block.block,
                    Opcode::VectorExtend,
                    &[input],
                    Type::V128,
                    aux
                ),
                Some(value)
            );
        }
        block
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x2000))
            .unwrap();
        builder.finish().unwrap();
    }

    #[test]
    fn reuses_same_typed_immediate_within_a_block() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));

        let first = block
            .immediate(source, Type::I64, 0x1_4280)
            .unwrap_or_else(|error| panic!("immediate must build: {error:?}"));
        let second = block
            .immediate(source, Type::I64, 0x1_4280)
            .unwrap_or_else(|error| panic!("immediate must build: {error:?}"));

        assert_eq!(first, second);
    }

    #[test]
    fn immediate_cache_collisions_keep_existing_canonical_values() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));

        let first = block
            .immediate(source, Type::I64, 0)
            .unwrap_or_else(|error| panic!("immediate must build: {error:?}"));
        let _collision = block
            .immediate(source, Type::I64, IMMEDIATE_CACHE_SLOTS as u64)
            .unwrap_or_else(|error| panic!("immediate must build: {error:?}"));
        let repeated = block
            .immediate(source, Type::I64, 0)
            .unwrap_or_else(|error| panic!("immediate must build: {error:?}"));

        assert_eq!(first, repeated);
    }

    #[test]
    fn preserves_immediate_type_distinctions() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));

        let word = block
            .immediate(source, Type::I32, 1)
            .unwrap_or_else(|error| panic!("immediate must build: {error:?}"));
        let quad = block
            .immediate(source, Type::I64, 1)
            .unwrap_or_else(|error| panic!("immediate must build: {error:?}"));

        assert_ne!(word, quad);
    }

    #[test]
    fn truncates_immediates_before_caching_and_branch_folding() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let wrapped = block
            .immediate(source, Type::I8, 0x100)
            .unwrap_or_else(|error| panic!("wrapped immediate must build: {error:?}"));
        let zero = block
            .immediate(source, Type::I8, 0)
            .unwrap_or_else(|error| panic!("zero must build: {error:?}"));

        assert_eq!(wrapped, zero);
        assert_eq!(block.immediate_value(wrapped), Some(0));

        block
            .branch_targets(
                Some(source),
                wrapped,
                crate::BranchTarget::Exit {
                    reason: ExitReason::Direct,
                    target: ExitTarget::Guest(0x2000),
                },
                crate::BranchTarget::Exit {
                    reason: ExitReason::Direct,
                    target: ExitTarget::Guest(0x3000),
                },
            )
            .unwrap_or_else(|error| panic!("entry must seal: {error:?}"));
        let superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
        let condition = superblock
            .block(entry)
            .and_then(|block| block.terminator())
            .and_then(|terminator| match terminator.kind() {
                TerminatorKind::Branch { condition, .. } => Some(condition),
                _ => None,
            });
        assert_eq!(condition, Some(crate::BranchCondition::Constant(false)));
    }

    #[test]
    fn fixed_operations_reject_unknown_values() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let unknown = ValueId::from_index(100)
            .unwrap_or_else(|| panic!("test value ID must be representable"));

        assert_eq!(
            block.copy(source, unknown, Type::I64),
            Err(BuildError::InvalidValue(unknown))
        );
    }

    #[test]
    fn is_known_nonzero_respects_narrow_view_width() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let high_only = block
            .immediate(source, Type::I64, 1_u64 << 32)
            .unwrap_or_else(|error| panic!("high_only must build: {error:?}"));
        let low_view = block
            .register_view(high_only, Type::I32)
            .unwrap_or_else(|error| panic!("low_view must build: {error:?}"));
        assert!(block.is_known_nonzero(high_only));
        assert!(!block.is_known_nonzero(low_view));

        let low_bit = block
            .immediate(source, Type::I64, 1)
            .unwrap_or_else(|error| panic!("low_bit must build: {error:?}"));
        let low_bit_view = block
            .register_view(low_bit, Type::I32)
            .unwrap_or_else(|error| panic!("low_bit_view must build: {error:?}"));
        assert!(block.is_known_nonzero(low_bit_view));

        let gpr = block
            .read_state(source, Type::I64, crate::StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("gpr must build: {error:?}"));
        let ored = block
            .or(source, gpr, low_bit, Type::I64)
            .unwrap_or_else(|error| panic!("or must build: {error:?}"));
        assert!(block.is_known_nonzero(ored));
    }

    #[test]
    fn preserve_nzcv_icmp_does_not_fold_into_compare_branch() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let lhs = block
            .read_state(source, Type::I64, crate::StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("lhs must build: {error:?}"));
        let rhs = block
            .immediate(source, Type::I64, 0)
            .unwrap_or_else(|error| panic!("rhs must build: {error:?}"));
        let cmp = block
            .icmp(source, lhs, rhs, NzcvControl::new(NzcvCondition::NotEqual))
            .unwrap_or_else(|error| panic!("icmp must build: {error:?}"));
        block
            .branch_targets(
                Some(source),
                cmp,
                crate::BranchTarget::Exit {
                    reason: ExitReason::Direct,
                    target: ExitTarget::Guest(0x2000),
                },
                crate::BranchTarget::Exit {
                    reason: ExitReason::Direct,
                    target: ExitTarget::Guest(0x3000),
                },
            )
            .unwrap_or_else(|error| panic!("branch must build: {error:?}"));
        let superblock = builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
        let condition = superblock
            .block(entry)
            .and_then(|block| block.terminator())
            .and_then(|terminator| match terminator.kind() {
                TerminatorKind::Branch { condition, .. } => Some(condition),
                _ => None,
            });
        assert_eq!(condition, Some(crate::BranchCondition::Value(cmp)));
    }
}

#[cfg(test)]
mod condition_selection_tests {
    use super::*;
    use crate::StateSlot;

    #[test]
    fn folds_and_zero_compare_into_select_test() {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must build: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let input = block
            .read_state(source, Type::I64, StateSlot::Gpr(0))
            .unwrap_or_else(|error| panic!("input must build: {error:?}"));
        let mask = block
            .immediate(source, Type::I64, 0xc0)
            .unwrap_or_else(|error| panic!("mask must build: {error:?}"));
        let masked = block
            .and(source, input, mask, Type::I64)
            .unwrap_or_else(|error| panic!("and must build: {error:?}"));
        let zero = block
            .immediate(source, Type::I64, 0)
            .unwrap_or_else(|error| panic!("zero must build: {error:?}"));
        let control = NzcvControl::new(NzcvCondition::NotEqual);
        let condition = block
            .icmp(source, masked, zero, control)
            .unwrap_or_else(|error| panic!("compare must build: {error:?}"));
        let selected = block
            .select(source, condition, input, zero, Type::I64)
            .unwrap_or_else(|error| panic!("select must build: {error:?}"));

        let (opcode, inst) = block
            .defining_instruction(selected)
            .unwrap_or_else(|| panic!("select result must have a definition"));
        assert_eq!(opcode, Opcode::SelectTest);
        assert_eq!(
            NzcvControl::decode(block.owner.superblock.instructions[inst].aux()),
            Some(control)
        );

        block
            .exit(
                Some(source),
                ExitReason::Direct,
                ExitTarget::Value(selected),
            )
            .unwrap_or_else(|error| panic!("entry must seal: {error:?}"));
        builder
            .finish()
            .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
    }
}

/// Handle returned after a block has been closed with a terminator.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ClosedBlock(BlockId);

impl ClosedBlock {
    #[must_use]
    pub const fn id(&self) -> BlockId {
        self.0
    }
}

/// Fixed result set returned by generated operation builders.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Results<const N: usize>([ValueId; N]);

impl<const N: usize> Results<N> {
    #[must_use]
    pub const fn into_array(self) -> [ValueId; N] {
        self.0
    }
}

impl<const N: usize> Index<usize> for Results<N> {
    type Output = ValueId;

    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index]
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct AppendedValues {
    first: Option<ValueId>,
    len: u8,
}

impl AppendedValues {
    fn get(self, index: usize) -> Option<ValueId> {
        if index >= self.len as usize {
            return None;
        }
        ValueId::from_index(self.first?.index().checked_add(index)?)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BuildError {
    Arena(ArenaError),
    BlockAlreadyOpened(BlockId),
    BranchConditionType,
    InvalidBlock(BlockId),
    InvalidInstruction(InstId),
    MissingStatepoint(InstId),
    InvalidSource(SourceId),
    InvalidValue(ValueId),
    ListTooLong,
    OpcodeArity(Opcode),
    OpcodeTypes(Opcode),
    StorageOverflow,
    UnsealedBlock(BlockId),
    Verification(VerifyError),
}

impl From<ArenaError> for BuildError {
    fn from(value: ArenaError) -> Self {
        Self::Arena(value)
    }
}

fn list_start(len: usize) -> Result<u32, BuildError> {
    u32::try_from(len).map_err(|_| BuildError::StorageOverflow)
}

fn take_reserved<T>(mut buffer: Vec<T>, capacity: usize) -> Vec<T> {
    buffer.clear();
    buffer.reserve(capacity);
    buffer
}
