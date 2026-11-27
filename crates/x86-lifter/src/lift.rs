mod cfg;
mod context;
mod control;
mod edges;
mod flags;
mod input;
mod instruction;
mod operand;
mod source;
mod state;

use alloc::vec;

use aarch64_ir::BufferPool;
use aarch64_ir::{ExitTarget, GuestMode, MemoryOrder, SuperBlock, SuperBlockBuilder};

use crate::LiftError;
use crate::support::{StatepointMode, is_terminator, statepoint_mode_with_class};

use cfg::{Cfg, ExitValue, Flow, Target, Transfer};
use context::LiftCtx;
use edges::{Destination, Terminator, resolve_flow};
use flags::FlagState;
pub use input::{BlockEntry, DecodedBlock, InlinedCall};
use state::{GuestState, GuestStateLayout};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum SoftwareInterruptAbi {
    Linux = 0,
    Windows = 1,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LiftOptions {
    pub memory_order: MemoryOrder,
    pub relax_stack_memory: bool,
    pub processor_id: u32,
    pub precise_faults: bool,
    pub reproduce_imul_parity: bool,
    pub deliver_pending_x87_exceptions: bool,
    pub strict_simd_alignment: bool,
    pub interrupt_polling: bool,
    pub software_interrupt_abi: SoftwareInterruptAbi,
}

impl LiftOptions {
    #[must_use]
    const fn with_memory_order(mut self, memory_order: MemoryOrder) -> Self {
        self.memory_order = memory_order;
        self
    }
}

pub(super) type BlockBuilder<'a> = aarch64_ir::BlockBuilder<'a, aarch64_ir::Open>;

pub fn lift(
    mode: GuestMode,
    options: LiftOptions,
    blocks: &[DecodedBlock<'_>],
) -> Result<SuperBlock, LiftError> {
    lift_pooled(mode, options, blocks, &BufferPool::default())
}

/// Lifts a decode window, taking SSA construction buffers from `pool`.
pub fn lift_pooled(
    mode: GuestMode,
    options: LiftOptions,
    blocks: &[DecodedBlock<'_>],
    pool: &BufferPool,
) -> Result<SuperBlock, LiftError> {
    lift_pooled_timed(mode, options, blocks, pool, None).map(|(ir, _)| ir)
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct LiftTiming {
    pub input: u64,
    pub cfg: u64,
    pub setup: u64,
    pub body: u64,
    pub finish: u64,
}

pub fn lift_pooled_timed(
    mode: GuestMode,
    options: LiftOptions,
    blocks: &[DecodedBlock<'_>],
    pool: &BufferPool,
    timer: Option<fn() -> u64>,
) -> Result<(SuperBlock, LiftTiming), LiftError> {
    let started = read_counter(timer);
    let instruction_count = blocks.iter().try_fold(0usize, |count, block| {
        if block.instructions().is_empty() {
            return Err(LiftError::EmptyBlock);
        }
        let extra = block
            .inlined_call()
            .map_or(0, |call| call.instructions().len());
        count
            .checked_add(block.instructions().len())
            .and_then(|count| count.checked_add(extra))
            .ok_or(LiftError::EmptyBlock)
    })?;
    if instruction_count == 0 {
        return Err(LiftError::EmptyBlock);
    }
    let input_at = read_counter(timer);
    let cfg = Cfg::build(blocks, mode, options.software_interrupt_abi)?;
    let primary_index = blocks
        .iter()
        .position(|block| block.is_primary())
        .unwrap_or(0);
    let mut interrupt_blocks = pool.take_flags();
    interrupt_blocks.resize(blocks.len(), false);
    if options.interrupt_polling {
        cfg.mark_loop_polls(&mut interrupt_blocks);
    }
    let cfg_at = read_counter(timer);
    let mut predecessor_counts = pool.take_shorts();
    predecessor_counts.resize(blocks.len(), 0);
    fill_predecessor_counts(cfg.flows(), &mut predecessor_counts);
    let mut entry_flags_inline = [None; 8];
    let mut entry_flags_heap = if blocks.len() > entry_flags_inline.len() {
        vec![None; blocks.len()]
    } else {
        alloc::vec::Vec::new()
    };
    let entry_flags: &mut [Option<FlagState>] = if blocks.len() > entry_flags_inline.len() {
        &mut entry_flags_heap
    } else {
        &mut entry_flags_inline[..blocks.len()]
    };
    let mut entry_ymm_zero = pool.take_shorts();
    entry_ymm_zero.resize(blocks.len(), 0);
    let mut entry_stack_derived = pool.take_shorts();
    entry_stack_derived.resize(blocks.len(), 1_u16 << 4);

    let mut builder = SuperBlockBuilder::pooled(mode, instruction_count, Some(pool))?;
    let state_layout = GuestStateLayout::new(mode);
    let entry = builder.entry();
    let mut body_blocks = pool.take_blocks();
    body_blocks.reserve(blocks.len());
    for index in 0..blocks.len() {
        body_blocks.push(if index == primary_index {
            entry
        } else {
            builder.create_block()?
        });
    }
    builder.set_primary_block(entry)?;
    let setup_at = read_counter(timer);

    let mut state = GuestState::new(state_layout, FlagState::new());
    for block_index in 0..blocks.len() {
        let input = blocks[block_index];
        let instructions = input.instructions();
        let last = instructions
            .last()
            .unwrap_or_else(|| unreachable!("decoded blocks were validated as non-empty"));
        let body_len = if is_terminator(last) {
            instructions.len() - 1
        } else {
            instructions.len()
        };
        let last_options = options
            .with_memory_order(input.memory_order(instructions.len() - 1, options.memory_order));

        let flags = entry_flags[block_index].unwrap_or_else(FlagState::new);
        if block_index == 0 {
            state.set_flags(flags);
        } else {
            state.reset(flags);
        }
        state.seed_ymm_high_zeros(entry_ymm_zero[block_index]);
        state.seed_stack_derived(entry_stack_derived[block_index]);
        let mut block = builder.block(body_blocks[block_index])?;
        let mut expected_ip = instructions[0].ip();
        let mut last_source = None;
        for inst_index in 0..body_len {
            let instruction = &instructions[inst_index];
            let (source, class, has_static_trap) = source::add(
                &mut block,
                instruction,
                inst_index,
                instructions.len(),
                &mut expected_ip,
            )?;
            if inst_index == 0 && input.is_entrypoint() {
                block.set_entry_source(source)?;
            }
            last_source = Some(source);
            prepare_instruction(
                &mut block,
                &mut state,
                source,
                inst_index == 0 && interrupt_blocks[block_index],
                statepoint_mode_with_class(
                    instruction,
                    class,
                    has_static_trap,
                    options.precise_faults,
                    options.deliver_pending_x87_exceptions,
                ),
            )?;
            let instruction_options =
                options.with_memory_order(input.memory_order(inst_index, options.memory_order));
            let mut ctx = LiftCtx::new(
                &mut block,
                &mut state,
                instruction,
                source,
                mode,
                instruction_options,
            );
            instruction::lift(&mut ctx, class)?;
            block.clear_statepoint();
        }

        let (source, last_statepoint, last_class) = if body_len == instructions.len() {
            (
                last_source.unwrap_or_else(|| unreachable!("decoded blocks are non-empty")),
                StatepointMode::None,
                None,
            )
        } else {
            let (source, class, has_static_trap) = source::add(
                &mut block,
                last,
                instructions.len() - 1,
                instructions.len(),
                &mut expected_ip,
            )?;
            if body_len == 0 && input.is_entrypoint() {
                block.set_entry_source(source)?;
            }
            let sp = statepoint_mode_with_class(
                last,
                class,
                has_static_trap,
                options.precise_faults,
                options.deliver_pending_x87_exceptions,
            );
            (source, sp, Some(class))
        };
        if body_len > 0 && input.inlined_call().is_some() {
            state.flush_rsp(&mut block)?;
        }
        prepare_instruction(
            &mut block,
            &mut state,
            source,
            body_len == 0 && interrupt_blocks[block_index],
            last_statepoint,
        )?;
        if let Some(class) = last_class
            && options.deliver_pending_x87_exceptions
            && crate::support::delivers_pending_x87_with_class(last, class)
        {
            let mut ctx = LiftCtx::new(&mut block, &mut state, last, source, mode, last_options);
            ctx.x87_pending_exception()?;
        }
        let flow = cfg.flow(block_index)?;
        if let Some(inlined) = input.inlined_call() {
            lift_inlined_call(
                block,
                &mut state,
                last,
                source,
                mode,
                options,
                last_options,
                inlined,
                block_index,
                flow,
                blocks,
                &body_blocks,
                &predecessor_counts,
                entry_flags,
                &mut entry_ymm_zero,
                &mut entry_stack_derived,
            )?;
            continue;
        }
        match resolve_flow(&body_blocks, flow) {
            Terminator::Jump { target, transfer } => {
                let (transfer_value, return_address) = if transfer == Transfer::Call {
                    let mut ctx =
                        LiftCtx::new(&mut block, &mut state, last, source, mode, last_options);
                    let (target, return_address) = ctx.prepare_call()?;
                    (target, Some(return_address))
                } else if transfer == Transfer::None {
                    (None, None)
                } else {
                    let mut ctx =
                        LiftCtx::new(&mut block, &mut state, last, source, mode, last_options);
                    (ctx.prepare_transfer(transfer)?, None)
                };
                state.flags_mut().finish(&mut block, source)?;
                state.flush(&mut block)?;
                let edge_flags = state.edge_flags(&block);
                propagate_flags(
                    block_index,
                    flow,
                    edge_flags,
                    blocks,
                    &predecessor_counts,
                    entry_flags,
                );
                propagate_ymm_zero(
                    block_index,
                    flow,
                    state.ymm_high_zero_mask(),
                    blocks,
                    &predecessor_counts,
                    &mut entry_ymm_zero,
                );
                propagate_stack_derived(
                    block_index,
                    flow,
                    state.stack_derived_mask(),
                    blocks,
                    &predecessor_counts,
                    &mut entry_stack_derived,
                );
                block.clear_statepoint();
                match target {
                    Destination::Block(target) => {
                        let edge = block.edge(target)?;
                        block.jump(Some(source), edge)?;
                    }
                    Destination::Exit { reason, value } => {
                        let target = exit_target(value, transfer_value)?;
                        if reason == aarch64_ir::ExitReason::Call {
                            block.call(
                                Some(source),
                                target,
                                return_address.ok_or(LiftError::MissingTransferValue)?,
                            )?;
                        } else {
                            block.exit(Some(source), reason, target)?;
                        }
                    }
                }
            }
            Terminator::Branch { taken, skipped } => {
                state.flags_mut().finish(&mut block, source)?;
                let (condition, transfer_value) = {
                    let mut ctx =
                        LiftCtx::new(&mut block, &mut state, last, source, mode, last_options);
                    ctx.branch_condition()?
                };
                state.flush(&mut block)?;
                let edge_flags = state.edge_flags(&block);
                propagate_flags(
                    block_index,
                    flow,
                    edge_flags,
                    blocks,
                    &predecessor_counts,
                    entry_flags,
                );
                propagate_ymm_zero(
                    block_index,
                    flow,
                    state.ymm_high_zero_mask(),
                    blocks,
                    &predecessor_counts,
                    &mut entry_ymm_zero,
                );
                propagate_stack_derived(
                    block_index,
                    flow,
                    state.stack_derived_mask(),
                    blocks,
                    &predecessor_counts,
                    &mut entry_stack_derived,
                );
                block.clear_statepoint();
                let taken = branch_target(&mut block, taken, transfer_value)?;
                let skipped = branch_target(&mut block, skipped, transfer_value)?;
                block.branch_targets(Some(source), condition, taken, skipped)?;
            }
        }
    }
    let body_at = read_counter(timer);

    let ir = builder.finish_pooled(pool)?;
    let finished_at = read_counter(timer);
    pool.give_flags(interrupt_blocks);
    pool.give_shorts(predecessor_counts);
    pool.give_shorts(entry_ymm_zero);
    pool.give_shorts(entry_stack_derived);
    pool.give_blocks(body_blocks);
    Ok((
        ir,
        LiftTiming {
            input: input_at.wrapping_sub(started),
            cfg: cfg_at.wrapping_sub(input_at),
            setup: setup_at.wrapping_sub(cfg_at),
            body: body_at.wrapping_sub(setup_at),
            finish: finished_at.wrapping_sub(body_at),
        },
    ))
}

fn prepare_instruction(
    block: &mut BlockBuilder<'_>,
    state: &mut GuestState,
    source: aarch64_ir::SourceId,
    interrupt_poll: bool,
    statepoint: StatepointMode,
) -> Result<(), LiftError> {
    state.begin_instruction(source);
    if interrupt_poll {
        state.set_statepoint(block, source)?;
        block.interrupt_poll(source)?;
        if statepoint == StatepointMode::None {
            block.clear_statepoint();
        }
        return Ok(());
    }
    match statepoint {
        StatepointMode::None => {}
        StatepointMode::Empty => state.set_empty_statepoint(block, source)?,
        StatepointMode::Full => state.set_statepoint(block, source)?,
    }
    Ok(())
}

fn fill_predecessor_counts(flows: &[Flow], counts: &mut [u16]) {
    for flow in flows {
        match *flow {
            Flow::Jump { target, .. } => count_predecessor(target, counts),
            Flow::Branch { taken, skipped } => {
                count_predecessor(taken, counts);
                if !same_block(taken, skipped) {
                    count_predecessor(skipped, counts);
                }
            }
        }
    }
}

fn count_predecessor(target: Target, counts: &mut [u16]) {
    if let Target::Block(block) = target {
        counts[block] = counts[block].saturating_add(1);
    }
}

const fn same_block(lhs: Target, rhs: Target) -> bool {
    matches!((lhs, rhs), (Target::Block(lhs), Target::Block(rhs)) if lhs == rhs)
}

fn propagate_flags(
    source: usize,
    flow: Flow,
    flags: Option<FlagState>,
    blocks: &[DecodedBlock<'_>],
    predecessor_counts: &[u16],
    entry_flags: &mut [Option<FlagState>],
) {
    let Some(flags) = flags else {
        return;
    };
    let mut propagate = |target| {
        let Target::Block(target) = target else {
            return;
        };
        if target > source && predecessor_counts[target] == 1 && !blocks[target].is_entrypoint() {
            entry_flags[target] = Some(flags);
        }
    };

    match flow {
        Flow::Jump {
            target,
            transfer: Transfer::None,
        } => propagate(target),
        Flow::Branch { taken, skipped } => {
            propagate(taken);
            propagate(skipped);
        }
        Flow::Jump { .. } => {}
    }
}

fn propagate_ymm_zero(
    source: usize,
    flow: Flow,
    mask: u16,
    blocks: &[DecodedBlock<'_>],
    predecessor_counts: &[u16],
    entry_ymm_zero: &mut [u16],
) {
    if mask == 0 {
        return;
    }
    let mut propagate = |target| {
        let Target::Block(target) = target else {
            return;
        };
        if target > source && predecessor_counts[target] == 1 && !blocks[target].is_entrypoint() {
            entry_ymm_zero[target] = mask;
        }
    };

    match flow {
        Flow::Jump {
            target,
            transfer: Transfer::None,
        } => propagate(target),
        Flow::Branch { taken, skipped } => {
            propagate(taken);
            propagate(skipped);
        }
        Flow::Jump { .. } => {}
    }
}

fn propagate_stack_derived(
    source: usize,
    flow: Flow,
    mask: u16,
    blocks: &[DecodedBlock<'_>],
    predecessor_counts: &[u16],
    entry_stack_derived: &mut [u16],
) {
    if mask == (1_u16 << 4) {
        return;
    }
    let mut propagate = |target| {
        let Target::Block(target) = target else {
            return;
        };
        if target > source && predecessor_counts[target] == 1 && !blocks[target].is_entrypoint() {
            entry_stack_derived[target] = mask;
        }
    };

    match flow {
        Flow::Jump {
            target,
            transfer: Transfer::None,
        } => propagate(target),
        Flow::Branch { taken, skipped } => {
            propagate(taken);
            propagate(skipped);
        }
        Flow::Jump { .. } => {}
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn lift_inlined_call<'a>(
    mut block: BlockBuilder<'_>,
    state: &mut GuestState,
    last: &iced_x86::Instruction,
    source: aarch64_ir::SourceId,
    mode: GuestMode,
    options: LiftOptions,
    last_options: LiftOptions,
    inlined: InlinedCall<'a>,
    block_index: usize,
    flow: Flow,
    blocks: &[DecodedBlock<'a>],
    body_blocks: &[aarch64_ir::BlockId],
    predecessor_counts: &[u16],
    entry_flags: &mut [Option<FlagState>],
    entry_ymm_zero: &mut [u16],
    entry_stack_derived: &mut [u16],
) -> Result<(), LiftError> {
    let return_address = {
        let mut ctx = LiftCtx::new(&mut block, state, last, source, mode, last_options);
        let (_, return_address) = ctx.prepare_call()?;
        return_address
    };
    state.flush_rsp(&mut block)?;
    block.clear_statepoint();

    let callee_instructions = inlined.instructions();
    if callee_instructions.is_empty() {
        return Err(LiftError::EmptyBlock);
    }
    let callee_body_len = callee_instructions.len() - 1;
    let callee_last = &callee_instructions[callee_body_len];
    let mut callee_expected_ip = callee_instructions[0].ip();
    for callee_index in 0..callee_body_len {
        let callee_inst = &callee_instructions[callee_index];
        let (c_source, c_class, c_has_trap) = source::add(
            &mut block,
            callee_inst,
            callee_index,
            callee_instructions.len(),
            &mut callee_expected_ip,
        )?;
        prepare_instruction(
            &mut block,
            state,
            c_source,
            false,
            statepoint_mode_with_class(
                callee_inst,
                c_class,
                c_has_trap,
                options.precise_faults,
                options.deliver_pending_x87_exceptions,
            ),
        )?;
        let c_options =
            options.with_memory_order(inlined.memory_order(callee_index, options.memory_order));
        let mut ctx = LiftCtx::new(&mut block, state, callee_inst, c_source, mode, c_options);
        instruction::lift(&mut ctx, c_class)?;
        block.clear_statepoint();
    }

    let (ret_source, ret_class, ret_has_trap) = source::add(
        &mut block,
        callee_last,
        callee_body_len,
        callee_instructions.len(),
        &mut callee_expected_ip,
    )?;
    if ret_class != crate::InstClass::Return || ret_has_trap {
        return Err(LiftError::UnsupportedInstruction {
            ip: callee_last.ip(),
            code: callee_last.code(),
        });
    }
    prepare_instruction(
        &mut block,
        state,
        ret_source,
        false,
        statepoint_mode_with_class(
            callee_last,
            ret_class,
            ret_has_trap,
            options.precise_faults,
            options.deliver_pending_x87_exceptions,
        ),
    )?;
    if options.deliver_pending_x87_exceptions && crate::support::delivers_pending_x87(callee_last) {
        let ret_options =
            options.with_memory_order(inlined.memory_order(callee_body_len, options.memory_order));
        let mut ctx = LiftCtx::new(
            &mut block,
            state,
            callee_last,
            ret_source,
            mode,
            ret_options,
        );
        ctx.x87_pending_exception()?;
    }
    let popped = {
        let ret_options =
            options.with_memory_order(inlined.memory_order(callee_body_len, options.memory_order));
        let mut ctx = LiftCtx::new(
            &mut block,
            state,
            callee_last,
            ret_source,
            mode,
            ret_options,
        );
        ctx.prepare_transfer(Transfer::Return)?
            .ok_or(LiftError::MissingTransferValue)?
    };
    state.flags_mut().finish(&mut block, ret_source)?;
    let return_ty = block
        .value_type(popped)
        .ok_or(LiftError::MissingTransferValue)?;
    if block.value_type(return_address) != Some(return_ty) {
        return Err(LiftError::MissingTransferValue);
    }
    let diff = block.xor(ret_source, popped, return_address, return_ty)?;
    state.flush(&mut block)?;
    let edge_flags = state.edge_flags(&block);
    propagate_flags(
        block_index,
        flow,
        edge_flags,
        blocks,
        predecessor_counts,
        entry_flags,
    );
    propagate_ymm_zero(
        block_index,
        flow,
        state.ymm_high_zero_mask(),
        blocks,
        predecessor_counts,
        entry_ymm_zero,
    );
    propagate_stack_derived(
        block_index,
        flow,
        state.stack_derived_mask(),
        blocks,
        predecessor_counts,
        entry_stack_derived,
    );
    block.clear_statepoint();
    let Terminator::Branch { taken, skipped } = resolve_flow(body_blocks, flow) else {
        return Err(LiftError::MissingTransferValue);
    };
    let taken = branch_target(&mut block, taken, Some(popped))?;
    let skipped = branch_target(&mut block, skipped, None)?;
    block.branch_targets(
        Some(ret_source),
        aarch64_ir::BranchCondition::Value(diff),
        taken,
        skipped,
    )?;
    Ok(())
}

#[inline]
fn read_counter(timer: Option<fn() -> u64>) -> u64 {
    timer.map_or(0, |timer| timer())
}

fn exit_target(
    value: ExitValue,
    dynamic: Option<aarch64_ir::ValueId>,
) -> Result<ExitTarget, LiftError> {
    Ok(match value {
        ExitValue::Guest(rip) => ExitTarget::Guest(rip),
        ExitValue::Dynamic | ExitValue::Address => {
            ExitTarget::Value(dynamic.ok_or(LiftError::MissingTransferValue)?)
        }
    })
}

fn branch_target(
    block: &mut BlockBuilder<'_>,
    destination: Destination,
    dynamic: Option<aarch64_ir::ValueId>,
) -> Result<aarch64_ir::BranchTarget, LiftError> {
    Ok(match destination {
        Destination::Block(target) => aarch64_ir::BranchTarget::Block(block.edge(target)?),
        Destination::Exit { reason, value } => aarch64_ir::BranchTarget::Exit {
            reason,
            target: exit_target(value, dynamic)?,
        },
    })
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use aarch64_ir::{GuestMode, MemoryOperand, MemoryOrder, Opcode};
    use iced_x86::{Decoder, DecoderOptions};

    use super::{BlockEntry, DecodedBlock, LiftError, LiftOptions, SoftwareInterruptAbi, lift};

    fn options() -> LiftOptions {
        LiftOptions {
            memory_order: MemoryOrder::Barriered,
            relax_stack_memory: false,
            processor_id: 0,
            precise_faults: false,
            reproduce_imul_parity: false,
            deliver_pending_x87_exceptions: true,
            strict_simd_alignment: false,
            interrupt_polling: false,
            software_interrupt_abi: SoftwareInterruptAbi::Linux,
        }
    }

    #[test]
    fn rejects_an_empty_block_beside_nonempty_input() {
        let bytes = [0xc3];
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1000, DecoderOptions::AMD);
        let instruction = decoder.decode();
        let blocks = [
            DecodedBlock::new(&[], BlockEntry::Internal),
            DecodedBlock::new(core::slice::from_ref(&instruction), BlockEntry::Primary),
        ];

        assert!(matches!(
            lift(GuestMode::X86_64, options(), &blocks),
            Err(LiftError::EmptyBlock)
        ));
    }

    #[test]
    fn decoded_instruction_memory_orders_override_the_block_default() {
        let bytes = [0x48, 0x8b, 0x03, 0x48, 0x89, 0x11];
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1000, DecoderOptions::AMD);
        let mut instructions = Vec::new();
        while decoder.can_decode() {
            instructions.push(decoder.decode());
        }
        let orders = [MemoryOrder::Relaxed, MemoryOrder::AcqRel];
        let blocks = [DecodedBlock::with_memory_orders(
            &instructions,
            &orders,
            BlockEntry::Primary,
        )];
        let ir = lift(GuestMode::X86_64, options(), &blocks).expect("lift");

        assert_eq!(memory_order(&ir, Opcode::LoadMem), MemoryOrder::Relaxed);
        assert_eq!(memory_order(&ir, Opcode::StoreMem), MemoryOrder::AcqRel);
    }

    #[test]
    fn performance_relaxes_only_default_rsp_memory_loads() {
        let bytes = [0x8b, 0x44, 0x24, 0x08];
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1000, DecoderOptions::AMD);
        let instruction = decoder.decode();
        assert_eq!(instruction.memory_base(), iced_x86::Register::RSP);
        let instructions = [instruction];
        let blocks = [DecodedBlock::new(&instructions, BlockEntry::Primary)];
        let mut options = options();
        options.memory_order = MemoryOrder::AcqRel;
        options.relax_stack_memory = true;

        let ir = lift(GuestMode::X86_64, options, &blocks).expect("lift");
        assert_eq!(
            memory_order(&ir, Opcode::LoadMem),
            MemoryOrder::Relaxed,
            "{}",
            ir.display()
        );

        options.relax_stack_memory = false;
        let ir = lift(GuestMode::X86_64, options, &blocks).expect("lift");
        assert_eq!(memory_order(&ir, Opcode::LoadMem), MemoryOrder::AcqRel);
    }

    #[test]
    fn stack_memory_policy_preserves_other_accesses() {
        for (bytes, opcode, expected) in [
            (
                &[0x89, 0x44, 0x24, 0x08][..],
                Opcode::StoreMem,
                MemoryOrder::Relaxed,
            ),
            (
                &[0x8b, 0x45, 0x08][..],
                Opcode::LoadMem,
                MemoryOrder::AcqRel,
            ),
            (
                &[0x64, 0x8b, 0x44, 0x24, 0x08][..],
                Opcode::LoadMem,
                MemoryOrder::AcqRel,
            ),
            (
                &[0x65, 0x8b, 0x44, 0x24, 0x08][..],
                Opcode::LoadMem,
                MemoryOrder::AcqRel,
            ),
            (
                &[0x67, 0x8b, 0x44, 0x24, 0x08][..],
                Opcode::LoadMem,
                MemoryOrder::Relaxed,
            ),
        ] {
            let mut decoder = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::AMD);
            let instructions = [decoder.decode()];
            let blocks = [DecodedBlock::new(&instructions, BlockEntry::Primary)];
            let mut options = options();
            options.relax_stack_memory = true;
            options.memory_order = MemoryOrder::AcqRel;
            let ir = lift(GuestMode::X86_64, options, &blocks).expect("lift");
            assert_eq!(memory_order(&ir, opcode), expected, "{bytes:x?}");
            let orders = [MemoryOrder::Barriered];
            let blocks = [DecodedBlock::with_memory_orders(
                &instructions,
                &orders,
                BlockEntry::Primary,
            )];
            let ir = lift(GuestMode::X86_64, options, &blocks).expect("lift");
            assert_eq!(memory_order(&ir, opcode), MemoryOrder::Barriered);
        }
    }

    fn memory_order(ir: &aarch64_ir::SuperBlock, opcode: Opcode) -> MemoryOrder {
        let instruction = ir
            .instructions()
            .find_map(|(_, instruction)| (instruction.opcode() == opcode).then_some(instruction))
            .unwrap_or_else(|| panic!("missing {opcode:?} in:\n{}", ir.display()));
        let memory = MemoryOperand::decode(instruction.aux()).expect("memory operand");
        ir.memory_access(memory.access())
            .expect("memory access")
            .order()
    }
}
