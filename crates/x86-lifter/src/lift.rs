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
mod x87_window;

use alloc::vec;

use aarch64_ir::BufferPool;
use aarch64_ir::{ExitTarget, GuestMode, MemoryOrder, SuperBlock, SuperBlockBuilder, Type};
use iced_x86::{OpKind, Register};

use crate::gpr::GprView;
use crate::support::{
    StatepointMode, instruction_class, is_terminator, statepoint_mode_with_class,
};
use crate::{BinarySem, InstClass, LiftError};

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
    pub x87_precision_guard: Option<bool>,
    pub x87_fast_stack: bool,
    pub x87_fast_stack_ext80: bool,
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
    // Only acquire/release operands consult the stack origin of their base.
    if options.relax_stack_memory
        && blocks.len() > 1
        && (options.memory_order == MemoryOrder::AcqRel
            || blocks.iter().any(DecodedBlock::has_acq_rel))
    {
        entry_stack_derived.resize(blocks.len(), u16::MAX);
        compute_entry_stack_derived(
            mode,
            blocks,
            cfg.flows(),
            primary_index,
            &mut entry_stack_derived,
            pool,
        );
    }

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

    struct PendingColdWindow {
        cold_id: aarch64_ir::BlockId,
        inst: iced_x86::Instruction,
        class: InstClass,
        has_static_trap: bool,
        memory_order: MemoryOrder,
        edge_flags: Option<FlagState>,
        saved_ymm: u16,
        saved_stack: u16,
    }
    let mut pending_cold_windows = alloc::vec::Vec::new();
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
        if let Some(&mask) = entry_stack_derived.get(block_index) {
            state.seed_stack_derived(mask);
        }
        let mut guard_blocks = alloc::vec::Vec::new();
        if let Some(expect_extended) = options.x87_precision_guard {
            for instruction in &instructions[..body_len] {
                let class = instruction_class(instruction.code());
                if matches!(
                    class,
                    InstClass::LoadX87Control | InstClass::LoadX87Environment
                ) || (class == InstClass::InitializeX87 && !expect_extended)
                {
                    guard_blocks.push(builder.create_block()?);
                }
            }
        }
        let mut guard_cursor = 0_usize;
        let x87_windows = if options.x87_fast_stack || options.x87_fast_stack_ext80 {
            let mode = if options.x87_fast_stack_ext80 {
                x87_window::X87WindowMode::Extended
            } else {
                x87_window::X87WindowMode::Double
            };
            x87_window::scan_windows(&instructions[..body_len], mode)
        } else {
            alloc::vec::Vec::new()
        };
        let mut x87_window_blocks = alloc::vec::Vec::with_capacity(x87_windows.len());
        for _ in 0..x87_windows.len() {
            x87_window_blocks.push((builder.create_block()?, builder.create_block()?));
        }
        let mut x87_window_cursor = 0_usize;
        let mut callee_cont_blocks = alloc::vec::Vec::new();
        let mut callee_taken_blocks = alloc::vec::Vec::new();
        if let Some(inlined) = input.inlined_call() {
            let callee_instructions = inlined.instructions();
            if callee_instructions.len() > 1 {
                for inst in &callee_instructions[..callee_instructions.len() - 1] {
                    if inst.flow_control() == iced_x86::FlowControl::ConditionalBranch {
                        callee_cont_blocks.push(builder.create_block()?);
                    }
                }
                for _ in 0..callee_cont_blocks.len() {
                    callee_taken_blocks.push(builder.create_block()?);
                }
            }
        }
        let mut block = builder.block(body_blocks[block_index])?;
        let mut expected_ip = instructions[0].ip();
        let mut last_source = None;
        for inst_index in 0..body_len {
            let instruction = &instructions[inst_index];
            let (mut source, class, has_static_trap) = source::add(
                &mut block,
                instruction,
                inst_index,
                instructions.len(),
                &mut expected_ip,
            )?;
            if inst_index == 0 && input.is_entrypoint() {
                block.set_entry_source(source)?;
            }
            let mut needs_interrupt_poll = inst_index == 0 && interrupt_blocks[block_index];
            if let Some(&window) = x87_windows.get(x87_window_cursor)
                && inst_index == window.start
            {
                if needs_interrupt_poll {
                    state.begin_instruction(source);
                    state.set_statepoint(&mut block, source)?;
                    block.interrupt_poll(source)?;
                    block.clear_statepoint();
                    needs_interrupt_poll = false;
                }
                let failed = block.x87_window_guard(source, window.guard_op())?;
                state.flags_mut().finish(&mut block, source)?;
                state.flush(&mut block)?;
                let edge_flags = state.edge_flags(&block);
                let saved_ymm = state.ymm_high_zero_mask();
                let saved_stack = state.stack_derived_mask();
                let (hot_id, cold_id) = x87_window_blocks[x87_window_cursor];
                let hot_edge = block.edge(hot_id)?;
                let cold_edge = block.edge(cold_id)?;
                block.branch_targets(
                    Some(source),
                    aarch64_ir::BranchCondition::Value(failed),
                    aarch64_ir::BranchTarget::Block(cold_edge),
                    aarch64_ir::BranchTarget::Block(hot_edge),
                )?;
                pending_cold_windows.push(PendingColdWindow {
                    cold_id,
                    inst: *instruction,
                    class,
                    has_static_trap,
                    memory_order: input.memory_order(inst_index, options.memory_order),
                    edge_flags,
                    saved_ymm,
                    saved_stack,
                });
                block = builder.block(hot_id)?;
                state.reset(edge_flags.unwrap_or_else(FlagState::new));
                state.seed_ymm_high_zeros(saved_ymm);
                state.seed_stack_derived(saved_stack);
                state
                    .x87_stack_mut()
                    .enter(window.mode, window.push_mask, window.read_mask);
                source = block.add_source(aarch64_ir::GuestSource::new(instruction.ip()))?;
            }
            if state.x87_stack().is_active() {
                let next_is_fstp_m32 = x87_windows
                    .get(x87_window_cursor)
                    .is_some_and(|window| inst_index + 1 < window.end)
                    && instructions.get(inst_index + 1).is_some_and(|next| {
                        matches!(
                            instruction_class(next.code()),
                            InstClass::X87Store(crate::X87StoreSem::StorePop)
                        ) && next.op_count() == 1
                            && next.op_kind(0) == iced_x86::OpKind::Memory
                            && next.memory_size().size() == 4
                    });
                state.x87_stack_mut().set_next_is_fstp_m32(next_is_fstp_m32);
            }
            last_source = Some(source);
            prepare_instruction(
                &mut block,
                &mut state,
                source,
                needs_interrupt_poll,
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
            state.advance_sib_epoch();
            block.clear_statepoint();
            if let Some(&window) = x87_windows.get(x87_window_cursor)
                && inst_index + 1 == window.end
            {
                state.commit_x87(&mut block, source)?;
                x87_window_cursor += 1;
            }
            if let Some(expect_extended) = options.x87_precision_guard
                && (matches!(
                    class,
                    InstClass::LoadX87Control | InstClass::LoadX87Environment
                ) || (class == InstClass::InitializeX87 && !expect_extended))
            {
                let (condition, exit_on_taken) = if class == InstClass::InitializeX87 {
                    (aarch64_ir::BranchCondition::Constant(true), true)
                } else {
                    let control = state.x87_control(&mut block)?;
                    let control = block.zero_extend(source, control, Type::I32)?;
                    let mask = block.immediate(source, Type::I32, 0x0f00)?;
                    let fields = block.and(source, control, mask, Type::I32)?;
                    let double_rne = block.immediate(source, Type::I32, 0x0200)?;
                    let diff = block.xor(source, fields, double_rne, Type::I32)?;
                    (aarch64_ir::BranchCondition::Value(diff), !expect_extended)
                };
                state.flags_mut().finish(&mut block, source)?;
                state.flush(&mut block)?;
                let edge_flags = state.edge_flags(&block);
                let saved_ymm = state.ymm_high_zero_mask();
                let saved_stack = state.stack_derived_mask();
                let cont_id = guard_blocks[guard_cursor];
                guard_cursor += 1;
                let cont_edge = block.edge(cont_id)?;
                let exit_target = aarch64_ir::BranchTarget::Exit {
                    reason: aarch64_ir::ExitReason::StateChange,
                    target: ExitTarget::Guest(instruction.next_ip()),
                };
                let cont_target = aarch64_ir::BranchTarget::Block(cont_edge);
                let (taken, skipped) = if exit_on_taken {
                    (exit_target, cont_target)
                } else {
                    (cont_target, exit_target)
                };
                block.branch_targets(Some(source), condition, taken, skipped)?;
                block = builder.block(cont_id)?;
                state.reset(edge_flags.unwrap_or_else(FlagState::new));
                state.seed_ymm_high_zeros(saved_ymm);
                state.seed_stack_derived(saved_stack);
            }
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
            let mut taken_exits = alloc::vec::Vec::new();
            lift_inlined_call(
                block,
                &mut state,
                last,
                source,
                mode,
                options,
                last_options,
                inlined,
                &callee_cont_blocks,
                &callee_taken_blocks,
                &mut taken_exits,
                block_index,
                flow,
                blocks,
                &body_blocks,
                &predecessor_counts,
                entry_flags,
                &mut entry_ymm_zero,
            )?;
            let ret_ty = match mode {
                GuestMode::X86_64 => Type::I64,
                GuestMode::X86 => Type::I32,
            };
            for (taken_id, br_target) in taken_exits {
                let mut taken_block = builder.block(taken_id)?;
                let ret_val = taken_block.immediate(source, ret_ty, last.next_ip())?;
                taken_block.call(Some(source), ExitTarget::Guest(br_target), ret_val)?;
            }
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
                block.clear_statepoint();
                let taken = branch_target(&mut block, taken, transfer_value)?;
                let skipped = branch_target(&mut block, skipped, transfer_value)?;
                block.branch_targets(Some(source), condition, taken, skipped)?;
            }
        }
    }
    for cold in pending_cold_windows {
        let mut cold_block = builder.block(cold.cold_id)?;
        state.reset(cold.edge_flags.unwrap_or_else(FlagState::new));
        state.seed_ymm_high_zeros(cold.saved_ymm);
        state.seed_stack_derived(cold.saved_stack);
        let cold_source = cold_block.add_source(aarch64_ir::GuestSource::new(cold.inst.ip()))?;
        prepare_instruction(
            &mut cold_block,
            &mut state,
            cold_source,
            false,
            statepoint_mode_with_class(
                &cold.inst,
                cold.class,
                cold.has_static_trap,
                options.precise_faults,
                options.deliver_pending_x87_exceptions,
            ),
        )?;
        let cold_options = options.with_memory_order(cold.memory_order);
        let mut ctx = LiftCtx::new(
            &mut cold_block,
            &mut state,
            &cold.inst,
            cold_source,
            mode,
            cold_options,
        );
        instruction::lift(&mut ctx, cold.class)?;
        state.flags_mut().finish(&mut cold_block, cold_source)?;
        state.flush(&mut cold_block)?;
        cold_block.clear_statepoint();
        cold_block.exit(
            Some(cold_source),
            aarch64_ir::ExitReason::Direct,
            ExitTarget::Guest(cold.inst.next_ip()),
        )?;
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

fn compute_entry_stack_derived(
    mode: GuestMode,
    blocks: &[DecodedBlock<'_>],
    flows: &[Flow],
    primary_index: usize,
    entry_stack_derived: &mut [u16],
    pool: &BufferPool,
) {
    const RSP_ONLY: u16 = 1_u16 << 4;
    let mut pending = pool.take_flags();
    pending.reserve(blocks.len());
    for (index, block) in blocks.iter().enumerate() {
        let entry = index == primary_index || block.is_entrypoint();
        if entry {
            entry_stack_derived[index] = RSP_ONLY;
        }
        pending.push(entry);
    }

    for _ in 0..16 {
        let mut repeat = false;
        for (block_index, &block) in blocks.iter().enumerate() {
            if !core::mem::take(&mut pending[block_index]) {
                continue;
            }
            let input_mask = entry_stack_derived[block_index];
            let mut output = None;
            let mut propagate = |target: Target| {
                let Target::Block(target) = target else {
                    return;
                };
                // Intersection cannot remove RSP or add another register.
                if entry_stack_derived[target] == RSP_ONLY {
                    return;
                }
                let out_mask = *output.get_or_insert_with(|| {
                    let mask =
                        transfer_instructions_stack_derived(mode, block.instructions(), input_mask);
                    block.inlined_call().map_or(mask, |call| {
                        transfer_instructions_stack_derived(mode, call.instructions(), mask)
                    })
                });
                let updated = (entry_stack_derived[target] & out_mask) | RSP_ONLY;
                if updated != entry_stack_derived[target] {
                    entry_stack_derived[target] = updated;
                    pending[target] = true;
                    // Forward edges will be visited later in this pass.
                    repeat |= target <= block_index;
                }
            };
            match flows[block_index] {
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
        if !repeat {
            break;
        }
    }
    pool.give_flags(pending);

    for slot in entry_stack_derived.iter_mut() {
        if *slot == u16::MAX {
            *slot = RSP_ONLY;
        }
    }
}

fn transfer_instructions_stack_derived(
    mode: GuestMode,
    instructions: &[iced_x86::Instruction],
    mut mask: u16,
) -> u16 {
    const RSP_ONLY: u16 = 1_u16 << 4;
    let ptr_ty = match mode {
        GuestMode::X86 => Type::I32,
        GuestMode::X86_64 => Type::I64,
    };
    for inst in instructions {
        let class = instruction_class(inst.code());
        match class {
            InstClass::Nop
            | InstClass::Wait
            | InstClass::ProcessorYield
            | InstClass::Fence(_)
            | InstClass::CacheLine(_)
            | InstClass::Prefetch(_)
            | InstClass::DirectJump
            | InstClass::ConditionalJump
            | InstClass::Push
            | InstClass::PushFlags
            | InstClass::PushSegment(_)
            | InstClass::StoreMxcsr
            | InstClass::LoadMxcsr
            | InstClass::StoreX87Control
            | InstClass::LoadX87Control
            | InstClass::StoreX87Environment
            | InstClass::LoadX87Environment
            | InstClass::X87Load(_)
            | InstClass::X87LoadInteger
            | InstClass::X87Binary(_)
            | InstClass::X87IntegerBinary(_)
            | InstClass::X87Compare(_)
            | InstClass::X87StatusCompare(_)
            | InstClass::X87IntegerStatusCompare(_)
            | InstClass::X87Store(_)
            | InstClass::X87StoreInteger(_)
            | InstClass::X87Unary(_)
            | InstClass::X87Test
            | InstClass::ClearX87Exceptions
            | InstClass::InitializeX87
            | InstClass::X87ConditionalMove(_)
            | InstClass::X87Stack(_)
            | InstClass::X87Complex(_)
            | InstClass::ClearCarry
            | InstClass::SetCarry
            | InstClass::ComplementCarry
            | InstClass::ClearDirection
            | InstClass::SetDirection
            | InstClass::Sahf
            | InstClass::StoreNonTemporal
            | InstClass::VectorLoadNonTemporal
            | InstClass::VectorStoreNonTemporal
            | InstClass::VectorZeroAll
            | InstClass::VectorZeroUpper
            | InstClass::ClearMmxState
            | InstClass::Umonitor
            | InstClass::Umwait
            | InstClass::Tpause => {}
            InstClass::Mov => {
                if inst.op_count() >= 2
                    && inst.op_kind(0) == OpKind::Register
                    && let Some(dst) = GprView::from_register(mode, inst.op_register(0))
                {
                    let keep = inst.op_kind(1) == OpKind::Register
                        && dst.ty() == ptr_ty
                        && GprView::from_register(mode, inst.op_register(1))
                            .is_some_and(|src| mask & (1_u16 << src.index()) != 0);
                    if keep {
                        mask |= 1_u16 << dst.index();
                    } else if dst.index() != 4 {
                        mask &= !(1_u16 << dst.index());
                    }
                }
            }
            InstClass::Lea => {
                if inst.op_count() >= 2
                    && inst.op_kind(0) == OpKind::Register
                    && let Some(dst) = GprView::from_register(mode, inst.op_register(0))
                {
                    let keep = dst.ty() == ptr_ty
                        && inst.memory_index() == Register::None
                        && GprView::from_register(mode, inst.memory_base())
                            .is_some_and(|base| mask & (1_u16 << base.index()) != 0);
                    if keep {
                        mask |= 1_u16 << dst.index();
                    } else if dst.index() != 4 {
                        mask &= !(1_u16 << dst.index());
                    }
                }
            }
            InstClass::Binary(op) => {
                if !matches!(op, BinarySem::Cmp | BinarySem::Test)
                    && inst.op_count() >= 2
                    && inst.op_kind(0) == OpKind::Register
                    && let Some(dst) = GprView::from_register(mode, inst.op_register(0))
                {
                    let was_stack = dst.ty() == ptr_ty && mask & (1_u16 << dst.index()) != 0;
                    let imm = match inst.op_kind(1) {
                        OpKind::Immediate8 => Some(i64::from(inst.immediate8())),
                        OpKind::Immediate8to16 => Some(i64::from(inst.immediate8to16())),
                        OpKind::Immediate8to32 => Some(i64::from(inst.immediate8to32())),
                        OpKind::Immediate8to64 => Some(inst.immediate8to64()),
                        OpKind::Immediate16 => Some(i64::from(inst.immediate16())),
                        OpKind::Immediate32 => Some(i64::from(inst.immediate32())),
                        OpKind::Immediate32to64 => Some(inst.immediate32to64()),
                        OpKind::Immediate64 => Some(inst.immediate64() as i64),
                        _ => None,
                    };
                    let keep = was_stack
                        && match (op, imm) {
                            (BinarySem::Add | BinarySem::Sub, Some(_)) => true,
                            (BinarySem::And, Some(m)) => (-4096..0).contains(&m),
                            _ => false,
                        };
                    if !keep && dst.index() != 4 {
                        mask &= !(1_u16 << dst.index());
                    }
                }
            }
            InstClass::Adx(_)
            | InstClass::Unary(_)
            | InstClass::SignExtend
            | InstClass::ZeroExtend
            | InstClass::Shift(_)
            | InstClass::FunnelShift(_)
            | InstClass::VariableShift(_)
            | InstClass::Rotate(_)
            | InstClass::LowestBit(_)
            | InstClass::SetCondition
            | InstClass::ConditionalMove
            | InstClass::Imul
            | InstClass::Pop
            | InstClass::Bswap
            | InstClass::Movbe
            | InstClass::BitTest(_)
            | InstClass::Rorx
            | InstClass::Andn
            | InstClass::Bzhi
            | InstClass::Bextr
            | InstClass::ParallelBitDeposit
            | InstClass::ParallelBitExtract
            | InstClass::BitScan(_)
            | InstClass::ZeroCount(_)
            | InstClass::PopulationCount
            | InstClass::Crc32
            | InstClass::Random(_)
            | InstClass::ReadSegmentSelector
            | InstClass::LoadSegmentLimit
            | InstClass::ReadSegmentBase(_)
            | InstClass::X87StoreStatus
            | InstClass::VectorHalfMove(_)
            | InstClass::VectorDuplicate(_)
            | InstClass::VectorByteMask
            | InstClass::VectorSignMask(_)
            | InstClass::VectorByteShuffle
            | InstClass::VectorExtract128
            | InstClass::VectorInsert128
            | InstClass::VectorBitExtract
            | InstClass::VectorBitInsert
            | InstClass::InsertPs
            | InstClass::VectorPermute128
            | InstClass::VectorPermuteDwords
            | InstClass::VectorPermuteQwords
            | InstClass::VectorShuffle2(_)
            | InstClass::VectorBroadcast128
            | InstClass::VectorShuffle(_)
            | InstClass::VectorBlend(_)
            | InstClass::VectorVariableBlend(_)
            | InstClass::VectorMove256
            | InstClass::VectorMaskedMove(_)
            | InstClass::VectorGather(_)
            | InstClass::VectorLogic(_)
            | InstClass::VectorTest(_)
            | InstClass::VectorSumAbsoluteDifferences
            | InstClass::VectorMinPosition
            | InstClass::VectorWindowedSad
            | InstClass::VectorBinary(_)
            | InstClass::VectorFpBinary(_)
            | InstClass::VectorFpAddSub(_)
            | InstClass::VectorFpHorizontal(_)
            | InstClass::VectorFpDot(_)
            | InstClass::VectorFpFma132(_)
            | InstClass::VectorFpFma213(_)
            | InstClass::VectorFpFma231(_)
            | InstClass::ScalarFpFma132(_)
            | InstClass::ScalarFpFma213(_)
            | InstClass::ScalarFpFma231(_)
            | InstClass::VectorFpSqrt(_)
            | InstClass::ScalarFpSqrt(_)
            | InstClass::VectorFpEstimate(_)
            | InstClass::ScalarFpEstimate(_)
            | InstClass::VectorFpRound(_)
            | InstClass::ScalarFpRound(_)
            | InstClass::VectorFpToSigned(_)
            | InstClass::VectorFpToSignedPair(_)
            | InstClass::VectorSignedToFp(_)
            | InstClass::VectorSignedToFpPair(_)
            | InstClass::VectorFpConvert(_)
            | InstClass::VectorFp16ToFp32
            | InstClass::VectorFp32ToFp16
            | InstClass::ScalarFpConvert(_)
            | InstClass::ScalarSignedToFp(_)
            | InstClass::ScalarFpToSigned(_)
            | InstClass::ScalarFpCompare(_)
            | InstClass::ScalarFpMaskCompare(_)
            | InstClass::VectorFpMaskCompare(_)
            | InstClass::ScalarFpMove(_)
            | InstClass::VectorUnary(_)
            | InstClass::VectorNarrow(_)
            | InstClass::VectorExtend(_)
            | InstClass::VectorHorizontal(_)
            | InstClass::VectorMultiply(_)
            | InstClass::VectorSign(_)
            | InstClass::VectorPermute(_)
            | InstClass::VectorBroadcast(_)
            | InstClass::VectorPermuteElements(_)
            | InstClass::VectorScalarMove(_)
            | InstClass::VectorInsertElement(_)
            | InstClass::VectorExtractElement(_)
            | InstClass::VectorShift(_)
            | InstClass::VectorVariableShift(_)
            | InstClass::PolynomialMultiply
            | InstClass::AesRound(_)
            | InstClass::AesInverseMixColumns
            | InstClass::AesKeyGenAssist
            | InstClass::Sha1Next
            | InstClass::Sha1Message1
            | InstClass::Sha1Message2
            | InstClass::Sha1Rounds4
            | InstClass::Sha256Message1
            | InstClass::Sha256Message2
            | InstClass::Sha256Rounds2 => {
                if inst.op_count() > 0
                    && inst.op_kind(0) == OpKind::Register
                    && let Some(dst) = GprView::from_register(mode, inst.op_register(0))
                    && dst.index() != 4
                {
                    mask &= !(1_u16 << dst.index());
                }
            }
            InstClass::Exchange | InstClass::ExchangeAdd => {
                for op_idx in 0..inst.op_count().min(2) {
                    if inst.op_kind(op_idx) == OpKind::Register
                        && let Some(dst) = GprView::from_register(mode, inst.op_register(op_idx))
                        && dst.index() != 4
                    {
                        mask &= !(1_u16 << dst.index());
                    }
                }
            }
            InstClass::CompareExchange => {
                mask &= !1_u16;
                if inst.op_count() > 0 && inst.op_kind(0) == OpKind::Register
                    && let Some(dst) = GprView::from_register(mode, inst.op_register(0))
                    && dst.index() != 4
                {
                    mask &= !(1_u16 << dst.index());
                }
            }
            InstClass::CompareExchangePair => {
                mask &= !(1_u16 | (1_u16 << 2));
            }
            InstClass::Cbw | InstClass::Cwde | InstClass::Cdqe | InstClass::Lahf => {
                mask &= !1_u16;
            }
            InstClass::Cwd | InstClass::Cdq | InstClass::Cqo => {
                mask &= !(1_u16 << 2);
            }
            InstClass::Leave => {
                mask &= !(1_u16 << 5);
            }
            InstClass::Return => {}
            _ => {
                mask = RSP_ONLY;
            }
        }
    }
    mask | RSP_ONLY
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
    callee_cont_blocks: &[aarch64_ir::BlockId],
    callee_taken_blocks: &[aarch64_ir::BlockId],
    taken_exits: &mut alloc::vec::Vec<(aarch64_ir::BlockId, u64)>,
    block_index: usize,
    flow: Flow,
    blocks: &[DecodedBlock<'a>],
    body_blocks: &[aarch64_ir::BlockId],
    predecessor_counts: &[u16],
    entry_flags: &mut [Option<FlagState>],
    entry_ymm_zero: &mut [u16],
) -> Result<(), LiftError> {
    let rsp_reg = match mode {
        GuestMode::X86_64 => Register::RSP,
        GuestMode::X86 => Register::ESP,
    };
    let rsp_view = GprView::from_register(mode, rsp_reg)
        .unwrap_or_else(|| unreachable!("stack pointer view exists"));
    let caller_rsp = if options.relax_stack_memory {
        Some(state.read_gpr(&mut block, source, rsp_view)?)
    } else {
        None
    };
    let return_address = {
        let mut ctx = LiftCtx::new(&mut block, state, last, source, mode, last_options);
        let (_, return_address) = ctx.prepare_call()?;
        return_address
    };
    state.flush_rsp(&mut block)?;
    let pushed_rsp = state.current_gpr(4);
    let mut seg_ir_start = block.current_instruction_count();
    let mut callee_is_read_only = true;
    let mut callee_rsp_unmodified = pushed_rsp.is_some();
    let mut branched = false;
    let mut cont_cursor = 0_usize;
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
        let (c_source, c_class, c_has_trap) = source::add_inlined(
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
        if callee_inst.flow_control() == iced_x86::FlowControl::ConditionalBranch {
            callee_is_read_only &= block.instructions_are_read_only(seg_ir_start);
            if !branched {
                callee_rsp_unmodified &= state.current_gpr(4) == pushed_rsp;
            } else {
                callee_rsp_unmodified &= !state.is_rsp_dirty();
            }
            state.flags_mut().finish(&mut block, c_source)?;
            let (condition, _) = {
                let mut ctx =
                    LiftCtx::new(&mut block, state, callee_inst, c_source, mode, c_options);
                ctx.branch_condition()?
            };
            state.flush(&mut block)?;
            let edge_flags = state.edge_flags(&block);
            let saved_ymm = state.ymm_high_zero_mask();
            let saved_stack = state.stack_derived_mask();
            let cont_id = *callee_cont_blocks
                .get(cont_cursor)
                .ok_or(LiftError::MissingTransferValue)?;
            let taken_id = *callee_taken_blocks
                .get(cont_cursor)
                .ok_or(LiftError::MissingTransferValue)?;
            cont_cursor += 1;
            let taken_edge = block.edge(taken_id)?;
            taken_exits.push((taken_id, callee_inst.near_branch_target()));
            block.clear_statepoint();
            block = block.branch_and_continue(
                Some(c_source),
                condition,
                aarch64_ir::BranchTarget::Block(taken_edge),
                cont_id,
            )?;
            state.reset(edge_flags.unwrap_or_else(FlagState::new));
            state.seed_ymm_high_zeros(saved_ymm);
            state.seed_stack_derived(saved_stack);
            seg_ir_start = block.current_instruction_count();
            branched = true;
            continue;
        }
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
    let has_pending_x87 =
        options.deliver_pending_x87_exceptions && crate::support::delivers_pending_x87(callee_last);
    if has_pending_x87 {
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
    callee_is_read_only &= block.instructions_are_read_only(seg_ir_start);
    if !branched {
        callee_rsp_unmodified &= state.current_gpr(4) == pushed_rsp;
    } else {
        callee_rsp_unmodified &= !state.is_rsp_dirty();
    }
    if options.relax_stack_memory
        && !has_pending_x87
        && callee_rsp_unmodified
        && callee_is_read_only
    {
        let restored_rsp = if !branched {
            caller_rsp.unwrap_or_else(|| unreachable!("caller_rsp present under relax_stack_memory"))
        } else {
            let cur_rsp = state.read_gpr(&mut block, ret_source, rsp_view)?;
            let (rsp_ty, step_bytes) = match mode {
                GuestMode::X86_64 => (Type::I64, 8_u64),
                GuestMode::X86 => (Type::I32, 4_u64),
            };
            let step = block.immediate(ret_source, rsp_ty, step_bytes)?;
            block.add(ret_source, cur_rsp, step, rsp_ty)?
        };
        state.write_gpr(&mut block, ret_source, rsp_view, restored_rsp)?;
        state.flags_mut().finish(&mut block, ret_source)?;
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
        block.clear_statepoint();
        let Terminator::Branch { skipped, .. } = resolve_flow(body_blocks, flow) else {
            return Err(LiftError::MissingTransferValue);
        };
        match skipped {
            Destination::Block(target) => {
                let edge = block.edge(target)?;
                block.jump(Some(ret_source), edge)?;
            }
            Destination::Exit { reason, value } => {
                let target = exit_target(value, None)?;
                block.exit(Some(ret_source), reason, target)?;
            }
        }
        return Ok(());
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
    let expected_return = if !branched {
        if block.value_type(return_address) != Some(return_ty) {
            return Err(LiftError::MissingTransferValue);
        }
        return_address
    } else {
        block.immediate(ret_source, return_ty, last.next_ip())?
    };
    let diff = block.xor(ret_source, popped, expected_return, return_ty)?;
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

    use super::{
        BlockEntry, DecodedBlock, InlinedCall, LiftError, LiftOptions, SoftwareInterruptAbi, lift,
    };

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
            x87_precision_guard: None,
            x87_fast_stack: false,
            x87_fast_stack_ext80: false,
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
    fn stack_analysis_includes_inlined_memory_orders() {
        let instructions =
            [Decoder::with_ip(64, &[0x8b, 0x03], 0x1000, DecoderOptions::AMD).decode()];
        let block = DecodedBlock::new(&instructions, BlockEntry::Primary);
        assert!(!block.has_acq_rel());
        let ordered = [MemoryOrder::AcqRel];
        let call = InlinedCall::new(&instructions, &ordered);
        assert!(block.with_inlined_call(Some(&call)).has_acq_rel());
        assert!(
            DecodedBlock::with_memory_orders(&instructions, &ordered, BlockEntry::Internal)
                .has_acq_rel()
        );
    }

    #[test]
    fn stack_bases_are_rechecked_after_a_loop_changes_the_input() {
        let mut bytes = [
            0x48, 0x89, 0xe5, // mov rbp,rsp
            0x48, 0x89, 0xe9, // mov rcx,rbp
            0x48, 0x89, 0xf5, // mov rbp,rsi
            0x75, 0xf8, // jne 0x1003 or a two-byte nop
            0x8b, 0x41, 0x08, // mov eax,[rcx+8]
        ];
        let mut options = options();
        options.memory_order = MemoryOrder::AcqRel;
        options.relax_stack_memory = true;
        for (tail, order) in [
            ([0x66, 0x90], MemoryOrder::Relaxed),
            ([0x75, 0xf8], MemoryOrder::AcqRel),
        ] {
            bytes[9..11].copy_from_slice(&tail);
            let instructions: Vec<_> = Decoder::with_ip(64, &bytes, 0x1000, DecoderOptions::AMD)
                .into_iter()
                .collect();
            let blocks = [
                DecodedBlock::new(&instructions[..1], BlockEntry::Primary),
                DecodedBlock::new(&instructions[1..4], BlockEntry::Internal),
                DecodedBlock::new(&instructions[4..], BlockEntry::Internal),
            ];
            let ir = lift(GuestMode::X86_64, options, &blocks).expect("lift");
            assert_eq!(
                memory_order(&ir, Opcode::LoadMem),
                order,
                "{}",
                ir.display()
            );
        }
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
