use alloc::vec::Vec;
use core::ops::Range;

use iced_x86::{
    Code, Decoder, DecoderOptions, EncodingKind, FlowControl, Instruction, Mnemonic, OpKind,
    Register,
};
use runtime::code::{CodeRange, CodeVersion};
use runtime::compile::{CodeSource, CodeValidation, CompileRequest, MemoryOrderOverride};
use runtime::frontend::GuestMode;
use runtime::memory::GuestRange;
use x86_lifter::{BlockEntry, DecodedBlock as LiftBlock, InlinedCall, SoftwareInterruptAbi};

use crate::config::HostFeatures;
use crate::shared::error::BackendError;

use super::address_set::AddressSet;
use super::block::{BlockDecoder, BlockStep, DecodeStop, DecodedBlock, PartialBlock};

const MAX_FORWARD_BRANCH_DISTANCE: u64 = 16 * 1024;
const MAX_BACKEDGE_DISTANCE: u64 = 512;
const MAX_SPARSE_DIRECT_BRANCHES: usize = 8;
const MAX_SPARSE_DIRECT_SOURCE_INSTRUCTIONS: usize = 4;
const MAX_LEAF_INLINE_INSTRUCTIONS: usize = 28;
const MAX_LEAF_INLINE_DISTANCE: u64 = 256 * 1024;
const MAX_INLINED_UNIT_SPAN: u64 = 512 * 1024;
const MAX_LEAF_INLINES_PER_UNIT: usize = 16;

struct InlinedCallee {
    instructions: Range<usize>,
    start: u64,
    end: u64,
}

impl InlinedCallee {
    fn instructions<'a>(&self, arena: &'a [Instruction]) -> &'a [Instruction] {
        &arena[self.instructions.clone()]
    }

    fn memory_orders<'a>(
        &self,
        arena: &'a [aarch64_ir::MemoryOrder],
    ) -> &'a [aarch64_ir::MemoryOrder] {
        &arena[self.instructions.clone()]
    }

    fn instruction<'a>(&self, arena: &'a [Instruction], guest_rip: u64) -> Option<&'a Instruction> {
        let slice = self.instructions(arena);
        slice
            .binary_search_by_key(&guest_rip, Instruction::ip)
            .ok()
            .map(|index| &slice[index])
    }
}

pub(in crate::compile) struct DecodedSuperBlock {
    blocks: Vec<DecodedBlock>,
    inlined_callees: Vec<InlinedCallee>,
    instructions: Vec<Instruction>,
    code: Vec<u8>,
    entrypoints: AddressSet,
    primary: u64,
    guest_start: u64,
    guest_end: u64,
    instruction_count: usize,
    covered_ranges: Vec<GuestRange>,
    cut_at_budget: bool,
    guest_mode: GuestMode,
    pub(in crate::compile) software_interrupt_abi: SoftwareInterruptAbi,
}

pub(in crate::compile) enum LiftBlocks<'a> {
    One(LiftBlock<'a>),
    Many(Vec<LiftBlock<'a>>),
}

impl<'a> LiftBlocks<'a> {
    #[inline]
    pub(in crate::compile) fn as_slice(&self) -> &[LiftBlock<'a>] {
        match self {
            Self::One(block) => core::slice::from_ref(block),
            Self::Many(vec) => vec.as_slice(),
        }
    }
}

impl DecodedSuperBlock {
    pub(in crate::compile) fn lift_inlined_calls<'a>(
        &'a self,
        memory_orders: &'a [aarch64_ir::MemoryOrder],
    ) -> Vec<InlinedCall<'a>> {
        if self.inlined_callees.is_empty() {
            return Vec::new();
        }
        self.inlined_callees
            .iter()
            .map(|callee| {
                InlinedCall::new(
                    callee.instructions(&self.instructions),
                    callee.memory_orders(memory_orders),
                )
            })
            .collect()
    }

    pub(in crate::compile) fn lift_blocks<'a>(
        &'a self,
        memory_orders: &'a [aarch64_ir::MemoryOrder],
        inlined_calls: &'a [InlinedCall<'a>],
    ) -> LiftBlocks<'a> {
        let has_inlined = !inlined_calls.is_empty();
        let build = |block: &DecodedBlock| {
            let entry = if block.start() == self.primary {
                BlockEntry::Primary
            } else if self.entrypoints.contains(block.start()) {
                BlockEntry::Alternate
            } else {
                BlockEntry::Internal
            };
            let lifted = LiftBlock::with_memory_orders(
                block.instructions(&self.instructions),
                block.memory_orders(memory_orders),
                entry,
            )
            .with_external_fallthrough(block.external_fallthrough());
            if has_inlined {
                lifted.with_inlined_call(block.inlined_call().map(|index| &inlined_calls[index]))
            } else {
                lifted
            }
        };
        if self.blocks.len() == 1 {
            LiftBlocks::One(build(&self.blocks[0]))
        } else {
            LiftBlocks::Many(self.blocks.iter().map(build).collect())
        }
    }

    pub(in crate::compile) fn fill_memory_orders(
        &self,
        source: &dyn CodeSource,
        inherited: aarch64_ir::MemoryOrder,
        vector: aarch64_ir::MemoryOrder,
        ordered: aarch64_ir::MemoryOrder,
        orders: &mut Vec<aarch64_ir::MemoryOrder>,
        ips: &mut Vec<u64>,
        overrides: &mut Vec<MemoryOrderOverride>,
    ) {
        orders.clear();
        let has_overrides = source.has_memory_order_overrides();
        let check_read_only = source.has_read_only_data()
            && (inherited == aarch64_ir::MemoryOrder::AcqRel
                || vector == aarch64_ir::MemoryOrder::AcqRel);
        if !has_overrides && !check_read_only && inherited == vector {
            orders.resize(self.instructions.len(), inherited);
            return;
        }
        if !has_overrides {
            orders.extend(self.instructions.iter().map(|instruction| {
                if has_vector_operands(instruction) {
                    vector
                } else {
                    inherited
                }
            }));
            if check_read_only {
                relax_read_only_loads(source, self, None, orders);
            }
            return;
        }
        ips.clear();
        ips.extend(self.instructions.iter().map(Instruction::ip));
        overrides.clear();
        overrides.resize(ips.len(), MemoryOrderOverride::Inherit);
        source.fill_memory_order_overrides(ips, overrides);
        orders.extend(self.instructions.iter().zip(overrides.iter()).map(
            |(instruction, &override_order)| {
                let base = if inherited == vector || !has_vector_operands(instruction) {
                    inherited
                } else {
                    vector
                };
                resolve_memory_order(override_order, base, ordered)
            },
        ));
        if check_read_only {
            relax_read_only_loads(source, self, Some(overrides.as_slice()), orders);
        }
    }

    pub(in crate::compile) fn guest_start(&self) -> u64 {
        self.guest_start
    }

    pub(in crate::compile) fn guest_end(&self) -> u64 {
        self.guest_end
    }

    pub(in crate::compile) fn instruction_count(&self) -> usize {
        self.instruction_count
    }

    pub(in crate::compile) fn entrypoint_count(&self) -> usize {
        self.entrypoints.len()
    }

    pub(in crate::compile) fn covered_ranges(&self) -> &[GuestRange] {
        &self.covered_ranges
    }

    pub(in crate::compile) fn code_version(&self) -> Option<CodeVersion> {
        if !self.inlined_callees.is_empty() {
            return None;
        }
        let ranges = self
            .blocks
            .iter()
            .map(|block| {
                block
                    .code(&self.code)
                    .map(|bytes| CodeRange::new(block.start(), bytes.to_vec().into_boxed_slice()))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(CodeVersion::new(ranges.into_boxed_slice()))
    }

    pub(in crate::compile) fn recorded_block_bytes(&self) -> Option<&[u8]> {
        self.blocks.first()?.code(&self.code)
    }

    pub(in crate::compile) fn short_return_range(&self) -> Option<GuestRange> {
        let block = self.blocks.first()?;
        if self.blocks.len() != 1
            || !self.inlined_callees.is_empty()
            || block.start() != self.primary
        {
            return None;
        }
        let instructions = block.instructions(&self.instructions);
        if instructions
            .iter()
            .any(Instruction::is_ip_rel_memory_operand)
        {
            return None;
        }
        let last = instructions.last()?;
        if last.flow_control() != FlowControl::Return {
            return None;
        }
        Some(GuestRange {
            start: block.start(),
            end: block.end(),
        })
    }

    pub(in crate::compile) fn cut_at_budget(&self) -> bool {
        self.cut_at_budget
    }

    pub(in crate::compile) const fn guest_mode(&self) -> GuestMode {
        self.guest_mode
    }

    pub(in crate::compile) fn into_buffers(self) -> (Vec<Instruction>, Vec<u8>) {
        (self.instructions, self.code)
    }

    pub(in crate::compile) fn instruction(&self, guest_rip: u64) -> Option<&Instruction> {
        if let Some(index) = self
            .blocks
            .partition_point(|block| block.start() <= guest_rip)
            .checked_sub(1)
        {
            let block = &self.blocks[index];
            if guest_rip < block.end()
                && let Some(instruction) = block.instruction(&self.instructions, guest_rip)
            {
                return Some(instruction);
            }
        }
        if self.inlined_callees.is_empty() {
            return None;
        }
        for callee in &self.inlined_callees {
            if guest_rip >= callee.start
                && guest_rip < callee.end
                && let Some(instruction) = callee.instruction(&self.instructions, guest_rip)
            {
                return Some(instruction);
            }
        }
        None
    }

    pub(in crate::compile) fn remove_failed_block(&mut self, guest_rip: u64) -> bool {
        if let Some(callee_index) = self
            .inlined_callees
            .iter()
            .position(|callee| guest_rip >= callee.start && guest_rip < callee.end)
        {
            let mut cleared = false;
            let mut next_ips = Vec::new();
            for block in &mut self.blocks {
                if block.inlined_call() == Some(callee_index) {
                    block.set_inlined_call(None);
                    if let Some(last) = block.instructions(&self.instructions).last() {
                        next_ips.push(last.next_ip());
                    }
                    cleared = true;
                }
            }
            for next_ip in next_ips {
                if self
                    .blocks
                    .iter()
                    .any(|candidate| candidate.start() == next_ip)
                {
                    self.entrypoints.insert(next_ip);
                }
            }
            if cleared {
                self.recompute_metadata();
                return true;
            }
        }
        let Some(index) = self.blocks.iter().position(|block| {
            block.start() != self.primary && guest_rip >= block.start() && guest_rip < block.end()
        }) else {
            return false;
        };
        let block = self.blocks.remove(index);
        self.entrypoints.remove(block.start());
        self.recompute_metadata();
        true
    }

    fn recompute_metadata(&mut self) {
        let mut active = alloc::vec![false; self.inlined_callees.len()];
        let mut count = 0usize;
        for block in &self.blocks {
            count += block.instructions(&self.instructions).len();
            if let Some(callee_index) = block.inlined_call() {
                active[callee_index] = true;
                count += self.inlined_callees[callee_index]
                    .instructions(&self.instructions)
                    .len();
            }
        }
        self.instruction_count = count;
        self.covered_ranges = covered_ranges(&self.blocks, &self.inlined_callees, Some(&active));
        self.guest_start = self
            .covered_ranges
            .first()
            .map_or(self.primary, |range| range.start);
        self.guest_end = self
            .covered_ranges
            .last()
            .map_or(self.primary, |range| range.end);
    }

    pub(in crate::compile) fn next_ip(&self, guest_rip: Option<u64>) -> Option<u64> {
        guest_rip
            .and_then(|guest_rip| self.instruction(guest_rip))
            .map(Instruction::next_ip)
    }

    pub(in crate::compile) fn flow_control(&self, guest_rip: Option<u64>) -> FlowControl {
        guest_rip
            .and_then(|guest_rip| self.instruction(guest_rip))
            .map_or(FlowControl::Next, |inst| {
                self.software_interrupt_abi.flow_control(inst)
            })
    }
}

fn relax_read_only_loads(
    source: &dyn CodeSource,
    decoded: &DecodedSuperBlock,
    overrides: Option<&[MemoryOrderOverride]>,
    orders: &mut [aarch64_ir::MemoryOrder],
) {
    let blocks = &decoded.blocks;
    let instructions = &decoded.instructions;
    let inlined_callees = &decoded.inlined_callees;
    let mode = decoded.guest_mode;
    let abi = decoded.software_interrupt_abi;
    if blocks.len() <= 1 {
        for block in blocks {
            let mut bases = [None; 16];
            let mut u_bounds = [None; 16];
            relax_read_only_range(
                source,
                block.instruction_range(),
                instructions,
                mode,
                overrides,
                orders,
                &mut bases,
                &mut u_bounds,
            );
        }
    } else {
        let mut entry_bases = alloc::vec![[None; 16]; blocks.len()];
        let mut entry_bounds = alloc::vec![[None; 16]; blocks.len()];
        let mut initialized = alloc::vec![false; blocks.len()];
        let mut pred_counts = alloc::vec![0_u16; blocks.len()];
        let is_entry = |block: &DecodedBlock| decoded.entrypoints.contains(block.start());
        let find_block = |rip: u64| blocks.binary_search_by_key(&rip, DecodedBlock::start).ok();
        for block in blocks {
            if block.external_fallthrough() {
                continue;
            }
            let slice = block.instructions(instructions);
            let Some(last) = slice.last() else {
                continue;
            };
            match abi.flow_control(last) {
                FlowControl::Next => {
                    if let Some(t) = find_block(block.end()) {
                        pred_counts[t] = pred_counts[t].saturating_add(1);
                    }
                }
                FlowControl::UnconditionalBranch if is_near_branch(last.op0_kind()) => {
                    if let Some(t) = find_block(last.near_branch_target()) {
                        pred_counts[t] = pred_counts[t].saturating_add(1);
                    }
                }
                FlowControl::ConditionalBranch if is_near_branch(last.op0_kind()) => {
                    if let Some(t) = find_block(last.near_branch_target()) {
                        pred_counts[t] = pred_counts[t].saturating_add(1);
                    }
                    if let Some(t) = find_block(block.end()) {
                        pred_counts[t] = pred_counts[t].saturating_add(1);
                    }
                }
                FlowControl::Call if block.inlined_call().is_some() => {
                    if let Some(t) = find_block(block.end()) {
                        pred_counts[t] = pred_counts[t].saturating_add(1);
                    }
                }
                _ => {}
            }
        }
        let mut changed = true;
        let mut rounds = 0_usize;
        while changed && rounds < 8 {
            changed = false;
            rounds += 1;
            for (bi, block) in blocks.iter().enumerate() {
                if block.external_fallthrough() {
                    continue;
                }
                let (mut cur_bases, mut cur_bounds) = if is_entry(block) || pred_counts[bi] == 0 {
                    ([None; 16], [None; 16])
                } else {
                    (entry_bases[bi], entry_bounds[bi])
                };
                for inst in block.instructions(instructions) {
                    update_static_state(inst, mode, &mut cur_bases, &mut cur_bounds);
                }
                if let Some(ci) = block.inlined_call() {
                    for inst in &instructions[inlined_callees[ci].instructions.clone()] {
                        update_static_state(inst, mode, &mut cur_bases, &mut cur_bounds);
                    }
                }
                let slice = block.instructions(instructions);
                let Some(last) = slice.last() else {
                    continue;
                };
                let mut targets = [None; 2];
                match abi.flow_control(last) {
                    FlowControl::Next => targets[0] = find_block(block.end()),
                    FlowControl::UnconditionalBranch if is_near_branch(last.op0_kind()) => {
                        targets[0] = find_block(last.near_branch_target());
                    }
                    FlowControl::ConditionalBranch if is_near_branch(last.op0_kind()) => {
                        targets[0] = find_block(last.near_branch_target());
                        targets[1] = find_block(block.end());
                    }
                    FlowControl::Call if block.inlined_call().is_some() => {
                        targets[0] = find_block(block.end());
                    }
                    _ => {}
                }
                for target in targets.into_iter().flatten() {
                    if is_entry(&blocks[target]) {
                        continue;
                    }
                    if !initialized[target] {
                        initialized[target] = true;
                        entry_bases[target] = cur_bases;
                        entry_bounds[target] = cur_bounds;
                        changed = true;
                    } else {
                        for r in 0..16 {
                            if entry_bases[target][r] != cur_bases[r]
                                && entry_bases[target][r].is_some()
                            {
                                entry_bases[target][r] = None;
                                changed = true;
                            }
                            if entry_bounds[target][r] != cur_bounds[r]
                                && entry_bounds[target][r].is_some()
                            {
                                entry_bounds[target][r] = None;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        if changed {
            entry_bases.fill([None; 16]);
            entry_bounds.fill([None; 16]);
        }
        for (bi, block) in blocks.iter().enumerate() {
            let (mut bases, mut u_bounds) = if is_entry(block) || !initialized[bi] {
                ([None; 16], [None; 16])
            } else {
                (entry_bases[bi], entry_bounds[bi])
            };
            relax_read_only_range(
                source,
                block.instruction_range(),
                instructions,
                mode,
                overrides,
                orders,
                &mut bases,
                &mut u_bounds,
            );
        }
    }
    for callee in inlined_callees {
        let mut bases = [None; 16];
        let mut u_bounds = [None; 16];
        relax_read_only_range(
            source,
            callee.instructions.clone(),
            instructions,
            mode,
            overrides,
            orders,
            &mut bases,
            &mut u_bounds,
        );
    }
}

fn relax_read_only_range(
    source: &dyn CodeSource,
    range: core::ops::Range<usize>,
    instructions: &[Instruction],
    mode: GuestMode,
    overrides: Option<&[MemoryOrderOverride]>,
    orders: &mut [aarch64_ir::MemoryOrder],
    bases: &mut [Option<u64>; 16],
    u_bounds: &mut [Option<u64>; 16],
) {
    for index in range {
        let instruction = &instructions[index];
        if orders[index] == aarch64_ir::MemoryOrder::AcqRel
            && overrides.is_none_or(|ov| ov[index] != MemoryOrderOverride::Ordered)
            && is_static_read_only_load(source, instruction, mode, bases, u_bounds)
        {
            orders[index] = aarch64_ir::MemoryOrder::Relaxed;
        }
        update_static_state(instruction, mode, bases, u_bounds);
    }
}

fn wide_gpr_index(register: Register, mode: GuestMode) -> Option<usize> {
    let index = match mode {
        GuestMode::X86_64 => match register {
            Register::RAX | Register::EAX => 0,
            Register::RCX | Register::ECX => 1,
            Register::RDX | Register::EDX => 2,
            Register::RBX | Register::EBX => 3,
            Register::RSP | Register::ESP => 4,
            Register::RBP | Register::EBP => 5,
            Register::RSI | Register::ESI => 6,
            Register::RDI | Register::EDI => 7,
            Register::R8 | Register::R8D => 8,
            Register::R9 | Register::R9D => 9,
            Register::R10 | Register::R10D => 10,
            Register::R11 | Register::R11D => 11,
            Register::R12 | Register::R12D => 12,
            Register::R13 | Register::R13D => 13,
            Register::R14 | Register::R14D => 14,
            Register::R15 | Register::R15D => 15,
            _ => return None,
        },
        GuestMode::X86 => match register {
            Register::EAX => 0,
            Register::ECX => 1,
            Register::EDX => 2,
            Register::EBX => 3,
            Register::ESP => 4,
            Register::EBP => 5,
            Register::ESI => 6,
            Register::EDI => 7,
            _ => return None,
        },
    };
    Some(index)
}

fn full_width_gpr_index(register: Register, mode: GuestMode) -> Option<usize> {
    let index = match mode {
        GuestMode::X86_64 => match register {
            Register::RAX => 0,
            Register::RCX => 1,
            Register::RDX => 2,
            Register::RBX => 3,
            Register::RSP => 4,
            Register::RBP => 5,
            Register::RSI => 6,
            Register::RDI => 7,
            Register::R8 => 8,
            Register::R9 => 9,
            Register::R10 => 10,
            Register::R11 => 11,
            Register::R12 => 12,
            Register::R13 => 13,
            Register::R14 => 14,
            Register::R15 => 15,
            _ => return None,
        },
        GuestMode::X86 => match register {
            Register::EAX => 0,
            Register::ECX => 1,
            Register::EDX => 2,
            Register::EBX => 3,
            Register::ESP => 4,
            Register::EBP => 5,
            Register::ESI => 6,
            Register::EDI => 7,
            _ => return None,
        },
    };
    Some(index)
}

fn any_gpr_index(register: Register) -> Option<usize> {
    let index = match register {
        Register::RAX | Register::EAX | Register::AX | Register::AL | Register::AH => 0,
        Register::RCX | Register::ECX | Register::CX | Register::CL | Register::CH => 1,
        Register::RDX | Register::EDX | Register::DX | Register::DL | Register::DH => 2,
        Register::RBX | Register::EBX | Register::BX | Register::BL | Register::BH => 3,
        Register::RSP | Register::ESP | Register::SP | Register::SPL => 4,
        Register::RBP | Register::EBP | Register::BP | Register::BPL => 5,
        Register::RSI | Register::ESI | Register::SI | Register::SIL => 6,
        Register::RDI | Register::EDI | Register::DI | Register::DIL => 7,
        Register::R8 | Register::R8D | Register::R8W | Register::R8L => 8,
        Register::R9 | Register::R9D | Register::R9W | Register::R9L => 9,
        Register::R10 | Register::R10D | Register::R10W | Register::R10L => 10,
        Register::R11 | Register::R11D | Register::R11W | Register::R11L => 11,
        Register::R12 | Register::R12D | Register::R12W | Register::R12L => 12,
        Register::R13 | Register::R13D | Register::R13W | Register::R13L => 13,
        Register::R14 | Register::R14D | Register::R14W | Register::R14L => 14,
        Register::R15 | Register::R15D | Register::R15W | Register::R15L => 15,
        _ => return None,
    };
    Some(index)
}

fn mask_guest_addr(addr: u64, mode: GuestMode) -> u64 {
    match mode {
        GuestMode::X86_64 => addr,
        GuestMode::X86 => addr & u32::MAX as u64,
    }
}

fn immediate_operand(instruction: &Instruction, operand: u32) -> Option<u64> {
    match instruction.op_kind(operand) {
        OpKind::Immediate8 => Some(instruction.immediate8() as u64),
        OpKind::Immediate16 => Some(instruction.immediate16() as u64),
        OpKind::Immediate32 => Some(instruction.immediate32() as u64),
        OpKind::Immediate64 => Some(instruction.immediate64()),
        OpKind::Immediate8to16 => Some(instruction.immediate8to16() as i64 as u64),
        OpKind::Immediate8to32 => Some(instruction.immediate8to32() as i64 as u64),
        OpKind::Immediate8to64 => Some(instruction.immediate8to64() as u64),
        OpKind::Immediate32to64 => Some(instruction.immediate32to64() as u64),
        _ => None,
    }
}

fn update_static_state(
    instruction: &Instruction,
    mode: GuestMode,
    bases: &mut [Option<u64>; 16],
    u_bounds: &mut [Option<u64>; 16],
) {
    let mnemonic = instruction.mnemonic();
    if mnemonic == Mnemonic::Lea && instruction.op_kind(0) == OpKind::Register {
        let op0 = instruction.op0_register();
        if let Some(dst) = full_width_gpr_index(op0, mode) {
            let computed = if instruction.memory_index() == Register::None
                && !matches!(instruction.memory_segment(), Register::FS | Register::GS)
            {
                match (mode, instruction.memory_base()) {
                    (GuestMode::X86_64, Register::RIP) | (GuestMode::X86, Register::None) => {
                        Some(mask_guest_addr(instruction.memory_displacement64(), mode))
                    }
                    (_, base) => full_width_gpr_index(base, mode).and_then(|bi| {
                        bases[bi].map(|b| {
                            mask_guest_addr(b.wrapping_add(instruction.memory_displacement64()), mode)
                        })
                    }),
                }
            } else {
                None
            };
            bases[dst] = computed;
            u_bounds[dst] = if op0.size() == 4 {
                Some(u32::MAX as u64)
            } else {
                None
            };
            return;
        }
        if let Some(dst) = any_gpr_index(op0) {
            bases[dst] = None;
            u_bounds[dst] = if wide_gpr_index(op0, mode).is_some() && op0.size() == 4 {
                Some(u32::MAX as u64)
            } else {
                None
            };
            return;
        }
    }
    if mnemonic == Mnemonic::Mov && instruction.op_kind(0) == OpKind::Register {
        let op0 = instruction.op0_register();
        if let Some(dst) = wide_gpr_index(op0, mode) {
            let is_32 = op0.size() == 4;
            if let Some(imm) = immediate_operand(instruction, 1) {
                let val = if is_32 { imm & u32::MAX as u64 } else { imm };
                bases[dst] = Some(mask_guest_addr(val, mode));
                u_bounds[dst] = Some(val);
                return;
            }
            if instruction.op_kind(1) == OpKind::Register {
                let op1 = instruction.op1_register();
                if let Some(src) = wide_gpr_index(op1, mode)
                    && op0.size() == op1.size()
                {
                    if is_32 {
                        bases[dst] = bases[src].map(|b| b & u32::MAX as u64);
                        u_bounds[dst] = Some(
                            u_bounds[src].map_or(u32::MAX as u64, |b| b.min(u32::MAX as u64)),
                        );
                    } else {
                        bases[dst] = bases[src];
                        u_bounds[dst] = u_bounds[src];
                    }
                    return;
                }
            }
            bases[dst] = None;
            u_bounds[dst] = if is_32 { Some(u32::MAX as u64) } else { None };
            return;
        }
        if let Some(dst) = any_gpr_index(op0) {
            bases[dst] = None;
            u_bounds[dst] = None;
            return;
        }
    }
    if mnemonic == Mnemonic::Movzx && instruction.op_kind(0) == OpKind::Register {
        let op0 = instruction.op0_register();
        if let Some(dst) = wide_gpr_index(op0, mode) {
            bases[dst] = None;
            let src_size = match instruction.op_kind(1) {
                OpKind::Register => instruction.op1_register().size(),
                OpKind::Memory => instruction.memory_size().size(),
                _ => 0,
            };
            u_bounds[dst] = match src_size {
                1 => Some(u8::MAX as u64),
                2 => Some(u16::MAX as u64),
                _ => (op0.size() == 4).then_some(u32::MAX as u64),
            };
            return;
        }
        if let Some(dst) = any_gpr_index(op0) {
            bases[dst] = None;
            u_bounds[dst] = None;
            return;
        }
    }
    if mnemonic == Mnemonic::And && instruction.op_kind(0) == OpKind::Register {
        let op0 = instruction.op0_register();
        if let Some(dst) = wide_gpr_index(op0, mode) {
            bases[dst] = None;
            let is_32 = op0.size() == 4;
            if let Some(imm) = immediate_operand(instruction, 1) {
                let mask = if is_32 { imm & u32::MAX as u64 } else { imm };
                u_bounds[dst] = Some(u_bounds[dst].map_or(mask, |old| old.min(mask)));
                return;
            }
            if instruction.op_kind(1) == OpKind::Register
                && let Some(src) = any_gpr_index(instruction.op1_register())
            {
                let merged = match (u_bounds[dst], u_bounds[src]) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                u_bounds[dst] = if is_32 {
                    Some(merged.map_or(u32::MAX as u64, |m| m.min(u32::MAX as u64)))
                } else {
                    merged
                };
                return;
            }
            u_bounds[dst] = if is_32 { Some(u32::MAX as u64) } else { None };
            return;
        }
        if let Some(dst) = any_gpr_index(op0) {
            bases[dst] = None;
            u_bounds[dst] = None;
            return;
        }
    }
    if matches!(mnemonic, Mnemonic::Shr | Mnemonic::Shl)
        && instruction.op_kind(0) == OpKind::Register
    {
        let op0 = instruction.op0_register();
        if let Some(dst) = wide_gpr_index(op0, mode)
            && let Some(imm) = immediate_operand(instruction, 1)
        {
            bases[dst] = None;
            let width = (op0.size() * 8) as u32;
            let shift = (imm as u32) & (width - 1);
            let limit = if width == 32 {
                u32::MAX as u64
            } else {
                u64::MAX
            };
            if mnemonic == Mnemonic::Shr {
                let in_bound = u_bounds[dst].map_or(limit, |b| b.min(limit));
                u_bounds[dst] = Some(in_bound >> shift);
            } else {
                u_bounds[dst] = match u_bounds[dst] {
                    Some(old) if old <= (limit >> shift) => Some(old << shift),
                    _ => (width == 32).then_some(u32::MAX as u64),
                };
            }
            return;
        }
    }
    if matches!(mnemonic, Mnemonic::Xor | Mnemonic::Or)
        && instruction.op_kind(0) == OpKind::Register
        && instruction.op_kind(1) == OpKind::Register
    {
        let op0 = instruction.op0_register();
        let op1 = instruction.op1_register();
        if let Some(dst) = wide_gpr_index(op0, mode)
            && let Some(src) = wide_gpr_index(op1, mode)
            && op0.size() == op1.size()
        {
            bases[dst] = None;
            let is_32 = op0.size() == 4;
            if mnemonic == Mnemonic::Xor && dst == src {
                u_bounds[dst] = Some(0);
            } else if let (Some(a), Some(b)) = (u_bounds[dst], u_bounds[src]) {
                let bits = if is_32 {
                    (a | b) & u32::MAX as u64
                } else {
                    a | b
                };
                u_bounds[dst] = Some(if bits == 0 {
                    0
                } else {
                    u64::MAX >> bits.leading_zeros()
                });
            } else {
                u_bounds[dst] = if is_32 { Some(u32::MAX as u64) } else { None };
            }
            return;
        }
    }
    if matches!(mnemonic, Mnemonic::Tzcnt | Mnemonic::Lzcnt | Mnemonic::Popcnt)
        && instruction.op_kind(0) == OpKind::Register
    {
        let op0 = instruction.op0_register();
        if let Some(dst) = wide_gpr_index(op0, mode) {
            bases[dst] = None;
            u_bounds[dst] = Some((op0.size() * 8) as u64);
            return;
        }
    }
    if matches!(mnemonic, Mnemonic::Add | Mnemonic::Sub)
        && instruction.op_kind(0) == OpKind::Register
        && let Some(dst) = full_width_gpr_index(instruction.op0_register(), mode)
        && let Some(imm) = immediate_operand(instruction, 1)
    {
        let is_32 = instruction.op0_register().size() == 4;
        bases[dst] = bases[dst].map(|b| {
            let next = if mnemonic == Mnemonic::Add {
                b.wrapping_add(imm)
            } else {
                b.wrapping_sub(imm)
            };
            mask_guest_addr(next, mode)
        });
        u_bounds[dst] = if is_32 { Some(u32::MAX as u64) } else { None };
        return;
    }
    if matches!(
        mnemonic,
        Mnemonic::Nop
            | Mnemonic::Cmp
            | Mnemonic::Test
            | Mnemonic::Bt
            | Mnemonic::Comiss
            | Mnemonic::Comisd
            | Mnemonic::Ucomiss
            | Mnemonic::Ucomisd
            | Mnemonic::Vcomiss
            | Mnemonic::Vcomisd
            | Mnemonic::Vucomiss
            | Mnemonic::Vucomisd
            | Mnemonic::Ptest
            | Mnemonic::Vptest
            | Mnemonic::Vtestps
            | Mnemonic::Vtestpd
            | Mnemonic::Prefetch
            | Mnemonic::Prefetcht0
            | Mnemonic::Prefetcht1
            | Mnemonic::Prefetcht2
            | Mnemonic::Prefetchnta
            | Mnemonic::Prefetchw
            | Mnemonic::Fld
            | Mnemonic::Fst
            | Mnemonic::Fstp
            | Mnemonic::Fadd
            | Mnemonic::Faddp
            | Mnemonic::Fsub
            | Mnemonic::Fsubp
            | Mnemonic::Fsubr
            | Mnemonic::Fsubrp
            | Mnemonic::Fmul
            | Mnemonic::Fmulp
            | Mnemonic::Fdiv
            | Mnemonic::Fdivp
            | Mnemonic::Fdivr
            | Mnemonic::Fdivrp
            | Mnemonic::Fild
            | Mnemonic::Fist
            | Mnemonic::Fistp
            | Mnemonic::Fisttp
            | Mnemonic::Fcom
            | Mnemonic::Fcomp
            | Mnemonic::Fcompp
            | Mnemonic::Fcomi
            | Mnemonic::Fcomip
            | Mnemonic::Fucomi
            | Mnemonic::Fucomip
            | Mnemonic::Fld1
            | Mnemonic::Fldz
            | Mnemonic::Fxch
            | Mnemonic::Fchs
            | Mnemonic::Fabs
            | Mnemonic::Fsqrt
    ) || instruction.flow_control() == FlowControl::ConditionalBranch
        || instruction.flow_control() == FlowControl::UnconditionalBranch
    {
        return;
    }
    if instruction.op_count() > 0 {
        if instruction.op_kind(0) == OpKind::Memory
            && matches!(
                mnemonic,
                Mnemonic::Mov
                    | Mnemonic::Movaps
                    | Mnemonic::Movups
                    | Mnemonic::Movdqa
                    | Mnemonic::Movdqu
                    | Mnemonic::Movss
                    | Mnemonic::Movsd
                    | Mnemonic::Movq
                    | Mnemonic::Movd
                    | Mnemonic::Movlps
                    | Mnemonic::Movhps
                    | Mnemonic::Movlpd
                    | Mnemonic::Movhpd
                    | Mnemonic::Vmovaps
                    | Mnemonic::Vmovups
                    | Mnemonic::Vmovdqa
                    | Mnemonic::Vmovdqu
                    | Mnemonic::Vmovss
                    | Mnemonic::Vmovsd
                    | Mnemonic::Vmovq
                    | Mnemonic::Vmovd
                    | Mnemonic::Add
                    | Mnemonic::Sub
                    | Mnemonic::And
                    | Mnemonic::Or
                    | Mnemonic::Xor
                    | Mnemonic::Inc
                    | Mnemonic::Dec
            )
        {
            return;
        }
        if instruction.op_kind(0) == OpKind::Register {
            let reg = instruction.op0_register();
            if reg.is_vector_register() {
                return;
            }
            if let Some(dst) = any_gpr_index(reg)
                && matches!(
                    mnemonic,
                    Mnemonic::Mov
                        | Mnemonic::Movzx
                        | Mnemonic::Movsx
                        | Mnemonic::Movsxd
                        | Mnemonic::Add
                        | Mnemonic::Sub
                        | Mnemonic::Adc
                        | Mnemonic::Sbb
                        | Mnemonic::And
                        | Mnemonic::Or
                        | Mnemonic::Xor
                        | Mnemonic::Shl
                        | Mnemonic::Shr
                        | Mnemonic::Sar
                        | Mnemonic::Rol
                        | Mnemonic::Ror
                        | Mnemonic::Inc
                        | Mnemonic::Dec
                        | Mnemonic::Neg
                        | Mnemonic::Not
                        | Mnemonic::Imul
                        | Mnemonic::Bsf
                        | Mnemonic::Bsr
                        | Mnemonic::Tzcnt
                        | Mnemonic::Lzcnt
                        | Mnemonic::Popcnt
                        | Mnemonic::Bswap
                        | Mnemonic::Cmova
                        | Mnemonic::Cmovae
                        | Mnemonic::Cmovb
                        | Mnemonic::Cmovbe
                        | Mnemonic::Cmove
                        | Mnemonic::Cmovg
                        | Mnemonic::Cmovge
                        | Mnemonic::Cmovl
                        | Mnemonic::Cmovle
                        | Mnemonic::Cmovne
                        | Mnemonic::Cmovno
                        | Mnemonic::Cmovnp
                        | Mnemonic::Cmovns
                        | Mnemonic::Cmovo
                        | Mnemonic::Cmovp
                        | Mnemonic::Cmovs
                        | Mnemonic::Seta
                        | Mnemonic::Setae
                        | Mnemonic::Setb
                        | Mnemonic::Setbe
                        | Mnemonic::Sete
                        | Mnemonic::Setg
                        | Mnemonic::Setge
                        | Mnemonic::Setl
                        | Mnemonic::Setle
                        | Mnemonic::Setne
                        | Mnemonic::Setno
                        | Mnemonic::Setnp
                        | Mnemonic::Setns
                        | Mnemonic::Seto
                        | Mnemonic::Setp
                        | Mnemonic::Sets
                        | Mnemonic::Movd
                        | Mnemonic::Movq
                        | Mnemonic::Vmovd
                        | Mnemonic::Vmovq
                        | Mnemonic::Cvttss2si
                        | Mnemonic::Cvttsd2si
                        | Mnemonic::Cvtss2si
                        | Mnemonic::Cvtsd2si
                        | Mnemonic::Vcvttss2si
                        | Mnemonic::Vcvttsd2si
                        | Mnemonic::Vcvtss2si
                        | Mnemonic::Vcvtsd2si
                        | Mnemonic::Movmskps
                        | Mnemonic::Movmskpd
                        | Mnemonic::Pmovmskb
                        | Mnemonic::Vmovmskps
                        | Mnemonic::Vmovmskpd
                        | Mnemonic::Vpmovmskb
                        | Mnemonic::Andn
                        | Mnemonic::Bextr
                        | Mnemonic::Blsi
                        | Mnemonic::Blsmsk
                        | Mnemonic::Blsr
                        | Mnemonic::Bzhi
                        | Mnemonic::Pdep
                        | Mnemonic::Pext
                        | Mnemonic::Rorx
                        | Mnemonic::Sarx
                        | Mnemonic::Shlx
                        | Mnemonic::Shrx
                )
            {
                bases[dst] = None;
                u_bounds[dst] = if wide_gpr_index(reg, mode).is_some() && reg.size() == 4 {
                    Some(u32::MAX as u64)
                } else {
                    None
                };
                return;
            }
        }
    }
    if mnemonic == Mnemonic::Push {
        bases[4] = None;
        u_bounds[4] = None;
        return;
    }
    if mnemonic == Mnemonic::Pop {
        bases[4] = None;
        u_bounds[4] = None;
        if instruction.op_kind(0) == OpKind::Register
            && let Some(dst) = any_gpr_index(instruction.op0_register())
        {
            bases[dst] = None;
            u_bounds[dst] = None;
        }
        return;
    }
    bases.fill(None);
    u_bounds.fill(None);
}

fn is_static_read_only_load(
    source: &dyn CodeSource,
    instruction: &Instruction,
    mode: GuestMode,
    bases: &[Option<u64>; 16],
    u_bounds: &[Option<u64>; 16],
) -> bool {
    if instruction.has_lock_prefix()
        || matches!(instruction.memory_segment(), Register::FS | Register::GS)
    {
        return false;
    }
    let has_memory = (0..instruction.op_count())
        .any(|index| instruction.op_kind(index) == OpKind::Memory);
    if !has_memory {
        return false;
    }
    if matches!(
        instruction.mnemonic(),
        Mnemonic::Lea
            | Mnemonic::Xchg
            | Mnemonic::Prefetch
            | Mnemonic::Prefetcht0
            | Mnemonic::Prefetcht1
            | Mnemonic::Prefetcht2
            | Mnemonic::Prefetchnta
            | Mnemonic::Prefetchw
            | Mnemonic::Clflush
            | Mnemonic::Clflushopt
            | Mnemonic::Clwb
            | Mnemonic::Fxsave
            | Mnemonic::Fxsave64
            | Mnemonic::Xsave
            | Mnemonic::Xsave64
            | Mnemonic::Xsaveopt
            | Mnemonic::Xsaveopt64
            | Mnemonic::Xsavec
            | Mnemonic::Xsavec64
            | Mnemonic::Fstenv
            | Mnemonic::Fnstenv
            | Mnemonic::Fsave
            | Mnemonic::Fnsave
            | Mnemonic::Fstcw
            | Mnemonic::Fnstcw
            | Mnemonic::Fstsw
            | Mnemonic::Fnstsw
            | Mnemonic::Stmxcsr
            | Mnemonic::Vstmxcsr
            | Mnemonic::Sgdt
            | Mnemonic::Sidt
            | Mnemonic::Sldt
            | Mnemonic::Str
            | Mnemonic::Smsw
            | Mnemonic::Push
            | Mnemonic::Pop
    ) {
        return false;
    }
    if instruction.op_kind(0) == OpKind::Memory
        && !matches!(
            instruction.mnemonic(),
            Mnemonic::Cmp
                | Mnemonic::Test
                | Mnemonic::Bt
                | Mnemonic::Comiss
                | Mnemonic::Comisd
                | Mnemonic::Ucomiss
                | Mnemonic::Ucomisd
                | Mnemonic::Vcomiss
                | Mnemonic::Vcomisd
                | Mnemonic::Vucomiss
                | Mnemonic::Vucomisd
                | Mnemonic::Ptest
                | Mnemonic::Vptest
                | Mnemonic::Vtestps
                | Mnemonic::Vtestpd
                | Mnemonic::Call
                | Mnemonic::Jmp
        )
    {
        return false;
    }
    let access_size = instruction.memory_size().size() as u64;
    if instruction.memory_index() == Register::None {
        let Some(addr) = (match (mode, instruction.memory_base()) {
            (GuestMode::X86_64, Register::RIP) | (GuestMode::X86, Register::None) => {
                Some(mask_guest_addr(instruction.memory_displacement64(), mode))
            }
            (GuestMode::X86_64, Register::None) => Some(instruction.memory_displacement64()),
            (_, base) => full_width_gpr_index(base, mode).and_then(|bi| {
                bases[bi].map(|b| {
                    mask_guest_addr(b.wrapping_add(instruction.memory_displacement64()), mode)
                })
            }),
        }) else {
            return false;
        };
        if access_size == 0 {
            return source.is_read_only_data(addr);
        }
        let Some(end) = addr.checked_add(access_size) else {
            return false;
        };
        if mode == GuestMode::X86 && end > (u32::MAX as u64) + 1 {
            return false;
        }
        return source.is_read_only_data_range(addr, end)
            || (source.is_read_only_data(addr) && source.is_read_only_data(end - 1));
    }
    if access_size == 0 || instruction.memory_index().is_vector_register() {
        return false;
    }
    let Some(idx_reg) = full_width_gpr_index(instruction.memory_index(), mode) else {
        return false;
    };
    let Some(idx_bound) = u_bounds[idx_reg] else {
        return false;
    };
    let Some(base_addr) = (match (mode, instruction.memory_base()) {
        (GuestMode::X86_64, Register::RIP) => None,
        (_, Register::None) => Some(mask_guest_addr(instruction.memory_displacement64(), mode)),
        (_, base) => full_width_gpr_index(base, mode).and_then(|bi| {
            bases[bi]
                .map(|b| mask_guest_addr(b.wrapping_add(instruction.memory_displacement64()), mode))
        }),
    }) else {
        return false;
    };
    let scale = instruction.memory_index_scale() as u64;
    let Some(max_offset) = idx_bound.checked_mul(scale) else {
        return false;
    };
    let Some(span) = max_offset.checked_add(access_size) else {
        return false;
    };
    if span > (1 << 24) {
        return false;
    }
    let Some(end) = base_addr.checked_add(span) else {
        return false;
    };
    if mode == GuestMode::X86 && end > (u32::MAX as u64) + 1 {
        return false;
    }
    source.is_read_only_data_range(base_addr, end)
}

fn has_vector_operands(instruction: &Instruction) -> bool {
    instruction.memory_index().is_vector_register()
        || (0..instruction.op_count()).any(|operand| {
            if instruction.op_kind(operand) != OpKind::Register {
                return false;
            }
            let register = instruction.op_register(operand);
            register.is_vector_register() || register.is_mm()
        })
}

fn resolve_memory_order(
    override_order: MemoryOrderOverride,
    inherited: aarch64_ir::MemoryOrder,
    ordered: aarch64_ir::MemoryOrder,
) -> aarch64_ir::MemoryOrder {
    match override_order {
        MemoryOrderOverride::Inherit => inherited,
        MemoryOrderOverride::Relaxed => aarch64_ir::MemoryOrder::Relaxed,
        MemoryOrderOverride::Ordered => ordered,
    }
}

pub(in crate::compile) fn decode_into(
    request: CompileRequest,
    features: HostFeatures,
    software_interrupt_abi: SoftwareInterruptAbi,
    source: &dyn CodeSource,
    window: &mut Vec<u8>,
    instructions: &mut Vec<Instruction>,
    code: &mut Vec<u8>,
) -> Result<DecodedSuperBlock, BackendError> {
    SuperBlockDecoder::new(
        request,
        source,
        instructions,
        code,
        features,
        software_interrupt_abi,
    )
    .decode(window)
}

#[cfg(test)]
fn decode(
    request: CompileRequest,
    source: &dyn CodeSource,
    window: &mut Vec<u8>,
    mut instructions: Vec<Instruction>,
) -> Result<DecodedSuperBlock, BackendError> {
    decode_into(
        request,
        HostFeatures::all(),
        SoftwareInterruptAbi::Linux,
        source,
        window,
        &mut instructions,
        &mut Vec::new(),
    )
}

struct SuperBlockDecoder<'source, 'instructions, 'code> {
    request: CompileRequest,
    block_decoder: BlockDecoder<'source>,
    blocks: Vec<DecodedBlock>,
    inlined_callees: Vec<InlinedCallee>,
    instructions: &'instructions mut Vec<Instruction>,
    code: &'code mut Vec<u8>,
    pending: AddressSet,
    rejected: AddressSet,
    entrypoints: AddressSet,
    primary_range: Option<GuestRange>,
    instruction_limit: usize,
    block_limit: usize,
    instruction_count: usize,
    inline_count: usize,
    sparse_direct_branches: usize,
    min_non_legacy_ip: u64,
    cut_at_budget: bool,
}

impl<'source, 'instructions, 'code> SuperBlockDecoder<'source, 'instructions, 'code> {
    fn new(
        request: CompileRequest,
        source: &'source dyn CodeSource,
        instructions: &'instructions mut Vec<Instruction>,
        code: &'code mut Vec<u8>,
        features: HostFeatures,
        software_interrupt_abi: SoftwareInterruptAbi,
    ) -> Self {
        instructions.clear();
        code.clear();
        let instruction_limit = if request.single_instruction {
            1
        } else {
            usize::from(request.instruction_limit.max(1))
        };
        let block_limit = if request.single_instruction {
            1
        } else {
            usize::from(request.block_limit.max(1))
        };
        let pending = AddressSet::with(request.guest_rip);
        let entrypoints = AddressSet::with(request.guest_rip);
        let block_decoder =
            BlockDecoder::new(source, request.guest_mode, features, software_interrupt_abi);
        Self {
            request,
            block_decoder,
            blocks: Vec::new(),
            inlined_callees: Vec::new(),
            instructions,
            code,
            pending,
            rejected: AddressSet::new(),
            entrypoints,
            primary_range: None,
            instruction_limit,
            block_limit,
            instruction_count: 0,
            inline_count: 0,
            sparse_direct_branches: 0,
            min_non_legacy_ip: u64::MAX,
            cut_at_budget: false,
        }
    }

    fn decode(mut self, window: &mut Vec<u8>) -> Result<DecodedSuperBlock, BackendError> {
        let mut window_len = 0_usize;
        let mut window_start = 0_u64;
        let mut partial: Option<PartialBlock> = None;

        'window: while partial.is_some() || !self.pending.is_empty() {
            let window_slice = &window[..window_len];
            let mut decoder = if window_slice.is_empty() {
                None
            } else {
                Some(Decoder::with_ip(
                    self.block_decoder.bitness(),
                    window_slice,
                    window_start,
                    DecoderOptions::AMD,
                ))
            };

            loop {
                let state = if let Some(state) = partial.take() {
                    state
                } else {
                    let Some(guest_rip) = self.pending.pop_first() else {
                        break 'window;
                    };
                    if self.rejected.contains(guest_rip) {
                        continue;
                    }
                    let Ok(insert_idx) = self
                        .blocks
                        .binary_search_by_key(&guest_rip, DecodedBlock::start)
                        .map_or_else(Ok, |_| Err(()))
                    else {
                        continue;
                    };
                    if guest_rip != self.request.guest_rip
                        && self.request.code_validation == CodeValidation::None
                        && self.block_decoder.reuse_translation_at(guest_rip)
                    {
                        self.reject(guest_rip);
                        continue;
                    }
                    if self.split_block_at(insert_idx, guest_rip) {
                        continue;
                    }
                    if self.blocks.len() >= self.block_limit
                        || self.instruction_count >= self.instruction_limit
                    {
                        self.cut_at_budget = true;
                        break 'window;
                    }

                    let remaining = self.instruction_limit - self.instruction_count;
                    let next_boundary = self.next_boundary_at(insert_idx, guest_rip);
                    let instruction_start = self.instructions.len();
                    let code_start = self.code.len();
                    match self.block_decoder.start_block(
                        guest_rip,
                        insert_idx,
                        remaining,
                        next_boundary,
                        self.request.code_validation == CodeValidation::Entry,
                        instruction_start,
                        code_start,
                    ) {
                        Ok(state) => state,
                        Err(_) if guest_rip != self.request.guest_rip => {
                            self.instructions.truncate(instruction_start);
                            self.code.truncate(code_start);
                            self.reject(guest_rip);
                            continue;
                        }
                        Err(error) => return Err(error),
                    }
                };

                let guest_rip = state.guest_rip;
                let insert_idx = state.insert_idx;
                let instruction_start = state.instruction_start;
                let code_start = state.code_start;
                let step = match decoder.as_mut() {
                    Some(decoder) => self.block_decoder.decode_in_window(
                        state,
                        window_slice,
                        window_start,
                        decoder,
                        self.instructions,
                        self.code,
                    ),
                    None => match state.next_required() {
                        Some((_, required)) => Ok(BlockStep::NeedWindow {
                            partial: state,
                            required,
                        }),
                        None => Err(BackendError::EmptyBlock),
                    },
                };

                let (block, block_min_non_legacy_ip) = match step {
                    Ok(BlockStep::Complete {
                        block,
                        min_non_legacy_ip,
                    }) => (block, min_non_legacy_ip),
                    Ok(BlockStep::NeedWindow {
                        partial: next,
                        required,
                    }) => {
                        let decode_rip = next.decode_rip;
                        let range_end = next.range.end;
                        if let Err(error) = self.block_decoder.fill_window(
                            window,
                            &mut window_len,
                            &mut window_start,
                            decode_rip,
                            range_end,
                            required,
                        ) {
                            if guest_rip != self.request.guest_rip {
                                self.instructions.truncate(instruction_start);
                                if let Some(cs) = code_start {
                                    self.code.truncate(cs);
                                }
                                self.reject(guest_rip);
                                continue 'window;
                            }
                            return Err(error);
                        }
                        partial = Some(next);
                        continue 'window;
                    }
                    Err(_) if guest_rip != self.request.guest_rip => {
                        self.instructions.truncate(instruction_start);
                        if let Some(cs) = code_start {
                            self.code.truncate(cs);
                        }
                        self.reject(guest_rip);
                        continue;
                    }
                    Err(error) => return Err(error),
                };

                debug_assert_eq!(
                    block.is_supported(),
                    block
                        .instructions(self.instructions)
                        .iter()
                        .all(|instruction| x86_lifter::supports_in_mode(
                            crate::compile::guest_mode(self.request.guest_mode),
                            instruction,
                        ))
                );
                if guest_rip != self.request.guest_rip && !block.is_supported() {
                    self.instructions.truncate(instruction_start);
                    if let Some(cs) = code_start {
                        self.code.truncate(cs);
                    }
                    self.reject(guest_rip);
                    continue;
                }

                if guest_rip == self.request.guest_rip {
                    self.primary_range = self.block_decoder.cached_range();
                }
                self.min_non_legacy_ip = self.min_non_legacy_ip.min(block_min_non_legacy_ip);
                self.instruction_count += block.instructions(self.instructions).len();
                self.blocks.insert(insert_idx, block);
                if self.blocks[insert_idx].stop() == DecodeStop::Budget {
                    self.cut_at_budget = true;
                } else if !self.request.single_instruction {
                    self.discover_successors(
                        insert_idx,
                        self.request.code_validation == CodeValidation::None,
                        window_slice,
                        window_start,
                        decoder.as_mut(),
                    );
                }
            }
        }

        if self.blocks.is_empty() {
            return Err(BackendError::EmptyBlock);
        }
        if !self.pending.is_empty() {
            self.cut_at_budget = true;
        }
        debug_assert!(self.blocks.is_sorted_by_key(DecodedBlock::start));
        debug_assert_eq!(
            self.min_non_legacy_ip,
            self.instructions
                .iter()
                .filter(|instruction| instruction.encoding() != EncodingKind::Legacy)
                .map(Instruction::ip)
                .min()
                .unwrap_or(u64::MAX)
        );
        if self.request.code_validation == CodeValidation::None {
            for block in &self.blocks {
                let Some(last) = block.instructions(self.instructions).last() else {
                    continue;
                };
                if last.flow_control() != FlowControl::ConditionalBranch {
                    continue;
                }
                let target = last.near_branch_target();
                if target < last.next_ip()
                    && target <= self.min_non_legacy_ip
                    && self
                        .blocks
                        .binary_search_by_key(&target, DecodedBlock::start)
                        .is_ok()
                {
                    self.entrypoints.insert(target);
                }
            }
        }
        let covered_ranges = covered_ranges(&self.blocks, &self.inlined_callees, None);
        if self
            .blocks
            .binary_search_by_key(&self.request.guest_rip, DecodedBlock::start)
            .is_err()
        {
            return Err(BackendError::EmptyBlock);
        }
        let guest_start = covered_ranges
            .first()
            .map(|range| range.start)
            .ok_or(BackendError::EmptyBlock)?;
        let guest_end = covered_ranges
            .last()
            .map(|range| range.end)
            .ok_or(BackendError::EmptyBlock)?;
        Ok(DecodedSuperBlock {
            blocks: self.blocks,
            inlined_callees: self.inlined_callees,
            instructions: core::mem::take(self.instructions),
            code: core::mem::take(self.code),
            entrypoints: self.entrypoints,
            primary: self.request.guest_rip,
            guest_start,
            guest_end,
            instruction_count: self.instruction_count,
            covered_ranges,
            cut_at_budget: self.cut_at_budget,
            guest_mode: self.request.guest_mode,
            software_interrupt_abi: self.block_decoder.software_interrupt_abi,
        })
    }

    fn has_block(&self, guest_rip: u64) -> bool {
        self.blocks
            .binary_search_by_key(&guest_rip, DecodedBlock::start)
            .is_ok()
    }

    fn next_boundary_at(&self, insert_idx: usize, guest_rip: u64) -> u64 {
        let pending = self.pending.first().filter(|&target| target > guest_rip);
        let decoded = self.blocks.get(insert_idx).map(DecodedBlock::start);
        pending.into_iter().chain(decoded).min().unwrap_or(u64::MAX)
    }

    fn split_block_at(&mut self, insert_idx: usize, guest_rip: u64) -> bool {
        let Some(index) = insert_idx.checked_sub(1) else {
            return false;
        };
        if !self.blocks[index].contains(guest_rip) {
            return false;
        }
        match self.blocks[index].split(self.instructions, guest_rip) {
            Some(block) => self.blocks.insert(insert_idx, block),
            None => self.reject(guest_rip),
        }
        true
    }

    fn discover_successors(
        &mut self,
        index: usize,
        allow_entrypoint_successors: bool,
        window: &[u8],
        window_start: u64,
        decoder: Option<&mut Decoder<'_>>,
    ) {
        let block = &self.blocks[index];
        let last = block
            .instructions(self.instructions)
            .last()
            .cloned()
            .unwrap_or_else(|| unreachable!("decoded blocks are non-empty"));
        let stop = block.stop();
        let next_ip = last.next_ip();

        match stop {
            DecodeStop::Boundary => self.add_successor(next_ip, next_ip),
            DecodeStop::Budget => self.cut_at_budget = true,
            DecodeStop::ExternalFallthrough => {
                if !self.request.single_instruction
                    && block.is_supported()
                    && matches!(last.mnemonic(), Mnemonic::Div | Mnemonic::Idiv)
                    && (self.request.code_validation != CodeValidation::None
                        || !self.block_decoder.requires_code_validation(next_ip))
                {
                    self.blocks[index].end_at_boundary();
                    self.add_successor(next_ip, next_ip);
                }
            }
            DecodeStop::EndOfRange => {}
            DecodeStop::Control => match last.flow_control() {
                FlowControl::ConditionalBranch => {
                    self.add_successor(next_ip, next_ip);
                    let target = last.near_branch_target();
                    self.add_successor(next_ip, target);
                }
                FlowControl::UnconditionalBranch if is_near_branch(last.op0_kind()) => {
                    let source_instructions = block.instructions(self.instructions).len();
                    self.add_direct_successor(
                        next_ip,
                        last.near_branch_target(),
                        source_instructions,
                    );
                }
                FlowControl::Call if allow_entrypoint_successors => {
                    if self.try_inline_leaf_call(index, &last, window, window_start, decoder) {
                        self.add_successor(next_ip, next_ip);
                    } else {
                        self.add_entrypoint_successor(next_ip);
                    }
                }
                FlowControl::IndirectCall if allow_entrypoint_successors => {
                    if !self.block_decoder.has_overlapping_indirect_call_thunks(
                        next_ip,
                        window,
                        window_start,
                        decoder,
                    ) {
                        self.add_entrypoint_successor(next_ip);
                    }
                }
                _ => {}
            },
        }
    }

    #[inline(never)]
    fn try_inline_leaf_call(
        &mut self,
        block_index: usize,
        last: &Instruction,
        window: &[u8],
        window_start: u64,
        decoder: Option<&mut Decoder<'_>>,
    ) -> bool {
        if self.request.single_instruction
            || self.request.code_validation != CodeValidation::None
            || self.inline_count >= MAX_LEAF_INLINES_PER_UNIT
        {
            return false;
        }
        if last.mnemonic() != Mnemonic::Call
            || !is_near_branch(last.op0_kind())
            || last.code() == Code::Call_rel16
        {
            return false;
        }
        let target = last.near_branch_target();
        let next_ip = last.next_ip();
        if target == next_ip {
            return false;
        }
        let caller_start = self.blocks[block_index].start();
        let caller_end = self.blocks[block_index].end();
        if target.abs_diff(caller_end) > MAX_LEAF_INLINE_DISTANCE
            || (target >= caller_start && target < caller_end)
        {
            return false;
        }
        let Some(primary_range) = self.primary_range else {
            return false;
        };
        if !primary_range.contains(target) {
            return false;
        }
        if !self.block_decoder.is_translated_target(target)
            || self.block_decoder.requires_code_validation(target)
        {
            return false;
        }
        if let Some(callee_index) = self
            .inlined_callees
            .iter()
            .position(|callee| callee.start == target)
        {
            let callee = &self.inlined_callees[callee_index];
            let callee_len = callee.instructions.len();
            if self
                .blocks
                .iter()
                .any(|block| callee.start < block.end() && callee.end > block.start())
                || self.instruction_count.saturating_add(callee_len) > self.instruction_limit
            {
                return false;
            }
            self.instruction_count += callee_len;
            self.inline_count += 1;
            self.blocks[block_index].set_inlined_call(Some(callee_index));
            return true;
        }
        let remaining = self
            .instruction_limit
            .saturating_sub(self.instruction_count);
        if remaining < 2 {
            return false;
        }
        let expected_return_ty = match self.request.guest_mode {
            GuestMode::X86_64 => aarch64_ir::Type::I64,
            GuestMode::X86 => aarch64_ir::Type::I32,
        };
        let Some((inst_range, callee_start, callee_end)) =
            self.block_decoder.decode_leaf_candidate(
                target,
                primary_range.end,
                remaining.min(MAX_LEAF_INLINE_INSTRUCTIONS),
                expected_return_ty,
                self.instructions,
                window,
                window_start,
                decoder,
            )
        else {
            return false;
        };
        if (callee_end.saturating_sub(1) >> 12) != (callee_start >> 12)
            && self
                .block_decoder
                .requires_code_validation(callee_end.saturating_sub(1))
        {
            self.instructions.truncate(inst_range.start);
            return false;
        }
        if self
            .blocks
            .iter()
            .any(|block| callee_start < block.end() && callee_end > block.start())
        {
            self.instructions.truncate(inst_range.start);
            return false;
        }
        let mut min_start = callee_start;
        let mut max_end = callee_end;
        for block in &self.blocks {
            min_start = min_start.min(block.start());
            max_end = max_end.max(block.end());
        }
        for callee in &self.inlined_callees {
            min_start = min_start.min(callee.start);
            max_end = max_end.max(callee.end);
        }
        if max_end.saturating_sub(min_start) > MAX_INLINED_UNIT_SPAN {
            self.instructions.truncate(inst_range.start);
            return false;
        }
        for instruction in &self.instructions[inst_range.clone()] {
            if instruction.encoding() != EncodingKind::Legacy {
                self.min_non_legacy_ip = self.min_non_legacy_ip.min(instruction.ip());
            }
        }
        let callee_len = inst_range.len();
        let callee_index = self.inlined_callees.len();
        self.inlined_callees.push(InlinedCallee {
            instructions: inst_range,
            start: callee_start,
            end: callee_end,
        });
        self.instruction_count += callee_len;
        self.inline_count += 1;
        self.blocks[block_index].set_inlined_call(Some(callee_index));
        true
    }

    fn add_entrypoint_successor(&mut self, target: u64) {
        self.entrypoints.insert(target);
        self.add_successor(target, target);
    }

    fn add_successor(&mut self, source_end: u64, target: u64) {
        if !self.accepts_successor(source_end, target) {
            return;
        }
        self.queue_successor(target);
    }

    fn add_direct_successor(&mut self, source_end: u64, target: u64, source_instructions: usize) {
        if self.accepts_successor(source_end, target) {
            self.queue_successor(target);
            return;
        }
        if source_instructions > MAX_SPARSE_DIRECT_SOURCE_INSTRUCTIONS
            || self.request.code_validation != CodeValidation::Entry
            || self.sparse_direct_branches >= MAX_SPARSE_DIRECT_BRANCHES
            || self.rejected.contains(target)
            || !self.block_decoder.is_translated_target(target)
        {
            return;
        }
        if self.queue_successor(target) {
            self.sparse_direct_branches += 1;
        }
    }

    fn queue_successor(&mut self, target: u64) -> bool {
        if self.has_block(target) || self.pending.contains(target) {
            return false;
        }
        if self.instruction_count >= self.instruction_limit {
            self.cut_at_budget = true;
            return false;
        }
        self.pending.insert(target)
    }

    fn accepts_successor(&self, source_end: u64, target: u64) -> bool {
        target >= self.request.guest_rip.saturating_sub(MAX_BACKEDGE_DISTANCE)
            && target <= source_end.saturating_add(MAX_FORWARD_BRANCH_DISTANCE)
            && !self.rejected.contains(target)
    }

    fn reject(&mut self, guest_rip: u64) {
        self.entrypoints.remove(guest_rip);
        self.rejected.insert(guest_rip);
    }
}

fn is_near_branch(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
    )
}

fn covered_ranges(
    blocks: &[DecodedBlock],
    inlined_callees: &[InlinedCallee],
    active_callees: Option<&[bool]>,
) -> Vec<GuestRange> {
    if inlined_callees.is_empty() {
        let mut ranges = Vec::<GuestRange>::with_capacity(blocks.len());
        for block in blocks {
            let next = GuestRange {
                start: block.start(),
                end: block.end(),
            };
            if let Some(last) = ranges.last_mut()
                && next.start <= last.end
            {
                last.end = last.end.max(next.end);
            } else {
                ranges.push(next);
            }
        }
        return ranges;
    }
    let mut raw = Vec::<GuestRange>::with_capacity(blocks.len() + inlined_callees.len());
    for block in blocks {
        raw.push(GuestRange {
            start: block.start(),
            end: block.end(),
        });
    }
    for (index, callee) in inlined_callees.iter().enumerate() {
        if active_callees.is_none_or(|active| active[index]) {
            raw.push(GuestRange {
                start: callee.start,
                end: callee.end,
            });
        }
    }
    raw.sort_unstable_by_key(|range| range.start);
    let mut ranges = Vec::<GuestRange>::with_capacity(raw.len());
    for next in raw {
        if let Some(last) = ranges.last_mut()
            && next.start <= last.end
        {
            last.end = last.end.max(next.end);
        } else {
            ranges.push(next);
        }
    }
    ranges
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use runtime::code::BlockBudget;
    use runtime::memory::{ExecutableRange, FrontendMemoryError};

    use super::*;

    #[test]
    fn volatile_metadata_order_is_at_least_acquire_release() {
        use aarch64_ir::MemoryOrder::{AcqRel, Barriered, Relaxed};

        assert_eq!(
            resolve_memory_order(MemoryOrderOverride::Inherit, Barriered, Barriered),
            Barriered
        );
        assert_eq!(
            resolve_memory_order(MemoryOrderOverride::Relaxed, Barriered, Barriered),
            Relaxed
        );
        assert_eq!(
            resolve_memory_order(MemoryOrderOverride::Ordered, Relaxed, AcqRel),
            AcqRel
        );
        assert_eq!(
            resolve_memory_order(MemoryOrderOverride::Ordered, Relaxed, Relaxed),
            Relaxed
        );
    }

    struct Code<'a> {
        start: u64,
        bytes: &'a [u8],
    }

    impl CodeSource for Code<'_> {
        fn query_executable_range(
            &self,
            guest_rip: u64,
        ) -> Result<ExecutableRange, FrontendMemoryError> {
            let end = self.start + self.bytes.len() as u64;
            if (self.start..end).contains(&guest_rip) {
                Ok(ExecutableRange {
                    start: self.start,
                    end,
                })
            } else {
                Err(FrontendMemoryError::Unmapped)
            }
        }

        fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
            let offset =
                usize::try_from(guest_rip - self.start).map_err(|_| FrontendMemoryError::Fault)?;
            let source = self
                .bytes
                .get(offset..offset.saturating_add(dst.len()))
                .ok_or(FrontendMemoryError::Fault)?;
            dst.copy_from_slice(source);
            Ok(())
        }

        fn memory_order_override(&self, _guest_rip: u64) -> MemoryOrderOverride {
            panic!("default code sources must not query per-instruction ordering")
        }
    }

    #[test]
    fn inherited_memory_order_fills_without_per_instruction_queries() {
        let bytes = [0x90, 0xc3];
        let decoded = decode_bytes(&bytes);
        let mut orders = Vec::new();
        let mut ips = Vec::new();
        let mut overrides = Vec::new();
        decoded.fill_memory_orders(
            &Code {
                start: 0x1000,
                bytes: &bytes,
            },
            aarch64_ir::MemoryOrder::Barriered,
            aarch64_ir::MemoryOrder::Barriered,
            aarch64_ir::MemoryOrder::AcqRel,
            &mut orders,
            &mut ips,
            &mut overrides,
        );
        assert_eq!(
            orders,
            vec![aarch64_ir::MemoryOrder::Barriered; decoded.instruction_count()]
        );
    }

    struct ReusableCode<'a> {
        code: Code<'a>,
        target: u64,
    }

    impl CodeSource for ReusableCode<'_> {
        fn query_executable_range(&self, rip: u64) -> Result<ExecutableRange, FrontendMemoryError> {
            self.code.query_executable_range(rip)
        }

        fn read_code(&self, rip: u64, bytes: &mut [u8]) -> Result<(), FrontendMemoryError> {
            self.code.read_code(rip, bytes)
        }

        fn reuse_translation_at(&self, rip: u64) -> bool {
            rip == self.target
        }
    }

    #[test]
    fn reusable_entry_ends_fallthrough_but_not_primary_or_checked_code() {
        let bytes = [0xb8, 1, 0, 0, 0, 0x90, 0xc3];
        for (target, validation, expected_end) in [
            (0x1005, CodeValidation::None, 0x1005),
            (0x1000, CodeValidation::None, 0x1007),
            (0x1005, CodeValidation::Entry, 0x1007),
        ] {
            let source = ReusableCode {
                code: Code {
                    start: 0x1000,
                    bytes: &bytes,
                },
                target,
            };
            let decoded = decode(
                CompileRequest::new(0x1000).with_code_validation(validation),
                &source,
                &mut Vec::new(),
                Vec::new(),
            )
            .unwrap();
            assert_eq!(decoded.guest_end(), expected_end);
        }
    }

    #[test]
    fn reusable_branch_target_is_not_decoded_again() {
        let bytes = [0x75, 6, 0xb8, 1, 0, 0, 0, 0xc3, 0xb8, 2, 0, 0, 0, 0xc3];
        let source = ReusableCode {
            code: Code {
                start: 0x1000,
                bytes: &bytes,
            },
            target: 0x1008,
        };
        let decoded = decode(
            CompileRequest::new(0x1000),
            &source,
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();
        assert!(decoded.blocks.iter().all(|block| block.start() != 0x1008));
        assert_eq!(decoded.guest_end(), 0x1008);
    }

    #[test]
    fn short_straight_return_exposes_its_range() {
        let bytes = [0x48, 0x83, 0xc4, 0x28, 0xc3];
        let decoded = decode_bytes(&bytes);
        assert_eq!(
            decoded.short_return_range(),
            Some(GuestRange {
                start: 0x1000,
                end: 0x1005,
            })
        );
    }

    fn try_decode_bytes(bytes: &[u8]) -> Result<DecodedSuperBlock, BackendError> {
        let start = 0x1000;
        decode(
            CompileRequest::new(start),
            &Code { start, bytes },
            &mut Vec::new(),
            Vec::new(),
        )
    }

    fn decode_bytes(bytes: &[u8]) -> DecodedSuperBlock {
        try_decode_bytes(bytes).unwrap()
    }

    struct SparseCode<'a> {
        ranges: &'a [(u64, &'a [u8])],
    }

    impl CodeSource for SparseCode<'_> {
        fn query_executable_range(
            &self,
            guest_rip: u64,
        ) -> Result<ExecutableRange, FrontendMemoryError> {
            self.ranges
                .iter()
                .find_map(|&(start, bytes)| {
                    let end = start.checked_add(bytes.len() as u64)?;
                    (start..end)
                        .contains(&guest_rip)
                        .then_some(ExecutableRange { start, end })
                })
                .ok_or(FrontendMemoryError::Unmapped)
        }

        fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
            let read_end = guest_rip
                .checked_add(dst.len() as u64)
                .ok_or(FrontendMemoryError::Fault)?;
            let (start, bytes) = self
                .ranges
                .iter()
                .copied()
                .find(|&(start, bytes)| {
                    let end = start.saturating_add(bytes.len() as u64);
                    guest_rip >= start && read_end <= end
                })
                .ok_or(FrontendMemoryError::Fault)?;
            let offset =
                usize::try_from(guest_rip - start).map_err(|_| FrontendMemoryError::Fault)?;
            dst.copy_from_slice(&bytes[offset..offset + dst.len()]);
            Ok(())
        }
    }

    struct NativeTargetCode<'a> {
        code: SparseCode<'a>,
        native_target: u64,
    }

    impl CodeSource for NativeTargetCode<'_> {
        fn query_executable_range(
            &self,
            guest_rip: u64,
        ) -> Result<ExecutableRange, FrontendMemoryError> {
            self.code.query_executable_range(guest_rip)
        }

        fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
            self.code.read_code(guest_rip, dst)
        }

        fn classify_static_target(&self, guest_rip: u64) -> runtime::compile::StaticTarget {
            if guest_rip == self.native_target {
                runtime::compile::StaticTarget::Native
            } else {
                runtime::compile::StaticTarget::Translated
            }
        }
    }

    fn direct_jump(source: u64, target: u64) -> [u8; 5] {
        let displacement = i32::try_from(target as i64 - (source + 5) as i64).unwrap();
        let mut bytes = [0; 5];
        bytes[0] = 0xe9;
        bytes[1..].copy_from_slice(&displacement.to_le_bytes());
        bytes
    }

    #[test]
    fn short_unconditional_block_follows_far_direct_target() {
        let first = direct_jump(0x1003, 0x9000);
        let source = [
            0x90, 0x90, 0x90, first[0], first[1], first[2], first[3], first[4],
        ];
        let target = [0xc3];
        let ranges = [(0x1000, &source[..]), (0x9000, &target[..])];
        let decoded = decode(
            CompileRequest::new(0x1000).with_code_validation(CodeValidation::Entry),
            &SparseCode { ranges: &ranges },
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();

        assert_eq!(decoded.blocks.len(), 2);
        assert_eq!(
            decoded.covered_ranges(),
            &[
                GuestRange {
                    start: 0x1000,
                    end: 0x1008
                },
                GuestRange {
                    start: 0x9000,
                    end: 0x9001
                },
            ]
        );
        let version = decoded.code_version().unwrap();
        assert_eq!(version.ranges().len(), 2);
        assert_eq!(version.ranges()[0].bytes(), &source);
        assert_eq!(version.ranges()[1].bytes(), &target);
    }

    #[test]
    fn far_direct_chain_obeys_block_budget() {
        let first = direct_jump(0x1000, 0x9000);
        let second = direct_jump(0x9000, 0x11000);
        let target = [0xc3];
        let ranges = [
            (0x1000, &first[..]),
            (0x9000, &second[..]),
            (0x11000, &target[..]),
        ];
        let decoded = decode(
            CompileRequest::new(0x1000)
                .with_budget(BlockBudget {
                    instruction_limit: 8,
                    block_limit: 2,
                })
                .with_code_validation(CodeValidation::Entry),
            &SparseCode { ranges: &ranges },
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();

        assert_eq!(decoded.blocks.len(), 2);
        assert!(decoded.cut_at_budget());
    }

    #[test]
    fn far_direct_chain_has_an_independent_sparse_limit() {
        let owned = (0..10_u64)
            .map(|index| {
                let address = 0x1000 + index * 0x8000;
                let bytes = if index == 9 {
                    vec![0xc3]
                } else {
                    direct_jump(address, address + 0x8000).to_vec()
                };
                (address, bytes)
            })
            .collect::<Vec<_>>();
        let ranges = owned
            .iter()
            .map(|(address, bytes)| (*address, bytes.as_slice()))
            .collect::<Vec<_>>();
        let decoded = decode(
            CompileRequest::new(0x1000)
                .with_budget(BlockBudget {
                    instruction_limit: 32,
                    block_limit: 32,
                })
                .with_code_validation(CodeValidation::Entry),
            &SparseCode { ranges: &ranges },
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();

        assert_eq!(decoded.blocks.len(), 1 + MAX_SPARSE_DIRECT_BRANCHES);
        assert!(!decoded.cut_at_budget());
    }

    #[test]
    fn large_block_does_not_follow_far_direct_target() {
        let jump = direct_jump(0x1005, 0x9000);
        let source = [
            0x90, 0x90, 0x90, 0x90, 0x90, jump[0], jump[1], jump[2], jump[3], jump[4],
        ];
        let target = [0xc3];
        let ranges = [(0x1000, &source[..]), (0x9000, &target[..])];
        let decoded = decode(
            CompileRequest::new(0x1000).with_code_validation(CodeValidation::Entry),
            &SparseCode { ranges: &ranges },
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();

        assert_eq!(decoded.blocks.len(), 1);
    }

    #[test]
    fn far_direct_branch_does_not_decode_native_target() {
        let jump = direct_jump(0x1000, 0x9000);
        let target = [0xc3];
        let ranges = [(0x1000, &jump[..]), (0x9000, &target[..])];
        let decoded = decode(
            CompileRequest::new(0x1000).with_code_validation(CodeValidation::Entry),
            &NativeTargetCode {
                code: SparseCode { ranges: &ranges },
                native_target: 0x9000,
            },
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();

        assert_eq!(decoded.blocks.len(), 1);
    }

    #[test]
    fn immutable_code_keeps_normal_far_branch_boundary() {
        let jump = direct_jump(0x1000, 0x9000);
        let target = [0xc3];
        let ranges = [(0x1000, &jump[..]), (0x9000, &target[..])];
        let decoded = decode(
            CompileRequest::new(0x1000),
            &SparseCode { ranges: &ranges },
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();

        assert_eq!(decoded.blocks.len(), 1);
    }

    #[test]
    fn hot_decode_includes_a_nearby_backedge_before_the_primary() {
        let start = 0x1000;
        let bytes = &[
            0xff, 0xc0, // inc eax
            0x83, 0xf8, 0x0a, // cmp eax,10
            0x75, 0xf9, // jne 0x1000
            0xc3, // ret
        ];
        let decoded = decode(
            CompileRequest::new(0x1002).with_budget(BlockBudget {
                instruction_limit: 32,
                block_limit: 8,
            }),
            &Code { start, bytes },
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();

        assert_eq!(decoded.guest_start(), 0x1000);
        assert_eq!(decoded.guest_end(), 0x1008);
        assert_eq!(decoded.blocks.len(), 3);
        assert!(decoded.entrypoints.contains(0x1002));
        assert!(decoded.entrypoints.contains(0x1000));
    }

    #[test]
    fn checked_code_does_not_publish_a_loop_entry() {
        let bytes = &[
            0x31, 0xc0, // xor eax,eax
            0xff, 0xc0, // inc eax
            0x83, 0xf8, 0x0a, // cmp eax,10
            0x75, 0xf9, // jne 0x1002
            0xc3, // ret
        ];
        let decoded = decode(
            CompileRequest::new(0x1000).with_code_validation(CodeValidation::Entry),
            &Code {
                start: 0x1000,
                bytes,
            },
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();

        assert!(decoded.entrypoints.contains(0x1000));
        assert!(!decoded.entrypoints.contains(0x1002));
    }

    #[test]
    fn conditional_decode_includes_both_forward_successors() {
        let decoded = decode_bytes(&[
            0x75, 0x06, // jne 0x1008
            0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax,1
            0xc3, // ret
            0xb8, 0x02, 0x00, 0x00, 0x00, // mov eax,2
            0xc3, // ret
        ]);

        assert_eq!(decoded.instruction_count, 5);
        assert_eq!(decoded.blocks.len(), 3);
        assert!(decoded.blocks.iter().any(|block| block.start() == 0x1008));
    }

    #[test]
    fn unsupported_call_continuation_is_not_published() {
        let decoded = decode_bytes(&[
            0xe8, 0xf6, 0x0f, 0x00, 0x00, // call 0x2000
            0x62, 0xf1, 0x7c, 0x48, 0x58, 0xc0, // unsupported vaddps zmm0, zmm0, zmm0
        ]);

        assert_eq!(decoded.instruction_count, 1);
        assert_eq!(decoded.blocks.len(), 1);
        assert!(!decoded.entrypoints.contains(0x1005));
    }

    #[test]
    fn call_continuation_is_an_independent_entrypoint() {
        let decoded = decode_bytes(&[
            0xe8, 0xf6, 0x0f, 0x00, 0x00, // call 0x2000
            0x90, // nop
            0xc3, // ret
        ]);

        assert_eq!(decoded.instruction_count, 3);
        assert_eq!(decoded.blocks.len(), 2);
        assert!(decoded.entrypoints.contains(0x1005));
    }

    #[test]
    fn call_continuation_keeps_a_supported_prefix() {
        let decoded = decode_bytes(&[
            0xe8, 0xf6, 0x0f, 0x00, 0x00, // call 0x2000
            0xb0, 0x9a, // mov al,0x9a
            0x95, // xchg eax,ebp
            0xc4, 0x30, 0x89, // invalid VEX sequence
        ]);

        assert_eq!(decoded.instruction_count, 3);
        assert_eq!(decoded.blocks.len(), 2);
        assert!(decoded.entrypoints.contains(0x1005));
    }

    #[test]
    fn split_guarded_store_keeps_only_the_head_fallthrough_internal() -> Result<(), BackendError> {
        let bytes = [0x74, 0x03, 0x90, 0x89, 0x01, 0xeb, 0xfc];
        let decoded = decode(
            CompileRequest::new(0x1000).with_code_validation(CodeValidation::Entry),
            &Code {
                start: 0x1000,
                bytes: &bytes,
            },
            &mut Vec::new(),
            Vec::new(),
        )?;
        assert_eq!(decoded.blocks.len(), 4);
        let head = &decoded.blocks[1];
        let tail = &decoded.blocks[2];
        assert_eq!((head.start(), head.end()), (0x1002, 0x1003));
        assert_eq!((tail.start(), tail.end()), (0x1003, 0x1005));
        assert_eq!(head.stop(), DecodeStop::Boundary);
        assert_eq!(tail.stop(), DecodeStop::ExternalFallthrough);
        assert_eq!(decoded.blocks[3].start(), tail.end());
        Ok(())
    }

    #[test]
    fn popfq_ends_the_compilation_unit() {
        let decoded = decode_bytes(&[
            0x9d, // popfq
            0x90, // nop
            0xc3, // ret
        ]);

        assert_eq!(decoded.instruction_count, 1);
        assert_eq!(decoded.blocks.len(), 1);
        assert_eq!(decoded.blocks[0].stop(), DecodeStop::ExternalFallthrough);
    }

    #[test]
    fn invalid_bytes_end_a_compilable_prefix() {
        let decoded = decode_bytes(&[
            0xB8, 0x2A, 0x00, 0x00, 0x00, // mov eax, 42
            0x0F, 0x0C, // invalid
        ]);

        assert_eq!(decoded.instruction_count, 1);
        assert_eq!(decoded.blocks.len(), 1);
        assert_eq!(decoded.blocks[0].stop(), DecodeStop::ExternalFallthrough);
        assert_eq!(decoded.guest_end, 0x1005);
    }

    #[test]
    fn invalid_bytes_at_entry_report_guest_opcode_fault() {
        let result = try_decode_bytes(&[0x0F, 0x0C, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(matches!(
            result,
            Err(BackendError::InvalidOpcode { rip: 0x1000 })
        ));
    }

    #[test]
    fn unsupported_instruction_ends_a_compilable_prefix() {
        let decoded = decode_bytes(&[
            0xB8, 0x2A, 0x00, 0x00, 0x00, // mov eax, 42
            0x62, 0xF1, 0x7C, 0x48, 0x58, 0xC0, // unsupported vaddps zmm0, zmm0, zmm0
        ]);

        assert_eq!(decoded.instruction_count, 1);
        assert_eq!(decoded.blocks.len(), 1);
        assert_eq!(decoded.blocks[0].stop(), DecodeStop::ExternalFallthrough);
        assert_eq!(decoded.guest_end, 0x1005);
    }

    #[test]
    fn inlines_short_leaf_call_and_covers_callee_range() {
        let bytes = &[
            0xe8, 0x0b, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xc3, 0x90, 0x90, 0x90, 0x90, 0x90,
            0x90, 0x90, 0x8d, 0x47, 0x0a, 0xc3,
        ];
        let decoded = decode_bytes(bytes);

        assert_eq!(decoded.inlined_callees.len(), 1);
        assert_eq!(decoded.blocks.len(), 2);
        assert_eq!(decoded.blocks[0].inlined_call(), Some(0));
        assert!(!decoded.entrypoints.contains(0x1005));
        assert_eq!(decoded.instruction_count(), 5);
        assert_eq!(decoded.guest_start(), 0x1000);
        assert_eq!(decoded.guest_end(), 0x1014);
        assert!(
            decoded
                .covered_ranges()
                .iter()
                .any(|range| range.start == 0x1010 && range.end == 0x1014)
        );
        assert!(decoded.instruction(0x1010).is_some());
        assert!(decoded.instruction(0x1013).is_some());
    }

    #[test]
    fn skips_leaf_inlining_for_single_instruction_checked_code_and_call_next() {
        let leaf_bytes = &[
            0xe8, 0x0b, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xc3, 0x90, 0x90, 0x90, 0x90, 0x90,
            0x90, 0x90, 0x8d, 0x47, 0x0a, 0xc3,
        ];
        let single = decode(
            CompileRequest::new(0x1000).with_single_instruction(),
            &Code {
                start: 0x1000,
                bytes: leaf_bytes,
            },
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();
        assert!(single.inlined_callees.is_empty());

        let checked = decode(
            CompileRequest::new(0x1000).with_code_validation(CodeValidation::Entry),
            &Code {
                start: 0x1000,
                bytes: leaf_bytes,
            },
            &mut Vec::new(),
            Vec::new(),
        )
        .unwrap();
        assert!(checked.inlined_callees.is_empty());

        let call_next = decode_bytes(&[0xe8, 0x00, 0x00, 0x00, 0x00, 0x58, 0xc3]);
        assert!(call_next.inlined_callees.is_empty());
    }
}
