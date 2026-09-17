use alloc::vec::Vec;

use iced_x86::{EncodingKind, FlowControl, Instruction, OpKind};
use runtime::code::{CodeRange, CodeVersion};
use runtime::compile::{CodeSource, CodeValidation, CompileRequest, MemoryOrderOverride};
use runtime::frontend::GuestMode;
use runtime::memory::GuestRange;
use x86_lifter::{BlockEntry, DecodedBlock as LiftBlock};

use crate::shared::error::BackendError;

use super::address_set::AddressSet;
use super::block::{BlockDecoder, DecodeStop, DecodedBlock};

const MAX_FORWARD_BRANCH_DISTANCE: u64 = 16 * 1024;
const MAX_BACKEDGE_DISTANCE: u64 = 128;
// Protected writable code commonly chains tiny blocks with far direct jumps. Bound
// that linear expansion separately so ordinary CFG discovery keeps its locality.
const MAX_SPARSE_DIRECT_BRANCHES: usize = 8;
const MAX_SPARSE_DIRECT_SOURCE_INSTRUCTIONS: usize = 4;

pub(in crate::compile) struct DecodedSuperBlock {
    blocks: Vec<DecodedBlock>,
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
}

impl DecodedSuperBlock {
    pub(in crate::compile) fn lift_blocks<'a>(
        &'a self,
        memory_orders: &'a [aarch64_ir::MemoryOrder],
    ) -> Vec<LiftBlock<'a>> {
        self.blocks
            .iter()
            .map(|block| {
                let entry = if block.start() == self.primary {
                    BlockEntry::Primary
                } else if self.entrypoints.contains(block.start()) {
                    BlockEntry::Alternate
                } else {
                    BlockEntry::Internal
                };
                LiftBlock::with_memory_orders(
                    block.instructions(&self.instructions),
                    block.memory_orders(memory_orders),
                    entry,
                )
            })
            .collect()
    }

    pub(in crate::compile) fn fill_memory_orders(
        &self,
        source: &dyn CodeSource,
        inherited: aarch64_ir::MemoryOrder,
        vector: aarch64_ir::MemoryOrder,
        ordered: aarch64_ir::MemoryOrder,
        orders: &mut Vec<aarch64_ir::MemoryOrder>,
    ) {
        orders.clear();
        let has_overrides = source.has_memory_order_overrides();
        if !has_overrides && inherited == vector {
            orders.resize(self.instructions.len(), inherited);
            return;
        }
        orders.extend(self.instructions.iter().map(|instruction| {
            let inherited = if inherited != vector && has_vector_operands(instruction) {
                vector
            } else {
                inherited
            };
            if has_overrides {
                resolve_memory_order(
                    source.memory_order_override(instruction.ip()),
                    inherited,
                    ordered,
                )
            } else {
                inherited
            }
        }));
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

    pub(in crate::compile) fn short_return_range(&self) -> Option<GuestRange> {
        let block = self.blocks.first()?;
        if self.blocks.len() != 1 || block.start() != self.primary {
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
        let index = self
            .blocks
            .partition_point(|block| block.start() <= guest_rip)
            .checked_sub(1)?;
        let block = &self.blocks[index];
        (guest_rip < block.end()).then(|| block.instruction(&self.instructions, guest_rip))?
    }

    pub(in crate::compile) fn remove_failed_block(&mut self, guest_rip: u64) -> bool {
        let Some(index) = self.blocks.iter().position(|block| {
            block.start() != self.primary && guest_rip >= block.start() && guest_rip < block.end()
        }) else {
            return false;
        };
        let block = self.blocks.remove(index);
        self.entrypoints.remove(block.start());
        self.instruction_count = self
            .blocks
            .iter()
            .map(|block| block.instructions(&self.instructions).len())
            .sum();
        self.covered_ranges = covered_ranges(&self.blocks);
        self.guest_start = self
            .blocks
            .first()
            .map(DecodedBlock::start)
            .unwrap_or(self.primary);
        self.guest_end = self
            .blocks
            .iter()
            .map(DecodedBlock::end)
            .max()
            .unwrap_or(self.primary);
        true
    }

    pub(in crate::compile) fn next_ip(&self, guest_rip: Option<u64>) -> Option<u64> {
        guest_rip
            .and_then(|guest_rip| self.instruction(guest_rip))
            .map(Instruction::next_ip)
    }

    pub(in crate::compile) fn flow_control(&self, guest_rip: Option<u64>) -> FlowControl {
        guest_rip
            .and_then(|guest_rip| self.instruction(guest_rip))
            .map_or(FlowControl::Next, Instruction::flow_control)
    }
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
    source: &dyn CodeSource,
    window: &mut Vec<u8>,
    instructions: &mut Vec<Instruction>,
    code: &mut Vec<u8>,
) -> Result<DecodedSuperBlock, BackendError> {
    SuperBlockDecoder::new(request, source, window, instructions, code).decode()
}

#[cfg(test)]
fn decode(
    request: CompileRequest,
    source: &dyn CodeSource,
    window: &mut Vec<u8>,
    mut instructions: Vec<Instruction>,
) -> Result<DecodedSuperBlock, BackendError> {
    decode_into(request, source, window, &mut instructions, &mut Vec::new())
}

struct SuperBlockDecoder<'source, 'buffer, 'instructions, 'code> {
    request: CompileRequest,
    block_decoder: BlockDecoder<'source, 'buffer>,
    blocks: Vec<DecodedBlock>,
    instructions: &'instructions mut Vec<Instruction>,
    code: &'code mut Vec<u8>,
    pending: AddressSet,
    rejected: AddressSet,
    entrypoints: AddressSet,
    instruction_limit: usize,
    block_limit: usize,
    instruction_count: usize,
    sparse_direct_branches: usize,
    cut_at_budget: bool,
}

impl<'source, 'buffer, 'instructions, 'code>
    SuperBlockDecoder<'source, 'buffer, 'instructions, 'code>
{
    fn new(
        request: CompileRequest,
        source: &'source dyn CodeSource,
        window: &'buffer mut Vec<u8>,
        instructions: &'instructions mut Vec<Instruction>,
        code: &'code mut Vec<u8>,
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
        Self {
            request,
            block_decoder: BlockDecoder::new(source, request.guest_mode, window),
            blocks: Vec::new(),
            instructions,
            code,
            pending,
            rejected: AddressSet::new(),
            entrypoints,
            instruction_limit,
            block_limit,
            instruction_count: 0,
            sparse_direct_branches: 0,
            cut_at_budget: false,
        }
    }

    fn decode(mut self) -> Result<DecodedSuperBlock, BackendError> {
        while let Some(guest_rip) = self.pending.pop_first() {
            if self.has_block(guest_rip) || self.rejected.contains(guest_rip) {
                continue;
            }
            if guest_rip != self.request.guest_rip
                && self.request.code_validation == CodeValidation::None
                && self.block_decoder.reuse_translation_at(guest_rip)
            {
                self.reject(guest_rip);
                continue;
            }
            if self.split_block(guest_rip) {
                continue;
            }
            if self.blocks.len() >= self.block_limit
                || self.instruction_count >= self.instruction_limit
            {
                self.cut_at_budget = true;
                break;
            }

            let remaining = self.instruction_limit - self.instruction_count;
            let next_boundary = self.next_boundary(guest_rip);
            let instruction_start = self.instructions.len();
            let code_start = self.code.len();
            let decoded = self.block_decoder.decode(
                guest_rip,
                remaining,
                next_boundary,
                self.request.code_validation == CodeValidation::Entry,
                &mut self.instructions,
                self.code,
            );
            let block = match decoded {
                Ok(block) => block,
                Err(error) if guest_rip != self.request.guest_rip => {
                    self.instructions.truncate(instruction_start);
                    self.code.truncate(code_start);
                    self.reject(guest_rip);
                    continue;
                }
                Err(error) => return Err(error),
            };
            if !block.is_supported(
                &self.instructions,
                crate::compile::guest_mode(self.request.guest_mode),
            ) && guest_rip != self.request.guest_rip
            {
                self.instructions.truncate(instruction_start);
                self.code.truncate(code_start);
                self.reject(guest_rip);
                continue;
            }

            self.instruction_count += block.instructions(&self.instructions).len();
            let index = self.insert(block);
            if self.blocks[index].stop() == DecodeStop::Budget {
                self.cut_at_budget = true;
            } else if !self.request.single_instruction {
                self.discover_successors(
                    index,
                    self.request.code_validation == CodeValidation::None,
                );
            }
        }

        if self.blocks.is_empty() {
            return Err(BackendError::EmptyBlock);
        }
        if !self.pending.is_empty() {
            self.cut_at_budget = true;
        }
        self.blocks.sort_unstable_by_key(DecodedBlock::start);
        if self.request.code_validation == CodeValidation::None {
            for block in &self.blocks {
                let Some(last) = block.instructions(&self.instructions).last() else {
                    continue;
                };
                let target = last.near_branch_target();
                if last.flow_control() == FlowControl::ConditionalBranch
                    && target < last.next_ip()
                    && self.blocks.iter().any(|block| block.start() == target)
                    && !self.instructions.iter().any(|instruction| {
                        instruction.ip() < target && instruction.encoding() != EncodingKind::Legacy
                    })
                {
                    // A separate entry must not discard a preceding VEX value's
                    // known high-half state on the original loop path.
                    self.entrypoints.insert(target);
                }
            }
        }
        let covered_ranges = covered_ranges(&self.blocks);
        if !self
            .blocks
            .iter()
            .any(|block| block.start() == self.request.guest_rip)
        {
            return Err(BackendError::EmptyBlock);
        }
        let guest_start = self
            .blocks
            .first()
            .map(DecodedBlock::start)
            .ok_or(BackendError::EmptyBlock)?;
        let guest_end = self
            .blocks
            .iter()
            .map(DecodedBlock::end)
            .max()
            .ok_or(BackendError::EmptyBlock)?;
        Ok(DecodedSuperBlock {
            blocks: self.blocks,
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
        })
    }

    fn insert(&mut self, block: DecodedBlock) -> usize {
        let start = block.start();
        let index = self
            .blocks
            .binary_search_by_key(&start, DecodedBlock::start)
            .unwrap_or_else(|index| index);
        self.blocks.insert(index, block);
        index
    }

    fn has_block(&self, guest_rip: u64) -> bool {
        self.blocks
            .binary_search_by_key(&guest_rip, DecodedBlock::start)
            .is_ok()
    }

    fn next_boundary(&self, guest_rip: u64) -> u64 {
        let pending = self.pending.first().filter(|&target| target > guest_rip);
        let index = self
            .blocks
            .partition_point(|block| block.start() <= guest_rip);
        let decoded = self.blocks.get(index).map(DecodedBlock::start);
        pending.into_iter().chain(decoded).min().unwrap_or(u64::MAX)
    }

    fn split_block(&mut self, guest_rip: u64) -> bool {
        let Some(index) = self
            .blocks
            .partition_point(|block| block.start() < guest_rip)
            .checked_sub(1)
        else {
            return false;
        };
        if !self.blocks[index].contains(guest_rip) {
            return false;
        }
        match self.blocks[index].split(&self.instructions, guest_rip) {
            Some(block) => self.blocks.insert(index + 1, block),
            None => self.reject(guest_rip),
        }
        true
    }

    fn discover_successors(&mut self, index: usize, allow_entrypoint_successors: bool) {
        let block = &self.blocks[index];
        let last = block
            .instructions(&self.instructions)
            .last()
            .cloned()
            .unwrap_or_else(|| unreachable!("decoded blocks are non-empty"));
        let stop = block.stop();
        let next_ip = last.next_ip();

        match stop {
            DecodeStop::Boundary => self.add_successor(next_ip, next_ip),
            DecodeStop::Budget => self.cut_at_budget = true,
            DecodeStop::ExternalFallthrough | DecodeStop::EndOfRange => {}
            DecodeStop::Control => match last.flow_control() {
                FlowControl::ConditionalBranch => {
                    self.add_successor(next_ip, next_ip);
                    let target = last.near_branch_target();
                    self.add_successor(next_ip, target);
                }
                FlowControl::UnconditionalBranch if is_near_branch(last.op0_kind()) => {
                    let source_instructions = block.instructions(&self.instructions).len();
                    self.add_direct_successor(
                        next_ip,
                        last.near_branch_target(),
                        source_instructions,
                    );
                }
                FlowControl::Call if allow_entrypoint_successors => {
                    self.add_entrypoint_successor(next_ip);
                }
                FlowControl::IndirectCall if allow_entrypoint_successors => {
                    if !self
                        .block_decoder
                        .has_overlapping_indirect_call_thunks(next_ip)
                    {
                        self.add_entrypoint_successor(next_ip);
                    }
                }
                _ => {}
            },
        }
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

fn covered_ranges(blocks: &[DecodedBlock]) -> Vec<GuestRange> {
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
        decoded.fill_memory_orders(
            &Code {
                start: 0x1000,
                bytes: &bytes,
            },
            aarch64_ir::MemoryOrder::Barriered,
            aarch64_ir::MemoryOrder::Barriered,
            aarch64_ir::MemoryOrder::AcqRel,
            &mut orders,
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
}
