use alloc::vec::Vec;

use iced_x86::{FlowControl, Instruction, OpKind};
use runtime::code::{CodeRange, CodeVersion};
use runtime::compile::CodeSource;
use runtime::compile::{CodeValidation, CompileRequest};
use runtime::memory::GuestRange;
use x86_lifter::DecodedBlock as LiftBlock;

use crate::shared::error::BackendError;

use super::address_set::AddressSet;
use super::block::{BlockDecoder, DecodeStop, DecodedBlock};

const MAX_FORWARD_BRANCH_DISTANCE: u64 = 16 * 1024;

pub(in crate::compile) struct DecodedSuperBlock {
    blocks: Vec<DecodedBlock>,
    instructions: Vec<Instruction>,
    entrypoints: AddressSet,
    guest_start: u64,
    guest_end: u64,
    instruction_count: usize,
    covered_ranges: Vec<GuestRange>,
    cut_at_budget: bool,
}

impl DecodedSuperBlock {
    pub(in crate::compile) fn lift_blocks(&self) -> Vec<LiftBlock<'_>> {
        self.blocks
            .iter()
            .map(|block| {
                LiftBlock::new(
                    block.instructions(&self.instructions),
                    self.entrypoints.contains(block.start()),
                )
            })
            .collect()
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

    pub(in crate::compile) fn covered_ranges(&self) -> &[GuestRange] {
        &self.covered_ranges
    }

    pub(in crate::compile) fn code_version(&self) -> Option<CodeVersion> {
        let ranges = self
            .blocks
            .iter()
            .map(|block| {
                block
                    .code()
                    .map(|bytes| CodeRange::new(block.start(), bytes.to_vec().into_boxed_slice()))
            })
            .collect::<Option<Vec<_>>>()?;
        Some(CodeVersion::new(ranges.into_boxed_slice()))
    }

    pub(in crate::compile) fn cut_at_budget(&self) -> bool {
        self.cut_at_budget
    }

    pub(in crate::compile) fn into_instructions(self) -> Vec<Instruction> {
        self.instructions
    }

    pub(in crate::compile) fn instruction(&self, guest_rip: u64) -> Option<&Instruction> {
        let index = self
            .blocks
            .partition_point(|block| block.start() <= guest_rip)
            .checked_sub(1)?;
        let block = &self.blocks[index];
        (guest_rip < block.end()).then(|| block.instruction(&self.instructions, guest_rip))?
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

pub(in crate::compile) fn decode(
    request: CompileRequest,
    source: &dyn CodeSource,
    window: &mut Vec<u8>,
    instructions: Vec<Instruction>,
) -> Result<DecodedSuperBlock, BackendError> {
    SuperBlockDecoder::new(request, source, window, instructions).decode()
}

struct SuperBlockDecoder<'source, 'buffer> {
    request: CompileRequest,
    block_decoder: BlockDecoder<'source, 'buffer>,
    blocks: Vec<DecodedBlock>,
    instructions: Vec<Instruction>,
    pending: AddressSet,
    rejected: AddressSet,
    entrypoints: AddressSet,
    call_returns: AddressSet,
    instruction_limit: usize,
    block_limit: usize,
    instruction_count: usize,
    cut_at_budget: bool,
}

impl<'source, 'buffer> SuperBlockDecoder<'source, 'buffer> {
    fn new(
        request: CompileRequest,
        source: &'source dyn CodeSource,
        window: &'buffer mut Vec<u8>,
        mut instructions: Vec<Instruction>,
    ) -> Self {
        instructions.clear();
        let instruction_limit = if request.single_instruction {
            1
        } else {
            usize::from(request.instruction_limit.max(1))
        };
        let validate_code = request.code_validation == CodeValidation::Entry;
        let block_limit = if request.single_instruction || validate_code {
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
            pending,
            rejected: AddressSet::new(),
            entrypoints,
            call_returns: AddressSet::new(),
            instruction_limit,
            block_limit,
            instruction_count: 0,
            cut_at_budget: false,
        }
    }

    fn decode(mut self) -> Result<DecodedSuperBlock, BackendError> {
        while let Some(guest_rip) = self.pending.pop_first() {
            if self.has_block(guest_rip) || self.rejected.contains(guest_rip) {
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
            let decoded = self.block_decoder.decode(
                guest_rip,
                remaining,
                next_boundary,
                self.request.code_validation == CodeValidation::Entry,
                &mut self.instructions,
            );
            let block = match decoded {
                Ok(block) => block,
                Err(error) if guest_rip != self.request.guest_rip => {
                    self.instructions.truncate(instruction_start);
                    self.reject(guest_rip);
                    continue;
                }
                Err(error) => return Err(error),
            };
            if !block.is_supported(&self.instructions) && guest_rip != self.request.guest_rip {
                self.instructions.truncate(instruction_start);
                self.reject(guest_rip);
                continue;
            }

            self.instruction_count += block.instructions(&self.instructions).len();
            if self.call_returns.contains(guest_rip) {
                self.entrypoints.insert(guest_rip);
            }
            let index = self.insert(block);
            if self.blocks[index].stop() == DecodeStop::Budget {
                self.cut_at_budget = true;
            } else if !self.request.single_instruction
                && self.request.code_validation == CodeValidation::None
            {
                self.discover_successors(index);
            }
        }

        if self.blocks.is_empty() {
            return Err(BackendError::EmptyBlock);
        }
        if !self.pending.is_empty() {
            self.cut_at_budget = true;
        }
        self.blocks.sort_unstable_by_key(DecodedBlock::start);
        let covered_ranges = covered_ranges(&self.blocks);
        if self
            .blocks
            .first()
            .is_none_or(|block| block.start() != self.request.guest_rip)
        {
            return Err(BackendError::EmptyBlock);
        }
        let guest_end = self
            .blocks
            .iter()
            .map(DecodedBlock::end)
            .max()
            .ok_or(BackendError::EmptyBlock)?;
        Ok(DecodedSuperBlock {
            blocks: self.blocks,
            instructions: self.instructions,
            entrypoints: self.entrypoints,
            guest_start: self.request.guest_rip,
            guest_end,
            instruction_count: self.instruction_count,
            covered_ranges,
            cut_at_budget: self.cut_at_budget,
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
            Some(block) => {
                if self.call_returns.contains(guest_rip) {
                    self.entrypoints.insert(guest_rip);
                }
                self.blocks.insert(index + 1, block);
            }
            None => self.reject(guest_rip),
        }
        true
    }

    fn discover_successors(&mut self, index: usize) {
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
                    // Keep cold compilation on one linear path. A taken target
                    // already covered by that path is split into an internal block.
                    self.add_successor(next_ip, next_ip);
                    self.split_covered_target(next_ip, last.near_branch_target());
                }
                FlowControl::UnconditionalBranch if is_near_branch(last.op0_kind()) => {
                    self.add_successor(next_ip, last.near_branch_target());
                }
                FlowControl::Call | FlowControl::IndirectCall => self.record_call_return(next_ip),
                _ => {}
            },
        }
    }

    fn add_successor(&mut self, source_end: u64, target: u64) {
        if !self.accepts_successor(source_end, target) {
            return;
        }
        if self.has_block(target) || self.pending.contains(target) {
            return;
        }
        if self.instruction_count >= self.instruction_limit {
            self.cut_at_budget = true;
            return;
        }
        self.pending.insert(target);
    }

    fn split_covered_target(&mut self, source_end: u64, target: u64) {
        if !self.accepts_successor(source_end, target) {
            return;
        }
        if self.call_returns.contains(target) {
            self.add_successor(source_end, target);
            return;
        }
        if self.blocks.iter().any(|block| block.contains(target)) {
            self.pending.insert(target);
        }
    }

    fn record_call_return(&mut self, target: u64) {
        self.call_returns.insert(target);
        self.add_successor(target, target);
    }

    fn accepts_successor(&self, source_end: u64, target: u64) -> bool {
        target >= self.request.guest_rip
            && target <= source_end.saturating_add(MAX_FORWARD_BRANCH_DISTANCE)
            && !self.rejected.contains(target)
    }

    fn reject(&mut self, guest_rip: u64) {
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
    use runtime::memory::{ExecutableRange, FrontendMemoryError};

    use super::*;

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
    fn call_continuation_is_compiled_as_an_entry_root() {
        let decoded = decode_bytes(&[
            0xe8, 0xf6, 0x0f, 0x00, 0x00, // call 0x2000
            0x90, // nop
            0xc3, // ret
        ]);

        assert_eq!(decoded.instruction_count, 3);
        assert!(decoded.blocks.iter().any(|block| block.start() == 0x1005));
        assert!(decoded.entrypoints.contains(0x1005));
    }

    #[test]
    fn call_return_is_decoded_when_reached_by_another_edge() {
        let decoded = decode_bytes(&[
            0x75, 0x05, // jne 0x1007
            0xe8, 0xf9, 0x0f, 0x00, 0x00, // call 0x2000
            0xc3, // ret
        ]);

        assert_eq!(decoded.instruction_count, 3);
        assert!(decoded.blocks.iter().any(|block| block.start() == 0x1007));
        assert!(decoded.entrypoints.contains(0x1007));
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
