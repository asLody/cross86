use alloc::vec::Vec;
use core::ops::Range;

use aarch64_ir::MemoryOrder;
use iced_x86::{
    Code, Decoder, DecoderError, DecoderOptions, EncodingKind, FlowControl, Instruction,
    InstructionInfoFactory, OpAccess,
};
use runtime::compile::CodeSource;
use runtime::frontend::GuestMode;
use runtime::memory::{FrontendMemoryError, GuestRange};

use crate::config::HostFeatures;
use crate::shared::error::BackendError;

const MAX_INSTRUCTION_BYTES: usize = 15;
const MAX_BLOCK_BYTES: usize = 4096;
const INITIAL_DECODE_BYTES: usize = 64;
const WINDOW_PREFETCH_BYTES: usize = 256;
const OVERLAPPING_CALL_PROBE_BYTES: usize = 64;
const OVERLAPPING_CALL_MAX_STRIDE: usize = 16;
const LEAF_INLINE_PROBE_BYTES: usize = 144;
const MAX_LEAF_DECODE_INSTRUCTIONS: usize = 28;
const MAX_BRANCHING_LEAF_INSTRUCTIONS: usize = 12;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum DecodeStop {
    Control,
    Boundary,
    ExternalFallthrough,
    Budget,
    EndOfRange,
}

const NO_INLINED_CALL: u32 = u32::MAX;

pub(super) struct DecodedBlock {
    instructions: Range<usize>,
    start: u64,
    end: u64,
    code: Option<Range<usize>>,
    inlined_call: u32,
    stop: DecodeStop,
    supported: bool,
}

impl DecodedBlock {
    pub(super) const fn start(&self) -> u64 {
        self.start
    }

    pub(super) const fn end(&self) -> u64 {
        self.end
    }

    pub(super) fn stop(&self) -> DecodeStop {
        self.stop
    }

    pub(super) const fn inlined_call(&self) -> Option<usize> {
        if self.inlined_call == NO_INLINED_CALL {
            None
        } else {
            Some(self.inlined_call as usize)
        }
    }

    pub(super) fn set_inlined_call(&mut self, callee: Option<usize>) {
        self.inlined_call = callee
            .and_then(|index| u32::try_from(index).ok())
            .unwrap_or(NO_INLINED_CALL);
    }

    pub(super) fn code<'a>(&self, arena: &'a [u8]) -> Option<&'a [u8]> {
        arena.get(self.code.clone()?)
    }

    pub(super) fn instructions<'a>(&self, arena: &'a [Instruction]) -> &'a [Instruction] {
        &arena[self.instructions.clone()]
    }

    pub(super) fn instruction_range(&self) -> Range<usize> {
        self.instructions.clone()
    }

    pub(super) fn memory_orders<'a>(&self, arena: &'a [MemoryOrder]) -> &'a [MemoryOrder] {
        &arena[self.instructions.clone()]
    }

    pub(super) fn contains(&self, guest_rip: u64) -> bool {
        guest_rip > self.start && guest_rip < self.end
    }

    pub(super) fn instruction<'a>(
        &self,
        instructions: &'a [Instruction],
        guest_rip: u64,
    ) -> Option<&'a Instruction> {
        let slice = self.instructions(instructions);
        if let Some(last) = slice.last()
            && last.ip() == guest_rip
        {
            return Some(last);
        }
        slice
            .binary_search_by_key(&guest_rip, Instruction::ip)
            .ok()
            .map(|index| &slice[index])
    }

    pub(super) const fn is_supported(&self) -> bool {
        self.supported
    }

    pub(super) fn split(&mut self, instructions: &[Instruction], guest_rip: u64) -> Option<Self> {
        let index = self
            .instructions(instructions)
            .binary_search_by_key(&guest_rip, Instruction::ip)
            .ok()?;
        if index == 0 {
            return None;
        }
        let instruction_start = self.instructions.start + index;
        let instructions = instruction_start..self.instructions.end;
        self.instructions.end = instruction_start;
        let end = self.end;
        self.end = guest_rip;
        let stop = self.stop;
        self.stop = DecodeStop::Boundary;
        let code = self.code.as_mut().map(|code| {
            let offset = usize::try_from(guest_rip - self.start)
                .unwrap_or_else(|_| unreachable!("decoded block offsets fit usize"));
            let split = code.start + offset;
            let tail = split..code.end;
            code.end = split;
            tail
        });
        let inlined_call = core::mem::replace(&mut self.inlined_call, NO_INLINED_CALL);
        Some(Self {
            instructions,
            start: guest_rip,
            end,
            stop,
            code,
            inlined_call,
            supported: true,
        })
    }
}

pub(super) struct PartialBlock {
    pub(super) guest_rip: u64,
    pub(super) insert_idx: usize,
    pub(super) range: GuestRange,
    pub(super) instruction_limit: usize,
    pub(super) next_boundary: u64,
    pub(super) validate_code: bool,
    pub(super) instruction_start: usize,
    pub(super) code_start: Option<usize>,
    pub(super) decode_rip: u64,
    pub(super) chunk_budget: usize,
    pub(super) byte_budget: usize,
    pub(super) available: usize,
    pub(super) decoder_has_more: bool,
    pub(super) first_supported: bool,
    pub(super) min_non_legacy_ip: u64,
}

impl PartialBlock {
    pub(super) fn next_required(&self) -> Option<(usize, usize)> {
        let consumed = usize::try_from(self.decode_rip - self.guest_rip).ok()?;
        if consumed >= self.byte_budget {
            return None;
        }
        let budget = (self.byte_budget - consumed).min(self.chunk_budget);
        let remaining = self.available - consumed;
        let byte_count =
            remaining.min(budget.saturating_add(MAX_INSTRUCTION_BYTES.saturating_sub(1)));
        Some((budget, byte_count))
    }
}

pub(super) enum BlockStep {
    Complete {
        block: DecodedBlock,
        min_non_legacy_ip: u64,
    },
    NeedWindow {
        partial: PartialBlock,
        required: usize,
    },
}

pub(super) struct BlockDecoder<'source> {
    source: &'source dyn CodeSource,
    mode: aarch64_ir::GuestMode,
    bitness: u32,
    features: HostFeatures,
    cached_range: Option<GuestRange>,
}

impl<'source> BlockDecoder<'source> {
    pub(super) fn new(
        source: &'source dyn CodeSource,
        mode: GuestMode,
        features: HostFeatures,
    ) -> Self {
        let bitness = match mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        };
        Self {
            source,
            mode: crate::compile::guest_mode(mode),
            bitness,
            features,
            cached_range: None,
        }
    }

    pub(super) const fn bitness(&self) -> u32 {
        self.bitness
    }

    fn decode_instruction(
        &self,
        decoder: &mut Decoder<'_>,
        bytes: &[u8],
    ) -> Result<Instruction, BackendError> {
        let mut instruction = decode_instruction(decoder, bytes, self.bitness)?;
        if !self.features.allows_instruction(instruction.mnemonic()) {
            instruction.set_code(Code::Ud0);
        }
        Ok(instruction)
    }

    pub(super) const fn cached_range(&self) -> Option<GuestRange> {
        self.cached_range
    }

    fn query_range(&mut self, guest_rip: u64) -> Result<GuestRange, BackendError> {
        if let Some(range) = self.cached_range
            && range.contains(guest_rip)
        {
            return Ok(range);
        }
        let range = self
            .source
            .query_executable_range(guest_rip)
            .map_err(|error| BackendError::Frontend {
                rip: guest_rip,
                error,
            })?;
        if !range.contains(guest_rip) || range.end <= range.start {
            return Err(BackendError::ExecutableRange {
                rip: guest_rip,
                start: range.start,
                end: range.end,
            });
        }
        let range = GuestRange {
            start: range.start,
            end: range.end,
        };
        self.cached_range = Some(range);
        Ok(range)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn start_block(
        &mut self,
        guest_rip: u64,
        insert_idx: usize,
        instruction_limit: usize,
        next_boundary: u64,
        validate_code: bool,
        instruction_start: usize,
        code_len: usize,
    ) -> Result<PartialBlock, BackendError> {
        let range = self.query_range(guest_rip)?;
        let available = usize::try_from(range.end - guest_rip).unwrap_or(usize::MAX);
        let requested = instruction_limit
            .saturating_mul(MAX_INSTRUCTION_BYTES)
            .min(MAX_BLOCK_BYTES);
        let byte_budget = available.min(requested);
        Ok(PartialBlock {
            guest_rip,
            insert_idx,
            range,
            instruction_limit,
            next_boundary,
            validate_code,
            instruction_start,
            code_start: (validate_code || self.source.retain_source_version()).then_some(code_len),
            decode_rip: guest_rip,
            chunk_budget: INITIAL_DECODE_BYTES,
            byte_budget,
            available,
            decoder_has_more: false,
            first_supported: true,
            min_non_legacy_ip: u64::MAX,
        })
    }

    pub(super) fn decode_in_window(
        &self,
        mut state: PartialBlock,
        window: &[u8],
        window_start: u64,
        decoder: &mut Decoder<'_>,
        instructions: &mut Vec<Instruction>,
        code: &mut Vec<u8>,
    ) -> Result<BlockStep, BackendError> {
        let mut stop = None;
        let window_end = window_start.saturating_add(window.len() as u64);

        while stop.is_none()
            && instructions.len() - state.instruction_start < state.instruction_limit
        {
            let consumed = usize::try_from(state.decode_rip - state.guest_rip)
                .map_err(|_| BackendError::CodeTooLarge)?;
            if consumed >= state.byte_budget {
                stop = Some(if state.byte_budget < state.available {
                    DecodeStop::Budget
                } else {
                    DecodeStop::EndOfRange
                });
                break;
            }

            let budget = (state.byte_budget - consumed).min(state.chunk_budget);
            let remaining = state.available - consumed;
            let byte_count =
                remaining.min(budget.saturating_add(MAX_INSTRUCTION_BYTES.saturating_sub(1)));
            let required_end = state
                .decode_rip
                .checked_add(byte_count as u64)
                .ok_or(BackendError::CodeTooLarge)?;
            if state.decode_rip < window_start || required_end > window_end {
                return Ok(BlockStep::NeedWindow {
                    partial: state,
                    required: byte_count,
                });
            }

            let offset = usize::try_from(state.decode_rip - window_start)
                .map_err(|_| BackendError::CodeTooLarge)?;
            let chunk_limit = offset.saturating_add(budget);
            decoder
                .set_position(offset)
                .map_err(|_| BackendError::CodeTooLarge)?;
            decoder.set_ip(state.decode_rip);

            let reuse_start = if instructions.len() == state.instruction_start {
                state.decode_rip.saturating_add(1)
            } else {
                state.decode_rip
            };
            let check_reuse = !state.validate_code
                && self.source.may_reuse_translation_in(
                    reuse_start,
                    state.decode_rip.saturating_add(budget as u64),
                );

            let mut checked_line = u64::MAX;
            let mut line_has_reuse = false;

            while decoder.can_decode()
                && decoder.position() < chunk_limit
                && instructions.len() - state.instruction_start < state.instruction_limit
            {
                if instructions.len() != state.instruction_start
                    && decoder.ip() >= state.next_boundary
                {
                    stop = Some(DecodeStop::Boundary);
                    break;
                }
                if check_reuse && instructions.len() != state.instruction_start {
                    let ip = decoder.ip();
                    let line = ip >> 6;
                    if line != checked_line {
                        checked_line = line;
                        line_has_reuse = match ip.checked_add(64 - (ip & 63)) {
                            Some(end) => self.source.may_reuse_translation_in(ip, end),
                            None => true,
                        };
                    }
                    if line_has_reuse && self.source.reuse_translation_at(ip) {
                        stop = Some(DecodeStop::ExternalFallthrough);
                        break;
                    }
                }

                let instruction_offset = decoder.position();
                let candidate = self.decode_instruction(decoder, window);
                let (instruction, info, spanning) = match candidate {
                    Ok(instruction) => {
                        let info = x86_lifter::classify_decode(self.mode, &instruction);
                        if !info.supported && instructions.len() != state.instruction_start {
                            stop = Some(DecodeStop::ExternalFallthrough);
                            break;
                        }
                        (instruction, info, None)
                    }
                    Err(error) => {
                        if instructions.len() != state.instruction_start {
                            stop = Some(DecodeStop::ExternalFallthrough);
                            break;
                        }
                        match error {
                            BackendError::Decode {
                                rip,
                                error: DecoderError::NoMoreBytes,
                            } => {
                                let (instruction, bytes) =
                                    self.decode_spanning_instruction(rip, state.range.end)?;
                                let info = x86_lifter::classify_decode(self.mode, &instruction);
                                (instruction, info, Some(bytes))
                            }
                            error => return Err(error),
                        }
                    }
                };
                if instruction.next_ip() > state.next_boundary {
                    stop = Some(DecodeStop::Boundary);
                    break;
                }
                if instructions.len() != state.instruction_start && info.starts_block {
                    stop = Some(DecodeStop::ExternalFallthrough);
                    break;
                }

                let control =
                    instruction.flow_control() != FlowControl::Next && !info.is_next_ip_branch;
                let semantic = info.ends_block;
                if state.code_start.is_some() {
                    code.extend_from_slice(match &spanning {
                        Some(bytes) => &bytes[..instruction.len()],
                        None => &window[instruction_offset..decoder.position()],
                    });
                }
                let writes_memory = state.validate_code && writes_memory(&instruction);
                if instructions.len() == state.instruction_start {
                    state.first_supported = info.supported;
                }
                if instruction.encoding() != EncodingKind::Legacy {
                    state.min_non_legacy_ip = state.min_non_legacy_ip.min(instruction.ip());
                }
                instructions.push(instruction);
                if control || semantic || writes_memory {
                    stop = Some(if control {
                        DecodeStop::Control
                    } else {
                        DecodeStop::ExternalFallthrough
                    });
                    break;
                }
                if spanning.is_some() {
                    stop = Some(DecodeStop::EndOfRange);
                    break;
                }
            }

            state.decode_rip = decoder.ip();
            state.decoder_has_more = decoder.can_decode() || state.decode_rip < state.range.end;
            state.chunk_budget = state.chunk_budget.saturating_mul(2);
        }

        if instructions.len() == state.instruction_start {
            return Err(BackendError::EmptyBlock);
        }
        let stop = stop.unwrap_or_else(|| {
            if instructions.len() - state.instruction_start == state.instruction_limit
                && state.decoder_has_more
            {
                DecodeStop::Budget
            } else {
                DecodeStop::EndOfRange
            }
        });

        Ok(BlockStep::Complete {
            block: DecodedBlock {
                instructions: state.instruction_start..instructions.len(),
                start: state.guest_rip,
                end: instructions
                    .last()
                    .map(Instruction::next_ip)
                    .unwrap_or_else(|| unreachable!("decoded blocks are non-empty")),
                stop,
                code: state.code_start.map(|start| start..code.len()),
                inlined_call: NO_INLINED_CALL,
                supported: state.first_supported,
            },
            min_non_legacy_ip: state.min_non_legacy_ip,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_leaf_candidate(
        &self,
        target: u64,
        range_end: u64,
        max_instructions: usize,
        expected_return_ty: aarch64_ir::Type,
        instructions: &mut Vec<Instruction>,
        window: &[u8],
        window_start: u64,
        window_decoder: Option<&mut Decoder<'_>>,
    ) -> Option<(Range<usize>, u64, u64)> {
        let limit = max_instructions.min(MAX_LEAF_DECODE_INSTRUCTIONS);
        if limit < 2 || target >= range_end {
            return None;
        }
        let available = usize::try_from(range_end - target)
            .unwrap_or(usize::MAX)
            .min(LEAF_INLINE_PROBE_BYTES);
        if available < 2 {
            return None;
        }
        if let Some(decoder) = window_decoder
            && let Some(offset) = target
                .checked_sub(window_start)
                .and_then(|offset| usize::try_from(offset).ok())
                .filter(|&offset| offset.saturating_add(available) <= window.len())
        {
            return self.decode_leaf_with_decoder(
                decoder,
                window,
                offset,
                offset + available,
                target,
                range_end,
                limit,
                expected_return_ty,
                instructions,
            );
        }

        let mut stack_buf = [0_u8; LEAF_INLINE_PROBE_BYTES];
        let slice = &mut stack_buf[..available];
        self.source.read_code(target, slice).ok()?;
        let mut decoder = Decoder::with_ip(self.bitness, slice, target, DecoderOptions::AMD);
        self.decode_leaf_with_decoder(
            &mut decoder,
            slice,
            0,
            available,
            target,
            range_end,
            limit,
            expected_return_ty,
            instructions,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_leaf_with_decoder(
        &self,
        decoder: &mut Decoder<'_>,
        bytes: &[u8],
        start_pos: usize,
        end_pos: usize,
        target: u64,
        range_end: u64,
        limit: usize,
        expected_return_ty: aarch64_ir::Type,
        instructions: &mut Vec<Instruction>,
    ) -> Option<(Range<usize>, u64, u64)> {
        decoder.set_position(start_pos).ok()?;
        decoder.set_ip(target);
        let mut decoded = [Instruction::default(); MAX_LEAF_DECODE_INSTRUCTIONS];
        let mut count = 0usize;
        let mut cold_branch_target: Option<u64> = None;
        while count < limit && decoder.position() < end_pos && decoder.can_decode() {
            let Ok(instruction) = self.decode_instruction(decoder, bytes) else {
                return None;
            };
            if decoder.position() > end_pos {
                return None;
            }
            let info = x86_lifter::classify_decode(self.mode, &instruction);
            if info.has_static_trap
                || !info.supported
                || matches!(
                    instruction.mnemonic(),
                    iced_x86::Mnemonic::Fldcw
                        | iced_x86::Mnemonic::Fldenv
                        | iced_x86::Mnemonic::Fninit
                        | iced_x86::Mnemonic::Finit
                )
            {
                return None;
            }
            if instruction.flow_control() == FlowControl::Return {
                if count == 0
                    || instruction.op_count() != 0
                    || x86_lifter::near_return_type(self.mode, instruction.code())
                        != Some(expected_return_ty)
                {
                    return None;
                }
                let end = instruction.next_ip();
                if end <= target || end > range_end {
                    return None;
                }
                if let Some(br_target) = cold_branch_target {
                    if count + 1 > MAX_BRANCHING_LEAF_INSTRUCTIONS
                        || (br_target >= target && br_target < end)
                    {
                        return None;
                    }
                    if let Some(off) = br_target
                        .checked_sub(target)
                        .and_then(|d| usize::try_from(d).ok())
                        .and_then(|d| start_pos.checked_add(d))
                        .filter(|&p| p < end_pos)
                        && bytes[off] == 0xc3
                    {
                        return None;
                    }
                }
                decoded[count] = instruction;
                count += 1;
                let start_len = instructions.len();
                instructions.extend_from_slice(&decoded[..count]);
                return Some((start_len..instructions.len(), target, end));
            }
            if instruction.flow_control() == FlowControl::ConditionalBranch
                && cold_branch_target.is_none()
                && !info.starts_block
                && matches!(
                    instruction.op0_kind(),
                    iced_x86::OpKind::NearBranch16
                        | iced_x86::OpKind::NearBranch32
                        | iced_x86::OpKind::NearBranch64
                )
                && !matches!(
                    instruction.mnemonic(),
                    iced_x86::Mnemonic::Jcxz
                        | iced_x86::Mnemonic::Jecxz
                        | iced_x86::Mnemonic::Jrcxz
                        | iced_x86::Mnemonic::Loop
                        | iced_x86::Mnemonic::Loope
                        | iced_x86::Mnemonic::Loopne
                )
            {
                cold_branch_target = Some(instruction.near_branch_target());
                decoded[count] = instruction;
                count += 1;
                continue;
            }
            if instruction.flow_control() != FlowControl::Next
                || info.starts_block
                || info.ends_block
            {
                return None;
            }
            decoded[count] = instruction;
            count += 1;
        }
        None
    }

    pub(super) fn has_overlapping_indirect_call_thunks(
        &self,
        continuation: u64,
        window: &[u8],
        window_start: u64,
        window_decoder: Option<&mut Decoder<'_>>,
    ) -> bool {
        if let Some(decoder) = window_decoder
            && let Some(offset) = continuation
                .checked_sub(window_start)
                .and_then(|offset| usize::try_from(offset).ok())
                .filter(|&offset| offset < window.len())
        {
            let end = offset
                .saturating_add(OVERLAPPING_CALL_PROBE_BYTES)
                .min(window.len());
            return has_overlapping_indirect_call_thunks_with_decoder(
                decoder,
                offset,
                end,
                continuation,
            );
        }

        let Ok(range) = self.source.query_executable_range(continuation) else {
            return false;
        };
        if !range.contains(continuation) {
            return false;
        }
        let available = usize::try_from(range.end - continuation)
            .unwrap_or(usize::MAX)
            .min(OVERLAPPING_CALL_PROBE_BYTES);
        if available < 3 {
            return false;
        }

        let mut bytes = [0_u8; OVERLAPPING_CALL_PROBE_BYTES];
        let bytes = &mut bytes[..available];
        if self.source.read_code(continuation, bytes).is_err() {
            return false;
        }
        let mut decoder = Decoder::with_ip(self.bitness, bytes, continuation, DecoderOptions::AMD);
        has_overlapping_indirect_call_thunks_with_decoder(&mut decoder, 0, available, continuation)
    }

    pub(super) fn is_translated_target(&self, target: u64) -> bool {
        self.source.classify_static_target(target) == runtime::compile::StaticTarget::Translated
    }

    pub(super) fn requires_code_validation(&self, target: u64) -> bool {
        self.source.target_requires_code_validation(target)
    }

    pub(super) fn reuse_translation_at(&self, target: u64) -> bool {
        self.source.reuse_translation_at(target)
    }

    fn decode_spanning_instruction(
        &self,
        rip: u64,
        range_end: u64,
    ) -> Result<(Instruction, [u8; MAX_INSTRUCTION_BYTES]), BackendError> {
        let limit = rip.saturating_add(MAX_INSTRUCTION_BYTES as u64);
        let mut fetch_end = range_end;
        let mut bytes = [0_u8; MAX_INSTRUCTION_BYTES];
        loop {
            let fetch_error = |error| BackendError::InstructionFetch {
                rip,
                fault_address: fetch_end,
                error,
            };
            let next = self
                .source
                .query_executable_range(fetch_end)
                .map_err(fetch_error)?;
            if !next.contains(fetch_end) {
                return Err(fetch_error(FrontendMemoryError::Fault));
            }
            fetch_end = next.end.min(limit);
            let len = usize::try_from(fetch_end - rip).map_err(|_| BackendError::CodeTooLarge)?;
            let fetched = &mut bytes[..len];
            self.source
                .read_code(rip, fetched)
                .map_err(|error| BackendError::ReadCode {
                    rip,
                    bytes: len,
                    error,
                })?;
            let mut decoder = Decoder::with_ip(self.bitness, fetched, rip, DecoderOptions::AMD);
            match self.decode_instruction(&mut decoder, fetched) {
                Err(BackendError::Decode {
                    error: DecoderError::NoMoreBytes,
                    ..
                }) if fetch_end < limit => {}
                result => return result.map(|instruction| (instruction, bytes)),
            }
        }
    }

    pub(super) fn fill_window(
        &self,
        window: &mut Vec<u8>,
        window_len: &mut usize,
        window_start: &mut u64,
        guest_rip: u64,
        range_end: u64,
        required: usize,
    ) -> Result<(), BackendError> {
        let required_end = guest_rip
            .checked_add(u64::try_from(required).map_err(|_| BackendError::CodeTooLarge)?)
            .ok_or(BackendError::CodeTooLarge)?;
        let window_end =
            window_start.saturating_add(u64::try_from(*window_len).unwrap_or(u64::MAX));
        if guest_rip >= *window_start && required_end <= window_end {
            return Ok(());
        }

        let available = usize::try_from(range_end - guest_rip).unwrap_or(usize::MAX);
        let exact_len = available.min(required);
        let prefetch_len = available.min(required.max(WINDOW_PREFETCH_BYTES));
        if window.len() < prefetch_len {
            window.resize(prefetch_len, 0);
        }
        if let Err(error) = self
            .source
            .read_code(guest_rip, &mut window[..prefetch_len])
        {
            if prefetch_len > exact_len {
                self.source
                    .read_code(guest_rip, &mut window[..exact_len])
                    .map_err(|error| BackendError::ReadCode {
                        rip: guest_rip,
                        bytes: exact_len,
                        error,
                    })?;
                *window_len = exact_len;
            } else {
                return Err(BackendError::ReadCode {
                    rip: guest_rip,
                    bytes: prefetch_len,
                    error,
                });
            }
        } else {
            *window_len = prefetch_len;
        }
        *window_start = guest_rip;
        Ok(())
    }
}

fn has_overlapping_indirect_call_thunks_with_decoder(
    decoder: &mut Decoder<'_>,
    base_pos: usize,
    end_pos: usize,
    continuation: u64,
) -> bool {
    let Some(first) = decode_probe(decoder, base_pos, continuation, end_pos) else {
        return false;
    };
    for offset in 1..first.len() {
        let Some(call) = decode_probe(
            decoder,
            base_pos + offset,
            continuation + offset as u64,
            end_pos,
        ) else {
            continue;
        };
        if call.flow_control() != FlowControl::IndirectCall {
            continue;
        }
        for stride in 2..=OVERLAPPING_CALL_MAX_STRIDE {
            if repeated_call(
                decoder,
                base_pos,
                end_pos,
                continuation,
                offset,
                stride,
                &call,
            ) {
                return true;
            }
        }
    }
    false
}

fn decode_probe(
    decoder: &mut Decoder<'_>,
    pos: usize,
    rip: u64,
    end_pos: usize,
) -> Option<Instruction> {
    if pos >= end_pos {
        return None;
    }
    decoder.set_position(pos).ok()?;
    decoder.set_ip(rip);
    let instruction = decoder.decode();
    (!instruction.is_invalid() && decoder.position() <= end_pos).then_some(instruction)
}

fn repeated_call(
    decoder: &mut Decoder<'_>,
    base_pos: usize,
    end_pos: usize,
    rip: u64,
    offset: usize,
    stride: usize,
    first: &Instruction,
) -> bool {
    [stride, stride * 2].into_iter().all(|delta| {
        let Some(rel) = offset.checked_add(delta) else {
            return false;
        };
        let Some(pos) = base_pos.checked_add(rel).filter(|&pos| pos < end_pos) else {
            return false;
        };
        decode_probe(decoder, pos, rip + rel as u64, end_pos).is_some_and(|candidate| {
            candidate.flow_control() == FlowControl::IndirectCall
                && candidate.code() == first.code()
                && candidate.len() == first.len()
        })
    })
}

fn writes_memory(instruction: &Instruction) -> bool {
    InstructionInfoFactory::new()
        .info(instruction)
        .used_memory()
        .iter()
        .any(|memory| {
            matches!(
                memory.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            )
        })
}

fn decode_instruction(
    decoder: &mut Decoder<'_>,
    bytes: &[u8],
    bitness: u32,
) -> Result<Instruction, BackendError> {
    let position = decoder.position();
    let ip = decoder.ip();
    let instruction = if let Some(&id) = bytes
        .get(position..position.saturating_add(3))
        .filter(|bytes| bytes.starts_with(&[0x0f, 0x3f]))
        .and_then(|bytes| bytes.get(2))
    {
        let mut instruction = Instruction::default();
        instruction.set_code(Code::Ud2);
        instruction.set_len(3);
        instruction.set_ip(decoder.ip());
        instruction.set_immediate8(id);
        decoder
            .set_position(position + 3)
            .unwrap_or_else(|_| unreachable!("vDSO marker was read from decoder input"));
        decoder.set_ip(instruction.next_ip());
        instruction
    } else {
        decoder.decode()
    };
    if instruction.is_invalid() {
        if decoder.last_error() == iced_x86::DecoderError::InvalidInstruction
            && has_lock_prefix(&bytes[position..], bitness)
        {
            let mut unchecked = Decoder::with_ip(
                bitness,
                &bytes[position..],
                ip,
                DecoderOptions::AMD | DecoderOptions::NO_INVALID_CHECK,
            );
            let underlying = unchecked.decode();
            if !underlying.is_invalid() {
                let len = underlying.len();
                decoder
                    .set_position(position + len)
                    .unwrap_or_else(|_| unreachable!("unchecked decode used the same input"));
                decoder.set_ip(ip + len as u64);

                let mut trap = Instruction::default();
                trap.set_code(Code::Ud0);
                trap.set_len(len);
                trap.set_ip(ip);
                return Ok(trap);
            }
        }
        match decoder.last_error() {
            DecoderError::InvalidInstruction => {
                let error = if has_maximum_prefixes(&bytes[position..], bitness) {
                    BackendError::InstructionTooLong {
                        rip: instruction.ip(),
                    }
                } else {
                    BackendError::InvalidOpcode {
                        rip: instruction.ip(),
                    }
                };
                Err(error)
            }
            error => Err(BackendError::Decode {
                rip: instruction.ip(),
                error,
            }),
        }
    } else {
        Ok(instruction)
    }
}

fn has_lock_prefix(bytes: &[u8], bitness: u32) -> bool {
    bytes
        .iter()
        .copied()
        .take(MAX_INSTRUCTION_BYTES)
        .find_map(|byte| match byte {
            0xf0 => Some(true),
            0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x66 | 0x67 | 0xf2 | 0xf3 => None,
            0x40..=0x4f if bitness == 64 => None,
            _ => Some(false),
        })
        .unwrap_or(false)
}

fn has_maximum_prefixes(bytes: &[u8], bitness: u32) -> bool {
    bytes
        .get(..MAX_INSTRUCTION_BYTES)
        .is_some_and(|bytes| bytes.iter().all(|&byte| is_prefix(byte, bitness)))
}

const fn is_prefix(byte: u8, bitness: u32) -> bool {
    matches!(
        byte,
        0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67 | 0xF0 | 0xF2 | 0xF3
    ) || (bitness == 64 && matches!(byte, 0x40..=0x4F))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_lock_decodes_as_invalid_opcode_trap() {
        let bytes = [0xf0, 0x48, 0x01, 0xd8]; // lock add rax,rbx
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1000, DecoderOptions::AMD);
        let instruction = decode_instruction(&mut decoder, &bytes, 64).unwrap();

        assert_eq!(instruction.code(), Code::Ud0);
        assert_eq!(instruction.ip(), 0x1000);
        assert_eq!(instruction.len(), bytes.len());
        assert_eq!(decoder.position(), bytes.len());
    }

    #[test]
    fn truncated_instruction_remains_a_decode_error() {
        let bytes = [0x0f, 0x0c];
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1000, DecoderOptions::AMD);

        assert!(matches!(
            decode_instruction(&mut decoder, &bytes, 64),
            Err(BackendError::Decode {
                error: iced_x86::DecoderError::NoMoreBytes,
                ..
            })
        ));
    }

    #[test]
    fn splitting_reuses_the_decoded_code_arena() {
        let bytes = [0x90, 0x90, 0xc3];
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1000, DecoderOptions::AMD);
        let mut instructions = Vec::new();
        while decoder.can_decode() {
            instructions.push(decoder.decode());
        }
        let mut head = DecodedBlock {
            instructions: 0..instructions.len(),
            start: 0x1000,
            end: 0x1003,
            stop: DecodeStop::Control,
            code: Some(0..bytes.len()),
            inlined_call: NO_INLINED_CALL,
            supported: true,
        };

        let tail = head
            .split(&instructions, 0x1001)
            .unwrap_or_else(|| panic!("instruction boundary must split"));

        assert_eq!(head.code(&bytes), Some(&bytes[..1]));
        assert_eq!(tail.code(&bytes), Some(&bytes[1..]));
    }

    #[test]
    fn splitting_transfers_inlined_call_to_tail() {
        let bytes = [0x90, 0xe8, 0x05, 0x00, 0x00, 0x00];
        let mut decoder = Decoder::with_ip(64, &bytes, 0x1000, DecoderOptions::AMD);
        let mut instructions = Vec::new();
        while decoder.can_decode() {
            instructions.push(decoder.decode());
        }
        let mut head = DecodedBlock {
            instructions: 0..instructions.len(),
            start: 0x1000,
            end: 0x1006,
            stop: DecodeStop::Control,
            code: None,
            inlined_call: 3,
            supported: true,
        };

        let tail = head
            .split(&instructions, 0x1001)
            .unwrap_or_else(|| panic!("instruction boundary must split"));

        assert_eq!(head.inlined_call(), None);
        assert_eq!(tail.inlined_call(), Some(3));
    }
}
