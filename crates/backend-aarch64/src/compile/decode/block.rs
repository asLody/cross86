use alloc::vec::Vec;
use core::ops::Range;

use aarch64_ir::MemoryOrder;
use iced_x86::{
    Code, Decoder, DecoderError, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory,
    OpAccess,
};
use runtime::compile::CodeSource;
use runtime::frontend::GuestMode;
use runtime::memory::{FrontendMemoryError, GuestRange};

use crate::shared::error::BackendError;

const MAX_INSTRUCTION_BYTES: usize = 15;
const MAX_BLOCK_BYTES: usize = 4096;
const INITIAL_DECODE_BYTES: usize = 64;
const OVERLAPPING_CALL_PROBE_BYTES: usize = 64;
const OVERLAPPING_CALL_MAX_STRIDE: usize = 16;
const LEAF_INLINE_PROBE_BYTES: usize = 64;
const MAX_LEAF_DECODE_INSTRUCTIONS: usize = 12;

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
        self.instructions(instructions)
            .binary_search_by_key(&guest_rip, Instruction::ip)
            .ok()
            .map(|index| &self.instructions(instructions)[index])
    }

    pub(super) fn is_supported(
        &self,
        instructions: &[Instruction],
        mode: aarch64_ir::GuestMode,
    ) -> bool {
        self.instructions(instructions)
            .iter()
            .all(|instruction| x86_lifter::supports_in_mode(mode, instruction))
    }

    pub(super) fn split(&mut self, instructions: &[Instruction], guest_rip: u64) -> Option<Self> {
        let index = self
            .instructions(instructions)
            .iter()
            .position(|instruction| instruction.ip() == guest_rip)?;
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
        })
    }
}

pub(super) struct BlockDecoder<'source, 'buffer> {
    source: &'source dyn CodeSource,
    mode: aarch64_ir::GuestMode,
    bitness: u32,
    window_start: u64,
    window: &'buffer mut Vec<u8>,
    cached_range: Option<GuestRange>,
}

impl<'source, 'buffer> BlockDecoder<'source, 'buffer> {
    pub(super) fn new(
        source: &'source dyn CodeSource,
        mode: GuestMode,
        window: &'buffer mut Vec<u8>,
    ) -> Self {
        window.clear();
        let bitness = match mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        };
        Self {
            source,
            mode: crate::compile::guest_mode(mode),
            bitness,
            window_start: 0,
            window,
            cached_range: None,
        }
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

    pub(super) fn decode(
        &mut self,
        guest_rip: u64,
        instruction_limit: usize,
        next_boundary: u64,
        validate_code: bool,
        instructions: &mut Vec<Instruction>,
        code: &mut Vec<u8>,
    ) -> Result<DecodedBlock, BackendError> {
        let range = self.query_range(guest_rip)?;

        let available = usize::try_from(range.end - guest_rip).unwrap_or(usize::MAX);
        let requested = instruction_limit
            .saturating_mul(MAX_INSTRUCTION_BYTES)
            .min(MAX_BLOCK_BYTES);
        let byte_budget = available.min(requested);
        let instruction_start = instructions.len();
        let mut stop = None;
        let mut decode_rip = guest_rip;
        let mut chunk_budget = INITIAL_DECODE_BYTES;
        let mut decoder_has_more = false;
        let code_start = validate_code.then_some(code.len());

        while stop.is_none() && instructions.len() - instruction_start < instruction_limit {
            let consumed =
                usize::try_from(decode_rip - guest_rip).map_err(|_| BackendError::CodeTooLarge)?;
            if consumed >= byte_budget {
                stop = Some(if byte_budget < available {
                    DecodeStop::Budget
                } else {
                    DecodeStop::EndOfRange
                });
                break;
            }

            let budget = (byte_budget - consumed).min(chunk_budget);
            let remaining = available - consumed;
            let byte_count =
                remaining.min(budget.saturating_add(MAX_INSTRUCTION_BYTES.saturating_sub(1)));
            self.fill_window(decode_rip, range.end, byte_count)?;
            let offset = usize::try_from(decode_rip - self.window_start)
                .map_err(|_| BackendError::CodeTooLarge)?;
            let bytes = &self.window[offset..offset + byte_count];
            let mut decoder =
                Decoder::with_ip(self.bitness, bytes, decode_rip, DecoderOptions::AMD);
            let reuse_start = if instructions.len() == instruction_start {
                decode_rip.saturating_add(1)
            } else {
                decode_rip
            };
            let check_reuse = !validate_code
                && self
                    .source
                    .may_reuse_translation_in(reuse_start, decode_rip.saturating_add(budget as u64));

            while decoder.can_decode()
                && decoder.position() < budget
                && instructions.len() - instruction_start < instruction_limit
            {
                if instructions.len() != instruction_start && decoder.ip() >= next_boundary {
                    stop = Some(DecodeStop::Boundary);
                    break;
                }
                if check_reuse
                    && instructions.len() != instruction_start
                    && self.source.reuse_translation_at(decoder.ip())
                {
                    stop = Some(DecodeStop::ExternalFallthrough);
                    break;
                }

                let instruction_offset = decoder.position();
                let candidate = decode_instruction(&mut decoder, bytes, self.bitness);
                let supported = candidate
                    .as_ref()
                    .is_ok_and(|instruction| x86_lifter::supports_in_mode(self.mode, instruction));
                if !supported && instructions.len() != instruction_start {
                    // Commit the compilable prefix and leave its fallthrough external.
                    // The following bytes may change before execution reaches them.
                    stop = Some(DecodeStop::ExternalFallthrough);
                    break;
                }
                // Only a block's first instruction reaches here truncated: a
                // later one ends the block above as unsupported.
                let (instruction, spanning) = match candidate {
                    Err(BackendError::Decode {
                        rip,
                        error: DecoderError::NoMoreBytes,
                    }) => {
                        let (instruction, bytes) =
                            self.decode_spanning_instruction(rip, range.end)?;
                        (instruction, Some(bytes))
                    }
                    candidate => (candidate?, None),
                };
                if instruction.next_ip() > next_boundary {
                    stop = Some(DecodeStop::Boundary);
                    break;
                }
                if instructions.len() != instruction_start
                    && x86_lifter::starts_block(instruction.code())
                {
                    stop = Some(DecodeStop::ExternalFallthrough);
                    break;
                }

                let control = instruction.flow_control() != FlowControl::Next
                    && !x86_lifter::is_next_ip_branch(&instruction);
                let semantic = x86_lifter::ends_block(&instruction);
                if code_start.is_some() {
                    code.extend_from_slice(match &spanning {
                        Some(bytes) => &bytes[..instruction.len()],
                        None => &bytes[instruction_offset..decoder.position()],
                    });
                }
                let writes_memory = validate_code && writes_memory(&instruction);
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
                    // The next instruction starts in the adjacent range.
                    stop = Some(DecodeStop::EndOfRange);
                    break;
                }
            }

            decode_rip = decoder.ip();
            decoder_has_more = decoder.can_decode() || decode_rip < range.end;
            chunk_budget = chunk_budget.saturating_mul(2);
        }

        if instructions.len() == instruction_start {
            return Err(BackendError::EmptyBlock);
        }
        let stop = stop.unwrap_or_else(|| {
            if instructions.len() - instruction_start == instruction_limit && decoder_has_more {
                DecodeStop::Budget
            } else {
                DecodeStop::EndOfRange
            }
        });

        Ok(DecodedBlock {
            instructions: instruction_start..instructions.len(),
            start: guest_rip,
            end: instructions
                .last()
                .map(Instruction::next_ip)
                .unwrap_or_else(|| unreachable!("decoded blocks are non-empty")),
            stop,
            code: code_start.map(|start| start..code.len()),
            inlined_call: NO_INLINED_CALL,
        })
    }

    pub(super) fn decode_leaf_candidate(
        &self,
        target: u64,
        range_end: u64,
        max_instructions: usize,
        expected_return_ty: aarch64_ir::Type,
        instructions: &mut Vec<Instruction>,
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
        let mut stack_buf = [0_u8; LEAF_INLINE_PROBE_BYTES];
        let bytes: &[u8] = if let Some(offset) = target
            .checked_sub(self.window_start)
            .and_then(|offset| usize::try_from(offset).ok())
            .filter(|&offset| offset.saturating_add(available) <= self.window.len())
        {
            &self.window[offset..offset + available]
        } else {
            let slice = &mut stack_buf[..available];
            self.source.read_code(target, slice).ok()?;
            slice
        };

        let mut decoder = Decoder::with_ip(self.bitness, bytes, target, DecoderOptions::AMD);
        let mut decoded = [Instruction::default(); MAX_LEAF_DECODE_INSTRUCTIONS];
        let mut count = 0usize;
        while count < limit && decoder.can_decode() {
            let Ok(instruction) = decode_instruction(&mut decoder, bytes, self.bitness) else {
                return None;
            };
            if x86_lifter::has_static_trap(&instruction)
                || !x86_lifter::supports_in_mode(self.mode, &instruction)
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
                decoded[count] = instruction;
                count += 1;
                let start_len = instructions.len();
                instructions.extend_from_slice(&decoded[..count]);
                return Some((start_len..instructions.len(), target, end));
            }
            if instruction.flow_control() != FlowControl::Next
                || x86_lifter::starts_block(instruction.code())
                || x86_lifter::ends_block(&instruction)
            {
                return None;
            }
            decoded[count] = instruction;
            count += 1;
        }
        None
    }

    pub(super) fn has_overlapping_indirect_call_thunks(&self, continuation: u64) -> bool {
        if let Some(offset) = continuation
            .checked_sub(self.window_start)
            .and_then(|offset| usize::try_from(offset).ok())
            .filter(|&offset| offset < self.window.len())
        {
            let end = offset
                .saturating_add(OVERLAPPING_CALL_PROBE_BYTES)
                .min(self.window.len());
            return has_overlapping_indirect_call_thunks(
                &self.window[offset..end],
                self.bitness,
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
        has_overlapping_indirect_call_thunks(bytes, self.bitness, continuation)
    }

    pub(super) fn is_translated_target(&self, target: u64) -> bool {
        self.source.classify_static_target(target) == runtime::compile::StaticTarget::Translated
    }

    pub(super) fn reuse_translation_at(&self, target: u64) -> bool {
        self.source.reuse_translation_at(target)
    }

    /// Decodes an instruction whose bytes continue past `range_end`. Separate
    /// allocations or protection regions may split one instruction; it executes
    /// as long as every byte it spans is executable.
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
            match decode_instruction(&mut decoder, fetched, self.bitness) {
                Err(BackendError::Decode {
                    error: DecoderError::NoMoreBytes,
                    ..
                }) if fetch_end < limit => {}
                result => return result.map(|instruction| (instruction, bytes)),
            }
        }
    }

    fn fill_window(
        &mut self,
        guest_rip: u64,
        range_end: u64,
        required: usize,
    ) -> Result<(), BackendError> {
        let required_end = guest_rip
            .checked_add(u64::try_from(required).map_err(|_| BackendError::CodeTooLarge)?)
            .ok_or(BackendError::CodeTooLarge)?;
        let window_end = self
            .window_start
            .saturating_add(u64::try_from(self.window.len()).unwrap_or(u64::MAX));
        if guest_rip >= self.window_start && required_end <= window_end {
            return Ok(());
        }

        let available = usize::try_from(range_end - guest_rip).unwrap_or(usize::MAX);
        let len = available.min(required);
        self.window.resize(len, 0);
        self.source
            .read_code(guest_rip, self.window)
            .map_err(|error| BackendError::ReadCode {
                rip: guest_rip,
                bytes: len,
                error,
            })?;
        self.window_start = guest_rip;
        Ok(())
    }
}

fn has_overlapping_indirect_call_thunks(bytes: &[u8], bitness: u32, continuation: u64) -> bool {
    let Some(first) = decode_probe(bytes, bitness, continuation) else {
        return false;
    };

    // A real continuation starts at byte zero. A repeated call entry inside
    // that first instruction is strong evidence that byte zero is padding
    // between overlapping fixed-stride thunks, not useful speculative code.
    for offset in 1..first.len() {
        let Some(call) = decode_probe(&bytes[offset..], bitness, continuation + offset as u64)
        else {
            continue;
        };
        if call.flow_control() != FlowControl::IndirectCall {
            continue;
        }
        for stride in 2..=OVERLAPPING_CALL_MAX_STRIDE {
            if repeated_call(bytes, bitness, continuation, offset, stride, &call) {
                return true;
            }
        }
    }
    false
}

fn decode_probe(bytes: &[u8], bitness: u32, rip: u64) -> Option<Instruction> {
    let mut decoder = Decoder::with_ip(bitness, bytes, rip, DecoderOptions::AMD);
    let instruction = decoder.decode();
    (!instruction.is_invalid()).then_some(instruction)
}

fn repeated_call(
    bytes: &[u8],
    bitness: u32,
    rip: u64,
    offset: usize,
    stride: usize,
    first: &Instruction,
) -> bool {
    [stride, stride * 2].into_iter().all(|delta| {
        let Some(start) = offset
            .checked_add(delta)
            .filter(|&start| start < bytes.len())
        else {
            return false;
        };
        decode_probe(&bytes[start..], bitness, rip + start as u64).is_some_and(|candidate| {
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
        };

        let tail = head
            .split(&instructions, 0x1001)
            .unwrap_or_else(|| panic!("instruction boundary must split"));

        assert_eq!(head.inlined_call(), None);
        assert_eq!(tail.inlined_call(), Some(3));
    }
}
