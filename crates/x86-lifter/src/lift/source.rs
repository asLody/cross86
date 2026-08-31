use aarch64_ir::{GuestSource, SourceId};
use iced_x86::{Code, FlowControl, Instruction};

use crate::LiftError;
use crate::support::{is_next_ip_branch, supports_instruction};

use super::BlockBuilder;

pub(super) fn add(
    block: &mut BlockBuilder<'_>,
    instruction: &Instruction,
    index: usize,
    count: usize,
    expected_ip: &mut u64,
) -> Result<SourceId, LiftError> {
    if instruction.code() == Code::INVALID || instruction.len() == 0 {
        return Err(LiftError::InvalidInstruction {
            ip: instruction.ip(),
        });
    }
    if instruction.ip() != *expected_ip {
        return Err(LiftError::SourceGap {
            expected: *expected_ip,
            actual: instruction.ip(),
        });
    }
    if index + 1 != count
        && instruction.flow_control() != FlowControl::Next
        && !is_next_ip_branch(instruction)
    {
        return Err(LiftError::NonTerminalControlFlow {
            ip: instruction.ip(),
            code: instruction.code(),
        });
    }
    if !supports_instruction(instruction) {
        return Err(LiftError::UnsupportedInstruction {
            ip: instruction.ip(),
            code: instruction.code(),
        });
    }

    let source = block.add_source(GuestSource::new(instruction.ip()))?;
    *expected_ip = instruction.next_ip();
    Ok(source)
}
