use aarch64_ir::{GuestSource, SourceId};
use iced_x86::{Code, FlowControl, Instruction};

use crate::support::{
    instruction_class, is_next_ip_branch, static_trap_with_class, supports_instruction_with_class,
};
use crate::{InstClass, LiftError};

use super::BlockBuilder;

#[inline]
pub(super) fn add(
    block: &mut BlockBuilder<'_>,
    instruction: &Instruction,
    index: usize,
    count: usize,
    expected_ip: &mut u64,
) -> Result<(SourceId, InstClass, bool), LiftError> {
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
    let class = instruction_class(instruction.code());
    let has_static_trap = static_trap_with_class(instruction, class).is_some();
    if !supports_instruction_with_class(instruction, class, has_static_trap) {
        return Err(LiftError::UnsupportedInstruction {
            ip: instruction.ip(),
            code: instruction.code(),
        });
    }

    let source = block.add_source(GuestSource::new(instruction.ip()))?;
    *expected_ip = instruction.next_ip();
    Ok((source, class, has_static_trap))
}
