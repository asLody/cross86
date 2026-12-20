use alloc::vec::Vec;

use aarch64_ir::{ExitReason, GuestMode, SyscallAbi};
use iced_x86::{FlowControl, Mnemonic};

use crate::support::instruction_class;
use crate::{InstClass, LiftError, SegmentStackSem};

use super::SoftwareInterruptAbi;
use super::input::{DecodedBlock, is_near_branch};

pub(super) struct Cfg<'a> {
    blocks: &'a [DecodedBlock<'a>],
    mode: GuestMode,
    software_interrupt_abi: SoftwareInterruptAbi,
    flows: Vec<Flow>,
}

impl<'a> Cfg<'a> {
    pub(super) fn build(
        blocks: &'a [DecodedBlock<'a>],
        mode: GuestMode,
        software_interrupt_abi: SoftwareInterruptAbi,
    ) -> Result<Self, LiftError> {
        for pair in blocks.windows(2) {
            let previous = pair[0]
                .start()
                .unwrap_or_else(|| unreachable!("decoded blocks were validated as non-empty"));
            let next = pair[1]
                .start()
                .unwrap_or_else(|| unreachable!("decoded blocks were validated as non-empty"));
            if previous == next {
                return Err(LiftError::DuplicateBlock { ip: previous });
            }
            if previous > next {
                return Err(LiftError::UnsortedBlocks);
            }
        }
        let mut cfg = Self {
            blocks,
            mode,
            software_interrupt_abi,
            flows: Vec::with_capacity(blocks.len()),
        };
        for block_index in 0..blocks.len() {
            let block = blocks[block_index];
            let block_flow = flow(block, block_index, &cfg)?;
            cfg.flows.push(block_flow);
        }
        Ok(cfg)
    }

    pub(super) fn flow(&self, block: usize) -> Result<Flow, LiftError> {
        self.flows.get(block).copied().ok_or(LiftError::EmptyBlock)
    }

    pub(super) fn flows(&self) -> &[Flow] {
        &self.flows
    }

    /// Marks the blocks a poll must start so that every loop polls. A loop goes
    /// backward by a branch or an indirect jump: within this superblock, the target
    /// polls, and leaving it, the source does. Calls grow the stack and returns
    /// come back to where a call went forward from, so neither makes a loop alone.
    pub(super) fn mark_loop_polls(&self, polls: &mut [bool]) {
        for (source, flow) in self.flows.iter().copied().enumerate() {
            match flow {
                Flow::Jump { target, .. } => self.mark_loop_poll(source, target, polls),
                Flow::Branch { taken, skipped } => {
                    self.mark_loop_poll(source, taken, polls);
                    self.mark_loop_poll(source, skipped, polls);
                }
            }
        }
    }

    fn mark_loop_poll(&self, source: usize, target: Target, polls: &mut [bool]) {
        let poll = match target {
            Target::Block(target) => (target <= source).then_some(target),
            Target::Exit {
                reason: ExitReason::Direct,
                value: ExitValue::Guest(rip),
            } => self.blocks[source]
                .start()
                .is_some_and(|start| rip <= start)
                .then_some(source),
            Target::Exit {
                reason: ExitReason::Indirect,
                ..
            } => Some(source),
            Target::Exit { .. } => None,
        };
        if let Some(marked) = poll.and_then(|block| polls.get_mut(block)) {
            *marked = true;
        }
    }

    fn find(&self, ip: u64) -> Option<usize> {
        self.blocks
            .binary_search_by_key(&ip, |block| {
                block
                    .start()
                    .unwrap_or_else(|| unreachable!("decoded blocks were validated as non-empty"))
            })
            .ok()
    }
}

#[derive(Copy, Clone)]
pub(super) enum Target {
    Block(usize),
    Exit {
        reason: ExitReason,
        value: ExitValue,
    },
}

#[derive(Copy, Clone)]
pub(super) enum Flow {
    Jump { target: Target, transfer: Transfer },
    Branch { taken: Target, skipped: Target },
}

#[derive(Copy, Clone, Eq, PartialEq)]
pub(super) enum Transfer {
    None,
    Indirect,
    Call,
    Return,
    FarReturn,
    InterruptReturn,
    Syscall {
        abi: SyscallAbi,
        mechanism: SyscallMechanism,
    },
    WriteSegmentSelector,
    PopSegment(SegmentStackSem),
    StateAddress,
}

#[derive(Copy, Clone, Eq, PartialEq)]
pub(super) enum SyscallMechanism {
    Instruction,
    SoftwareInterrupt,
}

#[derive(Copy, Clone)]
pub(super) enum ExitValue {
    Guest(u64),
    Dynamic,
    Address,
}

fn flow(block: DecodedBlock<'_>, block_index: usize, cfg: &Cfg<'_>) -> Result<Flow, LiftError> {
    let last = block
        .instructions()
        .last()
        .unwrap_or_else(|| unreachable!("decoded blocks were validated as non-empty"));
    if let Some(kind) = crate::support::static_trap(last) {
        return Ok(Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Trap(kind),
                value: ExitValue::Guest(trap_rip(last, kind)),
            },
            transfer: Transfer::None,
        });
    }
    Ok(match instruction_class(last.code()) {
        InstClass::PopFlags => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::StateChange,
                value: ExitValue::Guest(last.next_ip()),
            },
            transfer: Transfer::None,
        },
        class if !class.is_control() => Flow::Jump {
            target: direct_target(cfg, block_index, last.next_ip()),
            transfer: Transfer::None,
        },
        InstClass::DirectJump => {
            if !is_near_branch(last.op0_kind()) {
                return unsupported(last);
            }
            Flow::Jump {
                target: direct_target(cfg, block_index, last.near_branch_target()),
                transfer: Transfer::None,
            }
        }
        InstClass::IndirectJump => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Indirect,
                value: ExitValue::Dynamic,
            },
            transfer: Transfer::Indirect,
        },
        InstClass::ConditionalJump => {
            if !last.is_jcc_short_or_near()
                && !matches!(
                    last.mnemonic(),
                    Mnemonic::Jcxz | Mnemonic::Jecxz | Mnemonic::Jrcxz
                )
            {
                return unsupported(last);
            }
            let taken = direct_target(cfg, block_index, last.near_branch_target());
            let skipped = direct_target(cfg, block_index, last.next_ip());
            if last.near_branch_target() == last.next_ip() {
                Flow::Jump {
                    target: skipped,
                    transfer: Transfer::None,
                }
            } else {
                Flow::Branch { taken, skipped }
            }
        }
        InstClass::Loop(_) => Flow::Branch {
            taken: direct_target(cfg, block_index, last.near_branch_target()),
            skipped: direct_target(cfg, block_index, last.next_ip()),
        },
        InstClass::Trap(kind) => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Trap(kind),
                value: ExitValue::Guest(trap_rip(last, kind)),
            },
            transfer: Transfer::None,
        },
        InstClass::SoftwareInterrupt
            if last.code() == iced_x86::Code::Int_imm8
                && cfg.software_interrupt_abi == SoftwareInterruptAbi::Linux
                && last.immediate8() == 0x80 =>
        {
            Flow::Jump {
                target: Target::Exit {
                    reason: ExitReason::Syscall(SyscallAbi::X86),
                    value: ExitValue::Guest(last.next_ip()),
                },
                transfer: Transfer::Syscall {
                    abi: SyscallAbi::X86,
                    mechanism: SyscallMechanism::SoftwareInterrupt,
                },
            }
        }
        InstClass::SoftwareInterrupt
            if last.code() == iced_x86::Code::Int_imm8
                && cfg.software_interrupt_abi == SoftwareInterruptAbi::Windows
                && last.immediate8() == 0x2e =>
        {
            let abi = match cfg.mode {
                GuestMode::X86 => SyscallAbi::X86,
                GuestMode::X86_64 => SyscallAbi::X86_64,
            };
            Flow::Jump {
                target: Target::Exit {
                    reason: ExitReason::Syscall(abi),
                    value: ExitValue::Guest(last.ip()),
                },
                transfer: Transfer::Syscall {
                    abi,
                    mechanism: SyscallMechanism::SoftwareInterrupt,
                },
            }
        }
        InstClass::SoftwareInterrupt if last.code() == iced_x86::Code::Int_imm8 => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Trap(aarch64_ir::TrapKind::GeneralProtection {
                    error_code: u16::from(last.immediate8()) << 3 | 2,
                }),
                value: ExitValue::Guest(last.ip()),
            },
            transfer: Transfer::None,
        },
        InstClass::SoftwareInterrupt => return unsupported(last),
        InstClass::Call => {
            if last.mnemonic() != Mnemonic::Call {
                return unsupported(last);
            }
            if block.inlined_call().is_some() {
                if last.flow_control() != FlowControl::Call || !is_near_branch(last.op0_kind()) {
                    return unsupported(last);
                }
                return Ok(Flow::Branch {
                    taken: Target::Exit {
                        reason: ExitReason::Return,
                        value: ExitValue::Dynamic,
                    },
                    skipped: direct_target(cfg, block_index, last.next_ip()),
                });
            }
            let value = match last.flow_control() {
                FlowControl::Call if is_near_branch(last.op0_kind()) => {
                    ExitValue::Guest(last.near_branch_target())
                }
                FlowControl::IndirectCall => ExitValue::Dynamic,
                _ => return unsupported(last),
            };
            Flow::Jump {
                target: Target::Exit {
                    reason: ExitReason::Call,
                    value,
                },
                transfer: Transfer::Call,
            }
        }
        InstClass::Return => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Return,
                value: ExitValue::Dynamic,
            },
            transfer: Transfer::Return,
        },
        InstClass::FarReturn => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Trap(aarch64_ir::TrapKind::GeneralProtection { error_code: 0 }),
                value: ExitValue::Guest(last.ip()),
            },
            transfer: Transfer::FarReturn,
        },
        InstClass::InterruptReturn => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::StateChange,
                value: ExitValue::Dynamic,
            },
            transfer: Transfer::InterruptReturn,
        },
        InstClass::Syscall => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Syscall(SyscallAbi::X86_64),
                value: ExitValue::Guest(last.ip()),
            },
            transfer: Transfer::Syscall {
                abi: SyscallAbi::X86_64,
                mechanism: SyscallMechanism::Instruction,
            },
        },
        InstClass::WriteSegmentSelector => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Direct,
                value: ExitValue::Guest(last.next_ip()),
            },
            transfer: Transfer::WriteSegmentSelector,
        },
        InstClass::PopSegmentExit(semantic) => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Direct,
                value: ExitValue::Guest(last.next_ip()),
            },
            transfer: Transfer::PopSegment(semantic),
        },
        InstClass::Cpuid => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Cpuid,
                value: ExitValue::Guest(last.next_ip()),
            },
            transfer: Transfer::None,
        },
        InstClass::Xsave(format) => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Xsave(format),
                value: ExitValue::Address,
            },
            transfer: Transfer::StateAddress,
        },
        InstClass::Xrstor => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::Xrstor,
                value: ExitValue::Address,
            },
            transfer: Transfer::StateAddress,
        },
        InstClass::StateSave(format) => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::StateSave(format),
                value: ExitValue::Address,
            },
            transfer: Transfer::StateAddress,
        },
        InstClass::StateRestore(format) => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::StateRestore(format),
                value: ExitValue::Address,
            },
            transfer: Transfer::StateAddress,
        },
        InstClass::EnvironmentCall => Flow::Jump {
            target: Target::Exit {
                reason: ExitReason::EnvironmentCall(last.immediate8()),
                value: ExitValue::Guest(last.next_ip()),
            },
            transfer: Transfer::None,
        },
        // The division is emitted inline and only the faulting cases leave the
        // unit, so this is a branch: taken hands the instruction to the
        // runtime with guest state untouched, skipped continues past it.
        InstClass::IntegerDivide(signedness) => Flow::Branch {
            taken: Target::Exit {
                reason: ExitReason::IntegerDivide {
                    size: divide_size(last)?,
                    signedness,
                },
                value: ExitValue::Dynamic,
            },
            skipped: direct_target(cfg, block_index, last.next_ip()),
        },
        InstClass::Unsupported => unreachable!("unsupported instructions were rejected"),
        _ => unreachable!("every instruction class has a flow"),
    })
}

pub(super) fn divide_size(
    inst: &iced_x86::Instruction,
) -> Result<aarch64_ir::AccessSize, LiftError> {
    use aarch64_ir::AccessSize;
    Ok(match inst.code() {
        iced_x86::Code::Div_rm8 | iced_x86::Code::Idiv_rm8 => AccessSize::Byte,
        iced_x86::Code::Div_rm16 | iced_x86::Code::Idiv_rm16 => AccessSize::Word,
        iced_x86::Code::Div_rm32 | iced_x86::Code::Idiv_rm32 => AccessSize::Dword,
        iced_x86::Code::Div_rm64 | iced_x86::Code::Idiv_rm64 => AccessSize::Qword,
        _ => return unsupported(inst),
    })
}

fn direct_target(cfg: &Cfg<'_>, block: usize, rip: u64) -> Target {
    let next = cfg.blocks.get(block + 1).and_then(|block| block.start());
    match next
        .filter(|&next| next == rip)
        .map(|_| block + 1)
        .or_else(|| cfg.find(rip))
    {
        Some(block) => Target::Block(block),
        None => Target::Exit {
            reason: ExitReason::Direct,
            value: ExitValue::Guest(rip),
        },
    }
}

fn trap_rip(inst: &iced_x86::Instruction, kind: aarch64_ir::TrapKind) -> u64 {
    match kind {
        aarch64_ir::TrapKind::Breakpoint | aarch64_ir::TrapKind::Debug => inst.next_ip(),
        _ => inst.ip(),
    }
}

fn unsupported<T>(inst: &iced_x86::Instruction) -> Result<T, LiftError> {
    Err(LiftError::UnsupportedInstruction {
        ip: inst.ip(),
        code: inst.code(),
    })
}

#[cfg(test)]
mod tests {
    use aarch64_ir::TrapKind;
    use iced_x86::{Decoder, DecoderOptions};

    use super::*;

    #[test]
    fn windows_int2e_uses_software_interrupt_syscall_semantics() {
        for (mode, expected_abi) in [
            (GuestMode::X86, SyscallAbi::X86),
            (GuestMode::X86_64, SyscallAbi::X86_64),
        ] {
            let flow = decode_flow(mode, SoftwareInterruptAbi::Windows, &[0xcd, 0x2e]);
            assert!(matches!(
                flow,
                Flow::Jump {
                    target: Target::Exit {
                        reason: ExitReason::Syscall(abi),
                        value: ExitValue::Guest(0x1000),
                    },
                    transfer: Transfer::Syscall {
                        abi: transfer_abi,
                        mechanism: SyscallMechanism::SoftwareInterrupt,
                    },
                } if abi == expected_abi && transfer_abi == expected_abi
            ));
        }
    }

    #[test]
    fn syscall_instruction_uses_register_clobbering_semantics() {
        let flow = decode_flow(
            GuestMode::X86_64,
            SoftwareInterruptAbi::Windows,
            &[0x0f, 0x05],
        );
        assert!(matches!(
            flow,
            Flow::Jump {
                target: Target::Exit {
                    reason: ExitReason::Syscall(SyscallAbi::X86_64),
                    value: ExitValue::Guest(0x1000),
                },
                transfer: Transfer::Syscall {
                    abi: SyscallAbi::X86_64,
                    mechanism: SyscallMechanism::Instruction,
                },
            }
        ));
    }

    #[test]
    fn software_interrupt_syscalls_are_selected_by_os_abi() {
        let linux_int80 = decode_flow(GuestMode::X86, SoftwareInterruptAbi::Linux, &[0xcd, 0x80]);
        assert!(matches!(
            linux_int80,
            Flow::Jump {
                target: Target::Exit {
                    reason: ExitReason::Syscall(SyscallAbi::X86),
                    value: ExitValue::Guest(0x1002),
                },
                transfer: Transfer::Syscall {
                    abi: SyscallAbi::X86,
                    mechanism: SyscallMechanism::SoftwareInterrupt,
                },
            }
        ));

        let linux_int2e = decode_flow(
            GuestMode::X86_64,
            SoftwareInterruptAbi::Linux,
            &[0xcd, 0x2e],
        );
        assert!(matches!(
            linux_int2e,
            Flow::Jump {
                target: Target::Exit {
                    reason: ExitReason::Trap(TrapKind::GeneralProtection { error_code: 0x172 }),
                    value: ExitValue::Guest(0x1000),
                },
                transfer: Transfer::None,
            }
        ));
    }

    #[test]
    fn trap_rip_matches_x86_exception_restart_semantics() {
        for (bytes, expected_kind, expected_rip) in [
            (&[0xcc][..], TrapKind::Breakpoint, 0x1001),
            (&[0xf1][..], TrapKind::Debug, 0x1001),
            (&[0x0f, 0x0b][..], TrapKind::InvalidOpcode, 0x1000),
            (&[0x0f, 0x01, 0xc1][..], TrapKind::InvalidOpcode, 0x1000),
            (&[0x0f, 0x01, 0xd9][..], TrapKind::InvalidOpcode, 0x1000),
        ] {
            let flow = decode_flow(GuestMode::X86_64, SoftwareInterruptAbi::Windows, bytes);
            assert!(matches!(
                flow,
                Flow::Jump {
                    target: Target::Exit {
                        reason: ExitReason::Trap(kind),
                        value: ExitValue::Guest(rip),
                    },
                    transfer: Transfer::None,
                } if kind == expected_kind && rip == expected_rip
            ));
        }
    }

    #[test]
    fn zero_displacement_rel16_call_keeps_its_truncated_target() {
        let flow = decode_flow_at(
            GuestMode::X86,
            SoftwareInterruptAbi::Linux,
            &[0x66, 0xe8, 0, 0],
            0x1_0000_fffc,
        );
        assert!(matches!(
            flow,
            Flow::Jump {
                target: Target::Exit {
                    reason: ExitReason::Call,
                    value: ExitValue::Guest(0),
                },
                transfer: Transfer::Call,
            }
        ));
    }

    fn decode_flow(
        mode: GuestMode,
        software_interrupt_abi: SoftwareInterruptAbi,
        bytes: &[u8],
    ) -> Flow {
        decode_flow_at(mode, software_interrupt_abi, bytes, 0x1000)
    }

    fn decode_flow_at(
        mode: GuestMode,
        software_interrupt_abi: SoftwareInterruptAbi,
        bytes: &[u8],
        ip: u64,
    ) -> Flow {
        let bitness = match mode {
            GuestMode::X86 => 32,
            GuestMode::X86_64 => 64,
        };
        let instruction = Decoder::with_ip(bitness, bytes, ip, DecoderOptions::NONE).decode();
        let instructions = [instruction];
        let blocks = [DecodedBlock::new(
            &instructions,
            crate::lift::BlockEntry::Primary,
        )];
        Cfg::build(&blocks, mode, software_interrupt_abi)
            .unwrap()
            .flow(0)
            .unwrap()
    }
}
