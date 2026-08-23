//! Instruction safety filter for differential cross-checking.
//!
//! Classifies decoded instructions as safe/unsafe for generation and determines
//! whether they access memory. Control-flow instructions that crosscheck can drive
//! deterministically are treated as safe and classified explicitly.

use iced_x86::{Code, FlowControl, Instruction, OpKind};

/// Why an instruction was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RejectReason {
    /// Privileged or system instruction.
    Privileged,
    /// Non-deterministic (RDTSC, RDRAND, CPUID, etc.).
    NonDeterministic,
    /// Control flow outside the supported crosscheck model.
    ControlFlow,
    /// OS-mediated control flow with host-visible side effects.
    OsMediated,
    /// Segment or far operations.
    Segment,
    /// String instructions (REP-prefixed complexity).
    StringOp,
    /// I/O instructions.
    IoPort,
    /// x87 FPU (not yet supported in crosscheck).
    X87,
    /// SIMD/SSE/AVX (not yet supported in crosscheck).
    Simd,
    /// Architecturally invalid encoding in all modes.
    InvalidEncoding,
    /// Architecturally invalid legacy encoding in 64-bit mode.
    ModeInvalid,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemoryAccess {
    None,
    Read,
    Write,
    ReadWrite,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ControlFlowKind {
    ConditionalBranch,
    DirectJump,
    IndirectJump,
    DirectCall,
    IndirectCall,
    Return,
    Trap,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SafeKind {
    StraightLine,
    ControlFlow(ControlFlowKind),
}

/// Classification result for a decoded instruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FilterResult {
    /// Safe to generate.
    Safe {
        kind: SafeKind,
        memory: MemoryAccess,
    },
    /// Rejected with reason.
    Rejected(RejectReason),
}

pub fn is_os_mediated_code(code: Code) -> bool {
    matches!(
        code,
        Code::Syscall
            | Code::Sysenter
            | Code::Sysexitd
            | Code::Sysexitq
            | Code::Sysretd
            | Code::Sysretq
    )
}

impl FilterResult {
    /// Whether this instruction passed the filter.
    pub fn is_safe(&self) -> bool {
        !matches!(self, Self::Rejected(_))
    }

    /// Whether this instruction accesses memory.
    pub fn uses_memory(&self) -> bool {
        matches!(
            self,
            Self::Safe {
                memory: MemoryAccess::Read | MemoryAccess::Write | MemoryAccess::ReadWrite,
                ..
            }
        )
    }

    /// The safe execution category, if any.
    pub fn safe_kind(self) -> Option<SafeKind> {
        match self {
            Self::Safe { kind, .. } => Some(kind),
            Self::Rejected(_) => None,
        }
    }
}

/// Classify an instruction for generation safety.
pub fn classify(inst: &Instruction) -> FilterResult {
    if is_architecturally_invalid_encoding(inst.code()) {
        return FilterResult::Rejected(RejectReason::InvalidEncoding);
    }

    if is_architecturally_invalid_in_long_mode(inst.code()) {
        return FilterResult::Rejected(RejectReason::ModeInvalid);
    }

    if let Some(result) = classify_string_op(inst.code()) {
        return result;
    }

    if is_blacklisted_code(inst.code()) {
        return categorize_blacklist(inst.code());
    }

    match inst.flow_control() {
        FlowControl::Next => FilterResult::Safe {
            kind: SafeKind::StraightLine,
            memory: detect_memory_access(inst),
        },
        FlowControl::ConditionalBranch => FilterResult::Safe {
            kind: SafeKind::ControlFlow(ControlFlowKind::ConditionalBranch),
            memory: MemoryAccess::None,
        },
        FlowControl::UnconditionalBranch => FilterResult::Safe {
            kind: SafeKind::ControlFlow(ControlFlowKind::DirectJump),
            memory: MemoryAccess::None,
        },
        FlowControl::IndirectBranch => FilterResult::Safe {
            kind: SafeKind::ControlFlow(ControlFlowKind::IndirectJump),
            memory: control_flow_memory_access(inst),
        },
        FlowControl::Call => {
            if is_os_mediated_code(inst.code()) {
                FilterResult::Rejected(RejectReason::OsMediated)
            } else {
                FilterResult::Safe {
                    kind: SafeKind::ControlFlow(ControlFlowKind::DirectCall),
                    memory: MemoryAccess::None,
                }
            }
        }
        FlowControl::IndirectCall => FilterResult::Safe {
            kind: SafeKind::ControlFlow(ControlFlowKind::IndirectCall),
            memory: control_flow_memory_access(inst),
        },
        FlowControl::Return => FilterResult::Safe {
            kind: SafeKind::ControlFlow(if is_far_return(inst.code()) {
                ControlFlowKind::Trap
            } else {
                ControlFlowKind::Return
            }),
            memory: MemoryAccess::None,
        },
        FlowControl::Interrupt => classify_interrupt(inst),
        FlowControl::Exception => FilterResult::Safe {
            kind: SafeKind::ControlFlow(ControlFlowKind::Trap),
            memory: MemoryAccess::None,
        },
        _ => FilterResult::Rejected(RejectReason::ControlFlow),
    }
}

/// iced-x86 can decode some legacy near-control-flow forms while running the
/// decoder in 64-bit mode. Intel's opcode tables mark these encodings as not
/// supported / not encodable in long mode, so crosscheck must exclude them from
/// the 64-bit reference model.
pub fn is_architecturally_invalid_in_long_mode(code: Code) -> bool {
    matches!(
        code,
        Code::Jo_rel16
            | Code::Jno_rel16
            | Code::Jb_rel16
            | Code::Jae_rel16
            | Code::Je_rel16
            | Code::Jne_rel16
            | Code::Jbe_rel16
            | Code::Ja_rel16
            | Code::Js_rel16
            | Code::Jns_rel16
            | Code::Jp_rel16
            | Code::Jnp_rel16
            | Code::Jl_rel16
            | Code::Jge_rel16
            | Code::Jle_rel16
            | Code::Jg_rel16
            | Code::Jo_rel8_16
            | Code::Jno_rel8_16
            | Code::Jb_rel8_16
            | Code::Jae_rel8_16
            | Code::Je_rel8_16
            | Code::Jne_rel8_16
            | Code::Jbe_rel8_16
            | Code::Ja_rel8_16
            | Code::Js_rel8_16
            | Code::Jns_rel8_16
            | Code::Jp_rel8_16
            | Code::Jnp_rel8_16
            | Code::Jl_rel8_16
            | Code::Jge_rel8_16
            | Code::Jle_rel8_16
            | Code::Jg_rel8_16
            | Code::Loopne_rel8_16_ECX
            | Code::Loopne_rel8_16_RCX
            | Code::Loope_rel8_16_ECX
            | Code::Loope_rel8_16_RCX
            | Code::Loop_rel8_16_ECX
            | Code::Loop_rel8_16_RCX
            | Code::Jecxz_rel8_16
            | Code::Jrcxz_rel8_16
            | Code::Jmp_rel8_16
            | Code::Jmp_rel16
            | Code::Call_rel16
            | Code::Jmp_rm16
            | Code::Jmp_rm32
            | Code::Call_rm16
            | Code::Call_rm32
            | Code::Call_m1616
            | Code::Call_m1632
            | Code::Call_m1664
            | Code::Jmp_m1616
            | Code::Jmp_m1632
            | Code::Jmp_m1664
    )
}

pub fn is_architecturally_invalid_encoding(code: Code) -> bool {
    matches!(
        code,
        Code::Test_rm8_imm8_F6r1
            | Code::Test_rm16_imm16_F7r1
            | Code::Test_rm32_imm32_F7r1
            | Code::Test_rm64_imm32_F7r1
            // Intel only documents 32-bit and 64-bit BSWAP. The 0x66-prefixed
            // form is not architecturally stable across implementations.
            | Code::Bswap_r16
            | Code::Ud0
    )
}

fn classify_string_op(code: Code) -> Option<FilterResult> {
    let memory = match code {
        Code::Movsb_m8_m8 | Code::Movsw_m16_m16 | Code::Movsd_m32_m32 | Code::Movsq_m64_m64 => {
            MemoryAccess::ReadWrite
        }
        Code::Cmpsb_m8_m8 | Code::Cmpsw_m16_m16 | Code::Cmpsd_m32_m32 | Code::Cmpsq_m64_m64 => {
            MemoryAccess::Read
        }
        Code::Stosb_m8_AL | Code::Stosw_m16_AX | Code::Stosd_m32_EAX | Code::Stosq_m64_RAX => {
            MemoryAccess::Write
        }
        Code::Lodsb_AL_m8
        | Code::Lodsw_AX_m16
        | Code::Lodsd_EAX_m32
        | Code::Lodsq_RAX_m64
        | Code::Scasb_AL_m8
        | Code::Scasw_AX_m16
        | Code::Scasd_EAX_m32
        | Code::Scasq_RAX_m64 => MemoryAccess::Read,
        _ => return None,
    };

    Some(FilterResult::Safe {
        kind: SafeKind::StraightLine,
        memory,
    })
}

fn classify_interrupt(inst: &Instruction) -> FilterResult {
    match inst.code() {
        Code::Int3 => FilterResult::Safe {
            kind: SafeKind::ControlFlow(ControlFlowKind::Trap),
            memory: MemoryAccess::None,
        },
        Code::Int_imm8 if matches!(inst.immediate8(), 1 | 3) => FilterResult::Safe {
            kind: SafeKind::ControlFlow(ControlFlowKind::Trap),
            memory: MemoryAccess::None,
        },
        _ => FilterResult::Rejected(RejectReason::OsMediated),
    }
}

fn detect_memory_access(inst: &Instruction) -> MemoryAccess {
    let mut reads = false;
    let mut writes = false;
    for i in 0..inst.op_count() {
        if is_memory(inst.op_kind(i)) {
            if i == 0 {
                writes = true;
            } else {
                reads = true;
            }
        }
    }
    if writes && inst.op_count() > 1 {
        reads = true;
    }
    match (reads, writes) {
        (false, false) => MemoryAccess::None,
        (true, false) => MemoryAccess::Read,
        (false, true) => MemoryAccess::Write,
        (true, true) => MemoryAccess::ReadWrite,
    }
}

fn control_flow_memory_access(inst: &Instruction) -> MemoryAccess {
    if (0..inst.op_count()).any(|i| is_memory(inst.op_kind(i))) {
        MemoryAccess::Read
    } else {
        MemoryAccess::None
    }
}

fn is_memory(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Memory
            | OpKind::MemorySegSI
            | OpKind::MemorySegESI
            | OpKind::MemorySegRSI
            | OpKind::MemorySegDI
            | OpKind::MemorySegEDI
            | OpKind::MemorySegRDI
            | OpKind::MemoryESDI
            | OpKind::MemoryESEDI
            | OpKind::MemoryESRDI
    )
}

fn is_far_return(code: Code) -> bool {
    matches!(
        code,
        Code::Retfw_imm16
            | Code::Retfd_imm16
            | Code::Retfq_imm16
            | Code::Retfw
            | Code::Retfd
            | Code::Retfq
    )
}

fn is_segment_state_blacklisted(code: Code) -> bool {
    is_far_return(code)
        || matches!(
            code,
            // IRET restores CS/RFLAGS and may also restore SS/RSP on privilege
            // transitions. The native single-step harness cannot provide a
            // stable user-mode baseline for that OS-owned frame semantics.
            Code::Iretw
                | Code::Iretd
                | Code::Iretq
                // STR exposes the host task-register selector in the native
                // reference process. cross86 keeps this as guest segment state,
                // so it is not a stable differential-cross-checking oracle.
                | Code::Str_rm16
                | Code::Str_r32m16
                | Code::Str_r64m16
                | Code::Pushw_ES
                | Code::Pushd_ES
                | Code::Popw_ES
                | Code::Popd_ES
                | Code::Pushw_CS
                | Code::Pushd_CS
                | Code::Pushw_SS
                | Code::Pushd_SS
                | Code::Popw_SS
                | Code::Popd_SS
                | Code::Pushw_DS
                | Code::Pushd_DS
                | Code::Popw_DS
                | Code::Popd_DS
                | Code::Pushw_GS
                | Code::Pushd_GS
                | Code::Pushq_GS
                | Code::Pushw_FS
                | Code::Pushd_FS
                | Code::Pushq_FS
                | Code::Popw_GS
                | Code::Popd_GS
                | Code::Popq_GS
                | Code::Popw_FS
                | Code::Popd_FS
                | Code::Popq_FS
                | Code::Mov_rm16_Sreg
                | Code::Mov_r32m16_Sreg
                | Code::Mov_r64m16_Sreg
                | Code::Mov_Sreg_rm16
                | Code::Mov_Sreg_r32m16
                | Code::Mov_Sreg_r64m16
                | Code::Lss_r16_m1616
                | Code::Lss_r32_m1632
                | Code::Lss_r64_m1664
                | Code::Lfs_r16_m1616
                | Code::Lfs_r32_m1632
                | Code::Lfs_r64_m1664
                | Code::Lgs_r16_m1616
                | Code::Lgs_r32_m1632
                | Code::Lgs_r64_m1664
        )
}

fn is_virtualization_code(code: Code) -> bool {
    matches!(
        code,
        Code::Vmcall
            | Code::Vmlaunch
            | Code::Vmresume
            | Code::Vmxoff
            | Code::Vmfunc
            | Code::Vmrunw
            | Code::Vmrund
            | Code::Vmrunq
            | Code::Vmmcall
            | Code::Vmloadw
            | Code::Vmloadd
            | Code::Vmloadq
            | Code::Vmsavew
            | Code::Vmsaved
            | Code::Vmsaveq
            | Code::Vmread_rm32_r32
            | Code::Vmread_rm64_r64
            | Code::Vmwrite_r32_rm32
            | Code::Vmwrite_r64_rm64
            | Code::Vmptrld_m64
            | Code::Vmclear_m64
            | Code::Vmxon_m64
            | Code::Vmptrst_m64
            | Code::Invept_r32_m128
            | Code::Invept_r64_m128
            | Code::Invvpid_r32_m128
            | Code::Invvpid_r64_m128
            | Code::Vmgexit
            | Code::Vmgexit_F2
    )
}

fn is_blacklisted_code(code: Code) -> bool {
    if is_segment_state_blacklisted(code) || is_virtualization_code(code) {
        return true;
    }

    matches!(
        code,
        // Non-deterministic
        Code::Rdtsc
            | Code::Rdtscp
            | Code::Rdrand_r16
            | Code::Rdrand_r32
            | Code::Rdrand_r64
            | Code::Rdseed_r16
            | Code::Rdseed_r32
            | Code::Rdseed_r64
            | Code::Cpuid
            // Privileged / system
            | Code::Hlt
            | Code::Cli
            | Code::Sti
            | Code::Invd
            | Code::Wbinvd
            | Code::Wrmsr
            | Code::Rdmsr
            // OS-mediated transitions are not stable inside the user-space
            // lockstep harness.
            | Code::Syscall
            | Code::Sysenter
            | Code::Sysexitd
            | Code::Sysexitq
            | Code::Sysretd
            | Code::Sysretq
            // I/O
            | Code::In_AL_DX
            | Code::In_AX_DX
            | Code::In_EAX_DX
            | Code::In_AL_imm8
            | Code::In_AX_imm8
            | Code::In_EAX_imm8
            | Code::Out_DX_AL
            | Code::Out_DX_AX
            | Code::Out_DX_EAX
            | Code::Out_imm8_AL
            | Code::Out_imm8_AX
            | Code::Out_imm8_EAX
            // String ops (REP complexity)
            | Code::Movsb_m8_m8
            | Code::Movsw_m16_m16
            | Code::Movsd_m32_m32
            | Code::Movsq_m64_m64
            | Code::Stosb_m8_AL
            | Code::Stosw_m16_AX
            | Code::Stosd_m32_EAX
            | Code::Stosq_m64_RAX
            | Code::Lodsb_AL_m8
            | Code::Lodsw_AX_m16
            | Code::Lodsd_EAX_m32
            | Code::Lodsq_RAX_m64
            | Code::Scasb_AL_m8
            | Code::Scasw_AX_m16
            | Code::Scasd_EAX_m32
            | Code::Scasq_RAX_m64
            | Code::Cmpsb_m8_m8
            | Code::Cmpsw_m16_m16
            | Code::Cmpsd_m32_m32
            | Code::Cmpsq_m64_m64
            // Segment
            | Code::Pushw_ES
            | Code::Pushd_ES
            | Code::Popw_ES
            | Code::Popd_ES
            | Code::Pushw_CS
            | Code::Pushd_CS
            | Code::Pushw_SS
            | Code::Pushd_SS
            | Code::Popw_SS
            | Code::Popd_SS
            | Code::Pushw_DS
            | Code::Pushd_DS
            | Code::Popw_DS
            | Code::Popd_DS
            | Code::Pushw_GS
            | Code::Pushd_GS
            | Code::Pushq_GS
            | Code::Pushw_FS
            | Code::Pushd_FS
            | Code::Pushq_FS
            | Code::Popw_GS
            | Code::Popd_GS
            | Code::Popq_GS
            | Code::Popw_FS
            | Code::Popd_FS
            | Code::Popq_FS
    )
}

fn categorize_blacklist(code: Code) -> FilterResult {
    let code_name = format!("{code:?}");
    if code_name.starts_with("Rd") || code == Code::Cpuid {
        return FilterResult::Rejected(RejectReason::NonDeterministic);
    }
    if code_name.starts_with("In") || code_name.starts_with("Out") {
        return FilterResult::Rejected(RejectReason::IoPort);
    }
    if is_os_mediated_code(code) {
        return FilterResult::Rejected(RejectReason::OsMediated);
    }
    if is_segment_state_blacklisted(code) {
        return FilterResult::Rejected(RejectReason::Segment);
    }
    FilterResult::Rejected(RejectReason::Privileged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::Instruction;

    #[test]
    fn rejects_legacy_near_control_flow_in_long_mode() {
        let inst = Instruction::with_branch(Code::Jmp_rel16, 0x1234).expect("jmp rel16");
        assert_eq!(
            classify(&inst),
            FilterResult::Rejected(RejectReason::ModeInvalid)
        );

        let inst = Instruction::with1(Code::Call_rm16, iced_x86::Register::AX).expect("call rm16");
        assert_eq!(
            classify(&inst),
            FilterResult::Rejected(RejectReason::ModeInvalid)
        );
    }

    #[test]
    fn rejects_invalid_test_slash_one_encodings() {
        let inst = Instruction::with2(
            Code::Test_rm32_imm32_F7r1,
            iced_x86::Register::EBP,
            0x1234_5678u32,
        )
        .expect("test /1");
        assert_eq!(
            classify(&inst),
            FilterResult::Rejected(RejectReason::InvalidEncoding)
        );
    }

    #[test]
    fn rejects_bswap_r16_as_invalid_encoding() {
        let inst = Instruction::with1(Code::Bswap_r16, iced_x86::Register::BX).expect("bswap r16");
        assert_eq!(
            classify(&inst),
            FilterResult::Rejected(RejectReason::InvalidEncoding)
        );
    }

    #[test]
    fn rejects_os_mediated_system_transitions() {
        for code in [
            Code::Syscall,
            Code::Sysenter,
            Code::Sysexitd,
            Code::Sysexitq,
            Code::Sysretd,
            Code::Sysretq,
        ] {
            let inst = Instruction::with(code);
            assert_eq!(
                classify(&inst),
                FilterResult::Rejected(RejectReason::OsMediated),
                "{code:?}"
            );
        }
    }

    #[test]
    fn rejects_virtualization_instructions_as_privileged() {
        let vmwrite = Instruction::with2(
            Code::Vmwrite_r64_rm64,
            iced_x86::Register::RBX,
            iced_x86::Register::RCX,
        )
        .expect("vmwrite rbx, rcx");
        assert_eq!(
            classify(&vmwrite),
            FilterResult::Rejected(RejectReason::Privileged)
        );

        let vmcall = Instruction::with(Code::Vmcall);
        assert_eq!(
            classify(&vmcall),
            FilterResult::Rejected(RejectReason::Privileged)
        );
    }

    #[test]
    fn rejects_interrupt_returns_as_segment_state() {
        for code in [Code::Iretw, Code::Iretd, Code::Iretq] {
            let inst = Instruction::with(code);
            assert_eq!(
                classify(&inst),
                FilterResult::Rejected(RejectReason::Segment),
                "{code:?}"
            );
        }
    }

    #[test]
    fn rejects_store_task_register_as_segment_state() {
        for code in [Code::Str_rm16, Code::Str_r32m16, Code::Str_r64m16] {
            let inst = Instruction::with1(code, iced_x86::Register::EBX).expect("str ebx");
            assert_eq!(
                classify(&inst),
                FilterResult::Rejected(RejectReason::Segment),
                "{code:?}"
            );
        }
    }

    #[test]
    fn movsw_and_movsd_are_treated_as_safe_read_write_string_ops() {
        for code in [Code::Movsw_m16_m16, Code::Movsd_m32_m32] {
            let inst = match code {
                Code::Movsw_m16_m16 => Instruction::with_movsw(
                    64,
                    iced_x86::Register::None,
                    iced_x86::RepPrefixKind::None,
                )
                .expect("movsw"),
                Code::Movsd_m32_m32 => Instruction::with_movsd(
                    64,
                    iced_x86::Register::None,
                    iced_x86::RepPrefixKind::None,
                )
                .expect("movsd"),
                _ => unreachable!(),
            };
            assert_eq!(
                classify(&inst),
                FilterResult::Safe {
                    kind: SafeKind::StraightLine,
                    memory: MemoryAccess::ReadWrite,
                }
            );
        }
    }

    #[test]
    fn implicit_rdi_masked_store_is_classified_as_memory() {
        let inst = Instruction::with3(
            Code::VEX_Vmaskmovdqu_rDI_xmm_xmm,
            iced_x86::MemoryOperand::with_base(iced_x86::Register::RDI),
            iced_x86::Register::XMM1,
            iced_x86::Register::XMM2,
        )
        .expect("vmaskmovdqu");
        assert_eq!(
            classify(&inst),
            FilterResult::Safe {
                kind: SafeKind::StraightLine,
                memory: MemoryAccess::ReadWrite,
            }
        );
    }
}
