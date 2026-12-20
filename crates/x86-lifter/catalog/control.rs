use iced_x86::{Code, FlowControl, Mnemonic};

use aarch64_ir::Signedness;

use super::{InstClass, LoopSem, operands::Operands};

pub(super) fn classify(code: Code, operands: Operands<'_>) -> Option<InstClass> {
    if code == Code::Int3 {
        return Some(InstClass::Trap(aarch64_ir::TrapKind::Breakpoint));
    }
    if code == Code::Int1 {
        return Some(InstClass::Trap(aarch64_ir::TrapKind::Debug));
    }
    if code == Code::Into {
        return Some(InstClass::Into);
    }
    if matches!(
        code,
        Code::Ud0
            | Code::Ud0_r16_rm16
            | Code::Ud0_r32_rm32
            | Code::Ud0_r64_rm64
            | Code::Ud1_r16_rm16
            | Code::Ud1_r32_rm32
            | Code::Ud1_r64_rm64
    ) {
        return Some(InstClass::Trap(aarch64_ir::TrapKind::InvalidOpcode));
    }
    if matches!(
        code,
        Code::Ftstp | Code::Frint2 | Code::Frichop | Code::Frinear
    ) {
        return Some(InstClass::Trap(aarch64_ir::TrapKind::InvalidOpcode));
    }
    if matches!(
        code,
        Code::Call_ptr1616 | Code::Call_ptr1632 | Code::Call_m1616 | Code::Call_m1632
    ) {
        return Some(InstClass::Trap(aarch64_ir::TrapKind::InvalidOpcode));
    }
    if code == Code::Call_m1664 {
        return Some(InstClass::Trap(aarch64_ir::TrapKind::GeneralProtection {
            error_code: 0,
        }));
    }
    if matches!(
        code,
        Code::Xabort_imm8
            | Code::Xbegin_rel16
            | Code::Xbegin_rel32
            | Code::Xend
            | Code::Xtest
            | Code::Rdpkru
            | Code::Wrpkru
            | Code::Monitorq
            | Code::Mwait
            | Code::Vmcall
            | Code::Vmmcall
    ) {
        return Some(InstClass::Trap(aarch64_ir::TrapKind::InvalidOpcode));
    }
    if matches!(
        code,
        Code::Rdpmc
            | Code::Sysenter
            | Code::Invd
            | Code::Wbinvd
            | Code::Wbnoinvd
            | Code::Clts
            | Code::Rdmsr
            | Code::Wrmsr
            | Code::Invlpg_m
            | Code::Swapgs
            | Code::Sysretd
            | Code::Sysretq
            | Code::Sysexitd
            | Code::Sysexitq
            | Code::Lgdt_m1632_16
            | Code::Lgdt_m1632
            | Code::Lgdt_m1664
            | Code::Lidt_m1632_16
            | Code::Lidt_m1632
            | Code::Lidt_m1664
            | Code::Lldt_rm16
            | Code::Lldt_r32m16
            | Code::Lldt_r64m16
            | Code::Ltr_rm16
            | Code::Ltr_r32m16
            | Code::Ltr_r64m16
            | Code::Lmsw_rm16
            | Code::Lmsw_r32m16
            | Code::Lmsw_r64m16
            | Code::Mov_r32_cr
            | Code::Mov_r64_cr
            | Code::Mov_cr_r32
            | Code::Mov_cr_r64
            | Code::Mov_r32_dr
            | Code::Mov_r64_dr
            | Code::Mov_dr_r32
            | Code::Mov_dr_r64
    ) {
        return Some(InstClass::Trap(aarch64_ir::TrapKind::GeneralProtection {
            error_code: 0,
        }));
    }
    if matches!(
        code,
        Code::Cli
            | Code::Sti
            | Code::In_AL_imm8
            | Code::In_AX_imm8
            | Code::In_EAX_imm8
            | Code::In_AL_DX
            | Code::In_AX_DX
            | Code::In_EAX_DX
            | Code::Insb_m8_DX
            | Code::Insw_m16_DX
            | Code::Insd_m32_DX
            | Code::Out_imm8_AL
            | Code::Out_imm8_AX
            | Code::Out_imm8_EAX
            | Code::Out_DX_AL
            | Code::Out_DX_AX
            | Code::Out_DX_EAX
            | Code::Outsb_DX_m8
            | Code::Outsw_DX_m16
            | Code::Outsd_DX_m32
    ) {
        return Some(InstClass::Trap(aarch64_ir::TrapKind::GeneralProtection {
            error_code: 0,
        }));
    }
    if code == Code::Hlt {
        return Some(InstClass::Trap(aarch64_ir::TrapKind::GeneralProtection {
            error_code: 0,
        }));
    }
    if code == Code::Int_imm8 {
        return Some(InstClass::SoftwareInterrupt);
    }
    if code == Code::Ud2 {
        return Some(InstClass::EnvironmentCall);
    }
    if code == Code::Syscall {
        return Some(InstClass::Syscall);
    }
    if matches!(
        code,
        Code::Mov_Sreg_rm16 | Code::Mov_Sreg_r32m16 | Code::Mov_Sreg_r64m16
    ) {
        return Some(InstClass::WriteSegmentSelector);
    }
    if code == Code::Cpuid {
        return Some(InstClass::Cpuid);
    }
    if code == Code::Xgetbv {
        return Some(InstClass::Xgetbv);
    }
    if matches!(
        code,
        Code::Xsave_mem | Code::Xsave64_mem | Code::Xsaveopt_mem | Code::Xsaveopt64_mem
    ) {
        return Some(InstClass::Xsave(aarch64_ir::XsaveFormat::Standard));
    }
    if matches!(code, Code::Xsavec_mem | Code::Xsavec64_mem) {
        return Some(InstClass::Xsave(aarch64_ir::XsaveFormat::Compact));
    }
    if matches!(code, Code::Xrstor_mem | Code::Xrstor64_mem) {
        return Some(InstClass::Xrstor);
    }
    let state_transfer = match code {
        Code::Fxsave_m512byte | Code::Fxsave64_m512byte => {
            Some(InstClass::StateSave(aarch64_ir::LegacyStateFormat::Fx))
        }
        Code::Fxrstor_m512byte | Code::Fxrstor64_m512byte => {
            Some(InstClass::StateRestore(aarch64_ir::LegacyStateFormat::Fx))
        }
        Code::Fnsave_m94byte | Code::Fsave_m94byte => {
            Some(InstClass::StateSave(aarch64_ir::LegacyStateFormat::X87Word))
        }
        Code::Fnsave_m108byte | Code::Fsave_m108byte => Some(InstClass::StateSave(
            aarch64_ir::LegacyStateFormat::X87Dword,
        )),
        Code::Frstor_m94byte => Some(InstClass::StateRestore(
            aarch64_ir::LegacyStateFormat::X87Word,
        )),
        Code::Frstor_m108byte => Some(InstClass::StateRestore(
            aarch64_ir::LegacyStateFormat::X87Dword,
        )),
        _ => None,
    };
    if state_transfer.is_some() {
        return state_transfer;
    }
    if matches!(code, Code::Iretd | Code::Iretq) {
        return Some(InstClass::InterruptReturn);
    }
    let divide = match code {
        Code::Div_rm8 | Code::Div_rm16 | Code::Div_rm32 | Code::Div_rm64 => {
            Some(Signedness::Unsigned)
        }
        Code::Idiv_rm8 | Code::Idiv_rm16 | Code::Idiv_rm32 | Code::Idiv_rm64 => {
            Some(Signedness::Signed)
        }
        _ => None,
    };
    if let Some(signedness) = divide {
        return Some(InstClass::IntegerDivide(signedness));
    }
    if code.is_jcc_short_or_near() {
        return Some(InstClass::ConditionalJump);
    }
    let loop_semantic = match code.mnemonic() {
        Mnemonic::Loop => Some(LoopSem::Always),
        Mnemonic::Loope => Some(LoopSem::Equal),
        Mnemonic::Loopne => Some(LoopSem::NotEqual),
        _ => None,
    };
    if let Some(semantic) = loop_semantic {
        return Some(InstClass::Loop(semantic));
    }
    if matches!(
        code.mnemonic(),
        Mnemonic::Jcxz | Mnemonic::Jecxz | Mnemonic::Jrcxz
    ) {
        return Some(InstClass::ConditionalJump);
    }
    let class = match code.flow_control() {
        FlowControl::UnconditionalBranch | FlowControl::IndirectBranch
            if code.mnemonic() == Mnemonic::Jmp =>
        {
            if operands.is_near_branch(0) {
                InstClass::DirectJump
            } else if operands.scalar(0).is_some() {
                InstClass::IndirectJump
            } else {
                InstClass::Unsupported
            }
        }
        FlowControl::Call | FlowControl::IndirectCall => match code {
            Code::Call_rel16
            | Code::Call_rel32_32
            | Code::Call_rel32_64
            | Code::Call_rm16
            | Code::Call_rm32
            | Code::Call_rm64 => InstClass::Call,
            _ => InstClass::Unsupported,
        },
        FlowControl::Return => match code {
            Code::Retnw
            | Code::Retnw_imm16
            | Code::Retnd
            | Code::Retnd_imm16
            | Code::Retnq
            | Code::Retnq_imm16 => InstClass::Return,
            Code::Retfw
            | Code::Retfw_imm16
            | Code::Retfd
            | Code::Retfd_imm16
            | Code::Retfq
            | Code::Retfq_imm16 => InstClass::FarReturn,
            _ => InstClass::Unsupported,
        },
        FlowControl::Next => return None,
        _ => InstClass::Unsupported,
    };
    Some(class)
}
