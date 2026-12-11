use super::*;
use crate::support::is_terminator;
use crate::{AdxSem, BitTestSem, DescriptorTableSem, TimestampSem};

#[test]
fn classifies_scalar_and_control_families_exactly() {
    assert_eq!(
        instruction_class(Code::Add_rm64_r64),
        InstClass::Binary(BinarySem::Add)
    );
    for (code, semantic) in [
        (Code::Adcx_r32_rm32, AdxSem::Carry),
        (Code::Adcx_r64_rm64, AdxSem::Carry),
        (Code::Adox_r32_rm32, AdxSem::Overflow),
        (Code::Adox_r64_rm64, AdxSem::Overflow),
    ] {
        assert_eq!(instruction_class(code), InstClass::Adx(semantic));
    }
    assert_eq!(instruction_class(Code::Mov_r64_imm64), InstClass::Mov);
    assert_eq!(
        instruction_class(Code::Movnti_m32_r32),
        InstClass::StoreNonTemporal
    );
    assert_eq!(
        instruction_class(Code::Movnti_m64_r64),
        InstClass::StoreNonTemporal
    );
    assert_eq!(
        instruction_class(Code::Movsq_m64_m64),
        InstClass::StringCopy(aarch64_ir::AccessSize::Qword)
    );
    for (code, size) in [
        (Code::Lodsb_AL_m8, aarch64_ir::AccessSize::Byte),
        (Code::Lodsw_AX_m16, aarch64_ir::AccessSize::Word),
        (Code::Lodsd_EAX_m32, aarch64_ir::AccessSize::Dword),
        (Code::Lodsq_RAX_m64, aarch64_ir::AccessSize::Qword),
    ] {
        assert_eq!(instruction_class(code), InstClass::StringLoad(size));
    }
    assert_ne!(
        instruction_class(Code::Movsd_xmm_xmmm64),
        InstClass::StringCopy(aarch64_ir::AccessSize::Dword)
    );
    assert_eq!(instruction_class(Code::Endbr32), InstClass::Nop);
    assert_eq!(instruction_class(Code::Endbr64), InstClass::Nop);
    assert_eq!(
        instruction_class(Code::Rdtsc),
        InstClass::ReadTimestamp(TimestampSem::Counter)
    );
    assert_eq!(
        instruction_class(Code::Rdtscp),
        InstClass::ReadTimestamp(TimestampSem::CounterAux)
    );
    assert_eq!(instruction_class(Code::Umonitor_r16), InstClass::Umonitor);
    assert_eq!(instruction_class(Code::Umonitor_r64), InstClass::Umonitor);
    assert_eq!(instruction_class(Code::Umwait_r32), InstClass::Umwait);
    assert_eq!(instruction_class(Code::Umwait_r64), InstClass::Umwait);
    assert_eq!(instruction_class(Code::Tpause_r32), InstClass::Tpause);
    assert_eq!(instruction_class(Code::Tpause_r64), InstClass::Tpause);
    assert_eq!(
        instruction_class(Code::Rdpid_r32),
        InstClass::ReadProcessorId
    );
    assert_eq!(
        instruction_class(Code::Rdpid_r64),
        InstClass::ReadProcessorId
    );
    assert_eq!(instruction_class(Code::Xlat_m8), InstClass::Xlat);
    assert_eq!(
        instruction_class(Code::Rdrand_r64),
        InstClass::Random(aarch64_ir::RandomKind::Random)
    );
    assert_eq!(
        instruction_class(Code::Rdseed_r32),
        InstClass::Random(aarch64_ir::RandomKind::Seed)
    );
    assert_eq!(
        instruction_class(Code::Lfence),
        InstClass::Fence(aarch64_ir::FenceKind::Load)
    );
    assert_eq!(
        instruction_class(Code::Sfence),
        InstClass::Fence(aarch64_ir::FenceKind::Store)
    );
    assert_eq!(
        instruction_class(Code::Mfence),
        InstClass::Fence(aarch64_ir::FenceKind::Full)
    );
    for (code, operation) in [
        (
            Code::Clflush_m8,
            aarch64_ir::CacheLineOp::CleanInvalidateSync,
        ),
        (
            Code::Clflushopt_m8,
            aarch64_ir::CacheLineOp::CleanInvalidate,
        ),
        (Code::Clwb_m8, aarch64_ir::CacheLineOp::Clean),
    ] {
        assert_eq!(instruction_class(code), InstClass::CacheLine(operation),);
    }
    assert_eq!(
        instruction_class(Code::Mul_rm64),
        InstClass::WideMultiply(WideMultiplySem::Unsigned)
    );
    assert_eq!(
        instruction_class(Code::Imul_rm64),
        InstClass::WideMultiply(WideMultiplySem::Signed)
    );
    assert_eq!(
        instruction_class(Code::Pmovmskb_r32_xmm),
        InstClass::VectorByteMask
    );
    assert_eq!(instruction_class(Code::Cpuid), InstClass::Cpuid);
    assert_eq!(instruction_class(Code::Xgetbv), InstClass::Xgetbv);
    assert_eq!(
        instruction_class(Code::Xsave_mem),
        InstClass::Xsave(aarch64_ir::XsaveFormat::Standard)
    );
    assert_eq!(
        instruction_class(Code::Xsave64_mem),
        InstClass::Xsave(aarch64_ir::XsaveFormat::Standard)
    );
    assert_eq!(
        instruction_class(Code::Xsaveopt_mem),
        InstClass::Xsave(aarch64_ir::XsaveFormat::Standard)
    );
    assert_eq!(
        instruction_class(Code::Xsaveopt64_mem),
        InstClass::Xsave(aarch64_ir::XsaveFormat::Standard)
    );
    assert_eq!(
        instruction_class(Code::Xsavec_mem),
        InstClass::Xsave(aarch64_ir::XsaveFormat::Compact)
    );
    assert_eq!(
        instruction_class(Code::Xsavec64_mem),
        InstClass::Xsave(aarch64_ir::XsaveFormat::Compact)
    );
    assert_eq!(instruction_class(Code::Xrstor_mem), InstClass::Xrstor);
    assert_eq!(instruction_class(Code::Xrstor64_mem), InstClass::Xrstor);
    for code in [Code::Fxsave_m512byte, Code::Fxsave64_m512byte] {
        assert_eq!(
            instruction_class(code),
            InstClass::StateSave(aarch64_ir::LegacyStateFormat::Fx)
        );
    }
    for code in [Code::Fxrstor_m512byte, Code::Fxrstor64_m512byte] {
        assert_eq!(
            instruction_class(code),
            InstClass::StateRestore(aarch64_ir::LegacyStateFormat::Fx)
        );
    }
    for code in [Code::Fnsave_m94byte, Code::Fsave_m94byte] {
        assert_eq!(
            instruction_class(code),
            InstClass::StateSave(aarch64_ir::LegacyStateFormat::X87Word)
        );
    }
    for code in [Code::Fnsave_m108byte, Code::Fsave_m108byte] {
        assert_eq!(
            instruction_class(code),
            InstClass::StateSave(aarch64_ir::LegacyStateFormat::X87Dword)
        );
    }
    assert_eq!(
        instruction_class(Code::Frstor_m94byte),
        InstClass::StateRestore(aarch64_ir::LegacyStateFormat::X87Word)
    );
    assert_eq!(
        instruction_class(Code::Frstor_m108byte),
        InstClass::StateRestore(aarch64_ir::LegacyStateFormat::X87Dword)
    );
    for code in [Code::Fstenv_m14byte, Code::Fstenv_m28byte] {
        assert_eq!(instruction_class(code), InstClass::StoreX87Environment);
    }
    for code in [
        Code::Fstsw_m2byte,
        Code::Fstsw_AX,
        Code::Fnstdw_AX,
        Code::Fstdw_AX,
        Code::Fnstsg_AX,
        Code::Fstsg_AX,
    ] {
        assert_eq!(instruction_class(code), InstClass::X87StoreStatus);
    }
    assert_eq!(
        instruction_class(Code::Fstpnce_sti),
        InstClass::X87Store(crate::X87StoreSem::StorePop)
    );
    for code in [
        Code::Fneni,
        Code::Feni,
        Code::Fndisi,
        Code::Fdisi,
        Code::Fnsetpm,
        Code::Fsetpm,
        Code::Frstpm,
    ] {
        assert_eq!(instruction_class(code), InstClass::Nop);
    }
    for code in [Code::Ftstp, Code::Frint2, Code::Frichop, Code::Frinear] {
        assert_eq!(
            instruction_class(code),
            InstClass::Trap(aarch64_ir::TrapKind::InvalidOpcode)
        );
    }
    assert_eq!(
        instruction_class(Code::Fbld_m80bcd),
        InstClass::X87Load(crate::X87LoadSem::PackedBcd)
    );
    assert_eq!(
        instruction_class(Code::Fbstp_m80bcd),
        InstClass::X87Store(crate::X87StoreSem::PackedBcd)
    );
    assert_eq!(instruction_class(Code::Iretq), InstClass::InterruptReturn);
    assert_eq!(instruction_class(Code::Iretd), InstClass::InterruptReturn);
    for (code, signedness) in [
        (Code::Div_rm8, aarch64_ir::Signedness::Unsigned),
        (Code::Div_rm16, aarch64_ir::Signedness::Unsigned),
        (Code::Div_rm32, aarch64_ir::Signedness::Unsigned),
        (Code::Div_rm64, aarch64_ir::Signedness::Unsigned),
        (Code::Idiv_rm8, aarch64_ir::Signedness::Signed),
        (Code::Idiv_rm16, aarch64_ir::Signedness::Signed),
        (Code::Idiv_rm32, aarch64_ir::Signedness::Signed),
        (Code::Idiv_rm64, aarch64_ir::Signedness::Signed),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::IntegerDivide(signedness)
        );
    }
    assert_eq!(
        instruction_class(Code::Jne_rel32_64),
        InstClass::ConditionalJump
    );
    for code in [
        Code::Jcxz_rel8_16,
        Code::Jcxz_rel8_32,
        Code::Jecxz_rel8_16,
        Code::Jecxz_rel8_32,
        Code::Jecxz_rel8_64,
        Code::Jrcxz_rel8_16,
        Code::Jrcxz_rel8_64,
    ] {
        assert_eq!(instruction_class(code), InstClass::ConditionalJump);
    }
    for code in [
        Code::Call_rel16,
        Code::Call_rel32_32,
        Code::Call_rel32_64,
        Code::Call_rm16,
        Code::Call_rm32,
        Code::Call_rm64,
    ] {
        assert_eq!(instruction_class(code), InstClass::Call);
    }
    for code in [
        Code::Retnw,
        Code::Retnw_imm16,
        Code::Retnd,
        Code::Retnd_imm16,
        Code::Retnq,
        Code::Retnq_imm16,
    ] {
        assert_eq!(instruction_class(code), InstClass::Return);
    }
    for code in [
        Code::Retfw,
        Code::Retfw_imm16,
        Code::Retfd,
        Code::Retfd_imm16,
        Code::Retfq,
        Code::Retfq_imm16,
    ] {
        assert_eq!(instruction_class(code), InstClass::FarReturn);
    }
    assert_eq!(
        instruction_class(Code::Loop_rel8_64_RCX),
        InstClass::Loop(crate::LoopSem::Always)
    );
    assert_eq!(
        instruction_class(Code::Loope_rel8_64_RCX),
        InstClass::Loop(crate::LoopSem::Equal)
    );
    assert_eq!(
        instruction_class(Code::Loopne_rel8_64_RCX),
        InstClass::Loop(crate::LoopSem::NotEqual)
    );
    assert_eq!(instruction_class(Code::Pushfq), InstClass::PushFlags);
    assert_eq!(instruction_class(Code::Popfq), InstClass::PopFlags);
    assert_eq!(instruction_class(Code::Enterw_imm16_imm8), InstClass::Enter);
    assert_eq!(instruction_class(Code::Enterd_imm16_imm8), InstClass::Enter);
    assert_eq!(instruction_class(Code::Enterq_imm16_imm8), InstClass::Enter);
    for code in [Code::Popfw, Code::Popfd, Code::Popfq] {
        let mut inst = Instruction::default();
        inst.set_code(code);
        assert!(ends_block(&inst));
        assert!(!is_terminator(&inst));
    }
    let mut ldmxcsr = Instruction::default();
    ldmxcsr.set_code(Code::Ldmxcsr_m32);
    assert!(ends_block(&ldmxcsr));
    assert!(!is_terminator(&ldmxcsr));
    for (code, semantic) in [
        (Code::Aaa, LegacyAdjustSem::Aaa),
        (Code::Aad_imm8, LegacyAdjustSem::Aad),
        (Code::Aam_imm8, LegacyAdjustSem::Aam),
        (Code::Aas, LegacyAdjustSem::Aas),
        (Code::Daa, LegacyAdjustSem::Daa),
        (Code::Das, LegacyAdjustSem::Das),
        (Code::Salc, LegacyAdjustSem::Salc),
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::LegacyAdjust(semantic),
            "{code:?}"
        );
    }
    let mut aam = Instruction::default();
    aam.set_code(Code::Aam_imm8);
    aam.set_immediate8(10);
    let mut aam_zero = aam;
    aam_zero.set_immediate8(0);
    assert!(!ends_block(&aam));
    assert!(ends_block(&aam_zero));
    assert_eq!(
        instruction_class(Code::Int3),
        InstClass::Trap(aarch64_ir::TrapKind::Breakpoint)
    );
    for code in [
        Code::Ud0,
        Code::Ud0_r16_rm16,
        Code::Ud0_r32_rm32,
        Code::Ud0_r64_rm64,
        Code::Ud1_r16_rm16,
        Code::Ud1_r32_rm32,
        Code::Ud1_r64_rm64,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::Trap(aarch64_ir::TrapKind::InvalidOpcode)
        );
    }
    for code in [
        Code::Call_ptr1616,
        Code::Call_ptr1632,
        Code::Call_m1616,
        Code::Call_m1632,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::Trap(aarch64_ir::TrapKind::InvalidOpcode)
        );
    }
    for code in [
        Code::Xabort_imm8,
        Code::Xbegin_rel16,
        Code::Xbegin_rel32,
        Code::Xend,
        Code::Xtest,
        Code::Rdpkru,
        Code::Wrpkru,
        Code::Monitorq,
        Code::Mwait,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::Trap(aarch64_ir::TrapKind::InvalidOpcode)
        );
    }
    for code in [
        Code::Rdpmc,
        Code::Sysenter,
        Code::Invd,
        Code::Wbinvd,
        Code::Wbnoinvd,
        Code::Clts,
        Code::Rdmsr,
        Code::Wrmsr,
        Code::Invlpg_m,
        Code::Swapgs,
        Code::Sysretd,
        Code::Sysretq,
        Code::Sysexitd,
        Code::Sysexitq,
        Code::Lgdt_m1632_16,
        Code::Lgdt_m1632,
        Code::Lgdt_m1664,
        Code::Lidt_m1632_16,
        Code::Lidt_m1632,
        Code::Lidt_m1664,
        Code::Lldt_rm16,
        Code::Lldt_r32m16,
        Code::Lldt_r64m16,
        Code::Ltr_rm16,
        Code::Ltr_r32m16,
        Code::Ltr_r64m16,
        Code::Lmsw_rm16,
        Code::Lmsw_r32m16,
        Code::Lmsw_r64m16,
        Code::Mov_r32_cr,
        Code::Mov_r64_cr,
        Code::Mov_cr_r32,
        Code::Mov_cr_r64,
        Code::Mov_r32_dr,
        Code::Mov_r64_dr,
        Code::Mov_dr_r32,
        Code::Mov_dr_r64,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::Trap(aarch64_ir::TrapKind::GeneralProtection { error_code: 0 })
        );
    }
    for (bitness, bytes) in [
        (64, &[0x0f, 0x08][..]),       // invd
        (64, &[0x0f, 0x09][..]),       // wbinvd
        (64, &[0x0f, 0x00, 0xd0][..]), // lldt ax (Lldt_r32m16)
        (64, &[0x48, 0x0f, 0x00, 0xd0][..]), // lldt rax (Lldt_r64m16)
        (64, &[0x0f, 0x00, 0xd8][..]), // ltr ax (Ltr_r32m16)
        (64, &[0x0f, 0x01, 0xf0][..]), // lmsw ax (Lmsw_r32m16)
        (64, &[0x0f, 0x01, 0x10][..]), // lgdt [rax] (Lgdt_m1664)
        (32, &[0x66, 0x0f, 0x01, 0x10][..]), // lgdt [eax] (Lgdt_m1632_16)
        (32, &[0x66, 0x0f, 0x01, 0x18][..]), // lidt [eax] (Lidt_m1632_16)
        (64, &[0x0f, 0x20, 0xc0][..]), // mov rax, cr0
    ] {
        let mut decoder =
            iced_x86::Decoder::with_ip(bitness, bytes, 0x1000, iced_x86::DecoderOptions::NONE);
        let inst = decoder.decode();
        assert_eq!(
            instruction_class(inst.code()),
            InstClass::Trap(aarch64_ir::TrapKind::GeneralProtection { error_code: 0 }),
            "bitness={bitness} bytes={bytes:02x?} decoded={:?}",
            inst.code()
        );
    }
    for code in [Code::Rdsspd_r32, Code::Rdsspq_r64] {
        assert_eq!(instruction_class(code), InstClass::ReadShadowStackPointer);
    }
    for code in [
        Code::Rstorssp_m64,
        Code::Saveprevssp,
        Code::Incsspd_r32,
        Code::Incsspq_r64,
    ] {
        assert_eq!(instruction_class(code), InstClass::Nop);
    }
    for code in [Code::Wrssd_m32_r32, Code::Wrssq_m64_r64] {
        assert_eq!(instruction_class(code), InstClass::Mov);
    }
    for code in [Code::Sgdt_m1632_16, Code::Sgdt_m1632] {
        assert_eq!(
            instruction_class(code),
            InstClass::DescriptorTableStore(DescriptorTableSem::Gdt32)
        );
    }
    for code in [Code::Sidt_m1632_16, Code::Sidt_m1632] {
        assert_eq!(
            instruction_class(code),
            InstClass::DescriptorTableStore(DescriptorTableSem::Idt32)
        );
    }
    assert_eq!(
        instruction_class(Code::Sgdt_m1664),
        InstClass::DescriptorTableStore(DescriptorTableSem::Gdt64)
    );
    assert_eq!(
        instruction_class(Code::Sidt_m1664),
        InstClass::DescriptorTableStore(DescriptorTableSem::Idt64)
    );
    for code in [
        Code::Lsl_r16_rm16,
        Code::Lsl_r32_r32m16,
        Code::Lsl_r64_r64m16,
    ] {
        assert_eq!(instruction_class(code), InstClass::LoadSegmentLimit);
    }
    assert_eq!(
        instruction_class(Code::Call_m1664),
        InstClass::Trap(aarch64_ir::TrapKind::GeneralProtection { error_code: 0 })
    );
    for code in [
        Code::Cli,
        Code::Sti,
        Code::In_AL_imm8,
        Code::In_AX_imm8,
        Code::In_EAX_imm8,
        Code::In_AL_DX,
        Code::In_AX_DX,
        Code::In_EAX_DX,
        Code::Insb_m8_DX,
        Code::Insw_m16_DX,
        Code::Insd_m32_DX,
        Code::Out_imm8_AL,
        Code::Out_imm8_AX,
        Code::Out_imm8_EAX,
        Code::Out_DX_AL,
        Code::Out_DX_AX,
        Code::Out_DX_EAX,
        Code::Outsb_DX_m8,
        Code::Outsw_DX_m16,
        Code::Outsd_DX_m32,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::Trap(aarch64_ir::TrapKind::GeneralProtection { error_code: 0 })
        );
    }
    assert_eq!(instruction_class(Code::Jmp_rel32_64), InstClass::DirectJump);
    assert_eq!(
        instruction_class(Code::Shl_rm64_imm8),
        InstClass::Shift(ShiftSem::Left)
    );
    assert_eq!(
        instruction_class(Code::Shr_rm32_1),
        InstClass::Shift(ShiftSem::Right)
    );
    assert_eq!(
        instruction_class(Code::Sar_rm16_imm8),
        InstClass::Shift(ShiftSem::RightSigned)
    );
    assert_eq!(
        instruction_class(Code::Sal_rm8_1),
        InstClass::Shift(ShiftSem::Left)
    );
    assert_eq!(
        instruction_class(Code::Shl_rm64_CL),
        InstClass::Shift(ShiftSem::Left)
    );
    assert_eq!(
        instruction_class(Code::Shld_rm64_r64_imm8),
        InstClass::FunnelShift(ShiftSem::Left)
    );
    assert_eq!(
        instruction_class(Code::Shrd_rm32_r32_CL),
        InstClass::FunnelShift(ShiftSem::Right)
    );
    for code in [Code::Bswap_r16, Code::Bswap_r32, Code::Bswap_r64] {
        assert_eq!(instruction_class(code), InstClass::Bswap);
    }
    assert_eq!(instruction_class(Code::Movbe_r32_m32), InstClass::Movbe);
    assert_eq!(
        instruction_class(Code::Bt_rm64_r64),
        InstClass::BitTest(BitTestSem::Test)
    );
    assert_eq!(
        instruction_class(Code::Bts_rm64_r64),
        InstClass::BitTest(BitTestSem::Set)
    );
    assert_eq!(
        instruction_class(Code::Btr_rm64_r64),
        InstClass::BitTest(BitTestSem::Reset)
    );
    assert_eq!(
        instruction_class(Code::Btc_rm64_r64),
        InstClass::BitTest(BitTestSem::Complement)
    );
    assert_eq!(
        instruction_class(Code::VEX_Rorx_r64_rm64_imm8),
        InstClass::Rorx
    );
    assert_eq!(
        instruction_class(Code::VEX_Andn_r64_r64_rm64),
        InstClass::Andn
    );
    assert_eq!(instruction_class(Code::Imul_r64_rm64), InstClass::Imul);
    assert_eq!(instruction_class(Code::Imul_r32_rm32_imm8), InstClass::Imul);
    assert_eq!(instruction_class(Code::Cbw), InstClass::Cbw);
    assert_eq!(instruction_class(Code::Cwde), InstClass::Cwde);
    assert_eq!(instruction_class(Code::Cdqe), InstClass::Cdqe);
    assert_eq!(instruction_class(Code::Cwd), InstClass::Cwd);
    assert_eq!(instruction_class(Code::Cdq), InstClass::Cdq);
    assert_eq!(instruction_class(Code::Cqo), InstClass::Cqo);
    assert_eq!(
        instruction_class(Code::VEX_Blsi_r32_rm32),
        InstClass::LowestBit(crate::LowestBitSem::Isolate)
    );
    assert_eq!(
        instruction_class(Code::VEX_Blsmsk_r64_rm64),
        InstClass::LowestBit(crate::LowestBitSem::Mask)
    );
    assert_eq!(
        instruction_class(Code::VEX_Blsr_r64_rm64),
        InstClass::LowestBit(crate::LowestBitSem::Reset)
    );
    assert_eq!(
        instruction_class(Code::VEX_Shlx_r32_rm32_r32),
        InstClass::VariableShift(crate::ShiftSem::Left)
    );
    assert_eq!(
        instruction_class(Code::VEX_Shrx_r64_rm64_r64),
        InstClass::VariableShift(crate::ShiftSem::Right)
    );
    assert_eq!(
        instruction_class(Code::VEX_Sarx_r64_rm64_r64),
        InstClass::VariableShift(crate::ShiftSem::RightSigned)
    );
    assert_eq!(
        instruction_class(Code::VEX_Bzhi_r32_rm32_r32),
        InstClass::Bzhi
    );
    assert_eq!(
        instruction_class(Code::VEX_Bzhi_r64_rm64_r64),
        InstClass::Bzhi
    );
    assert_eq!(
        instruction_class(Code::VEX_Bextr_r32_rm32_r32),
        InstClass::Bextr
    );
    assert_eq!(
        instruction_class(Code::VEX_Bextr_r64_rm64_r64),
        InstClass::Bextr
    );
    assert_eq!(
        instruction_class(Code::VEX_Mulx_r32_r32_rm32),
        InstClass::Mulx
    );
    assert_eq!(
        instruction_class(Code::VEX_Mulx_r64_r64_rm64),
        InstClass::Mulx
    );
    assert_eq!(
        instruction_class(Code::Rol_rm8_1),
        InstClass::Rotate(crate::RotateSem::Left)
    );
    assert_eq!(
        instruction_class(Code::Ror_rm64_CL),
        InstClass::Rotate(crate::RotateSem::Right)
    );
    for code in [
        Code::Rcl_rm8_imm8,
        Code::Rcl_rm16_imm8,
        Code::Rcl_rm32_imm8,
        Code::Rcl_rm64_imm8,
        Code::Rcl_rm8_1,
        Code::Rcl_rm16_1,
        Code::Rcl_rm32_1,
        Code::Rcl_rm64_1,
        Code::Rcl_rm8_CL,
        Code::Rcl_rm16_CL,
        Code::Rcl_rm32_CL,
        Code::Rcl_rm64_CL,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::Rotate(crate::RotateSem::ThroughCarryLeft),
            "{code:?}"
        );
    }
    for code in [
        Code::Rcr_rm8_imm8,
        Code::Rcr_rm16_imm8,
        Code::Rcr_rm32_imm8,
        Code::Rcr_rm64_imm8,
        Code::Rcr_rm8_1,
        Code::Rcr_rm16_1,
        Code::Rcr_rm32_1,
        Code::Rcr_rm64_1,
        Code::Rcr_rm8_CL,
        Code::Rcr_rm16_CL,
        Code::Rcr_rm32_CL,
        Code::Rcr_rm64_CL,
    ] {
        assert_eq!(
            instruction_class(code),
            InstClass::Rotate(crate::RotateSem::ThroughCarryRight),
            "{code:?}"
        );
    }
    assert_eq!(
        instruction_class(Code::Bsf_r32_rm32),
        InstClass::BitScan(crate::BitScanSem::Forward)
    );
    assert_eq!(
        instruction_class(Code::Bsr_r64_rm64),
        InstClass::BitScan(crate::BitScanSem::Reverse)
    );
    assert_eq!(
        instruction_class(Code::Lzcnt_r32_rm32),
        InstClass::ZeroCount(crate::ZeroCountSem::Leading)
    );
    assert_eq!(
        instruction_class(Code::Tzcnt_r64_rm64),
        InstClass::ZeroCount(crate::ZeroCountSem::Trailing)
    );
    assert_eq!(
        instruction_class(Code::VEX_KNC_Tzcnt_r64_r64),
        InstClass::Unsupported
    );
}

#[test]
fn rejects_interrupt_returns_from_the_wrong_guest_mode() {
    let mut iretd = Instruction::default();
    iretd.set_code(Code::Iretd);
    let mut iretq = Instruction::default();
    iretq.set_code(Code::Iretq);

    assert!(supports_in_mode(GuestMode::X86, &iretd));
    assert!(!supports_in_mode(GuestMode::X86_64, &iretd));
    assert!(supports_in_mode(GuestMode::X86_64, &iretq));
    assert!(!supports_in_mode(GuestMode::X86, &iretq));
}
