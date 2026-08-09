use super::*;
use crate::support::static_trap;
use iced_x86::OpKind;

#[test]
fn classifies_segment_selector_writes() {
    assert_eq!(
        instruction_class(Code::Mov_Sreg_rm16),
        InstClass::WriteSegmentSelector
    );
}

#[test]
fn vector_half_moves_match_the_lowered_encoding_set() {
    assert!(supports_code(Code::Movhlps_xmm_xmm));
    assert!(supports_code(Code::Movlhps_xmm_xmm));
    assert!(supports_code(Code::VEX_Vmovlpd_xmm_xmm_m64));
    assert!(!supports_code(Code::EVEX_Vmovlpd_xmm_xmm_m64));
}

#[test]
fn invalid_lock_forms_are_supported_traps() {
    let mut inst = Instruction::default();
    inst.set_code(Code::Add_rm64_r64);
    assert!(supports_code(inst.code()));
    assert!(supports_instruction(&inst));

    inst.set_has_lock_prefix(true);
    inst.set_op0_kind(OpKind::Memory);
    assert!(supports_instruction(&inst));

    inst.set_op0_kind(OpKind::Register);
    assert!(supports_instruction(&inst));
    assert_eq!(
        static_trap(&inst),
        Some(aarch64_ir::TrapKind::InvalidOpcode)
    );

    inst.set_code(Code::Dec_rm64);
    inst.set_op0_kind(OpKind::Memory);
    assert!(supports_instruction(&inst));

    inst.set_op0_kind(OpKind::Register);
    assert!(supports_instruction(&inst));
    assert_eq!(
        static_trap(&inst),
        Some(aarch64_ir::TrapKind::InvalidOpcode)
    );
}

#[test]
fn accepts_explicit_lock_on_memory_exchange() {
    for code in [
        Code::Xchg_rm8_r8,
        Code::Xchg_rm16_r16,
        Code::Xchg_rm32_r32,
        Code::Xchg_rm64_r64,
    ] {
        let mut inst = Instruction::default();
        inst.set_code(code);
        inst.set_has_lock_prefix(true);
        inst.set_op0_kind(OpKind::Memory);
        inst.set_op1_kind(OpKind::Register);
        assert!(supports_instruction(&inst), "{code:?}");

        inst.set_op0_kind(OpKind::Register);
        assert!(supports_instruction(&inst), "{code:?}");
        assert_eq!(
            static_trap(&inst),
            Some(aarch64_ir::TrapKind::InvalidOpcode),
            "{code:?}"
        );
    }
}

#[test]
fn distinguishes_environment_call_markers_from_guest_ud2() {
    let mut inst = Instruction::default();
    inst.set_code(Code::Ud2);
    inst.set_len(2);
    assert!(supports_instruction(&inst));
    assert_eq!(
        static_trap(&inst),
        Some(aarch64_ir::TrapKind::InvalidOpcode)
    );

    inst.set_len(3);
    inst.set_immediate8(6);
    assert!(supports_instruction(&inst));
    assert_eq!(static_trap(&inst), None);
}
