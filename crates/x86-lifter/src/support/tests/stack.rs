use aarch64_ir::{GuestMode, StateSlot, Type};
use iced_x86::{Code, Decoder, DecoderOptions, Instruction};

use super::{InstClass, ends_block, instruction_class, supports_code};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum SegmentOp {
    Push,
    Pop,
    PopExit,
}

#[test]
fn classifies_every_segment_stack_form() {
    use StateSlot::{Cs, Ds, Es, Fs, Gs, Ss};
    use Type::{I16, I32, I64};

    let forms = [
        (Code::Pushw_ES, SegmentOp::Push, Es, I16, true, false),
        (Code::Pushd_ES, SegmentOp::Push, Es, I32, true, false),
        (Code::Popw_ES, SegmentOp::Pop, Es, I16, true, false),
        (Code::Popd_ES, SegmentOp::Pop, Es, I32, true, false),
        (Code::Pushw_CS, SegmentOp::Push, Cs, I16, true, false),
        (Code::Pushd_CS, SegmentOp::Push, Cs, I32, true, false),
        (Code::Pushw_SS, SegmentOp::Push, Ss, I16, true, false),
        (Code::Pushd_SS, SegmentOp::Push, Ss, I32, true, false),
        (Code::Popw_SS, SegmentOp::PopExit, Ss, I16, true, false),
        (Code::Popd_SS, SegmentOp::PopExit, Ss, I32, true, false),
        (Code::Pushw_DS, SegmentOp::Push, Ds, I16, true, false),
        (Code::Pushd_DS, SegmentOp::Push, Ds, I32, true, false),
        (Code::Popw_DS, SegmentOp::Pop, Ds, I16, true, false),
        (Code::Popd_DS, SegmentOp::Pop, Ds, I32, true, false),
        (Code::Pushw_FS, SegmentOp::Push, Fs, I16, true, true),
        (Code::Pushd_FS, SegmentOp::Push, Fs, I32, true, false),
        (Code::Popw_FS, SegmentOp::PopExit, Fs, I16, true, true),
        (Code::Popd_FS, SegmentOp::PopExit, Fs, I32, true, false),
        (Code::Pushq_FS, SegmentOp::Push, Fs, I64, false, true),
        (Code::Popq_FS, SegmentOp::PopExit, Fs, I64, false, true),
        (Code::Pushw_GS, SegmentOp::Push, Gs, I16, true, true),
        (Code::Pushd_GS, SegmentOp::Push, Gs, I32, true, false),
        (Code::Popw_GS, SegmentOp::PopExit, Gs, I16, true, true),
        (Code::Popd_GS, SegmentOp::PopExit, Gs, I32, true, false),
        (Code::Pushq_GS, SegmentOp::Push, Gs, I64, false, true),
        (Code::Popq_GS, SegmentOp::PopExit, Gs, I64, false, true),
    ];

    for (code, expected_op, expected_slot, expected_ty, x86, x86_64) in forms {
        assert!(supports_code(code), "{code:?}");
        let (op, semantic) = match instruction_class(code) {
            InstClass::PushSegment(semantic) => (SegmentOp::Push, semantic),
            InstClass::PopSegment(semantic) => (SegmentOp::Pop, semantic),
            InstClass::PopSegmentExit(semantic) => (SegmentOp::PopExit, semantic),
            class => panic!("{code:?} classified as {class:?}"),
        };
        assert_eq!(op, expected_op, "{code:?}");
        assert_eq!(semantic.slot(), expected_slot, "{code:?}");
        assert_eq!(semantic.ty(), expected_ty, "{code:?}");
        assert_eq!(semantic.supports(GuestMode::X86), x86, "{code:?}");
        assert_eq!(semantic.supports(GuestMode::X86_64), x86_64, "{code:?}");
    }
}

#[test]
fn segment_pop_boundaries_match_selector_side_effects() {
    for code in [Code::Popw_ES, Code::Popd_ES, Code::Popw_DS, Code::Popd_DS] {
        assert!(!ends_block(&instruction(code)), "{code:?}");
    }
    for code in [
        Code::Popw_SS,
        Code::Popd_SS,
        Code::Popw_FS,
        Code::Popd_FS,
        Code::Popq_FS,
        Code::Popw_GS,
        Code::Popd_GS,
        Code::Popq_GS,
    ] {
        assert!(ends_block(&instruction(code)), "{code:?}");
    }
}

#[test]
fn decoder_exposes_only_architecturally_legal_mode_forms() {
    assert_eq!(decode(32, &[0x0f, 0xa0]), Code::Pushd_FS);
    assert_eq!(decode(32, &[0x66, 0x0f, 0xa0]), Code::Pushw_FS);
    assert_eq!(decode(64, &[0x0f, 0xa0]), Code::Pushq_FS);
    assert_eq!(decode(64, &[0x66, 0x0f, 0xa0]), Code::Pushw_FS);
    assert_eq!(decode(64, &[0x06]), Code::INVALID);
    assert_eq!(decode(64, &[0x17]), Code::INVALID);
}

fn decode(bitness: u32, bytes: &[u8]) -> Code {
    Decoder::with_ip(bitness, bytes, 0x1000, DecoderOptions::NONE)
        .decode()
        .code()
}

fn instruction(code: Code) -> Instruction {
    let mut instruction = Instruction::default();
    instruction.set_code(code);
    instruction
}
