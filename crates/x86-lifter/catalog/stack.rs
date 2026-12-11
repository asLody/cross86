use aarch64_ir::{StateSlot, Type};
use iced_x86::{Code, Mnemonic};

use super::{InstClass, SegmentStackSem, operands::Operands};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    Some(match mnemonic {
        Mnemonic::Push
            if operands.count() == 1
                && (operands.scalar(0).is_some() || operands.is_immediate(0)) =>
        {
            InstClass::Push
        }
        Mnemonic::Pop if operands.count() == 1 && operands.scalar(0).is_some() => InstClass::Pop,
        Mnemonic::Leave => InstClass::Leave,
        Mnemonic::Enter
            if operands.count() == 2 && operands.is_immediate(0) && operands.is_immediate(1) =>
        {
            InstClass::Enter
        }
        _ => return None,
    })
}

pub(super) fn classify_code(code: Code) -> Option<InstClass> {
    use StateSlot::{Cs, Ds, Es, Fs, Gs, Ss};
    use Type::{I16, I32, I64};

    let x86 = |slot, ty| SegmentStackSem::new(slot, ty, true, false);
    let x64 = |slot, ty| SegmentStackSem::new(slot, ty, false, true);
    let both = |slot, ty| SegmentStackSem::new(slot, ty, true, true);
    let push = |semantic| InstClass::PushSegment(semantic);
    let pop = |semantic| InstClass::PopSegment(semantic);
    let pop_exit = |semantic| InstClass::PopSegmentExit(semantic);

    Some(match code {
        Code::Pushaw | Code::Pushad => InstClass::PushAll,
        Code::Popaw | Code::Popad => InstClass::PopAll,
        Code::Pushw_ES => push(x86(Es, I16)),
        Code::Pushd_ES => push(x86(Es, I32)),
        Code::Popw_ES => pop(x86(Es, I16)),
        Code::Popd_ES => pop(x86(Es, I32)),
        Code::Pushw_CS => push(x86(Cs, I16)),
        Code::Pushd_CS => push(x86(Cs, I32)),
        Code::Pushw_SS => push(x86(Ss, I16)),
        Code::Pushd_SS => push(x86(Ss, I32)),
        Code::Popw_SS => pop_exit(x86(Ss, I16)),
        Code::Popd_SS => pop_exit(x86(Ss, I32)),
        Code::Pushw_DS => push(x86(Ds, I16)),
        Code::Pushd_DS => push(x86(Ds, I32)),
        Code::Popw_DS => pop(x86(Ds, I16)),
        Code::Popd_DS => pop(x86(Ds, I32)),
        Code::Pushw_FS => push(both(Fs, I16)),
        Code::Pushd_FS => push(x86(Fs, I32)),
        Code::Popw_FS => pop_exit(both(Fs, I16)),
        Code::Popd_FS => pop_exit(x86(Fs, I32)),
        Code::Pushq_FS => push(x64(Fs, I64)),
        Code::Popq_FS => pop_exit(x64(Fs, I64)),
        Code::Pushw_GS => push(both(Gs, I16)),
        Code::Pushd_GS => push(x86(Gs, I32)),
        Code::Popw_GS => pop_exit(both(Gs, I16)),
        Code::Popd_GS => pop_exit(x86(Gs, I32)),
        Code::Pushq_GS => push(x64(Gs, I64)),
        Code::Popq_GS => pop_exit(x64(Gs, I64)),
        Code::Pushfw | Code::Pushfd | Code::Pushfq => InstClass::PushFlags,
        Code::Popfw | Code::Popfd | Code::Popfq => InstClass::PopFlags,
        _ => return None,
    })
}
