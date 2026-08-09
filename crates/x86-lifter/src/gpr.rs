use aarch64_ir::{GuestMode, Type};
use iced_x86::Register;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum GprWrite {
    Replace,
    ZeroExtend,
    Insert(u64),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct GprView {
    index: u8,
    ty: Type,
    state_ty: Type,
    high_byte: bool,
    write: GprWrite,
}

impl GprView {
    pub(super) fn from_register(mode: GuestMode, reg: Register) -> Option<Self> {
        let index = gpr_index(reg)?;
        if mode == GuestMode::X86 && index >= 8 {
            return None;
        }

        let state_ty = match mode {
            GuestMode::X86 => Type::I32,
            GuestMode::X86_64 => Type::I64,
        };
        let high_byte = matches!(
            reg,
            Register::AH | Register::CH | Register::DH | Register::BH
        );
        let (ty, write) = match reg.size() {
            8 if mode == GuestMode::X86_64 => (Type::I64, GprWrite::Replace),
            4 if mode == GuestMode::X86 => (Type::I32, GprWrite::Replace),
            4 if mode == GuestMode::X86_64 => (Type::I32, GprWrite::ZeroExtend),
            2 => (Type::I16, GprWrite::Insert(0)),
            1 if high_byte => (Type::I8, GprWrite::Insert(1)),
            1 => (Type::I8, GprWrite::Insert(0)),
            _ => return None,
        };
        Some(Self {
            index,
            ty,
            state_ty,
            high_byte,
            write,
        })
    }

    pub(super) const fn index(self) -> u8 {
        self.index
    }

    pub(super) const fn ty(self) -> Type {
        self.ty
    }

    pub(super) const fn state_ty(self) -> Type {
        self.state_ty
    }

    pub(super) const fn high_byte(self) -> bool {
        self.high_byte
    }

    pub(super) const fn write(self) -> GprWrite {
        self.write
    }

    pub(super) const fn full(self) -> Self {
        Self {
            index: self.index,
            ty: self.state_ty,
            state_ty: self.state_ty,
            high_byte: false,
            write: GprWrite::Replace,
        }
    }

    pub(super) const fn low16(self) -> Self {
        Self {
            index: self.index,
            ty: Type::I16,
            state_ty: self.state_ty,
            high_byte: false,
            write: GprWrite::Insert(0),
        }
    }

    pub(super) fn subregister(self) -> Option<usize> {
        if self.ty == self.state_ty {
            None
        } else if self.high_byte {
            Some(1)
        } else {
            match self.ty {
                Type::I8 => Some(0),
                Type::I16 => Some(2),
                Type::I32 => Some(3),
                _ => None,
            }
        }
    }
}

fn gpr_index(reg: Register) -> Option<u8> {
    Some(match reg.full_register32() {
        Register::EAX => 0,
        Register::ECX => 1,
        Register::EDX => 2,
        Register::EBX => 3,
        Register::ESP => 4,
        Register::EBP => 5,
        Register::ESI => 6,
        Register::EDI => 7,
        Register::R8D => 8,
        Register::R9D => 9,
        Register::R10D => 10,
        Register::R11D => 11,
        Register::R12D => 12,
        Register::R13D => 13,
        Register::R14D => 14,
        Register::R15D => 15,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_alias_writes() {
        assert_eq!(
            GprView::from_register(GuestMode::X86_64, Register::EAX).map(GprView::write),
            Some(GprWrite::ZeroExtend)
        );
        assert_eq!(
            GprView::from_register(GuestMode::X86_64, Register::AH).map(GprView::write),
            Some(GprWrite::Insert(1))
        );
        assert_eq!(
            GprView::from_register(GuestMode::X86, Register::EAX).map(GprView::write),
            Some(GprWrite::Replace)
        );
        assert_eq!(GprView::from_register(GuestMode::X86, Register::R8D), None);
    }
}
