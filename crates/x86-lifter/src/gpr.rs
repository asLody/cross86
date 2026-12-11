use aarch64_ir::{GuestMode, Type};
use iced_x86::Register;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum GprWrite {
    Replace,
    ZeroExtend,
    Insert(u8),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct GprView {
    index: u8,
    ty: Type,
    state_ty: Type,
    high_byte: bool,
    write: GprWrite,
}

const fn build_table(mode: GuestMode) -> [Option<GprView>; 256] {
    let mut table = [None; 256];
    let state_ty = match mode {
        GuestMode::X86 => Type::I32,
        GuestMode::X86_64 => Type::I64,
    };
    let is_64 = matches!(mode, GuestMode::X86_64);
    let regs8_low = [
        Register::AL,
        Register::CL,
        Register::DL,
        Register::BL,
        Register::SPL,
        Register::BPL,
        Register::SIL,
        Register::DIL,
        Register::R8L,
        Register::R9L,
        Register::R10L,
        Register::R11L,
        Register::R12L,
        Register::R13L,
        Register::R14L,
        Register::R15L,
    ];
    let regs8_high = [
        (Register::AH, 0_u8),
        (Register::CH, 1_u8),
        (Register::DH, 2_u8),
        (Register::BH, 3_u8),
    ];
    let regs16 = [
        Register::AX,
        Register::CX,
        Register::DX,
        Register::BX,
        Register::SP,
        Register::BP,
        Register::SI,
        Register::DI,
        Register::R8W,
        Register::R9W,
        Register::R10W,
        Register::R11W,
        Register::R12W,
        Register::R13W,
        Register::R14W,
        Register::R15W,
    ];
    let regs32 = [
        Register::EAX,
        Register::ECX,
        Register::EDX,
        Register::EBX,
        Register::ESP,
        Register::EBP,
        Register::ESI,
        Register::EDI,
        Register::R8D,
        Register::R9D,
        Register::R10D,
        Register::R11D,
        Register::R12D,
        Register::R13D,
        Register::R14D,
        Register::R15D,
    ];
    let regs64 = [
        Register::RAX,
        Register::RCX,
        Register::RDX,
        Register::RBX,
        Register::RSP,
        Register::RBP,
        Register::RSI,
        Register::RDI,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::R12,
        Register::R13,
        Register::R14,
        Register::R15,
    ];
    let limit = if is_64 { 16 } else { 8 };
    let mut i = 0;
    while i < limit {
        table[regs8_low[i] as usize] = Some(GprView {
            index: i as u8,
            ty: Type::I8,
            state_ty,
            high_byte: false,
            write: GprWrite::Insert(0),
        });
        table[regs16[i] as usize] = Some(GprView {
            index: i as u8,
            ty: Type::I16,
            state_ty,
            high_byte: false,
            write: GprWrite::Insert(0),
        });
        table[regs32[i] as usize] = Some(GprView {
            index: i as u8,
            ty: Type::I32,
            state_ty,
            high_byte: false,
            write: if is_64 {
                GprWrite::ZeroExtend
            } else {
                GprWrite::Replace
            },
        });
        if is_64 {
            table[regs64[i] as usize] = Some(GprView {
                index: i as u8,
                ty: Type::I64,
                state_ty,
                high_byte: false,
                write: GprWrite::Replace,
            });
        }
        i += 1;
    }
    let mut h = 0;
    while h < 4 {
        let (reg, idx) = regs8_high[h];
        table[reg as usize] = Some(GprView {
            index: idx,
            ty: Type::I8,
            state_ty,
            high_byte: true,
            write: GprWrite::Insert(1),
        });
        h += 1;
    }
    table
}

const GPR_TABLE_X86_64: [Option<GprView>; 256] = build_table(GuestMode::X86_64);
const GPR_TABLE_X86: [Option<GprView>; 256] = build_table(GuestMode::X86);

impl GprView {
    #[inline]
    pub(super) fn from_register(mode: GuestMode, reg: Register) -> Option<Self> {
        let idx = reg as usize;
        if idx >= 256 {
            return None;
        }
        match mode {
            GuestMode::X86_64 => GPR_TABLE_X86_64[idx],
            GuestMode::X86 => GPR_TABLE_X86[idx],
        }
    }

    #[inline]
    pub(super) const fn index(self) -> u8 {
        self.index
    }

    #[inline]
    pub(super) const fn ty(self) -> Type {
        self.ty
    }

    #[inline]
    pub(super) const fn state_ty(self) -> Type {
        self.state_ty
    }

    #[inline]
    pub(super) const fn high_byte(self) -> bool {
        self.high_byte
    }

    #[inline]
    pub(super) const fn write(self) -> GprWrite {
        self.write
    }

    #[inline]
    pub(super) const fn full(self) -> Self {
        Self {
            index: self.index,
            ty: self.state_ty,
            state_ty: self.state_ty,
            high_byte: false,
            write: GprWrite::Replace,
        }
    }

    #[inline]
    pub(super) const fn low16(self) -> Self {
        Self {
            index: self.index,
            ty: Type::I16,
            state_ty: self.state_ty,
            high_byte: false,
            write: GprWrite::Insert(0),
        }
    }

    #[inline]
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

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_gpr_index(reg: Register) -> Option<u8> {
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

    fn reference_from_register(mode: GuestMode, reg: Register) -> Option<GprView> {
        let index = reference_gpr_index(reg)?;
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
        Some(GprView {
            index,
            ty,
            state_ty,
            high_byte,
            write,
        })
    }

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

    #[test]
    fn lut_matches_reference_for_all_registers() {
        for mode in [GuestMode::X86, GuestMode::X86_64] {
            for reg in Register::values() {
                assert_eq!(
                    GprView::from_register(mode, reg),
                    reference_from_register(mode, reg),
                    "{mode:?} {reg:?}"
                );
            }
        }
    }
}
