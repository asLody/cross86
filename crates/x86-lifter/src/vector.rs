use aarch64_ir::GuestMode;
use iced_x86::Register;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct VectorView {
    index: u8,
    width: VectorWidth,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum VectorWidth {
    Xmm,
    Ymm,
}

impl VectorView {
    pub(super) fn from_register(mode: GuestMode, register: Register) -> Option<Self> {
        let (index, width) = match register {
            Register::XMM0 => (0, VectorWidth::Xmm),
            Register::XMM1 => (1, VectorWidth::Xmm),
            Register::XMM2 => (2, VectorWidth::Xmm),
            Register::XMM3 => (3, VectorWidth::Xmm),
            Register::XMM4 => (4, VectorWidth::Xmm),
            Register::XMM5 => (5, VectorWidth::Xmm),
            Register::XMM6 => (6, VectorWidth::Xmm),
            Register::XMM7 => (7, VectorWidth::Xmm),
            Register::XMM8 => (8, VectorWidth::Xmm),
            Register::XMM9 => (9, VectorWidth::Xmm),
            Register::XMM10 => (10, VectorWidth::Xmm),
            Register::XMM11 => (11, VectorWidth::Xmm),
            Register::XMM12 => (12, VectorWidth::Xmm),
            Register::XMM13 => (13, VectorWidth::Xmm),
            Register::XMM14 => (14, VectorWidth::Xmm),
            Register::XMM15 => (15, VectorWidth::Xmm),
            Register::YMM0 => (0, VectorWidth::Ymm),
            Register::YMM1 => (1, VectorWidth::Ymm),
            Register::YMM2 => (2, VectorWidth::Ymm),
            Register::YMM3 => (3, VectorWidth::Ymm),
            Register::YMM4 => (4, VectorWidth::Ymm),
            Register::YMM5 => (5, VectorWidth::Ymm),
            Register::YMM6 => (6, VectorWidth::Ymm),
            Register::YMM7 => (7, VectorWidth::Ymm),
            Register::YMM8 => (8, VectorWidth::Ymm),
            Register::YMM9 => (9, VectorWidth::Ymm),
            Register::YMM10 => (10, VectorWidth::Ymm),
            Register::YMM11 => (11, VectorWidth::Ymm),
            Register::YMM12 => (12, VectorWidth::Ymm),
            Register::YMM13 => (13, VectorWidth::Ymm),
            Register::YMM14 => (14, VectorWidth::Ymm),
            Register::YMM15 => (15, VectorWidth::Ymm),
            _ => return None,
        };
        if mode == GuestMode::X86 && index >= 8 {
            None
        } else {
            Some(Self { index, width })
        }
    }

    pub(super) const fn index(self) -> u8 {
        self.index
    }

    pub(super) const fn is_ymm(self) -> bool {
        matches!(self.width, VectorWidth::Ymm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_extended_xmm_registers_in_32_bit_mode() {
        assert_eq!(
            VectorView::from_register(GuestMode::X86_64, Register::XMM15).map(VectorView::index),
            Some(15)
        );
        assert_eq!(
            VectorView::from_register(GuestMode::X86, Register::XMM8),
            None
        );
        assert!(
            VectorView::from_register(GuestMode::X86_64, Register::YMM0)
                .is_some_and(VectorView::is_ymm)
        );
    }
}
