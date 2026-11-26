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
    #[inline]
    pub(super) fn from_register(mode: GuestMode, register: Register) -> Option<Self> {
        let raw = register as u32;
        let xmm_base = Register::XMM0 as u32;
        let ymm_base = Register::YMM0 as u32;
        let (index, width) = if raw.wrapping_sub(xmm_base) < 16 {
            ((raw - xmm_base) as u8, VectorWidth::Xmm)
        } else if raw.wrapping_sub(ymm_base) < 16 {
            ((raw - ymm_base) as u8, VectorWidth::Ymm)
        } else {
            return None;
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
