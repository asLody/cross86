#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct SimdCacheDescriptor(u64);

impl SimdCacheDescriptor {
    pub const HOST_MASK_SHIFT: u8 = 0;
    pub const GUEST_MASK_SHIFT: u8 = 16;
    pub const HOST_BASE_SHIFT: u8 = 32;
    pub const X87_ACTIVE_SHIFT: u8 = 40;
    pub const MMX_ACTIVE_SHIFT: u8 = 41;
    pub const MMX_DIRTY_MASK_SHIFT: u8 = 48;
    pub const MMX_LAST_SLOT_SHIFT: u8 = 56;

    #[must_use]
    #[inline]
    pub const fn ymm(active_host: u16, guest_mask: u16, host_base: u8) -> Self {
        assert!(host_base < 16);
        Self(
            ((active_host as u64) << Self::HOST_MASK_SHIFT)
                | ((guest_mask as u64) << Self::GUEST_MASK_SHIFT)
                | ((host_base as u64) << Self::HOST_BASE_SHIFT),
        )
    }

    #[must_use]
    #[inline]
    pub const fn x87() -> Self {
        Self(1_u64 << Self::X87_ACTIVE_SHIFT)
    }

    /// Register-resident MMX unit: D8-D15 hold the 8 physical MMX slots.
    /// `dirty_mask` is the unit-level union of slots any instruction may
    /// write; `last_slot` is the program-order last written slot (whose mask
    /// becomes `x87_precise_valid` when the cache is published to memory).
    #[must_use]
    #[inline]
    pub const fn mmx(dirty_mask: u8, last_slot: u8) -> Self {
        assert!(last_slot < 8);
        Self(
            (1_u64 << Self::MMX_ACTIVE_SHIFT)
                | ((dirty_mask as u64) << Self::MMX_DIRTY_MASK_SHIFT)
                | ((last_slot as u64) << Self::MMX_LAST_SLOT_SHIFT),
        )
    }

    #[must_use]
    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[must_use]
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[must_use]
    #[inline]
    pub const fn x87_active(self) -> bool {
        self.0 & (1_u64 << Self::X87_ACTIVE_SHIFT) != 0
    }

    #[must_use]
    #[inline]
    pub const fn mmx_active(self) -> bool {
        self.0 & (1_u64 << Self::MMX_ACTIVE_SHIFT) != 0
    }

    #[must_use]
    #[inline]
    pub const fn mmx_dirty_mask(self) -> u8 {
        (self.0 >> Self::MMX_DIRTY_MASK_SHIFT) as u8
    }

    #[must_use]
    #[inline]
    pub const fn mmx_last_slot(self) -> u8 {
        ((self.0 >> Self::MMX_LAST_SLOT_SHIFT) & 7) as u8
    }

    #[must_use]
    #[inline]
    pub const fn active_host_mask(self) -> u16 {
        (self.0 >> Self::HOST_MASK_SHIFT) as u16
    }

    #[must_use]
    #[inline]
    pub const fn guest_mask(self) -> u16 {
        (self.0 >> Self::GUEST_MASK_SHIFT) as u16
    }

    #[must_use]
    #[inline]
    pub const fn host_base(self) -> u8 {
        ((self.0 >> Self::HOST_BASE_SHIFT) & 0xf) as u8
    }
}

const _: () = assert!(
    SimdCacheDescriptor::HOST_MASK_SHIFT % 16 == 0
        && SimdCacheDescriptor::GUEST_MASK_SHIFT % 16 == 0,
    "YMM remaps publish masks with aligned halfword stores"
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ymm_fields_roundtrip() {
        let descriptor = SimdCacheDescriptor::ymm(0xf800, 0xbfff, 3);
        assert_eq!(descriptor.raw(), 0x0000_0003_bfff_f800);
        assert_eq!(descriptor.active_host_mask(), 0xf800);
        assert_eq!(descriptor.guest_mask(), 0xbfff);
        assert_eq!(descriptor.host_base(), 3);
        assert!(!descriptor.x87_active());
    }

    #[test]
    fn x87_descriptor_has_no_ymm_state() {
        let descriptor = SimdCacheDescriptor::x87();
        assert!(descriptor.x87_active());
        assert_eq!(descriptor.active_host_mask(), 0);
        assert_eq!(descriptor.guest_mask(), 0);
    }

    #[test]
    fn mmx_fields_roundtrip() {
        let descriptor = SimdCacheDescriptor::mmx(0xa5, 5);
        assert_eq!(
            descriptor.raw(),
            (1_u64 << 41) | (0xa5_u64 << 48) | (5_u64 << 56)
        );
        assert!(descriptor.mmx_active());
        assert!(!descriptor.x87_active());
        assert_eq!(descriptor.mmx_dirty_mask(), 0xa5);
        assert_eq!(descriptor.mmx_last_slot(), 5);
        assert_eq!(descriptor.active_host_mask(), 0);
        assert_eq!(descriptor.guest_mask(), 0);
        assert_eq!(descriptor.host_base(), 0);

        let empty = SimdCacheDescriptor::mmx(0, 0);
        assert!(empty.mmx_active());
        assert_eq!(empty.mmx_dirty_mask(), 0);
        assert_eq!(empty.mmx_last_slot(), 0);
    }
}
