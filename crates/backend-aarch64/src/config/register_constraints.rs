/// Physical registers withheld from register allocation.
///
/// The runtime ABI and lowering scratch registers are unaffected. This only
/// narrows the allocator's register banks, which is useful for embedding
/// constraints and for checking that generated code does not depend on one
/// particular allocation.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct RegisterConstraints {
    gprs: u32,
    vectors: u32,
}

impl RegisterConstraints {
    pub const NONE: Self = Self {
        gprs: 0,
        vectors: 0,
    };

    #[must_use]
    pub const fn from_masks(gprs: u32, vectors: u32) -> Self {
        Self {
            gprs: gprs & 0x7fff_ffff,
            vectors,
        }
    }

    #[must_use]
    pub const fn gpr_mask(self) -> u32 {
        self.gprs
    }

    #[must_use]
    pub const fn vector_mask(self) -> u32 {
        self.vectors
    }

    #[must_use]
    pub const fn reserve_gpr(mut self, index: u8) -> Self {
        assert!(
            index < 31,
            "AArch64 register 31 is SP/ZR, not an allocatable GPR"
        );
        self.gprs |= 1_u32 << index;
        self
    }

    #[must_use]
    pub const fn reserve_vector(mut self, index: u8) -> Self {
        assert!(index < 32, "AArch64 vector register index is out of range");
        self.vectors |= 1_u32 << index;
        self
    }

    #[must_use]
    pub(crate) const fn gprs(self) -> u32 {
        self.gprs
    }

    #[must_use]
    pub(crate) const fn vectors(self) -> u32 {
        self.vectors
    }
}

#[cfg(test)]
mod tests {
    use super::RegisterConstraints;

    #[test]
    fn records_each_register_class_independently() {
        let constraints = RegisterConstraints::NONE
            .reserve_gpr(20)
            .reserve_gpr(30)
            .reserve_vector(2)
            .reserve_vector(15);

        assert_eq!(constraints.gprs(), (1 << 20) | (1 << 30));
        assert_eq!(constraints.vectors(), (1 << 2) | (1 << 15));
    }
}
