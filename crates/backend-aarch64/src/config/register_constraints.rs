/// Physical registers withheld from allocation or lowering scratch use.
///
/// Allocation constraints narrow the allocator's register banks. Scratch
/// constraints narrow only the fixed lowering scratch banks; dynamically free
/// allocation registers remain available to lowering. This is useful both for
/// embedding constraints and for exercising a stricter platform ABI on a host
/// with a larger register budget.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct RegisterConstraints {
    gprs: u32,
    vectors: u32,
    scratch_gprs: u32,
    scratch_vectors: u32,
}

impl RegisterConstraints {
    pub const NONE: Self = Self {
        gprs: 0,
        vectors: 0,
        scratch_gprs: 0,
        scratch_vectors: 0,
    };

    /// Linux/AAPCS scratch registers withheld to match the ARM64EC budget.
    ///
    /// The masks are harmless on ARM64EC itself because these registers are
    /// not members of its scratch banks.
    pub const ARM64EC_SCRATCH_BUDGET: Self = Self::NONE
        .reserve_scratch_gpr(18)
        .reserve_scratch_vector(2)
        .reserve_scratch_vector(3)
        .reserve_scratch_vector(4);

    #[must_use]
    pub const fn from_masks(gprs: u32, vectors: u32) -> Self {
        Self {
            gprs: gprs & 0x7fff_ffff,
            vectors,
            scratch_gprs: 0,
            scratch_vectors: 0,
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
    pub const fn scratch_gpr_mask(self) -> u32 {
        self.scratch_gprs
    }

    #[must_use]
    pub const fn scratch_vector_mask(self) -> u32 {
        self.scratch_vectors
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
    pub const fn reserve_scratch_gpr(mut self, index: u8) -> Self {
        assert!(
            index < 31,
            "AArch64 register 31 is SP/ZR, not a scratch GPR"
        );
        self.scratch_gprs |= 1_u32 << index;
        self
    }

    #[must_use]
    pub const fn reserve_scratch_vector(mut self, index: u8) -> Self {
        assert!(index < 32, "AArch64 vector register index is out of range");
        self.scratch_vectors |= 1_u32 << index;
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

    #[must_use]
    pub(crate) const fn scratch_gprs(self) -> u32 {
        self.scratch_gprs
    }

    #[must_use]
    pub(crate) const fn scratch_vectors(self) -> u32 {
        self.scratch_vectors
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
            .reserve_vector(15)
            .reserve_scratch_gpr(18)
            .reserve_scratch_vector(4);

        assert_eq!(constraints.gprs(), (1 << 20) | (1 << 30));
        assert_eq!(constraints.vectors(), (1 << 2) | (1 << 15));
        assert_eq!(constraints.scratch_gprs(), 1 << 18);
        assert_eq!(constraints.scratch_vectors(), 1 << 4);
    }

    #[test]
    fn arm64ec_budget_withholds_linux_only_scratch() {
        let constraints = RegisterConstraints::ARM64EC_SCRATCH_BUDGET;

        assert_eq!(constraints.gprs(), 0);
        assert_eq!(constraints.vectors(), 0);
        assert_eq!(constraints.scratch_gprs(), 1 << 18);
        assert_eq!(
            constraints.scratch_vectors(),
            (1 << 2) | (1 << 3) | (1 << 4)
        );
    }
}
