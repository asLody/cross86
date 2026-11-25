use core::marker::PhantomData;

mod sealed {
    pub trait Sealed {}
}

/// A physical AArch64 register class.
pub trait RegisterClass: sealed::Sealed + Copy + Eq {
    const COUNT: u8;
}

/// Integer register class. Encoding 31 remains reserved for SP/ZR semantics.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum GprClass {}

impl sealed::Sealed for GprClass {}

impl RegisterClass for GprClass {
    const COUNT: u8 = 31;
}

/// SIMD and floating-point register class.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum VectorClass {}

impl sealed::Sealed for VectorClass {}

impl RegisterClass for VectorClass {
    const COUNT: u8 = 32;
}

/// One validated physical register.
#[repr(transparent)]
pub struct Register<C> {
    index: u8,
    class: PhantomData<fn() -> C>,
}

impl<C> Copy for Register<C> {}

impl<C> Clone for Register<C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C> core::fmt::Debug for Register<C> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("Register").field(&self.index).finish()
    }
}

impl<C> Eq for Register<C> {}

impl<C> PartialEq for Register<C> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index
    }
}

impl<C: RegisterClass> serde::Serialize for Register<C> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u8(self.index)
    }
}

impl<'de, C: RegisterClass> serde::Deserialize<'de> for Register<C> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let index = <u8 as serde::Deserialize>::deserialize(deserializer)?;
        Self::new(index).ok_or_else(|| serde::de::Error::custom("invalid AArch64 register"))
    }
}

impl<C: RegisterClass> Register<C> {
    #[must_use]
    pub const fn new(index: u8) -> Option<Self> {
        if index < C::COUNT {
            Some(Self {
                index,
                class: PhantomData,
            })
        } else {
            None
        }
    }

    #[must_use]
    pub const fn index(self) -> u8 {
        self.index
    }
}

pub type Gpr = Register<GprClass>;
pub type VectorRegister = Register<VectorClass>;

/// Bitset-backed physical register inventory.
#[repr(transparent)]
pub struct RegisterSet<C> {
    bits: u32,
    class: PhantomData<fn() -> C>,
}

impl<C> Copy for RegisterSet<C> {}

impl<C> Clone for RegisterSet<C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C> core::fmt::Debug for RegisterSet<C> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("RegisterSet").field(&self.bits).finish()
    }
}

impl<C> Eq for RegisterSet<C> {}

impl<C> PartialEq for RegisterSet<C> {
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
    }
}

impl<C: RegisterClass> RegisterSet<C> {
    pub const EMPTY: Self = Self {
        bits: 0,
        class: PhantomData,
    };

    #[must_use]
    pub const fn all() -> Self {
        let bits = if C::COUNT == 32 {
            u32::MAX
        } else {
            (1_u32 << C::COUNT) - 1
        };
        Self {
            bits,
            class: PhantomData,
        }
    }

    #[must_use]
    pub const fn from_bits(bits: u32) -> Option<Self> {
        let valid = Self::all().bits;
        if bits & !valid == 0 {
            Some(Self {
                bits,
                class: PhantomData,
            })
        } else {
            None
        }
    }

    #[must_use]
    pub const fn bits(self) -> u32 {
        self.bits
    }

    #[must_use]
    pub const fn len(self) -> u32 {
        self.bits.count_ones()
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.bits == 0
    }

    #[must_use]
    pub const fn contains(self, register: Register<C>) -> bool {
        self.bits & (1 << register.index) != 0
    }

    #[must_use]
    pub const fn with(mut self, register: Register<C>) -> Self {
        self.bits |= 1 << register.index;
        self
    }

    #[must_use]
    pub const fn without(mut self, register: Register<C>) -> Self {
        self.bits &= !(1 << register.index);
        self
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self {
            bits: self.bits | other.bits,
            class: PhantomData,
        }
    }

    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self {
            bits: self.bits & !other.bits,
            class: PhantomData,
        }
    }

    #[inline]
    pub(crate) const fn first(self) -> Option<Register<C>> {
        if self.bits == 0 {
            return None;
        }
        Register::new(self.bits.trailing_zeros() as u8)
    }

    pub fn take_first(&mut self) -> Option<Register<C>> {
        let index = u8::try_from(self.bits.trailing_zeros()).ok()?;
        let register = Register::new(index)?;
        self.bits &= !(1 << index);
        Some(register)
    }

    pub fn insert(&mut self, register: Register<C>) {
        self.bits |= 1 << register.index;
    }

    pub fn iter(self) -> impl Iterator<Item = Register<C>> {
        let mut remaining = self;
        core::iter::from_fn(move || remaining.take_first())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_sets_are_typed_and_dense() {
        let Some(x3) = Gpr::new(3) else {
            panic!("x3 must be encodable");
        };
        let Some(x9) = Gpr::new(9) else {
            panic!("x9 must be encodable");
        };
        let set = RegisterSet::<GprClass>::EMPTY.with(x9).with(x3);

        assert_eq!(
            set.iter()
                .map(Register::index)
                .collect::<alloc::vec::Vec<_>>(),
            [3, 9]
        );
        assert_eq!(set.len(), 2);
        assert!(Gpr::new(31).is_none());
        assert!(VectorRegister::new(31).is_some());
    }

    #[test]
    fn register_set_iteration_skips_unset_registers_in_order() {
        let set = RegisterSet::<VectorClass>::from_bits((1 << 0) | (1 << 17) | (1 << 31))
            .expect("all vector register bits are valid");

        assert_eq!(
            set.iter()
                .map(Register::index)
                .collect::<alloc::vec::Vec<_>>(),
            [0, 17, 31]
        );
    }
}
