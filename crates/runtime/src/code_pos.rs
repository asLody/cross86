//! Typed positions in JIT code.
//!
//! Two position spaces exist and must never mix:
//!
//! - [`HostAddr`]: the absolute host address of a published instruction
//!   word — the only thing that may be patched or executed;
//! - [`CodeOffset`]: a byte offset inside an emission buffer whose final
//!   address is not known yet.
//!
//! PC-relative encoders accept either space through [`PcRelSpace`], so a
//! branch can be encoded between two offsets at emission time or between
//! two host addresses at link time — but never from one space to the
//! other, and never from a raw integer.

use core::fmt;
use core::ops;

/// The absolute host address of a published JIT instruction word.
#[derive(Copy, Clone, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct HostAddr(u64);

impl HostAddr {
    pub const NULL: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn new(addr: u64) -> Self {
        Self(addr)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    /// The one sanctioned way to turn a code address into a patch target.
    ///
    /// The returned pointer is only meaningful for addresses inside a live
    /// JIT code region; callers carry that proof, this method merely keeps
    /// the cast in a single place.
    #[inline]
    #[must_use]
    pub const fn as_code_ptr(self) -> *mut u32 {
        self.0 as *mut u32
    }
}

impl ops::Add<CodeOffset> for HostAddr {
    type Output = HostAddr;

    #[inline]
    fn add(self, rhs: CodeOffset) -> HostAddr {
        HostAddr(self.0.wrapping_add(rhs.0 as u64))
    }
}

impl ops::Add<u64> for HostAddr {
    type Output = HostAddr;

    #[inline]
    fn add(self, rhs: u64) -> HostAddr {
        HostAddr(self.0.wrapping_add(rhs))
    }
}

impl ops::Sub<HostAddr> for HostAddr {
    type Output = u64;

    #[inline]
    fn sub(self, rhs: HostAddr) -> u64 {
        self.0.wrapping_sub(rhs.0)
    }
}

impl fmt::Display for HostAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#x}", self.0)
    }
}

impl fmt::Debug for HostAddr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HostAddr({:#x})", self.0)
    }
}

/// A byte offset inside one emission buffer, before placement.
#[derive(Copy, Clone, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct CodeOffset(u32);

impl CodeOffset {
    pub const ZERO: Self = Self(0);

    #[inline]
    #[must_use]
    pub const fn new(offset: u32) -> Self {
        Self(offset)
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl ops::Add<u32> for CodeOffset {
    type Output = CodeOffset;

    #[inline]
    fn add(self, rhs: u32) -> CodeOffset {
        CodeOffset(self.0.wrapping_add(rhs))
    }
}

impl ops::Sub<CodeOffset> for CodeOffset {
    type Output = u32;

    #[inline]
    fn sub(self, rhs: CodeOffset) -> u32 {
        self.0.wrapping_sub(rhs.0)
    }
}

impl fmt::Display for CodeOffset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#x}", self.0)
    }
}

impl fmt::Debug for CodeOffset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CodeOffset({:#x})", self.0)
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::HostAddr {}
    impl Sealed for super::CodeOffset {}
}

/// A position space PC-relative encodings may be computed in.
///
/// Implemented exactly for [`HostAddr`] and [`CodeOffset`]; encoders take
/// two values of one `P: PcRelSpace`, so mixing spaces — or passing raw
/// integers — fails to compile.
pub trait PcRelSpace: sealed::Sealed + Copy {
    /// The position as the linear value PC-relative deltas are taken over.
    fn pc(self) -> u64;
}

impl PcRelSpace for HostAddr {
    #[inline]
    fn pc(self) -> u64 {
        self.0
    }
}

impl PcRelSpace for CodeOffset {
    #[inline]
    fn pc(self) -> u64 {
        self.0 as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_addr_offsets_compose() {
        let base = HostAddr::new(0x1000);
        assert_eq!((base + CodeOffset::new(0x20)).get(), 0x1020);
        assert_eq!(base + 0x20_u64 - base, 0x20);
        assert!(HostAddr::NULL.is_null());
    }

    #[test]
    fn code_offsets_stay_32_bit() {
        let off = CodeOffset::new(0x10) + 4;
        assert_eq!(off.get(), 0x14);
        assert_eq!(off - CodeOffset::new(0x10), 4);
        assert_eq!(off.pc(), 0x14);
    }
}
