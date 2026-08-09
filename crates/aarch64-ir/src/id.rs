use core::fmt;
use core::num::NonZeroU32;

mod private {
    pub trait Sealed {}
}

/// Identifier accepted by a typed arena.
pub trait ArenaId: private::Sealed + Copy + Eq + Ord + core::hash::Hash + fmt::Debug {
    /// Creates an identifier for a zero-based arena index.
    #[must_use]
    fn from_index(index: usize) -> Option<Self>;

    /// Returns the zero-based arena index.
    #[must_use]
    fn index(self) -> usize;

    /// Returns the non-zero encoded value.
    #[must_use]
    fn raw(self) -> NonZeroU32;
}

macro_rules! define_id {
    ($($name:ident),+ $(,)?) => {
        $(
            #[derive(Copy, Clone, Eq, Hash, Ord, PartialEq, PartialOrd)]
            #[repr(transparent)]
            pub struct $name(NonZeroU32);

            impl $name {
                #[must_use]
                #[inline(always)]
                pub const fn from_raw(raw: NonZeroU32) -> Self {
                    Self(raw)
                }

                #[must_use]
                #[inline(always)]
                pub const fn raw(self) -> NonZeroU32 {
                    self.0
                }

                #[must_use]
                #[inline(always)]
                pub const fn index(self) -> usize {
                    self.0.get() as usize - 1
                }
            }

            impl private::Sealed for $name {}

            impl ArenaId for $name {
                #[inline]
                fn from_index(index: usize) -> Option<Self> {
                    let raw = u32::try_from(index).ok()?.checked_add(1)?;
                    NonZeroU32::new(raw).map(Self)
                }

                #[inline]
                fn index(self) -> usize {
                    self.index()
                }

                #[inline]
                fn raw(self) -> NonZeroU32 {
                    self.raw()
                }
            }

            impl fmt::Debug for $name {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    write!(f, "{}({})", stringify!($name), self.index())
                }
            }

            impl fmt::Display for $name {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    self.index().fmt(f)
                }
            }
        )+
    };
}

define_id!(BlockId, InstId, MemoryId, SourceId, ValueId);

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn ids_keep_the_null_niche() {
        assert_eq!(size_of::<ValueId>(), 4);
        assert_eq!(size_of::<Option<ValueId>>(), 4);
        assert_eq!(size_of::<BlockId>(), 4);
        assert_eq!(size_of::<Option<BlockId>>(), 4);
    }

    #[test]
    fn ids_round_trip_arena_indices() {
        let Some(id) = ValueId::from_index(41) else {
            panic!("small index must fit");
        };
        assert_eq!(id.index(), 41);
        assert_eq!(id.raw().get(), 42);
    }
}
