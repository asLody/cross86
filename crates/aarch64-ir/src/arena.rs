use alloc::vec::Vec;
use core::marker::PhantomData;
use core::ops::{Index, IndexMut};

use crate::ArenaId;

/// A typed, densely packed arena.
#[derive(Clone, Debug)]
pub struct Arena<T, I> {
    values: Vec<T>,
    marker: PhantomData<fn(I) -> I>,
}

impl<T, I> Default for Arena<T, I> {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            marker: PhantomData,
        }
    }
}

impl<T, I: ArenaId> Arena<T, I> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            values: Vec::new(),
            marker: PhantomData,
        }
    }

    /// Preallocates room for `capacity` entries.
    ///
    /// A compiled unit is small and its size is known from the decode, so
    /// sizing the arenas up front keeps IR construction from walking a chain
    /// of doubling reallocations for every arena it fills.
    /// Rebuilds an arena around a recycled buffer.
    #[must_use]
    pub fn from_buffer(mut values: Vec<T>, capacity: usize) -> Self {
        values.clear();
        values.reserve(capacity);
        Self {
            values,
            marker: PhantomData,
        }
    }

    /// Hands the backing buffer back for reuse.
    #[must_use]
    pub fn into_buffer(self) -> Vec<T> {
        self.values
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
            marker: PhantomData,
        }
    }

    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    #[must_use]
    #[inline]
    pub fn next_id(&self) -> Option<I> {
        I::from_index(self.values.len())
    }

    #[inline]
    pub fn push(&mut self, value: T) -> Result<I, ArenaError> {
        let Some(id) = self.next_id() else {
            return Err(ArenaError::CapacityExceeded);
        };
        self.values.push(value);
        Ok(id)
    }

    #[must_use]
    #[inline]
    pub fn get(&self, id: I) -> Option<&T> {
        self.values.get(id.index())
    }

    #[must_use]
    #[inline]
    pub fn get_mut(&mut self, id: I) -> Option<&mut T> {
        self.values.get_mut(id.index())
    }

    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.values
    }

    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, T> {
        self.values.iter()
    }

    #[inline]
    pub fn iter_enumerated(&self) -> impl Iterator<Item = (I, &T)> {
        self.values.iter().enumerate().map(|(index, value)| {
            let Some(id) = I::from_index(index) else {
                unreachable!("an arena cannot contain an unrepresentable index");
            };
            (id, value)
        })
    }

    #[inline]
    pub fn iter_mut_enumerated(&mut self) -> impl Iterator<Item = (I, &mut T)> {
        self.values.iter_mut().enumerate().map(|(index, value)| {
            let Some(id) = I::from_index(index) else {
                unreachable!("an arena cannot contain an unrepresentable index");
            };
            (id, value)
        })
    }

    #[inline]
    pub fn clear(&mut self) {
        self.values.clear();
    }
}

impl<T, I: ArenaId> Index<I> for Arena<T, I> {
    type Output = T;

    #[inline]
    fn index(&self, id: I) -> &Self::Output {
        &self.values[id.index()]
    }
}

impl<T, I: ArenaId> IndexMut<I> for Arena<T, I> {
    #[inline]
    fn index_mut(&mut self, id: I) -> &mut Self::Output {
        &mut self.values[id.index()]
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ArenaError {
    CapacityExceeded,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ValueId;

    #[test]
    fn arena_assigns_dense_typed_ids() {
        let mut arena = Arena::<u32, ValueId>::new();
        let Ok(first) = arena.push(10) else {
            panic!("small arena must accept a value");
        };
        let Ok(second) = arena.push(20) else {
            panic!("small arena must accept a value");
        };

        assert_eq!(first.index(), 0);
        assert_eq!(second.index(), 1);
        assert_eq!(arena[second], 20);
    }
}
