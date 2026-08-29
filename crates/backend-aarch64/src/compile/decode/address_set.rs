use alloc::{vec, vec::Vec};

pub(super) struct AddressSet {
    values: Vec<u64>,
}

impl AddressSet {
    pub(super) fn with(value: u64) -> Self {
        Self {
            values: vec![value],
        }
    }

    pub(super) const fn new() -> Self {
        Self { values: Vec::new() }
    }

    pub(super) fn first(&self) -> Option<u64> {
        self.values.last().copied()
    }

    pub(super) fn contains(&self, value: u64) -> bool {
        self.search(value).is_ok()
    }

    pub(super) fn insert(&mut self, value: u64) -> bool {
        let Err(index) = self.search(value) else {
            return false;
        };
        self.values.insert(index, value);
        true
    }

    pub(super) fn remove(&mut self, value: u64) -> bool {
        let Ok(index) = self.search(value) else {
            return false;
        };
        self.values.remove(index);
        true
    }

    pub(super) fn pop_first(&mut self) -> Option<u64> {
        self.values.pop()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub(super) fn len(&self) -> usize {
        self.values.len()
    }

    fn search(&self, value: u64) -> Result<usize, usize> {
        self.values
            .binary_search_by(|candidate| value.cmp(candidate))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_sorted_set_semantics() {
        let mut set = AddressSet::new();
        for value in [9, 1, 7, 3, 5, 0, 8, 2, 6, 4] {
            assert!(set.insert(value));
        }
        assert!(!set.insert(5));
        assert_eq!(
            set.values.iter().copied().collect::<Vec<_>>(),
            (0..10).rev().collect::<Vec<_>>()
        );
        assert!(set.remove(5));
        assert!(!set.remove(5));
        assert!(!set.contains(5));
        assert_eq!(set.pop_first(), Some(0));
        assert_eq!(
            set.values.iter().copied().collect::<Vec<_>>(),
            vec![9, 8, 7, 6, 4, 3, 2, 1]
        );
    }
}
