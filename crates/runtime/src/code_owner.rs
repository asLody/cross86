use alloc::sync::Arc;
use core::fmt;
use core::num::NonZeroU64;

/// Owns one executable mapping used by cached compiled units.
///
/// # Safety
///
/// The reported range must remain mapped, readable, executable, and available for
/// platform code patching until the final `Arc` reference is dropped.
pub unsafe trait MappedCodeOwner: fmt::Debug + Send + Sync {
    fn base(&self) -> NonZeroU64;
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone)]
pub struct MappedCodeOwnership {
    owner: Arc<dyn MappedCodeOwner>,
    base: NonZeroU64,
    len: usize,
}

impl MappedCodeOwnership {
    #[must_use]
    pub fn new<T>(owner: Arc<T>) -> Option<Self>
    where
        T: MappedCodeOwner + 'static,
    {
        let base = owner.base();
        let len = owner.len();
        if owner.is_empty() || base.get().checked_add(len as u64).is_none() {
            return None;
        }
        Some(Self { owner, base, len })
    }

    #[must_use]
    pub const fn base(&self) -> NonZeroU64 {
        self.base
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    #[must_use]
    pub fn contains(&self, start: u64, len: u32) -> bool {
        let Some(owner_end) = self.base.get().checked_add(self.len as u64) else {
            return false;
        };
        let Some(end) = start.checked_add(u64::from(len)) else {
            return false;
        };
        start >= self.base.get() && start < end && end <= owner_end
    }
}

impl fmt::Debug for MappedCodeOwnership {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MappedCodeOwnership")
            .field("base", &self.base)
            .field("len", &self.len)
            .field("owner", &self.owner)
            .finish()
    }
}

impl PartialEq for MappedCodeOwnership {
    fn eq(&self, other: &Self) -> bool {
        self.base == other.base && self.len == other.len && Arc::ptr_eq(&self.owner, &other.owner)
    }
}

impl Eq for MappedCodeOwnership {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MappedCode {
    owner: MappedCodeOwnership,
    start: NonZeroU64,
    word_len: usize,
}

impl MappedCode {
    #[must_use]
    pub fn new(words: &[u32], owner: MappedCodeOwnership) -> Option<Self> {
        let start = NonZeroU64::new(words.as_ptr() as u64)?;
        let byte_len = words
            .len()
            .checked_mul(core::mem::size_of::<u32>())
            .and_then(|len| u32::try_from(len).ok())
            .filter(|len| *len != 0)?;
        if !owner.contains(start.get(), byte_len) {
            return None;
        }
        Some(Self {
            owner,
            start,
            word_len: words.len(),
        })
    }

    #[must_use]
    pub fn words(&self) -> &[u32] {
        // The owner keeps the validated executable range alive, and `start`
        // came from an aligned `u32` slice inside that range.
        unsafe { core::slice::from_raw_parts(self.start.get() as *const u32, self.word_len) }
    }

    #[must_use]
    pub const fn start(&self) -> NonZeroU64 {
        self.start
    }

    #[must_use]
    pub const fn ownership(&self) -> &MappedCodeOwnership {
        &self.owner
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{boxed::Box, vec};

    #[derive(Debug)]
    struct TestOwner {
        words: Box<[u32]>,
    }

    unsafe impl MappedCodeOwner for TestOwner {
        fn base(&self) -> NonZeroU64 {
            NonZeroU64::new(self.words.as_ptr() as u64)
                .unwrap_or_else(|| unreachable!("heap address is non-zero"))
        }

        fn len(&self) -> usize {
            size_of_val(self.words.as_ref())
        }
    }

    #[test]
    fn ownership_keeps_and_bounds_the_mapping() {
        let owner = Arc::new(TestOwner {
            words: vec![0_u32; 8].into_boxed_slice(),
        });
        let base = owner.base().get();
        let ownership = MappedCodeOwnership::new(Arc::clone(&owner))
            .unwrap_or_else(|| panic!("valid owner rejected"));

        assert!(ownership.contains(base, 32));
        assert!(!ownership.contains(base - 4, 4));
        assert!(!ownership.contains(base + 16, 32));
        drop(owner);
        assert!(ownership.contains(base, 32));
    }

    #[test]
    fn mapped_code_keeps_the_original_words() {
        let owner = Arc::new(TestOwner {
            words: vec![1_u32, 2, 3, 4].into_boxed_slice(),
        });
        let words = owner.words.as_ref();
        let start = words.as_ptr();
        let ownership = MappedCodeOwnership::new(Arc::clone(&owner))
            .unwrap_or_else(|| panic!("valid owner rejected"));
        let code = MappedCode::new(words, ownership)
            .unwrap_or_else(|| panic!("valid mapped code rejected"));

        drop(owner);
        assert_eq!(code.words(), [1, 2, 3, 4]);
        assert_eq!(code.words().as_ptr(), start);
    }
}
