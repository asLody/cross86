use alloc::vec::Vec;
use core::iter::FusedIterator;

use aarch64_ir::GuestMode;
use serde::{Deserialize, Serialize};

/// Guest instruction boundary in the emitted AArch64 body.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct CompiledSourceMapEntry {
    word_offset: u32,
    guest_ip: u64,
}

impl CompiledSourceMapEntry {
    #[must_use]
    pub const fn new(word_offset: u32, guest_ip: u64) -> Self {
        Self {
            word_offset,
            guest_ip,
        }
    }

    #[must_use]
    pub const fn word_offset(self) -> u32 {
        self.word_offset
    }

    #[must_use]
    pub const fn guest_ip(self) -> u64 {
        self.guest_ip
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
struct SourceDelta {
    word: u32,
    guest: i32,
}

/// Host-to-guest instruction boundaries relative to one unit-local base.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CompiledSourceMap {
    mode: GuestMode,
    first_word: u32,
    count: u32,
    first_guest: u64,
    entries: Vec<SourceDelta>,
}

impl Default for CompiledSourceMap {
    fn default() -> Self {
        Self {
            mode: GuestMode::X86_64,
            first_word: 0,
            count: 0,
            first_guest: 0,
            entries: Vec::new(),
        }
    }
}

impl CompiledSourceMap {
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count as usize
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn rebase_guest(&mut self, old_base: u64, new_base: u64) -> bool {
        if self.is_empty() {
            return true;
        }
        let Some(offset) = self.first_guest.checked_sub(old_base) else {
            return false;
        };
        let Some(first_guest) = new_base.checked_add(offset) else {
            return false;
        };
        self.first_guest = first_guest;
        true
    }

    #[must_use]
    pub const fn encoded_bytes(&self) -> usize {
        if self.count == 0 {
            0
        } else {
            core::mem::size_of::<CompiledSourceMapEntry>()
                + self.entries.len() * core::mem::size_of::<SourceDelta>()
        }
    }

    #[must_use]
    pub const fn first(&self) -> Option<CompiledSourceMapEntry> {
        if self.count == 0 {
            None
        } else {
            Some(CompiledSourceMapEntry::new(
                self.first_word,
                self.first_guest,
            ))
        }
    }

    #[must_use]
    pub fn get(&self, index: usize) -> Option<CompiledSourceMapEntry> {
        if index == 0 {
            return self.first();
        }
        self.entries
            .get(index.checked_sub(1)?)
            .and_then(|delta| self.resolve(*delta))
    }

    #[must_use]
    pub fn iter(&self) -> SourceMapIter<'_> {
        SourceMapIter {
            map: self,
            index: 0,
        }
    }

    #[must_use]
    pub fn lookup(&self, word_offset: u32) -> Option<CompiledSourceMapEntry> {
        if self.is_empty() || word_offset < self.first_word {
            return None;
        }
        let relative = word_offset - self.first_word;
        let index = self.entries.partition_point(|entry| entry.word <= relative);
        if index == 0 {
            self.first()
        } else {
            self.resolve(self.entries[index - 1])
        }
    }

    pub fn shift_words(&mut self, words: u32) -> bool {
        if self.is_empty() {
            return true;
        }
        let Some(offset) = self.first_word.checked_add(words) else {
            return false;
        };
        self.first_word = offset;
        true
    }

    fn resolve(&self, delta: SourceDelta) -> Option<CompiledSourceMapEntry> {
        let guest_ip = match self.mode {
            GuestMode::X86 => u64::from((self.first_guest as u32).wrapping_add(delta.guest as u32)),
            GuestMode::X86_64 => self
                .first_guest
                .checked_add_signed(i64::from(delta.guest))?,
        };
        Some(CompiledSourceMapEntry::new(
            self.first_word.checked_add(delta.word)?,
            guest_ip,
        ))
    }
}

impl<'a> IntoIterator for &'a CompiledSourceMap {
    type Item = CompiledSourceMapEntry;
    type IntoIter = SourceMapIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

pub struct SourceMapIter<'a> {
    map: &'a CompiledSourceMap,
    index: usize,
}

impl Iterator for SourceMapIter<'_> {
    type Item = CompiledSourceMapEntry;

    fn next(&mut self) -> Option<Self::Item> {
        let entry = self.map.get(self.index)?;
        self.index += 1;
        Some(entry)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.map.len().saturating_sub(self.index);
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for SourceMapIter<'_> {}
impl FusedIterator for SourceMapIter<'_> {}

#[derive(Default)]
pub(super) struct SourceMapBuilder {
    map: CompiledSourceMap,
    last_guest: u64,
}

impl SourceMapBuilder {
    pub(super) fn with_capacity(mode: GuestMode, capacity: usize) -> Self {
        Self {
            map: CompiledSourceMap {
                mode,
                entries: Vec::with_capacity(capacity.saturating_sub(1)),
                ..CompiledSourceMap::default()
            },
            last_guest: 0,
        }
    }

    pub(super) fn last_guest(&self) -> Option<u64> {
        (!self.map.is_empty()).then_some(self.last_guest)
    }

    pub(super) fn push(&mut self, word: u32, guest: u64) -> bool {
        if self.map.is_empty() {
            self.map.first_word = word;
            self.map.first_guest = guest;
            self.map.count = 1;
            self.last_guest = guest;
            return true;
        }
        let Some(word) = word.checked_sub(self.map.first_word) else {
            return false;
        };
        let delta = match self.map.mode {
            GuestMode::X86 => (guest as u32).wrapping_sub(self.map.first_guest as u32) as i32,
            GuestMode::X86_64 => {
                let Ok(delta) = i32::try_from(i128::from(guest) - i128::from(self.map.first_guest))
                else {
                    return false;
                };
                delta
            }
        };
        let Some(count) = self.map.count.checked_add(1) else {
            return false;
        };
        self.map.entries.push(SourceDelta { word, guest: delta });
        self.map.count = count;
        self.last_guest = guest;
        true
    }

    pub(super) fn finish(self) -> CompiledSourceMap {
        self.map
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundaries_round_trip() {
        let mut builder = SourceMapBuilder::with_capacity(GuestMode::X86_64, 3);
        assert!(builder.push(4, 0x1000));
        assert!(builder.push(4, 0x0ff0));
        assert!(builder.push(300, 0x1020));
        let mut map = builder.finish();
        assert!(map.shift_words(7));

        assert_eq!(
            map.iter().collect::<Vec<_>>(),
            [
                CompiledSourceMapEntry::new(11, 0x1000),
                CompiledSourceMapEntry::new(11, 0x0ff0),
                CompiledSourceMapEntry::new(307, 0x1020),
            ]
        );
        assert_eq!(
            map.lookup(12),
            Some(CompiledSourceMapEntry::new(11, 0x0ff0))
        );
    }

    #[test]
    fn x86_address_wrap_round_trips() {
        let mut builder = SourceMapBuilder::with_capacity(GuestMode::X86, 2);
        assert!(builder.push(1, 0xffff_fff0));
        assert!(builder.push(2, 0));
        assert_eq!(
            builder.finish().get(1),
            Some(CompiledSourceMapEntry::new(2, 0))
        );
    }
}

const _: () = assert!(core::mem::size_of::<SourceDelta>() == 8);
