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

/// Host-to-guest instruction boundaries relative to one unit-local base.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CompiledSourceMap {
    mode: GuestMode,
    wide: bool,
    first_word: u32,
    count: u32,
    first_guest: u64,
    entries: Vec<u32>,
}

impl Default for CompiledSourceMap {
    fn default() -> Self {
        Self {
            mode: GuestMode::X86_64,
            wide: false,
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
                + self.entries.len() * core::mem::size_of::<u32>()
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
        self.view().get(index)
    }

    #[must_use]
    pub fn iter(&self) -> SourceMapIter<'_> {
        SourceMapIter {
            map: self.view(),
            index: 0,
        }
    }

    #[must_use]
    pub fn lookup(&self, word_offset: u32) -> Option<CompiledSourceMapEntry> {
        self.view().lookup(word_offset)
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

    /// The fields besides the entries, for storing the map elsewhere.
    #[must_use]
    pub const fn header(&self) -> SourceMapHeader {
        SourceMapHeader {
            mode: self.mode,
            wide: self.wide,
            first_word: self.first_word,
            count: self.count,
            first_guest: self.first_guest,
        }
    }

    #[must_use]
    pub fn entries(&self) -> &[u32] {
        &self.entries
    }

    #[must_use]
    pub fn into_entries(self) -> Vec<u32> {
        self.entries
    }

    #[must_use]
    pub fn view(&self) -> SourceMapView<'_> {
        SourceMapView::new(self.header(), &self.entries)
    }
    #[must_use]
    pub fn from_entries(
        mode: GuestMode,
        entries: impl IntoIterator<Item = CompiledSourceMapEntry>,
    ) -> Self {
        let mut builder = SourceMapBuilder::from_buffer(mode, Vec::new());
        for entry in entries {
            let _ = builder.push(entry.word_offset(), entry.guest_ip());
        }
        builder.finish()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SourceMapHeader {
    mode: GuestMode,
    wide: bool,
    first_word: u32,
    count: u32,
    first_guest: u64,
}

impl SourceMapHeader {
    #[must_use]
    pub const fn mode(self) -> GuestMode {
        self.mode
    }

    #[must_use]
    pub const fn first_word(self) -> u32 {
        self.first_word
    }

    #[must_use]
    pub const fn count(self) -> u32 {
        self.count
    }

    #[must_use]
    pub const fn first_guest(self) -> u64 {
        self.first_guest
    }
}

/// A source map whose entries are stored elsewhere, read like the owned map.
#[derive(Copy, Clone, Debug)]
pub struct SourceMapView<'a> {
    header: SourceMapHeader,
    entries: &'a [u32],
}

impl<'a> SourceMapView<'a> {
    #[must_use]
    pub const fn new(header: SourceMapHeader, entries: &'a [u32]) -> Self {
        Self { header, entries }
    }

    #[must_use]
    pub const fn len(self) -> usize {
        self.header.count as usize
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.header.count == 0
    }

    #[must_use]
    pub const fn first(self) -> Option<CompiledSourceMapEntry> {
        if self.header.count == 0 {
            None
        } else {
            Some(CompiledSourceMapEntry::new(
                self.header.first_word,
                self.header.first_guest,
            ))
        }
    }

    #[must_use]
    pub fn get(self, index: usize) -> Option<CompiledSourceMapEntry> {
        if index == 0 {
            return self.first();
        }
        let (word, guest) = self.entry_delta(index.checked_sub(1)?)?;
        self.resolve(word, guest)
    }

    #[must_use]
    pub fn lookup(self, word_offset: u32) -> Option<CompiledSourceMapEntry> {
        if self.is_empty() || word_offset < self.header.first_word {
            return None;
        }
        let relative = word_offset - self.header.first_word;
        let index = if self.header.wide {
            let mut start = 0;
            let mut end = self.entries.len() / 2;
            while start < end {
                let middle = start + (end - start) / 2;
                if self.entries[middle * 2] <= relative {
                    start = middle + 1;
                } else {
                    end = middle;
                }
            }
            start
        } else {
            self.entries
                .partition_point(|entry| *entry >> 16 <= relative)
        };
        if index == 0 {
            self.first()
        } else {
            let (word, guest) = self.entry_delta(index - 1)?;
            self.resolve(word, guest)
        }
    }

    /// An owned copy, for exporting the map.
    #[must_use]
    pub fn to_owned_map(self) -> CompiledSourceMap {
        CompiledSourceMap {
            mode: self.header.mode,
            wide: self.header.wide,
            first_word: self.header.first_word,
            count: self.header.count,
            first_guest: self.header.first_guest,
            entries: self.entries.to_vec(),
        }
    }

    fn entry_delta(self, index: usize) -> Option<(u32, i32)> {
        if self.header.wide {
            let start = index.checked_mul(2)?;
            Some((
                *self.entries.get(start)?,
                *self.entries.get(start + 1)? as i32,
            ))
        } else {
            let entry = *self.entries.get(index)?;
            Some((entry >> 16, i32::from(entry as u16 as i16)))
        }
    }

    fn resolve(self, word: u32, guest: i32) -> Option<CompiledSourceMapEntry> {
        let guest_ip = match self.header.mode {
            GuestMode::X86 => {
                u64::from((self.header.first_guest as u32).wrapping_add(guest as u32))
            }
            GuestMode::X86_64 => self
                .header
                .first_guest
                .checked_add_signed(i64::from(guest))?,
        };
        Some(CompiledSourceMapEntry::new(
            self.header.first_word.checked_add(word)?,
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
    map: SourceMapView<'a>,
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
    entries: Vec<u32>,
    last_guest: u64,
}

impl SourceMapBuilder {
    #[cfg(test)]
    pub(super) fn with_capacity(mode: GuestMode, capacity: usize) -> Self {
        Self::from_buffer(mode, Vec::with_capacity(capacity.saturating_sub(1)))
    }

    pub(super) fn from_buffer(mode: GuestMode, mut entries: Vec<u32>) -> Self {
        entries.clear();
        Self {
            map: CompiledSourceMap {
                mode,
                ..CompiledSourceMap::default()
            },
            entries,
            last_guest: 0,
        }
    }

    #[inline]
    pub(super) fn last_guest(&self) -> Option<u64> {
        (!self.map.is_empty()).then_some(self.last_guest)
    }

    #[inline]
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
        if !self.map.wide
            && let (Ok(word), Ok(guest)) = (u16::try_from(word), i16::try_from(delta))
        {
            self.entries
                .push((u32::from(word) << 16) | u32::from(guest as u16));
        } else {
            self.push_wide(word, delta);
        }
        self.map.count = count;
        self.last_guest = guest;
        true
    }

    #[cold]
    #[inline(never)]
    fn push_wide(&mut self, word: u32, delta: i32) {
        if !self.map.wide {
            let packed = core::mem::take(&mut self.entries);
            self.entries = Vec::with_capacity(packed.len().saturating_mul(2) + 2);
            for entry in packed {
                self.entries.push(entry >> 16);
                self.entries.push(i32::from(entry as u16 as i16) as u32);
            }
            self.map.wide = true;
        }
        self.entries.push(word);
        self.entries.push(delta as u32);
    }

    pub(super) fn finish(mut self) -> CompiledSourceMap {
        self.map.entries = self.entries;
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
        assert_eq!(map.encoded_bytes(), 24);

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

    #[test]
    fn wide_boundaries_round_trip() {
        let mut builder = SourceMapBuilder::with_capacity(GuestMode::X86_64, 3);
        assert!(builder.push(4, 0x1_0000));
        assert!(builder.push(70_004, 0x1_0000 + 40_000));
        assert!(builder.push(70_012, 0x1_0000 - 40_000));
        let map = builder.finish();

        assert_eq!(map.encoded_bytes(), 32);
        assert_eq!(
            map.iter().collect::<Vec<_>>(),
            [
                CompiledSourceMapEntry::new(4, 0x1_0000),
                CompiledSourceMapEntry::new(70_004, 0x1_0000 + 40_000),
                CompiledSourceMapEntry::new(70_012, 0x1_0000 - 40_000),
            ]
        );
        assert_eq!(
            map.lookup(70_010),
            Some(CompiledSourceMapEntry::new(70_004, 0x1_0000 + 40_000))
        );
    }
}
