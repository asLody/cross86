use alloc::{boxed::Box, vec::Vec};
use core::mem::{MaybeUninit, align_of, size_of};
use core::ptr::{self, NonNull};
use core::sync::atomic::{AtomicPtr, Ordering};

use aarch64_codegen::{
    CompiledFault, CompiledFlagRef, CompiledFlags, CompiledRecoveryValue, CompiledSourceMap,
    CompiledSourceMapEntry, CompiledStatepoint, RecoveryImmediate, RecoveryScalar,
};
use aarch64_ir::{GuestMode, StateSlot, Type};
use hashbrown::HashMap;
use runtime::sync::{SpinRwLock, SpinRwLockWriteGuard};

use crate::exception::atomic::{AtomicSite, AtomicSiteSpec};
use crate::exception::tso::{TsoSite, TsoSiteSpec};

use super::{
    CallReturnSite, GuestOffset, RecoveryError, RecoveryFault, RecoveryFaultKind, RecoveryHeader,
    RecoveryStatepoint,
};

const TSO_SITES: usize = 0;
const ATOMIC_SITES: usize = 1;
const FAULTS: usize = 2;
const STATEPOINTS: usize = 3;
const VALUES: usize = 4;
const FLAGS: usize = 5;
const IMMEDIATES: usize = 6;
const CALL_RETURNS: usize = 7;
const SOURCE_MAP: usize = 8;
const SECTION_COUNT: usize = 9;

const SECTION_MASK: u16 = (1 << SECTION_COUNT) - 1;
const FLAG_WIDE_LENS: u16 = 1 << 9;
const FLAG_WIDE_HEADER: u16 = 1 << 10;
const FLAG_SOURCE_MAP_PRESENT: u16 = 1 << 11;
const FLAG_SOURCE_MAP_X86_64: u16 = 1 << 12;
const FLAG_HAS_X87_WINDOW: u16 = 1 << 13;
const ALIGN4_MASK: u16 = (1 << TSO_SITES) | (1 << ATOMIC_SITES);

#[repr(C)]
struct TailHeader {
    guest_start: u64,
    guest_len: u32,
    code_len_bytes: u32,
    return_byte_offset: u32,
    body_word_offset: u16,
    frame_bytes: u16,
    instruction_count: u16,
    flags: u16,
    sm_first_word: u16,
    sm_first_guest_delta: u16,
}

#[repr(C)]
struct WideTailHeader {
    guest_end: u64,
    sm_first_guest: u64,
    body_word_offset: u32,
    frame_bytes: u32,
    sm_first_word: u32,
    _pad: u32,
}

const _: () = {
    assert!(size_of::<TailHeader>() == 32);
    assert!(align_of::<TailHeader>() == 8);
    assert!(size_of::<WideTailHeader>() == 32);
    assert!(align_of::<WideTailHeader>() == 8);
    assert!(align_of::<TsoSite>() == 4);
    assert!(size_of::<TsoSite>() == 8);
    assert!(align_of::<AtomicSite>() == 4);
    assert!(size_of::<AtomicSite>() == 12);
};

#[inline]
const fn section_elem_size(section: usize) -> usize {
    match section {
        TSO_SITES => size_of::<TsoSite>(),
        ATOMIC_SITES => size_of::<AtomicSite>(),
        _ => 1,
    }
}

#[inline]
fn encode_u32(buf: &mut Vec<u8>, mut value: u32) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            buf.push(byte);
            break;
        }
        buf.push(byte | 0x80);
    }
}

#[inline]
fn decode_u32(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    let mut result = 0_u32;
    let mut shift = 0_u32;
    loop {
        let byte = *bytes.get(*pos)?;
        *pos += 1;
        if shift == 28 && byte > 0x0f {
            return None;
        }
        result |= u32::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(result);
        }
        shift += 7;
        if shift >= 32 {
            return None;
        }
    }
}

#[inline]
fn encode_u64(buf: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            buf.push(byte);
            break;
        }
        buf.push(byte | 0x80);
    }
}

#[inline]
fn decode_u64(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0_u64;
    let mut shift = 0_u32;
    loop {
        let byte = *bytes.get(*pos)?;
        *pos += 1;
        if shift == 63 && byte > 1 {
            return None;
        }
        result |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(result);
        }
        shift += 7;
        if shift >= 64 {
            return None;
        }
    }
}

#[inline]
const fn zigzag_i64(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

#[inline]
const fn unzigzag_i64(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

#[inline]
const fn memory_kind_code(kind: RecoveryFaultKind) -> Option<u8> {
    let raw = kind.raw();
    if raw >> 7 != 0 {
        return None;
    }
    let size_idx = match raw & 0x3f {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        16 => 4,
        32 => 5,
        _ => return None,
    };
    let write = if raw & (1 << 6) != 0 { 6 } else { 0 };
    Some(size_idx + write)
}

#[inline]
const fn decode_memory_kind_code(code: u8) -> Option<RecoveryFaultKind> {
    const SIZES: [u32; 6] = [1, 2, 4, 8, 16, 32];
    if code >= 12 {
        return None;
    }
    let write = if code >= 6 { 1 << 6 } else { 0 };
    let bytes = SIZES[(code % 6) as usize];
    Some(RecoveryFaultKind::from_raw(bytes | write))
}

#[inline]
const fn flag_ref_to_code(flag_ref: CompiledFlagRef) -> Option<u32> {
    let raw = flag_ref.raw();
    if raw & (1 << 31) != 0 {
        Some((raw >> 29) & 3)
    } else {
        raw.checked_add(4)
    }
}

#[inline]
const fn code_to_flag_ref(code: u32) -> Option<CompiledFlagRef> {
    if code < 4 {
        CompiledFlagRef::from_raw((1 << 31) | (code << 29))
    } else {
        CompiledFlagRef::from_raw(code - 4)
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
pub(crate) struct RecoveryTail(NonNull<TailHeader>);

unsafe impl Send for RecoveryTail {}
unsafe impl Sync for RecoveryTail {}

impl core::fmt::Debug for RecoveryTail {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_tuple("RecoveryTail").field(&self.0).finish()
    }
}

impl RecoveryTail {
    #[inline]
    fn header(&self) -> &TailHeader {
        unsafe { self.0.as_ref() }
    }

    #[inline]
    fn wide_header(&self) -> Option<&WideTailHeader> {
        if self.header().flags & FLAG_WIDE_HEADER == 0 {
            return None;
        }
        unsafe {
            Some(
                &*self
                    .0
                    .as_ptr()
                    .cast::<u8>()
                    .add(size_of::<TailHeader>())
                    .cast::<WideTailHeader>(),
            )
        }
    }

    fn section_raw(&self, target: usize) -> (*const u8, usize) {
        let flags = self.header().flags;
        let bit = 1_u16 << target;
        if flags & bit == 0 {
            return (ptr::null(), 0);
        }
        let present = flags & SECTION_MASK;
        let len_count = present.count_ones() as usize;
        let wide_lens = flags & FLAG_WIDE_LENS != 0;
        let base = self.0.as_ptr().cast::<u8>();
        let lens_offset = size_of::<TailHeader>()
            + if flags & FLAG_WIDE_HEADER != 0 {
                size_of::<WideTailHeader>()
            } else {
                0
            };
        let mut data_offset = lens_offset + len_count * if wide_lens { 4 } else { 2 };
        if present & ALIGN4_MASK != 0 {
            data_offset = (data_offset + 3) & !3;
        }
        let mut len_index = 0_usize;
        let mut mask = present;
        while mask != 0 {
            let sec = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let len = unsafe {
                if wide_lens {
                    base.add(lens_offset + len_index * 4)
                        .cast::<u32>()
                        .read_unaligned() as usize
                } else {
                    usize::from(
                        base.add(lens_offset + len_index * 2)
                            .cast::<u16>()
                            .read_unaligned(),
                    )
                }
            };
            len_index += 1;
            if sec == target {
                return (unsafe { base.add(data_offset) }, len);
            }
            data_offset += len * section_elem_size(sec);
        }
        (ptr::null(), 0)
    }

    #[inline]
    fn section_bytes(&self, target: usize) -> &[u8] {
        let (ptr, len) = self.section_raw(target);
        if len == 0 {
            return &[];
        }
        unsafe { core::slice::from_raw_parts(ptr, len) }
    }

    #[inline]
    pub(crate) fn tso_sites(&self) -> &[TsoSite] {
        let (ptr, len) = self.section_raw(TSO_SITES);
        if len == 0 {
            return &[];
        }
        unsafe { core::slice::from_raw_parts(ptr.cast::<TsoSite>(), len) }
    }

    #[inline]
    pub(crate) fn atomic_sites(&self) -> &[AtomicSite] {
        let (ptr, len) = self.section_raw(ATOMIC_SITES);
        if len == 0 {
            return &[];
        }
        unsafe { core::slice::from_raw_parts(ptr.cast::<AtomicSite>(), len) }
    }

    #[inline]
    pub(crate) fn guest_start(&self) -> u64 {
        self.header().guest_start
    }

    #[inline]
    pub(crate) fn guest_end(&self) -> u64 {
        if let Some(wide) = self.wide_header() {
            wide.guest_end
        } else {
            self.header()
                .guest_start
                .wrapping_add(u64::from(self.header().guest_len))
        }
    }

    #[inline]
    pub(crate) fn code_len_bytes(&self) -> u32 {
        self.header().code_len_bytes
    }

    #[inline]
    pub(crate) fn body_word_offset(&self) -> u32 {
        if let Some(wide) = self.wide_header() {
            wide.body_word_offset
        } else {
            u32::from(self.header().body_word_offset)
        }
    }

    #[inline]
    pub(crate) fn frame_bytes(&self) -> u32 {
        if let Some(wide) = self.wide_header() {
            wide.frame_bytes
        } else {
            u32::from(self.header().frame_bytes)
        }
    }

    #[inline]
    pub(crate) fn return_byte_offset(&self) -> u32 {
        self.header().return_byte_offset
    }

    #[inline]
    pub(crate) fn instruction_count(&self) -> u16 {
        self.header().instruction_count
    }

    #[inline]
    pub(crate) fn has_source_map(&self) -> bool {
        self.header().flags & FLAG_SOURCE_MAP_PRESENT != 0
    }

    #[inline]
    pub(crate) fn has_x87_window(&self) -> bool {
        self.header().flags & FLAG_HAS_X87_WINDOW != 0
    }

    #[inline]
    fn source_map_first(&self) -> Option<(GuestMode, u32, u64)> {
        let header = self.header();
        if header.flags & FLAG_SOURCE_MAP_PRESENT == 0 {
            return None;
        }
        let mode = if header.flags & FLAG_SOURCE_MAP_X86_64 != 0 {
            GuestMode::X86_64
        } else {
            GuestMode::X86
        };
        if let Some(wide) = self.wide_header() {
            Some((mode, wide.sm_first_word, wide.sm_first_guest))
        } else {
            Some((
                mode,
                u32::from(header.sm_first_word),
                header
                    .guest_start
                    .wrapping_add(u64::from(header.sm_first_guest_delta)),
            ))
        }
    }

    pub(crate) fn lookup_source_map(&self, word_offset: u32) -> Option<CompiledSourceMapEntry> {
        let (mode, first_word, first_guest) = self.source_map_first()?;
        if word_offset < first_word {
            return None;
        }
        let mut cur_word = first_word;
        let mut cur_guest = first_guest;
        let bytes = self.section_bytes(SOURCE_MAP);
        let mut pos = 0_usize;
        while pos < bytes.len() {
            let tag = bytes[pos];
            pos += 1;
            let (dw, dg) = if tag == 0xff {
                let dw = decode_u32(bytes, &mut pos)?;
                let dg = unzigzag_i64(decode_u64(bytes, &mut pos)?);
                (dw, dg)
            } else {
                (u32::from(tag >> 4), i64::from(tag & 0x0f))
            };
            let next_word = cur_word.checked_add(dw)?;
            if next_word > word_offset {
                break;
            }
            cur_word = next_word;
            cur_guest = match mode {
                GuestMode::X86 => u64::from((cur_guest as u32).wrapping_add(dg as i32 as u32)),
                GuestMode::X86_64 => cur_guest.wrapping_add(dg as u64),
            };
        }
        Some(CompiledSourceMapEntry::new(cur_word, cur_guest))
    }

    pub(crate) fn to_owned_source_map(&self) -> CompiledSourceMap {
        let Some((mode, first_word, first_guest)) = self.source_map_first() else {
            return CompiledSourceMap::default();
        };
        let bytes = self.section_bytes(SOURCE_MAP);
        let mut entries = Vec::with_capacity(bytes.len() + 1);
        let mut cur_word = first_word;
        let mut cur_guest = first_guest;
        entries.push(CompiledSourceMapEntry::new(cur_word, cur_guest));
        let mut pos = 0_usize;
        while pos < bytes.len() {
            let tag = bytes[pos];
            pos += 1;
            let (dw, dg) = if tag == 0xff {
                let Some(dw) = decode_u32(bytes, &mut pos) else {
                    break;
                };
                let Some(dg_raw) = decode_u64(bytes, &mut pos) else {
                    break;
                };
                (dw, unzigzag_i64(dg_raw))
            } else {
                (u32::from(tag >> 4), i64::from(tag & 0x0f))
            };
            let Some(next_word) = cur_word.checked_add(dw) else {
                break;
            };
            cur_word = next_word;
            cur_guest = match mode {
                GuestMode::X86 => u64::from((cur_guest as u32).wrapping_add(dg as i32 as u32)),
                GuestMode::X86_64 => cur_guest.wrapping_add(dg as u64),
            };
            entries.push(CompiledSourceMapEntry::new(cur_word, cur_guest));
        }
        CompiledSourceMap::from_entries(mode, entries)
    }

    #[cfg(test)]
    pub(crate) fn fault_count(&self) -> usize {
        let bytes = self.section_bytes(FAULTS);
        let mut pos = 0_usize;
        let mut count = 0_usize;
        while pos < bytes.len() {
            let tag = bytes[pos];
            pos += 1;
            if tag == 0xff {
                if decode_u32(bytes, &mut pos).is_none()
                    || decode_u64(bytes, &mut pos).is_none()
                    || decode_u32(bytes, &mut pos).is_none()
                {
                    break;
                }
            } else {
                if (tag & 0x0f) == 15 && decode_u32(bytes, &mut pos).is_none() {
                    break;
                }
                if decode_u64(bytes, &mut pos).is_none() {
                    break;
                }
            }
            count += 1;
        }
        count
    }

    pub(crate) fn find_fault(&self, word_offset: u32) -> Option<RecoveryFault> {
        let bytes = self.section_bytes(FAULTS);
        let mut pos = 0_usize;
        let mut cur_word = 0_u32;
        let mut cur_guest = 0_u32;
        while pos < bytes.len() {
            let tag = bytes[pos];
            pos += 1;
            let (dw, dg, kind) = if tag == 0xff {
                let dw = decode_u32(bytes, &mut pos)?;
                let dg = unzigzag_i64(decode_u64(bytes, &mut pos)?);
                let raw_kind = decode_u32(bytes, &mut pos)?;
                (dw, dg, RecoveryFaultKind::from_raw(raw_kind))
            } else {
                let code = tag >> 4;
                let low = tag & 0x0f;
                let dw = if low == 15 {
                    decode_u32(bytes, &mut pos)?
                } else {
                    u32::from(low)
                };
                let dg = unzigzag_i64(decode_u64(bytes, &mut pos)?);
                let kind = decode_memory_kind_code(code)?;
                (dw, dg, kind)
            };
            cur_word = cur_word.checked_add(dw)?;
            cur_guest = u32::try_from(i64::from(cur_guest).checked_add(dg)?).ok()?;
            if cur_word >= word_offset {
                return (cur_word == word_offset).then_some(RecoveryFault::from_parts(
                    cur_word,
                    GuestOffset::from_raw(cur_guest),
                    kind,
                ));
            }
        }
        None
    }

    pub(crate) fn statepoint_at_or_before(&self, word_offset: u32) -> Option<RecoveryStatepoint> {
        decode_statepoint_at_or_before(self.section_bytes(STATEPOINTS), word_offset)
    }

    pub(crate) fn for_each_recovery_value_at(
        &self,
        word_offset: u32,
        mut apply: impl FnMut(CompiledRecoveryValue) -> Result<(), RecoveryError>,
    ) -> Result<(), RecoveryError> {
        let bytes = self.section_bytes(VALUES);
        let mut pos = 0_usize;
        let mut cur_word = 0_u32;
        while pos < bytes.len() {
            let dw = decode_u32(bytes, &mut pos).ok_or(RecoveryError::InvalidMetadata)?;
            let slot_idx = *bytes.get(pos).ok_or(RecoveryError::InvalidMetadata)?;
            pos += 1;
            let val_rot = decode_u64(bytes, &mut pos).ok_or(RecoveryError::InvalidMetadata)?;
            cur_word = cur_word
                .checked_add(dw)
                .ok_or(RecoveryError::InvalidMetadata)?;
            if cur_word > word_offset {
                break;
            }
            if cur_word == word_offset {
                let slot = StateSlot::from_index(usize::from(slot_idx))
                    .ok_or(RecoveryError::InvalidMetadata)?;
                let value = RecoveryScalar::from_raw(val_rot.rotate_right(2));
                apply(CompiledRecoveryValue::new(cur_word, slot, value))?;
            }
        }
        Ok(())
    }

    pub(crate) fn recovery_values_vec(&self) -> Vec<CompiledRecoveryValue> {
        let bytes = self.section_bytes(VALUES);
        let mut out = Vec::new();
        let mut pos = 0_usize;
        let mut cur_word = 0_u32;
        while pos < bytes.len() {
            let Some(dw) = decode_u32(bytes, &mut pos) else {
                break;
            };
            let Some(&slot_idx) = bytes.get(pos) else {
                break;
            };
            pos += 1;
            let Some(val_rot) = decode_u64(bytes, &mut pos) else {
                break;
            };
            let Some(next_word) = cur_word.checked_add(dw) else {
                break;
            };
            cur_word = next_word;
            let Some(slot) = StateSlot::from_index(usize::from(slot_idx)) else {
                break;
            };
            out.push(CompiledRecoveryValue::new(
                cur_word,
                slot,
                RecoveryScalar::from_raw(val_rot.rotate_right(2)),
            ));
        }
        out
    }

    pub(crate) fn flag_recipes_vec(&self) -> Vec<CompiledFlags> {
        let bytes = self.section_bytes(FLAGS);
        let mut out = Vec::new();
        let mut pos = 0_usize;
        while pos < bytes.len() {
            let Some(id) = decode_u32(bytes, &mut pos) else {
                break;
            };
            if let Some(recipe) = FLAG_RECIPES.get(id) {
                out.push(recipe);
            }
        }
        out
    }

    pub(crate) fn flag_recipe(&self, index: usize) -> Option<CompiledFlags> {
        let bytes = self.section_bytes(FLAGS);
        let mut pos = 0_usize;
        let mut cur = 0_usize;
        while pos < bytes.len() {
            let id = decode_u32(bytes, &mut pos)?;
            if cur == index {
                return FLAG_RECIPES.get(id);
            }
            cur += 1;
        }
        None
    }

    pub(crate) fn immediate_at(&self, index: usize) -> Option<(u64, Type)> {
        let bytes = self.section_bytes(IMMEDIATES);
        let mut pos = 0_usize;
        let mut cur = 0_usize;
        while pos < bytes.len() {
            let ty_raw = *bytes.get(pos)?;
            pos += 1;
            let value = unzigzag_i64(decode_u64(bytes, &mut pos)?) as u64;
            if cur == index {
                return Some((value, Type::from_u8(ty_raw)?));
            }
            cur += 1;
        }
        None
    }

    pub(crate) fn recovery_immediates_vec(&self) -> Vec<RecoveryImmediate> {
        let bytes = self.section_bytes(IMMEDIATES);
        let mut out = Vec::new();
        let mut pos = 0_usize;
        while pos < bytes.len() {
            let ty_raw = bytes[pos];
            pos += 1;
            let Some(val_raw) = decode_u64(bytes, &mut pos) else {
                break;
            };
            let Some(ty) = Type::from_u8(ty_raw) else {
                break;
            };
            out.push(RecoveryImmediate::new(unzigzag_i64(val_raw) as u64, ty));
        }
        out
    }

    pub(crate) fn find_call_return(&self, word: u32) -> Option<CallReturnSite> {
        let bytes = self.section_bytes(CALL_RETURNS);
        let mut pos = 0_usize;
        let mut cur_word = 0_u32;
        let mut cur_guest = self.guest_start();
        while pos < bytes.len() {
            let dw = decode_u32(bytes, &mut pos)?;
            let dt = decode_u32(bytes, &mut pos)?;
            let dg = unzigzag_i64(decode_u64(bytes, &mut pos)?);
            cur_word = cur_word.checked_add(dw)?;
            cur_guest = cur_guest.wrapping_add(dg as u64);
            let transfer_word_offset = cur_word.checked_sub(dt)?;
            if cur_word >= word {
                return Some(CallReturnSite {
                    transfer_word_offset,
                    word_offset: cur_word,
                    guest_ip: cur_guest,
                });
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_telemetry(
        &self,
        faults: usize,
        recovery_values: usize,
        flag_recipes: usize,
        immediates: usize,
        call_returns: usize,
        sites: usize,
    ) {
        use runtime::telemetry::Cross86Telemetry as T;
        if !T.is_enabled() {
            return;
        }
        T.increment(&T.recovery_units);
        T.add(&T.recovery_faults, faults);
        T.add(&T.recovery_fault_bytes, self.section_bytes(FAULTS).len());
        T.add(
            &T.recovery_statepoint_bytes,
            self.section_bytes(STATEPOINTS).len(),
        );
        T.add(&T.recovery_values, recovery_values);
        T.add(&T.recovery_value_bytes, self.section_bytes(VALUES).len());
        T.add(&T.recovery_flag_recipes, flag_recipes);
        T.add(&T.recovery_flag_bytes, self.section_bytes(FLAGS).len());
        T.add(&T.recovery_immediates, immediates);
        T.add(
            &T.recovery_immediate_bytes,
            self.section_bytes(IMMEDIATES).len(),
        );
        T.add(&T.recovery_call_returns, call_returns);
        T.add(
            &T.recovery_call_return_bytes,
            self.section_bytes(CALL_RETURNS).len(),
        );
        T.add(
            &T.recovery_source_map_bytes,
            self.section_bytes(SOURCE_MAP).len(),
        );
        T.add(&T.recovery_sites, sites);
    }
}

pub(super) fn encode_statepoints_stream(
    guest_start: u64,
    points: &[CompiledStatepoint],
    out: &mut Vec<u8>,
) -> Option<()> {
    out.clear();
    out.reserve(points.len().saturating_mul(3));
    let mut prev_word = 0_u32;
    let mut prev_guest = 0_u32;
    let mut prev_code = u32::MAX;
    for &point in points {
        let converted = RecoveryStatepoint::new(guest_start, point)?;
        CompiledFlagRef::from_raw(converted.flag_ref().raw())?;
        encode_statepoint_entry(
            out,
            converted,
            &mut prev_word,
            &mut prev_guest,
            &mut prev_code,
        )?;
    }
    Some(())
}

pub(super) fn encode_statepoint_entry(
    out: &mut Vec<u8>,
    point: RecoveryStatepoint,
    prev_word: &mut u32,
    prev_guest: &mut u32,
    prev_code: &mut u32,
) -> Option<()> {
    let word = point.word_offset();
    let guest = point.guest_offset();
    let dw = word.checked_sub(*prev_word)?;
    let dg = i64::from(guest) - i64::from(*prev_guest);
    let code = flag_ref_to_code(point.flag_ref())?;
    let sel = if code == *prev_code {
        Some(0_u8)
    } else if code < 11 {
        Some((1 + code) as u8)
    } else {
        None
    };
    if let Some(sel) = sel {
        if dw <= 14 {
            out.push((sel << 4) | (dw as u8));
        } else {
            out.push((sel << 4) | 15);
            encode_u32(out, dw);
        }
        encode_u64(out, zigzag_i64(dg));
    } else {
        out.push(0xff);
        encode_u32(out, dw);
        encode_u64(out, zigzag_i64(dg));
        encode_u32(out, code);
    }
    *prev_word = word;
    *prev_guest = guest;
    *prev_code = code;
    Some(())
}

pub(super) fn decode_statepoint_at_or_before(
    bytes: &[u8],
    word_offset: u32,
) -> Option<RecoveryStatepoint> {
    let mut pos = 0_usize;
    let mut cur_word = 0_u32;
    let mut cur_guest = 0_u32;
    let mut cur_code = u32::MAX;
    let mut found = None;
    while pos < bytes.len() {
        let tag = bytes[pos];
        pos += 1;
        let (dw, dg, code) = if tag == 0xff {
            let dw = decode_u32(bytes, &mut pos)?;
            let dg = unzigzag_i64(decode_u64(bytes, &mut pos)?);
            let code = decode_u32(bytes, &mut pos)?;
            (dw, dg, code)
        } else {
            let sel = tag >> 4;
            let low = tag & 0x0f;
            let dw = if low == 15 {
                decode_u32(bytes, &mut pos)?
            } else {
                u32::from(low)
            };
            let dg = unzigzag_i64(decode_u64(bytes, &mut pos)?);
            let code = if sel == 0 {
                if cur_code == u32::MAX {
                    return None;
                }
                cur_code
            } else if sel < 12 {
                u32::from(sel - 1)
            } else {
                return None;
            };
            (dw, dg, code)
        };
        cur_word = cur_word.checked_add(dw)?;
        if cur_word > word_offset {
            break;
        }
        cur_guest = u32::try_from(i64::from(cur_guest).checked_add(dg)?).ok()?;
        cur_code = code;
        let flags = code_to_flag_ref(code)?;
        found = Some(RecoveryStatepoint::from_parts(
            cur_word,
            GuestOffset::from_raw(cur_guest),
            flags,
        ));
    }
    found
}

const POOL_CHUNK_LEN: usize = 4096;
const POOL_CHUNKS: usize = 4096;

struct FlagRecipePool {
    chunks: [AtomicPtr<CompiledFlags>; POOL_CHUNKS],
    writer: SpinRwLock<PoolWriter>,
}

struct PoolWriter {
    ids: Option<HashMap<CompiledFlags, u32>>,
    len: u32,
}

static FLAG_RECIPES: FlagRecipePool = FlagRecipePool {
    chunks: [const { AtomicPtr::new(ptr::null_mut()) }; POOL_CHUNKS],
    writer: SpinRwLock::new(PoolWriter { ids: None, len: 0 }),
};

pub struct FlagRecipeForkGuard {
    guard: SpinRwLockWriteGuard<'static, PoolWriter>,
}

impl FlagRecipeForkGuard {
    #[inline]
    pub unsafe fn unlock_after_fork_child(self) {
        unsafe { self.guard.unlock_after_fork_child() };
    }
}

#[must_use]
#[inline]
pub fn lock_flag_recipe_pool_for_fork() -> FlagRecipeForkGuard {
    FlagRecipeForkGuard {
        guard: FLAG_RECIPES.writer.write(),
    }
}

impl FlagRecipePool {
    fn get(&self, id: u32) -> Option<CompiledFlags> {
        let id = id as usize;
        let chunk = self
            .chunks
            .get(id / POOL_CHUNK_LEN)?
            .load(Ordering::Acquire);
        if chunk.is_null() {
            return None;
        }
        Some(unsafe { chunk.add(id % POOL_CHUNK_LEN).read() })
    }

    fn intern_into(&self, recipes: &[CompiledFlags], result: &mut Vec<u32>) -> Option<()> {
        result.clear();
        if recipes.is_empty() {
            return Some(());
        }
        result.reserve(recipes.len());
        let mut last: Option<(CompiledFlags, u32)> = None;
        let mut miss_index = None;
        {
            let reader = self.writer.read();
            if let Some(ids) = reader.ids.as_ref() {
                for (index, recipe) in recipes.iter().enumerate() {
                    if let Some((prev, id)) = last
                        && prev == *recipe
                    {
                        result.push(id);
                        continue;
                    }
                    if let Some(&id) = ids.get(recipe) {
                        last = Some((*recipe, id));
                        result.push(id);
                        continue;
                    }
                    miss_index = Some(index);
                    break;
                }
            } else {
                miss_index = Some(0);
            }
        }
        let Some(start) = miss_index else {
            return Some(());
        };
        let mut writer = self.writer.write();
        let writer = &mut *writer;
        let ids = writer.ids.get_or_insert_with(HashMap::new);
        for recipe in &recipes[start..] {
            if let Some((prev, id)) = last
                && prev == *recipe
            {
                result.push(id);
                continue;
            }
            if let Some(&id) = ids.get(recipe) {
                last = Some((*recipe, id));
                result.push(id);
                continue;
            }
            let id = writer.len;
            let index = id as usize;
            let slot = self.chunks.get(index / POOL_CHUNK_LEN)?;
            let mut chunk = slot.load(Ordering::Relaxed);
            if chunk.is_null() {
                let storage: Box<[MaybeUninit<CompiledFlags>]> =
                    Box::new_uninit_slice(POOL_CHUNK_LEN);
                chunk = Box::into_raw(storage).cast::<CompiledFlags>();
                slot.store(chunk, Ordering::Release);
            }
            unsafe { chunk.add(index % POOL_CHUNK_LEN).write(*recipe) };
            writer.len = id.checked_add(1)?;
            ids.insert(*recipe, id);
            last = Some((*recipe, id));
            result.push(id);
        }
        Some(())
    }
}

const INITIAL_CHUNK_WORDS: usize = 4 * 1024;
const MAX_CHUNK_WORDS: usize = 128 * 1024;

pub(crate) struct PreparedRecoveryTail<'a> {
    tail_header: TailHeader,
    wide_header: Option<WideTailHeader>,
    section_lens: [u32; SECTION_COUNT],
    total_bytes: usize,
    scratch: &'a TailScratch,
}

impl<'a> PreparedRecoveryTail<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        header: RecoveryHeader,
        faults: &[CompiledFault],
        statepoints: &[CompiledStatepoint],
        recovery_values: &[CompiledRecoveryValue],
        flag_recipes: &[CompiledFlags],
        recovery_immediates: &[RecoveryImmediate],
        source_map: &CompiledSourceMap,
        call_returns: &[CallReturnSite],
        scratch: &'a mut TailScratch,
    ) -> Option<Self> {
        if call_returns
            .windows(2)
            .any(|sites| sites[0].word_offset >= sites[1].transfer_word_offset)
            || call_returns.iter().any(|site| {
                site.transfer_word_offset > site.word_offset
                    || u64::from(site.word_offset) * 4 >= u64::from(header.code_len_bytes)
            })
        {
            return None;
        }

        scratch.fault_bytes.clear();
        scratch.fault_bytes.reserve(faults.len().saturating_mul(3));
        let mut prev_word = 0_u32;
        let mut prev_guest = 0_u32;
        for &fault in faults {
            let converted = RecoveryFault::new(header.guest_start, fault)?;
            let word = converted.word_offset();
            let guest = converted.guest_offset();
            let dw = word.checked_sub(prev_word)?;
            let dg = i64::from(guest) - i64::from(prev_guest);
            if let Some(code) = memory_kind_code(converted.raw_kind()) {
                if dw <= 14 {
                    scratch.fault_bytes.push((code << 4) | (dw as u8));
                } else {
                    scratch.fault_bytes.push((code << 4) | 15);
                    encode_u32(&mut scratch.fault_bytes, dw);
                }
                encode_u64(&mut scratch.fault_bytes, zigzag_i64(dg));
            } else {
                scratch.fault_bytes.push(0xff);
                encode_u32(&mut scratch.fault_bytes, dw);
                encode_u64(&mut scratch.fault_bytes, zigzag_i64(dg));
                encode_u32(&mut scratch.fault_bytes, converted.raw_kind().raw());
            }
            prev_word = word;
            prev_guest = guest;
        }

        encode_statepoints_stream(
            header.guest_start,
            statepoints,
            &mut scratch.statepoint_bytes,
        )?;

        scratch.value_bytes.clear();
        if !recovery_values.is_empty() {
            scratch
                .value_bytes
                .reserve(recovery_values.len().saturating_mul(4));
            let mut prev_rv_word = 0_u32;
            for &rv in recovery_values {
                let dw = rv.word_offset().checked_sub(prev_rv_word)?;
                let slot_idx = rv.slot().index();
                if StateSlot::from_index(slot_idx) != Some(rv.slot()) {
                    return None;
                }
                encode_u32(&mut scratch.value_bytes, dw);
                scratch.value_bytes.push(slot_idx as u8);
                encode_u64(&mut scratch.value_bytes, rv.value().raw().rotate_left(2));
                prev_rv_word = rv.word_offset();
            }
        }

        FLAG_RECIPES.intern_into(flag_recipes, &mut scratch.flag_ids)?;
        scratch.flag_bytes.clear();
        if !scratch.flag_ids.is_empty() {
            scratch
                .flag_bytes
                .reserve(scratch.flag_ids.len().saturating_mul(2));
            for &id in &scratch.flag_ids {
                encode_u32(&mut scratch.flag_bytes, id);
            }
        }

        scratch.immediate_bytes.clear();
        if !recovery_immediates.is_empty() {
            scratch
                .immediate_bytes
                .reserve(recovery_immediates.len().saturating_mul(3));
            for &imm in recovery_immediates {
                scratch.immediate_bytes.push(imm.ty() as u8);
                encode_u64(&mut scratch.immediate_bytes, zigzag_i64(imm.value() as i64));
            }
        }

        scratch.call_return_bytes.clear();
        if !call_returns.is_empty() {
            scratch
                .call_return_bytes
                .reserve(call_returns.len().saturating_mul(4));
            let mut prev_cr_word = 0_u32;
            let mut prev_cr_guest = header.guest_start;
            for &site in call_returns {
                let dw = site.word_offset.checked_sub(prev_cr_word)?;
                let dt = site.word_offset.checked_sub(site.transfer_word_offset)?;
                let dg = site.guest_ip.wrapping_sub(prev_cr_guest) as i64;
                encode_u32(&mut scratch.call_return_bytes, dw);
                encode_u32(&mut scratch.call_return_bytes, dt);
                encode_u64(&mut scratch.call_return_bytes, zigzag_i64(dg));
                prev_cr_word = site.word_offset;
                prev_cr_guest = site.guest_ip;
            }
        }

        scratch.source_map_bytes.clear();
        let sm_header = source_map.header();
        let sm_present = !source_map.is_empty();
        if sm_present {
            let mut iter = source_map.iter();
            let first = iter.next()?;
            let mut emitted = 1_usize;
            if source_map.len() > 1 {
                scratch.source_map_bytes.reserve(source_map.len());
                let mut prev_sm_word = first.word_offset();
                let mut prev_sm_guest = first.guest_ip();
                let is_x86 = sm_header.mode() == GuestMode::X86;
                for entry in iter {
                    let dw = entry.word_offset().checked_sub(prev_sm_word)?;
                    let dg = if is_x86 {
                        i64::from(
                            (entry.guest_ip() as u32).wrapping_sub(prev_sm_guest as u32) as i32
                        )
                    } else {
                        entry.guest_ip().wrapping_sub(prev_sm_guest) as i64
                    };
                    if dw <= 14 && (0..=15).contains(&dg) {
                        scratch
                            .source_map_bytes
                            .push(((dw as u8) << 4) | (dg as u8));
                    } else {
                        scratch.source_map_bytes.push(0xff);
                        encode_u32(&mut scratch.source_map_bytes, dw);
                        encode_u64(&mut scratch.source_map_bytes, zigzag_i64(dg));
                    }
                    prev_sm_word = entry.word_offset();
                    prev_sm_guest = entry.guest_ip();
                    emitted += 1;
                }
            }
            if emitted != source_map.len() {
                return None;
            }
        }

        let section_lens = [
            u32::try_from(scratch.tso_sites.len()).ok()?,
            u32::try_from(scratch.atomic_sites.len()).ok()?,
            u32::try_from(scratch.fault_bytes.len()).ok()?,
            u32::try_from(scratch.statepoint_bytes.len()).ok()?,
            u32::try_from(scratch.value_bytes.len()).ok()?,
            u32::try_from(scratch.flag_bytes.len()).ok()?,
            u32::try_from(scratch.immediate_bytes.len()).ok()?,
            u32::try_from(scratch.call_return_bytes.len()).ok()?,
            u32::try_from(scratch.source_map_bytes.len()).ok()?,
        ];

        let mut flags = 0_u16;
        let mut wide_lens = false;
        let mut len_count = 0_usize;
        for (sec, &len) in section_lens.iter().enumerate() {
            if len != 0 {
                flags |= 1_u16 << sec;
                len_count += 1;
                if len > u32::from(u16::MAX) {
                    wide_lens = true;
                }
            }
        }
        if wide_lens {
            flags |= FLAG_WIDE_LENS;
        }
        if sm_present {
            flags |= FLAG_SOURCE_MAP_PRESENT;
            if sm_header.mode() == GuestMode::X86_64 {
                flags |= FLAG_SOURCE_MAP_X86_64;
            }
        }
        let has_x87_recovery = recovery_values.iter().any(|rv| {
            matches!(
                rv.slot(),
                StateSlot::X87Slot(_) | StateSlot::X87Ext80Slot(_) | StateSlot::X87Meta
            )
        });
        if header.has_x87_window || has_x87_recovery {
            flags |= FLAG_HAS_X87_WINDOW;
        }

        let guest_len_opt = header
            .guest_end
            .checked_sub(header.guest_start)
            .and_then(|d| u32::try_from(d).ok());
        let body_u16 = u16::try_from(header.body_word_offset).ok();
        let frame_u16 = u16::try_from(header.frame_bytes).ok();
        let sm_word_u16 = if sm_present {
            u16::try_from(sm_header.first_word()).ok()
        } else {
            Some(0)
        };
        let sm_guest_delta_u16 = if sm_present {
            sm_header
                .first_guest()
                .checked_sub(header.guest_start)
                .and_then(|d| u16::try_from(d).ok())
        } else {
            Some(0)
        };

        let wide_header = match (
            guest_len_opt,
            body_u16,
            frame_u16,
            sm_word_u16,
            sm_guest_delta_u16,
        ) {
            (Some(_), Some(_), Some(_), Some(_), Some(_)) => None,
            _ => {
                flags |= FLAG_WIDE_HEADER;
                Some(WideTailHeader {
                    guest_end: header.guest_end,
                    sm_first_guest: sm_header.first_guest(),
                    body_word_offset: header.body_word_offset,
                    frame_bytes: header.frame_bytes,
                    sm_first_word: sm_header.first_word(),
                    _pad: 0,
                })
            }
        };

        let tail_header = TailHeader {
            guest_start: header.guest_start,
            guest_len: guest_len_opt.unwrap_or(0),
            code_len_bytes: header.code_len_bytes,
            return_byte_offset: header.return_byte_offset,
            body_word_offset: body_u16.unwrap_or(0),
            frame_bytes: frame_u16.unwrap_or(0),
            instruction_count: header.instruction_count,
            flags,
            sm_first_word: sm_word_u16.unwrap_or(0),
            sm_first_guest_delta: sm_guest_delta_u16.unwrap_or(0),
        };

        let mut end = size_of::<TailHeader>()
            + if wide_header.is_some() {
                size_of::<WideTailHeader>()
            } else {
                0
            }
            + len_count * if wide_lens { 4 } else { 2 };
        if flags & ALIGN4_MASK != 0 {
            end = end.checked_next_multiple_of(4)?;
        }
        for (sec, &len) in section_lens.iter().enumerate() {
            if len != 0 {
                end = end.checked_add((len as usize).checked_mul(section_elem_size(sec))?)?;
            }
        }

        Some(Self {
            tail_header,
            wide_header,
            section_lens,
            total_bytes: end,
            scratch: &*scratch,
        })
    }

    pub(crate) fn commit(self, arena: &mut TailArena) -> Option<RecoveryTail> {
        let base = arena.allocate(self.total_bytes)?;
        let flags = self.tail_header.flags;
        let wide_lens = flags & FLAG_WIDE_LENS != 0;
        unsafe {
            let ptr = base.as_ptr();
            ptr.cast::<TailHeader>().write(self.tail_header);
            let mut offset = size_of::<TailHeader>();
            if let Some(wide) = self.wide_header {
                ptr.add(offset).cast::<WideTailHeader>().write(wide);
                offset += size_of::<WideTailHeader>();
            }
            for &len in &self.section_lens {
                if len == 0 {
                    continue;
                }
                if wide_lens {
                    ptr.add(offset).cast::<u32>().write_unaligned(len);
                    offset += 4;
                } else {
                    ptr.add(offset).cast::<u16>().write_unaligned(len as u16);
                    offset += 2;
                }
            }
            if flags & ALIGN4_MASK != 0 {
                let aligned = (offset + 3) & !3;
                if aligned > offset {
                    ptr::write_bytes(ptr.add(offset), 0, aligned - offset);
                    offset = aligned;
                }
            }
            if !self.scratch.tso_sites.is_empty() {
                let dst = ptr.add(offset).cast::<TsoSite>();
                for (i, &spec) in self.scratch.tso_sites.iter().enumerate() {
                    dst.add(i).write(TsoSite::from_spec(spec));
                }
                offset += self.scratch.tso_sites.len() * size_of::<TsoSite>();
            }
            if !self.scratch.atomic_sites.is_empty() {
                let dst = ptr.add(offset).cast::<AtomicSite>();
                for (i, &spec) in self.scratch.atomic_sites.iter().enumerate() {
                    dst.add(i).write(AtomicSite::from_spec(spec));
                }
                offset += self.scratch.atomic_sites.len() * size_of::<AtomicSite>();
            }
            for slice in [
                self.scratch.fault_bytes.as_slice(),
                self.scratch.statepoint_bytes.as_slice(),
                self.scratch.value_bytes.as_slice(),
                self.scratch.flag_bytes.as_slice(),
                self.scratch.immediate_bytes.as_slice(),
                self.scratch.call_return_bytes.as_slice(),
                self.scratch.source_map_bytes.as_slice(),
            ] {
                if !slice.is_empty() {
                    ptr::copy_nonoverlapping(slice.as_ptr(), ptr.add(offset), slice.len());
                    offset += slice.len();
                }
            }
            debug_assert_eq!(offset, self.total_bytes);
        }
        Some(RecoveryTail(base.cast()))
    }
}

#[derive(Debug, Default)]
pub(crate) struct TailScratch {
    pub(crate) tso_sites: Vec<TsoSiteSpec>,
    pub(crate) atomic_sites: Vec<AtomicSiteSpec>,
    fault_bytes: Vec<u8>,
    statepoint_bytes: Vec<u8>,
    value_bytes: Vec<u8>,
    flag_ids: Vec<u32>,
    flag_bytes: Vec<u8>,
    immediate_bytes: Vec<u8>,
    call_return_bytes: Vec<u8>,
    source_map_bytes: Vec<u8>,
}

#[derive(Debug)]
struct TailChunk {
    ptr: NonNull<MaybeUninit<u64>>,
    len: usize,
}

unsafe impl Send for TailChunk {}
unsafe impl Sync for TailChunk {}

impl TailChunk {
    fn new(words: usize) -> Option<Self> {
        let storage: Box<[MaybeUninit<u64>]> = Box::new_uninit_slice(words);
        let ptr = NonNull::new(Box::into_raw(storage).cast::<MaybeUninit<u64>>())?;
        Some(Self { ptr, len: words })
    }

    fn ptr_at(&self, word_offset: usize) -> NonNull<u8> {
        debug_assert!(word_offset <= self.len);
        unsafe { NonNull::new_unchecked(self.ptr.as_ptr().add(word_offset).cast()) }
    }
}

impl Drop for TailChunk {
    fn drop(&mut self) {
        unsafe {
            drop(Box::from_raw(ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr(),
                self.len,
            )));
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct TailArena {
    chunks: Vec<TailChunk>,
    used_words: usize,
    chunk_words: usize,
    large: Vec<TailChunk>,
}

impl TailArena {
    fn allocate(&mut self, bytes: usize) -> Option<NonNull<u8>> {
        let words = bytes.div_ceil(size_of::<u64>()).max(1);
        if words > MAX_CHUNK_WORDS {
            self.large.push(TailChunk::new(words)?);
            return Some(self.large.last()?.ptr_at(0));
        }
        if self.chunks.is_empty() || self.used_words + words > self.chunk_words {
            let next_words = if self.chunk_words == 0 {
                INITIAL_CHUNK_WORDS
            } else {
                (self.chunk_words * 2).min(MAX_CHUNK_WORDS)
            }
            .max(words);
            self.chunks.push(TailChunk::new(next_words)?);
            self.chunk_words = next_words;
            self.used_words = 0;
        }
        let chunk = self.chunks.last()?;
        let start = self.used_words;
        self.used_words += words;
        Some(chunk.ptr_at(start))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile::atomic::{AtomicFallback, AtomicSlowPath};
    use crate::compile::tso::TsoPatch;
    use aarch64_codegen::{CompiledFlagRef, CompiledSourceMapEntry};
    use aarch64_ir::FlagArithmetic;
    use core::num::NonZeroU64;
    use runtime::code::PublishedCodeLayout;

    #[test]
    fn memory_kind_code_round_trips_all_common_sizes_and_rejects_extras() {
        for write in [false, true] {
            for bytes in [1_u32, 2, 4, 8, 16, 32] {
                let raw = bytes | if write { 1 << 6 } else { 0 };
                let kind = RecoveryFaultKind::from_raw(raw);
                let code =
                    memory_kind_code(kind).unwrap_or_else(|| panic!("expected compact code"));
                assert!(code < 12);
                assert_eq!(decode_memory_kind_code(code), Some(kind));
            }
        }
        assert_eq!(
            memory_kind_code(RecoveryFaultKind::from_raw(8 | (1 << 7))),
            None
        );
        assert_eq!(memory_kind_code(RecoveryFaultKind::from_raw(3)), None);
        assert_eq!(memory_kind_code(RecoveryFaultKind::from_raw(1 << 14)), None);
        assert_eq!(decode_memory_kind_code(12), None);
    }

    #[test]
    fn narrow_tail_round_trips_inline_sites_and_all_streams() {
        let mut arena = TailArena::default();
        let mut scratch = TailScratch::default();
        let layout = PublishedCodeLayout::contiguous(
            NonZeroU64::new(0x1000_0000).unwrap_or_else(|| unreachable!()),
            4096,
        );
        scratch.tso_sites.push(
            TsoSiteSpec::new(
                layout,
                TsoPatch::Load {
                    fault_offset: 8,
                    fallback_offset: 64,
                    branch_word: 0,
                },
            )
            .unwrap_or_else(|| panic!("valid tso load")),
        );
        scratch.tso_sites.push(
            TsoSiteSpec::new(
                layout,
                TsoPatch::Store {
                    fault_offset: 16,
                    fallback_offset: 80,
                    branch_word: 0,
                },
            )
            .unwrap_or_else(|| panic!("valid tso store")),
        );
        scratch.atomic_sites.push(
            AtomicSiteSpec::new(
                layout,
                AtomicSlowPath {
                    fault_offset: 24,
                    fallback: AtomicFallback::Redirect {
                        entry_offset: 120,
                        branch_word: 0,
                    },
                },
            )
            .unwrap_or_else(|| panic!("valid atomic redirect")),
        );

        let values = [
            CompiledRecoveryValue::new(0, StateSlot::Gpr(0), RecoveryScalar::guest_gpr(5)),
            CompiledRecoveryValue::new(
                0,
                StateSlot::YmmHigh(3),
                RecoveryScalar::vector_register(7),
            ),
            CompiledRecoveryValue::new(
                12,
                StateSlot::Gpr(15),
                RecoveryScalar::from_raw((2_u64 << 62) | 2),
            ),
            CompiledRecoveryValue::new(200, StateSlot::Flags, RecoveryScalar::vector_spill(64)),
        ];
        let flags = [
            CompiledFlags::Native {
                carry_inverted: false,
            },
            CompiledFlags::Nzcv {
                carry_inverted: true,
            },
            CompiledFlags::ArithmeticOperands {
                operation: FlagArithmetic::Add,
                lhs: RecoveryScalar::guest_gpr(0),
                rhs: RecoveryScalar::guest_gpr(1),
                bits: 64,
            },
        ];
        let immediates = [
            RecoveryImmediate::new(0, Type::V128),
            RecoveryImmediate::new(1, Type::I8),
            RecoveryImmediate::new(u64::MAX, Type::I64),
            RecoveryImmediate::new(i64::MIN as u64, Type::I64),
            RecoveryImmediate::new(i64::MAX as u64, Type::Address64),
            RecoveryImmediate::new(0x1234_5678, Type::I32),
        ];
        let call_returns = [
            CallReturnSite {
                transfer_word_offset: 4,
                word_offset: 6,
                guest_ip: 0x4010_0020,
            },
            CallReturnSite {
                transfer_word_offset: 20,
                word_offset: 24,
                guest_ip: 0x400f_ff00,
            },
        ];
        let source_map = CompiledSourceMap::from_entries(
            GuestMode::X86_64,
            [
                CompiledSourceMapEntry::new(2, 0x4010_0000),
                CompiledSourceMapEntry::new(5, 0x4010_0004),
                CompiledSourceMapEntry::new(40, 0x400f_ffe0),
                CompiledSourceMapEntry::new(41, 0x4010_5000),
            ],
        );
        let header = RecoveryHeader {
            code_len_bytes: 4096,
            body_word_offset: 4,
            frame_bytes: 128,
            return_byte_offset: 4000,
            guest_start: 0x4010_0000,
            guest_end: 0x4010_0200,
            instruction_count: 19,
            has_x87_window: false,
        };

        let tail = PreparedRecoveryTail::prepare(
            header,
            &[],
            &[],
            &values,
            &flags,
            &immediates,
            &source_map,
            &call_returns,
            &mut scratch,
        )
        .unwrap_or_else(|| panic!("prepare narrow tail"))
        .commit(&mut arena)
        .unwrap_or_else(|| panic!("commit narrow tail"));

        assert_eq!(tail.header().flags & FLAG_WIDE_HEADER, 0);
        assert_eq!(tail.header().flags & FLAG_WIDE_LENS, 0);
        assert_eq!(tail.guest_start(), 0x4010_0000);
        assert_eq!(tail.guest_end(), 0x4010_0200);
        assert_eq!(tail.body_word_offset(), 4);
        assert_eq!(tail.frame_bytes(), 128);
        assert_eq!(tail.return_byte_offset(), 4000);
        assert_eq!(tail.instruction_count(), 19);

        let tso = tail.tso_sites();
        assert_eq!(tso.len(), 2);
        assert_eq!((tso.as_ptr() as usize) % align_of::<TsoSite>(), 0);
        assert_eq!(tso[0].hot_pc(layout), 0x1000_0008);
        assert_eq!(tso[0].cold_pc(layout), Some(0x1000_0040));
        assert_eq!(tso[1].hot_pc(layout), 0x1000_0010);
        assert_eq!(tso[1].cold_pc(layout), Some(0x1000_0054));

        let atomic = tail.atomic_sites();
        assert_eq!(atomic.len(), 1);
        assert_eq!((atomic.as_ptr() as usize) % align_of::<AtomicSite>(), 0);
        assert_eq!(atomic[0].fault_pc(layout), 0x1000_0018);

        assert_eq!(tail.recovery_values_vec(), values);
        let mut collected = Vec::new();
        tail.for_each_recovery_value_at(0, |rv| {
            collected.push(rv);
            Ok(())
        })
        .unwrap_or_else(|e| panic!("iter values failed: {e:?}"));
        assert_eq!(collected.as_slice(), &values[..2]);

        assert_eq!(tail.flag_recipes_vec(), flags);
        for (i, &recipe) in flags.iter().enumerate() {
            assert_eq!(tail.flag_recipe(i), Some(recipe));
        }
        assert_eq!(tail.flag_recipe(flags.len()), None);

        assert_eq!(tail.recovery_immediates_vec(), immediates);
        for (i, &imm) in immediates.iter().enumerate() {
            assert_eq!(tail.immediate_at(i), Some((imm.value(), imm.ty())));
        }
        assert_eq!(tail.immediate_at(immediates.len()), None);

        assert_eq!(tail.find_call_return(5), Some(call_returns[0]));
        assert_eq!(tail.find_call_return(6), Some(call_returns[0]));
        assert_eq!(tail.find_call_return(7), Some(call_returns[1]));
        assert_eq!(tail.find_call_return(25), None);

        assert_eq!(tail.to_owned_source_map(), source_map);
        assert_eq!(tail.lookup_source_map(1), None);
        assert_eq!(
            tail.lookup_source_map(2),
            Some(CompiledSourceMapEntry::new(2, 0x4010_0000))
        );
        assert_eq!(
            tail.lookup_source_map(39),
            Some(CompiledSourceMapEntry::new(5, 0x4010_0004))
        );
        assert_eq!(
            tail.lookup_source_map(40),
            Some(CompiledSourceMapEntry::new(40, 0x400f_ffe0))
        );
        assert_eq!(
            tail.lookup_source_map(99),
            Some(CompiledSourceMapEntry::new(41, 0x4010_5000))
        );
    }

    #[test]
    fn wide_header_wide_lens_and_x86_source_map_wrapping_round_trip() {
        let mut arena = TailArena::default();
        let mut scratch = TailScratch::default();
        let mut values = Vec::with_capacity(20_000);
        for i in 0..20_000_u32 {
            values.push(CompiledRecoveryValue::new(
                i * 4,
                StateSlot::Gpr((i % 16) as u8),
                RecoveryScalar::vector_spill(i * 8),
            ));
        }
        let source_map = CompiledSourceMap::from_entries(
            GuestMode::X86,
            [
                CompiledSourceMapEntry::new(70_000, 0xffff_fff8),
                CompiledSourceMapEntry::new(70_002, 0x0000_0004),
                CompiledSourceMapEntry::new(70_030, 0xffff_ff00),
            ],
        );
        let header = RecoveryHeader {
            code_len_bytes: 512_000,
            body_word_offset: 70_000,
            frame_bytes: 80_000,
            return_byte_offset: 500_000,
            guest_start: 0x0000_0001_0000_0000,
            guest_end: 0x0000_0002_1000_0000,
            instruction_count: 500,
            has_x87_window: false,
        };

        let tail = PreparedRecoveryTail::prepare(
            header,
            &[],
            &[],
            &values,
            &[],
            &[],
            &source_map,
            &[],
            &mut scratch,
        )
        .unwrap_or_else(|| panic!("prepare wide tail"))
        .commit(&mut arena)
        .unwrap_or_else(|| panic!("commit wide tail"));

        assert_ne!(tail.header().flags & FLAG_WIDE_HEADER, 0);
        assert_ne!(tail.header().flags & FLAG_WIDE_LENS, 0);
        assert_eq!(tail.guest_start(), header.guest_start);
        assert_eq!(tail.guest_end(), header.guest_end);
        assert_eq!(tail.body_word_offset(), 70_000);
        assert_eq!(tail.frame_bytes(), 80_000);
        assert_eq!(tail.recovery_values_vec(), values);
        assert_eq!(tail.to_owned_source_map(), source_map);
        assert_eq!(
            tail.lookup_source_map(70_002),
            Some(CompiledSourceMapEntry::new(70_002, 0x0000_0004))
        );
        assert_eq!(
            tail.lookup_source_map(70_030),
            Some(CompiledSourceMapEntry::new(70_030, 0xffff_ff00))
        );
    }

    #[test]
    fn statepoint_stream_handles_repeated_compact_wide_and_negative_guest_deltas() {
        let mut bytes = Vec::new();
        let mut prev_word = 0_u32;
        let mut prev_guest = 0_u32;
        let mut prev_code = u32::MAX;
        let points = [
            RecoveryStatepoint::from_parts(
                2,
                GuestOffset::from_raw(100),
                CompiledFlagRef::from_raw(1 << 31).unwrap_or_else(|| unreachable!()),
            ),
            RecoveryStatepoint::from_parts(
                5,
                GuestOffset::from_raw(92),
                CompiledFlagRef::from_raw(1 << 31).unwrap_or_else(|| unreachable!()),
            ),
            RecoveryStatepoint::from_parts(
                30,
                GuestOffset::from_raw(140),
                CompiledFlagRef::from_raw(5).unwrap_or_else(|| unreachable!()),
            ),
            RecoveryStatepoint::from_parts(
                35,
                GuestOffset::from_raw(12),
                CompiledFlagRef::from_raw(25).unwrap_or_else(|| unreachable!()),
            ),
        ];
        for point in points {
            assert!(
                encode_statepoint_entry(
                    &mut bytes,
                    point,
                    &mut prev_word,
                    &mut prev_guest,
                    &mut prev_code,
                )
                .is_some()
            );
        }
        assert_eq!(decode_statepoint_at_or_before(&bytes, 1), None);
        assert_eq!(decode_statepoint_at_or_before(&bytes, 2), Some(points[0]));
        assert_eq!(decode_statepoint_at_or_before(&bytes, 4), Some(points[0]));
        assert_eq!(decode_statepoint_at_or_before(&bytes, 5), Some(points[1]));
        assert_eq!(decode_statepoint_at_or_before(&bytes, 29), Some(points[1]));
        assert_eq!(decode_statepoint_at_or_before(&bytes, 30), Some(points[2]));
        assert_eq!(decode_statepoint_at_or_before(&bytes, 35), Some(points[3]));
        assert_eq!(decode_statepoint_at_or_before(&bytes, 999), Some(points[3]));
    }
}
