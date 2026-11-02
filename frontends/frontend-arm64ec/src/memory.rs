use core::sync::atomic::{AtomicU64, Ordering};

use runtime::compile::{CodeImage, CodeSource, GuestRange, MemoryOrderOverride, StaticTarget};
use runtime::frontend::Frontend;
use runtime::memory::{ExecutableRange, FrontendMemoryError, MemoryPerms};
use spin::RwLock;

use crate::abi::x64_code_range;
use crate::ntdll::{self, MemoryBasicInformation};

const MEM_COMMIT: u32 = 0x1000;
const PAGE_NOACCESS: u32 = 0x01;
const PAGE_READONLY: u32 = 0x02;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_WRITECOPY: u32 = 0x08;
const PAGE_EXECUTE: u32 = 0x10;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
const PAGE_GUARD: u32 = 0x100;
const MEM_IMAGE: u32 = 0x0100_0000;
const CODE_RANGE_CACHE_SIZE: usize = 256;
const PERMISSION_CACHE_SIZE: usize = 256;
const FAST_FORWARD_SEQUENCE: [u8; 10] =
    [0x48, 0x8b, 0xc4, 0x48, 0x89, 0x58, 0x20, 0x55, 0x5d, 0xe9];
const NATIVE_LEAF_LIMIT: usize = 48;
const NATIVE_LEAF_PATHS: usize = 8;
const TEB_REGISTER_INDEX: u32 = 18;
const TEB_REGISTER: u32 = 1 << TEB_REGISTER_INDEX;

#[derive(Copy, Clone)]
struct CodeRangeCacheEntry {
    mapping_start: u64,
    mapping_end: u64,
    code_start: u64,
    code_end: u64,
    translated: bool,
    image_mapping: bool,
    entry_validated: bool,
    stamp: u64,
}

impl CodeRangeCacheEntry {
    const EMPTY: Self = Self {
        mapping_start: 0,
        mapping_end: 0,
        code_start: 0,
        code_end: 0,
        translated: false,
        image_mapping: false,
        entry_validated: false,
        stamp: 0,
    };
}

struct CodeRangeCache {
    entries: [CodeRangeCacheEntry; CODE_RANGE_CACHE_SIZE],
    len: usize,
    clock: u64,
}

impl CodeRangeCache {
    const fn new() -> Self {
        Self {
            entries: [CodeRangeCacheEntry::EMPTY; CODE_RANGE_CACHE_SIZE],
            len: 0,
            clock: 0,
        }
    }

    fn find(&self, address: u64) -> Option<CodeRangeCacheEntry> {
        let index = self.entries[..self.len].partition_point(|entry| entry.code_start <= address);
        let index = index.checked_sub(1)?;
        if address >= self.entries[index].code_end {
            return None;
        }
        Some(self.entries[index])
    }

    fn insert(&mut self, mut entry: CodeRangeCacheEntry) {
        if self.len == CODE_RANGE_CACHE_SIZE {
            let victim = self.entries[..self.len]
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.stamp)
                .map_or(0, |(index, _)| index);
            self.entries.copy_within(victim + 1..self.len, victim);
            self.len -= 1;
        }

        let index =
            self.entries[..self.len].partition_point(|cached| cached.code_start < entry.code_start);
        self.entries.copy_within(index..self.len, index + 1);
        entry.stamp = self.next_stamp();
        self.entries[index] = entry;
        self.len += 1;
    }

    fn invalidate(&mut self, range: Option<(u64, u64)>) -> usize {
        let mut retained = 0;
        for index in 0..self.len {
            let entry = self.entries[index];
            let invalidate = range.is_none_or(|(start, end)| {
                ranges_overlap(start, end, entry.mapping_start, entry.mapping_end)
            });
            if !invalidate {
                self.entries[retained] = entry;
                retained += 1;
            }
        }
        let evicted = self.len - retained;
        self.len = retained;
        evicted
    }

    fn contains_entry_validated_range(&self, start: u64, end: u64) -> bool {
        let mut cursor = start;
        while cursor < end {
            let Some(entry) = self.find(cursor) else {
                return false;
            };
            if !entry.entry_validated || entry.code_end <= cursor {
                return false;
            }
            cursor = entry.code_end.min(end);
        }
        start < end
    }

    fn next_stamp(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1).max(1);
        self.clock
    }
}

#[derive(Copy, Clone)]
struct PermissionCacheEntry {
    start: u64,
    end: u64,
    perms: MemoryPerms,
    stamp: u64,
}

impl PermissionCacheEntry {
    const EMPTY: Self = Self {
        start: 0,
        end: 0,
        perms: MemoryPerms::empty(),
        stamp: 0,
    };
}

struct PermissionCache {
    entries: [PermissionCacheEntry; PERMISSION_CACHE_SIZE],
    len: usize,
    clock: u64,
}

impl PermissionCache {
    const fn new() -> Self {
        Self {
            entries: [PermissionCacheEntry::EMPTY; PERMISSION_CACHE_SIZE],
            len: 0,
            clock: 0,
        }
    }

    fn find(&self, address: u64) -> Option<MemoryPerms> {
        let index = self.entries[..self.len].partition_point(|entry| entry.start <= address);
        let entry = self.entries.get(index.checked_sub(1)?)?;
        (address < entry.end).then_some(entry.perms)
    }

    fn insert(&mut self, mut entry: PermissionCacheEntry) {
        self.invalidate(Some((entry.start, entry.end)));

        if self.len == PERMISSION_CACHE_SIZE {
            let victim = self.entries[..self.len]
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.stamp)
                .map_or(0, |(index, _)| index);
            self.entries.copy_within(victim + 1..self.len, victim);
            self.len -= 1;
        }

        let index = self.entries[..self.len].partition_point(|cached| cached.start < entry.start);
        self.entries.copy_within(index..self.len, index + 1);
        self.clock = self.clock.wrapping_add(1).max(1);
        entry.stamp = self.clock;
        self.entries[index] = entry;
        self.len += 1;
    }

    fn invalidate(&mut self, range: Option<(u64, u64)>) {
        let mut retained = 0;
        for index in 0..self.len {
            let entry = self.entries[index];
            if range.is_some_and(|(start, end)| !ranges_overlap(start, end, entry.start, entry.end))
            {
                self.entries[retained] = entry;
                retained += 1;
            }
        }
        self.len = retained;
    }
}

static CODE_RANGE_SEQUENCE: AtomicU64 = AtomicU64::new(1);
static CODE_RANGE_CACHE: RwLock<CodeRangeCache> = RwLock::new(CodeRangeCache::new());
static PERMISSION_CACHE: RwLock<PermissionCache> = RwLock::new(PermissionCache::new());

#[derive(Copy, Clone, Debug, Default)]
pub struct Arm64EcFrontend;

impl CodeSource for Arm64EcFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let (start, end) =
            cached_x64_code_range(guest_rip)?.ok_or(FrontendMemoryError::NotExecutable)?;
        Ok(ExecutableRange { start, end })
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        if copy_cached_code(guest_rip, dst) {
            return Ok(());
        }
        read_process_memory(guest_rip, dst)
    }

    fn supplies_static_executable_ranges(&self) -> bool {
        true
    }

    fn static_executable_range(&self, guest_address: u64) -> Option<ExecutableRange> {
        let (start, end) = cached_static_x64_code_range(guest_address).ok()??;
        Some(ExecutableRange { start, end })
    }

    fn code_image(&self, guest_address: u64) -> Option<CodeImage> {
        crate::image_identity::query(guest_address)
    }

    fn cache_guest_profile(&self, image: CodeImage) -> Option<u64> {
        crate::volatile_metadata::cache_guest_profile(image)
    }

    fn cache_image_covers_source(&self, _image: CodeImage) -> bool {
        true
    }

    fn cache_artifact_ranges_are_portable(&self, image: CodeImage, ranges: &[GuestRange]) -> bool {
        crate::image_identity::ranges_are_portable(image, ranges)
    }

    fn classify_static_target(&self, guest_rip: u64) -> StaticTarget {
        match crate::abi::classify_code_target(guest_rip) {
            crate::abi::CodeTarget::Arm64Ec(_) => StaticTarget::Native,
            crate::abi::CodeTarget::X64(_) => StaticTarget::Translated,
        }
    }

    fn has_memory_order_overrides(&self) -> bool {
        true
    }

    fn memory_order_override(&self, guest_rip: u64) -> MemoryOrderOverride {
        crate::volatile_metadata::memory_order_override(guest_rip)
    }
}

impl Frontend for Arm64EcFrontend {
    fn read_memory(&self, guest_addr: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        read_process_memory(guest_addr, dst)
    }

    fn query_memory_perms(&self, guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        cached_memory_perms(guest_addr)
    }

    fn requires_code_validation(&self, guest_rip: u64) -> bool {
        cached_x64_code_range(guest_rip).is_ok_and(|range| range.is_some())
            && is_entry_validated_code_range(guest_rip, 1)
    }
}

/// Resolves an x64 fast-forward-sequence export thunk to its ARM64EC body and
/// whether the body is a pure integer leaf.
pub(crate) fn resolve_native_ffs(address: u64) -> Option<(u64, bool)> {
    let mut thunk = [0; 14];
    read_process_memory(address, &mut thunk).ok()?;
    if thunk[..FAST_FORWARD_SEQUENCE.len()] != FAST_FORWARD_SEQUENCE {
        return None;
    }
    let displacement = i32::from_le_bytes(thunk[10..14].try_into().ok()?);
    let body = address
        .checked_add(thunk.len() as u64)?
        .checked_add_signed(i64::from(displacement))?;
    if body & 3 != 0
        || crate::abi::classify_code_target(body) != crate::abi::CodeTarget::Arm64Ec(body)
    {
        return None;
    }
    Some((body, pure_integer_leaf(body)))
}

/// Walks every path of a native body up to its returns. A leaf runs on the JIT
/// stack with the guest's FPCR and without the state a fault needs, so it may
/// only compute in volatile registers and touch memory it cannot fault on, which
/// is the thread's TEB and what the TEB points to. The flags it clobbers are
/// volatile across x64 calls, as on the full native exit.
fn pure_integer_leaf(entry: u64) -> bool {
    let mut pending = [(entry, TEB_REGISTER); NATIVE_LEAF_PATHS];
    let mut paths = 1;
    let mut budget = NATIVE_LEAF_LIMIT;
    while paths > 0 {
        paths -= 1;
        let (mut address, mut teb) = pending[paths];
        loop {
            if budget == 0 {
                return false;
            }
            budget -= 1;
            let mut bytes = [0; 4];
            if read_process_memory(address, &mut bytes).is_err() {
                return false;
            }
            let word = u32::from_le_bytes(bytes);
            match leaf_step(word, &mut teb) {
                LeafStep::Return => break,
                LeafStep::Next => address = address.saturating_add(4),
                LeafStep::Branch(delta) => address = address.saturating_add_signed(delta),
                LeafStep::Fork(delta) => {
                    if paths == pending.len() {
                        return false;
                    }
                    pending[paths] = (address.saturating_add_signed(delta), teb);
                    paths += 1;
                    address = address.saturating_add(4);
                }
                LeafStep::Reject => return false,
            }
        }
    }
    true
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum LeafStep {
    Return,
    Next,
    Branch(i64),
    Fork(i64),
    Reject,
}

const fn sign_extended(value: u32, bits: u32) -> i64 {
    ((value as i64) << (64 - bits)) >> (64 - bits)
}

/// `teb` holds a bit for each register known to point into the TEB or to what
/// it points to.
fn leaf_step(word: u32, teb: &mut u32) -> LeafStep {
    let rd = word & 31;
    let rn = (word >> 5) & 31;
    let rm = (word >> 16) & 31;
    let ra = (word >> 10) & 31;
    if word == 0xd65f_03c0 {
        return LeafStep::Return;
    }
    if word == 0xd503_201f {
        return LeafStep::Next;
    }
    if word & 0xfc00_0000 == 0x1400_0000 {
        return LeafStep::Branch(sign_extended(word & 0x03ff_ffff, 26) * 4);
    }
    if word & 0xff00_0010 == 0x5400_0000 {
        return LeafStep::Fork(sign_extended((word >> 5) & 0x7_ffff, 19) * 4);
    }
    if word & 0x7e00_0000 == 0x3400_0000 {
        return if allowed_leaf_register(rd) {
            LeafStep::Fork(sign_extended((word >> 5) & 0x7_ffff, 19) * 4)
        } else {
            LeafStep::Reject
        };
    }
    if word & 0x7e00_0000 == 0x3600_0000 {
        return if allowed_leaf_register(rd) {
            LeafStep::Fork(sign_extended((word >> 5) & 0x3fff, 14) * 4)
        } else {
            LeafStep::Reject
        };
    }
    // FMOV from a vector register reads it and depends on no FPCR state.
    if word & 0x7fff_fc00 == 0x1e26_0000 && word >> 31 == 0 || word & 0xffff_fc00 == 0x9e66_0000 {
        return leaf_write(rd, teb);
    }
    if let Some(step) = leaf_memory(word, teb) {
        return step;
    }
    // Add and subtract: an immediate or extended form reads SP as register 31,
    // and writes it unless it sets flags. A result based on the TEB stays in it.
    let flag_setting = word & 0x2000_0000 != 0;
    let immediate = word & 0x1f00_0000 == 0x1100_0000;
    let extended = word & 0x1fe0_0000 == 0x0b20_0000;
    let shifted = word & 0x1f20_0000 == 0x0b00_0000;
    if immediate || extended || shifted {
        if (immediate || extended) && (rn == 31 || (rd == 31 && !flag_setting)) {
            return LeafStep::Reject;
        }
        if !(allowed_leaf_register(rn) || rn == TEB_REGISTER_INDEX)
            || (!immediate && !allowed_leaf_register(rm))
        {
            return LeafStep::Reject;
        }
        let derived = *teb & (1 << rn) != 0;
        let step = leaf_write(rd, teb);
        if derived && rd != 31 {
            *teb |= 1 << rd;
        }
        return step;
    }
    let registers_read = if word & 0x1f80_0000 == 0x1280_0000 {
        // Move wide.
        [31, 31, 31]
    } else if word & 0x1f80_0000 == 0x1200_0000 {
        // Logical immediate: register 31 is SP as a result unless flags are set.
        if rd == 31 && word & 0x6000_0000 != 0x6000_0000 {
            return LeafStep::Reject;
        }
        [rn, 31, 31]
    } else if word & 0x1f00_0000 == 0x0a00_0000 {
        // Logical shifted register.
        [rn, rm, 31]
    } else if word & 0x1f80_0000 == 0x1300_0000 {
        // Bitfield.
        [rn, 31, 31]
    } else if word & 0x1f80_0000 == 0x1380_0000 {
        // Extract.
        [rn, rm, 31]
    } else if word & 0x1fe0_0000 == 0x1a80_0000 {
        // Conditional select.
        [rn, rm, 31]
    } else if word & 0x5fe0_0000 == 0x1ac0_0000 {
        // Two sources: divide, shift variable.
        [rn, rm, 31]
    } else if word & 0x5fff_0000 == 0x5ac0_0000 {
        // One source: bit and byte reversal, count leading.
        [rn, 31, 31]
    } else if word & 0x1f00_0000 == 0x1b00_0000 {
        // Three sources: multiply.
        [rn, rm, ra]
    } else {
        return LeafStep::Reject;
    };
    if !registers_read.into_iter().all(allowed_leaf_register) {
        return LeafStep::Reject;
    }
    leaf_write(rd, teb)
}

fn leaf_write(rd: u32, teb: &mut u32) -> LeafStep {
    if !allowed_leaf_register(rd) {
        return LeafStep::Reject;
    }
    *teb &= !(1 << rd);
    LeafStep::Next
}

/// Loads through the TEB or what it points to and stores to the TEB itself.
fn leaf_memory(word: u32, teb: &mut u32) -> Option<LeafStep> {
    let unsigned_immediate = word & 0x3b00_0000 == 0x3900_0000;
    let register_offset = word & 0x3b20_0c00 == 0x3820_0800;
    if !unsigned_immediate && !register_offset {
        return None;
    }
    let rt = word & 31;
    let rn = (word >> 5) & 31;
    let opc = (word >> 22) & 3;
    let size = word >> 30;
    if word & (1 << 26) != 0 || (register_offset && !allowed_leaf_register((word >> 16) & 31)) {
        return Some(LeafStep::Reject);
    }
    if opc == 0 {
        return Some(if rn == TEB_REGISTER_INDEX && allowed_leaf_register(rt) {
            LeafStep::Next
        } else {
            LeafStep::Reject
        });
    }
    // Register-sized loads and sign-extending ones; size 3 with a sign is PRFM.
    if *teb & (1 << rn) == 0 || (opc > 1 && size == 3) {
        return Some(LeafStep::Reject);
    }
    let step = leaf_write(rt, teb);
    if size == 3 && rt != 31 {
        *teb |= 1 << rt;
    }
    Some(step)
}

const fn allowed_leaf_register(register: u32) -> bool {
    matches!(register, 0..=16 | 31)
}

fn executable_allocation_range(first: MemoryBasicInformation) -> (u64, u64) {
    let allocation = first.allocation_base as u64;
    let mut start = first.base_address as u64;
    let mut end = start.saturating_add(first.region_size as u64);

    for _ in 0..65_536 {
        let Some(address) = start.checked_sub(1) else {
            break;
        };
        let Ok(previous) = query(address) else {
            break;
        };
        let previous_start = previous.base_address as u64;
        let previous_end = previous_start.saturating_add(previous.region_size as u64);
        if previous.allocation_base as u64 != allocation
            || !is_executable(previous.protection)
            || previous_end != start
            || previous_start >= start
        {
            break;
        }
        start = previous_start;
    }

    for _ in 0..65_536 {
        let Ok(next) = query(end) else {
            break;
        };
        let next_start = next.base_address as u64;
        let next_end = next_start.saturating_add(next.region_size as u64);
        if next.allocation_base as u64 != allocation
            || !is_executable(next.protection)
            || next_start != end
            || next_end <= end
        {
            break;
        }
        end = next_end;
    }

    (start, end)
}

fn cached_x64_code_range(address: u64) -> Result<Option<(u64, u64)>, FrontendMemoryError> {
    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = CODE_RANGE_CACHE.read();
        let entry = cache.find(address);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            drop(cache);
            continue;
        }
        if let Some(entry) = entry {
            return Ok(entry
                .translated
                .then_some((entry.code_start, entry.code_end)));
        }
        drop(cache);

        let info = query(address)?;
        let image_mapping = info.kind == MEM_IMAGE;
        let executable = is_executable(info.protection);
        if !allows_x64_translation(
            info.protection,
            ntdll::uses_wine_synchronous_notifications(),
        ) {
            return Err(FrontendMemoryError::NotExecutable);
        }
        let (mapping_start, mapping_end) = if executable {
            // SMC write windows can split one allocation into adjacent regions
            // whose protection differs even though an x86 instruction spans them.
            executable_allocation_range(info)
        } else {
            // Wine's ARM64EC protocol identifies x64 code through the EC bitmap.
            // Its host mapping may remain RW because only translated AArch64 is
            // executed. Keep this exception local to the queried region so native
            // Windows DEP checks and unrelated Wine mappings remain strict.
            let start = info.base_address as u64;
            (start, start.saturating_add(info.region_size as u64))
        };
        let Some((code_start, code_end)) = x64_code_range(address, mapping_start, mapping_end)
        else {
            let code_start = address & !0xfff;
            let code_end = code_start.saturating_add(0x1000).min(mapping_end);
            let mut cache = CODE_RANGE_CACHE.write();
            if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
                continue;
            }
            cache.insert(CodeRangeCacheEntry {
                mapping_start,
                mapping_end,
                code_start,
                code_end,
                translated: false,
                image_mapping,
                entry_validated: false,
                stamp: 0,
            });
            return Ok(None);
        };
        {
            let mut cache = CODE_RANGE_CACHE.write();
            if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
                continue;
            }
            cache.insert(CodeRangeCacheEntry {
                mapping_start,
                mapping_end,
                code_start,
                code_end,
                translated: true,
                image_mapping,
                // Wine reports x64 ARM64EC code through side metadata even when
                // the host mapping is writable or non-executable. Its memory
                // callbacks are synchronous, so translated entries should rely
                // on normal SMC write protection/invalidation rather than a
                // per-entry byte checksum on every hot block entry.
                entry_validated: false,
                stamp: 0,
            });
        }
        return Ok(Some((code_start, code_end)));
    }
}

fn cached_static_x64_code_range(address: u64) -> Result<Option<(u64, u64)>, FrontendMemoryError> {
    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = CODE_RANGE_CACHE.read();
        let entry = cache.find(address);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            drop(cache);
            continue;
        }
        return Ok(entry
            .filter(|entry| entry.image_mapping && entry.translated)
            .map(|entry| (entry.code_start, entry.code_end)));
    }
}

fn copy_cached_code(address: u64, dst: &mut [u8]) -> bool {
    let Some(end) = address.checked_add(dst.len() as u64) else {
        return false;
    };
    let cache = CODE_RANGE_CACHE.read();
    let Some(entry) = cache.find(address) else {
        return false;
    };
    if !entry.translated || end > entry.code_end {
        return false;
    }
    unsafe {
        // SAFETY: cache entries describe committed readable x64 code ranges.
        // Memory lifecycle events acquire the same lock before changing them,
        // while the engine's compilation guard excludes an unannounced remap.
        core::ptr::copy_nonoverlapping(address as *const u8, dst.as_mut_ptr(), dst.len());
    }
    true
}

pub(crate) fn invalidate_code_range_cache(range: Option<(u64, u64)>) {
    {
        let mut cache = CODE_RANGE_CACHE.write();
        let mut permissions = PERMISSION_CACHE.write();
        CODE_RANGE_SEQUENCE.fetch_add(1, Ordering::Release);
        cache.invalidate(range);
        permissions.invalidate(range);
    }
    crate::image_identity::invalidate(range);
}

pub(crate) fn invalidate_permission_cache(range: Option<(u64, u64)>) {
    let mut permissions = PERMISSION_CACHE.write();
    CODE_RANGE_SEQUENCE.fetch_add(1, Ordering::Release);
    permissions.invalidate(range);
}

#[inline]
pub(crate) fn mapping_sequence() -> u64 {
    CODE_RANGE_SEQUENCE.load(Ordering::Acquire)
}

pub(crate) fn is_entry_validated_code_range(address: u64, size: usize) -> bool {
    let Some(end) = address.checked_add(size as u64) else {
        return false;
    };
    if address >= end {
        return false;
    }

    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = CODE_RANGE_CACHE.read();
        let covered = cache.contains_entry_validated_range(address, end);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) == sequence {
            return covered;
        }
    }
}

fn cached_memory_perms(address: u64) -> Result<MemoryPerms, FrontendMemoryError> {
    loop {
        let sequence = CODE_RANGE_SEQUENCE.load(Ordering::Acquire);
        let cache = PERMISSION_CACHE.read();
        let cached = cache.find(address);
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            drop(cache);
            continue;
        }
        if let Some(perms) = cached {
            return Ok(perms);
        }
        drop(cache);

        let info = query(address)?;
        let start = info.base_address as u64;
        let end = start.saturating_add(info.region_size as u64);
        let perms = protection(info.protection);
        let mut cache = PERMISSION_CACHE.write();
        if CODE_RANGE_SEQUENCE.load(Ordering::Acquire) != sequence {
            continue;
        }
        if let Some(perms) = cache.find(address) {
            return Ok(perms);
        }
        cache.insert(PermissionCacheEntry {
            start,
            end,
            perms,
            stamp: 0,
        });
        return Ok(perms);
    }
}

fn ranges_overlap(left_start: u64, left_end: u64, right_start: u64, right_end: u64) -> bool {
    left_start < right_end && right_start < left_end
}

pub(crate) fn read_process_memory(address: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
    if dst.is_empty() {
        return Ok(());
    }
    ntdll::read_memory(address, dst).map_err(|_| FrontendMemoryError::Fault)
}

fn query(address: u64) -> Result<MemoryBasicInformation, FrontendMemoryError> {
    let info = ntdll::query(address as usize).map_err(|_| FrontendMemoryError::Unmapped)?;
    if info.state != MEM_COMMIT || info.protection & (PAGE_GUARD | PAGE_NOACCESS) != 0 {
        return Err(FrontendMemoryError::Unmapped);
    }
    Ok(info)
}

pub(crate) fn protection(value: u32) -> MemoryPerms {
    let base = value & 0xff;
    let mut perms = MemoryPerms::empty();
    if matches!(
        base,
        PAGE_READONLY
            | PAGE_READWRITE
            | PAGE_WRITECOPY
            | PAGE_EXECUTE_READ
            | PAGE_EXECUTE_READWRITE
            | PAGE_EXECUTE_WRITECOPY
    ) {
        perms |= MemoryPerms::READ;
    }
    if matches!(
        base,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    ) {
        perms |= MemoryPerms::WRITE;
    }
    if is_executable(base) {
        perms |= MemoryPerms::EXEC;
    }
    perms
}

fn is_executable(value: u32) -> bool {
    matches!(
        value & 0xff,
        PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    )
}

fn allows_x64_translation(value: u32, wine_synchronous: bool) -> bool {
    is_executable(value) || wine_synchronous && protection(value).contains(MemoryPerms::READ)
}

#[cfg(test)]
mod tests {
    use super::{
        CodeRangeCache, CodeRangeCacheEntry, LeafStep, MemoryPerms, PAGE_EXECUTE_READ,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PermissionCache, PermissionCacheEntry,
        TEB_REGISTER, allows_x64_translation, leaf_step,
    };

    fn entry(start: u64, end: u64, perms: MemoryPerms) -> PermissionCacheEntry {
        PermissionCacheEntry {
            start,
            end,
            perms,
            stamp: 0,
        }
    }

    fn code_entry(
        start: u64,
        end: u64,
        translated: bool,
        entry_validated: bool,
    ) -> CodeRangeCacheEntry {
        CodeRangeCacheEntry {
            mapping_start: start,
            mapping_end: end,
            code_start: start,
            code_end: end,
            translated,
            image_mapping: false,
            entry_validated,
            stamp: 0,
        }
    }

    #[test]
    fn permission_cache_finds_region_interiors() {
        let mut cache = PermissionCache::new();
        cache.insert(entry(0x1000, 0x3000, MemoryPerms::READ));

        assert_eq!(cache.find(0x1000), Some(MemoryPerms::READ));
        assert_eq!(cache.find(0x2fff), Some(MemoryPerms::READ));
        assert_eq!(cache.find(0x3000), None);
    }

    #[test]
    fn code_cache_requires_complete_entry_validated_coverage() {
        let mut cache = CodeRangeCache::new();
        cache.insert(code_entry(0x1000, 0x2000, true, true));
        cache.insert(code_entry(0x2000, 0x3000, true, true));
        cache.insert(code_entry(0x4000, 0x5000, true, false));

        assert!(cache.contains_entry_validated_range(0x1800, 0x2800));
        assert!(!cache.contains_entry_validated_range(0x1800, 0x3800));
        assert!(!cache.contains_entry_validated_range(0x4000, 0x4800));
        assert!(!cache.contains_entry_validated_range(0x2000, 0x2000));
    }

    #[test]
    fn code_cache_keeps_nontranslated_pages() {
        let mut cache = CodeRangeCache::new();
        cache.insert(code_entry(0x1000, 0x2000, false, false));

        let entry = cache.find(0x1800).unwrap_or_else(|| unreachable!());
        assert!(!entry.translated);
    }

    #[test]
    fn permission_cache_replaces_overlapping_regions() {
        let mut cache = PermissionCache::new();
        cache.insert(entry(0x1000, 0x3000, MemoryPerms::READ));
        cache.insert(entry(0x2000, 0x4000, MemoryPerms::WRITE));

        assert_eq!(cache.len, 1);
        assert_eq!(cache.find(0x1800), None);
        assert_eq!(cache.find(0x2800), Some(MemoryPerms::WRITE));
    }

    #[test]
    fn permission_cache_invalidates_only_intersections() {
        let mut cache = PermissionCache::new();
        cache.insert(entry(0x1000, 0x2000, MemoryPerms::READ));
        cache.insert(entry(0x3000, 0x4000, MemoryPerms::WRITE));

        cache.invalidate(Some((0x1800, 0x2800)));
        assert_eq!(cache.find(0x1000), None);
        assert_eq!(cache.find(0x3000), Some(MemoryPerms::WRITE));

        cache.invalidate(None);
        assert_eq!(cache.len, 0);
    }

    /// Runs a straight path of words from the entry state of a leaf.
    fn leaf_path(words: &[u32]) -> alloc::vec::Vec<LeafStep> {
        let mut teb = TEB_REGISTER;
        words
            .iter()
            .map(|&word| leaf_step(word, &mut teb))
            .collect()
    }

    #[test]
    fn native_leaf_accepts_integer_computation_and_flag_setting() {
        assert_eq!(leaf_path(&[0x8b09_0149]), [LeafStep::Next]);
        assert_eq!(leaf_path(&[0xca00_0089]), [LeafStep::Next]);
        assert_eq!(leaf_path(&[0xab09_0149]), [LeafStep::Next]);
    }

    #[test]
    fn native_leaf_accepts_ucrtbase_finite() {
        // fmov x8, d0; ubfx x8, x8, #52, #11; cmp x8, #0x7ff; cset w0, lo; ret
        assert_eq!(
            leaf_path(&[
                0x9e66_0008,
                0xd374_f908,
                0xf11f_fd1f,
                0x1a9f_27e0,
                0xd65f_03c0
            ]),
            [
                LeafStep::Next,
                LeafStep::Next,
                LeafStep::Next,
                LeafStep::Next,
                LeafStep::Return
            ]
        );
    }

    #[test]
    fn native_leaf_accepts_teb_accessors() {
        // ldr w0, [x18, #0x48]; ret
        assert_eq!(
            leaf_path(&[0xb940_4a40, 0xd65f_03c0]),
            [LeafStep::Next, LeafStep::Return]
        );
        // str wzr, [x18, #0x68]; add x8, x18, w0, uxtw #3; ldr x0, [x8, #0x1480]; ret
        assert_eq!(
            leaf_path(&[0xb900_6a5f, 0x8b20_4e48, 0xf94a_4100, 0xd65f_03c0]),
            [
                LeafStep::Next,
                LeafStep::Next,
                LeafStep::Next,
                LeafStep::Return
            ]
        );
        // ldr x9, [x18, #0x1780]; ldr x0, [x9, w8, uxtw #3]
        assert_eq!(
            leaf_path(&[0xf94b_c249, 0xf868_5920]),
            [LeafStep::Next, LeafStep::Next]
        );
    }

    #[test]
    fn native_leaf_rejects_what_it_cannot_run() {
        for word in [
            0xf940_0000_u32, // ldr x0, [x0]: an argument pointer may fault
            0xf800_0c1f,     // str xzr, [x0, #0]!: a writeback form
            0xf900_0100,     // str x0, [x8]: stores only reach the TEB
            0xf81f_0ffe,     // str x30, [sp, #-16]!
            0xd100_43ff,     // sub sp, sp, #0x10
            0xd63f_0100,     // blr x8
            0x9400_0000,     // bl
            0xd61f_0100,     // br x8
            0x1e22_0000,     // scvtf s0, w0: depends on FPCR
            0x1e62_0000,     // scvtf d0, w0
            0xd51b_4400,     // msr fpcr, x0
            0xd400_0001,     // svc
            0xaa11_03f1,     // mov x17, x17: the call/return stack pointer
            0xaa00_03f3,     // mov x19, x0: a preserved guest register
        ] {
            let mut teb = TEB_REGISTER;
            assert_eq!(leaf_step(word, &mut teb), LeafStep::Reject, "{word:08x}");
        }
    }

    #[test]
    fn native_leaf_stops_trusting_an_overwritten_teb_base() {
        // add x8, x18, #0x10; mov x8, x0; ldr x0, [x8]
        assert_eq!(
            leaf_path(&[0x9100_4248, 0xaa00_03e8, 0xf940_0100]),
            [LeafStep::Next, LeafStep::Next, LeafStep::Reject]
        );
    }

    #[test]
    fn native_leaf_follows_branches() {
        let mut teb = TEB_REGISTER;
        // b.hi +0x10; cbz x9, +0xc; tbz w0, #3, +0x8; b -0x8
        assert_eq!(leaf_step(0x5400_0088, &mut teb), LeafStep::Fork(0x10));
        assert_eq!(leaf_step(0xb400_0069, &mut teb), LeafStep::Fork(0xc));
        assert_eq!(leaf_step(0x3618_0040, &mut teb), LeafStep::Fork(0x8));
        assert_eq!(leaf_step(0x17ff_fffe, &mut teb), LeafStep::Branch(-8));
    }

    #[test]
    fn wine_x64_translation_accepts_readable_non_native_code_mappings() {
        assert!(allows_x64_translation(PAGE_EXECUTE_READ, false));
        assert!(!allows_x64_translation(PAGE_READWRITE, false));
        assert!(allows_x64_translation(PAGE_READONLY, true));
        assert!(allows_x64_translation(PAGE_READWRITE, true));
        assert!(!allows_x64_translation(PAGE_NOACCESS, true));
    }
}
