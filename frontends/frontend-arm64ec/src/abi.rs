use core::arch::asm;
use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use runtime::context::GuestContextLayout;
use runtime::ret_cache::{
    RET_CACHE_BUCKET_SHIFT, RET_CACHE_GUEST_SHIFT, RET_CACHE_WAYS, RetCacheBucket, RetCacheEntry,
};

use crate::ntdll;

pub const STATUS_SUCCESS: i32 = 0;
pub const STATUS_UNSUCCESSFUL: i32 = 0xc000_0001_u32 as i32;
const TEB_PEB_OFFSET: usize = 0x60;
const TEB_CPU_AREA_OFFSET: usize = 0x1788;
const PEB_EC_BITMAP_OFFSET: usize = 0x368;
pub const EMULATOR_DATA_GUEST_CONTEXT: usize = 0;
pub const EMULATOR_DATA_THREAD_STATE: usize = 1;
pub const EMULATOR_DATA_ENTER: usize = 2;
pub const EMULATOR_DATA_RESUME: usize = 3;

const _: () = {
    assert!(GuestContextLayout::GPR_BASE == 0x180);
    assert!(GuestContextLayout::RIP == 0x200);
    assert!(GuestContextLayout::ARITHMETIC_FLAGS == 0x208);
    assert!(GuestContextLayout::RFLAGS_SYSTEM == 0x220);
    assert!(GuestContextLayout::XMM_BASE == 0x2f0);
    assert!(GuestContextLayout::RET_CACHE_PTR == 0x00);
    assert!(GuestContextLayout::RET_CACHE_MASK == 0x08);
    assert!(GuestContextLayout::EXIT == 0x10);
    assert!(GuestContextLayout::EXIT_ARG1 == 0x28);
    assert!(GuestContextLayout::FAULT == 0x30);
    assert!(GuestContextLayout::CALLRET_STACK_PTR == 0xf0);
    assert!(GuestContextLayout::JIT_DISPATCH_ENTRY == 0x138);
    assert!(GuestContextLayout::JIT_DYNAMIC_TRANSFER == 0x140);
    assert!(GuestContextLayout::JIT_NATIVE_EXIT_ENTRY == 0x148);
    assert!(GuestContextLayout::MXCSR == 0x24c);
    assert!(GuestContextLayout::RET_CACHE_MASK == 0x08);
    assert!(GuestContextLayout::NATIVE_RETURN_COOKIE == 0x570);
    // entry.S indexes the return target cache with RET_CACHE_INDEX_SHIFT and
    // probes RET_CACHE_WAYS entries of RET_CACHE_ENTRY_SIZE bytes.
    assert!(RET_CACHE_BUCKET_SHIFT - RET_CACHE_GUEST_SHIFT == 1);
    assert!(RET_CACHE_WAYS == 2);
    assert!(size_of::<RetCacheEntry>() == 16);
    assert!(size_of::<RetCacheBucket>() == 2 * 16);
};

pub const CONTEXT_FLAGS: usize = 0x30;
pub const CONTEXT_MXCSR: usize = 0x34;
pub const CONTEXT_CS: usize = 0x38;
pub const CONTEXT_DS: usize = 0x3a;
pub const CONTEXT_ES: usize = 0x3c;
pub const CONTEXT_FS: usize = 0x3e;
pub const CONTEXT_GS: usize = 0x40;
pub const CONTEXT_SS: usize = 0x42;
pub const CONTEXT_EFLAGS: usize = 0x44;
pub const CONTEXT_GPRS: [usize; 16] = [
    0x78, 0x80, 0x88, 0x90, 0x98, 0xa0, 0xa8, 0xb0, 0xb8, 0xc0, 0xc8, 0xd0, 0xd8, 0xe0, 0xe8, 0xf0,
];
pub const CONTEXT_RIP: usize = 0xf8;
pub const CONTEXT_CONTROL_WORD: usize = 0x100;
pub const CONTEXT_STATUS_WORD: usize = 0x102;
pub const CONTEXT_TAG_WORD: usize = 0x104;
pub const CONTEXT_MXCSR_COPY: usize = 0x118;
pub const CONTEXT_FLOAT_REGISTERS: usize = 0x120;
pub const CONTEXT_XMM: usize = 0x1a0;
pub const CONTEXT_AMD64_CONTROL: u32 = 0x0010_0001;
pub const CONTEXT_AMD64_INTEGER: u32 = 0x0010_0002;
pub const CONTEXT_AMD64_SEGMENTS: u32 = 0x0010_0004;
pub const CONTEXT_AMD64_FLOATING_POINT: u32 = 0x0010_0008;
pub const CONTEXT_AMD64_FULL: u32 = 0x0010_000f;
pub const CONTEXT_AMD64_XSTATE: u32 = 0x0010_0040;

#[repr(C)]
pub struct CpuArea {
    pub in_simulation: u8,
    pub in_syscall_callback: u8,
    _pad0: [u8; 6],
    pub emulator_stack_base: u64,
    pub emulator_stack_limit: u64,
    pub context_amd64: *mut Arm64EcContext,
    pub suspend_doorbell: *mut u32,
    pub loading_module: u64,
    pub emulator_data: [*mut c_void; 4],
    pub emulator_data_inline: u64,
}

#[repr(C, align(16))]
pub struct Arm64EcContext {
    bytes: [u8; 0x4d0],
}

impl Arm64EcContext {
    #[must_use]
    pub const fn zeroed() -> Self {
        Self { bytes: [0; 0x4d0] }
    }
    #[inline]
    pub unsafe fn read_u16(&self, offset: usize) -> u16 {
        unsafe {
            self.bytes
                .as_ptr()
                .add(offset)
                .cast::<u16>()
                .read_unaligned()
        }
    }

    #[inline]
    pub unsafe fn read_u32(&self, offset: usize) -> u32 {
        unsafe {
            self.bytes
                .as_ptr()
                .add(offset)
                .cast::<u32>()
                .read_unaligned()
        }
    }

    #[inline]
    pub unsafe fn read_u64(&self, offset: usize) -> u64 {
        unsafe {
            self.bytes
                .as_ptr()
                .add(offset)
                .cast::<u64>()
                .read_unaligned()
        }
    }

    #[inline]
    pub unsafe fn write_u16(&mut self, offset: usize, value: u16) {
        unsafe {
            self.bytes
                .as_mut_ptr()
                .add(offset)
                .cast::<u16>()
                .write_unaligned(value);
        }
    }

    #[inline]
    pub unsafe fn write_u32(&mut self, offset: usize, value: u32) {
        unsafe {
            self.bytes
                .as_mut_ptr()
                .add(offset)
                .cast::<u32>()
                .write_unaligned(value);
        }
    }

    #[inline]
    pub unsafe fn write_u64(&mut self, offset: usize, value: u64) {
        unsafe {
            self.bytes
                .as_mut_ptr()
                .add(offset)
                .cast::<u64>()
                .write_unaligned(value);
        }
    }

    #[inline]
    pub unsafe fn read_xmm(&self, index: usize) -> [u8; 16] {
        let mut value = [0_u8; 16];
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.bytes.as_ptr().add(CONTEXT_XMM + index * 16),
                value.as_mut_ptr(),
                value.len(),
            );
        }
        value
    }
}

/// Backing storage for `CpuArea.context_amd64` large enough for Wine's
/// `union ARM64EC_NT_XCONTEXT` (`0xcd0` bytes, 64-byte aligned for XSTATE).
/// Owning this storage per thread ensures `context_amd64` never aliases
/// `CpuArea.emulator_data_inline`.
#[repr(C, align(64))]
pub struct Arm64EcExtendedContext {
    pub context: Arm64EcContext,
    _extended: [u8; 0x830],
}

impl Arm64EcExtendedContext {
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            context: Arm64EcContext::zeroed(),
            _extended: [0; 0x830],
        }
    }
}

#[repr(C, align(16))]
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct EntryFrame {
    pub gpr: [u64; 16],
    pub pstate: u64,
    _reserved: u64,
    pub xmm: [[u8; 16]; 16],
}

#[repr(C)]
pub struct DispatchTarget {
    pub address: u64,
    pub kind: u64,
}

const _: () = {
    assert!(size_of::<DispatchTarget>() == 0x10);
};

impl DispatchTarget {
    pub const ARM64EC: u64 = 0;
    pub const NATIVE: u64 = 1;
    pub const TRANSLATED: u64 = 2;

    #[inline]
    pub const fn arm64ec(address: u64) -> Self {
        Self {
            address,
            kind: Self::ARM64EC,
        }
    }

    #[inline]
    pub const fn native(address: u64) -> Self {
        Self {
            address,
            kind: Self::NATIVE,
        }
    }

    #[inline]
    pub const fn translated(address: u64) -> Self {
        Self {
            address,
            kind: Self::TRANSLATED,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum CodeTarget {
    X64(u64),
    Arm64Ec(u64),
}

#[must_use]
pub fn classify_code_target(address: u64) -> CodeTarget {
    let Some(bitmap) = ec_bitmap() else {
        return CodeTarget::X64(address);
    };
    match bitmap_word(bitmap, address >> 18) {
        Some(word) if word & page_bit(address) != 0 => CodeTarget::Arm64Ec(address),
        Some(_) | None => CodeTarget::X64(address),
    }
}

#[must_use]
pub fn resolve_entry_target(address: u64) -> u64 {
    let Some(bitmap) = ec_bitmap() else {
        return address;
    };
    x64_alias(address, bitmap).unwrap_or(address)
}

#[must_use]
pub fn x64_code_range(address: u64, start: u64, end: u64) -> Option<(u64, u64)> {
    if address < start || address >= end {
        return None;
    }
    let bitmap = ec_bitmap()?;
    let page = address >> 12;
    let first_page = start >> 12;
    let last_page = end.checked_sub(1)? >> 12;
    if bitmap_word(bitmap, page >> 6).unwrap_or(0) & (1_u64 << (page & 63)) != 0 {
        return None;
    }

    let previous_ec = previous_set_bit(bitmap, first_page, page);
    let next_ec = next_set_bit(bitmap, page, last_page);
    let code_start = previous_ec
        .and_then(|page| page.checked_add(1))
        .and_then(|page| page.checked_shl(12))
        .unwrap_or(start)
        .max(start);
    let code_end = next_ec
        .and_then(|page| page.checked_shl(12))
        .unwrap_or(end)
        .min(end);
    (code_start < code_end).then_some((code_start, code_end))
}

fn previous_set_bit(bitmap: *const u64, first_page: u64, page: u64) -> Option<u64> {
    let first_word = first_page >> 6;
    let mut word_index = page >> 6;
    let bit = page & 63;
    let mut word = bitmap_word(bitmap, word_index).unwrap_or(0) & lower_bits(bit);
    loop {
        if word_index == first_word {
            word &= !lower_bits(first_page & 63);
        }
        if word != 0 {
            return Some((word_index << 6) | u64::from(63 - word.leading_zeros()));
        }
        if word_index == first_word {
            return None;
        }
        word_index -= 1;
        word = bitmap_word(bitmap, word_index).unwrap_or(0);
    }
}

fn next_set_bit(bitmap: *const u64, page: u64, last_page: u64) -> Option<u64> {
    let last_word = last_page >> 6;
    let mut word_index = page >> 6;
    let mut word = bitmap_word(bitmap, word_index).unwrap_or(0) & !lower_bits(page & 63);
    loop {
        if word_index == last_word {
            word &= lower_bits((last_page & 63) + 1);
        }
        if word != 0 {
            return Some((word_index << 6) | u64::from(word.trailing_zeros()));
        }
        if word_index == last_word {
            return None;
        }
        word_index += 1;
        word = bitmap_word(bitmap, word_index).unwrap_or(0);
    }
}

fn ec_bitmap() -> Option<*const u64> {
    let peb = current_peb().cast::<u8>();
    if peb.is_null() {
        return None;
    }
    let bitmap = unsafe { peb.add(PEB_EC_BITMAP_OFFSET).cast::<*const u64>().read() };
    (!bitmap.is_null()).then_some(bitmap)
}

/// Cache-line-aligned 32-bit atomic wrapper keeping the underlying `u32` at
/// offset 0 so assembly (`adrp` + `:lo12:`) loads it directly without false
/// sharing against adjacent mutable `.bss` statics.
#[repr(C, align(64))]
pub struct CacheAlignedAtomicU32 {
    value: AtomicU32,
}

impl CacheAlignedAtomicU32 {
    #[must_use]
    pub const fn new(value: u32) -> Self {
        Self {
            value: AtomicU32::new(value),
        }
    }

    #[inline(always)]
    pub fn load(&self, ordering: Ordering) -> u32 {
        self.value.load(ordering)
    }

    #[inline(always)]
    pub fn store(&self, value: u32, ordering: Ordering) {
        self.value.store(value, ordering);
    }
}

/// Non-zero under Wine on Darwin once pthread TSD slot 6 (`tpidrro_el0`) is
/// verified to hold this thread's TEB. Always 0 on native Windows ARM64 and
/// Linux Wine, where `x18` holds the TEB directly and `tpidrro_el0` does not
/// point to a Darwin TSD array.
#[unsafe(no_mangle)]
pub static UseDarwinTebSlot6: CacheAlignedAtomicU32 = CacheAlignedAtomicU32::new(0);

const DARWIN_TEB_SELF_OFFSET: u64 = 0x30;
const DARWIN_TEB_ALIGN: u64 = 0x1000;

fn validate_darwin_teb_candidate(
    expected_teb: u64,
    candidate: u64,
    read_self_ptr: impl FnOnce(u64) -> Option<u64>,
) -> bool {
    if candidate == 0 {
        return false;
    }
    if expected_teb != 0 {
        return candidate == expected_teb;
    }
    if !candidate.is_multiple_of(DARWIN_TEB_ALIGN) {
        return false;
    }
    let Some(self_addr) = candidate.checked_add(DARWIN_TEB_SELF_OFFSET) else {
        return false;
    };
    read_self_ptr(self_addr) == Some(candidate)
}

/// Called only after Wine's Darwin unix library (`cross86-arm64ec.so`) has been
/// loaded, never on native Windows ARM64. Probes `tpidrro_el0` TSD slot 6 via
/// `NtReadVirtualMemory` and verifies it matches the TEB (either `expected_teb`
/// captured from `x18` before the syscall, or page-aligned `NT_TIB.Self` if
/// XNU already cleared `x18`) before switching `current_teb()` and `entry.S`
/// off `x18`.
pub fn enable_darwin_teb_if_valid(expected_teb: *mut c_void) -> bool {
    const DARWIN_TSD_TEB_SLOT_OFFSET: u64 = 6 * size_of::<usize>() as u64;

    let tsd_raw: usize;
    unsafe {
        asm!(
            "mrs {tsd}, tpidrro_el0",
            tsd = out(reg) tsd_raw,
            options(nomem, nostack, preserves_flags)
        );
    }
    let tsd = (tsd_raw & !7_usize) as u64;
    if tsd == 0 {
        return false;
    }
    let Some(slot_addr) = tsd.checked_add(DARWIN_TSD_TEB_SLOT_OFFSET) else {
        return false;
    };
    let mut slot_bytes = [0_u8; size_of::<u64>()];
    if ntdll::read_memory(slot_addr, &mut slot_bytes).is_err() {
        return false;
    }
    let candidate = u64::from_le_bytes(slot_bytes);
    let valid = validate_darwin_teb_candidate(expected_teb as u64, candidate, |self_addr| {
        let mut self_bytes = [0_u8; size_of::<u64>()];
        ntdll::read_memory(self_addr, &mut self_bytes)
            .ok()
            .map(|()| u64::from_le_bytes(self_bytes))
    });
    if valid {
        UseDarwinTebSlot6.store(1, Ordering::Release);
    }
    valid
}

#[inline(always)]
pub fn current_teb() -> *mut c_void {
    let teb: *mut c_void;
    if UseDarwinTebSlot6.load(Ordering::Relaxed) != 0 {
        unsafe {
            // Wine on Darwin stores the TEB in pthread TSD slot 6
            // (`tpidrro_el0`) because XNU clears `x18` on kernel transitions.
            asm!(
                "mrs {teb}, tpidrro_el0",
                "and {teb}, {teb}, #-8",
                "ldr {teb}, [{teb}, #0x30]",
                teb = out(reg) teb,
                options(readonly, nostack, preserves_flags)
            );
        }
    } else {
        unsafe {
            asm!(
                "mov {teb}, x18",
                teb = out(reg) teb,
                options(nomem, nostack, preserves_flags)
            );
        }
    }
    teb
}

#[inline(always)]
pub fn current_peb() -> *mut c_void {
    let teb = current_teb();
    if teb.is_null() {
        return core::ptr::null_mut();
    }
    unsafe {
        teb.cast::<u8>()
            .add(TEB_PEB_OFFSET)
            .cast::<*mut c_void>()
            .read()
    }
}

#[inline(always)]
pub fn current_cpu_area() -> *mut CpuArea {
    let teb = current_teb();
    if teb.is_null() {
        return core::ptr::null_mut();
    }
    unsafe {
        teb.cast::<u8>()
            .add(TEB_CPU_AREA_OFFSET)
            .cast::<*mut CpuArea>()
            .read()
    }
}

fn bitmap_word(bitmap: *const u64, index: u64) -> Option<u64> {
    let word = unsafe { cross86_ec_bitmap_word(bitmap, index) };
    (word.present != 0).then_some(word.bits)
}

fn x64_alias(address: u64, bitmap: *const u64) -> Option<u64> {
    const ARM64X_ALIAS_OFFSET: u64 = 1 << 30;
    const MEM_IMAGE: u32 = 0x0100_0000;

    if ntdll::query(address as usize).is_ok_and(|info| {
        info.state == ntdll::MEM_COMMIT && is_executable_protection(info.protection)
    }) {
        return None;
    }
    let source = address.checked_sub(ARM64X_ALIAS_OFFSET)?;
    let is_x64_image = ntdll::query(source as usize).is_ok_and(|info| {
        info.state == ntdll::MEM_COMMIT
            && info.kind == MEM_IMAGE
            && is_executable_protection(info.protection)
    });
    let word = bitmap_word(bitmap, source >> 18)?;
    (is_x64_image && word & page_bit(source) == 0).then_some(source)
}

const fn is_executable_protection(protection: u32) -> bool {
    matches!(protection & 0xff, 0x10 | 0x20 | 0x40 | 0x80)
}

const fn page_bit(address: u64) -> u64 {
    1_u64 << ((address >> 12) & 63)
}

const fn lower_bits(count: u64) -> u64 {
    if count == 64 {
        u64::MAX
    } else {
        (1_u64 << count) - 1
    }
}

unsafe extern "C" {
    fn cross86_ec_bitmap_word(bitmap: *const u64, index: u64) -> BitmapWord;
}

#[repr(C)]
struct BitmapWord {
    bits: u64,
    present: u64,
}

const _: () = {
    assert!(size_of::<CpuArea>() == 0x58);
    assert!(offset_of!(CpuArea, emulator_stack_base) == 0x08);
    assert!(offset_of!(CpuArea, context_amd64) == 0x18);
    assert!(offset_of!(CpuArea, emulator_data) == 0x30);
    assert!(offset_of!(CpuArea, emulator_data_inline) == 0x50);
    assert!(size_of::<EntryFrame>() == 0x190);
    assert!(offset_of!(EntryFrame, pstate) == 0x80);
    assert!(offset_of!(EntryFrame, xmm) == 0x90);
    assert!(size_of::<Arm64EcExtendedContext>() >= 0xcd0);
    assert!(offset_of!(Arm64EcExtendedContext, context) == 0);
    assert!(align_of::<CacheAlignedAtomicU32>() == 64);
    assert!(size_of::<CacheAlignedAtomicU32>() == 64);
    assert!(offset_of!(CacheAlignedAtomicU32, value) == 0);
};

unsafe extern "C" {
    pub fn cross86_arm64ec_cached_native_resume();
    pub fn cross86_arm64ec_dynamic_transfer();
    pub fn cross86_arm64ec_enter();
    pub fn cross86_arm64ec_native_exit();
    pub fn cross86_arm64ec_resume();
}

#[unsafe(no_mangle)]
pub static X64ReturnInstr: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
mod tests {
    use core::mem::{align_of, offset_of, size_of};
    use core::sync::atomic::Ordering;

    use super::{
        CacheAlignedAtomicU32, DARWIN_TEB_SELF_OFFSET, is_executable_protection,
        validate_darwin_teb_candidate,
    };

    #[test]
    fn executable_protection_ignores_modifiers() {
        for protection in [0x10, 0x20, 0x40, 0x80] {
            assert!(is_executable_protection(protection));
            assert!(is_executable_protection(protection | 0x100));
        }
        for protection in [0, 0x01, 0x02, 0x04, 0x08] {
            assert!(!is_executable_protection(protection));
        }
    }

    #[test]
    fn darwin_teb_flag_is_cache_line_aligned_at_offset_zero() {
        assert_eq!(align_of::<CacheAlignedAtomicU32>(), 64);
        assert_eq!(size_of::<CacheAlignedAtomicU32>(), 64);
        assert_eq!(offset_of!(CacheAlignedAtomicU32, value), 0);
        let flag = CacheAlignedAtomicU32::new(0);
        assert_eq!(flag.load(Ordering::Relaxed), 0);
        flag.store(1, Ordering::Release);
        assert_eq!(flag.load(Ordering::Acquire), 1);
    }

    #[test]
    fn darwin_teb_candidate_validation_checks_alignment_and_self_pointer() {
        const TEB: u64 = 0x7ff8_1000;
        assert!(validate_darwin_teb_candidate(TEB, TEB, |_| {
            panic!("should not probe memory when expected_teb is known")
        }));
        assert!(!validate_darwin_teb_candidate(TEB, TEB + 0x1000, |_| {
            panic!("should not probe memory when expected_teb mismatches")
        }));
        assert!(!validate_darwin_teb_candidate(0, 0, |_| Some(0)));
        assert!(!validate_darwin_teb_candidate(0, TEB + 0x10, |_| {
            panic!("misaligned candidate must be rejected before probing")
        }));
        assert!(!validate_darwin_teb_candidate(0, u64::MAX - 0x10, |_| {
            panic!("overflowing/misaligned candidate must be rejected")
        }));
        assert!(validate_darwin_teb_candidate(0, TEB, |addr| {
            assert_eq!(addr, TEB + DARWIN_TEB_SELF_OFFSET);
            Some(TEB)
        }));
        assert!(!validate_darwin_teb_candidate(0, TEB, |_| Some(TEB + 8)));
        assert!(!validate_darwin_teb_candidate(0, TEB, |_| None));
    }
}
