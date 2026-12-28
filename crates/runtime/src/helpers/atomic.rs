#[cfg(any(test, not(any(target_arch = "aarch64", target_arch = "arm64ec"))))]
use core::ptr;
use core::sync::atomic::{AtomicU64, Ordering, fence};

use crate::context::GuestContext;
use crate::sync::SpinMutex;

static SPLIT_LOCK: SpinMutex<()> = SpinMutex::new(());

/// # Safety
/// Only call in a new process with a private address space, before starting threads.
pub unsafe fn reset_atomic_locks_after_fork() {
    unsafe { SPLIT_LOCK.force_unlock_after_fork() };
}

const SIZE_MASK: u64 = 0x3;
const OP_SHIFT: u64 = 8;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum AtomicSize {
    Byte,
    Word,
    Dword,
    Qword,
}

impl AtomicSize {
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded & SIZE_MASK {
            0 => Some(Self::Byte),
            1 => Some(Self::Word),
            2 => Some(Self::Dword),
            3 => Some(Self::Qword),
            _ => None,
        }
    }

    const fn bytes(self) -> usize {
        match self {
            Self::Byte => 1,
            Self::Word => 2,
            Self::Dword => 4,
            Self::Qword => 8,
        }
    }

    pub const fn mask(self) -> u64 {
        match self {
            Self::Byte => u8::MAX as u64,
            Self::Word => u16::MAX as u64,
            Self::Dword => u32::MAX as u64,
            Self::Qword => u64::MAX,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum AtomicUpdate {
    Add(u64),
    Sub(u64),
    And(u64),
    Or(u64),
    Xor(u64),
    Neg,
    Swap(u64),
    CompareExchange { expected: u64, replacement: u64 },
}

impl AtomicUpdate {
    fn desired(self, old: u64, mask: u64) -> Option<u64> {
        let updated = match self {
            Self::Add(source) => old.wrapping_add(source),
            Self::Sub(source) => old.wrapping_sub(source),
            Self::And(source) => old & source,
            Self::Or(source) => old | source,
            Self::Xor(source) => old ^ source,
            Self::Neg => old.wrapping_neg(),
            Self::Swap(source) => source,
            Self::CompareExchange {
                expected,
                replacement,
            } => {
                if old != expected & mask {
                    return None;
                }
                replacement
            }
        };
        Some(updated & mask)
    }
}

/// Software fallback for unaligned x86 LOCK operations.
///
/// The JIT probes the touched pages before calling this helper, so this code can
/// avoid host alignment faults without weakening guest page-fault recovery.
///
/// # Safety
///
/// `ctx` must point to a valid guest context. `runtime.exit.arg0` contains the
/// guest address. For RMW/swap operations `arg1` contains the source value. For
/// compare-exchange `arg1` is expected and `backend.atomic_helper_arg2` is replacement.
/// The old value is returned in `runtime.exit.arg0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_atomic_op(ctx: *mut GuestContext, operation: u64) {
    let Some(size) = AtomicSize::decode(operation) else {
        return;
    };
    let context = unsafe { &mut *ctx };
    let address = context.runtime.exit.arg0;
    let source = context.runtime.exit.arg1;
    let update = match (operation >> OP_SHIFT) & 0xf {
        0 => AtomicUpdate::Add(source),
        1 => AtomicUpdate::Sub(source),
        2 => AtomicUpdate::And(source),
        3 => AtomicUpdate::Or(source),
        4 => AtomicUpdate::Xor(source),
        5 => AtomicUpdate::Neg,
        6 => AtomicUpdate::Swap(source),
        7 => AtomicUpdate::CompareExchange {
            expected: source,
            replacement: context.backend.atomic_helper_arg2,
        },
        _ => return,
    };
    if let Some(old) = unsafe { emulate_atomic(address, size, update) } {
        context.runtime.exit.arg0 = old;
    }
}

/// Execute a memory operation from the helper or the host alignment handler.
///
/// # Safety
/// The operand must be in writable guest memory.
pub unsafe fn emulate_atomic(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    unsafe { emulate_atomic_with(address, size, update, |commit| commit()) }
}

/// Run the platform's exclusion protocol only for an operand spanning two
/// 16-byte granules. Split writers serialize before asking peers to stop.
///
/// # Safety
/// The operand must be writable, and `exclusive` must call `commit` once
/// while peers cannot access the operand, or return None without calling it.
pub unsafe fn emulate_atomic_with(
    address: u64,
    size: AtomicSize,
    update: AtomicUpdate,
    exclusive: impl FnOnce(&mut dyn FnMut() -> Option<u64>) -> Option<u64>,
) -> Option<u64> {
    let end = address.checked_add(size.bytes() as u64 - 1)?;
    if address & !15 == end & !15 {
        return emulate_covering(address, size, update);
    }
    let _lock = SPLIT_LOCK.lock();
    exclusive(&mut || {
        fence(Ordering::SeqCst);
        let old = emulate_split(address, size, update);
        fence(Ordering::SeqCst);
        old
    })
}

#[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
fn emulate_covering(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    let base = usize::try_from(address & !15).ok()?;
    let shift = u32::try_from((address & 15) * 8).ok()?;
    let value_mask = u128::from(size.mask());
    let field_mask = value_mask << shift;
    let mut container = compare_exchange_128(base, 0, 0);
    loop {
        let old = ((container & field_mask) >> shift) as u64;
        let Some(updated) = update.desired(old, size.mask()) else {
            return Some(old);
        };
        let desired = (container & !field_mask) | (u128::from(updated) << shift);
        let actual = compare_exchange_128(base, container, desired);
        if actual == container {
            return Some(old);
        }
        container = actual;
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
fn compare_exchange_128(address: usize, expected: u128, desired: u128) -> u128 {
    let mut expected_low = expected as u64;
    let mut expected_high = (expected >> 64) as u64;
    let desired_low = desired as u64;
    let desired_high = (desired >> 64) as u64;
    unsafe {
        // SAFETY: cross86 requires ARMv8.1-A LSE and the workspace enables
        // `+lse` for every supported AArch64 build.
        core::arch::asm!(
            ".arch armv8.1-a+lse",
            "caspal x0, x1, x2, x3, [x4]",
            inout("x0") expected_low,
            inout("x1") expected_high,
            in("x2") desired_low,
            in("x3") desired_high,
            in("x4") address,
            options(nostack),
        );
    }
    u128::from(expected_low) | (u128::from(expected_high) << 64)
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
fn emulate_covering(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    let _lock = SPLIT_LOCK.lock();
    fence(Ordering::SeqCst);
    let old = unsafe { read_unaligned(address, size) };
    if let Some(updated) = update.desired(old, size.mask()) {
        unsafe { write_unaligned(address, size, updated) };
    }
    fence(Ordering::SeqCst);
    Some(old)
}

fn emulate_split(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    // The guard serializes translated operations across both words. Native
    // code can still update either word, so merge each result with CAS.
    let base = usize::try_from(address & !7).ok()?;
    let low = unsafe { AtomicU64::from_ptr(base as *mut u64) };
    let high = unsafe { AtomicU64::from_ptr(base.checked_add(8)? as *mut u64) };
    let shift = (address & 7) * 8;
    let bits = 64 - shift;
    let mask = size.mask();
    let low_mask = mask << shift;
    let high_mask = mask >> bits;
    let mut lo = low.load(Ordering::Acquire);
    let mut hi = high.load(Ordering::Acquire);
    loop {
        let old = (lo >> shift) | ((hi & high_mask) << bits);
        let Some(new) = update.desired(old, mask) else {
            return Some(old);
        };
        let next = (lo & !low_mask) | (new << shift);
        match low.compare_exchange(lo, next, Ordering::SeqCst, Ordering::Acquire) {
            Ok(_) => break,
            Err(actual) => {
                lo = actual;
                hi = high.load(Ordering::Acquire);
            }
        }
    }

    // A retry on the upper word must retain the original low bits (including
    // carry/borrow) and recompute the result from the new upper word.
    loop {
        let old = (lo >> shift) | ((hi & high_mask) << bits);
        let Some(new) = update.desired(old, mask) else {
            // Only an uncoordinated native writer can invalidate a match here.
            if let AtomicUpdate::CompareExchange { replacement, .. } = update {
                let mut current = low.load(Ordering::Acquire);
                while current & low_mask == replacement << shift {
                    let restored = (current & !low_mask) | (lo & low_mask);
                    match low.compare_exchange_weak(
                        current,
                        restored,
                        Ordering::SeqCst,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(actual) => current = actual,
                    }
                }
            }
            return Some(old);
        };
        let next = (hi & !high_mask) | (new >> bits);
        match high.compare_exchange(hi, next, Ordering::SeqCst, Ordering::Acquire) {
            Ok(_) => return Some(old),
            Err(actual) => hi = actual,
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
unsafe fn read_unaligned(address: u64, size: AtomicSize) -> u64 {
    let address = address as usize;
    match size {
        AtomicSize::Byte => unsafe { ptr::read(address as *const u8).into() },
        AtomicSize::Word => unsafe { ptr::read_unaligned(address as *const u16).into() },
        AtomicSize::Dword => unsafe { ptr::read_unaligned(address as *const u32).into() },
        AtomicSize::Qword => unsafe { ptr::read_unaligned(address as *const u64) },
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
unsafe fn write_unaligned(address: u64, size: AtomicSize, value: u64) {
    let address = address as usize;
    match size {
        AtomicSize::Byte => unsafe { ptr::write(address as *mut u8, value as u8) },
        AtomicSize::Word => unsafe { ptr::write_unaligned(address as *mut u16, value as u16) },
        AtomicSize::Dword => unsafe { ptr::write_unaligned(address as *mut u32, value as u32) },
        AtomicSize::Qword => unsafe { ptr::write_unaligned(address as *mut u64, value) },
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::sync::Barrier;
    use std::thread;
    use std::vec::Vec;

    fn emulate_memory(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
        unsafe { emulate_atomic(address, size, update) }
    }

    #[repr(C, align(16))]
    struct AlignedBuf([u8; 32]);

    #[test]
    fn split_add_and_native_add_return_each_counter_value_once() {
        #[repr(align(16))]
        struct Words([AtomicU64; 4]);

        const N: u64 = 100_000;
        let words = Words([const { AtomicU64::new(0) }; 4]);
        let address = words.0.as_ptr() as u64 + 12;
        let start = Barrier::new(2);
        let mut seen = thread::scope(|scope| {
            let native = scope.spawn(|| {
                start.wait();
                (0..N)
                    .map(|_| words.0[2].fetch_add(1, Ordering::SeqCst))
                    .collect::<Vec<_>>()
            });
            start.wait();
            let mut values = Vec::with_capacity(2 * N as usize);
            for _ in 0..N {
                let old = emulate_memory(address, AtomicSize::Qword, AtomicUpdate::Add(1 << 32))
                    .unwrap_or_else(|| unreachable!());
                values.push(old >> 32);
            }
            values.extend(
                native
                    .join()
                    .unwrap_or_else(|err| std::panic::resume_unwind(err)),
            );
            values
        });
        assert_eq!(words.0[1].load(Ordering::Relaxed), 0);
        assert_eq!(words.0[2].load(Ordering::Relaxed), 2 * N);
        seen.sort_unstable();
        assert!(seen.into_iter().eq(0..2 * N));
    }

    #[test]
    fn split_atomic_rmw_and_cmpxchg_preserve_surrounding_bytes() {
        let mut buf = AlignedBuf([0xaa; 32]);
        let addr = unsafe { buf.0.as_mut_ptr().add(14) } as u64;
        unsafe { ptr::write_unaligned(addr as *mut u32, 0x1122_3344) };

        let prev = emulate_memory(addr, AtomicSize::Dword, AtomicUpdate::Add(0x0102_0304));
        assert_eq!(prev, Some(0x1122_3344));
        assert_eq!(
            unsafe { ptr::read_unaligned(addr as *const u32) },
            0x1224_3648
        );
        assert_eq!(&buf.0[..14], &[0xaa; 14]);
        assert_eq!(&buf.0[18..], &[0xaa; 14]);

        let cas_ok = emulate_memory(
            addr,
            AtomicSize::Dword,
            AtomicUpdate::CompareExchange {
                expected: 0x1224_3648,
                replacement: 0xdead_beef,
            },
        );
        assert_eq!(cas_ok, Some(0x1224_3648));
        assert_eq!(
            unsafe { ptr::read_unaligned(addr as *const u32) },
            0xdead_beef
        );
        assert_eq!(&buf.0[..14], &[0xaa; 14]);
        assert_eq!(&buf.0[18..], &[0xaa; 14]);
    }
}
