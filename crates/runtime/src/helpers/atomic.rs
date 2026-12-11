use core::ptr;
use core::sync::atomic::{AtomicU64, Ordering};
#[cfg(not(target_arch = "aarch64"))]
use core::sync::atomic::fence;

use crate::context::GuestContext;

const LOCK_COUNT: usize = 64;
static LOCKS: [AtomicU64; LOCK_COUNT] = [const { AtomicU64::new(0) }; LOCK_COUNT];

const SIZE_MASK: u64 = 0x3;
const OP_SHIFT: u64 = 8;

#[derive(Copy, Clone)]
enum AtomicSize {
    Byte,
    Word,
    Dword,
    Qword,
}

impl AtomicSize {
    const fn decode(encoded: u64) -> Option<Self> {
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

    const fn mask(self) -> u64 {
        match self {
            Self::Byte => u8::MAX as u64,
            Self::Word => u16::MAX as u64,
            Self::Dword => u32::MAX as u64,
            Self::Qword => u64::MAX,
        }
    }
}

#[derive(Copy, Clone)]
enum AtomicOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Neg,
    Swap,
    CompareExchange,
}

impl AtomicOp {
    const fn decode(encoded: u64) -> Option<Self> {
        match (encoded >> OP_SHIFT) & 0xf {
            0 => Some(Self::Add),
            1 => Some(Self::Sub),
            2 => Some(Self::And),
            3 => Some(Self::Or),
            4 => Some(Self::Xor),
            5 => Some(Self::Neg),
            6 => Some(Self::Swap),
            7 => Some(Self::CompareExchange),
            _ => None,
        }
    }
}

#[derive(Copy, Clone)]
enum AtomicUpdate {
    Rmw { operation: AtomicOp, source: u64 },
    CompareExchange { expected: u64, replacement: u64 },
}

impl AtomicUpdate {
    fn desired(self, old: u64, mask: u64) -> Option<u64> {
        match self {
            Self::Rmw { operation, source } => Some(match operation {
                AtomicOp::Add => old.wrapping_add(source) & mask,
                AtomicOp::Sub => old.wrapping_sub(source) & mask,
                AtomicOp::And => (old & source) & mask,
                AtomicOp::Or => (old | source) & mask,
                AtomicOp::Xor => (old ^ source) & mask,
                AtomicOp::Neg => old.wrapping_neg() & mask,
                AtomicOp::Swap => source & mask,
                AtomicOp::CompareExchange => return None,
            }),
            Self::CompareExchange {
                expected,
                replacement,
            } => ((old & mask) == (expected & mask)).then_some(replacement & mask),
        }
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
    let Some(op) = AtomicOp::decode(operation) else {
        return;
    };
    let context = unsafe { &mut *ctx };
    let address = context.runtime.exit.arg0;
    let update = match op {
        AtomicOp::CompareExchange => AtomicUpdate::CompareExchange {
            expected: context.runtime.exit.arg1,
            replacement: context.backend.atomic_helper_arg2,
        },
        _ => AtomicUpdate::Rmw {
            operation: op,
            source: context.runtime.exit.arg1,
        },
    };
    if let Some(old) = emulate_memory(address, size, update) {
        context.runtime.exit.arg0 = old;
    }
}

fn emulate_memory(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    let bytes = size.bytes();
    let lane = usize::try_from(address & 15).ok()?;
    if lane + bytes <= 16 {
        return emulate_covering(address, size, update);
    }
    emulate_split(address, size, update)
}

#[cfg(target_arch = "aarch64")]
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

#[cfg(target_arch = "aarch64")]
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

#[cfg(not(target_arch = "aarch64"))]
fn emulate_covering(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    emulate_split(address, size, update)
}

fn emulate_split(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    let end = address.checked_add(size.bytes() as u64 - 1)?;
    unsafe {
        let _ = ptr::read_volatile(address as usize as *const u8);
        let _ = ptr::read_volatile(end as usize as *const u8);
    }
    let _locks = SplitLockGuard::acquire(address, end);
    #[cfg(target_arch = "aarch64")]
    {
        emulate_split_caspal(address, size, update)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        fence(Ordering::SeqCst);
        let old = unsafe { read_unaligned(address, size) };
        if let Some(updated) = update.desired(old, size.mask()) {
            unsafe { write_unaligned(address, size, updated) };
        }
        fence(Ordering::SeqCst);
        Some(old)
    }
}

#[cfg(target_arch = "aarch64")]
fn emulate_split_caspal(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    let bytes = size.bytes();
    let lane = usize::try_from(address & 15).ok()?;
    let low_base = usize::try_from(address & !15).ok()?;
    let high_base = low_base.checked_add(16)?;
    let low_bytes = 16 - lane;
    let high_bytes = bytes - low_bytes;
    let low_shift = u32::try_from(lane * 8).ok()?;
    let low_bits = u32::try_from(low_bytes * 8).ok()?;
    let high_bits = u32::try_from(high_bytes * 8).ok()?;
    let low_val_mask = (1_u64 << low_bits) - 1;
    let low_field_mask = u128::from(low_val_mask) << low_shift;
    let high_field_mask = (1_u128 << high_bits) - 1;

    loop {
        let mut low = compare_exchange_128(low_base, 0, 0);
        let mut high = compare_exchange_128(high_base, 0, 0);
        let old_low = ((low & low_field_mask) >> low_shift) as u64;
        let old_high = (high & high_field_mask) as u64;
        let old = old_low | (old_high << low_bits);
        let Some(updated) = update.desired(old, size.mask()) else {
            return Some(old);
        };
        let desired_low_bits = u128::from(updated & low_val_mask) << low_shift;
        let desired_high_bits = u128::from(updated >> low_bits);

        let mut low_changed_field = false;
        loop {
            let desired = (low & !low_field_mask) | desired_low_bits;
            let actual = compare_exchange_128(low_base, low, desired);
            if actual == low {
                break;
            }
            if (actual & low_field_mask) != (low & low_field_mask) {
                low_changed_field = true;
                break;
            }
            low = actual;
        }
        if low_changed_field {
            continue;
        }

        loop {
            let desired = (high & !high_field_mask) | desired_high_bits;
            let actual = compare_exchange_128(high_base, high, desired);
            if actual == high {
                return Some(old);
            }
            high = actual;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn read_unaligned(address: u64, size: AtomicSize) -> u64 {
    let address = address as usize;
    match size {
        AtomicSize::Byte => unsafe { ptr::read(address as *const u8).into() },
        AtomicSize::Word => unsafe { ptr::read_unaligned(address as *const u16).into() },
        AtomicSize::Dword => unsafe { ptr::read_unaligned(address as *const u32).into() },
        AtomicSize::Qword => unsafe { ptr::read_unaligned(address as *const u64) },
    }
}

#[cfg(not(target_arch = "aarch64"))]
unsafe fn write_unaligned(address: u64, size: AtomicSize, value: u64) {
    let address = address as usize;
    match size {
        AtomicSize::Byte => unsafe { ptr::write(address as *mut u8, value as u8) },
        AtomicSize::Word => unsafe { ptr::write_unaligned(address as *mut u16, value as u16) },
        AtomicSize::Dword => unsafe { ptr::write_unaligned(address as *mut u32, value as u32) },
        AtomicSize::Qword => unsafe { ptr::write_unaligned(address as *mut u64, value) },
    }
}

struct SplitLockGuard {
    first: usize,
    second: Option<usize>,
}

impl SplitLockGuard {
    fn acquire(start: u64, end: u64) -> Self {
        let mut first = lock_index(start);
        let mut second = lock_index(end);
        if second < first {
            core::mem::swap(&mut first, &mut second);
        }
        acquire_lock(first);
        let second = (second != first).then(|| {
            acquire_lock(second);
            second
        });
        Self { first, second }
    }
}

impl Drop for SplitLockGuard {
    fn drop(&mut self) {
        if let Some(second) = self.second {
            LOCKS[second].store(0, Ordering::Release);
        }
        LOCKS[self.first].store(0, Ordering::Release);
    }
}

fn lock_index(address: u64) -> usize {
    ((address >> 6) as usize) & (LOCKS.len() - 1)
}

fn acquire_lock(index: usize) {
    while LOCKS[index]
        .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[repr(C, align(16))]
    struct AlignedBuf([u8; 32]);

    #[test]
    fn split_atomic_rmw_and_cmpxchg_preserve_surrounding_bytes() {
        let mut buf = AlignedBuf([0xaa; 32]);
        let addr = unsafe { buf.0.as_mut_ptr().add(14) } as u64;
        unsafe { ptr::write_unaligned(addr as *mut u32, 0x1122_3344) };

        let prev = emulate_memory(
            addr,
            AtomicSize::Dword,
            AtomicUpdate::Rmw {
                operation: AtomicOp::Add,
                source: 0x0102_0304,
            },
        );
        assert_eq!(prev, Some(0x1122_3344));
        assert_eq!(unsafe { ptr::read_unaligned(addr as *const u32) }, 0x1224_3648);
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
        assert_eq!(unsafe { ptr::read_unaligned(addr as *const u32) }, 0xdead_beef);
        assert_eq!(&buf.0[..14], &[0xaa; 14]);
        assert_eq!(&buf.0[18..], &[0xaa; 14]);
    }
}
