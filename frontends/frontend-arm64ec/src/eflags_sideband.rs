use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use runtime::fault::{SynchronousFault, TrapVector};

use crate::abi::{CpuArea, current_cpu_area};

const MAGIC: u16 = 0x4645;
const VERSION: u8 = 1;
pub const OFFER: u8 = 0x01;
pub const ACK: u8 = 0x02;
pub const FEX_TO_WINE_EXCEPTION: u8 = 0x10;
pub const WINE_TO_FEX_CONTINUE: u8 = 0x20;
pub const EFLAGS_RF_BIT: u32 = 1 << 16;

static FULL_EFLAGS_SIDEBAND_ENABLED: AtomicBool = AtomicBool::new(false);

#[must_use]
#[inline]
pub const fn make(kind: u8, eflags: u32) -> u64 {
    ((MAGIC as u64) << 48)
        | ((VERSION as u64) << 40)
        | ((kind as u64) << 32)
        | (eflags as u64)
}

#[must_use]
#[inline]
pub const fn is(value: u64, kind: u8) -> bool {
    (value >> 48) as u16 == MAGIC
        && (value >> 40) as u8 == VERSION
        && (value >> 32) as u8 == kind
}

#[must_use]
#[inline]
pub const fn eflags(value: u64) -> u32 {
    value as u32
}

#[must_use]
#[inline]
pub fn is_enabled() -> bool {
    FULL_EFLAGS_SIDEBAND_ENABLED.load(Ordering::Acquire)
}

#[inline]
pub fn set_enabled(enabled: bool) {
    FULL_EFLAGS_SIDEBAND_ENABLED.store(enabled, Ordering::Release);
}

/// Atomically exchanges `cpu_area.emulator_data_inline` with `value`.
///
/// # Safety
///
/// `cpu_area` must be a valid, 8-byte-aligned pointer to the current thread's
/// live [`CpuArea`].
#[inline]
pub unsafe fn exchange_slot(cpu_area: *mut CpuArea, value: u64) -> u64 {
    unsafe {
        let slot = AtomicU64::from_ptr(ptr::addr_of_mut!((*cpu_area).emulator_data_inline));
        slot.swap(value, Ordering::AcqRel)
    }
}

/// Release-stores `value` into `cpu_area.emulator_data_inline`.
///
/// # Safety
///
/// `cpu_area` must be a valid, 8-byte-aligned pointer to the current thread's
/// live [`CpuArea`].
#[inline]
pub unsafe fn release_store_slot(cpu_area: *mut CpuArea, value: u64) {
    unsafe {
        let slot = AtomicU64::from_ptr(ptr::addr_of_mut!((*cpu_area).emulator_data_inline));
        slot.store(value, Ordering::Release);
    }
}

/// Privileged-instruction `#GP` faults expose `EFLAGS.RF = 1` in the saved
/// exception context; software interrupts (`INT n`, where `error_code & 7 == 2`)
/// and `#DB` traps do not.
#[must_use]
#[inline]
pub fn should_set_resume_flag(fault: SynchronousFault) -> bool {
    fault.is_generated()
        && matches!(fault.trap_vector(), Some(TrapVector::Gp))
        && (fault.error_code & 0b111) != 0b010
}

#[inline]
pub fn publish_exception_eflags(eflags: u32) {
    if !is_enabled() {
        return;
    }
    let cpu_area = current_cpu_area();
    if !cpu_area.is_null() {
        unsafe {
            release_store_slot(cpu_area, make(FEX_TO_WINE_EXCEPTION, eflags));
        }
    }
}

#[inline]
pub fn take_continue_eflags(cpu_area: *mut CpuArea) -> Option<u32> {
    if !is_enabled() || cpu_area.is_null() {
        return None;
    }
    let raw = unsafe { exchange_slot(cpu_area, 0) };
    if is(raw, WINE_TO_FEX_CONTINUE) {
        Some(eflags(raw) & !EFLAGS_RF_BIT)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runtime::fault::ExceptionCause;

    #[test]
    fn wire_format_matches_proton_and_fex_contract() {
        assert_eq!(make(OFFER, 0), 0x4645_0101_0000_0000);
        assert_eq!(make(ACK, 0), 0x4645_0102_0000_0000);
        assert_eq!(
            make(FEX_TO_WINE_EXCEPTION, 0x0001_0297),
            0x4645_0110_0001_0297
        );
        assert_eq!(
            make(WINE_TO_FEX_CONTINUE, 0x002f_7fd7),
            0x4645_0120_002f_7fd7
        );
        assert!(is(make(OFFER, 0), OFFER));
        assert!(!is(make(OFFER, 0), ACK));
        assert!(!is(0x4646_0101_0000_0000, OFFER));
        assert!(!is(0x4645_0201_0000_0000, OFFER));
        assert_eq!(
            eflags(make(FEX_TO_WINE_EXCEPTION, 0x0001_0297)),
            0x0001_0297
        );
    }

    #[test]
    fn resume_flag_policy_targets_privileged_gp_only() {
        let priv_gp = SynchronousFault::with_cause(TrapVector::Gp, ExceptionCause::Unspecified, 0);
        let int2c =
            SynchronousFault::with_cause(TrapVector::Gp, ExceptionCause::Unspecified, (0x2c << 3) | 2);
        let single_step =
            SynchronousFault::with_cause(TrapVector::Db, ExceptionCause::DebugSingleStep, 0);
        let not_generated = SynchronousFault::default();

        assert!(should_set_resume_flag(priv_gp));
        assert!(!should_set_resume_flag(int2c));
        assert!(!should_set_resume_flag(single_step));
        assert!(!should_set_resume_flag(not_generated));
    }
}
