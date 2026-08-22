//! Exact host-PC metadata for generated-code exceptions.

mod atomic;
mod table;
mod tso;

use core::sync::atomic::AtomicU64;

pub(crate) use self::table::{ExceptionMetadata, ExceptionTable};

pub(super) const UNALIGNED_ATOMIC_LOCK_COUNT: usize = 64;
pub(super) static UNALIGNED_ATOMIC_LOCKS: [AtomicU64; UNALIGNED_ATOMIC_LOCK_COUNT] =
    [const { AtomicU64::new(0) }; UNALIGNED_ATOMIC_LOCK_COUNT];

pub(crate) fn unaligned_atomic_locks() -> u64 {
    UNALIGNED_ATOMIC_LOCKS.as_ptr() as u64
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FaultAction {
    Redirect { host_pc: u64 },
    Recover { state_pc: u64 },
    Busy,
    Unhandled,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum HostFaultKind {
    Access,
    Alignment,
}
