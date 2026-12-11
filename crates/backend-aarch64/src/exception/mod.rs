//! Exact host-PC metadata for generated-code exceptions.

pub(crate) mod atomic;
mod table;
pub(crate) mod tso;

use core::sync::atomic::AtomicU64;

pub use self::atomic::{NativeExclusiveState, resolve_native_alignment};
pub(crate) use self::table::{ExceptionMetadata, ExceptionTable};

pub(super) const UNALIGNED_ATOMIC_LOCK_COUNT: usize = 64;
pub(super) static UNALIGNED_ATOMIC_LOCKS: [AtomicU64; UNALIGNED_ATOMIC_LOCK_COUNT] =
    [const { AtomicU64::new(0) }; UNALIGNED_ATOMIC_LOCK_COUNT];

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FaultAction {
    Redirect {
        host_pc: u64,
    },
    Emulated {
        host_pc: u64,
        register: u8,
        value: u64,
    },
    Recover {
        state_pc: u64,
    },
    Busy,
    Unhandled,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum HostFaultKind {
    Access,
    Alignment,
}
