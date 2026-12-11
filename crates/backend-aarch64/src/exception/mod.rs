//! Exact host-PC metadata for generated-code exceptions.

pub(crate) mod atomic;
mod table;
pub(crate) mod tso;

pub use self::atomic::{NativeExclusiveState, resolve_native_alignment};
pub(crate) use self::table::{ExceptionMetadata, ExceptionTable};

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
