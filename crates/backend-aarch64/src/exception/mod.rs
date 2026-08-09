//! Exact host-PC metadata for generated-code exceptions.

mod table;
mod tso;

pub(crate) use self::table::{ExceptionMetadata, ExceptionTable};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum FaultAction {
    Redirect { host_pc: u64 },
    Recover { state_pc: u64 },
    Busy,
    Unhandled,
}
