//! Runtime execution, invalidation, and host-exit contracts.

pub use crate::backend::{Backend, LinkExit, LinkPatchResult, LinkVeneerRequest};
pub use crate::block::{
    EXIT_NEXT_RIP_IN_ARG0, EXIT_RECORD_VALID, ExitRecord, ExitTag, HOST_EXIT_RECORD_WRITTEN,
    IntegerDivide, LegacyStateFormat, decode_host_exit, encode_host_exit,
};
pub use crate::engine::{
    BlockOrigin, Engine, EngineConfig, EngineError, EngineThread, ExecutionResult,
};
pub use crate::fault::{ExceptionCause, SynchronousFault, TrapVector};
pub use crate::smc::PendingCodeWrite;
