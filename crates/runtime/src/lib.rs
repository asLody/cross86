#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

extern crate alloc;

pub mod artifact_cache;
mod backend;
mod block;
mod cache;
pub mod callret;
pub mod code;
mod code_heap;
mod code_owner;
mod code_pos;
pub mod compile;
pub mod context;
mod engine;
pub mod execution;
pub mod fault;
pub mod frontend;
pub mod helpers;
pub mod memory;
pub mod platform;
pub mod ret_cache;
mod simd_cache;
mod smc;
pub mod sync;
pub mod telemetry;
mod x87_softfloat;

pub use crate::engine::{
    Engine, EngineConfig, EngineError, EngineThread, ExecutionResult, PreparedExecution,
};
