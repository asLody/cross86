#![no_std]
#![allow(missing_docs)]

//! ARM64EC binary-translation module for Wine.

extern crate alloc;

mod abi;
#[cfg(not(test))]
mod allocator;
mod call_checker;
mod callret;
mod cpu;
mod deferred_invalidation;
mod exception;
mod exports;
mod failure;
mod memory;
mod memory_events;
mod ntdll;
mod process;
mod thread;
mod xstate;

pub use exports::*;
