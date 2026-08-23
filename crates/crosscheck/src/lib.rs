//! Differential cross-checking for cross86: compare JIT translation results against
//! real x86-64 execution.
//!
//! Case generation works on any host. JIT execution is Linux/Android AArch64
//! only; macOS is refused instead of running an unsupported signal path.

#![allow(missing_docs)]

pub mod branch_state;
pub mod compare;
pub mod coverage;
pub mod cross86_runner;
pub mod entry_prefix;
pub mod features;
pub mod filter;
pub mod generate;
pub mod host;
pub mod invariants;
pub mod probe;
pub mod program;
pub mod reference;
pub mod state;
