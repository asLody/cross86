//! Differential fuzzing for cross86: compare JIT translation results against
//! real x86-64 execution.

#![allow(missing_docs)]

pub mod branch_state;
pub mod compare;
pub mod coverage;
pub mod cross86_runner;
pub mod entry_prefix;
pub mod features;
pub mod filter;
pub mod generate;
pub mod invariants;
pub mod probe;
pub mod program;
pub mod reference;
pub mod state;
