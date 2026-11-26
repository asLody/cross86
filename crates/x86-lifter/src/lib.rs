#![no_std]
#![allow(missing_docs)]

extern crate alloc;

include!(concat!(env!("OUT_DIR"), "/code_classes.rs"));

mod error;
mod gpr;
mod lift;
mod semantics;
mod support;
mod vector;

pub use error::LiftError;
pub use lift::{
    BlockEntry, DecodedBlock, InlinedCall, LiftOptions, LiftTiming, SoftwareInterruptAbi, lift,
    lift_pooled, lift_pooled_timed,
};
pub use semantics::{near_return_stack_increment, near_return_type};
pub use support::{
    DecodeInfo, classify_decode, ends_block, has_static_trap, is_next_ip_branch, starts_block,
    supports_code, supports_in_mode, supports_instruction,
};
