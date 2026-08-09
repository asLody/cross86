#![no_std]
#![allow(missing_docs)]

extern crate alloc;

include!(concat!(env!("OUT_DIR"), "/code_classes.rs"));

mod error;
mod gpr;
mod lift;
mod support;
mod vector;

pub use error::LiftError;
pub use lift::{
    DecodedBlock, LiftOptions, LiftTiming, SoftwareInterruptAbi, lift, lift_pooled,
    lift_pooled_timed,
};
pub use support::{ends_block, starts_block, supports_code, supports_instruction};
