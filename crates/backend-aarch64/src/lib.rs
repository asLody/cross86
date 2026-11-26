#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

//! AArch64 translation backend organized around one-way dependencies.
//!
//! `compile` owns decode, lifting, optimization, and AArch64 lowering;
//! `exception` owns immutable metadata for precise host faults; `api` adapts
//! both to the runtime crate.

extern crate alloc;

mod api;
mod compile;
mod config;
mod context;
pub mod cpuid;
mod exception;
mod link;
mod recovery;
mod shared;

pub use crate::api::{
    Aarch64Backend, Aarch64CompileOutput, BackendError, CacheArtifactError, CacheMetadataError,
    CompileObserver, CompileRecord, CompileTiming, GuestAddressRelocation,
};
pub use crate::config::{
    ExperimentalCodegenOptions, GuestAbiOptions, HostFeatures, PauseMode, RegisterConstraints,
    RuntimeCapabilities, SemanticPolicy, SoftwareInterruptAbi, StringFaultSemantics,
    TranslationOptions, TscClock, TscRatio, TsoMode, VectorTsoMode, X87ExceptionMode, X87Precision,
};

pub const BUILD_FINGERPRINT: Option<&str> = option_env!("CROSS86_BUILD_FINGERPRINT");
pub use crate::exception::{
    FaultAction, HostFaultKind, NativeExclusiveState, resolve_native_alignment,
};
pub use crate::recovery::{
    FaultKind, FaultSite, FlagRecipeForkGuard, MachineState, RecoveryError, SignalSite,
    lock_flag_recipe_pool_for_fork,
};
pub use crate::shared::abi::CALLRET_SP;
pub mod introspection {
    use iced_x86::Instruction;

    #[must_use]
    #[inline]
    pub fn is_supported_code(code: iced_x86::Code) -> bool {
        x86_lifter::supports_code(code)
    }

    #[must_use]
    #[inline]
    pub fn is_supported_instruction(inst: &Instruction) -> bool {
        x86_lifter::supports_instruction(inst)
    }
}
