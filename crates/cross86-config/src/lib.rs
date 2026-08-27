#![no_std]

//! Strongly typed, layered process configuration for cross86 frontends.

extern crate alloc;

mod document;
mod identity;
mod options;
mod resolver;

pub use document::{ConfigDocument, ConfigError, ProfileRule};
pub use identity::{ProgramIdentity, ProgramPlatform, ProgramSelector};
pub use options::{
    CacheLimit, CodeHeapConfigPatch, DiagnosticsConfig, DiagnosticsConfigPatch, EngineConfigPatch,
    ProcessConfig, ProcessConfigPatch, SemanticPolicyPatch, TranslationOptionsPatch,
};
pub use resolver::{AppliedConfig, ConfigResolver, ResolvedProcessConfig};
