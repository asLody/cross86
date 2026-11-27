#![no_std]
#![allow(missing_docs)]

extern crate alloc;

mod document;
mod env;
mod options;
mod program;
mod resolver;

pub use document::{CONFIG_VERSION, ConfigDocument, ConfigError, ConfigWarning, ProfileRule};
pub use env::{
    ENV_VAR_NAMES, EnvironmentOverrides, is_config_env_entry, parse_env_lookup, parse_env_pairs,
};
pub use options::{
    CacheLimit, CodeHeapConfigPatch, ConfigPreset, DiagnosticsConfig, DiagnosticsConfigPatch,
    EngineConfigPatch, ExperimentalCodegenPatch, FrontendCapabilities, ProcessConfig,
    ProcessConfigPatch, SemanticPolicyPatch, TraceTarget, TranslationOptionsPatch,
};
pub use program::{
    ProgramArch, ProgramDescriptor, ProgramFrontend, ProgramPlatform, ProgramSelector,
};
pub use resolver::{AppliedConfig, ConfigResolver, ResolvedProcessConfig};
