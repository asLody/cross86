//! The AArch64 backend public facade.
//!
//! [`Aarch64Backend`] is a thin shell around [`BackendContext`]. It wires the
//! runtime [`Backend`] trait to three high-level views:
//!
//! - [`Aarch64Backend::compiler`] for decode, emit, and package
//! - [`Aarch64Backend::recover_fault`] for precise state reconstruction

mod runtime_adapter;

pub use crate::compile::output::{
    Aarch64CompileOutput, CacheArtifactError, CacheMetadataError, GuestAddressRelocation,
};
use crate::compile::{BlockCompiler, RuntimeStubs};
use crate::config::RegisterConstraints;
use crate::config::host_features::HostFeatures;
use crate::config::translation_options::TranslationOptions;
use crate::context::BackendContext;
use crate::exception::{FaultAction, HostFaultKind};
use crate::recovery::{FaultSite, MachineState, RecoveryError, SignalSite};
pub use crate::shared::error::BackendError;
use alloc::sync::Arc;
use runtime::code::{CodeHeapPlatform, CompiledBlock};
use runtime::compile::{CompileRequest, TranslationContext};
use runtime::context::GuestContext;
use runtime::execution::ExitTag;
use translation_trace::FrontendEvent;

/// Immutable artifacts produced by one backend compilation.
pub struct CompileRecord<'a> {
    pub request: CompileRequest,
    pub context: TranslationContext,
    pub input: Option<&'a [FrontendEvent]>,
    pub host_features: HostFeatures,
    pub translation_options: TranslationOptions,
    pub register_constraints: RegisterConstraints,
    pub ir: &'a aarch64_ir::SuperBlock,
    pub output: &'a Aarch64CompileOutput,
    pub timing: Option<CompileTiming>,
    pub cross_block_uses: u64,
}

/// Host-counter time spent in each compiler stage.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CompileTiming {
    pub decode: u64,
    pub lift: u64,
    pub lift_detail: [u64; 7],
    pub lift_finish_detail: [u64; 6],
    pub optimize: u64,
    pub codegen: u64,
    pub schedule: u64,
    pub allocation: u64,
    pub emission: u64,
    pub retained_ir: u64,
    pub abi: u64,
}

/// Optional compiler observer used by offline code-quality tooling.
pub trait CompileObserver: core::fmt::Debug + Send + Sync {
    fn wants_input(&self) -> bool {
        false
    }

    fn wants_timing(&self) -> bool {
        false
    }

    fn recreate_for_process(&self) -> Option<Arc<dyn CompileObserver>> {
        None
    }

    fn compiled(&self, record: CompileRecord<'_>);

    fn published(&self, _output: &Aarch64CompileOutput, _entry_addr: u64) {}

    fn invalidated(&self, _block: CompiledBlock) {}

    fn republished(&self, _block: CompiledBlock) {}

    fn transfer_miss(
        &self,
        _source_rip: u64,
        _target_rip: u64,
        _exit_tag: ExitTag,
        _context: &GuestContext,
    ) {
    }
}

#[derive(Debug)]
pub struct Aarch64Backend {
    ctx: BackendContext,
    stubs: RuntimeStubs,
    observer: Option<Arc<dyn CompileObserver>>,
}

impl Aarch64Backend {
    #[must_use]
    #[inline]
    pub fn new(
        host_features: HostFeatures,
        translation_options: TranslationOptions,
        code_heap_platform: CodeHeapPlatform,
    ) -> Self {
        let host_features = host_features | HostFeatures::REQUIRED;
        Self {
            ctx: BackendContext::new(host_features, translation_options, code_heap_platform),
            stubs: RuntimeStubs::new(host_features),
            observer: None,
        }
    }

    #[must_use]
    pub fn with_compile_observer(mut self, observer: Arc<dyn CompileObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Narrows the physical register set available to register allocation.
    #[must_use]
    pub fn with_register_constraints(mut self, constraints: RegisterConstraints) -> Self {
        self.ctx.set_register_constraints(constraints);
        self
    }

    #[must_use]
    #[inline]
    pub const fn host_features(&self) -> HostFeatures {
        self.ctx.host_features()
    }

    #[must_use]
    #[inline]
    pub fn translation_options(&self) -> TranslationOptions {
        self.ctx.translation_options()
    }

    #[must_use]
    #[inline]
    pub fn compiler(&self) -> BlockCompiler<'_> {
        BlockCompiler::new(&self.ctx, self.observer.as_deref())
    }

    /// Reconstruct sparse guest state for a precise fault in published code.
    pub fn recover_fault<S: MachineState>(
        &self,
        host_pc: u64,
        machine: &S,
        context: &mut GuestContext,
    ) -> Result<Option<FaultSite>, RecoveryError> {
        self.ctx.exceptions().recover(host_pc, machine, context)
    }

    /// Reconstruct the guest view at an asynchronous interruption in published code.
    pub fn recover_signal<S: MachineState>(
        &self,
        host_pc: u64,
        machine: &S,
        context: &mut GuestContext,
    ) -> Result<Option<SignalSite>, RecoveryError> {
        self.ctx
            .exceptions()
            .recover_signal(host_pc, machine, context)
    }

    /// Query immutable metadata for a precise fault without changing guest state.
    #[must_use]
    pub fn fault_site(&self, host_pc: u64) -> Option<FaultSite> {
        self.ctx.exceptions().site(host_pc)
    }

    /// Classify a generated-code fault using captured machine state.
    pub fn resolve_fault<S: MachineState>(
        &self,
        host_pc: u64,
        kind: HostFaultKind,
        machine: &S,
    ) -> FaultAction {
        self.ctx.exceptions().action(host_pc, kind, machine)
    }
}
