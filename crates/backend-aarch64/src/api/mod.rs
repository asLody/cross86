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
use code_cache::{ArtifactNamespace, Digest, GuestMode as CacheGuestMode};
use core::mem::size_of;
use runtime::code::{CodeHeapPlatform, CompiledBlock};
use runtime::compile::{CompileRequest, TranslationContext};
use runtime::context::GuestContext;
use runtime::execution::ExitTag;

pub struct CompileRecord<'a> {
    pub request: CompileRequest,
    pub context: TranslationContext,
    pub host_features: HostFeatures,
    pub translation_options: TranslationOptions,
    pub register_constraints: RegisterConstraints,
    pub ir: &'a aarch64_ir::SuperBlock,
    pub output: &'a Aarch64CompileOutput,
    pub timing: Option<CompileTiming>,
}

/// Host-counter time spent in each compiler stage.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct CompileTiming {
    pub decode: u64,
    pub lift: u64,
    pub lift_detail: [u64; 5],
    pub optimize: u64,
    pub codegen: u64,
    pub schedule: u64,
    pub allocation: u64,
    pub emission: u64,
    pub retained_ir: u64,
    pub abi: u64,
}

pub trait CompileObserver: core::fmt::Debug + Send + Sync {
    fn wants_timing(&self) -> bool {
        false
    }

    fn recreate_for_process(&self) -> Option<Arc<dyn CompileObserver>> {
        None
    }

    fn compiled(&self, record: CompileRecord<'_>);

    fn published(&self, _output: &Aarch64CompileOutput, _entry_addr: u64) {}

    fn published_layout(
        &self,
        output: &Aarch64CompileOutput,
        layout: runtime::code::PublishedCodeLayout,
    ) {
        self.published(output, layout.hot_base.get());
    }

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
struct CacheNamespaces {
    config_profile: Digest,
    baseline: [ArtifactNamespace; 2],
}

impl CacheNamespaces {
    fn new(ctx: &BackendContext, build: &str) -> Self {
        let options_key = ctx.translation_options().encode_cache_key();
        let registers = ctx.register_constraints();
        let mut key = [0_u8; 64];
        key[0..48].copy_from_slice(&options_key);
        key[48..52].copy_from_slice(&registers.gpr_mask().to_le_bytes());
        key[52..56].copy_from_slice(&registers.vector_mask().to_le_bytes());
        key[56..60].copy_from_slice(&registers.scratch_gpr_mask().to_le_bytes());
        key[60..64].copy_from_slice(&registers.scratch_vector_mask().to_le_bytes());
        let engine_build = Digest::hash(build.as_bytes());
        let backend_abi = Digest::hash(b"cross86-aarch64-artifact-v5");
        let config_profile = Digest::hash(&key);
        let required_host_features = ctx.host_features().bits();
        let translation_profile = cache_profile(config_profile, TranslationContext::BASELINE);
        let make = |guest_mode| ArtifactNamespace {
            engine_build,
            backend_abi,
            translation_profile,
            required_host_features,
            guest_mode,
        };
        Self {
            config_profile,
            baseline: [make(CacheGuestMode::X86), make(CacheGuestMode::X86_64)],
        }
    }

    fn get(
        &self,
        guest_mode: runtime::frontend::GuestMode,
        context: TranslationContext,
    ) -> ArtifactNamespace {
        let index = match guest_mode {
            runtime::frontend::GuestMode::X86 => 0,
            runtime::frontend::GuestMode::X86_64 => 1,
        };
        let mut namespace = self.baseline[index];
        if context != TranslationContext::BASELINE {
            namespace.translation_profile = cache_profile(self.config_profile, context);
        }
        namespace
    }
}

fn cache_profile(config: Digest, context: TranslationContext) -> Digest {
    let mut profile = [0; Digest::LEN + size_of::<u64>()];
    profile[..Digest::LEN].copy_from_slice(config.as_bytes());
    profile[Digest::LEN..].copy_from_slice(&context.value().to_le_bytes());
    Digest::hash(&profile)
}

#[derive(Debug)]
pub struct Aarch64Backend {
    ctx: BackendContext,
    stubs: RuntimeStubs,
    observer: Option<Arc<dyn CompileObserver>>,
    cache_namespaces: Option<CacheNamespaces>,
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
        let ctx = BackendContext::new(host_features, translation_options, code_heap_platform);
        Self {
            cache_namespaces: crate::BUILD_FINGERPRINT
                .map(|build| CacheNamespaces::new(&ctx, build)),
            ctx,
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
        self.cache_namespaces =
            crate::BUILD_FINGERPRINT.map(|build| CacheNamespaces::new(&self.ctx, build));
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

    #[must_use]
    pub fn cache_namespace(
        &self,
        guest_mode: runtime::frontend::GuestMode,
        context: TranslationContext,
    ) -> Option<ArtifactNamespace> {
        self.cache_namespaces
            .as_ref()
            .map(|namespaces| namespaces.get(guest_mode, context))
    }

    #[cfg(test)]
    fn cache_namespace_for_build(
        &self,
        build: &str,
        guest_mode: runtime::frontend::GuestMode,
        context: TranslationContext,
    ) -> ArtifactNamespace {
        CacheNamespaces::new(&self.ctx, build).get(guest_mode, context)
    }

    /// Reconstruct sparse guest state for a precise fault in published code.
    /// Orders reads on the calling host thread before inspecting guest memory.
    pub fn recover_fault<S: MachineState>(
        &self,
        host_pc: u64,
        machine: &S,
        context: &mut GuestContext,
    ) -> Result<Option<FaultSite>, RecoveryError> {
        self.ctx.exceptions().recover(host_pc, machine, context)
    }

    /// Reconstruct the guest view at an asynchronous interruption in published code.
    /// Orders reads on the calling host thread before inspecting guest memory.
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
    /// Orders reads on the calling host thread, including direct retry paths.
    pub fn resolve_fault<S: MachineState>(
        &self,
        host_pc: u64,
        kind: HostFaultKind,
        machine: &S,
    ) -> FaultAction {
        self.ctx.exceptions().action(host_pc, kind, machine)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backend(features: HostFeatures, options: TranslationOptions) -> Aarch64Backend {
        Aarch64Backend::new(features, options, runtime::platform::native_platform())
    }

    #[test]
    fn cache_namespace_covers_codegen_inputs() {
        let baseline = backend(HostFeatures::REQUIRED, TranslationOptions::default());
        let namespace = baseline.cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::BASELINE,
        );

        let different_context = baseline.cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::new(1),
        );
        assert_ne!(
            namespace.translation_profile,
            different_context.translation_profile
        );

        let mut options = TranslationOptions::default();
        options.strict_simd_alignment = true;
        let different_options = backend(HostFeatures::REQUIRED, options).cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::BASELINE,
        );
        assert_ne!(
            namespace.translation_profile,
            different_options.translation_profile
        );

        let software_checks = TranslationOptions {
            simd_denormal_exceptions: true,
            ..TranslationOptions::default()
        };
        let checked = backend(HostFeatures::REQUIRED, software_checks).cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::BASELINE,
        );
        assert_ne!(namespace.translation_profile, checked.translation_profile);

        let constrained = baseline.cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::BASELINE,
        );
        let constrained_backend = backend(HostFeatures::REQUIRED, TranslationOptions::default())
            .with_register_constraints(RegisterConstraints::NONE.reserve_gpr(9));
        let different_registers = constrained_backend.cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::BASELINE,
        );
        assert_ne!(
            constrained.translation_profile,
            different_registers.translation_profile
        );

        let different_features = backend(
            HostFeatures::REQUIRED | HostFeatures::RCPC,
            TranslationOptions::default(),
        )
        .cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::BASELINE,
        );
        assert_ne!(
            namespace.required_host_features,
            different_features.required_host_features
        );

        let different_build = baseline.cache_namespace_for_build(
            "build-b",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::BASELINE,
        );
        assert_ne!(namespace.engine_build, different_build.engine_build);

        let different_mode = baseline.cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86,
            TranslationContext::BASELINE,
        );
        assert_ne!(namespace.guest_mode, different_mode.guest_mode);

        let mut cpuid_only_tsc = TranslationOptions::default();
        cpuid_only_tsc.tsc = crate::TscClock::calibrated(24_000_000, 24_000_000);
        let same_codegen = backend(HostFeatures::REQUIRED, cpuid_only_tsc)
            .cache_namespace_for_build(
                "build-a",
                runtime::frontend::GuestMode::X86_64,
                TranslationContext::BASELINE,
            );
        assert_eq!(
            namespace.translation_profile,
            same_codegen.translation_profile
        );

        let mut scaled_tsc = TranslationOptions::default();
        scaled_tsc.tsc = crate::TscClock::scaled_minimum(24_000_000, 1_000_000_000);
        let different_tsc = backend(HostFeatures::REQUIRED, scaled_tsc).cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::BASELINE,
        );
        assert_ne!(
            namespace.translation_profile,
            different_tsc.translation_profile
        );

        let apflg = backend(
            HostFeatures::REQUIRED
                | HostFeatures::FLAGM
                | HostFeatures::FLAGM2
                | HostFeatures::APPLE_APFLG,
            TranslationOptions::default(),
        )
        .cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::BASELINE,
        );
        assert_ne!(
            namespace.required_host_features,
            apflg.required_host_features
        );

        let no_apflg = backend(
            HostFeatures::REQUIRED,
            TranslationOptions::default().with_hardware_apflg_enabled(false),
        )
        .cache_namespace_for_build(
            "build-a",
            runtime::frontend::GuestMode::X86_64,
            TranslationContext::BASELINE,
        );
        assert_ne!(
            namespace.translation_profile,
            no_apflg.translation_profile
        );
    }
}
