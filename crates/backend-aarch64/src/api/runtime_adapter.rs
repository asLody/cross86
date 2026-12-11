//! Adapter from [`Aarch64Backend`] to the runtime crate's backend trait.

use code_cache::{GuestCodeRange, PortableArtifact};
use runtime::artifact_cache::ArtifactRequirements;
use runtime::compile::Compiler;
use runtime::compile::{CodeImage, CompileRequest, TranslationContext};

use runtime::code::{CodeRegionStubPool, CompiledBlock, MappedCode, PublishedCodeLayout};
use runtime::compile::CodeSource;
use runtime::context::GuestContext;
use runtime::execution::{Backend, ExitTag, LinkExit};
use runtime::fault::{ExceptionCause, ExecutionFault, SynchronousFault, TrapVector};
use runtime::frontend::GuestMode;
use runtime::memory::FrontendMemoryError;

use super::{Aarch64Backend, BackendError};
use crate::compile::output::Aarch64CompileOutput;

use crate::recovery::RecoveryHeader;

impl Compiler for Aarch64Backend {
    type Error = BackendError;
    type Output = Aarch64CompileOutput;

    fn compile(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        self.compiler().compile(request, source)
    }

    fn compile_in(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
        context: TranslationContext,
    ) -> Result<Self::Output, Self::Error> {
        self.compiler().compile_in(request, source, context)
    }

    fn compile_cacheable_in(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
        context: TranslationContext,
        requirements: ArtifactRequirements,
    ) -> Result<Self::Output, Self::Error> {
        self.compiler()
            .compile_cacheable_in(request, source, context, requirements)
    }

    fn cache_namespace(
        &self,
        guest_mode: GuestMode,
        context: TranslationContext,
    ) -> Option<code_cache::ArtifactNamespace> {
        Aarch64Backend::cache_namespace(self, guest_mode, context)
    }

    fn export_cache_artifact(
        &self,
        output: &Self::Output,
        image: CodeImage,
        guest_code: &[GuestCodeRange],
    ) -> Option<PortableArtifact> {
        Some(PortableArtifact {
            guest_code: guest_code.to_vec(),
            backend: output.cache_artifact(image).ok()?,
        })
    }

    fn decode_cache_artifact(&self, artifact: &[u8], image: CodeImage) -> Option<Self::Output> {
        Aarch64CompileOutput::decode_cache_artifact(artifact, image).ok()
    }

    fn decode_mapped_cache_artifact(
        &self,
        code: MappedCode,
        metadata: &[u8],
        image: CodeImage,
    ) -> Option<Self::Output> {
        Aarch64CompileOutput::decode_mapped_cache_metadata(code, metadata, image).ok()
    }

    fn context(&self, guest_context: &GuestContext) -> TranslationContext {
        let options = self.ctx.translation_options();
        if options.x87_precision == crate::X87Precision::Extended
            && !options.semantics.precise_faults
            && (guest_context.guest.fp_control & 0x0f00) == 0x0200
        {
            TranslationContext::new(crate::compile::X87_REDUCED_PRECISION_CONTEXT)
        } else {
            TranslationContext::BASELINE
        }
    }

    fn execution_fault(&self, error: &Self::Error) -> Option<ExecutionFault> {
        let (rip, address, exception) = match error {
            BackendError::Frontend { rip, error } => (*rip, *rip, execute_page_fault(*error)?),
            BackendError::InstructionFetch {
                rip,
                fault_address,
                error,
            } => (*rip, *fault_address, execute_page_fault(*error)?),
            BackendError::InvalidOpcode { rip } => {
                (*rip, 0, SynchronousFault::exception(TrapVector::Ud))
            }
            BackendError::InstructionTooLong { rip } => {
                (*rip, 0, SynchronousFault::exception(TrapVector::Gp))
            }
            _ => return None,
        };
        Some(ExecutionFault {
            rip,
            address,
            exception,
        })
    }
}

impl Backend for Aarch64Backend {
    fn shared_code(&self) -> &[u32] {
        self.stubs.words()
    }

    fn prepare_guest_context(&self, guest_context: &mut GuestContext, shared_code_entry: u64) {
        let runtime = &mut guest_context.runtime;
        runtime.jit_dispatch_entry = self.stubs.dispatch_entry(shared_code_entry);
        runtime.jit_native_exit_entry = self.stubs.native_exit_entry(shared_code_entry);
        runtime.jit_indirect_miss_entry = self.stubs.indirect_miss_entry(shared_code_entry);
        runtime.jit_call_miss_entry = self.stubs.call_miss_entry(shared_code_entry);
        runtime.jit_return_miss_entry = self.stubs.return_miss_entry(shared_code_entry);
        runtime.jit_return_entry = self.stubs.return_entry(shared_code_entry);
        runtime.jit_recovery_entry = self.stubs.recovery_entry(shared_code_entry);
        if guest_context.backend.atomic_lock_table == 0 {
            guest_context.backend.atomic_lock_table =
                runtime::helpers::atomic::assign_atomic_lock_table();
        }
        guest_context.backend.helper_call_entry = self.stubs.helper_call_entry(shared_code_entry);
        guest_context.backend.gpr_helper_call_entry =
            self.stubs.gpr_helper_call_entry(shared_code_entry);
        guest_context.backend.x87_jit_fast_entry = runtime::helpers::cross86_x87_jit_fast_op_addr();
        guest_context.backend.x87_ext80_entry = runtime::helpers::cross86_x87_ext80_reg_op_addr();
        guest_context.backend.native_leaf_return_entry =
            self.stubs.native_leaf_return_entry(shared_code_entry);
        guest_context.backend.native_jump_entry = self.stubs.native_jump_entry(shared_code_entry);
        guest_context.backend.jit_return_cache_entry =
            self.stubs.return_cache_entry(shared_code_entry);
        guest_context.backend.jit_return_lookup_entry =
            self.stubs.return_lookup_entry(shared_code_entry);
        guest_context.backend.jit_link_miss_entry = self.stubs.link_miss_entry(shared_code_entry);
    }

    fn on_code_region_published(&self, pool: CodeRegionStubPool) {
        self.ctx.exceptions().register_tso_stub_pool(pool);
    }

    fn on_code_published(&self, output: &mut Self::Output, entry_addr: u64) {
        let Some(base) = core::num::NonZeroU64::new(entry_addr) else {
            return;
        };
        let Some(code_len_bytes) = output
            .code_words()
            .len()
            .checked_mul(core::mem::size_of::<u32>())
            .and_then(|bytes| u32::try_from(bytes).ok())
        else {
            return;
        };
        self.on_code_published_layout(
            output,
            PublishedCodeLayout::contiguous(base, code_len_bytes),
        );
    }

    fn on_code_published_layout(&self, output: &mut Self::Output, layout: PublishedCodeLayout) {
        self.ctx.links().publish_with_ics(
            layout,
            &output.pending_links,
            &output.pending_indirect_call_ics,
        );
        if let Some(observer) = &self.observer {
            observer.published_layout(output, layout);
        }
        publish_exceptions(self, output, layout);
    }

    fn on_block_published(&self, output: Self::Output, _entry_addr: u64) {
        self.ctx.recycle_output(output);
    }

    fn on_ephemeral_block_published(&self, mut output: Self::Output, entry_addr: u64) {
        if let Some(base) = core::num::NonZeroU64::new(entry_addr)
            && let Some(code_len_bytes) = output
                .code_words()
                .len()
                .checked_mul(core::mem::size_of::<u32>())
                .and_then(|bytes| u32::try_from(bytes).ok())
        {
            publish_exceptions(
                self,
                &mut output,
                PublishedCodeLayout::contiguous(base, code_len_bytes),
            );
        }
        self.ctx.recycle_output(output);
    }

    fn on_block_invalidated(&self, block: CompiledBlock) {
        self.ctx.links().invalidate(block);
        if let Some(observer) = &self.observer {
            observer.invalidated(block);
        }
    }

    fn on_block_republished(&self, block: CompiledBlock) {
        self.ctx.links().reactivate(block);
        if let Some(observer) = &self.observer {
            observer.republished(block);
        }
    }

    fn on_transfer_miss(
        &self,
        source_rip: u64,
        target_rip: u64,
        exit_tag: ExitTag,
        context: &GuestContext,
    ) {
        if let Some(observer) = &self.observer {
            observer.transfer_miss(source_rip, target_rip, exit_tag, context);
        }
    }

    fn patch_direct_call_site(
        &self,
        link_site: u64,
        linked_target_addr: u64,
        cache_target_addr: u64,
    ) -> bool {
        self.ctx
            .links()
            .patch(link_site, linked_target_addr, cache_target_addr)
    }

    fn patch_indirect_call_site(
        &self,
        link_site: u64,
        target_rip: u64,
        linked_target_addr: u64,
    ) -> bool {
        self.ctx
            .links()
            .patch_indirect_call(link_site, target_rip, linked_target_addr)
    }

    fn link_exit(&self, link_site: u64) -> Option<LinkExit> {
        self.ctx.links().exit(link_site)
    }
}

fn execute_page_fault(error: FrontendMemoryError) -> Option<SynchronousFault> {
    let (cause, error_code) = match error {
        FrontendMemoryError::NotExecutable => (ExceptionCause::MemoryProtection, 0x15),
        FrontendMemoryError::Unmapped => (ExceptionCause::MemoryUnmapped, 0x14),
        FrontendMemoryError::Fault => return None,
    };
    Some(SynchronousFault::with_cause(
        TrapVector::Pf,
        cause,
        error_code,
    ))
}

fn publish_exceptions(
    backend: &Aarch64Backend,
    output: &mut Aarch64CompileOutput,
    layout: PublishedCodeLayout,
) {
    let Some(code_len_bytes) = output
        .code_words()
        .len()
        .checked_mul(core::mem::size_of::<u32>())
        .and_then(|bytes| u32::try_from(bytes).ok())
    else {
        return;
    };
    output.published_exceptions = backend.ctx.exceptions().publish_parts(
        layout,
        RecoveryHeader {
            code_len_bytes,
            body_word_offset: output.body_word_offset,
            frame_bytes: output.frame_bytes,
            return_byte_offset: output.epilogue_offset,
            guest_start: output.guest_base,
            guest_end: output.guest_end,
            instruction_count: output.instruction_count,
            has_x87_window: output.has_x87_window,
        },
        &output.faults,
        &output.statepoints,
        &output.recovery_values,
        &output.flag_recipes,
        &output.recovery_immediates,
        &output.source_map,
        &output.call_returns,
        &output.atomic_slow_paths,
        &output.tso_patches,
    );
}
