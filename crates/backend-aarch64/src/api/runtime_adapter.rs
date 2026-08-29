//! Adapter from [`Aarch64Backend`] to the runtime crate's backend trait.

use alloc::{boxed::Box, sync::Arc, vec::Vec};
use code_cache::{GuestCodeRange, PortableArtifact};
use core::mem;
use runtime::artifact_cache::{ArtifactExport, ArtifactRequirements};
use runtime::compile::Compiler;
use runtime::compile::{CodeImage, CompileRequest, TranslationContext};

use runtime::code::{CompiledBlock, MappedCode};
use runtime::compile::CodeSource;
use runtime::context::GuestContext;
use runtime::execution::{Backend, ExitTag, LinkExit};
use runtime::fault::{ExceptionCause, ExecutionFault, SynchronousFault, TrapVector};
use runtime::frontend::GuestMode;
use runtime::memory::FrontendMemoryError;

use super::{Aarch64Backend, BackendError};
use crate::compile::output::Aarch64CompileOutput;
use crate::context::BackendContext;
use crate::exception::ExceptionMetadata;
use crate::recovery::RecoveryMetadata;

#[derive(Debug)]
struct Aarch64ArtifactExport {
    ctx: Arc<BackendContext>,
    output: Aarch64CompileOutput,
    image: CodeImage,
    guest_code: Vec<GuestCodeRange>,
}

impl ArtifactExport for Aarch64ArtifactExport {
    fn estimated_len(&self) -> usize {
        self.output
            .code_words()
            .len()
            .saturating_mul(core::mem::size_of::<u32>())
            .saturating_add(
                self.guest_code
                    .iter()
                    .map(|range| range.bytes.len())
                    .sum::<usize>(),
            )
    }

    fn finish(self: Box<Self>) -> Option<PortableArtifact> {
        let mut export = *self;
        let backend = export.output.cache_artifact(export.image).ok();
        export.ctx.recycle_code(
            mem::take(&mut export.output.code_words),
            export.output.code_storage,
        );
        backend.map(|backend| PortableArtifact {
            guest_code: export.guest_code,
            backend,
        })
    }
}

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
    ) -> Option<code_cache::Aarch64Artifact> {
        output.cache_artifact(image).ok()
    }

    fn defer_cache_export(
        &self,
        output: Self::Output,
        image: CodeImage,
        guest_code: Vec<GuestCodeRange>,
    ) -> Result<Box<dyn ArtifactExport>, (Self::Output, Vec<GuestCodeRange>)> {
        Ok(Box::new(Aarch64ArtifactExport {
            ctx: Arc::clone(&self.ctx),
            output,
            image,
            guest_code,
        }))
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

    fn context(&self, _guest_context: &GuestContext) -> TranslationContext {
        TranslationContext::new(0)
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
        guest_context.backend.helper_call_entry = self.stubs.helper_call_entry(shared_code_entry);
        guest_context.backend.native_leaf_return_entry =
            self.stubs.native_leaf_return_entry(shared_code_entry);
    }

    fn on_code_published(&self, output: &mut Self::Output, entry_addr: u64) {
        self.ctx
            .links()
            .publish(entry_addr, output.pending_links.clone());
        if let Some(observer) = &self.observer {
            observer.published(output, entry_addr);
        }
        publish_exceptions(self, output, entry_addr);
    }

    fn on_block_published(&self, mut output: Self::Output, _entry_addr: u64) {
        self.ctx
            .recycle_code(mem::take(&mut output.code_words), output.code_storage);
    }

    fn on_ephemeral_block_published(&self, mut output: Self::Output, entry_addr: u64) {
        publish_exceptions(self, &mut output, entry_addr);
        self.ctx
            .recycle_code(mem::take(&mut output.code_words), output.code_storage);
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
    entry_addr: u64,
) {
    let Some(code_len_bytes) = output
        .code_words()
        .len()
        .checked_mul(core::mem::size_of::<u32>())
        .and_then(|bytes| u32::try_from(bytes).ok())
    else {
        return;
    };
    let metadata = ExceptionMetadata {
        recovery: RecoveryMetadata {
            code_len_bytes,
            body_word_offset: output.body_word_offset,
            frame_bytes: output.frame_bytes,
            return_byte_offset: output.epilogue_offset,
            guest_start: output.guest_base,
            guest_end: output.guest_end,
            instruction_count: output.instruction_count,
            faults: mem::take(&mut output.faults),
            statepoints: mem::take(&mut output.statepoints),
            recovery_values: mem::take(&mut output.recovery_values),
            flag_recipes: mem::take(&mut output.flag_recipes),
            recovery_immediates: mem::take(&mut output.recovery_immediates),
            source_map: mem::take(&mut output.source_map),
        },
        atomic_slow_paths: mem::take(&mut output.atomic_slow_paths),
        tso_patches: mem::take(&mut output.tso_patches),
    };
    backend.ctx.exceptions().publish(entry_addr, metadata);
}
