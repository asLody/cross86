use alloc::{boxed::Box, vec, vec::Vec};
use core::{mem::size_of, num::NonZeroU64};

use code_cache::{
    ArtifactCodeValidation, ArtifactCompileKey, ArtifactDomainKey, ArtifactExecutionExtent,
    ArtifactKey, Digest, GuestCodeRange, PortableArtifact, RelocationBases, VerifiedArtifact,
};

use crate::artifact_cache::{
    ArtifactAcquire, ArtifactCache, ArtifactLease, ArtifactMetrics, ArtifactRequirements,
    MappedArtifact,
};
use crate::backend::{
    Backend, CacheDomain, CodeImage, CodeSource, CodeValidation, CompileOutput, CompileRequest,
    ExecutableRange, ExecutionExtent, Frontend, FrontendMemoryError, GuestMode, TranslationContext,
};
use crate::block::{
    BlockBudget, CompiledBlock, CompiledUnit, GuestRange, HostBlockId, PublishedCodeLayout,
};
use crate::cache::{BlockCache, CacheKey, CacheStamp};
use crate::code_owner::{MappedCode, MappedCodeOwnership};
use crate::engine::{BlockOrigin, Engine, EngineError};
use crate::smc::LockedSmcTracker;
use crate::sync::SpinMutex;
use crate::telemetry::Cross86Telemetry;

#[derive(Debug)]
struct PendingArtifact {
    lease: Option<Box<dyn ArtifactLease>>,
    image: CodeImage,
}

#[derive(Clone, Debug)]
struct MappedPublication {
    code_start: NonZeroU64,
    owner: MappedCodeOwnership,
}

#[derive(Debug)]
struct CompileProduct<T> {
    output: T,
    pending: Option<PendingArtifact>,
    mapped: Option<MappedPublication>,
}

impl PendingArtifact {
    fn publish(mut self, artifact: PortableArtifact) {
        Cross86Telemetry.increment(&Cross86Telemetry.artifact_publish_attempts);
        if let Some(lease) = self.lease.take() {
            lease.publish(artifact);
        }
    }
}

impl Drop for PendingArtifact {
    fn drop(&mut self) {
        if self.lease.is_some() {
            Cross86Telemetry.increment(&Cross86Telemetry.artifact_aborted);
        }
    }
}

/// Frontend view handed to one compilation. Executable mappings are stable
/// under the engine's compilation guard, so repeated block discovery can
/// reuse the most recent mapping without consulting the code cache.
pub(super) struct CompilationSource<'a, F> {
    pub(super) reusable_entries: Option<(&'a BlockCache, CacheDomain)>,
    pub(super) inner: &'a F,
    pub(super) executable_range_cache: SpinMutex<Option<ExecutableRange>>,
    pub(super) smc_tracker: Option<&'a LockedSmcTracker>,
    pub(super) protect_code_reads: bool,
}

impl<F: Frontend> CodeSource for CompilationSource<'_, F> {
    fn retain_source_version(&self) -> bool {
        self.smc_tracker.is_some()
    }

    #[inline]
    fn may_reuse_translation_in(&self, start: u64, end: u64) -> bool {
        self.reusable_entries
            .is_some_and(|(cache, domain)| cache.may_have_direct_link_in_range(domain, start, end))
    }

    fn reuse_translation_at(&self, guest_rip: u64) -> bool {
        self.reusable_entries.is_some_and(|(cache, domain)| {
            cache.has_direct_link_target_hint(CacheKey { guest_rip, domain })
        })
    }

    #[inline]
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        if let Some(range) = *self.executable_range_cache.lock()
            && range.contains(guest_rip)
        {
            return Ok(range);
        }

        let range = self.inner.query_executable_range(guest_rip)?;
        *self.executable_range_cache.lock() = Some(range);
        Ok(range)
    }

    #[inline]
    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        if self.protect_code_reads
            && !dst.is_empty()
            && let Some(tracker) = self.smc_tracker
            && tracker.has_writing_pages()
        {
            tracker
                .lock()
                .prepare_code_read(guest_rip, guest_rip.saturating_add(dst.len() as u64));
        }
        self.inner.read_code(guest_rip, dst)
    }

    #[inline]
    fn code_image(&self, guest_address: u64) -> Option<CodeImage> {
        self.inner.code_image(guest_address)
    }

    #[inline]
    fn cache_guest_profile(&self, image: CodeImage) -> Option<u64> {
        self.inner.cache_guest_profile(image)
    }

    #[inline]
    fn cache_image_covers_source(&self, image: CodeImage) -> bool {
        self.inner.cache_image_covers_source(image)
    }

    #[inline]
    fn cache_artifact_ranges_are_portable(&self, image: CodeImage, ranges: &[GuestRange]) -> bool {
        self.inner.cache_artifact_ranges_are_portable(image, ranges)
    }

    #[inline]
    fn classify_static_target(&self, guest_rip: u64) -> crate::backend::StaticTarget {
        self.inner.classify_static_target(guest_rip)
    }

    #[inline]
    fn has_memory_order_overrides(&self) -> bool {
        self.inner.has_memory_order_overrides()
    }

    #[inline]
    fn memory_order_override(&self, guest_rip: u64) -> crate::backend::MemoryOrderOverride {
        self.inner.memory_order_override(guest_rip)
    }

    #[inline]
    fn fill_memory_order_overrides(
        &self,
        guest_rips: &[u64],
        out: &mut [crate::backend::MemoryOrderOverride],
    ) {
        self.inner.fill_memory_order_overrides(guest_rips, out);
    }

    #[inline]
    fn supplies_static_executable_ranges(&self) -> bool {
        self.inner.supplies_static_executable_ranges()
    }

    #[inline]
    fn static_executable_range(&self, guest_address: u64) -> Option<ExecutableRange> {
        self.inner.static_executable_range(guest_address)
    }

    #[inline]
    fn has_read_only_data(&self) -> bool {
        self.inner.has_read_only_data()
    }

    #[inline]
    fn is_read_only_data(&self, guest_address: u64) -> bool {
        self.inner.is_read_only_data(guest_address)
    }

    #[inline]
    fn is_read_only_data_range(&self, guest_start: u64, guest_end: u64) -> bool {
        self.inner.is_read_only_data_range(guest_start, guest_end)
    }

    #[inline]
    fn target_requires_code_validation(&self, guest_rip: u64) -> bool {
        if self.inner.requires_code_validation(guest_rip) {
            return true;
        }
        let Some(tracker) = self.smc_tracker else {
            return false;
        };
        if tracker.is_all_stable() {
            return false;
        }
        tracker.lock().requires_code_validation(guest_rip)
    }
}

fn should_protect_code_reads(code_validation: CodeValidation) -> bool {
    code_validation == CodeValidation::None
}

#[inline]
fn merge_guest_profile(base: u64, frontend: u64) -> u64 {
    if frontend == 0 {
        return base;
    }
    base ^ frontend.wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(23)
}

fn guest_bytes_match(
    source: &dyn CodeSource,
    start: u64,
    expected: &[u8],
    scratch: &mut [u8],
) -> bool {
    let mut offset = 0_usize;
    while offset < expected.len() {
        let len = scratch.len().min(expected.len() - offset);
        let Some(address) = start.checked_add(offset as u64) else {
            return false;
        };
        if source.read_code(address, &mut scratch[..len]).is_err()
            || scratch[..len] != expected[offset..offset + len]
        {
            return false;
        }
        offset += len;
    }
    true
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct PublishedUnit {
    pub(super) unit: CompiledUnit,
    len_bytes: u32,
}

/// The publication outcome of one freshly compiled unit.
pub(super) enum UnitPublishOutcome {
    /// The unit entered the cache and downstream consumers were notified.
    Inserted {
        primary_block: CompiledBlock,
        stamp: CacheStamp,
    },
    /// The cache kept an existing preferred unit for this primary RIP.
    KeptExisting,
    /// Guest code changed while this unit was being compiled.
    Invalidated,
}

enum VerifiedArtifactDecode<T> {
    Hit(T),
    SourceMismatch,
    Invalid,
}

enum CachedArtifact<T> {
    Accepted(T),
    AcceptedMapped {
        output: T,
        publication: MappedPublication,
    },
    LocalOnly,
    Reject(Digest),
}

fn acquire_artifact(
    cache: &dyn ArtifactCache,
    key: ArtifactKey,
    image: CodeImage,
) -> ArtifactAcquire {
    cache.acquire(key, &RelocationBases::new(image.base, 0))
}

impl<B, F> Engine<B, F>
where
    B: Backend,
    F: Frontend,
{
    fn collect_guest_code(
        &self,
        source: &dyn CodeSource,
        image: CodeImage,
        output: &B::Output,
    ) -> Option<Vec<GuestCodeRange>> {
        let image_covers_source = source.cache_image_covers_source(image);
        let mut guest_code = if image_covers_source {
            Vec::new()
        } else {
            Vec::with_capacity(output.covered_ranges().len())
        };
        for range in output.covered_ranges() {
            let rva = image.rva(range.start)?;
            let end_rva = range.end.checked_sub(image.base)?;
            let image_len = image.end.checked_sub(image.base)?;
            if range.start >= range.end || end_rva > image_len {
                return None;
            }
            if image_covers_source {
                continue;
            }
            let len = usize::try_from(range.end - range.start).ok()?;
            let mut bytes = vec![0; len];
            source.read_code(range.start, &mut bytes).ok()?;
            guest_code.push(GuestCodeRange { rva, bytes });
        }
        Some(guest_code)
    }

    fn decode_verified_artifact(
        &self,
        source: &dyn CodeSource,
        image: CodeImage,
        bytes: &[u8],
    ) -> VerifiedArtifactDecode<B::Output> {
        let Ok(artifact) = VerifiedArtifact::decode(bytes) else {
            return VerifiedArtifactDecode::Invalid;
        };
        let image_covers_source = artifact.guest_code.is_empty();
        if image_covers_source && !source.cache_image_covers_source(image) {
            return VerifiedArtifactDecode::Invalid;
        }
        for range in &artifact.guest_code {
            let Some(start) = image.base.checked_add(range.rva) else {
                return VerifiedArtifactDecode::Invalid;
            };
            let Some(end) = start.checked_add(range.bytes.len() as u64) else {
                return VerifiedArtifactDecode::Invalid;
            };
            if start < image.base || end > image.end {
                return VerifiedArtifactDecode::Invalid;
            }
            let mut current = vec![0; range.bytes.len()];
            if source.read_code(start, &mut current).is_err() || current != range.bytes {
                return VerifiedArtifactDecode::SourceMismatch;
            }
        }
        let Some(output) = self.backend.decode_cache_artifact(&artifact.backend, image) else {
            return VerifiedArtifactDecode::Invalid;
        };
        if !image_covers_source
            && (output.covered_ranges().len() != artifact.guest_code.len()
                || output
                    .covered_ranges()
                    .iter()
                    .zip(&artifact.guest_code)
                    .any(|(range, cached)| {
                        let Some(start) = image.base.checked_add(cached.rva) else {
                            return true;
                        };
                        let Some(end) = start.checked_add(cached.bytes.len() as u64) else {
                            return true;
                        };
                        range.start != start || range.end != end
                    }))
        {
            return VerifiedArtifactDecode::Invalid;
        }
        VerifiedArtifactDecode::Hit(output)
    }

    fn decode_mapped_artifact(
        &self,
        source: &dyn CodeSource,
        image: CodeImage,
        artifact: &dyn MappedArtifact,
    ) -> VerifiedArtifactDecode<B::Output> {
        let mut source_mismatch = false;
        let mut invalid = false;
        let mut source_range_count = 0_usize;
        let mut scratch = [0_u8; 256];
        let complete = artifact.visit_guest_code(&mut |rva, bytes| {
            source_range_count += 1;
            let Some(start) = image.base.checked_add(rva) else {
                invalid = true;
                return false;
            };
            let Some(end) = start.checked_add(bytes.len() as u64) else {
                invalid = true;
                return false;
            };
            if bytes.is_empty() || start < image.base || end > image.end {
                invalid = true;
                return false;
            }
            if !guest_bytes_match(source, start, bytes, &mut scratch) {
                source_mismatch = true;
                return false;
            }
            true
        });
        if source_mismatch {
            return VerifiedArtifactDecode::SourceMismatch;
        }
        if invalid || !complete {
            return VerifiedArtifactDecode::Invalid;
        }
        let image_covers_source = source_range_count == 0;
        if image_covers_source && !source.cache_image_covers_source(image) {
            return VerifiedArtifactDecode::Invalid;
        }
        let code_words = artifact.code_words();
        let Some(code) = MappedCode::new(code_words, artifact.ownership())
            .filter(|code| code.start() == artifact.code_start())
        else {
            return VerifiedArtifactDecode::Invalid;
        };
        let Some(output) =
            self.backend
                .decode_mapped_cache_artifact(code, artifact.metadata(), image)
        else {
            return VerifiedArtifactDecode::Invalid;
        };
        if !image_covers_source {
            let mut range_index = 0_usize;
            let mut ranges_match = true;
            let complete = artifact.visit_guest_code(&mut |rva, bytes| {
                let Some(range) = output.covered_ranges().get(range_index) else {
                    ranges_match = false;
                    return false;
                };
                range_index += 1;
                let Some(start) = image.base.checked_add(rva) else {
                    ranges_match = false;
                    return false;
                };
                let Some(end) = start.checked_add(bytes.len() as u64) else {
                    ranges_match = false;
                    return false;
                };
                if range.start != start || range.end != end {
                    ranges_match = false;
                    return false;
                }
                true
            });
            if !complete || !ranges_match || range_index != output.covered_ranges().len() {
                return VerifiedArtifactDecode::Invalid;
            }
        }
        VerifiedArtifactDecode::Hit(output)
    }

    fn inspect_cached_artifact(
        &self,
        source: &dyn CodeSource,
        image: CodeImage,
        guest_profile: u64,
        bytes: &[u8],
    ) -> CachedArtifact<B::Output> {
        Cross86Telemetry.increment(&Cross86Telemetry.artifact_hits);
        if source.cache_guest_profile(image) != Some(guest_profile) {
            Cross86Telemetry.increment(&Cross86Telemetry.artifact_range_rejections);
            return CachedArtifact::LocalOnly;
        }
        match self.decode_verified_artifact(source, image, bytes) {
            VerifiedArtifactDecode::Hit(output) => {
                if source.cache_guest_profile(image) == Some(guest_profile)
                    && source.cache_artifact_ranges_are_portable(image, output.covered_ranges())
                {
                    CachedArtifact::Accepted(output)
                } else {
                    Cross86Telemetry.increment(&Cross86Telemetry.artifact_range_rejections);
                    CachedArtifact::LocalOnly
                }
            }
            VerifiedArtifactDecode::SourceMismatch => {
                Cross86Telemetry.increment(&Cross86Telemetry.artifact_source_mismatches);
                CachedArtifact::Reject(Digest::hash(bytes))
            }
            VerifiedArtifactDecode::Invalid => {
                Cross86Telemetry.increment(&Cross86Telemetry.artifact_decode_failures);
                CachedArtifact::Reject(Digest::hash(bytes))
            }
        }
    }

    fn inspect_mapped_artifact(
        &self,
        source: &dyn CodeSource,
        image: CodeImage,
        guest_profile: u64,
        artifact: &dyn MappedArtifact,
    ) -> CachedArtifact<B::Output> {
        Cross86Telemetry.increment(&Cross86Telemetry.artifact_hits);
        if source.cache_guest_profile(image) != Some(guest_profile) {
            Cross86Telemetry.increment(&Cross86Telemetry.artifact_range_rejections);
            return CachedArtifact::LocalOnly;
        }
        match self.decode_mapped_artifact(source, image, artifact) {
            VerifiedArtifactDecode::Hit(output) => {
                if source.cache_guest_profile(image) == Some(guest_profile)
                    && source.cache_artifact_ranges_are_portable(image, output.covered_ranges())
                {
                    if artifact.execute_in_place() {
                        CachedArtifact::AcceptedMapped {
                            output,
                            publication: MappedPublication {
                                code_start: artifact.code_start(),
                                owner: artifact.ownership(),
                            },
                        }
                    } else {
                        CachedArtifact::Accepted(output)
                    }
                } else {
                    Cross86Telemetry.increment(&Cross86Telemetry.artifact_range_rejections);
                    CachedArtifact::LocalOnly
                }
            }
            VerifiedArtifactDecode::SourceMismatch => {
                Cross86Telemetry.increment(&Cross86Telemetry.artifact_source_mismatches);
                CachedArtifact::Reject(artifact.artifact_digest())
            }
            VerifiedArtifactDecode::Invalid => {
                Cross86Telemetry.increment(&Cross86Telemetry.artifact_decode_failures);
                CachedArtifact::Reject(artifact.artifact_digest())
            }
        }
    }

    fn compile_cacheable_artifact(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
        context: TranslationContext,
        image: CodeImage,
        guest_profile: u64,
        lease: Box<dyn ArtifactLease>,
    ) -> Result<(B::Output, Option<PendingArtifact>), B::Error> {
        Cross86Telemetry.increment(&Cross86Telemetry.artifact_leases);
        let requirements: ArtifactRequirements = lease.requirements();
        let output = self
            .backend
            .compile_cacheable_in(request, source, context, requirements)?;
        let metrics = ArtifactMetrics {
            code_words: output.code_words().len(),
            guest_instructions: output.instruction_count(),
            entrypoints: output.entrypoints().len(),
        };
        let pending = if !output.cache_exportable()
            || !requirements.accepts(metrics)
            || source.cache_guest_profile(image) != Some(guest_profile)
            || !source.cache_artifact_ranges_are_portable(image, output.covered_ranges())
        {
            Cross86Telemetry.increment(&Cross86Telemetry.artifact_range_rejections);
            Cross86Telemetry.increment(&Cross86Telemetry.artifact_aborted);
            None
        } else {
            Some(PendingArtifact {
                lease: Some(lease),
                image,
            })
        };
        Ok((output, pending))
    }

    fn compile_with_artifact_cache(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
        context: TranslationContext,
        domain: CacheDomain,
    ) -> Result<CompileProduct<B::Output>, B::Error> {
        let available_cache = self
            .artifact_cache
            .as_ref()
            .filter(|cache| cache.is_available());
        let cache_context = available_cache.and_then(|cache| {
            let image = source.code_image(request.guest_rip)?;
            let guest_profile = source.cache_guest_profile(image)?;
            let namespace = self.backend.cache_namespace(request.guest_mode, context)?;
            let entry_rva = image.rva(request.guest_rip)?;
            let image_digest = Digest::new(*image.id.as_bytes());
            let key = ArtifactKey {
                namespace,
                image: image_digest,
                entry_rva,
                compile: ArtifactCompileKey {
                    domain: ArtifactDomainKey {
                        environment: domain.environment.value(),
                        extent: match domain.extent {
                            ExecutionExtent::Block => ArtifactExecutionExtent::Block,
                            ExecutionExtent::Instruction => ArtifactExecutionExtent::Instruction,
                        },
                        backend_profile: domain.backend_profile,
                        guest_profile: merge_guest_profile(domain.guest_profile, guest_profile),
                    },
                    context: context.value(),
                    instruction_limit: request.instruction_limit,
                    block_limit: request.block_limit,
                    single_instruction: request.single_instruction,
                    record_source_map: request.record_source_map,
                    code_validation: match request.code_validation {
                        CodeValidation::None => ArtifactCodeValidation::None,
                        CodeValidation::Entry => ArtifactCodeValidation::Entry,
                    },
                },
                guest_code: image_digest,
                guest_len: 0,
            };
            Cross86Telemetry.increment(&Cross86Telemetry.artifact_lookup_attempts);
            Some((
                cache.as_ref(),
                acquire_artifact(cache.as_ref(), key, image),
                image,
                guest_profile,
                key,
            ))
        });

        let Some((cache, mut acquired, image, guest_profile, key)) = cache_context else {
            return self
                .backend
                .compile_in(request, source, context)
                .map(|output| CompileProduct {
                    output,
                    pending: None,
                    mapped: None,
                });
        };
        let mut repair_attempted = false;
        loop {
            match acquired {
                ArtifactAcquire::Hit(bytes) => {
                    match self.inspect_cached_artifact(source, image, guest_profile, &bytes) {
                        CachedArtifact::Accepted(output) => {
                            return Ok(CompileProduct {
                                output,
                                pending: None,
                                mapped: None,
                            });
                        }
                        CachedArtifact::AcceptedMapped { .. } => {
                            unreachable!("encoded cache hit returned mapped code")
                        }
                        CachedArtifact::LocalOnly => break,
                        CachedArtifact::Reject(artifact_digest) => {
                            Cross86Telemetry.increment(&Cross86Telemetry.artifact_reject_attempts);
                            cache.reject(key, artifact_digest);
                            if repair_attempted {
                                break;
                            }
                            repair_attempted = true;
                            Cross86Telemetry.increment(&Cross86Telemetry.artifact_repair_attempts);
                            Cross86Telemetry.increment(&Cross86Telemetry.artifact_lookup_attempts);
                            acquired = acquire_artifact(cache, key, image);
                        }
                    }
                }
                ArtifactAcquire::Mapped(artifact) => {
                    match self.inspect_mapped_artifact(
                        source,
                        image,
                        guest_profile,
                        artifact.as_ref(),
                    ) {
                        CachedArtifact::AcceptedMapped {
                            output,
                            publication,
                        } => {
                            return Ok(CompileProduct {
                                output,
                                pending: None,
                                mapped: Some(publication),
                            });
                        }
                        CachedArtifact::Accepted(output) => {
                            return Ok(CompileProduct {
                                output,
                                pending: None,
                                mapped: None,
                            });
                        }
                        CachedArtifact::LocalOnly => break,
                        CachedArtifact::Reject(artifact_digest) => {
                            Cross86Telemetry.increment(&Cross86Telemetry.artifact_reject_attempts);
                            cache.reject(key, artifact_digest);
                            if repair_attempted {
                                break;
                            }
                            repair_attempted = true;
                            Cross86Telemetry.increment(&Cross86Telemetry.artifact_repair_attempts);
                            Cross86Telemetry.increment(&Cross86Telemetry.artifact_lookup_attempts);
                            acquired = acquire_artifact(cache, key, image);
                        }
                    }
                }
                ArtifactAcquire::Lease(lease) => {
                    if repair_attempted {
                        Cross86Telemetry.increment(&Cross86Telemetry.artifact_repair_leases);
                    }
                    return self
                        .compile_cacheable_artifact(
                            request,
                            source,
                            context,
                            image,
                            guest_profile,
                            lease,
                        )
                        .map(|(output, pending)| CompileProduct {
                            output,
                            pending,
                            mapped: None,
                        });
                }
                ArtifactAcquire::Unavailable => {
                    Cross86Telemetry.increment(&Cross86Telemetry.artifact_unavailable);
                    break;
                }
            }
        }

        self.backend
            .compile_in(request, source, context)
            .map(|output| CompileProduct {
                output,
                pending: None,
                mapped: None,
            })
    }

    pub(super) fn publish_output<T: CompileOutput>(
        &self,
        request_rip: u64,
        output: &T,
    ) -> Result<PublishedUnit, EngineError<B::Error>> {
        let guest_start = output.guest_start();
        let guest_end = output.guest_end();
        if guest_start != request_rip || guest_end <= guest_start {
            return Err(EngineError::InvalidBlockRange);
        }

        let (layout, generation) = if let Some(split_offset) = output.split_code_offset()
            && split_offset & 3 == 0
            && split_offset != 0
        {
            let words = output.code_words();
            let split_words = (split_offset / 4) as usize;
            if split_words < words.len() {
                match self.code_heap.publish_split(
                    &words[..split_words],
                    &words[split_words..],
                    |hot_dst, cold_dst, gap_bytes| {
                        output.relocate_split_code(hot_dst, cold_dst, gap_bytes)
                    },
                ) {
                    Ok(split) => split,
                    Err(crate::code_heap::CodeHeapError::BlockTooLarge { .. }) => {
                        let published = self
                            .code_heap
                            .publish(words)
                            .map_err(EngineError::CodeHeapPublish)?;
                        (
                            PublishedCodeLayout::contiguous(published.entry, published.len_bytes),
                            published.generation,
                        )
                    }
                    Err(err) => return Err(EngineError::CodeHeapPublish(err)),
                }
            } else {
                let published = self
                    .code_heap
                    .publish(words)
                    .map_err(EngineError::CodeHeapPublish)?;
                (
                    PublishedCodeLayout::contiguous(published.entry, published.len_bytes),
                    published.generation,
                )
            }
        } else {
            let published = self
                .code_heap
                .publish(output.code_words())
                .map_err(EngineError::CodeHeapPublish)?;
            (
                PublishedCodeLayout::contiguous(published.entry, published.len_bytes),
                published.generation,
            )
        };
        self.code_heap
            .register_stub_pools(|pool| self.backend.on_code_region_published(pool));
        if Cross86Telemetry.is_enabled() {
            Cross86Telemetry.publish_heap_state(
                layout.code_len_bytes as usize,
                generation,
                self.code_heap.retired_count(),
            );
        }
        self.describe_published_output(output, layout, None)
    }

    pub(super) fn publish_mapped_output<T: CompileOutput>(
        &self,
        request_rip: u64,
        output: &T,
        code_start: NonZeroU64,
        owner: MappedCodeOwnership,
    ) -> Result<PublishedUnit, EngineError<B::Error>> {
        let guest_start = output.guest_start();
        let guest_end = output.guest_end();
        if guest_start != request_rip || guest_end <= guest_start {
            return Err(EngineError::InvalidBlockRange);
        }
        let code_len_bytes = output
            .code_words()
            .len()
            .checked_mul(size_of::<u32>())
            .and_then(|len| u32::try_from(len).ok())
            .filter(|len| *len != 0)
            .ok_or(EngineError::InvalidBlockRange)?;
        if !owner.contains(code_start.get(), code_len_bytes) {
            return Err(EngineError::InvalidBlockRange);
        }
        self.describe_published_output(
            output,
            PublishedCodeLayout::contiguous(code_start, code_len_bytes),
            Some(owner),
        )
    }

    fn describe_published_output<T: CompileOutput>(
        &self,
        output: &T,
        layout: PublishedCodeLayout,
        owner: Option<MappedCodeOwnership>,
    ) -> Result<PublishedUnit, EngineError<B::Error>> {
        let guest_start = output.guest_start();
        let guest_end = output.guest_end();
        let templates = output.entrypoints();
        if templates.is_empty()
            || templates[0].guest_rip != guest_start
            || templates[0].dispatcher_offset != 0
            || !templates[0].is_primary()
        {
            return Err(EngineError::InvalidBlockRange);
        }
        let code_len_bytes = layout.code_len_bytes;
        let primary_linked_offset = layout.logical_to_host_offset(templates[0].linked_offset);
        let primary_cache_offset = layout.logical_to_host_offset(templates[0].cache_offset);
        let code_start_addr = layout.hot_base;
        let code_start = HostBlockId::new(code_start_addr);
        let block = CompiledBlock {
            guest_start,
            guest_end,
            code_start,
            entry: code_start,
            code_len_bytes,
            split_offset: layout.split_offset,
            gap_bytes: layout.gap_bytes,
            instruction_count: output.instruction_count(),
            chained_entry_offset: primary_linked_offset.unwrap_or(0),
            direct_link_valid: templates[0].allow_direct_link() && primary_linked_offset.is_some(),
            cache_entry_valid: primary_cache_offset.is_some(),
            cache_entry_offset: primary_cache_offset.unwrap_or(0),
            cut_at_budget: output.cut_at_budget(),
        };

        let primary_entry_addr = code_start_addr.get();
        let mut entries = Vec::new();
        for template in templates
            .iter()
            .skip(1)
            .copied()
            .filter(|template| template.is_primary())
        {
            if template.guest_rip == guest_start
                || entries
                    .iter()
                    .any(|entry: &CompiledBlock| entry.guest_start == template.guest_rip)
            {
                return Err(EngineError::InvalidBlockRange);
            }
            let Some(dispatcher_offset) = layout.logical_to_host_offset(template.dispatcher_offset)
            else {
                return Err(EngineError::InvalidBlockRange);
            };
            let Some(entry_raw) =
                NonZeroU64::new(primary_entry_addr.wrapping_add(dispatcher_offset as u64))
            else {
                return Err(EngineError::InvalidBlockRange);
            };
            let linked_offset = layout.logical_to_host_offset(template.linked_offset);
            let cache_offset = layout.logical_to_host_offset(template.cache_offset);
            if entries.is_empty() {
                entries.push(block);
            }
            entries.push(CompiledBlock {
                guest_start: template.guest_rip,
                guest_end,
                code_start,
                entry: HostBlockId::new(entry_raw),
                code_len_bytes,
                split_offset: layout.split_offset,
                gap_bytes: layout.gap_bytes,
                instruction_count: output.instruction_count(),
                chained_entry_offset: linked_offset.unwrap_or(0),
                direct_link_valid: template.allow_direct_link() && linked_offset.is_some(),
                cache_entry_valid: cache_offset.is_some(),
                cache_entry_offset: cache_offset.unwrap_or(0),
                cut_at_budget: output.cut_at_budget(),
            });
        }

        let mut unit = CompiledUnit::from_primary_entries(
            block,
            entries,
            output.covered_ranges(),
            output.code_version().cloned(),
        )
        .with_callret_pushes(output.pushes_callret());
        if let Some(owner) = owner {
            unit = unit
                .with_mapped_code(owner)
                .ok_or(EngineError::InvalidBlockRange)?;
        }
        Ok(PublishedUnit {
            unit,
            len_bytes: code_len_bytes,
        })
    }

    fn preferred_existing_for_output<T: CompileOutput>(
        &self,
        domain: crate::backend::CacheDomain,
        request_rip: u64,
        output: &T,
    ) -> Option<crate::cache::CachedEntrypoint> {
        if output.guest_start() != request_rip || output.guest_end() <= output.guest_start() {
            return None;
        }
        let primary_entry_count = output
            .entrypoints()
            .iter()
            .filter(|template| template.is_primary())
            .count();
        if primary_entry_count == 0 {
            return None;
        }
        self.cache.lookup_preferred_existing_candidate(
            domain,
            output.guest_start(),
            output.guest_end(),
            primary_entry_count,
            output.instruction_count(),
            output.cut_at_budget(),
        )
    }

    pub(super) fn resolve_instruction(
        &self,
        request: CompileRequest,
        context: TranslationContext,
    ) -> Result<BlockOrigin, EngineError<B::Error>> {
        let guest_mode = self.effective_guest_mode(request);
        let domain = self
            .domain_for_context(guest_mode, context)
            .with_extent(ExecutionExtent::Instruction);
        let key = CacheKey {
            guest_rip: request.guest_rip,
            domain,
        };
        loop {
            let generation = self.cache.generation();
            let mut code_validation = request.code_validation;
            if let Some(ref tracker) = self.smc_tracker {
                let frontend_requires_validation =
                    self.frontend.requires_code_validation(request.guest_rip);
                if frontend_requires_validation || !tracker.is_all_stable() {
                    let mut tracker = if frontend_requires_validation {
                        tracker.lock_for_guarded()
                    } else {
                        tracker.lock()
                    };
                    if frontend_requires_validation {
                        tracker.prepare_guarded_code_read(
                            request.guest_rip,
                            request.guest_rip.saturating_add(1),
                        );
                    } else {
                        tracker.prepare_code_read(
                            request.guest_rip,
                            request.guest_rip.saturating_add(1),
                        );
                    }
                    if frontend_requires_validation
                        || tracker.requires_code_validation(request.guest_rip)
                    {
                        code_validation = CodeValidation::Entry;
                    }
                }
            }
            {
                let _cache_read = self.cache.read_guard();
                if self.cache.generation() != generation {
                    continue;
                }
                if let Some(entry) = self.cache.lookup(key) {
                    return Ok(BlockOrigin::Cached(entry));
                }
            }
            self.reuse_smc_code(key, code_validation, generation);
            {
                let _cache_read = self.cache.read_guard();
                if self.cache.generation() != generation {
                    continue;
                }
                if let Some(entry) = self.cache.lookup(key) {
                    return Ok(BlockOrigin::Cached(entry));
                }
            }

            let request = request
                .with_single_instruction()
                .with_guest_mode(guest_mode)
                .with_code_validation(code_validation);
            let source = CompilationSource {
                reusable_entries: None,
                inner: &self.frontend,
                executable_range_cache: SpinMutex::new(None),
                smc_tracker: self.smc_tracker.as_ref(),
                protect_code_reads: should_protect_code_reads(code_validation),
            };
            Cross86Telemetry.increment(&Cross86Telemetry.compile_instruction_attempts);
            let compiled = self
                .backend
                .compile_in(request, &source, context)
                .map_err(EngineError::Backend)?;
            if self.cache.generation() != generation {
                Cross86Telemetry.increment(&Cross86Telemetry.compile_invalidated);
                continue;
            }
            if let Some(existing) =
                self.preferred_existing_for_output(domain, request.guest_rip, &compiled)
            {
                Cross86Telemetry.increment(&Cross86Telemetry.compile_kept_existing);
                return Ok(BlockOrigin::Cached(existing));
            }
            let published = self.publish_output(request.guest_rip, &compiled)?;
            let primary_block = published.unit.primary_block();
            let primary_entry_addr = primary_block.entry_addr();
            let mut compiled = Some(compiled);
            let Some((publish_result, _)) = self.cache.publish_unit_with_generation(
                domain,
                published
                    .unit
                    .with_entry_validation(code_validation == CodeValidation::Entry),
                generation,
                |unit| self.retire_cached_unit(unit),
                |unit| {
                    self.backend.on_ephemeral_block_published(
                        compiled.take().unwrap_or_else(|| {
                            unreachable!("instruction output is published once")
                        }),
                        primary_entry_addr,
                    );
                    if let Some(ref tracker) = self.smc_tracker {
                        tracker.register_block(
                            &self.frontend,
                            primary_entry_addr,
                            &*unit.covered_ranges(),
                        );
                    }
                },
            ) else {
                Cross86Telemetry.increment(&Cross86Telemetry.compile_invalidated);
                continue;
            };
            return if publish_result.inserted {
                Cross86Telemetry.increment(&Cross86Telemetry.compile_inserted);
                Ok(BlockOrigin::Compiled(primary_block))
            } else {
                Cross86Telemetry.increment(&Cross86Telemetry.compile_kept_existing);
                Ok(BlockOrigin::Cached(publish_result.primary))
            };
        }
    }

    pub(super) fn compile_ephemeral_instruction(
        &self,
        request: CompileRequest,
        context: TranslationContext,
    ) -> Result<BlockOrigin, EngineError<B::Error>> {
        let guest_mode = self.effective_guest_mode(request);
        let request = request
            .with_single_instruction()
            .with_guest_mode(guest_mode);
        let source = CompilationSource {
            reusable_entries: None,
            inner: &self.frontend,
            executable_range_cache: SpinMutex::new(None),
            smc_tracker: self.smc_tracker.as_ref(),
            protect_code_reads: false,
        };
        Cross86Telemetry.increment(&Cross86Telemetry.compile_ephemeral_attempts);
        let compiled = self
            .backend
            .compile_in(request, &source, context)
            .map_err(EngineError::Backend)?;
        let published = self.publish_output(request.guest_rip, &compiled)?;
        let block = published.unit.primary_block();
        self.backend
            .on_ephemeral_block_published(compiled, block.entry_addr());
        Ok(BlockOrigin::Compiled(block))
    }

    fn finish_published_output(
        &self,
        output: B::Output,
        pending: Option<PendingArtifact>,
        guest_code: Option<Vec<GuestCodeRange>>,
        entry_addr: u64,
    ) {
        let Some(pending) = pending else {
            self.backend.on_block_published(output, entry_addr);
            return;
        };
        let artifact = guest_code.as_deref().and_then(|guest_code| {
            self.backend
                .export_cache_artifact(&output, pending.image, guest_code)
        });
        self.backend.on_block_published(output, entry_addr);
        if let Some(artifact) = artifact {
            pending.publish(artifact);
        } else {
            Cross86Telemetry.increment(&Cross86Telemetry.artifact_export_failures);
        }
    }

    /// Compiles `compile_rip` under `budget` and publishes the result: code
    /// heap, block cache, retirement of displaced units, observers, backend
    /// link tables, and SMC tracking. The cache may refuse the unit in favor
    /// of an existing preferred one; the caller decides what that means for
    /// its resolve.
    pub(super) fn compile_and_publish_unit(
        &self,
        compile_rip: u64,
        guest_mode: GuestMode,
        context: TranslationContext,
        budget: BlockBudget,
        code_validation: crate::backend::CodeValidation,
        cache_generation: usize,
    ) -> Result<UnitPublishOutcome, EngineError<B::Error>> {
        let domain = self.domain_for_context(guest_mode, context);
        let compile_request = self.budget_request(
            CompileRequest::new(compile_rip)
                .with_guest_mode(guest_mode)
                .with_code_validation(code_validation),
            budget,
        );
        let source = CompilationSource {
            reusable_entries: Some((&self.cache, domain)),
            inner: &self.frontend,
            executable_range_cache: SpinMutex::new(None),
            smc_tracker: self.smc_tracker.as_ref(),
            protect_code_reads: should_protect_code_reads(code_validation),
        };
        Cross86Telemetry.increment(&Cross86Telemetry.compile_unit_attempts);
        let product = self
            .compile_with_artifact_cache(compile_request, &source, context, domain)
            .map_err(EngineError::Backend)?;
        let mut compiled = product.output;
        let pending_artifact = product.pending;

        if self.cache.generation() != cache_generation {
            Cross86Telemetry.increment(&Cross86Telemetry.compile_invalidated);
            return Ok(UnitPublishOutcome::Invalidated);
        }
        if self
            .preferred_existing_for_output(domain, compile_rip, &compiled)
            .is_some()
        {
            Cross86Telemetry.increment(&Cross86Telemetry.compile_kept_existing);
            return Ok(UnitPublishOutcome::KeptExisting);
        }
        let published = match product.mapped {
            Some(mapped) => {
                self.publish_mapped_output(compile_rip, &compiled, mapped.code_start, mapped.owner)?
            }
            None => self.publish_output(compile_rip, &compiled)?,
        };
        let primary_block = published.unit.primary_block();
        let primary_entry_addr = primary_block.entry_addr();
        let guest_code = pending_artifact
            .as_ref()
            .and_then(|pending| self.collect_guest_code(&source, pending.image, &compiled));
        self.backend
            .on_code_published_layout(&mut compiled, primary_block.layout());
        let Some((publish_result, _retired_units)) = self.cache.publish_unit_with_generation(
            domain,
            published
                .unit
                .with_entry_validation(code_validation == CodeValidation::Entry),
            cache_generation,
            |unit| self.retire_cached_unit(unit),
            |unit| {
                if let Some(ref tracker) = self.smc_tracker {
                    tracker.register_block(
                        &self.frontend,
                        primary_block.entry_addr(),
                        &*unit.covered_ranges(),
                    );
                }
            },
        ) else {
            self.backend.on_block_invalidated(primary_block);
            Cross86Telemetry.increment(&Cross86Telemetry.compile_invalidated);
            return Ok(UnitPublishOutcome::Invalidated);
        };
        if !publish_result.inserted {
            self.backend.on_block_invalidated(primary_block);
            Cross86Telemetry.increment(&Cross86Telemetry.compile_kept_existing);
            return Ok(UnitPublishOutcome::KeptExisting);
        }

        self.finish_published_output(compiled, pending_artifact, guest_code, primary_entry_addr);
        Cross86Telemetry.increment(&Cross86Telemetry.compile_inserted);
        Ok(UnitPublishOutcome::Inserted {
            primary_block,
            stamp: publish_result.stamp,
        })
    }
}
