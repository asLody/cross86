use alloc::sync::{Arc, Weak};
use alloc::vec::Vec;

use crate::artifact_cache::ArtifactCache;
use crate::backend::{
    Backend, CacheDomain, CompileRequest, Frontend, GuestMode, TranslationContext,
};
use crate::block::{BlockBudget, CompiledBlock, ExitRecord};
use crate::cache::{BlockCache, CacheKey, CacheStamp, CachedEntrypoint, EntryCompilePressure};
use crate::callret::{CallRetStack, CallRetStackHandle};
use crate::code_heap::{CodeHeap, CodeHeapError};
use crate::context::GuestContext;
use crate::fault::SynchronousFault;
use crate::helpers::HelperTable;
use crate::ret_cache::ReturnTargetCache;
use crate::smc::{PendingCodeWrite, SmcTracker};
use crate::sync::SpinMutex;
use core::fmt;

mod compile;
mod config;
mod execute;
mod invalidation;
mod link;

#[cfg(test)]
use compile::CompilationSource;
use compile::UnitPublishOutcome;
pub use config::EngineConfig;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct SmcFaultResult {
    pub(crate) invalidated: usize,
}

impl SmcFaultResult {
    #[must_use]
    pub const fn invalidated(self) -> usize {
        self.invalidated
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ResolveStrategy {
    ExactResume,
    DirectLinkTarget,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BlockOrigin {
    Cached(CachedEntrypoint),
    Compiled(CompiledBlock),
}

impl BlockOrigin {
    #[must_use]
    #[inline]
    pub const fn into_block(self) -> CompiledBlock {
        match self {
            Self::Cached(entry) => entry.block,
            Self::Compiled(block) => block,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct ResolvedBlock {
    origin: BlockOrigin,
    stamp: Option<CacheStamp>,
}

impl ResolvedBlock {
    #[must_use]
    #[inline]
    const fn cached(entry: CachedEntrypoint, stamp: CacheStamp) -> Self {
        Self {
            origin: BlockOrigin::Cached(entry),
            stamp: Some(stamp),
        }
    }

    #[must_use]
    #[inline]
    const fn compiled(block: CompiledBlock, stamp: CacheStamp) -> Self {
        Self {
            origin: BlockOrigin::Compiled(block),
            stamp: Some(stamp),
        }
    }

    #[must_use]
    #[inline]
    const fn unstamped(origin: BlockOrigin) -> Self {
        Self {
            origin,
            stamp: None,
        }
    }

    #[must_use]
    #[inline]
    const fn into_block(self) -> CompiledBlock {
        self.origin.into_block()
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ExecutionResult {
    pub block_origin: BlockOrigin,
    pub block: CompiledBlock,
    pub host_exit_raw: u64,
    pub exit_record: ExitRecord,
    pub synchronous_fault: Option<SynchronousFault>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct PreparedExecution {
    block_origin: BlockOrigin,
    block: CompiledBlock,
}

impl PreparedExecution {
    #[must_use]
    #[inline]
    pub const fn entry_addr(self) -> u64 {
        self.block.entry_addr()
    }

    /// Host entry that assumes live ARM64EC ABI registers.
    ///
    /// This is the cache/chained body, not the dispatcher that reloads
    /// `GuestContext`. Native-to-x64 callback entry uses it to keep the
    /// incoming argument registers live.
    #[must_use]
    #[inline]
    pub fn cache_entry_addr(self) -> Option<u64> {
        if !self.block.cache_entry_valid
            || !self
                .block
                .contains_host_offset(self.block.cache_entry_offset)
        {
            return None;
        }
        let addr = self.block.cache_entry_addr();
        (addr & 3 == 0).then_some(addr)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EngineError<E> {
    InvalidBlockRange,
    Backend(E),
    CodeHeapPublish(CodeHeapError),
    HostExitProtocolViolation {
        raw: u64,
    },
    MissingExitRecord {
        guest_start: u64,
        guest_end: u64,
        entry: u64,
        context_rip: u64,
        host_exit_raw: u64,
        record: ExitRecord,
        code: [u8; 32],
        code_len: u8,
    },
    InvalidExitTag {
        raw: u8,
    },
    MissingSynchronousFault,
    UntrackedCodeChange {
        guest_rip: u64,
    },
}

impl<E> fmt::Display for EngineError<E>
where
    E: fmt::Display,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBlockRange => write!(f, "invalid compiled block range"),
            Self::Backend(error) => write!(f, "backend error: {error}"),
            Self::CodeHeapPublish(error) => write!(f, "code heap publish failed: {error:?}"),
            Self::HostExitProtocolViolation { raw } => {
                write!(f, "host exit protocol violation: raw={raw:#x}")
            }
            Self::MissingExitRecord {
                guest_start,
                guest_end,
                entry,
                context_rip,
                host_exit_raw,
                record,
                code,
                code_len,
            } => {
                write!(
                    f,
                    "missing exit record: guest={guest_start:#x}..{guest_end:#x} \
                     entry={entry:#x} context_rip={context_rip:#x} \
                     host_exit={host_exit_raw:#x} record={record:?} code="
                )?;
                for byte in &code[..usize::from(*code_len)] {
                    write!(f, "{byte:02x}")?;
                }
                Ok(())
            }
            Self::InvalidExitTag { raw } => write!(f, "invalid exit tag: raw={raw:#x}"),
            Self::MissingSynchronousFault => write!(f, "missing synchronous fault payload"),
            Self::UntrackedCodeChange { guest_rip } => {
                write!(
                    f,
                    "code validation failed at untracked address {guest_rip:#x}"
                )
            }
        }
    }
}

#[derive(Debug)]
pub struct Engine<B, F> {
    cache: BlockCache,
    code_heap: CodeHeap,
    shared_code_entry: u64,
    backend: B,
    frontend: F,
    config: EngineConfig,
    smc_tracker: Option<SpinMutex<SmcTracker>>,
    reusable_code: SpinMutex<invalidation::ReusableCode>,
    ret_caches: SpinMutex<Vec<Weak<ReturnTargetCache>>>,
    callret_stacks: SpinMutex<Vec<CallRetStackHandle>>,
    helpers: HelperTable,
    artifact_cache: Option<Arc<dyn ArtifactCache>>,
}

#[derive(Debug)]
pub struct EngineThread<'a, B, F, T> {
    engine: &'a Engine<B, F>,
    frontend_thread: T,
    ret_cache: Arc<ReturnTargetCache>,
    callret_stack: CallRetStack,
    callret_stack_ptr: u64,
    translation_context: TranslationContext,
    pending_code_write: PendingCodeWrite,
}

impl<B, F> Engine<B, F> {
    #[must_use]
    #[inline]
    pub fn new(backend: B, frontend: F, config: EngineConfig, code_heap: CodeHeap) -> Self
    where
        B: Backend,
    {
        let shared_code_entry = if backend.shared_code().is_empty() {
            0
        } else {
            code_heap
                .publish(backend.shared_code())
                .unwrap_or_else(|error| panic!("failed to publish backend shared code: {error:?}"))
                .entry
                .get()
        };
        let smc_tracker = config
            .smc_platform
            .map(|p| SpinMutex::new(SmcTracker::new(p)));
        Self {
            cache: BlockCache::new(config.cache),
            code_heap,
            shared_code_entry,
            backend,
            frontend,
            config,
            smc_tracker,
            reusable_code: SpinMutex::new(invalidation::ReusableCode::default()),
            ret_caches: SpinMutex::new(Vec::new()),
            callret_stacks: SpinMutex::new(Vec::new()),
            helpers: HelperTable::default(),
            artifact_cache: None,
        }
    }

    #[must_use]
    pub fn with_artifact_cache(mut self, cache: Arc<dyn ArtifactCache>) -> Self {
        self.artifact_cache = Some(cache);
        self
    }

    pub fn publish_auxiliary_code(&self, words: &[u32]) -> Result<u64, CodeHeapError> {
        let entry = self.code_heap.publish(words)?;
        Ok(entry.entry.get())
    }

    #[inline]
    pub fn set_cpuid_helper(&mut self, helper: unsafe extern "C" fn(*mut GuestContext, u64)) {
        self.helpers.cpuid = helper;
    }

    #[inline]
    pub fn set_environment_call_handler(
        &mut self,
        helper: unsafe extern "C" fn(*mut GuestContext, u64),
    ) {
        self.helpers.environment_call = helper;
    }

    #[must_use]
    #[inline]
    pub fn cpuid_helper_addr(&self) -> usize {
        self.helpers.cpuid as usize
    }

    #[must_use]
    #[inline]
    pub const fn config(&self) -> &EngineConfig {
        &self.config
    }

    #[must_use]
    pub fn is_cached(&self, guest_rip: u64) -> bool {
        self.cache
            .lookup(CacheKey {
                guest_rip,
                domain: self.config.domain,
            })
            .is_some()
    }

    #[must_use]
    #[inline]
    pub fn new_thread<T>(&self, frontend_thread: T) -> EngineThread<'_, B, F, T> {
        self.new_thread_with_callret(frontend_thread, CallRetStack::heap())
    }

    #[must_use]
    #[inline]
    pub fn new_thread_with_callret<T>(
        &self,
        frontend_thread: T,
        callret_stack: CallRetStack,
    ) -> EngineThread<'_, B, F, T> {
        let callret_stack_ptr = callret_stack.initial_pointer();
        self.register_callret_stack(&callret_stack);
        let ret_cache = ReturnTargetCache::new_shared();
        self.register_ret_cache(&ret_cache);
        EngineThread {
            engine: self,
            frontend_thread,
            ret_cache,
            callret_stack,
            callret_stack_ptr,
            translation_context: TranslationContext::BASELINE,
            pending_code_write: PendingCodeWrite::default(),
        }
    }

    #[inline]
    fn register_ret_cache(&self, cache: &Arc<ReturnTargetCache>) {
        self.ret_caches.lock().push(Arc::downgrade(cache));
    }

    fn live_ret_caches(&self) -> Vec<Arc<ReturnTargetCache>> {
        let mut live = Vec::new();
        self.ret_caches.lock().retain(|cache| {
            if let Some(cache) = cache.upgrade() {
                live.push(cache);
                true
            } else {
                false
            }
        });
        live
    }

    #[inline]
    fn invalidate_ret_cache_entry(&self, guest_rip: u64) {
        for cache in self.live_ret_caches() {
            cache.invalidate(guest_rip);
        }
    }

    #[inline]
    fn clear_ret_caches(&self) {
        for cache in self.live_ret_caches() {
            cache.clear();
        }
    }

    #[inline]
    fn register_callret_stack(&self, stack: &CallRetStack) {
        self.callret_stacks.lock().push(stack.invalidation_handle());
    }

    #[inline]
    fn invalidate_callret_stacks(&self) {
        self.callret_stacks
            .lock()
            .retain(|stack| stack.invalidate());
    }
}

impl<B: Backend, F> Engine<B, F> {
    #[must_use]
    #[inline]
    fn effective_guest_mode(&self, request: CompileRequest) -> GuestMode {
        if self.config.domain.guest_mode == GuestMode::X86_64 {
            request.guest_mode
        } else {
            self.config.domain.guest_mode
        }
    }

    #[must_use]
    #[inline]
    fn domain_for_guest_mode(&self, guest_mode: GuestMode) -> CacheDomain {
        CacheDomain {
            guest_mode,
            ..self.config.domain
        }
    }

    #[must_use]
    #[inline]
    fn domain_for_context(
        &self,
        guest_mode: GuestMode,
        context: TranslationContext,
    ) -> CacheDomain {
        let mut domain = self.domain_for_guest_mode(guest_mode);
        domain.backend_profile ^= context.value().wrapping_mul(0x9e37_79b9_7f4a_7c15);
        domain
    }

    #[must_use]
    #[inline]
    fn key_for_request(&self, request: CompileRequest) -> CacheKey {
        CacheKey {
            guest_rip: request.guest_rip,
            domain: self.domain_for_guest_mode(self.effective_guest_mode(request)),
        }
    }

    #[must_use]
    #[inline]
    fn budget_request(&self, request: CompileRequest, budget: BlockBudget) -> CompileRequest {
        let guest_mode = self.effective_guest_mode(request);
        request.with_budget(budget).with_guest_mode(guest_mode)
    }
}

const OVERLAPPING_ENTRY_BUDGET: BlockBudget = BlockBudget {
    instruction_limit: 16,
    block_limit: 4,
};
const FRAGMENTED_ENTRY_BUDGET: BlockBudget = BlockBudget {
    instruction_limit: 64,
    block_limit: 16,
};
const LARGE_EXECUTABLE_ENTRY_BUDGET: BlockBudget = BlockBudget {
    instruction_limit: 8,
    block_limit: 2,
};
const LARGE_EXECUTABLE_MIN_BYTES: u64 = 256 * 1024 * 1024;
const FRAGMENTED_PAGE_ROOT_LIMIT: usize = 4;
const LARGE_EXECUTABLE_INTERIOR_PAGE_LIMIT: usize = 16;

#[must_use]
const fn overlapping_entry_budget(budget: BlockBudget) -> BlockBudget {
    bounded_entry_budget(budget, OVERLAPPING_ENTRY_BUDGET)
}

#[must_use]
const fn bounded_entry_budget(budget: BlockBudget, bound: BlockBudget) -> BlockBudget {
    BlockBudget {
        instruction_limit: if budget.instruction_limit < bound.instruction_limit {
            budget.instruction_limit
        } else {
            bound.instruction_limit
        },
        block_limit: if budget.block_limit < bound.block_limit {
            budget.block_limit
        } else {
            bound.block_limit
        },
    }
}

impl<B, F> Engine<B, F>
where
    B: Backend,
    F: Frontend,
{
    pub fn resolve_block(
        &self,
        request: CompileRequest,
    ) -> Result<BlockOrigin, EngineError<B::Error>> {
        let key = self.key_for_request(request);
        let budget = self.config.block_budget;
        self.resolve_block_for_budget(
            request,
            key,
            TranslationContext::BASELINE,
            budget,
            ResolveStrategy::ExactResume,
        )
        .map(|resolved| resolved.origin)
    }

    fn resolve_block_for_budget(
        &self,
        request: CompileRequest,
        key: CacheKey,
        context: TranslationContext,
        budget: BlockBudget,
        strategy: ResolveStrategy,
    ) -> Result<ResolvedBlock, EngineError<B::Error>> {
        loop {
            let cache_generation = self.cache.generation();
            let compile_sequence = self.cache.compile_sequence(key);

            // Shards protect each lookup and the generation rejects an invalidation
            // spanning it. Execution and link publication perform their own guarded
            // revalidation, so resolution does not join the contended global readers.
            let (cached_entry, cache_stamp) = match strategy {
                ResolveStrategy::ExactResume => self.cache.lookup_stamped(key),
                ResolveStrategy::DirectLinkTarget => {
                    self.cache.lookup_direct_link_target_stamped(key)
                }
            };
            if self.cache.generation() != cache_generation {
                continue;
            }
            if let Some(entry) = cached_entry {
                return Ok(ResolvedBlock::cached(entry, cache_stamp));
            }

            let _compile_guard = self.cache.compile_guard(key);

            // A competing resolver may have published this key while this
            // thread waited for the compile gate. Invalidation may also have
            // advanced the generation, in which case the miss must restart.
            if self.cache.generation() != cache_generation {
                continue;
            }
            if self.cache.compile_sequence(key) != compile_sequence {
                let (cached_entry, cache_stamp) = match strategy {
                    ResolveStrategy::ExactResume => self.cache.lookup_stamped(key),
                    ResolveStrategy::DirectLinkTarget => {
                        self.cache.lookup_direct_link_target_stamped(key)
                    }
                };
                if self.cache.generation() != cache_generation {
                    continue;
                }
                if let Some(entry) = cached_entry {
                    return Ok(ResolvedBlock::cached(entry, cache_stamp));
                }
            }

            self.enforce_cache_capacity();
            if self.cache.generation() != cache_generation {
                continue;
            }

            let code_validation =
                self.smc_tracker
                    .as_ref()
                    .map_or(crate::backend::CodeValidation::None, |tracker| {
                        let frontend_requires_validation =
                            self.frontend.requires_code_validation(request.guest_rip);
                        let mut tracker = tracker.lock();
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
                            crate::backend::CodeValidation::Entry
                        } else {
                            crate::backend::CodeValidation::None
                        }
                    });
            self.reuse_smc_code(key, code_validation);

            let (cached_entry, cache_stamp) = match strategy {
                ResolveStrategy::ExactResume => self.cache.lookup_stamped(key),
                ResolveStrategy::DirectLinkTarget => {
                    self.cache.lookup_direct_link_target_stamped(key)
                }
            };
            if self.cache.generation() != cache_generation {
                continue;
            }
            if let Some(entry) = cached_entry {
                return Ok(ResolvedBlock::cached(entry, cache_stamp));
            }
            let large_executable_range = self
                .config
                .large_executable_entry_budget
                .then(|| self.frontend.static_executable_range(request.guest_rip))
                .flatten()
                .filter(|range| {
                    range.end.saturating_sub(range.start) >= LARGE_EXECUTABLE_MIN_BYTES
                });
            let scattered_interior = large_executable_range.is_some_and(|range| {
                self.cache
                    .scattered_interior_region::<LARGE_EXECUTABLE_INTERIOR_PAGE_LIMIT>(
                        key.domain,
                        range,
                        request.guest_rip,
                    )
            });
            let entry_pressure = if scattered_interior {
                EntryCompilePressure::None
            } else {
                self.cache
                    .entry_compile_pressure::<FRAGMENTED_PAGE_ROOT_LIMIT>(
                        key.domain,
                        request.guest_rip,
                    )
            };
            if !scattered_interior
                && entry_pressure == EntryCompilePressure::Overlap
                && let Some(range) = large_executable_range
            {
                self.cache
                    .record_interior_page(key.domain, range, request.guest_rip);
            }
            if self.cache.generation() != cache_generation {
                continue;
            }

            let compile_budget = if scattered_interior {
                bounded_entry_budget(budget, LARGE_EXECUTABLE_ENTRY_BUDGET)
            } else {
                match entry_pressure {
                    EntryCompilePressure::None => budget,
                    EntryCompilePressure::Overlap => overlapping_entry_budget(budget),
                    EntryCompilePressure::Fragmented => {
                        bounded_entry_budget(budget, FRAGMENTED_ENTRY_BUDGET)
                    }
                }
            };

            let outcome = self.compile_and_publish_unit(
                request.guest_rip,
                key.domain.guest_mode,
                context,
                compile_budget,
                code_validation,
                cache_generation,
            )?;
            match outcome {
                UnitPublishOutcome::Invalidated => continue,
                UnitPublishOutcome::KeptExisting { existing_primary } => {
                    let (entry, cache_stamp) = match strategy {
                        ResolveStrategy::ExactResume => self.cache.lookup_stamped(key),
                        ResolveStrategy::DirectLinkTarget => {
                            self.cache.lookup_direct_link_target_stamped(key)
                        }
                    };
                    if let Some(entry) = entry {
                        return Ok(ResolvedBlock::cached(entry, cache_stamp));
                    }
                    return Ok(ResolvedBlock::unstamped(BlockOrigin::Cached(
                        CachedEntrypoint {
                            block: existing_primary,
                            unit_guest_start: existing_primary.guest_start,
                        },
                    )));
                }
                UnitPublishOutcome::Inserted {
                    primary_block,
                    stamp,
                } => {
                    return Ok(ResolvedBlock::compiled(primary_block, stamp));
                }
            }
        }
    }

    fn enforce_cache_capacity(&self) {
        let Some(max_cached_units) = self.config.max_cached_units else {
            return;
        };
        let unit_count = self.cache.unit_count();
        if max_cached_units == 0 || unit_count < max_cached_units {
            return;
        }

        // Keep enough headroom that concurrent resolvers do not contend on an
        // eviction for every publication, without discarding the whole cache.
        let batch = (max_cached_units / 16).max(1);
        let target = max_cached_units.saturating_sub(batch);
        let removed = self
            .cache
            .evict_oldest_to_with(target, |unit| self.retire_cached_unit(&unit));
        if removed != 0 {
            self.invalidate_callret_stacks();
        }
    }
}

#[cfg(test)]
mod tests;
