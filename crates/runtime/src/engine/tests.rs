use crate::block::{CodeRange, CodeVersion};
extern crate std;

use crate::backend::Compiler;

use super::*;
use crate::artifact_cache::{ArtifactAcquire, ArtifactCache, ArtifactLease, MappedArtifact};
use crate::backend::{
    Backend, CodeImage, CodeImageId, CodeSource, CompileOutput, EntrypointTemplate, EnvironmentId,
    ExecutableRange, Frontend, FrontendMemoryError, FrontendThread, GuestMode, MemoryPerms,
};
#[cfg(target_arch = "x86_64")]
use crate::block::{ExitRecord, ExitTag, encode_host_exit};
use crate::callret::{CallRetEntry, CallRetStack, CallRetStackLayout, CallRetStackStorage};
use crate::code_heap::{CodeHeap, CodeHeapConfig, CodeHeapPlatform};
use crate::code_owner::{MappedCode, MappedCodeOwner, MappedCodeOwnership};
use crate::context::GuestContext;
#[cfg(target_arch = "x86_64")]
use crate::context::{Gpr, SEGMENT_BASE_DIRTY_FS, SEGMENT_BASE_DIRTY_GS};
#[cfg(target_arch = "x86_64")]
use crate::fault::{SynchronousFault, TrapVector};
use crate::memory::GuestRange;
use crate::smc::{SmcPageProtection, SmcPlatform};
use alloc::{boxed::Box, vec};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::vec::Vec;

fn test_platform() -> CodeHeapPlatform {
    CodeHeapPlatform {
        page_size: || 4096,
        map_exec_region: |size_bytes| {
            use alloc::alloc::{Layout, alloc_zeroed};
            let Some(layout) = Layout::from_size_align(size_bytes, 4096).ok() else {
                return None;
            };
            let ptr = unsafe {
                // SAFETY: layout has non-zero size.
                alloc_zeroed(layout)
            };
            if ptr.is_null() {
                None
            } else {
                Some(ptr as usize)
            }
        },
        commit_exec_range: |_, _| true,
        unmap_exec_region: |base_addr, size_bytes| {
            use alloc::alloc::{Layout, dealloc};
            let Some(layout) = Layout::from_size_align(size_bytes, 4096).ok() else {
                return false;
            };
            unsafe {
                // SAFETY: pointer came from alloc with the same layout.
                dealloc(base_addr as *mut u8, layout);
            }
            true
        },
        protect_guard_page: |_addr, _len| {},
        begin_write_window: || {},
        end_write_window: || {},
        sync_instruction_visibility: |_addr, _len| {},
    }
}

fn test_code_heap() -> CodeHeap {
    CodeHeap::new(CodeHeapConfig::default(), test_platform())
}

#[cfg(target_arch = "x86_64")]
fn test_exec_code_heap() -> CodeHeap {
    CodeHeap::new(CodeHeapConfig::default(), crate::platform::native_platform())
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum MockError {
    Empty,
}

#[derive(Copy, Clone, Debug, Default)]
struct TestFrontend;

impl CodeSource for TestFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        Ok(ExecutableRange {
            start: guest_rip,
            end: guest_rip.wrapping_add(4096),
        })
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            // SAFETY: tests pass pointers to valid static/local code bytes.
            core::ptr::copy_nonoverlapping(guest_rip as *const u8, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }
}

impl Frontend for TestFrontend {}

impl FrontendThread for TestFrontend {}

#[derive(Clone, Debug)]
struct LargeRangeFrontend {
    start: u64,
    end: u64,
    range_queries: Arc<AtomicUsize>,
}

impl CodeSource for LargeRangeFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        if (self.start..self.end).contains(&guest_rip) {
            Ok(ExecutableRange {
                start: self.start,
                end: self.end,
            })
        } else {
            Err(FrontendMemoryError::Unmapped)
        }
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        TestFrontend.read_code(guest_rip, dst)
    }

    fn supplies_static_executable_ranges(&self) -> bool {
        true
    }

    fn static_executable_range(&self, guest_address: u64) -> Option<ExecutableRange> {
        self.range_queries.fetch_add(1, Ordering::Relaxed);
        self.query_executable_range(guest_address).ok()
    }
}

impl Frontend for LargeRangeFrontend {}

impl FrontendThread for LargeRangeFrontend {}

#[derive(Debug)]
struct TestMappedOwner {
    words: Box<[u32]>,
}

unsafe impl MappedCodeOwner for TestMappedOwner {
    fn base(&self) -> core::num::NonZeroU64 {
        core::num::NonZeroU64::new(self.words.as_ptr() as u64)
            .unwrap_or_else(|| unreachable!("heap address is non-zero"))
    }

    fn len(&self) -> usize {
        size_of_val(self.words.as_ref())
    }
}

#[derive(Debug)]
struct CountingCallRetStack {
    invalidations: Arc<AtomicUsize>,
}

impl CallRetStackStorage for CountingCallRetStack {
    fn layout(&self) -> CallRetStackLayout {
        CallRetStackLayout {
            base: 0x1000,
            end: 0x1010,
            guard_start: 0,
        }
    }

    fn invalidate(&self) {
        self.invalidations.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Debug, Default)]
struct CountingRangeFrontend {
    query_calls: AtomicUsize,
}

impl CodeSource for CountingRangeFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        self.query_calls.fetch_add(1, Ordering::Relaxed);
        let start = guest_rip & !0xfff;
        Ok(ExecutableRange {
            start,
            end: start + 0x1000,
        })
    }

    fn read_code(&self, _guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        dst.fill(0x90);
        Ok(())
    }
}

impl Frontend for CountingRangeFrontend {}

impl FrontendThread for CountingRangeFrontend {}

#[derive(Copy, Clone, Debug, Default)]
struct WritableFrontend;

impl CodeSource for WritableFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        TestFrontend.query_executable_range(guest_rip)
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        TestFrontend.read_code(guest_rip, dst)
    }
}

impl Frontend for WritableFrontend {
    fn query_memory_perms(&self, _guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        Ok(MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC)
    }
}

impl FrontendThread for WritableFrontend {}

#[derive(Copy, Clone, Debug, Default)]
struct EntryValidatedWritableFrontend;

impl CodeSource for EntryValidatedWritableFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        TestFrontend.query_executable_range(guest_rip)
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        TestFrontend.read_code(guest_rip, dst)
    }
}

impl Frontend for EntryValidatedWritableFrontend {
    fn query_memory_perms(&self, _guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        Ok(MemoryPerms::READ | MemoryPerms::WRITE | MemoryPerms::EXEC)
    }

    fn requires_code_validation(&self, _guest_rip: u64) -> bool {
        true
    }
}

impl FrontendThread for EntryValidatedWritableFrontend {}

#[derive(Copy, Clone, Debug, Default)]
struct ReadOnlyFrontend;

impl CodeSource for ReadOnlyFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        TestFrontend.query_executable_range(guest_rip)
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        TestFrontend.read_code(guest_rip, dst)
    }
}

impl Frontend for ReadOnlyFrontend {
    fn query_memory_perms(&self, _guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        Ok(MemoryPerms::READ | MemoryPerms::EXEC)
    }
}

impl FrontendThread for ReadOnlyFrontend {}

#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone, Debug)]
struct SegmentBaseFrontend {
    fs_bias: u64,
    gs_bias: u64,
}

#[cfg(target_arch = "x86_64")]
impl CodeSource for SegmentBaseFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        TestFrontend.query_executable_range(guest_rip)
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        TestFrontend.read_code(guest_rip, dst)
    }
}

#[cfg(target_arch = "x86_64")]
impl Frontend for SegmentBaseFrontend {}

#[cfg(target_arch = "x86_64")]
impl FrontendThread for SegmentBaseFrontend {
    fn refresh_segment_bases(&self, guest_context: &mut GuestContext, dirty_mask: u8) -> u8 {
        let mut handled = 0;
        if dirty_mask & SEGMENT_BASE_DIRTY_FS != 0 {
            guest_context.fs_base = self.fs_bias | guest_context.fs as u64;
            handled |= SEGMENT_BASE_DIRTY_FS;
        }
        if dirty_mask & SEGMENT_BASE_DIRTY_GS != 0 {
            guest_context.gs_base = self.gs_bias | guest_context.gs as u64;
            handled |= SEGMENT_BASE_DIRTY_GS;
        }
        handled
    }
}

#[derive(Clone, Debug)]
struct MockOutput {
    code_version: Option<CodeVersion>,
    code_words: Vec<u32>,
    guest_start: u64,
    guest_end: u64,
    instruction_count: u16,
    cut_at_budget: bool,
    entrypoints: Vec<EntrypointTemplate>,
    covered_ranges: Vec<GuestRange>,
}

impl CompileOutput for MockOutput {
    fn code_version(&self) -> Option<&CodeVersion> {
        self.code_version.as_ref()
    }

    #[inline]
    fn code_words(&self) -> &[u32] {
        &self.code_words
    }

    #[inline]
    fn guest_start(&self) -> u64 {
        self.guest_start
    }

    #[inline]
    fn guest_end(&self) -> u64 {
        self.guest_end
    }

    #[inline]
    fn instruction_count(&self) -> u16 {
        self.instruction_count
    }

    #[inline]
    fn cut_at_budget(&self) -> bool {
        self.cut_at_budget
    }

    #[inline]
    fn entrypoints(&self) -> &[EntrypointTemplate] {
        &self.entrypoints
    }

    #[inline]
    fn covered_ranges(&self) -> &[GuestRange] {
        &self.covered_ranges
    }
}

#[derive(Debug, Default)]
struct MockBackend {
    compile_calls: AtomicU32,
    compile_context: AtomicU64,
}

impl Compiler for MockBackend {
    type Error = MockError;
    type Output = MockOutput;

    fn compile(
        &self,
        request: CompileRequest,
        frontend: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        let mut code = [0_u8; 2];
        frontend
            .read_code(request.guest_rip, &mut code)
            .map_err(|_| MockError::Empty)?;

        let _ = self.compile_calls.fetch_add(1, Ordering::Relaxed);
        Ok(MockOutput {
            code_version: Some(CodeVersion::new(Box::new([CodeRange::new(
                request.guest_rip,
                Box::new(code),
            )]))),
            code_words: vec![0xD503_201F, 0xD65F_03C0],
            guest_start: request.guest_rip,
            guest_end: request.guest_rip + 2,
            instruction_count: 1,
            cut_at_budget: false,
            entrypoints: vec![EntrypointTemplate::primary_direct(
                request.guest_rip,
                0,
                0,
                0,
            )],
            covered_ranges: vec![GuestRange {
                start: request.guest_rip,
                end: request.guest_rip + 2,
            }],
        })
    }

    fn compile_in(
        &self,
        request: CompileRequest,
        frontend: &dyn CodeSource,
        context: TranslationContext,
    ) -> Result<Self::Output, Self::Error> {
        self.compile_context
            .store(context.value(), Ordering::Relaxed);
        self.compile(request, frontend)
    }

    fn context(&self, guest_context: &GuestContext) -> TranslationContext {
        TranslationContext::new(guest_context.mxcsr as u64)
    }
}

static ARTIFACT_CODE: [u8; 2] = [0x90, 0xc3];

#[derive(Copy, Clone, Debug)]
struct ArtifactFrontend {
    portable_artifacts: bool,
    guest_profile: Option<u64>,
    image_covers_source: bool,
}

impl CodeSource for ArtifactFrontend {
    fn query_executable_range(
        &self,
        _guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let base = ARTIFACT_CODE.as_ptr() as u64;
        Ok(ExecutableRange {
            start: base,
            end: base + ARTIFACT_CODE.len() as u64,
        })
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        TestFrontend.read_code(guest_rip, dst)
    }

    fn code_image(&self, guest_address: u64) -> Option<CodeImage> {
        let base = ARTIFACT_CODE.as_ptr() as u64;
        let image = CodeImage::new(
            CodeImageId::new([0x5a; CodeImageId::LEN]),
            base,
            base + ARTIFACT_CODE.len() as u64,
        )?;
        image.contains(guest_address).then_some(image)
    }

    fn cache_guest_profile(&self, _image: CodeImage) -> Option<u64> {
        self.guest_profile
    }

    fn cache_image_covers_source(&self, _image: CodeImage) -> bool {
        self.image_covers_source
    }

    fn cache_artifact_ranges_are_portable(
        &self,
        _image: CodeImage,
        _ranges: &[GuestRange],
    ) -> bool {
        self.portable_artifacts
    }
}

impl Frontend for ArtifactFrontend {}

fn verified_artifact(guest_code: &[u8]) -> Vec<u8> {
    code_cache::VerifiedArtifact {
        guest_code: vec![code_cache::GuestCodeRange {
            rva: 0,
            bytes: guest_code.to_vec(),
        }],
        backend: b"portable-artifact".to_vec(),
    }
    .encode()
    .unwrap_or_else(|error| panic!("test artifact encode failed: {error}"))
}

fn verified_artifact_without_source() -> Vec<u8> {
    code_cache::VerifiedArtifact {
        guest_code: Vec::new(),
        backend: b"portable-artifact".to_vec(),
    }
    .encode()
    .unwrap_or_else(|error| panic!("test artifact encode failed: {error}"))
}

#[derive(Debug, Default)]
struct ArtifactState {
    compact_compiles: AtomicU32,
    cacheable_compiles: AtomicU32,
    decoded_hits: AtomicU32,
    local_publications: AtomicU32,
    remote_publications: AtomicU32,
    aborted_leases: AtomicU32,
    remote_after_local: AtomicBool,
    invalid_output: AtomicBool,
    published_bytes: Mutex<Vec<u8>>,
    rejected_artifacts: Mutex<Vec<(code_cache::ArtifactKey, code_cache::Digest)>>,
}

#[derive(Clone, Debug)]
struct ArtifactBackend {
    state: Arc<ArtifactState>,
}

impl ArtifactBackend {
    fn output(&self, guest_start: u64) -> MockOutput {
        let guest_end = if self.state.invalid_output.load(Ordering::Relaxed) {
            guest_start
        } else {
            guest_start + ARTIFACT_CODE.len() as u64
        };
        MockOutput {
            code_version: None,
            code_words: vec![0xD503_201F, 0xD65F_03C0],
            guest_start,
            guest_end,
            instruction_count: 1,
            cut_at_budget: false,
            entrypoints: vec![EntrypointTemplate::primary_direct(guest_start, 0, 0, 0)],
            covered_ranges: vec![GuestRange {
                start: guest_start,
                end: guest_start + ARTIFACT_CODE.len() as u64,
            }],
        }
    }
}

impl Compiler for ArtifactBackend {
    type Error = MockError;
    type Output = MockOutput;

    fn compile(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        let mut code = [0_u8; ARTIFACT_CODE.len()];
        source
            .read_code(request.guest_rip, &mut code)
            .map_err(|_| MockError::Empty)?;
        self.state.compact_compiles.fetch_add(1, Ordering::Relaxed);
        Ok(self.output(request.guest_rip))
    }

    fn compile_cacheable_in(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
        _context: TranslationContext,
        _requirements: crate::artifact_cache::ArtifactRequirements,
    ) -> Result<Self::Output, Self::Error> {
        let mut code = [0_u8; ARTIFACT_CODE.len()];
        source
            .read_code(request.guest_rip, &mut code)
            .map_err(|_| MockError::Empty)?;
        self.state
            .cacheable_compiles
            .fetch_add(1, Ordering::Relaxed);
        Ok(self.output(request.guest_rip))
    }

    fn cache_namespace(
        &self,
        _guest_mode: GuestMode,
        _context: TranslationContext,
    ) -> Option<code_cache::ArtifactNamespace> {
        Some(code_cache::ArtifactNamespace {
            engine_build: code_cache::Digest::hash(b"test-build"),
            backend_abi: code_cache::Digest::hash(b"test-abi"),
            translation_profile: code_cache::Digest::hash(b"test-profile"),
            required_host_features: 0,
            guest_mode: code_cache::GuestMode::X86_64,
        })
    }

    fn export_cache_artifact(
        &self,
        output: &Self::Output,
        _image: CodeImage,
        guest_code: &[code_cache::GuestCodeRange],
    ) -> Option<code_cache::PortableArtifact> {
        let artifact = code_cache::PortableArtifact {
            backend: code_cache::Aarch64Artifact {
                code_words: output.code_words.clone(),
                relocations: Vec::new(),
                metadata: b"portable-artifact".to_vec(),
            },
            guest_code: guest_code.to_vec(),
        };
        artifact.transport_len()?;
        Some(artifact)
    }

    fn decode_cache_artifact(&self, artifact: &[u8], image: CodeImage) -> Option<Self::Output> {
        if artifact != b"portable-artifact" {
            return None;
        }
        self.state.decoded_hits.fetch_add(1, Ordering::Relaxed);
        Some(self.output(image.base))
    }

    fn decode_mapped_cache_artifact(
        &self,
        code: MappedCode,
        metadata: &[u8],
        image: CodeImage,
    ) -> Option<Self::Output> {
        if code.words() != [0xD503_201F, 0xD65F_03C0] || metadata != b"portable-artifact" {
            return None;
        }
        self.state.decoded_hits.fetch_add(1, Ordering::Relaxed);
        Some(self.output(image.base))
    }
}

impl Backend for ArtifactBackend {
    fn on_block_published(&self, _output: Self::Output, _entry_addr: u64) {
        self.state
            .local_publications
            .fetch_add(1, Ordering::Release);
    }
}

#[derive(Clone, Debug)]
enum ArtifactCacheMode {
    Hit(Vec<u8>),
    Mapped(Arc<TestMappedOwner>),
    MappedLocal(Arc<TestMappedOwner>),
    MappedWithoutSource(Arc<TestMappedOwner>),
    Lease,
    LeaseWithMinimum(usize),
    Unavailable,
}

#[derive(Debug)]
struct TestMappedArtifact {
    owner: Arc<TestMappedOwner>,
    ownership: MappedCodeOwnership,
    execute_in_place: bool,
    include_guest_code: bool,
}

impl TestMappedArtifact {
    fn new(owner: Arc<TestMappedOwner>, execute_in_place: bool, include_guest_code: bool) -> Self {
        let ownership = match MappedCodeOwnership::new(Arc::clone(&owner)) {
            Some(ownership) => ownership,
            None => panic!("valid mapped artifact rejected"),
        };
        Self {
            owner,
            ownership,
            execute_in_place,
            include_guest_code,
        }
    }
}

impl MappedArtifact for TestMappedArtifact {
    fn artifact_digest(&self) -> code_cache::Digest {
        code_cache::Digest::hash(b"mapped-artifact")
    }

    fn code_start(&self) -> core::num::NonZeroU64 {
        self.owner.base()
    }

    fn code_words(&self) -> &[u32] {
        &self.owner.words
    }

    fn metadata(&self) -> &[u8] {
        b"portable-artifact"
    }

    fn visit_guest_code(&self, visitor: &mut dyn FnMut(u64, &[u8]) -> bool) -> bool {
        !self.include_guest_code || visitor(0, &ARTIFACT_CODE)
    }

    fn ownership(&self) -> MappedCodeOwnership {
        self.ownership.clone()
    }

    fn execute_in_place(&self) -> bool {
        self.execute_in_place
    }
}

#[derive(Debug)]
struct TestArtifactCache {
    modes: Mutex<Vec<ArtifactCacheMode>>,
    state: Arc<ArtifactState>,
    key: Mutex<Option<code_cache::ArtifactKey>>,
}

impl TestArtifactCache {
    fn sequence(mut modes: Vec<ArtifactCacheMode>, state: Arc<ArtifactState>) -> Self {
        modes.reverse();
        Self {
            modes: Mutex::new(modes),
            state,
            key: Mutex::new(None),
        }
    }
}

impl ArtifactCache for TestArtifactCache {
    fn acquire(
        &self,
        key: code_cache::ArtifactKey,
        _bases: &code_cache::RelocationBases,
    ) -> ArtifactAcquire {
        *self
            .key
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(key);
        match self
            .modes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .pop()
            .unwrap_or(ArtifactCacheMode::Unavailable)
        {
            ArtifactCacheMode::Hit(bytes) => ArtifactAcquire::Hit(bytes),
            ArtifactCacheMode::Mapped(owner) => {
                ArtifactAcquire::Mapped(Box::new(TestMappedArtifact::new(owner, true, true)))
            }
            ArtifactCacheMode::MappedLocal(owner) => {
                ArtifactAcquire::Mapped(Box::new(TestMappedArtifact::new(owner, false, true)))
            }
            ArtifactCacheMode::MappedWithoutSource(owner) => {
                ArtifactAcquire::Mapped(Box::new(TestMappedArtifact::new(owner, false, false)))
            }
            ArtifactCacheMode::Lease => ArtifactAcquire::Lease(Box::new(TestArtifactLease {
                state: Arc::clone(&self.state),
                published: false,
                minimum_code_words: 0,
            })),
            ArtifactCacheMode::LeaseWithMinimum(minimum_code_words) => {
                ArtifactAcquire::Lease(Box::new(TestArtifactLease {
                    state: Arc::clone(&self.state),
                    published: false,
                    minimum_code_words,
                }))
            }
            ArtifactCacheMode::Unavailable => ArtifactAcquire::Unavailable,
        }
    }

    fn reject(&self, key: code_cache::ArtifactKey, artifact_digest: code_cache::Digest) {
        self.state
            .rejected_artifacts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push((key, artifact_digest));
    }
}

#[derive(Debug)]
struct TestArtifactLease {
    state: Arc<ArtifactState>,
    published: bool,
    minimum_code_words: usize,
}

impl ArtifactLease for TestArtifactLease {
    fn requirements(&self) -> crate::artifact_cache::ArtifactRequirements {
        crate::artifact_cache::ArtifactRequirements {
            minimum_code_words: self.minimum_code_words,
            retain_multiple_entries: false,
            lazy_tso_stubs: false,
        }
    }

    fn publish(mut self: Box<Self>, artifact: code_cache::PortableArtifact) {
        self.state.remote_after_local.store(
            self.state.local_publications.load(Ordering::Acquire) != 0,
            Ordering::Relaxed,
        );
        let bytes = artifact
            .into_encoded()
            .unwrap_or_else(|| panic!("test artifact encode failed"));
        *self
            .state
            .published_bytes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = bytes;
        self.state
            .remote_publications
            .fetch_add(1, Ordering::Relaxed);
        self.published = true;
    }
}

impl Drop for TestArtifactLease {
    fn drop(&mut self) {
        if !self.published {
            self.state.aborted_leases.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[derive(Debug, Default)]
struct ModeBackend {
    compile_calls: AtomicU32,
    observed_mode: AtomicU8,
}

impl Compiler for ModeBackend {
    type Error = MockError;
    type Output = MockOutput;

    fn compile(
        &self,
        request: CompileRequest,
        frontend: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        let mut code = [0_u8; 1];
        frontend
            .read_code(request.guest_rip, &mut code)
            .map_err(|_| MockError::Empty)?;

        let _ = self.compile_calls.fetch_add(1, Ordering::Relaxed);
        self.observed_mode
            .store(request.guest_mode as u8, Ordering::Relaxed);

        Ok(MockOutput {
            code_version: None,
            code_words: vec![0xD503_201F, 0xD65F_03C0],
            guest_start: request.guest_rip,
            guest_end: request.guest_rip + 1,
            instruction_count: 1,
            cut_at_budget: false,
            entrypoints: vec![EntrypointTemplate::primary_direct(
                request.guest_rip,
                0,
                0,
                0,
            )],
            covered_ranges: vec![GuestRange {
                start: request.guest_rip,
                end: request.guest_rip + 1,
            }],
        })
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Debug, Default)]
struct ExecuteBackend {
    compile_calls: AtomicU32,
    host_entry: AtomicU64,
    guest_len: AtomicU64,
    linked_offset: AtomicU32,
}

#[cfg(target_arch = "x86_64")]
impl ExecuteBackend {
    #[inline]
    fn configure(&self, host_entry: u64, guest_len: u64) {
        self.host_entry.store(host_entry, Ordering::Relaxed);
        self.guest_len.store(guest_len, Ordering::Relaxed);
        self.linked_offset.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn configure_with_linked_offset(&self, host_entry: u64, guest_len: u64, linked_offset: u32) {
        self.host_entry.store(host_entry, Ordering::Relaxed);
        self.guest_len.store(guest_len, Ordering::Relaxed);
        self.linked_offset.store(linked_offset, Ordering::Relaxed);
    }
}

#[cfg(target_arch = "x86_64")]
impl Compiler for ExecuteBackend {
    type Error = MockError;
    type Output = MockOutput;

    fn compile(
        &self,
        request: CompileRequest,
        frontend: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        let _ = self.compile_calls.fetch_add(1, Ordering::Relaxed);
        let entry_raw = self.host_entry.load(Ordering::Relaxed);
        let guest_len = self.guest_len.load(Ordering::Relaxed);
        let linked_offset = self.linked_offset.load(Ordering::Relaxed);
        let mut code = vec![0_u8; guest_len as usize];
        frontend
            .read_code(request.guest_rip, &mut code)
            .map_err(|_| MockError::Empty)?;

        Ok(MockOutput {
            code_version: None,
            code_words: host_jump_words(entry_raw),
            guest_start: request.guest_rip,
            guest_end: request.guest_rip.wrapping_add(guest_len),
            instruction_count: 1,
            cut_at_budget: false,
            entrypoints: vec![EntrypointTemplate::primary_direct(
                request.guest_rip,
                0,
                linked_offset,
                linked_offset,
            )],
            covered_ranges: vec![GuestRange {
                start: request.guest_rip,
                end: request.guest_rip.wrapping_add(guest_len),
            }],
        })
    }
}

#[derive(Debug)]
struct TierBackend {
    compile_calls: AtomicU32,
    cut_at_budget: bool,
    guest_len: u64,
    limits: SpinMutex<Vec<u16>>,
}

impl TierBackend {
    #[inline]
    const fn new(cut_at_budget: bool) -> Self {
        Self {
            compile_calls: AtomicU32::new(0),
            cut_at_budget,
            guest_len: 1,
            limits: SpinMutex::new(Vec::new()),
        }
    }

    #[inline]
    const fn with_guest_len(mut self, guest_len: u64) -> Self {
        self.guest_len = guest_len;
        self
    }

    #[inline]
    fn limits(&self) -> Vec<u16> {
        self.limits.lock().clone()
    }
}

impl Compiler for TierBackend {
    type Error = MockError;
    type Output = MockOutput;

    fn compile(
        &self,
        request: CompileRequest,
        frontend: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        let mut code = [0_u8; 1];
        frontend
            .read_code(request.guest_rip, &mut code)
            .map_err(|_| MockError::Empty)?;
        self.compile_calls.fetch_add(1, Ordering::Relaxed);
        self.limits.lock().push(request.instruction_limit);
        Ok(MockOutput {
            code_version: None,
            code_words: vec![0xD503_201F, 0xD65F_03C0],
            guest_start: request.guest_rip,
            guest_end: request.guest_rip + self.guest_len,
            instruction_count: 1,
            cut_at_budget: self.cut_at_budget,
            entrypoints: vec![EntrypointTemplate::primary_direct(
                request.guest_rip,
                0,
                0,
                0,
            )],
            covered_ranges: vec![GuestRange {
                start: request.guest_rip,
                end: request.guest_rip + self.guest_len,
            }],
        })
    }
}

#[derive(Clone, Debug)]
struct EntryAliasOutput {
    code_version: Option<CodeVersion>,
    code_words: Vec<u32>,
    guest_start: u64,
    guest_end: u64,
    instruction_count: u16,
    cut_at_budget: bool,
    entrypoints: Vec<EntrypointTemplate>,
}

impl CompileOutput for EntryAliasOutput {
    fn code_version(&self) -> Option<&CodeVersion> {
        self.code_version.as_ref()
    }

    #[inline]
    fn code_words(&self) -> &[u32] {
        &self.code_words
    }

    #[inline]
    fn guest_start(&self) -> u64 {
        self.guest_start
    }

    #[inline]
    fn guest_end(&self) -> u64 {
        self.guest_end
    }

    #[inline]
    fn instruction_count(&self) -> u16 {
        self.instruction_count
    }

    #[inline]
    fn cut_at_budget(&self) -> bool {
        self.cut_at_budget
    }

    #[inline]
    fn entrypoints(&self) -> &[EntrypointTemplate] {
        &self.entrypoints
    }
}

#[derive(Debug)]
struct PrimaryAliasBackend {
    primary_rip: u64,
    entry_rip: u64,
    cut_at_budget: bool,
    compile_calls: AtomicU32,
    invalidations: AtomicU32,
}

impl PrimaryAliasBackend {
    #[inline]
    const fn new(primary_rip: u64, entry_rip: u64) -> Self {
        Self {
            primary_rip,
            entry_rip,
            cut_at_budget: false,
            compile_calls: AtomicU32::new(0),
            invalidations: AtomicU32::new(0),
        }
    }
}

impl Compiler for PrimaryAliasBackend {
    type Error = MockError;
    type Output = EntryAliasOutput;

    fn compile(
        &self,
        request: CompileRequest,
        frontend: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        let mut code = [0_u8; 1];
        frontend
            .read_code(request.guest_rip, &mut code)
            .map_err(|_| MockError::Empty)?;
        self.compile_calls.fetch_add(1, Ordering::Relaxed);

        if request.guest_rip == self.entry_rip {
            return Ok(EntryAliasOutput {
                code_version: None,
                code_words: vec![0xD503_201F, 0xD65F_03C0],
                guest_start: self.entry_rip,
                guest_end: self.entry_rip + 2,
                instruction_count: 1,
                cut_at_budget: self.cut_at_budget,
                entrypoints: vec![EntrypointTemplate::primary_direct(self.entry_rip, 0, 0, 0)],
            });
        }

        if request.guest_rip == self.primary_rip {
            return Ok(EntryAliasOutput {
                code_version: None,
                code_words: vec![0xD503_201F, 0xD65F_03C0],
                guest_start: self.primary_rip,
                guest_end: self.primary_rip + 0x10,
                instruction_count: 6,
                cut_at_budget: self.cut_at_budget,
                entrypoints: vec![
                    EntrypointTemplate::primary_direct(self.primary_rip, 0, 0, 0),
                    EntrypointTemplate::primary_direct(self.entry_rip, 4, 4, 4),
                ],
            });
        }

        Err(MockError::Empty)
    }
}

impl Backend for PrimaryAliasBackend {
    fn on_block_invalidated(&self, block: CompiledBlock) {
        if block.guest_start == self.entry_rip {
            self.invalidations.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[derive(Debug)]
struct CacheOnlyAliasBackend {
    primary_rip: u64,
    entry_rip: u64,
    alias_allow_direct_link: bool,
    compile_calls: AtomicU32,
}

impl CacheOnlyAliasBackend {
    #[inline]
    const fn new(primary_rip: u64, entry_rip: u64) -> Self {
        Self {
            primary_rip,
            entry_rip,
            alias_allow_direct_link: false,
            compile_calls: AtomicU32::new(0),
        }
    }

    #[inline]
    const fn new_linkable(primary_rip: u64, entry_rip: u64) -> Self {
        Self {
            primary_rip,
            entry_rip,
            alias_allow_direct_link: true,
            compile_calls: AtomicU32::new(0),
        }
    }
}

#[derive(Debug)]
struct InternalAliasBackend {
    primary_rip: u64,
    entry_rip: u64,
    compile_calls: AtomicU32,
}

impl InternalAliasBackend {
    #[inline]
    const fn new(primary_rip: u64, entry_rip: u64) -> Self {
        Self {
            primary_rip,
            entry_rip,
            compile_calls: AtomicU32::new(0),
        }
    }
}

impl Compiler for InternalAliasBackend {
    type Error = MockError;
    type Output = EntryAliasOutput;

    fn compile(
        &self,
        request: CompileRequest,
        frontend: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        let mut code = [0_u8; 1];
        frontend
            .read_code(request.guest_rip, &mut code)
            .map_err(|_| MockError::Empty)?;
        self.compile_calls.fetch_add(1, Ordering::Relaxed);

        if request.guest_rip == self.entry_rip {
            return Ok(EntryAliasOutput {
                code_version: None,
                code_words: vec![0xD503_201F, 0xD65F_03C0],
                guest_start: self.entry_rip,
                guest_end: self.entry_rip + 2,
                instruction_count: 1,
                cut_at_budget: false,
                entrypoints: vec![EntrypointTemplate::primary_direct(self.entry_rip, 0, 4, 4)],
            });
        }

        if request.guest_rip == self.primary_rip {
            return Ok(EntryAliasOutput {
                code_version: None,
                code_words: vec![0xD503_201F, 0xD503_201F, 0xD503_201F, 0xD65F_03C0],
                guest_start: self.primary_rip,
                guest_end: self.primary_rip + 0x10,
                instruction_count: 6,
                cut_at_budget: false,
                entrypoints: vec![
                    EntrypointTemplate::primary_direct(self.primary_rip, 0, 0, 0),
                    EntrypointTemplate::internal(self.entry_rip, 4, 8, 4 | 2),
                ],
            });
        }

        Err(MockError::Empty)
    }
}

impl Backend for InternalAliasBackend {}

impl Compiler for CacheOnlyAliasBackend {
    type Error = MockError;
    type Output = EntryAliasOutput;

    fn compile(
        &self,
        request: CompileRequest,
        frontend: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        let mut code = [0_u8; 0x10];
        frontend
            .read_code(request.guest_rip, &mut code)
            .map_err(|_| MockError::Empty)?;
        self.compile_calls.fetch_add(1, Ordering::Relaxed);

        if request.guest_rip != self.primary_rip {
            return Err(MockError::Empty);
        }

        Ok(EntryAliasOutput {
            code_version: Some(CodeVersion::new(Box::new([CodeRange::new(
                request.guest_rip,
                Box::new(code),
            )]))),
            code_words: vec![0xD503_201F, 0xD503_201F, 0xD503_201F, 0xD65F_03C0],
            guest_start: self.primary_rip,
            guest_end: self.primary_rip + 0x10,
            instruction_count: 6,
            cut_at_budget: false,
            entrypoints: vec![
                EntrypointTemplate::primary_direct(self.primary_rip, 0, 0, 0),
                EntrypointTemplate::primary(
                    self.entry_rip,
                    4,
                    if self.alias_allow_direct_link { 0 } else { 8 },
                    if self.alias_allow_direct_link {
                        0
                    } else {
                        4 | 2
                    },
                    self.alias_allow_direct_link,
                ),
            ],
        })
    }
}

#[derive(Debug)]
struct OutOfRangeEntryBackend;

impl Compiler for OutOfRangeEntryBackend {
    type Error = MockError;
    type Output = EntryAliasOutput;

    fn compile(
        &self,
        request: CompileRequest,
        frontend: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        let mut code = [0_u8; 1];
        frontend
            .read_code(request.guest_rip, &mut code)
            .map_err(|_| MockError::Empty)?;

        Ok(EntryAliasOutput {
            code_version: None,
            code_words: vec![0xD503_201F, 0xD65F_03C0],
            guest_start: request.guest_rip,
            guest_end: request.guest_rip + 1,
            instruction_count: 1,
            cut_at_budget: false,
            entrypoints: vec![EntrypointTemplate::primary_direct(
                request.guest_rip,
                0,
                0x100,
                0x100,
            )],
        })
    }
}

impl Backend for MockBackend {}
impl Backend for ModeBackend {}
#[cfg(target_arch = "x86_64")]
impl Backend for ExecuteBackend {}
impl Backend for TierBackend {}
impl Backend for CacheOnlyAliasBackend {}
impl Backend for OutOfRangeEntryBackend {}

#[cfg(target_arch = "x86_64")]
fn host_jump_words(target: u64) -> Vec<u32> {
    let mut bytes = Vec::with_capacity(12);
    bytes.extend_from_slice(&[0x48, 0xB8]);
    bytes.extend_from_slice(&target.to_le_bytes());
    bytes.extend_from_slice(&[0xFF, 0xE0]);
    bytes_to_words(&bytes)
}

#[cfg(target_arch = "x86_64")]
fn bytes_to_words(bytes: &[u8]) -> Vec<u32> {
    let mut words = Vec::with_capacity((bytes.len() + 3) / 4);
    let mut index = 0usize;
    while index < bytes.len() {
        let remaining = bytes.len().saturating_sub(index);
        let chunk_len = core::cmp::min(remaining, 4);
        let mut word = [0u8; 4];
        word[..chunk_len].copy_from_slice(&bytes[index..index + chunk_len]);
        words.push(u32::from_le_bytes(word));
        index += chunk_len;
    }
    words
}

#[cfg(target_arch = "x86_64")]
extern "C" fn test_host_block_set_rip(guest_context: *mut GuestContext) -> u64 {
    let guest_context = unsafe { &mut *guest_context };
    guest_context.rip = guest_context.rip.wrapping_add(0x21);
    guest_context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Ret, guest_context.rip);
    encode_host_exit()
}

#[cfg(target_arch = "x86_64")]
extern "C" fn test_host_block_keep_rip(_guest_context: *mut GuestContext) -> u64 {
    0
}

#[cfg(target_arch = "x86_64")]
extern "C" fn test_host_block_trap_with_fault(guest_context: *mut GuestContext) -> u64 {
    let guest_context = unsafe { &mut *guest_context };
    guest_context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, guest_context.rip);
    guest_context.runtime.fault = SynchronousFault::exception(TrapVector::Gp);
    encode_host_exit()
}

#[cfg(target_arch = "x86_64")]
extern "C" fn test_host_block_trap_without_fault(guest_context: *mut GuestContext) -> u64 {
    let guest_context = unsafe { &mut *guest_context };
    guest_context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, guest_context.rip);
    encode_host_exit()
}

#[cfg(target_arch = "x86_64")]
extern "C" fn test_host_block_capture_segment_bases(guest_context: *mut GuestContext) -> u64 {
    let guest_context = unsafe { &mut *guest_context };
    guest_context.gpr[Gpr::Rax.index()] = guest_context.fs_base;
    guest_context.gpr[Gpr::Rbx.index()] = guest_context.gs_base;
    guest_context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Ret, guest_context.rip);
    encode_host_exit()
}

#[cfg(target_arch = "x86_64")]
fn read_ret_cache_entry(
    thread_engine: &EngineThread<'_, ExecuteBackend, TestFrontend, TestFrontend>,
    guest_rip: u64,
) -> crate::ret_cache::RetCacheEntry {
    let idx = crate::ret_cache::target_cache_index(guest_rip);
    let bucket = unsafe { *thread_engine.ret_cache.as_ptr().add(idx) };
    bucket
        .ways
        .into_iter()
        .find(|entry| entry.guest_rip == guest_rip)
        .unwrap_or(bucket.ways[0])
}

fn request_from_code(code: &[u8]) -> CompileRequest {
    CompileRequest::new(code.as_ptr() as u64)
}

#[test]
fn mapped_publication_uses_the_existing_code_address_and_retains_it() {
    let owner = Arc::new(TestMappedOwner {
        words: vec![0_u32; 4].into_boxed_slice(),
    });
    let code_start = owner.base();
    let ownership = match MappedCodeOwnership::new(Arc::clone(&owner)) {
        Some(ownership) => ownership,
        None => panic!("valid mapped code rejected"),
    };
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let output = MockOutput {
        code_version: None,
        code_words: vec![0_u32; 4],
        guest_start: 0x1000,
        guest_end: 0x1002,
        instruction_count: 1,
        cut_at_budget: false,
        entrypoints: vec![EntrypointTemplate::primary_direct(0x1000, 0, 4, 4)],
        covered_ranges: vec![GuestRange {
            start: 0x1000,
            end: 0x1002,
        }],
    };
    let published = match engine.publish_mapped_output(0x1000, &output, code_start, ownership) {
        Ok(published) => published,
        Err(error) => panic!("mapped publication failed: {error:?}"),
    };

    assert_eq!(published.unit.primary_block().code_start.get(), code_start);
    assert_eq!(
        published.unit.mapped_code().map(MappedCodeOwnership::base),
        Some(code_start)
    );
    drop(owner);
    assert_eq!(published.unit.primary_block().code_start.get(), code_start);
}

#[test]
fn resolve_uses_cache_after_first_compile() {
    let config = EngineConfig::default().with_domain(CacheDomain::new(
        EnvironmentId::from_tag(*b"TEST"),
        GuestMode::X86_64,
        1,
        2,
    ));
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        config,
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let first = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("unexpected compile miss error: {err:?}"),
    };
    assert!(matches!(first, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);

    let second = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("unexpected cache-hit error: {err:?}"),
    };
    assert!(matches!(second, BlockOrigin::Cached(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
}

fn artifact_engine(
    mode: ArtifactCacheMode,
) -> (
    Engine<ArtifactBackend, ArtifactFrontend>,
    Arc<ArtifactState>,
    Arc<TestArtifactCache>,
) {
    artifact_engine_with_portability(mode, true)
}

fn artifact_engine_with_portability(
    mode: ArtifactCacheMode,
    portable_artifacts: bool,
) -> (
    Engine<ArtifactBackend, ArtifactFrontend>,
    Arc<ArtifactState>,
    Arc<TestArtifactCache>,
) {
    artifact_engine_with_sequence(vec![mode], portable_artifacts)
}

fn artifact_engine_with_sequence(
    modes: Vec<ArtifactCacheMode>,
    portable_artifacts: bool,
) -> (
    Engine<ArtifactBackend, ArtifactFrontend>,
    Arc<ArtifactState>,
    Arc<TestArtifactCache>,
) {
    artifact_engine_with_guest_profile(modes, portable_artifacts, Some(0))
}

fn artifact_engine_with_guest_profile(
    modes: Vec<ArtifactCacheMode>,
    portable_artifacts: bool,
    guest_profile: Option<u64>,
) -> (
    Engine<ArtifactBackend, ArtifactFrontend>,
    Arc<ArtifactState>,
    Arc<TestArtifactCache>,
) {
    artifact_engine_with_source_coverage(modes, portable_artifacts, guest_profile, false)
}

fn artifact_engine_with_source_coverage(
    modes: Vec<ArtifactCacheMode>,
    portable_artifacts: bool,
    guest_profile: Option<u64>,
    image_covers_source: bool,
) -> (
    Engine<ArtifactBackend, ArtifactFrontend>,
    Arc<ArtifactState>,
    Arc<TestArtifactCache>,
) {
    let state = Arc::new(ArtifactState::default());
    let cache = Arc::new(TestArtifactCache::sequence(modes, Arc::clone(&state)));
    let engine = Engine::new(
        ArtifactBackend {
            state: Arc::clone(&state),
        },
        ArtifactFrontend {
            portable_artifacts,
            guest_profile,
            image_covers_source,
        },
        EngineConfig::default().with_domain(CacheDomain::new(
            EnvironmentId::from_tag(*b"TEST"),
            GuestMode::X86_64,
            11,
            12,
        )),
        test_code_heap(),
    )
    .with_artifact_cache(Arc::clone(&cache) as Arc<dyn ArtifactCache>);
    (engine, state, cache)
}

#[test]
fn frontend_guest_profile_partitions_artifact_keys() {
    let (engine, _state, cache) = artifact_engine_with_guest_profile(
        vec![ArtifactCacheMode::Hit(verified_artifact(&ARTIFACT_CODE))],
        true,
        Some(0x55),
    );
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("artifact hit failed: {error:?}"));

    let key = cache
        .key
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .expect("artifact key");
    assert_ne!(key.compile.domain.guest_profile, 12);
}

#[test]
fn unavailable_frontend_guest_profile_keeps_compilation_local() {
    let (engine, state, cache) = artifact_engine_with_guest_profile(
        vec![ArtifactCacheMode::Hit(verified_artifact(&ARTIFACT_CODE))],
        true,
        None,
    );
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("local compilation failed: {error:?}"));

    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 0);
    assert!(
        cache
            .key
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_none()
    );
}

#[test]
fn portable_artifact_hit_skips_compilation_and_publishes_locally() {
    let (engine, state, cache) =
        artifact_engine(ArtifactCacheMode::Hit(verified_artifact(&ARTIFACT_CODE)));
    let result = engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("artifact hit failed: {error:?}"));

    assert!(matches!(result, BlockOrigin::Compiled(_)));
    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 1);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
    assert_eq!(state.remote_publications.load(Ordering::Relaxed), 0);

    let key = cache
        .key
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .expect("artifact key");
    assert_eq!(key.entry_rva, 0);
    assert_eq!(key.compile.domain.environment, u32::from_le_bytes(*b"TEST"));
    assert_eq!(key.compile.domain.backend_profile, 11);
    assert_eq!(key.compile.domain.guest_profile, 12);
}

#[test]
fn mapped_artifact_hit_executes_at_the_shared_address() {
    let owner = Arc::new(TestMappedOwner {
        words: vec![0xD503_201F, 0xD65F_03C0].into_boxed_slice(),
    });
    let expected_entry = owner.base().get();
    let (engine, state, _cache) = artifact_engine(ArtifactCacheMode::Mapped(Arc::clone(&owner)));
    let result = engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("mapped artifact hit failed: {error:?}"));
    let block = result.into_block();

    assert_eq!(block.code_start.get().get(), expected_entry);
    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 1);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
    drop(owner);
    let cached = engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("mapped cache lookup failed: {error:?}"));
    assert_eq!(cached.into_block().code_start.get().get(), expected_entry);
}

#[test]
fn mapped_artifact_can_publish_into_the_local_code_heap() {
    let owner = Arc::new(TestMappedOwner {
        words: vec![0xD503_201F, 0xD65F_03C0].into_boxed_slice(),
    });
    let shared_entry = owner.base().get();
    let (engine, state, _cache) =
        artifact_engine(ArtifactCacheMode::MappedLocal(Arc::clone(&owner)));
    let result = engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("local mapped artifact hit failed: {error:?}"));
    let block = result.into_block();

    assert_ne!(block.code_start.get().get(), shared_entry);
    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 1);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
}

#[test]
fn portable_artifact_lease_publishes_only_after_local_registration() {
    let (engine, state, _cache) = artifact_engine(ArtifactCacheMode::Lease);
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("artifact lease compile failed: {error:?}"));

    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
    assert_eq!(state.remote_publications.load(Ordering::Relaxed), 1);
    assert!(state.remote_after_local.load(Ordering::Relaxed));
    let published = state
        .published_bytes
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let artifact = code_cache::VerifiedArtifact::decode(&published)
        .unwrap_or_else(|error| panic!("published artifact decode failed: {error}"));
    let backend = code_cache::Aarch64Artifact::decode(&artifact.backend)
        .unwrap_or_else(|error| panic!("backend artifact decode failed: {error}"));
    assert_eq!(backend.metadata, b"portable-artifact");
    assert_eq!(backend.code_words, [0xD503_201F, 0xD65F_03C0]);
    assert_eq!(artifact.guest_code.len(), 1);
    assert_eq!(artifact.guest_code[0].rva, 0);
    assert_eq!(artifact.guest_code[0].bytes, ARTIFACT_CODE);
}

#[test]
fn lease_can_skip_an_artifact_below_its_cost_boundary() {
    let (engine, state, _cache) = artifact_engine(ArtifactCacheMode::LeaseWithMinimum(3));
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("artifact compile failed: {error:?}"));

    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
    assert_eq!(state.remote_publications.load(Ordering::Relaxed), 0);
    assert_eq!(state.aborted_leases.load(Ordering::Relaxed), 1);
    assert!(
        state
            .published_bytes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty()
    );
}

#[test]
fn complete_image_digest_omits_per_block_source_bytes() {
    let (engine, state, _cache) =
        artifact_engine_with_source_coverage(vec![ArtifactCacheMode::Lease], true, Some(0), true);
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("artifact lease compile failed: {error:?}"));

    let published = state
        .published_bytes
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let artifact = code_cache::VerifiedArtifact::decode(&published)
        .unwrap_or_else(|error| panic!("published artifact decode failed: {error}"));
    assert!(artifact.guest_code.is_empty());
    let backend = code_cache::Aarch64Artifact::decode(&artifact.backend)
        .unwrap_or_else(|error| panic!("backend artifact decode failed: {error}"));
    assert_eq!(backend.metadata, b"portable-artifact");
}

#[test]
fn complete_image_digest_accepts_artifact_without_source_bytes() {
    let (engine, state, _cache) = artifact_engine_with_source_coverage(
        vec![ArtifactCacheMode::Hit(verified_artifact_without_source())],
        true,
        Some(0),
        true,
    );
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("artifact hit failed: {error:?}"));

    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 1);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 0);
}

#[test]
fn incomplete_image_digest_rejects_artifact_without_source_bytes() {
    let (engine, state, _cache) =
        artifact_engine(ArtifactCacheMode::Hit(verified_artifact_without_source()));
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("artifact fallback failed: {error:?}"));

    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 0);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(
        state
            .rejected_artifacts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len(),
        1
    );
}

#[test]
fn complete_image_digest_accepts_mapped_code_without_source_bytes() {
    let owner = Arc::new(TestMappedOwner {
        words: vec![0xD503_201F, 0xD65F_03C0].into_boxed_slice(),
    });
    let (engine, state, _cache) = artifact_engine_with_source_coverage(
        vec![ArtifactCacheMode::MappedWithoutSource(owner)],
        true,
        Some(0),
        true,
    );
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("mapped artifact hit failed: {error:?}"));

    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 1);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 0);
}

#[test]
fn nonportable_artifact_hit_falls_back_to_local_compilation() {
    let (engine, state, _cache) = artifact_engine_with_portability(
        ArtifactCacheMode::Hit(verified_artifact(&ARTIFACT_CODE)),
        false,
    );
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("nonportable artifact fallback failed: {error:?}"));

    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 1);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
    assert_eq!(state.remote_publications.load(Ordering::Relaxed), 0);
}

#[test]
fn guest_source_mismatch_falls_back_before_backend_decode() {
    let (engine, state, _cache) =
        artifact_engine(ArtifactCacheMode::Hit(verified_artifact(&[0xcc, 0xc3])));
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("source mismatch fallback failed: {error:?}"));

    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 0);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
    assert_eq!(state.remote_publications.load(Ordering::Relaxed), 0);
    assert_eq!(
        state
            .rejected_artifacts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len(),
        1
    );
}

#[test]
fn guest_source_mismatch_is_recompiled_and_republished_after_rejection() {
    let stale = verified_artifact(&[0xcc, 0xc3]);
    let stale_digest = code_cache::Digest::hash(&stale);
    let (engine, state, _cache) = artifact_engine_with_sequence(
        vec![ArtifactCacheMode::Hit(stale), ArtifactCacheMode::Lease],
        true,
    );
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("artifact repair failed: {error:?}"));

    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 0);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
    assert_eq!(state.remote_publications.load(Ordering::Relaxed), 1);
    assert!(state.remote_after_local.load(Ordering::Relaxed));
    let rejected = state
        .rejected_artifacts
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(rejected.len(), 1);
    assert_eq!(rejected[0].1, stale_digest);
}

#[test]
fn incomplete_guest_source_envelope_falls_back_after_backend_decode() {
    let (engine, state, _cache) = artifact_engine(ArtifactCacheMode::Hit(verified_artifact(
        &ARTIFACT_CODE[..1],
    )));
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("incomplete source envelope fallback failed: {error:?}"));

    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 1);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
    assert_eq!(state.remote_publications.load(Ordering::Relaxed), 0);
}

#[test]
fn nonportable_compilation_aborts_remote_artifact_lease() {
    let (engine, state, _cache) = artifact_engine_with_portability(ArtifactCacheMode::Lease, false);
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("nonportable artifact compile failed: {error:?}"));

    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
    assert_eq!(state.remote_publications.load(Ordering::Relaxed), 0);
    assert_eq!(state.aborted_leases.load(Ordering::Relaxed), 1);
}

#[test]
fn malformed_portable_artifact_falls_back_to_compact_compile() {
    let (engine, state, _cache) = artifact_engine(ArtifactCacheMode::Hit(b"bad".to_vec()));
    engine
        .resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64))
        .unwrap_or_else(|error| panic!("malformed artifact fallback failed: {error:?}"));

    assert_eq!(state.decoded_hits.load(Ordering::Relaxed), 0);
    assert_eq!(state.compact_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 0);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 1);
    assert_eq!(state.remote_publications.load(Ordering::Relaxed), 0);
    assert_eq!(
        state
            .rejected_artifacts
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len(),
        1
    );
}

#[test]
fn failed_local_publication_aborts_portable_artifact_lease() {
    let (engine, state, _cache) = artifact_engine(ArtifactCacheMode::Lease);
    state.invalid_output.store(true, Ordering::Relaxed);
    let result = engine.resolve_block(CompileRequest::new(ARTIFACT_CODE.as_ptr() as u64));

    assert!(matches!(result, Err(EngineError::InvalidBlockRange)));
    assert_eq!(state.cacheable_compiles.load(Ordering::Relaxed), 1);
    assert_eq!(state.local_publications.load(Ordering::Relaxed), 0);
    assert_eq!(state.remote_publications.load(Ordering::Relaxed), 0);
    assert_eq!(state.aborted_leases.load(Ordering::Relaxed), 1);
}

#[test]
fn translation_contexts_compile_and_cache_independently() {
    let engine: Engine<Arc<MockBackend>, TestFrontend> = Engine::new(
        Arc::new(MockBackend::default()),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    for value in [1, 2, 1] {
        let context = TranslationContext::new(value);
        let domain = engine.domain_for_context(GuestMode::X86_64, context);
        let key = CacheKey {
            guest_rip: request.guest_rip,
            domain,
        };
        engine
            .resolve_block_for_budget(
                request,
                key,
                context,
                BlockBudget::DEFAULT,
                ResolveStrategy::ExactResume,
            )
            .unwrap_or_else(|err| panic!("context resolve failed: {err:?}"));
    }

    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
    assert_eq!(engine.backend.compile_context.load(Ordering::Relaxed), 2);
}

#[test]
fn arc_backend_forwards_translation_context() {
    let backend = Arc::new(MockBackend::default());
    let mut guest_context = GuestContext::default();
    guest_context.mxcsr = 7;

    assert_eq!(backend.context(&guest_context).value(), 7);
}

#[test]
fn cache_capacity_evicts_only_the_oldest_unit() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default().with_max_cached_units(Some(2)),
        test_code_heap(),
    );
    let code = [0x90_u8; 8];
    let base = code.as_ptr() as u64;
    for offset in [0, 2, 4] {
        engine
            .resolve_block(CompileRequest::new(base + offset))
            .unwrap_or_else(|err| panic!("compile at +{offset} failed: {err:?}"));
    }
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 3);

    let retained = engine
        .resolve_block(CompileRequest::new(base + 2))
        .unwrap_or_else(|err| panic!("second unit resolve failed: {err:?}"));
    assert!(matches!(retained, BlockOrigin::Cached(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 3);

    let evicted = engine
        .resolve_block(CompileRequest::new(base))
        .unwrap_or_else(|err| panic!("oldest unit resolve failed: {err:?}"));
    assert!(matches!(evicted, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 4);
}

#[test]
fn rip_change_forces_miss() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code_a = [0x90, 0xC3];
    let code_b = [0x90, 0xC3];
    let req_a = request_from_code(&code_a);
    let req_b = request_from_code(&code_b);

    let _ = match engine.resolve_block(req_a) {
        Ok(value) => value,
        Err(err) => panic!("unexpected compile error: {err:?}"),
    };
    let second = match engine.resolve_block(req_b) {
        Ok(value) => value,
        Err(err) => panic!("unexpected miss compile error: {err:?}"),
    };
    assert!(matches!(second, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn concurrent_resolution_allows_progress() {
    static CODE: [u8; 2] = [0x90, 0xC3];
    let engine: Arc<Engine<MockBackend, TestFrontend>> = Arc::new(Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    ));
    let barrier = Arc::new(Barrier::new(12));

    let mut joins = std::vec::Vec::new();
    let mut idx = 0_u64;
    while idx < 12 {
        let engine_cloned = Arc::clone(&engine);
        let barrier_cloned = Arc::clone(&barrier);
        joins.push(thread::spawn(move || {
            barrier_cloned.wait();
            let request = CompileRequest::new(CODE.as_ptr() as u64);
            match engine_cloned.resolve_block(request) {
                Ok(_) => {}
                Err(err) => panic!("unexpected resolve error: {err:?}"),
            }
        }));
        idx += 1;
    }

    for join in joins {
        if let Err(payload) = join.join() {
            panic!("worker thread panicked: {payload:?}");
        }
    }

    let calls = engine.backend.compile_calls.load(Ordering::Relaxed);
    assert_eq!(calls, 1);
}

#[test]
fn invalidate_all_forces_recompile() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let _ = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("first compile failed: {err:?}"),
    };
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);

    assert_eq!(engine.invalidate_all(), 1);

    let _ = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("second compile failed: {err:?}"),
    };
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn invalidate_guest_range_removes_intersecting_blocks() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );

    let code_a = [0x90, 0xC3];
    let code_b = [0x90, 0xC3];
    let req_a = request_from_code(&code_a);
    let req_b = request_from_code(&code_b);

    let _ = match engine.resolve_block(req_a) {
        Ok(value) => value,
        Err(err) => panic!("compile A failed: {err:?}"),
    };
    let _ = match engine.resolve_block(req_b) {
        Ok(value) => value,
        Err(err) => panic!("compile B failed: {err:?}"),
    };
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);

    assert_eq!(
        engine.invalidate_guest_range(req_b.guest_rip, req_b.guest_rip + 2),
        1
    );

    let _ = match engine.resolve_block(req_a) {
        Ok(value) => value,
        Err(err) => panic!("resolve A failed: {err:?}"),
    };
    let _ = match engine.resolve_block(req_b) {
        Ok(value) => value,
        Err(err) => panic!("recompile B failed: {err:?}"),
    };
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 3);
}

#[test]
fn reusable_range_invalidation_republishes_unchanged_code() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    engine
        .resolve_block(request)
        .unwrap_or_else(|error| panic!("initial compile failed: {error:?}"));
    assert_eq!(
        engine.invalidate_guest_range_reusable(
            request.guest_rip,
            request.guest_rip + code.len() as u64,
        ),
        1
    );

    let resolved = engine
        .resolve_block(request)
        .unwrap_or_else(|error| panic!("reusable resolve failed: {error:?}"));
    assert!(matches!(resolved, BlockOrigin::Cached(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn reusable_range_invalidation_indexes_secondary_primary_entries() {
    let code = [0x90_u8; 32];
    let primary_rip = code.as_ptr() as u64;
    let entry_rip = primary_rip + 4;
    let backend = CacheOnlyAliasBackend::new(primary_rip, entry_rip);
    let engine: Engine<CacheOnlyAliasBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );

    engine
        .resolve_block(CompileRequest::new(primary_rip))
        .unwrap_or_else(|error| panic!("initial compile failed: {error:?}"));
    assert_eq!(
        engine.invalidate_guest_range_reusable(primary_rip, primary_rip + code.len() as u64),
        1
    );

    let resolved = engine
        .resolve_block(CompileRequest::new(entry_rip))
        .unwrap_or_else(|error| panic!("secondary entry reuse failed: {error:?}"));
    assert!(matches!(resolved, BlockOrigin::Cached(_)));
    assert_eq!(resolved.into_block().guest_start, entry_rip);
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn reusable_range_invalidation_updates_moved_indexes() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code_a = [0x90, 0xC3];
    let code_b = [0x90, 0xC3];
    let request_a = request_from_code(&code_a);
    let request_b = request_from_code(&code_b);

    for request in [request_a, request_b] {
        engine
            .resolve_block(request)
            .unwrap_or_else(|error| panic!("initial compile failed: {error:?}"));
        assert_eq!(
            engine.invalidate_guest_range_reusable(
                request.guest_rip,
                request.guest_rip + code_a.len() as u64,
            ),
            1
        );
    }

    for request in [request_a, request_b] {
        let resolved = engine
            .resolve_block(request)
            .unwrap_or_else(|error| panic!("reusable resolve failed: {error:?}"));
        assert!(matches!(resolved, BlockOrigin::Cached(_)));
    }
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn reusable_range_discard_preserves_surviving_entries() {
    for (first, end) in [(0, 8), (1, 7), (0, 1), (7, 8), (2, 5)] {
        let engine: Engine<MockBackend, TestFrontend> = Engine::new(
            MockBackend::default(),
            TestFrontend,
            EngineConfig::default(),
            test_code_heap(),
        );
        let code = [[0x90, 0xC3]; 8];
        let requests: Vec<_> = code.iter().map(|bytes| request_from_code(bytes)).collect();
        for request in &requests {
            engine.resolve_block(*request).unwrap();
            assert_eq!(
                engine.invalidate_guest_range_reusable(request.guest_rip, request.guest_rip + 2),
                1
            );
        }
        let start = requests[first].guest_rip;
        let limit = requests[end - 1].guest_rip + 2;
        engine.invalidate_guest_range(start, limit);
        for (index, request) in requests.into_iter().enumerate().rev() {
            let resolved = engine.resolve_block(request).unwrap();
            assert_eq!(
                matches!(resolved, BlockOrigin::Compiled(_)),
                (first..end).contains(&index)
            );
        }
        assert_eq!(
            engine.backend.compile_calls.load(Ordering::Relaxed) as usize,
            8 + end - first
        );
    }
}

#[test]
fn reusable_range_discard_skips_pages_without_reusable_code() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);
    engine.resolve_block(request).unwrap();
    assert_eq!(
        engine.invalidate_guest_range_reusable(request.guest_rip, request.guest_rip + 2),
        1
    );

    // Whole pages on either side of the retained unit, and an empty range.
    let page = request.guest_rip & !0xfff;
    engine.invalidate_guest_range(page - 0x10_0000, page);
    engine.invalidate_guest_range(page + 0x1000, page + 0x10_0000);
    engine.invalidate_guest_range(request.guest_rip, request.guest_rip);
    assert!(matches!(
        engine.resolve_block(request).unwrap(),
        BlockOrigin::Cached(_)
    ));

    // The same page outside the unit's bytes keeps it, too.
    assert_eq!(
        engine.invalidate_guest_range_reusable(request.guest_rip, request.guest_rip + 2),
        1
    );
    engine.invalidate_guest_range(request.guest_rip + 2, request.guest_rip + 3);
    assert!(matches!(
        engine.resolve_block(request).unwrap(),
        BlockOrigin::Cached(_)
    ));

    assert_eq!(
        engine.invalidate_guest_range_reusable(request.guest_rip, request.guest_rip + 2),
        1
    );
    engine.invalidate_guest_range(request.guest_rip + 1, request.guest_rip + 2);
    assert!(matches!(
        engine.resolve_block(request).unwrap(),
        BlockOrigin::Compiled(_)
    ));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn reusable_range_invalidation_recompiles_changed_code() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let mut code = [0x90, 0xC3];
    let request = request_from_code(&code);

    engine
        .resolve_block(request)
        .unwrap_or_else(|error| panic!("initial compile failed: {error:?}"));
    assert_eq!(
        engine.invalidate_guest_range_reusable(
            request.guest_rip,
            request.guest_rip + code.len() as u64,
        ),
        1
    );
    code[0] = 0xCC;
    core::hint::black_box(&code);

    let resolved = engine
        .resolve_block(request)
        .unwrap_or_else(|error| panic!("changed resolve failed: {error:?}"));
    assert!(matches!(resolved, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn exiting_threads_remove_their_cache_registrations_without_invalidation() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let live = engine.new_thread(TestFrontend);
    for _ in 0..64 {
        drop(engine.new_thread(TestFrontend));
    }
    assert_eq!(engine.ret_caches.lock().len(), 1);
    assert_eq!(engine.callret_stacks.lock().len(), 1);
    assert!(Arc::ptr_eq(&engine.live_ret_caches()[0], &live.ret_cache));
    assert!(engine.callret_stacks.lock()[0].refers_to(&live.callret_stack));
    drop(live);
    assert!(engine.ret_caches.lock().is_empty());
    assert!(engine.callret_stacks.lock().is_empty());
}

#[test]
fn invalidation_revokes_registered_callret_stacks() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let invalidations = Arc::new(AtomicUsize::new(0));
    let thread = engine.new_thread_with_callret(
        TestFrontend,
        CallRetStack::new(CountingCallRetStack {
            invalidations: Arc::clone(&invalidations),
        }),
    );

    engine.invalidate_all();
    assert_eq!(invalidations.load(Ordering::Relaxed), 1);

    drop(thread);
    engine.invalidate_all();
    assert_eq!(invalidations.load(Ordering::Relaxed), 1);
}

#[test]
fn empty_range_invalidation_preserves_registered_callret_stacks() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let invalidations = Arc::new(AtomicUsize::new(0));
    let _thread = engine.new_thread_with_callret(
        TestFrontend,
        CallRetStack::new(CountingCallRetStack {
            invalidations: Arc::clone(&invalidations),
        }),
    );

    assert_eq!(engine.invalidate_guest_range(0x1000, 0x2000), 0);
    assert_eq!(invalidations.load(Ordering::Relaxed), 0);

    let code = [0x90, 0xc3];
    let request = request_from_code(&code);
    let _ = engine
        .resolve_block(request)
        .unwrap_or_else(|error| panic!("compile failed: {error:?}"));
    assert_eq!(
        engine.invalidate_guest_range(request.guest_rip, request.guest_rip + code.len() as u64),
        1
    );
    assert_eq!(invalidations.load(Ordering::Relaxed), 1);
}

#[test]
fn slow_native_return_consumes_matching_callret_entry() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let mut thread = engine.new_thread(TestFrontend);
    let mut context = GuestContext::default();
    let return_rip = 0x1234_5678_9abc_def0;
    let end = thread.callret_stack.initial_pointer();
    let top = end - core::mem::size_of::<CallRetEntry>() as u64;
    unsafe {
        // SAFETY: `top` is the final regular entry in the thread-owned stack.
        (top as *mut CallRetEntry).write(CallRetEntry {
            guest_rip: return_rip,
            host_target: 0xfeed_face,
        });
    }
    context.runtime.callret_stack_ptr = top;

    thread.complete_native_transfer(&mut context, Some(return_rip));
    assert_eq!(thread.callret_stack_ptr, end);
    assert_eq!(context.runtime.callret_stack_ptr, end);
}

#[test]
fn slow_native_callback_discards_unmatched_callret_chain() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let mut thread = engine.new_thread(TestFrontend);
    let mut context = GuestContext::default();
    let end = thread.callret_stack.initial_pointer();
    let top = end - core::mem::size_of::<CallRetEntry>() as u64;
    unsafe {
        // SAFETY: `top` is the final regular entry in the thread-owned stack.
        (top as *mut CallRetEntry).write(CallRetEntry {
            guest_rip: 0x1111,
            host_target: 0x2222,
        });
    }
    context.runtime.callret_stack_ptr = top;

    thread.complete_native_transfer(&mut context, Some(0x3333));
    assert_eq!(thread.callret_stack_ptr, end);
    assert_eq!(context.runtime.callret_stack_ptr, end);
}

#[test]
fn compile_request_guest_mode_is_injected_from_engine_domain() {
    let config = EngineConfig::default().with_domain(CacheDomain::new(
        EnvironmentId::from_tag(*b"TEST"),
        GuestMode::X86,
        1,
        2,
    ));
    let engine: Engine<ModeBackend, TestFrontend> = Engine::new(
        ModeBackend::default(),
        TestFrontend,
        config,
        test_code_heap(),
    );
    let code = [0x90];
    let request = request_from_code(&code);

    let resolved = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("resolve_block failed: {err:?}"),
    };
    assert!(matches!(resolved, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        engine.backend.observed_mode.load(Ordering::Relaxed),
        GuestMode::X86 as u8
    );
}

#[test]
fn x64_domain_keeps_explicit_x86_request_separate() {
    let config = EngineConfig::default().with_domain(CacheDomain::new(
        EnvironmentId::from_tag(*b"TEST"),
        GuestMode::X86_64,
        1,
        2,
    ));
    let engine: Engine<ModeBackend, TestFrontend> = Engine::new(
        ModeBackend::default(),
        TestFrontend,
        config,
        test_code_heap(),
    );
    let code = [0x90];
    let x86_request = request_from_code(&code).with_guest_mode(GuestMode::X86);
    let x64_request = request_from_code(&code).with_guest_mode(GuestMode::X86_64);

    let first = engine
        .resolve_block(x86_request)
        .unwrap_or_else(|err| panic!("x86 resolve failed: {err:?}"));
    assert!(matches!(first, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
    assert_eq!(
        engine.backend.observed_mode.load(Ordering::Relaxed),
        GuestMode::X86 as u8
    );
    assert!(
        engine
            .cache
            .lookup(CacheKey {
                guest_rip: x86_request.guest_rip,
                domain: CacheDomain::new(EnvironmentId::from_tag(*b"TEST"), GuestMode::X86, 1, 2,),
            })
            .is_some()
    );
    assert!(
        engine
            .cache
            .lookup(CacheKey {
                guest_rip: x86_request.guest_rip,
                domain: CacheDomain::new(
                    EnvironmentId::from_tag(*b"TEST"),
                    GuestMode::X86_64,
                    1,
                    2,
                ),
            })
            .is_none()
    );

    let second = engine
        .resolve_block(x64_request)
        .unwrap_or_else(|err| panic!("x64 resolve failed: {err:?}"));
    assert!(matches!(second, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
    assert_eq!(
        engine.backend.observed_mode.load(Ordering::Relaxed),
        GuestMode::X86_64 as u8
    );

    let third = engine
        .resolve_block(x86_request)
        .unwrap_or_else(|err| panic!("x86 cache resolve failed: {err:?}"));
    assert!(matches!(third, BlockOrigin::Cached(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn compile_uses_configured_block_budget() {
    let engine: Engine<TierBackend, TestFrontend> = Engine::new(
        TierBackend::new(false),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code = [0x90];
    let request = request_from_code(&code);

    let resolved = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("resolve_block failed: {err:?}"));
    let block = resolved.into_block();

    assert!(!block.cut_at_budget);
    assert_eq!(
        engine.backend.limits(),
        vec![engine.config.block_budget.instruction_limit]
    );
}

#[test]
fn interior_overlap_uses_a_bounded_compilation_budget() {
    let code = [0x90_u8; 32];
    let primary_rip = code.as_ptr() as u64;
    let interior_rip = primary_rip + 4;
    let outside_rip = primary_rip + 24;
    let engine: Engine<TierBackend, TestFrontend> = Engine::new(
        TierBackend::new(false).with_guest_len(16),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );

    engine
        .resolve_block(CompileRequest::new(primary_rip))
        .unwrap_or_else(|err| panic!("primary compile failed: {err:?}"));
    engine
        .resolve_block(CompileRequest::new(interior_rip))
        .unwrap_or_else(|err| panic!("interior compile failed: {err:?}"));
    engine
        .resolve_block(CompileRequest::new(outside_rip))
        .unwrap_or_else(|err| panic!("outside compile failed: {err:?}"));

    assert_eq!(
        engine.backend.limits(),
        vec![
            BlockBudget::DEFAULT.instruction_limit,
            super::OVERLAPPING_ENTRY_BUDGET.instruction_limit,
            BlockBudget::DEFAULT.instruction_limit,
        ]
    );
}

#[test]
fn large_executable_scattered_entries_use_a_small_budget() {
    const REGION_SIZE: u64 = 1 << 19;
    const PAGE_SIZE: u64 = 4096;

    assert!(EngineConfig::default().large_executable_entry_budget());
    assert!(
        !EngineConfig::default()
            .with_large_executable_entry_budget(false)
            .large_executable_entry_budget()
    );

    let code = vec![0x90_u8; REGION_SIZE as usize * 3];
    let allocation_start = code.as_ptr() as u64;
    let region_start = allocation_start.div_ceil(REGION_SIZE) * REGION_SIZE;
    assert!(region_start + REGION_SIZE <= allocation_start + code.len() as u64);
    let range_queries = Arc::new(AtomicUsize::new(0));
    let frontend = LargeRangeFrontend {
        start: region_start,
        end: region_start + super::LARGE_EXECUTABLE_MIN_BYTES,
        range_queries: range_queries.clone(),
    };
    let engine: Engine<TierBackend, LargeRangeFrontend> = Engine::new(
        TierBackend::new(false).with_guest_len(16),
        frontend,
        EngineConfig::default(),
        test_code_heap(),
    );

    for index in 0..super::LARGE_EXECUTABLE_INTERIOR_PAGE_LIMIT {
        let page = region_start + index as u64 * PAGE_SIZE;
        engine
            .resolve_block(CompileRequest::new(page))
            .unwrap_or_else(|err| panic!("page root compile failed: {err:?}"));
        engine
            .resolve_block(CompileRequest::new(page + 4))
            .unwrap_or_else(|err| panic!("interior compile failed: {err:?}"));
    }
    engine
        .resolve_block(CompileRequest::new(
            region_start + super::LARGE_EXECUTABLE_INTERIOR_PAGE_LIMIT as u64 * PAGE_SIZE,
        ))
        .unwrap_or_else(|err| panic!("region compile failed: {err:?}"));

    let limits = engine.backend.limits();
    for pair in limits[..super::LARGE_EXECUTABLE_INTERIOR_PAGE_LIMIT * 2].chunks_exact(2) {
        assert_eq!(
            pair,
            [
                BlockBudget::DEFAULT.instruction_limit,
                super::OVERLAPPING_ENTRY_BUDGET.instruction_limit,
            ]
        );
    }
    assert_eq!(limits.last(), Some(&8));

    engine
        .resolve_block(CompileRequest::new(region_start + REGION_SIZE))
        .unwrap_or_else(|err| panic!("neighboring region compile failed: {err:?}"));
    assert_eq!(
        engine.backend.limits().last(),
        Some(&BlockBudget::DEFAULT.instruction_limit)
    );

    engine.invalidate_guest_range(region_start, region_start + PAGE_SIZE);
    engine
        .resolve_block(CompileRequest::new(
            region_start + (super::LARGE_EXECUTABLE_INTERIOR_PAGE_LIMIT as u64 + 1) * PAGE_SIZE,
        ))
        .unwrap_or_else(|err| panic!("post-page-invalidation compile failed: {err:?}"));
    assert_eq!(engine.backend.limits().last(), Some(&8));

    engine.invalidate_guest_range(
        region_start,
        region_start + super::LARGE_EXECUTABLE_MIN_BYTES,
    );
    engine
        .resolve_block(CompileRequest::new(
            region_start + (super::LARGE_EXECUTABLE_INTERIOR_PAGE_LIMIT as u64 + 2) * PAGE_SIZE,
        ))
        .unwrap_or_else(|err| panic!("post-invalidation compile failed: {err:?}"));
    assert_eq!(
        engine.backend.limits().last(),
        Some(&BlockBudget::DEFAULT.instruction_limit)
    );
    assert_eq!(
        range_queries.load(Ordering::Relaxed),
        super::LARGE_EXECUTABLE_INTERIOR_PAGE_LIMIT
    );
}

#[test]
fn overlap_budget_never_increases_the_requested_budget() {
    let budget = BlockBudget {
        instruction_limit: 8,
        block_limit: 2,
    };
    assert_eq!(overlapping_entry_budget(budget), budget);
}

#[test]
fn fragmented_guest_page_preserves_the_regular_budget() {
    #[repr(align(4096))]
    struct GuestPage([u8; 4096]);

    let code = GuestPage([0x90; 4096]);
    let page = code.0.as_ptr() as u64;
    for budget in [
        BlockBudget {
            instruction_limit: 32,
            block_limit: 8,
        },
        BlockBudget::DEFAULT,
        BlockBudget {
            instruction_limit: 1024,
            block_limit: 128,
        },
    ] {
        let engine: Engine<TierBackend, TestFrontend> = Engine::new(
            TierBackend::new(false),
            TestFrontend,
            EngineConfig::default().with_block_budget(budget),
            test_code_heap(),
        );

        for index in 0..=super::FRAGMENTED_PAGE_ROOT_LIMIT {
            engine
                .resolve_block(CompileRequest::new(page + (index * 2) as u64))
                .unwrap_or_else(|err| panic!("fragmented-page compile failed: {err:?}"));
        }

        let mut expected = vec![budget.instruction_limit; super::FRAGMENTED_PAGE_ROOT_LIMIT];
        expected.push(
            budget
                .instruction_limit
                .min(super::FRAGMENTED_ENTRY_BUDGET.instruction_limit),
        );
        assert_eq!(engine.backend.limits(), expected);
    }
}

#[test]
fn fragmented_page_limits_keep_both_requested_bounds() {
    for budget in [
        BlockBudget::SINGLE,
        BlockBudget {
            instruction_limit: 32,
            block_limit: 128,
        },
        BlockBudget {
            instruction_limit: 1024,
            block_limit: 8,
        },
    ] {
        assert_eq!(
            bounded_entry_budget(budget, FRAGMENTED_ENTRY_BUDGET),
            BlockBudget {
                instruction_limit: budget
                    .instruction_limit
                    .min(FRAGMENTED_ENTRY_BUDGET.instruction_limit),
                block_limit: budget.block_limit.min(FRAGMENTED_ENTRY_BUDGET.block_limit),
            }
        );
    }
}

#[test]
fn covering_unit_replaces_a_shorter_standalone_primary_entry() {
    let code = [0x90_u8; 32];
    let primary_rip = code.as_ptr() as u64;
    let entry_rip = primary_rip + 4;
    let backend = PrimaryAliasBackend::new(primary_rip, entry_rip);
    let engine: Engine<PrimaryAliasBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );

    let first = engine
        .resolve_block(CompileRequest::new(entry_rip))
        .unwrap_or_else(|err| panic!("entry compile failed: {err:?}"));
    assert!(matches!(first, BlockOrigin::Compiled(_)));
    assert_eq!(first.into_block().guest_end, entry_rip + 2);

    let second = engine
        .resolve_block(CompileRequest::new(primary_rip))
        .unwrap_or_else(|err| panic!("primary compile failed: {err:?}"));
    assert!(matches!(second, BlockOrigin::Compiled(_)));

    let third = engine
        .resolve_block(CompileRequest::new(entry_rip))
        .unwrap_or_else(|err| panic!("standalone entry cache hit failed: {err:?}"));
    let block = third.into_block();

    assert!(matches!(third, BlockOrigin::Cached(_)));
    assert_eq!(block.guest_start, entry_rip);
    assert_eq!(block.guest_end, primary_rip + 0x10);
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
    assert_eq!(engine.backend.invalidations.load(Ordering::Relaxed), 1);
}

#[test]
fn cache_primary_entry_is_an_exact_target_but_not_a_direct_link_target() {
    let code = [0x90_u8; 32];
    let primary_rip = code.as_ptr() as u64;
    let entry_rip = primary_rip + 4;
    let backend = CacheOnlyAliasBackend::new(primary_rip, entry_rip);
    let engine: Engine<CacheOnlyAliasBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );

    let primary = engine
        .resolve_block(CompileRequest::new(primary_rip))
        .unwrap_or_else(|err| panic!("primary compile failed: {err:?}"));
    assert!(matches!(primary, BlockOrigin::Compiled(_)));

    let key = CacheKey {
        guest_rip: entry_rip,
        domain: engine.config.domain,
    };
    assert!(engine.cache.lookup(key).is_some());
    assert!(engine.cache.lookup_direct_link_target(key).is_none());
}

#[test]
fn cache_only_primary_does_not_recompile_for_direct_linking() {
    let code = [0x90_u8; 32];
    let primary_rip = code.as_ptr() as u64;
    let entry_rip = primary_rip + 4;
    let backend = CacheOnlyAliasBackend::new(primary_rip, entry_rip);
    let engine: Engine<CacheOnlyAliasBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let mut thread_engine = engine.new_thread(TestFrontend);

    thread_engine
        .resolve_block(CompileRequest::new(primary_rip))
        .unwrap_or_else(|err| panic!("primary compile failed: {err:?}"));

    assert!(
        thread_engine
            .resolve_direct_link_target(entry_rip, GuestMode::X86_64, BlockBudget::DEFAULT)
            .is_none(),
        "cache-only entries must fall back to dispatcher execution",
    );
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn direct_primary_entry_is_an_exact_and_direct_link_target() {
    let code = [0x90_u8; 32];
    let primary_rip = code.as_ptr() as u64;
    let entry_rip = primary_rip + 4;
    let backend = CacheOnlyAliasBackend::new_linkable(primary_rip, entry_rip);
    let engine: Engine<CacheOnlyAliasBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );

    let primary = engine
        .resolve_block(CompileRequest::new(primary_rip))
        .unwrap_or_else(|err| panic!("primary compile failed: {err:?}"));
    assert!(matches!(primary, BlockOrigin::Compiled(_)));

    assert!(
        engine
            .cache
            .lookup_direct_link_target(CacheKey {
                guest_rip: entry_rip,
                domain: engine.config.domain,
            })
            .is_some_and(
                |entry| entry.block.chained_entry_addr() == entry.block.code_start.get().get()
            )
    );
    assert!(
        engine
            .cache
            .lookup(CacheKey {
                guest_rip: entry_rip,
                domain: engine.config.domain,
            })
            .is_some()
    );
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn reusable_translation_hints_follow_domain_and_invalidation() {
    let code = [0x90_u8; 32];
    let primary_rip = code.as_ptr() as u64;
    let entry_rip = primary_rip + 4;
    let engine: Engine<CacheOnlyAliasBackend, TestFrontend> = Engine::new(
        CacheOnlyAliasBackend::new_linkable(primary_rip, entry_rip),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    engine
        .resolve_block(CompileRequest::new(primary_rip))
        .unwrap();
    let mut source = CompilationSource {
        reusable_entries: Some((&engine.cache, engine.config.domain)),
        inner: &engine.frontend,
        executable_range_cache: crate::sync::SpinMutex::new(None),
        smc_tracker: None,
        protect_code_reads: false,
    };
    assert!(source.may_reuse_translation_in(entry_rip, entry_rip + 16));
    assert!(!source.may_reuse_translation_in(entry_rip + 128, entry_rip + 192));
    assert!(source.reuse_translation_at(entry_rip));
    assert!(!source.reuse_translation_at(entry_rip + 1));
    let mut other_domain = engine.config.domain;
    other_domain.guest_profile ^= 1;
    source.reusable_entries = Some((&engine.cache, other_domain));
    assert!(!source.may_reuse_translation_in(entry_rip, entry_rip + 16));
    assert!(!source.reuse_translation_at(entry_rip));
    source.reusable_entries = Some((&engine.cache, engine.config.domain));
    engine.cache.invalidate_all_with(|_| {});
    assert!(!source.may_reuse_translation_in(entry_rip, entry_rip + 16));
    assert!(!source.reuse_translation_at(entry_rip));
}

#[test]
fn compile_frontend_caches_recent_executable_range() {
    let frontend = CountingRangeFrontend::default();
    let reuse = CompilationSource {
        reusable_entries: None,
        inner: &frontend,
        executable_range_cache: crate::sync::SpinMutex::new(None),
        smc_tracker: None,
        protect_code_reads: true,
    };

    let first = reuse.query_executable_range(0x1234).unwrap();
    let second = reuse.query_executable_range(0x12f0).unwrap();
    assert_eq!(first, second);
    assert_eq!(frontend.query_calls.load(Ordering::Relaxed), 1);

    let third = reuse.query_executable_range(0x2000).unwrap();
    assert_ne!(third, first);
    assert_eq!(frontend.query_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn internal_metadata_entry_is_not_registered_in_runtime_indexes() {
    let code = [0x90_u8; 32];
    let primary_rip = code.as_ptr() as u64;
    let entry_rip = primary_rip + 4;
    let backend = InternalAliasBackend::new(primary_rip, entry_rip);
    let engine: Engine<InternalAliasBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );

    let primary = engine
        .resolve_block(CompileRequest::new(primary_rip))
        .unwrap_or_else(|err| panic!("primary compile failed: {err:?}"));
    assert!(matches!(primary, BlockOrigin::Compiled(_)));

    let primary_key = CacheKey {
        guest_rip: primary_rip,
        domain: engine.config.domain,
    };
    let hidden_key = CacheKey {
        guest_rip: entry_rip,
        domain: engine.config.domain,
    };
    assert!(engine.cache.lookup(primary_key).is_some());
    assert!(engine.cache.lookup(hidden_key).is_none());
    assert!(engine.cache.lookup_direct_link_target(hidden_key).is_none());

    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn exact_miss_inside_covering_unit_recompiles_standalone_primary() {
    let code = [0x90_u8; 32];
    let primary_rip = code.as_ptr() as u64;
    let entry_rip = primary_rip + 4;
    let backend = InternalAliasBackend::new(primary_rip, entry_rip);
    let engine: Engine<InternalAliasBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );

    let primary = engine
        .resolve_block(CompileRequest::new(primary_rip))
        .unwrap_or_else(|err| panic!("primary compile failed: {err:?}"));
    assert!(matches!(primary, BlockOrigin::Compiled(_)));
    assert_eq!(primary.into_block().guest_start, primary_rip);

    let exact = engine
        .resolve_block(CompileRequest::new(entry_rip))
        .unwrap_or_else(|err| panic!("standalone primary compile failed: {err:?}"));
    assert!(matches!(exact, BlockOrigin::Compiled(_)));
    let block = exact.into_block();
    assert_eq!(
        block.guest_start, entry_rip,
        "exact in-unit targets must recompile as standalone primary entries",
    );
    assert_eq!(
        block.cache_entry_offset, 4,
        "standalone recompiles use their normal linked/cache entry",
    );
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn direct_link_target_recompiles_internal_exact_entry_as_primary() {
    let code = [0x90_u8; 32];
    let primary_rip = code.as_ptr() as u64;
    let entry_rip = primary_rip + 4;
    let backend = InternalAliasBackend::new(primary_rip, entry_rip);
    let engine: Engine<InternalAliasBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let mut thread_engine = engine.new_thread(TestFrontend);

    let primary = thread_engine
        .resolve_block(CompileRequest::new(primary_rip))
        .unwrap_or_else(|err| panic!("primary compile failed: {err:?}"));
    assert!(matches!(primary, BlockOrigin::Compiled(_)));

    let exact = thread_engine
        .resolve_block(CompileRequest::new(entry_rip))
        .unwrap_or_else(|err| panic!("exact entry compile failed: {err:?}"));
    assert!(matches!(exact, BlockOrigin::Compiled(_)));
    assert_eq!(exact.into_block().cache_entry_offset, 4);

    let direct_target = thread_engine
        .resolve_direct_link_target(entry_rip, GuestMode::X86_64, BlockBudget::DEFAULT)
        .unwrap_or_else(|| panic!("direct-link target should compile as a primary entry"));
    assert_eq!(direct_target.guest_start, entry_rip);
    assert_eq!(direct_target.chained_entry_offset, 4);
    assert!(direct_target.cache_entry_valid);
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn out_of_range_entry_offsets_do_not_publish_fast_cache_targets() {
    let code = [0x90_u8];
    let guest_rip = code.as_ptr() as u64;
    let engine: Engine<OutOfRangeEntryBackend, TestFrontend> = Engine::new(
        OutOfRangeEntryBackend,
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );

    let block = engine
        .resolve_block(CompileRequest::new(guest_rip))
        .unwrap_or_else(|err| panic!("compile failed: {err:?}"))
        .into_block();

    assert_eq!(block.code_len_bytes, 8);
    assert_eq!(block.chained_entry_offset, 0);
    assert!(!block.direct_link_valid);
    assert!(!block.cache_entry_valid);
    assert_eq!(block.cache_entry_offset, 0);
}

#[test]
fn repeated_resolves_never_recompile_complete_blocks() {
    let engine: Engine<TierBackend, TestFrontend> = Engine::new(
        TierBackend::new(false),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code = [0x90];
    let request = request_from_code(&code);

    for _ in 0..8 {
        let _ = engine
            .resolve_block(request)
            .unwrap_or_else(|err| panic!("resolve_block failed: {err:?}"));
    }

    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn repeated_resolves_never_recompile_budget_cut_blocks() {
    let engine: Engine<TierBackend, TestFrontend> = Engine::new(
        TierBackend::new(true),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code = [0x90];
    let request = request_from_code(&code);

    let first = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("first resolve failed: {err:?}"));
    assert!(matches!(first, BlockOrigin::Compiled(_)));
    assert!(first.into_block().cut_at_budget);

    let second = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("second resolve failed: {err:?}"));
    assert!(matches!(second, BlockOrigin::Cached(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn run_block_refreshes_dirty_segment_bases_from_frontend() {
    let backend = ExecuteBackend::default();
    backend.configure(
        test_host_block_capture_segment_bases as *const () as usize as u64,
        1,
    );
    let frontend = SegmentBaseFrontend {
        fs_bias: 0x1234_0000,
        gs_bias: 0x5678_0000,
    };
    let engine: Engine<ExecuteBackend, SegmentBaseFrontend> = Engine::new(
        backend,
        frontend,
        EngineConfig::default(),
        test_exec_code_heap(),
    );
    let mut thread_engine = engine.new_thread(frontend);
    let mut guest_context = GuestContext::default();
    let code = [0x90];
    guest_context.rip = code.as_ptr() as u64;
    guest_context.fs = 0x00AA;
    guest_context.gs = 0x00BB;
    guest_context.fs_base = 1;
    guest_context.gs_base = 2;
    guest_context.segment_base_dirty = SEGMENT_BASE_DIRTY_FS | SEGMENT_BASE_DIRTY_GS;

    let report = thread_engine
        .run_block(&mut guest_context)
        .unwrap_or_else(|err| panic!("run_block failed: {err:?}"));

    assert!(matches!(report.block_origin, BlockOrigin::Compiled(_)));
    assert_eq!(guest_context.segment_base_dirty, 0);
    assert_eq!(guest_context.fs_base, 0x1234_00AA);
    assert_eq!(guest_context.gs_base, 0x5678_00BB);
    assert_eq!(guest_context.gpr[Gpr::Rax.index()], 0x1234_00AA);
    assert_eq!(guest_context.gpr[Gpr::Rbx.index()], 0x5678_00BB);
    assert_eq!(report.exit_record.exit_tag(), Some(ExitTag::Ret));
}

#[cfg(target_arch = "x86_64")]
#[test]
fn run_block_executes_host_entry_and_keeps_explicit_rip_write() {
    let backend = ExecuteBackend::default();
    backend.configure(test_host_block_set_rip as *const () as usize as u64, 2);
    let engine: Engine<ExecuteBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_exec_code_heap(),
    );
    let mut thread_engine = engine.new_thread(TestFrontend);
    let mut guest_context = GuestContext::default();
    let code = [0x90, 0xC3];
    guest_context.rip = code.as_ptr() as u64;
    let start_rip = guest_context.rip;

    let report = match thread_engine.run_block(&mut guest_context) {
        Ok(value) => value,
        Err(err) => panic!("run_block failed: {err:?}"),
    };

    assert!(matches!(report.block_origin, BlockOrigin::Compiled(_)));
    assert_eq!(report.block.guest_start, start_rip);
    assert_eq!(guest_context.rip, start_rip + 0x21);
    assert_eq!(report.exit_record.exit_tag(), Some(ExitTag::Ret));
    assert_eq!(report.host_exit_raw, encode_host_exit());
    assert!(report.synchronous_fault.is_none());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn run_block_rejects_malformed_host_exit_protocol() {
    let backend = ExecuteBackend::default();
    backend.configure(test_host_block_keep_rip as *const () as usize as u64, 5);
    let engine: Engine<ExecuteBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_exec_code_heap(),
    );
    let mut thread_engine = engine.new_thread(TestFrontend);
    let mut guest_context = GuestContext::default();
    let code = [0x90, 0x90, 0x90, 0x90, 0xC3];
    guest_context.rip = code.as_ptr() as u64;
    let start_rip = guest_context.rip;

    let err = match thread_engine.run_block(&mut guest_context) {
        Ok(value) => panic!("expected protocol violation, got {value:?}"),
        Err(err) => err,
    };
    assert_eq!(err, EngineError::HostExitProtocolViolation { raw: 0 });
    assert_eq!(guest_context.rip, start_rip);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn run_block_trap_reports_synchronous_fault_and_clears_context() {
    let backend = ExecuteBackend::default();
    backend.configure(
        test_host_block_trap_with_fault as *const () as usize as u64,
        1,
    );
    let engine: Engine<ExecuteBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_exec_code_heap(),
    );
    let mut thread_engine = engine.new_thread(TestFrontend);
    let mut guest_context = GuestContext::default();
    let code = [0xF4];
    guest_context.rip = code.as_ptr() as u64;

    let report = match thread_engine.run_block(&mut guest_context) {
        Ok(value) => value,
        Err(err) => panic!("run_block failed: {err:?}"),
    };

    assert_eq!(report.exit_record.exit_tag(), Some(ExitTag::Trap));
    let fault = match report.synchronous_fault {
        Some(value) => value,
        None => panic!("expected synchronous fault metadata"),
    };
    assert_eq!(fault, SynchronousFault::exception(TrapVector::Gp));
    assert_eq!(guest_context.runtime.fault, SynchronousFault::default());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn run_block_trap_without_fault_metadata_is_rejected() {
    let backend = ExecuteBackend::default();
    backend.configure(
        test_host_block_trap_without_fault as *const () as usize as u64,
        1,
    );
    let engine: Engine<ExecuteBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_exec_code_heap(),
    );
    let mut thread_engine = engine.new_thread(TestFrontend);
    let mut guest_context = GuestContext::default();
    let code = [0xF4];
    guest_context.rip = code.as_ptr() as u64;

    let err = match thread_engine.run_block(&mut guest_context) {
        Ok(value) => panic!("expected trap metadata error, got {value:?}"),
        Err(err) => err,
    };
    assert_eq!(err, EngineError::MissingSynchronousFault);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn run_block_leaves_return_cache_empty_when_linking_is_disabled() {
    let backend = ExecuteBackend::default();
    backend.configure_with_linked_offset(
        test_host_block_set_rip as *const () as usize as u64,
        2,
        4,
    );
    let mut config = EngineConfig::default();
    config.block_link_enabled = false;
    let engine: Engine<ExecuteBackend, TestFrontend> =
        Engine::new(backend, TestFrontend, config, test_exec_code_heap());
    let mut thread_engine = engine.new_thread(TestFrontend);
    let mut guest_context = GuestContext::default();
    let code = [0x90, 0xC3];
    guest_context.rip = code.as_ptr() as u64;
    let start_rip = guest_context.rip;

    let _report = thread_engine
        .run_block(&mut guest_context)
        .unwrap_or_else(|err| panic!("run_block failed: {err:?}"));

    let ret_entry = read_ret_cache_entry(&thread_engine, start_rip);
    assert_ne!(ret_entry.guest_rip, start_rip);
    assert_eq!(ret_entry.host_chained_entry, 0);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn run_block_uses_linked_entry_for_return_cache_when_linking_is_enabled() {
    let backend = ExecuteBackend::default();
    backend.configure_with_linked_offset(
        test_host_block_set_rip as *const () as usize as u64,
        2,
        4,
    );
    let engine: Engine<ExecuteBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_exec_code_heap(),
    );
    let mut thread_engine = engine.new_thread(TestFrontend);
    let mut guest_context = GuestContext::default();
    let code = [0x90, 0xC3];
    guest_context.rip = code.as_ptr() as u64;
    let start_rip = guest_context.rip;

    let report = thread_engine
        .run_block(&mut guest_context)
        .unwrap_or_else(|err| panic!("run_block failed: {err:?}"));

    let expected = report.block.cache_entry_addr();
    let ret_entry = read_ret_cache_entry(&thread_engine, start_rip);
    assert_eq!(ret_entry.guest_rip, start_rip);
    assert_eq!(ret_entry.host_chained_entry, expected);
}

// --- Single-step tests ---

#[test]
fn single_step_cache_is_disjoint_from_block_cache() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let _ = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("resolve_block failed: {err:?}"),
    };
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);

    let first = engine
        .resolve_instruction(request, TranslationContext::BASELINE)
        .unwrap_or_else(|err| panic!("first single step failed: {err:?}"));
    assert!(matches!(first, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);

    let second = engine
        .resolve_instruction(request, TranslationContext::BASELINE)
        .unwrap_or_else(|err| panic!("cached single step failed: {err:?}"));
    assert!(matches!(second, BlockOrigin::Cached(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
    assert!(engine.is_cached(request.guest_rip));

    assert_eq!(
        engine.invalidate_guest_range(request.guest_rip, request.guest_rip + 2),
        2
    );
    let third = engine
        .resolve_instruction(request, TranslationContext::BASELINE)
        .unwrap_or_else(|err| panic!("single step after invalidation failed: {err:?}"));
    assert!(matches!(third, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 3);
}

#[test]
fn ephemeral_instruction_is_never_cached() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let first = engine
        .compile_ephemeral_instruction(request, TranslationContext::BASELINE)
        .unwrap_or_else(|err| panic!("first ephemeral compile failed: {err:?}"));
    let second = engine
        .compile_ephemeral_instruction(request, TranslationContext::BASELINE)
        .unwrap_or_else(|err| panic!("second ephemeral compile failed: {err:?}"));

    assert!(matches!(first, BlockOrigin::Compiled(_)));
    assert!(matches!(second, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn run_block_single_step_executes_one_instruction() {
    let backend = ExecuteBackend::default();
    backend.configure(test_host_block_set_rip as *const () as usize as u64, 2);
    let engine: Engine<ExecuteBackend, TestFrontend> = Engine::new(
        backend,
        TestFrontend,
        EngineConfig::default(),
        test_exec_code_heap(),
    );
    let mut guest_context = GuestContext::default();
    let code = [0x90, 0xC3];
    guest_context.rip = code.as_ptr() as u64;

    let mut thread_engine = engine.new_thread(TestFrontend);
    let report = match thread_engine.run_block_single_step(&mut guest_context) {
        Ok(value) => value,
        Err(err) => panic!("run_block_single_step failed: {err:?}"),
    };

    assert!(matches!(report.block_origin, BlockOrigin::Compiled(_)));
    assert_eq!(report.exit_record.exit_tag(), Some(ExitTag::Ret));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);

    let start_rip = code.as_ptr() as u64;
    assert_eq!(engine.invalidate_guest_range(start_rip, start_rip + 2), 1);
    guest_context.rip = start_rip;
    let report = thread_engine
        .run_block_single_step(&mut guest_context)
        .unwrap_or_else(|err| panic!("single step after invalidation failed: {err:?}"));
    assert!(matches!(report.block_origin, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

// --- SMC integration tests ---

static SMC_PROTECT_COUNT: AtomicUsize = AtomicUsize::new(0);
static SMC_UNPROTECT_COUNT: AtomicUsize = AtomicUsize::new(0);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum SmcOrderEvent {
    Detach,
    Restore,
    Protect,
}

static SMC_ORDER_EVENTS: Mutex<Vec<SmcOrderEvent>> = Mutex::new(Vec::new());

fn push_smc_order_event(event: SmcOrderEvent) {
    SMC_ORDER_EVENTS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(event);
}

fn take_smc_order_events() -> Vec<SmcOrderEvent> {
    core::mem::take(
        &mut *SMC_ORDER_EVENTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
    )
}

#[derive(Debug, Default)]
struct SmcOrderBackend {
    compiler: MockBackend,
}

impl Compiler for SmcOrderBackend {
    type Error = MockError;
    type Output = MockOutput;

    fn compile(
        &self,
        request: CompileRequest,
        frontend: &dyn CodeSource,
    ) -> Result<Self::Output, Self::Error> {
        self.compiler.compile(request, frontend)
    }
}

impl Backend for SmcOrderBackend {
    fn on_block_invalidated(&self, _block: CompiledBlock) {
        push_smc_order_event(SmcOrderEvent::Detach);
    }
}

fn smc_page_size() -> usize {
    4096
}
fn smc_protect(_addr: usize, _len: usize, _perms: MemoryPerms) -> Option<SmcPageProtection> {
    SMC_PROTECT_COUNT.fetch_add(1, Ordering::Relaxed);
    Some(SmcPageProtection::default())
}
fn smc_restore(_addr: usize, _len: usize, _perms: SmcPageProtection) -> bool {
    SMC_UNPROTECT_COUNT.fetch_add(1, Ordering::Relaxed);
    true
}

fn smc_order_protect(_addr: usize, _len: usize, _perms: MemoryPerms) -> Option<SmcPageProtection> {
    push_smc_order_event(SmcOrderEvent::Protect);
    Some(SmcPageProtection::default())
}

fn smc_order_restore(_addr: usize, _len: usize, _perms: SmcPageProtection) -> bool {
    push_smc_order_event(SmcOrderEvent::Restore);
    true
}

// The SMC counters are process-wide because the platform hooks are plain
// function pointers with nowhere to hang per-test state. Every observation of
// them is a lower bound, so they are left to accumulate: zeroing them here made
// one test's setup race another's assertions whenever the two ran at once.
fn smc_platform() -> SmcPlatform {
    SmcPlatform {
        page_size: smc_page_size,
        protect_page: smc_protect,
        restore_page: smc_restore,
    }
}

fn smc_engine_config() -> EngineConfig {
    EngineConfig::default().with_smc_platform(smc_platform())
}

#[test]
fn smc_disabled_noop() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        EngineConfig::default(),
        test_code_heap(),
    );
    assert!(engine.handle_smc_fault(0x1000).is_none());
}

#[test]
fn smc_registers_on_compile() {
    let engine: Engine<MockBackend, WritableFrontend> = Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let result = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("resolve_block failed: {err:?}"),
    };
    assert!(matches!(result, BlockOrigin::Compiled(_)));
    assert!(SMC_PROTECT_COUNT.load(Ordering::Relaxed) >= 1);
}

#[test]
fn smc_cached_resolve_does_not_wait_for_tracker() {
    let engine: Arc<Engine<MockBackend, WritableFrontend>> = Arc::new(Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    ));
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);
    let first = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("initial resolve failed: {err:?}"));
    assert!(matches!(first, BlockOrigin::Compiled(_)));

    let tracker = engine
        .smc_tracker
        .as_ref()
        .expect("SMC tracker should be configured");
    let tracker_guard = tracker.lock();
    let resolver = Arc::clone(&engine);
    let (result_tx, result_rx) = std::sync::mpsc::channel();
    let resolve_thread = thread::spawn(move || {
        let result = resolver.resolve_block(request);
        result_tx
            .send(result)
            .expect("result receiver should remain alive");
    });

    let result = result_rx.recv_timeout(std::time::Duration::from_secs(1));
    drop(tracker_guard);
    resolve_thread
        .join()
        .unwrap_or_else(|_| panic!("resolver thread panicked"));
    let resolved = result.expect("cached resolve waited for the unrelated SMC tracker lock");
    assert!(matches!(resolved, Ok(BlockOrigin::Cached(_))));
}

#[test]
fn smc_fault_invalidates_block() {
    let engine: Engine<MockBackend, WritableFrontend> = Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);
    let guest_rip = request.guest_rip;

    let _block = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("resolve_block failed: {err:?}"),
    };
    assert!(SMC_PROTECT_COUNT.load(Ordering::Relaxed) >= 1);

    let invalidated = engine
        .handle_smc_fault(guest_rip)
        .expect("tracked SMC fault should be handled");
    assert!(invalidated.invalidated() >= 1);
    assert!(
        SMC_UNPROTECT_COUNT.load(Ordering::Relaxed) >= 1,
        "SMC fault must unprotect while tracker metadata is still registered"
    );

    // Resolving the unchanged page stabilizes it and republishes the retired code.
    let second = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("resolve failed: {err:?}"),
    };
    assert!(matches!(second, BlockOrigin::Cached(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn smc_detaches_before_opening_page_and_reprotects_on_resolve() {
    let config = EngineConfig::default().with_smc_platform(SmcPlatform {
        page_size: smc_page_size,
        protect_page: smc_order_protect,
        restore_page: smc_order_restore,
    });
    let engine: Engine<SmcOrderBackend, WritableFrontend> = Engine::new(
        SmcOrderBackend::default(),
        WritableFrontend,
        config,
        test_code_heap(),
    );
    let mut code = [0x90_u8; 0x100];
    code[1] = 0xC3;
    code[0x81] = 0xC3;
    let first_request = request_from_code(&code[..2]);
    let second_request = CompileRequest::new(first_request.guest_rip + 0x80);

    let _ = engine
        .resolve_block(first_request)
        .unwrap_or_else(|err| panic!("first resolve_block failed: {err:?}"));
    let _ = engine
        .resolve_block(second_request)
        .unwrap_or_else(|err| panic!("second resolve_block failed: {err:?}"));
    let _ = take_smc_order_events();

    let invalidated = engine
        .handle_smc_fault(second_request.guest_rip)
        .expect("tracked SMC fault should be handled");
    assert_eq!(invalidated.invalidated(), 2);
    let events = take_smc_order_events();
    assert_eq!(events.last(), Some(&SmcOrderEvent::Restore));
    assert_eq!(
        events
            .iter()
            .filter(|&&event| event == SmcOrderEvent::Detach)
            .count(),
        2
    );
    let _ = engine
        .resolve_block(second_request)
        .unwrap_or_else(|err| panic!("resolve after SMC failed: {err:?}"));
    assert_eq!(take_smc_order_events(), vec![SmcOrderEvent::Protect]);
}

#[test]
fn smc_fault_invalidates_the_open_page() {
    let engine: Engine<MockBackend, WritableFrontend> = Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);
    let guest_rip = request.guest_rip;

    let _ = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("resolve_block failed: {err:?}"),
    };

    // Flip an offset bit to stay on the tracked page at any stack placement.
    let invalidated = engine
        .handle_smc_fault(guest_rip ^ 0x80)
        .expect("tracked SMC fault should be handled");
    assert!(invalidated.invalidated() >= 1);

    let second = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("resolve after page SMC write failed: {err:?}"),
    };
    assert!(matches!(second, BlockOrigin::Cached(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn smc_changed_code_is_recompiled() {
    let engine: Engine<MockBackend, WritableFrontend> = Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let mut code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let _ = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("resolve_block failed: {err:?}"));
    let _ = engine
        .handle_smc_fault(request.guest_rip)
        .expect("tracked SMC fault should be handled");
    code[0] = 0xCC;

    core::hint::black_box(&code);
    let second = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("resolve after changed code failed: {err:?}"));
    assert!(matches!(second, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn smc_reuses_a_previous_code_version() {
    let engine: Engine<MockBackend, WritableFrontend> = Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let mut code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let _ = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("initial resolve failed: {err:?}"));
    let _ = engine
        .handle_smc_fault(request.guest_rip)
        .expect("first SMC fault should be handled");
    code[0] = 0xCC;
    core::hint::black_box(&code);
    let changed = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("changed resolve failed: {err:?}"));
    assert!(matches!(changed, BlockOrigin::Compiled(_)));

    let _ = engine
        .handle_smc_fault(request.guest_rip)
        .expect("second SMC fault should be handled");
    code[0] = 0x90;
    core::hint::black_box(&code);
    let restored = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("restored resolve failed: {err:?}"));
    assert!(matches!(restored, BlockOrigin::Cached(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn smc_reuses_a_previous_single_instruction_code_version() {
    let engine: Engine<MockBackend, WritableFrontend> = Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let mut code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let _ = engine
        .resolve_instruction(request, TranslationContext::BASELINE)
        .unwrap_or_else(|err| panic!("initial instruction resolve failed: {err:?}"));
    let _ = engine
        .handle_smc_fault(request.guest_rip)
        .expect("first SMC fault should be handled");
    code[0] = 0xCC;
    core::hint::black_box(&code);
    let changed = engine
        .resolve_instruction(request, TranslationContext::BASELINE)
        .unwrap_or_else(|err| panic!("changed instruction resolve failed: {err:?}"));
    assert!(matches!(changed, BlockOrigin::Compiled(_)));

    let _ = engine
        .handle_smc_fault(request.guest_rip)
        .expect("second SMC fault should be handled");
    code[0] = 0x90;
    core::hint::black_box(&code);
    let restored = engine
        .resolve_instruction(request, TranslationContext::BASELINE)
        .unwrap_or_else(|err| panic!("restored instruction resolve failed: {err:?}"));
    assert!(matches!(restored, BlockOrigin::Cached(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn entry_validated_unit_compile_does_not_reprotect_write_open_page() {
    let engine: Engine<MockBackend, WritableFrontend> = Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let _ = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("initial resolve failed: {err:?}"));
    let _ = engine
        .handle_smc_fault(request.guest_rip)
        .expect("tracked SMC fault should be handled");

    let protects_before = SMC_PROTECT_COUNT.load(Ordering::Relaxed);
    let generation = engine.cache.generation();
    let _ = engine
        .compile_and_publish_unit(
            request.guest_rip,
            request.guest_mode,
            TranslationContext::BASELINE,
            BlockBudget::DEFAULT,
            crate::backend::CodeValidation::Entry,
            generation,
        )
        .unwrap_or_else(|err| panic!("entry-validated compile failed: {err:?}"));
    assert_eq!(SMC_PROTECT_COUNT.load(Ordering::Relaxed), protects_before);
}

#[test]
fn entry_validated_multi_page_block_registration_does_not_protect_writable_code() {
    let engine: Engine<TierBackend, EntryValidatedWritableFrontend> = Engine::new(
        TierBackend::new(false).with_guest_len(0x2000),
        EntryValidatedWritableFrontend,
        EngineConfig::default().with_smc_platform(SmcPlatform {
            page_size: smc_page_size,
            protect_page: smc_order_protect,
            restore_page: smc_order_restore,
        }),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);
    let _ = take_smc_order_events();

    let result = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("entry-validated resolve failed: {err:?}"));
    assert!(matches!(result, BlockOrigin::Compiled(_)));
    assert!(
        !take_smc_order_events()
            .into_iter()
            .any(|event| event == SmcOrderEvent::Protect)
    );
}

#[test]
fn smc_untracked_fault_returns_none() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    assert!(engine.handle_smc_fault(0xDEAD_0000).is_none());
}

#[test]
fn readonly_code_write_fault_invalidates_and_enables_validation() {
    let engine: Engine<MockBackend, ReadOnlyFrontend> = Engine::new(
        MockBackend::default(),
        ReadOnlyFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let _ = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("initial resolve failed: {err:?}"));
    assert!(engine.handle_smc_fault(request.guest_rip).is_none());

    let invalidated = engine
        .guard_code_write_fault(request.guest_rip)
        .expect("translated readonly page should enable entry validation");
    assert_eq!(invalidated.invalidated(), 1);

    let second = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("guarded resolve failed: {err:?}"));
    assert!(matches!(second, BlockOrigin::Compiled(_)));
    assert_eq!(engine.backend.compile_calls.load(Ordering::Relaxed), 2);
}

#[test]
fn smc_retired_page_is_not_owned() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let _ = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("resolve_block failed: {err:?}"),
    };
    engine.invalidate_all();

    assert!(engine.handle_smc_fault(request.guest_rip).is_none());
}

#[test]
fn range_invalidation_forgets_an_open_smc_page() {
    let engine: Engine<MockBackend, WritableFrontend> = Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);
    let guest_rip = request.guest_rip;

    let _ = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("resolve_block failed: {err:?}"));
    let _ = engine
        .handle_smc_fault(guest_rip)
        .expect("tracked SMC fault should be handled");
    engine.invalidate_guest_range(guest_rip, guest_rip + code.len() as u64);

    assert!(engine.handle_smc_fault(guest_rip).is_none());
}

#[test]
fn smc_invalidate_all_unregisters_blocks() {
    let engine: Engine<MockBackend, TestFrontend> = Engine::new(
        MockBackend::default(),
        TestFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);

    let _ = match engine.resolve_block(request) {
        Ok(value) => value,
        Err(err) => panic!("resolve_block failed: {err:?}"),
    };

    engine.invalidate_all();
    assert!(SMC_UNPROTECT_COUNT.load(Ordering::Relaxed) >= 1);

    // After unregistration, fault on that address should be NotTracked
    assert!(engine.handle_smc_fault(request.guest_rip).is_none());
}

#[test]
fn reusable_range_invalidation_forgets_an_open_smc_page() {
    let engine: Engine<MockBackend, WritableFrontend> = Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);
    let guest_rip = request.guest_rip;
    let guest_end = guest_rip + code.len() as u64;

    let _ = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("resolve_block failed: {err:?}"));
    let prep = engine.begin_memory_protect(guest_rip, guest_end);
    assert!(prep.pinned && prep.restored);
    engine.end_memory_protect(guest_rip, guest_end, false);
    assert_eq!(
        engine.invalidate_guest_range_reusable(guest_rip, guest_end),
        0
    );

    assert!(engine.handle_smc_fault(guest_rip).is_none());
}

#[test]
fn engine_memory_protect_unmasks_and_pins_smc_write_guard() {
    let engine: Engine<MockBackend, WritableFrontend> = Engine::new(
        MockBackend::default(),
        WritableFrontend,
        smc_engine_config(),
        test_code_heap(),
    );
    let code = [0x90, 0xC3];
    let request = request_from_code(&code);
    let guest_rip = request.guest_rip;
    let guest_end = guest_rip + code.len() as u64;

    let _ = engine
        .resolve_block(request)
        .unwrap_or_else(|err| panic!("resolve_block failed: {err:?}"));
    assert!(engine.has_smc_write_guard(guest_rip));

    let prep = engine.begin_memory_protect(guest_rip, guest_end);
    assert!(prep.pinned && prep.restored);
    assert!(!engine.has_smc_write_guard(guest_rip));

    engine.end_memory_protect(guest_rip, guest_end, true);
    assert!(!engine.has_smc_write_guard(guest_rip));
    assert_eq!(
        engine.invalidate_guest_range_reusable(guest_rip, guest_end),
        0
    );
    assert!(engine.handle_smc_fault(guest_rip).is_none());
}
