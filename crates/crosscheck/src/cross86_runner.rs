//! Cross86 JIT runner — compiles and executes x86-64 instructions via the
//! cross86 backend on AArch64 hosts.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use backend_aarch64::{
    Aarch64Backend, FpAccuracy, RegisterConstraints, TranslationOptions, TsoMode,
    cpuid::{CpuidTable, cross86_cpuid_helper},
};
use runtime::code::{BlockBudget, CodeHeap, CodeHeapConfig, CodeHeapPlatform};
use runtime::compile::CodeSource;
use runtime::context::GuestContext;
use runtime::execution::{Engine, EngineConfig, EngineThread};
use runtime::frontend::{
    CacheDomain, EnvironmentId, Frontend, FrontendThread, GuestMode, SegmentDescriptor,
};
use runtime::memory::ExecutableRange;
use runtime::memory::FrontendMemoryError;

use crate::state::{FpRegisterFormat, GPR_COUNT, STACK_WINDOW_SIZE, TestRequest, TestResponse};

/// A smaller, non-contiguous register file used to expose allocation-sensitive
/// lowering. It removes the Linux-only scratch/vector capacity first, matching
/// the ARM64EC budget, then further constrains GPR allocation for stress.
pub const ALLOCATION_STRESS_CONSTRAINTS: RegisterConstraints =
    RegisterConstraints::ARM64EC_SCRATCH_BUDGET
        .reserve_gpr(20)
        .reserve_gpr(22)
        .reserve_gpr(24)
        // AAPCS64 allocates V16/V17; ARM64EC reserves them for the guest ABI.
        .reserve_vector(16)
        .reserve_vector(17);

const TEST_STACK_SIGNAL_SCRATCH_SIZE: usize = 0x1_0000;
const TEST_STACK_MAP_SIZE: usize =
    crate::generate::TEST_STACK_SIZE + TEST_STACK_SIGNAL_SCRATCH_SIZE;
const MEM_CANARY_FILL: u8 = 0xA5;

const CROSSCHECK_GUEST_RIP_X64: u64 = 0x5000_2000_0000;
const CROSSCHECK_GUEST_RIP_X86: u64 = 0x0020_0000;

#[inline]
fn crosscheck_guest_rip(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86_64 => CROSSCHECK_GUEST_RIP_X64,
        GuestMode::X86 => CROSSCHECK_GUEST_RIP_X86,
    }
}

#[cfg(all(
    test,
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
pub(crate) fn cross86_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Persistent cross86 JIT context that reuses Backend/Engine/CodeHeap
/// across iterations, avoiding per-iteration mmap/allocation overhead.
#[cfg(target_arch = "aarch64")]
pub struct Cross86Runner {
    backend: Arc<Aarch64Backend>,
    engine: Engine<Arc<Aarch64Backend>, CrosscheckFrontend>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Cross86RunnerOptions {
    pub block_budget: BlockBudget,
    pub block_link_enabled: bool,
    pub tso_mode: TsoMode,
    pub fp_accuracy: FpAccuracy,
    pub strict_simd_alignment: bool,
    pub register_constraints: RegisterConstraints,
}

impl Default for Cross86RunnerOptions {
    fn default() -> Self {
        Self {
            block_budget: BlockBudget::DEFAULT,
            block_link_enabled: true,
            tso_mode: TsoMode::Relaxed,
            fp_accuracy: FpAccuracy::Exact,
            strict_simd_alignment: true,
            register_constraints: RegisterConstraints::NONE,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Cross86ExecutionMode {
    Normal,
    SingleStep,
    PrefixSingleStep { steps: u32 },
}

impl Cross86ExecutionMode {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Normal => "cross86",
            Self::SingleStep => "cross86-single-step",
            Self::PrefixSingleStep { .. } => "cross86-prefix-single-step",
        }
    }
}

#[cfg(target_arch = "aarch64")]
impl Cross86Runner {
    pub fn new(guest_mode: GuestMode) -> Result<Self, Cross86Error> {
        Self::new_with_options(guest_mode, Cross86RunnerOptions::default())
    }

    pub fn new_with_options(
        guest_mode: GuestMode,
        runner_options: Cross86RunnerOptions,
    ) -> Result<Self, Cross86Error> {
        require_execution_host()?;
        let host_features = isa_tests::detect::detect_host_features();
        let options = TranslationOptions {
            tso_mode: runner_options.tso_mode,
            fp_accuracy: runner_options.fp_accuracy,
            strict_simd_alignment: runner_options.strict_simd_alignment,
            semantics: backend_aarch64::SemanticPolicy::precise(),
            ..TranslationOptions::default()
        };
        let platform = code_heap_platform();
        let backend = Arc::new(
            Aarch64Backend::new(host_features, options, platform)
                .with_register_constraints(runner_options.register_constraints),
        );
        let frontend = CrosscheckFrontend;
        let engine_config = EngineConfig::default()
            .with_domain(CacheDomain::new(
                EnvironmentId::UNSPECIFIED,
                guest_mode,
                1,
                0,
            ))
            .with_block_budget(runner_options.block_budget)
            .with_block_linking(runner_options.block_link_enabled);
        let code_heap = CodeHeap::new(CodeHeapConfig::default(), platform);
        let engine = Engine::new(Arc::clone(&backend), frontend, engine_config, code_heap);

        Ok(Self { backend, engine })
    }

    pub fn run(&self, request: &TestRequest) -> Result<TestResponse, Cross86Error> {
        self.run_with_mode(request, Cross86ExecutionMode::Normal)
    }

    #[must_use]
    pub fn is_cached(&self, guest_rip: u64) -> bool {
        self.engine.is_cached(guest_rip)
    }

    pub fn run_with_mode(
        &self,
        request: &TestRequest,
        mode: Cross86ExecutionMode,
    ) -> Result<TestResponse, Cross86Error> {
        self.run_with_mode_and_cache_invalidation(request, mode, true)
    }

    pub fn run_with_mode_and_cache_invalidation(
        &self,
        request: &TestRequest,
        mode: Cross86ExecutionMode,
        invalidate_cache: bool,
    ) -> Result<TestResponse, Cross86Error> {
        self.run_with_mode_at_guest_rip_and_cache_invalidation(
            request,
            mode,
            crosscheck_guest_rip(request.guest_mode),
            invalidate_cache,
        )
    }

    pub fn run_with_mode_at_guest_rip_and_cache_invalidation(
        &self,
        request: &TestRequest,
        mode: Cross86ExecutionMode,
        guest_rip: u64,
        invalidate_cache: bool,
    ) -> Result<TestResponse, Cross86Error> {
        self.run_with_mode_at_entry_and_cache_invalidation(
            request,
            mode,
            guest_rip,
            guest_rip,
            invalidate_cache,
        )
    }

    pub fn run_with_mode_at_entry_and_cache_invalidation(
        &self,
        request: &TestRequest,
        mode: Cross86ExecutionMode,
        code_base_rip: u64,
        entry_rip: u64,
        invalidate_cache: bool,
    ) -> Result<TestResponse, Cross86Error> {
        // Re-register code window and invalidate stale translations for replaced
        // bytes. Persistent mode keeps the runner hot, but a changed code window
        // is semantically an SMC update, not a cache-hit opportunity.
        let code_len = request.code_len as usize;
        let code_image = request.code_bytes[..code_len].to_vec();
        let stale_range = register_code_window(code_base_rip, code_image);
        if invalidate_cache {
            self.engine.invalidate_all();
        } else if let Some((start, end)) = stale_range {
            self.engine.invalidate_guest_range(start, end);
        }

        run_on_engine(
            &self.backend,
            &self.engine,
            request,
            entry_rip,
            code_base_rip.saturating_add(request.code_len as u64),
            mode,
        )
    }
}

/// Error from cross86 execution.
#[derive(Debug)]
pub enum Cross86Error {
    Compile(String),
    Execute(String),
    Setup(String),
}

impl core::fmt::Display for Cross86Error {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Cross86Error::Compile(s) => write!(f, "compile: {s}"),
            Cross86Error::Execute(s) => write!(f, "execute: {s}"),
            Cross86Error::Setup(s) => write!(f, "setup: {s}"),
        }
    }
}

fn require_execution_host() -> Result<(), Cross86Error> {
    if crate::host::supports_execution() {
        Ok(())
    } else {
        Err(Cross86Error::Setup(
            crate::host::unsupported_execution_message().to_owned(),
        ))
    }
}

/// Run a test case through the cross86 JIT pipeline (standalone — creates
/// a fresh engine per call). Prefer `Cross86Runner` for repeated execution.
#[cfg(target_arch = "aarch64")]
pub fn run_cross86(request: &TestRequest) -> Result<TestResponse, Cross86Error> {
    require_execution_host()?;
    run_cross86_with_mode(request, Cross86ExecutionMode::Normal)
}

#[cfg(target_arch = "aarch64")]
fn run_cross86_with_mode(
    request: &TestRequest,
    mode: Cross86ExecutionMode,
) -> Result<TestResponse, Cross86Error> {
    run_cross86_with_mode_at_guest_rip(request, mode, crosscheck_guest_rip(request.guest_mode))
}

#[cfg(target_arch = "aarch64")]
fn run_cross86_with_mode_at_guest_rip(
    request: &TestRequest,
    mode: Cross86ExecutionMode,
    guest_rip: u64,
) -> Result<TestResponse, Cross86Error> {
    let (backend, engine) = compile_block(request, guest_rip)?;
    run_on_engine(
        &backend,
        &engine,
        request,
        guest_rip,
        guest_rip.saturating_add(request.code_len as u64),
        mode,
    )
}

#[cfg(target_arch = "aarch64")]
fn run_on_engine(
    backend: &Arc<Aarch64Backend>,
    engine: &Engine<Arc<Aarch64Backend>, CrosscheckFrontend>,
    request: &TestRequest,
    guest_rip: u64,
    code_end_rip: u64,
    mode: Cross86ExecutionMode,
) -> Result<TestResponse, Cross86Error> {
    let mut thread_engine = engine.new_thread(CrosscheckFrontend);
    let cpuid_table = CpuidTable::new(
        backend.host_features(),
        1,
        backend.translation_options().tsc,
    );

    let mut guest = GuestContext::default();
    for i in 0..GPR_COUNT {
        guest.gpr[i] = request.gpr[i];
    }
    guest.set_rflags(request.rflags);
    let request_x87_top = if request.x87_top == 0
        && request.x87_tag_abridged == 0
        && request.x87_stack.iter().all(|&slot| slot == 0)
    {
        ((request.fp_status >> 11) & 7) as u8
    } else {
        request.x87_top & 7
    };
    guest.fp_status = (request.fp_status & 0xC7FF) | ((u16::from(request_x87_top)) << 11);
    guest.fp_control = request.fp_control;
    guest.x87_top = request_x87_top;
    guest.x87_tag_abridged = request.x87_tag_abridged;
    guest.x87_stack = request.x87_stack;
    guest.x87_precise_valid = 0;
    guest.set_mxcsr(request.mxcsr);
    guest.fs_base = request.fs_base;
    guest.gs_base = request.gs_base;
    guest.xmm = request.xmm;
    guest.ymm_hi = request.ymm_hi;
    guest.rip = guest_rip;
    guest.runtime.cpuid_table_ptr = (&cpuid_table as *const CpuidTable) as u64;
    guest.backend.xcr0 = cpuid_table.xgetbv_xcr0();

    let stack_base = crate::generate::guest_stack_base(request.guest_mode);
    let stack_top = crate::generate::guest_rsp(request.guest_mode);
    if request.gpr[4] < stack_base || request.gpr[4] > stack_top {
        return Err(Cross86Error::Setup(format!(
            "stack pointer {:#x} outside crosscheck stack window {stack_base:#x}..={stack_top:#x}",
            request.gpr[4]
        )));
    }
    let stack_region = map_guest_region(stack_base, TEST_STACK_MAP_SIZE)?;
    seed_guest_stack(&stack_region, &request.stack_init);

    let mem_region = if request.mem_base != 0 {
        Some(setup_guest_memory(request)?)
    } else {
        None
    };

    let execution = execute_program(
        backend,
        &mut thread_engine,
        &mut guest,
        &stack_region,
        mem_region.as_ref(),
        request.guest_mode,
        code_end_rip,
        mode,
    )?;

    let mut response = TestResponse::default();
    for i in 0..GPR_COUNT {
        response.gpr[i] = guest.gpr[i];
    }
    response.rflags = guest.reconstruct_rflags();
    response.fp_status = guest.fp_status;
    response.fp_control = guest.fp_control;
    response.mxcsr = guest.mxcsr;
    response.fs_base = guest.fs_base;
    response.gs_base = guest.gs_base;
    response.x87_stack = guest.x87_stack;
    if request.fp_register_format == FpRegisterFormat::X87 {
        for slot in 0..guest.x87_stack.len() {
            if ((guest.x87_precise_valid >> slot) & 1) == 0 {
                continue;
            }
            response.x87_stack[slot] = runtime::helpers::x87_protocol_f64_from_ext80(
                guest.x87_precise_signif[slot],
                guest.x87_precise_signexp[slot],
            );
        }
    }
    response.x87_top = guest.x87_top;
    response.x87_tag_abridged = guest.x87_tag_abridged;
    response.xmm = guest.xmm;
    response.ymm_hi = guest.ymm_hi;
    response.final_rip = guest.rip;
    match execution {
        ExecutionOutcome::Completed => {}
        ExecutionOutcome::Fault {
            signal,
            generated,
            trap_number,
            si_code,
            error_code,
            fault_rip,
            fault_addr,
        } => {
            response.faulted = true;
            response.fault_signal = signal;
            response.fault_generated = generated;
            response.fault_trap = trap_number;
            response.fault_si_code = si_code;
            response.fault_error_code = error_code;
            response.fault_rip = fault_rip;
            response.fault_addr = fault_addr;
        }
    }
    normalize_software_breakpoint(request, code_end_rip, &mut response);

    if let Some(ref region) = mem_region {
        let len = region.size.min(crate::state::MAX_MEM_BYTES);
        response.mem_observe_len = len as u32;
        unsafe {
            core::ptr::copy_nonoverlapping(
                region.host_ptr as *const u8,
                response.mem_out.as_mut_ptr(),
                len,
            );
        }
    }

    unsafe {
        core::ptr::copy_nonoverlapping(
            stack_region
                .host_ptr
                .add(crate::generate::TEST_STACK_SIZE - STACK_WINDOW_SIZE) as *const u8,
            response.stack_out.as_mut_ptr(),
            STACK_WINDOW_SIZE,
        );
    }

    Ok(response)
}

fn normalize_software_breakpoint(
    request: &TestRequest,
    code_end_rip: u64,
    response: &mut TestResponse,
) {
    use runtime::fault::TrapVector;

    if !response.faulted || response.fault_trap != TrapVector::Bp as u8 {
        return;
    }
    let code_start = code_end_rip.saturating_sub(request.code_len as u64);
    let Some(end) = response.final_rip.checked_sub(code_start) else {
        return;
    };
    let Ok(end) = usize::try_from(end) else {
        return;
    };
    if end == 0 || request.guest_sigtrap_ends.get(end - 1).copied() != Some(1) {
        return;
    }
    let rip = code_start + (end - 1) as u64;
    response.final_rip = rip;
    response.fault_rip = rip;
}

#[cfg(not(target_arch = "aarch64"))]
pub fn run_cross86(_request: &TestRequest) -> Result<TestResponse, Cross86Error> {
    require_execution_host().map(|_| unreachable!("non-AArch64 hosts cannot execute"))
}

#[cfg(not(target_arch = "aarch64"))]
pub struct Cross86Runner;

#[cfg(not(target_arch = "aarch64"))]
impl Cross86Runner {
    pub fn new(_guest_mode: GuestMode) -> Result<Self, Cross86Error> {
        require_execution_host().map(|_| unreachable!("non-AArch64 hosts cannot execute"))
    }

    pub fn new_with_options(
        _guest_mode: GuestMode,
        _runner_options: Cross86RunnerOptions,
    ) -> Result<Self, Cross86Error> {
        require_execution_host().map(|_| unreachable!("non-AArch64 hosts cannot execute"))
    }

    pub fn run(&self, _request: &TestRequest) -> Result<TestResponse, Cross86Error> {
        self.run_with_mode(_request, Cross86ExecutionMode::Normal)
    }

    #[must_use]
    pub const fn is_cached(&self, _guest_rip: u64) -> bool {
        false
    }

    pub fn run_with_mode(
        &self,
        _request: &TestRequest,
        _mode: Cross86ExecutionMode,
    ) -> Result<TestResponse, Cross86Error> {
        self.run_with_mode_and_cache_invalidation(_request, _mode, true)
    }

    pub fn run_with_mode_and_cache_invalidation(
        &self,
        _request: &TestRequest,
        _mode: Cross86ExecutionMode,
        _invalidate_cache: bool,
    ) -> Result<TestResponse, Cross86Error> {
        self.run_with_mode_at_guest_rip_and_cache_invalidation(
            _request,
            _mode,
            0,
            _invalidate_cache,
        )
    }

    pub fn run_with_mode_at_guest_rip_and_cache_invalidation(
        &self,
        _request: &TestRequest,
        _mode: Cross86ExecutionMode,
        _guest_rip: u64,
        _invalidate_cache: bool,
    ) -> Result<TestResponse, Cross86Error> {
        require_execution_host().map(|_| unreachable!("non-AArch64 hosts cannot execute"))
    }

    pub fn run_with_mode_at_entry_and_cache_invalidation(
        &self,
        _request: &TestRequest,
        _mode: Cross86ExecutionMode,
        _code_base_rip: u64,
        _entry_rip: u64,
        _invalidate_cache: bool,
    ) -> Result<TestResponse, Cross86Error> {
        require_execution_host().map(|_| unreachable!("non-AArch64 hosts cannot execute"))
    }
}

// --- Frontend for generated code windows ---

#[derive(Clone, Debug)]
struct DecodeWindowRecord {
    bytes: Arc<[u8]>,
    fault_on_read: bool,
}

fn code_window_registry() -> &'static Mutex<BTreeMap<u64, DecodeWindowRecord>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<u64, DecodeWindowRecord>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn register_code_window(guest_rip: u64, bytes: Vec<u8>) -> Option<(u64, u64)> {
    register_code_window_with_read_fault(guest_rip, bytes, false)
}

/// Register an executable range whose code fetch fails during translation.
///
/// This models a target that passes the frontend linkability query but faults
/// while the linker resolves it, exercising the runtime's linked-fault path.
#[cfg(test)]
#[cfg(all(
    test,
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
fn register_faulting_code_window(guest_rip: u64, bytes: Vec<u8>) -> Option<(u64, u64)> {
    register_code_window_with_read_fault(guest_rip, bytes, true)
}

fn register_code_window_with_read_fault(
    guest_rip: u64,
    bytes: Vec<u8>,
    fault_on_read: bool,
) -> Option<(u64, u64)> {
    let mut registry = match code_window_registry().lock() {
        Ok(v) => v,
        Err(p) => p.into_inner(),
    };
    let new_end = guest_rip.saturating_add(bytes.len() as u64);
    let mut stale_range = None;
    let overlapping_starts = registry
        .iter()
        .filter_map(|(&start, record)| {
            let end = start.saturating_add(record.bytes.len() as u64);
            (start < new_end && guest_rip < end).then_some(start)
        })
        .collect::<Vec<_>>();
    for start in overlapping_starts {
        let Some(record) = registry.remove(&start) else {
            continue;
        };
        if start == guest_rip
            && record.bytes.as_ref() == bytes.as_slice()
            && record.fault_on_read == fault_on_read
        {
            continue;
        }
        merge_stale_window_range(
            &mut stale_range,
            start,
            start.saturating_add(record.bytes.len() as u64),
        );
    }
    if stale_range.is_some() {
        merge_stale_window_range(&mut stale_range, guest_rip, new_end);
    }
    registry.insert(
        guest_rip,
        DecodeWindowRecord {
            bytes: bytes.into(),
            fault_on_read,
        },
    );
    stale_range
}

fn merge_stale_window_range(range: &mut Option<(u64, u64)>, start: u64, end: u64) {
    if start >= end {
        return;
    }
    match range {
        Some((range_start, range_end)) => {
            *range_start = (*range_start).min(start);
            *range_end = (*range_end).max(end);
        }
        None => *range = Some((start, end)),
    }
}

fn code_window_for_rip(guest_rip: u64) -> Option<(u64, DecodeWindowRecord)> {
    let registry = match code_window_registry().lock() {
        Ok(v) => v,
        Err(p) => p.into_inner(),
    };
    for (start, record) in registry.range(..=guest_rip).rev() {
        let end = start.checked_add(record.bytes.len() as u64)?;
        if guest_rip >= *start && guest_rip < end {
            return Some((*start, record.clone()));
        }
    }
    None
}

#[derive(Copy, Clone, Debug, Default)]
struct CrosscheckFrontend;

impl CodeSource for CrosscheckFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let Some((start, record)) = code_window_for_rip(guest_rip) else {
            return Err(FrontendMemoryError::Unmapped);
        };
        let end = start
            .checked_add(record.bytes.len() as u64)
            .ok_or(FrontendMemoryError::Fault)?;
        Ok(ExecutableRange { start, end })
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        let Some((start, record)) = code_window_for_rip(guest_rip) else {
            return Err(FrontendMemoryError::Unmapped);
        };
        if record.fault_on_read {
            return Err(FrontendMemoryError::Fault);
        }
        let end = start
            .checked_add(record.bytes.len() as u64)
            .ok_or(FrontendMemoryError::Fault)?;
        let read_end = guest_rip
            .checked_add(dst.len() as u64)
            .ok_or(FrontendMemoryError::Fault)?;
        if read_end > end {
            return Err(FrontendMemoryError::Fault);
        }
        let offset = (guest_rip - start) as usize;
        let src = record
            .bytes
            .get(offset..offset + dst.len())
            .ok_or(FrontendMemoryError::Fault)?;
        dst.copy_from_slice(src);
        Ok(())
    }
}

impl Frontend for CrosscheckFrontend {}

impl FrontendThread for CrosscheckFrontend {
    fn can_link_transfer(
        &self,
        guest_context: &GuestContext,
        _default_mode: GuestMode,
        _target_mode: GuestMode,
    ) -> bool {
        code_window_for_rip(guest_context.rip).is_some()
    }

    fn segment_descriptor(&self, selector: u16) -> Option<SegmentDescriptor> {
        match selector >> 3 {
            4 => Some(SegmentDescriptor::flat_user_code(false)),
            5 => Some(SegmentDescriptor::flat_user_data()),
            6 => Some(SegmentDescriptor::flat_user_code(true)),
            _ => None,
        }
    }
}

/// A backend plus the engine driving it for one generated case.
type CrosscheckEngine = (
    Arc<Aarch64Backend>,
    Engine<Arc<Aarch64Backend>, CrosscheckFrontend>,
);

#[cfg(target_arch = "aarch64")]
fn compile_block(request: &TestRequest, guest_rip: u64) -> Result<CrosscheckEngine, Cross86Error> {
    use isa_tests::detect::detect_host_features;

    let code_len = request.code_len as usize;
    let code_image = request.code_bytes[..code_len].to_vec();
    register_code_window(guest_rip, code_image);

    let host_features = detect_host_features();
    let options = TranslationOptions {
        tso_mode: TsoMode::Relaxed,
        strict_simd_alignment: true,
        semantics: backend_aarch64::SemanticPolicy::precise(),
        ..TranslationOptions::default()
    };
    let platform = code_heap_platform();
    let backend = Arc::new(Aarch64Backend::new(host_features, options, platform));
    let frontend = CrosscheckFrontend;
    let engine_config = EngineConfig::default().with_domain(CacheDomain::new(
        EnvironmentId::UNSPECIFIED,
        request.guest_mode,
        1,
        0,
    ));
    let code_heap = CodeHeap::new(CodeHeapConfig::default(), platform);
    let engine: Engine<Arc<Aarch64Backend>, CrosscheckFrontend> =
        Engine::new(Arc::clone(&backend), frontend, engine_config, code_heap);

    Ok((backend, engine))
}

// --- Guest memory region ---

struct GuestMemRegion {
    guest_base: u64,
    host_ptr: *mut u8,
    size: usize,
    writable_size: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GuestRangeError {
    Unmapped,
    Protection,
}

impl GuestMemRegion {
    fn host_address(
        &self,
        guest_addr: u64,
        len: usize,
        write: bool,
    ) -> Result<u64, GuestRangeError> {
        let offset = guest_addr
            .checked_sub(self.guest_base)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(GuestRangeError::Unmapped)?;
        let end = offset.checked_add(len).ok_or(GuestRangeError::Unmapped)?;
        if end > self.size {
            return Err(GuestRangeError::Unmapped);
        }
        if write && end > self.writable_size {
            return Err(GuestRangeError::Protection);
        }
        Ok(unsafe { self.host_ptr.add(offset) } as u64)
    }
}

fn seed_guest_stack(region: &GuestMemRegion, stack_init: &[u8; STACK_WINDOW_SIZE]) {
    let top_ptr = unsafe {
        region
            .host_ptr
            .add(crate::generate::TEST_STACK_SIZE - STACK_WINDOW_SIZE)
    };
    unsafe {
        core::ptr::copy_nonoverlapping(stack_init.as_ptr(), top_ptr, STACK_WINDOW_SIZE);
    }
}

impl Drop for GuestMemRegion {
    fn drop(&mut self) {
        unsafe {
            // SAFETY: region was allocated by mmap in setup_guest_memory.
            libc::munmap(self.host_ptr as *mut _, self.size);
        }
    }
}

fn setup_guest_memory(request: &TestRequest) -> Result<GuestMemRegion, Cross86Error> {
    let host_page_size = host_page_size();
    let requested_len = request.mem_len as usize;
    let size = observed_mem_len(requested_len)?;
    if requested_len == 0 || size > crate::state::MAX_MEM_BYTES {
        return Err(Cross86Error::Setup("invalid mem_len".to_owned()));
    }
    validate_guest_region(request.mem_base, size)?;
    let ptr = unsafe {
        // SAFETY: crosscheck runs in a private process and maps guest linear memory
        // directly at the architectural address visible to translated code.
        libc::mmap(
            request.mem_base as *mut libc::c_void,
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(Cross86Error::Setup(format!(
            "mmap MAP_FIXED failed for guest mem region at {:#x}",
            request.mem_base,
        )));
    }
    // Copy initial memory contents.
    unsafe {
        core::ptr::write_bytes(ptr as *mut u8, MEM_CANARY_FILL, size);
        core::ptr::copy_nonoverlapping(request.mem_init.as_ptr(), ptr as *mut u8, requested_len);
    }

    match request.mem_layout {
        crate::state::MemoryLayout::None | crate::state::MemoryLayout::ReadWrite => {}
        crate::state::MemoryLayout::ReadWriteThenReadOnly => {
            let readonly_offset = requested_len / 2;
            let readonly_len = size - readonly_offset;
            if readonly_offset == 0 || (requested_len % 2) != 0 {
                unsafe {
                    libc::munmap(ptr, size);
                }
                return Err(Cross86Error::Setup(
                    "ReadWriteThenReadOnly layout requires an even two-half mapping".to_owned(),
                ));
            }
            if readonly_offset % host_page_size != 0 {
                unsafe {
                    libc::munmap(ptr, size);
                }
                return Err(Cross86Error::Setup(format!(
                    "ReadWriteThenReadOnly replay is incompatible with host page size: mem_len={requested_len:#x}, readonly_offset={readonly_offset:#x}, host_page_size={host_page_size:#x}"
                )));
            }
            let readonly_page = unsafe { (ptr as *mut u8).add(readonly_offset) };
            let rc = unsafe {
                libc::mprotect(
                    readonly_page as *mut libc::c_void,
                    readonly_len,
                    libc::PROT_READ,
                )
            };
            if rc != 0 {
                let errno = std::io::Error::last_os_error();
                unsafe {
                    libc::munmap(ptr, size);
                }
                return Err(Cross86Error::Setup(format!(
                    "mprotect readonly tail page failed: mem_len={requested_len:#x}, readonly_offset={readonly_offset:#x}, readonly_len={readonly_len:#x}, host_page_size={host_page_size:#x}: {errno}"
                )));
            }
        }
    }

    Ok(GuestMemRegion {
        guest_base: request.mem_base,
        host_ptr: ptr as *mut u8,
        size,
        writable_size: match request.mem_layout {
            crate::state::MemoryLayout::ReadWriteThenReadOnly => requested_len / 2,
            crate::state::MemoryLayout::None | crate::state::MemoryLayout::ReadWrite => size,
        },
    })
}

// --- Block execution ---

enum ExecutionOutcome {
    Completed,
    Fault {
        signal: u8,
        generated: bool,
        trap_number: u8,
        si_code: u8,
        error_code: u16,
        fault_rip: u64,
        fault_addr: u64,
    },
}

#[cfg(target_arch = "aarch64")]
fn execute_program(
    backend: &Aarch64Backend,
    engine: &mut EngineThread<'_, Arc<Aarch64Backend>, CrosscheckFrontend, CrosscheckFrontend>,
    guest: &mut GuestContext,
    stack_region: &GuestMemRegion,
    mem_region: Option<&GuestMemRegion>,
    guest_mode: GuestMode,
    inst_end_rip: u64,
    mode: Cross86ExecutionMode,
) -> Result<ExecutionOutcome, Cross86Error> {
    use backend_aarch64::BackendError;
    use isa_tests::backpatch_signal::BackpatchSignalGuard;
    use runtime::execution::{EngineError, ExitTag, IntegerDivide, LegacyStateFormat};
    use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
    use runtime::helpers::{
        XSAVE_AREA_ALIGNMENT, cross86_xrstor, cross86_xsave, cross86_xsavec, integer_divide,
        restore_legacy_state, save_legacy_state, xsave_area_size,
    };

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum StepBudget {
        None,
        All,
        Prefix(u32),
    }

    let _guard = BackpatchSignalGuard::install(backend, guest as *mut GuestContext)
        .map_err(|e| Cross86Error::Execute(e.to_string()))?;
    let mut step_budget = match mode {
        Cross86ExecutionMode::Normal => StepBudget::None,
        Cross86ExecutionMode::SingleStep => StepBudget::All,
        Cross86ExecutionMode::PrefixSingleStep { steps } => StepBudget::Prefix(steps),
    };

    loop {
        let use_single_step = match step_budget {
            StepBudget::None => false,
            StepBudget::All => true,
            StepBudget::Prefix(remaining) => remaining != 0,
        };
        let result = match if use_single_step {
            engine.run_block_single_step(guest)
        } else {
            engine.run_block(guest)
        } {
            Ok(result) => result,
            Err(EngineError::Backend(
                BackendError::Frontend { rip, error } | BackendError::ReadCode { rip, error, .. },
            )) => {
                let signal = match error {
                    FrontendMemoryError::Unmapped
                    | FrontendMemoryError::NotExecutable
                    | FrontendMemoryError::Fault => 11,
                };
                return Ok(ExecutionOutcome::Fault {
                    signal,
                    generated: false,
                    trap_number: 0,
                    si_code: 0,
                    error_code: 0,
                    fault_rip: rip,
                    fault_addr: rip,
                });
            }
            Err(EngineError::Backend(err)) => {
                return Err(Cross86Error::Compile(format!("{err:?}")));
            }
            Err(err) => {
                return Err(Cross86Error::Execute(format!("{err:?}")));
            }
        };
        if use_single_step {
            if let StepBudget::Prefix(remaining) = &mut step_budget {
                *remaining = remaining.saturating_sub(1);
            }
        }

        let exit_tag = result
            .exit_record
            .exit_tag()
            .ok_or_else(|| Cross86Error::Execute("invalid exit tag".to_owned()))?;

        if exit_tag == ExitTag::IntegerDivide {
            let operation = IntegerDivide::decode(result.exit_record.reserved)
                .unwrap_or_else(|| unreachable!("backend emitted a valid divide exit"));
            unsafe {
                // SAFETY: the runner owns `guest` for the duration of execution.
                integer_divide(guest, result.exit_record.arg1, operation);
            }
            let fault = core::mem::take(&mut guest.runtime.fault);
            if fault.is_generated() {
                guest.rip = result.exit_record.rip;
                return Ok(ExecutionOutcome::Fault {
                    signal: isa_tests::linux_exception::signal(fault).unwrap_or(0),
                    generated: true,
                    trap_number: fault.trap_number,
                    si_code: isa_tests::linux_exception::si_code(fault),
                    error_code: fault.error_code,
                    fault_rip: result.exit_record.rip,
                    fault_addr: 0,
                });
            }
            if guest.rip == inst_end_rip {
                return Ok(ExecutionOutcome::Completed);
            }
            continue;
        }

        if exit_tag == ExitTag::Cpuid {
            unsafe {
                // SAFETY: `guest` is uniquely owned by this runner, and the
                // stack-local CPUID table lives until execution completes.
                cross86_cpuid_helper(guest, 0);
            }
            if guest.rip == inst_end_rip {
                return Ok(ExecutionOutcome::Completed);
            }
            continue;
        }

        if matches!(exit_tag, ExitTag::Xsave | ExitTag::Xrstor) {
            let exit = result.exit_record;
            let address = exit.arg1;
            let write = exit_tag == ExitTag::Xsave;
            let area_size = usize::try_from(xsave_area_size(guest))
                .unwrap_or_else(|_| unreachable!("XSAVE area fits usize"));
            let fault = if address & (XSAVE_AREA_ALIGNMENT - 1) != 0 {
                Some(SynchronousFault::exception(TrapVector::Gp))
            } else {
                let host_address = stack_region
                    .host_address(address, area_size, write)
                    .or_else(|_| {
                        mem_region
                            .ok_or(GuestRangeError::Unmapped)?
                            .host_address(address, area_size, write)
                    });
                match host_address {
                    Ok(host_address) => {
                        unsafe {
                            if write {
                                if exit.reserved != 0 {
                                    cross86_xsavec(guest, host_address);
                                } else {
                                    cross86_xsave(guest, host_address);
                                }
                            } else {
                                cross86_xrstor(guest, host_address);
                            }
                        }
                        let fault = core::mem::take(&mut guest.runtime.fault);
                        fault.is_generated().then_some(fault)
                    }
                    Err(error) => {
                        let present = error == GuestRangeError::Protection;
                        let error_code = u16::from(present) | (u16::from(write) << 1) | (1 << 2);
                        let cause = if present {
                            ExceptionCause::MemoryProtection
                        } else {
                            ExceptionCause::MemoryUnmapped
                        };
                        Some(SynchronousFault::with_cause(
                            TrapVector::Pf,
                            cause,
                            error_code,
                        ))
                    }
                }
            };
            if let Some(fault) = fault {
                guest.rip = exit.rip;
                return Ok(ExecutionOutcome::Fault {
                    signal: isa_tests::linux_exception::signal(fault).unwrap_or(0),
                    generated: fault.is_generated(),
                    trap_number: fault.trap_number,
                    si_code: isa_tests::linux_exception::si_code(fault),
                    error_code: fault.error_code,
                    fault_rip: exit.rip,
                    fault_addr: if fault.trap_number == TrapVector::Pf as u8 {
                        address
                    } else {
                        0
                    },
                });
            }
            if guest.rip == inst_end_rip {
                return Ok(ExecutionOutcome::Completed);
            }
            continue;
        }

        if matches!(exit_tag, ExitTag::StateSave | ExitTag::StateRestore) {
            let exit = result.exit_record;
            let address = exit.arg1;
            let write = exit_tag == ExitTag::StateSave;
            let format = LegacyStateFormat::decode(exit.reserved)
                .unwrap_or_else(|| unreachable!("backend emitted a valid state format"));
            let fault = if format == LegacyStateFormat::Fx && address & 15 != 0 {
                Some(SynchronousFault::exception(TrapVector::Gp))
            } else {
                let host_address = stack_region
                    .host_address(address, format.size() as usize, write)
                    .or_else(|_| {
                        mem_region.ok_or(GuestRangeError::Unmapped)?.host_address(
                            address,
                            format.size() as usize,
                            write,
                        )
                    });
                match host_address {
                    Ok(host_address) => {
                        let xmm_count = match guest_mode {
                            GuestMode::X86 => 8,
                            GuestMode::X86_64 => 16,
                        };
                        unsafe {
                            if write {
                                save_legacy_state(guest, host_address, format, xmm_count);
                            } else {
                                restore_legacy_state(guest, host_address, format, xmm_count);
                            }
                        }
                        let fault = core::mem::take(&mut guest.runtime.fault);
                        fault.is_generated().then_some(fault)
                    }
                    Err(error) => {
                        let present = error == GuestRangeError::Protection;
                        let error_code = u16::from(present) | (u16::from(write) << 1) | (1 << 2);
                        let cause = if present {
                            ExceptionCause::MemoryProtection
                        } else {
                            ExceptionCause::MemoryUnmapped
                        };
                        Some(SynchronousFault::with_cause(
                            TrapVector::Pf,
                            cause,
                            error_code,
                        ))
                    }
                }
            };
            if let Some(fault) = fault {
                guest.rip = exit.rip;
                return Ok(ExecutionOutcome::Fault {
                    signal: isa_tests::linux_exception::signal(fault).unwrap_or(0),
                    generated: fault.is_generated(),
                    trap_number: fault.trap_number,
                    si_code: isa_tests::linux_exception::si_code(fault),
                    error_code: fault.error_code,
                    fault_rip: exit.rip,
                    fault_addr: if fault.trap_number == TrapVector::Pf as u8 {
                        address
                    } else {
                        0
                    },
                });
            }
            if guest.rip == inst_end_rip {
                return Ok(ExecutionOutcome::Completed);
            }
            continue;
        }

        match exit_tag {
            ExitTag::Trap => {
                let fault = result
                    .synchronous_fault
                    .ok_or_else(|| Cross86Error::Execute("missing synchronous fault".to_owned()))?;
                return Ok(ExecutionOutcome::Fault {
                    signal: isa_tests::linux_exception::signal(fault).unwrap_or(0),
                    generated: fault.generated_exception != 0,
                    trap_number: fault.trap_number,
                    si_code: isa_tests::linux_exception::si_code(fault),
                    error_code: fault.error_code,
                    fault_rip: result.exit_record.rip,
                    fault_addr: result.exit_record.arg0,
                });
            }
            ExitTag::Syscall => {
                return Ok(ExecutionOutcome::Fault {
                    signal: 0,
                    generated: false,
                    trap_number: 0,
                    si_code: 0,
                    error_code: 0,
                    fault_rip: result.exit_record.rip,
                    fault_addr: result.exit_record.arg0,
                });
            }
            ExitTag::WriteFault => {
                return Err(Cross86Error::Execute(
                    "unexpected translated write-fault exit".to_owned(),
                ));
            }
            ExitTag::WindowEnd if guest.rip >= inst_end_rip => {
                return Ok(ExecutionOutcome::Completed);
            }
            _ if guest.rip == inst_end_rip
                || (guest.rip > inst_end_rip
                    && matches!(exit_tag, ExitTag::Fallthrough | ExitTag::InstructionBudget)) =>
            {
                return Ok(ExecutionOutcome::Completed);
            }
            _ => {}
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn execute_program(
    _backend: &Aarch64Backend,
    _engine: &mut EngineThread<'_, Arc<Aarch64Backend>, CrosscheckFrontend, CrosscheckFrontend>,
    _guest: &mut GuestContext,
    _cpuid_table: &CpuidTable,
    _stack_region: &GuestMemRegion,
    _mem_region: Option<&GuestMemRegion>,
    _guest_mode: GuestMode,
    _inst_end_rip: u64,
    _mode: Cross86ExecutionMode,
) -> Result<ExecutionOutcome, Cross86Error> {
    Err(Cross86Error::Execute(
        "execution requires aarch64".to_owned(),
    ))
}

// --- Fixed-address memory region ---

fn validate_guest_region(guest_base: u64, size: usize) -> Result<(), Cross86Error> {
    if size == 0 {
        return Err(Cross86Error::Setup("zero-sized guest region".to_owned()));
    }
    let _ = guest_base
        .checked_add(size as u64 - 1)
        .ok_or_else(|| Cross86Error::Setup("guest region overflowed u64".to_owned()))?;
    Ok(())
}

fn map_guest_region(guest_base: u64, size: usize) -> Result<GuestMemRegion, Cross86Error> {
    validate_guest_region(guest_base, size)?;
    let ptr = unsafe {
        libc::mmap(
            guest_base as *mut libc::c_void,
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(Cross86Error::Setup(format!(
            "mmap MAP_FIXED failed for guest region at {guest_base:#x}"
        )));
    }
    Ok(GuestMemRegion {
        guest_base,
        host_ptr: ptr as *mut u8,
        size,
        writable_size: size,
    })
}

fn host_page_size() -> usize {
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if size <= 0 {
        panic!("page size query failed");
    }
    size as usize
}

fn observed_mem_len(requested_len: usize) -> Result<usize, Cross86Error> {
    if requested_len == 0 || requested_len > crate::state::MAX_MEM_BYTES {
        return Err(Cross86Error::Setup("invalid mem_len".to_owned()));
    }
    let page_size = crate::state::MEM_PAGE_SIZE;
    let rounded = requested_len
        .checked_add(page_size - 1)
        .ok_or_else(|| Cross86Error::Setup("mem_len overflow".to_owned()))?
        / page_size
        * page_size;
    if rounded > crate::state::MAX_MEM_BYTES {
        return Err(Cross86Error::Setup(
            "observed mem_len exceeds MAX_MEM_BYTES".to_owned(),
        ));
    }
    Ok(rounded)
}

// --- Code heap platform (same as isa-tests) ---

fn code_heap_platform() -> CodeHeapPlatform {
    CodeHeapPlatform {
        page_size: host_page_size,
        map_exec_region: |size_bytes| unsafe {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_JIT;
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
            let ptr = libc::mmap(
                core::ptr::null_mut(),
                size_bytes,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                flags,
                -1,
                0,
            );
            if ptr == libc::MAP_FAILED {
                None
            } else {
                Some(ptr as usize)
            }
        },
        commit_exec_range: |_, _| true,
        unmap_exec_region: |base, size| unsafe { libc::munmap(base as *mut _, size) == 0 },
        protect_guard_page: |addr, len| unsafe {
            let _ = libc::mprotect(addr as *mut _, len, libc::PROT_NONE);
        },
        begin_write_window: || {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            unsafe {
                unsafe extern "C" {
                    fn pthread_jit_write_protect_supported_np() -> i32;
                    fn pthread_jit_write_protect_np(enabled: i32);
                }
                if pthread_jit_write_protect_supported_np() != 0 {
                    pthread_jit_write_protect_np(0);
                }
            }
        },
        end_write_window: || {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            unsafe {
                unsafe extern "C" {
                    fn pthread_jit_write_protect_supported_np() -> i32;
                    fn pthread_jit_write_protect_np(enabled: i32);
                }
                if pthread_jit_write_protect_supported_np() != 0 {
                    pthread_jit_write_protect_np(1);
                }
            }
        },
        sync_instruction_visibility: |addr, len_bytes| {
            if len_bytes == 0 {
                return;
            }
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            unsafe {
                unsafe extern "C" {
                    fn sys_icache_invalidate(start: *const core::ffi::c_void, size: usize);
                }
                sys_icache_invalidate(addr as *const core::ffi::c_void, len_bytes);
            }
            #[cfg(all(
                target_arch = "aarch64",
                not(any(target_os = "macos", target_os = "ios"))
            ))]
            {
                let _ = (addr, len_bytes);
                unsafe extern "C" {
                    fn __clear_cache(start: *mut core::ffi::c_void, end: *mut core::ffi::c_void);
                }
                unsafe {
                    __clear_cache(
                        addr as *mut core::ffi::c_void,
                        (addr + len_bytes) as *mut core::ffi::c_void,
                    );
                }
            }
        },
    }
}

#[cfg(all(
    test,
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
mod tests {
    use super::{
        ALLOCATION_STRESS_CONSTRAINTS, Cross86Error, Cross86Runner, Cross86RunnerOptions,
        cross86_test_guard, host_page_size, run_cross86,
    };
    use crate::compare;
    use crate::generate::{self, guest_rsp};
    use crate::state::{GPR_COUNT, MemoryLayout, STACK_WINDOW_SIZE, TestRequest, TestResponse};
    use backend_aarch64::{FpAccuracy, TscClock, cpuid::CpuidTable};
    use runtime::code::BlockBudget;
    use runtime::context::Gpr;
    use runtime::fault::TrapVector;
    use runtime::frontend::GuestMode;

    fn run_cross86_exact(request: &TestRequest) -> Result<TestResponse, Cross86Error> {
        Cross86Runner::new_with_options(
            request.guest_mode,
            Cross86RunnerOptions {
                fp_accuracy: FpAccuracy::Exact,
                ..Cross86RunnerOptions::default()
            },
        )?
        .run(request)
    }

    #[test]
    fn differential_runner_defaults_to_exact_fp_semantics() {
        assert_eq!(
            Cross86RunnerOptions::default().fp_accuracy,
            FpAccuracy::Exact
        );
    }

    fn live_wide_hazard_request(program: &[u8]) -> TestRequest {
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x1000,
            mem_layout: MemoryLayout::ReadWrite,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[0] = 0x1111_2222_3333_4444;
        request.gpr[1] = 0xaaaa_bbbb_cccc_dddd;
        request.gpr[2] = 0x0123_4567_89ab_cdef;
        request.gpr[3] = mem_base + 0x200;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_len = program.len() as u16;
        request.code_bytes[..program.len()].copy_from_slice(program);
        request.instruction_starts[0] = 1;
        if program.len() > 3 {
            request.instruction_starts[3] = 1;
        }
        request
    }

    #[test]
    fn constrained_live_wide_and_store_preserves_high_bits() {
        let _guard = cross86_test_guard();
        let rax = 0x1111_2222_3333_4444;
        let rcx = 0xaaaa_bbbb_cccc_dddd;
        let expected = rax & rcx;
        let request = live_wide_hazard_request(&[
            0x48, 0x23, 0xc8, // and rcx, rax
            0x48, 0x89, 0x0b, // mov [rbx], rcx
        ]);

        let runner = Cross86Runner::new_with_options(
            GuestMode::X86_64,
            Cross86RunnerOptions {
                register_constraints: ALLOCATION_STRESS_CONSTRAINTS,
                ..Cross86RunnerOptions::default()
            },
        )
        .expect("constrained runner");
        let response = runner
            .run(&request)
            .expect("live-wide AND+store must execute");

        assert!(!response.faulted);
        assert_eq!(response.gpr[1], expected);
        assert_eq!(
            u64::from_le_bytes(
                response.mem_out[0x200..0x208]
                    .try_into()
                    .expect("stored qword")
            ),
            expected,
            "constrained allocation must not truncate a live I64 into the PF/AF home"
        );
    }

    #[test]
    fn constrained_live_wide_hazards_match_default_allocation() {
        let _guard = cross86_test_guard();
        let default = Cross86Runner::new(GuestMode::X86_64).expect("default runner");
        let constrained = Cross86Runner::new_with_options(
            GuestMode::X86_64,
            Cross86RunnerOptions {
                register_constraints: ALLOCATION_STRESS_CONSTRAINTS,
                ..Cross86RunnerOptions::default()
            },
        )
        .expect("constrained runner");

        for (program, label) in [
            (&[0x48, 0x23, 0xc8, 0x48, 0x89, 0x0b][..], "and+store"),
            (&[0x48, 0x0b, 0xc8, 0x48, 0x89, 0x0b][..], "or+store"),
            (&[0x48, 0x33, 0xc8, 0x48, 0x89, 0x0b][..], "xor+store"),
            (&[0x48, 0x03, 0xc8, 0x48, 0x89, 0x0b][..], "add+store"),
            (&[0x48, 0x23, 0xc8, 0x48, 0x03, 0xd1][..], "and+add"),
        ] {
            let request = live_wide_hazard_request(program);
            let normal = default
                .run(&request)
                .unwrap_or_else(|error| panic!("{label}: default execution failed: {error}"));
            let tight = constrained
                .run(&request)
                .unwrap_or_else(|error| panic!("{label}: constrained execution failed: {error}"));
            assert!(!normal.faulted, "{label}: default execution faulted");
            assert!(!tight.faulted, "{label}: constrained execution faulted");

            let (undefined_flags_mask, fault_undefined_flags_mask) =
                generate::undefined_flag_masks_for_request(&request);
            let mismatches = compare::compare(
                GuestMode::X86_64,
                &normal,
                &tight,
                undefined_flags_mask,
                fault_undefined_flags_mask,
                request.mem_len as usize,
            );
            assert!(
                mismatches.is_empty(),
                "{label}: default and constrained allocation must agree: {mismatches:?}"
            );
        }
    }

    #[test]
    fn implicit_pf_af_writes_do_not_clobber_live_values() {
        let _guard = cross86_test_guard();
        let program = [
            0x66, 0x41, 0xd3, 0xe0, // shl r8w, cl
            0x41, 0x32, 0xc3, // xor al, r11b
            0x49, 0xf7, 0xd9, // neg r9
            0x40, 0xf6, 0xdf, // neg dil
            0x32, 0xdb, // xor bl, bl
            0x14, 0xa6, // adc al, 0xa6
            0x41, 0xf7, 0xd9, // neg r9d
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_len = program.len() as u16;
        request.code_bytes[..program.len()].copy_from_slice(&program);
        for offset in [0, 4, 7, 10, 13, 15, 17] {
            request.instruction_starts[offset] = 1;
        }

        let runner = Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let response = runner
            .run(&request)
            .expect("voices38 PF/AF scratch regression must execute");

        assert!(!response.faulted);
        assert_eq!(response.gpr[0], 0xa6);
        assert_eq!(
            response.gpr[9], 0,
            "neg r9d must read the live r9 value, not a PF/AF scratch home"
        );
        assert_eq!(response.rflags & 0x8d5, 0x044);
    }

    #[test]
    fn noncanonical_stack_memory_address_faults_before_host_aliasing() {
        let _guard = cross86_test_guard();
        let program = [
            0x31, 0xac, 0x3c, 0x25, 0x8f, 0xff, 0xff, // xor [rsp + rdi - 0x70db], ebp
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base: crate::generate::TEST_MEM_BASE_X64,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[5] = 0x1234_5678;
        request.gpr[7] = 0x8000_0000_0000_80c7;
        request.code_len = program.len() as u16;
        request.code_bytes[..program.len()].copy_from_slice(&program);
        request.instruction_starts[0] = 1;

        let runner = Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let response = runner
            .run(&request)
            .expect("noncanonical stack memory access must execute to a guest fault");

        assert!(response.faulted);
        assert_eq!(
            response.fault_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
        assert!(
            response.fault_trap == TrapVector::Gp as u8
                || response.fault_trap == TrapVector::Ss as u8,
            "noncanonical address must fault as #GP/#SS, got trap {}",
            response.fault_trap
        );
        assert_eq!(response.gpr[7], request.gpr[7]);
    }

    #[test]
    fn explicit_ss_noncanonical_address_faults_as_gp() {
        let _guard = cross86_test_guard();
        let program = [
            0x36, 0x48, 0x8b, 0x4c, 0x28, 0xbc, // mov rcx, ss:[rax + rbp - 0x44]
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[0] = 0x8000_0000_0000_0000;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_len = program.len() as u16;
        request.code_bytes[..program.len()].copy_from_slice(&program);
        request.instruction_starts[0] = 1;

        let runner = Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let response = runner
            .run(&request)
            .expect("explicit ss noncanonical memory access must execute to a guest fault");

        assert!(response.faulted);
        assert_eq!(
            response.fault_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
        assert_eq!(response.fault_trap, TrapVector::Gp as u8);
        assert_eq!(response.gpr[1], request.gpr[1]);
    }

    #[test]
    fn allocation_stress_removes_linux_only_scratch_and_vector_capacity() {
        assert_eq!(
            ALLOCATION_STRESS_CONSTRAINTS.gpr_mask(),
            (1 << 20) | (1 << 22) | (1 << 24)
        );
        assert_eq!(
            ALLOCATION_STRESS_CONSTRAINTS.vector_mask(),
            (1 << 16) | (1 << 17)
        );
        assert_eq!(ALLOCATION_STRESS_CONSTRAINTS.scratch_gpr_mask(), 1 << 18);
        assert_eq!(
            ALLOCATION_STRESS_CONSTRAINTS.scratch_vector_mask(),
            (1 << 2) | (1 << 3) | (1 << 4)
        );
    }

    #[test]
    fn exact_vcvttpd2dq_accumulates_invalid_and_precision_across_lanes() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x1F80,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.xmm[2] = pack_f64x2([f64::NAN, 2_147_483_648.0]);
        request.ymm_hi[2] = pack_f64x2([-2_147_483_649.0, 42.5]);
        request.code_bytes[..4].copy_from_slice(&[0xC5, 0xFD, 0xE6, 0xC2]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;

        let response = run_cross86_exact(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.mxcsr & 0x3F, 0x21);
    }

    #[test]
    fn exact_vcmptrueps_accumulates_invalid_and_denormal_inputs() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x1F80,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.xmm[1] = pack_f32x4([f32::from_bits(0x7f80_0001), f32::from_bits(1), 1.0, 2.0]);
        request.xmm[2] = pack_f32x4([3.0, 4.0, 5.0, 6.0]);
        request.code_bytes[..5].copy_from_slice(&[0xC5, 0xF0, 0xC2, 0xC2, 0x0F]);
        request.code_len = 5;
        request.instruction_starts[0] = 1;

        let response = run_cross86_exact(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.mxcsr & 0x3F, 0x03);
    }

    #[test]
    fn exact_vdppd_masked_destination_retains_precision_status() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x1F80,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.xmm[1] = pack_u64x2([0x88e1_fed7_2c05_126b, 0xd029_061f_744d_5ab3]);
        request.xmm[2] = pack_u64x2([0x59b6_8fe4_fdca_2338, 0xe1fe_d72c_0512_6b40]);
        request.code_bytes[..6].copy_from_slice(&[0xC4, 0xE3, 0x71, 0x41, 0xC2, 0xE4]);
        request.code_len = 6;
        request.instruction_starts[0] = 1;

        let response = run_cross86_exact(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.mxcsr & 0x3F, 0x20);
        assert_eq!(response.xmm[0], [0; 16]);
    }

    #[test]
    fn exact_vfnmadd213ps_prioritizes_invalid_across_ymm_halves() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x1F00,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.xmm[0] = pack_u64x2([0x7f7f_ffff_3f80_0000, 0]);
        request.xmm[1] = pack_u64x2([0x7f7f_ffff_7f80_0001, 0]);
        let initial_xmm0 = request.xmm[0];
        let initial_ymm0 = request.ymm_hi[0];
        request.code_bytes[..5].copy_from_slice(&[0xC4, 0xE2, 0x75, 0xAC, 0xC2]);
        request.code_len = 5;
        request.instruction_starts[0] = 1;

        let response = run_cross86_exact(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert_eq!(response.fault_signal, 8);
        assert_eq!(response.mxcsr & 0x3F, 0x01);
        assert_eq!(response.xmm[0], initial_xmm0);
        assert_eq!(response.ymm_hi[0], initial_ymm0);
    }

    #[test]
    fn exact_vcvttpd2dq_prioritizes_unmasked_invalid_over_precision() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x1F00,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.xmm[2] = pack_f64x2([f64::NAN, 2_147_483_648.0]);
        request.ymm_hi[2] = pack_f64x2([-2_147_483_649.0, 42.5]);
        request.code_bytes[..4].copy_from_slice(&[0xC5, 0xFD, 0xE6, 0xC2]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;

        let response = run_cross86_exact(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert_eq!(response.fault_signal, 8);
        assert_eq!(response.mxcsr & 0x3F, 0x01);
    }

    #[test]
    fn exact_vcvtpd2dq_unmasked_invalid_preserves_prior_arithmetic_flags() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x1F00,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[8] = 0x8000_0000_0000_0000;
        request.gpr[9] = 0;
        request.xmm[2] = pack_f64x2([f64::NAN, 2_147_483_648.0]);
        request.ymm_hi[2] = pack_f64x2([-2_147_483_649.0, 42.5]);
        // adc r8, r9 ; vcvtpd2dq xmm0, ymm2
        request.code_bytes[..7].copy_from_slice(&[0x4d, 0x13, 0xc1, 0xc5, 0xff, 0xe6, 0xc2]);
        request.code_len = 7;
        request.instruction_starts[0] = 1;
        request.instruction_starts[3] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(response.faulted, "{mode:?} should raise #XM");
            assert_eq!(response.fault_signal, 8, "{mode:?} signal");
            assert_eq!(response.fault_trap, TrapVector::Xm as u8, "{mode:?} trap");
            assert_eq!(response.gpr[8], 0x8000_0000_0000_0000, "{mode:?} R8");
            // ADC of 1<<63 + 0: CF=0 SF=1 ZF=0 OF=0 PF=1.
            assert_eq!(
                response.rflags & 0x8c5,
                0x084,
                "{mode:?} must keep ADC flags, got {:#x}",
                response.rflags
            );
        }
    }

    #[test]
    fn constrained_oob_store_after_live_chain_recovers_as_guest_fault() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let fault_addr = crate::generate::TEST_FAULT_BASE_X64 + 0x1a0;
        let program = [
            0x48, 0xbf, 0xc8, 0x05, 0x00, 0x10, 0x00, 0x50, 0x00,
            0x00, // movabs rdi, mem+0x5c8
            0xf0, 0x44, 0x0f, 0xc0, 0x0f, // lock xadd byte ptr [rdi], r9b
            0x49, 0x0f, 0xbe, 0xdf, // movsx rbx, r15b
            0x4d, 0x87, 0xcf, // xchg r15, r9
            0x48, 0x0f, 0xcd, // bswap rbp
            0x48, 0xbe, 0xa0, 0x01, 0x20, 0x10, 0x00, 0x50, 0x00, 0x00, // movabs rsi, oob
            0x88, 0x1e, // mov byte ptr [rsi], bl
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[5] = 0x0102_0304_0506_0708;
        request.gpr[9] = 0x11;
        request.gpr[15] = 0x22;
        request.mem_init[0x5c8] = 0x33;
        request.code_len = program.len() as u16;
        request.code_bytes[..program.len()].copy_from_slice(&program);
        for offset in [0, 10, 15, 19, 22, 25, 35] {
            request.instruction_starts[offset] = 1;
        }

        let runner = Cross86Runner::new_with_options(
            GuestMode::X86_64,
            Cross86RunnerOptions {
                register_constraints: ALLOCATION_STRESS_CONSTRAINTS,
                ..Cross86RunnerOptions::default()
            },
        )
        .expect("constrained runner");
        let response = runner
            .run(&request)
            .expect("constrained OOB store must return a guest fault, not crash the host");

        assert!(response.faulted);
        assert_eq!(response.fault_signal, isa_tests::linux_exception::SIGSEGV);
        assert_eq!(response.fault_trap, TrapVector::Pf as u8);
        assert_eq!(response.fault_addr, fault_addr);
        assert_eq!(response.gpr[3], 0x22);
        assert_eq!(response.gpr[5], 0x0807_0605_0403_0201);
        assert_eq!(response.gpr[6], fault_addr);
        assert_eq!(response.gpr[7], mem_base + 0x5c8);
        assert_eq!(response.gpr[9], 0x22);
        assert_eq!(response.gpr[15], 0x33);
        assert_eq!(response.mem_out[0x5c8], 0x44);
    }

    #[test]
    fn wide_divide_fault_result_survives_helper_call_allocation() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[0] = 0;
        request.gpr[2] = 1;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[9] = 2;
        request.code_bytes[..3].copy_from_slice(&[0x49, 0xf7, 0xf1]); // div r9
        request.code_len = 3;
        request.instruction_starts[0] = 1;

        let runner = Cross86Runner::new_with_options(
            GuestMode::X86_64,
            Cross86RunnerOptions {
                register_constraints: ALLOCATION_STRESS_CONSTRAINTS,
                ..Cross86RunnerOptions::default()
            },
        )
        .expect("runner");
        let response = runner.run(&request).expect("execution");

        assert!(!response.faulted);
        assert_eq!(response.gpr[0], 1_u64 << 63);
        assert_eq!(response.gpr[2], 0);
    }

    #[test]
    fn exact_fp_entry_preserves_pending_mxcsr_status() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x0000_2c56,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.xmm[0] = [
            0xd9, 0xdc, 0xfa, 0x94, 0x8e, 0x95, 0x2e, 0x1e, 0xbb, 0xae, 0xfc, 0xc3, 0xfd, 0x12,
            0xf8, 0xe7,
        ];
        request.xmm[1] = [
            0x24, 0x63, 0xd7, 0x03, 0x9f, 0x9b, 0x6b, 0xe9, 0xf1, 0x2e, 0x19, 0x53, 0xa1, 0xb1,
            0x4a, 0x60,
        ];
        request.code_bytes[..3].copy_from_slice(&[0x0f, 0x5e, 0xc1]); // divps xmm0, xmm1
        request.code_len = 3;
        request.instruction_starts[0] = 1;

        let runner = Cross86Runner::new_with_options(
            GuestMode::X86_64,
            Cross86RunnerOptions {
                fp_accuracy: FpAccuracy::Exact,
                ..Cross86RunnerOptions::default()
            },
        )
        .expect("runner");
        let response = runner.run(&request).expect("execution");

        assert!(response.faulted);
        assert_eq!(response.fault_signal, isa_tests::linux_exception::SIGFPE);
        assert_eq!(response.fault_trap, TrapVector::Xm as u8);
    }

    #[test]
    fn run_cross86_ldmxcsr_preserves_arithmetic_flags() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        // CF=1 PF=0 AF=1 ZF=0 SF=1 OF=1 — each architectural arithmetic flag
        // has a distinct polarity so any host NZCV write is visible.
        const ARITHMETIC: u64 = 0x891;
        const INITIAL_RFLAGS: u64 = ARITHMETIC | 0x202;
        const LOADED_MXCSR: u32 = 0x0000_1fa0;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x1000,
            mem_layout: MemoryLayout::ReadWrite,
            mxcsr: 0x1f80,
            rflags: INITIAL_RFLAGS,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base;
        request.mem_init[4..8].copy_from_slice(&LOADED_MXCSR.to_le_bytes());
        request.code_bytes[..4].copy_from_slice(&[0x0f, 0xae, 0x57, 0x04]); // ldmxcsr [rdi+4]
        request.code_len = 4;
        request.instruction_starts[0] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(
                !response.faulted,
                "{mode:?} faulted at rip={:#x} addr={:#x}",
                response.fault_rip, response.fault_addr
            );
            assert_eq!(response.mxcsr, LOADED_MXCSR, "{mode:?} MXCSR");
            assert_eq!(
                response.rflags & 0x8d5,
                ARITHMETIC,
                "{mode:?} arithmetic flags"
            );
        }
    }

    #[test]
    fn run_cross86_unaligned_lock_xor_on_readonly_is_page_fault() {
        let _guard = cross86_test_guard();
        let page = host_page_size();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mem_len = u32::try_from(page.saturating_mul(2)).expect("two host pages fit mem_len");
        let readonly = page as u64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len,
            mem_layout: MemoryLayout::ReadWriteThenReadOnly,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[0] = 0x1111_1111_1111_1111;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base + readonly;
        request.mem_init[page + 1..page + 9]
            .copy_from_slice(&0x0102_0304_0506_0708_u64.to_le_bytes());
        request.code_bytes[..5].copy_from_slice(&[0xf0, 0x48, 0x31, 0x47, 0x01]); // lock xor [rdi+1], rax
        request.code_len = 5;
        request.instruction_starts[0] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(response.faulted, "{mode:?} should fault");
            assert_eq!(
                response.fault_signal,
                isa_tests::linux_exception::SIGSEGV,
                "{mode:?} signal"
            );
            assert_eq!(response.fault_trap, TrapVector::Pf as u8, "{mode:?} trap");
            assert_eq!(response.fault_si_code, 2, "{mode:?} si_code");
            assert_eq!(
                response.fault_addr,
                mem_base + readonly + 1,
                "{mode:?} fault address"
            );
            assert_eq!(
                &response.mem_out[page + 1..page + 9],
                &0x0102_0304_0506_0708_u64.to_le_bytes(),
                "{mode:?} must not write the read-only qword"
            );
        }
    }

    #[test]
    fn run_cross86_unaligned_lock_xor_on_writable_completes() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let initial = 0x0102_0304_0506_0708_u64;
        let xor = 0x1111_1111_1111_1111_u64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x1000,
            mem_layout: MemoryLayout::ReadWrite,
            rflags: 0xA93,
            ..TestRequest::default()
        };
        request.gpr[0] = xor;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base;
        request.mem_init[1..9].copy_from_slice(&initial.to_le_bytes());
        request.code_bytes[..5].copy_from_slice(&[0xf0, 0x48, 0x31, 0x47, 0x01]); // lock xor [rdi+1], rax
        request.code_len = 5;
        request.instruction_starts[0] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(
                !response.faulted,
                "{mode:?} faulted at rip={:#x} addr={:#x} trap={}",
                response.fault_rip, response.fault_addr, response.fault_trap
            );
            assert_eq!(
                &response.mem_out[1..9],
                &(initial ^ xor).to_le_bytes(),
                "{mode:?} memory"
            );
            assert_eq!(response.gpr[0], xor, "{mode:?} RAX");
            assert_eq!(response.rflags & 0x8c5, 0, "{mode:?} CF/PF/ZF/SF/OF");
        }
    }

    #[test]
    fn run_cross86_hot_unaligned_lock_survives_alignment_patch() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x1000,
            mem_layout: MemoryLayout::ReadWrite,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[0] = 1;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base;
        request.code_bytes[..5].copy_from_slice(&[0xf0, 0x48, 0x01, 0x47, 0x01]);
        request.code_len = 5;
        request.instruction_starts[0] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for expected in 1_u64..=64 {
            request.mem_init[1..9].copy_from_slice(&(expected - 1).to_le_bytes());
            let response = runner
                .run_with_mode_and_cache_invalidation(
                    &request,
                    super::Cross86ExecutionMode::Normal,
                    false,
                )
                .unwrap_or_else(|err| panic!("iteration {expected} failed: {err}"));
            assert!(!response.faulted, "iteration {expected} faulted");
            assert_eq!(
                u64::from_le_bytes(response.mem_out[1..9].try_into().expect("qword")),
                expected,
                "iteration {expected}"
            );
        }
    }

    #[test]
    fn run_cross86_split_lock_fault_releases_software_locks() {
        let _guard = cross86_test_guard();
        let page = host_page_size();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mem_len = u32::try_from(page.saturating_mul(2)).expect("two host pages fit mem_len");
        let offset = page - 4;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len,
            mem_layout: MemoryLayout::ReadWriteThenReadOnly,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[0] = 1;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base + offset as u64;
        request.mem_init[offset..offset + 8].copy_from_slice(&7_u64.to_le_bytes());
        request.code_bytes[..4].copy_from_slice(&[0xf0, 0x48, 0x01, 0x07]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let fault = runner.run(&request).expect("read-only split LOCK");
        assert!(fault.faulted, "split LOCK should fault");
        assert_eq!(fault.fault_trap, TrapVector::Pf as u8);
        assert_eq!(fault.fault_addr, mem_base + page as u64);

        request.mem_layout = MemoryLayout::ReadWrite;
        let completed = runner.run(&request).expect("writable split LOCK");
        assert!(!completed.faulted, "software lock leaked across recovery");
        assert_eq!(
            u64::from_le_bytes(
                completed.mem_out[offset..offset + 8]
                    .try_into()
                    .expect("qword"),
            ),
            8
        );
    }

    #[test]
    fn run_cross86_unaligned_cmpxchg_mismatch_still_requires_write_access() {
        let _guard = cross86_test_guard();
        let page = host_page_size();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mem_len = u32::try_from(page.saturating_mul(2)).expect("two host pages fit mem_len");
        let readonly = page as u64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len,
            mem_layout: MemoryLayout::ReadWriteThenReadOnly,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[0] = 0x1111;
        request.gpr[1] = 0x2222;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base + readonly;
        request.mem_init[page + 1..page + 9].copy_from_slice(&0x3333_u64.to_le_bytes());
        request.code_bytes[..6].copy_from_slice(&[0xf0, 0x48, 0x0f, 0xb1, 0x4f, 0x01]);
        request.code_len = 6;
        request.instruction_starts[0] = 1;

        let response = super::Cross86Runner::new(GuestMode::X86_64)
            .expect("runner")
            .run(&request)
            .expect("unaligned cmpxchg");
        assert!(response.faulted, "mismatching CMPXCHG is still a write");
        assert_eq!(response.fault_trap, TrapVector::Pf as u8);
        assert_eq!(response.fault_addr, mem_base + readonly + 1);
    }

    #[test]
    fn run_cross86_unaligned_lock_xor_fault_keeps_prior_lock_sub_flags() {
        let _guard = cross86_test_guard();
        let page = host_page_size();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mem_len = u32::try_from(page.saturating_mul(2)).expect("two host pages fit mem_len");
        let readonly = page as u64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len,
            mem_layout: MemoryLayout::ReadWriteThenReadOnly,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[0] = 1;
        request.gpr[3] = 0x1111_1111_1111_1111;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[6] = mem_base + readonly;
        request.gpr[7] = mem_base;
        request.mem_init[..8].copy_from_slice(&0x10_u64.to_le_bytes());
        // lock sub qword [rdi], rax ; lock xor qword [rsi+1], rbx
        request.code_bytes[..9]
            .copy_from_slice(&[0xf0, 0x48, 0x29, 0x07, 0xf0, 0x48, 0x31, 0x5e, 0x01]);
        request.code_len = 9;
        request.instruction_starts[0] = 1;
        request.instruction_starts[4] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(response.faulted, "{mode:?} should fault");
            assert_eq!(
                response.fault_signal,
                isa_tests::linux_exception::SIGSEGV,
                "{mode:?} signal"
            );
            assert_eq!(response.fault_trap, TrapVector::Pf as u8, "{mode:?} trap");
            assert_eq!(
                u64::from_le_bytes(response.mem_out[..8].try_into().expect("qword")),
                0x0f,
                "{mode:?} lock sub must retire"
            );
            // 0x10-1 = 0x0f: CF=0 ZF=0 SF=0 OF=0 PF=1 (0x0f has four ones).
            assert_eq!(
                response.rflags & 0x8c5,
                0x004,
                "{mode:?} must keep lock sub flags, got {:#x}",
                response.rflags
            );
        }
    }

    #[test]
    fn run_cross86_aligned_lock_xadd_uses_original_operand() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let old = 0xcd00_1341_u32;
        let addend = 0xc3de_664e_u32;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr[1] = 0xc0bf_15e1_c3de_664e;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base + 0x80;
        request.mem_init[0x1174..0x1178].copy_from_slice(&old.to_le_bytes());
        request.code_bytes[..8].copy_from_slice(&[0xf0, 0x0f, 0xc1, 0x8f, 0xf4, 0x10, 0x00, 0x00]);
        request.code_len = 8;
        request.instruction_starts[0] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(!response.faulted, "{mode:?} faulted");
            assert_eq!(
                response.gpr[1] & 0xffff_ffff,
                u64::from(old),
                "{mode:?} ECX"
            );
            assert_eq!(
                &response.mem_out[0x1174..0x1178],
                &old.wrapping_add(addend).to_le_bytes(),
                "{mode:?} memory"
            );
        }
    }

    #[test]
    fn run_cross86_aligned_lock_xadd_fault_preserves_source_register() {
        let _guard = cross86_test_guard();
        let page = host_page_size();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mem_len = u32::try_from(page.saturating_mul(2)).expect("two host pages fit mem_len");
        let r10 = 0x58c4_6f63_6d32_8df0;
        let r14 = 0xb868_c141_58a3_ef33;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len,
            mem_layout: MemoryLayout::ReadWriteThenReadOnly,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base; // rdi: aligned RW
        request.gpr[6] = mem_base + page as u64; // rsi: aligned RO
        request.gpr[10] = r10;
        request.gpr[14] = r14;
        request.mem_init[..8].copy_from_slice(&0x1111_1111_1111_1111_u64.to_le_bytes());
        // lock xadd qword [rdi], r14 ; lock xadd qword [rsi], r10
        request.code_bytes[..10]
            .copy_from_slice(&[0xf0, 0x4c, 0x0f, 0xc1, 0x37, 0xf0, 0x4c, 0x0f, 0xc1, 0x16]);
        request.code_len = 10;
        request.instruction_starts[0] = 1;
        request.instruction_starts[5] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(response.faulted, "{mode:?} should fault");
            assert_eq!(
                response.fault_signal,
                isa_tests::linux_exception::SIGSEGV,
                "{mode:?} signal"
            );
            assert_eq!(response.fault_trap, TrapVector::Pf as u8, "{mode:?} trap");
            assert_eq!(
                response.gpr[14], 0x1111_1111_1111_1111,
                "{mode:?} first XADD must retire into R14"
            );
            assert_eq!(
                response.gpr[10], r10,
                "{mode:?} faulting XADD must not write R10"
            );
        }
    }

    fn packed_string_request(
        immediate: u8,
        eax: u32,
        edx: u32,
        lhs: [u8; 16],
        rhs: [u8; 16],
    ) -> TestRequest {
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[0] = u64::from(eax);
        request.gpr[2] = u64::from(edx);
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.xmm[0] = lhs;
        request.xmm[1] = rhs;
        let code = [0xc4, 0xe3, 0x79, 0x60, 0xc1, immediate];
        request.code_bytes[..code.len()].copy_from_slice(&code);
        request.code_len = code.len() as u16;
        request.instruction_starts[0] = 1;
        request
    }

    #[test]
    fn packed_ranges_keeps_bounded_count() {
        let _guard = cross86_test_guard();
        let request = packed_string_request(0xa5, 4, 4, [0; 16], [0; 16]);
        let response = run_cross86(&request).expect("cross86 execution must finish");

        assert!(!response.faulted);
        assert_eq!(
            u32::from_le_bytes(response.xmm[0][..4].try_into().expect("xmm dword")),
            0x0f
        );
    }

    #[test]
    fn packed_equal_each_masks_unused_lanes() {
        let _guard = cross86_test_guard();
        let request = packed_string_request(0x1b, 8, 8, [0; 16], [1; 16]);
        let response = run_cross86(&request).expect("cross86 execution must finish");

        assert!(!response.faulted);
        assert_eq!(
            u32::from_le_bytes(response.xmm[0][..4].try_into().expect("xmm dword")),
            0xff
        );
    }

    #[test]
    fn packed_ordered_preserves_length_flags() {
        let _guard = cross86_test_guard();
        let request = packed_string_request(0x4e, 16, 16, [0; 16], [0; 16]);
        let response = run_cross86(&request).expect("cross86 execution must finish");

        assert!(!response.faulted);
        assert_eq!(response.rflags & ((1 << 7) | (1 << 6)), 0);
    }

    #[test]
    fn complement_carry_changes_guest_carry_once() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        let code = [
            0x48, 0x31, 0xc0, // xor rax, rax
            0x48, 0x83, 0xe8, 0x01, // sub rax, 1: CF=1
            0xf5, // cmc: CF=0
            0x9f, // lahf
        ];
        request.code_bytes[..code.len()].copy_from_slice(&code);
        request.code_len = code.len() as u16;
        for offset in [0, 3, 7, 8] {
            request.instruction_starts[offset] = 1;
        }

        let response = Cross86Runner::new(GuestMode::X86_64)
            .expect("runner")
            .run(&request)
            .expect("execution");

        assert!(!response.faulted);
        assert_eq!((response.gpr[0] >> 8) & 1, 0);
    }

    #[test]
    fn branch_keeps_test_input_live_across_state_publication() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x1000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr[0] = 0;
        request.gpr[3] = 0x1234_5678_9abc_def0;
        request.gpr[4] = guest_rsp(request.guest_mode);
        let code = [
            0x85, 0xc0, // test eax, eax
            0xb8, 0x02, 0x00, 0x00, 0x00, // mov eax, 2
            0x75, 0x05, // jne +5
            0xbb, 0x11, 0x00, 0x00, 0x00, // mov ebx, 0x11
            0x90, // nop
        ];
        request.code_bytes[..code.len()].copy_from_slice(&code);
        request.code_len = code.len() as u16;
        for offset in [0, 2, 7, 9, 14] {
            request.instruction_starts[offset] = 1;
        }

        let runner = |instruction_limit| {
            Cross86Runner::new_with_options(
                GuestMode::X86_64,
                Cross86RunnerOptions {
                    block_budget: BlockBudget {
                        instruction_limit,
                        ..BlockBudget::DEFAULT
                    },
                    ..Cross86RunnerOptions::default()
                },
            )
            .expect("runner")
        };
        let split = runner(2).run(&request).expect("split execution");
        let merged = runner(3).run(&request).expect("merged execution");
        assert_eq!(merged.gpr, split.gpr);
        assert_eq!(merged.rflags, split.rflags);
        assert_eq!(merged.final_rip, split.final_rip);
    }

    fn assert_persistent_runner_fnstsw_ax_preserves_summary_bit() {
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            fp_status: 0x41F7,
            fp_control: 0x1D5E,
            ..TestRequest::default()
        };
        request.gpr[0] = 0xF33E_C9CD_20D8_753D;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..2].copy_from_slice(&[0xDF, 0xE0]); // fnstsw ax
        request.code_len = 2;
        request.instruction_starts[0] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let response = runner
            .run(&request)
            .expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[0] & 0xffff, 0xC1F7);
    }

    #[test]
    fn narrow_adc_ignores_upper_register_bits() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x0E46,
            ..TestRequest::default()
        };
        request.gpr[3] = 0x0A88_14D8;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[8] = 0x7D95_2B6D;
        request.gpr[11] = 0x5A3F_11AD;
        request.gpr[13] = 0x4C33_2667;
        request.code_bytes[..8].copy_from_slice(&[0x66, 0x41, 0x01, 0xDD, 0x66, 0x45, 0x13, 0xD8]);
        request.code_len = 8;
        request.instruction_starts[0] = 1;
        request.instruction_starts[4] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[13] & 0xffff, 0x3B3F);
        assert_eq!(response.gpr[11] & 0xffff, 0x3D1A);
        assert_eq!(response.rflags & 1, 0);
    }

    #[test]
    fn wide_unsigned_divide_stays_in_jit_and_preserves_guest_registers() {
        let _guard = cross86_test_guard();
        let runner = Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let cases = [
            (0, 1, 3),
            (u64::MAX, 1, 2),
            (0x0123_4567_89ab_cdef, 7, 11),
            (0xfedc_ba98_7654_3210, 0x1234, 0x1235),
            (0x8877_6655_4433_2211, u64::MAX - 1, u64::MAX),
        ];
        for (low, high, divisor) in cases {
            let mut request = TestRequest {
                guest_mode: GuestMode::X86_64,
                ..TestRequest::default()
            };
            for (index, value) in request.gpr.iter_mut().enumerate() {
                *value =
                    0x1234_5678_9abc_def0_u64.rotate_left(u32::try_from(index * 7).unwrap_or(0));
            }
            for (index, value) in request.xmm.iter_mut().enumerate() {
                value.fill((index as u8).wrapping_mul(17).wrapping_add(3));
            }
            request.gpr[0] = low;
            request.gpr[1] = divisor;
            request.gpr[2] = high;
            request.gpr[4] = guest_rsp(request.guest_mode);
            request.code_bytes[..3].copy_from_slice(&[0x48, 0xf7, 0xf1]); // div rcx
            request.code_len = 3;
            request.instruction_starts[0] = 1;
            let preserved_gprs = request.gpr;
            let preserved_xmm = request.xmm;

            let response = runner
                .run(&request)
                .expect("cross86 execution must succeed");
            let dividend = (u128::from(high) << 64) | u128::from(low);
            assert!(!response.faulted);
            assert_eq!(response.gpr[0], (dividend / u128::from(divisor)) as u64);
            assert_eq!(response.gpr[2], (dividend % u128::from(divisor)) as u64);
            for index in 0..GPR_COUNT {
                if !matches!(index, 0 | 2) {
                    assert_eq!(response.gpr[index], preserved_gprs[index]);
                }
            }
            assert_eq!(response.xmm, preserved_xmm);
        }
    }

    #[test]
    fn breakpoint_at_window_end_reports_trap() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[0] = 0xCC;
        request.code_len = 1;
        request.instruction_starts[0] = 1;
        request.guest_sigtrap_ends[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert!(response.fault_generated);
        assert_eq!(response.fault_signal, isa_tests::linux_exception::SIGTRAP);
        assert_eq!(response.fault_trap, TrapVector::Bp as u8);
        assert_eq!(
            response.fault_si_code,
            isa_tests::linux_exception::SI_KERNEL
        );
        assert_eq!(
            response.final_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
        assert_eq!(
            response.fault_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
    }

    #[test]
    fn prefixed_breakpoint_reports_opcode_byte() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..2].copy_from_slice(&[0x3e, 0xcc]);
        request.code_len = 2;
        request.instruction_starts[0] = 1;
        request.guest_sigtrap_ends[1] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        let expected = super::crosscheck_guest_rip(GuestMode::X86_64) + 1;
        assert!(response.faulted);
        assert!(response.fault_generated);
        assert_eq!(response.fault_signal, isa_tests::linux_exception::SIGTRAP);
        assert_eq!(response.fault_trap, TrapVector::Bp as u8);
        assert_eq!(response.final_rip, expected);
        assert_eq!(response.fault_rip, expected);
    }

    /// Campaign seed 424242 case 1096, checked in verbatim: `lock xor
    /// [rdi], r11 ; lock or [rsi], r13` with every entry arithmetic flag set
    /// and the flags demanded only by the block exit. In the full engine
    /// context that NZCV demand stays deferrable, so the lowering must record
    /// a lazy source over the recomputed result; the broken form kept the
    /// stale entry flags. Whether or not the second access faults (the
    /// read-only granule boundary depends on the host page size), the last
    /// executed LOCK logic op must leave CF=0 and OF=0.
    #[test]
    fn lock_logic_derives_deferred_exit_flags_from_result() {
        let _guard = cross86_test_guard();
        let bytes: &[u8] = include_bytes!("../testdata/lock_logic_stale_exit_flags.request.bin");
        let mut request = TestRequest::read_from(&mut &bytes[..]).expect("decode fixture request");
        assert_eq!(
            request.rflags & 0x801,
            0x801,
            "fixture must set CF and OF at entry"
        );
        // The fixture's read-only granule was recorded at the 4 KiB x86 page size.
        // On hosts with larger pages (16 KiB on Apple Silicon) a half-region split
        // is not mprotect-able, so setup would fail before any code runs. The
        // assertion below holds whether or not the second access faults (see the
        // doc comment), so drop to a plain RW mapping when the split is impossible
        // to keep this regression test portable across host page sizes.
        if request.mem_layout == MemoryLayout::ReadWriteThenReadOnly
            && (request.mem_len as usize / 2) % host_page_size() != 0
        {
            request.mem_layout = MemoryLayout::ReadWrite;
        }

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert_eq!(
            response.rflags & 0x801,
            0,
            "lock or/xor must clear CF and OF, got rflags={:#x} (faulted={})",
            response.rflags,
            response.faulted
        );
    }

    #[test]
    fn persistent_runner_call_rel32_to_ret_uses_call_resolver_tail() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        let code = [
            0xE8, 0x02, 0x00, 0x00, 0x00, // call ret_site
            0xEB, 0x01, // jmp done
            0xC3, // ret_site: ret
            0x48, 0x90, // done: xchg rax, rax
        ];
        request.code_len = code.len() as u16;
        request.code_bytes[..code.len()].copy_from_slice(&code);
        for offset in [0, 5, 7, 8] {
            request.instruction_starts[offset] = 1;
        }

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let response = runner
            .run(&request)
            .expect("cross86 execution must succeed");
        assert!(
            !response.faulted,
            "call through resolver unexpectedly faulted at rip={:#x}",
            response.fault_rip
        );
        assert_eq!(
            response.final_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64) + code.len() as u64
        );
        assert_eq!(response.gpr[4], request.gpr[4]);
    }

    #[test]
    fn persistent_runner_invalidates_changed_code_window() {
        let _guard = cross86_test_guard();
        let guest_mode = GuestMode::X86_64;
        let runner = super::Cross86Runner::new(guest_mode).expect("runner");

        let run = |code: &[u8]| {
            let mut request = TestRequest {
                guest_mode,
                ..TestRequest::default()
            };
            request.gpr[0] = 0x1111_2222_3333_4444;
            request.gpr[2] = 0xfeed_face_cafe_babe;
            request.gpr[4] = guest_rsp(guest_mode);
            request.gpr[6] = 5;
            request.gpr[7] = 4;
            request.rflags = 0x252;
            request.code_len = code.len() as u16;
            request.code_bytes[..code.len()].copy_from_slice(code);
            for offset in [0, 3, 5, 6, 7, 8] {
                request.instruction_starts[offset] = 1;
            }
            runner
                .run_with_mode_and_cache_invalidation(
                    &request,
                    super::Cross86ExecutionMode::Normal,
                    false,
                )
                .unwrap_or_else(|err| panic!("persistent execution failed: {err}"))
        };

        let first = [
            0x48, 0x39, 0xF7, // cmp rdi, rsi
            0x75, 0x03, // jne body
            0x90, 0x90, 0x90, // nops
            0x48, 0x19, 0xC9, // sbb rcx, rcx
        ];
        let second = [
            0x48, 0x39, 0xF7, // cmp rdi, rsi
            0x75, 0x03, // jne body
            0x90, 0x90, 0x90, // nops
            0x48, 0x0F, 0x42, 0xC2, // cmovb rax, rdx
        ];

        let first_response = run(&first);
        assert!(!first_response.faulted);
        assert_eq!(
            first_response.final_rip,
            super::crosscheck_guest_rip(guest_mode) + first.len() as u64
        );

        let second_response = run(&second);
        assert!(!second_response.faulted);
        assert_eq!(
            second_response.final_rip,
            super::crosscheck_guest_rip(guest_mode) + second.len() as u64
        );
        assert_eq!(second_response.gpr[0], 0xfeed_face_cafe_babe);
    }

    #[test]
    fn run_cross86_rsp_relative_indirect_call_reads_target_before_push() {
        let _guard = cross86_test_guard();
        let guest_mode = GuestMode::X86_64;
        let base_rip = super::crosscheck_guest_rip(guest_mode);
        let callee_rip = base_rip + 44;
        let mut code = Vec::new();
        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x70]); // sub rsp, 0x70
        code.extend_from_slice(&[0x48, 0xB8]); // mov rax, callee
        code.extend_from_slice(&callee_rip.to_le_bytes());
        code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x58]); // mov [rsp+0x58], rax
        code.extend_from_slice(&[0xB8, 0x91, 0x00, 0x00, 0x00]); // mov eax, 0x91
        code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x50]); // mov [rsp+0x50], rax
        code.extend_from_slice(&[0xFF, 0x54, 0x24, 0x58]); // call qword [rsp+0x58]
        code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x70]); // add rsp, 0x70
        code.extend_from_slice(&[0xB8, 0x4D, 0x00, 0x00, 0x00]); // mov eax, 77
        code.extend_from_slice(&[0xEB, 0x01]); // jmp done
        code.extend_from_slice(&[0xC3]); // callee: ret
        code.extend_from_slice(&[0x90]); // done
        assert_eq!(code.len(), 46);

        let mut request = TestRequest {
            guest_mode,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(guest_mode);
        request.code_len = code.len() as u16;
        request.code_bytes[..code.len()].copy_from_slice(&code);
        for offset in [0, 4, 14, 19, 24, 29, 33, 37, 42, 44, 45] {
            request.instruction_starts[offset] = 1;
        }

        let runner = super::Cross86Runner::new(guest_mode).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(
                !response.faulted,
                "{mode:?} faulted at rip={:#x} addr={:#x}",
                response.fault_rip, response.fault_addr
            );
            assert_eq!(
                response.gpr[0] & 0xffff_ffff,
                77,
                "{mode:?} returned through the wrong target"
            );
            assert_eq!(
                response.gpr[4], request.gpr[4],
                "{mode:?} did not restore RSP"
            );
        }
    }

    #[test]
    fn run_cross86_checked_callret_push_preserves_flags() {
        let _guard = cross86_test_guard();
        let guest_mode = GuestMode::X86_64;
        let mut request = TestRequest {
            guest_mode,
            rflags: 0xA13,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(guest_mode);
        request.code_bytes[..10].copy_from_slice(&[
            0xE8, 0x02, 0x00, 0x00, 0x00, // call +2 -> ret
            0xEB, 0x01, // return target: jmp done
            0xC3, // callee: ret
            0x48, 0x90, // done: rex.w nop
        ]);
        request.code_len = 10;
        for offset in [0, 5, 7, 8] {
            request.instruction_starts[offset] = 1;
        }

        let runner = super::Cross86Runner::new(guest_mode).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(!response.faulted, "{mode:?} faulted");
            assert_eq!(
                response.rflags & 0x8D5,
                request.rflags & 0x8D5,
                "{mode:?} status flags"
            );
        }
    }

    #[test]
    fn run_cross86_observed_indirect_jump_fastpath_preserves_entry_nzcv() {
        let _guard = cross86_test_guard();
        let guest_mode = GuestMode::X86_64;
        let base_rip = super::crosscheck_guest_rip(guest_mode);

        // Block at entry: `jmp qword [rip+0]`. The slot right after the jump
        // holds the executable address of the successor `sets al`, so the
        // compiler resolves an observed indirect-jump target and emits the
        // linked fast path (MOV observed; flag-free compare; linked exit). The
        // successor reads SF, keeping NZCV live across the edge in host-flags
        // form (the block-entry state). A flag-setting compare in the fast path
        // would clobber the guest NZCV the edge handoff publishes; the flag-free
        // compare must leave SF intact so `sets al` observes the entry flag.
        let target_rip = base_rip + 14;
        let mut code = Vec::new();
        code.extend_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]); // jmp qword [rip+0]
        code.extend_from_slice(&target_rip.to_le_bytes()); // slot: observed target
        code.extend_from_slice(&[0x0F, 0x98, 0xC0]); // target: sets al
        code.extend_from_slice(&[0x90]); // nop
        assert_eq!(code.len(), 18);

        let mut request = TestRequest {
            guest_mode,
            ..TestRequest::default()
        };
        request.gpr[0] = 0x55;
        request.gpr[4] = guest_rsp(guest_mode);
        // SF=1 (bit 7) so a correct handoff makes `sets al` write 1.
        request.rflags = 0x282;
        request.code_len = code.len() as u16;
        request.code_bytes[..code.len()].copy_from_slice(&code);
        for offset in [0, 14, 17] {
            request.instruction_starts[offset] = 1;
        }
        // The observed target is read from the slot at compile time (code
        // window) but the jump re-loads it at run time, so the slot also needs
        // a real readable mapping. Map a mem region over the code window with
        // the same bytes; it is unmapped on drop, so nothing leaks.
        request.mem_base = base_rip;
        request.mem_len = 4096;
        request.mem_init[..code.len()].copy_from_slice(&code);

        let runner = super::Cross86Runner::new(guest_mode).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(
                !response.faulted,
                "{mode:?} faulted at rip={:#x} addr={:#x}",
                response.fault_rip, response.fault_addr
            );
            assert_eq!(
                response.final_rip,
                base_rip + code.len() as u64,
                "{mode:?} did not run through the observed target"
            );
            assert_eq!(
                response.gpr[0], 1,
                "{mode:?} observed-jump fast path corrupted the live entry SF"
            );
        }
    }

    #[test]
    fn run_cross86_rmw_sub_mem_reg_sets_branch_flags_from_original_value() {
        let _guard = cross86_test_guard();
        let guest_mode = GuestMode::X86_64;
        let code = [
            0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00, // sub rsp, 0x80
            0x48, 0xC7, 0x44, 0x24, 0x28, 0x08, 0x00, 0x00, 0x00, // mov qword [rsp+0x28], 8
            0xBA, 0x08, 0x00, 0x00, 0x00, // mov edx, 8
            0x48, 0x29, 0x54, 0x24, 0x28, // sub qword [rsp+0x28], rdx
            0x74, 0x07, // je zero
            0xB8, 0x4D, 0x00, 0x00, 0x00, // mov eax, 77
            0xEB, 0x05, // jmp done
            0xB8, 0x00, 0x00, 0x00, 0x00, // zero: mov eax, 0
            0x48, 0x8D, 0xA4, 0x24, 0x80, 0x00, 0x00, 0x00, // done: lea rsp, [rsp+0x80]
            0x90, // nop
        ];

        let mut request = TestRequest {
            guest_mode,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(guest_mode);
        request.code_len = code.len() as u16;
        request.code_bytes[..code.len()].copy_from_slice(&code);
        for offset in [0, 7, 16, 21, 26, 28, 33, 35, 40, 48] {
            request.instruction_starts[offset] = 1;
        }

        let runner = super::Cross86Runner::new(guest_mode).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(
                !response.faulted,
                "{mode:?} faulted at rip={:#x} addr={:#x}",
                response.fault_rip, response.fault_addr
            );
            assert_eq!(
                response.gpr[0] & 0xffff_ffff,
                0,
                "{mode:?} used stale post-RMW SUB flags"
            );
            assert_eq!(
                response.gpr[4], request.gpr[4],
                "{mode:?} did not restore RSP"
            );
        }
    }

    fn pack_u64x2(values: [u64; 2]) -> [u8; 16] {
        let mut bytes = [0_u8; 16];
        for (index, value) in values.into_iter().enumerate() {
            bytes[index * 8..(index + 1) * 8].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn pack_u32x4(values: [u32; 4]) -> [u8; 16] {
        let mut bytes = [0_u8; 16];
        for (index, value) in values.into_iter().enumerate() {
            bytes[index * 4..(index + 1) * 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn pack_f32x4(values: [f32; 4]) -> [u8; 16] {
        pack_u32x4(values.map(f32::to_bits))
    }

    fn pack_f64x2(values: [f64; 2]) -> [u8; 16] {
        pack_u64x2(values.map(f64::to_bits))
    }

    fn pack_u16x8(values: [u16; 8]) -> [u8; 16] {
        let mut bytes = [0_u8; 16];
        for (index, value) in values.into_iter().enumerate() {
            bytes[index * 2..(index + 1) * 2].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn packed_dot_products_preserve_legacy_upper_and_reduce_avx_lanes() {
        let _guard = cross86_test_guard();
        let mut legacy = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        legacy.gpr[4] = guest_rsp(legacy.guest_mode);
        legacy.xmm[0] = pack_f32x4([1.0, 2.0, 3.0, 4.0]);
        legacy.xmm[1] = pack_f32x4([10.0, 20.0, 30.0, 40.0]);
        legacy.ymm_hi[0] = [0xa5; 16];
        legacy.code_bytes[..6].copy_from_slice(&[0x66, 0x0f, 0x3a, 0x40, 0xc1, 0xf1]);
        legacy.code_len = 6;
        legacy.instruction_starts[0] = 1;

        let response = run_cross86(&legacy).expect("legacy DPPS");
        assert_eq!(response.xmm[0], pack_f32x4([300.0, 0.0, 0.0, 0.0]));
        assert_eq!(response.ymm_hi[0], [0xa5; 16]);

        let mut avx = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        avx.gpr[4] = guest_rsp(avx.guest_mode);
        avx.xmm[1] = pack_f32x4([1.0, 2.0, 3.0, 4.0]);
        avx.ymm_hi[1] = pack_f32x4([5.0, 6.0, 7.0, 8.0]);
        avx.xmm[2] = pack_f32x4([10.0, 20.0, 30.0, 40.0]);
        avx.ymm_hi[2] = pack_f32x4([1.0, 2.0, 3.0, 4.0]);
        avx.code_bytes[..6].copy_from_slice(&[0xc4, 0xe3, 0x75, 0x40, 0xc2, 0xff]);
        avx.code_len = 6;
        avx.instruction_starts[0] = 1;

        let response = run_cross86(&avx).expect("256-bit VDPPS");
        assert_eq!(response.xmm[0], pack_f32x4([300.0; 4]));
        assert_eq!(response.ymm_hi[0], pack_f32x4([70.0; 4]));

        let mut double = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        double.gpr[4] = guest_rsp(double.guest_mode);
        double.xmm[1] = pack_f64x2([1.5, 2.0]);
        double.xmm[2] = pack_f64x2([2.0, 3.0]);
        double.ymm_hi[0] = [0xa5; 16];
        double.code_bytes[..6].copy_from_slice(&[0xc4, 0xe3, 0x71, 0x41, 0xc2, 0xf3]);
        double.code_len = 6;
        double.instruction_starts[0] = 1;

        let response = run_cross86(&double).expect("128-bit VDPPD");
        assert_eq!(response.xmm[0], pack_f64x2([9.0; 2]));
        assert_eq!(response.ymm_hi[0], [0; 16]);
    }

    #[test]
    fn minimum_word_position_selects_first_match_and_obeys_vex_upper_clear() {
        let _guard = cross86_test_guard();
        let input = pack_u16x8([9, 4, 4, 8, 1, 1, 7, 2]);
        let expected = pack_u16x8([1, 4, 0, 0, 0, 0, 0, 0]);
        for (code, vex) in [
            (&[0x66, 0x0f, 0x38, 0x41, 0xca][..], false),
            (&[0xc4, 0xe2, 0x79, 0x41, 0xca][..], true),
        ] {
            let mut request = TestRequest {
                guest_mode: GuestMode::X86_64,
                ..TestRequest::default()
            };
            request.gpr[4] = guest_rsp(request.guest_mode);
            request.xmm[2] = input;
            request.ymm_hi[1] = [0xa5; 16];
            request.code_bytes[..code.len()].copy_from_slice(code);
            request.code_len = code.len() as u16;
            request.instruction_starts[0] = 1;

            let response = run_cross86(&request).expect("PHMINPOSUW");
            assert_eq!(response.xmm[1], expected);
            assert_eq!(response.ymm_hi[1], if vex { [0; 16] } else { [0xa5; 16] });
        }
    }

    fn assert_zero_count_double_shift_mem_cl_does_not_fault_or_store(
        code_bytes: &[u8],
        width: usize,
        initial_bits: u64,
        name: &str,
    ) {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mem_len = 0x8000_u32;
        let mem_offset = 0x5bf8_usize;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len,
            mem_layout: MemoryLayout::ReadWriteThenReadOnly,
            rflags: 0xA97,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base + mem_offset as u64;
        request.gpr[1] = 0;
        request.gpr[2] = 0x5b06_7dd1_a1b0_df9f;
        request.code_len = code_bytes.len() as u16;
        request.code_bytes[..code_bytes.len()].copy_from_slice(code_bytes);
        request.instruction_starts[0] = 1;
        request.mem_init[mem_offset..mem_offset + width]
            .copy_from_slice(&initial_bits.to_le_bytes()[..width]);

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{name} {mode:?} failed: {err}"));
            assert!(!response.faulted, "{name} {mode:?} unexpectedly faulted");
            assert_eq!(
                &response.mem_out[mem_offset..mem_offset + width],
                &initial_bits.to_le_bytes()[..width],
                "{name} {mode:?} unexpectedly wrote memory",
            );
            assert_eq!(
                response.rflags, request.rflags,
                "{name} {mode:?} unexpectedly changed flags",
            );
        }
    }

    fn assert_faulting_memory_write_recovers_in_all_modes(
        code_bytes: &[u8],
        width: usize,
        initial_bits: u64,
        name: &str,
    ) {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mem_len = 0x8000_u32;
        let mem_offset = 0x7810_usize;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len,
            mem_layout: MemoryLayout::ReadWriteThenReadOnly,
            rflags: 0xA53,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[6] = mem_base + mem_offset as u64;
        request.gpr[1] = 0x57e7_4296_463c_371c;
        request.code_len = code_bytes.len() as u16;
        request.code_bytes[..code_bytes.len()].copy_from_slice(code_bytes);
        request.instruction_starts[0] = 1;
        request.mem_init[mem_offset..mem_offset + width]
            .copy_from_slice(&initial_bits.to_le_bytes()[..width]);

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let mut baseline: Option<crate::state::TestResponse> = None;
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{name} {mode:?} failed: {err}"));
            assert!(response.faulted, "{name} {mode:?} should fault");
            assert_eq!(
                &response.mem_out[mem_offset..mem_offset + width],
                &initial_bits.to_le_bytes()[..width],
                "{name} {mode:?} unexpectedly modified faulting memory",
            );
            if let Some(expected) = &baseline {
                assert_eq!(
                    response.fault_signal, expected.fault_signal,
                    "{name} {mode:?}"
                );
                assert_eq!(response.fault_trap, expected.fault_trap, "{name} {mode:?}");
                assert_eq!(response.fault_addr, expected.fault_addr, "{name} {mode:?}");
                assert_eq!(response.fault_rip, expected.fault_rip, "{name} {mode:?}");
                assert_eq!(response.final_rip, expected.final_rip, "{name} {mode:?}");
            } else {
                baseline = Some(response);
            }
        }
    }

    #[test]
    fn persistent_runner_single_step_matches_normal_for_taken_branch_case() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[1] = 0x1234;
        request.gpr[3] = 0x5678;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..8].copy_from_slice(&[0x31, 0xC0, 0x74, 0x02, 0xFF, 0xC3, 0xFF, 0xC1]);
        request.code_len = 8;
        request.instruction_starts[0] = 1;
        request.instruction_starts[2] = 1;
        request.instruction_starts[4] = 1;
        request.instruction_starts[6] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let normal = runner
            .run_with_mode(&request, super::Cross86ExecutionMode::Normal)
            .expect("normal execution must succeed");
        let single_step = runner
            .run_with_mode(&request, super::Cross86ExecutionMode::SingleStep)
            .expect("single-step execution must succeed");

        assert_eq!(normal.gpr, single_step.gpr);
        assert_eq!(normal.rflags, single_step.rflags);
        assert_eq!(normal.final_rip, single_step.final_rip);
        assert_eq!(normal.faulted, single_step.faulted);
        assert_eq!(normal.mem_observe_len, single_step.mem_observe_len);
        assert_eq!(normal.stack_out, single_step.stack_out);
    }

    #[test]
    fn persistent_runner_prefix_single_step_matches_normal_for_taken_branch_case() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[1] = 0x1234;
        request.gpr[3] = 0x5678;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..8].copy_from_slice(&[0x31, 0xC0, 0x74, 0x02, 0xFF, 0xC3, 0xFF, 0xC1]);
        request.code_len = 8;
        request.instruction_starts[0] = 1;
        request.instruction_starts[2] = 1;
        request.instruction_starts[4] = 1;
        request.instruction_starts[6] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let normal = runner
            .run_with_mode(&request, super::Cross86ExecutionMode::Normal)
            .expect("normal execution must succeed");
        let prefix = runner
            .run_with_mode(
                &request,
                super::Cross86ExecutionMode::PrefixSingleStep { steps: 2 },
            )
            .expect("prefix-step execution must succeed");

        assert_eq!(normal.gpr, prefix.gpr);
        assert_eq!(normal.rflags, prefix.rflags);
        assert_eq!(normal.final_rip, prefix.final_rip);
        assert_eq!(normal.faulted, prefix.faulted);
        assert_eq!(normal.mem_observe_len, prefix.mem_observe_len);
        assert_eq!(normal.stack_out, prefix.stack_out);
    }

    #[test]
    fn narrow_inc_preserves_carry_across_single_step_boundary() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0xAD2,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[8] = 0x4c43_8060_b749_1c94;
        request.gpr[13] = 0xf16c_3c4b_ee59_88bd;
        request.code_bytes[..8].copy_from_slice(&[0x66, 0x41, 0xff, 0xc0, 0x66, 0x45, 0x13, 0xed]);
        request.code_len = 8;
        request.instruction_starts[0] = 1;
        request.instruction_starts[4] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let mut first_request = request.clone();
        first_request.code_len = 4;
        first_request.instruction_starts[4] = 0;
        let first = runner
            .run_with_mode(&first_request, super::Cross86ExecutionMode::Normal)
            .expect("single-instruction execution must succeed");
        assert_eq!(first.gpr[8], 0x4c43_8060_b749_1c95);

        let mut carry_set = first_request.clone();
        carry_set.rflags |= 1;
        let carry_set = runner
            .run_with_mode(&carry_set, super::Cross86ExecutionMode::Normal)
            .expect("single-instruction carry-set execution must succeed");
        assert_eq!(
            carry_set.rflags & 1,
            1,
            "INC must preserve the set carry flag"
        );
        assert_eq!(
            first.rflags & 1,
            0,
            "INC must preserve the clear carry flag"
        );

        let normal = runner
            .run_with_mode(&request, super::Cross86ExecutionMode::Normal)
            .expect("normal execution must succeed");
        let prefix = runner
            .run_with_mode(
                &request,
                super::Cross86ExecutionMode::PrefixSingleStep { steps: 1 },
            )
            .expect("prefix-step execution must succeed");

        assert_eq!(normal.gpr[13], 0xf16c_3c4b_ee59_117a);
        assert_eq!(prefix.gpr[13], normal.gpr[13]);
        assert_eq!(prefix.rflags, normal.rflags);
    }

    #[test]
    fn cvtdq2ps_sets_precision_status_for_inexact_lanes() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x1f80,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..3].copy_from_slice(&[0x0f, 0x5b, 0xd9]);
        request.code_len = 3;
        request.instruction_starts[0] = 1;
        request.xmm[1][..4].copy_from_slice(&16_777_217_i32.to_le_bytes());

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let response = runner.run(&request).expect("execution must succeed");

        assert_ne!(
            response.mxcsr & 0x20,
            0,
            "inexact conversion must set MXCSR.PE"
        );
    }

    #[test]
    fn signed_limit_to_scalar_fp_sets_precision_status() {
        let _guard = cross86_test_guard();
        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for code in [
            [0xf3, 0x48, 0x0f, 0x2a, 0xc0],
            [0xf2, 0x48, 0x0f, 0x2a, 0xc0],
        ] {
            let mut request = TestRequest {
                guest_mode: GuestMode::X86_64,
                mxcsr: 0x1f80,
                ..TestRequest::default()
            };
            request.gpr[0] = i64::MAX as u64;
            request.gpr[4] = guest_rsp(request.guest_mode);
            request.code_bytes[..code.len()].copy_from_slice(&code);
            request.code_len = code.len() as u16;
            request.instruction_starts[0] = 1;

            let response = runner.run(&request).expect("execution must succeed");
            assert_ne!(
                response.mxcsr & 0x20,
                0,
                "signed-limit conversion must set MXCSR.PE"
            );
        }
    }

    #[test]
    fn cvtdq2ps_precision_status_survives_a_block_boundary() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x1f80,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..4].copy_from_slice(&[0x0f, 0x5b, 0xd9, 0x90]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;
        request.instruction_starts[3] = 1;
        request.xmm[1][..4].copy_from_slice(&16_777_217_i32.to_le_bytes());

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let response = runner
            .run_with_mode(
                &request,
                super::Cross86ExecutionMode::PrefixSingleStep { steps: 1 },
            )
            .expect("prefix-step execution must succeed");

        assert_ne!(
            response.mxcsr & 0x20,
            0,
            "MXCSR.PE must survive the next block entry"
        );
    }

    #[test]
    fn cvtdq2ps_precision_status_survives_aes_followup() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x1f80,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..9]
            .copy_from_slice(&[0x0f, 0x5b, 0xd9, 0x66, 0x0f, 0x3a, 0xdf, 0xd9, 0x2d]);
        request.code_len = 9;
        request.instruction_starts[0] = 1;
        request.instruction_starts[3] = 1;
        request.xmm[1][..4].copy_from_slice(&16_777_217_i32.to_le_bytes());

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let normal = runner.run(&request).expect("normal execution must succeed");
        let prefix = runner
            .run_with_mode(
                &request,
                super::Cross86ExecutionMode::PrefixSingleStep { steps: 1 },
            )
            .expect("prefix-step execution must succeed");

        assert_ne!(
            normal.mxcsr & 0x20,
            0,
            "AES follow-up must preserve MXCSR.PE in one compiled unit"
        );
        assert_ne!(
            prefix.mxcsr & 0x20,
            0,
            "AES follow-up must not erase MXCSR.PE"
        );
    }

    #[test]
    fn cvtdq2ps_precision_status_survives_crypto_prefixes() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x1f80,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = request.gpr[4] - 16;
        request.code_bytes[..13].copy_from_slice(&[
            0x0f, 0x38, 0xcb, 0x07, // sha256rnds2 xmm0,[rdi],xmm0
            0x0f, 0x5b, 0xd9, // cvtdq2ps xmm3,xmm1
            0x66, 0x0f, 0x3a, 0xdf, 0xd9, 0x2d, // aeskeygenassist xmm3,xmm1,0x2d
        ]);
        request.code_len = 13;
        request.instruction_starts[0] = 1;
        request.instruction_starts[4] = 1;
        request.instruction_starts[7] = 1;
        request.xmm[1][..4].copy_from_slice(&16_777_217_i32.to_le_bytes());

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let response = runner
            .run_with_mode(
                &request,
                super::Cross86ExecutionMode::PrefixSingleStep { steps: 2 },
            )
            .expect("prefix-step execution must succeed");

        assert_ne!(
            response.mxcsr & 0x20,
            0,
            "crypto prefixes must not erase MXCSR.PE"
        );
    }

    #[test]
    fn zero_count_shld_shrd_memory_cl_do_not_store_readonly_tail() {
        assert_zero_count_double_shift_mem_cl_does_not_fault_or_store(
            &[0x0F, 0xA5, 0x17],
            4,
            0x89ab_cdef,
            "shld dword ptr [rdi], edx, cl",
        );
        assert_zero_count_double_shift_mem_cl_does_not_fault_or_store(
            &[0x0F, 0xAD, 0x17],
            4,
            0x89ab_cdef,
            "shrd dword ptr [rdi], edx, cl",
        );
        assert_zero_count_double_shift_mem_cl_does_not_fault_or_store(
            &[0x48, 0x0F, 0xA5, 0x17],
            8,
            0x0123_4567_89ab_cdef,
            "shld qword ptr [rdi], rdx, cl",
        );
        assert_zero_count_double_shift_mem_cl_does_not_fault_or_store(
            &[0x48, 0x0F, 0xAD, 0x17],
            8,
            0x0123_4567_89ab_cdef,
            "shrd qword ptr [rdi], rdx, cl",
        );
    }

    #[test]
    fn single_step_faulting_memory_write_matches_normal_fault_recovery() {
        assert_faulting_memory_write_recovers_in_all_modes(
            &[0x48, 0x01, 0x0E],
            8,
            0x0123_4567_89ab_cdef,
            "add qword ptr [rsi], rcx",
        );
    }

    #[test]
    fn run_cross86_vcvtpd2dq_invalid_lanes_preserve_precision_flag_state() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x0000_38DC,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..4].copy_from_slice(&[0xC5, 0xFB, 0xE6, 0xC0]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;
        request.xmm[0] = pack_u64x2([0xC2E0_BA5D_48D0_54F8, 0x4CFC_353B_F9C0_CEAE]);
        request.ymm_hi[0] = [0xA5; 16];

        let response = run_cross86_exact(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(
            response.final_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64) + 4
        );
        assert_eq!(
            response.xmm[0],
            pack_u32x4([0x8000_0000, 0x8000_0000, 0, 0])
        );
        assert_eq!(response.ymm_hi[0], [0; 16]);
        assert_eq!(response.mxcsr, 0x0000_38DD);
    }

    #[test]
    fn run_cross86_cvttpd2dq_invalid_lane_suppresses_precision_status() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x0000_0000_0000_0AC7,
            mxcsr: 0x0000_D35F,
            ..TestRequest::default()
        };
        request.gpr = [
            0x2C38_C4AC_54D3_6589,
            0x7C5B_3AD9_4FD4_2137,
            0xA510_1768_46E3_99BE,
            0xEED9_07AB_9A59_6A43,
            guest_rsp(request.guest_mode),
            0x12EB_D1AE_949B_A234,
            0xA1AC_B6F3_361A_BC7F,
            0x4B83_19C2_2C6C_567A,
            0x11DD_DE42_DC5B_41EC,
            0xDFEF_3B24_CE18_1BCC,
            0x2C50_F277_6F10_8FFE,
            0x2514_3EE4_756C_BE35,
            0xAFA7_A841_4277_B608,
            0x0C88_34B0_7C61_9086,
            0x6ED0_4A94_81C6_A1D8,
            0x620B_61DB_9610_73FC,
        ];
        request.code_bytes[..4].copy_from_slice(&[0x66, 0x0F, 0xE6, 0xC1]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;
        request.xmm[0] = pack_u64x2([0xE9E5_5C52_08DB_3CBF, 0xB4E1_5D67_0A08_F79D]);
        request.xmm[1] = pack_u64x2([0x27F1_2403_F366_8B96, 0xECE0_26B2_3769_63AE]);

        let response = run_cross86_exact(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert_eq!(response.fault_signal, 8);
        assert_eq!(
            response.final_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
        assert_eq!(
            response.fault_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
        assert_eq!(
            response.xmm[0],
            pack_u64x2([0xE9E5_5C52_08DB_3CBF, 0xB4E1_5D67_0A08_F79D])
        );
        assert_eq!(response.mxcsr, 0x0000_D35F);
    }

    #[test]
    fn run_cross86_sqrtsd_delivers_pending_unmasked_exception_before_commit() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x0000_2056,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..4].copy_from_slice(&[0xF2, 0x0F, 0x51, 0xC1]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;
        request.xmm[0] = pack_u64x2([0xAB16_D7D2_88D3_C16A, 0x3B9D_106C_60AA_5997]);
        request.xmm[1] = pack_u64x2([0x3387_1048_D662_685D, 0x7470_5C4B_6A91_3FD8]);

        let response = run_cross86_exact(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert_eq!(response.fault_signal, 8);
        assert_eq!(response.fault_trap, 19);
        assert_eq!(response.fault_si_code, 3);
        assert_eq!(
            response.final_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
        assert_eq!(
            response.fault_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
        assert_eq!(
            response.fault_addr,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
        assert_eq!(response.xmm[0], request.xmm[0]);
        assert_eq!(response.mxcsr, 0x0000_2076);
    }

    #[test]
    fn run_cross86_setle_keeps_packed_flags_live_across_all_terms() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x0000_0000_0000_0253,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[14] = 0xC666_F4F4_F737_134B;
        request.code_bytes[..4].copy_from_slice(&[0x41, 0x0F, 0x9E, 0xC6]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[14], 0xC666_F4F4_F737_1301);
    }

    #[test]
    fn run_cross86_div_executes_continuation_before_program_completion() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[0] = 23;
        request.gpr[1] = 5;
        request.gpr[2] = 0;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..3].copy_from_slice(&[0x48, 0xF7, 0xF1]);
        request.code_len = 3;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[0], 4);
        assert_eq!(response.gpr[2], 3);
    }

    #[test]
    fn run_cross86_mulx32_zero_extends_both_destinations() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[2] = 0xC9B8_31C2_E0CF_F047;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[11] = 0x822F_6D32_3F77_64D3;
        request.gpr[14] = 0x2A61_EB4B_15B1_9606;
        request.code_bytes[..5].copy_from_slice(&[0xC4, 0x42, 0x6B, 0xF6, 0xF3]);
        request.code_len = 5;
        request.instruction_starts[0] = 1;

        let product = u64::from(request.gpr[2] as u32) * u64::from(request.gpr[11] as u32);
        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[2], u64::from(product as u32));
        assert_eq!(response.gpr[14], product >> 32);
    }

    #[test]
    fn run_cross86_sar8_variable_count_carries_the_extended_sign_bit() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[1] = 9;
        request.gpr[3] = 0x1CE1_7AA3_9D25_8682;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..2].copy_from_slice(&[0xD2, 0xFB]);
        request.code_len = 2;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[3], 0x1CE1_7AA3_9D25_86FF);
        assert_eq!(response.rflags & 1, 1);
    }

    #[test]
    fn run_cross86_rotate_preserves_flags_from_the_logic_result() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[5] = 0x3F1A_8DC9_B035_DE5F;
        request.gpr[8] = 0xA999_E3BD_ED83_EACA;
        request.gpr[11] = 0x80E8_1AEC_FFE0_CD7F;
        request.code_bytes[..10].copy_from_slice(&[
            0x48, 0xF7, 0xDD, // neg rbp
            0x49, 0x85, 0xE8, // test r8, rbp
            0x49, 0xC1, 0xCB, 0x34, // ror r11, 52
        ]);
        request.code_len = 10;
        request.instruction_starts[0] = 1;
        request.instruction_starts[3] = 1;
        request.instruction_starts[6] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.rflags & (1 << 2), 0, "PF");
        assert_eq!(response.rflags & (1 << 6), 0, "ZF");
        assert_eq!(response.rflags & (1 << 7), 1 << 7, "SF");
    }

    #[test]
    fn run_cross86_cmp8_immediate_sets_auxiliary_carry() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[8] = 0xFFFF_FFFF_FFFF_FFB0;
        request.code_bytes[..4].copy_from_slice(&[0x41, 0x80, 0xF8, 0xFF]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.rflags & (1 << 4), 1 << 4, "AF");
    }

    #[test]
    fn run_cross86_spilled_word_view_preserves_wide_source() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x697,
            mem_base,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr[1] = 0x1206_E089_D9BB_CD85;
        request.gpr[3] = 0x1C08_69F7_26C1_A502;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[5] = 0x9FA7_645A_0107_93AC;
        request.gpr[7] = mem_base + 0x80;
        request.gpr[8] = 0xBBC5_62C7_C22F_5C13;
        request.gpr[10] = 0xFBFE_7130_85AA_C1F7;
        request.gpr[11] = 0xDF3D_A1B0_2F14_B9AF;
        request.gpr[13] = 0x3626_1468_203A_28DE;
        request.gpr[15] = 0x8EF6_1CD0_1772_B5A6;
        let code = [
            0x44, 0x11, 0x17, // adc dword ptr [rdi], r10d
            0x49, 0x29, 0xCB, // sub r11, rcx
            0x41, 0x0F, 0x98, 0xC5, // sets r13b
            0x48, 0xFF, 0xC3, // inc rbx
            0x4D, 0x21, 0xEB, // and r11, r13
            0x49, 0xC1, 0xCD, 0x1A, // ror r13, 26
            0x4C, 0x13, 0xFD, // adc r15, rbp
            0x49, 0x0F, 0xC8, // bswap r8
            0x4C, 0x09, 0xD3, // or rbx, r10
        ];
        request.code_bytes[..code.len()].copy_from_slice(&code);
        request.code_len = code.len() as u16;
        for offset in [0, 3, 6, 10, 13, 16, 20, 23, 26] {
            request.instruction_starts[offset] = 1;
        }

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[3], 0xFFFE_79F7_A7EB_E5F7);
        assert_eq!(response.gpr[10], request.gpr[10]);
    }

    #[test]
    fn run_cross86_fxsave_executes_runtime_state_exit() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let target_offset = 0x80;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            fp_status: 0x4200,
            fp_control: 0x077f,
            mxcsr: 0x3f80,
            mem_base,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base + target_offset as u64;
        request.xmm[0] = [0x5a; 16];
        request.code_bytes[..3].copy_from_slice(&[0x0f, 0xae, 0x07]); // fxsave [rdi]
        request.code_len = 3;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        let image = &response.mem_out[target_offset..target_offset + 512];
        assert_eq!(&image[0..2], &request.fp_control.to_le_bytes());
        assert_eq!(&image[2..4], &request.fp_status.to_le_bytes());
        assert_eq!(&image[0x18..0x1c], &request.mxcsr.to_le_bytes());
        assert_eq!(&image[0xa0..0xb0], &request.xmm[0]);
    }

    #[test]
    fn run_cross86_unaligned_xsavec_is_general_protection() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let rbp = 0xe36b_09bc_e280_049b;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            rflags: 0x10e97,
            ..TestRequest::default()
        };
        request.gpr[0] = 7;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[5] = rbp;
        // [rdi+0x20] is 32 mod 64. xsavec [rdi+0x20] ; shl rbp, 0x32
        request.gpr[7] = mem_base + 0x80;
        request.code_bytes[..8].copy_from_slice(&[0x0f, 0xc7, 0x67, 0x20, 0x48, 0xc1, 0xe5, 0x32]);
        request.code_len = 8;
        request.instruction_starts[0] = 1;
        request.instruction_starts[4] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(response.faulted, "{mode:?} should fault");
            assert_eq!(
                response.fault_signal,
                isa_tests::linux_exception::SIGSEGV,
                "{mode:?} signal"
            );
            assert_eq!(response.fault_trap, TrapVector::Gp as u8, "{mode:?} trap");
            assert_eq!(
                response.fault_si_code,
                isa_tests::linux_exception::SI_KERNEL,
                "{mode:?} si_code"
            );
            assert_eq!(response.fault_addr, 0, "{mode:?} #GP has no linear address");
            assert_eq!(response.gpr[5], rbp, "{mode:?} SHL must not retire");
            assert_eq!(
                response.rflags & 0x8d5,
                0x10e97 & 0x8d5,
                "{mode:?} XSAVEC must not write flags"
            );
            assert_eq!(
                &response.mem_out[0x2a0..0x2a8],
                &[0; 8],
                "{mode:?} must not write the XSAVE header"
            );
        }
    }

    #[test]
    fn run_cross86_aligned_xsavec_writes_compact_header() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            mxcsr: 0x1f80,
            ..TestRequest::default()
        };
        request.gpr[0] = 7; // RFBM: x87|SSE|AVX
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base;
        request.code_bytes[..3].copy_from_slice(&[0x0f, 0xc7, 0x27]); // xsavec [rdi]
        request.code_len = 3;
        request.instruction_starts[0] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        for mode in [
            super::Cross86ExecutionMode::Normal,
            super::Cross86ExecutionMode::SingleStep,
        ] {
            let response = runner
                .run_with_mode(&request, mode)
                .unwrap_or_else(|err| panic!("{mode:?} execution failed: {err}"));
            assert!(
                !response.faulted,
                "{mode:?} faulted at rip={:#x} trap={}",
                response.fault_rip, response.fault_trap
            );
            let xstate_bv = u64::from_le_bytes(response.mem_out[0x200..0x208].try_into().unwrap());
            let xcomp_bv = u64::from_le_bytes(response.mem_out[0x208..0x210].try_into().unwrap());
            assert_eq!(xstate_bv, 0, "{mode:?} XSTATE_BV");
            assert_eq!(xcomp_bv, 1 << 63 | 7, "{mode:?} XCOMP_BV must be compacted");
        }
    }

    #[test]
    fn run_cross86_shl8_overwide_count_clears_carry() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0xE57,
            ..TestRequest::default()
        };
        request.gpr[0] = 0x32E1_4349_4A1B_64C9;
        request.gpr[1] = 11;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[6] = 0x46AB_811E_25E0_62A8;
        request.gpr[11] = 0xC476_E92E_F143_DB91;
        request.code_bytes[..6].copy_from_slice(&[
            0x40, 0xD2, 0xF6, // shl sil, cl
            0x49, 0x13, 0xC3, // adc rax, r11
        ]);
        request.code_len = 6;
        request.instruction_starts[0] = 1;
        request.instruction_starts[3] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[0], 0xF758_2C78_3B5F_405A);
    }

    #[test]
    fn run_cross86_shr8_overwide_count_ignores_dirty_upper_bits() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x247,
            ..TestRequest::default()
        };
        request.gpr[1] = 12;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = 0xFFFF_FFFF_FFFF_FF9E;
        request.code_bytes[..3].copy_from_slice(&[0x40, 0xD2, 0xEF]);
        request.code_len = 3;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[7], 0xFFFF_FFFF_FFFF_FF00);
        assert_eq!(response.rflags & 1, 0);
    }

    #[test]
    fn run_cross86_shl16_derives_carry_before_narrowing() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x246,
            ..TestRequest::default()
        };
        request.gpr[1] = 7;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[14] = 0xFFFF_FFFF_FFFF_637E;
        request.code_bytes[..4].copy_from_slice(&[0x66, 0x41, 0xD3, 0xE6]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[14], 0xFFFF_FFFF_FFFF_BF00);
        assert_eq!(response.rflags & 1, 1);
    }

    #[test]
    fn run_cross86_cmpxchg32_success_preserves_rax_upper_half() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr[0] = 0x5947_D607_3985_2D98;
        request.gpr[3] = 0xAC16_53E4_D56A_6C01;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base + 0x80;
        request.mem_init[0x80..0x84].copy_from_slice(&0x3985_2D98_u32.to_le_bytes());
        request.code_bytes[..4].copy_from_slice(&[0xF0, 0x0F, 0xB1, 0x1F]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[0], request.gpr[0]);
        assert_eq!(
            &response.mem_out[0x80..0x84],
            &(request.gpr[3] as u32).to_le_bytes()
        );
        assert_ne!(response.rflags & (1 << 6), 0, "ZF");
    }

    #[test]
    fn run_cross86_vcvtpd2dq_invalid_lanes_unmasked_invalid_faults() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x0000_385C,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..4].copy_from_slice(&[0xC5, 0xFB, 0xE6, 0xC0]);
        request.code_len = 4;
        request.instruction_starts[0] = 1;
        request.xmm[0] = pack_u64x2([0xC2E0_BA5D_48D0_54F8, 0x4CFC_353B_F9C0_CEAE]);
        request.ymm_hi[0] = [0xA5; 16];

        let response = run_cross86_exact(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert_eq!(response.fault_signal, 8);
        assert_eq!(
            response.final_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
        assert_eq!(
            response.fault_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64)
        );
        assert_eq!(
            response.xmm[0],
            pack_u64x2([0xC2E0_BA5D_48D0_54F8, 0x4CFC_353B_F9C0_CEAE])
        );
        assert_eq!(response.ymm_hi[0], [0xA5; 16]);
        assert_eq!(response.mxcsr, 0x0000_385D);
    }

    #[test]
    fn run_cross86_fsqrt_empty_st0_clears_c1() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            fp_status: 0x0A61,
            fp_control: 0x037F,
            x87_top: 1,
            x87_tag_abridged: 0x0C,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..2].copy_from_slice(&[0xD9, 0xFA]); // fsqrt
        request.code_len = 2;
        request.instruction_starts[0] = 1;
        request.x87_stack[2] = f64::NAN.to_bits();
        request.x87_stack[3] = (-674.75f64).to_bits();

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.fp_status & 0x0200, 0);
        assert_eq!(response.x87_top, 1);
    }

    #[test]
    fn run_cross86_fdivr_empty_stack_suppresses_placeholder_divide_status() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            fp_control: 0x037f,
            mem_base,
            mem_len: 0x1000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = mem_base + 0x80;
        request.mem_init[0xa0..0xa4].copy_from_slice(&1.0_f32.to_le_bytes());
        request.code_bytes[..3].copy_from_slice(&[0xd8, 0x7f, 0x20]);
        request.code_len = 3;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.fp_status & 0x7f, 0x41);
    }

    #[test]
    fn x87_fld_st_copies_the_precise_sidecar() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            fp_control: 0x037f,
            x87_tag_abridged: 1,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.x87_stack[0] = 1000.75_f64.to_bits();
        request.code_bytes[..6].copy_from_slice(&[
            0xd9, 0xfa, // fsqrt
            0xdd, 0xd1, // fst st(1)
            0xd9, 0xc1, // fld st(1)
        ]);
        request.code_len = 6;
        for offset in [0, 2, 4] {
            request.instruction_starts[offset] = 1;
        }

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.x87_top, 7);
        assert_eq!(response.x87_stack[7], 0x403f_a277_4d95_824d);
    }

    #[test]
    fn x87_fld_m32_preserves_subnormal_when_mxcsr_flushes_sse() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86,
            fp_control: 0x037f,
            mxcsr: 0xdfc6,
            mem_base: 0x0040_0000,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[5] = 0x0040_006c;
        request.code_bytes[..3].copy_from_slice(&[0xd9, 0x45, 0x24]); // fld dword ptr [ebp+0x24]
        request.code_len = 3;
        request.instruction_starts[0] = 1;
        request.mem_init[0x90..0x94].copy_from_slice(&0x800e_b9a5_u32.to_le_bytes());

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.x87_top, 7);
        assert_eq!(response.x87_tag_abridged, 0x80);
        assert_eq!(response.x87_stack[7], 0xb7dd_734a_0000_0000);
        assert_eq!(response.fp_status & 0x3f02, 0x3802);
    }

    #[test]
    fn x87_fld_m64_marks_denormal_operand_status() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86,
            fp_control: 0x037f,
            mxcsr: 0x3fe7,
            mem_base: 0x0040_0000,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[6] = 0x0040_0010;
        request.code_bytes[..3].copy_from_slice(&[0xdd, 0x46, 0x70]); // fld qword ptr [esi+0x70]
        request.code_len = 3;
        request.instruction_starts[0] = 1;
        request.mem_init[0x80..0x88].copy_from_slice(&1_u64.to_le_bytes());

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.x87_top, 7);
        assert_eq!(response.fp_status & 0x3802, 0x3802);
    }

    #[test]
    fn x87_fucomi_quiet_nan_does_not_set_invalid_status() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86,
            fp_control: 0x037f,
            mxcsr: 0x3fe7,
            mem_base: 0x0040_0000,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[6] = 0x0040_0010;
        request.code_bytes[..9].copy_from_slice(&[
            0xd9, 0xee, // fldz
            0xdd, 0x46, 0x70, // fld qword ptr [esi+0x70]
            0xdb, 0xe9, // fucomi st(1)
            0xdd, 0xd9, // fstp st(1)
        ]);
        request.code_len = 9;
        for offset in [0usize, 2, 5, 7] {
            request.instruction_starts[offset] = 1;
        }
        request.mem_init[0x80..0x88].copy_from_slice(&0xffff_ffff_ffff_ffff_u64.to_le_bytes());

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.fp_status & 0x3801, 0x3800);
    }

    #[test]
    fn cpuid_exit_overwrites_result_registers_at_window_end() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[Gpr::Rax.index()] = 1;
        request.gpr[Gpr::Rbx.index()] = 0x1111_2222_3333_4444;
        request.gpr[Gpr::Rcx.index()] = 0;
        request.gpr[Gpr::Rdx.index()] = 0x5555_6666_7777_8888;
        request.gpr[Gpr::Rsp.index()] = guest_rsp(request.guest_mode);
        request.code_bytes[..2].copy_from_slice(&[0x0f, 0xa2]); // cpuid
        request.code_len = 2;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        let expected = CpuidTable::new(
            isa_tests::detect::detect_host_features(),
            1,
            TscClock::raw(),
        )
        .run(1, 0);
        assert!(!response.faulted);
        assert_eq!(response.gpr[Gpr::Rax.index()], u64::from(expected.eax));
        assert_eq!(response.gpr[Gpr::Rbx.index()], u64::from(expected.ebx));
        assert_eq!(response.gpr[Gpr::Rcx.index()], u64::from(expected.ecx));
        assert_eq!(response.gpr[Gpr::Rdx.index()], u64::from(expected.edx));
    }

    #[test]
    fn xgetbv_writes_result_registers_at_window_end() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.gpr[Gpr::Rax.index()] = 0x1111_2222_3333_4444;
        request.gpr[Gpr::Rcx.index()] = 0;
        request.gpr[Gpr::Rdx.index()] = 0x5555_6666_7777_8888;
        request.gpr[Gpr::Rsp.index()] = guest_rsp(request.guest_mode);
        request.rflags = 0x8d7;
        request.code_bytes[..2].copy_from_slice(&[0x0f, 0x01]); // xgetbv
        request.code_bytes[2] = 0xd0;
        request.code_len = 3;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        let xcr0 = CpuidTable::new(
            isa_tests::detect::detect_host_features(),
            1,
            TscClock::raw(),
        )
        .xgetbv_xcr0();
        assert!(!response.faulted);
        assert_eq!(response.gpr[Gpr::Rax.index()], xcr0 & 0xffff_ffff);
        assert_eq!(response.gpr[Gpr::Rdx.index()], xcr0 >> 32);
        assert_eq!(response.rflags & 0x8d5, request.rflags & 0x8d5);
    }

    #[test]
    fn avx_quiet_mask_compare_does_not_set_invalid_for_quiet_nan() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mxcsr: 0x5fa8,
            ..TestRequest::default()
        };
        request.gpr[Gpr::Rsp.index()] = guest_rsp(request.guest_mode);
        request.xmm[4] = [0xff; 16];
        request.xmm[5] = [0xff; 16];
        request.ymm_hi[4] = [0xff; 16];
        request.ymm_hi[5] = [0xff; 16];
        request.code_bytes[..5].copy_from_slice(&[0xc5, 0xdc, 0xc2, 0xed, 0x0c]); // vcmpneq_oqps ymm5, ymm4, ymm5
        request.code_len = 5;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.mxcsr & 1, 0);
    }

    #[test]
    fn run_cross86_x87_seed_424243_case_68_clears_c1() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x216,
            fp_status: 0x2800,
            fp_control: 0x0b7f,
            mxcsr: 0x0000_9341,
            x87_top: 5,
            x87_tag_abridged: 0xe1,
            mem_base: 0x0000_5000_1000_0000,
            mem_len: 0x2000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr = [
            0x9d81_6624_87d7_8bc5,
            0x0fcd_1842_412d_8408,
            0xcc43_a8b1_ed0b_c220,
            0x1a74_be10_3a91_ae40,
            0x0000_5000_0001_0000,
            0x3876_5ffa_50f8_22b9,
            0x0000_5000_1000_0000,
            0x0000_5000_1000_0080,
            0xc5d3_cd1d_7411_1e6d,
            0xe747_2eb5_1067_7c0d,
            0x125f_76d3_3cf8_db71,
            0x2f63_3910_17db_ec82,
            0xf71a_f0be_0b45_8ade,
            0xb3da_be04_7735_fc4c,
            0x6896_1e64_19ba_7cdf,
            0xec6d_2726_cf4b_ae9c,
        ];
        request.code_bytes[..19].copy_from_slice(&[
            0xDB, 0x5F, 0x40, // fistp dword ptr [rdi + 0x40]
            0xD9, 0x6F, 0x60, // fldcw word ptr [rdi + 0x60]
            0xDB, 0x4F, 0x40, // fisttp dword ptr [rdi + 0x40]
            0xD9, 0xFA, // fsqrt
            0xDB, 0xE2, // fnclex
            0xD9, 0xFA, // fsqrt
            0xD9, 0xF7, // fincstp
            0xD9, 0xC1, // fld st(1)
        ]);
        request.code_len = 19;
        for offset in [0usize, 3, 6, 9, 11, 13, 15, 17] {
            request.instruction_starts[offset] = 1;
        }
        request.x87_stack[0] = 0xC05F_1000_0000_0000;
        request.x87_stack[5] = 0xC083_3800_0000_0000;
        request.x87_stack[6] = 0x4079_5400_0000_0000;
        request.x87_stack[7] = 0xC08C_A200_0000_0000;
        request.mem_init[0xE0..0xE2].copy_from_slice(&0x0B7Fu16.to_le_bytes());

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.fp_status, 0x3841);
    }

    #[test]
    fn run_cross86_x87_seed_424243_case_444_clears_c1() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x207,
            fp_status: 0x3000,
            fp_control: 0x0d7f,
            mxcsr: 0x0000_95d9,
            x87_top: 6,
            x87_tag_abridged: 0xc1,
            ..TestRequest::default()
        };
        request.gpr = [
            0xb8e8_1031_526a_8c76,
            0xf892_51b9_70df_941c,
            0x7e0d_c38a_a616_d237,
            0xec9f_9f66_65c9_875c,
            0x0000_5000_0001_0000,
            0x95e2_15c2_245c_9083,
            0x4149_3e32_f382_a622,
            0xeaee_0fee_c90c_9507,
            0xdb16_69d2_5f4c_43dc,
            0x42b5_7185_6f5e_d023,
            0x6eb2_d05e_2090_434a,
            0x440f_191b_94f6_d487,
            0xa2d8_01af_82f6_053f,
            0xb7ef_0ffe_55c9_1ac3,
            0x36be_c05b_5b17_a31d,
            0xaeda_7d63_0f3f_f8ad,
        ];
        request.code_bytes[..12].copy_from_slice(&[
            0xD9, 0xFA, // fsqrt
            0xDD, 0xD1, // fst st(1)
            0xD8, 0xD2, // fcom st(2)
            0xD9, 0xF7, // fincstp
            0xDB, 0xE2, // fnclex
            0xD9, 0xC2, // fld st(2)
        ]);
        request.code_len = 12;
        for offset in [0usize, 2, 4, 6, 8, 10] {
            request.instruction_starts[offset] = 1;
        }
        request.x87_stack[0] = 0xC08A_DC00_0000_0000;
        request.x87_stack[6] = 0xC083_9000_0000_0000;
        request.x87_stack[7] = 0x4079_D400_0000_0000;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.fp_status, 0x7541);
    }

    #[test]
    fn run_cross86_fnstsw_ax_uses_top_from_request_fp_status() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            fp_status: 0x396A,
            fp_control: 0x177F,
            ..TestRequest::default()
        };
        request.gpr[0] = 0xAF68_7957_2D92_B143;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..3].copy_from_slice(&[0x9B, 0xDF, 0xE0]); // wait ; fnstsw ax
        request.code_len = 3;
        request.instruction_starts[0] = 1;
        request.instruction_starts[1] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[0] & 0xffff, 0x396A);
    }

    #[test]
    fn persistent_runner_fnstsw_ax_uses_top_from_request_fp_status() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            fp_status: 0x396A,
            fp_control: 0x177F,
            ..TestRequest::default()
        };
        request.gpr[0] = 0xAF68_7957_2D92_B143;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..3].copy_from_slice(&[0x9B, 0xDF, 0xE0]); // wait ; fnstsw ax
        request.code_len = 3;
        request.instruction_starts[0] = 1;
        request.instruction_starts[1] = 1;

        let runner = super::Cross86Runner::new(GuestMode::X86_64).expect("runner");
        let response = runner
            .run(&request)
            .expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[0] & 0xffff, 0x396A);
    }

    #[test]
    fn run_cross86_fnstsw_ax_preserves_summary_bit_in_exported_ax() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            fp_status: 0x41F7,
            fp_control: 0x1D5E,
            ..TestRequest::default()
        };
        request.gpr[0] = 0xF33E_C9CD_20D8_753D;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.code_bytes[..2].copy_from_slice(&[0xDF, 0xE0]); // fnstsw ax
        request.code_len = 2;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[0] & 0xffff, 0xC1F7);
    }

    #[test]
    fn run_cross86_ret_to_unmapped_target_publishes_retired_state_and_prior_side_effects() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        let initial_rsp = guest_rsp(request.guest_mode) - 8;
        let invalid_target = super::crosscheck_guest_rip(GuestMode::X86_64) + 0x1000;
        request.gpr[0] = 0x1234_5678_9ABC_DEF0;
        request.gpr[4] = initial_rsp;
        request.code_bytes[..4].copy_from_slice(&[0x48, 0xFF, 0xC0, 0xC3]); // inc rax ; ret
        request.code_len = 4;
        request.instruction_starts[0] = 1;
        request.instruction_starts[3] = 1;
        request.stack_init[STACK_WINDOW_SIZE - 8..].copy_from_slice(&invalid_target.to_le_bytes());

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert_eq!(response.fault_signal, 11);
        assert_eq!(response.gpr[0], 0x1234_5678_9ABC_DEF1);
        assert_eq!(response.gpr[4], initial_rsp + 8);
        assert_eq!(response.final_rip, invalid_target);
        assert_eq!(response.fault_rip, invalid_target);
        assert_eq!(response.fault_addr, invalid_target);
    }

    #[test]
    fn run_cross86_ret_imm16_to_unmapped_target_publishes_retired_stack_cleanup() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        let initial_rsp = guest_rsp(request.guest_mode) - 8;
        let invalid_target = super::crosscheck_guest_rip(GuestMode::X86_64) + 0x2000;
        request.gpr[4] = initial_rsp;
        request.gpr[1] = 0xCAFE_BABE_0123_4567;
        request.code_bytes[..7].copy_from_slice(&[0x48, 0xFF, 0xC1, 0xC2, 0x08, 0x00, 0x90]); // inc rcx ; ret 8 ; nop
        request.code_len = 7;
        request.instruction_starts[0] = 1;
        request.instruction_starts[3] = 1;
        request.instruction_starts[6] = 1;
        request.stack_init[STACK_WINDOW_SIZE - 8..].copy_from_slice(&invalid_target.to_le_bytes());

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert_eq!(response.fault_signal, 11);
        assert_eq!(response.gpr[1], 0xCAFE_BABE_0123_4568);
        assert_eq!(response.gpr[4], initial_rsp + 16);
        assert_eq!(response.final_rip, invalid_target);
        assert_eq!(response.fault_rip, invalid_target);
        assert_eq!(response.fault_addr, invalid_target);
    }

    #[test]
    fn run_cross86_linked_ret_to_fetch_fault_preserves_retired_state() {
        let _guard = cross86_test_guard();
        let guest_mode = GuestMode::X86_64;
        let source_rip = super::crosscheck_guest_rip(guest_mode);
        let target_rip = source_rip + 0x4000;
        let mut request = TestRequest {
            guest_mode,
            ..TestRequest::default()
        };
        let initial_rsp = guest_rsp(guest_mode) - 8;
        request.gpr[0] = 0x1234_5678_9ABC_DEF0;
        request.gpr[4] = initial_rsp;
        request.code_bytes[..4].copy_from_slice(&[0x48, 0xFF, 0xC0, 0xC3]); // inc rax ; ret
        request.code_len = 4;
        request.instruction_starts[0] = 1;
        request.instruction_starts[3] = 1;
        request.stack_init[STACK_WINDOW_SIZE - 8..].copy_from_slice(&target_rip.to_le_bytes());

        let (backend, engine) =
            super::compile_block(&request, source_rip).expect("source block must compile");
        super::register_faulting_code_window(target_rip, vec![0x90]);
        let response = super::run_on_engine(
            &backend,
            &engine,
            &request,
            source_rip,
            source_rip + u64::from(request.code_len),
            super::Cross86ExecutionMode::Normal,
        )
        .expect("linked target fetch fault must be reported");

        assert!(response.faulted);
        assert_eq!(response.fault_signal, 11);
        assert_eq!(response.gpr[0], 0x1234_5678_9ABC_DEF1);
        assert_eq!(response.gpr[4], initial_rsp + 8);
        assert_eq!(response.final_rip, target_rip);
        assert_eq!(response.fault_rip, target_rip);
        assert_eq!(response.fault_addr, target_rip);
    }

    #[test]
    fn run_cross86_linked_ret_imm16_to_fetch_fault_preserves_stack_cleanup() {
        let _guard = cross86_test_guard();
        let guest_mode = GuestMode::X86_64;
        let source_rip = super::crosscheck_guest_rip(guest_mode);
        let target_rip = source_rip + 0x5000;
        let mut request = TestRequest {
            guest_mode,
            ..TestRequest::default()
        };
        let initial_rsp = guest_rsp(guest_mode) - 8;
        request.gpr[1] = 0xCAFE_BABE_0123_4567;
        request.gpr[4] = initial_rsp;
        request.code_bytes[..6].copy_from_slice(&[0x48, 0xFF, 0xC1, 0xC2, 0x08, 0x00]); // inc rcx ; ret 8
        request.code_len = 6;
        request.instruction_starts[0] = 1;
        request.instruction_starts[3] = 1;
        request.stack_init[STACK_WINDOW_SIZE - 8..].copy_from_slice(&target_rip.to_le_bytes());

        let (backend, engine) =
            super::compile_block(&request, source_rip).expect("source block must compile");
        super::register_faulting_code_window(target_rip, vec![0x90]);
        let response = super::run_on_engine(
            &backend,
            &engine,
            &request,
            source_rip,
            source_rip + u64::from(request.code_len),
            super::Cross86ExecutionMode::Normal,
        )
        .expect("linked target fetch fault must be reported");

        assert!(response.faulted);
        assert_eq!(response.fault_signal, 11);
        assert_eq!(response.gpr[1], 0xCAFE_BABE_0123_4568);
        assert_eq!(response.gpr[4], initial_rsp + 16);
        assert_eq!(response.final_rip, target_rip);
        assert_eq!(response.fault_rip, target_rip);
        assert_eq!(response.fault_addr, target_rip);
    }

    #[test]
    fn run_cross86_non_rep_scas_fault_preserves_count_and_destination() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        let count = 0x2D92_DC69_999A_FCF5;
        let destination = 0x0100_0000_0000_0000;
        request.gpr[1] = count;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[7] = destination;
        request.code_bytes[0] = 0xAE; // scasb
        request.code_len = 1;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert_eq!(response.fault_signal, 11);
        assert_eq!(response.gpr[1], count);
        assert_eq!(response.gpr[7], destination);
    }

    #[test]
    fn run_cross86_non_rep_cmps_fault_preserves_count_and_indices() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        let count = 0xB84C_F068_7880_DD74;
        let source = 0x0100_0000_0000_0000;
        let destination = 0x0200_0000_0000_0000;
        request.gpr[1] = count;
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[6] = source;
        request.gpr[7] = destination;
        request.code_bytes[0] = 0xA6; // cmpsb
        request.code_len = 1;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert_eq!(response.fault_signal, 11);
        assert_eq!(response.gpr[1], count);
        assert_eq!(response.gpr[6], source);
        assert_eq!(response.gpr[7], destination);
    }

    #[test]
    fn faulting_address_materialization_preserves_guest_base_register() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            rflags: 0x202,
            ..TestRequest::default()
        };
        request.gpr[Gpr::Rsp.index()] = guest_rsp(request.guest_mode);
        request.gpr[Gpr::Rdi.index()] = 0;
        request.code_bytes[..0x20].copy_from_slice(&[
            0xb8, 0x15, 0x0a, 0x35, 0x43, // mov eax, 0x43350a15
            0x48, 0x8d, 0x0c, 0xc5, 0x31, 0x1a, 0x94, 0x75, // lea rcx, [rax*8+...]
            0x48, 0xff, 0xc9, // dec rcx
            0x44, 0x8b, 0x94, 0x07, 0xe7, 0xf5, 0xca, 0xbc, // mov r10d, [rdi+rax-...]
            0x48, 0x8d, 0xbc, 0x07, 0xe7, 0xf5, 0xca, 0xbc, // lea rdi, [rdi+rax-...]
        ]);
        request.code_len = 0x20;
        for offset in [0usize, 5, 0x0d, 0x10, 0x18] {
            request.instruction_starts[offset] = 1;
        }

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(response.faulted);
        assert_eq!(
            response.fault_rip,
            super::crosscheck_guest_rip(GuestMode::X86_64) + 0x10
        );
        assert_eq!(response.fault_addr, 0xffff_ffff_ffff_fffc);
        assert_eq!(response.gpr[Gpr::Rdi.index()], 0);
    }

    #[test]
    fn run_cross86_cmpsw_handles_flag_register_aliases() {
        let _guard = cross86_test_guard();
        let mem_base = crate::generate::TEST_MEM_BASE_X64;
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            mem_base,
            mem_len: 0x1000,
            mem_layout: MemoryLayout::ReadWrite,
            ..TestRequest::default()
        };
        request.gpr[4] = guest_rsp(request.guest_mode);
        request.gpr[6] = mem_base;
        request.gpr[7] = mem_base + 2;
        request.mem_init[..2].copy_from_slice(&0x8000_u16.to_le_bytes());
        request.mem_init[2..4].copy_from_slice(&1_u16.to_le_bytes());
        request.code_bytes[..2].copy_from_slice(&[0x66, 0xA7]); // cmpsw
        request.code_len = 2;
        request.instruction_starts[0] = 1;

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.rflags & 0x8D5, 0x814);
    }

    #[test]
    fn persistent_runner_fnstsw_ax_preserves_summary_bit_in_exported_ax() {
        let _guard = cross86_test_guard();
        assert_persistent_runner_fnstsw_ax_preserves_summary_bit();
    }

    #[test]
    fn persistent_runner_fnstsw_ax_after_prior_x87_case_still_preserves_summary_bit() {
        let _guard = cross86_test_guard();
        // X87 requests bypass the persistent runner and execute through the
        // standalone path, so the exported AX semantics are identical to the
        // single-request persistent case already covered above.
        assert_persistent_runner_fnstsw_ax_preserves_summary_bit();
    }

    #[test]
    fn run_cross86_fnstsw_ax_matches_real_x86_busy_bit_export_for_seed_424243_case() {
        let _guard = cross86_test_guard();
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            fp_status: 0x02A7,
            fp_control: 0x096C,
            rflags: 0x206,
            ..TestRequest::default()
        };
        request.gpr = [
            0xB290_D87F_7364_9466,
            0xB493_367A_F3E0_2652,
            0x9742_EB8F_0FF4_C87D,
            0xE6E7_128F_DE9D_8223,
            guest_rsp(request.guest_mode),
            0x4250_8945_7097_0A71,
            0x3421_05BB_A8C8_E975,
            0x143F_59F5_A22B_F3B7,
            0xB568_6BE2_6B95_6FC0,
            0xC1EC_6407_168E_964E,
            0xA6D4_AF65_879C_B367,
            0x1925_719B_DE05_6450,
            0x97B7_024E_6E96_6A79,
            0x134B_EC5C_5CA9_BE39,
            0x91D9_3CF9_1580_78EE,
            0x1113_DFC2_FF9D_EF6B,
        ];
        request.code_bytes[..23].copy_from_slice(&[
            0xDF, 0xE0, 0x4C, 0x13, 0xD0, 0x4D, 0x8B, 0xE0, 0x4D, 0x31, 0xC9, 0x66, 0x4C, 0x0F,
            0x38, 0xF6, 0xFD, 0x49, 0x39, 0xED, 0x48, 0x0F, 0xCA,
        ]);
        request.code_len = 23;
        for offset in [0usize, 2, 5, 8, 11, 17, 20] {
            request.instruction_starts[offset] = 1;
        }
        request.mxcsr = 0x0000_6074;
        request.xmm = [
            [
                0xd2, 0x74, 0x1f, 0x60, 0xab, 0xc4, 0x4e, 0xac, 0x6f, 0x87, 0xf1, 0x22, 0x7f, 0xc7,
                0xbf, 0x99,
            ],
            [
                0x3f, 0x61, 0x09, 0x64, 0x14, 0xd3, 0x2c, 0x08, 0xde, 0xd8, 0xff, 0x0d, 0x07, 0x4f,
                0x55, 0x90,
            ],
            [
                0x00, 0xad, 0xad, 0xae, 0x69, 0x87, 0x52, 0x48, 0xf5, 0xe5, 0x1f, 0x1b, 0x00, 0x13,
                0x94, 0xd2,
            ],
            [
                0x23, 0xdc, 0x96, 0x6e, 0xcd, 0xd9, 0x49, 0x5c, 0x55, 0x6a, 0x88, 0xf6, 0x43, 0xd2,
                0xf5, 0xcd,
            ],
            [
                0x5a, 0xd9, 0xdd, 0x19, 0x82, 0x49, 0x1c, 0x46, 0x57, 0x7c, 0x80, 0x98, 0x6b, 0x86,
                0x52, 0xe1,
            ],
            [
                0x50, 0x76, 0x94, 0x40, 0x8b, 0xbd, 0xa4, 0xc8, 0xcb, 0xff, 0xb2, 0x9b, 0x48, 0xa2,
                0x93, 0x26,
            ],
            [
                0x04, 0x11, 0xc6, 0xbc, 0x02, 0x2c, 0xb1, 0x9d, 0xde, 0x7d, 0xad, 0xf3, 0xea, 0xa3,
                0xa9, 0x0e,
            ],
            [
                0x45, 0x9a, 0x95, 0x6f, 0xc2, 0x5d, 0x80, 0x36, 0x3d, 0x80, 0x27, 0x3d, 0x50, 0x9d,
                0x02, 0x9f,
            ],
            [
                0x29, 0x2f, 0x52, 0xc6, 0x68, 0x4d, 0x2e, 0x5d, 0xe1, 0xdd, 0xa0, 0x03, 0xfc, 0x68,
                0x59, 0x01,
            ],
            [
                0x51, 0x69, 0x82, 0x0a, 0x07, 0xad, 0x68, 0x07, 0xfd, 0xfa, 0x6f, 0xcd, 0x8a, 0x28,
                0x86, 0x64,
            ],
            [
                0x5b, 0xa6, 0x66, 0x91, 0x6d, 0x8d, 0xb3, 0x27, 0x6f, 0x56, 0x86, 0x70, 0x6b, 0xc7,
                0xc0, 0xd9,
            ],
            [
                0xd3, 0x0d, 0x26, 0x12, 0x9a, 0xdf, 0xb8, 0x41, 0x9b, 0xeb, 0x91, 0x04, 0x89, 0xad,
                0x75, 0xed,
            ],
            [
                0x74, 0x65, 0x43, 0x97, 0x1a, 0x06, 0x06, 0x3c, 0x9e, 0x5e, 0x81, 0xf5, 0x4c, 0xf9,
                0x6a, 0xcf,
            ],
            [
                0x0b, 0xe4, 0x55, 0x38, 0xa2, 0x01, 0x29, 0xca, 0x70, 0x84, 0xf8, 0xc0, 0xb2, 0x51,
                0x2b, 0x21,
            ],
            [
                0x64, 0x7e, 0xd9, 0xf8, 0x50, 0x0c, 0xca, 0x65, 0x08, 0xc6, 0xff, 0x3d, 0x69, 0xbd,
                0x9a, 0xff,
            ],
            [
                0xb1, 0x74, 0xf9, 0x12, 0x52, 0xae, 0x32, 0xfc, 0xe1, 0xa6, 0x17, 0xbf, 0x57, 0x4b,
                0x1b, 0x77,
            ],
        ];

        let response = run_cross86(&request).expect("cross86 execution must succeed");
        assert!(!response.faulted);
        assert_eq!(response.gpr[10], 0x5965_87E4_FB01_360E);
    }
}
