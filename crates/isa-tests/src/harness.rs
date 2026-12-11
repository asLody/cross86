use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(target_arch = "aarch64")]
use backend_aarch64::cpuid::{CpuidTable, cross86_cpuid_helper};
use backend_aarch64::{Aarch64Backend, HostFeatures, SemanticPolicy, TranslationOptions, TsoMode};
use iced_x86::{Code, Decoder, DecoderError, DecoderOptions, Instruction};
use runtime::code::{BlockBudget, CodeHeap, CodeHeapConfig, CodeHeapPlatform};
use runtime::compile::CodeSource;
use runtime::context::{Gpr, GuestContext, SEGMENT_BASE_DIRTY_FS, SEGMENT_BASE_DIRTY_GS};
use runtime::execution::{Engine, EngineConfig, EngineThread, ExecutionResult, ExitRecord};
#[cfg(target_arch = "aarch64")]
use runtime::execution::{ExitTag, IntegerDivide};
use runtime::fault::SynchronousFault;
use runtime::frontend::{
    CacheDomain, EnvironmentId, Frontend, FrontendThread, GuestMode, SegmentDescriptor,
};
#[cfg(target_arch = "aarch64")]
use runtime::helpers::integer_divide;
use runtime::memory::ExecutableRange;
use runtime::memory::FrontendMemoryError;

#[cfg(target_arch = "aarch64")]
use crate::backpatch_signal::BackpatchSignalGuard;
use crate::case::{
    AsmCaseDocument, CaseConfig, FaultExpectation, GuestModeConfig, MemoryMapSpec,
    SegmentBaseRegister, parse_case_document,
};
use crate::coverage::collect_coverage_keys;
use crate::detect::detect_host_features;
use crate::profile::{from_translation_options, matches};

const DEFAULT_GUEST_RIP: u64 = 0x20_0000;
#[cfg(target_arch = "aarch64")]
const MAX_CASE_BLOCK_EXECUTIONS: usize = 10_000;
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn trace_cases_enabled() -> bool {
    std::env::var_os("CROSS86_ISA_TRACE_CASES").is_some()
}

fn case_filter() -> Option<String> {
    std::env::var("CROSS86_ISA_CASE_FILTER").ok()
}
const ISA_TEST_DIRECT_MAP_BASE: u64 = 0x7000_0000_0000;
const ISA_TEST_DIRECT_MAP_SIZE: u64 = 0x0000_4000_0000; // 256 GiB direct-map window
const ISA_TEST_X86_ADDRESS_SPACE_LIMIT: u64 = 1u64 << 32;
const ISA_TEST_DEFAULT_STACK_SIZE: usize = 8192;
const ISA_TEST_DEFAULT_STACK_X86_BASE: u64 = 0x3000_0000;
const ISA_TEST_DEFAULT_STACK_X64_BASE: u64 = ISA_TEST_DIRECT_MAP_BASE + 0x0100_0000;
const ISA_TEST_DEFAULT_STACK_RSP_OFFSET: u64 = 0x1000;

fn x86_address_range_fits(base: u64, len: usize) -> bool {
    let Some(end) = base.checked_add(len as u64) else {
        return false;
    };
    end <= ISA_TEST_X86_ADDRESS_SPACE_LIMIT
}

fn uses_exact_guest_mapping(guest_mode: GuestMode, base: u64, len: usize) -> bool {
    match guest_mode {
        GuestMode::X86 => false,
        GuestMode::X86_64 => {
            let Some(end) = base.checked_add(len as u64) else {
                return false;
            };
            // In 64-bit mode, some cases intentionally exercise low linear
            // addresses, including address-size override forms that zero-extend
            // through 32 bits. Those mappings must preserve the architected
            // guest address instead of translating registers to an arbitrary
            // host backing pointer.
            if end <= ISA_TEST_X86_ADDRESS_SPACE_LIMIT {
                return true;
            }
            let Some(window_end) = ISA_TEST_DIRECT_MAP_BASE.checked_add(ISA_TEST_DIRECT_MAP_SIZE)
            else {
                return false;
            };
            base >= ISA_TEST_DIRECT_MAP_BASE && end <= window_end
        }
    }
}

#[cfg(not(unix))]
compile_error!("isa-tests pseudo frontend code heap platform is only implemented for unix targets");

#[cfg(target_os = "macos")]
type MachVmAddress = u64;
#[cfg(target_os = "macos")]
type MachVmSize = u64;
#[cfg(target_os = "macos")]
type MachPortName = libc::c_uint;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    static mach_task_self_: MachPortName;
    fn mach_vm_allocate(
        target: MachPortName,
        address: *mut MachVmAddress,
        size: MachVmSize,
        flags: libc::c_int,
    ) -> libc::c_int;
    fn mach_vm_deallocate(
        target: MachPortName,
        address: MachVmAddress,
        size: MachVmSize,
    ) -> libc::c_int;
}

#[cfg(all(
    target_arch = "aarch64",
    unix,
    not(any(target_os = "macos", target_os = "ios"))
))]
use core::arch::asm;

#[cfg(any(target_os = "macos", target_os = "ios"))]
unsafe extern "C" {
    fn pthread_jit_write_protect_supported_np() -> libc::c_int;
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *const core::ffi::c_void, len: usize);
}

#[cfg(unix)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct DecodeWindowRecord {
    host_addr: usize,
    len_bytes: usize,
}

#[cfg(unix)]
fn decode_window_registry() -> &'static Mutex<BTreeMap<u64, DecodeWindowRecord>> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<u64, DecodeWindowRecord>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[cfg(unix)]
fn register_decode_window(guest_rip: u64, bytes: &[u8]) {
    let mut registry = match decode_window_registry().lock() {
        Ok(value) => value,
        Err(poisoned) => poisoned.into_inner(),
    };
    registry.insert(
        guest_rip,
        DecodeWindowRecord {
            host_addr: bytes.as_ptr() as usize,
            len_bytes: bytes.len(),
        },
    );
}

#[cfg(unix)]
fn decode_window_for_rip(guest_rip: u64) -> Option<(u64, DecodeWindowRecord)> {
    let registry = match decode_window_registry().lock() {
        Ok(value) => value,
        Err(poisoned) => poisoned.into_inner(),
    };
    let (start, record) = registry.range(..=guest_rip).next_back()?;
    let end = start.checked_add(record.len_bytes as u64)?;
    if guest_rip >= *start && guest_rip < end {
        Some((*start, *record))
    } else {
        None
    }
}

#[cfg(unix)]
#[derive(Clone, Debug)]
struct IsaTestsFrontend {
    init_segbase: BTreeMap<(SegmentBaseRegister, u16), u64>,
}

#[cfg(unix)]
impl IsaTestsFrontend {
    fn lookup_segment_base(&self, register: SegmentBaseRegister, selector: u16) -> Option<u64> {
        self.init_segbase.get(&(register, selector)).copied()
    }
}

#[cfg(unix)]
impl CodeSource for IsaTestsFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let Some((start, record)) = decode_window_for_rip(guest_rip) else {
            return Err(FrontendMemoryError::Unmapped);
        };
        let Some(end) = start.checked_add(record.len_bytes as u64) else {
            return Err(FrontendMemoryError::Fault);
        };
        Ok(ExecutableRange { start, end })
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        let Some((start, record)) = decode_window_for_rip(guest_rip) else {
            return Err(FrontendMemoryError::Unmapped);
        };
        let end = start
            .checked_add(record.len_bytes as u64)
            .ok_or(FrontendMemoryError::Fault)?;
        let read_end = guest_rip
            .checked_add(dst.len() as u64)
            .ok_or(FrontendMemoryError::Fault)?;
        if read_end > end {
            return Err(FrontendMemoryError::Fault);
        }
        let offset = guest_rip
            .checked_sub(start)
            .ok_or(FrontendMemoryError::Fault)? as usize;
        let src_addr = record
            .host_addr
            .checked_add(offset)
            .ok_or(FrontendMemoryError::Fault)?;
        unsafe {
            // SAFETY: registry binds guest ranges to backing host slices for this exact span.
            core::ptr::copy_nonoverlapping(src_addr as *const u8, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }
}

#[cfg(unix)]
impl Frontend for IsaTestsFrontend {}

#[cfg(unix)]
impl FrontendThread for IsaTestsFrontend {
    fn segment_descriptor(&self, selector: u16) -> Option<SegmentDescriptor> {
        match selector >> 3 {
            4 => Some(SegmentDescriptor::flat_user_code(false)),
            5 => Some(SegmentDescriptor::flat_user_data()),
            6 => Some(SegmentDescriptor::flat_user_code(true)),
            _ => None,
        }
    }

    fn refresh_segment_bases(&self, guest_context: &mut GuestContext, dirty_mask: u8) -> u8 {
        let mut handled = 0;

        if dirty_mask & SEGMENT_BASE_DIRTY_FS != 0 {
            if guest_context.fs == 0 {
                guest_context.fs_base = 0;
                handled |= SEGMENT_BASE_DIRTY_FS;
            } else if let Some(base) =
                self.lookup_segment_base(SegmentBaseRegister::Fs, guest_context.fs)
            {
                guest_context.fs_base = base;
                handled |= SEGMENT_BASE_DIRTY_FS;
            }
        }

        if dirty_mask & SEGMENT_BASE_DIRTY_GS != 0 {
            if guest_context.gs == 0 {
                guest_context.gs_base = 0;
                handled |= SEGMENT_BASE_DIRTY_GS;
            } else if let Some(base) =
                self.lookup_segment_base(SegmentBaseRegister::Gs, guest_context.gs)
            {
                guest_context.gs_base = base;
                handled |= SEGMENT_BASE_DIRTY_GS;
            }
        }

        handled
    }
}

#[cfg(unix)]
fn code_heap_platform() -> CodeHeapPlatform {
    CodeHeapPlatform {
        page_size: || {
            let size = unsafe {
                // SAFETY: querying process page size.
                libc::sysconf(libc::_SC_PAGESIZE)
            };
            if size <= 0 {
                panic!("isa-tests page size query failed");
            }
            size as usize
        },
        map_exec_region: |size_bytes| unsafe {
            // SAFETY: mapping anonymous private executable pages for JIT code.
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
        unmap_exec_region: |base_addr, size_bytes| unsafe {
            // SAFETY: unmapping region returned by mmap.
            libc::munmap(base_addr as *mut _, size_bytes) == 0
        },
        protect_guard_page: |addr, len| unsafe {
            // SAFETY: applying no-access protection to the mapped guard page.
            let _ = libc::mprotect(addr as *mut _, len, libc::PROT_NONE);
        },
        begin_write_window: || {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            unsafe {
                // SAFETY: Apple JIT API toggles per-thread write protection.
                if pthread_jit_write_protect_supported_np() != 0 {
                    pthread_jit_write_protect_np(0);
                }
            }
        },
        end_write_window: || {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            unsafe {
                // SAFETY: restore write protection after code writes.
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
                // SAFETY: range belongs to mapped executable pages.
                sys_icache_invalidate(addr as *const core::ffi::c_void, len_bytes);
            }

            #[cfg(all(
                target_arch = "aarch64",
                not(any(target_os = "macos", target_os = "ios"))
            ))]
            {
                sync_icache_range(addr, addr.saturating_add(len_bytes));
            }
        },
    }
}

#[cfg(all(
    target_arch = "aarch64",
    unix,
    not(any(target_os = "macos", target_os = "ios"))
))]
fn sync_icache_range(start_addr: usize, end_addr: usize) {
    if end_addr <= start_addr {
        return;
    }

    let (dcache_line, icache_line) = cache_line_sizes();
    let mut daddr = align_down(start_addr, dcache_line);
    while daddr < end_addr {
        unsafe {
            // SAFETY: cache maintenance op over mapped writable addresses.
            asm!("dc cvau, {addr}", addr = in(reg) daddr, options(nostack, preserves_flags));
        }
        daddr = daddr.saturating_add(dcache_line);
    }
    unsafe {
        // SAFETY: data synchronization barrier.
        asm!("dsb ish", options(nostack, preserves_flags));
    }

    let mut iaddr = align_down(start_addr, icache_line);
    while iaddr < end_addr {
        unsafe {
            // SAFETY: invalidate icache line for published code range.
            asm!("ic ivau, {addr}", addr = in(reg) iaddr, options(nostack, preserves_flags));
        }
        iaddr = iaddr.saturating_add(icache_line);
    }
    unsafe {
        // SAFETY: completes cache visibility ordering.
        asm!("dsb ish", options(nostack, preserves_flags));
        asm!("isb", options(nostack, preserves_flags));
    }
}

#[cfg(all(
    target_arch = "aarch64",
    unix,
    not(any(target_os = "macos", target_os = "ios"))
))]
fn cache_line_sizes() -> (usize, usize) {
    let ctr_el0: u64;
    unsafe {
        // SAFETY: read-only system register access.
        asm!("mrs {out}, ctr_el0", out = out(reg) ctr_el0, options(nostack, preserves_flags));
    }
    // CTR_EL0[19:16] = DminLine (dcache), CTR_EL0[3:0] = IminLine (icache).
    let dcache_shift = ((ctr_el0 >> 16) & 0xF) as usize;
    let icache_shift = (ctr_el0 & 0xF) as usize;
    (4usize << dcache_shift, 4usize << icache_shift)
}

#[cfg(all(
    target_arch = "aarch64",
    unix,
    not(any(target_os = "macos", target_os = "ios"))
))]
fn align_down(addr: usize, line: usize) -> usize {
    addr & !(line.saturating_sub(1))
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ProfileSpec {
    pub id: &'static str,
    pub options: TranslationOptions,
    pub host_features: HostFeatures,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RunSummary {
    pub discovered_cases: usize,
    pub executed_runs: usize,
    pub skipped_runs: usize,
    pub coverage_keys: BTreeSet<String>,
}

pub fn has_nasm() -> bool {
    let output = Command::new("nasm").arg("-v").output();
    match output {
        Ok(result) => result.status.success(),
        Err(_) => false,
    }
}

pub fn supports_low_address_x64_exact_maps() -> bool {
    #[cfg(target_os = "macos")]
    {
        false
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

pub fn default_profile_specs() -> Vec<ProfileSpec> {
    let host = detect_host_features();
    // ISA cases compare complete architectural state, including state
    // delivered at synchronous fault boundaries.
    vec![
        ProfileSpec {
            id: "acqrel",
            options: TranslationOptions {
                tso_mode: TsoMode::AcqRel,
                strict_simd_alignment: true,
                semantics: SemanticPolicy::precise(),
                ..TranslationOptions::default()
            },
            host_features: host,
        },
        ProfileSpec {
            id: "barriered",
            options: TranslationOptions {
                tso_mode: TsoMode::Barriered,
                strict_simd_alignment: true,
                semantics: SemanticPolicy::precise(),
                ..TranslationOptions::default()
            },
            host_features: host,
        },
        ProfileSpec {
            id: "relaxed",
            options: TranslationOptions {
                tso_mode: TsoMode::Relaxed,
                strict_simd_alignment: true,
                semantics: SemanticPolicy::precise(),
                ..TranslationOptions::default()
            },
            host_features: host,
        },
        ProfileSpec {
            id: "performance",
            options: TranslationOptions {
                tso_mode: TsoMode::AcqRel,
                strict_simd_alignment: true,
                semantics: SemanticPolicy::performance(),
                ..TranslationOptions::default()
            },
            host_features: host,
        },
    ]
}

pub fn run_cases(cases_root: &Path, profiles: &[ProfileSpec]) -> Result<RunSummary, String> {
    if !cases_root.exists() {
        return Err(format!(
            "cases directory does not exist: {}",
            cases_root.display()
        ));
    }

    let case_paths = discover_asm_files(cases_root)?;
    if case_paths.is_empty() {
        return Err(format!("no asm cases found under {}", cases_root.display()));
    }

    let mut summary = RunSummary {
        discovered_cases: case_paths.len(),
        ..RunSummary::default()
    };

    for case_path in case_paths {
        let case_id = match case_path.strip_prefix(cases_root) {
            Ok(rel) => rel.to_string_lossy().replace('\\', "/"),
            Err(_) => case_path.to_string_lossy().to_string(),
        };

        if let Some(filter) = case_filter() {
            if !case_id.contains(&filter) {
                continue;
            }
        }

        let text = fs::read_to_string(&case_path)
            .map_err(|err| format!("failed to read {case_id}: {err}"))?;
        let document = parse_case_document(&text)
            .map_err(|err| format!("failed to parse {case_id}: {err}"))?;
        let guest_mode = guest_mode_from_config(&document.config);
        let machine = assemble_to_bin(&document.asm_body, guest_mode)
            .map_err(|err| format!("assembly failed for {case_id}: {err}"))?;
        if machine.is_empty() {
            return Err(format!("assembled binary is empty for {case_id}"));
        }
        if document.config.expect_fault.is_none() && document.config.expect_exit.is_none() {
            require_terminal_hlt(
                case_id.as_str(),
                &machine,
                initial_guest_rip(&document.config),
                guest_mode_bitness(guest_mode),
            )?;
        }

        let case_rip = initial_guest_rip(&document.config);
        let keys = collect_coverage_keys(&machine, case_rip, guest_mode_bitness(guest_mode))
            .map_err(|err| format!("coverage parse failed for {case_id}: {err}"))?;
        for key in keys {
            summary.coverage_keys.insert(key);
        }

        if trace_cases_enabled() {
            eprintln!("RUN {case_id}");
        }

        let matched_profiles = resolve_case_profiles(&case_id, &document, profiles)?;
        if matched_profiles.is_empty() {
            summary.skipped_runs += 1;
            continue;
        }
        for profile in matched_profiles {
            run_single_case(&case_id, &machine, &document, profile)?;
            summary.executed_runs += 1;
        }
    }

    Ok(summary)
}

fn resolve_case_profiles<'a>(
    case_id: &str,
    document: &AsmCaseDocument,
    profiles: &'a [ProfileSpec],
) -> Result<Vec<&'a ProfileSpec>, String> {
    if profiles.is_empty() {
        return Err("profile list is empty".to_owned());
    }

    if document.config.profile.is_empty() {
        let mut selected = vec![&profiles[0]];
        let run_performance = document.config.expect_fault.as_ref().is_none_or(|fault| {
            fault.signal == Some(8) || fault.trap == Some(0)
        });
        if run_performance {
            for profile in &profiles[1..] {
                if !profile.options.semantics.precise_faults {
                    selected.push(profile);
                }
            }
        }
        return Ok(selected);
    }

    let mut matched_indices = Vec::new();
    for (index, profile) in profiles.iter().enumerate() {
        let profile_view = from_translation_options(profile.options, profile.host_features);
        let ok = matches(&document.config.profile, &profile_view).map_err(|err| {
            format!(
                "profile predicate error in {case_id} [{}]: {err}",
                profile.id
            )
        })?;
        if ok {
            matched_indices.push(index);
        }
    }

    match matched_indices.as_slice() {
        [index] => Ok(vec![&profiles[*index]]),
        [] => {
            eprintln!(
                "  SKIP {case_id}: no profile matched [{}]",
                display_predicates(&document.config.profile)
            );
            Ok(Vec::new())
        }
        many => {
            let ids = many
                .iter()
                .map(|idx| profiles[*idx].id)
                .collect::<Vec<_>>()
                .join(", ");
            Err(format!(
                "ambiguous profile in {case_id}: matched multiple profiles ({ids}); use exact predicates"
            ))
        }
    }
}

fn display_predicates(predicates: &[crate::case::ProfilePredicate]) -> String {
    predicates
        .iter()
        .map(|entry| entry.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn discover_asm_files(root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir)
            .map_err(|err| format!("failed to read dir {}: {err}", dir.display()))?;
        for entry in entries {
            let entry = entry.map_err(|err| format!("failed to read dir entry: {err}"))?;
            let path = entry.path();
            let file_type = entry
                .file_type()
                .map_err(|err| format!("failed to stat {}: {err}", path.display()))?;
            if file_type.is_dir() {
                stack.push(path);
                continue;
            }
            if file_type.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("asm"))
                    .unwrap_or(false)
            {
                out.push(path);
            }
        }
    }

    out.sort();
    Ok(out)
}

fn run_single_case(
    case_id: &str,
    machine: &[u8],
    document: &AsmCaseDocument,
    profile: &ProfileSpec,
) -> Result<(), String> {
    let mut config = document.config.clone();
    let guest_mode = guest_mode_from_config(&config);

    // Most ISA cases care about instruction semantics rather than stack setup.
    // Provide a fixed default stack when the case does not specify RSP.
    ensure_default_stack(&mut config, guest_mode)?;

    // Apply auto-map and @check_all transformations
    apply_auto_map(&mut config)?;
    apply_check_all(&mut config);

    let frontend = IsaTestsFrontend {
        init_segbase: config.init_segbase.clone(),
    };
    let frontend_thread = frontend.clone();
    let frontend_refresh = frontend_thread.clone();
    let mut memory = build_memory_state(&config.init_map, guest_mode)?;
    apply_initial_memory(&mut memory, &config)?;
    memory.apply_requested_permissions()?;

    let mut guest = GuestContext {
        ..GuestContext::default()
    };
    apply_initial_registers(&mut guest, &memory, &config, guest_mode)?;
    if trace_cases_enabled() {
        eprintln!(
            "  init: rsp={:#x} rbp={:#x}",
            guest.gpr[Gpr::Rsp.index()],
            guest.gpr[Gpr::Rbp.index()]
        );
    }
    refresh_initial_segment_bases(&frontend_refresh, &mut guest, &config).map_err(|err| {
        format!(
            "{case_id} [{}] initial segment-base refresh failed: {err}",
            profile.id
        )
    })?;
    let case_rip = initial_guest_rip(&config);
    guest.rip = case_rip;

    let code_image = machine.to_vec();
    register_decode_window(case_rip, &code_image);
    let guest_mode = guest_mode_from_config(&config);

    let platform = code_heap_platform();
    let backend = Arc::new(Aarch64Backend::new(
        profile.host_features,
        profile.options,
        platform,
    ));
    let engine_config = EngineConfig::default().with_domain(CacheDomain::new(
        EnvironmentId::UNSPECIFIED,
        guest_mode,
        1,
        0,
    ));
    let engine_config = match config.block_budget {
        Some((instruction_limit, block_limit)) => engine_config.with_block_budget(BlockBudget {
            instruction_limit,
            block_limit,
        }),
        None => engine_config,
    };
    let code_heap = CodeHeap::new(CodeHeapConfig::default(), platform);
    let engine: Engine<Arc<Aarch64Backend>, IsaTestsFrontend> =
        Engine::new(Arc::clone(&backend), frontend, engine_config, code_heap);
    let mut thread_engine = engine.new_thread(frontend_thread);
    #[cfg(target_arch = "aarch64")]
    {
        let cpuid = CpuidTable::new(profile.host_features, 1, profile.options.tsc);
        guest.runtime.cpuid_table_ptr = (&cpuid as *const CpuidTable) as u64;
        guest.backend.xcr0 = cpuid.xgetbv_xcr0();
        let stop_on_first_exit = config.expect_exit.is_some();
        let mut report = None;
        for step in 0..MAX_CASE_BLOCK_EXECUTIONS {
            let mut current = run_engine_block(&mut thread_engine, backend.as_ref(), &mut guest)
                .map_err(|err| format!("{case_id} [{}] execution failed: {err}", profile.id))?;
            let Some(mut current_exit) = current.exit_record.exit_tag() else {
                return Err(format!(
                    "{case_id} [{}] engine report missing a valid exit tag",
                    profile.id
                ));
            };

            if current_exit == ExitTag::IntegerDivide {
                let operation = IntegerDivide::decode(current.exit_record.reserved)
                    .ok_or_else(|| format!("{case_id} [{}] invalid divide exit", profile.id))?;
                unsafe {
                    // SAFETY: the harness exclusively owns `guest` during execution.
                    integer_divide(&mut guest, current.exit_record.arg1, operation);
                }
                let fault = std::mem::take(&mut guest.runtime.fault);
                if fault.is_generated() {
                    guest.rip = current.exit_record.rip;
                    current.exit_record = ExitRecord::with_tag_rip(ExitTag::Trap, guest.rip);
                    current.synchronous_fault = Some(fault);
                    current_exit = ExitTag::Trap;
                } else {
                    continue;
                }
            }
            if current_exit == ExitTag::Cpuid {
                unsafe {
                    // SAFETY: the harness owns `guest`, and `cpuid` remains live
                    // until this case finishes executing.
                    cross86_cpuid_helper(&mut guest, 0);
                }
                continue;
            }
            report = Some(current);

            if stop_on_first_exit || !should_continue_case_execution(current_exit) {
                break;
            }

            if step + 1 == MAX_CASE_BLOCK_EXECUTIONS {
                return Err(format!(
                    "{case_id} [{}] exceeded block execution budget at rip {:#x}",
                    profile.id, guest.rip
                ));
            }
        }
        let report =
            report.ok_or_else(|| format!("{case_id} [{}] no block executed", profile.id))?;
        let Some(exit) = report.exit_record.exit_tag() else {
            return Err(format!(
                "{case_id} [{}] engine report missing a valid exit tag",
                profile.id
            ));
        };
        if trace_cases_enabled() {
            eprintln!(
                "  exit: tag={exit:?} guest_rip={:#x} exit_rip={:#x} rsp={:#x} rbp={:#x}",
                guest.rip,
                report.exit_record.rip,
                guest.gpr[Gpr::Rsp.index()],
                guest.gpr[Gpr::Rbp.index()],
            );
        }

        if let Some(ref expect_fault) = config.expect_fault {
            if exit != ExitTag::Trap {
                return Err(format!(
                    "{case_id} [{}] expected Trap exit for fault test, got {exit:?}",
                    profile.id
                ));
            }
            let fault = report.synchronous_fault.as_ref().ok_or_else(|| {
                format!(
                    "{case_id} [{}] trap exit missing synchronous fault report",
                    profile.id
                )
            })?;
            verify_expected_fault(fault, &report.exit_record, expect_fault, case_rip)
                .map_err(|err| format!("{case_id} [{}] fault check failed: {err}", profile.id))?;
        } else {
            let expected_exit = match config.expect_exit.as_deref() {
                Some(tag_str) => parse_exit_tag(tag_str).ok_or_else(|| {
                    format!(
                        "{case_id} [{}] unknown expect.exit tag '{tag_str}'",
                        profile.id
                    )
                })?,
                None => ExitTag::Trap,
            };
            if exit != expected_exit {
                return Err(format!(
                    "{case_id} [{}] exit tag mismatch: expected {expected_exit:?}, got {exit:?}",
                    profile.id
                ));
            }
        }

        refresh_pending_segment_bases(&frontend_refresh, &mut guest, &config).map_err(|err| {
            format!(
                "{case_id} [{}] final segment-base refresh failed: {err} (final exit {exit:?}, guest rip {:#x}, exit rip {:#x})",
                profile.id, guest.rip, report.exit_record.rip
            )
        })?;

        verify_expected_registers(&guest, &memory, &config, guest_mode).map_err(|err| {
            format!(
                "{case_id} [{}] register check failed: {err} (final exit {exit:?}, guest rip {:#x}, exit rip {:#x})",
                profile.id, guest.rip, report.exit_record.rip
            )
        })?;
        verify_expected_memory(&memory, &config).map_err(|err| {
            format!(
                "{case_id} [{}] memory check failed: {err} (final exit {exit:?}, guest rip {:#x}, exit rip {:#x})",
                profile.id, guest.rip, report.exit_record.rip
            )
        })?;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = block;
        let _ = trampoline_addr;
    }

    Ok(())
}

fn refresh_initial_segment_bases(
    frontend: &IsaTestsFrontend,
    guest: &mut GuestContext,
    config: &CaseConfig,
) -> Result<(), String> {
    let mut dirty_mask = 0;
    if !config.init_reg.contains_key("fs_base")
        && (guest.fs == 0
            || frontend
                .lookup_segment_base(SegmentBaseRegister::Fs, guest.fs)
                .is_some())
    {
        dirty_mask |= SEGMENT_BASE_DIRTY_FS;
    }
    if !config.init_reg.contains_key("gs_base")
        && (guest.gs == 0
            || frontend
                .lookup_segment_base(SegmentBaseRegister::Gs, guest.gs)
                .is_some())
    {
        dirty_mask |= SEGMENT_BASE_DIRTY_GS;
    }
    resolve_segment_bases(frontend, guest, dirty_mask, "initial")?;
    Ok(())
}

fn refresh_pending_segment_bases(
    frontend: &IsaTestsFrontend,
    guest: &mut GuestContext,
    config: &CaseConfig,
) -> Result<(), String> {
    let mut dirty_mask = 0;
    if guest.segment_base_dirty & SEGMENT_BASE_DIRTY_FS != 0
        && config.expect_reg.contains_key("fs_base")
    {
        dirty_mask |= SEGMENT_BASE_DIRTY_FS;
    }
    if guest.segment_base_dirty & SEGMENT_BASE_DIRTY_GS != 0
        && config.expect_reg.contains_key("gs_base")
    {
        dirty_mask |= SEGMENT_BASE_DIRTY_GS;
    }
    let handled = resolve_segment_bases(frontend, guest, dirty_mask, "pending")?;
    guest.segment_base_dirty &= !handled;
    Ok(())
}

fn resolve_segment_bases(
    frontend: &IsaTestsFrontend,
    guest: &mut GuestContext,
    dirty_mask: u8,
    phase: &str,
) -> Result<u8, String> {
    if dirty_mask == 0 {
        return Ok(0);
    }

    let handled = frontend.refresh_segment_bases(guest, dirty_mask);
    let unresolved = dirty_mask & !handled;
    if unresolved == 0 {
        return Ok(handled);
    }

    let mut missing = Vec::new();
    if unresolved & SEGMENT_BASE_DIRTY_FS != 0 {
        missing.push(format!("fs={:#x}", guest.fs));
    }
    if unresolved & SEGMENT_BASE_DIRTY_GS != 0 {
        missing.push(format!("gs={:#x}", guest.gs));
    }
    Err(format!(
        "{phase} segment-base mapping missing for {}",
        missing.join(", ")
    ))
}

fn ensure_default_stack(config: &mut CaseConfig, guest_mode: GuestMode) -> Result<(), String> {
    if config.init_reg.contains_key("rsp") {
        return Ok(());
    }

    let stack_base = match guest_mode {
        GuestMode::X86 => ISA_TEST_DEFAULT_STACK_X86_BASE,
        GuestMode::X86_64 => ISA_TEST_DEFAULT_STACK_X64_BASE,
    };
    let stack_size = ISA_TEST_DEFAULT_STACK_SIZE as u64;
    let stack_end = stack_base.saturating_add(stack_size);

    let covered = config.init_map.iter().any(|map| {
        let map_end = map.base.saturating_add(map.size as u64);
        stack_base >= map.base && stack_end <= map_end
    });

    if !covered {
        for map in &config.init_map {
            let map_end = map.base.saturating_add(map.size as u64);
            let overlap = stack_base < map_end && map.base < stack_end;
            if overlap {
                return Err(format!(
                    "default stack {stack_base:#x}..{stack_end:#x} overlaps explicit map {:#x}..{:#x}; specify rsp explicitly",
                    map.base, map_end,
                ));
            }
        }

        config.init_map.push(MemoryMapSpec {
            base: stack_base,
            permissions: "rw".to_owned(),
            size: ISA_TEST_DEFAULT_STACK_SIZE,
        });
    }

    config.init_reg.insert(
        "rsp".to_owned(),
        stack_base.saturating_add(ISA_TEST_DEFAULT_STACK_RSP_OFFSET),
    );
    Ok(())
}

fn apply_auto_map(config: &mut CaseConfig) -> Result<(), String> {
    const PAGE_SIZE: u64 = 4096;

    for (addr, bytes) in &config.init_mem {
        let end_addr = addr.saturating_add(bytes.len() as u64);
        let mut covered = false;

        for map in &config.init_map {
            let map_end = map.base.saturating_add(map.size as u64);
            if *addr >= map.base && end_addr <= map_end {
                covered = true;
                break;
            }
        }

        if !covered {
            let page_base = addr & !(PAGE_SIZE - 1);
            let page_end = (end_addr + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
            let size = (page_end - page_base) as usize;

            config.init_map.push(MemoryMapSpec {
                base: page_base,
                permissions: "rw".to_owned(),
                size,
            });
        }
    }

    Ok(())
}

fn apply_check_all(config: &mut CaseConfig) {
    if !config.check_all {
        return;
    }

    for (name, value) in &config.init_reg {
        config.expect_reg.entry(name.clone()).or_insert(*value);
    }
}

fn initial_guest_rip(config: &CaseConfig) -> u64 {
    match config.init_reg.get("rip") {
        Some(value) => *value,
        None => DEFAULT_GUEST_RIP,
    }
}

fn guest_mode_from_config(config: &CaseConfig) -> GuestMode {
    match config.guest_mode {
        GuestModeConfig::X86 => GuestMode::X86,
        GuestModeConfig::X86_64 => GuestMode::X86_64,
    }
}

fn guest_mode_bitness(mode: GuestMode) -> u32 {
    match mode {
        GuestMode::X86 => 32,
        GuestMode::X86_64 => 64,
    }
}

#[cfg(target_arch = "aarch64")]
fn run_engine_block(
    engine: &mut EngineThread<'_, Arc<Aarch64Backend>, IsaTestsFrontend, IsaTestsFrontend>,
    backend: &Aarch64Backend,
    guest_context: &mut GuestContext,
) -> Result<ExecutionResult, String> {
    let _sigbus_guard = BackpatchSignalGuard::install(backend, guest_context as *mut GuestContext)?;
    let report = engine
        .run_block(guest_context)
        .map_err(|err| format!("run_block failed: {err:?}"))?;
    report.exit_record.exit_tag().ok_or_else(|| {
        format!(
            "invalid exit tag in guest context: {}",
            report.exit_record.tag
        )
    })?;
    Ok(report)
}

#[cfg(target_arch = "aarch64")]
fn should_continue_case_execution(exit_tag: ExitTag) -> bool {
    matches!(
        exit_tag,
        ExitTag::Fallthrough
            | ExitTag::WindowEnd
            | ExitTag::InstructionBudget
            | ExitTag::Branch
            | ExitTag::CondBranch
            | ExitTag::Call
            | ExitTag::Ret
            | ExitTag::Indirect
            | ExitTag::StateChange
    )
}

fn apply_initial_registers(
    guest: &mut GuestContext,
    memory: &MemoryState,
    config: &CaseConfig,
    guest_mode: GuestMode,
) -> Result<(), String> {
    for (name, raw_value) in &config.init_reg {
        if let Some(gpr) = parse_gpr(name) {
            let value = if guest_mode == GuestMode::X86_64 {
                memory.host_value_for_mapped_case_addr(*raw_value)
            } else {
                *raw_value
            };
            guest.gpr[gpr.index()] = value;
            continue;
        }

        if let Some(segment) = parse_segment_selector(name) {
            let value = u16::try_from(*raw_value)
                .map_err(|_| format!("segment selector '{name}' value out of u16 range"))?;
            match segment {
                SegmentSelector::Es => guest.es = value,
                SegmentSelector::Cs => guest.cs = value,
                SegmentSelector::Ss => guest.ss = value,
                SegmentSelector::Ds => guest.ds = value,
                SegmentSelector::Fs => guest.fs = value,
                SegmentSelector::Gs => guest.gs = value,
            }
            continue;
        }

        match name.as_str() {
            "rip" => guest.rip = *raw_value,
            "rflags" => guest.set_rflags(*raw_value),
            "mxcsr" => guest.set_mxcsr(*raw_value as u32),
            "fp_status" => {
                guest.fp_status = *raw_value as u16;
                guest.x87_top = ((guest.fp_status >> 11) & 7) as u8;
            }
            "fp_control" => guest.fp_control = *raw_value as u16,
            "fs_base" => guest.fs_base = *raw_value,
            "gs_base" => guest.gs_base = *raw_value,
            _ => return Err(format!("unknown register key '{name}'")),
        }
    }
    Ok(())
}

fn verify_expected_registers(
    guest: &GuestContext,
    memory: &MemoryState,
    config: &CaseConfig,
    guest_mode: GuestMode,
) -> Result<(), String> {
    for (name, raw_expected) in &config.expect_reg {
        if let Some(gpr) = parse_gpr(name) {
            let expected = if guest_mode == GuestMode::X86_64 {
                memory.host_value_for_mapped_case_addr(*raw_expected)
            } else {
                *raw_expected
            };
            let actual = guest.gpr[gpr.index()];
            if actual != expected {
                return Err(format!(
                    "{name} mismatch: expected {expected:#x}, got {actual:#x}"
                ));
            }
            continue;
        }

        if let Some(segment) = parse_segment_selector(name) {
            let actual = match segment {
                SegmentSelector::Es => guest.es as u64,
                SegmentSelector::Cs => guest.cs as u64,
                SegmentSelector::Ss => guest.ss as u64,
                SegmentSelector::Ds => guest.ds as u64,
                SegmentSelector::Fs => guest.fs as u64,
                SegmentSelector::Gs => guest.gs as u64,
            };
            if actual != *raw_expected {
                return Err(format!(
                    "{name} mismatch: expected {:#x}, got {actual:#x}",
                    raw_expected
                ));
            }
            continue;
        }

        let actual = match name.as_str() {
            "rip" => guest.rip,
            "rflags" => guest.reconstruct_rflags(),
            "mxcsr" => guest.mxcsr as u64,
            "fp_status" => guest.fp_status as u64,
            "fp_control" => guest.fp_control as u64,
            "fs_base" => guest.fs_base,
            "gs_base" => guest.gs_base,
            _ => return Err(format!("unknown expected register key '{name}'")),
        };
        if actual != *raw_expected {
            return Err(format!(
                "{name} mismatch: expected {:#x}, got {actual:#x}",
                raw_expected
            ));
        }
    }
    Ok(())
}

fn apply_initial_memory(memory: &mut MemoryState, config: &CaseConfig) -> Result<(), String> {
    for (addr, bytes) in &config.init_mem {
        memory.write(*addr, bytes)?;
    }
    Ok(())
}

fn verify_expected_memory(memory: &MemoryState, config: &CaseConfig) -> Result<(), String> {
    for (addr, expected) in &config.expect_mem {
        let actual = memory.read(*addr, expected.len())?;
        if actual != *expected {
            return Err(format!(
                "memory mismatch at {addr:#x}: expected {}, got {}",
                format_bytes(expected),
                format_bytes(&actual)
            ));
        }
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
fn verify_expected_fault(
    fault: &SynchronousFault,
    exit_record: &ExitRecord,
    expect: &FaultExpectation,
    block_guest_start: u64,
) -> Result<(), String> {
    if let Some(expected_signal) = expect.signal {
        let actual_signal = crate::linux_exception::signal(*fault).unwrap_or(0);
        if actual_signal != expected_signal {
            return Err(format!(
                "fault signal mismatch: expected {}, got {}; actual trap={} error_code={:#x} rip={:#x} offset={:#x}",
                expected_signal,
                actual_signal,
                fault.trap_number,
                fault.error_code,
                exit_record.rip,
                exit_record.rip.wrapping_sub(block_guest_start)
            ));
        }
    }
    if let Some(expected_trap) = expect.trap {
        if fault.trap_number != expected_trap {
            return Err(format!(
                "fault trap mismatch: expected {}, got {}",
                expected_trap, fault.trap_number
            ));
        }
    }
    if let Some(expected_si_code) = expect.si_code {
        let actual_si_code = crate::linux_exception::si_code(*fault);
        if actual_si_code != expected_si_code {
            return Err(format!(
                "fault si_code mismatch: expected {}, got {}",
                expected_si_code, actual_si_code
            ));
        }
    }
    if let Some(expected_error_code) = expect.error_code {
        if fault.error_code != expected_error_code {
            return Err(format!(
                "fault error_code mismatch: expected {}, got {}",
                expected_error_code, fault.error_code
            ));
        }
    }
    if let Some(expected_addr) = expect.address {
        let actual_addr = exit_record.arg0;
        if actual_addr != expected_addr {
            return Err(format!(
                "fault address mismatch: expected {expected_addr:#x}, got {actual_addr:#x}"
            ));
        }
    }
    if let Some(expected_offset) = expect.rip {
        let expected_rip = block_guest_start.wrapping_add(expected_offset);
        let actual_rip = exit_record.rip;
        if actual_rip != expected_rip {
            return Err(format!(
                "fault rip mismatch: expected {expected_rip:#x} (base {block_guest_start:#x} + offset {expected_offset:#x}), got {actual_rip:#x}"
            ));
        }
    }
    Ok(())
}

fn parse_gpr(name: &str) -> Option<Gpr> {
    match name {
        "rax" => Some(Gpr::Rax),
        "rcx" => Some(Gpr::Rcx),
        "rdx" => Some(Gpr::Rdx),
        "rbx" => Some(Gpr::Rbx),
        "rsp" => Some(Gpr::Rsp),
        "rbp" => Some(Gpr::Rbp),
        "rsi" => Some(Gpr::Rsi),
        "rdi" => Some(Gpr::Rdi),
        "r8" => Some(Gpr::R8),
        "r9" => Some(Gpr::R9),
        "r10" => Some(Gpr::R10),
        "r11" => Some(Gpr::R11),
        "r12" => Some(Gpr::R12),
        "r13" => Some(Gpr::R13),
        "r14" => Some(Gpr::R14),
        "r15" => Some(Gpr::R15),
        _ => None,
    }
}

#[derive(Copy, Clone)]
enum SegmentSelector {
    Es,
    Cs,
    Ss,
    Ds,
    Fs,
    Gs,
}

fn parse_segment_selector(name: &str) -> Option<SegmentSelector> {
    match name {
        "es" => Some(SegmentSelector::Es),
        "cs" => Some(SegmentSelector::Cs),
        "ss" => Some(SegmentSelector::Ss),
        "ds" => Some(SegmentSelector::Ds),
        "fs" => Some(SegmentSelector::Fs),
        "gs" => Some(SegmentSelector::Gs),
        _ => None,
    }
}

#[derive(Debug)]
enum MemoryMappingKind {
    Mmap,
    #[cfg(target_os = "macos")]
    MachVm,
}

#[derive(Debug)]
struct MemoryRegion {
    guest_base: u64,
    logical_len: usize,
    usable_len: usize,
    permissions: String,
    requested_prot: libc::c_int,
    // Host-visible bytes backing this guest mapping, surrounded by guard pages
    // so pointer overruns reliably fault in handwritten asm cases.
    usable_base: *mut u8,
    mapping_base: *mut libc::c_void,
    mapping_len: usize,
    mapping_kind: MemoryMappingKind,
}

impl Drop for MemoryRegion {
    fn drop(&mut self) {
        if !self.mapping_base.is_null() && self.mapping_len != 0 {
            match self.mapping_kind {
                MemoryMappingKind::Mmap => unsafe {
                    // SAFETY: region was created by mmap in build_memory_state.
                    libc::munmap(self.mapping_base, self.mapping_len);
                },
                #[cfg(target_os = "macos")]
                MemoryMappingKind::MachVm => unsafe {
                    // SAFETY: region was created by mach_vm_allocate below.
                    let _ = mach_vm_deallocate(
                        mach_task_self_,
                        self.mapping_base as MachVmAddress,
                        self.mapping_len as MachVmSize,
                    );
                },
            }
        }
    }
}

impl MemoryRegion {
    #[inline]
    fn host_ptr(&self, offset: usize) -> *mut u8 {
        unsafe {
            // SAFETY: caller bounds-checks the offset against logical_len.
            self.usable_base.add(offset)
        }
    }
}

#[derive(Debug, Default)]
struct MemoryState {
    regions: Vec<MemoryRegion>,
}

impl MemoryState {
    fn apply_requested_permissions(&self) -> Result<(), String> {
        for region in &self.regions {
            if region.requested_prot == libc::PROT_READ | libc::PROT_WRITE {
                continue;
            }
            let rc = unsafe {
                // SAFETY: each region tracks the exact page-aligned usable range
                // that was mapped in build_memory_state.
                libc::mprotect(
                    region.usable_base.cast::<libc::c_void>(),
                    region.usable_len,
                    region.requested_prot,
                )
            };
            if rc != 0 {
                return Err(format!(
                    "mprotect failed for map at {:#x} with permissions '{}': {}",
                    region.guest_base,
                    region.permissions,
                    std::io::Error::last_os_error()
                ));
            }
        }
        Ok(())
    }

    fn write(&mut self, guest_addr: u64, data: &[u8]) -> Result<(), String> {
        let (region_idx, offset) = self
            .find_region(guest_addr, data.len())
            .ok_or_else(|| format!("address {guest_addr:#x} not mapped"))?;
        unsafe {
            // SAFETY: find_region guaranteed the destination range is within logical_len.
            core::ptr::copy_nonoverlapping(
                data.as_ptr(),
                self.regions[region_idx].host_ptr(offset),
                data.len(),
            );
        }
        Ok(())
    }

    fn read(&self, guest_addr: u64, len: usize) -> Result<Vec<u8>, String> {
        let (region_idx, offset) = self
            .find_region(guest_addr, len)
            .ok_or_else(|| format!("address {guest_addr:#x} not mapped"))?;
        let mut out = vec![0; len];
        unsafe {
            // SAFETY: find_region guaranteed the source range is within logical_len.
            core::ptr::copy_nonoverlapping(
                self.regions[region_idx].host_ptr(offset),
                out.as_mut_ptr(),
                len,
            );
        }
        Ok(out)
    }

    fn host_value_for_mapped_case_addr(&self, value: u64) -> u64 {
        match self.host_addr_for_case_addr(value) {
            Some(host) => host,
            None => value,
        }
    }

    fn host_addr_for_case_addr(&self, guest_addr: u64) -> Option<u64> {
        for region in &self.regions {
            let len = region.logical_len as u64;
            if guest_addr < region.guest_base || guest_addr >= region.guest_base.saturating_add(len)
            {
                continue;
            }
            let offset = (guest_addr - region.guest_base) as usize;
            let host_ptr = region.host_ptr(offset) as usize;
            return Some(host_ptr as u64);
        }
        None
    }

    fn find_region(&self, guest_addr: u64, len: usize) -> Option<(usize, usize)> {
        for (index, region) in self.regions.iter().enumerate() {
            let region_len = region.logical_len as u64;
            if guest_addr < region.guest_base {
                continue;
            }
            let offset_u64 = guest_addr - region.guest_base;
            if offset_u64 > region_len {
                continue;
            }
            let remaining = region_len - offset_u64;
            if remaining < len as u64 {
                continue;
            }
            return Some((index, offset_u64 as usize));
        }
        None
    }
}

fn build_memory_state(
    specs: &[MemoryMapSpec],
    guest_mode: GuestMode,
) -> Result<MemoryState, String> {
    fn host_page_size() -> Result<usize, String> {
        let size = unsafe {
            // SAFETY: sysconf is a pure query here.
            libc::sysconf(libc::_SC_PAGESIZE)
        };
        if size <= 0 {
            return Err("sysconf(_SC_PAGESIZE) failed".to_owned());
        }
        Ok(size as usize)
    }

    fn align_up(value: usize, alignment: usize) -> usize {
        let mask = alignment.saturating_sub(1);
        value.saturating_add(mask) & !mask
    }
    fn prot_from_permissions(raw: &str) -> Result<libc::c_int, String> {
        let permissions = raw.trim();
        if matches!(permissions, "-" | "---" | "none") {
            return Ok(libc::PROT_NONE);
        }

        let mut prot = 0;
        for ch in permissions.chars() {
            match ch {
                'r' => prot |= libc::PROT_READ,
                'w' => prot |= libc::PROT_WRITE,
                'x' => prot |= libc::PROT_EXEC,
                '-' => {}
                _ => return Err(format!("unsupported map permissions '{permissions}'")),
            }
        }
        Ok(prot)
    }

    #[cfg(target_os = "linux")]
    const EXACT_MAP_FLAG: libc::c_int = 0x100000; // MAP_FIXED_NOREPLACE

    #[cfg(not(target_os = "macos"))]
    fn range_is_unmapped(base: *mut libc::c_void, len: usize) -> bool {
        let page_size = unsafe {
            // SAFETY: sysconf is a pure query here.
            libc::sysconf(libc::_SC_PAGESIZE)
        };
        if page_size <= 0 {
            return false;
        }
        let page_size = page_size as usize;
        let page_count = len.div_ceil(page_size);
        let mut vec = vec![0u8; page_count];
        let rc = unsafe {
            // SAFETY: mincore only probes the VM map, and `vec` has one status
            // byte per page in the queried range.
            libc::mincore(base, len, vec.as_mut_ptr().cast())
        };
        if rc == 0 {
            return false;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOMEM)
    }

    let page_size = host_page_size()?;
    let mut state = MemoryState::default();
    for spec in specs {
        if spec.size == 0 {
            return Err(format!("map at {:#x} has zero size", spec.base));
        }

        let new_start = spec.base as u128;
        let new_end = new_start + spec.size as u128;
        for existing in &state.regions {
            let old_start = existing.guest_base as u128;
            let old_end = old_start + existing.logical_len as u128;
            let overlap = new_start < old_end && old_start < new_end;
            if overlap {
                return Err(format!(
                    "map overlap between {:#x}..{:#x} and {:#x}..{:#x}",
                    spec.base,
                    spec.base.saturating_add(spec.size as u64),
                    existing.guest_base,
                    existing
                        .guest_base
                        .saturating_add(existing.logical_len as u64)
                ));
            }
        }

        let usable_len = align_up(spec.size, page_size);
        let requested_prot = prot_from_permissions(&spec.permissions)?;

        if guest_mode == GuestMode::X86 && !x86_address_range_fits(spec.base, usable_len) {
            return Err(format!(
                "32-bit guest map {:#x}..{:#x} exceeds the 4G virtual-address space",
                spec.base,
                spec.base.saturating_add(usable_len as u64)
            ));
        }

        let exact_host_base = match guest_mode {
            GuestMode::X86 => Some(spec.base),
            GuestMode::X86_64 if uses_exact_guest_mapping(guest_mode, spec.base, usable_len) => {
                Some(spec.base)
            }
            GuestMode::X86_64 => None,
        };

        if let Some(exact_host_base) = exact_host_base {
            if spec.base as usize % page_size != 0 {
                return Err(format!(
                    "exact-map region at {:#x} must be page-aligned",
                    spec.base
                ));
            }

            #[cfg(target_os = "macos")]
            let (mapping_base, mapping_kind) = {
                let mut address = exact_host_base as MachVmAddress;
                let rc = unsafe {
                    // SAFETY: exact guest mappings intentionally preserve the
                    // selected host virtual address and reject collisions.
                    mach_vm_allocate(mach_task_self_, &mut address, usable_len as MachVmSize, 0)
                };
                if rc != 0 || address != exact_host_base {
                    return Err(format!(
                        "exact mach_vm_allocate failed for host map at {:#x}: kern_return={rc}",
                        exact_host_base
                    ));
                }
                (
                    address as usize as *mut libc::c_void,
                    MemoryMappingKind::MachVm,
                )
            };
            #[cfg(not(target_os = "macos"))]
            let (mapping_base, mapping_kind) = {
                let direct_base = exact_host_base as *mut libc::c_void;
                if !range_is_unmapped(direct_base, usable_len) {
                    return Err(format!(
                        "exact-map window {:#x}..{:#x} is already occupied",
                        exact_host_base,
                        exact_host_base.saturating_add(usable_len as u64)
                    ));
                }
                let mapping_base = unsafe {
                    // SAFETY: exact guest mappings preserve the architected
                    // virtual address, and Linux uses NOREPLACE to reject
                    // collisions instead of replacing existing mappings.
                    libc::mmap(
                        direct_base,
                        usable_len,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_PRIVATE | libc::MAP_ANON | EXACT_MAP_FLAG,
                        -1,
                        0,
                    )
                };
                if mapping_base == libc::MAP_FAILED {
                    return Err(format!(
                        "exact mmap failed for host map at {:#x}: {}",
                        exact_host_base,
                        std::io::Error::last_os_error()
                    ));
                }
                if mapping_base as u64 != exact_host_base {
                    unsafe {
                        // SAFETY: mapping_base came from mmap above.
                        libc::munmap(mapping_base, usable_len);
                    }
                    return Err(format!(
                        "exact mmap returned wrong base for host map at {:#x}: got {:#x}",
                        exact_host_base, mapping_base as usize
                    ));
                }
                (mapping_base, MemoryMappingKind::Mmap)
            };

            state.regions.push(MemoryRegion {
                guest_base: spec.base,
                logical_len: spec.size,
                usable_len,
                permissions: spec.permissions.clone(),
                requested_prot,
                usable_base: mapping_base as *mut u8,
                mapping_base,
                mapping_len: usable_len,
                mapping_kind,
            });
            continue;
        }

        let mapping_len = usable_len
            .checked_add(page_size.saturating_mul(2))
            .ok_or_else(|| format!("map at {:#x} size overflow", spec.base))?;
        // Guest registers hold the translated host pointer for this region,
        // so the backing must stay x86-canonical (< 2^47) or generated
        // address-canonicality checks trap spuriously. Linux mmap prefers
        // high 48-bit addresses; steer it with low hints first.
        const CANONICAL_LIMIT: u64 = 1 << 47;
        let mut mapping_base = libc::MAP_FAILED;
        for hint in [0x5000_0000_0000_usize, 0x3000_0000_0000, 0] {
            let candidate = unsafe {
                // SAFETY: creates anonymous private pages for the test mapping.
                libc::mmap(
                    hint as *mut libc::c_void,
                    mapping_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if candidate == libc::MAP_FAILED {
                continue;
            }
            if (candidate as u64).saturating_add(mapping_len as u64) <= CANONICAL_LIMIT {
                mapping_base = candidate;
                break;
            }
            unsafe {
                // SAFETY: candidate came from mmap above.
                libc::munmap(candidate, mapping_len);
            }
        }
        if mapping_base == libc::MAP_FAILED {
            return Err(format!(
                "mmap failed to find an x86-canonical backing for map at {:#x}",
                spec.base
            ));
        }

        let lower_guard = mapping_base;
        let usable_base = unsafe {
            // SAFETY: mapping_len reserves at least one guard page plus usable_len.
            (mapping_base as *mut u8).add(page_size)
        };
        let upper_guard = unsafe {
            // SAFETY: upper guard begins immediately after the usable range.
            usable_base.add(usable_len) as *mut libc::c_void
        };

        let guard_ok = unsafe {
            // SAFETY: guard pages are within the mmap reservation.
            libc::mprotect(lower_guard, page_size, libc::PROT_NONE) == 0
                && libc::mprotect(upper_guard, page_size, libc::PROT_NONE) == 0
        };
        if !guard_ok {
            unsafe {
                // SAFETY: mapping_base came from mmap above.
                libc::munmap(mapping_base, mapping_len);
            }
            return Err(format!(
                "mprotect guard pages failed for map at {:#x}: {}",
                spec.base,
                std::io::Error::last_os_error()
            ));
        }

        state.regions.push(MemoryRegion {
            guest_base: spec.base,
            logical_len: spec.size,
            usable_len,
            permissions: spec.permissions.clone(),
            requested_prot,
            usable_base,
            mapping_base,
            mapping_len,
            mapping_kind: MemoryMappingKind::Mmap,
        });
    }
    Ok(state)
}

fn assemble_to_bin(asm_body: &str, guest_mode: GuestMode) -> Result<Vec<u8>, String> {
    let asm_path = unique_temp_path("asm");
    let bin_path = unique_temp_path("bin");

    let full_asm = format!("bits {}\n{asm_body}", guest_mode_bitness(guest_mode));
    fs::write(&asm_path, full_asm).map_err(|err| format!("failed to write temp asm: {err}"))?;

    let output = Command::new("nasm")
        .arg("-f")
        .arg("bin")
        .arg(&asm_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .map_err(|err| format!("failed to invoke nasm: {err}"))?;

    let _ = fs::remove_file(&asm_path);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let _ = fs::remove_file(&bin_path);
        return Err(format!("nasm failed: {stderr}"));
    }

    let bytes = fs::read(&bin_path).map_err(|err| format!("failed to read nasm output: {err}"))?;
    let _ = fs::remove_file(&bin_path);
    Ok(bytes)
}

fn unique_temp_path(ext: &str) -> PathBuf {
    let mut path = std::env::temp_dir();
    let pid = std::process::id();
    let serial = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    path.push(format!("cross86_isa_{pid}_{serial}.{ext}"));
    path
}

fn format_bytes(bytes: &[u8]) -> String {
    let mut out = String::new();
    for (idx, byte) in bytes.iter().enumerate() {
        if idx != 0 {
            out.push(' ');
        }
        out.push_str(format!("{byte:02x}").as_str());
    }
    out
}

#[cfg(target_arch = "aarch64")]
fn parse_exit_tag(s: &str) -> Option<ExitTag> {
    match s {
        "trap" => Some(ExitTag::Trap),
        "branch" => Some(ExitTag::Branch),
        "cond_branch" => Some(ExitTag::CondBranch),
        "call" => Some(ExitTag::Call),
        "ret" => Some(ExitTag::Ret),
        "indirect" => Some(ExitTag::Indirect),
        "fallthrough" => Some(ExitTag::Fallthrough),
        "syscall" => Some(ExitTag::Syscall),
        "state_change" => Some(ExitTag::StateChange),
        _ => None,
    }
}

fn require_terminal_hlt(
    case_id: &str,
    machine: &[u8],
    rip: u64,
    bitness: u32,
) -> Result<(), String> {
    let decoder_options = if bitness == 64 {
        DecoderOptions::AMD
    } else {
        DecoderOptions::NONE
    };
    let mut decoder = Decoder::with_ip(bitness, machine, rip, decoder_options);
    let mut last_code: Option<Code> = None;

    while decoder.can_decode() {
        let mut inst = Instruction::default();
        decoder.decode_out(&mut inst);
        let error = decoder.last_error();
        if error == DecoderError::NoMoreBytes {
            return Err(format!("{case_id}: truncated instruction stream"));
        }
        if error != DecoderError::None {
            return Err(format!(
                "{case_id}: decode failed at {:#x}: {error:?}",
                inst.ip()
            ));
        }
        last_code = Some(inst.code());
    }

    match last_code {
        Some(Code::Hlt) => Ok(()),
        Some(code) => Err(format!(
            "{case_id}: asm must end with hlt, got terminal instruction {code:?}"
        )),
        None => Err(format!("{case_id}: assembled binary is empty")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn signal_mismatch_reports_the_actual_instruction_and_trap() {
        let fault = SynchronousFault::exception(runtime::fault::TrapVector::Gp);
        let exit = ExitRecord::with_tag_rip(ExitTag::Trap, 0x200005);
        let expected = FaultExpectation {
            signal: Some(4),
            trap: Some(6),
            si_code: None,
            error_code: Some(0),
            address: None,
            rip: Some(0),
        };
        let message = verify_expected_fault(&fault, &exit, &expected, 0x200000)
            .expect_err("a later GP must not satisfy the expected UD");
        assert!(message.contains("expected 4, got 11"));
        assert!(message.contains("trap=13 error_code=0x0 rip=0x200005 offset=0x5"));
    }

    #[test]
    fn x86_guest_ranges_must_fit_low_4g() {
        assert!(!x86_address_range_fits(0xffff_f000, 0x2000));
        assert!(x86_address_range_fits(0x1000_0000, 0x2000));
        assert!(!x86_address_range_fits(0x1_0000_0000, 0x1000));
    }

    #[test]
    fn x64_exact_guest_mapping_stays_in_reserved_direct_window() {
        assert!(uses_exact_guest_mapping(
            GuestMode::X86_64,
            0x1000_0000,
            0x1000
        ));
        assert!(!uses_exact_guest_mapping(
            GuestMode::X86_64,
            0x1_0000_0000,
            0x1000
        ));
        assert!(uses_exact_guest_mapping(
            GuestMode::X86_64,
            ISA_TEST_DIRECT_MAP_BASE + 0x2000,
            0x3000
        ));
    }
}
