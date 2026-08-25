use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use backend_aarch64::{
    Aarch64Backend, Aarch64CompileOutput, HostFeatures, RegisterConstraints, TranslationOptions,
    TsoMode,
};
use iced_x86::{Decoder, DecoderOptions, Instruction};
use runtime::code::BlockBudget;
use runtime::code::CodeHeapPlatform;
use runtime::compile::{CodeSource, CompileRequest, Compiler, TranslationContext};
use runtime::frontend::{Frontend, GuestMode};
use runtime::memory::FrontendMemoryError;
use runtime::memory::{ExecutableRange, MemoryPerms};

const DEFAULT_GUEST_RIP: u64 = 0x20_0000;
#[inline]
fn guest_decoder_options(guest_mode: GuestMode) -> u32 {
    match guest_mode {
        GuestMode::X86_64 => DecoderOptions::AMD,
        GuestMode::X86 => DecoderOptions::NONE,
    }
}

// Global decode window: maps guest_rip ranges to host memory.
static DECODE_WINDOWS: OnceLock<Mutex<Vec<DecodeWindow>>> = OnceLock::new();
static COMPILE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct DecodeWindow {
    guest_start: u64,
    data: Vec<u8>,
}

fn windows_lock() -> std::sync::MutexGuard<'static, Vec<DecodeWindow>> {
    DECODE_WINDOWS
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn register_decode_window(guest_rip: u64, data: &[u8]) {
    let mut wins = windows_lock();
    wins.retain(|w| w.guest_start != guest_rip);
    wins.push(DecodeWindow {
        guest_start: guest_rip,
        data: data.to_vec(),
    });
}

struct InspectFrontend;

impl CodeSource for InspectFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let wins = windows_lock();
        for w in wins.iter() {
            let end = w.guest_start + w.data.len() as u64;
            if guest_rip >= w.guest_start && guest_rip < end {
                return Ok(ExecutableRange {
                    start: w.guest_start,
                    end,
                });
            }
        }
        Err(FrontendMemoryError::Unmapped)
    }

    fn read_code(&self, guest_rip: u64, buf: &mut [u8]) -> Result<(), FrontendMemoryError> {
        let wins = windows_lock();
        for w in wins.iter() {
            let end = w.guest_start + w.data.len() as u64;
            if guest_rip >= w.guest_start && guest_rip < end {
                let off = (guest_rip - w.guest_start) as usize;
                let avail = w.data.len() - off;
                let n = buf.len().min(avail);
                buf[..n].copy_from_slice(&w.data[off..off + n]);
                return Ok(());
            }
        }
        Err(FrontendMemoryError::Unmapped)
    }
}

impl Frontend for InspectFrontend {
    fn read_memory(&self, guest_addr: u64, buf: &mut [u8]) -> Result<(), FrontendMemoryError> {
        self.read_code(guest_addr, buf)
    }

    fn query_memory_perms(&self, guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        let wins = windows_lock();
        for w in wins.iter() {
            let end = w.guest_start + w.data.len() as u64;
            if guest_addr >= w.guest_start && guest_addr < end {
                return Ok(MemoryPerms::READ | MemoryPerms::EXEC);
            }
        }
        Err(FrontendMemoryError::Unmapped)
    }
}

/// Per-case compilation configuration, parsed from the `.asm` file header.
#[derive(Clone, Debug)]
pub struct InspectConfig {
    pub tso_mode: TsoMode,
    pub host_features: HostFeatures,
    pub guest_mode: GuestMode,
    pub precise_faults: bool,
    pub register_constraints: RegisterConstraints,
    pub instruction_limit: u16,
    pub block_limit: u16,
    pub show_host_offsets: bool,
    pub show_ir: bool,
    pub show_unit: bool,
}

impl Default for InspectConfig {
    fn default() -> Self {
        Self {
            tso_mode: TsoMode::AcqRel,
            host_features: HostFeatures::empty(),
            guest_mode: GuestMode::X86_64,
            precise_faults: false,
            register_constraints: RegisterConstraints::NONE,
            instruction_limit: BlockBudget::DEFAULT.instruction_limit,
            block_limit: BlockBudget::DEFAULT.block_limit,
            show_host_offsets: false,
            show_ir: false,
            show_unit: false,
        }
    }
}

impl InspectConfig {
    pub fn translation_options(&self) -> TranslationOptions {
        let mut options = TranslationOptions {
            tso_mode: self.tso_mode,
            ..TranslationOptions::default()
        };
        options.semantics.precise_faults = self.precise_faults;
        options
    }

    pub fn tso_name(&self) -> &'static str {
        match self.tso_mode {
            TsoMode::Barriered => "barriered",
            TsoMode::AcqRel => "acqrel",
            TsoMode::Relaxed => "relaxed",
        }
    }

    pub const fn guest_bits(&self) -> u32 {
        match self.guest_mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        }
    }

    pub fn features_display(&self) -> String {
        let mut names = Vec::new();
        self.host_features.each_flag(|name, set| {
            if set {
                names.push(name);
            }
        });
        if names.is_empty() {
            "(none)".to_owned()
        } else {
            names.join(" ")
        }
    }
}

/// Per-x86-instruction record with its ARM64 code words.
#[derive(Clone, Debug)]
pub struct InstructionRecord {
    pub x86_inst: Instruction,
    pub host_offset: u32,
    pub host_words: Vec<u32>,
}

/// Textual IR snapshots for one assembly snippet.
#[derive(Clone, Debug)]
pub struct IrRecord {
    pub lifted: String,
    pub optimized: String,
}

/// All compiler artifacts associated with one assembly snippet.
#[derive(Clone, Debug)]
pub struct SnippetRecord {
    pub ir: Option<IrRecord>,
    pub instructions: Vec<InstructionRecord>,
    /// Whole emitted unit: prologue, per-instruction bodies, exit glue.
    pub unit: Option<UnitRecord>,
}

/// The complete emitted unit, used to account for code outside instruction bodies.
#[derive(Clone, Debug)]
pub struct UnitRecord {
    pub words: Vec<u32>,
    pub body_start: u32,
    pub epilogue_offset: u32,
}

/// Result of compiling all snippets in a case file.
#[derive(Clone, Debug)]
pub struct CompileResult {
    pub config: InspectConfig,
    pub snippets: Vec<SnippetRecord>,
}

/// Compile multiple x86 assembly snippets under a single configuration.
pub fn compile_case(snippets: &[String], config: &InspectConfig) -> Result<CompileResult, String> {
    let mut compiled = Vec::with_capacity(snippets.len());
    for snippet in snippets {
        compiled.push(compile_snippet(snippet, config)?);
    }
    Ok(CompileResult {
        config: config.clone(),
        snippets: compiled,
    })
}

fn compile_snippet(asm_body: &str, config: &InspectConfig) -> Result<SnippetRecord, String> {
    let _compile_guard = COMPILE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());

    let machine = assemble_to_bin(asm_body, config.guest_mode)?;
    if machine.is_empty() {
        return Err("assembled binary is empty".to_owned());
    }

    let guest_rip = DEFAULT_GUEST_RIP;
    register_decode_window(guest_rip, &machine);

    let backend = Aarch64Backend::new(
        config.host_features,
        config.translation_options(),
        dummy_code_heap_platform(),
    )
    .with_register_constraints(config.register_constraints);
    let request = CompileRequest {
        guest_mode: config.guest_mode,
        instruction_limit: config.instruction_limit,
        block_limit: config.block_limit,
        record_source_map: true,
        ..CompileRequest::new(guest_rip)
    };
    let ir = if config.show_ir {
        let lifted = backend
            .compiler()
            .lift(request, &InspectFrontend)
            .map_err(|err| format!("lift failed: {err:?}"))?;
        let mut optimized = lifted.clone();
        aarch64_ir::optimize(
            &mut optimized,
            config.translation_options().semantics.precise_faults,
            config
                .translation_options()
                .semantics
                .defer_path_flag_stores,
        );
        Some(IrRecord {
            lifted: lifted.display_with_ids().to_string(),
            optimized: optimized.display_with_ids().to_string(),
        })
    } else {
        None
    };
    let output: Aarch64CompileOutput = Compiler::compile_in(
        &backend,
        request,
        &InspectFrontend,
        TranslationContext::BASELINE,
    )
    .map_err(|err| {
        let mut message = format!("compile failed: {err:?}");
        if let Some(ir) = &ir {
            message.push_str("\n\nlifted IR:\n");
            message.push_str(&ir.lifted);
            message.push_str("\noptimized IR:\n");
            message.push_str(&ir.optimized);
        }
        message
    })?;

    let unit = config.show_unit.then(|| UnitRecord {
        words: output.code_words().to_vec(),
        body_start: output
            .source_map()
            .first()
            .map_or(0, |entry| entry.word_offset() * 4),
        epilogue_offset: output.epilogue_offset(),
    });

    Ok(SnippetRecord {
        ir,
        instructions: slice_by_pc_map(&machine, guest_rip, config.guest_mode, &output)?,
        unit,
    })
}

/// Slice compiled output by SSA source-map boundaries into per-instruction records.
fn slice_by_pc_map(
    x86_bytes: &[u8],
    guest_rip: u64,
    guest_mode: GuestMode,
    output: &Aarch64CompileOutput,
) -> Result<Vec<InstructionRecord>, String> {
    let pc = output.source_map();
    let words = output.code_words();
    if pc.is_empty() {
        return Err("no source map in compile output".to_owned());
    }

    let mut decoder = Decoder::with_ip(
        match guest_mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        },
        x86_bytes,
        guest_rip,
        guest_decoder_options(guest_mode),
    );
    let mut records = Vec::with_capacity(pc.len());

    for (i, entry) in pc.iter().enumerate() {
        // Hide the private terminator from the rendered snapshot.
        if entry.guest_ip() >= guest_rip + x86_bytes.len() as u64 {
            continue;
        }

        let mut inst = Instruction::default();
        decoder.set_ip(entry.guest_ip());
        let byte_off = entry.guest_ip().wrapping_sub(guest_rip) as usize;
        decoder
            .set_position(byte_off)
            .map_err(|e| format!("decoder set_position: {e}"))?;
        decoder.decode_out(&mut inst);

        let start_word = entry.word_offset() as usize;
        let end_word = if let Some(next) = pc.get(i + 1) {
            next.word_offset() as usize
        } else {
            let epilogue_word = output.epilogue_offset() as usize / 4;
            if epilogue_word > start_word {
                epilogue_word
            } else {
                words.len()
            }
        };
        let host_words = words[start_word..end_word].to_vec();
        records.push(InstructionRecord {
            x86_inst: inst,
            host_offset: entry.word_offset() * 4,
            host_words,
        });
    }

    Ok(records)
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn assemble_to_bin(asm_body: &str, guest_mode: GuestMode) -> Result<Vec<u8>, String> {
    let asm_path = unique_temp_path("asm");
    let bin_path = unique_temp_path("bin");

    let full_asm = format!(
        "bits {}\norg {DEFAULT_GUEST_RIP:#x}\n{asm_body}",
        match guest_mode {
            GuestMode::X86_64 => 64,
            GuestMode::X86 => 32,
        }
    );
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
    path.push(format!("cross86_inspect_{pid}_{serial}.{ext}"));
    path
}

/// Dummy platform — inspect only compiles, never executes or links.
fn dummy_code_heap_platform() -> CodeHeapPlatform {
    CodeHeapPlatform {
        page_size: || 4096,
        map_exec_region: |_| None,
        commit_exec_range: |_, _| true,
        unmap_exec_region: |_, _| false,
        protect_guard_page: |_, _| {},
        begin_write_window: || {},
        end_write_window: || {},
        sync_instruction_visibility: |_, _| {},
    }
}
