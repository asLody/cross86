//! Offline block dumper for inspecting real x86/x86_64 ELF and PE binaries.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use backend_aarch64::{
    Aarch64Backend, Aarch64CompileOutput, CompileObserver, CompileRecord, CompileTiming,
    HostFeatures, RegisterConstraints, TsoMode,
};
use capstone::prelude::*;
use clap::Parser;
use iced_x86::{Decoder, DecoderOptions, FlowControl, Formatter as _, Instruction, NasmFormatter};
use object::{Architecture, Object, ObjectSection, ObjectSymbol, SectionKind, SymbolKind};
use runtime::code::CodeHeapPlatform;
use runtime::compile::{CodeSource, CompileOutput, CompileRequest, Compiler, TranslationContext};
use runtime::frontend::{Frontend, GuestMode};
use runtime::memory::FrontendMemoryError;
use runtime::memory::{ExecutableRange, MemoryPerms};

#[derive(Parser, Debug)]
#[command(
    name = "inspect-elf-blocks",
    about = "Compile candidate block entries from a real ELF or PE and dump generated AArch64"
)]
struct Cli {
    /// Input ELF or PE binary.
    input: PathBuf,

    /// Raw mapped image to overlay on the object's allocated sections.
    #[arg(long, value_name = "PATH")]
    mapped_image: Option<PathBuf>,

    /// Output dump path.
    #[arg(long, value_name = "PATH")]
    out: PathBuf,

    /// Override TSO mode: barriered, acqrel, relaxed.
    #[arg(long, value_name = "MODE")]
    tso: Option<String>,

    /// Override host features. Accepts comma or whitespace separated names.
    #[arg(long, value_name = "LIST")]
    features: Option<String>,

    /// Preserve architecturally precise state at faulting instructions.
    #[arg(long)]
    precise_faults: bool,

    /// Poll for cooperative interrupts at entries and control-flow backedges.
    #[arg(long)]
    interrupt_polling: bool,

    /// Optional maximum number of candidate blocks to dump.
    #[arg(long, value_name = "N")]
    limit: Option<usize>,

    /// Optional guest RIP(s) to compile directly instead of scanning all candidates.
    #[arg(long, value_name = "ADDR")]
    rip: Vec<String>,

    /// Override the guest instruction limit for each compiled superblock.
    #[arg(long, value_name = "N")]
    instruction_limit: Option<u16>,

    /// Restrict lowering scratch banks to the ARM64EC register budget.
    #[arg(long)]
    arm64ec_scratch_budget: bool,

    /// Also dump the complete generated host code with byte offsets.
    #[arg(long)]
    show_full_host: bool,

    /// Print lifted and optimized AArch64 IR for every candidate block.
    #[arg(long, conflicts_with = "compile_only")]
    show_ir: bool,

    /// Compile candidates without disassembling or rendering each block.
    #[arg(long)]
    compile_only: bool,

    /// Measure compile throughput and emitted code size instead of dumping.
    ///
    /// Repeats the whole candidate set `N` times and reports the best pass, so
    /// a run is comparable across builds without a warm-up convention.
    #[arg(long, value_name = "N", conflicts_with_all = ["show_ir", "show_full_host"])]
    bench: Option<u32>,
}

/// Aggregate compile cost and emitted size over one pass of the candidate set.
#[derive(Default, Clone, Copy)]
struct BenchPass {
    nanos: u128,
    units: u64,
    entrypoints: u64,
    covered_ranges: u64,
    exits: u64,
    guest_insts: u64,
    host_bytes: u64,
    prologue_bytes: u64,
    body_bytes: u64,
    tail_bytes: u64,
    failed: u64,
    timing: CompileTiming,
}

#[derive(Debug, Default)]
struct BenchObserver {
    timing: Mutex<CompileTiming>,
}

impl BenchObserver {
    fn reset(&self) {
        *self.timing.lock().unwrap_or_else(|err| err.into_inner()) = CompileTiming::default();
    }

    fn timing(&self) -> CompileTiming {
        *self.timing.lock().unwrap_or_else(|err| err.into_inner())
    }
}

impl CompileObserver for BenchObserver {
    fn wants_timing(&self) -> bool {
        true
    }

    fn compiled(&self, record: CompileRecord<'_>) {
        let Some(next) = record.timing else {
            return;
        };
        let mut total = self.timing.lock().unwrap_or_else(|err| err.into_inner());
        total.decode += next.decode;
        total.lift += next.lift;
        total.optimize += next.optimize;
        total.codegen += next.codegen;
        total.schedule += next.schedule;
        total.allocation += next.allocation;
        total.emission += next.emission;
        total.retained_ir += next.retained_ir;
        total.abi += next.abi;
    }
}

fn run_bench(
    backend: &Aarch64Backend,
    observer: &BenchObserver,
    frontend: &BinaryFrontend,
    starts: &[u64],
    guest_mode: GuestMode,
    cli: &Cli,
    passes: u32,
) -> Result<(), String> {
    let mut best: Option<BenchPass> = None;
    for _ in 0..passes.max(1) {
        observer.reset();
        let mut pass = BenchPass::default();
        let start = std::time::Instant::now();
        for &rip in starts {
            let mut request = CompileRequest::new(rip).with_guest_mode(guest_mode);
            request.record_source_map = false;
            if let Some(instruction_limit) = cli.instruction_limit {
                request.instruction_limit = instruction_limit.max(1);
            }
            match backend.compile_in(request, frontend, TranslationContext::BASELINE) {
                Ok(output) => {
                    pass.units += 1;
                    pass.entrypoints += output.entrypoints().len() as u64;
                    pass.covered_ranges += output.covered_ranges().len() as u64;
                    pass.exits += u64::from(output.exit_count());
                    pass.guest_insts += u64::from(output.instruction_count());
                    let total = output.code_words().len() as u64 * 4;
                    let prologue = u64::from(output.body_word_offset()) * 4;
                    let epilogue = u64::from(output.epilogue_offset()).min(total);
                    pass.host_bytes += total;
                    pass.prologue_bytes += prologue;
                    pass.body_bytes += epilogue.saturating_sub(prologue);
                    pass.tail_bytes += total - epilogue;
                }
                Err(_) => pass.failed += 1,
            }
        }
        pass.nanos = start.elapsed().as_nanos();
        pass.timing = observer.timing();
        if best.is_none_or(|current| pass.nanos < current.nanos) {
            best = Some(pass);
        }
    }

    let Some(pass) = best else {
        return Err("no bench pass completed".to_owned());
    };
    let millis = pass.nanos as f64 / 1.0e6;
    let insts = pass.guest_insts.max(1) as f64;
    println!("units          {}", pass.units);
    println!("failed         {}", pass.failed);
    println!("entrypoints    {}", pass.entrypoints);
    println!("covered_ranges {}", pass.covered_ranges);
    println!("exits          {}", pass.exits);
    println!("guest_insts    {}", pass.guest_insts);
    println!("host_bytes     {}", pass.host_bytes);
    println!(
        "  prologue     {} ({:.1}%)",
        pass.prologue_bytes,
        100.0 * pass.prologue_bytes as f64 / pass.host_bytes.max(1) as f64
    );
    println!(
        "  body         {} ({:.1}%)",
        pass.body_bytes,
        100.0 * pass.body_bytes as f64 / pass.host_bytes.max(1) as f64
    );
    println!(
        "  exit glue    {} ({:.1}%)",
        pass.tail_bytes,
        100.0 * pass.tail_bytes as f64 / pass.host_bytes.max(1) as f64
    );
    println!("compile_ms     {millis:.2}");
    let timing = pass.timing;
    println!(
        "stage_ticks    decode={} lift={} optimize={} codegen={} abi={}",
        timing.decode, timing.lift, timing.optimize, timing.codegen, timing.abi
    );
    println!(
        "codegen_ticks  schedule={} allocation={} emission={} retained_ir={}",
        timing.schedule, timing.allocation, timing.emission, timing.retained_ir
    );
    println!("ns_per_inst    {:.1}", pass.nanos as f64 / insts);
    println!("bytes_per_inst {:.2}", pass.host_bytes as f64 / insts);
    println!("insts_per_unit {:.2}", insts / pass.units.max(1) as f64);
    println!(
        "entries_per_unit {:.2}",
        pass.entrypoints as f64 / pass.units.max(1) as f64
    );
    println!(
        "exits_per_unit   {:.2}",
        pass.exits as f64 / pass.units.max(1) as f64
    );
    Ok(())
}

#[derive(Clone, Debug)]
struct CodeSection {
    address: u64,
    bytes: Vec<u8>,
    perms: MemoryPerms,
}

#[derive(Debug)]
struct BinaryFrontend {
    exec_sections: Vec<CodeSection>,
    memory_sections: Vec<CodeSection>,
}

impl CodeSource for BinaryFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        for (index, section) in self.exec_sections.iter().enumerate() {
            let end = section.address.saturating_add(section.bytes.len() as u64);
            if guest_rip < section.address || guest_rip >= end {
                continue;
            }

            let mut range_start = section.address;
            let mut prev_start = section.address;
            for prev in self.exec_sections[..index].iter().rev() {
                let prev_end = prev.address.saturating_add(prev.bytes.len() as u64);
                if prev_end != prev_start {
                    break;
                }
                range_start = prev.address;
                prev_start = prev.address;
            }

            let mut range_end = end;
            for next in &self.exec_sections[index + 1..] {
                if next.address != range_end {
                    break;
                }
                range_end = next.address.saturating_add(next.bytes.len() as u64);
            }

            return Ok(ExecutableRange {
                start: range_start,
                end: range_end,
            });
        }
        Err(FrontendMemoryError::Unmapped)
    }

    fn read_code(&self, guest_rip: u64, buf: &mut [u8]) -> Result<(), FrontendMemoryError> {
        let mut cursor = guest_rip;
        let mut written = 0usize;
        while written < buf.len() {
            let mut matched = false;
            for section in &self.exec_sections {
                let end = section.address.saturating_add(section.bytes.len() as u64);
                if cursor < section.address || cursor >= end {
                    continue;
                }
                let offset = usize::try_from(cursor - section.address)
                    .map_err(|_| FrontendMemoryError::Unmapped)?;
                let available = section.bytes.len().saturating_sub(offset);
                let count = (buf.len() - written).min(available);
                buf[written..written + count]
                    .copy_from_slice(&section.bytes[offset..offset + count]);
                written += count;
                cursor = cursor.saturating_add(count as u64);
                matched = true;
                break;
            }
            if !matched {
                if written == 0 {
                    return Err(FrontendMemoryError::Unmapped);
                }
                // Offline decoding still needs a full iced-x86 window near the end of a
                // section. Zero-fill the unread tail so we can inspect the last real
                // instruction sequence without pretending the initial RIP was mapped.
                buf[written..].fill(0);
                return Ok(());
            }
        }
        Ok(())
    }
}

impl Frontend for BinaryFrontend {
    fn read_memory(&self, guest_addr: u64, buf: &mut [u8]) -> Result<(), FrontendMemoryError> {
        let mut cursor = guest_addr;
        let mut written = 0usize;
        while written < buf.len() {
            let mut matched = false;
            for section in &self.memory_sections {
                let end = section.address.saturating_add(section.bytes.len() as u64);
                if cursor < section.address || cursor >= end {
                    continue;
                }
                let offset = usize::try_from(cursor - section.address)
                    .map_err(|_| FrontendMemoryError::Unmapped)?;
                let available = section.bytes.len().saturating_sub(offset);
                let count = (buf.len() - written).min(available);
                buf[written..written + count]
                    .copy_from_slice(&section.bytes[offset..offset + count]);
                written += count;
                cursor = cursor.saturating_add(count as u64);
                matched = true;
                break;
            }
            if !matched {
                return Err(FrontendMemoryError::Unmapped);
            }
        }
        Ok(())
    }

    fn query_memory_perms(&self, guest_addr: u64) -> Result<MemoryPerms, FrontendMemoryError> {
        for section in &self.memory_sections {
            let end = section.address.saturating_add(section.bytes.len() as u64);
            if guest_addr >= section.address && guest_addr < end {
                return Ok(section.perms);
            }
        }
        Err(FrontendMemoryError::Unmapped)
    }
}

fn main() {
    match run(Cli::parse()) {
        Ok(()) => {}
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
}

fn run(cli: Cli) -> Result<(), String> {
    let data =
        fs::read(&cli.input).map_err(|err| format!("read {}: {err}", cli.input.display()))?;
    let file = object::File::parse(data.as_slice())
        .map_err(|err| format!("parse {}: {err}", cli.input.display()))?;

    let guest_mode = match file.architecture() {
        Architecture::X86_64 => GuestMode::X86_64,
        Architecture::I386 => GuestMode::X86,
        other => return Err(format!("unsupported binary architecture: {other:?}")),
    };

    let mut exec_sections = collect_text_sections(&file)?;
    if exec_sections.is_empty() {
        return Err("no executable .text sections found".to_owned());
    }
    let mut memory_sections = collect_alloc_sections(&file)?;
    if let Some(path) = &cli.mapped_image {
        let mapped = fs::read(path).map_err(|err| format!("read {}: {err}", path.display()))?;
        overlay_mapped_sections(&mut exec_sections, &mapped, file.relative_address_base())?;
        overlay_mapped_sections(&mut memory_sections, &mapped, file.relative_address_base())?;
    }
    let frontend = BinaryFrontend {
        exec_sections,
        memory_sections,
    };
    let symbols = collect_text_symbols(&file);
    let mut starts = if cli.rip.is_empty() {
        let mut starts = collect_candidate_starts(&frontend, guest_mode, file.entry(), &symbols);
        if let Some(limit) = cli.limit {
            starts.truncate(limit);
        }
        starts
    } else {
        let mut selected = Vec::new();
        for rip in &cli.rip {
            let value = parse_guest_rip(rip)?;
            if !contains_exec_addr(&frontend, value) {
                return Err(format!(
                    "guest RIP {value:#x} is not inside an executable section"
                ));
            }
            selected.push(value);
        }
        selected
    };
    starts.sort_unstable();
    starts.dedup();

    let tso_mode = match cli.tso.as_deref() {
        Some(name) => {
            TsoMode::from_name(name).ok_or_else(|| format!("unknown tso mode: {name}"))?
        }
        None => TsoMode::AcqRel,
    };
    let host_features = match cli.features.as_deref() {
        Some(spec) => parse_features_spec(spec)?,
        None => HostFeatures::empty(),
    };

    let mut translation_options = backend_aarch64::TranslationOptions {
        tso_mode,
        ..backend_aarch64::TranslationOptions::default()
    };
    translation_options.semantics.precise_faults = cli.precise_faults;
    translation_options.interrupt_polling = cli.interrupt_polling;
    let mut backend = Aarch64Backend::new(
        host_features,
        translation_options,
        dummy_code_heap_platform(),
    );
    if cli.arm64ec_scratch_budget {
        backend = backend.with_register_constraints(RegisterConstraints::ARM64EC_SCRATCH_BUDGET);
    }
    let bench_observer = cli.bench.map(|_| Arc::new(BenchObserver::default()));
    if let Some(observer) = &bench_observer {
        backend = backend.with_compile_observer(observer.clone());
    }
    if let Some(passes) = cli.bench {
        return run_bench(
            &backend,
            bench_observer
                .as_deref()
                .unwrap_or_else(|| unreachable!("bench observer is installed with --bench")),
            &frontend,
            &starts,
            guest_mode,
            &cli,
            passes,
        );
    }

    let cs = Capstone::new()
        .arm64()
        .mode(arch::arm64::ArchMode::Arm)
        .build()
        .map_err(|err| format!("capstone init failed: {err}"))?;

    let mut formatter = NasmFormatter::new();
    let mut out = String::new();
    let _ = writeln!(out, "# input: {}", cli.input.display());
    if let Some(path) = &cli.mapped_image {
        let _ = writeln!(out, "# mapped_image: {}", path.display());
    }
    let _ = writeln!(out, "# guest_mode: {:?}", guest_mode);
    let _ = writeln!(out, "# tso: {:?}", tso_mode);
    let _ = writeln!(out, "# features: {}", format_features(host_features));
    let _ = writeln!(out, "# precise_faults: {}", cli.precise_faults);
    let _ = writeln!(out, "# interrupt_polling: {}", cli.interrupt_polling);
    let _ = writeln!(out, "# candidate_blocks: {}", starts.len());

    let mut compiled = 0_usize;
    let mut skipped = 0_usize;
    for rip in starts {
        let mut request = CompileRequest::new(rip).with_guest_mode(guest_mode);
        request.record_source_map = !cli.compile_only;
        if let Some(instruction_limit) = cli.instruction_limit {
            request.instruction_limit = instruction_limit.max(1);
        }
        let ir = cli
            .show_ir
            .then(|| inspect_ir(&backend, request, &frontend));
        match backend.compile_in(request, &frontend, TranslationContext::BASELINE) {
            Ok(output) => {
                if !cli.compile_only {
                    render_block(
                        &mut out,
                        &mut RenderContext {
                            cs: &cs,
                            formatter: &mut formatter,
                            frontend: &frontend,
                            symbols: &symbols,
                            guest_mode,
                        },
                        rip,
                        &output,
                        cli.show_full_host,
                        ir.as_ref(),
                    )?;
                }
                compiled += 1;
            }
            Err(err) => {
                let _ = writeln!(out);
                let _ = writeln!(out, "========");
                let _ = writeln!(out, "@ rip={rip:#x}");
                if let Some(ir) = &ir {
                    render_ir(&mut out, ir);
                }
                let _ = writeln!(out, "compile_error: {err}");
                skipped += 1;
            }
        }
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "# compiled: {compiled}");
    let _ = writeln!(out, "# skipped: {skipped}");

    if let Some(parent) = cli.out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|err| format!("create {}: {err}", parent.display()))?;
        }
    }
    fs::write(&cli.out, out).map_err(|err| format!("write {}: {err}", cli.out.display()))?;
    Ok(())
}

fn parse_guest_rip(text: &str) -> Result<u64, String> {
    let trimmed = text.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).map_err(|_| format!("invalid hex RIP: {text}"))
    } else {
        trimmed
            .parse::<u64>()
            .map_err(|_| format!("invalid RIP: {text}"))
    }
}

fn collect_text_sections(file: &object::File<'_>) -> Result<Vec<CodeSection>, String> {
    let mut sections = Vec::new();
    for section in file.sections() {
        if section.kind() != SectionKind::Text {
            continue;
        }
        let bytes = section
            .data()
            .map_err(|err| format!("read section {}: {err}", section.index().0))?
            .to_vec();
        if bytes.is_empty() {
            continue;
        }
        sections.push(CodeSection {
            address: section.address(),
            bytes,
            perms: MemoryPerms::READ | MemoryPerms::EXEC,
        });
    }
    Ok(sections)
}

fn collect_alloc_sections(file: &object::File<'_>) -> Result<Vec<CodeSection>, String> {
    let mut sections = Vec::new();
    for section in file.sections() {
        if section.address() == 0 {
            continue;
        }
        let bytes = section
            .data()
            .map_err(|err| format!("read section {}: {err}", section.index().0))?
            .to_vec();
        if bytes.is_empty() {
            continue;
        }
        let perms = match section.kind() {
            SectionKind::Text => MemoryPerms::READ | MemoryPerms::EXEC,
            SectionKind::ReadOnlyData | SectionKind::ReadOnlyString => MemoryPerms::READ,
            SectionKind::Data
            | SectionKind::UninitializedData
            | SectionKind::Common
            | SectionKind::Tls
            | SectionKind::UninitializedTls
            | SectionKind::TlsVariables => MemoryPerms::READ | MemoryPerms::WRITE,
            _ => MemoryPerms::READ,
        };
        sections.push(CodeSection {
            address: section.address(),
            bytes,
            perms,
        });
    }
    Ok(sections)
}

fn overlay_mapped_sections(
    sections: &mut [CodeSection],
    mapped: &[u8],
    image_base: u64,
) -> Result<(), String> {
    for section in sections {
        let offset = section
            .address
            .checked_sub(image_base)
            .ok_or_else(|| "mapped section precedes image base".to_owned())?;
        let start = usize::try_from(offset)
            .map_err(|_| "mapped section offset does not fit usize".to_owned())?;
        let end = start
            .checked_add(section.bytes.len())
            .ok_or_else(|| "mapped section range overflow".to_owned())?;
        let source = mapped.get(start..end).ok_or_else(|| {
            format!(
                "mapped image does not cover section at {:#x}",
                section.address
            )
        })?;
        section.bytes.copy_from_slice(source);
    }
    Ok(())
}

fn collect_text_symbols(file: &object::File<'_>) -> BTreeMap<u64, String> {
    let mut symbols = BTreeMap::new();
    for symbol in file.symbols() {
        if !matches!(symbol.kind(), SymbolKind::Text | SymbolKind::Label) {
            continue;
        }
        if symbol.address() == 0 {
            continue;
        }
        let Ok(name) = symbol.name() else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        symbols
            .entry(symbol.address())
            .or_insert_with(|| name.to_owned());
    }
    symbols
}

fn collect_candidate_starts(
    frontend: &BinaryFrontend,
    guest_mode: GuestMode,
    entry: u64,
    symbols: &BTreeMap<u64, String>,
) -> Vec<u64> {
    let mut starts = BTreeSet::new();
    if contains_exec_addr(frontend, entry) {
        starts.insert(entry);
    }
    starts.extend(
        symbols
            .keys()
            .copied()
            .filter(|rip| contains_exec_addr(frontend, *rip)),
    );

    let bitness = guest_bitness(guest_mode);
    let options = decoder_options_for_guest(guest_mode);
    let mut inst = Instruction::default();
    for section in &frontend.exec_sections {
        let mut decoder = Decoder::with_ip(bitness, &section.bytes, section.address, options);
        while decoder.can_decode() {
            decoder.decode_out(&mut inst);
            let len = inst.len();
            if len == 0 || inst.code() == iced_x86::Code::INVALID {
                break;
            }
            let next_ip = inst.next_ip();
            match inst.flow_control() {
                FlowControl::ConditionalBranch => {
                    insert_if_exec(&mut starts, frontend, next_ip);
                    insert_if_exec(&mut starts, frontend, inst.near_branch_target());
                }
                FlowControl::UnconditionalBranch => {
                    insert_if_exec(&mut starts, frontend, inst.near_branch_target());
                }
                FlowControl::Call => {
                    insert_if_exec(&mut starts, frontend, next_ip);
                    insert_if_exec(&mut starts, frontend, inst.near_branch_target());
                }
                FlowControl::IndirectCall => {
                    insert_if_exec(&mut starts, frontend, next_ip);
                }
                _ => {}
            }
        }
    }
    starts.into_iter().collect()
}

/// Everything a block render needs besides the block itself.
struct RenderContext<'a> {
    cs: &'a Capstone,
    formatter: &'a mut NasmFormatter,
    frontend: &'a BinaryFrontend,
    symbols: &'a BTreeMap<u64, String>,
    guest_mode: GuestMode,
}

struct IrDump {
    lifted: String,
    optimized: String,
}

fn render_block(
    out: &mut String,
    ctx: &mut RenderContext<'_>,
    rip: u64,
    output: &Aarch64CompileOutput,
    show_full_host: bool,
    ir: Option<&Result<IrDump, String>>,
) -> Result<(), String> {
    let RenderContext {
        cs,
        formatter,
        frontend,
        symbols,
        guest_mode,
    } = ctx;
    let guest_mode = *guest_mode;
    let _ = writeln!(out);
    let _ = writeln!(out, "========");
    let _ = writeln!(
        out,
        "@ rip={rip:#x} symbol={}",
        symbols.get(&rip).map(String::as_str).unwrap_or("-")
    );
    let _ = writeln!(
        out,
        "guest_range=[{:#x}, {:#x}) insns={} host_words={} cut_at_budget={}",
        output.guest_start,
        output.guest_end,
        output.instruction_count,
        output.code_words().len(),
        output.cut_at_budget
    );
    if output.entrypoints().is_empty() {
        let _ = writeln!(out, "entrypoints=[]");
    } else {
        let mut first = true;
        write!(out, "entrypoints=[").map_err(|err| err.to_string())?;
        for entry in output.entrypoints() {
            if !first {
                write!(out, ", ").map_err(|err| err.to_string())?;
            }
            first = false;
            write!(
                out,
                "{{rip={:#x}, disp_off={}, linked_off={}}}",
                entry.guest_rip, entry.dispatcher_offset, entry.linked_offset
            )
            .map_err(|err| err.to_string())?;
        }
        writeln!(out, "]").map_err(|err| err.to_string())?;
    }

    if let Some(ir) = ir {
        render_ir(out, ir);
    }
    if show_full_host {
        let _ = writeln!(out, "  @ full_host");
        for (offset, line) in disasm_words_with_offsets(cs, output.code_words()) {
            let word = output.code_words()[offset / 4];
            let _ = writeln!(out, "    {offset:#06x}: {word:08x}  {line}");
        }
    }

    let epilogue_word = (output.epilogue_offset() as usize / 4).min(output.code_words().len());
    let entry_end_words = entry_end_words_by_host_offset(output, epilogue_word);
    for (index, entry) in output.source_map().iter().enumerate() {
        let inst = decode_single(frontend, entry.guest_ip(), guest_bitness(guest_mode))?;
        let guest_text = format_instruction(formatter, &inst);
        let start_word = (entry.word_offset() as usize).min(output.code_words().len());
        let end_word = if entry_end_words[index] >= start_word {
            entry_end_words[index]
        } else {
            output.code_words().len()
        };
        let _ = writeln!(
            out,
            "  @ guest {:#x} host_off={:#x}: {:<40} ; flow={:?}",
            entry.guest_ip(),
            entry.word_offset() * 4,
            guest_text,
            inst.flow_control()
        );
        for line in disasm_words(cs, &output.code_words()[start_word..end_word]) {
            let _ = writeln!(out, "    {line}");
        }
    }

    if epilogue_word < output.code_words().len() {
        let _ = writeln!(out, "  @ epilogue_and_stubs");
        for line in disasm_words(cs, &output.code_words()[epilogue_word..]) {
            let _ = writeln!(out, "    {line}");
        }
    }
    Ok(())
}

fn inspect_ir(
    backend: &Aarch64Backend,
    request: CompileRequest,
    frontend: &BinaryFrontend,
) -> Result<IrDump, String> {
    let lifted = backend
        .compiler()
        .lift(request, frontend)
        .map_err(|error| format!("lift failed: {error}"))?;
    let mut optimized = lifted.clone();
    aarch64_ir::optimize(
        &mut optimized,
        backend.translation_options().semantics.precise_faults,
        backend
            .translation_options()
            .semantics
            .defer_path_flag_stores,
    );
    Ok(IrDump {
        lifted: lifted.display_with_ids().to_string(),
        optimized: optimized.display_with_ids().to_string(),
    })
}

fn render_ir(out: &mut String, ir: &Result<IrDump, String>) {
    match ir {
        Ok(ir) => {
            let _ = writeln!(out, "======== lifted IR");
            let _ = writeln!(out, "{}", ir.lifted);
            let _ = writeln!(out, "======== optimized IR");
            let _ = writeln!(out, "{}", ir.optimized);
            let _ = writeln!(out, "======== AArch64");
        }
        Err(error) => {
            let _ = writeln!(out, "ir_error: {error}");
        }
    }
}

fn entry_end_words_by_host_offset(
    output: &Aarch64CompileOutput,
    epilogue_word: usize,
) -> Vec<usize> {
    let mut host_order = output
        .source_map()
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            (
                index,
                (entry.word_offset() as usize).min(output.code_words().len()),
            )
        })
        .collect::<Vec<_>>();
    host_order.sort_by(|lhs, rhs| lhs.1.cmp(&rhs.1).then(lhs.0.cmp(&rhs.0)));

    let mut ends = vec![epilogue_word; output.source_map().len()];
    for (pos, &(index, start_word)) in host_order.iter().enumerate() {
        let next_word = host_order
            .get(pos + 1)
            .map(|&(_, word)| word)
            .unwrap_or(epilogue_word);
        ends[index] = if next_word >= start_word {
            next_word
        } else {
            epilogue_word
        };
    }
    ends
}

fn disasm_words(cs: &Capstone, words: &[u32]) -> Vec<String> {
    let mut lines = Vec::with_capacity(words.len());
    for word in words {
        let bytes = word.to_le_bytes();
        match cs.disasm_count(&bytes, 0, 1) {
            Ok(insns) if !insns.is_empty() => {
                let insn = &insns.as_ref()[0];
                let mnemonic = insn.mnemonic().unwrap_or("???");
                let operands = insn.op_str().unwrap_or("");
                if operands.is_empty() {
                    lines.push(mnemonic.to_owned());
                } else {
                    lines.push(format!("{mnemonic} {operands}"));
                }
            }
            Ok(_) | Err(_) => lines.push(format!(".inst 0x{word:08x}")),
        }
    }
    lines
}

fn disasm_words_with_offsets(cs: &Capstone, words: &[u32]) -> Vec<(usize, String)> {
    disasm_words(cs, words)
        .into_iter()
        .enumerate()
        .map(|(index, line)| (index * 4, line))
        .collect()
}

fn decode_single(frontend: &BinaryFrontend, rip: u64, bitness: u32) -> Result<Instruction, String> {
    let mut bytes = [0_u8; 15];
    frontend
        .read_code(rip, &mut bytes)
        .map_err(|err| format!("read code at {rip:#x}: {err:?}"))?;
    let mut decoder = Decoder::with_ip(bitness, &bytes, rip, decoder_options_for_bitness(bitness));
    let mut inst = Instruction::default();
    decoder.decode_out(&mut inst);
    if inst.len() == 0 || inst.code() == iced_x86::Code::INVALID {
        return Err(format!("decode failed at {rip:#x}"));
    }
    Ok(inst)
}

fn format_instruction(formatter: &mut NasmFormatter, inst: &Instruction) -> String {
    let mut rendered = String::new();
    formatter.format(inst, &mut rendered);
    rendered
}

fn format_features(features: HostFeatures) -> String {
    let mut names = Vec::new();
    features.each_flag(|name, set| {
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

fn parse_features_spec(spec: &str) -> Result<HostFeatures, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() || trimmed == "(none)" {
        return Ok(HostFeatures::empty());
    }

    let mut features = HostFeatures::empty();
    for name in trimmed.split(|ch: char| ch == ',' || ch.is_ascii_whitespace()) {
        if name.is_empty() {
            continue;
        }
        features |= HostFeatures::flag_by_name(name)
            .ok_or_else(|| format!("unknown host feature: {name}"))?;
    }
    Ok(features)
}

fn contains_exec_addr(frontend: &BinaryFrontend, rip: u64) -> bool {
    frontend.exec_sections.iter().any(|section| {
        let end = section.address.saturating_add(section.bytes.len() as u64);
        rip >= section.address && rip < end
    })
}

fn insert_if_exec(starts: &mut BTreeSet<u64>, frontend: &BinaryFrontend, rip: u64) {
    if contains_exec_addr(frontend, rip) {
        starts.insert(rip);
    }
}

fn guest_bitness(guest_mode: GuestMode) -> u32 {
    match guest_mode {
        GuestMode::X86_64 => 64,
        GuestMode::X86 => 32,
    }
}

fn decoder_options_for_guest(guest_mode: GuestMode) -> u32 {
    decoder_options_for_bitness(guest_bitness(guest_mode))
}

fn decoder_options_for_bitness(bitness: u32) -> u32 {
    if bitness == 64 {
        DecoderOptions::AMD
    } else {
        DecoderOptions::NONE
    }
}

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
