//! CLI for scanning x86 binaries and reporting unsupported cross86 opcodes.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::mem;
use std::ops::Range;
use std::path::{Path, PathBuf};

use clap::{Parser, ValueEnum};
use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Formatter as _, Instruction, NasmFormatter,
};
use object::read::pe::PeFile64;
use object::{
    Architecture, FileKind, LittleEndian as LE, Object, ObjectSection, ObjectSymbol, SectionKind,
    SymbolKind, pe, pod,
};

/// Executable-byte ranges to scan, keyed by section index.
type SectionRanges = BTreeMap<usize, Vec<Range<usize>>>;

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Scan x86 binaries and report unsupported cross86 opcodes"
)]
struct Args {
    /// Input ELF / PE / Mach-O binary paths (.so/.dll/.exe included).
    #[arg(required = true)]
    paths: Vec<PathBuf>,

    /// How to choose scan ranges inside executable sections.
    #[arg(long, value_enum, default_value_t = ScanMode::Auto)]
    mode: ScanMode,

    /// Maximum unsupported opcodes to print per file.
    #[arg(long, default_value_t = 32)]
    top: usize,

    /// Filter unsupported instructions to a narrower implementation scope.
    #[arg(long, value_enum, default_value_t = UnsupportedScope::All)]
    scope: UnsupportedScope,

    /// Report to print after scanning.
    #[arg(long, value_enum, default_value_t = ReportKind::Unsupported)]
    report: ReportKind,

    /// Maximum sample occurrences to keep per unsupported opcode.
    #[arg(long, default_value_t = 3)]
    samples: usize,

    /// Exit with code 2 if any unsupported opcode is found.
    #[arg(long)]
    fail_on_unsupported: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum ScanMode {
    /// Prefer text-symbol ranges when present; fall back to whole executable sections.
    Auto,
    /// Only scan text/function symbols. Errors if none are found.
    Functions,
    /// Linearly scan whole executable sections.
    Linear,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum UnsupportedScope {
    /// Report every unsupported decoded opcode.
    All,
    /// Hide SIMD/x87/CET/privileged-I/O noise and keep userspace scalar candidates.
    ScalarUserspace,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum ReportKind {
    /// Print unsupported cross86 opcodes, preserving the original opscan behavior.
    Unsupported,
    /// Print all decoded opcode frequencies with samples for inspect follow-up.
    Opcodes,
}

#[derive(Clone, Debug)]
struct CodeSection {
    index: usize,
    name: String,
    address: u64,
    bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
struct ScanTarget {
    section_name: String,
    base_address: u64,
    bytes: Vec<u8>,
    ranges: Vec<Range<usize>>,
    follow_control_flow: bool,
    source: &'static str,
}

#[derive(Clone, Debug)]
struct InstructionSample {
    ip: u64,
    section: String,
    bytes: String,
    asm: String,
}

#[derive(Clone, Debug)]
struct UnsupportedEntry {
    code: Code,
    count: u64,
    samples: Vec<InstructionSample>,
}

#[derive(Clone, Debug)]
struct OpcodeEntry {
    code: Code,
    count: u64,
    supported: bool,
    samples: Vec<InstructionSample>,
}

#[derive(Default)]
struct ScanStats {
    decoded: u64,
    supported: u64,
    unsupported: u64,
    invalid: u64,
}

#[inline]
fn decoder_options_for_bitness(bitness: u32) -> u32 {
    if bitness == 64 {
        DecoderOptions::AMD
    } else {
        DecoderOptions::NONE
    }
}

#[derive(Clone, Debug)]
struct ScanReport {
    path: PathBuf,
    format: String,
    architecture: String,
    bitness: u32,
    scan_mode: &'static str,
    target_count: usize,
    decoded: u64,
    supported: u64,
    unsupported: u64,
    invalid: u64,
    opcode_entries: Vec<OpcodeEntry>,
    unsupported_entries: Vec<UnsupportedEntry>,
}

fn main() {
    let args = Args::parse();
    let mut had_scan_error = false;
    let mut had_unsupported = false;

    for (idx, path) in args.paths.iter().enumerate() {
        if idx > 0 {
            println!();
            println!("--------");
            println!();
        }

        match scan_path(path, args.mode, args.scope, args.samples) {
            Ok(report) => {
                had_unsupported |= !report.unsupported_entries.is_empty();
                print_report(&report, args.report, args.top);
            }
            Err(err) => {
                had_scan_error = true;
                eprintln!("{}: {err}", path.display());
            }
        }
    }

    let exit_code = if had_scan_error {
        1
    } else if args.fail_on_unsupported && had_unsupported {
        2
    } else {
        0
    };
    std::process::exit(exit_code);
}

fn scan_path(
    path: &Path,
    mode: ScanMode,
    scope: UnsupportedScope,
    sample_limit: usize,
) -> Result<ScanReport, Box<dyn Error>> {
    let data = fs::read(path)?;
    let file_kind = FileKind::parse(data.as_slice())?;
    let file = object::File::parse(data.as_slice())?;
    let (bitness, arch_name) = match file.architecture() {
        Architecture::I386 => (32, "x86".to_string()),
        Architecture::X86_64 => (64, "x86_64".to_string()),
        other => {
            return Err(format!("unsupported binary architecture for opscan: {other:?}").into());
        }
    };

    let sections = collect_code_sections(&file)?;
    if sections.is_empty() {
        return Err("no executable/text sections found".into());
    }
    let (targets, scan_mode) =
        build_scan_targets(data.as_slice(), file_kind, &file, &sections, mode)?;
    if targets.is_empty() {
        return Err("no scan targets selected".into());
    }

    let mut formatter = NasmFormatter::new();
    let mut opcodes = BTreeMap::<Code, OpcodeEntry>::new();
    let mut unsupported = BTreeMap::<Code, UnsupportedEntry>::new();
    let mut stats = ScanStats::default();
    let mut sink = ScanSink {
        scope,
        sample_limit,
        formatter: &mut formatter,
        opcodes: &mut opcodes,
        unsupported: &mut unsupported,
        stats: &mut stats,
    };

    for target in &targets {
        if target.follow_control_flow {
            scan_target_control_flow(target, bitness, &mut sink);
        } else {
            scan_target_linear(target, bitness, &mut sink);
        }
    }

    let mut opcode_entries = opcodes.into_values().collect::<Vec<_>>();
    opcode_entries.sort_by(|lhs, rhs| {
        rhs.count
            .cmp(&lhs.count)
            .then_with(|| format!("{:?}", lhs.code).cmp(&format!("{:?}", rhs.code)))
    });

    let mut unsupported_entries = unsupported.into_values().collect::<Vec<_>>();
    unsupported_entries.sort_by(|lhs, rhs| {
        rhs.count
            .cmp(&lhs.count)
            .then_with(|| format!("{:?}", lhs.code).cmp(&format!("{:?}", rhs.code)))
    });

    Ok(ScanReport {
        path: path.to_path_buf(),
        format: format!("{file_kind:?}"),
        architecture: arch_name,
        bitness,
        scan_mode,
        target_count: targets.len(),
        decoded: stats.decoded,
        supported: stats.supported,
        unsupported: stats.unsupported,
        invalid: stats.invalid,
        opcode_entries,
        unsupported_entries,
    })
}

fn scan_target_linear(target: &ScanTarget, bitness: u32, sink: &mut ScanSink<'_>) {
    for range in &target.ranges {
        let Some(slice) = target.bytes.get(range.clone()) else {
            continue;
        };
        let start_ip = target.base_address + range.start as u64;
        let mut decoder = Decoder::with_ip(
            bitness,
            slice,
            start_ip,
            decoder_options_for_bitness(bitness),
        );
        let mut inst = Instruction::default();
        while decoder.can_decode() {
            let offset = decoder.position();
            decoder.decode_out(&mut inst);
            let len = inst.len();
            if len == 0 {
                break;
            }
            record_instruction(target, range.start + offset, &inst, len, sink);
        }
    }
}

fn scan_target_control_flow(target: &ScanTarget, bitness: u32, sink: &mut ScanSink<'_>) {
    let mut allowed = vec![false; target.bytes.len()];
    let mut entries = Vec::with_capacity(target.ranges.len());
    for range in &target.ranges {
        let end = range.end.min(target.bytes.len());
        if range.start >= end {
            continue;
        }
        allowed[range.start..end].fill(true);
        entries.push(range.start);
    }
    let mut visited = vec![false; target.bytes.len()];
    let mut pending = entries;
    let mut inst = Instruction::default();

    while let Some(entry_offset) = pending.pop() {
        if entry_offset >= target.bytes.len() || visited[entry_offset] || !allowed[entry_offset] {
            continue;
        }

        let mut decoder = Decoder::with_ip(
            bitness,
            &target.bytes[entry_offset..],
            target.base_address + entry_offset as u64,
            decoder_options_for_bitness(bitness),
        );

        while decoder.can_decode() {
            let current_offset = entry_offset + decoder.position();
            if current_offset >= target.bytes.len()
                || visited[current_offset]
                || !allowed[current_offset]
            {
                break;
            }

            decoder.decode_out(&mut inst);
            let len = inst.len();
            if len == 0 {
                break;
            }
            let end_offset = current_offset.saturating_add(len);
            if end_offset > target.bytes.len()
                || !allowed[current_offset..end_offset]
                    .iter()
                    .all(|allowed| *allowed)
            {
                break;
            }

            visited[current_offset] = true;
            record_instruction(target, current_offset, &inst, len, sink);

            let fallthrough = match inst.flow_control() {
                FlowControl::Next => true,
                FlowControl::ConditionalBranch => {
                    enqueue_direct_branch_target(target, &allowed, &mut pending, &inst);
                    true
                }
                FlowControl::UnconditionalBranch => {
                    enqueue_direct_branch_target(target, &allowed, &mut pending, &inst);
                    false
                }
                FlowControl::Call => {
                    enqueue_direct_branch_target(target, &allowed, &mut pending, &inst);
                    true
                }
                FlowControl::IndirectCall => true,
                FlowControl::IndirectBranch
                | FlowControl::Return
                | FlowControl::Interrupt
                | FlowControl::Exception => false,
                _ => false,
            };

            if !fallthrough {
                break;
            }
        }
    }
}

fn enqueue_direct_branch_target(
    target: &ScanTarget,
    allowed: &[bool],
    pending: &mut Vec<usize>,
    inst: &Instruction,
) {
    let branch_ip = inst.near_branch_target();
    let Some(offset) = branch_ip.checked_sub(target.base_address) else {
        return;
    };
    let Ok(offset) = usize::try_from(offset) else {
        return;
    };
    if offset < allowed.len() && allowed[offset] {
        pending.push(offset);
    }
}

/// Where a scan tallies what it decodes, shared by both scan strategies.
struct ScanSink<'a> {
    scope: UnsupportedScope,
    sample_limit: usize,
    formatter: &'a mut NasmFormatter,
    opcodes: &'a mut BTreeMap<Code, OpcodeEntry>,
    unsupported: &'a mut BTreeMap<Code, UnsupportedEntry>,
    stats: &'a mut ScanStats,
}

fn record_instruction(
    target: &ScanTarget,
    offset: usize,
    inst: &Instruction,
    len: usize,
    sink: &mut ScanSink<'_>,
) {
    let scope = sink.scope;
    let sample_limit = sink.sample_limit;
    let ScanSink {
        formatter,
        opcodes,
        unsupported,
        stats,
        ..
    } = sink;
    stats.decoded += 1;

    if inst.code() == Code::INVALID {
        stats.invalid += 1;
        return;
    }

    let supported = backend_aarch64::introspection::is_supported_code(inst.code());
    record_opcode_entry(
        opcodes,
        formatter,
        target,
        offset,
        inst,
        len,
        supported,
        sample_limit,
    );

    if supported {
        stats.supported += 1;
        return;
    }

    if !scope_matches(inst.code(), scope) {
        return;
    }

    stats.unsupported += 1;
    let entry = unsupported
        .entry(inst.code())
        .or_insert_with(|| UnsupportedEntry {
            code: inst.code(),
            count: 0,
            samples: Vec::new(),
        });
    entry.count += 1;
    if entry.samples.len() < sample_limit {
        let end = offset.saturating_add(len).min(target.bytes.len());
        let bytes = hex_bytes(&target.bytes[offset..end]);
        let asm = format_instruction(formatter, inst);
        entry.samples.push(InstructionSample {
            ip: inst.ip(),
            section: target.section_name.clone(),
            bytes,
            asm,
        });
    }
}

fn record_opcode_entry(
    opcodes: &mut BTreeMap<Code, OpcodeEntry>,
    formatter: &mut NasmFormatter,
    target: &ScanTarget,
    offset: usize,
    inst: &Instruction,
    len: usize,
    supported: bool,
    sample_limit: usize,
) {
    let entry = opcodes.entry(inst.code()).or_insert_with(|| OpcodeEntry {
        code: inst.code(),
        count: 0,
        supported,
        samples: Vec::new(),
    });
    entry.count += 1;
    entry.supported |= supported;
    if entry.samples.len() < sample_limit {
        let end = offset.saturating_add(len).min(target.bytes.len());
        let bytes = hex_bytes(&target.bytes[offset..end]);
        let asm = format_instruction(formatter, inst);
        entry.samples.push(InstructionSample {
            ip: inst.ip(),
            section: target.section_name.clone(),
            bytes,
            asm,
        });
    }
}

fn scope_matches(code: Code, scope: UnsupportedScope) -> bool {
    match scope {
        UnsupportedScope::All => true,
        UnsupportedScope::ScalarUserspace => is_scalar_userspace_code(code),
    }
}

fn is_scalar_userspace_code(code: Code) -> bool {
    let name = format!("{code:?}");

    if matches!(
        code,
        Code::Hlt
            | Code::Cli
            | Code::Sti
            | Code::Invd
            | Code::Wbinvd
            | Code::Wrmsr
            | Code::Rdmsr
            | Code::In_AL_DX
            | Code::In_AX_DX
            | Code::In_EAX_DX
            | Code::In_AL_imm8
            | Code::In_AX_imm8
            | Code::In_EAX_imm8
            | Code::Out_DX_AL
            | Code::Out_DX_AX
            | Code::Out_DX_EAX
            | Code::Out_imm8_AL
            | Code::Out_imm8_AX
            | Code::Out_imm8_EAX
    ) {
        return false;
    }

    if name.starts_with('F') {
        return false;
    }

    if name.starts_with("Rdssp")
        || name.starts_with("Incssp")
        || name.starts_with("Saveprevssp")
        || name.starts_with("Rstorssp")
        || name.starts_with("Wrss")
        || name.starts_with("Setssbsy")
        || name.starts_with("Clrssbsy")
    {
        return false;
    }

    if name.contains("_xmm")
        || name.contains("_ymm")
        || name.contains("_zmm")
        || name.contains("_mm")
        || name.contains("_m128")
        || name.contains("_m256")
        || name.contains("_m512")
        || name.contains("_tmm")
    {
        return false;
    }

    if matches!(name.as_bytes().first().copied(), Some(b'P' | b'V')) {
        return false;
    }

    true
}

fn collect_code_sections(file: &object::File<'_>) -> Result<Vec<CodeSection>, Box<dyn Error>> {
    let mut sections = Vec::new();
    for section in file.sections() {
        if section.kind() != SectionKind::Text {
            continue;
        }
        let bytes = section.data()?.to_vec();
        if bytes.is_empty() {
            continue;
        }
        sections.push(CodeSection {
            index: section.index().0,
            name: section.name()?.to_string(),
            address: section.address(),
            bytes,
        });
    }
    Ok(sections)
}

fn build_scan_targets(
    data: &[u8],
    file_kind: FileKind,
    file: &object::File<'_>,
    sections: &[CodeSection],
    mode: ScanMode,
) -> Result<(Vec<ScanTarget>, &'static str), Box<dyn Error>> {
    match mode {
        ScanMode::Linear => Ok((
            sections
                .iter()
                .map(|section| {
                    let whole_section = 0..section.bytes.len();
                    ScanTarget {
                        section_name: section.name.clone(),
                        base_address: section.address,
                        bytes: section.bytes.clone(),
                        ranges: vec![whole_section],
                        follow_control_flow: false,
                        source: "linear sections",
                    }
                })
                .collect(),
            "linear sections",
        )),
        ScanMode::Functions | ScanMode::Auto => {
            let mut function_ranges = collect_function_ranges(file, sections)?;
            let pdata_ranges = collect_pe64_runtime_function_ranges(data, file_kind, sections)?;
            let had_symbols = !function_ranges.is_empty();
            let had_pdata = !pdata_ranges.is_empty();
            for (section_index, ranges) in pdata_ranges {
                function_ranges
                    .entry(section_index)
                    .or_default()
                    .extend(ranges);
            }
            for ranges in function_ranges.values_mut() {
                *ranges = merge_ranges(mem::take(ranges));
            }

            if function_ranges.is_empty() {
                if matches!(mode, ScanMode::Functions) {
                    return Err("no text/function symbols found".into());
                }
                return build_scan_targets(data, file_kind, file, sections, ScanMode::Linear);
            }

            let mut targets = Vec::new();
            for section in sections {
                let Some(ranges) = function_ranges.get(&section.index) else {
                    if matches!(mode, ScanMode::Auto) {
                        let whole_section = 0..section.bytes.len();
                        targets.push(ScanTarget {
                            section_name: section.name.clone(),
                            base_address: section.address,
                            bytes: section.bytes.clone(),
                            ranges: vec![whole_section],
                            follow_control_flow: false,
                            source: "linear fallback",
                        });
                    }
                    continue;
                };
                targets.push(ScanTarget {
                    section_name: section.name.clone(),
                    base_address: section.address,
                    bytes: section.bytes.clone(),
                    ranges: ranges.clone(),
                    follow_control_flow: true,
                    source: "function symbols",
                });
            }
            let label = match (
                targets
                    .iter()
                    .all(|target| target.source == "function symbols"),
                had_symbols,
                had_pdata,
            ) {
                (true, true, false) => "function symbols",
                (true, false, true) => "PE .pdata",
                (true, true, true) => "function symbols + PE .pdata",
                (false, true, false) => "function symbols + linear fallback",
                (false, false, true) => "PE .pdata + linear fallback",
                (false, true, true) => "function symbols + PE .pdata + linear fallback",
                (false, false, false) | (true, false, false) => unreachable!(),
            };
            Ok((targets, label))
        }
    }
}

fn collect_pe64_runtime_function_ranges(
    data: &[u8],
    file_kind: FileKind,
    sections: &[CodeSection],
) -> Result<SectionRanges, Box<dyn Error>> {
    if file_kind != FileKind::Pe64 {
        return Ok(BTreeMap::new());
    }

    let file = PeFile64::parse(data)?;
    let Some(dir) = file.data_directory(pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION) else {
        return Ok(BTreeMap::new());
    };
    let entry_size = mem::size_of::<pe::ImageRuntimeFunctionEntry>();
    if dir.size.get(LE) as usize % entry_size != 0 {
        return Ok(BTreeMap::new());
    }

    let table = dir.data(data, &file.section_table())?;
    let count = table.len() / entry_size;
    if count == 0 {
        return Ok(BTreeMap::new());
    }

    let (entries, _) = pod::slice_from_bytes::<pe::ImageRuntimeFunctionEntry>(table, count)
        .map_err(|_| "invalid PE exception directory layout")?;
    let image_base = file.relative_address_base();

    Ok(collect_runtime_function_ranges(
        entries
            .iter()
            .map(|entry| {
                (
                    image_base + u64::from(entry.begin_address.get(LE)),
                    image_base + u64::from(entry.end_address.get(LE)),
                )
            })
            .collect::<Vec<_>>()
            .as_slice(),
        sections,
    ))
}

fn collect_runtime_function_ranges(
    entries: &[(u64, u64)],
    sections: &[CodeSection],
) -> SectionRanges {
    let mut by_section = BTreeMap::<usize, Vec<Range<usize>>>::new();
    for &(begin, end) in entries {
        if begin >= end {
            continue;
        }

        let Some(section) = sections.iter().find(|section| {
            let section_start = section.address;
            let section_end = section.address.saturating_add(section.bytes.len() as u64);
            begin >= section_start && end <= section_end
        }) else {
            continue;
        };

        let start = (begin - section.address) as usize;
        let end = (end - section.address) as usize;
        if start >= end || end > section.bytes.len() {
            continue;
        }

        by_section
            .entry(section.index)
            .or_default()
            .push(start..end);
    }

    for ranges in by_section.values_mut() {
        *ranges = merge_ranges(mem::take(ranges));
    }
    by_section
}

fn collect_function_ranges(
    file: &object::File<'_>,
    sections: &[CodeSection],
) -> Result<SectionRanges, Box<dyn Error>> {
    let mut by_section = BTreeMap::<usize, Vec<Range<usize>>>::new();
    collect_function_ranges_from_symbols(file.symbols(), sections, &mut by_section)?;
    collect_function_ranges_from_symbols(file.dynamic_symbols(), sections, &mut by_section)?;
    for ranges in by_section.values_mut() {
        *ranges = merge_ranges(std::mem::take(ranges));
    }
    Ok(by_section)
}

fn collect_function_ranges_from_symbols<'data, I>(
    symbols: I,
    sections: &[CodeSection],
    by_section: &mut SectionRanges,
) -> Result<(), Box<dyn Error>>
where
    I: IntoIterator,
    I::Item: ObjectSymbol<'data>,
{
    for symbol in symbols {
        if !matches!(symbol.kind(), SymbolKind::Text | SymbolKind::Label) {
            continue;
        }
        let Some(section_index) = symbol.section_index() else {
            continue;
        };
        let section_index = section_index.0;
        let Some(section) = sections
            .iter()
            .find(|section| section.index == section_index)
        else {
            continue;
        };
        if symbol.address() < section.address {
            continue;
        }
        let start = (symbol.address() - section.address) as usize;
        if start >= section.bytes.len() {
            continue;
        }
        let size = symbol.size() as usize;
        if size == 0 {
            continue;
        }
        let end = start.saturating_add(size).min(section.bytes.len());
        if end <= start {
            continue;
        }
        by_section
            .entry(section_index)
            .or_default()
            .push(start..end);
    }
    Ok(())
}

fn merge_ranges(mut ranges: Vec<Range<usize>>) -> Vec<Range<usize>> {
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_by(|lhs, rhs| lhs.start.cmp(&rhs.start).then(lhs.end.cmp(&rhs.end)));
    let mut merged = Vec::with_capacity(ranges.len());
    let mut current = ranges[0].clone();
    for range in ranges.into_iter().skip(1) {
        if range.start <= current.end {
            current.end = current.end.max(range.end);
        } else {
            merged.push(current);
            current = range;
        }
    }
    merged.push(current);
    merged
}

fn format_instruction(formatter: &mut NasmFormatter, inst: &Instruction) -> String {
    let mut out = String::new();
    formatter.format(inst, &mut out);
    out
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::new();
    for (idx, byte) in bytes.iter().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let _ = write!(out, "{byte:02X}");
    }
    out
}

fn print_report(report: &ScanReport, kind: ReportKind, top: usize) {
    println!("file: {}", report.path.display());
    println!(
        "format: {} | arch: {} | bitness: {}",
        report.format, report.architecture, report.bitness
    );
    println!(
        "scan_mode: {} | targets: {}",
        report.scan_mode, report.target_count
    );
    println!(
        "decoded: {} | supported: {} | unsupported: {} | unique_unsupported: {} | invalid: {}",
        report.decoded,
        report.supported,
        report.unsupported,
        report.unsupported_entries.len(),
        report.invalid,
    );

    match kind {
        ReportKind::Unsupported => print_unsupported_report(report, top),
        ReportKind::Opcodes => print_opcode_report(report, top),
    }
}

fn print_unsupported_report(report: &ScanReport, top: usize) {
    if report.unsupported_entries.is_empty() {
        println!("result: all decoded instructions are currently implemented");
        return;
    }
    println!("result: unsupported instructions found");
    for entry in report.unsupported_entries.iter().take(top) {
        println!("  - {:?}: {} hit(s)", entry.code, entry.count);
        for sample in &entry.samples {
            println!(
                "      0x{:X} [{}] {} ; bytes {}",
                sample.ip, sample.section, sample.asm, sample.bytes
            );
        }
    }
    if report.unsupported_entries.len() > top {
        println!(
            "  ... {} more unsupported opcode(s) omitted",
            report.unsupported_entries.len() - top
        );
    }
}

fn print_opcode_report(report: &ScanReport, top: usize) {
    println!("result: opcode frequency report");
    for entry in report.opcode_entries.iter().take(top) {
        let support = if entry.supported {
            "supported"
        } else {
            "unsupported"
        };
        println!("  - {:?}: {} hit(s) [{support}]", entry.code, entry.count);
        for sample in &entry.samples {
            println!(
                "      0x{:X} [{}] {} ; bytes {}",
                sample.ip, sample.section, sample.asm, sample.bytes
            );
        }
    }
    if report.opcode_entries.len() > top {
        println!(
            "  ... {} more opcode(s) omitted",
            report.opcode_entries.len() - top
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_userspace_scope_filters_vector_x87_and_cet_noise() {
        assert!(is_scalar_userspace_code(Code::Rdfsbase_r64));
        assert!(is_scalar_userspace_code(Code::Tpause_r64));
        assert!(!is_scalar_userspace_code(Code::Movaps_xmm_xmmm128));
        assert!(!is_scalar_userspace_code(Code::Fld1));
        assert!(!is_scalar_userspace_code(Code::Rdsspd_r32));
        assert!(!is_scalar_userspace_code(Code::Incsspd_r32));
        assert!(!is_scalar_userspace_code(Code::Out_DX_AL));
    }

    #[test]
    fn runtime_function_ranges_map_to_code_sections() {
        let sections = vec![CodeSection {
            index: 7,
            name: ".text".to_string(),
            address: 0x1400_1000,
            bytes: vec![0; 0x80],
        }];

        let ranges = collect_runtime_function_ranges(
            &[
                (0x1400_1000, 0x1400_1010),
                (0x1400_1010, 0x1400_1020),
                (0x1400_1040, 0x1400_1060),
                (0x1400_2000, 0x1400_2010),
                (0x1400_1030, 0x1400_1030),
            ],
            &sections,
        );

        assert_eq!(ranges.get(&7).cloned(), Some(vec![0..0x20, 0x40..0x60]));
    }

    #[test]
    fn control_flow_scan_skips_unreachable_embedded_data() {
        let target = ScanTarget {
            section_name: ".text".to_string(),
            base_address: 0x1000,
            bytes: vec![0xEB, 0x02, 0x6D, 0xCF, 0x90, 0xC3],
            ranges: vec![0..6],
            follow_control_flow: true,
            source: "test",
        };
        let mut formatter = NasmFormatter::new();
        let mut unsupported = BTreeMap::new();
        let mut stats = ScanStats::default();
        let mut sink = ScanSink {
            scope: UnsupportedScope::All,
            sample_limit: 2,
            formatter: &mut formatter,
            opcodes: &mut BTreeMap::new(),
            unsupported: &mut unsupported,
            stats: &mut stats,
        };

        scan_target_control_flow(&target, 64, &mut sink);

        assert_eq!(stats.decoded, 3);
        assert!(!unsupported.contains_key(&Code::Insd_m32_DX));
        assert!(!unsupported.contains_key(&Code::Iretq));
    }
}
