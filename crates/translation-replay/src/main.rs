//! Replays recorded translation inputs and checks deterministic compiler output.

mod compare;
mod corpus;
mod exact;
mod fex;

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use backend_aarch64::{
    Aarch64Backend, CompileObserver, CompileRecord, HostFeatures, PauseMode, RegisterConstraints,
    SoftwareInterruptAbi, StringFaultSemantics, TranslationOptions, TscClock, TscRatio, TsoMode,
    VectorTsoMode,
};
use clap::{Parser, ValueEnum};
use runtime::code::CodeHeapPlatform;
use runtime::compile::{CodeSource, CompileRequest, TranslationContext};
use runtime::frontend::{Frontend, GuestMode};
use runtime::memory::{ExecutableRange, FrontendMemoryError};
use translation_trace::{
    BackendConfig, CodeMapping, FRAME_HEADER_BYTES, FrameDecoder, FrontendEvent, MemoryError,
    Record, TraceHeader, Unit, UnitMetrics, frame_size,
};

use crate::compare::Comparison;
use crate::fex::unit_blocks;

#[derive(Debug, Parser)]
#[command(about = "Replay cross86 translation traces")]
struct Args {
    #[arg(required = true)]
    traces: Vec<PathBuf>,

    /// Replay only this per-process unit sequence number.
    #[arg(long)]
    unit: Option<u64>,

    /// Replay only units compiled for this guest RIP.
    #[arg(long, value_parser = parse_integer)]
    rip: Option<u64>,

    /// Replay only units whose source map contains this guest RIP.
    #[arg(long, value_parser = parse_integer)]
    contains_rip: Option<u64>,

    /// List matching units and their recorded IR/code sizes.
    #[arg(long)]
    list: bool,

    /// Print aggregate guest/IR/code expansion metrics.
    #[arg(long)]
    summary: bool,

    /// Print the largest matching units by generated body size.
    #[arg(long, default_value_t = 0)]
    top: usize,

    /// Write replayed IR and AArch64 words to this file, or '-' for stdout.
    #[arg(long)]
    dump: Option<PathBuf>,

    /// Compare every recorded unit and IR node with a FEX dump directory.
    #[arg(long, value_name = "DIR")]
    compare_fex: Option<PathBuf>,

    /// Directory for exhaustive comparison tables.
    #[arg(long, value_name = "DIR", default_value = "translation-comparison")]
    report: PathBuf,

    /// Compare trace-defined units with matching CodeSizeValidation JSON results.
    #[arg(long, value_name = "FILE")]
    compare_fex_exact: Option<PathBuf>,

    /// Recompile every unit without requiring recorded IR and code to remain identical.
    #[arg(long)]
    allow_output_changes: bool,

    /// Permit adjacent guest memory operations to share one host access.
    #[arg(long)]
    fuse_memory_across_instructions: bool,

    /// Override the recorded scalar TSO mode.
    #[arg(long, value_enum)]
    tso_mode: Option<TsoOverride>,

    /// Export real instruction windows as crosscheck request files.
    #[arg(long, value_name = "DIR")]
    export_corpus: Option<PathBuf>,

    /// Export exact recorded translation units for FEX CodeSizeValidation.
    #[arg(long, value_name = "FILE")]
    export_fex_tests: Option<PathBuf>,

    /// Export runtime guest addresses and their image-relative locations.
    #[arg(long, value_name = "FILE")]
    export_addresses: Option<PathBuf>,

    /// Maximum guest instructions in an exported trace-guided window.
    #[arg(long, default_value_t = 8)]
    corpus_max_insts: usize,

    /// Synthetic initial-state variants generated for each unique window.
    #[arg(long, default_value_t = 4)]
    corpus_variants: usize,

    /// Include statically constrained synthetic-memory windows.
    #[arg(long)]
    corpus_memory: bool,

    /// Include closed acyclic direct-control-flow windows.
    #[arg(long)]
    corpus_control: bool,

    /// Export only windows whose synthesized request uses memory.
    #[arg(long)]
    corpus_require_memory: bool,

    /// Export only windows whose synthesized request includes control flow.
    #[arg(long)]
    corpus_require_control: bool,

    /// Stable seed used to synthesize trace-guided initial states.
    #[arg(long, default_value_t = 0x6372_6f73_7338_3674)]
    corpus_seed: u64,

    /// Retain this many windows, prioritizing distinct instruction semantics.
    #[arg(long)]
    corpus_limit: Option<usize>,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum TsoOverride {
    Barriered,
    Acqrel,
    Relaxed,
}

impl From<TsoOverride> for TsoMode {
    fn from(value: TsoOverride) -> Self {
        match value {
            TsoOverride::Barriered => Self::Barriered,
            TsoOverride::Acqrel => Self::AcqRel,
            TsoOverride::Relaxed => Self::Relaxed,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Captured {
    ir: Vec<u8>,
    code_words: Vec<u32>,
    code_map: Vec<CodeMapping>,
    metrics: UnitMetrics,
    atomic_fallback_offset: Option<u32>,
    literal_pool_offset: Option<u32>,
}

#[derive(Debug, Default)]
struct CaptureObserver {
    captured: Mutex<Option<Captured>>,
}

impl CompileObserver for CaptureObserver {
    fn compiled(&self, record: CompileRecord<'_>) {
        let captured = Captured {
            ir: format!("{}", record.ir.display_with_ids()).into_bytes(),
            code_words: record.output.code_words().to_vec(),
            code_map: record
                .output
                .source_map()
                .iter()
                .map(|entry| CodeMapping {
                    guest_rip: entry.guest_ip(),
                    host_word: entry.word_offset(),
                })
                .collect(),
            metrics: UnitMetrics {
                guest_instructions: record.output.instruction_count,
                ir_instructions: u32::try_from(record.ir.instruction_count()).unwrap_or(u32::MAX),
                ir_blocks: u16::try_from(record.ir.blocks().count()).unwrap_or(u16::MAX),
                body_word_offset: record.output.body_word_offset(),
                epilogue_byte_offset: record.output.epilogue_offset(),
                exit_count: record.output.exit_count(),
            },
            atomic_fallback_offset: record.output.atomic_fallback_offset(),
            literal_pool_offset: record.output.literal_pool_offset(),
        };
        if let Ok(mut slot) = self.captured.lock() {
            *slot = Some(captured);
        }
    }
}

#[derive(Debug)]
struct ReplayFrontend {
    state: Mutex<ReplayState>,
}

#[derive(Debug)]
struct ReplayState {
    events: Vec<FrontendEvent>,
    cursor: usize,
    error: Option<String>,
}

impl ReplayFrontend {
    fn new(events: Vec<FrontendEvent>) -> Self {
        Self {
            state: Mutex::new(ReplayState {
                events,
                cursor: 0,
                error: None,
            }),
        }
    }

    fn finish(&self) -> Result<(), String> {
        let state = self
            .state
            .lock()
            .map_err(|_| "replay frontend lock poisoned".to_owned())?;
        if let Some(error) = &state.error {
            return Err(error.clone());
        }
        if state.cursor != state.events.len() {
            return Err(format!(
                "compiler consumed {} of {} frontend events",
                state.cursor,
                state.events.len()
            ));
        }
        Ok(())
    }

    fn next_event(&self) -> Result<FrontendEvent, FrontendMemoryError> {
        let Ok(mut state) = self.state.lock() else {
            return Err(FrontendMemoryError::Fault);
        };
        let cursor = state.cursor;
        let Some(event) = state.events.get(cursor).cloned() else {
            state.error.get_or_insert_with(|| {
                format!("compiler requested frontend event {cursor} after trace end")
            });
            return Err(FrontendMemoryError::Fault);
        };
        state.cursor += 1;
        Ok(event)
    }

    fn fail(&self, message: String) -> FrontendMemoryError {
        if let Ok(mut state) = self.state.lock() {
            state.error.get_or_insert(message);
        }
        FrontendMemoryError::Fault
    }
}

impl CodeSource for ReplayFrontend {
    fn reuse_translation_at(&self, guest_rip: u64) -> bool {
        let Ok(mut state) = self.state.lock() else {
            return false;
        };
        let Some(FrontendEvent::ReuseTranslation {
            guest_rip: expected,
            reusable,
        }) = state.events.get(state.cursor).cloned()
        else {
            // Older traces did not consult reusable entries.
            return false;
        };
        state.cursor += 1;
        if expected != guest_rip {
            state.error.get_or_insert_with(|| {
                format!("expected reuse query at {guest_rip:#x}, got {expected:#x}")
            });
            return false;
        }
        reusable
    }

    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        match self.next_event()? {
            FrontendEvent::ExecutableRange {
                guest_rip: expected,
                result,
            } if expected == guest_rip => result
                .map(|range| ExecutableRange {
                    start: range.start,
                    end: range.end,
                })
                .map_err(frontend_error),
            event => Err(self.fail(format!(
                "expected executable-range query at {guest_rip:#x}, got {event:?}"
            ))),
        }
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        match self.next_event()? {
            FrontendEvent::CodeRead {
                guest_rip: expected,
                result,
            } if expected == guest_rip => match result {
                Ok(bytes) if bytes.len() == dst.len() => {
                    dst.copy_from_slice(&bytes);
                    Ok(())
                }
                Ok(bytes) => Err(self.fail(format!(
                    "code read at {guest_rip:#x} requested {} bytes, trace contains {}",
                    dst.len(),
                    bytes.len()
                ))),
                Err(error) => Err(frontend_error(error)),
            },
            event => Err(self.fail(format!(
                "expected code read at {guest_rip:#x} for {} bytes, got {event:?}",
                dst.len()
            ))),
        }
    }

    fn has_memory_order_overrides(&self) -> bool {
        self.state.lock().is_ok_and(|state| {
            matches!(
                state.events.get(state.cursor),
                Some(FrontendEvent::MemoryOrder { .. })
            )
        })
    }

    fn memory_order_override(&self, guest_rip: u64) -> runtime::compile::MemoryOrderOverride {
        let Ok(mut state) = self.state.lock() else {
            return runtime::compile::MemoryOrderOverride::Inherit;
        };
        let Some(event) = state.events.get(state.cursor).cloned() else {
            // Traces predating per-instruction ordering have no such events.
            return runtime::compile::MemoryOrderOverride::Inherit;
        };
        let FrontendEvent::MemoryOrder { .. } = event else {
            return runtime::compile::MemoryOrderOverride::Inherit;
        };
        state.cursor += 1;
        match event {
            FrontendEvent::MemoryOrder {
                guest_rip: expected,
                order,
            } if expected == guest_rip => match order {
                translation_trace::MemoryOrderOverride::Inherit => {
                    runtime::compile::MemoryOrderOverride::Inherit
                }
                translation_trace::MemoryOrderOverride::Relaxed => {
                    runtime::compile::MemoryOrderOverride::Relaxed
                }
                translation_trace::MemoryOrderOverride::Ordered => {
                    runtime::compile::MemoryOrderOverride::Ordered
                }
            },
            FrontendEvent::MemoryOrder {
                guest_rip: expected,
                ..
            } => {
                state.error.get_or_insert_with(|| {
                    format!("expected memory-order query at {guest_rip:#x}, got {expected:#x}")
                });
                runtime::compile::MemoryOrderOverride::Inherit
            }
            _ => unreachable!(),
        }
    }
}

impl Frontend for ReplayFrontend {}

fn frontend_error(error: MemoryError) -> FrontendMemoryError {
    match error {
        MemoryError::Unmapped => FrontendMemoryError::Unmapped,
        MemoryError::NotExecutable => FrontendMemoryError::NotExecutable,
        MemoryError::Fault => FrontendMemoryError::Fault,
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("translation-replay: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args::parse();
    if let Some(root) = args.export_corpus.as_deref() {
        return export_corpus(&args, root);
    }
    if let Some(output) = args.export_fex_tests.as_deref() {
        return export_fex_tests(&args, output);
    }
    if let Some(output) = args.export_addresses.as_deref() {
        return export_addresses(&args, output);
    }
    let mut dump = match args.dump.as_deref() {
        Some(path) if path == Path::new("-") => Some(Dump::Stdout),
        Some(path) => Some(Dump::File(fs::File::create(path).map_err(|error| {
            format!("failed to create {}: {error}", path.display())
        })?)),
        None => None,
    };
    let mut total = 0_u64;
    let mut analysis = Analysis::default();
    let mut comparison = args
        .compare_fex
        .as_ref()
        .map(|fex| Comparison::new(fex, &args.report))
        .transpose()?;
    let filtered_units = args.unit.is_some() || args.rip.is_some() || args.contains_rip.is_some();
    let mut exact_comparison = args
        .compare_fex_exact
        .as_ref()
        .map(|results| exact::Comparison::new(results, &args.report, !filtered_units))
        .transpose()?;
    if comparison.is_some() && exact_comparison.is_some() {
        return Err("--compare-fex and --compare-fex-exact are mutually exclusive".to_owned());
    }
    let mut exact_index = 0;
    for path in &args.traces {
        let file = fs::File::open(path)
            .map_err(|error| format!("failed to open {}: {error}", path.display()))?;
        let mut reader = TraceReader::new(BufReader::new(file));
        let mut header = None;
        while let Some(record) = reader
            .next_record()
            .map_err(|error| format!("{}: {error}", path.display()))?
        {
            match record {
                Record::Header(recorded) => header = Some(recorded),
                Record::Unit(unit) => {
                    if matches_unit(&args, &unit) {
                        let captured = replay_unit(
                            path,
                            header.as_ref(),
                            &unit,
                            dump.as_mut(),
                            args.allow_output_changes,
                            args.fuse_memory_across_instructions,
                            args.tso_mode,
                        )?;
                        if let Some(comparison) = exact_comparison.as_mut() {
                            comparison.add(exact_index, header.as_ref(), &unit, &captured)?;
                        }
                        let mut replayed = (*unit).clone();
                        replayed.ir = captured.ir;
                        replayed.metrics = captured.metrics;
                        replayed.code_words = captured.code_words;
                        replayed.code_map = captured.code_map;
                        analysis.add(header.as_ref(), &replayed);
                        if let Some(comparison) = comparison.as_mut() {
                            comparison.add_cross(&replayed);
                        }
                        if args.list {
                            let source = source_location(&replayed);
                            let (prologue_words, body_words, glue_words) = code_layout(&replayed);
                            println!(
                                "pid={} program={} unit={} rip={:#x} source={} guest={} ir={} blocks={} prologue_words={} body_words={} glue_words={} code_words={}",
                                header.as_ref().map_or(0, |header| header.process_id),
                                header
                                    .as_ref()
                                    .map(|header| String::from_utf8_lossy(&header.program))
                                    .unwrap_or_default(),
                                replayed.sequence,
                                replayed.request.guest_rip,
                                source,
                                replayed.metrics.guest_instructions,
                                replayed.metrics.ir_instructions,
                                replayed.metrics.ir_blocks,
                                prologue_words,
                                body_words,
                                glue_words,
                                replayed.code_words.len(),
                            );
                        }
                        total += 1;
                    }
                    if exact_comparison.is_some() {
                        exact_index += unit_blocks(&unit)?.len();
                    }
                }
            }
        }
    }
    if args.summary {
        analysis.print_totals();
    }
    analysis.print_largest(args.top);
    if let Some(comparison) = comparison {
        comparison.finish()?;
        println!(
            "compared {total} cross86 translation units; report={}",
            args.report.display()
        );
    } else if let Some(comparison) = exact_comparison {
        comparison.finish()?;
        println!(
            "compared {total} exact translation units; report={}",
            args.report.display()
        );
    } else {
        println!("replayed {total} translation units");
    }
    Ok(())
}

fn export_addresses(args: &Args, output: &Path) -> Result<(), String> {
    let mut addresses = BTreeMap::<u64, BTreeSet<(String, u64)>>::new();
    for path in &args.traces {
        let file = fs::File::open(path)
            .map_err(|error| format!("failed to open {}: {error}", path.display()))?;
        let mut reader = TraceReader::new(BufReader::new(file));
        while let Some(record) = reader
            .next_record()
            .map_err(|error| format!("{}: {error}", path.display()))?
        {
            let Record::Unit(unit) = record else {
                continue;
            };
            if !matches_unit(args, &unit) {
                continue;
            }
            let Some(source) = &unit.source else {
                continue;
            };
            let image = String::from_utf8_lossy(&source.image).into_owned();
            for mapping in &unit.code_map {
                let Some(delta) = mapping.guest_rip.checked_sub(unit.request.guest_rip) else {
                    continue;
                };
                addresses
                    .entry(mapping.guest_rip)
                    .or_default()
                    .insert((image.clone(), source.file_offset.saturating_add(delta)));
            }
        }
    }

    let file = fs::File::create(output)
        .map_err(|error| format!("failed to create {}: {error}", output.display()))?;
    let mut writer = io::BufWriter::new(file);
    writeln!(writer, "guest_rip\timage\tfile_offset")
        .map_err(|error| format!("failed to write {}: {error}", output.display()))?;
    let mut rows = 0_u64;
    for (guest_rip, locations) in addresses {
        for (image, file_offset) in locations {
            writeln!(
                writer,
                "{guest_rip:#x}\t{}\t{file_offset:#x}",
                image.replace(['\t', '\r', '\n'], " "),
            )
            .map_err(|error| format!("failed to write {}: {error}", output.display()))?;
            rows += 1;
        }
    }
    println!(
        "exported {rows} guest address mappings to {}",
        output.display()
    );
    Ok(())
}

fn export_corpus(args: &Args, root: &Path) -> Result<(), String> {
    if args.list
        || args.summary
        || args.top != 0
        || args.dump.is_some()
        || args.compare_fex.is_some()
        || args.compare_fex_exact.is_some()
        || args.allow_output_changes
    {
        return Err(
            "--export-corpus cannot be combined with replay or reporting options".to_owned(),
        );
    }
    for trace in &args.traces {
        if !trace.is_file() {
            return Err(format!("trace file does not exist: {}", trace.display()));
        }
    }

    let mut exporter = corpus::CorpusExporter::create(
        root,
        corpus::CorpusExportOptions {
            max_instructions: args.corpus_max_insts,
            variants: args.corpus_variants,
            allow_memory: args.corpus_memory,
            allow_control: args.corpus_control,
            require_memory: args.corpus_require_memory,
            require_control: args.corpus_require_control,
            seed: args.corpus_seed,
            limit: args.corpus_limit,
        },
    )?;
    for path in &args.traces {
        let file = fs::File::open(path)
            .map_err(|error| format!("failed to open {}: {error}", path.display()))?;
        let mut reader = TraceReader::new(BufReader::new(file));
        let mut header = None;
        loop {
            let Some(record) = reader
                .next_record()
                .map_err(|error| format!("{}: {error}", path.display()))?
            else {
                break;
            };
            match record {
                Record::Header(recorded) => header = Some(recorded),
                Record::Unit(unit) if matches_unit(args, &unit) => {
                    exporter.add(path, header.as_ref(), &unit)?;
                }
                Record::Unit(_) => {}
            }
        }
    }
    let stats = exporter.finish()?;
    println!(
        "exported {} requests from {} windows covering {} semantic features (units={}, duplicate_units={}, candidates={}, duplicate_windows={}, rejected={}, coverage_skipped={}, conflicting_units={}) to {}",
        stats.requests,
        stats.selected_windows,
        stats.semantic_features,
        stats.units,
        stats.duplicate_units,
        stats.candidate_windows,
        stats.duplicate_windows,
        stats.rejected_windows,
        stats.coverage_skipped_windows,
        stats.conflicting_units,
        root.display(),
    );
    Ok(())
}

fn export_fex_tests(args: &Args, output: &Path) -> Result<(), String> {
    if args.list
        || args.summary
        || args.top != 0
        || args.dump.is_some()
        || args.compare_fex.is_some()
        || args.compare_fex_exact.is_some()
        || args.allow_output_changes
        || args.export_corpus.is_some()
    {
        return Err(
            "--export-fex-tests cannot be combined with replay or reporting options".to_owned(),
        );
    }
    let mut exporter = fex::Exporter::create(output)?;
    for path in &args.traces {
        let file = fs::File::open(path)
            .map_err(|error| format!("failed to open {}: {error}", path.display()))?;
        let mut reader = TraceReader::new(BufReader::new(file));
        let mut header = None;
        while let Some(record) = reader
            .next_record()
            .map_err(|error| format!("{}: {error}", path.display()))?
        {
            match record {
                Record::Header(recorded) => header = Some(recorded),
                Record::Unit(unit) if matches_unit(args, &unit) => {
                    exporter.add(path, header.as_ref(), &unit)?;
                }
                Record::Unit(_) => {}
            }
        }
    }
    let stats = exporter.finish()?;
    println!(
        "exported {} of {} exact units to {} (conflicting_code={}, missing_entry={}, oversized_code={})",
        stats.tests,
        stats.units,
        output.display(),
        stats.conflicting_code,
        stats.missing_entry,
        stats.oversized_code,
    );
    Ok(())
}

fn parse_integer(value: &str) -> Result<u64, String> {
    value
        .strip_prefix("0x")
        .or_else(|| value.strip_prefix("0X"))
        .map_or_else(
            || {
                value
                    .parse()
                    .map_err(|error| format!("invalid integer: {error}"))
            },
            |digits| {
                u64::from_str_radix(digits, 16)
                    .map_err(|error| format!("invalid hexadecimal integer: {error}"))
            },
        )
}

fn matches_unit(args: &Args, unit: &Unit) -> bool {
    args.unit.is_none_or(|sequence| sequence == unit.sequence)
        && args
            .rip
            .is_none_or(|guest_rip| guest_rip == unit.request.guest_rip)
        && args.contains_rip.is_none_or(|guest_rip| {
            unit.code_map
                .iter()
                .any(|mapping| mapping.guest_rip == guest_rip)
        })
}

#[derive(Default)]
struct Analysis {
    units: Vec<UnitSize>,
    guest_instructions: u64,
    ir_instructions: u64,
    prologue_words: u64,
    body_words: u64,
    glue_words: u64,
    exits: u64,
}

impl Analysis {
    fn add(&mut self, header: Option<&TraceHeader>, unit: &Unit) {
        let (prologue_words, body_words, glue_words) = code_layout(unit);
        self.guest_instructions += u64::from(unit.metrics.guest_instructions);
        self.ir_instructions += u64::from(unit.metrics.ir_instructions);
        self.prologue_words += prologue_words;
        self.body_words += body_words;
        self.glue_words += glue_words;
        self.exits += u64::from(unit.metrics.exit_count);
        self.units.push(UnitSize {
            process_id: header.map_or(0, |header| header.process_id),
            program: header
                .map(|header| String::from_utf8_lossy(&header.program).into_owned())
                .unwrap_or_default(),
            sequence: unit.sequence,
            guest_rip: unit.request.guest_rip,
            guest_instructions: unit.metrics.guest_instructions,
            ir_instructions: unit.metrics.ir_instructions,
            prologue_words,
            body_words,
            glue_words,
        });
    }

    fn print_totals(&self) {
        let host_words = self.prologue_words + self.body_words + self.glue_words;
        println!(
            "summary units={} guest={} ir={} host_words={} prologue={} body={} glue={} exits={} ir/guest={:.3} host/guest={:.3}",
            self.units.len(),
            self.guest_instructions,
            self.ir_instructions,
            host_words,
            self.prologue_words,
            self.body_words,
            self.glue_words,
            self.exits,
            ratio(self.ir_instructions, self.guest_instructions),
            ratio(host_words, self.guest_instructions),
        );
    }

    fn print_largest(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        self.units.sort_unstable_by(|lhs, rhs| {
            rhs.body_words
                .cmp(&lhs.body_words)
                .then_with(|| rhs.host_words().cmp(&lhs.host_words()))
        });
        for unit in self.units.iter().take(count) {
            println!(
                "top pid={} program={} unit={} rip={:#x} guest={} ir={} prologue={} body={} glue={} body/guest={:.3}",
                unit.process_id,
                unit.program,
                unit.sequence,
                unit.guest_rip,
                unit.guest_instructions,
                unit.ir_instructions,
                unit.prologue_words,
                unit.body_words,
                unit.glue_words,
                ratio(unit.body_words, u64::from(unit.guest_instructions)),
            );
        }
    }
}

struct UnitSize {
    process_id: u32,
    program: String,
    sequence: u64,
    guest_rip: u64,
    guest_instructions: u16,
    ir_instructions: u32,
    prologue_words: u64,
    body_words: u64,
    glue_words: u64,
}

impl UnitSize {
    fn host_words(&self) -> u64 {
        self.prologue_words + self.body_words + self.glue_words
    }
}

fn code_layout(unit: &Unit) -> (u64, u64, u64) {
    let total = unit.code_words.len() as u64;
    let prologue = u64::from(unit.metrics.body_word_offset).min(total);
    let epilogue = u64::from(unit.metrics.epilogue_byte_offset / 4).clamp(prologue, total);
    (
        prologue,
        epilogue.saturating_sub(prologue),
        total.saturating_sub(epilogue),
    )
}

fn ratio(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

struct TraceReader<R> {
    input: R,
    frame: Vec<u8>,
}

impl<R: io::Read> TraceReader<R> {
    fn new(input: R) -> Self {
        Self {
            input,
            frame: Vec::new(),
        }
    }

    fn next_record(&mut self) -> Result<Option<Record>, String> {
        let mut header = [0_u8; FRAME_HEADER_BYTES];
        match self.input.read_exact(&mut header[..1]) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(error) => return Err(format!("failed to read trace header: {error}")),
        }
        self.input
            .read_exact(&mut header[1..])
            .map_err(|error| format!("failed to read trace header: {error}"))?;
        let frame_size = frame_size(&header).map_err(|error| error.to_string())?;
        self.frame.resize(frame_size, 0);
        self.frame[..FRAME_HEADER_BYTES].copy_from_slice(&header);
        self.input
            .read_exact(&mut self.frame[FRAME_HEADER_BYTES..])
            .map_err(|error| format!("failed to read trace payload: {error}"))?;

        let mut decoder = FrameDecoder::new(&self.frame);
        let record = decoder
            .next_record()
            .map_err(|error| error.to_string())?
            .ok_or_else(|| "trace frame contained no record".to_owned())?;
        if decoder
            .next_record()
            .map_err(|error| error.to_string())?
            .is_some()
        {
            return Err("trace frame contained multiple records".to_owned());
        }
        Ok(Some(record))
    }
}

fn replay_unit(
    path: &Path,
    header: Option<&TraceHeader>,
    unit: &Unit,
    dump: Option<&mut Dump>,
    allow_output_changes: bool,
    fuse_memory_across_instructions: bool,
    tso_mode: Option<TsoOverride>,
) -> Result<Captured, String> {
    let mut config = backend_config(unit.config)?;
    if let Some(tso_mode) = tso_mode {
        config.tso_mode = tso_mode.into();
    }
    if fuse_memory_across_instructions {
        config.semantics.precise_faults = false;
        config.experimental_codegen.cross_instruction_memory_fusion = true;
        config.tsc = TscClock::scaled_minimum(config.tsc.counter_hz, TscClock::DEFAULT_GUEST_HZ);
    }
    let observer = Arc::new(CaptureObserver::default());
    let backend = Aarch64Backend::new(
        HostFeatures::from_bits_retain(unit.config.host_features),
        config,
        dummy_code_heap_platform(),
    )
    .with_register_constraints(RegisterConstraints::from_masks(
        unit.config.reserved_gprs,
        unit.config.reserved_vectors,
    ))
    .with_compile_observer(observer.clone());
    let frontend = ReplayFrontend::new(unit.events.clone());
    let request = compile_request(unit.request)?;
    backend
        .compiler()
        .compile_in(
            request,
            &frontend,
            TranslationContext::new(unit.request.context),
        )
        .map_err(|error| {
            format!(
                "{} pid={} unit={} rip={:#x}: compile failed: {error}",
                path.display(),
                header.map_or(0, |header| header.process_id),
                unit.sequence,
                unit.request.guest_rip
            )
        })?;
    frontend.finish().map_err(|error| {
        format!(
            "{} pid={} unit={}: {error}",
            path.display(),
            header.map_or(0, |header| header.process_id),
            unit.sequence
        )
    })?;
    let captured = observer
        .captured
        .lock()
        .map_err(|_| "capture observer lock poisoned".to_owned())?
        .take()
        .ok_or_else(|| "compiler produced no observer record".to_owned())?;

    if !allow_output_changes && captured.ir != unit.ir {
        return Err(format!(
            "{} pid={} unit={} rip={:#x}: IR differs at byte {}",
            path.display(),
            header.map_or(0, |header| header.process_id),
            unit.sequence,
            unit.request.guest_rip,
            first_difference(&unit.ir, &captured.ir)
        ));
    }
    if !allow_output_changes && captured.metrics != unit.metrics {
        return Err(format!(
            "{} pid={} unit={} rip={:#x}: compile metrics differ: recorded={:?} replayed={:?}",
            path.display(),
            header.map_or(0, |header| header.process_id),
            unit.sequence,
            unit.request.guest_rip,
            unit.metrics,
            captured.metrics,
        ));
    }
    if !allow_output_changes && captured.code_words != unit.code_words {
        return Err(format!(
            "{} pid={} unit={} rip={:#x}: host code differs at word {}",
            path.display(),
            header.map_or(0, |header| header.process_id),
            unit.sequence,
            unit.request.guest_rip,
            first_difference(&unit.code_words, &captured.code_words)
        ));
    }
    if let Some(dump) = dump {
        dump.write_unit(path, header, unit, &captured)?;
    }
    Ok(captured)
}

fn backend_config(config: BackendConfig) -> Result<TranslationOptions, String> {
    Ok(TranslationOptions {
        tso_mode: match config.tso_mode {
            0 => TsoMode::Barriered,
            1 => TsoMode::AcqRel,
            2 => TsoMode::Relaxed,
            value => return Err(format!("invalid TSO mode {value}")),
        },
        // Traces record the effective mode after frontend hardware-TSO negotiation.
        use_hardware_tso: false,
        vector_tso_mode: match config.vector_tso_mode {
            0 => VectorTsoMode::Relaxed,
            1 => VectorTsoMode::MatchTso,
            value => return Err(format!("invalid vector TSO mode {value}")),
        },
        x87_precision: match config.x87_precision {
            0 => backend_aarch64::X87Precision::Extended,
            1 => backend_aarch64::X87Precision::Double,
            value => return Err(format!("invalid x87 precision {value}")),
        },
        pause_mode: match config.pause_mode {
            0 => PauseMode::Ignore,
            1 => PauseMode::Yield,
            2 => PauseMode::Wfi,
            3 => PauseMode::SevlWfe,
            value => return Err(format!("invalid pause mode {value}")),
        },
        tsc: TscClock {
            counter_hz: config.counter_hz,
            guest_hz: config.guest_hz,
            cpuid_denominator: config.cpuid_denominator,
            cpuid_numerator: config.cpuid_numerator,
            counter_to_guest: TscRatio {
                multiplier: config.counter_to_guest_multiplier,
                shift: config.counter_to_guest_shift,
            },
            guest_to_counter: TscRatio {
                multiplier: config.guest_to_counter_multiplier,
                shift: config.guest_to_counter_shift,
            },
            aux: config.tsc_aux,
        },
        strict_simd_alignment: config.strict_simd_alignment,
        runtime_capabilities: backend_aarch64::RuntimeCapabilities {
            callret_guard_pages: config.callret_guard_pages,
            interrupt_polling: config.interrupt_polling,
            ..backend_aarch64::RuntimeCapabilities::default()
        },
        guest_abi: backend_aarch64::GuestAbiOptions {
            software_interrupt: match config.software_interrupt_abi {
                0 => SoftwareInterruptAbi::Linux,
                1 => SoftwareInterruptAbi::Windows,
                value => return Err(format!("invalid software interrupt ABI {value}")),
            },
            string_faults: StringFaultSemantics::Architectural,
        },
        experimental_codegen: backend_aarch64::ExperimentalCodegenOptions {
            cross_instruction_memory_fusion: config.fuse_memory_across_instructions,
        },
        semantics: backend_aarch64::SemanticPolicy {
            precise_faults: config.precise_faults,
            x87_exceptions: backend_aarch64::X87ExceptionMode::Precise,
            ..backend_aarch64::SemanticPolicy::default()
        },
    })
}

fn compile_request(request: translation_trace::CompileRequest) -> Result<CompileRequest, String> {
    let guest_mode = match request.guest_mode {
        32 => GuestMode::X86,
        64 => GuestMode::X86_64,
        value => return Err(format!("invalid guest mode {value}")),
    };
    Ok(CompileRequest {
        guest_rip: request.guest_rip,
        instruction_limit: request.instruction_limit,
        block_limit: request.block_limit,
        guest_mode,
        single_instruction: request.single_instruction,
        record_source_map: request.record_source_map,
        code_validation: if request.code_validation {
            runtime::compile::CodeValidation::Entry
        } else {
            runtime::compile::CodeValidation::None
        },
    })
}

fn first_difference<T: PartialEq>(expected: &[T], actual: &[T]) -> usize {
    expected
        .iter()
        .zip(actual)
        .position(|(expected, actual)| expected != actual)
        .unwrap_or_else(|| expected.len().min(actual.len()))
}

enum Dump {
    Stdout,
    File(fs::File),
}

impl Dump {
    fn write_unit(
        &mut self,
        path: &Path,
        trace_header: Option<&TraceHeader>,
        unit: &Unit,
        captured: &Captured,
    ) -> Result<(), String> {
        let ir = &captured.ir;
        let code_words = &captured.code_words;
        let source = source_location(unit);
        let header = format!(
            "@@ file={} pid={} program={} unit={} rip={:#x} source={} mode={} instruction_limit={} block_limit={}\n-- ir --\n",
            path.display(),
            trace_header.map_or(0, |header| header.process_id),
            trace_header
                .map(|header| String::from_utf8_lossy(&header.program))
                .unwrap_or_default(),
            unit.sequence,
            unit.request.guest_rip,
            source,
            unit.request.guest_mode,
            unit.request.instruction_limit,
            unit.request.block_limit,
        );
        let mut body = Vec::with_capacity(ir.len().saturating_add(code_words.len() * 20));
        body.extend_from_slice(ir);
        if !ir.ends_with(b"\n") {
            body.push(b'\n');
        }
        body.extend_from_slice(b"-- code map --\n");
        for mapping in &captured.code_map {
            writeln!(
                body,
                "{:#018x}: {:08x}",
                mapping.guest_rip, mapping.host_word
            )
            .map_err(|error| format!("failed to format code map: {error}"))?;
        }
        body.extend_from_slice(b"-- code --\n");
        for (offset, word) in code_words.iter().enumerate() {
            writeln!(body, "{offset:08x}: {word:08x}")
                .map_err(|error| format!("failed to format code: {error}"))?;
        }
        body.extend_from_slice(b"@@ end\n");

        match self {
            Self::Stdout => {
                let stdout = io::stdout();
                write_dump(&mut stdout.lock(), &header, &body)
            }
            Self::File(output) => write_dump(output, &header, &body),
        }
    }
}

fn source_location(unit: &Unit) -> String {
    unit.source.as_ref().map_or_else(
        || "-".to_owned(),
        |source| {
            format!(
                "{}+{:#x}",
                String::from_utf8_lossy(&source.image),
                source.file_offset
            )
        },
    )
}

fn write_dump(output: &mut dyn io::Write, header: &str, body: &[u8]) -> Result<(), String> {
    output
        .write_all(header.as_bytes())
        .and_then(|()| output.write_all(body))
        .map_err(|error| format!("failed to write replay dump: {error}"))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_queries_consume_recorded_answers_and_accept_older_traces() {
        let frontend = ReplayFrontend::new(vec![
            FrontendEvent::ReuseTranslation {
                guest_rip: 0x1000,
                reusable: false,
            },
            FrontendEvent::ReuseTranslation {
                guest_rip: 0x1001,
                reusable: true,
            },
        ]);
        assert!(!frontend.reuse_translation_at(0x1000));
        assert!(frontend.reuse_translation_at(0x1001));
        assert!(frontend.finish().is_ok());
        let older = ReplayFrontend::new(Vec::new());
        assert!(!older.reuse_translation_at(0x1000));
        assert!(older.finish().is_ok());
        let mismatch = ReplayFrontend::new(vec![FrontendEvent::ReuseTranslation {
            guest_rip: 0x1000,
            reusable: true,
        }]);
        assert!(!mismatch.reuse_translation_at(0x1001));
        assert!(mismatch.finish().is_err());
    }

    fn unit() -> Unit {
        let mut unit = Unit::default();
        unit.sequence = 7;
        unit.request.guest_rip = 0x1000;
        unit.code_map = vec![
            translation_trace::CodeMapping {
                guest_rip: 0x1000,
                host_word: 0,
            },
            translation_trace::CodeMapping {
                guest_rip: 0x1010,
                host_word: 4,
            },
        ];
        unit
    }

    #[test]
    fn dump_uses_recompiled_code_offsets() {
        let captured = Captured {
            ir: b"test IR\n".to_vec(),
            code_words: vec![0xd503201f; 3],
            code_map: vec![CodeMapping {
                guest_rip: 0x1010,
                host_word: 2,
            }],
            metrics: UnitMetrics::default(),
            atomic_fallback_offset: None,
            literal_pool_offset: None,
        };
        let path =
            std::env::temp_dir().join(format!("cross86-code-map-{}.txt", std::process::id()));
        let mut dump = Dump::File(fs::File::create(&path).unwrap());
        dump.write_unit(Path::new("input.trace"), None, &unit(), &captured)
            .unwrap();
        drop(dump);
        let contents = fs::read_to_string(&path).unwrap();
        fs::remove_file(path).unwrap();
        assert!(contents.contains("0x0000000000001010: 00000002\n"));
        assert!(!contents.contains("0x0000000000001010: 00000004\n"));
        assert!(contents.contains("00000002: d503201f\n"));
    }

    #[test]
    fn distinguishes_entry_and_source_map_rip_filters() {
        let entry = Args::try_parse_from(["translation-replay", "trace.bin", "--rip", "0x1000"])
            .expect("entry filter");
        let internal = Args::try_parse_from([
            "translation-replay",
            "trace.bin",
            "--contains-rip",
            "0x1010",
        ])
        .expect("source-map filter");
        let internal_as_entry =
            Args::try_parse_from(["translation-replay", "trace.bin", "--rip", "0x1010"])
                .expect("internal entry filter");

        assert!(matches_unit(&entry, &unit()));
        assert!(matches_unit(&internal, &unit()));
        assert!(!matches_unit(&internal_as_entry, &unit()));
    }
}
