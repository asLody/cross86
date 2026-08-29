use alloc::ffi::CString;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::sync::atomic::{AtomicU64, Ordering};

use backend_aarch64::{CompileObserver, CompileRecord};
use runtime::compile::CompileOutput;
use runtime::frontend::GuestMode;
use runtime::sync::SpinMutex;
use runtime::telemetry::Cross86Telemetry;
use translation_trace::{
    BackendConfig, CodeMapping, CompileRequest as TraceRequest, FrameEncoder, SourceLocationRef,
    TraceHeader, UnitMetrics, UnitRef,
};

use crate::LinuxProcess;
use crate::hostcalls;

#[derive(Debug)]
struct CompilerObserver {
    process: LinuxProcess,
    dump: bool,
    stats: bool,
    map: bool,
    map_fd: Option<i32>,
    trace_path: Option<Vec<u8>>,
    trace_fd: Option<i32>,
    trace_encoder: SpinMutex<FrameEncoder>,
    trace_sequence: AtomicU64,
    output: SpinMutex<()>,
    units: AtomicU64,
    guest_instructions: AtomicU64,
    ir_instructions: AtomicU64,
    ir_blocks: AtomicU64,
    runtime_entries: AtomicU64,
    retained_ir: AtomicU64,
    host_words: AtomicU64,
    prologue_words: AtomicU64,
    body_words: AtomicU64,
    glue_words: AtomicU64,
    exits: AtomicU64,
    recoveries: AtomicU64,
    recovery_bytes: AtomicU64,
    fault_bytes: AtomicU64,
    tso_patch_bytes: AtomicU64,
    statepoint_bytes: AtomicU64,
    recovery_value_bytes: AtomicU64,
    flag_recipe_bytes: AtomicU64,
    recovery_immediate_bytes: AtomicU64,
    source_map_bytes: AtomicU64,
    cross_block_uses: AtomicU64,
    decode: AtomicU64,
    lift: AtomicU64,
    lift_detail: [AtomicU64; 7],
    lift_finish_detail: [AtomicU64; 6],
    optimize: AtomicU64,
    codegen: AtomicU64,
    schedule: AtomicU64,
    allocation: AtomicU64,
    emission: AtomicU64,
    abi: AtomicU64,
}

pub(crate) fn new(
    process: LinuxProcess,
    dump: bool,
    stats: bool,
    map: bool,
    trace_path: Option<Vec<u8>>,
) -> Arc<dyn CompileObserver> {
    if stats {
        Cross86Telemetry.set_enabled(true);
    }
    let map_fd = if map {
        let path = perf_map_path();
        let _ = hostcalls::unlinkat(crate::abi::AT_FDCWD, &path, 0);
        hostcalls::open(&path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0o600).ok()
    } else {
        None
    };
    let trace_fd = trace_path.as_deref().and_then(open_trace);
    let observer = Arc::new(CompilerObserver {
        process,
        dump,
        stats,
        map,
        map_fd,
        trace_path,
        trace_fd,
        trace_encoder: SpinMutex::new(FrameEncoder::new()),
        trace_sequence: AtomicU64::new(0),
        output: SpinMutex::new(()),
        units: AtomicU64::new(0),
        guest_instructions: AtomicU64::new(0),
        ir_instructions: AtomicU64::new(0),
        ir_blocks: AtomicU64::new(0),
        runtime_entries: AtomicU64::new(0),
        retained_ir: AtomicU64::new(0),
        host_words: AtomicU64::new(0),
        prologue_words: AtomicU64::new(0),
        body_words: AtomicU64::new(0),
        glue_words: AtomicU64::new(0),
        exits: AtomicU64::new(0),
        recoveries: AtomicU64::new(0),
        recovery_bytes: AtomicU64::new(0),
        fault_bytes: AtomicU64::new(0),
        tso_patch_bytes: AtomicU64::new(0),
        statepoint_bytes: AtomicU64::new(0),
        recovery_value_bytes: AtomicU64::new(0),
        flag_recipe_bytes: AtomicU64::new(0),
        recovery_immediate_bytes: AtomicU64::new(0),
        source_map_bytes: AtomicU64::new(0),
        cross_block_uses: AtomicU64::new(0),
        decode: AtomicU64::new(0),
        lift: AtomicU64::new(0),
        lift_detail: core::array::from_fn(|_| AtomicU64::new(0)),
        lift_finish_detail: core::array::from_fn(|_| AtomicU64::new(0)),
        optimize: AtomicU64::new(0),
        codegen: AtomicU64::new(0),
        schedule: AtomicU64::new(0),
        allocation: AtomicU64::new(0),
        emission: AtomicU64::new(0),
        abi: AtomicU64::new(0),
    });
    observer.write_trace_header();
    observer
}

impl CompileObserver for CompilerObserver {
    fn wants_input(&self) -> bool {
        self.trace_fd.is_some()
    }

    fn wants_timing(&self) -> bool {
        self.stats
    }

    fn recreate_for_process(&self) -> Option<Arc<dyn CompileObserver>> {
        Some(new(
            self.process.clone(),
            self.dump,
            self.stats,
            self.map,
            self.trace_path.clone(),
        ))
    }

    fn compiled(&self, record: CompileRecord<'_>) {
        if let Some(timing) = record.timing {
            let units = self.units.fetch_add(1, Ordering::Relaxed) + 1;
            self.guest_instructions.fetch_add(
                u64::from(record.output.instruction_count),
                Ordering::Relaxed,
            );
            self.ir_instructions
                .fetch_add(record.ir.instruction_count() as u64, Ordering::Relaxed);
            self.ir_blocks
                .fetch_add(record.ir.blocks().count() as u64, Ordering::Relaxed);
            self.runtime_entries
                .fetch_add(record.ir.cfg_roots().count() as u64, Ordering::Relaxed);
            self.retained_ir
                .fetch_add(timing.retained_ir, Ordering::Relaxed);
            self.host_words
                .fetch_add(record.output.code_words().len() as u64, Ordering::Relaxed);
            let body = record.output.body_word_offset() as usize;
            let epilogue = record.output.epilogue_offset() as usize / 4;
            let total = record.output.code_words().len();
            self.prologue_words
                .fetch_add(body as u64, Ordering::Relaxed);
            self.body_words
                .fetch_add(epilogue.saturating_sub(body) as u64, Ordering::Relaxed);
            self.glue_words
                .fetch_add(total.saturating_sub(epilogue) as u64, Ordering::Relaxed);
            self.exits
                .fetch_add(u64::from(record.output.exit_count()), Ordering::Relaxed);
            self.recoveries.fetch_add(
                record
                    .ir
                    .instructions()
                    .filter(|(inst, _)| record.ir.recovery_flags(*inst).is_some())
                    .count() as u64,
                Ordering::Relaxed,
            );
            let metadata = record.output.recovery_metadata_size();
            self.recovery_bytes.fetch_add(
                u64::try_from(metadata.total()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            self.fault_bytes.fetch_add(
                u64::try_from(metadata.faults).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            self.tso_patch_bytes.fetch_add(
                u64::try_from(metadata.tso_patches).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            self.statepoint_bytes.fetch_add(
                u64::try_from(metadata.statepoints).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            self.recovery_value_bytes.fetch_add(
                u64::try_from(metadata.values).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            self.flag_recipe_bytes.fetch_add(
                u64::try_from(metadata.flag_recipes).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            self.recovery_immediate_bytes.fetch_add(
                u64::try_from(metadata.immediates).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            self.source_map_bytes.fetch_add(
                u64::try_from(record.output.source_map_bytes()).unwrap_or(u64::MAX),
                Ordering::Relaxed,
            );
            self.cross_block_uses
                .fetch_add(record.cross_block_uses, Ordering::Relaxed);
            self.decode.fetch_add(timing.decode, Ordering::Relaxed);
            self.lift.fetch_add(timing.lift, Ordering::Relaxed);
            for (total, ticks) in self.lift_detail.iter().zip(timing.lift_detail) {
                total.fetch_add(ticks, Ordering::Relaxed);
            }
            for (total, ticks) in self
                .lift_finish_detail
                .iter()
                .zip(timing.lift_finish_detail)
            {
                total.fetch_add(ticks, Ordering::Relaxed);
            }
            self.optimize.fetch_add(timing.optimize, Ordering::Relaxed);
            self.codegen.fetch_add(timing.codegen, Ordering::Relaxed);
            self.schedule.fetch_add(timing.schedule, Ordering::Relaxed);
            self.allocation
                .fetch_add(timing.allocation, Ordering::Relaxed);
            self.emission.fetch_add(timing.emission, Ordering::Relaxed);
            self.abi.fetch_add(timing.abi, Ordering::Relaxed);
            if units.is_multiple_of(250) {
                self.write_stats();
            }
        }
        if self.dump {
            self.dump(&record);
        }
        if self.trace_fd.is_some() {
            self.trace(&record);
        }
    }

    fn published(&self, output: &backend_aarch64::Aarch64CompileOutput, entry_addr: u64) {
        if !self.map {
            return;
        }
        self.write_perf_map(output, entry_addr);
    }
}

impl CompilerObserver {
    fn write_trace_header(&self) {
        let Some(fd) = self.trace_fd else {
            return;
        };
        let mut encoder = self.trace_encoder.lock();
        let Ok(frame) = encoder.header(&TraceHeader {
            process_id: hostcalls::getpid() as u32,
            program: self.process.program_path().unwrap_or_default().into_bytes(),
        }) else {
            return;
        };
        let _ = hostcalls::write_all(fd, frame);
    }

    fn trace(&self, record: &CompileRecord<'_>) {
        let Some(fd) = self.trace_fd else {
            return;
        };
        let Some(events) = record.input else {
            return;
        };
        let options = record.translation_options;
        let constraints = record.register_constraints;
        let ir = format!("{}", record.ir.display_with_ids());
        let request = record.request;
        let mode = match request.guest_mode {
            GuestMode::X86 => 32,
            GuestMode::X86_64 => 64,
        };
        let source = self
            .process
            .regions()
            .into_iter()
            .find(|region| {
                region.guest_start <= request.guest_rip && request.guest_rip < region.guest_end
            })
            .and_then(|region| {
                let image = match region.name.as_deref() {
                    Some(name) if name.starts_with("main[") => self.process.program_path()?,
                    Some(name) if name.starts_with("interp[") => self.process.interpreter()?.path,
                    Some(_) => region.name?,
                    None => return None,
                };
                let file_offset = region
                    .file_offset
                    .saturating_add(request.guest_rip - region.guest_start);
                Some((image, file_offset))
            });
        let code_map = record
            .output
            .source_map()
            .iter()
            .map(|entry| CodeMapping {
                guest_rip: entry.guest_ip(),
                host_word: entry.word_offset(),
            })
            .collect::<Vec<_>>();
        let mut encoder = self.trace_encoder.lock();
        let unit = UnitRef {
            sequence: self.trace_sequence.fetch_add(1, Ordering::Relaxed),
            config: BackendConfig {
                host_features: record.host_features.bits(),
                reserved_gprs: constraints.gpr_mask(),
                reserved_vectors: constraints.vector_mask(),
                tso_mode: options.tso_mode as u8,
                vector_tso_mode: options.vector_tso_mode as u8,
                fp_accuracy: options.fp_accuracy as u8,
                x87_precision: options.x87_precision as u8,
                pause_mode: options.pause_mode as u8,
                fixed_tsc: false,
                strict_simd_alignment: options.strict_simd_alignment,
                precise_faults: options.semantics.precise_faults,
                fuse_memory_across_instructions: options
                    .experimental_codegen
                    .cross_instruction_memory_fusion,
                callret_guard_pages: options.runtime_capabilities.callret_guard_pages,
                interrupt_polling: options.runtime_capabilities.interrupt_polling,
                software_interrupt_abi: options.guest_abi.software_interrupt as u8,
                counter_hz: options.tsc.counter_hz,
                guest_hz: options.tsc.guest_hz,
                cpuid_denominator: options.tsc.cpuid_denominator,
                cpuid_numerator: options.tsc.cpuid_numerator,
                counter_to_guest_multiplier: options.tsc.counter_to_guest.multiplier,
                counter_to_guest_shift: options.tsc.counter_to_guest.shift,
                guest_to_counter_multiplier: options.tsc.guest_to_counter.multiplier,
                guest_to_counter_shift: options.tsc.guest_to_counter.shift,
                tsc_aux: options.tsc.aux,
            },
            request: TraceRequest {
                guest_rip: request.guest_rip,
                instruction_limit: request.instruction_limit,
                block_limit: request.block_limit,
                guest_mode: mode,
                single_instruction: request.single_instruction,
                record_source_map: request.record_source_map,
                code_validation: request.code_validation == runtime::compile::CodeValidation::Entry,
                context: record.context.value(),
            },
            source: source
                .as_ref()
                .map(|(image, file_offset)| SourceLocationRef {
                    image: image.as_bytes(),
                    file_offset: *file_offset,
                }),
            metrics: UnitMetrics {
                guest_instructions: record.output.instruction_count,
                ir_instructions: u32::try_from(record.ir.instruction_count()).unwrap_or(u32::MAX),
                ir_blocks: u16::try_from(record.ir.blocks().count()).unwrap_or(u16::MAX),
                body_word_offset: record.output.body_word_offset(),
                epilogue_byte_offset: record.output.epilogue_offset(),
                exit_count: record.output.exit_count(),
            },
            code_map: &code_map,
            events,
            ir: ir.as_bytes(),
            code_words: record.output.code_words(),
        };
        let Ok(frame) = encoder.unit_ref(unit) else {
            return;
        };
        let _ = hostcalls::write_all(fd, frame);
    }

    fn write_perf_map(&self, output: &backend_aarch64::Aarch64CompileOutput, entry_addr: u64) {
        let mut text = String::new();
        let body = u64::from(output.body_word_offset()).saturating_mul(4);
        let epilogue = u64::from(output.epilogue_offset());
        let end = u64::try_from(output.code_words().len())
            .unwrap_or(u64::MAX)
            .saturating_mul(4);
        if body != 0 {
            let _ = writeln!(
                text,
                "{entry_addr:x} {body:x} cross86_prologue_{:x}",
                output.guest_start(),
            );
        }
        let sources = output.source_map();
        for (index, source) in sources.iter().enumerate() {
            let start_offset = u64::from(source.word_offset()).saturating_mul(4);
            let end_offset = sources.get(index + 1).map_or(epilogue, |next| {
                u64::from(next.word_offset()).saturating_mul(4)
            });
            let start_offset = start_offset.max(body);
            let end_offset = end_offset.min(epilogue);
            if end_offset <= start_offset {
                continue;
            }
            let start = entry_addr.saturating_add(start_offset);
            let _ = writeln!(
                text,
                "{start:x} {:x} guest_{:x}",
                end_offset - start_offset,
                source.guest_ip(),
            );
        }
        if text.is_empty() {
            let start = entry_addr.saturating_add(body);
            let end = entry_addr.saturating_add(epilogue);
            if end <= start {
                return;
            }
            let _ = writeln!(
                text,
                "{start:x} {:x} guest_{:x}_{:x}",
                end - start,
                output.guest_start(),
                output.guest_end(),
            );
        }
        if epilogue < end {
            let _ = writeln!(
                text,
                "{:x} {:x} cross86_glue_{:x}",
                entry_addr.saturating_add(epilogue),
                end - epilogue,
                output.guest_start(),
            );
        }
        let _guard = self.output.lock();
        let Some(fd) = self.map_fd else {
            return;
        };
        let _ = hostcalls::write_all(fd, text.as_bytes());
    }

    fn write_stats(&self) {
        let mut text = String::new();
        let program = self.process.program_path().unwrap_or_default();
        let _ = writeln!(
            text,
            "cross86 compile stats: pid={} program={program} units={} guest_instructions={} ir_instructions={} ir_blocks={} runtime_entries={} retained_ir={} host_words={} prologue_words={} body_words={} glue_words={} exits={} recoveries={} recovery_bytes={} fault_bytes={} tso_patch_bytes={} statepoint_bytes={} recovery_value_bytes={} flag_recipe_bytes={} recovery_immediate_bytes={} source_map_bytes={} cross_block_uses={} decode={} lift={} lift_input={} lift_cfg={} lift_setup={} lift_body={} lift_dataflow={} lift_recovery={} lift_finish={} finish_checks={} edge_resolution={} edge_arguments={} finish_homes={} finish_recycle={} finish_pack={} optimize={} codegen={} layout={} allocation={} emission={} abi={}",
            hostcalls::getpid(),
            self.units.load(Ordering::Relaxed),
            self.guest_instructions.load(Ordering::Relaxed),
            self.ir_instructions.load(Ordering::Relaxed),
            self.ir_blocks.load(Ordering::Relaxed),
            self.runtime_entries.load(Ordering::Relaxed),
            self.retained_ir.load(Ordering::Relaxed),
            self.host_words.load(Ordering::Relaxed),
            self.prologue_words.load(Ordering::Relaxed),
            self.body_words.load(Ordering::Relaxed),
            self.glue_words.load(Ordering::Relaxed),
            self.exits.load(Ordering::Relaxed),
            self.recoveries.load(Ordering::Relaxed),
            self.recovery_bytes.load(Ordering::Relaxed),
            self.fault_bytes.load(Ordering::Relaxed),
            self.tso_patch_bytes.load(Ordering::Relaxed),
            self.statepoint_bytes.load(Ordering::Relaxed),
            self.recovery_value_bytes.load(Ordering::Relaxed),
            self.flag_recipe_bytes.load(Ordering::Relaxed),
            self.recovery_immediate_bytes.load(Ordering::Relaxed),
            self.source_map_bytes.load(Ordering::Relaxed),
            self.cross_block_uses.load(Ordering::Relaxed),
            self.decode.load(Ordering::Relaxed),
            self.lift.load(Ordering::Relaxed),
            self.lift_detail[0].load(Ordering::Relaxed),
            self.lift_detail[1].load(Ordering::Relaxed),
            self.lift_detail[2].load(Ordering::Relaxed),
            self.lift_detail[3].load(Ordering::Relaxed),
            self.lift_detail[4].load(Ordering::Relaxed),
            self.lift_detail[5].load(Ordering::Relaxed),
            self.lift_detail[6].load(Ordering::Relaxed),
            self.lift_finish_detail[0].load(Ordering::Relaxed),
            self.lift_finish_detail[1].load(Ordering::Relaxed),
            self.lift_finish_detail[2].load(Ordering::Relaxed),
            self.lift_finish_detail[3].load(Ordering::Relaxed),
            self.lift_finish_detail[4].load(Ordering::Relaxed),
            self.lift_finish_detail[5].load(Ordering::Relaxed),
            self.optimize.load(Ordering::Relaxed),
            self.codegen.load(Ordering::Relaxed),
            self.schedule.load(Ordering::Relaxed),
            self.allocation.load(Ordering::Relaxed),
            self.emission.load(Ordering::Relaxed),
            self.abi.load(Ordering::Relaxed),
        );
        let _ = writeln!(
            text,
            "cross86 cache stats: lookups={} hits={} leases={} unavailable={} range_rejections={} source_mismatches={} decode_failures={} image_hits={} image_scans={} image_unavailable={} image_bytes_hashed={}",
            Cross86Telemetry
                .artifact_lookup_attempts
                .load(Ordering::Relaxed),
            Cross86Telemetry.artifact_hits.load(Ordering::Relaxed),
            Cross86Telemetry.artifact_leases.load(Ordering::Relaxed),
            Cross86Telemetry
                .artifact_unavailable
                .load(Ordering::Relaxed),
            Cross86Telemetry
                .artifact_range_rejections
                .load(Ordering::Relaxed),
            Cross86Telemetry
                .artifact_source_mismatches
                .load(Ordering::Relaxed),
            Cross86Telemetry
                .artifact_decode_failures
                .load(Ordering::Relaxed),
            Cross86Telemetry
                .artifact_image_cache_hits
                .load(Ordering::Relaxed),
            Cross86Telemetry
                .artifact_image_scans
                .load(Ordering::Relaxed),
            Cross86Telemetry
                .artifact_image_unavailable
                .load(Ordering::Relaxed),
            Cross86Telemetry
                .artifact_image_bytes_hashed
                .load(Ordering::Relaxed),
        );
        let _ = hostcalls::write_all(2, text.as_bytes());
    }

    fn dump(&self, record: &CompileRecord<'_>) {
        let mut text = String::new();
        let output = record.output;
        let _ = writeln!(
            text,
            "@@ cross86-compile rip={:#018x} guest_start={:#018x} guest_end={:#018x} instructions={} blocks={} entrypoints={} body_word={} epilogue_byte={}",
            record.request.guest_rip,
            output.guest_start,
            output.guest_end,
            output.instruction_count,
            record.ir.blocks().count(),
            output.entrypoints().len(),
            output.body_word_offset(),
            output.epilogue_offset(),
        );
        if let Some(region) = self.process.regions().into_iter().find(|region| {
            region.guest_start <= record.request.guest_rip
                && record.request.guest_rip < region.guest_end
        }) {
            let file_offset = region
                .file_offset
                .saturating_add(record.request.guest_rip - region.guest_start);
            let _ = writeln!(
                text,
                "mapping_start={:#018x} file_offset={:#018x} path={}",
                region.guest_start,
                file_offset,
                region.name.as_deref().unwrap_or("[anonymous]"),
            );
        }
        let _ = writeln!(
            text,
            "-- ir --\n{}-- source-map --",
            record.ir.display_with_ids()
        );
        for entry in output.source_map() {
            let _ = writeln!(
                text,
                "guest={:#018x} host_word={}",
                entry.guest_ip(),
                entry.word_offset(),
            );
        }
        let _ = writeln!(text, "-- statepoints --");
        for point in output.statepoints() {
            let _ = writeln!(
                text,
                "guest={:#018x} host_word={} flags={:?}",
                point.guest_ip(),
                point.word_offset(),
                point.flags(output.flag_recipes()),
            );
        }
        let _ = writeln!(text, "-- code --");
        for (offset, word) in output.code_words().iter().enumerate() {
            let _ = writeln!(text, "{offset:08x}: {word:08x}");
        }
        let _ = writeln!(text, "@@ end-cross86-compile\n");

        let _guard = self.output.lock();
        let _ = hostcalls::write_all(2, text.as_bytes());
    }
}

fn perf_map_path() -> CString {
    CString::new(format!("/tmp/perf-{}.map", hostcalls::getpid()))
        .unwrap_or_else(|_| unreachable!("perf map path contains no NUL bytes"))
}

fn open_trace(prefix: &[u8]) -> Option<i32> {
    let mut path = prefix.to_vec();
    path.extend_from_slice(format!(".{}", hostcalls::getpid()).as_bytes());
    let path = CString::new(path).ok()?;
    let _ = hostcalls::unlinkat(crate::abi::AT_FDCWD, &path, 0);
    hostcalls::open(&path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0o600).ok()
}

const O_WRONLY: i32 = 0o1;
const O_CREAT: i32 = 0o100;
const O_APPEND: i32 = 0o2000;
const O_CLOEXEC: i32 = 0o2_000_000;

impl Drop for CompilerObserver {
    fn drop(&mut self) {
        if self.stats {
            self.write_stats();
        }
        if let Some(fd) = self.map_fd {
            hostcalls::close_quietly(fd);
        }
        if let Some(fd) = self.trace_fd {
            hostcalls::close_quietly(fd);
        }
    }
}
