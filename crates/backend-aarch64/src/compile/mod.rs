mod abi;
pub(crate) mod atomic;
mod bindings;
mod decode;
pub(crate) mod output;
mod return_templates;
pub(crate) mod split;
pub(crate) mod tso;

use aarch64_codegen::{CompileConfig, CounterScale};
use aarch64_ir::SuperBlock;
use runtime::artifact_cache::{ArtifactMetrics, ArtifactRequirements};
use runtime::compile::{CodeSource, CodeValidation, CompileRequest, TranslationContext};

use crate::config::{TsoMode, VectorTsoMode};
use crate::context::{BackendContext, CompilationBuffers};
use crate::shared::error::BackendError;

use self::abi::RuntimeAbi;
pub(crate) use self::abi::RuntimeStubs;
use self::bindings::ContextBindings;
use self::decode::{DecodedSuperBlock, decode_into};
use self::output::{Aarch64CompileOutput, Aarch64CompileTemplate};
pub(crate) use self::return_templates::TailCompileCache;
use self::return_templates::{
    MAX_CODE_BYTES as TAIL_TEMPLATE_BYTES, MAX_INSTRUCTIONS as TAIL_TEMPLATE_INSTRUCTIONS,
    TailCompileKey,
};
use crate::api::{CompileObserver, CompileRecord, CompileTiming};

pub(crate) const X87_REDUCED_PRECISION_CONTEXT: u64 = 1;
pub(crate) const PRIVATE_MEMORY_CONTEXT: u64 = 1 << 1;

pub struct BlockCompiler<'ctx> {
    context: &'ctx BackendContext,
    observer: Option<&'ctx dyn CompileObserver>,
}

impl<'ctx> BlockCompiler<'ctx> {
    #[inline]
    pub(crate) const fn new(
        context: &'ctx BackendContext,
        observer: Option<&'ctx dyn CompileObserver>,
    ) -> Self {
        Self { context, observer }
    }

    pub fn compile(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
    ) -> Result<Aarch64CompileOutput, BackendError> {
        self.compile_in(request, source, TranslationContext::BASELINE)
    }

    pub fn compile_in(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
        context: TranslationContext,
    ) -> Result<Aarch64CompileOutput, BackendError> {
        self.compile_with_address_mode(request, source, context, AddressMode::Compact)
    }

    pub fn compile_cacheable_in(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
        context: TranslationContext,
        requirements: ArtifactRequirements,
    ) -> Result<Aarch64CompileOutput, BackendError> {
        self.compile_with_address_mode(
            request,
            source,
            context,
            AddressMode::Adaptive(requirements),
        )
    }

    fn compile_with_address_mode(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
        context: TranslationContext,
        address_mode: AddressMode,
    ) -> Result<Aarch64CompileOutput, BackendError> {
        let timed = self
            .observer
            .is_some_and(|observer| observer.wants_timing());
        let started = read_counter(timed);
        let mut borrowed = self.context.compilation_buffers();
        let mut private;
        let buffers = match borrowed.as_deref_mut() {
            Some(buffers) => buffers,
            None => {
                private = CompilationBuffers::default();
                &mut private
            }
        };
        let mut decoded = self.decode(request, source, buffers)?;
        let decoded_at = read_counter(timed);
        let tail_key = if address_mode == AddressMode::Compact
            && self.observer.is_none()
            && request.instruction_limit <= TAIL_TEMPLATE_INSTRUCTIONS as u16
            && request.block_limit <= 2
            && !request.single_instruction
            && request.code_validation == CodeValidation::None
        {
            decoded.short_return_range().and_then(|range| {
                let code_len = usize::try_from(range.end.checked_sub(range.start)?).ok()?;
                if code_len == 0 || code_len > TAIL_TEMPLATE_BYTES {
                    return None;
                }
                let mut code = [0; TAIL_TEMPLATE_BYTES];
                if let Some(recorded) = decoded.recorded_block_bytes() {
                    code[..code_len].copy_from_slice(recorded);
                } else {
                    source.read_code(range.start, &mut code[..code_len]).ok()?;
                }
                decoded.fill_memory_orders(
                    source,
                    self.memory_order(context),
                    self.vector_memory_order(context),
                    self.volatile_memory_order(),
                    &mut buffers.instruction_memory_orders,
                    &mut buffers.instruction_ips,
                    &mut buffers.instruction_order_overrides,
                );
                TailCompileKey::new(
                    request,
                    context,
                    &code[..code_len],
                    &buffers.instruction_memory_orders,
                )
            })
        } else {
            None
        };
        let cached_output = tail_key
            .and_then(|key| key.image(request.guest_rip).map(|image| (key, image)))
            .and_then(|(key, image)| self.context.tail_templates.lock().instantiate(key, image));
        if let Some(mut output) = cached_output {
            if source.retain_source_version() {
                output.code_version = decoded.code_version();
            }
            recycle_decoded(decoded, buffers);
            return Ok(output);
        }
        let address_mode = if tail_key.is_some() {
            AddressMode::Template
        } else {
            address_mode
        };
        let (mut ir, lift_timing) = match self.lift_with_pruning(
            request,
            &mut decoded,
            source,
            context,
            buffers,
            timed,
        ) {
            Ok(result) => result,
            Err(error) => {
                recycle_decoded(decoded, buffers);
                return Err(error);
            }
        };
        let lifted_at = read_counter(timed);
        let result = (|| {
            if address_mode == AddressMode::Compact {
                aarch64_ir::reuse_guest_addresses(&mut ir);
            }
            aarch64_ir::optimize_pooled_with_apflg(
                &mut ir,
                &buffers.ir,
                self.context.translation_options().semantics.precise_faults,
                self.context.host_features().contains(
                    crate::HostFeatures::APPLE_APFLG
                        | crate::HostFeatures::FLAGM
                        | crate::HostFeatures::FLAGM2,
                ),
            );
            if let Some(mirror_base) = self
                .context
                .translation_options()
                .runtime_capabilities
                .kuser_shared_data_mirror
            {
                aarch64_ir::redirect_kuser_shared_data(&mut ir, mirror_base);
            }
            let optimized_at = read_counter(timed);
            let guard = self.entry_guard(request, &decoded)?;
            let guard_words = guard.as_ref().map_or(0, self::abi::EntryGuard::word_count);
            let eager_tso = match address_mode {
                AddressMode::Adaptive(requirements) => !requirements.lazy_tso_stubs,
                AddressMode::Relocatable => true,
                AddressMode::Compact | AddressMode::Template => false,
            };
            let compile_config = self
                .codegen_config(guard_words, timed, context)
                .with_eager_tso_fallbacks(eager_tso)
                .with_guest_address_slots(address_mode.records_body_addresses());
            let code = aarch64_codegen::compile_with(
                &ir,
                &ContextBindings,
                compile_config,
                &buffers.codegen,
            )
            .map_err(|error| BackendError::Codegen {
                rip: request.guest_rip,
                error,
            })?;
            let codegen_timing = code.timing().unwrap_or_default();
            let codegen_at = read_counter(timed);
            let address_mode = address_mode.resolve(ArtifactMetrics {
                code_words: code.words().len(),
                guest_instructions: u16::try_from(decoded.instruction_count()).unwrap_or(u16::MAX),
                entrypoints: decoded.entrypoint_count(),
            });
            let has_x87_window = ir.instructions().any(|(_, inst)| {
                matches!(
                    inst.opcode(),
                    aarch64_ir::Opcode::X87WindowGuard | aarch64_ir::Opcode::X87CommitMeta
                )
            });
            let mut output = RuntimeAbi::lower(
                code,
                request,
                &decoded,
                guard,
                self.context
                    .translation_options()
                    .runtime_capabilities
                    .callret_guard_pages,
                source,
                address_mode,
                has_x87_window,
            )?;
            if output.code_version.is_none() && source.retain_source_version() {
                output.code_version = decoded.code_version();
            }
            let lowered_at = read_counter(timed);
            Ok((output, optimized_at, codegen_at, codegen_timing, lowered_at))
        })();
        if let Ok((output, optimized_at, codegen_at, codegen_timing, lowered_at)) = &result
            && (tail_key.is_some() || self.observer.is_some()) {
                self.finish_compiled_side_effects(
                    tail_key,
                    request,
                    context,
                    &ir,
                    output,
                    timed,
                    started,
                    decoded_at,
                    lifted_at,
                    lift_timing,
                    *optimized_at,
                    *codegen_at,
                    codegen_timing.schedule,
                    codegen_timing.allocation,
                    codegen_timing.emission,
                    codegen_timing.retained_instructions,
                    *lowered_at,
                );
            }
        ir.recycle(&buffers.ir);
        recycle_decoded(decoded, buffers);
        result.map(|(output, ..)| output)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn finish_compiled_side_effects(
        &self,
        tail_key: Option<TailCompileKey>,
        request: CompileRequest,
        context: TranslationContext,
        ir: &SuperBlock,
        output: &Aarch64CompileOutput,
        timed: bool,
        started: u64,
        decoded_at: u64,
        lifted_at: u64,
        lift_timing: x86_lifter::LiftTiming,
        optimized_at: u64,
        codegen_at: u64,
        schedule: u64,
        allocation: u64,
        emission: u64,
        retained_ir: u64,
        lowered_at: u64,
    ) {
        if let Some(key) = tail_key
            && let Some(image) = key.image(request.guest_rip)
            && let Ok(template) = Aarch64CompileTemplate::new(output, image)
        {
            self.context.tail_templates.lock().insert(key, template);
        }
        if let Some(observer) = self.observer {
            observer.compiled(CompileRecord {
                request,
                context,
                host_features: self.context.host_features(),
                translation_options: self.context.translation_options(),
                register_constraints: self.context.register_constraints(),
                ir,
                output,
                timing: timed.then(|| CompileTiming {
                    decode: decoded_at.wrapping_sub(started),
                    lift: lifted_at.wrapping_sub(decoded_at),
                    lift_detail: [
                        lift_timing.input,
                        lift_timing.cfg,
                        lift_timing.setup,
                        lift_timing.body,
                        lift_timing.finish,
                    ],
                    optimize: optimized_at.wrapping_sub(lifted_at),
                    codegen: codegen_at.wrapping_sub(optimized_at),
                    schedule,
                    allocation,
                    emission,
                    retained_ir,
                    abi: lowered_at.wrapping_sub(codegen_at),
                }),
            });
        }
    }

    /// Lifts one production decode window without optimizing or emitting it.
    ///
    /// Compiler-facing tools use this to inspect the exact IR consumed by the
    /// backend without maintaining a second decode path.
    pub fn lift(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
    ) -> Result<SuperBlock, BackendError> {
        let mut borrowed = self.context.compilation_buffers();
        let mut private;
        let buffers = match borrowed.as_deref_mut() {
            Some(buffers) => buffers,
            None => {
                private = CompilationBuffers::default();
                &mut private
            }
        };
        let mut decoded = self.decode(request, source, buffers)?;
        let ir = self
            .lift_with_pruning(
                request,
                &mut decoded,
                source,
                TranslationContext::BASELINE,
                buffers,
                false,
            )
            .map(|(ir, _)| ir);
        recycle_decoded(decoded, buffers);
        ir
    }

    fn decode(
        &self,
        request: CompileRequest,
        source: &dyn CodeSource,
        buffers: &mut CompilationBuffers,
    ) -> Result<DecodedSuperBlock, BackendError> {
        let abi = self
            .context
            .translation_options()
            .guest_abi
            .software_interrupt;
        decode_into(
            request,
            self.context.host_features(),
            match abi {
                crate::SoftwareInterruptAbi::Linux => x86_lifter::SoftwareInterruptAbi::Linux,
                crate::SoftwareInterruptAbi::Windows => x86_lifter::SoftwareInterruptAbi::Windows,
            },
            source,
            &mut buffers.decode_window,
            &mut buffers.decoded_instructions,
            &mut buffers.decoded_code,
        )
    }

    fn lift_decoded(
        &self,
        request: CompileRequest,
        decoded: &DecodedSuperBlock,
        source: &dyn CodeSource,
        context: TranslationContext,
        buffers: &mut CompilationBuffers,
        timed: bool,
    ) -> Result<(SuperBlock, x86_lifter::LiftTiming), BackendError> {
        decoded.fill_memory_orders(
            source,
            self.memory_order(context),
            self.vector_memory_order(context),
            self.volatile_memory_order(),
            &mut buffers.instruction_memory_orders,
            &mut buffers.instruction_ips,
            &mut buffers.instruction_order_overrides,
        );
        let inlined_calls = decoded.lift_inlined_calls(&buffers.instruction_memory_orders);
        let blocks = decoded.lift_blocks(&buffers.instruction_memory_orders, &inlined_calls);
        let options = self.context.translation_options();
        let dynamic_x87 = options.x87_precision == crate::X87Precision::Extended
            && !options.semantics.precise_faults;
        let reduced_x87 = dynamic_x87 && (context.value() & X87_REDUCED_PRECISION_CONTEXT != 0);
        let x87_fast_stack = (options.x87_precision == crate::X87Precision::Double || reduced_x87)
            && !options.semantics.precise_faults
            && !options.semantics.x87_exceptions.tracks_status();
        let x87_fast_stack_ext80 = options.x87_precision == crate::X87Precision::Extended
            && !reduced_x87
            && !options.semantics.precise_faults
            && !options.semantics.x87_exceptions.tracks_status();
        x86_lifter::lift_pooled_timed(
            guest_mode(request.guest_mode),
            x86_lifter::LiftOptions {
                memory_order: self.memory_order(context),
                relax_stack_memory: options.semantics.relaxes_stack_memory(),
                processor_id: options.tsc.aux,
                precise_faults: options.semantics.precise_faults,
                reproduce_imul_parity: options.semantics.reproduce_imul_parity,
                deliver_pending_x87_exceptions: options.semantics.x87_exceptions.delivers_pending(),
                strict_simd_alignment: options.strict_simd_alignment,
                interrupt_polling: options.runtime_capabilities.interrupt_polling,
                software_interrupt_abi: decoded.software_interrupt_abi,
                x87_precision_guard: dynamic_x87.then_some(!reduced_x87),
                x87_fast_stack,
                x87_fast_stack_ext80,
                hardware_apflg: self.context.host_features().contains(
                    crate::HostFeatures::APPLE_APFLG
                        | crate::HostFeatures::FLAGM
                        | crate::HostFeatures::FLAGM2,
                ),
            },
            blocks.as_slice(),
            &buffers.ir,
            timed.then_some(read_host_counter as fn() -> u64),
        )
        .map_err(|error| {
            let code_start = error.ip().unwrap_or(request.guest_rip).saturating_sub(16);
            let mut code = [0_u8; 32];
            let code_len = if source.read_code(code_start, &mut code).is_ok() {
                code.len() as u8
            } else {
                0
            };
            BackendError::Lift {
                rip: request.guest_rip,
                error,
                code_start,
                code,
                code_len,
            }
        })
    }

    fn lift_with_pruning(
        &self,
        request: CompileRequest,
        decoded: &mut DecodedSuperBlock,
        source: &dyn CodeSource,
        context: TranslationContext,
        buffers: &mut CompilationBuffers,
        timed: bool,
    ) -> Result<(SuperBlock, x86_lifter::LiftTiming), BackendError> {
        loop {
            match self.lift_decoded(request, decoded, source, context, buffers, timed) {
                Ok(lifted) => return Ok(lifted),
                Err(error) if remove_failed_lift_block(decoded, &error) => {}
                Err(error) => return Err(error),
            }
        }
    }

    fn entry_guard(
        &self,
        request: CompileRequest,
        decoded: &DecodedSuperBlock,
    ) -> Result<Option<self::abi::EntryGuard>, BackendError> {
        if request.code_validation != CodeValidation::Entry {
            return Ok(None);
        }
        let version = decoded
            .code_version()
            .ok_or(BackendError::InvalidCodeVersion)?;
        RuntimeAbi::entry_guard(version).map(Some)
    }

    fn codegen_config(
        &self,
        guard_words: usize,
        timed: bool,
        context: TranslationContext,
    ) -> CompileConfig {
        let options = self.context.translation_options();
        let x87_precision = if options.x87_precision == crate::X87Precision::Extended
            && !options.semantics.precise_faults
            && (context.value() & X87_REDUCED_PRECISION_CONTEXT != 0)
        {
            crate::X87Precision::Double
        } else {
            options.x87_precision
        };
        let mut features = self.context.host_features();
        if options.use_hardware_tso {
            features |= crate::HostFeatures::HARDWARE_TSO;
        }
        RuntimeAbi::compile_config(
            features,
            x87_precision,
            options.runtime_capabilities.interrupt_polling,
            options.runtime_capabilities.callret_guard_pages,
            options.guest_abi.string_faults,
            self.context.register_constraints(),
        )
        .with_host_page_size(self.context.host_page_size())
        .with_cross_instruction_memory_fusion(
            options.experimental_codegen.cross_instruction_memory_fusion
                && !options.semantics.precise_faults,
        )
        .with_precise_fault_flags(options.semantics.precise_faults)
        .with_simd_denormal_exceptions(options.simd_denormal_exceptions)
        .with_dynamic_unaligned_tso_patches(
            options.runtime_capabilities.dynamic_unaligned_tso_patches,
        )
        .with_x87_exception_status(options.semantics.x87_exceptions.tracks_status())
        .with_block_entry_words(1)
        .with_prologue_words(RuntimeAbi::prologue_words)
        .with_prologue_extra_words(guard_words)
        .with_counter_scale(self.counter_scale())
        .with_deadline_scale(self.deadline_scale())
        // Async host signals can interrupt any translated instruction. Keep
        // the compact PC map available even without a diagnostic observer.
        .with_source_map(true)
        .with_timer(timed.then_some(read_host_counter as fn() -> u64))
    }

    #[inline]
    fn memory_order(&self, context: TranslationContext) -> aarch64_ir::MemoryOrder {
        match self.context.translation_options().tso_mode {
            TsoMode::Barriered => aarch64_ir::MemoryOrder::Barriered,
            TsoMode::AcqRel if context.value() & PRIVATE_MEMORY_CONTEXT != 0 => {
                aarch64_ir::MemoryOrder::Relaxed
            }
            TsoMode::AcqRel => aarch64_ir::MemoryOrder::AcqRel,
            TsoMode::Relaxed => aarch64_ir::MemoryOrder::Relaxed,
        }
    }

    #[inline]
    fn vector_memory_order(&self, context: TranslationContext) -> aarch64_ir::MemoryOrder {
        match self.context.translation_options().vector_tso_mode {
            VectorTsoMode::MatchTso => self.memory_order(context),
            VectorTsoMode::Relaxed => aarch64_ir::MemoryOrder::Relaxed,
        }
    }

    #[inline]
    fn volatile_memory_order(&self) -> aarch64_ir::MemoryOrder {
        let options = self.context.translation_options();
        match (options.tso_mode, options.use_hardware_tso) {
            (TsoMode::Relaxed, true) => aarch64_ir::MemoryOrder::Relaxed,
            (TsoMode::Barriered, _) => aarch64_ir::MemoryOrder::Barriered,
            (TsoMode::AcqRel | TsoMode::Relaxed, _) => aarch64_ir::MemoryOrder::AcqRel,
        }
    }

    #[inline]
    fn counter_scale(&self) -> CounterScale {
        let scale = self.context.translation_options().tsc.counter_to_guest;
        CounterScale::new(scale.multiplier, scale.shift)
    }

    #[inline]
    fn deadline_scale(&self) -> CounterScale {
        let scale = self.context.translation_options().tsc.guest_to_counter;
        CounterScale::new(scale.multiplier, scale.shift)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum AddressMode {
    Compact,
    Template,
    Relocatable,
    Adaptive(ArtifactRequirements),
}

impl AddressMode {
    fn resolve(self, metrics: ArtifactMetrics) -> Self {
        match self {
            Self::Adaptive(requirements) if requirements.accepts(metrics) => Self::Relocatable,
            Self::Adaptive(_) => Self::Compact,
            mode => mode,
        }
    }

    const fn records_body_addresses(self) -> bool {
        !matches!(self, Self::Compact)
    }
}

fn remove_failed_lift_block(decoded: &mut DecodedSuperBlock, error: &BackendError) -> bool {
    let BackendError::Lift { error, .. } = error else {
        return false;
    };
    error
        .ip()
        .is_some_and(|guest_rip| decoded.remove_failed_block(guest_rip))
}

fn recycle_decoded(decoded: DecodedSuperBlock, buffers: &mut CompilationBuffers) {
    let (mut instructions, mut code) = decoded.into_buffers();
    instructions.clear();
    code.clear();
    buffers.decoded_instructions = instructions;
    buffers.decoded_code = code;
}

#[inline]
fn read_counter(enabled: bool) -> u64 {
    if !enabled {
        return 0;
    }
    read_host_counter()
}

#[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
#[inline]
fn read_host_counter() -> u64 {
    let value;
    unsafe {
        core::arch::asm!(
            "mrs {value}, cntvct_el0",
            value = out(reg) value,
            options(nomem, nostack, preserves_flags),
        );
    }
    value
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "arm64ec")))]
#[inline]
const fn read_host_counter() -> u64 {
    0
}

fn guest_mode(mode: runtime::frontend::GuestMode) -> aarch64_ir::GuestMode {
    match mode {
        runtime::frontend::GuestMode::X86_64 => aarch64_ir::GuestMode::X86_64,
        runtime::frontend::GuestMode::X86 => aarch64_ir::GuestMode::X86,
    }
}

#[cfg(test)]
mod tests;
