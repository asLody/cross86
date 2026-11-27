use crate::config::{HostFeatures, RegisterConstraints, TranslationOptions};
use crate::exception::ExceptionTable;
use crate::link::LinkIndex;
use aarch64_codegen::BufferPool;
use alloc::vec::Vec;
use runtime::code::CodeHeapPlatform;
use runtime::sync::{SpinMutex, SpinMutexGuard};

const COMPILATION_BUFFER_COUNT: usize = 12;

#[derive(Debug, Default)]
pub(crate) struct CompilationBuffers {
    pub(crate) codegen: BufferPool,
    pub(crate) ir: aarch64_ir::BufferPool,
    pub(crate) decode_window: Vec<u8>,
    pub(crate) decoded_instructions: Vec<iced_x86::Instruction>,
    pub(crate) decoded_code: Vec<u8>,
    pub(crate) instruction_memory_orders: Vec<aarch64_ir::MemoryOrder>,
    pub(crate) instruction_ips: Vec<u64>,
    pub(crate) instruction_order_overrides: Vec<runtime::compile::MemoryOrderOverride>,
}

#[derive(Debug)]
pub(crate) struct BackendContext {
    host_features: HostFeatures,
    translation_options: TranslationOptions,
    register_constraints: RegisterConstraints,
    host_page_size: u64,
    links: LinkIndex,
    exceptions: ExceptionTable,
    /// A compilation owns one complete buffer set from decode through IR
    /// recycling. Parallel compilations use separate sets instead of losing
    /// reuse whenever one global pool is busy.
    compilation_buffers: [SpinMutex<CompilationBuffers>; COMPILATION_BUFFER_COUNT],
    pub(crate) tail_templates: SpinMutex<crate::compile::TailCompileCache>,
}

impl BackendContext {
    pub(crate) fn compilation_buffers(&self) -> Option<SpinMutexGuard<'_, CompilationBuffers>> {
        self.compilation_buffers
            .iter()
            .find_map(SpinMutex::try_lock)
    }

    #[allow(unsafe_code)]
    pub(crate) fn recycle_output(&self, output: crate::compile::output::Aarch64CompileOutput) {
        let mut code = output.code_words;
        let reusable_len = output.code_storage.reusable_len(&code, code.capacity());
        if reusable_len > code.len() {
            unsafe { code.set_len(reusable_len) };
        }
        if let Some(buffers) = self.compilation_buffers() {
            buffers.codegen.recycle_code(code);
            buffers.codegen.recycle_metadata(
                output.faults,
                output.statepoints,
                output.recovery_values,
                output.flag_recipes,
                output.recovery_immediates,
                output.source_map.into_entries(),
            );
        }
    }

    pub(crate) fn new(
        host_features: HostFeatures,
        translation_options: TranslationOptions,
        code_heap_platform: CodeHeapPlatform,
    ) -> Self {
        let host_page_size = u64::try_from((code_heap_platform.page_size)())
            .ok()
            .filter(|size| size.is_power_of_two())
            .unwrap_or(4096);
        let in_place_unaligned_tso = host_features.contains(HostFeatures::LSE2)
            && !translation_options.semantics.precise_faults;
        Self {
            host_features,
            translation_options,
            register_constraints: RegisterConstraints::NONE,
            host_page_size,
            links: LinkIndex::new(code_heap_platform),
            compilation_buffers: core::array::from_fn(|_| {
                SpinMutex::new(CompilationBuffers::default())
            }),
            tail_templates: SpinMutex::new(crate::compile::TailCompileCache::default()),
            exceptions: ExceptionTable::new(code_heap_platform, in_place_unaligned_tso),
        }
    }

    #[inline]
    pub(crate) const fn host_features(&self) -> HostFeatures {
        self.host_features
    }

    #[inline]
    pub(crate) const fn translation_options(&self) -> TranslationOptions {
        self.translation_options
    }

    #[inline]
    pub(crate) const fn register_constraints(&self) -> RegisterConstraints {
        self.register_constraints
    }

    #[inline]
    pub(crate) const fn host_page_size(&self) -> u64 {
        self.host_page_size
    }

    pub(crate) fn set_register_constraints(&mut self, constraints: RegisterConstraints) {
        self.register_constraints = constraints;
    }

    #[inline]
    pub(crate) const fn exceptions(&self) -> &ExceptionTable {
        &self.exceptions
    }

    #[inline]
    pub(crate) const fn links(&self) -> &LinkIndex {
        &self.links
    }
}
