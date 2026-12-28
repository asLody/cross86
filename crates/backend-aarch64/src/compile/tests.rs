use alloc::{boxed::Box, sync::Arc, vec, vec::Vec};
use core::num::NonZeroU64;
use core::sync::atomic::{AtomicUsize, Ordering};

use aarch64_asm::enc;
use aarch64_codegen::{CompiledFaultKind, CompiledFlags};
use aarch64_ir::{
    FlagArithmetic, IntegerSize, MemoryOffset, Opcode, StateSlot, VectorElementMemory,
};
use runtime::code::{
    BlockBudget, EntrypointAccess, MappedCode, MappedCodeOwner, MappedCodeOwnership,
};
use runtime::compile::{
    CodeImage, CodeImageId, CodeValidation, CompileOutput, CompileRequest, MemoryOrderOverride,
    TranslationContext,
};
use runtime::compile::{CodeSource, Compiler};
use runtime::context::{GuestContext, GuestContextLayout};
use runtime::execution::Backend;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
use runtime::execution::{ExitTag, encode_host_exit};
use runtime::frontend::GuestMode;
use runtime::memory::{ExecutableRange, FrontendMemoryError};

use crate::RegisterConstraints;
use crate::shared::abi::JIT_ABI;
use crate::{
    Aarch64Backend, HostFeatures, MachineState, TranslationOptions, TsoMode, X87Precision,
};

use super::tso::TsoPatch;

struct Code<'a> {
    rip: u64,
    bytes: &'a [u8],
}

struct OrderedCode<'a> {
    code: Code<'a>,
    queries: &'a AtomicUsize,
    order: Option<MemoryOrderOverride>,
}

#[derive(Debug)]
struct TestMappedCode {
    words: Box<[u32]>,
}

unsafe impl MappedCodeOwner for TestMappedCode {
    fn base(&self) -> NonZeroU64 {
        NonZeroU64::new(self.words.as_ptr() as u64)
            .unwrap_or_else(|| unreachable!("heap address is non-zero"))
    }

    fn len(&self) -> usize {
        core::mem::size_of_val(self.words.as_ref())
    }
}

impl CodeSource for Code<'_> {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let end = self.rip + self.bytes.len() as u64;
        if (self.rip..end).contains(&guest_rip) {
            Ok(ExecutableRange {
                start: self.rip,
                end,
            })
        } else {
            Err(FrontendMemoryError::Unmapped)
        }
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        let start = guest_rip
            .checked_sub(self.rip)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(FrontendMemoryError::Fault)?;
        let source = self
            .bytes
            .get(start..start.saturating_add(dst.len()))
            .ok_or(FrontendMemoryError::Fault)?;
        dst.copy_from_slice(source);
        Ok(())
    }
}

impl CodeSource for OrderedCode<'_> {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        self.code.query_executable_range(guest_rip)
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        self.code.read_code(guest_rip, dst)
    }

    fn has_memory_order_overrides(&self) -> bool {
        self.order.is_some()
    }

    fn memory_order_override(&self, _guest_rip: u64) -> MemoryOrderOverride {
        self.queries.fetch_add(1, Ordering::Relaxed);
        self.order
            .expect("sources without overrides must not be queried")
    }
}

pub(super) fn compile_for_split_test(bytes: &[u8]) -> super::output::Aarch64CompileOutput {
    compile(bytes)
}

fn compile(bytes: &[u8]) -> super::output::Aarch64CompileOutput {
    compile_request(bytes, CompileRequest::new(0x1000))
}

fn compile_precise(bytes: &[u8]) -> super::output::Aarch64CompileOutput {
    compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        precise_options(),
    )
}

fn precise_options() -> TranslationOptions {
    TranslationOptions {
        semantics: crate::SemanticPolicy::precise(),
        ..TranslationOptions::default()
    }
}

fn compile_multiblock(bytes: &[u8]) -> super::output::Aarch64CompileOutput {
    compile_request(
        bytes,
        CompileRequest::new(0x1000).with_budget(BlockBudget {
            instruction_limit: BlockBudget::DEFAULT.instruction_limit,
            block_limit: u16::MAX,
        }),
    )
}

fn compile_request(bytes: &[u8], request: CompileRequest) -> super::output::Aarch64CompileOutput {
    compile_with(
        bytes,
        request,
        HostFeatures::empty(),
        TranslationOptions::default(),
    )
}

fn compile_precise_fault_flags(bytes: &[u8]) -> super::output::Aarch64CompileOutput {
    let mut options = TranslationOptions::default();
    options.semantics.precise_faults = true;
    compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options,
    )
}

#[test]
fn vector_memory_policy_respects_explicit_instruction_ordering() {
    use crate::VectorTsoMode;
    use aarch64_ir::MemoryOrder;

    let operations: &[&[u8]] = &[
        &[0x0f, 0x10, 0x07],       // movups xmm0,[rdi]
        &[0xf3, 0x0f, 0x10, 0x07], // movss xmm0,[rdi]
        &[0x66, 0x0f, 0x6e, 0x07], // movd xmm0,[rdi]
        &[0x66, 0x0f, 0x7e, 0x07], // movd [rdi],xmm0
        &[0x0f, 0x6f, 0x07],       // movq mm0,[rdi]
    ];
    for operation in operations {
        let mut bytes = operation.to_vec();
        bytes.extend_from_slice(&[
            0x48, 0x8b, 0x06, // mov rax,[rsi]
            0xf3, 0x48, 0x0f, 0xb8,
            0x02, // popcnt rax,[rdx]; its SIMD helper is not a vector access
            0xc3,
        ]);
        for mode in [VectorTsoMode::MatchTso, VectorTsoMode::Relaxed] {
            for order in [
                None,
                Some(MemoryOrderOverride::Inherit),
                Some(MemoryOrderOverride::Ordered),
                Some(MemoryOrderOverride::Relaxed),
            ] {
                let queries = AtomicUsize::new(0);
                let backend = Aarch64Backend::new(
                    HostFeatures::REQUIRED,
                    TranslationOptions {
                        vector_tso_mode: mode,
                        ..TranslationOptions::default()
                    },
                    runtime::platform::native_platform(),
                );
                let output = backend
                    .compiler()
                    .compile(
                        CompileRequest::new(0x1000),
                        &OrderedCode {
                            code: Code {
                                rip: 0x1000,
                                bytes: &bytes,
                            },
                            queries: &queries,
                            order,
                        },
                    )
                    .unwrap();
                let (vector, scalar) = match order {
                    Some(MemoryOrderOverride::Ordered) => {
                        (MemoryOrder::AcqRel, MemoryOrder::AcqRel)
                    }
                    Some(MemoryOrderOverride::Relaxed) => {
                        (MemoryOrder::Relaxed, MemoryOrder::Relaxed)
                    }
                    _ => (
                        if mode == VectorTsoMode::Relaxed {
                            MemoryOrder::Relaxed
                        } else {
                            MemoryOrder::AcqRel
                        },
                        MemoryOrder::AcqRel,
                    ),
                };
                for (rip, expected) in [
                    (0x1000, vector),
                    (0x1000 + operation.len() as u64, scalar),
                    (0x1003 + operation.len() as u64, scalar),
                ] {
                    let actual = output
                        .faults
                        .iter()
                        .find_map(|fault| {
                            (fault.guest_ip() == rip).then(|| fault.memory()).flatten()
                        })
                        .unwrap()
                        .1
                        .order();
                    assert_eq!(
                        actual, expected,
                        "operation={operation:x?} mode={mode:?} override={order:?}"
                    );
                }
                assert_eq!(
                    queries.load(Ordering::Relaxed),
                    if order.is_some() { 4 } else { 0 }
                );
            }
        }
    }
}

#[test]
fn private_memory_has_a_distinct_translation_for_each_x87_mode() {
    use aarch64_ir::MemoryOrder;
    let backend = Aarch64Backend::new(
        HostFeatures::REQUIRED | HostFeatures::RCPC,
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let bytes = [
        0x48, 0x8b, 0x06, // mov rax, [rsi]
        0x0f, 0x11, 0x07, // movups [rdi], xmm0
        0xc3,
    ];
    let mut domains = Vec::new();
    for fcw in [0x037f, 0x027f] {
        for private in [true, false] {
            let mut ctx = GuestContext::default();
            ctx.fp_control = fcw;
            ctx.backend.private_memory = private;
            let context = backend.context(&ctx);
            assert!(!domains.contains(&context));
            domains.push(context);
            for order in [None, Some(MemoryOrderOverride::Ordered)] {
                let output = backend
                    .compiler()
                    .compile_in(
                        CompileRequest::new(0x1000),
                        &OrderedCode {
                            code: Code {
                                rip: 0x1000,
                                bytes: &bytes,
                            },
                            queries: &AtomicUsize::new(0),
                            order,
                        },
                        context,
                    )
                    .unwrap_or_else(|error| panic!("compile: {error}"));
                let expected = if private && order.is_none() {
                    MemoryOrder::Relaxed
                } else {
                    MemoryOrder::AcqRel
                };
                for rip in [0x1000, 0x1003] {
                    let access = output
                        .faults
                        .iter()
                        .find_map(|f| (f.guest_ip() == rip).then(|| f.memory()).flatten());
                    assert_eq!(access.map(|(_, a)| a.order()), Some(expected));
                }
            }
        }
    }
}

#[test]
fn ordered_large_frame_offset_uses_one_sub_immediate() {
    for features in [
        HostFeatures::empty(),
        HostFeatures::RCPC,
        HostFeatures::RCPC | HostFeatures::RCPC2 | HostFeatures::AVOID_LDAPUR,
    ] {
        for (bytes, store) in [
            (&[0x48, 0x8b, 0x85, 0xd0, 0xfd, 0xff, 0xff][..], false),
            (&[0x48, 0x89, 0x85, 0xd0, 0xfd, 0xff, 0xff][..], true),
        ] {
            let output = compile_with(
                bytes,
                CompileRequest::new(0x1000),
                features,
                TranslationOptions::default(),
            );
            let opcode = if store && features.contains(HostFeatures::RCPC2) {
                enc::stlur(3, 0, 0, 0)
            } else if store {
                enc::stlr(3, 0, 0)
            } else if features.contains(HostFeatures::RCPC) {
                enc::ldapr(3, 0, 0)
            } else {
                enc::ldar(3, 0, 0)
            };
            let words = output.code_words();
            let (index, word) = words
                .iter()
                .enumerate()
                .find(|(_, word)| **word & !0x3ff == opcode)
                .unwrap_or_else(|| panic!("features={features:?} store={store} code={words:08x?}"));
            let address = (word >> 5) & 31;
            let sub = words[index - 1];
            assert_eq!(
                sub & !(31 << 5),
                enc::sub_imm(1, address, 0, 0x230, 0),
                "features={features:?} store={store} code={words:08x?}"
            );
            assert_eq!(
                output.faults[0].memory().unwrap().1.order(),
                aarch64_ir::MemoryOrder::AcqRel
            );
            for patch in &output.tso_patches {
                assert!(patch.is_valid(words, output.epilogue_offset));
            }
        }
    }
}

#[test]
fn cpu_tuning_avoids_unscaled_acquire_loads_but_keeps_release_stores() {
    let bytes = [
        0x48, 0x8b, 0x47, 0x08, // mov rax,[rdi+8]
        0x48, 0x89, 0x46, 0x08, // mov [rsi+8],rax
        0xc3,
    ];
    let operands = 0x3ff | (0x1ff << 12);
    let load = enc::ldapur(3, 0, 0, 0) & !operands;
    let store = enc::stlur(3, 0, 0, 0) & !operands;
    for avoid in [false, true] {
        let mut features = HostFeatures::RCPC | HostFeatures::RCPC2;
        features.set(HostFeatures::AVOID_LDAPUR, avoid);
        let output = compile_with(
            &bytes,
            CompileRequest::new(0x1000),
            features,
            TranslationOptions::default(),
        );
        let words = output.code_words();
        assert_eq!(words.iter().any(|word| word & !operands == load), !avoid);
        assert!(words.iter().any(|word| word & !operands == store));
        if avoid {
            assert!(
                words
                    .iter()
                    .any(|word| word & !0x3ff == enc::ldapr(3, 0, 0))
            );
        }
    }
}

fn performance_with_memory_fusion() -> TranslationOptions {
    performance_with_memory_fusion_enabled(true)
}

fn performance_with_memory_fusion_enabled(enabled: bool) -> TranslationOptions {
    TranslationOptions {
        tso_mode: TsoMode::Relaxed,
        experimental_codegen: crate::ExperimentalCodegenOptions {
            cross_instruction_memory_fusion: enabled,
        },
        semantics: crate::SemanticPolicy::performance(),
        ..TranslationOptions::default()
    }
}

fn compile_with(
    bytes: &[u8],
    request: CompileRequest,
    features: HostFeatures,
    options: TranslationOptions,
) -> super::output::Aarch64CompileOutput {
    let rip = 0x1000;
    let backend = Aarch64Backend::new(features, options, runtime::platform::native_platform());
    backend
        .compiler()
        .compile(request, &Code { rip, bytes })
        .unwrap_or_else(|error| panic!("production compilation failed: {error}"))
}

fn compile_cacheable(bytes: &[u8]) -> super::output::Aarch64CompileOutput {
    compile_cacheable_with_requirements(bytes, runtime::artifact_cache::ArtifactRequirements::ALL)
}

fn compile_cacheable_with_requirements(
    bytes: &[u8],
    requirements: runtime::artifact_cache::ArtifactRequirements,
) -> super::output::Aarch64CompileOutput {
    let rip = 0x1000;
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    backend
        .compiler()
        .compile_cacheable_in(
            CompileRequest::new(rip),
            &Code { rip, bytes },
            TranslationContext::BASELINE,
            requirements,
        )
        .unwrap_or_else(|error| panic!("cacheable compilation failed: {error}"))
}

#[test]
fn adaptive_cache_keeps_short_single_entry_code_compact() {
    let requirements = runtime::artifact_cache::ArtifactRequirements {
        minimum_code_words: 64,
        retain_multiple_entries: true,
        lazy_tso_stubs: false,
    };
    let output = compile_cacheable_with_requirements(&[0xb8, 1, 0, 0, 0, 0xc3], requirements);
    let image = CodeImage::new(CodeImageId::new([0x33; CodeImageId::LEN]), 0x1000, 0x2000)
        .unwrap_or_else(|| panic!("valid test image rejected"));

    assert!(!output.cache_exportable());
    assert!(output.cache_artifact(image).is_err());
}

#[test]
fn adaptive_cache_exports_large_units() {
    let requirements = runtime::artifact_cache::ArtifactRequirements {
        minimum_code_words: 64,
        retain_multiple_entries: true,
        lazy_tso_stubs: false,
    };
    let mut bytes = vec![0x90; 65];
    bytes.push(0xc3);
    let output = compile_cacheable_with_requirements(&bytes, requirements);

    assert!(output.cache_exportable());
}

#[test]
fn adaptive_cache_exports_multiple_entries() {
    let requirements = runtime::artifact_cache::ArtifactRequirements {
        minimum_code_words: 64,
        retain_multiple_entries: true,
        lazy_tso_stubs: false,
    };
    let output = compile_cacheable_with_requirements(&[0xe8, 1, 0, 0, 0, 0xc3, 0xc3], requirements);

    assert!(output.cache_exportable());
}

#[test]
fn lazy_tso_stubs_skips_eager_tso_fallbacks_for_cacheable_code() {
    let bytes = &[0x8b, 0x00, 0x89, 0x48, 0x08, 0xc3];
    let eager = compile_cacheable_with_requirements(
        bytes,
        runtime::artifact_cache::ArtifactRequirements::ALL,
    );
    let lazy = compile_cacheable_with_requirements(
        bytes,
        runtime::artifact_cache::ArtifactRequirements {
            lazy_tso_stubs: true,
            ..runtime::artifact_cache::ArtifactRequirements::ALL
        },
    );

    assert!(lazy.tso_patches.is_empty());
    assert!(lazy.code_words().len() <= eager.code_words().len());
}

#[test]
fn deferred_cache_export_keeps_published_exception_metadata() {
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let mut output = backend
        .compiler()
        .compile_cacheable_in(
            CompileRequest::new(0x1000),
            &Code {
                rip: 0x1000,
                bytes: &[0x8b, 0x00, 0xc3],
            },
            TranslationContext::BASELINE,
            runtime::artifact_cache::ArtifactRequirements::ALL,
        )
        .unwrap_or_else(|error| panic!("cacheable compilation failed: {error}"));
    let image = CodeImage::new(CodeImageId::new([0x44; CodeImageId::LEN]), 0x1000, 0x2000)
        .unwrap_or_else(|| panic!("valid test image rejected"));
    let expected = output
        .cache_artifact(image)
        .unwrap_or_else(|error| panic!("cache artifact failed: {error}"));

    <Aarch64Backend as Backend>::on_code_published(&backend, &mut output, 0x10_0000);
    assert!(!output.faults.is_empty());
    let artifact =
        <Aarch64Backend as Compiler>::export_cache_artifact(&backend, &output, image, &[])
            .unwrap_or_else(|| panic!("deferred export was rejected"));
    <Aarch64Backend as Backend>::on_block_published(&backend, output, 0x10_0000);

    assert_eq!(artifact.backend, expected);
}

fn compile_with_constraints(
    bytes: &[u8],
    options: TranslationOptions,
    constraints: RegisterConstraints,
) -> super::output::Aarch64CompileOutput {
    let rip = 0x1000;
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        options,
        runtime::platform::native_platform(),
    )
    .with_register_constraints(constraints);
    backend
        .compiler()
        .compile(CompileRequest::new(rip), &Code { rip, bytes })
        .unwrap_or_else(|error| panic!("constrained compilation failed: {error}"))
}

fn lift(bytes: &[u8]) -> aarch64_ir::SuperBlock {
    lift_with(bytes, TranslationOptions::default())
}

fn lift_with(bytes: &[u8], options: TranslationOptions) -> aarch64_ir::SuperBlock {
    let rip = 0x1000;
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        options,
        runtime::platform::native_platform(),
    );
    backend
        .compiler()
        .lift(CompileRequest::new(rip), &Code { rip, bytes })
        .unwrap_or_else(|error| panic!("production lifting failed: {error}"))
}

#[test]
fn gather_keeps_scaled_index_in_the_memory_operand() {
    let bytes = [
        0xc4, 0xc2, 0x65, 0x92, 0x04, 0x88, // vgatherdps ymm0,[r8+ymm1*4],ymm3
        0xc3, // ret
    ];
    let ir = lift(&bytes);
    let mut lanes = 0;
    for (_, instruction) in ir
        .instructions()
        .filter(|(_, instruction)| instruction.opcode() == Opcode::VectorGatherLane)
    {
        let element = VectorElementMemory::decode(instruction.aux())
            .unwrap_or_else(|| panic!("gather lane must carry a vector memory operand"));
        assert_eq!(
            element.address().offset(),
            MemoryOffset::RegisterSigned32 { scaled: true }
        );
        lanes += 1;
    }
    assert_eq!(lanes, 8);

    let output = compile(&bytes);
    const REGISTER_FIELDS: u32 = 0x1f | (0x1f << 5) | (0x1f << 16);
    let indexed_add = enc::add_ext(1, 0, 0, 0, 6, 2) & !REGISTER_FIELDS;
    let indexed_adds = output
        .code_words()
        .iter()
        .filter(|word| **word & !REGISTER_FIELDS == indexed_add)
        .count();
    assert_eq!(indexed_adds, 8);
}

#[test]
fn performance_gather_clears_its_mask_once() {
    let bytes = [
        0xc4, 0xc2, 0x65, 0x92, 0x04, 0x88, // vgatherdps ymm0,[r8+ymm1*4],ymm3
        0xc3, // ret
    ];
    let performance = compile(&bytes);
    let precise = compile_precise(&bytes);

    assert!(
        performance.code_words().len() + 6 <= precise.code_words().len(),
        "one final mask clear should replace the per-lane updates"
    );
}

#[test]
fn gather_with_known_full_mask_omits_lane_tests() {
    let full_mask = compile(&[
        0xc5, 0xe5, 0x76, 0xdb, // vpcmpeqd ymm3,ymm3,ymm3
        0xc5, 0xf8, 0x57, 0xc0, // vxorps xmm0,xmm0,xmm0
        0xc4, 0xc2, 0x65, 0x92, 0x04, 0x88, // vgatherdps ymm0,[r8+ymm1*4],ymm3
        0xc3, // ret
    ]);
    let dynamic_mask = compile(&[
        0xc5, 0xf8, 0x57, 0xc0, // vxorps xmm0,xmm0,xmm0
        0xc4, 0xc2, 0x65, 0x92, 0x04, 0x88, // vgatherdps ymm0,[r8+ymm1*4],ymm3
        0xc3, // ret
    ]);
    const TBZ_OPERANDS: u32 = 0x7ffff;
    let sign_bit_test = enc::tbz(0, 31, 0, 0) & !TBZ_OPERANDS;
    let lane_tests = |output: &super::output::Aarch64CompileOutput| {
        output
            .code_words()
            .iter()
            .filter(|word| **word & !TBZ_OPERANDS == sign_bit_test)
            .count()
    };

    assert_eq!(lane_tests(&full_mask), 0);
    assert_eq!(lane_tests(&dynamic_mask), 8);
    const VECTOR_REGISTERS: u32 = 0x1f | (0x1f << 5) | (0x1f << 16);
    let compare_equal = enc::cmeq_vec(1, 2, 0, 0, 0) & !VECTOR_REGISTERS;
    assert_eq!(
        full_mask
            .code_words()
            .iter()
            .filter(|word| **word & !VECTOR_REGISTERS == compare_equal)
            .count(),
        1
    );
}

#[test]
fn cacheable_compilation_records_fixed_guest_address_slots() {
    let bytes = [0x0f, 0x0b]; // ud2
    let compact = compile(&bytes);
    assert!(compact.guest_address_relocations().is_empty());

    let cacheable = compile_cacheable(&bytes);
    assert!(!cacheable.guest_address_relocations().is_empty());
    for relocation in cacheable.guest_address_relocations() {
        let start = relocation.word_offset as usize;
        let slot = cacheable
            .code_words()
            .get(start..start + 4)
            .unwrap_or_else(|| panic!("relocation slot is outside generated code"));
        let address = slot.iter().enumerate().fold(0_u64, |value, (lane, word)| {
            value | (u64::from((word >> 5) & 0xffff) << (lane * 16))
        });
        assert_eq!(address, relocation.guest_address);
        assert_eq!(slot[0] & 0xff80_0000, 0xd280_0000);
        for (lane, &word) in slot[1..].iter().enumerate() {
            assert_eq!(word & 0xff80_0000, 0xf280_0000);
            assert_eq!((word >> 21) & 3, (lane + 1) as u32);
        }
        assert!(
            slot.iter()
                .all(|word| (word & 31) == u32::from(relocation.register))
        );
    }
}

#[test]
fn short_return_template_matches_full_compile_after_move() {
    let bytes = [0x48, 0x83, 0xc4, 0x28, 0xc3];
    let budget = BlockBudget {
        instruction_limit: 8,
        block_limit: 2,
    };
    let original_rip = 0x1_4abe_1000;
    let moved_rip = 0x1_4bee_2000;
    let order_queries = AtomicUsize::new(0);
    let compile = |backend: &Aarch64Backend, rip, source: &dyn CodeSource| {
        backend
            .compiler()
            .compile(CompileRequest::new(rip).with_budget(budget), source)
            .unwrap_or_else(|error| panic!("compilation failed at {rip:#x}: {error}"))
    };

    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let _ = compile(
        &backend,
        original_rip,
        &OrderedCode {
            code: Code {
                rip: original_rip,
                bytes: &bytes,
            },
            queries: &order_queries,
            order: Some(MemoryOrderOverride::Inherit),
        },
    );
    let cached = compile(
        &backend,
        moved_rip,
        &OrderedCode {
            code: Code {
                rip: moved_rip,
                bytes: &bytes,
            },
            queries: &order_queries,
            order: Some(MemoryOrderOverride::Inherit),
        },
    );
    assert_eq!(order_queries.load(Ordering::Relaxed), 6);

    let expected_backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let expected = compile(
        &expected_backend,
        moved_rip,
        &Code {
            rip: moved_rip,
            bytes: &bytes,
        },
    );

    assert_eq!(cached.code_words(), expected.code_words());
    assert_eq!(cached.guest_start, expected.guest_start);
    assert_eq!(cached.guest_end, expected.guest_end);
    assert_eq!(cached.covered_ranges, expected.covered_ranges);
    assert_eq!(cached.entrypoints, expected.entrypoints);
    assert_eq!(cached.faults, expected.faults);
    assert_eq!(cached.statepoints, expected.statepoints);
    assert_eq!(cached.source_map, expected.source_map);
    assert_eq!(cached.call_returns, expected.call_returns);
    assert_eq!(cached.pending_links, expected.pending_links);
}

#[test]
fn compact_addresses_compile_with_dead_shift_flags() {
    let bytes = [
        0x48, 0x8d, 0x14, 0x52, // lea rdx,[rdx+rdx*2]
        0x48, 0xc1, 0xe2, 0x04, // shl rdx,4
        0x48, 0x03, 0x15, 0, 0x10, 0, 0, // add rdx,[rip+0x1000]
        0x8b, 0x02, // mov eax,[rdx]
        0x48, 0x39, 0xc8, // cmp rax,rcx
        0x74, 0x00, // je next
    ];
    let rip = 0x55fe8aa2a11e;
    let backend = Aarch64Backend::new(
        HostFeatures::RCPC,
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let output = backend
        .compiler()
        .compile(CompileRequest::new(rip), &Code { rip, bytes: &bytes })
        .unwrap();
    assert!(output.guest_address_relocations().is_empty());
    assert!(
        output
            .code_words()
            .iter()
            .any(|word| { word & !0x3ff == enc::ldapr(3, 0, 0) })
    );
}

#[test]
fn compact_fixed_load_addresses_use_the_memory_displacement() {
    let rip = 0x5558_b5e6_1000;
    let bytes = [0x48, 0x8b, 0x05, 0xe1, 0x31, 0, 0, 0x0f, 0x0b];
    for precise in [false, true] {
        let mut options = TranslationOptions {
            tso_mode: TsoMode::Relaxed,
            ..TranslationOptions::default()
        };
        options.semantics.precise_faults = precise;
        let backend = Aarch64Backend::new(
            HostFeatures::empty(),
            options,
            runtime::platform::native_platform(),
        );
        let source = Code { rip, bytes: &bytes };
        let output = backend
            .compiler()
            .compile(CompileRequest::new(rip), &source)
            .unwrap();
        let body = output.body_word_offset() as usize;
        let words = &output.code_words()[body..];
        let base = words[0] & 31;
        assert_eq!(words[0], enc::movz(1, base, 0xb5e6, 1));
        assert_eq!(words[1], enc::movk(1, base, 0x5558, 2));
        assert_eq!(words[2] & !31, enc::ldr_uoff(1, 0, base, 0x83d));
        let cached = backend
            .compiler()
            .compile_cacheable_in(
                CompileRequest::new(rip),
                &source,
                TranslationContext::BASELINE,
                runtime::artifact_cache::ArtifactRequirements::ALL,
            )
            .unwrap();
        assert!(
            cached
                .guest_address_relocations()
                .iter()
                .any(|slot| slot.guest_address == rip + 0x31e8)
        );
    }
}

#[test]
fn compact_nearby_guest_addresses_use_adds_and_cache_slots_stay_independent() {
    let bytes = [
        0x8b, 0x05, 0x00, 0x10, 0, 0, 0x8b, 0x0d, 0x00, 0x10, 0, 0, 0x8b, 0x15, 0x00, 0x10, 0, 0,
    ];
    let rip = 0x5562c5d00000;
    let backend = Aarch64Backend::new(
        HostFeatures::RCPC,
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let output = backend
        .compiler()
        .compile(CompileRequest::new(rip), &Code { rip, bytes: &bytes })
        .unwrap();
    let words = output.code_words();
    let loads: Vec<_> = words
        .iter()
        .enumerate()
        .filter(|(_, word)| **word & !0x3ff == enc::ldapr(2, 0, 0))
        .collect();
    assert_eq!(loads.len(), 3);
    for (position, (index, word)) in loads.into_iter().enumerate().skip(1) {
        let base = (word >> 5) & 31;
        assert_eq!(
            words[index - 1] & !(31 << 5),
            enc::add_imm(1, base, 0, position as u32 * 6, 0),
            "code={words:08x?}"
        );
    }
    let cacheable = compile_cacheable(&bytes);
    for address in [0x2006, 0x200c, 0x2012] {
        assert!(
            cacheable
                .guest_address_relocations()
                .iter()
                .any(|slot| slot.guest_address == address)
        );
    }
}

#[test]
fn rip_relative_addresses_follow_image_base() {
    let bytes = [
        0x48, 0x8d, 0x3d, 0x19, 0x01, 0x00, 0x00, // lea rdi,[rip+0x119] => 0x1120
        0xff, 0x15, 0xcb, 0x0f, 0x00, 0x00, // call [rip+0xfcb] => 0x1fd8
    ];
    let compact = compile(&bytes);
    assert!(compact.guest_address_relocations().is_empty());

    let output = compile_cacheable(&bytes);
    for target in [0x1120_u64, 0x1fd8] {
        assert!(
            output
                .guest_address_relocations()
                .iter()
                .any(|entry| entry.guest_address == target),
            "missing relocation for {target:#x}"
        );
    }

    let image_id = CodeImageId::new([0x71; CodeImageId::LEN]);
    let original_image = CodeImage::new(image_id, 0x1000, 0x3000)
        .unwrap_or_else(|| unreachable!("test image is valid"));
    let moved_image = CodeImage::new(image_id, 0x9000, 0xb000)
        .unwrap_or_else(|| unreachable!("test image is valid"));
    let encoded = output
        .encode_cache_artifact(original_image)
        .unwrap_or_else(|error| panic!("artifact encode failed: {error}"));
    let decoded = super::output::Aarch64CompileOutput::decode_cache_artifact(&encoded, moved_image)
        .unwrap_or_else(|error| panic!("artifact decode failed: {error}"));

    for relocation in output
        .guest_address_relocations()
        .iter()
        .filter(|entry| matches!(entry.guest_address, 0x1120 | 0x1fd8))
    {
        let start = relocation.word_offset as usize;
        let words = &decoded.code_words()[start..start + 4];
        let address = words.iter().enumerate().fold(0_u64, |value, (lane, word)| {
            value | (u64::from((word >> 5) & 0xffff) << (lane * 16))
        });
        assert_eq!(address, relocation.guest_address + 0x8000);
    }
}

#[test]
fn call_and_syscall_return_addresses_remain_relocatable() {
    for (bytes, next_ip) in [
        (&[0xe8, 0, 0, 0, 0][..], 0x1005_u64), // call next instruction
        (&[0x0f, 0x05][..], 0x1002_u64),       // syscall
    ] {
        let ir = lift(bytes);
        assert!(ir.instructions().any(|(_, instruction)| {
            instruction.opcode() == Opcode::GuestAddress && instruction.aux() == next_ip
        }));

        let output = compile_cacheable(bytes);
        assert!(
            output
                .guest_address_relocations()
                .iter()
                .any(|entry| entry.guest_address == next_ip)
        );
    }
}

#[test]
fn cache_metadata_rejects_unaligned_entry_offsets() {
    let output = compile_cacheable(&[0x0f, 0x0b]);
    let image = CodeImage::new(CodeImageId::new([0x3a; CodeImageId::LEN]), 0x1000, 0x2000).unwrap();
    assert!(!output.entrypoints.is_empty());
    let owner = Arc::new(TestMappedCode {
        words: output.code_words().to_vec().into_boxed_slice(),
    });
    let ownership = MappedCodeOwnership::new(Arc::clone(&owner)).unwrap();
    let code = MappedCode::new(owner.words.as_ref(), ownership).unwrap();
    for field in 0..3 {
        for offset in 1..4 {
            let mut invalid = output.clone();
            let entry = &mut invalid.entrypoints[0];
            match field {
                0 => entry.dispatcher_offset = offset,
                1 => entry.linked_offset = offset,
                _ => entry.cache_offset = offset,
            }
            let metadata = invalid.encode_cache_metadata(image).unwrap();
            assert!(
                matches!(
                    super::output::Aarch64CompileOutput::decode_cache_metadata(
                        output.code_words().to_vec(),
                        &metadata,
                        image,
                    ),
                    Err(super::output::CacheMetadataError::InvalidMetadata)
                ),
                "field {field}, offset {offset}"
            );
            assert!(
                matches!(
                    super::output::Aarch64CompileOutput::decode_mapped_cache_metadata(
                        code.clone(),
                        &metadata,
                        image,
                    ),
                    Err(super::output::CacheMetadataError::InvalidMetadata)
                ),
                "mapped field {field}, offset {offset}"
            );
        }
    }
}

#[test]
fn cache_metadata_round_trips_at_a_different_image_base() {
    let bytes = [
        0x48, 0x8b, 0x00, // mov rax,[rax]
        0x0f, 0x0b, // ud2
    ];
    let output = compile_cacheable(&bytes);
    let image_id = CodeImageId::new([0x5a; CodeImageId::LEN]);
    let original_image = CodeImage::new(image_id, 0x1000, 0x2000)
        .unwrap_or_else(|| unreachable!("test image is valid"));
    let relocated_image = CodeImage::new(image_id, 0x5000, 0x6000)
        .unwrap_or_else(|| unreachable!("test image is valid"));
    let metadata = output
        .encode_cache_metadata(original_image)
        .unwrap_or_else(|error| panic!("metadata encode failed: {error}"));
    let wrong_size = CodeImage::new(image_id, 0x5000, 0x7000).unwrap();
    assert!(matches!(
        super::output::Aarch64CompileOutput::decode_cache_metadata(
            output.code_words().to_vec(),
            &metadata,
            wrong_size,
        ),
        Err(super::output::CacheMetadataError::ImageSizeMismatch)
    ));
    assert!(matches!(
        super::output::Aarch64CompileOutput::decode_cache_metadata(
            vec![aarch64_asm::enc::nop()],
            &metadata,
            relocated_image,
        ),
        Err(super::output::CacheMetadataError::InvalidMetadata)
    ));
    let decoded = super::output::Aarch64CompileOutput::decode_cache_metadata(
        output.code_words().to_vec(),
        &metadata,
        relocated_image,
    )
    .unwrap_or_else(|error| panic!("metadata decode failed: {error}"));

    assert_eq!(decoded.guest_start, output.guest_start + 0x4000);
    assert_eq!(decoded.guest_end, output.guest_end + 0x4000);
    assert_eq!(decoded.code_words(), output.code_words());
    assert!(decoded.guest_address_relocations().is_empty());
    let restored = super::output::Aarch64CompileOutput::decode_cache_metadata(
        output.code_words().to_vec(),
        &metadata,
        original_image,
    )
    .unwrap();
    assert_eq!(restored.guest_start, output.guest_start);
    assert_eq!(restored.guest_end, output.guest_end);
    assert_eq!(restored.faults, output.faults);
    assert_eq!(decoded.faults.len(), output.faults.len());
    for (decoded, original) in decoded.faults.iter().zip(&output.faults) {
        assert_eq!(decoded.guest_ip(), original.guest_ip() + 0x4000);
    }
    for (decoded, original) in decoded.statepoints().iter().zip(output.statepoints()) {
        assert_eq!(decoded.guest_ip(), original.guest_ip() + 0x4000);
    }

    let owner = Arc::new(TestMappedCode {
        words: output.code_words().to_vec().into_boxed_slice(),
    });
    let start = owner.words.as_ptr();
    let ownership = MappedCodeOwnership::new(Arc::clone(&owner))
        .unwrap_or_else(|| panic!("valid owner rejected"));
    let code = MappedCode::new(owner.words.as_ref(), ownership)
        .unwrap_or_else(|| panic!("valid mapped code rejected"));
    assert!(matches!(
        super::output::Aarch64CompileOutput::decode_mapped_cache_metadata(
            code.clone(),
            &metadata,
            wrong_size,
        ),
        Err(super::output::CacheMetadataError::ImageSizeMismatch)
    ));
    let mut invalid = output.clone();
    invalid.body_word_offset = u32::MAX;
    let invalid_metadata = invalid.encode_cache_metadata(original_image).unwrap();
    assert!(matches!(
        super::output::Aarch64CompileOutput::decode_cache_metadata(
            output.code_words().to_vec(),
            &invalid_metadata,
            relocated_image,
        ),
        Err(super::output::CacheMetadataError::InvalidMetadata)
    ));
    assert!(matches!(
        super::output::Aarch64CompileOutput::decode_mapped_cache_metadata(
            code.clone(),
            &invalid_metadata,
            relocated_image,
        ),
        Err(super::output::CacheMetadataError::InvalidMetadata)
    ));
    let decoded = super::output::Aarch64CompileOutput::decode_mapped_cache_metadata(
        code,
        &metadata,
        relocated_image,
    )
    .unwrap_or_else(|error| panic!("mapped metadata decode failed: {error}"));
    drop(owner);
    assert_eq!(decoded.code_words().as_ptr(), start);
    assert_eq!(decoded.code_words(), output.code_words());
}

#[test]
fn cache_artifact_relocates_guest_address_before_image() {
    let mut output = compile_cacheable(&[0x0f, 0x0b]);
    let image_id = CodeImageId::new([1; CodeImageId::LEN]);
    let image = CodeImage::new(image_id, 0x1000, 0x2000)
        .unwrap_or_else(|| unreachable!("test image is valid"));
    output.guest_address_relocations[0].guest_address = 0x800;
    let moved = CodeImage::new(image_id, 0x9000, 0xa000)
        .unwrap_or_else(|| unreachable!("test image is valid"));
    let encoded = output
        .encode_cache_artifact(image)
        .unwrap_or_else(|error| panic!("artifact encode failed: {error}"));
    let decoded = super::output::Aarch64CompileOutput::decode_cache_artifact(&encoded, moved)
        .unwrap_or_else(|error| panic!("artifact decode failed: {error}"));
    let relocation = output.guest_address_relocations[0];
    let start = relocation.word_offset as usize;
    let address = decoded.code_words()[start..start + 4]
        .iter()
        .enumerate()
        .fold(0_u64, |value, (lane, word)| {
            value | (u64::from((word >> 5) & 0xffff) << (lane * 16))
        });
    assert_eq!(address, 0x8800);
}

#[test]
fn cache_artifact_relocates_code_and_metadata_together() {
    let output = compile_cacheable(&[0x0f, 0x01, 0xe8, 0x0f, 0x0b]);
    let image_id = CodeImageId::new([0xa5; CodeImageId::LEN]);
    let original_image = CodeImage::new(image_id, 0x1000, 0x2000)
        .unwrap_or_else(|| unreachable!("test image is valid"));
    let relocated_image = CodeImage::new(image_id, 0x9000, 0xa000)
        .unwrap_or_else(|| unreachable!("test image is valid"));
    let encoded = output
        .encode_cache_artifact(original_image)
        .unwrap_or_else(|error| panic!("artifact encode failed: {error}"));
    let decoded =
        super::output::Aarch64CompileOutput::decode_cache_artifact(&encoded, relocated_image)
            .unwrap_or_else(|error| panic!("artifact decode failed: {error}"));

    assert_eq!(decoded.guest_start, output.guest_start + 0x8000);
    assert!(
        decoded
            .code_words()
            .windows(2)
            .any(|w| w == [enc::dsb(0xb), enc::isb()])
    );
    for relocation in output.guest_address_relocations() {
        let start = relocation.word_offset as usize;
        let slot = &decoded.code_words()[start..start + 4];
        let relocated_address = slot.iter().enumerate().fold(0_u64, |value, (lane, word)| {
            value | (u64::from((word >> 5) & 0xffff) << (lane * 16))
        });
        assert_eq!(relocated_address, relocation.guest_address + 0x8000);
    }

    let mut corrupt = encoded;
    corrupt[0] ^= 0xff;
    assert!(
        super::output::Aarch64CompileOutput::decode_cache_artifact(&corrupt, relocated_image)
            .is_err()
    );
}

#[test]
fn kuser_shared_data_guest_address_redirect_survives_relocatable_cache_roundtrip() {
    use core::sync::atomic::AtomicBool;
    use crate::api::{CompileObserver, CompileRecord};

    #[derive(Debug)]
    struct RedirectObserver {
        mirror_addr: u64,
        saw_redirected_immediate: AtomicBool,
        saw_guest_address_in_mirror: AtomicBool,
    }

    impl CompileObserver for RedirectObserver {
        fn compiled(&self, record: CompileRecord<'_>) {
            for (inst, instruction) in record.ir.instructions() {
                if instruction.aux() == self.mirror_addr {
                    match instruction.opcode() {
                        Opcode::Immediate => {
                            let value_id = record.ir.result_id(inst, 0).unwrap();
                            let value = record.ir.value(value_id).unwrap();
                            assert!(value.is_immediate());
                            assert!(!value.is_guest_address());
                            self.saw_redirected_immediate.store(true, Ordering::Relaxed);
                        }
                        Opcode::GuestAddress => {
                            self.saw_guest_address_in_mirror
                                .store(true, Ordering::Relaxed);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    const RIP: u64 = 0x7ffd_f000;
    const KUSER_ADDR: u64 = 0x7ffe_0308;
    const MIRROR_BASE: u64 = 0x0000_1234_5678_0000;
    const MIRROR_ADDR: u64 = MIRROR_BASE + 0x308;

    // mov eax, [rip + 0x1302] (effective guest address 0x7ffe_0308); ud2
    let bytes = [0x8b, 0x05, 0x02, 0x13, 0x00, 0x00, 0x0f, 0x0b];
    let code = Code {
        rip: RIP,
        bytes: &bytes,
    };

    // Confirm the unredirected lift actually produces Opcode::GuestAddress for
    // the RIP-relative KUSER_SHARED_DATA access.
    let baseline = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let lifted = baseline
        .compiler()
        .lift(CompileRequest::new(RIP), &code)
        .unwrap();
    assert!(lifted.instructions().any(|(_, instruction)| {
        instruction.opcode() == Opcode::GuestAddress && instruction.aux() == KUSER_ADDR
    }));

    let mut options = TranslationOptions::default();
    options.runtime_capabilities.kuser_shared_data_mirror = Some(MIRROR_BASE);
    let observer = Arc::new(RedirectObserver {
        mirror_addr: MIRROR_ADDR,
        saw_redirected_immediate: AtomicBool::new(false),
        saw_guest_address_in_mirror: AtomicBool::new(false),
    });
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        options,
        runtime::platform::native_platform(),
    )
    .with_compile_observer(Arc::clone(&observer) as Arc<dyn CompileObserver>);

    let output = backend
        .compiler()
        .compile_cacheable_in(
            CompileRequest::new(RIP),
            &code,
            TranslationContext::BASELINE,
            runtime::artifact_cache::ArtifactRequirements::ALL,
        )
        .unwrap();

    assert!(observer.saw_redirected_immediate.load(Ordering::Relaxed));
    assert!(!observer.saw_guest_address_in_mirror.load(Ordering::Relaxed));
    assert!(output.guest_address_relocations().iter().all(|entry| {
        !(MIRROR_BASE..MIRROR_BASE + 0x1000).contains(&entry.guest_address)
            && !(0x7ffe_0000..0x7ffe_1000).contains(&entry.guest_address)
    }));

    let image_id = CodeImageId::new([0x4b; CodeImageId::LEN]);
    let original_image = CodeImage::new(image_id, 0x7ffd_f000, 0x7ffe_0000).unwrap();
    let rebased_image = CodeImage::new(image_id, 0x1_0000_0000, 0x1_0000_1000).unwrap();
    let encoded = output
        .encode_cache_artifact(original_image)
        .unwrap_or_else(|error| panic!("artifact encode failed: {error}"));
    let decoded =
        super::output::Aarch64CompileOutput::decode_cache_artifact(&encoded, rebased_image)
            .unwrap_or_else(|error| panic!("artifact decode failed: {error}"));

    assert_eq!(decoded.code_words().len(), output.code_words().len());
    // Every word modified by relocation must belong to a non-mirror guest
    // address slot; the redirected mirror address immediate must remain exact.
    let mut relocated_word = vec![false; output.code_words().len()];
    for relocation in output.guest_address_relocations() {
        let start = relocation.word_offset as usize;
        for slot in &mut relocated_word[start..start + 4] {
            *slot = true;
        }
    }
    for (idx, (&before, &after)) in output
        .code_words()
        .iter()
        .zip(decoded.code_words())
        .enumerate()
    {
        if !relocated_word[idx] {
            assert_eq!(before, after, "non-relocated word {idx} changed on rebase");
        }
    }

    // Confirm the exact mirror address is materialized in the decoded image
    // (either as movz/movk lanes or as a 64-bit literal pool entry).
    let contains_mirror_mov = decoded.code_words().windows(3).any(|w| {
        let decode_mov = |word: u32| -> Option<(u8, u64, u32, bool)> {
            let opc = (word >> 29) & 0b11;
            let fixed = (word >> 23) & 0x3f;
            if fixed != 0b100101 || !matches!(opc, 0b10 | 0b11) {
                return None;
            }
            let hw = (word >> 21) & 0b11;
            let imm16 = u64::from((word >> 5) & 0xffff);
            let rd = (word & 0x1f) as u8;
            Some((rd, imm16 << (hw * 16), hw, opc == 0b10))
        };
        let (Some((r0, v0, _, true)), Some((r1, v1, _, false)), Some((r2, v2, _, false))) =
            (decode_mov(w[0]), decode_mov(w[1]), decode_mov(w[2]))
        else {
            return false;
        };
        r0 == r1 && r1 == r2 && (v0 | v1 | v2) == MIRROR_ADDR
    });
    let contains_mirror_literal = decoded
        .code_words()
        .windows(2)
        .any(|w| (u64::from(w[0]) | (u64::from(w[1]) << 32)) == MIRROR_ADDR);
    assert!(
        contains_mirror_mov || contains_mirror_literal,
        "decoded rebased code must retain exact mirror address {MIRROR_ADDR:#x}"
    );
}

#[test]
fn memory_accesses_do_not_emit_canonicality_branches() {
    let bytes = [
        0x48, 0x89, 0x18, // mov [rax],rbx
        0x0f, 0x0b, // ud2
    ];
    let ir = lift_with(&bytes, TranslationOptions::default());

    assert!(
        ir.instructions()
            .all(|(_, instruction)| instruction.opcode() != Opcode::TrapIf)
    );
}

#[test]
fn faulting_store_reads_pinned_gprs_without_relocation() {
    let output = compile_with(
        &[
            0x4c, 0x89, 0x60, 0x20, // mov [rax+0x20],r12
            0xc3, // ret
        ],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            tso_mode: TsoMode::Relaxed,
            ..TranslationOptions::default()
        },
    );
    let direct = enc::str_uoff(
        1,
        u32::from(JIT_ABI.guest.gprs[12]),
        u32::from(JIT_ABI.guest.gprs[0]),
        4,
    );

    assert!(output.code_words().contains(&direct));
}

fn compile_error(bytes: &[u8]) -> crate::BackendError {
    let rip = 0x1000;
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    backend
        .compiler()
        .compile(CompileRequest::new(rip), &Code { rip, bytes })
        .expect_err("truncated instruction must not compile")
}

#[test]
fn and_result_sets_native_flags_without_a_zero_compare() {
    let ir = lift(&[
        0x21, 0xd8, // and eax,ebx
        0xc3, // ret
    ]);
    let opcodes = ir
        .instructions()
        .map(|(_, instruction)| instruction.opcode())
        .collect::<Vec<_>>();

    assert!(opcodes.contains(&Opcode::AndWithFlags));
    assert!(!opcodes.contains(&Opcode::SubNzcv));
}

#[test]
fn encodes_vector_pairs_with_direct_offsets() {
    let output = compile(&[
        0xc5, 0xfe, 0x6f, 0x80, 0xe0, 0x01, 0x00, 0x00, // vmovdqu ymm0,[rax+0x1e0]
        0xc5, 0xfe, 0x7f, 0x80, 0x00, 0x02, 0x00, 0x00, // vmovdqu [rax+0x200],ymm0
        0xc3, // ret
    ]);
    let registers = 0x1f | (0x1f << 5) | (0x1f << 10);
    let load = enc::ldp_simd_off(2, 0, 0, 0, 0x1e0 / 16) & !registers;
    let store = enc::stp_simd_off(2, 0, 0, 0, 0x200 / 16) & !registers;

    assert!(
        output
            .code_words()
            .iter()
            .any(|word| word & !registers == load)
    );
    assert!(
        output
            .code_words()
            .iter()
            .any(|word| word & !registers == store)
    );
}

#[test]
fn vector_pair_loads_keep_distinct_destinations_under_arm64ec_pressure() {
    let bytes = [
        0xc4, 0x81, 0x7e, 0x6f, 0x04, 0x82, // vmovdqu ymm0,[r10+r8*4]
        0xc4, 0x81, 0x7e, 0x6f, 0x4c, 0x82, 0x20, // vmovdqu ymm1,[r10+r8*4+0x20]
        0xc4, 0xe3, 0x7d, 0x46, 0xe1, 0x20, // vperm2i128 ymm4,ymm0,ymm1,0x20
        0xc4, 0xe3, 0x7d, 0x46, 0xc1, 0x31, // vperm2i128 ymm0,ymm0,ymm1,0x31
        0xc3, // ret
    ];
    let output = compile_with_constraints(
        &bytes,
        precise_options(),
        RegisterConstraints::ARM64EC_SCRATCH_BUDGET,
    );
    let variable = (0x7f << 15) | (0x1f << 10) | (0x1f << 5) | 0x1f;
    let opcode = enc::ldp_simd_off(2, 0, 0, 0, 0) & !variable;
    let pairs = output
        .code_words()
        .iter()
        .copied()
        .filter(|word| word & !variable == opcode)
        .collect::<Vec<_>>();

    assert!(!pairs.is_empty());
    for word in pairs {
        assert_ne!(word & 0x1f, (word >> 10) & 0x1f, "{word:#010x}");
    }
}

#[test]
fn compiles_x87_copy_push() {
    compile(&[
        0xd9, 0xc1, // fld st(1)
        0xc3, // ret
    ]);
}

#[test]
fn x87_pending_check_avoids_count_leading_zeros() {
    let output = compile(&[
        0xd9, 0xd0, // fnop
        0xc3, // ret
    ]);
    let registers = 0x1f | (0x1f << 5);
    let clz = enc::clz(0, 0, 0) & !registers;

    assert!(
        output
            .code_words()
            .iter()
            .all(|word| word & !registers != clz),
        "x87 pending checks should branch directly on the active exception mask"
    );
}

#[test]
fn performance_x87_omits_pending_exception_delivery() {
    let bytes = &[
        0xd9, 0xd0, // fnop
        0xc3, // ret
    ];
    let count_status_reads = |options| {
        lift_with(bytes, options)
            .instructions()
            .filter(|(_, instruction)| instruction.opcode() == Opcode::X87ReadStatus)
            .count()
    };

    assert_eq!(count_status_reads(precise_options()), 1);
    assert_eq!(
        count_status_reads(TranslationOptions {
            semantics: crate::SemanticPolicy {
                x87_exceptions: crate::X87ExceptionMode::StatusOnly,
                ..crate::SemanticPolicy::precise()
            },
            ..TranslationOptions::default()
        }),
        0
    );
}

#[test]
fn performance_x87_forwards_arithmetic_and_preserves_simd_status() {
    let compile_performance = |bytes| {
        compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::empty(),
            TranslationOptions {
                x87_precision: X87Precision::Double,
                semantics: crate::SemanticPolicy {
                    x87_exceptions: crate::X87ExceptionMode::Ignore,
                    ..crate::SemanticPolicy::precise()
                },
                ..TranslationOptions::default()
            },
        )
    };
    let arithmetic_bytes = &[
        0xdc, 0xc1, // fadd st(1),st(0)
        0xdc, 0xe9, // fsub st(1),st(0)
        0xc3, // ret
    ];
    let arithmetic = compile_performance(arithmetic_bytes);
    let exact_arithmetic = compile_with(
        arithmetic_bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            x87_precision: X87Precision::Double,
            semantics: crate::SemanticPolicy::precise(),
            ..TranslationOptions::default()
        },
    );
    let fp_registers = 0x1f | (0x1f << 5) | (0x1f << 16);
    for operation in [enc::fadd_scalar(1, 0, 0, 0), enc::fsub_scalar(1, 0, 0, 0)] {
        let encoding = operation & !fp_registers;
        assert_eq!(
            arithmetic
                .code_words()
                .iter()
                .filter(|word| **word & !fp_registers == encoding)
                .count(),
            1,
            "SSA forwarding emits each guest arithmetic operation once"
        );
    }
    let fpsr_access = |word: &&u32| {
        matches!(
            **word & !0x1f,
            0xd53b_4420 // mrs Xn,FPSR
                | 0xd51b_4420 // msr FPSR,Xn
        )
    };
    assert_eq!(
        arithmetic.code_words().iter().filter(fpsr_access).count(),
        4,
        "each x87 operation saves and restores the pending SIMD flags"
    );
    assert_eq!(
        exact_arithmetic
            .code_words()
            .iter()
            .filter(fpsr_access)
            .count(),
        8,
        "precise mode retains one FPSR transaction per arithmetic instruction"
    );

    let stack = compile_performance(&[
        0xd9, 0xc0, // fld st(0)
        0xdd, 0xd8, // fstp st(0)
        0xc3, // ret
    ]);
    let operands = 0x1f | (0x3fff << 5);
    let occupied = enc::tbnz(0, 8, 0, 0) & !operands;
    assert_eq!(
        stack
            .code_words()
            .iter()
            .filter(|word| **word & !operands == occupied)
            .count(),
        2,
        "performance mode retains the guarded balanced-stack fast path"
    );
}

#[test]
fn performance_x87_forwards_self_loop_arithmetic_within_the_block() {
    let bytes = &[
        0xdc, 0xc1, // fadd st(1),st(0)
        0xdc, 0xe9, // fsub st(1),st(0)
        0x48, 0xff, 0xc9, // dec rcx
        0x75, 0xf7, // jnz -9
        0xc3, // ret
    ];
    let compile_loop = |interrupt_polling| {
        compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::empty(),
            TranslationOptions {
                x87_precision: X87Precision::Double,
                runtime_capabilities: crate::RuntimeCapabilities {
                    interrupt_polling,
                    ..crate::RuntimeCapabilities::default()
                },
                semantics: crate::SemanticPolicy {
                    x87_exceptions: crate::X87ExceptionMode::Ignore,
                    ..crate::SemanticPolicy::precise()
                },
                ..TranslationOptions::default()
            },
        )
    };
    let output = compile_loop(true);
    let without_poll = compile_loop(false);
    let fp_registers = 0x1f | (0x1f << 5) | (0x1f << 16);
    let fadd = enc::fadd_scalar(1, 0, 0, 0) & !fp_registers;
    let fadd_registers = output
        .code_words()
        .iter()
        .filter(|word| **word & !fp_registers == fadd)
        .map(|word| (word & 0x1f, (word >> 5) & 0x1f, (word >> 16) & 0x1f))
        .collect::<Vec<_>>();
    assert!(
        fadd_registers
            .iter()
            .any(|(destination, lhs, _)| destination == lhs),
        "the SSA loop keeps its x87 target in a coalesced vector register"
    );
    let operands = 0x1f | (0x1f << 5) | (0x1f << 16);
    let cache_store = enc::str_simd_reg(3, 0, 0, 0, 0, 3, 1) & !operands;
    let count_cache_stores = |words: &[u32]| {
        words
            .iter()
            .filter(|word| **word & !operands == cache_store)
            .count()
    };
    assert_eq!(count_cache_stores(output.code_words()), 1);
    assert_eq!(count_cache_stores(without_poll.code_words()), 1);
    assert!(!output.code_words().is_empty());
}

#[test]
fn x87_ssa_arithmetic_retains_precise_exception_sites() {
    let output = compile_with(
        &[
            0xdc, 0xc1,
            0xdc, 0xe9,
            0xc3,
        ],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            x87_precision: X87Precision::Double,
            semantics: crate::SemanticPolicy::precise(),
            ..TranslationOptions::default()
        },
    );
    let register_mask = 0x1f | (0x1f << 5) | (0x1f << 16);
    let fadd = enc::fadd_scalar(1, 0, 0, 0) & !register_mask;
    let fsub = enc::fsub_scalar(1, 0, 0, 0) & !register_mask;
    let count = |encoding| {
        output
            .code_words()
            .iter()
            .filter(|word| **word & !register_mask == encoding)
            .count()
    };

    assert_eq!(count(fadd), 1, "fadd is emitted once");
    assert_eq!(count(fsub), 1, "fsub is emitted once");
    assert_eq!(
        output
            .faults
            .iter()
            .filter(|fault| matches!(fault.kind(), CompiledFaultKind::X87FloatingPoint { .. }))
            .count(),
        2,
        "both guest instructions retain precise exception sites"
    );
}

#[test]
fn x87_copy_pop_pair_guards_the_net_state_fast_path() {
    let output = compile_precise(&[
        0xd9, 0xc0, // fld st(0)
        0xdd, 0xd8, // fstp st(0)
        0xc3, // ret
    ]);
    let operands = 0x1f | (0x3fff << 5);
    let occupied = enc::tbnz(0, 8, 0, 0) & !operands;
    let c1_already_clear = enc::tbz(0, 9, 0, 0) & !operands;

    assert_eq!(
        output
            .code_words()
            .iter()
            .filter(|word| **word & !operands == occupied)
            .count(),
        2,
        "fast and precise paths both guard the newly occupied TOP slot"
    );
    assert_eq!(
        output
            .code_words()
            .iter()
            .filter(|word| **word & !operands == c1_already_clear)
            .count(),
        1,
        "the fast path avoids rewriting an already-clear C1"
    );
    assert_eq!(
        output
            .faults
            .iter()
            .filter(|fault| matches!(fault.kind(), CompiledFaultKind::X87FloatingPoint { .. }))
            .count(),
        2,
        "both guest instructions retain precise exception sites"
    );
}

#[test]
fn compiles_dead_x87_environment_result_at_block_boundary() {
    for bytes in [
        &[0xd9, 0xb7, 0x80, 0x00, 0x00, 0x00][..],
        &[0x66, 0xd9, 0xb7, 0x80, 0x00, 0x00, 0x00][..],
    ] {
        let output = compile_request(
            bytes,
            CompileRequest::new(0x1000).with_budget(BlockBudget::SINGLE),
        );
        assert!(!output.code_words().is_empty());
    }
}

#[test]
fn fstenv_reuses_status_computed_by_wait() {
    let bytes = &[
        0x9b, 0xd9, 0x34, 0x24, // fstenv [rsp]
        0xc3, // ret
    ];
    let ir = lift(bytes);
    let status_reads = ir
        .instructions()
        .filter(|(_, instruction)| instruction.opcode() == Opcode::X87ReadStatus)
        .count();
    let redundant_control_writes = ir
        .instructions()
        .filter(|(_, instruction)| {
            instruction.opcode() == Opcode::WriteState
                && StateSlot::decode(instruction.aux()) == Some(StateSlot::X87Control)
        })
        .count();

    assert_eq!(status_reads, 1);
    assert_eq!(redundant_control_writes, 0);

    let output = compile(bytes);
    let registers = 0x1f | (0x1f << 5);
    let uxth = enc::ubfm(0, 0, 0, 0, 15) & !registers;
    let halfword_extensions = output
        .code_words()
        .iter()
        .filter(|word| **word & !registers == uxth)
        .count();
    assert_eq!(halfword_extensions, 0, "x87 word producers are canonical");

    let precise = compile_precise_fault_flags(bytes);
    assert!(
        output.code_words().len() < precise.code_words().len(),
        "precise faults retain separate dword tail stores"
    );
}

#[test]
fn ftst_signals_invalid_and_uses_one_dynamic_exception_site() {
    let output = compile_with(
        &[0xd9, 0xe4, 0xc3],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            x87_precision: X87Precision::Double,
            semantics: crate::SemanticPolicy::precise(),
            ..TranslationOptions::default()
        },
    );
    let register_mask = (31 << 16) | (31 << 5);
    let fcmpe = aarch64_asm::enc::fcmpe_scalar(1, 0, 0) & !register_mask;

    assert!(
        output
            .code_words()
            .iter()
            .any(|word| word & !register_mask == fcmpe)
    );
    assert_eq!(
        output
            .faults
            .iter()
            .filter(|fault| { matches!(fault.kind(), CompiledFaultKind::X87FloatingPoint { .. }) })
            .count(),
        1
    );
}

#[test]
fn double_precision_x87_omits_extended_sidecars() {
    let bytes = &[
        0xd9, 0xe8, // fld1
        0xd9, 0xc0, // fld st(0)
        0xd9, 0xe0, // fchs
        0xd9, 0xe1, // fabs
        0xc3, // ret
    ];
    let extended = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    let double = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            x87_precision: X87Precision::Double,
            ..TranslationOptions::default()
        },
    );

    assert_eq!(
        TranslationOptions::default().x87_precision,
        X87Precision::Extended
    );
    assert!(double.code_words().len() < extended.code_words().len());
}

#[test]
fn double_precision_f32_store_has_a_recoverable_native_store() {
    let bytes = &[0xd9, 0xe8, 0xd9, 0x18, 0xc3];
    let extended = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    let double = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            x87_precision: X87Precision::Double,
            ..TranslationOptions::default()
        },
    );
    let memory_faults = |output: &super::output::Aarch64CompileOutput| {
        output
            .faults
            .iter()
            .filter(|fault| matches!(fault.kind(), CompiledFaultKind::Memory(_)))
            .count()
    };
    assert!(memory_faults(&double) >= 2);
    assert!(
        double
            .faults
            .iter()
            .any(|fault| fault.guest_ip() == 0x1002
                && matches!(fault.kind(), CompiledFaultKind::Memory(_)))
    );
    assert!(memory_faults(&double) <= memory_faults(&extended));
}

#[test]
fn double_precision_x87_window_virtualizes_and_emits_recovery() {
    let bytes = &[
        0xd9, 0x00,
        0xd8, 0x01,
        0xd8, 0x0a,
        0xd9, 0x1b,
        0xc3,
    ];
    let extended = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    let double = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            x87_precision: X87Precision::Double,
            ..TranslationOptions::default()
        },
    );
    assert!(double.code_words().len() * 2 < extended.code_words().len());
    assert!(
        double
            .recovery_values
            .iter()
            .any(|v| matches!(v.slot(), aarch64_ir::StateSlot::X87Slot(7)))
    );
    assert!(
        double
            .recovery_values
            .iter()
            .any(|v| v.slot() == aarch64_ir::StateSlot::X87Meta)
    );
}

#[test]
fn double_precision_x87_window_allows_dead_relative_read() {
    let bytes = &[0xd9, 0xc9, 0xdd, 0xd8, 0xc3];
    let double = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            x87_precision: X87Precision::Double,
            ..TranslationOptions::default()
        },
    );
    assert!(!double.code_words().is_empty());
}

#[test]
fn double_precision_x87_window_forwards_fstp_to_fld_same_slot() {
    let bytes = &[
        0xd9, 0x45, 0xfc,
        0xd9, 0x41, 0x30,
        0xd8, 0x48, 0x30,
        0xde, 0xc1,
        0xd9, 0x5d, 0xfc,
        0xd9, 0x45, 0xfc,
        0xd9, 0x41, 0x34,
        0xd8, 0x48, 0x34,
        0xde, 0xe9,
        0xd9, 0x5d, 0xfc,
        0xc3,
    ];
    let output = compile_with(
        bytes,
        CompileRequest::new(0x1000).with_guest_mode(runtime::frontend::GuestMode::X86),
        HostFeatures::RCPC2,
        TranslationOptions {
            x87_precision: X87Precision::Double,
            tso_mode: TsoMode::AcqRel,
            ..TranslationOptions::default()
        },
    );
    let load_faults = output
        .faults
        .iter()
        .filter(|fault| {
            matches!(
                fault.kind(),
                CompiledFaultKind::Memory(m) if m.operation() == aarch64_codegen::MemoryAccessKind::Load
            )
        })
        .count();
    let second_fld_faults = output
        .faults
        .iter()
        .filter(|fault| fault.guest_ip() == 0x100e)
        .count();
    assert_eq!(second_fld_faults, 0);
    assert_eq!(load_faults, 7);
}

#[test]
fn double_precision_x87_window_forwards_across_x87_commit_and_other_block_relaxed_store() {
    let sibling_bytes = &[
        0x85, 0xc0,
        0x74, 0x1a,
        0xd9, 0x45, 0xfc,
        0xd9, 0x41, 0x30,
        0xd8, 0x48, 0x30,
        0xde, 0xc1,
        0xd9, 0x5d, 0xfc,
        0xd9, 0x45, 0xfc,
        0xdb, 0x5d, 0x10,
        0x39, 0x5d, 0x10,
        0xc3,
        0x89, 0x44, 0x24, 0x04,
        0xc3,
    ];
    let sibling = compile_with(
        sibling_bytes,
        CompileRequest::new(0x1000).with_guest_mode(runtime::frontend::GuestMode::X86),
        HostFeatures::RCPC2,
        TranslationOptions {
            x87_precision: X87Precision::Double,
            tso_mode: TsoMode::AcqRel,
            ..TranslationOptions::default()
        },
    );
    assert!(!sibling.faults.iter().any(|fault| fault.guest_ip() == 0x1012));
    assert!(!sibling.faults.iter().any(|fault| fault.guest_ip() == 0x1018));

    let successor_bytes = &[
        0xd9, 0x45, 0xfc,
        0xd9, 0x41, 0x30,
        0xd8, 0x48, 0x30,
        0xde, 0xc1,
        0xd9, 0x5d, 0xfc,
        0xd9, 0x45, 0xfc,
        0xdb, 0x5d, 0x10,
        0x39, 0x5d, 0x10,
        0x7e, 0x05,
        0x89, 0x44, 0x24, 0x04,
        0xc3,
        0xc3,
    ];
    let successor = compile_with(
        successor_bytes,
        CompileRequest::new(0x1000).with_guest_mode(runtime::frontend::GuestMode::X86),
        HostFeatures::RCPC2,
        TranslationOptions {
            x87_precision: X87Precision::Double,
            tso_mode: TsoMode::AcqRel,
            ..TranslationOptions::default()
        },
    );
    assert!(successor.faults.iter().any(|fault| fault.guest_ip() == 0x100e));
    assert!(successor.faults.iter().any(|fault| fault.guest_ip() == 0x1014));
}

fn compile_polled(bytes: &[u8]) -> super::output::Aarch64CompileOutput {
    compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            runtime_capabilities: crate::RuntimeCapabilities {
                interrupt_polling: true,
                ..crate::RuntimeCapabilities::default()
            },
            ..TranslationOptions::default()
        },
    )
}

fn poll_count(output: &super::output::Aarch64CompileOutput) -> usize {
    output
        .code_words()
        .iter()
        .filter(|&&word| word == aarch64_asm::enc::brk(0xcafe))
        .count()
}

#[test]
fn interrupt_polls_leave_code_without_loops_alone() {
    // nop; ret
    assert_eq!(poll_count(&compile_polled(&[0x90, 0xc3])), 0);
    // call +0; ret
    assert_eq!(poll_count(&compile_polled(&[0xe8, 0, 0, 0, 0, 0xc3])), 0);
    // jmp +0x100
    assert_eq!(poll_count(&compile_polled(&[0xe9, 0, 1, 0, 0])), 0);
}

#[test]
fn interrupt_polls_cover_what_can_leave_a_loop() {
    // An indirect jump can go backward.
    let output = compile_polled(&[0xff, 0xe0]); // jmp rax
    assert_eq!(poll_count(&output), 1);
    let body = output.body_word_offset() as usize;
    let words = output.code_words();
    let trap = poll_trap_target(words, body + 1)
        .unwrap_or_else(|| panic!("the poll must branch to its trap"));
    assert_eq!(words[trap], aarch64_asm::enc::brk(0xcafe));
    assert_eq!(output.statepoints()[0].word_offset(), 0);
    assert_eq!(output.statepoints()[0].guest_ip(), 0x1000);
    assert!(output.statepoints().iter().any(|point| {
        point.word_offset() as usize == trap - body && point.guest_ip() == 0x1000
    }));
    // So can a direct jump out of the superblock to a lower address.
    assert_eq!(
        poll_count(&compile_polled(&[0xe9, 0x00, 0xff, 0xff, 0xff])),
        1
    );
}

/// Returns the word a poll's `cbnz` at `branch` jumps to.
fn poll_trap_target(words: &[u32], branch: usize) -> Option<usize> {
    let word = *words.get(branch)?;
    if word & 0xff00_0000 != 0x3500_0000 {
        return None;
    }
    let offset = (((word >> 5) & 0x7_ffff) << 13) as i32 >> 13;
    branch.checked_add_signed(offset as isize)
}

#[test]
fn interrupt_poll_keeps_its_trap_off_the_loop_path() {
    let bytes = [
        0xb8, 0x00, 0x00, 0x00, 0x00, // mov eax,0
        0x83, 0xc0, 0x01, // loop: add eax,1
        0xff, 0xc9, // dec ecx
        0x75, 0xf9, // jnz loop
        0xc3, // ret
    ];
    let options = TranslationOptions {
        runtime_capabilities: crate::RuntimeCapabilities {
            interrupt_polling: true,
            ..crate::RuntimeCapabilities::default()
        },
        ..TranslationOptions::default()
    };
    let mut output = compile_with(
        &bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options,
    );
    let words = output.code_words().to_vec();
    let trap = aarch64_asm::enc::brk(0xcafe);
    let traps = (0..words.len())
        .filter(|&index| words[index] == trap)
        .collect::<Vec<_>>();
    assert_eq!(traps.len(), 1, "the loop header polls");
    for &index in &traps {
        let previous = words[index - 1] & 0x7f00_0000;
        assert!(
            previous != 0x3400_0000 && previous != 0x3500_0000,
            "a poll must not branch around an inline trap"
        );
        assert_eq!(
            (0..words.len())
                .filter(|&branch| poll_trap_target(&words, branch) == Some(index))
                .count(),
            1,
            "each trap is reached only from its poll"
        );
    }

    let entry = 0x20_0000;
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        options,
        runtime::platform::native_platform(),
    );
    Backend::on_code_published(&backend, &mut output, entry);
    let mut resumed = traps
        .iter()
        .map(|&index| {
            let mut context = GuestContext::default();
            backend
                .recover_signal(entry + index as u64 * 4, &PinnedMachineState, &mut context)
                .unwrap_or_else(|error| panic!("poll recovery failed: {error:?}"))
                .unwrap_or_else(|| panic!("a poll trap must have a resumable state"));
            context.rip
        })
        .collect::<Vec<_>>();
    resumed.sort_unstable();
    assert_eq!(resumed, [0x1005]);
}

#[test]
fn interrupt_poll_is_emitted_at_an_internal_backedge_target() {
    let output = compile_with(
        &[
            0xc7, 0x05, 0x9e, 0x39, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, // mov [rip+], 1
            0x83, 0x3d, 0xa7, 0x39, 0x00, 0x00, 0x00, // cmp [rip+], 0
            0x75, 0x1d, // jne exit
            0x66, 0x66, 0x66, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00,
            0x00, // nop
            0x48, 0xff, 0x05, 0x89, 0x39, 0x00, 0x00, // inc [rip+]
            0x83, 0x3d, 0x8a, 0x39, 0x00, 0x00, 0x00, // cmp [rip+], 0
            0x74, 0xf0, // je loop
            0x31, 0xc0, // xor eax, eax
            0xc3, // ret
        ],
        CompileRequest::new(0x1000).with_budget(BlockBudget {
            instruction_limit: 64,
            block_limit: 16,
        }),
        HostFeatures::empty(),
        TranslationOptions {
            runtime_capabilities: crate::RuntimeCapabilities {
                interrupt_polling: true,
                ..crate::RuntimeCapabilities::default()
            },
            ..TranslationOptions::default()
        },
    );
    let polls = output
        .code_words()
        .iter()
        .filter(|&&word| word == aarch64_asm::enc::brk(0xcafe))
        .count();

    assert_eq!(polls, 1);
}

#[test]
fn interrupt_polls_add_only_their_own_words_to_a_loop() {
    let bytes = [
        0xb8, 0x00, 0x00, 0x00, 0x00, // mov eax,0
        0x0f, 0xb6, 0x13, // loop: movzx edx, byte [rbx]
        0x01, 0xd0, // add eax,edx
        0x48, 0xff, 0xc3, // inc rbx
        0x49, 0x83, 0xe8, 0x01, // sub r8,1
        0x75, 0xf2, // jne loop
        0xc3, // ret
    ];
    let compile_loop = |interrupt_polling| {
        compile_with(
            &bytes,
            CompileRequest::new(0x1000),
            HostFeatures::empty(),
            TranslationOptions {
                runtime_capabilities: crate::RuntimeCapabilities {
                    interrupt_polling,
                    ..crate::RuntimeCapabilities::default()
                },
                ..TranslationOptions::default()
            },
        )
    };
    let polled = compile_loop(true);
    let plain = compile_loop(false);
    let polls = polled
        .code_words()
        .iter()
        .filter(|&&word| word == aarch64_asm::enc::brk(0xcafe))
        .count();

    assert_eq!(polls, 1, "the loop header polls");
    // A doorbell load, an untaken branch and an out-of-line trap per poll:
    // polls must not force flag materialization into the loop.
    assert_eq!(
        polled.code_words().len() - plain.code_words().len(),
        polls * 3
    );
}

#[test]
fn reports_instruction_fetch_at_executable_boundary() {
    for bytes in [
        &[0x48, 0xb8][..], // mov rax, imm64
        &[0x44, 0x0f][..], // incomplete REX-prefixed opcode
    ] {
        assert!(matches!(
            compile_error(bytes),
            crate::BackendError::InstructionFetch {
                rip: 0x1000,
                fault_address,
                error: FrontendMemoryError::Unmapped,
            } if fault_address == 0x1000 + bytes.len() as u64
        ));
    }
}

/// Code split into two executable ranges at `split`, with `tail` reported
/// for addresses from `split` on.
struct SplitCode<'a> {
    code: Code<'a>,
    split: u64,
    tail: Result<(), FrontendMemoryError>,
    guarded_tail: bool,
}

impl CodeSource for SplitCode<'_> {
    fn target_requires_code_validation(&self, guest_rip: u64) -> bool {
        self.guarded_tail && guest_rip >= self.split
    }

    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let range = self.code.query_executable_range(guest_rip)?;
        if guest_rip < self.split {
            Ok(ExecutableRange {
                start: range.start,
                end: self.split,
            })
        } else {
            self.tail.map(|()| ExecutableRange {
                start: self.split,
                end: range.end,
            })
        }
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        self.code.read_code(guest_rip, dst)
    }
}

fn compile_split(
    bytes: &[u8],
    split: usize,
    tail: Result<(), FrontendMemoryError>,
    request: CompileRequest,
) -> Result<super::output::Aarch64CompileOutput, crate::BackendError> {
    let rip = 0x1000;
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    backend.compiler().compile(
        request,
        &SplitCode {
            code: Code { rip, bytes },
            split: rip + split as u64,
            tail,
            guarded_tail: false,
        },
    )
}

#[test]
fn decodes_instruction_spanning_adjacent_executable_ranges() {
    let bytes = [
        0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8,    // mov rax, imm64
        0xc3, // ret
    ];
    for split in [1, 2, 9] {
        let output = compile_split(&bytes, split, Ok(()), CompileRequest::new(0x1000))
            .unwrap_or_else(|error| panic!("split at {split} failed: {error}"));

        assert_eq!(output.instruction_count, 1, "split at {split}");
        assert_eq!(output.guest_end(), 0x100a, "split at {split}");
    }

    let output = compile_split(
        &bytes,
        2,
        Ok(()),
        CompileRequest::new(0x1000).with_code_validation(CodeValidation::Entry),
    )
    .unwrap_or_else(|error| panic!("guarded split failed: {error}"));
    let version = output
        .code_version()
        .unwrap_or_else(|| panic!("guarded compilation must retain its source version"));

    assert_eq!(version.ranges().len(), 1);
    assert_eq!(version.ranges()[0].guest_start(), 0x1000);
    assert_eq!(version.ranges()[0].bytes(), &bytes[..10]);
}

#[test]
fn reports_instruction_fetch_into_non_executable_range() {
    let bytes = [0x48, 0xb8, 1, 2, 3, 4, 5, 6, 7, 8, 0xc3];
    let error = compile_split(
        &bytes,
        2,
        Err(FrontendMemoryError::NotExecutable),
        CompileRequest::new(0x1000),
    )
    .expect_err("an instruction must not run into a non-executable range");

    assert!(matches!(
        error,
        crate::BackendError::InstructionFetch {
            rip: 0x1000,
            fault_address: 0x1002,
            error: FrontendMemoryError::NotExecutable,
        }
    ));
}

#[test]
fn guarded_decode_stops_after_first_memory_write() {
    let bytes = [
        0xb8, 1, 0, 0, 0, // mov eax,1
        0x89, 0x03, // mov [rbx],eax
        0x83, 0xc0, 1, // add eax,1
    ];
    let output = compile_request(
        &bytes,
        CompileRequest::new(0x1000).with_code_validation(CodeValidation::Entry),
    );
    let version = output
        .code_version()
        .unwrap_or_else(|| panic!("guarded compilation must retain its source version"));

    assert_eq!(output.instruction_count, 2);
    assert_eq!(version.ranges().len(), 1);
    assert_eq!(version.ranges()[0].guest_start(), 0x1000);
    assert_eq!(version.ranges()[0].bytes(), &bytes[..7]);
    assert_eq!(output.entrypoints()[0].linked_offset, 12);
    assert_eq!(output.entrypoints().len(), 1);
}

#[test]
fn guarded_backward_store_exits_to_the_primary_entry() -> Result<(), crate::BackendError> {
    use aarch64_ir::{ExitReason, ExitTarget, TerminatorKind};

    let bytes = [
        0xb8, 0x11, 0, 0, 0, 0x85, 0xc9, 0x74, 0x0b, 0x80, 0x35, 0xf1, 0xff, 0xff, 0xff, 0x33,
        0xff, 0xc9, 0xeb, 0xec, 0xc3,
    ];
    let request = CompileRequest::new(0x1010)
        .with_code_validation(CodeValidation::Entry)
        .with_budget(BlockBudget {
            instruction_limit: 32,
            block_limit: 8,
        });
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let source = Code {
        rip: 0x1000,
        bytes: &bytes,
    };
    let compiler = backend.compiler();
    let ir = compiler.lift(request, &source)?;
    let store = ir
        .blocks()
        .filter_map(|(_, block)| block.terminator())
        .find(|term| {
            term.source()
                .and_then(|id| ir.source(id))
                .is_some_and(|source| source.ip() == 0x1009)
        });
    assert_eq!(
        store.map(|term| term.kind()),
        Some(TerminatorKind::Exit {
            reason: ExitReason::Direct,
            target: ExitTarget::Guest(0x1010),
        })
    );

    let output = compiler.compile(request, &source)?;
    assert_eq!(output.instruction_count, 7);
    let [entry] = output.entrypoints() else {
        panic!("expected only the guarded primary entry");
    };
    assert_eq!(entry.guest_rip, 0x1010);
    assert!(entry.allow_direct_link());
    assert_eq!(entry.cache_offset, entry.linked_offset);
    assert_eq!(entry.linked_offset, 12);
    assert!(entry.linked_offset < output.body_word_offset() * 4);
    let [link] = output.pending_links.as_slice() else {
        panic!("expected a single link from the store");
    };
    assert_eq!(link.exit_rip, 0x1009);
    assert_eq!(link.exit_tag, runtime::execution::ExitTag::Fallthrough);
    assert_eq!(link.target_rip, entry.guest_rip);
    let unchecked =
        compiler.compile(request.with_code_validation(CodeValidation::None), &source)?;
    assert!(unchecked.pending_links.is_empty());
    Ok(())
}

#[test]
fn budget_and_range_cuts_exit_to_an_existing_block() -> Result<(), crate::BackendError> {
    for bytes in [
        &[0x90, 0xeb, 0xfd][..],
        &[0xeb, 0, 0xeb, 0xfc],
        &[0x75, 0, 0xeb, 0xfc],
    ] {
        let split = bytes.len() - 2;
        let primary = 0x1000 + split as u64;
        let request = CompileRequest::new(primary);
        let budget = compile_request(
            bytes,
            request.with_budget(BlockBudget {
                instruction_limit: 2,
                block_limit: 8,
            }),
        );
        assert!(budget.cut_at_budget());
        let range = compile_split(bytes, split, Ok(()), request)?;
        assert!(!range.cut_at_budget());
        for output in [budget, range] {
            let [link] = output.pending_links.as_slice() else {
                panic!("expected a direct exit at the decode limit");
            };
            assert_eq!((link.exit_rip, link.target_rip), (0x1000, primary));
        }
        assert!(compile_request(bytes, request).pending_links.is_empty());
    }
    Ok(())
}

#[test]
fn division_fallthrough_obeys_target_validation() -> Result<(), crate::BackendError> {
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    for divisor in [0x30, 0x38] {
        let bytes = [0xf7, divisor, 0xc3];
        for (validation, guarded_tail, external) in [
            (CodeValidation::None, false, false),
            (CodeValidation::Entry, false, false),
            (CodeValidation::None, true, true),
            (CodeValidation::Entry, true, false),
        ] {
            let source = SplitCode {
                code: Code {
                    rip: 0x1000,
                    bytes: &bytes,
                },
                split: 0x1002,
                tail: Ok(()),
                guarded_tail,
            };
            let request = CompileRequest::new(0x1000).with_code_validation(validation);
            let output = backend.compiler().compile(request, &source)?;
            if external {
                assert_eq!(output.instruction_count, 1);
                assert_eq!(output.pending_links.len(), 1);
                assert_eq!(output.pending_links[0].target_rip, source.split);
            } else {
                assert_eq!(output.instruction_count, 2);
                assert!(output.pending_links.is_empty());
            }
        }
    }
    Ok(())
}

#[test]
fn guarded_decode_follows_direct_branch_chain() {
    let bytes = [
        0xe9, 5, 0, 0, 0, // jmp 0x100a
        0xcc, 0xcc, 0xcc, 0xcc, 0xcc, // unreachable padding
        0xe9, 5, 0, 0, 0, // jmp 0x1014
        0xcc, 0xcc, 0xcc, 0xcc, 0xcc, // unreachable padding
        0xc3, // ret
    ];
    let output = compile_request(
        &bytes,
        CompileRequest::new(0x1000)
            .with_code_validation(CodeValidation::Entry)
            .with_budget(BlockBudget {
                instruction_limit: 32,
                block_limit: 8,
            }),
    );
    let version = output
        .code_version()
        .unwrap_or_else(|| panic!("guarded compilation must retain its source version"));

    assert_eq!(output.instruction_count, 3);
    assert_eq!(version.ranges().len(), 3);
    assert_eq!(version.ranges()[0].guest_start(), 0x1000);
    assert_eq!(version.ranges()[0].bytes(), &bytes[..5]);
    assert_eq!(version.ranges()[1].guest_start(), 0x100a);
    assert_eq!(version.ranges()[1].bytes(), &bytes[10..15]);
    assert_eq!(version.ranges()[2].guest_start(), 0x1014);
    assert_eq!(version.ranges()[2].bytes(), &bytes[20..21]);
    assert_eq!(output.entrypoints().len(), 1);
}

#[test]
fn guarded_decode_does_not_publish_call_fallthrough() {
    let bytes = [
        0xe8, 0, 0, 0, 0,    // call 0x1005
        0xc3, // ret
    ];
    let output = compile_request(
        &bytes,
        CompileRequest::new(0x1000)
            .with_code_validation(CodeValidation::Entry)
            .with_budget(BlockBudget {
                instruction_limit: 32,
                block_limit: 8,
            }),
    );
    let version = output
        .code_version()
        .unwrap_or_else(|| panic!("guarded compilation must retain its source version"));

    assert_eq!(output.instruction_count, 1);
    assert_eq!(version.ranges().len(), 1);
    assert_eq!(version.ranges()[0].guest_start(), 0x1000);
    assert_eq!(version.ranges()[0].bytes(), &bytes[..5]);
    assert_eq!(output.entrypoints().len(), 1);
}

#[test]
fn vector_fp_skips_status_reconstruction() {
    let bytes = [
        0xc4, 0x41, 0x7d, 0x5b, 0xc9, // vcvtps2dq ymm9,ymm9
        0xc5, 0xec, 0xc2, 0xd0, 0x02, // vcmpleps ymm2,ymm2,ymm0
    ];
    let request = CompileRequest::new(0x1000);
    let output = compile_with(
        &bytes,
        request,
        HostFeatures::FRINTTS,
        TranslationOptions::default(),
    );

    assert!(output.faults.is_empty());
    assert!(!output.code_words().iter().any(|word| {
        matches!(
            word & !0x1f,
            0xd53b_4200 // mrs Xn, NZCV
                | 0xd51b_4200 // msr NZCV, Xn
        )
    }));
}

#[test]
fn vector_fp_to_signed_preserves_x86_overflow_result() {
    let bytes = [
        0xc4, 0x41, 0x7d, 0x5b, 0xc9, // vcvtps2dq ymm9,ymm9
        0xc3, // ret
    ];
    let request = CompileRequest::new(0x1000);
    let output = compile_with(
        &bytes,
        request,
        HostFeatures::empty(),
        TranslationOptions::default(),
    );

    assert!(!output.code_words().is_empty());
}

#[test]
fn fixed_vector_rounding_does_not_rewrite_fpcr() {
    let bytes = [
        0xc4, 0xe3, 0x7d, 0x08, 0xc0, 0x01, // vroundps ymm0,ymm0,floor
        0xc3, // ret
    ];
    let request = CompileRequest::new(0x1000);
    let output = compile_with(
        &bytes,
        request,
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    let fpcr_access = |word: &u32| {
        matches!(
            *word & !0x1f,
            0xd53b_4400 // mrs Xn,FPCR
                | 0xd51b_4400 // msr FPCR,Xn
        )
    };

    assert!(!output.code_words().iter().any(fpcr_access));
}

#[test]
fn packed_fma_chain_fits_with_software_denormal_checks() {
    let bytes = [0xc4, 0xe2, 0x71, 0x98, 0xc2].repeat(96); // vfmadd132ps xmm0,xmm1,xmm2
    let output = compile_with(
        &bytes,
        CompileRequest::new(0x1000).with_budget(BlockBudget {
            instruction_limit: 96,
            block_limit: 1,
        }),
        HostFeatures::AVX | HostFeatures::FMA3,
        TranslationOptions {
            simd_denormal_exceptions: true,
            ..TranslationOptions::default()
        },
    );
    assert_eq!(output.instruction_count, 96);
}

#[test]
fn scalar_fp_to_signed_skips_status_transaction() {
    let bytes = [
        0xf2, 0x48, 0x0f, 0x2c, 0xc0, // cvttsd2si rax,xmm0
        0xc3, // ret
    ];
    let request = CompileRequest::new(0x1000);
    let output = compile_with(
        &bytes,
        request,
        HostFeatures::FRINTTS,
        TranslationOptions::default(),
    );

    let fpsr_access = |word: &u32| {
        matches!(
            *word & !0x1f,
            0xd53b_4420 // mrs Xn,FPSR
                | 0xd51b_4420 // msr FPSR,Xn
        )
    };
    assert!(!output.code_words().iter().any(fpsr_access));
    let nzcv_access = |word: &u32| {
        matches!(
            *word & !0x1f,
            0xd53b_4200 // mrs Xn,NZCV
                | 0xd51b_4200 // msr NZCV,Xn
        )
    };
    assert!(!output.code_words().iter().any(nzcv_access));
}

#[test]
fn selected_low_word_view_emits_no_host_instruction() {
    let output = compile(&[
        0x31, 0xc0, // xor eax,eax
        0xb9, 0x00, 0xca, 0x9a, 0x3b, // mov ecx,1000000000
        0x89, 0xca, // mov edx,ecx
        0x83, 0xe2, 0x01, // and edx,1
        0x01, 0xd0, // add eax,edx
        0x83, 0xe9, 0x01, // sub ecx,1
        0x75, 0xf4, // jne to mov edx,ecx
        0xc3, // ret
    ]);

    assert!(
        output
            .source_map()
            .iter()
            .all(|source| source.guest_ip() != 0x1007),
        "a selected W-register view must not emit a standalone zero extension",
    );
}

#[test]
fn selected_scalar_input_stops_at_widening_register_view() {
    let output = compile(&[
        0xb8, 0x78, 0x56, 0x34, 0x12, // mov eax,0x12345678
        0xb0, 0x12, // mov al,0x12
        0x83, 0xc0, 0x01, // add eax,1
        0xc3, // ret
    ]);

    assert!(!output.code_words().is_empty());
}

#[test]
fn zero_rhs_adc_uses_one_conditional_increment() {
    let bytes = [
        0x3c, 0x02, // cmp al,2
        0x48, 0x83, 0xd1, 0x00, // adc rcx,0
        0x84, 0xc0, // test al,al
        0xc3, // ret
    ];
    let output = compile(&bytes);
    let precise = compile_precise_fault_flags(&bytes);
    let registers = 0x1f | (0x1f << 5) | (0x1f << 16);
    let csinc = enc::csinc(1, 0, 0, 0, 2) & !registers;
    let contains_csinc = |output: &super::output::Aarch64CompileOutput| {
        output
            .code_words()
            .iter()
            .any(|word| *word & !registers == csinc)
    };

    assert!(contains_csinc(&output));
    assert!(!contains_csinc(&precise));
}

#[test]
fn strict_simd_alignment_emits_general_protection_check() {
    let bytes = [0x0f, 0x29, 0x45, 0x90]; // movaps [rbp - 0x70], xmm0
    let request = CompileRequest::new(0x1000);
    let relaxed = compile_with(
        &bytes,
        request,
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    let strict = compile_with(
        &bytes,
        request,
        HostFeatures::empty(),
        TranslationOptions {
            strict_simd_alignment: true,
            ..TranslationOptions::default()
        },
    );

    assert!(
        !relaxed
            .faults
            .iter()
            .any(|fault| matches!(fault.kind(), CompiledFaultKind::Trap(_)))
    );
    assert!(
        strict
            .faults
            .iter()
            .any(|fault| matches!(fault.kind(), CompiledFaultKind::Trap(_)))
    );
}

#[test]
fn allocates_packed_flags_produced_by_x87_compare() {
    let output = compile(&[
        0xdf, 0xe9, // fucomip st(0), st(1)
        0xc3, // ret
    ]);

    assert!(!output.code_words().is_empty());
}

#[test]
fn overwritten_carry_does_not_need_its_producer() {
    // Each `bts` merges a fresh CF over the previous flags, so the first one's
    // CF is dead. Scheduling drops the value behind it, and publishing the
    // guest flags at the exit must not ask for it anyway.
    let output = compile(&[
        0x0f, 0xab, 0xc2, // bts edx, eax
        0x0f, 0xab, 0xc1, // bts ecx, eax
        0xc3, // ret
    ]);

    assert!(!output.code_words().is_empty());
}

#[test]
fn overwritten_carry_does_not_need_its_producer_for_recovery() {
    // Same chain, but a faulting store captures the merged flags in a
    // statepoint, so the recovery recipe walks the merge chain too.
    let output = compile(&[
        0x0f, 0xab, 0xc2, // bts edx, eax
        0x0f, 0xab, 0xc1, // bts ecx, eax
        0x89, 0x16, // mov [rsi], edx
        0xc3, // ret
    ]);

    assert!(!output.statepoints.is_empty());
}

#[test]
fn recovery_only_multiply_operands_are_spilled() {
    let output = compile_precise_fault_flags(&[
        0x6b, 0x52, 0x68, 0x00, // imul edx, dword [rdx + 0x68], 0
        0x4c, 0x8b, 0x44, 0x24, 0x50, // mov r8, [rsp + 0x50]
        0x48, 0x03, 0xc3, // add rax, rbx
        0xc3, // ret
    ]);

    assert!(
        output
            .flag_recipes()
            .iter()
            .any(|recipe| matches!(recipe, CompiledFlags::SignedMultiply { bits: 32, .. }))
    );
}

#[test]
fn register_bit_test_uses_native_shift_mask_and_direct_rmif() {
    let bytes = [
        0xb9, 0x98, 0xfb, 0xff, 0xff, // mov ecx,0xfffffb98
        0x0f, 0xa3, 0xc1, // bt ecx,eax
        0x72, 0x10, // jb outside the supplied window
    ];
    let ir = lift(&bytes);
    assert!(
        !ir.instructions()
            .any(|(_, instruction)| instruction.opcode() == Opcode::And),
        "32-bit BT register indices should use the native variable-shift mask"
    );

    let output = compile_with(
        &bytes,
        CompileRequest::new(0x1000),
        HostFeatures::FLAGM,
        TranslationOptions::default(),
    );
    const RMIF_REGISTER_MASK: u32 = 0x1f << 5;
    let direct_carry = enc::rmif(0, 63, 0b0010) & !RMIF_REGISTER_MASK;
    assert_eq!(
        output
            .code_words()
            .iter()
            .filter(|word| **word & !RMIF_REGISTER_MASK == direct_carry)
            .count(),
        1,
        "BT should transfer shifted bit zero directly into native carry"
    );
}

#[test]
fn mxcsr_read_starts_a_new_compilation_unit() {
    let output = compile(&[
        0x0f, 0x58, 0xc1, // addps xmm0, xmm1
        0x0f, 0xae, 0x1c, 0x24, // stmxcsr [rsp]
        0xc3, // ret
    ]);

    assert_eq!(output.instruction_count, 1);
    assert_eq!(output.guest_end, 0x1003);
    assert!(
        output
            .pending_links
            .iter()
            .any(|link| link.target_rip == 0x1003)
    );
}

#[test]
fn conditional_backedge_stays_inside_the_superblock() {
    let output = compile(&[
        0x90, // nop
        0x85, 0xc9, // test ecx, ecx
        0x74, 0xfc, // je 0x1001
    ]);

    assert!(
        output
            .pending_links
            .iter()
            .all(|link| link.target_rip != 0x1001)
    );
    assert!(
        output
            .pending_links
            .iter()
            .any(|link| link.target_rip == 0x1005)
    );
}

#[test]
fn flags_phi_compiles_across_narrow_compare_backedge() {
    let output = compile(&[
        0x38, 0xd8, // cmp al, bl
        0x74, 0x06, // je exit
        0x73, 0x04, // join: jae exit
        0x38, 0xd1, // cmp cl, dl
        0x75, 0xfa, // jne join
        0xc3, // exit: ret
    ]);

    assert!(!output.code_words().is_empty());
}

#[test]
fn forward_invalid_target_is_compiled_as_a_trap() {
    let output = compile(&[
        0x85, 0xc0, // test eax,eax
        0x74, 0x01, // je 0x1005
        0xc3, // ret
        0x0f, 0xff, // invalid opcode
        0xc3, // ret
    ]);

    assert_eq!(output.instruction_count, 4);
    assert!(
        output
            .pending_links
            .iter()
            .all(|link| link.target_rip != 0x1005)
    );
}

#[test]
fn vmcall_and_vmmcall_compile_as_invalid_opcode_traps() {
    for bytes in [
        &[0x0f, 0x01, 0xc1][..], // vmcall
        &[0x0f, 0x01, 0xd9][..], // vmmcall
    ] {
        let ir = lift(bytes);
        assert!(matches!(
            ir.block(ir.entry())
                .and_then(|block| block.terminator())
                .map(|terminator| terminator.kind()),
            Some(aarch64_ir::TerminatorKind::Exit {
                reason: aarch64_ir::ExitReason::Trap(aarch64_ir::TrapKind::InvalidOpcode),
                ..
            })
        ));

        let output = compile(bytes);
        assert_eq!(output.instruction_count, 1);
        assert!(!output.code_words().is_empty());
        assert!(output.pending_links.is_empty());
    }
}

#[test]
fn call_continuation_uses_its_inline_external_entry() {
    let output = compile_multiblock(&[
        0x85, 0xc0, // test eax,eax
        0x74, 0x05, // je 0x1009
        0xe8, 0x17, 0x00, 0x00, 0x00, // call 0x1020
        0xc3, // ret
    ]);

    assert!(
        output
            .pending_links
            .iter()
            .all(|link| link.target_rip != 0x1009),
        "a continuation already present in the unit must not need another link site"
    );
    let continuation = CompileOutput::entrypoints(&output)
        .iter()
        .find(|entry| entry.guest_rip == 0x1009)
        .unwrap_or_else(|| panic!("call continuation must be externally addressable"));
    assert!(
        continuation.linked_offset < output.epilogue_offset,
        "the return PC must use the inline external block entry"
    );
    assert!(
        continuation.dispatcher_offset >= output.epilogue_offset,
        "runtime dispatch keeps a distinct cold entry"
    );
    assert_eq!(
        CompileOutput::covered_ranges(&output),
        &[runtime::memory::GuestRange {
            start: 0x1000,
            end: 0x100a,
        }]
    );
    let call = output
        .pending_links
        .iter()
        .find(|link| link.target_rip == 0x1020)
        .unwrap_or_else(|| panic!("direct call must remain linkable"));

    assert_eq!(call.exit_rip, 0x1004);
}

#[test]
fn adjacent_call_return_skips_the_extra_branch() {
    for precise in [false, true] {
        let mut options = TranslationOptions::default();
        options.runtime_capabilities.callret_guard_pages = true;
        options.semantics.precise_faults = precise;
        let mut output = compile_with(
            &[
                0x85, 0xc0, // test eax,eax
                0x74, 0x05, // je 0x1009
                0xe8, 0x17, 0, 0, 0,    // call 0x1020
                0xc3, // ret
            ],
            CompileRequest::new(0x1000).with_budget(BlockBudget {
                instruction_limit: 256,
                block_limit: 64,
            }),
            HostFeatures::empty(),
            options,
        );
        let call = output
            .pending_links
            .iter()
            .find(|link| link.target_rip == 0x1020)
            .unwrap_or_else(|| panic!("direct call must remain linkable"));
        let landing = call.site_offset as usize / 4 + 1;
        assert_eq!(output.code_words()[landing], enc::nop());
        let site = output.call_returns[0];
        assert_eq!(site.word_offset as usize, landing);
        assert_eq!(site.guest_ip, 0x1009);
        let target = CompileOutput::entrypoints(&output)
            .iter()
            .find(|entry| entry.guest_rip == 0x1009)
            .unwrap_or_else(|| panic!("return entry must remain available"));
        assert_eq!(target.linked_offset as usize / 4, landing + 1);

        let entry = 0x20_0000;
        let backend = Aarch64Backend::new(
            HostFeatures::empty(),
            options,
            runtime::platform::native_platform(),
        );
        Backend::on_code_published(&backend, &mut output, entry);
        let mut context = GuestContext::default();
        let restored = backend
            .recover_signal(
                entry + u64::from(site.word_offset) * 4,
                &PinnedMachineState,
                &mut context,
            )
            .unwrap_or_else(|error| panic!("return state recovery failed: {error:?}"))
            .unwrap_or_else(|| panic!("return NOP must have a resumable state"));
        assert_eq!(context.rip, 0x1009);
        assert_eq!(context.gpr[0], 7);
        assert_eq!(context.arithmetic_flags & 1, 1);
        assert_eq!(restored.frame_bytes, 0);
    }
}

#[test]
fn return_uses_inline_shadow_stack_fast_path() {
    let output = compile(&[0xc3]);
    let source = output
        .source_map()
        .iter()
        .find(|entry| entry.guest_ip() == 0x1000)
        .unwrap_or_else(|| panic!("RET must have a source-map entry"));
    let start = source.word_offset() as usize;
    let words = output
        .code_words()
        .get(start..start + 6)
        .unwrap_or_else(|| panic!("RET fast path is incomplete"));
    let target = words[0] & 31;
    let scratch = u32::from(JIT_ABI.runtime.resolver_scratch);
    let transfer = u32::from(JIT_ABI.runtime.transfer);
    let return_reg = if target == 30 { transfer } else { 30 };

    assert_eq!(
        words[0],
        enc::ldr_post(1, target, u32::from(JIT_ABI.guest.gprs[4]), 8)
    );
    assert_eq!(
        words[1],
        enc::ldp_post(1, scratch, return_reg, u32::from(JIT_ABI.shadow_stack), 2,)
    );
    assert_eq!(words[2] & 0xff00_001f, enc::cbz(1, return_reg, 0));
    assert_eq!(
        words[3],
        enc::sub_shifted(1, scratch, scratch, target, 0, 0)
    );
    assert_eq!(words[4] & 0xff00_001f, enc::cbnz(1, scratch, 0));
    assert_eq!(words[5], enc::ret(return_reg));

    let branch_target = |site: usize, word: u32| {
        let delta = ((word as i32) << 8) >> 13;
        site.checked_add_signed(delta as isize)
            .unwrap_or_else(|| panic!("RET miss branch target is invalid"))
    };
    let empty_fallback = branch_target(start + 2, words[2]);
    let mismatch_fallback = branch_target(start + 4, words[4]);
    let end_load = enc::ldr_uoff(
        1,
        u32::from(JIT_ABI.shadow_stack),
        u32::from(JIT_ABI.context),
        (GuestContextLayout::CALLRET_STACK_END / 8) as u32,
    );

    assert_eq!(empty_fallback, mismatch_fallback);
    let fallback = &output.code_words()[empty_fallback..];
    assert_eq!(fallback[0], enc::orr_shifted(1, transfer, 31, target, 0, 0));
    assert_eq!(fallback[1], enc::movz(1, 30, 0x1000, 0));
    assert_eq!(
        fallback[2],
        enc::ldr_uoff(
            1,
            scratch,
            u32::from(JIT_ABI.context),
            (GuestContextLayout::JIT_RETURN_CACHE_ENTRY / 8) as u32,
        )
    );
    assert_eq!(fallback[3], enc::br(scratch));

    let stubs = super::RuntimeStubs::new(HostFeatures::empty());
    let shared = (stubs.return_cache_entry(0) / 4) as usize;
    assert_eq!(stubs.words()[shared], end_load);
}

#[test]
fn variable_shift_flags_compile_under_call_pressure() {
    let output = compile(&[
        0x48, 0x8b, 0x16, // mov rdx, [rsi]
        0x83, 0xe1, 0x07, // and ecx, 7
        0x4c, 0x63, 0xd8, // movsxd r11, eax
        0xb8, 0xff, 0x00, 0x00, 0x00, // mov eax, 0xff
        0xd3, 0xe0, // shl eax, cl
        0x88, 0x0a, // mov [rdx], cl
        0x48, 0x8b, 0x77, 0x08, // mov rsi, [rdi + 8]
        0x4c, 0x8d, 0x4a, 0x01, // lea r9, [rdx + 1]
        0x89, 0xc3, // mov ebx, eax
        0x4c, 0x89, 0xda, // mov rdx, r11
        0x4c, 0x89, 0xcf, // mov rdi, r9
        0x4c, 0x89, 0x45, 0xd8, // mov [rbp - 0x28], r8
        0x44, 0x89, 0x55, 0xe4, // mov [rbp - 0x1c], r10d
        0x4c, 0x89, 0x5d, 0xe8, // mov [rbp - 0x18], r11
        0xe8, 0x00, 0x00, 0x00, 0x00, // call next instruction
    ]);

    assert!(!output.code_words().is_empty());
}

#[test]
fn source_map_is_available_for_signal_recovery() {
    let bytes = [0x48, 0x89, 0xd8, 0x48, 0x83, 0xc0, 1]; // mov rax, rbx; add rax, 1
    let guest_ips = compile(&bytes)
        .source_map()
        .iter()
        .map(|entry| entry.guest_ip())
        .collect::<Vec<_>>();
    assert_eq!(guest_ips, [0x1003]);
}

#[test]
fn production_entry_registers_locked_exchange_add_probed_handler() {
    let output = compile_with(
        &[
            0xbe, 0x01, 0x00, 0x00, 0xc0, // mov esi, 0xc0000001
            0xf0, 0x41, 0x0f, 0xc1, 0x37, // lock xadd dword ptr [r15], esi
        ],
        CompileRequest::new(0x1000),
        HostFeatures::LSE,
        TranslationOptions::default(),
    );

    let hot = output
        .atomic_slow_paths
        .first()
        .expect("LOCK XADD must publish its unaligned hot site");
    let retry = output
        .atomic_slow_paths
        .get(1)
        .expect("LOCK XADD must publish its probed handler retry");
    let fault = hot.fault_offset as usize / 4;
    let words = output.code_words();
    assert_eq!(words[fault] & 0x3f20_0000, 0x3820_0000);
    assert_ne!(words[fault - 1] & 0x7f00_0000, 0x3400_0000);
    assert!(matches!(
        hot.fallback,
        super::atomic::AtomicFallback::Redirect { .. }
    ));
    assert!(matches!(
        retry.fallback,
        super::atomic::AtomicFallback::Emulate { instruction } if instruction == words[fault]
    ));
    assert!(output.atomic_fallback_offset().is_some());
}

#[test]
fn byte_lock_needs_no_alignment_fallback() {
    let output = compile_with(
        &[
            0xbe, 0x01, 0x00, 0x00, 0x00, // mov esi, 1
            0xf0, 0x41, 0x0f, 0xc0, 0x37, // lock xadd byte ptr [r15], sil
        ],
        CompileRequest::new(0x1000),
        HostFeatures::LSE,
        TranslationOptions::default(),
    );

    assert!(output.atomic_slow_paths.is_empty());
    assert_eq!(output.atomic_fallback_offset(), None);
}

#[test]
fn aligned_atomics_do_not_acquire_a_software_lock() {
    for bytes in [
        &[0xf0, 0x00, 0x07][..],         // lock add [rdi], al
        &[0xf0, 0x66, 0x01, 0x07],       // lock add [rdi], ax
        &[0xf0, 0x01, 0x07],             // lock add [rdi], eax
        &[0x48, 0x87, 0x07],             // xchg [rdi], rax
        &[0xf0, 0x48, 0xf7, 0x1f],       // lock neg qword [rdi]
        &[0xf0, 0x48, 0x0f, 0xb1, 0x0f], // lock cmpxchg [rdi], rcx
        &[0xf0, 0x48, 0x0f, 0xc7, 0x0f], // lock cmpxchg16b [rdi]
    ] {
        let output = compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::LSE,
            TranslationOptions::default(),
        );
        let words = output.code_words();
        let state = u32::from(JIT_ABI.context);
        assert!(
            !words.iter().any(|word| {
                word & !((31 << 16) | (31 << 5)) == enc::casal(3, 0, state, 0)
                    || word & !(31 << 5) == enc::stlr(3, 31, 0)
            }),
            "{bytes:x?}"
        );
    }
}

#[test]
fn production_entry_compiles_locked_compare_exchange() {
    let output = compile_with(
        &[
            0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
            0xbe, 0x02, 0x00, 0x00, 0x00, // mov esi, 2
            0xf0, 0x41, 0x0f, 0xb1, 0x37, // lock cmpxchg dword ptr [r15], esi
        ],
        CompileRequest::new(0x1000),
        HostFeatures::LSE,
        TranslationOptions::default(),
    );

    assert!(!output.atomic_slow_paths.is_empty());
}

#[test]
fn unaligned_atomic_fallbacks_are_independent_of_semantic_profile() {
    let bytes = &[
        0xbe, 0x01, 0x00, 0x00, 0xc0, // mov esi, 0xc0000001
        0xf0, 0x41, 0x0f, 0xc1, 0x37, // lock xadd dword ptr [r15], esi
    ];
    let precise = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE,
        TranslationOptions::default(),
    );
    let performance = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE,
        TranslationOptions {
            semantics: crate::SemanticPolicy::performance(),
            ..TranslationOptions::default()
        },
    );
    assert!(!precise.atomic_slow_paths.is_empty());
    assert!(!performance.atomic_slow_paths.is_empty());
    assert_eq!(performance.code_words().len(), precise.code_words().len());
    assert!(precise.atomic_fallback_offset().is_some());
    assert!(performance.atomic_fallback_offset().is_some());

    let registers = 0x1f | (0x1f << 5) | (0x1f << 10);
    let ldaxp = enc::ldaxp(1, 0, 0, 0) & !registers;
    let has_covering_exclusive = |output: &super::output::Aarch64CompileOutput| {
        output
            .code_words()
            .iter()
            .any(|word| *word & !registers == ldaxp)
    };
    assert!(!has_covering_exclusive(&precise));
    assert!(!has_covering_exclusive(&performance));
}

#[test]
fn dynamic_unaligned_tso_patch_option_controls_unknown_alignment() {
    let bytes = &[0x44, 0x8b, 0x00, 0xc3];
    let dynamic = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    let barriered = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            runtime_capabilities: crate::RuntimeCapabilities {
                dynamic_unaligned_tso_patches: false,
                ..crate::RuntimeCapabilities::default()
            },
            ..TranslationOptions::default()
        },
    );

    let ldar_dword = enc::ldar(2, 0, 0) & !0x3ff;
    assert!(dynamic.tso_patches.is_empty());
    assert!(
        dynamic
            .code_words()
            .iter()
            .any(|word| word & !0x3ff == ldar_dword)
    );
    assert!(!dynamic.code_words().contains(&enc::dmb(0x9)));
    assert!(barriered.tso_patches.is_empty());
    assert!(barriered.code_words().contains(&enc::dmb(0x9)));

    let register_offset = compile_with(
        &[0x44, 0x8b, 0x04, 0x08, 0xc3],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    assert!(register_offset.tso_patches.is_empty());
    assert!(
        register_offset
            .code_words()
            .iter()
            .any(|word| word & !0x3ff == ldar_dword),
        "runtime register offsets use acquire loads patched lazily on alignment fault"
    );
}

#[test]
fn disabled_dynamic_unaligned_tso_patches_use_atomic_helper() {
    let output = compile_with(
        &[
            0x4c, 0x87, 0x30, // xchg qword ptr [rax],r14
            0xc3, // ret
        ],
        CompileRequest::new(0x1000),
        HostFeatures::LSE,
        TranslationOptions {
            runtime_capabilities: crate::RuntimeCapabilities {
                dynamic_unaligned_tso_patches: false,
                ..crate::RuntimeCapabilities::default()
            },
            ..TranslationOptions::default()
        },
    );

    assert!(output.atomic_slow_paths.is_empty());
    assert_eq!(output.atomic_fallback_offset(), None);

    let registers = 0x1f | (0x1f << 5) | (0x1f << 16);
    let swpal_qword = enc::swpal(3, 0, 0, 0) & !registers;
    assert!(
        output
            .code_words()
            .iter()
            .all(|word| word & !registers != swpal_qword),
        "ARM64EC/Wine helper path must not expose unaligned SWPAL to the host signal path"
    );
}

#[cfg(feature = "arm64ec-abi-test")]
#[test]
fn arm64ec_atomic_burst_compiles_with_constrained_scratch() {
    let bytes = &[
        0x89, 0xc1, // mov ecx,eax
        0xf0, 0xff, 0x44, 0x8f, 0x08, // lock inc dword [rdi+rcx*4+8]
        0xf0, 0x4c, 0x0f, 0xc1, 0x44, 0xcf, 0x18, // lock xadd qword [rdi+rcx*8+0x18],r8
        0xf0, 0xff, 0x47, 0x38, // lock inc dword [rdi+0x38]
        0x49, 0x8b, 0x06, // mov rax,[r14]
        0xf0, 0xff, 0x44, 0x8f, 0x10, // lock inc dword [rdi+rcx*4+0x10]
        0xf0, 0x48, 0x0f, 0xc1, 0x44, 0xcf, 0x28, // lock xadd qword [rdi+rcx*8+0x28],rax
        0xf0, 0xff, 0x47, 0x38, // lock inc dword [rdi+0x38]
        0xc3, // ret
    ];
    let mut options = TranslationOptions {
        tso_mode: TsoMode::Relaxed,
        ..TranslationOptions::default()
    };
    options.semantics.precise_faults = true;

    let output = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options,
    );

    assert!(!output.atomic_slow_paths.is_empty());
}

#[cfg(feature = "arm64ec-abi-test")]
#[test]
fn arm64ec_atomic_exchange_compiles_under_live_state_pressure() {
    let bytes = [
        0x48, 0x8b, 0x7c, 0x14, 0x08, 0x48, 0x63, 0xed, 0x48, 0x83, 0xc6, 0x04, 0x41, 0xba, 0x44,
        0x33, 0x22, 0x11, 0x45, 0x31, 0xc8, 0x49, 0x01, 0xc3, 0x49, 0x29, 0xcc, 0x49, 0x09, 0xd5,
        0x49, 0x21, 0xf6, 0x49, 0x01, 0xff, 0x48, 0x0f, 0xb7, 0x5c, 0x2c, 0x20, 0x48, 0x87, 0x9c,
        0x6c, 0x00, 0x01, 0x00, 0x00, 0x4c, 0x89, 0x44, 0x2c, 0x40, 0x4d, 0x01, 0xda, 0x4d, 0x31,
        0xec, 0x4d, 0x29, 0xfe, 0x48, 0xf7, 0xd5, 0x81, 0xe2, 0xff, 0x00, 0x00, 0x00, 0xc3,
    ];
    let backend = Aarch64Backend::new(
        HostFeatures::LSE,
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let output = backend
        .compiler()
        .compile(
            CompileRequest::new(0x1000),
            &Code {
                rip: 0x1000,
                bytes: &bytes,
            },
        )
        .expect("ARM64EC atomic fallback must survive full live-state pressure");

    assert!(!output.atomic_slow_paths.is_empty());
}

#[cfg(feature = "arm64ec-abi-test")]
#[test]
fn arm64ec_packed_fp_to_int_compiles_under_vector_pressure() {
    let bytes = &[0xc5, 0xfd, 0x5b, 0xf7, 0xf4]; // vcvtps2dq ymm6,ymm7; hlt
    let retained_vectors = (1 << 18) | (1 << 19);
    let constraints = RegisterConstraints::from_masks(0, !retained_vectors);
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    )
    .with_register_constraints(constraints);

    backend
        .compiler()
        .compile(CompileRequest::new(0x1000), &Code { rip: 0x1000, bytes })
        .unwrap_or_else(|error| panic!("constrained ARM64EC compilation failed: {error}"));
}

#[test]
fn performance_pairs_adjacent_zero_stores() {
    let bytes = &[
        0x48, 0xc7, 0x44, 0x24, 0x08, 0, 0, 0, 0, // mov qword [rsp+8],0
        0x48, 0xc7, 0x44, 0x24, 0x10, 0, 0, 0, 0,    // mov qword [rsp+16],0
        0xc3, // ret
    ];
    let separate = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            tso_mode: TsoMode::Relaxed,
            ..TranslationOptions::default()
        },
    );
    let paired = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        performance_with_memory_fusion(),
    );

    let base_register = 0x1f << 5;
    let zero_pair = enc::stp_off(1, 31, 31, 0, 1) & !base_register;
    assert!(
        paired
            .code_words()
            .iter()
            .any(|word| *word & !base_register == zero_pair)
    );
    let registers = 0x1f | (0x1f << 5) | (0x1f << 10);
    let store_pair = enc::stp_off(1, 0, 0, 0, 1) & !registers;
    let pair_count = |output: &super::output::Aarch64CompileOutput| {
        output
            .code_words()
            .iter()
            .filter(|word| **word & !registers == store_pair)
            .count()
    };
    assert_eq!(pair_count(&paired), pair_count(&separate) + 1);
}

#[test]
fn performance_profile_keeps_guest_store_boundaries_separate() {
    let output = compile_with(
        &[
            0x48, 0xc7, 0x44, 0x24, 0x08, 0, 0, 0, 0, // mov qword [rsp+8],0
            0x48, 0xc7, 0x44, 0x24, 0x10, 0, 0, 0, 0,    // mov qword [rsp+16],0
            0xc3, // ret
        ],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            tso_mode: TsoMode::Relaxed,
            semantics: crate::SemanticPolicy::performance(),
            ..TranslationOptions::default()
        },
    );
    let zero_pair = enc::stp_off(1, 31, 31, 0, 1) & !(0x1f << 5);

    assert!(
        output
            .code_words()
            .iter()
            .all(|word| *word & !(0x1f << 5) != zero_pair)
    );
}

#[test]
fn performance_store_pairing_preserves_intervening_register_redefinition() {
    let bytes = &[
        0x41, 0x54, // push r12
        0x48, 0x8d, 0x05, 0x17, 0x04, 0, 0,    // lea rax,[rip+0x417]
        0x55, // push rbp
        0x66, 0x48, 0x0f, 0x6e, 0xc8, // movq xmm1,rax
        0x53, // push rbx
        0x48, 0x8d, 0x05, 0x69, 0x04, 0, 0, // lea rax,[rip+0x469]
        0x48, 0x63, 0xde, // movsxd rbx,esi
        0x48, 0x81, 0xec, 0x70, 0x04, 0, 0, // sub rsp,0x470
        0x66, 0x48, 0x0f, 0x6e, 0xd0, // movq xmm2,rax
        0x85, 0xdb, // test ebx,ebx
        0x48, 0x89, 0x4c, 0x24, 0x08, // mov [rsp+8],rcx
        0x48, 0x8d, 0x0d, 0xdc, 0x03, 0, 0, // lea rcx,[rip+0x3dc]
        0x48, 0x8d, 0x05, 0xf5, 0x03, 0, 0, // lea rax,[rip+0x3f5]
        0x48, 0x89, 0x14, 0x24, // mov [rsp],rdx
        0x66, 0x48, 0x0f, 0x6e, 0xc1, // movq xmm0,rcx
        0x48, 0x8d, 0x0d, 0x45, 0x04, 0, 0, // lea rcx,[rip+0x445]
        0x66, 0x0f, 0x6c, 0xc1, // punpcklqdq xmm0,xmm1
        0x0f, 0x29, 0x84, 0x24, 0xd0, 0, 0, 0,    // movaps [rsp+0xd0],xmm0
        0xc3, // ret
    ];
    let rip = 0x55f8_0e83_6460;
    let options = performance_with_memory_fusion();
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        options,
        runtime::platform::native_platform(),
    );
    let output = backend
        .compiler()
        .compile(CompileRequest::new(rip), &Code { rip, bytes })
        .expect("production compilation must succeed");
    let callback = rip + 0x410;
    let callback_words = [callback as u32, (callback >> 32) as u32];
    let inline_callback = (0..31).any(|register| {
        let mut expected = [0_u32; 4];
        let mut writer = aarch64_asm::CodeWriter::new(&mut expected);
        writer
            .emit_mov_imm(register, true, callback as i64)
            .unwrap();
        let count = writer.pos();
        output
            .code_words()
            .windows(count)
            .any(|words| words == &expected[..count])
    });

    assert!(
        inline_callback
            || output
                .code_words()
                .windows(2)
                .any(|words| words == callback_words),
        "intervening RCX definition must retain its callback address"
    );
}

#[test]
fn repeated_store_addresses_reuse_their_addition() {
    let bytes = &[
        0x49, 0x89, 0x7c, 0x00, 0x08, // mov [r8+rax+8],rdi
        0x49, 0x89, 0x4c, 0x00, 0x10, // mov [r8+rax+16],rcx
        0xc3, // ret
    ];
    let ir = lift(bytes);
    assert_eq!(
        ir.instructions()
            .filter(|(_, instruction)| instruction.opcode() == Opcode::Add)
            .count(),
        1
    );
}

#[test]
fn performance_semantics_do_not_pair_immediate_stores() {
    let bytes = &[
        0x48, 0xc7, 0x44, 0x24, 0x08, 0x34, 0x12, 0, 0, // mov qword [rsp+8],0x1234
        0x48, 0xc7, 0x44, 0x24, 0x10, 0x34, 0x12, 0, 0,    // mov qword [rsp+16],0x1234
        0xc3, // ret
    ];
    let options = performance_with_memory_fusion_enabled;
    let separate = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options(false),
    );
    let paired = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options(true),
    );

    assert_eq!(paired.code_words(), separate.code_words());
}

#[test]
fn performance_does_not_pair_loads_into_live_registers() {
    let bytes = &[
        0x48, 0x8b, 0x44, 0x24, 0x08, // mov rax,[rsp+8]
        0x48, 0x8b, 0x5c, 0x24, 0x10, // mov rbx,[rsp+16]
        0xc3, // ret
    ];
    let options = performance_with_memory_fusion_enabled;
    let separate = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options(false),
    );
    let paired = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options(true),
    );

    assert_eq!(paired.code_words(), separate.code_words());
}

#[test]
fn cross_instruction_fusion_does_not_pair_live_vector_loads() {
    let options = performance_with_memory_fusion_enabled;
    let compile_pair = |bytes: &[u8]| {
        let separate = compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::empty(),
            options(false),
        );
        let paired = compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::empty(),
            options(true),
        );
        (separate, paired)
    };
    let (separate_loads, paired_loads) = compile_pair(&[
        0xf3, 0x0f, 0x6f, 0x44, 0x24, 0x10, // movdqu xmm0,[rsp+16]
        0xf3, 0x0f, 0x6f, 0x4c, 0x24, 0x20, // movdqu xmm1,[rsp+32]
        0xc3, // ret
    ]);
    assert_eq!(paired_loads.code_words(), separate_loads.code_words());
}

#[test]
fn production_entry_compiles_rep_movsq_with_dead_index_results() {
    compile(&[
        0xf3, 0x48, 0xa5, // rep movsq
        0x48, 0x8d, 0x75, 0x88, // lea rsi,[rbp-0x78]
        0x48, 0x89, 0xdf, // mov rdi,rbx
    ]);
}

#[test]
fn relaxed_rep_movsb_uses_vector_pair_copy() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::Relaxed;
    let output = compile_with(
        &[
            0xf3, 0xa4, // rep movsb
        ],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options,
    );
    let words = output.code_words();

    assert!(
        words.iter().any(|word| word & 0xffc0_0000 == 0xad40_0000),
        "relaxed REP MOVSB must copy full vector pairs"
    );
    assert!(
        words
            .iter()
            .any(|word| { matches!(word & 0xffc0_0000, 0xad00_0000 | 0xac80_0000) }),
        "relaxed REP MOVSB must store full vector pairs"
    );
}

#[test]
fn acqrel_rep_stosb_and_relaxed_movsb_preserve_order_and_nzcv() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    let dmb_ish = 0xd503_3bbf;

    let stosb = compile_with(
        &[0xf3, 0xaa],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options,
    );
    let stosb_words = stosb.code_words();
    assert!(
        stosb_words
            .iter()
            .any(|word| word & 0xffc0_0000 == 0xad00_0000)
    );
    assert!(stosb_words.iter().filter(|&&word| word == dmb_ish).count() >= 2);
    assert!(
        stosb_words
            .iter()
            .all(|word| word & 0x7f20_001f != 0x6b00_001f)
    );

    options.tso_mode = TsoMode::Relaxed;
    let relaxed_movsb = compile_with(
        &[0xf3, 0xa4],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options,
    );
    assert!(
        relaxed_movsb
            .code_words()
            .iter()
            .all(|word| word & 0x7f20_001f != 0x6b00_001f)
    );
}

#[test]
fn production_entry_compiles_rep_stosq_with_dead_index_result() {
    compile(&[
        0xf3, 0x48, 0xab, // rep stosq
        0x48, 0x8d, 0x7a, 0x08, // lea rdi,[rdx+8]
    ]);
}

#[test]
fn production_entry_compiles_gather_with_dead_results() {
    compile(&[
        0xc4, 0xe2, 0xe5, 0x92, 0x0c, 0xd0, // vgatherdpd ymm1,[rax+xmm2*8],ymm3
        0xc5, 0xf5, 0xef, 0xc9, // vpxor ymm1,ymm1,ymm1
        0xc5, 0xe5, 0xef, 0xdb, // vpxor ymm3,ymm3,ymm3
    ]);
}

#[test]
fn production_entry_compiles_mmx_packed_binary() {
    compile(&[
        0x0f, 0xfd, 0xc1, // paddw mm0,mm1
        0x0f, 0xfd, 0x02, // paddw mm0,[rdx]
        0x0f, 0x61, 0x02, // punpcklwd mm0,[rdx]
        0x0f, 0x69, 0xc1, // punpckhwd mm0,mm1
        0xf3, 0x0f, 0xd6, 0xc0, // movq2dq xmm0,mm0
        0xf2, 0x0f, 0xd6, 0xc8, // movdq2q mm1,xmm0
        0x0f, 0x6e, 0xc0, // movd mm0,eax
        0x0f, 0x7e, 0xc0, // movd eax,mm0
        0x0f, 0x6e, 0x02, // movd mm0,[rdx]
        0x0f, 0x7e, 0x02, // movd [rdx],mm0
        0x0f, 0x71, 0xe0, 0x04, // psraw mm0,4
        0x0f, 0xef, 0xc1, // pxor mm0,mm1
        0x0f, 0x67, 0xc1, // packuswb mm0,mm1
        0x0f, 0x70, 0xc1, 0x1b, // pshufw mm0,mm1,0x1b
        0x0f, 0xf6, 0xc1, // psadbw mm0,mm1
        0x0f, 0xf6, 0x02, // psadbw mm0,[rdx]
        0x0f, 0x3a, 0x0f, 0xc1, 0x07, // palignr mm0,mm1,7
        0x0f, 0x3a, 0x0f, 0x02, 0x09, // palignr mm0,[rdx],9
        0x0f, 0x38, 0x00, 0xc1, // pshufb mm0,mm1
        0x0f, 0x38, 0x00, 0x02, // pshufb mm0,[rdx]
        0x0f, 0x38, 0x04, 0xc1, // pmaddubsw mm0,mm1
        0x0f, 0x38, 0x04, 0x02, // pmaddubsw mm0,[rdx]
    ]);
}

#[test]
fn production_entry_compiles_alternating_fma() {
    compile(&[
        0xc4, 0xe2, 0x75, 0xa6, 0xc2, // vfmaddsub213ps ymm0,ymm1,ymm2
        0xc4, 0xe2, 0xd9, 0xb7, 0xdd, // vfmsubadd231pd xmm3,xmm4,xmm5
    ]);
}

#[test]
fn production_entry_compiles_vex_half_moves() {
    compile(&[
        0xc5, 0xe8, 0x16, 0xcb, // vmovlhps xmm1,xmm2,xmm3
        0xc5, 0xe8, 0x12, 0xcb, // vmovhlps xmm1,xmm2,xmm3
    ]);
}

#[test]
fn production_entry_compiles_implicit_masked_byte_store() {
    compile(&[
        0x66, 0x0f, 0xf7, 0xc1, // maskmovdqu xmm0,xmm1
    ]);
}

#[test]
fn rep_stos_fault_flags_survive_fixed_rdi_rebinding() {
    let output = compile_precise_fault_flags(&[
        0x85, 0xff, // test edi,edi
        0x48, 0x8d, 0xbb, 0x50, 0x0f, 0x00, 0x00, // lea rdi,[rbx+0xf50]
        0xb9, 0x14, 0x00, 0x00, 0x00, // mov ecx,20
        0xf3, 0x48, 0xab, // rep stosq
    ]);
    let statepoint = output
        .statepoints()
        .iter()
        .find(|statepoint| statepoint.guest_ip() == 0x100e)
        .copied()
        .expect("rep stosq must have a precise statepoint");
    let Some(CompiledFlags::Logic { value, bits: 32 }) = statepoint.flags(output.flag_recipes())
    else {
        panic!("test flags must remain a 32-bit logic formula");
    };

    assert!(
        value
            .as_register()
            .is_none_or(|(register, _, _)| register.index() != JIT_ABI.guest.gprs[7]),
        "the old RDI value must move before the fixed register is rebound",
    );
}

#[test]
fn production_entry_compiles_locked_decrement_and_flag_branch() {
    compile(&[
        0xf0, 0x48, 0xff, 0x08, // lock dec qword ptr [rax]
        0x75, 0x00, // jne next instruction
    ]);
}

#[test]
fn production_entry_compiles_one_operand_signed_multiply() {
    compile(&[
        0x48, 0xf7, 0xef, // imul rdi -> rdx:rax
        0x48, 0x89, 0xd0, // mov rax,rdx
    ]);
}

#[test]
fn default_semantics_leave_signed_multiply_parity_undefined() {
    let ir = lift(&[
        0x48, 0x69, 0xc0, 0x88, 0x00, 0x00, 0x00, // imul rax,rax,0x88
        0xc3, // ret
    ]);

    assert!(
        ir.instructions()
            .all(|(_, instruction)| instruction.opcode() != Opcode::StorePf)
    );
}

#[test]
fn precise_semantics_publish_observed_signed_multiply_parity() {
    let ir = lift_with(
        &[
            0x48, 0x69, 0xc0, 0x88, 0x00, 0x00, 0x00, // imul rax,rax,0x88
            0xc3, // ret
        ],
        TranslationOptions {
            semantics: crate::SemanticPolicy::precise(),
            ..TranslationOptions::default()
        },
    );

    assert!(
        ir.instructions()
            .any(|(_, instruction)| instruction.opcode() == Opcode::StorePf)
    );
}

#[test]
fn signed_multiply_reuses_its_one_word_constant() {
    let output = compile(&[
        0x48, 0x6b, 0xf6, 0x70, // imul rsi,rsi,0x70
        0xc3, // ret
    ]);
    const DESTINATION: u32 = 0x1f;
    const MOV_X_0X70: u32 = 0xd280_0e00;
    let constants = output
        .code_words()
        .iter()
        .filter(|word| **word & !DESTINATION == MOV_X_0X70)
        .count();

    assert_eq!(constants, 1);
}

#[test]
fn narrow_memory_add_computes_in_a_native_word() {
    let bytes = [
        0x66, 0x42, 0x83, 0x04, 0x41, 0x01, // add word ptr [rcx+r8*2],1
        0xc3, // ret
    ];
    let ir = lift(&bytes);

    assert!(ir.instructions().any(|(inst, instruction)| {
        instruction.opcode() == Opcode::Add
            && ir
                .result_id(inst, 0)
                .and_then(|value| ir.value(value).map(|record| record.ty()))
                == Some(aarch64_ir::Type::I32)
    }));
    assert!(
        ir.instructions()
            .any(|(_, instruction)| instruction.opcode() == Opcode::Truncate)
    );
    let output = compile(&bytes);
    let registers = 0x1f | (0x1f << 5);
    let uxth = enc::ubfm(0, 0, 0, 0, 15) & !registers;
    assert!(
        output
            .code_words()
            .iter()
            .all(|word| *word & !registers != uxth)
    );
}

#[test]
fn idiv_shares_one_nzcv_save_across_internal_predicates() {
    const MRS_NZCV: u32 = 0xd53b_4200;
    const MSR_NZCV: u32 = 0xd51b_4200;
    const REGISTER_MASK: u32 = 0x1f;

    let output = compile(&[
        0x4d, 0x39, 0xc0, // cmp r8,r8
        0x4c, 0x89, 0xc8, // mov rax,r9
        0x89, 0xf1, // mov ecx,esi
        0x48, 0x99, // cqo
        0x48, 0xf7, 0xf9, // idiv rcx
        0x49, 0x89, 0xc1, // mov r9,rax
        0x74, 0x00, // je next instruction
    ]);
    let words = output.code_words();

    assert_eq!(
        words
            .iter()
            .filter(|&&word| word & !REGISTER_MASK == MRS_NZCV)
            .count(),
        1
    );
    assert_eq!(
        words
            .iter()
            .filter(|&&word| word & !REGISTER_MASK == MSR_NZCV)
            .count(),
        1
    );
}

#[test]
fn cqo_idiv_omits_redundant_high_half_validation() {
    let output = compile(&[
        0x4c, 0x89, 0xc8, // mov rax,r9
        0x89, 0xf1, // mov ecx,esi
        0x48, 0x99, // cqo
        0x48, 0xf7, 0xf9, // idiv rcx
        0x49, 0x89, 0xc1, // mov r9,rax
    ]);
    const REGISTER_MASK: u32 = 0x3ff;
    let asr_sign = enc::sbfm(1, 0, 0, 63, 63) & !REGISTER_MASK;
    assert_eq!(
        output
            .code_words()
            .iter()
            .filter(|word| **word & !REGISTER_MASK == asr_sign)
            .count(),
        1,
        "CQO already proves the high half is RAX sign-extension"
    );
}

#[test]
fn zero_high_narrow_div_uses_word_operands() {
    let ir = lift(&[
        0x4c, 0x89, 0xd0, // mov rax,r10
        0x31, 0xd2, // xor edx,edx
        0xf7, 0xf7, // div edi
    ]);
    let comparisons = ir
        .instructions()
        .filter(|(_, instruction)| instruction.opcode() == Opcode::Icmp)
        .count();
    let (divide, _) = ir
        .instructions()
        .find(|(_, instruction)| instruction.opcode() == Opcode::UnsignedDivide)
        .expect("unsigned division must remain");
    for &input in ir.operands(divide).unwrap() {
        assert_eq!(ir.value(input).unwrap().ty(), aarch64_ir::Type::I32);
    }
    for index in 0..2 {
        let result = ir.result_id(divide, index).unwrap();
        assert_eq!(ir.value(result).unwrap().ty(), aarch64_ir::Type::I32);
    }
    assert_eq!(comparisons, 0);
    assert!(matches!(
        ir.block(ir.entry())
            .and_then(|block| block.terminator())
            .map(|terminator| terminator.kind()),
        Some(aarch64_ir::TerminatorKind::Branch {
            condition: aarch64_ir::BranchCondition::Compare {
                condition: aarch64_ir::NzcvCondition::Equal,
                ..
            },
            ..
        })
    ));
}

#[test]
fn memory_divisor_is_loaded_once() {
    let ir = lift(&[
        0x31, 0xd2, // xor edx,edx
        0xf7, 0x37, // div dword ptr [rdi]
    ]);
    let loads = ir
        .instructions()
        .filter(|(_, instruction)| instruction.opcode() == Opcode::LoadMem)
        .count();

    assert_eq!(loads, 1, "the hot path and #DE exit share the divisor load");
}

#[test]
fn relaxed_signed_memory_moves_use_extending_loads() {
    for (bytes, expected) in [
        (&[0x0f, 0xbe, 0x07][..], enc::ldrsb_uoff(0, 0, 0, 0)),
        (&[0x48, 0x0f, 0xbe, 0x07][..], enc::ldrsb_uoff(1, 0, 0, 0)),
        (&[0x0f, 0xbf, 0x07][..], enc::ldrsh_uoff(0, 0, 0, 0)),
        (&[0x48, 0x0f, 0xbf, 0x07][..], enc::ldrsh_uoff(1, 0, 0, 0)),
        (&[0x48, 0x63, 0x07][..], enc::ldrsw_uoff(0, 0, 0)),
    ] {
        let output = compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::empty(),
            TranslationOptions {
                tso_mode: TsoMode::Relaxed,
                ..TranslationOptions::default()
            },
        );
        assert!(
            output
                .code_words()
                .iter()
                .any(|word| word & !0x3ff == expected),
            "missing extending load for {bytes:x?}: {:x?}",
            output.code_words()
        );
    }
}

#[test]
fn signed_load_remains_available_after_store_and_at_branch() {
    compile_with(
        &[
            0x0f, 0xbf, 0x07, // movsx eax,word [rdi]
            0x89, 0x06, // mov [rsi],eax
            0x3d, 0x0c, 0x7b, 0x00, 0x00, // cmp eax,0x7b0c
            0x7f, 0x01, // jg past nop
            0x90,
        ],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            tso_mode: TsoMode::Relaxed,
            ..TranslationOptions::default()
        },
    );
}

#[test]
fn imprecise_faults_commit_divide_results_without_guards() {
    let bytes = &[
        0x4c, 0x89, 0xd0, // mov rax,r10
        0x31, 0xd2, // xor edx,edx
        0xf7, 0xf7, // div edi
    ];
    let imprecise = compile(bytes);
    let precise = compile_precise_fault_flags(bytes);
    let imprecise_ir = lift(bytes);
    let mut precise_options = TranslationOptions::default();
    precise_options.semantics.precise_faults = true;
    let precise_ir = lift_with(bytes, precise_options);
    let predicates = |ir: &aarch64_ir::SuperBlock| {
        ir.instructions()
            .filter(|(_, instruction)| instruction.opcode() == Opcode::Icmp)
            .count()
    };

    assert!(predicates(&imprecise_ir) < predicates(&precise_ir));
    assert!(imprecise.code_words().len() < precise.code_words().len());
}

#[test]
fn zero_high_div_keeps_wide_divide() {
    let bytes = &[
        0x31, 0xd2, // xor edx,edx
        0x49, 0xf7, 0xf5, // div r13
    ];
    let imprecise = compile(bytes);
    let precise = compile_precise_fault_flags(bytes);

    assert_eq!(imprecise.code_words().len(), precise.code_words().len());
}

#[test]
fn performance_semantics_keep_signed_divide_overflow_check() {
    let bytes = &[
        0x89, 0xf1, // mov ecx,esi
        0x99, // cdq
        0xf7, 0xf9, // idiv ecx
    ];
    let checked = compile(bytes);
    let performance = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            semantics: crate::SemanticPolicy::performance(),
            ..TranslationOptions::default()
        },
    );

    assert_eq!(performance.code_words().len(), checked.code_words().len());
}

#[test]
fn precise_sign_extended_idiv_keeps_quotient_validation() {
    let ir = lift(&[
        0xbe, 0x08, 0x00, 0x00, 0x00, // mov esi,8
        0x99, // cdq
        0xf7, 0xfe, // idiv esi
    ]);
    let comparisons = ir
        .instructions()
        .filter(|(_, instruction)| instruction.opcode() == Opcode::Icmp)
        .count();

    assert_ne!(comparisons, 0);
}

#[test]
fn sign_extended_idiv_by_negative_one_keeps_overflow_check() {
    let ir = lift(&[
        0xbe, 0xff, 0xff, 0xff, 0xff, // mov esi,-1
        0x99, // cdq
        0xf7, 0xfe, // idiv esi
    ]);

    assert!(
        ir.instructions()
            .any(|(_, instruction)| instruction.opcode() == Opcode::Icmp)
    );
}

fn windows_counter_options() -> TranslationOptions {
    TranslationOptions {
        guest_abi: crate::GuestAbiOptions {
            software_interrupt: crate::SoftwareInterruptAbi::Windows,
            ..crate::GuestAbiOptions::default()
        },
        tsc: crate::TscClock::calibrated(24_000_000, 1_000_000_000),
        ..TranslationOptions::default()
    }
}

#[test]
fn windows_int81_ignores_tsc_scaling_and_continues_decoding() {
    let options = windows_counter_options();
    assert!(!options.tsc.counter_to_guest.is_identity());
    let unscaled = TranslationOptions {
        tsc: crate::TscClock::raw(),
        ..options
    };
    for mode in [GuestMode::X86_64, GuestMode::X86] {
        let request = CompileRequest::new(0x1000).with_guest_mode(mode);
        let compile =
            |bytes: &[u8], options| compile_with(bytes, request, HostFeatures::empty(), options);
        let bytes = &[0xcd, 0x81, 0x89, 0xc3];
        let output = compile(bytes, options);
        let words = output.code_words();
        assert_eq!(output.instruction_count(), 2);
        assert_eq!(output.guest_end(), 0x1004);
        assert_eq!(words, compile(bytes, unscaled).code_words());
        assert_eq!(words.iter().filter(|&&w| w & !31 == 0xd53b_e040).count(), 1);
        assert!(!words.contains(&enc::isb()));
        let rdtsc = &[0x0f, 0x31, 0x89, 0xc3];
        let raw_tsc = compile(rdtsc, unscaled);
        assert_ne!(raw_tsc.code_words(), compile(rdtsc, options).code_words());
        if mode == GuestMode::X86 {
            assert_eq!(words, raw_tsc.code_words());
        } else {
            assert!(words.contains(&(0xd53b_e040 | u32::from(JIT_ABI.guest.gprs[0]))));
        }
    }
}

#[test]
fn windows_int81_can_be_inlined_in_a_leaf_function() {
    let bytes = &[0xe8, 2, 0, 0, 0, 0xc3, 0x90, 0xcd, 0x81, 0xc3];
    let output = compile_with(
        bytes,
        CompileRequest::new(0x1000).with_budget(BlockBudget {
            instruction_limit: 16,
            block_limit: 4,
        }),
        HostFeatures::empty(),
        windows_counter_options(),
    );
    assert!(output.pending_links.is_empty());
    assert!(
        output
            .covered_ranges()
            .iter()
            .any(|r| r.start == 0x1007 && r.end == 0x100a)
    );
    assert!(output.code_words().iter().any(|w| w & !31 == 0xd53b_e040));
}

#[test]
fn linux_int81_ends_the_block_with_general_protection() {
    use aarch64_ir::{ExitReason, ExitTarget, TerminatorKind, TrapKind};

    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let code = Code {
        rip: 0x1000,
        bytes: &[0xcd, 0x81, 0x90],
    };
    for mode in [GuestMode::X86_64, GuestMode::X86] {
        let request = CompileRequest::new(code.rip).with_guest_mode(mode);
        let ir = backend
            .compiler()
            .lift(request, &code)
            .unwrap_or_else(|error| panic!("lifting int 0x81 failed: {error}"));
        assert_eq!(
            ir.block(ir.entry())
                .and_then(|b| b.terminator())
                .map(|t| t.kind()),
            Some(TerminatorKind::Exit {
                reason: ExitReason::Trap(TrapKind::GeneralProtection { error_code: 0x40a }),
                target: ExitTarget::Guest(code.rip),
            })
        );
        let output = backend
            .compiler()
            .compile(request, &code)
            .unwrap_or_else(|error| panic!("compiling int 0x81 failed: {error}"));
        assert_eq!(output.instruction_count(), 1);
        assert!(output.code_words().iter().all(|w| w & !31 != 0xd53b_e040));
    }
}

#[test]
fn oryon_uses_rndr_for_rdrand_and_the_software_helper_for_rdseed() {
    let rng = HostFeatures::NATIVE_RNG;
    let oryon = rng | HostFeatures::AVOID_RNDRRS;
    let rndr = enc::mrs(0, 0xd920);
    let rndrrs = enc::mrs(0, 0xd921);
    let cset_ne = enc::csinc(0, 0, 31, 31, 0);
    let helper = enc::ldr_uoff(
        1,
        2,
        2,
        (runtime::helpers::HelperTableLayout::RDRAND / 8) as u32,
    );
    let result = enc::ldr_uoff(
        1,
        0,
        JIT_ABI.context.into(),
        (GuestContextLayout::RNG_STATE / 8) as u32,
    );
    for (modrm, features, expected) in [
        (0xf0, oryon, Some(rndr)),
        (0xf8, oryon, None),
        (0xf8, rng, Some(rndrrs)),
        (0xf0, HostFeatures::empty(), None),
    ] {
        let output = compile_with(
            &[0x48, 0x0f, 0xc7, modrm],
            CompileRequest::new(0x1000).with_single_instruction(),
            features,
            TranslationOptions::default(),
        );
        let words = output.code_words();
        let reads: Vec<_> = words
            .iter()
            .map(|w| w & !31)
            .filter(|&w| w == rndr || w == rndrrs)
            .collect();
        assert_eq!(reads, expected.as_slice());
        assert_eq!(words.contains(&helper), expected.is_none());
        assert_eq!(words.iter().any(|w| w & !31 == result), expected.is_none());
        if let Some(mrs) = expected {
            assert!(
                words
                    .windows(2)
                    .any(|pair| pair[0] & !31 == mrs && pair[1] & !31 == cset_ne)
            );
        }
    }
}

#[test]
fn rdtsc_recombination_reuses_the_full_timestamp() {
    let ir = lift(&[
        0x0f, 0x31, // rdtsc
        0x48, 0x89, 0xc1, // mov rcx,rax
        0x48, 0xc1, 0xe2, 0x20, // shl rdx,32
        0x48, 0x09, 0xd1, // or rcx,rdx
        0xc3, // ret
    ]);

    assert!(
        ir.instructions()
            .all(|(_, instruction)| instruction.opcode() != Opcode::Or)
    );
}

#[test]
fn rdtsc_recombination_handles_high_half_destination() {
    let ir = lift(&[
        0x0f, 0x31, // rdtsc
        0x48, 0xc1, 0xe2, 0x20, // shl rdx,32
        0x48, 0x09, 0xc2, // or rdx,rax
        0xc3, // ret
    ]);

    assert!(
        ir.instructions()
            .all(|(_, instruction)| instruction.opcode() != Opcode::Or)
    );
}

#[test]
fn rdtsc_high_half_does_not_retruncate() {
    let output = compile(&[
        0x0f, 0x31, // rdtsc
        0xc3, // ret
    ]);
    let ubfm_registers = 0x1f | (0x1f << 5);
    let ubfm_low32 = enc::ubfm(1, 0, 0, 0, 31) & !ubfm_registers;
    let movw_registers = 0x1f | (0x1f << 16);
    let movw_low32 = enc::orr_shifted(0, 0, 31, 0, 0, 0) & !movw_registers;
    let truncations = output
        .code_words()
        .iter()
        .filter(|word| {
            (**word & !ubfm_registers == ubfm_low32) || (**word & !movw_registers == movw_low32)
        })
        .count();

    assert_eq!(truncations, 1, "only EAX needs an explicit low-32 extract");
}

#[test]
fn pmulhrsw_lowers_with_rshrn() {
    let output = compile(&[0x66, 0x0f, 0x38, 0x0b, 0xc1, 0xc3]);
    let regs = 0x1f | (0x1f << 5);
    let rshrn15 = enc::rshrn_vec(0, 17, 0, 0) & !regs;
    let rshrn2_15 = enc::rshrn_vec(1, 17, 0, 0) & !regs;
    let words = output.code_words();
    assert_eq!(words.iter().filter(|w| **w & !regs == rshrn15).count(), 1);
    assert_eq!(words.iter().filter(|w| **w & !regs == rshrn2_15).count(), 1);
}

#[test]
fn back_to_back_rdtsc_compiles_the_overwritten_read() {
    let output = compile(&[
        0x0f, 0x31, // rdtsc
        0x0f, 0x31, // rdtsc
        0xc3, // ret
    ]);
    let counter_reads = output
        .code_words()
        .iter()
        .filter(|word| **word & !0x1f == 0xd53b_e040)
        .count();

    assert_eq!(
        counter_reads, 1,
        "only the surviving timestamp reads the counter"
    );
}

#[test]
fn raw_counter_rdtsc_omits_frequency_scaling() {
    let bytes = &[0x0f, 0x31, 0xc3]; // rdtsc; ret
    let compile_tsc = |guest_hz| {
        compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::empty(),
            TranslationOptions {
                tsc: crate::TscClock::calibrated(24_000_000, guest_hz),
                ..TranslationOptions::default()
            },
        )
    };
    let normalized = compile_tsc(crate::TscClock::DEFAULT_GUEST_HZ);
    let raw = compile_tsc(24_000_000);

    assert!(raw.code_words().len() < normalized.code_words().len());
}

#[test]
fn small_counter_rdtsc_uses_one_power_of_two_scale() {
    let bytes = &[0x0f, 0x31, 0xc3]; // rdtsc; ret
    let compile_tsc = |tsc| {
        compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::empty(),
            TranslationOptions {
                tsc,
                ..TranslationOptions::default()
            },
        )
    };
    let raw = compile_tsc(crate::TscClock::calibrated(24_000_000, 24_000_000));
    let scaled = compile_tsc(crate::TscClock::scaled_minimum(
        24_000_000,
        crate::TscClock::DEFAULT_GUEST_HZ,
    ));

    assert_eq!(scaled.code_words().len(), raw.code_words().len() + 1);
}

#[test]
fn waitpkg_uses_wfet_when_available_and_fast_returns_without_it() {
    let bytes = &[
        0xf3, 0x48, 0x0f, 0xae, 0xf2, // umonitor rdx
        0xf2, 0x48, 0x0f, 0xae, 0xf1, // umwait rcx
        0x66, 0x48, 0x0f, 0xae, 0xf1, // tpause rcx
        0xc3, // ret
    ];
    let output = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::WFXT,
        TranslationOptions::default(),
    );
    let register_mask = 0x1f;
    let wfet = enc::wfet(0) & !register_mask;
    let wfet_count = output
        .code_words()
        .iter()
        .filter(|word| **word & !register_mask == wfet)
        .count();
    assert_eq!(wfet_count, 1);
    let wfet_index = output
        .code_words()
        .iter()
        .position(|word| *word & !register_mask == wfet)
        .unwrap();
    assert_eq!(output.code_words()[wfet_index - 1], enc::clrex());

    let fallback = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    assert!(
        !fallback
            .code_words()
            .iter()
            .any(|word| *word & !register_mask == wfet)
    );
    assert!(!fallback.code_words().contains(&enc::clrex()));
}

#[test]
fn tpause_converts_scaled_guest_deadline_back_to_counter_ticks() {
    let bytes = &[
        0x66, 0x48, 0x0f, 0xae, 0xf1, // tpause rcx
        0xc3, // ret
    ];
    let compile_tpause = |tsc| {
        compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::WFXT,
            TranslationOptions {
                tsc,
                ..TranslationOptions::default()
            },
        )
    };
    let raw = compile_tpause(crate::TscClock::calibrated(24_000_000, 24_000_000));
    let scaled = compile_tpause(crate::TscClock::scaled_minimum(
        24_000_000,
        crate::TscClock::DEFAULT_GUEST_HZ,
    ));

    assert_eq!(scaled.code_words().len(), raw.code_words().len() + 2);
    let register_mask = 0x1f | (0x1f << 5);
    let lsr_six = enc::ubfm(1, 0, 0, 6, 63) & !register_mask;
    assert!(
        scaled
            .code_words()
            .iter()
            .any(|word| *word & !register_mask == lsr_six)
    );
}

#[test]
fn production_entry_compiles_legacy_byte_shuffle() {
    compile(&[
        0x66, 0x0f, 0x38, 0x00, 0xc1, // pshufb xmm0,xmm1
        0x66, 0x0f, 0x7f, 0x02, // movdqa [rdx],xmm0
    ]);
}

#[test]
fn halfword_broadcast_shuffles_use_transpose_pairs() {
    const VECTOR_REGISTER_MASK: u32 = 0x1f | (0x1f << 5) | (0x1f << 16);

    let low = compile(&[
        0xf2, 0x0f, 0x70, 0xc0, 0x00, // pshuflw xmm0,xmm0,0
    ]);
    let trn2_d = enc::trn2_vec(1, 3, 0, 0, 0) & !VECTOR_REGISTER_MASK;
    assert!(
        low.code_words()
            .iter()
            .any(|word| word & !VECTOR_REGISTER_MASK == trn2_d),
        "low-half broadcast should merge the broadcast with the untouched high half using TRN2"
    );

    let high = compile(&[
        0xf3, 0x0f, 0x70, 0xc0, 0xff, // pshufhw xmm0,xmm0,0xff
    ]);
    let trn1_d = enc::trn1_vec(1, 3, 0, 0, 0) & !VECTOR_REGISTER_MASK;
    assert!(
        high.code_words()
            .iter()
            .any(|word| word & !VECTOR_REGISTER_MASK == trn1_d),
        "high-half broadcast should merge the untouched low half with the broadcast using TRN1"
    );
}

#[test]
fn wide_scalar_vector_shift_prepares_count_once() {
    let ir = lift(&[
        0xc5, 0xed, 0xe1, 0xd3, // vpsraw ymm2,ymm2,xmm3
        0xc3, // ret
    ]);

    assert_eq!(
        ir.instructions()
            .filter(|(_, instruction)| instruction.opcode() == Opcode::VectorBroadcastLane)
            .count(),
        1
    );
}

#[test]
fn loop_carried_high_half_shuffle_keeps_both_operands() {
    const EXT_Q8_MASK: u32 = 0xbfe0_fc00;
    const EXT_Q8: u32 = 0x2e00_4000;

    let output = compile_multiblock(&[
        0x66, 0x0f, 0x6e, 0x02, // movd xmm0,[rdx]
        0x66, 0x0f, 0x62, 0xc0, // punpckldq xmm0,xmm0
        0x66, 0x0f, 0x38, 0x00, 0xc4, // pshufb xmm0,xmm4
        0x66, 0x0f, 0x38, 0x04, 0xc5, // pmaddubsw xmm0,xmm5
        0x66, 0x0f, 0x6e, 0x0c, 0x0a, // movd xmm1,[rdx+rcx]
        0x48, 0x8d, 0x14, 0x4a, // lea rdx,[rdx+rcx*2]
        0x66, 0x0f, 0x6e, 0x12, // movd xmm2,[rdx]
        0x66, 0x0f, 0x62, 0xca, // punpckldq xmm1,xmm2
        0x66, 0x0f, 0x38, 0x00, 0xcc, // pshufb xmm1,xmm4
        0x66, 0x0f, 0x38, 0x04, 0xcd, // pmaddubsw xmm1,xmm5
        0x0f, 0x28, 0xd0, // movaps xmm2,xmm0
        0x0f, 0xc6, 0xd1, 0x4e, // shufps xmm2,xmm1,0x4e
        0x66, 0x0f, 0x6f, 0xc1, // movdqa xmm0,xmm1
        0x66, 0x0f, 0xf9, 0xca, // psubw xmm1,xmm2
        0x48, 0x8d, 0x3c, 0x77, // lea rdi,[rdi+rsi*2]
        0x41, 0x83, 0xe9, 0x02, // sub r9d,2
        0x7f, 0xce, // jg back to movd xmm1
    ]);

    let ext = output
        .code_words()
        .iter()
        .copied()
        .filter(|&word| word & EXT_Q8_MASK == EXT_Q8)
        .collect::<Vec<_>>();
    assert!(
        !ext.is_empty(),
        "SHUFPS 0x4e must lower to at least one EXT #8; words={:08x?}",
        output.code_words()
    );
    for word in ext {
        let lhs = (word >> 5) & 0x1f;
        let rhs = (word >> 16) & 0x1f;
        assert_ne!(
            lhs, rhs,
            "loop-carried SHUFPS must keep the previous XMM high half distinct from the new row ({word:08x})"
        );
    }
}

#[test]
fn expanded_vector_bank_bounds_high_pressure_avx_spills() {
    let output = compile(&[
        0xc5, 0xfd, 0x6f, 0x07, // vmovdqa ymm0,[rdi]
        0xc5, 0xfd, 0x6f, 0x57, 0x20, // vmovdqa ymm2,[rdi+0x20]
        0xc5, 0xfd, 0x6f, 0x67, 0x40, // vmovdqa ymm4,[rdi+0x40]
        0xc5, 0xfd, 0x6f, 0x77, 0x60, // vmovdqa ymm6,[rdi+0x60]
        0xc5, 0xfd, 0x74, 0x0e, // vpcmpeqb ymm1,ymm0,[rsi]
        0xc5, 0xed, 0x74, 0x5e, 0x20, // vpcmpeqb ymm3,ymm2,[rsi+0x20]
        0xc5, 0xdd, 0x74, 0x6e, 0x40, // vpcmpeqb ymm5,ymm4,[rsi+0x40]
        0xc5, 0xcd, 0x74, 0x7e, 0x60, // vpcmpeqb ymm7,ymm6,[rsi+0x60]
        0xc5, 0xf5, 0xdb, 0xc8, // vpand ymm1,ymm1,ymm0
        0xc5, 0xe5, 0xdb, 0xda, // vpand ymm3,ymm3,ymm2
        0xc5, 0xd5, 0xdb, 0xec, // vpand ymm5,ymm5,ymm4
        0xc5, 0xc5, 0xdb, 0xfe, // vpand ymm7,ymm7,ymm6
        0xc5, 0xe5, 0xda, 0xd9, // vpminub ymm3,ymm3,ymm1
        0xc5, 0xc5, 0xda, 0xfd, // vpminub ymm7,ymm7,ymm5
        0xc5, 0xc5, 0xda, 0xfb, // vpminub ymm7,ymm7,ymm3
        0xc5, 0x85, 0x74, 0xff, // vpcmpeqb ymm7,ymm15,ymm7
        0xc5, 0x7d, 0xd7, 0xcf, // vpmovmskb r9d,ymm7
        0x45, 0x85, 0xc9, // test r9d,r9d
        0x74, 0x93, // je outside the supplied window
    ]);
    const OPERAND_MASK: u32 = 0x1f | (0xfff << 10);
    let spill_load = enc::ldr_simd_uoff(0, 2, 0, 31, 0) & !OPERAND_MASK;
    let spill_store = enc::str_simd_uoff(0, 2, 0, 31, 0) & !OPERAND_MASK;

    let spill_accesses = output
        .code_words()
        .iter()
        .filter(|word| {
            let opcode = **word & !OPERAND_MASK;
            opcode == spill_load || opcode == spill_store
        })
        .count();
    assert!(
        spill_accesses <= 6,
        "the expanded vector bank should keep AVX spill traffic bounded, got {spill_accesses}"
    );
}

#[test]
fn vex_zero_reuses_the_low_vector_for_ymm_high_publication() {
    let output = compile(&[
        0xc4, 0x41, 0x01, 0xef, 0xff, // vpxor xmm15,xmm15,xmm15
        0xc3, // ret
    ]);
    const REGISTER_MASK: u32 = 0x001f_03ff;
    let eor = enc::eor_vec(1, 0, 0, 0) & !REGISTER_MASK;
    let zero_vector_count = output
        .code_words()
        .iter()
        .filter(|word| **word & !REGISTER_MASK == eor)
        .count();

    assert_eq!(
        zero_vector_count, 1,
        "one zero vector should serve both XMM15 and its cleared YMM high half"
    );
}

#[test]
fn loop_carried_ymm_zero_avoids_context_read() {
    let output = compile(&[
        0xc4, 0x41, 0x01, 0xef, 0xff, // vpxor xmm15,xmm15,xmm15
        0xc5, 0xfe, 0x6f, 0x07, // vmovdqu ymm0,[rdi]
        0xc5, 0x85, 0x74, 0xd0, // vpcmpeqb ymm2,ymm15,ymm0
        0x85, 0xc9, // test ecx,ecx
        0x75, 0xf4, // jne to vmovdqu
        0xc3, // ret
    ]);
    const TBZ_OPERANDS: u32 = 0x7ffff;
    let ymm15_status_test = enc::tbz(0, 15, 0, 0) & !TBZ_OPERANDS;

    assert!(
        output
            .code_words()
            .iter()
            .all(|word| *word & !TBZ_OPERANDS != ymm15_status_test),
        "a loop-carried YMM zero should not read its context status"
    );
}

#[test]
fn pshufd_half_rotation_lowers_to_one_ext() {
    let output = compile(&[
        0x66, 0x0f, 0x70, 0xc1, 0x4e, // pshufd xmm0,xmm1,0x4e
        0xc3, // ret
    ]);
    const REGISTER_MASK: u32 = 0x001f_03ff;
    let ext = enc::ext_vec(1, 0, 0, 0, 8) & !REGISTER_MASK;
    assert_eq!(
        output
            .code_words()
            .iter()
            .filter(|word| **word & !REGISTER_MASK == ext)
            .count(),
        1,
        "PSHUFD 0x4e should rotate the two 64-bit halves with one EXT"
    );
}

mod sha1 {
    use super::*;

    const K: [u32; 4] = [0x5a82_7999, 0x6ed9_eba1, 0x8f1b_bcdc, 0xca62_c1d6];

    fn rounds(mut abcd: [u32; 4], mut e: u32, wk: [u32; 4], kind: usize) -> [u32; 4] {
        for word in wk {
            let [a, b, c, d] = abcd;
            let f = match kind {
                0 => (b & c) | (!b & d),
                2 => (b & c) | (b & d) | (c & d),
                _ => b ^ c ^ d,
            };
            let t = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(word);
            abcd = [t, a, b.rotate_left(30), c];
            e = d;
        }
        abcd
    }

    #[test]
    fn scalar_e_matches_addition_in_the_last_x86_lane() {
        let edges = [
            0u32,
            1,
            2,
            3,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_fffe,
            u32::MAX,
        ];
        for (kind, k) in K.into_iter().enumerate() {
            for a in edges {
                for w in edges {
                    let abcd = [a, !w, w ^ a, !a];
                    let e = a.rotate_left(30);
                    let mut msg = [!w, a, !a, w];
                    let mut next = msg;
                    next[3] = next[3].wrapping_add(e);
                    msg.reverse();
                    next.reverse();
                    assert_eq!(
                        rounds(abcd, 0, next.map(|x| x.wrapping_add(k)), kind),
                        rounds(abcd, e, msg.map(|x| x.wrapping_add(k)), kind)
                    );
                }
            }
        }
    }

    fn compile_sha1(bytes: &[u8]) -> crate::Aarch64CompileOutput {
        let output = compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::SHA,
            TranslationOptions::default(),
        );
        assert_eq!(output.guest_end, 0x1000 + bytes.len() as u64);
        output
    }

    fn movaps(dst: u8, src: u8) -> [u8; 3] {
        [0x0f, 0x28, 0xc0 | (dst << 3) | src]
    }

    fn nexte(dst: u8, src: u8) -> [u8; 4] {
        [0x0f, 0x38, 0xc8, 0xc0 | (dst << 3) | src]
    }

    fn rnds4(src: u8, kind: u8) -> [u8; 5] {
        [0x0f, 0x3a, 0xcc, 0xc0 | src, kind]
    }

    fn schedule(bytes: &mut Vec<u8>, dst: u8) {
        let lane = |offset| 4 + (dst + offset) % 4;
        let base = 0xc0 | (dst << 3);
        bytes.extend([0x0f, 0x38, 0xc9, base | lane(1)]);
        bytes.extend([0x66, 0x0f, 0xef, base | lane(2)]);
        bytes.extend([0x0f, 0x38, 0xca, base | lane(3)]);
    }

    fn hot_loop() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend(movaps(2, 0));
        bytes.extend(rnds4(1, 0));
        bytes.extend(movaps(1, 0));
        bytes.extend(nexte(2, 5));
        schedule(&mut bytes, 4);
        bytes.extend(rnds4(2, 0));
        bytes.extend(nexte(1, 4));
        bytes.extend([0x66, 0x0f, 0x6f, 0xd0]);
        bytes.extend(rnds4(1, 0));
        bytes.extend(movaps(1, 0));
        bytes
    }

    fn compression() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend(movaps(3, 0));
        bytes.extend([0x66, 0x44, 0x0f, 0x6f, 0xc1]);
        bytes.extend([0x66, 0x0f, 0xfe, 0xcc]);
        for group in 0..20 {
            let msg = 4 + group % 4;
            let e = 1 + group % 2;
            if group >= 4 {
                schedule(&mut bytes, msg);
            }
            if group != 0 {
                bytes.extend(nexte(e, msg));
            }
            bytes.extend(movaps(3 - e, 0));
            bytes.extend(rnds4(e, group / 5));
        }
        bytes.extend([0x66, 0x0f, 0xfe, 0xc3]);
        bytes.extend([0x41, 0x0f, 0x38, 0xc8, 0xc8]);
        bytes
    }

    #[test]
    fn rounds_keep_state_in_arm_order_across_moves() {
        let code = compile_sha1(&hot_loop());
        let words = &code.code_words()
            [code.body_word_offset() as usize..code.epilogue_offset() as usize / 4];
        let count = |mask: u32, opcode: u32| words.iter().filter(|&&w| w & mask == opcode).count();
        assert_eq!(count(0xffe0_fc00, enc::sha1c(0, 0, 0)), 3);
        assert_eq!(count(0xffff_fc00, enc::sha1su1(0, 0)), 1);
        assert_eq!(count(0xffff_fc00, enc::sha1h(0, 0)), 2);
        assert_eq!(count(0xffe0_fc00, enc::tbl_vec(1, 0, 0, 0, 0)), 8);
        assert_eq!(count(0xffe0_fc00, enc::add_vec(1, 2, 0, 0, 0)), 3);
        assert_eq!(count(0xffe0_fc00, enc::dup_elem(1, 0, 0, 0)), 1);
        assert_eq!(count(0xffe0_8400, enc::ins_elem(0, 0, 0, 0)), 0);
        for blend in [enc::bsl_vec, enc::bit_vec, enc::bif_vec] {
            assert_eq!(count(0xffe0_fc00, blend(1, 0, 0, 0)), 0);
        }
        assert!(words.len() <= 26, "hot loop emitted {} words", words.len());
    }

    #[test]
    fn compression_keeps_only_live_message_inserts() {
        let code = compile_sha1(&compression());
        let words = &code.code_words()
            [code.body_word_offset() as usize..code.epilogue_offset() as usize / 4];
        let count = |mask: u32, opcode: u32| words.iter().filter(|&&w| w & mask == opcode).count();
        assert_eq!(count(0xffe0_fc00, enc::sha1c(0, 0, 0)), 5);
        assert_eq!(count(0xffe0_fc00, enc::sha1p(0, 0, 0)), 10);
        assert_eq!(count(0xffe0_fc00, enc::sha1m(0, 0, 0)), 5);
        assert_eq!(count(0xffff_fc00, enc::sha1su1(0, 0)), 16);
        assert_eq!(count(0xffff_fc00, enc::sha1h(0, 0)), 20);
        assert_eq!(count(0xffe0_8400, enc::ins_elem(0, 0, 0, 0)), 2);
        assert!(count(0xffe0_fc00, enc::tbl_vec(1, 0, 0, 0, 0)) <= 39);
        assert!(
            words.len() <= 182,
            "compression emitted {} words",
            words.len()
        );
    }

    #[cfg(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "android"),
        not(feature = "arm64ec-abi-test")
    ))]
    mod native {
        use super::*;

        fn has_sha1() -> bool {
            #[cfg(target_os = "macos")]
            {
                cfg!(target_feature = "sha2")
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            unsafe {
                libc::getauxval(libc::AT_HWCAP) & libc::HWCAP_SHA1 != 0
            }
        }

        fn xmm(mut words: [u32; 4]) -> [u8; 16] {
            words.reverse();
            pack(words)
        }

        fn pack(words: [u32; 4]) -> [u8; 16] {
            let mut bytes = [0; 16];
            for (lane, word) in bytes.chunks_exact_mut(4).zip(words) {
                lane.copy_from_slice(&word.to_le_bytes());
            }
            bytes
        }

        #[test]
        fn nexte_survives_rounds_and_overlapping_inputs() {
            if !has_sha1() {
                return;
            }
            for (kind, k) in K.into_iter().enumerate() {
                for src in [0, 1, 2] {
                    let mut bytes = nexte(1, src).to_vec();
                    bytes.extend(rnds4(1, kind as u8));
                    let code = compile_sha1(&bytes);
                    for a in [0u32, 1, 0x8000_0000, u32::MAX] {
                        let mut ctx = GuestContext::default();
                        let abcd = [!a, 0x7fff_ffff, a, 0x0123_4567];
                        let inputs = [abcd, [a, 7, 8, 9], [u32::MAX, 0, !a, a]];
                        let mut msg = inputs[usize::from(src)];
                        msg[0] = msg[0].wrapping_add(a.rotate_left(30));
                        let expected = rounds(abcd, 0, msg.map(|w| w.wrapping_add(k)), kind);
                        ctx.xmm[..3].copy_from_slice(&inputs.map(xmm));
                        execute_block(&code, &mut ctx);
                        assert_eq!(ctx.xmm[0], xmm(expected));
                        assert_eq!(ctx.xmm[1], xmm(msg));
                        assert_eq!(ctx.xmm[2], xmm(inputs[2]));
                    }
                }
            }
        }

        fn digest(code: &crate::Aarch64CompileOutput, message: &[u8]) -> [u8; 20] {
            let mut ctx = GuestContext::default();
            ctx.xmm[0] = xmm([0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476]);
            ctx.xmm[1] = xmm([0xc3d2_e1f0, 0, 0, 0]);
            let mut padded = message.to_vec();
            padded.push(0x80);
            padded.resize((padded.len() + 8).next_multiple_of(64) - 8, 0);
            padded.extend((message.len() as u64 * 8).to_be_bytes());
            for block in padded.chunks_exact(64) {
                for (reg, chunk) in ctx.xmm[4..8].iter_mut().zip(block.chunks_exact(16)) {
                    reg.copy_from_slice(chunk);
                    reg.reverse();
                }
                execute_block(code, &mut ctx);
            }
            let mut result = [0; 20];
            result[..16].copy_from_slice(&ctx.xmm[0]);
            result[..16].reverse();
            result[16..].copy_from_slice(&ctx.xmm[1][12..]);
            result[16..].reverse();
            result
        }

        #[test]
        fn all_eighty_rounds_match_known_digests() {
            if !has_sha1() {
                return;
            }
            let code = compile_sha1(&compression());
            assert_eq!(
                digest(&code, b""),
                [
                    0xda, 0x39, 0xa3, 0xee, 0x5e, 0x6b, 0x4b, 0x0d, 0x32, 0x55, 0xbf, 0xef, 0x95,
                    0x60, 0x18, 0x90, 0xaf, 0xd8, 0x07, 0x09
                ]
            );
            assert_eq!(
                digest(&code, b"abc"),
                [
                    0xa9, 0x99, 0x3e, 0x36, 0x47, 0x06, 0x81, 0x6a, 0xba, 0x3e, 0x25, 0x71, 0x78,
                    0x50, 0xc2, 0x6c, 0x9c, 0xd0, 0xd8, 0x9d
                ]
            );
            assert_eq!(
                digest(
                    &code,
                    b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
                ),
                [
                    0x84, 0x98, 0x3e, 0x44, 0x1c, 0x3b, 0xd2, 0x6e, 0xba, 0xae, 0x4a, 0xa1, 0xf9,
                    0x51, 0x29, 0xe5, 0xe5, 0x46, 0x70, 0xf1
                ]
            );
            assert_eq!(
                digest(&code, &[b'a'; 1000]),
                [
                    0x29, 0x1e, 0x9a, 0x6c, 0x66, 0x99, 0x49, 0x49, 0xb5, 0x7b, 0xa5, 0xe6, 0x50,
                    0x36, 0x1e, 0x98, 0xfc, 0x36, 0xb1, 0xba
                ]
            );
        }

        #[test]
        fn sha1h_and_rounds_handle_aliased_registers() -> Result<(), aarch64_ir::BuildError> {
            use crate::compile::{AddressMode, CompilationBuffers, ContextBindings, RuntimeAbi};
            use aarch64_ir::{
                ExitReason, ExitTarget, GuestSource, Sha1RoundKind, SuperBlockBuilder, Type,
            };

            if !has_sha1() {
                return Ok(());
            }
            let backend = Aarch64Backend::new(
                HostFeatures::SHA,
                TranslationOptions::default(),
                runtime::platform::native_platform(),
            );
            let compiler = backend.compiler();
            let req = CompileRequest::new(0x1000).with_single_instruction();
            let source = Code {
                rip: 0x1000,
                bytes: &[0x90],
            };
            let decoded = compiler
                .decode(req, &source, &mut CompilationBuffers::default())
                .unwrap_or_else(|err| panic!("{err:?}"));
            for (base, words, dst) in [(0, 2, 1), (0, 2, 2), (1, 2, 1), (0, 1, 1), (1, 1, 1)] {
                let mut builder = SuperBlockBuilder::new(aarch64_ir::GuestMode::X86_64)?;
                let s = builder.add_source(GuestSource::new(0x1000))?;
                let mut b = builder.block(builder.entry())?;
                let abcd = b.read_state(s, Type::V128, StateSlot::Vector(0))?;
                let seed = b.read_state(s, Type::V128, StateSlot::Vector(1))?;
                let wk = b.read_state(s, Type::V128, StateSlot::Vector(2))?;
                let e = b.sha1_hash(s, seed)?;
                b.write_state(s, e, StateSlot::Vector(1))?;
                let v = [abcd, e, wk];
                let result = b.sha1_rounds(s, v[base], e, v[words], Sha1RoundKind::Choose)?;
                b.write_state(s, result, StateSlot::Vector(dst))?;
                b.exit(Some(s), ExitReason::Direct, ExitTarget::Guest(0x1001))?;
                let mut ir = builder.finish()?;
                aarch64_ir::optimize(&mut ir, false);
                let cfg = compiler.codegen_config(0, false, TranslationContext::BASELINE);
                let machine = aarch64_codegen::compile(&ir, &ContextBindings, cfg)
                    .unwrap_or_else(|err| panic!("{err:?}"));
                let output = RuntimeAbi::lower(
                    machine,
                    req,
                    &decoded,
                    None,
                    false,
                    &source,
                    AddressMode::Compact,
                    false,
                )
                .unwrap_or_else(|err| panic!("{err:?}"));
                let mut ctx = GuestContext::default();
                let mut inputs = [[1, 2, 3, 4], [0x8000_0003u32, 5, 6, 7], [8, 9, 10, 11]];
                ctx.xmm[..3].copy_from_slice(&inputs.map(pack));
                inputs[1] = [inputs[1][0].rotate_left(30), 0, 0, 0];
                inputs[usize::from(dst)] = rounds(inputs[base], inputs[1][0], inputs[words], 0);
                execute_block(&output, &mut ctx);
                assert_eq!(ctx.xmm[..3], inputs.map(pack));
            }
            Ok(())
        }
    }
}

#[test]
fn aesenc_rewrites_the_guest_xmm_home_in_place() {
    let output = compile_with(
        &[
            0x66, 0x0f, 0x38, 0xdc, 0xc1, // aesenc xmm0, xmm1
            0x66, 0x0f, 0x7f, 0x02, // movdqa [rdx], xmm0
            0xc3, // ret
        ],
        CompileRequest::new(0x1000),
        HostFeatures::AES,
        TranslationOptions::default(),
    );
    let xmm0 = u32::from(JIT_ABI.guest.vectors[0]);
    let aese = output
        .code_words()
        .iter()
        .copied()
        .filter(|word| word & 0xffff_fc00 == 0x4e28_4800)
        .collect::<Vec<_>>();
    let aesmc = output
        .code_words()
        .iter()
        .copied()
        .filter(|word| word & 0xffff_fc00 == 0x4e28_6800)
        .collect::<Vec<_>>();
    assert_eq!(aese.len(), 1, "AESENC lowers to one AESE");
    assert_eq!(aesmc.len(), 1, "AESENC lowers to one AESMC");
    assert!(
        aese.iter()
            .chain(aesmc.iter())
            .all(|word| word & 0x1f == xmm0),
        "AESE/AESMC must dest the xmm0 SRA home, not a copied temp: aese={aese:#x?} aesmc={aesmc:#x?}",
    );
    assert!(
        !output.code_words().iter().any(|&word| {
            word & 0xffe0_fc00 == 0x4ea0_1c00 && ((word >> 16) & 0x1f) == ((word >> 5) & 0x1f)
        }),
        "in-place AESENC must not copy the running state between AESE/AESMC",
    );
}

#[test]
fn avx_recovery_values_do_not_exhaust_vector_inputs() {
    let output = compile(&[
        0xc4, 0x63, 0x5d, 0x06, 0xe5, 0x20, // vperm2f128 ymm12,ymm4,ymm5,0x20
        0xc4, 0x63, 0x45, 0x06, 0xf6, 0x20, // vperm2f128 ymm14,ymm7,ymm6,0x20
        0xc4, 0x63, 0x5d, 0x06, 0xed, 0x31, // vperm2f128 ymm13,ymm4,ymm5,0x31
        0xc4, 0x63, 0x45, 0x06, 0xfe, 0x31, // vperm2f128 ymm15,ymm7,ymm6,0x31
        0xc4, 0x41, 0x3c, 0xc6, 0xd0, 0xa0, // vshufps ymm10,ymm8,ymm8,0xa0
        0xc4, 0x41, 0x34, 0xc6, 0xd9, 0x5f, // vshufps ymm11,ymm9,ymm9,0x5f
        0xc4, 0x41, 0x7e, 0x16, 0xc0, // vmovshdup ymm8,ymm8
        0xc4, 0x41, 0x34, 0xc6, 0xc9, 0x0a, // vshufps ymm9,ymm9,ymm9,0x0a
        0xc4, 0xc1, 0x1c, 0xc6, 0xe4, 0xb1, // vshufps ymm4,ymm12,ymm12,0xb1
        0xc4, 0xc1, 0x0c, 0xc6, 0xf6, 0xb1, // vshufps ymm6,ymm14,ymm14,0xb1
        0xc4, 0xc1, 0x14, 0xc6, 0xed, 0xb1, // vshufps ymm5,ymm13,ymm13,0xb1
        0xc4, 0xc1, 0x04, 0xc6, 0xff, 0xb1, // vshufps ymm7,ymm15,ymm15,0xb1
        0xc4, 0x41, 0x1c, 0x59, 0xe3, // vmulps ymm12,ymm12,ymm11
        0xc4, 0x41, 0x0c, 0x59, 0xf1, // vmulps ymm14,ymm14,ymm9
        0xc4, 0x41, 0x14, 0x59, 0xeb, // vmulps ymm13,ymm13,ymm11
        0xc4, 0x41, 0x04, 0x59, 0xf9, // vmulps ymm15,ymm15,ymm9
        0xc4, 0xc2, 0x2d, 0xa6, 0xe4, // vfmaddsub213ps ymm4,ymm10,ymm12
    ]);

    assert!(!output.code_words().is_empty());
}

#[test]
fn fma_pair_compiles_under_arm64ec_scratch_pressure() {
    let options = TranslationOptions::default();
    let constraints = RegisterConstraints::ARM64EC_SCRATCH_BUDGET
        .reserve_gpr(20)
        .reserve_gpr(22)
        .reserve_gpr(24)
        .reserve_vector(16)
        .reserve_vector(17);

    let output = compile_with_constraints(
        &[
            0xc4, 0x63, 0x5d, 0x06, 0xe5, 0x20, 0xc4, 0x63, 0x45, 0x06, 0xf6, 0x20, 0xc4, 0x63,
            0x5d, 0x06, 0xed, 0x31, 0xc4, 0x63, 0x45, 0x06, 0xfe, 0x31, 0xc4, 0x41, 0x3c, 0xc6,
            0xd0, 0xa0, 0xc4, 0x41, 0x34, 0xc6, 0xd9, 0x5f, 0xc4, 0x41, 0x7e, 0x16, 0xc0, 0xc4,
            0x41, 0x34, 0xc6, 0xc9, 0x0a, 0xc4, 0xc1, 0x1c, 0xc6, 0xe4, 0xb1, 0xc4, 0xc1, 0x0c,
            0xc6, 0xf6, 0xb1, 0xc4, 0xc1, 0x14, 0xc6, 0xed, 0xb1, 0xc4, 0xc1, 0x04, 0xc6, 0xff,
            0xb1, 0xc4, 0x41, 0x1c, 0x59, 0xe3, 0xc4, 0x41, 0x0c, 0x59, 0xf1, 0xc4, 0x41, 0x14,
            0x59, 0xeb, 0xc4, 0x41, 0x04, 0x59, 0xf9, 0xc4, 0xc2, 0x2d, 0xa6, 0xe4, 0xc4, 0xc2,
            0x3d, 0xa6, 0xf6, 0xc4, 0xc2, 0x2d, 0xa7, 0xed, 0xc4, 0xc2, 0x3d, 0xa7, 0xff, 0xc5,
            0x7c, 0x28, 0x9f, 0x00, 0x01, 0x00, 0x00, 0xc5, 0x5c, 0x58, 0xe5, 0xc5, 0x4c, 0x58,
            0xf7, 0xc5, 0x5c, 0x5c, 0xed, 0xc5, 0x4c, 0x5c, 0xff, 0xc4, 0x41, 0x1c, 0xc6, 0xe4,
            0xb1, 0xc4, 0x41, 0x0c, 0xc6, 0xf6, 0xb1, 0xc4, 0x41, 0x14, 0x57, 0xeb, 0xc4, 0x41,
            0x04, 0x57, 0xfb, 0xc4, 0xc1, 0x7c, 0x5c, 0xe4, 0xc4, 0xc1, 0x6c, 0x5c, 0xf6, 0xc4,
            0xc1, 0x74, 0x5c, 0xed, 0xc4, 0xc1, 0x64, 0x5c, 0xff, 0xc5, 0x9c, 0x58, 0xc0, 0xc5,
            0x8c, 0x58, 0xd2, 0xc5, 0x94, 0x58, 0xc9, 0xc5, 0x84, 0x58, 0xdb, 0xc5, 0x75, 0x14,
            0xcb, 0xc5, 0x55, 0x14, 0xd7, 0xc5, 0x7d, 0x14, 0xc2, 0xc5, 0x5d, 0x14, 0xde,
        ],
        options,
        constraints,
    );

    assert!(!output.code_words().is_empty());
}

#[test]
fn wide_fp_to_signed_pair_compiles_with_arm64ec_scratch_banks() {
    let constraints = RegisterConstraints::ARM64EC_SCRATCH_BUDGET
        .reserve_gpr(20)
        .reserve_gpr(21)
        .reserve_gpr(22)
        .reserve_gpr(23)
        .reserve_gpr(24)
        .reserve_gpr(30)
        .reserve_vector(5)
        .reserve_vector(6)
        .reserve_vector(7)
        .reserve_vector(8)
        .reserve_vector(9)
        .reserve_vector(10)
        .reserve_vector(11)
        .reserve_vector(12);

    let output = compile_with_constraints(
        &[0xc5, 0xfd, 0xe6, 0xc1], // vcvttpd2dq xmm0,ymm1
        TranslationOptions::default(),
        constraints,
    );

    assert_eq!(output.instruction_count(), 1);
}

#[test]
fn production_entry_compiles_exchange_and_flag_pressure_sequence() {
    let bytes = [
        0x87, 0x07, 0x48, 0x0f, 0xc9, 0x49, 0xb8, 0xa9, 0xe5, 0x2c, 0x09, 0x5a, 0xed, 0xdd, 0x16,
        0x48, 0xc1, 0xe3, 0x0d, 0x48, 0x0f, 0xbe, 0xc5, 0x4c, 0x0f, 0x44, 0xe0, 0x49, 0x31, 0xd1,
        0x48, 0xff, 0xca, 0x41, 0x0f, 0x94, 0xc3, 0x4c, 0x21, 0xc8, 0x49, 0x0f, 0xce, 0x49, 0x0f,
        0xb6, 0xdf, 0x48, 0x0f, 0xbe, 0xd9, 0x4c, 0x31, 0xfa, 0x41, 0x0f, 0x90, 0xc7,
    ];
    for end in [2, 5, 15, 19, 23, 27, 30, 33, 37, 40, 43, 47, 51, 54, 58] {
        let backend = Aarch64Backend::new(
            HostFeatures::empty(),
            TranslationOptions::default(),
            runtime::platform::native_platform(),
        );
        let result = backend.compiler().compile(
            CompileRequest::new(0x1000),
            &Code {
                rip: 0x1000,
                bytes: &bytes[..end],
            },
        );
        assert!(
            result.is_ok(),
            "production compilation failed at byte {end}: {:?}",
            result.err()
        );
    }
}

#[test]
fn production_entry_compiles_adc_and_exchange_pressure_sequence() {
    let bytes = [
        0x83, 0xfd, 0x98, 0x4d, 0x0f, 0xb6, 0xf0, 0x49, 0xff, 0xc4, 0x48, 0x31, 0xc2, 0x48, 0x21,
        0xc9, 0x4d, 0x0f, 0xb6, 0xe4, 0x49, 0x13, 0xc2, 0x49, 0xba, 0x6e, 0x82, 0xd7, 0x46, 0x84,
        0xe1, 0x88, 0x55, 0x49, 0xff, 0xc1, 0x4d, 0x13, 0xc4, 0x48, 0x0f, 0xca, 0x4c, 0x09, 0xe8,
        0x4c, 0x39, 0xfd, 0x49, 0x29, 0xc1, 0x49, 0x0f, 0xcb, 0x4d, 0x21, 0xd7, 0x48, 0x87, 0xeb,
        0x41, 0x0f, 0x96, 0xc4, 0x48, 0x0f, 0x44, 0xcd, 0x4c, 0x8b, 0xd1,
    ];
    for end in [
        3, 7, 10, 13, 16, 20, 23, 33, 36, 39, 42, 45, 48, 51, 54, 57, 60, 64, 68, 71,
    ] {
        let backend = Aarch64Backend::new(
            HostFeatures::empty(),
            TranslationOptions::default(),
            runtime::platform::native_platform(),
        );
        let result = backend.compiler().compile(
            CompileRequest::new(0x1000),
            &Code {
                rip: 0x1000,
                bytes: &bytes[..end],
            },
        );
        assert!(
            result.is_ok(),
            "production compilation failed at byte {end}: {:?}",
            result.err()
        );
    }
}

#[test]
fn production_entry_compiles_scalar_state() {
    let output = compile(&[0x48, 0xc7, 0xc0, 42, 0, 0, 0]); // mov rax, 42

    assert_eq!(output.guest_start(), 0x1000);
    assert_eq!(output.guest_end(), 0x1007);
    assert_eq!(output.instruction_count(), 1);
    assert!(!output.code_words().is_empty());
    assert_eq!(
        output.primary_entrypoint().map(|entry| entry.access),
        Some(EntrypointAccess::PrimaryDirect)
    );
}

#[test]
fn cache_line_maintenance_records_precise_fault_sites() {
    let bytes = [
        0x0f, 0xae, 0x38, // clflush [rax]
        0x66, 0x0f, 0xae, 0x3b, // clflushopt [rbx]
        0x66, 0x0f, 0xae, 0x31, // clwb [rcx]
    ];
    let backend = Aarch64Backend::new(
        HostFeatures::CACHE_MAINTENANCE,
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let output = backend
        .compiler()
        .compile(
            CompileRequest::new(0x1000),
            &Code {
                rip: 0x1000,
                bytes: &bytes,
            },
        )
        .unwrap_or_else(|error| panic!("cache maintenance compilation failed: {error}"));

    assert_eq!(
        output
            .faults
            .iter()
            .map(|fault| fault.guest_ip())
            .collect::<Vec<_>>(),
        [0x1000, 0x1003, 0x1007],
    );
}

#[test]
fn multiblock_compilation_has_one_runtime_entry() {
    let output = compile_multiblock(&[
        0x85, 0xc0, // test eax,eax
        0x74, 0x06, // je 0x100a
        0xbb, 1, 0, 0, 0,    // mov ebx,1
        0xc3, // ret
        0xbb, 2, 0, 0, 0,    // mov ebx,2
        0xc3, // ret
    ]);
    let entries = CompileOutput::entrypoints(&output);

    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].guest_rip, 0x1000);
}

#[test]
fn backward_loop_target_has_a_reusable_runtime_entry() {
    let output = compile_multiblock(&[
        0x31, 0xc0, // xor eax,eax
        0xff, 0xc0, // inc eax
        0x83, 0xf8, 0x0a, // cmp eax,10
        0x75, 0xf9, // jne 0x1002
        0xc3, // ret
    ]);
    let entries = CompileOutput::entrypoints(&output);
    let loop_entry = entries.iter().find(|entry| entry.guest_rip == 0x1002);
    assert!(loop_entry.is_some_and(|entry| entry.allow_direct_link()));
}

#[test]
fn unproven_call_continuation_remains_external() {
    let output = compile_multiblock(&[
        0xe8, 0x7b, 0, 0, 0, // call 0x1080
        0x62, 0xf1, 0x7c, 0x48, 0x58, 0xc0, // unsupported vaddps zmm0,zmm0,zmm0
    ]);
    let entries = CompileOutput::entrypoints(&output);

    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].guest_rip, 0x1000);
    assert!(
        output
            .pending_links
            .iter()
            .any(|link| link.target_rip == 0x1005),
        "an unproven continuation must resolve through a separate compilation"
    );
}

#[test]
fn static_transfers_publish_link_metadata() {
    let output = compile(&[0xeb, 0x00]); // jmp 0x1002
    let [site] = output.pending_links.as_slice() else {
        panic!("direct branch must publish one link site");
    };
    assert_eq!(site.target_rip, 0x1002);
    assert_eq!(site.exit_rip, 0x1000);
    assert_eq!(site.exit_tag, runtime::execution::ExitTag::Branch);

    let output = compile(&[0xe8, 0x00, 0x00, 0x00, 0x00]); // call 0x1005
    let [callee, continuation] = output.pending_links.as_slice() else {
        panic!("direct call must publish callee and continuation link sites");
    };
    assert_eq!(callee.target_rip, 0x1005);
    assert_eq!(callee.exit_rip, 0x1000);
    assert_eq!(callee.exit_tag, runtime::execution::ExitTag::Call);
    assert_eq!(continuation.target_rip, 0x1005);
    assert_eq!(continuation.exit_rip, 0x1005);
    assert_eq!(
        continuation.exit_tag,
        runtime::execution::ExitTag::Fallthrough
    );
}

#[test]
fn static_links_embed_private_veneers() {
    let output = compile(&[0x74, 0x7e]); // je 0x1080, otherwise fall through to 0x1002
    assert_eq!(output.pending_links.len(), 2);

    let words = output.code_words();
    let mut offsets = Vec::new();
    for link in &output.pending_links {
        let offset = link.veneer_offset as usize;
        assert_eq!(offset % 8, 0, "link veneer must be 8-byte aligned");
        assert!(
            offsets.iter().all(|&existing| existing != offset),
            "static links must not share writable veneer literals"
        );
        offsets.push(offset);

        let start = offset / 4;
        let veneer = words
            .get(start..start + 4)
            .unwrap_or_else(|| panic!("link veneer must be inside its compiled unit"));
        assert_eq!(
            veneer,
            [
                enc::ldr_literal(1, JIT_ABI.runtime.resolver_scratch.into(), 2),
                enc::br(JIT_ABI.runtime.resolver_scratch.into()),
                0,
                0,
            ]
        );
    }
}

#[test]
fn static_transfers_share_link_miss_code() {
    let output = compile(&[0x74, 0x7e]); // je 0x1080, otherwise fall through to 0x1002
    assert_eq!(output.pending_links.len(), 2);

    let words = output.code_words();
    let mut miss = None;
    for link in &output.pending_links {
        let patch = link.site_offset as usize / 4;
        let word = words[patch];
        assert_eq!(word & 0xfc00_0000, enc::bl(0) & 0xfc00_0000);
        let delta = ((word << 6) as i32 >> 6) as isize;
        let target = patch
            .checked_add_signed(delta)
            .unwrap_or_else(|| panic!("link miss branch target is invalid"));
        assert_eq!(*miss.get_or_insert(target), target);
    }

    let miss = miss.unwrap_or_else(|| panic!("link miss code is absent"));
    assert_eq!(
        words[miss],
        enc::ldr_uoff(
            1,
            2,
            28,
            (GuestContextLayout::JIT_LINK_MISS_ENTRY / 8) as u32,
        )
    );
    assert_eq!(words[miss + 1], enc::br(2));
}

#[test]
fn heap_callret_stack_push_checks_its_lower_bound() {
    let bytes = &[0xe8, 0x00, 0x00, 0x00, 0x00]; // call 0x1005
    let checked = compile(bytes);
    let guarded = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions {
            runtime_capabilities: crate::RuntimeCapabilities {
                callret_guard_pages: true,
                ..crate::RuntimeCapabilities::default()
            },
            ..TranslationOptions::default()
        },
    );
    let base_load = enc::ldr_uoff(
        1,
        JIT_ABI.runtime.resolver_scratch.into(),
        JIT_ABI.context.into(),
        (GuestContextLayout::CALLRET_STACK_BASE / 8) as u32,
    );
    let end_load = enc::ldr_uoff(
        1,
        JIT_ABI.shadow_stack.into(),
        JIT_ABI.context.into(),
        (GuestContextLayout::CALLRET_STACK_END / 8) as u32,
    );
    let check = [
        base_load,
        enc::eor_shifted(
            1,
            JIT_ABI.runtime.resolver_scratch.into(),
            JIT_ABI.shadow_stack.into(),
            JIT_ABI.runtime.resolver_scratch.into(),
            0,
            0,
        ),
        enc::cbnz(1, JIT_ABI.runtime.resolver_scratch.into(), 2),
        end_load,
    ];

    assert!(
        checked
            .code_words()
            .windows(check.len())
            .any(|words| words == check)
    );
    assert!(!guarded.code_words().contains(&base_load));
    let call = guarded
        .pending_links
        .iter()
        .find(|link| link.exit_tag == runtime::execution::ExitTag::Call)
        .expect("direct call must retain its link record");
    assert!(call.site_offset < guarded.epilogue_offset);
    assert!(call.veneer_offset >= guarded.epilogue_offset);
    let call_word = call.site_offset as usize / 4;
    let words = guarded.code_words();
    let transfer = u32::from(JIT_ABI.runtime.transfer);
    assert_eq!(words[call_word - 2] & 0x9f00_001f, enc::adr(transfer, 0));
    assert_eq!(
        words[call_word - 1],
        enc::stp_pre(
            1,
            words[call_word - 1] & 31,
            transfer,
            u32::from(JIT_ABI.shadow_stack),
            -2,
        )
    );
}

#[test]
fn indirect_call_publishes_its_continuation() {
    let output = compile(&[0xff, 0xd0]); // call rax
    let [continuation] = output.pending_links.as_slice() else {
        panic!("indirect call must publish one continuation link site");
    };

    assert_eq!(continuation.target_rip, 0x1002);
    assert_eq!(continuation.exit_rip, 0x1002);
    assert_eq!(
        continuation.exit_tag,
        runtime::execution::ExitTag::Fallthrough
    );
}

#[test]
fn call_return_addresses_follow_the_host_call() {
    for guarded in [false, true] {
        for indirect in [false, true] {
            let bytes: &[u8] = if indirect {
                &[0xff, 0xd0]
            } else {
                &[0xe8, 0x7b, 0, 0, 0]
            };
            let mut options = TranslationOptions::default();
            options.runtime_capabilities.callret_guard_pages = guarded;
            let output = compile_with(
                bytes,
                CompileRequest::new(0x1000),
                HostFeatures::empty(),
                options,
            );
            let continuation = output
                .pending_links
                .iter()
                .find(|link| link.exit_tag == runtime::execution::ExitTag::Fallthrough)
                .expect("external continuation must remain linkable");
            let landing = continuation.site_offset as usize / 4;
            let words = output.code_words();
            assert!(
                words[landing - 1] & 0xfc00_0000 == enc::bl(0)
                    || words[landing - 1] == enc::blr(JIT_ABI.runtime.resolver_scratch.into())
            );
            let register = if indirect && guarded {
                JIT_ABI.runtime.cache_address
            } else {
                JIT_ABI.runtime.transfer
            };
            let address = (0..landing)
                .rfind(|&index| words[index] & 0x9f00_001f == enc::adr(register.into(), 0))
                .expect("software return address must be computed before the call");
            assert_eq!(
                words[address],
                enc::adr(register.into(), ((landing - address) * 4) as i32)
            );
            assert!(output.pushes_callret());
        }
    }
}

#[test]
fn inline_indirect_jump_and_call_build_valid_split_plan() {
    let mut options = TranslationOptions::default();
    options.runtime_capabilities.callret_guard_pages = true;

    let jmp_out = compile_with(
        &[0xff, 0xe0],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options,
    );
    let jmp_hot_words = (jmp_out.epilogue_offset / 4) as usize;
    assert!(
        jmp_out.code_words()[..jmp_hot_words]
            .contains(&enc::br(JIT_ABI.runtime.resolver_scratch.into()))
    );
    assert!(jmp_out.split_plan.is_some());

    let call_out = compile_with(
        &[0xff, 0xd0],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options,
    );
    let call_hot_words = (call_out.epilogue_offset / 4) as usize;
    assert!(
        call_out.code_words()[..call_hot_words]
            .contains(&enc::blr(JIT_ABI.runtime.resolver_scratch.into()))
    );
    assert!(call_out.pushes_callret());
    assert!(call_out.split_plan.is_some());
}

#[test]
fn overlapping_indirect_call_thunks_do_not_decode_misaligned_continuations() {
    let thunk = [0x41, 0xff, 0x15, 0, 0, 0, 0, 0];
    let bytes = thunk.repeat(4);
    let output = compile_multiblock(&bytes);

    assert_eq!(output.instruction_count(), 1);
    assert_eq!(CompileOutput::entrypoints(&output).len(), 1);
    let [continuation] = output.pending_links.as_slice() else {
        panic!("the deferred continuation must remain externally reachable");
    };
    assert_eq!(continuation.target_rip, 0x1007);
}

#[test]
fn normal_indirect_call_keeps_its_inline_continuation() {
    let output = compile_multiblock(&[
        0xff, 0xd0, // call rax
        0xff, 0xc3, // inc ebx
        0xc3, // ret
    ]);

    assert_eq!(output.instruction_count(), 3);
    assert!(
        CompileOutput::entrypoints(&output)
            .iter()
            .any(|entry| entry.guest_rip == 0x1002)
    );
}

#[test]
fn dynamic_transfers_have_no_static_links() {
    for bytes in [&[0xff, 0xe0][..], &[0xc3][..]] {
        let output = compile(bytes);

        assert!(
            output.pending_links.is_empty(),
            "dynamic transfers must not publish static patch sites"
        );
        assert!(!output.code_words().is_empty());
    }
}

#[cfg(not(target_arch = "arm64ec"))]
#[test]
fn aapcs_dynamic_transfers_skip_the_ec_hook() {
    let output = compile(&[0xff, 0xe0]); // jmp rax
    let hook_load = enc::ldr_uoff(
        1,
        JIT_ABI.runtime.resolver_scratch.into(),
        JIT_ABI.context.into(),
        (GuestContextLayout::JIT_DYNAMIC_TRANSFER / 8) as u32,
    );
    assert!(!output.code_words().contains(&hook_load));
}

#[test]
fn production_entry_compiles_canonical_flags() {
    let output = compile(&[0x48, 0x11, 0xd8]); // adc rax, rbx

    assert_eq!(output.instruction_count(), 1);
    assert!(!output.code_words().is_empty());
}

#[test]
fn production_entry_compiles_wide_unsigned_multiply_flags() {
    let output = compile(&[0x48, 0xf7, 0xe0]); // mul rax

    assert_eq!(output.instruction_count(), 1);
}

#[test]
fn exit_flags_compile_after_partial_register_pressure() {
    let output = compile(&[
        0x66, 0xf7, 0xd0, // not ax
        0x66, 0xf7, 0xd1, // not cx
        0x66, 0xf7, 0xd2, // not dx
        0x66, 0xf7, 0xd3, // not bx
        0x66, 0xf7, 0xd5, // not bp
        0x66, 0xf7, 0xd6, // not si
        0x66, 0xf7, 0xd7, // not di
        0x66, 0x41, 0xf7, 0xd1, // not r9w
        0x66, 0x41, 0xff, 0xc8, // dec r8w
        0xeb, 0xfe, // jmp $
    ]);

    assert_eq!(output.instruction_count(), 10);
}

#[test]
fn compiles_libgcc_boolean_normalization_block() {
    let bytes = [
        0x89, 0xc2, // mov edx, eax
        0x45, 0x31, 0xf6, // xor r14d, r14d
        0x41, 0xba, 0x01, 0x00, 0x00, 0x00, // mov r10d, 1
        0xf7, 0xd2, // not edx
        0x80, 0xe2, 0xe6, // and dl, 0xe6
        0x41, 0x0f, 0x94, 0xc6, // sete r14b
        0xe9, 0xf9, 0xf9, 0xff, 0xff, // jmp rel32
    ];
    let output = compile(&bytes);
    assert_eq!(output.instruction_count(), 7);
}

#[test]
fn loaded_unsigned_comparisons_widen_only_unobserved_signed_flags() {
    for (size, load, comparison) in [
        (IntegerSize::I8, 0xb6, &[0x38, 0xc8][..]),
        (IntegerSize::I16, 0xb7, &[0x66, 0x39, 0xc8][..]),
    ] {
        for (condition, unsigned) in [
            (0x92, true),  // setb dl
            (0x93, true),  // setae dl
            (0x94, true),  // sete dl
            (0x95, true),  // setne dl
            (0x96, true),  // setbe dl
            (0x97, true),  // seta dl
            (0x98, false), // sets dl
            (0x90, false), // seto dl
            (0x9c, false), // setl dl
        ] {
            let mut bytes = vec![0x0f, load, 0x07, 0x0f, load, 0x0e];
            bytes.extend_from_slice(comparison);
            bytes.extend_from_slice(&[0x0f, condition, 0xc2, 0x01, 0xc8, 0xc3]);
            let mut ir = lift(&bytes);
            aarch64_ir::optimize(&mut ir, false);
            let comparison = ir
                .instructions()
                .find(|(_, instruction)| instruction.opcode() == Opcode::SubNzcv)
                .expect("the condition needs comparison flags")
                .1;
            assert_eq!(
                IntegerSize::decode(comparison.aux()),
                Some(if unsigned { IntegerSize::I32 } else { size }),
                "{size:?}, condition {condition:x}"
            );
            compile(&bytes);
        }
    }
}

#[test]
fn narrow_immediate_compare_used_only_for_zf_keeps_its_width() {
    let ir = lift(&[
        0x31, 0xc0, // xor eax,eax
        0x66, 0x41, 0x83, 0xfd, 0x20, // cmp r13w,0x20
        0x0f, 0x95, 0xc0, // setne al
        0x44, 0x01, 0xe8, // add eax,r13d
        0xc3, // ret
    ]);

    let comparison = ir
        .instructions()
        .find(|(_, instruction)| instruction.opcode() == Opcode::SubNzcv)
        .map(|(_, instruction)| instruction)
        .expect("the narrow non-zero comparison must remain");
    assert_eq!(
        IntegerSize::decode(comparison.aux()),
        Some(IntegerSize::I16)
    );
}

#[test]
fn narrow_compare_reads_its_backing_low_byte() {
    let output = compile(&[
        0x3c, 0x02, // cmp al,2
        0x48, 0x83, 0xd1, 0x00, // adc rcx,0
        0x84, 0xc0, // test al,al
        0x75, 0x10, // jne outside the supplied window
    ]);
    let registers = 0x1f | (0x1f << 5);
    let uxtb = enc::ubfm(0, 0, 0, 0, 7) & !registers;

    assert!(
        output
            .code_words()
            .iter()
            .all(|word| *word & !registers != uxtb)
    );
}

#[test]
fn reuses_written_subregister_for_following_zero_extend() {
    let output = compile(&[
        0x48, 0x85, 0xc0, // test rax,rax
        0x0f, 0x94, 0xc0, // sete al
        0x0f, 0xb6, 0xc0, // movzx eax,al
        0xc3, // ret
    ]);

    assert_eq!(output.instruction_count(), 4);
}

#[test]
fn low_byte_write_into_known_zero_gpr_avoids_insert() {
    let ir = lift(&[
        0x31, 0xc0, // xor eax,eax
        0x48, 0x85, 0xdb, // test rbx,rbx
        0x0f, 0x94, 0xc0, // sete al
        0x01, 0xc8, // add eax,ecx
        0xc3, // ret
    ]);

    assert!(
        ir.instructions()
            .all(|(_, instruction)| instruction.opcode() != Opcode::Insert)
    );
}

#[test]
fn static_conditional_exits_share_guest_state_publication() {
    let output = compile(&[
        0x4c, 0x89, 0xe7, // mov rdi,r12
        0x48, 0x8b, 0x41, 0x10, // mov rax,[rcx+0x10]
        0x48, 0xc1, 0xef, 0x0c, // shr rdi,0xc
        0x48, 0x89, 0xfe, // mov rsi,rdi
        0x48, 0x31, 0xc6, // xor rsi,rax
        0x48, 0x39, 0xc7, // cmp rdi,rax
        0x74, 0x10, // je outside the supplied window
    ]);
    const MOV_REGISTER_MASK: u32 = 0xffe0_ffe0;
    const MOV_REGISTER: u32 = 0xaa00_03e0;
    let state_registers = [
        JIT_ABI.guest.gprs[0],
        JIT_ABI.guest.gprs[6],
        JIT_ABI.guest.gprs[7],
    ];
    let state_moves = output
        .code_words()
        .iter()
        .filter(|word| {
            **word & MOV_REGISTER_MASK == MOV_REGISTER
                && state_registers.contains(&((**word & 0x1f) as u8))
        })
        .count();

    assert_eq!(
        state_moves, 3,
        "both static exits should share one publication of modified guest GPRs"
    );
    assert_eq!(output.exit_count, 2);
}

#[test]
fn production_entry_preserves_fault_boundary() {
    let output = compile(&[
        0xb8, 7, 0, 0, 0, // mov eax,7
        0x8b, 0x11, // mov edx,[rcx]
    ]);

    let [point] = output.statepoints.as_slice() else {
        panic!("faulting load must publish one statepoint");
    };
    assert_eq!(point.guest_ip(), 0x1005);
    assert_eq!(output.faults.len(), 1);
    assert!(output.body_word_offset + point.word_offset() < output.code_words().len() as u32);
}

#[test]
fn fault_state_uses_signal_context() {
    let output = compile_multiblock(&[
        0x85, 0xc0, // test eax,eax
        0x74, 0x05, // je taken
        0x83, 0xc1, 0x01, // add ecx,1
        0xeb, 0x03, // jmp join
        0x83, 0xc1, 0x01, // taken: add ecx,1
        0x89, 0x0e, // join: mov [rsi],ecx
        0x31, 0xc0, // xor eax,eax
        0xc3, // ret
    ]);
    output
        .statepoints
        .iter()
        .find(|point| point.guest_ip() == 0x100c)
        .unwrap_or_else(|| panic!("faulting store must have a statepoint"));
}

#[test]
fn acqrel_store_builds_cold_ordered_fallback() {
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::code::CodeHeapPlatform {
            page_size: || 4096,
            map_exec_region: |_| None,
            commit_exec_range: |_, _| true,
            unmap_exec_region: |_, _| true,
            protect_guard_page: |_, _| {},
            begin_write_window: || {},
            end_write_window: || {},
            sync_instruction_visibility: |_, _| {},
        },
    );
    let mut output = backend
        .compiler()
        .compile(
            CompileRequest::new(0x1000),
            &Code {
                rip: 0x1000,
                bytes: &[0x89, 0x11],
            },
        )
        .unwrap();
    assert!(output.tso_patches.is_empty());
    let stlr_dword = enc::stlr(2, 0, 0) & !0x3ff;
    let fault_index = output
        .code_words()
        .iter()
        .position(|word| word & !0x3ff == stlr_dword)
        .expect("acqrel store emits stlr");
    let mut region = vec![0_u32; 16 + output.code_words().len()];
    let stub_len = 16 * 4;
    region[16..].copy_from_slice(output.code_words());
    let region_start = region.as_mut_ptr() as u64;
    let entry = region_start + u64::from(stub_len);
    Backend::on_code_region_published(
        &backend,
        runtime::code::CodeRegionStubPool {
            region_start,
            region_end: region_start + (region.len() as u64) * 4,
            stub_base: region_start,
            stub_len,
            generation: 1,
        },
    );
    Backend::on_code_published(&backend, &mut output, entry);
    let fault_pc = entry + (fault_index as u64) * 4;
    assert_eq!(
        backend.resolve_fault(
            fault_pc,
            crate::HostFaultKind::Alignment,
            &PinnedMachineState
        ),
        crate::FaultAction::Redirect {
            host_pc: region_start
        },
    );
    assert_eq!(region[0], aarch64_asm::enc::dmb(0xb));
    assert_ne!(region[1], 0);
    assert_eq!(region[2] & 0xfc00_0000, 0x1400_0000);
    assert_eq!(region[16 + fault_index] & 0xfc00_0000, 0x1400_0000);
    assert_eq!(
        backend.resolve_fault(
            region_start + 4,
            crate::HostFaultKind::Access,
            &PinnedMachineState
        ),
        crate::FaultAction::Recover { state_pc: fault_pc },
    );

    let cacheable = backend
        .compiler()
        .compile_cacheable_in(
            CompileRequest::new(0x1000),
            &Code {
                rip: 0x1000,
                bytes: &[0x89, 0x11],
            },
            runtime::compile::TranslationContext::BASELINE,
            runtime::artifact_cache::ArtifactRequirements::ALL,
        )
        .unwrap();
    let [
        TsoPatch::Store {
            fault_offset,
            fallback_offset,
            branch_word,
        },
    ] = cacheable.tso_patches.as_slice()
    else {
        panic!("cacheable acqrel store must publish one adaptive TSO site");
    };
    let word = |offset: u32| (offset / 4) as usize;
    assert_ne!(cacheable.code_words()[word(*fault_offset)], *branch_word);
    assert_eq!(
        cacheable.code_words()[word(*fallback_offset)],
        aarch64_asm::enc::dmb(0xb)
    );
}

#[test]
fn acqrel_load_has_no_hot_padding_and_keeps_cold_fault_state() {
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::code::CodeHeapPlatform {
            page_size: || 4096,
            map_exec_region: |_| None,
            commit_exec_range: |_, _| true,
            unmap_exec_region: |_, _| true,
            protect_guard_page: |_, _| {},
            begin_write_window: || {},
            end_write_window: || {},
            sync_instruction_visibility: |_, _| {},
        },
    );
    let bytes = &[0xb8, 7, 0, 0, 0, 0x8b, 0x11, 0x83, 0xc2, 1];
    let mut output = backend
        .compiler()
        .compile(CompileRequest::new(0x1000), &Code { rip: 0x1000, bytes })
        .unwrap();
    assert!(output.tso_patches.is_empty());
    let ldar_dword = enc::ldar(2, 0, 0) & !0x3ff;
    let fault_index = output
        .code_words()
        .iter()
        .position(|word| word & !0x3ff == ldar_dword)
        .expect("acqrel load emits ldar");
    assert_ne!(output.code_words()[fault_index + 1], enc::nop());
    let mut region = vec![0_u32; 16 + output.code_words().len()];
    let stub_len = 16 * 4;
    region[16..].copy_from_slice(output.code_words());
    let region_start = region.as_mut_ptr() as u64;
    let entry = region_start + u64::from(stub_len);
    Backend::on_code_region_published(
        &backend,
        runtime::code::CodeRegionStubPool {
            region_start,
            region_end: region_start + (region.len() as u64) * 4,
            stub_base: region_start,
            stub_len,
            generation: 1,
        },
    );
    Backend::on_code_published(&backend, &mut output, entry);
    let hot_pc = entry + (fault_index as u64) * 4;
    assert_eq!(
        backend.resolve_fault(hot_pc, crate::HostFaultKind::Alignment, &PinnedMachineState),
        crate::FaultAction::Redirect {
            host_pc: region_start
        },
    );
    assert_eq!(region[1], enc::dmb(0x9));
    assert_eq!(
        backend.resolve_fault(
            region_start,
            crate::HostFaultKind::Access,
            &PinnedMachineState
        ),
        crate::FaultAction::Recover { state_pc: hot_pc },
    );
    let mut context = GuestContext::default();
    let site = backend
        .recover_fault(region_start, &PinnedMachineState, &mut context)
        .unwrap()
        .unwrap();
    assert_eq!(site.guest_ip, 0x1005);
    assert_eq!(context.rip, 0x1005);
    assert_eq!(context.gpr[0], 7);
    assert_eq!(
        backend
            .recover_signal(region_start + 4, &PinnedMachineState, &mut context)
            .unwrap(),
        None,
    );
}

#[test]
fn load_cache_metadata_rejects_the_old_inline_rewrite() {
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let mut output = backend
        .compiler()
        .compile_cacheable_in(
            CompileRequest::new(0x1000),
            &Code {
                rip: 0x1000,
                bytes: &[0x8b, 0x11],
            },
            runtime::compile::TranslationContext::BASELINE,
            runtime::artifact_cache::ArtifactRequirements::ALL,
        )
        .unwrap();
    let [
        TsoPatch::Load {
            fault_offset,
            fallback_offset,
            ..
        },
    ] = output.tso_patches.as_slice()
    else {
        panic!("expected a load fallback")
    };
    let old = TsoPatch::Load {
        fault_offset: *fault_offset,
        fallback_offset: fault_offset + 4,
        branch_word: output.code_words()[(*fallback_offset / 4) as usize],
    };
    assert!(!old.is_valid(output.code_words(), output.epilogue_offset));
    output.tso_patches[0] = old;
    let image = CodeImage::new(CodeImageId::new([0x5a; CodeImageId::LEN]), 0x1000, 0x2000).unwrap();
    let metadata = output.encode_cache_metadata(image).unwrap();
    assert!(matches!(
        super::output::Aarch64CompileOutput::decode_cache_metadata(
            output.code_words().to_vec(),
            &metadata,
            image,
        ),
        Err(super::output::CacheMetadataError::InvalidMetadata),
    ));
}

#[test]
fn acquire_load_reuses_its_base_and_recovers_both_fault_paths() {
    for features in [HostFeatures::empty(), HostFeatures::RCPC] {
        for (bytes, size) in [
            (&[0x0f, 0xb6, 0x00][..], 0),
            (&[0x0f, 0xb7, 0x00][..], 1),
            (&[0x8b, 0x00][..], 2),
            (&[0x48, 0x8b, 0x00][..], 3),
        ] {
            let backend = Aarch64Backend::new(
                features,
                TranslationOptions::default(),
                runtime::platform::native_platform(),
            );
            let mut output = backend
                .compiler()
                .compile(CompileRequest::new(0x1000), &Code { rip: 0x1000, bytes })
                .unwrap();
            let opcode = if features.contains(HostFeatures::RCPC) {
                enc::ldapr(size, 0, 0)
            } else {
                enc::ldar(size, 0, 0)
            };
            let (index, word) = output
                .code_words()
                .iter()
                .copied()
                .enumerate()
                .find(|(_, word)| word & !0x3ff == opcode)
                .unwrap();
            assert_eq!(
                word & 31,
                (word >> 5) & 31,
                "size={size} code={:08x?}",
                output.code_words()
            );
            let entry = 0x30_0000;
            let hot = entry + index as u64 * 4;
            let mut sites = vec![hot];
            for patch in &output.tso_patches {
                let TsoPatch::Load {
                    fault_offset,
                    fallback_offset,
                    ..
                } = patch
                else {
                    panic!("expected a load fallback");
                };
                assert_eq!(u64::from(*fault_offset), hot - entry);
                assert!(patch.is_valid(output.code_words(), output.epilogue_offset));
                sites.push(entry + u64::from(*fallback_offset));
            }
            Backend::on_code_published(&backend, &mut output, entry);
            for pc in sites {
                assert_eq!(
                    backend.resolve_fault(pc, crate::HostFaultKind::Access, &PinnedMachineState),
                    crate::FaultAction::Recover { state_pc: hot },
                );
                let mut context = GuestContext::default();
                let site = backend
                    .recover_fault(pc, &PinnedMachineState, &mut context)
                    .unwrap()
                    .unwrap();
                assert_eq!(site.guest_ip, 0x1000);
                assert_eq!(context.gpr[0], 7);
            }
        }
    }
}

#[test]
fn published_recovery_tail_keeps_every_section() {
    let mut output = compile(&[
        0xb8, 7, 0, 0, 0, // mov eax,7
        0x8b, 0x11, // mov edx,[rcx]
        0x01, 0x02, // add [rdx],eax
        0x8b, 0x41, 0x08, // mov eax,[rcx+8]
    ]);
    let values = output.recovery_values.clone();
    let flags = output.flag_recipes.clone();
    let immediates = output.recovery_immediates.clone();
    let source_map = output.source_map.clone();
    let faults = output.faults.clone();
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );

    Backend::on_code_published(&backend, &mut output, 0x20_0000);
    let tail = output
        .published_exceptions
        .unwrap_or_else(|| panic!("publication must store a recovery tail"))
        .recovery;
    assert_eq!(tail.recovery_values_vec(), values);
    let stored_flags = tail.flag_recipes_vec();
    assert_eq!(stored_flags.len(), flags.len());
    for (index, recipe) in flags.iter().enumerate() {
        assert_eq!(tail.flag_recipe(index), Some(*recipe));
    }
    assert_eq!(tail.recovery_immediates_vec(), immediates);
    assert_eq!(tail.to_owned_source_map(), source_map);
    assert_eq!(tail.fault_count(), faults.len());
    for fault in &faults {
        assert!(tail.find_fault(fault.word_offset()).is_some());
        assert!(tail.statepoint_at_or_before(fault.word_offset()).is_some());
    }
    assert!(!faults.is_empty());
    assert_eq!(tail.guest_start(), output.guest_base);
    assert_eq!(tail.guest_end(), output.guest_end);
}

#[test]
fn published_fault_recovers_canonical_guest_state() {
    let mut output = compile(&[
        0xb8, 7, 0, 0, 0, // mov eax,7
        0x8b, 0x11, // mov edx,[rcx]
    ]);
    let entry = 0x20_0000;
    let fault_pc = entry
        + u64::from(output.body_word_offset + output.faults[0].word_offset()).saturating_mul(4);
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );

    Backend::on_code_published(&backend, &mut output, entry);
    assert!(
        !output.faults.is_empty(),
        "publication must retain cache-export fault metadata"
    );
    let site = backend
        .fault_site(fault_pc)
        .unwrap_or_else(|| panic!("fault PC must expose immutable site metadata"));
    assert_eq!(site.guest_ip, 0x1005);
    assert_eq!(site.block_start, 0x1000);
    assert_eq!(site.block_end, 0x1007);

    let mut context = GuestContext::default();
    context.gpr[0] = u64::MAX;
    let access = backend
        .recover_fault(fault_pc, &PinnedMachineState, &mut context)
        .unwrap_or_else(|error| panic!("fault state must recover: {error:?}"))
        .unwrap_or_else(|| panic!("fault PC must be indexed"));

    assert_eq!(access.guest_ip, 0x1005);
    assert_eq!(
        access.host_return,
        entry + u64::from(output.epilogue_offset)
    );
    assert_eq!(
        access.kind,
        crate::FaultKind::Memory {
            bytes: 4,
            write: false,
        }
    );
    assert_eq!(access.block_start, 0x1000);
    assert_eq!(access.block_end, 0x1007);
    assert_eq!(access.instruction_count, 2);
    assert_eq!(context.rip, 0x1005);
    assert_eq!(context.gpr[0], 7);
    assert_eq!(
        backend
            .recover_fault(fault_pc + 4, &PinnedMachineState, &mut context)
            .unwrap_or_else(|error| panic!("lookup must remain valid: {error:?}")),
        None
    );
}

#[test]
fn call_return_signal_uses_the_callee_state() {
    for guarded in [false, true] {
        let mut options = precise_options();
        options.runtime_capabilities.callret_guard_pages = guarded;
        let mut output = compile_with(
            &[
                0xb8, 1, 0, 0, 0, // mov eax,1
                0x83, 0xc0, 2, // add eax,2
                0xe8, 0x73, 0, 0, 0, // call 0x1080
            ],
            CompileRequest::new(0x1000),
            HostFeatures::empty(),
            options,
        );
        let site = output.call_returns[0];
        let image_id = CodeImageId::new([0x35; CodeImageId::LEN]);
        let image = CodeImage::new(image_id, 0x1000, 0x2000).unwrap();
        let moved = CodeImage::new(image_id, 0x5000, 0x6000).unwrap();
        let encoded = output.encode_cache_metadata(image).unwrap();
        let decoded = super::output::Aarch64CompileOutput::decode_cache_metadata(
            output.code_words().to_vec(),
            &encoded,
            moved,
        )
        .unwrap();
        assert_eq!(decoded.call_returns[0].word_offset, site.word_offset);
        assert_eq!(decoded.call_returns[0].guest_ip, 0x500d);
        let entry = 0x20_0000;
        let backend = Aarch64Backend::new(
            HostFeatures::empty(),
            options,
            runtime::platform::native_platform(),
        );
        Backend::on_code_published(&backend, &mut output, entry);
        let mut context = GuestContext::default();
        assert!(
            backend
                .recover_signal(
                    entry + u64::from(site.transfer_word_offset) * 4,
                    &PinnedMachineState,
                    &mut context,
                )
                .unwrap()
                .is_none()
        );
        let restored = backend
            .recover_signal(
                entry + u64::from(site.word_offset) * 4,
                &PinnedMachineState,
                &mut context,
            )
            .unwrap()
            .expect("call return must have a resumable state");
        assert_eq!(context.rip, 0x100d);
        assert_eq!(context.gpr[0], 7);
        assert_eq!(context.arithmetic_flags & 1, 1);
        assert_eq!(restored.frame_bytes, 0);
    }
}

struct PinnedMachineState;

impl MachineState for PinnedMachineState {
    fn gpr(&self, index: u8) -> Option<u64> {
        Some(u64::from(index == JIT_ABI.guest.gprs[0]) * 7)
    }

    fn pstate(&self) -> Option<u64> {
        Some(0)
    }

    fn vector(&self, _index: u8) -> Option<[u8; 16]> {
        Some([0; 16])
    }
}

struct X87FaultMachineState {
    active: u8,
}

impl MachineState for X87FaultMachineState {
    fn gpr(&self, index: u8) -> Option<u64> {
        Some(u64::from(index == self.active))
    }

    fn pstate(&self) -> Option<u64> {
        Some(0)
    }

    fn vector(&self, _index: u8) -> Option<[u8; 16]> {
        Some([0; 16])
    }
}

#[test]
fn x87_fault_recovery_publishes_summary_and_busy_status() {
    let mut output = compile_precise(&[
        0xd9, 0xd0, // fnop
        0xc3, // ret
    ]);
    let entry = 0x30_0000;
    let fault = output
        .faults
        .iter()
        .find(|fault| matches!(fault.kind(), CompiledFaultKind::X87FloatingPoint { .. }))
        .copied()
        .unwrap_or_else(|| panic!("fnop must retain a pending-exception site"));
    let CompiledFaultKind::X87FloatingPoint { active } = fault.kind() else {
        unreachable!("filtered x87 fault must retain its active register");
    };
    let fault_pc =
        entry + u64::from(output.body_word_offset + fault.word_offset()).saturating_mul(4);
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        precise_options(),
        runtime::platform::native_platform(),
    );
    Backend::on_code_published(&backend, &mut output, entry);

    let mut context = GuestContext::default();
    context.fp_status = 1;
    let site = backend
        .recover_fault(
            fault_pc,
            &X87FaultMachineState {
                active: active.index(),
            },
            &mut context,
        )
        .unwrap_or_else(|error| panic!("x87 fault state must recover: {error:?}"))
        .unwrap_or_else(|| panic!("x87 fault PC must be indexed"));

    assert_eq!(context.fp_status, 0x8081);
    assert_eq!(
        site.kind,
        crate::FaultKind::Trap(runtime::fault::SynchronousFault::x87_fp(1))
    );
}

#[test]
fn compiles_flag_backedge_with_pinned_gprs() {
    let output = compile(&[
        0x9f, // lahf
        0x0f, 0x90, 0xc1, // seto cl
        0x0f, 0x92, 0xc2, // setb dl
        0x48, 0x89, 0x06, // mov [rsi], rax
        0x88, 0x4e, 0x08, // mov [rsi+8], cl
        0x88, 0x56, 0x09, // mov [rsi+9], dl
        0x48, 0x8d, 0x76, 0x20, // lea rsi, [rsi+0x20]
        0x48, 0x31, 0xc0, // xor rax, rax
        0x41, 0xff, 0xcf, // dec r15d
        0x0f, 0x85, 0xe0, 0xff, 0xff, 0xff, // jne to lahf
    ]);

    assert!(!output.code_words().is_empty());
}

#[test]
fn relocates_a_dead_guest_home_directly_to_its_next_binding() {
    let output = compile(&[
        0x48, 0x8b, 0x3f, // mov rdi, [rdi]
        0x48, 0x89, 0xd7, // mov rdi, rdx
        0x4c, 0x01, 0xf2, // add rdx, r14
        0xc3, // ret
    ]);

    let move_rdx_to_rdi = aarch64_asm::enc::orr_shifted(1, 11, 31, 5, 0, 0);
    assert!(
        output.code_words().contains(&move_rdx_to_rdi),
        "the old RDX value should move directly from x5 to the next RDI home x11"
    );
}

#[test]
fn compiles_hot_backedge_whose_target_precedes_the_primary() {
    let output = compile_with(
        &[
            0x8b, 0x07, // mov eax,[rdi]
            0x85, 0xc9, // test ecx,ecx
            0x75, 0xfa, // jne 0x1000
            0xc3, // ret
        ],
        CompileRequest::new(0x1002).with_budget(BlockBudget {
            instruction_limit: 32,
            block_limit: 8,
        }),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );

    assert_eq!(output.guest_start(), 0x1002);
    assert!(
        output
            .covered_ranges()
            .iter()
            .any(|range| range.start == 0x1000 && range.end == 0x1007)
    );
    assert_eq!(output.guest_base, 0x1000);
    assert!(output.faults.iter().any(|fault| fault.guest_ip() == 0x1000));
    assert!(
        output
            .entrypoints()
            .iter()
            .any(|entry| entry.guest_rip == 0x1002 && entry.is_primary())
    );
    assert_eq!(
        output
            .entrypoints()
            .iter()
            .filter(|entry| entry.guest_rip == 0x1002)
            .count(),
        1
    );
}

#[test]
fn keeps_the_requested_entry_primary_with_an_earlier_call_continuation() {
    let output = compile_with(
        &[
            0xe8, 0xfb, 0x0f, 0x00, 0x00, // call 0x2000
            0x90, // nop
            0xeb, 0x00, // jmp 0x1008
            0x39, 0xc0, // cmp eax,eax
            0x75, 0xf4, // jne 0x1000
            0xc3, // ret
        ],
        CompileRequest::new(0x1008).with_budget(BlockBudget {
            instruction_limit: 32,
            block_limit: 8,
        }),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );

    assert_eq!(output.guest_start(), 0x1008);
    assert_eq!(
        output
            .entrypoints()
            .iter()
            .filter(|entry| entry.guest_rip == 0x1008)
            .count(),
        1
    );
    assert!(
        output
            .entrypoints()
            .iter()
            .any(|entry| entry.guest_rip == 0x1005 && entry.is_primary())
    );
}

#[test]
fn fault_after_unique_flag_edge_uses_cold_arithmetic_operands() {
    let output = compile_multiblock(&[
        0x41, 0x83, 0xf9, 0x05, // cmp r9d, 5
        0x7d, 0x06, // jge exit
        0x48, 0x8b, 0x07, // mov rax, [rdi]
        0xa8, 0x01, // test al, 1
        0xc3, // ret
        0xc3, // exit: ret
    ]);

    assert!(output.flag_recipes().iter().any(|recipe| matches!(
        recipe,
        CompiledFlags::ArithmeticOperands {
            operation: FlagArithmetic::Sub,
            bits: 32,
            ..
        }
    )));
}

#[test]
fn post_fault_flag_producers_claim_their_fixed_homes() {
    let output = compile(&[
        0x48, 0x8b, 0x45, 0xc8, // mov rax,[rbp-0x38]
        0x64, 0x48, 0x2b, 0x04, 0x25, 0x28, 0x00, 0x00, 0x00, // sub rax,[fs:0x28]
        0x0f, 0x85, 0x20, 0x00, 0x00, 0x00, // jne outside the supplied window
    ]);
    const MOV_REGISTER_MASK: u32 = 0xffe0_ffe0;
    const MOV_REGISTER: u32 = 0xaa00_03e0;
    let flag_registers = [JIT_ABI.flags.pf, JIT_ABI.flags.af];
    let flag_moves = output
        .code_words()
        .iter()
        .filter(|word| {
            **word & MOV_REGISTER_MASK == MOV_REGISTER
                && flag_registers.contains(&((**word & 0x1f) as u8))
        })
        .count();

    assert_eq!(
        flag_moves, 0,
        "post-fault arithmetic producers should write fixed PF/AF homes directly"
    );
}

#[test]
fn relaxed_rmw_flags_avoid_fixed_home_copies() {
    let bytes = &[
        0x83, 0x6f, 0x08, 0x01, // sub dword ptr [rdi+8],1
        0x75, 0x20, // jne outside the supplied window
    ];
    let relaxed = compile(bytes);
    let precise = compile_precise_fault_flags(bytes);
    const MOV_REGISTER_MASK: u32 = 0xffe0_ffe0;
    const MOV_W_REGISTER: u32 = 0x2a00_03e0;
    let flag_registers = [JIT_ABI.flags.pf, JIT_ABI.flags.af];
    let flag_home_copies = |output: &super::output::Aarch64CompileOutput| {
        output
            .code_words()
            .iter()
            .filter(|word| {
                **word & MOV_REGISTER_MASK == MOV_W_REGISTER
                    && flag_registers.contains(&((**word & 0x1f) as u8))
            })
            .count()
    };

    assert_eq!(flag_home_copies(&relaxed), 0);
    assert_eq!(flag_home_copies(&precise), 2);
}

fn assert_live_wide_result_avoids_flag_homes(
    bytes: &[u8],
    constraints: RegisterConstraints,
    label: &str,
    required: &[u32],
) {
    let output = compile_with_constraints(bytes, TranslationOptions::default(), constraints);
    let vary = 0x1f | (0x1f << 5) | (0x1f << 16) | (0x3 << 22) | (0x3f << 10);
    let flag_setting_ops = [
        enc::ands_shifted(1, 0, 0, 0, 0, 0),
        enc::adds_shifted(1, 0, 0, 0, 0, 0),
        enc::subs_shifted(1, 0, 0, 0, 0, 0),
    ];
    let flag_homes = [u32::from(JIT_ABI.flags.pf), u32::from(JIT_ABI.flags.af)];
    let result = output.code_words().iter().copied().find(|word| {
        required
            .iter()
            .any(|template| word & !vary == template & !vary)
    });

    assert!(
        result.is_some(),
        "{label}: expected a 64-bit ALU result write"
    );
    assert!(
        result.is_some_and(|word| !flag_homes.contains(&(word & 0x1f))),
        "{label}: a live I64 result must not use a W32 PF/AF home as canonical storage"
    );
    assert!(
        !output.code_words().iter().any(|word| {
            flag_setting_ops
                .iter()
                .any(|template| word & !vary == template & !vary)
                && flag_homes.contains(&(word & 0x1f))
        }),
        "{label}: a flag-setting I64 write must not target a W32 PF/AF home"
    );
}

#[test]
fn live_wide_results_avoid_flag_homes_across_producers() {
    const AND_STORE: &[u8] = &[
        0x48, 0x23, 0xc8, // and rcx, rax
        0x48, 0x89, 0x0b, // mov [rbx], rcx
        0xf4, // hlt
    ];
    const OR_STORE: &[u8] = &[
        0x48, 0x0b, 0xc8, // or rcx, rax
        0x48, 0x89, 0x0b, // mov [rbx], rcx
        0xf4,
    ];
    const XOR_STORE: &[u8] = &[
        0x48, 0x33, 0xc8, // xor rcx, rax
        0x48, 0x89, 0x0b, // mov [rbx], rcx
        0xf4,
    ];
    const ADD_STORE: &[u8] = &[
        0x48, 0x03, 0xc8, // add rcx, rax
        0x48, 0x89, 0x0b, // mov [rbx], rcx
        0xf4,
    ];
    const AND_ALU: &[u8] = &[
        0x48, 0x23, 0xc8, // and rcx, rax
        0x48, 0x03, 0xd1, // add rdx, rcx
        0xf4,
    ];

    let and = enc::and_shifted(1, 0, 0, 0, 0, 0);
    let ands = enc::ands_shifted(1, 0, 0, 0, 0, 0);
    let orr = enc::orr_shifted(1, 0, 0, 0, 0, 0);
    let eor = enc::eor_shifted(1, 0, 0, 0, 0, 0);
    let adds = enc::adds_shifted(1, 0, 0, 0, 0, 0);

    let allocation_stress = RegisterConstraints::ARM64EC_SCRATCH_BUDGET
        .reserve_gpr(20)
        .reserve_gpr(22)
        .reserve_gpr(24)
        .reserve_vector(16)
        .reserve_vector(17);

    for (bytes, label, required) in [
        (AND_STORE, "and+store", &[ands][..]),
        (OR_STORE, "or+store", &[orr][..]),
        (XOR_STORE, "xor+store", &[eor][..]),
        (ADD_STORE, "add+store", &[adds][..]),
        (AND_ALU, "and+add", &[and, ands][..]),
    ] {
        for constraints in [
            RegisterConstraints::NONE,
            RegisterConstraints::ARM64EC_SCRATCH_BUDGET,
            allocation_stress,
        ] {
            assert_live_wide_result_avoids_flag_homes(bytes, constraints, label, required);
        }
    }
}

#[test]
fn fault_after_unique_flag_edge_captures_overwritten_operand() {
    let output = compile_multiblock(&[
        0x41, 0x83, 0xf9, 0x05, // cmp r9d, 5
        0x7d, 0x0c, // jge exit
        0x41, 0xb9, 0x09, 0x00, 0x00, 0x00, // mov r9d, 9
        0x48, 0x8b, 0x07, // mov rax, [rdi]
        0xa8, 0x01, // test al, 1
        0xc3, // ret
        0xc3, // exit: ret
    ]);

    assert!(output.flag_recipes().iter().any(|recipe| matches!(
        recipe,
        CompiledFlags::ArithmeticOperands {
            operation: FlagArithmetic::Sub,
            lhs,
            bits: 32,
            ..
        } if lhs.as_guest_gpr().is_none()
    )));
}

#[test]
fn shift_fault_recipe_uses_raw_cl() {
    let output = compile_precise_fault_flags(&[
        0x48, 0xd3, 0xe0, // shl rax,cl
        0x48, 0x8b, 0x17, // mov rdx,[rdi]
        0xc3, // ret
    ]);
    let statepoint = output
        .statepoints()
        .iter()
        .find(|statepoint| statepoint.guest_ip() == 0x1003)
        .copied()
        .expect("faulting load must have a precise statepoint");
    let Some(CompiledFlags::Shift {
        count, bits: 64, ..
    }) = statepoint.flags(output.flag_recipes())
    else {
        panic!("shift flags must remain recoverable at the load");
    };

    let raw_rcx = count.as_guest_gpr() == Some(1)
        || count.as_register().is_some_and(|(register, lsb, bits)| {
            register.index() == JIT_ABI.guest.gprs[1] && lsb == 0 && bits == 8
        });
    assert!(raw_rcx, "recipe must reference raw CL, got {count:?}");
}

#[test]
fn both_external_branch_edges_restore_carry() {
    let bytes = [
        0x48, 0x85, 0xc8, // test rax, rcx
        0x75, 0x10, // jne outside the supplied window
    ];
    for options in [TranslationOptions::default(), precise_options()] {
        let output = compile_with(
            &bytes,
            CompileRequest::new(0x1000).with_budget(BlockBudget {
                instruction_limit: 256,
                block_limit: 1,
            }),
            HostFeatures::FLAGM,
            options,
        );
        assert_eq!(
            output
                .code_words()
                .iter()
                .filter(|word| **word == enc::cfinv())
                .count(),
            2,
            "both the inline exit and the out-of-line exit must restore CF"
        );
    }
}

#[test]
fn compiles_constant_carry_merged_with_deferred_flags() {
    let output = compile(&[
        0x48, 0x31, 0xc0, // xor rax, rax
        0x48, 0x83, 0xe8, 0x01, // sub rax, 1
        0xf9, // stc
        0x9f, // lahf
        0x0f, 0x90, 0xc1, // seto cl
        0x0f, 0x92, 0xc2, // setb dl
        0xc3, // ret
    ]);

    assert!(!output.code_words().is_empty());
}

#[test]
fn compiles_operand_prefixed_near_returns() {
    assert!(!compile(&[0x66, 0xc3]).code_words().is_empty());
    assert!(!compile(&[0x66, 0xc2, 0x10, 0x00]).code_words().is_empty());
}

#[test]
fn primary_indirect_trampoline_is_cache_only() {
    let output = compile(&[0xff, 0xe6]); // jmp rsi
    let primary = output.primary_entrypoint().unwrap();

    assert_eq!(primary.access, EntrypointAccess::PrimaryCache);
    assert!(output.primary_direct_link_entrypoint().is_none());
}

#[test]
fn primary_memory_indirect_transfer_keeps_a_linkable_load() {
    for bytes in [&[0xff, 0x26][..], &[0xff, 0x25, 0x20, 0, 0, 0][..]] {
        for options in [TranslationOptions::default(), precise_options()] {
            let output = compile_with(
                bytes,
                CompileRequest::new(0x1000),
                HostFeatures::REQUIRED,
                options,
            );
            assert!(output.primary_direct_link_entrypoint().is_some());
            assert!(output.faults.iter().any(|fault| {
                fault.guest_ip() == 0x1000
                    && matches!(
                        fault.memory(),
                        Some((aarch64_codegen::MemoryAccessKind::Load, _))
                    )
            }));
        }
    }
}

#[test]
fn primary_indirect_after_state_update_remains_direct_linkable() {
    let output = compile(&[
        0x48, 0x89, 0xde, // mov rsi, rbx
        0xff, 0xe6, // jmp rsi
    ]);

    assert!(output.primary_direct_link_entrypoint().is_some());
}

#[test]
fn compiles_selected_shift_flags_under_register_pressure() {
    let output = compile(&[
        0x4d, 0x89, 0xea, // mov r10, r13
        0x4d, 0x89, 0xf3, // mov r11, r14
        0x49, 0x89, 0xcd, // mov r13, rcx
        0x89, 0xd1, // mov ecx, edx
        0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0x48, 0xd3, 0xe0, // shl rax, cl
        0x48, 0x89, 0xc2, // mov rdx, rax
        0x4b, 0x8d, 0x44, 0x1d, 0x00, // lea rax, [r13+r11]
        0x49, 0x8d, 0x04, 0xc2, // lea rax, [r10+rax*8]
        0x48, 0x8b, 0x44, 0x02, 0x10, // mov rax, [rdx+rax+16]
        0xeb, 0x00, // jmp done
        0x48, 0x8b, 0x75, 0xc0, // mov rsi, [rbp-64]
        0x48, 0x89, 0x06, // mov [rsi], rax
        0x48, 0x83, 0xc4, 0x58, // add rsp, 88
        0x4c, 0x89, 0xd8, // mov rax, r11
        0x5b, // pop rbx
        0x41, 0x5c, // pop r12
        0x41, 0x5d, // pop r13
        0x41, 0x5e, // pop r14
        0x41, 0x5f, // pop r15
        0x5d, // pop rbp
        0xc3, // ret
    ]);

    assert!(!output.code_words().is_empty());
}

#[test]
fn performance_semantics_pair_adjacent_stack_pops() {
    let bytes = &[
        0x41, 0x5c, // pop r12
        0x41, 0x5d, // pop r13
        0xc3, // ret
    ];
    let fused = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        performance_with_memory_fusion(),
    );

    assert!(
        fused.code_words()[fused.body_word_offset() as usize..]
            .iter()
            .any(|word| word & 0xffc0_0000 == 0xa8c0_0000)
    );
}

#[test]
fn performance_semantics_pair_leave_and_return_pops() {
    let bytes = &[
        0x31, 0xc0, // xor eax,eax
        0x48, 0x8b, 0x5d, 0xf8, // mov rbx,[rbp-8]
        0xc9, // leave
        0xc3, // ret
    ];
    let fused = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        performance_with_memory_fusion(),
    );

    assert!(
        fused.code_words()[fused.body_word_offset() as usize..]
            .iter()
            .any(|word| word & 0xffc0_0000 == 0xa8c0_0000)
    );
}

#[test]
fn performance_semantics_do_not_pair_adjacent_stack_pushes() {
    let bytes = &[
        0x41, 0x54, // push r12
        0x41, 0x55, // push r13
        0xc3, // ret
    ];
    let fused = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        performance_with_memory_fusion(),
    );

    assert!(
        fused.code_words()[fused.body_word_offset() as usize..]
            .iter()
            .all(|word| word & 0xffc0_0000 != 0xa980_0000)
    );
}

#[test]
fn performance_semantics_keep_live_intermediate_stack_pointer() {
    let bytes = &[
        0x55, // push rbp
        0x48, 0x89, 0xe5, // mov rbp,rsp
        0x53, // push rbx
        0xc3, // ret
    ];
    let output = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        performance_with_memory_fusion(),
    );

    assert!(
        output.code_words()[output.body_word_offset() as usize..]
            .iter()
            .all(|word| word & 0xffc0_0000 != 0xa980_0000)
    );
}

#[test]
fn performance_semantics_do_not_pair_relocated_stack_pushes() {
    let bytes = &[
        0x41, 0x54, // push r12
        0x53, // push rbx
        0x48, 0x83, 0xec, 0x10, // sub rsp,16
        0x48, 0x85, 0xff, // test rdi,rdi
        0x78, 0x10, // js outside the supplied window
    ];
    let fused = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        performance_with_memory_fusion(),
    );

    assert!(
        fused.code_words()[fused.body_word_offset() as usize..]
            .iter()
            .all(|word| word & 0xffc0_0000 != 0xa980_0000)
    );
}

#[test]
fn performance_semantics_do_not_pair_zero_stack_pushes() {
    let bytes = &[
        0x6a, 0x00, // push 0
        0x6a, 0x00, // push 0
        0xc3, // ret
    ];
    let fused = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        performance_with_memory_fusion(),
    );

    assert!(
        fused.code_words()[fused.body_word_offset() as usize..]
            .iter()
            .all(|word| word & 0xffc0_0000 != 0xa980_0000)
    );
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn production_entry_executes_runtime_abi() {
    let output = compile_request(
        &[0x48, 0xc7, 0xc0, 42, 0, 0, 0], // mov rax, 42
        CompileRequest::new(0x1000).with_single_instruction(),
    );
    let mut context = GuestContext::default();
    execute_block(&output, &mut context);
    assert_eq!(context.gpr[0], 42);
    assert_eq!(context.runtime.exit.exit_tag(), Some(ExitTag::Fallthrough));
    assert_eq!(context.runtime.exit.rip, 0x1007);
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn int81_single_step_matches_cntvct_and_preserves_flags() {
    use runtime::context::{Gpr, RFLAGS_TF};
    use runtime::fault::{SynchronousFault, TrapVector};

    for mode in [GuestMode::X86_64, GuestMode::X86] {
        let request = CompileRequest::new(0x1000)
            .with_guest_mode(mode)
            .with_single_instruction();
        let bytes = &[0xcd, 0x81, 0x31, 0xc0];
        let output = compile_with(
            bytes,
            request,
            HostFeatures::empty(),
            windows_counter_options(),
        );
        let mut context = GuestContext::default();
        context.gpr[Gpr::Rax.index()] = u64::MAX;
        context.gpr[Gpr::Rdx.index()] = u64::MAX;
        context.gpr[Gpr::Rcx.index()] = 0x1234;
        let flags = RFLAGS_TF | 0x8d7;
        context.set_rflags(flags);
        let before = super::read_host_counter();
        execute_block(&output, &mut context);
        let after = super::read_host_counter();
        assert_eq!(context.runtime.exit.exit_tag(), Some(ExitTag::Fallthrough));
        assert_eq!(context.runtime.exit.rip, 0x1002);
        assert_eq!(context.reconstruct_rflags(), flags);
        assert_eq!(context.gpr[Gpr::Rcx.index()], 0x1234);
        let rax = context.gpr[Gpr::Rax.index()];
        let rdx = context.gpr[Gpr::Rdx.index()];
        let counter = match mode {
            GuestMode::X86_64 => {
                assert_eq!(rdx, u64::MAX);
                rax
            }
            GuestMode::X86 => {
                assert_eq!(rax >> 32, 0);
                assert_eq!(rdx >> 32, 0);
                rax | (rdx << 32)
            }
        };
        assert!(
            (before..=after).contains(&counter),
            "{mode:?} {before} {counter} {after}"
        );

        let output = compile_request(bytes, request);
        let mut context = GuestContext::default();
        execute_block(&output, &mut context);
        assert_eq!(context.runtime.exit.exit_tag(), Some(ExitTag::Trap));
        assert_eq!(context.runtime.exit.rip, 0x1000);
        assert_eq!(
            context.runtime.fault,
            SynchronousFault::exception_with_code(TrapVector::Gp, 0x40a)
        );
    }
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn rdseed_software_fallback_returns_the_helper_result_with_carry_set() {
    let output = compile_with(
        &[0x48, 0x0f, 0xc7, 0xf8],
        CompileRequest::new(0x1000).with_single_instruction(),
        HostFeatures::NATIVE_RNG | HostFeatures::AVOID_RNDRRS,
        TranslationOptions::default(),
    );
    let helpers = runtime::helpers::HelperTable::default();
    let mut context = GuestContext::default();
    context.runtime.helper_table_ptr = core::ptr::from_ref(&helpers) as u64;
    context.runtime.rng_state = 42;
    context.set_rflags(0x8d6);
    execute_block(&output, &mut context);
    assert_eq!(context.runtime.exit.exit_tag(), Some(ExitTag::Fallthrough));
    assert_ne!(context.runtime.rng_state, 42);
    assert_eq!(context.gpr[0], context.runtime.rng_state);
    assert_eq!(context.arithmetic_flags, 1);
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
fn execute_block(output: &super::output::Aarch64CompileOutput, context: &mut GuestContext) {
    execute_block_with_features(output, context, HostFeatures::empty());
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
fn execute_block_with_features(
    output: &super::output::Aarch64CompileOutput,
    context: &mut GuestContext,
    features: HostFeatures,
) {
    let platform = runtime::platform::native_platform();
    let backend = Aarch64Backend::new(features, TranslationOptions::default(), platform);
    let code = output.code_words();
    let stubs = backend.shared_code();
    let stub_offset = core::mem::size_of_val(code).next_multiple_of(16);
    let size = stub_offset + core::mem::size_of_val(stubs);
    let memory = (platform.map_exec_region)(size).unwrap_or_else(|| panic!("cannot map JIT code"));
    let stub_base = memory + stub_offset;
    (platform.begin_write_window)();
    unsafe {
        core::ptr::copy_nonoverlapping(code.as_ptr(), memory as *mut u32, code.len());
        core::ptr::copy_nonoverlapping(stubs.as_ptr(), stub_base as *mut u32, stubs.len());
    }
    (platform.sync_instruction_visibility)(memory, size);
    (platform.end_write_window)();
    backend.prepare_guest_context(context, stub_base as u64);

    #[cfg(target_os = "linux")]
    let result = unsafe {
        unsafe extern "C" {
            fn cross86_run_host_block(entry: usize, context: *mut GuestContext) -> u64;
        }
        cross86_run_host_block(memory, context)
    };
    #[cfg(not(target_os = "linux"))]
    let result = unsafe {
        let entry =
            core::mem::transmute::<usize, unsafe extern "C" fn(*mut GuestContext) -> u64>(memory);
        entry(context)
    };
    assert!((platform.unmap_exec_region)(memory, size));
    assert_eq!(
        result,
        runtime::execution::encode_host_exit(),
        "generated code {code:08x?}"
    );
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn rdsspd_and_rdsspq_preserve_destination_and_flags_when_executed() {
    use runtime::context::Gpr;

    let run_block = |bytes: &[u8], init: &dyn Fn(&mut GuestContext)| -> GuestContext {
        let output = compile_request(
            bytes,
            CompileRequest::new(0x1000).with_budget(BlockBudget {
                instruction_limit: 16,
                block_limit: 1,
            }),
        );
        let code_bytes = core::mem::size_of_val(output.code_words());
        let stubs = super::RuntimeStubs::new(HostFeatures::empty());
        let stub_bytes = core::mem::size_of_val(stubs.words());
        let memory = unsafe {
            // SAFETY: the mapping is released before `run_block` returns.
            libc::mmap(
                core::ptr::null_mut(),
                code_bytes,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                0,
            )
        };
        assert_ne!(memory, libc::MAP_FAILED);
        let stub_memory = unsafe {
            // SAFETY: the mapping is released before `run_block` returns.
            libc::mmap(
                core::ptr::null_mut(),
                stub_bytes,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                0,
            )
        };
        assert_ne!(stub_memory, libc::MAP_FAILED);
        unsafe {
            // SAFETY: MAP_JIT permits writes while the per-thread write gate is disabled.
            pthread_jit_write_protect_np(0);
            core::ptr::copy_nonoverlapping(
                output.code_words().as_ptr(),
                memory.cast(),
                output.code_words().len(),
            );
            core::ptr::copy_nonoverlapping(
                stubs.words().as_ptr(),
                stub_memory.cast(),
                stubs.words().len(),
            );
            sys_icache_invalidate(memory.cast_const(), code_bytes);
            sys_icache_invalidate(stub_memory.cast_const(), stub_bytes);
            pthread_jit_write_protect_np(1);
        }

        let entry = unsafe {
            // SAFETY: `memory` contains one complete AArch64 block using the runtime entry ABI.
            core::mem::transmute::<*mut libc::c_void, unsafe extern "C" fn(*mut GuestContext) -> u64>(
                memory,
            )
        };
        let mut guest_stack = [0_u64; 32];
        guest_stack[24] = 0x9000;
        let stack_top = core::ptr::addr_of_mut!(guest_stack[24]) as u64;
        let ret_cache = [0_u64; 16];
        let mut callret = [0_u64; 64];
        let callret_base = callret.as_mut_ptr() as u64;
        let callret_end = callret_base + core::mem::size_of_val(&callret) as u64;
        let mut context = GuestContext::default();
        let stub_base = stub_memory as u64;
        context.rip = 0x1000;
        context.gpr[Gpr::Rsp.index()] = stack_top;
        context.runtime.ret_cache_ptr = ret_cache.as_ptr() as u64;
        context.runtime.ret_cache_mask = 0;
        context.runtime.callret_stack_ptr = callret_end;
        context.runtime.callret_stack_base = callret_base;
        context.runtime.callret_stack_guard_start = callret_base;
        context.runtime.callret_stack_end = callret_end;
        context.runtime.jit_dispatch_entry = stubs.dispatch_entry(stub_base);
        context.runtime.jit_native_exit_entry = stubs.native_exit_entry(stub_base);
        context.runtime.jit_return_miss_entry = stubs.return_miss_entry(stub_base);
        context.runtime.jit_return_entry = stubs.return_entry(stub_base);
        context.backend.native_leaf_return_entry = stubs.native_leaf_return_entry(stub_base);
        context.backend.native_jump_entry = stubs.native_jump_entry(stub_base);
        context.backend.jit_return_cache_entry = stubs.return_cache_entry(stub_base);
        context.backend.jit_return_lookup_entry = stubs.return_lookup_entry(stub_base);
        context.backend.jit_link_miss_entry = stubs.link_miss_entry(stub_base);
        init(&mut context);

        let result = unsafe {
            // SAFETY: the generated block receives a valid mutable guest context.
            entry(&mut context)
        };
        assert_eq!(result, encode_host_exit());
        assert_eq!(context.runtime.exit.exit_tag(), Some(ExitTag::Ret));

        unsafe {
            // SAFETY: both mappings were created above with these exact sizes.
            assert_eq!(libc::munmap(memory, code_bytes), 0);
            assert_eq!(libc::munmap(stub_memory, stub_bytes), 0);
        }
        context
    };

    // mov rax, -1 ; rdsspq rax ; ret -> rax remains 0xFFFFFFFFFFFFFFFF
    let ctx = run_block(
        &[
            0x48, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff, // mov rax, -1
            0xf3, 0x48, 0x0f, 0x1e, 0xc8, // rdsspq rax
            0xc3, // ret
        ],
        &|_| {},
    );
    assert_eq!(ctx.gpr[0], 0xffff_ffff_ffff_ffff);

    // mov eax, -1 ; rdsspd eax ; ret -> rax remains 0x00000000FFFFFFFF
    let ctx = run_block(
        &[
            0xb8, 0xff, 0xff, 0xff, 0xff, // mov eax, -1
            0xf3, 0x0f, 0x1e, 0xc8, // rdsspd eax
            0xc3, // ret
        ],
        &|_| {},
    );
    assert_eq!(ctx.gpr[0], 0x0000_0000_ffff_ffff);

    // preset rax = 0x1122334455667788 ; rdsspd eax ; ret -> upper and lower 32 bits remain untouched
    let ctx = run_block(
        &[
            0xf3, 0x0f, 0x1e, 0xc8, // rdsspd eax
            0xc3, // ret
        ],
        &|c| c.gpr[0] = 0x1122_3344_5566_7788,
    );
    assert_eq!(ctx.gpr[0], 0x1122_3344_5566_7788);

    // xor eax, eax ; rdsspq rax ; test rax, rax ; ret -> rax == 0 and ZF == 1
    let ctx = run_block(
        &[
            0x31, 0xc0, // xor eax, eax
            0xf3, 0x48, 0x0f, 0x1e, 0xc8, // rdsspq rax
            0x48, 0x85, 0xc0, // test rax, rax
            0xc3, // ret
        ],
        &|c| c.gpr[0] = 0xdead_beef,
    );
    assert_eq!(ctx.gpr[0], 0);
    assert_ne!(ctx.reconstruct_rflags() & (1 << 6), 0);

    // rdsspd / rdsspq also preserve pre-existing flags.
    let ctx = run_block(
        &[
            0xf3, 0x48, 0x0f, 0x1e, 0xc8, // rdsspq rax
            0xf3, 0x0f, 0x1e, 0xc8, // rdsspd eax
            0xc3, // ret
        ],
        &|c| {
            c.gpr[0] = 0xdead_beef_cafe_babe;
            c.set_rflags(0xa97);
        },
    );
    assert_eq!(ctx.gpr[0], 0xdead_beef_cafe_babe);
    assert_eq!(ctx.reconstruct_rflags() & 0x8d5, 0xa97 & 0x8d5);
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
unsafe extern "C" {
    fn pthread_jit_write_protect_np(enabled: libc::c_int);
    fn sys_icache_invalidate(start: *const libc::c_void, len: usize);
}

#[test]
fn quiet_vector_mask_compares_fit_the_arm64ec_vector_scratch_budget() {
    // Hogwarts Legacy compiles a quiet packed compare while every allocatable
    // vector is live, leaving only the two ARM64EC vector scratch registers.
    let constraints = (5..14).fold(RegisterConstraints::ARM64EC_SCRATCH_BUDGET, |c, v| {
        c.reserve_vector(v)
    });
    for bytes in [
        &[0x0f, 0xc2, 0xc1, 0x00][..],       // cmpeqps xmm0,xmm1
        &[0x66, 0x0f, 0xc2, 0xc1, 0x04][..], // cmpneqpd xmm0,xmm1
        &[0xc5, 0xfc, 0xc2, 0xc1, 0x00][..], // vcmpeqps ymm0,ymm0,ymm1
    ] {
        let output = compile_with_constraints(bytes, TranslationOptions::default(), constraints);
        assert!(!output.code_words().is_empty());
    }
}

#[test]
fn inlined_leaf_call_records_callee_fault_and_covered_range() {
    let bytes = &[
        0xe8, 0x0b, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xc3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x90, 0x8b, 0x07, 0xc3,
    ];
    let output = compile_with(
        bytes,
        CompileRequest::new(0x1000).with_budget(BlockBudget {
            instruction_limit: 32,
            block_limit: 8,
        }),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );

    assert!(
        output
            .covered_ranges()
            .iter()
            .any(|range| range.start == 0x1010 && range.end == 0x1013)
    );
    assert!(output.faults.iter().any(|fault| fault.guest_ip() == 0x1000));
    assert!(output.faults.iter().any(|fault| fault.guest_ip() == 0x1010));
    assert!(!output.faults.iter().any(|fault| fault.guest_ip() == 0x1012));
    assert!(output.pending_links.is_empty());

    let mut precise = TranslationOptions::default();
    precise.semantics = crate::SemanticPolicy::precise();
    let precise_out = compile_with(
        bytes,
        CompileRequest::new(0x1000).with_budget(BlockBudget {
            instruction_limit: 32,
            block_limit: 8,
        }),
        HostFeatures::empty(),
        precise,
    );
    assert!(precise_out.faults.iter().any(|fault| fault.guest_ip() == 0x1012));

    let write_bytes = &[
        0xe8, 0x0b, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xc3, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x90, 0x89, 0x07, 0xc3,
    ];
    let write_out = compile_with(
        write_bytes,
        CompileRequest::new(0x1000).with_budget(BlockBudget {
            instruction_limit: 32,
            block_limit: 8,
        }),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    assert!(write_out.faults.iter().any(|fault| fault.guest_ip() == 0x1012));
    assert!(
        !output
            .entrypoints()
            .iter()
            .any(|entry| entry.guest_rip == 0x1005)
    );

    let aliased_rsp_bytes = &[
        0x48, 0x89, 0xec, 0xe8, 0x08, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xc3, 0x90, 0x90, 0x90,
        0x90, 0x8d, 0x47, 0x0a, 0xc3,
    ];
    let aliased = compile_with(
        aliased_rsp_bytes,
        CompileRequest::new(0x1000).with_budget(BlockBudget {
            instruction_limit: 32,
            block_limit: 8,
        }),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    let call_sp = aliased
        .statepoints
        .iter()
        .find(|point| point.guest_ip() == 0x1003)
        .unwrap_or_else(|| panic!("inlined call must keep its statepoint"));
    assert!(
        !aliased
            .recovery_values
            .iter()
            .any(|value| value.word_offset() == call_sp.word_offset())
    );
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn inlined_leaf_call_executes_normal_and_hijacked_return_precisely() {
    let run_case = |code: &[u8], initial_rdi: u64| -> (GuestContext, u64) {
        let output = compile_with(
            code,
            CompileRequest::new(0x1000).with_budget(BlockBudget {
                instruction_limit: 32,
                block_limit: 8,
            }),
            HostFeatures::empty(),
            TranslationOptions::default(),
        );
        let bytes = core::mem::size_of_val(output.code_words());
        let stubs = super::RuntimeStubs::new(HostFeatures::empty());
        let stub_bytes = core::mem::size_of_val(stubs.words());
        let memory = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                0,
            )
        };
        assert_ne!(memory, libc::MAP_FAILED);
        let stub_memory = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                stub_bytes,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                0,
            )
        };
        assert_ne!(stub_memory, libc::MAP_FAILED);
        unsafe {
            pthread_jit_write_protect_np(0);
            core::ptr::copy_nonoverlapping(
                output.code_words().as_ptr(),
                memory.cast(),
                output.code_words().len(),
            );
            core::ptr::copy_nonoverlapping(
                stubs.words().as_ptr(),
                stub_memory.cast(),
                stubs.words().len(),
            );
            sys_icache_invalidate(memory.cast_const(), bytes);
            sys_icache_invalidate(stub_memory.cast_const(), stub_bytes);
            pthread_jit_write_protect_np(1);
        }

        let entry = unsafe {
            core::mem::transmute::<*mut libc::c_void, unsafe extern "C" fn(*mut GuestContext) -> u64>(
                memory,
            )
        };
        let mut stack = [0_u64; 16];
        stack[12] = 0x9000;
        let stack_top = core::ptr::addr_of_mut!(stack[12]) as u64;
        let ret_cache = [0_u64; 16];
        let mut callret_entries = [0_u64; 64];
        let callret_base = callret_entries.as_mut_ptr() as u64;
        let callret_end = callret_base + core::mem::size_of_val(&callret_entries) as u64;
        let mut context = GuestContext::default();
        context.gpr[4] = stack_top;
        context.gpr[7] = initial_rdi;
        let stub_base = stub_memory as u64;
        context.runtime.ret_cache_ptr = ret_cache.as_ptr() as u64;
        context.runtime.ret_cache_mask = 0;
        context.runtime.callret_stack_ptr = callret_end;
        context.runtime.callret_stack_base = callret_base;
        context.runtime.callret_stack_guard_start = callret_base;
        context.runtime.callret_stack_end = callret_end;
        context.runtime.jit_dispatch_entry = stubs.dispatch_entry(stub_base);
        context.runtime.jit_native_exit_entry = stubs.native_exit_entry(stub_base);
        context.runtime.jit_indirect_miss_entry = stubs.indirect_miss_entry(stub_base);
        context.runtime.jit_call_miss_entry = stubs.call_miss_entry(stub_base);
        context.runtime.jit_return_miss_entry = stubs.return_miss_entry(stub_base);
        context.runtime.jit_return_entry = stubs.return_entry(stub_base);
        context.runtime.jit_recovery_entry = stubs.recovery_entry(stub_base);
        context.backend.helper_call_entry = stubs.helper_call_entry(stub_base);
        context.backend.gpr_helper_call_entry = stubs.gpr_helper_call_entry(stub_base);
        context.backend.x87_jit_fast_entry =
            runtime::helpers::cross86_x87_jit_fast_op as *const () as usize as u64;
        context.backend.x87_ext80_entry =
            runtime::helpers::cross86_x87_ext80_reg_op_addr();
        context.backend.native_leaf_return_entry = stubs.native_leaf_return_entry(stub_base);
        context.backend.native_jump_entry = stubs.native_jump_entry(stub_base);
        context.backend.jit_return_cache_entry = stubs.return_cache_entry(stub_base);
        context.backend.jit_return_lookup_entry = stubs.return_lookup_entry(stub_base);
        context.backend.jit_link_miss_entry = stubs.link_miss_entry(stub_base);
        let result = unsafe { entry(&mut context) };
        assert_eq!(result, encode_host_exit());
        let unmap = unsafe { libc::munmap(memory, bytes) };
        assert_eq!(unmap, 0);
        let unmap = unsafe { libc::munmap(stub_memory, stub_bytes) };
        assert_eq!(unmap, 0);
        (context, stack_top)
    };

    let normal_code = &[
        0xe8, 0x0b, 0x00, 0x00, 0x00, 0x75, 0x02, 0xb2, 0x77, 0x48, 0x01, 0xf8, 0xc3, 0x90, 0x90,
        0x90, 0x48, 0x8b, 0x04, 0x24, 0x85, 0xff, 0xc3,
    ];
    let (ctx, stack_top) = run_case(normal_code, 0);
    assert_eq!(ctx.gpr[0], 0x1005);
    assert_eq!(ctx.gpr[2], 0x77);
    assert_eq!(ctx.gpr[4], stack_top + 8);
    assert_eq!(ctx.runtime.exit.exit_tag(), Some(ExitTag::Ret));
    assert_eq!(ctx.runtime.exit.rip, 0x100c);
    assert_eq!(ctx.runtime.exit.arg0, 0x9000);

    let hijacked_code = &[
        0xe8, 0x0b, 0x00, 0x00, 0x00, 0xb8, 0x99, 0x00, 0x00, 0x00, 0xc3, 0x90, 0x90, 0x90, 0x90,
        0x90, 0x48, 0xc7, 0x04, 0x24, 0x00, 0x20, 0x00, 0x00, 0xb8, 0x2a, 0x00, 0x00, 0x00, 0xc3,
    ];
    let (ctx, stack_top) = run_case(hijacked_code, 0);
    assert_eq!(ctx.gpr[0], 42);
    assert_eq!(ctx.gpr[4], stack_top);
    assert_eq!(ctx.runtime.exit.exit_tag(), Some(ExitTag::Ret));
    assert_eq!(ctx.runtime.exit.rip, 0x101d);
    assert_eq!(ctx.runtime.exit.arg0, 0x2000);
}

#[test]
fn acqrel_rep_movsb_and_movsq_use_vector_pair_copy_and_dmb() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    let dmb_ish = 0xd503_3bbf;

    for bytes in [&[0xf3, 0xa4][..], &[0xf3, 0x48, 0xa5][..]] {
        let out = compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::empty(),
            options,
        );
        let words = out.code_words();
        assert!(
            words
                .iter()
                .any(|word| matches!(word & 0xffc0_0000, 0xad00_0000 | 0xac80_0000))
        );
        assert!(words.iter().filter(|&&word| word == dmb_ish).count() >= 2);
        assert!(
            words
                .iter()
                .all(|word| word & 0x7f20_001f != 0x6b00_001f)
        );
    }
}

#[test]
fn unity_shuffles_and_broadcast_mul_fuse_optimally() {
    assert_eq!(enc::fmul_elem(1, 0, 31, 30, 29, 3), 0x4fbd_9bdf);
    assert_eq!(enc::fmul_elem(1, 1, 31, 30, 29, 1), 0x4fdd_9bdf);
    assert_eq!(enc::fmla_elem(1, 0, 31, 30, 29, 2), 0x4f9d_1bdf);
    assert_eq!(enc::fmls_elem(1, 0, 0, 1, 2, 3), 0x4fa2_5820);

    let mul_out = compile(&[
        0x66, 0x0f, 0x70, 0xc1, 0x55,
        0x0f, 0x59, 0xc2,
        0xc3,
    ]);
    let mul_words = mul_out.code_words();
    assert!(
        mul_words
            .iter()
            .any(|word| word & 0xff80_f400 == 0x4f80_9000)
    );
    assert!(
        mul_words
            .iter()
            .all(|word| word & 0xffe0_fc00 != 0x4e00_0400)
    );

    let shuf88 = compile(&[0x0f, 0xc6, 0xc1, 0x88, 0xc3]);
    assert!(
        shuf88
            .code_words()
            .iter()
            .any(|word| word & 0xffe0_fc00 == 0x4e80_1800)
    );

    let shuf_self = compile(&[0x0f, 0xc6, 0xc0, 0xb1, 0xc3]);
    assert!(
        shuf_self
            .code_words()
            .iter()
            .any(|word| word & 0xffff_fc00 == 0x4ea0_0800)
    );

    let shuf8e = compile(&[0x66, 0x0f, 0x70, 0xc0, 0x8e, 0xc3]);
    let shuf8e_words = shuf8e.code_words();
    let ins_count = shuf8e_words
        .iter()
        .filter(|word| *word & 0xffe0_8400 == 0x6e00_0400)
        .count();
    assert_eq!(ins_count, 1);
}

#[test]
fn scalar_fp_chain_from_load_elides_insert_scalar() {
    let out = compile(&[
        0xf3, 0x0f, 0x10, 0x01,
        0xf3, 0x0f, 0x58, 0xc1,
        0xf3, 0x0f, 0x59, 0xc2,
        0xf3, 0x0f, 0x51, 0xc0,
        0xf3, 0x0f, 0x5a, 0xc0,
        0xc3,
    ]);
    let ins_count = out
        .code_words()
        .iter()
        .filter(|word| *word & 0xffe0_8400 == 0x6e00_0400)
        .count();
    assert_eq!(ins_count, 0);
}

#[test]
fn consecutive_acqrel_vec128_stores_use_dmb_ishst() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    options.vector_tso_mode = crate::VectorTsoMode::MatchTso;
    let out = compile_with(
        &[
            0x0f, 0x11, 0x01,
            0x0f, 0x11, 0x49, 0x10,
            0x0f, 0x11, 0x51, 0x20,
            0xc3,
        ],
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        options,
    );
    let words = out.code_words();
    assert_eq!(words.iter().filter(|&&w| w == 0xd503_3bbf).count(), 1);
    assert_eq!(words.iter().filter(|&&w| w == 0xd503_3abf).count(), 2);
}

#[test]
fn stack_derived_frame_pointers_relax_stack_memory() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    options.vector_tso_mode = crate::VectorTsoMode::MatchTso;
    let code = &[
        0x48, 0x89, 0xe0,
        0x48, 0x89, 0x48, 0x08,
        0x48, 0x8d, 0x68, 0xb1,
        0x0f, 0x29, 0x75, 0x10,
        0x0f, 0x28, 0x7d, 0x10,
        0xc3,
    ];
    let out = compile_with(
        code,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        options,
    );
    let words = out.code_words();
    assert_eq!(
        words
            .iter()
            .filter(|&&w| w == 0xd503_3bbf || w == 0xd503_3abf || w == 0xd503_39bf)
            .count(),
        0
    );
    assert!(
        words
            .iter()
            .all(|&w| (w & 0xffe0_0c00) != 0xd900_0000 && (w & 0xffe0_0c00) != 0xd940_0000)
    );

    let overwritten = &[
        0x48, 0x8d, 0x6c, 0x24, 0x30,
        0x48, 0x89, 0xcd,
        0x0f, 0x29, 0x75, 0x10,
        0xc3,
    ];
    let out_heap = compile_with(
        overwritten,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        options,
    );
    assert!(out_heap.code_words().contains(&0xd503_3bbf));

    let mut precise = options;
    precise.semantics.precise_faults = true;
    let out_precise = compile_with(
        code,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        precise,
    );
    assert!(
        out_precise
            .code_words()
            .iter()
            .any(|&w| w == 0xd503_3bbf || w == 0xd503_3abf)
    );
}

#[test]
fn acqrel_rep_stosd_and_stosq_vectorize_with_dmb() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    let dmb_ish = 0xd503_3bbf_u32;
    for bytes in [&[0xf3, 0xab, 0xc3][..], &[0xf3, 0x48, 0xab, 0xc3][..]] {
        let out = compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
            options,
        );
        let words = out.code_words();
        assert!(words.iter().any(|&w| w & 0xffc0_0000 == 0xad00_0000));
        assert!(words.iter().filter(|&&w| w == dmb_ish).count() >= 2);
    }
}

#[test]
fn relaxed_stack_load_store_forwarding_eliminates_reloads() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    let code = &[
        0x48, 0x89, 0x04, 0x24,
        0x48, 0x89, 0x54, 0x24, 0x08,
        0x4c, 0x8b, 0x04, 0x24,
        0x4c, 0x8b, 0x4c, 0x24, 0x08,
        0x4c, 0x01, 0xc0,
        0x4c, 0x01, 0xc8,
        0xc3,
    ];
    let out = compile_with(
        code,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        options,
    );
    let words = out.code_words();
    let ldr_x8 = words
        .iter()
        .filter(|&&w| (w & 0xffc0_03e0) == 0xf940_0100)
        .count();
    assert_eq!(ldr_x8, 0);
}

#[test]
fn read_only_data_relaxes_rip_relative_loads_only() {
    struct RoCode<'a> {
        rip: u64,
        bytes: &'a [u8],
        ro_start: u64,
        ro_end: u64,
    }
    impl CodeSource for RoCode<'_> {
        fn query_executable_range(
            &self,
            guest_rip: u64,
        ) -> Result<ExecutableRange, FrontendMemoryError> {
            let end = self.rip + self.bytes.len() as u64;
            if (self.rip..end).contains(&guest_rip) {
                Ok(ExecutableRange {
                    start: self.rip,
                    end,
                })
            } else {
                Err(FrontendMemoryError::Unmapped)
            }
        }
        fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
            let offset = (guest_rip - self.rip) as usize;
            dst.copy_from_slice(&self.bytes[offset..offset + dst.len()]);
            Ok(())
        }
        fn has_read_only_data(&self) -> bool {
            true
        }
        fn is_read_only_data(&self, guest_address: u64) -> bool {
            (self.ro_start..self.ro_end).contains(&guest_address)
        }
    }
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    let backend = Aarch64Backend::new(
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        options,
        runtime::platform::native_platform(),
    );
    let ro_load = &[0x48, 0x8b, 0x05, 0x00, 0x10, 0x00, 0x00, 0xc3];
    let src = RoCode {
        rip: 0x1000,
        bytes: ro_load,
        ro_start: 0x2000,
        ro_end: 0x3000,
    };
    let out_ro = backend
        .compiler()
        .compile(CompileRequest::new(0x1000), &src)
        .unwrap();
    assert!(
        out_ro
            .code_words()
            .iter()
            .all(|&w| (w & 0xffe0_0c00) != 0xd940_0000 && (w & 0xbfe0_fc00) != 0x88bf_c000)
    );
    let src_rw = RoCode {
        rip: 0x1000,
        bytes: ro_load,
        ro_start: 0x5000,
        ro_end: 0x6000,
    };
    let out_rw = backend
        .compiler()
        .compile(CompileRequest::new(0x1000), &src_rw)
        .unwrap();
    assert!(
        out_rw
            .code_words()
            .iter()
            .any(|&w| (w & 0xffe0_0c00) == 0xd940_0000 || (w & 0xbfe0_fc00) == 0x88bf_c000)
    );
}

#[test]
fn dynamic_x87_context_switches_on_fcw_precision_bits() {
    use runtime::compile::Compiler;
    let backend = Aarch64Backend::new(
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let mut ctx = runtime::context::GuestContext::default();
    ctx.guest.fp_control = 0x037f;
    assert_eq!(backend.context(&ctx), TranslationContext::BASELINE);
    ctx.guest.fp_control = 0x027f;
    let reduced = backend.context(&ctx);
    assert_ne!(reduced, TranslationContext::BASELINE);
    ctx.guest.fp_control = 0x007f;
    assert_eq!(backend.context(&ctx), TranslationContext::BASELINE);
    ctx.guest.fp_control = 0x067f;
    assert_eq!(backend.context(&ctx), TranslationContext::BASELINE);
    ctx.guest.fp_control = 0x0a7f;
    assert_eq!(backend.context(&ctx), TranslationContext::BASELINE);
    ctx.guest.fp_control = 0x0e7f;
    assert_eq!(backend.context(&ctx), TranslationContext::BASELINE);

    let x87_add = &[0xd8, 0xc1, 0xc3];
    let ext_out = backend
        .compiler()
        .compile_in(
            CompileRequest::new(0x1000),
            &Code {
                rip: 0x1000,
                bytes: x87_add,
            },
            TranslationContext::BASELINE,
        )
        .unwrap();
    let dbl_out = backend
        .compiler()
        .compile_in(
            CompileRequest::new(0x1000),
            &Code {
                rip: 0x1000,
                bytes: x87_add,
            },
            reduced,
        )
        .unwrap();
    assert!(dbl_out.code_words().iter().any(|&w| (w & 0xffe0_fc00) == 0x1e60_2800));
    assert!(!ext_out.code_words().iter().any(|&w| (w & 0xffe0_fc00) == 0x1e60_2800));

    let ftol2_32 = &[
        0xd9, 0x3c, 0x24,
        0x66, 0x8b, 0x04, 0x24,
        0x66, 0x0d, 0x00, 0x0c,
        0x66, 0x89, 0x44, 0x24, 0x02,
        0xd9, 0x6c, 0x24, 0x02,
        0xdb, 0x5c, 0x24, 0x04,
        0xd9, 0x2c, 0x24,
        0x8b, 0x44, 0x24, 0x04,
        0xc3,
    ];
    for context in [TranslationContext::BASELINE, reduced] {
        let out = backend
            .compiler()
            .compile_in(
                CompileRequest::new(0x2000).with_guest_mode(runtime::frontend::GuestMode::X86),
                &Code {
                    rip: 0x2000,
                    bytes: ftol2_32,
                },
                context,
            )
            .unwrap();
        let expected_branch = if context == TranslationContext::BASELINE {
            0x3400_0000
        } else {
            0x3500_0000
        };
        assert!(out.exit_count >= 3);
        assert!(out.code_words().iter().any(|&w| (w & 0xff00_0000) == expected_branch));
    }
}

#[test]
fn vector_load_followed_by_vector_store_absorbs_dmb_ishld() {
    let bytes = &[
        0x0f, 0x10, 0x06,
        0x0f, 0x59, 0xc1,
        0x0f, 0x11, 0x07,
        0xc3,
    ];
    let out = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        TranslationOptions::default(),
    );
    let dmb_ishld = out.code_words().iter().filter(|&&w| w == 0xd503_39bf).count();
    let dmb_ish = out.code_words().iter().filter(|&&w| w == 0xd503_3bbf).count();
    assert_eq!(dmb_ishld, 0);
    assert_eq!(dmb_ish, 1);

    let scalar_then_vec = &[
        0x48, 0x89, 0x07,
        0x0f, 0x11, 0x47, 0x10,
        0xc3,
    ];
    let out2 = compile_with(
        scalar_then_vec,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        TranslationOptions::default(),
    );
    let dmb_ishst = out2.code_words().iter().filter(|&&w| w == 0xd503_3abf).count();
    let dmb_ish2 = out2.code_words().iter().filter(|&&w| w == 0xd503_3bbf).count();
    assert_eq!(dmb_ishst, 1);
    assert_eq!(dmb_ish2, 0);
}

#[test]
fn lea_rip_read_only_base_relaxes_constant_offset_loads() {
    struct RoCode<'a> {
        rip: u64,
        bytes: &'a [u8],
        ro_start: u64,
        ro_end: u64,
    }
    impl runtime::compile::CodeSource for RoCode<'_> {
        fn query_executable_range(
            &self,
            guest_rip: u64,
        ) -> Result<runtime::memory::ExecutableRange, runtime::memory::FrontendMemoryError> {
            let end = self.rip + self.bytes.len() as u64;
            if (self.rip..end).contains(&guest_rip) {
                Ok(runtime::memory::ExecutableRange { start: self.rip, end })
            } else {
                Err(runtime::memory::FrontendMemoryError::Unmapped)
            }
        }
        fn read_code(
            &self,
            guest_rip: u64,
            dst: &mut [u8],
        ) -> Result<(), runtime::memory::FrontendMemoryError> {
            let off = (guest_rip - self.rip) as usize;
            dst.copy_from_slice(&self.bytes[off..off + dst.len()]);
            Ok(())
        }
        fn has_read_only_data(&self) -> bool {
            true
        }
        fn is_read_only_data(&self, guest_address: u64) -> bool {
            (self.ro_start..self.ro_end).contains(&guest_address)
        }
    }
    let bytes = &[
        0x48, 0x8d, 0x05, 0xf9, 0x0f, 0x00, 0x00,
        0x48, 0x8b, 0x48, 0x18,
        0x48, 0x83, 0xc0, 0x20,
        0x0f, 0x10, 0x00,
        0xc3,
    ];
    let backend = Aarch64Backend::new(
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let out = backend
        .compiler()
        .compile(
            CompileRequest::new(0x1000),
            &RoCode {
                rip: 0x1000,
                bytes,
                ro_start: 0x2000,
                ro_end: 0x3000,
            },
        )
        .unwrap();
    let dmb_ishld = out.code_words().iter().filter(|&&w| w == 0xd503_39bf).count();
    let has_acquire = out
        .code_words()
        .iter()
        .any(|&w| (w & 0xffe0_0c00) == 0xd940_0000 || (w & 0xbfe0_fc00) == 0x88bf_c000);
    assert_eq!(dmb_ishld, 0);
    assert!(!has_acquire);
}

#[test]
fn windows_private_teb_slots_relax_tso_only_on_windows_abi() {
    let bytes = &[
        0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00,
        0x65, 0x48, 0x8b, 0x0c, 0x25, 0x58, 0x00, 0x00, 0x00,
        0xc3,
    ];
    let mut win_opts = TranslationOptions::default();
    win_opts.guest_abi.software_interrupt = crate::SoftwareInterruptAbi::Windows;
    let win_out = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        win_opts,
    );
    let mut lin_opts = TranslationOptions::default();
    lin_opts.guest_abi.software_interrupt = crate::SoftwareInterruptAbi::Linux;
    let lin_out = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        lin_opts,
    );
    let has_acquire = |words: &[u32]| {
        words
            .iter()
            .any(|&w| (w & 0xffe0_0c00) == 0xd940_0000 || (w & 0xbfe0_fc00) == 0x88bf_c000)
    };
    assert!(!has_acquire(win_out.code_words()));
    assert!(has_acquire(lin_out.code_words()));
}

#[test]
fn repne_scasb_and_repe_cmpsb_vectorize_with_neon() {
    for bytes in [&[0xf2, 0xae, 0xc3][..], &[0xf3, 0xa6, 0xc3][..]] {
        let out = compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
            TranslationOptions::default(),
        );
        let has_cmeq = out
            .code_words()
            .iter()
            .any(|&w| (w & 0xffe0_fc00) == 0x6e20_8c00);
        let has_vec_reduce = out
            .code_words()
            .iter()
            .any(|&w| (w & 0xffff_fc00) == 0x6e30_a800 || (w & 0xffff_fc00) == 0x6e31_a800);
        assert!(has_cmeq);
        assert!(has_vec_reduce);
    }
}

#[test]
fn double_x87_fstp_f32_uses_fast_fcvt_without_nzcv_save() {
    let bytes = &[0xd9, 0x1c, 0x24, 0xc3];
    let mut opts = TranslationOptions::default();
    opts.x87_precision = X87Precision::Double;
    let out = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        opts,
    );
    let has_mrs_nzcv = out
        .code_words()
        .iter()
        .any(|&w| (w & 0xffff_ffe0) == 0xd53b_4200);
    let has_fcvt_s_d = out
        .code_words()
        .iter()
        .any(|&w| (w & 0xffff_fc00) == 0x1e62_4000);
    assert!(!has_mrs_nzcv);
    assert!(has_fcvt_s_d);
}

#[test]
fn hardware_tso_preserves_shared_reload_across_intervening_load() {
    let bytes = &[
        0x48, 0xc7, 0x07, 0x01, 0x00, 0x00, 0x00,
        0x48, 0x8b, 0x5f, 0x08,
        0x48, 0x8b, 0x07,
        0xc3,
    ];
    for options in [
        TranslationOptions::default(),
        TranslationOptions::default().with_hardware_tso_enabled(true),
        TranslationOptions {
            tso_mode: TsoMode::Barriered,
            ..TranslationOptions::default()
        },
    ] {
        let out = compile_with(
            bytes,
            CompileRequest::new(0x1000),
            HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
            options,
        );
        let load64_count = out
            .code_words()
            .iter()
            .filter(|&&w| {
                (w & 0xffc0_0000) == 0xf940_0000
                    || (w & 0xffff_fc00) == 0xc8df_fc00
                    || (w & 0xffef_fc00) == 0xd940_0000
            })
            .count();
        assert!(
            load64_count >= 2,
            "expected at least 2 64-bit loads under {:?}, got {load64_count}",
            options.tso_mode
        );
    }
}

#[test]
fn memory_forward_dead_read_state_compiles() {
    let bytes = &[
        0x52,
        0x48, 0xf7, 0x14, 0x24,
        0x48, 0x21, 0x14, 0x24,
        0x48, 0x31, 0xd2,
        0x48, 0xd1, 0x24, 0x24,
        0x48, 0x29, 0xc9,
        0x48, 0x2b, 0x14, 0x24,
        0x48, 0x8d, 0xa4, 0x24, 0x08, 0x00, 0x00, 0x00,
        0xc3,
    ];
    let out = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        TranslationOptions::default(),
    );
    assert!(!out.code_words().is_empty());
}

#[test]
fn scalar_fp_min_max_preserves_nzcv() {
    // cmp dword ptr [rcx + 0x158], 0
    // movss xmm0, dword ptr [rcx + 0x128]
    // movss xmm6, dword ptr [rbp + 0x67]
    // maxss xmm0, xmm6
    // je +0x26
    let bytes = &[
        0x83, 0xb9, 0x58, 0x01, 0x00, 0x00, 0x00,
        0xf3, 0x0f, 0x10, 0x81, 0x28, 0x01, 0x00, 0x00,
        0xf3, 0x0f, 0x10, 0x75, 0x67,
        0xf3, 0x0f, 0x5f, 0xc6,
        0x74, 0x26,
    ];
    let out = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE,
        TranslationOptions::default(),
    );
    let words = out.code_words();
    assert!(
        words.iter().any(|&w| (w & 0xffff_ffe0) == 0xd53b_4200),
        "expected mrs x?, nzcv before scalar maxss fcmp/fcsel"
    );
    assert!(
        words.iter().any(|&w| (w & 0xffff_ffe0) == 0xd51b_4200),
        "expected msr nzcv, x? after scalar maxss fcmp/fcsel"
    );
}

#[test]
fn bounded_index_read_only_table_relaxes_only_when_entire_range_is_read_only() {
    struct RoRangeCode<'a> {
        rip: u64,
        bytes: &'a [u8],
        ro_start: u64,
        ro_end: u64,
    }
    impl CodeSource for RoRangeCode<'_> {
        fn query_executable_range(
            &self,
            guest_rip: u64,
        ) -> Result<ExecutableRange, FrontendMemoryError> {
            let end = self.rip + self.bytes.len() as u64;
            if (self.rip..end).contains(&guest_rip) {
                Ok(ExecutableRange {
                    start: self.rip,
                    end,
                })
            } else {
                Err(FrontendMemoryError::Unmapped)
            }
        }
        fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
            let offset = (guest_rip - self.rip) as usize;
            dst.copy_from_slice(&self.bytes[offset..offset + dst.len()]);
            Ok(())
        }
        fn has_read_only_data(&self) -> bool {
            true
        }
        fn is_read_only_data(&self, guest_address: u64) -> bool {
            (self.ro_start..self.ro_end).contains(&guest_address)
        }
        fn is_read_only_data_range(&self, guest_start: u64, guest_end: u64) -> bool {
            guest_start < guest_end && guest_start >= self.ro_start && guest_end <= self.ro_end
        }
    }
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    let backend = Aarch64Backend::new(
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        options,
        runtime::platform::native_platform(),
    );
    let code = &[
        0x4c, 0x8d, 0x3d, 0xf9, 0x0f, 0x00, 0x00,
        0x0f, 0xb6, 0x02,
        0x41, 0x8b, 0x04, 0x87,
        0xc3,
    ];
    let count_acq_loads = |words: &[u32]| {
        words
            .iter()
            .filter(|&&w| (w & 0x3fe0_0c00) == 0x1940_0000 || (w & 0x3fff_fc00) == 0x38bf_c000)
            .count()
    };
    let full = backend
        .compiler()
        .compile(
            CompileRequest::new(0x1000),
            &RoRangeCode {
                rip: 0x1000,
                bytes: code,
                ro_start: 0x2000,
                ro_end: 0x2400,
            },
        )
        .unwrap();
    let partial = backend
        .compiler()
        .compile(
            CompileRequest::new(0x1000),
            &RoRangeCode {
                rip: 0x1000,
                bytes: code,
                ro_start: 0x2000,
                ro_end: 0x23fc,
            },
        )
        .unwrap();
    assert_eq!(count_acq_loads(full.code_words()), 1);
    assert_eq!(count_acq_loads(partial.code_words()), 2);
}

#[test]
fn mul_add_and_mul_sub_lower_to_madd_and_msub() {
    let mul_add_bytes = &[
        0x48, 0x0f, 0xaf, 0xfe, 0x48, 0x01, 0xd7, 0x31, 0xc9, 0x48, 0x89, 0xf8, 0xc3,
    ];
    let out_add = compile_with(
        mul_add_bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    assert!(out_add.code_words().iter().any(|&w| {
        (w & 0x7fe0_8000) == 0x1b00_0000 && ((w >> 10) & 0x1f) != 31
    }));

    let mul_sub_bytes = &[
        0x48, 0x0f, 0xaf, 0xfe, 0x48, 0x29, 0xfa, 0xbf, 0x00, 0x00, 0x00, 0x00, 0x31, 0xc9, 0x48,
        0x89, 0xd0, 0xc3,
    ];
    let out_sub = compile_with(
        mul_sub_bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    assert!(out_sub.code_words().iter().any(|&w| {
        (w & 0x7fe0_8000) == 0x1b00_8000 && ((w >> 10) & 0x1f) != 31
    }));
}

#[test]
fn branching_leaf_inlining_emits_taken_call_link() {
    let bytes = &[
        0xe8, 0x0b, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xc3,
        0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x85, 0xff, 0x75, 0x1c, 0xb8, 0x07, 0x00, 0x00, 0x00, 0xc3,
    ];
    let out = compile_with(
        bytes,
        CompileRequest::new(0x1000).with_budget(BlockBudget {
            instruction_limit: 32,
            block_limit: 8,
        }),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    assert!(
        out.covered_ranges()
            .iter()
            .any(|range| range.start == 0x1010 && range.end == 0x101a)
    );
    assert!(out.pending_links.iter().any(|link| {
        link.target_rip == 0x1030 && link.exit_tag == runtime::execution::ExitTag::Call
    }));
}

#[test]
fn signed_acqrel_loads_lower_to_ldapursw_and_ldapursb() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    let bytes = &[0x48, 0x63, 0x47, 0x08, 0x0f, 0xbe, 0x57, 0x04, 0xc3];
    let out = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        options,
    );
    assert!(
        out.code_words()
            .iter()
            .any(|&w| (w & 0xffe0_0c00) == 0x9980_0000)
    );
    assert!(
        out.code_words()
            .iter()
            .any(|&w| (w & 0xffe0_0c00) == 0x19c0_0000)
    );
}

#[test]
fn sib_base_index_cse_reuses_address_for_adjacent_byte_loads() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    let bytes = &[
        0x0f, 0xb6, 0x14, 0x01,
        0x44, 0x0f, 0xb6, 0x7c, 0x01, 0x01,
        0x44, 0x01, 0xfa,
        0x89, 0xd0,
        0xc3,
    ];
    let out = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        options,
    );
    let add_count = out
        .code_words()
        .iter()
        .filter(|&&w| (w & 0xff20_0000) == 0x8b00_0000)
        .count();
    assert_eq!(add_count, 1);
    let ldapurb_count = out
        .code_words()
        .iter()
        .filter(|&&w| (w & 0xffe0_0c00) == 0x1940_0000)
        .count();
    assert_eq!(ldapurb_count, 2);
}

#[test]
fn uscat_uses_ldapur_for_known_within_16b_granule_global() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    let bytes = &[0xb8, 0x04, 0x20, 0x00, 0x00, 0x48, 0x8b, 0x00, 0xc3];
    let with_uscat = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2 | HostFeatures::USCAT,
        options,
    );
    let without_uscat = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2,
        options,
    );
    assert!(
        with_uscat
            .code_words()
            .iter()
            .any(|&w| (w & 0xffe0_0c00) == 0xd940_0000)
    );
    assert!(
        without_uscat
            .code_words()
            .iter()
            .any(|&w| w == aarch64_asm::enc::dmb(0x9))
    );
}

#[test]
fn unaligned_vector_qword_load_store_avoids_gpr_roundtrip() {
    let mut options = TranslationOptions::default();
    options.tso_mode = TsoMode::AcqRel;
    let bytes = &[
        0xf3, 0x0f, 0x7e, 0x47, 0x24,
        0x66, 0x0f, 0xd6, 0x46, 0x24,
        0xc3,
    ];
    let out = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::LSE | HostFeatures::RCPC | HostFeatures::RCPC2 | HostFeatures::USCAT,
        options,
    );
    let words = out.code_words();
    assert!(words.iter().any(|&w| (w & 0xffe0_0c00) == 0xfc40_0000));
    assert!(words.iter().any(|&w| (w & 0xffe0_0c00) == 0xfc00_0000));
    assert!(words.iter().any(|&w| w == aarch64_asm::enc::dmb(0xb)));
    assert!(!words.iter().any(|&w| (w & 0xffe0_fc00) == 0x9e67_0000));
    assert!(!words.iter().any(|&w| (w & 0xffe0_fc00) == 0x4e08_3c00));
}

#[test]
fn ext80_window_virtualizes_and_emits_ext80_recovery() {
    let bytes = &[
        0xdd, 0x00,
        0xdc, 0x09,
        0xdc, 0x02,
        0xdd, 0x1b,
        0xc3,
    ];
    let extended = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    assert!(
        extended
            .recovery_values
            .iter()
            .any(|v| matches!(v.slot(), aarch64_ir::StateSlot::X87Ext80Slot(7)))
    );
    assert!(extended.recovery_values.iter().any(|v| {
        v.slot() == aarch64_ir::StateSlot::X87Meta
            && v.value()
                .as_immediate(&extended.recovery_immediates)
                .is_some_and(|(raw, _)| {
                    aarch64_ir::X87CommitMetaOp::decode(raw)
                        .is_some_and(|m| m.set_precise_mask() == 0x80)
                })
    }));
}

#[test]
fn ext80_exact_f32_single_op_uses_native_f64_fast_path() {
    let bytes = &[
        0xd9, 0x00,
        0xd8, 0x31,
        0xd9, 0x1a,
        0xc3,
    ];
    let out = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    let fdiv_mask = 0xffe0_fc00_u32;
    assert!(
        out.code_words()
            .iter()
            .any(|&w| (w & fdiv_mask) == 0x1e60_1800)
    );
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn ext80_native_execution_preserves_full_64bit_significand_15bit_exponent_and_f32_fastpath() {
    struct TestLinkCtx {
        base: u64,
        links: *const crate::link::PendingLink,
        len: usize,
    }
    extern "C" fn test_link_resolve(
        ctx_ptr: *mut (),
        guest_ptr: *mut GuestContext,
        record_ptr: *mut (),
    ) -> u64 {
        let raw = record_ptr as u64;
        if ctx_ptr.is_null() || guest_ptr.is_null() || (raw & 1) == 0 {
            return 0;
        }
        let link_ctx = unsafe { &*(ctx_ptr as *const TestLinkCtx) };
        let guest = unsafe { &mut *guest_ptr };
        let site_offset = (raw & !1).wrapping_sub(link_ctx.base) as u32;
        let links = unsafe { core::slice::from_raw_parts(link_ctx.links, link_ctx.len) };
        if let Some(link) = links.iter().find(|l| l.site_offset == site_offset) {
            guest.runtime.exit = runtime::execution::ExitRecord {
                tag: link.exit_tag as u8,
                flags: runtime::execution::EXIT_RECORD_VALID
                    | runtime::execution::EXIT_NEXT_RIP_IN_ARG0,
                reserved: 0,
                rip: link.exit_rip,
                arg0: link.target_rip,
                arg1: 0,
            };
        }
        0
    }
    let run_x87_opts = |code: &[u8],
                        rdi: u64,
                        fcw: u16,
                        mxcsr: u32,
                        init_fsw: u16,
                        precision: X87Precision|
     -> GuestContext {
        let stubs = super::RuntimeStubs::new(HostFeatures::empty());
        let stub_bytes = core::mem::size_of_val(stubs.words());
        let stub_memory = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                stub_bytes,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                0,
            )
        };
        assert_ne!(stub_memory, libc::MAP_FAILED);
        unsafe {
            pthread_jit_write_protect_np(0);
            core::ptr::copy_nonoverlapping(
                stubs.words().as_ptr(),
                stub_memory.cast(),
                stubs.words().len(),
            );
            sys_icache_invalidate(stub_memory.cast_const(), stub_bytes);
            pthread_jit_write_protect_np(1);
        }
        let mut guest_stack = [0_u64; 16];
        guest_stack[12] = 0x9000;
        let stack_top = core::ptr::addr_of_mut!(guest_stack[12]) as u64;
        let ret_cache = [0_u64; 16];
        let mut callret = [0_u64; 64];
        let callret_base = callret.as_mut_ptr() as u64;
        let callret_end = callret_base + core::mem::size_of_val(&callret) as u64;
        let stub_base = stub_memory as u64;
        let helper_table = runtime::helpers::HelperTable::default();
        let mut context = GuestContext::default();
        context.rip = 0x1000;
        context.gpr[runtime::context::Gpr::Rsp.index()] = stack_top;
        context.gpr[runtime::context::Gpr::Rdi.index()] = rdi;
        context.fp_control = fcw;
        context.fp_status = init_fsw;
        context.mxcsr = mxcsr;
        context.runtime.ret_cache_ptr = ret_cache.as_ptr() as u64;
        context.runtime.ret_cache_mask = 0;
        context.runtime.helper_table_ptr = (&helper_table as *const _) as u64;
        context.runtime.callret_stack_ptr = callret_end;
        context.runtime.callret_stack_base = callret_base;
        context.runtime.callret_stack_guard_start = callret_base;
        context.runtime.callret_stack_end = callret_end;
        context.runtime.jit_dispatch_entry = stubs.dispatch_entry(stub_base);
        context.runtime.jit_native_exit_entry = stubs.native_exit_entry(stub_base);
        context.runtime.jit_indirect_miss_entry = stubs.indirect_miss_entry(stub_base);
        context.runtime.jit_call_miss_entry = stubs.call_miss_entry(stub_base);
        context.runtime.jit_return_miss_entry = stubs.return_miss_entry(stub_base);
        context.runtime.jit_return_entry = stubs.return_entry(stub_base);
        context.runtime.jit_recovery_entry = stubs.recovery_entry(stub_base);
        context.runtime.jit_miss_resolver_fn = test_link_resolve as *const () as usize as u64;
        context.backend.helper_call_entry = stubs.helper_call_entry(stub_base);
        context.backend.gpr_helper_call_entry = stubs.gpr_helper_call_entry(stub_base);
        context.backend.x87_jit_fast_entry = runtime::helpers::cross86_x87_jit_fast_op_addr();
        context.backend.x87_ext80_entry = runtime::helpers::cross86_x87_ext80_reg_op_addr();
        context.backend.native_leaf_return_entry = stubs.native_leaf_return_entry(stub_base);
        context.backend.native_jump_entry = stubs.native_jump_entry(stub_base);
        context.backend.jit_return_cache_entry = stubs.return_cache_entry(stub_base);
        context.backend.jit_return_lookup_entry = stubs.return_lookup_entry(stub_base);
        context.backend.jit_link_miss_entry = stubs.link_miss_entry(stub_base);
        for _ in 0..32 {
            let output = compile_with(
                code,
                CompileRequest::new(context.rip).with_budget(BlockBudget {
                    instruction_limit: 64,
                    block_limit: 16,
                }),
                HostFeatures::empty(),
                TranslationOptions {
                    x87_precision: precision,
                    ..TranslationOptions::default()
                },
            );
            let bytes = core::mem::size_of_val(output.code_words());
            let memory = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    bytes,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                    -1,
                    0,
                )
            };
            assert_ne!(memory, libc::MAP_FAILED);
            unsafe {
                pthread_jit_write_protect_np(0);
                core::ptr::copy_nonoverlapping(
                    output.code_words().as_ptr(),
                    memory.cast(),
                    output.code_words().len(),
                );
                sys_icache_invalidate(memory.cast_const(), bytes);
                pthread_jit_write_protect_np(1);
            }
            let link_ctx = TestLinkCtx {
                base: memory as u64,
                links: output.pending_links.as_ptr(),
                len: output.pending_links.len(),
            };
            context.runtime.jit_runtime_context = (&link_ctx as *const TestLinkCtx) as u64;
            let entry = unsafe {
                core::mem::transmute::<
                    *mut libc::c_void,
                    unsafe extern "C" fn(*mut GuestContext) -> u64,
                >(memory)
            };
            let res = unsafe { entry(&mut context) };
            assert_eq!(res, encode_host_exit());
            unsafe { assert_eq!(libc::munmap(memory, bytes), 0) };
            if context.runtime.exit.exit_tag() == Some(ExitTag::Ret) {
                break;
            }
            context.rip = if context.runtime.exit.next_rip_in_arg0() {
                context.runtime.exit.arg0
            } else {
                context.runtime.exit.rip
            };
            assert!(
                context.rip >= 0x1000 && (context.rip - 0x1000) < code.len() as u64,
                "unexpected exit: {:?} rip={:#x}",
                context.runtime.exit,
                context.rip
            );
        }
        assert_eq!(context.runtime.exit.exit_tag(), Some(ExitTag::Ret));
        unsafe { assert_eq!(libc::munmap(stub_memory, stub_bytes), 0) };
        context
    };
    let run_x87_full = |code: &[u8], rdi: u64, fcw: u16, mxcsr: u32| -> GuestContext {
        run_x87_opts(code, rdi, fcw, mxcsr, 0, X87Precision::Extended)
    };
    let run_x87 = |code: &[u8], rdi: u64, fcw: u16| -> GuestContext {
        run_x87_full(code, rdi, fcw, 0x1f80)
    };

    let mut buf_sub = [0x4000_0000_0000_0001_u64, 0x4000_0000_0000_0000_u64, 0_u64];
    let code_sub = &[0xdf, 0x2f, 0xdf, 0x6f, 0x08, 0xde, 0xe9, 0xdf, 0x7f, 0x10, 0xc3];
    run_x87(code_sub, buf_sub.as_mut_ptr() as u64, 0x037f);
    assert_eq!(buf_sub[2], 1);

    let mut buf_cancel = [0x4000_0000_0000_0001_u64, 0x4000_0000_0000_0001_u64, 0xdead_u64];
    let code_cancel = &[0xdf, 0x2f, 0xdf, 0x6f, 0x08, 0xde, 0xe9, 0xdd, 0x5f, 0x10, 0xc3];
    run_x87(code_cancel, buf_cancel.as_mut_ptr() as u64, 0x037f);
    assert_eq!(buf_cancel[2], 0);

    let mut buf_muldiv = [0x4000_0000_0000_0003_u64, 3_u64, 0_u64];
    let code_muldiv = &[
        0xdf, 0x2f,
        0xdf, 0x6f, 0x08,
        0xde, 0xc9,
        0xdf, 0x6f, 0x08,
        0xde, 0xf9,
        0xdf, 0x7f, 0x10,
        0xc3,
    ];
    run_x87(code_muldiv, buf_muldiv.as_mut_ptr() as u64, 0x037f);
    assert_eq!(buf_muldiv[2], 0x4000_0000_0000_0003);

    let mut buf_cmp = [0x4000_0000_0000_0000_u64, 0x4000_0000_0000_0001_u64];
    let code_cmp = &[
        0xdf, 0x2f,
        0xdf, 0x6f, 0x08,
        0xdb, 0xf1,
        0x0f, 0x97, 0xc0,
        0xdd, 0xd8,
        0xdd, 0xd8,
        0xc3,
    ];
    let ctx_cmp = run_x87(code_cmp, buf_cmp.as_mut_ptr() as u64, 0x037f);
    assert_eq!(ctx_cmp.gpr[runtime::context::Gpr::Rax.index()] & 0xff, 1);

    let mut buf_cmov = [0x4000_0000_0000_0005_u64, 0x4000_0000_0000_0009_u64, 0_u64];
    let code_cmov = &[
        0xdf, 0x2f,
        0xdf, 0x6f, 0x08,
        0xf9,
        0xda, 0xc1,
        0xdf, 0x7f, 0x10,
        0xdd, 0xd8,
        0xc3,
    ];
    run_x87(code_cmov, buf_cmov.as_mut_ptr() as u64, 0x037f);
    assert_eq!(buf_cmov[2], 0x4000_0000_0000_0005);

    let mut buf_sqrt = [0_u8; 16];
    let code_sqrt = &[
        0xd9, 0xe8,
        0xd9, 0xe8,
        0xde, 0xc1,
        0xd9, 0xfa,
        0xdb, 0x3f,
        0xc3,
    ];
    run_x87(code_sqrt, buf_sqrt.as_mut_ptr() as u64, 0x037f);
    let sq_sig = u64::from_le_bytes(buf_sqrt[0..8].try_into().unwrap());
    let sq_se = u16::from_le_bytes(buf_sqrt[8..10].try_into().unwrap());
    assert_eq!((sq_sig, sq_se), (0xb504_f333_f9de_6484, 0x3fff));

    let mut buf_exp = [0_u8; 48];
    buf_exp[0..8].copy_from_slice(&0x8000_0000_0000_0000_u64.to_le_bytes());
    buf_exp[8..10].copy_from_slice(&(0x3fff_u16 + 2000).to_le_bytes());
    buf_exp[16..24].copy_from_slice(&0x8000_0000_0000_0000_u64.to_le_bytes());
    buf_exp[24..26].copy_from_slice(&(0x3fff_u16 + 3990).to_le_bytes());
    let code_exp = &[
        0xdb, 0x2f,
        0xd8, 0xc8,
        0xdb, 0x6f, 0x10,
        0xde, 0xf9,
        0xdd, 0x5f, 0x20,
        0xc3,
    ];
    run_x87(code_exp, buf_exp.as_mut_ptr() as u64, 0x037f);
    let exp_out = f64::from_bits(u64::from_le_bytes(buf_exp[32..40].try_into().unwrap()));
    assert_eq!(exp_out, 1024.0);

    let code_f32_div = &[0xd9, 0x07, 0xd8, 0x77, 0x04, 0xd9, 0x5f, 0x08, 0xc3];
    for (a, b, expected) in [
        (1.0_f32.to_bits(), 3.0_f32.to_bits(), (1.0_f32 / 3.0_f32).to_bits()),
        (0.0_f32.to_bits(), 0.0_f32.to_bits(), 0xffc0_0000_u32),
        (1_u32, 3.0_f32.to_bits(), 0_u32),
    ] {
        let mut buf = [a, b, 0];
        run_x87(code_f32_div, buf.as_mut_ptr() as u64, 0x037f);
        assert_eq!(buf[2], expected, "f32 div a={a:#x} b={b:#x}");
    }
    let mut buf_mxcsr = [1.0_f32.to_bits(), 3.0_f32.to_bits(), 0];
    run_x87_full(code_f32_div, buf_mxcsr.as_mut_ptr() as u64, 0x037f, 0x3f80);
    assert_eq!(buf_mxcsr[2], (1.0_f32 / 3.0_f32).to_bits());

    let mut buf_rc = [0_u8; 32];
    buf_rc[0..8].copy_from_slice(&1_u64.to_le_bytes());
    buf_rc[8..16].copy_from_slice(&3_u64.to_le_bytes());
    let code_third = &[0xdf, 0x2f, 0xdf, 0x6f, 0x08, 0xde, 0xf9, 0xdb, 0x7f, 0x10, 0xc3];
    run_x87(code_third, buf_rc.as_mut_ptr() as u64, 0x037f);
    let rne_sig = u64::from_le_bytes(buf_rc[16..24].try_into().unwrap());
    let rne_se = u16::from_le_bytes(buf_rc[24..26].try_into().unwrap());
    assert_eq!((rne_sig, rne_se), (0xaaaa_aaaa_aaaa_aaab, 0x3ffd));
    buf_rc[16..26].fill(0);
    run_x87(code_third, buf_rc.as_mut_ptr() as u64, 0x077f);
    let flr_sig = u64::from_le_bytes(buf_rc[16..24].try_into().unwrap());
    let flr_se = u16::from_le_bytes(buf_rc[24..26].try_into().unwrap());
    assert_eq!((flr_sig, flr_se), (0xaaaa_aaaa_aaaa_aaaa, 0x3ffd));

    let mut buf_int = [0_u8; 96];
    buf_int[0..8].copy_from_slice(&(2.5_f64).to_bits().to_le_bytes());
    buf_int[8..16].copy_from_slice(&(3.5_f64).to_bits().to_le_bytes());
    buf_int[16..24].copy_from_slice(&(-2.9_f64).to_bits().to_le_bytes());
    buf_int[24..32].copy_from_slice(&f64::NAN.to_bits().to_le_bytes());
    buf_int[56..64].copy_from_slice(&(120.75_f64).to_bits().to_le_bytes());
    buf_int[64..72].copy_from_slice(&(-120.75_f64).to_bits().to_le_bytes());
    let code_int = &[
        0xdd, 0x07,
        0xdf, 0x5f, 0x20,
        0xdd, 0x47, 0x08,
        0xdb, 0x5f, 0x24,
        0xdd, 0x47, 0x10,
        0xdd, 0x4f, 0x28,
        0xdd, 0x47, 0x18,
        0xdf, 0x7f, 0x30,
        0xdd, 0x47, 0x38,
        0xdf, 0x7f, 0x48,
        0xdd, 0x47, 0x40,
        0xdf, 0x7f, 0x50,
        0xc3,
    ];
    run_x87(code_int, buf_int.as_mut_ptr() as u64, 0x037f);
    assert_eq!(i16::from_le_bytes(buf_int[32..34].try_into().unwrap()), 2);
    assert_eq!(i32::from_le_bytes(buf_int[36..40].try_into().unwrap()), 4);
    assert_eq!(i64::from_le_bytes(buf_int[40..48].try_into().unwrap()), -2);
    assert_eq!(
        u64::from_le_bytes(buf_int[48..56].try_into().unwrap()),
        0x8000_0000_0000_0000
    );
    assert_eq!(i64::from_le_bytes(buf_int[72..80].try_into().unwrap()), 121);
    assert_eq!(i64::from_le_bytes(buf_int[80..88].try_into().unwrap()), -121);

    let mut buf_pi = [0_u8; 32];
    let code_pi = &[
        0xd9, 0xeb,
        0xd9, 0xe0,
        0xd9, 0xe1,
        0xd9, 0xe8,
        0xde, 0xc1,
        0xdd, 0x17,
        0xdb, 0x7f, 0x10,
        0xc3,
    ];
    run_x87(code_pi, buf_pi.as_mut_ptr() as u64, 0x037f);
    let pi_plus_1_f64 = f64::from_bits(u64::from_le_bytes(buf_pi[0..8].try_into().unwrap()));
    assert_eq!(pi_plus_1_f64.to_bits(), (core::f64::consts::PI + 1.0).to_bits());
    let pi_sig = u64::from_le_bytes(buf_pi[16..24].try_into().unwrap());
    let pi_se = u16::from_le_bytes(buf_pi[24..26].try_into().unwrap());
    assert_eq!((pi_sig, pi_se), (0x8487_ed51_10b4_611a, 0x4001));

    let mut buf_ftst = [0_u8; 32];
    buf_ftst[0..8].copy_from_slice(&(-1.5_f64).to_bits().to_le_bytes());
    let code_ftst = &[
        0xdd, 0x07,
        0xd9, 0xe4,
        0xdf, 0xe0,
        0xdd, 0xd8,
        0xc3,
    ];
    let ctx_ftst = run_x87(code_ftst, buf_ftst.as_mut_ptr() as u64, 0x037f);
    let sw_ftst = (ctx_ftst.gpr[runtime::context::Gpr::Rax.index()] as u16) & 0x4500;
    assert_eq!(sw_ftst, 0x0100);

    let mut buf_specials = [0_u8; 48];
    let code_specials = &[
        0xd9, 0xee,
        0xd9, 0xe8,
        0xd9, 0xe0,
        0xd9, 0xfa,
        0xdb, 0x7f, 0x00,
        0xd9, 0xee,
        0xde, 0xf9,
        0xdb, 0x7f, 0x10,
        0xc3,
    ];
    run_x87(code_specials, buf_specials.as_mut_ptr() as u64, 0x037f);
    let sq_neg_sig = u64::from_le_bytes(buf_specials[0..8].try_into().unwrap());
    let sq_neg_se = u16::from_le_bytes(buf_specials[8..10].try_into().unwrap());
    assert_eq!((sq_neg_sig, sq_neg_se), (0xc000_0000_0000_0000, 0xffff));
    let div0_sig = u64::from_le_bytes(buf_specials[16..24].try_into().unwrap());
    let div0_se = u16::from_le_bytes(buf_specials[24..26].try_into().unwrap());
    assert_eq!((div0_sig, div0_se), (0xc000_0000_0000_0000, 0xffff));

    let code_ext80_to_int = &[
        0xdf, 0x2f,
        0xdf, 0x6f, 0x08,
        0xde, 0xf9,
        0xdf, 0x7f, 0x10,
        0xc3,
    ];
    for (num, den, expected) in [
        (3_i64, 2_i64, 2_i64),
        (-3_i64, 2_i64, -2_i64),
        (5_i64, 2_i64, 2_i64),
        (7_i64, 2_i64, 4_i64),
        (3_i64, 4_i64, 1_i64),
        (-3_i64, 4_i64, -1_i64),
        (1_i64, 2_i64, 0_i64),
        (-1_i64, 2_i64, 0_i64),
        ((1_i64 << 33) + 1, 2_i64, 1_i64 << 32),
        ((1_i64 << 33) + 3, 2_i64, (1_i64 << 32) + 2),
    ] {
        let mut buf = [num, den, 0_i64];
        run_x87(code_ext80_to_int, buf.as_mut_ptr() as u64, 0x037f);
        assert_eq!(buf[2], expected, "ext80_to_int {num}/{den}");
    }

    let code_ext80_to_i16 = &[
        0xdf, 0x2f,
        0xdf, 0x6f, 0x08,
        0xde, 0xf9,
        0xdf, 0x5f, 0x10,
        0xc3,
    ];
    for (num, den, expected_u16) in [
        (327676_i64, 10_i64, 0x8000_u16),
        (-327676_i64, 10_i64, 0x8000_u16),
        (65535_i64, 2_i64, 0x8000_u16),
        (65533_i64, 2_i64, 32766_u16),
        (-65533_i64, 2_i64, (-32766_i16) as u16),
    ] {
        let mut buf = [num, den, 0_i64];
        run_x87(code_ext80_to_i16, buf.as_mut_ptr() as u64, 0x037f);
        assert_eq!(buf[2] as u16, expected_u16, "ext80_to_i16 {num}/{den}");
    }

    let code_sub_f32 = &[
        0xdb, 0x2f,
        0xd9, 0xee,
        0xde, 0xc1,
        0xd9, 0x5f, 0x10,
        0xc3,
    ];
    for (sig, se, expected_f32) in [
        (0xffff_ffff_ffff_ffff_u64, 0x3f80_u16, 0x0080_0000_u32),
        (0xc000_0000_0000_0000_u64, 0x3f69_u16, 0x0000_0001_u32),
        (0x8000_0000_0000_0000_u64, 0x3f69_u16, 0x0000_0000_u32),
    ] {
        let mut buf = [0_u8; 32];
        buf[0..8].copy_from_slice(&sig.to_le_bytes());
        buf[8..10].copy_from_slice(&se.to_le_bytes());
        run_x87(code_sub_f32, buf.as_mut_ptr() as u64, 0x037f);
        let got = u32::from_le_bytes(buf[16..20].try_into().unwrap());
        assert_eq!(got, expected_f32, "sub_f32 ({sig:#x},{se:#x})");
    }

    let code_sub_f64 = &[
        0xdb, 0x2f,
        0xd9, 0xee,
        0xde, 0xc1,
        0xdd, 0x5f, 0x10,
        0xc3,
    ];
    for (sig, se, expected_f64) in [
        (0xffff_ffff_ffff_ffff_u64, 0x3c00_u16, 0x0010_0000_0000_0000_u64),
        (0xc000_0000_0000_0000_u64, 0x3bcc_u16, 0x0000_0000_0000_0001_u64),
        (0x8000_0000_0000_0000_u64, 0x3bcc_u16, 0x0000_0000_0000_0000_u64),
    ] {
        let mut buf = [0_u8; 32];
        buf[0..8].copy_from_slice(&sig.to_le_bytes());
        buf[8..10].copy_from_slice(&se.to_le_bytes());
        run_x87(code_sub_f64, buf.as_mut_ptr() as u64, 0x037f);
        let got = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        assert_eq!(got, expected_f64, "sub_f64 ({sig:#x},{se:#x})");
    }

    let code_ext80_fcomip = &[
        0xdf, 0x2f,
        0xdf, 0x6f, 0x08,
        0xde, 0xf9,
        0xd9, 0xe8,
        0xdf, 0xf1,
        0xdd, 0xd8,
        0xc3,
    ];
    let mut zero_pair = [0_i64, 0_i64];
    let ctx_sig = run_x87(code_ext80_fcomip, zero_pair.as_mut_ptr() as u64, 0x037f);
    assert_eq!(ctx_sig.fp_status & 1, 1);

    let code_ext80_fucomip = &[
        0xdf, 0x2f,
        0xdf, 0x6f, 0x08,
        0xde, 0xf9,
        0xd9, 0xe8,
        0xdf, 0xe9,
        0xdd, 0xd8,
        0xc3,
    ];
    let ctx_quiet = run_x87(code_ext80_fucomip, zero_pair.as_mut_ptr() as u64, 0x037f);
    assert_eq!(ctx_quiet.fp_status & 1, 0);

    let code_dual_nan = &[0xd9, 0x07, 0xd8, 0x4f, 0x04, 0xd9, 0x5f, 0x08, 0xc3];
    for (a, b, expected) in [
        (0x7fc0_0001_u32, 0x7fc0_0002_u32, 0x7fc0_0002_u32),
        (0xffc0_0005_u32, 0x7fc0_0005_u32, 0x7fc0_0005_u32),
        (0x7f80_0009_u32, 0x7fc0_0001_u32, 0x7fc0_0009_u32),
        (0x7fc0_0001_u32, 0x7fc0_0009_u32, 0x7fc0_0009_u32),
    ] {
        let mut buf = [a, b, 0];
        run_x87(code_dual_nan, buf.as_mut_ptr() as u64, 0x037f);
        assert_eq!(buf[2], expected, "dual_nan a={a:#x} b={b:#x}");
    }

    let mut sub_cmp_buf = [1_u64];
    let code_fldz_fcomp = &[0xd9, 0xee, 0xdc, 0x1f, 0xdf, 0xe0, 0xc3];
    let ctx_daz = run_x87_full(
        code_fldz_fcomp,
        sub_cmp_buf.as_mut_ptr() as u64,
        0x037f,
        0x9fc0,
    );
    let sw_daz = (ctx_daz.gpr[runtime::context::Gpr::Rax.index()] as u16) & 0x4500;
    assert_eq!(sw_daz, 0x0100);

    let mut c1_buf = [0_u64];
    let code_c1_fcomi = &[0xd9, 0xe8, 0xd9, 0xe8, 0xdb, 0xf1, 0xdd, 0x1f, 0xc3];
    let ctx_c1 = run_x87_opts(
        code_c1_fcomi,
        c1_buf.as_mut_ptr() as u64,
        0x037f,
        0x1f80,
        0x0200,
        X87Precision::Extended,
    );
    assert_eq!(ctx_c1.fp_status & 0x0200, 0);

    let code_c1_fadd = &[0xd9, 0xe8, 0xd9, 0xe8, 0xde, 0xc1, 0xc3];
    let ctx_c1_add = run_x87_opts(
        code_c1_fadd,
        c1_buf.as_mut_ptr() as u64,
        0x037f,
        0x1f80,
        0x0200,
        X87Precision::Extended,
    );
    assert_eq!(ctx_c1_add.fp_status & 0x0200, 0);

    let mut dbl_sqrt_buf = [0_u64];
    let code_dbl_sqrt = &[0xd9, 0xe8, 0xd9, 0xe0, 0xd9, 0xfa, 0xdd, 0x1f, 0xc3];
    run_x87_opts(
        code_dbl_sqrt,
        dbl_sqrt_buf.as_mut_ptr() as u64,
        0x037f,
        0x1f80,
        0,
        X87Precision::Double,
    );
    assert_eq!(dbl_sqrt_buf[0], 0xfff8_0000_0000_0000);
}

#[test]
fn double_window_sqrt_neg_and_x87_window_signal_recovery_guard() {
    let bytes = &[0xd9, 0xe8, 0xd9, 0xe8, 0xde, 0xc1, 0xdd, 0x1f, 0xc3];
    let mut output = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::empty(),
        TranslationOptions::default(),
    );
    assert!(output.has_x87_window);
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    let entry = 0x2000_0000_u64;
    Backend::on_code_published(&backend, &mut output, entry);
    let mut ctx = GuestContext::default();
    ctx.x87_top = 4;
    let body_start = entry + u64::from(output.body_word_offset) * 4;
    let end_pc = entry + u64::from(output.epilogue_offset);
    let mut rejected = 0usize;
    let mut pc = body_start;
    while pc < end_pc {
        let before_top = ctx.x87_top;
        let res = backend
            .recover_signal(pc, &PinnedMachineState, &mut ctx)
            .unwrap();
        if res.is_none() {
            rejected += 1;
            assert_eq!(ctx.x87_top, before_top);
        }
        ctx.x87_top = before_top;
        pc += 4;
    }
    assert!(rejected > 0);
}

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
#[test]
fn audit_regressions_native_execution_afp_and_performance() {
    use runtime::context::Gpr;
    use runtime::execution::{ExitTag, IntegerDivide};
    use runtime::helpers::integer_divide;

    struct TestLinkCtx {
        base: u64,
        links: *const crate::link::PendingLink,
        len: usize,
    }

    extern "C" fn test_link_resolve(
        ctx_ptr: *mut (),
        guest_ptr: *mut GuestContext,
        record_ptr: *mut (),
    ) -> u64 {
        let raw = record_ptr as u64;
        if ctx_ptr.is_null() || guest_ptr.is_null() || (raw & 1) == 0 {
            return 0;
        }
        let link_ctx = unsafe { &*(ctx_ptr as *const TestLinkCtx) };
        let guest = unsafe { &mut *guest_ptr };
        let site_offset = (raw & !1).wrapping_sub(link_ctx.base) as u32;
        let links = unsafe { core::slice::from_raw_parts(link_ctx.links, link_ctx.len) };
        if let Some(link) = links.iter().find(|l| l.site_offset == site_offset) {
            guest.runtime.exit = runtime::execution::ExitRecord {
                tag: link.exit_tag as u8,
                flags: runtime::execution::EXIT_RECORD_VALID
                    | runtime::execution::EXIT_NEXT_RIP_IN_ARG0,
                reserved: 0,
                rip: link.exit_rip,
                arg0: link.target_rip,
                arg1: 0,
            };
        }
        0
    }

    let run_code = |code: &[u8],
                    features: HostFeatures,
                    options: TranslationOptions,
                    init: &dyn Fn(&mut GuestContext)|
     -> GuestContext {
        let stubs = super::RuntimeStubs::new(features);
        let stub_bytes = core::mem::size_of_val(stubs.words());
        let stub_memory = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                stub_bytes,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                -1,
                0,
            )
        };
        assert_ne!(stub_memory, libc::MAP_FAILED);
        unsafe {
            pthread_jit_write_protect_np(0);
            core::ptr::copy_nonoverlapping(
                stubs.words().as_ptr(),
                stub_memory.cast(),
                stubs.words().len(),
            );
            sys_icache_invalidate(stub_memory.cast_const(), stub_bytes);
            pthread_jit_write_protect_np(1);
        }
        let mut guest_stack = [0_u64; 32];
        guest_stack[24] = 0x9000;
        let stack_top = core::ptr::addr_of_mut!(guest_stack[24]) as u64;
        let ret_cache = [0_u64; 16];
        let mut callret = [0_u64; 64];
        let callret_base = callret.as_mut_ptr() as u64;
        let callret_end = callret_base + core::mem::size_of_val(&callret) as u64;
        let stub_base = stub_memory as u64;
        let helper_table = runtime::helpers::HelperTable::default();
        let mut context = GuestContext::default();
        context.rip = 0x1000;
        context.gpr[Gpr::Rsp.index()] = stack_top;
        context.fp_control = 0x037f;
        context.mxcsr = 0x1f80;
        context.runtime.ret_cache_ptr = ret_cache.as_ptr() as u64;
        context.runtime.ret_cache_mask = 0;
        context.runtime.helper_table_ptr = (&helper_table as *const _) as u64;
        context.runtime.callret_stack_ptr = callret_end;
        context.runtime.callret_stack_base = callret_base;
        context.runtime.callret_stack_guard_start = callret_base;
        context.runtime.callret_stack_end = callret_end;
        context.runtime.jit_dispatch_entry = stubs.dispatch_entry(stub_base);
        context.runtime.jit_native_exit_entry = stubs.native_exit_entry(stub_base);
        context.runtime.jit_indirect_miss_entry = stubs.indirect_miss_entry(stub_base);
        context.runtime.jit_call_miss_entry = stubs.call_miss_entry(stub_base);
        context.runtime.jit_return_miss_entry = stubs.return_miss_entry(stub_base);
        context.runtime.jit_return_entry = stubs.return_entry(stub_base);
        context.runtime.jit_recovery_entry = stubs.recovery_entry(stub_base);
        context.runtime.jit_miss_resolver_fn = test_link_resolve as *const () as usize as u64;
        context.backend.helper_call_entry = stubs.helper_call_entry(stub_base);
        context.backend.gpr_helper_call_entry = stubs.gpr_helper_call_entry(stub_base);
        context.backend.x87_jit_fast_entry = runtime::helpers::cross86_x87_jit_fast_op_addr();
        context.backend.x87_ext80_entry = runtime::helpers::cross86_x87_ext80_reg_op_addr();
        context.backend.native_leaf_return_entry = stubs.native_leaf_return_entry(stub_base);
        context.backend.native_jump_entry = stubs.native_jump_entry(stub_base);
        context.backend.jit_return_cache_entry = stubs.return_cache_entry(stub_base);
        context.backend.jit_return_lookup_entry = stubs.return_lookup_entry(stub_base);
        context.backend.jit_link_miss_entry = stubs.link_miss_entry(stub_base);
        init(&mut context);

        let backend = Aarch64Backend::new(
            features,
            options,
            runtime::platform::native_platform(),
        );
        for _ in 0..32 {
            let tc = runtime::compile::Compiler::context(&backend, &context);
            let output = backend
                .compiler()
                .compile_in(
                    CompileRequest::new(context.rip).with_budget(BlockBudget {
                        instruction_limit: 64,
                        block_limit: 16,
                    }),
                    &Code {
                        rip: 0x1000,
                        bytes: code,
                    },
                    tc,
                )
                .unwrap();
            let bytes = core::mem::size_of_val(output.code_words());
            let memory = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    bytes,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                    -1,
                    0,
                )
            };
            assert_ne!(memory, libc::MAP_FAILED);
            unsafe {
                pthread_jit_write_protect_np(0);
                core::ptr::copy_nonoverlapping(
                    output.code_words().as_ptr(),
                    memory.cast(),
                    output.code_words().len(),
                );
                sys_icache_invalidate(memory.cast_const(), bytes);
                pthread_jit_write_protect_np(1);
            }
            let link_ctx = TestLinkCtx {
                base: memory as u64,
                links: output.pending_links.as_ptr(),
                len: output.pending_links.len(),
            };
            context.runtime.jit_runtime_context = (&link_ctx as *const TestLinkCtx) as u64;
            let entry = unsafe {
                core::mem::transmute::<
                    *mut libc::c_void,
                    unsafe extern "C" fn(*mut GuestContext) -> u64,
                >(memory)
            };
            let res = unsafe { entry(&mut context) };
            assert_eq!(res, encode_host_exit());
            unsafe { assert_eq!(libc::munmap(memory, bytes), 0) };
            let tag = context.runtime.exit.exit_tag();
            if tag == Some(ExitTag::IntegerDivide) {
                let op = IntegerDivide::decode(context.runtime.exit.reserved).unwrap();
                unsafe { integer_divide(&mut context, context.runtime.exit.arg1, op) };
                if context.runtime.fault.is_generated() {
                    break;
                }
                context.rip = context.runtime.exit.arg0;
                continue;
            }
            if tag == Some(ExitTag::Ret) || tag == Some(ExitTag::Trap) {
                break;
            }
            context.rip = if context.runtime.exit.next_rip_in_arg0() {
                context.runtime.exit.arg0
            } else {
                context.runtime.exit.rip
            };
        }
        unsafe { assert_eq!(libc::munmap(stub_memory, stub_bytes), 0) };
        context
    };

    let mut perf_opts = TranslationOptions::default();
    perf_opts.tso_mode = TsoMode::Relaxed;
    let mut prec_opts = perf_opts;
    prec_opts.semantics = crate::SemanticPolicy::precise();

    for opts in [perf_opts, prec_opts] {
        let ctx = run_code(&[0x48, 0xf7, 0xe9, 0x48, 0xf7, 0xfb, 0xc3], HostFeatures::empty(), opts, &|c| {
            c.gpr[Gpr::Rax.index()] = 0x100000003;
            c.gpr[Gpr::Rcx.index()] = 0x1000000007;
            c.gpr[Gpr::Rbx.index()] = 0x10000;
        });
        assert_eq!(ctx.gpr[Gpr::Rax.index()], 0x10000000370000);
        assert_eq!(ctx.gpr[Gpr::Rdx.index()], 0x15);

        let ctx_de = run_code(&[0xf7, 0xf9, 0xbb, 0x22, 0x00, 0x00, 0x00, 0xc3], HostFeatures::empty(), opts, &|c| {
            c.gpr[Gpr::Rax.index()] = 0x8000_0000;
            c.gpr[Gpr::Rdx.index()] = 0xffff_ffff;
            c.gpr[Gpr::Rcx.index()] = 0xffff_ffff;
            c.gpr[Gpr::Rbx.index()] = 0x11;
        });
        assert!(ctx_de.runtime.fault.is_generated());
        assert_eq!(ctx_de.runtime.fault.trap_number, 0);
        assert_eq!(ctx_de.gpr[Gpr::Rbx.index()], 0x11);
    }

    for features in [
        HostFeatures::empty(),
        HostFeatures::RPRES,
        HostFeatures::AFP,
        HostFeatures::AFP | HostFeatures::RPRES,
    ] {
        let mut dp_buf = [0_u8; 128];
        dp_buf[0..16].copy_from_slice(&[
            0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0x40, 0x00, 0x00,
            0xc0, 0x7f,
        ]);
        dp_buf[16..32].copy_from_slice(&[
            0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0x40, 0x00, 0x00,
            0x00, 0x00,
        ]);
        dp_buf[32..48].copy_from_slice(&[
            0x00, 0x00, 0x80, 0x40, 0x00, 0x00, 0xa0, 0x40, 0x00, 0x00, 0xc0, 0x40, 0x00, 0x00,
            0x80, 0x7f,
        ]);
        dp_buf[48..64].copy_from_slice(&[
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0xf8, 0x7f,
        ]);
        let dp_ptr = dp_buf.as_mut_ptr() as u64;
        run_code(
            &[
                0x0f, 0x10, 0x07, 0x66, 0x0f, 0x3a, 0x40, 0xc0, 0x7f, 0x0f, 0x11, 0x47, 0x40, 0x0f,
                0x10, 0x47, 0x10, 0x0f, 0x10, 0x4f, 0x20, 0xc4, 0xe3, 0x79, 0x40, 0xc9, 0x7f, 0xc5,
                0xf8, 0x11, 0x4f, 0x50, 0x66, 0x0f, 0x10, 0x57, 0x30, 0x66, 0x0f, 0x3a, 0x41, 0xd2,
                0x13, 0x66, 0x0f, 0x11, 0x57, 0x60, 0xc3,
            ],
            features,
            perf_opts,
            &|c| c.gpr[Gpr::Rdi.index()] = dp_ptr,
        );
        assert_eq!(&dp_buf[64..80], &[0x00, 0x00, 0x60, 0x41].repeat(4)[..]);
        assert_eq!(&dp_buf[80..96], &[0x00, 0x00, 0x00, 0x42].repeat(4)[..]);
        assert_eq!(
            &dp_buf[96..112],
            &[0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x22, 0x40].repeat(2)[..]
        );

        let mut fma_buf = [0_u8; 112];
        fma_buf[0..32].copy_from_slice(&[
            0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x80, 0x40, 0x00, 0x00,
            0xa0, 0x40, 0x00, 0x00, 0xa0, 0x40, 0x00, 0x00, 0xe0, 0x40, 0x00, 0x00, 0x30, 0x41,
            0x00, 0x00, 0x50, 0x41,
        ]);
        let fma_ptr = fma_buf.as_mut_ptr() as u64;
        run_code(
            &[
                0xc5, 0xf8, 0x10, 0x07, 0xc5, 0xf8, 0x10, 0x4f, 0x10, 0xc5, 0xf8, 0x10, 0x17, 0xc4,
                0xe2, 0x71, 0xa6, 0xc0, 0xc5, 0xf8, 0x11, 0x47, 0x40, 0xc4, 0xe2, 0x71, 0xa7, 0xd2,
                0xc5, 0xf8, 0x11, 0x57, 0x50, 0xc3,
            ],
            features,
            perf_opts,
            &|c| c.gpr[Gpr::Rdi.index()] = fma_ptr,
        );
        assert_eq!(
            &fma_buf[64..80],
            &[
                0x00, 0x00, 0x00, 0x41, 0x00, 0x00, 0xc0, 0x41, 0x00, 0x00, 0x20, 0x42, 0x00, 0x00,
                0x8c, 0x42
            ]
        );
        assert_eq!(
            &fma_buf[80..96],
            &[
                0x00, 0x00, 0x40, 0x41, 0x00, 0x00, 0x90, 0x41, 0x00, 0x00, 0x40, 0x42, 0x00, 0x00,
                0x70, 0x42
            ]
        );

        let mut nep_buf = [0_u8; 176];
        nep_buf[0..64].copy_from_slice(&[
            0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x80, 0x40, 0x00, 0x00,
            0xa0, 0x40, 0x00, 0x00, 0xa0, 0x40, 0x00, 0x00, 0xe0, 0x40, 0x00, 0x00, 0x30, 0x41,
            0x00, 0x00, 0x50, 0x41, 0x00, 0x00, 0xc8, 0x42, 0x00, 0x00, 0x48, 0x43, 0x00, 0x00,
            0x96, 0x43, 0x00, 0x00, 0xc8, 0x43, 0x00, 0x00, 0x80, 0x41, 0x00, 0x00, 0xe0, 0x40,
            0x00, 0x00, 0x30, 0x41, 0x00, 0x00, 0x50, 0x41,
        ]);
        let nep_ptr = nep_buf.as_mut_ptr() as u64;
        run_code(
            &[
                0xc5, 0xf8, 0x10, 0x4f, 0x10, 0xc5, 0xf8, 0x10, 0x57, 0x20, 0xc5, 0xf9, 0x6e, 0xc0,
                0xc4, 0xe2, 0x71, 0x99, 0xc2, 0xc5, 0xf8, 0x11, 0x47, 0x40, 0xc5, 0xf8, 0x10, 0x07,
                0xc5, 0xfa, 0x10, 0x4f, 0x30, 0xc5, 0xf2, 0x2a, 0xc1, 0xc5, 0xf8, 0x11, 0x47, 0x50,
                0xc5, 0xf8, 0x10, 0x07, 0xc5, 0xfa, 0x10, 0x4f, 0x30, 0xc5, 0xf2, 0x51, 0xc1, 0xc5,
                0xf8, 0x11, 0x47, 0x60, 0xc5, 0xf8, 0x10, 0x07, 0xc5, 0xfa, 0x10, 0x4f, 0x30, 0xc4,
                0xe3, 0x71, 0x0a, 0xc2, 0x01, 0xc5, 0xf8, 0x11, 0x47, 0x70, 0xc5, 0xf8, 0x10, 0x07,
                0xc5, 0xfa, 0x10, 0x4f, 0x30, 0xc5, 0xf2, 0x5a, 0xc1, 0xc5, 0xf8, 0x11, 0x87, 0x80,
                0x00, 0x00, 0x00, 0xc5, 0xf8, 0x10, 0x47, 0x30, 0xc5, 0xfa, 0x10, 0x4f, 0x30, 0xc5,
                0xf2, 0x51, 0xc0, 0xc5, 0xf8, 0x11, 0x87, 0x90, 0x00, 0x00, 0x00, 0xc5, 0xf8, 0x10,
                0x07, 0xc5, 0xfa, 0x10, 0x4f, 0x30, 0xc5, 0xf2, 0x53, 0xc1, 0xc5, 0xf9, 0x73, 0xd8,
                0x04, 0xc5, 0xf8, 0x11, 0x87, 0xa0, 0x00, 0x00, 0x00, 0xc3,
            ],
            features,
            perf_opts,
            &|c| {
                c.gpr[Gpr::Rdi.index()] = nep_ptr;
                c.gpr[Gpr::Rax.index()] = 0x4000_0000;
                c.gpr[Gpr::Rcx.index()] = 7;
            },
        );
        assert_eq!(
            &nep_buf[64..80],
            &[0x00, 0x00, 0x4d, 0x43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            &nep_buf[80..96],
            &[0x00, 0x00, 0xe0, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            &nep_buf[96..112],
            &[0x00, 0x00, 0x80, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            &nep_buf[112..128],
            &[0x00, 0x00, 0xc8, 0x42, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            &nep_buf[128..144],
            &[0, 0, 0, 0, 0, 0, 0x30, 0x40, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(
            &nep_buf[144..160],
            &[0x00, 0x00, 0x80, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        assert_eq!(&nep_buf[160..176], &[0_u8; 16]);

        let mut nan_buf = [0_u8; 80];
        nan_buf[0..8].copy_from_slice(&0x7ff8_0000_0000_0000_u64.to_le_bytes());
        nan_buf[8..16].copy_from_slice(&0xfff8_0000_0000_0000_u64.to_le_bytes());
        let nan_ptr = nan_buf.as_mut_ptr() as u64;
        let mut dbl_opts = perf_opts;
        dbl_opts.x87_precision = X87Precision::Double;
        run_code(
            &[
                0xd9, 0xe8, 0xdd, 0x07, 0xd9, 0xe0, 0xd9, 0xc9, 0xdd, 0xd8, 0xdd, 0x5f, 0x40, 0xd9,
                0xe8, 0xdd, 0x47, 0x08, 0xd9, 0xe1, 0xd9, 0xc9, 0xdd, 0xd8, 0xdd, 0x5f, 0x48, 0xc3,
            ],
            features,
            dbl_opts,
            &|c| c.gpr[Gpr::Rdi.index()] = nan_ptr,
        );
        assert_eq!(
            u64::from_le_bytes(nan_buf[64..72].try_into().unwrap()),
            0xfff8_0000_0000_0000
        );
        assert_eq!(
            u64::from_le_bytes(nan_buf[72..80].try_into().unwrap()),
            0x7ff8_0000_0000_0000
        );
    }

    let ctx_mul8 = run_code(
        &[
            0xf6, 0xe2, 0x72, 0x03, 0x0f, 0x92, 0xc3, 0xb8, 0xff, 0x00, 0x00, 0x00, 0x31, 0xd2,
            0xf6, 0xe2, 0x72, 0x04, 0x41, 0x83, 0xd0, 0x00, 0xc3,
        ],
        HostFeatures::empty(),
        perf_opts,
        &|c| {
            c.gpr[Gpr::Rax.index()] = 0xff;
            c.gpr[Gpr::Rdx.index()] = 0;
            c.gpr[Gpr::Rbx.index()] = 0x55;
            c.gpr[Gpr::R8.index()] = 0x55;
            c.set_rflags(0xa97);
        },
    );
    assert_eq!(ctx_mul8.gpr[Gpr::Rbx.index()], 0);
    assert_eq!(ctx_mul8.gpr[Gpr::R8.index()], 0x55);

    let ctx_rcl = run_code(
        &[
            0x01, 0xd0, 0xd3, 0xd6, 0x83, 0xd3, 0x00, 0x45, 0x01, 0xc8, 0x41, 0xd3, 0xda, 0x41,
            0x83, 0xd3, 0x00, 0xc3,
        ],
        HostFeatures::empty(),
        perf_opts,
        &|c| {
            c.gpr[Gpr::Rax.index()] = 0xffff_ffff;
            c.gpr[Gpr::Rdx.index()] = 2;
            c.gpr[Gpr::Rbx.index()] = 0x100;
            c.gpr[Gpr::Rcx.index()] = 0;
            c.gpr[Gpr::Rsi.index()] = 0x77;
            c.gpr[Gpr::R8.index()] = 0xffff_ffff;
            c.gpr[Gpr::R9.index()] = 2;
            c.gpr[Gpr::R10.index()] = 0x88;
            c.gpr[Gpr::R11.index()] = 0x200;
        },
    );
    assert_eq!(ctx_rcl.gpr[Gpr::Rbx.index()], 0x101);
    assert_eq!(ctx_rcl.gpr[Gpr::R11.index()], 0x201);

    let ctx_af = run_code(
        &[
            0xb8, 0x0f, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xd3, 0xe0, 0x9c, 0x5b, 0x83, 0xe3,
            0x10, 0xb8, 0x0f, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xd3, 0xe8, 0x9c, 0x41, 0x58,
            0x41, 0x83, 0xe0, 0x10, 0xb8, 0x0f, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x01, 0xd3, 0xf8,
            0x9c, 0x41, 0x59, 0x41, 0x83, 0xe1, 0x10, 0xc3,
        ],
        HostFeatures::empty(),
        perf_opts,
        &|c| c.gpr[Gpr::Rcx.index()] = 0,
    );
    assert_eq!(ctx_af.gpr[Gpr::Rbx.index()], 0x10);
    assert_eq!(ctx_af.gpr[Gpr::R8.index()], 0x10);
    assert_eq!(ctx_af.gpr[Gpr::R9.index()], 0x10);

    let mut x87_buf = [0_u8; 80];
    x87_buf[0..16].copy_from_slice(&[
        0x9a, 0x99, 0x99, 0x99, 0x99, 0x99, 0xb9, 0x3f, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55, 0xd5,
        0x3f,
    ]);
    let x87_ptr = x87_buf.as_mut_ptr() as u64;
    let x87_add = &[0xd9, 0x6f, 0x10, 0xdd, 0x07, 0xdc, 0x47, 0x08, 0xdb, 0x7f, 0x40, 0xc3];
    x87_buf[16..18].copy_from_slice(&0x067f_u16.to_le_bytes());
    run_code(x87_add, HostFeatures::AFP, perf_opts, &|c| {
        c.gpr[Gpr::Rdi.index()] = x87_ptr;
    });
    assert_eq!(
        &x87_buf[64..74],
        &[0x00, 0xd8, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xdd, 0xfd, 0x3f]
    );
    x87_buf[16..18].copy_from_slice(&0x007f_u16.to_le_bytes());
    x87_buf[64..74].fill(0);
    run_code(x87_add, HostFeatures::AFP, perf_opts, &|c| {
        c.gpr[Gpr::Rdi.index()] = x87_ptr;
    });
    assert_eq!(
        &x87_buf[64..74],
        &[0x00, 0x00, 0x00, 0x00, 0x00, 0xde, 0xdd, 0xdd, 0xfd, 0x3f]
    );

    // FEAT_RPRES without FEAT_AFP must still emit Newton-Raphson refinement so
    // RCPPS/RSQRTPS stay within x86's 1.5 * 2^-12 relative error bound.
    let inputs = [1.3_f32, 3.0_f32, 7.0_f32, 13.7_f32];
    let limit = 1.5_f32 / 4096.0_f32;
    // movups xmm0, [rdi]; rcpps xmm1, xmm0; rsqrtps xmm2, xmm0;
    // movups [rdi+16], xmm1; movups [rdi+32], xmm2; ret
    let rcp_code = &[
        0x0f, 0x10, 0x07, 0x0f, 0x53, 0xc8, 0x0f, 0x52, 0xd0, 0x0f, 0x11, 0x4f, 0x10, 0x0f, 0x11,
        0x57, 0x20, 0xc3,
    ];
    for features in [
        HostFeatures::empty(),
        HostFeatures::RPRES,
        HostFeatures::AFP,
        HostFeatures::AFP | HostFeatures::RPRES,
    ] {
        let mut buf = [0.0_f32; 12];
        buf[0..4].copy_from_slice(&inputs);
        let ptr = buf.as_mut_ptr() as u64;
        run_code(rcp_code, features, perf_opts, &|c| {
            c.gpr[Gpr::Rdi.index()] = ptr;
        });
        for i in 0..4 {
            let exact_rcp = 1.0_f32 / inputs[i];
            let err_rcp = (buf[4 + i] - exact_rcp).abs() / exact_rcp;
            assert!(
                err_rcp <= limit,
                "RCPPS lane {i} with {features:?}: err={err_rcp} > {limit}"
            );
            let exact_rsqrt = 1.0_f32 / inputs[i].sqrt();
            let err_rsqrt = (buf[8 + i] - exact_rsqrt).abs() / exact_rsqrt;
            assert!(
                err_rsqrt <= limit,
                "RSQRTPS lane {i} with {features:?}: err={err_rsqrt} > {limit}"
            );
        }
    }

    // Live M3 Max verification of FPCR.NEP zero-INS scalar FP upper-lane preservation.
    let scalar_ops = &[
        0xf3, 0x0f, 0x58, 0xc1, // addss xmm0, xmm1
        0xf3, 0x0f, 0x59, 0xc1, // mulss xmm0, xmm1
        0xf3, 0x0f, 0x5c, 0xc1, // subss xmm0, xmm1
        0xf3, 0x0f, 0x5d, 0xc1, // minss xmm0, xmm1
        0xf3, 0x0f, 0x5f, 0xc1, // maxss xmm0, xmm1
        0xf3, 0x0f, 0x51, 0xc0, // sqrtss xmm0, xmm0
        0xc3, // ret
    ];
    let init_scalar = |c: &mut GuestContext| {
        c.xmm[0] = [
            0x00, 0x00, 0x40, 0x40, // 3.0f
            0x01, 0x00, 0xad, 0xde, // 0xdead0001
            0x02, 0x00, 0xad, 0xde, // 0xdead0002
            0x03, 0x00, 0xad, 0xde, // 0xdead0003
        ];
        c.xmm[1] = [
            0x00, 0x00, 0x00, 0x40, // 2.0f
            0x01, 0x00, 0xef, 0xbe, // 0xbeef0001
            0x02, 0x00, 0xef, 0xbe, // 0xbeef0002
            0x03, 0x00, 0xef, 0xbe, // 0xbeef0003
        ];
    };
    let ref_scalar = run_code(scalar_ops, HostFeatures::REQUIRED, perf_opts, &init_scalar);
    let afp_scalar = run_code(
        scalar_ops,
        HostFeatures::REQUIRED | HostFeatures::AFP,
        perf_opts,
        &init_scalar,
    );
    assert_eq!(afp_scalar.xmm[0], ref_scalar.xmm[0]);
    assert_eq!(&afp_scalar.xmm[0][4..16], &ref_scalar.xmm[0][4..16]);
    assert_eq!(
        &afp_scalar.xmm[0][4..16],
        &[0x01, 0x00, 0xad, 0xde, 0x02, 0x00, 0xad, 0xde, 0x03, 0x00, 0xad, 0xde]
    );

    // Live M3 Max verification of guarded FJCVTZS (!FRINTTS && JSCVT) across 22 double edge cases.
    let cvt_bytes = &[0xf2, 0x0f, 0x2c, 0xc0, 0xc3]; // cvttsd2si eax, xmm0; ret
    let edge_cases: &[f64] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        42.0,
        -42.0,
        1.5,
        -1.5,
        2147483647.0,
        -2147483648.0,
        2147483648.0,
        -2147483649.0,
        -2147483648.5,
        4294967296.0,
        -4294967296.0,
        1e20,
        -1e20,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1e-310,
        -1e-310,
    ];
    for &val in edge_cases {
        let init_val = |c: &mut GuestContext| {
            c.xmm[0] = [0_u8; 16];
            c.xmm[0][0..8].copy_from_slice(&val.to_bits().to_le_bytes());
        };
        let ref_ctx = run_code(
            cvt_bytes,
            HostFeatures::REQUIRED | HostFeatures::FRINTTS,
            perf_opts,
            &init_val,
        );
        let jscvt_ctx = run_code(
            cvt_bytes,
            HostFeatures::REQUIRED | HostFeatures::JSCVT,
            perf_opts,
            &init_val,
        );
        assert_eq!(
            jscvt_ctx.gpr[0], ref_ctx.gpr[0],
            "FJCVTZS mismatch for {val:?}"
        );
        assert_eq!(
            jscvt_ctx.mxcsr & 0x3f,
            ref_ctx.mxcsr & 0x3f,
            "FJCVTZS MXCSR flags mismatch for {val:?}"
        );
    }

    // Live M3 Max verification of AFP+RPRES estimate MXCSR cleanliness.
    let est = &[
        0x0f, 0x53, 0xc1, // rcpps xmm0, xmm1
        0x0f, 0x52, 0xd3, // rsqrtps xmm2, xmm3
        0xf3, 0x0f, 0x53, 0xc1, // rcpss xmm0, xmm1
        0xf3, 0x0f, 0x52, 0xd3, // rsqrtss xmm2, xmm3
        0xc3,
    ];
    let est_ctx = run_code(
        est,
        HostFeatures::REQUIRED | HostFeatures::AFP | HostFeatures::RPRES,
        perf_opts,
        &|c: &mut GuestContext| {
            c.mxcsr = 0x1f80;
            let x1: [u32; 4] = [0x0000_0000, 0x8000_0000, 0xbf80_0000, 0x7f80_0001];
            let x3: [u32; 4] = [0x0000_0000, 0xbf80_0000, 0xff80_0000, 0x7f80_0001];
            for (i, w) in x1.iter().enumerate() {
                c.xmm[1][i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            for (i, w) in x3.iter().enumerate() {
                c.xmm[3][i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
        },
    );
    assert_eq!(
        est_ctx.mxcsr & 0x3f,
        0,
        "AFP+RPRES FRECPE/FRSQRTE must not raise MXCSR exception flags"
    );

    // Live M3 Max verification of FPCR.NEP upper-lane preservation for roundsd/cvtsd2ss/cvtss2sd/cvtsi2sd.
    let scalar_ops = &[
        0x66, 0x0f, 0x3a, 0x0b, 0xc1, 0x0b, // roundsd xmm0, xmm1, 0xb
        0xf2, 0x0f, 0x5a, 0xc1, // cvtsd2ss xmm0, xmm1
        0xf3, 0x0f, 0x5a, 0xd3, // cvtss2sd xmm2, xmm3
        0xf2, 0x48, 0x0f, 0x2a, 0xd0, // cvtsi2sd xmm2, rax
        0xc3,
    ];
    let nep_ctx = run_code(
        scalar_ops,
        HostFeatures::REQUIRED | HostFeatures::AFP,
        perf_opts,
        &|c: &mut GuestContext| {
            c.gpr[0] = 777;
            c.xmm[0][0..8].copy_from_slice(&1.5_f64.to_bits().to_le_bytes());
            c.xmm[0][8..16].copy_from_slice(&0xfeed_face_1234_5678_u64.to_le_bytes());
            c.xmm[1][0..8].copy_from_slice(&3.75_f64.to_bits().to_le_bytes());
            c.xmm[2][0..8].copy_from_slice(&2.25_f64.to_bits().to_le_bytes());
            c.xmm[2][8..16].copy_from_slice(&0xdead_beef_cafe_babe_u64.to_le_bytes());
            c.xmm[3][0..4].copy_from_slice(&4.5_f32.to_bits().to_le_bytes());
        },
    );
    assert_eq!(
        u64::from_le_bytes(nep_ctx.xmm[0][8..16].try_into().unwrap_or([0; 8])),
        0xfeed_face_1234_5678_u64,
        "roundsd+cvtsd2ss must preserve xmm0[127:64]"
    );
    assert_eq!(
        u64::from_le_bytes(nep_ctx.xmm[2][8..16].try_into().unwrap_or([0; 8])),
        0xdead_beef_cafe_babe_u64,
        "cvtss2sd+cvtsi2sd must preserve xmm2[127:64]"
    );
    assert_eq!(
        f64::from_bits(u64::from_le_bytes(
            nep_ctx.xmm[2][0..8].try_into().unwrap_or([0; 8])
        )),
        777.0_f64
    );

    // Live M3 Max verification of all 8 SSE CMPSD predicates (0..8) with scalar NEON fcm*:
    // verify exact lane-0 mask, upper-lane preservation, MXCSR.IE, and preserved CF across CMPSD.
    let pairs: &[(u64, u64)] = &[
        (1.0_f64.to_bits(), 2.0_f64.to_bits()),
        (2.0_f64.to_bits(), 1.0_f64.to_bits()),
        (1.5_f64.to_bits(), 1.5_f64.to_bits()),
        (0.0_f64.to_bits(), (-0.0_f64).to_bits()),
        (0x7ff8_0000_0000_0001_u64, 1.0_f64.to_bits()), // qNaN, 1.0
        (0x7ff0_0000_0000_0001_u64, 1.0_f64.to_bits()), // sNaN, 1.0
    ];
    for imm in 0_u8..8 {
        // stc; cmpsd xmm0, xmm1, imm; setc al; ret
        let code = [0xf9, 0xf2, 0x0f, 0xc2, 0xc1, imm, 0x0f, 0x92, 0xc0, 0xc3];
        for &(a_bits, b_bits) in pairs {
            let a = f64::from_bits(a_bits);
            let b = f64::from_bits(b_bits);
            let a_nan = a.is_nan();
            let b_nan = b.is_nan();
            let any_nan = a_nan || b_nan;
            let any_snan = (a_nan && (a_bits & (1_u64 << 51)) == 0)
                || (b_nan && (b_bits & (1_u64 << 51)) == 0);
            let expected_true = match imm {
                0 => !any_nan && a == b,
                1 => !any_nan && a < b,
                2 => !any_nan && a <= b,
                3 => any_nan,
                4 => any_nan || a != b,
                5 => any_nan || !(a < b),
                6 => any_nan || !(a <= b),
                7 => !any_nan,
                _ => unreachable!(),
            };
            let signaling = matches!(imm, 1 | 2 | 5 | 6);
            let expected_ie = u32::from(any_snan || (signaling && any_nan));
            let ctx = run_code(
                &code,
                HostFeatures::REQUIRED | HostFeatures::AFP | HostFeatures::FLAGM,
                perf_opts,
                &|c: &mut GuestContext| {
                    c.mxcsr = 0x1f80;
                    c.xmm[0][0..8].copy_from_slice(&a_bits.to_le_bytes());
                    c.xmm[0][8..16].copy_from_slice(&0xfeed_face_1234_5678_u64.to_le_bytes());
                    c.xmm[1][0..8].copy_from_slice(&b_bits.to_le_bytes());
                    c.xmm[1][8..16].copy_from_slice(&0x7ff0_0000_0000_0001_u64.to_le_bytes());
                },
            );
            let got_lo = u64::from_le_bytes(ctx.xmm[0][0..8].try_into().unwrap_or([0; 8]));
            let got_hi = u64::from_le_bytes(ctx.xmm[0][8..16].try_into().unwrap_or([0; 8]));
            assert_eq!(
                got_lo,
                if expected_true { u64::MAX } else { 0 },
                "CMPSD imm={imm} mask mismatch for ({a_bits:#x}, {b_bits:#x})"
            );
            assert_eq!(got_hi, 0xfeed_face_1234_5678_u64, "CMPSD upper lane clobbered");
            assert_eq!(
                ctx.mxcsr & 1,
                expected_ie,
                "CMPSD imm={imm} MXCSR.IE mismatch for ({a_bits:#x}, {b_bits:#x})"
            );
            assert_eq!(ctx.gpr[0] & 0xff, 1, "CMPSD imm={imm} must preserve CF");
        }
    }
}

#[test]
fn oryon_nep_renames_only_conflicting_scalar_destinations() {
    let base = HostFeatures::REQUIRED | HostFeatures::AVX | HostFeatures::FMA3;
    let afp = base | HostFeatures::AFP;
    let tuning = HostFeatures::AVOID_NEP_FALSE_DEP;
    let compile = |bytes: &[u8], features| {
        compile_with(
            bytes,
            CompileRequest::new(0x1000),
            features,
            TranslationOptions::default(),
        )
        .code_words()
        .to_vec()
    };
    let [dst, lhs, rhs, ..] = JIT_ABI.guest.vectors.map(u32::from);
    let tmp = JIT_ABI.codegen.scratch_vectors.trailing_zeros();
    let mov = |to, from| enc::orr_vec(1, to, from, from);
    let check = |bytes: &[u8], original: u32, replacement: &[u32]| {
        let mut expected = compile(bytes, afp);
        let index = expected
            .iter()
            .position(|&word| word == original)
            .unwrap_or_else(|| panic!("missing {original:08x} for {bytes:02x?}"));
        expected.splice(index..=index, replacement.iter().copied());
        assert_eq!(compile(bytes, afp | tuning), expected, "{bytes:02x?}");
        assert_eq!(compile(bytes, base | tuning), compile(bytes, base));
    };
    for (opcode, encode) in [
        (0x58, enc::fadd_scalar as fn(u32, u32, u32, u32) -> u32),
        (0x59, enc::fmul_scalar),
        (0x5c, enc::fsub_scalar),
        (0x5d, enc::fmin_scalar),
        (0x5e, enc::fdiv_scalar),
        (0x5f, enc::fmax_scalar),
    ] {
        for (prefix, size) in [(0xf2, 0), (0xf3, 1)] {
            check(
                &[0xc5, prefix, opcode, 0xc0, 0xc3],
                encode(size, dst, lhs, dst),
                &[mov(tmp, lhs), encode(size, tmp, tmp, dst), mov(dst, tmp)],
            );
            check(
                &[0xc5, prefix, opcode, 0xc2, 0xc3],
                encode(size, dst, lhs, rhs),
                &[mov(dst, lhs), encode(size, dst, dst, rhs)],
            );
            check(
                &[0xc5, prefix, opcode, 0xca, 0xc3],
                encode(size, lhs, lhs, rhs),
                &[encode(size, lhs, lhs, rhs)],
            );
        }
    }
    check(
        &[0xc5, 0xf2, 0x5e, 0xc0, 0x66, 0x0f, 0xef, 0xc0, 0xc3],
        enc::fdiv_scalar(0, tmp, lhs, dst),
        &[mov(tmp, lhs), enc::fdiv_scalar(0, tmp, tmp, dst)],
    );
    check(
        &[0xc4, 0xe2, 0x71, 0x99, 0xc2, 0xc3],
        enc::fmadd_scalar(0, tmp, dst, rhs, lhs),
        &[mov(tmp, lhs), enc::fmadd_scalar(0, tmp, dst, rhs, tmp)],
    );
    for (bytes, op, width) in [
        (
            &[0xc5, 0xf2, 0x51, 0xc0, 0xc3][..],
            enc::fsqrt_scalar(0, tmp, dst),
            4,
        ),
        (
            &[0xc5, 0xf2, 0x5a, 0xc0, 0xc3],
            enc::fcvt_scalar(0, 1, tmp, dst),
            8,
        ),
        (
            &[0xc4, 0xe3, 0x71, 0x0b, 0xc0, 0x0b, 0xc3],
            enc::frintz_scalar(1, tmp, dst),
            8,
        ),
    ] {
        let before = [op, mov(dst, lhs), enc::ins_elem(width, 0, dst, tmp)];
        let after = [mov(tmp, lhs), op, mov(dst, tmp)];
        assert!(compile(bytes, afp).windows(3).any(|w| w == before));
        assert!(compile(bytes, afp | tuning).windows(3).any(|w| w == after));
    }
    for bytes in [
        &[0xc5, 0xf3, 0x2a, 0xc0, 0xc3],
        &[0xc5, 0xf2, 0x51, 0xc2, 0xc3],
        &[0xc5, 0xf8, 0x58, 0xc1, 0xc3],
    ] {
        assert_eq!(compile(bytes, afp | tuning), compile(bytes, afp));
    }
}

#[cfg(all(
    target_arch = "aarch64",
    not(feature = "arm64ec-abi-test"),
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
#[test]
fn oryon_nep_native_execution_preserves_values_upper_lanes_and_exceptions() {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        const HWCAP2_AFP: u64 = 1 << 20;
        if unsafe { libc::getauxval(libc::AT_HWCAP2) } & HWCAP2_AFP == 0 {
            return;
        }
    }
    let afp = HostFeatures::REQUIRED | HostFeatures::AFP | HostFeatures::AVX | HostFeatures::FMA3;
    let run = |bytes: &[u8], features, input: u64| {
        let output = compile_with(
            bytes,
            CompileRequest::new(0x1000).with_single_instruction(),
            features,
            TranslationOptions::default(),
        );
        let mut ctx = GuestContext::default();
        ctx.set_mxcsr(0x1f80);
        ctx.gpr[0] = 777;
        ctx.xmm[0] = [0x55; 16];
        ctx.xmm[0][..8].copy_from_slice(&input.to_le_bytes());
        ctx.xmm[1] = [0xa5; 16];
        ctx.xmm[1][..8].copy_from_slice(&0x4028_0000_4140_0000_u64.to_le_bytes());
        ctx.xmm[2] = [0x33; 16];
        ctx.xmm[2][..8].copy_from_slice(&0x4000_0000_4000_0000_u64.to_le_bytes());
        execute_block_with_features(&output, &mut ctx, features);
        assert_eq!(
            ctx.runtime.exit.exit_tag(),
            Some(runtime::execution::ExitTag::Fallthrough)
        );
        (ctx.xmm, ctx.mxcsr)
    };
    let (xmm, mxcsr) = run(
        &[0xc5, 0xf2, 0x5e, 0xc0],
        afp | HostFeatures::AVOID_NEP_FALSE_DEP,
        0x4010_0000_4080_0000,
    );
    assert_eq!(xmm[0][..4], 3.0_f32.to_le_bytes());
    assert_eq!(xmm[0][4..], xmm[1][4..]);
    assert_eq!(mxcsr, 0x1f80);
    let check = |bytes: &[u8], features, input| {
        let expected = run(bytes, features, input);
        assert_eq!(
            run(bytes, features | HostFeatures::AVOID_NEP_FALSE_DEP, input),
            expected,
            "{bytes:02x?} {input:016x}"
        );
    };
    for input in [0x4010_0000_4080_0000, 0, 0x7ff0_0000_7f80_0001] {
        for prefix in [0xf2, 0xf3] {
            for opcode in [0x58, 0x59, 0x5c, 0x5d, 0x5e, 0x5f, 0x51, 0x5a, 0x2a] {
                check(&[0xc5, prefix, opcode, 0xc0], afp, input);
                check(&[0xc5, prefix, opcode, 0xc2], afp, input);
            }
        }
        for opcode in [0x52, 0x53] {
            check(&[0xc5, 0xf2, opcode, 0xc0], afp, input);
            check(
                &[0xc5, 0xf2, opcode, 0xc0],
                afp | HostFeatures::RPRES,
                input,
            );
        }
        for opcode in [0x0a, 0x0b] {
            check(&[0xc4, 0xe3, 0x71, opcode, 0xc0, 0], afp, input);
        }
        for opcode in [0x99, 0xa9, 0xb9] {
            check(&[0xc4, 0xe2, 0x71, opcode, 0xc2], afp, input);
        }
    }
}

#[test]
fn apple_silicon_fpcr_nep_eliminates_ins_and_preserves_upper_lanes() {
    let bytes = &[
        0xf3, 0x0f, 0x58, 0xc1, // addss xmm0, xmm1
        0xf3, 0x0f, 0x59, 0xc1, // mulss xmm0, xmm1
        0xf3, 0x0f, 0x5c, 0xc1, // subss xmm0, xmm1
        0xf3, 0x0f, 0x5d, 0xc1, // minss xmm0, xmm1
        0xf3, 0x0f, 0x5f, 0xc1, // maxss xmm0, xmm1
        0xf3, 0x0f, 0x51, 0xc0, // sqrtss xmm0, xmm0
        0xc3, // ret
    ];
    let opts = TranslationOptions::default();
    let without_afp = compile_with(bytes, CompileRequest::new(0x1000), HostFeatures::REQUIRED, opts);
    let with_afp = compile_with(
        bytes,
        CompileRequest::new(0x1000),
        HostFeatures::REQUIRED | HostFeatures::AFP,
        opts,
    );
    let count_ins = |code: &[u32]| {
        code.iter()
            .filter(|&&w| (w & 0xFFE0_FC00) == 0x6E00_0400)
            .count()
    };
    let ins_base = count_ins(without_afp.code_words());
    let ins_afp = count_ins(with_afp.code_words());
    assert!(ins_base >= 6, "expected INS without AFP, got {ins_base}");
    assert_eq!(ins_afp, 0, "expected 0 INS under FPCR.NEP, got {ins_afp}");
    assert!(
        with_afp.code_words().len() < without_afp.code_words().len(),
        "expected smaller code under FPCR.NEP: {} vs {}",
        with_afp.code_words().len(),
        without_afp.code_words().len()
    );
}

#[test]
fn serialize_emits_dsb_ish_then_isb_in_both_tso_modes() {
    for mode in [GuestMode::X86, GuestMode::X86_64] {
        let request = CompileRequest::new(0x1000).with_guest_mode(mode);
        for (features, lfence) in [
            (HostFeatures::REQUIRED, enc::dmb(0x9)),
            (
                HostFeatures::REQUIRED | HostFeatures::HARDWARE_TSO,
                enc::isb(),
            ),
        ] {
            let output = compile_with(
                &[0x0f, 0xae, 0xe8, 0x0f, 0x01, 0xe8, 0x89, 0xc3],
                request,
                features,
                TranslationOptions::default()
                    .with_hardware_tso_enabled(features.contains(HostFeatures::HARDWARE_TSO)),
            );
            assert_eq!(output.instruction_count(), 3);
            assert_eq!(output.guest_end(), 0x1008);
            assert!(
                output
                    .code_words()
                    .windows(3)
                    .any(|w| w == [lfence, enc::dsb(0xb), enc::isb()])
            );
        }
    }
}

#[test]
fn reserved_group_7_encodings_raise_invalid_opcode() {
    let backend = Aarch64Backend::new(
        HostFeatures::empty(),
        TranslationOptions::default(),
        runtime::platform::native_platform(),
    );
    for mode in [GuestMode::X86, GuestMode::X86_64] {
        let request = CompileRequest::new(0x1000).with_guest_mode(mode);
        for modrm in 0xe9..=0xed {
            let code = Code {
                rip: 0x1000,
                bytes: &[0x0f, 0x01, modrm],
            };
            assert!(
                matches!(
                    backend.compiler().compile(request, &code),
                    Err(crate::BackendError::InvalidOpcode { rip: 0x1000 })
                ),
                "{mode:?} {modrm:02x}"
            );
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
#[test]
fn serialize_advances_rip_and_preserves_registers_and_flags() {
    for mode in [GuestMode::X86, GuestMode::X86_64] {
        let request = CompileRequest::new(0x1000)
            .with_guest_mode(mode)
            .with_single_instruction();
        let output = compile_request(&[0x0f, 0x01, 0xe8], request);
        let mut context = GuestContext::default();
        context.gpr[0] = 0x1234_5678;
        context.set_rflags(0xad7);
        let registers = context.gpr;
        execute_block(&output, &mut context);
        assert_eq!(
            context.runtime.exit.exit_tag(),
            Some(runtime::execution::ExitTag::Fallthrough)
        );
        assert_eq!(context.runtime.exit.rip, 0x1003);
        assert_eq!(context.gpr, registers);
        assert_eq!(context.reconstruct_rflags(), 0xad7);
    }
}

#[test]
fn apple_silicon_hardware_tso_fences_and_jscvt_codegen() {
    // lfence; sfence; mfence; ret
    let fences = &[0x0f, 0xae, 0xe8, 0x0f, 0xae, 0xf8, 0x0f, 0xae, 0xf0, 0xc3];
    let sw_opts = TranslationOptions {
        use_hardware_tso: false,
        ..TranslationOptions::default()
    };
    let hw_opts = TranslationOptions {
        use_hardware_tso: true,
        ..TranslationOptions::default()
    };
    let sw = compile_with(fences, CompileRequest::new(0x1000), HostFeatures::REQUIRED, sw_opts);
    let hw = compile_with(
        fences,
        CompileRequest::new(0x1000),
        HostFeatures::REQUIRED | HostFeatures::HARDWARE_TSO,
        hw_opts,
    );
    const DMB_ISHLD: u32 = 0xD503_39BF;
    const DMB_ISHST: u32 = 0xD503_3ABF;
    const DMB_ISH: u32 = 0xD503_3BBF;
    const ISB: u32 = 0xD503_3FDF;
    assert!(sw.code_words().contains(&DMB_ISHLD));
    assert!(sw.code_words().contains(&DMB_ISHST));
    assert!(sw.code_words().contains(&DMB_ISH));
    assert!(
        !hw.code_words().contains(&DMB_ISHLD),
        "LFENCE under hardware TSO should use ISB"
    );
    assert!(
        hw.code_words().contains(&ISB),
        "LFENCE under hardware TSO must emit ISB"
    );
    assert!(
        hw.code_words().contains(&DMB_ISHST),
        "SFENCE must keep DMB ISHST for STNP"
    );
    assert!(
        hw.code_words().contains(&DMB_ISH),
        "MFENCE must keep DMB ISH"
    );

    // cvttsd2si eax, xmm0; ret
    let cvt = &[0xf2, 0x0f, 0x2c, 0xc0, 0xc3];
    let jscvt_out = compile_with(
        cvt,
        CompileRequest::new(0x1000),
        HostFeatures::REQUIRED | HostFeatures::JSCVT,
        sw_opts,
    );
    assert!(
        jscvt_out
            .code_words()
            .iter()
            .any(|&w| (w & 0xFFFF_FC00) == 0x1E7E_0000),
        "expected guarded FJCVTZS when JSCVT=1 and FRINTTS=0"
    );

    // Verify M1/M2 APPLE_AFPCR encoding in RuntimeStubs and LDMXCSR
    let stubs = crate::compile::abi::RuntimeStubs::new(
        HostFeatures::REQUIRED | HostFeatures::APPLE_AFPCR,
    );
    assert!(
        stubs
            .words()
            .iter()
            .any(|&w| (w & 0xFFFF_FFE0) == 0xD51E_F2A0),
        "expected MSR S3_6_c15_c2_5 in RuntimeStubs when APPLE_AFPCR=1"
    );
    assert_eq!(aarch64_asm::enc::xaflag(), 0xD500_403F);
    assert_eq!(aarch64_asm::enc::fjcvtzs(0, 1), 0x1E7E_0020);
}

#[test]
fn apple_silicon_afp_rpres_elides_fpsr_guard_and_nep_round_cvt() {
    // rcpps xmm0, xmm1; rsqrtps xmm2, xmm3; rcpss xmm0, xmm1; rsqrtss xmm2, xmm3; ret
    let est = &[
        0x0f, 0x53, 0xc1, // rcpps xmm0, xmm1
        0x0f, 0x52, 0xd3, // rsqrtps xmm2, xmm3
        0xf3, 0x0f, 0x53, 0xc1, // rcpss xmm0, xmm1
        0xf3, 0x0f, 0x52, 0xd3, // rsqrtss xmm2, xmm3
        0xc3,
    ];
    let opts = TranslationOptions::default();
    let rpres_only = compile_with(
        est,
        CompileRequest::new(0x1000),
        HostFeatures::REQUIRED | HostFeatures::RPRES,
        opts,
    );
    let afp_rpres = compile_with(
        est,
        CompileRequest::new(0x1000),
        HostFeatures::REQUIRED | HostFeatures::AFP | HostFeatures::RPRES,
        opts,
    );
    let count_fpsr_sysreg = |code: &[u32]| {
        code.iter()
            .filter(|&&w| (w & 0xFFDF_FFE0) == 0xD51B_4420) // MRS/MSR FPSR
            .count()
    };
    assert!(
        count_fpsr_sysreg(rpres_only.code_words()) >= 8,
        "without AFP, estimates must save/restore FPSR"
    );
    assert_eq!(
        count_fpsr_sysreg(afp_rpres.code_words()),
        0,
        "with AFP+RPRES, FRECPE/FRSQRTE must not emit MRS/MSR FPSR"
    );

    // roundsd xmm0, xmm1, 0xb; cvtsd2ss xmm0, xmm1; cvtss2sd xmm2, xmm3; cvtsi2sd xmm2, rax; ret
    let scalar_ops = &[
        0x66, 0x0f, 0x3a, 0x0b, 0xc1, 0x0b, // roundsd xmm0, xmm1, 0xb
        0xf2, 0x0f, 0x5a, 0xc1, // cvtsd2ss xmm0, xmm1
        0xf3, 0x0f, 0x5a, 0xd3, // cvtss2sd xmm2, xmm3
        0xf2, 0x48, 0x0f, 0x2a, 0xd0, // cvtsi2sd xmm2, rax
        0xc3,
    ];
    let base = compile_with(scalar_ops, CompileRequest::new(0x1000), HostFeatures::REQUIRED, opts);
    let afp = compile_with(
        scalar_ops,
        CompileRequest::new(0x1000),
        HostFeatures::REQUIRED | HostFeatures::AFP,
        opts,
    );
    let count_ins = |code: &[u32]| {
        code.iter()
            .filter(|&&w| (w & 0xFFE0_FC00) == 0x6E00_0400)
            .count()
    };
    assert!(count_ins(base.code_words()) >= 4);
    assert_eq!(
        count_ins(afp.code_words()),
        0,
        "expected 0 INS for roundsd/cvtsd2ss/cvtss2sd/cvtsi2sd under FPCR.NEP"
    );

    // Verify CMPLTSD/CMPLTSS/CMPEQSD do not clobber NZCV (zero MRS/MSR NZCV around live flags).
    let cmp_with_live_flags = &[
        0x48, 0x01, 0xd8, // add rax, rbx (live NZCV across cmpltsd/cmpltss)
        0xf2, 0x0f, 0xc2, 0xc1, 0x01, // cmpltsd xmm0, xmm1
        0xf3, 0x0f, 0xc2, 0xd3, 0x01, // cmpltss xmm2, xmm3
        0xf2, 0x0f, 0xc2, 0xc1, 0x00, // cmpeqsd xmm0, xmm1
        0x0f, 0x92, 0xc0, // setc al
        0xc3,
    ];
    let cmp_out = compile_with(
        cmp_with_live_flags,
        CompileRequest::new(0x1000),
        HostFeatures::REQUIRED | HostFeatures::AFP | HostFeatures::FLAGM,
        opts,
    );
    let nzcv_sysregs = cmp_out
        .code_words()
        .iter()
        .filter(|&&w| (w & 0xFFDF_FFE0) == 0xD51B_4200) // MRS/MSR NZCV
        .count();
    assert_eq!(
        nzcv_sysregs, 0,
        "scalar FP mask compare must not emit MRS/MSR NZCV"
    );
}
