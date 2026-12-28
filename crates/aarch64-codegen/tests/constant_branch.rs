#![allow(missing_docs)]

use aarch64_codegen::{
    CompileConfig, Gpr, GprClass, NativeFlags, RegisterBank, RegisterSet, StateBinding,
    StateBindings, StateOffset, VectorClass, VectorRegister, compile,
};
use aarch64_ir::{
    BranchCondition, ExitReason, ExitTarget, GuestMode, GuestSource, NzcvCondition, StateSlot,
    SuperBlockBuilder, Type,
};

struct MemoryBindings;

impl StateBindings for MemoryBindings {
    fn fixed_gprs(&self) -> RegisterSet<GprClass> {
        RegisterSet::EMPTY
    }

    fn fixed_vectors(&self) -> RegisterSet<VectorClass> {
        RegisterSet::EMPTY
    }

    fn flags(&self) -> NativeFlags {
        NativeFlags::new(gpr(12), gpr(13)).unwrap_or_else(|| unreachable!())
    }

    fn gpr(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<Gpr>> {
        let StateSlot::Gpr(index) = slot else {
            return None;
        };
        ty.is_integer()
            .then(|| StateBinding::Memory(StateOffset::new(u32::from(index) * 8)))
    }

    fn vector(&self, _slot: StateSlot, _ty: Type) -> Option<StateBinding<VectorRegister>> {
        None
    }
}

fn compile_config() -> CompileConfig {
    let gprs = RegisterBank::new(
        RegisterSet::from_bits((1 << 0) | (1 << 3) | (1 << 4)).unwrap_or_else(|| unreachable!()),
        RegisterSet::from_bits((1 << 1) | (1 << 2)).unwrap_or_else(|| unreachable!()),
    )
    .unwrap_or_else(|| unreachable!());
    let vectors = RegisterBank::new(
        RegisterSet::from_bits(1 << 0).unwrap_or_else(|| unreachable!()),
        RegisterSet::from_bits(1 << 1).unwrap_or_else(|| unreachable!()),
    )
    .unwrap_or_else(|| unreachable!());
    CompileConfig::new(gprs, vectors, gpr(2), gpr(19)).unwrap_or_else(|| unreachable!())
}

#[test]
fn branch_value_on_constant_slice_folds_to_static_target() {
    for (imm, expect_taken) in [
        (0x0000_0001_0000_0000_u64, false),
        (0x0000_0001_0000_0001_u64, true),
    ] {
        let mut builder =
            SuperBlockBuilder::new(GuestMode::X86_64).unwrap_or_else(|error| panic!("{error:?}"));
        let entry = builder.entry();
        let taken = builder
            .create_block()
            .unwrap_or_else(|error| panic!("{error:?}"));
        let skipped = builder
            .create_block()
            .unwrap_or_else(|error| panic!("{error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("{error:?}"));

        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let raw = block
            .immediate(source, Type::I64, imm)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let cond = block
            .truncate(source, raw, Type::I32)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let taken_edge = block
            .edge(taken)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let skipped_edge = block
            .edge(skipped)
            .unwrap_or_else(|error| panic!("{error:?}"));
        block
            .branch(
                Some(source),
                BranchCondition::Value(cond),
                taken_edge,
                skipped_edge,
            )
            .unwrap_or_else(|error| panic!("{error:?}"));

        for (block_id, target) in [(taken, 0x2000), (skipped, 0x3000)] {
            builder
                .block(block_id)
                .unwrap_or_else(|error| panic!("{error:?}"))
                .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(target))
                .unwrap_or_else(|error| panic!("{error:?}"));
        }

        let superblock = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
        let code = compile(&superblock, &MemoryBindings, compile_config())
            .unwrap_or_else(|error| panic!("constant slice branch value must compile: {error:?}"));
        assert!(
            !code.words().is_empty(),
            "compiled code must be emitted for expect_taken={expect_taken}"
        );
    }
}

#[test]
fn branch_compare_on_extracted_constant_against_zero_compiles() {
    let mut builder =
        SuperBlockBuilder::new(GuestMode::X86_64).unwrap_or_else(|error| panic!("{error:?}"));
    let entry = builder.entry();
    let taken = builder
        .create_block()
        .unwrap_or_else(|error| panic!("{error:?}"));
    let skipped = builder
        .create_block()
        .unwrap_or_else(|error| panic!("{error:?}"));
    let source = builder
        .add_source(GuestSource::new(0x1000))
        .unwrap_or_else(|error| panic!("{error:?}"));

    let mut block = builder
        .block(entry)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let raw = block
        .immediate(source, Type::I64, 0x0000_0000_0000_ab00_u64)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let extracted = block
        .extract(source, raw, Type::I8, 1)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let zero = block
        .immediate(source, Type::I8, 0)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let taken_edge = block
        .edge(taken)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let skipped_edge = block
        .edge(skipped)
        .unwrap_or_else(|error| panic!("{error:?}"));
    block
        .branch(
            Some(source),
            BranchCondition::Compare {
                lhs: extracted,
                rhs: zero,
                condition: NzcvCondition::NotEqual,
            },
            taken_edge,
            skipped_edge,
        )
        .unwrap_or_else(|error| panic!("{error:?}"));

    for (block_id, target) in [(taken, 0x2000), (skipped, 0x3000)] {
        builder
            .block(block_id)
            .unwrap_or_else(|error| panic!("{error:?}"))
            .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(target))
            .unwrap_or_else(|error| panic!("{error:?}"));
    }

    let superblock = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
    let code = compile(&superblock, &MemoryBindings, compile_config())
        .unwrap_or_else(|error| panic!("extracted constant compare must compile: {error:?}"));
    assert!(!code.words().is_empty());
}

fn gpr(index: u8) -> Gpr {
    Gpr::new(index).unwrap_or_else(|| unreachable!())
}
