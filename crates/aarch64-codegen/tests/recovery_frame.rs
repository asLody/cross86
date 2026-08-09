#![allow(missing_docs)]

use aarch64_codegen::{
    CompileConfig, Gpr, GprClass, NativeFlags, RegisterBank, RegisterSet, StateBinding,
    StateBindings, StateOffset, VectorClass, VectorRegister, compile,
};
use aarch64_ir::{
    AccessSize, Alignment, ExitReason, ExitTarget, FaultMode, GuestMode, GuestSource, MemoryAccess,
    MemoryOffset, MemoryOperand, MemoryOrder, RecoveryFlags, RecoveryValue, RestartMode, StateSlot,
    SuperBlockBuilder, Type, optimize,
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
            .then(|| StateBinding::Memory(StateOffset::new(u32::from(index).saturating_mul(8))))
    }

    fn vector(&self, _slot: StateSlot, _ty: Type) -> Option<StateBinding<VectorRegister>> {
        None
    }
}

#[test]
fn spill_frame_is_known_before_exit_patchpoints_are_emitted() {
    let mut builder =
        SuperBlockBuilder::new(GuestMode::X86_64).unwrap_or_else(|error| panic!("{error:?}"));
    let entry = builder.entry();
    let source = builder
        .add_source(GuestSource::new(0x1000))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let mut block = builder
        .block(entry)
        .unwrap_or_else(|error| panic!("{error:?}"));

    let mut values = Vec::with_capacity(16);
    for index in 0..16 {
        values.push(
            block
                .read_state(source, Type::I64, StateSlot::Gpr(index))
                .unwrap_or_else(|error| panic!("{error:?}")),
        );
    }
    let address = block
        .add(source, values[0], values[1], Type::I64)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let access = MemoryAccess::temporal(
        AccessSize::Qword,
        Alignment::Unknown,
        MemoryOrder::Relaxed,
        FaultMode::Guest,
        RestartMode::Source,
    )
    .unwrap_or_else(|error| panic!("{error:?}"));
    let access = block
        .add_memory(access)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let operand = MemoryOperand::new(access, MemoryOffset::Base);
    block
        .set_statepoint(
            source,
            RecoveryFlags::Native {
                carry_inverted: false,
            },
            values
                .iter()
                .copied()
                .enumerate()
                .map(|(index, value)| RecoveryValue::new(StateSlot::Gpr(index as u8), value)),
        )
        .unwrap_or_else(|error| panic!("{error:?}"));
    block
        .load_mem(source, address, address, Type::I64, operand)
        .unwrap_or_else(|error| panic!("{error:?}"));
    block.clear_statepoint();
    block
        .exit(
            Some(source),
            ExitReason::Indirect,
            ExitTarget::Value(values[2]),
        )
        .unwrap_or_else(|error| panic!("{error:?}"));

    let mut superblock = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
    optimize(&mut superblock);
    let code = compile(
        &superblock,
        &MemoryBindings,
        config()
            .with_prologue_words(prologue_words)
            .with_indirect_exit_patch_words(2),
    )
    .unwrap_or_else(|error| panic!("{error:?}"));

    assert!(code.spill_bytes() != 0);
    assert_eq!(code.exits()[0].patch_words(), 4);
}

#[test]
fn recovery_aliases_read_the_original_guest_register() {
    let mut builder =
        SuperBlockBuilder::new(GuestMode::X86_64).unwrap_or_else(|error| panic!("{error:?}"));
    let entry = builder.entry();
    let source = builder
        .add_source(GuestSource::new(0x2000))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let mut block = builder
        .block(entry)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let address = block
        .read_state(source, Type::I64, StateSlot::Gpr(2))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let access = MemoryAccess::temporal(
        AccessSize::Qword,
        Alignment::Unknown,
        MemoryOrder::Relaxed,
        FaultMode::Guest,
        RestartMode::Source,
    )
    .unwrap_or_else(|error| panic!("{error:?}"));
    let access = block
        .add_memory(access)
        .unwrap_or_else(|error| panic!("{error:?}"));
    block
        .set_statepoint(
            source,
            RecoveryFlags::Native {
                carry_inverted: false,
            },
            [RecoveryValue::from_state(
                StateSlot::Gpr(0),
                StateSlot::Gpr(1),
            )],
        )
        .unwrap_or_else(|error| panic!("{error:?}"));
    block
        .load_mem(
            source,
            address,
            address,
            Type::I64,
            MemoryOperand::new(access, MemoryOffset::Base),
        )
        .unwrap_or_else(|error| panic!("{error:?}"));
    block.clear_statepoint();
    block
        .exit(
            Some(source),
            ExitReason::Indirect,
            ExitTarget::Value(address),
        )
        .unwrap_or_else(|error| panic!("{error:?}"));

    let mut superblock = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
    optimize(&mut superblock);
    let code =
        compile(&superblock, &MemoryBindings, config()).unwrap_or_else(|error| panic!("{error:?}"));

    assert_eq!(code.recovery_values().len(), 1);
    assert_eq!(code.recovery_values()[0].value().as_guest_gpr(), Some(1));
}

fn config() -> CompileConfig {
    let gprs = RegisterBank::new(
        RegisterSet::from_bits(0xff).unwrap_or_else(|| unreachable!()),
        RegisterSet::from_bits(0xf00).unwrap_or_else(|| unreachable!()),
    )
    .unwrap_or_else(|| unreachable!());
    let vectors = RegisterBank::new(
        RegisterSet::from_bits(0xff).unwrap_or_else(|| unreachable!()),
        RegisterSet::from_bits(0xf00).unwrap_or_else(|| unreachable!()),
    )
    .unwrap_or_else(|| unreachable!());
    CompileConfig::new(gprs, vectors, gpr(8), gpr(19)).unwrap_or_else(|| unreachable!())
}

fn prologue_words(spill_bytes: u32) -> Option<usize> {
    Some(if spill_bytes == 0 { 1 } else { 3 })
}

fn gpr(index: u8) -> Gpr {
    Gpr::new(index).unwrap_or_else(|| unreachable!())
}
