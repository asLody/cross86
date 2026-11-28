#![allow(missing_docs)]

use aarch64_codegen::{
    CompileConfig, Gpr, GprClass, NativeFlags, RegisterBank, RegisterSet, StateBinding,
    StateBindings, StateOffset, VectorClass, VectorRegister, compile,
};
use aarch64_ir::{
    AccessSize, Alignment, ExitReason, ExitTarget, FaultMode, FlagRecovery, GuestMode, GuestSource,
    MemoryAccess, MemoryOffset, MemoryOperand, MemoryOrder, PackedStringControl, RecoveryFlags,
    RecoveryValue, RestartMode, StateSlot, StringCompareAccess, StringCompareOperands,
    StringLoadOperands, StringRepeat, SuperBlockBuilder, Type, optimize,
};

struct MemoryBindings;

#[test]
fn inline_branch_exits_restore_carry() {
    use aarch64_codegen::Aarch64Features;
    use aarch64_ir::{BranchCondition, BranchTarget, NzcvCondition};

    for variant in 0..5 {
        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64).unwrap();
        let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
        let mut block = builder.block(builder.entry()).unwrap();
        let lhs = block.immediate(source, Type::I32, 0).unwrap();
        let rhs = block.immediate(source, Type::I32, 1).unwrap();
        block.carry_invert(source).unwrap();
        let condition = match variant {
            0 | 1 => BranchCondition::Constant(variant == 1),
            2 | 3 => BranchCondition::Compare {
                lhs,
                rhs,
                condition: if variant == 2 {
                    NzcvCondition::Equal
                } else {
                    NzcvCondition::NotEqual
                },
            },
            _ => BranchCondition::Nzcv(NzcvCondition::Equal),
        };
        block
            .branch_targets(
                Some(source),
                condition,
                BranchTarget::Exit {
                    reason: ExitReason::Direct,
                    target: ExitTarget::Guest(0x2000),
                },
                BranchTarget::Exit {
                    reason: ExitReason::Direct,
                    target: ExitTarget::Guest(0x3000),
                },
            )
            .unwrap();
        let mut ir = builder.finish().unwrap();
        optimize(&mut ir, true);
        let output = compile(
            &ir,
            &MemoryBindings,
            config().with_features(Aarch64Features::FLAGM),
        )
        .unwrap();
        assert_eq!(
            output
                .words()
                .iter()
                .filter(|word| **word == aarch64_asm::enc::cfinv())
                .count(),
            if variant < 4 { 1 } else { 2 },
            "variant {variant}"
        );
    }
}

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

    fn vector(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<VectorRegister>> {
        let StateSlot::Vector(index) = slot else {
            return None;
        };
        (ty == Type::V128)
            .then(|| StateBinding::Memory(StateOffset::new(0x100 + u32::from(index) * 16)))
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
            FlagRecovery::new(
                RecoveryFlags::Native {
                    carry_inverted: false,
                },
                false,
            ),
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
    optimize(&mut superblock, true);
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
            FlagRecovery::new(
                RecoveryFlags::Native {
                    carry_inverted: false,
                },
                false,
            ),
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
    optimize(&mut superblock, true);
    let code =
        compile(&superblock, &MemoryBindings, config()).unwrap_or_else(|error| panic!("{error:?}"));

    assert_eq!(code.recovery_values().len(), 1);
    assert_eq!(code.recovery_values()[0].value().as_guest_gpr(), Some(1));
}

#[test]
fn string_compare_fits_two_vector_scratch_registers() {
    let mut builder =
        SuperBlockBuilder::new(GuestMode::X86_64).unwrap_or_else(|error| panic!("{error:?}"));
    let entry = builder.entry();
    let source = builder
        .add_source(GuestSource::new(0x3000))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let mut block = builder
        .block(entry)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let source_address = block
        .immediate(source, Type::I64, 0x4000)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let destination_address = block
        .immediate(source, Type::I64, 0x5000)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let count = block
        .immediate(source, Type::I64, 4)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let step = block
        .immediate(source, Type::I32, 1)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let access = MemoryAccess::temporal(
        AccessSize::Byte,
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
            FlagRecovery::new(
                RecoveryFlags::Native {
                    carry_inverted: false,
                },
                false,
            ),
            [],
        )
        .unwrap_or_else(|error| panic!("{error:?}"));
    let segment_base = block
        .immediate(source, Type::I64, 0)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let [_, _, next_count] = block
        .string_compare(
            source,
            StringCompareOperands {
                source_address,
                destination_address,
                count,
                step,
                segment_base,
            },
            StringCompareAccess::new(access, StringRepeat::WhileEqual),
        )
        .unwrap_or_else(|error| panic!("{error:?}"))
        .into_array();
    block.clear_statepoint();
    block
        .exit(
            Some(source),
            ExitReason::Indirect,
            ExitTarget::Value(next_count),
        )
        .unwrap_or_else(|error| panic!("{error:?}"));

    let mut superblock = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
    optimize(&mut superblock, true);
    let gprs = RegisterBank::new(
        RegisterSet::from_bits(0xff).unwrap_or_else(|| unreachable!()),
        RegisterSet::from_bits(0xf00).unwrap_or_else(|| unreachable!()),
    )
    .unwrap_or_else(|| unreachable!());
    let vectors = RegisterBank::new(
        RegisterSet::from_bits(0xfffc_0000).unwrap_or_else(|| unreachable!()),
        RegisterSet::from_bits(0x0003_0000).unwrap_or_else(|| unreachable!()),
    )
    .unwrap_or_else(|| unreachable!());
    let config =
        CompileConfig::new(gprs, vectors, gpr(8), gpr(19)).unwrap_or_else(|| unreachable!());

    compile(&superblock, &MemoryBindings, config)
        .unwrap_or_else(|error| panic!("string compare must compile: {error:?}"));
}

#[test]
fn segmented_string_load_compiles_with_32bit_and_64bit_addresses() {
    for (mode, addr_type) in [
        (GuestMode::X86_64, Type::I64),
        (GuestMode::X86_64, Type::I32),
        (GuestMode::X86, Type::I32),
    ] {
        let mut builder =
            SuperBlockBuilder::new(mode).unwrap_or_else(|error| panic!("{error:?}"));
        let entry = builder.entry();
        let source = builder
            .add_source(GuestSource::new(0x3100))
            .unwrap_or_else(|error| panic!("{error:?}"));
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let address = block
            .immediate(source, addr_type, 0x4000)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let previous = block
            .immediate(source, Type::I64, 0)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let count = block
            .immediate(source, addr_type, 4)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let step = block
            .immediate(source, Type::I32, 1)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let segment_base = block
            .immediate(source, Type::I64, 0x1_0000)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let access = MemoryAccess::temporal(
            AccessSize::Byte,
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
                FlagRecovery::new(
                    RecoveryFlags::Native {
                        carry_inverted: false,
                    },
                    false,
                ),
                [RecoveryValue::new(StateSlot::Gpr(6), address)],
            )
            .unwrap_or_else(|error| panic!("{error:?}"));
        let [next_address, _] = block
            .string_load(
                source,
                StringLoadOperands {
                    address,
                    previous,
                    count,
                    step,
                    segment_base,
                },
                access,
            )
            .unwrap_or_else(|error| panic!("{error:?}"))
            .into_array();
        block.clear_statepoint();
        block
            .exit(
                Some(source),
                ExitReason::Indirect,
                ExitTarget::Value(next_address),
            )
            .unwrap_or_else(|error| panic!("{error:?}"));

        let mut superblock = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
        optimize(&mut superblock, true);
        let code = compile(&superblock, &MemoryBindings, config())
            .unwrap_or_else(|error| panic!("segmented string load must compile: {error:?}"));
        assert!(!code.faults().is_empty());
    }
}

#[test]
fn packed_string_ranges_use_instruction_local_registers() {
    compile_packed_string(0x15, false);
}

#[test]
fn packed_string_budget_covers_every_control() {
    for control in 0..=0x3f {
        compile_packed_string(control, false);
        compile_packed_string(control, true);
    }
}

fn compile_packed_string(control: u8, explicit: bool) {
    let mut builder =
        SuperBlockBuilder::new(GuestMode::X86_64).unwrap_or_else(|error| panic!("{error:?}"));
    let entry = builder.entry();
    let source = builder
        .add_source(GuestSource::new(0x4000))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let mut block = builder
        .block(entry)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let lhs = block
        .read_state(source, Type::V128, StateSlot::Vector(0))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let rhs = block
        .read_state(source, Type::V128, StateSlot::Vector(1))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let packed = if explicit {
        let lhs_length = block
            .immediate(source, Type::I32, 16)
            .unwrap_or_else(|error| panic!("{error:?}"));
        let rhs_length = block
            .immediate(source, Type::I32, 16)
            .unwrap_or_else(|error| panic!("{error:?}"));
        block
            .packed_string_compare_explicit(
                source,
                lhs,
                rhs,
                lhs_length,
                rhs_length,
                PackedStringControl::new(control),
            )
            .unwrap_or_else(|error| panic!("{error:?}"))
    } else {
        block
            .packed_string_compare_implicit(source, lhs, rhs, PackedStringControl::new(control))
            .unwrap_or_else(|error| panic!("{error:?}"))
    };
    block
        .exit(
            Some(source),
            ExitReason::Indirect,
            ExitTarget::Value(packed),
        )
        .unwrap_or_else(|error| panic!("{error:?}"));

    let mut superblock = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));
    optimize(&mut superblock, true);
    let gprs = RegisterBank::new(
        RegisterSet::from_bits(0x4000_7c00).unwrap_or_else(|| unreachable!()),
        RegisterSet::from_bits(0x0001_0320).unwrap_or_else(|| unreachable!()),
    )
    .unwrap_or_else(|| unreachable!());
    let vectors = RegisterBank::new(
        RegisterSet::from_bits(0xfffc_0000).unwrap_or_else(|| unreachable!()),
        RegisterSet::from_bits(0x0003_0000).unwrap_or_else(|| unreachable!()),
    )
    .unwrap_or_else(|| unreachable!());
    let config =
        CompileConfig::new(gprs, vectors, gpr(8), gpr(15)).unwrap_or_else(|| unreachable!());

    compile(&superblock, &MemoryBindings, config).unwrap_or_else(|error| {
        panic!("packed string compare {control:#04x} explicit={explicit} must compile: {error:?}")
    });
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
