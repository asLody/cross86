//! Exit-edge flag normalization regression coverage.

use aarch64_ir::{
    BranchTarget, ExitReason, ExitTarget, GuestMode, GuestSource, IntegerSize, Opcode, StateSlot,
    SuperBlockBuilder, Type, optimize,
};

#[test]
fn sinks_carry_normalization_to_an_exit_only_edge() {
    let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
        .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
    let entry = builder.entry();
    let internal_block = builder
        .create_block()
        .unwrap_or_else(|error| panic!("internal block must build: {error:?}"));
    let source = builder
        .add_source(GuestSource::new(0x1000))
        .unwrap_or_else(|error| panic!("source must fit: {error:?}"));

    let mut block = builder
        .block(entry)
        .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
    block
        .carry_invert(source)
        .unwrap_or_else(|error| panic!("carry invert must build: {error:?}"));
    let condition = block
        .immediate(source, Type::I32, 1)
        .unwrap_or_else(|error| panic!("condition must build: {error:?}"));
    let internal = BranchTarget::Block(
        block
            .edge(internal_block)
            .unwrap_or_else(|error| panic!("internal edge must build: {error:?}")),
    );
    let exit = BranchTarget::Exit {
        reason: ExitReason::Direct,
        target: ExitTarget::Guest(0x2000),
    };
    block
        .branch_targets(Some(source), condition, exit, internal)
        .unwrap_or_else(|error| panic!("entry must close: {error:?}"));

    let mut block = builder
        .block(internal_block)
        .unwrap_or_else(|error| panic!("internal block must open: {error:?}"));
    let lhs = block
        .immediate(source, Type::I32, 1)
        .unwrap_or_else(|error| panic!("lhs must build: {error:?}"));
    let rhs = block
        .immediate(source, Type::I32, 0)
        .unwrap_or_else(|error| panic!("rhs must build: {error:?}"));
    block
        .test_nz(source, lhs, rhs, IntegerSize::I32)
        .unwrap_or_else(|error| panic!("flag kill must build: {error:?}"));
    block
        .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x3000))
        .unwrap_or_else(|error| panic!("internal block must close: {error:?}"));

    let mut superblock = builder
        .finish()
        .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
    optimize(&mut superblock, true);

    assert!(
        !superblock
            .block_instructions(entry)
            .into_iter()
            .flatten()
            .any(|inst| superblock
                .instruction(inst)
                .is_some_and(|instruction| instruction.opcode() == Opcode::CarryInvert))
    );
    assert!(
        superblock
            .block(entry)
            .and_then(|block| block.terminator())
            .is_some_and(|terminator| terminator.exit_carry_inverted())
    );
}

#[test]
fn sinks_state_killed_by_the_internal_successor() {
    let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
        .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
    let entry = builder.entry();
    let internal = builder
        .create_block()
        .unwrap_or_else(|error| panic!("internal block must build: {error:?}"));
    let source = builder
        .add_source(GuestSource::new(0x1000))
        .unwrap_or_else(|error| panic!("source must fit: {error:?}"));

    let mut block = builder
        .block(entry)
        .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
    let value = block
        .immediate(source, Type::I64, 0x1234)
        .unwrap_or_else(|error| panic!("state value must build: {error:?}"));
    block
        .write_state(source, value, StateSlot::Gpr(0))
        .unwrap_or_else(|error| panic!("state write must build: {error:?}"));
    let condition = block
        .immediate(source, Type::I32, 1)
        .unwrap_or_else(|error| panic!("condition must build: {error:?}"));
    let internal_edge = block
        .edge(internal)
        .unwrap_or_else(|error| panic!("internal edge must build: {error:?}"));
    block
        .branch_targets(
            Some(source),
            condition,
            BranchTarget::Exit {
                reason: ExitReason::Direct,
                target: ExitTarget::Guest(0x2000),
            },
            BranchTarget::Block(internal_edge),
        )
        .unwrap_or_else(|error| panic!("entry must close: {error:?}"));

    let mut block = builder
        .block(internal)
        .unwrap_or_else(|error| panic!("internal block must open: {error:?}"));
    let replacement = block
        .immediate(source, Type::I64, 0x5678)
        .unwrap_or_else(|error| panic!("replacement must build: {error:?}"));
    block
        .write_state(source, replacement, StateSlot::Gpr(0))
        .unwrap_or_else(|error| panic!("replacement write must build: {error:?}"));
    block
        .exit(Some(source), ExitReason::Direct, ExitTarget::Guest(0x3000))
        .unwrap_or_else(|error| panic!("internal block must close: {error:?}"));

    let mut superblock = builder
        .finish()
        .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
    optimize(&mut superblock, true);

    assert_eq!(superblock.exit_state(entry).len(), 1);
    assert_eq!(superblock.exit_state(entry)[0].slot(), StateSlot::Gpr(0));
    assert!(
        !superblock
            .block_instructions(entry)
            .into_iter()
            .flatten()
            .any(|inst| superblock
                .instruction(inst)
                .is_some_and(|instruction| instruction.opcode() == Opcode::WriteState))
    );
}

#[test]
fn keeps_the_last_exit_state_write_for_each_slot() {
    let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
        .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
    let entry = builder.entry();
    let source = builder
        .add_source(GuestSource::new(0x1000))
        .unwrap_or_else(|error| panic!("source must fit: {error:?}"));
    let mut block = builder
        .block(entry)
        .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
    let first = block
        .immediate(source, Type::I64, 0x1111)
        .unwrap_or_else(|error| panic!("first value must build: {error:?}"));
    let last = block
        .immediate(source, Type::I64, 0x2222)
        .unwrap_or_else(|error| panic!("last value must build: {error:?}"));
    block
        .write_state(source, first, StateSlot::Gpr(0))
        .unwrap_or_else(|error| panic!("first write must build: {error:?}"));
    block
        .write_state(source, last, StateSlot::Gpr(0))
        .unwrap_or_else(|error| panic!("last write must build: {error:?}"));
    let condition = block
        .immediate(source, Type::I32, 1)
        .unwrap_or_else(|error| panic!("condition must build: {error:?}"));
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
        .unwrap_or_else(|error| panic!("entry must close: {error:?}"));

    let mut superblock = builder
        .finish()
        .unwrap_or_else(|error| panic!("superblock must verify: {error:?}"));
    optimize(&mut superblock, true);

    assert_eq!(superblock.exit_state(entry).len(), 1);
    assert_eq!(superblock.exit_state(entry)[0].slot(), StateSlot::Gpr(0));
    assert_eq!(superblock.exit_state(entry)[0].value(), last);
    assert!(
        superblock
            .display()
            .to_string()
            .contains("exit_state={Gpr(0):v")
    );
}
