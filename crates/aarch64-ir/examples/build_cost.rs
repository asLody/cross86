//! Short diagnostic for IR construction scaling, not guest execution timing.
use aarch64_ir::{
    ExitReason, ExitTarget, GuestMode, GuestSource, StateSlot, SuperBlockBuilder, Type,
};
use std::hint::black_box;
use std::time::Instant;

fn build(count: usize) -> aarch64_ir::SuperBlock {
    let mut builder = SuperBlockBuilder::with_capacity(GuestMode::X86_64, count).unwrap();
    let source = builder.add_source(GuestSource::new(0x1000)).unwrap();
    let mut block = builder.block(builder.entry()).unwrap();
    let mut value = block
        .read_state(source, Type::I64, StateSlot::Gpr(0))
        .unwrap();
    for index in 0..count {
        let offset = block
            .immediate(source, Type::I64, (index as u64 + 1) * 8)
            .unwrap();
        value = block.add(source, value, offset, Type::I64).unwrap();
    }
    block
        .exit(Some(source), ExitReason::Direct, ExitTarget::Value(value))
        .unwrap();
    builder.finish().unwrap()
}

fn main() {
    for (count, rounds) in [(16, 20000), (128, 2000), (1024, 100), (4096, 10)] {
        let example = build(count);
        let mut hash = 0xcbf29ce484222325_u64;
        for byte in format!("{}", example.display_with_ids()).bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
        let start = Instant::now();
        for _ in 0..rounds {
            black_box(build(black_box(count)));
        }
        println!(
            "count={count} rounds={rounds} ns={} ir_hash={hash:016x}",
            start.elapsed().as_nanos()
        );
    }
}
