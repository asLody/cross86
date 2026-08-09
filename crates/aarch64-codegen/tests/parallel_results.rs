#![allow(missing_docs)]

use aarch64_asm::enc;
use aarch64_codegen::{
    CompileConfig, Gpr, GprClass, NativeFlags, RegisterBank, RegisterSet, StateBinding,
    StateBindings, StateOffset, VectorClass, VectorRegister, compile_value,
};
use aarch64_ir::{
    ExitReason, ExitTarget, GuestMode, GuestSource, StateSlot, SuperBlockBuilder, Type,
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

#[test]
fn parallel_results_do_not_evict_each_other() {
    let mut builder =
        SuperBlockBuilder::new(GuestMode::X86_64).unwrap_or_else(|error| panic!("{error:?}"));
    let entry = builder.entry();
    let source = builder
        .add_source(GuestSource::new(0x1000))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let mut block = builder
        .block(entry)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let lhs = block
        .read_state(source, Type::I64, StateSlot::Gpr(0))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let rhs = block
        .read_state(source, Type::I64, StateSlot::Gpr(1))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let kept = block
        .read_state(source, Type::I64, StateSlot::Gpr(2))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let [low, high] = block
        .unsigned_mul_wide(source, lhs, rhs, [Type::I64, Type::I64])
        .unwrap_or_else(|error| panic!("{error:?}"))
        .into_array();
    let product = block
        .xor(source, low, high, Type::I64)
        .unwrap_or_else(|error| panic!("{error:?}"));
    let root = block
        .add(source, product, kept, Type::I64)
        .unwrap_or_else(|error| panic!("{error:?}"));
    block
        .exit(Some(source), ExitReason::Direct, ExitTarget::Value(root))
        .unwrap_or_else(|error| panic!("{error:?}"));
    let superblock = builder.finish().unwrap_or_else(|error| panic!("{error:?}"));

    let gprs = RegisterBank::new(
        RegisterSet::from_bits((1 << 0) | (1 << 3)).unwrap_or_else(|| unreachable!()),
        RegisterSet::from_bits((1 << 1) | (1 << 2)).unwrap_or_else(|| unreachable!()),
    )
    .unwrap_or_else(|| unreachable!());
    let vectors = RegisterBank::new(
        RegisterSet::from_bits(1 << 0).unwrap_or_else(|| unreachable!()),
        RegisterSet::from_bits(1 << 1).unwrap_or_else(|| unreachable!()),
    )
    .unwrap_or_else(|| unreachable!());
    let config =
        CompileConfig::new(gprs, vectors, gpr(2), gpr(19)).unwrap_or_else(|| unreachable!());
    let code = compile_value(&superblock, &MemoryBindings, root, config)
        .unwrap_or_else(|error| panic!("{error:?}"));

    let register_fields = (0x1f << 16) | (0x1f << 5) | 0x1f;
    let mul_opcode = enc::madd(1, 0, 0, 0, 31) & !register_fields;
    let umulh_opcode = enc::umulh(0, 0, 0) & !register_fields;
    let mul = code
        .words()
        .iter()
        .copied()
        .find(|word| word & !register_fields == mul_opcode)
        .unwrap_or_else(|| panic!("wide multiply must emit mul"));
    let umulh = code
        .words()
        .iter()
        .copied()
        .find(|word| word & !register_fields == umulh_opcode)
        .unwrap_or_else(|| panic!("wide multiply must emit umulh"));

    assert_ne!(
        mul & 0x1f,
        umulh & 0x1f,
        "simultaneously live results require distinct destinations"
    );
}

fn gpr(index: u8) -> Gpr {
    Gpr::new(index).unwrap_or_else(|| unreachable!())
}
