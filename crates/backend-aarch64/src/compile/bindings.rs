use aarch64_codegen::{
    AtomicHelper, Gpr, GprClass, HelperBinding, NativeFlags, RandomFallbackBinding, RegisterSet,
    RuntimeCallBinding, StateBinding, StateBindings, StateOffset, VectorClass, VectorRegister,
    X87Helper, X87StateBinding,
};
use aarch64_ir::{AccessSize, StateSlot, Type, VectorConstantKind, X87ComplexOp, X87PopCount};
use runtime::context::GuestContextLayout;
use runtime::helpers::{HelperTableLayout, x87_sub};

use crate::shared::abi::JIT_ABI;

pub(super) struct ContextBindings;

const FIXED_GPRS: RegisterSet<GprClass> =
    match RegisterSet::from_bits(register_bits(&JIT_ABI.guest.gprs)) {
        Some(registers) => registers,
        None => panic!("guest GPR bindings must be valid"),
    };
const FIXED_VECTORS: RegisterSet<VectorClass> =
    match RegisterSet::from_bits(register_bits(&JIT_ABI.guest.vectors)) {
        Some(registers) => registers,
        None => panic!("guest vector bindings must be valid"),
    };
const NATIVE_FLAGS: NativeFlags = match (Gpr::new(JIT_ABI.flags.pf), Gpr::new(JIT_ABI.flags.af)) {
    (Some(pf), Some(af)) => match NativeFlags::new(pf, af) {
        Some(flags) => flags,
        None => panic!("native flag registers must be distinct"),
    },
    _ => panic!("native flag registers must be valid"),
};

const fn register_bits(registers: &[u8]) -> u32 {
    let mut bits = 0;
    let mut index = 0;
    while index < registers.len() {
        bits |= 1 << registers[index];
        index += 1;
    }
    bits
}

impl StateBindings for ContextBindings {
    #[inline]
    fn fixed_gprs(&self) -> RegisterSet<GprClass> {
        FIXED_GPRS
    }

    #[inline]
    fn fixed_vectors(&self) -> RegisterSet<VectorClass> {
        FIXED_VECTORS
    }

    #[inline]
    fn flags(&self) -> NativeFlags {
        NATIVE_FLAGS
    }

    #[inline]
    fn gpr(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<Gpr>> {
        if let StateSlot::Gpr(index) = slot
            && ty.is_integer()
        {
            return JIT_ABI
                .guest
                .gprs
                .get(usize::from(index))
                .and_then(|&register| Gpr::new(register))
                .map(StateBinding::Register);
        }
        let offset = match slot {
            StateSlot::Mxcsr if ty == Type::I32 => GuestContextLayout::MXCSR,
            StateSlot::X87Control if ty == Type::I16 => GuestContextLayout::FP_CONTROL,
            StateSlot::DirectionFlag if ty == Type::I8 => GuestContextLayout::DF,
            StateSlot::DirectionStep if ty == Type::I32 => GuestContextLayout::DF_STEP,
            StateSlot::RflagsSystem if ty == Type::I64 => GuestContextLayout::RFLAGS_SYSTEM,
            StateSlot::FsBase if ty.is_address() => GuestContextLayout::FS_BASE,
            StateSlot::GsBase if ty.is_address() => GuestContextLayout::GS_BASE,
            StateSlot::Es if ty == Type::I16 => GuestContextLayout::ES,
            StateSlot::Cs if ty == Type::I16 => GuestContextLayout::CS,
            StateSlot::Ss if ty == Type::I16 => GuestContextLayout::SS,
            StateSlot::Ds if ty == Type::I16 => GuestContextLayout::DS,
            StateSlot::Fs if ty == Type::I16 => GuestContextLayout::FS,
            StateSlot::Gs if ty == Type::I16 => GuestContextLayout::GS,
            StateSlot::SegmentBaseDirty if ty == Type::I8 => GuestContextLayout::SEGMENT_BASE_DIRTY,
            StateSlot::InstructionPointer if ty.is_address() => GuestContextLayout::RIP,
            _ => return None,
        };
        state_offset(offset).map(StateBinding::Memory)
    }

    #[inline]
    fn vector(&self, slot: StateSlot, ty: Type) -> Option<StateBinding<VectorRegister>> {
        if let StateSlot::Vector(index) = slot
            && index < 16
            && ty == Type::V128
        {
            return JIT_ABI
                .guest
                .vectors
                .get(usize::from(index))
                .and_then(|&register| VectorRegister::new(register))
                .map(StateBinding::Register);
        }
        let offset = match slot {
            StateSlot::YmmHigh(index) if index < 16 && ty == Type::V128 => {
                GuestContextLayout::YMM_HI_BASE
                    + usize::from(index) * GuestContextLayout::VECTOR_STRIDE
            }
            _ => return None,
        };
        state_offset(offset).map(StateBinding::Memory)
    }

    #[inline]
    fn vector_zero_status(&self, slot: StateSlot) -> Option<(StateOffset, u8)> {
        let StateSlot::YmmHigh(index) = slot else {
            return None;
        };
        Some((state_offset(GuestContextLayout::YMM_HI_ZERO_BITS)?, index))
    }

    #[inline]
    fn vector_constant(&self, kind: VectorConstantKind) -> Option<StateOffset> {
        let offset = match kind {
            VectorConstantKind::ByteBitWeights => GuestContextLayout::BYTE_BIT_WEIGHTS,
            VectorConstantKind::ReverseDwords => GuestContextLayout::REVERSE_DWORD_INDICES,
            VectorConstantKind::AesKeyGenSwizzle => GuestContextLayout::AES_KEYGEN_SWIZZLE,
            VectorConstantKind::Sha1Round0 => GuestContextLayout::SHA1_ROUND_CONSTANTS,
            VectorConstantKind::Sha1Round1 => GuestContextLayout::SHA1_ROUND_CONSTANTS + 16,
            VectorConstantKind::Sha1Round2 => GuestContextLayout::SHA1_ROUND_CONSTANTS + 32,
            VectorConstantKind::Sha1Round3 => GuestContextLayout::SHA1_ROUND_CONSTANTS + 48,
            VectorConstantKind::Fp32EvenSignMask => GuestContextLayout::FP32_EVEN_SIGN_MASK,
            VectorConstantKind::Fp64EvenSignMask => GuestContextLayout::FP64_EVEN_SIGN_MASK,
        };
        state_offset(offset)
    }

    fn x87(&self) -> Option<X87StateBinding> {
        Some(
            X87StateBinding::new(
                state_offset(GuestContextLayout::X87_STACK_BASE)?,
                state_offset(GuestContextLayout::X87_TOP)?,
                state_offset(GuestContextLayout::FP_STATUS)?,
                state_offset(GuestContextLayout::FP_CONTROL)?,
                state_offset(GuestContextLayout::X87_PRECISE_SIGNEXP)?,
                state_offset(GuestContextLayout::X87_PRECISE_SIGNIF)?,
            )
            .with_ext80_reg_entry(state_offset(GuestContextLayout::JIT_X87_EXT80_ENTRY)?)
            .with_ext80_spill(state_offset(GuestContextLayout::JIT_X87_EXT80_SPILL)?),
        )
    }

    fn x87_helper(&self, helper: X87Helper) -> Option<HelperBinding> {
        let argument = match helper {
            X87Helper::Complex(operation) => match operation {
                X87ComplexOp::Sine => x87_sub::FSIN,
                X87ComplexOp::Cosine => x87_sub::FCOS,
                X87ComplexOp::SineCosine => x87_sub::FSINCOS,
                X87ComplexOp::PartialTangent => x87_sub::FPTAN,
                X87ComplexOp::PartialArctangent => x87_sub::FPATAN,
                X87ComplexOp::Yl2x => x87_sub::FYL2X,
                X87ComplexOp::Yl2xp1 => x87_sub::FYL2XP1,
                X87ComplexOp::TwoToXMinusOne => x87_sub::F2XM1,
                X87ComplexOp::Remainder => x87_sub::FPREM,
                X87ComplexOp::Remainder1 => x87_sub::FPREM1,
                X87ComplexOp::Scale => x87_sub::FSCALE,
                X87ComplexOp::Extract => x87_sub::FXTRACT,
                X87ComplexOp::Examine => x87_sub::FXAM,
                X87ComplexOp::SquareRoot => x87_sub::FSQRT_SOFT,
                X87ComplexOp::RoundToInteger => x87_sub::FRNDINT_SOFT,
            },
            X87Helper::InvalidResult => x87_sub::INVALID_RESULT_ST0,
            X87Helper::InvalidExchange => x87_sub::FXCH_INVALID,
            X87Helper::PushOverflow => x87_sub::INVALID_PUSH_RESULT_ST0,
            X87Helper::EmptyCopyPush => x87_sub::INVALID_FLD_STI_EMPTY_RESULT_ST0,
            X87Helper::InvalidStackStore => x87_sub::INVALID_RESULT_STI,
            X87Helper::LoadExtended => x87_sub::FLD_M80,
            X87Helper::LoadPackedBcd => x87_sub::FBLD,
            X87Helper::LoadEnvironment {
                field_size: AccessSize::Word,
            } => x87_sub::FLDENV16,
            X87Helper::LoadEnvironment {
                field_size: AccessSize::Dword,
            } => x87_sub::FLDENV,
            X87Helper::LoadEnvironment { .. } => return None,
            X87Helper::LoadInteger64 => x87_sub::FILD_M64_SOFT,
            X87Helper::StoreExtended => x87_sub::FSTP_M80,
            X87Helper::StorePackedBcd => x87_sub::FBSTP,
            X87Helper::StoreInteger => x87_sub::FIST_STORE_SOFT,
            X87Helper::StoreFloat {
                size: aarch64_ir::AccessSize::Dword,
                pop_count: X87PopCount::None,
            } => x87_sub::FST_STORE_M32_SOFT,
            X87Helper::StoreFloat {
                size: aarch64_ir::AccessSize::Dword,
                pop_count: X87PopCount::One,
            } => x87_sub::FSTP_STORE_M32_SOFT,
            X87Helper::StoreFloat {
                size: aarch64_ir::AccessSize::Qword,
                pop_count: X87PopCount::None,
            } => x87_sub::FST_STORE_M64_SOFT,
            X87Helper::StoreFloat {
                size: aarch64_ir::AccessSize::Qword,
                pop_count: X87PopCount::One,
            } => x87_sub::FSTP_STORE_M64_SOFT,
            X87Helper::StoreFloat { .. } => return None,
            X87Helper::BinaryExt80 => x87_sub::EXT80_BINARY,
            X87Helper::CompareExt80 => x87_sub::EXT80_COMPARE,
        };
        let is_gpr_fast = matches!(
            argument,
            x87_sub::FSCALE
                | x87_sub::FXTRACT
                | x87_sub::FXAM
                | x87_sub::FLD_M80
                | x87_sub::FSTP_M80
                | x87_sub::FLDENV
                | x87_sub::FLDENV16
                | x87_sub::FSQRT_SOFT
                | x87_sub::FRNDINT_SOFT
                | x87_sub::FIST_STORE_SOFT
                | x87_sub::FST_STORE_M64_SOFT
                | x87_sub::FSTP_STORE_M64_SOFT
                | x87_sub::FILD_M64_SOFT
                | x87_sub::FST_STORE_M32_SOFT
                | x87_sub::FSTP_STORE_M32_SOFT
        );
        let (helper_entry, preserving_entry) = if is_gpr_fast {
            (
                HelperTableLayout::X87_FAST_OP,
                GuestContextLayout::JIT_GPR_HELPER_CALL_ENTRY,
            )
        } else {
            (
                HelperTableLayout::X87_OP,
                GuestContextLayout::JIT_HELPER_CALL_ENTRY,
            )
        };
        let binding = HelperBinding::new(
            state_offset(GuestContextLayout::HELPER_TABLE_PTR)?,
            state_offset(helper_entry)?,
            argument,
        );
        let binding = match helper {
            X87Helper::Complex(_) => binding,
            X87Helper::InvalidResult => {
                binding.with_context_argument(1, state_offset(GuestContextLayout::EXIT_ARG1)?)
            }
            X87Helper::InvalidExchange => {
                binding.with_context_argument(1, state_offset(GuestContextLayout::EXIT_ARG1)?)
            }
            X87Helper::PushOverflow => binding,
            X87Helper::EmptyCopyPush => binding,
            X87Helper::InvalidStackStore => {
                binding.with_context_argument(1, state_offset(GuestContextLayout::EXIT_ARG1)?)
            }
            X87Helper::LoadExtended
            | X87Helper::LoadPackedBcd
            | X87Helper::LoadEnvironment { .. }
            | X87Helper::StoreExtended
            | X87Helper::StorePackedBcd => {
                binding.with_context_argument(0, state_offset(GuestContextLayout::EXIT_ARG0)?)
            }
            X87Helper::LoadInteger64 => {
                binding.with_context_argument(0, state_offset(GuestContextLayout::EXIT_ARG0)?)
            }
            X87Helper::StoreInteger | X87Helper::BinaryExt80 | X87Helper::CompareExt80 => binding
                .with_context_argument(0, state_offset(GuestContextLayout::EXIT_ARG0)?)
                .with_context_argument(1, state_offset(GuestContextLayout::EXIT_ARG1)?),
            X87Helper::StoreFloat { .. } => {
                binding.with_context_argument(0, state_offset(GuestContextLayout::EXIT_ARG0)?)
            }
        };
        if is_gpr_fast {
            Some(
                binding
                    .with_preserving_entry(state_offset(preserving_entry)?)
                    .with_direct_jit_entry(state_offset(GuestContextLayout::JIT_X87_FAST_ENTRY)?),
            )
        } else {
            Some(binding.with_preserving_entry(state_offset(preserving_entry)?))
        }
    }

    fn xcr0(&self) -> Option<StateOffset> {
        state_offset(GuestContextLayout::XCR0)
    }

    fn atomic_helper(&self, helper: AtomicHelper) -> Option<HelperBinding> {
        Some(
            HelperBinding::new(
                state_offset(GuestContextLayout::HELPER_TABLE_PTR)?,
                state_offset(HelperTableLayout::ATOMIC_OP)?,
                helper.operation(),
            )
            .with_context_argument(0, state_offset(GuestContextLayout::EXIT_ARG0)?)
            .with_context_argument(1, state_offset(GuestContextLayout::EXIT_ARG1)?)
            .with_context_argument(2, state_offset(GuestContextLayout::ATOMIC_HELPER_ARG2)?)
            .with_preserving_entry(state_offset(GuestContextLayout::JIT_HELPER_CALL_ENTRY)?),
        )
    }

    fn random_fallback(&self) -> Option<RandomFallbackBinding> {
        let helper = HelperBinding::new(
            state_offset(GuestContextLayout::HELPER_TABLE_PTR)?,
            state_offset(HelperTableLayout::RDRAND)?,
            0,
        )
        .with_preserving_entry(state_offset(GuestContextLayout::JIT_HELPER_CALL_ENTRY)?);
        Some(RandomFallbackBinding::new(
            helper,
            state_offset(GuestContextLayout::RNG_STATE)?,
        ))
    }

    fn segment_limit(&self) -> Option<RuntimeCallBinding> {
        Some(RuntimeCallBinding::new(
            state_offset(GuestContextLayout::HELPER_TABLE_PTR)?,
            state_offset(HelperTableLayout::RUNTIME_CALL)?,
            state_offset(GuestContextLayout::JIT_RUNTIME_CONTEXT)?,
            state_offset(GuestContextLayout::JIT_SEGMENT_LIMIT_FN)?,
        ))
    }
}

const _: () = assert!(GuestContextLayout::X87_TAG == GuestContextLayout::X87_TOP + 1);
const _: () = assert!(GuestContextLayout::X87_PRECISE_VALID == GuestContextLayout::X87_TOP + 2);
const _: () = assert!(GuestContextLayout::BYTE_BIT_WEIGHTS % 16 == 0);
const _: () = assert!(GuestContextLayout::REVERSE_DWORD_INDICES % 16 == 0);
const _: () = assert!(GuestContextLayout::AES_KEYGEN_SWIZZLE % 16 == 0);
const _: () = assert!(GuestContextLayout::SHA1_ROUND_CONSTANTS % 16 == 0);

fn state_offset(offset: usize) -> Option<StateOffset> {
    u32::try_from(offset).ok().map(StateOffset::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_every_guest_gpr_to_a_unique_host_register() {
        let mut seen = 0_u32;
        for index in 0..16 {
            let Some(StateBinding::Register(register)) =
                ContextBindings.gpr(StateSlot::Gpr(index), Type::I64)
            else {
                panic!("guest GPR {index} must have a fixed register");
            };
            let bit = 1_u32 << register.index();
            assert_eq!(seen & bit, 0, "host register must not be shared");
            seen |= bit;
        }
    }

    #[test]
    fn pins_every_guest_vector_to_a_unique_host_register() {
        let mut seen = 0_u32;
        for index in 0..16 {
            let Some(StateBinding::Register(register)) =
                ContextBindings.vector(StateSlot::Vector(index), Type::V128)
            else {
                panic!("guest vector {index} must have a fixed register");
            };
            let bit = 1_u32 << register.index();
            assert_eq!(seen & bit, 0, "host register must not be shared");
            seen |= bit;
        }
    }

    #[test]
    fn binds_address_state_to_guest_context() {
        for slot in [
            StateSlot::FsBase,
            StateSlot::GsBase,
            StateSlot::InstructionPointer,
        ] {
            assert!(ContextBindings.gpr(slot, Type::Address32).is_some());
            assert!(ContextBindings.gpr(slot, Type::Address64).is_some());
            assert!(ContextBindings.gpr(slot, Type::I64).is_none());
        }
    }

    #[test]
    fn binds_x87_control_word_to_guest_context() {
        assert_eq!(
            ContextBindings.gpr(StateSlot::X87Control, Type::I16),
            state_offset(GuestContextLayout::FP_CONTROL).map(StateBinding::Memory)
        );
        assert!(
            ContextBindings
                .gpr(StateSlot::X87Control, Type::I32)
                .is_none()
        );
    }

    #[test]
    fn binds_random_fallback_to_private_runtime_state() {
        let binding = ContextBindings
            .random_fallback()
            .expect("backend must provide a software random fallback");
        assert_eq!(
            binding.result(),
            state_offset(GuestContextLayout::RNG_STATE).unwrap()
        );
        assert_eq!(
            binding.helper().table(),
            state_offset(GuestContextLayout::HELPER_TABLE_PTR).unwrap()
        );
        assert_eq!(
            binding.helper().entry(),
            state_offset(HelperTableLayout::RDRAND).unwrap()
        );
        assert_eq!(
            binding.helper().preserving_entry(),
            state_offset(GuestContextLayout::JIT_HELPER_CALL_ENTRY)
        );
    }

    #[test]
    fn routes_pure_gpr_x87_helpers_to_fast_op_stub() {
        let fast = ContextBindings
            .x87_helper(X87Helper::Complex(X87ComplexOp::SquareRoot))
            .expect("fsqrt helper must bind");
        assert_eq!(
            fast.entry(),
            state_offset(HelperTableLayout::X87_FAST_OP).unwrap()
        );
        assert_eq!(
            fast.preserving_entry(),
            state_offset(GuestContextLayout::JIT_GPR_HELPER_CALL_ENTRY)
        );
        assert_eq!(
            fast.direct_jit_entry(),
            state_offset(GuestContextLayout::JIT_X87_FAST_ENTRY)
        );

        let full = ContextBindings
            .x87_helper(X87Helper::Complex(X87ComplexOp::Sine))
            .expect("fsin helper must bind");
        assert_eq!(
            full.entry(),
            state_offset(HelperTableLayout::X87_OP).unwrap()
        );
        assert_eq!(
            full.preserving_entry(),
            state_offset(GuestContextLayout::JIT_HELPER_CALL_ENTRY)
        );
    }
}
