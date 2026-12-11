use crate::{InstClass, LiftError};

use super::context::LiftCtx;

mod adjust;
mod bmi;
mod condition;
mod crypto;
mod data;
mod fp_env;
mod integer;
mod mmx;
mod stack;
mod string;
mod vector;
mod x87;

const RFLAGS_CF_BIT: u64 = 0;
const RFLAGS_PF_BIT: u64 = 2;
const RFLAGS_AF_BIT: u64 = 4;
const RFLAGS_ZF_BIT: u64 = 6;
const RFLAGS_SF_BIT: u64 = 7;
const RFLAGS_DF_BIT: u64 = 10;

pub(super) fn lift(ctx: &mut LiftCtx<'_, '_>, class: InstClass) -> Result<(), LiftError> {
    if matches!(class, InstClass::DirectJump | InstClass::ConditionalJump)
        && crate::support::is_next_ip_branch(ctx.inst)
    {
        return ctx.nop();
    }
    if ctx.strict_simd_alignment {
        ctx.check_simd_alignment()?;
    }
    if ctx.deliver_pending_x87_exceptions && crate::support::delivers_pending_x87(ctx.inst) {
        ctx.x87_pending_exception()?;
    }
    match class {
        InstClass::Nop => ctx.nop(),
        InstClass::Wait => ctx.nop(),
        InstClass::ProcessorYield => ctx.processor_yield(),
        InstClass::Umonitor => ctx.umonitor(),
        InstClass::Umwait => ctx.umwait(),
        InstClass::Tpause => ctx.tpause(),
        InstClass::ReadShadowStackPointer => ctx.read_shadow_stack_pointer(),
        InstClass::DescriptorTableStore(semantic) => ctx.store_descriptor_table(semantic),
        InstClass::Lea => ctx.lea(),
        InstClass::Mov => ctx.mov(),
        InstClass::ReadSegmentSelector => ctx.read_segment_selector(),
        InstClass::LoadSegmentLimit => ctx.load_segment_limit(),
        InstClass::Arpl => ctx.arpl(),
        InstClass::Bound => ctx.bound(),
        InstClass::Exchange => ctx.exchange(),
        InstClass::SignExtend => ctx.movsx(),
        InstClass::ZeroExtend => ctx.movzx(),
        InstClass::Bswap => ctx.bswap(),
        InstClass::LegacyAdjust(operation) => ctx.legacy_adjust(operation),
        InstClass::Movbe => ctx.movbe(),
        InstClass::BitTest(operation) => ctx.bit_test(operation),
        InstClass::Imul => ctx.imul(),
        InstClass::WideMultiply(operation) => ctx.wide_multiply(operation),
        InstClass::Cbw => ctx.cbw(),
        InstClass::Cwde => ctx.cwde(),
        InstClass::Cdqe => ctx.cdqe(),
        InstClass::Cwd => ctx.cwd(),
        InstClass::Cdq => ctx.cdq(),
        InstClass::Cqo => ctx.cqo(),
        InstClass::Rorx => ctx.rorx(),
        InstClass::Andn => ctx.andn(),
        InstClass::Bzhi => ctx.bzhi(),
        InstClass::Bextr => ctx.bextr(),
        InstClass::ParallelBitDeposit => ctx.parallel_bit_deposit(),
        InstClass::ParallelBitExtract => ctx.parallel_bit_extract(),
        InstClass::Mulx => ctx.mulx(),
        InstClass::CompareExchange => ctx.compare_exchange(),
        InstClass::CompareExchangePair => ctx.compare_exchange_pair(),
        InstClass::ExchangeAdd => ctx.exchange_add(),
        InstClass::ConditionalMove => ctx.cmov(),
        InstClass::SetCondition => ctx.setcc(),
        InstClass::Into => ctx.into(),
        InstClass::Push => ctx.push(),
        InstClass::Pop => ctx.pop(),
        InstClass::PushAll => ctx.push_all(),
        InstClass::PopAll => ctx.pop_all(),
        InstClass::PushSegment(semantic) => ctx.push_segment(semantic),
        InstClass::PopSegment(semantic) => ctx.pop_segment(semantic),
        InstClass::PushFlags => ctx.push_flags(),
        InstClass::PopFlags => ctx.pop_flags(),
        InstClass::Leave => ctx.leave(),
        InstClass::Enter => ctx.enter(),
        InstClass::ReadTimestamp(kind) => ctx.read_timestamp(kind),
        InstClass::Xgetbv => ctx.xgetbv(),
        InstClass::ReadProcessorId => ctx.read_processor_id(),
        InstClass::Xlat => ctx.xlat(),
        InstClass::ReadSegmentBase(slot) => ctx.read_segment_base(slot),
        InstClass::WriteSegmentBase(slot) => ctx.write_segment_base(slot),
        InstClass::Crc32 => ctx.crc32(),
        InstClass::Random(kind) => ctx.read_random(kind),
        InstClass::Lahf => ctx.lahf(),
        InstClass::Sahf => ctx.sahf(),
        InstClass::ClearCarry => ctx.set_carry(false),
        InstClass::SetCarry => ctx.set_carry(true),
        InstClass::ComplementCarry => ctx.complement_carry(),
        InstClass::ClearDirection => ctx.set_direction(false),
        InstClass::SetDirection => ctx.set_direction(true),
        InstClass::Fence(kind) => ctx.fence(kind),
        InstClass::CacheLine(operation) => ctx.cache_line(operation),
        InstClass::LoadX87Control => ctx.load_x87_control(),
        InstClass::StoreX87Control => ctx.store_x87_control(),
        InstClass::LoadX87Environment => ctx.load_x87_environment(),
        InstClass::StoreX87Environment => ctx.store_x87_environment(),
        InstClass::LoadMxcsr => ctx.load_mxcsr(),
        InstClass::StoreMxcsr => ctx.store_mxcsr(),
        InstClass::X87Load(operation) => ctx.x87_load(operation),
        InstClass::X87LoadInteger => ctx.x87_load_integer(),
        InstClass::X87Binary(operation) => ctx.x87_binary(operation),
        InstClass::X87IntegerBinary(operation) => ctx.x87_integer_binary(operation),
        InstClass::X87Compare(operation) => ctx.x87_compare(operation),
        InstClass::X87StatusCompare(operation) => ctx.x87_status_compare(operation),
        InstClass::X87IntegerStatusCompare(operation) => ctx.x87_integer_status_compare(operation),
        InstClass::X87Store(operation) => ctx.x87_store(operation),
        InstClass::X87StoreInteger(operation) => ctx.x87_store_integer(operation),
        InstClass::X87Stack(operation) => ctx.x87_stack(operation),
        InstClass::ClearX87Exceptions => ctx.x87_clear_exceptions(),
        InstClass::InitializeX87 => ctx.x87_initialize(),
        InstClass::X87ConditionalMove(condition) => ctx.x87_conditional_move(condition),
        InstClass::X87Unary(operation) => ctx.x87_unary(operation),
        InstClass::X87Test => ctx.x87_test(),
        InstClass::ClearMmxState => ctx.clear_mmx_state(),
        InstClass::MmxMove => ctx.mmx_move(),
        InstClass::MmxInsertWord => ctx.mmx_insert_word(),
        InstClass::MmxExtractWord => ctx.mmx_extract_word(),
        InstClass::MmxByteMask => ctx.mmx_byte_mask(),
        InstClass::MmxToVector => ctx.mmx_to_vector(),
        InstClass::VectorToMmx => ctx.vector_to_mmx(),
        InstClass::MmxUnary(operation) => ctx.mmx_unary(operation),
        InstClass::MmxSign(element) => ctx.mmx_sign(element),
        InstClass::MmxHorizontal(operation) => ctx.mmx_horizontal(operation),
        InstClass::MmxFpToSigned(operation) => ctx.mmx_fp_to_signed(operation),
        InstClass::MmxSignedToFp(target) => ctx.mmx_signed_to_fp(target),
        InstClass::MmxShuffleWords => ctx.mmx_shuffle_words(),
        InstClass::MmxByteShuffle => ctx.mmx_byte_shuffle(),
        InstClass::MmxAlignRight => ctx.mmx_align_right(),
        InstClass::MmxSumAbsoluteDifferences => ctx.mmx_sum_absolute_differences(),
        InstClass::MmxLogic(op) => ctx.mmx_logic(op),
        InstClass::MmxBinary(op) => ctx.mmx_binary(op),
        InstClass::MmxMultiply(op) => ctx.mmx_multiply(op),
        InstClass::MmxNarrow(op) => ctx.mmx_narrow(op),
        InstClass::MmxShift(op) => ctx.mmx_shift(op),
        InstClass::X87StoreStatus => ctx.x87_store_status(),
        InstClass::X87Complex(operation) => ctx.x87_complex(operation),
        InstClass::Prefetch(kind) => ctx.prefetch(kind),
        InstClass::StringLoad(size) => ctx.string_load(size),
        InstClass::StringStore(size) => ctx.string_store(size),
        InstClass::StringCopy(size) => ctx.string_copy(size),
        InstClass::StringScan(size) => ctx.string_scan(size),
        InstClass::StringCompare(size) => ctx.string_compare(size),
        InstClass::VectorHalfMove(half) => ctx.vector_half_move(half),
        InstClass::VectorDuplicate(kind) => ctx.vector_duplicate(kind),
        InstClass::VectorByteMask => ctx.vector_byte_mask(),
        InstClass::VectorSignMask(element) => ctx.vector_sign_mask(element),
        InstClass::VectorByteShuffle => ctx.vector_byte_shuffle(),
        InstClass::VectorExtract128 => ctx.vector_extract128(),
        InstClass::VectorInsert128 => ctx.vector_insert128(),
        InstClass::VectorBitExtract => ctx.vector_bit_extract(),
        InstClass::VectorBitInsert => ctx.vector_bit_insert(),
        InstClass::InsertPs => ctx.insert_ps(),
        InstClass::VectorPermute128 => ctx.vector_permute128(),
        InstClass::VectorPermuteDwords => ctx.vector_permute_dwords(),
        InstClass::VectorPermuteQwords => ctx.vector_permute_qwords(),
        InstClass::VectorShuffle2(element) => ctx.vector_shuffle2(element),
        InstClass::VectorBroadcast128 => ctx.vector_broadcast128(),
        InstClass::PackedStringIndex => ctx.packed_string_compare(false),
        InstClass::PackedStringMask => ctx.packed_string_compare(true),
        InstClass::PolynomialMultiply => ctx.polynomial_multiply(),
        InstClass::AesRound(operation) => ctx.aes_round(operation),
        InstClass::AesInverseMixColumns => ctx.aes_inverse_mix_columns(),
        InstClass::AesKeyGenAssist => ctx.aes_key_gen_assist(),
        InstClass::Sha1Next => ctx.sha1_next(),
        InstClass::Sha1Message1 => ctx.sha1_message1(),
        InstClass::Sha1Message2 => ctx.sha1_message2(),
        InstClass::Sha1Rounds4 => ctx.sha1_rounds4(),
        InstClass::Sha256Message1 => ctx.sha256_message1(),
        InstClass::Sha256Message2 => ctx.sha256_message2(),
        InstClass::Sha256Rounds2 => ctx.sha256_rounds2(),
        InstClass::StoreNonTemporal => ctx.store_non_temporal(),
        InstClass::VectorShuffle(operation) => ctx.vector_shuffle(operation),
        InstClass::VectorBlend(element) => ctx.vector_blend(element),
        InstClass::VectorVariableBlend(element) => ctx.vector_variable_blend(element),
        InstClass::VectorMove256 => ctx.vector_move256(),
        InstClass::VectorLoadNonTemporal => ctx.vector_load_non_temporal(),
        InstClass::VectorStoreNonTemporal => ctx.vector_store_non_temporal(),
        InstClass::VectorMaskedMove(element) => ctx.vector_masked_move(element),
        InstClass::VectorGather(operation) => ctx.vector_gather(operation),
        InstClass::VectorZeroAll => ctx.vector_zero_all(),
        InstClass::VectorZeroUpper => ctx.vector_zero_upper(),
        InstClass::Binary(op) => ctx.binary(op),
        InstClass::Adx(op) => ctx.adx(op),
        InstClass::Unary(op) => ctx.unary(op),
        InstClass::Shift(op) => ctx.shift(op),
        InstClass::FunnelShift(op) => ctx.funnel_shift(op),
        InstClass::BitScan(op) => ctx.bit_scan(op),
        InstClass::ZeroCount(op) => ctx.count_zeros(op),
        InstClass::PopulationCount => ctx.population_count(),
        InstClass::Rotate(op) => ctx.rotate(op),
        InstClass::LowestBit(op) => ctx.lowest_bit(op),
        InstClass::VariableShift(op) => ctx.variable_shift(op),
        InstClass::VectorLogic(op) => ctx.vector_logic(op),
        InstClass::VectorTest(operation) => ctx.vector_test(operation),
        InstClass::VectorSumAbsoluteDifferences => ctx.vector_sum_absolute_differences(),
        InstClass::VectorMinPosition => ctx.vector_min_position(),
        InstClass::VectorWindowedSad => ctx.vector_windowed_sad(),
        InstClass::VectorBinary(op) => ctx.vector_binary(op),
        InstClass::VectorFpBinary(op) => ctx.vector_fp_binary(op),
        InstClass::VectorFpAddSub(size) => ctx.vector_fp_add_sub(size),
        InstClass::VectorFpHorizontal(op) => ctx.vector_fp_horizontal(op),
        InstClass::VectorFpDot(size) => ctx.vector_fp_dot(size),
        InstClass::VectorFpFma132(op) => ctx.vector_fp_fma(op, vector::FmaOrder::Order132),
        InstClass::VectorFpFma213(op) => ctx.vector_fp_fma(op, vector::FmaOrder::Order213),
        InstClass::VectorFpFma231(op) => ctx.vector_fp_fma(op, vector::FmaOrder::Order231),
        InstClass::ScalarFpFma132(op) => ctx.scalar_fp_fma(op, vector::FmaOrder::Order132),
        InstClass::ScalarFpFma213(op) => ctx.scalar_fp_fma(op, vector::FmaOrder::Order213),
        InstClass::ScalarFpFma231(op) => ctx.scalar_fp_fma(op, vector::FmaOrder::Order231),
        InstClass::VectorFpSqrt(size) => ctx.vector_fp_sqrt(size),
        InstClass::ScalarFpSqrt(size) => ctx.scalar_fp_sqrt(size),
        InstClass::VectorFpEstimate(kind) => ctx.vector_fp_estimate(kind),
        InstClass::ScalarFpEstimate(kind) => ctx.scalar_fp_estimate(kind),
        InstClass::VectorFpRound(size) => ctx.vector_fp_round(size),
        InstClass::ScalarFpRound(size) => ctx.scalar_fp_round(size),
        InstClass::VectorFpToSigned(operation) => ctx.vector_fp_to_signed(operation),
        InstClass::VectorFpToSignedPair(operation) => ctx.vector_fp_to_signed_pair(operation),
        InstClass::VectorSignedToFp(target) => ctx.vector_signed_to_fp(target),
        InstClass::VectorSignedToFpPair(target) => ctx.vector_signed_to_fp_pair(target),
        InstClass::VectorFpConvert(target) => ctx.vector_fp_convert(target),
        InstClass::VectorFp16ToFp32 => ctx.vector_fp16_to_fp32(),
        InstClass::VectorFp32ToFp16 => ctx.vector_fp32_to_fp16(),
        InstClass::ScalarFpConvert(target) => ctx.scalar_fp_convert(target),
        InstClass::ScalarSignedToFp(size) => ctx.scalar_signed_to_fp(size),
        InstClass::ScalarFpToSigned(operation) => ctx.scalar_fp_to_signed(operation),
        InstClass::ScalarFpCompare(operation) => ctx.scalar_fp_compare(operation),
        InstClass::ScalarFpMaskCompare(size) => ctx.scalar_fp_mask_compare(size),
        InstClass::VectorFpMaskCompare(size) => ctx.vector_fp_mask_compare(size),
        InstClass::ScalarFpMove(size) => ctx.scalar_fp_move(size),
        InstClass::VectorUnary(op) => ctx.vector_unary(op),
        InstClass::VectorNarrow(op) => ctx.vector_narrow(op),
        InstClass::VectorExtend(op) => ctx.vector_extend(op),
        InstClass::VectorHorizontal(op) => ctx.vector_horizontal(op),
        InstClass::VectorMultiply(op) => ctx.vector_multiply(op),
        InstClass::VectorSign(element) => ctx.vector_sign(element),
        InstClass::VectorPermute(op) => ctx.vector_permute(op),
        InstClass::VectorBroadcast(element) => ctx.vector_broadcast(element),
        InstClass::VectorPermuteElements(element) => ctx.vector_permute_elements(element),
        InstClass::VectorScalarMove(element) => ctx.vector_scalar_move(element),
        InstClass::VectorInsertElement(element) => ctx.vector_insert_element(element),
        InstClass::VectorExtractElement(element) => ctx.vector_extract_element(element),
        InstClass::VectorShift(op) => ctx.vector_shift(op),
        InstClass::VectorVariableShift(op) => ctx.vector_variable_shift(op),
        InstClass::Unsupported
        | InstClass::PopSegmentExit(_)
        | InstClass::DirectJump
        | InstClass::IndirectJump
        | InstClass::ConditionalJump
        | InstClass::Call
        | InstClass::Return
        | InstClass::FarReturn
        | InstClass::InterruptReturn
        | InstClass::Syscall
        | InstClass::Cpuid
        | InstClass::Xsave(_)
        | InstClass::Xrstor
        | InstClass::StateSave(_)
        | InstClass::StateRestore(_)
        | InstClass::EnvironmentCall
        | InstClass::SoftwareInterrupt
        | InstClass::WriteSegmentSelector
        | InstClass::IntegerDivide(_)
        | InstClass::Loop(_)
        | InstClass::Trap(_) => ctx.unsupported(),
    }
}
