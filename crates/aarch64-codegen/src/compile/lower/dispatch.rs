use super::*;

macro_rules! lower {
    (
        $ctx:ident, $bindings:ident {
            supported {
                $(
                    $opcode:ident ($($operand:ident),* $(,)?) -> ($($result:ident),* $(,)?)
                    $body:block
                )*
            }
            unsupported { $($unsupported:ident),* $(,)? }
        }
    ) => {{
        $(
            struct $opcode;

            impl $opcode {
                fn emit<B: StateBindings>(
                    $ctx: &mut LowerCtx<'_, '_, '_>,
                    $bindings: &B,
                ) -> Result<(), CompileError> {
                    let _ = $bindings;
                    let [$($operand),*] = $ctx.operands()?;
                    let [$($result),*] = $ctx.results()?;
                    $body
                }
            }
        )*

        match $ctx.opcode() {
            $(
                Opcode::$opcode => $opcode::emit(&mut $ctx, $bindings),
            )*
            $(Opcode::$unsupported => $ctx.unsupported(),)*
        }
    }};
}

pub(super) fn emit_instruction<B: StateBindings>(
    emitter: &mut Emitter<'_, '_>,
    bindings: &B,
    position: usize,
    inst: InstId,
    instruction: Instruction,
    preserved_nzcv: Option<Register<GprClass>>,
) -> Result<(), CompileError> {
    emitter.emit_allocation_moves(position)?;
    emitter.mark_source(instruction.source())?;
    emitter.enter_instruction(position, inst);
    let mut scratch = emitter.allocation.scratch_gprs(inst, emitter.config);
    if let Some(register) = preserved_nzcv {
        debug_assert!(scratch.contains(register));
        scratch = scratch.without(register);
    }
    let static_props = instruction.opcode().properties();
    let saved_nzcv = if preserved_nzcv.is_none()
        && static_props.contains(aarch64_ir::OpProperties::IMPLICIT_NZCV_CLOBBER)
        && instruction
            .properties()
            .contains(aarch64_ir::OpProperties::IMPLICIT_NZCV_CLOBBER)
    {
        let register = scratch.take_first().ok_or_else(|| {
            CompileError::insufficient_scratch_for(ScratchRequest::Register, scratch.bits()).at(
                LoweringSite::Instruction {
                    inst,
                    opcode: instruction.opcode(),
                },
            )
        })?;
        jit!(&mut emitter.writer; mrs X(register.index()), S3_3_C4_C2_0)?;
        Some(register)
    } else {
        None
    };
    let result = {
        let mut ctx = LowerCtx::new(emitter, position, inst, instruction, scratch);
        if static_props.contains(aarch64_ir::OpProperties::MAY_FAULT)
            && let Some(flags) = ctx.emitter.superblock.instruction_recovery_flags(instruction)
        {
            recovery::record(&mut ctx, flags)?;
            ctx.rewind_inputs();
        }
        lower!(ctx, bindings {
            supported {
            Nop() -> () { Ok(()) }
            ProcessorYield() -> () {
                jit!(ctx.writer(); YIELD)?;
                Ok(())
            }
            UserMonitor() -> () { ctx.waitpkg_hint() }
            UserWait() -> () { ctx.waitpkg_hint() }
            WaitForEventTimeout(deadline) -> () {
                ctx.wait_for_event_timeout(deadline)
            }
            InterruptPoll() -> () { ctx.interrupt_poll() }
            Immediate() -> (value) { ctx.define_immediate(value) }
            GuestAddress() -> (value) { ctx.define_guest_address(value) }
            Copy(_input) -> (_value) { Ok(()) }
            Add(lhs, rhs) -> (value) { ctx.binary(integer::AluOp::Add, value, lhs, rhs) }
            AddConstant(base) -> (value) { ctx.add_constant(value, base) }
            AddShift(lhs, rhs) -> (value) { ctx.shifted(value, lhs, rhs) }
            AddSigned32(lhs, rhs) -> (value) { ctx.extended_signed32(value, lhs, rhs, false) }
            Sub(lhs, rhs) -> (value) { ctx.binary(integer::AluOp::Sub, value, lhs, rhs) }
            SubShift(lhs, rhs) -> (value) { ctx.shifted(value, lhs, rhs) }
            SubSigned32(lhs, rhs) -> (value) { ctx.extended_signed32(value, lhs, rhs, true) }
            Abs(input) -> (value) { ctx.abs(value, input, false) }
            AbsNzcv(input) -> (value) { ctx.abs(value, input, true) }
            Mul(lhs, rhs) -> (value) { ctx.multiply(value, lhs, rhs) }
            MulAdd(lhs, rhs, addend) -> (value) { ctx.multiply_add(value, lhs, rhs, addend, false) }
            MulSub(lhs, rhs, minuend) -> (value) { ctx.multiply_add(value, lhs, rhs, minuend, true) }
            Crc32(checksum, input) -> (value) { ctx.crc32(value, checksum, input) }
            UnsignedMulWide(lhs, rhs) -> (low, high) {
                ctx.unsigned_multiply(low, high, lhs, rhs)
            }
            SignedMulWide(lhs, rhs) -> (low, high) {
                ctx.signed_multiply(low, high, lhs, rhs)
            }
            ParallelBitDeposit(input, mask) -> (value) {
                ctx.parallel_bit_deposit(value, input, mask)
            }
            ParallelBitExtract(input, mask) -> (value) {
                ctx.parallel_bit_extract(value, input, mask)
            }
            UnsignedDivide(dividend, divisor) -> (quotient, remainder) {
                ctx.unsigned_divide(quotient, remainder, dividend, divisor)
            }
            SignedDivide(dividend, divisor) -> (quotient, remainder) {
                ctx.signed_divide(quotient, remainder, dividend, divisor)
            }
            UnsignedDivideWide(low, high, divisor) -> (quotient, remainder, runtime) {
                ctx.unsigned_divide_wide(
                    quotient, remainder, runtime, low, high, divisor,
                )
            }
            And(lhs, rhs) -> (value) { ctx.bitwise(vector::BitwiseOp::And, value, lhs, rhs) }
            AndNot(lhs, rhs) -> (value) {
                ctx.bitwise(vector::BitwiseOp::AndNot, value, lhs, rhs)
            }
            AndShift(lhs, rhs) -> (value) { ctx.shifted(value, lhs, rhs) }
            Or(lhs, rhs) -> (value) { ctx.bitwise(vector::BitwiseOp::Or, value, lhs, rhs) }
            OrShift(lhs, rhs) -> (value) { ctx.shifted(value, lhs, rhs) }
            Xor(lhs, rhs) -> (value) { ctx.bitwise(vector::BitwiseOp::Xor, value, lhs, rhs) }
            XorShift(lhs, rhs) -> (value) { ctx.shifted(value, lhs, rhs) }
            VectorBinary(lhs, rhs) -> (value) { ctx.vector_binary(value, lhs, rhs) }
            VectorSumAbsoluteDifferences(lhs, rhs) -> (value) {
                ctx.vector_sum_absolute_differences(value, lhs, rhs)
            }
            VectorUabdl(lhs, rhs) -> (value) { ctx.vector_uabdl(value, lhs, rhs) }
            VectorUqshl(input, count) -> (value) { ctx.vector_uqshl(value, input, count) }
            VectorMinPosition(input) -> (value) { ctx.vector_min_position(value, input) }
            VectorTest(lhs, rhs) -> (word) { ctx.vector_test(word, lhs, rhs) }
            VectorSignTest(lhs, rhs) -> (word) { ctx.vector_sign_test(word, lhs, rhs) }
            VectorConstant() -> (value) { ctx.vector_constant(bindings, value) }
            VectorByteMask(input, weights) -> (word) {
                ctx.vector_byte_mask(word, input, weights)
            }
            VectorSignMask(input) -> (word) { ctx.vector_sign_mask(word, input) }
            VectorFpBinary(lhs, rhs) -> (value) { ctx.vector_fp_binary(value, lhs, rhs) }
            VectorFpAddSub(lhs, rhs) -> (value) {
                ctx.vector_fp_add_sub(bindings, value, lhs, rhs)
            }
            VectorFpHorizontal(lhs, rhs) -> (value) {
                ctx.vector_fp_horizontal(value, lhs, rhs)
            }
            VectorFpDot(lhs, rhs) -> (value) { ctx.vector_fp_dot(value, lhs, rhs) }
            VectorFpFma(lhs, rhs, addend) -> (value) {
                ctx.vector_fp_fma(bindings, value, lhs, rhs, addend)
            }
            VectorFpFmaPair(
                lower_lhs,
                lower_rhs,
                lower_addend,
                upper_lhs,
                upper_rhs,
                upper_addend,
            ) -> (lower, upper) {
                ctx.vector_fp_fma_pair(
                    bindings,
                    [lower, upper],
                    [lower_lhs, lower_rhs, lower_addend],
                    [upper_lhs, upper_rhs, upper_addend],
                )
            }
            ScalarFpFma(merge, lhs, rhs, addend) -> (value) {
                ctx.scalar_fp_fma(value, merge, lhs, rhs, addend)
            }
            VectorFpSqrt(input) -> (value) { ctx.vector_fp_sqrt(value, input) }
            ScalarFpSqrt(merge, input) -> (value) { ctx.scalar_fp_sqrt(value, merge, input) }
            VectorFpEstimate(input) -> (value) { ctx.vector_fp_estimate(value, input) }
            ScalarFpEstimate(merge, input) -> (value) {
                ctx.scalar_fp_estimate(value, merge, input)
            }
            VectorFpRound(input) -> (value) { ctx.vector_fp_round(value, input) }
            ScalarFpRound(merge, input) -> (value) { ctx.scalar_fp_round(value, merge, input) }
            VectorFpToSigned(input) -> (value) {
                ctx.vector_fp_to_signed(value, input)
            }
            VectorFpToSignedPair(lower, upper) -> (value) {
                ctx.vector_fp_to_signed_pair(value, lower, upper)
            }
            VectorSignedToFp(input) -> (value) {
                ctx.vector_signed_to_fp(value, input)
            }
            VectorSignedToFpPair(input) -> (lower, upper) {
                ctx.vector_signed_to_fp_pair(lower, upper, input)
            }
            VectorFpWiden(input) -> (value) {
                ctx.vector_fp_widen(value, input)
            }
            VectorFpNarrow(input) -> (value) {
                ctx.vector_fp_narrow(value, input)
            }
            VectorFpNarrowPair(lower, upper) -> (value) {
                ctx.vector_fp_narrow_pair(value, lower, upper)
            }
            VectorFp16ToFp32(input) -> (value) {
                ctx.vector_fp16_to_fp32(value, input)
            }
            VectorFp32ToFp16(input) -> (value) {
                ctx.vector_fp32_to_fp16(value, input, None)
            }
            VectorFp32ToFp16Pair(lower, upper) -> (value) {
                ctx.vector_fp32_to_fp16(value, lower, Some(upper))
            }
            ScalarFpConvert(merge, input) -> (value) {
                ctx.scalar_fp_convert(value, merge, input)
            }
            ScalarSignedToFp(merge, input) -> (value) {
                ctx.scalar_signed_to_fp(value, merge, input)
            }
            ScalarFpToSigned(input) -> (value) {
                ctx.scalar_fp_to_signed(value, input)
            }
            FpCompare(lhs, rhs) -> () { ctx.fp_compare(lhs, rhs) }
            ScalarFpMaskCompare(lhs, rhs) -> (value) {
                ctx.scalar_fp_mask_compare(value, lhs, rhs)
            }
            VectorFpMaskCompare(lhs, rhs) -> (value) {
                ctx.vector_fp_mask_compare(value, lhs, rhs)
            }
            VectorUnary(input) -> (value) { ctx.vector_unary(value, input) }
            VectorNarrow(lhs, rhs) -> (value) { ctx.vector_narrow(value, lhs, rhs) }
            VectorExtend(input) -> (value) { ctx.vector_extend(value, input) }
            VectorHorizontal(lhs, rhs) -> (value) { ctx.vector_horizontal(value, lhs, rhs) }
            VectorExtract(lower, upper) -> (value) { ctx.vector_extract(value, lower, upper) }
            ScalarToVector(input) -> (value) { ctx.scalar_to_vector(value, input) }
            VectorMoveScalar(input) -> (value) { ctx.vector_move_scalar(value, input) }
            VectorBroadcast(input) -> (value) { ctx.vector_broadcast(value, input) }
            VectorBroadcastLane(input) -> (value) { ctx.vector_broadcast_lane(value, input) }
            VectorZero() -> (value) { ctx.vector_zero(value) }
            AesEncryptRound(state, key) -> (value) {
                ctx.aes_round(value, state, key, vector::AesRound::Encrypt)
            }
            AesDecryptRound(state, key) -> (value) {
                ctx.aes_round(value, state, key, vector::AesRound::Decrypt)
            }
            AesMixColumns(input) -> (value) {
                ctx.aes_mix_columns(value, input, false)
            }
            AesInverseMixColumns(input) -> (value) {
                ctx.aes_mix_columns(value, input, true)
            }
            AesKeyGenAssist(input, swizzle) -> (value) {
                ctx.aes_key_gen_assist(value, input, swizzle)
            }
            VectorShuffle(input) -> (value) { ctx.vector_shuffle(value, input) }
            VectorShuffle2(lhs, rhs) -> (value) { ctx.vector_shuffle2(value, lhs, rhs) }
            VectorBlend(lhs, rhs) -> (value) { ctx.vector_blend(value, lhs, rhs) }
            VectorSelect(mask, on_true, on_false) -> (value) {
                ctx.vector_select(value, mask, on_true, on_false)
            }
            VectorTableLookup(table, indices) -> (value) {
                ctx.vector_table_lookup(value, table, indices)
            }
            VectorTableLookup2(first, second, indices) -> (value) {
                ctx.vector_table_lookup2(value, first, second, indices)
            }
            Sha1Rounds(abcd, e, wk) -> (value) { ctx.sha1_rounds(value, abcd, e, wk) }
            Sha1Hash(input) -> (value) { ctx.sha1_hash(value, input) }
            Sha1ScheduleUpdate1(base, input) -> (value) {
                ctx.sha1_schedule(value, base, input)
            }
            Sha256Rounds1(abcd, efgh, wk) -> (value) {
                ctx.sha256_rounds1(value, abcd, efgh, wk)
            }
            Sha256Rounds2(efgh, abcd, wk) -> (value) {
                ctx.sha256_rounds2(value, efgh, abcd, wk)
            }
            Sha256ScheduleUpdate0(base, input) -> (value) {
                ctx.sha256_schedule0(value, base, input)
            }
            Sha256ScheduleUpdate1(base, lower, upper) -> (value) {
                ctx.sha256_schedule1(value, base, lower, upper)
            }
            VectorExtractElement(input) -> (value) {
                ctx.vector_extract_element(value, input)
            }
            VectorInsertElement(base, input) -> (value) {
                ctx.vector_insert_element(value, base, input)
            }
            LoadVectorElement(vector, base, index) -> (value) {
                ctx.load_vector_element(value, vector, base, index)
            }
            VectorGatherLane(vector, mask, base, index) -> (value, mask_value) {
                ctx.vector_gather_lane(value, mask_value, vector, mask, base, index)
            }
            LoadVectorMasked(mask, base, index) -> (value) {
                ctx.load_vector_masked(value, mask, base, index)
            }
            StoreVectorMasked(mask, value, base, index) -> () {
                ctx.store_vector_masked(mask, value, base, index)
            }
            VectorWideningMultiply(lhs, rhs) -> (value) {
                ctx.vector_widening_multiply(value, lhs, rhs)
            }
            VectorPairwiseMadd(unsigned, signed_lower, signed_upper) -> (value) {
                ctx.vector_pairwise_madd(value, unsigned, signed_lower, signed_upper)
            }
            VectorRoundedMultiplyHigh(lhs, rhs) -> (value) {
                ctx.vector_rounded_multiply_high(value, lhs, rhs)
            }
            VectorSign(input, control) -> (value) {
                ctx.vector_sign(value, input, control)
            }
            VectorShift(input, count) -> (value) { ctx.vector_shift(value, input, count) }
            PackedStringCompareImplicit(lhs, rhs) -> (packed) {
                ctx.packed_string_compare_implicit(packed, lhs, rhs)
            }
            PackedStringCompareExplicit(lhs, rhs, lhs_length, rhs_length) -> (packed) {
                ctx.packed_string_compare_explicit(
                    packed,
                    lhs,
                    rhs,
                    lhs_length,
                    rhs_length,
                )
            }
            VectorMaskFromBits(mask) -> (value) {
                ctx.vector_mask_from_bits(value, mask)
            }
            Not(input) -> (value) { ctx.unary(value, input) }
            Neg(input) -> (value) { ctx.unary(value, input) }
            ByteSwap(input) -> (value) { ctx.byte_swap(value, input) }
            BitScanForward(input) -> (value) { ctx.bit_scan(value, input) }
            BitScanReverse(input) -> (value) { ctx.bit_scan(value, input) }
            CountLeadingZeros(input) -> (value) { ctx.count_zeros(value, input) }
            CountTrailingZeros(input) -> (value) { ctx.count_zeros(value, input) }
            PopulationCount(input) -> (value) { ctx.population_count(value, input) }
            RotateLeft(input, count) -> (value) { ctx.rotate(value, input, count) }
            RotateRight(input, count) -> (value) { ctx.rotate(value, input, count) }
            RotateThroughCarry(input, count, carry) -> (value, flags) {
                ctx.rotate_through_carry(value, flags, input, count, carry)
            }
            ShiftLeft(input, count) -> (value) { ctx.shift(value, input, count) }
            ShiftRight(input, count) -> (value) { ctx.shift(value, input, count) }
            ShiftRightSigned(input, count) -> (value) { ctx.shift(value, input, count) }
            ExtractBits(input) -> (value) { ctx.extract_bits(value, input) }
            FunnelShiftLeft(lhs, rhs, count) -> (value) {
                ctx.funnel_shift(value, lhs, rhs, count)
            }
            FunnelShiftRight(lhs, rhs, count) -> (value) {
                ctx.funnel_shift(value, lhs, rhs, count)
            }
            ZeroExtend(input) -> (value) { ctx.resize(value, input) }
            SignExtend(input) -> (value) { ctx.resize(value, input) }
            Truncate(input) -> (value) { ctx.resize(value, input) }
            Extract(input) -> (value) { ctx.extract(value, input) }
            Insert(base, input) -> (value) { ctx.insert(value, base, input) }
            AddWithFlags(lhs, rhs) -> (value) {
                ctx.native_binary(integer::AluOp::Add, value, lhs, rhs)
            }
            SubWithFlags(lhs, rhs) -> (value) {
                ctx.native_binary(integer::AluOp::Sub, value, lhs, rhs)
            }
            AndWithFlags(lhs, rhs) -> (value) {
                ctx.native_binary(integer::AluOp::And, value, lhs, rhs)
            }
            AddNzcv(lhs, rhs) -> () {
                ctx.native_nzcv(integer::AluOp::Add, lhs, rhs)
            }
            SubNzcv(lhs, rhs) -> () {
                ctx.native_nzcv(integer::AluOp::Sub, lhs, rhs)
            }
            TestNz(lhs, rhs) -> () {
                ctx.native_nzcv(integer::AluOp::And, lhs, rhs)
            }
            TestZ(lhs, rhs) -> () {
                ctx.native_zero_test(lhs, rhs)
            }
            Adc(lhs, rhs) -> (value) {
                ctx.native_carry(Some(value), lhs, rhs, false, false)
            }
            AdcWithFlags(lhs, rhs) -> (value) {
                ctx.native_carry(Some(value), lhs, rhs, false, true)
            }
            Sbb(lhs, rhs) -> (value) {
                ctx.native_carry(Some(value), lhs, rhs, true, false)
            }
            SbbWithFlags(lhs, rhs) -> (value) {
                ctx.native_carry(Some(value), lhs, rhs, true, true)
            }
            NarrowAdc(lhs, rhs) -> (value) {
                ctx.narrow_carry(value, lhs, rhs, false)
            }
            NarrowSbb(lhs, rhs) -> (value) {
                ctx.narrow_carry(value, lhs, rhs, true)
            }
            AdcNzcv(lhs, rhs) -> () {
                ctx.native_carry(None, lhs, rhs, false, true)
            }
            SbbNzcv(lhs, rhs) -> () {
                ctx.native_carry(None, lhs, rhs, true, true)
            }
            NarrowAdcNzcv(lhs, rhs, result) -> () {
                ctx.narrow_carry_nzcv(lhs, rhs, result, false)
            }
            NarrowSbbNzcv(lhs, rhs, result) -> () {
                ctx.narrow_carry_nzcv(lhs, rhs, result, true)
            }
            LoadPf() -> (value) { ctx.load_pf(value) }
            StorePf(value) -> () { ctx.store_pf(value) }
            LoadAf() -> (value) { ctx.load_af(value) }
            StoreAf(value) -> () { ctx.store_af(value) }
            LoadNzcv() -> (value) { ctx.load_nzcv(value) }
            StoreNzcv(value) -> () { ctx.store_nzcv(value) }
            InvalidateFlags() -> () { Ok(()) }
            WriteRflags(value, condition) -> () { ctx.write_rflags(value, condition) }
            Icmp(lhs, rhs) -> (value) { ctx.icmp(value, lhs, rhs) }
            SignedMulRflags(lhs, rhs, low) -> (value) {
                ctx.signed_mul_rflags(value, lhs, rhs, low)
            }
            ShiftFlags(result, input, count, previous_pf) -> (pf) {
                ctx.shift_flags(pf, result, input, count, previous_pf)
            }
            RotateFlags(result, count) -> () { ctx.rotate_flags(result, count) }
            NzcvSelect() -> (condition) { ctx.nzcv_select(condition) }
            Parity(raw) -> (condition) { ctx.parity(condition, raw) }
            CarryInvert() -> () { ctx.carry_invert() }
            RmifNzcv(value) -> () { ctx.rmif_nzcv(value) }
            SetSmallNzv(value) -> () { ctx.set_small_nzv(value) }
            AxFlag(inverted_overflow) -> () { ctx.ax_flag(inverted_overflow) }
            Select(condition, taken, skipped) -> (value) {
                ctx.select(value, condition, taken, skipped)
            }
            SelectCmp(lhs, rhs, taken, skipped) -> (value) {
                ctx.select_cmp(value, lhs, rhs, taken, skipped)
            }
            SelectBool(condition, taken, skipped) -> (value) {
                ctx.select_bool(value, condition, taken, skipped)
            }
            SelectTest(lhs, rhs, taken, skipped) -> (value) {
                ctx.select_test(value, lhs, rhs, taken, skipped)
            }
            SelectNzcv(taken, skipped) -> (value) {
                ctx.select_nzcv(value, taken, skipped)
            }
            ConditionalIncrement(input, _zero) -> (value) {
                ctx.conditional_increment(value, input)
            }
            IntToAddress(_input) -> (_address) { Ok(()) }
            AddressToInt(_address) -> (_value) { Ok(()) }
            AddressAdd(base, offset) -> (address) {
                ctx.binary(integer::AluOp::Add, address, base, offset)
            }
            Prefetch(address) -> () { ctx.prefetch(address) }
            AlignmentCheck(address) -> () { ctx.alignment_check(address) }
            TrapIf(condition) -> () { ctx.trap_if(condition) }
            ReadState() -> (value) { ctx.read_state(bindings, value) }
            WriteState(value) -> () { ctx.write_state(bindings, value) }
            SetFpMode(mxcsr) -> () { ctx.set_fp_mode(mxcsr) }
            MergeFpStatus(mxcsr) -> (value) { ctx.merge_fp_status(mxcsr, value) }
            ReadTimestamp() -> (value) { ctx.read_timestamp(value) }
            ReadXcr0() -> (value) { ctx.read_xcr0(bindings, value) }
            ReadRandom() -> (value, success) { ctx.read_random(bindings, value, success) }
            LoadSegmentLimit(selector) -> (limit, success) {
                ctx.load_segment_limit(bindings, limit, success, selector)
            }
            LoadMem(base, index) -> (value) { ctx.load_mem(value, base, index) }
            LoadSignedMem(base, index) -> (value) { ctx.load_signed_mem(value, base, index) }
            LoadMemPair(base, index) -> (low, high) {
                ctx.load_mem_pair(low, high, base, index)
            }
            StoreMem(value, base, index) -> () { ctx.store_mem(value, base, index) }
            StoreMemPair(low, high, base, index) -> () {
                ctx.store_mem_pair(low, high, base, index)
            }
            StoreMemIf(condition, value, base, index) -> () {
                ctx.store_mem_if(condition, value, base, index)
            }
            Push(value, address) -> (next_address, stored_value) {
                ctx.push(next_address, stored_value, value, address)
            }
            Pop(address) -> (next_address, value) {
                ctx.pop(next_address, value, address)
            }
            AtomicAddMem(input, base, index) -> (previous) {
                ctx.atomic_mem(bindings, memory::AtomicOp::Add, previous, input, base, index)
            }
            AtomicSubMem(input, base, index) -> (previous) {
                ctx.atomic_mem(bindings, memory::AtomicOp::Sub, previous, input, base, index)
            }
            AtomicAndMem(input, base, index) -> (previous) {
                ctx.atomic_mem(bindings, memory::AtomicOp::And, previous, input, base, index)
            }
            AtomicOrMem(input, base, index) -> (previous) {
                ctx.atomic_mem(bindings, memory::AtomicOp::Or, previous, input, base, index)
            }
            AtomicXorMem(input, base, index) -> (previous) {
                ctx.atomic_mem(bindings, memory::AtomicOp::Xor, previous, input, base, index)
            }
            AtomicNegMem(base, index) -> (previous) {
                ctx.atomic_neg_mem(bindings, previous, base, index)
            }
            AtomicExchangeMem(input, base, index) -> (previous) {
                ctx.exchange_mem(bindings, previous, input, base, index)
            }
            AtomicCompareExchangeMem(expected, replacement, base, index) -> (previous) {
                ctx.compare_exchange_mem(bindings, previous, expected, replacement, base, index)
            }
            AtomicCompareExchangePairMem(
                expected_low,
                expected_high,
                replacement_low,
                replacement_high,
                base,
                index,
            ) -> (previous_low, previous_high) {
                ctx.compare_exchange_pair_mem(
                    previous_low,
                    previous_high,
                    expected_low,
                    expected_high,
                    replacement_low,
                    replacement_high,
                    base,
                    index,
                )
            }
            StringLoad(address, previous, count, step, segment_base) -> (next_address, value) {
                ctx.string_load(next_address, value, address, previous, count, step, segment_base)
            }
            StringStore(address, value, count, step) -> (next_address, next_count) {
                ctx.string_store(next_address, next_count, address, value, count, step)
            }
            StringCopy(source_address, destination_address, count, step, segment_base) -> (next_source, next_destination, next_count) {
                ctx.string_copy(
                    next_source,
                    next_destination,
                    next_count,
                    source_address,
                    destination_address,
                    count,
                    step,
                    segment_base,
                )
            }
            StringScan(address, value, count, step) -> (next_address, next_count) {
                ctx.string_scan(next_address, next_count, address, value, count, step)
            }
            StringCompare(source_address, destination_address, count, step, segment_base) -> (next_source, next_destination, next_count) {
                ctx.string_compare(
                    next_source,
                    next_destination,
                    next_count,
                    source_address,
                    destination_address,
                    count,
                    step,
                    segment_base,
                )
            }
            CacheLine(address) -> () { ctx.cache_line(address) }
            Fence() -> () { ctx.fence() }
            X87Push(value) -> () { ctx.x87_push(bindings, value) }
            X87PushConstant() -> () { ctx.x87_push_constant(bindings) }
            X87CopyPush() -> () { ctx.x87_copy_push(bindings) }
            X87BinaryValue(target, target_valid, value, valid) -> (result) {
                ctx.x87_binary_value(bindings, target, target_valid, value, valid, result)
            }
            X87BinaryInteger(value) -> () { ctx.x87_binary_integer(bindings, value) }
            X87CompareStack() -> (flags) { ctx.x87_compare_stack(bindings, flags) }
            X87CompareValue(value) -> (flags) { ctx.x87_compare_value(bindings, value, flags) }
            X87CompareInteger(value) -> (flags) { ctx.x87_compare_integer(bindings, value, flags) }
            X87SetCondition(flags) -> () { ctx.x87_set_condition(bindings, flags) }
            X87StoreStack() -> () { ctx.x87_store_stack(bindings) }
            X87StoreMemory(address) -> () { ctx.x87_store_memory(bindings, address) }
            X87LoadExtended(address) -> () { ctx.x87_load_extended(bindings, address) }
            X87LoadPackedBcd(address) -> () { ctx.x87_load_packed_bcd(bindings, address) }
            X87StoreExtended(address) -> () { ctx.x87_store_extended(bindings, address) }
            X87StorePackedBcd(address) -> () { ctx.x87_store_packed_bcd(bindings, address) }
            X87LoadEnvironment(address) -> (control) {
                ctx.x87_load_environment(bindings, address, control)
            }
            X87LoadInteger(value) -> () { ctx.x87_load_integer(bindings, value) }
            X87StoreInteger(address) -> () { ctx.x87_store_integer(bindings, address) }
            X87Stack() -> () { ctx.x87_stack(bindings) }
            X87ClearTags() -> () { ctx.x87_clear_tags(bindings) }
            MmxRead() -> (value) { ctx.mmx_read(bindings, value) }
            MmxWrite(value) -> () { ctx.mmx_write(bindings, value) }
            X87ReadStack() -> (value, valid) { ctx.x87_read_stack(bindings, value, valid) }
            X87ReadStatus() -> (value, active) {
                ctx.x87_read_status(bindings, value, active)
            }
            X87ReadTagWord() -> (value) { ctx.x87_read_tag_word(bindings, value) }
            X87WriteControl(value) -> () { ctx.x87_write_control(bindings, value) }
            X87CheckExceptions(active) -> () { ctx.x87_check_exceptions(active) }
            X87ClearExceptions() -> () { ctx.x87_clear_exceptions(bindings) }
            X87Initialize() -> () { ctx.x87_initialize(bindings) }
            X87ConditionalMove(condition) -> () { ctx.x87_conditional_move(bindings, condition) }
            X87Complex() -> () { ctx.x87_complex(bindings) }
            X87Unary() -> () { ctx.x87_unary(bindings) }
            X87Test() -> (flags) { ctx.x87_test(bindings, flags) }
            ScalarF64Binary(lhs, rhs) -> (result) { ctx.scalar_f64_binary(lhs, rhs, result) }
            ScalarF64Unary(input) -> (result) { ctx.scalar_f64_unary(input, result) }
            F32ToF64(input) -> (result) { ctx.f32_to_f64(input, result) }
            F64ToF32(input) -> (result) { ctx.f64_to_f32(input, result) }
            I64ToF64(input) -> (result) { ctx.i64_to_f64(input, result) }
            ScalarF64Const() -> (result) { ctx.scalar_f64_const(result) }
            ScalarF64Compare(lhs, rhs) -> (flags) {
                ctx.scalar_f64_compare(bindings, lhs, rhs, flags)
            }
            ScalarF64Select(condition, taken, skipped) -> (result) {
                ctx.scalar_f64_select(condition, taken, skipped, result)
            }
            ScalarF64ToInt(input) -> (result) { ctx.scalar_f64_to_int(input, result) }
            X87WindowGuard() -> (failed) { ctx.x87_window_guard(bindings, failed) }
            X87ReadRelative() -> (value) { ctx.x87_read_relative(bindings, value) }
            X87WriteRelative(value) -> () { ctx.x87_write_relative(bindings, value) }
            X87CommitMeta() -> () { ctx.x87_commit_meta(bindings) }
            X87ReadRelativeExt80() -> (value) { ctx.x87_read_relative_ext80(bindings, value) }
            X87WriteRelativeExt80(value) -> () { ctx.x87_write_relative_ext80(bindings, value) }
            Ext80Const() -> (result) { ctx.ext80_const(result) }
            F64ToExt80(input) -> (result) { ctx.f64_to_ext80(input, result) }
            I64ToExt80(input) -> (result) { ctx.i64_to_ext80(input, result) }
            Ext80ToF32(input) -> (result) { ctx.ext80_to_f32(input, result) }
            Ext80ToF64(input) -> (result) { ctx.ext80_to_f64(input, result) }
            Ext80ToInt(input) -> (result) { ctx.ext80_to_int(input, result) }
            Ext80Unary(input) -> (result) { ctx.ext80_unary(bindings, input, result) }
            Ext80Binary(lhs, rhs) -> (result) { ctx.ext80_binary(bindings, lhs, rhs, result) }
            Ext80Compare(lhs, rhs) -> (flags) { ctx.ext80_compare(bindings, lhs, rhs, flags) }
            Ext80Select(condition, taken, skipped) -> (result) {
                ctx.ext80_select(condition, taken, skipped, result)
            }
            ScalarF64FixNan(value, lhs, rhs) -> (result) {
                ctx.scalar_f64_fix_nan(value, lhs, rhs, result)
            }
        }
        unsupported {}
        })
    };
    if result.is_ok()
        && let Some(register) = saved_nzcv
    {
        jit!(&mut emitter.writer; msr S3_3_C4_C2_0, X(register.index()))?;
    }
    emitter.enter_terminator();
    result.map_err(|error| {
        error.at(LoweringSite::Instruction {
            inst,
            opcode: instruction.opcode(),
        })
    })
}
