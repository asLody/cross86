use iced_x86::{Code, Mnemonic, OpCodeOperandKind};

use super::{
    DescriptorTableSem, InstClass, LegacyAdjustSem, TimestampSem, X87LoadSem, operands::Operands,
};

pub(super) fn classify(
    code: Code,
    mnemonic: Mnemonic,
    operands: Operands<'_>,
) -> Option<InstClass> {
    use InstClass::*;

    if matches!(
        code,
        Code::Mov_rm16_Sreg | Code::Mov_r32m16_Sreg | Code::Mov_r64m16_Sreg
    ) {
        return Some(ReadSegmentSelector);
    }
    match code {
        Code::Sgdt_m1632_16 | Code::Sgdt_m1632 => {
            return Some(DescriptorTableStore(DescriptorTableSem::Gdt32));
        }
        Code::Sidt_m1632_16 | Code::Sidt_m1632 => {
            return Some(DescriptorTableStore(DescriptorTableSem::Idt32));
        }
        Code::Sgdt_m1664 => return Some(DescriptorTableStore(DescriptorTableSem::Gdt64)),
        Code::Sidt_m1664 => return Some(DescriptorTableStore(DescriptorTableSem::Idt64)),
        Code::Lsl_r16_rm16 | Code::Lsl_r32_r32m16 | Code::Lsl_r64_r64m16 => {
            return Some(LoadSegmentLimit);
        }
        Code::Arpl_rm16_r16 | Code::Arpl_r32m16_r32 => return Some(Arpl),
        Code::Bound_r16_m1616 | Code::Bound_r32_m3232 => return Some(Bound),
        Code::Aaa => return Some(LegacyAdjust(LegacyAdjustSem::Aaa)),
        Code::Aad_imm8 => return Some(LegacyAdjust(LegacyAdjustSem::Aad)),
        Code::Aam_imm8 => return Some(LegacyAdjust(LegacyAdjustSem::Aam)),
        Code::Aas => return Some(LegacyAdjust(LegacyAdjustSem::Aas)),
        Code::Daa => return Some(LegacyAdjust(LegacyAdjustSem::Daa)),
        Code::Das => return Some(LegacyAdjust(LegacyAdjustSem::Das)),
        Code::Salc => return Some(LegacyAdjust(LegacyAdjustSem::Salc)),
        Code::Rdsspd_r32 | Code::Rdsspq_r64 => return Some(ReadShadowStackPointer),
        Code::Rstorssp_m64 | Code::Saveprevssp | Code::Incsspd_r32 | Code::Incsspq_r64 => {
            return Some(Nop);
        }
        Code::Wrssd_m32_r32 | Code::Wrssq_m64_r64 => return Some(Mov),
        Code::Umonitor_r16 | Code::Umonitor_r32 | Code::Umonitor_r64 => return Some(Umonitor),
        Code::Umwait_r32 | Code::Umwait_r64 => return Some(Umwait),
        Code::Tpause_r32 | Code::Tpause_r64 => return Some(Tpause),
        _ => {}
    }

    Some(match mnemonic {
        Mnemonic::Nop | Mnemonic::Reservednop | Mnemonic::Endbr32 | Mnemonic::Endbr64 => Nop,
        Mnemonic::Wait => Wait,
        Mnemonic::Fneni
        | Mnemonic::Feni
        | Mnemonic::Fndisi
        | Mnemonic::Fdisi
        | Mnemonic::Fnsetpm
        | Mnemonic::Fsetpm
        | Mnemonic::Frstpm
            if operands.count() == 0 =>
        {
            Nop
        }
        Mnemonic::Pause if operands.count() == 0 => ProcessorYield,
        Mnemonic::Rdtsc => ReadTimestamp(TimestampSem::Counter),
        Mnemonic::Rdtscp => ReadTimestamp(TimestampSem::CounterAux),
        Mnemonic::Rdpid
            if operands.count() == 1 && matches!(operands.register(0), Some(32 | 64)) =>
        {
            ReadProcessorId
        }
        Mnemonic::Xlatb if code == Code::Xlat_m8 => Xlat,
        Mnemonic::Rdfsbase
            if operands.count() == 1 && matches!(operands.register(0), Some(32 | 64)) =>
        {
            ReadSegmentBase(aarch64_ir::StateSlot::FsBase)
        }
        Mnemonic::Rdgsbase
            if operands.count() == 1 && matches!(operands.register(0), Some(32 | 64)) =>
        {
            ReadSegmentBase(aarch64_ir::StateSlot::GsBase)
        }
        Mnemonic::Wrfsbase
            if operands.count() == 1 && matches!(operands.register(0), Some(32 | 64)) =>
        {
            WriteSegmentBase(aarch64_ir::StateSlot::FsBase)
        }
        Mnemonic::Wrgsbase
            if operands.count() == 1 && matches!(operands.register(0), Some(32 | 64)) =>
        {
            WriteSegmentBase(aarch64_ir::StateSlot::GsBase)
        }
        Mnemonic::Crc32
            if operands.count() == 2
                && matches!(
                    (operands.register(0), operands.scalar(1)),
                    (Some(32), Some(8 | 16 | 32)) | (Some(64), Some(8 | 64))
                ) =>
        {
            Crc32
        }
        Mnemonic::Rdrand
            if operands.count() == 1 && matches!(operands.register(0), Some(16 | 32 | 64)) =>
        {
            Random(aarch64_ir::RandomKind::Random)
        }
        Mnemonic::Rdseed
            if operands.count() == 1 && matches!(operands.register(0), Some(16 | 32 | 64)) =>
        {
            Random(aarch64_ir::RandomKind::Seed)
        }
        Mnemonic::Lahf => Lahf,
        Mnemonic::Sahf => Sahf,
        Mnemonic::Clc => ClearCarry,
        Mnemonic::Stc => SetCarry,
        Mnemonic::Cmc => ComplementCarry,
        Mnemonic::Cld => ClearDirection,
        Mnemonic::Std => SetDirection,
        Mnemonic::Lfence if operands.count() == 0 => Fence(aarch64_ir::FenceKind::Load),
        Mnemonic::Sfence if operands.count() == 0 => Fence(aarch64_ir::FenceKind::Store),
        Mnemonic::Mfence if operands.count() == 0 => Fence(aarch64_ir::FenceKind::Full),
        Mnemonic::Clflush if operands.count() == 1 && operands.is_memory(0) => {
            CacheLine(aarch64_ir::CacheLineOp::CleanInvalidateSync)
        }
        Mnemonic::Clflushopt if operands.count() == 1 && operands.is_memory(0) => {
            CacheLine(aarch64_ir::CacheLineOp::CleanInvalidate)
        }
        Mnemonic::Clwb if operands.count() == 1 && operands.is_memory(0) => {
            CacheLine(aarch64_ir::CacheLineOp::Clean)
        }
        Mnemonic::Fldcw if operands.count() == 1 && operands.is_memory(0) => LoadX87Control,
        Mnemonic::Fnstcw | Mnemonic::Fstcw if operands.count() == 1 && operands.is_memory(0) => {
            StoreX87Control
        }
        Mnemonic::Fldenv if operands.count() == 1 && operands.is_memory(0) => LoadX87Environment,
        Mnemonic::Fnstenv | Mnemonic::Fstenv if operands.count() == 1 && operands.is_memory(0) => {
            StoreX87Environment
        }
        Mnemonic::Ldmxcsr | Mnemonic::Vldmxcsr
            if operands.count() == 1 && operands.is_memory(0) && operands.scalar(0) == Some(32) =>
        {
            LoadMxcsr
        }
        Mnemonic::Stmxcsr | Mnemonic::Vstmxcsr
            if operands.count() == 1 && operands.is_memory(0) && operands.scalar(0) == Some(32) =>
        {
            StoreMxcsr
        }
        Mnemonic::Emms | Mnemonic::Femms if operands.count() == 0 => ClearMmxState,
        Mnemonic::Fbld if operands.count() == 1 && operands.is_memory(0) => {
            X87Load(X87LoadSem::PackedBcd)
        }
        Mnemonic::Fld if operands.count() == 1 && operands.is_memory(0) => {
            match operands.scalar(0) {
                Some(32) => X87Load(X87LoadSem::Float32),
                Some(64) => X87Load(X87LoadSem::Float64),
                Some(80) => X87Load(X87LoadSem::Float80),
                _ => return None,
            }
        }
        Mnemonic::Fld
            if operands.count() == 1 && operands.kind(0) == Some(OpCodeOperandKind::sti_opcode) =>
        {
            X87Load(X87LoadSem::Stack)
        }
        Mnemonic::Fild
            if operands.count() == 1
                && operands.is_memory(0)
                && matches!(operands.scalar(0), Some(16 | 32 | 64)) =>
        {
            X87LoadInteger
        }
        Mnemonic::Fldz if operands.count() == 0 => X87Load(X87LoadSem::Zero),
        Mnemonic::Fld1 if operands.count() == 0 => X87Load(X87LoadSem::One),
        Mnemonic::Fldl2t if operands.count() == 0 => X87Load(X87LoadSem::Log2Ten),
        Mnemonic::Fldl2e if operands.count() == 0 => X87Load(X87LoadSem::Log2E),
        Mnemonic::Fldpi if operands.count() == 0 => X87Load(X87LoadSem::Pi),
        Mnemonic::Fldlg2 if operands.count() == 0 => X87Load(X87LoadSem::Log10Two),
        Mnemonic::Fldln2 if operands.count() == 0 => X87Load(X87LoadSem::LnTwo),
        Mnemonic::Fxch if is_x87_stack_compare(operands) => X87Stack(super::X87StackSem::Exchange),
        Mnemonic::Ffree if is_x87_stack_operand(operands) => X87Stack(super::X87StackSem::Free),
        Mnemonic::Ffreep if is_x87_stack_operand(operands) => X87Stack(super::X87StackSem::FreePop),
        Mnemonic::Fincstp if operands.count() == 0 => X87Stack(super::X87StackSem::Increment),
        Mnemonic::Fdecstp if operands.count() == 0 => X87Stack(super::X87StackSem::Decrement),
        Mnemonic::Fnop if operands.count() == 0 => Nop,
        Mnemonic::Fclex | Mnemonic::Fnclex if operands.count() == 0 => ClearX87Exceptions,
        Mnemonic::Finit | Mnemonic::Fninit if operands.count() == 0 => InitializeX87,
        Mnemonic::Fcmovb if is_x87_stack_compare(operands) => {
            X87ConditionalMove(aarch64_ir::ConditionCode::Below)
        }
        Mnemonic::Fcmove if is_x87_stack_compare(operands) => {
            X87ConditionalMove(aarch64_ir::ConditionCode::Equal)
        }
        Mnemonic::Fcmovbe if is_x87_stack_compare(operands) => {
            X87ConditionalMove(aarch64_ir::ConditionCode::BelowOrEqual)
        }
        Mnemonic::Fcmovu if is_x87_stack_compare(operands) => {
            X87ConditionalMove(aarch64_ir::ConditionCode::Parity)
        }
        Mnemonic::Fcmovnb if is_x87_stack_compare(operands) => {
            X87ConditionalMove(aarch64_ir::ConditionCode::AboveOrEqual)
        }
        Mnemonic::Fcmovne if is_x87_stack_compare(operands) => {
            X87ConditionalMove(aarch64_ir::ConditionCode::NotEqual)
        }
        Mnemonic::Fcmovnbe if is_x87_stack_compare(operands) => {
            X87ConditionalMove(aarch64_ir::ConditionCode::Above)
        }
        Mnemonic::Fcmovnu if is_x87_stack_compare(operands) => {
            X87ConditionalMove(aarch64_ir::ConditionCode::NotParity)
        }
        Mnemonic::Fchs if operands.count() == 0 => X87Unary(super::X87UnarySem::Negate),
        Mnemonic::Fabs if operands.count() == 0 => X87Unary(super::X87UnarySem::Absolute),
        Mnemonic::Ftst if operands.count() == 0 => X87Test,
        Mnemonic::Fadd | Mnemonic::Faddp if is_x87_binary_operand(operands) => {
            X87Binary(super::X87BinarySem::Add)
        }
        Mnemonic::Fmul | Mnemonic::Fmulp if is_x87_binary_operand(operands) => {
            X87Binary(super::X87BinarySem::Multiply)
        }
        Mnemonic::Fsub | Mnemonic::Fsubp if is_x87_binary_operand(operands) => {
            X87Binary(super::X87BinarySem::Subtract)
        }
        Mnemonic::Fsubr | Mnemonic::Fsubrp if is_x87_binary_operand(operands) => {
            X87Binary(super::X87BinarySem::SubtractReverse)
        }
        Mnemonic::Fdiv | Mnemonic::Fdivp if is_x87_binary_operand(operands) => {
            X87Binary(super::X87BinarySem::Divide)
        }
        Mnemonic::Fdivr | Mnemonic::Fdivrp if is_x87_binary_operand(operands) => {
            X87Binary(super::X87BinarySem::DivideReverse)
        }
        Mnemonic::Fiadd if is_x87_integer_arithmetic_memory(operands) => {
            X87IntegerBinary(super::X87BinarySem::Add)
        }
        Mnemonic::Fimul if is_x87_integer_arithmetic_memory(operands) => {
            X87IntegerBinary(super::X87BinarySem::Multiply)
        }
        Mnemonic::Fisub if is_x87_integer_arithmetic_memory(operands) => {
            X87IntegerBinary(super::X87BinarySem::Subtract)
        }
        Mnemonic::Fisubr if is_x87_integer_arithmetic_memory(operands) => {
            X87IntegerBinary(super::X87BinarySem::SubtractReverse)
        }
        Mnemonic::Fidiv if is_x87_integer_arithmetic_memory(operands) => {
            X87IntegerBinary(super::X87BinarySem::Divide)
        }
        Mnemonic::Fidivr if is_x87_integer_arithmetic_memory(operands) => {
            X87IntegerBinary(super::X87BinarySem::DivideReverse)
        }
        Mnemonic::Fcom if is_x87_compare_operand(operands) => {
            X87StatusCompare(super::X87StatusCompareSem::Signaling)
        }
        Mnemonic::Fcomp if is_x87_compare_operand(operands) => {
            X87StatusCompare(super::X87StatusCompareSem::SignalingPop)
        }
        Mnemonic::Ficom if is_x87_integer_arithmetic_memory(operands) => {
            X87IntegerStatusCompare(super::X87StatusCompareSem::Signaling)
        }
        Mnemonic::Ficomp if is_x87_integer_arithmetic_memory(operands) => {
            X87IntegerStatusCompare(super::X87StatusCompareSem::SignalingPop)
        }
        Mnemonic::Fcompp if operands.count() == 0 => {
            X87StatusCompare(super::X87StatusCompareSem::SignalingPopTwice)
        }
        Mnemonic::Fucom if is_x87_stack_compare(operands) => {
            X87StatusCompare(super::X87StatusCompareSem::Quiet)
        }
        Mnemonic::Fucomp if is_x87_stack_compare(operands) => {
            X87StatusCompare(super::X87StatusCompareSem::QuietPop)
        }
        Mnemonic::Fucompp if operands.count() == 0 => {
            X87StatusCompare(super::X87StatusCompareSem::QuietPopTwice)
        }
        Mnemonic::Fucomi if is_x87_stack_compare(operands) => {
            X87Compare(super::X87CompareSem::Quiet)
        }
        Mnemonic::Fucomip if is_x87_stack_compare(operands) => {
            X87Compare(super::X87CompareSem::QuietPop)
        }
        Mnemonic::Fcomi if is_x87_stack_compare(operands) => {
            X87Compare(super::X87CompareSem::Signaling)
        }
        Mnemonic::Fcomip if is_x87_stack_compare(operands) => {
            X87Compare(super::X87CompareSem::SignalingPop)
        }
        Mnemonic::Fbstp if operands.count() == 1 && operands.is_memory(0) => {
            X87Store(super::X87StoreSem::PackedBcd)
        }
        Mnemonic::Fst if is_x87_stack_operand(operands) || is_x87_float_memory(operands) => {
            X87Store(super::X87StoreSem::Store)
        }
        Mnemonic::Fstp | Mnemonic::Fstpnce
            if is_x87_stack_operand(operands) || is_x87_float_memory(operands) =>
        {
            X87Store(super::X87StoreSem::StorePop)
        }
        Mnemonic::Fist if is_x87_integer_memory(operands) => {
            X87StoreInteger(super::X87IntegerStoreSem::Store)
        }
        Mnemonic::Fistp if is_x87_integer_memory(operands) => {
            X87StoreInteger(super::X87IntegerStoreSem::StorePop)
        }
        Mnemonic::Fisttp if is_x87_integer_memory(operands) => {
            X87StoreInteger(super::X87IntegerStoreSem::TruncatePop)
        }
        Mnemonic::Fnstsw
        | Mnemonic::Fstsw
        | Mnemonic::Fnstdw
        | Mnemonic::Fstdw
        | Mnemonic::Fnstsg
        | Mnemonic::Fstsg
            if operands.count() == 1
                && (operands.register(0) == Some(16)
                    || (operands.is_memory(0) && operands.scalar(0) == Some(16))) =>
        {
            X87StoreStatus
        }
        Mnemonic::Fsin if operands.count() == 0 => X87Complex(aarch64_ir::X87ComplexOp::Sine),
        Mnemonic::Fcos if operands.count() == 0 => X87Complex(aarch64_ir::X87ComplexOp::Cosine),
        Mnemonic::Fsincos if operands.count() == 0 => {
            X87Complex(aarch64_ir::X87ComplexOp::SineCosine)
        }
        Mnemonic::Fptan if operands.count() == 0 => {
            X87Complex(aarch64_ir::X87ComplexOp::PartialTangent)
        }
        Mnemonic::Fpatan if operands.count() == 0 => {
            X87Complex(aarch64_ir::X87ComplexOp::PartialArctangent)
        }
        Mnemonic::Fyl2x if operands.count() == 0 => X87Complex(aarch64_ir::X87ComplexOp::Yl2x),
        Mnemonic::Fyl2xp1 if operands.count() == 0 => X87Complex(aarch64_ir::X87ComplexOp::Yl2xp1),
        Mnemonic::F2xm1 if operands.count() == 0 => {
            X87Complex(aarch64_ir::X87ComplexOp::TwoToXMinusOne)
        }
        Mnemonic::Fprem if operands.count() == 0 => X87Complex(aarch64_ir::X87ComplexOp::Remainder),
        Mnemonic::Fprem1 if operands.count() == 0 => {
            X87Complex(aarch64_ir::X87ComplexOp::Remainder1)
        }
        Mnemonic::Fscale if operands.count() == 0 => X87Complex(aarch64_ir::X87ComplexOp::Scale),
        Mnemonic::Fxtract if operands.count() == 0 => X87Complex(aarch64_ir::X87ComplexOp::Extract),
        Mnemonic::Fxam if operands.count() == 0 => X87Complex(aarch64_ir::X87ComplexOp::Examine),
        Mnemonic::Fsqrt if operands.count() == 0 => {
            X87Complex(aarch64_ir::X87ComplexOp::SquareRoot)
        }
        Mnemonic::Frndint if operands.count() == 0 => {
            X87Complex(aarch64_ir::X87ComplexOp::RoundToInteger)
        }
        Mnemonic::Prefetch if operands.count() == 1 && operands.is_memory(0) => {
            Prefetch(aarch64_ir::PrefetchKind::LoadL1Keep)
        }
        Mnemonic::Prefetchnta if operands.count() == 1 && operands.is_memory(0) => {
            Prefetch(aarch64_ir::PrefetchKind::LoadL1Stream)
        }
        Mnemonic::Prefetcht0 if operands.count() == 1 && operands.is_memory(0) => {
            Prefetch(aarch64_ir::PrefetchKind::LoadL1Keep)
        }
        Mnemonic::Prefetcht1 if operands.count() == 1 && operands.is_memory(0) => {
            Prefetch(aarch64_ir::PrefetchKind::LoadL2Keep)
        }
        Mnemonic::Prefetcht2 if operands.count() == 1 && operands.is_memory(0) => {
            Prefetch(aarch64_ir::PrefetchKind::LoadL3Keep)
        }
        Mnemonic::Prefetchw if operands.count() == 1 && operands.is_memory(0) => {
            Prefetch(aarch64_ir::PrefetchKind::StoreL1Keep)
        }
        Mnemonic::Prefetchwt1 if operands.count() == 1 && operands.is_memory(0) => {
            Prefetch(aarch64_ir::PrefetchKind::StoreL2Keep)
        }
        Mnemonic::Prefetchit0 if operands.count() == 1 && operands.is_memory(0) => {
            Prefetch(aarch64_ir::PrefetchKind::InstructionL1Keep)
        }
        Mnemonic::Prefetchit1 if operands.count() == 1 && operands.is_memory(0) => {
            Prefetch(aarch64_ir::PrefetchKind::InstructionL2Keep)
        }
        Mnemonic::Vzeroall => VectorZeroAll,
        Mnemonic::Vzeroupper => VectorZeroUpper,
        Mnemonic::Lodsb => StringLoad(aarch64_ir::AccessSize::Byte),
        Mnemonic::Lodsw => StringLoad(aarch64_ir::AccessSize::Word),
        Mnemonic::Lodsd => StringLoad(aarch64_ir::AccessSize::Dword),
        Mnemonic::Lodsq => StringLoad(aarch64_ir::AccessSize::Qword),
        Mnemonic::Stosb => StringStore(aarch64_ir::AccessSize::Byte),
        Mnemonic::Stosw => StringStore(aarch64_ir::AccessSize::Word),
        Mnemonic::Stosd => StringStore(aarch64_ir::AccessSize::Dword),
        Mnemonic::Stosq => StringStore(aarch64_ir::AccessSize::Qword),
        Mnemonic::Scasb => StringScan(aarch64_ir::AccessSize::Byte),
        Mnemonic::Scasw => StringScan(aarch64_ir::AccessSize::Word),
        Mnemonic::Scasd => StringScan(aarch64_ir::AccessSize::Dword),
        Mnemonic::Scasq => StringScan(aarch64_ir::AccessSize::Qword),
        Mnemonic::Cmpsb if operands.is_string_memory(0) && operands.is_string_memory(1) => {
            StringCompare(aarch64_ir::AccessSize::Byte)
        }
        Mnemonic::Cmpsw if operands.is_string_memory(0) && operands.is_string_memory(1) => {
            StringCompare(aarch64_ir::AccessSize::Word)
        }
        Mnemonic::Cmpsd if operands.is_string_memory(0) && operands.is_string_memory(1) => {
            StringCompare(aarch64_ir::AccessSize::Dword)
        }
        Mnemonic::Cmpsq if operands.is_string_memory(0) && operands.is_string_memory(1) => {
            StringCompare(aarch64_ir::AccessSize::Qword)
        }
        Mnemonic::Movsb if operands.is_string_memory(0) && operands.is_string_memory(1) => {
            StringCopy(aarch64_ir::AccessSize::Byte)
        }
        Mnemonic::Movsw if operands.is_string_memory(0) && operands.is_string_memory(1) => {
            StringCopy(aarch64_ir::AccessSize::Word)
        }
        Mnemonic::Movsd if operands.is_string_memory(0) && operands.is_string_memory(1) => {
            StringCopy(aarch64_ir::AccessSize::Dword)
        }
        Mnemonic::Movsq if operands.is_string_memory(0) && operands.is_string_memory(1) => {
            StringCopy(aarch64_ir::AccessSize::Qword)
        }
        Mnemonic::Lea
            if operands.count() == 2 && operands.register(0).is_some() && operands.is_memory(1) =>
        {
            Lea
        }
        Mnemonic::Mov
            if operands.count() == 2
                && operands.scalar(0).is_some()
                && (operands.same_scalar_width(0, 1) || operands.is_immediate(1)) =>
        {
            Mov
        }
        Mnemonic::Xchg
            if operands.count() == 2
                && operands.same_scalar_width(0, 1)
                && (operands.register(0).is_some() || operands.is_memory(0))
                && (operands.register(1).is_some() || operands.is_memory(1))
                && !(operands.is_memory(0) && operands.is_memory(1)) =>
        {
            Exchange
        }
        Mnemonic::Lddqu | Mnemonic::Vlddqu if operands.is_xmm_memory_load() => Mov,
        Mnemonic::Vlddqu if operands.is_ymm_memory_load() => VectorMove256,
        Mnemonic::Movaps
        | Mnemonic::Movapd
        | Mnemonic::Movups
        | Mnemonic::Movupd
        | Mnemonic::Movdqa
        | Mnemonic::Movdqu
        | Mnemonic::Vmovaps
        | Mnemonic::Vmovapd
        | Mnemonic::Vmovups
        | Mnemonic::Vmovupd
        | Mnemonic::Vmovdqa
        | Mnemonic::Vmovdqu
            if operands.is_full_xmm_move() =>
        {
            Mov
        }
        Mnemonic::Vmovaps
        | Mnemonic::Vmovapd
        | Mnemonic::Vmovups
        | Mnemonic::Vmovupd
        | Mnemonic::Vmovdqa
        | Mnemonic::Vmovdqu
            if operands.is_full_ymm_move() =>
        {
            VectorMove256
        }
        Mnemonic::Movnti
            if operands.count() == 2
                && operands.is_memory(0)
                && matches!(operands.register(1), Some(32 | 64)) =>
        {
            StoreNonTemporal
        }
        Mnemonic::Movntss | Mnemonic::Movntsd
            if operands.count() == 2
                && operands.is_memory(0)
                && operands.kind(1) == Some(OpCodeOperandKind::xmm_reg) =>
        {
            StoreNonTemporal
        }
        Mnemonic::Movntdqa | Mnemonic::Vmovntdqa
            if operands.is_xmm_memory_load() || operands.is_ymm_memory_load() =>
        {
            VectorLoadNonTemporal
        }
        Mnemonic::Movntdq
        | Mnemonic::Movntpd
        | Mnemonic::Movntps
        | Mnemonic::Vmovntdq
        | Mnemonic::Vmovntpd
        | Mnemonic::Vmovntps
            if operands.is_vector_memory_store() =>
        {
            VectorStoreNonTemporal
        }
        Mnemonic::Movq | Mnemonic::Movd
            if matches!(
                (operands.kind(0), operands.kind(1)),
                (
                    Some(OpCodeOperandKind::mm_reg),
                    Some(
                        OpCodeOperandKind::mm_or_mem
                            | OpCodeOperandKind::mm_rm
                            | OpCodeOperandKind::r32_or_mem
                            | OpCodeOperandKind::r64_or_mem
                    )
                ) | (
                    Some(
                        OpCodeOperandKind::mm_or_mem
                            | OpCodeOperandKind::mm_rm
                            | OpCodeOperandKind::r32_or_mem
                            | OpCodeOperandKind::r64_or_mem
                    ),
                    Some(OpCodeOperandKind::mm_reg)
                )
            ) =>
        {
            MmxMove
        }
        Mnemonic::Vmaskmovps | Mnemonic::Vpmaskmovd if operands.count() == 3 => {
            VectorMaskedMove(aarch64_ir::ElementSize::I32)
        }
        Mnemonic::Vmaskmovpd | Mnemonic::Vpmaskmovq if operands.count() == 3 => {
            VectorMaskedMove(aarch64_ir::ElementSize::I64)
        }
        Mnemonic::Vpgatherdd | Mnemonic::Vgatherdps if operands.count() == 3 => VectorGather(
            match aarch64_ir::VectorGatherOp::new(
                aarch64_ir::ElementSize::I32,
                aarch64_ir::ElementSize::I32,
            ) {
                Some(op) => op,
                None => unreachable!(),
            },
        ),
        Mnemonic::Vpgatherdq | Mnemonic::Vgatherdpd if operands.count() == 3 => VectorGather(
            match aarch64_ir::VectorGatherOp::new(
                aarch64_ir::ElementSize::I64,
                aarch64_ir::ElementSize::I32,
            ) {
                Some(op) => op,
                None => unreachable!(),
            },
        ),
        Mnemonic::Vpgatherqd | Mnemonic::Vgatherqps if operands.count() == 3 => VectorGather(
            match aarch64_ir::VectorGatherOp::new(
                aarch64_ir::ElementSize::I32,
                aarch64_ir::ElementSize::I64,
            ) {
                Some(op) => op,
                None => unreachable!(),
            },
        ),
        Mnemonic::Vpgatherqq | Mnemonic::Vgatherqpd if operands.count() == 3 => VectorGather(
            match aarch64_ir::VectorGatherOp::new(
                aarch64_ir::ElementSize::I64,
                aarch64_ir::ElementSize::I64,
            ) {
                Some(op) => op,
                None => unreachable!(),
            },
        ),
        Mnemonic::Movsx | Mnemonic::Movsxd if scalar_extension(operands) => SignExtend,
        Mnemonic::Movzx if scalar_extension(operands) => ZeroExtend,
        Mnemonic::Bswap
            if operands.count() == 1 && matches!(operands.register(0), Some(16 | 32 | 64)) =>
        {
            Bswap
        }
        Mnemonic::Movbe if movbe(operands) => Movbe,
        Mnemonic::Cbw => Cbw,
        Mnemonic::Cwde => Cwde,
        Mnemonic::Cdqe => Cdqe,
        Mnemonic::Cwd => Cwd,
        Mnemonic::Cdq => Cdq,
        Mnemonic::Cqo => Cqo,
        _ => return None,
    })
}

fn is_x87_float_memory(operands: Operands<'_>) -> bool {
    operands.count() == 1
        && operands.is_memory(0)
        && matches!(operands.scalar(0), Some(32 | 64 | 80))
}

fn is_x87_integer_memory(operands: Operands<'_>) -> bool {
    operands.count() == 1
        && operands.is_memory(0)
        && matches!(operands.scalar(0), Some(16 | 32 | 64))
}

fn is_x87_integer_arithmetic_memory(operands: Operands<'_>) -> bool {
    operands.count() == 1 && operands.is_memory(0) && matches!(operands.scalar(0), Some(16 | 32))
}

fn is_x87_binary_operand(operands: Operands<'_>) -> bool {
    (operands.count() == 1 && operands.is_memory(0) && matches!(operands.scalar(0), Some(32 | 64)))
        || (operands.count() == 2
            && matches!(
                (operands.kind(0), operands.kind(1)),
                (
                    Some(OpCodeOperandKind::st0 | OpCodeOperandKind::sti_opcode),
                    Some(OpCodeOperandKind::st0 | OpCodeOperandKind::sti_opcode)
                )
            ))
}

fn is_x87_stack_compare(operands: Operands<'_>) -> bool {
    operands.count() == 2
        && operands.kind(0) == Some(OpCodeOperandKind::st0)
        && operands.kind(1) == Some(OpCodeOperandKind::sti_opcode)
}

fn is_x87_compare_operand(operands: Operands<'_>) -> bool {
    is_x87_stack_compare(operands)
        || (operands.count() == 1
            && operands.is_memory(0)
            && matches!(operands.scalar(0), Some(32 | 64)))
}

fn is_x87_stack_operand(operands: Operands<'_>) -> bool {
    operands.count() == 1 && operands.kind(0) == Some(OpCodeOperandKind::sti_opcode)
}

fn scalar_extension(operands: Operands<'_>) -> bool {
    operands.count() == 2
        && operands
            .register(0)
            .zip(operands.scalar(1))
            .is_some_and(|(dst, src)| src <= dst)
}

fn movbe(operands: Operands<'_>) -> bool {
    operands.count() == 2
        && operands
            .scalar(0)
            .zip(operands.scalar(1))
            .is_some_and(|(dst, src)| matches!(dst, 16 | 32 | 64) && dst == src)
        && operands.is_memory(0) != operands.is_memory(1)
}
