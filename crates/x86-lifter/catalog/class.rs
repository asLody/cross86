use std::fmt::{Arguments, Write as _};

use aarch64_ir::{
    ElementSize, FpBinaryOp, FpCompareOp, FpFmaOp, FpToIntOp, VectorBinaryOp, VectorExtendOp,
    VectorHorizontalOp, VectorNarrowOp, VectorShiftOp, VectorUnaryOp,
};

trait ClassOperand {
    fn write_class(self, class: &str, output: &mut String);
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct SegmentStackSem {
    slot: aarch64_ir::StateSlot,
    ty: aarch64_ir::Type,
    x86: bool,
    x86_64: bool,
}

impl SegmentStackSem {
    pub(super) const fn new(
        slot: aarch64_ir::StateSlot,
        ty: aarch64_ir::Type,
        x86: bool,
        x86_64: bool,
    ) -> Self {
        Self {
            slot,
            ty,
            x86,
            x86_64,
        }
    }

    pub(super) const fn slot(self) -> aarch64_ir::StateSlot {
        self.slot
    }

    pub(super) const fn ty(self) -> aarch64_ir::Type {
        self.ty
    }
}

impl ClassOperand for SegmentStackSem {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(SegmentStackSem::new(\
                 aarch64_ir::StateSlot::{:?}, aarch64_ir::Type::{:?}, {}, {})),",
                self.slot(),
                self.ty(),
                self.x86,
                self.x86_64,
            ),
        );
    }
}

fn write_line(output: &mut String, args: Arguments<'_>) {
    if output.write_fmt(args).is_err() {
        unreachable!("writing Rust source to a String cannot fail");
    }
    output.push('\n');
}

macro_rules! semantic_enums {
    ($($name:ident { $($variant:ident),+ $(,)? })+) => {
        $(
            #[derive(Copy, Clone, Debug, Eq, PartialEq)]
            pub(super) enum $name {
                $($variant,)+
            }

            impl ClassOperand for $name {
                fn write_class(self, class: &str, output: &mut String) {
                    write_line(
                        output,
                        format_args!(
                            "    InstClass::{class}({}::{self:?}),",
                            stringify!($name),
                        ),
                    );
                }
            }
        )+

        fn write_semantic_enums(output: &mut String) {
            output.push_str(
                "#[derive(Copy, Clone, Debug, Eq, PartialEq)]\n\
                 pub(crate) struct SegmentStackSem {\n\
                     slot: aarch64_ir::StateSlot,\n\
                     ty: aarch64_ir::Type,\n\
                     x86: bool,\n\
                     x86_64: bool,\n\
                 }\n\n\
                 impl SegmentStackSem {\n\
                     pub(crate) const fn new(\n\
                         slot: aarch64_ir::StateSlot,\n\
                         ty: aarch64_ir::Type,\n\
                         x86: bool,\n\
                         x86_64: bool,\n\
                     ) -> Self {\n\
                         Self { slot, ty, x86, x86_64 }\n\
                     }\n\n\
                     pub(crate) const fn slot(self) -> aarch64_ir::StateSlot {\n\
                         self.slot\n\
                     }\n\n\
                     pub(crate) const fn ty(self) -> aarch64_ir::Type {\n\
                         self.ty\n\
                     }\n\n\
                     pub(crate) const fn supports(self, mode: aarch64_ir::GuestMode) -> bool {\n\
                         match mode {\n\
                             aarch64_ir::GuestMode::X86 => self.x86,\n\
                             aarch64_ir::GuestMode::X86_64 => self.x86_64,\n\
                         }\n\
                     }\n\
                 }\n\n",
            );
            $(
                output.push_str(
                    "#[derive(Copy, Clone, Debug, Eq, PartialEq)]\n\
                     pub(crate) enum ",
                );
                output.push_str(stringify!($name));
                output.push_str(" {\n");
                $(output.push_str(concat!("    ", stringify!($variant), ",\n"));)+
                output.push_str("}\n\n");
            )+
        }
    };
}

semantic_enums! {
    BinarySem { Add, Adc, Sub, Sbb, And, Or, Xor, Cmp, Test }
    AdxSem { Carry, Overflow }
    UnarySem { Inc, Dec, Neg, Not }
    WideMultiplySem { Signed, Unsigned }
    ShiftSem { Left, Right, RightSigned }
    BitScanSem { Forward, Reverse }
    ZeroCountSem { Leading, Trailing }
    RotateSem { Left, Right, ThroughCarryLeft, ThroughCarryRight }
    LowestBitSem { Isolate, Mask, Reset }
    BitTestSem { Test, Set, Reset, Complement }
    LoopSem { Always, Equal, NotEqual }
    LegacyAdjustSem { Aaa, Aad, Aam, Aas, Daa, Das, Salc }
    AesRoundSem { Encrypt, EncryptLast, Decrypt, DecryptLast }
    VectorLogicSem { And, AndNot, Or, Xor }
    VectorMultiplySem {
        HighSigned,
        HighUnsigned,
        RoundedHighSigned,
        PairwiseAddSigned,
        PairwiseAddUnsignedSignedSaturating,
        WidenEvenSigned,
        WidenEvenUnsigned,
    }
    VectorPermuteSem { AlignRight, ShiftLeftBytes, ShiftRightBytes }
    VectorHalfSem { Low, High, LowToHigh, HighToLow }
    VectorDuplicateSem { EvenDwords, OddDwords, EvenQwords }
    VectorShuffleSem { Dword, LowWord, HighWord }
    X87LoadSem {
        Float32,
        Float64,
        Float80,
        PackedBcd,
        Stack,
        Zero,
        One,
        Log2Ten,
        Log2E,
        Pi,
        Log10Two,
        LnTwo,
    }
    X87BinarySem { Add, Multiply, Subtract, SubtractReverse, Divide, DivideReverse }
    X87CompareSem { Quiet, QuietPop, Signaling, SignalingPop }
    X87StatusCompareSem {
        Quiet,
        QuietPop,
        QuietPopTwice,
        Signaling,
        SignalingPop,
        SignalingPopTwice,
    }
    X87StoreSem { Store, StorePop, PackedBcd }
    X87IntegerStoreSem { Store, StorePop, TruncatePop }
    X87StackSem { Exchange, Free, FreePop, Increment, Decrement }
    X87UnarySem { Negate, Absolute }
    TimestampSem { Counter, CounterAux }
    DescriptorTableSem { Gdt32, Idt32, Gdt64, Idt64 }
    VectorTestSem { AllBits, Sign32, Sign64 }
}

macro_rules! instruction_classes {
    (
        unit { $($unit:ident,)* }
        tuple { $($tuple:ident($kind:ty),)* }
        control_tuple { $($control_tuple:ident($control_kind:ty),)* }
        control { $first_control:ident, $($control:ident,)* }
        statepoints { $($statepoint:pat),* $(,)? }
        fp_statepoints { $($fp_statepoint:pat),* $(,)? }
    ) => {
        #[derive(Copy, Clone, Debug, Eq, PartialEq)]
        pub(super) enum InstClass {
            Unsupported,
            $($unit,)*
            $($tuple($kind),)*
            $($control_tuple($control_kind),)*
            $first_control,
            $($control,)*
        }

        impl InstClass {
            pub(super) fn write_source(self, output: &mut String) {
                match self {
                    Self::Unsupported => output.push_str("    InstClass::Unsupported,\n"),
                    $(Self::$unit => output.push_str(concat!(
                        "    InstClass::", stringify!($unit), ",\n"
                    )),)*
                    $(Self::$tuple(value) => {
                        value.write_class(stringify!($tuple), output);
                    },)*
                    $(Self::$control_tuple(value) => {
                        value.write_class(stringify!($control_tuple), output);
                    },)*
                    Self::$first_control => output.push_str(concat!(
                        "    InstClass::", stringify!($first_control), ",\n"
                    )),
                    $(Self::$control => output.push_str(concat!(
                        "    InstClass::", stringify!($control), ",\n"
                    )),)*
                }
            }
        }

        fn write_class_declaration(output: &mut String) {
            output.push_str(
                "#[derive(Copy, Clone, Debug, Eq, PartialEq)]\n\
                 pub(crate) enum InstClass {\n\
                     Unsupported,\n",
            );
            $(output.push_str(concat!("    ", stringify!($unit), ",\n"));)*
            $(output.push_str(concat!(
                "    ", stringify!($tuple), "(", stringify!($kind), "),\n"
            ));)*
            $(output.push_str(concat!(
                "    ", stringify!($control_tuple), "(", stringify!($control_kind), "),\n"
            ));)*
            output.push_str(concat!("    ", stringify!($first_control), ",\n"));
            $(output.push_str(concat!("    ", stringify!($control), ",\n"));)*
            output.push_str(
                "}\n\n\
                 impl InstClass {\n\
                     #[must_use]\n\
                     pub(crate) const fn is_control(self) -> bool {\n\
                         matches!(self, Self::",
            );
            output.push_str(stringify!($first_control));
            $(output.push_str(concat!(
                " | Self::", stringify!($control_tuple), "(_)"
            ));)*
            $(output.push_str(concat!(" | Self::", stringify!($control)));)*
            output.push_str(
                ")\n\
                     }\n\n\
                     #[must_use]\n\
                     pub(crate) const fn requires_statepoint(self) -> bool {\n\
                         matches!(self, ",
            );
            let mut first = true;
            $(
                if !first {
                    output.push_str(" | ");
                }
                first = false;
                output.push_str("Self::");
                output.push_str(stringify!($statepoint));
            )*
            let _ = first;
            output.push_str(
                ")\n\
                     }\n\n\
                     #[must_use]\n\
                     pub(crate) const fn requires_fp_statepoint(self) -> bool {\n\
                         matches!(self, ",
            );
            let mut first = true;
            $(
                if !first {
                    output.push_str(" | ");
                }
                first = false;
                output.push_str("Self::");
                output.push_str(stringify!($fp_statepoint));
            )*
            let _ = first;
            output.push_str(
                ")\n\
                     }\n\
                 }\n\n",
            );
        }
    };
}

instruction_classes! {
    unit {
        Nop,
        Wait,
        ProcessorYield,
        Umonitor,
        Umwait,
        Tpause,
        ReadShadowStackPointer,
        Lea,
        Mov,
        Exchange,
        SignExtend,
        ZeroExtend,
        Bswap,
        PopulationCount,
        Movbe,
        Imul,
        Cbw,
        Cwde,
        Cdqe,
        Cwd,
        Cdq,
        Cqo,
        Rorx,
        Andn,
        Bzhi,
        Bextr,
        ParallelBitDeposit,
        ParallelBitExtract,
        Mulx,
        CompareExchange,
        CompareExchangePair,
        ExchangeAdd,
        ConditionalMove,
        SetCondition,
        Into,
        Push,
        Pop,
        PushAll,
        PopAll,
        PushFlags,
        PopFlags,
        Leave,
        Enter,
        ReadProcessorId,
        Xgetbv,
        Xlat,
        Crc32,
        Lahf,
        Sahf,
        ClearCarry,
        SetCarry,
        ComplementCarry,
        ClearDirection,
        SetDirection,
        LoadX87Control,
        StoreX87Control,
        LoadX87Environment,
        StoreX87Environment,
        LoadMxcsr,
        StoreMxcsr,
        ReadSegmentSelector,
        LoadSegmentLimit,
        Arpl,
        Bound,
        VectorByteMask,
        VectorByteShuffle,
        VectorExtract128,
        VectorInsert128,
        VectorBitExtract,
        VectorBitInsert,
        InsertPs,
        VectorPermute128,
        VectorPermuteDwords,
        VectorPermuteQwords,
        VectorBroadcast128,
        PackedStringIndex,
        PackedStringMask,
        PolynomialMultiply,
        AesInverseMixColumns,
        AesKeyGenAssist,
        ClearMmxState,
        MmxMove,
        MmxInsertWord,
        MmxExtractWord,
        MmxByteMask,
        MmxToVector,
        VectorToMmx,
        MmxShuffleWords,
        MmxByteShuffle,
        MmxAlignRight,
        MmxSumAbsoluteDifferences,
        ClearX87Exceptions,
        InitializeX87,
        X87LoadInteger,
        X87StoreStatus,
        X87Test,
        Sha1Next,
        Sha1Message1,
        Sha1Message2,
        Sha1Rounds4,
        Sha256Message1,
        Sha256Message2,
        Sha256Rounds2,
        StoreNonTemporal,
        VectorMove256,
        VectorLoadNonTemporal,
        VectorStoreNonTemporal,
        VectorZeroAll,
        VectorZeroUpper,
        VectorSumAbsoluteDifferences,
        VectorMinPosition,
        VectorWindowedSad,
        VectorFp16ToFp32,
        VectorFp32ToFp16,
    }
    tuple {
        PushSegment(SegmentStackSem),
        PopSegment(SegmentStackSem),
        Binary(BinarySem),
        Adx(AdxSem),
        Unary(UnarySem),
        WideMultiply(WideMultiplySem),
        Shift(ShiftSem),
        FunnelShift(ShiftSem),
        BitTest(BitTestSem),
        BitScan(BitScanSem),
        ZeroCount(ZeroCountSem),
        Rotate(RotateSem),
        LowestBit(LowestBitSem),
        LegacyAdjust(LegacyAdjustSem),
        VectorTest(VectorTestSem),
        ReadTimestamp(TimestampSem),
        ReadSegmentBase(aarch64_ir::StateSlot),
        WriteSegmentBase(aarch64_ir::StateSlot),
        Fence(aarch64_ir::FenceKind),
        CacheLine(aarch64_ir::CacheLineOp),
        AesRound(AesRoundSem),
        VariableShift(ShiftSem),
        VectorLogic(VectorLogicSem),
        MmxLogic(VectorLogicSem),
        MmxUnary(aarch64_ir::VectorUnaryOp),
        MmxSign(aarch64_ir::ElementSize),
        MmxHorizontal(aarch64_ir::VectorHorizontalOp),
        MmxFpToSigned(aarch64_ir::FpToIntOp),
        MmxSignedToFp(aarch64_ir::FpSize),
        MmxBinary(aarch64_ir::VectorBinaryOp),
        MmxMultiply(VectorMultiplySem),
        MmxNarrow(aarch64_ir::VectorNarrowOp),
        MmxShift(aarch64_ir::VectorShiftOp),
        VectorBinary(aarch64_ir::VectorBinaryOp),
        VectorFpBinary(aarch64_ir::FpBinaryOp),
        VectorFpAddSub(aarch64_ir::FpSize),
        VectorFpHorizontal(aarch64_ir::FpBinaryOp),
        VectorFpDot(aarch64_ir::FpSize),
        VectorFpFma132(aarch64_ir::FpFmaOp),
        VectorFpFma213(aarch64_ir::FpFmaOp),
        VectorFpFma231(aarch64_ir::FpFmaOp),
        ScalarFpFma132(aarch64_ir::FpFmaOp),
        ScalarFpFma213(aarch64_ir::FpFmaOp),
        ScalarFpFma231(aarch64_ir::FpFmaOp),
        VectorFpSqrt(aarch64_ir::FpSize),
        ScalarFpSqrt(aarch64_ir::FpSize),
        VectorFpEstimate(aarch64_ir::FpEstimateKind),
        ScalarFpEstimate(aarch64_ir::FpEstimateKind),
        VectorFpRound(aarch64_ir::FpSize),
        ScalarFpRound(aarch64_ir::FpSize),
        VectorFpToSigned(aarch64_ir::FpToIntOp),
        VectorFpToSignedPair(aarch64_ir::FpToIntOp),
        VectorSignedToFp(aarch64_ir::FpSize),
        VectorSignedToFpPair(aarch64_ir::FpSize),
        VectorFpConvert(aarch64_ir::FpSize),
        ScalarFpConvert(aarch64_ir::FpSize),
        ScalarSignedToFp(aarch64_ir::FpSize),
        ScalarFpToSigned(aarch64_ir::FpToIntOp),
        ScalarFpCompare(aarch64_ir::FpCompareOp),
        ScalarFpMaskCompare(aarch64_ir::FpSize),
        VectorFpMaskCompare(aarch64_ir::FpSize),
        ScalarFpMove(aarch64_ir::FpSize),
        VectorUnary(aarch64_ir::VectorUnaryOp),
        VectorNarrow(aarch64_ir::VectorNarrowOp),
        VectorExtend(aarch64_ir::VectorExtendOp),
        VectorHorizontal(aarch64_ir::VectorHorizontalOp),
        VectorMultiply(VectorMultiplySem),
        VectorSign(aarch64_ir::ElementSize),
        VectorPermute(VectorPermuteSem),
        VectorBroadcast(aarch64_ir::ElementSize),
        VectorPermuteElements(aarch64_ir::ElementSize),
        VectorScalarMove(aarch64_ir::ElementSize),
        VectorInsertElement(aarch64_ir::ElementSize),
        VectorExtractElement(aarch64_ir::ElementSize),
        VectorSignMask(aarch64_ir::ElementSize),
        VectorShift(aarch64_ir::VectorShiftOp),
        VectorVariableShift(aarch64_ir::VectorShiftOp),
        Prefetch(aarch64_ir::PrefetchKind),
        DescriptorTableStore(DescriptorTableSem),
        StringLoad(aarch64_ir::AccessSize),
        StringStore(aarch64_ir::AccessSize),
        StringCopy(aarch64_ir::AccessSize),
        StringScan(aarch64_ir::AccessSize),
        StringCompare(aarch64_ir::AccessSize),
        Random(aarch64_ir::RandomKind),
        X87Load(X87LoadSem),
        X87Binary(X87BinarySem),
        X87IntegerBinary(X87BinarySem),
        X87Compare(X87CompareSem),
        X87StatusCompare(X87StatusCompareSem),
        X87IntegerStatusCompare(X87StatusCompareSem),
        X87Store(X87StoreSem),
        X87StoreInteger(X87IntegerStoreSem),
        X87Stack(X87StackSem),
        X87ConditionalMove(aarch64_ir::ConditionCode),
        X87Unary(X87UnarySem),
        X87Complex(aarch64_ir::X87ComplexOp),
        VectorHalfMove(VectorHalfSem),
        VectorDuplicate(VectorDuplicateSem),
        VectorShuffle(VectorShuffleSem),
        VectorShuffle2(aarch64_ir::ElementSize),
        VectorBlend(aarch64_ir::ElementSize),
        VectorVariableBlend(aarch64_ir::ElementSize),
        VectorMaskedMove(aarch64_ir::ElementSize),
        VectorGather(aarch64_ir::VectorGatherOp),
    }
    control_tuple {
        PopSegmentExit(SegmentStackSem),
        IntegerDivide(aarch64_ir::Signedness),
        StateSave(aarch64_ir::LegacyStateFormat),
        StateRestore(aarch64_ir::LegacyStateFormat),
        Xsave(aarch64_ir::XsaveFormat),
        Loop(LoopSem),
        Trap(aarch64_ir::TrapKind),
    }
    control {
        DirectJump,
        IndirectJump,
        ConditionalJump,
        Call,
        Return,
        FarReturn,
        InterruptReturn,
        Syscall,
        Cpuid,
        Xrstor,
        EnvironmentCall,
        SoftwareInterrupt,
        WriteSegmentSelector,
    }
    statepoints {
        Bound,
        Into,
        Umwait,
        Tpause,
        Wait,
        Push,
        Pop,
        PushAll,
        PopAll,
        Xgetbv,
        PushSegment(_),
        PopSegment(_),
        PushFlags,
        PopFlags,
        Leave,
        Enter,
        WriteSegmentBase(_),
        MmxFpToSigned(_),
        MmxSignedToFp(_),
    }
    fp_statepoints {
        VectorFpBinary(_),
        VectorFpAddSub(_),
        VectorFpHorizontal(_),
        VectorFpDot(_),
        VectorFpFma132(_),
        VectorFpFma213(_),
        VectorFpFma231(_),
        ScalarFpFma132(_),
        ScalarFpFma213(_),
        ScalarFpFma231(_),
        VectorFpSqrt(_),
        ScalarFpSqrt(_),
        VectorFpRound(_),
        ScalarFpRound(_),
        VectorFpToSigned(_),
        VectorFpToSignedPair(_),
        VectorSignedToFp(_),
        VectorSignedToFpPair(_),
        VectorFpConvert(_),
        VectorFp16ToFp32,
        VectorFp32ToFp16,
        ScalarFpConvert(_),
        ScalarSignedToFp(_),
        ScalarFpToSigned(_),
        ScalarFpCompare(_),
        ScalarFpMaskCompare(_),
        VectorFpMaskCompare(_),
    }
}

impl ClassOperand for ElementSize {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::ElementSize::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::VectorGatherOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::VectorGatherOp::new(\
                 aarch64_ir::ElementSize::{:?}, aarch64_ir::ElementSize::{:?}).unwrap()),",
                self.data(),
                self.index(),
            ),
        );
    }
}

impl ClassOperand for aarch64_ir::AccessSize {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::AccessSize::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::PrefetchKind {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::PrefetchKind::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::FenceKind {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::FenceKind::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::CacheLineOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::CacheLineOp::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::Signedness {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::Signedness::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::LegacyStateFormat {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::LegacyStateFormat::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::XsaveFormat {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::XsaveFormat::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::RandomKind {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::RandomKind::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::TrapKind {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::TrapKind::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::StateSlot {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::StateSlot::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::ConditionCode {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::ConditionCode::{self:?}),"),
        );
    }
}

impl ClassOperand for VectorBinaryOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::VectorBinaryOp::new(\
                 aarch64_ir::VectorBinaryKind::{:?}, aarch64_ir::ElementSize::{:?})),",
                self.kind(),
                self.element(),
            ),
        );
    }
}

impl ClassOperand for FpBinaryOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::FpBinaryOp::new(\
                 aarch64_ir::FpBinaryKind::{:?}, aarch64_ir::FpSize::{:?}, \
                 aarch64_ir::FpBinaryForm::{:?})),",
                self.kind(),
                self.size(),
                self.form(),
            ),
        );
    }
}

impl ClassOperand for FpFmaOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::FpFmaOp::new(\
                 aarch64_ir::FpFmaKind::{:?}, aarch64_ir::FpSize::{:?})),",
                self.kind(),
                self.size(),
            ),
        );
    }
}

impl ClassOperand for FpCompareOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::FpCompareOp::new(\
                 aarch64_ir::FpSize::{:?}, aarch64_ir::FpCompareKind::{:?})),",
                self.size(),
                self.kind(),
            ),
        );
    }
}

impl ClassOperand for FpToIntOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::FpToIntOp::new(\
                 aarch64_ir::FpSize::{:?}, aarch64_ir::FpRoundingMode::{:?})),",
                self.size(),
                self.rounding(),
            ),
        );
    }
}

impl ClassOperand for aarch64_ir::FpSize {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::FpSize::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::FpEstimateKind {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::FpEstimateKind::{self:?}),"),
        );
    }
}

impl ClassOperand for aarch64_ir::X87ComplexOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!("    InstClass::{class}(aarch64_ir::X87ComplexOp::{self:?}),"),
        );
    }
}

impl ClassOperand for VectorUnaryOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::VectorUnaryOp::new(\
                 aarch64_ir::VectorUnaryKind::{:?}, aarch64_ir::ElementSize::{:?})),",
                self.kind(),
                self.element(),
            ),
        );
    }
}

impl ClassOperand for VectorNarrowOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::VectorNarrowOp::new(\
                 aarch64_ir::VectorNarrowKind::{:?}, aarch64_ir::ElementSize::{:?})),",
                self.kind(),
                self.element(),
            ),
        );
    }
}

impl ClassOperand for VectorExtendOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::VectorExtendOp::new(\
                 aarch64_ir::VectorExtendKind::{:?}, aarch64_ir::ElementSize::{:?}, \
                 aarch64_ir::ElementSize::{:?})),",
                self.kind(),
                self.source(),
                self.target(),
            ),
        );
    }
}

impl ClassOperand for VectorHorizontalOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::VectorHorizontalOp::new(\
                 aarch64_ir::VectorHorizontalKind::{:?}, aarch64_ir::ElementSize::{:?})),",
                self.kind(),
                self.element(),
            ),
        );
    }
}

impl ClassOperand for VectorShiftOp {
    fn write_class(self, class: &str, output: &mut String) {
        write_line(
            output,
            format_args!(
                "    InstClass::{class}(aarch64_ir::VectorShiftOp::new(\
                 aarch64_ir::VectorShiftKind::{:?}, aarch64_ir::ElementSize::{:?})),",
                self.kind(),
                self.element(),
            ),
        );
    }
}

pub(super) fn source() -> String {
    let mut output = String::new();
    write_semantic_enums(&mut output);
    write_class_declaration(&mut output);
    output
}
