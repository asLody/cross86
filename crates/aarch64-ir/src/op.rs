use crate::{AccessSize, Alignment, FenceKind, MemoryId, PrefetchKind, StateSlot, Type};

mod vector;

pub use vector::{
    ElementSize, FpBinaryForm, FpBinaryKind, FpBinaryOp, FpCompareKind, FpCompareOp, FpDotOp,
    FpEstimateKind, FpFmaKind, FpFmaOp, FpMaskCompareOp, FpPredicate, FpRelation, FpRoundMode,
    FpRoundOp, FpRoundingMode, FpSize, FpToIntOp, PackedStringAggregation, PackedStringControl,
    PackedStringElement, PackedStringPolarity, Sha1RoundKind, VectorBinaryKind, VectorBinaryOp,
    VectorBlendMask, VectorConstantKind, VectorExtendKind, VectorExtendOp, VectorExtractOffset,
    VectorGatherOp, VectorHalf, VectorHorizontalKind, VectorHorizontalOp, VectorLane,
    VectorNarrowKind, VectorNarrowOp, VectorShiftKind, VectorShiftOp, VectorShuffle2Mask,
    VectorShuffleMask, VectorUnaryKind, VectorUnaryOp, VectorWideningMultiplyKind,
    VectorWideningMultiplyOp,
};

pub const EXT80_DISCARD_NZCV_BIT: u64 = 1_u64 << 63;

/// Static semantic properties of an operation.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct OpProperties(u16);

impl OpProperties {
    pub const NONE: Self = Self(0);
    pub const PURE: Self = Self(1 << 0);
    pub const READS_MEMORY: Self = Self(1 << 2);
    pub const WRITES_MEMORY: Self = Self(1 << 3);
    pub const MAY_FAULT: Self = Self(1 << 4);
    pub const BARRIER: Self = Self(1 << 5);
    pub const STATE: Self = Self(1 << 6);
    pub const FLOATING_POINT: Self = Self(1 << 7);
    pub const CLOBBERS_NZCV: Self = Self(1 << 8);
    pub const IMPLICIT_NZCV_CLOBBER: Self = Self(1 << 9);
    /// Lowering may overwrite machine state before its final fault point.
    pub const FAULT_EARLY_CLOBBER: Self = Self(1 << 10);

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct OpSignature {
    operands: u8,
    results: u8,
    properties: OpProperties,
    type_scheme: TypeScheme,
}

const MAX_TYPE_VARIABLES: usize = 8;
const NO_TYPE_VARIABLE: u8 = u8::MAX;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
struct TypeSet(u16);

impl TypeSet {
    const EMPTY: Self = Self(0);
    const ALL: Self = Self((1_u16 << (Type::Address64 as u8 + 1)) - 1);

    const fn single(ty: Type) -> Self {
        Self(1_u16 << ty as u8)
    }

    const fn with(self, ty: Type) -> Self {
        Self(self.0 | Self::single(ty).0)
    }

    const fn contains(self, ty: Type) -> bool {
        self.0 & Self::single(ty).0 != 0
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct TypePattern {
    allowed: TypeSet,
    variable: u8,
}

impl TypePattern {
    const ANY: Self = Self {
        allowed: TypeSet::ALL,
        variable: NO_TYPE_VARIABLE,
    };

    const fn exact(ty: Type) -> Self {
        Self {
            allowed: TypeSet::single(ty),
            variable: NO_TYPE_VARIABLE,
        }
    }

    const fn variable(variable: u8, allowed: TypeSet) -> Self {
        assert!((variable as usize) < MAX_TYPE_VARIABLES);
        Self { allowed, variable }
    }

    fn bind(self, ty: Type, variables: &mut [Option<Type>; MAX_TYPE_VARIABLES]) -> bool {
        if !self.allowed.contains(ty) {
            return false;
        }
        if self.variable == NO_TYPE_VARIABLE {
            return true;
        }
        let binding = &mut variables[self.variable as usize];
        match *binding {
            Some(bound) => bound == ty,
            None => {
                *binding = Some(ty);
                true
            }
        }
    }
}

/// Static type constraints shared by IR construction and verification.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct TypeScheme {
    operands: &'static [TypePattern],
    results: &'static [TypePattern],
}

impl TypeScheme {
    const NONE: Self = Self {
        operands: &[],
        results: &[],
    };

    const fn new(operands: &'static [TypePattern], results: &'static [TypePattern]) -> Self {
        Self { operands, results }
    }

    pub(crate) fn matches(
        self,
        mut operand_type: impl FnMut(usize) -> Option<Type>,
        mut result_type: impl FnMut(usize) -> Option<Type>,
    ) -> bool {
        let mut variables = [None; MAX_TYPE_VARIABLES];
        self.operands.iter().enumerate().all(|(index, pattern)| {
            operand_type(index).is_some_and(|ty| pattern.bind(ty, &mut variables))
        }) && self.results.iter().enumerate().all(|(index, pattern)| {
            result_type(index).is_some_and(|ty| pattern.bind(ty, &mut variables))
        })
    }
}

impl OpSignature {
    #[must_use]
    pub const fn new(
        operands: u8,
        results: u8,
        properties: OpProperties,
        type_scheme: TypeScheme,
    ) -> Self {
        Self {
            operands,
            results,
            properties,
            type_scheme,
        }
    }

    #[must_use]
    pub const fn operands(self) -> u8 {
        self.operands
    }

    #[must_use]
    pub const fn results(self) -> u8 {
        self.results
    }

    #[must_use]
    pub const fn properties(self) -> OpProperties {
        self.properties
    }

    #[must_use]
    pub const fn type_scheme(self) -> Option<TypeScheme> {
        if self.type_scheme.operands.is_empty() && self.type_scheme.results.is_empty() {
            None
        } else {
            Some(self.type_scheme)
        }
    }

    #[must_use]
    pub const fn accepts(self, operands: u8, results: u8) -> bool {
        self.operands == operands && self.results == results
    }
}

/// Encodes a strongly typed operation payload into the compact instruction header.
pub trait AuxValue {
    fn encode(self) -> u64;
}

impl AuxValue for u64 {
    #[inline]
    fn encode(self) -> u64 {
        self
    }
}

impl AuxValue for crate::TrapKind {
    #[inline]
    fn encode(self) -> u64 {
        self.encode()
    }
}

impl AuxValue for crate::AccessSize {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

impl AuxValue for Alignment {
    #[inline]
    fn encode(self) -> u64 {
        self.encode()
    }
}

impl AuxValue for crate::MemoryOperand {
    #[inline]
    fn encode(self) -> u64 {
        self.encode()
    }
}

impl AuxValue for crate::VectorElementMemory {
    #[inline]
    fn encode(self) -> u64 {
        self.encode()
    }
}

macro_rules! id_aux {
    ($($id:ty),+ $(,)?) => {
        $(
            impl AuxValue for $id {
                #[inline]
                fn encode(self) -> u64 {
                    self.raw().get() as u64
                }
            }
        )+
    };
}

id_aux!(MemoryId);

/// One physical MMX register, aliased to the corresponding x87 data slot.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct MmxRegister(u8);

impl MmxRegister {
    #[must_use]
    pub const fn new(index: u8) -> Option<Self> {
        if index < 8 { Some(Self(index)) } else { None }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded < 8 {
            Some(Self(encoded as u8))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }
}

impl AuxValue for MmxRegister {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Logical x87 stack position relative to TOP.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct X87StackIndex(u8);

impl X87StackIndex {
    pub const TOP: Self = Self(0);
    pub const ST1: Self = Self(1);

    #[must_use]
    pub const fn new(index: u8) -> Option<Self> {
        if index < 8 { Some(Self(index)) } else { None }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded < 8 {
            Some(Self(encoded as u8))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }
}

impl AuxValue for X87StackIndex {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Architectural constant loaded by an x87 constant instruction.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum X87Constant {
    Zero,
    One,
    Log2Ten,
    Log2E,
    Pi,
    Log10Two,
    LnTwo,
}

impl X87Constant {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Zero),
            1 => Some(Self::One),
            2 => Some(Self::Log2Ten),
            3 => Some(Self::Log2E),
            4 => Some(Self::Pi),
            5 => Some(Self::Log10Two),
            6 => Some(Self::LnTwo),
            _ => None,
        }
    }

    #[must_use]
    pub const fn f64_bits(self) -> u64 {
        match self {
            Self::Zero => 0,
            Self::One => 0x3ff0_0000_0000_0000,
            Self::Log2Ten => 0x400a_934f_0979_a371,
            Self::Log2E => 0x3ff7_1547_652b_82fe,
            Self::Pi => 0x4009_21fb_5444_2d18,
            Self::Log10Two => 0x3fd3_4413_509f_79ff,
            Self::LnTwo => 0x3fe6_2e42_fefa_39ef,
        }
    }

    #[must_use]
    pub const fn significand(self) -> u64 {
        match self {
            Self::Zero => 0,
            Self::One => 0x8000_0000_0000_0000,
            Self::Log2Ten => 0xd49a_784b_cd1b_8afe,
            Self::Log2E => 0xb8aa_3b29_5c17_f0bc,
            Self::Pi => 0xc90f_daa2_2168_c235,
            Self::Log10Two => 0x9a20_9a84_fbcf_f799,
            Self::LnTwo => 0xb172_17f7_d1cf_79ac,
        }
    }

    #[must_use]
    pub const fn sign_exponent(self) -> u16 {
        match self {
            Self::Zero => 0,
            Self::One | Self::Log2E => 0x3fff,
            Self::Log2Ten | Self::Pi => 0x4000,
            Self::Log10Two => 0x3ffd,
            Self::LnTwo => 0x3ffe,
        }
    }
}

impl AuxValue for X87Constant {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// Arithmetic operation applied to x87 stack values.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum X87BinaryKind {
    Add,
    Multiply,
    Subtract,
    Divide,
}

impl X87BinaryKind {
    #[must_use]
    pub const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::Add),
            1 => Some(Self::Multiply),
            2 => Some(Self::Subtract),
            3 => Some(Self::Divide),
            _ => None,
        }
    }

    #[must_use]
    pub const fn decode_u64(encoded: u64) -> Option<Self> {
        if encoded > 3 {
            None
        } else {
            Self::decode(encoded as u8)
        }
    }
}

impl AuxValue for X87BinaryKind {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

impl AuxValue for FpCompareKind {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum ScalarF64UnaryOp {
    Negate,
    Absolute,
    Sqrt,
}

impl ScalarF64UnaryOp {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Negate),
            1 => Some(Self::Absolute),
            2 => Some(Self::Sqrt),
            _ => None,
        }
    }
}

impl AuxValue for ScalarF64UnaryOp {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct ScalarF64ToIntOp(u8);

impl ScalarF64ToIntOp {
    #[must_use]
    pub const fn new(size: AccessSize, truncate: bool) -> Option<Self> {
        let size_bits = match size {
            AccessSize::Word => 0_u8,
            AccessSize::Dword => 1_u8,
            AccessSize::Qword => 2_u8,
            _ => return None,
        };
        Some(Self(size_bits | ((truncate as u8) << 2)))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= 8 || (encoded & 3) > 2 {
            None
        } else {
            Some(Self(encoded as u8))
        }
    }

    #[must_use]
    pub const fn size(self) -> AccessSize {
        match self.0 & 3 {
            0 => AccessSize::Word,
            1 => AccessSize::Dword,
            2 => AccessSize::Qword,
            _ => unreachable!(),
        }
    }

    #[must_use]
    pub const fn truncates(self) -> bool {
        self.0 & 4 != 0
    }
}

impl AuxValue for ScalarF64ToIntOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct X87WindowGuardOp(u32);

impl X87WindowGuardOp {
    #[must_use]
    pub const fn new(push_mask: u8, read_mask: u8, check_round_nearest: bool) -> Self {
        Self(
            (push_mask as u32)
                | ((read_mask as u32) << 8)
                | ((check_round_nearest as u32) << 16),
        )
    }

    #[must_use]
    pub const fn with_ext80(self, enabled: bool) -> Self {
        if enabled {
            Self(self.0 | (1 << 17))
        } else {
            Self(self.0 & !(1 << 17))
        }
    }

    #[must_use]
    pub const fn with_check_mxcsr_rne(self, enabled: bool) -> Self {
        if enabled {
            Self(self.0 | (1 << 18))
        } else {
            Self(self.0 & !(1 << 18))
        }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= (1 << 19) {
            return None;
        }
        let push_mask = (encoded & 0xff) as u8;
        let read_mask = ((encoded >> 8) & 0xff) as u8;
        if push_mask & read_mask != 0 {
            return None;
        }
        Some(Self(encoded as u32))
    }

    #[must_use]
    pub const fn push_mask(self) -> u8 {
        (self.0 & 0xff) as u8
    }

    #[must_use]
    pub const fn read_mask(self) -> u8 {
        ((self.0 >> 8) & 0xff) as u8
    }

    #[must_use]
    pub const fn check_round_nearest(self) -> bool {
        self.0 & (1 << 16) != 0
    }

    #[must_use]
    pub const fn is_ext80(self) -> bool {
        self.0 & (1 << 17) != 0
    }

    #[must_use]
    pub const fn checks_mxcsr_rne(self) -> bool {
        self.0 & (1 << 18) != 0
    }
}

impl AuxValue for X87WindowGuardOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct X87CommitMetaOp(u64);

impl X87CommitMetaOp {
    #[must_use]
    pub const fn new(
        delta: u8,
        set_tag_mask: u8,
        clear_tag_mask: u8,
        clear_c1: bool,
    ) -> Self {
        Self(
            ((delta & 7) as u64)
                | ((set_tag_mask as u64) << 8)
                | ((clear_tag_mask as u64) << 16)
                | ((clear_c1 as u64) << 24),
        )
    }

    #[must_use]
    pub const fn with_set_precise_mask(self, mask: u8) -> Self {
        Self((self.0 & !(0xff_u64 << 25)) | ((mask as u64) << 25))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= (1_u64 << 33) || (encoded & 0xf8) != 0 {
            return None;
        }
        let set_tag_mask = ((encoded >> 8) & 0xff) as u8;
        let clear_tag_mask = ((encoded >> 16) & 0xff) as u8;
        let set_precise_mask = ((encoded >> 25) & 0xff) as u8;
        if (set_tag_mask & clear_tag_mask) != 0 || (set_precise_mask & clear_tag_mask) != 0 {
            return None;
        }
        Some(Self(encoded))
    }

    #[must_use]
    pub const fn delta(self) -> u8 {
        (self.0 & 7) as u8
    }

    #[must_use]
    pub const fn set_tag_mask(self) -> u8 {
        ((self.0 >> 8) & 0xff) as u8
    }

    #[must_use]
    pub const fn clear_tag_mask(self) -> u8 {
        ((self.0 >> 16) & 0xff) as u8
    }

    #[must_use]
    pub const fn clears_c1(self) -> bool {
        self.0 & (1 << 24) != 0
    }

    #[must_use]
    pub const fn set_precise_mask(self) -> u8 {
        ((self.0 >> 25) & 0xff) as u8
    }

    #[must_use]
    pub const fn is_noop(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub const fn encode_u64(self) -> u64 {
        self.0
    }
}

impl AuxValue for X87CommitMetaOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0
    }
}

/// x87 binary operation, destination stack position, operand order, and stack effect.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct X87BinaryOp(u16);

impl X87BinaryOp {
    const TARGET_VALID: u16 = 1 << 8;
    const SOURCE_VALID: u16 = 1 << 9;
    const DEFER_WRITE: u16 = 1 << 10;
    const HAS_SOURCE_STACK: u16 = 1 << 14;

    #[must_use]
    pub const fn new(
        kind: X87BinaryKind,
        target: X87StackIndex,
        reverse: bool,
        pop_count: X87PopCount,
    ) -> Self {
        Self(
            (target.get() as u16)
                | ((kind as u16) << 3)
                | ((reverse as u16) << 5)
                | ((pop_count as u16) << 6),
        )
    }

    #[must_use]
    pub const fn with_source_stack(self, source: X87StackIndex) -> Self {
        Self((self.0 & !(0xf << 11)) | ((source.get() as u16) << 11) | Self::HAS_SOURCE_STACK)
    }

    #[must_use]
    pub const fn source_stack(self) -> Option<X87StackIndex> {
        if self.0 & Self::HAS_SOURCE_STACK == 0 {
            None
        } else {
            X87StackIndex::new(((self.0 >> 11) & 7) as u8)
        }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= 1 << 15
            || X87BinaryKind::decode(((encoded >> 3) & 3) as u8).is_none()
            || X87PopCount::decode(((encoded >> 6) & 3) as u8).is_none()
        {
            None
        } else {
            Some(Self(encoded as u16))
        }
    }

    #[must_use]
    pub const fn kind(self) -> X87BinaryKind {
        match X87BinaryKind::decode(((self.0 >> 3) & 3) as u8) {
            Some(kind) => kind,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn target(self) -> X87StackIndex {
        match X87StackIndex::new((self.0 & 7) as u8) {
            Some(index) => index,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn is_reversed(self) -> bool {
        self.0 & (1 << 5) != 0
    }

    #[must_use]
    pub const fn target_is_valid(self) -> bool {
        self.0 & Self::TARGET_VALID != 0
    }

    #[must_use]
    pub const fn source_is_valid(self) -> bool {
        self.0 & Self::SOURCE_VALID != 0
    }

    #[must_use]
    pub const fn defers_write(self) -> bool {
        self.0 & Self::DEFER_WRITE != 0
    }

    #[must_use]
    pub const fn with_known_validity(self, target: bool, source: bool) -> Self {
        let cleared = self.0 & !(Self::TARGET_VALID | Self::SOURCE_VALID);
        Self(cleared | ((target as u16) << 8) | ((source as u16) << 9))
    }

    #[must_use]
    pub const fn with_deferred_write(self, defer: bool) -> Self {
        Self((self.0 & !Self::DEFER_WRITE) | ((defer as u16) << 10))
    }

    #[must_use]
    pub const fn pop_count(self) -> X87PopCount {
        match X87PopCount::decode(((self.0 >> 6) & 3) as u8) {
            Some(count) => count,
            None => unreachable!(),
        }
    }
}

impl AuxValue for X87BinaryOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Number of x87 stack values removed after a comparison.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum X87PopCount {
    None,
    One,
    Two,
}

impl X87PopCount {
    #[must_use]
    pub const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::None),
            1 => Some(Self::One),
            2 => Some(Self::Two),
            _ => None,
        }
    }

    #[must_use]
    pub const fn get(self) -> u8 {
        self as u8
    }
}

impl AuxValue for X87PopCount {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// x87 comparison source, NaN behavior, and stack effect.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct X87CompareOp(u8);

impl X87CompareOp {
    #[must_use]
    pub const fn new(source: X87StackIndex, kind: FpCompareKind, pop_count: X87PopCount) -> Self {
        Self(source.get() | ((kind as u8) << 3) | ((pop_count as u8) << 4))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= 64
            || FpCompareKind::decode(((encoded >> 3) & 1) as u8).is_none()
            || X87PopCount::decode(((encoded >> 4) & 3) as u8).is_none()
        {
            None
        } else {
            Some(Self(encoded as u8))
        }
    }

    #[must_use]
    pub const fn source(self) -> X87StackIndex {
        match X87StackIndex::new(self.0 & 7) {
            Some(index) => index,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn kind(self) -> FpCompareKind {
        match FpCompareKind::decode((self.0 >> 3) & 1) {
            Some(kind) => kind,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn pop_count(self) -> X87PopCount {
        match X87PopCount::decode((self.0 >> 4) & 3) {
            Some(count) => count,
            None => unreachable!(),
        }
    }
}

impl AuxValue for X87CompareOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// x87 comparison behavior for an explicit floating-point operand.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct X87CompareValueOp(u8);

impl X87CompareValueOp {
    #[must_use]
    pub const fn new(kind: FpCompareKind, pop_count: X87PopCount) -> Self {
        Self((kind as u8) | ((pop_count as u8) << 1))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= 8
            || FpCompareKind::decode((encoded & 1) as u8).is_none()
            || X87PopCount::decode(((encoded >> 1) & 3) as u8).is_none()
        {
            None
        } else {
            Some(Self(encoded as u8))
        }
    }

    #[must_use]
    pub const fn kind(self) -> FpCompareKind {
        match FpCompareKind::decode(self.0 & 1) {
            Some(kind) => kind,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn pop_count(self) -> X87PopCount {
        match X87PopCount::decode((self.0 >> 1) & 3) {
            Some(count) => count,
            None => unreachable!(),
        }
    }
}

impl AuxValue for X87CompareValueOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// x87 stack-to-stack store destination and stack effect.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum X87StackFault {
    Raise,
    Suppress,
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct X87StoreOp(u8);

impl X87StoreOp {
    const SUPPRESS_EMPTY_FAULT: u8 = 1 << 5;

    #[must_use]
    pub const fn new(target: X87StackIndex, pop_count: X87PopCount, empty: X87StackFault) -> Self {
        Self(
            target.get()
                | ((pop_count as u8) << 3)
                | match empty {
                    X87StackFault::Raise => 0,
                    X87StackFault::Suppress => Self::SUPPRESS_EMPTY_FAULT,
                },
        )
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= 64 || X87PopCount::decode(((encoded >> 3) & 3) as u8).is_none() {
            None
        } else {
            Some(Self(encoded as u8))
        }
    }

    #[must_use]
    pub const fn target(self) -> X87StackIndex {
        match X87StackIndex::new(self.0 & 7) {
            Some(index) => index,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn pop_count(self) -> X87PopCount {
        match X87PopCount::decode((self.0 >> 3) & 3) {
            Some(count) => count,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn empty_fault(self) -> X87StackFault {
        if self.0 & Self::SUPPRESS_EMPTY_FAULT == 0 {
            X87StackFault::Raise
        } else {
            X87StackFault::Suppress
        }
    }
}

impl AuxValue for X87StoreOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Floating-point width and stack effect for an x87 memory store.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct X87FloatStoreOp(u8);

impl X87FloatStoreOp {
    const POP_SHIFT: u8 = 2;
    const ORDER_SHIFT: u8 = 3;

    #[must_use]
    pub const fn new(
        size: crate::AccessSize,
        pop_count: X87PopCount,
        order: crate::MemoryOrder,
    ) -> Self {
        assert!(matches!(
            size,
            crate::AccessSize::Dword | crate::AccessSize::Qword
        ));
        assert!(matches!(pop_count, X87PopCount::None | X87PopCount::One));
        Self(
            (size as u8)
                | ((pop_count as u8) << Self::POP_SHIFT)
                | ((order as u8) << Self::ORDER_SHIFT),
        )
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= 32 {
            return None;
        }
        let size = crate::AccessSize::decode(encoded & 3);
        let pop_count = X87PopCount::decode(((encoded >> Self::POP_SHIFT) & 1) as u8);
        let order = crate::MemoryOrder::decode((encoded >> Self::ORDER_SHIFT) & 3);
        if matches!(
            size,
            Some(crate::AccessSize::Dword | crate::AccessSize::Qword)
        ) && pop_count.is_some()
            && order.is_some()
        {
            Some(Self(encoded as u8))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn size(self) -> crate::AccessSize {
        match crate::AccessSize::decode((self.0 & 3) as u64) {
            Some(size) => size,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn pop_count(self) -> X87PopCount {
        match X87PopCount::decode((self.0 >> Self::POP_SHIFT) & 1) {
            Some(count) => count,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn memory_order(self) -> crate::MemoryOrder {
        match crate::MemoryOrder::decode(((self.0 >> Self::ORDER_SHIFT) & 3) as u64) {
            Some(order) => order,
            None => unreachable!(),
        }
    }
}

impl AuxValue for X87FloatStoreOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Integer width, rounding behavior, and stack effect for an x87 memory store.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct X87IntegerStoreOp(u8);

impl X87IntegerStoreOp {
    const POP: u8 = 1 << 2;
    const TRUNCATE: u8 = 1 << 3;

    #[must_use]
    pub const fn new(size: crate::AccessSize, pop: bool, truncate: bool) -> Self {
        assert!(matches!(
            size,
            crate::AccessSize::Word | crate::AccessSize::Dword | crate::AccessSize::Qword
        ));
        Self((size as u8) | ((pop as u8) << 2) | ((truncate as u8) << 3))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= 16
            || !matches!(
                crate::AccessSize::decode(encoded & 3),
                Some(crate::AccessSize::Word | crate::AccessSize::Dword | crate::AccessSize::Qword)
            )
        {
            None
        } else {
            Some(Self(encoded as u8))
        }
    }

    #[must_use]
    pub const fn size(self) -> crate::AccessSize {
        match crate::AccessSize::decode((self.0 & 3) as u64) {
            Some(size) => size,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn pops(self) -> bool {
        self.0 & Self::POP != 0
    }

    #[must_use]
    pub const fn truncates(self) -> bool {
        self.0 & Self::TRUNCATE != 0
    }
}

impl AuxValue for X87IntegerStoreOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Stateful x87 stack operation.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum X87StackAction {
    Exchange,
    Free,
    FreePop,
    Increment,
    Decrement,
}

/// Stack action and optional logical ST(i) operand.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct X87StackOp(u8);

impl X87StackOp {
    const ACTION_SHIFT: u8 = 3;

    #[must_use]
    pub const fn exchange(index: X87StackIndex) -> Self {
        Self(index.get() | ((X87StackAction::Exchange as u8) << Self::ACTION_SHIFT))
    }

    #[must_use]
    pub const fn free(index: X87StackIndex) -> Self {
        Self(index.get() | ((X87StackAction::Free as u8) << Self::ACTION_SHIFT))
    }

    #[must_use]
    pub const fn free_pop(index: X87StackIndex) -> Self {
        Self(index.get() | ((X87StackAction::FreePop as u8) << Self::ACTION_SHIFT))
    }

    pub const INCREMENT: Self = Self((X87StackAction::Increment as u8) << Self::ACTION_SHIFT);
    pub const DECREMENT: Self = Self((X87StackAction::Decrement as u8) << Self::ACTION_SHIFT);

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= 40 {
            return None;
        }
        let action = (encoded as u8) >> Self::ACTION_SHIFT;
        let index = (encoded as u8) & 7;
        if action >= 5 || (action >= X87StackAction::Increment as u8 && index != 0) {
            None
        } else {
            Some(Self(encoded as u8))
        }
    }

    #[must_use]
    pub const fn action(self) -> X87StackAction {
        match self.0 >> Self::ACTION_SHIFT {
            0 => X87StackAction::Exchange,
            1 => X87StackAction::Free,
            2 => X87StackAction::FreePop,
            3 => X87StackAction::Increment,
            4 => X87StackAction::Decrement,
            _ => unreachable!(),
        }
    }

    #[must_use]
    pub const fn index(self) -> X87StackIndex {
        match X87StackIndex::new(self.0 & 7) {
            Some(index) => index,
            None => unreachable!(),
        }
    }
}

impl AuxValue for X87StackOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Complex x87 operation implemented by the runtime soft-float boundary.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum X87ComplexOp {
    Sine,
    Cosine,
    SineCosine,
    PartialTangent,
    PartialArctangent,
    Yl2x,
    Yl2xp1,
    TwoToXMinusOne,
    Remainder,
    Remainder1,
    Scale,
    Extract,
    Examine,
    SquareRoot,
    RoundToInteger,
}

impl X87ComplexOp {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Sine),
            1 => Some(Self::Cosine),
            2 => Some(Self::SineCosine),
            3 => Some(Self::PartialTangent),
            4 => Some(Self::PartialArctangent),
            5 => Some(Self::Yl2x),
            6 => Some(Self::Yl2xp1),
            7 => Some(Self::TwoToXMinusOne),
            8 => Some(Self::Remainder),
            9 => Some(Self::Remainder1),
            10 => Some(Self::Scale),
            11 => Some(Self::Extract),
            12 => Some(Self::Examine),
            13 => Some(Self::SquareRoot),
            14 => Some(Self::RoundToInteger),
            _ => None,
        }
    }
}

impl AuxValue for X87ComplexOp {
    fn encode(self) -> u64 {
        self as u64
    }
}

/// Unary transformation of ST(0).
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum X87UnaryOp {
    Negate,
    Absolute,
}

impl X87UnaryOp {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Negate),
            1 => Some(Self::Absolute),
            _ => None,
        }
    }
}

impl AuxValue for X87UnaryOp {
    fn encode(self) -> u64 {
        self as u64
    }
}

/// x86 condition selected from a semantic flags value.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum ConditionCode {
    Overflow,
    NotOverflow,
    Below,
    AboveOrEqual,
    Equal,
    NotEqual,
    BelowOrEqual,
    Above,
    Sign,
    NotSign,
    Parity,
    NotParity,
    Less,
    GreaterOrEqual,
    LessOrEqual,
    Greater,
}

impl ConditionCode {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Overflow),
            1 => Some(Self::NotOverflow),
            2 => Some(Self::Below),
            3 => Some(Self::AboveOrEqual),
            4 => Some(Self::Equal),
            5 => Some(Self::NotEqual),
            6 => Some(Self::BelowOrEqual),
            7 => Some(Self::Above),
            8 => Some(Self::Sign),
            9 => Some(Self::NotSign),
            10 => Some(Self::Parity),
            11 => Some(Self::NotParity),
            12 => Some(Self::Less),
            13 => Some(Self::GreaterOrEqual),
            14 => Some(Self::LessOrEqual),
            15 => Some(Self::Greater),
            _ => None,
        }
    }

    #[must_use]
    pub const fn flag_mask(self) -> FlagMask {
        match self {
            Self::Overflow | Self::NotOverflow => FlagMask::OF,
            Self::Below | Self::AboveOrEqual => FlagMask::CF,
            Self::Equal | Self::NotEqual => FlagMask::ZF,
            Self::BelowOrEqual | Self::Above => FlagMask::CF.union(FlagMask::ZF),
            Self::Sign | Self::NotSign => FlagMask::SF,
            Self::Parity | Self::NotParity => FlagMask::PF,
            Self::Less | Self::GreaterOrEqual => FlagMask::SF.union(FlagMask::OF),
            Self::LessOrEqual | Self::Greater => {
                FlagMask::ZF.union(FlagMask::SF).union(FlagMask::OF)
            }
        }
    }

    #[must_use]
    pub const fn inverted(self) -> Self {
        match Self::decode((self as u64) ^ 1) {
            Some(condition) => condition,
            None => unreachable!(),
        }
    }
}

impl AuxValue for ConditionCode {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// AArch64 condition evaluated directly from PSTATE.NZCV.
///
/// The numeric values are the architectural condition encodings. The x86
/// lifter resolves carry polarity before selecting one of these conditions.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum NzcvCondition {
    Equal = 0,
    NotEqual = 1,
    CarrySet = 2,
    CarryClear = 3,
    Minus = 4,
    Plus = 5,
    Overflow = 6,
    NotOverflow = 7,
    Higher = 8,
    LowerOrSame = 9,
    GreaterOrEqual = 10,
    Less = 11,
    Greater = 12,
    LessOrEqual = 13,
}

impl NzcvCondition {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Equal),
            1 => Some(Self::NotEqual),
            2 => Some(Self::CarrySet),
            3 => Some(Self::CarryClear),
            4 => Some(Self::Minus),
            5 => Some(Self::Plus),
            6 => Some(Self::Overflow),
            7 => Some(Self::NotOverflow),
            8 => Some(Self::Higher),
            9 => Some(Self::LowerOrSame),
            10 => Some(Self::GreaterOrEqual),
            11 => Some(Self::Less),
            12 => Some(Self::Greater),
            13 => Some(Self::LessOrEqual),
            _ => None,
        }
    }

    #[must_use]
    pub const fn flag_mask(self) -> FlagMask {
        match self {
            Self::Equal | Self::NotEqual => FlagMask::ZF,
            Self::CarrySet | Self::CarryClear => FlagMask::CF,
            Self::Minus | Self::Plus => FlagMask::SF,
            Self::Overflow | Self::NotOverflow => FlagMask::OF,
            Self::Higher | Self::LowerOrSame => FlagMask::CF.union(FlagMask::ZF),
            Self::GreaterOrEqual | Self::Less => FlagMask::SF.union(FlagMask::OF),
            Self::Greater | Self::LessOrEqual => {
                FlagMask::ZF.union(FlagMask::SF).union(FlagMask::OF)
            }
        }
    }
}

impl AuxValue for NzcvCondition {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// NZCV condition and whether lowering must retain the incoming PSTATE.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct NzcvControl(u8);

impl NzcvControl {
    const PRESERVE_NZCV: u8 = 1 << 4;

    #[must_use]
    pub const fn new(condition: NzcvCondition) -> Self {
        Self(condition as u8 | Self::PRESERVE_NZCV)
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded & !0x1f != 0 {
            return None;
        }
        let control = Self(encoded as u8);
        match NzcvCondition::decode((control.0 & 0xf) as u64) {
            Some(_) => Some(control),
            None => None,
        }
    }

    #[must_use]
    pub const fn condition(self) -> NzcvCondition {
        match NzcvCondition::decode((self.0 & 0xf) as u64) {
            Some(condition) => condition,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn preserve_nzcv(self) -> bool {
        self.0 & Self::PRESERVE_NZCV != 0
    }

    #[must_use]
    pub const fn discard_nzcv(self) -> Self {
        Self(self.0 & !Self::PRESERVE_NZCV)
    }
}

impl AuxValue for NzcvControl {
    #[inline]
    fn encode(self) -> u64 {
        self.0 as u64
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct ParityControl {
    mask: bool,
    invert: bool,
    boolean_input: bool,
}

impl ParityControl {
    #[must_use]
    pub const fn new(mask: bool, invert: bool) -> Self {
        Self {
            mask,
            invert,
            boolean_input: false,
        }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded < 8 {
            Some(Self {
                mask: encoded & 1 != 0,
                invert: encoded & 2 != 0,
                boolean_input: encoded & 4 != 0,
            })
        } else {
            None
        }
    }

    #[must_use]
    pub const fn mask(self) -> bool {
        self.mask
    }

    #[must_use]
    pub const fn invert(self) -> bool {
        self.invert
    }

    /// Marks the raw PF source as an already-normalized Boolean.
    #[must_use]
    pub const fn with_boolean_input(self) -> Self {
        Self {
            boolean_input: true,
            ..self
        }
    }

    #[must_use]
    pub const fn boolean_input(self) -> bool {
        self.boolean_input
    }
}

impl AuxValue for ParityControl {
    #[inline]
    fn encode(self) -> u64 {
        self.mask as u64 | ((self.invert as u64) << 1) | ((self.boolean_input as u64) << 2)
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
pub struct RmifControl {
    rotate: u8,
    mask: u8,
}

impl RmifControl {
    #[must_use]
    pub const fn new(rotate: u8, mask: u8) -> Option<Self> {
        if rotate < 64 && mask < 16 {
            Some(Self { rotate, mask })
        } else {
            None
        }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded & !0xf3f != 0 {
            return None;
        }
        Self::new((encoded & 0x3f) as u8, ((encoded >> 8) & 0xf) as u8)
    }

    #[must_use]
    pub const fn rotate(self) -> u8 {
        self.rotate
    }

    #[must_use]
    pub const fn mask(self) -> u8 {
        self.mask
    }
}

impl AuxValue for RmifControl {
    #[inline]
    fn encode(self) -> u64 {
        self.rotate as u64 | ((self.mask as u64) << 8)
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum IntegerSize {
    I8,
    I16,
    I32,
    I64,
}

impl IntegerSize {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::I8),
            1 => Some(Self::I16),
            2 => Some(Self::I32),
            3 => Some(Self::I64),
            _ => None,
        }
    }

    #[must_use]
    pub const fn bits(self) -> u8 {
        match self {
            Self::I8 => 8,
            Self::I16 => 16,
            Self::I32 => 32,
            Self::I64 => 64,
        }
    }

    #[must_use]
    pub const fn from_type(ty: Type) -> Option<Self> {
        match ty {
            Type::I8 => Some(Self::I8),
            Type::I16 => Some(Self::I16),
            Type::I32 => Some(Self::I32),
            Type::I64 => Some(Self::I64),
            _ => None,
        }
    }
}

impl AuxValue for IntegerSize {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// AArch64 shifted-register modifier.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum ShiftType {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

impl ShiftType {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Lsl),
            1 => Some(Self::Lsr),
            2 => Some(Self::Asr),
            3 => Some(Self::Ror),
            _ => None,
        }
    }
}

impl AuxValue for ShiftType {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// Flag update mode for a variable scalar shift.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct ShiftFlagsControl(u8);

impl ShiftFlagsControl {
    #[must_use]
    pub const fn new(shift: ShiftType, inverted_carry: bool) -> Self {
        Self((shift as u8) | ((inverted_carry as u8) << 2))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded < 8 && ShiftType::decode(encoded & 3).is_some() {
            Some(Self(encoded as u8))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn shift(self) -> ShiftType {
        match ShiftType::decode((self.0 & 3) as u64) {
            Some(shift) => shift,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn inverted_carry(self) -> bool {
        self.0 & 4 != 0
    }
}

impl AuxValue for ShiftFlagsControl {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Direction of a scalar rotate and its partial flag update.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum RotateDirection {
    Left,
    Right,
}

impl RotateDirection {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Left),
            1 => Some(Self::Right),
            _ => None,
        }
    }
}

impl AuxValue for RotateDirection {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// AArch64 register shift packed into an instruction payload.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct Shift(u8);

impl Shift {
    #[must_use]
    pub const fn new(ty: ShiftType, amount: u8) -> Option<Self> {
        if amount < 64 {
            Some(Self(((ty as u8) << 6) | amount))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded <= u8::MAX as u64 {
            Some(Self(encoded as u8))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn ty(self) -> ShiftType {
        match ShiftType::decode((self.0 >> 6) as u64) {
            Some(ty) => ty,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn amount(self) -> u8 {
        self.0 & 0x3f
    }
}

impl AuxValue for Shift {
    #[inline]
    fn encode(self) -> u64 {
        self.0 as u64
    }
}

/// Contiguous scalar bit range encoded as a least-significant bit and width.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct BitRange(u16);

impl BitRange {
    #[must_use]
    pub const fn new(lsb: u8, bits: u8) -> Option<Self> {
        if bits == 0 || lsb >= 64 || (lsb as u16) + (bits as u16) > 64 {
            return None;
        }
        Some(Self(u16::from_le_bytes([lsb, bits])))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > u16::MAX as u64 {
            return None;
        }
        let [lsb, bits] = (encoded as u16).to_le_bytes();
        Self::new(lsb, bits)
    }

    #[must_use]
    pub const fn lsb(self) -> u8 {
        self.0.to_le_bytes()[0]
    }

    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0.to_le_bytes()[1]
    }
}

impl AuxValue for BitRange {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[repr(transparent)]
pub struct FlagMask(u8);

impl FlagMask {
    pub const NONE: Self = Self(0);
    pub const CF: Self = Self(1 << 0);
    pub const PF: Self = Self(1 << 1);
    pub const AF: Self = Self(1 << 2);
    pub const ZF: Self = Self(1 << 3);
    pub const SF: Self = Self(1 << 4);
    pub const OF: Self = Self(1 << 5);
    pub const NZCV: Self = Self::CF.union(Self::ZF).union(Self::SF).union(Self::OF);
    pub const ARITHMETIC: Self = Self((1 << 6) - 1);

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded <= Self::ARITHMETIC.0 as u64 {
            Some(Self(encoded as u8))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[must_use]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

impl AuxValue for FlagMask {
    #[inline]
    fn encode(self) -> u64 {
        self.0 as u64
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum RandomKind {
    Random,
    Seed,
}

impl RandomKind {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Random),
            1 => Some(Self::Seed),
            _ => None,
        }
    }
}

impl AuxValue for RandomKind {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum TimestampOrder {
    Relaxed,
    PriorLoads,
}

impl TimestampOrder {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Relaxed),
            1 => Some(Self::PriorLoads),
            _ => None,
        }
    }
}

impl AuxValue for TimestampOrder {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

impl AuxValue for FenceKind {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

impl AuxValue for crate::CacheLineAccess {
    #[inline]
    fn encode(self) -> u64 {
        self.encode()
    }
}

impl AuxValue for crate::StringScanAccess {
    #[inline]
    fn encode(self) -> u64 {
        self.encode()
    }
}

impl AuxValue for crate::StringCompareAccess {
    #[inline]
    fn encode(self) -> u64 {
        self.encode()
    }
}

impl AuxValue for PrefetchKind {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

impl AuxValue for StateSlot {
    fn encode(self) -> u64 {
        self.encoding().into()
    }
}

aarch64_ir_macros::define_ops! {
    #[pure]
    Nop() -> ();

    ProcessorYield() -> ();

    // WAITPKG operations whose monitor semantics cannot be represented by the
    // host ISA. They remain explicit so codegen can enforce the WFxT feature.
    UserMonitor() -> ();

    UserWait() -> ();

    // Low-power wait until the architectural counter reaches the guest TSC deadline.
    WaitForEventTimeout(deadline: I64) -> ();

    #[state]
    #[faultable]
    InterruptPoll() -> ();

    #[pure]
    #[typevar(T: I8 | I16 | I32 | I64 | Address32 | Address64)]
    #[aux(value: u64)]
    Immediate() -> (value: T);

    // Address derived from a guest executable image. Shared-code artifacts
    // retain this distinction so another process can adjust for its load base.
    #[pure]
    #[aux(address: u64)]
    GuestAddress() -> (value: I64);

    #[pure]
    Copy(input) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    Add(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: base)]
    #[typevar(T: I8 | I16 | I32 | I64)]
    #[aux(offset: u64)]
    AddConstant(base: T) -> (value: T);

    #[pure]
    #[coalesce(value: lhs)]
    #[aux(shift: crate::Shift)]
    AddShift(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    #[aux(shift: u64)]
    AddSigned32(lhs: I64, rhs: I32) -> (value: I64);

    #[pure]
    #[coalesce(value: lhs)]
    Sub(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    #[aux(shift: crate::Shift)]
    SubShift(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    #[aux(shift: u64)]
    SubSigned32(lhs: I64, rhs: I32) -> (value: I64);

    #[pure]
    #[implicit_nzcv_clobber]
    #[coalesce(value: input)]
    #[typevar(T: I32 | I64)]
    #[aux(discard_nzcv: u64)]
    Abs(input: T) -> (value: T);

    #[pure]
    #[coalesce(value: input)]
    #[typevar(T: I32 | I64)]
    AbsNzcv(input: T) -> (value: T);

    #[pure]
    #[coalesce(value: lhs)]
    Mul(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: addend)]
    #[typevar(T: I32 | I64)]
    MulAdd(lhs: T, rhs: T, addend: T) -> (value: T);

    #[pure]
    #[coalesce(value: minuend)]
    #[typevar(T: I32 | I64)]
    MulSub(lhs: T, rhs: T, minuend: T) -> (value: T);

    #[pure]
    #[typevar(S: I8 | I16 | I32 | I64)]
    #[aux(size: crate::AccessSize)]
    Crc32(checksum: I32, input: S) -> (value: I32);

    #[pure]
    #[late_use(lhs, rhs)]
    UnsignedMulWide(lhs, rhs) -> (low, high);

    #[pure]
    #[late_use(lhs, rhs)]
    SignedMulWide(lhs, rhs) -> (low, high);

    #[pure]
    #[typevar(T: I32 | I64)]
    ParallelBitDeposit(input: T, mask: T) -> (value: T);

    #[pure]
    #[typevar(T: I32 | I64)]
    ParallelBitExtract(input: T, mask: T) -> (value: T);

    // Integer division, quotient and remainder. The caller must have
    // established that the division cannot fault: a non-zero divisor and a
    // quotient that fits the result width. x86's faulting cases stay on the
    // runtime path.
    #[pure]
    #[late_use(dividend, divisor)]
    UnsignedDivide(dividend, divisor) -> (quotient, remainder);

    #[pure]
    #[late_use(dividend, divisor)]
    SignedDivide(dividend, divisor) -> (quotient, remainder);

    // Full-width x86 division. The upper-zero case stays native; every other
    // case is handed to the runtime. Quotient and remainder retain low and
    // high respectively when runtime is set, keeping guest state unchanged.
    #[pure]
    #[implicit_nzcv_clobber]
    #[late_use(low, high, divisor)]
    UnsignedDivideWide(low: I64, high: I64, divisor: I64)
        -> (quotient: I64, remainder: I64, runtime: I32);

    #[pure]
    #[coalesce(value: lhs)]
    And(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    AndNot(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    #[aux(shift: crate::Shift)]
    AndShift(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    Or(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    #[aux(shift: crate::Shift)]
    OrShift(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    Xor(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    #[aux(shift: crate::Shift)]
    XorShift(lhs, rhs) -> (value);

    #[pure]
    #[aux(operation: crate::VectorBinaryOp)]
    VectorBinary(lhs, rhs) -> (value);

    #[pure]
    VectorSumAbsoluteDifferences(lhs: V128, rhs: V128) -> (value: V128);

    #[pure]
    VectorUabdl(lhs: V128, rhs: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: input)]
    #[aux(element: crate::ElementSize)]
    VectorUqshl(input: V128, count: I8) -> (value: V128);

    #[pure]
    #[late_use(input)]
    VectorMinPosition(input: V128) -> (value: V128);

    // Produces the CF/ZF bits for x86 PTEST over one 128-bit slice.
    #[pure]
    #[implicit_nzcv_clobber]
    VectorTest(lhs: V128, rhs: V128) -> (word: I32);

    // Produces the CF/ZF bits for x86 VTEST over one 128-bit slice.
    #[pure]
    #[implicit_nzcv_clobber]
    #[aux(element: crate::ElementSize)]
    VectorSignTest(lhs: V128, rhs: V128) -> (word: I32);

    #[pure]
    #[aux(kind: crate::VectorConstantKind)]
    VectorConstant() -> (value: V128);

    #[pure]
    VectorByteMask(input: V128, weights: V128) -> (word: I32);

    #[pure]
    #[aux(element: crate::ElementSize)]
    VectorSignMask(input: V128) -> (word: I32);

    #[state]
    #[faultable]
    #[fp]
    #[implicit_nzcv_clobber]
    #[coalesce(value: lhs)]
    #[aux(operation: crate::FpBinaryOp)]
    VectorFpBinary(lhs, rhs) -> (value);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: lhs)]
    #[aux(size: crate::FpSize)]
    VectorFpAddSub(lhs: V128, rhs: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: lhs)]
    #[aux(operation: crate::FpBinaryOp)]
    VectorFpHorizontal(lhs: V128, rhs: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: lhs)]
    #[aux(operation: crate::FpDotOp)]
    VectorFpDot(lhs: V128, rhs: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: addend)]
    #[aux(operation: crate::FpFmaOp)]
    VectorFpFma(lhs: V128, rhs: V128, addend: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[late_use(
        lower_lhs,
        lower_rhs,
        lower_addend,
        upper_lhs,
        upper_rhs,
        upper_addend,
    )]
    #[coalesce(lower: lower_addend, upper: upper_addend)]
    #[aux(operation: crate::FpFmaOp)]
    VectorFpFmaPair(
        lower_lhs: V128,
        lower_rhs: V128,
        lower_addend: V128,
        upper_lhs: V128,
        upper_rhs: V128,
        upper_addend: V128,
    ) -> (lower: V128, upper: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: merge)]
    #[aux(operation: crate::FpFmaOp)]
    ScalarFpFma(
        merge: V128,
        lhs: V128,
        rhs: V128,
        addend: V128,
    ) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[aux(size: crate::FpSize)]
    VectorFpSqrt(input) -> (value);

    #[state]
    #[faultable]
    #[fp]
    #[aux(size: crate::FpSize)]
    ScalarFpSqrt(merge, input) -> (value);

    #[pure]
    #[fp]
    #[coalesce(value: input)]
    #[aux(kind: crate::FpEstimateKind)]
    VectorFpEstimate(input: V128) -> (value: V128);

    #[pure]
    #[fp]
    #[coalesce(value: merge)]
    #[aux(kind: crate::FpEstimateKind)]
    ScalarFpEstimate(merge: V128, input: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: input)]
    #[aux(operation: crate::FpRoundOp)]
    VectorFpRound(input: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: merge)]
    #[aux(operation: crate::FpRoundOp)]
    ScalarFpRound(merge: V128, input: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: input)]
    #[aux(operation: crate::FpToIntOp)]
    VectorFpToSigned(input: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[aux(operation: crate::FpToIntOp)]
    VectorFpToSignedPair(lower: V128, upper: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: input)]
    #[aux(target: crate::FpSize)]
    VectorSignedToFp(input: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[aux(target: crate::FpSize)]
    VectorSignedToFpPair(input: V128) -> (lower: V128, upper: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: input)]
    #[aux(half: crate::VectorHalf)]
    VectorFpWiden(input: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: input)]
    VectorFpNarrow(input: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: lower)]
    #[late_use(upper)]
    VectorFpNarrowPair(lower: V128, upper: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: input)]
    #[aux(half: crate::VectorHalf)]
    VectorFp16ToFp32(input: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: input)]
    #[aux(operation: crate::FpRoundOp)]
    VectorFp32ToFp16(input: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: lower)]
    #[late_use(upper)]
    #[aux(operation: crate::FpRoundOp)]
    VectorFp32ToFp16Pair(lower: V128, upper: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: merge)]
    #[aux(target: crate::FpSize)]
    ScalarFpConvert(merge: V128, input: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[typevar(T: I32 | I64)]
    #[coalesce(value: merge)]
    #[aux(size: crate::FpSize)]
    ScalarSignedToFp(merge: V128, input: T) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[typevar(T: I32 | I64)]
    #[aux(operation: crate::FpToIntOp)]
    ScalarFpToSigned(input: V128) -> (value: T);

    #[state]
    #[faultable]
    #[fp]
    #[clobbers_nzcv]
    #[aux(operation: crate::FpCompareOp)]
    FpCompare(lhs: V128, rhs: V128) -> ();

    #[state]
    #[faultable]
    #[fp]
    #[implicit_nzcv_clobber]
    #[coalesce(value: lhs)]
    #[aux(operation: crate::FpMaskCompareOp)]
    ScalarFpMaskCompare(lhs: V128, rhs: V128) -> (value: V128);

    #[state]
    #[faultable]
    #[fp]
    #[coalesce(value: lhs)]
    #[aux(operation: crate::FpMaskCompareOp)]
    VectorFpMaskCompare(lhs: V128, rhs: V128) -> (value: V128);

    #[pure]
    #[aux(operation: crate::VectorUnaryOp)]
    VectorUnary(input) -> (value);

    #[pure]
    #[aux(operation: crate::VectorNarrowOp)]
    VectorNarrow(lhs, rhs) -> (value);

    #[pure]
    #[aux(operation: crate::VectorExtendOp)]
    VectorExtend(input) -> (value);

    #[pure]
    #[aux(operation: crate::VectorHorizontalOp)]
    VectorHorizontal(lhs, rhs) -> (value);

    #[pure]
    #[aux(offset: crate::VectorExtractOffset)]
    VectorExtract(lower, upper) -> (value);

    #[pure]
    #[aux(element: crate::ElementSize)]
    ScalarToVector(input) -> (value);

    #[pure]
    #[aux(element: crate::ElementSize)]
    VectorMoveScalar(input) -> (value);

    #[pure]
    #[aux(element: crate::ElementSize)]
    VectorBroadcast(input) -> (value);

    #[pure]
    VectorZero() -> (value);

    #[pure]
    #[coalesce(value: state)]
    AesEncryptRound(state: V128, key: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: state)]
    AesDecryptRound(state: V128, key: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: input)]
    AesMixColumns(input: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: input)]
    AesInverseMixColumns(input: V128) -> (value: V128);

    #[pure]
    #[late_use(swizzle)]
    #[aux(round_constant: u64)]
    AesKeyGenAssist(input: V128, swizzle: V128) -> (value: V128);

    #[pure]
    #[aux(mask: crate::VectorShuffleMask)]
    VectorShuffle(input) -> (value);

    #[pure]
    #[coalesce(value: lhs)]
    #[aux(mask: crate::VectorShuffle2Mask)]
    VectorShuffle2(lhs: V128, rhs: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: lhs)]
    #[aux(mask: crate::VectorBlendMask)]
    VectorBlend(lhs, rhs) -> (value);

    #[pure]
    #[coalesce(value: mask)]
    VectorSelect(mask: V128, on_true: V128, on_false: V128) -> (value: V128);

    #[pure]
    VectorTableLookup(table, indices) -> (value);

    #[pure]
    VectorTableLookup2(first: V128, second: V128, indices: V128) -> (value: V128);

    // Low 16 bits contain IntRes2; bits 16..31 contain the architectural
    // RFLAGS word produced by the comparison.
    #[pure]
    #[implicit_nzcv_clobber]
    #[aux(control: crate::PackedStringControl)]
    PackedStringCompareImplicit(lhs: V128, rhs: V128) -> (packed: I64);

    #[pure]
    #[implicit_nzcv_clobber]
    #[typevar(T: I32 | I64)]
    #[aux(control: crate::PackedStringControl)]
    PackedStringCompareExplicit(
        lhs: V128,
        rhs: V128,
        lhs_length: T,
        rhs_length: T,
    ) -> (packed: I64);

    #[pure]
    #[aux(element: crate::ElementSize)]
    VectorMaskFromBits(mask: I32) -> (value: V128);

    #[pure]
    #[aux(kind: crate::Sha1RoundKind)]
    #[coalesce(value: abcd)]
    Sha1Rounds(abcd: V128, e: V128, wk: V128) -> (value: V128);

    #[pure]
    Sha1Hash(input: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: base)]
    Sha1ScheduleUpdate1(base: V128, input: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: abcd)]
    Sha256Rounds1(abcd: V128, efgh: V128, wk: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: efgh)]
    Sha256Rounds2(efgh: V128, abcd: V128, wk: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: base)]
    Sha256ScheduleUpdate0(base: V128, input: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: base)]
    Sha256ScheduleUpdate1(base: V128, lower: V128, upper: V128) -> (value: V128);

    #[pure]
    #[aux(lane: crate::VectorLane)]
    VectorExtractElement(input) -> (value);

    #[pure]
    #[aux(lane: crate::VectorLane)]
    VectorInsertElement(base, input) -> (value);

    #[reads_memory]
    #[faultable]
    #[coalesce(value: vector)]
    #[aux(access: crate::VectorElementMemory)]
    LoadVectorElement(vector, base, index) -> (value);

    #[reads_memory]
    #[faultable]
    #[coalesce(value: vector, mask_value: mask)]
    #[aux(access: crate::VectorElementMemory)]
    VectorGatherLane(vector: V128, mask: V128, base, index)
        -> (value: V128, mask_value: V128);

    #[reads_memory]
    #[faultable]
    #[fault_early_clobber]
    #[late_use(mask)]
    #[aux(address: crate::MemoryOperand)]
    LoadVectorMasked(mask: V128, base, index) -> (value: V128);

    #[writes_memory]
    #[faultable]
    #[aux(address: crate::MemoryOperand)]
    StoreVectorMasked(mask: V128, value: V128, base, index) -> ();

    #[pure]
    #[aux(operation: crate::VectorWideningMultiplyOp)]
    VectorWideningMultiply(lhs, rhs) -> (value);

    // Pairwise u8 * i16 products summed with signed i16 saturation. The signed
    // inputs are the lower and upper byte halves widened to i16 lanes.
    #[pure]
    #[late_use(unsigned, signed_lower, signed_upper)]
    VectorPairwiseMadd(unsigned: V128, signed_lower: V128, signed_upper: V128)
        -> (value: V128);

    #[pure]
    #[coalesce(value: lhs)]
    VectorRoundedMultiplyHigh(lhs: V128, rhs: V128) -> (value: V128);

    #[pure]
    #[coalesce(value: input)]
    #[aux(element: crate::ElementSize)]
    VectorSign(input: V128, control: V128) -> (value: V128);

    #[pure]
    #[aux(operation: crate::VectorShiftOp)]
    VectorShift(input, count) -> (value);

    #[pure]
    Not(input) -> (value);

    #[pure]
    Neg(input) -> (value);

    #[pure]
    ByteSwap(input) -> (value);

    #[pure]
    BitScanForward(input) -> (value);

    #[pure]
    BitScanReverse(input) -> (value);

    #[pure]
    CountLeadingZeros(input) -> (value);

    #[pure]
    CountTrailingZeros(input) -> (value);

    #[pure]
    PopulationCount(input) -> (value);

    #[pure]
    RotateLeft(input, count) -> (value);

    #[pure]
    RotateRight(input, count) -> (value);

    #[pure]
    #[typevar(T: I8 | I16 | I32 | I64)]
    #[coalesce(value: input)]
    #[aux(direction: crate::RotateDirection)]
    // `count` is the x86-masked, width-normalized count in 0..=T::BITS.
    RotateThroughCarry(input: T, count: I8, carry: I32) -> (value: T, flags: I32);

    #[pure]
    ShiftLeft(input, count) -> (value);

    #[pure]
    ShiftRight(input, count) -> (value);

    #[pure]
    ShiftRightSigned(input, count) -> (value);

    #[pure]
    #[coalesce(value: input)]
    #[aux(range: crate::BitRange)]
    ExtractBits(input) -> (value);

    #[pure]
    #[late_use(lhs, rhs, count)]
    FunnelShiftLeft(lhs, rhs, count) -> (value);

    #[pure]
    #[late_use(lhs, rhs, count)]
    FunnelShiftRight(lhs, rhs, count) -> (value);

    #[pure]
    ZeroExtend(input) -> (value);

    #[pure]
    SignExtend(input) -> (value);

    #[pure]
    #[coalesce(value: input)]
    Truncate(input) -> (value);

    #[pure]
    #[aux(index: u64)]
    Extract(input) -> (value);

    #[pure]
    #[coalesce(result: base)]
    #[late_use(value)]
    #[aux(index: u64)]
    Insert(base, value) -> (result);

    // NZCV is implicit machine state, while PF and AF are deferred raw values
    // in fixed registers.
    // The dead-flag pass rewrites the WithFlags forms to their flagless peers
    // when none of their implicit writes are observed.
    #[clobbers_nzcv]
    #[typevar(T: I32 | I64)]
    #[coalesce(value: lhs)]
    AddWithFlags(lhs: T, rhs: T) -> (value: T);

    #[clobbers_nzcv]
    #[typevar(T: I32 | I64)]
    #[coalesce(value: lhs)]
    SubWithFlags(lhs: T, rhs: T) -> (value: T);

    #[clobbers_nzcv]
    #[typevar(T: I32 | I64)]
    #[aux(size: crate::IntegerSize)]
    AddNzcv(lhs: T, rhs: T) -> ();

    #[clobbers_nzcv]
    #[typevar(T: I32 | I64)]
    #[aux(size: crate::IntegerSize)]
    SubNzcv(lhs: T, rhs: T) -> ();

    #[clobbers_nzcv]
    #[typevar(T: I32 | I64)]
    #[coalesce(value: lhs)]
    AndWithFlags(lhs: T, rhs: T) -> (value: T);

    #[clobbers_nzcv]
    #[typevar(T: I8 | I16 | I32 | I64)]
    #[aux(size: crate::IntegerSize)]
    TestNz(lhs: T, rhs: T) -> ();

    #[clobbers_nzcv]
    #[typevar(T: I8 | I16)]
    #[aux(size: crate::IntegerSize)]
    TestZ(lhs: T, rhs: T) -> ();

    #[typevar(T: I8 | I16 | I32 | I64)]
    #[coalesce(value: lhs)]
    Adc(lhs: T, rhs: T) -> (value: T);

    #[clobbers_nzcv]
    #[typevar(T: I32 | I64)]
    #[coalesce(value: lhs)]
    AdcWithFlags(lhs: T, rhs: T) -> (value: T);

    #[typevar(T: I8 | I16 | I32 | I64)]
    #[coalesce(value: lhs)]
    Sbb(lhs: T, rhs: T) -> (value: T);

    #[clobbers_nzcv]
    #[typevar(T: I32 | I64)]
    #[coalesce(value: lhs)]
    SbbWithFlags(lhs: T, rhs: T) -> (value: T);

    #[clobbers_nzcv]
    #[typevar(T: I8 | I16)]
    #[late_use(lhs, rhs)]
    NarrowAdc(lhs: T, rhs: T) -> (value: T);

    #[clobbers_nzcv]
    #[typevar(T: I8 | I16)]
    #[late_use(lhs, rhs)]
    NarrowSbb(lhs: T, rhs: T) -> (value: T);

    #[clobbers_nzcv]
    #[typevar(T: I32 | I64)]
    AdcNzcv(lhs: T, rhs: T) -> ();

    #[clobbers_nzcv]
    #[typevar(T: I32 | I64)]
    SbbNzcv(lhs: T, rhs: T) -> ();

    #[clobbers_nzcv]
    #[typevar(T: I8 | I16)]
    NarrowAdcNzcv(lhs: T, rhs: T, result: T) -> ();

    #[clobbers_nzcv]
    #[typevar(T: I8 | I16)]
    NarrowSbbNzcv(lhs: T, rhs: T, result: T) -> ();

    #[pure]
    LoadPf() -> (value: I32);

    #[typevar(T: I8 | I16 | I32 | I64)]
    StorePf(value: T) -> ();

    #[pure]
    LoadAf() -> (value: I32);

    #[typevar(T: I8 | I16 | I32 | I64)]
    StoreAf(value: T) -> ();

    #[pure]
    LoadNzcv() -> (value: I32);

    #[clobbers_nzcv]
    StoreNzcv(value: I32) -> ();

    #[clobbers_nzcv]
    #[aux(mask: crate::FlagMask)]
    InvalidateFlags() -> ();

    // Updates selected architectural flags from their RFLAGS bit positions.
    // A false condition leaves every flag unchanged.
    #[clobbers_nzcv]
    #[aux(mask: crate::FlagMask)]
    WriteRflags(value: I32, condition: I32) -> ();

    #[pure]
    #[typevar(T: I8 | I16 | I32 | I64)]
    #[implicit_nzcv_clobber]
    #[aux(control: crate::NzcvControl)]
    Icmp(lhs: T, rhs: T) -> (value: I32);

    #[pure]
    #[typevar(T: I8 | I16 | I32 | I64)]
    #[typevar(L: I8 | I16 | I32 | I64)]
    SignedMulRflags(lhs: T, rhs: T, low: L) -> (value: I32);

    #[clobbers_nzcv]
    #[typevar(T: I8 | I16 | I32 | I64)]
    #[typevar(C: I8 | I16 | I32 | I64)]
    #[late_use(result, input, count)]
    #[coalesce(pf: previous_pf)]
    #[aux(control: crate::ShiftFlagsControl)]
    ShiftFlags(result: T, input: T, count: C, previous_pf: I32) -> (pf: I32);

    #[typevar(T: I8 | I16 | I32 | I64)]
    #[typevar(C: I8 | I16 | I32 | I64)]
    #[clobbers_nzcv]
    #[aux(direction: crate::RotateDirection)]
    RotateFlags(result: T, count: C) -> ();

    #[pure]
    #[aux(condition: crate::NzcvCondition)]
    NzcvSelect() -> (condition: I32);

    #[pure]
    #[coalesce(condition: raw)]
    #[aux(control: crate::ParityControl)]
    Parity(raw: I32) -> (condition: I32);

    #[clobbers_nzcv]
    CarryInvert() -> ();

    #[clobbers_nzcv]
    #[aux(control: crate::RmifControl)]
    RmifNzcv(value: I64) -> ();

    #[clobbers_nzcv]
    #[aux(size: crate::IntegerSize)]
    SetSmallNzv(value: I32) -> ();

    #[clobbers_nzcv]
    AxFlag(inverted_overflow: I32) -> ();

    #[pure]
    #[implicit_nzcv_clobber]
    Select(condition, taken, skipped) -> (value);

    #[pure]
    #[coalesce(value: skipped)]
    SelectBool(condition: I32, taken, skipped) -> (value);

    #[pure]
    #[implicit_nzcv_clobber]
    #[aux(control: crate::NzcvControl)]
    SelectCmp(lhs, rhs, taken, skipped) -> (value);

    #[pure]
    #[implicit_nzcv_clobber]
    #[aux(control: crate::NzcvControl)]
    SelectTest(lhs, rhs, taken, skipped) -> (value);

    #[pure]
    #[aux(condition: crate::NzcvCondition)]
    SelectNzcv(taken, skipped) -> (value);

    #[pure]
    #[coalesce(value: input)]
    #[aux(condition: crate::NzcvCondition)]
    ConditionalIncrement(input, zero) -> (value);

    #[pure]
    IntToAddress(input) -> (address);

    #[pure]
    #[coalesce(value: address)]
    AddressToInt(address) -> (value);

    #[pure]
    AddressAdd(base, offset) -> (address);

    #[reads_memory]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    #[aux(kind: crate::PrefetchKind)]
    Prefetch(address: A) -> ();

    #[faultable]
    #[aux(alignment: crate::Alignment)]
    AlignmentCheck(address) -> ();

    #[faultable]
    #[aux(kind: crate::TrapKind)]
    TrapIf(condition: I32) -> ();

    #[reads_memory]
    #[faultable]
    #[aux(address: crate::MemoryOperand)]
    LoadMem(base, index) -> (value);

    #[reads_memory]
    #[faultable]
    #[late_use(base, index)]
    #[aux(address: crate::MemoryOperand)]
    LoadMemPair(base, index) -> (low, high);

    #[writes_memory]
    #[faultable]
    #[late_use(base, index)]
    #[aux(address: crate::MemoryOperand)]
    StoreMem(value, base, index) -> ();

    #[writes_memory]
    #[faultable]
    #[late_use(base, index)]
    #[aux(address: crate::MemoryOperand)]
    StoreMemPair(low, high, base, index) -> ();

    #[writes_memory]
    #[faultable]
    #[late_use(base, index)]
    #[aux(address: crate::MemoryOperand)]
    StoreMemIf(condition, value, base, index) -> ();

    #[writes_memory]
    #[faultable]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    #[typevar(V: I8 | I16 | I32 | I64)]
    #[coalesce(next_address: address, stored_value: value)]
    #[aux(access: crate::MemoryId)]
    Push(value: V, address: A) -> (next_address: A, stored_value: V);

    #[reads_memory]
    #[faultable]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    #[coalesce(next_address: address)]
    #[aux(access: crate::MemoryId)]
    Pop(address: A) -> (next_address: A, value);

    #[reads_memory]
    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[late_use(value, base, index)]
    #[aux(address: crate::MemoryOperand)]
    AtomicAddMem(value, base, index) -> (previous);

    #[reads_memory]
    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[late_use(value, base, index)]
    #[aux(address: crate::MemoryOperand)]
    AtomicSubMem(value, base, index) -> (previous);

    #[reads_memory]
    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[late_use(value, base, index)]
    #[aux(address: crate::MemoryOperand)]
    AtomicAndMem(value, base, index) -> (previous);

    #[reads_memory]
    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[late_use(value, base, index)]
    #[aux(address: crate::MemoryOperand)]
    AtomicOrMem(value, base, index) -> (previous);

    #[reads_memory]
    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[late_use(value, base, index)]
    #[aux(address: crate::MemoryOperand)]
    AtomicXorMem(value, base, index) -> (previous);

    #[reads_memory]
    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[late_use(base, index)]
    #[aux(address: crate::MemoryOperand)]
    AtomicNegMem(base, index) -> (previous);

    #[reads_memory]
    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[late_use(value, base, index)]
    #[aux(address: crate::MemoryOperand)]
    AtomicExchangeMem(value, base, index) -> (previous);

    #[reads_memory]
    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[late_use(expected, replacement, base, index)]
    #[aux(address: crate::MemoryOperand)]
    AtomicCompareExchangeMem(expected, replacement, base, index) -> (previous);

    #[reads_memory]
    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[late_use(expected_low, expected_high, replacement_low, replacement_high, base, index)]
    #[aux(address: crate::MemoryOperand)]
    AtomicCompareExchangePairMem(
        expected_low: I64,
        expected_high: I64,
        replacement_low: I64,
        replacement_high: I64,
        base,
        index,
    ) -> (previous_low: I64, previous_high: I64);

    #[reads_memory]
    #[faultable]
    #[fault_early_clobber]
    #[typevar(A: I32 | I64)]
    #[typevar(V: I32 | I64)]
    #[late_use(count, step, segment_base)]
    #[coalesce(next_address: address, value: previous)]
    #[aux(access: crate::MemoryId)]
    StringLoad(
        address: A,
        previous: V,
        count: A,
        step: I32,
        segment_base: I64
    ) -> (next_address: A, value: V);

    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[typevar(A: I32 | I64)]
    #[late_use(value, step)]
    #[coalesce(next_address: address, next_count: count)]
    #[aux(access: crate::MemoryId)]
    StringStore(
        address: A,
        value,
        count: A,
        step: I32
    ) -> (next_address: A, next_count: A);

    #[reads_memory]
    #[writes_memory]
    #[faultable]
    #[fault_early_clobber]
    #[typevar(A: I32 | I64)]
    #[late_use(step, segment_base)]
    #[coalesce(
        next_source: source_address,
        next_destination: destination_address,
        next_count: count
    )]
    #[aux(access: crate::MemoryId)]
    StringCopy(
        source_address: A,
        destination_address: A,
        count: A,
        step: I32,
        segment_base: I64
    ) -> (next_source: A, next_destination: A, next_count: A);

    #[reads_memory]
    #[faultable]
    #[fault_early_clobber]
    #[clobbers_nzcv]
    #[typevar(A: I32 | I64)]
    #[typevar(V: I8 | I16 | I32 | I64)]
    #[late_use(value, step)]
    #[coalesce(next_address: address, next_count: count)]
    #[aux(access: crate::StringScanAccess)]
    StringScan(
        address: A,
        value: V,
        count: A,
        step: I32
    ) -> (next_address: A, next_count: A);

    #[reads_memory]
    #[faultable]
    #[fault_early_clobber]
    #[clobbers_nzcv]
    #[typevar(A: I32 | I64)]
    #[late_use(step, segment_base)]
    #[coalesce(
        next_source: source_address,
        next_destination: destination_address,
        next_count: count
    )]
    #[aux(access: crate::StringCompareAccess)]
    StringCompare(
        source_address: A,
        destination_address: A,
        count: A,
        step: I32,
        segment_base: I64
    ) -> (next_source: A, next_destination: A, next_count: A);

    #[barrier]
    #[aux(kind: crate::FenceKind)]
    Fence() -> ();

    #[reads_memory]
    #[faultable]
    #[barrier]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    #[aux(access: crate::CacheLineAccess)]
    CacheLine(address: A) -> ();

    #[state]
    #[typevar(F: F32 | F64)]
    X87Push(value: F) -> ();

    #[state]
    #[aux(constant: crate::X87Constant)]
    X87PushConstant() -> ();

    #[state]
    #[aux(index: crate::X87StackIndex)]
    X87CopyPush() -> ();

    #[state]
    #[typevar(F: F32 | F64)]
    #[coalesce(result: target)]
    #[aux(operation: crate::X87BinaryOp)]
    X87BinaryValue(
        target: F64,
        target_valid: I32,
        value: F,
        valid: I32
    ) -> (result: F64);

    #[state]
    #[aux(operation: crate::X87BinaryOp)]
    X87BinaryInteger(value: I64) -> ();

    #[state]
    #[implicit_nzcv_clobber]
    #[aux(operation: crate::X87CompareOp)]
    X87CompareStack() -> (flags: I32);

    #[state]
    #[implicit_nzcv_clobber]
    #[typevar(F: F32 | F64)]
    #[aux(operation: crate::X87CompareValueOp)]
    X87CompareValue(value: F) -> (flags: I32);

    #[state]
    #[implicit_nzcv_clobber]
    #[aux(operation: crate::X87CompareValueOp)]
    X87CompareInteger(value: I64) -> (flags: I32);

    #[state]
    X87SetCondition(flags: I32) -> ();

    #[state]
    #[aux(operation: crate::X87StoreOp)]
    X87StoreStack() -> ();

    #[state]
    #[reads_memory]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    #[aux(field_size: crate::AccessSize)]
    X87LoadEnvironment(address: A) -> (control: I16);

    #[state]
    #[writes_memory]
    #[faultable]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    #[aux(operation: crate::X87FloatStoreOp)]
    X87StoreMemory(address: A) -> ();

    #[state]
    #[reads_memory]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    X87LoadExtended(address: A) -> ();

    #[state]
    #[reads_memory]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    X87LoadPackedBcd(address: A) -> ();

    #[state]
    #[writes_memory]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    X87StoreExtended(address: A) -> ();

    #[state]
    #[writes_memory]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    X87StorePackedBcd(address: A) -> ();

    #[state]
    #[aux(size: crate::AccessSize)]
    X87LoadInteger(value: I64) -> ();

    #[state]
    #[writes_memory]
    #[typevar(A: I32 | I64 | Address32 | Address64)]
    #[aux(operation: crate::X87IntegerStoreOp)]
    X87StoreInteger(address: A) -> ();

    #[state]
    #[aux(operation: crate::X87StackOp)]
    X87Stack() -> ();

    #[state]
    X87ClearTags() -> ();

    #[state]
    #[aux(register: crate::MmxRegister)]
    MmxRead() -> (value: I64);

    #[state]
    #[aux(register: crate::MmxRegister)]
    MmxWrite(value: I64) -> ();

    #[state]
    #[aux(index: crate::X87StackIndex)]
    X87ReadStack() -> (value: F64, valid: I32);

    #[state]
    X87ReadStatus() -> (value: I16, active: I16);

    #[state]
    X87ReadTagWord() -> (value: I16);

    #[state]
    X87WriteControl(value: I16) -> ();

    #[state]
    #[faultable]
    X87CheckExceptions(active: I16) -> ();

    #[state]
    X87ClearExceptions() -> ();

    #[state]
    X87Initialize() -> ();

    #[state]
    #[aux(index: crate::X87StackIndex)]
    X87ConditionalMove(condition: I32) -> ();

    #[state]
    #[aux(operation: crate::X87UnaryOp)]
    X87Unary() -> ();

    #[state]
    #[implicit_nzcv_clobber]
    X87Test() -> (flags: I32);

    #[state]
    #[aux(operation: crate::X87ComplexOp)]
    X87Complex() -> ();

    #[state]
    #[aux(slot: crate::StateSlot)]
    ReadState() -> (value);

    #[state]
    #[aux(slot: crate::StateSlot)]
    WriteState(value) -> ();

    #[state]
    #[faultable]
    SetFpMode(mxcsr: I32) -> ();

    // Sticky SIMD exceptions raised since entering guest code or loading MXCSR.
    #[state]
    MergeFpStatus(mxcsr: I32) -> (value: I32);

    // Guest-visible timestamp derived from the host architectural counter.
    // This is stateful because consecutive reads must remain distinct.
    #[state]
    #[aux(order: crate::TimestampOrder)]
    ReadTimestamp() -> (value);

    // Process-wide XCR0 image published by the runtime before guest entry, so
    // XGETBV can read it without returning to the frontend.
    #[state]
    ReadXcr0() -> (value: I64);

    #[state]
    #[implicit_nzcv_clobber]
    #[aux(kind: crate::RandomKind)]
    ReadRandom() -> (value: I64, success: I32);

    #[state]
    #[late_use(selector)]
    LoadSegmentLimit(selector: I16) -> (limit: I64, success: I32);

    #[pure]
    #[aux(element: crate::ElementSize)]
    VectorBroadcastLane(input: V128) -> (value: V128);

    // A relaxed scalar load sign-extended to the result's register width.
    #[reads_memory]
    #[faultable]
    #[aux(address: crate::MemoryOperand)]
    LoadSignedMem(base, index) -> (value);

    #[pure]
    #[aux(kind: crate::X87BinaryKind)]
    ScalarF64Binary(lhs: F64, rhs: F64) -> (result: F64);

    #[pure]
    #[aux(operation: crate::ScalarF64UnaryOp)]
    ScalarF64Unary(input: F64) -> (result: F64);

    #[pure]
    F32ToF64(input: F32) -> (result: F64);

    #[pure]
    F64ToF32(input: F64) -> (result: F32);

    #[pure]
    I64ToF64(input: I64) -> (result: F64);

    #[pure]
    #[aux(constant: crate::X87Constant)]
    ScalarF64Const() -> (result: F64);

    #[state]
    #[implicit_nzcv_clobber]
    #[aux(kind: crate::FpCompareKind)]
    ScalarF64Compare(lhs: F64, rhs: F64) -> (flags: I32);

    #[pure]
    #[implicit_nzcv_clobber]
    ScalarF64Select(condition: I32, taken: F64, skipped: F64) -> (result: F64);

    #[pure]
    #[implicit_nzcv_clobber]
    #[typevar(T: I16 | I32 | I64)]
    #[aux(operation: crate::ScalarF64ToIntOp)]
    ScalarF64ToInt(input: F64) -> (result: T);

    #[state]
    #[aux(guard: crate::X87WindowGuardOp)]
    X87WindowGuard() -> (failed: I32);

    #[state]
    #[aux(index: crate::X87StackIndex)]
    X87ReadRelative() -> (value: F64);

    #[state]
    #[aux(index: crate::X87StackIndex)]
    X87WriteRelative(value: F64) -> ();

    #[state]
    #[aux(meta: crate::X87CommitMetaOp)]
    X87CommitMeta() -> ();

    #[state]
    #[aux(index: crate::X87StackIndex)]
    X87ReadRelativeExt80() -> (value: V128);

    #[state]
    #[implicit_nzcv_clobber]
    #[aux(index: crate::X87StackIndex)]
    X87WriteRelativeExt80(value: V128) -> ();

    #[pure]
    #[aux(constant: crate::X87Constant)]
    Ext80Const() -> (result: V128);

    #[pure]
    #[implicit_nzcv_clobber]
    F64ToExt80(input: F64) -> (result: V128);

    #[pure]
    #[implicit_nzcv_clobber]
    I64ToExt80(input: I64) -> (result: V128);

    #[pure]
    #[implicit_nzcv_clobber]
    Ext80ToF32(input: V128) -> (result: F32);

    #[pure]
    #[implicit_nzcv_clobber]
    Ext80ToF64(input: V128) -> (result: F64);

    #[pure]
    #[implicit_nzcv_clobber]
    #[typevar(T: I16 | I32 | I64)]
    #[aux(operation: crate::ScalarF64ToIntOp)]
    Ext80ToInt(input: V128) -> (result: T);

    #[pure]
    #[aux(operation: crate::ScalarF64UnaryOp)]
    Ext80Unary(input: V128) -> (result: V128);

    #[pure]
    #[implicit_nzcv_clobber]
    #[aux(kind: crate::X87BinaryKind)]
    Ext80Binary(lhs: V128, rhs: V128) -> (result: V128);

    #[state]
    #[implicit_nzcv_clobber]
    #[aux(kind: crate::FpCompareKind)]
    Ext80Compare(lhs: V128, rhs: V128) -> (flags: I32);

    #[pure]
    #[implicit_nzcv_clobber]
    Ext80Select(condition: I32, taken: V128, skipped: V128) -> (result: V128);

    #[pure]
    #[implicit_nzcv_clobber]
    ScalarF64FixNan(value: F64, lhs: F64, rhs: F64) -> (result: F64);

}

impl Opcode {
    #[must_use]
    #[inline]
    pub const fn is_ext80_discardable_nzcv(self) -> bool {
        matches!(
            self,
            Self::X87ReadRelativeExt80
                | Self::X87WriteRelativeExt80
                | Self::F64ToExt80
                | Self::I64ToExt80
                | Self::Ext80ToF32
                | Self::Ext80ToF64
                | Self::Ext80ToInt
                | Self::Ext80Binary
                | Self::Ext80Compare
                | Self::Ext80Select
                | Self::ScalarF64FixNan
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BuildError, GuestMode, GuestSource, SuperBlockBuilder};

    #[test]
    fn shift_payload_round_trips() {
        for ty in [
            ShiftType::Lsl,
            ShiftType::Lsr,
            ShiftType::Asr,
            ShiftType::Ror,
        ] {
            for amount in [0, 1, 31, 63] {
                let Some(shift) = Shift::new(ty, amount) else {
                    panic!("AArch64 shift amount must fit");
                };
                assert_eq!(Shift::decode(shift.encode()), Some(shift));
                assert_eq!(shift.ty(), ty);
                assert_eq!(shift.amount(), amount);
            }
        }

        assert_eq!(Shift::new(ShiftType::Lsl, 64), None);
        assert_eq!(Shift::decode(256), None);
    }

    #[test]
    fn rmif_payload_rejects_reserved_bits() {
        let control =
            RmifControl::new(63, 15).unwrap_or_else(|| panic!("maximum RMIF fields must fit"));
        assert_eq!(RmifControl::decode(control.encode()), Some(control));
        assert_eq!(RmifControl::decode(control.encode() | 0x40), None);
        assert_eq!(RmifControl::decode(control.encode() | 0x1000), None);
        assert_eq!(RmifControl::decode(u64::MAX), None);
    }

    #[test]
    fn signatures_record_late_operand_uses() {
        assert_eq!(Opcode::Add.late_uses(), 0);
        assert_eq!(Opcode::Insert.late_uses(), 1 << 1);
        assert_eq!(Opcode::UnsignedMulWide.late_uses(), 0b11);
        assert_eq!(Opcode::SignedMulWide.late_uses(), 0b11);
        assert_eq!(Opcode::StringStore.late_uses(), (1 << 1) | (1 << 3));
        assert_eq!(Opcode::StringLoad.late_uses(), 0b1_1100);
        assert_eq!(Opcode::StringCopy.late_uses(), 0b1_1000);
        assert_eq!(Opcode::Sha1Rounds.coalesced_operand(0), Some(0));
        assert_eq!(Opcode::Sha256Rounds2.coalesced_operand(0), Some(0));
        assert_eq!(Opcode::Sha1Hash.coalesced_operand(0), None);
        assert_eq!(Opcode::StringStore.coalesced_operand(0), Some(0));
        assert_eq!(Opcode::StringStore.coalesced_operand(1), Some(2));
        assert_eq!(Opcode::StringLoad.coalesced_operand(0), Some(0));
        assert_eq!(Opcode::StringLoad.coalesced_operand(1), Some(1));
        assert_eq!(Opcode::StringCopy.coalesced_operand(0), Some(0));
        assert_eq!(Opcode::StringCopy.coalesced_operand(1), Some(1));
        assert_eq!(Opcode::StringCopy.coalesced_operand(2), Some(2));
        assert_eq!(Opcode::Add.coalesced_operand(0), Some(0));
    }

    #[test]
    fn fault_early_clobber_is_independent_from_late_uses() {
        let early = OpProperties::FAULT_EARLY_CLOBBER;
        assert!(Opcode::AtomicNegMem.properties().contains(early));
        assert!(Opcode::StringCopy.properties().contains(early));
        assert!(Opcode::LoadVectorMasked.properties().contains(early));
        assert!(!Opcode::LoadMemPair.properties().contains(early));
        assert!(!Opcode::VectorFpFmaPair.properties().contains(early));
        assert_ne!(Opcode::VectorFpFmaPair.late_uses(), 0);
    }

    #[test]
    fn atomic_memory_results_do_not_replace_fault_inputs() {
        let atomic_memory = [
            Opcode::AtomicAddMem,
            Opcode::AtomicSubMem,
            Opcode::AtomicAndMem,
            Opcode::AtomicOrMem,
            Opcode::AtomicXorMem,
            Opcode::AtomicNegMem,
            Opcode::AtomicExchangeMem,
            Opcode::AtomicCompareExchangeMem,
            Opcode::AtomicCompareExchangePairMem,
        ];

        for opcode in atomic_memory {
            let properties = opcode.properties();
            assert!(
                properties.contains(OpProperties::MAY_FAULT),
                "{opcode:?} must retain fault recovery metadata"
            );
            assert!(
                properties.contains(OpProperties::FAULT_EARLY_CLOBBER),
                "{opcode:?} may overwrite registers before its final fault point"
            );
            for result in 0..opcode.signature().results() {
                assert_eq!(
                    opcode.coalesced_operand(result),
                    None,
                    "{opcode:?} may overwrite a coalesced input before its final fault point"
                );
            }
        }
    }

    #[test]
    fn type_schemes_drive_builder_type_checks() {
        let types = Opcode::Sha1Hash
            .signature()
            .type_scheme()
            .unwrap_or_else(|| panic!("SHA1H must have a type scheme"));
        assert!(types.matches(|_| Some(Type::V128), |_| Some(Type::V128)));
        assert!(!types.matches(|_| Some(Type::I64), |_| Some(Type::V128)));
        assert_eq!(Opcode::Add.signature().type_scheme(), None);

        let mut builder = SuperBlockBuilder::new(GuestMode::X86_64)
            .unwrap_or_else(|error| panic!("superblock must build: {error:?}"));
        let source = builder
            .add_source(GuestSource::new(0x1000))
            .unwrap_or_else(|error| panic!("source must fit: {error:?}"));
        let entry = builder.entry();
        let mut block = builder
            .block(entry)
            .unwrap_or_else(|error| panic!("entry must open: {error:?}"));
        let scalar = block
            .immediate(source, Type::I64, 0)
            .unwrap_or_else(|error| panic!("constant must build: {error:?}"));

        assert_eq!(
            block.immediate(source, Type::V128, 0),
            Err(BuildError::OpcodeTypes(Opcode::Immediate))
        );
        assert_eq!(
            block.immediate(source, Type::Flags, 0),
            Err(BuildError::OpcodeTypes(Opcode::Immediate))
        );
        assert_eq!(
            block.sha1_hash(source, scalar),
            Err(BuildError::OpcodeTypes(Opcode::Sha1Hash))
        );
    }
}
