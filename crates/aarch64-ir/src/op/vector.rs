use super::AuxValue;

/// Integer element width used by a lane-wise vector operation.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum ElementSize {
    I8,
    I16,
    I32,
    I64,
}

impl ElementSize {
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
    pub const fn log2_bytes(self) -> u8 {
        self as u8
    }
}

impl AuxValue for ElementSize {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// Floating-point element format used by an Advanced SIMD operation.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum FpSize {
    F32,
    F64,
}

impl FpSize {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::F32),
            1 => Some(Self::F64),
            _ => None,
        }
    }
}

impl AuxValue for FpSize {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// Approximate floating-point operation provided by the host ISA.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum FpEstimateKind {
    Reciprocal,
    ReciprocalSqrt,
}

impl FpEstimateKind {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Reciprocal),
            1 => Some(Self::ReciprocalSqrt),
            _ => None,
        }
    }
}

impl AuxValue for FpEstimateKind {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// Half of a 128-bit vector selected as the source of a widening operation.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum VectorHalf {
    Lower,
    Upper,
}

impl VectorHalf {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Lower),
            1 => Some(Self::Upper),
            _ => None,
        }
    }
}

impl AuxValue for VectorHalf {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// Rounding rule used by a floating-point to integer conversion.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum FpRoundingMode {
    Current,
    TowardZero,
}

impl FpRoundingMode {
    const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::Current),
            1 => Some(Self::TowardZero),
            _ => None,
        }
    }
}

/// Source format and rounding rule for a scalar floating-point to integer conversion.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct FpToIntOp(u8);

impl FpToIntOp {
    #[must_use]
    pub const fn new(size: FpSize, rounding: FpRoundingMode) -> Self {
        Self(((size as u8) << 1) | rounding as u8)
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > 3 {
            return None;
        }
        let encoded = encoded as u8;
        let Some(_) = FpSize::decode((encoded >> 1) as u64) else {
            return None;
        };
        let Some(_) = FpRoundingMode::decode(encoded & 1) else {
            return None;
        };
        Some(Self(encoded))
    }

    #[must_use]
    pub const fn size(self) -> FpSize {
        match FpSize::decode((self.0 >> 1) as u64) {
            Some(size) => size,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn rounding(self) -> FpRoundingMode {
        match FpRoundingMode::decode(self.0 & 1) {
            Some(rounding) => rounding,
            None => unreachable!(),
        }
    }
}

impl AuxValue for FpToIntOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Rounding direction selected by a floating-point rounding operation.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum FpRoundMode {
    NearestEven,
    TowardNegative,
    TowardPositive,
    TowardZero,
    Current,
}

impl FpRoundMode {
    const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::NearestEven),
            1 => Some(Self::TowardNegative),
            2 => Some(Self::TowardPositive),
            3 => Some(Self::TowardZero),
            4 => Some(Self::Current),
            _ => None,
        }
    }
}

/// Element format, rounding direction, and precision-exception behavior.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct FpRoundOp(u8);

impl FpRoundOp {
    #[must_use]
    pub const fn new(size: FpSize, mode: FpRoundMode, suppress_precision: bool) -> Self {
        Self((size as u8) | ((mode as u8) << 1) | ((suppress_precision as u8) << 4))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > 0x1f {
            return None;
        }
        let encoded = encoded as u8;
        let Some(_) = FpSize::decode((encoded & 1) as u64) else {
            return None;
        };
        let Some(_) = FpRoundMode::decode((encoded >> 1) & 7) else {
            return None;
        };
        Some(Self(encoded))
    }

    #[must_use]
    pub const fn size(self) -> FpSize {
        match FpSize::decode((self.0 & 1) as u64) {
            Some(size) => size,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn mode(self) -> FpRoundMode {
        match FpRoundMode::decode((self.0 >> 1) & 7) {
            Some(mode) => mode,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn suppresses_precision(self) -> bool {
        self.0 & (1 << 4) != 0
    }
}

impl AuxValue for FpRoundOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// IEEE-754 exception behavior selected by a scalar floating-point compare.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum FpCompareKind {
    Quiet,
    Signaling,
}

impl FpCompareKind {
    pub const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::Quiet),
            1 => Some(Self::Signaling),
            _ => None,
        }
    }
}

/// Scalar floating-point comparison format and NaN exception behavior.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct FpCompareOp(u8);

impl FpCompareOp {
    #[must_use]
    pub const fn new(size: FpSize, kind: FpCompareKind) -> Self {
        Self(((size as u8) << 1) | kind as u8)
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > 3 {
            return None;
        }
        let encoded = encoded as u8;
        let Some(_) = FpSize::decode((encoded >> 1) as u64) else {
            return None;
        };
        let Some(_) = FpCompareKind::decode(encoded & 1) else {
            return None;
        };
        Some(Self(encoded))
    }

    #[must_use]
    pub const fn size(self) -> FpSize {
        match FpSize::decode((self.0 >> 1) as u64) {
            Some(size) => size,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn kind(self) -> FpCompareKind {
        match FpCompareKind::decode(self.0 & 1) {
            Some(kind) => kind,
            None => unreachable!(),
        }
    }
}

impl AuxValue for FpCompareOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Ordered/unordered floating-point relation encoded by an x86 mask compare.
///
/// The names follow the conventional compiler spelling: `O` requires ordered
/// operands, while `U` also accepts an unordered (NaN) comparison.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum FpRelation {
    Oeq,
    Olt,
    Ole,
    Uno,
    Une,
    Uge,
    Ugt,
    Ord,
    Ueq,
    Ult,
    Ule,
    False,
    One,
    Oge,
    Ogt,
    True,
}

impl FpRelation {
    #[must_use]
    pub const fn decode(encoded: u8) -> Option<Self> {
        Some(match encoded {
            0 => Self::Oeq,
            1 => Self::Olt,
            2 => Self::Ole,
            3 => Self::Uno,
            4 => Self::Une,
            5 => Self::Uge,
            6 => Self::Ugt,
            7 => Self::Ord,
            8 => Self::Ueq,
            9 => Self::Ult,
            10 => Self::Ule,
            11 => Self::False,
            12 => Self::One,
            13 => Self::Oge,
            14 => Self::Ogt,
            15 => Self::True,
            _ => return None,
        })
    }
}

/// One of the 32 predicates accepted by x86 SSE/AVX mask compares.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct FpPredicate(u8);

impl FpPredicate {
    #[must_use]
    pub const fn decode(encoded: u8) -> Option<Self> {
        if encoded < 32 {
            Some(Self(encoded))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn relation(self) -> FpRelation {
        match FpRelation::decode(self.0 & 15) {
            Some(relation) => relation,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn kind(self) -> FpCompareKind {
        if matches!(
            self.0,
            1 | 2 | 5 | 6 | 9 | 10 | 13 | 14 | 16 | 19 | 20 | 23 | 24 | 27 | 28 | 31
        ) {
            FpCompareKind::Signaling
        } else {
            FpCompareKind::Quiet
        }
    }

    #[must_use]
    pub const fn encode(self) -> u8 {
        self.0
    }
}

/// Element format and predicate of an x86 floating-point mask compare.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct FpMaskCompareOp(u8);

impl FpMaskCompareOp {
    #[must_use]
    pub const fn new(size: FpSize, predicate: FpPredicate) -> Self {
        Self((size as u8) << 5 | predicate.encode())
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded >= 64
            || FpSize::decode(encoded >> 5).is_none()
            || FpPredicate::decode((encoded & 31) as u8).is_none()
        {
            None
        } else {
            Some(Self(encoded as u8))
        }
    }

    #[must_use]
    pub const fn size(self) -> FpSize {
        match FpSize::decode((self.0 >> 5) as u64) {
            Some(size) => size,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn predicate(self) -> FpPredicate {
        match FpPredicate::decode(self.0 & 31) {
            Some(predicate) => predicate,
            None => unreachable!(),
        }
    }
}

impl AuxValue for FpMaskCompareOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Binary floating-point operation applied independently to vector lanes.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum FpBinaryKind {
    Add,
    Sub,
    Mul,
    Div,
    /// Select `lhs` only when it is strictly less; select `rhs` for equality or NaN.
    Min,
    /// Select `lhs` only when it is strictly greater; select `rhs` for equality or NaN.
    Max,
}

/// Result shape of a vector-register floating-point operation.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum FpBinaryForm {
    Packed,
    Scalar,
}

impl FpBinaryForm {
    const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::Packed),
            1 => Some(Self::Scalar),
            _ => None,
        }
    }
}

impl FpBinaryKind {
    const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::Add),
            1 => Some(Self::Sub),
            2 => Some(Self::Mul),
            3 => Some(Self::Div),
            4 => Some(Self::Min),
            5 => Some(Self::Max),
            _ => None,
        }
    }
}

/// Operation and element format carried by a vector floating-point instruction.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct FpBinaryOp(u8);

impl FpBinaryOp {
    #[must_use]
    pub const fn new(kind: FpBinaryKind, size: FpSize, form: FpBinaryForm) -> Self {
        Self(((kind as u8) << 2) | ((size as u8) << 1) | form as u8)
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > 23 {
            return None;
        }
        let encoded = encoded as u8;
        let Some(_) = FpBinaryKind::decode(encoded >> 2) else {
            return None;
        };
        let Some(_) = FpSize::decode(((encoded >> 1) & 1) as u64) else {
            return None;
        };
        let Some(_) = FpBinaryForm::decode(encoded & 1) else {
            return None;
        };
        Some(Self(encoded))
    }

    #[must_use]
    pub const fn kind(self) -> FpBinaryKind {
        match FpBinaryKind::decode(self.0 >> 2) {
            Some(kind) => kind,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn size(self) -> FpSize {
        match FpSize::decode(((self.0 >> 1) & 1) as u64) {
            Some(size) => size,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn form(self) -> FpBinaryForm {
        match FpBinaryForm::decode(self.0 & 1) {
            Some(form) => form,
            None => unreachable!(),
        }
    }
}

impl AuxValue for FpBinaryOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Element format and lane masks for an x86 packed floating-point dot product.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct FpDotOp(u16);

impl FpDotOp {
    #[must_use]
    pub const fn new(size: FpSize, mask: u8) -> Self {
        Self(((size as u16) << 8) | mask as u16)
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > 0x1ff || FpSize::decode(encoded >> 8).is_none() {
            None
        } else {
            Some(Self(encoded as u16))
        }
    }

    #[must_use]
    pub const fn size(self) -> FpSize {
        match FpSize::decode((self.0 >> 8) as u64) {
            Some(size) => size,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn mask(self) -> u8 {
        self.0 as u8
    }
}

impl AuxValue for FpDotOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Fused multiply-add operation applied independently to floating-point lanes.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum FpFmaKind {
    /// `(lhs * rhs) + addend`.
    MulAdd,
    /// `(lhs * rhs) - addend`.
    MulSub,
    /// `-(lhs * rhs) + addend`.
    NegMulAdd,
    /// `-(lhs * rhs) - addend`.
    NegMulSub,
    /// `(lhs * rhs) - addend` in even lanes, `(lhs * rhs) + addend` in odd lanes.
    MulAddSub,
    /// `(lhs * rhs) + addend` in even lanes, `(lhs * rhs) - addend` in odd lanes.
    MulSubAdd,
}

impl FpFmaKind {
    const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::MulAdd),
            1 => Some(Self::MulSub),
            2 => Some(Self::NegMulAdd),
            3 => Some(Self::NegMulSub),
            4 => Some(Self::MulAddSub),
            5 => Some(Self::MulSubAdd),
            _ => None,
        }
    }
}

/// Mathematical FMA operation and floating-point lane size.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct FpFmaOp(u8);

impl FpFmaOp {
    #[must_use]
    pub const fn new(kind: FpFmaKind, size: FpSize) -> Self {
        Self(((kind as u8) << 1) | size as u8)
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > 11 {
            return None;
        }
        let encoded = encoded as u8;
        let Some(_) = FpFmaKind::decode(encoded >> 1) else {
            return None;
        };
        let Some(_) = FpSize::decode((encoded & 1) as u64) else {
            return None;
        };
        Some(Self(encoded))
    }

    #[must_use]
    pub const fn kind(self) -> FpFmaKind {
        match FpFmaKind::decode(self.0 >> 1) {
            Some(kind) => kind,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn size(self) -> FpSize {
        match FpSize::decode((self.0 & 1) as u64) {
            Some(size) => size,
            None => unreachable!(),
        }
    }
}

impl AuxValue for FpFmaOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Element interpretation selected by an x86 packed-string comparison.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum PackedStringElement {
    U8,
    U16,
    I8,
    I16,
}

impl PackedStringElement {
    const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::U8),
            1 => Some(Self::U16),
            2 => Some(Self::I8),
            3 => Some(Self::I16),
            _ => None,
        }
    }

    #[must_use]
    pub const fn size(self) -> ElementSize {
        match self {
            Self::U8 | Self::I8 => ElementSize::I8,
            Self::U16 | Self::I16 => ElementSize::I16,
        }
    }

    #[must_use]
    pub const fn is_signed(self) -> bool {
        matches!(self, Self::I8 | Self::I16)
    }
}

/// Comparison matrix reduction selected by an x86 packed-string comparison.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum PackedStringAggregation {
    EqualAny,
    Ranges,
    EqualEach,
    EqualOrdered,
}

impl PackedStringAggregation {
    const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::EqualAny),
            1 => Some(Self::Ranges),
            2 => Some(Self::EqualEach),
            3 => Some(Self::EqualOrdered),
            _ => None,
        }
    }
}

/// Result polarity selected by an x86 packed-string comparison.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum PackedStringPolarity {
    Positive,
    Negative,
    PositiveMasked,
    NegativeMasked,
}

impl PackedStringPolarity {
    const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::Positive),
            1 => Some(Self::Negative),
            2 => Some(Self::PositiveMasked),
            3 => Some(Self::NegativeMasked),
            _ => None,
        }
    }
}

/// Data format, aggregation, and polarity for a packed-string comparison.
///
/// Output selection is deliberately excluded: it belongs to the x86 lifter,
/// while this value describes only the comparison itself.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct PackedStringControl(u8);

impl PackedStringControl {
    const MASK: u8 = 0x3f;

    #[must_use]
    pub const fn new(control: u8) -> Self {
        Self(control & Self::MASK)
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded <= Self::MASK as u64 {
            Some(Self(encoded as u8))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn element(self) -> PackedStringElement {
        match PackedStringElement::decode(self.0 & 3) {
            Some(element) => element,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn aggregation(self) -> PackedStringAggregation {
        match PackedStringAggregation::decode((self.0 >> 2) & 3) {
            Some(aggregation) => aggregation,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn polarity(self) -> PackedStringPolarity {
        match PackedStringPolarity::decode((self.0 >> 4) & 3) {
            Some(polarity) => polarity,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn lane_count(self) -> u8 {
        match self.element().size() {
            ElementSize::I8 => 16,
            ElementSize::I16 => 8,
            ElementSize::I32 | ElementSize::I64 => unreachable!(),
        }
    }
}

impl AuxValue for PackedStringControl {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Byte offset selected from a pair of 128-bit vectors.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct VectorExtractOffset(u8);

impl VectorExtractOffset {
    #[must_use]
    pub const fn new(offset: u8) -> Option<Self> {
        if offset < 16 {
            Some(Self(offset))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded < 16 {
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

impl AuxValue for VectorExtractOffset {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// One element position within a 128-bit vector.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct VectorLane(u8);

impl VectorLane {
    #[must_use]
    pub const fn new(element: ElementSize, index: u8) -> Option<Self> {
        if index < (16 >> element.log2_bytes()) {
            Some(Self((index << 2) | element as u8))
        } else {
            None
        }
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > 0x3f {
            return None;
        }
        let encoded = encoded as u8;
        let Some(element) = ElementSize::decode((encoded & 3) as u64) else {
            return None;
        };
        Self::new(element, encoded >> 2)
    }

    #[must_use]
    pub const fn element(self) -> ElementSize {
        match ElementSize::decode((self.0 & 3) as u64) {
            Some(element) => element,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn index(self) -> u8 {
        self.0 >> 2
    }

    #[must_use]
    pub const fn encode(self) -> u64 {
        self.0 as u64
    }
}

impl AuxValue for VectorLane {
    #[inline]
    fn encode(self) -> u64 {
        self.encode()
    }
}

/// Element widths selected by one x86 gather instruction.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct VectorGatherOp(u8);

impl VectorGatherOp {
    #[must_use]
    pub const fn new(data: ElementSize, index: ElementSize) -> Option<Self> {
        if !matches!(data, ElementSize::I32 | ElementSize::I64)
            || !matches!(index, ElementSize::I32 | ElementSize::I64)
        {
            return None;
        }
        Some(Self((data as u8) | ((index as u8) << 2)))
    }

    #[must_use]
    pub const fn data(self) -> ElementSize {
        match ElementSize::decode((self.0 & 3) as u64) {
            Some(element) => element,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn index(self) -> ElementSize {
        match ElementSize::decode((self.0 >> 2) as u64) {
            Some(element) => element,
            None => unreachable!(),
        }
    }
}

/// Compact selector mask for a one-input lane shuffle.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct VectorShuffleMask(u32);

impl VectorShuffleMask {
    #[must_use]
    pub const fn new(element: ElementSize, lanes: &[u8]) -> Option<Self> {
        let lane_count = 16 >> element.log2_bytes();
        if element as u8 == ElementSize::I8 as u8 || lanes.len() != lane_count as usize {
            return None;
        }
        let selector_bits = 4 - element.log2_bytes();
        let mut encoded = element as u32;
        let mut index = 0;
        while index < lanes.len() {
            let lane = lanes[index];
            if lane >= lane_count {
                return None;
            }
            encoded |= (lane as u32) << (2 + index as u8 * selector_bits);
            index += 1;
        }
        Some(Self(encoded))
    }

    #[must_use]
    pub const fn reverse(element: ElementSize) -> Option<Self> {
        if element as u8 == ElementSize::I8 as u8 {
            return None;
        }
        let lane_count = 16 >> element.log2_bytes();
        let selector_bits = 4 - element.log2_bytes();
        let mut encoded = element as u32;
        let mut index = 0;
        while index < lane_count {
            let lane = lane_count - index - 1;
            encoded |= (lane as u32) << (2 + index * selector_bits);
            index += 1;
        }
        Some(Self(encoded))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > u32::MAX as u64 {
            return None;
        }
        let element = match ElementSize::decode(encoded & 3) {
            Some(element) => element,
            None => return None,
        };
        if element as u8 == ElementSize::I8 as u8 {
            return None;
        }
        let lane_count = 16 >> element.log2_bytes();
        let selector_bits = 4 - element.log2_bytes();
        let used_bits = 2 + lane_count * selector_bits;
        if encoded >> used_bits != 0 {
            return None;
        }
        Some(Self(encoded as u32))
    }

    #[must_use]
    pub const fn element(self) -> ElementSize {
        match ElementSize::decode((self.0 & 3) as u64) {
            Some(element) => element,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn lane_count(self) -> u8 {
        16 >> self.element().log2_bytes()
    }

    #[must_use]
    pub const fn lane(self, index: u8) -> Option<u8> {
        if index >= self.lane_count() {
            return None;
        }
        let selector_bits = 4 - self.element().log2_bytes();
        let mask = (1_u32 << selector_bits) - 1;
        Some(((self.0 >> (2 + index * selector_bits)) & mask) as u8)
    }

    #[must_use]
    pub const fn is_identity(self) -> bool {
        let mut index = 0;
        while index < self.lane_count() {
            match self.lane(index) {
                Some(lane) if lane == index => {}
                _ => return false,
            }
            index += 1;
        }
        true
    }

    #[must_use]
    pub const fn is_reverse(self) -> bool {
        let lane_count = self.lane_count();
        let mut index = 0;
        while index < lane_count {
            match self.lane(index) {
                Some(lane) if lane == lane_count - index - 1 => {}
                _ => return false,
            }
            index += 1;
        }
        true
    }
}

impl AuxValue for VectorShuffleMask {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

/// Lane selectors over the concatenation of two input vectors.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct VectorShuffle2Mask(u64);

impl VectorShuffle2Mask {
    #[must_use]
    pub const fn new(element: ElementSize, lanes: &[u8]) -> Option<Self> {
        let lane_count = 16 >> element.log2_bytes();
        if element as u8 == ElementSize::I8 as u8 || lanes.len() != lane_count as usize {
            return None;
        }
        let selector_bits = 5 - element.log2_bytes();
        let mut encoded = element as u64;
        let mut index = 0;
        while index < lanes.len() {
            let lane = lanes[index];
            if lane >= lane_count * 2 {
                return None;
            }
            encoded |= (lane as u64) << (2 + index as u8 * selector_bits);
            index += 1;
        }
        Some(Self(encoded))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        let element = match ElementSize::decode(encoded & 3) {
            Some(element) if element as u8 != ElementSize::I8 as u8 => element,
            _ => return None,
        };
        let lane_count = 16 >> element.log2_bytes();
        let selector_bits = 5 - element.log2_bytes();
        let used_bits = 2 + lane_count * selector_bits;
        if encoded >> used_bits != 0 {
            return None;
        }
        let mask = Self(encoded);
        let mut index = 0;
        while index < lane_count {
            match mask.lane(index) {
                Some(lane) if lane < lane_count * 2 => {}
                _ => return None,
            }
            index += 1;
        }
        Some(mask)
    }

    #[must_use]
    pub const fn element(self) -> ElementSize {
        match ElementSize::decode(self.0 & 3) {
            Some(element) => element,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn lane_count(self) -> u8 {
        16 >> self.element().log2_bytes()
    }

    #[must_use]
    pub const fn lane(self, index: u8) -> Option<u8> {
        if index >= self.lane_count() {
            return None;
        }
        let selector_bits = 5 - self.element().log2_bytes();
        let selector_mask = (1_u64 << selector_bits) - 1;
        Some(((self.0 >> (2 + index * selector_bits)) & selector_mask) as u8)
    }
}

impl AuxValue for VectorShuffle2Mask {
    #[inline]
    fn encode(self) -> u64 {
        self.0
    }
}

/// Per-lane selector for blending two 128-bit vectors.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct VectorBlendMask(u32);

impl VectorBlendMask {
    #[must_use]
    pub const fn new(element: ElementSize, selector: u16) -> Self {
        let lane_count = 16 >> element.log2_bytes();
        let lane_mask = ((1_u32 << lane_count) - 1) as u16;
        Self((element as u32) | (((selector & lane_mask) as u32) << 2))
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > u32::MAX as u64 {
            return None;
        }
        let element = match ElementSize::decode(encoded & 3) {
            Some(element) => element,
            None => return None,
        };
        let lane_count = 16 >> element.log2_bytes();
        if encoded >> (2 + lane_count) != 0 {
            return None;
        }
        Some(Self(encoded as u32))
    }

    #[must_use]
    pub const fn element(self) -> ElementSize {
        match ElementSize::decode((self.0 & 3) as u64) {
            Some(element) => element,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn lane_count(self) -> u8 {
        16 >> self.element().log2_bytes()
    }

    #[must_use]
    pub const fn selector(self) -> u16 {
        (self.0 >> 2) as u16
    }
}

impl AuxValue for VectorBlendMask {
    #[inline]
    fn encode(self) -> u64 {
        self.0.into()
    }
}

macro_rules! define_vector_op {
    (
        $(#[$kind_meta:meta])*
        pub enum $kind:ident { $($variant:ident = $tag:literal),+ $(,)? }
        $(#[$op_meta:meta])*
        pub struct $operation:ident;
        supports($kind_value:ident, $element_value:ident) $supports:block
    ) => {
        $(#[$kind_meta])*
        #[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
        #[repr(u8)]
        pub enum $kind {
            $($variant = $tag,)+
        }

        impl $kind {
            const fn decode(encoded: u8) -> Option<Self> {
                match encoded {
                    $($tag => Some(Self::$variant),)+
                    _ => None,
                }
            }

            #[must_use]
            pub const fn supports(self, element: ElementSize) -> bool {
                let $kind_value = self;
                let $element_value = element;
                $supports
            }
        }

        $(#[$op_meta])*
        #[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
        #[repr(transparent)]
        pub struct $operation(u8);

        impl $operation {
            #[must_use]
            pub const fn new(kind: $kind, element: ElementSize) -> Self {
                assert!(kind.supports(element), "unsupported vector element width");
                Self(((kind as u8) << 2) | element as u8)
            }

            #[must_use]
            pub const fn decode(encoded: u64) -> Option<Self> {
                if encoded > u8::MAX as u64 {
                    return None;
                }
                let encoded = encoded as u8;
                let Some(kind) = $kind::decode(encoded >> 2) else {
                    return None;
                };
                let Some(element) = ElementSize::decode((encoded & 3) as u64) else {
                    return None;
                };
                if !kind.supports(element) {
                    return None;
                }
                Some(Self(encoded))
            }

            #[must_use]
            pub const fn kind(self) -> $kind {
                match $kind::decode(self.0 >> 2) {
                    Some(kind) => kind,
                    None => unreachable!(),
                }
            }

            #[must_use]
            pub const fn element(self) -> ElementSize {
                match ElementSize::decode((self.0 & 3) as u64) {
                    Some(element) => element,
                    None => unreachable!(),
                }
            }
        }

        impl AuxValue for $operation {
            #[inline]
            fn encode(self) -> u64 {
                self.0 as u64
            }
        }
    };
}

define_vector_op! {
    /// AArch64 Advanced SIMD binary operation.
    pub enum VectorBinaryKind {
        Add = 0, Sub = 1, Mul = 2, SqAdd = 3, UqAdd = 4, SqSub = 5, UqSub = 6,
        CmpEq = 7, CmpGt = 8, Smin = 9, Smax = 10, Umin = 11, Umax = 12,
        UrhAdd = 13, Zip1 = 14, Zip2 = 15, Unzip1 = 16, Unzip2 = 17,
        Transpose1 = 18, Transpose2 = 19, Ushl = 20, Sshl = 21,
    }
    /// Operation and lane width carried by a binary vector instruction.
    pub struct VectorBinaryOp;
    supports(kind, element) {
        match kind {
            VectorBinaryKind::Mul
            | VectorBinaryKind::Smin
            | VectorBinaryKind::Smax
            | VectorBinaryKind::Umin
            | VectorBinaryKind::Umax
            | VectorBinaryKind::UrhAdd => !matches!(element, ElementSize::I64),
            _ => true,
        }
    }
}

define_vector_op! {
    /// Arithmetic domain and source half selected by a widening vector multiply.
    pub enum VectorWideningMultiplyKind {
        SignedLower = 0, SignedUpper = 1, UnsignedLower = 2, UnsignedUpper = 3,
        PolynomialLower = 4, PolynomialUpper = 5,
    }
    /// Widening multiply domain, source half, and input lane width.
    pub struct VectorWideningMultiplyOp;
    supports(kind, element) {
        match kind {
            VectorWideningMultiplyKind::SignedLower
            | VectorWideningMultiplyKind::SignedUpper
            | VectorWideningMultiplyKind::UnsignedLower
            | VectorWideningMultiplyKind::UnsignedUpper => {
                !matches!(element, ElementSize::I64)
            }
            VectorWideningMultiplyKind::PolynomialLower
            | VectorWideningMultiplyKind::PolynomialUpper => {
                matches!(element, ElementSize::I64)
            }
        }
    }
}

impl VectorBinaryKind {
    #[must_use]
    pub const fn is_commutative(self) -> bool {
        matches!(
            self,
            Self::Add
                | Self::Mul
                | Self::SqAdd
                | Self::UqAdd
                | Self::CmpEq
                | Self::Smin
                | Self::Smax
                | Self::Umin
                | Self::Umax
                | Self::UrhAdd
        )
    }
}

define_vector_op! {
    /// AArch64 Advanced SIMD unary operation.
    pub enum VectorUnaryKind { Abs = 0, Reverse64 = 1, Neg = 2 }
    /// Operation and lane width carried by a unary vector instruction.
    pub struct VectorUnaryOp;
    supports(kind, element) {
        match kind {
            VectorUnaryKind::Abs | VectorUnaryKind::Reverse64 => {
                !matches!(element, ElementSize::I64)
            }
            VectorUnaryKind::Neg => true,
        }
    }
}

/// Immutable 128-bit vector provided by the execution environment.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum VectorConstantKind {
    ByteBitWeights,
    ReverseDwords,
    AesKeyGenSwizzle,
    Sha1Round0,
    Sha1Round1,
    Sha1Round2,
    Sha1Round3,
    Fp32EvenSignMask,
    Fp64EvenSignMask,
}

impl VectorConstantKind {
    pub const COUNT: usize = 9;

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::ByteBitWeights),
            1 => Some(Self::ReverseDwords),
            2 => Some(Self::AesKeyGenSwizzle),
            3 => Some(Self::Sha1Round0),
            4 => Some(Self::Sha1Round1),
            5 => Some(Self::Sha1Round2),
            6 => Some(Self::Sha1Round3),
            7 => Some(Self::Fp32EvenSignMask),
            8 => Some(Self::Fp64EvenSignMask),
            _ => None,
        }
    }

    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

impl AuxValue for VectorConstantKind {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

/// Boolean function selected by one group of four SHA-1 rounds.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum Sha1RoundKind {
    Choose,
    Parity,
    Majority,
}

impl Sha1RoundKind {
    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        match encoded {
            0 => Some(Self::Choose),
            1 => Some(Self::Parity),
            2 => Some(Self::Majority),
            _ => None,
        }
    }
}

impl AuxValue for Sha1RoundKind {
    #[inline]
    fn encode(self) -> u64 {
        self as u64
    }
}

define_vector_op! {
    /// Result signedness for a saturating vector narrowing operation.
    pub enum VectorNarrowKind { Signed = 0, SignedToUnsigned = 1 }
    /// Saturating narrowing operation and its source lane width.
    pub struct VectorNarrowOp;
    supports(_kind, element) { !matches!(element, ElementSize::I8) }
}

define_vector_op! {
    /// Arithmetic applied to adjacent lanes from two input vectors.
    pub enum VectorHorizontalKind {
        Add = 0, SignedSaturatingAdd = 1, Sub = 2, SignedSaturatingSub = 3,
    }
    /// Horizontal arithmetic operation and source lane width.
    pub struct VectorHorizontalOp;
    supports(kind, element) {
        match kind {
            VectorHorizontalKind::Add | VectorHorizontalKind::Sub => {
                matches!(element, ElementSize::I16 | ElementSize::I32)
            }
            VectorHorizontalKind::SignedSaturatingAdd
            | VectorHorizontalKind::SignedSaturatingSub => {
                matches!(element, ElementSize::I16)
            }
        }
    }
}

/// Extension applied independently to the selected vector lanes.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum VectorExtendKind {
    Sign = 0,
    Zero = 1,
}

impl VectorExtendKind {
    const fn decode(encoded: u8) -> Option<Self> {
        match encoded {
            0 => Some(Self::Sign),
            1 => Some(Self::Zero),
            _ => None,
        }
    }
}

/// Lane extension operation with explicit source and result element widths.
#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq)]
#[repr(transparent)]
pub struct VectorExtendOp(u8);

impl VectorExtendOp {
    const UPPER_HALF: u8 = 1 << 5;

    #[must_use]
    pub const fn new(kind: VectorExtendKind, source: ElementSize, target: ElementSize) -> Self {
        Self(((kind as u8) << 4) | ((source as u8) << 2) | target as u8)
    }

    #[must_use]
    pub const fn upper_half(self) -> Self {
        Self(self.0 | Self::UPPER_HALF)
    }

    #[must_use]
    pub const fn decode(encoded: u64) -> Option<Self> {
        if encoded > 0x3f {
            return None;
        }
        let encoded = encoded as u8;
        let Some(_) = VectorExtendKind::decode((encoded >> 4) & 1) else {
            return None;
        };
        let Some(source) = ElementSize::decode(((encoded >> 2) & 3) as u64) else {
            return None;
        };
        let Some(target) = ElementSize::decode((encoded & 3) as u64) else {
            return None;
        };
        if source as u8 >= target as u8 {
            return None;
        }
        Some(Self(encoded))
    }

    #[must_use]
    pub const fn kind(self) -> VectorExtendKind {
        match VectorExtendKind::decode((self.0 >> 4) & 1) {
            Some(kind) => kind,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn source(self) -> ElementSize {
        match ElementSize::decode(((self.0 >> 2) & 3) as u64) {
            Some(source) => source,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn target(self) -> ElementSize {
        match ElementSize::decode((self.0 & 3) as u64) {
            Some(target) => target,
            None => unreachable!(),
        }
    }

    #[must_use]
    pub const fn uses_upper_half(self) -> bool {
        self.0 & Self::UPPER_HALF != 0
    }
}

impl AuxValue for VectorExtendOp {
    #[inline]
    fn encode(self) -> u64 {
        self.0 as u64
    }
}

define_vector_op! {
    /// Direction and fill behavior for an Advanced SIMD lane shift.
    pub enum VectorShiftKind { Left = 0, Right = 1, RightSigned = 2 }
    /// Shift direction and lane width carried by a vector shift.
    pub struct VectorShiftOp;
    supports(_kind, _element) { true }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp_mask_predicates_decode_all_relations_and_exception_modes() {
        for encoded in 0..32 {
            let predicate = FpPredicate::decode(encoded)
                .unwrap_or_else(|| panic!("predicate {encoded} must decode"));
            assert_eq!(predicate.encode(), encoded);
            assert_eq!(predicate.relation() as u8, encoded & 15);

            let signaling = matches!(
                encoded,
                1 | 2 | 5 | 6 | 9 | 10 | 13 | 14 | 16 | 19 | 20 | 23 | 24 | 27 | 28 | 31
            );
            assert_eq!(
                predicate.kind(),
                if signaling {
                    FpCompareKind::Signaling
                } else {
                    FpCompareKind::Quiet
                }
            );

            for size in [FpSize::F32, FpSize::F64] {
                let operation = FpMaskCompareOp::new(size, predicate);
                assert_eq!(FpMaskCompareOp::decode(operation.encode()), Some(operation));
                assert_eq!(operation.size(), size);
                assert_eq!(operation.predicate(), predicate);
            }
        }

        assert_eq!(FpPredicate::decode(32), None);
        assert_eq!(FpMaskCompareOp::decode(64), None);
    }

    #[test]
    fn fp_round_payloads_round_trip() {
        for size in [FpSize::F32, FpSize::F64] {
            for mode in [
                FpRoundMode::NearestEven,
                FpRoundMode::TowardNegative,
                FpRoundMode::TowardPositive,
                FpRoundMode::TowardZero,
                FpRoundMode::Current,
            ] {
                for suppress_precision in [false, true] {
                    let operation = FpRoundOp::new(size, mode, suppress_precision);
                    assert_eq!(FpRoundOp::decode(operation.encode()), Some(operation));
                    assert_eq!(operation.size(), size);
                    assert_eq!(operation.mode(), mode);
                    assert_eq!(operation.suppresses_precision(), suppress_precision);
                }
            }
        }

        assert_eq!(FpRoundOp::decode(10), None);
        assert_eq!(FpRoundOp::decode(0x20), None);
    }

    #[test]
    fn fp_binary_payloads_round_trip() {
        for kind in [
            FpBinaryKind::Add,
            FpBinaryKind::Sub,
            FpBinaryKind::Mul,
            FpBinaryKind::Div,
            FpBinaryKind::Min,
            FpBinaryKind::Max,
        ] {
            for size in [FpSize::F32, FpSize::F64] {
                for form in [FpBinaryForm::Packed, FpBinaryForm::Scalar] {
                    let operation = FpBinaryOp::new(kind, size, form);
                    assert_eq!(FpBinaryOp::decode(operation.encode()), Some(operation));
                    assert_eq!(operation.kind(), kind);
                    assert_eq!(operation.size(), size);
                    assert_eq!(operation.form(), form);
                }
            }
        }
        assert_eq!(FpBinaryOp::decode(24), None);
    }

    #[test]
    fn fp_fma_payloads_round_trip() {
        for kind in [
            FpFmaKind::MulAdd,
            FpFmaKind::MulSub,
            FpFmaKind::NegMulAdd,
            FpFmaKind::NegMulSub,
            FpFmaKind::MulAddSub,
            FpFmaKind::MulSubAdd,
        ] {
            for size in [FpSize::F32, FpSize::F64] {
                let operation = FpFmaOp::new(kind, size);
                assert_eq!(FpFmaOp::decode(operation.encode()), Some(operation));
                assert_eq!(operation.kind(), kind);
                assert_eq!(operation.size(), size);
            }
        }
        assert_eq!(FpFmaOp::decode(12), None);
    }

    #[test]
    fn element_sizes_round_trip() {
        for size in [
            ElementSize::I8,
            ElementSize::I16,
            ElementSize::I32,
            ElementSize::I64,
        ] {
            assert_eq!(ElementSize::decode(size.encode()), Some(size));
        }
        assert_eq!(ElementSize::decode(4), None);
    }

    #[test]
    fn shuffle_masks_pack_lane_selectors_without_allocation() {
        let words = VectorShuffleMask::new(ElementSize::I16, &[3, 2, 1, 0, 4, 5, 6, 7])
            .unwrap_or_else(|| panic!("word shuffle must fit"));
        assert_eq!(VectorShuffleMask::decode(words.encode()), Some(words));
        assert_eq!(words.element(), ElementSize::I16);
        assert_eq!(words.lane_count(), 8);
        assert_eq!(words.lane(0), Some(3));
        assert_eq!(words.lane(7), Some(7));
        assert!(!words.is_identity());

        let identity = VectorShuffleMask::new(ElementSize::I32, &[0, 1, 2, 3])
            .unwrap_or_else(|| panic!("dword shuffle must fit"));
        assert!(identity.is_identity());
        let reversed = VectorShuffleMask::reverse(ElementSize::I32)
            .unwrap_or_else(|| panic!("dword reversal must fit"));
        assert_eq!(reversed.lane(0), Some(3));
        assert_eq!(reversed.lane(1), Some(2));
        assert_eq!(reversed.lane(2), Some(1));
        assert_eq!(reversed.lane(3), Some(0));
        assert!(reversed.is_reverse());
        assert_eq!(VectorShuffleMask::reverse(ElementSize::I8), None);
        assert_eq!(VectorShuffleMask::new(ElementSize::I8, &[0; 16]), None);
    }

    #[test]
    fn two_input_shuffle_masks_address_both_vectors() {
        let mask = VectorShuffle2Mask::new(ElementSize::I32, &[0, 2, 6, 7])
            .unwrap_or_else(|| panic!("two-input dword shuffle must fit"));
        assert_eq!(VectorShuffle2Mask::decode(mask.encode()), Some(mask));
        assert_eq!(mask.element(), ElementSize::I32);
        assert_eq!(mask.lane_count(), 4);
        assert_eq!(mask.lane(0), Some(0));
        assert_eq!(mask.lane(2), Some(6));
        assert_eq!(mask.lane(3), Some(7));
        assert_eq!(
            VectorShuffle2Mask::new(ElementSize::I32, &[0, 1, 2, 8]),
            None
        );
    }

    #[test]
    fn blend_masks_keep_only_valid_lanes() {
        let words = VectorBlendMask::new(ElementSize::I16, 0x01fc);
        assert_eq!(words.selector(), 0xfc);
        assert_eq!(words.lane_count(), 8);
        assert_eq!(words.element(), ElementSize::I16);
        assert_eq!(VectorBlendMask::decode(words.encode()), Some(words));
        assert_eq!(VectorBlendMask::decode(1 << 20), None);
    }

    #[test]
    fn extract_offsets_reject_out_of_range_bytes() {
        for offset in 0..16 {
            let offset = VectorExtractOffset::new(offset)
                .unwrap_or_else(|| panic!("{offset} must be encodable"));
            assert_eq!(VectorExtractOffset::decode(offset.encode()), Some(offset));
            assert_eq!(offset.get(), offset.encode() as u8);
        }
        assert_eq!(VectorExtractOffset::new(16), None);
        assert_eq!(VectorExtractOffset::decode(16), None);
    }

    #[test]
    fn vector_lanes_accept_exactly_the_encodable_elements() {
        for element in [
            ElementSize::I8,
            ElementSize::I16,
            ElementSize::I32,
            ElementSize::I64,
        ] {
            let lanes = 16 >> element.log2_bytes();
            for index in 0..lanes {
                let lane = VectorLane::new(element, index)
                    .unwrap_or_else(|| panic!("lane {index} must fit"));
                assert_eq!(VectorLane::decode(lane.encode()), Some(lane));
                assert_eq!(lane.element(), element);
                assert_eq!(lane.index(), index);
            }
            assert_eq!(VectorLane::new(element, lanes), None);
        }
        assert_eq!(VectorLane::decode(0x40), None);
    }

    #[test]
    fn widening_multiply_payloads_validate_the_arithmetic_domain() {
        for kind in [
            VectorWideningMultiplyKind::SignedLower,
            VectorWideningMultiplyKind::SignedUpper,
            VectorWideningMultiplyKind::UnsignedLower,
            VectorWideningMultiplyKind::UnsignedUpper,
        ] {
            for element in [ElementSize::I8, ElementSize::I16, ElementSize::I32] {
                let operation = VectorWideningMultiplyOp::new(kind, element);
                assert_eq!(
                    VectorWideningMultiplyOp::decode(operation.encode()),
                    Some(operation)
                );
            }
            assert_eq!(
                VectorWideningMultiplyOp::decode(((kind as u64) << 2) | ElementSize::I64 as u64),
                None
            );
        }

        for kind in [
            VectorWideningMultiplyKind::PolynomialLower,
            VectorWideningMultiplyKind::PolynomialUpper,
        ] {
            let operation = VectorWideningMultiplyOp::new(kind, ElementSize::I64);
            assert_eq!(
                VectorWideningMultiplyOp::decode(operation.encode()),
                Some(operation)
            );
            for element in [ElementSize::I8, ElementSize::I16, ElementSize::I32] {
                assert_eq!(
                    VectorWideningMultiplyOp::decode(((kind as u64) << 2) | element as u64),
                    None
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "unsupported vector element width")]
    fn vector_operation_construction_rejects_unsupported_lanes() {
        let _ = VectorBinaryOp::new(VectorBinaryKind::Mul, ElementSize::I64);
    }

    #[test]
    fn shift_payloads_round_trip() {
        for kind in [
            VectorShiftKind::Left,
            VectorShiftKind::Right,
            VectorShiftKind::RightSigned,
        ] {
            for element in [
                ElementSize::I8,
                ElementSize::I16,
                ElementSize::I32,
                ElementSize::I64,
            ] {
                let operation = VectorShiftOp::new(kind, element);
                assert_eq!(VectorShiftOp::decode(operation.encode()), Some(operation));
            }
        }
        assert_eq!(VectorShiftOp::decode(12), None);
        assert_eq!(VectorShiftOp::decode(256), None);
    }

    #[test]
    fn narrow_payloads_round_trip() {
        for kind in [VectorNarrowKind::Signed, VectorNarrowKind::SignedToUnsigned] {
            for element in [ElementSize::I16, ElementSize::I32, ElementSize::I64] {
                let operation = VectorNarrowOp::new(kind, element);
                assert_eq!(VectorNarrowOp::decode(operation.encode()), Some(operation));
            }
        }
        assert_eq!(
            VectorNarrowOp::decode(
                ((VectorNarrowKind::Signed as u64) << 2) | ElementSize::I8 as u64
            ),
            None
        );
        assert_eq!(VectorNarrowOp::decode(8), None);
    }

    #[test]
    fn extend_payloads_round_trip() {
        for kind in [VectorExtendKind::Sign, VectorExtendKind::Zero] {
            for (source, target) in [
                (ElementSize::I8, ElementSize::I16),
                (ElementSize::I8, ElementSize::I32),
                (ElementSize::I8, ElementSize::I64),
                (ElementSize::I16, ElementSize::I32),
                (ElementSize::I16, ElementSize::I64),
                (ElementSize::I32, ElementSize::I64),
            ] {
                let operation = VectorExtendOp::new(kind, source, target);
                assert_eq!(VectorExtendOp::decode(operation.encode()), Some(operation));
                assert_eq!(operation.kind(), kind);
                assert_eq!(operation.source(), source);
                assert_eq!(operation.target(), target);
            }
        }

        assert_eq!(
            VectorExtendOp::decode(
                VectorExtendOp::new(VectorExtendKind::Sign, ElementSize::I32, ElementSize::I16,)
                    .encode()
            ),
            None
        );
        assert_eq!(VectorExtendOp::decode(0x20), None);
    }

    #[test]
    fn horizontal_payloads_reject_unsupported_lanes() {
        for (kind, elements) in [
            (
                VectorHorizontalKind::Add,
                &[ElementSize::I16, ElementSize::I32][..],
            ),
            (
                VectorHorizontalKind::Sub,
                &[ElementSize::I16, ElementSize::I32][..],
            ),
            (
                VectorHorizontalKind::SignedSaturatingAdd,
                &[ElementSize::I16][..],
            ),
            (
                VectorHorizontalKind::SignedSaturatingSub,
                &[ElementSize::I16][..],
            ),
        ] {
            for &element in elements {
                let operation = VectorHorizontalOp::new(kind, element);
                assert_eq!(
                    VectorHorizontalOp::decode(operation.encode()),
                    Some(operation)
                );
            }
        }

        assert_eq!(
            VectorHorizontalOp::decode(
                ((VectorHorizontalKind::SignedSaturatingAdd as u64) << 2) | ElementSize::I32 as u64
            ),
            None
        );
    }

    #[test]
    fn fp_dot_payload_round_trips() {
        for size in [FpSize::F32, FpSize::F64] {
            for mask in [0, 1, 0x51, 0xff] {
                let operation = FpDotOp::new(size, mask);
                assert_eq!(FpDotOp::decode(operation.encode()), Some(operation));
                assert_eq!(operation.size(), size);
                assert_eq!(operation.mask(), mask);
            }
        }
        assert_eq!(FpDotOp::decode(0x200), None);
    }
}
