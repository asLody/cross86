#![no_std]
#![allow(missing_docs)]

extern crate alloc;

mod arena;
mod builder;
mod id;
mod memory;
mod op;
mod optimize;
mod pool;
mod printer;
mod recovery;
mod source;
mod state;
mod superblock;
mod types;
mod verify;

pub use arena::{Arena, ArenaError};
pub use builder::{BlockBuilder, BuildError, ClosedBlock, Open, Results, SuperBlockBuilder};
pub use id::{ArenaId, BlockId, InstId, MemoryId, SourceId, ValueId};
pub use memory::{
    AccessSize, Alignment, CacheLineAccess, CacheLineOp, CachePolicy, FaultMode, FenceKind,
    MemoryAccess, MemoryError, MemoryOffset, MemoryOperand, PrefetchKind, RestartMode,
    StringCompareAccess, StringRepeat, StringScanAccess, VectorElementMemory,
};
pub use op::{
    AtomicCompareExchangeMemOperands, AtomicCompareExchangePairMemOperands, BitRange,
    ConditionCode, EXT80_DISCARD_NZCV_BIT, ElementSize, FlagMask, FpBinaryForm, FpBinaryKind,
    FpBinaryOp, FpCompareKind,
    FpCompareOp, FpDotOp, FpEstimateKind, FpFmaKind, FpFmaOp, FpMaskCompareOp, FpPredicate,
    FpRelation, FpRoundMode, FpRoundOp, FpRoundingMode, FpSize, FpToIntOp, IntegerSize,
    MmxRegister, NzcvCondition, NzcvControl, OpProperties, OpSignature, Opcode,
    PackedStringAggregation, PackedStringControl, PackedStringElement, PackedStringPolarity,
    ParityControl, RandomKind, RmifControl, RotateDirection, ScalarF64ToIntOp, ScalarF64UnaryOp,
    SelectCmpOperands, Sha1RoundKind,
    Shift, ShiftFlagsControl, ShiftType, StringCompareOperands, StringCopyOperands,
    StringLoadOperands, TimestampOrder, TypeScheme, VectorBinaryKind,
    VectorBinaryOp, VectorBlendMask, VectorConstantKind, VectorExtendKind, VectorExtendOp,
    VectorExtractOffset, VectorFpFmaPairOperands, VectorGatherOp, VectorHalf, VectorHorizontalKind,
    VectorHorizontalOp, VectorLane, VectorNarrowKind, VectorNarrowOp, VectorShiftKind,
    VectorShiftOp, VectorShuffle2Mask, VectorShuffleMask, VectorUnaryKind, VectorUnaryOp,
    VectorWideningMultiplyKind, VectorWideningMultiplyOp, X87BinaryKind, X87BinaryOp,
    X87CommitMetaOp, X87CompareOp, X87CompareValueOp, X87ComplexOp, X87Constant, X87FloatStoreOp,
    X87IntegerStoreOp, X87PopCount, X87StackAction, X87StackFault, X87StackIndex, X87StackOp,
    X87StoreOp, X87UnaryOp, X87WindowGuardOp,
};
pub use optimize::{
    optimize, optimize_pooled, optimize_pooled_with_apflg, redirect_kuser_shared_data,
    reuse_guest_addresses,
};
pub use pool::BufferPool;
pub use printer::SuperBlockDisplay;
pub use recovery::{FlagArithmetic, FlagRecovery, RecoveryFlags, RecoverySource, RecoveryValue};
pub use source::GuestSource;
#[doc(hidden)]
pub use state::StateWriteRange;
pub use state::{FlagValue, StateSlot, StateWrite};
pub use superblock::{
    Block, BranchCondition, BranchTarget, Edge, ExitReason, ExitTarget, Instruction,
    LegacyStateFormat, SuperBlock, SyscallAbi, Terminator, TerminatorKind, TrapKind, Value,
    ValueDef, XsaveFormat,
};
pub use types::{GuestMode, MemoryOrder, Signedness, Type};
pub use verify::{VerifyError, verify};
