#![no_std]
#![forbid(unsafe_code)]
#![allow(missing_docs)]

extern crate alloc;

mod compile;
mod register;

pub use compile::{
    Aarch64Features, AtomicHelper, BufferPool, CallClobbers, CodeBufferState, CompileConfig,
    CompileError, CompileErrorKind, CompiledBlockEntry, CompiledCode, CompiledCodeParts,
    CompiledExit, CompiledExitTarget, CompiledFault, CompiledFaultKind, CompiledFlagRef,
    CompiledFlagSnapshot, CompiledFlags, CompiledMemoryFault, CompiledRecoveryValue,
    CompiledSourceMap, CompiledSourceMapEntry, CompiledStatepoint, CompiledTsoPatch, CounterScale,
    GuestAddressSlot, HelperBinding, InterruptPoll, MemoryAccessKind, NativeFlags,
    RandomFallbackBinding, RecoveryImmediate, RecoveryScalar, RegisterBank, RuntimeCallBinding,
    SourceMapHeader, SourceMapView, StateBinding, StateBindings, StateOffset, StringFaultSemantics,
    X87Helper, X87Precision, X87StateBinding, compile, compile_value, compile_with,
    emit_preserving_call_stub, emit_preserving_gpr_call_stub,
};
pub use register::{
    Gpr, GprClass, Register, RegisterClass, RegisterSet, VectorClass, VectorRegister,
};
