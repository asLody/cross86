//! Signal-safe recovery of guest state at precise JIT fault boundaries.

mod flags;
mod state;

use alloc::{boxed::Box, sync::Arc};

use aarch64_codegen::{
    CompiledFault, CompiledFaultKind, CompiledFlagRef, CompiledFlagSnapshot, CompiledFlags,
    CompiledRecoveryValue, CompiledSourceMap, CompiledStatepoint, MemoryAccessKind,
    RecoveryImmediate, RecoveryScalar,
};
use runtime::context::GuestContext;

pub use self::state::{FaultKind, FaultSite, MachineState, RecoveryError, SignalSite};

#[derive(Debug, Eq, PartialEq)]
pub(crate) struct RecoveryMetadata {
    pub code_len_bytes: u32,
    pub body_word_offset: u32,
    pub frame_bytes: u32,
    pub return_byte_offset: u32,
    pub guest_start: u64,
    pub guest_end: u64,
    pub instruction_count: u16,
    faults: Box<[RecoveryFault]>,
    statepoints: Box<[RecoveryStatepoint]>,
    pub recovery_values: alloc::vec::Vec<CompiledRecoveryValue>,
    pub flag_recipes: alloc::vec::Vec<CompiledFlags>,
    pub recovery_immediates: alloc::vec::Vec<RecoveryImmediate>,
    pub source_map: CompiledSourceMap,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct RecoveryHeader {
    pub code_len_bytes: u32,
    pub body_word_offset: u32,
    pub frame_bytes: u32,
    pub return_byte_offset: u32,
    pub guest_start: u64,
    pub guest_end: u64,
    pub instruction_count: u16,
}

impl RecoveryMetadata {
    pub(crate) fn new(
        header: RecoveryHeader,
        faults: &[CompiledFault],
        statepoints: &[CompiledStatepoint],
        recovery_values: &mut alloc::vec::Vec<CompiledRecoveryValue>,
        flag_recipes: &mut alloc::vec::Vec<CompiledFlags>,
        recovery_immediates: &mut alloc::vec::Vec<RecoveryImmediate>,
        source_map: &mut CompiledSourceMap,
    ) -> Option<Self> {
        let faults = faults
            .iter()
            .copied()
            .map(|fault| RecoveryFault::new(header.guest_start, fault))
            .collect::<Option<alloc::vec::Vec<_>>>()?
            .into_boxed_slice();
        let statepoints = statepoints
            .iter()
            .copied()
            .map(|point| RecoveryStatepoint::new(header.guest_start, point))
            .collect::<Option<alloc::vec::Vec<_>>>()?
            .into_boxed_slice();
        Some(Self {
            code_len_bytes: header.code_len_bytes,
            body_word_offset: header.body_word_offset,
            frame_bytes: header.frame_bytes,
            return_byte_offset: header.return_byte_offset,
            guest_start: header.guest_start,
            guest_end: header.guest_end,
            instruction_count: header.instruction_count,
            faults,
            statepoints,
            recovery_values: core::mem::take(recovery_values),
            flag_recipes: core::mem::take(flag_recipes),
            recovery_immediates: core::mem::take(recovery_immediates),
            source_map: core::mem::take(source_map),
        })
    }
}

#[derive(Debug)]
pub(crate) struct RecoveryBlock {
    host_start: u64,
    host_end: u64,
    body_start: u64,
    frame_bytes: u32,
    host_return: u64,
    guest_start: u64,
    guest_end: u64,
    instruction_count: u16,
    metadata: Arc<RecoveryMetadata>,
}

impl RecoveryBlock {
    pub(crate) fn new(entry: u64, metadata: Arc<RecoveryMetadata>) -> Option<Self> {
        if metadata.source_map.is_empty() || metadata.code_len_bytes == 0 {
            return None;
        }
        let host_end = entry.checked_add(u64::from(metadata.code_len_bytes))?;
        let body_start = entry.checked_add(u64::from(metadata.body_word_offset) * 4)?;
        let host_return = entry.checked_add(u64::from(metadata.return_byte_offset))?;
        if body_start >= host_end || host_return < body_start || host_return >= host_end {
            return None;
        }
        let guest_start = metadata.guest_start;
        Some(Self {
            host_start: entry,
            host_end,
            body_start,
            frame_bytes: metadata.frame_bytes,
            host_return,
            guest_start,
            guest_end: metadata.guest_end,
            instruction_count: metadata.instruction_count,
            metadata,
        })
    }

    pub(crate) const fn host_start(&self) -> u64 {
        self.host_start
    }

    pub(crate) const fn host_end(&self) -> u64 {
        self.host_end
    }

    pub(crate) const fn contains(&self, host_pc: u64) -> bool {
        host_pc >= self.host_start && host_pc < self.host_end
    }

    pub(crate) fn lookup(&self, host_pc: u64) -> Option<(RecoveryFault, RecoveryStatepoint)> {
        let byte_offset = host_pc.checked_sub(self.body_start)?;
        if byte_offset & 3 != 0 {
            return None;
        }
        let word_offset = u32::try_from(byte_offset / 4).ok()?;
        let index = self
            .metadata
            .faults
            .partition_point(|fault| fault.word_offset() < word_offset);
        let fault = *self.metadata.faults.get(index)?;
        (fault.word_offset() == word_offset)
            .then(|| self.statepoint(fault).map(|point| (fault, point)))?
    }

    pub(crate) fn statepoint(&self, fault: RecoveryFault) -> Option<RecoveryStatepoint> {
        let index = self
            .metadata
            .statepoints
            .partition_point(|point| point.word_offset() <= fault.word_offset())
            .checked_sub(1)?;
        let point = self.metadata.statepoints[index];
        (point.guest_ip(self.guest_start) == fault.guest_ip(self.guest_start)).then_some(point)
    }

    fn recovery_values(&self, point: RecoveryStatepoint) -> &[CompiledRecoveryValue] {
        let start = self
            .metadata
            .recovery_values
            .partition_point(|value| value.word_offset() < point.word_offset());
        let end = self
            .metadata
            .recovery_values
            .partition_point(|value| value.word_offset() <= point.word_offset());
        &self.metadata.recovery_values[start..end]
    }

    pub(crate) fn recover<S: MachineState>(
        &self,
        fault: RecoveryFault,
        point: RecoveryStatepoint,
        machine: &S,
        context: &mut GuestContext,
    ) -> Result<FaultSite, RecoveryError> {
        let flags = point
            .flags(&self.metadata.flag_recipes)
            .ok_or(RecoveryError::InvalidMetadata)?;
        RecoveryReader {
            machine,
            immediates: &self.metadata.recovery_immediates,
        }
        .apply(
            flags,
            fault.flag_snapshot(),
            self.recovery_values(point),
            context,
        )?;
        context.rip = point.guest_ip(self.guest_start);
        let dynamic = match fault.kind() {
            CompiledFaultKind::FloatingPoint { active } => {
                let active = machine
                    .gpr(active.index())
                    .ok_or(RecoveryError::MissingGpr(active.index()))?
                    as u32;
                context.mxcsr |= runtime::context::mxcsr_status_from_fpsr(active);
                Some(FaultKind::FloatingPoint { active })
            }
            CompiledFaultKind::X87FloatingPoint { active } => {
                let active = machine
                    .gpr(active.index())
                    .ok_or(RecoveryError::MissingGpr(active.index()))?
                    as u32;
                // An architecturally delivered #MF reports both ES and B.
                context.fp_status |= 0x8080;
                Some(FaultKind::Trap(runtime::fault::SynchronousFault::x87_fp(
                    active,
                )))
            }
            CompiledFaultKind::Memory(_) | CompiledFaultKind::Trap(_) => None,
        };
        let mut site = self.site(fault);
        if let Some(kind) = dynamic {
            site.kind = kind;
        }
        Ok(site)
    }

    pub(crate) fn recover_signal<S: MachineState>(
        &self,
        host_pc: u64,
        machine: &S,
        context: &mut GuestContext,
    ) -> Result<Option<SignalSite>, RecoveryError> {
        if host_pc < self.body_start || host_pc >= self.host_return {
            return Ok(None);
        }
        let byte_offset = host_pc
            .checked_sub(self.host_start)
            .ok_or(RecoveryError::InvalidMetadata)?;
        if byte_offset & 3 != 0 {
            return Ok(None);
        }
        let word_offset =
            u32::try_from(byte_offset / 4).map_err(|_| RecoveryError::InvalidMetadata)?;
        let Some(source) = self.metadata.source_map.lookup(word_offset) else {
            return Ok(None);
        };
        let body_word_offset = u32::try_from(
            self.body_start
                .checked_sub(self.host_start)
                .ok_or(RecoveryError::InvalidMetadata)?
                / 4,
        )
        .map_err(|_| RecoveryError::InvalidMetadata)?;
        let body_offset = word_offset.saturating_sub(body_word_offset);
        let point = self
            .metadata
            .statepoints
            .partition_point(|point| point.word_offset() <= body_offset)
            .checked_sub(1)
            .and_then(|index| self.metadata.statepoints.get(index).copied());
        let flags = point
            .and_then(|point| point.flags(&self.metadata.flag_recipes))
            .unwrap_or(CompiledFlags::Native {
                carry_inverted: false,
            });
        let recovery_values = point.map_or(&[][..], |point| self.recovery_values(point));
        RecoveryReader {
            machine,
            immediates: &self.metadata.recovery_immediates,
        }
        .apply(flags, None, recovery_values, context)?;
        context.rip = source.guest_ip();
        Ok(Some(SignalSite {
            frame_bytes: self.frame_bytes,
            host_return: self.host_return,
        }))
    }

    pub(crate) fn site(&self, fault: RecoveryFault) -> FaultSite {
        let kind = match fault.kind() {
            CompiledFaultKind::Memory(memory) => FaultKind::Memory {
                bytes: memory.access().size().bytes(),
                write: memory.operation() == MemoryAccessKind::Store,
            },
            CompiledFaultKind::FloatingPoint { .. } => FaultKind::FloatingPoint { active: 0 },
            CompiledFaultKind::X87FloatingPoint { .. } => FaultKind::Trap(
                runtime::fault::SynchronousFault::exception(runtime::fault::TrapVector::Mf),
            ),
            CompiledFaultKind::Trap(kind) => FaultKind::Trap(trap_fault(kind)),
        };
        FaultSite {
            guest_ip: fault.guest_ip(self.guest_start),
            host_return: self.host_return,
            kind,
            block_start: self.guest_start,
            block_end: self.guest_end,
            instruction_count: self.instruction_count,
        }
    }
}

fn trap_fault(kind: aarch64_ir::TrapKind) -> runtime::fault::SynchronousFault {
    use aarch64_ir::TrapKind;
    use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};

    match kind {
        TrapKind::DivideError => SynchronousFault::exception(TrapVector::De),
        TrapKind::Breakpoint => SynchronousFault::exception(TrapVector::Bp),
        TrapKind::Debug => {
            SynchronousFault::with_cause(TrapVector::Db, ExceptionCause::DebugBreakpoint, 0)
        }
        TrapKind::BoundRange => SynchronousFault::exception(TrapVector::Br),
        TrapKind::Overflow => SynchronousFault::exception(TrapVector::Of),
        TrapKind::InvalidOpcode => SynchronousFault::exception(TrapVector::Ud),
        TrapKind::StackSegment { error_code } => {
            SynchronousFault::exception_with_code(TrapVector::Ss, error_code)
        }
        TrapKind::X87Exception(exception) => {
            let cause = match exception {
                aarch64_ir::X87Exception::Invalid => ExceptionCause::FloatingInvalid,
                aarch64_ir::X87Exception::Denormal => ExceptionCause::FloatingDenormal,
                aarch64_ir::X87Exception::DivideByZero => ExceptionCause::FloatingDivideByZero,
                aarch64_ir::X87Exception::Overflow => ExceptionCause::FloatingOverflow,
                aarch64_ir::X87Exception::Underflow => ExceptionCause::FloatingUnderflow,
                aarch64_ir::X87Exception::Precision => ExceptionCause::FloatingInexact,
            };
            SynchronousFault::with_cause(TrapVector::Mf, cause, 0)
        }
        TrapKind::GeneralProtection { error_code } => {
            SynchronousFault::exception_with_code(TrapVector::Gp, error_code)
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct RecoveryFault {
    word_offset: u32,
    guest: GuestOffset,
    kind: CompiledFaultKind,
}

impl RecoveryFault {
    fn new(guest_start: u64, fault: CompiledFault) -> Option<Self> {
        Some(Self {
            word_offset: fault.word_offset(),
            guest: GuestOffset::new(guest_start, fault.guest_ip())?,
            kind: fault.kind(),
        })
    }

    const fn word_offset(self) -> u32 {
        self.word_offset
    }

    fn guest_ip(self, guest_start: u64) -> u64 {
        self.guest.resolve(guest_start)
    }

    const fn kind(self) -> CompiledFaultKind {
        self.kind
    }

    const fn flag_snapshot(self) -> Option<CompiledFlagSnapshot> {
        match self.kind {
            CompiledFaultKind::Memory(memory) => memory.flag_snapshot(),
            CompiledFaultKind::FloatingPoint { .. }
            | CompiledFaultKind::X87FloatingPoint { .. }
            | CompiledFaultKind::Trap(_) => None,
        }
    }
}

const _: () = assert!(core::mem::size_of::<RecoveryFault>() <= 16);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct RecoveryStatepoint {
    word_offset: u32,
    guest: GuestOffset,
    flags: CompiledFlagRef,
}

impl RecoveryStatepoint {
    fn new(guest_start: u64, point: CompiledStatepoint) -> Option<Self> {
        Some(Self {
            word_offset: point.word_offset(),
            guest: GuestOffset::new(guest_start, point.guest_ip())?,
            flags: point.flag_ref(),
        })
    }

    const fn word_offset(self) -> u32 {
        self.word_offset
    }

    fn guest_ip(self, guest_start: u64) -> u64 {
        self.guest.resolve(guest_start)
    }

    fn flags(self, recipes: &[CompiledFlags]) -> Option<CompiledFlags> {
        self.flags.resolve(recipes)
    }
}

const _: () = assert!(core::mem::size_of::<RecoveryStatepoint>() == 12);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
struct GuestOffset(u32);

impl GuestOffset {
    fn new(base: u64, guest_ip: u64) -> Option<Self> {
        Some(Self(u32::try_from(guest_ip.checked_sub(base)?).ok()?))
    }

    fn resolve(self, base: u64) -> u64 {
        base.checked_add(u64::from(self.0))
            .unwrap_or_else(|| unreachable!("validated guest offset must reconstruct"))
    }
}

struct RecoveryReader<'a, S> {
    machine: &'a S,
    immediates: &'a [RecoveryImmediate],
}

impl<S: MachineState> RecoveryReader<'_, S> {
    fn vector(&self, value: RecoveryScalar) -> Result<[u8; 16], RecoveryError> {
        if let Some((0, aarch64_ir::Type::V128)) = value.as_immediate(self.immediates) {
            return Ok([0; 16]);
        }
        if let Some(index) = value.as_vector_register() {
            return self
                .machine
                .vector(index)
                .ok_or(RecoveryError::MissingVector(index));
        }
        if let Some(offset) = value.as_vector_spill() {
            let base = self
                .machine
                .stack_pointer()
                .and_then(|base| base.checked_add(u64::from(offset)))
                .ok_or(RecoveryError::MissingSpill(offset))?;
            let low = self
                .machine
                .memory_u64(base)
                .ok_or(RecoveryError::MissingSpill(offset))?;
            let high = self
                .machine
                .memory_u64(
                    base.checked_add(8)
                        .ok_or(RecoveryError::MissingSpill(offset))?,
                )
                .ok_or(RecoveryError::MissingSpill(offset))?;
            let mut bytes = [0; 16];
            bytes[..8].copy_from_slice(&low.to_le_bytes());
            bytes[8..].copy_from_slice(&high.to_le_bytes());
            return Ok(bytes);
        }
        Err(RecoveryError::InvalidMetadata)
    }

    fn scalar(&self, value: RecoveryScalar) -> Result<u64, RecoveryError> {
        if let Some((value, _)) = value.as_immediate(self.immediates) {
            return Ok(value);
        }
        if let Some(index) = value.as_guest_gpr() {
            let register = *crate::shared::abi::JIT_ABI
                .guest
                .gprs
                .get(index as usize)
                .ok_or(RecoveryError::InvalidMetadata)?;
            return self
                .machine
                .gpr(register)
                .ok_or(RecoveryError::MissingGpr(register));
        }
        let (value, lsb, bits) = if let Some((register, lsb, bits)) = value.as_register() {
            (
                self.machine
                    .gpr(register.index())
                    .ok_or(RecoveryError::MissingGpr(register.index()))?,
                lsb,
                bits,
            )
        } else if let Some((offset, lsb, bits)) = value.as_spill() {
            let address = self
                .machine
                .stack_pointer()
                .and_then(|base| base.checked_add(u64::from(offset)))
                .ok_or(RecoveryError::MissingSpill(offset))?;
            (
                self.machine
                    .memory_u64(address)
                    .ok_or(RecoveryError::MissingSpill(offset))?,
                lsb,
                bits,
            )
        } else {
            return Err(RecoveryError::InvalidMetadata);
        };
        extract(value, lsb, bits).ok_or(RecoveryError::InvalidMetadata)
    }
}

fn extract(value: u64, lsb: u8, bits: u8) -> Option<u64> {
    if bits == 0 || bits > 64 || lsb >= 64 || u16::from(lsb) + u16::from(bits) > 64 {
        return None;
    }
    let mask = if bits == 64 {
        u64::MAX
    } else {
        (1_u64 << bits) - 1
    };
    Some((value >> lsb) & mask)
}
