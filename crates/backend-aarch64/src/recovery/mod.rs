//! Signal-safe recovery of guest state at precise JIT fault boundaries.

mod flags;
mod state;
mod tail;

use alloc::{boxed::Box, vec::Vec};
use core::ops::Deref;

use aarch64_codegen::{
    CompiledFault, CompiledFaultKind, CompiledFlagRef, CompiledFlags, CompiledRecoveryValue,
    CompiledSourceMap, CompiledStatepoint, MemoryAccessKind, RecoveryImmediate, RecoveryScalar,
};
use runtime::context::GuestContext;

pub use self::state::{FaultKind, FaultSite, MachineState, RecoveryError, SignalSite};
pub(crate) use self::tail::{RecoveryTail, TailArena};

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct CallReturnSite {
    pub transfer_word_offset: u32,
    pub word_offset: u32,
    pub guest_ip: u64,
}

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
    statepoints: RecoveryStatepoints,
    pub recovery_values: RecoveryList<CompiledRecoveryValue>,
    pub flag_recipes: RecoveryList<CompiledFlags>,
    pub recovery_immediates: RecoveryList<RecoveryImmediate>,
    pub source_map: CompiledSourceMap,
    pub call_returns: Box<[CallReturnSite]>,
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
        call_returns: &[CallReturnSite],
    ) -> Option<Self> {
        if call_returns
            .windows(2)
            .any(|sites| sites[0].word_offset >= sites[1].transfer_word_offset)
            || call_returns.iter().any(|site| {
                site.transfer_word_offset > site.word_offset
                    || u64::from(site.word_offset) * 4 >= u64::from(header.code_len_bytes)
            })
        {
            return None;
        }
        let faults = faults
            .iter()
            .copied()
            .map(|fault| RecoveryFault::new(header.guest_start, fault))
            .collect::<Option<alloc::vec::Vec<_>>>()?
            .into_boxed_slice();
        let statepoints = RecoveryStatepoints::new(header.guest_start, statepoints)?;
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
            recovery_values: RecoveryList::from(core::mem::take(recovery_values)),
            flag_recipes: RecoveryList::from(core::mem::take(flag_recipes)),
            recovery_immediates: RecoveryList::from(core::mem::take(recovery_immediates)),
            source_map: core::mem::take(source_map),
            call_returns: call_returns.to_vec().into_boxed_slice(),
        })
    }
}

impl RecoveryMetadata {
    /// Counts this unit's sections in the exported telemetry: entries and the
    /// bytes their in-memory representation occupies, `sites` exception sites.
    pub(crate) fn record_telemetry(&self, sites: usize) {
        use core::mem::size_of_val;
        use runtime::telemetry::Cross86Telemetry as T;
        if !T.is_enabled() {
            return;
        }
        T.increment(&T.recovery_units);
        T.add(&T.recovery_faults, self.faults.len());
        T.add(&T.recovery_fault_bytes, size_of_val(&*self.faults));
        T.add(
            &T.recovery_statepoint_bytes,
            size_of_val(&*self.statepoints.0),
        );
        T.add(&T.recovery_values, self.recovery_values.len());
        T.add(&T.recovery_value_bytes, size_of_val(&*self.recovery_values));
        T.add(&T.recovery_flag_recipes, self.flag_recipes.len());
        T.add(&T.recovery_flag_bytes, size_of_val(&*self.flag_recipes));
        T.add(&T.recovery_immediates, self.recovery_immediates.len());
        T.add(
            &T.recovery_immediate_bytes,
            size_of_val(&*self.recovery_immediates),
        );
        T.add(&T.recovery_call_returns, self.call_returns.len());
        T.add(
            &T.recovery_call_return_bytes,
            size_of_val(&*self.call_returns),
        );
        T.add(
            &T.recovery_source_map_bytes,
            self.source_map.encoded_bytes(),
        );
        T.add(&T.recovery_sites, sites);
    }
}

#[derive(Debug, Eq, PartialEq)]
pub(crate) enum RecoveryList<T> {
    Empty,
    One(T),
    Many(Box<[T]>),
}

impl<T> From<Vec<T>> for RecoveryList<T> {
    fn from(mut values: Vec<T>) -> Self {
        match values.len() {
            0 => Self::Empty,
            1 => Self::One(
                values
                    .pop()
                    .unwrap_or_else(|| unreachable!("one value was present")),
            ),
            _ => Self::Many(values.into_boxed_slice()),
        }
    }
}

impl<T> Deref for RecoveryList<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Empty => &[],
            Self::One(value) => core::slice::from_ref(value),
            Self::Many(values) => values,
        }
    }
}

const _: () = assert!(core::mem::size_of::<RecoveryList<CompiledFlags>>() == 32);
const _: () = assert!(core::mem::size_of::<RecoveryList<CompiledRecoveryValue>>() == 24);
const _: () = assert!(core::mem::size_of::<RecoveryList<RecoveryImmediate>>() == 24);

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
    tail: RecoveryTail,
}

impl RecoveryBlock {
    pub(crate) fn new(entry: u64, tail: RecoveryTail) -> Option<Self> {
        if tail.source_map().is_empty() || tail.code_len_bytes() == 0 {
            return None;
        }
        let host_end = entry.checked_add(u64::from(tail.code_len_bytes()))?;
        let body_start = entry.checked_add(u64::from(tail.body_word_offset()) * 4)?;
        let host_return = entry.checked_add(u64::from(tail.return_byte_offset()))?;
        if body_start >= host_end || host_return < body_start || host_return >= host_end {
            return None;
        }
        Some(Self {
            host_start: entry,
            host_end,
            body_start,
            frame_bytes: tail.frame_bytes(),
            host_return,
            guest_start: tail.guest_start(),
            guest_end: tail.guest_end(),
            instruction_count: tail.instruction_count(),
            tail,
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
            .tail
            .faults()
            .partition_point(|fault| fault.word_offset() < word_offset);
        let fault = *self.tail.faults().get(index)?;
        (fault.word_offset() == word_offset)
            .then(|| self.statepoint(fault).map(|point| (fault, point)))?
    }

    pub(crate) fn statepoint(&self, fault: RecoveryFault) -> Option<RecoveryStatepoint> {
        let point = statepoint_at_or_before(self.tail.statepoints(), fault.word_offset())?;
        (point.guest_ip(self.guest_start) == fault.guest_ip(self.guest_start)).then_some(point)
    }

    fn recovery_values(&self, point: RecoveryStatepoint) -> &[CompiledRecoveryValue] {
        let start = self
            .tail
            .recovery_values()
            .partition_point(|value| value.word_offset() < point.word_offset());
        let end = self
            .tail
            .recovery_values()
            .partition_point(|value| value.word_offset() <= point.word_offset());
        &self.tail.recovery_values()[start..end]
    }

    pub(crate) fn recover<S: MachineState>(
        &self,
        fault: RecoveryFault,
        point: RecoveryStatepoint,
        machine: &S,
        context: &mut GuestContext,
    ) -> Result<FaultSite, RecoveryError> {
        let flags = point
            .flags(self.tail.flag_recipes())
            .ok_or(RecoveryError::InvalidMetadata)?;
        RecoveryReader {
            machine,
            immediates: self.tail.recovery_immediates(),
        }
        .apply(
            flags,
            fault.saved_flag_register(),
            self.recovery_values(point),
            context,
        )?;
        context.rip = point.guest_ip(self.guest_start);
        let dynamic = match fault.kind() {
            RecoveryFaultData::FloatingPoint { active } => {
                let active = machine
                    .gpr(active)
                    .ok_or(RecoveryError::MissingGpr(active))? as u32;
                context.mxcsr |= runtime::context::mxcsr_status_from_fpsr(active);
                Some(FaultKind::FloatingPoint { active })
            }
            RecoveryFaultData::X87FloatingPoint { active } => {
                let active = machine
                    .gpr(active)
                    .ok_or(RecoveryError::MissingGpr(active))? as u32;
                // An architecturally delivered #MF reports both ES and B.
                context.fp_status |= 0x8080;
                Some(FaultKind::Trap(runtime::fault::SynchronousFault::x87_fp(
                    active,
                )))
            }
            RecoveryFaultData::Memory { .. } | RecoveryFaultData::Trap(_) => None,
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
        if let Some(word) = host_pc
            .checked_sub(self.host_start)
            .filter(|offset| offset & 3 == 0)
            .and_then(|offset| u32::try_from(offset / 4).ok())
            && let Some(site) = self.tail.call_returns().get(
                self.tail
                    .call_returns()
                    .partition_point(|site| site.word_offset < word),
            )
            && word >= site.transfer_word_offset
        {
            if word != site.word_offset {
                // ABI transfer instructions can already have closed the spill frame.
                // Defer recovery until a guest boundary rather than reuse stale recipes.
                return Ok(None);
            }
            // Callee returns arrive with static ABI state and no caller spill frame.
            RecoveryReader {
                machine,
                immediates: self.tail.recovery_immediates(),
            }
            .apply(
                CompiledFlags::Native {
                    carry_inverted: true,
                },
                None,
                &[],
                context,
            )?;
            context.rip = site.guest_ip;
            return Ok(Some(SignalSite {
                frame_bytes: 0,
                host_return: self.host_return + u64::from(self.frame_bytes).div_ceil(4095) * 4,
            }));
        }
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
        let Some(source) = self.tail.source_map().lookup(word_offset) else {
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
        let point = statepoint_at_or_before(self.tail.statepoints(), body_offset);
        let flags = point
            .and_then(|point| point.flags(self.tail.flag_recipes()))
            .unwrap_or(CompiledFlags::Native {
                carry_inverted: false,
            });
        let recovery_values = point.map_or(&[][..], |point| self.recovery_values(point));
        RecoveryReader {
            machine,
            immediates: self.tail.recovery_immediates(),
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
            RecoveryFaultData::Memory { bytes, write, .. } => FaultKind::Memory { bytes, write },
            RecoveryFaultData::FloatingPoint { .. } => FaultKind::FloatingPoint { active: 0 },
            RecoveryFaultData::X87FloatingPoint { .. } => FaultKind::Trap(
                runtime::fault::SynchronousFault::exception(runtime::fault::TrapVector::Mf),
            ),
            RecoveryFaultData::Trap(kind) => FaultKind::Trap(trap_fault(kind)),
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
    kind: RecoveryFaultKind,
}

impl RecoveryFault {
    fn new(guest_start: u64, fault: CompiledFault) -> Option<Self> {
        Some(Self {
            word_offset: fault.word_offset(),
            guest: GuestOffset::new(guest_start, fault.guest_ip())?,
            kind: RecoveryFaultKind::new(fault.kind())?,
        })
    }

    const fn word_offset(self) -> u32 {
        self.word_offset
    }

    fn guest_ip(self, guest_start: u64) -> u64 {
        self.guest.resolve(guest_start)
    }

    fn kind(self) -> RecoveryFaultData {
        self.kind
            .decode()
            .unwrap_or_else(|| unreachable!("stored fault kind is valid"))
    }

    fn saved_flag_register(self) -> Option<u8> {
        match self.kind.decode()? {
            RecoveryFaultData::Memory { saved_flags, .. } => saved_flags,
            RecoveryFaultData::FloatingPoint { .. }
            | RecoveryFaultData::X87FloatingPoint { .. }
            | RecoveryFaultData::Trap(_) => None,
        }
    }
}

const _: () = assert!(core::mem::size_of::<RecoveryFault>() == 12);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
struct RecoveryFaultKind(u32);

impl RecoveryFaultKind {
    const KIND_SHIFT: u32 = 29;
    const PAYLOAD_MASK: u32 = (1 << Self::KIND_SHIFT) - 1;
    const MEMORY_WRITE: u32 = 1 << 6;
    const SAVED_FLAGS_PRESENT: u32 = 1 << 7;
    const SAVED_FLAGS_SHIFT: u32 = 8;

    fn new(kind: CompiledFaultKind) -> Option<Self> {
        let value = match kind {
            CompiledFaultKind::Memory(memory) => {
                let mut payload = u32::from(memory.access().size().bytes());
                if memory.operation() == MemoryAccessKind::Store {
                    payload |= Self::MEMORY_WRITE;
                }
                if let Some(register) = memory.saved_flag_register() {
                    payload |= Self::SAVED_FLAGS_PRESENT
                        | (u32::from(register) << Self::SAVED_FLAGS_SHIFT);
                }
                payload
            }
            CompiledFaultKind::FloatingPoint { active } => {
                (1 << Self::KIND_SHIFT) | u32::from(active.index())
            }
            CompiledFaultKind::X87FloatingPoint { active } => {
                (2 << Self::KIND_SHIFT) | u32::from(active.index())
            }
            CompiledFaultKind::Trap(kind) => {
                let payload = u32::try_from(kind.encode()).ok()?;
                if payload > Self::PAYLOAD_MASK {
                    return None;
                }
                (3 << Self::KIND_SHIFT) | payload
            }
        };
        Some(Self(value))
    }

    fn decode(self) -> Option<RecoveryFaultData> {
        let payload = self.0 & Self::PAYLOAD_MASK;
        Some(match self.0 >> Self::KIND_SHIFT {
            0 => {
                let bytes = (payload & 0x3f) as u16;
                if !matches!(bytes, 1 | 2 | 4 | 8 | 16 | 32) {
                    return None;
                }
                let saved_flags = (payload & Self::SAVED_FLAGS_PRESENT != 0)
                    .then_some(((payload >> Self::SAVED_FLAGS_SHIFT) & 0x1f) as u8);
                RecoveryFaultData::Memory {
                    bytes,
                    write: payload & Self::MEMORY_WRITE != 0,
                    saved_flags,
                }
            }
            1 => RecoveryFaultData::FloatingPoint {
                active: u8::try_from(payload).ok().filter(|active| *active < 32)?,
            },
            2 => RecoveryFaultData::X87FloatingPoint {
                active: u8::try_from(payload).ok().filter(|active| *active < 32)?,
            },
            3 => RecoveryFaultData::Trap(aarch64_ir::TrapKind::decode(u64::from(payload))?),
            _ => return None,
        })
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum RecoveryFaultData {
    Memory {
        bytes: u16,
        write: bool,
        saved_flags: Option<u8>,
    },
    FloatingPoint {
        active: u8,
    },
    X87FloatingPoint {
        active: u8,
    },
    Trap(aarch64_ir::TrapKind),
}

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

#[derive(Debug, Eq, PartialEq)]
struct RecoveryStatepoints(Box<[u64]>);

impl RecoveryStatepoints {
    const WIDE: u32 = u32::MAX;

    fn new(guest_start: u64, points: &[CompiledStatepoint]) -> Option<Self> {
        let mut entries = alloc::vec::Vec::with_capacity(points.len());
        for point in points {
            let point = RecoveryStatepoint::new(guest_start, *point)?;
            Self::push(&mut entries, point);
        }
        Some(Self(entries.into_boxed_slice()))
    }

    fn push(entries: &mut alloc::vec::Vec<u64>, point: RecoveryStatepoint) {
        let word = point.word_offset;
        let guest = point.guest.0;
        let flags = point.flags.raw();
        if let (Ok(word), Ok(guest)) = (u16::try_from(word), u16::try_from(guest))
            && ((u32::from(guest) << 16) | u32::from(word)) != Self::WIDE
        {
            entries.push((u64::from(flags) << 32) | (u64::from(guest) << 16) | u64::from(word));
        } else {
            entries.push((u64::from(flags) << 32) | u64::from(Self::WIDE));
            entries.push((u64::from(guest) << 32) | u64::from(word));
        }
    }
}

/// The last statepoint at or before `word_offset` in a packed statepoint
/// stream (`RecoveryStatepoints`).
fn statepoint_at_or_before(entries: &[u64], word_offset: u32) -> Option<RecoveryStatepoint> {
    let mut index = 0;
    let mut found = None;
    while let Some(&header) = entries.get(index) {
        let flags = CompiledFlagRef::from_raw((header >> 32) as u32)?;
        let position = header as u32;
        let (word, guest, step) = if position == RecoveryStatepoints::WIDE {
            let value = *entries.get(index + 1)?;
            (value as u32, (value >> 32) as u32, 2)
        } else {
            (position & 0xffff, position >> 16, 1)
        };
        if word > word_offset {
            break;
        }
        found = Some(RecoveryStatepoint {
            word_offset: word,
            guest: GuestOffset(guest),
            flags,
        });
        index += step;
    }
    found
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_statepoint_widths_find_the_preceding_entry() {
        let flags = CompiledFlagRef::from_raw(0)
            .unwrap_or_else(|| unreachable!("recipe zero is a valid flag reference"));
        let mut entries = alloc::vec::Vec::new();
        RecoveryStatepoints::push(
            &mut entries,
            RecoveryStatepoint {
                word_offset: 4,
                guest: GuestOffset(5),
                flags,
            },
        );
        RecoveryStatepoints::push(
            &mut entries,
            RecoveryStatepoint {
                word_offset: 70_000,
                guest: GuestOffset(80_000),
                flags,
            },
        );
        let points = RecoveryStatepoints(entries.into_boxed_slice());

        assert_eq!(points.0.len(), 3);
        assert_eq!(statepoint_at_or_before(&points.0, 3), None);
        assert_eq!(
            statepoint_at_or_before(&points.0, 69_999)
                .unwrap()
                .word_offset(),
            4
        );
        assert_eq!(
            statepoint_at_or_before(&points.0, 70_000)
                .unwrap()
                .word_offset(),
            70_000
        );
    }
}
