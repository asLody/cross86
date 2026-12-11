//! Signal-safe recovery of guest state at precise JIT fault boundaries.

mod flags;
mod state;
mod tail;

use aarch64_codegen::{
    CompiledFault, CompiledFaultKind, CompiledFlagRef, CompiledFlags, CompiledStatepoint,
    MemoryAccessKind, RecoveryScalar,
};
use runtime::code::PublishedCodeLayout;
use runtime::context::GuestContext;

pub use self::state::{FaultKind, FaultSite, MachineState, RecoveryError, SignalSite};
pub use self::tail::{FlagRecipeForkGuard, lock_flag_recipe_pool_for_fork};
pub(crate) use self::tail::{PreparedRecoveryTail, RecoveryTail, TailArena, TailScratch};

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct CallReturnSite {
    pub transfer_word_offset: u32,
    pub word_offset: u32,
    pub guest_ip: u64,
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
    pub has_x87_window: bool,
}

#[derive(Debug)]
pub(crate) struct RecoveryBlock {
    hot_base: core::num::NonZeroU64,
    tail: RecoveryTail,
    split_offset: u32,
    gap_bytes: u32,
}

const _: () = assert!(core::mem::size_of::<RecoveryBlock>() == 24);
const _: () = assert!(core::mem::size_of::<Option<RecoveryBlock>>() == 24);

impl RecoveryBlock {
    pub(crate) fn new(layout: PublishedCodeLayout, tail: RecoveryTail) -> Option<Self> {
        let code_len_bytes = tail.code_len_bytes();
        if !tail.has_source_map() || code_len_bytes == 0 || code_len_bytes != layout.code_len_bytes
        {
            return None;
        }
        let body_byte_offset = tail.body_word_offset().checked_mul(4)?;
        let return_byte_offset = tail.return_byte_offset();
        if body_byte_offset >= code_len_bytes
            || return_byte_offset < body_byte_offset
            || return_byte_offset >= code_len_bytes
        {
            return None;
        }
        let _ = layout.logical_to_pc(return_byte_offset)?;
        Some(Self {
            hot_base: layout.hot_base,
            tail,
            split_offset: layout.split_offset,
            gap_bytes: layout.gap_bytes,
        })
    }

    #[inline]
    pub(crate) fn layout(&self) -> PublishedCodeLayout {
        let code_len_bytes = self.tail.code_len_bytes();
        if self.gap_bytes == 0 || self.split_offset >= code_len_bytes {
            PublishedCodeLayout::contiguous(self.hot_base, code_len_bytes)
        } else {
            PublishedCodeLayout::split(
                self.hot_base,
                self.split_offset,
                code_len_bytes,
                self.gap_bytes,
            )
        }
    }

    #[inline]
    pub(crate) const fn tail(&self) -> RecoveryTail {
        self.tail
    }

    #[inline]
    fn host_return(&self) -> u64 {
        self.layout()
            .logical_to_pc(self.tail.return_byte_offset())
            .unwrap_or(0)
    }

    pub(crate) fn occupied_ranges(&self) -> [(u64, u64); 2] {
        self.layout().occupied_ranges()
    }

    pub(crate) fn contains(&self, host_pc: u64) -> bool {
        self.layout().contains_pc(host_pc)
    }

    pub(crate) fn lookup(&self, host_pc: u64) -> Option<(RecoveryFault, RecoveryStatepoint)> {
        let logical = self.layout().pc_to_logical(host_pc)?;
        let body_byte_offset = self.tail.body_word_offset().checked_mul(4)?;
        let byte_offset = logical.checked_sub(body_byte_offset)?;
        if byte_offset & 3 != 0 {
            return None;
        }
        let fault = self.tail.find_fault(byte_offset / 4)?;
        self.statepoint(fault).map(|point| (fault, point))
    }

    pub(crate) fn statepoint(&self, fault: RecoveryFault) -> Option<RecoveryStatepoint> {
        let point = self.tail.statepoint_at_or_before(fault.word_offset())?;
        let guest_start = self.tail.guest_start();
        (point.guest_ip(guest_start) == fault.guest_ip(guest_start)).then_some(point)
    }

    pub(crate) fn recover<S: MachineState>(
        &self,
        fault: RecoveryFault,
        point: RecoveryStatepoint,
        machine: &S,
        context: &mut GuestContext,
    ) -> Result<FaultSite, RecoveryError> {
        let flags = point
            .flags(&self.tail)
            .ok_or(RecoveryError::InvalidMetadata)?;
        RecoveryReader {
            machine,
            tail: &self.tail,
        }
        .apply(
            flags,
            fault.saved_flag_register(),
            Some(point.word_offset()),
            context,
        )?;
        context.rip = point.guest_ip(self.tail.guest_start());
        let dynamic = match fault.kind() {
            RecoveryFaultData::X87FloatingPoint { active } => {
                let active = machine
                    .gpr(active)
                    .ok_or(RecoveryError::MissingGpr(active))? as u32;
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
        let Some(logical) = self.layout().pc_to_logical(host_pc) else {
            return Ok(None);
        };
        let frame_bytes = self.tail.frame_bytes();
        let host_return = self.host_return();
        if logical & 3 == 0 {
            let word = logical / 4;
            if let Some(site) = self.tail.find_call_return(word)
                && word >= site.transfer_word_offset
            {
                if word != site.word_offset {
                    return Ok(None);
                }
                RecoveryReader {
                    machine,
                    tail: &self.tail,
                }
                .apply(
                    CompiledFlags::Native {
                        carry_inverted: true,
                    },
                    None,
                    None,
                    context,
                )?;
                context.rip = site.guest_ip;
                return Ok(Some(SignalSite {
                    frame_bytes: 0,
                    host_return: host_return + u64::from(frame_bytes).div_ceil(4095) * 4,
                }));
            }
        }
        let body_byte_offset = self.tail.body_word_offset().saturating_mul(4);
        let return_byte_offset = self.tail.return_byte_offset();
        if logical < body_byte_offset || logical >= return_byte_offset {
            return Ok(None);
        }
        if logical & 3 != 0 {
            return Ok(None);
        }
        let word_offset = logical / 4;
        let Some(source) = self.tail.lookup_source_map(word_offset) else {
            return Ok(None);
        };
        let body_offset = (logical - body_byte_offset) / 4;
        let point = self.tail.statepoint_at_or_before(body_offset);
        if self.tail.has_x87_window() {
            let guest_start = self.tail.guest_start();
            let exact_point = point.is_some_and(|point| {
                point.word_offset() == body_offset
                    && point.guest_ip(guest_start) == source.guest_ip()
            });
            if !exact_point {
                return Ok(None);
            }
        }
        let flags =
            point
                .and_then(|point| point.flags(&self.tail))
                .unwrap_or(CompiledFlags::Native {
                    carry_inverted: false,
                });
        RecoveryReader {
            machine,
            tail: &self.tail,
        }
        .apply(
            flags,
            None,
            point.map(RecoveryStatepoint::word_offset),
            context,
        )?;
        context.rip = source.guest_ip();
        Ok(Some(SignalSite {
            frame_bytes,
            host_return,
        }))
    }

    pub(crate) fn site(&self, fault: RecoveryFault) -> FaultSite {
        let kind = match fault.kind() {
            RecoveryFaultData::Memory { bytes, write, .. } => FaultKind::Memory { bytes, write },
            RecoveryFaultData::X87FloatingPoint { .. } => FaultKind::Trap(
                runtime::fault::SynchronousFault::exception(runtime::fault::TrapVector::Mf),
            ),
            RecoveryFaultData::Trap(kind) => FaultKind::Trap(trap_fault(kind)),
        };
        let guest_start = self.tail.guest_start();
        FaultSite {
            guest_ip: fault.guest_ip(guest_start),
            host_return: self.host_return(),
            kind,
            block_start: guest_start,
            block_end: self.tail.guest_end(),
            instruction_count: self.tail.instruction_count(),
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
    pub(super) fn new(guest_start: u64, fault: CompiledFault) -> Option<Self> {
        Some(Self {
            word_offset: fault.word_offset(),
            guest: GuestOffset::new(guest_start, fault.guest_ip())?,
            kind: RecoveryFaultKind::new(fault.kind())?,
        })
    }

    pub(super) fn from_parts(
        word_offset: u32,
        guest: GuestOffset,
        kind: RecoveryFaultKind,
    ) -> Self {
        Self {
            word_offset,
            guest,
            kind,
        }
    }

    pub(super) const fn word_offset(self) -> u32 {
        self.word_offset
    }

    pub(super) const fn guest_offset(self) -> u32 {
        self.guest.0
    }

    pub(super) const fn raw_kind(self) -> RecoveryFaultKind {
        self.kind
    }

    pub(crate) const fn is_clean_store(self) -> bool {
        self.kind.is_clean_store()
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
            RecoveryFaultData::X87FloatingPoint { .. } | RecoveryFaultData::Trap(_) => None,
        }
    }
}

const _: () = assert!(core::mem::size_of::<RecoveryFault>() == 12);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub(super) struct RecoveryFaultKind(u32);

impl RecoveryFaultKind {
    pub(super) const fn raw(self) -> u32 {
        self.0
    }

    pub(super) const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    const KIND_SHIFT: u32 = 29;
    const PAYLOAD_MASK: u32 = (1 << Self::KIND_SHIFT) - 1;
    const MEMORY_WRITE: u32 = 1 << 6;
    const SAVED_FLAGS_PRESENT: u32 = 1 << 7;
    const SAVED_FLAGS_SHIFT: u32 = 8;
    const CLEAN_STORE_BARRIER: u32 = 1 << 13;

    pub(super) const fn is_clean_store(self) -> bool {
        (self.0 >> Self::KIND_SHIFT) == 0 && (self.0 & Self::CLEAN_STORE_BARRIER) != 0
    }

    fn new(kind: CompiledFaultKind) -> Option<Self> {
        let value = match kind {
            CompiledFaultKind::Memory(memory) => {
                let mut payload = u32::from(memory.access().size().bytes());
                if memory.operation() == MemoryAccessKind::Store {
                    payload |= Self::MEMORY_WRITE;
                    if memory.clean_store() {
                        payload |= Self::CLEAN_STORE_BARRIER;
                    }
                }
                if let Some(register) = memory.saved_flag_register() {
                    payload |= Self::SAVED_FLAGS_PRESENT
                        | (u32::from(register) << Self::SAVED_FLAGS_SHIFT);
                }
                payload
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
    pub(super) fn new(guest_start: u64, point: CompiledStatepoint) -> Option<Self> {
        Some(Self {
            word_offset: point.word_offset(),
            guest: GuestOffset::new(guest_start, point.guest_ip())?,
            flags: point.flag_ref(),
        })
    }

    pub(super) const fn from_parts(
        word_offset: u32,
        guest: GuestOffset,
        flags: CompiledFlagRef,
    ) -> Self {
        Self {
            word_offset,
            guest,
            flags,
        }
    }

    pub(super) const fn word_offset(self) -> u32 {
        self.word_offset
    }

    pub(super) const fn guest_offset(self) -> u32 {
        self.guest.0
    }

    pub(super) const fn flag_ref(self) -> CompiledFlagRef {
        self.flags
    }

    fn guest_ip(self, guest_start: u64) -> u64 {
        self.guest.resolve(guest_start)
    }

    fn flags(self, tail: &RecoveryTail) -> Option<CompiledFlags> {
        self.flags.resolve_with(|index| tail.flag_recipe(index))
    }
}

const _: () = assert!(core::mem::size_of::<RecoveryStatepoint>() == 12);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(transparent)]
pub(super) struct GuestOffset(u32);

impl GuestOffset {
    fn new(base: u64, guest_ip: u64) -> Option<Self> {
        Some(Self(u32::try_from(guest_ip.checked_sub(base)?).ok()?))
    }

    pub(super) const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    fn resolve(self, base: u64) -> u64 {
        base.checked_add(u64::from(self.0))
            .unwrap_or_else(|| unreachable!("validated guest offset must reconstruct"))
    }
}

struct RecoveryReader<'a, S> {
    machine: &'a S,
    tail: &'a RecoveryTail,
}

impl<S: MachineState> RecoveryReader<'_, S> {
    fn vector(&self, value: RecoveryScalar) -> Result<[u8; 16], RecoveryError> {
        if let Some(index) = value.immediate_index() {
            if let Some((0, aarch64_ir::Type::V128)) = self.tail.immediate_at(index) {
                return Ok([0; 16]);
            }
            return Err(RecoveryError::InvalidMetadata);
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

    fn f64_bits(&self, value: RecoveryScalar) -> Result<u64, RecoveryError> {
        if let Some(index) = value.as_vector_register() {
            let bytes = self
                .machine
                .vector(index)
                .ok_or(RecoveryError::MissingVector(index))?;
            return Ok(u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]));
        }
        if let Some(offset) = value.as_vector_spill() {
            let base = self
                .machine
                .stack_pointer()
                .and_then(|base| base.checked_add(u64::from(offset)))
                .ok_or(RecoveryError::MissingSpill(offset))?;
            return self
                .machine
                .memory_u64(base)
                .ok_or(RecoveryError::MissingSpill(offset));
        }
        Err(RecoveryError::InvalidMetadata)
    }

    fn scalar(&self, value: RecoveryScalar) -> Result<u64, RecoveryError> {
        if let Some(index) = value.immediate_index() {
            let (imm, _) = self
                .tail
                .immediate_at(index)
                .ok_or(RecoveryError::InvalidMetadata)?;
            return Ok(imm);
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
        let mut prev_word = 0_u32;
        let mut prev_guest = 0_u32;
        let mut prev_code = u32::MAX;
        assert!(
            tail::encode_statepoint_entry(
                &mut entries,
                RecoveryStatepoint {
                    word_offset: 4,
                    guest: GuestOffset(5),
                    flags,
                },
                &mut prev_word,
                &mut prev_guest,
                &mut prev_code,
            )
            .is_some()
        );
        assert!(
            tail::encode_statepoint_entry(
                &mut entries,
                RecoveryStatepoint {
                    word_offset: 70_000,
                    guest: GuestOffset(80_000),
                    flags,
                },
                &mut prev_word,
                &mut prev_guest,
                &mut prev_code,
            )
            .is_some()
        );

        assert_eq!(tail::decode_statepoint_at_or_before(&entries, 3), None);
        assert_eq!(
            tail::decode_statepoint_at_or_before(&entries, 69_999)
                .unwrap()
                .word_offset(),
            4
        );
        assert_eq!(
            tail::decode_statepoint_at_or_before(&entries, 70_000)
                .unwrap()
                .word_offset(),
            70_000
        );
    }
}
