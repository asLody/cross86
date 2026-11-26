use core::ptr;
use core::sync::atomic::{AtomicU32, Ordering, fence};

use runtime::code::{CodeHeapPlatform, HostAddr, PublishedCodeLayout, patch_code_word};

use crate::compile::atomic::{AtomicFallback, AtomicSlowPath};
use crate::recovery::MachineState;

use super::{FaultAction, HostFaultKind, UNALIGNED_ATOMIC_LOCKS};

const ACTIVE: u32 = 0;
const PATCHING: u32 = 1;
const PATCHED: u32 = 2;
const STATE_MASK: u32 = 0x3;
const PATCH_AFTER: u32 = 32;

#[derive(Copy, Clone, Debug)]
pub(crate) struct AtomicSiteSpec {
    fault_word_and_mode: u32,
    payload: u32,
}

impl AtomicSiteSpec {
    pub(crate) fn new(layout: PublishedCodeLayout, slow_path: AtomicSlowPath) -> Option<Self> {
        if slow_path.fault_offset & 3 != 0 {
            return None;
        }
        let fault_word = slow_path.fault_offset / 4;
        if fault_word > (u32::MAX >> 1) {
            return None;
        }
        let fault_pc = layout.logical_to_pc(slow_path.fault_offset)?;
        let (is_emulate, payload) = match slow_path.fallback {
            AtomicFallback::Emulate { instruction } => {
                let _ = AtomicInstruction::decode(instruction)?;
                (true, instruction)
            }
            AtomicFallback::Redirect { entry_offset, .. } => {
                if entry_offset & 3 != 0 {
                    return None;
                }
                let entry_pc = layout.logical_to_pc(entry_offset)?;
                let _ = atomic_branch_to(fault_pc, entry_pc)?;
                (false, entry_offset / 4)
            }
        };
        Some(Self {
            fault_word_and_mode: (fault_word << 1) | u32::from(is_emulate),
            payload,
        })
    }

    #[inline]
    pub(crate) const fn fault_pc(self, layout: PublishedCodeLayout) -> Option<u64> {
        layout.logical_to_pc((self.fault_word_and_mode >> 1) << 2)
    }
}

#[derive(Debug)]
#[repr(C)]
pub(crate) struct AtomicSite {
    fault_word_and_mode: u32,
    payload: u32,
    state_and_faults: AtomicU32,
}

const _: () = assert!(core::mem::size_of::<AtomicSite>() == 12);
const _: () = assert!(core::mem::align_of::<AtomicSite>() == 4);

impl AtomicSite {
    #[inline]
    pub(crate) const fn from_spec(spec: AtomicSiteSpec) -> Self {
        Self {
            fault_word_and_mode: spec.fault_word_and_mode,
            payload: spec.payload,
            state_and_faults: AtomicU32::new(ACTIVE),
        }
    }

    #[cfg(test)]
    pub(super) fn new(layout: PublishedCodeLayout, slow_path: AtomicSlowPath) -> Option<Self> {
        AtomicSiteSpec::new(layout, slow_path).map(Self::from_spec)
    }

    #[inline]
    pub(crate) const fn fault_pc(&self, layout: PublishedCodeLayout) -> u64 {
        match layout.logical_to_pc((self.fault_word_and_mode >> 1) << 2) {
            Some(pc) => pc,
            None => 0,
        }
    }

    #[inline]
    const fn is_emulate(&self) -> bool {
        self.fault_word_and_mode & 1 != 0
    }

    pub(crate) fn resolve(
        &self,
        layout: PublishedCodeLayout,
        kind: HostFaultKind,
        platform: &CodeHeapPlatform,
        machine: &dyn MachineState,
    ) -> FaultAction {
        let fault_pc = self.fault_pc(layout);
        if kind != HostFaultKind::Alignment {
            return FaultAction::Recover { state_pc: fault_pc };
        }
        if self.is_emulate() {
            let Some(instruction) = AtomicInstruction::decode(self.payload) else {
                return FaultAction::Unhandled;
            };
            let Some((register, value)) = instruction.emulate(machine) else {
                return FaultAction::Unhandled;
            };
            return FaultAction::Emulated {
                host_pc: fault_pc.wrapping_add(4),
                register,
                value,
            };
        }
        let Some(entry_pc) = layout.logical_to_pc(self.payload << 2) else {
            return FaultAction::Unhandled;
        };
        loop {
            let raw = self.state_and_faults.load(Ordering::Acquire);
            let state = raw & STATE_MASK;
            let faults = raw >> 2;
            match state {
                PATCHED => return FaultAction::Redirect { host_pc: entry_pc },
                PATCHING => return FaultAction::Busy,
                ACTIVE => {}
                _ => return FaultAction::Unhandled,
            }
            if faults + 1 < PATCH_AFTER {
                if self
                    .state_and_faults
                    .compare_exchange_weak(
                        raw,
                        ((faults + 1) << 2) | ACTIVE,
                        Ordering::Relaxed,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    return FaultAction::Redirect { host_pc: entry_pc };
                }
                continue;
            }
            if self
                .state_and_faults
                .compare_exchange(
                    raw,
                    (faults << 2) | PATCHING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                return FaultAction::Busy;
            }
            if let Some(branch_word) = atomic_branch_to(fault_pc, entry_pc) {
                patch_code_word(platform, HostAddr::new(fault_pc), branch_word);
            }
            self.state_and_faults
                .store((faults << 2) | PATCHED, Ordering::Release);
            return FaultAction::Redirect { host_pc: entry_pc };
        }
    }
}

fn atomic_branch_to(fault_pc: u64, entry_pc: u64) -> Option<u32> {
    let delta_bytes = i128::from(entry_pc) - i128::from(fault_pc);
    if delta_bytes & 3 != 0 {
        return None;
    }
    let delta_words = delta_bytes / 4;
    if !(-(1_i128 << 25)..(1_i128 << 25)).contains(&delta_words) {
        return None;
    }
    Some(aarch64_asm::enc::b(delta_words as i32))
}

#[derive(Copy, Clone, Debug)]
enum AtomicInstruction {
    Rmw {
        size: AtomicSize,
        operation: AtomicOperation,
        source: u8,
        result: u8,
        address: u8,
    },
    CompareExchange {
        size: AtomicSize,
        expected: u8,
        replacement: u8,
        address: u8,
    },
}

impl AtomicInstruction {
    const CAS_MASK: u32 = 0x3fe0_fc00;
    const CAS: u32 = 0x08e0_fc00;
    const RMW_MASK: u32 = 0x3b20_0c00;
    const RMW: u32 = 0x3820_0000;

    fn decode(instruction: u32) -> Option<Self> {
        let size = AtomicSize::decode(instruction >> 30)?;
        let address = ((instruction >> 5) & 0x1f) as u8;
        if instruction & Self::CAS_MASK == Self::CAS {
            return Some(Self::CompareExchange {
                size,
                expected: ((instruction >> 16) & 0x1f) as u8,
                replacement: (instruction & 0x1f) as u8,
                address,
            });
        }
        if instruction & Self::RMW_MASK != Self::RMW {
            return None;
        }
        let operation = match (instruction >> 12) & 0xf {
            0 => AtomicOperation::Add,
            1 => AtomicOperation::Clear,
            2 => AtomicOperation::Xor,
            3 => AtomicOperation::Set,
            8 => AtomicOperation::Swap,
            _ => return None,
        };
        Some(Self::Rmw {
            size,
            operation,
            source: ((instruction >> 16) & 0x1f) as u8,
            result: (instruction & 0x1f) as u8,
            address,
        })
    }

    fn emulate(self, machine: &dyn MachineState) -> Option<(u8, u64)> {
        let (size, address, result, update) = match self {
            Self::Rmw {
                size,
                operation,
                source,
                result,
                address,
            } => (
                size,
                machine_gpr(machine, address)?,
                result,
                AtomicUpdate::Rmw {
                    operation,
                    source: machine_gpr(machine, source)? & size.mask(),
                },
            ),
            Self::CompareExchange {
                size,
                expected,
                replacement,
                address,
            } => (
                size,
                machine_gpr(machine, address)?,
                expected,
                AtomicUpdate::CompareExchange {
                    expected: machine_gpr(machine, expected)? & size.mask(),
                    replacement: machine_gpr(machine, replacement)? & size.mask(),
                },
            ),
        };
        let value = emulate_memory(address, size, update)?;
        Some((result, value))
    }
}

fn machine_gpr(machine: &dyn MachineState, index: u8) -> Option<u64> {
    if index == 31 {
        Some(0)
    } else {
        machine.gpr(index)
    }
}

fn machine_address(machine: &dyn MachineState, index: u8) -> Option<u64> {
    if index == 31 {
        machine.stack_pointer()
    } else {
        machine.gpr(index)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum AtomicSize {
    Byte,
    Word,
    Dword,
    Qword,
}

impl AtomicSize {
    const fn decode(encoded: u32) -> Option<Self> {
        match encoded & 3 {
            0 => Some(Self::Byte),
            1 => Some(Self::Word),
            2 => Some(Self::Dword),
            3 => Some(Self::Qword),
            _ => None,
        }
    }

    const fn bytes(self) -> usize {
        match self {
            Self::Byte => 1,
            Self::Word => 2,
            Self::Dword => 4,
            Self::Qword => 8,
        }
    }

    const fn mask(self) -> u64 {
        match self {
            Self::Byte => u8::MAX as u64,
            Self::Word => u16::MAX as u64,
            Self::Dword => u32::MAX as u64,
            Self::Qword => u64::MAX,
        }
    }
}

#[derive(Copy, Clone, Debug)]
enum AtomicOperation {
    Add,
    Clear,
    Xor,
    Set,
    Swap,
}

#[derive(Copy, Clone, Debug)]
enum AtomicUpdate {
    Rmw {
        operation: AtomicOperation,
        source: u64,
    },
    CompareExchange {
        expected: u64,
        replacement: u64,
    },
}

impl AtomicUpdate {
    fn desired(self, old: u64, mask: u64) -> Option<u64> {
        match self {
            Self::Rmw { operation, source } => Some(match operation {
                AtomicOperation::Add => old.wrapping_add(source) & mask,
                AtomicOperation::Clear => old & !source,
                AtomicOperation::Xor => old ^ source,
                AtomicOperation::Set => old | source,
                AtomicOperation::Swap => source,
            }),
            Self::CompareExchange {
                expected,
                replacement,
            } => (old == expected).then_some(replacement),
        }
    }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct NativeExclusiveState {
    address: u64,
    value: u64,
    size: Option<AtomicSize>,
}

/// Emulate an unaligned atomic instruction executed by native AArch64 code.
///
/// ARM64X system DLLs can operate on x64 structures whose fields are not
/// naturally aligned. The host raises an alignment exception for their atomic
/// instructions, so the ARM64EC frontend resumes them through this helper.
#[must_use]
pub fn resolve_native_alignment(
    instruction: u32,
    host_pc: u64,
    machine: &dyn MachineState,
    exclusive: &mut NativeExclusiveState,
) -> FaultAction {
    if let Some(instruction) = AtomicInstruction::decode(instruction) {
        return instruction
            .emulate(machine)
            .map_or(FaultAction::Unhandled, |(register, value)| {
                FaultAction::Emulated {
                    host_pc: host_pc.wrapping_add(4),
                    register,
                    value,
                }
            });
    }

    const EXCLUSIVE_LOAD_MASK: u32 = 0x3fff_fc00;
    const EXCLUSIVE_LOAD: u32 = 0x085f_fc00;
    const ACQUIRE_LOAD: u32 = 0x08df_fc00;
    const EXCLUSIVE_STORE_MASK: u32 = 0x3fe0_fc00;
    const EXCLUSIVE_STORE: u32 = 0x0800_fc00;
    const RELEASE_STORE: u32 = 0x089f_fc00;

    let Some(size) = AtomicSize::decode(instruction >> 30) else {
        return FaultAction::Unhandled;
    };
    let address_register = ((instruction >> 5) & 0x1f) as u8;
    let Some(address) = machine_address(machine, address_register) else {
        return FaultAction::Unhandled;
    };

    if instruction & EXCLUSIVE_LOAD_MASK == EXCLUSIVE_LOAD
        || instruction & EXCLUSIVE_LOAD_MASK == ACQUIRE_LOAD
    {
        let Some(value) = emulate_memory(
            address,
            size,
            AtomicUpdate::CompareExchange {
                expected: 0,
                replacement: 0,
            },
        ) else {
            return FaultAction::Unhandled;
        };
        if instruction & EXCLUSIVE_LOAD_MASK == EXCLUSIVE_LOAD {
            *exclusive = NativeExclusiveState {
                address,
                value,
                size: Some(size),
            };
        }
        return FaultAction::Emulated {
            host_pc: host_pc.wrapping_add(4),
            register: (instruction & 0x1f) as u8,
            value,
        };
    }

    if instruction & EXCLUSIVE_LOAD_MASK == RELEASE_STORE {
        let source = (instruction & 0x1f) as u8;
        let Some(value) = machine_gpr(machine, source) else {
            return FaultAction::Unhandled;
        };
        if emulate_memory(
            address,
            size,
            AtomicUpdate::Rmw {
                operation: AtomicOperation::Swap,
                source: value & size.mask(),
            },
        )
        .is_none()
        {
            return FaultAction::Unhandled;
        }
        return FaultAction::Emulated {
            host_pc: host_pc.wrapping_add(4),
            register: 31,
            value: 0,
        };
    }

    if instruction & EXCLUSIVE_STORE_MASK != EXCLUSIVE_STORE {
        return FaultAction::Unhandled;
    }
    let status_register = ((instruction >> 16) & 0x1f) as u8;
    let source = (instruction & 0x1f) as u8;
    let Some(replacement) = machine_gpr(machine, source) else {
        return FaultAction::Unhandled;
    };
    let status = if exclusive.address == address && exclusive.size == Some(size) {
        let expected = exclusive.value;
        emulate_memory(
            address,
            size,
            AtomicUpdate::CompareExchange {
                expected,
                replacement: replacement & size.mask(),
            },
        )
        .map_or(1, |actual| u64::from(actual != expected))
    } else {
        1
    };
    exclusive.size = None;
    FaultAction::Emulated {
        host_pc: host_pc.wrapping_add(4),
        register: status_register,
        value: status,
    }
}

fn emulate_memory(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    let bytes = size.bytes();
    let lane = usize::try_from(address & 15).ok()?;
    if lane + bytes <= 16 {
        return emulate_covering(address, size, update);
    }
    emulate_split(address, size, update)
}

#[cfg(target_arch = "aarch64")]
fn emulate_covering(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    let end = address.checked_add(size.bytes() as u64 - 1)?;
    let _locks = SplitLockGuard::acquire(address, end);
    let base = usize::try_from(address & !15).ok()?;
    let shift = u32::try_from((address & 15) * 8).ok()?;
    let value_mask = u128::from(size.mask());
    let field_mask = value_mask << shift;
    let mut container = compare_exchange_128(base, 0, 0);
    loop {
        let old = ((container & field_mask) >> shift) as u64;
        let Some(updated) = update.desired(old, size.mask()) else {
            return Some(old);
        };
        let desired = (container & !field_mask) | (u128::from(updated) << shift);
        let actual = compare_exchange_128(base, container, desired);
        if actual == container {
            return Some(old);
        }
        container = actual;
    }
}

#[cfg(target_arch = "aarch64")]
fn compare_exchange_128(address: usize, expected: u128, desired: u128) -> u128 {
    let mut expected_low = expected as u64;
    let mut expected_high = (expected >> 64) as u64;
    let desired_low = desired as u64;
    let desired_high = (desired >> 64) as u64;
    unsafe {
        // SAFETY: callers provide a 16-byte aligned mapped address. CASPAL is
        // available because handler emulation is registered only for LSE code.
        core::arch::asm!(
            ".arch armv8.1-a+lse",
            "caspal x0, x1, x2, x3, [x4]",
            inout("x0") expected_low,
            inout("x1") expected_high,
            in("x2") desired_low,
            in("x3") desired_high,
            in("x4") address,
            options(nostack),
        );
    }
    u128::from(expected_low) | (u128::from(expected_high) << 64)
}

#[cfg(not(target_arch = "aarch64"))]
fn emulate_covering(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    // Host-only tests cannot execute AArch64 CASP. The lock path preserves the
    // same value semantics; production AArch64 always uses the covering CAS.
    emulate_split(address, size, update)
}

fn emulate_split(address: u64, size: AtomicSize, update: AtomicUpdate) -> Option<u64> {
    let end = address.checked_add(size.bytes() as u64 - 1)?;
    let _locks = SplitLockGuard::acquire(address, end);
    // Unlike the covering CASPAL path, the split operation uses ordinary
    // loads and stores under software locks. Preserve x86 LOCK's full barrier
    // on both sides of that memory transaction.
    fence(Ordering::SeqCst);
    let old = unsafe { read_unaligned(address, size) };
    if let Some(updated) = update.desired(old, size.mask()) {
        unsafe { write_unaligned(address, size, updated) };
    }
    fence(Ordering::SeqCst);
    Some(old)
}

unsafe fn read_unaligned(address: u64, size: AtomicSize) -> u64 {
    let address = address as usize;
    match size {
        AtomicSize::Byte => unsafe { ptr::read(address as *const u8).into() },
        AtomicSize::Word => unsafe { ptr::read_unaligned(address as *const u16).into() },
        AtomicSize::Dword => unsafe { ptr::read_unaligned(address as *const u32).into() },
        AtomicSize::Qword => unsafe { ptr::read_unaligned(address as *const u64) },
    }
}

unsafe fn write_unaligned(address: u64, size: AtomicSize, value: u64) {
    let address = address as usize;
    match size {
        AtomicSize::Byte => unsafe { ptr::write(address as *mut u8, value as u8) },
        AtomicSize::Word => unsafe { ptr::write_unaligned(address as *mut u16, value as u16) },
        AtomicSize::Dword => unsafe { ptr::write_unaligned(address as *mut u32, value as u32) },
        AtomicSize::Qword => unsafe { ptr::write_unaligned(address as *mut u64, value) },
    }
}

struct SplitLockGuard {
    first: usize,
    second: Option<usize>,
}

impl SplitLockGuard {
    fn acquire(start: u64, end: u64) -> Self {
        let mut first = lock_index(start);
        let mut second = lock_index(end);
        if second < first {
            core::mem::swap(&mut first, &mut second);
        }
        acquire_lock(first);
        let second = (second != first).then(|| {
            acquire_lock(second);
            second
        });
        Self { first, second }
    }
}

impl Drop for SplitLockGuard {
    fn drop(&mut self) {
        if let Some(second) = self.second {
            UNALIGNED_ATOMIC_LOCKS[second].store(0, Ordering::Release);
        }
        UNALIGNED_ATOMIC_LOCKS[self.first].store(0, Ordering::Release);
    }
}

fn lock_index(address: u64) -> usize {
    ((address >> 6) as usize) & (UNALIGNED_ATOMIC_LOCKS.len() - 1)
}

fn acquire_lock(index: usize) {
    while UNALIGNED_ATOMIC_LOCKS[index]
        .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        core::hint::spin_loop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Registers([u64; 31]);

    impl MachineState for Registers {
        fn gpr(&self, index: u8) -> Option<u64> {
            self.0.get(index as usize).copied()
        }
    }

    fn platform() -> CodeHeapPlatform {
        CodeHeapPlatform {
            page_size: || 4096,
            map_exec_region: |_| None,
            commit_exec_range: |_, _| true,
            unmap_exec_region: |_, _| true,
            protect_guard_page: |_, _| {},
            begin_write_window: || {},
            end_write_window: || {},
            sync_instruction_visibility: |_, _| {},
        }
    }

    #[test]
    fn occasional_faults_redirect_without_rewriting_hot_code() {
        let original = aarch64_asm::enc::nop();
        let branch = aarch64_asm::enc::b(1);
        let mut words = [original, aarch64_asm::enc::ret(30)];
        let entry = words.as_mut_ptr() as u64;
        let layout = PublishedCodeLayout::contiguous(
            core::num::NonZeroU64::new(entry).unwrap_or_else(|| unreachable!()),
            8,
        );
        let site = AtomicSite::new(
            layout,
            AtomicSlowPath {
                fault_offset: 0,
                fallback: AtomicFallback::Redirect {
                    entry_offset: 4,
                    branch_word: branch,
                },
            },
        )
        .expect("site");
        let machine = Registers([0; 31]);

        for _ in 1..PATCH_AFTER {
            assert_eq!(
                site.resolve(layout, HostFaultKind::Alignment, &platform(), &machine),
                FaultAction::Redirect { host_pc: entry + 4 }
            );
            assert_eq!(words[0], original);
        }
        assert_eq!(
            site.resolve(layout, HostFaultKind::Alignment, &platform(), &machine),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
        assert_eq!(words[0], branch);
    }

    #[repr(align(16))]
    struct AlignedBytes([u8; 32]);

    #[test]
    fn handler_emulates_unaligned_lse_exchange() {
        let mut memory = AlignedBytes([0; 32]);
        let address = unsafe { memory.0.as_mut_ptr().add(3) } as u64;
        unsafe { ptr::write_unaligned(address as *mut u64, 0x1122_3344_5566_7788) };
        let mut registers = [0; 31];
        registers[1] = 0xaabb_ccdd_eeff_0011;
        registers[3] = address;
        let instruction = AtomicInstruction::decode(aarch64_asm::enc::swpal(3, 1, 2, 3))
            .expect("canonical SWPAL");

        assert_eq!(
            instruction.emulate(&Registers(registers)),
            Some((2, 0x1122_3344_5566_7788)),
        );
        assert_eq!(
            unsafe { ptr::read_unaligned(address as *const u64) },
            0xaabb_ccdd_eeff_0011,
        );
    }

    #[test]
    fn handler_emulates_unaligned_lse_compare_exchange() {
        let mut memory = AlignedBytes([0; 32]);
        let address = unsafe { memory.0.as_mut_ptr().add(5) } as u64;
        unsafe { ptr::write_unaligned(address as *mut u32, 0x1234_5678) };
        let instruction = AtomicInstruction::decode(aarch64_asm::enc::casal(2, 4, 5, 6))
            .expect("canonical CASAL");
        let mut registers = [0; 31];
        registers[4] = 0x1234_5678;
        registers[5] = 0xfeed_beef;
        registers[6] = address;

        assert_eq!(
            instruction.emulate(&Registers(registers)),
            Some((4, 0x1234_5678)),
        );
        assert_eq!(
            unsafe { ptr::read_unaligned(address as *const u32) },
            0xfeed_beef,
        );

        registers[4] = 0;
        assert_eq!(
            instruction.emulate(&Registers(registers)),
            Some((4, 0xfeed_beef)),
        );
        assert_eq!(
            unsafe { ptr::read_unaligned(address as *const u32) },
            0xfeed_beef,
        );
    }

    #[test]
    fn native_exclusive_pair_updates_an_unaligned_word() {
        let mut memory = AlignedBytes([0; 32]);
        let address = unsafe { memory.0.as_mut_ptr().add(5) } as u64;
        unsafe { ptr::write_unaligned(address as *mut u32, u32::MAX) };
        let mut registers = [0; 31];
        registers[8] = address;
        let machine = Registers(registers);
        let mut exclusive = NativeExclusiveState::default();

        assert_eq!(
            resolve_native_alignment(0x885f_fd09, 0x1000, &machine, &mut exclusive),
            FaultAction::Emulated {
                host_pc: 0x1004,
                register: 9,
                value: u32::MAX.into(),
            },
        );
        assert_eq!(
            resolve_native_alignment(0x8809_fd1f, 0x1010, &machine, &mut exclusive),
            FaultAction::Emulated {
                host_pc: 0x1014,
                register: 9,
                value: 0,
            },
        );
        assert_eq!(unsafe { ptr::read_unaligned(address as *const u32) }, 0);
    }

    #[test]
    fn native_exclusive_store_reports_intervening_write() {
        let mut memory = AlignedBytes([0; 32]);
        let address = unsafe { memory.0.as_mut_ptr().add(5) } as u64;
        unsafe { ptr::write_unaligned(address as *mut u32, u32::MAX) };
        let mut registers = [0; 31];
        registers[8] = address;
        let machine = Registers(registers);
        let mut exclusive = NativeExclusiveState::default();

        let _ = resolve_native_alignment(0x885f_fd09, 0x1000, &machine, &mut exclusive);
        unsafe { ptr::write_unaligned(address as *mut u32, 7) };
        assert_eq!(
            resolve_native_alignment(0x8809_fd1f, 0x1010, &machine, &mut exclusive),
            FaultAction::Emulated {
                host_pc: 0x1014,
                register: 9,
                value: 1,
            },
        );
        assert_eq!(unsafe { ptr::read_unaligned(address as *const u32) }, 7);
    }

    #[test]
    fn overlapping_covering_and_split_accesses_share_a_lock() {
        let line = 0x1000_u64;
        assert_eq!(lock_index(line + 15), lock_index(line + 16));
    }
}
