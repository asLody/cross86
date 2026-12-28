use core::ffi::c_void;
use core::hint::spin_loop;
use core::mem::size_of;
use core::ptr;

use backend_aarch64::{
    FaultAction, FaultKind, HostFaultKind, MachineState, resolve_native_alignment,
};
use runtime::context::GuestContextLayout;
use runtime::execution::ExitTag;
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};

use super::guest_delivery::{
    GuestException, record_for_fault, set_guest_exception_context, write_guest_context,
};
use super::{
    Arm64Context, EXCEPTION_ACCESS_VIOLATION, EXCEPTION_DATATYPE_MISALIGNMENT,
    EXCEPTION_ILLEGAL_INSTRUCTION, EXCEPTION_WRITE_FAULT, ExceptionRecord,
};
use crate::abi::{Arm64EcContext, CpuArea, current_cpu_area};
use crate::thread::{self, CallbackGuard, ThreadState};
use crate::{ntdll, process};

const STATUS_SUCCESS: i32 = 0;
const SUSPEND_TRAP: u32 = 0xd439_5fc0;
const BLR_X13: u32 = 0xd63f_01a0;
const CALLRET_SP_REGISTER: usize = 17;
const GUEST_RSP_REGISTER: usize = 23;
const STATUS_GUARD_PAGE_VIOLATION: u32 = 0x8000_0001;
const PAGE_BYTES: u64 = 4096;
const FAULT_RESOLUTION_FAST_SPINS: usize = 512;
const FAULT_RESOLUTION_YIELD_STRIDE: usize = 64;
const FAULT_RESOLUTION_SPINS: usize = 1 << 20;

const fn should_yield_busy_spin(spins: usize) -> bool {
    spins >= FAULT_RESOLUTION_FAST_SPINS && spins.is_multiple_of(FAULT_RESOLUTION_YIELD_STRIDE)
}

struct NativeMachineState<'a> {
    context: &'a Arm64Context,
}

impl MachineState for NativeMachineState<'_> {
    fn gpr(&self, index: u8) -> Option<u64> {
        self.context.x.get(index as usize).copied()
    }

    fn pstate(&self) -> Option<u64> {
        Some(u64::from(self.context.cpsr))
    }

    fn fpsr(&self) -> Option<u32> {
        Some(self.context.fpsr)
    }

    fn stack_pointer(&self) -> Option<u64> {
        Some(self.context.sp)
    }

    fn vector(&self, index: u8) -> Option<[u8; 16]> {
        self.context.v.get(index as usize).copied()
    }

    fn memory_u64(&self, address: u64) -> Option<u64> {
        if address == 0 {
            return None;
        }
        let mut bytes = [0; size_of::<u64>()];
        ntdll::read_memory(address, &mut bytes).ok()?;
        Some(u64::from_le_bytes(bytes))
    }
}

pub unsafe fn reset(
    exception: *mut ExceptionRecord,
    guest_context: *mut Arm64EcContext,
    native_context: *mut Arm64Context,
) -> i32 {
    let Some(exception) = (unsafe { exception.as_ref() }) else {
        return STATUS_SUCCESS;
    };
    let Some(native) = (unsafe { native_context.as_mut() }) else {
        return STATUS_SUCCESS;
    };
    let cpu_area = current_cpu_area();
    let Some(area) = (unsafe { cpu_area.as_mut() }) else {
        return STATUS_SUCCESS;
    };
    let Some(state) = (unsafe { thread::from_cpu_area(cpu_area) }) else {
        return STATUS_SUCCESS;
    };
    if !crate::eflags_sideband::is_enabled()
        && let Some(context) = unsafe { guest_context.as_mut() }
    {
        state.patch_exception_context(context);
    }

    let action = {
        let _callback = unsafe { CallbackGuard::enter() };
        unsafe { reset_inner(exception, native, area, state) }
    };
    match action {
        ResetAction::Return(status) => {
            area.in_simulation = 0;
            area.in_syscall_callback = 0;
            status
        }
        ResetAction::Continue => unsafe { NtContinueNative(native, 0) },
        ResetAction::Suspend => {
            clear_suspend(area);
            unsafe { NtContinueNative(native, 0) }
        }
    }
}

enum ResetAction {
    Return(i32),
    Continue,
    Suspend,
}

unsafe fn reset_inner(
    exception: &ExceptionRecord,
    native: &mut Arm64Context,
    area: &mut CpuArea,
    state: &mut ThreadState,
) -> ResetAction {
    if skip_exit_suspend_trap(native) {
        return ResetAction::Suspend;
    }
    if recover_callret_guard(exception, native, state) {
        return ResetAction::Continue;
    }
    if recover_bitmap_probe(exception, native) {
        return ResetAction::Continue;
    }

    let Some(process) = process::get() else {
        return ResetAction::Return(STATUS_SUCCESS);
    };
    let fault_kind = if exception.exception_code == EXCEPTION_DATATYPE_MISALIGNMENT {
        HostFaultKind::Alignment
    } else {
        HostFaultKind::Access
    };
    let mut busy_spins: usize = 0;
    let state_pc = loop {
        let action = process.backend.resolve_fault(
            native.pc,
            fault_kind,
            &NativeMachineState { context: native },
        );
        match action {
            FaultAction::Redirect { host_pc } => {
                native.pc = host_pc;
                return ResetAction::Continue;
            }
            FaultAction::Emulated {
                host_pc,
                register,
                value,
            } => {
                if let Some(target) = native.x.get_mut(usize::from(register)) {
                    *target = value;
                }
                native.pc = host_pc;
                return ResetAction::Continue;
            }
            FaultAction::Recover { state_pc } => {
                crate::perf_map::log_transfer_event(
                    b"host_fault_recover",
                    &[
                        native.pc,
                        state_pc,
                        exception.exception_code as u64,
                        exception.exception_address as u64,
                        exception.exception_information[0] as u64,
                        exception.exception_information[1] as u64,
                    ],
                );
                break Some(state_pc);
            }
            FaultAction::Busy => {
                busy_spins = busy_spins.saturating_add(1);
                if busy_spins >= FAULT_RESOLUTION_SPINS {
                    crate::perf_map::log_transfer_event(
                        b"host_fault_busy_timeout",
                        &[
                            native.pc,
                            busy_spins as u64,
                            exception.exception_code as u64,
                            exception.exception_address as u64,
                            exception.exception_information[0] as u64,
                            exception.exception_information[1] as u64,
                        ],
                    );
                    ntdll::debug_print("host_fault: FaultAction::Busy spin limit exhausted");
                    break None;
                }
                if should_yield_busy_spin(busy_spins) {
                    ntdll::delay(0);
                } else {
                    spin_loop();
                }
            }
            FaultAction::Unhandled => {
                if fault_kind == HostFaultKind::Alignment
                    && let Some(instruction) = read_host_instruction(native.pc)
                    && let FaultAction::Emulated {
                        host_pc,
                        register,
                        value,
                    } = resolve_native_alignment(
                        instruction,
                        native.pc,
                        &NativeMachineState { context: native },
                        state.native_exclusive(),
                    )
                {
                    if let Some(target) = native.x.get_mut(usize::from(register)) {
                        *target = value;
                    }
                    native.pc = host_pc;
                    return ResetAction::Continue;
                }
                if native_write_address(exception).is_some_and(|address| {
                    process.engine.handle_host_write_fault(
                        address,
                        &mut state.last_smc_restore,
                        || ntdll::delay(0),
                    )
                }) {
                    return ResetAction::Continue;
                }
                break None;
            }
        }
    };

    if let Some(state_pc) = state_pc {
        return recover_compiled_fault(exception, native, state, process, state_pc);
    }
    if recover_native_leaf_fault(exception, native, area, state) {
        return ResetAction::Continue;
    }
    recover_runtime_signal(exception, native, area, state, process)
}

/// A native leaf runs with the guest's state in registers and the emulator stack
/// current, which is no state to deliver an exception from. A fault in one calls
/// the leaf again through the full native exit, where it faults again with the
/// frames a native call has. What the leaf did so far it does again: its exports
/// only read, fill, or copy, and copying overlapping memory cannot fault in practice.
fn recover_native_leaf_fault(
    exception: &ExceptionRecord,
    native: &mut Arm64Context,
    area: &CpuArea,
    state: &ThreadState,
) -> bool {
    let backend = &state.context.backend;
    if area.in_simulation == 0
        || crate::abi::classify_code_target(native.pc) != crate::abi::CodeTarget::Arm64Ec(native.pc)
        || read_host_instruction(native.x[30].wrapping_sub(4)) != Some(BLR_X13)
        || !crate::memory::native_leaf_holds(backend.native_leaf_args[3], native.pc)
    {
        return false;
    }
    // The first fault cleared the guard, and the guest has yet to see it.
    if exception.exception_code == STATUS_GUARD_PAGE_VIOLATION {
        let page = exception.exception_information[1] as u64 & !(PAGE_BYTES - 1);
        if let Ok(info) = ntdll::query(page as usize) {
            let _ = ntdll::protect(
                page as *mut c_void,
                PAGE_BYTES as usize,
                info.protection | ntdll::PAGE_GUARD,
            );
        }
    }
    let from_jump = (backend.native_jump_entry
        ..backend.native_jump_entry + GuestContextLayout::NATIVE_JUMP_STUB_BYTES)
        .contains(&native.x[30]);
    native.x[..3].copy_from_slice(&backend.native_leaf_args[..3]);
    native.x[13] = backend.native_leaf_args[3];
    native.x[CALLRET_SP_REGISTER] = state.context.runtime.callret_stack_ptr;
    native.x[GUEST_RSP_REGISTER] = native.x[GUEST_RSP_REGISTER].wrapping_sub(8);
    // As the cache transfer asks the exit: bit 0 continues after a call.
    native.x[30] = 2 | u64::from(!from_jump);
    native.pc = state.context.runtime.jit_native_exit_entry;
    true
}

fn read_host_instruction(address: u64) -> Option<u32> {
    let mut bytes = [0; size_of::<u32>()];
    ntdll::read_memory(address, &mut bytes).ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn skip_exit_suspend_trap(native: &mut Arm64Context) -> bool {
    if native.pc != ptr::addr_of!(ExitFunctionSuspendPoint) as u64 {
        return false;
    }
    native.pc = native.pc.wrapping_add(4);
    true
}

fn native_write_address(exception: &ExceptionRecord) -> Option<u64> {
    let address = exception.exception_information[1] as u64;
    (exception.exception_code == EXCEPTION_ACCESS_VIOLATION
        && exception.exception_flags & 1 == 0
        && (2..=15).contains(&exception.number_parameters)
        && exception.exception_information[0] == EXCEPTION_WRITE_FAULT
        && address != 0)
        .then_some(address)
}

fn recover_callret_guard(
    exception: &ExceptionRecord,
    native: &mut Arm64Context,
    state: &mut ThreadState,
) -> bool {
    exception.exception_code == EXCEPTION_ACCESS_VIOLATION
        && exception.number_parameters >= 2
        && exception.exception_information[0] == EXCEPTION_WRITE_FAULT
        && crate::callret::recover_guard_fault(
            &mut state.context,
            &mut native.x[17],
            exception.exception_information[1] as u64,
        )
}

fn recover_bitmap_probe(exception: &ExceptionRecord, native: &mut Arm64Context) -> bool {
    if exception.exception_code != EXCEPTION_ACCESS_VIOLATION {
        return false;
    }
    if native.pc == ptr::addr_of!(cross86_dispatch_bitmap_load) as u64 {
        native.pc = ptr::addr_of!(cross86_arm64ec_enter) as u64;
    } else if native.pc == ptr::addr_of!(cross86_dynamic_bitmap_load) as u64 {
        native.pc = native.x[10];
    } else if native.pc == ptr::addr_of!(cross86_bitmap_word_load) as u64 {
        native.pc = ptr::addr_of!(cross86_bitmap_word_missing) as u64;
    } else {
        return false;
    }
    true
}

fn recover_compiled_fault(
    exception: &ExceptionRecord,
    native: &mut Arm64Context,
    state: &mut ThreadState,
    process: &process::Process,
    state_pc: u64,
) -> ResetAction {
    let site = {
        let machine = NativeMachineState { context: native };
        process
            .backend
            .recover_fault(state_pc, &machine, &mut state.context)
    };
    let Ok(Some(site)) = site else {
        return ResetAction::Return(STATUS_SUCCESS);
    };
    crate::perf_map::log_transfer_event(
        b"host_fault_site",
        &[
            state_pc,
            native.pc,
            native.sp,
            site.guest_ip,
            site.host_return,
            site.block_start,
            site.block_end,
            u64::from(site.instruction_count),
            fault_kind_tag(site.kind),
            fault_kind_detail(site.kind),
            state.context.rip,
            state.context.gpr[4],
            exception.exception_code as u64,
            exception.exception_address as u64,
            exception.exception_information[0] as u64,
            exception.exception_information[1] as u64,
        ],
    );
    if exception.exception_code == EXCEPTION_ACCESS_VIOLATION
        && exception.number_parameters >= 2
        && matches!(site.kind, FaultKind::Memory { write: true, .. })
    {
        let fault_address = exception.exception_information[1] as u64;
        state.context.runtime.exit =
            runtime::execution::ExitRecord::with_tag_rip(ExitTag::WriteFault, site.guest_ip);
        state.context.runtime.exit.arg0 = fault_address;
        state.context.runtime.fault =
            SynchronousFault::with_cause(TrapVector::Pf, ExceptionCause::MemoryProtection, 0b111);
        native.pc = site.host_return;
        return ResetAction::Continue;
    }

    deliver_exception(
        process.exception_dispatcher,
        state,
        native,
        record_for_fault(*exception, state, site.kind),
    )
}

fn fault_kind_tag(kind: FaultKind) -> u64 {
    match kind {
        FaultKind::Memory { write, .. } => 1 + u64::from(write),
        FaultKind::Trap(_) => 4,
    }
}

fn fault_kind_detail(kind: FaultKind) -> u64 {
    match kind {
        FaultKind::Memory { bytes, .. } => u64::from(bytes),
        FaultKind::Trap(fault) => u64::from(fault.trap_vector().map_or(0xff, |v| v as u8)),
    }
}

fn recover_runtime_signal(
    exception: &ExceptionRecord,
    native: &mut Arm64Context,
    area: &mut CpuArea,
    state: &mut ThreadState,
    process: &process::Process,
) -> ResetAction {
    let recovery = {
        let machine = NativeMachineState { context: native };
        process
            .backend
            .recover_signal(native.pc, &machine, &mut state.context)
    };
    let Ok(Some(frame)) = recovery else {
        return ResetAction::Return(STATUS_SUCCESS);
    };
    crate::perf_map::log_transfer_event(
        b"runtime_signal_site",
        &[
            native.pc,
            native.sp,
            frame.host_return,
            u64::from(frame.frame_bytes),
            state.context.rip,
            state.context.gpr[4],
            exception.exception_code as u64,
            exception.exception_address as u64,
            exception.exception_information[0] as u64,
            exception.exception_information[1] as u64,
        ],
    );
    if exception.exception_code == EXCEPTION_ILLEGAL_INSTRUCTION
        && unsafe { (native.pc as *const u32).read() } == SUSPEND_TRAP
    {
        write_guest_context(native, &state.context, native.fpcr, native.fpsr);
        return ResetAction::Suspend;
    }
    if !emulator_stack_contains(area, native.sp) {
        return ResetAction::Return(STATUS_SUCCESS);
    }

    let mut record = *exception;
    record.exception_address = state.context.rip as *mut c_void;
    deliver_exception(
        process.exception_dispatcher,
        state,
        native,
        GuestException::current(record),
    )
}

fn deliver_exception(
    dispatcher: usize,
    state: &mut ThreadState,
    native: &mut Arm64Context,
    exception: GuestException,
) -> ResetAction {
    if unsafe { set_guest_exception_context(dispatcher, state, native, exception) } {
        ResetAction::Continue
    } else {
        ResetAction::Return(STATUS_SUCCESS)
    }
}

fn clear_suspend(area: &mut CpuArea) {
    // Wine submits the saved context only after both translator state flags are clear.
    area.in_simulation = 0;
    area.in_syscall_callback = 0;
    if let Some(doorbell) = unsafe { area.suspend_doorbell.as_mut() } {
        *doorbell = 0;
    }
}

fn emulator_stack_contains(area: &CpuArea, address: u64) -> bool {
    address >= area.emulator_stack_limit && address < area.emulator_stack_base
}

unsafe extern "C" {
    static ExitFunctionSuspendPoint: u8;
    static cross86_arm64ec_enter: u8;
    static cross86_bitmap_word_missing: u8;
    static cross86_bitmap_word_load: u8;
    static cross86_dispatch_bitmap_load: u8;
    static cross86_dynamic_bitmap_load: u8;
    fn NtContinueNative(context: *mut Arm64Context, alertable: u8) -> i32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_continuable_write_violations_can_reopen_native_pages() {
        let mut exception = ExceptionRecord::empty();
        exception.exception_code = EXCEPTION_ACCESS_VIOLATION;
        exception.exception_information[1] = 0x01ab_0808;
        exception.number_parameters = 2;
        for access in [0, 8] {
            exception.exception_information[0] = access;
            assert_eq!(native_write_address(&exception), None);
        }
        exception.exception_information[0] = EXCEPTION_WRITE_FAULT;
        assert_eq!(native_write_address(&exception), Some(0x01ab_0808));
        exception.number_parameters = 1;
        assert_eq!(native_write_address(&exception), None);
        exception.number_parameters = 2;
        exception.exception_flags = 1;
        assert_eq!(native_write_address(&exception), None);
        exception.exception_flags = 0;
        exception.exception_code = STATUS_GUARD_PAGE_VIOLATION;
        assert_eq!(native_write_address(&exception), None);
    }

    #[test]
    fn busy_fault_backoff_spins_briefly_then_yields_periodically() {
        for spins in 0..FAULT_RESOLUTION_FAST_SPINS {
            assert!(!should_yield_busy_spin(spins));
        }
        assert!(should_yield_busy_spin(FAULT_RESOLUTION_FAST_SPINS));
        assert!(!should_yield_busy_spin(FAULT_RESOLUTION_FAST_SPINS + 1));
        assert!(should_yield_busy_spin(
            FAULT_RESOLUTION_FAST_SPINS + FAULT_RESOLUTION_YIELD_STRIDE
        ));
    }
}
