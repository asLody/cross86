use core::hint::spin_loop;

use backend_aarch64::{FaultAction, FaultKind, HostFaultKind, MachineState};
use runtime::context::GuestContext;
use runtime::execution::{ExitRecord, ExitTag};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};

use crate::abi::{ExceptionRecord, NativeContext};
use crate::{process, thread};

const EXCEPTION_ACCESS_VIOLATION: u32 = 0xc000_0005;
const EXCEPTION_IN_PAGE_ERROR: u32 = 0xc000_0006;
const EXCEPTION_ARRAY_BOUNDS_EXCEEDED: u32 = 0xc000_008c;
const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;
const EXCEPTION_DATATYPE_MISALIGNMENT: u32 = 0x8000_0002;
const STATUS_GUARD_PAGE_VIOLATION: u32 = 0x8000_0001;
const EXCEPTION_FLT_DENORMAL_OPERAND: u32 = 0xc000_008d;
const EXCEPTION_FLT_DIVIDE_BY_ZERO: u32 = 0xc000_008e;
const EXCEPTION_FLT_INEXACT_RESULT: u32 = 0xc000_008f;
const EXCEPTION_FLT_INVALID_OPERATION: u32 = 0xc000_0090;
const EXCEPTION_FLT_OVERFLOW: u32 = 0xc000_0091;
const EXCEPTION_FLT_STACK_CHECK: u32 = 0xc000_0092;
const EXCEPTION_FLT_UNDERFLOW: u32 = 0xc000_0093;
const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xc000_001d;
const EXCEPTION_INT_DIVIDE_BY_ZERO: u32 = 0xc000_0094;
const EXCEPTION_INT_OVERFLOW: u32 = 0xc000_0095;
const EXCEPTION_PRIV_INSTRUCTION: u32 = 0xc000_0096;
const STATUS_ASSERTION_FAILURE: u32 = 0xc000_0420;
const EXCEPTION_STACK_OVERFLOW: u32 = 0xc000_00fd;
const EXCEPTION_SINGLE_STEP: u32 = 0x8000_0004;
const EXCEPTION_READ_FAULT: usize = 0;
const EXCEPTION_WRITE_FAULT: usize = 1;
const EXCEPTION_EXECUTE_FAULT: usize = 8;
const GUEST_FAULT_TRAP: u32 = 0xd420_0000 | (0xc0df << 5);
const INTERRUPT_POLL: u32 = 0xd420_0000 | (0xcafe << 5);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HostException {
    pub code: u32,
    pub number_parameters: u32,
    pub information: [usize; 15],
}

impl HostException {
    pub fn from_memory_fault(exception: &ExceptionRecord, write: bool) -> Self {
        let mut information = exception.exception_information;
        let mut number_parameters = exception.number_parameters.min(15);
        if matches!(
            exception.exception_code,
            EXCEPTION_ACCESS_VIOLATION
                | STATUS_GUARD_PAGE_VIOLATION
                | EXCEPTION_STACK_OVERFLOW
                | EXCEPTION_IN_PAGE_ERROR
        ) {
            number_parameters = number_parameters.max(2);
            information[0] = if write {
                EXCEPTION_WRITE_FAULT
            } else {
                EXCEPTION_READ_FAULT
            };
        }
        Self {
            code: exception.exception_code,
            number_parameters,
            information,
        }
    }
}

struct NativeMachine<'a> {
    context: &'a NativeContext,
}

impl MachineState for NativeMachine<'_> {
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
        (address != 0).then(|| unsafe { (address as *const u64).read_unaligned() })
    }
}

fn recover_callret_guard(
    exception: &ExceptionRecord,
    native: &mut NativeContext,
    state: &mut thread::ThreadState,
) -> bool {
    exception.exception_code == EXCEPTION_ACCESS_VIOLATION
        && exception.number_parameters >= 2
        && exception.exception_information[0] == EXCEPTION_WRITE_FAULT
        && crate::callret::recover_guard_fault(
            &mut state.context,
            &mut native.x[usize::from(backend_aarch64::CALLRET_SP)],
            exception.exception_information[1] as u64,
        )
}

pub fn reset(exception: &mut ExceptionRecord, native: &mut NativeContext) -> bool {
    let Some(process) = process::get() else {
        return false;
    };
    let Some(state) = thread::current() else {
        return false;
    };
    if recover_callret_guard(exception, native, state) {
        return true;
    }
    let fault_kind = if exception.exception_code == EXCEPTION_DATATYPE_MISALIGNMENT {
        HostFaultKind::Alignment
    } else {
        HostFaultKind::Access
    };

    let state_pc = loop {
        let action = process.backend.resolve_fault(
            native.pc,
            fault_kind,
            &NativeMachine { context: native },
        );
        match action {
            FaultAction::Redirect { host_pc } => {
                native.pc = host_pc;
                return true;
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
                return true;
            }
            FaultAction::Recover { state_pc } => break state_pc,
            FaultAction::Busy => spin_loop(),
            FaultAction::Unhandled => {
                if matches!(
                    exception.exception_code,
                    EXCEPTION_BREAKPOINT | EXCEPTION_ILLEGAL_INSTRUCTION
                ) && unsafe { (native.pc as *const u32).read() } == GUEST_FAULT_TRAP
                {
                    publish_guest_exception(exception, &state.context, state.host_exception.take());
                    let entry = thread::entry_context();
                    if entry.is_null() {
                        return false;
                    }
                    unsafe {
                        core::ptr::copy_nonoverlapping(entry, native, 1);
                    }
                    return false;
                }
                if matches!(
                    exception.exception_code,
                    EXCEPTION_BREAKPOINT | EXCEPTION_ILLEGAL_INSTRUCTION
                ) && unsafe { (native.pc as *const u32).read() } == INTERRUPT_POLL
                {
                    let machine = NativeMachine { context: native };
                    let Ok(Some(site)) =
                        process
                            .backend
                            .recover_signal(native.pc, &machine, &mut state.context)
                    else {
                        return false;
                    };
                    state.context.runtime.exit =
                        ExitRecord::with_tag_rip(ExitTag::Debug, state.context.rip);
                    native.pc = site.host_return;
                    return true;
                }
                if exception.exception_code == EXCEPTION_ACCESS_VIOLATION
                    && process
                        .engine
                        .handle_smc_fault(exception.exception_information[1] as u64)
                        .is_some()
                {
                    return true;
                }
                return false;
            }
        }
    };

    let machine = NativeMachine { context: native };
    let Ok(Some(site)) = process
        .backend
        .recover_fault(state_pc, &machine, &mut state.context)
    else {
        return false;
    };

    if exception.exception_code == EXCEPTION_ACCESS_VIOLATION
        && matches!(site.kind, FaultKind::Memory { write: true, .. })
    {
        let fault_address = exception.exception_information[1] as u64;
        state.host_exception = None;
        state.context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::WriteFault, site.guest_ip);
        state.context.runtime.exit.arg0 = fault_address;
        state.context.runtime.fault =
            SynchronousFault::with_cause(TrapVector::Pf, ExceptionCause::MemoryProtection, 0b111);
        native.pc = site.host_return;
        return true;
    }

    state.context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, site.guest_ip);
    state.context.runtime.fault = match site.kind {
        FaultKind::Memory { write, .. } => {
            state.host_exception = Some(HostException::from_memory_fault(exception, write));
            state.context.runtime.exit.arg0 = exception.exception_information[1] as u64;
            SynchronousFault::with_cause(
                TrapVector::Pf,
                ExceptionCause::MemoryProtection,
                1 | (u16::from(write) << 1) | (1 << 2),
            )
        }
        FaultKind::Trap(fault) => {
            state.host_exception = None;
            fault
        }
    };
    native.pc = site.host_return;
    true
}

pub(crate) fn is_debug_service_trap(fault: SynchronousFault) -> bool {
    fault.trap_vector() == Some(TrapVector::Gp)
        && fault.error_code & 7 == 2
        && fault.error_code >> 3 == 0x2d
}

pub(crate) fn is_fast_fail(fault: SynchronousFault) -> bool {
    fault.trap_vector() == Some(TrapVector::Gp) && fault.error_code == (0x29 << 3) | 2
}

pub(crate) fn raise_fast_fail(context: &GuestContext) -> ! {
    const STATUS_STACK_BUFFER_OVERRUN: u32 = 0xc000_0409;
    let mut record: ExceptionRecord = unsafe { core::mem::zeroed() };
    record.exception_code = STATUS_STACK_BUFFER_OVERRUN;
    record.exception_flags = 1; // EXCEPTION_NONCONTINUABLE
    record.exception_address = context.rip as *mut core::ffi::c_void;
    record.number_parameters = 1;
    record.exception_information[0] = context.gpr[1] as u32 as usize;
    let wow64 = crate::ntdll::find_module(b"wow64.dll");
    let raise = if wow64.is_null() {
        core::ptr::null_mut()
    } else {
        crate::ntdll::find_export(wow64, c"Wow64RaiseException")
    };
    if !raise.is_null() {
        let raise: unsafe extern "system" fn(i32, *mut ExceptionRecord) -> i32 =
            unsafe { core::mem::transmute(raise) };
        unsafe { raise(0x29, &mut record) };
    } else {
        let native = thread::entry_context();
        if !native.is_null() {
            unsafe { NtRaiseException(&mut record, native, 0) };
        }
    }
    crate::ntdll::terminate_process(STATUS_STACK_BUFFER_OVERRUN)
}

unsafe extern "system" {
    fn NtRaiseException(
        record: *mut ExceptionRecord,
        context: *mut NativeContext,
        first_chance: i32,
    ) -> i32;
}

pub fn raise_guest_fault() -> ! {
    unsafe {
        cross86_wow64_raise_fault();
    }
    unreachable!()
}

fn publish_guest_exception(
    record: &mut ExceptionRecord,
    context: &GuestContext,
    host_exception: Option<HostException>,
) {
    record.exception_flags = 0;
    if let Some(host) = host_exception {
        record.exception_code = host.code;
        record.exception_address = context.rip as usize as *mut core::ffi::c_void;
        record.number_parameters = host.number_parameters;
        record.exception_information = host.information;
        return;
    }
    let fault = context.runtime.fault;
    let vector = fault.trap_vector().unwrap_or(TrapVector::Ud);
    let address = match vector {
        TrapVector::Bp => context.rip.wrapping_sub(1),
        _ => context.rip,
    };
    record.exception_address = address as usize as *mut core::ffi::c_void;
    record.number_parameters = 0;
    record.exception_information = [0; 15];
    record.exception_code = match vector {
        TrapVector::De => EXCEPTION_INT_DIVIDE_BY_ZERO,
        TrapVector::Db => EXCEPTION_SINGLE_STEP,
        TrapVector::Bp => {
            record.number_parameters = 1;
            record.exception_information[0] = 0;
            EXCEPTION_BREAKPOINT
        }
        TrapVector::Of => EXCEPTION_INT_OVERFLOW,
        TrapVector::Br => EXCEPTION_ARRAY_BOUNDS_EXCEEDED,
        TrapVector::Ud => EXCEPTION_ILLEGAL_INSTRUCTION,
        TrapVector::Ss => EXCEPTION_STACK_OVERFLOW,
        TrapVector::Gp => {
            if fault.error_code & 7 == 2 && fault.error_code >> 3 == 0x2c {
                STATUS_ASSERTION_FAILURE
            } else if is_debug_service_trap(fault) {
                record.number_parameters = 1;
                record.exception_information[0] = context.gpr[0] as u32 as usize;
                EXCEPTION_BREAKPOINT
            } else {
                EXCEPTION_PRIV_INSTRUCTION
            }
        }
        TrapVector::Pf => {
            record.number_parameters = 2;
            let access = if fault.error_code & (1 << 1) != 0 {
                EXCEPTION_WRITE_FAULT
            } else if fault.error_code & (1 << 4) != 0 {
                EXCEPTION_EXECUTE_FAULT
            } else {
                EXCEPTION_READ_FAULT
            };
            record.exception_information[0] = access;
            record.exception_information[1] =
                if access == EXCEPTION_EXECUTE_FAULT && context.runtime.exit.arg0 == 0 {
                    context.rip as usize
                } else {
                    context.runtime.exit.arg0 as usize
                };
            EXCEPTION_ACCESS_VIOLATION
        }
        TrapVector::Mf => match fault.exception_cause() {
            Some(ExceptionCause::Unspecified) | None => EXCEPTION_FLT_STACK_CHECK,
            cause => floating_exception(cause),
        },
        TrapVector::Ac => EXCEPTION_DATATYPE_MISALIGNMENT,
        TrapVector::Xm => floating_exception(fault.exception_cause()),
    };
}

fn floating_exception(cause: Option<ExceptionCause>) -> u32 {
    match cause {
        Some(ExceptionCause::FloatingDivideByZero) => EXCEPTION_FLT_DIVIDE_BY_ZERO,
        Some(ExceptionCause::FloatingOverflow) => EXCEPTION_FLT_OVERFLOW,
        Some(ExceptionCause::FloatingUnderflow) => EXCEPTION_FLT_UNDERFLOW,
        Some(ExceptionCause::FloatingInexact) => EXCEPTION_FLT_INEXACT_RESULT,
        Some(ExceptionCause::FloatingDenormal) => EXCEPTION_FLT_DENORMAL_OPERAND,
        Some(ExceptionCause::FloatingInvalid | ExceptionCause::Unspecified) | None => {
            EXCEPTION_FLT_INVALID_OPERATION
        }
        Some(
            ExceptionCause::DebugBreakpoint
            | ExceptionCause::DebugSingleStep
            | ExceptionCause::MemoryUnmapped
            | ExceptionCause::MemoryProtection
            | ExceptionCause::MemoryAlignment
            | ExceptionCause::MemoryAddress
            | ExceptionCause::MemoryObject,
        ) => EXCEPTION_FLT_DENORMAL_OPERAND,
    }
}

unsafe extern "C" {
    fn cross86_wow64_raise_fault();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_record() -> ExceptionRecord {
        ExceptionRecord {
            exception_code: 0,
            exception_flags: 0,
            exception_record: core::ptr::null_mut(),
            exception_address: core::ptr::null_mut(),
            number_parameters: 0,
            exception_information: [0; 15],
        }
    }

    #[test]
    fn preserves_stack_overflow_and_guard_page_host_exceptions() {
        let mut context = GuestContext::default();
        context.rip = 0x1000_4321;

        for (code, write, addr) in [
            (EXCEPTION_STACK_OVERFLOW, true, 0x0003_1e20_usize),
            (STATUS_GUARD_PAGE_VIOLATION, false, 0x0040_0000_usize),
            (EXCEPTION_IN_PAGE_ERROR, false, 0x0050_1000_usize),
        ] {
            let mut incoming = empty_record();
            incoming.exception_code = code;
            incoming.number_parameters = if code == EXCEPTION_IN_PAGE_ERROR {
                3
            } else {
                2
            };
            incoming.exception_information[0] = usize::from(!write);
            incoming.exception_information[1] = addr;
            incoming.exception_information[2] = 0xc000_009c;

            let host = HostException::from_memory_fault(&incoming, write);
            let mut out = empty_record();
            publish_guest_exception(&mut out, &context, Some(host));

            assert_eq!(out.exception_code, code);
            assert_eq!(out.exception_address as usize, 0x1000_4321);
            assert_eq!(out.exception_information[0], usize::from(write));
            assert_eq!(out.exception_information[1], addr);
            if code == EXCEPTION_IN_PAGE_ERROR {
                assert_eq!(out.number_parameters, 3);
                assert_eq!(out.exception_information[2], 0xc000_009c);
            }
        }
    }

    #[test]
    fn generated_execute_page_fault_reports_execute_access_and_rip() {
        let mut context = GuestContext::default();
        context.rip = 0x1234_5678;
        context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, context.rip);
        context.runtime.fault =
            SynchronousFault::with_cause(TrapVector::Pf, ExceptionCause::MemoryProtection, 1 << 4);

        let mut out = empty_record();
        publish_guest_exception(&mut out, &context, None);

        assert_eq!(out.exception_code, EXCEPTION_ACCESS_VIOLATION);
        assert_eq!(out.number_parameters, 2);
        assert_eq!(out.exception_information[0], EXCEPTION_EXECUTE_FAULT);
        assert_eq!(out.exception_information[1], 0x1234_5678);
    }

    #[test]
    fn generated_int2c_and_int2d_map_to_assertion_and_breakpoint() {
        let mut context = GuestContext::default();
        context.rip = 0x2000;
        context.runtime.fault = SynchronousFault::with_cause(
            TrapVector::Gp,
            ExceptionCause::Unspecified,
            (0x2c << 3) | 2,
        );
        let mut out = empty_record();
        publish_guest_exception(&mut out, &context, None);
        assert_eq!(out.exception_code, STATUS_ASSERTION_FAILURE);
        assert_eq!(out.exception_address as usize, 0x2000);
        assert_eq!(out.number_parameters, 0);

        context.rip = 0x2003;
        context.gpr[0] = 0x1122_3344_5566_7788;
        context.runtime.fault = SynchronousFault::with_cause(
            TrapVector::Gp,
            ExceptionCause::Unspecified,
            (0x2d << 3) | 2,
        );
        assert!(is_debug_service_trap(context.runtime.fault));
        let mut out = empty_record();
        publish_guest_exception(&mut out, &context, None);
        assert_eq!(out.exception_code, EXCEPTION_BREAKPOINT);
        assert_eq!(out.exception_address as usize, 0x2003);
        assert_eq!(out.number_parameters, 1);
        assert_eq!(out.exception_information[0], 0x5566_7788);
    }
}
