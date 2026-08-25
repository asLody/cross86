use core::hint::spin_loop;

use backend_aarch64::{FaultAction, FaultKind, HostFaultKind, MachineState};
use runtime::context::GuestContext;
use runtime::execution::{ExitRecord, ExitTag};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};

use crate::abi::{ExceptionRecord, NativeContext};
use crate::{process, thread};

const EXCEPTION_ACCESS_VIOLATION: u32 = 0xc000_0005;
const EXCEPTION_ARRAY_BOUNDS_EXCEEDED: u32 = 0xc000_008c;
const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;
const EXCEPTION_DATATYPE_MISALIGNMENT: u32 = 0x8000_0002;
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
const EXCEPTION_STACK_OVERFLOW: u32 = 0xc000_00fd;
const EXCEPTION_SINGLE_STEP: u32 = 0x8000_0004;
const GUEST_FAULT_TRAP: u32 = 0xd420_0000 | (0xc0df << 5);
const INTERRUPT_POLL: u32 = 0xd420_0000 | (0xcafe << 5);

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

    fn stack_pointer(&self) -> Option<u64> {
        Some(self.context.sp)
    }

    fn fpsr(&self) -> Option<u32> {
        Some(self.context.fpsr)
    }

    fn vector(&self, index: u8) -> Option<[u8; 16]> {
        self.context.v.get(index as usize).copied()
    }

    fn memory_u64(&self, address: u64) -> Option<u64> {
        (address != 0).then(|| unsafe { (address as *const u64).read_unaligned() })
    }
}

pub fn reset(exception: &mut ExceptionRecord, native: &mut NativeContext) -> bool {
    let Some(process) = process::get() else {
        return false;
    };
    let Some(state) = thread::current() else {
        return false;
    };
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
                if exception.exception_code == EXCEPTION_ILLEGAL_INSTRUCTION
                    && unsafe { (native.pc as *const u32).read() } == GUEST_FAULT_TRAP
                {
                    publish_guest_exception(exception, &state.context);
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
            state.context.runtime.exit.arg0 = exception.exception_information[1] as u64;
            SynchronousFault::with_cause(
                TrapVector::Pf,
                ExceptionCause::MemoryProtection,
                1 | (u16::from(write) << 1) | (1 << 2),
            )
        }
        FaultKind::FloatingPoint { active } => SynchronousFault::simd_fp(active),
        FaultKind::Trap(fault) => fault,
    };
    native.pc = site.host_return;
    true
}

pub fn raise_guest_fault() -> ! {
    unsafe {
        cross86_wow64_raise_fault();
    }
    unreachable!()
}

fn publish_guest_exception(record: &mut ExceptionRecord, context: &GuestContext) {
    let fault = context.runtime.fault;
    let vector = fault.trap_vector().unwrap_or(TrapVector::Ud);
    record.exception_flags = 0;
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
        TrapVector::Gp => EXCEPTION_PRIV_INSTRUCTION,
        TrapVector::Pf => {
            record.number_parameters = 2;
            record.exception_information[0] = usize::from(fault.error_code & (1 << 1) != 0);
            record.exception_information[1] = context.runtime.exit.arg0 as usize;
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
