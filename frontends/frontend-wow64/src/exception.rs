use core::hint::spin_loop;

use backend_aarch64::{FaultAction, FaultKind, MachineState};
use runtime::execution::{ExitRecord, ExitTag};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};

use crate::abi::{ExceptionRecord, NativeContext};
use crate::{process, thread};

const EXCEPTION_ACCESS_VIOLATION: u32 = 0xc000_0005;
const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;
const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xc000_001d;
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

pub fn reset(exception: &ExceptionRecord, native: &mut NativeContext) -> bool {
    let Some(process) = process::get() else {
        return false;
    };
    let Some(state) = thread::current() else {
        return false;
    };

    let state_pc = loop {
        match process.backend.resolve_fault(native.pc) {
            FaultAction::Redirect { host_pc } => {
                native.pc = host_pc;
                return true;
            }
            FaultAction::Recover { state_pc } => break state_pc,
            FaultAction::Busy => spin_loop(),
            FaultAction::Unhandled => {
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
        FaultKind::FloatingPoint => SynchronousFault::simd_fp(
            runtime::context::fpsr_status_from_mxcsr(state.context.mxcsr),
        ),
        FaultKind::Trap(fault) => fault,
    };
    native.pc = site.host_return;
    true
}
