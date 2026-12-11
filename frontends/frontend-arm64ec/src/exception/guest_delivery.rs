use core::ffi::c_void;
use core::mem::size_of;
use core::ptr;

use backend_aarch64::FaultKind;
use runtime::context::GuestContext;
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};

use super::{
    Arm64Context, EXCEPTION_ACCESS_VIOLATION, EXCEPTION_DATATYPE_MISALIGNMENT,
    EXCEPTION_STACK_OVERFLOW, EXCEPTION_WRITE_FAULT, ExceptionRecord,
};
use crate::abi::{Arm64EcContext, CONTEXT_GPRS, CONTEXT_RIP, current_cpu_area};
use crate::process;
use crate::thread::{self, ThreadState};

const CONTEXT_ARM64_FULL: u32 = 0x0040_0007;
const CONTEXT_ARM64_FEX_YMMSTATE: u32 = 0x0040_0040;

const EXCEPTION_ARRAY_BOUNDS_EXCEEDED: u32 = 0xc000_008c;
const EXCEPTION_FLT_DENORMAL_OPERAND: u32 = 0xc000_008d;
const EXCEPTION_FLT_DIVIDE_BY_ZERO: u32 = 0xc000_008e;
const EXCEPTION_FLT_INEXACT_RESULT: u32 = 0xc000_008f;
const EXCEPTION_FLT_INVALID_OPERATION: u32 = 0xc000_0090;
const EXCEPTION_FLT_OVERFLOW: u32 = 0xc000_0091;
const EXCEPTION_FLT_STACK_CHECK: u32 = 0xc000_0092;
const EXCEPTION_FLT_UNDERFLOW: u32 = 0xc000_0093;
const EXCEPTION_INT_DIVIDE_BY_ZERO: u32 = 0xc000_0094;
const EXCEPTION_INT_OVERFLOW: u32 = 0xc000_0095;
const EXCEPTION_PRIV_INSTRUCTION: u32 = 0xc000_0096;
const STATUS_ASSERTION_FAILURE: u32 = 0xc000_0420;
const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;
const EXCEPTION_SINGLE_STEP: u32 = 0x8000_0004;
const STATUS_EMULATION_SYSCALL: u32 = 0x4000_0039;
const STATUS_STACK_BUFFER_OVERRUN: u32 = 0xc000_0409;

const EXCEPTION_READ_FAULT: usize = 0;
const EXCEPTION_EXECUTE_FAULT: usize = 8;

const RFLAGS_CF: u64 = 1 << 0;
const RFLAGS_TF: u64 = 1 << 8;
const RFLAGS_ZF: u64 = 1 << 6;
const RFLAGS_SF: u64 = 1 << 7;
const RFLAGS_OF: u64 = 1 << 11;

#[repr(C)]
struct ExceptionPointers {
    record: *mut ExceptionRecord,
    context: *mut Arm64EcContext,
}

#[derive(Copy, Clone)]
pub(super) struct GuestException {
    record: ExceptionRecord,
    context_pc_delta: i64,
    should_set_rf: bool,
}

impl GuestException {
    pub(super) const fn current(record: ExceptionRecord) -> Self {
        Self {
            record,
            context_pc_delta: 0,
            should_set_rf: false,
        }
    }
}

#[repr(C, align(16))]
struct GuestExceptionFrame {
    context: Arm64Context,
    extended_context_pad: [u64; 4],
    record: ExceptionRecord,
    alignment: u64,
    redzone: [u64; 2],
}

pub(crate) fn debug_service_skip_len(fault: SynchronousFault, guest: &GuestContext) -> Option<u64> {
    if fault.trap_vector() == Some(TrapVector::Gp)
        && fault.error_code & 7 == 2
        && fault.error_code >> 3 == 0x2d
        && matches!(guest.gpr[0], 1 | 3 | 4 | 5)
    {
        Some(u64::from(guest.runtime.exit.reserved.max(2)) + 1)
    } else {
        None
    }
}

pub(crate) fn is_fast_fail(fault: SynchronousFault) -> bool {
    fault.trap_vector() == Some(TrapVector::Gp) && fault.error_code == (0x29 << 3) | 2
}

pub(crate) fn raise_fast_fail(guest: &GuestContext) -> ! {
    use crate::abi::{
        CONTEXT_AMD64_CONTROL, CONTEXT_AMD64_INTEGER, CONTEXT_CS, CONTEXT_EFLAGS, CONTEXT_FLAGS,
        CONTEXT_SS,
    };

    let mut record = ExceptionRecord::empty();
    record.exception_code = STATUS_STACK_BUFFER_OVERRUN;
    record.exception_flags = 1; // EXCEPTION_NONCONTINUABLE
    record.exception_address = guest.rip as *mut c_void;
    record.number_parameters = 1;
    record.exception_information[0] = guest.gpr[1] as u32 as usize;
    let mut context = Arm64EcContext::zeroed();
    unsafe {
        context.write_u32(CONTEXT_FLAGS, CONTEXT_AMD64_CONTROL | CONTEXT_AMD64_INTEGER);
        for (&offset, &value) in CONTEXT_GPRS.iter().zip(&guest.gpr) {
            context.write_u64(offset, value);
        }
        context.write_u64(CONTEXT_RIP, guest.rip);
        context.write_u32(CONTEXT_EFLAGS, guest.reconstruct_rflags() as u32);
        context.write_u16(CONTEXT_CS, guest.cs);
        context.write_u16(CONTEXT_SS, guest.ss);
        NtRaiseException(&mut record, &mut context, 0);
    }
    crate::ntdll::terminate_process(STATUS_STACK_BUFFER_OVERRUN as i32)
}

unsafe extern "system" {
    fn NtRaiseException(
        record: *mut ExceptionRecord,
        context: *mut Arm64EcContext,
        first_chance: i32,
    ) -> i32;
}

pub(crate) fn prepare_guest_fault(state: &mut ThreadState, fault: SynchronousFault) -> u64 {
    let process = process::get().unwrap_or_else(|| panic!("ARM64EC process is not initialized"));
    assert_ne!(
        process.exception_dispatcher, 0,
        "ARM64EC exception dispatcher is unavailable"
    );
    assert!(fault.is_generated(), "guest fault metadata is missing");

    let mut exception = record_for_generated(ExceptionRecord::empty(), fault, &state.context);
    if fault.trap_vector() == Some(TrapVector::Pf) {
        exception.record.exception_code = EXCEPTION_ACCESS_VIOLATION;
        exception.record.number_parameters = 2;
        exception.record.exception_information[0] = if fault.error_code & (1 << 1) != 0 {
            EXCEPTION_WRITE_FAULT
        } else if fault.error_code & (1 << 4) != 0 {
            EXCEPTION_EXECUTE_FAULT
        } else {
            EXCEPTION_READ_FAULT
        };
        exception.record.exception_information[1] = generated_page_fault_address(
            exception.record.exception_information[0],
            state.context.runtime.exit.arg0 as usize,
            state.context.rip as usize,
        );
    }
    let (fpcr, fpsr) = current_fp_state();
    let frame_address = unsafe {
        write_exception_frame(
            state,
            state.context.gpr[4],
            exception.record,
            fpcr,
            fpsr,
            exception.context_pc_delta,
        )
        .unwrap_or_else(|| panic!("guest exception stack underflow"))
    };
    let mut handler_eflags = state.context.reconstruct_rflags() as u32;
    if fault.trap_vector() == Some(TrapVector::Db) {
        handler_eflags &= !(RFLAGS_TF as u32);
        unsafe {
            (*(frame_address as *mut GuestExceptionFrame)).context.cpsr &= !(1 << 21);
        }
    }
    if exception.should_set_rf {
        handler_eflags |= crate::eflags_sideband::EFLAGS_RF_BIT;
    }
    crate::eflags_sideband::publish_exception_eflags(handler_eflags);
    state.context.rflags_system &= !RFLAGS_TF;
    state.context.gpr[4] = frame_address;
    process.exception_dispatcher as u64
}

fn generated_page_fault_address(access: usize, reported: usize, rip: usize) -> usize {
    if access == EXCEPTION_EXECUTE_FAULT && reported == 0 {
        rip
    } else {
        reported
    }
}

pub(crate) fn prepare_syscall(state: &mut ThreadState, instruction_len: u64) -> Option<u64> {
    let process = process::get()?;
    if process.exception_dispatcher == 0 {
        return None;
    }
    let mut record = ExceptionRecord::empty();
    record.exception_code = STATUS_EMULATION_SYSCALL;
    record.exception_address = state.context.rip as *mut c_void;
    let (fpcr, fpsr) = current_fp_state();
    let area = unsafe { current_cpu_area().as_ref()? };
    let frame_address = unsafe {
        write_exception_frame(
            state,
            area.emulator_stack_base,
            record,
            fpcr,
            fpsr,
            instruction_len as i64,
        )?
    };
    if crate::ntdll::uses_wine_synchronous_notifications() {
        state.wine_syscall_resume = Some((
            state.context.rip.wrapping_add(instruction_len),
            state.context.gpr[4],
        ));
    }
    state.context.gpr[4] = frame_address;
    Some(process.exception_dispatcher as u64)
}

pub(super) fn record_for_fault(
    mut record: ExceptionRecord,
    state: &ThreadState,
    kind: FaultKind,
) -> GuestException {
    let guest = &state.context;
    record.exception_address = guest.rip as *mut c_void;
    match kind {
        FaultKind::Memory { write, .. } => {
            record.number_parameters = 2;
            record.exception_information[0] = if write {
                EXCEPTION_WRITE_FAULT
            } else {
                EXCEPTION_READ_FAULT
            };
            GuestException::current(record)
        }
        FaultKind::Trap(fault) => record_for_generated(record, fault, guest),
    }
}

fn record_for_generated(
    mut record: ExceptionRecord,
    fault: SynchronousFault,
    guest: &GuestContext,
) -> GuestException {
    record.exception_flags = 0;
    record.number_parameters = 0;
    let vector = fault.trap_vector().unwrap_or(TrapVector::Ud);
    let pc_delta = match vector {
        TrapVector::Bp => -1,
        TrapVector::Gp if fault.error_code == (0x2d << 3) | 2 => {
            i64::from(guest.runtime.exit.reserved.max(2))
        }
        _ => 0,
    };
    record.exception_address = guest.rip.wrapping_add_signed(pc_delta) as usize as *mut c_void;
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
        TrapVector::Ud => super::EXCEPTION_ILLEGAL_INSTRUCTION,
        TrapVector::Ss => EXCEPTION_STACK_OVERFLOW,
        TrapVector::Gp => {
            if fault.error_code & 7 == 2 && fault.error_code >> 3 == 0x2c {
                STATUS_ASSERTION_FAILURE
            } else if fault.error_code & 7 == 2 && fault.error_code >> 3 == 0x2d {
                record.number_parameters = 1;
                record.exception_information[0] = guest.gpr[0] as usize;
                EXCEPTION_BREAKPOINT
            } else {
                EXCEPTION_PRIV_INSTRUCTION
            }
        }
        TrapVector::Pf => {
            record.number_parameters = 2;
            record.exception_information[0] = EXCEPTION_EXECUTE_FAULT;
            record.exception_information[1] = guest.rip as usize;
            EXCEPTION_ACCESS_VIOLATION
        }
        TrapVector::Mf => match fault.exception_cause() {
            Some(ExceptionCause::Unspecified) | None => EXCEPTION_FLT_STACK_CHECK,
            cause => floating_exception(cause),
        },
        TrapVector::Ac => EXCEPTION_DATATYPE_MISALIGNMENT,
        TrapVector::Xm => floating_exception(fault.exception_cause()),
    };
    GuestException {
        record,
        context_pc_delta: pc_delta,
        should_set_rf: crate::eflags_sideband::should_set_resume_flag(fault),
    }
}

fn floating_exception(cause: Option<ExceptionCause>) -> u32 {
    match cause {
        Some(ExceptionCause::FloatingInvalid) => EXCEPTION_FLT_INVALID_OPERATION,
        Some(ExceptionCause::FloatingDivideByZero) => EXCEPTION_FLT_DIVIDE_BY_ZERO,
        Some(ExceptionCause::FloatingOverflow) => EXCEPTION_FLT_OVERFLOW,
        Some(ExceptionCause::FloatingUnderflow) => EXCEPTION_FLT_UNDERFLOW,
        Some(ExceptionCause::FloatingInexact) => EXCEPTION_FLT_INEXACT_RESULT,
        Some(ExceptionCause::FloatingDenormal) => EXCEPTION_FLT_DENORMAL_OPERAND,
        _ => EXCEPTION_FLT_DENORMAL_OPERAND,
    }
}

pub(crate) fn install_continue_handler() -> usize {
    unsafe { RtlAddVectoredContinueHandler(0, cross86_continue_handler) as usize }
}

pub(crate) fn remove_continue_handler(handler: usize) {
    if handler != 0 {
        unsafe {
            RtlRemoveVectoredContinueHandler(handler as *mut c_void);
        }
    }
}

unsafe extern "system" fn cross86_continue_handler(pointers: *mut ExceptionPointers) -> i32 {
    let Some(pointers) = (unsafe { pointers.as_mut() }) else {
        return 0;
    };
    let Some(context) = (unsafe { pointers.context.as_mut() }) else {
        return 0;
    };
    let (code, address) = unsafe {
        pointers
            .record
            .as_ref()
            .map(|record| {
                (
                    record.exception_code as u64,
                    record.exception_address as u64,
                )
            })
            .unwrap_or((0, 0))
    };
    let rip = unsafe { context.read_u64(CONTEXT_RIP) };
    let rsp = unsafe { context.read_u64(CONTEXT_GPRS[4]) };
    let cpu_area = current_cpu_area();
    let Some(state) = (unsafe { thread::from_cpu_area(cpu_area) }) else {
        crate::perf_map::log_transfer_event(
            b"continue_handler_no_state",
            &[code, address, rip, rsp],
        );
        return 0;
    };
    let redirected = state.redirect_exception_continue(context);
    crate::perf_map::log_transfer_event(
        b"continue_handler",
        &[code, address, rip, rsp, u64::from(redirected)],
    );
    0
}

pub(super) unsafe fn set_guest_exception_context(
    dispatcher: usize,
    state: &mut ThreadState,
    native: &mut Arm64Context,
    exception: GuestException,
) -> bool {
    if dispatcher == 0 {
        return false;
    }
    let Some(frame_address) = (unsafe {
        write_exception_frame(
            state,
            state.context.gpr[4],
            exception.record,
            native.fpcr,
            native.fpsr,
            exception.context_pc_delta,
        )
    }) else {
        return false;
    };
    let mut handler_eflags = state.context.reconstruct_rflags() as u32;
    if exception.record.exception_code == EXCEPTION_SINGLE_STEP {
        handler_eflags &= !(RFLAGS_TF as u32);
    }
    if exception.should_set_rf {
        handler_eflags |= crate::eflags_sideband::EFLAGS_RF_BIT;
    }
    crate::eflags_sideband::publish_exception_eflags(handler_eflags);
    state.context.rflags_system &= !RFLAGS_TF;
    native.sp = frame_address;
    native.pc = dispatcher as u64;
    true
}

unsafe fn write_exception_frame(
    state: &mut ThreadState,
    stack_top: u64,
    record: ExceptionRecord,
    fpcr: u32,
    fpsr: u32,
    guest_pc_delta: i64,
) -> Option<u64> {
    if !is_canonical_x64(stack_top) {
        return None;
    }
    let stack_top = stack_top & !63;
    let frame_address = stack_top.checked_sub(size_of::<GuestExceptionFrame>() as u64)?;
    let frame = frame_address as *mut GuestExceptionFrame;
    unsafe {
        ptr::write_bytes(frame, 0, 1);
        write_guest_context(&mut (*frame).context, &state.context, fpcr, fpsr);
        (*frame).context.pc = (*frame).context.pc.wrapping_add_signed(guest_pc_delta);
        (*frame).record = record;
    }
    if !crate::eflags_sideband::is_enabled() {
        state.save_exception(unsafe { (*frame).context.pc }, unsafe {
            (*frame).context.sp
        });
    }
    let mut log_values = [0_u64; 7 + runtime::context::GPR_COUNT];
    log_values[..7].copy_from_slice(&[
        record.exception_code as u64,
        record.exception_address as u64,
        record.exception_information[0] as u64,
        record.exception_information[1] as u64,
        frame_address,
        unsafe { (*frame).context.pc },
        unsafe { (*frame).context.sp },
    ]);
    log_values[7..].copy_from_slice(&state.context.gpr);
    crate::perf_map::log_transfer_event(b"exception_frame", &log_values);
    Some(frame_address)
}

#[inline]
const fn is_canonical_x64(address: u64) -> bool {
    let upper = address >> 48;
    upper == 0 || upper == u16::MAX as u64
}

pub(super) fn write_guest_context(
    native: &mut Arm64Context,
    guest: &GuestContext,
    fpcr: u32,
    fpsr: u32,
) {
    unsafe {
        ptr::write_bytes(native, 0, 1);
    }
    native.context_flags = CONTEXT_ARM64_FULL;
    if process::get().is_some_and(|process| process.processor_info.avx2_available()) {
        native.context_flags |= CONTEXT_ARM64_FEX_YMMSTATE;
    }
    native.x[8] = guest.gpr[0];
    native.x[0] = guest.gpr[1];
    native.x[1] = guest.gpr[2];
    native.x[27] = guest.gpr[3];
    native.sp = guest.gpr[4];
    native.x[29] = guest.gpr[5];
    native.x[25] = guest.gpr[6];
    native.x[26] = guest.gpr[7];
    native.x[2] = guest.gpr[8];
    native.x[3] = guest.gpr[9];
    native.x[4] = guest.gpr[10];
    native.x[5] = guest.gpr[11];
    native.x[19] = guest.gpr[12];
    native.x[20] = guest.gpr[13];
    native.x[21] = guest.gpr[14];
    native.x[22] = guest.gpr[15];
    native.pc = guest.rip;

    native.v[..16].copy_from_slice(&guest.xmm);
    native.v[16..].copy_from_slice(&guest.ymm_hi_values());
    pack_x87(native, guest);

    let rflags = guest.reconstruct_rflags();
    native.cpsr = ((rflags & RFLAGS_TF != 0) as u32) << 21
        | ((rflags & RFLAGS_OF != 0) as u32) << 28
        | ((rflags & RFLAGS_CF != 0) as u32) << 29
        | ((rflags & RFLAGS_ZF != 0) as u32) << 30
        | ((rflags & RFLAGS_SF != 0) as u32) << 31;
    native.fpcr = fpcr;
    native.fpsr = fpsr;
}

fn pack_x87(native: &mut Arm64Context, guest: &GuestContext) {
    let mut signif = [0_u64; 8];
    let mut signexp = [0_u16; 8];
    for slot in 0..8 {
        if guest.x87_precise_valid & (1 << slot) != 0 {
            signif[slot] = guest.x87_precise_signif[slot];
            signexp[slot] = guest.x87_precise_signexp[slot];
        } else {
            (signif[slot], signexp[slot]) = f64_to_ext80(guest.x87_stack[slot]);
        }
    }

    native.x[30] = signif[0];
    native.x[6] = signif[1];
    native.x[7] = signif[2];
    native.x[9] = signif[3];
    native.x[10] = signif[4];
    native.x[11] = signif[5];
    native.x[12] = signif[6];
    native.x[15] = signif[7];
    native.x[16] = u64::from(signexp[0])
        | u64::from(signexp[1]) << 16
        | u64::from(signexp[2]) << 32
        | u64::from(signexp[3]) << 48;
    native.x[17] = u64::from(signexp[4])
        | u64::from(signexp[5]) << 16
        | u64::from(signexp[6]) << 32
        | u64::from(signexp[7]) << 48;
}

fn f64_to_ext80(bits: u64) -> (u64, u16) {
    let sign = ((bits >> 63) as u16) << 15;
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    match exponent {
        0 if fraction == 0 => (0, sign),
        0 => {
            let leading = 63 - fraction.leading_zeros();
            let unbiased = leading as i32 - 1074;
            (fraction << (63 - leading), sign | (unbiased + 16383) as u16)
        }
        0x7ff => (0x8000_0000_0000_0000 | fraction << 11, sign | 0x7fff),
        _ => (
            0x8000_0000_0000_0000 | fraction << 11,
            sign | (exponent - 1023 + 16383) as u16,
        ),
    }
}

fn current_fp_state() -> (u32, u32) {
    let fpcr: u64;
    let fpsr: u64;
    unsafe {
        core::arch::asm!(
            "mrs {fpcr}, fpcr",
            "mrs {fpsr}, fpsr",
            fpcr = out(reg) fpcr,
            fpsr = out(reg) fpsr,
            options(nomem, nostack, preserves_flags)
        );
    }
    (fpcr as u32, fpsr as u32)
}

const _: () = {
    assert!(size_of::<GuestExceptionFrame>() == 0x460);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_breakpoint_uses_faulting_byte_and_adjusted_context_pc() {
        let mut guest = GuestContext::default();
        guest.rip = 0x1001;
        let fault = SynchronousFault::with_cause(TrapVector::Bp, ExceptionCause::Unspecified, 0);

        let exception = record_for_generated(ExceptionRecord::empty(), fault, &guest);

        assert_eq!(exception.record.exception_code, EXCEPTION_BREAKPOINT);
        assert_eq!(exception.record.exception_address as usize, 0x1000);
        assert_eq!(exception.context_pc_delta, -1);
        assert_eq!(exception.record.number_parameters, 1);
        assert!(!exception.should_set_rf);
    }

    #[test]
    fn generated_int2c_maps_to_assertion_failure_without_rf() {
        let mut guest = GuestContext::default();
        guest.rip = 0x2000;
        let fault = SynchronousFault::with_cause(
            TrapVector::Gp,
            ExceptionCause::Unspecified,
            (0x2c << 3) | 2,
        );

        let exception = record_for_generated(ExceptionRecord::empty(), fault, &guest);

        assert_eq!(exception.record.exception_code, STATUS_ASSERTION_FAILURE);
        assert_eq!(exception.record.exception_address as usize, 0x2000);
        assert_eq!(exception.context_pc_delta, 0);
        assert_eq!(exception.record.number_parameters, 0);
        assert!(!exception.should_set_rf);
    }

    #[test]
    fn generated_int2d_maps_to_breakpoint_after_instruction() {
        let mut guest = GuestContext::default();
        guest.rip = 0x2000;
        guest.gpr[0] = 0x11faa0;
        let fault = SynchronousFault::with_cause(
            TrapVector::Gp,
            ExceptionCause::Unspecified,
            (0x2d << 3) | 2,
        );

        let exception = record_for_generated(ExceptionRecord::empty(), fault, &guest);

        assert_eq!(exception.record.exception_code, EXCEPTION_BREAKPOINT);
        assert_eq!(exception.record.exception_address as usize, 0x2002);
        assert_eq!(exception.context_pc_delta, 2);
        assert_eq!(exception.record.number_parameters, 1);
        assert_eq!(exception.record.exception_information[0], 0x11faa0);
        assert!(!exception.should_set_rf);
    }

    #[test]
    fn debug_service_skip_len_matches_windows_x64_silent_services() {
        let int2d = SynchronousFault::with_cause(
            TrapVector::Gp,
            ExceptionCause::Unspecified,
            (0x2d << 3) | 2,
        );
        let int2c = SynchronousFault::with_cause(
            TrapVector::Gp,
            ExceptionCause::Unspecified,
            (0x2c << 3) | 2,
        );
        let priv_gp = SynchronousFault::with_cause(TrapVector::Gp, ExceptionCause::Unspecified, 0);
        let mut guest = GuestContext::default();

        for silent_service in [1_u64, 3, 4, 5] {
            guest.gpr[0] = silent_service;
            assert_eq!(debug_service_skip_len(int2d, &guest), Some(3));
            assert_eq!(debug_service_skip_len(int2c, &guest), None);
            assert_eq!(debug_service_skip_len(priv_gp, &guest), None);
        }

        for raising_service in [0_u64, 2, 6, 0x11faa0] {
            guest.gpr[0] = raising_service;
            assert_eq!(debug_service_skip_len(int2d, &guest), None);
        }
    }

    #[test]
    fn generated_privileged_gp_requests_resume_flag() {
        let mut guest = GuestContext::default();
        guest.rip = 0x3000;
        let fault = SynchronousFault::with_cause(TrapVector::Gp, ExceptionCause::Unspecified, 0);

        let exception = record_for_generated(ExceptionRecord::empty(), fault, &guest);

        assert_eq!(exception.record.exception_code, EXCEPTION_PRIV_INSTRUCTION);
        assert_eq!(exception.record.exception_address as usize, 0x3000);
        assert!(exception.should_set_rf);
    }

    #[test]
    fn generated_execute_fault_falls_back_to_guest_rip() {
        assert_eq!(
            generated_page_fault_address(EXCEPTION_EXECUTE_FAULT, 0, 0x4E1C),
            0x4E1C
        );
        assert_eq!(
            generated_page_fault_address(EXCEPTION_EXECUTE_FAULT, 0x5000, 0x4FF8),
            0x5000
        );
        assert_eq!(
            generated_page_fault_address(EXCEPTION_READ_FAULT, 0, 0x4E1C),
            0
        );
    }

    #[test]
    fn canonical_stack_check_accepts_both_x64_halves() {
        assert!(is_canonical_x64(0x0000_7fff_ffff_ffff));
        assert!(is_canonical_x64(0xffff_8000_0000_0000));
        assert!(!is_canonical_x64(0x0001_0000_0000_0000));
        assert!(!is_canonical_x64(0xfffe_ffff_ffff_ffff));
    }

    #[test]
    fn ext80_sidecar_preserves_basic_ieee_classes() {
        assert_eq!(f64_to_ext80(0.0_f64.to_bits()), (0, 0));
        assert_eq!(f64_to_ext80((-0.0_f64).to_bits()), (0, 0x8000));
        assert_eq!(
            f64_to_ext80(1.0_f64.to_bits()),
            (0x8000_0000_0000_0000, 0x3fff)
        );
        assert_eq!(
            f64_to_ext80(f64::INFINITY.to_bits()),
            (0x8000_0000_0000_0000, 0x7fff)
        );
    }
}

unsafe extern "system" {
    fn RtlAddVectoredContinueHandler(
        first: u32,
        handler: unsafe extern "system" fn(*mut ExceptionPointers) -> i32,
    ) -> *mut c_void;
    fn RtlRemoveVectoredContinueHandler(handler: *mut c_void) -> u32;
}
