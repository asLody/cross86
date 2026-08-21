use core::ffi::c_void;
use core::hint::spin_loop;
use core::mem::{offset_of, size_of};
use core::ptr;

use backend_aarch64::{FaultAction, FaultKind, MachineState};
use runtime::context::GuestContext;
use runtime::execution::ExitTag;
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};

use crate::abi::{Arm64EcContext, CpuArea, current_cpu_area};
use crate::process;
use crate::thread::{self, CallbackGuard, ThreadState};

const STATUS_SUCCESS: i32 = 0;

const CONTEXT_ARM64_FULL: u32 = 0x0040_0007;
const CONTEXT_ARM64_FEX_YMMSTATE: u32 = 0x0040_0040;

const EXCEPTION_ACCESS_VIOLATION: u32 = 0xc000_0005;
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
const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xc000_001d;
const EXCEPTION_DATATYPE_MISALIGNMENT: u32 = 0x8000_0002;
const EXCEPTION_BREAKPOINT: u32 = 0x8000_0003;
const EXCEPTION_SINGLE_STEP: u32 = 0x8000_0004;
const STATUS_EMULATION_SYSCALL: u32 = 0x4000_0039;

const EXCEPTION_READ_FAULT: usize = 0;
const EXCEPTION_WRITE_FAULT: usize = 1;
const EXCEPTION_EXECUTE_FAULT: usize = 8;
const SUSPEND_TRAP: u32 = 0xd439_5fc0;

const RFLAGS_CF: u64 = 1 << 0;
const RFLAGS_TF: u64 = 1 << 8;
const RFLAGS_ZF: u64 = 1 << 6;
const RFLAGS_SF: u64 = 1 << 7;
const RFLAGS_OF: u64 = 1 << 11;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: *mut ExceptionRecord,
    exception_address: *mut c_void,
    number_parameters: u32,
    exception_information: [usize; 15],
}

#[repr(C)]
struct ExceptionPointers {
    record: *mut ExceptionRecord,
    context: *mut Arm64EcContext,
}

#[derive(Copy, Clone)]
struct GuestException {
    record: ExceptionRecord,
    context_pc_delta: i64,
}

impl GuestException {
    const fn current(record: ExceptionRecord) -> Self {
        Self {
            record,
            context_pc_delta: 0,
        }
    }
}

#[repr(C, align(16))]
pub struct Arm64Context {
    context_flags: u32,
    cpsr: u32,
    x: [u64; 31],
    sp: u64,
    pc: u64,
    v: [[u8; 16]; 32],
    fpcr: u32,
    fpsr: u32,
    debug: [u8; 0x78],
}

#[repr(C, align(16))]
struct GuestExceptionFrame {
    context: Arm64Context,
    extended_context_pad: [u64; 4],
    record: ExceptionRecord,
    alignment: u64,
    redzone: [u64; 2],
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
    if let Some(context) = unsafe { guest_context.as_mut() } {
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
        ResetAction::Continue => unsafe { continue_native(native) },
    }
}

enum ResetAction {
    Return(i32),
    Continue,
}

unsafe fn reset_inner(
    exception: &ExceptionRecord,
    native: &mut Arm64Context,
    area: &mut CpuArea,
    state: &mut ThreadState,
) -> ResetAction {
    if native.pc == ptr::addr_of!(ExitFunctionSuspendPoint) as u64 {
        native.pc = native.pc.wrapping_add(4);
        clear_suspend(area);
        return ResetAction::Continue;
    }
    if exception.exception_code == EXCEPTION_ACCESS_VIOLATION
        && exception.number_parameters >= 2
        && exception.exception_information[0] == EXCEPTION_WRITE_FAULT
        && crate::callret::recover_guard_fault(
            &mut state.context,
            &mut native.x[17],
            exception.exception_information[1] as u64,
        )
    {
        return ResetAction::Continue;
    }
    if exception.exception_code == EXCEPTION_ACCESS_VIOLATION
        && native.pc == ptr::addr_of!(cross86_dispatch_bitmap_load) as u64
    {
        native.pc = ptr::addr_of!(cross86_arm64ec_enter) as u64;
        return ResetAction::Continue;
    }
    if exception.exception_code == EXCEPTION_ACCESS_VIOLATION
        && native.pc == ptr::addr_of!(cross86_dynamic_bitmap_load) as u64
    {
        native.pc = native.x[10];
        return ResetAction::Continue;
    }
    if exception.exception_code == EXCEPTION_ACCESS_VIOLATION
        && native.pc == ptr::addr_of!(cross86_bitmap_word_load) as u64
    {
        native.pc = ptr::addr_of!(cross86_bitmap_word_missing) as u64;
        return ResetAction::Continue;
    }

    let Some(process) = process::get() else {
        return ResetAction::Return(STATUS_SUCCESS);
    };
    let machine = NativeMachineState { context: native };

    let state_pc = loop {
        match process.backend.resolve_fault(native.pc) {
            FaultAction::Redirect { host_pc } => {
                native.pc = host_pc;
                return ResetAction::Continue;
            }
            FaultAction::Recover { state_pc } => break Some(state_pc),
            FaultAction::Busy => spin_loop(),
            FaultAction::Unhandled => {
                if exception.exception_code == EXCEPTION_ACCESS_VIOLATION
                    && process
                        .engine
                        .handle_smc_fault(exception.exception_information[1] as u64)
                        .is_some()
                {
                    return ResetAction::Continue;
                }
                break None;
            }
        }
    };

    if let Some(state_pc) = state_pc {
        let Ok(Some(site)) = process
            .backend
            .recover_fault(state_pc, &machine, &mut state.context)
        else {
            return ResetAction::Return(STATUS_SUCCESS);
        };
        if exception.exception_code == EXCEPTION_ACCESS_VIOLATION
            && matches!(site.kind, FaultKind::Memory { write: true, .. })
        {
            let fault_address = exception.exception_information[1] as u64;
            state.context.runtime.exit =
                runtime::execution::ExitRecord::with_tag_rip(ExitTag::WriteFault, site.guest_ip);
            state.context.runtime.exit.arg0 = fault_address;
            state.context.runtime.fault = SynchronousFault::with_cause(
                TrapVector::Pf,
                ExceptionCause::MemoryProtection,
                0b111,
            );
            native.pc = site.host_return;
            return ResetAction::Continue;
        }
        let exception = record_for_fault(*exception, state, site.kind);
        return if unsafe {
            set_guest_exception_context(process.exception_dispatcher, state, native, exception)
        } {
            ResetAction::Continue
        } else {
            ResetAction::Return(STATUS_SUCCESS)
        };
    }

    let Ok(Some(_frame_bytes)) =
        process
            .backend
            .recover_signal(native.pc, &machine, &mut state.context)
    else {
        return ResetAction::Return(STATUS_SUCCESS);
    };
    if exception.exception_code == EXCEPTION_ILLEGAL_INSTRUCTION
        && unsafe { (native.pc as *const u32).read() } == SUSPEND_TRAP
    {
        let fpcr = native.fpcr;
        let fpsr = native.fpsr;
        write_guest_context(native, &state.context, fpcr, fpsr);
        area.in_simulation = 0;
        clear_suspend(area);
        return ResetAction::Continue;
    }
    if !emulator_stack_contains(area, native.sp) {
        return ResetAction::Return(STATUS_SUCCESS);
    }
    let mut record = *exception;
    record.exception_address = state.context.rip as *mut c_void;
    if unsafe {
        set_guest_exception_context(
            process.exception_dispatcher,
            state,
            native,
            GuestException::current(record),
        )
    } {
        ResetAction::Continue
    } else {
        ResetAction::Return(STATUS_SUCCESS)
    }
}

pub fn prepare_guest_fault(state: &mut ThreadState, fault: SynchronousFault) -> u64 {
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
            0
        };
        exception.record.exception_information[1] = state.context.runtime.exit.arg0 as usize;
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
    if fault.trap_vector() == Some(TrapVector::Db) {
        unsafe {
            (*(frame_address as *mut GuestExceptionFrame)).context.cpsr &= !(1 << 21);
        }
    }
    state.context.rflags_system &= !RFLAGS_TF;
    state.context.gpr[4] = frame_address;
    process.exception_dispatcher as u64
}

pub fn prepare_syscall(state: &mut ThreadState) -> Option<u64> {
    let process = process::get()?;
    if process.exception_dispatcher == 0 {
        return None;
    }
    let mut record = ExceptionRecord::empty();
    record.exception_code = STATUS_EMULATION_SYSCALL;
    record.exception_address = state.context.rip as *mut c_void;
    let (fpcr, fpsr) = current_fp_state();
    let area = unsafe { current_cpu_area().as_ref()? };
    let frame_address =
        unsafe { write_exception_frame(state, area.emulator_stack_base, record, fpcr, fpsr, 2)? };
    state.context.gpr[4] = frame_address;
    Some(process.exception_dispatcher as u64)
}

fn record_for_fault(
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
        FaultKind::FloatingPoint { active } => {
            record_for_generated(record, SynchronousFault::simd_fp(active), guest)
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
        TrapVector::Gp if fault.error_code & 7 == 2 && fault.error_code >> 3 == 0x2d => 3,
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
        TrapVector::Ud => EXCEPTION_ILLEGAL_INSTRUCTION,
        TrapVector::Gp => {
            if fault.error_code & 7 == 2 && fault.error_code >> 3 == 0x2d {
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
    let cpu_area = current_cpu_area();
    let Some(state) = (unsafe { thread::from_cpu_area(cpu_area) }) else {
        return 0;
    };
    let _ = state.redirect_exception_continue(context);
    0
}

unsafe fn set_guest_exception_context(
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
    state.save_exception(unsafe { (*frame).context.pc }, unsafe {
        (*frame).context.sp
    });
    Some(frame_address)
}

#[inline]
const fn is_canonical_x64(address: u64) -> bool {
    let upper = address >> 48;
    upper == 0 || upper == u16::MAX as u64
}

unsafe fn continue_native(context: &mut Arm64Context) -> i32 {
    unsafe { NtContinueNative(context, 0) }
}

fn clear_suspend(area: &mut CpuArea) {
    if let Some(doorbell) = unsafe { area.suspend_doorbell.as_mut() } {
        *doorbell = 0;
    }
}

fn emulator_stack_contains(area: &CpuArea, address: u64) -> bool {
    address >= area.emulator_stack_limit && address < area.emulator_stack_base
}

fn write_guest_context(native: &mut Arm64Context, guest: &GuestContext, fpcr: u32, fpsr: u32) {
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
    native.v[16..].copy_from_slice(&guest.ymm_hi);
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

impl ExceptionRecord {
    const fn empty() -> Self {
        Self {
            exception_code: 0,
            exception_flags: 0,
            exception_record: ptr::null_mut(),
            exception_address: ptr::null_mut(),
            number_parameters: 0,
            exception_information: [0; 15],
        }
    }
}

const _: () = {
    assert!(size_of::<ExceptionRecord>() == 0x98);
    assert!(size_of::<Arm64Context>() == 0x390);
    assert!(offset_of!(Arm64Context, sp) == 0x100);
    assert!(offset_of!(Arm64Context, pc) == 0x108);
    assert!(offset_of!(Arm64Context, v) == 0x110);
    assert!(offset_of!(Arm64Context, fpcr) == 0x310);
    assert!(size_of::<GuestExceptionFrame>() == 0x460);
};

unsafe extern "C" {
    static ExitFunctionSuspendPoint: u8;
    static cross86_arm64ec_enter: u8;
    static cross86_bitmap_word_missing: u8;
    static cross86_bitmap_word_load: u8;
    static cross86_dispatch_bitmap_load: u8;
    static cross86_dynamic_bitmap_load: u8;
    fn NtContinueNative(context: *mut Arm64Context, alertable: u8) -> i32;
}

unsafe extern "system" {
    fn RtlAddVectoredContinueHandler(
        first: u32,
        handler: unsafe extern "system" fn(*mut ExceptionPointers) -> i32,
    ) -> *mut c_void;
    fn RtlRemoveVectoredContinueHandler(handler: *mut c_void) -> u32;
}
