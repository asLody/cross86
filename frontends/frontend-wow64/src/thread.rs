use alloc::boxed::Box;
use alloc::sync::Arc;
use core::ffi::c_void;
use core::hint::spin_loop;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};

use backend_aarch64::cpuid::cross86_cpuid_helper;
use runtime::context::{
    Gpr, GuestContext, RFLAGS_TF, SEGMENT_BASE_DIRTY_FS, SEGMENT_BASE_DIRTY_GS,
};
use runtime::execution::{ExitRecord, ExitTag, IntegerDivide, LegacyStateFormat};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
use runtime::frontend::FrontendThread;
use runtime::helpers::{integer_divide, restore_legacy_state, save_legacy_state};
use runtime::{EngineThread, ExecutionResult};

use crate::abi::{
    NativeContext, UnixCallFrame, WOW64_CONTEXT_CONTROL, WOW64_CONTEXT_EXTENDED_REGISTERS,
    WOW64_CONTEXT_FLOATING_POINT, WOW64_CONTEXT_INTEGER, WOW64_CONTEXT_SEGMENTS, Wow64Context,
};
use crate::memory::Wow64Frontend;
use crate::ntdll;
use crate::process::{Backend, Process};

const TLS_CACHED_CALLRET: usize = 15;
const TLS_THREAD_STATE: usize = 16;
const TLS_ENTRY_CONTEXT: usize = 18;

type JitThread = EngineThread<'static, Backend, Wow64Frontend, Wow64Thread>;

#[derive(Clone)]
pub struct Wow64Thread {
    wow_teb: u64,
    control: Arc<ThreadControl>,
}

impl FrontendThread for Wow64Thread {
    fn enter_translated_code(&self) {
        self.control.enter_translated();
    }

    fn leave_translated_code(&self) {
        self.control.leave_translated();
    }

    fn refresh_segment_bases(&self, context: &mut GuestContext, dirty: u8) -> u8 {
        let mut handled = 0;
        if dirty & SEGMENT_BASE_DIRTY_FS != 0 {
            context.fs_base = self.wow_teb;
            handled |= SEGMENT_BASE_DIRTY_FS;
        }
        if dirty & SEGMENT_BASE_DIRTY_GS != 0 {
            context.gs_base = 0;
            handled |= SEGMENT_BASE_DIRTY_GS;
        }
        handled
    }
}

pub struct ThreadControl {
    doorbell: AtomicPtr<u32>,
    pause_requested: AtomicBool,
    in_translated: AtomicBool,
    parked: AtomicBool,
}

impl ThreadControl {
    fn new() -> Self {
        Self {
            doorbell: AtomicPtr::new(ptr::null_mut()),
            pause_requested: AtomicBool::new(false),
            in_translated: AtomicBool::new(false),
            parked: AtomicBool::new(false),
        }
    }

    fn bind(&self, doorbell: *mut u32) {
        self.doorbell.store(doorbell, Ordering::Release);
    }

    fn enter_translated(&self) {
        self.park_if_requested();
        self.in_translated.store(true, Ordering::Release);
        if self.pause_requested.load(Ordering::Acquire) {
            self.in_translated.store(false, Ordering::Release);
            self.park_if_requested();
            self.in_translated.store(true, Ordering::Release);
        }
    }

    fn leave_translated(&self) {
        self.in_translated.store(false, Ordering::Release);
    }

    fn request_pause(&self) -> bool {
        self.pause_requested.store(true, Ordering::Release);
        self.set_doorbell(1);
        self.in_translated.load(Ordering::Acquire)
    }

    fn wait_until_parked(&self) {
        while !self.parked.load(Ordering::Acquire) {
            spin_loop();
        }
    }

    fn release_pause(&self) {
        self.set_doorbell(0);
        self.pause_requested.store(false, Ordering::Release);
    }

    fn park_if_requested(&self) {
        if !self.pause_requested.load(Ordering::Acquire) {
            return;
        }
        self.parked.store(true, Ordering::Release);
        while self.pause_requested.load(Ordering::Acquire) {
            spin_loop();
        }
        self.parked.store(false, Ordering::Release);
    }

    fn set_doorbell(&self, value: u32) {
        let doorbell = self.doorbell.load(Ordering::Acquire);
        if !doorbell.is_null() {
            unsafe {
                AtomicU32::from_ptr(doorbell).store(value, Ordering::Release);
            }
        }
    }
}

pub struct ThreadState {
    control: Arc<ThreadControl>,
    runner: JitThread,
    pub context: Box<GuestContext>,
}

impl ThreadState {
    pub fn new(process: &'static Process) -> Self {
        let wow_teb = ntdll::wow_teb();
        let control = Arc::new(ThreadControl::new());
        let runner = process.engine.new_thread(Wow64Thread {
            wow_teb,
            control: Arc::clone(&control),
        });
        let mut context = Box::new(GuestContext::default());
        context.cs = 0x23;
        context.ss = 0x2b;
        context.ds = 0x2b;
        context.es = 0x2b;
        context.fs_base = wow_teb;
        context.runtime.cpuid_table_ptr = (&process.cpuid as *const _) as u64;
        context.backend.xcr0 = process.cpuid.xgetbv_xcr0();
        control.bind(&mut context.runtime.scratch.interrupt_doorbell);
        Self {
            control,
            runner,
            context,
        }
    }

    pub fn load(&mut self, source: &Wow64Context) {
        let flags = source.context_flags;
        if flags & WOW64_CONTEXT_INTEGER == WOW64_CONTEXT_INTEGER {
            self.context.gpr[Gpr::Rax.index()] = u64::from(source.eax);
            self.context.gpr[Gpr::Rbx.index()] = u64::from(source.ebx);
            self.context.gpr[Gpr::Rcx.index()] = u64::from(source.ecx);
            self.context.gpr[Gpr::Rdx.index()] = u64::from(source.edx);
            self.context.gpr[Gpr::Rsi.index()] = u64::from(source.esi);
            self.context.gpr[Gpr::Rdi.index()] = u64::from(source.edi);
        }
        if flags & WOW64_CONTEXT_CONTROL == WOW64_CONTEXT_CONTROL {
            self.context.gpr[Gpr::Rbp.index()] = u64::from(source.ebp);
            self.context.cs = source.seg_cs as u16;
            self.context.ss = source.seg_ss as u16;
            self.context.gpr[Gpr::Rsp.index()] = u64::from(source.esp);
            self.context.rip = u64::from(source.eip);
            self.context.set_rflags(u64::from(source.eflags));
        }
        if flags & WOW64_CONTEXT_SEGMENTS == WOW64_CONTEXT_SEGMENTS {
            self.context.gs = source.seg_gs as u16;
            self.context.fs = source.seg_fs as u16;
            self.context.es = source.seg_es as u16;
            self.context.ds = source.seg_ds as u16;
            self.context.fs_base = ntdll::wow_teb();
            self.context.gs_base = 0;
            self.context.segment_base_dirty = 0;
        }
        if flags & WOW64_CONTEXT_FLOATING_POINT == WOW64_CONTEXT_FLOATING_POINT
            || flags & WOW64_CONTEXT_EXTENDED_REGISTERS == WOW64_CONTEXT_EXTENDED_REGISTERS
        {
            unsafe {
                restore_legacy_state(
                    &mut *self.context,
                    source.extended_registers.as_ptr() as u64,
                    LegacyStateFormat::Fx,
                    8,
                );
            }
        }
        self.context.runtime.fault = Default::default();
    }

    pub fn store(&mut self, target: &mut Wow64Context) {
        let flags = target.context_flags;
        if flags & WOW64_CONTEXT_INTEGER == WOW64_CONTEXT_INTEGER {
            target.eax = self.context.gpr[Gpr::Rax.index()] as u32;
            target.ebx = self.context.gpr[Gpr::Rbx.index()] as u32;
            target.ecx = self.context.gpr[Gpr::Rcx.index()] as u32;
            target.edx = self.context.gpr[Gpr::Rdx.index()] as u32;
            target.esi = self.context.gpr[Gpr::Rsi.index()] as u32;
            target.edi = self.context.gpr[Gpr::Rdi.index()] as u32;
        }
        if flags & WOW64_CONTEXT_CONTROL == WOW64_CONTEXT_CONTROL {
            target.ebp = self.context.gpr[Gpr::Rbp.index()] as u32;
            target.seg_cs = u32::from(self.context.cs);
            target.seg_ss = u32::from(self.context.ss);
            target.esp = self.context.gpr[Gpr::Rsp.index()] as u32;
            target.eip = self.context.rip as u32;
            target.eflags = self.context.reconstruct_rflags() as u32;
        }
        if flags & WOW64_CONTEXT_SEGMENTS == WOW64_CONTEXT_SEGMENTS {
            target.seg_gs = u32::from(self.context.gs);
            target.seg_fs = u32::from(self.context.fs);
            target.seg_es = u32::from(self.context.es);
            target.seg_ds = u32::from(self.context.ds);
        }
        if flags & WOW64_CONTEXT_FLOATING_POINT == WOW64_CONTEXT_FLOATING_POINT
            || flags & WOW64_CONTEXT_EXTENDED_REGISTERS == WOW64_CONTEXT_EXTENDED_REGISTERS
        {
            unsafe {
                save_legacy_state(
                    &mut *self.context,
                    target.extended_registers.as_mut_ptr() as u64,
                    LegacyStateFormat::Fx,
                    8,
                );
            }
            target.float_save.control_word = u32::from(self.context.fp_control);
            target.float_save.status_word = u32::from(self.context.fp_status);
            target.float_save.cr0_npx_state = target.float_save.status_word | 0xffff_0000;
        }
    }

    pub fn simulate(&mut self, cpu_area: &mut Wow64Context, entry: *mut NativeContext) {
        self.load(cpu_area);
        unsafe {
            write_tls(
                TLS_CACHED_CALLRET,
                self.context.runtime.callret_stack_ptr as usize,
            );
        }
        loop {
            // Native SEH can unwind a nested callback without running its Rust
            // guard. Rebind the still-active frame before translated execution.
            set_entry_context(entry);
            let code_write_retry = self.runner.code_write_retry_pending();
            let trap_flag_single_step = self.context.rflags_system & RFLAGS_TF != 0;
            let execution = if code_write_retry {
                self.runner.retry_code_write(&mut self.context)
            } else if trap_flag_single_step {
                self.runner.run_block_single_step(&mut self.context)
            } else {
                self.runner.run_block(&mut self.context)
            }
            .unwrap_or_else(|_| panic!("WoW64 translated execution failed"));
            if code_write_retry {
                self.runner
                    .pending_code_write()
                    .complete_instruction_retry();
            }
            if !self.handle_exit(execution, trap_flag_single_step) {
                break;
            }
        }
        set_entry_context(entry);
        cpu_area.context_flags = crate::abi::WOW64_CONTEXT_ALL;
        self.store(cpu_area);
        if self.context.runtime.fault.is_generated() {
            crate::exception::raise_guest_fault();
        }
        self.control.park_if_requested();
    }

    fn handle_exit(&mut self, execution: ExecutionResult, trap_flag_single_step: bool) -> bool {
        let exit = execution.exit_record;
        let synchronous_fault = execution.synchronous_fault;
        let exit_tag = exit.exit_tag();
        if trap_flag_single_step
            && !matches!(
                exit_tag,
                Some(
                    ExitTag::Trap
                        | ExitTag::Syscall
                        | ExitTag::Cpuid
                        | ExitTag::Xsave
                        | ExitTag::Xrstor
                        | ExitTag::StateSave
                        | ExitTag::StateRestore
                        | ExitTag::EnvironmentCall
                        | ExitTag::IntegerDivide
                        | ExitTag::WriteFault
                )
            )
        {
            self.context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, self.context.rip);
            self.context.runtime.fault =
                SynchronousFault::with_cause(TrapVector::Db, ExceptionCause::DebugSingleStep, 0);
            return false;
        }
        match exit_tag {
            Some(
                ExitTag::Fallthrough
                | ExitTag::WindowEnd
                | ExitTag::InstructionBudget
                | ExitTag::Branch
                | ExitTag::CondBranch
                | ExitTag::Call
                | ExitTag::Ret
                | ExitTag::Indirect
                | ExitTag::StateChange
                | ExitTag::CodeChanged,
            ) => true,
            Some(ExitTag::Syscall) => self.handle_syscall(),
            Some(ExitTag::Cpuid) => {
                unsafe {
                    cross86_cpuid_helper(&mut *self.context, 0);
                }
                true
            }
            Some(ExitTag::IntegerDivide) => {
                let Some(operation) = IntegerDivide::decode(exit.reserved) else {
                    return false;
                };
                unsafe {
                    integer_divide(&mut *self.context, exit.arg1, operation);
                }
                if self.context.runtime.fault.is_generated() {
                    self.context.rip = exit.rip;
                    self.context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, exit.rip);
                }
                !self.context.runtime.fault.is_generated()
            }
            Some(ExitTag::StateSave | ExitTag::StateRestore) => self.handle_legacy_state(exit),
            Some(ExitTag::Trap) => {
                let Some(fault) = synchronous_fault else {
                    return false;
                };
                self.context.rip = exit.rip;
                // The engine consumes the exit record before returning. Exception
                // delivery still needs its fault address and trap arguments.
                self.context.runtime.exit = exit;
                self.context.runtime.fault = fault;
                false
            }
            Some(ExitTag::WriteFault) => {
                self.context.runtime.exit = exit;
                if self.runner.handle_smc_fault(exit.arg0) {
                    self.context.runtime.fault = Default::default();
                    true
                } else {
                    // Another thread may have opened this page and retired its
                    // SMC record after the host fault was raised. Retry while
                    // the guest still permits the write; never relax permissions.
                    let writable = process()
                        .engine
                        .query_memory_perms(exit.arg0)
                        .is_ok_and(|perms| perms.contains(runtime::memory::MemoryPerms::WRITE));
                    if writable {
                        self.runner.pending_code_write().request_instruction_retry();
                        self.context.runtime.fault = Default::default();
                        return true;
                    }
                    false
                }
            }
            Some(ExitTag::Debug | ExitTag::EnvironmentCall | ExitTag::Xsave | ExitTag::Xrstor)
            | None => false,
        }
    }

    fn handle_syscall(&mut self) -> bool {
        let process = process();
        let entry = self.context.rip;
        if entry != process.syscall_bop && entry != process.unix_bop {
            return false;
        }

        let stack = self.context.gpr[Gpr::Rsp.index()] as u32;
        let mut return_bytes = [0_u8; 4];
        if ntdll::read_memory(u64::from(stack), &mut return_bytes).is_err() {
            return false;
        }
        let return_ip = u32::from_le_bytes(return_bytes);
        let mut return_stack = stack.wrapping_add(4);
        self.publish_context();
        let result = if entry == process.unix_bop {
            let mut bytes = [0_u8; core::mem::size_of::<UnixCallFrame>()];
            if ntdll::read_memory(u64::from(return_stack), &mut bytes).is_err() {
                return false;
            }
            let frame = unsafe { bytes.as_ptr().cast::<UnixCallFrame>().read_unaligned() };
            return_stack = return_stack.wrapping_add(core::mem::size_of::<UnixCallFrame>() as u32);
            let Some(dispatch) = process.unix_dispatcher else {
                return false;
            };
            unsafe { dispatch(frame.handle, frame.id, frame.args as usize as *mut c_void) }
        } else {
            let number = self.context.gpr[Gpr::Rax.index()] as u32;
            ntdll::pending_cross_process_items();
            u64::from(ntdll::system_service(
                number,
                return_stack.wrapping_add(4) as usize as *const u32,
            ))
        };

        if self.context.rip == entry {
            self.context.gpr[Gpr::Rax.index()] = result;
            self.context.gpr[Gpr::Rsp.index()] = u64::from(return_stack);
            self.context.rip = u64::from(return_ip);
        }
        true
    }

    fn publish_context(&mut self) {
        if let Some(cpu_area) = ntdll::current_cpu_area() {
            cpu_area.context_flags = crate::abi::WOW64_CONTEXT_ALL;
            self.store(cpu_area);
        }
    }

    pub fn restore_callret(&mut self) {
        let cached = unsafe { read_tls(TLS_CACHED_CALLRET) } as u64;
        if cached != 0 {
            self.context.runtime.callret_stack_ptr = cached;
        }
    }

    fn handle_legacy_state(&mut self, exit: runtime::execution::ExitRecord) -> bool {
        let Some(format) = LegacyStateFormat::decode(exit.reserved) else {
            return false;
        };
        let Ok(size) = usize::try_from(format.size()) else {
            return false;
        };
        let mut bytes = alloc::vec![0_u8; size];
        match exit.exit_tag() {
            Some(ExitTag::StateSave) => {
                unsafe {
                    save_legacy_state(&mut *self.context, bytes.as_mut_ptr() as u64, format, 8);
                }
                ntdll::write_memory(exit.arg1, &bytes).is_ok()
            }
            Some(ExitTag::StateRestore) => {
                if ntdll::read_memory(exit.arg1, &mut bytes).is_err() {
                    return false;
                }
                unsafe {
                    restore_legacy_state(&mut *self.context, bytes.as_ptr() as u64, format, 8);
                }
                !self.context.runtime.fault.is_generated()
            }
            _ => false,
        }
    }
}

pub fn initialize_current() -> *mut ThreadState {
    let process = process();
    if !process.accepting_threads() {
        return core::ptr::null_mut();
    }
    let mut state = Box::new(ThreadState::new(process));
    if let Some(cpu_area) = ntdll::current_cpu_area() {
        state.load(cpu_area);
    }
    let id = ntdll::current_thread_id();
    if !process.register_thread(id, Arc::clone(&state.control)) {
        return ptr::null_mut();
    }
    let state = Box::into_raw(state);
    unsafe {
        write_tls(TLS_THREAD_STATE, state as usize);
        write_tls(TLS_CACHED_CALLRET, 0);
    }
    state
}

pub fn current() -> Option<&'static mut ThreadState> {
    let state = unsafe { read_tls(TLS_THREAD_STATE) } as *mut ThreadState;
    unsafe { state.as_mut() }
}

pub fn terminate_current() {
    let state = unsafe { read_tls(TLS_THREAD_STATE) } as *mut ThreadState;
    unsafe {
        write_tls(TLS_THREAD_STATE, 0);
        if !state.is_null() {
            process().remove_thread(ntdll::current_thread_id());
            drop(Box::from_raw(state));
        }
    }
}

pub fn suspend(target: crate::abi::Handle, count: *mut u32) -> crate::abi::NtStatus {
    let Ok(id) = ntdll::thread_id(target) else {
        return crate::abi::STATUS_UNSUCCESSFUL;
    };
    let Some(process) = crate::process::get() else {
        return ntdll::suspend_thread(target, count);
    };
    process
        .with_thread(id, |control| {
            let wait = control.request_pause();
            if wait {
                control.wait_until_parked();
            }
            let status = ntdll::suspend_thread(target, count);
            control.release_pause();
            status
        })
        .unwrap_or_else(|| ntdll::suspend_thread(target, count))
}

pub struct EntryContextGuard {
    previous: *mut NativeContext,
}

impl Drop for EntryContextGuard {
    fn drop(&mut self) {
        set_entry_context(self.previous);
    }
}

/// Keep the enclosing simulation frame across reentrant Wine callbacks.
#[must_use]
pub fn enter_context(context: *mut NativeContext) -> EntryContextGuard {
    let previous = entry_context();
    set_entry_context(context);
    EntryContextGuard { previous }
}

pub fn set_entry_context(context: *mut NativeContext) {
    unsafe {
        write_tls(TLS_ENTRY_CONTEXT, context as usize);
    }
}

pub fn entry_context() -> *mut NativeContext {
    unsafe { read_tls(TLS_ENTRY_CONTEXT) as *mut NativeContext }
}

fn process() -> &'static Process {
    crate::process::initialize()
}

unsafe fn tls_slot(index: usize) -> *mut usize {
    unsafe {
        ntdll::current_teb()
            .add(0x1480 + index * core::mem::size_of::<usize>())
            .cast()
    }
}

unsafe fn read_tls(index: usize) -> usize {
    unsafe { tls_slot(index).read() }
}

unsafe fn write_tls(index: usize, value: usize) {
    unsafe {
        tls_slot(index).write(value);
    }
}
