use alloc::boxed::Box;
use alloc::sync::Arc;
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use backend_aarch64::cpuid::cross86_cpuid_helper;
use runtime::context::{
    Gpr, GuestContext, RFLAGS_TF, SEGMENT_BASE_DIRTY_FS, SEGMENT_BASE_DIRTY_GS,
};
use runtime::execution::{ExitRecord, ExitTag, IntegerDivide, LegacyStateFormat};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
use runtime::frontend::FrontendThread;
use runtime::helpers::{integer_divide, restore_legacy_state, save_legacy_state};
use runtime::{EngineThread, ExecutionResult};
use spin::Mutex;

use crate::abi::{
    NativeContext, UnixCallFrame, WOW64_CONTEXT_CONTROL, WOW64_CONTEXT_EXTENDED_REGISTERS,
    WOW64_CONTEXT_FLOATING_POINT, WOW64_CONTEXT_INTEGER, WOW64_CONTEXT_SEGMENTS, Wow64Context,
    Wow64FloatingSaveArea,
};
use crate::exception::HostException;
use crate::memory::Wow64Frontend;
use crate::ntdll;
use crate::process::{Backend, Process};

const TLS_CACHED_CALLRET: usize = 15;
const TLS_THREAD_STATE: usize = 16;
const TLS_ENTRY_CONTEXT: usize = 18;
const STALE_WRITE_FAULT_RETRIES: u32 = 64;
const GUEST_ACTIVE: u32 = 1;
const PAUSE_REQUESTED: u32 = 2;

type JitThread = EngineThread<'static, Backend, Wow64Frontend, Wow64Thread>;

#[derive(Clone)]
pub struct Wow64Thread {
    wow_teb: u64,
}

impl FrontendThread for Wow64Thread {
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
    handle: ntdll::ThreadHandle,
    doorbell: Mutex<usize>,
    suspend_lock: Mutex<()>,
    state: AtomicU32,
    suspend_sequence: AtomicU32,
    cross_process_work: AtomicBool,
}

impl ThreadControl {
    fn new(handle: ntdll::ThreadHandle) -> Self {
        Self {
            handle,
            doorbell: Mutex::new(0),
            suspend_lock: Mutex::new(()),
            state: AtomicU32::new(0),
            suspend_sequence: AtomicU32::new(0),
            cross_process_work: AtomicBool::new(false),
        }
    }

    fn bind(&self, doorbell: *mut u32) {
        *self.doorbell.lock() = doorbell as usize;
    }

    fn enter_guest(&self) {
        while self
            .state
            .compare_exchange(0, GUEST_ACTIVE, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            ntdll::delay(0);
        }
    }

    fn leave_guest(&self) {
        self.state.fetch_and(!GUEST_ACTIVE, Ordering::Release);
    }

    fn pause_requested(&self) -> bool {
        self.state.load(Ordering::Acquire) & PAUSE_REQUESTED != 0
    }

    pub(crate) fn has_exited(&self, timeout: i64) -> bool {
        self.handle.has_exited(timeout)
    }

    pub(crate) fn is_cross_process_work(&self) -> bool {
        self.cross_process_work.load(Ordering::Relaxed)
    }

    fn note_suspend(&self) {
        self.suspend_sequence.fetch_add(1, Ordering::Release);
    }

    fn suspend(&self, target: crate::abi::Handle, count: *mut u32) -> crate::abi::NtStatus {
        let _suspend = self.suspend_lock.lock();
        self.state.fetch_or(PAUSE_REQUESTED, Ordering::AcqRel);
        self.set_doorbell(1);
        // A normal exit and an interrupt both publish the CPU area before
        // clearing GUEST_ACTIVE. Watch the thread object as it can also exit.
        while self.state.load(Ordering::Acquire) & GUEST_ACTIVE != 0 && !self.has_exited(-10_000) {}
        let status = ntdll::suspend_thread(target, count);
        if status >= 0 {
            self.note_suspend();
        }
        self.set_doorbell(0);
        self.state.fetch_and(!PAUSE_REQUESTED, Ordering::Release);
        status
    }

    fn set_doorbell(&self, value: u32) {
        let doorbell = self.doorbell.lock();
        if *doorbell != 0 {
            unsafe {
                AtomicU32::from_ptr(*doorbell as *mut u32).store(value, Ordering::Release);
            }
        }
    }
}

pub struct ThreadState {
    control: Arc<ThreadControl>,
    runner: JitThread,
    pub context: Box<GuestContext>,
    pub host_exception: Option<HostException>,
}

impl ThreadState {
    fn new(process: &'static Process, handle: ntdll::ThreadHandle) -> Self {
        let wow_teb = ntdll::wow_teb();
        let control = Arc::new(ThreadControl::new(handle));
        let runner = process.engine.new_thread_with_callret(
            Wow64Thread { wow_teb },
            crate::callret::guarded_callret_stack(),
        );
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
            host_exception: None,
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
        load_floating_state(&mut self.context, source, flags);
        self.context.runtime.fault = Default::default();
        self.host_exception = None;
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
        store_floating_state(&mut self.context, target, flags);
    }

    fn settle_write_fault(&self, fault_addr: u64) -> bool {
        for _ in 0..STALE_WRITE_FAULT_RETRIES {
            ntdll::delay(0);
            if self.runner.handle_smc_fault(fault_addr) || ntdll::is_writable_memory(fault_addr) {
                return true;
            }
        }
        false
    }

    pub fn simulate(&mut self, entry: *mut NativeContext) {
        // Native dispatch may re-enter after abandoning an earlier JIT frame.
        self.control.leave_guest();
        self.control.enter_guest();
        let Some(cpu_area) = ntdll::current_cpu_area() else {
            self.control.leave_guest();
            return;
        };
        self.load(cpu_area);
        unsafe {
            write_tls(
                TLS_CACHED_CALLRET,
                self.context.runtime.callret_stack_ptr as usize,
            );
        }
        loop {
            if self.control.pause_requested() {
                break;
            }
            set_entry_context(entry);
            self.host_exception = None;
            let code_write_retry = self.runner.code_write_retry_pending();
            let trap_flag_single_step = self.context.rflags_system & RFLAGS_TF != 0;
            let execution = if code_write_retry {
                self.runner.retry_code_write(&mut self.context)
            } else if trap_flag_single_step {
                self.runner.run_block_single_step(&mut self.context)
            } else {
                self.runner.run_block(&mut self.context)
            }
            .unwrap_or_else(|error| {
                ntdll::debug_print(&alloc::format!(
                    "WoW64 fatal engine error at eip={:#x}: {error}",
                    self.context.rip
                ));
                ntdll::terminate_process(0xe086_0001)
            });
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
        self.publish_context();
        self.control.leave_guest();
        if self.context.runtime.fault.is_generated() {
            crate::exception::raise_guest_fault();
        }
    }

    fn handle_exit(&mut self, execution: ExecutionResult, trap_flag_single_step: bool) -> bool {
        let exit = execution.exit_record;
        let synchronous_fault = execution.synchronous_fault;
        let exit_tag = exit.exit_tag();
        let retired = match exit_tag {
            Some(
                ExitTag::Fallthrough
                | ExitTag::WindowEnd
                | ExitTag::InstructionBudget
                | ExitTag::Branch
                | ExitTag::CondBranch
                | ExitTag::Call
                | ExitTag::Ret
                | ExitTag::Indirect
                | ExitTag::StateChange,
            ) => true,
            Some(ExitTag::CodeChanged) => return true,
            Some(ExitTag::Syscall) => return self.handle_syscall(),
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
            Some(ExitTag::Xsave | ExitTag::Xrstor | ExitTag::StateSave | ExitTag::StateRestore) => {
                if !crate::xstate::execute(&mut self.context, exit) {
                    return false;
                }
                self.context.runtime.exit.exit_tag() != Some(ExitTag::Trap)
            }
            Some(ExitTag::Trap) => {
                let Some(fault) = synchronous_fault else {
                    return false;
                };
                if crate::exception::is_fast_fail(fault) {
                    self.context.rip = exit.rip;
                    self.publish_context();
                    self.control.leave_guest();
                    crate::exception::raise_fast_fail(&self.context);
                }
                self.context.rip = if crate::exception::is_debug_service_trap(fault) {
                    exit.rip.wrapping_add(u64::from(exit.reserved.max(2)) + 1)
                } else {
                    exit.rip
                };
                self.context.runtime.exit = exit;
                self.context.runtime.fault = fault;
                false
            }
            Some(ExitTag::WriteFault) => {
                self.context.runtime.exit = exit;
                let handled = self.runner.handle_smc_fault(exit.arg0)
                    || ntdll::is_writable_memory(exit.arg0)
                    || (self.runner.shared().smc_protect_pending(exit.arg0)
                        && self.settle_write_fault(exit.arg0));
                if handled {
                    if !self.runner.code_write_retry_pending() {
                        let writable = process()
                            .engine
                            .query_memory_perms(exit.arg0)
                            .is_ok_and(|perms| perms.contains(runtime::memory::MemoryPerms::WRITE));
                        if writable {
                            self.runner.pending_code_write().request_instruction_retry();
                        }
                    }
                    self.context.runtime.fault = Default::default();
                    self.host_exception = None;
                    return true;
                }
                let _ = self.runner.shared().guard_code_write_fault(exit.arg0);
                false
            }
            Some(ExitTag::Debug | ExitTag::EnvironmentCall) | None => false,
        };
        if retired && trap_flag_single_step {
            self.context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, self.context.rip);
            self.context.runtime.fault =
                SynchronousFault::with_cause(TrapVector::Db, ExceptionCause::DebugSingleStep, 0);
            return false;
        }
        retired
    }

    fn handle_syscall(&mut self) -> bool {
        let process = process();
        let entry = self.context.rip;
        if entry != process.syscall_bop && entry != process.unix_bop {
            return false;
        }

        let stack = self.context.gpr[Gpr::Rsp.index()] as u32;
        if entry == process.unix_bop {
            const FRAME_SIZE: usize = core::mem::size_of::<UnixCallFrame>();
            let mut bytes = [0_u8; 4 + FRAME_SIZE];
            if !read_wow64_stack_bytes(stack, &mut bytes) {
                return false;
            }
            let return_ip = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let frame = unsafe {
                bytes
                    .as_ptr()
                    .add(4)
                    .cast::<UnixCallFrame>()
                    .read_unaligned()
            };
            let return_stack = stack.wrapping_add(4 + FRAME_SIZE as u32);
            let Some(dispatch) = process.unix_dispatcher else {
                return false;
            };
            let suspend_sequence = self.leave_for_system_service();
            let result =
                unsafe { dispatch(frame.handle, frame.id, frame.args as usize as *mut c_void) };
            self.resume_from_system_service(suspend_sequence);
            if self.context.rip == entry {
                self.context.gpr[Gpr::Rax.index()] = result;
                self.context.gpr[Gpr::Rsp.index()] = u64::from(return_stack);
                self.context.rip = u64::from(return_ip);
            }
            return true;
        }

        let mut return_bytes = [0_u8; 4];
        if !read_wow64_stack_bytes(stack, &mut return_bytes) {
            return false;
        }
        let return_ip = u32::from_le_bytes(return_bytes);
        let return_stack = stack.wrapping_add(4);
        let number = self.context.gpr[Gpr::Rax.index()] as u32;
        let args_addr = return_stack.wrapping_add(4);
        let suspend_sequence = self.leave_for_system_service();
        let query = if process.query_virtual_memory_id == Some(number) {
            crate::bnet::read_u32_args::<6>(u64::from(args_addr)).filter(|args| {
                args[2] == 0 && args[3] != 0 && args[4] >= 28 && ntdll::is_current_process(args[0])
            })
        } else {
            None
        };
        let previous = self
            .control
            .cross_process_work
            .swap(true, Ordering::Relaxed);
        ntdll::pending_cross_process_items();
        self.control
            .cross_process_work
            .store(previous, Ordering::Relaxed);
        let mut status = ntdll::system_service(number, args_addr as usize as *const u32);
        if status == 0
            && let Some(args) = query
        {
            crate::memory::unmask_query(&process.engine, args[1], args[3]);
        }
        if process.bnet_force_x86.is_active() {
            status = process
                .bnet_force_x86
                .after_syscall(number, u64::from(args_addr), status);
        }
        let result = u64::from(status);
        self.resume_from_system_service(suspend_sequence);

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

    fn leave_for_system_service(&mut self) -> u32 {
        let sequence = self.control.suspend_sequence.load(Ordering::Acquire);
        self.publish_context();
        self.control.leave_guest();
        sequence
    }

    fn resume_from_system_service(&mut self, sequence: u32) {
        self.control.enter_guest();
        if self.control.suspend_sequence.load(Ordering::Acquire) != sequence
            && let Some(cpu_area) = ntdll::current_cpu_area()
        {
            self.load(cpu_area);
        }
    }

    pub fn restore_callret(&mut self) {
        let cached = unsafe { read_tls(TLS_CACHED_CALLRET) } as u64;
        if cached != 0 {
            self.context.runtime.callret_stack_ptr = cached;
        }
    }
}

impl Drop for ThreadState {
    fn drop(&mut self) {
        self.control.bind(ptr::null_mut());
    }
}

fn load_floating_state(context: &mut GuestContext, source: &Wow64Context, flags: u32) {
    let has_fp = flags & WOW64_CONTEXT_FLOATING_POINT == WOW64_CONTEXT_FLOATING_POINT;
    let has_ext = flags & WOW64_CONTEXT_EXTENDED_REGISTERS == WOW64_CONTEXT_EXTENDED_REGISTERS;
    if has_ext {
        unsafe {
            restore_legacy_state(
                context,
                ptr::addr_of!(source.extended_registers) as u64,
                LegacyStateFormat::Fx,
                8,
            );
        }
    } else if has_fp {
        let mut fsave = [0_u8; 108];
        unsafe {
            ptr::copy_nonoverlapping(
                ptr::addr_of!(source.float_save).cast::<u8>(),
                fsave.as_mut_ptr(),
                fsave.len(),
            );
            restore_legacy_state(
                context,
                fsave.as_ptr() as u64,
                LegacyStateFormat::X87Dword,
                8,
            );
        }
    }
}

fn read_wow64_stack_bytes(address: u32, dst: &mut [u8]) -> bool {
    ntdll::read_memory(u64::from(address), dst).is_ok()
}

fn synthesize_x87_status_word(status: u16, control: u16, top: u8) -> u16 {
    let mut out = (status & 0xc7ff) | (u16::from(top & 7) << 11);
    let pending_unmasked = (out & 0x003f) & !(control & 0x003f);
    out &= !0x8080;
    if pending_unmasked != 0 {
        out |= 0x8080;
    }
    out
}

fn derive_float_save_from_fx(
    context: &GuestContext,
    extended_registers: &[u8; 512],
) -> Option<Wow64FloatingSaveArea> {
    let mut register_area = [0_u8; 80];
    let tag_word = if context.x87_tag_abridged == 0 {
        if context.x87_precise_valid != 0 || context.x87_stack != [0; 8] {
            return None;
        }
        0xffff_u16
    } else {
        for slot in 0..8_u8 {
            if (context.x87_tag_abridged >> slot) & 1 == 0 {
                let idx = slot as usize;
                if ((context.x87_precise_valid >> idx) & 1) != 0 || context.x87_stack[idx] != 0 {
                    return None;
                }
            }
        }
        for logical in 0..8_usize {
            let slot = context.x87_top.wrapping_add(logical as u8) & 7;
            if ((context.x87_tag_abridged >> slot) & 1) != 0 {
                let src = 0x20 + logical * 16;
                let dst = logical * 10;
                register_area[dst..dst + 10].copy_from_slice(&extended_registers[src..src + 10]);
            }
        }
        runtime::helpers::x87_full_tag_word(context)
    };
    let status_word =
        synthesize_x87_status_word(context.fp_status, context.fp_control, context.x87_top);
    Some(Wow64FloatingSaveArea {
        control_word: u32::from(context.fp_control) | 0xffff_0000,
        status_word: u32::from(status_word) | 0xffff_0000,
        tag_word: u32::from(tag_word) | 0xffff_0000,
        error_offset: 0,
        error_selector: 0,
        data_offset: 0,
        data_selector: 0xffff_0000,
        register_area,
        cr0_npx_state: u32::from(context.fp_status) | 0xffff_0000,
    })
}

fn store_floating_state(context: &mut GuestContext, target: &mut Wow64Context, flags: u32) {
    let has_fp = flags & WOW64_CONTEXT_FLOATING_POINT == WOW64_CONTEXT_FLOATING_POINT;
    let has_ext = flags & WOW64_CONTEXT_EXTENDED_REGISTERS == WOW64_CONTEXT_EXTENDED_REGISTERS;
    if has_ext {
        unsafe {
            save_legacy_state(
                context,
                ptr::addr_of_mut!(target.extended_registers) as u64,
                LegacyStateFormat::Fx,
                8,
            );
        }
        if has_fp
            && let Some(float_save) = derive_float_save_from_fx(context, &target.extended_registers)
        {
            target.float_save = float_save;
            return;
        }
    }
    if has_fp {
        let saved_control = context.fp_control;
        let saved_status = context.fp_status;
        let saved_top = context.x87_top;
        let saved_tag = context.x87_tag_abridged;
        let saved_precise = context.x87_precise_valid;
        let mut fsave = [0_u8; 108];
        unsafe {
            save_legacy_state(
                context,
                fsave.as_mut_ptr() as u64,
                LegacyStateFormat::X87Dword,
                8,
            );
            ptr::copy_nonoverlapping(
                fsave.as_ptr(),
                ptr::addr_of_mut!(target.float_save).cast::<u8>(),
                fsave.len(),
            );
        }
        context.fp_control = saved_control;
        context.fp_status = saved_status;
        context.x87_top = saved_top;
        context.x87_tag_abridged = saved_tag;
        context.x87_precise_valid = saved_precise;
        target.float_save.cr0_npx_state = u32::from(saved_status) | 0xffff_0000;
    }
}

pub fn initialize_current() -> *mut ThreadState {
    let process = process();
    if !process.accepting_threads() {
        return core::ptr::null_mut();
    }
    let Some(handle) = ntdll::ThreadHandle::current() else {
        ntdll::debug_print("could not retain the current WOW64 thread handle");
        ntdll::terminate_process(0xe086_0001);
    };
    let mut state = Box::new(ThreadState::new(process, handle));
    if let Some(cpu_area) = ntdll::current_cpu_area() {
        state.load(cpu_area);
    }
    let id = ntdll::current_thread_id();
    let control = Arc::clone(&state.control);
    if !process.register_thread(id, control, ptr::from_mut(&mut *state)) {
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

pub fn suspend(target: crate::abi::Handle, count: *mut u32) -> crate::abi::NtStatus {
    let Ok(id) = ntdll::thread_id(target) else {
        return crate::abi::STATUS_UNSUCCESSFUL;
    };
    let Some(control) = crate::process::get().and_then(|process| process.thread_control(id)) else {
        return ntdll::suspend_thread(target, count);
    };
    if id == ntdll::current_thread_id() {
        control.note_suspend();
        return ntdll::suspend_thread(target, count);
    }
    control.suspend(target, count)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floating_point_only_context_preserves_xmm_and_roundtrips_x87() {
        let mut guest = GuestContext::default();
        guest.fp_control = 0x027f;
        guest.x87_top = 7;
        guest.fp_status = 7 << 11;
        guest.x87_tag_abridged = 1 << 7;
        guest.x87_stack[7] = 3.5_f64.to_bits();
        guest.xmm[0] = [0x11; 16];
        guest.set_mxcsr(0x1f80);

        let mut saved = Wow64Context::default();
        saved.context_flags = WOW64_CONTEXT_FLOATING_POINT;
        saved.extended_registers = [0xff; 512];
        store_floating_state(&mut guest, &mut saved, WOW64_CONTEXT_FLOATING_POINT);

        assert_eq!(guest.fp_control, 0x027f);
        assert_eq!(guest.x87_top, 7);
        assert_eq!(guest.x87_tag_abridged, 1 << 7);
        assert_eq!(saved.extended_registers, [0xff; 512]);
        let control_word = { saved.float_save.control_word };
        assert_eq!(control_word & 0xffff, 0x027f);

        let mut restored = GuestContext::default();
        restored.xmm[0] = [0x5a; 16];
        restored.set_mxcsr(0x1f80);
        load_floating_state(&mut restored, &saved, WOW64_CONTEXT_FLOATING_POINT);

        assert_eq!(restored.xmm[0], [0x5a; 16]);
        assert_eq!(restored.mxcsr, 0x1f80);
        assert_eq!(restored.fp_control, 0x027f);
        assert_eq!(restored.x87_top, 7);
        assert_eq!(restored.x87_tag_abridged, 1 << 7);
        assert_eq!(restored.x87_stack[7], 3.5_f64.to_bits());
    }

    #[test]
    fn combined_floating_store_matches_fnsave_byte_for_byte() {
        let mut cases = [GuestContext::default(), GuestContext::default()];
        cases[0].fp_control = 0x037f;
        cases[0].fp_status = 0x0001;

        cases[1].fp_control = 0x027e;
        cases[1].x87_top = 6;
        cases[1].fp_status = (6 << 11) | 0x0001;
        cases[1].x87_tag_abridged = (1 << 5) | (1 << 6) | (1 << 7);
        cases[1].x87_stack[5] = f64::INFINITY.to_bits();
        cases[1].x87_stack[6] = 3.5_f64.to_bits();
        cases[1].x87_stack[7] = 0.0_f64.to_bits();
        cases[1].x87_precise_signif[6] = 0xe000_0000_0000_0000;
        cases[1].x87_precise_signexp[6] = 0x4000;
        cases[1].x87_precise_valid = 1 << 6;

        let expected_tags = [
            0xffff_u16,
            (3 << 0)
                | (3 << 2)
                | (3 << 4)
                | (3 << 6)
                | (3 << 8)
                | (2 << 10)
                | (0 << 12)
                | (1 << 14),
        ];

        for (mut guest, expected_tag) in cases.into_iter().zip(expected_tags) {
            let mut baseline_guest = guest.clone();
            let mut combined = Wow64Context::default();
            store_floating_state(
                &mut guest,
                &mut combined,
                WOW64_CONTEXT_FLOATING_POINT | WOW64_CONTEXT_EXTENDED_REGISTERS,
            );

            let mut fp_only = Wow64Context::default();
            store_floating_state(&mut baseline_guest, &mut fp_only, WOW64_CONTEXT_FLOATING_POINT);

            assert_eq!(combined.float_save.tag_word & 0xffff, u32::from(expected_tag));
            assert_eq!(fp_only.float_save.tag_word & 0xffff, u32::from(expected_tag));

            let combined_bytes = unsafe {
                core::slice::from_raw_parts(
                    ptr::addr_of!(combined.float_save).cast::<u8>(),
                    core::mem::size_of::<Wow64FloatingSaveArea>(),
                )
            };
            let baseline_bytes = unsafe {
                core::slice::from_raw_parts(
                    ptr::addr_of!(fp_only.float_save).cast::<u8>(),
                    core::mem::size_of::<Wow64FloatingSaveArea>(),
                )
            };
            assert_eq!(combined_bytes, baseline_bytes);
        }
    }

    #[test]
    fn empty_x87_fast_path_bails_out_when_empty_slot_has_residual_payload() {
        let mut guest = GuestContext::default();
        guest.x87_stack[2] = 1.0_f64.to_bits();
        assert!(derive_float_save_from_fx(&guest, &[0; 512]).is_none());

        let mut clean = GuestContext::default();
        clean.fp_control = 0x037f;
        let derived = derive_float_save_from_fx(&clean, &[0; 512])
            .unwrap_or_else(|| panic!("expected fast path hit"));
        assert_eq!(derived.tag_word, 0xffff_ffff);
        assert_eq!(derived.register_area, [0; 80]);
    }
}
