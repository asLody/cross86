use alloc::boxed::Box;
use core::ffi::c_void;

use backend_aarch64::cpuid::cross86_cpuid_helper;
use runtime::context::{Gpr, GuestContext, SEGMENT_BASE_DIRTY_FS, SEGMENT_BASE_DIRTY_GS};
use runtime::execution::{ExitTag, IntegerDivide, LegacyStateFormat};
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

#[derive(Copy, Clone)]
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

pub struct ThreadState {
    runner: JitThread,
    pub context: GuestContext,
}

impl ThreadState {
    pub fn new(process: &'static Process) -> Self {
        let wow_teb = ntdll::wow_teb();
        let runner = process.engine.new_thread(Wow64Thread { wow_teb });
        let mut context = GuestContext::default();
        context.cs = 0x23;
        context.ss = 0x2b;
        context.ds = 0x2b;
        context.es = 0x2b;
        context.fs_base = wow_teb;
        context.runtime.cpuid_table_ptr = (&process.cpuid as *const _) as u64;
        Self { runner, context }
    }

    pub fn load(&mut self, source: &Wow64Context) {
        let flags = source.context_flags;
        if flags & WOW64_CONTEXT_INTEGER != 0 {
            self.context.gpr[Gpr::Rax.index()] = u64::from(source.eax);
            self.context.gpr[Gpr::Rbx.index()] = u64::from(source.ebx);
            self.context.gpr[Gpr::Rcx.index()] = u64::from(source.ecx);
            self.context.gpr[Gpr::Rdx.index()] = u64::from(source.edx);
            self.context.gpr[Gpr::Rsi.index()] = u64::from(source.esi);
            self.context.gpr[Gpr::Rdi.index()] = u64::from(source.edi);
            self.context.gpr[Gpr::Rbp.index()] = u64::from(source.ebp);
        }
        if flags & WOW64_CONTEXT_CONTROL != 0 {
            self.context.gpr[Gpr::Rsp.index()] = u64::from(source.esp);
            self.context.rip = u64::from(source.eip);
            self.context.set_rflags(u64::from(source.eflags));
        }
        if flags & WOW64_CONTEXT_SEGMENTS != 0 {
            self.context.gs = source.seg_gs as u16;
            self.context.fs = source.seg_fs as u16;
            self.context.es = source.seg_es as u16;
            self.context.ds = source.seg_ds as u16;
            self.context.cs = source.seg_cs as u16;
            self.context.ss = source.seg_ss as u16;
            self.context.fs_base = ntdll::wow_teb();
            self.context.gs_base = 0;
            self.context.segment_base_dirty = 0;
        }
        if flags & (WOW64_CONTEXT_FLOATING_POINT | WOW64_CONTEXT_EXTENDED_REGISTERS) != 0 {
            unsafe {
                restore_legacy_state(
                    &mut self.context,
                    source.extended_registers.as_ptr() as u64,
                    LegacyStateFormat::Fx,
                    8,
                );
            }
            self.context.runtime.fault = Default::default();
        }
    }

    pub fn store(&mut self, target: &mut Wow64Context) {
        let flags = target.context_flags;
        if flags & WOW64_CONTEXT_INTEGER != 0 {
            target.eax = self.context.gpr[Gpr::Rax.index()] as u32;
            target.ebx = self.context.gpr[Gpr::Rbx.index()] as u32;
            target.ecx = self.context.gpr[Gpr::Rcx.index()] as u32;
            target.edx = self.context.gpr[Gpr::Rdx.index()] as u32;
            target.esi = self.context.gpr[Gpr::Rsi.index()] as u32;
            target.edi = self.context.gpr[Gpr::Rdi.index()] as u32;
            target.ebp = self.context.gpr[Gpr::Rbp.index()] as u32;
        }
        if flags & WOW64_CONTEXT_CONTROL != 0 {
            target.esp = self.context.gpr[Gpr::Rsp.index()] as u32;
            target.eip = self.context.rip as u32;
            target.eflags = self.context.reconstruct_rflags() as u32;
        }
        if flags & WOW64_CONTEXT_SEGMENTS != 0 {
            target.seg_gs = u32::from(self.context.gs);
            target.seg_fs = u32::from(self.context.fs);
            target.seg_es = u32::from(self.context.es);
            target.seg_ds = u32::from(self.context.ds);
            target.seg_cs = u32::from(self.context.cs);
            target.seg_ss = u32::from(self.context.ss);
        }
        if flags & (WOW64_CONTEXT_FLOATING_POINT | WOW64_CONTEXT_EXTENDED_REGISTERS) != 0 {
            unsafe {
                save_legacy_state(
                    &mut self.context,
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

    pub fn simulate(&mut self, cpu_area: &mut Wow64Context) {
        self.load(cpu_area);
        loop {
            let execution = self
                .runner
                .run_block(&mut self.context)
                .unwrap_or_else(|_| panic!("WoW64 translated execution failed"));
            if !self.handle_exit(execution) {
                break;
            }
        }
        cpu_area.context_flags = crate::abi::WOW64_CONTEXT_ALL;
        self.store(cpu_area);
    }

    fn handle_exit(&mut self, execution: ExecutionResult) -> bool {
        let exit = execution.exit_record;
        match exit.exit_tag() {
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
                    cross86_cpuid_helper(&mut self.context, 0);
                }
                true
            }
            Some(ExitTag::Xgetbv) => {
                let value = if self.context.gpr[Gpr::Rcx.index()] as u32 == 0 {
                    process().cpuid.xcr0()
                } else {
                    0
                };
                self.context.gpr[Gpr::Rax.index()] = value as u32 as u64;
                self.context.gpr[Gpr::Rdx.index()] = (value >> 32) as u32 as u64;
                true
            }
            Some(ExitTag::IntegerDivide) => {
                let Some(operation) = IntegerDivide::decode(exit.reserved) else {
                    return false;
                };
                unsafe {
                    integer_divide(&mut self.context, exit.arg1, operation);
                }
                !self.context.runtime.fault.is_generated()
            }
            Some(ExitTag::StateSave | ExitTag::StateRestore) => self.handle_legacy_state(exit),
            Some(
                ExitTag::Trap
                | ExitTag::Debug
                | ExitTag::EnvironmentCall
                | ExitTag::Xsave
                | ExitTag::Xrstor
                | ExitTag::WriteFault,
            )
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
                    save_legacy_state(&mut self.context, bytes.as_mut_ptr() as u64, format, 8);
                }
                ntdll::write_memory(exit.arg1, &bytes).is_ok()
            }
            Some(ExitTag::StateRestore) => {
                if ntdll::read_memory(exit.arg1, &mut bytes).is_err() {
                    return false;
                }
                unsafe {
                    restore_legacy_state(&mut self.context, bytes.as_ptr() as u64, format, 8);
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
    let mut state = ThreadState::new(process);
    if let Some(cpu_area) = ntdll::current_cpu_area() {
        state.load(cpu_area);
    }
    let state = Box::into_raw(Box::new(state));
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
            drop(Box::from_raw(state));
        }
    }
}

pub fn set_entry_context(context: *mut NativeContext) {
    unsafe {
        write_tls(TLS_ENTRY_CONTEXT, context as usize);
    }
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
