use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::ops::ControlFlow;

use alloc::boxed::Box;
use alloc::vec::Vec;
use backend_aarch64::cpuid::cross86_cpuid_helper;
use runtime::context::{GuestContext, GuestState, VECTOR_REG_COUNT, VECTOR_REG_SIZE};
use runtime::execution::{ExitRecord, ExitTag, IntegerDivide};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
use runtime::frontend::{FrontendThread, NativeTransfer};
use runtime::helpers::integer_divide;
use runtime::ret_cache::RET_CACHE_NATIVE_TARGET_TAG;
use runtime::{EngineThread, ExecutionResult, PreparedExecution};

use crate::abi::{
    Arm64EcContext, CONTEXT_CONTROL_WORD, CONTEXT_CS, CONTEXT_DS, CONTEXT_EFLAGS, CONTEXT_ES,
    CONTEXT_FLOAT_REGISTERS, CONTEXT_FS, CONTEXT_GPRS, CONTEXT_GS, CONTEXT_MXCSR, CONTEXT_RIP,
    CONTEXT_SS, CONTEXT_STATUS_WORD, CONTEXT_TAG_WORD, CodeTarget, CpuArea, DispatchTarget,
    EntryFrame, classify_code_target, current_cpu_area, current_teb, resolve_entry_target,
};
use crate::exception;
use crate::failure;
use crate::memory::Arm64EcFrontend;
use crate::memory_events::ThreadEvents;
use crate::ntdll;
use crate::process::{self, Backend};

const CF: u64 = 1 << 0;
const PF: u64 = 1 << 2;
const AF: u64 = 1 << 4;
const ZF: u64 = 1 << 6;
const SF: u64 = 1 << 7;
const TF: u64 = 1 << 8;
const OF: u64 = 1 << 11;
const NATIVE_ARITHMETIC_FLAGS: u64 = CF | ZF | SF | OF;
const EC_CONTEXT_FLAGS: u64 = NATIVE_ARITHMETIC_FLAGS | TF;
const CONTEXT_AMD64_CONTROL: u32 = 0x0010_0001;
const CONTEXT_AMD64_INTEGER: u32 = 0x0010_0002;
const CONTEXT_AMD64_SEGMENTS: u32 = 0x0010_0004;
const CONTEXT_AMD64_FLOATING_POINT: u32 = 0x0010_0008;
const CONTEXT_AMD64_XSTATE: u32 = 0x0010_0040;
const XSTATE_AVX: u32 = 2;
const INTEGER_GPRS: [usize; 14] = [0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
#[derive(Copy, Clone, Debug, Default)]
pub struct Arm64EcThread;

impl FrontendThread for Arm64EcThread {
    fn enter_translated_code(&self) {
        if let Some(area) = unsafe { current_cpu_area().as_mut() } {
            area.in_syscall_callback = 0;
        }
    }

    fn leave_translated_code(&self) {
        if let Some(area) = unsafe { current_cpu_area().as_mut() } {
            area.in_syscall_callback = 1;
        }
    }

    fn prepare_guest_context(&self, guest_context: &mut GuestContext) {
        guest_context.runtime.native_exit =
            crate::abi::cross86_arm64ec_native_exit as *const () as u64;
        guest_context.runtime.jit_dynamic_transfer =
            crate::abi::cross86_arm64ec_dynamic_transfer as *const () as u64;
    }

    fn can_link_transfer(
        &self,
        guest_context: &GuestContext,
        _default_mode: runtime::frontend::GuestMode,
        _target_mode: runtime::frontend::GuestMode,
    ) -> bool {
        matches!(
            classify_code_target(guest_context.rip),
            CodeTarget::X64(address) if address == guest_context.rip
        )
    }

    fn canonicalize_transfer_target(&self, guest_rip: u64) -> u64 {
        resolve_entry_target(guest_rip)
    }

    fn resolve_native_transfer(&self, guest_rip: u64, direct_call: bool) -> Option<NativeTransfer> {
        let body = crate::memory::resolve_native_leaf_ffs(guest_rip)?;
        Some(NativeTransfer {
            cache_entry: body | RET_CACHE_NATIVE_TARGET_TAG,
            resume_entry: crate::abi::cross86_arm64ec_cached_native_resume as *const () as u64,
            resume_value: body | u64::from(direct_call),
        })
    }
}

type JitThread = EngineThread<'static, Backend, Arm64EcFrontend, Arm64EcThread>;

const ENTRY_TARGET_CACHE_SIZE: usize = 256;
const EMPTY_ENTRY_TARGET: u64 = u64::MAX;

#[derive(Copy, Clone)]
struct EntryTarget {
    incoming: u64,
    resolved: u64,
}

impl EntryTarget {
    const EMPTY: Self = Self {
        incoming: EMPTY_ENTRY_TARGET,
        resolved: 0,
    };
}

struct EntryTargetCache {
    sequence: u64,
    entries: [EntryTarget; ENTRY_TARGET_CACHE_SIZE],
}

impl EntryTargetCache {
    fn new() -> Self {
        Self {
            sequence: crate::memory::mapping_sequence(),
            entries: [EntryTarget::EMPTY; ENTRY_TARGET_CACHE_SIZE],
        }
    }

    #[inline]
    fn resolve(&mut self, incoming: u64) -> u64 {
        let sequence = crate::memory::mapping_sequence();
        if self.sequence != sequence {
            self.sequence = sequence;
            self.entries.fill(EntryTarget::EMPTY);
        }

        let folded = incoming ^ (incoming >> 17);
        let index = (folded as usize) & (ENTRY_TARGET_CACHE_SIZE - 1);
        let entry = self.entries[index];
        if entry.incoming == incoming {
            return entry.resolved;
        }

        let resolved = resolve_entry_target(incoming);
        self.entries[index] = EntryTarget { incoming, resolved };
        resolved
    }
}

pub struct ThreadState {
    runner: JitThread,
    pub context: GuestContext,
    prepared: Option<PreparedExecution>,
    entry_targets: EntryTargetCache,
    exceptions: Vec<ExceptionResume>,
    memory_events: UnsafeCell<ThreadEvents>,
}

struct ExceptionResume {
    flags: u32,
    rip: u64,
    rsp: u64,
    context: *const Arm64EcContext,
    continue_rip: u64,
    continue_tf: bool,
    continued_ymm_hi: Option<[[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT]>,
    redirected: bool,
    baseline: GuestState,
}

impl ThreadState {
    pub fn new() -> Self {
        let process = process::initialize();
        let mut context = GuestContext::default();
        initialize_guest_state(&mut context);
        context.runtime.cpuid_table_ptr = &process.cpuid as *const CpuidTable as u64;
        context.backend.xcr0 = process.cpuid.xgetbv_xcr0();
        Self {
            runner: process
                .engine
                .new_thread_with_callret(Arm64EcThread, crate::callret::guarded_callret_stack()),
            context,
            prepared: None,
            entry_targets: EntryTargetCache::new(),
            exceptions: Vec::with_capacity(2),
            memory_events: UnsafeCell::new(ThreadEvents::new()),
        }
    }

    pub fn run_live(&mut self, target: u64, frame: &mut EntryFrame) -> DispatchTarget {
        let target = self.entry_targets.resolve(target);
        self.import_frame(target, frame);
        let target = self.run_until_native();
        self.export_frame(frame);
        target
    }

    fn begin_live(&mut self, target: u64, frame: &mut EntryFrame) -> DispatchTarget {
        let target = self.entry_targets.resolve(target);
        self.finish_native_transfer(Some(target));
        {
            let _callbacks = unsafe { CallbackGuard::enter() };
            process_native_work();
        }
        self.context.rip = target;
        let result = self.prepare_dispatch(frame);
        self.publish_callback_fast_entry(target);
        result
    }

    fn begin_context(
        &mut self,
        context: &Arm64EcContext,
        frame: &mut EntryFrame,
    ) -> DispatchTarget {
        let resumed_guest_rip = self
            .entry_targets
            .resolve(unsafe { context.read_u64(CONTEXT_RIP) });
        self.finish_native_transfer(Some(resumed_guest_rip));
        {
            let _callbacks = unsafe { CallbackGuard::enter() };
            process_native_work();
        }
        if !self.import_redirected_continue() {
            self.import_context(context);
            self.import_exception_resume();
        }
        self.context.rip = self.entry_targets.resolve(self.context.rip);
        self.prepare_dispatch(frame)
    }

    fn complete_dispatch(&mut self, host_exit: u64, frame: &mut EntryFrame) -> DispatchTarget {
        let prepared = self
            .prepared
            .take()
            .unwrap_or_else(|| panic!("ARM64EC dispatcher completed without a prepared block"));
        let result = self
            .runner
            .complete_block_execution(&mut self.context, prepared, host_exit)
            .unwrap_or_else(|error| failure::engine(&self.context, &error));
        if let ControlFlow::Break(target) = self.handle_execution(result, false, false) {
            self.export_frame(frame);
            return target;
        }
        self.prepare_dispatch(frame)
    }

    fn prepare_dispatch(&mut self, frame: &mut EntryFrame) -> DispatchTarget {
        loop {
            match classify_code_target(self.context.rip) {
                CodeTarget::Arm64Ec(address) => {
                    if let Some(area) = unsafe { current_cpu_area().as_mut() } {
                        area.in_syscall_callback = 0;
                    }
                    self.export_frame(frame);
                    return DispatchTarget::arm64ec(address);
                }
                CodeTarget::X64(address) => self.context.rip = address,
            }

            if self.runner.code_write_retry_pending() || self.context.rflags_system & TF != 0 {
                let target = self.run_until_native();
                self.export_frame(frame);
                return target;
            }

            let prepared = {
                let _callbacks = ntdll::translator_memory_guard();
                self.runner
                    .prepare_block_execution(&mut self.context)
                    .unwrap_or_else(|error| failure::engine(&self.context, &error))
            };
            let entry = prepared.entry_addr();
            self.prepared = Some(prepared);
            return DispatchTarget::translated(entry);
        }
    }

    fn publish_callback_fast_entry(&mut self, incoming: u64) {
        let Some(prepared) = self.prepared else {
            return;
        };
        let Some(entry) = prepared.cache_entry_addr() else {
            return;
        };
        self.context.backend.callback_fast_rip = incoming;
        self.context.backend.callback_fast_host = entry;
    }

    fn finish_native_transfer(&mut self, resumed_guest_rip: Option<u64>) {
        if self.prepared.take().is_some() {
            self.runner
                .complete_native_transfer(&mut self.context, resumed_guest_rip);
        }
    }

    pub fn run_context(
        &mut self,
        context: &Arm64EcContext,
        frame: &mut EntryFrame,
    ) -> DispatchTarget {
        {
            let _callbacks = unsafe { CallbackGuard::enter() };
            process_native_work();
        }
        if !self.import_redirected_continue() {
            self.import_context(context);
            self.import_exception_resume();
        }
        self.context.rip = self.entry_targets.resolve(self.context.rip);
        let target = self.run_until_native();
        self.export_frame(frame);
        target
    }

    pub(crate) fn save_exception(&mut self, rip: u64, rsp: u64) {
        self.exceptions.push(ExceptionResume {
            flags: self.context.arithmetic_flags & (PF | AF) as u32,
            rip,
            rsp,
            context: core::ptr::null(),
            continue_rip: 0,
            continue_tf: false,
            continued_ymm_hi: None,
            redirected: false,
            baseline: self.context.guest.clone(),
        });
    }

    pub(crate) fn redirect_exception_continue(&mut self, context: &mut Arm64EcContext) -> bool {
        let Some(resume) = self.exceptions.last_mut() else {
            return false;
        };
        if !core::ptr::eq(resume.context, context) {
            return false;
        }
        resume.continue_rip = unsafe { context.read_u64(CONTEXT_RIP) };
        let rflags = unsafe { context.read_u32(CONTEXT_EFLAGS) };
        resume.continue_tf = rflags & TF as u32 != 0;
        let flags = unsafe { context.read_u32(crate::abi::CONTEXT_FLAGS) };
        // The platform may recycle CONTEXT_EX after this handler returns.
        resume.continued_ymm_hi = if flags & CONTEXT_AMD64_XSTATE == CONTEXT_AMD64_XSTATE {
            Self::read_ymm(context)
        } else {
            None
        };
        resume.redirected = true;
        unsafe {
            context.write_u32(CONTEXT_EFLAGS, rflags & !(TF as u32));
            context.write_u64(
                CONTEXT_RIP,
                crate::abi::cross86_arm64ec_resume as *const () as u64,
            );
        }
        true
    }

    pub(crate) fn patch_exception_context(&mut self, context: &mut Arm64EcContext) {
        let Some(resume) = self.exceptions.last_mut() else {
            return;
        };
        if unsafe { context.read_u64(CONTEXT_RIP) } != resume.rip
            || unsafe { context.read_u64(CONTEXT_GPRS[4]) } != resume.rsp
        {
            return;
        }
        resume.context = core::ptr::from_ref(context);
        let mut rflags = unsafe { context.read_u32(CONTEXT_EFLAGS) };
        rflags = (rflags & !(PF | AF) as u32) | resume.flags;
        unsafe {
            context.write_u32(CONTEXT_EFLAGS, rflags);
        }
    }

    fn import_exception_resume(&mut self) {
        let Some(resume) = self.exceptions.last() else {
            return;
        };
        let flags = resume.flags;
        let context = resume.context;
        if let Some(context) = unsafe { context.as_ref() } {
            if unsafe { context.read_u64(CONTEXT_RIP) } != self.context.rip
                || unsafe { context.read_u64(CONTEXT_GPRS[4]) } != self.context.gpr[4]
            {
                return;
            }
            self.import_ymm(context);
        }
        self.exceptions.pop();
        self.context.arithmetic_flags = (self.context.arithmetic_flags & !(PF | AF) as u32) | flags;
    }

    fn import_redirected_continue(&mut self) -> bool {
        let Some(resume) = self.exceptions.last() else {
            return false;
        };
        if !resume.redirected {
            return false;
        }
        let context = resume.context;
        let continue_rip = resume.continue_rip;
        let continue_tf = resume.continue_tf;
        let continued_ymm_hi = resume.continued_ymm_hi;
        let flags = resume.flags;
        let baseline = resume.baseline.clone();
        let context = unsafe { context.as_ref() }
            .unwrap_or_else(|| unreachable!("redirected continuation retains its context"));
        self.context.guest = baseline;
        self.import_context(context);
        if let Some(ymm_hi) = continued_ymm_hi {
            self.context.ymm_hi = ymm_hi;
        }
        self.context.rip = continue_rip;
        if continue_tf {
            self.context.rflags_system |= TF;
        } else {
            self.context.rflags_system &= !TF;
        }
        self.exceptions.pop();
        self.context.arithmetic_flags = (self.context.arithmetic_flags & !(PF | AF) as u32) | flags;
        true
    }

    fn run_until_native(&mut self) -> DispatchTarget {
        loop {
            match classify_code_target(self.context.rip) {
                CodeTarget::Arm64Ec(address) => return DispatchTarget::arm64ec(address),
                CodeTarget::X64(address) => self.context.rip = address,
            }

            let code_write_retry = self.runner.code_write_retry_pending();
            let trap_flag_single_step = self.context.rflags_system & TF != 0;
            let result = {
                let _callbacks = unsafe { CallbackGuard::enter() };
                if code_write_retry {
                    self.runner.retry_code_write(&mut self.context)
                } else if trap_flag_single_step {
                    self.runner.run_block_single_step(&mut self.context)
                } else {
                    self.runner
                        .run_block_with_prepare(&mut self.context, |runner, context| {
                            let _callbacks = ntdll::translator_memory_guard();
                            runner.prepare_block_execution(context)
                        })
                }
                .unwrap_or_else(|error| failure::engine(&self.context, &error))
            };
            if let ControlFlow::Break(target) =
                self.handle_execution(result, code_write_retry, trap_flag_single_step)
            {
                return target;
            }
        }
    }

    fn handle_execution(
        &mut self,
        result: ExecutionResult,
        code_write_retry: bool,
        trap_flag_single_step: bool,
    ) -> ControlFlow<DispatchTarget> {
        if code_write_retry {
            self.runner
                .pending_code_write()
                .complete_instruction_retry();
        }
        let exit_tag = result.exit_record.exit_tag();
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
            let fault =
                SynchronousFault::with_cause(TrapVector::Db, ExceptionCause::DebugSingleStep, 0);
            let target = exception::prepare_guest_fault(self, fault);
            return ControlFlow::Break(DispatchTarget::native(target));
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
            ) => {}
            Some(ExitTag::Cpuid) => unsafe {
                cross86_cpuid_helper(&mut self.context, 0);
            },
            Some(ExitTag::IntegerDivide) => {
                let operation = IntegerDivide::decode(result.exit_record.reserved)
                    .unwrap_or_else(|| unreachable!("backend emitted a valid divide exit"));
                unsafe {
                    integer_divide(&mut self.context, result.exit_record.arg1, operation);
                }
                if self.context.runtime.fault.is_generated() {
                    self.context.rip = result.exit_record.rip;
                    self.context.runtime.exit =
                        ExitRecord::with_tag_rip(ExitTag::Trap, self.context.rip);
                    let fault = self.context.runtime.fault;
                    let target = exception::prepare_guest_fault(self, fault);
                    return ControlFlow::Break(DispatchTarget::native(target));
                }
            }
            Some(ExitTag::Trap) => {
                self.context.rip = result.exit_record.rip;
                let fault = result
                    .synchronous_fault
                    .unwrap_or_else(|| panic!("ARM64EC trap exit has no synchronous fault"));
                let target = exception::prepare_guest_fault(self, fault);
                return ControlFlow::Break(DispatchTarget::native(target));
            }
            Some(ExitTag::Syscall) => {
                let target = {
                    let _callbacks = unsafe { CallbackGuard::enter() };
                    ntdll::process_pending_cross_process_work();
                    exception::prepare_syscall(self)
                        .unwrap_or_else(|| panic!("ARM64EC syscall has no dispatcher frame"))
                };
                return ControlFlow::Break(DispatchTarget::native(target));
            }
            Some(ExitTag::WriteFault) => {
                let handled = {
                    let _callbacks = unsafe { CallbackGuard::enter() };
                    self.runner.handle_smc_fault(result.exit_record.arg0)
                };
                if handled {
                    self.context.runtime.fault = runtime::fault::SynchronousFault::default();
                    return ControlFlow::Continue(());
                }
                {
                    let _callbacks = unsafe { CallbackGuard::enter() };
                    let _ = self
                        .runner
                        .shared()
                        .guard_code_write_fault(result.exit_record.arg0);
                }
                self.context.runtime.exit =
                    ExitRecord::with_tag_rip(ExitTag::Trap, result.exit_record.rip);
                let fault = self.context.runtime.fault;
                let target = exception::prepare_guest_fault(self, fault);
                return ControlFlow::Break(DispatchTarget::native(target));
            }
            Some(
                tag @ (ExitTag::Xsave
                | ExitTag::Xrstor
                | ExitTag::StateSave
                | ExitTag::StateRestore),
            ) => {
                if !crate::xstate::execute(&mut self.context, result.exit_record) {
                    panic!("unsupported ARM64EC state exit: {tag:?}");
                }
                if self.context.runtime.exit.exit_tag() == Some(ExitTag::Trap) {
                    let fault = self.context.runtime.fault;
                    let target = exception::prepare_guest_fault(self, fault);
                    return ControlFlow::Break(DispatchTarget::native(target));
                }
            }
            tag => panic!("unsupported ARM64EC translated exit: {tag:?}"),
        }
        ControlFlow::Continue(())
    }

    fn import_frame(&mut self, target: u64, frame: &EntryFrame) {
        import_entry_frame(&mut self.context, target, frame);
    }

    fn export_frame(&self, frame: &mut EntryFrame) {
        export_entry_frame(&self.context, frame);
    }

    pub(crate) fn import_context(&mut self, context: &Arm64EcContext) {
        let flags = unsafe { context.read_u32(crate::abi::CONTEXT_FLAGS) };

        if flags & CONTEXT_AMD64_INTEGER == CONTEXT_AMD64_INTEGER {
            for index in INTEGER_GPRS {
                self.context.gpr[index] = unsafe { context.read_u64(CONTEXT_GPRS[index]) };
            }
        }

        if flags & CONTEXT_AMD64_CONTROL == CONTEXT_AMD64_CONTROL {
            self.context.gpr[4] = unsafe { context.read_u64(CONTEXT_GPRS[4]) };
            self.context.gpr[5] = unsafe { context.read_u64(CONTEXT_GPRS[5]) };
            self.context.rip = unsafe { context.read_u64(CONTEXT_RIP) };
            let previous = self.context.reconstruct_rflags();
            let incoming = u64::from(unsafe { context.read_u32(CONTEXT_EFLAGS) });
            self.context
                .set_rflags((incoming & EC_CONTEXT_FLAGS) | (previous & !EC_CONTEXT_FLAGS));
        }

        if flags & CONTEXT_AMD64_SEGMENTS == CONTEXT_AMD64_SEGMENTS {
            self.context.cs = unsafe { context.read_u16(CONTEXT_CS) };
            self.context.ds = unsafe { context.read_u16(CONTEXT_DS) };
            self.context.es = unsafe { context.read_u16(CONTEXT_ES) };
            self.context.fs = unsafe { context.read_u16(CONTEXT_FS) };
            self.context.gs = unsafe { context.read_u16(CONTEXT_GS) };
            self.context.ss = unsafe { context.read_u16(CONTEXT_SS) };
            self.context.fs_base = 0;
            self.context.gs_base = current_teb() as u64;
            self.context.segment_base_dirty = 0;
        }

        if flags & CONTEXT_AMD64_FLOATING_POINT == CONTEXT_AMD64_FLOATING_POINT {
            self.context.fp_control = unsafe { context.read_u16(CONTEXT_CONTROL_WORD) };
            self.context.fp_status = unsafe { context.read_u16(CONTEXT_STATUS_WORD) };
            self.context.x87_top = ((self.context.fp_status >> 11) & 7) as u8;
            self.context.x87_tag_abridged = unsafe { context.read_u16(CONTEXT_TAG_WORD) } as u8;
            self.context.x87_precise_valid = self.context.x87_tag_abridged;
            for index in 0..self.context.x87_stack.len() {
                let offset = CONTEXT_FLOAT_REGISTERS + index * 16;
                let signif = unsafe { context.read_u64(offset) };
                let signexp = unsafe { context.read_u16(offset + 8) };
                self.context.x87_precise_signif[index] = signif;
                self.context.x87_precise_signexp[index] = signexp;
                self.context.x87_stack[index] =
                    runtime::helpers::x87_protocol_f64_from_ext80(signif, signexp);
            }
            self.context
                .set_mxcsr(unsafe { context.read_u32(CONTEXT_MXCSR) });
            for index in 0..self.context.xmm.len() {
                self.context.xmm[index] = unsafe { context.read_xmm(index) };
            }
            self.context.ymm_hi.fill([0; 16]);
        }

        if flags & CONTEXT_AMD64_XSTATE == CONTEXT_AMD64_XSTATE {
            self.import_ymm(context);
        }
    }

    fn import_ymm(&mut self, context: &Arm64EcContext) {
        if let Some(ymm_hi) = Self::read_ymm(context) {
            self.context.ymm_hi = ymm_hi;
        }
    }

    fn read_ymm(
        context: &Arm64EcContext,
    ) -> Option<[[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT]> {
        let extended = unsafe { (core::ptr::from_ref(context).add(1)).cast_mut().cast() };
        let ymm = unsafe { RtlLocateExtendedFeature(extended, XSTATE_AVX, core::ptr::null_mut()) };
        if ymm.is_null() {
            return None;
        }
        let mut ymm_hi = [[0; VECTOR_REG_SIZE]; VECTOR_REG_COUNT];
        unsafe {
            core::ptr::copy_nonoverlapping(
                ymm.cast::<[u8; VECTOR_REG_SIZE]>(),
                ymm_hi.as_mut_ptr(),
                ymm_hi.len(),
            );
        }
        Some(ymm_hi)
    }
}

fn process_native_work() {
    ntdll::process_pending_cross_process_work();
    if let Some(process) = process::get() {
        process.process_pending_invalidations();
    }
}

fn initialize_guest_state(context: &mut GuestContext) {
    context.set_rflags(0x202);
    context.fp_control = 0x027f;
    context.fp_status = 0;
    context.set_mxcsr(0x1f80);
    context.cs = 0x33;
    context.ds = 0x2b;
    context.es = 0x2b;
    context.fs = 0x53;
    context.gs = 0x2b;
    context.ss = 0x2b;
    context.fs_base = 0;
    context.gs_base = current_teb() as u64;
    context.segment_base_dirty = 0;
}

pub(crate) struct CallbackGuard {
    cpu_area: *mut CpuArea,
    previous: u8,
}

impl CallbackGuard {
    pub(crate) unsafe fn enter() -> Self {
        let cpu_area = current_cpu_area();
        let previous = unsafe { cpu_area.as_ref().map_or(0, |area| area.in_syscall_callback) };
        if let Some(area) = unsafe { cpu_area.as_mut() } {
            area.in_syscall_callback = 1;
        }
        Self { cpu_area, previous }
    }
}

impl Drop for CallbackGuard {
    fn drop(&mut self) {
        if let Some(area) = unsafe { self.cpu_area.as_mut() } {
            area.in_syscall_callback = self.previous;
        }
    }
}

pub unsafe fn from_cpu_area<'a>(cpu_area: *mut CpuArea) -> Option<&'a mut ThreadState> {
    let cpu_area = unsafe { cpu_area.as_mut()? };
    unsafe { cpu_area.emulator_data[1].cast::<ThreadState>().as_mut() }
}

pub(crate) unsafe fn events_from_cpu_area<'a>(
    cpu_area: *mut CpuArea,
) -> Option<&'a mut ThreadEvents> {
    let cpu_area = unsafe { cpu_area.as_ref()? };
    let state = cpu_area.emulator_data[1].cast::<ThreadState>();
    if state.is_null() {
        return None;
    }
    unsafe { (*state).memory_events.get().as_mut() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_arm64ec_dispatch_live(
    target: u64,
    frame: *mut EntryFrame,
    cpu_area: *mut CpuArea,
) -> DispatchTarget {
    let frame = unsafe { frame.as_mut() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null register frame"));
    let state = unsafe { from_cpu_area(cpu_area) }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received an uninitialized thread"));
    state.run_live(target, frame)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_arm64ec_dispatch_begin(
    target: u64,
    frame: *mut EntryFrame,
    cpu_area: *mut CpuArea,
) -> DispatchTarget {
    let frame = unsafe { frame.as_mut() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null register frame"));
    let state = unsafe { from_cpu_area(cpu_area) }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received an uninitialized thread"));
    state.begin_live(target, frame)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_arm64ec_dispatch_complete(
    host_exit: u64,
    frame: *mut EntryFrame,
    cpu_area: *mut CpuArea,
) -> DispatchTarget {
    let frame = unsafe { frame.as_mut() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null register frame"));
    let state = unsafe { from_cpu_area(cpu_area) }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received an uninitialized thread"));
    state.complete_dispatch(host_exit, frame)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_arm64ec_dispatch_context(
    context: *const Arm64EcContext,
    frame: *mut EntryFrame,
    cpu_area: *mut CpuArea,
) -> DispatchTarget {
    let context = unsafe { context.as_ref() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null context"));
    let frame = unsafe { frame.as_mut() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null register frame"));
    let state = unsafe { from_cpu_area(cpu_area) }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received an uninitialized thread"));
    state.run_context(context, frame)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_arm64ec_dispatch_context_begin(
    context: *const Arm64EcContext,
    frame: *mut EntryFrame,
    cpu_area: *mut CpuArea,
) -> DispatchTarget {
    let context = unsafe { context.as_ref() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null context"));
    let frame = unsafe { frame.as_mut() }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received a null register frame"));
    let state = unsafe { from_cpu_area(cpu_area) }
        .unwrap_or_else(|| panic!("ARM64EC dispatcher received an uninitialized thread"));
    state.begin_context(context, frame)
}

pub fn into_raw(state: ThreadState) -> *mut c_void {
    Box::into_raw(Box::new(state)).cast()
}

pub unsafe fn drop_raw(state: *mut c_void) {
    if !state.is_null() {
        drop(unsafe { Box::from_raw(state.cast::<ThreadState>()) });
    }
}

fn pstate_to_rflags(pstate: u64) -> u64 {
    ((pstate >> 29) & 1) * CF
        | ((pstate >> 30) & 1) * ZF
        | ((pstate >> 31) & 1) * SF
        | ((pstate >> 28) & 1) * OF
}

fn rflags_to_pstate(rflags: u64) -> u64 {
    ((rflags & CF != 0) as u64) << 29
        | ((rflags & ZF != 0) as u64) << 30
        | ((rflags & SF != 0) as u64) << 31
        | ((rflags & OF != 0) as u64) << 28
}

fn import_entry_frame(context: &mut GuestContext, target: u64, frame: &EntryFrame) {
    context.gpr.copy_from_slice(&frame.gpr);
    let preserved = u64::from(context.arithmetic_flags) & (PF | AF);
    context.arithmetic_flags =
        (preserved | pstate_to_rflags(frame.pstate) & NATIVE_ARITHMETIC_FLAGS) as u32;
    context.xmm.copy_from_slice(&frame.xmm);
    context.rip = target;
}

fn export_entry_frame(context: &GuestContext, frame: &mut EntryFrame) {
    frame.gpr.copy_from_slice(&context.gpr);
    frame.pstate = rflags_to_pstate(context.reconstruct_rflags());
    frame.xmm.copy_from_slice(&context.xmm);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_frame_roundtrips_guest_registers_and_native_flags() {
        let native_flags = [CF, ZF, SF, OF];
        for combination in 0_u8..16 {
            let mut context = GuestContext::default();
            for (index, gpr) in context.gpr.iter_mut().enumerate() {
                *gpr = 0x1100_0000_0000_0000 | index as u64;
            }
            for (index, xmm) in context.xmm.iter_mut().enumerate() {
                xmm.fill(index as u8);
            }
            let expected_native = native_flags
                .iter()
                .enumerate()
                .filter_map(|(index, flag)| (combination & (1 << index) != 0).then_some(*flag))
                .fold(0, |flags, flag| flags | flag);
            context.arithmetic_flags = (expected_native | PF | AF) as u32;

            let mut frame = EntryFrame::default();
            export_entry_frame(&context, &mut frame);

            let mut restored = GuestContext::default();
            restored.arithmetic_flags = (PF | AF) as u32;
            import_entry_frame(&mut restored, 0x1234_5678, &frame);

            assert_eq!(restored.gpr, context.gpr);
            assert_eq!(restored.xmm, context.xmm);
            assert_eq!(restored.rip, 0x1234_5678);
            assert_eq!(
                u64::from(restored.arithmetic_flags) & (CF | PF | AF | ZF | SF | OF),
                expected_native | PF | AF
            );
        }
    }

    #[test]
    fn entry_frame_import_preserves_non_native_arithmetic_flags() {
        for preserved in [0, PF, AF, PF | AF] {
            let mut context = GuestContext::default();
            context.arithmetic_flags = preserved as u32;
            let mut frame = EntryFrame::default();
            frame.pstate = rflags_to_pstate(CF | ZF);

            import_entry_frame(&mut context, 0x1000, &frame);

            assert_eq!(
                u64::from(context.arithmetic_flags) & (CF | PF | AF | ZF | SF | OF),
                CF | ZF | preserved
            );
        }
    }
}

use backend_aarch64::cpuid::CpuidTable;

unsafe extern "system" {
    fn RtlLocateExtendedFeature(
        context_ex: *mut c_void,
        feature_id: u32,
        length: *mut u32,
    ) -> *mut c_void;
}
