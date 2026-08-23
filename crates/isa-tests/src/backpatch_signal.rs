#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
))]
mod imp {
    use backend_aarch64::{Aarch64Backend, FaultAction, FaultKind, HostFaultKind, MachineState};
    use runtime::context::GuestContext;
    use runtime::execution::{ExitRecord, ExitTag};
    use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
    use std::sync::atomic::{AtomicPtr, Ordering};
    use std::sync::{Mutex, MutexGuard};

    static ACTIVE_BACKEND: AtomicPtr<Aarch64Backend> = AtomicPtr::new(core::ptr::null_mut());
    static ACTIVE_GUEST: AtomicPtr<GuestContext> = AtomicPtr::new(core::ptr::null_mut());
    static SIGNAL_HANDLER_LOCK: Mutex<()> = Mutex::new(());

    pub struct BackpatchSignalGuard {
        _lock: MutexGuard<'static, ()>,
        previous_sigill: libc::sigaction,
        previous_sigbus: libc::sigaction,
        previous_sigsegv: libc::sigaction,
    }

    impl BackpatchSignalGuard {
        pub fn install(backend: &Aarch64Backend, guest: *mut GuestContext) -> Result<Self, String> {
            let lock = SIGNAL_HANDLER_LOCK
                .lock()
                .map_err(|_| "signal handler lock poisoned".to_owned())?;
            let previous_sigill = install_handler(libc::SIGILL)?;
            let previous_sigbus = install_handler(libc::SIGBUS).inspect_err(|_| unsafe {
                libc::sigaction(libc::SIGILL, &previous_sigill, core::ptr::null_mut());
            })?;
            let previous_sigsegv = install_handler(libc::SIGSEGV).inspect_err(|_| unsafe {
                libc::sigaction(libc::SIGBUS, &previous_sigbus, core::ptr::null_mut());
                libc::sigaction(libc::SIGILL, &previous_sigill, core::ptr::null_mut());
            })?;

            ACTIVE_BACKEND.store(backend as *const _ as *mut _, Ordering::Release);
            ACTIVE_GUEST.store(guest, Ordering::Release);
            Ok(Self {
                _lock: lock,
                previous_sigill,
                previous_sigbus,
                previous_sigsegv,
            })
        }
    }

    impl Drop for BackpatchSignalGuard {
        fn drop(&mut self) {
            ACTIVE_GUEST.store(core::ptr::null_mut(), Ordering::Release);
            ACTIVE_BACKEND.store(core::ptr::null_mut(), Ordering::Release);
            unsafe {
                libc::sigaction(libc::SIGSEGV, &self.previous_sigsegv, core::ptr::null_mut());
                libc::sigaction(libc::SIGBUS, &self.previous_sigbus, core::ptr::null_mut());
                libc::sigaction(libc::SIGILL, &self.previous_sigill, core::ptr::null_mut());
            }
        }
    }

    fn install_handler(signum: libc::c_int) -> Result<libc::sigaction, String> {
        let mut action: libc::sigaction = unsafe { core::mem::zeroed() };
        action.sa_flags = libc::SA_SIGINFO;
        action.sa_sigaction = fault_handler as *const () as usize;
        unsafe {
            libc::sigemptyset(&mut action.sa_mask);
        }
        let mut previous: libc::sigaction = unsafe { core::mem::zeroed() };
        let result = unsafe { libc::sigaction(signum, &action, &mut previous) };
        if result == 0 {
            Ok(previous)
        } else {
            Err(format!(
                "sigaction({signum}) failed: {}",
                std::io::Error::last_os_error()
            ))
        }
    }

    unsafe extern "C" fn fault_handler(
        signum: libc::c_int,
        info: *mut libc::siginfo_t,
        ucontext: *mut libc::c_void,
    ) {
        let ucontext = ucontext.cast::<libc::ucontext_t>();
        if handle_fault(signum, info, ucontext) {
            return;
        }
        forward_unhandled_signal(signum);
    }

    fn handle_fault(
        signum: libc::c_int,
        info: *mut libc::siginfo_t,
        ucontext: *mut libc::ucontext_t,
    ) -> bool {
        let backend = ACTIVE_BACKEND.load(Ordering::Acquire);
        let guest = ACTIVE_GUEST.load(Ordering::Acquire);
        if backend.is_null() || guest.is_null() {
            return false;
        }
        let Some(host_pc) = read_pc(ucontext) else {
            return false;
        };
        let backend = unsafe { &*backend };

        let kind = if signum == libc::SIGBUS && read_fault_code(info) == 1 {
            HostFaultKind::Alignment
        } else {
            HostFaultKind::Access
        };
        let recovery_pc = match resolve_fault(backend, host_pc, kind, ucontext) {
            FaultResolution::Redirect(host_pc) => return write_pc(ucontext, host_pc),
            FaultResolution::Emulated {
                host_pc,
                register,
                value,
            } => {
                if register < 31 {
                    write_gpr(ucontext, usize::from(register), value);
                }
                return write_pc(ucontext, host_pc);
            }
            FaultResolution::Recover(host_pc) => host_pc,
            FaultResolution::NotFound => host_pc,
        };

        let guest = unsafe { &mut *guest };
        let machine = SignalMachineState { ucontext };
        let site = match backend.recover_fault(recovery_pc, &machine, guest) {
            Ok(Some(site)) => site,
            Ok(None) | Err(_) => return false,
        };

        guest.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, site.guest_ip);
        match site.kind {
            FaultKind::FloatingPoint { .. } => {
                guest.runtime.exit.arg0 = site.guest_ip;
                guest.runtime.fault = SynchronousFault::simd_fp(
                    runtime::context::fpsr_status_from_mxcsr(guest.mxcsr),
                );
            }
            FaultKind::Trap(fault) => {
                guest.runtime.exit.arg0 = 0;
                guest.runtime.fault = fault;
            }
            FaultKind::Memory { .. } => {
                guest.runtime.exit.arg0 = read_fault_address(info);
                guest.runtime.fault = classify_fault(signum, info, guest);
            }
        }
        write_pc(ucontext, site.host_return)
    }

    enum FaultResolution {
        Redirect(u64),
        Emulated {
            host_pc: u64,
            register: u8,
            value: u64,
        },
        Recover(u64),
        NotFound,
    }

    fn resolve_fault(
        backend: &Aarch64Backend,
        host_pc: u64,
        kind: HostFaultKind,
        ucontext: *mut libc::ucontext_t,
    ) -> FaultResolution {
        let machine = SignalMachineState { ucontext };
        let mut spins = 0_u8;
        loop {
            match backend.resolve_fault(host_pc, kind, &machine) {
                FaultAction::Redirect { host_pc } => {
                    return FaultResolution::Redirect(host_pc);
                }
                FaultAction::Emulated {
                    host_pc,
                    register,
                    value,
                } => {
                    return FaultResolution::Emulated {
                        host_pc,
                        register,
                        value,
                    };
                }
                FaultAction::Recover { state_pc } => {
                    return FaultResolution::Recover(state_pc);
                }
                FaultAction::Busy => {}
                FaultAction::Unhandled => return FaultResolution::NotFound,
            }
            spins = spins.saturating_add(1);
            if spins == u8::MAX {
                return FaultResolution::NotFound;
            }
            core::hint::spin_loop();
        }
    }

    struct SignalMachineState {
        ucontext: *mut libc::ucontext_t,
    }

    impl MachineState for SignalMachineState {
        fn gpr(&self, index: u8) -> Option<u64> {
            read_gpr(self.ucontext, usize::from(index))
        }

        fn pstate(&self) -> Option<u64> {
            platform::read_pstate(self.ucontext)
        }

        fn stack_pointer(&self) -> Option<u64> {
            platform::read_sp(self.ucontext)
        }

        fn vector(&self, index: u8) -> Option<[u8; 16]> {
            read_vector(self.ucontext, usize::from(index))
        }

        fn fpsr(&self) -> Option<u32> {
            platform::read_fpsr(self.ucontext)
        }

        fn memory_u64(&self, address: u64) -> Option<u64> {
            let address = usize::try_from(address).ok()?;
            (address != 0).then(|| unsafe {
                // SAFETY: recovery only requests slots within the active JIT spill frame.
                (address as *const u64).read_unaligned()
            })
        }
    }

    fn classify_fault(
        signum: libc::c_int,
        info: *mut libc::siginfo_t,
        _guest: &GuestContext,
    ) -> SynchronousFault {
        const SEGV_MAPERR: i32 = 1;
        const SEGV_ACCERR: i32 = 2;
        const BUS_ADRALN: i32 = 1;
        let code = read_fault_code(info);

        if signum == libc::SIGSEGV {
            let error = match code {
                SEGV_ACCERR => 0x05,
                SEGV_MAPERR => 0x04,
                _ => 0x04,
            };
            let cause = if code == SEGV_ACCERR {
                ExceptionCause::MemoryProtection
            } else {
                ExceptionCause::MemoryUnmapped
            };
            return SynchronousFault::with_cause(TrapVector::Pf, cause, error);
        }

        if signum == libc::SIGBUS {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            {
                let ac = (_guest.rflags_system & (1 << 18)) != 0;
                if code == BUS_ADRALN && ac && read_fault_address(info) & 7 != 0 {
                    return SynchronousFault::with_cause(
                        TrapVector::Ac,
                        ExceptionCause::MemoryAlignment,
                        0,
                    );
                }
                return SynchronousFault::with_cause(
                    TrapVector::Pf,
                    ExceptionCause::MemoryProtection,
                    0x05,
                );
            }
            #[cfg(not(any(target_os = "macos", target_os = "ios")))]
            {
                return if code == BUS_ADRALN {
                    SynchronousFault::with_cause(TrapVector::Ac, ExceptionCause::MemoryAlignment, 0)
                } else {
                    SynchronousFault::with_cause(TrapVector::Pf, ExceptionCause::MemoryAddress, 0)
                };
            }
        }

        SynchronousFault::exception(TrapVector::Gp)
    }

    fn read_fault_address(info: *mut libc::siginfo_t) -> u64 {
        (!info.is_null())
            .then(|| unsafe { (*info).si_addr() as u64 })
            .unwrap_or(0)
    }

    fn read_fault_code(info: *mut libc::siginfo_t) -> i32 {
        (!info.is_null())
            .then(|| unsafe { (*info).si_code })
            .unwrap_or(0)
    }

    fn forward_unhandled_signal(signum: libc::c_int) -> ! {
        unsafe {
            let mut action: libc::sigaction = core::mem::zeroed();
            action.sa_sigaction = libc::SIG_DFL;
            libc::sigaction(signum, &action, core::ptr::null_mut());
            libc::raise(signum);
            libc::_exit(128 + signum);
        }
    }

    mod platform {
        use core::mem::size_of;

        #[derive(Clone, Copy)]
        #[repr(C)]
        struct ContextHeader {
            magic: u32,
            size: u32,
        }

        #[repr(C, align(16))]
        struct Reserved([u8; 4096]);

        #[repr(C, align(16))]
        struct MachineContext {
            fault_address: u64,
            regs: [u64; 31],
            sp: u64,
            pc: u64,
            pstate: u64,
            reserved: Reserved,
        }

        #[repr(C)]
        struct KernelSigSet {
            sig: [u64; 1],
        }

        const SIGSET_PADDING: usize = size_of::<libc::sigset_t>() - size_of::<KernelSigSet>();

        #[repr(C)]
        struct UContext {
            flags: u64,
            link: *mut UContext,
            stack: libc::stack_t,
            sigmask: KernelSigSet,
            padding: [u8; SIGSET_PADDING],
            machine: MachineContext,
        }

        #[derive(Clone, Copy)]
        #[repr(C)]
        struct FpsimdContext {
            header: ContextHeader,
            fpsr: u32,
            fpcr: u32,
            vectors: [[u8; 16]; 32],
        }

        const FPSIMD_MAGIC: u32 = 0x4650_8001;

        pub fn read_pc(context: *mut libc::ucontext_t) -> Option<u64> {
            (!context.is_null()).then(|| unsafe { (*context.cast::<UContext>()).machine.pc })
        }

        pub fn read_sp(context: *mut libc::ucontext_t) -> Option<u64> {
            let context = unsafe { context.cast::<UContext>().as_ref()? };
            Some(context.machine.sp)
        }

        pub fn write_pc(context: *mut libc::ucontext_t, pc: u64) -> bool {
            if context.is_null() {
                return false;
            }
            unsafe { (*context.cast::<UContext>()).machine.pc = pc };
            true
        }

        pub fn read_gpr(context: *mut libc::ucontext_t, index: usize) -> Option<u64> {
            let context = unsafe { context.cast::<UContext>().as_ref()? };
            context.machine.regs.get(index).copied()
        }

        pub fn write_gpr(context: *mut libc::ucontext_t, index: usize, value: u64) {
            let Some(context) = (unsafe { context.cast::<UContext>().as_mut() }) else {
                return;
            };
            if let Some(register) = context.machine.regs.get_mut(index) {
                *register = value;
            }
        }

        pub fn read_pstate(context: *mut libc::ucontext_t) -> Option<u64> {
            let context = unsafe { context.cast::<UContext>().as_ref()? };
            Some(context.machine.pstate)
        }

        pub fn read_vector(context: *mut libc::ucontext_t, index: usize) -> Option<[u8; 16]> {
            let context = unsafe { context.cast::<UContext>().as_ref()? };
            let bytes = &context.machine.reserved.0;
            let mut offset = 0;
            while offset + size_of::<ContextHeader>() <= bytes.len() {
                let header = unsafe { &*bytes.as_ptr().add(offset).cast::<ContextHeader>() };
                if header.size == 0 {
                    return None;
                }
                if header.magic == FPSIMD_MAGIC
                    && header.size as usize >= size_of::<FpsimdContext>()
                {
                    let fpsimd = unsafe { &*bytes.as_ptr().add(offset).cast::<FpsimdContext>() };
                    return fpsimd.vectors.get(index).copied();
                }
                offset = offset.checked_add(header.size as usize)?;
            }
            None
        }

        pub fn read_fpsr(context: *mut libc::ucontext_t) -> Option<u32> {
            let context = unsafe { context.cast::<UContext>().as_ref()? };
            let bytes = &context.machine.reserved.0;
            let mut offset = 0;
            while offset + size_of::<ContextHeader>() <= bytes.len() {
                let header = unsafe { &*bytes.as_ptr().add(offset).cast::<ContextHeader>() };
                if header.size == 0 {
                    return None;
                }
                if header.magic == FPSIMD_MAGIC
                    && header.size as usize >= size_of::<FpsimdContext>()
                {
                    let fpsimd = unsafe { &*bytes.as_ptr().add(offset).cast::<FpsimdContext>() };
                    return Some(fpsimd.fpsr);
                }
                offset = offset.checked_add(header.size as usize)?;
            }
            None
        }
    }

    use platform::{read_gpr, read_pc, read_vector, write_gpr, write_pc};
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "android")
)))]
mod imp {
    use backend_aarch64::Aarch64Backend;
    use runtime::context::GuestContext;

    pub struct BackpatchSignalGuard;

    impl BackpatchSignalGuard {
        pub fn install(_: &Aarch64Backend, _: *mut GuestContext) -> Result<Self, String> {
            Ok(Self)
        }
    }
}

pub use imp::BackpatchSignalGuard;
