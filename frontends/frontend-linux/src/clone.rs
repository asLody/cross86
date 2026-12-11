use bitflags::bitflags;
use runtime::context::{Gpr, GuestContext};

use crate::abi;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum LinuxCloneSource {
    Fork,
    Vfork,
    Clone,
    Clone3,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum LinuxCloneTlsMode {
    FsBase,
    UserDesc,
}

bitflags! {
    #[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
    pub struct LinuxCloneFlags: u64 {
        const NEWTIME = 0x0000_0080;
        const VM = 0x0000_0100;
        const FS = 0x0000_0200;
        const FILES = 0x0000_0400;
        const SIGHAND = 0x0000_0800;
        const PIDFD = 0x0000_1000;
        const PTRACE = 0x0000_2000;
        const VFORK = 0x0000_4000;
        const PARENT = 0x0000_8000;
        const THREAD = 0x0001_0000;
        const NEWNS = 0x0002_0000;
        const SYSVSEM = 0x0004_0000;
        const SETTLS = 0x0008_0000;
        const PARENT_SETTID = 0x0010_0000;
        const CHILD_CLEARTID = 0x0020_0000;
        const DETACHED = 0x0040_0000;
        const UNTRACED = 0x0080_0000;
        const CHILD_SETTID = 0x0100_0000;
        const NEWCGROUP = 0x0200_0000;
        const NEWUTS = 0x0400_0000;
        const NEWIPC = 0x0800_0000;
        const NEWUSER = 0x1000_0000;
        const NEWPID = 0x2000_0000;
        const NEWNET = 0x4000_0000;
        const IO = 0x8000_0000;
        const CLEAR_SIGHAND = 0x1_0000_0000;
        const INTO_CGROUP = 0x2_0000_0000;
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct GuestClone3Args {
    pub flags: u64,
    pub pidfd: u64,
    pub child_tid: u64,
    pub parent_tid: u64,
    pub exit_signal: u64,
    pub stack: u64,
    pub stack_size: u64,
    pub tls: u64,
    pub set_tid: u64,
    pub set_tid_size: u64,
    pub cgroup: u64,
}

impl GuestClone3Args {
    pub(crate) const MIN_SIZE: u64 = core::mem::offset_of!(Self, set_tid) as u64;

    pub(crate) fn validate(&self) -> Result<(), i32> {
        let flags = LinuxCloneFlags::from_bits(self.flags).ok_or(abi::EINVAL)?;
        if self.exit_signal > 64
            || (self.exit_signal != 0
                && flags.intersects(LinuxCloneFlags::THREAD | LinuxCloneFlags::PARENT))
            || flags.contains(LinuxCloneFlags::DETACHED)
            || flags.contains(LinuxCloneFlags::SIGHAND | LinuxCloneFlags::CLEAR_SIGHAND)
            || (self.stack == 0) != (self.stack_size == 0)
            || self.stack.checked_add(self.stack_size).is_none()
            || (self.set_tid == 0) != (self.set_tid_size == 0)
            || self.set_tid_size > 32
        {
            return Err(abi::EINVAL);
        }
        // The old clone syscall reserves the low byte for the signal, and
        // does not accept clone3-only bits above the first word.
        if flags.contains(LinuxCloneFlags::CLEAR_SIGHAND) {
            // Let libc issue clone and reset dispositions in the child.
            return Err(abi::ENOSYS);
        }
        if flags.intersects(LinuxCloneFlags::NEWTIME | LinuxCloneFlags::INTO_CGROUP) {
            return Err(abi::EOPNOTSUPP);
        }
        Ok(())
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LinuxCloneRequest {
    pub source: LinuxCloneSource,
    pub raw_flags: u64,
    pub flags: LinuxCloneFlags,
    pub exit_signal: u32,
    pub child_stack: u64,
    pub stack_size: u64,
    pub parent_tid: u64,
    pub child_tid: u64,
    pub tls: u64,
    pub tls_mode: LinuxCloneTlsMode,
    pub pidfd: u64,
    pub set_tid: u64,
    pub set_tid_size: u64,
    pub cgroup: u64,
    pub resume_rip: u64,
}

impl LinuxCloneRequest {
    #[must_use]
    pub fn from_fork(resume_rip: u64) -> Self {
        Self {
            source: LinuxCloneSource::Fork,
            raw_flags: abi::SIGCHLD as u64,
            flags: LinuxCloneFlags::empty(),
            exit_signal: abi::SIGCHLD as u32,
            child_stack: 0,
            stack_size: 0,
            parent_tid: 0,
            child_tid: 0,
            tls: 0,
            tls_mode: LinuxCloneTlsMode::FsBase,
            pidfd: 0,
            set_tid: 0,
            set_tid_size: 0,
            cgroup: 0,
            resume_rip,
        }
    }

    #[must_use]
    pub fn from_vfork(resume_rip: u64) -> Self {
        Self {
            source: LinuxCloneSource::Vfork,
            raw_flags: LinuxCloneFlags::VFORK.bits() | abi::SIGCHLD as u64,
            flags: LinuxCloneFlags::VFORK,
            exit_signal: abi::SIGCHLD as u32,
            child_stack: 0,
            stack_size: 0,
            parent_tid: 0,
            child_tid: 0,
            tls: 0,
            tls_mode: LinuxCloneTlsMode::FsBase,
            pidfd: 0,
            set_tid: 0,
            set_tid_size: 0,
            cgroup: 0,
            resume_rip,
        }
    }

    #[must_use]
    pub fn from_clone_syscall(
        raw_flags: u64,
        child_stack: u64,
        parent_tid: u64,
        child_tid: u64,
        tls: u64,
        tls_mode: LinuxCloneTlsMode,
        resume_rip: u64,
    ) -> Self {
        let exit_signal = raw_flags as u8 as u32;
        let raw_clone_flags = raw_flags & !0xFF;
        Self {
            source: LinuxCloneSource::Clone,
            raw_flags,
            flags: LinuxCloneFlags::from_bits_truncate(raw_clone_flags),
            exit_signal,
            child_stack,
            stack_size: 0,
            parent_tid,
            child_tid,
            tls,
            tls_mode,
            pidfd: 0,
            set_tid: 0,
            set_tid_size: 0,
            cgroup: 0,
            resume_rip,
        }
    }

    #[must_use]
    pub fn from_clone3_args(
        args: GuestClone3Args,
        tls_mode: LinuxCloneTlsMode,
        resume_rip: u64,
    ) -> Self {
        Self {
            source: LinuxCloneSource::Clone3,
            raw_flags: args.flags,
            flags: LinuxCloneFlags::from_bits_truncate(args.flags),
            exit_signal: args.exit_signal as u32,
            child_stack: args.stack,
            stack_size: args.stack_size,
            parent_tid: args.parent_tid,
            child_tid: args.child_tid,
            tls: args.tls,
            tls_mode,
            pidfd: args.pidfd,
            set_tid: args.set_tid,
            set_tid_size: args.set_tid_size,
            cgroup: args.cgroup,
            resume_rip,
        }
    }

    #[must_use]
    pub fn shares_vm(self) -> bool {
        self.flags.contains(LinuxCloneFlags::VM)
    }

    /// Linux clears the child's alternate signal stack for a shared-VM clone,
    /// except while `CLONE_VFORK` keeps the parent suspended.
    #[must_use]
    pub fn clears_altstack(self) -> bool {
        self.flags.contains(LinuxCloneFlags::VM) && !self.flags.contains(LinuxCloneFlags::VFORK)
    }

    #[must_use]
    pub fn uses_shared_host_vm(self) -> bool {
        self.shares_vm() && !self.is_vfork()
    }

    #[must_use]
    pub fn is_vfork(self) -> bool {
        self.flags.contains(LinuxCloneFlags::VFORK)
    }

    #[must_use]
    pub fn is_thread(self) -> bool {
        self.flags.contains(LinuxCloneFlags::THREAD)
    }

    #[must_use]
    pub fn child_rsp(self) -> u64 {
        if self.child_stack == 0 {
            return 0;
        }

        match self.source {
            LinuxCloneSource::Fork | LinuxCloneSource::Vfork | LinuxCloneSource::Clone => {
                self.child_stack
            }
            LinuxCloneSource::Clone3 => self
                .child_stack
                .checked_add(self.stack_size)
                .unwrap_or(self.child_stack),
        }
    }

    #[must_use]
    pub fn sets_tls(self) -> bool {
        self.flags.contains(LinuxCloneFlags::SETTLS)
    }

    #[must_use]
    pub fn writes_parent_tid(self) -> bool {
        self.flags.contains(LinuxCloneFlags::PARENT_SETTID)
    }

    #[must_use]
    pub fn requests_pidfd(self) -> bool {
        self.flags.contains(LinuxCloneFlags::PIDFD)
    }

    #[must_use]
    pub fn writes_child_tid(self) -> bool {
        self.flags.contains(LinuxCloneFlags::CHILD_SETTID)
    }

    #[must_use]
    pub fn clears_child_tid(self) -> bool {
        self.flags.contains(LinuxCloneFlags::CHILD_CLEARTID)
    }

    #[must_use]
    pub fn host_process_clone_flags(self) -> usize {
        let flags = self.flags - LinuxCloneFlags::SETTLS;
        let host_raw = flags.bits() | u64::from(self.exit_signal);
        if self.is_vfork() {
            // Guest vfork is synchronized by the loader's explicit pipe barrier.
            // Forwarding CLONE_VFORK to the host would block inside clone(2)
            // before the parent can install that barrier bookkeeping.
            (host_raw as usize & (abi::CLONE_FS | abi::CLONE_FILES)) | self.exit_signal as usize
        } else {
            host_raw as usize
        }
    }

    pub fn apply_parent_result(self, parent_guest: &mut GuestContext, child_tid: u64) {
        parent_guest.rip = self.resume_rip;
        parent_guest.gpr[Gpr::Rax.index()] = child_tid;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_process_clone_flags_never_forward_guest_tls() {
        let request = LinuxCloneRequest::from_clone_syscall(
            (LinuxCloneFlags::VM | LinuxCloneFlags::SETTLS | LinuxCloneFlags::PARENT_SETTID).bits()
                | abi::SIGCHLD as u64,
            0,
            0x4100_0000,
            0,
            0x4200_0000,
            LinuxCloneTlsMode::FsBase,
            0x401000,
        );

        let flags = request.host_process_clone_flags();

        assert_eq!(flags & LinuxCloneFlags::SETTLS.bits() as usize, 0);
        assert_ne!(flags & LinuxCloneFlags::VM.bits() as usize, 0);
        assert_ne!(flags & LinuxCloneFlags::PARENT_SETTID.bits() as usize, 0);
        assert_eq!(flags & 0xff, abi::SIGCHLD as usize);
    }

    #[test]
    fn host_process_clone_flags_never_forward_vfork() {
        let request = LinuxCloneRequest::from_clone_syscall(
            (LinuxCloneFlags::VFORK | LinuxCloneFlags::VM).bits() | abi::SIGCHLD as u64,
            0,
            0,
            0,
            0,
            LinuxCloneTlsMode::FsBase,
            0x401000,
        );

        let flags = request.host_process_clone_flags();

        assert_eq!(flags & LinuxCloneFlags::VFORK.bits() as usize, 0);
        assert_eq!(flags & LinuxCloneFlags::VM.bits() as usize, 0);
        assert_eq!(flags & 0xff, abi::SIGCHLD as usize);
    }

    #[test]
    fn vfork_does_not_use_shared_host_vm_path() {
        let vfork = LinuxCloneRequest::from_clone_syscall(
            (LinuxCloneFlags::VFORK | LinuxCloneFlags::VM).bits() | abi::SIGCHLD as u64,
            0,
            0,
            0,
            0,
            LinuxCloneTlsMode::FsBase,
            0x401000,
        );
        let clone_vm = LinuxCloneRequest::from_clone_syscall(
            LinuxCloneFlags::VM.bits() | abi::SIGCHLD as u64,
            0,
            0,
            0,
            0,
            LinuxCloneTlsMode::FsBase,
            0x401000,
        );

        assert!(!vfork.uses_shared_host_vm());
        assert!(clone_vm.uses_shared_host_vm());
    }

    #[test]
    fn clone3_encodes_exit_signal_in_the_host_clone_flags() {
        let args = GuestClone3Args {
            flags: LinuxCloneFlags::FS.bits(),
            exit_signal: abi::SIGCHLD as u64,
            ..Default::default()
        };
        let request = LinuxCloneRequest::from_clone3_args(args, LinuxCloneTlsMode::FsBase, 0);
        assert_eq!(
            request.host_process_clone_flags(),
            abi::CLONE_FS | abi::SIGCHLD as usize
        );
    }

    #[test]
    fn clone3_rejects_flags_and_signals_that_cannot_be_encoded() {
        for (flags, signal, errno) in [
            (0, 65, abi::EINVAL),
            (0, 1_u64 << 32, abi::EINVAL),
            (0x10900, 17, abi::EINVAL),
            (0x8000, 17, abi::EINVAL),
            (17, 0, abi::EINVAL),
            (LinuxCloneFlags::NEWTIME.bits(), 0, abi::EOPNOTSUPP),
            (LinuxCloneFlags::CLEAR_SIGHAND.bits(), 0, abi::ENOSYS),
        ] {
            let args = GuestClone3Args {
                flags,
                exit_signal: signal,
                ..Default::default()
            };
            assert_eq!(args.validate(), Err(errno));
        }
    }
}
