use core::mem::{MaybeUninit, size_of};
use core::slice;

use runtime::frontend::GuestMode;

use super::{
    ERRNO_EINVAL, ERRNO_EPERM, LinuxSyscallDispatcher, guest_siginfo_from_host,
    host_siginfo_from_guest, map_frontend_memory_error, map_memory_error_for_guest, read_guest_pod,
    write_guest_pod,
};
use crate::abi::{self, GuestIovec64, GuestSigInfo};
use crate::host_abi as libc;
use crate::{hostcalls, snap};

impl LinuxSyscallDispatcher {
    pub(super) fn handle_ptrace(
        &self,
        guest_mode: GuestMode,
        request: u64,
        pid: u64,
        addr: u64,
        data: u64,
    ) -> Result<u64, i32> {
        match request {
            crate::abi::PTRACE_GETREGS => self.handle_ptrace_getregs(guest_mode, pid, data),
            crate::abi::PTRACE_SETREGS => self.handle_ptrace_setregs(guest_mode, pid, data),
            crate::abi::PTRACE_GETREGSET => self.handle_ptrace_getregset(pid, addr, data),
            crate::abi::PTRACE_SETREGSET => self.handle_ptrace_setregset(pid, addr, data),
            crate::abi::PTRACE_SETOPTIONS => self.handle_ptrace_setoptions(pid, data),
            crate::abi::PTRACE_GETSIGINFO => self.handle_ptrace_getsiginfo(pid, data),
            crate::abi::PTRACE_SETSIGINFO => self.handle_ptrace_setsiginfo(pid, data),
            crate::abi::PTRACE_GETSIGMASK => self.handle_ptrace_getsigmask(pid, addr, data),
            crate::abi::PTRACE_SETSIGMASK => self.handle_ptrace_setsigmask(pid, addr, data),
            crate::abi::PTRACE_GETEVENTMSG => self.handle_ptrace_geteventmsg(pid, data),
            crate::abi::PTRACE_PEEKUSER => self.handle_ptrace_peekuser(pid, addr, data),
            crate::abi::PTRACE_POKEUSER => self.handle_ptrace_pokeuser(pid, addr, data),
            crate::abi::PTRACE_TRACEME => self.handle_ptrace_traceme(),
            crate::abi::PTRACE_CONT => self.handle_ptrace_resume(pid, data, false),
            crate::abi::PTRACE_SYSCALL => self.handle_ptrace_resume(pid, data, true),
            crate::abi::PTRACE_SYSEMU => self.handle_ptrace_sysemu(pid, data),
            crate::abi::PTRACE_ATTACH
            | crate::abi::PTRACE_SEIZE
            | crate::abi::PTRACE_DETACH
            | crate::abi::PTRACE_POKETEXT
            | crate::abi::PTRACE_POKEDATA => {
                if request == crate::abi::PTRACE_DETACH {
                    snap::prepare_sysemu_detach(&self.process, pid);
                }
                let synthetic_detach_signal = (request == crate::abi::PTRACE_DETACH && data == 0)
                    .then(|| snap::detach_signal(&self.process, pid))
                    .flatten();
                let detach_signal = synthetic_detach_signal.unwrap_or(data);
                hostcalls::ptrace(
                    request as usize,
                    pid as i32,
                    addr as usize,
                    detach_signal as usize,
                )
                .map(|value| {
                    if request == crate::abi::PTRACE_DETACH {
                        if let Some(signal) = synthetic_detach_signal {
                            let _ = hostcalls::kill(pid as i32, signal as i32);
                            let _ = hostcalls::kill(pid as i32, libc::SIGCONT);
                        }
                    }
                    if matches!(
                        request,
                        crate::abi::PTRACE_ATTACH | crate::abi::PTRACE_SEIZE
                    ) {
                        snap::mark_attached(&self.process, pid);
                    } else if request == crate::abi::PTRACE_DETACH {
                        snap::mark_detached(&self.process, pid);
                    }
                    value as u64
                })
            }
            _ => hostcalls::ptrace(request as usize, pid as i32, addr as usize, data as usize)
                .map(|value| value as u64),
        }
    }

    fn handle_ptrace_traceme(&self) -> Result<u64, i32> {
        let pid = hostcalls::getpid();
        snap::enable_traceme(&self.process, pid);
        hostcalls::ptrace(crate::abi::PTRACE_TRACEME as usize, 0, 0, 0).map(|value| value as u64)
    }

    fn handle_ptrace_getregset(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        if addr != crate::abi::NT_PRSTATUS {
            return Err(ERRNO_EPERM);
        }
        let Some(regs) = snap::read_regs(&self.process, pid) else {
            return hostcalls::ptrace(
                crate::abi::PTRACE_GETREGSET as usize,
                pid as i32,
                addr as usize,
                data as usize,
            )
            .map(|value| value as u64);
        };

        let mut iov = read_guest_pod::<GuestIovec64>(&self.process, data)?;
        let regs_len = size_of::<snap::X64UserRegs>() as u64;
        let write_len = iov.iov_len.min(regs_len);
        let bytes = unsafe {
            slice::from_raw_parts(
                (&regs as *const snap::X64UserRegs).cast::<u8>(),
                write_len as usize,
            )
        };
        self.process
            .write_memory(iov.iov_base, bytes)
            .map_err(map_memory_error_for_guest)?;
        iov.iov_len = regs_len;
        write_guest_pod(&self.process, data, &iov)?;
        Ok(0)
    }

    fn handle_ptrace_getregs(
        &self,
        guest_mode: GuestMode,
        pid: u64,
        data: u64,
    ) -> Result<u64, i32> {
        match guest_mode {
            GuestMode::X86 => {
                let regs = snap::read_regs(&self.process, pid)
                    .filter(|regs| !x64_user_regs_empty(regs))
                    .map(x86_user_regs_from_x64)
                    .unwrap_or_else(default_x86_user_regs);
                write_guest_pod(&self.process, data, &regs)?;
            }
            GuestMode::X86_64 => {
                let regs = snap::read_regs(&self.process, pid)
                    .filter(|regs| !x64_user_regs_empty(regs))
                    .unwrap_or_else(default_x64_user_regs);
                write_guest_pod(&self.process, data, &regs)?;
            }
        }
        Ok(0)
    }

    fn handle_ptrace_setregset(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        if addr != crate::abi::NT_PRSTATUS {
            return Err(ERRNO_EPERM);
        }

        let iov = read_guest_pod::<GuestIovec64>(&self.process, data)?;
        if iov.iov_len < size_of::<snap::X64UserRegs>() as u64 {
            return Err(ERRNO_EINVAL);
        }

        let mut regs = snap::read_regs(&self.process, pid).unwrap_or_default();
        let bytes = unsafe {
            slice::from_raw_parts_mut(
                (&mut regs as *mut snap::X64UserRegs).cast::<u8>(),
                size_of::<snap::X64UserRegs>(),
            )
        };
        self.process
            .read_memory(iov.iov_base, bytes)
            .map_err(map_frontend_memory_error)?;
        if snap::set_regs(&self.process, pid, &regs) {
            Ok(0)
        } else {
            hostcalls::ptrace(
                crate::abi::PTRACE_SETREGSET as usize,
                pid as i32,
                addr as usize,
                data as usize,
            )
            .map(|value| value as u64)
        }
    }

    fn handle_ptrace_setregs(
        &self,
        guest_mode: GuestMode,
        pid: u64,
        data: u64,
    ) -> Result<u64, i32> {
        let regs = match guest_mode {
            GuestMode::X86 => {
                let regs = read_guest_pod::<snap::X86UserRegs>(&self.process, data)?;
                x64_user_regs_from_x86(
                    snap::read_regs(&self.process, pid).unwrap_or_default(),
                    regs,
                )
            }
            GuestMode::X86_64 => read_guest_pod::<snap::X64UserRegs>(&self.process, data)?,
        };
        if snap::set_regs(&self.process, pid, &regs) {
            Ok(0)
        } else {
            hostcalls::ptrace(
                crate::abi::PTRACE_SETREGS as usize,
                pid as i32,
                0,
                data as usize,
            )
            .map(|value| value as u64)
        }
    }

    fn handle_ptrace_setoptions(&self, pid: u64, data: u64) -> Result<u64, i32> {
        hostcalls::ptrace(
            crate::abi::PTRACE_SETOPTIONS as usize,
            pid as i32,
            0,
            data as usize,
        )?;
        snap::set_ptrace_options(&self.process, pid, data);
        Ok(0)
    }

    fn handle_ptrace_getsiginfo(&self, pid: u64, data: u64) -> Result<u64, i32> {
        if let Some(stop) = snap::read_stop(&self.process, pid) {
            if matches!(stop.kind, 2 | 3) {
                write_guest_pod(&self.process, data, &stop.siginfo)?;
                return Ok(0);
            }
        }
        let mut siginfo = MaybeUninit::<libc::siginfo_t>::zeroed();
        hostcalls::ptrace(
            crate::abi::PTRACE_GETSIGINFO as usize,
            pid as i32,
            0,
            siginfo.as_mut_ptr() as usize,
        )?;
        write_guest_pod(
            &self.process,
            data,
            &guest_siginfo_from_host(unsafe { siginfo.assume_init() }),
        )?;
        Ok(0)
    }

    fn handle_ptrace_setsiginfo(&self, pid: u64, data: u64) -> Result<u64, i32> {
        let guest = read_guest_pod::<GuestSigInfo>(&self.process, data)?;
        let mut host = host_siginfo_from_guest(&guest);
        hostcalls::ptrace(
            crate::abi::PTRACE_SETSIGINFO as usize,
            pid as i32,
            0,
            (&mut host as *mut libc::siginfo_t) as usize,
        )?;
        Ok(0)
    }

    fn handle_ptrace_getsigmask(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        let mut mask = 0_u64;
        hostcalls::ptrace(
            crate::abi::PTRACE_GETSIGMASK as usize,
            pid as i32,
            addr as usize,
            (&mut mask as *mut u64) as usize,
        )?;
        write_guest_pod(&self.process, data, &mask)?;
        Ok(0)
    }

    fn handle_ptrace_setsigmask(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        let mask = read_guest_pod::<u64>(&self.process, data)?;
        hostcalls::ptrace(
            crate::abi::PTRACE_SETSIGMASK as usize,
            pid as i32,
            addr as usize,
            (&mask as *const u64) as usize,
        )?;
        Ok(0)
    }

    fn handle_ptrace_geteventmsg(&self, pid: u64, data: u64) -> Result<u64, i32> {
        let mut eventmsg = 0_u64;
        hostcalls::ptrace(
            crate::abi::PTRACE_GETEVENTMSG as usize,
            pid as i32,
            0,
            (&mut eventmsg as *mut u64) as usize,
        )?;
        if eventmsg != 0 {
            if let Some(options) = snap::ptrace_options(&self.process, pid) {
                let _ = hostcalls::ptrace(
                    crate::abi::PTRACE_SETOPTIONS as usize,
                    eventmsg as i32,
                    0,
                    options as usize,
                );
                snap::set_ptrace_options(&self.process, eventmsg, options);
            }
        }
        write_guest_pod(&self.process, data, &eventmsg)?;
        Ok(0)
    }

    fn handle_ptrace_peekuser(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        let Some(mut regs) = snap::read_regs(&self.process, pid) else {
            let offset = usize::try_from(addr).map_err(|_| abi::EIO)?;
            let default = default_x64_user_regs();
            let bytes = unsafe {
                slice::from_raw_parts(
                    (&default as *const snap::X64UserRegs).cast::<u8>(),
                    size_of::<snap::X64UserRegs>(),
                )
            };
            let field = bytes
                .get(offset..offset.saturating_add(size_of::<u64>()))
                .ok_or(abi::EIO)?;
            let mut raw = [0_u8; size_of::<u64>()];
            raw.copy_from_slice(field);
            let value = u64::from_le_bytes(raw);
            if data != 0 {
                write_guest_pod(&self.process, data, &value)?;
                return Ok(0);
            }
            return Ok(value);
        };
        if regs.cs == 0 && regs.ss == 0 && regs.rip == 0 && regs.rsp == 0 {
            regs = default_x64_user_regs();
        }
        let offset = usize::try_from(addr).map_err(|_| abi::EIO)?;
        if offset == core::mem::offset_of!(snap::X64UserRegs, cs) {
            let value = match regs.cs {
                0 | 0xffff_ffff_ffff_ffff => default_x64_user_regs().cs,
                value if value > 0xffff => default_x64_user_regs().cs,
                value => value,
            };
            if data != 0 {
                write_guest_pod(&self.process, data, &value)?;
                return Ok(0);
            }
            return Ok(value);
        }
        if offset == core::mem::offset_of!(snap::X64UserRegs, ss) {
            let value = match regs.ss {
                0 | 0xffff_ffff_ffff_ffff => default_x64_user_regs().ss,
                value if value > 0xffff => default_x64_user_regs().ss,
                value => value,
            };
            if data != 0 {
                write_guest_pod(&self.process, data, &value)?;
                return Ok(0);
            }
            return Ok(value);
        }
        if offset == core::mem::offset_of!(snap::X64UserRegs, orig_rax) {
            if data != 0 {
                write_guest_pod(&self.process, data, &regs.orig_rax)?;
                return Ok(0);
            }
            return Ok(regs.orig_rax);
        }
        if offset == core::mem::offset_of!(snap::X64UserRegs, rax) {
            if data != 0 {
                write_guest_pod(&self.process, data, &regs.rax)?;
                return Ok(0);
            }
            return Ok(regs.rax);
        }
        let bytes = unsafe {
            slice::from_raw_parts(
                (&regs as *const snap::X64UserRegs).cast::<u8>(),
                size_of::<snap::X64UserRegs>(),
            )
        };
        let field = bytes
            .get(offset..offset.saturating_add(size_of::<u64>()))
            .ok_or(abi::EIO)?;
        let mut raw = [0_u8; size_of::<u64>()];
        raw.copy_from_slice(field);
        let value = u64::from_le_bytes(raw);
        if data != 0 {
            write_guest_pod(&self.process, data, &value)?;
            return Ok(0);
        }
        Ok(value)
    }

    fn handle_ptrace_pokeuser(&self, pid: u64, addr: u64, data: u64) -> Result<u64, i32> {
        let Some(mut regs) = snap::read_regs(&self.process, pid) else {
            return hostcalls::ptrace(
                crate::abi::PTRACE_POKEUSER as usize,
                pid as i32,
                addr as usize,
                data as usize,
            )
            .map(|value| value as u64);
        };
        let offset = usize::try_from(addr).map_err(|_| abi::EIO)?;
        let bytes = unsafe {
            slice::from_raw_parts_mut(
                (&mut regs as *mut snap::X64UserRegs).cast::<u8>(),
                size_of::<snap::X64UserRegs>(),
            )
        };
        let field = bytes
            .get_mut(offset..offset.saturating_add(size_of::<u64>()))
            .ok_or(abi::EIO)?;
        field.copy_from_slice(&data.to_le_bytes());
        if snap::set_regs(&self.process, pid, &regs) {
            Ok(0)
        } else {
            hostcalls::ptrace(
                crate::abi::PTRACE_POKEUSER as usize,
                pid as i32,
                addr as usize,
                data as usize,
            )
            .map(|value| value as u64)
        }
    }

    fn handle_ptrace_resume(&self, pid: u64, data: u64, syscall_stop: bool) -> Result<u64, i32> {
        let synthetic = if syscall_stop {
            snap::request_resume_syscall(&self.process, pid)
        } else {
            snap::request_resume_continue(&self.process, pid)
        };
        let host_request = crate::abi::PTRACE_CONT as usize;
        if synthetic {
            hostcalls::ptrace(host_request, pid as i32, 0, data as usize).map(|value| value as u64)
        } else {
            let request = if syscall_stop {
                crate::abi::PTRACE_SYSCALL
            } else {
                crate::abi::PTRACE_CONT
            };
            hostcalls::ptrace(request as usize, pid as i32, 0, data as usize)
                .map(|value| value as u64)
        }
    }

    fn handle_ptrace_sysemu(&self, pid: u64, data: u64) -> Result<u64, i32> {
        let synthetic = snap::request_resume_sysemu(&self.process, pid);
        let host_request = crate::abi::PTRACE_CONT as usize;
        if synthetic {
            hostcalls::ptrace(host_request, pid as i32, 0, data as usize).map(|value| value as u64)
        } else {
            hostcalls::ptrace(
                crate::abi::PTRACE_SYSEMU as usize,
                pid as i32,
                0,
                data as usize,
            )
            .map(|value| value as u64)
        }
    }
}

fn default_x64_user_regs() -> snap::X64UserRegs {
    snap::X64UserRegs {
        cs: 0x33,
        ss: 0x2b,
        ..Default::default()
    }
}

fn default_x86_user_regs() -> snap::X86UserRegs {
    snap::X86UserRegs {
        xds: 0x2b,
        xes: 0x2b,
        xcs: 0x23,
        eflags: 0x202,
        xss: 0x2b,
        ..Default::default()
    }
}

fn x64_user_regs_empty(regs: &snap::X64UserRegs) -> bool {
    regs.cs == 0 && regs.ss == 0 && regs.rip == 0 && regs.rsp == 0
}

pub(super) fn x86_user_regs_from_x64(regs: snap::X64UserRegs) -> snap::X86UserRegs {
    snap::X86UserRegs {
        ebx: regs.rbx as u32,
        ecx: regs.rcx as u32,
        edx: regs.rdx as u32,
        esi: regs.rsi as u32,
        edi: regs.rdi as u32,
        ebp: regs.rbp as u32,
        eax: regs.rax as u32,
        xds: x86_selector(regs.ds, 0x2b),
        xes: x86_selector(regs.es, 0x2b),
        xfs: x86_selector(regs.fs, 0),
        xgs: x86_selector(regs.gs, 0),
        orig_eax: regs.orig_rax as u32,
        eip: regs.rip as u32,
        xcs: x86_selector(regs.cs, 0x23),
        eflags: regs.eflags as u32,
        esp: regs.rsp as u32,
        xss: x86_selector(regs.ss, 0x2b),
    }
}

fn x64_user_regs_from_x86(
    mut current: snap::X64UserRegs,
    regs: snap::X86UserRegs,
) -> snap::X64UserRegs {
    current.rbx = u64::from(regs.ebx);
    current.rcx = u64::from(regs.ecx);
    current.rdx = u64::from(regs.edx);
    current.rsi = u64::from(regs.esi);
    current.rdi = u64::from(regs.edi);
    current.rbp = u64::from(regs.ebp);
    current.rax = u64::from(regs.eax);
    current.ds = u64::from(regs.xds);
    current.es = u64::from(regs.xes);
    current.fs = u64::from(regs.xfs);
    current.gs = u64::from(regs.xgs);
    current.orig_rax = u64::from(regs.orig_eax);
    current.rip = u64::from(regs.eip);
    current.cs = u64::from(regs.xcs);
    current.eflags = u64::from(regs.eflags);
    current.rsp = u64::from(regs.esp);
    current.ss = u64::from(regs.xss);
    current
}

fn x86_selector(value: u64, fallback: u32) -> u32 {
    let value = value as u32;
    match value {
        0 | u32::MAX => fallback,
        value => value,
    }
}
