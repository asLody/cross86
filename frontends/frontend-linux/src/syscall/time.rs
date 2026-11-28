use core::mem::{MaybeUninit, size_of};
use core::ptr;

use super::*;

fn itimerval_arms_signal(value: &crate::abi::HostItimerval) -> bool {
    value.it_value.tv_sec != 0 || value.it_value.tv_usec != 0
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct GuestUtimbuf {
    actime: i64,
    modtime: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct GuestSysinfo32 {
    uptime: i32,
    loads: [u32; 3],
    totalram: u32,
    freeram: u32,
    sharedram: u32,
    bufferram: u32,
    totalswap: u32,
    freeswap: u32,
    procs: u16,
    pad: u16,
    totalhigh: u32,
    freehigh: u32,
    mem_unit: u32,
    _f: [u8; 8],
}

const _: () = assert!(size_of::<GuestUtimbuf>() == 16);
const _: () = assert!(size_of::<GuestSysinfo32>() == 64);

#[inline]
fn sat_u32(value: u64) -> u32 {
    value.min(u64::from(u32::MAX)) as u32
}

#[inline]
fn sat_i32(value: i64) -> i32 {
    value.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

impl GuestSysinfo32 {
    #[inline]
    fn from_host(host: HostSysinfo) -> Self {
        let mut mem_unit = u64::from(host.mem_unit.max(1));
        let mut totalram = host.totalram;
        let mut freeram = host.freeram;
        let mut sharedram = host.sharedram;
        let mut bufferram = host.bufferram;
        let mut totalswap = host.totalswap;
        let mut freeswap = host.freeswap;
        let mut totalhigh = host.totalhigh;
        let mut freehigh = host.freehigh;

        let max_mem = totalram
            | freeram
            | sharedram
            | bufferram
            | totalswap
            | freeswap
            | totalhigh
            | freehigh;
        if max_mem > u64::from(u32::MAX) {
            let bitcount = 64 - max_mem.leading_zeros() - 32;
            let mut shift = bitcount;
            while shift > 0 && (mem_unit << 1) <= u64::from(u32::MAX) {
                mem_unit <<= 1;
                shift -= 1;
            }
            let applied = bitcount - shift;
            totalram >>= applied;
            freeram >>= applied;
            sharedram >>= applied;
            bufferram >>= applied;
            totalswap >>= applied;
            freeswap >>= applied;
            totalhigh >>= applied;
            freehigh >>= applied;
        }

        Self {
            uptime: sat_i32(host.uptime),
            loads: [
                sat_u32(host.loads[0]),
                sat_u32(host.loads[1]),
                sat_u32(host.loads[2]),
            ],
            totalram: sat_u32(totalram),
            freeram: sat_u32(freeram),
            sharedram: sat_u32(sharedram),
            bufferram: sat_u32(bufferram),
            totalswap: sat_u32(totalswap),
            freeswap: sat_u32(freeswap),
            procs: host.procs,
            pad: 0,
            totalhigh: sat_u32(totalhigh),
            freehigh: sat_u32(freehigh),
            mem_unit: sat_u32(mem_unit),
            _f: [0; 8],
        }
    }
}

pub(super) trait TimeSyscalls {
    fn handle_clock_gettime(&self, clock_id: i32, guest_addr: u64) -> Result<(), i32>;
    fn handle_clock_getres(&self, clock_id: i32, guest_addr: u64) -> Result<(), i32>;
    fn handle_gettimeofday(&self, guest_tv_addr: u64, guest_tz_addr: u64) -> Result<(), i32>;
    fn handle_getcpu(&self, cpu_addr: u64, node_addr: u64, cache_addr: u64) -> Result<(), i32>;
    fn handle_times(&self, guest_addr: u64) -> Result<i64, i32>;
    fn handle_getrusage(&self, who: i32, usage_addr: u64) -> Result<(), i32>;
    fn handle_sysinfo(&self, info_addr: u64) -> Result<(), i32>;
    fn handle_sysinfo32(&self, info_addr: u64) -> Result<(), i32>;
    fn handle_setitimer(&self, which: i32, new_addr: u64, old_addr: u64) -> Result<(), i32>;
    fn handle_getitimer(&self, which: i32, old_addr: u64) -> Result<(), i32>;
    fn handle_alarm(&self, seconds: u32) -> Result<u64, i32>;
    fn handle_timerfd_create(&self, clockid: i32, flags: i32) -> Result<i32, i32>;
    fn handle_timerfd_settime(
        &self,
        fd: i32,
        flags: i32,
        new_addr: u64,
        old_addr: u64,
    ) -> Result<(), i32>;
    fn handle_timerfd_gettime(&self, fd: i32, curr_addr: u64) -> Result<(), i32>;
    fn handle_pause(&self) -> Result<(), i32>;
    fn handle_nanosleep(&self, request_addr: u64, remain_addr: u64) -> Result<(), i32>;
    fn handle_clock_nanosleep(
        &self,
        clock_id: i32,
        flags: i32,
        request_addr: u64,
        remain_addr: u64,
    ) -> Result<(), i32>;
    fn handle_utime(&self, path_addr: u64, times_addr: u64) -> Result<(), i32>;
    fn handle_utimes(&self, path_addr: u64, times_addr: u64) -> Result<(), i32>;
    fn handle_futimesat(&self, dirfd: i32, path_addr: u64, times_addr: u64) -> Result<(), i32>;
    fn handle_futimesat32(&self, dirfd: i32, path_addr: u64, times_addr: u64) -> Result<(), i32>;
}

impl TimeSyscalls for LinuxSyscallDispatcher {
    fn handle_clock_gettime(&self, clock_id: i32, guest_addr: u64) -> Result<(), i32> {
        let host = match crate::vdso_host::host_vdso_clock_gettime(clock_id) {
            Some(ts) => ts,
            None => hostcalls::clock_gettime(clock_id)?,
        };
        let guest_timespec = GuestTimespec::from_host(host);
        write_guest_pod(&self.process, guest_addr, &guest_timespec)
    }

    fn handle_clock_getres(&self, clock_id: i32, guest_addr: u64) -> Result<(), i32> {
        if guest_addr == 0 {
            hostcalls::clock_getres(clock_id)?;
            return Ok(());
        }
        let host = hostcalls::clock_getres(clock_id)?;
        let guest_timespec = GuestTimespec::from_host(host);
        write_guest_pod(&self.process, guest_addr, &guest_timespec)
    }

    fn handle_gettimeofday(&self, guest_tv_addr: u64, guest_tz_addr: u64) -> Result<(), i32> {
        let host = match crate::vdso_host::host_vdso_clock_gettime(0) {
            Some(ts) => ts,
            None => hostcalls::clock_gettime(0)?,
        };
        if guest_tv_addr != 0 {
            let guest_timeval = GuestTimeval::from_host_realtime(host);
            write_guest_pod(&self.process, guest_tv_addr, &guest_timeval)?;
        }
        if guest_tz_addr != 0 {
            write_guest_pod(&self.process, guest_tz_addr, &GuestTimezone::default())?;
        }
        Ok(())
    }

    fn handle_getcpu(&self, cpu_addr: u64, node_addr: u64, _cache_addr: u64) -> Result<(), i32> {
        let (cpu, node) = match crate::vdso_host::host_vdso_getcpu() {
            Some(pair) => pair,
            None => hostcalls::getcpu()?,
        };
        if cpu_addr != 0 {
            write_guest_pod(&self.process, cpu_addr, &cpu)?;
        }
        if node_addr != 0 {
            write_guest_pod(&self.process, node_addr, &node)?;
        }
        Ok(())
    }

    fn handle_times(&self, guest_addr: u64) -> Result<i64, i32> {
        let mut tms = MaybeUninit::<HostTms>::zeroed();
        let ticks = hostcalls::times(if guest_addr == 0 {
            ptr::null_mut()
        } else {
            tms.as_mut_ptr()
        })?;
        if guest_addr != 0 {
            let tms = unsafe {
                // SAFETY: the successful syscall initialized the struct when the guest passed a buffer.
                tms.assume_init()
            };
            write_guest_pod(&self.process, guest_addr, &tms)?;
        }
        Ok(ticks)
    }

    fn handle_getrusage(&self, who: i32, usage_addr: u64) -> Result<(), i32> {
        self.with_guest_out_pod::<HostRusage, _, _>(usage_addr, |usage| {
            hostcalls::getrusage(who, usage)
        })
    }

    fn handle_sysinfo(&self, info_addr: u64) -> Result<(), i32> {
        self.with_guest_out_pod::<HostSysinfo, _, _>(info_addr, hostcalls::sysinfo)
    }

    fn handle_sysinfo32(&self, info_addr: u64) -> Result<(), i32> {
        let mut host = MaybeUninit::<HostSysinfo>::zeroed();
        hostcalls::sysinfo(host.as_mut_ptr())?;
        let guest = GuestSysinfo32::from_host(unsafe {
            // SAFETY: sysinfo succeeded and initialized the host struct.
            host.assume_init()
        });
        write_guest_pod(&self.process, info_addr, &guest)
    }

    fn handle_setitimer(&self, which: i32, new_addr: u64, old_addr: u64) -> Result<(), i32> {
        let new_value = (new_addr != 0)
            .then(|| read_guest_pod::<GuestItimerval>(&self.process, new_addr))
            .transpose()?
            .map(GuestItimerval::to_host);
        let mut old_value = (old_addr != 0).then_some(crate::abi::HostItimerval::default());
        hostcalls::setitimer(which, new_value.as_ref(), old_value.as_mut())?;
        if new_value.as_ref().is_some_and(itimerval_arms_signal) {
            self.note_cache_all();
        }
        if let Some(old_value) = old_value {
            let guest_old = GuestItimerval::from_host(old_value);
            write_guest_pod(&self.process, old_addr, &guest_old)?;
        }
        Ok(())
    }

    fn handle_getitimer(&self, which: i32, old_addr: u64) -> Result<(), i32> {
        let mut old_value = crate::abi::HostItimerval::default();
        hostcalls::getitimer(which, &mut old_value)?;
        let guest_old = GuestItimerval::from_host(old_value);
        write_guest_pod(&self.process, old_addr, &guest_old)
    }

    fn handle_alarm(&self, seconds: u32) -> Result<u64, i32> {
        let mut old_value = crate::abi::HostItimerval::default();
        hostcalls::getitimer(libc::ITIMER_REAL, &mut old_value)?;

        let new_value = crate::abi::HostItimerval {
            it_interval: crate::abi::HostTimeval {
                tv_sec: 0,
                tv_usec: 0,
            },
            it_value: crate::abi::HostTimeval {
                tv_sec: i64::from(seconds),
                tv_usec: 0,
            },
        };
        hostcalls::setitimer(libc::ITIMER_REAL, Some(&new_value), None)?;
        if seconds != 0 {
            self.note_cache_all();
        }

        let remaining = if old_value.it_value.tv_usec > 0 {
            old_value.it_value.tv_sec.saturating_add(1)
        } else {
            old_value.it_value.tv_sec
        };
        Ok(remaining.max(0) as u64)
    }

    fn handle_timerfd_create(&self, clockid: i32, flags: i32) -> Result<i32, i32> {
        hostcalls::timerfd_create(clockid, flags)
    }

    fn handle_timerfd_settime(
        &self,
        fd: i32,
        flags: i32,
        new_addr: u64,
        old_addr: u64,
    ) -> Result<(), i32> {
        let new_value = read_guest_pod::<GuestItimerspec>(&self.process, new_addr)?.to_host();
        let mut old_value = HostItimerspec {
            it_interval: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
            it_value: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
        };
        hostcalls::timerfd_settime(
            fd,
            flags,
            &new_value,
            if old_addr == 0 {
                ptr::null_mut()
            } else {
                &mut old_value
            },
        )?;
        if old_addr != 0 {
            let guest_old = GuestItimerspec::from_host(old_value);
            write_guest_pod(&self.process, old_addr, &guest_old)?;
        }
        Ok(())
    }

    fn handle_timerfd_gettime(&self, fd: i32, curr_addr: u64) -> Result<(), i32> {
        let mut current = HostItimerspec {
            it_interval: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
            it_value: libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            },
        };
        hostcalls::timerfd_gettime(fd, &mut current)?;
        let guest_current = GuestItimerspec::from_host(current);
        write_guest_pod(&self.process, curr_addr, &guest_current)
    }

    fn handle_pause(&self) -> Result<(), i32> {
        let pid = hostcalls::getpid();
        if snap::is_traced(&self.process, pid) {
            loop {
                if let Some(result) = snap::consume_forced_pause_result(&self.process, pid) {
                    return syscall_result_from_rax(result);
                }
                if !snap::is_traced(&self.process, pid) {
                    return Err(abi::EINTR);
                }
                let _ = hostcalls::sched_yield();
            }
        }
        loop {
            match hostcalls::pause() {
                Ok(()) => return Ok(()),
                Err(errno) => {
                    if errno == abi::EINTR {
                        if let Some(result) = snap::consume_forced_pause_result(&self.process, pid)
                        {
                            return syscall_result_from_rax(result);
                        }
                        if snap::is_traced(&self.process, pid) {
                            continue;
                        }
                    }
                    return Err(errno);
                }
            }
        }
    }

    fn handle_nanosleep(&self, request_addr: u64, remain_addr: u64) -> Result<(), i32> {
        let request = read_guest_pod::<GuestTimespec>(&self.process, request_addr)?.to_host();
        let mut remain = HostTimespec::default();
        match hostcalls::nanosleep(
            &request,
            if remain_addr == 0 {
                ptr::null_mut()
            } else {
                &mut remain
            },
        ) {
            Ok(()) => Ok(()),
            Err(errno) => {
                if errno == abi::EINTR && remain_addr != 0 {
                    let guest_remain = GuestTimespec::from_host(remain);
                    write_guest_pod(&self.process, remain_addr, &guest_remain)?;
                }
                Err(errno)
            }
        }
    }

    fn handle_clock_nanosleep(
        &self,
        clock_id: i32,
        flags: i32,
        request_addr: u64,
        remain_addr: u64,
    ) -> Result<(), i32> {
        const TIMER_ABSTIME: i32 = 1;
        let request = read_guest_pod::<GuestTimespec>(&self.process, request_addr)?.to_host();
        let mut remain = HostTimespec::default();
        let track_remain = (flags & TIMER_ABSTIME) == 0 && remain_addr != 0;
        match hostcalls::clock_nanosleep(
            clock_id,
            flags,
            &request,
            track_remain.then_some(&mut remain),
        ) {
            Ok(()) => Ok(()),
            Err(errno) => {
                if errno == abi::EINTR && track_remain {
                    let guest_remain = GuestTimespec::from_host(remain);
                    write_guest_pod(&self.process, remain_addr, &guest_remain)?;
                }
                Err(errno)
            }
        }
    }

    fn handle_utime(&self, path_addr: u64, times_addr: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let times = if times_addr == 0 {
            None
        } else {
            let guest = read_guest_pod::<GuestUtimbuf>(&self.process, times_addr)?;
            Some([
                HostTimespec {
                    tv_sec: guest.actime,
                    tv_nsec: 0,
                },
                HostTimespec {
                    tv_sec: guest.modtime,
                    tv_nsec: 0,
                },
            ])
        };

        hostcalls::utimensat(
            abi::AT_FDCWD,
            path.as_ptr().cast(),
            times.as_ref().map_or(ptr::null(), |value| value.as_ptr()),
            0,
        )
    }

    fn handle_utimes(&self, path_addr: u64, times_addr: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let times = read_optional_timeval_pair(&self.process, times_addr)?;
        hostcalls::utimensat(
            abi::AT_FDCWD,
            path.as_ptr().cast(),
            times.as_ref().map_or(ptr::null(), |value| value.as_ptr()),
            0,
        )
    }

    fn handle_futimesat(&self, dirfd: i32, path_addr: u64, times_addr: u64) -> Result<(), i32> {
        let path = if path_addr == 0 {
            None
        } else {
            Some(guest_path_cstring(&self.process, path_addr)?)
        };
        let times = read_optional_timeval_pair(&self.process, times_addr)?;
        hostcalls::utimensat(
            dirfd,
            path.as_ref()
                .map_or(ptr::null(), |path| path.as_ptr().cast()),
            times.as_ref().map_or(ptr::null(), |value| value.as_ptr()),
            0,
        )
    }

    fn handle_futimesat32(&self, dirfd: i32, path_addr: u64, times_addr: u64) -> Result<(), i32> {
        let path = if path_addr == 0 {
            None
        } else {
            Some(guest_path_cstring(&self.process, path_addr)?)
        };
        let times = read_optional_timeval32_pair(&self.process, times_addr)?;
        hostcalls::utimensat(
            dirfd,
            path.as_ref()
                .map_or(ptr::null(), |path| path.as_ptr().cast()),
            times.as_ref().map_or(ptr::null(), |value| value.as_ptr()),
            0,
        )
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct GuestTimeval32 {
    tv_sec: i32,
    tv_usec: i32,
}

const _: () = assert!(size_of::<GuestTimeval32>() == 8);

fn read_optional_timeval_pair(
    process: &LinuxProcess,
    times_addr: u64,
) -> Result<Option<[HostTimespec; 2]>, i32> {
    if times_addr == 0 {
        return Ok(None);
    }

    let first = read_guest_pod::<GuestTimeval>(process, times_addr)?;
    let second =
        read_guest_pod::<GuestTimeval>(process, times_addr + size_of::<GuestTimeval>() as u64)?;
    Ok(Some([
        timeval_to_timespec(first)?,
        timeval_to_timespec(second)?,
    ]))
}

fn read_optional_timeval32_pair(
    process: &LinuxProcess,
    times_addr: u64,
) -> Result<Option<[HostTimespec; 2]>, i32> {
    if times_addr == 0 {
        return Ok(None);
    }

    let first = read_guest_pod::<GuestTimeval32>(process, times_addr)?;
    let second =
        read_guest_pod::<GuestTimeval32>(process, times_addr + size_of::<GuestTimeval32>() as u64)?;
    Ok(Some([
        timeval_to_timespec(GuestTimeval {
            tv_sec: i64::from(first.tv_sec),
            tv_usec: i64::from(first.tv_usec),
        })?,
        timeval_to_timespec(GuestTimeval {
            tv_sec: i64::from(second.tv_sec),
            tv_usec: i64::from(second.tv_usec),
        })?,
    ]))
}

fn timeval_to_timespec(timeval: GuestTimeval) -> Result<HostTimespec, i32> {
    if !(0..1_000_000).contains(&timeval.tv_usec) {
        return Err(ERRNO_EINVAL);
    }
    Ok(HostTimespec {
        tv_sec: timeval.tv_sec,
        tv_nsec: timeval.tv_usec * 1_000,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sysinfo32_scales_mem_unit_for_large_memory() {
        let host = HostSysinfo {
            uptime: 1234,
            loads: [1, 2, 3],
            totalram: 16_u64 << 30,
            freeram: 6_u64 << 30,
            sharedram: 1_u64 << 30,
            bufferram: 512_u64 << 20,
            totalswap: 8_u64 << 30,
            freeswap: 4_u64 << 30,
            procs: 99,
            pad: 0,
            totalhigh: 0,
            freehigh: 0,
            mem_unit: 1,
            _f: [0; 0],
        };
        let guest = GuestSysinfo32::from_host(host);
        assert!(guest.mem_unit > 1);
        assert_eq!(
            u64::from(guest.totalram) * u64::from(guest.mem_unit),
            16_u64 << 30
        );
        assert_eq!(
            u64::from(guest.freeram) * u64::from(guest.mem_unit),
            6_u64 << 30
        );
        assert_eq!(
            u64::from(guest.totalswap) * u64::from(guest.mem_unit),
            8_u64 << 30
        );
    }
}
