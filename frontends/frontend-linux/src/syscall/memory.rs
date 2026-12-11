use alloc::borrow::ToOwned;
use alloc::string::String;
use alloc::vec;
use core::ffi::c_void;
use core::mem::size_of;

use runtime::frontend::GuestMode;

use super::*;

const MPOL_DEFAULT: i32 = 0;
const MPOL_F_NODE: usize = 1 << 0;
const MPOL_F_ADDR: usize = 1 << 1;
const MPOL_F_MEMS_ALLOWED: usize = 1 << 2;

pub(super) struct MmapArgs {
    pub(super) addr: u64,
    pub(super) len: u64,
    pub(super) prot: u64,
    pub(super) flags: u64,
    pub(super) fd: i32,
    pub(super) offset: u64,
}

#[derive(Copy, Clone)]
struct NumaPolicyQuery {
    mode_addr: u64,
    nodemask_addr: u64,
    maxnode: usize,
    addr: u64,
    flags: usize,
}

impl NumaPolicyQuery {
    fn new(
        mode_addr: u64,
        nodemask_addr: u64,
        maxnode: u64,
        addr: u64,
        flags: u64,
    ) -> Result<Self, i32> {
        Ok(Self {
            mode_addr,
            nodemask_addr,
            maxnode: usize::try_from(maxnode).map_err(|_| ERRNO_EINVAL)?,
            addr,
            flags: usize::try_from(flags).map_err(|_| ERRNO_EINVAL)?,
        })
    }

    fn ask_host(self) -> Result<(), i32> {
        hostcalls::get_mempolicy(
            guest_syscall_ptr_mut(self.mode_addr),
            guest_syscall_ptr_mut(self.nodemask_addr),
            self.maxnode,
            guest_syscall_ptr_mut(self.addr),
            self.flags,
        )
    }

    const fn wants_allowed(self) -> bool {
        (self.flags & MPOL_F_MEMS_ALLOWED) != 0
    }

    const fn wants_node(self) -> bool {
        (self.flags & MPOL_F_NODE) != 0
    }

    const fn wants_addr(self) -> bool {
        (self.flags & MPOL_F_ADDR) != 0
    }
}

struct SingleNodeNumaPolicy;

impl SingleNodeNumaPolicy {
    const NODE_ID: i32 = 0;
    const NODE_MASK: u64 = 1;

    fn answer(process: &LinuxProcess, query: NumaPolicyQuery) -> Result<(), i32> {
        if query.wants_allowed() && (query.wants_node() || query.wants_addr() || query.addr != 0) {
            return Err(ERRNO_EINVAL);
        }
        if query.wants_node() && !query.wants_addr() {
            return Err(ERRNO_EINVAL);
        }
        if query.wants_addr() && query.addr == 0 {
            return Err(ERRNO_EFAULT);
        }

        if query.wants_allowed() {
            write_node0_mask(process, query.nodemask_addr, query.maxnode)?;
            return Ok(());
        }

        if query.wants_node() {
            write_optional_i32(process, query.mode_addr, Self::NODE_ID)?;
        } else {
            write_optional_i32(process, query.mode_addr, MPOL_DEFAULT)?;
            write_empty_mask(process, query.nodemask_addr, query.maxnode)?;
        }
        Ok(())
    }
}

pub(super) trait MemorySyscalls {
    fn handle_madvise(&self, guest_addr: u64, guest_len: u64, advice: i32) -> Result<(), i32>;
    fn handle_msync(&self, guest_addr: u64, guest_len: u64, flags: i32) -> Result<(), i32>;
    fn handle_mincore(
        &self,
        guest_addr: u64,
        guest_len: u64,
        guest_vec_addr: u64,
    ) -> Result<(), i32>;
    fn handle_mlock(&self, guest_addr: u64, guest_len: u64) -> Result<(), i32>;
    fn handle_munlock(&self, guest_addr: u64, guest_len: u64) -> Result<(), i32>;
    fn handle_mlock2(&self, guest_addr: u64, guest_len: u64, flags: u64) -> Result<(), i32>;
    fn handle_mbind(
        &self,
        guest_addr: u64,
        guest_len: u64,
        mode: i32,
        nodemask_addr: u64,
        maxnode: u64,
        flags: u64,
    ) -> Result<(), i32>;
    fn handle_set_mempolicy(&self, mode: i32, nodemask_addr: u64, maxnode: u64) -> Result<(), i32>;
    fn handle_get_mempolicy(
        &self,
        mode_addr: u64,
        nodemask_addr: u64,
        maxnode: u64,
        addr: u64,
        flags: u64,
    ) -> Result<(), i32>;
    fn handle_mmap(&self, guest: &mut GuestContext, args: MmapArgs) -> Result<u64, i32>;
    fn handle_brk(&self, new_end: u64) -> Result<BrkResult, i32>;
    fn handle_munmap(
        &self,
        guest: &GuestContext,
        guest_start: u64,
        guest_len: u64,
    ) -> Result<u64, i32>;
    fn handle_mprotect(
        &self,
        guest: &GuestContext,
        guest_start: u64,
        guest_len: u64,
        prot: u64,
    ) -> Result<u64, i32>;
    fn handle_mremap(
        &self,
        guest: &GuestContext,
        old_guest_start: u64,
        old_guest_len: u64,
        new_guest_len: u64,
        raw_flags: u64,
        new_guest_start: Option<u64>,
    ) -> Result<u64, i32>;
}

impl MemorySyscalls for LinuxSyscallDispatcher {
    fn handle_madvise(&self, guest_addr: u64, guest_len: u64, advice: i32) -> Result<(), i32> {
        self.for_each_guest_host_segment(
            guest_addr,
            guest_len,
            ERRNO_EINVAL,
            |_, host_addr, segment_len| hostcalls::madvise(host_addr, segment_len, advice),
        )
    }

    fn handle_msync(&self, guest_addr: u64, guest_len: u64, flags: i32) -> Result<(), i32> {
        self.for_each_guest_host_segment(
            guest_addr,
            guest_len,
            ERRNO_EINVAL,
            |_, host_addr, segment_len| hostcalls::msync(host_addr, segment_len, flags),
        )
    }

    fn handle_mincore(
        &self,
        guest_addr: u64,
        guest_len: u64,
        guest_vec_addr: u64,
    ) -> Result<(), i32> {
        let Some((guest_end, page_size)) =
            self.validate_guest_page_range(guest_addr, guest_len, ERRNO_ENOMEM)?
        else {
            return Ok(());
        };

        let page_count = guest_len_usize((guest_end - guest_addr) / page_size)?;
        let mut vec = vec![0_u8; page_count];
        let mut offset = 0_usize;
        self.for_each_guest_host_segment(
            guest_addr,
            guest_len,
            ERRNO_ENOMEM,
            |_, host_addr, segment_len| {
                let segment_pages = segment_len / guest_len_usize(page_size)?;
                hostcalls::mincore(
                    host_addr,
                    segment_len,
                    vec[offset..offset + segment_pages].as_mut_ptr(),
                )?;
                offset += segment_pages;
                Ok(())
            },
        )?;
        self.process
            .write_memory(guest_vec_addr, &vec)
            .map_err(map_memory_error_for_guest)
    }

    fn handle_mlock(&self, guest_addr: u64, guest_len: u64) -> Result<(), i32> {
        self.for_each_guest_host_segment(
            guest_addr,
            guest_len,
            ERRNO_ENOMEM,
            |_, host_addr, segment_len| hostcalls::mlock(host_addr.cast_const(), segment_len),
        )
    }

    fn handle_munlock(&self, guest_addr: u64, guest_len: u64) -> Result<(), i32> {
        self.for_each_guest_host_segment(
            guest_addr,
            guest_len,
            ERRNO_ENOMEM,
            |_, host_addr, segment_len| hostcalls::munlock(host_addr.cast_const(), segment_len),
        )
    }

    fn handle_mlock2(&self, guest_addr: u64, guest_len: u64, flags: u64) -> Result<(), i32> {
        let flags = i32::try_from(flags).map_err(|_| ERRNO_EINVAL)?;
        self.for_each_guest_host_segment(
            guest_addr,
            guest_len,
            ERRNO_ENOMEM,
            |_, host_addr, segment_len| {
                hostcalls::mlock2(host_addr.cast_const(), segment_len, flags)
            },
        )
    }

    fn handle_mbind(
        &self,
        guest_addr: u64,
        guest_len: u64,
        mode: i32,
        nodemask_addr: u64,
        maxnode: u64,
        flags: u64,
    ) -> Result<(), i32> {
        hostcalls::mbind(
            guest_syscall_ptr_mut(guest_addr),
            guest_len_usize(guest_len)?,
            mode,
            guest_syscall_ptr(nodemask_addr),
            usize::try_from(maxnode).map_err(|_| ERRNO_EINVAL)?,
            usize::try_from(flags).map_err(|_| ERRNO_EINVAL)?,
        )
    }

    fn handle_set_mempolicy(&self, mode: i32, nodemask_addr: u64, maxnode: u64) -> Result<(), i32> {
        hostcalls::set_mempolicy(
            mode,
            guest_syscall_ptr(nodemask_addr),
            usize::try_from(maxnode).map_err(|_| ERRNO_EINVAL)?,
        )
    }

    fn handle_get_mempolicy(
        &self,
        mode_addr: u64,
        nodemask_addr: u64,
        maxnode: u64,
        addr: u64,
        flags: u64,
    ) -> Result<(), i32> {
        let query = NumaPolicyQuery::new(mode_addr, nodemask_addr, maxnode, addr, flags)?;
        match query.ask_host() {
            Err(ERRNO_ENOSYS) => SingleNodeNumaPolicy::answer(&self.process, query),
            other => other,
        }
    }

    fn handle_mmap(&self, guest: &mut GuestContext, args: MmapArgs) -> Result<u64, i32> {
        let MmapArgs {
            addr,
            len,
            prot,
            flags,
            fd,
            offset,
        } = args;
        if flags & MAP_SHARED != 0 {
            crate::host_tso::share_memory(guest);
        }
        let sharing = flags & (MAP_PRIVATE | MAP_SHARED);
        if sharing == 0 || sharing == (MAP_PRIVATE | MAP_SHARED) {
            return Err(ERRNO_EINVAL);
        }
        let aligned_len = checked_mapping_len(self.process.host_page_size(), len)?;

        let perms = linux_prot_to_perms(prot);
        let fixed_replace = (flags & MAP_FIXED) != 0;
        let fixed_noreplace = (flags & MAP_FIXED_NOREPLACE) != 0;
        let fixed = fixed_replace || fixed_noreplace;
        let fixed_replaces_executable = fixed_replace
            && self.range_intersects_executable_mapping(addr, addr.saturating_add(aligned_len));
        let fixed_replaces_shared_exec_mirror =
            fixed_replace && self.shared_executable_mirror_intersects(addr, aligned_len);
        let fixed_replaces_read_only_data =
            fixed_replace && self.read_only_loads_depend_on(guest, addr, aligned_len);
        if fixed_noreplace {
            let end = addr.checked_add(aligned_len).ok_or(ERRNO_ENOMEM)?;
            if self.range_intersects_mapping(addr, end) {
                return Err(abi::EEXIST);
            }
        }

        enforce_address_space_limit(&self.process, aligned_len)?;

        let mapped_addr = if fixed {
            Some(addr)
        } else if (flags & MAP_32BIT) != 0 && self.process.guest_mode() == GuestMode::X86_64 {
            Some(
                self.process
                    .find_free_guest_range_below(1_u64 << 32, aligned_len)
                    .map_err(errno_from_memory_op)?,
            )
        } else {
            self.usable_mmap_hint(addr, aligned_len)
        };

        if (flags & MAP_ANONYMOUS) != 0 {
            if offset != 0 {
                return Err(ERRNO_EINVAL);
            }
            let mapped = if fixed_replace {
                self.process.replace_anon(
                    addr,
                    len,
                    perms,
                    (flags & MAP_SHARED) != 0,
                    Some("[mmap]".to_owned()),
                )
            } else if fixed {
                self.process.map_anonymous_with_sharing(
                    mapped_addr,
                    len,
                    perms,
                    (flags & MAP_SHARED) != 0,
                    Some("[mmap]".to_owned()),
                )
            } else {
                self.process.map_anonymous_prefer(
                    mapped_addr,
                    len,
                    perms,
                    (flags & MAP_SHARED) != 0,
                    Some("[mmap]".to_owned()),
                )
            }
            .map_err(errno_from_memory_op)?;
            if fixed_replaces_shared_exec_mirror || fixed_replaces_read_only_data {
                self.note_cache_all();
            } else if fixed_replaces_executable {
                self.note_cache_range(mapped, mapped.saturating_add(aligned_len));
            } else {
                self.note_code_mapping_change(mapped, aligned_len);
            }
            return Ok(mapped);
        }

        if fd < 0 {
            return Err(ERRNO_EBADF);
        }
        let shared = sharing == MAP_SHARED;
        let offset = i64::try_from(offset).map_err(|_| ERRNO_EINVAL)?;
        if (offset as u64) % self.process.host_page_size() != 0 {
            return Err(ERRNO_EINVAL);
        }
        if (offset as u64).checked_add(aligned_len).is_none() {
            return Err(ERRNO_ENOMEM);
        }

        let stat = hostcalls::fstat(fd)?;
        let file_size: u64 = stat.st_size.try_into().map_err(|_| ERRNO_EINVAL)?;
        let file_backed_len = file_size.saturating_sub(offset as u64).min(len);
        let mapping_name = crate::host_path::resolve_open_fd_path(fd)
            .ok()
            .map(|path| String::from_utf8_lossy(&path).into_owned())
            .unwrap_or_else(|| "[mmap:file]".to_owned());

        let mapping = crate::memory::FdMapping {
            file_backed_len,
            perms,
            shared,
            fd,
            file_identity: crate::memory::FileIdentity {
                dev: stat.st_dev,
                ino: stat.st_ino,
                size: file_size,
                modified_sec: stat.st_mtime,
                modified_nsec: stat.st_mtime_nsec,
            },
            file_offset: offset,
            name: Some(mapping_name),
        };
        let mapped = if fixed_replace {
            self.process.replace_file_fd(addr, len, mapping)
        } else if fixed {
            self.process
                .map_file_backed_fd_with_sharing(mapped_addr, len, mapping)
        } else {
            self.process
                .map_file_backed_fd_prefer(mapped_addr, len, mapping)
        }
        .map_err(errno_from_memory_op)?;
        let creates_shared_exec_mirror = shared
            && perms.contains(MappingPerms::WRITE)
            && self.shared_executable_mirror_intersects(mapped, aligned_len);
        if fixed_replaces_shared_exec_mirror
            || creates_shared_exec_mirror
            || fixed_replaces_read_only_data
        {
            self.note_cache_all();
        } else if fixed_replaces_executable {
            self.note_cache_range(mapped, mapped.saturating_add(aligned_len));
        } else {
            self.note_code_mapping_change(mapped, aligned_len);
        }
        Ok(mapped)
    }

    fn handle_brk(&self, new_end: u64) -> Result<BrkResult, i32> {
        let before = self.process.brk_state().ok_or(ERRNO_ENOSYS)?;
        if new_end > before.current {
            let data_limit = self.process.getrlimit(RLIMIT_DATA_RESOURCE)?;
            if data_limit.rlim_cur != RLIM_INFINITY
                && new_end.saturating_sub(before.start) > data_limit.rlim_cur
            {
                return Ok(BrkResult {
                    current: before.current,
                });
            }

            let new_mapped_end = match checked_mapping_end(self.process.host_page_size(), new_end) {
                Ok(value) => value,
                Err(_) => {
                    return Ok(BrkResult {
                        current: before.current,
                    });
                }
            };
            let growth = new_mapped_end.saturating_sub(before.mapped_end);
            if growth != 0 {
                let as_limit = self.process.getrlimit(RLIMIT_AS_RESOURCE)?;
                if as_limit.rlim_cur != RLIM_INFINITY {
                    let used = self.process.mapped_bytes();
                    if used
                        .checked_add(growth)
                        .is_none_or(|total| total > as_limit.rlim_cur)
                    {
                        return Ok(BrkResult {
                            current: before.current,
                        });
                    }
                }
            }
        }

        match self.process.set_brk(new_end) {
            Ok(current) => {
                if let Some(after) = self.process.brk_state() {
                    if after.mapped_end != before.mapped_end {
                        let start = before.mapped_end.min(after.mapped_end);
                        let end = before.mapped_end.max(after.mapped_end);
                        self.note_cache_range_if_executable(start, end);
                    }
                }
                Ok(BrkResult { current })
            }
            Err(_) => Ok(BrkResult {
                current: before.current,
            }),
        }
    }

    fn handle_munmap(
        &self,
        guest: &GuestContext,
        guest_start: u64,
        guest_len: u64,
    ) -> Result<u64, i32> {
        if guest_len == 0 {
            return Err(ERRNO_EINVAL);
        }
        let checked_len = align_guest_len_up(guest_len, self.process.host_page_size())
            .map_err(|_| ERRNO_EINVAL)?;
        let invalidate = self.range_intersects_executable_mapping(
            guest_start,
            guest_start.saturating_add(checked_len),
        );
        let invalidate_mirrors = self.shared_executable_mirror_intersects(guest_start, checked_len);
        let invalidate_ro_data = self.read_only_loads_depend_on(guest, guest_start, checked_len);
        self.process
            .unmap(guest_start, checked_len)
            .map_err(errno_from_memory_op)?;
        if invalidate_mirrors || invalidate_ro_data {
            self.note_cache_all();
        } else if invalidate {
            self.note_cache_range(guest_start, guest_start.saturating_add(checked_len));
        }
        Ok(0)
    }

    fn handle_mprotect(
        &self,
        guest: &GuestContext,
        guest_start: u64,
        guest_len: u64,
        prot: u64,
    ) -> Result<u64, i32> {
        let checked_len = checked_mapping_len(self.process.host_page_size(), guest_len)?;
        if guest_start.checked_add(checked_len).is_none() {
            return Err(ERRNO_ENOMEM);
        }
        let old_executable =
            self.range_intersects_executable_mapping(guest_start, guest_start + checked_len);
        let old_shared_exec_mirror =
            self.shared_executable_mirror_intersects(guest_start, checked_len);
        let new_perms = linux_prot_to_perms(prot);
        let old_ro_data = new_perms.contains(MappingPerms::WRITE)
            && self.read_only_loads_depend_on(guest, guest_start, checked_len);
        self.process
            .protect(guest_start, checked_len, new_perms)
            .map_err(errno_from_memory_op)?;
        if old_shared_exec_mirror || old_ro_data {
            self.note_cache_all();
        } else if old_executable || new_perms.contains(MappingPerms::EXEC) {
            self.note_cache_range(guest_start, guest_start + checked_len);
        }
        Ok(0)
    }

    fn handle_mremap(
        &self,
        guest: &GuestContext,
        old_guest_start: u64,
        old_guest_len: u64,
        new_guest_len: u64,
        raw_flags: u64,
        new_guest_start: Option<u64>,
    ) -> Result<u64, i32> {
        let old_checked_len = checked_mremap_old_len(self.process.host_page_size(), old_guest_len)?;
        let new_checked_len = checked_mapping_len(self.process.host_page_size(), new_guest_len)?;
        let source_alias_len = if old_guest_len == 0 {
            new_checked_len
        } else {
            old_checked_len
        };
        let old_executable = old_guest_len != 0
            && self.range_intersects_executable_mapping(
                old_guest_start,
                old_guest_start.saturating_add(old_checked_len),
            );
        let new_target_executable = new_guest_start.is_some_and(|target| {
            self.range_intersects_executable_mapping(target, target.saturating_add(new_checked_len))
        });
        let old_shared_exec_mirror =
            self.shared_executable_mirror_intersects(old_guest_start, source_alias_len);
        let new_target_shared_exec_mirror = new_guest_start.is_some_and(|target| {
            self.shared_executable_mirror_intersects(target, new_checked_len)
        });
        let old_ro_data = old_guest_len != 0
            && self.read_only_loads_depend_on(guest, old_guest_start, old_checked_len);
        let new_target_ro_data = new_guest_start
            .is_some_and(|target| self.read_only_loads_depend_on(guest, target, new_checked_len));
        let remapped = self
            .process
            .remap(
                old_guest_start,
                old_guest_len,
                new_guest_len,
                linux_mremap_flags(raw_flags)?,
                new_guest_start,
            )
            .map_err(errno_from_memory_op)?;
        if old_shared_exec_mirror || new_target_shared_exec_mirror || old_ro_data || new_target_ro_data {
            self.note_cache_all();
        } else if old_executable
            || new_target_executable
            || self.range_intersects_executable_mapping(
                remapped,
                remapped.saturating_add(new_checked_len),
            )
        {
            let invalidate_start = old_guest_start.min(remapped);
            let invalidate_end = old_guest_start
                .saturating_add(old_checked_len)
                .max(remapped.saturating_add(new_checked_len));
            self.note_cache_range(invalidate_start, invalidate_end);
        }
        Ok(remapped)
    }
}

impl LinuxSyscallDispatcher {
    // Private code uses ordinary loads independent of file permissions.
    // Once sharing starts, the translator may rely on read-only mappings.
    fn read_only_loads_depend_on(&self, guest: &GuestContext, start: u64, len: u64) -> bool {
        !guest.backend.private_memory
            && self
                .process
                .range_intersects_read_only_data(start, start.saturating_add(len))
    }

    fn validate_guest_page_range(
        &self,
        guest_addr: u64,
        guest_len: u64,
        overflow_errno: i32,
    ) -> Result<Option<(u64, u64)>, i32> {
        if guest_len == 0 {
            return Ok(None);
        }

        let page_size = self.process.host_page_size();
        if guest_addr % page_size != 0 {
            return Err(ERRNO_EINVAL);
        }

        let guest_end = align_guest_len_up(
            guest_addr.checked_add(guest_len).ok_or(overflow_errno)?,
            page_size,
        )
        .map_err(|_| overflow_errno)?;
        Ok(Some((guest_end, page_size)))
    }

    fn for_each_guest_host_segment<F>(
        &self,
        guest_addr: u64,
        guest_len: u64,
        overflow_errno: i32,
        mut visit: F,
    ) -> Result<(), i32>
    where
        F: FnMut(u64, *mut c_void, usize) -> Result<(), i32>,
    {
        let Some((guest_end, _page_size)) =
            self.validate_guest_page_range(guest_addr, guest_len, overflow_errno)?
        else {
            return Ok(());
        };

        let segments = self
            .process
            .guest_host_segments(guest_addr, guest_end)
            .ok_or(ERRNO_ENOMEM)?;
        for segment in segments {
            visit(
                segment.guest_start,
                segment.host_addr as *mut c_void,
                guest_len_usize(segment.len)?,
            )?;
        }
        Ok(())
    }

    fn range_intersects_mapping(&self, guest_start: u64, guest_end: u64) -> bool {
        self.process
            .regions()
            .iter()
            .any(|region| region.guest_start < guest_end && guest_start < region.guest_end)
    }

    fn usable_mmap_hint(&self, addr: u64, aligned_len: u64) -> Option<u64> {
        if addr == 0 {
            return None;
        }

        let page_mask = !(self.process.host_page_size() - 1);
        let hint = addr & page_mask;
        let hint_end = hint.checked_add(aligned_len)?;
        if hint_end > crate::memory::guest_space_limit(self.process.guest_mode()) {
            return None;
        }
        (!self.range_intersects_mapping(hint, hint_end)).then_some(hint)
    }
}

pub(super) fn checked_mapping_len(page_size: u64, guest_len: u64) -> Result<u64, i32> {
    if guest_len == 0 {
        return Err(ERRNO_EINVAL);
    }
    align_guest_len_up(guest_len, page_size).map_err(|_| ERRNO_ENOMEM)
}

fn checked_mremap_old_len(page_size: u64, guest_len: u64) -> Result<u64, i32> {
    if guest_len == 0 {
        return Ok(0);
    }
    checked_mapping_len(page_size, guest_len)
}

fn checked_mapping_end(page_size: u64, guest_end: u64) -> Result<u64, i32> {
    align_guest_len_up(guest_end, page_size).map_err(|_| ERRNO_ENOMEM)
}

fn enforce_address_space_limit(process: &LinuxProcess, mapped_len: u64) -> Result<(), i32> {
    let limit = process.getrlimit(RLIMIT_AS_RESOURCE)?;
    if limit.rlim_cur == RLIM_INFINITY {
        return Ok(());
    }

    let used = process.mapped_bytes();
    if used
        .checked_add(mapped_len)
        .is_none_or(|total| total > limit.rlim_cur)
    {
        return Err(ERRNO_ENOMEM);
    }
    Ok(())
}

fn linux_prot_to_perms(prot: u64) -> MappingPerms {
    let mut out = MappingPerms::empty();
    for (bit, flag) in [
        (PROT_READ, MappingPerms::READ),
        (PROT_WRITE, MappingPerms::WRITE),
        (PROT_EXEC, MappingPerms::EXEC),
    ] {
        if prot & bit != 0 {
            out |= flag;
        }
    }
    out
}

fn linux_mremap_flags(flags: u64) -> Result<MremapFlags, i32> {
    const SUPPORTED: u64 = 0x1 | 0x2 | 0x4;
    if flags & !SUPPORTED != 0 {
        return Err(ERRNO_EINVAL);
    }

    let mut out = MremapFlags::empty();
    for (bit, flag) in [
        (0x1, MremapFlags::MAY_MOVE),
        (0x2, MremapFlags::FIXED),
        (0x4, MremapFlags::DONT_UNMAP),
    ] {
        if flags & bit != 0 {
            out |= flag;
        }
    }
    Ok(out)
}

fn write_optional_i32(process: &LinuxProcess, guest_addr: u64, value: i32) -> Result<(), i32> {
    if guest_addr == 0 {
        return Ok(());
    }
    write_guest_pod(process, guest_addr, &value)
}

fn write_empty_mask(process: &LinuxProcess, guest_addr: u64, maxnode: usize) -> Result<(), i32> {
    write_node_mask(process, guest_addr, maxnode, 0)
}

fn write_node0_mask(process: &LinuxProcess, guest_addr: u64, maxnode: usize) -> Result<(), i32> {
    write_node_mask(
        process,
        guest_addr,
        maxnode,
        SingleNodeNumaPolicy::NODE_MASK,
    )
}

fn write_node_mask(
    process: &LinuxProcess,
    guest_addr: u64,
    maxnode: usize,
    first_word: u64,
) -> Result<(), i32> {
    if guest_addr == 0 {
        return Ok(());
    }
    if maxnode == 0 {
        return Err(ERRNO_EINVAL);
    }

    let bytes = maxnode.div_ceil(u64::BITS as usize) * size_of::<u64>();
    let mut mask = vec![0_u8; bytes];
    mask[..size_of::<u64>()].copy_from_slice(&first_word.to_le_bytes());
    process
        .write_memory(guest_addr, &mask)
        .map_err(map_memory_error_for_guest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mremap_old_size_zero_is_allowed_at_syscall_entry() {
        assert_eq!(checked_mremap_old_len(4096, 0), Ok(0));
        assert_eq!(checked_mremap_old_len(4096, 1), Ok(4096));
        assert_eq!(checked_mapping_len(4096, 0), Err(ERRNO_EINVAL));
    }

    #[test]
    fn mremap_rejects_unknown_flags() {
        assert_eq!(linux_mremap_flags(0x8), Err(ERRNO_EINVAL));
    }
}
