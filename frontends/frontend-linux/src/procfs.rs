use alloc::borrow::ToOwned;
use alloc::ffi::CString;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;

use backend_aarch64::cpuid::CpuidTable;
use runtime::frontend::GuestMode;

use crate::{LinuxProcess, MappingPerms, MemoryRegionInfo, abi, hostcalls, snap};

const PROC_SELF_AUXV: &[u8] = b"/proc/self/auxv";
const PROC_SELF_MAPS: &[u8] = b"/proc/self/maps";
const PROC_SELF_SMAPS: &[u8] = b"/proc/self/smaps";
const PROC_SELF_CMDLINE: &[u8] = b"/proc/self/cmdline";
const PROC_SELF_STATM: &[u8] = b"/proc/self/statm";
const PROC_SELF_FDINFO_PREFIX: &[u8] = b"/proc/self/fdinfo/";
const PROC_CPUINFO: &[u8] = b"/proc/cpuinfo";
const OPEN_ACCESS_MODE_MASK: i32 = 0o3;
const MFD_CLOEXEC: u32 = 0x0001;
const SEEK_SET: i32 = 0;
const X64_F_GETFD: i32 = 1;
const X64_F_GETFL: i32 = 3;
const X64_FD_CLOEXEC: i32 = 1;
const X64_O_DIRECTORY: i32 = 0o200000;
const X64_O_NOFOLLOW: i32 = 0o400000;
const X64_O_DIRECT: i32 = 0o040000;
const X64_O_LARGEFILE: i32 = 0o100000;
const HOST_O_PATH: i32 = 0o10000000;
const AARCH64_O_DIRECTORY: i32 = 0o040000;
const AARCH64_O_NOFOLLOW: i32 = 0o100000;
const AARCH64_O_DIRECT: i32 = 0o200000;
const AARCH64_O_LARGEFILE: i32 = 0o400000;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ProcPidEntry {
    Auxv,
    Maps,
    Smaps,
    Cmdline,
    Statm,
    Exe,
}

pub(crate) fn open_special_file(
    process: &LinuxProcess,
    raw_path: &[u8],
    guest_flags: i32,
) -> Option<Result<i32, i32>> {
    if raw_path == PROC_CPUINFO {
        return Some(open_synthetic_file(
            c"cross86-proc-cpuinfo",
            build_proc_cpuinfo_for_process(process).as_bytes(),
            guest_flags,
        ));
    }
    if let Some(fd_bytes) = raw_path.strip_prefix(PROC_SELF_FDINFO_PREFIX) {
        let fd = parse_decimal_i32(fd_bytes)?;
        if crate::internal_fd::is_internal(fd) {
            return Some(Err(abi::ENOENT));
        }
        return Some(build_proc_self_fdinfo(fd).and_then(|bytes| {
            open_synthetic_file(c"cross86-proc-self-fdinfo", &bytes, guest_flags)
        }));
    }
    let (pid, entry) = classify_proc_pid_entry(raw_path)?;
    Some(match entry {
        ProcPidEntry::Auxv => {
            if !proc_pid_exists(process, pid) {
                Err(abi::ENOENT)
            } else {
                open_synthetic_file(
                    c"cross86-proc-self-auxv",
                    &build_proc_self_auxv(process),
                    guest_flags,
                )
            }
        }
        ProcPidEntry::Maps => open_proc_pid_maps(process, pid, guest_flags),
        ProcPidEntry::Smaps => {
            if !proc_pid_exists(process, pid) {
                Err(abi::ENOENT)
            } else {
                open_synthetic_file(
                    c"cross86-proc-self-smaps",
                    build_proc_self_smaps(process).as_bytes(),
                    guest_flags,
                )
            }
        }
        ProcPidEntry::Cmdline => {
            if !proc_pid_exists(process, pid) {
                Err(abi::ENOENT)
            } else {
                open_synthetic_file(
                    c"cross86-proc-self-cmdline",
                    &build_proc_self_cmdline(process),
                    guest_flags,
                )
            }
        }
        ProcPidEntry::Statm if pid != hostcalls::getpid() => {
            if !snap::has_process(process, pid) {
                Err(abi::ENOENT)
            } else if guest_flags & OPEN_ACCESS_MODE_MASK != abi::O_RDONLY {
                Err(abi::EACCES)
            } else {
                // Only the kernel knows the other process's resident page count.
                return None;
            }
        }
        ProcPidEntry::Statm => open_synthetic_file(
            c"cross86-proc-self-statm",
            build_proc_self_statm(process).as_bytes(),
            guest_flags,
        ),
        ProcPidEntry::Exe => open_proc_pid_exe(process, pid, guest_flags),
    })
}

pub(crate) fn readlink_special_path(
    process: &LinuxProcess,
    raw_path: &[u8],
) -> Option<Result<Vec<u8>, i32>> {
    let (pid, entry) = classify_proc_pid_entry(raw_path)?;
    if entry != ProcPidEntry::Exe {
        return None;
    }
    Some(proc_pid_exe_path(process, pid).ok_or(abi::ENOENT))
}

fn open_proc_pid_maps(process: &LinuxProcess, pid: u64, guest_flags: i32) -> Result<i32, i32> {
    let bytes = if pid == hostcalls::getpid() {
        build_proc_self_maps(process).into_bytes()
    } else {
        snap::read_maps(process, pid).ok_or(abi::ENOENT)?
    };
    open_synthetic_file(c"cross86-proc-pid-maps", &bytes, guest_flags)
}

fn open_proc_pid_exe(process: &LinuxProcess, pid: u64, guest_flags: i32) -> Result<i32, i32> {
    let guest_path = proc_pid_exe_path(process, pid).ok_or(abi::ENOENT)?;
    let access_mode = guest_flags & OPEN_ACCESS_MODE_MASK;
    let wants_path = (guest_flags & HOST_O_PATH) != 0;
    if access_mode != abi::O_RDONLY && !wants_path {
        return Err(abi::EACCES);
    }

    let host_path = process.resolve_guest_linux_path_bytes(&guest_path);
    let c_path = CString::new(host_path).map_err(|_| abi::ENOENT)?;
    let mut host_flags = if wants_path {
        HOST_O_PATH
    } else {
        abi::O_RDONLY
    };
    if (guest_flags & abi::O_CLOEXEC) != 0 {
        host_flags |= abi::O_CLOEXEC;
    }
    hostcalls::open(&c_path, host_flags, 0)
}

fn open_synthetic_file(name: &core::ffi::CStr, bytes: &[u8], guest_flags: i32) -> Result<i32, i32> {
    if guest_flags & OPEN_ACCESS_MODE_MASK != abi::O_RDONLY {
        return Err(abi::EACCES);
    }

    let memfd_flags = if guest_flags & abi::O_CLOEXEC != 0 {
        MFD_CLOEXEC
    } else {
        0
    };
    let fd = hostcalls::memfd_create(name, memfd_flags)?;
    if let Err(errno) = hostcalls::write_all(fd, bytes) {
        hostcalls::close_quietly(fd);
        return Err(errno);
    }
    if let Err(errno) = hostcalls::lseek(fd, 0, SEEK_SET) {
        hostcalls::close_quietly(fd);
        return Err(errno);
    }
    Ok(fd)
}

pub(crate) fn build_proc_self_maps(process: &LinuxProcess) -> String {
    let mut maps = String::new();
    let min_width = guest_min_hex_width(process.guest_mode());
    let page_size = process.host_page_size();
    for region in process.regions() {
        if region.name.as_deref() == Some("[stack]")
            && !region
                .perms
                .intersects(MappingPerms::READ | MappingPerms::WRITE | MappingPerms::EXEC)
        {
            continue;
        }
        let file_len = file_mapping_len(&region, page_size);
        if file_len != 0 {
            push_maps_line(
                &mut maps,
                min_width,
                MapsLine {
                    start: region.guest_start,
                    end: region.guest_start + file_len,
                    perms: region.perms,
                    shared: region.shared,
                    file_offset: region.file_offset,
                    name: region.name.as_deref(),
                },
            );
        }

        let anon_start = region.guest_start + file_len;
        if anon_start < region.guest_end {
            let anon_name = match (file_len == 0, region.shared, region.name.as_deref()) {
                (true, true, _) => Some("/dev/zero (deleted)"),
                (true, _, Some(name)) => Some(name),
                (_, _, Some("[stack]" | "[brk]")) => region.name.as_deref(),
                _ => region.name.as_deref().filter(|name| name.starts_with('[')),
            };
            push_maps_line(
                &mut maps,
                min_width,
                MapsLine {
                    start: anon_start,
                    end: region.guest_end,
                    perms: region.perms,
                    shared: region.shared,
                    file_offset: 0,
                    name: anon_name,
                },
            );
        }
    }
    maps
}

pub(crate) fn build_proc_self_smaps(process: &LinuxProcess) -> String {
    let mut smaps = String::new();
    let min_width = guest_min_hex_width(process.guest_mode());
    let page_size = process.host_page_size();
    for region in process.regions() {
        if region.name.as_deref() == Some("[stack]")
            && !region
                .perms
                .intersects(MappingPerms::READ | MappingPerms::WRITE | MappingPerms::EXEC)
        {
            continue;
        }
        let file_len = file_mapping_len(&region, page_size);
        if file_len != 0 {
            push_smaps_entry(
                &mut smaps,
                min_width,
                page_size,
                SmapsEntry {
                    start: region.guest_start,
                    end: region.guest_start + file_len,
                    perms: region.perms,
                    shared: region.shared,
                    file_offset: region.file_offset,
                    name: region.name.as_deref(),
                    anonymous: false,
                },
            );
        }

        let anon_start = region.guest_start + file_len;
        if anon_start < region.guest_end {
            let anon_name = match (file_len == 0, region.shared, region.name.as_deref()) {
                (true, true, _) => Some("/dev/zero (deleted)"),
                (true, _, Some(name)) => Some(name),
                (_, _, Some("[stack]" | "[brk]")) => region.name.as_deref(),
                _ => region.name.as_deref().filter(|name| name.starts_with('[')),
            };
            push_smaps_entry(
                &mut smaps,
                min_width,
                page_size,
                SmapsEntry {
                    start: anon_start,
                    end: region.guest_end,
                    perms: region.perms,
                    shared: region.shared,
                    file_offset: 0,
                    name: anon_name,
                    anonymous: anon_name.is_none(),
                },
            );
        }
    }
    smaps
}

fn classify_proc_pid_entry(raw_path: &[u8]) -> Option<(u64, ProcPidEntry)> {
    if raw_path == PROC_SELF_AUXV {
        return Some((hostcalls::getpid(), ProcPidEntry::Auxv));
    }
    if raw_path == PROC_SELF_MAPS {
        return Some((hostcalls::getpid(), ProcPidEntry::Maps));
    }
    if raw_path == PROC_SELF_SMAPS {
        return Some((hostcalls::getpid(), ProcPidEntry::Smaps));
    }
    if raw_path == PROC_SELF_CMDLINE {
        return Some((hostcalls::getpid(), ProcPidEntry::Cmdline));
    }
    if raw_path == PROC_SELF_STATM {
        return Some((hostcalls::getpid(), ProcPidEntry::Statm));
    }
    if raw_path == b"/proc/self/exe" || raw_path == b"/proc/thread-self/exe" {
        return Some((hostcalls::getpid(), ProcPidEntry::Exe));
    }
    let path = raw_path.strip_prefix(b"/proc/")?;
    let slash = path.iter().position(|byte| *byte == b'/')?;
    let pid = parse_decimal_u64(&path[..slash])?;
    let entry = match &path[slash + 1..] {
        b"auxv" => ProcPidEntry::Auxv,
        b"maps" => ProcPidEntry::Maps,
        b"smaps" => ProcPidEntry::Smaps,
        b"cmdline" => ProcPidEntry::Cmdline,
        b"statm" => ProcPidEntry::Statm,
        b"exe" => ProcPidEntry::Exe,
        _ => return None,
    };
    Some((pid, entry))
}

fn proc_pid_exists(process: &LinuxProcess, pid: u64) -> bool {
    pid == hostcalls::getpid() || snap::has_process(process, pid)
}

fn proc_pid_exe_path(process: &LinuxProcess, pid: u64) -> Option<Vec<u8>> {
    if !proc_pid_exists(process, pid) {
        return None;
    }
    Some(process.program_path()?.into_bytes())
}

pub(crate) fn build_proc_self_statm(process: &LinuxProcess) -> String {
    let page_size = process.host_page_size();
    let total_pages = process.mapped_bytes().div_ceil(page_size);
    let text_pages = process
        .regions()
        .into_iter()
        .filter(|region| region.perms.contains(MappingPerms::EXEC))
        .map(|region| region.guest_len.div_ceil(page_size))
        .sum::<u64>();
    let data_pages = total_pages.saturating_sub(text_pages);

    alloc::format!("{total_pages} {total_pages} 0 {text_pages} 0 {data_pages} 0\n")
}

/// One line of /proc/self/maps.
struct MapsLine<'a> {
    start: u64,
    end: u64,
    perms: MappingPerms,
    shared: bool,
    file_offset: u64,
    name: Option<&'a str>,
}

fn push_maps_line(maps: &mut String, min_width: usize, line: MapsLine<'_>) {
    let MapsLine {
        start,
        end,
        perms,
        shared,
        file_offset,
        name,
    } = line;
    let perms = maps_perms(perms);
    let _ = write!(
        maps,
        "{}-{} {}{}{}{} {:08x} 00:00 0 ",
        hex_addr(start, min_width),
        hex_addr(end, min_width),
        perms[0] as char,
        perms[1] as char,
        perms[2] as char,
        if shared { 's' } else { 'p' },
        file_offset,
    );
    if let Some(name) = name {
        if !name.is_empty() {
            let _ = write!(maps, "{name}");
        }
    }
    maps.push('\n');
}

#[derive(Copy, Clone)]
struct SmapsEntry<'a> {
    start: u64,
    end: u64,
    perms: MappingPerms,
    shared: bool,
    file_offset: u64,
    name: Option<&'a str>,
    anonymous: bool,
}

fn push_smaps_entry(smaps: &mut String, min_width: usize, page_size: u64, entry: SmapsEntry<'_>) {
    push_maps_line(
        smaps,
        min_width,
        MapsLine {
            start: entry.start,
            end: entry.end,
            perms: entry.perms,
            shared: entry.shared,
            file_offset: entry.file_offset,
            name: entry.name,
        },
    );

    let size_kb = (entry.end - entry.start) / 1024;
    let rss_kb = size_kb;
    let pss_kb = rss_kb;
    let shared_clean_kb = 0;
    let shared_dirty_kb = 0;
    let private_clean_kb = if entry.perms.contains(MappingPerms::WRITE) {
        0
    } else {
        rss_kb
    };
    let private_dirty_kb = rss_kb.saturating_sub(private_clean_kb);
    let anonymous_kb = if entry.anonymous && !entry.shared {
        rss_kb
    } else {
        0
    };
    let page_kb = page_size / 1024;

    push_smaps_kb_line(smaps, "Size", size_kb);
    push_smaps_kb_line(smaps, "KernelPageSize", page_kb);
    push_smaps_kb_line(smaps, "MMUPageSize", page_kb);
    push_smaps_kb_line(smaps, "Rss", rss_kb);
    push_smaps_kb_line(smaps, "Pss", pss_kb);
    push_smaps_kb_line(smaps, "Shared_Clean", shared_clean_kb);
    push_smaps_kb_line(smaps, "Shared_Dirty", shared_dirty_kb);
    push_smaps_kb_line(smaps, "Private_Clean", private_clean_kb);
    push_smaps_kb_line(smaps, "Private_Dirty", private_dirty_kb);
    push_smaps_kb_line(smaps, "Referenced", rss_kb);
    push_smaps_kb_line(smaps, "Anonymous", anonymous_kb);
    push_smaps_kb_line(smaps, "AnonHugePages", 0);
    push_smaps_kb_line(smaps, "Shared_Hugetlb", 0);
    push_smaps_kb_line(smaps, "Private_Hugetlb", 0);
    push_smaps_kb_line(smaps, "Swap", 0);
    push_smaps_kb_line(smaps, "SwapPss", 0);
    push_smaps_kb_line(smaps, "Locked", 0);

    let _ = writeln!(smaps, "VmFlags: {}", smaps_vmflags(entry));
}

fn push_smaps_kb_line(smaps: &mut String, key: &str, value_kb: u64) {
    let _ = writeln!(smaps, "{key}: {:>8} kB", value_kb);
}

fn smaps_vmflags(entry: SmapsEntry<'_>) -> &'static str {
    match (
        entry.shared,
        entry.perms.contains(MappingPerms::WRITE),
        entry.perms.contains(MappingPerms::READ),
        entry.perms.contains(MappingPerms::EXEC),
    ) {
        (true, true, true, false) => "rd wr sh mr mw me ms",
        (true, false, true, false) => "rd mr me ms",
        (false, true, false, false) => "wr mr mw me",
        (false, true, true, false) => "rd wr mr mw me",
        (false, false, true, false) => "rd mr me",
        (_, _, _, true) => "rd wr ex mr mw me",
        _ => "mr me",
    }
}

fn file_mapping_len(region: &MemoryRegionInfo, page_size: u64) -> u64 {
    if region.file_backed_len == 0 {
        return 0;
    }
    let last = region
        .file_backed_len
        .saturating_add(page_size - 1)
        .saturating_div(page_size)
        .saturating_mul(page_size);
    last.min(region.guest_len)
}

fn parse_decimal_u64(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return None;
    }
    let mut value = 0_u64;
    for byte in bytes {
        if !byte.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(u64::from(byte - b'0'))?;
    }
    Some(value)
}

fn parse_decimal_i32(bytes: &[u8]) -> Option<i32> {
    parse_decimal_u64(bytes).and_then(|value| i32::try_from(value).ok())
}

fn build_proc_self_auxv(process: &LinuxProcess) -> Vec<u8> {
    let word_size = guest_word_size(process.guest_mode());
    let auxv = process.initial_auxv();
    let mut bytes = Vec::with_capacity((auxv.len() + 1) * word_size * 2);
    for entry in auxv {
        push_guest_word(&mut bytes, entry.key, word_size);
        push_guest_word(&mut bytes, entry.value, word_size);
    }
    push_guest_word(&mut bytes, 0, word_size);
    push_guest_word(&mut bytes, 0, word_size);
    bytes
}

fn build_proc_self_cmdline(process: &LinuxProcess) -> Vec<u8> {
    let cmdline = process.cmdline();
    let total_len = cmdline.iter().map(|arg| arg.len() + 1).sum();
    let mut bytes = Vec::with_capacity(total_len);
    for arg in cmdline {
        bytes.extend_from_slice(&arg);
        bytes.push(0);
    }
    bytes
}

fn build_proc_self_fdinfo(fd: i32) -> Result<Vec<u8>, i32> {
    let path = alloc::format!("/proc/self/fdinfo/{fd}");
    let c_path = alloc::ffi::CString::new(path).map_err(|_| abi::EINVAL)?;
    let proc_fd = hostcalls::open(&c_path, abi::O_RDONLY, 0)?;
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 512];
    loop {
        let read = hostcalls::read(proc_fd, &mut chunk)?;
        if read == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..read]);
    }
    hostcalls::close_quietly(proc_fd);

    let host_flags = hostcalls::fcntl(fd, X64_F_GETFL, 0)?;
    let fd_flags = hostcalls::fcntl(fd, X64_F_GETFD, 0)?;
    let mut guest_flags = remap_open_flags_to_x86_64(host_flags);
    if (fd_flags & X64_FD_CLOEXEC) != 0 {
        guest_flags |= abi::O_CLOEXEC;
    }
    let flags_line = alloc::format!("flags:\t0{:o}\n", guest_flags);

    let mut out = Vec::with_capacity(bytes.len());
    let mut replaced = false;
    for line in bytes.split_inclusive(|byte| *byte == b'\n') {
        if line.starts_with(b"flags:\t") {
            out.extend_from_slice(flags_line.as_bytes());
            replaced = true;
        } else {
            out.extend_from_slice(line);
        }
    }
    if !replaced {
        out.extend_from_slice(flags_line.as_bytes());
    }
    Ok(out)
}

pub(crate) fn build_proc_cpuinfo_for_process(process: &LinuxProcess) -> String {
    build_cpuinfo_from_cpuid(cpuid_table(process))
}

fn build_cpuinfo_from_cpuid(table: Option<&CpuidTable>) -> String {
    let leaf0 = cpuid(table, 0x00, 0);
    let leaf1 = cpuid(table, 0x01, 0);
    let leaf7 = cpuid(table, 0x07, 0);
    let leaf15 = cpuid(table, 0x15, 0);
    let leaf8000_0001 = cpuid(table, 0x8000_0001, 0);
    let leaf8000_0007 = cpuid(table, 0x8000_0007, 0);
    let leaf8000_0008 = cpuid(table, 0x8000_0008, 0);

    let vendor = cpuid_vendor(leaf0);
    let brand = cpuid_brand(table);
    let (family, model, stepping) = cpuid_family_model(leaf1.eax);
    let cpuid_level = leaf0.eax;
    let clflush_size = (((leaf1.ebx >> 8) & 0xff) * 8).max(64);
    let physical_bits = (leaf8000_0008.eax & 0xff).max(40);
    let virtual_bits = ((leaf8000_0008.eax >> 8) & 0xff).max(48);
    let (mhz, bogomips) = cpuid_frequency_strings(leaf15);
    let flags = cpuid_flags(leaf1, leaf7, leaf8000_0001, leaf8000_0007);

    let mut cpuinfo = String::new();
    let _ = writeln!(cpuinfo, "processor\t: 0");
    let _ = writeln!(cpuinfo, "vendor_id\t: {vendor}");
    let _ = writeln!(cpuinfo, "cpu family\t: {family}");
    let _ = writeln!(cpuinfo, "model\t\t: {model}");
    let _ = writeln!(cpuinfo, "model name\t: {brand}");
    let _ = writeln!(cpuinfo, "stepping\t: {stepping}");
    let _ = writeln!(cpuinfo, "cpu MHz\t\t: {mhz}");
    let _ = writeln!(cpuinfo, "fpu\t\t: {}", yes_no((leaf1.edx & (1 << 0)) != 0));
    let _ = writeln!(
        cpuinfo,
        "fpu_exception\t: {}",
        yes_no((leaf1.edx & (1 << 0)) != 0)
    );
    let _ = writeln!(cpuinfo, "cpuid level\t: {cpuid_level}");
    let _ = writeln!(cpuinfo, "wp\t\t: yes");
    let _ = writeln!(cpuinfo, "flags\t\t: {flags}");
    let _ = writeln!(cpuinfo, "bogomips\t: {bogomips}");
    let _ = writeln!(cpuinfo, "clflush size\t: {clflush_size}");
    let _ = writeln!(cpuinfo, "cache_alignment\t: {clflush_size}");
    let _ = writeln!(
        cpuinfo,
        "address sizes\t: {physical_bits} bits physical, {virtual_bits} bits virtual"
    );
    let _ = writeln!(cpuinfo, "power management:");
    cpuinfo
}

fn cpuid_table(process: &LinuxProcess) -> Option<&CpuidTable> {
    let ptr = process.cpuid_table_ptr();
    (ptr != 0).then(|| unsafe {
        // SAFETY: the runtime owns this table for the lifetime of the process.
        &*(ptr as *const CpuidTable)
    })
}

fn cpuid(table: Option<&CpuidTable>, function: u32, leaf: u32) -> runtime::helpers::CpuidResult {
    table.map_or_else(runtime::helpers::CpuidResult::default, |table| {
        table.run(function, leaf)
    })
}

fn cpuid_vendor(leaf0: runtime::helpers::CpuidResult) -> String {
    let mut bytes = [0_u8; 12];
    bytes[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    bytes[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    bytes[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    String::from_utf8_lossy(&bytes)
        .trim_end_matches('\0')
        .to_owned()
}

fn cpuid_brand(table: Option<&CpuidTable>) -> String {
    let mut bytes = [0_u8; 48];
    for (index, function) in [0x8000_0002, 0x8000_0003, 0x8000_0004]
        .into_iter()
        .enumerate()
    {
        let result = cpuid(table, function, 0);
        let offset = index * 16;
        bytes[offset..offset + 4].copy_from_slice(&result.eax.to_le_bytes());
        bytes[offset + 4..offset + 8].copy_from_slice(&result.ebx.to_le_bytes());
        bytes[offset + 8..offset + 12].copy_from_slice(&result.ecx.to_le_bytes());
        bytes[offset + 12..offset + 16].copy_from_slice(&result.edx.to_le_bytes());
    }
    let brand = String::from_utf8_lossy(&bytes).trim().to_owned();
    if brand.is_empty() {
        "cross86 Virtual CPU".to_owned()
    } else {
        brand
    }
}

fn cpuid_family_model(eax: u32) -> (u32, u32, u32) {
    let stepping = eax & 0xF;
    let model_id = (eax >> 4) & 0xF;
    let family_id = (eax >> 8) & 0xF;
    let extended_model = (eax >> 16) & 0xF;
    let extended_family = (eax >> 20) & 0xFF;
    let family = family_id + if family_id == 0xF { extended_family } else { 0 };
    let model = model_id
        + if family_id == 0x6 || family_id == 0xF {
            extended_model << 4
        } else {
            0
        };
    (family, model, stepping)
}

fn cpuid_frequency_strings(leaf15: runtime::helpers::CpuidResult) -> (String, String) {
    let frequency_hz = if leaf15.eax != 0 && leaf15.ebx != 0 && leaf15.ecx != 0 {
        (u64::from(leaf15.ebx) * u64::from(leaf15.ecx)) / u64::from(leaf15.eax)
    } else {
        2_400_000_000
    };
    let frequency_mhz = frequency_hz as f64 / 1_000_000.0;
    let bogomips = frequency_hz as f64 / 500_000.0;
    (
        alloc::format!("{frequency_mhz:.3}"),
        alloc::format!("{bogomips:.2}"),
    )
}

fn cpuid_flags(
    leaf1: runtime::helpers::CpuidResult,
    leaf7: runtime::helpers::CpuidResult,
    leaf8000_0001: runtime::helpers::CpuidResult,
    leaf8000_0007: runtime::helpers::CpuidResult,
) -> String {
    let mut flags = String::new();
    let mut push = |present: bool, name: &str| {
        if present {
            if !flags.is_empty() {
                flags.push(' ');
            }
            flags.push_str(name);
        }
    };

    push((leaf1.edx & (1 << 0)) != 0, "fpu");
    push((leaf1.edx & (1 << 4)) != 0, "tsc");
    push((leaf1.edx & (1 << 5)) != 0, "msr");
    push((leaf1.edx & (1 << 8)) != 0, "cx8");
    push((leaf1.edx & (1 << 15)) != 0, "cmov");
    push((leaf1.edx & (1 << 19)) != 0, "clflush");
    push((leaf1.edx & (1 << 23)) != 0, "mmx");
    push((leaf1.edx & (1 << 24)) != 0, "fxsr");
    push((leaf1.edx & (1 << 25)) != 0, "sse");
    push((leaf1.edx & (1 << 26)) != 0, "sse2");
    push((leaf1.ecx & (1 << 0)) != 0, "pni");
    push((leaf1.ecx & (1 << 1)) != 0, "pclmulqdq");
    push((leaf1.ecx & (1 << 9)) != 0, "ssse3");
    push((leaf1.ecx & (1 << 12)) != 0, "fma");
    push((leaf1.ecx & (1 << 13)) != 0, "cx16");
    push((leaf1.ecx & (1 << 19)) != 0, "sse4_1");
    push((leaf1.ecx & (1 << 20)) != 0, "sse4_2");
    push((leaf1.ecx & (1 << 22)) != 0, "movbe");
    push((leaf1.ecx & (1 << 23)) != 0, "popcnt");
    push((leaf1.ecx & (1 << 25)) != 0, "aes");
    push((leaf1.ecx & (1 << 26)) != 0, "xsave");
    push((leaf1.ecx & (1 << 27)) != 0, "osxsave");
    push((leaf1.ecx & (1 << 28)) != 0, "avx");
    push((leaf1.ecx & (1 << 29)) != 0, "f16c");
    push((leaf1.ecx & (1 << 30)) != 0, "rdrand");
    push((leaf7.ebx & (1 << 0)) != 0, "fsgsbase");
    push((leaf7.ebx & (1 << 3)) != 0, "bmi1");
    push((leaf7.ebx & (1 << 5)) != 0, "avx2");
    push((leaf7.ebx & (1 << 8)) != 0, "bmi2");
    push((leaf7.ebx & (1 << 9)) != 0, "erms");
    push((leaf7.ebx & (1 << 18)) != 0, "rdseed");
    push((leaf7.ebx & (1 << 19)) != 0, "adx");
    push((leaf7.ebx & (1 << 23)) != 0, "clflushopt");
    push((leaf7.ebx & (1 << 24)) != 0, "clwb");
    push((leaf7.ebx & (1 << 29)) != 0, "sha_ni");
    push((leaf7.ecx & (1 << 22)) != 0, "rdpid");
    push((leaf8000_0001.edx & (1 << 11)) != 0, "syscall");
    push((leaf8000_0001.edx & (1 << 20)) != 0, "nx");
    push((leaf8000_0001.edx & (1 << 27)) != 0, "rdtscp");
    push((leaf8000_0001.edx & (1 << 29)) != 0, "lm");
    push((leaf8000_0001.ecx & (1 << 0)) != 0, "lahf_lm");
    push((leaf8000_0001.ecx & (1 << 5)) != 0, "abm");
    push((leaf8000_0007.edx & (1 << 8)) != 0, "constant_tsc");
    push(true, "rep_good");
    push(true, "nopl");
    push(true, "cpuid");
    flags
}

fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

fn remap_open_flags_to_x86_64(mut flags: i32) -> i32 {
    let original = flags;
    let mut remapped = 0;
    let mut cleared = 0;
    for (from, to) in [
        (AARCH64_O_DIRECT, X64_O_DIRECT),
        (AARCH64_O_LARGEFILE, X64_O_LARGEFILE),
        (AARCH64_O_DIRECTORY, X64_O_DIRECTORY),
        (AARCH64_O_NOFOLLOW, X64_O_NOFOLLOW),
    ] {
        if original & from != 0 {
            cleared |= from;
            remapped |= to;
        }
    }
    flags &= !cleared;
    flags | remapped
}

fn maps_perms(perms: MappingPerms) -> [u8; 3] {
    [
        if perms.contains(MappingPerms::READ) {
            b'r'
        } else {
            b'-'
        },
        if perms.contains(MappingPerms::WRITE) {
            b'w'
        } else {
            b'-'
        },
        if perms.contains(MappingPerms::EXEC) {
            b'x'
        } else {
            b'-'
        },
    ]
}

fn guest_min_hex_width(mode: GuestMode) -> usize {
    match mode {
        GuestMode::X86 => 8,
        GuestMode::X86_64 => 16,
    }
}

fn hex_addr(value: u64, min_width: usize) -> alloc::string::String {
    alloc::format!("{value:0min_width$x}")
}

fn guest_word_size(mode: GuestMode) -> usize {
    match mode {
        GuestMode::X86 => 4,
        GuestMode::X86_64 => 8,
    }
}

fn push_guest_word(bytes: &mut Vec<u8>, value: u64, word_size: usize) {
    match word_size {
        4 => bytes.extend_from_slice(&(value as u32).to_le_bytes()),
        8 => bytes.extend_from_slice(&value.to_le_bytes()),
        _ => unreachable!("unsupported guest word size"),
    }
}
