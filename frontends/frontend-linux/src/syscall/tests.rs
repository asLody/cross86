use super::numbers::{X64Sysno, X86Sysno};
use super::*;
use crate::abi;
use crate::abi::{
    GuestIovec32, GuestIovec64, GuestMsgHdr32, GuestTimespec32, GuestTimeval, GuestTimezone,
};
use crate::thread::SegmentBaseRegister;
use crate::{AuxvEntry, LinuxCloneFlags, LinuxCloneSource};
use core::mem::size_of;
use runtime::frontend::{FrontendThread, GuestMode};
use std::format;
use std::fs;
use std::io::{Read, Write};
use std::os::fd::IntoRawFd;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::string::String;
use std::thread::sleep;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const AF_UNIX: i32 = 1;
const AF_INET: i32 = 2;
const SOCK_STREAM: i32 = 1;

fn decode_guest_result(raw: u64) -> Result<u64, i32> {
    let signed = raw as i64;
    if (-4095..0).contains(&signed) {
        Err((-signed) as i32)
    } else {
        Ok(raw)
    }
}
const SOCK_CLOEXEC: i32 = 0o2000000;
const SOL_SOCKET: i32 = 1;
const SO_REUSEADDR: i32 = 2;
const SO_TYPE: i32 = 3;
const SCM_RIGHTS: i32 = 1;

fn temp_path(name: &str) -> std::path::PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_else(|err| panic!("clock failed: {err}"))
        .as_nanos();
    std::env::temp_dir().join(format!("cross86-loader-linux-{name}-{stamp}"))
}

fn map_bytes(process: &LinuxProcess, guest_addr: u64, bytes: &[u8]) {
    process
        .map_anonymous(
            Some(guest_addr),
            bytes.len() as u64,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map failed: {err}"));
    process
        .write_memory(guest_addr, bytes)
        .unwrap_or_else(|err| panic!("write failed: {err}"));
}

fn c_string_prefix_len(bytes: &[u8]) -> usize {
    bytes
        .iter()
        .position(|byte| *byte == 0)
        .unwrap_or(bytes.len())
}

#[test]
fn compose_exec_env_carries_loader_controls_through_native_hops() {
    let loader_env = vec![
        b"CROSS86_HOST_FEATURES=-AVX".to_vec(),
        b"CROSS86_GUEST_FEATURES=-FMA3".to_vec(),
    ];
    let guest_envp = vec![
        b"PATH=/usr/bin".to_vec(),
        b"CROSS86_GDB_ONCE=127.0.0.1:31337".to_vec(),
        b"LANG=C".to_vec(),
    ];

    assert_eq!(
        compose_exec_env(&loader_env, &guest_envp),
        vec![
            b"CROSS86_HOST_FEATURES=-AVX".to_vec(),
            b"CROSS86_GUEST_FEATURES=-FMA3".to_vec(),
            b"PATH=/usr/bin".to_vec(),
            b"LANG=C".to_vec(),
        ]
    );
}

fn sock_filter_bytes(code: u16, jt: u8, jf: u8, k: u32) -> [u8; 8] {
    let mut bytes = [0_u8; 8];
    bytes[0..2].copy_from_slice(&code.to_le_bytes());
    bytes[2] = jt;
    bytes[3] = jf;
    bytes[4..8].copy_from_slice(&k.to_le_bytes());
    bytes
}

fn sock_fprog_bytes(len: u16, filter: u64) -> [u8; 16] {
    let mut bytes = [0_u8; 16];
    bytes[0..2].copy_from_slice(&len.to_le_bytes());
    bytes[8..16].copy_from_slice(&filter.to_le_bytes());
    bytes
}

fn user_desc64_bytes(entry_number: u32, base_addr: u32, limit: u32, flags: u32) -> [u8; 16] {
    let mut bytes = [0_u8; 16];
    bytes[0..4].copy_from_slice(&entry_number.to_le_bytes());
    bytes[4..8].copy_from_slice(&base_addr.to_le_bytes());
    bytes[8..12].copy_from_slice(&limit.to_le_bytes());
    bytes[12..16].copy_from_slice(&flags.to_le_bytes());
    bytes
}

fn ldt_descriptor_base(descriptor: u64) -> u64 {
    ((descriptor >> 16) & 0xffff)
        | (((descriptor >> 32) & 0xff) << 16)
        | (((descriptor >> 56) & 0xff) << 24)
}

fn read_all_host_fd(fd: i32) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut chunk = [0_u8; 256];
    loop {
        match hostcalls::read(fd, &mut chunk) {
            Ok(0) => break,
            Ok(count) => bytes.extend_from_slice(&chunk[..count]),
            Err(errno) => panic!("fd read failed: errno {errno}"),
        }
    }
    bytes
}

fn host_get_mempolicy_result(
    mode_addr: u64,
    nodemask_addr: u64,
    maxnode: usize,
    addr: u64,
    flags: usize,
) -> Result<u64, i32> {
    hostcalls::get_mempolicy(
        guest_syscall_ptr_mut(mode_addr),
        guest_syscall_ptr_mut(nodemask_addr),
        maxnode,
        guest_syscall_ptr_mut(addr),
        flags,
    )
    .map(|()| 0)
}

fn unix_sockaddr_bytes(path: &Path) -> Vec<u8> {
    let raw = path.as_os_str().as_encoded_bytes();
    assert!(raw.len() < 108, "unix socket path too long");

    let mut bytes = Vec::with_capacity(2 + raw.len() + 1);
    bytes.extend_from_slice(&(AF_UNIX as u16).to_le_bytes());
    bytes.extend_from_slice(raw);
    bytes.push(0);
    bytes
}

fn read_guest_i32_pair(process: &LinuxProcess, guest_addr: u64) -> [i32; 2] {
    let mut bytes = [0_u8; 8];
    process
        .read_memory(guest_addr, &mut bytes)
        .unwrap_or_else(|err| panic!("read i32 pair failed: {err:?}"));
    [
        i32::from_le_bytes(
            bytes[..4]
                .try_into()
                .unwrap_or_else(|_| panic!("bad left fd bytes")),
        ),
        i32::from_le_bytes(
            bytes[4..]
                .try_into()
                .unwrap_or_else(|_| panic!("bad right fd bytes")),
        ),
    ]
}

fn read_guest_u32(process: &LinuxProcess, guest_addr: u64) -> u32 {
    let mut bytes = [0_u8; 4];
    process
        .read_memory(guest_addr, &mut bytes)
        .unwrap_or_else(|err| panic!("read u32 failed: {err:?}"));
    u32::from_le_bytes(bytes)
}

fn read_guest_u64(process: &LinuxProcess, guest_addr: u64) -> u64 {
    let mut bytes = [0_u8; 8];
    process
        .read_memory(guest_addr, &mut bytes)
        .unwrap_or_else(|err| panic!("read u64 failed: {err:?}"));
    u64::from_le_bytes(bytes)
}

#[test]
fn read_guest_c_string_handles_strings_at_region_end() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let page_size = hostcalls::page_size();
    let guest_base = process
        .map_anonymous(
            None,
            page_size,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map failed: {err}"));

    let guest_string = guest_base + page_size as u64 - 4;
    process
        .write_memory(guest_string, b"A=B\0")
        .unwrap_or_else(|err| panic!("string write failed: {err}"));

    assert_eq!(
        read_guest_c_string(&process, guest_string)
            .unwrap_or_else(|errno| panic!("c-string read failed: errno {errno}")),
        b"A=B"
    );
}

#[test]
fn arch_prctl_sets_and_gets_fs_base() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let out_ptr = process
        .map_anonymous(
            Some(0x4100_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let fs_base = 0x0000_1234_5678_9ABC;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::arch_prctl.nr();
    guest.gpr[Gpr::Rdi.index()] = ARCH_SET_FS;
    guest.gpr[Gpr::Rsi.index()] = fs_base;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(thread.fs_base(), fs_base);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::arch_prctl.nr();
    guest.gpr[Gpr::Rdi.index()] = ARCH_GET_FS;
    guest.gpr[Gpr::Rsi.index()] = out_ptr;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let mut value = [0_u8; 8];
    process
        .read_memory(out_ptr, &mut value)
        .unwrap_or_else(|err| panic!("read failed: {err:?}"));
    assert_eq!(u64::from_le_bytes(value), fs_base);
}

#[test]
fn arch_prctl_set_fs_updates_hidden_base_with_selector_loaded() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    guest.fs = 0x63;
    guest.fs_base = 0x7000;
    let fs_base = 0x0000_7000_1020_3040;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::arch_prctl.nr();
    guest.gpr[Gpr::Rdi.index()] = ARCH_SET_FS;
    guest.gpr[Gpr::Rsi.index()] = fs_base;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    thread.sync_segment_bases_from_guest(&guest);
    thread.prepare_guest_context(&mut guest);
    assert_eq!(thread.fs_base(), fs_base);
    assert_eq!(guest.fs, 0x63);
    assert_eq!(guest.fs_base, fs_base);
}

#[test]
fn arch_prctl_rejects_noncanonical_fs_base() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    thread.set_fs_base(0x7000_0000_1000);
    let mut guest = GuestContext::default();
    guest.fs_base = thread.fs_base();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::arch_prctl.nr();
    guest.gpr[Gpr::Rdi.index()] = ARCH_SET_FS;
    guest.gpr[Gpr::Rsi.index()] = 0x4141_4141_4242_4242;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EPERM)
    );
    assert_eq!(thread.fs_base(), 0x7000_0000_1000);
    assert_eq!(guest.fs_base, 0x7000_0000_1000);
}

#[test]
fn x86_set_thread_area_maps_tls_selector_base() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let desc_addr = 0x4100_0000;
    let tls_base = 0x1234_5000;
    let flags = (1 << 0) | (1 << 4) | (1 << 6);
    map_bytes(
        &process,
        desc_addr,
        &user_desc64_bytes(u32::MAX, tls_base, 0x000f_ffff, flags),
    );

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    guest.gpr[Gpr::Rax.index()] = X86Sysno::set_thread_area.nr();
    guest.gpr[Gpr::Rbx.index()] = desc_addr;

    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(read_guest_u32(&process, desc_addr), 12);

    let selector = (12 << 3) | 0x3;
    assert_eq!(
        thread.segment_selector_base(SegmentBaseRegister::Fs, selector),
        Some(u64::from(tls_base))
    );
    assert_eq!(
        thread.segment_selector_base(SegmentBaseRegister::Gs, selector),
        Some(u64::from(tls_base))
    );
}

#[test]
fn x86_llseek_writes_result_pointer() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let host_path = temp_path("x86-llseek.bin");
    fs::write(&host_path, b"abcdef").unwrap_or_else(|err| panic!("write temp failed: {err}"));
    let fd = fs::File::open(&host_path)
        .unwrap_or_else(|err| panic!("open temp failed: {err}"))
        .into_raw_fd();
    let result_addr = 0x4102_0000;
    map_bytes(&process, result_addr, &[0; 8]);

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    guest.gpr[Gpr::Rax.index()] = X86Sysno::_llseek.nr();
    guest.gpr[Gpr::Rbx.index()] = fd as u64;
    guest.gpr[Gpr::Rcx.index()] = 0;
    guest.gpr[Gpr::Rdx.index()] = 2;
    guest.gpr[Gpr::Rsi.index()] = result_addr;
    guest.gpr[Gpr::Rdi.index()] = libc::SEEK_SET as u64;

    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(read_guest_u64(&process, result_addr), 2);
    hostcalls::close(fd).unwrap_or_else(|errno| panic!("close temp fd failed: {errno}"));
    let _ = fs::remove_file(host_path);
}

#[test]
fn x86_clock_gettime64_writes_kernel_timespec() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let guest_buf = process
        .map_anonymous(
            Some(0x4103_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    guest.gpr[Gpr::Rax.index()] = X86Sysno::clock_gettime64.nr();
    guest.gpr[Gpr::Rbx.index()] = 0;
    guest.gpr[Gpr::Rcx.index()] = guest_buf;

    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    let timespec = read_guest_pod::<GuestTimespec>(&process, guest_buf)
        .unwrap_or_else(|err| panic!("clock_gettime64 read failed: {err}"));
    assert!(timespec.tv_sec >= 0);
    assert!((0..1_000_000_000).contains(&timespec.tv_nsec));
}

#[test]
fn x86_sigprocmask_tracks_thread_mask() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let set_addr = 0x4104_0000;
    let old_addr = 0x4105_0000;
    let requested = 1_u32 << (crate::abi::SIGCHLD - 1);
    map_bytes(&process, set_addr, &requested.to_le_bytes());
    map_bytes(&process, old_addr, &[0; 4]);

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    guest.gpr[Gpr::Rax.index()] = X86Sysno::sigprocmask.nr();
    guest.gpr[Gpr::Rbx.index()] = SIG_BLOCK;
    guest.gpr[Gpr::Rcx.index()] = set_addr;
    guest.gpr[Gpr::Rdx.index()] = old_addr;

    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        thread.signal_mask() & u64::from(requested),
        u64::from(requested)
    );
    assert_eq!(read_guest_u32(&process, old_addr), 0);
}

#[test]
fn x86_epoll_create_opens_poll_fd() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X86Sysno::epoll_create.nr();
    guest.gpr[Gpr::Rbx.index()] = 1;
    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let fd = guest.gpr[Gpr::Rax.index()] as i32;
    assert!(fd >= 0);
    hostcalls::close(fd).unwrap_or_else(|errno| panic!("epoll close failed: {errno}"));
}

#[test]
fn x86_ipc_semget_and_semctl_setval_work() {
    const IPC_PRIVATE: u64 = 0;
    const IPC_CREAT: u64 = 0o1000;
    const SEMGET: u64 = 2;
    const SEMCTL: u64 = 3;
    const SETVAL: u64 = 16;
    const IPC_RMID: u64 = 0;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let semun_addr = 0x4106_0000;
    map_bytes(&process, semun_addr, &7_u32.to_le_bytes());

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    guest.gpr[Gpr::Rax.index()] = X86Sysno::ipc.nr();
    guest.gpr[Gpr::Rbx.index()] = SEMGET;
    guest.gpr[Gpr::Rcx.index()] = IPC_PRIVATE;
    guest.gpr[Gpr::Rdx.index()] = 1;
    guest.gpr[Gpr::Rsi.index()] = IPC_CREAT | 0o600;

    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let semid = guest.gpr[Gpr::Rax.index()];
    assert!(semid < i32::MAX as u64);

    guest.gpr[Gpr::Rax.index()] = X86Sysno::ipc.nr();
    guest.gpr[Gpr::Rbx.index()] = SEMCTL;
    guest.gpr[Gpr::Rcx.index()] = semid;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = SETVAL;
    guest.gpr[Gpr::Rdi.index()] = semun_addr;

    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    hostcalls::semctl(semid, 0, IPC_RMID, 0)
        .unwrap_or_else(|errno| panic!("semctl cleanup failed: {errno}"));
}

#[test]
fn x86_ipc_shmat_writes_compat_attach_result() {
    const IPC_PRIVATE: u64 = 0;
    const IPC_CREAT: u64 = 0o1000;
    const IPC_RMID: u64 = 0;
    const SHMAT: u64 = 21;
    const SHMDT: u64 = 22;
    const SHMGET: u64 = 23;
    const SHMCTL: u64 = 24;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let result_addr = 0x4107_0000;
    map_bytes(&process, result_addr, &[0; 4]);

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    guest.gpr[Gpr::Rax.index()] = X86Sysno::ipc.nr();
    guest.gpr[Gpr::Rbx.index()] = SHMGET;
    guest.gpr[Gpr::Rcx.index()] = IPC_PRIVATE;
    guest.gpr[Gpr::Rdx.index()] = 4096;
    guest.gpr[Gpr::Rsi.index()] = IPC_CREAT | 0o600;

    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let shmid = guest.gpr[Gpr::Rax.index()];
    assert!(shmid < i32::MAX as u64);

    guest.gpr[Gpr::Rax.index()] = X86Sysno::ipc.nr();
    guest.gpr[Gpr::Rbx.index()] = SHMAT;
    guest.gpr[Gpr::Rcx.index()] = shmid;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = result_addr;
    guest.gpr[Gpr::Rdi.index()] = 0;

    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let attached = guest.gpr[Gpr::Rax.index()];
    assert_ne!(attached, 0);
    assert_eq!(read_guest_u32(&process, result_addr), attached as u32);

    guest.gpr[Gpr::Rax.index()] = X86Sysno::ipc.nr();
    guest.gpr[Gpr::Rbx.index()] = SHMDT;
    guest.gpr[Gpr::Rdi.index()] = attached;
    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    guest.gpr[Gpr::Rax.index()] = X86Sysno::ipc.nr();
    guest.gpr[Gpr::Rbx.index()] = SHMCTL;
    guest.gpr[Gpr::Rcx.index()] = shmid;
    guest.gpr[Gpr::Rdx.index()] = IPC_RMID;
    guest.gpr[Gpr::Rdi.index()] = 0;
    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
}

#[test]
fn x86_modify_ldt_writes_and_reads_descriptor() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let desc_addr = 0x4101_0000;
    let read_addr = 0x4101_1000;
    let entry = 6_u32;
    let base = 0x5678_9000_u32;
    let flags = UserDesc::SEG_32BIT | UserDesc::LIMIT_IN_PAGES | UserDesc::USEABLE;

    process
        .map_anonymous(
            Some(desc_addr),
            0x2000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map failed: {err}"));
    process
        .write_memory(
            desc_addr,
            &user_desc64_bytes(entry, base, 0x000f_ffff, flags),
        )
        .unwrap_or_else(|err| panic!("desc write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::modify_ldt.nr();
    guest.gpr[Gpr::Rbx.index()] = MODIFY_LDT_WRITE;
    guest.gpr[Gpr::Rcx.index()] = desc_addr;
    guest.gpr[Gpr::Rdx.index()] = size_of::<UserDesc>() as u64;
    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::modify_ldt.nr();
    guest.gpr[Gpr::Rbx.index()] = MODIFY_LDT_READ;
    guest.gpr[Gpr::Rcx.index()] = read_addr;
    guest.gpr[Gpr::Rdx.index()] = u64::from(entry + 1) * 8;
    assert_eq!(
        dispatcher.dispatch(GuestMode::X86, &mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Ok(u64::from(entry + 1) * 8)
    );

    let descriptor = read_guest_u64(&process, read_addr + u64::from(entry) * 8);
    assert_eq!(ldt_descriptor_base(descriptor), u64::from(base));
}

#[test]
fn modify_ldt_writes_reads_and_refreshes_ldt_selector() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let desc_addr = 0x4181_0000;
    let read_addr = 0x4181_1000;
    let entry = 5_u32;
    let base = 0x1234_5000_u32;
    let flags = UserDesc::SEG_32BIT | UserDesc::LIMIT_IN_PAGES | UserDesc::USEABLE;

    process
        .map_anonymous(
            Some(desc_addr),
            0x2000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map failed: {err}"));
    process
        .write_memory(
            desc_addr,
            &user_desc64_bytes(entry, base, 0x000f_ffff, flags),
        )
        .unwrap_or_else(|err| panic!("desc write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::modify_ldt.nr();
    guest.gpr[Gpr::Rdi.index()] = MODIFY_LDT_WRITE;
    guest.gpr[Gpr::Rsi.index()] = desc_addr;
    guest.gpr[Gpr::Rdx.index()] = size_of::<UserDesc>() as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::modify_ldt.nr();
    guest.gpr[Gpr::Rdi.index()] = MODIFY_LDT_READ;
    guest.gpr[Gpr::Rsi.index()] = read_addr;
    guest.gpr[Gpr::Rdx.index()] = u64::from(entry + 1) * 8;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Ok(u64::from(entry + 1) * 8)
    );

    let descriptor = read_guest_u64(&process, read_addr + u64::from(entry) * 8);
    assert_eq!(ldt_descriptor_base(descriptor), u64::from(base));
    assert_eq!(read_guest_u64(&process, read_addr + 8), 0);

    guest.fs = ((entry << 3) | 0x7) as u16;
    guest.segment_base_dirty = runtime::context::SEGMENT_BASE_DIRTY_FS;
    thread.prepare_guest_context_for_mode(&mut guest, GuestMode::X86);
    assert_eq!(guest.fs_base, u64::from(base));
    assert_eq!(guest.segment_base_dirty, 0);
}

#[test]
fn modify_ldt_read_default_zeros_at_most_128_bytes() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let out_addr = 0x4102_0000;

    process
        .map_anonymous(
            Some(out_addr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map failed: {err}"));
    process
        .write_memory(out_addr, &[0xaa; 256])
        .unwrap_or_else(|err| panic!("prefill failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::modify_ldt.nr();
    guest.gpr[Gpr::Rdi.index()] = MODIFY_LDT_READ_DEFAULT;
    guest.gpr[Gpr::Rsi.index()] = out_addr;
    guest.gpr[Gpr::Rdx.index()] = 256;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(128));

    let mut bytes = [0_u8; 256];
    process
        .read_memory(out_addr, &mut bytes)
        .unwrap_or_else(|err| panic!("read failed: {err:?}"));
    assert!(bytes[..128].iter().all(|byte| *byte == 0));
    assert!(bytes[128..].iter().all(|byte| *byte == 0xaa));
}

#[test]
fn modify_ldt_rejects_invalid_write_and_unknown_func() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let desc_addr = 0x4103_0000;

    process
        .map_anonymous(
            Some(desc_addr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map failed: {err}"));
    process
        .write_memory(
            desc_addr,
            &user_desc64_bytes(1, 0x7000_0000, 0x000f_ffff, UserDesc::USEABLE),
        )
        .unwrap_or_else(|err| panic!("desc write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::modify_ldt.nr();
    guest.gpr[Gpr::Rdi.index()] = MODIFY_LDT_WRITE;
    guest.gpr[Gpr::Rsi.index()] = desc_addr;
    guest.gpr[Gpr::Rdx.index()] = 8;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(ERRNO_EINVAL)
    );

    guest.gpr[Gpr::Rax.index()] = X64Sysno::modify_ldt.nr();
    guest.gpr[Gpr::Rdi.index()] = MODIFY_LDT_WRITE;
    guest.gpr[Gpr::Rsi.index()] = desc_addr;
    guest.gpr[Gpr::Rdx.index()] = size_of::<UserDesc>() as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(ERRNO_EINVAL)
    );

    assert_eq!(
        dispatcher.handle_modify_ldt(&mut thread, 0xff, desc_addr, 0),
        Err(ERRNO_ENOSYS)
    );
}

#[test]
fn getcwd_writes_guest_buffer_and_returns_length() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let guest_buf = process
        .map_anonymous(
            Some(0x4100_2000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::getcwd.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_buf;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let cwd = std::env::current_dir().unwrap_or_else(|err| panic!("cwd failed: {err}"));
    let cwd = cwd.to_string_lossy().into_owned().into_bytes();
    let returned = guest.gpr[Gpr::Rax.index()] as usize;
    assert_eq!(returned, cwd.len() + 1);

    let mut guest_bytes = vec![0_u8; returned];
    process
        .read_memory(guest_buf, &mut guest_bytes)
        .unwrap_or_else(|err| panic!("cwd read failed: {err:?}"));
    assert_eq!(&guest_bytes[..cwd.len()], cwd.as_slice());
    assert_eq!(guest_bytes[cwd.len()], 0);
}

#[test]
fn chmod_updates_host_file_mode() {
    let host_path = temp_path("chmod.bin");
    fs::write(&host_path, b"chmod").unwrap_or_else(|err| panic!("seed write failed: {err}"));
    fs::set_permissions(&host_path, fs::Permissions::from_mode(0o600))
        .unwrap_or_else(|err| panic!("seed chmod failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4100_4000;
    let mut guest_path_bytes = host_path.as_os_str().as_encoded_bytes().to_vec();
    guest_path_bytes.push(0);
    map_bytes(&process, guest_path, &guest_path_bytes);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::chmod.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = 0o640;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let mode = fs::metadata(&host_path)
        .unwrap_or_else(|err| panic!("metadata failed: {err}"))
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o640);

    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn fchmodat_updates_host_file_mode() {
    let host_path = temp_path("fchmodat.bin");
    fs::write(&host_path, b"fchmodat").unwrap_or_else(|err| panic!("seed write failed: {err}"));
    fs::set_permissions(&host_path, fs::Permissions::from_mode(0o600))
        .unwrap_or_else(|err| panic!("seed chmod failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4100_5000;
    let mut guest_path_bytes = host_path.as_os_str().as_encoded_bytes().to_vec();
    guest_path_bytes.push(0);
    map_bytes(&process, guest_path, &guest_path_bytes);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fchmodat.nr();
    guest.gpr[Gpr::Rdi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_path;
    guest.gpr[Gpr::Rdx.index()] = 0o640;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let mode = fs::metadata(&host_path)
        .unwrap_or_else(|err| panic!("metadata failed: {err}"))
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o640);

    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn xattr_syscalls_copy_guest_buffers() {
    let host_path = temp_path("xattr.bin");
    fs::write(&host_path, b"xattr").unwrap_or_else(|err| panic!("seed write failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4100_6000;
    let guest_name = 0x4100_7000;
    let guest_value = 0x4100_8000;
    let guest_out = 0x4100_9000;
    let guest_out_fd = 0x4100_a000;
    let guest_list = 0x4100_b000;
    let name = b"user.cross86.xattr\0";
    let value = b"guest-xattr-value";

    let mut guest_path_bytes = host_path.as_os_str().as_encoded_bytes().to_vec();
    guest_path_bytes.push(0);
    map_bytes(&process, guest_path, &guest_path_bytes);
    map_bytes(&process, guest_name, name);
    map_bytes(&process, guest_value, value);
    process
        .map_anonymous(
            Some(guest_out),
            0x3000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("output map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::setxattr.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = guest_name;
    guest.gpr[Gpr::Rdx.index()] = guest_value;
    guest.gpr[Gpr::R10.index()] = value.len() as u64;
    guest.gpr[Gpr::R8.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    match decode_guest_result(guest.gpr[Gpr::Rax.index()]) {
        Ok(0) => {}
        Err(ERRNO_EOPNOTSUPP) => {
            fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
            return;
        }
        other => panic!("setxattr failed: {other:?}"),
    }

    guest.gpr[Gpr::Rax.index()] = X64Sysno::getxattr.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = guest_name;
    guest.gpr[Gpr::Rdx.index()] = guest_out;
    guest.gpr[Gpr::R10.index()] = value.len() as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Ok(value.len() as u64)
    );
    let mut returned = vec![0_u8; value.len()];
    process
        .read_memory(guest_out, &mut returned)
        .unwrap_or_else(|err| panic!("guest xattr read failed: {err:?}"));
    assert_eq!(returned, value);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::getxattr.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = guest_name;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::R10.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Ok(value.len() as u64)
    );

    let fd = fs::File::open(&host_path)
        .unwrap_or_else(|err| panic!("open failed: {err}"))
        .into_raw_fd();
    guest.gpr[Gpr::Rax.index()] = X64Sysno::fgetxattr.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_name;
    guest.gpr[Gpr::Rdx.index()] = guest_out_fd;
    guest.gpr[Gpr::R10.index()] = value.len() as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    hostcalls::close(fd).unwrap_or_else(|errno| panic!("close failed: errno {errno}"));
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Ok(value.len() as u64)
    );
    let mut returned_fd = vec![0_u8; value.len()];
    process
        .read_memory(guest_out_fd, &mut returned_fd)
        .unwrap_or_else(|err| panic!("guest fd xattr read failed: {err:?}"));
    assert_eq!(returned_fd, value);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::listxattr.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = guest_list;
    guest.gpr[Gpr::Rdx.index()] = 0x1000;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let list_len = decode_guest_result(guest.gpr[Gpr::Rax.index()])
        .unwrap_or_else(|errno| panic!("listxattr failed: errno {errno}"))
        as usize;
    let mut list = vec![0_u8; list_len];
    process
        .read_memory(guest_list, &mut list)
        .unwrap_or_else(|err| panic!("guest listxattr read failed: {err:?}"));
    assert!(list.windows(name.len()).any(|window| window == name));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::removexattr.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = guest_name;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));

    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn lstat_reports_symlink_metadata() {
    const S_IFMT: u32 = 0o170000;
    const S_IFLNK: u32 = 0o120000;

    let host_target = temp_path("lstat-target.bin");
    let host_link = temp_path("lstat-link.bin");
    fs::write(&host_target, b"lstat").unwrap_or_else(|err| panic!("target write failed: {err}"));
    symlink(&host_target, &host_link).unwrap_or_else(|err| panic!("symlink failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4100_5000;
    let guest_stat = process
        .map_anonymous(
            Some(0x4100_6000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("stat map failed: {err}"));
    let mut guest_path_bytes = host_link.as_os_str().as_encoded_bytes().to_vec();
    guest_path_bytes.push(0);
    map_bytes(&process, guest_path, &guest_path_bytes);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::lstat.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = guest_stat;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let stat = read_guest_pod::<GuestStat>(&process, guest_stat)
        .unwrap_or_else(|err| panic!("guest stat read failed: {err}"));
    assert_eq!(stat.st_mode & S_IFMT, S_IFLNK);

    fs::remove_file(&host_link).unwrap_or_else(|err| panic!("link cleanup failed: {err}"));
    fs::remove_file(&host_target).unwrap_or_else(|err| panic!("target cleanup failed: {err}"));
}

#[test]
fn unlink_removes_host_file() {
    let host_path = temp_path("unlink.bin");
    fs::write(&host_path, b"unlink").unwrap_or_else(|err| panic!("seed write failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4100_7000;
    let mut guest_path_bytes = host_path.as_os_str().as_encoded_bytes().to_vec();
    guest_path_bytes.push(0);
    map_bytes(&process, guest_path, &guest_path_bytes);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::unlink.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert!(!host_path.exists());
}

#[test]
fn open_rejects_overlong_guest_path() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4100_8000;
    map_bytes(&process, guest_path, &[b'a'; 4096]);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::open.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = 0;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::ENAMETOOLONG)
    );
}

#[test]
fn mkdirat_creates_host_directory() {
    let host_path = temp_path("mkdirat-dir");

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4100_8000;
    let mut guest_path_bytes = host_path.as_os_str().as_encoded_bytes().to_vec();
    guest_path_bytes.push(0);
    map_bytes(&process, guest_path, &guest_path_bytes);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mkdirat.nr();
    guest.gpr[Gpr::Rdi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_path;
    guest.gpr[Gpr::Rdx.index()] = 0o755;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert!(host_path.is_dir());

    fs::remove_dir(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn unlinkat_removes_host_file() {
    let host_path = temp_path("unlinkat.bin");
    fs::write(&host_path, b"unlinkat").unwrap_or_else(|err| panic!("seed write failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4100_9000;
    let mut guest_path_bytes = host_path.as_os_str().as_encoded_bytes().to_vec();
    guest_path_bytes.push(0);
    map_bytes(&process, guest_path, &guest_path_bytes);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::unlinkat.nr();
    guest.gpr[Gpr::Rdi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_path;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert!(!host_path.exists());
}

#[test]
fn linkat_creates_host_hard_link() {
    let host_target = temp_path("linkat-target.bin");
    let host_link = temp_path("linkat-link.bin");
    fs::write(&host_target, b"linkat").unwrap_or_else(|err| panic!("target write failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_old = 0x4100_A000;
    let guest_new = 0x4100_B000;
    let mut guest_old_bytes = host_target.as_os_str().as_encoded_bytes().to_vec();
    guest_old_bytes.push(0);
    let mut guest_new_bytes = host_link.as_os_str().as_encoded_bytes().to_vec();
    guest_new_bytes.push(0);
    map_bytes(&process, guest_old, &guest_old_bytes);
    map_bytes(&process, guest_new, &guest_new_bytes);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::linkat.nr();
    guest.gpr[Gpr::Rdi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_old;
    guest.gpr[Gpr::Rdx.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::R10.index()] = guest_new;
    guest.gpr[Gpr::R8.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        fs::read(&host_link).unwrap_or_else(|err| panic!("link read failed: {err}")),
        b"linkat"
    );

    fs::remove_file(&host_link).unwrap_or_else(|err| panic!("link cleanup failed: {err}"));
    fs::remove_file(&host_target).unwrap_or_else(|err| panic!("target cleanup failed: {err}"));
}

#[test]
fn symlinkat_creates_host_symlink() {
    let host_target = temp_path("symlinkat-target.bin");
    let host_link = temp_path("symlinkat-link.bin");
    fs::write(&host_target, b"symlinkat")
        .unwrap_or_else(|err| panic!("target write failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_target = 0x4200_C000;
    let guest_link = 0x4200_D000;
    let mut guest_target_bytes = host_target.as_os_str().as_encoded_bytes().to_vec();
    guest_target_bytes.push(0);
    let mut guest_link_bytes = host_link.as_os_str().as_encoded_bytes().to_vec();
    guest_link_bytes.push(0);
    map_bytes(&process, guest_target, &guest_target_bytes);
    map_bytes(&process, guest_link, &guest_link_bytes);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::symlinkat.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_target;
    guest.gpr[Gpr::Rsi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rdx.index()] = guest_link;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        fs::read_link(&host_link).unwrap_or_else(|err| panic!("read_link failed: {err}")),
        host_target
    );

    fs::remove_file(&host_link).unwrap_or_else(|err| panic!("link cleanup failed: {err}"));
    fs::remove_file(&host_target).unwrap_or_else(|err| panic!("target cleanup failed: {err}"));
}

#[test]
fn x86_symlinkat_creates_host_symlink() {
    let host_target = temp_path("x86-symlinkat-target.bin");
    let host_link = temp_path("x86-symlinkat-link.bin");
    fs::write(&host_target, b"x86-symlinkat")
        .unwrap_or_else(|err| panic!("target write failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_target = 0x4100_C000;
    let guest_link = 0x4100_D000;
    let mut guest_target_bytes = host_target.as_os_str().as_encoded_bytes().to_vec();
    guest_target_bytes.push(0);
    let mut guest_link_bytes = host_link.as_os_str().as_encoded_bytes().to_vec();
    guest_link_bytes.push(0);
    map_bytes(&process, guest_target, &guest_target_bytes);
    map_bytes(&process, guest_link, &guest_link_bytes);

    guest.gpr[Gpr::Rax.index()] = X86Sysno::symlinkat.nr();
    guest.gpr[Gpr::Rbx.index()] = guest_target;
    guest.gpr[Gpr::Rcx.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rdx.index()] = guest_link;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        fs::read_link(&host_link).unwrap_or_else(|err| panic!("read_link failed: {err}")),
        host_target
    );

    fs::remove_file(&host_link).unwrap_or_else(|err| panic!("link cleanup failed: {err}"));
    fs::remove_file(&host_target).unwrap_or_else(|err| panic!("target cleanup failed: {err}"));
}

#[test]
fn open_follow_updates_symlink_atime() {
    let host_target = temp_path("open-symlink-target.bin");
    let host_link = temp_path("open-symlink-link.bin");
    fs::write(&host_target, b"symlink-open")
        .unwrap_or_else(|err| panic!("target write failed: {err}"));
    symlink(&host_target, &host_link).unwrap_or_else(|err| panic!("symlink failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4100_F000;
    let mut guest_path_bytes = host_link.as_os_str().as_encoded_bytes().to_vec();
    guest_path_bytes.push(0);
    map_bytes(&process, guest_path, &guest_path_bytes);

    let before = fs::symlink_metadata(&host_link)
        .unwrap_or_else(|err| panic!("symlink metadata failed: {err}"))
        .atime();
    sleep(Duration::from_secs(1));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::open.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = abi::O_RDONLY as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let fd = guest.gpr[Gpr::Rax.index()] as i32;
    assert!(fd >= 0);

    let after = fs::symlink_metadata(&host_link)
        .unwrap_or_else(|err| panic!("symlink metadata failed: {err}"))
        .atime();
    assert!(after > before);

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_link).unwrap_or_else(|err| panic!("link cleanup failed: {err}"));
    fs::remove_file(&host_target).unwrap_or_else(|err| panic!("target cleanup failed: {err}"));
}

#[test]
fn truncate_shrinks_host_file() {
    let host_path = temp_path("truncate.bin");
    fs::write(&host_path, b"truncate").unwrap_or_else(|err| panic!("seed write failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4100_E000;
    let mut guest_path_bytes = host_path.as_os_str().as_encoded_bytes().to_vec();
    guest_path_bytes.push(0);
    map_bytes(&process, guest_path, &guest_path_bytes);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::truncate.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = 3;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        fs::metadata(&host_path)
            .unwrap_or_else(|err| panic!("metadata failed: {err}"))
            .len(),
        3
    );

    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn ftruncate_shrinks_host_file() {
    let host_path = temp_path("ftruncate.bin");
    fs::write(&host_path, b"ftruncate").unwrap_or_else(|err| panic!("seed write failed: {err}"));
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&host_path)
        .unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::ftruncate.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = 2;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        fs::metadata(&host_path)
            .unwrap_or_else(|err| panic!("metadata failed: {err}"))
            .len(),
        2
    );

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn prctl_set_and_get_name_round_trips_guest_buffer() {
    struct ThreadNameGuard([u8; 16]);

    impl Drop for ThreadNameGuard {
        fn drop(&mut self) {
            let _ = hostcalls::prctl(PR_SET_NAME, self.0.as_ptr() as usize, 0, 0, 0);
        }
    }

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let mut original_name = [0_u8; 16];
    hostcalls::prctl(PR_GET_NAME, original_name.as_mut_ptr() as usize, 0, 0, 0)
        .unwrap_or_else(|err| panic!("PR_GET_NAME failed: {err}"));
    let _guard = ThreadNameGuard(original_name);

    let guest_set = 0x4110_0000;
    let guest_get = process
        .map_anonymous(
            Some(0x4110_1000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("get buffer map failed: {err}"));
    map_bytes(&process, guest_set, b"cross86-prctl\0");

    guest.gpr[Gpr::Rax.index()] = X64Sysno::prctl.nr();
    guest.gpr[Gpr::Rdi.index()] = PR_SET_NAME as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_set;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::R10.index()] = 0;
    guest.gpr[Gpr::R8.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let mut host_name = [0_u8; 16];
    hostcalls::prctl(PR_GET_NAME, host_name.as_mut_ptr() as usize, 0, 0, 0)
        .unwrap_or_else(|err| panic!("host PR_GET_NAME failed: {err}"));
    assert_eq!(
        &host_name[..c_string_prefix_len(&host_name)],
        b"cross86-prctl"
    );

    guest.gpr[Gpr::Rax.index()] = X64Sysno::prctl.nr();
    guest.gpr[Gpr::Rdi.index()] = PR_GET_NAME as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_get;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::R10.index()] = 0;
    guest.gpr[Gpr::R8.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let mut guest_name = [0_u8; 16];
    process
        .read_memory(guest_get, &mut guest_name)
        .unwrap_or_else(|err| panic!("guest name read failed: {err:?}"));
    assert_eq!(
        &guest_name[..c_string_prefix_len(&guest_name)],
        b"cross86-prctl"
    );
}

#[test]
fn prctl_mem_model_reflects_cross86_host_tso_state() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let mut run_prctl = |option: i32, arg2: u64| {
        guest.gpr[Gpr::Rax.index()] = X64Sysno::prctl.nr();
        guest.gpr[Gpr::Rdi.index()] = option as u64;
        guest.gpr[Gpr::Rsi.index()] = arg2;
        guest.gpr[Gpr::Rdx.index()] = 0;
        guest.gpr[Gpr::R10.index()] = 0;
        guest.gpr[Gpr::R8.index()] = 0;
        assert_eq!(
            dispatcher.dispatch_x86_64(&mut thread, &mut guest),
            LinuxSyscallOutcome::Continue
        );
        decode_guest_result(guest.gpr[Gpr::Rax.index()])
    };

    assert_eq!(
        run_prctl(PR_GET_MEM_MODEL, 0),
        Ok(libc::PR_SET_MEM_MODEL_DEFAULT as u64)
    );
    assert_eq!(
        run_prctl(PR_SET_MEM_MODEL, libc::PR_SET_MEM_MODEL_DEFAULT as u64,),
        Ok(0)
    );
    assert_eq!(
        run_prctl(PR_SET_MEM_MODEL, libc::PR_SET_MEM_MODEL_TSO as u64),
        Err(abi::EINVAL)
    );

    process.set_host_tso_enabled(true);
    assert_eq!(
        run_prctl(PR_GET_MEM_MODEL, 0),
        Ok(libc::PR_SET_MEM_MODEL_TSO as u64)
    );
    assert_eq!(
        run_prctl(PR_SET_MEM_MODEL, libc::PR_SET_MEM_MODEL_TSO as u64),
        Ok(0)
    );
    assert_eq!(
        run_prctl(PR_SET_MEM_MODEL, libc::PR_SET_MEM_MODEL_DEFAULT as u64,),
        Err(abi::EINVAL)
    );
}

#[test]
fn seccomp_firefox_probes_use_guest_state() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let mut run_prctl = |option: i32, arg2: u64, arg3: u64| {
        guest.gpr[Gpr::Rax.index()] = X64Sysno::prctl.nr();
        guest.gpr[Gpr::Rdi.index()] = option as u64;
        guest.gpr[Gpr::Rsi.index()] = arg2;
        guest.gpr[Gpr::Rdx.index()] = arg3;
        guest.gpr[Gpr::R10.index()] = 0;
        guest.gpr[Gpr::R8.index()] = 0;
        assert_eq!(
            dispatcher.dispatch_x86_64(&mut thread, &mut guest),
            LinuxSyscallOutcome::Continue
        );
        decode_guest_result(guest.gpr[Gpr::Rax.index()])
    };

    assert_eq!(run_prctl(crate::seccomp::PR_GET_SECCOMP, 0, 0), Ok(0));
    assert_eq!(
        run_prctl(
            crate::seccomp::PR_SET_SECCOMP,
            crate::seccomp::MODE_FILTER as u64,
            0,
        ),
        Err(abi::EFAULT)
    );

    guest.gpr[Gpr::Rax.index()] = X64Sysno::seccomp.nr();
    guest.gpr[Gpr::Rdi.index()] = crate::seccomp::OP_SET_MODE_FILTER as u64;
    guest.gpr[Gpr::Rsi.index()] = crate::seccomp::FILTER_FLAG_TSYNC as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EFAULT)
    );
}

#[test]
fn seccomp_filter_is_installed_and_executed() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let filter_addr = 0x4120_0000;
    let prog_addr = 0x4120_1000;
    map_bytes(
        &process,
        filter_addr,
        &sock_filter_bytes(0x06, 0, 0, crate::seccomp::RET_ERRNO | 77),
    );
    map_bytes(&process, prog_addr, &sock_fprog_bytes(1, filter_addr));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::prctl.nr();
    guest.gpr[Gpr::Rdi.index()] = crate::seccomp::PR_SET_NO_NEW_PRIVS as u64;
    guest.gpr[Gpr::Rsi.index()] = 1;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));
    assert_eq!(
        hostcalls::prctl(crate::seccomp::PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0),
        Ok(1)
    );

    guest.gpr[Gpr::Rax.index()] = X64Sysno::seccomp.nr();
    guest.gpr[Gpr::Rdi.index()] = crate::seccomp::OP_SET_MODE_FILTER as u64;
    guest.gpr[Gpr::Rsi.index()] = 0;
    guest.gpr[Gpr::Rdx.index()] = prog_addr;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::getpid.nr();
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Err(77));
}

#[test]
fn openat_and_file_mmap_read_guest_file() {
    let host_path = temp_path("mmap.bin");
    fs::write(&host_path, b"cross86 loader linux mmap")
        .unwrap_or_else(|err| panic!("file write failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let path_bytes = host_path.to_string_lossy().into_owned().into_bytes();
    let guest_path = 0x4100_0000;
    let mut nul_path = path_bytes.clone();
    nul_path.push(0);
    map_bytes(&process, guest_path, &nul_path);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::openat.nr();
    guest.gpr[Gpr::Rdi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_path;
    guest.gpr[Gpr::Rdx.index()] = abi::O_RDONLY as u64;
    guest.gpr[Gpr::R10.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let fd = guest.gpr[Gpr::Rax.index()] as i32;
    assert!(fd >= 0);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE;
    guest.gpr[Gpr::R8.index()] = fd as u64;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let mapped = guest.gpr[Gpr::Rax.index()];
    assert_ne!(mapped, errno_result(ERRNO_EOPNOTSUPP));

    let mut bytes = [0_u8; 25];
    process
        .read_memory(mapped, &mut bytes)
        .unwrap_or_else(|err| panic!("mapped read failed: {err:?}"));
    assert_eq!(&bytes, b"cross86 loader linux mmap");

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn shared_writable_mmap_alias_invalidates_existing_exec_mirror() {
    let name = std::ffi::CString::new("cross86-syscall-shared-mirror")
        .unwrap_or_else(|err| panic!("cstring failed: {err}"));
    let fd = hostcalls::memfd_create(&name, 0)
        .unwrap_or_else(|errno| panic!("memfd_create failed: {errno}"));
    hostcalls::ftruncate(fd, 0x1000).unwrap_or_else(|errno| panic!("ftruncate failed: {errno}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_EXEC;
    guest.gpr[Gpr::R10.index()] = MAP_SHARED;
    guest.gpr[Gpr::R8.index()] = fd as u64;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_ne!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EINVAL)
    );
    let _ = dispatcher.take_cache_invalidation();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_WRITE;
    guest.gpr[Gpr::R10.index()] = MAP_SHARED;
    guest.gpr[Gpr::R8.index()] = fd as u64;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_ne!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EINVAL)
    );
    assert_eq!(dispatcher.take_cache_invalidation(), CacheInvalidation::All);

    hostcalls::close(fd).unwrap_or_else(|errno| panic!("close failed: {errno}"));
}

#[test]
fn first_shared_mapping_ends_private_execution_for_both_abis() {
    for mode in [GuestMode::X86_64, GuestMode::X86] {
        let process = LinuxProcess::new(mode);
        let dispatcher = LinuxSyscallDispatcher::new(process.clone());
        let mut thread = process.new_thread();
        let mut guest = GuestContext::default();
        guest.backend.private_memory = true;
        for (flags, private) in [
            (MAP_PRIVATE, true),
            (MAP_SHARED, false),
            (MAP_PRIVATE, false),
        ] {
            let flags = flags | MAP_ANONYMOUS;
            match mode {
                GuestMode::X86_64 => {
                    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
                    guest.gpr[Gpr::Rsi.index()] = process.host_page_size();
                    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_WRITE;
                    guest.gpr[Gpr::R10.index()] = flags;
                    guest.gpr[Gpr::R8.index()] = u64::MAX;
                }
                GuestMode::X86 => {
                    guest.gpr[Gpr::Rax.index()] = X86Sysno::mmap2.nr();
                    guest.gpr[Gpr::Rcx.index()] = process.host_page_size();
                    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_WRITE;
                    guest.gpr[Gpr::Rsi.index()] = flags;
                    guest.gpr[Gpr::Rdi.index()] = u32::MAX as u64;
                }
            }
            assert_eq!(
                dispatcher.dispatch(mode, &mut thread, &mut guest),
                LinuxSyscallOutcome::Continue
            );
            assert!(
                process
                    .host_address_for_guest_range(guest.gpr[Gpr::Rax.index()], 4)
                    .is_some()
            );
            assert_eq!(guest.backend.private_memory, private);
            assert_eq!(process.has_shared_mappings(), !private);
        }
    }
}

#[test]
fn read_only_mapping_changes_preserve_unrelated_private_code() {
    use super::memory::{MemorySyscalls, MmapArgs};

    let fd = hostcalls::memfd_create(c"cross86-read-only", 0)
        .unwrap_or_else(|errno| panic!("memfd_create: {errno}"));
    for (private, prot) in [
        (true, PROT_READ),
        (true, PROT_READ | PROT_EXEC),
        (false, PROT_READ),
    ] {
        let process = LinuxProcess::new(GuestMode::X86_64);
        let page = process.host_page_size();
        hostcalls::ftruncate(fd, page as i64).unwrap_or_else(|errno| panic!("ftruncate: {errno}"));
        let dispatcher = LinuxSyscallDispatcher::new(process.clone());
        let mut thread = process.new_thread();
        let mut guest = GuestContext::default();
        guest.backend.private_memory = private;
        for (syscall, arg2, arg3) in [
            (
                X64Sysno::mmap,
                PROT_READ,
                MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS,
            ),
            (X64Sysno::mprotect, PROT_READ | PROT_WRITE, 0),
            (X64Sysno::mremap, page, 0),
            (X64Sysno::munmap, 0, 0),
        ] {
            let addr = dispatcher
                .handle_mmap(
                    &mut guest,
                    MmapArgs {
                        addr: 0,
                        len: page,
                        prot,
                        flags: MAP_PRIVATE,
                        fd,
                        offset: 0,
                    },
                )
                .unwrap_or_else(|errno| panic!("file mmap: {errno}"));
            assert!(process.is_read_only_data(addr));
            let _ = dispatcher.take_cache_invalidation();
            guest.gpr[Gpr::Rax.index()] = syscall.nr();
            guest.gpr[Gpr::Rdi.index()] = addr;
            guest.gpr[Gpr::Rsi.index()] = page;
            guest.gpr[Gpr::Rdx.index()] = arg2;
            guest.gpr[Gpr::R10.index()] = arg3;
            guest.gpr[Gpr::R8.index()] = u64::MAX;
            assert_eq!(
                dispatcher.dispatch_x86_64(&mut thread, &mut guest),
                LinuxSyscallOutcome::Continue
            );
            let result = decode_guest_result(guest.gpr[Gpr::Rax.index()]);
            assert!(result.is_ok(), "{syscall:?}: {result:?}");
            let expected = if !private {
                CacheInvalidation::All
            } else if prot & PROT_EXEC != 0 {
                CacheInvalidation::Range {
                    start: addr,
                    end: addr + page,
                }
            } else {
                CacheInvalidation::Clean
            };
            assert_eq!(
                dispatcher.take_cache_invalidation(),
                expected,
                "{syscall:?}"
            );
        }
    }
    hostcalls::close(fd).unwrap_or_else(|errno| panic!("close: {errno}"));
}

#[test]
fn anonymous_mmap_accepts_zero_extended_negative_fd() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0x2000;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE | MAP_ANONYMOUS | 0x20_000;
    guest.gpr[Gpr::R8.index()] = u32::MAX as u64;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let mapped = guest.gpr[Gpr::Rax.index()];
    assert_ne!(mapped, errno_result(ERRNO_EINVAL));
    assert!(
        process
            .host_address_for_guest_range(mapped, 0x1000)
            .is_some()
    );
    assert_eq!(
        dispatcher.take_cache_invalidation(),
        CacheInvalidation::Clean
    );
}

#[test]
fn anonymous_mmap_uses_non_fixed_hint_when_available() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let hint = 0x4600_0000_u64;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = hint;
    guest.gpr[Gpr::Rsi.index()] = 0x3000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_WRITE;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE | MAP_ANONYMOUS;
    guest.gpr[Gpr::R8.index()] = u64::MAX;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], hint);
}

#[test]
fn anonymous_mmap_falls_back_when_non_fixed_hint_conflicts() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let hint = 0x4610_0000_u64;

    process
        .map_anonymous(
            Some(hint),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("seed map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = hint;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_WRITE;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE | MAP_ANONYMOUS;
    guest.gpr[Gpr::R8.index()] = u64::MAX;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let mapped = guest.gpr[Gpr::Rax.index()];
    assert_ne!(mapped, hint);
    assert_ne!(decode_guest_result(mapped), Err(abi::EEXIST));
}

#[test]
fn anonymous_mmap_ignores_unusable_non_fixed_hint() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let hint = (1_u64 << 47) + 0x1000;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = hint;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_WRITE;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE | MAP_ANONYMOUS;
    guest.gpr[Gpr::R8.index()] = u64::MAX;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let mapped = decode_guest_result(guest.gpr[Gpr::Rax.index()])
        .unwrap_or_else(|err| panic!("mmap failed with errno {err}"));
    assert_ne!(mapped, hint);

    process
        .write_memory(mapped, &[0x7b])
        .unwrap_or_else(|err| panic!("write after hinted mmap failed: {err:?}"));
}

#[test]
fn anonymous_mmap_ignores_fd_argument() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = 0x45f0_0000_u64;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
    guest.gpr[Gpr::R8.index()] = 0;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Ok(guest_addr)
    );
}

#[test]
fn mmap_fixed_noreplace_uses_requested_address_without_replacing() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = 0x4500_0000_u64;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = 0x2000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_WRITE;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE;
    guest.gpr[Gpr::R8.index()] = u64::MAX;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], guest_addr);

    process
        .write_memory(guest_addr, &[0x5a])
        .unwrap_or_else(|err| panic!("seed write failed: {err:?}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr + 0x1000;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_WRITE;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE;
    guest.gpr[Gpr::R8.index()] = u64::MAX;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], errno_result(abi::EEXIST));

    let mut byte = [0_u8; 1];
    process
        .read_memory(guest_addr, &mut byte)
        .unwrap_or_else(|err| panic!("read after failed noreplace mmap failed: {err:?}"));
    assert_eq!(byte[0], 0x5a);
}

#[test]
fn mmap_fixed_failed_file_mapping_preserves_existing_mapping() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = 0x4520_0000_u64;

    map_bytes(&process, guest_addr, &[0x5a]);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_WRITE;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE | MAP_FIXED;
    guest.gpr[Gpr::R8.index()] = u64::MAX;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], errno_result(ERRNO_EBADF));

    let mut byte = [0_u8; 1];
    process
        .read_memory(guest_addr, &mut byte)
        .unwrap_or_else(|err| panic!("read after failed fixed mmap failed: {err:?}"));
    assert_eq!(byte[0], 0x5a);
}

#[test]
fn mmap_fixed_host_mmap_failure_preserves_existing_mapping() {
    let host_path = temp_path("mmap-fixed-write-only.bin");
    fs::write(&host_path, b"not readable through mmap")
        .unwrap_or_else(|err| panic!("seed file failed: {err}"));
    let file = fs::OpenOptions::new()
        .write(true)
        .open(&host_path)
        .unwrap_or_else(|err| panic!("open write-only failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = 0x4540_0000_u64;

    map_bytes(&process, guest_addr, &[0x3c]);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE | MAP_FIXED;
    guest.gpr[Gpr::R8.index()] = fd as u64;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EACCES)
    );

    let mut byte = [0_u8; 1];
    process
        .read_memory(guest_addr, &mut byte)
        .unwrap_or_else(|err| panic!("read after host mmap failure failed: {err:?}"));
    assert_eq!(byte[0], 0x3c);

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn mmap_fixed_failed_anonymous_mapping_preserves_existing_mapping() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = 0x4530_0000_u64;

    map_bytes(&process, guest_addr, &[0xa5]);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mmap.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ | PROT_WRITE;
    guest.gpr[Gpr::R10.index()] = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
    guest.gpr[Gpr::R8.index()] = u64::MAX;
    guest.gpr[Gpr::R9.index()] = 0x1000;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], errno_result(ERRNO_EINVAL));

    let mut byte = [0_u8; 1];
    process
        .read_memory(guest_addr, &mut byte)
        .unwrap_or_else(|err| panic!("read after failed fixed anonymous mmap failed: {err:?}"));
    assert_eq!(byte[0], 0xa5);
}

#[test]
fn mprotect_reports_precise_cache_invalidation_range() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = process
        .map_anonymous(
            Some(0x4400_0000),
            0x3000,
            MappingPerms::READ | MappingPerms::EXEC,
            None,
        )
        .unwrap_or_else(|err| panic!("mapping failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mprotect.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr + 0x1000;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        dispatcher.take_cache_invalidation(),
        CacheInvalidation::Range {
            start: guest_addr + 0x1000,
            end: guest_addr + 0x2000,
        }
    );
}

#[test]
fn pkey_mprotect_reports_precise_cache_invalidation_range() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = process
        .map_anonymous(
            Some(0x4590_0000),
            0x3000,
            MappingPerms::READ | MappingPerms::EXEC,
            None,
        )
        .unwrap_or_else(|err| panic!("mapping failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::pkey_mprotect.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr + 0x1000;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    guest.gpr[Gpr::Rdx.index()] = PROT_READ;
    guest.gpr[Gpr::Rcx.index()] = u64::MAX;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        dispatcher.take_cache_invalidation(),
        CacheInvalidation::Range {
            start: guest_addr + 0x1000,
            end: guest_addr + 0x2000,
        }
    );
}

#[test]
fn munmap_reports_precise_cache_invalidation_range() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = process
        .map_anonymous(
            Some(0x4410_0000),
            0x2000,
            MappingPerms::READ | MappingPerms::WRITE | MappingPerms::EXEC,
            None,
        )
        .unwrap_or_else(|err| panic!("mapping failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::munmap.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = 0x2000;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        dispatcher.take_cache_invalidation(),
        CacheInvalidation::Range {
            start: guest_addr,
            end: guest_addr + 0x2000,
        }
    );
}

#[test]
fn munmap_rejects_length_roundup_overflow_with_einval() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = process
        .map_anonymous(
            Some(0x4410_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("mapping failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::munmap.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = u64::MAX - process.host_page_size() + 1;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EINVAL)
    );
    assert!(
        process
            .host_address_for_guest_range(guest_addr, 0x1000)
            .is_some()
    );
}

#[test]
fn writev_writes_guest_iovecs_to_host_file() {
    let host_path = temp_path("writev.bin");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&host_path)
        .unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let guest_iov = 0x4340_0000;
    let guest_a = 0x4340_1000;
    let guest_b = 0x4340_2000;
    map_bytes(&process, guest_a, b"cross86 ");
    map_bytes(&process, guest_b, b"writev");
    process
        .map_anonymous(
            Some(guest_iov),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("iov map failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov,
        &GuestIovec64 {
            iov_base: guest_a,
            iov_len: 8,
        },
    )
    .unwrap_or_else(|err| panic!("iov[0] write failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov + size_of::<GuestIovec64>() as u64,
        &GuestIovec64 {
            iov_base: guest_b,
            iov_len: 6,
        },
    )
    .unwrap_or_else(|err| panic!("iov[1] write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::writev.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_iov;
    guest.gpr[Gpr::Rdx.index()] = 2;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 14);

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    assert_eq!(
        fs::read(&host_path).unwrap_or_else(|err| panic!("readback failed: {err}")),
        b"cross86 writev"
    );
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn x86_writev_uses_i386_iovec_layout() {
    let host_path = temp_path("x86-writev.bin");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&host_path)
        .unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let guest_iov = 0x4341_0000;
    let guest_a = 0x4341_1000;
    let guest_b = 0x4341_2000;
    map_bytes(&process, guest_a, b"x86 ");
    map_bytes(&process, guest_b, b"writev");
    process
        .map_anonymous(
            Some(guest_iov),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("iov map failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov,
        &GuestIovec32 {
            iov_base: guest_a as u32,
            iov_len: 4,
        },
    )
    .unwrap_or_else(|err| panic!("iov[0] write failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov + size_of::<GuestIovec32>() as u64,
        &GuestIovec32 {
            iov_base: guest_b as u32,
            iov_len: 6,
        },
    )
    .unwrap_or_else(|err| panic!("iov[1] write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::writev.nr();
    guest.gpr[Gpr::Rbx.index()] = fd as u64;
    guest.gpr[Gpr::Rcx.index()] = guest_iov;
    guest.gpr[Gpr::Rdx.index()] = 2;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(10));

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    assert_eq!(
        fs::read(&host_path).unwrap_or_else(|err| panic!("readback failed: {err}")),
        b"x86 writev"
    );
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn x86_umask_returns_previous_mask() {
    static UMASK_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();

    struct UmaskGuard(u32);

    impl Drop for UmaskGuard {
        fn drop(&mut self) {
            hostcalls::umask(self.0);
        }
    }

    let _lock = UMASK_LOCK
        .get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|err| err.into_inner());
    let original = hostcalls::umask(0o022);
    let _guard = UmaskGuard(original);

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X86Sysno::umask.nr();
    guest.gpr[Gpr::Rbx.index()] = 0o077;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0o022));
}

#[test]
fn readv_reads_host_file_into_guest_iovecs() {
    let host_path = temp_path("readv.bin");
    fs::write(&host_path, b"hello readv").unwrap_or_else(|err| panic!("seed write failed: {err}"));
    let file = fs::File::open(&host_path).unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let guest_iov = 0x4350_0000;
    let guest_a = process
        .map_anonymous(
            Some(0x4350_1000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buf a map failed: {err}"));
    let guest_b = process
        .map_anonymous(
            Some(0x4350_2000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buf b map failed: {err}"));
    process
        .map_anonymous(
            Some(guest_iov),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("iov map failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov,
        &GuestIovec64 {
            iov_base: guest_a,
            iov_len: 6,
        },
    )
    .unwrap_or_else(|err| panic!("iov[0] write failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov + size_of::<GuestIovec64>() as u64,
        &GuestIovec64 {
            iov_base: guest_b,
            iov_len: 5,
        },
    )
    .unwrap_or_else(|err| panic!("iov[1] write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::readv.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_iov;
    guest.gpr[Gpr::Rdx.index()] = 2;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 11);

    let mut a = [0_u8; 6];
    let mut b = [0_u8; 5];
    process
        .read_memory(guest_a, &mut a)
        .unwrap_or_else(|err| panic!("buf a read failed: {err:?}"));
    process
        .read_memory(guest_b, &mut b)
        .unwrap_or_else(|err| panic!("buf b read failed: {err:?}"));
    assert_eq!(&a, b"hello ");
    assert_eq!(&b, b"readv");

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn readv_bad_fd_precedes_guest_fault() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_iov = process
        .map_anonymous(
            Some(0x4400_3000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("iov map failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov,
        &GuestIovec64 {
            iov_base: 0x4400_3800,
            iov_len: 8,
        },
    )
    .unwrap_or_else(|err| panic!("iov write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::readv.nr();
    guest.gpr[Gpr::Rdi.index()] = (-1_i32) as u32 as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_iov;
    guest.gpr[Gpr::Rdx.index()] = 1;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EBADF)
    );
}

#[test]
fn read_returns_efault_without_consuming_host_input() {
    let host_path = temp_path("read-efault.bin");
    fs::write(&host_path, b"hello").unwrap_or_else(|err| panic!("seed write failed: {err}"));
    let file = fs::File::open(&host_path).unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::read.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = 0x4400_1000;
    guest.gpr[Gpr::Rdx.index()] = 5;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EFAULT)
    );
    assert_eq!(
        hostcalls::lseek(fd, 0, 1).unwrap_or_else(|err| panic!("lseek failed: {err}")),
        0
    );

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn readv_returns_efault_without_consuming_host_input() {
    let host_path = temp_path("readv-efault.bin");
    fs::write(&host_path, b"hello").unwrap_or_else(|err| panic!("seed write failed: {err}"));
    let file = fs::File::open(&host_path).unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_iov = process
        .map_anonymous(
            Some(0x4400_2000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("iov map failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov,
        &GuestIovec64 {
            iov_base: 0x4400_3000,
            iov_len: 5,
        },
    )
    .unwrap_or_else(|err| panic!("iov write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::readv.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_iov;
    guest.gpr[Gpr::Rdx.index()] = 1;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EFAULT)
    );
    assert_eq!(
        hostcalls::lseek(fd, 0, 1).unwrap_or_else(|err| panic!("lseek failed: {err}")),
        0
    );

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn read_returns_efault_for_readonly_guest_buffer() {
    let host_path = temp_path("read-readonly-efault.bin");
    fs::write(&host_path, b"hello").unwrap_or_else(|err| panic!("seed write failed: {err}"));
    let file = fs::File::open(&host_path).unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    process
        .map_anonymous(Some(0x4400_4000), 0x1000, MappingPerms::READ, None)
        .unwrap_or_else(|err| panic!("guest buffer map failed: {err}"));

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    guest.gpr[Gpr::Rax.index()] = X64Sysno::read.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = 0x4400_4000;
    guest.gpr[Gpr::Rdx.index()] = 5;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EFAULT)
    );
    assert_eq!(
        hostcalls::lseek(fd, 0, 1).unwrap_or_else(|err| panic!("lseek failed: {err}")),
        0
    );

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn readv_zero_len_iov_outside_guest_space_faults() {
    let host_path = temp_path("readv-zero-len-efault.bin");
    fs::write(&host_path, b"hello").unwrap_or_else(|err| panic!("seed write failed: {err}"));
    let file = fs::File::open(&host_path).unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_iov = process
        .map_anonymous(
            Some(0x4400_4000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("iov map failed: {err}"));
    let guest_buf = process
        .map_anonymous(
            Some(0x4400_5000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buf map failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov,
        &GuestIovec64 {
            iov_base: u64::MAX,
            iov_len: 0,
        },
    )
    .unwrap_or_else(|err| panic!("iov[0] write failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov + size_of::<GuestIovec64>() as u64,
        &GuestIovec64 {
            iov_base: guest_buf,
            iov_len: 5,
        },
    )
    .unwrap_or_else(|err| panic!("iov[1] write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::readv.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_iov;
    guest.gpr[Gpr::Rdx.index()] = 2;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EFAULT)
    );

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn getdents64_reads_host_directory_entries() {
    let host_dir = temp_path("dirents");
    fs::create_dir(&host_dir).unwrap_or_else(|err| panic!("dir create failed: {err}"));
    let entry_path = host_dir.join("entry.txt");
    fs::write(&entry_path, b"x").unwrap_or_else(|err| panic!("entry write failed: {err}"));
    let dir = fs::File::open(&host_dir).unwrap_or_else(|err| panic!("dir open failed: {err}"));
    let fd = dir.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_buf = process
        .map_anonymous(
            Some(0x4350_0000),
            0x4000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::getdents64.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_buf;
    guest.gpr[Gpr::Rdx.index()] = 0x4000;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let count = guest.gpr[Gpr::Rax.index()] as usize;
    assert!(count > 0);

    let mut bytes = vec![0_u8; count];
    process
        .read_memory(guest_buf, &mut bytes)
        .unwrap_or_else(|err| panic!("dirent read failed: {err:?}"));
    assert!(
        bytes
            .windows(b"entry.txt\0".len())
            .any(|window| window == b"entry.txt\0")
    );

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&entry_path).unwrap_or_else(|err| panic!("entry cleanup failed: {err}"));
    fs::remove_dir(&host_dir).unwrap_or_else(|err| panic!("dir cleanup failed: {err}"));
}

#[test]
fn getdents_reads_host_directory_entries() {
    let host_dir = temp_path("dirents-legacy");
    fs::create_dir(&host_dir).unwrap_or_else(|err| panic!("dir create failed: {err}"));
    let entry_path = host_dir.join("entry.txt");
    fs::write(&entry_path, b"x").unwrap_or_else(|err| panic!("entry write failed: {err}"));
    let dir = fs::File::open(&host_dir).unwrap_or_else(|err| panic!("dir open failed: {err}"));
    let fd = dir.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_buf = process
        .map_anonymous(
            Some(0x4360_0000),
            0x4000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::getdents.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_buf;
    guest.gpr[Gpr::Rdx.index()] = 0x4000;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let count = guest.gpr[Gpr::Rax.index()] as usize;
    assert!(count > 0);

    let mut bytes = vec![0_u8; count];
    process
        .read_memory(guest_buf, &mut bytes)
        .unwrap_or_else(|err| panic!("dirent read failed: {err:?}"));
    assert!(
        bytes
            .windows(b"entry.txt".len())
            .any(|window| window == b"entry.txt")
    );

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&entry_path).unwrap_or_else(|err| panic!("entry cleanup failed: {err}"));
    fs::remove_dir(&host_dir).unwrap_or_else(|err| panic!("dir cleanup failed: {err}"));
}

#[test]
fn getdents32_uses_i386_dirent_layout() {
    let host_dir = temp_path("dirents-i386");
    fs::create_dir(&host_dir).unwrap_or_else(|err| panic!("dir create failed: {err}"));
    let entry_path = host_dir.join("entry.txt");
    fs::write(&entry_path, b"x").unwrap_or_else(|err| panic!("entry write failed: {err}"));
    let dir = fs::File::open(&host_dir).unwrap_or_else(|err| panic!("dir open failed: {err}"));
    let fd = dir.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_buf = process
        .map_anonymous(
            Some(0x4370_0000),
            0x4000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::getdents.nr();
    guest.gpr[Gpr::Rbx.index()] = fd as u64;
    guest.gpr[Gpr::Rcx.index()] = guest_buf;
    guest.gpr[Gpr::Rdx.index()] = 0x4000;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let count = guest.gpr[Gpr::Rax.index()] as usize;
    assert!(count > 0);

    let mut bytes = vec![0_u8; count];
    process
        .read_memory(guest_buf, &mut bytes)
        .unwrap_or_else(|err| panic!("dirent read failed: {err:?}"));

    let mut offset = 0_usize;
    let mut found_entry = false;
    while offset < count {
        assert!(count - offset >= super::dirent::GUEST_DIRENT32_NAME + 2);
        let reclen = u16::from_le_bytes([
            bytes[offset + super::dirent::GUEST_DIRENT32_RECLEN],
            bytes[offset + super::dirent::GUEST_DIRENT32_RECLEN + 1],
        ]) as usize;
        assert!(reclen >= super::dirent::GUEST_DIRENT32_NAME + 2);
        assert_eq!(reclen % 4, 0);
        assert!(offset + reclen <= count);

        let name_start = offset + super::dirent::GUEST_DIRENT32_NAME;
        let name_end = bytes[name_start..offset + reclen - 1]
            .iter()
            .position(|byte| *byte == 0)
            .map(|len| name_start + len)
            .unwrap_or_else(|| panic!("dirent missing nul terminator"));
        if &bytes[name_start..name_end] == b"entry.txt" {
            found_entry = true;
        }
        offset += reclen;
    }
    assert_eq!(offset, count);
    assert!(found_entry);

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&entry_path).unwrap_or_else(|err| panic!("entry cleanup failed: {err}"));
    fs::remove_dir(&host_dir).unwrap_or_else(|err| panic!("dir cleanup failed: {err}"));
}

#[test]
fn pwrite64_writes_guest_buffer_at_offset() {
    let host_path = temp_path("pwrite64.bin");
    fs::write(&host_path, b"0123456789").unwrap_or_else(|err| panic!("seed write failed: {err}"));
    let file = fs::OpenOptions::new()
        .write(true)
        .open(&host_path)
        .unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let guest_buf = 0x4360_0000;
    map_bytes(&process, guest_buf, b"XY");

    guest.gpr[Gpr::Rax.index()] = X64Sysno::pwrite64.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_buf;
    guest.gpr[Gpr::Rdx.index()] = 2;
    guest.gpr[Gpr::R10.index()] = 4;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 2);

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    assert_eq!(
        fs::read(&host_path).unwrap_or_else(|err| panic!("readback failed: {err}")),
        b"0123XY6789"
    );
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn readlinkat_proc_self_exe_uses_guest_program_path() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    process.set_program_path(Some("/tmp/guest-binary".to_owned()));

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let guest_path = 0x4200_4000;
    let guest_buf = 0x4200_1000;
    map_bytes(&process, guest_path, b"/proc/self/exe\0");
    process
        .map_anonymous(
            Some(guest_buf),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::readlinkat.nr();
    guest.gpr[Gpr::Rdi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_path;
    guest.gpr[Gpr::Rdx.index()] = guest_buf;
    guest.gpr[Gpr::R10.index()] = 64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let count = guest.gpr[Gpr::Rax.index()] as usize;
    let mut result = vec![0_u8; count];
    process
        .read_memory(guest_buf, &mut result)
        .unwrap_or_else(|err| panic!("result read failed: {err:?}"));
    assert_eq!(result, b"/tmp/guest-binary");
}

#[test]
fn openat_proc_self_exe_reads_guest_program_file() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_else(|err| panic!("clock failed: {err}"))
        .as_nanos();
    let host_path = std::env::temp_dir().join(format!("cross86-proc-self-exe-{stamp}"));
    fs::write(&host_path, b"\x7FELFguest-exe")
        .unwrap_or_else(|err| panic!("guest exe write failed: {err}"));
    process.set_program_path(Some(host_path.to_string_lossy().into_owned()));

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let guest_path = 0x4200_0000;
    map_bytes(&process, guest_path, b"/proc/self/exe\0");

    guest.gpr[Gpr::Rax.index()] = X64Sysno::openat.nr();
    guest.gpr[Gpr::Rdi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_path;
    guest.gpr[Gpr::Rdx.index()] = abi::O_RDONLY as u64;
    guest.gpr[Gpr::R10.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let fd = guest.gpr[Gpr::Rax.index()] as i32;
    assert!(fd >= 0, "openat returned error {fd}");

    let bytes = read_all_host_fd(fd);
    assert_eq!(&bytes, b"\x7FELFguest-exe");

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn openat_proc_self_maps_reports_guest_regions() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    process
        .map_anonymous(
            Some(0x4000_0000),
            0x2000,
            MappingPerms::READ | MappingPerms::EXEC,
            Some("/tmp/guest-main".to_owned()),
        )
        .unwrap_or_else(|err| panic!("text map failed: {err}"));
    process
        .map_anonymous(
            Some(0x7fff_0000),
            0x3000,
            MappingPerms::READ | MappingPerms::WRITE,
            Some("[stack]".to_owned()),
        )
        .unwrap_or_else(|err| panic!("stack map failed: {err}"));

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4200_2000;
    map_bytes(&process, guest_path, b"/proc/self/maps\0");

    guest.gpr[Gpr::Rax.index()] = X64Sysno::openat.nr();
    guest.gpr[Gpr::Rdi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_path;
    guest.gpr[Gpr::Rdx.index()] = abi::O_RDONLY as u64;
    guest.gpr[Gpr::R10.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let fd = guest.gpr[Gpr::Rax.index()] as i32;
    let maps = String::from_utf8(read_all_host_fd(fd))
        .unwrap_or_else(|err| panic!("maps utf8 failed: {err}"));
    hostcalls::close_quietly(fd);

    assert!(
        maps.contains("0000000040000000-0000000040002000 r-xp 00000000 00:00 0 /tmp/guest-main")
    );
    assert!(maps.contains("000000007fff0000-000000007fff3000 rw-p 00000000 00:00 0 [stack]"));
}

#[test]
fn openat_proc_statm_reads_the_registered_child() {
    use super::fs::FileSyscalls;

    const O_WRONLY: u64 = 1;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    process.set_trace_shared(snap::install(None));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let child = std::process::Command::new("/bin/true")
        .spawn()
        .unwrap_or_else(|err| panic!("child spawn failed: {err}"));
    let pid = child.id();
    let path = format!("/proc/{pid}/statm");
    let addr = 0x4200_5000;
    map_bytes(&process, addr, format!("{path}\0").as_bytes());
    let open = || dispatcher.handle_openat(abi::AT_FDCWD, addr, abi::O_RDONLY as u64, 0);

    assert_eq!(open(), Err(abi::ENOENT));
    snap::register_process(&process, u64::from(pid));
    assert_eq!(
        dispatcher.handle_openat(abi::AT_FDCWD, addr, O_WRONLY, 0),
        Err(abi::EACCES)
    );
    let fd = open().unwrap_or_else(|err| panic!("statm open failed: {err}"));
    let target = fs::read_link(format!("/proc/self/fd/{fd}"));
    hostcalls::close_quietly(fd);
    assert_eq!(dispatcher.handle_wait4(pid as i32, 0, 0, 0), Ok(pid as i32));
    assert_eq!(open(), Err(abi::ENOENT));
    assert_eq!(
        target.unwrap_or_else(|err| panic!("statm readlink failed: {err}")),
        Path::new(&path)
    );

    process
        .write_memory(addr, b"/proc/self/statm\0")
        .unwrap_or_else(|err| panic!("path write failed: {err}"));
    let fd = open().unwrap_or_else(|err| panic!("self statm open failed: {err}"));
    let bytes = read_all_host_fd(fd);
    hostcalls::close_quietly(fd);
    assert_eq!(bytes, procfs::build_proc_self_statm(&process).as_bytes());
}

#[test]
fn openat_proc_self_auxv_reports_guest_entries() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    process.set_initial_auxv(vec![
        AuxvEntry {
            key: 9,
            value: 0x4010_1234,
        },
        AuxvEntry {
            key: 31,
            value: 0x7fff_f000,
        },
    ]);

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4200_3000;
    map_bytes(&process, guest_path, b"/proc/self/auxv\0");

    guest.gpr[Gpr::Rax.index()] = X64Sysno::openat.nr();
    guest.gpr[Gpr::Rdi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_path;
    guest.gpr[Gpr::Rdx.index()] = abi::O_RDONLY as u64;
    guest.gpr[Gpr::R10.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let fd = guest.gpr[Gpr::Rax.index()] as i32;
    let auxv = read_all_host_fd(fd);
    hostcalls::close_quietly(fd);

    let words = auxv
        .chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap_or_else(|_| unreachable!())))
        .collect::<Vec<_>>();
    assert_eq!(words, vec![9, 0x4010_1234, 31, 0x7fff_f000, 0, 0]);
}

#[test]
fn uname_reports_x86_64_machine() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_buf = process
        .map_anonymous(
            Some(0x43a1_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::uname.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_buf;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let utsname = read_guest_pod::<GuestUtsname>(&process, guest_buf)
        .unwrap_or_else(|err| panic!("uname read failed: {err}"));
    assert_eq!(&utsname.sysname[..5], b"Linux");
    assert_eq!(&utsname.machine[..6], b"x86_64");
}

#[test]
fn uname_x86_defaults_to_x86_64_machine() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_buf = process
        .map_anonymous(
            Some(0x43a2_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::uname.nr();
    guest.gpr[Gpr::Rbx.index()] = guest_buf;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let utsname = read_guest_pod::<GuestUtsname>(&process, guest_buf)
        .unwrap_or_else(|err| panic!("uname read failed: {err}"));
    assert_eq!(&utsname.sysname[..5], b"Linux");
    assert_eq!(&utsname.machine[..6], b"x86_64");
}

#[test]
fn uname_x86_honors_linux32_personality() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_buf = process
        .map_anonymous(
            Some(0x43a3_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));

    thread.set_personality(PER_LINUX32);
    guest.gpr[Gpr::Rax.index()] = X86Sysno::uname.nr();
    guest.gpr[Gpr::Rbx.index()] = guest_buf;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let utsname = read_guest_pod::<GuestUtsname>(&process, guest_buf)
        .unwrap_or_else(|err| panic!("uname read failed: {err}"));
    assert_eq!(&utsname.machine[..4], b"i686");
}

#[test]
fn sethostname_and_setdomainname_return_eperm() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::sethostname.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()] as i64, -(abi::EPERM as i64));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::setdomainname.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()] as i64, -(abi::EPERM as i64));
}

#[test]
fn clock_gettime_writes_guest_timespec() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_buf = process
        .map_anonymous(
            Some(0x4310_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::clock_gettime.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = guest_buf;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let timespec = read_guest_pod::<GuestTimespec>(&process, guest_buf)
        .unwrap_or_else(|err| panic!("clock_gettime read failed: {err}"));
    assert!(timespec.tv_sec >= 0);
    assert!((0..1_000_000_000).contains(&timespec.tv_nsec));
}

#[test]
fn clock_getres_writes_guest_timespec() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_buf = process
        .map_anonymous(
            Some(0x4312_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::clock_getres.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = guest_buf;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let timespec = read_guest_pod::<GuestTimespec>(&process, guest_buf)
        .unwrap_or_else(|err| panic!("clock_getres read failed: {err}"));
    assert!(timespec.tv_sec >= 0);
    assert!((0..1_000_000_000).contains(&timespec.tv_nsec));
    assert!(timespec.tv_sec != 0 || timespec.tv_nsec != 0);
}

#[test]
fn clock_getres_accepts_null_timespec() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::clock_getres.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
}

#[test]
fn gettimeofday_writes_guest_timeval_and_timezone() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_tv = process
        .map_anonymous(
            Some(0x4314_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("timeval map failed: {err}"));
    let guest_tz = process
        .map_anonymous(
            Some(0x4314_1000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("timezone map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::gettimeofday.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_tv;
    guest.gpr[Gpr::Rsi.index()] = guest_tz;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let timeval = read_guest_pod::<GuestTimeval>(&process, guest_tv)
        .unwrap_or_else(|err| panic!("gettimeofday read failed: {err}"));
    let timezone = read_guest_pod::<GuestTimezone>(&process, guest_tz)
        .unwrap_or_else(|err| panic!("timezone read failed: {err}"));
    assert!(timeval.tv_sec >= 0);
    assert!((0..1_000_000).contains(&timeval.tv_usec));
    assert_eq!(timezone, GuestTimezone::default());
}

#[test]
fn time_syscall_writes_guest_time_t() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_buf = process
        .map_anonymous(
            Some(0x4318_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("buffer map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::time.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_buf;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let returned = guest.gpr[Gpr::Rax.index()] as i64;
    let stored = read_guest_pod::<i64>(&process, guest_buf)
        .unwrap_or_else(|err| panic!("time read failed: {err}"));
    assert!(returned > 0);
    assert_eq!(stored, returned);
}

#[test]
fn capget_matches_host_kernel_capabilities() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let header_addr = process
        .map_anonymous(
            Some(0x4319_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("header map failed: {err}"));
    let data_addr = process
        .map_anonymous(
            Some(0x4319_1000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("data map failed: {err}"));

    let expected_header = abi::GuestCapabilityHeader {
        version: abi::LINUX_CAPABILITY_VERSION_3,
        pid: 0,
    };
    write_guest_pod(&process, header_addr, &expected_header)
        .unwrap_or_else(|err| panic!("header write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::capget.nr();
    guest.gpr[Gpr::Rdi.index()] = header_addr;
    guest.gpr[Gpr::Rsi.index()] = data_addr;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let guest_header = read_guest_pod::<abi::GuestCapabilityHeader>(&process, header_addr)
        .unwrap_or_else(|err| panic!("guest header read failed: {err}"));
    let mut guest_bytes = [0_u8; core::mem::size_of::<abi::GuestCapabilityData>() * 2];
    process
        .read_memory(data_addr, &mut guest_bytes)
        .unwrap_or_else(|err| panic!("guest capability read failed: {err:?}"));
    let guest_data = unsafe {
        // SAFETY: the byte buffer comes from a mapped guest range and matches the POD array layout.
        core::ptr::read_unaligned(guest_bytes.as_ptr().cast::<[abi::GuestCapabilityData; 2]>())
    };

    let mut host_header = expected_header;
    let mut host_data = [abi::GuestCapabilityData::default(); 2];
    hostcalls::capget(&mut host_header, host_data.as_mut_ptr())
        .unwrap_or_else(|err| panic!("host capget failed: {err}"));

    assert_eq!(guest_header, host_header);
    assert_eq!(guest_data, host_data);
}

#[test]
fn eventfd2_creates_readable_counter_fd() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::eventfd2.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let fd = guest.gpr[Gpr::Rax.index()] as i32;
    assert!(fd >= 0);
    hostcalls::write(fd, &1_u64.to_ne_bytes())
        .unwrap_or_else(|err| panic!("eventfd write failed: {err}"));
    let mut value = [0_u8; 8];
    hostcalls::read(fd, &mut value).unwrap_or_else(|err| panic!("eventfd read failed: {err}"));
    hostcalls::close(fd).unwrap_or_else(|err| panic!("eventfd close failed: {err}"));
    assert_eq!(u64::from_ne_bytes(value), 1);
}

#[test]
fn epoll_create_opens_poll_fd() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::epoll_create.nr();
    guest.gpr[Gpr::Rdi.index()] = 1;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let fd = guest.gpr[Gpr::Rax.index()] as i32;
    assert!(fd >= 0);
    hostcalls::close(fd).unwrap_or_else(|errno| panic!("epoll close failed: {errno}"));
}

#[test]
fn clock_nanosleep_accepts_zero_timeout() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let request_ptr = process
        .map_anonymous(
            Some(0x4320_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("request map failed: {err}"));

    write_guest_pod(
        &process,
        request_ptr,
        &GuestTimespec {
            tv_sec: 0,
            tv_nsec: 0,
        },
    )
    .unwrap_or_else(|err| panic!("request write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::clock_nanosleep.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0;
    guest.gpr[Gpr::Rdx.index()] = request_ptr;
    guest.gpr[Gpr::R10.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
}

#[test]
fn madvise_accepts_guest_mapping() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = process
        .map_anonymous(
            Some(0x4330_0000),
            0x2000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("mapping failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::madvise.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = 0x2000;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert!(!dispatcher.take_cache_dirty());
}

#[test]
fn madvise_accepts_ranges_split_by_mprotect() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = process
        .map_anonymous(
            Some(0x4340_0000),
            0x3000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("mapping failed: {err}"));
    process
        .protect(guest_addr, 0x1000, MappingPerms::empty())
        .unwrap_or_else(|err| panic!("protect failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::madvise.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = 0x3000;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
}

#[test]
fn mincore_reports_guest_residency() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = process
        .map_anonymous(
            Some(0x4350_0000),
            0x2000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("mapping failed: {err}"));
    let vec_addr = process
        .map_anonymous(
            Some(0x4351_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("vec mapping failed: {err}"));

    let host_addr = process
        .host_address_for_guest_range(guest_addr, 0x1000)
        .unwrap_or_else(|| panic!("guest mapping has no host address"));
    unsafe {
        // SAFETY: the mapped guest page is writable and host-accessible for the full range.
        *(host_addr as *mut u8) = 1;
    }

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mincore.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = 0x2000;
    guest.gpr[Gpr::Rdx.index()] = vec_addr;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let mut vec = [0_u8; 2];
    process
        .read_memory(vec_addr, &mut vec)
        .unwrap_or_else(|err| panic!("vec read failed: {err:?}"));
    assert_ne!(vec[0] & 1, 0);
}

#[test]
fn mincore_accepts_ranges_split_by_mprotect() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_addr = process
        .map_anonymous(
            Some(0x4360_0000),
            0x3000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("mapping failed: {err}"));
    let vec_addr = process
        .map_anonymous(
            Some(0x4361_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("vec mapping failed: {err}"));
    process
        .protect(guest_addr, 0x1000, MappingPerms::empty())
        .unwrap_or_else(|err| panic!("protect failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mincore.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_addr;
    guest.gpr[Gpr::Rsi.index()] = 0x3000;
    guest.gpr[Gpr::Rdx.index()] = vec_addr;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
}

#[test]
fn rt_sigprocmask_tracks_thread_mask() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let set_ptr = 0x4400_0000;
    let old_ptr = 0x4400_1000;

    process
        .map_anonymous(
            Some(set_ptr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("set map failed: {err}"));
    process
        .map_anonymous(
            Some(old_ptr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("old map failed: {err}"));
    process
        .write_memory(set_ptr, &0x55_u64.to_le_bytes())
        .unwrap_or_else(|err| panic!("set write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::rt_sigprocmask.nr();
    guest.gpr[Gpr::Rdi.index()] = SIG_SETMASK;
    guest.gpr[Gpr::Rsi.index()] = set_ptr;
    guest.gpr[Gpr::Rdx.index()] = old_ptr;
    guest.gpr[Gpr::R10.index()] = GUEST_SIGSET_SIZE_X64 as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(thread.signal_mask(), 0x55);
}

#[test]
fn rt_sigsuspend_validates_guest_mask_args() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process);
    let mut thread = LinuxThread::new();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::rt_sigsuspend.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = GUEST_SIGSET_SIZE_X64 as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(ERRNO_EFAULT)
    );

    guest.gpr[Gpr::Rax.index()] = X64Sysno::rt_sigsuspend.nr();
    guest.gpr[Gpr::Rdi.index()] = 0x4400_0000;
    guest.gpr[Gpr::Rsi.index()] = (GUEST_SIGSET_SIZE_X64 - 1) as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(ERRNO_EINVAL)
    );
}

#[test]
fn sched_priority_limits_are_forwarded() {
    const SCHED_OTHER: u64 = 0;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::sched_get_priority_max.nr();
    guest.gpr[Gpr::Rdi.index()] = SCHED_OTHER;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::sched_get_priority_min.nr();
    guest.gpr[Gpr::Rdi.index()] = SCHED_OTHER;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
}

#[test]
fn x86_sched_queries_are_forwarded() {
    const SCHED_OTHER: u64 = 0;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let param_addr = 0x4410_0000;

    process
        .map_anonymous(
            Some(param_addr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("param map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::sched_getparam.nr();
    guest.gpr[Gpr::Rbx.index()] = 0;
    guest.gpr[Gpr::Rcx.index()] = param_addr;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));

    guest.gpr.fill(0);
    guest.gpr[Gpr::Rax.index()] = X86Sysno::sched_getscheduler.nr();
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Ok(SCHED_OTHER)
    );

    guest.gpr.fill(0);
    guest.gpr[Gpr::Rax.index()] = X86Sysno::sched_get_priority_max.nr();
    guest.gpr[Gpr::Rbx.index()] = SCHED_OTHER;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));

    guest.gpr.fill(0);
    guest.gpr[Gpr::Rax.index()] = X86Sysno::sched_get_priority_min.nr();
    guest.gpr[Gpr::Rbx.index()] = SCHED_OTHER;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));
}

#[test]
fn x86_timerfd_create_is_forwarded() {
    const CLOCK_MONOTONIC: u64 = 1;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X86Sysno::timerfd_create.nr();
    guest.gpr[Gpr::Rbx.index()] = CLOCK_MONOTONIC;
    guest.gpr[Gpr::Rcx.index()] = abi::O_CLOEXEC as u32 as u64;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let fd = decode_guest_result(guest.gpr[Gpr::Rax.index()])
        .unwrap_or_else(|errno| panic!("timerfd_create failed: {errno}")) as i32;
    assert!(fd >= 0);
    hostcalls::close_quietly(fd);
}

#[test]
fn x86_ptrace_regs_use_i386_layout() {
    let regs = snap::X64UserRegs {
        rbx: 0x1111_2222_3333_4444,
        rcx: 0x2222_3333_4444_5555,
        rdx: 0x3333_4444_5555_6666,
        rsi: 0x4444_5555_6666_7777,
        rdi: 0x5555_6666_7777_8888,
        rbp: 0x6666_7777_8888_9999,
        rax: 0x7777_8888_9999_aaaa,
        orig_rax: 0x8888_9999_aaaa_bbbb,
        rip: 0x9999_aaaa_bbbb_cccc,
        rsp: 0xaaaa_bbbb_cccc_dddd,
        cs: 0x23,
        ss: 0x2b,
        ds: 0x2b,
        es: 0x2b,
        eflags: 0x202,
        ..Default::default()
    };

    let compat = x86_user_regs_from_x64(regs);
    assert_eq!(core::mem::size_of::<snap::X86UserRegs>(), 68);
    assert_eq!(compat.ebx, 0x3333_4444);
    assert_eq!(compat.ecx, 0x4444_5555);
    assert_eq!(compat.edx, 0x5555_6666);
    assert_eq!(compat.esi, 0x6666_7777);
    assert_eq!(compat.edi, 0x7777_8888);
    assert_eq!(compat.ebp, 0x8888_9999);
    assert_eq!(compat.eax, 0x9999_aaaa);
    assert_eq!(compat.orig_eax, 0xaaaa_bbbb);
    assert_eq!(compat.eip, 0xbbbb_cccc);
    assert_eq!(compat.esp, 0xcccc_dddd);
    assert_eq!(compat.xcs, 0x23);
    assert_eq!(compat.xss, 0x2b);
    assert_eq!(compat.xds, 0x2b);
    assert_eq!(compat.xes, 0x2b);
}

#[test]
fn sched_setscheduler_accepts_sched_other_zero_priority() {
    const SCHED_OTHER: u64 = 0;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let param_addr = 0x4410_0000;

    process
        .map_anonymous(
            Some(param_addr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("param map failed: {err}"));
    write_guest_pod(&process, param_addr, &GuestSchedParam { sched_priority: 0 })
        .unwrap_or_else(|err| panic!("param write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::sched_setscheduler.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = SCHED_OTHER;
    guest.gpr[Gpr::Rdx.index()] = param_addr;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
}

#[test]
fn mlock_locks_guest_mapped_page() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let addr = 0x4420_0000;

    process
        .map_anonymous(
            Some(addr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mlock.nr();
    guest.gpr[Gpr::Rdi.index()] = addr;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
}

#[test]
fn mlock_rejects_unmapped_guest_page() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::mlock.nr();
    guest.gpr[Gpr::Rdi.index()] = 0x4430_0000;
    guest.gpr[Gpr::Rsi.index()] = 0x1000;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(ERRNO_ENOMEM)
    );
}

#[test]
fn membarrier_query_is_forwarded() {
    const MEMBARRIER_CMD_QUERY: u64 = 0;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::membarrier.nr();
    guest.gpr[Gpr::Rdi.index()] = MEMBARRIER_CMD_QUERY;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_ne!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(ERRNO_ENOSYS)
    );
}

#[test]
fn get_mempolicy_matches_host_syscall_result() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let mode_addr = 0x4440_0000;
    let mask_addr = mode_addr + 0x100;

    process
        .map_anonymous(
            Some(mode_addr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map failed: {err}"));
    process
        .write_memory(mode_addr, &(-1_i32).to_le_bytes())
        .unwrap_or_else(|err| panic!("mode write failed: {err}"));
    process
        .write_memory(mask_addr, &0xcccc_cccc_cccc_cccc_u64.to_le_bytes())
        .unwrap_or_else(|err| panic!("mask write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::get_mempolicy.nr();
    guest.gpr[Gpr::Rdi.index()] = mode_addr;
    guest.gpr[Gpr::Rsi.index()] = mask_addr;
    guest.gpr[Gpr::Rdx.index()] = 64;
    guest.gpr[Gpr::R10.index()] = 0;
    guest.gpr[Gpr::R8.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );

    let guest_result = decode_guest_result(guest.gpr[Gpr::Rax.index()]);
    match host_get_mempolicy_result(mode_addr, mask_addr, 64, 0, 0) {
        Err(ERRNO_ENOSYS) => {
            assert_eq!(guest_result, Ok(0));
            let mut mode = [0_u8; 4];
            let mut mask = [0_u8; 8];
            process.read_memory(mode_addr, &mut mode).unwrap();
            process.read_memory(mask_addr, &mut mask).unwrap();
            assert_eq!(i32::from_le_bytes(mode), 0);
            assert_eq!(u64::from_le_bytes(mask), 0);
        }
        host_result => assert_eq!(guest_result, host_result),
    }
}

#[test]
fn get_mempolicy_forwards_host_pointer_errors() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::get_mempolicy.nr();
    guest.gpr[Gpr::Rdi.index()] = 0x4450_0000;
    guest.gpr[Gpr::Rsi.index()] = 0;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let guest_result = decode_guest_result(guest.gpr[Gpr::Rax.index()]);
    match host_get_mempolicy_result(0x4450_0000, 0, 0, 0, 0) {
        Err(ERRNO_ENOSYS) => assert_eq!(guest_result, Err(ERRNO_EFAULT)),
        host_result => assert_eq!(guest_result, host_result),
    }
}

#[test]
fn rt_sigprocmask_ignores_sigkill_and_sigstop() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let set_ptr = 0x4400_2000;

    process
        .map_anonymous(
            Some(set_ptr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("set map failed: {err}"));
    let requested = (1_u64 << (crate::abi::SIGKILL - 1))
        | (1_u64 << (crate::abi::SIGSTOP - 1))
        | (1_u64 << (crate::abi::SIGCHLD - 1));
    process
        .write_memory(set_ptr, &requested.to_le_bytes())
        .unwrap_or_else(|err| panic!("set write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::rt_sigprocmask.nr();
    guest.gpr[Gpr::Rdi.index()] = SIG_SETMASK;
    guest.gpr[Gpr::Rsi.index()] = set_ptr;
    guest.gpr[Gpr::R10.index()] = GUEST_SIGSET_SIZE_X64 as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(thread.signal_mask(), 1_u64 << (crate::abi::SIGCHLD - 1));
}

#[test]
fn rt_sigprocmask_preserves_input_when_oldset_aliases_set() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let mask_ptr = 0x4400_3000;

    thread.set_signal_mask(1_u64 << (crate::abi::SIGCHLD - 1));
    process
        .map_anonymous(
            Some(mask_ptr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("mask map failed: {err}"));
    let requested = 1_u64 << (10 - 1);
    process
        .write_memory(mask_ptr, &requested.to_le_bytes())
        .unwrap_or_else(|err| panic!("mask write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::rt_sigprocmask.nr();
    guest.gpr[Gpr::Rdi.index()] = SIG_SETMASK;
    guest.gpr[Gpr::Rsi.index()] = mask_ptr;
    guest.gpr[Gpr::Rdx.index()] = mask_ptr;
    guest.gpr[Gpr::R10.index()] = GUEST_SIGSET_SIZE_X64 as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(thread.signal_mask(), requested);
    let old_mask = read_guest_pod::<u64>(&process, mask_ptr)
        .unwrap_or_else(|err| panic!("mask read failed: {err}"));
    assert_eq!(old_mask, 1_u64 << (crate::abi::SIGCHLD - 1));
}

#[test]
fn wait4_releases_a_child_even_without_a_status_pointer() {
    let process = LinuxProcess::new(GuestMode::X86_64);
    process.set_trace_shared(snap::install(None));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let child = std::process::Command::new("/bin/true")
        .spawn()
        .unwrap_or_else(|err| panic!("child spawn failed: {err}"));
    let pid = child.id();
    snap::register_process(&process, u64::from(pid));
    assert!(snap::has_process(&process, u64::from(pid)));
    assert_eq!(dispatcher.handle_wait4(pid as i32, 0, 0, 0), Ok(pid as i32));
    assert!(!snap::has_process(&process, u64::from(pid)));
}

#[test]
fn x86_waitid_writes_compat_siginfo_pid() {
    const P_PID: u64 = 1;
    const WEXITED: u64 = 4;
    const WNOHANG: u64 = 1;
    const WNOWAIT: u64 = 0x0100_0000;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    process.set_trace_shared(snap::install(None));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let info_ptr = 0x4400_4000;
    process
        .map_anonymous(
            Some(info_ptr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("siginfo map failed: {err}"));

    let child = std::process::Command::new("/bin/true")
        .spawn()
        .unwrap_or_else(|err| panic!("child spawn failed: {err}"));
    let child_pid = child.id();
    snap::register_process(&process, u64::from(child_pid));
    let mut observed_pid = 0;
    for _ in 0..100 {
        guest.gpr[Gpr::Rax.index()] = X86Sysno::waitid.nr();
        guest.gpr[Gpr::Rbx.index()] = P_PID;
        guest.gpr[Gpr::Rcx.index()] = u64::from(child_pid);
        guest.gpr[Gpr::Rdx.index()] = info_ptr;
        guest.gpr[Gpr::Rsi.index()] = WEXITED | WNOHANG | WNOWAIT;
        guest.gpr[Gpr::Rdi.index()] = 0;
        assert_eq!(
            dispatcher.dispatch_x86(&mut thread, &mut guest),
            LinuxSyscallOutcome::Continue
        );
        assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

        let info = read_guest_pod::<crate::abi::GuestX86SigInfo>(&process, info_ptr)
            .unwrap_or_else(|err| panic!("siginfo read failed: {err}"));
        observed_pid = info.payload[0];
        if observed_pid != 0 {
            break;
        }
        sleep(Duration::from_millis(1));
    }

    assert_eq!(observed_pid, child_pid);
    assert!(snap::has_process(&process, u64::from(child_pid)));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::waitid.nr();
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = WEXITED;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert!(!snap::has_process(&process, u64::from(child_pid)));
}

#[test]
fn pselect6_zero_timeout_is_supported() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let timeout_ptr = 0x4400_4000;

    process
        .map_anonymous(
            Some(timeout_ptr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("timeout map failed: {err}"));
    write_guest_pod(
        &process,
        timeout_ptr,
        &GuestTimespec {
            tv_sec: 0,
            tv_nsec: 0,
        },
    )
    .unwrap_or_else(|err| panic!("timeout write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::pselect6.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::R8.index()] = timeout_ptr;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));

    let timeout = read_guest_pod::<GuestTimespec>(&process, timeout_ptr)
        .unwrap_or_else(|err| panic!("timeout read failed: {err}"));
    assert_eq!(timeout.tv_sec, 0);
    assert_eq!(timeout.tv_nsec, 0);
}

#[test]
fn pselect6_rejects_wrong_sigset_size() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let arg_ptr = 0x4400_5000;
    let mask_ptr = 0x4400_6000;

    process
        .map_anonymous(
            Some(arg_ptr),
            0x2000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("arg map failed: {err}"));
    write_guest_pod(&process, mask_ptr, &0_u64)
        .unwrap_or_else(|err| panic!("mask write failed: {err}"));
    write_guest_pod(
        &process,
        arg_ptr,
        &GuestPselectSigmaskArg {
            sigmask_addr: mask_ptr,
            sigset_size: 4,
        },
    )
    .unwrap_or_else(|err| panic!("arg write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::pselect6.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::R9.index()] = arg_ptr;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EINVAL)
    );
}

#[test]
fn x86_pselect6_zero_timeout_uses_i386_layout() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let timeout_ptr = 0x4401_4000;

    process
        .map_anonymous(
            Some(timeout_ptr),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("timeout map failed: {err}"));
    write_guest_pod(
        &process,
        timeout_ptr,
        &GuestTimespec32 {
            tv_sec: 0,
            tv_nsec: 0,
        },
    )
    .unwrap_or_else(|err| panic!("timeout write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::pselect6.nr();
    guest.gpr[Gpr::Rbx.index()] = 0;
    guest.gpr[Gpr::Rdi.index()] = timeout_ptr;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));
}

#[test]
fn x86_pselect6_rejects_wrong_i386_sigset_size() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let arg_ptr = 0x4401_5000;
    let mask_ptr = 0x4401_6000;

    process
        .map_anonymous(
            Some(arg_ptr),
            0x2000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("arg map failed: {err}"));
    write_guest_pod(&process, mask_ptr, &0_u64)
        .unwrap_or_else(|err| panic!("mask write failed: {err}"));
    write_guest_pod(
        &process,
        arg_ptr,
        &GuestPselectSigmaskArg32 {
            sigmask_addr: mask_ptr as u32,
            sigset_size: 4,
        },
    )
    .unwrap_or_else(|err| panic!("arg write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::pselect6.nr();
    guest.gpr[Gpr::Rbx.index()] = 0;
    guest.gpr[Gpr::Rbp.index()] = arg_ptr;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        guest.gpr[Gpr::Rax.index()],
        (-abi::EINVAL as i32) as u32 as u64
    );
}

#[test]
fn exit_and_exit_group_produce_distinct_outcomes() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::exit.nr();
    guest.gpr[Gpr::Rdi.index()] = 11;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::ThreadExit(11)
    );

    guest.gpr[Gpr::Rax.index()] = X64Sysno::exit_group.nr();
    guest.gpr[Gpr::Rdi.index()] = 22;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::ProcessExit(22)
    );
}

#[test]
fn brk_returns_previous_break_on_failure() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    process
        .initialize_brk(0x804_a123)
        .unwrap_or_else(|err| panic!("initialize_brk failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let expected = process
        .brk_state()
        .unwrap_or_else(|| panic!("missing brk state"))
        .current;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::brk.nr();
    guest.gpr[Gpr::Rdi.index()] = u64::MAX;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], expected);
    assert_eq!(
        process
            .brk_state()
            .unwrap_or_else(|| panic!("missing brk state"))
            .current,
        expected
    );
    assert!(!dispatcher.take_cache_dirty());
}

#[test]
fn get_robust_list_reports_current_thread_state() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    thread.set_robust_list(Some(0x4455_0000), 24);

    let mut guest = GuestContext::default();
    let head_ptr = process
        .map_anonymous(
            Some(0x4580_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("head buffer map failed: {err}"));
    let len_ptr = process
        .map_anonymous(
            Some(0x4580_1000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("len buffer map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::get_robust_list.nr();
    guest.gpr[Gpr::Rdi.index()] = thread.identity().tid;
    guest.gpr[Gpr::Rsi.index()] = head_ptr;
    guest.gpr[Gpr::Rdx.index()] = len_ptr;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        read_guest_pod::<u64>(&process, head_ptr)
            .unwrap_or_else(|err| panic!("head read failed: {err}")),
        0x4455_0000
    );
    assert_eq!(
        read_guest_pod::<u64>(&process, len_ptr)
            .unwrap_or_else(|err| panic!("len read failed: {err}")),
        24
    );
}

#[test]
fn x86_set_robust_list_accepts_compat_head_size() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let head_addr = process
        .map_anonymous(
            Some(0x4600_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("head map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::set_robust_list.nr();
    guest.gpr[Gpr::Rbx.index()] = head_addr;
    guest.gpr[Gpr::Rcx.index()] = 12;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(thread.robust_list_head(), Some(head_addr));
    assert_eq!(thread.robust_list_len(), 12);

    let head_out = head_addr + 0x100;
    let len_out = head_addr + 0x104;
    guest.gpr[Gpr::Rax.index()] = X86Sysno::get_robust_list.nr();
    guest.gpr[Gpr::Rbx.index()] = 0;
    guest.gpr[Gpr::Rcx.index()] = head_out;
    guest.gpr[Gpr::Rdx.index()] = len_out;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        read_guest_pod::<u32>(&process, head_out).unwrap(),
        head_addr as u32
    );
    assert_eq!(read_guest_pod::<u32>(&process, len_out).unwrap(), 12);
}

#[test]
fn userfaultfd_matches_fex_disabled_semantics() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::userfaultfd.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], errno_result(ERRNO_ENOSYS));
}

#[test]
fn futex_wake_on_guest_word_succeeds_without_waiters() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_word = process
        .map_anonymous(
            Some(0x4510_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("guest word map failed: {err}"));

    write_guest_pod(&process, guest_word, &0_u32)
        .unwrap_or_else(|err| panic!("guest word write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::futex.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_word;
    guest.gpr[Gpr::Rsi.index()] = 1;
    guest.gpr[Gpr::Rdx.index()] = 1;
    guest.gpr[Gpr::R10.index()] = 0;
    guest.gpr[Gpr::R8.index()] = 0;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
}

#[test]
fn clone_syscall_returns_clone_request() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::clone.nr();
    guest.gpr[Gpr::Rdi.index()] =
        (LinuxCloneFlags::VM | LinuxCloneFlags::THREAD | LinuxCloneFlags::SETTLS).bits() | 17;
    guest.gpr[Gpr::Rsi.index()] = 0x7000_0000;
    guest.gpr[Gpr::Rdx.index()] = 0x7100_0000;
    guest.gpr[Gpr::R10.index()] = 0x7200_0000;
    guest.gpr[Gpr::R8.index()] = 0x7300_0000;
    guest.gpr[Gpr::Rcx.index()] = 0x401234;

    match dispatcher.dispatch_x86_64(&mut thread, &mut guest) {
        LinuxSyscallOutcome::CloneRequested(request) => {
            assert_eq!(request.source, LinuxCloneSource::Clone);
            assert_eq!(request.resume_rip, 0x401234);
            assert_eq!(request.exit_signal, 17);
            assert_eq!(request.child_stack, 0x7000_0000);
            assert_eq!(request.parent_tid, 0x7100_0000);
            assert_eq!(request.child_tid, 0x7200_0000);
            assert_eq!(request.tls, 0x7300_0000);
            assert!(request.flags.contains(LinuxCloneFlags::THREAD));
            assert!(request.flags.contains(LinuxCloneFlags::SETTLS));
        }
        other => panic!("unexpected syscall outcome: {other:?}"),
    }
}

#[test]
fn x86_clone_uses_i386_tls_and_child_tid_order() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X86Sysno::clone.nr();
    guest.gpr[Gpr::Rbx.index()] =
        (LinuxCloneFlags::VM | LinuxCloneFlags::THREAD | LinuxCloneFlags::SETTLS).bits() | 17;
    guest.gpr[Gpr::Rcx.index()] = 0x7000_0000;
    guest.gpr[Gpr::Rdx.index()] = 0x7100_0000;
    guest.gpr[Gpr::Rsi.index()] = 0x7300_0000;
    guest.gpr[Gpr::Rdi.index()] = 0x7200_0000;
    guest.rip = 0x401234;

    match dispatcher.dispatch_x86(&mut thread, &mut guest) {
        LinuxSyscallOutcome::CloneRequested(request) => {
            assert_eq!(request.source, LinuxCloneSource::Clone);
            assert_eq!(request.resume_rip, 0x401234);
            assert_eq!(request.exit_signal, 17);
            assert_eq!(request.child_stack, 0x7000_0000);
            assert_eq!(request.parent_tid, 0x7100_0000);
            assert_eq!(request.child_tid, 0x7200_0000);
            assert_eq!(request.tls, 0x7300_0000);
            assert!(request.flags.contains(LinuxCloneFlags::THREAD));
            assert!(request.flags.contains(LinuxCloneFlags::SETTLS));
        }
        other => panic!("unexpected syscall outcome: {other:?}"),
    }
}

#[test]
fn clone3_syscall_reads_guest_args_and_returns_clone_request() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let args_addr = process
        .map_anonymous(
            Some(0x4600_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("args map failed: {err}"));

    let args = GuestClone3Args {
        flags: (LinuxCloneFlags::VM
            | LinuxCloneFlags::THREAD
            | LinuxCloneFlags::CHILD_SETTID
            | LinuxCloneFlags::CHILD_CLEARTID)
            .bits(),
        pidfd: 0,
        child_tid: 0x4600_1000,
        parent_tid: 0x4600_2000,
        exit_signal: 0,
        stack: 0x8000_0000,
        stack_size: 0x4000,
        tls: 0x9000_0000,
        set_tid: 0,
        set_tid_size: 0,
        cgroup: 0,
    };
    write_guest_pod(&process, args_addr, &args)
        .unwrap_or_else(|err| panic!("args write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::clone3.nr();
    guest.gpr[Gpr::Rdi.index()] = args_addr;
    guest.gpr[Gpr::Rsi.index()] = size_of::<GuestClone3Args>() as u64;
    guest.gpr[Gpr::Rcx.index()] = 0x402345;

    match dispatcher.dispatch_x86_64(&mut thread, &mut guest) {
        LinuxSyscallOutcome::CloneRequested(request) => {
            assert_eq!(request.source, LinuxCloneSource::Clone3);
            assert_eq!(request.resume_rip, 0x402345);
            assert_eq!(request.child_stack, 0x8000_0000);
            assert_eq!(request.stack_size, 0x4000);
            assert_eq!(request.child_tid, 0x4600_1000);
            assert_eq!(request.parent_tid, 0x4600_2000);
            assert!(request.flags.contains(LinuxCloneFlags::CHILD_SETTID));
            assert!(request.flags.contains(LinuxCloneFlags::CHILD_CLEARTID));
        }
        other => panic!("unexpected syscall outcome: {other:?}"),
    }
}

#[test]
fn fcntl_setfd_and_dupfd_cloexec_work() {
    let host_path = temp_path("fcntl-setfd.bin");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&host_path)
        .unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let initial_fd_flags = hostcalls::fcntl(fd, X64_F_GETFD, 0)
        .unwrap_or_else(|err| panic!("host F_GETFD failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_GETFD as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], initial_fd_flags as u64);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_SETFD as u64;
    guest.gpr[Gpr::Rdx.index()] = X64_FD_CLOEXEC as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        hostcalls::fcntl(fd, X64_F_GETFD, 0)
            .unwrap_or_else(|err| panic!("host F_GETFD failed: {err}")),
        X64_FD_CLOEXEC
    );

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_DUPFD_CLOEXEC as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let dup_fd = guest.gpr[Gpr::Rax.index()] as i32;
    assert!(dup_fd >= 0);
    assert_eq!(
        hostcalls::fcntl(dup_fd, X64_F_GETFD, 0)
            .unwrap_or_else(|err| panic!("dup F_GETFD failed: {err}")),
        X64_FD_CLOEXEC
    );

    hostcalls::close(dup_fd).unwrap_or_else(|err| panic!("dup close failed: {err}"));
    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn fcntl_record_lock_commands_passthrough_pointer_args() {
    const F_GETLK: u64 = 5;
    const F_SETLK: u64 = 6;
    const F_WRLCK: i16 = 1;
    const F_UNLCK: i16 = 2;
    const SEEK_SET: i16 = 0;
    const FLOCK64_ADDR: u64 = 0x1_1200_0000;

    let host_path = temp_path("fcntl-lock.bin");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&host_path)
        .unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    process
        .map_anonymous(
            Some(FLOCK64_ADDR),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("flock map failed: {err}"));

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let mut flock = [0_u8; 32];
    flock[0..2].copy_from_slice(&F_WRLCK.to_le_bytes());
    flock[2..4].copy_from_slice(&SEEK_SET.to_le_bytes());
    flock[8..16].copy_from_slice(&0_i64.to_le_bytes());
    flock[16..24].copy_from_slice(&1_i64.to_le_bytes());
    process
        .write_memory(FLOCK64_ADDR, &flock)
        .unwrap_or_else(|err| panic!("flock write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = F_SETLK;
    guest.gpr[Gpr::Rdx.index()] = FLOCK64_ADDR;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = F_GETLK;
    guest.gpr[Gpr::Rdx.index()] = FLOCK64_ADDR;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let mut updated = [0_u8; 32];
    process
        .read_memory(FLOCK64_ADDR, &mut updated)
        .unwrap_or_else(|err| panic!("flock read failed: {err:?}"));
    assert_eq!(i16::from_le_bytes([updated[0], updated[1]]), F_UNLCK);

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn fcntl_getfl_and_setfl_round_trip_nonblock() {
    let (left, right) =
        UnixStream::pair().unwrap_or_else(|err| panic!("socket pair failed: {err}"));
    let fd = left.into_raw_fd();
    let peer_fd = right.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_GETFL as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let initial_flags = guest.gpr[Gpr::Rax.index()] as i32;
    assert_eq!(initial_flags & X64_O_NONBLOCK, 0);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_SETFL as u64;
    guest.gpr[Gpr::Rdx.index()] = (initial_flags | X64_O_NONBLOCK) as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_GETFL as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_ne!(guest.gpr[Gpr::Rax.index()] as i32 & X64_O_NONBLOCK, 0);
    assert_ne!(
        hostcalls::fcntl(fd, X64_F_GETFL, 0)
            .unwrap_or_else(|err| panic!("host F_GETFL failed: {err}"))
            & X64_O_NONBLOCK,
        0
    );

    hostcalls::close(peer_fd).unwrap_or_else(|err| panic!("peer close failed: {err}"));
    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
}

#[test]
fn fcntl_record_locks_round_trip_guest_flock() {
    const F_WRLCK: i16 = 1;
    const F_UNLCK: i16 = 2;

    let host_path = temp_path("fcntl-lock.bin");
    let file = fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&host_path)
        .unwrap_or_else(|err| panic!("open failed: {err}"));
    let fd = file.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_lock = 0x4108_7000;
    map_bytes(&process, guest_lock, &[0_u8; size_of::<GuestFlock64>()]);

    let write_lock = GuestFlock64 {
        l_type: F_WRLCK,
        l_whence: libc::SEEK_SET as i16,
        l_start: 0,
        l_len: 1,
        l_pid: 0,
        _pad: 0,
    };
    write_guest_pod(&process, guest_lock, &write_lock)
        .unwrap_or_else(|err| panic!("lock write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_SETLK as u64;
    guest.gpr[Gpr::Rdx.index()] = guest_lock;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    write_guest_pod(&process, guest_lock, &write_lock)
        .unwrap_or_else(|err| panic!("lock rewrite failed: {err}"));
    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_GETLK as u64;
    guest.gpr[Gpr::Rdx.index()] = guest_lock;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    let returned = read_guest_pod::<GuestFlock64>(&process, guest_lock)
        .unwrap_or_else(|err| panic!("lock read failed: {err}"));
    assert_eq!(returned.l_type, F_UNLCK);

    let unlock = GuestFlock64 {
        l_type: F_UNLCK,
        ..write_lock
    };
    write_guest_pod(&process, guest_lock, &unlock)
        .unwrap_or_else(|err| panic!("unlock write failed: {err}"));
    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_SETLK as u64;
    guest.gpr[Gpr::Rdx.index()] = guest_lock;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&host_path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn fcntl_memfd_seals_round_trip() {
    const MFD_ALLOW_SEALING: u64 = 0x0002;
    const F_SEAL_WRITE: u64 = 0x0008;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    let guest_name = 0x4108_8000;
    map_bytes(&process, guest_name, b"seal-test\0");

    guest.gpr[Gpr::Rax.index()] = X64Sysno::memfd_create.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_name;
    guest.gpr[Gpr::Rsi.index()] = MFD_ALLOW_SEALING;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let fd = guest.gpr[Gpr::Rax.index()] as i32;
    assert!(fd >= 0);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_GET_SEALS as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_ADD_SEALS as u64;
    guest.gpr[Gpr::Rdx.index()] = F_SEAL_WRITE;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = X64_F_GET_SEALS as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], F_SEAL_WRITE);

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
}

#[test]
fn socketpair_writes_guest_fd_array() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_pair = process
        .map_anonymous(
            Some(0x4108_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("pair map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::socketpair.nr();
    guest.gpr[Gpr::Rdi.index()] = AF_UNIX as u64;
    guest.gpr[Gpr::Rsi.index()] = SOCK_STREAM as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::R10.index()] = guest_pair;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let [left_fd, right_fd] = read_guest_i32_pair(&process, guest_pair);
    assert!(left_fd >= 0 && right_fd >= 0);

    hostcalls::write(left_fd, b"pair").unwrap_or_else(|err| panic!("pair write failed: {err}"));
    let mut received = [0_u8; 4];
    let count = hostcalls::read(right_fd, &mut received)
        .unwrap_or_else(|err| panic!("pair read failed: {err}"));
    assert_eq!(count, received.len());
    assert_eq!(&received, b"pair");

    hostcalls::close(left_fd).unwrap_or_else(|err| panic!("left close failed: {err}"));
    hostcalls::close(right_fd).unwrap_or_else(|err| panic!("right close failed: {err}"));
}

#[test]
fn x86_socketcall_socketpair_writes_guest_fd_array() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_page = 0x4108_0000;
    let guest_args = guest_page + 0x800;
    let guest_pair = guest_page + 0x880;
    process
        .map_anonymous(
            Some(guest_page),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("socketcall args map failed: {err}"));

    let mut args = [0_u8; 16];
    args[0..4].copy_from_slice(&(AF_UNIX as u32).to_le_bytes());
    args[4..8].copy_from_slice(&(SOCK_STREAM as u32).to_le_bytes());
    args[8..12].copy_from_slice(&0_u32.to_le_bytes());
    args[12..16].copy_from_slice(&(guest_pair as u32).to_le_bytes());
    process
        .write_memory(guest_args, &args)
        .unwrap_or_else(|err| panic!("socketcall args write failed: {err:?}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::socketcall.nr();
    guest.gpr[Gpr::Rbx.index()] = 8;
    guest.gpr[Gpr::Rcx.index()] = guest_args;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let [left_fd, right_fd] = read_guest_i32_pair(&process, guest_pair);
    assert!(left_fd >= 0 && right_fd >= 0);

    hostcalls::write(left_fd, b"pair").unwrap_or_else(|err| panic!("pair write failed: {err}"));
    let mut received = [0_u8; 4];
    let count = hostcalls::read(right_fd, &mut received)
        .unwrap_or_else(|err| panic!("pair read failed: {err}"));
    assert_eq!(count, received.len());
    assert_eq!(&received, b"pair");

    hostcalls::close(left_fd).unwrap_or_else(|err| panic!("left close failed: {err}"));
    hostcalls::close(right_fd).unwrap_or_else(|err| panic!("right close failed: {err}"));
}

#[test]
fn x86_socketcall_sendmsg_uses_i386_msghdr_layout() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_page = 0x4109_0000;
    let guest_args = guest_page + 0x100;
    let guest_msg = guest_page + 0x200;
    let guest_iov = guest_page + 0x240;
    let guest_payload = guest_page + 0x300;

    process
        .map_anonymous(
            Some(guest_page),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("sendmsg page map failed: {err}"));
    process
        .write_memory(guest_payload, b"steam")
        .unwrap_or_else(|err| panic!("payload write failed: {err:?}"));
    write_guest_pod(
        &process,
        guest_iov,
        &GuestIovec32 {
            iov_base: guest_payload as u32,
            iov_len: 5,
        },
    )
    .unwrap_or_else(|err| panic!("iov write failed: {err}"));
    write_guest_pod(
        &process,
        guest_msg,
        &GuestMsgHdr32 {
            msg_iov: guest_iov as u32,
            msg_iovlen: 1,
            ..GuestMsgHdr32::default()
        },
    )
    .unwrap_or_else(|err| panic!("msghdr write failed: {err}"));

    let mut sv = [0_i32; 2];
    hostcalls::socketpair(AF_UNIX, SOCK_STREAM, 0, &mut sv)
        .unwrap_or_else(|err| panic!("socketpair failed: {err}"));
    let mut args = [0_u8; 12];
    args[0..4].copy_from_slice(&(sv[0] as u32).to_le_bytes());
    args[4..8].copy_from_slice(&(guest_msg as u32).to_le_bytes());
    args[8..12].copy_from_slice(&0_u32.to_le_bytes());
    process
        .write_memory(guest_args, &args)
        .unwrap_or_else(|err| panic!("socketcall args write failed: {err:?}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::socketcall.nr();
    guest.gpr[Gpr::Rbx.index()] = 16;
    guest.gpr[Gpr::Rcx.index()] = guest_args;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 5);

    let mut received = [0_u8; 5];
    let count = hostcalls::read(sv[1], &mut received)
        .unwrap_or_else(|err| panic!("pair read failed: {err}"));
    assert_eq!(count, received.len());
    assert_eq!(&received, b"steam");

    hostcalls::close(sv[0]).unwrap_or_else(|err| panic!("left close failed: {err}"));
    hostcalls::close(sv[1]).unwrap_or_else(|err| panic!("right close failed: {err}"));
}

#[test]
fn x86_socketcall_sendmsg_translates_i386_control_messages() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_page = 0x410a_0000;
    let guest_args = guest_page + 0x100;
    let guest_msg = guest_page + 0x200;
    let guest_iov = guest_page + 0x240;
    let guest_control = guest_page + 0x280;
    let guest_payload = guest_page + 0x300;

    process
        .map_anonymous(
            Some(guest_page),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("sendmsg page map failed: {err}"));
    process
        .write_memory(guest_payload, b"x")
        .unwrap_or_else(|err| panic!("payload write failed: {err:?}"));

    let passed_fd = fs::File::open("/dev/null")
        .unwrap_or_else(|err| panic!("open /dev/null failed: {err}"))
        .into_raw_fd();
    let mut control = [0_u8; 16];
    control[0..4].copy_from_slice(&16_u32.to_ne_bytes());
    control[4..8].copy_from_slice(&SOL_SOCKET.to_ne_bytes());
    control[8..12].copy_from_slice(&SCM_RIGHTS.to_ne_bytes());
    control[12..16].copy_from_slice(&passed_fd.to_ne_bytes());
    process
        .write_memory(guest_control, &control)
        .unwrap_or_else(|err| panic!("control write failed: {err:?}"));

    write_guest_pod(
        &process,
        guest_iov,
        &GuestIovec32 {
            iov_base: guest_payload as u32,
            iov_len: 1,
        },
    )
    .unwrap_or_else(|err| panic!("iov write failed: {err}"));
    write_guest_pod(
        &process,
        guest_msg,
        &GuestMsgHdr32 {
            msg_iov: guest_iov as u32,
            msg_iovlen: 1,
            msg_control: guest_control as u32,
            msg_controllen: control.len() as u32,
            ..GuestMsgHdr32::default()
        },
    )
    .unwrap_or_else(|err| panic!("msghdr write failed: {err}"));

    let mut sv = [0_i32; 2];
    hostcalls::socketpair(AF_UNIX, SOCK_STREAM, 0, &mut sv)
        .unwrap_or_else(|err| panic!("socketpair failed: {err}"));
    let mut args = [0_u8; 12];
    args[0..4].copy_from_slice(&(sv[0] as u32).to_le_bytes());
    args[4..8].copy_from_slice(&(guest_msg as u32).to_le_bytes());
    args[8..12].copy_from_slice(&0_u32.to_le_bytes());
    process
        .write_memory(guest_args, &args)
        .unwrap_or_else(|err| panic!("socketcall args write failed: {err:?}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::socketcall.nr();
    guest.gpr[Gpr::Rbx.index()] = 16;
    guest.gpr[Gpr::Rcx.index()] = guest_args;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 1);

    let mut received_byte = [0_u8; 1];
    let mut host_iov = libc::iovec {
        iov_base: received_byte.as_mut_ptr().cast(),
        iov_len: received_byte.len(),
    };
    let mut host_control = [0_u8; 64];
    let mut host_msg = libc::msghdr {
        msg_name: core::ptr::null_mut(),
        msg_namelen: 0,
        msg_iov: &mut host_iov,
        msg_iovlen: 1,
        msg_control: host_control.as_mut_ptr().cast(),
        msg_controllen: host_control.len(),
        msg_flags: 0,
    };
    let received = hostcalls::recvmsg(sv[1], &mut host_msg, 0)
        .unwrap_or_else(|err| panic!("recvmsg failed: {err}"));
    assert_eq!(received, 1);
    assert_eq!(&received_byte, b"x");

    let cmsg_len = usize::from_ne_bytes(host_control[0..size_of::<usize>()].try_into().unwrap());
    let cmsg_level = i32::from_ne_bytes(host_control[8..12].try_into().unwrap());
    let cmsg_type = i32::from_ne_bytes(host_control[12..16].try_into().unwrap());
    let received_fd = i32::from_ne_bytes(host_control[16..20].try_into().unwrap());
    assert_eq!(cmsg_len, 20);
    assert_eq!(cmsg_level, SOL_SOCKET);
    assert_eq!(cmsg_type, SCM_RIGHTS);
    assert!(received_fd >= 0);

    hostcalls::close(received_fd).unwrap_or_else(|err| panic!("received fd close failed: {err}"));
    hostcalls::close(passed_fd).unwrap_or_else(|err| panic!("passed fd close failed: {err}"));
    hostcalls::close(sv[0]).unwrap_or_else(|err| panic!("left close failed: {err}"));
    hostcalls::close(sv[1]).unwrap_or_else(|err| panic!("right close failed: {err}"));
}

#[test]
fn x86_socketcall_recvmsg_translates_i386_control_messages() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_page = 0x410b_0000;
    let guest_args = guest_page + 0x100;
    let guest_msg = guest_page + 0x200;
    let guest_iov = guest_page + 0x240;
    let guest_control = guest_page + 0x280;
    let guest_payload = guest_page + 0x300;

    process
        .map_anonymous(
            Some(guest_page),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("recvmsg page map failed: {err}"));
    write_guest_pod(
        &process,
        guest_iov,
        &GuestIovec32 {
            iov_base: guest_payload as u32,
            iov_len: 1,
        },
    )
    .unwrap_or_else(|err| panic!("iov write failed: {err}"));
    write_guest_pod(
        &process,
        guest_msg,
        &GuestMsgHdr32 {
            msg_iov: guest_iov as u32,
            msg_iovlen: 1,
            msg_control: guest_control as u32,
            msg_controllen: 16,
            ..GuestMsgHdr32::default()
        },
    )
    .unwrap_or_else(|err| panic!("msghdr write failed: {err}"));

    let mut sv = [0_i32; 2];
    hostcalls::socketpair(AF_UNIX, SOCK_STREAM, 0, &mut sv)
        .unwrap_or_else(|err| panic!("socketpair failed: {err}"));
    let passed_fd = fs::File::open("/dev/null")
        .unwrap_or_else(|err| panic!("open /dev/null failed: {err}"))
        .into_raw_fd();
    let mut send_byte = [b'y'];
    let mut host_iov = libc::iovec {
        iov_base: send_byte.as_mut_ptr().cast(),
        iov_len: 1,
    };
    let mut host_control = [0_u8; 24];
    host_control[0..size_of::<usize>()].copy_from_slice(&20_usize.to_ne_bytes());
    host_control[8..12].copy_from_slice(&SOL_SOCKET.to_ne_bytes());
    host_control[12..16].copy_from_slice(&SCM_RIGHTS.to_ne_bytes());
    host_control[16..20].copy_from_slice(&passed_fd.to_ne_bytes());
    let host_msg = libc::msghdr {
        msg_name: core::ptr::null_mut(),
        msg_namelen: 0,
        msg_iov: &mut host_iov,
        msg_iovlen: 1,
        msg_control: host_control.as_mut_ptr().cast(),
        msg_controllen: host_control.len(),
        msg_flags: 0,
    };
    assert_eq!(
        hostcalls::sendmsg(sv[0], &host_msg, 0)
            .unwrap_or_else(|err| panic!("host sendmsg failed: {err}")),
        1
    );

    let mut args = [0_u8; 12];
    args[0..4].copy_from_slice(&(sv[1] as u32).to_le_bytes());
    args[4..8].copy_from_slice(&(guest_msg as u32).to_le_bytes());
    args[8..12].copy_from_slice(&0_u32.to_le_bytes());
    process
        .write_memory(guest_args, &args)
        .unwrap_or_else(|err| panic!("socketcall args write failed: {err:?}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::socketcall.nr();
    guest.gpr[Gpr::Rbx.index()] = 17;
    guest.gpr[Gpr::Rcx.index()] = guest_args;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 1);

    let mut payload = [0_u8; 1];
    process
        .read_memory(guest_payload, &mut payload)
        .unwrap_or_else(|err| panic!("payload read failed: {err:?}"));
    assert_eq!(&payload, b"y");

    let guest_msg_after = read_guest_pod::<GuestMsgHdr32>(&process, guest_msg)
        .unwrap_or_else(|err| panic!("msghdr read failed: {err}"));
    assert_eq!(guest_msg_after.msg_controllen, 16);
    assert_eq!(guest_msg_after.msg_flags & 0x8, 0);

    let mut guest_control_bytes = [0_u8; 16];
    process
        .read_memory(guest_control, &mut guest_control_bytes)
        .unwrap_or_else(|err| panic!("control read failed: {err:?}"));
    assert_eq!(
        u32::from_ne_bytes(guest_control_bytes[0..4].try_into().unwrap()),
        16
    );
    assert_eq!(
        i32::from_ne_bytes(guest_control_bytes[4..8].try_into().unwrap()),
        SOL_SOCKET
    );
    assert_eq!(
        i32::from_ne_bytes(guest_control_bytes[8..12].try_into().unwrap()),
        SCM_RIGHTS
    );
    let received_fd = i32::from_ne_bytes(guest_control_bytes[12..16].try_into().unwrap());
    assert!(received_fd >= 0);

    hostcalls::close(received_fd).unwrap_or_else(|err| panic!("received fd close failed: {err}"));
    hostcalls::close(passed_fd).unwrap_or_else(|err| panic!("passed fd close failed: {err}"));
    hostcalls::close(sv[0]).unwrap_or_else(|err| panic!("left close failed: {err}"));
    hostcalls::close(sv[1]).unwrap_or_else(|err| panic!("right close failed: {err}"));
}

#[test]
fn x86_futex_wait_reads_i386_timeout_layout() {
    const ERRNO_EAGAIN_X86: u64 = (-11_i32) as u32 as u64;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_page = 0x410a_0000;
    let futex_addr = guest_page + 0x100;
    let timeout_addr = guest_page + 0x1000 - size_of::<GuestTimespec32>() as u64;

    process
        .map_anonymous(
            Some(guest_page),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("futex page map failed: {err}"));
    process
        .write_memory(futex_addr, &1_u32.to_ne_bytes())
        .unwrap_or_else(|err| panic!("futex word write failed: {err:?}"));
    write_guest_pod(
        &process,
        timeout_addr,
        &GuestTimespec32 {
            tv_sec: 0,
            tv_nsec: 1,
        },
    )
    .unwrap_or_else(|err| panic!("timeout write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::futex.nr();
    guest.gpr[Gpr::Rbx.index()] = futex_addr;
    guest.gpr[Gpr::Rcx.index()] = FUTEX_WAIT as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = timeout_addr;
    guest.gpr[Gpr::Rdi.index()] = 0;
    guest.gpr[Gpr::Rbp.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], ERRNO_EAGAIN_X86);
}

#[test]
fn x86_futex_lock_pi_ignores_unused_uaddr2() {
    const FUTEX_PRIVATE_FLAG: u64 = 0x80;
    const FUTEX_UNLOCK_PI: u64 = 7;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let futex_addr = process
        .map_anonymous(
            Some(0x410b_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("futex page map failed: {err}"));
    write_guest_pod(&process, futex_addr, &0_u32)
        .unwrap_or_else(|err| panic!("futex word write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::futex.nr();
    guest.gpr[Gpr::Rbx.index()] = futex_addr;
    guest.gpr[Gpr::Rcx.index()] = FUTEX_LOCK_PI as u64 | FUTEX_PRIVATE_FLAG;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0;
    guest.gpr[Gpr::Rdi.index()] = 0xffff_f000;
    guest.gpr[Gpr::Rbp.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    guest.gpr[Gpr::Rax.index()] = X86Sysno::futex.nr();
    guest.gpr[Gpr::Rbx.index()] = futex_addr;
    guest.gpr[Gpr::Rcx.index()] = FUTEX_UNLOCK_PI | FUTEX_PRIVATE_FLAG;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::Rsi.index()] = 0;
    guest.gpr[Gpr::Rdi.index()] = 0xffff_f000;
    guest.gpr[Gpr::Rbp.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
}

#[test]
fn sendto_and_recvfrom_round_trip_over_socketpair() {
    let guest_pair = 0x4108_1000;
    let guest_send = 0x4108_2000;
    let guest_recv = 0x4108_3000;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    process
        .map_anonymous(
            Some(guest_pair),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("pair map failed: {err}"));
    map_bytes(&process, guest_send, b"pong");
    process
        .map_anonymous(
            Some(guest_recv),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("recv map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::socketpair.nr();
    guest.gpr[Gpr::Rdi.index()] = AF_UNIX as u64;
    guest.gpr[Gpr::Rsi.index()] = SOCK_STREAM as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::R10.index()] = guest_pair;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    let [left_fd, right_fd] = read_guest_i32_pair(&process, guest_pair);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::sendto.nr();
    guest.gpr[Gpr::Rdi.index()] = left_fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_send;
    guest.gpr[Gpr::Rdx.index()] = 4;
    guest.gpr[Gpr::R10.index()] = 0;
    guest.gpr[Gpr::R8.index()] = 0;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 4);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::recvfrom.nr();
    guest.gpr[Gpr::Rdi.index()] = right_fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_recv;
    guest.gpr[Gpr::Rdx.index()] = 4;
    guest.gpr[Gpr::R10.index()] = 0;
    guest.gpr[Gpr::R8.index()] = 0;
    guest.gpr[Gpr::R9.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 4);

    let mut received = [0_u8; 4];
    process
        .read_memory(guest_recv, &mut received)
        .unwrap_or_else(|err| panic!("recv read failed: {err:?}"));
    assert_eq!(&received, b"pong");

    hostcalls::close(left_fd).unwrap_or_else(|err| panic!("left close failed: {err}"));
    hostcalls::close(right_fd).unwrap_or_else(|err| panic!("right close failed: {err}"));
}

#[test]
fn getsockname_reports_bound_unix_path() {
    let socket_path = temp_path("getsockname.sock");
    let guest_sockaddr = 0x4108_2000;
    let guest_out = 0x4108_3000;
    let guest_len = 0x4108_4000;
    let sockaddr = unix_sockaddr_bytes(&socket_path);

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    map_bytes(&process, guest_sockaddr, &sockaddr);
    process
        .map_anonymous(
            Some(guest_out),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("out map failed: {err}"));
    map_bytes(&process, guest_len, &(sockaddr.len() as u32).to_le_bytes());

    guest.gpr[Gpr::Rax.index()] = X64Sysno::socket.nr();
    guest.gpr[Gpr::Rdi.index()] = AF_UNIX as u64;
    guest.gpr[Gpr::Rsi.index()] = SOCK_STREAM as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let fd = guest.gpr[Gpr::Rax.index()] as i32;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::bind.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_sockaddr;
    guest.gpr[Gpr::Rdx.index()] = sockaddr.len() as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::getsockname.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_out;
    guest.gpr[Gpr::Rdx.index()] = guest_len;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let returned_len = read_guest_u32(&process, guest_len) as usize;
    let mut returned = vec![0_u8; returned_len];
    process
        .read_memory(guest_out, &mut returned)
        .unwrap_or_else(|err| panic!("getsockname read failed: {err:?}"));
    assert_eq!(&returned[..2], &(AF_UNIX as u16).to_le_bytes());
    assert_eq!(
        &returned[2..2 + socket_path.as_os_str().as_encoded_bytes().len()],
        socket_path.as_os_str().as_encoded_bytes()
    );

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&socket_path).unwrap_or_else(|err| panic!("socket cleanup failed: {err}"));
}

#[test]
fn accept4_accepts_unix_connection_and_sets_cloexec() {
    let socket_path = temp_path("accept4.sock");
    let guest_sockaddr = 0x4108_5000;
    let sockaddr = unix_sockaddr_bytes(&socket_path);

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    map_bytes(&process, guest_sockaddr, &sockaddr);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::socket.nr();
    guest.gpr[Gpr::Rdi.index()] = AF_UNIX as u64;
    guest.gpr[Gpr::Rsi.index()] = SOCK_STREAM as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let listen_fd = guest.gpr[Gpr::Rax.index()] as i32;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::bind.nr();
    guest.gpr[Gpr::Rdi.index()] = listen_fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_sockaddr;
    guest.gpr[Gpr::Rdx.index()] = sockaddr.len() as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    guest.gpr[Gpr::Rax.index()] = X64Sysno::listen.nr();
    guest.gpr[Gpr::Rdi.index()] = listen_fd as u64;
    guest.gpr[Gpr::Rsi.index()] = 4;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let mut peer =
        UnixStream::connect(&socket_path).unwrap_or_else(|err| panic!("connect failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::accept4.nr();
    guest.gpr[Gpr::Rdi.index()] = listen_fd as u64;
    guest.gpr[Gpr::Rsi.index()] = 0;
    guest.gpr[Gpr::Rdx.index()] = 0;
    guest.gpr[Gpr::R10.index()] = SOCK_CLOEXEC as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let accepted_fd = guest.gpr[Gpr::Rax.index()] as i32;
    assert!(accepted_fd >= 0);
    assert_eq!(
        hostcalls::fcntl(accepted_fd, X64_F_GETFD, 0)
            .unwrap_or_else(|err| panic!("accepted F_GETFD failed: {err}")),
        X64_FD_CLOEXEC
    );

    peer.write_all(b"sock")
        .unwrap_or_else(|err| panic!("peer write failed: {err}"));
    let mut from_peer = [0_u8; 4];
    let count = hostcalls::read(accepted_fd, &mut from_peer)
        .unwrap_or_else(|err| panic!("accepted read failed: {err}"));
    assert_eq!(count, from_peer.len());
    assert_eq!(&from_peer, b"sock");

    hostcalls::write(accepted_fd, b"ack")
        .unwrap_or_else(|err| panic!("accepted write failed: {err}"));
    let mut ack = [0_u8; 3];
    peer.read_exact(&mut ack)
        .unwrap_or_else(|err| panic!("peer read failed: {err}"));
    assert_eq!(&ack, b"ack");

    hostcalls::close(accepted_fd).unwrap_or_else(|err| panic!("accepted close failed: {err}"));
    hostcalls::close(listen_fd).unwrap_or_else(|err| panic!("listen close failed: {err}"));
    fs::remove_file(&socket_path).unwrap_or_else(|err| panic!("socket cleanup failed: {err}"));
}

#[test]
fn accept_negative_addrlen_returns_einval() {
    let socket_path = temp_path("accept-negative-len.sock");
    let listener =
        UnixListener::bind(&socket_path).unwrap_or_else(|err| panic!("bind failed: {err}"));
    let listen_fd = listener.into_raw_fd();
    let _peer =
        UnixStream::connect(&socket_path).unwrap_or_else(|err| panic!("connect failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_sockaddr = process
        .map_anonymous(
            Some(0x4108_6000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("sockaddr map failed: {err}"));
    let guest_len = process
        .map_anonymous(
            Some(0x4108_7000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("len map failed: {err}"));
    write_guest_pod(&process, guest_len, &-1_i32)
        .unwrap_or_else(|err| panic!("len write failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::accept.nr();
    guest.gpr[Gpr::Rdi.index()] = listen_fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_sockaddr;
    guest.gpr[Gpr::Rdx.index()] = guest_len;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(abi::EINVAL)
    );

    hostcalls::close(listen_fd).unwrap_or_else(|err| panic!("listen close failed: {err}"));
    fs::remove_file(&socket_path).unwrap_or_else(|err| panic!("socket cleanup failed: {err}"));
}

#[test]
fn connect_and_getpeername_work_for_unix_listener() {
    let socket_path = temp_path("connect.sock");
    let listener = UnixListener::bind(&socket_path)
        .unwrap_or_else(|err| panic!("listener bind failed: {err}"));
    let guest_sockaddr = 0x4108_7000;
    let guest_out = 0x4108_8000;
    let guest_len = 0x4108_9000;
    let sockaddr = unix_sockaddr_bytes(&socket_path);

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    map_bytes(&process, guest_sockaddr, &sockaddr);
    process
        .map_anonymous(
            Some(guest_out),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("out map failed: {err}"));
    map_bytes(&process, guest_len, &(sockaddr.len() as u32).to_le_bytes());

    guest.gpr[Gpr::Rax.index()] = X64Sysno::socket.nr();
    guest.gpr[Gpr::Rdi.index()] = AF_UNIX as u64;
    guest.gpr[Gpr::Rsi.index()] = SOCK_STREAM as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let fd = guest.gpr[Gpr::Rax.index()] as i32;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::connect.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_sockaddr;
    guest.gpr[Gpr::Rdx.index()] = sockaddr.len() as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let (mut accepted, _) = listener
        .accept()
        .unwrap_or_else(|err| panic!("listener accept failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::getpeername.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_out;
    guest.gpr[Gpr::Rdx.index()] = guest_len;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let returned_len = read_guest_u32(&process, guest_len) as usize;
    let mut returned = vec![0_u8; returned_len];
    process
        .read_memory(guest_out, &mut returned)
        .unwrap_or_else(|err| panic!("getpeername read failed: {err:?}"));
    assert_eq!(&returned[..2], &(AF_UNIX as u16).to_le_bytes());
    assert_eq!(
        &returned[2..2 + socket_path.as_os_str().as_encoded_bytes().len()],
        socket_path.as_os_str().as_encoded_bytes()
    );

    accepted
        .write_all(b"peer")
        .unwrap_or_else(|err| panic!("accepted write failed: {err}"));
    let mut from_peer = [0_u8; 4];
    let count = hostcalls::read(fd, &mut from_peer)
        .unwrap_or_else(|err| panic!("guest read failed: {err}"));
    assert_eq!(count, from_peer.len());
    assert_eq!(&from_peer, b"peer");

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
    fs::remove_file(&socket_path).unwrap_or_else(|err| panic!("socket cleanup failed: {err}"));
}

#[test]
fn getsockopt_and_setsockopt_round_trip_socket_options() {
    let guest_value = 0x4108_A000;
    let guest_len = 0x4108_B000;

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    map_bytes(&process, guest_value, &1_i32.to_le_bytes());
    map_bytes(
        &process,
        guest_len,
        &(core::mem::size_of::<i32>() as u32).to_le_bytes(),
    );

    guest.gpr[Gpr::Rax.index()] = X64Sysno::socket.nr();
    guest.gpr[Gpr::Rdi.index()] = AF_INET as u64;
    guest.gpr[Gpr::Rsi.index()] = SOCK_STREAM as u64;
    guest.gpr[Gpr::Rdx.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let fd = guest.gpr[Gpr::Rax.index()] as i32;

    guest.gpr[Gpr::Rax.index()] = X64Sysno::setsockopt.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = SOL_SOCKET as u64;
    guest.gpr[Gpr::Rdx.index()] = SO_REUSEADDR as u64;
    guest.gpr[Gpr::R10.index()] = guest_value;
    guest.gpr[Gpr::R8.index()] = core::mem::size_of::<i32>() as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let mut host_value = 0_i32;
    let mut host_len = core::mem::size_of::<i32>() as i32;
    hostcalls::getsockopt(
        fd,
        SOL_SOCKET,
        SO_REUSEADDR,
        (&mut host_value as *mut i32).cast(),
        &mut host_len,
    )
    .unwrap_or_else(|err| panic!("host getsockopt failed: {err}"));
    assert_ne!(host_value, 0);

    process
        .write_memory(guest_value, &[0_u8; 4])
        .unwrap_or_else(|err| panic!("guest value reset failed: {err:?}"));
    process
        .write_memory(
            guest_len,
            &(core::mem::size_of::<i32>() as u32).to_le_bytes(),
        )
        .unwrap_or_else(|err| panic!("guest len reset failed: {err:?}"));
    guest.gpr[Gpr::Rax.index()] = X64Sysno::getsockopt.nr();
    guest.gpr[Gpr::Rdi.index()] = fd as u64;
    guest.gpr[Gpr::Rsi.index()] = SOL_SOCKET as u64;
    guest.gpr[Gpr::Rdx.index()] = SO_TYPE as u64;
    guest.gpr[Gpr::R10.index()] = guest_value;
    guest.gpr[Gpr::R8.index()] = guest_len;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);
    assert_eq!(
        read_guest_u32(&process, guest_len),
        core::mem::size_of::<i32>() as u32
    );

    let mut type_bytes = [0_u8; 4];
    process
        .read_memory(guest_value, &mut type_bytes)
        .unwrap_or_else(|err| panic!("guest getsockopt read failed: {err:?}"));
    assert_eq!(i32::from_le_bytes(type_bytes), SOCK_STREAM);

    hostcalls::close(fd).unwrap_or_else(|err| panic!("close failed: {err}"));
}

#[test]
fn dup2_rebinds_target_fd_to_source_file() {
    let source_path = temp_path("dup2-source.bin");
    let target_path = temp_path("dup2-target.bin");
    fs::write(&source_path, b"").unwrap_or_else(|err| panic!("source init failed: {err}"));
    fs::write(&target_path, b"").unwrap_or_else(|err| panic!("target init failed: {err}"));

    let source = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&source_path)
        .unwrap_or_else(|err| panic!("source open failed: {err}"));
    let target = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&target_path)
        .unwrap_or_else(|err| panic!("target open failed: {err}"));
    let source_fd = source.into_raw_fd();
    let target_fd = target.into_raw_fd();

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::dup2.nr();
    guest.gpr[Gpr::Rdi.index()] = source_fd as u64;
    guest.gpr[Gpr::Rsi.index()] = target_fd as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], target_fd as u64);

    hostcalls::pwrite(target_fd, b"dup2", 0).unwrap_or_else(|err| panic!("pwrite failed: {err}"));
    hostcalls::close(source_fd).unwrap_or_else(|err| panic!("source close failed: {err}"));
    hostcalls::close(target_fd).unwrap_or_else(|err| panic!("target close failed: {err}"));

    assert_eq!(
        fs::read(&source_path).unwrap_or_else(|err| panic!("source read failed: {err}")),
        b"dup2"
    );
    assert_eq!(
        fs::read(&target_path).unwrap_or_else(|err| panic!("target read failed: {err}")),
        b""
    );

    fs::remove_file(&source_path).unwrap_or_else(|err| panic!("source cleanup failed: {err}"));
    fs::remove_file(&target_path).unwrap_or_else(|err| panic!("target cleanup failed: {err}"));
}

#[test]
fn pipe2_writes_guest_fd_pair_and_respects_cloexec() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_fds = process
        .map_anonymous(
            Some(0x4700_0000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("guest fds map failed: {err}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::pipe2.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_fds;
    guest.gpr[Gpr::Rsi.index()] = abi::O_CLOEXEC as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()], 0);

    let [read_fd, write_fd] = read_guest_pod::<[i32; 2]>(&process, guest_fds)
        .unwrap_or_else(|err| panic!("guest fd read failed: {err}"));
    assert!(read_fd >= 0);
    assert!(write_fd >= 0);
    assert_eq!(
        hostcalls::fcntl(read_fd, X64_F_GETFD, 0)
            .unwrap_or_else(|err| panic!("read fd flags failed: {err}")),
        X64_FD_CLOEXEC
    );
    assert_eq!(
        hostcalls::fcntl(write_fd, X64_F_GETFD, 0)
            .unwrap_or_else(|err| panic!("write fd flags failed: {err}")),
        X64_FD_CLOEXEC
    );

    hostcalls::write(write_fd, b"pipe").unwrap_or_else(|err| panic!("pipe write failed: {err}"));
    let mut buffer = [0_u8; 4];
    hostcalls::read(read_fd, &mut buffer).unwrap_or_else(|err| panic!("pipe read failed: {err}"));
    assert_eq!(&buffer, b"pipe");

    hostcalls::close(read_fd).unwrap_or_else(|err| panic!("read fd close failed: {err}"));
    hostcalls::close(write_fd).unwrap_or_else(|err| panic!("write fd close failed: {err}"));
}

#[test]
fn personality_query_returns_guest_thread_persona() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    thread.set_personality(PER_LINUX32);
    guest.gpr[Gpr::Rax.index()] = X64Sysno::personality.nr();
    guest.gpr[Gpr::Rdi.index()] = u32::MAX as u64;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Ok(PER_LINUX32 as u64)
    );
}

#[test]
fn fixed_result_x64_syscalls_are_explicitly_dispatched() {
    let cases = [
        (X64Sysno::iopl, ERRNO_EPERM),
        (X64Sysno::ioperm, ERRNO_EPERM),
        (X64Sysno::io_uring_setup, ERRNO_ENOSYS),
        (X64Sysno::io_uring_enter, ERRNO_ENOSYS),
        (X64Sysno::io_uring_register, ERRNO_ENOSYS),
        (X64Sysno::map_shadow_stack, ERRNO_EOPNOTSUPP),
    ];

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    for (syscall, errno) in cases {
        guest.gpr.fill(0);
        guest.gpr[Gpr::Rax.index()] = syscall.nr();
        assert_eq!(
            dispatcher.dispatch_x86_64(&mut thread, &mut guest),
            LinuxSyscallOutcome::Continue
        );
        assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Err(errno));
    }
}

#[test]
fn legacy_epoll_create_is_explicitly_dispatched() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();

    guest.gpr[Gpr::Rax.index()] = X64Sysno::epoll_create.nr();
    guest.gpr[Gpr::Rdi.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(ERRNO_EINVAL)
    );

    guest.gpr.fill(0);
    guest.gpr[Gpr::Rax.index()] = X64Sysno::epoll_create.nr();
    guest.gpr[Gpr::Rdi.index()] = 1;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    let fd = decode_guest_result(guest.gpr[Gpr::Rax.index()])
        .unwrap_or_else(|err| panic!("epoll_create failed: errno {err}"));
    assert!(fd <= i32::MAX as u64);
    hostcalls::close(fd as i32).unwrap_or_else(|err| panic!("epoll close failed: {err}"));
}

#[test]
fn utimes_updates_file_times_and_futimesat_rejects_bad_usec() {
    let path = temp_path("utimes.bin");
    fs::write(&path, b"time").unwrap_or_else(|err| panic!("file init failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4800_0000;
    let guest_times = 0x4800_1000;

    let mut path_bytes = path.as_os_str().as_encoded_bytes().to_vec();
    path_bytes.push(0);
    map_bytes(&process, guest_path, &path_bytes);
    process
        .map_anonymous(
            Some(guest_times),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("times map failed: {err}"));
    write_guest_pod(
        &process,
        guest_times,
        &GuestTimeval {
            tv_sec: 1_700_000_001,
            tv_usec: 123_456,
        },
    )
    .unwrap_or_else(|err| panic!("atime write failed: {err:?}"));
    write_guest_pod(
        &process,
        guest_times + size_of::<GuestTimeval>() as u64,
        &GuestTimeval {
            tv_sec: 1_700_000_002,
            tv_usec: 654_321,
        },
    )
    .unwrap_or_else(|err| panic!("mtime write failed: {err:?}"));

    guest.gpr[Gpr::Rax.index()] = X64Sysno::utimes.nr();
    guest.gpr[Gpr::Rdi.index()] = guest_path;
    guest.gpr[Gpr::Rsi.index()] = guest_times;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));

    let metadata = fs::metadata(&path).unwrap_or_else(|err| panic!("metadata failed: {err}"));
    assert_eq!(metadata.mtime(), 1_700_000_002);
    assert_eq!(metadata.mtime_nsec(), 654_321_000);

    write_guest_pod(
        &process,
        guest_times,
        &GuestTimeval {
            tv_sec: 1_700_000_003,
            tv_usec: 1_000_000,
        },
    )
    .unwrap_or_else(|err| panic!("bad timeval write failed: {err:?}"));

    guest.gpr.fill(0);
    guest.gpr[Gpr::Rax.index()] = X64Sysno::futimesat.nr();
    guest.gpr[Gpr::Rdi.index()] = abi::AT_FDCWD as u64;
    guest.gpr[Gpr::Rsi.index()] = guest_path;
    guest.gpr[Gpr::Rdx.index()] = guest_times;
    assert_eq!(
        dispatcher.dispatch_x86_64(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(
        decode_guest_result(guest.gpr[Gpr::Rax.index()]),
        Err(ERRNO_EINVAL)
    );

    fs::remove_file(&path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn x86_utimensat_uses_timespec32_layout() {
    let path = temp_path("x86-utimensat.bin");
    fs::write(&path, b"time").unwrap_or_else(|err| panic!("file init failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4810_0000;
    let guest_times = 0x4810_1000;

    let mut path_bytes = path.as_os_str().as_encoded_bytes().to_vec();
    path_bytes.push(0);
    map_bytes(&process, guest_path, &path_bytes);
    process
        .map_anonymous(
            Some(guest_times),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("times map failed: {err}"));

    let mut times = [0_u8; 16];
    times[0..4].copy_from_slice(&1_700_000_011_i32.to_le_bytes());
    times[4..8].copy_from_slice(&111_222_333_i32.to_le_bytes());
    times[8..12].copy_from_slice(&1_700_000_012_i32.to_le_bytes());
    times[12..16].copy_from_slice(&444_555_666_i32.to_le_bytes());
    process
        .write_memory(guest_times, &times)
        .unwrap_or_else(|err| panic!("times write failed: {err:?}"));

    guest.gpr[Gpr::Rax.index()] = X86Sysno::utimensat.nr();
    guest.gpr[Gpr::Rbx.index()] = abi::AT_FDCWD as u32 as u64;
    guest.gpr[Gpr::Rcx.index()] = guest_path;
    guest.gpr[Gpr::Rdx.index()] = guest_times;
    guest.gpr[Gpr::Rsi.index()] = 0;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));

    let metadata = fs::metadata(&path).unwrap_or_else(|err| panic!("metadata failed: {err}"));
    assert_eq!(metadata.mtime(), 1_700_000_012);
    assert_eq!(metadata.mtime_nsec(), 444_555_666);

    fs::remove_file(&path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn x86_statfs64_and_fstatfs64_use_i386_layout() {
    let path = temp_path("x86-statfs64-dir");
    fs::create_dir(&path).unwrap_or_else(|err| panic!("mkdir failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let mut thread = process.new_thread();
    let mut guest = GuestContext::default();
    let guest_path = 0x4820_0000;
    let guest_statfs = process
        .map_anonymous(
            Some(0x4820_1000),
            0x1000,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("statfs map failed: {err}"));

    let mut path_bytes = path.as_os_str().as_encoded_bytes().to_vec();
    path_bytes.push(0);
    map_bytes(&process, guest_path, &path_bytes);

    guest.gpr[Gpr::Rax.index()] = X86Sysno::statfs64.nr();
    guest.gpr[Gpr::Rbx.index()] = guest_path;
    guest.gpr[Gpr::Rcx.index()] = 84;
    guest.gpr[Gpr::Rdx.index()] = guest_statfs;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));

    let mut bytes = [0_u8; 84];
    process
        .read_memory(guest_statfs, &mut bytes)
        .unwrap_or_else(|err| panic!("statfs read failed: {err:?}"));
    let f_bsize = i32::from_le_bytes(bytes[4..8].try_into().unwrap());
    let f_blocks = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let f_namelen = i32::from_le_bytes(bytes[56..60].try_into().unwrap());
    assert!(f_bsize > 0);
    assert!(f_blocks > 0);
    assert!(f_namelen > 0);

    let fd = fs::File::open(&path)
        .unwrap_or_else(|err| panic!("open failed: {err}"))
        .into_raw_fd();
    guest.gpr.fill(0);
    guest.gpr[Gpr::Rax.index()] = X86Sysno::fstatfs64.nr();
    guest.gpr[Gpr::Rbx.index()] = fd as u32 as u64;
    guest.gpr[Gpr::Rcx.index()] = 84;
    guest.gpr[Gpr::Rdx.index()] = guest_statfs;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(decode_guest_result(guest.gpr[Gpr::Rax.index()]), Ok(0));
    hostcalls::close_quietly(fd);

    guest.gpr.fill(0);
    guest.gpr[Gpr::Rax.index()] = X86Sysno::statfs64.nr();
    guest.gpr[Gpr::Rbx.index()] = guest_path;
    guest.gpr[Gpr::Rcx.index()] = 80;
    guest.gpr[Gpr::Rdx.index()] = guest_statfs;
    assert_eq!(
        dispatcher.dispatch_x86(&mut thread, &mut guest),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest.gpr[Gpr::Rax.index()] as u32 as i32, -ERRNO_EINVAL);

    fs::remove_dir(&path).unwrap_or_else(|err| panic!("cleanup failed: {err}"));
}

#[test]
fn x86_execve_argv_uses_32_bit_pointer_array() {
    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process creation failed: {err}"));
    let argv_addr = 0x4820_0000;
    let arg0_addr = 0x4820_1000;
    let arg1_addr = 0x4820_2000;

    map_bytes(&process, arg0_addr, b"/bin/sh\0");
    map_bytes(&process, arg1_addr, b"-c\0");

    let mut argv = Vec::new();
    argv.extend_from_slice(&(arg0_addr as u32).to_le_bytes());
    argv.extend_from_slice(&(arg1_addr as u32).to_le_bytes());
    argv.extend_from_slice(&0_u32.to_le_bytes());
    map_bytes(&process, argv_addr, &argv);

    assert_eq!(X86Sysno::from_nr(26), Some(X86Sysno::ptrace));
    assert_eq!(X86Sysno::from_nr(155), Some(X86Sysno::sched_getparam));
    assert_eq!(X86Sysno::from_nr(157), Some(X86Sysno::sched_getscheduler));
    assert_eq!(X86Sysno::from_nr(158), Some(X86Sysno::sched_yield));
    assert_eq!(
        X86Sysno::from_nr(159),
        Some(X86Sysno::sched_get_priority_max)
    );
    assert_eq!(
        X86Sysno::from_nr(160),
        Some(X86Sysno::sched_get_priority_min)
    );
    assert_eq!(X86Sysno::from_nr(163), Some(X86Sysno::mremap));
    assert_eq!(X86Sysno::from_nr(168), Some(X86Sysno::poll));
    assert_eq!(X86Sysno::from_nr(219), Some(X86Sysno::madvise));
    assert_eq!(X86Sysno::from_nr(250), Some(X86Sysno::fadvise64));
    assert_eq!(X86Sysno::from_nr(268), Some(X86Sysno::statfs64));
    assert_eq!(X86Sysno::from_nr(269), Some(X86Sysno::fstatfs64));
    assert_eq!(X86Sysno::from_nr(270), Some(X86Sysno::tgkill));
    assert_eq!(X86Sysno::from_nr(272), Some(X86Sysno::fadvise64_64));
    assert_eq!(X86Sysno::from_nr(284), Some(X86Sysno::waitid));
    assert_eq!(X86Sysno::from_nr(291), Some(X86Sysno::inotify_init));
    assert_eq!(X86Sysno::from_nr(292), Some(X86Sysno::inotify_add_watch));
    assert_eq!(X86Sysno::from_nr(293), Some(X86Sysno::inotify_rm_watch));
    assert_eq!(X86Sysno::from_nr(322), Some(X86Sysno::timerfd_create));
    assert_eq!(X86Sysno::from_nr(325), Some(X86Sysno::timerfd_settime));
    assert_eq!(X86Sysno::from_nr(324), Some(X86Sysno::fallocate));
    assert_eq!(X86Sysno::from_nr(326), Some(X86Sysno::timerfd_gettime));
    assert_eq!(X86Sysno::from_nr(332), Some(X86Sysno::inotify_init1));

    let argv32 = guest_c_string_array(&process, argv_addr, GuestPointerWidth::U32)
        .unwrap_or_else(|errno| panic!("argv32 read failed: {errno}"));
    assert_eq!(argv32, vec![b"/bin/sh".to_vec(), b"-c".to_vec()]);

    assert_eq!(
        guest_c_string_array(&process, argv_addr, GuestPointerWidth::U64),
        Err(ERRNO_EFAULT)
    );
}

#[test]
fn x64_fcntl_rejects_i386_lock64_commands_and_x86_handles_flock_bounds() {
    const F_WRLCK: i16 = 1;
    const F_UNLCK: i16 = 2;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GuestFlock32X86Test {
        l_type: i16,
        l_whence: i16,
        l_start: i32,
        l_len: i32,
        l_pid: i32,
    }

    let path = temp_path("fcntl-recheck-r10-r11");
    let f1 = fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap_or_else(|err| panic!("open f1 failed: {err}"));
    let f2 = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap_or_else(|err| panic!("open f2 failed: {err}"));
    let fd1 = f1.into_raw_fd();
    let fd2 = f2.into_raw_fd();

    let proc64 = LinuxProcess::with_default_address_space(GuestMode::X86_64)
        .unwrap_or_else(|err| panic!("proc64 failed: {err}"));
    let disp64 = LinuxSyscallDispatcher::new(proc64.clone());
    let mut thread64 = proc64.new_thread();
    let mut guest64 = GuestContext::default();
    let lock64_addr = 0x4830_0000;
    map_bytes(&proc64, lock64_addr, &[0_u8; size_of::<GuestFlock64>()]);

    for cmd in [X64_F_GETLK64, X64_F_SETLK64, X64_F_SETLKW64] {
        guest64.gpr[Gpr::Rax.index()] = X64Sysno::fcntl.nr();
        guest64.gpr[Gpr::Rdi.index()] = fd1 as u64;
        guest64.gpr[Gpr::Rsi.index()] = cmd as u64;
        guest64.gpr[Gpr::Rdx.index()] = lock64_addr;
        assert_eq!(
            disp64.dispatch_x86_64(&mut thread64, &mut guest64),
            LinuxSyscallOutcome::Continue
        );
        assert_eq!(decode_guest_result(guest64.gpr[Gpr::Rax.index()]), Err(ERRNO_EINVAL));
    }
    drop((disp64, proc64));

    let mut ofd_long = GuestFlock64 {
        l_type: F_WRLCK,
        l_whence: libc::SEEK_SET as i16,
        l_start: 0,
        l_len: 3_i64 * 1024 * 1024 * 1024,
        l_pid: 0,
        _pad: 0,
    };
    hostcalls::fcntl(
        fd2,
        X64_F_OFD_SETLK,
        (&mut ofd_long as *mut GuestFlock64) as usize,
    )
    .unwrap_or_else(|err| panic!("ofd long lock failed: {err}"));

    let proc32 = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("proc32 failed: {err}"));
    let disp32 = LinuxSyscallDispatcher::new(proc32.clone());
    let mut thread32 = proc32.new_thread();
    let mut guest32 = GuestContext::default();
    let lock32_addr = 0x4831_0000;
    map_bytes(&proc32, lock32_addr, &[0_u8; size_of::<GuestFlock32X86Test>()]);

    let query_long = GuestFlock32X86Test {
        l_type: F_WRLCK,
        l_whence: libc::SEEK_SET as i16,
        l_start: 0,
        l_len: 16,
        l_pid: 0,
    };
    write_guest_pod(&proc32, lock32_addr, &query_long)
        .unwrap_or_else(|err| panic!("write query failed: {err}"));
    guest32.gpr.fill(0);
    guest32.gpr[Gpr::Rax.index()] = X86Sysno::fcntl64.nr();
    guest32.gpr[Gpr::Rbx.index()] = fd1 as u32 as u64;
    guest32.gpr[Gpr::Rcx.index()] = X64_F_GETLK as u64;
    guest32.gpr[Gpr::Rdx.index()] = lock32_addr;
    assert_eq!(
        disp32.dispatch_x86(&mut thread32, &mut guest32),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest32.gpr[Gpr::Rax.index()] as u32 as i32, 0);
    let out_long = read_guest_pod::<GuestFlock32X86Test>(&proc32, lock32_addr)
        .unwrap_or_else(|err| panic!("read out_long failed: {err}"));
    assert_eq!(out_long.l_type, F_WRLCK);
    assert_eq!(out_long.l_start, 0);
    assert_eq!(out_long.l_len, i32::MAX);

    ofd_long.l_type = F_UNLCK;
    hostcalls::fcntl(
        fd2,
        X64_F_OFD_SETLK,
        (&mut ofd_long as *mut GuestFlock64) as usize,
    )
    .unwrap_or_else(|err| panic!("ofd unlock failed: {err}"));

    let mut ofd_high_start = GuestFlock64 {
        l_type: F_WRLCK,
        l_whence: libc::SEEK_SET as i16,
        l_start: 3_i64 * 1024 * 1024 * 1024,
        l_len: 16,
        l_pid: 0,
        _pad: 0,
    };
    hostcalls::fcntl(
        fd2,
        X64_F_OFD_SETLK,
        (&mut ofd_high_start as *mut GuestFlock64) as usize,
    )
    .unwrap_or_else(|err| panic!("ofd high start lock failed: {err}"));

    let query_whole = GuestFlock32X86Test {
        l_type: F_WRLCK,
        l_whence: libc::SEEK_SET as i16,
        l_start: 0,
        l_len: 0,
        l_pid: 0,
    };
    write_guest_pod(&proc32, lock32_addr, &query_whole)
        .unwrap_or_else(|err| panic!("write query_whole failed: {err}"));
    guest32.gpr.fill(0);
    guest32.gpr[Gpr::Rax.index()] = X86Sysno::fcntl64.nr();
    guest32.gpr[Gpr::Rbx.index()] = fd1 as u32 as u64;
    guest32.gpr[Gpr::Rcx.index()] = X64_F_GETLK as u64;
    guest32.gpr[Gpr::Rdx.index()] = lock32_addr;
    assert_eq!(
        disp32.dispatch_x86(&mut thread32, &mut guest32),
        LinuxSyscallOutcome::Continue
    );
    assert_eq!(guest32.gpr[Gpr::Rax.index()] as u32 as i32, -abi::EOVERFLOW);

    hostcalls::close_quietly(fd2);
    hostcalls::close_quietly(fd1);
    let _ = fs::remove_file(&path);
}

#[test]
fn x86_getdents_shared_dup_ofd_small_buffer_delivers_each_entry_once() {
    let dir = temp_path("getdents32-shared-ofd");
    fs::create_dir(&dir).unwrap_or_else(|err| panic!("mkdir failed: {err}"));
    for idx in 0..12 {
        fs::write(dir.join(format!("f{idx}")), b"x")
            .unwrap_or_else(|err| panic!("create file {idx} failed: {err}"));
    }

    let c_dir = alloc::ffi::CString::new(dir.as_os_str().as_encoded_bytes())
        .unwrap_or_else(|err| panic!("cstring failed: {err}"));
    let fd1 = hostcalls::open(
        &c_dir,
        abi::O_RDONLY | AARCH64_O_DIRECTORY | abi::O_CLOEXEC,
        0,
    )
        .unwrap_or_else(|err| panic!("open dir failed: {err}"));
    let fd2 = hostcalls::fcntl(fd1, X64_F_DUPFD_CLOEXEC, 0)
        .unwrap_or_else(|err| panic!("dup dir failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process failed: {err}"));
    let buf1 = 0x4840_0000;
    let buf2 = 0x4841_0000;
    map_bytes(&process, buf1, &[0_u8; 64]);
    map_bytes(&process, buf2, &[0_u8; 64]);

    let drain = |proc: LinuxProcess, fd: i32, buf_addr: u64| -> Vec<Vec<u8>> {
        let disp = LinuxSyscallDispatcher::new(proc.clone());
        let mut thread = proc.new_thread();
        let mut guest = GuestContext::default();
        let mut names = Vec::new();
        loop {
            guest.gpr.fill(0);
            guest.gpr[Gpr::Rax.index()] = X86Sysno::getdents.nr();
            guest.gpr[Gpr::Rbx.index()] = fd as u32 as u64;
            guest.gpr[Gpr::Rcx.index()] = buf_addr;
            guest.gpr[Gpr::Rdx.index()] = 24;
            assert_eq!(
                disp.dispatch_x86(&mut thread, &mut guest),
                LinuxSyscallOutcome::Continue
            );
            let count = guest.gpr[Gpr::Rax.index()] as u32 as i32;
            assert!(count >= 0, "unexpected getdents32 error: {count}");
            if count == 0 {
                break;
            }
            let mut raw = vec![0_u8; count as usize];
            proc.read_memory(buf_addr, &mut raw)
                .unwrap_or_else(|err| panic!("read dirents failed: {err:?}"));
            let mut pos = 0usize;
            while pos < raw.len() {
                let reclen = u16::from_le_bytes([raw[pos + 8], raw[pos + 9]]) as usize;
                let name_bytes = &raw[pos + 10..pos + reclen - 1];
                let end = name_bytes
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(name_bytes.len());
                names.push(name_bytes[..end].to_vec());
                pos += reclen;
            }
        }
        names
    };

    let p1 = process.clone();
    let p2 = process;
    let t1 = std::thread::spawn(move || drain(p1, fd1, buf1));
    let t2 = std::thread::spawn(move || drain(p2, fd2, buf2));
    let mut all = t1.join().unwrap_or_else(|_| panic!("t1 panicked"));
    all.extend(t2.join().unwrap_or_else(|_| panic!("t2 panicked")));

    hostcalls::close_quietly(fd2);
    hostcalls::close_quietly(fd1);
    let _ = fs::remove_dir_all(&dir);

    all.sort();
    let mut expected: Vec<Vec<u8>> = (0..12).map(|i| format!("f{i}").into_bytes()).collect();
    expected.push(b".".to_vec());
    expected.push(b"..".to_vec());
    expected.sort();
    assert_eq!(all, expected);
}

#[test]
fn x86_recvmmsg_readonly_msgvec_closes_subsequent_scm_rights_fds() {
    use std::os::unix::net::UnixDatagram;

    let (sender, receiver) =
        UnixDatagram::pair().unwrap_or_else(|err| panic!("dgram pair failed: {err}"));
    let tx_fd = sender.into_raw_fd();
    let rx_fd = receiver.into_raw_fd();

    let mut payload0 = [b'a'];
    let mut iov0 = libc::iovec {
        iov_base: payload0.as_mut_ptr().cast(),
        iov_len: 1,
    };
    let msg0 = libc::msghdr {
        msg_name: core::ptr::null_mut(),
        msg_namelen: 0,
        msg_iov: &mut iov0,
        msg_iovlen: 1,
        msg_control: core::ptr::null_mut(),
        msg_controllen: 0,
        msg_flags: 0,
    };
    hostcalls::sendmsg(tx_fd, &msg0, 0).unwrap_or_else(|err| panic!("send msg0 failed: {err}"));

    let mut payload1 = [b'b'];
    let mut iov1 = libc::iovec {
        iov_base: payload1.as_mut_ptr().cast(),
        iov_len: 1,
    };
    let mut cmsg_buf = [0_u8; 24];
    cmsg_buf[0..8].copy_from_slice(&20_u64.to_le_bytes());
    cmsg_buf[8..12].copy_from_slice(&SOL_SOCKET.to_le_bytes());
    cmsg_buf[12..16].copy_from_slice(&SCM_RIGHTS.to_le_bytes());
    cmsg_buf[16..20].copy_from_slice(&tx_fd.to_ne_bytes());
    let msg1 = libc::msghdr {
        msg_name: core::ptr::null_mut(),
        msg_namelen: 0,
        msg_iov: &mut iov1,
        msg_iovlen: 1,
        msg_control: cmsg_buf.as_mut_ptr().cast(),
        msg_controllen: 24,
        msg_flags: 0,
    };
    hostcalls::sendmsg(tx_fd, &msg1, 0).unwrap_or_else(|err| panic!("send msg1 failed: {err}"));

    let process = LinuxProcess::with_default_address_space(GuestMode::X86)
        .unwrap_or_else(|err| panic!("process failed: {err}"));
    let page_size = process.host_page_size();
    let msgvec_page = process
        .map_anonymous(
            Some(0x4850_0000),
            page_size,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map msgvec failed: {err}"));
    let data_page = process
        .map_anonymous(
            Some(0x4851_0000),
            page_size,
            MappingPerms::READ | MappingPerms::WRITE,
            None,
        )
        .unwrap_or_else(|err| panic!("map data failed: {err}"));

    let iov0_addr = data_page;
    let iov1_addr = data_page + 16;
    let buf0_addr = data_page + 64;
    let buf1_addr = data_page + 80;
    let ctrl1_addr = data_page + 128;

    write_guest_pod(
        &process,
        iov0_addr,
        &GuestIovec32 {
            iov_base: buf0_addr as u32,
            iov_len: 16,
        },
    )
    .unwrap_or_else(|err| panic!("write iov0 failed: {err}"));
    write_guest_pod(
        &process,
        iov1_addr,
        &GuestIovec32 {
            iov_base: buf1_addr as u32,
            iov_len: 16,
        },
    )
    .unwrap_or_else(|err| panic!("write iov1 failed: {err}"));

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct GuestMMsgHdr32Test {
        msg_hdr: GuestMsgHdr32,
        msg_len: u32,
    }

    let entries = [
        GuestMMsgHdr32Test {
            msg_hdr: GuestMsgHdr32 {
                msg_name: 0,
                msg_namelen: 0,
                msg_iov: iov0_addr as u32,
                msg_iovlen: 1,
                msg_control: 0,
                msg_controllen: 0,
                msg_flags: 0,
            },
            msg_len: 0,
        },
        GuestMMsgHdr32Test {
            msg_hdr: GuestMsgHdr32 {
                msg_name: 0,
                msg_namelen: 0,
                msg_iov: iov1_addr as u32,
                msg_iovlen: 1,
                msg_control: ctrl1_addr as u32,
                msg_controllen: 32,
                msg_flags: 0,
            },
            msg_len: 0,
        },
    ];
    write_guest_pod(&process, msgvec_page, &entries)
        .unwrap_or_else(|err| panic!("write msgvec failed: {err}"));
    process
        .protect(msgvec_page, page_size, MappingPerms::READ)
        .unwrap_or_else(|err| panic!("protect msgvec ro failed: {err}"));

    let socket = fs::metadata(format!("/proc/self/fd/{tx_fd}"))
        .unwrap_or_else(|err| panic!("socket metadata: {err}"));

    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    assert_eq!(
        net::NetworkSyscalls::handle_recvmmsg32(&dispatcher, rx_fd, msgvec_page, 2, 0, 0),
        Err(ERRNO_EFAULT)
    );

    let copies = open_fd_count_for(&socket);
    hostcalls::close_quietly(rx_fd);
    hostcalls::close_quietly(tx_fd);
    assert_eq!(copies, 1, "only the original socket should remain open");
}

pub(super) fn open_fd_count_for(target: &fs::Metadata) -> usize {
    fs::read_dir("/proc/self/fd")
        .unwrap_or_else(|err| panic!("read open descriptors: {err}"))
        .filter_map(|entry| fs::metadata(entry.ok()?.path()).ok())
        .filter(|file| (file.dev(), file.ino()) == (target.dev(), target.ino()))
        .count()
}

#[test]
fn clone3_accepts_zero_extensions_and_rejects_invalid_sizes() {
    let process = LinuxProcess::new(GuestMode::X86_64);
    let dispatcher = LinuxSyscallDispatcher::new(process.clone());
    let page = process.host_page_size();
    let base = process
        .map_anonymous(None, page, MappingPerms::READ | MappingPerms::WRITE, None)
        .unwrap_or_else(|err| panic!("map clone arguments: {err}"));
    let read = |addr, len| dispatcher.read_clone3_args(addr, len);
    for len in [64, 80, 88, 96, page] {
        assert_eq!(read(base, len), Ok(GuestClone3Args::default()));
    }
    assert_eq!(read(base, 63), Err(ERRNO_EINVAL));
    assert_eq!(read(base, page + 1), Err(ERRNO_E2BIG));
    assert_eq!(read(base + page - 88, 96), Err(ERRNO_EFAULT));
    process
        .write_memory(base + 88, &[1])
        .unwrap_or_else(|err| panic!("write extension: {err}"));
    assert_eq!(read(base, 96), Err(ERRNO_E2BIG));
}
