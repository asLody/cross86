use alloc::ffi::CString;
use alloc::vec;
use alloc::vec::Vec;

use object::read::elf::{ElfFile32, ElfFile64, ProgramHeader};
use object::{Endianness, FileKind, elf};
use runtime::frontend::GuestMode;

use crate::{LinuxProcess, host_path, hostcalls, procfs, script};

use super::{
    AARCH64_O_NOFOLLOW, AT_EMPTY_PATH, ERRNO_EINVAL, ERRNO_ENAMETOOLONG, ERRNO_ENOEXEC,
    GUEST_PATH_MAX, HOST_O_PATH, X64_F_DUPFD, X64_F_GETFD, X64_FD_CLOEXEC,
};

const ELF_MAGIC: &[u8; 4] = b"\x7FELF";
const GDB_CHILD_PREFIX: &[u8] = b"CROSS86_GDB_CHILD=";
const GDB_CHILD_MATCH_PREFIX: &[u8] = b"CROSS86_GDB_CHILD_MATCH=";
const GDB_ONCE_PREFIX: &[u8] = b"CROSS86_GDB_ONCE=";
const ARG_PREFIX_MATCH_PREFIX: &[u8] = b"arg-prefix:";

pub(super) enum ExecPlan {
    ReenterLoader(LoaderExecPlan),
    Native(NativeExecPlan),
}

pub(super) struct LoaderExecPlan {
    pub(super) load_path: Vec<u8>,
    pub(super) exec_path: Vec<u8>,
    pub(super) argv: Vec<Vec<u8>>,
    pub(super) preserved_fd: Option<i32>,
}

pub(super) struct NativeExecPlan {
    pub(super) dirfd: i32,
    pub(super) path: CString,
    pub(super) flags: i32,
    pub(super) argv: Vec<Vec<u8>>,
}

pub(super) fn child_debug_env(loader_env: &[Vec<u8>], request: &LoaderExecPlan) -> Option<Vec<u8>> {
    let endpoint = env_value(loader_env, GDB_CHILD_PREFIX)?;
    let pattern = env_value(loader_env, GDB_CHILD_MATCH_PREFIX)?;
    if !matches_exec_pattern(pattern, request) {
        return None;
    }

    let mut env = Vec::with_capacity(GDB_ONCE_PREFIX.len() + endpoint.len());
    env.extend_from_slice(GDB_ONCE_PREFIX);
    env.extend_from_slice(endpoint);
    Some(env)
}

enum ExecTargetFd {
    Owned(i32),
    Borrowed(i32),
}

struct OpenExecTarget {
    fd: ExecTargetFd,
    fd_exec: bool,
    fd_cloexec: bool,
    proc_path: Vec<u8>,
    exec_path: Vec<u8>,
}

impl OpenExecTarget {
    fn raw_fd(&self) -> i32 {
        match self.fd {
            ExecTargetFd::Owned(fd) | ExecTargetFd::Borrowed(fd) => fd,
        }
    }
}

impl Drop for OpenExecTarget {
    fn drop(&mut self) {
        if let ExecTargetFd::Owned(fd) = self.fd
            && fd >= 0
        {
            hostcalls::close_quietly(fd);
        }
    }
}

impl Drop for LoaderExecPlan {
    fn drop(&mut self) {
        if let Some(fd) = self.preserved_fd.take()
            && fd >= 0
        {
            hostcalls::close_quietly(fd);
        }
    }
}

#[derive(Clone)]
struct ExecResolveSeed {
    native_dirfd: i32,
    native_path: Vec<u8>,
    native_flags: i32,
    native_argv: Vec<Vec<u8>>,
    exec_path: Vec<u8>,
    script_depth: usize,
}

enum ExecTargetKind {
    Emulated,
    Native,
    Unknown,
}

pub(super) fn resolve_guest_exec_request(
    process: &LinuxProcess,
    dirfd: i32,
    raw_path: Vec<u8>,
    flags: i32,
    guest_argv: Vec<Vec<u8>>,
    guest_envp: &[Vec<u8>],
) -> Result<ExecPlan, i32> {
    let guest_path = if raw_path.is_empty() {
        Vec::new()
    } else {
        rewrite_special_guest_path(process, raw_path)
    };
    let target = open_exec_target(dirfd, &guest_path, flags)?;
    let seed = ExecResolveSeed {
        native_dirfd: dirfd,
        native_path: guest_path,
        native_flags: flags,
        native_argv: guest_argv.clone(),
        exec_path: target.exec_path.clone(),
        script_depth: 0,
    };
    resolve_open_exec_request(process, guest_envp, target, guest_argv, &seed)
}

fn resolve_open_exec_request(
    process: &LinuxProcess,
    guest_envp: &[Vec<u8>],
    target: OpenExecTarget,
    guest_argv: Vec<Vec<u8>>,
    seed: &ExecResolveSeed,
) -> Result<ExecPlan, i32> {
    let prefix_result = if target.fd_exec {
        script::read_exec_prefix_fd(target.raw_fd(), &target.proc_path)
    } else {
        script::read_exec_prefix(&target.proc_path)
    };
    let prefix = match prefix_result {
        Ok(probe) => probe,
        Err(crate::abi::EACCES) => {
            drop(target);
            return build_native_exec_request(
                seed.native_dirfd,
                seed.native_path.clone(),
                seed.native_flags,
                seed.native_argv.clone(),
            );
        }
        Err(errno) => return Err(errno),
    };

    if let Some(script_header) = script::parse_header(&prefix.bytes)? {
        return resolve_script_exec_request(
            process,
            guest_envp,
            target,
            guest_argv,
            seed,
            script_header,
        );
    }

    if prefix.bytes.starts_with(ELF_MAGIC) {
        return resolve_elf_exec_request(process, target, guest_argv, seed);
    }

    match classify_exec_path(&target.proc_path) {
        ExecTargetKind::Emulated => Ok(ExecPlan::ReenterLoader(build_loader_exec_plan_with_path(
            target,
            Vec::new(),
            guest_argv,
            seed.exec_path.clone(),
        )?)),
        ExecTargetKind::Native => {
            drop(target);
            build_native_exec_request(
                seed.native_dirfd,
                seed.native_path.clone(),
                seed.native_flags,
                seed.native_argv.clone(),
            )
        }
        ExecTargetKind::Unknown => Err(ERRNO_ENOEXEC),
    }
}

fn resolve_script_exec_request(
    process: &LinuxProcess,
    guest_envp: &[Vec<u8>],
    target: OpenExecTarget,
    guest_argv: Vec<Vec<u8>>,
    seed: &ExecResolveSeed,
    script_header: script::ScriptHeader,
) -> Result<ExecPlan, i32> {
    if seed.script_depth >= script::SCRIPT_RECURSION_LIMIT {
        return Err(crate::abi::ELOOP);
    }
    if target.fd_exec && target.fd_cloexec {
        return Err(crate::abi::ENOENT);
    }

    let interpreter_path =
        resolve_script_interpreter_path(process, &script_header.interpreter_path)?;
    let next_target = open_exec_target(crate::abi::AT_FDCWD, &interpreter_path, 0)?;
    let next_argv = script::build_argv(script_header, seed.exec_path.clone(), guest_argv);
    let next_seed = ExecResolveSeed {
        script_depth: seed.script_depth + 1,
        ..seed.clone()
    };

    drop(target);
    resolve_open_exec_request(process, guest_envp, next_target, next_argv, &next_seed)
}

fn resolve_elf_exec_request(
    process: &LinuxProcess,
    target: OpenExecTarget,
    guest_argv: Vec<Vec<u8>>,
    seed: &ExecResolveSeed,
) -> Result<ExecPlan, i32> {
    let image_bytes = if target.fd_exec {
        script::read_exec_image_fd(target.raw_fd(), &target.proc_path)?
    } else {
        script::read_exec_image(&target.proc_path)?
    };
    let main_guest_mode = match classify_exec_bytes(&image_bytes) {
        ExecTargetKind::Emulated => parse_supported_guest_mode(&image_bytes)?,
        ExecTargetKind::Native => {
            drop(target);
            return build_native_exec_request(
                seed.native_dirfd,
                seed.native_path.clone(),
                seed.native_flags,
                seed.native_argv.clone(),
            );
        }
        ExecTargetKind::Unknown => return Err(ERRNO_ENOEXEC),
    };

    if let Some(interpreter_path) = parse_elf_interpreter_path(&image_bytes)? {
        validate_elf_interpreter(process, main_guest_mode, &interpreter_path)?;
    }

    Ok(ExecPlan::ReenterLoader(build_loader_exec_plan_with_path(
        target,
        Vec::new(),
        guest_argv,
        seed.exec_path.clone(),
    )?))
}

fn build_native_exec_request(
    dirfd: i32,
    guest_path: Vec<u8>,
    flags: i32,
    guest_argv: Vec<Vec<u8>>,
) -> Result<ExecPlan, i32> {
    let path = CString::new(guest_path).map_err(|_| ERRNO_EINVAL)?;
    Ok(ExecPlan::Native(NativeExecPlan {
        dirfd,
        path,
        flags,
        argv: guest_argv,
    }))
}

fn build_loader_exec_plan_with_path(
    target: OpenExecTarget,
    load_path_override: Vec<u8>,
    argv: Vec<Vec<u8>>,
    exec_path: Vec<u8>,
) -> Result<LoaderExecPlan, i32> {
    let (load_path, preserved_fd) = if !load_path_override.is_empty() {
        (load_path_override, None)
    } else {
        stable_loader_load_path(&target)?
    };
    drop(target);
    Ok(LoaderExecPlan {
        load_path,
        exec_path,
        argv,
        preserved_fd,
    })
}

fn stable_loader_load_path(target: &OpenExecTarget) -> Result<(Vec<u8>, Option<i32>), i32> {
    if target.fd_exec {
        if target.fd_cloexec {
            let duplicated_fd = hostcalls::fcntl(target.raw_fd(), X64_F_DUPFD, 0)?;
            let path = match proc_self_fd_path(duplicated_fd) {
                Ok(path) => path,
                Err(errno) => {
                    hostcalls::close_quietly(duplicated_fd);
                    return Err(errno);
                }
            };
            return Ok((path, Some(duplicated_fd)));
        }
        return Ok((target.proc_path.clone(), None));
    }

    Ok((readlink_path(&target.proc_path)?, None))
}

fn classify_exec_path(path: &[u8]) -> ExecTargetKind {
    match crate::guest_mode_for_program_path_bytes(path) {
        Ok(_) => ExecTargetKind::Emulated,
        Err(crate::LinuxProcessLoadError::Elf(crate::ElfParseError::UnsupportedArchitecture(
            _,
        ))) => ExecTargetKind::Native,
        Err(crate::LinuxProcessLoadError::Elf(crate::ElfParseError::Object(_))) => {
            ExecTargetKind::Unknown
        }
        Err(_) => ExecTargetKind::Unknown,
    }
}

fn classify_exec_bytes(bytes: &[u8]) -> ExecTargetKind {
    match crate::ParsedElf::parse(bytes) {
        Ok(_) => ExecTargetKind::Emulated,
        Err(crate::ElfParseError::UnsupportedArchitecture(_)) => ExecTargetKind::Native,
        Err(crate::ElfParseError::Object(_)) => ExecTargetKind::Unknown,
        Err(_) => ExecTargetKind::Unknown,
    }
}

fn parse_supported_guest_mode(bytes: &[u8]) -> Result<GuestMode, i32> {
    crate::ParsedElf::parse(bytes)
        .map(|image| image.guest_mode)
        .map_err(|_| ERRNO_ENOEXEC)
}

fn open_exec_target(dirfd: i32, guest_path: &[u8], flags: i32) -> Result<OpenExecTarget, i32> {
    let allowed_flags = AT_EMPTY_PATH | crate::abi::AT_SYMLINK_NOFOLLOW;
    if flags & !allowed_flags != 0 {
        return Err(ERRNO_EINVAL);
    }

    if guest_path.is_empty() {
        if flags & AT_EMPTY_PATH == 0 {
            return Err(crate::abi::ENOENT);
        }
        let fd_flags = hostcalls::fcntl(dirfd, X64_F_GETFD, 0)?;
        return Ok(OpenExecTarget {
            fd: ExecTargetFd::Borrowed(dirfd),
            fd_exec: true,
            fd_cloexec: (fd_flags & X64_FD_CLOEXEC) != 0,
            proc_path: proc_self_fd_path(dirfd)?,
            exec_path: dev_fd_path(dirfd)?,
        });
    }

    let c_path = CString::new(guest_path).map_err(|_| ERRNO_EINVAL)?;
    let open_dirfd = if guest_path.first().copied() == Some(b'/') {
        crate::abi::AT_FDCWD
    } else {
        dirfd
    };
    let mut open_flags = HOST_O_PATH | crate::abi::O_CLOEXEC;
    if flags & crate::abi::AT_SYMLINK_NOFOLLOW != 0 {
        open_flags |= AARCH64_O_NOFOLLOW;
    }
    let fd = hostcalls::openat(open_dirfd, &c_path, open_flags, 0)?;
    let proc_path = match proc_self_fd_path(fd) {
        Ok(path) => path,
        Err(errno) => {
            hostcalls::close_quietly(fd);
            return Err(errno);
        }
    };
    Ok(OpenExecTarget {
        fd: ExecTargetFd::Owned(fd),
        fd_exec: false,
        fd_cloexec: false,
        proc_path,
        exec_path: guest_path.to_vec(),
    })
}

fn resolve_script_interpreter_path(process: &LinuxProcess, path: &[u8]) -> Result<Vec<u8>, i32> {
    if path.starts_with(b"/") {
        Ok(process.resolve_guest_linux_path_bytes(path))
    } else {
        host_path::resolve_direct_path(path).map_err(|err| err.errno)
    }
}

fn validate_elf_interpreter(
    process: &LinuxProcess,
    main_guest_mode: GuestMode,
    interpreter_path: &[u8],
) -> Result<(), i32> {
    let resolved_path = resolve_elf_interpreter_path(process, main_guest_mode, interpreter_path)?;
    let bytes = script::read_exec_image(&resolved_path)?;
    match crate::ParsedElf::parse(&bytes) {
        Ok(image) if image.guest_mode == main_guest_mode => Ok(()),
        Ok(_) | Err(crate::ElfParseError::UnsupportedArchitecture(_)) => Err(crate::abi::ELIBBAD),
        Err(crate::ElfParseError::Object(_))
        | Err(crate::ElfParseError::UnsupportedFormat(_))
        | Err(crate::ElfParseError::UnsupportedType(_))
        | Err(crate::ElfParseError::MissingLoadSegment)
        | Err(crate::ElfParseError::InvalidProgramHeaderRange { .. }) => Err(crate::abi::ELIBBAD),
    }
}

fn resolve_elf_interpreter_path(
    process: &LinuxProcess,
    guest_mode: GuestMode,
    path: &[u8],
) -> Result<Vec<u8>, i32> {
    if path.starts_with(b"/") {
        if process.guest_mode() == guest_mode {
            Ok(process.resolve_guest_linux_path_bytes(path))
        } else {
            Ok(crate::resolve_guest_linux_path_bytes(guest_mode, path))
        }
    } else {
        host_path::resolve_direct_path(path).map_err(|err| err.errno)
    }
}

fn parse_elf_interpreter_path(bytes: &[u8]) -> Result<Option<Vec<u8>>, i32> {
    match FileKind::parse(bytes).map_err(|_| ERRNO_ENOEXEC)? {
        FileKind::Elf32 => parse_elf_interpreter_path32(bytes),
        FileKind::Elf64 => parse_elf_interpreter_path64(bytes),
        _ => Ok(None),
    }
}

fn parse_elf_interpreter_path32(bytes: &[u8]) -> Result<Option<Vec<u8>>, i32> {
    let file = ElfFile32::<Endianness>::parse(bytes).map_err(|_| ERRNO_ENOEXEC)?;
    let endian = file.endian();
    for header in file.elf_program_headers() {
        if header.p_type(endian) == elf::PT_INTERP {
            let offset = u64::from(header.p_offset(endian));
            let size = u64::from(header.p_filesz(endian));
            return parse_elf_interp_segment(bytes, offset, size);
        }
    }
    Ok(None)
}

fn parse_elf_interpreter_path64(bytes: &[u8]) -> Result<Option<Vec<u8>>, i32> {
    let file = ElfFile64::<Endianness>::parse(bytes).map_err(|_| ERRNO_ENOEXEC)?;
    let endian = file.endian();
    for header in file.elf_program_headers() {
        if header.p_type(endian) == elf::PT_INTERP {
            let offset: u64 = header.p_offset(endian);
            let size: u64 = header.p_filesz(endian);
            return parse_elf_interp_segment(bytes, offset, size);
        }
    }
    Ok(None)
}

fn parse_elf_interp_segment(bytes: &[u8], offset: u64, size: u64) -> Result<Option<Vec<u8>>, i32> {
    if size == 0 {
        return Ok(None);
    }
    if size < 2 {
        return Err(ERRNO_ENOEXEC);
    }
    let end = offset.checked_add(size).ok_or(ERRNO_ENOEXEC)?;
    let start = usize::try_from(offset).map_err(|_| ERRNO_ENOEXEC)?;
    let end = usize::try_from(end).map_err(|_| ERRNO_ENOEXEC)?;
    let segment = bytes.get(start..end).ok_or(ERRNO_ENOEXEC)?;
    let nul = segment
        .iter()
        .position(|byte| *byte == 0)
        .ok_or(ERRNO_ENOEXEC)?;
    if nul == 0 {
        return Err(crate::abi::EACCES);
    }
    Ok(Some(segment[..nul].to_vec()))
}

fn env_value<'a>(env: &'a [Vec<u8>], prefix: &[u8]) -> Option<&'a [u8]> {
    env.iter().find_map(|entry| entry.strip_prefix(prefix))
}

fn matches_exec_pattern(pattern: &[u8], request: &LoaderExecPlan) -> bool {
    if let Some(prefix) = pattern.strip_prefix(ARG_PREFIX_MATCH_PREFIX) {
        return request
            .argv
            .iter()
            .any(|arg| ascii_starts_with(arg, prefix));
    }
    path_matches(pattern, &request.load_path)
        || path_matches(pattern, &request.exec_path)
        || request.argv.iter().any(|arg| path_matches(pattern, arg))
}

fn path_matches(pattern: &[u8], path: &[u8]) -> bool {
    ascii_eq(pattern, path) || ascii_eq(pattern, basename(path))
}

fn basename(path: &[u8]) -> &[u8] {
    let start = path
        .iter()
        .rposition(|byte| matches!(*byte, b'/' | b'\\'))
        .map_or(0, |index| index + 1);
    &path[start..]
}

fn ascii_eq(left: &[u8], right: &[u8]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.eq_ignore_ascii_case(right))
}

fn ascii_starts_with(value: &[u8], prefix: &[u8]) -> bool {
    value.len() >= prefix.len()
        && value
            .iter()
            .zip(prefix)
            .all(|(value, prefix)| value.eq_ignore_ascii_case(prefix))
}

pub(super) fn proc_self_fd_path(fd: i32) -> Result<Vec<u8>, i32> {
    let fd = u32::try_from(fd).map_err(|_| ERRNO_EINVAL)?;
    let digits = decimal_len(fd);
    let mut path = Vec::with_capacity(14 + digits);
    path.extend_from_slice(b"/proc/self/fd/");
    append_decimal(&mut path, fd);
    Ok(path)
}

fn dev_fd_path(fd: i32) -> Result<Vec<u8>, i32> {
    let fd = u32::try_from(fd).map_err(|_| ERRNO_EINVAL)?;
    let digits = decimal_len(fd);
    let mut path = Vec::with_capacity(8 + digits);
    path.extend_from_slice(b"/dev/fd/");
    append_decimal(&mut path, fd);
    Ok(path)
}

pub(super) fn readlink_path(path: &[u8]) -> Result<Vec<u8>, i32> {
    let c_path = CString::new(path).map_err(|_| ERRNO_EINVAL)?;
    let mut capacity = 256_usize;
    loop {
        let mut resolved = vec![0_u8; capacity];
        let read = hostcalls::readlinkat(crate::abi::AT_FDCWD, &c_path, &mut resolved)?;
        if read < resolved.len() {
            resolved.truncate(read);
            return Ok(resolved);
        }
        if capacity >= GUEST_PATH_MAX {
            return Err(ERRNO_ENAMETOOLONG);
        }
        capacity = (capacity.saturating_mul(2)).min(GUEST_PATH_MAX);
    }
}

fn decimal_len(mut value: u32) -> usize {
    let mut len = 1;
    while value >= 10 {
        value /= 10;
        len += 1;
    }
    len
}

fn append_decimal(buf: &mut Vec<u8>, value: u32) {
    let start = buf.len();
    let digits = decimal_len(value);
    buf.resize(start + digits, b'0');
    let mut value = value;
    for offset in 0..digits {
        let index = start + digits - offset - 1;
        buf[index] = b'0' + (value % 10) as u8;
        value /= 10;
    }
}

fn rewrite_special_guest_path(process: &LinuxProcess, path: Vec<u8>) -> Vec<u8> {
    if let Some(Ok(program_path)) = procfs::readlink_special_path(process, &path) {
        return program_path;
    }
    process.resolve_guest_linux_path_bytes(&path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_debug_env_matches_wine_guest_exe_argv() {
        let env = vec![
            b"CROSS86_GDB_CHILD=127.0.0.1:31370".to_vec(),
            b"CROSS86_GDB_CHILD_MATCH=vc_redist.x86.exe".to_vec(),
        ];
        let request = LoaderExecPlan {
            load_path: b"/opt/wine-devel/lib/wine/x86_64-unix/wine-preloader".to_vec(),
            exec_path: b"/opt/wine-devel/lib/wine/x86_64-unix/wine-preloader".to_vec(),
            argv: vec![
                b"/opt/wine-devel/lib/wine/x86_64-unix/wine".to_vec(),
                b"C:\\Program Files\\Rockstar Games\\Launcher\\Redistributables\\VCRed\\vc_redist.x86.exe".to_vec(),
                b"/install".to_vec(),
            ],
            preserved_fd: None,
        };

        assert_eq!(
            child_debug_env(&env, &request),
            Some(b"CROSS86_GDB_ONCE=127.0.0.1:31370".to_vec())
        );
    }

    #[test]
    fn child_debug_env_ignores_unmatched_exec() {
        let env = vec![
            b"CROSS86_GDB_CHILD=127.0.0.1:31370".to_vec(),
            b"CROSS86_GDB_CHILD_MATCH=vc_redist.x86.exe".to_vec(),
        ];
        let request = LoaderExecPlan {
            load_path: b"/opt/wine-devel/lib/wine/x86_64-unix/wine-preloader".to_vec(),
            exec_path: b"/opt/wine-devel/lib/wine/x86_64-unix/wine-preloader".to_vec(),
            argv: vec![b"/opt/wine-devel/lib/wine/x86_64-unix/wine".to_vec()],
            preserved_fd: None,
        };

        assert_eq!(child_debug_env(&env, &request), None);
    }

    #[test]
    fn child_debug_env_can_match_clean_room_burn_child() {
        let env = vec![
            b"CROSS86_GDB_CHILD=127.0.0.1:31370".to_vec(),
            b"CROSS86_GDB_CHILD_MATCH=arg-prefix:-burn.clean.room=".to_vec(),
        ];
        let request = LoaderExecPlan {
            load_path: b"/opt/wine-devel/lib/wine/x86_64-unix/wine-preloader".to_vec(),
            exec_path: b"/opt/wine-devel/lib/wine/x86_64-unix/wine-preloader".to_vec(),
            argv: vec![
                b"/opt/wine-devel/lib/wine/x86_64-unix/wine".to_vec(),
                b"C:\\windows\\Temp\\{GUID}\\.cr\\vc_redist.x86.exe".to_vec(),
                b"-burn.clean.room=C:\\windows\\Temp\\{GUID}\\.cr\\vc_redist.x86.exe".to_vec(),
                b"/install".to_vec(),
            ],
            preserved_fd: None,
        };

        assert_eq!(
            child_debug_env(&env, &request),
            Some(b"CROSS86_GDB_ONCE=127.0.0.1:31370".to_vec())
        );
    }

    fn count_open_proc_fds() -> usize {
        std::fs::read_dir("/proc/self/fd")
            .unwrap_or_else(|err| panic!("read /proc/self/fd failed: {err}"))
            .count()
    }

    #[test]
    fn script_parse_error_does_not_leak_opened_opath_fd() {
        let path = std::env::temp_dir().join(format!(
            "cross86-exec-leak-test-{}.sh",
            hostcalls::getpid()
        ));
        let mut content = vec![b'#', b'!'];
        content.resize(256, b'a');
        std::fs::write(&path, &content)
            .unwrap_or_else(|err| panic!("write script failed: {err}"));
        std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .unwrap_or_else(|err| panic!("chmod script failed: {err}"));

        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let path_bytes = path.as_os_str().as_encoded_bytes().to_vec();
        let before = count_open_proc_fds();
        let res = resolve_guest_exec_request(
            &process,
            crate::abi::AT_FDCWD,
            path_bytes.clone(),
            0,
            vec![path_bytes],
            &[],
        );
        let after = count_open_proc_fds();

        let _ = std::fs::remove_file(&path);
        assert!(matches!(res, Err(ERRNO_ENOEXEC)));
        assert_eq!(before, after);
    }

    #[test]
    fn execveat_fd_reuses_readable_fd_after_exec_only_chmod_and_preserves_offset() {
        let mut elf = vec![0_u8; 0x100];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2;
        elf[5] = 1;
        elf[6] = 1;
        elf[16..18].copy_from_slice(&2_u16.to_le_bytes());
        elf[18..20].copy_from_slice(&62_u16.to_le_bytes());
        elf[20..24].copy_from_slice(&1_u32.to_le_bytes());
        elf[24..32].copy_from_slice(&0x401000_u64.to_le_bytes());
        elf[32..40].copy_from_slice(&64_u64.to_le_bytes());
        elf[52..54].copy_from_slice(&64_u16.to_le_bytes());
        elf[54..56].copy_from_slice(&56_u16.to_le_bytes());
        elf[56..58].copy_from_slice(&1_u16.to_le_bytes());
        elf[64..68].copy_from_slice(&1_u32.to_le_bytes());
        elf[68..72].copy_from_slice(&5_u32.to_le_bytes());
        elf[72..80].copy_from_slice(&0_u64.to_le_bytes());
        elf[80..88].copy_from_slice(&0x400000_u64.to_le_bytes());
        elf[88..96].copy_from_slice(&0x400000_u64.to_le_bytes());
        let elf_len = elf.len() as u64;
        elf[96..104].copy_from_slice(&elf_len.to_le_bytes());
        elf[104..112].copy_from_slice(&elf_len.to_le_bytes());
        elf[112..120].copy_from_slice(&0x1000_u64.to_le_bytes());

        let path = std::env::temp_dir().join(format!(
            "cross86-exec-fd-test-{}.elf",
            hostcalls::getpid()
        ));
        std::fs::write(&path, &elf).unwrap_or_else(|err| panic!("write elf failed: {err}"));
        std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o755))
            .unwrap_or_else(|err| panic!("chmod 0755 failed: {err}"));

        let file = std::fs::File::open(&path).unwrap_or_else(|err| panic!("open elf failed: {err}"));
        let fd = std::os::fd::AsRawFd::as_raw_fd(&file);
        hostcalls::lseek(fd, 17, 0).unwrap_or_else(|err| panic!("lseek failed: {err}"));
        std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o111))
            .unwrap_or_else(|err| panic!("chmod 0111 failed: {err}"));

        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let plan = resolve_guest_exec_request(
            &process,
            fd,
            Vec::new(),
            AT_EMPTY_PATH,
            vec![b"prog".to_vec()],
            &[],
        );
        let offset_after_resolve = hostcalls::lseek(fd, 0, 1);

        let mode_and_bytes = match &plan {
            Ok(ExecPlan::ReenterLoader(loader)) => {
                let mode = crate::guest_mode_for_program_path_bytes(&loader.load_path);
                let c_path = CString::new(loader.load_path.as_slice())
                    .unwrap_or_else(|err| panic!("invalid load path: {err}"));
                let bytes = crate::image_load::open_image_read_fd(&c_path).and_then(|reopened| {
                    let data = crate::read_open_file_at_zero(reopened).map_err(|err| err.errno);
                    hostcalls::close_quietly(reopened);
                    data
                });
                Some((mode, bytes))
            }
            _ => None,
        };
        let offset_after_reload = hostcalls::lseek(fd, 0, 1);

        let _ = std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o644));
        drop(file);
        let _ = std::fs::remove_file(&path);

        assert!(matches!(plan, Ok(ExecPlan::ReenterLoader(_))));
        assert_eq!(offset_after_resolve, Ok(17));
        assert_eq!(offset_after_reload, Ok(17));
        let (mode, bytes) = mode_and_bytes.unwrap_or_else(|| panic!("expected loader plan"));
        assert!(matches!(mode, Ok(GuestMode::X86_64)));
        assert_eq!(bytes.unwrap_or_else(|err| panic!("read bytes failed: {err}")), elf);
    }
}
