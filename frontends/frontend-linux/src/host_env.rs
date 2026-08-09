use alloc::vec::Vec;
use core::ffi::{CStr, c_char};

use crate::host_path;
use crate::memory::HostError;

const GUEST_LOAD_PATH_ENV_PREFIX: &[u8] = b"CROSS86_GUEST_PATH=";
const GUEST_EXEC_PATH_ENV_PREFIX: &[u8] = b"CROSS86_GUEST_EXEC_PATH=";
const TRACE_SHARED_ENV_PREFIX: &[u8] = b"CROSS86_TRACE_FD=";
const LOADER_ENV_PREFIX: &[u8] = b"CROSS86_";

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LinuxHostEnvironment {
    argv: Vec<Vec<u8>>,
    envp: Vec<Vec<u8>>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LinuxInvocation {
    program_path: Vec<u8>,
    exec_path: Vec<u8>,
    argv: Vec<Vec<u8>>,
    envp: Vec<Vec<u8>>,
}

pub trait LinuxProgram {
    fn program_path(&self) -> &[u8];

    fn exec_path(&self) -> &[u8] {
        self.program_path()
    }

    fn argv(&self) -> &[Vec<u8>];
    fn envp(&self) -> &[Vec<u8>];
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LinuxHostEnvError {
    MissingProgramPath,
    ResolveProgramPath(HostError),
}

impl LinuxHostEnvironment {
    #[must_use]
    pub fn new(
        argv: impl IntoIterator<Item = impl AsRef<[u8]>>,
        envp: impl IntoIterator<Item = impl AsRef<[u8]>>,
    ) -> Self {
        Self {
            argv: argv
                .into_iter()
                .map(|value| value.as_ref().to_vec())
                .collect(),
            envp: envp
                .into_iter()
                .map(|value| value.as_ref().to_vec())
                .collect(),
        }
    }

    /// # Safety
    ///
    /// `argv` and `envp` must point to NUL-terminated arrays of valid C strings
    /// that stay live while this function copies them.
    #[must_use]
    pub unsafe fn capture(argv: *const *const c_char, envp: *const *const c_char) -> Self {
        Self {
            argv: unsafe { capture_c_string_array(argv) },
            envp: unsafe { capture_c_string_array(envp) },
        }
    }

    /// # Safety
    ///
    /// `stack_base` must point at a Linux process entry stack where the first
    /// word is `argc`, followed by `argv`, a trailing NULL, then `envp`.
    #[must_use]
    pub unsafe fn capture_from_initial_stack(stack_base: *const usize) -> Self {
        let argc = unsafe { *stack_base };
        let argv = unsafe { stack_base.add(1) } as *const *const c_char;
        let envp = unsafe { argv.add(argc + 1) };
        unsafe { Self::capture(argv, envp) }
    }

    #[must_use]
    pub fn argv(&self) -> &[Vec<u8>] {
        &self.argv
    }

    #[must_use]
    pub fn envp(&self) -> &[Vec<u8>] {
        &self.envp
    }

    pub fn invocation_after_frontend(
        &self,
        frontend_argv_len: usize,
    ) -> Result<LinuxInvocation, LinuxHostEnvError> {
        let GuestExecEnv {
            load_path_override: guest_load_path_override,
            exec_path_override: guest_exec_path_override,
            envp: guest_envp,
        } = split_guest_exec_env(&self.envp);
        let argv_start = usize::from(guest_load_path_override.is_none()) * frontend_argv_len;
        let argv = self.argv[argv_start..].to_vec();
        let program_path = if let Some(program_path) = guest_load_path_override {
            program_path
        } else {
            let Some(program_path) = self.argv.get(frontend_argv_len) else {
                return Err(LinuxHostEnvError::MissingProgramPath);
            };
            host_path::resolve_program_path(program_path, &guest_envp)
                .map_err(LinuxHostEnvError::ResolveProgramPath)?
        };
        let exec_path = guest_exec_path_override
            .or_else(|| argv.first().cloned())
            .unwrap_or_else(|| program_path.clone());

        Ok(LinuxInvocation {
            program_path,
            exec_path,
            argv,
            envp: guest_envp,
        })
    }
}

impl LinuxInvocation {
    #[must_use]
    pub fn new(
        program_path: impl AsRef<[u8]>,
        argv: impl IntoIterator<Item = impl AsRef<[u8]>>,
        envp: impl IntoIterator<Item = impl AsRef<[u8]>>,
    ) -> Self {
        let program_path = program_path.as_ref().to_vec();
        Self {
            exec_path: program_path.clone(),
            program_path,
            argv: argv
                .into_iter()
                .map(|value| value.as_ref().to_vec())
                .collect(),
            envp: envp
                .into_iter()
                .map(|value| value.as_ref().to_vec())
                .collect(),
        }
    }

    #[must_use]
    pub fn program_path(&self) -> &[u8] {
        &self.program_path
    }

    #[must_use]
    pub fn exec_path(&self) -> &[u8] {
        &self.exec_path
    }

    #[must_use]
    pub fn with_exec_path(mut self, exec_path: impl AsRef<[u8]>) -> Self {
        self.exec_path = exec_path.as_ref().to_vec();
        self
    }

    #[must_use]
    pub fn argv(&self) -> &[Vec<u8>] {
        &self.argv
    }

    #[must_use]
    pub fn envp(&self) -> &[Vec<u8>] {
        &self.envp
    }

    pub fn push_env(&mut self, entry: Vec<u8>) {
        self.envp.push(entry);
    }
}

impl LinuxProgram for LinuxInvocation {
    fn program_path(&self) -> &[u8] {
        &self.program_path
    }

    fn exec_path(&self) -> &[u8] {
        &self.exec_path
    }

    fn argv(&self) -> &[Vec<u8>] {
        &self.argv
    }

    fn envp(&self) -> &[Vec<u8>] {
        &self.envp
    }
}

unsafe fn capture_c_string_array(mut array: *const *const c_char) -> Vec<Vec<u8>> {
    let mut values = Vec::new();
    if array.is_null() {
        return values;
    }

    loop {
        let entry = unsafe { *array };
        if entry.is_null() {
            break;
        }

        let bytes = unsafe { CStr::from_ptr(entry) }.to_bytes().to_vec();
        values.push(bytes);
        array = unsafe { array.add(1) };
    }

    values
}

/// The guest-facing environment after the loader strips its own knobs.
struct GuestExecEnv {
    load_path_override: Option<Vec<u8>>,
    exec_path_override: Option<Vec<u8>>,
    envp: Vec<Vec<u8>>,
}

fn split_guest_exec_env(envp: &[Vec<u8>]) -> GuestExecEnv {
    let mut guest_load_path_override = None;
    let mut guest_exec_path_override = None;
    let mut filtered = Vec::with_capacity(envp.len());

    for entry in envp {
        if let Some(value) = entry.strip_prefix(GUEST_LOAD_PATH_ENV_PREFIX) {
            if guest_load_path_override.is_none() {
                guest_load_path_override = Some(value.to_vec());
            }
            continue;
        }
        if let Some(value) = entry.strip_prefix(GUEST_EXEC_PATH_ENV_PREFIX) {
            if guest_exec_path_override.is_none() {
                guest_exec_path_override = Some(value.to_vec());
            }
            continue;
        }
        if entry.starts_with(TRACE_SHARED_ENV_PREFIX) {
            continue;
        }
        if entry.starts_with(LOADER_ENV_PREFIX) {
            continue;
        }
        filtered.push(entry.clone());
    }

    GuestExecEnv {
        load_path_override: guest_load_path_override,
        exec_path_override: guest_exec_path_override,
        envp: filtered,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::format;

    #[test]
    fn invocation_skips_frontend_arguments() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_else(|err| panic!("clock failed: {err}"))
            .as_nanos();
        let root = std::env::temp_dir().join(format!("cross86-host-env-argv-{stamp}"));
        fs::create_dir_all(&root).unwrap_or_else(|err| panic!("temp dir create failed: {err}"));
        let program = root.join("guest-prog");
        fs::write(&program, b"guest").unwrap_or_else(|err| panic!("program write failed: {err}"));
        let program_path = program.to_string_lossy().into_owned();
        let env = LinuxHostEnvironment::new(
            [
                b"loader-linux".as_slice(),
                program_path.as_bytes(),
                b"--flag",
            ],
            [b"A=B".as_slice()],
        );

        let invocation = env
            .invocation_after_frontend(1)
            .unwrap_or_else(|err| panic!("invocation extraction failed: {err:?}"));

        assert_eq!(invocation.program_path(), program_path.as_bytes());
        assert_eq!(
            invocation.argv(),
            &[program_path.clone().into_bytes(), b"--flag".to_vec()]
        );
        assert_eq!(invocation.envp(), &[b"A=B".to_vec()]);

        fs::remove_dir_all(&root).unwrap_or_else(|err| panic!("temp dir cleanup failed: {err}"));
    }

    #[test]
    fn capture_reads_c_string_arrays() {
        let argv0 = c"loader-linux";
        let argv1 = c"/bin/guest";
        let env0 = c"A=B";
        let argv = [argv0.as_ptr(), argv1.as_ptr(), core::ptr::null()];
        let envp = [env0.as_ptr(), core::ptr::null()];

        let captured = unsafe { LinuxHostEnvironment::capture(argv.as_ptr(), envp.as_ptr()) };

        assert_eq!(
            captured.argv(),
            &[b"loader-linux".to_vec(), b"/bin/guest".to_vec()]
        );
        assert_eq!(captured.envp(), &[b"A=B".to_vec()]);
    }

    #[test]
    fn capture_reads_linux_initial_stack_layout() {
        let argv0 = c"loader-linux";
        let argv1 = c"/bin/guest";
        let env0 = c"A=B";
        let stack = [
            2usize,
            argv0.as_ptr() as usize,
            argv1.as_ptr() as usize,
            0,
            env0.as_ptr() as usize,
            0,
        ];

        let captured = unsafe { LinuxHostEnvironment::capture_from_initial_stack(stack.as_ptr()) };

        assert_eq!(
            captured.argv(),
            &[b"loader-linux".to_vec(), b"/bin/guest".to_vec()]
        );
        assert_eq!(captured.envp(), &[b"A=B".to_vec()]);
    }

    #[test]
    fn invocation_resolves_relative_program_path_without_rewriting_argv0() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_else(|err| panic!("clock failed: {err}"))
            .as_nanos();
        let root = std::env::current_dir()
            .unwrap_or_else(|err| panic!("current_dir failed: {err}"))
            .join(".debug")
            .join(format!("cross86-host-env-relative-{stamp}"));
        fs::create_dir_all(&root).unwrap_or_else(|err| panic!("temp dir create failed: {err}"));
        let target = root.join("guest-target");
        let link = root.join("guest-link");
        fs::write(&target, b"guest").unwrap_or_else(|err| panic!("target write failed: {err}"));
        std::os::unix::fs::symlink(&target, &link)
            .unwrap_or_else(|err| panic!("symlink create failed: {err}"));

        let relative_link = link
            .strip_prefix(
                std::env::current_dir().unwrap_or_else(|err| panic!("current_dir failed: {err}")),
            )
            .unwrap_or_else(|err| panic!("strip_prefix failed: {err}"))
            .to_string_lossy()
            .into_owned();
        let expected = target.to_string_lossy().into_owned();
        let env = LinuxHostEnvironment::new(
            [
                b"loader-linux".as_slice(),
                relative_link.as_bytes(),
                b"--flag",
            ],
            core::iter::empty::<&[u8]>(),
        );

        let invocation = env
            .invocation_after_frontend(1)
            .unwrap_or_else(|err| panic!("invocation extraction failed: {err:?}"));

        assert_eq!(invocation.program_path(), expected.as_bytes());
        assert_eq!(invocation.argv()[0], relative_link.as_bytes());
        assert_eq!(invocation.argv()[1], b"--flag");

        fs::remove_dir_all(&root).unwrap_or_else(|err| panic!("temp dir cleanup failed: {err}"));
    }

    #[test]
    fn invocation_searches_host_path_for_bare_program_name() {
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_else(|err| panic!("clock failed: {err}"))
            .as_nanos();
        let root = std::env::temp_dir().join(format!("cross86-host-env-path-{stamp}"));
        fs::create_dir_all(&root).unwrap_or_else(|err| panic!("temp dir create failed: {err}"));
        let program = root.join("guest-bin");
        fs::write(&program, b"guest").unwrap_or_else(|err| panic!("program write failed: {err}"));

        let path_env = format!("PATH={}", root.to_string_lossy());
        let env = LinuxHostEnvironment::new(
            [b"loader-linux".as_slice(), b"guest-bin", b"--flag"],
            [path_env.as_bytes()],
        );

        let invocation = env
            .invocation_after_frontend(1)
            .unwrap_or_else(|err| panic!("invocation extraction failed: {err:?}"));

        assert_eq!(
            invocation.program_path(),
            program.to_string_lossy().as_bytes()
        );
        assert_eq!(invocation.argv()[0], b"guest-bin");
        assert_eq!(invocation.argv()[1], b"--flag");

        fs::remove_dir_all(&root).unwrap_or_else(|err| panic!("temp dir cleanup failed: {err}"));
    }
}
