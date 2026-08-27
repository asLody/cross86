use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use backend_aarch64::BackendError;
use runtime::context::GuestContext;

use crate::launch_config::LinuxLaunchConfig;
use crate::prepared_program::LinuxPreparedProgram;
use crate::{
    HostError, LinuxHostEnvError, LinuxHostEnvironment, LinuxInitialStack, LinuxInvocation,
    LinuxMainThread, LinuxProcessLoadError, LinuxProcessRunner, LinuxProgram, LinuxProgramLoadInfo,
    LinuxRunError, LinuxRunState, LinuxRuntime, LinuxThread,
};

#[derive(Clone, Debug)]
pub struct LinuxSharedRuntime {
    runtime: Arc<LinuxRuntime>,
}

#[derive(Clone, Debug)]
pub struct LinuxSharedProgram {
    runtime: LinuxSharedRuntime,
    load_info: LinuxProgramLoadInfo,
    invocation: LinuxInvocation,
}

pub trait LinuxRunnableProgram: LinuxProgram {
    fn runtime(&self) -> &LinuxRuntime;

    fn new_main_thread(&self) -> Result<LinuxMainThread<'_>, LinuxRunError<BackendError>> {
        self.runtime().new_main_thread(self)
    }

    fn boot_main(
        &self,
    ) -> Result<
        (
            LinuxProcessRunner<'_, crate::LinuxBackend>,
            GuestContext,
            LinuxInitialStack,
        ),
        LinuxRunError<BackendError>,
    > {
        self.runtime().boot_main(self)
    }

    fn run_until_block(
        &self,
    ) -> Result<(LinuxRunState, GuestContext, LinuxInitialStack), LinuxRunError<BackendError>> {
        self.runtime().run_main_until_block(self)
    }
}

#[derive(Debug)]
pub enum LinuxPrepareError {
    HostEnvironment(LinuxHostEnvError),
    HostFeatures(String),
    Config(String),
    Script(i32),
    AddressSpace(HostError),
    Load(LinuxProcessLoadError),
}

#[derive(Debug)]
pub enum LinuxLaunchError {
    Prepare(LinuxPrepareError),
    Run(LinuxRunError<BackendError>),
}

impl LinuxSharedRuntime {
    #[must_use]
    pub fn new(runtime: LinuxRuntime) -> Self {
        Self {
            runtime: Arc::new(runtime),
        }
    }

    #[must_use]
    pub fn runtime(&self) -> &LinuxRuntime {
        self.runtime.as_ref()
    }

    pub fn recreate_for_process_clone(&self) -> Self {
        Self {
            runtime: Arc::new(self.runtime().recreate_for_process_clone()),
        }
    }

    pub fn new_main_thread<P>(
        &self,
        program: &P,
    ) -> Result<LinuxMainThread<'_>, LinuxRunError<BackendError>>
    where
        P: LinuxProgram + ?Sized,
    {
        self.runtime().new_main_thread(program)
    }

    pub fn boot_main<P>(
        &self,
        program: &P,
    ) -> Result<
        (
            LinuxProcessRunner<'_, crate::LinuxBackend>,
            GuestContext,
            LinuxInitialStack,
        ),
        LinuxRunError<BackendError>,
    >
    where
        P: LinuxProgram + ?Sized,
    {
        self.runtime().boot_main(program)
    }

    pub fn run_until_block<P>(
        &self,
        program: &P,
    ) -> Result<(LinuxRunState, GuestContext, LinuxInitialStack), LinuxRunError<BackendError>>
    where
        P: LinuxProgram + ?Sized,
    {
        self.runtime().run_main_until_block(program)
    }

    #[must_use]
    pub fn new_runner_for_thread(
        &self,
        thread: LinuxThread,
    ) -> LinuxProcessRunner<'_, crate::LinuxBackend> {
        self.runtime().new_runner_for_thread(thread)
    }
}

impl LinuxSharedProgram {
    pub(crate) fn new(
        runtime: LinuxSharedRuntime,
        load_info: LinuxProgramLoadInfo,
        invocation: LinuxInvocation,
    ) -> Self {
        Self {
            runtime,
            load_info,
            invocation,
        }
    }

    #[must_use]
    pub fn shared_runtime(&self) -> &LinuxSharedRuntime {
        &self.runtime
    }

    #[must_use]
    pub fn load_info(&self) -> &LinuxProgramLoadInfo {
        &self.load_info
    }

    #[must_use]
    pub fn program(&self) -> &LinuxInvocation {
        &self.invocation
    }
}

impl LinuxProgram for LinuxSharedProgram {
    fn program_path(&self) -> &[u8] {
        self.invocation.program_path()
    }

    fn exec_path(&self) -> &[u8] {
        self.invocation.exec_path()
    }

    fn argv(&self) -> &[Vec<u8>] {
        self.invocation.argv()
    }

    fn envp(&self) -> &[Vec<u8>] {
        self.invocation.envp()
    }
}

impl LinuxRunnableProgram for LinuxSharedProgram {
    fn runtime(&self) -> &LinuxRuntime {
        self.runtime.runtime()
    }
}

pub fn run_env_until_block(
    environment: &LinuxHostEnvironment,
    frontend_argv_len: usize,
    config: LinuxLaunchConfig,
) -> Result<(LinuxRunState, GuestContext, LinuxInitialStack), LinuxLaunchError> {
    let prepared = LinuxPreparedProgram::from_environment(environment, frontend_argv_len, config)
        .map_err(LinuxLaunchError::Prepare)?;
    prepared.run_until_block().map_err(LinuxLaunchError::Run)
}

pub fn run_program_until_block(
    invocation: LinuxInvocation,
    config: LinuxLaunchConfig,
) -> Result<(LinuxRunState, GuestContext, LinuxInitialStack), LinuxLaunchError> {
    let prepared = LinuxPreparedProgram::from_invocation(invocation, config)
        .map_err(LinuxLaunchError::Prepare)?;
    prepared.run_until_block().map_err(LinuxLaunchError::Run)
}
