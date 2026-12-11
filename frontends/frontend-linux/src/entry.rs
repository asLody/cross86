use core::panic::PanicInfo;

use crate::{
    LinuxHostEnvironment, LinuxLaunchConfig, LinuxPreparedProgram, debugger::DebuggerLaunch,
    hostcalls, thread_executor::LinuxThreadExecutor,
};

const EXIT_PREPARE_FAILURE: i32 = 127;
const EXIT_RUNTIME_FAILURE: i32 = 126;

/// # Safety
///
/// `stack_base` must point at a live Linux initial-stack image (argc, argv,
/// envp, auxv) that stays valid for the duration of the call.
pub unsafe fn run_from_initial_stack(stack_base: *const usize) -> i32 {
    unsafe { run_from_stack_with_argv(stack_base, 1) }
}

/// # Safety
///
/// `stack_base` must point at a live Linux initial-stack image (argc, argv,
/// envp, auxv) that stays valid for the duration of the call, and
/// `frontend_argv_len` must not exceed its argc.
pub unsafe fn run_from_stack_with_argv(stack_base: *const usize, frontend_argv_len: usize) -> i32 {
    let environment = unsafe { LinuxHostEnvironment::capture_from_initial_stack(stack_base) };
    crate::memory::configure(&environment);
    let debugger = DebuggerLaunch::from_environment(&environment, frontend_argv_len);
    let mut launch_config = LinuxLaunchConfig::default();
    if debugger.enabled() {
        launch_config = launch_config.with_gdb_runtime_breaks();
    }
    let prepared = match LinuxPreparedProgram::from_environment(
        &environment,
        debugger.frontend_argv_len(),
        launch_config,
    ) {
        Ok(prepared) => prepared,
        Err(_) => return EXIT_PREPARE_FAILURE,
    };

    let program = prepared.into_shared();
    let runtime = program.shared_runtime().clone();
    let debugger = debugger.attach();
    let (runner, mut guest_context, _) = match runtime.boot_main(&program) {
        Ok(main_thread) => main_thread,
        Err(_) => return EXIT_PREPARE_FAILURE,
    };

    // Only the standalone loader owns the complete guest address space.
    let options = runtime.runtime().backend().translation_options();
    guest_context.backend.private_memory = options.adaptive_tso
        && options.tso_mode == backend_aarch64::TsoMode::AcqRel
        && !options.semantics.precise_faults
        && debugger.is_none()
        && !crate::snap::is_traced(runner.process(), hostcalls::getpid())
        && !runner.process().has_shared_mappings();
    LinuxThreadExecutor::new(&runtime, runner, guest_context)
        .with_debugger(debugger)
        .run()
}

pub fn terminate(code: i32) -> ! {
    hostcalls::exit_group(code)
}

pub fn abort_on_panic(_info: &PanicInfo<'_>) -> ! {
    terminate(EXIT_RUNTIME_FAILURE)
}

