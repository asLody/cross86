#![cfg_attr(not(test), no_std)]
#![cfg_attr(not(test), no_main)]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

#[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
compile_error!("loader-linux binary only supports aarch64 Linux hosts");

extern crate alloc;
#[cfg(test)]
extern crate std;

#[cfg(not(test))]
use core::arch::global_asm;
#[cfg(not(test))]
use core::panic::PanicInfo;

mod abi;
mod allocator;
mod callret;
mod clone;
mod compiler_observer;
mod debugger;
mod elf;
mod entry;
mod fault;
mod guest_exception;
mod guest_path;
mod host_abi;
mod host_env;
mod host_features;
mod host_path;
mod host_tso;
mod hostcalls;
mod image_load;
mod jit;
mod launch;
mod launch_config;
mod memory;
mod prepared_program;
mod process;
mod procfs;
mod robust;
mod runner;
mod runtime;
mod script;
mod seccomp;
mod signal;
mod snap;
mod stack;
mod syscall;
mod thread;
mod thread_executor;
mod tls32;
mod vdso_host;

#[cfg(not(test))]
mod mem_aarch64;
#[cfg(not(test))]
mod support;

pub use crate::abi::{AT_FDCWD, EINTR, O_CLOEXEC, O_RDONLY};
pub use crate::allocator::{LinuxHostAllocator, new_linux_host_allocator};
pub use crate::clone::{
    GuestClone3Args, LinuxCloneFlags, LinuxCloneRequest, LinuxCloneSource, LinuxCloneTlsMode,
};
pub use crate::elf::{ElfImageKind, ElfLoadSegment, ElfParseError, MappedElf, ParsedElf};
pub use crate::entry::{
    abort_on_alloc_error, abort_on_panic, run_from_initial_stack, run_from_stack_with_argv,
    terminate,
};
pub(crate) use crate::guest_path::resolve_guest_linux_path_bytes;
pub use crate::host_env::{LinuxHostEnvError, LinuxHostEnvironment, LinuxInvocation, LinuxProgram};
pub use crate::host_features::{
    host_features_from_auxv, host_features_from_env, linux_host_features,
};
pub use crate::image_load::LinuxProcessLoadError;
pub(crate) use crate::image_load::{guest_mode_for_program_path_bytes, read_open_file};
pub use crate::jit::linux_code_heap_platform;
pub use crate::launch::{
    LinuxLaunchError, LinuxPrepareError, LinuxRunnableProgram, LinuxSharedProgram,
    LinuxSharedRuntime, run_env_until_block, run_program_until_block,
};
pub use crate::launch_config::LinuxLaunchConfig;
pub use crate::memory::{
    BrkState, HostError, MappingPerms, MemoryMapError, MemoryOpError, MemoryRegionInfo, MremapFlags,
};
pub use crate::prepared_program::LinuxPreparedProgram;
pub use crate::process::{
    LinuxFrontend, LinuxInterpreterInfo, LinuxMainImageInfo, LinuxProcess, LinuxProgramHeadersInfo,
    LinuxProgramLoadInfo, LinuxTlsImageInfo,
};
pub use crate::runner::{LinuxProcessRunner, LinuxRunError, LinuxRunState};
pub use crate::runtime::{LinuxBackend, LinuxMainThread, LinuxRuntime};
pub use crate::stack::{AuxvEntry, LinuxInitialStack, LinuxInitialStackBuilder};
pub use crate::syscall::{LinuxSyscallDispatcher, LinuxSyscallOutcome};
pub use crate::thread::{LinuxThread, SegmentBaseRegister};

#[cfg(not(test))]
global_asm!(
    ".global _start",
    "_start:",
    "mov x0, sp",
    "b {entry}",
    entry = sym loader_entry_from_stack,
);

#[cfg(not(test))]
#[unsafe(no_mangle)]
extern "C" fn loader_entry_from_stack(stack_base: *const usize) -> ! {
    let code = unsafe { run_from_initial_stack(stack_base) };
    terminate(code)
}

#[cfg(not(test))]
#[panic_handler]
fn panic(info: &PanicInfo<'_>) -> ! {
    abort_on_panic(info)
}
