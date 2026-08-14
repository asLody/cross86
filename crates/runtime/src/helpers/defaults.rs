use crate::context::{Gpr, GuestContext};

/// Default CPUID helper for frontends that do not install a processor model.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_cpuid_noop(ctx: *mut GuestContext, _arg: u64) {
    let ctx = unsafe { &mut *ctx };
    ctx.gpr[Gpr::Rax.index()] = 0;
    ctx.gpr[Gpr::Rbx.index()] = 0;
    ctx.gpr[Gpr::Rcx.index()] = 0;
    ctx.gpr[Gpr::Rdx.index()] = 0;
}

/// Default environment-call helper for frontends without a host thunk.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_environment_call_noop(ctx: *mut GuestContext, _arg: u64) {
    let ctx = unsafe { &mut *ctx };
    ctx.gpr[Gpr::Rax.index()] = (-38_i64) as u64;
}
