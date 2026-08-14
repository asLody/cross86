use crate::context::{Gpr, GuestContext};

/// Software RDRAND fallback backed by persistent per-context state.
///
/// Frontends with a stronger entropy source may replace this helper.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cross86_rdrand_fallback(ctx: *mut GuestContext, _arg: u64) {
    let ctx = unsafe { &mut *ctx };
    let mut state = ctx.runtime.rng_state;
    if state == 0 {
        state = 0x5851_f42d_4c95_7f2d;
    }
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    state = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
    ctx.runtime.rng_state = state;
    ctx.gpr[Gpr::Rax.index()] = state;
}
