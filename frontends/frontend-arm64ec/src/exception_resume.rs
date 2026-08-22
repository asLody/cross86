use core::ptr::NonNull;

use alloc::vec::Vec;
use runtime::context::{GuestContext, GuestState};

use crate::abi::{Arm64EcContext, CONTEXT_EFLAGS, CONTEXT_GPRS, CONTEXT_RIP};
use crate::context_bridge::{self, CONTEXT_AMD64_XSTATE, TF, YmmUpper};

const PF: u32 = 1 << 2;
const AF: u32 = 1 << 4;
const AUXILIARY_FLAGS: u32 = PF | AF;

pub(crate) struct ExceptionStack {
    frames: Vec<ExceptionResume>,
}

struct ExceptionResume {
    auxiliary_flags: u32,
    rip: u64,
    rsp: u64,
    context: Option<NonNull<Arm64EcContext>>,
    continuation: Option<Continuation>,
    baseline: GuestState,
}

#[derive(Copy, Clone)]
struct Continuation {
    rip: u64,
    trap_flag: bool,
    ymm_hi: Option<YmmUpper>,
}

impl ExceptionStack {
    pub(crate) fn new() -> Self {
        Self {
            frames: Vec::with_capacity(2),
        }
    }

    pub(crate) fn save(&mut self, guest: &GuestContext, rip: u64, rsp: u64) {
        self.frames.push(ExceptionResume {
            auxiliary_flags: guest.arithmetic_flags & AUXILIARY_FLAGS,
            rip,
            rsp,
            context: None,
            continuation: None,
            baseline: guest.guest.clone(),
        });
    }

    pub(crate) fn patch_context(&mut self, context: &mut Arm64EcContext) {
        let Some(resume) = self.frames.last_mut() else {
            return;
        };
        if unsafe { context.read_u64(CONTEXT_RIP) } != resume.rip
            || unsafe { context.read_u64(CONTEXT_GPRS[4]) } != resume.rsp
        {
            return;
        }

        let rflags = unsafe { context.read_u32(CONTEXT_EFLAGS) };
        unsafe {
            context.write_u32(
                CONTEXT_EFLAGS,
                (rflags & !AUXILIARY_FLAGS) | resume.auxiliary_flags,
            );
        }
        resume.context = Some(NonNull::from(context));
    }

    pub(crate) fn redirect_continue(&mut self, context: &mut Arm64EcContext) -> bool {
        let Some(resume) = self.frames.last_mut() else {
            return false;
        };
        let Some(bound_context) = resume.context else {
            return false;
        };
        if !core::ptr::eq(bound_context.as_ptr(), context) {
            return false;
        }

        let rflags = unsafe { context.read_u32(CONTEXT_EFLAGS) };
        let flags = unsafe { context.read_u32(crate::abi::CONTEXT_FLAGS) };
        resume.continuation = Some(Continuation {
            rip: unsafe { context.read_u64(CONTEXT_RIP) },
            trap_flag: rflags & TF as u32 != 0,
            ymm_hi: if flags & CONTEXT_AMD64_XSTATE == CONTEXT_AMD64_XSTATE {
                context_bridge::read_ymm(context)
            } else {
                None
            },
        });
        unsafe {
            context.write_u32(CONTEXT_EFLAGS, rflags & !(TF as u32));
            context.write_u64(
                CONTEXT_RIP,
                crate::abi::cross86_arm64ec_resume as *const () as u64,
            );
        }
        true
    }

    pub(crate) fn import_resume(&mut self, guest: &mut GuestContext) {
        let Some(resume) = self.frames.last() else {
            return;
        };
        if let Some(context) = resume.context {
            let context = unsafe { context.as_ref() };
            if unsafe { context.read_u64(CONTEXT_RIP) } != guest.rip
                || unsafe { context.read_u64(CONTEXT_GPRS[4]) } != guest.gpr[4]
            {
                return;
            }
            context_bridge::import_ymm(guest, context);
        }

        let auxiliary_flags = resume.auxiliary_flags;
        self.frames.pop();
        restore_auxiliary_flags(guest, auxiliary_flags);
    }

    pub(crate) fn import_redirected_continue(&mut self, guest: &mut GuestContext) -> bool {
        let Some(resume) = self.frames.last() else {
            return false;
        };
        let Some(continuation) = resume.continuation else {
            return false;
        };
        let context = unsafe {
            resume
                .context
                .expect("redirected continuation retains its context")
                .as_ref()
        };
        let baseline = resume.baseline.clone();
        let auxiliary_flags = resume.auxiliary_flags;

        guest.guest = baseline;
        context_bridge::import_context(guest, context);
        if let Some(ymm_hi) = continuation.ymm_hi {
            guest.ymm_hi = ymm_hi;
        }
        guest.rip = continuation.rip;
        if continuation.trap_flag {
            guest.rflags_system |= TF;
        } else {
            guest.rflags_system &= !TF;
        }

        self.frames.pop();
        restore_auxiliary_flags(guest, auxiliary_flags);
        true
    }
}

fn restore_auxiliary_flags(guest: &mut GuestContext, flags: u32) {
    guest.arithmetic_flags = (guest.arithmetic_flags & !AUXILIARY_FLAGS) | flags;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[unsafe(no_mangle)]
    extern "C" fn cross86_arm64ec_resume() {}

    #[unsafe(no_mangle)]
    extern "system" fn RtlLocateExtendedFeature(
        _context_ex: *mut core::ffi::c_void,
        _feature_id: u32,
        _length: *mut u32,
    ) -> *mut core::ffi::c_void {
        core::ptr::null_mut()
    }

    fn context() -> Arm64EcContext {
        // Arm64EcContext is an opaque byte buffer whose all-zero image is a valid test fixture.
        unsafe { core::mem::MaybeUninit::zeroed().assume_init() }
    }

    #[test]
    fn patch_context_restores_saved_auxiliary_flags() {
        let mut guest = GuestContext::default();
        guest.arithmetic_flags = PF;
        let mut stack = ExceptionStack::new();
        stack.save(&guest, 0x1234, 0x8000);

        let mut context = context();
        unsafe {
            context.write_u64(CONTEXT_RIP, 0x1234);
            context.write_u64(CONTEXT_GPRS[4], 0x8000);
            context.write_u32(CONTEXT_EFLAGS, AF);
        }
        stack.patch_context(&mut context);

        assert_eq!(
            unsafe { context.read_u32(CONTEXT_EFLAGS) } & AUXILIARY_FLAGS,
            PF
        );
    }

    #[test]
    fn redirected_continue_restores_baseline_and_consumes_resume() {
        let mut guest = GuestContext::default();
        guest.gpr[0] = 0x1111;
        guest.arithmetic_flags = AF;
        let mut stack = ExceptionStack::new();
        stack.save(&guest, 0x1234, 0x8000);

        let mut context = context();
        unsafe {
            context.write_u64(CONTEXT_RIP, 0x1234);
            context.write_u64(CONTEXT_GPRS[4], 0x8000);
        }
        stack.patch_context(&mut context);
        unsafe {
            context.write_u64(CONTEXT_RIP, 0x5678);
            context.write_u32(CONTEXT_EFLAGS, TF as u32);
        }

        assert!(stack.redirect_continue(&mut context));
        assert_eq!(unsafe { context.read_u32(CONTEXT_EFLAGS) } & TF as u32, 0);

        guest.gpr[0] = 0x2222;
        guest.rip = 0;
        guest.rflags_system = 0;
        guest.arithmetic_flags = PF;
        assert!(stack.import_redirected_continue(&mut guest));
        assert_eq!(guest.gpr[0], 0x1111);
        assert_eq!(guest.rip, 0x5678);
        assert_ne!(guest.rflags_system & TF, 0);
        assert_eq!(guest.arithmetic_flags & AUXILIARY_FLAGS, AF);
        assert!(!stack.import_redirected_continue(&mut guest));
    }
}
