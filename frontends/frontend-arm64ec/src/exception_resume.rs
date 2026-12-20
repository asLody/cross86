use core::ptr::NonNull;

use alloc::vec::Vec;
use runtime::context::{GuestContext, GuestState};

use crate::abi::CONTEXT_AMD64_XSTATE;
use crate::abi::{Arm64EcContext, CONTEXT_EFLAGS, CONTEXT_GPRS, CONTEXT_RIP};
use crate::context_bridge::{self, TF, YmmUpper};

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
        Self { frames: Vec::new() }
    }

    pub(crate) fn has_frames(&self) -> bool {
        !self.frames.is_empty()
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
        let context_rip = unsafe { context.read_u64(CONTEXT_RIP) };
        let context_rsp = unsafe { context.read_u64(CONTEXT_GPRS[4]) };
        if context_rip != resume.rip || context_rsp != resume.rsp {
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
        crate::perf_map::log_transfer_event(b"exception_patch", &[resume.rip, resume.rsp]);
    }

    pub(crate) fn redirect_continue(&mut self, context: &mut Arm64EcContext) -> bool {
        let Some(resume) = self.frames.last_mut() else {
            crate::perf_map::log_transfer_event(b"exception_redirect_no_frame", &[]);
            return false;
        };
        let Some(bound_context) = resume.context else {
            let context_rip = unsafe { context.read_u64(CONTEXT_RIP) };
            let context_rsp = unsafe { context.read_u64(CONTEXT_GPRS[4]) };
            crate::perf_map::log_transfer_event(
                b"exception_redirect_no_context",
                &[context_rip, context_rsp, resume.rip, resume.rsp],
            );
            return false;
        };
        if !core::ptr::eq(bound_context.as_ptr(), context) {
            let context_rip = unsafe { context.read_u64(CONTEXT_RIP) };
            let context_rsp = unsafe { context.read_u64(CONTEXT_GPRS[4]) };
            crate::perf_map::log_transfer_event(
                b"exception_redirect_context_miss",
                &[
                    context_rip,
                    context_rsp,
                    resume.rip,
                    resume.rsp,
                    bound_context.as_ptr() as u64,
                    context as *mut Arm64EcContext as u64,
                ],
            );
            return false;
        }

        let rflags = unsafe { context.read_u32(CONTEXT_EFLAGS) };
        let flags = unsafe { context.read_u32(crate::abi::CONTEXT_FLAGS) };
        let continuation_rip = unsafe { context.read_u64(CONTEXT_RIP) };
        resume.continuation = Some(Continuation {
            rip: continuation_rip,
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
        crate::perf_map::log_transfer_event(
            b"exception_redirect",
            &[resume.rip, resume.rsp, continuation_rip],
        );
        true
    }

    pub(crate) fn import_resume(&mut self, guest: &mut GuestContext) {
        // Discard exception frames that belong to stack frames already unwound
        // (e.g. RtlUnwind / NtContinue to an outer frame on the same thread stack),
        // preventing both frame leaks and dereferencing stale stack-allocated contexts.
        const MAX_SAME_STACK_UNWIND: u64 = 16 * 1024 * 1024;
        while let Some(resume) = self.frames.last() {
            if guest.gpr[4] > resume.rsp
                && guest.gpr[4].wrapping_sub(resume.rsp) < MAX_SAME_STACK_UNWIND
            {
                self.frames.pop();
            } else {
                break;
            }
        }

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
        crate::perf_map::log_transfer_event(b"exception_import_resume", &[guest.rip, guest.gpr[4]]);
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
            guest.set_ymm_hi_values(ymm_hi);
        }
        guest.rip = continuation.rip;
        if continuation.trap_flag {
            guest.rflags_system |= TF;
        } else {
            guest.rflags_system &= !TF;
        }

        self.frames.pop();
        restore_auxiliary_flags(guest, auxiliary_flags);
        crate::perf_map::log_transfer_event(
            b"exception_import_redirect",
            &[guest.rip, guest.gpr[4]],
        );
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

    #[test]
    fn import_resume_discards_unwound_frames_without_dereferencing_stale_context() {
        let mut guest = GuestContext::default();
        guest.arithmetic_flags = PF;
        let mut stack = ExceptionStack::new();
        stack.save(&guest, 0x1234, 0x8000);

        {
            let mut stale = context();
            unsafe {
                stale.write_u64(CONTEXT_RIP, 0x1234);
                stale.write_u64(CONTEXT_GPRS[4], 0x8000);
            }
            stack.patch_context(&mut stale);
        }

        guest.gpr[4] = 0x8200;
        guest.rip = 0x9999;
        guest.arithmetic_flags = AF;
        stack.import_resume(&mut guest);

        assert!(stack.frames.is_empty());
        assert_eq!(guest.arithmetic_flags & AUXILIARY_FLAGS, AF);
    }

    #[test]
    fn import_resume_keeps_outer_frame_during_nested_callback() {
        let mut guest = GuestContext::default();
        guest.arithmetic_flags = PF;
        let mut stack = ExceptionStack::new();
        stack.save(&guest, 0x1234, 0x8000);

        let mut outer_context = context();
        unsafe {
            outer_context.write_u64(CONTEXT_RIP, 0x1234);
            outer_context.write_u64(CONTEXT_GPRS[4], 0x8000);
        }
        stack.patch_context(&mut outer_context);

        guest.gpr[4] = 0x7e00;
        guest.rip = 0x5678;
        guest.arithmetic_flags = AF;
        stack.import_resume(&mut guest);

        assert!(!stack.frames.is_empty());
        assert_eq!(guest.arithmetic_flags & AUXILIARY_FLAGS, AF);
    }
}
