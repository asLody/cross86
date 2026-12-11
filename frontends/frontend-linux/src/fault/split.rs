//! Stop guest execution only while a split LOCK commits both halves.
//! Threads outside the JIT are excluded at their next entry. A running peer
//! keeps its exact host PC and registers in the kernel signal frame.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr;
use core::sync::atomic::Ordering;

use runtime::context::GuestContext;
use runtime::sync::SpinMutex;

use super::GuestActivity;
use crate::{abi, hostcalls, thread::LinuxThreadIdentity};

// SIGSEGV is already reserved for the translator and remains unblocked
// inside a SIGBUS alignment handler. Tag only our own queued signals.
pub(super) const STOP: i32 = -0x4386;

impl GuestActivity {
    pub(super) fn enter(&self, context: *mut GuestContext) {
        // Paired with request() below. Either the writer sees this entry
        // or the entering thread sees the request before any guest access.
        self.context.store(context, Ordering::SeqCst);
        self.pause_if_requested();
    }

    pub(super) fn leave(&self) {
        self.context.store(ptr::null_mut(), Ordering::Release);
    }

    #[inline]
    pub(super) fn pause_if_requested(&self) {
        if self.requested.load(Ordering::SeqCst) {
            self.pause();
        }
    }

    #[cold]
    fn pause(&self) {
        loop {
            self.paused.store(true, Ordering::SeqCst);
            let mut spins = 0;
            while self.requested.load(Ordering::SeqCst) {
                wait(&mut spins);
            }
            self.paused.store(false, Ordering::SeqCst);
            // A second writer may have observed the first acknowledgement.
            if !self.requested.load(Ordering::SeqCst) {
                break;
            }
        }
    }

    fn running(&self) -> bool {
        !self.context.load(Ordering::SeqCst).is_null() && !self.paused.load(Ordering::SeqCst)
    }
}

fn wait(spins: &mut usize) {
    *spins = spins.wrapping_add(1);
    if *spins <= 128 {
        core::hint::spin_loop();
    } else {
        let _ = hostcalls::sched_yield();
    }
}

#[derive(Debug)]
struct Member {
    pid: i32,
    tid: i32,
    execution: Arc<GuestActivity>,
}

impl Member {
    fn request(&self) -> Result<(), i32> {
        self.execution.requested.store(true, Ordering::SeqCst);
        if !self.execution.running() {
            return Ok(());
        }
        self.interrupt()
    }

    fn interrupt(&self) -> Result<(), i32> {
        let mut info = abi::GuestSigInfo {
            si_signo: abi::SIGSEGV as u32,
            si_code: STOP as u32,
            ..abi::GuestSigInfo::default()
        };
        info.set_sigfault_addr(Arc::as_ptr(&self.execution) as u64);
        match hostcalls::rt_tgsigqueueinfo(
            self.pid,
            self.tid,
            abi::SIGSEGV,
            (&raw const info).cast(),
        ) {
            Err(abi::ESRCH) => {
                // A shared-VM process can exit without running destructors.
                self.execution.leave();
                Ok(())
            }
            result => result,
        }
    }

    fn wait_for_pause(&self) -> Result<(), i32> {
        let mut spins = 0;
        while self.execution.running() {
            wait(&mut spins);
            if spins == 1024 {
                // A standard signal can coalesce with a guest signal, or a
                // shared-VM child can disappear while its request is in flight.
                self.interrupt()?;
                spins = 0;
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct SplitLocks {
    members: SpinMutex<Vec<Member>>,
}

impl Default for SplitLocks {
    fn default() -> Self {
        Self {
            members: SpinMutex::new(Vec::new()),
        }
    }
}

impl SplitLocks {
    pub(super) fn register(&self, id: LinuxThreadIdentity, execution: &Arc<GuestActivity>) {
        let member = Member {
            pid: id.pid as i32,
            tid: id.tid as i32,
            execution: Arc::clone(execution),
        };
        self.members.lock().push(member);
    }

    pub(super) fn unregister(&self, execution: &Arc<GuestActivity>) {
        self.members
            .lock()
            .retain(|member| !Arc::ptr_eq(&member.execution, execution));
    }

    pub(super) fn exclusive(
        &self,
        current: &Arc<GuestActivity>,
        commit: &mut dyn FnMut() -> Option<u64>,
    ) -> Option<u64> {
        let members = self.members.lock();
        if members.len() <= 1 {
            return commit();
        }
        // Registration and removal cannot cross this critical section.
        // After the first request, use only atomics and raw syscalls here.
        let peers = || {
            members
                .iter()
                .filter(|m| !Arc::ptr_eq(&m.execution, current))
        };
        let result = peers()
            .try_for_each(Member::request)
            .and_then(|()| peers().try_for_each(Member::wait_for_pause))
            .ok()
            .and_then(|()| commit());
        for member in peers() {
            member.execution.requested.store(false, Ordering::Release);
        }
        result
    }
}
