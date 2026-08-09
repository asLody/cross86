use alloc::vec::Vec;
use core::hint::spin_loop;
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use crate::abi::{cross86_arm64ec_cpu_area, cross86_teb};
use crate::{process, thread};

static OWNER: AtomicUsize = AtomicUsize::new(0);
static DEPTH: AtomicU32 = AtomicU32::new(0);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EventKind {
    Allocate,
    Free,
    Protect,
    Unmap,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct MemoryRange {
    pub start: u64,
    pub end: u64,
}

#[derive(Copy, Clone, Debug)]
struct PendingEvent {
    kind: EventKind,
    range: Option<MemoryRange>,
}

pub struct ThreadEvents {
    pending: Vec<PendingEvent>,
}

impl ThreadEvents {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(2),
        }
    }
}

pub struct Guard {
    owner: usize,
}

impl Drop for Guard {
    fn drop(&mut self) {
        release(self.owner);
    }
}

pub fn scoped() -> Option<Guard> {
    ready().then(acquire)
}

pub fn process_guard() -> Guard {
    acquire()
}

pub fn begin(kind: EventKind, range: Option<MemoryRange>) -> bool {
    if !ready() {
        return false;
    }
    let guard = acquire();
    let Some(events) = current_events() else {
        return false;
    };
    events.pending.push(PendingEvent { kind, range });
    core::mem::forget(guard);
    true
}

pub fn finish(kind: EventKind) -> Option<Option<MemoryRange>> {
    let owner = owner_id();
    if OWNER.load(Ordering::Acquire) != owner {
        return None;
    }
    let pending = current_events().and_then(|events| events.pending.pop());
    release(owner);
    pending
        .filter(|pending| pending.kind == kind)
        .map(|pending| pending.range)
}

fn ready() -> bool {
    if process::get().is_none() {
        return false;
    }
    let cpu_area = unsafe { cross86_arm64ec_cpu_area() };
    unsafe { thread::events_from_cpu_area(cpu_area) }.is_some()
}

fn current_events() -> Option<&'static mut ThreadEvents> {
    let cpu_area = unsafe { cross86_arm64ec_cpu_area() };
    unsafe { thread::events_from_cpu_area(cpu_area) }
}

fn acquire() -> Guard {
    let owner = owner_id();
    if OWNER.load(Ordering::Acquire) == owner {
        DEPTH.fetch_add(1, Ordering::Relaxed);
        return Guard { owner };
    }
    loop {
        if OWNER
            .compare_exchange_weak(0, owner, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            DEPTH.store(1, Ordering::Relaxed);
            return Guard { owner };
        }
        spin_loop();
    }
}

fn release(owner: usize) {
    if OWNER.load(Ordering::Relaxed) != owner {
        return;
    }
    if DEPTH.fetch_sub(1, Ordering::Relaxed) == 1 {
        OWNER.store(0, Ordering::Release);
    }
}

fn owner_id() -> usize {
    let owner = unsafe { cross86_teb() as usize };
    owner.max(1)
}
