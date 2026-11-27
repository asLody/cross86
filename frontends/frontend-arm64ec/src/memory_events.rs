use alloc::vec::Vec;

use crate::abi::current_cpu_area;
use crate::thread;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum EventKind {
    Allocate,
    Free,
    Protect,
    ReadFile,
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
    suppressed: bool,
}

pub struct ThreadEvents {
    pending: Vec<PendingEvent>,
    suppression_depth: u32,
}

impl ThreadEvents {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(2),
            suppression_depth: 0,
        }
    }

    fn begin(&mut self, kind: EventKind, range: Option<MemoryRange>) -> bool {
        let suppressed = self.suppression_depth != 0;
        self.pending.push(PendingEvent {
            kind,
            range,
            suppressed,
        });
        !suppressed
    }

    fn finish(&mut self, kind: EventKind) -> Option<Option<MemoryRange>> {
        if self
            .pending
            .last()
            .is_none_or(|pending| pending.kind != kind)
        {
            return None;
        }
        self.pending
            .pop()
            .and_then(|pending| (!pending.suppressed).then_some(pending.range))
    }
}

pub struct Suppression {
    events: *mut ThreadEvents,
}

impl Drop for Suppression {
    fn drop(&mut self) {
        if let Some(events) = unsafe { self.events.as_mut() } {
            debug_assert!(events.suppression_depth != 0);
            events.suppression_depth -= 1;
        }
    }
}

pub fn suppress() -> Suppression {
    let events = current_events().map_or(core::ptr::null_mut(), core::ptr::from_mut);
    if let Some(events) = unsafe { events.as_mut() } {
        events.suppression_depth += 1;
    }
    Suppression { events }
}

pub fn is_suppressed() -> bool {
    current_events().is_some_and(|events| events.suppression_depth != 0)
}

pub fn begin(kind: EventKind, range: Option<MemoryRange>) -> bool {
    let Some(events) = current_events() else {
        return false;
    };
    if !events.begin(kind, range) {
        return false;
    }
    crate::memory::invalidate_code_range_cache(range.map(|range| (range.start, range.end)));
    true
}

pub fn begin_without_invalidation(kind: EventKind, range: Option<MemoryRange>) -> bool {
    let Some(events) = current_events() else {
        return false;
    };
    events.begin(kind, range)
}

pub fn begin_preserving_images(kind: EventKind, range: Option<MemoryRange>) -> bool {
    let Some(events) = current_events() else {
        return false;
    };
    if !events.begin(kind, range) {
        return false;
    }
    crate::memory::invalidate_code_range_cache_preserving_images(
        range.map(|range| (range.start, range.end)),
    );
    true
}

pub fn finish(kind: EventKind) -> Option<Option<MemoryRange>> {
    let events = current_events()?;
    events.finish(kind)
}

fn current_events() -> Option<&'static mut ThreadEvents> {
    let cpu_area = current_cpu_area();
    unsafe { thread::events_from_cpu_area(cpu_area) }
}

#[cfg(test)]
mod tests {
    use super::{EventKind, MemoryRange, ThreadEvents};

    #[test]
    fn nested_events_pair_in_thread_order() {
        let outer = MemoryRange {
            start: 0x1000,
            end: 0x2000,
        };
        let inner = MemoryRange {
            start: 0x3000,
            end: 0x4000,
        };
        let mut events = ThreadEvents::new();

        assert!(events.begin(EventKind::Protect, Some(outer)));
        assert!(events.begin(EventKind::Allocate, Some(inner)));

        assert_eq!(events.finish(EventKind::Allocate), Some(Some(inner)));
        assert_eq!(events.finish(EventKind::Protect), Some(Some(outer)));
        assert_eq!(events.finish(EventKind::Protect), None);
    }

    #[test]
    fn mismatched_post_does_not_consume_outer_event() {
        let outer = MemoryRange {
            start: 0x1000,
            end: 0x2000,
        };
        let mut events = ThreadEvents::new();
        assert!(events.begin(EventKind::Protect, Some(outer)));

        assert_eq!(events.finish(EventKind::Allocate), None);
        assert_eq!(events.finish(EventKind::Protect), Some(Some(outer)));
    }

    #[test]
    fn suppressed_nested_event_is_consumed_without_losing_outer_event() {
        let mut events = ThreadEvents::new();
        let outer = MemoryRange {
            start: 0x1000,
            end: 0x2000,
        };
        let inner = MemoryRange {
            start: 0x3000,
            end: 0x4000,
        };
        assert!(events.begin(EventKind::Protect, Some(outer)));
        events.suppression_depth = 1;
        assert!(!events.begin(EventKind::Protect, Some(inner)));

        assert_eq!(events.finish(EventKind::Protect), None);
        events.suppression_depth = 0;
        assert_eq!(events.finish(EventKind::Protect), Some(Some(outer)));
    }
}
