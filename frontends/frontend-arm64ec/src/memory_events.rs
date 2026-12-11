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

const INLINE_PENDING_EVENTS: usize = 8;

#[derive(Copy, Clone, Debug)]
struct PendingEvent {
    kind: EventKind,
    range: Option<MemoryRange>,
    smc_pin: Option<MemoryRange>,
    suppressed: bool,
}

impl PendingEvent {
    const EMPTY: Self = Self {
        kind: EventKind::Allocate,
        range: None,
        smc_pin: None,
        suppressed: false,
    };
}

pub struct ThreadEvents {
    inline: [PendingEvent; INLINE_PENDING_EVENTS],
    inline_len: usize,
    overflow: Vec<PendingEvent>,
    suppression_depth: u32,
    cross_process_work: bool,
}

impl ThreadEvents {
    pub fn new() -> Self {
        Self {
            inline: [PendingEvent::EMPTY; INLINE_PENDING_EVENTS],
            inline_len: 0,
            overflow: Vec::new(),
            suppression_depth: 0,
            cross_process_work: false,
        }
    }

    fn begin(&mut self, kind: EventKind, range: Option<MemoryRange>) -> bool {
        let suppressed = self.suppression_depth != 0;
        let event = PendingEvent {
            kind,
            range,
            smc_pin: None,
            suppressed,
        };
        if self.inline_len < INLINE_PENDING_EVENTS && self.overflow.is_empty() {
            self.inline[self.inline_len] = event;
            self.inline_len += 1;
        } else {
            self.overflow.push(event);
        }
        !suppressed
    }

    fn mark_smc_pin(&mut self, kind: EventKind, range: MemoryRange) {
        if let Some(last) = self.overflow.last_mut() {
            if last.kind == kind && !last.suppressed {
                last.smc_pin = Some(range);
            }
            return;
        }
        if self.inline_len != 0 {
            let last = &mut self.inline[self.inline_len - 1];
            if last.kind == kind && !last.suppressed {
                last.smc_pin = Some(range);
            }
        }
    }

    fn finish_event(&mut self, kind: EventKind) -> Option<PendingEvent> {
        if let Some(last) = self.overflow.last() {
            if last.kind != kind {
                return None;
            }
            return self.overflow.pop();
        }
        if self.inline_len == 0 {
            return None;
        }
        let pending = self.inline[self.inline_len - 1];
        if pending.kind != kind {
            return None;
        }
        self.inline_len -= 1;
        Some(pending)
    }

    fn finish(&mut self, kind: EventKind) -> Option<Option<MemoryRange>> {
        self.finish_event(kind)
            .and_then(|pending| (!pending.suppressed).then_some(pending.range))
    }

    fn finish_with_smc_pin(&mut self, kind: EventKind) -> (Option<Option<MemoryRange>>, Option<MemoryRange>) {
        match self.finish_event(kind) {
            Some(pending) if !pending.suppressed => (Some(pending.range), pending.smc_pin),
            _ => (None, None),
        }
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

pub fn is_cross_process_work() -> bool {
    current_events().is_some_and(|events| events.cross_process_work)
}

pub fn process_cross_process_work(process: impl FnOnce()) {
    let events = current_events().map_or(core::ptr::null_mut(), core::ptr::from_mut);
    let previous = unsafe { events.as_mut() }
        .is_some_and(|events| core::mem::replace(&mut events.cross_process_work, true));
    process();
    if let Some(events) = unsafe { events.as_mut() } {
        events.cross_process_work = previous;
    }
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

pub fn mark_smc_pin(kind: EventKind, range: MemoryRange) {
    if let Some(events) = current_events() {
        events.mark_smc_pin(kind, range);
    }
}

pub fn has_current_events() -> bool {
    current_events().is_some()
}

pub fn finish(kind: EventKind) -> Option<Option<MemoryRange>> {
    let events = current_events()?;
    events.finish(kind)
}

pub fn finish_with_smc_pin(kind: EventKind) -> (Option<Option<MemoryRange>>, Option<MemoryRange>) {
    let Some(events) = current_events() else {
        return (None, None);
    };
    events.finish_with_smc_pin(kind)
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

    #[test]
    fn deeply_nested_events_overflow_and_unwind_in_lifo_order() {
        let mut events = ThreadEvents::new();
        for i in 0..12_u64 {
            let range = MemoryRange {
                start: (i + 1) * 0x1000,
                end: (i + 2) * 0x1000,
            };
            assert!(events.begin(EventKind::Protect, Some(range)));
        }
        for i in (0..12_u64).rev() {
            let expected = MemoryRange {
                start: (i + 1) * 0x1000,
                end: (i + 2) * 0x1000,
            };
            assert_eq!(events.finish(EventKind::Protect), Some(Some(expected)));
        }
        assert_eq!(events.finish(EventKind::Protect), None);
    }

    #[test]
    fn smc_pin_marks_and_pairs_across_nested_and_overflow_events() {
        let mut events = ThreadEvents::new();
        for i in 0..10_u64 {
            let range = MemoryRange {
                start: (i + 1) * 0x1000,
                end: (i + 2) * 0x1000,
            };
            assert!(events.begin(EventKind::Protect, Some(range)));
            if i % 2 == 0 {
                events.mark_smc_pin(EventKind::Protect, range);
            }
        }
        for i in (0..10_u64).rev() {
            let range = MemoryRange {
                start: (i + 1) * 0x1000,
                end: (i + 2) * 0x1000,
            };
            let expected_smc = (i % 2 == 0).then_some(range);
            assert_eq!(events.finish_with_smc_pin(EventKind::Protect), (Some(Some(range)), expected_smc));
        }
        assert_eq!(events.finish_with_smc_pin(EventKind::Protect), (None, None));
    }

    #[test]
    fn suppressed_or_non_protect_events_ignore_smc_pin_mark() {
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
        events.mark_smc_pin(EventKind::Protect, outer);

        assert!(events.begin(EventKind::Allocate, Some(inner)));
        events.mark_smc_pin(EventKind::Protect, inner);
        assert_eq!(events.finish_with_smc_pin(EventKind::Protect), (None, None));
        assert_eq!(events.finish(EventKind::Allocate), Some(Some(inner)));

        events.suppression_depth = 1;
        assert!(!events.begin(EventKind::Protect, Some(inner)));
        events.mark_smc_pin(EventKind::Protect, inner);
        assert_eq!(events.finish_with_smc_pin(EventKind::Protect), (None, None));
        events.suppression_depth = 0;

        assert_eq!(events.finish_with_smc_pin(EventKind::Protect), (Some(Some(outer)), Some(outer)));
    }
}
