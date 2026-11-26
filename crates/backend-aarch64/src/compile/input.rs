use alloc::vec::Vec;

use runtime::compile::{CodeImage, CodeSource};
use runtime::memory::{ExecutableRange, FrontendMemoryError};
use runtime::sync::SpinMutex;
use translation_trace::{AddressRange, FrontendEvent, MemoryError};

pub(super) struct InputRecorder<'a> {
    source: &'a dyn CodeSource,
    events: SpinMutex<Vec<FrontendEvent>>,
}

impl<'a> InputRecorder<'a> {
    pub(super) fn new(source: &'a dyn CodeSource) -> Self {
        Self {
            source,
            events: SpinMutex::new(Vec::new()),
        }
    }

    pub(super) fn into_events(self) -> Vec<FrontendEvent> {
        self.events.into_inner()
    }
}

impl CodeSource for InputRecorder<'_> {
    fn reuse_translation_at(&self, guest_rip: u64) -> bool {
        let reusable = self.source.reuse_translation_at(guest_rip);
        self.events.lock().push(FrontendEvent::ReuseTranslation {
            guest_rip,
            reusable,
        });
        reusable
    }

    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let result = self.source.query_executable_range(guest_rip);
        self.events.lock().push(FrontendEvent::ExecutableRange {
            guest_rip,
            result: result
                .map(|range| AddressRange {
                    start: range.start,
                    end: range.end,
                })
                .map_err(memory_error),
        });
        result
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        let result = self.source.read_code(guest_rip, dst);
        self.events.lock().push(FrontendEvent::CodeRead {
            guest_rip,
            result: result.map(|()| dst.to_vec()).map_err(memory_error),
        });
        result
    }

    #[inline]
    fn code_image(&self, guest_address: u64) -> Option<CodeImage> {
        self.source.code_image(guest_address)
    }

    #[inline]
    fn classify_static_target(&self, guest_rip: u64) -> runtime::compile::StaticTarget {
        self.source.classify_static_target(guest_rip)
    }

    fn has_memory_order_overrides(&self) -> bool {
        self.source.has_memory_order_overrides()
    }

    fn memory_order_override(&self, guest_rip: u64) -> runtime::compile::MemoryOrderOverride {
        let order = self.source.memory_order_override(guest_rip);
        self.events.lock().push(FrontendEvent::MemoryOrder {
            guest_rip,
            order: trace_memory_order_override(order),
        });
        order
    }

    fn fill_memory_order_overrides(
        &self,
        guest_rips: &[u64],
        out: &mut [runtime::compile::MemoryOrderOverride],
    ) {
        self.source.fill_memory_order_overrides(guest_rips, out);
        let mut events = self.events.lock();
        for (&guest_rip, &order) in guest_rips.iter().zip(out.iter()) {
            events.push(FrontendEvent::MemoryOrder {
                guest_rip,
                order: trace_memory_order_override(order),
            });
        }
    }
}

const fn trace_memory_order_override(
    order: runtime::compile::MemoryOrderOverride,
) -> translation_trace::MemoryOrderOverride {
    match order {
        runtime::compile::MemoryOrderOverride::Inherit => {
            translation_trace::MemoryOrderOverride::Inherit
        }
        runtime::compile::MemoryOrderOverride::Relaxed => {
            translation_trace::MemoryOrderOverride::Relaxed
        }
        runtime::compile::MemoryOrderOverride::Ordered => {
            translation_trace::MemoryOrderOverride::Ordered
        }
    }
}

const fn memory_error(error: FrontendMemoryError) -> MemoryError {
    match error {
        FrontendMemoryError::Unmapped => MemoryError::Unmapped,
        FrontendMemoryError::NotExecutable => MemoryError::NotExecutable,
        FrontendMemoryError::Fault => MemoryError::Fault,
    }
}
