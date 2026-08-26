use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicU32, Ordering};

use backend_aarch64::{Aarch64CompileOutput, CompileObserver, CompileRecord};
use runtime::context::GuestContext;
use runtime::execution::ExitTag;
use spin::{Mutex, Once};

use crate::abi::{CodeTarget, classify_code_target};
use crate::ntdll::PerfMapFile;

const PERF_MAP_PATH: [u16; 23] = [
    b'\\' as u16,
    b'?' as u16,
    b'?' as u16,
    b'\\' as u16,
    b'C' as u16,
    b':' as u16,
    b'\\' as u16,
    b'c' as u16,
    b'r' as u16,
    b'o' as u16,
    b's' as u16,
    b's' as u16,
    b'8' as u16,
    b'6' as u16,
    b'-' as u16,
    b'p' as u16,
    b'e' as u16,
    b'r' as u16,
    b'f' as u16,
    b'.' as u16,
    b'm' as u16,
    b'a' as u16,
    b'p' as u16,
];
const TRANSFER_LOG_PATH: [u16; 27] = [
    b'\\' as u16,
    b'?' as u16,
    b'?' as u16,
    b'\\' as u16,
    b'C' as u16,
    b':' as u16,
    b'\\' as u16,
    b'c' as u16,
    b'r' as u16,
    b'o' as u16,
    b's' as u16,
    b's' as u16,
    b'8' as u16,
    b'6' as u16,
    b'-' as u16,
    b't' as u16,
    b'r' as u16,
    b'a' as u16,
    b'n' as u16,
    b's' as u16,
    b'f' as u16,
    b'e' as u16,
    b'r' as u16,
    b'.' as u16,
    b'l' as u16,
    b'o' as u16,
    b'g' as u16,
];
const FLUSH_BYTES: usize = 4096;
const TRANSFER_RING_CAPACITY: usize = 4096;
static PERF_MAP: Once<Option<Arc<PerfMapObserver>>> = Once::new();
static TRANSFER_EVENT_BUDGET: AtomicU32 = AtomicU32::new(2048);

pub(crate) fn initialize(perf_map: bool, transfer_log: bool) -> Option<Arc<dyn CompileObserver>> {
    PERF_MAP
        .call_once(|| PerfMapObserver::new(perf_map, transfer_log).map(Arc::new))
        .as_ref()
        .map(|observer| Arc::clone(observer) as Arc<dyn CompileObserver>)
}

pub(crate) fn flush() {
    if let Some(observer) = PERF_MAP.get().and_then(Option::as_ref) {
        let mut state = observer.state.lock();
        state.flush();
        state.flush_transfer_ring();
    }
}

pub(crate) fn log_transfer_event(event: &[u8], values: &[u64]) {
    let Some(observer) = PERF_MAP.get().and_then(Option::as_ref) else {
        return;
    };
    if TRANSFER_EVENT_BUDGET
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |budget| {
            budget.checked_sub(1)
        })
        .is_err()
    {
        return;
    }
    observer.log_transfer_event(event, values);
}

pub(crate) fn transfer_log_enabled() -> bool {
    PERF_MAP
        .get()
        .and_then(Option::as_ref)
        .is_some_and(|observer| observer.state.lock().transfer_file.is_some())
}

pub(crate) fn log_thread_exit(thread_id: usize, context: &GuestContext) {
    if let Some(observer) = PERF_MAP.get().and_then(Option::as_ref) {
        observer.log_thread_exit(thread_id, context);
    }
}

pub(crate) struct PerfMapObserver {
    state: Mutex<State>,
}

struct State {
    file: Option<PerfMapFile>,
    buffer: Vec<u8>,
    transfer_file: Option<PerfMapFile>,
    transfer_buffer: Vec<u8>,
    transfer_ring: Vec<TransferRecord>,
    transfer_ring_next: usize,
}

#[derive(Copy, Clone)]
struct TransferRecord {
    event: u8,
    context: u64,
    source_rip: u64,
    target_rip: u64,
    exit_tag: u8,
    target_kind: u8,
    gpr: [u64; 16],
    rip: u64,
    rflags: u64,
}

impl State {
    fn flush(&mut self) {
        if !self.buffer.is_empty() {
            let buffer = core::mem::take(&mut self.buffer);
            if let Some(file) = &self.file {
                let _ = file.write(&buffer);
            }
            self.buffer = Vec::with_capacity(FLUSH_BYTES * 2);
        }
        self.flush_transfers();
    }

    fn flush_transfers(&mut self) {
        if self.transfer_buffer.is_empty() {
            return;
        }
        let buffer = core::mem::take(&mut self.transfer_buffer);
        if let Some(file) = &self.transfer_file {
            let _ = file.write(&buffer);
        }
        self.transfer_buffer = Vec::with_capacity(FLUSH_BYTES * 2);
    }

    fn push_transfer(&mut self, record: TransferRecord) {
        if self.transfer_ring.len() < TRANSFER_RING_CAPACITY {
            self.transfer_ring.push(record);
            return;
        }
        self.transfer_ring[self.transfer_ring_next] = record;
        self.transfer_ring_next = (self.transfer_ring_next + 1) % TRANSFER_RING_CAPACITY;
    }

    fn flush_transfer_ring(&mut self) {
        if self.transfer_file.is_none() || self.transfer_ring.is_empty() {
            return;
        }
        let len = self.transfer_ring.len();
        let start = (len == TRANSFER_RING_CAPACITY)
            .then_some(self.transfer_ring_next)
            .unwrap_or(0);
        for offset in 0..len {
            let record = self.transfer_ring[(start + offset) % len];
            self.transfer_buffer.extend_from_slice(match record.event {
                TRANSFER_EVENT_BREAK => b"break ",
                _ => b"miss ",
            });
            push_hex_padded(&mut self.transfer_buffer, record.context);
            self.transfer_buffer.push(b' ');
            push_hex_padded(&mut self.transfer_buffer, record.source_rip);
            self.transfer_buffer.push(b' ');
            push_hex_padded(&mut self.transfer_buffer, record.target_rip);
            self.transfer_buffer.push(b' ');
            push_hex(&mut self.transfer_buffer, u64::from(record.exit_tag));
            self.transfer_buffer.push(b' ');
            push_hex(&mut self.transfer_buffer, u64::from(record.target_kind));
            for value in record.gpr {
                self.transfer_buffer.push(b' ');
                push_hex_padded(&mut self.transfer_buffer, value);
            }
            self.transfer_buffer.push(b' ');
            push_hex_padded(&mut self.transfer_buffer, record.rip);
            self.transfer_buffer.push(b' ');
            push_hex_padded(&mut self.transfer_buffer, record.rflags);
            self.transfer_buffer.push(b'\n');
        }
        self.transfer_ring.clear();
        self.transfer_ring_next = 0;
        self.flush_transfers();
    }
}

const TRANSFER_EVENT_MISS: u8 = 0;
const TRANSFER_EVENT_BREAK: u8 = 1;
const TARGET_KIND_X64: u8 = 0;
const TARGET_KIND_ARM64EC: u8 = 1;

fn target_kind(address: u64) -> u8 {
    match classify_code_target(address) {
        CodeTarget::X64(_) => TARGET_KIND_X64,
        CodeTarget::Arm64Ec(_) => TARGET_KIND_ARM64EC,
    }
}

pub(crate) fn log_execution_break(native_target: u64, context: &GuestContext) {
    if let Some(observer) = PERF_MAP.get().and_then(Option::as_ref) {
        observer.log_execution_break(native_target, context);
    }
}

impl PerfMapObserver {
    pub(crate) fn new(perf_map: bool, transfer_log: bool) -> Option<Self> {
        let file = perf_map
            .then(|| PerfMapFile::create(&PERF_MAP_PATH))
            .flatten();
        let transfer_file = transfer_log
            .then(|| PerfMapFile::create(&TRANSFER_LOG_PATH))
            .flatten();
        if file.is_none() && transfer_file.is_none() {
            return None;
        }
        Some(Self {
            state: Mutex::new(State {
                file,
                buffer: Vec::with_capacity(FLUSH_BYTES * 2),
                transfer_file,
                transfer_buffer: Vec::with_capacity(FLUSH_BYTES * 2),
                transfer_ring: Vec::with_capacity(TRANSFER_RING_CAPACITY),
                transfer_ring_next: 0,
            }),
        })
    }

    fn log_transfer_event(&self, event: &[u8], values: &[u64]) {
        let mut state = self.state.lock();
        if state.transfer_file.is_none() {
            return;
        }
        state.transfer_buffer.extend_from_slice(event);
        for &value in values {
            state.transfer_buffer.push(b' ');
            push_hex_padded(&mut state.transfer_buffer, value);
        }
        state.transfer_buffer.push(b'\n');
        state.flush_transfers();
    }

    fn log_thread_exit(&self, thread_id: usize, context: &GuestContext) {
        let mut state = self.state.lock();
        if state.transfer_file.is_none() {
            return;
        }
        state.flush_transfer_ring();
        state.transfer_buffer.extend_from_slice(b"thread_exit ");
        push_hex_padded(&mut state.transfer_buffer, thread_id as u64);
        state.transfer_buffer.push(b' ');
        push_hex_padded(
            &mut state.transfer_buffer,
            core::ptr::from_ref(context) as u64,
        );
        for value in context.gpr {
            state.transfer_buffer.push(b' ');
            push_hex_padded(&mut state.transfer_buffer, value);
        }
        for value in [
            context.rip,
            context.reconstruct_rflags(),
            u64::from(context.runtime.exit.tag),
            context.runtime.exit.rip,
            context.runtime.exit.arg0,
            context.runtime.exit.arg1,
        ] {
            state.transfer_buffer.push(b' ');
            push_hex_padded(&mut state.transfer_buffer, value);
        }
        state.transfer_buffer.push(b'\n');
        state.flush_transfers();
    }

    fn log_execution_break(&self, native_target: u64, context: &GuestContext) {
        let mut state = self.state.lock();
        if state.transfer_file.is_none() {
            return;
        }
        let exit = context.runtime.exit;
        state.push_transfer(TransferRecord {
            event: TRANSFER_EVENT_BREAK,
            context: core::ptr::from_ref(context) as u64,
            source_rip: exit.rip,
            target_rip: native_target,
            exit_tag: exit.tag,
            target_kind: target_kind(context.rip),
            gpr: context.gpr,
            rip: context.rip,
            rflags: context.reconstruct_rflags(),
        });
    }
}

impl fmt::Debug for PerfMapObserver {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("PerfMapObserver")
    }
}

impl CompileObserver for PerfMapObserver {
    fn compiled(&self, _record: CompileRecord<'_>) {}

    fn published(&self, output: &Aarch64CompileOutput, entry_addr: u64) {
        if self.state.lock().file.is_none() {
            return;
        }
        let Some(code_bytes) = output
            .code_words()
            .len()
            .checked_mul(size_of::<u32>())
            .and_then(|size| u64::try_from(size).ok())
        else {
            return;
        };
        let mut state = self.state.lock();
        push_hex(&mut state.buffer, entry_addr);
        state.buffer.push(b' ');
        push_hex(&mut state.buffer, code_bytes);
        state.buffer.extend_from_slice(b" guest_");
        push_hex_padded(&mut state.buffer, output.guest_start);
        state.buffer.push(b'_');
        push_hex_padded(&mut state.buffer, output.guest_end);
        state.buffer.push(b'\n');
        if state.buffer.len() >= FLUSH_BYTES {
            state.flush();
        }
    }

    fn transfer_miss(
        &self,
        source_rip: u64,
        target_rip: u64,
        exit_tag: ExitTag,
        context: &GuestContext,
    ) {
        let mut state = self.state.lock();
        if state.transfer_file.is_none() {
            return;
        }
        state.push_transfer(TransferRecord {
            event: TRANSFER_EVENT_MISS,
            context: core::ptr::from_ref(context) as u64,
            source_rip,
            target_rip,
            exit_tag: exit_tag as u8,
            target_kind: target_kind(target_rip),
            gpr: context.gpr,
            rip: context.rip,
            rflags: context.reconstruct_rflags(),
        });
    }
}

fn push_hex(output: &mut Vec<u8>, value: u64) {
    let width = (16 - value.leading_zeros() as usize / 4).max(1);
    push_hex_width(output, value, width);
}

fn push_hex_padded(output: &mut Vec<u8>, value: u64) {
    push_hex_width(output, value, 16);
}

fn push_hex_width(output: &mut Vec<u8>, value: u64, width: usize) {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    for shift in (0..width).rev() {
        output.push(DIGITS[((value >> (shift * 4)) & 0xf) as usize]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_perf_map_hex() {
        let mut output = Vec::new();
        push_hex(&mut output, 0x12ab);
        output.push(b' ');
        push_hex_padded(&mut output, 0x34cd);
        assert_eq!(output, b"12ab 00000000000034cd");
    }
}
