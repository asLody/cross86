use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::sync::atomic::{AtomicU32, Ordering};

use backend_aarch64::{Aarch64CompileOutput, CompileObserver, CompileRecord};
use runtime::code::CompiledBlock;
use runtime::context::{Gpr, GuestContext};
use runtime::execution::ExitTag;
use spin::{Mutex, Once};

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
// The failing path is a chain of tiny obfuscated blocks. These are dynamic
// block-entry targets whose incoming edges reveal where the inherited flags came from.
const WATCHED_TRANSFER_TARGETS: &[u64] = &[0x3b86_5387, 0x3b70_2120];
const WATCHED_CODE_START: u64 = 0x3b86_5300;
const WATCHED_CODE_END: u64 = 0x3b86_5389;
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
        observer.state.lock().flush();
    }
}

pub(crate) fn log_transfer_event(event: &[u8], values: &[u64]) {
    if TRANSFER_EVENT_BUDGET
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |budget| {
            budget.checked_sub(1)
        })
        .is_err()
    {
        return;
    }
    if let Some(observer) = PERF_MAP.get().and_then(Option::as_ref) {
        observer.log_transfer_event(event, values);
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
            }),
        })
    }

    fn log_watched_block(&self, event: &[u8], start: u64, end: u64) {
        if end <= WATCHED_CODE_START || start >= WATCHED_CODE_END {
            return;
        }
        let mut state = self.state.lock();
        if state.transfer_file.is_none() {
            return;
        }
        state.transfer_buffer.extend_from_slice(event);
        state.transfer_buffer.push(b' ');
        push_hex_padded(&mut state.transfer_buffer, start);
        state.transfer_buffer.push(b' ');
        push_hex_padded(&mut state.transfer_buffer, end);
        state.transfer_buffer.push(b'\n');
        state.flush_transfers();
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
}

impl fmt::Debug for PerfMapObserver {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("PerfMapObserver")
    }
}

impl CompileObserver for PerfMapObserver {
    fn compiled(&self, record: CompileRecord<'_>) {
        self.log_watched_block(
            b"compile",
            record.output.guest_start,
            record.output.guest_end,
        );
    }

    fn invalidated(&self, block: CompiledBlock) {
        self.log_watched_block(b"invalidate", block.guest_start, block.guest_end);
    }

    fn republished(&self, block: CompiledBlock) {
        self.log_watched_block(b"republish", block.guest_start, block.guest_end);
    }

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
        let bad_indirect_target =
            exit_tag == ExitTag::Indirect && (0x5482_0000..0x5583_0000).contains(&target_rip);
        let entering_watched_target = WATCHED_TRANSFER_TARGETS.contains(&target_rip);
        if !bad_indirect_target && !entering_watched_target {
            return;
        }
        let mut state = self.state.lock();
        if state.transfer_file.is_none() {
            return;
        }
        if entering_watched_target {
            state.transfer_buffer.extend_from_slice(b"incoming ");
            push_hex(&mut state.transfer_buffer, source_rip);
            state.transfer_buffer.push(b' ');
            push_hex(&mut state.transfer_buffer, target_rip);
            state.transfer_buffer.push(b' ');
            push_hex(&mut state.transfer_buffer, exit_tag as u64);
            for value in context.gpr {
                state.transfer_buffer.push(b' ');
                push_hex_padded(&mut state.transfer_buffer, value);
            }
            state.transfer_buffer.push(b' ');
            push_hex_padded(&mut state.transfer_buffer, context.rip);
            state.transfer_buffer.push(b' ');
            push_hex_padded(&mut state.transfer_buffer, context.reconstruct_rflags());
            state.transfer_buffer.push(b'\n');
            state.flush_transfers();
            return;
        }
        let rsp = context.gpr[Gpr::Rsp.index()];
        let return_slot = unsafe {
            // SAFETY: the triggering sequence just read this mapped guest stack slot.
            (rsp.wrapping_sub(8) as *const u64).read_unaligned()
        };
        push_hex(&mut state.transfer_buffer, source_rip);
        state.transfer_buffer.push(b' ');
        push_hex(&mut state.transfer_buffer, target_rip);
        state.transfer_buffer.push(b' ');
        push_hex(&mut state.transfer_buffer, exit_tag as u64);
        for value in context.gpr {
            state.transfer_buffer.push(b' ');
            push_hex_padded(&mut state.transfer_buffer, value);
        }
        state.transfer_buffer.push(b' ');
        push_hex_padded(&mut state.transfer_buffer, context.rip);
        state.transfer_buffer.push(b' ');
        push_hex_padded(&mut state.transfer_buffer, context.reconstruct_rflags());
        state.transfer_buffer.push(b' ');
        push_hex_padded(&mut state.transfer_buffer, return_slot);
        state.transfer_buffer.push(b'\n');
        // This is a terminal diagnostic condition. Flush the single record now so a
        // crashing or externally terminated process cannot lose the only evidence.
        state.flush_transfers();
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
