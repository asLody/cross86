use core::sync::atomic::{AtomicU32, Ordering};

use runtime::frontend::GuestMode;

use crate::{LinuxProcess, LinuxThread, MappingPerms, hostcalls};

const ROBUST_LIST_LIMIT: usize = 2048;
const ROBUST_LIST_PI_FLAG: u64 = 1;
const FUTEX_WAITERS: u32 = 0x8000_0000;
const FUTEX_OWNER_DIED: u32 = 0x4000_0000;
const FUTEX_TID_MASK: u32 = 0x3fff_ffff;
const ROBUST_HEAD32_LEN: u64 = 12;
const ROBUST_HEAD64_LEN: u64 = 24;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum GuestRobustListAbi {
    X86,
    X86_64,
}

impl GuestRobustListAbi {
    fn for_process(process: &LinuxProcess) -> Self {
        Self::for_mode(process.guest_mode())
    }

    pub(crate) const fn for_mode(mode: GuestMode) -> Self {
        match mode {
            GuestMode::X86 => Self::X86,
            GuestMode::X86_64 => Self::X86_64,
        }
    }

    pub(crate) const fn head_len(self) -> u64 {
        match self {
            Self::X86 => ROBUST_HEAD32_LEN,
            Self::X86_64 => ROBUST_HEAD64_LEN,
        }
    }

    pub(crate) const fn uses_host_layout(self) -> bool {
        matches!(self, Self::X86_64) && core::mem::size_of::<usize>() == 8
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg(not(test))]
struct HostRobustListHead {
    next: usize,
    futex_offset: isize,
    list_op_pending: usize,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct GuestRobustListHead {
    next: u64,
    futex_offset: i64,
    list_op_pending: u64,
}

pub(crate) fn cleanup_exiting_thread(process: &LinuxProcess, thread: &LinuxThread) {
    unregister_host_robust_list();

    let Some(head_addr) = thread.robust_list_head() else {
        return;
    };
    let abi = GuestRobustListAbi::for_process(process);
    if thread.robust_list_len() < abi.head_len() {
        return;
    }

    let Ok(head) = read_head(process, abi, head_addr) else {
        return;
    };
    let exiting_tid = thread.identity().tid as u32;
    let (pending_addr, pending_is_pi) = decode_entry_pointer(head.list_op_pending);
    let (mut next, mut is_pi) = decode_entry_pointer(head.next);
    let mut walked = 0;

    while next != 0 && next != head_addr && walked < ROBUST_LIST_LIMIT {
        let entry_addr = next;
        let entry_is_pi = is_pi;
        let raw_next = match read_next(process, abi, entry_addr) {
            Ok(value) => value,
            Err(()) => break,
        };
        (next, is_pi) = decode_entry_pointer(raw_next);
        if entry_addr != pending_addr {
            handle_entry(
                process,
                exiting_tid,
                entry_addr,
                head.futex_offset,
                entry_is_pi,
                false,
            );
        }
        walked += 1;
    }

    if pending_addr != 0 && pending_addr != head_addr {
        handle_entry(
            process,
            exiting_tid,
            pending_addr,
            head.futex_offset,
            pending_is_pi,
            true,
        );
    }
}

fn decode_entry_pointer(raw: u64) -> (u64, bool) {
    (raw & !ROBUST_LIST_PI_FLAG, (raw & ROBUST_LIST_PI_FLAG) != 0)
}

fn unregister_host_robust_list() {
    #[cfg(test)]
    {
        return;
    }

    #[cfg(not(test))]
    {
        let _ = hostcalls::set_robust_list(
            core::ptr::null_mut(),
            core::mem::size_of::<HostRobustListHead>(),
        );
    }
}

fn handle_entry(
    process: &LinuxProcess,
    exiting_tid: u32,
    entry_addr: u64,
    futex_offset: i64,
    is_pi: bool,
    pending_op: bool,
) {
    let Some(futex_addr) = entry_addr.checked_add_signed(futex_offset) else {
        return;
    };
    if (futex_addr & 3) != 0 {
        return;
    }
    let wake_host = process
        .with_host_memory_range(
            futex_addr,
            4,
            MappingPerms::READ | MappingPerms::WRITE,
            |host_addr| {
                let atomic = unsafe { &*(host_addr as usize as *const AtomicU32) };
                if mark_owner_died_atomic(atomic, exiting_tid, is_pi, pending_op, |_| {}) {
                    Some(host_addr)
                } else {
                    None
                }
            },
        )
        .ok()
        .flatten();

    if let Some(host_addr) = wake_host {
        let _ = hostcalls::futex_wake_one(host_addr as usize as *mut u32);
    }
}

fn mark_owner_died_atomic(
    atomic: &AtomicU32,
    exiting_tid: u32,
    is_pi: bool,
    pending_op: bool,
    mut on_before_cas: impl FnMut(u32),
) -> bool {
    let mut uval = atomic.load(Ordering::Acquire);
    loop {
        if pending_op && !is_pi && (uval & FUTEX_TID_MASK) == 0 {
            return true;
        }
        if (uval & FUTEX_TID_MASK) != exiting_tid {
            return false;
        }
        on_before_cas(uval);
        let nval = (uval & FUTEX_WAITERS) | FUTEX_OWNER_DIED;
        match atomic.compare_exchange_weak(uval, nval, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return !is_pi && (uval & FUTEX_WAITERS) != 0,
            Err(observed) => uval = observed,
        }
    }
}

fn le_u64(bytes: &[u8]) -> u64 {
    let mut word = [0_u8; 8];
    word.copy_from_slice(bytes);
    u64::from_le_bytes(word)
}

fn le_u32(bytes: &[u8]) -> u32 {
    let mut word = [0_u8; 4];
    word.copy_from_slice(bytes);
    u32::from_le_bytes(word)
}

fn read_head(
    process: &LinuxProcess,
    abi: GuestRobustListAbi,
    guest_addr: u64,
) -> Result<GuestRobustListHead, ()> {
    match abi {
        GuestRobustListAbi::X86 => read_head32(process, guest_addr),
        GuestRobustListAbi::X86_64 => read_head64(process, guest_addr),
    }
}

fn read_head32(process: &LinuxProcess, guest_addr: u64) -> Result<GuestRobustListHead, ()> {
    let mut bytes = [0_u8; ROBUST_HEAD32_LEN as usize];
    process
        .read_memory(guest_addr, &mut bytes)
        .map_err(|_| ())?;
    Ok(GuestRobustListHead {
        next: u64::from(le_u32(&bytes[0..4])),
        futex_offset: i64::from(le_u32(&bytes[4..8]) as i32),
        list_op_pending: u64::from(le_u32(&bytes[8..12])),
    })
}

fn read_head64(process: &LinuxProcess, guest_addr: u64) -> Result<GuestRobustListHead, ()> {
    let mut bytes = [0_u8; ROBUST_HEAD64_LEN as usize];
    process
        .read_memory(guest_addr, &mut bytes)
        .map_err(|_| ())?;
    Ok(GuestRobustListHead {
        next: le_u64(&bytes[0..8]),
        futex_offset: le_u64(&bytes[8..16]) as i64,
        list_op_pending: le_u64(&bytes[16..24]),
    })
}

fn read_next(process: &LinuxProcess, abi: GuestRobustListAbi, guest_addr: u64) -> Result<u64, ()> {
    match abi {
        GuestRobustListAbi::X86 => read_u32(process, guest_addr).map(u64::from),
        GuestRobustListAbi::X86_64 => read_u64(process, guest_addr),
    }
}

fn read_u64(process: &LinuxProcess, guest_addr: u64) -> Result<u64, ()> {
    let mut bytes = [0_u8; 8];
    process
        .read_memory(guest_addr, &mut bytes)
        .map_err(|_| ())?;
    Ok(u64::from_le_bytes(bytes))
}

fn read_u32(process: &LinuxProcess, guest_addr: u64) -> Result<u32, ()> {
    let mut bytes = [0_u8; 4];
    process
        .read_memory(guest_addr, &mut bytes)
        .map_err(|_| ())?;
    Ok(u32::from_le_bytes(bytes))
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MappingPerms, thread::LinuxThreadIdentity};
    use runtime::frontend::GuestMode;

    #[test]
    fn cleanup_marks_owned_mutex_owner_died() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let base = process
            .map_anonymous(
                Some(0x4701_0000),
                0x1000,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("map failed: {err}"));

        let head_addr = base;
        let futex_addr = base + 0x20;
        let entry_addr = base + 0x40;
        let futex_offset = futex_addr as i64 - entry_addr as i64;

        process
            .write_memory(head_addr, &entry_addr.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.next write failed: {err}"));
        process
            .write_memory(head_addr + 8, &futex_offset.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.offset write failed: {err}"));
        process
            .write_memory(head_addr + 16, &0_u64.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.pending write failed: {err}"));
        process
            .write_memory(entry_addr, &head_addr.to_le_bytes())
            .unwrap_or_else(|err| panic!("entry.next write failed: {err}"));
        process
            .write_memory(futex_addr, &77_u32.to_le_bytes())
            .unwrap_or_else(|err| panic!("futex write failed: {err}"));

        let mut thread = process.new_thread();
        thread.set_identity(LinuxThreadIdentity { pid: 77, tid: 77 });
        thread.set_robust_list(Some(head_addr), ROBUST_HEAD64_LEN);

        cleanup_exiting_thread(&process, &thread);

        let futex = read_u32(&process, futex_addr).unwrap_or_else(|_| panic!("futex read failed"));
        assert_eq!(futex, FUTEX_OWNER_DIED);
    }

    #[test]
    fn cleanup_decodes_i386_robust_list() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let base = process
            .map_anonymous(
                Some(0x4702_0000),
                0x1000,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("map failed: {err}"));

        let head_addr = base;
        let futex_addr = base + 0x20;
        let entry_addr = base + 0x40;
        let futex_offset = futex_addr as i32 - entry_addr as i32;

        process
            .write_memory(head_addr, &(entry_addr as u32).to_le_bytes())
            .unwrap_or_else(|err| panic!("head.next write failed: {err}"));
        process
            .write_memory(head_addr + 4, &futex_offset.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.offset write failed: {err}"));
        process
            .write_memory(head_addr + 8, &0_u32.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.pending write failed: {err}"));
        process
            .write_memory(entry_addr, &(head_addr as u32).to_le_bytes())
            .unwrap_or_else(|err| panic!("entry.next write failed: {err}"));
        process
            .write_memory(futex_addr, &77_u32.to_le_bytes())
            .unwrap_or_else(|err| panic!("futex write failed: {err}"));

        let mut thread = process.new_thread();
        thread.set_identity(LinuxThreadIdentity { pid: 77, tid: 77 });
        thread.set_robust_list(Some(head_addr), ROBUST_HEAD32_LEN);

        cleanup_exiting_thread(&process, &thread);

        let futex = read_u32(&process, futex_addr).unwrap_or_else(|_| panic!("futex read failed"));
        assert_eq!(futex, FUTEX_OWNER_DIED);
    }

    #[test]
    fn cleanup_walks_pi_entry_followed_by_normal_entry() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let base = process
            .map_anonymous(
                Some(0x4703_0000),
                0x1000,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("map failed: {err}"));

        let head_addr = base;
        let pi_futex = base + 0x20;
        let pi_entry = base + 0x40;
        let normal_futex = base + 0x60;
        let normal_entry = base + 0x80;
        let futex_offset = -0x20_i64;

        let tagged_pi = pi_entry | ROBUST_LIST_PI_FLAG;
        process
            .write_memory(head_addr, &tagged_pi.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.next write failed: {err}"));
        process
            .write_memory(head_addr + 8, &futex_offset.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.offset write failed: {err}"));
        process
            .write_memory(head_addr + 16, &0_u64.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.pending write failed: {err}"));
        process
            .write_memory(pi_entry, &normal_entry.to_le_bytes())
            .unwrap_or_else(|err| panic!("pi_entry.next write failed: {err}"));
        process
            .write_memory(normal_entry, &head_addr.to_le_bytes())
            .unwrap_or_else(|err| panic!("normal_entry.next write failed: {err}"));
        process
            .write_memory(pi_futex, &77_u32.to_le_bytes())
            .unwrap_or_else(|err| panic!("pi futex write failed: {err}"));
        process
            .write_memory(normal_futex, &77_u32.to_le_bytes())
            .unwrap_or_else(|err| panic!("normal futex write failed: {err}"));

        let mut thread = process.new_thread();
        thread.set_identity(LinuxThreadIdentity { pid: 77, tid: 77 });
        thread.set_robust_list(Some(head_addr), ROBUST_HEAD64_LEN);

        cleanup_exiting_thread(&process, &thread);

        let pi_word = read_u32(&process, pi_futex).unwrap_or_else(|_| panic!("pi read failed"));
        let normal_word =
            read_u32(&process, normal_futex).unwrap_or_else(|_| panic!("normal read failed"));
        assert_eq!(pi_word, FUTEX_OWNER_DIED);
        assert_eq!(normal_word, FUTEX_OWNER_DIED);
    }

    #[test]
    fn atomic_owner_died_preserves_concurrent_waiters_and_requests_wake() {
        let word = AtomicU32::new(77);
        let mut injected = false;
        let should_wake = mark_owner_died_atomic(&word, 77, false, false, |_| {
            if !injected {
                injected = true;
                word.store(77 | FUTEX_WAITERS, Ordering::Release);
            }
        });

        assert!(should_wake);
        assert_eq!(word.load(Ordering::Acquire), FUTEX_WAITERS | FUTEX_OWNER_DIED);

        let pi_word = AtomicU32::new(77 | FUTEX_WAITERS);
        let pi_wake = mark_owner_died_atomic(&pi_word, 77, true, false, |_| {});
        assert!(!pi_wake);
        assert_eq!(
            pi_word.load(Ordering::Acquire),
            FUTEX_WAITERS | FUTEX_OWNER_DIED
        );
    }

    #[test]
    fn pending_non_pi_owner_zero_requests_wake_and_preserves_word() {
        for initial in [0_u32, FUTEX_WAITERS] {
            let word = AtomicU32::new(initial);
            let should_wake = mark_owner_died_atomic(&word, 77, false, true, |_| {});
            assert!(should_wake);
            assert_eq!(word.load(Ordering::Acquire), initial);

            let non_pending = AtomicU32::new(initial);
            assert!(!mark_owner_died_atomic(&non_pending, 77, false, false, |_| {}));
            assert_eq!(non_pending.load(Ordering::Acquire), initial);

            let pi_pending = AtomicU32::new(initial);
            assert!(!mark_owner_died_atomic(&pi_pending, 77, true, true, |_| {}));
            assert_eq!(pi_pending.load(Ordering::Acquire), initial);
        }

        let other_owner = AtomicU32::new(88 | FUTEX_WAITERS);
        assert!(!mark_owner_died_atomic(&other_owner, 77, false, true, |_| {}));
        assert_eq!(other_owner.load(Ordering::Acquire), 88 | FUTEX_WAITERS);
    }

    #[test]
    fn cleanup_pending_unlocked_mutex_preserves_zero_word() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let base = process
            .map_anonymous(
                Some(0x4704_0000),
                0x1000,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("map failed: {err}"));

        let head_addr = base;
        let futex_addr = base + 0x20;
        let entry_addr = base + 0x40;
        let futex_offset = futex_addr as i64 - entry_addr as i64;

        process
            .write_memory(head_addr, &head_addr.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.next write failed: {err}"));
        process
            .write_memory(head_addr + 8, &futex_offset.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.offset write failed: {err}"));
        process
            .write_memory(head_addr + 16, &entry_addr.to_le_bytes())
            .unwrap_or_else(|err| panic!("head.pending write failed: {err}"));
        process
            .write_memory(futex_addr, &0_u32.to_le_bytes())
            .unwrap_or_else(|err| panic!("futex write failed: {err}"));

        let mut thread = process.new_thread();
        thread.set_identity(LinuxThreadIdentity { pid: 77, tid: 77 });
        thread.set_robust_list(Some(head_addr), ROBUST_HEAD64_LEN);

        cleanup_exiting_thread(&process, &thread);

        let futex = read_u32(&process, futex_addr).unwrap_or_else(|_| panic!("futex read failed"));
        assert_eq!(futex, 0);
    }
}
