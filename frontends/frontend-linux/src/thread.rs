use alloc::collections::BTreeMap;
use alloc::vec::Vec;
use core::mem::size_of;

use runtime::frontend::{FrontendThread, SegmentDescriptor};

use runtime::context::{Gpr, GuestContext, SEGMENT_BASE_DIRTY_FS, SEGMENT_BASE_DIRTY_GS};

use crate::{
    LinuxCloneRequest, LinuxProcess, abi::GuestX64Stack, hostcalls,
    seccomp::SeccompThreadStateHandle, signal::SavedSignalFrame,
};

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum SegmentBaseRegister {
    Fs,
    Gs,
}

pub(crate) const LDT_ENTRY_COUNT: usize = 8192;
pub(crate) const LDT_ENTRY_SIZE: usize = size_of::<u64>();

const LDT_SELECTOR_TABLE_INDICATOR: u16 = 1 << 2;
const SEGMENT_DESCRIPTOR_PRESENT: u64 = 1 << 47;

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct LinuxThreadIdentity {
    pub pid: u64,
    pub tid: u64,
}

#[derive(Clone, Debug, Default)]
pub struct LinuxThread {
    identity: LinuxThreadIdentity,
    fs_base: u64,
    gs_base: u64,
    child_tid_on_start: Option<u64>,
    clear_child_tid: Option<u64>,
    robust_list_head: Option<u64>,
    robust_list_len: u64,
    guest_signal_stack: GuestX64Stack,
    guest_signal_stack_active: bool,
    signal_mask: u64,
    synced_host_signal_mask: u64,
    personality: u32,
    selector_bases: BTreeMap<(SegmentBaseRegister, u16), u64>,
    gdt_entries: BTreeMap<usize, u64>,
    ldt_entries: Vec<u64>,
    seccomp: SeccompThreadStateHandle,
    signal_frames: Vec<SavedSignalFrame>,
    next_signal_cookie: u64,
    pub(crate) activity: Option<alloc::sync::Arc<crate::fault::GuestActivity>>,
}

impl LinuxThread {
    #[must_use]
    pub fn new() -> Self {
        let signal_mask = capture_host_signal_mask();
        Self {
            identity: LinuxThreadIdentity::current(),
            signal_mask,
            synced_host_signal_mask: signal_mask,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn identity(&self) -> LinuxThreadIdentity {
        self.identity
    }

    pub fn set_identity(&mut self, identity: LinuxThreadIdentity) {
        self.identity = identity;
    }

    pub fn refresh_identity_from_host(&mut self) {
        self.identity = LinuxThreadIdentity::current();
        let signal_mask = capture_host_signal_mask();
        self.signal_mask = signal_mask;
        self.synced_host_signal_mask = signal_mask;
    }

    #[must_use]
    pub fn fs_base(&self) -> u64 {
        self.fs_base
    }

    pub fn set_fs_base(&mut self, fs_base: u64) {
        self.fs_base = fs_base;
    }

    #[must_use]
    pub fn gs_base(&self) -> u64 {
        self.gs_base
    }

    pub fn set_gs_base(&mut self, gs_base: u64) {
        self.gs_base = gs_base;
    }

    pub fn sync_segment_bases_from_guest(&mut self, guest_context: &GuestContext) {
        self.sync_segment_bases_from_guest_for_mode(
            guest_context,
            runtime::frontend::GuestMode::X86_64,
        );
    }

    pub fn sync_segment_bases_from_guest_for_mode(
        &mut self,
        guest_context: &GuestContext,
        _guest_mode: runtime::frontend::GuestMode,
    ) {
        if guest_context.segment_base_dirty & SEGMENT_BASE_DIRTY_FS == 0 {
            if guest_context.fs == 0 {
                self.fs_base = guest_context.fs_base;
            }
        }
        if guest_context.segment_base_dirty & SEGMENT_BASE_DIRTY_GS == 0 {
            if guest_context.gs == 0 {
                self.gs_base = guest_context.gs_base;
            }
        }
    }

    #[must_use]
    pub fn child_tid_on_start(&self) -> Option<u64> {
        self.child_tid_on_start
    }

    pub fn set_child_tid_on_start(&mut self, child_tid_on_start: Option<u64>) {
        self.child_tid_on_start = child_tid_on_start;
    }

    #[must_use]
    pub fn clear_child_tid(&self) -> Option<u64> {
        self.clear_child_tid
    }

    pub fn set_clear_child_tid(&mut self, clear_child_tid: Option<u64>) {
        self.clear_child_tid = clear_child_tid;
    }

    #[must_use]
    pub fn robust_list_head(&self) -> Option<u64> {
        self.robust_list_head
    }

    pub fn set_robust_list(&mut self, head: Option<u64>, len: u64) {
        self.robust_list_head = head;
        self.robust_list_len = len;
    }

    #[must_use]
    pub fn robust_list_len(&self) -> u64 {
        self.robust_list_len
    }

    #[must_use]
    pub fn guest_signal_stack(&self) -> GuestX64Stack {
        self.guest_signal_stack
    }

    pub fn set_guest_signal_stack(&mut self, guest_signal_stack: GuestX64Stack) {
        self.guest_signal_stack = guest_signal_stack;
    }

    #[must_use]
    pub fn guest_signal_stack_active(&self) -> bool {
        self.guest_signal_stack_active
    }

    pub fn set_guest_signal_stack_active(&mut self, active: bool) {
        self.guest_signal_stack_active = active;
    }

    pub(crate) fn push_signal_frame(&mut self, mut frame: SavedSignalFrame) -> u64 {
        self.next_signal_cookie = self.next_signal_cookie.wrapping_add(1);
        if self.next_signal_cookie == 0 {
            self.next_signal_cookie = 1;
        }
        let cookie = self.next_signal_cookie ^ 0x51a7_9e37_79b9_7f4a;
        let cookie = if cookie == 0 { 1 } else { cookie };
        frame.cookie = cookie;
        if self.signal_frames.len() >= 256 {
            self.signal_frames.remove(0);
        }
        self.signal_frames.push(frame);
        cookie
    }

    pub(crate) fn take_signal_frame(&mut self, cookie: u64) -> Option<SavedSignalFrame> {
        if cookie == 0 {
            return None;
        }
        let index = self
            .signal_frames
            .iter()
            .rposition(|frame| frame.cookie == cookie)?;
        Some(self.signal_frames.remove(index))
    }

    #[must_use]
    pub fn guest_signal_stack_contains(&self, guest_rsp: u64) -> bool {
        let stack = self.guest_signal_stack;
        if (stack.ss_flags & crate::abi::SS_DISABLE) != 0 || stack.ss_size == 0 {
            return false;
        }
        let stack_base = stack.ss_sp;
        let stack_end = stack_base.saturating_add(stack.ss_size);
        guest_rsp >= stack_base && guest_rsp < stack_end
    }

    #[must_use]
    pub fn guest_signal_stack_in_use(&self, guest_rsp: u64) -> bool {
        // Linux reports SS_ONSTACK from the current user stack pointer, not
        // from a sticky "handler is active" bit. Wine's exception dispatcher
        // can switch stacks while running inside a SA_ONSTACK handler; treating
        // that as still on the altstack makes nested exception delivery diverge.
        self.guest_signal_stack_contains(guest_rsp)
    }

    #[must_use]
    pub fn signal_mask(&self) -> u64 {
        self.signal_mask
    }

    pub fn set_signal_mask(&mut self, signal_mask: u64) {
        self.signal_mask = signal_mask;
    }

    /// Records a mask restored by the host's `rt_sigreturn` path.
    ///
    /// The syscall applies the mask atomically with the saved register state,
    /// so issuing `rt_sigprocmask` first would create a delivery window.
    pub fn restore_signal_mask(&mut self, signal_mask: u64, host_signal_mask: u64) {
        self.signal_mask = signal_mask;
        self.synced_host_signal_mask = host_signal_mask;
    }

    pub fn set_signal_mask_with_host_sync(
        &mut self,
        signal_mask: u64,
        host_signal_mask: u64,
    ) -> Result<(), i32> {
        if self.synced_host_signal_mask != host_signal_mask {
            hostcalls::rt_sigprocmask(
                crate::abi::SIG_SETMASK,
                &host_signal_mask as *const u64,
                core::ptr::null_mut(),
                size_of::<u64>(),
            )?;
            self.synced_host_signal_mask = host_signal_mask;
        }
        self.signal_mask = signal_mask;
        Ok(())
    }

    #[must_use]
    pub fn personality(&self) -> u32 {
        self.personality
    }

    pub fn set_personality(&mut self, personality: u32) {
        self.personality = personality;
    }

    pub fn set_segment_selector_base(
        &mut self,
        register: SegmentBaseRegister,
        selector: u16,
        base: u64,
    ) {
        self.selector_bases.insert((register, selector), base);
    }

    #[must_use]
    pub(crate) fn seccomp(&self) -> SeccompThreadStateHandle {
        self.seccomp.clone()
    }

    #[must_use]
    pub(crate) fn seccomp_ref(&self) -> &SeccompThreadStateHandle {
        &self.seccomp
    }

    pub fn clear_segment_selector_base(
        &mut self,
        register: SegmentBaseRegister,
        selector: u16,
    ) -> Option<u64> {
        self.selector_bases.remove(&(register, selector))
    }

    #[must_use]
    pub fn segment_selector_base(
        &self,
        register: SegmentBaseRegister,
        selector: u16,
    ) -> Option<u64> {
        self.selector_bases.get(&(register, selector)).copied()
    }

    #[must_use]
    pub(crate) fn ldt_entries(&self) -> &[u64] {
        &self.ldt_entries
    }

    pub(crate) fn write_ldt_entry(&mut self, entry_number: usize, descriptor: u64) {
        if self.ldt_entries.len() <= entry_number {
            self.ldt_entries.resize(entry_number + 1, 0);
        }
        self.ldt_entries[entry_number] = descriptor;
    }

    pub(crate) fn write_gdt_entry(&mut self, entry_number: usize, descriptor: u64) {
        self.gdt_entries.insert(entry_number, descriptor);
    }

    pub(crate) fn clear_gdt_entry(&mut self, entry_number: usize) {
        self.gdt_entries.remove(&entry_number);
    }

    fn descriptor_for_selector(&self, selector: u16) -> Option<SegmentDescriptor> {
        let entry_number = usize::from(selector >> 3);
        if selector & LDT_SELECTOR_TABLE_INDICATOR != 0 {
            let raw = *self.ldt_entries.get(entry_number)?;
            return (raw != 0).then(|| SegmentDescriptor::from_raw(raw));
        }
        if let Some(&raw) = self.gdt_entries.get(&entry_number) {
            return (raw != 0).then(|| SegmentDescriptor::from_raw(raw));
        }
        match entry_number {
            4 => Some(SegmentDescriptor::flat_user_code(false)),
            5 => Some(SegmentDescriptor::flat_user_data()),
            6 => Some(SegmentDescriptor::flat_user_code(true)),
            _ => None,
        }
    }

    fn ldt_selector_base(&self, selector: u16) -> Option<u64> {
        if (selector & LDT_SELECTOR_TABLE_INDICATOR) == 0 {
            return None;
        }
        let entry_number = usize::from(selector >> 3);
        let descriptor = *self.ldt_entries.get(entry_number)?;
        descriptor_base(descriptor)
    }

    fn effective_segment_base(&self, register: SegmentBaseRegister, selector: u16) -> Option<u64> {
        self.segment_selector_base(register, selector)
            .or_else(|| self.ldt_selector_base(selector))
    }

    #[must_use]
    pub fn clone_for_guest_clone(&self, request: &LinuxCloneRequest) -> Self {
        let mut cloned = self.clone();
        cloned.identity = LinuxThreadIdentity::default();
        cloned.activity = None;
        cloned.seccomp = self.seccomp.fork_from_parent();
        cloned.child_tid_on_start =
            (request.writes_child_tid() && request.child_tid != 0).then_some(request.child_tid);
        cloned.clear_child_tid =
            (request.clears_child_tid() && request.child_tid != 0).then_some(request.child_tid);
        if request.clears_altstack() {
            cloned.guest_signal_stack = GuestX64Stack {
                ss_sp: 0,
                ss_flags: crate::abi::SS_DISABLE,
                _pad: 0,
                ss_size: 0,
            };
            cloned.guest_signal_stack_active = false;
        }
        if request.is_thread() {
            cloned.signal_frames.clear();
        }
        cloned
    }

    #[must_use]
    pub fn clone_child_guest_context(
        &self,
        parent_guest: &GuestContext,
        request: &LinuxCloneRequest,
    ) -> GuestContext {
        let mut child = parent_guest.clone();
        child.clear_runtime_bindings();
        child.rip = request.resume_rip;
        child.gpr[Gpr::Rax.index()] = 0;
        let child_rsp = request.child_rsp();
        if child_rsp != 0 {
            child.gpr[Gpr::Rsp.index()] = child_rsp;
        }
        child
    }

    pub fn write_child_tid_on_start(&self, process: &LinuxProcess) {
        let Some(child_tid_addr) = self.child_tid_on_start else {
            return;
        };
        let child_tid = (self.identity.tid as u32).to_le_bytes();
        let _ = process.write_memory(child_tid_addr, &child_tid);
    }

    pub fn clear_child_tid_on_exit(&self, process: &LinuxProcess) {
        let Some(clear_child_tid_addr) = self.clear_child_tid else {
            return;
        };
        let _ = process.write_memory(clear_child_tid_addr, &0_u32.to_le_bytes());
        if let Some(host_addr) = process.host_address_for_guest_range(clear_child_tid_addr, 4) {
            let _ = hostcalls::futex_wake_all(host_addr as *mut u32);
        }
    }
}

fn descriptor_base(descriptor: u64) -> Option<u64> {
    if (descriptor & SEGMENT_DESCRIPTOR_PRESENT) == 0 {
        return None;
    }
    let base_low = (descriptor >> 16) & 0xffff;
    let base_mid = (descriptor >> 32) & 0xff;
    let base_high = (descriptor >> 56) & 0xff;
    Some(base_low | (base_mid << 16) | (base_high << 24))
}

fn capture_host_signal_mask() -> u64 {
    let mut host_mask = 0_u64;
    if hostcalls::rt_sigprocmask(
        crate::abi::SIG_SETMASK,
        core::ptr::null(),
        &mut host_mask as *mut u64,
        size_of::<u64>(),
    )
    .is_err()
    {
        return 0;
    }
    host_mask
}

impl FrontendThread for LinuxThread {
    fn interrupt_pending(&self) -> bool {
        self.activity
            .as_ref()
            .is_some_and(|activity| activity.interrupt_pending())
    }

    fn guest_mode_for_context(
        &self,
        guest_context: &GuestContext,
        default_mode: runtime::frontend::GuestMode,
    ) -> runtime::frontend::GuestMode {
        if default_mode == runtime::frontend::GuestMode::X86_64
            && is_compat_code_selector(guest_context.cs)
        {
            runtime::frontend::GuestMode::X86
        } else {
            default_mode
        }
    }

    fn segment_descriptor(&self, selector: u16) -> Option<SegmentDescriptor> {
        self.descriptor_for_selector(selector)
    }

    fn prepare_guest_context(&self, guest_context: &mut GuestContext) {
        self.prepare_guest_context_for_mode(guest_context, runtime::frontend::GuestMode::X86_64);
    }

    fn prepare_guest_context_for_mode(
        &self,
        guest_context: &mut GuestContext,
        guest_mode: runtime::frontend::GuestMode,
    ) {
        if guest_mode == runtime::frontend::GuestMode::X86_64 {
            guest_context.fs_base = self.fs_base;
            guest_context.segment_base_dirty &= !SEGMENT_BASE_DIRTY_FS;
            guest_context.gs_base = self.gs_base;
            guest_context.segment_base_dirty &= !SEGMENT_BASE_DIRTY_GS;
            return;
        }

        self.prepare_compat_segment_bases(guest_context);
    }

    fn can_link_transfer(
        &self,
        guest_context: &GuestContext,
        default_mode: runtime::frontend::GuestMode,
        target_mode: runtime::frontend::GuestMode,
    ) -> bool {
        if guest_context.segment_base_dirty != 0 {
            return false;
        }
        if default_mode != runtime::frontend::GuestMode::X86_64 {
            return true;
        }
        if target_mode != runtime::frontend::GuestMode::X86_64 {
            return false;
        }
        !is_compat_code_selector(guest_context.cs) && guest_context.fs == 0 && guest_context.gs == 0
    }

    fn refresh_segment_bases(&self, guest_context: &mut GuestContext, dirty_mask: u8) -> u8 {
        let mut handled = 0;

        if dirty_mask & SEGMENT_BASE_DIRTY_FS != 0 {
            if guest_context.fs == 0 {
                guest_context.fs_base = self.fs_base;
                handled |= SEGMENT_BASE_DIRTY_FS;
            } else if let Some(base) =
                self.effective_segment_base(SegmentBaseRegister::Fs, guest_context.fs)
            {
                guest_context.fs_base = base;
                handled |= SEGMENT_BASE_DIRTY_FS;
            }
        }

        if dirty_mask & SEGMENT_BASE_DIRTY_GS != 0 {
            if guest_context.gs == 0 {
                guest_context.gs_base = self.gs_base;
                handled |= SEGMENT_BASE_DIRTY_GS;
            } else if let Some(base) =
                self.effective_segment_base(SegmentBaseRegister::Gs, guest_context.gs)
            {
                guest_context.gs_base = base;
                handled |= SEGMENT_BASE_DIRTY_GS;
            }
        }

        handled
    }
}

impl LinuxThread {
    fn prepare_compat_segment_bases(&self, guest_context: &mut GuestContext) {
        if guest_context.fs == 0 {
            guest_context.fs_base = self.fs_base;
            guest_context.segment_base_dirty &= !SEGMENT_BASE_DIRTY_FS;
        } else if let Some(base) =
            self.effective_segment_base(SegmentBaseRegister::Fs, guest_context.fs)
        {
            guest_context.fs_base = base;
            guest_context.segment_base_dirty &= !SEGMENT_BASE_DIRTY_FS;
        }

        if guest_context.gs == 0 {
            guest_context.gs_base = self.gs_base;
            guest_context.segment_base_dirty &= !SEGMENT_BASE_DIRTY_GS;
        } else if let Some(base) =
            self.effective_segment_base(SegmentBaseRegister::Gs, guest_context.gs)
        {
            guest_context.gs_base = base;
            guest_context.segment_base_dirty &= !SEGMENT_BASE_DIRTY_GS;
        }
    }
}

#[inline]
fn is_compat_code_selector(selector: u16) -> bool {
    // Linux uses 0x33 for long-mode user CS and 0x23 for 32-bit compat CS.
    // Match the descriptor index instead of the RPL bits so Wine's WoW64
    // selector is handled without affecting ordinary x86 processes.
    (selector & !0x3) == 0x20
}

impl LinuxThreadIdentity {
    #[must_use]
    pub fn current() -> Self {
        Self {
            pid: hostcalls::getpid(),
            tid: hostcalls::gettid(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        LinuxCloneFlags, LinuxCloneRequest, LinuxCloneSource, LinuxCloneTlsMode, LinuxProcess,
        MappingPerms,
    };
    use runtime::context::{SEGMENT_BASE_DIRTY_FS, SEGMENT_BASE_DIRTY_GS};
    use runtime::frontend::GuestMode;

    #[test]
    fn prepare_guest_context_applies_thread_bases() {
        let mut thread = LinuxThread::new();
        thread.set_fs_base(0x1111);
        thread.set_gs_base(0x2222);

        let mut guest = GuestContext::default();
        thread.prepare_guest_context_for_mode(&mut guest, GuestMode::X86);

        assert_eq!(guest.fs_base, 0x1111);
        assert_eq!(guest.gs_base, 0x2222);
    }

    #[test]
    fn refresh_segment_bases_uses_selector_map() {
        let mut thread = LinuxThread::default();
        thread.set_segment_selector_base(SegmentBaseRegister::Fs, 0x33, 0xAAAA);
        thread.set_segment_selector_base(SegmentBaseRegister::Gs, 0x44, 0xBBBB);

        let mut guest = GuestContext::default();
        guest.fs = 0x33;
        guest.gs = 0x44;
        guest.segment_base_dirty = SEGMENT_BASE_DIRTY_FS | SEGMENT_BASE_DIRTY_GS;

        thread.prepare_guest_context_for_mode(&mut guest, GuestMode::X86);

        assert_eq!(guest.fs_base, 0xAAAA);
        assert_eq!(guest.gs_base, 0xBBBB);
        assert_eq!(guest.segment_base_dirty, 0);
    }

    #[test]
    fn guest_mode_uses_compat_code_selector_for_wow64() {
        let thread = LinuxThread::default();
        let mut guest = GuestContext::default();

        guest.cs = 0x33;
        assert_eq!(
            thread.guest_mode_for_context(&guest, GuestMode::X86_64),
            GuestMode::X86_64
        );

        guest.cs = 0x23;
        assert_eq!(
            thread.guest_mode_for_context(&guest, GuestMode::X86_64),
            GuestMode::X86
        );
        assert_eq!(
            thread.guest_mode_for_context(&guest, GuestMode::X86),
            GuestMode::X86
        );
    }

    #[test]
    fn long_mode_context_allows_linked_transfers() {
        let thread = LinuxThread::default();
        let mut guest = GuestContext::default();
        guest.cs = 0x33;

        assert!(thread.can_link_transfer(&guest, GuestMode::X86_64, GuestMode::X86_64));
    }

    #[test]
    fn wow64_selector_context_blocks_linked_transfers() {
        let thread = LinuxThread::default();
        let mut guest = GuestContext::default();
        guest.cs = 0x33;
        guest.fs = 0x63;

        assert!(!thread.can_link_transfer(&guest, GuestMode::X86_64, GuestMode::X86_64));

        guest.cs = 0x23;
        assert!(!thread.can_link_transfer(&guest, GuestMode::X86_64, GuestMode::X86));
    }

    #[test]
    fn prepare_guest_context_preserves_clean_selector_bases() {
        let mut thread = LinuxThread::default();
        thread.set_fs_base(0x1111);
        thread.set_gs_base(0x2222);
        thread.set_segment_selector_base(SegmentBaseRegister::Gs, 0x44, 0xBBBB);

        let mut guest = GuestContext::default();
        guest.gs = 0x44;
        guest.segment_base_dirty = SEGMENT_BASE_DIRTY_GS;

        thread.prepare_guest_context_for_mode(&mut guest, GuestMode::X86);
        assert_eq!(guest.gs_base, 0xBBBB);
        assert_eq!(guest.segment_base_dirty, 0);

        thread.prepare_guest_context_for_mode(&mut guest, GuestMode::X86);
        assert_eq!(guest.gs_base, 0xBBBB);
        assert_eq!(guest.segment_base_dirty, 0);
    }

    #[test]
    fn long_mode_selector_dirty_keeps_hidden_bases() {
        let mut thread = LinuxThread::default();
        thread.set_fs_base(0x1111);
        thread.set_gs_base(0x2222);
        thread.set_segment_selector_base(SegmentBaseRegister::Fs, 0x63, 0xAAAA);
        thread.set_segment_selector_base(SegmentBaseRegister::Gs, 0x6b, 0xBBBB);

        let mut guest = GuestContext::default();
        guest.cs = 0x33;
        guest.fs = 0x63;
        guest.gs = 0x6b;
        guest.fs_base = 0x7777;
        guest.gs_base = 0x8888;
        guest.segment_base_dirty = SEGMENT_BASE_DIRTY_FS | SEGMENT_BASE_DIRTY_GS;

        thread.prepare_guest_context_for_mode(&mut guest, GuestMode::X86_64);

        assert_eq!(guest.fs_base, 0x1111);
        assert_eq!(guest.gs_base, 0x2222);
        assert_eq!(guest.segment_base_dirty, 0);
    }

    #[test]
    fn compat_mode_reloads_clean_selector_base_after_long_mode() {
        let mut thread = LinuxThread::default();
        thread.set_fs_base(0x7000_102a_41c0);
        thread.set_segment_selector_base(SegmentBaseRegister::Fs, 0x63, 0x7ffd_6000);

        let mut guest = GuestContext::default();
        guest.cs = 0x23;
        guest.fs = 0x63;
        guest.fs_base = 0x7000_102a_41c0;
        guest.segment_base_dirty = 0;

        thread.prepare_guest_context_for_mode(&mut guest, GuestMode::X86);

        assert_eq!(guest.fs_base, 0x7ffd_6000);
        assert_eq!(thread.fs_base(), 0x7000_102a_41c0);
    }

    #[test]
    fn compat_selector_base_does_not_publish_as_hidden_base() {
        let mut thread = LinuxThread::default();
        thread.set_fs_base(0x7000_102a_41c0);
        let mut guest = GuestContext::default();
        guest.cs = 0x23;
        guest.fs = 0x63;
        guest.fs_base = 0x7ffd_6000;
        guest.segment_base_dirty = 0;

        thread.sync_segment_bases_from_guest_for_mode(&guest, GuestMode::X86);

        assert_eq!(thread.fs_base(), 0x7000_102a_41c0);
    }

    #[test]
    fn long_mode_nonzero_selector_base_does_not_publish_as_hidden_base() {
        let mut thread = LinuxThread::default();
        thread.set_fs_base(0x7000_102a_41c0);
        let mut guest = GuestContext::default();
        guest.cs = 0x33;
        guest.fs = 0x63;
        guest.fs_base = 0x7ffd_6000;
        guest.segment_base_dirty = 0;

        thread.sync_segment_bases_from_guest_for_mode(&guest, GuestMode::X86_64);

        assert_eq!(thread.fs_base(), 0x7000_102a_41c0);
    }

    #[test]
    fn sync_segment_bases_keeps_fsgsbase_writes() {
        let mut thread = LinuxThread::default();
        thread.set_fs_base(0x1111);
        thread.set_gs_base(0x2222);
        let mut guest = GuestContext::default();
        guest.fs = 0;
        guest.gs = 0x6b;
        guest.fs_base = 0xAAAA;
        guest.gs_base = 0xBBBB;

        thread.sync_segment_bases_from_guest(&guest);
        assert_eq!(thread.fs_base(), 0xAAAA);
        assert_eq!(thread.gs_base(), 0x2222);

        guest.gs = 0;
        thread.sync_segment_bases_from_guest(&guest);
        assert_eq!(thread.gs_base(), 0xBBBB);

        thread.prepare_guest_context_for_mode(&mut guest, GuestMode::X86);
        assert_eq!(guest.fs_base, 0xAAAA);
        assert_eq!(guest.gs_base, 0xBBBB);
    }

    #[test]
    fn sync_segment_bases_ignores_dirty_selector_writes() {
        let mut thread = LinuxThread::default();
        thread.set_fs_base(0x1111);
        let mut guest = GuestContext::default();
        guest.fs_base = 0xAAAA;
        guest.segment_base_dirty = SEGMENT_BASE_DIRTY_FS;

        thread.sync_segment_bases_from_guest(&guest);
        assert_eq!(thread.fs_base(), 0x1111);

        thread.prepare_guest_context_for_mode(&mut guest, GuestMode::X86);
        assert_eq!(guest.fs_base, 0x1111);
        assert_eq!(guest.segment_base_dirty, 0);
    }

    #[test]
    fn refresh_segment_bases_uses_ldt_selector() {
        let mut thread = LinuxThread::default();
        let descriptor = 0x12_u64 << 56 | 1_u64 << 47 | 0x34_u64 << 32 | 0x5678_u64 << 16;
        thread.write_ldt_entry(7, descriptor);

        let mut guest = GuestContext::default();
        guest.fs = (7 << 3) | 0x7;
        guest.segment_base_dirty = SEGMENT_BASE_DIRTY_FS;

        thread.prepare_guest_context_for_mode(&mut guest, GuestMode::X86);

        assert_eq!(guest.fs_base, 0x1234_5678);
        assert_eq!(guest.segment_base_dirty, 0);
    }

    #[test]
    fn segment_descriptors_cover_linux_user_segments_and_ldt() {
        let mut thread = LinuxThread::default();
        assert_eq!(
            thread
                .descriptor_for_selector(0x33)
                .and_then(|descriptor| descriptor.limit(0x33, 3)),
            Some(u32::MAX)
        );
        assert_eq!(
            thread
                .descriptor_for_selector(0x2b)
                .and_then(|descriptor| descriptor.limit(0x2b, 3)),
            Some(u32::MAX)
        );

        let descriptor = 0x5678 | (0x3 << 40) | (1 << 44) | (3 << 45);
        thread.write_ldt_entry(7, descriptor);
        let selector = (7 << 3) | 0x7;
        assert_eq!(
            thread
                .descriptor_for_selector(selector)
                .and_then(|entry| entry.limit(selector, 3)),
            Some(0x5678)
        );
    }

    #[test]
    fn clone_for_guest_clone_applies_tid_slots() {
        let mut thread = LinuxThread::new();
        thread.set_fs_base(0x1111);
        thread.set_clear_child_tid(Some(0x2000));

        let request = LinuxCloneRequest {
            source: LinuxCloneSource::Clone,
            raw_flags: 0,
            flags: LinuxCloneFlags::CHILD_SETTID | LinuxCloneFlags::CHILD_CLEARTID,
            exit_signal: 0,
            child_stack: 0x3000,
            stack_size: 0,
            parent_tid: 0x4000,
            child_tid: 0x5000,
            tls: 0xABCD,
            tls_mode: LinuxCloneTlsMode::FsBase,
            pidfd: 0,
            set_tid: 0,
            set_tid_size: 0,
            cgroup: 0,
            resume_rip: 0x401000,
        };

        let child_thread = thread.clone_for_guest_clone(&request);
        assert_eq!(child_thread.fs_base(), 0x1111);
        assert_eq!(child_thread.child_tid_on_start(), Some(0x5000));
        assert_eq!(child_thread.clear_child_tid(), Some(0x5000));
        assert_eq!(child_thread.identity(), LinuxThreadIdentity::default());
    }

    #[test]
    fn shared_vm_clone_clears_altstack() {
        let mut thread = LinuxThread::new();
        thread.set_guest_signal_stack(GuestX64Stack {
            ss_sp: 0x7000,
            ss_flags: 0,
            _pad: 0,
            ss_size: 0x4000,
        });
        thread.set_guest_signal_stack_active(true);

        let request = LinuxCloneRequest {
            source: LinuxCloneSource::Clone,
            raw_flags: LinuxCloneFlags::VM.bits(),
            flags: LinuxCloneFlags::VM,
            exit_signal: 0,
            child_stack: 0x3000,
            stack_size: 0,
            parent_tid: 0,
            child_tid: 0,
            tls: 0,
            tls_mode: LinuxCloneTlsMode::FsBase,
            pidfd: 0,
            set_tid: 0,
            set_tid_size: 0,
            cgroup: 0,
            resume_rip: 0x401000,
        };

        let child = thread.clone_for_guest_clone(&request);
        assert_eq!(
            child.guest_signal_stack(),
            GuestX64Stack {
                ss_sp: 0,
                ss_flags: crate::abi::SS_DISABLE,
                _pad: 0,
                ss_size: 0,
            }
        );
        assert!(!child.guest_signal_stack_active());

        let mut vfork = request;
        vfork.flags |= LinuxCloneFlags::VFORK;
        assert_eq!(
            thread.clone_for_guest_clone(&vfork).guest_signal_stack(),
            thread.guest_signal_stack()
        );
    }

    #[test]
    fn clone_child_guest_context_sets_rsp_rax_and_rip() {
        let thread = LinuxThread::default();
        let mut parent = GuestContext::default();
        parent.rip = 0x400000;
        parent.fs_base = 0x1111;
        let request = LinuxCloneRequest {
            source: LinuxCloneSource::Clone3,
            raw_flags: 0,
            flags: LinuxCloneFlags::empty(),
            exit_signal: 0,
            child_stack: 0x7000,
            stack_size: 0x1000,
            parent_tid: 0,
            child_tid: 0,
            tls: 0xFEED_FACE,
            tls_mode: LinuxCloneTlsMode::FsBase,
            pidfd: 0,
            set_tid: 0,
            set_tid_size: 0,
            cgroup: 0,
            resume_rip: 0x500000,
        };

        let child = thread.clone_child_guest_context(&parent, &request);
        assert_eq!(child.rip, 0x500000);
        assert_eq!(child.gpr[Gpr::Rax.index()], 0);
        assert_eq!(child.gpr[Gpr::Rsp.index()], 0x8000);
        assert_eq!(child.fs_base, 0x1111);
    }

    #[test]
    fn clone_child_guest_context_clears_runtime_bindings() {
        let thread = LinuxThread::default();
        let mut parent = GuestContext::default();
        parent.runtime.ret_cache_ptr = 0x1000;
        parent.runtime.callret_stack_ptr = 0x4000;
        parent.runtime.callret_stack_base = 0x4100;
        parent.runtime.callret_stack_end = 0x4200;
        parent.runtime.native_exit = 0x4300;
        parent.runtime.helper_table_ptr = 0x5000;
        parent.runtime.cpuid_table_ptr = 0x6000;
        parent.runtime.jit_runtime_context = 0x7000;
        parent.runtime.jit_miss_resolver_fn = 0x7100;
        parent.runtime.scratch.segment_limit_fn = 0x7150;
        parent.runtime.jit_miss_link_site = 0x7200;
        let request = LinuxCloneRequest::from_fork(0x500000);

        let child = thread.clone_child_guest_context(&parent, &request);

        assert_eq!(child.runtime.ret_cache_ptr, 0);
        assert_eq!(child.runtime.callret_stack_ptr, 0);
        assert_eq!(child.runtime.callret_stack_base, 0);
        assert_eq!(child.runtime.callret_stack_end, 0);
        assert_eq!(child.runtime.native_exit, 0);
        assert_eq!(child.runtime.helper_table_ptr, 0);
        assert_eq!(child.runtime.cpuid_table_ptr, 0);
        assert_eq!(child.runtime.jit_runtime_context, 0);
        assert_eq!(child.runtime.jit_miss_resolver_fn, 0);
        assert_eq!(child.runtime.scratch.segment_limit_fn, 0);
        assert_eq!(child.runtime.jit_miss_link_site, 0);
    }

    #[test]
    fn child_tid_helpers_write_and_clear_guest_slot() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let guest_addr = process
            .map_anonymous(
                Some(0x4700_0000),
                0x1000,
                MappingPerms::READ | MappingPerms::WRITE,
                None,
            )
            .unwrap_or_else(|err| panic!("map failed: {err}"));

        let mut thread = process.new_thread();
        thread.set_identity(LinuxThreadIdentity { pid: 100, tid: 200 });
        thread.set_child_tid_on_start(Some(guest_addr));
        thread.set_clear_child_tid(Some(guest_addr));

        thread.write_child_tid_on_start(&process);
        let mut tid = [0_u8; 4];
        process
            .read_memory(guest_addr, &mut tid)
            .unwrap_or_else(|err| panic!("tid read failed: {err:?}"));
        assert_eq!(u32::from_le_bytes(tid), 200);

        thread.clear_child_tid_on_exit(&process);
        process
            .read_memory(guest_addr, &mut tid)
            .unwrap_or_else(|err| panic!("cleared tid read failed: {err:?}"));
        assert_eq!(u32::from_le_bytes(tid), 0);
    }
}
