use alloc::{boxed::Box, vec::Vec};
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};

use runtime::code::{
    CodeHeapPlatform, CodePatchWord, CodeRegionStubPool, HostAddr, PublishedCodeLayout,
    patch_code_word, patch_code_words,
};

use crate::compile::tso::TsoPatch;
use crate::recovery::MachineState;

use super::{FaultAction, HostFaultKind};

const ACTIVE: u32 = 0;
const PATCHING: u32 = 1;
const PATCHED: u32 = 2;
const STATE_MASK: u32 = 0x3;
const STUB_BYTES: u64 = 12;
const DMB_LOAD_CRM: u32 = 0x9;
const DMB_STORE_CLEAN_CRM: u32 = 0xa;
const DMB_STORE_CRM: u32 = 0xb;
const IN_FLIGHT_SLOTS: usize = 1024;
const IN_FLIGHT_MASK: usize = IN_FLIGHT_SLOTS - 1;

#[derive(Copy, Clone, Debug)]
pub(super) enum TsoRole {
    Hot,
    Cold,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct TsoSiteSpec {
    fault_word_and_kind: u32,
    fallback_word: u32,
}

impl TsoSiteSpec {
    pub(crate) fn new(layout: PublishedCodeLayout, patch: TsoPatch) -> Option<Self> {
        let (fault_offset, fallback_offset, is_store) = match patch {
            TsoPatch::Load {
                fault_offset,
                fallback_offset,
                ..
            } => (fault_offset, fallback_offset, false),
            TsoPatch::Store {
                fault_offset,
                fallback_offset,
                ..
            } => (fault_offset, fallback_offset, true),
        };
        if (fault_offset & 3) != 0 || (fallback_offset & 3) != 0 {
            return None;
        }
        let fault_word = fault_offset / 4;
        let fallback_word = fallback_offset / 4;
        if fault_word > (u32::MAX >> 2) || fallback_word > (u32::MAX >> 2) {
            return None;
        }
        let fault_pc = layout.logical_to_pc(fault_offset)?;
        let fallback_pc = layout.logical_to_pc(fallback_offset)?;
        let _ = branch_to(fault_pc, fallback_pc)?;
        Some(Self {
            fault_word_and_kind: (fault_word << 1) | u32::from(is_store),
            fallback_word,
        })
    }

    #[inline]
    pub(crate) const fn hot_pc(self, layout: PublishedCodeLayout) -> Option<u64> {
        layout.logical_to_pc((self.fault_word_and_kind >> 1) << 2)
    }
}

#[derive(Debug)]
#[repr(C)]
pub(crate) struct TsoSite {
    fault_word_and_kind: u32,
    fallback_word_and_state: AtomicU32,
}

const _: () = assert!(core::mem::size_of::<TsoSite>() == 8);
const _: () = assert!(core::mem::align_of::<TsoSite>() == 4);

impl TsoSite {
    #[inline]
    pub(crate) const fn from_spec(spec: TsoSiteSpec) -> Self {
        Self {
            fault_word_and_kind: spec.fault_word_and_kind,
            fallback_word_and_state: AtomicU32::new((spec.fallback_word << 2) | ACTIVE),
        }
    }

    #[cfg(test)]
    pub(super) fn new(layout: PublishedCodeLayout, patch: TsoPatch) -> Option<Self> {
        TsoSiteSpec::new(layout, patch).map(Self::from_spec)
    }

    #[inline]
    const fn is_store(&self) -> bool {
        (self.fault_word_and_kind & 1) != 0
    }

    #[inline]
    pub(crate) const fn hot_pc(&self, layout: PublishedCodeLayout) -> u64 {
        match layout.logical_to_pc((self.fault_word_and_kind >> 1) << 2) {
            Some(pc) => pc,
            None => 0,
        }
    }

    #[inline]
    pub(crate) fn cold_pc(&self, layout: PublishedCodeLayout) -> Option<u64> {
        let fallback_word = self.fallback_word_and_state.load(Ordering::Relaxed) >> 2;
        let fallback_pc = layout.logical_to_pc(fallback_word << 2)?;
        if self.is_store() {
            Some(fallback_pc.wrapping_add(4))
        } else {
            Some(fallback_pc)
        }
    }

    pub(super) fn resolve(
        &self,
        layout: PublishedCodeLayout,
        role: TsoRole,
        kind: HostFaultKind,
        platform: &CodeHeapPlatform,
    ) -> FaultAction {
        let fault_pc = self.hot_pc(layout);
        if matches!(role, TsoRole::Cold) {
            return FaultAction::Recover { state_pc: fault_pc };
        }
        if !matches!(kind, HostFaultKind::Alignment) {
            return FaultAction::Recover { state_pc: fault_pc };
        }
        let raw = self.fallback_word_and_state.load(Ordering::Acquire);
        let prefix = raw & !STATE_MASK;
        let fallback_word = raw >> 2;
        let Some(fallback_pc) = layout.logical_to_pc(fallback_word << 2) else {
            return FaultAction::Unhandled;
        };
        match raw & STATE_MASK {
            PATCHED => {
                return FaultAction::Redirect {
                    host_pc: fallback_pc,
                };
            }
            PATCHING => return FaultAction::Busy,
            ACTIVE => {}
            _ => return FaultAction::Unhandled,
        }
        if self
            .fallback_word_and_state
            .compare_exchange(
                prefix | ACTIVE,
                prefix | PATCHING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return FaultAction::Busy;
        }
        if let Some(branch_word) = branch_to(fault_pc, fallback_pc) {
            patch_code_word(platform, HostAddr::new(fault_pc), branch_word);
        }
        self.fallback_word_and_state
            .store(prefix | PATCHED, Ordering::Release);
        FaultAction::Redirect {
            host_pc: fallback_pc,
        }
    }
}

fn branch_to(source: u64, target: u64) -> Option<u32> {
    let delta_bytes = i128::from(target) - i128::from(source);
    if delta_bytes & 3 != 0 {
        return None;
    }
    let delta_words = delta_bytes / 4;
    if !(-(1_i128 << 25)..(1_i128 << 25)).contains(&delta_words) {
        return None;
    }
    Some(aarch64_asm::enc::b(delta_words as i32))
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct DecodedTso {
    pub(super) is_store: bool,
    pub(super) sign_extend_opc: u8,
    pub(super) size_bytes: u8,
    pub(super) rt: u8,
    pub(super) rn: u8,
    pub(super) imm9: i32,
    pub(super) relaxed_word: u32,
}

pub(super) fn decode_tso_word(word: u32) -> Option<DecodedTso> {
    let size = word >> 30;
    if size == 0 {
        return None;
    }
    let rt = word & 0x1f;
    let rn = (word >> 5) & 0x1f;
    let (is_store, sign_extend_opc, imm9) =
        if (word & 0x3fff_fc00) == 0x08df_fc00 || (word & 0x3fff_fc00) == 0x38bf_c000 {
            (false, 0_u8, 0_i32)
        } else if (word & 0x3fe0_0c00) == 0x1940_0000 {
            let raw = ((word >> 12) & 0x1ff) as i32;
            (false, 0_u8, (raw << 23) >> 23)
        } else if (word & 0x3f20_0c00) == 0x1900_0000 && ((word >> 22) & 3) >= 2 {
            let opc = ((word >> 22) & 3) as u8;
            if (size == 1 && (opc == 2 || opc == 3)) || (size == 2 && opc == 2) {
                let raw = ((word >> 12) & 0x1ff) as i32;
                (false, opc, (raw << 23) >> 23)
            } else {
                return None;
            }
        } else if (word & 0x3fff_fc00) == 0x089f_fc00 {
            (true, 0_u8, 0_i32)
        } else if (word & 0x3fe0_0c00) == 0x1900_0000 {
            let raw = ((word >> 12) & 0x1ff) as i32;
            (true, 0_u8, (raw << 23) >> 23)
        } else {
            return None;
        };
    let (size_bytes, relaxed_word) = match (is_store, sign_extend_opc, size) {
        (false, 0, 1) => (2, aarch64_asm::encode::ldurh(rt, rn, imm9)),
        (false, 0, 2) => (4, aarch64_asm::encode::ldur(0, rt, rn, imm9)),
        (false, 0, 3) => (8, aarch64_asm::encode::ldur(1, rt, rn, imm9)),
        (false, 2, 1) => (2, aarch64_asm::encode::ldursh(1, rt, rn, imm9)),
        (false, 3, 1) => (2, aarch64_asm::encode::ldursh(0, rt, rn, imm9)),
        (false, 2, 2) => (4, aarch64_asm::encode::ldursw(rt, rn, imm9)),
        (true, 0, 1) => (2, aarch64_asm::encode::sturh(rt, rn, imm9)),
        (true, 0, 2) => (4, aarch64_asm::encode::stur(0, rt, rn, imm9)),
        (true, 0, 3) => (8, aarch64_asm::encode::stur(1, rt, rn, imm9)),
        _ => return None,
    };
    Some(DecodedTso {
        is_store,
        sign_extend_opc,
        size_bytes,
        rt: rt as u8,
        rn: rn as u8,
        imm9,
        relaxed_word,
    })
}

fn emulate_tso_access(
    decoded: DecodedTso,
    resume_pc: u64,
    machine: &dyn MachineState,
) -> FaultAction {
    let Some(base) = (if decoded.rn == 31 {
        machine.stack_pointer()
    } else {
        machine.gpr(decoded.rn)
    }) else {
        return FaultAction::Unhandled;
    };
    let address = base.wrapping_add_signed(i64::from(decoded.imm9)) as usize;
    if address == 0 {
        return FaultAction::Unhandled;
    }
    if decoded.is_store {
        let Some(value) = (if decoded.rt == 31 {
            Some(0)
        } else {
            machine.gpr(decoded.rt)
        }) else {
            return FaultAction::Unhandled;
        };
        core::sync::atomic::fence(Ordering::SeqCst);
        unsafe {
            match decoded.size_bytes {
                2 => ptr::write_unaligned(address as *mut u16, value as u16),
                4 => ptr::write_unaligned(address as *mut u32, value as u32),
                8 => ptr::write_unaligned(address as *mut u64, value),
                _ => return FaultAction::Unhandled,
            }
        }
        FaultAction::Redirect { host_pc: resume_pc }
    } else {
        let value = unsafe {
            match (decoded.sign_extend_opc, decoded.size_bytes) {
                (0, 2) => u64::from(ptr::read_unaligned(address as *const u16)),
                (0, 4) => u64::from(ptr::read_unaligned(address as *const u32)),
                (0, 8) => ptr::read_unaligned(address as *const u64),
                (2, 2) => i64::from(ptr::read_unaligned(address as *const i16)) as u64,
                (3, 2) => u64::from(i32::from(ptr::read_unaligned(address as *const i16)) as u32),
                (2, 4) => i64::from(ptr::read_unaligned(address as *const i32)) as u64,
                _ => return FaultAction::Unhandled,
            }
        };
        core::sync::atomic::fence(Ordering::SeqCst);
        if decoded.rt == 31 {
            FaultAction::Redirect { host_pc: resume_pc }
        } else {
            FaultAction::Emulated {
                host_pc: resume_pc,
                register: decoded.rt,
                value,
            }
        }
    }
}

fn is_relaxed_mem_word(word: u32) -> bool {
    let size = word >> 30;
    if size == 0 || (word & 0x3f20_0c00) != 0x3800_0000 {
        return false;
    }
    let opc = (word >> 22) & 3;
    match (size, opc) {
        (1 | 2 | 3, 0 | 1) | (1, 2 | 3) | (2, 2) => true,
        _ => false,
    }
}

fn decode_branch26_target(pc: u64, word: u32) -> Option<u64> {
    if (word & 0xfc00_0000) != 0x1400_0000 {
        return None;
    }
    let imm26 = (((word & 0x03ff_ffff) << 6) as i32) >> 6;
    Some(pc.wrapping_add((i64::from(imm26) * 4) as u64))
}

#[derive(Debug)]
struct LazyStubRegion {
    next: *mut LazyStubRegion,
    region_start: u64,
    region_end: u64,
    stub_base: u64,
    stub_end: u64,
    generation: u64,
    stub_capacity: u32,
    stub_count: AtomicU32,
}

impl LazyStubRegion {
    fn existing_stub_target(&self, fault_pc: u64, word: u32) -> Option<u64> {
        let target = decode_branch26_target(fault_pc, word)?;
        if target < self.stub_base || target >= self.stub_end {
            return None;
        }
        let rel = target - self.stub_base;
        if rel % STUB_BYTES != 0 {
            return None;
        }
        let idx = (rel / STUB_BYTES) as u32;
        if idx >= self.stub_count.load(Ordering::Acquire) {
            return None;
        }
        let w2 = unsafe { (&*((target + 8) as *const AtomicU32)).load(Ordering::Acquire) };
        let resume_pc = decode_branch26_target(target + 8, w2)?;
        (resume_pc == fault_pc.wrapping_add(4)).then_some(target)
    }
}

struct InFlightGuard<'a>(&'a AtomicU64);

impl Drop for InFlightGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(0, Ordering::Release);
    }
}

#[derive(Debug)]
pub(super) struct LazyTsoPool {
    regions: AtomicPtr<LazyStubRegion>,
    in_flight: Box<[AtomicU64]>,
    in_place_nonatomic: bool,
}

unsafe impl Send for LazyTsoPool {}
unsafe impl Sync for LazyTsoPool {}

impl Default for LazyTsoPool {
    fn default() -> Self {
        Self::new(false)
    }
}

impl LazyTsoPool {
    pub(super) fn new(in_place_nonatomic: bool) -> Self {
        let mut in_flight = Vec::with_capacity(IN_FLIGHT_SLOTS);
        in_flight.resize_with(IN_FLIGHT_SLOTS, || AtomicU64::new(0));
        Self {
            regions: AtomicPtr::new(ptr::null_mut()),
            in_flight: in_flight.into_boxed_slice(),
            in_place_nonatomic,
        }
    }
}

impl Drop for LazyTsoPool {
    fn drop(&mut self) {
        let mut cursor = self.regions.swap(ptr::null_mut(), Ordering::AcqRel);
        while !cursor.is_null() {
            let node = unsafe { Box::from_raw(cursor) };
            cursor = node.next;
        }
    }
}

impl LazyTsoPool {
    pub(super) fn register_locked(&self, pool: CodeRegionStubPool) {
        if pool.region_end <= pool.region_start
            || pool.region_end - pool.region_start > u64::from(u32::MAX)
            || pool.stub_base & 3 != 0
            || u64::from(pool.stub_len) < STUB_BYTES
        {
            return;
        }
        let stub_capacity = pool.stub_len / (STUB_BYTES as u32);
        let Some(stub_end) = pool
            .stub_base
            .checked_add(u64::from(stub_capacity) * STUB_BYTES)
        else {
            return;
        };
        let mut cursor = self.regions.load(Ordering::Acquire);
        while !cursor.is_null() {
            let existing = unsafe { &*cursor };
            if existing.region_start == pool.region_start
                && existing.stub_base == pool.stub_base
                && existing.generation == pool.generation
            {
                return;
            }
            cursor = existing.next;
        }
        let head = self.regions.load(Ordering::Relaxed);
        let node = Box::into_raw(Box::new(LazyStubRegion {
            next: head,
            region_start: pool.region_start,
            region_end: pool.region_end,
            stub_base: pool.stub_base,
            stub_end,
            generation: pool.generation,
            stub_capacity,
            stub_count: AtomicU32::new(0),
        }));
        self.regions.store(node, Ordering::Release);
    }

    pub(super) fn lookup_stub_hot_pc(&self, stub_pc: u64) -> Option<u64> {
        if stub_pc & 3 != 0 {
            return None;
        }
        let mut cursor = self.regions.load(Ordering::Acquire);
        while !cursor.is_null() {
            let region = unsafe { &*cursor };
            if stub_pc >= region.stub_base && stub_pc < region.stub_end {
                let rel = stub_pc - region.stub_base;
                let idx = (rel / STUB_BYTES) as u32;
                let off = rel % STUB_BYTES;
                if idx >= region.stub_count.load(Ordering::Acquire) {
                    return None;
                }
                let entry_base = region.stub_base + u64::from(idx) * STUB_BYTES;
                let w0 = unsafe { (&*(entry_base as *const AtomicU32)).load(Ordering::Acquire) };
                let w1 =
                    unsafe { (&*((entry_base + 4) as *const AtomicU32)).load(Ordering::Acquire) };
                let w2 =
                    unsafe { (&*((entry_base + 8) as *const AtomicU32)).load(Ordering::Acquire) };
                let valid = match off {
                    0 => w1 == aarch64_asm::enc::dmb(DMB_LOAD_CRM),
                    4 => {
                        w0 == aarch64_asm::enc::dmb(DMB_STORE_CRM)
                            || w0 == aarch64_asm::enc::dmb(DMB_STORE_CLEAN_CRM)
                    }
                    _ => false,
                };
                if !valid {
                    return None;
                }
                let resume_pc = decode_branch26_target(entry_base + 8, w2)?;
                let hot_pc = resume_pc.checked_sub(4)?;
                if hot_pc < region.region_start
                    || hot_pc >= region.region_end
                    || (hot_pc >= region.stub_base && hot_pc < region.stub_end)
                {
                    return None;
                }
                return Some(hot_pc);
            }
            cursor = region.next;
        }
        None
    }

    pub(super) fn resolve_alignment(
        &self,
        fault_pc: u64,
        clean_store: bool,
        platform: &CodeHeapPlatform,
        machine: &dyn MachineState,
    ) -> Option<FaultAction> {
        if fault_pc & 3 != 0 {
            return None;
        }
        let mut cursor = self.regions.load(Ordering::Acquire);
        let region = loop {
            if cursor.is_null() {
                return None;
            }
            let candidate = unsafe { &*cursor };
            if fault_pc >= candidate.region_start
                && fault_pc < candidate.region_end
                && !(fault_pc >= candidate.stub_base && fault_pc < candidate.stub_end)
            {
                break candidate;
            }
            cursor = candidate.next;
        };
        let word = unsafe { (&*(fault_pc as *const AtomicU32)).load(Ordering::Acquire) };
        if self.in_place_nonatomic && is_relaxed_mem_word(word) {
            return Some(FaultAction::Redirect { host_pc: fault_pc });
        }
        if let Some(target) = region.existing_stub_target(fault_pc, word) {
            return Some(FaultAction::Redirect { host_pc: target });
        }
        decode_tso_word(word)?;

        let slot_idx =
            (((fault_pc >> 2).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 54) as usize & IN_FLIGHT_MASK;
        let slot = &self.in_flight[slot_idx];
        if slot
            .compare_exchange(0, fault_pc, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Some(FaultAction::Busy);
        }
        let _guard = InFlightGuard(slot);

        let word = unsafe { (&*(fault_pc as *const AtomicU32)).load(Ordering::Acquire) };
        if self.in_place_nonatomic && is_relaxed_mem_word(word) {
            return Some(FaultAction::Redirect { host_pc: fault_pc });
        }
        if let Some(target) = region.existing_stub_target(fault_pc, word) {
            return Some(FaultAction::Redirect { host_pc: target });
        }
        let decoded = decode_tso_word(word)?;
        if self.in_place_nonatomic {
            patch_code_word(platform, HostAddr::new(fault_pc), decoded.relaxed_word);
            return Some(FaultAction::Redirect { host_pc: fault_pc });
        }
        let Some(resume_pc) = fault_pc.checked_add(4) else {
            return Some(FaultAction::Unhandled);
        };
        let (stub_pc, branch_to_stub, branch_back) = loop {
            let cur = region.stub_count.load(Ordering::Relaxed);
            if cur >= region.stub_capacity {
                return Some(emulate_tso_access(decoded, resume_pc, machine));
            }
            let stub_pc = region.stub_base + u64::from(cur) * STUB_BYTES;
            let (Some(b_out), Some(b_back)) = (
                branch_to(fault_pc, stub_pc),
                branch_to(stub_pc + 8, resume_pc),
            ) else {
                return Some(emulate_tso_access(decoded, resume_pc, machine));
            };
            if region
                .stub_count
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                break (stub_pc, b_out, b_back);
            }
        };
        let [w0, w1, w2] = if decoded.is_store {
            let crm = if clean_store {
                DMB_STORE_CLEAN_CRM
            } else {
                DMB_STORE_CRM
            };
            [
                aarch64_asm::enc::dmb(crm),
                decoded.relaxed_word,
                branch_back,
            ]
        } else {
            [
                decoded.relaxed_word,
                aarch64_asm::enc::dmb(DMB_LOAD_CRM),
                branch_back,
            ]
        };
        let mut stub_patches = [
            CodePatchWord {
                addr: HostAddr::new(stub_pc),
                word: w0,
            },
            CodePatchWord {
                addr: HostAddr::new(stub_pc + 4),
                word: w1,
            },
            CodePatchWord {
                addr: HostAddr::new(stub_pc + 8),
                word: w2,
            },
        ];
        patch_code_words(platform, &mut stub_patches);
        patch_code_word(platform, HostAddr::new(fault_pc), branch_to_stub);
        Some(FaultAction::Redirect { host_pc: stub_pc })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn platform() -> CodeHeapPlatform {
        CodeHeapPlatform {
            page_size: || 4096,
            map_exec_region: |_| None,
            commit_exec_range: |_, _| true,
            unmap_exec_region: |_, _| true,
            protect_guard_page: |_, _| {},
            begin_write_window: || {},
            end_write_window: || {},
            sync_instruction_visibility: |_, _| {},
        }
    }

    #[test]
    fn load_redirects_and_retries_stale_alignment_faults() {
        let relaxed = aarch64_asm::encode::ldur(1, 2, 1, 0);
        let branch = aarch64_asm::enc::b(1);
        let mut words = [
            0,
            relaxed,
            aarch64_asm::enc::dmb(0x9),
            aarch64_asm::enc::b(-2),
        ];
        let entry = words.as_mut_ptr() as u64;
        let layout = PublishedCodeLayout::contiguous(
            core::num::NonZeroU64::new(entry).unwrap_or_else(|| unreachable!()),
            16,
        );
        let site = TsoSite::new(
            layout,
            TsoPatch::Load {
                fault_offset: 0,
                fallback_offset: 4,
                branch_word: branch,
            },
        )
        .unwrap_or_else(|| panic!("valid load fixup"));
        let platform = platform();

        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Access, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(words[0], 0);
        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
        assert_eq!(words[0], branch);
        assert_eq!(words[1], relaxed);
        assert_eq!(words[2], aarch64_asm::enc::dmb(0x9));
        assert_eq!(site.cold_pc(layout), Some(entry + 4));
        assert_eq!(
            site.resolve(layout, TsoRole::Cold, HostFaultKind::Access, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
    }

    #[test]
    fn store_rewrite_redirects_to_the_existing_cold_sequence() {
        let branch = aarch64_asm::enc::b(1);
        let mut words = [0_u32; 5];
        let entry = words.as_mut_ptr() as u64;
        let layout = PublishedCodeLayout::contiguous(
            core::num::NonZeroU64::new(entry).unwrap_or_else(|| unreachable!()),
            20,
        );
        let site = TsoSite::new(
            layout,
            TsoPatch::Store {
                fault_offset: 0,
                fallback_offset: 4,
                branch_word: branch,
            },
        )
        .unwrap_or_else(|| panic!("valid store fixup"));
        let platform = platform();

        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Access, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(words, [0; 5]);
        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );

        assert_eq!(words[0], branch);
        assert_eq!(
            site.resolve(layout, TsoRole::Cold, HostFaultKind::Alignment, &platform),
            FaultAction::Recover { state_pc: entry }
        );
        assert_eq!(
            site.resolve(layout, TsoRole::Hot, HostFaultKind::Alignment, &platform),
            FaultAction::Redirect { host_pc: entry + 4 }
        );
    }

    #[test]
    fn decode_tso_word_covers_all_widths_and_rejects_non_tso() {
        for (size, expected_load, expected_store) in [
            (
                1_u32,
                aarch64_asm::encode::ldurh(3, 5, 0),
                aarch64_asm::encode::sturh(31, 5, 0),
            ),
            (
                2_u32,
                aarch64_asm::encode::ldur(0, 3, 5, 0),
                aarch64_asm::encode::stur(0, 31, 5, 0),
            ),
            (
                3_u32,
                aarch64_asm::encode::ldur(1, 3, 5, 0),
                aarch64_asm::encode::stur(1, 31, 5, 0),
            ),
        ] {
            let size_bytes = match size {
                1 => 2,
                2 => 4,
                _ => 8,
            };
            assert_eq!(
                decode_tso_word(aarch64_asm::encode::ldar(size, 3, 5)),
                Some(DecodedTso {
                    is_store: false,
                    sign_extend_opc: 0,
                    size_bytes,
                    rt: 3,
                    rn: 5,
                    imm9: 0,
                    relaxed_word: expected_load,
                })
            );
            assert_eq!(
                decode_tso_word(aarch64_asm::encode::ldapr(size, 3, 5)),
                Some(DecodedTso {
                    is_store: false,
                    sign_extend_opc: 0,
                    size_bytes,
                    rt: 3,
                    rn: 5,
                    imm9: 0,
                    relaxed_word: expected_load,
                })
            );
            assert_eq!(
                decode_tso_word(aarch64_asm::encode::stlr(size, 31, 5)),
                Some(DecodedTso {
                    is_store: true,
                    sign_extend_opc: 0,
                    size_bytes,
                    rt: 31,
                    rn: 5,
                    imm9: 0,
                    relaxed_word: expected_store,
                })
            );
            for imm9 in [-256, -13, 0, 17, 255] {
                let ldur_imm = match size {
                    1 => aarch64_asm::encode::ldurh(5, 5, imm9),
                    2 => aarch64_asm::encode::ldur(0, 5, 5, imm9),
                    _ => aarch64_asm::encode::ldur(1, 5, 5, imm9),
                };
                let stur_imm = match size {
                    1 => aarch64_asm::encode::sturh(7, 5, imm9),
                    2 => aarch64_asm::encode::stur(0, 7, 5, imm9),
                    _ => aarch64_asm::encode::stur(1, 7, 5, imm9),
                };
                assert_eq!(
                    decode_tso_word(aarch64_asm::encode::ldapur(size, 5, 5, imm9)),
                    Some(DecodedTso {
                        is_store: false,
                        sign_extend_opc: 0,
                        size_bytes,
                        rt: 5,
                        rn: 5,
                        imm9,
                        relaxed_word: ldur_imm,
                    })
                );
                assert_eq!(
                    decode_tso_word(aarch64_asm::encode::stlur(size, 7, 5, imm9)),
                    Some(DecodedTso {
                        is_store: true,
                        sign_extend_opc: 0,
                        size_bytes,
                        rt: 7,
                        rn: 5,
                        imm9,
                        relaxed_word: stur_imm,
                    })
                );
            }
        }
        assert_eq!(
            decode_tso_word(aarch64_asm::encode::ldapursh(1, 4, 6, -8)),
            Some(DecodedTso {
                is_store: false,
                sign_extend_opc: 2,
                size_bytes: 2,
                rt: 4,
                rn: 6,
                imm9: -8,
                relaxed_word: aarch64_asm::encode::ldursh(1, 4, 6, -8),
            })
        );
        assert_eq!(
            decode_tso_word(aarch64_asm::encode::ldapursh(0, 4, 6, 12)),
            Some(DecodedTso {
                is_store: false,
                sign_extend_opc: 3,
                size_bytes: 2,
                rt: 4,
                rn: 6,
                imm9: 12,
                relaxed_word: aarch64_asm::encode::ldursh(0, 4, 6, 12),
            })
        );
        assert_eq!(
            decode_tso_word(aarch64_asm::encode::ldapursw(4, 6, 20)),
            Some(DecodedTso {
                is_store: false,
                sign_extend_opc: 2,
                size_bytes: 4,
                rt: 4,
                rn: 6,
                imm9: 20,
                relaxed_word: aarch64_asm::encode::ldursw(4, 6, 20),
            })
        );
        assert_eq!(decode_tso_word(aarch64_asm::encode::ldar(0, 1, 2)), None);
        assert_eq!(decode_tso_word(aarch64_asm::encode::stlr(0, 1, 2)), None);
        assert_eq!(
            decode_tso_word(aarch64_asm::encode::ldapur(0, 1, 2, 4)),
            None
        );
        assert_eq!(
            decode_tso_word(aarch64_asm::encode::stlur(0, 1, 2, 4)),
            None
        );
        assert_eq!(decode_tso_word(aarch64_asm::encode::ldur(1, 1, 2, 0)), None);
        assert_eq!(decode_tso_word(aarch64_asm::encode::stur(1, 1, 2, 0)), None);
        assert_eq!(decode_tso_word(aarch64_asm::enc::swpal(3, 1, 2, 3)), None);
    }

    #[test]
    fn lazy_tso_pool_deduplicates_retries_maps_cold_pcs_and_handles_exhaustion() {
        let mut region = [0_u32; 16];
        let base = region.as_mut_ptr() as u64;
        region[6] = aarch64_asm::encode::ldapur(3, 2, 2, -16);
        region[7] = aarch64_asm::encode::stlur(2, 31, 4, 12);
        region[8] = aarch64_asm::encode::ldar(1, 6, 7);
        let pool = LazyTsoPool::default();
        pool.register_locked(CodeRegionStubPool {
            region_start: base,
            region_end: base + 64,
            stub_base: base,
            stub_len: 24,
            generation: 1,
        });
        let plat = platform();

        struct MockMachine([u64; 31]);
        impl MachineState for MockMachine {
            fn gpr(&self, index: u8) -> Option<u64> {
                self.0.get(usize::from(index)).copied()
            }
        }

        let mut mem = [0_u8; 16];
        mem[1..3].copy_from_slice(&0x5678_u16.to_le_bytes());
        let mut regs = [0_u64; 31];
        regs[7] = mem.as_ptr() as u64 + 1;
        let machine = MockMachine(regs);

        let load_pc = base + 24;
        assert_eq!(
            pool.resolve_alignment(load_pc, false, &plat, &machine),
            Some(FaultAction::Redirect { host_pc: base })
        );
        assert_eq!(region[0], aarch64_asm::encode::ldur(1, 2, 2, -16));
        assert_eq!(region[1], aarch64_asm::enc::dmb(0x9));
        assert_eq!(region[2], aarch64_asm::enc::b(5));
        assert_eq!(region[6], aarch64_asm::enc::b(-6));
        assert_eq!(pool.lookup_stub_hot_pc(base), Some(load_pc));
        assert_eq!(pool.lookup_stub_hot_pc(base + 4), None);
        assert_eq!(pool.lookup_stub_hot_pc(base + 8), None);
        assert_eq!(
            pool.resolve_alignment(load_pc, false, &plat, &machine),
            Some(FaultAction::Redirect { host_pc: base })
        );

        let store_pc = base + 28;
        assert_eq!(
            pool.resolve_alignment(store_pc, false, &plat, &machine),
            Some(FaultAction::Redirect { host_pc: base + 12 })
        );
        assert_eq!(region[3], aarch64_asm::enc::dmb(0xb));
        assert_eq!(region[4], aarch64_asm::encode::stur(0, 31, 4, 12));
        assert_eq!(region[5], aarch64_asm::enc::b(3));
        assert_eq!(region[7], aarch64_asm::enc::b(-4));
        assert_eq!(pool.lookup_stub_hot_pc(base + 12), None);
        assert_eq!(pool.lookup_stub_hot_pc(base + 16), Some(store_pc));
        assert_eq!(pool.lookup_stub_hot_pc(base + 20), None);

        let third_pc = base + 32;
        assert_eq!(
            pool.resolve_alignment(third_pc, false, &plat, &machine),
            Some(FaultAction::Emulated {
                host_pc: third_pc + 4,
                register: 6,
                value: 0x5678,
            })
        );
    }

    #[test]
    fn lazy_tso_pool_in_place_nonatomic_patches_without_stubs_and_handles_retries() {
        struct EmptyMachine;
        impl MachineState for EmptyMachine {
            fn gpr(&self, _index: u8) -> Option<u64> {
                None
            }
        }
        let machine = EmptyMachine;

        let mut region = [0_u32; 16];
        let base = region.as_mut_ptr() as u64;
        region[6] = aarch64_asm::encode::ldapr(3, 2, 7);
        region[7] = aarch64_asm::encode::stlur(2, 31, 4, 12);
        region[8] = aarch64_asm::encode::ldapur(1, 5, 6, -4);
        let pool = LazyTsoPool::new(true);
        pool.register_locked(CodeRegionStubPool {
            region_start: base,
            region_end: base + 64,
            stub_base: base,
            stub_len: 12,
            generation: 1,
        });
        let plat = platform();

        let load_pc = base + 24;
        assert_eq!(
            pool.resolve_alignment(load_pc, false, &plat, &machine),
            Some(FaultAction::Redirect { host_pc: load_pc })
        );
        assert_eq!(region[6], aarch64_asm::encode::ldur(1, 2, 7, 0));
        assert!(is_relaxed_mem_word(region[6]));
        assert_eq!(
            pool.resolve_alignment(load_pc, false, &plat, &machine),
            Some(FaultAction::Redirect { host_pc: load_pc })
        );

        let store_pc = base + 28;
        assert_eq!(
            pool.resolve_alignment(store_pc, false, &plat, &machine),
            Some(FaultAction::Redirect { host_pc: store_pc })
        );
        assert_eq!(region[7], aarch64_asm::encode::stur(0, 31, 4, 12));
        assert!(is_relaxed_mem_word(region[7]));

        let half_pc = base + 32;
        assert_eq!(
            pool.resolve_alignment(half_pc, false, &plat, &machine),
            Some(FaultAction::Redirect { host_pc: half_pc })
        );
        assert_eq!(region[8], aarch64_asm::encode::ldurh(5, 6, -4));
        assert!(is_relaxed_mem_word(region[8]));
        assert_eq!(region[0], 0);
    }

    #[test]
    fn lazy_tso_pool_clean_store_uses_dmb_ishst() {
        struct EmptyMachine;
        impl MachineState for EmptyMachine {
            fn gpr(&self, _index: u8) -> Option<u64> {
                None
            }
        }
        let mut region = [0_u32; 16];
        let base = region.as_mut_ptr() as u64;
        region[6] = aarch64_asm::encode::stlur(3, 2, 4, 8);
        let pool = LazyTsoPool::default();
        pool.register_locked(CodeRegionStubPool {
            region_start: base,
            region_end: base + 64,
            stub_base: base,
            stub_len: 12,
            generation: 1,
        });
        let plat = platform();
        let store_pc = base + 24;
        assert_eq!(
            pool.resolve_alignment(store_pc, true, &plat, &EmptyMachine),
            Some(FaultAction::Redirect { host_pc: base })
        );
        assert_eq!(region[0], aarch64_asm::enc::dmb(0xa));
        assert_eq!(region[1], aarch64_asm::encode::stur(1, 2, 4, 8));
        assert_eq!(pool.lookup_stub_hot_pc(base + 4), Some(store_pc));
    }
}
