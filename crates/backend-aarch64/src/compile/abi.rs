use alloc::{vec, vec::Vec};

use aarch64_asm::{AssembleError, CodeWriter, enc, jit};
use aarch64_codegen::{
    Aarch64Features, CallClobbers, CompileConfig, CompiledCode, CompiledCodeParts, CompiledExit,
    CompiledExitTarget, CompiledTsoPatch, Gpr, GprClass, GuestAddressSlot, RegisterBank,
    RegisterSet, VectorClass, emit_preserving_call_stub, emit_preserving_gpr_call_stub,
};
use aarch64_ir::{
    ExitReason, LegacyStateFormat as IrLegacyStateFormat, Signedness, SyscallAbi, TrapKind,
    XsaveFormat as IrXsaveFormat,
};
use iced_x86::{FlowControl, OpKind};
use runtime::callret::CALLRET_STACK_ENTRY_SIZE;
use runtime::code::{
    CodeRange, CodeVersion, EntrypointTemplate, JIT_LINK_EXIT_PTR_TAG, JIT_MISS_CALL_TOKEN,
    JIT_MISS_INDIRECT_TOKEN, JIT_MISS_RETURN_TOKEN,
};
#[cfg(target_arch = "arm64ec")]
use runtime::compile::StaticTarget;
use runtime::compile::{CodeSource, CompileRequest};
use runtime::context::{Gpr as GuestGpr, GuestContextLayout};
use runtime::execution::{
    EXIT_NEXT_RIP_IN_ARG0, EXIT_RECORD_VALID, ExitTag, IntegerDivide, LegacyStateFormat,
    encode_host_exit,
};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
use runtime::ret_cache::{
    RET_CACHE_BUCKET_SHIFT, RET_CACHE_GUEST_SHIFT, RET_CACHE_NATIVE_EXIT_TAG,
    RET_CACHE_NATIVE_TARGET_TAG,
};

use crate::config::{HostFeatures, RegisterConstraints};
use crate::link::{PendingIndirectCallIc, PendingLink};
use crate::recovery::CallReturnSite;
use crate::shared::abi::JIT_ABI;
use crate::shared::error::BackendError;

use super::AddressMode;
use super::decode::DecodedSuperBlock;
use super::output::{Aarch64CompileOutput, GuestAddressRelocation, TemplateAddressRelocation};
use super::tso::TsoPatch;

const STATE_BASE: u8 = JIT_ABI.context;
const CODEGEN_RESULT: u8 = JIT_ABI.codegen.result;
const CACHE_ADDR: u8 = JIT_ABI.runtime.cache_address;
const ABI_SCRATCH: u8 = JIT_ABI.runtime.resolver_scratch;
const TRANSFER_VALUE: u8 = JIT_ABI.runtime.transfer;
const CALLRET_SP: u8 = JIT_ABI.shadow_stack;
const FLAG_PF: u8 = JIT_ABI.flags.pf;
const FLAG_AF: u8 = JIT_ABI.flags.af;
const CALLRET_STEP: i32 = (CALLRET_STACK_ENTRY_SIZE / 8) as i32;
const HOST_CALLEE_GPRS: [u8; 12] = JIT_ABI.preserved.gprs;
const HOST_CALLEE_VECTORS: [u8; 8] = JIT_ABI.preserved.vectors;
const HOST_GPR_SAVE_SLOTS: i32 = HOST_CALLEE_GPRS.len() as i32;
const HOST_VECTOR_SAVE_SLOTS: i32 = HOST_CALLEE_VECTORS.len() as i32 * 2;
const HOST_FP_SAVE_SLOTS: i32 = 2;
const HOST_FP_SAVE_SLOT: i32 = HOST_GPR_SAVE_SLOTS + HOST_VECTOR_SAVE_SLOTS;
const HOST_FP_SAVE_OFFSET: i32 = HOST_FP_SAVE_SLOT * 8;
const HOST_NATIVE_RESUME_SLOT: i32 = HOST_FP_SAVE_SLOT + HOST_FP_SAVE_SLOTS;
const HOST_NATIVE_RESUME_SLOTS: i32 = if cfg!(target_arch = "arm64ec") { 2 } else { 0 };
const HOST_NATIVE_FLAGS_SLOT: i32 = HOST_NATIVE_RESUME_SLOT + HOST_NATIVE_RESUME_SLOTS;
const HOST_NATIVE_FLAGS_SLOTS: i32 = if cfg!(target_arch = "arm64ec") { 2 } else { 0 };
const HOST_SAVE_SLOTS: i32 = HOST_NATIVE_FLAGS_SLOT + HOST_NATIVE_FLAGS_SLOTS;
const ABI_ARG0: u8 = 0;
const ABI_ARG1: u8 = 1;
const ABI_ARG2: u8 = 2;
const ALLOCATABLE_GPRS: u32 = JIT_ABI.codegen.allocatable_gprs;
const SCRATCH_GPRS: u32 = JIT_ABI.codegen.scratch_gprs;
const INLINE_CACHE_PATCH_WORDS: u8 = if cfg!(target_arch = "arm64ec") { 9 } else { 7 };
const INLINE_CALL_PATCH_WORDS: u8 = if cfg!(target_arch = "arm64ec") { 12 } else { 11 };
const INLINE_DIRECT_CALL_PATCH_WORDS: u8 = 4;
const INLINE_RETURN_PATCH_WORDS: u8 = 5;
const MAX_INLINE_PATCH_WORDS: usize = 32;
// The tagged patch pointer precedes three miss instructions and the 12-byte record.

const _: () = assert!(CALLRET_STACK_ENTRY_SIZE == 16);
const _: () = assert!(GuestContextLayout::RET_CACHE_PTR.is_multiple_of(8));
const _: () = assert!(GuestContextLayout::RET_CACHE_MASK == GuestContextLayout::RET_CACHE_PTR + 8);
const _: () = assert!(GuestContextLayout::RET_CACHE_PTR / 8 < 64);
const _: () = assert!(GuestContextLayout::GPR_BASE / 8 + 14 < 64);
const _: () = assert!(GuestContextLayout::XMM_BASE / 16 + 14 < 64);
const _: () = assert!(HOST_SAVE_SLOTS % 2 == 0);
const _: () = assert!(HOST_FP_SAVE_SLOT + HOST_FP_SAVE_SLOTS <= HOST_SAVE_SLOTS);
const _: () = assert!(HOST_NATIVE_RESUME_SLOT + HOST_NATIVE_RESUME_SLOTS <= HOST_SAVE_SLOTS);
const _: () = assert!(HOST_NATIVE_FLAGS_SLOT + HOST_NATIVE_FLAGS_SLOTS <= HOST_SAVE_SLOTS);

struct PatchWords {
    words: [u32; MAX_INLINE_PATCH_WORDS],
    len: usize,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum CallRetStackMode {
    Checked,
    Guarded,
}

impl CallRetStackMode {
    #[must_use]
    const fn from_guard_pages(enabled: bool) -> Self {
        if enabled {
            Self::Guarded
        } else {
            Self::Checked
        }
    }

    #[must_use]
    const fn supports_inline_call(self) -> bool {
        matches!(self, Self::Guarded)
    }

    #[must_use]
    const fn needs_push_bounds_check(self) -> bool {
        matches!(self, Self::Checked)
    }
}

struct ExitEmitter<'a> {
    words: &'a mut Vec<u32>,
    decoded: &'a DecodedSuperBlock,
    #[cfg(target_arch = "arm64ec")]
    source: &'a dyn CodeSource,
    block_entries: &'a [BlockEntryLayout],
    frame: u32,
    body_start: usize,
    code_start: usize,
    callret_stack: CallRetStackMode,
    pending_links: Vec<PendingLink>,
    pending_indirect_call_ics: Vec<PendingIndirectCallIc>,
    call_returns: &'a mut Vec<CallReturnSite>,
    /// Set when a call pushes a host return address into this unit's code
    /// onto the call/return stack.
    pushes_callret: &'a mut bool,
    link_miss_stub: Option<usize>,
    return_stubs: [Option<usize>; 32],
    address_relocations: &'a mut AddressRelocations,
}

struct AddressRelocations {
    mode: AddressMode,
    code_start: usize,
    entries: Vec<GuestAddressRelocation>,
    template_entries: Vec<TemplateAddressRelocation>,
}

impl AddressRelocations {
    fn new(mode: AddressMode, code_start: usize) -> Self {
        Self {
            mode,
            code_start,
            entries: Vec::new(),
            template_entries: Vec::new(),
        }
    }

    fn word_offset(&self, absolute: usize) -> Result<u32, BackendError> {
        absolute
            .checked_sub(self.code_start)
            .and_then(|offset| u32::try_from(offset).ok())
            .ok_or(BackendError::CodeTooLarge)
    }

    fn record(&mut self, word_offset: u32, register: u8, guest_address: u64, encoding_mask: u8) {
        if self.mode == AddressMode::Template {
            self.template_entries.push(TemplateAddressRelocation {
                word_offset,
                register,
                guest_address,
                encoding_mask,
            });
        } else {
            self.entries.push(GuestAddressRelocation {
                word_offset,
                register,
                guest_address,
            });
        }
    }

    fn emit(
        &mut self,
        words: &mut Vec<u32>,
        register: u8,
        guest_address: u64,
    ) -> Result<(), BackendError> {
        if self.mode == AddressMode::Compact {
            emit_u64(words, register, guest_address);
            return Ok(());
        }
        let word_offset = self.word_offset(words.len())?;
        let encoding_mask = if self.mode == AddressMode::Template {
            emit_u64(words, register, guest_address)
        } else {
            emit_u64_fixed(words, register, guest_address);
            0xf
        };
        self.record(word_offset, register, guest_address, encoding_mask);
        Ok(())
    }

    fn body_word_offset(&self, body_start: usize, slot_offset: u32) -> Result<u32, BackendError> {
        let absolute = body_start
            .checked_add(slot_offset as usize)
            .ok_or(BackendError::CodeTooLarge)?;
        self.word_offset(absolute)
    }

    fn append_body_slots(
        &mut self,
        body_start: usize,
        slots: Vec<GuestAddressSlot>,
    ) -> Result<(), BackendError> {
        // Validate the whole batch before appending any records.
        for slot in &slots {
            self.body_word_offset(body_start, slot.word_offset)?;
        }
        if self.mode == AddressMode::Template {
            self.template_entries.reserve(slots.len());
        } else {
            self.entries.reserve(slots.len());
        }
        for slot in slots {
            let word_offset = self.body_word_offset(body_start, slot.word_offset)?;
            self.record(word_offset, slot.register, slot.guest_address, 0xf);
        }
        Ok(())
    }
}

#[derive(Copy, Clone)]
struct BlockEntryLayout {
    guest_rip: u64,
    body: usize,
    linked: Option<usize>,
}

const LINK_VENEER_WORDS: usize = 4;

impl PatchWords {
    const fn new() -> Self {
        Self {
            words: [0; MAX_INLINE_PATCH_WORDS],
            len: 0,
        }
    }

    fn push(&mut self, word: u32) -> bool {
        let Some(slot) = self.words.get_mut(self.len) else {
            return false;
        };
        *slot = word;
        self.len += 1;
        true
    }

    fn emit(
        &mut self,
        emit: impl FnOnce(&mut CodeWriter<'_>) -> Result<(), AssembleError>,
    ) -> Result<(), BackendError> {
        let mut writer = CodeWriter::new(&mut self.words[self.len..]);
        emit(&mut writer).map_err(BackendError::AbiAssembly)?;
        self.len += writer.pos();
        Ok(())
    }

    fn set(&mut self, index: usize, word: u32) {
        self.words[index] = word;
    }

    fn as_slice(&self) -> &[u32] {
        &self.words[..self.len]
    }
}

impl<'a> ExitEmitter<'a> {
    fn emit_all(
        mut self,
        exits: &[CompiledExit],
        single_instruction: bool,
    ) -> Result<(Vec<PendingLink>, Vec<PendingIndirectCallIc>), BackendError> {
        for &exit in exits {
            let branch = self
                .body_start
                .checked_add(exit.word_offset() as usize)
                .ok_or(BackendError::CodeTooLarge)?;
            self.emit(exit, branch, single_instruction)?;
        }
        Ok((self.pending_links, self.pending_indirect_call_ics))
    }

    fn emit(
        &mut self,
        exit: CompiledExit,
        branch: usize,
        single_instruction: bool,
    ) -> Result<(), BackendError> {
        if self.words.get(branch) != Some(&enc::ret(30)) {
            return Err(BackendError::ExitSite {
                word_offset: exit.word_offset(),
            });
        }
        if single_instruction {
            self.redirect(branch)?;
            return emit_runtime_exit(
                self.words,
                exit,
                self.decoded,
                self.frame,
                self.address_relocations,
            );
        }
        #[cfg(target_arch = "arm64ec")]
        if let Some(target) = native_target(exit, self.source) {
            self.redirect(branch)?;
            if exit.reason() == ExitReason::Call {
                return self.emit_call(exit, Some(target));
            }
            return emit_native_exit(self.words, target, self.frame, self.address_relocations);
        }
        if exit.reason() == ExitReason::Return
            && exit.uses_callret_prediction()
            && self.try_emit_inline_ret(exit, branch)?
        {
            return Ok(());
        }
        if exit.reason() == ExitReason::Call
            && matches!(exit.target(), CompiledExitTarget::Guest(_))
            && self.callret_stack.supports_inline_call()
            && self.try_emit_inline_direct_call(exit, branch)?
        {
            return Ok(());
        }
        if exit.reason() == ExitReason::Call
            && matches!(exit.target(), CompiledExitTarget::Register(_))
            && self.callret_stack.supports_inline_call()
            && self.try_emit_inline_call(exit, branch)?
        {
            return Ok(());
        }
        if exit.reason() == ExitReason::Indirect
            && try_emit_inline_cached_exit(
                self.words,
                exit,
                self.decoded,
                self.frame,
                branch,
                self.address_relocations,
            )?
        {
            return Ok(());
        }
        if let Some(stub) = self.shared_return_stub(exit)? {
            self.words[branch] = enc::b(branch_delta(branch, stub)?);
            return Ok(());
        }

        let stub = self.redirect(branch)?;
        match exit.reason() {
            ExitReason::Call => self.emit_call(exit, None),
            ExitReason::Return => {
                if exit.uses_callret_prediction() {
                    self.emit_ret(exit)?;
                    let target = cache_target(exit).ok_or(BackendError::ExitSite {
                        word_offset: exit.word_offset(),
                    })?;
                    self.return_stubs[target.index() as usize] = Some(stub);
                } else {
                    self.emit_return_lookup(exit)?;
                }
                Ok(())
            }
            _ if link_target(exit).is_some() => {
                self.pending_links.push(emit_link_exit(
                    self.words,
                    exit,
                    self.decoded,
                    self.frame,
                    branch,
                    &mut self.link_miss_stub,
                    self.code_start,
                )?);
                Ok(())
            }
            _ if cache_target(exit).is_some() => emit_cached_exit(
                self.words,
                exit,
                self.decoded,
                self.frame,
                self.body_start,
                self.address_relocations,
            ),
            _ => emit_runtime_exit(
                self.words,
                exit,
                self.decoded,
                self.frame,
                self.address_relocations,
            ),
        }
    }

    fn redirect(&mut self, branch: usize) -> Result<usize, BackendError> {
        let stub = self.words.len();
        self.words[branch] = enc::b(branch_delta(branch, stub)?);
        Ok(stub)
    }

    fn shared_return_stub(&self, exit: CompiledExit) -> Result<Option<usize>, BackendError> {
        if exit.reason() != ExitReason::Return || !exit.uses_callret_prediction() {
            return Ok(None);
        }
        let target = cache_target(exit).ok_or(BackendError::ExitSite {
            word_offset: exit.word_offset(),
        })?;
        Ok(self.return_stubs[target.index() as usize])
    }

    fn emit_call(
        &mut self,
        exit: CompiledExit,
        native_target: Option<u64>,
    ) -> Result<(), BackendError> {
        let transfer_start = self.words.len();
        emit_exit_prefix(self.words, self.frame);
        let return_address = exit.return_address().ok_or(BackendError::ExitSite {
            word_offset: exit.word_offset(),
        })?;
        let return_rip = self
            .decoded
            .next_ip(exit.guest_ip())
            .ok_or(BackendError::EmptyBlock)?;
        let return_adr = self.words.len();
        self.words.push(enc::adr(TRANSFER_VALUE.into(), 0));
        *self.pushes_callret = true;
        emit_callret_push(
            self.words,
            return_address.index(),
            TRANSFER_VALUE,
            self.callret_stack,
        )?;

        let landing = if let Some(target) = native_target {
            self.address_relocations
                .emit(self.words, TRANSFER_VALUE, target)?;
            self.words.push(enc::movz(1, 30, 1, 0));
            emit_shared_tail(self.words, GuestContextLayout::JIT_NATIVE_EXIT_ENTRY)?;
            None
        } else {
            match exit.target() {
                CompiledExitTarget::Guest(_) => {
                    let call = self.words.len();
                    self.words.push(enc::bl(1));
                    self.words.push(enc::b(0));
                    self.pending_links.push(emit_link(
                        self.words,
                        exit,
                        self.decoded,
                        Some(call),
                        &mut self.link_miss_stub,
                        self.code_start,
                    )?);
                    Some(call + 1)
                }
                CompiledExitTarget::Register(_) => {
                    // The lookup tail-transfers to either guest code or the
                    // runtime, so seed the return predictor before entering it.
                    let call = self.words.len();
                    self.words.push(enc::bl(2));
                    self.words.push(enc::b(0));
                    emit_cache(self.words, exit, self.decoded, self.address_relocations)?;
                    Some(call + 1)
                }
                CompiledExitTarget::None => {
                    return Err(BackendError::ExitSite {
                        word_offset: exit.word_offset(),
                    });
                }
            }
        };

        let continuation = if let Some(landing) = landing {
            self.patch_continuation(return_rip, transfer_start, landing)?;
            landing
        } else {
            continuation_target(
                self.words,
                &mut self.pending_links,
                &mut self.link_miss_stub,
                return_rip,
                self.block_entries,
                self.code_start,
            )?
        };
        self.words[return_adr] =
            enc::adr(TRANSFER_VALUE.into(), adr_delta(return_adr, continuation)?);
        Ok(())
    }

    fn patch_continuation(
        &mut self,
        return_rip: u64,
        transfer_start: usize,
        site: usize,
    ) -> Result<(), BackendError> {
        self.patch_continuation_with_end(return_rip, transfer_start, site, site + 1)
    }

    fn patch_continuation_with_end(
        &mut self,
        return_rip: u64,
        transfer_start: usize,
        site: usize,
        fallthrough_end: usize,
    ) -> Result<(), BackendError> {
        if let Some(target) = self
            .block_entries
            .iter()
            .find(|entry| entry.guest_rip == return_rip)
            .and_then(|entry| entry.linked)
        {
            self.words[site] = if target == site + 1 || target == fallthrough_end {
                enc::nop()
            } else {
                enc::b(branch_delta(site, target)?)
            };
        } else {
            self.pending_links.push(emit_continuation(
                self.words,
                &mut self.link_miss_stub,
                return_rip,
                self.code_start,
                Some(site),
            )?);
        }
        self.call_returns.push(CallReturnSite {
            transfer_word_offset: published_byte_offset(self.code_start, transfer_start)? / 4,
            word_offset: published_byte_offset(self.code_start, site)? / 4,
            guest_ip: return_rip,
        });
        Ok(())
    }

    fn emit_ret(&mut self, exit: CompiledExit) -> Result<(), BackendError> {
        emit_exit_prefix(self.words, self.frame);
        let target = cache_target(exit).ok_or(BackendError::ExitSite {
            word_offset: exit.word_offset(),
        })?;
        let return_reg = if target.index() == 30 {
            TRANSFER_VALUE
        } else {
            30
        };
        self.words.push(enc::ldp_post(
            1,
            ABI_SCRATCH.into(),
            return_reg.into(),
            CALLRET_SP.into(),
            CALLRET_STEP,
        ));
        let empty = self.words.len();
        self.words.push(enc::cbz(1, return_reg.into(), 0));
        self.words.push(enc::sub_shifted(
            1,
            ABI_SCRATCH.into(),
            ABI_SCRATCH.into(),
            target.index().into(),
            0,
            0,
        ));
        let mismatch = self.words.len();
        self.words.push(enc::cbnz(1, ABI_SCRATCH.into(), 0));
        self.words.push(enc::ret(return_reg.into()));
        let fallback = self.words.len();
        self.words[empty] = enc::cbz(1, return_reg.into(), branch19_delta(empty, fallback)?);
        self.words[mismatch] =
            enc::cbnz(1, ABI_SCRATCH.into(), branch19_delta(mismatch, fallback)?);
        self.words.push(enc::ldr_uoff(
            1,
            CALLRET_SP.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::CALLRET_STACK_END, 8)?,
        ));
        emit_cache(self.words, exit, self.decoded, self.address_relocations)
    }

    fn emit_return_lookup(&mut self, exit: CompiledExit) -> Result<(), BackendError> {
        emit_exit_prefix(self.words, self.frame);
        let target = cache_target(exit).ok_or(BackendError::ExitSite {
            word_offset: exit.word_offset(),
        })?;
        self.emit_shared_return_lookup(exit, target)
    }

    fn emit_shared_return_lookup(
        &mut self,
        exit: CompiledExit,
        target: Gpr,
    ) -> Result<(), BackendError> {
        if target.index() != TRANSFER_VALUE {
            self.words.push(enc::orr_shifted(
                1,
                TRANSFER_VALUE.into(),
                31,
                target.index().into(),
                0,
                0,
            ));
        }
        self.words.push(enc::ldr_uoff(
            1,
            ABI_SCRATCH.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::JIT_RETURN_LOOKUP_ENTRY, 8)?,
        ));
        self.words.push(enc::blr(ABI_SCRATCH.into()));
        emit_return_miss_record(
            self.words,
            exit,
            self.decoded,
            gpr(TRANSFER_VALUE),
            self.address_relocations,
        )?;
        emit_cache_miss_tail(self.words, ExitReason::Return)
    }

    fn try_emit_inline_ret(
        &mut self,
        exit: CompiledExit,
        patch_start: usize,
    ) -> Result<bool, BackendError> {
        let Some((_, patch_end)) = inline_patch_bounds(self.words, exit, patch_start)? else {
            return Ok(false);
        };
        let target = cache_target(exit).ok_or(BackendError::ExitSite {
            word_offset: exit.word_offset(),
        })?;
        let return_reg = if target.index() == 30 {
            TRANSFER_VALUE
        } else {
            30
        };
        let mut hot = PatchWords::new();
        if !emit_frame_close_patch(&mut hot, self.frame)
            || !hot.push(enc::ldp_post(
                1,
                ABI_SCRATCH.into(),
                return_reg.into(),
                CALLRET_SP.into(),
                CALLRET_STEP,
            ))
        {
            return Ok(false);
        }
        let empty = hot.len;
        if !hot.push(enc::cbz(1, return_reg.into(), 0))
            || !hot.push(enc::sub_shifted(
                1,
                ABI_SCRATCH.into(),
                ABI_SCRATCH.into(),
                target.index().into(),
                0,
                0,
            ))
        {
            return Ok(false);
        }
        let mismatch = hot.len;
        if !hot.push(enc::cbnz(1, ABI_SCRATCH.into(), 0))
            || !hot.push(enc::ret(return_reg.into()))
        {
            return Ok(false);
        }

        let fallback = self.words.len();
        let (source_rip, stack_increment) = return_miss_details(exit, self.decoded)?;
        if stack_increment == 8 {
            self.words.push(enc::orr_shifted(
                1,
                TRANSFER_VALUE.into(),
                31,
                target.index().into(),
                0,
                0,
            ));
            self.address_relocations.emit(self.words, 30, source_rip)?;
            emit_shared_tail(self.words, GuestContextLayout::JIT_RETURN_CACHE_ENTRY)?;
        } else {
            self.words.push(enc::ldr_uoff(
                1,
                CALLRET_SP.into(),
                STATE_BASE.into(),
                scaled_offset(GuestContextLayout::CALLRET_STACK_END, 8)?,
            ));
            emit_cache(self.words, exit, self.decoded, self.address_relocations)?;
        }
        hot.set(
            empty,
            enc::cbz(
                1,
                return_reg.into(),
                branch19_delta(patch_start + empty, fallback)?,
            ),
        );
        hot.set(
            mismatch,
            enc::cbnz(
                1,
                ABI_SCRATCH.into(),
                branch19_delta(patch_start + mismatch, fallback)?,
            ),
        );
        install_inline_patch(self.words, patch_start, patch_end, &hot)
    }

    fn try_emit_inline_direct_call(
        &mut self,
        exit: CompiledExit,
        patch_start: usize,
    ) -> Result<bool, BackendError> {
        let Some((patch_words, patch_end)) = inline_patch_bounds(self.words, exit, patch_start)?
        else {
            return Ok(false);
        };
        let return_address = exit.return_address().ok_or(BackendError::ExitSite {
            word_offset: exit.word_offset(),
        })?;
        let return_rip = self
            .decoded
            .next_ip(exit.guest_ip())
            .ok_or(BackendError::EmptyBlock)?;
        let mut hot = PatchWords::new();
        if !emit_frame_close_patch(&mut hot, self.frame) {
            return Ok(false);
        }
        let return_adr = hot.len;
        if !hot.push(enc::adr(TRANSFER_VALUE.into(), 0))
            || !hot.push(enc::stp_pre(
                1,
                return_address.index().into(),
                TRANSFER_VALUE.into(),
                CALLRET_SP.into(),
                -CALLRET_STEP,
            ))
            || !hot.push(enc::bl(1))
            || !hot.push(enc::b(0))
            || hot.len > patch_words
        {
            return Ok(false);
        }
        let call = hot.len - 2;
        let landing = call + 1;
        *self.pushes_callret = true;
        let link = emit_link(
            self.words,
            exit,
            self.decoded,
            Some(patch_start + call),
            &mut self.link_miss_stub,
            self.code_start,
        )?;
        hot.set(call, link.fallback_word);
        self.pending_links.push(link);
        self.patch_continuation_with_end(return_rip, patch_start, patch_start + landing, patch_end)?;
        hot.set(landing, self.words[patch_start + landing]);
        hot.set(
            return_adr,
            enc::adr(
                TRANSFER_VALUE.into(),
                adr_delta(patch_start + return_adr, patch_start + landing)?,
            ),
        );
        install_inline_patch(self.words, patch_start, patch_end, &hot)
    }

    fn try_emit_inline_call(
        &mut self,
        exit: CompiledExit,
        patch_start: usize,
    ) -> Result<bool, BackendError> {
        let Some((patch_words, patch_end)) = inline_patch_bounds(self.words, exit, patch_start)?
        else {
            return Ok(false);
        };
        let target = cache_target(exit).ok_or(BackendError::ExitSite {
            word_offset: exit.word_offset(),
        })?;
        let return_address = exit.return_address().ok_or(BackendError::ExitSite {
            word_offset: exit.word_offset(),
        })?;
        let return_rip = self
            .decoded
            .next_ip(exit.guest_ip())
            .ok_or(BackendError::EmptyBlock)?;
        #[cfg(not(target_arch = "arm64ec"))]
        if self.frame <= 4095 && patch_words >= 10 {
            let mut hot = PatchWords::new();
            if emit_frame_close_patch(&mut hot, self.frame) && hot.len + 10 <= patch_words {
                let gate_in_hot = hot.len;
                hot.push(enc::b(0));
                for _ in 0..5 {
                    hot.push(enc::nop());
                }
                let adr_in_hot = hot.len;
                hot.push(enc::adr(CACHE_ADDR.into(), 12));
                hot.push(enc::stp_pre(
                    1,
                    return_address.index().into(),
                    CACHE_ADDR.into(),
                    CALLRET_SP.into(),
                    -CALLRET_STEP,
                ));
                hot.push(enc::blr(ABI_SCRATCH.into()));
                let landing_in_hot = hot.len;
                hot.push(enc::b(0));

                *self.pushes_callret = true;
                self.patch_continuation_with_end(
                    return_rip,
                    patch_start,
                    patch_start + landing_in_hot,
                    patch_end,
                )?;
                hot.set(landing_in_hot, self.words[patch_start + landing_in_hot]);

                let cache_probe = self.words.len();
                let tag_miss = emit_cache_probe(self.words, target)?;
                let probe_hit = self.words.len();
                self.words.push(enc::adr(CACHE_ADDR.into(), 12));
                self.words.push(enc::stp_pre(
                    1,
                    return_address.index().into(),
                    CACHE_ADDR.into(),
                    CALLRET_SP.into(),
                    -CALLRET_STEP,
                ));
                self.words.push(enc::blr(ABI_SCRATCH.into()));
                let probe_return = self.words.len();
                self.words
                    .push(enc::b(branch_delta(probe_return, patch_start + landing_in_hot)?));

                let second = self.words.len();
                patch_cache_miss(self.words, tag_miss, second)?;
                let second_miss = emit_second_cache_lookup(self.words, target)?;
                let to_hit = self.words.len();
                self.words.push(enc::b(branch_delta(to_hit, probe_hit)?));

                let miss = shared_link_miss(self.words, &mut self.link_miss_stub)?;
                let resolver = self.words.len();
                patch_cache_miss(self.words, second_miss, resolver)?;
                self.words.push(enc::str_uoff(
                    1,
                    target.index().into(),
                    STATE_BASE.into(),
                    scaled_offset(GuestContextLayout::RIP, 8)?,
                ));
                self.words.push(enc::adr(CACHE_ADDR.into(), 12));
                self.words.push(enc::stp_pre(
                    1,
                    return_address.index().into(),
                    CACHE_ADDR.into(),
                    CALLRET_SP.into(),
                    -CALLRET_STEP,
                ));
                let demote_bl = self.words.len();
                self.words.push(enc::bl(branch_delta(demote_bl, miss)?));
                let demote_return = self.words.len();
                self.words
                    .push(enc::b(branch_delta(demote_return, patch_start + landing_in_hot)?));

                let specialize = self.words.len();
                self.words.push(enc::str_uoff(
                    1,
                    target.index().into(),
                    STATE_BASE.into(),
                    scaled_offset(GuestContextLayout::RIP, 8)?,
                ));
                self.words.push(enc::adr(CACHE_ADDR.into(), 12));
                self.words.push(enc::stp_pre(
                    1,
                    return_address.index().into(),
                    CACHE_ADDR.into(),
                    CALLRET_SP.into(),
                    -CALLRET_STEP,
                ));
                let spec_bl = self.words.len();
                self.words.push(enc::bl(branch_delta(spec_bl, miss)?));
                let spec_return = self.words.len();
                self.words
                    .push(enc::b(branch_delta(spec_return, patch_start + landing_in_hot)?));

                hot.set(
                    gate_in_hot,
                    enc::b(branch_delta(patch_start + gate_in_hot, specialize)?),
                );
                let _ = adr_in_hot;
                self.pending_indirect_call_ics.push(PendingIndirectCallIc {
                    specialize_offset: published_byte_offset(self.code_start, specialize)?,
                    specialize_bl_offset: published_byte_offset(self.code_start, spec_bl)?,
                    demote_bl_offset: published_byte_offset(self.code_start, demote_bl)?,
                    gate_offset: published_byte_offset(self.code_start, patch_start + gate_in_hot)?,
                    cache_probe_offset: published_byte_offset(self.code_start, cache_probe)?,
                    exit_rip: exit.guest_ip().unwrap_or(self.decoded.guest_start()),
                    target_reg: target.index(),
                });
                return install_inline_patch(self.words, patch_start, patch_end, &hot);
            }
        }
        let mut hot = PatchWords::new();
        if !emit_frame_close_patch(&mut hot, self.frame) {
            return Ok(false);
        }
        let tag_miss = emit_cache_probe_patch(&mut hot, target)?;
        #[cfg(target_arch = "arm64ec")]
        let native_branch = {
            if hot.len + 2 > MAX_INLINE_PATCH_WORDS {
                return Ok(false);
            }
            hot.emit(|writer| jit!(writer; and X(CACHE_ADDR), X(ABI_SCRATCH), #1_i64))?;
            let branch = hot.len;
            if !hot.push(enc::cbnz(1, CACHE_ADDR.into(), 0)) {
                return Ok(false);
            }
            branch
        };
        let call = hot.len;
        if !hot.push(enc::adr(CACHE_ADDR.into(), 0))
            || !hot.push(enc::stp_pre(
                1,
                return_address.index().into(),
                CACHE_ADDR.into(),
                CALLRET_SP.into(),
                -CALLRET_STEP,
            ))
            || !hot.push(enc::blr(ABI_SCRATCH.into()))
            || !hot.push(enc::b(0))
        {
            return Ok(false);
        }
        if hot.len > patch_words {
            return Ok(false);
        }

        let landing = hot.len - 1;
        *self.pushes_callret = true;
        self.patch_continuation(return_rip, patch_start, patch_start + landing)?;
        hot.set(landing, self.words[patch_start + landing]);
        let second = self.words.len();
        let second_miss = emit_second_cache_lookup(self.words, target)?;
        #[cfg(target_arch = "arm64ec")]
        let second_native = {
            append_jit(
                self.words,
                |writer| jit!(writer; and X(CACHE_ADDR), X(ABI_SCRATCH), #1_i64),
            )?;
            let branch = self.words.len();
            self.words.push(enc::cbnz(1, CACHE_ADDR.into(), 0));
            branch
        };
        let to_call = self.words.len();
        self.words
            .push(enc::b(branch_delta(to_call, patch_start + call)?));

        #[cfg(target_arch = "arm64ec")]
        {
            let native_call = self.words.len();
            self.words[second_native] = enc::cbnz(
                1,
                CACHE_ADDR.into(),
                branch19_delta(second_native, native_call)?,
            );
            hot.set(
                native_branch,
                enc::cbnz(
                    1,
                    CACHE_ADDR.into(),
                    branch19_delta(patch_start + native_branch, native_call)?,
                ),
            );
            let native_adr = self.words.len();
            self.words.push(enc::adr(
                TRANSFER_VALUE.into(),
                adr_delta(native_adr, patch_start + landing)?,
            ));
            self.words.push(enc::stp_pre(
                1,
                return_address.index().into(),
                TRANSFER_VALUE.into(),
                CALLRET_SP.into(),
                -CALLRET_STEP,
            ));
            let mut native = PatchWords::new();
            if !emit_native_transfer_patch(&mut native, true)? {
                return Err(BackendError::CodeTooLarge);
            }
            self.words.extend_from_slice(native.as_slice());
            self.address_relocations
                .emit(self.words, TRANSFER_VALUE, return_rip)?;
            self.words
                .push(enc::orr_shifted(1, 30, 31, TRANSFER_VALUE.into(), 0, 0));
            emit_shared_tail(self.words, GuestContextLayout::JIT_RETURN_CACHE_ENTRY)?;
        }

        let resolver = self.words.len();
        patch_cache_miss(self.words, second_miss, resolver)?;
        #[cfg(target_arch = "arm64ec")]
        {
            let miss_adr = self.words.len();
            self.words.push(enc::adr(
                TRANSFER_VALUE.into(),
                adr_delta(miss_adr, patch_start + landing)?,
            ));
            self.words.push(enc::stp_pre(
                1,
                return_address.index().into(),
                TRANSFER_VALUE.into(),
                CALLRET_SP.into(),
                -CALLRET_STEP,
            ));
            emit_cache_miss(self.words, exit, self.decoded, self.address_relocations)?;
        }
        #[cfg(not(target_arch = "arm64ec"))]
        {
            self.words.push(enc::str_uoff(
                1,
                target.index().into(),
                STATE_BASE.into(),
                scaled_offset(GuestContextLayout::RIP, 8)?,
            ));
            self.words.push(enc::ldr_uoff(
                1,
                ABI_SCRATCH.into(),
                STATE_BASE.into(),
                scaled_offset(GuestContextLayout::JIT_CALL_MISS_ENTRY, 8)?,
            ));
            let resolver_call = self.words.len();
            self.words
                .push(enc::b(branch_delta(resolver_call, patch_start + call)?));
        }

        hot.set(
            tag_miss,
            enc::cbnz(
                1,
                CACHE_ADDR.into(),
                branch19_delta(patch_start + tag_miss, second)?,
            ),
        );
        hot.set(
            call,
            enc::adr(
                CACHE_ADDR.into(),
                adr_delta(patch_start + call, patch_start + landing)?,
            ),
        );
        install_inline_patch(self.words, patch_start, patch_end, &hot)
    }
}

pub(super) struct RuntimeAbi;

pub(super) struct EntryGuard {
    version: CodeVersion,
    words: Vec<u32>,
    mismatches: [(usize, u8); 2],
}

impl EntryGuard {
    pub(super) fn word_count(&self) -> usize {
        self.words.len()
    }

    fn new(version: CodeVersion) -> Result<Self, BackendError> {
        let ranges = version.ranges();
        if ranges.is_empty() || ranges.iter().any(|range| range.bytes().is_empty()) {
            return Err(BackendError::InvalidCodeVersion);
        }

        let capacity = ranges
            .len()
            .checked_mul(32)
            .and_then(|words| words.checked_add(32))
            .ok_or(BackendError::CodeTooLarge)?;
        let mut storage = vec![0_u32; capacity];
        let mut writer = CodeWriter::new(&mut storage);
        jit!(writer
            ; mov W(CODEGEN_RESULT), WZR
            ; mov W(CACHE_ADDR), WZR
        )
        .map_err(BackendError::AbiAssembly)?;

        for range in ranges {
            emit_code_range_crc(&mut writer, range)?;
        }

        let expected_crc = ranges.iter().fold(0, |crc, range| {
            crc32_update(crc, range.bytes(), 0xedb8_8320)
        });
        writer
            .emit_mov_imm(ABI_SCRATCH, false, i64::from(expected_crc))
            .map_err(BackendError::AbiAssembly)?;
        jit!(writer; eor W(CACHE_ADDR), W(CACHE_ADDR), W(ABI_SCRATCH))
            .map_err(BackendError::AbiAssembly)?;
        let crc_mismatch = writer.pos();
        writer
            .emit_word(enc::cbnz(0, CACHE_ADDR.into(), 0))
            .map_err(BackendError::AbiAssembly)?;

        let expected_crc_c = ranges.iter().fold(0, |crc, range| {
            crc32_update(crc, range.bytes(), 0x82f6_3b78)
        });
        writer
            .emit_mov_imm(ABI_SCRATCH, false, i64::from(expected_crc_c))
            .map_err(BackendError::AbiAssembly)?;
        jit!(writer; eor W(CODEGEN_RESULT), W(CODEGEN_RESULT), W(ABI_SCRATCH))
            .map_err(BackendError::AbiAssembly)?;
        let crc_c_mismatch = writer.pos();
        writer
            .emit_word(enc::cbnz(0, CODEGEN_RESULT.into(), 0))
            .map_err(BackendError::AbiAssembly)?;

        let len = writer.pos();
        drop(writer);
        storage.truncate(len);
        Ok(Self {
            version,
            words: storage,
            mismatches: [(crc_mismatch, CACHE_ADDR), (crc_c_mismatch, CODEGEN_RESULT)],
        })
    }
}

fn emit_code_range_crc(writer: &mut CodeWriter<'_>, range: &CodeRange) -> Result<(), BackendError> {
    writer
        .emit_mov_imm(ABI_SCRATCH, true, range.guest_start() as i64)
        .map_err(BackendError::AbiAssembly)?;

    let chunks = range.bytes().len() / 8;
    if chunks != 0 {
        writer
            .emit_mov_imm(30, true, chunks as i64)
            .map_err(BackendError::AbiAssembly)?;
        let loop_head = writer.pos();
        jit!(writer
            ; ldr X(TRANSFER_VALUE), [X(ABI_SCRATCH)], #8_i64
            ; crc32x W(CACHE_ADDR), W(CACHE_ADDR), X(TRANSFER_VALUE)
            ; crc32cx W(CODEGEN_RESULT), W(CODEGEN_RESULT), X(TRANSFER_VALUE)
            ; sub X(30), X(30), #1
        )
        .map_err(BackendError::AbiAssembly)?;
        let branch = writer.pos();
        writer
            .emit_word(enc::cbnz(1, 30, branch19_delta(branch, loop_head)?))
            .map_err(BackendError::AbiAssembly)?;
    }

    let remainder = range.bytes().len() & 7;
    if remainder & 4 != 0 {
        jit!(writer
            ; ldr W(TRANSFER_VALUE), [X(ABI_SCRATCH)], #4_i64
            ; crc32w W(CACHE_ADDR), W(CACHE_ADDR), W(TRANSFER_VALUE)
            ; crc32cw W(CODEGEN_RESULT), W(CODEGEN_RESULT), W(TRANSFER_VALUE)
        )
        .map_err(BackendError::AbiAssembly)?;
    }
    if remainder & 2 != 0 {
        jit!(writer
            ; ldrh W(TRANSFER_VALUE), [X(ABI_SCRATCH)], #2_i64
            ; crc32h W(CACHE_ADDR), W(CACHE_ADDR), W(TRANSFER_VALUE)
            ; crc32ch W(CODEGEN_RESULT), W(CODEGEN_RESULT), W(TRANSFER_VALUE)
        )
        .map_err(BackendError::AbiAssembly)?;
    }
    if remainder & 1 != 0 {
        jit!(writer
            ; ldrb W(TRANSFER_VALUE), [X(ABI_SCRATCH)]
            ; crc32b W(CACHE_ADDR), W(CACHE_ADDR), W(TRANSFER_VALUE)
            ; crc32cb W(CODEGEN_RESULT), W(CODEGEN_RESULT), W(TRANSFER_VALUE)
        )
        .map_err(BackendError::AbiAssembly)?;
    }

    Ok(())
}

#[derive(Debug)]
pub(crate) struct RuntimeStubs {
    words: Vec<u32>,
    dispatch_offset: u32,
    native_exit_offset: u32,
    native_leaf_return_offset: u32,
    native_jump_offset: u32,
    return_cache_offset: u32,
    return_lookup_offset: u32,
    indirect_miss_offset: u32,
    call_miss_offset: u32,
    return_miss_offset: u32,
    link_miss_offset: u32,
    return_offset: u32,
    recovery_offset: u32,
    helper_call_offset: u32,
    gpr_helper_call_offset: u32,
}

impl RuntimeStubs {
    pub(crate) fn new(features: HostFeatures) -> Self {
        let afp = features.contains(HostFeatures::AFP);
        let apple_afpcr = !afp && features.contains(HostFeatures::APPLE_AFPCR);
        let apflg = features.contains(
            HostFeatures::APPLE_APFLG | HostFeatures::FLAGM | HostFeatures::FLAGM2,
        );
        let mut words = Vec::with_capacity(128);
        let dispatch_offset =
            byte_offset(words.len()).unwrap_or_else(|_| unreachable!("shared code is small"));
        emit_dispatch_entry(&mut words, afp, apple_afpcr, apflg)
            .unwrap_or_else(|_| unreachable!("guest context offsets are encodable"));
        let native_exit_offset =
            byte_offset(words.len()).unwrap_or_else(|_| unreachable!("shared code is small"));
        #[cfg(target_arch = "arm64ec")]
        {
            if !apflg {
                append_jit(&mut words, |writer| {
                    jit!(writer;
                        stp X(FLAG_PF), X(FLAG_AF), [sp, #HOST_NATIVE_FLAGS_SLOT * 8]
                    )
                })
                .unwrap_or_else(|_| unreachable!("native flag frame offset is encodable"));
            }
            emit_guest_fp_leave(&mut words, apple_afpcr)
                .unwrap_or_else(|_| unreachable!("guest FP state offsets are encodable"));
            emit_native_state_store(&mut words, apflg)
                .unwrap_or_else(|_| unreachable!("guest context offsets are encodable"));
            let no_continuation = words.len();
            words.push(enc::cbz(1, 30, 0));
            let resume_address = words.len();
            words.push(enc::adr(ABI_SCRATCH.into(), 0));
            words.push(enc::str_uoff(
                1,
                ABI_SCRATCH.into(),
                31,
                HOST_NATIVE_RESUME_SLOT as u32,
            ));
            let guest_rsp = JIT_ABI.guest.gprs[GuestGpr::Rsp.index()];
            words.push(enc::add_imm(1, ABI_SCRATCH.into(), guest_rsp.into(), 8, 0));
            words.push(enc::str_uoff(
                1,
                ABI_SCRATCH.into(),
                31,
                (HOST_NATIVE_RESUME_SLOT + 1) as u32,
            ));
            let to_native = words.len();
            words.push(enc::b(0));
            let clear_continuation = words.len();
            words.push(enc::str_uoff(1, 31, 31, HOST_NATIVE_RESUME_SLOT as u32));
            let native_tail = words.len();
            words[no_continuation] = enc::tbz(
                0,
                0,
                30,
                branch14_delta(no_continuation, clear_continuation)
                    .unwrap_or_else(|_| unreachable!("shared code is small")),
            );
            words[to_native] = enc::b(
                branch_delta(to_native, native_tail)
                    .unwrap_or_else(|_| unreachable!("shared code is small")),
            );
            emit_shared_tail(&mut words, GuestContextLayout::NATIVE_EXIT)
                .unwrap_or_else(|_| unreachable!("guest context offsets are encodable"));
            let native_resume = words.len();
            words[resume_address] = enc::adr(
                ABI_SCRATCH.into(),
                adr_delta(resume_address, native_resume)
                    .unwrap_or_else(|_| unreachable!("shared code is small")),
            );
            emit_guest_pf_af_load(&mut words, apflg)
                .unwrap_or_else(|_| unreachable!("guest context offsets are encodable"));
            emit_guest_fp_enter(&mut words, afp, apple_afpcr)
                .unwrap_or_else(|_| unreachable!("guest FP state offsets are encodable"));
            words.push(enc::br(TRANSFER_VALUE.into()));
        }
        #[cfg(not(target_arch = "arm64ec"))]
        words.push(enc::brk(0));
        let native_leaf_return_offset =
            byte_offset(words.len()).unwrap_or_else(|_| unreachable!("shared code is small"));
        #[cfg(target_arch = "arm64ec")]
        emit_native_leaf_return(&mut words)
            .unwrap_or_else(|_| unreachable!("shared code is small"));
        #[cfg(not(target_arch = "arm64ec"))]
        words.push(enc::brk(0));
        let native_jump_offset =
            byte_offset(words.len()).unwrap_or_else(|_| unreachable!("shared code is small"));
        #[cfg(target_arch = "arm64ec")]
        emit_native_jump(&mut words, native_exit_offset)
            .unwrap_or_else(|_| unreachable!("shared code is small"));
        #[cfg(not(target_arch = "arm64ec"))]
        words.push(enc::brk(0));
        let return_cache_offset =
            byte_offset(words.len()).unwrap_or_else(|_| unreachable!("shared code is small"));
        assert!(
            u64::from(return_cache_offset - native_jump_offset)
                <= GuestContextLayout::NATIVE_JUMP_STUB_BYTES
        );
        emit_return_cache_entry(&mut words)
            .unwrap_or_else(|_| unreachable!("guest context offsets are encodable"));
        let return_lookup_offset =
            byte_offset(words.len()).unwrap_or_else(|_| unreachable!("shared code is small"));
        emit_return_lookup_entry(&mut words)
            .unwrap_or_else(|_| unreachable!("guest context offsets are encodable"));
        let miss_veneers = [
            (JIT_MISS_INDIRECT_TOKEN, words.len()),
            (JIT_MISS_CALL_TOKEN, words.len() + 2),
            (JIT_MISS_RETURN_TOKEN, words.len() + 4),
        ];
        for (token, _) in miss_veneers {
            words.push(enc::movz(1, TRANSFER_VALUE.into(), token as u32, 0));
            words.push(enc::b(0));
        }
        let link_miss = words.len();
        let link_adjust = 4_u32
            .checked_sub(JIT_LINK_EXIT_PTR_TAG as u32)
            .unwrap_or_else(|| unreachable!("link tag must fit below the return address"));
        words.push(enc::sub_imm(1, TRANSFER_VALUE.into(), 30, link_adjust, 0));
        let resolver = words.len();
        for (_, veneer) in miss_veneers {
            words[veneer + 1] = enc::b(
                branch_delta(veneer + 1, resolver)
                    .unwrap_or_else(|_| unreachable!("shared code is small")),
            );
        }
        words.push(enc::orr_shifted(1, 30, 31, TRANSFER_VALUE.into(), 0, 0));
        emit_guest_fp_leave(&mut words, apple_afpcr)
            .unwrap_or_else(|_| unreachable!("guest FP state offsets are encodable"));
        emit_guest_store(&mut words, apflg)
            .unwrap_or_else(|_| unreachable!("guest context offsets are encodable"));
        let return_branches = emit_resolver_call(&mut words, afp, apple_afpcr, apflg)
            .unwrap_or_else(|_| unreachable!("shared resolver branches are encodable"));
        let return_word = words.len();
        let return_offset =
            byte_offset(return_word).unwrap_or_else(|_| unreachable!("shared code is small"));
        emit_guest_fp_leave(&mut words, apple_afpcr)
            .unwrap_or_else(|_| unreachable!("guest FP state offsets are encodable"));
        emit_guest_store(&mut words, apflg)
            .unwrap_or_else(|_| unreachable!("guest context offsets are encodable"));
        let return_to_host = words.len();
        words.push(enc::b(0));
        let recovery_offset =
            byte_offset(words.len()).unwrap_or_else(|_| unreachable!("shared code is small"));
        // Recovery already merged the captured FPSR. A signal handler may
        // have replaced MXCSR since then, so do not replay the old flags.
        emit_host_fp_restore(&mut words, apple_afpcr)
            .unwrap_or_else(|_| unreachable!("host FP state offsets are encodable"));
        let host_return = words.len();
        emit_host_return(&mut words);
        words[return_to_host] = enc::b(
            branch_delta(return_to_host, host_return)
                .unwrap_or_else(|_| unreachable!("shared code is small")),
        );
        for (branch, register) in return_branches {
            words[branch] = enc::cbz(
                1,
                register.into(),
                branch19_delta(branch, host_return)
                    .unwrap_or_else(|_| unreachable!("shared code is small")),
            );
        }
        let helper_call_clobber_set = helper_call_clobbers();
        let helper_call_offset =
            byte_offset(words.len()).unwrap_or_else(|_| unreachable!("shared code is small"));
        let mut helper_call = [0_u32; 256];
        let mut writer = CodeWriter::new(&mut helper_call);
        emit_preserving_call_stub(&mut writer, helper_call_clobber_set)
            .unwrap_or_else(|_| unreachable!("helper call stub is encodable"));
        let helper_call_words = writer.pos();
        words.extend_from_slice(&helper_call[..helper_call_words]);
        let gpr_helper_call_offset =
            byte_offset(words.len()).unwrap_or_else(|_| unreachable!("shared code is small"));
        let mut gpr_helper_call = [0_u32; 128];
        let mut gpr_writer = CodeWriter::new(&mut gpr_helper_call);
        emit_preserving_gpr_call_stub(&mut gpr_writer, helper_call_clobber_set.gprs())
            .unwrap_or_else(|_| unreachable!("GPR helper call stub is encodable"));
        let gpr_helper_call_words = gpr_writer.pos();
        words.extend_from_slice(&gpr_helper_call[..gpr_helper_call_words]);
        Self {
            words,
            dispatch_offset,
            native_exit_offset,
            native_leaf_return_offset,
            native_jump_offset,
            return_cache_offset,
            return_lookup_offset,
            indirect_miss_offset: byte_offset(miss_veneers[0].1)
                .unwrap_or_else(|_| unreachable!("shared code is small")),
            call_miss_offset: byte_offset(miss_veneers[1].1)
                .unwrap_or_else(|_| unreachable!("shared code is small")),
            return_miss_offset: byte_offset(miss_veneers[2].1)
                .unwrap_or_else(|_| unreachable!("shared code is small")),
            link_miss_offset: byte_offset(link_miss)
                .unwrap_or_else(|_| unreachable!("shared code is small")),
            return_offset,
            recovery_offset,
            helper_call_offset,
            gpr_helper_call_offset,
        }
    }

    #[inline]
    pub(crate) fn words(&self) -> &[u32] {
        &self.words
    }

    #[inline]
    pub(crate) const fn dispatch_entry(&self, base: u64) -> u64 {
        base + self.dispatch_offset as u64
    }

    #[inline]
    pub(crate) const fn native_exit_entry(&self, base: u64) -> u64 {
        base + self.native_exit_offset as u64
    }

    #[inline]
    pub(crate) const fn native_leaf_return_entry(&self, base: u64) -> u64 {
        base + self.native_leaf_return_offset as u64
    }

    #[inline]
    pub(crate) const fn native_jump_entry(&self, base: u64) -> u64 {
        base + self.native_jump_offset as u64
    }

    #[must_use]
    pub(crate) const fn return_cache_entry(&self, base: u64) -> u64 {
        base + self.return_cache_offset as u64
    }

    #[inline]
    pub(crate) const fn return_lookup_entry(&self, base: u64) -> u64 {
        base + self.return_lookup_offset as u64
    }

    #[inline]
    pub(crate) const fn indirect_miss_entry(&self, base: u64) -> u64 {
        base + self.indirect_miss_offset as u64
    }

    #[inline]
    pub(crate) const fn call_miss_entry(&self, base: u64) -> u64 {
        base + self.call_miss_offset as u64
    }

    #[inline]
    pub(crate) const fn return_miss_entry(&self, base: u64) -> u64 {
        base + self.return_miss_offset as u64
    }

    #[inline]
    pub(crate) const fn link_miss_entry(&self, base: u64) -> u64 {
        base + self.link_miss_offset as u64
    }

    #[inline]
    pub(crate) const fn return_entry(&self, base: u64) -> u64 {
        base + self.return_offset as u64
    }

    #[inline]
    pub(crate) const fn recovery_entry(&self, base: u64) -> u64 {
        base + self.recovery_offset as u64
    }

    #[inline]
    pub(crate) const fn helper_call_entry(&self, base: u64) -> u64 {
        base + self.helper_call_offset as u64
    }

    #[inline]
    pub(crate) const fn gpr_helper_call_entry(&self, base: u64) -> u64 {
        base + self.gpr_helper_call_offset as u64
    }
}

fn helper_call_clobbers() -> CallClobbers {
    let fixed_gprs = JIT_ABI
        .guest
        .gprs
        .iter()
        .fold(0_u32, |mask, register| mask | (1_u32 << *register))
        | (1 << JIT_ABI.context)
        | (1 << JIT_ABI.shadow_stack)
        | (1 << JIT_ABI.flags.pf)
        | (1 << JIT_ABI.flags.af)
        | (1 << JIT_ABI.codegen.result);
    let fixed_vectors = JIT_ABI
        .guest
        .vectors
        .iter()
        .fold(0_u32, |mask, register| mask | (1_u32 << *register));
    CallClobbers::new(
        register_set::<GprClass>(
            fixed_gprs | JIT_ABI.codegen.allocatable_gprs | JIT_ABI.codegen.scratch_gprs,
        ),
        register_set::<VectorClass>(
            fixed_vectors | JIT_ABI.codegen.allocatable_vectors | JIT_ABI.codegen.scratch_vectors,
        ),
    )
}

impl RuntimeAbi {
    pub(super) fn entry_guard(version: CodeVersion) -> Result<EntryGuard, BackendError> {
        EntryGuard::new(version)
    }

    pub(super) fn compile_config(
        features: HostFeatures,
        x87_precision: crate::X87Precision,
        interrupt_polling: bool,
        callret_guard_pages: bool,
        string_fault_semantics: aarch64_codegen::StringFaultSemantics,
        constraints: RegisterConstraints,
    ) -> CompileConfig {
        let apflg = features.contains(
            HostFeatures::APPLE_APFLG | HostFeatures::FLAGM | HostFeatures::FLAGM2,
        );
        let base_allocatable_gprs = if apflg {
            ALLOCATABLE_GPRS | (1 << FLAG_PF) | (1 << FLAG_AF)
        } else {
            ALLOCATABLE_GPRS
        };
        let gprs = RegisterBank::new(
            register_set::<GprClass>(base_allocatable_gprs & !constraints.gpr_mask()),
            register_set::<GprClass>(SCRATCH_GPRS & !constraints.scratch_gpr_mask()),
        )
        .unwrap_or_else(|| unreachable!("runtime GPR banks are disjoint"));
        let vectors = RegisterBank::new(
            register_set::<VectorClass>(
                JIT_ABI.codegen.allocatable_vectors & !constraints.vector_mask(),
            ),
            register_set::<VectorClass>(
                JIT_ABI.codegen.scratch_vectors & !constraints.scratch_vector_mask(),
            ),
        )
        .unwrap_or_else(|| unreachable!("runtime vector banks are disjoint"));
        let result = gpr(CODEGEN_RESULT);
        let state_base = gpr(STATE_BASE);
        let config = CompileConfig::new(gprs, vectors, result, state_base)
            .unwrap_or_else(|| unreachable!("runtime ABI reserves the state base"))
            .with_string_fault_semantics(string_fault_semantics)
            .with_call_clobbers(CallClobbers::new(
                register_set::<GprClass>(1 << CALLRET_SP),
                RegisterSet::EMPTY,
            ));
        let mut codegen_features = Aarch64Features::BASELINE;
        if features.contains(HostFeatures::RCPC) {
            codegen_features = codegen_features.union(Aarch64Features::RCPC);
        }
        if features.contains(HostFeatures::RCPC2) {
            codegen_features = codegen_features.union(Aarch64Features::RCPC2);
        }
        if features.contains(HostFeatures::AVOID_LDAPUR) {
            codegen_features = codegen_features.union(Aarch64Features::AVOID_LDAPUR);
        }
        if features.intersects(HostFeatures::LSE2 | HostFeatures::USCAT) {
            codegen_features = codegen_features.union(Aarch64Features::LSE2);
        }
        if features.contains(HostFeatures::FRINTTS) {
            codegen_features = codegen_features.union(Aarch64Features::FRINTTS);
        }
        if features.contains(HostFeatures::FLAGM) {
            codegen_features = codegen_features.union(Aarch64Features::FLAGM);
        }
        if features.contains(HostFeatures::FLAGM2) {
            codegen_features = codegen_features.union(Aarch64Features::FLAGM2);
        }
        if features.contains(HostFeatures::AFP) {
            codegen_features = codegen_features.union(Aarch64Features::AFP);
            if features.contains(HostFeatures::AVOID_NEP_FALSE_DEP) {
                codegen_features = codegen_features.union(Aarch64Features::AVOID_NEP_FALSE_DEP);
            }
            // ARMv8.7 FEAT_RPRES 12-bit FRECPE/FRSQRTE precision is only active
            // when FPCR.AH == 1 (controlled by FEAT_AFP). Without AFP, hardware
            // returns 8-bit estimates that violate x86 RCPPS/RSQRTPS accuracy.
            if features.contains(HostFeatures::RPRES) {
                codegen_features = codegen_features.union(Aarch64Features::RPRES);
            }
        }
        if features.contains(HostFeatures::NATIVE_RNG) {
            codegen_features = codegen_features.union(Aarch64Features::RNG);
        }
        if features.contains(HostFeatures::AVOID_RNDRRS) {
            codegen_features = codegen_features.union(Aarch64Features::AVOID_RNDRRS);
        }
        if features.contains(HostFeatures::CACHE_MAINTENANCE) {
            codegen_features = codegen_features.union(Aarch64Features::CACHE_MAINTENANCE);
        }
        if features.contains(HostFeatures::CRC32) {
            codegen_features = codegen_features.union(Aarch64Features::CRC32);
        }
        if features.contains(HostFeatures::FP16) {
            codegen_features = codegen_features.union(Aarch64Features::FP16);
        }
        if features.contains(HostFeatures::FCMA) {
            codegen_features = codegen_features.union(Aarch64Features::FCMA);
        }
        if features.contains(HostFeatures::WFXT) {
            codegen_features = codegen_features.union(Aarch64Features::WFXT);
        }
        if features.contains(HostFeatures::HARDWARE_TSO) {
            codegen_features = codegen_features.union(Aarch64Features::HARDWARE_TSO);
        }
        if features.contains(HostFeatures::JSCVT) {
            codegen_features = codegen_features.union(Aarch64Features::JSCVT);
        }
        if apflg {
            codegen_features = codegen_features.union(Aarch64Features::APPLE_APFLG);
        }
        if features.contains(HostFeatures::APPLE_AFPCR) {
            codegen_features = codegen_features.union(Aarch64Features::APPLE_AFPCR);
        }
        let config = config
            .with_features(codegen_features)
            .with_x87_precision(x87_precision)
            .with_indirect_exit_patch_words(INLINE_CACHE_PATCH_WORDS)
            .with_direct_call_exit_patch_words(if callret_guard_pages {
                INLINE_DIRECT_CALL_PATCH_WORDS
            } else {
                1
            })
            .with_call_exit_patch_words(INLINE_CALL_PATCH_WORDS)
            .with_return_exit_patch_words(INLINE_RETURN_PATCH_WORDS);
        if interrupt_polling {
            config.with_interrupt_poll(aarch64_codegen::InterruptPoll::new(
                aarch64_codegen::StateOffset::new(GuestContextLayout::INTERRUPT_DOORBELL as u32),
                0xcafe,
            ))
        } else {
            config
        }
    }

    pub(super) fn prologue_words(spill_bytes: u32) -> Option<usize> {
        let frame = align_frame(spill_bytes).ok()?;
        Some(3 + (frame as usize).div_ceil(4095))
    }

    pub(super) fn lower(
        code: CompiledCode,
        request: CompileRequest,
        decoded: &DecodedSuperBlock,
        guard: Option<EntryGuard>,
        callret_guard_pages: bool,
        source: &dyn CodeSource,
        address_mode: AddressMode,
        has_x87_window: bool,
    ) -> Result<Aarch64CompileOutput, BackendError> {
        #[cfg(not(target_arch = "arm64ec"))]
        let _ = source;
        let CompiledCodeParts {
            mut words,
            mut storage,
            code_word_offset,
            body_word_offset,
            spill_bytes,
            literal_pool_offset,
            block_entries,
            exits,
            faults,
            atomic_slow_paths: pending_atomic_slow_paths,
            tso_patches: pending_tso_patches,
            statepoints,
            recovery_values,
            flag_recipes,
            recovery_immediates,
            guest_address_slots,
            mut source_map,
        } = code.into_parts();
        let spill_frame = align_frame(spill_bytes)?;
        let exit_count = u16::try_from(exits.len()).unwrap_or(u16::MAX);
        let frame = spill_frame;
        let body_start = code_word_offset
            .checked_add(body_word_offset)
            .ok_or(BackendError::CodeTooLarge)?;
        let prologue = emit_block_prologue(
            &mut words[code_word_offset..body_start],
            frame,
            guard.as_ref(),
        )?;
        let body_word_offset =
            u32::try_from(body_word_offset).map_err(|_| BackendError::CodeTooLarge)?;
        if !source_map.shift_words(body_word_offset) {
            return Err(BackendError::CodeTooLarge);
        }
        let block_entries = block_entries
            .into_iter()
            .map(|entry| layout_block_entry(&mut words, entry, body_start, frame))
            .collect::<Result<Vec<_>, _>>()?;
        let epilogue_offset = published_byte_offset(code_word_offset, words.len())?;
        if !faults.is_empty() {
            emit_frame_close(&mut words, frame);
            emit_shared_tail(&mut words, GuestContextLayout::JIT_RECOVERY_ENTRY)?;
        }

        let mut address_relocations = AddressRelocations::new(address_mode, code_word_offset);
        if address_mode.records_body_addresses() {
            address_relocations.append_body_slots(body_start, guest_address_slots)?;
        }
        let mut call_returns = Vec::new();
        let mut pushes_callret = false;
        let (pending_links, pending_indirect_call_ics) = ExitEmitter {
            words: &mut words,
            decoded,
            #[cfg(target_arch = "arm64ec")]
            source,
            block_entries: &block_entries,
            frame,
            body_start,
            code_start: code_word_offset,
            callret_stack: CallRetStackMode::from_guard_pages(callret_guard_pages),
            pending_links: Vec::new(),
            pending_indirect_call_ics: Vec::new(),
            call_returns: &mut call_returns,
            pushes_callret: &mut pushes_callret,
            link_miss_stub: None,
            return_stubs: [None; 32],
            address_relocations: &mut address_relocations,
        }
        .emit_all(&exits, request.single_instruction)?;
        call_returns.sort_unstable_by_key(|site| site.word_offset);
        let tso_patches =
            if address_mode == AddressMode::Relocatable && !pending_tso_patches.is_empty() {
                emit_tso_fallbacks(
                    &mut words,
                    body_start,
                    &pending_tso_patches,
                    code_word_offset,
                )?
            } else {
                Vec::new()
            };
        let mut atomic_slow_paths = Vec::new();
        for path in pending_atomic_slow_paths {
            let fault = add_word_offset(body_start, path.fault_word_offset())?;
            let entry = add_word_offset(body_start, path.entry_word_offset())?;
            let retry = add_word_offset(body_start, path.retry_word_offset())?;
            words[retry] = words[fault];
            atomic_slow_paths.push(super::atomic::AtomicSlowPath {
                fault_offset: published_byte_offset(code_word_offset, fault)?,
                fallback: super::atomic::AtomicFallback::Redirect {
                    entry_offset: published_byte_offset(code_word_offset, entry)?,
                    branch_word: enc::b(branch_delta(fault, entry)?),
                },
            });
            atomic_slow_paths.push(super::atomic::AtomicSlowPath {
                fault_offset: published_byte_offset(code_word_offset, retry)?,
                fallback: super::atomic::AtomicFallback::Emulate {
                    instruction: words[retry],
                },
            });
        }
        if let Some(guard) = &guard {
            let mismatch = words.len();
            for &(relative, register) in &guard.mismatches {
                let branch = code_word_offset
                    .checked_add(3)
                    .and_then(|start| start.checked_add(relative))
                    .ok_or(BackendError::CodeTooLarge)?;
                words[branch] = enc::cbnz(0, register.into(), branch19_delta(branch, mismatch)?);
            }
            emit_code_changed_exit(&mut words, request.guest_rip, &mut address_relocations)?;
        }
        let primary_direct_link = primary_allows_direct_link(&exits, decoded, request.guest_rip);
        let mut entrypoints = Vec::with_capacity(block_entries.len() + 1);
        entrypoints.push(EntrypointTemplate::primary(
            request.guest_rip,
            0,
            prologue,
            prologue,
            primary_direct_link,
        ));
        for entry in block_entries {
            entrypoints.push(if let Some(linked) = entry.linked {
                emit_runtime_entry(&mut words, entry.guest_rip, linked, code_word_offset)?
            } else {
                emit_framed_entry(
                    &mut words,
                    entry.guest_rip,
                    entry.body,
                    frame,
                    code_word_offset,
                )?
            });
        }
        storage.update(&words);
        let literal_pool_offset = literal_pool_offset
            .map(|offset| {
                published_byte_offset(code_word_offset, add_word_offset(body_start, offset)?)
            })
            .transpose()?;
        let split_plan = if address_mode != AddressMode::Template && !request.single_instruction {
            super::split::SplitPlan::build(
                &words[code_word_offset..],
                epilogue_offset,
                literal_pool_offset,
                &pending_links,
            )
        } else {
            None
        };
        Ok(Aarch64CompileOutput {
            pushes_callret,
            code_words: words,
            mapped_code: None,
            code_storage: storage,
            code_word_offset,
            guest_start: request.guest_rip,
            guest_base: decoded.guest_start(),
            guest_end: decoded.guest_end(),
            instruction_count: u16::try_from(decoded.instruction_count()).unwrap_or(u16::MAX),
            exit_count,
            cut_at_budget: decoded.cut_at_budget(),
            covered_ranges: decoded.covered_ranges().to_vec(),
            epilogue_offset,
            entrypoints,
            body_word_offset,
            literal_pool_offset,
            frame_bytes: spill_frame,
            faults,
            atomic_slow_paths,
            tso_patches,
            statepoints,
            recovery_values,
            flag_recipes,
            recovery_immediates,
            source_map,
            call_returns,
            pending_links,
            pending_indirect_call_ics,
            guest_address_relocations: address_relocations.entries,
            template_address_relocations: address_relocations.template_entries,
            code_version: guard.map(|guard| guard.version),
            cache_exportable: address_mode == AddressMode::Relocatable,
            has_x87_window,
            split_plan,
            published_exceptions: None,
        })
    }
}

fn emit_block_prologue(
    words: &mut [u32],
    frame: u32,
    guard: Option<&EntryGuard>,
) -> Result<u32, BackendError> {
    let linked = 3_usize;
    let guard_words = guard.map_or(0, |guard| guard.words.len());
    let frame_words = (frame as usize).div_ceil(4095);
    if words.len() < linked + guard_words + frame_words {
        return Err(BackendError::CodeTooLarge);
    }
    words[..linked].copy_from_slice(&dispatch_words(0, linked)?);
    if let Some(guard) = guard {
        words[linked..linked + guard_words].copy_from_slice(&guard.words);
    }
    let mut remaining = frame;
    for word in &mut words[linked + guard_words..linked + guard_words + frame_words] {
        let step = remaining.min(4095);
        *word = enc::sub_imm(1, 31, 31, step, 0);
        remaining -= step;
    }
    words[linked + guard_words + frame_words..].fill(enc::nop());
    debug_assert_eq!(remaining, 0);
    byte_offset(linked)
}

fn emit_runtime_entry(
    words: &mut Vec<u32>,
    guest_rip: u64,
    linked: usize,
    code_start: usize,
) -> Result<EntrypointTemplate, BackendError> {
    let dispatcher = words.len();
    words.extend_from_slice(&dispatch_words(dispatcher, linked)?);
    let dispatcher_offset = published_byte_offset(code_start, dispatcher)?;
    let linked_offset = published_byte_offset(code_start, linked)?;
    Ok(EntrypointTemplate::primary(
        guest_rip,
        dispatcher_offset,
        linked_offset,
        linked_offset,
        true,
    ))
}

fn primary_allows_direct_link(
    exits: &[CompiledExit],
    decoded: &DecodedSuperBlock,
    guest_rip: u64,
) -> bool {
    !matches!(
        exits,
        [exit]
            if exit.guest_ip() == Some(guest_rip)
                && exit.reason() == ExitReason::Indirect
                && matches!(exit.target(), CompiledExitTarget::Register(_))
                // A memory operand also lowers to a register target. Its load
                // must still run after linking so pointer changes stay live.
                && decoded.instruction(guest_rip)
                    .is_none_or(|instruction| instruction.op0_kind() == OpKind::Register)
    )
}

fn emit_framed_entry(
    words: &mut Vec<u32>,
    guest_rip: u64,
    body: usize,
    frame: u32,
    code_start: usize,
) -> Result<EntrypointTemplate, BackendError> {
    let dispatcher = words.len();
    let linked = dispatcher
        .checked_add(3)
        .ok_or(BackendError::CodeTooLarge)?;
    words.extend_from_slice(&dispatch_words(dispatcher, linked)?);
    emit_frame_open(words, frame);
    let branch = words.len();
    words.push(enc::b(branch_delta(branch, body)?));
    let dispatcher_offset = published_byte_offset(code_start, dispatcher)?;
    let linked_offset = published_byte_offset(code_start, linked)?;
    Ok(EntrypointTemplate::primary(
        guest_rip,
        dispatcher_offset,
        linked_offset,
        linked_offset,
        true,
    ))
}

fn layout_block_entry(
    words: &mut [u32],
    entry: aarch64_codegen::CompiledBlockEntry,
    body_start: usize,
    frame: u32,
) -> Result<BlockEntryLayout, BackendError> {
    let body = body_start
        .checked_add(entry.word_offset() as usize)
        .ok_or(BackendError::CodeTooLarge)?;
    let linked = match frame {
        0 => Some(body),
        1..=4095 => {
            let prefix = body_start
                .checked_add(entry.prefix_word_offset() as usize)
                .ok_or(BackendError::CodeTooLarge)?;
            if prefix.checked_add(1).is_none_or(|next| next != body)
                || words.get(prefix) != Some(&enc::nop())
            {
                return Err(BackendError::CodeTooLarge);
            }
            words[prefix] = enc::sub_imm(1, 31, 31, frame, 0);
            Some(prefix)
        }
        _ => None,
    };
    Ok(BlockEntryLayout {
        guest_rip: entry.guest_ip(),
        body,
        linked,
    })
}

fn dispatch_words(dispatcher: usize, linked: usize) -> Result<[u32; 3], BackendError> {
    Ok([
        enc::adr(TRANSFER_VALUE.into(), adr_delta(dispatcher, linked)?),
        enc::ldr_uoff(
            1,
            ABI_SCRATCH.into(),
            ABI_ARG0.into(),
            scaled_offset(GuestContextLayout::JIT_DISPATCH_ENTRY, 8)?,
        ),
        enc::br(ABI_SCRATCH.into()),
    ])
}

fn emit_tso_fallbacks(
    words: &mut Vec<u32>,
    body_start: usize,
    pending: &[CompiledTsoPatch],
    code_start: usize,
) -> Result<Vec<TsoPatch>, BackendError> {
    let mut patches = Vec::with_capacity(pending.len());
    for patch in pending {
        match *patch {
            CompiledTsoPatch::Load {
                fault_word_offset,
                resume_word_offset,
                relaxed_word,
            } => {
                let fault = add_word_offset(body_start, fault_word_offset)?;
                let resume = add_word_offset(body_start, resume_word_offset)?;
                let fallback = words.len();
                words.push(relaxed_word);
                words.push(enc::dmb(0x9));
                words.push(enc::b(branch_delta(fallback + 2, resume)?));
                patches.push(TsoPatch::Load {
                    fault_offset: published_byte_offset(code_start, fault)?,
                    fallback_offset: published_byte_offset(code_start, fallback)?,
                    branch_word: enc::b(branch_delta(fault, fallback)?),
                });
            }
            CompiledTsoPatch::Store {
                fault_word_offset,
                resume_word_offset,
                relaxed_word,
            } => {
                let fault = add_word_offset(body_start, fault_word_offset)?;
                let resume = add_word_offset(body_start, resume_word_offset)?;
                let fallback = words.len();
                words.push(enc::dmb(0xb));
                words.push(relaxed_word);
                words.push(enc::b(branch_delta(fallback + 2, resume)?));
                patches.push(TsoPatch::Store {
                    fault_offset: published_byte_offset(code_start, fault)?,
                    fallback_offset: published_byte_offset(code_start, fallback)?,
                    branch_word: enc::b(branch_delta(fault, fallback)?),
                });
            }
        }
    }
    Ok(patches)
}

fn add_word_offset(base: usize, offset: u32) -> Result<usize, BackendError> {
    base.checked_add(offset as usize)
        .ok_or(BackendError::CodeTooLarge)
}

fn link_target(exit: CompiledExit) -> Option<u64> {
    match (exit.reason(), exit.target()) {
        (ExitReason::Direct | ExitReason::Call, CompiledExitTarget::Guest(target)) => Some(target),
        _ => None,
    }
}

#[cfg(target_arch = "arm64ec")]
fn native_target(exit: CompiledExit, source: &dyn CodeSource) -> Option<u64> {
    let target = link_target(exit)?;
    (source.classify_static_target(target) == StaticTarget::Native).then_some(target)
}

fn cache_target(exit: CompiledExit) -> Option<Gpr> {
    match (exit.reason(), exit.target()) {
        (
            ExitReason::Indirect | ExitReason::Call | ExitReason::Return,
            CompiledExitTarget::Register(register),
        ) => Some(register),
        _ => None,
    }
}

fn emit_link_exit(
    words: &mut Vec<u32>,
    exit: CompiledExit,
    decoded: &DecodedSuperBlock,
    frame: u32,
    branch: usize,
    link_miss_stub: &mut Option<usize>,
    code_start: usize,
) -> Result<PendingLink, BackendError> {
    emit_exit_prefix(words, frame);
    let patch = (frame == 0).then_some(branch);
    emit_link(words, exit, decoded, patch, link_miss_stub, code_start)
}

fn emit_link(
    words: &mut Vec<u32>,
    exit: CompiledExit,
    decoded: &DecodedSuperBlock,
    direct_patch: Option<usize>,
    link_miss_stub: &mut Option<usize>,
    code_start: usize,
) -> Result<PendingLink, BackendError> {
    let patch = direct_patch.unwrap_or_else(|| {
        let patch = words.len();
        words.push(enc::bl(1));
        patch
    });
    let miss = shared_link_miss(words, link_miss_stub)?;
    words[patch] = enc::bl(branch_delta(patch, miss)?);
    let fallback_word = *words.get(patch).ok_or(BackendError::CodeTooLarge)?;
    let veneer = emit_link_veneer(words, code_start)?;

    Ok(PendingLink {
        site_offset: published_byte_offset(code_start, patch)?,
        veneer_offset: published_byte_offset(code_start, veneer)?,
        fallback_word,
        target_rip: link_target(exit).unwrap_or_else(|| {
            unreachable!("only statically targeted direct and call exits are linkable")
        }),
        exit_rip: exit.guest_ip().unwrap_or(decoded.guest_start()),
        exit_tag: exit_tag(exit, decoded),
    })
}

fn emit_cached_exit(
    words: &mut Vec<u32>,
    exit: CompiledExit,
    decoded: &DecodedSuperBlock,
    frame: u32,
    _body_start: usize,
    address_relocations: &mut AddressRelocations,
) -> Result<(), BackendError> {
    emit_exit_prefix(words, frame);
    emit_cache(words, exit, decoded, address_relocations)
}

fn try_emit_inline_cached_exit(
    words: &mut Vec<u32>,
    exit: CompiledExit,
    decoded: &DecodedSuperBlock,
    frame: u32,
    patch_start: usize,
    address_relocations: &mut AddressRelocations,
) -> Result<bool, BackendError> {
    let Some((patch_words, patch_end)) = inline_patch_bounds(words, exit, patch_start)? else {
        return Ok(false);
    };

    let target = cache_target(exit)
        .unwrap_or_else(|| unreachable!("only dynamic indirect exits use cache patchpoints"));
    let mut hot = PatchWords::new();
    let tag_miss = emit_cache_probe_patch(&mut hot, target)?;
    let transfer_in_hot = hot.len;
    if !emit_frame_close_patch(&mut hot, frame) {
        return Ok(false);
    }
    #[cfg(target_arch = "arm64ec")]
    let native_branch = {
        if hot.len + 3 > MAX_INLINE_PATCH_WORDS {
            return Ok(false);
        }
        hot.emit(|writer| jit!(writer; and X(CACHE_ADDR), X(ABI_SCRATCH), #1_i64))?;
        let branch = hot.len;
        if !hot.push(enc::cbnz(1, CACHE_ADDR.into(), 0)) {
            return Ok(false);
        }
        branch
    };
    if !hot.push(enc::br(ABI_SCRATCH.into())) || hot.len > patch_words {
        return Ok(false);
    }

    let second = words.len();
    let second_miss = emit_second_cache_lookup(words, target)?;
    let to_transfer = words.len();
    words.push(enc::b(branch_delta(
        to_transfer,
        patch_start + transfer_in_hot,
    )?));
    #[cfg(target_arch = "arm64ec")]
    {
        let native_jump = words.len();
        let mut native = PatchWords::new();
        if !emit_native_transfer_patch(&mut native, false)? {
            return Err(BackendError::CodeTooLarge);
        }
        words.extend_from_slice(native.as_slice());
        hot.set(
            native_branch,
            enc::cbnz(
                1,
                CACHE_ADDR.into(),
                branch19_delta(patch_start + native_branch, native_jump)?,
            ),
        );
    }
    let runtime = words.len();
    patch_cache_miss(words, second_miss, runtime)?;
    emit_exit_prefix(words, frame);
    emit_cache_miss(words, exit, decoded, address_relocations)?;

    hot.set(
        tag_miss,
        enc::cbnz(
            1,
            CACHE_ADDR.into(),
            branch19_delta(patch_start + tag_miss, second)?,
        ),
    );
    install_inline_patch(words, patch_start, patch_end, &hot)
}

fn inline_patch_bounds(
    words: &[u32],
    exit: CompiledExit,
    patch_start: usize,
) -> Result<Option<(usize, usize)>, BackendError> {
    let patch_words = usize::from(exit.patch_words());
    if patch_words <= 1 {
        return Ok(None);
    }
    let patch_end = patch_start
        .checked_add(patch_words)
        .ok_or(BackendError::CodeTooLarge)?;
    if words.get(patch_start) != Some(&enc::ret(30))
        || words
            .get(patch_start + 1..patch_end)
            .is_none_or(|padding| padding.iter().any(|word| *word != enc::nop()))
    {
        return Err(BackendError::ExitSite {
            word_offset: exit.word_offset(),
        });
    }
    Ok(Some((patch_words, patch_end)))
}

fn install_inline_patch(
    words: &mut [u32],
    patch_start: usize,
    patch_end: usize,
    hot: &PatchWords,
) -> Result<bool, BackendError> {
    let patch = words
        .get_mut(patch_start..patch_end)
        .ok_or(BackendError::CodeTooLarge)?;
    if hot.len > patch.len() {
        return Ok(false);
    }
    patch.fill(enc::nop());
    patch[..hot.len].copy_from_slice(hot.as_slice());
    Ok(true)
}

fn emit_cache(
    words: &mut Vec<u32>,
    exit: CompiledExit,
    decoded: &DecodedSuperBlock,
    address_relocations: &mut AddressRelocations,
) -> Result<(), BackendError> {
    let target = cache_target(exit)
        .unwrap_or_else(|| unreachable!("only dynamic indirect exits use the target cache"));
    let call_return = if exit.reason() == ExitReason::Call {
        let return_rip = decoded
            .next_ip(exit.guest_ip())
            .ok_or(BackendError::EmptyBlock)?;
        Some((return_rip, &mut *address_relocations))
    } else {
        None
    };
    emit_cache_lookup(words, target, call_return)?;
    emit_cache_miss(words, exit, decoded, address_relocations)
}

#[cfg(target_arch = "arm64ec")]
fn emit_native_leaf_return(words: &mut Vec<u32>) -> Result<(), BackendError> {
    let guest_rax = JIT_ABI.guest.gprs[GuestGpr::Rax.index()];
    words.push(enc::ldr_uoff(
        1,
        CALLRET_SP.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::CALLRET_STACK_PTR, 8)?,
    ));
    words.push(enc::ldp_post(
        1,
        ABI_SCRATCH.into(),
        TRANSFER_VALUE.into(),
        CALLRET_SP.into(),
        CALLRET_STEP,
    ));
    words.push(enc::orr_shifted(1, guest_rax.into(), 31, 0, 0, 0));
    let zero_rip = words.len();
    words.push(enc::cbz(1, ABI_SCRATCH.into(), 0));
    let zero_target = words.len();
    words.push(enc::cbz(1, TRANSFER_VALUE.into(), 0));
    words.push(enc::ret(TRANSFER_VALUE.into()));
    let miss = words.len();
    words[zero_rip] = enc::cbz(1, ABI_SCRATCH.into(), branch19_delta(zero_rip, miss)?);
    words[zero_target] = enc::cbz(1, TRANSFER_VALUE.into(), branch19_delta(zero_target, miss)?);
    words.push(enc::ret(30));
    Ok(())
}

#[cfg(target_arch = "arm64ec")]
fn emit_native_jump(words: &mut Vec<u32>, native_exit_offset: u32) -> Result<(), BackendError> {
    let guest_rsp = JIT_ABI.guest.gprs[GuestGpr::Rsp.index()];
    let guest_rax = JIT_ABI.guest.gprs[GuestGpr::Rax.index()];
    let to_exit = words.len();
    words.push(enc::tbz(
        0,
        RET_CACHE_NATIVE_EXIT_TAG.trailing_zeros(),
        ABI_SCRATCH.into(),
        2,
    ));
    let exit = (native_exit_offset / 4) as usize;
    words.push(enc::b(branch_delta(to_exit + 1, exit)?));
    words.push(enc::add_imm(1, guest_rsp.into(), guest_rsp.into(), 8, 0));
    append_jit(words, |writer| {
        jit!(writer;
            ldp X(4), X(5), [X(guest_rsp), #32];
            ldp X(6), X(7), [X(guest_rsp), #48]
        )
    })?;
    words.push(enc::str_uoff(
        1,
        CALLRET_SP.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::CALLRET_STACK_PTR, 8)?,
    ));
    for (index, register) in [0, 1, 2, TRANSFER_VALUE].into_iter().enumerate() {
        words.push(enc::str_uoff(
            1,
            register.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::NATIVE_LEAF_ARGS + index * 8, 8)?,
        ));
    }
    words.push(enc::blr(TRANSFER_VALUE.into()));
    words.push(enc::ldr_uoff(
        1,
        CALLRET_SP.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::CALLRET_STACK_PTR, 8)?,
    ));
    append_jit(
        words,
        |writer| jit!(writer; ldur X(CODEGEN_RESULT), [X(guest_rsp), #-8]),
    )?;
    words.push(enc::orr_shifted(1, guest_rax.into(), 31, 0, 0, 0));
    words.push(enc::ldp_post(
        1,
        ABI_SCRATCH.into(),
        TRANSFER_VALUE.into(),
        CALLRET_SP.into(),
        CALLRET_STEP,
    ));
    let empty = words.len();
    words.push(enc::cbz(1, TRANSFER_VALUE.into(), 0));
    words.push(enc::sub_shifted(
        1,
        ABI_SCRATCH.into(),
        ABI_SCRATCH.into(),
        CODEGEN_RESULT.into(),
        0,
        0,
    ));
    let mismatch = words.len();
    words.push(enc::cbnz(1, ABI_SCRATCH.into(), 0));
    words.push(enc::ret(TRANSFER_VALUE.into()));
    let miss = words.len();
    words[empty] = enc::cbz(1, TRANSFER_VALUE.into(), branch19_delta(empty, miss)?);
    words[mismatch] = enc::cbnz(1, ABI_SCRATCH.into(), branch19_delta(mismatch, miss)?);
    words.push(enc::orr_shifted(
        1,
        TRANSFER_VALUE.into(),
        31,
        CODEGEN_RESULT.into(),
        0,
        0,
    ));
    words.push(enc::orr_shifted(1, 30, 31, CODEGEN_RESULT.into(), 0, 0));
    emit_shared_tail(words, GuestContextLayout::JIT_RETURN_CACHE_ENTRY)
}

fn emit_return_cache_entry(words: &mut Vec<u32>) -> Result<(), BackendError> {
    words.push(enc::ldr_uoff(
        1,
        CALLRET_SP.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::CALLRET_STACK_END, 8)?,
    ));
    emit_cache_lookup(words, gpr(TRANSFER_VALUE), None)?;
    emit_old_return_rsp(words, CODEGEN_RESULT, 8);
    emit_return_miss_values(words, 30, TRANSFER_VALUE, CODEGEN_RESULT)?;
    emit_cache_miss_tail(words, ExitReason::Return)
}

fn emit_return_lookup_entry(words: &mut Vec<u32>) -> Result<(), BackendError> {
    words.push(enc::ldr_uoff(
        1,
        CALLRET_SP.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::CALLRET_STACK_END, 8)?,
    ));
    emit_cache_lookup(words, gpr(TRANSFER_VALUE), None)?;
    words.push(enc::ret(30));
    Ok(())
}

fn emit_cache_miss(
    words: &mut Vec<u32>,
    exit: CompiledExit,
    decoded: &DecodedSuperBlock,
    address_relocations: &mut AddressRelocations,
) -> Result<(), BackendError> {
    let target = cache_target(exit)
        .unwrap_or_else(|| unreachable!("only dynamic indirect exits use the target cache"));
    words.push(enc::orr_shifted(
        1,
        TRANSFER_VALUE.into(),
        31,
        target.index().into(),
        0,
        0,
    ));
    if exit.reason() == ExitReason::Return {
        emit_return_miss_record(
            words,
            exit,
            decoded,
            gpr(TRANSFER_VALUE),
            address_relocations,
        )?;
    } else {
        let source_rip = exit.guest_ip().ok_or(BackendError::EmptyBlock)?;
        address_relocations.emit(words, ABI_SCRATCH, source_rip)?;
        words.push(enc::str_uoff(
            1,
            ABI_SCRATCH.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::EXIT_RIP, 8)?,
        ));
        words.push(enc::str_uoff(
            1,
            TRANSFER_VALUE.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::RIP, 8)?,
        ));
    }
    emit_cache_miss_tail(words, exit.reason())
}

fn emit_cache_miss_tail(words: &mut Vec<u32>, reason: ExitReason) -> Result<(), BackendError> {
    let entry = match reason {
        ExitReason::Indirect => GuestContextLayout::JIT_INDIRECT_MISS_ENTRY,
        ExitReason::Call => GuestContextLayout::JIT_CALL_MISS_ENTRY,
        ExitReason::Return => GuestContextLayout::JIT_RETURN_MISS_ENTRY,
        _ => unreachable!("only dynamic transfer exits use target-cache miss entries"),
    };
    words.push(enc::ldr_uoff(
        1,
        CODEGEN_RESULT.into(),
        STATE_BASE.into(),
        scaled_offset(entry, 8)?,
    ));
    #[cfg(target_arch = "arm64ec")]
    {
        words.push(enc::ldr_uoff(
            1,
            ABI_SCRATCH.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::JIT_DYNAMIC_TRANSFER, 8)?,
        ));
        let no_dynamic = words.len();
        words.push(enc::cbz(1, ABI_SCRATCH.into(), 0));
        words.push(enc::ldr_uoff(
            1,
            14,
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::JIT_NATIVE_EXIT_ENTRY, 8)?,
        ));
        words.push(enc::movz(
            0,
            CACHE_ADDR.into(),
            u32::from(reason == ExitReason::Return),
            0,
        ));
        words.push(enc::movz(1, 30, u32::from(reason == ExitReason::Call), 0));
        words.push(enc::br(ABI_SCRATCH.into()));
        let fallback = words.len();
        words[no_dynamic] = enc::cbz(1, ABI_SCRATCH.into(), branch19_delta(no_dynamic, fallback)?);
    }
    words.push(enc::br(CODEGEN_RESULT.into()));
    Ok(())
}

fn emit_return_miss_record(
    words: &mut Vec<u32>,
    exit: CompiledExit,
    decoded: &DecodedSuperBlock,
    target: Gpr,
    address_relocations: &mut AddressRelocations,
) -> Result<(), BackendError> {
    let (source_rip, stack_increment) = return_miss_details(exit, decoded)?;
    emit_old_return_rsp(words, CODEGEN_RESULT, stack_increment);
    address_relocations.emit(words, ABI_SCRATCH, source_rip)?;
    emit_return_miss_values(words, ABI_SCRATCH, target.index(), CODEGEN_RESULT)
}

fn return_miss_details(
    exit: CompiledExit,
    decoded: &DecodedSuperBlock,
) -> Result<(u64, u64), BackendError> {
    let source_rip = exit.guest_ip().ok_or(BackendError::EmptyBlock)?;
    let instruction = decoded
        .instruction(source_rip)
        .ok_or(BackendError::EmptyBlock)?;
    let mode = match decoded.guest_mode() {
        runtime::frontend::GuestMode::X86_64 => aarch64_ir::GuestMode::X86_64,
        runtime::frontend::GuestMode::X86 => aarch64_ir::GuestMode::X86,
    };
    let stack_increment = x86_lifter::near_return_stack_increment(mode, instruction)
        .ok_or(BackendError::EmptyBlock)?;
    Ok((source_rip, stack_increment))
}

fn emit_old_return_rsp(words: &mut Vec<u32>, destination: u8, stack_increment: u64) {
    let guest_rsp = JIT_ABI.guest.gprs[GuestGpr::Rsp.index()];
    words.push(enc::orr_shifted(
        1,
        destination.into(),
        31,
        guest_rsp.into(),
        0,
        0,
    ));
    let mut remaining = stack_increment;
    while remaining != 0 {
        let step = remaining.min(4095);
        words.push(enc::sub_imm(
            1,
            destination.into(),
            destination.into(),
            step as u32,
            0,
        ));
        remaining -= step;
    }
}

fn emit_return_miss_values(
    words: &mut Vec<u32>,
    source_rip: u8,
    target: u8,
    old_rsp: u8,
) -> Result<(), BackendError> {
    words.push(enc::str_uoff(
        1,
        source_rip.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::EXIT_RIP, 8)?,
    ));
    words.push(enc::str_uoff(
        1,
        target.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::EXIT_ARG0, 8)?,
    ));
    words.push(enc::str_uoff(
        1,
        old_rsp.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::EXIT_ARG1, 8)?,
    ));

    let header =
        u32::from(ExitTag::Ret as u8) | (u32::from(EXIT_RECORD_VALID | EXIT_NEXT_RIP_IN_ARG0) << 8);
    emit_u64(words, ABI_SCRATCH, u64::from(header));
    words.push(enc::str_uoff(
        0,
        ABI_SCRATCH.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::EXIT_HEADER, 4)?,
    ));
    Ok(())
}

fn emit_callret_push(
    words: &mut Vec<u32>,
    guest_return: u8,
    host_return: u8,
    stack: CallRetStackMode,
) -> Result<(), BackendError> {
    if stack.needs_push_bounds_check() {
        words.push(enc::ldr_uoff(
            1,
            ABI_SCRATCH.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::CALLRET_STACK_BASE, 8)?,
        ));
        words.push(enc::eor_shifted(
            1,
            ABI_SCRATCH.into(),
            CALLRET_SP.into(),
            ABI_SCRATCH.into(),
            0,
            0,
        ));
        // The runtime sanitizes the pointer into [base, end], so ptr != base
        // means there is room for one more entry. Keep this check flag-free:
        // CALL/JMP/RET do not modify x86 flags, and the caller may hold them
        // directly in NZCV.
        words.push(enc::cbnz(1, ABI_SCRATCH.into(), 2));
        words.push(enc::ldr_uoff(
            1,
            CALLRET_SP.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::CALLRET_STACK_END, 8)?,
        ));
    }
    words.push(enc::stp_pre(
        1,
        guest_return.into(),
        host_return.into(),
        CALLRET_SP.into(),
        -CALLRET_STEP,
    ));
    Ok(())
}

fn emit_continuation(
    words: &mut Vec<u32>,
    link_miss_stub: &mut Option<usize>,
    return_rip: u64,
    code_start: usize,
    direct_patch: Option<usize>,
) -> Result<PendingLink, BackendError> {
    let patch = direct_patch.unwrap_or_else(|| {
        let patch = words.len();
        words.push(enc::bl(1));
        patch
    });
    let miss = shared_link_miss(words, link_miss_stub)?;
    words[patch] = enc::bl(branch_delta(patch, miss)?);
    let fallback_word = words[patch];
    let veneer = emit_link_veneer(words, code_start)?;
    Ok(PendingLink {
        site_offset: published_byte_offset(code_start, patch)?,
        veneer_offset: published_byte_offset(code_start, veneer)?,
        fallback_word,
        target_rip: return_rip,
        exit_rip: return_rip,
        exit_tag: ExitTag::Fallthrough,
    })
}

fn continuation_target(
    words: &mut Vec<u32>,
    links: &mut Vec<PendingLink>,
    link_miss_stub: &mut Option<usize>,
    return_rip: u64,
    block_entries: &[BlockEntryLayout],
    code_start: usize,
) -> Result<usize, BackendError> {
    // Code invalidation clears every callret entry before retiring this unit,
    // so an in-unit return PC cannot survive a callee's SMC write.
    if let Some(target) = block_entries
        .iter()
        .find(|entry| entry.guest_rip == return_rip)
        .and_then(|entry| entry.linked)
    {
        return Ok(target);
    }
    let target = words.len();
    links.push(emit_continuation(
        words,
        link_miss_stub,
        return_rip,
        code_start,
        None,
    )?);
    Ok(target)
}

fn emit_runtime_exit(
    words: &mut Vec<u32>,
    exit: CompiledExit,
    decoded: &DecodedSuperBlock,
    frame: u32,
    address_relocations: &mut AddressRelocations,
) -> Result<(), BackendError> {
    emit_exit_prefix(words, frame);
    emit_exit_record(words, exit, decoded, address_relocations)?;
    emit_shared_tail(words, GuestContextLayout::JIT_RETURN_ENTRY)
}

#[cfg(target_arch = "arm64ec")]
fn emit_native_exit(
    words: &mut Vec<u32>,
    target: u64,
    frame: u32,
    address_relocations: &mut AddressRelocations,
) -> Result<(), BackendError> {
    emit_exit_prefix(words, frame);
    address_relocations.emit(words, TRANSFER_VALUE, target)?;
    words.push(enc::movz(1, 30, 0, 0));
    emit_shared_tail(words, GuestContextLayout::JIT_NATIVE_EXIT_ENTRY)
}

fn emit_code_changed_exit(
    words: &mut Vec<u32>,
    guest_rip: u64,
    address_relocations: &mut AddressRelocations,
) -> Result<(), BackendError> {
    address_relocations.emit(words, TRANSFER_VALUE, guest_rip)?;
    words.push(enc::str_uoff(
        1,
        TRANSFER_VALUE.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::EXIT_RIP, 8)?,
    ));
    let header = u32::from(ExitTag::CodeChanged as u8) | (u32::from(EXIT_RECORD_VALID) << 8);
    emit_u64(words, ABI_SCRATCH, u64::from(header));
    words.push(enc::str_uoff(
        0,
        ABI_SCRATCH.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::EXIT_HEADER, 4)?,
    ));
    emit_shared_tail(words, GuestContextLayout::JIT_RETURN_ENTRY)
}

fn emit_exit_prefix(words: &mut Vec<u32>, frame: u32) {
    emit_frame_close(words, frame);
}

fn emit_exit_record(
    words: &mut Vec<u32>,
    exit: CompiledExit,
    decoded: &DecodedSuperBlock,
    address_relocations: &mut AddressRelocations,
) -> Result<(), BackendError> {
    if let ExitReason::Trap(kind) = exit.reason() {
        let fault = match kind {
            TrapKind::DivideError => SynchronousFault::exception(TrapVector::De),
            TrapKind::Breakpoint => SynchronousFault::exception(TrapVector::Bp),
            TrapKind::Debug => {
                SynchronousFault::with_cause(TrapVector::Db, ExceptionCause::DebugBreakpoint, 0)
            }
            TrapKind::BoundRange => SynchronousFault::exception(TrapVector::Br),
            TrapKind::Overflow => SynchronousFault::exception(TrapVector::Of),
            TrapKind::InvalidOpcode => SynchronousFault::exception(TrapVector::Ud),
            TrapKind::GeneralProtection { error_code } => {
                SynchronousFault::exception_with_code(TrapVector::Gp, error_code)
            }
        };
        emit_u64(words, ABI_SCRATCH, fault.to_raw());
        words.push(enc::str_uoff(
            1,
            ABI_SCRATCH.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::FAULT, 8)?,
        ));
    }
    let divide = match exit.reason() {
        ExitReason::IntegerDivide { size, signedness } => Some(
            IntegerDivide::new(size.bytes(), signedness == Signedness::Signed)
                .unwrap_or_else(|| unreachable!("IR division width is valid")),
        ),
        _ => None,
    };
    let environment_call_id = match exit.reason() {
        ExitReason::EnvironmentCall(id) => Some(id),
        _ => None,
    };
    let legacy_state_format = match exit.reason() {
        ExitReason::StateSave(format) | ExitReason::StateRestore(format) => Some(match format {
            IrLegacyStateFormat::Fx => LegacyStateFormat::Fx,
            IrLegacyStateFormat::X87Word => LegacyStateFormat::X87Word,
            IrLegacyStateFormat::X87Dword => LegacyStateFormat::X87Dword,
        }),
        _ => None,
    };
    let xsave_format = match exit.reason() {
        ExitReason::Xsave(IrXsaveFormat::Standard) => Some(0_u16),
        ExitReason::Xsave(IrXsaveFormat::Compact) => Some(1_u16),
        _ => None,
    };
    let instruction_length = match exit.reason() {
        ExitReason::Syscall(_)
        | ExitReason::Trap(TrapKind::GeneralProtection { error_code: 0x16a }) => {
            let ip = exit.guest_ip();
            decoded
                .next_ip(ip)
                .zip(ip)
                .map(|(next, start)| next.wrapping_sub(start) as u32)
        }
        _ => None,
    };
    let target = match exit.target() {
        CompiledExitTarget::None => {
            let target = exit.guest_ip().unwrap_or(decoded.guest_end());
            address_relocations.emit(words, TRANSFER_VALUE, target)?;
            TRANSFER_VALUE
        }
        CompiledExitTarget::Guest(target) => {
            address_relocations.emit(words, TRANSFER_VALUE, target)?;
            TRANSFER_VALUE
        }
        CompiledExitTarget::Register(register) => register.index(),
    };
    let has_continuation = matches!(
        exit.reason(),
        ExitReason::Cpuid
            | ExitReason::Xsave(_)
            | ExitReason::Xrstor
            | ExitReason::StateSave(_)
            | ExitReason::StateRestore(_)
            | ExitReason::EnvironmentCall(_)
            | ExitReason::Syscall(SyscallAbi::X86)
    ) || divide.is_some();
    if has_continuation {
        let source = exit.guest_ip().unwrap_or(decoded.guest_start());
        address_relocations.emit(words, ABI_SCRATCH, source)?;
        words.push(enc::str_uoff(
            1,
            ABI_SCRATCH.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::EXIT_RIP, 8)?,
        ));
        let argument_in_arg1 = divide.is_some()
            || matches!(
                exit.reason(),
                ExitReason::Xsave(_)
                    | ExitReason::Xrstor
                    | ExitReason::StateSave(_)
                    | ExitReason::StateRestore(_)
            );
        if argument_in_arg1 {
            words.push(enc::str_uoff(
                1,
                u32::from(target),
                STATE_BASE.into(),
                scaled_offset(GuestContextLayout::EXIT_ARG1, 8)?,
            ));
            let continuation = decoded
                .next_ip(exit.guest_ip())
                .unwrap_or(decoded.guest_end());
            address_relocations.emit(words, TRANSFER_VALUE, continuation)?;
        }
        let continuation = if argument_in_arg1 {
            TRANSFER_VALUE
        } else {
            target
        };
        words.push(enc::str_uoff(
            1,
            u32::from(continuation),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::EXIT_ARG0, 8)?,
        ));
    } else {
        words.push(enc::str_uoff(
            1,
            u32::from(target),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::EXIT_RIP, 8)?,
        ));
    }

    let flags = EXIT_RECORD_VALID
        | if has_continuation {
            EXIT_NEXT_RIP_IN_ARG0
        } else {
            0
        };
    let detail = divide
        .map(|operation| u32::from(operation.encode()))
        .or_else(|| environment_call_id.map(u32::from))
        .or_else(|| legacy_state_format.map(|format| u32::from(format as u16)))
        .or_else(|| xsave_format.map(u32::from))
        .or(instruction_length)
        .unwrap_or(0);
    let header =
        u32::from(exit_tag(exit, decoded) as u8) | (u32::from(flags) << 8) | (detail << 16);
    emit_u64(words, ABI_SCRATCH, u64::from(header));
    words.push(enc::str_uoff(
        0,
        ABI_SCRATCH.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::EXIT_HEADER, 4)?,
    ));
    Ok(())
}

fn emit_cache_probe(words: &mut Vec<u32>, target: Gpr) -> Result<usize, BackendError> {
    let start = words.len();
    let mut patch = PatchWords::new();
    let tag_miss = emit_cache_probe_patch(&mut patch, target)?;
    words.extend_from_slice(patch.as_slice());
    Ok(start + tag_miss)
}

fn emit_second_cache_lookup(words: &mut Vec<u32>, target: Gpr) -> Result<usize, BackendError> {
    let start = words.len();
    let mut patch = PatchWords::new();
    let tag_miss = emit_cache_match_body(&mut patch, target, 1)?;
    words.extend_from_slice(patch.as_slice());
    Ok(start + tag_miss)
}

fn emit_cache_probe_patch(words: &mut PatchWords, target: Gpr) -> Result<usize, BackendError> {
    if !words.push(enc::ldp_off(
        1,
        CACHE_ADDR.into(),
        ABI_SCRATCH.into(),
        STATE_BASE.into(),
        i32::try_from(GuestContextLayout::RET_CACHE_PTR / 8)
            .map_err(|_| BackendError::CodeTooLarge)?,
    )) {
        return Err(BackendError::CodeTooLarge);
    }
    emit_cache_match_body(words, target, 0)
}

fn emit_cache_match_body(
    words: &mut PatchWords,
    target: Gpr,
    way: usize,
) -> Result<usize, BackendError> {
    let bucket = if target.index() == TRANSFER_VALUE {
        CODEGEN_RESULT
    } else {
        TRANSFER_VALUE
    };
    if way == 0 {
        let cache_shift = i64::from(RET_CACHE_BUCKET_SHIFT - RET_CACHE_GUEST_SHIFT);
        words.emit(|writer| {
            jit!(writer;
                and X(ABI_SCRATCH), X(ABI_SCRATCH), X(target.index()), lsl #cache_shift;
                add X(bucket), X(CACHE_ADDR), X(ABI_SCRATCH)
            )
        })?;
    }
    if !words.push(enc::ldp_off(
        1,
        CACHE_ADDR.into(),
        ABI_SCRATCH.into(),
        bucket.into(),
        i32::try_from(way * 2).map_err(|_| BackendError::CodeTooLarge)?,
    )) {
        return Err(BackendError::CodeTooLarge);
    }
    words.emit(|writer| jit!(writer; eor X(CACHE_ADDR), X(CACHE_ADDR), X(target.index())))?;
    let tag_miss = words.len;
    if !words.push(enc::cbnz(1, CACHE_ADDR.into(), 0)) {
        return Err(BackendError::CodeTooLarge);
    }
    Ok(tag_miss)
}

fn emit_frame_close_patch(words: &mut PatchWords, mut frame: u32) -> bool {
    while frame != 0 {
        let step = frame.min(4095);
        if !words.push(enc::add_imm(1, 31, 31, step, 0)) {
            return false;
        }
        frame -= step;
    }
    true
}

fn patch_cache_miss(words: &mut [u32], branch: usize, target: usize) -> Result<(), BackendError> {
    words[branch] = enc::cbnz(1, CACHE_ADDR.into(), branch19_delta(branch, target)?);
    Ok(())
}

fn emit_cache_lookup(
    words: &mut Vec<u32>,
    target: Gpr,
    call_return: Option<(u64, &mut AddressRelocations)>,
) -> Result<(), BackendError> {
    let miss = emit_cache_probe(words, target)?;
    let mut transfer = PatchWords::new();
    if !emit_cache_transfer_patch(&mut transfer, call_return.is_some())? {
        return Err(BackendError::CodeTooLarge);
    }
    let transfer_start = words.len();
    words.extend_from_slice(transfer.as_slice());
    if cfg!(target_arch = "arm64ec")
        && let Some((return_rip, address_relocations)) = call_return
    {
        address_relocations.emit(words, TRANSFER_VALUE, return_rip)?;
        words.push(enc::orr_shifted(1, 30, 31, TRANSFER_VALUE.into(), 0, 0));
        emit_shared_tail(words, GuestContextLayout::JIT_RETURN_CACHE_ENTRY)?;
    }
    let second = words.len();
    patch_cache_miss(words, miss, second)?;
    let second_miss = emit_second_cache_lookup(words, target)?;
    let to_transfer = words.len();
    words.push(enc::b(branch_delta(to_transfer, transfer_start)?));
    let miss = words.len();
    patch_cache_miss(words, second_miss, miss)
}

fn emit_cache_transfer_patch(
    words: &mut PatchWords,
    direct_call: bool,
) -> Result<bool, BackendError> {
    if !cfg!(target_arch = "arm64ec") {
        return Ok(words.push(enc::br(ABI_SCRATCH.into())));
    }
    if !words.push(enc::tbnz(
        0,
        RET_CACHE_NATIVE_TARGET_TAG.trailing_zeros(),
        ABI_SCRATCH.into(),
        2,
    )) || !words.push(enc::br(ABI_SCRATCH.into()))
    {
        return Ok(false);
    }
    emit_native_transfer_patch(words, direct_call)
}

fn emit_native_transfer_patch(
    words: &mut PatchWords,
    direct_call: bool,
) -> Result<bool, BackendError> {
    words.emit(|writer| jit!(writer; and X(TRANSFER_VALUE), X(ABI_SCRATCH), #-4_i64))?;
    let to_leaf = words.len;
    if direct_call
        && !words.push(enc::tbz(
            0,
            RET_CACHE_NATIVE_EXIT_TAG.trailing_zeros(),
            ABI_SCRATCH.into(),
            0,
        ))
    {
        return Ok(false);
    }
    if !words.push(enc::ldr_uoff(
        1,
        14,
        STATE_BASE.into(),
        scaled_offset(
            if direct_call {
                GuestContextLayout::JIT_NATIVE_EXIT_ENTRY
            } else {
                GuestContextLayout::JIT_NATIVE_JUMP_ENTRY
            },
            8,
        )?,
    )) || !words.push(enc::movz(1, 30, 2 | u32::from(direct_call), 0))
        || !words.push(enc::br(14))
    {
        return Ok(false);
    }
    if !direct_call {
        return Ok(true);
    }
    words.set(
        to_leaf,
        enc::tbz(
            0,
            RET_CACHE_NATIVE_EXIT_TAG.trailing_zeros(),
            ABI_SCRATCH.into(),
            branch14_delta(to_leaf, words.len)?,
        ),
    );
    let guest_rsp = JIT_ABI.guest.gprs[GuestGpr::Rsp.index()];
    if !words.push(enc::add_imm(1, guest_rsp.into(), guest_rsp.into(), 8, 0)) {
        return Ok(false);
    }
    words.emit(|writer| {
        jit!(writer;
            ldp X(4), X(5), [X(guest_rsp), #32];
            ldp X(6), X(7), [X(guest_rsp), #48]
        )
    })?;
    let leaf_slot =
        |index: usize| scaled_offset(GuestContextLayout::NATIVE_LEAF_ARGS + index * 8, 8);
    Ok(words.push(enc::str_uoff(
        1,
        CALLRET_SP.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::CALLRET_STACK_PTR, 8)?,
    )) && words.push(enc::str_uoff(1, 0, STATE_BASE.into(), leaf_slot(0)?))
        && words.push(enc::str_uoff(1, 1, STATE_BASE.into(), leaf_slot(1)?))
        && words.push(enc::str_uoff(1, 2, STATE_BASE.into(), leaf_slot(2)?))
        && words.push(enc::str_uoff(
            1,
            TRANSFER_VALUE.into(),
            STATE_BASE.into(),
            leaf_slot(3)?,
        ))
        && words.push(enc::blr(TRANSFER_VALUE.into()))
        && words.push(enc::ldr_uoff(
            1,
            ABI_SCRATCH.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::JIT_NATIVE_LEAF_RETURN_ENTRY, 8)?,
        ))
        && words.push(enc::blr(ABI_SCRATCH.into())))
}

fn emit_link_miss_tail(words: &mut Vec<u32>) -> Result<usize, BackendError> {
    let miss = words.len();
    words.push(enc::ldr_uoff(
        1,
        ABI_SCRATCH.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::JIT_LINK_MISS_ENTRY, 8)?,
    ));
    words.push(enc::br(ABI_SCRATCH.into()));
    Ok(miss)
}

fn shared_link_miss(
    words: &mut Vec<u32>,
    link_miss_stub: &mut Option<usize>,
) -> Result<usize, BackendError> {
    if let Some(miss) = *link_miss_stub {
        return Ok(miss);
    }
    let miss = emit_link_miss_tail(words)?;
    *link_miss_stub = Some(miss);
    Ok(miss)
}

fn emit_link_veneer(words: &mut Vec<u32>, code_start: usize) -> Result<usize, BackendError> {
    let relative = words
        .len()
        .checked_sub(code_start)
        .ok_or(BackendError::CodeTooLarge)?;
    if relative & 1 != 0 {
        words.push(enc::nop());
    }
    let veneer = words.len();
    words.reserve(LINK_VENEER_WORDS);
    words.push(enc::ldr_literal(1, ABI_SCRATCH.into(), 2));
    words.push(enc::br(ABI_SCRATCH.into()));
    words.extend_from_slice(&[0, 0]);
    Ok(veneer)
}

fn emit_shared_tail(words: &mut Vec<u32>, entry_offset: usize) -> Result<(), BackendError> {
    words.push(enc::ldr_uoff(
        1,
        ABI_SCRATCH.into(),
        STATE_BASE.into(),
        scaled_offset(entry_offset, 8)?,
    ));
    words.push(enc::br(ABI_SCRATCH.into()));
    Ok(())
}

fn emit_resolver_call(
    words: &mut Vec<u32>,
    afp: bool,
    apple_afpcr: bool,
    apflg: bool,
) -> Result<[(usize, u8); 2], BackendError> {
    words.push(enc::orr_shifted(1, ABI_ARG2.into(), 31, 30, 0, 0));
    words.push(enc::ldr_uoff(
        1,
        TRANSFER_VALUE.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::JIT_MISS_RESOLVER_FN, 8)?,
    ));
    let missing_resolver = words.len();
    words.push(enc::cbz(1, TRANSFER_VALUE.into(), 0));
    words.push(enc::stp_pre(1, STATE_BASE.into(), 30, 31, -2));
    words.push(enc::orr_shifted(
        1,
        ABI_ARG1.into(),
        31,
        STATE_BASE.into(),
        0,
        0,
    ));
    words.push(enc::ldr_uoff(
        1,
        ABI_ARG0.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::JIT_RUNTIME_CONTEXT, 8)?,
    ));
    words.push(enc::blr(TRANSFER_VALUE.into()));
    words.push(enc::orr_shifted(
        1,
        TRANSFER_VALUE.into(),
        31,
        ABI_ARG0.into(),
        0,
        0,
    ));
    words.push(enc::ldp_post(1, STATE_BASE.into(), 30, 31, 2));
    emit_guest_load(words, apflg)?;
    let unresolved = words.len();
    words.push(enc::cbz(1, TRANSFER_VALUE.into(), 0));
    emit_guest_fp_enter(words, afp, apple_afpcr)?;
    words.push(enc::br(TRANSFER_VALUE.into()));
    Ok([
        (missing_resolver, TRANSFER_VALUE),
        (unresolved, TRANSFER_VALUE),
    ])
}

fn emit_host_return(words: &mut Vec<u32>) {
    emit_host_restore(words);
    emit_u64(words, ABI_ARG0, encode_host_exit());
    words.push(enc::ret(30));
}

fn exit_tag(exit: CompiledExit, decoded: &DecodedSuperBlock) -> ExitTag {
    match exit.reason() {
        ExitReason::Direct => match decoded.flow_control(exit.guest_ip()) {
            FlowControl::ConditionalBranch => ExitTag::CondBranch,
            FlowControl::UnconditionalBranch => ExitTag::Branch,
            _ => ExitTag::Fallthrough,
        },
        ExitReason::StateChange => ExitTag::StateChange,
        ExitReason::Indirect => ExitTag::Indirect,
        ExitReason::Call => ExitTag::Call,
        ExitReason::Return => ExitTag::Ret,
        ExitReason::Syscall(_) => ExitTag::Syscall,
        ExitReason::Cpuid => ExitTag::Cpuid,
        ExitReason::Xsave(_) => ExitTag::Xsave,
        ExitReason::Xrstor => ExitTag::Xrstor,
        ExitReason::StateSave(_) => ExitTag::StateSave,
        ExitReason::StateRestore(_) => ExitTag::StateRestore,
        ExitReason::EnvironmentCall(_) => ExitTag::EnvironmentCall,
        ExitReason::IntegerDivide { .. } => ExitTag::IntegerDivide,
        ExitReason::Trap(_) => ExitTag::Trap,
    }
}

fn emit_frame_open(words: &mut Vec<u32>, frame: u32) {
    emit_sp_adjust(words, frame, false);
}

fn emit_dispatch_entry(
    words: &mut Vec<u32>,
    afp: bool,
    apple_afpcr: bool,
    apflg: bool,
) -> Result<(), BackendError> {
    emit_dispatch_save(words);
    words.push(enc::orr_shifted(
        1,
        STATE_BASE.into(),
        31,
        ABI_ARG0.into(),
        0,
        0,
    ));
    emit_dispatch_fp_save(words);
    emit_guest_load(words, apflg)?;
    emit_guest_fp_enter(words, afp, apple_afpcr)?;
    words.push(enc::br(TRANSFER_VALUE.into()));
    Ok(())
}

fn emit_dispatch_save(words: &mut Vec<u32>) {
    words.push(enc::stp_pre(
        1,
        HOST_CALLEE_GPRS[0].into(),
        HOST_CALLEE_GPRS[1].into(),
        31,
        -HOST_SAVE_SLOTS,
    ));
    for (pair, registers) in HOST_CALLEE_GPRS[2..].as_chunks::<2>().0.iter().enumerate() {
        words.push(enc::stp_off(
            1,
            registers[0].into(),
            registers[1].into(),
            31,
            i32::try_from((pair + 1) * 2)
                .unwrap_or_else(|_| unreachable!("callee-save offset fits")),
        ));
    }
    for (pair, registers) in HOST_CALLEE_VECTORS.as_chunks::<2>().0.iter().enumerate() {
        words.push(enc::stp_simd_off(
            2,
            registers[0].into(),
            registers[1].into(),
            31,
            HOST_GPR_SAVE_SLOTS / 2
                + i32::try_from(pair * 2)
                    .unwrap_or_else(|_| unreachable!("vector-save offset fits")),
        ));
    }
}

fn emit_dispatch_fp_save(words: &mut Vec<u32>) {
    words.push(enc::mrs(CODEGEN_RESULT.into(), enc::FPCR_SYSREG));
    words.push(enc::mrs(CACHE_ADDR.into(), enc::FPSR_SYSREG));
    words.push(enc::stp_off(
        1,
        CODEGEN_RESULT.into(),
        CACHE_ADDR.into(),
        31,
        HOST_FP_SAVE_SLOT,
    ));
}

fn emit_guest_register_pairs<const LOAD: bool>(words: &mut Vec<u32>) {
    // Pair instructions use signed seven-bit offsets scaled by the register width.
    const {
        assert!(GuestContextLayout::GPR_BASE.is_multiple_of(8));
        assert!(GuestContextLayout::XMM_BASE.is_multiple_of(16));
        assert!(JIT_ABI.guest.gprs.len() >= 2 && JIT_ABI.guest.gprs.len().is_multiple_of(2));
        assert!(JIT_ABI.guest.vectors.len() >= 2 && JIT_ABI.guest.vectors.len().is_multiple_of(2));
        assert!(GuestContextLayout::GPR_BASE / 8 + JIT_ABI.guest.gprs.len() - 2 <= 63);
        assert!(GuestContextLayout::XMM_BASE / 16 + JIT_ABI.guest.vectors.len() - 2 <= 63);
    }
    let gpr_pair = if LOAD { enc::ldp_off } else { enc::stp_off };
    let vector_pair = if LOAD {
        enc::ldp_simd_off
    } else {
        enc::stp_simd_off
    };
    let gpr_base = (GuestContextLayout::GPR_BASE / 8) as i32;
    for (pair, registers) in JIT_ABI.guest.gprs.as_chunks::<2>().0.iter().enumerate() {
        words.push(gpr_pair(
            1,
            registers[0].into(),
            registers[1].into(),
            STATE_BASE.into(),
            gpr_base + (pair * 2) as i32,
        ));
    }
    let xmm_base = (GuestContextLayout::XMM_BASE / 16) as i32;
    for (pair, registers) in JIT_ABI.guest.vectors.as_chunks::<2>().0.iter().enumerate() {
        words.push(vector_pair(
            2,
            registers[0].into(),
            registers[1].into(),
            STATE_BASE.into(),
            xmm_base + (pair * 2) as i32,
        ));
    }
}

fn emit_guest_load(words: &mut Vec<u32>, apflg: bool) -> Result<(), BackendError> {
    emit_guest_register_pairs::<true>(words);
    words.push(enc::ldr_uoff(
        1,
        CALLRET_SP.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::CALLRET_STACK_PTR, 8)?,
    ));
    emit_guest_flags_load(words, apflg)
}

fn emit_guest_flags_load(words: &mut Vec<u32>, apflg: bool) -> Result<(), BackendError> {
    words.push(enc::ldr_uoff(
        0,
        CODEGEN_RESULT.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::ARITHMETIC_FLAGS, 4)?,
    ));
    if apflg {
        append_jit(words, |writer| {
            jit!(writer;
                ubfx W(CACHE_ADDR), W(CODEGEN_RESULT), #6, #2;
                lsl W(CACHE_ADDR), W(CACHE_ADDR), #30;
                ubfx W(ABI_SCRATCH), W(CODEGEN_RESULT), #11, #1;
                bfi W(CACHE_ADDR), W(ABI_SCRATCH), #28, #1;
                eor W(ABI_SCRATCH), W(CODEGEN_RESULT), #1;
                bfi W(CACHE_ADDR), W(ABI_SCRATCH), #29, #1;
                ubfx W(ABI_SCRATCH), W(CODEGEN_RESULT), #4, #1;
                bfi W(CACHE_ADDR), W(ABI_SCRATCH), #27, #1;
                ubfx W(ABI_SCRATCH), W(CODEGEN_RESULT), #2, #1;
                bfi W(CACHE_ADDR), W(ABI_SCRATCH), #26, #1;
                msr S3_3_C4_C2_0, X(CACHE_ADDR)
            )
        })?;
        return Ok(());
    }
    append_jit(words, |writer| {
        jit!(writer;
            ubfx W(FLAG_AF), W(CODEGEN_RESULT), #4, #1;
            lsl W(FLAG_AF), W(FLAG_AF), #4;
            ubfx W(FLAG_PF), W(CODEGEN_RESULT), #2, #1;
            eor W(FLAG_PF), W(FLAG_PF), #1;
            ubfx W(CACHE_ADDR), W(CODEGEN_RESULT), #6, #2;
            lsl W(CACHE_ADDR), W(CACHE_ADDR), #30;
            ubfx W(ABI_SCRATCH), W(CODEGEN_RESULT), #11, #1;
            bfi W(CACHE_ADDR), W(ABI_SCRATCH), #28, #1;
            eor W(ABI_SCRATCH), W(CODEGEN_RESULT), #1;
            bfi W(CACHE_ADDR), W(ABI_SCRATCH), #29, #1;
            msr S3_3_C4_C2_0, X(CACHE_ADDR)
        )
    })?;
    Ok(())
}

#[cfg(target_arch = "arm64ec")]
fn emit_guest_pf_af_load(words: &mut Vec<u32>, apflg: bool) -> Result<(), BackendError> {
    words.push(enc::ldr_uoff(
        0,
        CODEGEN_RESULT.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::ARITHMETIC_FLAGS, 4)?,
    ));
    if apflg {
        return append_jit(words, |writer| {
            jit!(writer;
                mrs X(CACHE_ADDR), S3_3_C4_C2_0;
                ubfx W(ABI_SCRATCH), W(CODEGEN_RESULT), #4, #1;
                bfi W(CACHE_ADDR), W(ABI_SCRATCH), #27, #1;
                ubfx W(ABI_SCRATCH), W(CODEGEN_RESULT), #2, #1;
                bfi W(CACHE_ADDR), W(ABI_SCRATCH), #26, #1;
                msr S3_3_C4_C2_0, X(CACHE_ADDR)
            )
        });
    }
    append_jit(words, |writer| {
        jit!(writer;
            ubfx W(FLAG_AF), W(CODEGEN_RESULT), #4, #1;
            lsl W(FLAG_AF), W(FLAG_AF), #4;
            ubfx W(FLAG_PF), W(CODEGEN_RESULT), #2, #1;
            eor W(FLAG_PF), W(FLAG_PF), #1
        )
    })
}

fn emit_guest_store(words: &mut Vec<u32>, apflg: bool) -> Result<(), BackendError> {
    words.push(enc::mrs(CACHE_ADDR.into(), enc::NZCV_SYSREG));
    emit_guest_register_pairs::<false>(words);
    words.push(enc::str_uoff(
        1,
        CALLRET_SP.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::CALLRET_STACK_PTR, 8)?,
    ));
    emit_guest_flags_store(words, apflg)
}

#[cfg(target_arch = "arm64ec")]
fn emit_native_state_store(words: &mut Vec<u32>, apflg: bool) -> Result<(), BackendError> {
    words.push(enc::mrs(CACHE_ADDR.into(), enc::NZCV_SYSREG));
    words.push(enc::str_uoff(
        1,
        CALLRET_SP.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::CALLRET_STACK_PTR, 8)?,
    ));
    emit_guest_flags_store(words, apflg)
}

fn emit_guest_flags_store(words: &mut Vec<u32>, apflg: bool) -> Result<(), BackendError> {
    if apflg {
        append_jit(words, |writer| {
            jit!(writer;
                mov W(CODEGEN_RESULT), WZR;
                ubfx W(ABI_SCRATCH), W(CACHE_ADDR), #26, #1;
                bfi W(CODEGEN_RESULT), W(ABI_SCRATCH), #2, #1;
                ubfx W(ABI_SCRATCH), W(CACHE_ADDR), #27, #1;
                bfi W(CODEGEN_RESULT), W(ABI_SCRATCH), #4, #1;
                lsr W(ABI_SCRATCH), W(CACHE_ADDR), #28;
                bfi W(CODEGEN_RESULT), W(ABI_SCRATCH), #11, #1;
                lsr W(ABI_SCRATCH), W(ABI_SCRATCH), #1;
                bfi W(CODEGEN_RESULT), W(ABI_SCRATCH), #0, #1;
                eor W(CODEGEN_RESULT), W(CODEGEN_RESULT), #1;
                lsr W(ABI_SCRATCH), W(ABI_SCRATCH), #1;
                bfi W(CODEGEN_RESULT), W(ABI_SCRATCH), #6, #2
            )
        })?;
        words.push(enc::str_uoff(
            0,
            CODEGEN_RESULT.into(),
            STATE_BASE.into(),
            scaled_offset(GuestContextLayout::ARITHMETIC_FLAGS, 4)?,
        ));
        return Ok(());
    }
    append_jit(words, |writer| {
        jit!(writer;
            mov W(CODEGEN_RESULT), WZR;
            lsr W(ABI_SCRATCH), W(CACHE_ADDR), #28;
            bfi W(CODEGEN_RESULT), W(ABI_SCRATCH), #11, #1;
            lsr W(ABI_SCRATCH), W(ABI_SCRATCH), #1;
            bfi W(CODEGEN_RESULT), W(ABI_SCRATCH), #0, #1;
            eor W(CODEGEN_RESULT), W(CODEGEN_RESULT), #1;
            lsr W(ABI_SCRATCH), W(ABI_SCRATCH), #1;
            bfi W(CODEGEN_RESULT), W(ABI_SCRATCH), #6, #2;
            eor W(ABI_SCRATCH), W(FLAG_PF), W(FLAG_PF), lsr #4;
            eor W(ABI_SCRATCH), W(ABI_SCRATCH), W(ABI_SCRATCH), lsr #2;
            eor W(ABI_SCRATCH), W(ABI_SCRATCH), W(ABI_SCRATCH), lsr #1;
            and W(ABI_SCRATCH), W(ABI_SCRATCH), #1;
            eor W(ABI_SCRATCH), W(ABI_SCRATCH), #1;
            bfi W(CODEGEN_RESULT), W(ABI_SCRATCH), #2, #1;
            eor W(ABI_SCRATCH), W(FLAG_AF), W(FLAG_PF);
            ubfx W(ABI_SCRATCH), W(ABI_SCRATCH), #4, #1;
            bfi W(CODEGEN_RESULT), W(ABI_SCRATCH), #4, #1
        )
    })?;
    words.push(enc::str_uoff(
        0,
        CODEGEN_RESULT.into(),
        STATE_BASE.into(),
        scaled_offset(GuestContextLayout::ARITHMETIC_FLAGS, 4)?,
    ));
    Ok(())
}

fn emit_host_restore(words: &mut Vec<u32>) {
    for (pair, registers) in HOST_CALLEE_VECTORS.as_chunks::<2>().0.iter().enumerate() {
        words.push(enc::ldp_simd_off(
            2,
            registers[0].into(),
            registers[1].into(),
            31,
            HOST_GPR_SAVE_SLOTS / 2
                + i32::try_from(pair * 2)
                    .unwrap_or_else(|_| unreachable!("vector-restore offset fits")),
        ));
    }
    for (pair, registers) in HOST_CALLEE_GPRS[2..].as_chunks::<2>().0.iter().enumerate() {
        words.push(enc::ldp_off(
            1,
            registers[0].into(),
            registers[1].into(),
            31,
            i32::try_from((pair + 1) * 2)
                .unwrap_or_else(|_| unreachable!("callee-restore offset fits")),
        ));
    }
    words.push(enc::ldp_post(
        1,
        HOST_CALLEE_GPRS[0].into(),
        HOST_CALLEE_GPRS[1].into(),
        31,
        HOST_SAVE_SLOTS,
    ));
}

fn emit_guest_fp_enter(
    words: &mut Vec<u32>,
    afp: bool,
    apple_afpcr: bool,
) -> Result<(), BackendError> {
    let mxcsr = GuestContextLayout::MXCSR as i64;
    let fpcr = CODEGEN_RESULT;
    let orig = CACHE_ADDR;
    let work = ABI_SCRATCH;
    if apple_afpcr {
        append_jit(words, |writer| {
            jit!(writer;
                ldr W(work), [X(STATE_BASE), #mxcsr];
                ubfx W(fpcr), W(work), #6, #1;
                lsr W(work), W(work), #15;
                bfi W(fpcr), W(work), #1, #1
            )?;
            writer.emit_word(enc::msr_apple_afpcr(fpcr.into()))
        })?;
    }
    append_jit(words, |writer| {
        jit!(writer;
            msr S3_3_C4_C4_1, XZR;
            mrs X(orig), S3_3_C4_C4_0;
            ldr W(work), [X(STATE_BASE), #mxcsr];
            mov X(fpcr), X(orig)
        )?;
        if afp {
            jit!(writer;
                orr X(fpcr), X(fpcr), #0x6;
                bfxil X(fpcr), X(work), #6, #1
            )?;
        }
        jit!(writer;
            ror W(work), W(work), #15;
            bfi X(fpcr), X(work), #24, #1;
            rbit W(work), W(work);
            bfi X(fpcr), X(work), #22, #2;
            eor X(work), X(fpcr), X(orig)
        )
    })?;
    words.push(enc::cbz(1, work.into(), 2));
    append_jit(words, |writer| jit!(writer; msr S3_3_C4_C4_0, X(fpcr)))
}

fn emit_guest_fp_leave(words: &mut Vec<u32>, apple_afpcr: bool) -> Result<(), BackendError> {
    let cur = CODEGEN_RESULT;
    let host = ABI_SCRATCH;
    // Direct links keep accumulating in FPSR. Publish the guest status
    // before the resolver, state save or a return to the host.
    let mxcsr = GuestContextLayout::MXCSR as i64;
    words.push(enc::mrs(cur.into(), enc::FPSR_SYSREG));
    let empty = words.len();
    words.push(enc::cbz(0, cur.into(), 0));
    append_jit(words, |writer| {
        jit!(writer; ldr W(CACHE_ADDR), [X(STATE_BASE), #mxcsr])?;
        aarch64_codegen::emit_mxcsr(writer, CACHE_ADDR, cur, host, cur)?;
        jit!(writer; str W(cur), [X(STATE_BASE), #mxcsr])
    })?;
    words[empty] = enc::cbz(0, cur.into(), branch19_delta(empty, words.len())?);
    emit_host_fp_restore(words, apple_afpcr)
}

fn emit_host_fp_restore(words: &mut Vec<u32>, apple_afpcr: bool) -> Result<(), BackendError> {
    let cur = CODEGEN_RESULT;
    let host = ABI_SCRATCH;
    if apple_afpcr {
        words.push(enc::msr_apple_afpcr(31));
    }
    append_jit(words, |writer| {
        jit!(writer;
            ldr X(host), [sp, #HOST_FP_SAVE_OFFSET + 8];
            msr S3_3_C4_C4_1, X(host);
            mrs X(cur), S3_3_C4_C4_0
        )
    })?;
    if cfg!(target_arch = "arm64ec") {
        append_jit(
            words,
            |writer| jit!(writer; str X(cur), [sp, #(HOST_NATIVE_RESUME_SLOT + 1) * 8]),
        )?;
    }
    append_jit(words, |writer| {
        jit!(writer;
            ldr X(host), [sp, #HOST_FP_SAVE_OFFSET];
            eor X(cur), X(cur), X(host)
        )
    })?;
    words.push(enc::cbz(1, cur.into(), 2));
    append_jit(words, |writer| jit!(writer; msr S3_3_C4_C4_0, X(host)))
}

fn append_jit(
    words: &mut Vec<u32>,
    emit: impl FnOnce(&mut CodeWriter<'_>) -> Result<(), AssembleError>,
) -> Result<(), BackendError> {
    let mut buffer = PatchWords::new();
    buffer.emit(emit)?;
    words.extend_from_slice(buffer.as_slice());
    Ok(())
}

fn emit_frame_close(words: &mut Vec<u32>, frame: u32) {
    emit_sp_adjust(words, frame, true);
}

fn emit_sp_adjust(words: &mut Vec<u32>, mut bytes: u32, add: bool) {
    while bytes != 0 {
        let step = bytes.min(4095);
        words.push(if add {
            enc::add_imm(1, 31, 31, step, 0)
        } else {
            enc::sub_imm(1, 31, 31, step, 0)
        });
        bytes -= step;
    }
}

fn emit_u64(words: &mut Vec<u32>, register: u8, value: u64) -> u8 {
    let encoded = encode_u64_compact(register, value);
    words.extend_from_slice(encoded.words());
    encoded.mask()
}

pub(super) struct EncodedU64 {
    words: [u32; 4],
    mask: u8,
    len: usize,
}

impl EncodedU64 {
    pub(super) fn words(&self) -> &[u32] {
        &self.words[..self.len]
    }

    pub(super) fn mask(&self) -> u8 {
        self.mask
    }
}

pub(super) fn encode_u64_compact(register: u8, value: u64) -> EncodedU64 {
    let mut words = [0; 4];
    let mut mask = 0_u8;
    let mut len = 0;
    let mut emitted = false;
    for shift in 0..4 {
        let half = ((value >> (shift * 16)) & 0xffff) as u32;
        if half == 0 && (emitted || value != 0) {
            continue;
        }
        words[len] = if emitted {
            enc::movk(1, register.into(), half, shift)
        } else {
            emitted = true;
            enc::movz(1, register.into(), half, shift)
        };
        mask |= 1 << shift;
        len += 1;
    }
    EncodedU64 { words, mask, len }
}

fn emit_u64_fixed(words: &mut Vec<u32>, register: u8, value: u64) {
    words.extend_from_slice(encode_u64_fixed(register, value).words());
}

pub(super) fn encode_u64_fixed(register: u8, value: u64) -> EncodedU64 {
    let words = core::array::from_fn(|index| {
        let shift = index as u32;
        let half = ((value >> (shift * 16)) & 0xffff) as u32;
        if shift == 0 {
            enc::movz(1, register.into(), half, shift)
        } else {
            enc::movk(1, register.into(), half, shift)
        }
    });
    EncodedU64 {
        words,
        mask: 0xf,
        len: 4,
    }
}

fn align_frame(bytes: u32) -> Result<u32, BackendError> {
    bytes
        .checked_add(15)
        .map(|bytes| bytes & !15)
        .ok_or(BackendError::CodeTooLarge)
}

fn crc32_update(initial: u32, bytes: &[u8], polynomial: u32) -> u32 {
    bytes.iter().fold(initial, |crc, &byte| {
        let mut crc = crc ^ u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (polynomial & 0_u32.wrapping_sub(crc & 1));
        }
        crc
    })
}

fn branch_delta(source: usize, target: usize) -> Result<i32, BackendError> {
    relative_word_delta::<26>(source, target)
}

fn branch14_delta(source: usize, target: usize) -> Result<i32, BackendError> {
    relative_word_delta::<14>(source, target)
}

fn branch19_delta(source: usize, target: usize) -> Result<i32, BackendError> {
    relative_word_delta::<19>(source, target)
}

fn relative_word_delta<const BITS: u32>(source: usize, target: usize) -> Result<i32, BackendError> {
    const { assert!(BITS > 0 && BITS < i32::BITS) };
    let delta = isize::try_from(target)
        .ok()
        .and_then(|target| isize::try_from(source).ok().map(|source| target - source))
        .and_then(|delta| i32::try_from(delta).ok())
        .ok_or(BackendError::CodeTooLarge)?;
    let limit = 1_i32 << (BITS - 1);
    if !(-limit..limit).contains(&delta) {
        return Err(BackendError::CodeTooLarge);
    }
    Ok(delta)
}

fn adr_delta(source: usize, target: usize) -> Result<i32, BackendError> {
    let words = branch19_delta(source, target)?;
    words.checked_mul(4).ok_or(BackendError::CodeTooLarge)
}

fn scaled_offset(offset: usize, scale: u32) -> Result<u32, BackendError> {
    let offset = u32::try_from(offset).map_err(|_| BackendError::CodeTooLarge)?;
    if offset % scale != 0 || offset / scale > 4095 {
        return Err(BackendError::StateLayout { offset });
    }
    Ok(offset / scale)
}

fn byte_offset(words: usize) -> Result<u32, BackendError> {
    words
        .checked_mul(4)
        .and_then(|bytes| u32::try_from(bytes).ok())
        .ok_or(BackendError::CodeTooLarge)
}

fn published_byte_offset(code_start: usize, word: usize) -> Result<u32, BackendError> {
    byte_offset(
        word.checked_sub(code_start)
            .ok_or(BackendError::CodeTooLarge)?,
    )
}

fn gpr(index: u8) -> Gpr {
    Gpr::new(index).unwrap_or_else(|| unreachable!("runtime ABI uses valid AArch64 registers"))
}

fn register_set<C: aarch64_codegen::RegisterClass>(bits: u32) -> RegisterSet<C> {
    RegisterSet::from_bits(bits)
        .unwrap_or_else(|| unreachable!("runtime ABI register mask matches its class"))
}

#[cfg(all(test, not(target_arch = "arm64ec")))]
mod tests {
    use super::*;

    #[test]
    fn temporary_assembly_preserves_output_on_capacity_errors() {
        let mut words = alloc::vec![enc::brk(1)];
        let emit_count = |writer: &mut CodeWriter<'_>, count| {
            for _ in 0..count {
                writer.emit_word(enc::nop())?;
            }
            Ok(())
        };
        assert!(
            append_jit(&mut words, |writer| emit_count(
                writer,
                MAX_INLINE_PATCH_WORDS + 1
            ))
            .is_err()
        );
        assert_eq!(words, alloc::vec![enc::brk(1)]);
        append_jit(&mut words, |writer| {
            emit_count(writer, MAX_INLINE_PATCH_WORDS)
        })
        .unwrap();
        assert_eq!(words.len(), MAX_INLINE_PATCH_WORDS + 1);
        assert!(words[1..].iter().all(|&word| word == enc::nop()));

        let mut patch = PatchWords::new();
        assert!(patch.push(enc::brk(1)));
        assert!(
            patch
                .emit(|writer| emit_count(writer, MAX_INLINE_PATCH_WORDS))
                .is_err()
        );
        assert_eq!(patch.as_slice(), &[enc::brk(1)]);
        patch.emit(|writer| writer.emit_word(enc::brk(2))).unwrap();
        assert_eq!(patch.as_slice(), &[enc::brk(1), enc::brk(2)]);
    }

    #[test]
    fn guest_register_loads_and_stores_share_layout() {
        let mut loads = Vec::new();
        let mut stores = Vec::new();
        emit_guest_register_pairs::<true>(&mut loads);
        emit_guest_register_pairs::<false>(&mut stores);
        assert_eq!(loads.len(), stores.len());
        assert_eq!(
            loads.len(),
            (JIT_ABI.guest.gprs.len() + JIT_ABI.guest.vectors.len()) / 2
        );
        for (&load, &store) in loads.iter().zip(&stores) {
            assert_eq!(load ^ store, 1 << 22);
            assert_eq!((load >> 5) & 31, u32::from(STATE_BASE));
        }
        let mut index = 0;
        for (registers, base, scale) in [
            (
                JIT_ABI.guest.gprs.as_slice(),
                GuestContextLayout::GPR_BASE,
                8,
            ),
            (
                JIT_ABI.guest.vectors.as_slice(),
                GuestContextLayout::XMM_BASE,
                16,
            ),
        ] {
            for (pair, registers) in registers.chunks_exact(2).enumerate() {
                let word = loads[index];
                assert_eq!(word & 31, u32::from(registers[0]));
                assert_eq!((word >> 10) & 31, u32::from(registers[1]));
                assert_eq!(((word >> 15) & 127) as usize, base / scale + pair * 2);
                index += 1;
            }
        }
    }

    #[test]
    fn relative_offsets_preserve_signed_limits_and_adr_units() {
        fn check<const BITS: u32>() {
            let limit = 1_usize << (BITS - 1);
            for base in [0, 17, 4096] {
                assert_eq!(relative_word_delta::<BITS>(base, base).ok(), Some(0));
                assert_eq!(
                    relative_word_delta::<BITS>(base, base + limit - 1).ok(),
                    Some(limit as i32 - 1)
                );
                assert_eq!(
                    relative_word_delta::<BITS>(base + limit, base).ok(),
                    Some(-(limit as i32))
                );
                assert!(relative_word_delta::<BITS>(base, base + limit).is_err());
                assert!(relative_word_delta::<BITS>(base + limit + 1, base).is_err());
            }
            assert!(relative_word_delta::<BITS>(0, usize::MAX).is_err());
            assert!(relative_word_delta::<BITS>(usize::MAX, 0).is_err());
        }
        check::<14>();
        check::<19>();
        check::<26>();
        assert_eq!(adr_delta(1, 2).ok(), Some(4));
        assert_eq!(adr_delta(2, 1).ok(), Some(-4));
        assert_eq!(adr_delta(0, (1 << 18) - 1).ok(), Some((1 << 20) - 4));
        assert_eq!(adr_delta(1 << 18, 0).ok(), Some(-(1 << 20)));
        assert!(adr_delta(0, 1 << 18).is_err());
        assert!(adr_delta((1 << 18) + 1, 0).is_err());
    }

    #[test]
    fn address_emission_errors_preserve_code_and_records() {
        for mode in [AddressMode::Template, AddressMode::Relocatable] {
            let mut records = AddressRelocations::new(mode, 3);
            let mut words = alloc::vec![enc::nop(); 2];
            let before = words.clone();
            assert!(matches!(
                records.emit(&mut words, 3, 0x2000),
                Err(BackendError::CodeTooLarge)
            ));
            assert_eq!(words, before);
            assert!(records.entries.is_empty());
            assert!(records.template_entries.is_empty());
        }
    }

    #[test]
    fn body_address_batch_errors_preserve_existing_records() {
        for mode in [AddressMode::Template, AddressMode::Relocatable] {
            let mut records = AddressRelocations::new(mode, 10);
            let mut words = alloc::vec![enc::nop(); 10];
            records.emit(&mut words, 3, 0x2000).unwrap();
            let entries = records.entries.clone();
            let template_entries = records.template_entries.clone();
            let slots = alloc::vec![
                GuestAddressSlot {
                    word_offset: 20,
                    register: 4,
                    guest_address: 0x3000
                },
                GuestAddressSlot {
                    word_offset: 0,
                    register: 5,
                    guest_address: 0x4000
                },
            ];
            assert!(matches!(
                records.append_body_slots(0, slots),
                Err(BackendError::CodeTooLarge)
            ));
            assert_eq!(records.entries, entries);
            assert_eq!(records.template_entries, template_entries);
        }
    }

    #[test]
    fn address_records_share_the_code_base_and_mode() {
        for mode in [AddressMode::Template, AddressMode::Relocatable] {
            let mut records = AddressRelocations::new(mode, 10);
            records
                .append_body_slots(
                    20,
                    alloc::vec![GuestAddressSlot {
                        word_offset: 2,
                        register: 4,
                        guest_address: 0x3000,
                    }],
                )
                .unwrap();
            let mut words = alloc::vec![enc::nop(); 10];
            records.emit(&mut words, 3, 0x2000).unwrap();
            let entries: Vec<_> = if mode == AddressMode::Template {
                assert!(records.entries.is_empty());
                assert_eq!(records.template_entries[0].encoding_mask, 0xf);
                assert_eq!(records.template_entries[1].encoding_mask, 1);
                records
                    .template_entries
                    .iter()
                    .map(|entry| (entry.word_offset, entry.register, entry.guest_address))
                    .collect()
            } else {
                assert!(records.template_entries.is_empty());
                records
                    .entries
                    .iter()
                    .map(|entry| (entry.word_offset, entry.register, entry.guest_address))
                    .collect()
            };
            assert_eq!(entries, alloc::vec![(12, 4, 0x3000), (0, 3, 0x2000)]);
        }
        let mut records = AddressRelocations::new(AddressMode::Compact, 0);
        let mut words = Vec::new();
        records.emit(&mut words, 3, 0x2000).unwrap();
        assert_eq!(words.len(), 1);
        assert!(records.entries.is_empty());
        assert!(records.template_entries.is_empty());
    }

    #[test]
    fn body_address_offsets_reject_underflow_and_overflow() {
        for (code_start, body_start, word_offset) in
            [(10, 0, 2), (0, usize::MAX, 1), (0, u32::MAX as usize, 1)]
        {
            let mut records = AddressRelocations::new(AddressMode::Template, code_start);
            assert!(matches!(
                records.append_body_slots(
                    body_start,
                    alloc::vec![GuestAddressSlot {
                        word_offset,
                        register: 3,
                        guest_address: 0x2000,
                    }]
                ),
                Err(BackendError::CodeTooLarge)
            ));
            assert!(records.template_entries.is_empty());
        }
    }

    #[test]
    fn immediate_encodings_preserve_values_masks_and_registers() {
        for mask in 0_u8..16 {
            let value = (0..4).fold(0_u64, |value, lane| {
                if mask & (1 << lane) != 0 {
                    value | ((0x1234 + lane as u64) << (lane * 16))
                } else {
                    value
                }
            });
            for register in [0, 3, 30] {
                for (encoded, expected_mask) in [
                    (encode_u64_compact(register, value), mask.max(1)),
                    (encode_u64_fixed(register, value), 0xf),
                ] {
                    assert_eq!(encoded.mask(), expected_mask);
                    assert_eq!(encoded.words().len(), expected_mask.count_ones() as usize);
                    let mut decoded = 0_u64;
                    let mut seen = 0_u8;
                    for (index, &word) in encoded.words().iter().enumerate() {
                        assert_eq!(word & 31, u32::from(register));
                        assert_eq!(
                            word & 0xff80_0000,
                            if index == 0 { 0xd280_0000 } else { 0xf280_0000 }
                        );
                        let lane = (word >> 21) & 3;
                        assert_eq!(seen & (1 << lane), 0);
                        seen |= 1 << lane;
                        decoded |= u64::from((word >> 5) & 0xffff) << (lane * 16);
                    }
                    assert_eq!(seen, expected_mask);
                    assert_eq!(decoded, value);
                }
            }
        }
    }

    #[test]
    fn non_ec_native_entries_trap_without_touching_the_host_frame() {
        let stubs = RuntimeStubs::new(HostFeatures::empty());
        let exit = stubs.native_exit_offset as usize / 4;
        let leaf_return = stubs.native_leaf_return_offset as usize / 4;
        let jump = stubs.native_jump_offset as usize / 4;
        assert_eq!(stubs.words[exit], enc::brk(0));
        assert_eq!(stubs.words[leaf_return], enc::brk(0));
        assert_eq!(stubs.words[jump], enc::brk(0));
    }

    #[test]
    fn shared_link_miss_tags_the_call_site_before_resolving() {
        let stubs = RuntimeStubs::new(HostFeatures::empty());
        let link_miss = stubs.link_miss_offset as usize / 4;
        assert_eq!(
            stubs.words[link_miss],
            enc::sub_imm(1, TRANSFER_VALUE.into(), 30, 3, 0)
        );
        assert_eq!(
            stubs.words[link_miss + 1],
            enc::orr_shifted(1, 30, 31, TRANSFER_VALUE.into(), 0, 0)
        );
    }

    #[test]
    fn test_branch_delta_uses_the_architectural_14_bit_range() {
        assert_eq!(branch14_delta(0, 8191).ok(), Some(8191));
        assert_eq!(branch14_delta(8192, 0).ok(), Some(-8192));
        assert!(branch14_delta(0, 8192).is_err());
        assert!(branch14_delta(8193, 0).is_err());
    }
}
