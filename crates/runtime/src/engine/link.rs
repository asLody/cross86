use crate::backend::{Backend, Frontend, FrontendThread, GuestMode};
use crate::block::{
    CompiledBlock, EXIT_NEXT_RIP_IN_ARG0, EXIT_RECORD_VALID, ExitRecord, ExitTag,
    JIT_LINK_EXIT_PTR_TAG, JIT_MISS_CALL_TOKEN, JIT_MISS_INDIRECT_TOKEN, JIT_MISS_RETURN_TOKEN,
};
use crate::cache::CacheKey;
use crate::context::{Gpr, GuestContext};
use crate::engine::{EngineError, EngineThread};
use crate::fault::{ExecutionFault, SynchronousFault, TrapVector};
use crate::ret_cache::RET_CACHE_NATIVE_TARGET_TAG;

use super::execute::publish_execution_fault;

#[derive(Copy, Clone)]
struct LinkTarget {
    block: CompiledBlock,
    link_entry: u64,
    cache_entry: u64,
    entry: u64,
}

impl LinkTarget {
    #[must_use]
    #[inline]
    fn from_block(block: CompiledBlock, direct_call: bool) -> Option<Self> {
        if !block.is_direct_link_target() {
            return None;
        }
        let link_entry = block.chained_entry_addr();
        let cache_entry =
            if block.cache_entry_valid && block.contains_host_offset(block.cache_entry_offset) {
                block.cache_entry_addr()
            } else {
                0
            };
        let entry = if direct_call { link_entry } else { cache_entry };
        (entry != 0).then_some(Self {
            block,
            link_entry,
            cache_entry,
            entry,
        })
    }
}

#[inline]
fn link_site_addr(record_ptr: *mut ()) -> Option<u64> {
    let raw = record_ptr as u64;
    (raw & JIT_LINK_EXIT_PTR_TAG != 0).then_some(raw & !JIT_LINK_EXIT_PTR_TAG)
}

#[inline]
fn cached_exit_tag(record_ptr: *mut ()) -> Option<ExitTag> {
    match record_ptr as u64 {
        JIT_MISS_INDIRECT_TOKEN => Some(ExitTag::Indirect),
        JIT_MISS_CALL_TOKEN => Some(ExitTag::Call),
        JIT_MISS_RETURN_TOKEN => Some(ExitTag::Ret),
        _ => None,
    }
}

pub(super) extern "C" fn jit_miss_resolve<B, F, T>(
    thread_ptr: *mut (),
    guest_context: *mut GuestContext,
    record_ptr: *mut (),
) -> u64
where
    B: Backend,
    F: Frontend,
    T: FrontendThread,
{
    if thread_ptr.is_null() || guest_context.is_null() {
        return 0;
    }

    let guest_context = unsafe { &mut *guest_context };
    if guest_context.runtime.jit_runtime_context != thread_ptr as u64 {
        return 0;
    }
    guest_context.runtime.jit_miss_link_site = 0;
    let thread = unsafe { &mut *thread_ptr.cast::<EngineThread<'_, B, F, T>>() };
    thread.frontend_thread.leave_translated_code();
    let resolved = (|| {
        let link_site = link_site_addr(record_ptr);
        let mut indirect_ic_site = false;
        if let Some(site_addr) = link_site {
            let Some(exit) = thread.engine.backend.link_exit(site_addr) else {
                return 0;
            };
            let target_rip = if exit.target_rip == 0 && exit.exit_tag == ExitTag::Call {
                indirect_ic_site = true;
                guest_context.rip
            } else {
                exit.target_rip
            };
            set_link_exit_record(guest_context, target_rip, exit.exit_rip, exit.exit_tag);
            guest_context.runtime.jit_miss_link_site = site_addr;
        } else if let Some(exit_tag) = cached_exit_tag(record_ptr) {
            if exit_tag == ExitTag::Ret {
                let exit = guest_context.runtime.exit;
                if exit.exit_tag() != Some(ExitTag::Ret) || !exit.next_rip_in_arg0() {
                    return 0;
                }
            } else {
                let target_rip = guest_context.rip;
                let source_rip = guest_context.runtime.exit.rip;
                guest_context.runtime.exit = cached_transfer_exit(exit_tag, source_rip, target_rip);
            }
        } else if !record_ptr.is_null() {
            return 0;
        }

        let Some(exit_tag) = guest_context.runtime.exit.exit_tag() else {
            return 0;
        };
        if matches!(
            exit_tag,
            ExitTag::Syscall
                | ExitTag::Cpuid
                | ExitTag::Xsave
                | ExitTag::Xrstor
                | ExitTag::StateSave
                | ExitTag::StateRestore
                | ExitTag::EnvironmentCall
                | ExitTag::IntegerDivide
                | ExitTag::WriteFault
                | ExitTag::Trap
        ) {
            return 0;
        }
        let target_rip = if guest_context.runtime.exit.next_rip_in_arg0() {
            guest_context.runtime.exit.arg0
        } else {
            guest_context.runtime.exit.rip
        };
        let target_rip = thread
            .frontend_thread
            .canonicalize_transfer_target(target_rip);
        let source_rip = guest_context.runtime.exit.rip;
        thread
            .engine
            .backend
            .on_transfer_miss(source_rip, target_rip, exit_tag, guest_context);
        if cached_exit_tag(record_ptr).is_some() || indirect_ic_site {
            thread.ret_cache.note_miss(target_rip);
            thread.publish_fast_transfer_cache(guest_context);
        }
        let target_guest_mode = thread.guest_mode_for_context(guest_context);
        if target_guest_mode == GuestMode::X86_64 && !is_canonical_x86_64(target_rip) {
            let source_rip = guest_context.runtime.exit.rip;
            if exit_tag == ExitTag::Ret {
                guest_context.gpr[Gpr::Rsp.index()] = guest_context.runtime.exit.arg1;
            }
            guest_context.rip = source_rip;
            guest_context.runtime.exit = ExitRecord {
                tag: ExitTag::Trap as u8,
                flags: EXIT_RECORD_VALID,
                reserved: 0,
                rip: source_rip,
                arg0: 0,
                arg1: target_rip,
            };
            guest_context.runtime.fault = SynchronousFault::exception(TrapVector::Gp);
            return 0;
        }
        guest_context.rip = target_rip;
        thread.callret_stack_ptr = guest_context.runtime.callret_stack_ptr;
        let target_budget = thread.engine.config.block_budget;
        let target_context = thread.refresh_translation_context(guest_context);
        let target_domain = thread
            .engine
            .domain_for_context(target_guest_mode, target_context);
        if !thread.can_link_transfer(guest_context, target_guest_mode) {
            return 0;
        }
        let block = match thread.resolve_direct_link_target_in(
            target_rip,
            target_guest_mode,
            target_context,
            target_budget,
        ) {
            Ok(Some(block)) => block,
            Ok(None) => return 0,
            Err(error) => {
                if exit_tag != ExitTag::Ret {
                    return 0;
                }
                let EngineError::Backend(error) = error else {
                    return 0;
                };
                let Some(fault) = thread.engine.backend.execution_fault(&error) else {
                    return 0;
                };
                publish_return_target_fault(guest_context, fault);
                return 0;
            }
        };
        if cached_exit_tag(record_ptr).is_some()
            && matches!(exit_tag, ExitTag::Call | ExitTag::Indirect)
            && let Some(native) = thread
                .frontend_thread
                .resolve_native_transfer(target_rip, exit_tag == ExitTag::Call)
            && native.cache_entry & RET_CACHE_NATIVE_TARGET_TAG != 0
            && native.resume_entry != 0
        {
            thread.ret_cache.update(target_rip, native.cache_entry);
            thread.prepare_guest_context(guest_context);
            guest_context.runtime.exit.arg1 = native.resume_value;
            return native.resume_entry;
        }
        let snapshot = thread.engine.cache.link_snapshot();
        let key = CacheKey {
            guest_rip: target_rip,
            domain: target_domain,
        };
        let Some(link_entry) = snapshot.lookup_direct_link_target(key) else {
            return 0;
        };
        if block != link_entry.block {
            return 0;
        }
        let Some(link) = LinkTarget::from_block(block, exit_tag == ExitTag::Call) else {
            return 0;
        };
        let link_site = guest_context.runtime.jit_miss_link_site;
        if link_site != 0 {
            if indirect_ic_site {
                thread.engine.backend.patch_indirect_call_site(
                    link_site,
                    target_rip,
                    link.link_entry,
                );
            } else {
                thread.engine.backend.patch_direct_call_site(
                    link_site,
                    link.link_entry,
                    link.cache_entry,
                );
            }
            guest_context.runtime.jit_miss_link_site = 0;
        }
        let _ = thread.update_fast_cache_entry(link.block);
        thread.prepare_guest_context(guest_context);
        guest_context.runtime.exit.arg1 = 0;
        link.entry
    })();
    thread.frontend_thread.enter_translated_code();
    if thread.frontend_thread.interrupt_pending() {
        return 0;
    }
    resolved
}

fn cached_transfer_exit(exit_tag: ExitTag, source_rip: u64, target_rip: u64) -> ExitRecord {
    debug_assert!(matches!(exit_tag, ExitTag::Call | ExitTag::Indirect));
    ExitRecord {
        tag: exit_tag as u8,
        flags: EXIT_RECORD_VALID | EXIT_NEXT_RIP_IN_ARG0,
        reserved: 0,
        rip: source_rip,
        arg0: target_rip,
        arg1: 0,
    }
}

fn publish_return_target_fault(guest_context: &mut GuestContext, fault: ExecutionFault) {
    // A canonical RET target faults on the subsequent instruction fetch. The
    // stack pop and immediate cleanup have already retired at that boundary.
    publish_execution_fault(guest_context, fault);
}

#[inline]
const fn is_canonical_x86_64(address: u64) -> bool {
    let upper = address >> 48;
    upper == ((address >> 47) & 1) * 0xffff
}

pub(super) extern "C" fn jit_miss_restore<B, F, T>(
    thread_ptr: *mut (),
    guest_context: *mut GuestContext,
    record_ptr: *mut (),
) -> u64
where
    B: Backend,
    F: Frontend,
    T: FrontendThread,
{
    if thread_ptr.is_null() || guest_context.is_null() {
        return 0;
    }

    let guest_context = unsafe { &mut *guest_context };
    if guest_context.runtime.jit_runtime_context != thread_ptr as u64 {
        return 0;
    }
    let thread = unsafe { &mut *thread_ptr.cast::<EngineThread<'_, B, F, T>>() };
    if let Some(site_addr) = link_site_addr(record_ptr) {
        if let Some(exit) = thread.engine.backend.link_exit(site_addr) {
            let target_rip = if exit.target_rip == 0 && exit.exit_tag == ExitTag::Call {
                guest_context.rip
            } else {
                exit.target_rip
            };
            set_link_exit_record(guest_context, target_rip, exit.exit_rip, exit.exit_tag);
            guest_context.runtime.jit_miss_link_site = site_addr;
        }
    }
    0
}

#[inline]
fn set_link_exit_record(
    guest_context: &mut GuestContext,
    target_rip: u64,
    exit_rip: u64,
    exit_tag: ExitTag,
) {
    guest_context.runtime.exit = ExitRecord {
        tag: exit_tag as u8,
        flags: EXIT_RECORD_VALID | EXIT_NEXT_RIP_IN_ARG0,
        reserved: 0,
        rip: exit_rip,
        arg0: target_rip,
        arg1: 0,
    };
}

#[cfg(test)]
mod tests {
    use super::{cached_transfer_exit, is_canonical_x86_64, publish_return_target_fault};
    use crate::block::{EXIT_NEXT_RIP_IN_ARG0, EXIT_RECORD_VALID, ExitRecord, ExitTag};
    use crate::context::{Gpr, GuestContext};
    use crate::fault::{ExecutionFault, SynchronousFault, TrapVector};

    #[test]
    fn x86_64_targets_require_canonical_sign_extension() {
        assert!(is_canonical_x86_64(0x0000_7fff_ffff_ffff));
        assert!(is_canonical_x86_64(0xffff_8000_0000_0000));
        assert!(!is_canonical_x86_64(0x0000_8000_0000_0000));
        assert!(!is_canonical_x86_64(0xffff_7fff_ffff_ffff));
    }

    #[test]
    fn return_target_fetch_fault_preserves_retired_stack_and_target_rip() {
        let source_rip = 0x1234_5678;
        let target_rip = 0x2000_0000;
        let retired_rsp = 0x7000_1020;
        let mut context = GuestContext::default();
        context.gpr[Gpr::Rsp.index()] = retired_rsp;
        context.runtime.exit = ExitRecord {
            tag: ExitTag::Ret as u8,
            flags: EXIT_RECORD_VALID | EXIT_NEXT_RIP_IN_ARG0,
            reserved: 0,
            rip: source_rip,
            arg0: target_rip,
            arg1: retired_rsp - 0x18,
        };
        let fault = ExecutionFault {
            rip: target_rip,
            address: target_rip,
            exception: SynchronousFault::exception(TrapVector::Pf),
        };

        publish_return_target_fault(&mut context, fault);

        assert_eq!(context.rip, target_rip);
        assert_eq!(context.gpr[Gpr::Rsp.index()], retired_rsp);
        assert_eq!(context.runtime.exit.exit_tag(), Some(ExitTag::Trap));
        assert_eq!(context.runtime.exit.rip, target_rip);
        assert_eq!(context.runtime.exit.arg0, target_rip);
        assert_eq!(context.runtime.fault, fault.exception);
    }

    #[test]
    fn cached_indirect_miss_preserves_source_and_target() {
        let record = cached_transfer_exit(ExitTag::Indirect, 0x1234, 0x5678);

        assert_eq!(record.exit_tag(), Some(ExitTag::Indirect));
        assert!(record.next_rip_in_arg0());
        assert_eq!(record.rip, 0x1234);
        assert_eq!(record.arg0, 0x5678);
    }
}
