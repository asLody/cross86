use alloc::alloc::{Layout, alloc, dealloc};
use core::ptr::NonNull;

use runtime::context::GuestContext;
use runtime::execution::{ExitRecord, ExitTag, LegacyStateFormat};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
use runtime::helpers::{
    XSAVE_AREA_ALIGNMENT, cross86_xrstor, cross86_xsave, cross86_xsavec, restore_legacy_state,
    save_legacy_state, xrstor_components, xsave_area_size,
};

use crate::ntdll;

pub fn execute(context: &mut GuestContext, exit: ExitRecord) -> bool {
    let Some(tag) = exit.exit_tag() else {
        return false;
    };
    let address = exit.arg1;
    let (size, alignment, write, legacy) = match tag {
        ExitTag::Xsave => (xsave_area_size(context), XSAVE_AREA_ALIGNMENT, true, None),
        ExitTag::Xrstor => (xsave_area_size(context), XSAVE_AREA_ALIGNMENT, false, None),
        ExitTag::StateSave | ExitTag::StateRestore => {
            let Some(format) = LegacyStateFormat::decode(exit.reserved) else {
                return false;
            };
            (
                format.size() as u64,
                if format == LegacyStateFormat::Fx {
                    16
                } else {
                    1
                },
                tag == ExitTag::StateSave,
                Some(format),
            )
        }
        _ => return false,
    };

    if address & (alignment - 1) != 0 {
        set_fault(
            context,
            exit.rip,
            SynchronousFault::exception(TrapVector::Gp),
        );
        return true;
    }
    let Ok(size) = usize::try_from(size) else {
        set_memory_fault(context, exit.rip, address, write);
        return true;
    };
    let Some(mut buffer) = StateBuffer::new(size) else {
        set_memory_fault(context, exit.rip, address, write);
        return true;
    };
    let staged = if write {
        read_save_area(address, buffer.as_mut())
    } else if legacy.is_none() {
        read_xrstor_area(context, address, buffer.as_mut())
    } else {
        read_restore_area(address, buffer.as_mut())
    };
    if let Err(fault_address) = staged {
        set_memory_fault(context, exit.rip, fault_address, write);
        return true;
    }

    context.runtime.fault = SynchronousFault::default();
    if write {
        if let Err(fault_address) = probe_state_write(address, buffer.as_ref()) {
            set_memory_fault(context, exit.rip, fault_address, true);
            return true;
        }
        let original = context.clone();
        unsafe {
            if let Some(format) = legacy {
                save_legacy_state(context, buffer.address(), format, 16);
            } else {
                if exit.reserved != 0 {
                    cross86_xsavec(context, buffer.address());
                } else {
                    cross86_xsave(context, buffer.address());
                }
            }
        }
        if ntdll::write_memory(address, buffer.as_ref()).is_err() {
            *context = original;
            set_memory_fault(context, exit.rip, address, true);
            return true;
        }
    } else {
        unsafe {
            if let Some(format) = legacy {
                restore_legacy_state(context, buffer.address(), format, 16);
            } else {
                cross86_xrstor(context, buffer.address());
            }
        }
    }

    if context.runtime.fault.is_generated() {
        context.rip = exit.rip;
        context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, exit.rip);
    }
    true
}

fn read_save_area(address: u64, buffer: &mut [u8]) -> Result<(), u64> {
    const PAGE_SIZE: u64 = 4096;
    let end = address
        .checked_add(buffer.len().saturating_sub(1) as u64)
        .ok_or(u64::MAX)?;
    let mut probe = address;
    let mut byte = [0_u8; 1];
    loop {
        ntdll::read_memory(probe, &mut byte).map_err(|_| probe)?;
        ntdll::write_memory(probe, &byte).map_err(|_| probe)?;
        let Some(next) = (probe | (PAGE_SIZE - 1)).checked_add(1) else {
            break;
        };
        if next > end {
            break;
        }
        probe = next;
    }
    ntdll::read_memory(address, buffer).map_err(|_| address)
}

fn read_xrstor_area(context: &GuestContext, address: u64, buffer: &mut [u8]) -> Result<(), u64> {
    const HEADER: usize = 0x200;
    const HEADER_SIZE: usize = 0x40;
    const XMM: usize = 0xa0;
    const XMM_SIZE: usize = 0x100;
    const YMM_HI: usize = 0x240;
    const YMM_HI_SIZE: usize = 0x100;
    let header_address = address.checked_add(HEADER as u64).ok_or(u64::MAX)?;
    let header = buffer
        .get_mut(HEADER..HEADER + HEADER_SIZE)
        .ok_or(header_address)?;
    read_restore_range(header_address, header)?;
    let xstate_bv = u64::from_le_bytes(
        header
            .get(..8)
            .and_then(|bytes| bytes.try_into().ok())
            .ok_or(header_address)?,
    );
    let selection = xrstor_components(context, xstate_bv);

    if selection.restores_x87() {
        let x87 = buffer.get_mut(..XMM).ok_or(address)?;
        read_restore_range(address, x87)?;
    }
    if selection.restores_mxcsr() {
        let mxcsr_address = address.checked_add(0x18).ok_or(u64::MAX)?;
        let mxcsr = buffer.get_mut(0x18..0x1c).ok_or(mxcsr_address)?;
        read_restore_range(mxcsr_address, mxcsr)?;
    }
    if selection.restores_sse() {
        let xmm_address = address.checked_add(XMM as u64).ok_or(u64::MAX)?;
        let xmm = buffer.get_mut(XMM..XMM + XMM_SIZE).ok_or(xmm_address)?;
        read_restore_range(xmm_address, xmm)?;
    }
    if selection.restores_avx() {
        let ymm_hi_address = address.checked_add(YMM_HI as u64).ok_or(u64::MAX)?;
        let ymm_hi = buffer
            .get_mut(YMM_HI..YMM_HI + YMM_HI_SIZE)
            .ok_or(ymm_hi_address)?;
        read_restore_range(ymm_hi_address, ymm_hi)?;
    }
    Ok(())
}

fn read_restore_area(address: u64, buffer: &mut [u8]) -> Result<(), u64> {
    read_restore_range(address, buffer)
}

fn read_restore_range(address: u64, buffer: &mut [u8]) -> Result<(), u64> {
    const PAGE_SIZE: u64 = 4096;
    let end = address
        .checked_add(buffer.len().saturating_sub(1) as u64)
        .ok_or(u64::MAX)?;
    let mut probe = address;
    let mut byte = [0_u8; 1];
    loop {
        ntdll::read_memory(probe, &mut byte).map_err(|_| probe)?;
        let Some(next) = (probe | (PAGE_SIZE - 1)).checked_add(1) else {
            break;
        };
        if next > end {
            break;
        }
        probe = next;
    }
    ntdll::read_memory(address, buffer).map_err(|_| address)
}

fn probe_state_write(address: u64, buffer: &[u8]) -> Result<(), u64> {
    let end = address
        .checked_add(buffer.len().saturating_sub(1) as u64)
        .ok_or(u64::MAX)?;
    ntdll::write_memory(address, &buffer[..1]).map_err(|_| address)?;
    if end != address {
        ntdll::write_memory(end, &buffer[buffer.len() - 1..]).map_err(|_| end)?;
    }
    Ok(())
}

fn set_memory_fault(context: &mut GuestContext, rip: u64, address: u64, write: bool) {
    let error_code = 1 | (u16::from(write) << 1) | (1 << 2);
    context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, rip);
    context.runtime.exit.arg0 = address;
    context.runtime.fault =
        SynchronousFault::with_cause(TrapVector::Pf, ExceptionCause::MemoryProtection, error_code);
    context.rip = rip;
}

fn set_fault(context: &mut GuestContext, rip: u64, fault: SynchronousFault) {
    context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, rip);
    context.runtime.fault = fault;
    context.rip = rip;
}

struct StateBuffer {
    pointer: NonNull<u8>,
    layout: Layout,
}

impl StateBuffer {
    fn new(size: usize) -> Option<Self> {
        let layout = Layout::from_size_align(size.max(1), XSAVE_AREA_ALIGNMENT as usize).ok()?;
        let pointer = NonNull::new(unsafe { alloc(layout) })?;
        Some(Self { pointer, layout })
    }

    fn address(&mut self) -> u64 {
        self.pointer.as_ptr() as u64
    }

    fn as_ref(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.pointer.as_ptr(), self.layout.size()) }
    }

    fn as_mut(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.pointer.as_ptr(), self.layout.size()) }
    }
}

impl Drop for StateBuffer {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.pointer.as_ptr(), self.layout);
        }
    }
}
