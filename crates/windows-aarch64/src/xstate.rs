use runtime::context::GuestContext;
use runtime::execution::{ExitRecord, ExitTag, LegacyStateFormat};
use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};
use runtime::frontend::GuestMode;
use runtime::helpers::{
    XSAVE_AREA_ALIGNMENT, XSAVE_HEADER_SIZE, XSAVE_XSTATE_BV_OFFSET, legacy_state_written_ranges,
    restore_extended_state, restore_legacy_state, save_extended_state, save_legacy_state,
    xrstor_read_ranges, xsave_read_ranges, xsave_written_ranges_in_mode,
};

#[repr(align(64))]
struct StateBuffer([u8; 0x340]);

pub fn execute(
    context: &mut GuestContext,
    exit: ExitRecord,
    mode: GuestMode,
    mut read: impl FnMut(u64, &mut [u8]) -> Result<(), i32>,
    mut write: impl FnMut(u64, &[u8]) -> Result<(), i32>,
) -> bool {
    let (store, legacy) = match exit.exit_tag() {
        Some(ExitTag::Xsave) => (true, None),
        Some(ExitTag::Xrstor) => (false, None),
        Some(ExitTag::StateSave | ExitTag::StateRestore) => {
            let Some(format) = LegacyStateFormat::decode(exit.reserved) else {
                return false;
            };
            (exit.exit_tag() == Some(ExitTag::StateSave), Some(format))
        }
        _ => return false,
    };
    let address = exit.arg1;
    let alignment = match legacy {
        None => XSAVE_AREA_ALIGNMENT,
        Some(LegacyStateFormat::Fx) => 16,
        Some(_) => 1,
    };
    if address & (alignment - 1) != 0 {
        set_fault(
            context,
            exit.rip,
            SynchronousFault::exception(TrapVector::Gp),
        );
        return true;
    }

    let mut buffer = StateBuffer([0; 0x340]);
    let host_address = buffer.0.as_mut_ptr() as u64;
    let xmm_count = if mode == GuestMode::X86 { 8 } else { 16 };
    let compact = legacy.is_none() && exit.reserved != 0;
    context.runtime.fault = SynchronousFault::default();

    if store {
        if legacy.is_none()
            && let Err(at) = for_each_range(
                address,
                xsave_read_ranges(compact).as_slice(),
                |at, start, end| read(at, &mut buffer.0[start..end]),
            )
        {
            memory_fault(context, exit.rip, at, false);
            return true;
        }
        let ranges = legacy.map_or_else(
            || xsave_written_ranges_in_mode(context, compact, mode),
            |format| legacy_state_written_ranges(format, xmm_count),
        );
        let original = legacy
            .filter(|&format| format != LegacyStateFormat::Fx)
            .map(|_| context.guest.clone());
        unsafe {
            if let Some(format) = legacy {
                save_legacy_state(context, host_address, format, xmm_count);
            } else {
                save_extended_state(context, host_address, compact, mode);
            }
        }
        if !context.runtime.fault.is_generated()
            && let Err(at) = for_each_range(address, ranges.as_slice(), |at, start, end| {
                write(at, &buffer.0[start..end])
            })
        {
            if let Some(original) = original {
                context.guest = original;
            }
            memory_fault(context, exit.rip, at, true);
            return true;
        }
    } else {
        let ranges = if let Some(format) = legacy {
            legacy_state_written_ranges(format, xmm_count)
        } else {
            let start = XSAVE_XSTATE_BV_OFFSET;
            let end = start + XSAVE_HEADER_SIZE;
            let standard_header_end = start + 24;
            if let Err(at) = for_each_range(
                address,
                &[(start, standard_header_end)],
                |at, start, end| read(at, &mut buffer.0[start..end]),
            ) {
                memory_fault(context, exit.rip, at, false);
                return true;
            }
            if buffer.0[start + 15] & 0x80 != 0
                && let Err(at) =
                    for_each_range(address, &[(standard_header_end, end)], |at, start, end| {
                        read(at, &mut buffer.0[start..end])
                    })
            {
                memory_fault(context, exit.rip, at, false);
                return true;
            }
            let header = buffer.0[start..end]
                .try_into()
                .unwrap_or_else(|_| unreachable!());
            let Some(ranges) = xrstor_read_ranges(context, header, mode) else {
                set_fault(
                    context,
                    exit.rip,
                    SynchronousFault::exception(TrapVector::Gp),
                );
                return true;
            };
            ranges
        };
        if let Err(at) = for_each_range(address, ranges.as_slice(), |at, start, end| {
            read(at, &mut buffer.0[start..end])
        }) {
            memory_fault(context, exit.rip, at, false);
            return true;
        }
        unsafe {
            if let Some(format) = legacy {
                restore_legacy_state(context, host_address, format, xmm_count);
            } else {
                restore_extended_state(context, host_address, mode);
            }
        }
    }
    if context.runtime.fault.is_generated() {
        context.rip = exit.rip;
        context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, exit.rip);
    }
    true
}

fn for_each_range(
    address: u64,
    ranges: &[(usize, usize)],
    mut access: impl FnMut(u64, usize, usize) -> Result<(), i32>,
) -> Result<(), u64> {
    const PAGE_BYTES: usize = 4096;
    for &(mut start, end) in ranges {
        while start < end {
            let at = address.checked_add(start as u64).ok_or(u64::MAX)?;
            let count = (end - start).min(PAGE_BYTES - (at as usize % PAGE_BYTES));
            access(at, start, start + count).map_err(|_| at)?;
            start += count;
        }
    }
    Ok(())
}

fn memory_fault(context: &mut GuestContext, rip: u64, address: u64, write: bool) {
    let error_code = 1 | (u16::from(write) << 1) | (1 << 2);
    set_fault(
        context,
        rip,
        SynchronousFault::with_cause(TrapVector::Pf, ExceptionCause::MemoryProtection, error_code),
    );
    context.runtime.exit.arg0 = address;
}

fn set_fault(context: &mut GuestContext, rip: u64, fault: SynchronousFault) {
    context.runtime.exit = ExitRecord::with_tag_rip(ExitTag::Trap, rip);
    context.runtime.fault = fault;
    context.rip = rip;
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::RefCell;

    #[test]
    fn x86_xsave_preserves_high_vector_slots() {
        let mut context = GuestContext::default();
        context.backend.xcr0 = 7;
        context.gpr[0] = 6;
        context.xmm[0] = [0x27; 16];
        let base = 0x1000;
        let mut exit = ExitRecord::with_tag_rip(ExitTag::Xsave, 0x2000);
        exit.arg1 = base;
        let area = RefCell::new([0xa5; 0x340]);
        assert!(execute(
            &mut context,
            exit,
            GuestMode::X86,
            |address, bytes| {
                let start = (address - base) as usize;
                bytes.copy_from_slice(&area.borrow()[start..start + bytes.len()]);
                Ok(())
            },
            |address, bytes| {
                let start = (address - base) as usize;
                area.borrow_mut()[start..start + bytes.len()].copy_from_slice(bytes);
                Ok(())
            },
        ));
        let area = area.into_inner();
        assert!(!context.runtime.fault.is_generated());
        assert_eq!(&area[0xa0..0xb0], &[0x27; 16]);
        assert_eq!(&area[0x120..0x1a0], &[0xa5; 128]);
        assert_eq!(&area[0x2c0..0x340], &[0xa5; 128]);
    }

    #[test]
    fn compact_init_save_writes_only_the_two_header_fields() {
        let mut context = GuestContext::default();
        context.backend.xcr0 = 7;
        context.gpr[0] = 4;
        let base = 0x1dc0;
        let mut exit = ExitRecord::with_tag_rip(ExitTag::Xsave, 0x3000);
        exit.arg1 = base;
        exit.reserved = 1;
        let mut writes = 0;
        assert!(execute(
            &mut context,
            exit,
            GuestMode::X86_64,
            |_, _| panic!("compact save does not read the previous state"),
            |address, bytes| {
                writes += 1;
                assert_eq!(address, base + 0x200);
                assert_eq!(bytes.len(), 16);
                Ok(())
            },
        ));
        assert_eq!(writes, 1);
        assert!(!context.runtime.fault.is_generated());
    }
}
