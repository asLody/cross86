use core::mem::{MaybeUninit, size_of};
use core::slice;

use runtime::context::GuestContext;

use crate::abi;
use crate::thread::SegmentBaseRegister;
use crate::{LinuxProcess, LinuxThread};

const TLS_MIN_ENTRY: u32 = 12;
const TLS_MAX_ENTRY: u32 = 14;
const USER_DESC_ENTRY_AUTO: u32 = u32::MAX;
const ERRNO_ESRCH: i32 = 3;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct UserDesc {
    pub entry_number: u32,
    pub base_addr: u32,
    pub limit: u32,
    pub flags: u32,
}

impl UserDesc {
    pub(crate) const SEG_32BIT: u32 = 1 << 0;
    const CONTENTS_SHIFT: u32 = 1;
    const CONTENTS_MASK: u32 = 0x3 << Self::CONTENTS_SHIFT;
    const READ_EXEC_ONLY: u32 = 1 << 3;
    pub(crate) const LIMIT_IN_PAGES: u32 = 1 << 4;
    const SEG_NOT_PRESENT: u32 = 1 << 5;
    pub(crate) const USEABLE: u32 = 1 << 6;
    const CONTENTS_CONFORMING: u32 = 3;

    #[must_use]
    pub(crate) const fn selector(self) -> u16 {
        ((self.entry_number << 3) | 0x3) as u16
    }

    #[must_use]
    const fn is_auto(self) -> bool {
        self.entry_number == USER_DESC_ENTRY_AUTO
    }

    #[must_use]
    const fn contents(self) -> u32 {
        (self.flags & Self::CONTENTS_MASK) >> Self::CONTENTS_SHIFT
    }

    #[must_use]
    const fn flag_bit(self, mask: u32) -> u64 {
        ((self.flags & mask) != 0) as u64
    }

    #[must_use]
    const fn is_empty(self, legacy: bool) -> bool {
        if legacy && self.base_addr == 0 && self.limit == 0 {
            return true;
        }

        self.base_addr == 0
            && self.limit == 0
            && self.contents() == 0
            && (self.flags & Self::READ_EXEC_ONLY) != 0
            && (self.flags & Self::LIMIT_IN_PAGES) == 0
            && (self.flags & Self::SEG_NOT_PRESENT) != 0
            && (self.flags & Self::USEABLE) == 0
    }

    pub(crate) fn to_descriptor(self, legacy: bool) -> Result<u64, i32> {
        if self.contents() == Self::CONTENTS_CONFORMING
            && (legacy || (self.flags & Self::SEG_NOT_PRESENT) == 0)
        {
            return Err(abi::EINVAL);
        }
        if self.is_empty(legacy) {
            return Ok(0);
        }
        if (self.flags & Self::SEG_32BIT) == 0 {
            return Err(abi::EINVAL);
        }

        let base = u64::from(self.base_addr);
        let limit = u64::from(self.limit) & 0x000f_ffff;
        let readable = (self.flag_bit(Self::READ_EXEC_ONLY) ^ 1) << 1;
        let type_bits = readable | (u64::from(self.contents()) << 2) | 1;
        let present = self.flag_bit(Self::SEG_NOT_PRESENT) ^ 1;
        let available = if legacy {
            0
        } else {
            self.flag_bit(Self::USEABLE)
        };

        Ok((limit & 0xffff)
            | ((base & 0xffff) << 16)
            | (((base >> 16) & 0xff) << 32)
            | (type_bits << 40)
            | (1_u64 << 44)
            | (3_u64 << 45)
            | (present << 47)
            | (((limit >> 16) & 0xf) << 48)
            | (available << 52)
            | (self.flag_bit(Self::SEG_32BIT) << 54)
            | (self.flag_bit(Self::LIMIT_IN_PAGES) << 55)
            | (((base >> 24) & 0xff) << 56))
    }
}

pub(crate) fn set_thread_area(
    process: &LinuxProcess,
    thread: &mut LinuxThread,
    guest: &mut GuestContext,
    desc_addr: u64,
) -> Result<(), i32> {
    let mut desc = read_user_desc(process, desc_addr)?;
    if desc.is_auto() {
        desc.entry_number = find_free_entry(thread).ok_or(ERRNO_ESRCH)?;
        write_user_desc(process, desc_addr, desc)?;
    }
    apply_user_desc(thread, guest, desc)
}

pub(crate) fn read_user_desc(process: &LinuxProcess, desc_addr: u64) -> Result<UserDesc, i32> {
    let mut value = MaybeUninit::<UserDesc>::uninit();
    let buffer = unsafe {
        // SAFETY: `value` is a stack POD object and the byte slice covers it exactly.
        slice::from_raw_parts_mut(value.as_mut_ptr().cast::<u8>(), size_of::<UserDesc>())
    };
    process
        .read_memory(desc_addr, buffer)
        .map_err(|_| abi::EFAULT)?;
    unsafe {
        // SAFETY: the guest copy initialized every byte of `UserDesc`.
        Ok(value.assume_init())
    }
}

pub(crate) const fn is_valid_entry_number(entry_number: u32) -> bool {
    entry_number >= TLS_MIN_ENTRY && entry_number <= TLS_MAX_ENTRY
}

pub(crate) fn apply_user_desc(
    thread: &mut LinuxThread,
    _guest: &mut GuestContext,
    desc: UserDesc,
) -> Result<(), i32> {
    if !is_valid_entry_number(desc.entry_number) {
        return Err(abi::EINVAL);
    }

    let selector = desc.selector();
    let descriptor = desc.to_descriptor(false)?;
    if descriptor == 0 {
        thread.clear_segment_selector_base(SegmentBaseRegister::Fs, selector);
        thread.clear_segment_selector_base(SegmentBaseRegister::Gs, selector);
        thread.clear_gdt_entry(desc.entry_number as usize);
        return Ok(());
    }

    let base = u64::from(desc.base_addr);
    thread.set_segment_selector_base(SegmentBaseRegister::Fs, selector, base);
    thread.set_segment_selector_base(SegmentBaseRegister::Gs, selector, base);
    thread.write_gdt_entry(desc.entry_number as usize, descriptor);
    Ok(())
}

pub(crate) fn write_user_desc(
    process: &LinuxProcess,
    desc_addr: u64,
    desc: UserDesc,
) -> Result<(), i32> {
    let bytes = unsafe {
        // SAFETY: `desc` is a POD value whose exact byte representation is copied to guest memory.
        slice::from_raw_parts(
            (&desc as *const UserDesc).cast::<u8>(),
            size_of::<UserDesc>(),
        )
    };
    process
        .write_memory(desc_addr, bytes)
        .map_err(|_| abi::EFAULT)
}

fn find_free_entry(thread: &LinuxThread) -> Option<u32> {
    (TLS_MIN_ENTRY..=TLS_MAX_ENTRY).find(|entry| {
        let selector = ((*entry << 3) | 0x3) as u16;
        thread
            .segment_selector_base(SegmentBaseRegister::Fs, selector)
            .is_none()
            && thread
                .segment_selector_base(SegmentBaseRegister::Gs, selector)
                .is_none()
    })
}
