use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::ptr;

use crate::{LinuxProcess, MappingPerms};

use super::{ERRNO_EFAULT, guest_len_usize, map_frontend_memory_error, map_memory_error_for_guest};

pub(super) enum GuestOutputBuffer {
    Empty,
    Direct { ptr: *mut u8, len: usize },
    Copied { guest_addr: u64, buffer: Vec<u8> },
}

pub(super) enum GuestPselectFdSet {
    Empty,
    Direct { ptr: *mut u8 },
    Copied { guest_addr: u64, buffer: Vec<u8> },
}

pub(super) fn guest_range_has_perms(
    process: &LinuxProcess,
    guest_addr: u64,
    guest_len: u64,
    required: MappingPerms,
) -> bool {
    process.range_has_perms(guest_addr, guest_len, required)
}

pub(super) fn host_output_address_for_guest_range(
    process: &LinuxProcess,
    guest_addr: u64,
    guest_len: u64,
) -> Result<Option<u64>, i32> {
    if guest_len == 0 {
        return Ok(None);
    }
    match process.writable_host_address_for_guest_range(guest_addr, guest_len) {
        Some(host_addr) => Ok(Some(host_addr)),
        None => {
            if process.range_has_perms(guest_addr, guest_len, MappingPerms::WRITE) {
                Ok(None)
            } else {
                Err(ERRNO_EFAULT)
            }
        }
    }
}

impl GuestOutputBuffer {
    pub(super) fn new(
        process: &LinuxProcess,
        guest_addr: u64,
        guest_len: u64,
    ) -> Result<Self, i32> {
        let len = guest_len_usize(guest_len)?;
        if len == 0 || guest_addr == 0 {
            return Ok(Self::Empty);
        }

        if let Some(host_addr) =
            host_output_address_for_guest_range(process, guest_addr, guest_len)?
        {
            return Ok(Self::Direct {
                ptr: host_addr as *mut u8,
                len,
            });
        }

        if !guest_range_has_perms(process, guest_addr, guest_len, MappingPerms::WRITE) {
            return Err(ERRNO_EFAULT);
        }
        Ok(Self::Copied {
            guest_addr,
            buffer: vec![0_u8; len],
        })
    }

    pub(super) fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::Empty => ptr::null_mut(),
            Self::Direct { ptr, .. } => ptr.cast(),
            Self::Copied { buffer, .. } => buffer.as_mut_ptr().cast(),
        }
    }

    pub(super) fn as_slice(&self, written_len: usize) -> &[u8] {
        match self {
            Self::Empty => &[],
            Self::Direct { ptr, len } => {
                let slice_len = written_len.min(*len);
                unsafe { core::slice::from_raw_parts(ptr.cast_const(), slice_len) }
            }
            Self::Copied { buffer, .. } => &buffer[..buffer.len().min(written_len)],
        }
    }

    pub(super) fn commit(&self, process: &LinuxProcess, written_len: usize) -> Result<(), i32> {
        match self {
            Self::Empty | Self::Direct { .. } => Ok(()),
            Self::Copied { guest_addr, buffer } => process
                .write_memory(*guest_addr, &buffer[..buffer.len().min(written_len)])
                .map_err(map_memory_error_for_guest),
        }
    }
}

impl GuestPselectFdSet {
    pub(super) fn new(
        process: &LinuxProcess,
        guest_addr: u64,
        guest_len: u64,
    ) -> Result<Self, i32> {
        let len = guest_len_usize(guest_len)?;
        if len == 0 || guest_addr == 0 {
            return Ok(Self::Empty);
        }

        if guest_range_has_perms(
            process,
            guest_addr,
            guest_len,
            MappingPerms::READ | MappingPerms::WRITE,
        ) && let Some(host_addr) = process.host_address_for_guest_range(guest_addr, guest_len)
        {
            return Ok(Self::Direct {
                ptr: host_addr as *mut u8,
            });
        }

        let mut buffer = vec![0_u8; len];
        process
            .read_memory(guest_addr, &mut buffer)
            .map_err(map_frontend_memory_error)?;
        Ok(Self::Copied { guest_addr, buffer })
    }

    pub(super) fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::Empty => ptr::null_mut(),
            Self::Direct { ptr } => ptr.cast(),
            Self::Copied { buffer, .. } => buffer.as_mut_ptr().cast(),
        }
    }

    pub(super) fn commit(&self, process: &LinuxProcess) -> Result<(), i32> {
        match self {
            Self::Empty | Self::Direct { .. } => Ok(()),
            Self::Copied { guest_addr, buffer } => process
                .write_memory(*guest_addr, buffer)
                .map_err(map_memory_error_for_guest),
        }
    }
}
