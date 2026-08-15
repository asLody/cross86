use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::marker::PhantomData;
use core::mem::size_of;

use crate::abi::{GuestIovec32, GuestIovec64, HostIovec};
use crate::{LinuxProcess, MappingPerms};

use super::buffer::{guest_range_has_perms, host_output_address_for_guest_range};
use super::{
    ERRNO_EFAULT, ERRNO_EINVAL, TASK_SIZE_X64, guest_iov_count_usize, guest_len_usize,
    map_frontend_memory_error, map_memory_error_for_guest, read_guest_pod,
};

pub(super) trait GuestIovec {
    fn base(&self) -> u64;
    fn len(&self) -> u64;
}

impl GuestIovec for GuestIovec32 {
    fn base(&self) -> u64 {
        u64::from(self.iov_base)
    }

    fn len(&self) -> u64 {
        u64::from(self.iov_len)
    }
}

impl GuestIovec for GuestIovec64 {
    fn base(&self) -> u64 {
        self.iov_base
    }

    fn len(&self) -> u64 {
        self.iov_len
    }
}

pub(super) struct GuestInputIovecs<Iov> {
    host_iovecs: Vec<HostIovec>,
    _copied_buffers: Vec<Vec<u8>>,
    _marker: PhantomData<Iov>,
}

impl<Iov: GuestIovec + Copy> GuestInputIovecs<Iov> {
    pub(super) fn new(
        process: &LinuxProcess,
        guest_iov_addr: u64,
        guest_iov_count: u64,
    ) -> Result<Self, i32> {
        let guest_iovecs = read_guest_iovecs::<Iov>(process, guest_iov_addr, guest_iov_count)?;
        let mut copied_buffers = Vec::new();
        let mut host_iovecs = Vec::with_capacity(guest_iovecs.len());

        for guest_iov in guest_iovecs {
            let len = guest_len_usize(guest_iov.len())?;
            if len == 0 {
                ensure_guest_iov_base(guest_iov.base())?;
                host_iovecs.push(HostIovec::default());
                continue;
            }

            if let Some(host_addr) =
                process.host_address_for_guest_range(guest_iov.base(), guest_iov.len())
            {
                host_iovecs.push(HostIovec {
                    iov_base: host_addr as usize as *mut c_void,
                    iov_len: len,
                });
                continue;
            }

            let mut buffer = vec![0_u8; len];
            process
                .read_memory(guest_iov.base(), &mut buffer)
                .map_err(map_frontend_memory_error)?;
            host_iovecs.push(HostIovec {
                iov_base: buffer.as_mut_ptr().cast(),
                iov_len: len,
            });
            copied_buffers.push(buffer);
        }

        Ok(Self {
            host_iovecs,
            _copied_buffers: copied_buffers,
            _marker: PhantomData,
        })
    }

    pub(super) fn as_slice(&self) -> &[HostIovec] {
        &self.host_iovecs
    }

    pub(super) fn as_mut_ptr(&mut self) -> *mut crate::host_abi::iovec {
        self.host_iovecs.as_mut_ptr().cast()
    }

    pub(super) fn len(&self) -> usize {
        self.host_iovecs.len()
    }
}

pub(super) struct GuestOutputIovecs<Iov> {
    guest_iovecs: Vec<Iov>,
    copied_buffers: Vec<Vec<u8>>,
    copied_indices: Vec<Option<usize>>,
    host_iovecs: Vec<HostIovec>,
}

impl<Iov: GuestIovec + Copy> GuestOutputIovecs<Iov> {
    pub(super) fn new(
        process: &LinuxProcess,
        guest_iov_addr: u64,
        guest_iov_count: u64,
    ) -> Result<Self, i32> {
        let guest_iovecs = read_guest_iovecs::<Iov>(process, guest_iov_addr, guest_iov_count)?;
        let mut copied_buffers = Vec::new();
        let mut copied_indices = Vec::with_capacity(guest_iovecs.len());
        let mut host_iovecs = Vec::with_capacity(guest_iovecs.len());

        for guest_iov in &guest_iovecs {
            let len = guest_len_usize(guest_iov.len())?;
            if len == 0 {
                ensure_guest_iov_base(guest_iov.base())?;
                host_iovecs.push(HostIovec::default());
                copied_indices.push(None);
                continue;
            }

            if let Some(host_addr) =
                host_output_address_for_guest_range(process, guest_iov.base(), guest_iov.len())?
            {
                host_iovecs.push(HostIovec {
                    iov_base: host_addr as usize as *mut c_void,
                    iov_len: len,
                });
                copied_indices.push(None);
                continue;
            }

            if !guest_range_has_perms(
                process,
                guest_iov.base(),
                guest_iov.len(),
                MappingPerms::WRITE,
            ) {
                return Err(ERRNO_EFAULT);
            }
            copied_buffers.push(vec![0_u8; len]);
            let copied_index = copied_buffers.len() - 1;
            host_iovecs.push(HostIovec {
                iov_base: copied_buffers[copied_index].as_mut_ptr().cast(),
                iov_len: len,
            });
            copied_indices.push(Some(copied_index));
        }

        Ok(Self {
            guest_iovecs,
            copied_buffers,
            copied_indices,
            host_iovecs,
        })
    }

    pub(super) fn as_mut_slice(&mut self) -> &mut [HostIovec] {
        &mut self.host_iovecs
    }

    pub(super) fn as_mut_ptr(&mut self) -> *mut crate::host_abi::iovec {
        self.host_iovecs.as_mut_ptr().cast()
    }

    pub(super) fn len(&self) -> usize {
        self.host_iovecs.len()
    }

    pub(super) fn commit(&self, process: &LinuxProcess, produced: usize) -> Result<(), i32> {
        if produced == 0 {
            return Ok(());
        }

        let mut remaining = produced;
        for (guest_iov, copied_index) in self.guest_iovecs.iter().zip(self.copied_indices.iter()) {
            if remaining == 0 {
                break;
            }

            let copy_len = guest_len_usize(guest_iov.len())?.min(remaining);
            if let Some(copied_index) = copied_index {
                process
                    .write_memory(
                        guest_iov.base(),
                        &self.copied_buffers[*copied_index][..copy_len],
                    )
                    .map_err(map_memory_error_for_guest)?;
            }
            remaining -= copy_len;
        }

        Ok(())
    }
}

fn ensure_guest_iov_base(guest_addr: u64) -> Result<(), i32> {
    if guest_addr < TASK_SIZE_X64 {
        Ok(())
    } else {
        Err(ERRNO_EFAULT)
    }
}

fn read_guest_iovecs<Iov: Copy>(
    process: &LinuxProcess,
    guest_iov_addr: u64,
    guest_iov_count: u64,
) -> Result<Vec<Iov>, i32> {
    let count = guest_iov_count_usize(guest_iov_count)?;
    let mut iovecs = Vec::with_capacity(count);
    for index in 0..count {
        let offset = (index as u64)
            .checked_mul(size_of::<Iov>() as u64)
            .ok_or(ERRNO_EINVAL)?;
        iovecs.push(read_guest_pod::<Iov>(
            process,
            guest_iov_addr.checked_add(offset).ok_or(ERRNO_EINVAL)?,
        )?);
    }
    Ok(iovecs)
}
