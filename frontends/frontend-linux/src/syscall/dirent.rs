use core::mem::size_of;

use super::ERRNO_EINVAL;

#[repr(C)]
struct GuestLinuxDirent64 {
    d_ino: u64,
    d_off: u64,
    d_reclen: u16,
    d_name: [u8; 0],
}

#[repr(C)]
struct GuestLinuxDirent32 {
    d_ino: u32,
    d_off: u32,
    d_reclen: u16,
    d_name: [u8; 0],
}

#[repr(C, packed)]
struct HostLinuxDirent64 {
    d_ino: u64,
    d_off: u64,
    d_reclen: u16,
    d_type: u8,
    d_name: [u8; 0],
}

const GUEST_DIRENT64_NAME: usize = core::mem::offset_of!(GuestLinuxDirent64, d_name);
pub(super) const GUEST_DIRENT32_RECLEN: usize = core::mem::offset_of!(GuestLinuxDirent32, d_reclen);
pub(super) const GUEST_DIRENT32_NAME: usize = core::mem::offset_of!(GuestLinuxDirent32, d_name);
const HOST_DIRENT64_INO: usize = core::mem::offset_of!(HostLinuxDirent64, d_ino);
const HOST_DIRENT64_OFF: usize = core::mem::offset_of!(HostLinuxDirent64, d_off);
const HOST_DIRENT64_RECLEN: usize = core::mem::offset_of!(HostLinuxDirent64, d_reclen);
const HOST_DIRENT64_TYPE: usize = core::mem::offset_of!(HostLinuxDirent64, d_type);
const HOST_DIRENT64_NAME: usize = core::mem::offset_of!(HostLinuxDirent64, d_name);

pub(super) fn rewrite_linux_dirents(buffer: &mut [u8]) -> Result<(), i32> {
    let mut offset = 0_usize;
    while offset < buffer.len() {
        let remaining = &mut buffer[offset..];
        if remaining.len() < HOST_DIRENT64_NAME {
            return Err(ERRNO_EINVAL);
        }

        let reclen_bytes: [u8; 2] = remaining
            [HOST_DIRENT64_RECLEN..HOST_DIRENT64_RECLEN + size_of::<u16>()]
            .try_into()
            .map_err(|_| ERRNO_EINVAL)?;
        let reclen = u16::from_le_bytes(reclen_bytes) as usize;
        if reclen < HOST_DIRENT64_NAME || reclen > remaining.len() {
            return Err(ERRNO_EINVAL);
        }

        let d_type = remaining[HOST_DIRENT64_TYPE];
        remaining.copy_within(HOST_DIRENT64_NAME..reclen, GUEST_DIRENT64_NAME);
        remaining[reclen - 1] = d_type;
        offset += reclen;
    }
    Ok(())
}

pub(super) fn rewrite_linux_dirents32(buffer: &mut [u8], count: usize) -> Result<usize, i32> {
    let mut src = 0_usize;
    let mut dst = 0_usize;
    while src < count {
        let remaining = &buffer[src..count];
        if remaining.len() < HOST_DIRENT64_NAME {
            return Err(ERRNO_EINVAL);
        }

        let host_reclen = read_u16(remaining, HOST_DIRENT64_RECLEN)? as usize;
        if host_reclen < HOST_DIRENT64_NAME || host_reclen > remaining.len() {
            return Err(ERRNO_EINVAL);
        }

        let host_record = &buffer[src..src + host_reclen];
        let name_area = &host_record[HOST_DIRENT64_NAME..];
        let name_len = name_area
            .iter()
            .position(|byte| *byte == 0)
            .map(|len| len + 1)
            .ok_or(ERRNO_EINVAL)?;
        let guest_reclen = align(GUEST_DIRENT32_NAME + name_len + 1, 4)?;
        if dst.checked_add(guest_reclen).ok_or(ERRNO_EINVAL)? > buffer.len() {
            return Err(ERRNO_EINVAL);
        }
        if guest_reclen > u16::MAX as usize {
            return Err(ERRNO_EINVAL);
        }

        let ino = read_u64(host_record, HOST_DIRENT64_INO)? as u32;
        let off = read_u64(host_record, HOST_DIRENT64_OFF)? as u32;
        let d_type = host_record[HOST_DIRENT64_TYPE];
        buffer[dst..dst + size_of::<u32>()].copy_from_slice(&ino.to_le_bytes());
        buffer[dst + 4..dst + 8].copy_from_slice(&off.to_le_bytes());
        buffer[dst + GUEST_DIRENT32_RECLEN..dst + GUEST_DIRENT32_RECLEN + size_of::<u16>()]
            .copy_from_slice(&(guest_reclen as u16).to_le_bytes());
        buffer.copy_within(
            src + HOST_DIRENT64_NAME..src + HOST_DIRENT64_NAME + name_len,
            dst + GUEST_DIRENT32_NAME,
        );
        buffer[dst + GUEST_DIRENT32_NAME + name_len..dst + guest_reclen].fill(0);
        buffer[dst + guest_reclen - 1] = d_type;

        src += host_reclen;
        dst += guest_reclen;
    }
    Ok(dst)
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, i32> {
    let bytes: [u8; 2] = bytes
        .get(offset..offset + size_of::<u16>())
        .ok_or(ERRNO_EINVAL)?
        .try_into()
        .map_err(|_| ERRNO_EINVAL)?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, i32> {
    let bytes: [u8; 8] = bytes
        .get(offset..offset + size_of::<u64>())
        .ok_or(ERRNO_EINVAL)?
        .try_into()
        .map_err(|_| ERRNO_EINVAL)?;
    Ok(u64::from_le_bytes(bytes))
}

fn align(value: usize, alignment: usize) -> Result<usize, i32> {
    if !alignment.is_power_of_two() {
        return Err(ERRNO_EINVAL);
    }
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or(ERRNO_EINVAL)
}
