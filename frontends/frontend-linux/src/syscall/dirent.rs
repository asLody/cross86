use alloc::vec::Vec;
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

pub(super) struct Dirent32Conversion {
    pub(super) bytes: Vec<u8>,
    pub(super) consumed_all: bool,
    pub(super) resume_offset: Option<i64>,
    pub(super) overflow_first: bool,
    pub(super) too_small_first: bool,
}

pub(super) fn convert_linux_dirents32(
    host_buf: &[u8],
    guest_cap: usize,
) -> Result<Dirent32Conversion, i32> {
    let mut out = Vec::new();
    let mut src = 0_usize;
    let mut last_delivered_off: Option<i64> = None;

    while src < host_buf.len() {
        let remaining = &host_buf[src..];
        if remaining.len() < HOST_DIRENT64_NAME {
            return Err(ERRNO_EINVAL);
        }

        let host_reclen = read_u16(remaining, HOST_DIRENT64_RECLEN)? as usize;
        if host_reclen < HOST_DIRENT64_NAME || host_reclen > remaining.len() {
            return Err(ERRNO_EINVAL);
        }

        let host_record = &host_buf[src..src + host_reclen];
        let name_area = &host_record[HOST_DIRENT64_NAME..];
        let name_len = name_area
            .iter()
            .position(|byte| *byte == 0)
            .map(|len| len + 1)
            .ok_or(ERRNO_EINVAL)?;
        let guest_reclen = align(GUEST_DIRENT32_NAME + name_len + 1, 4)?;
        if guest_reclen > u16::MAX as usize {
            return Err(ERRNO_EINVAL);
        }

        let ino64 = read_u64(host_record, HOST_DIRENT64_INO)?;
        let Ok(ino) = u32::try_from(ino64) else {
            return Ok(Dirent32Conversion {
                overflow_first: out.is_empty(),
                too_small_first: false,
                consumed_all: false,
                resume_offset: last_delivered_off,
                bytes: out,
            });
        };

        if out.len().checked_add(guest_reclen).ok_or(ERRNO_EINVAL)? > guest_cap {
            return Ok(Dirent32Conversion {
                overflow_first: false,
                too_small_first: out.is_empty(),
                consumed_all: false,
                resume_offset: last_delivered_off,
                bytes: out,
            });
        }

        let off64 = read_u64(host_record, HOST_DIRENT64_OFF)?;
        let off = off64 as u32;
        let d_type = host_record[HOST_DIRENT64_TYPE];
        let dst = out.len();
        out.resize(dst + guest_reclen, 0);
        out[dst..dst + size_of::<u32>()].copy_from_slice(&ino.to_le_bytes());
        out[dst + 4..dst + 8].copy_from_slice(&off.to_le_bytes());
        out[dst + GUEST_DIRENT32_RECLEN..dst + GUEST_DIRENT32_RECLEN + size_of::<u16>()]
            .copy_from_slice(&(guest_reclen as u16).to_le_bytes());
        out[dst + GUEST_DIRENT32_NAME..dst + GUEST_DIRENT32_NAME + name_len]
            .copy_from_slice(&name_area[..name_len]);
        out[dst + guest_reclen - 1] = d_type;

        last_delivered_off = Some(off64 as i64);
        src += host_reclen;
    }

    Ok(Dirent32Conversion {
        bytes: out,
        consumed_all: true,
        resume_offset: last_delivered_off,
        overflow_first: false,
        too_small_first: false,
    })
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

#[cfg(test)]
mod tests {
    use super::*;

    fn push_host_dirent64(buf: &mut Vec<u8>, ino: u64, off: u64, d_type: u8, name: &[u8]) {
        let reclen = align(HOST_DIRENT64_NAME + name.len() + 1, 8).unwrap_or(0);
        let start = buf.len();
        buf.resize(start + reclen, 0);
        buf[start + HOST_DIRENT64_INO..start + HOST_DIRENT64_INO + 8]
            .copy_from_slice(&ino.to_le_bytes());
        buf[start + HOST_DIRENT64_OFF..start + HOST_DIRENT64_OFF + 8]
            .copy_from_slice(&off.to_le_bytes());
        buf[start + HOST_DIRENT64_RECLEN..start + HOST_DIRENT64_RECLEN + 2]
            .copy_from_slice(&(reclen as u16).to_le_bytes());
        buf[start + HOST_DIRENT64_TYPE] = d_type;
        buf[start + HOST_DIRENT64_NAME..start + HOST_DIRENT64_NAME + name.len()]
            .copy_from_slice(name);
    }

    #[test]
    fn dirent32_small_buffer_fits_single_record_and_rewinds() {
        let mut host = Vec::new();
        push_host_dirent64(&mut host, 10, 100, 4, b".");
        push_host_dirent64(&mut host, 20, 200, 4, b"..");
        assert_eq!(host.len(), 48);

        let conv = convert_linux_dirents32(&host, 16)
            .unwrap_or_else(|err| panic!("convert failed: {err}"));
        assert!(!conv.overflow_first);
        assert!(!conv.too_small_first);
        assert!(!conv.consumed_all);
        assert_eq!(conv.bytes.len(), 16);
        assert_eq!(conv.resume_offset, Some(100));
    }

    #[test]
    fn dirent32_rejects_overflowing_inode_first_and_mid_batch() {
        let mut first_overflow = Vec::new();
        push_host_dirent64(&mut first_overflow, 0x1_0000_0001, 50, 8, b"a");
        let conv1 = convert_linux_dirents32(&first_overflow, 64)
            .unwrap_or_else(|err| panic!("convert failed: {err}"));
        assert!(conv1.overflow_first);
        assert!(conv1.bytes.is_empty());

        let mut mid_overflow = Vec::new();
        push_host_dirent64(&mut mid_overflow, 42, 111, 8, b"ok");
        push_host_dirent64(&mut mid_overflow, 0x2_0000_0002, 222, 8, b"big");
        let conv2 = convert_linux_dirents32(&mid_overflow, 64)
            .unwrap_or_else(|err| panic!("convert failed: {err}"));
        assert!(!conv2.overflow_first);
        assert!(!conv2.consumed_all);
        assert_eq!(conv2.resume_offset, Some(111));
        assert!(!conv2.bytes.is_empty());
    }
}
