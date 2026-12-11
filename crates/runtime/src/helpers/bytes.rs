#[inline]
pub(super) unsafe fn read_u16(ptr: *const u8) -> u16 {
    let lo = unsafe { *ptr } as u16;
    let hi = unsafe { *ptr.add(1) } as u16;
    lo | (hi << 8)
}

#[inline]
pub(super) unsafe fn read_u32(ptr: *const u8) -> u32 {
    let mut bytes = [0_u8; 4];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = unsafe { *ptr.add(index) };
    }
    u32::from_le_bytes(bytes)
}

#[inline]
pub(super) unsafe fn read_u64(ptr: *const u8) -> u64 {
    let mut bytes = [0_u8; 8];
    for (index, byte) in bytes.iter_mut().enumerate() {
        *byte = unsafe { *ptr.add(index) };
    }
    u64::from_le_bytes(bytes)
}

#[inline]
pub(super) unsafe fn write_u16(ptr: *mut u8, value: u16) {
    unsafe { *ptr = value as u8 };
    unsafe { *ptr.add(1) = (value >> 8) as u8 };
}

#[inline]
pub(super) unsafe fn write_u32(ptr: *mut u8, value: u32) {
    for (index, byte) in value.to_le_bytes().into_iter().enumerate() {
        unsafe { *ptr.add(index) = byte };
    }
}

#[inline]
pub(super) unsafe fn write_u64(ptr: *mut u8, value: u64) {
    for (index, byte) in value.to_le_bytes().into_iter().enumerate() {
        unsafe { *ptr.add(index) = byte };
    }
}
