#![allow(missing_docs)]

use core::ffi::{c_char, c_int, c_ulong, c_void};
use core::mem::size_of;

const AUXV_PATH: &[u8] = b"/proc/self/auxv\0";
const AUXV_ENTRY_LEN: usize = size_of::<usize>() * 2;
const WORD_BYTES: usize = size_of::<usize>();

#[unsafe(no_mangle)]
pub static __stack_chk_guard: usize = 0x9e37_79b9_7f4a_7c15usize;

unsafe extern "C" {
    fn memcpy(dest: *mut c_void, src: *const c_void, count: usize) -> *mut c_void;
}

/// Derived from musl `src/string/memmove.c`.
/// Copyright (c) 2005-2020 Rich Felker, et al.
/// SPDX-License-Identifier: MIT
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memmove(
    dest: *mut c_void,
    src: *const c_void,
    mut count: usize,
) -> *mut c_void {
    let mut dest_ptr = dest.cast::<u8>();
    let mut src_ptr = src.cast::<u8>();

    if core::ptr::eq(dest_ptr.cast_const(), src_ptr) {
        return dest;
    }
    if (src_ptr as usize)
        .wrapping_sub(dest_ptr as usize)
        .wrapping_sub(count)
        <= 0_usize.wrapping_sub(2_usize.wrapping_mul(count))
    {
        return unsafe { memcpy(dest, src, count) };
    }

    if (dest_ptr as usize) < (src_ptr as usize) {
        if same_word_alignment(dest_ptr.cast_const(), src_ptr) {
            while (dest_ptr as usize) % WORD_BYTES != 0 {
                if count == 0 {
                    return dest;
                }
                unsafe {
                    dest_ptr.write(src_ptr.read());
                    dest_ptr = dest_ptr.add(1);
                    src_ptr = src_ptr.add(1);
                }
                count -= 1;
            }
            while count >= WORD_BYTES {
                unsafe {
                    dest_ptr
                        .cast::<usize>()
                        .write(src_ptr.cast::<usize>().read());
                    dest_ptr = dest_ptr.add(WORD_BYTES);
                    src_ptr = src_ptr.add(WORD_BYTES);
                }
                count -= WORD_BYTES;
            }
        }
        while count != 0 {
            unsafe {
                dest_ptr.write(src_ptr.read());
                dest_ptr = dest_ptr.add(1);
                src_ptr = src_ptr.add(1);
            }
            count -= 1;
        }
    } else {
        if same_word_alignment(dest_ptr.cast_const(), src_ptr) {
            while (unsafe { dest_ptr.add(count) } as usize) % WORD_BYTES != 0 {
                if count == 0 {
                    return dest;
                }
                count -= 1;
                unsafe {
                    dest_ptr.add(count).write(src_ptr.add(count).read());
                }
            }
            while count >= WORD_BYTES {
                count -= WORD_BYTES;
                unsafe {
                    dest_ptr
                        .add(count)
                        .cast::<usize>()
                        .write(src_ptr.add(count).cast::<usize>().read());
                }
            }
        }
        while count != 0 {
            count -= 1;
            unsafe {
                dest_ptr.add(count).write(src_ptr.add(count).read());
            }
        }
    }
    dest
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcmp(lhs: *const c_void, rhs: *const c_void, count: usize) -> c_int {
    let mut index = 0;
    while index < count {
        let left = unsafe { lhs.cast::<u8>().add(index).read() };
        let right = unsafe { rhs.cast::<u8>().add(index).read() };
        if left != right {
            return c_int::from(left) - c_int::from(right);
        }
        index += 1;
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bcmp(lhs: *const c_void, rhs: *const c_void, count: usize) -> c_int {
    unsafe { memcmp(lhs, rhs, count) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn strlen(input: *const c_char) -> usize {
    let mut len = 0;
    while unsafe { input.add(len).read() } != 0 {
        len += 1;
    }
    len
}

#[unsafe(no_mangle)]
pub extern "C" fn getauxval(kind: c_ulong) -> c_ulong {
    auxv_value(kind as usize).unwrap_or(0) as c_ulong
}

#[unsafe(no_mangle)]
pub extern "C" fn rust_eh_personality() {}

#[unsafe(no_mangle)]
pub extern "C" fn _Unwind_Resume(_exception: *mut c_void) -> ! {
    crate::terminate(134)
}

#[unsafe(no_mangle)]
pub extern "C" fn __stack_chk_fail() -> ! {
    crate::terminate(127)
}

#[inline]
fn same_word_alignment(lhs: *const u8, rhs: *const u8) -> bool {
    (lhs as usize) % WORD_BYTES == (rhs as usize) % WORD_BYTES
}

fn auxv_value(key: usize) -> Option<usize> {
    let fd = open_auxv()?;
    let mut entry = [0_u8; AUXV_ENTRY_LEN];

    loop {
        let present = read_exact_or_eof(fd, &mut entry).ok()?;
        if !present {
            break;
        }

        let entry_key = usize::from_ne_bytes(entry[..size_of::<usize>()].try_into().ok()?);
        let entry_value = usize::from_ne_bytes(entry[size_of::<usize>()..].try_into().ok()?);
        if entry_key == 0 {
            break;
        }
        if entry_key == key {
            close_quietly(fd);
            return Some(entry_value);
        }
    }

    close_quietly(fd);
    None
}

fn open_auxv() -> Option<i32> {
    unsafe {
        rawsys_linux::syscall!(
            rawsys_linux::Sysno::openat,
            crate::AT_FDCWD,
            AUXV_PATH.as_ptr(),
            crate::O_RDONLY | crate::O_CLOEXEC,
            0_u32
        )
    }
    .ok()
    .map(|fd| fd as i32)
}

fn read_exact_or_eof(fd: i32, buf: &mut [u8]) -> Result<bool, ()> {
    let mut offset = 0;
    while offset < buf.len() {
        let read = unsafe {
            rawsys_linux::syscall!(
                rawsys_linux::Sysno::read,
                fd,
                buf[offset..].as_mut_ptr(),
                buf.len() - offset
            )
        };

        match read {
            Ok(0) if offset == 0 => return Ok(false),
            Ok(0) => return Err(()),
            Ok(count) => offset += count as usize,
            Err(err) if err.into_raw() == crate::EINTR => {}
            Err(_) => return Err(()),
        }
    }
    Ok(true)
}

fn close_quietly(fd: i32) {
    let _ = unsafe { rawsys_linux::syscall!(rawsys_linux::Sysno::close, fd) };
}
