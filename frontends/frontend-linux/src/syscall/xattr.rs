use core::ffi::{CStr, c_void};
use core::ptr;

use super::*;

pub(super) trait XattrSyscalls {
    fn handle_setxattr(
        &self,
        path_addr: u64,
        name_addr: u64,
        value_addr: u64,
        size: u64,
        flags: i32,
    ) -> Result<(), i32>;
    fn handle_lsetxattr(
        &self,
        path_addr: u64,
        name_addr: u64,
        value_addr: u64,
        size: u64,
        flags: i32,
    ) -> Result<(), i32>;
    fn handle_fsetxattr(
        &self,
        fd: i32,
        name_addr: u64,
        value_addr: u64,
        size: u64,
        flags: i32,
    ) -> Result<(), i32>;
    fn handle_getxattr(
        &self,
        path_addr: u64,
        name_addr: u64,
        value_addr: u64,
        size: u64,
    ) -> Result<usize, i32>;
    fn handle_lgetxattr(
        &self,
        path_addr: u64,
        name_addr: u64,
        value_addr: u64,
        size: u64,
    ) -> Result<usize, i32>;
    fn handle_fgetxattr(
        &self,
        fd: i32,
        name_addr: u64,
        value_addr: u64,
        size: u64,
    ) -> Result<usize, i32>;
    fn handle_listxattr(&self, path_addr: u64, list_addr: u64, size: u64) -> Result<usize, i32>;
    fn handle_llistxattr(&self, path_addr: u64, list_addr: u64, size: u64) -> Result<usize, i32>;
    fn handle_flistxattr(&self, fd: i32, list_addr: u64, size: u64) -> Result<usize, i32>;
    fn handle_removexattr(&self, path_addr: u64, name_addr: u64) -> Result<(), i32>;
    fn handle_lremovexattr(&self, path_addr: u64, name_addr: u64) -> Result<(), i32>;
    fn handle_fremovexattr(&self, fd: i32, name_addr: u64) -> Result<(), i32>;
}

impl XattrSyscalls for LinuxSyscallDispatcher {
    fn handle_setxattr(
        &self,
        path_addr: u64,
        name_addr: u64,
        value_addr: u64,
        size: u64,
        flags: i32,
    ) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        self.handle_setxattr_path(
            name_addr,
            value_addr,
            size,
            flags,
            |name, value, size, flags| hostcalls::setxattr(&path, name, value, size, flags),
        )
    }

    fn handle_lsetxattr(
        &self,
        path_addr: u64,
        name_addr: u64,
        value_addr: u64,
        size: u64,
        flags: i32,
    ) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        self.handle_setxattr_path(
            name_addr,
            value_addr,
            size,
            flags,
            |name, value, size, flags| hostcalls::lsetxattr(&path, name, value, size, flags),
        )
    }

    fn handle_fsetxattr(
        &self,
        fd: i32,
        name_addr: u64,
        value_addr: u64,
        size: u64,
        flags: i32,
    ) -> Result<(), i32> {
        self.handle_setxattr_path(
            name_addr,
            value_addr,
            size,
            flags,
            |name, value, size, flags| hostcalls::fsetxattr(fd, name, value, size, flags),
        )
    }

    fn handle_getxattr(
        &self,
        path_addr: u64,
        name_addr: u64,
        value_addr: u64,
        size: u64,
    ) -> Result<usize, i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        self.handle_getxattr_path(name_addr, value_addr, size, |name, value, size| {
            hostcalls::getxattr(&path, name, value, size)
        })
    }

    fn handle_lgetxattr(
        &self,
        path_addr: u64,
        name_addr: u64,
        value_addr: u64,
        size: u64,
    ) -> Result<usize, i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        self.handle_getxattr_path(name_addr, value_addr, size, |name, value, size| {
            hostcalls::lgetxattr(&path, name, value, size)
        })
    }

    fn handle_fgetxattr(
        &self,
        fd: i32,
        name_addr: u64,
        value_addr: u64,
        size: u64,
    ) -> Result<usize, i32> {
        self.handle_getxattr_path(name_addr, value_addr, size, |name, value, size| {
            hostcalls::fgetxattr(fd, name, value, size)
        })
    }

    fn handle_listxattr(&self, path_addr: u64, list_addr: u64, size: u64) -> Result<usize, i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        self.fill_guest_xattr_output(list_addr, size, |list, size| {
            hostcalls::listxattr(&path, list, size)
        })
    }

    fn handle_llistxattr(&self, path_addr: u64, list_addr: u64, size: u64) -> Result<usize, i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        self.fill_guest_xattr_output(list_addr, size, |list, size| {
            hostcalls::llistxattr(&path, list, size)
        })
    }

    fn handle_flistxattr(&self, fd: i32, list_addr: u64, size: u64) -> Result<usize, i32> {
        self.fill_guest_xattr_output(list_addr, size, |list, size| {
            hostcalls::flistxattr(fd, list, size)
        })
    }

    fn handle_removexattr(&self, path_addr: u64, name_addr: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let name = guest_xattr_name_cstring(&self.process, name_addr)?;
        hostcalls::removexattr(&path, &name)
    }

    fn handle_lremovexattr(&self, path_addr: u64, name_addr: u64) -> Result<(), i32> {
        let path = guest_path_cstring(&self.process, path_addr)?;
        let name = guest_xattr_name_cstring(&self.process, name_addr)?;
        hostcalls::lremovexattr(&path, &name)
    }

    fn handle_fremovexattr(&self, fd: i32, name_addr: u64) -> Result<(), i32> {
        let name = guest_xattr_name_cstring(&self.process, name_addr)?;
        hostcalls::fremovexattr(fd, &name)
    }
}

impl LinuxSyscallDispatcher {
    fn handle_setxattr_path<F>(
        &self,
        name_addr: u64,
        value_addr: u64,
        size: u64,
        flags: i32,
        set: F,
    ) -> Result<(), i32>
    where
        F: FnOnce(&CStr, *const c_void, usize, i32) -> Result<(), i32>,
    {
        let name = guest_xattr_name_cstring(&self.process, name_addr)?;
        self.with_guest_input_buffer(value_addr, size, |value| {
            set(&name, value.as_ptr().cast(), value.len(), flags)
        })
    }

    fn handle_getxattr_path<F>(
        &self,
        name_addr: u64,
        value_addr: u64,
        size: u64,
        get: F,
    ) -> Result<usize, i32>
    where
        F: FnOnce(&CStr, *mut c_void, usize) -> Result<usize, i32>,
    {
        let name = guest_xattr_name_cstring(&self.process, name_addr)?;
        self.fill_guest_xattr_output(value_addr, size, |value, size| get(&name, value, size))
    }

    fn fill_guest_xattr_output<F>(
        &self,
        guest_addr: u64,
        guest_len: u64,
        fill: F,
    ) -> Result<usize, i32>
    where
        F: FnOnce(*mut c_void, usize) -> Result<usize, i32>,
    {
        let len = guest_len_usize(guest_len)?;
        if len == 0 {
            return fill(ptr::null_mut(), 0);
        }

        if let Some(host_addr) =
            host_output_address_for_guest_range(&self.process, guest_addr, guest_len)?
        {
            return fill(host_addr as *mut c_void, len);
        }

        self.ensure_guest_output_range(guest_addr, guest_len)?;
        let mut buffer = vec![0_u8; len];
        let count = fill(buffer.as_mut_ptr().cast(), len)?;
        let copy_len = count.min(len);
        self.process
            .write_memory(guest_addr, &buffer[..copy_len])
            .map_err(map_memory_error_for_guest)?;
        Ok(count)
    }
}

fn guest_xattr_name_cstring(process: &LinuxProcess, guest_addr: u64) -> Result<CString, i32> {
    CString::new(read_guest_c_string(process, guest_addr)?).map_err(|_| ERRNO_EINVAL)
}
