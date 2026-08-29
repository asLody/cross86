use std::io;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_ALREADY_EXISTS, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
    PAGE_EXECUTE_READWRITE, UnmapViewOfFile,
};

use crate::{Digest, PROTOCOL_VERSION, SHARED_IMAGE_BYTES, SharedImage};

static SECTION_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
pub(crate) struct WindowsArchiveSection {
    handle: HANDLE,
    name: Vec<u8>,
}

unsafe impl Send for WindowsArchiveSection {}
unsafe impl Sync for WindowsArchiveSection {}

impl WindowsArchiveSection {
    pub(crate) fn create(digest: Digest, bytes: &[u8]) -> io::Result<Self> {
        if bytes.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "archive section is empty",
            ));
        }
        let sequence = SECTION_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "cross86-cache-{}-{}-{sequence}-{}",
            PROTOCOL_VERSION,
            std::process::id(),
            digest_text(digest),
        )
        .into_bytes();
        let mut win32_name = "Local\\".encode_utf16().collect::<Vec<_>>();
        win32_name.extend(name.iter().copied().map(u16::from));
        win32_name.push(0);
        let size = bytes.len() as u64;
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_EXECUTE_READWRITE,
                (size >> 32) as u32,
                size as u32,
                win32_name.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            unsafe {
                CloseHandle(handle);
            }
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "archive section name collision",
            ));
        }
        let view = unsafe {
            MapViewOfFile(handle, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, bytes.len()).Value
        };
        if view.is_null() {
            let error = io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(error);
        }
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), view.cast(), bytes.len());
        }
        std::sync::atomic::fence(Ordering::Release);
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view });
        }
        Ok(Self { handle, name })
    }

    pub(crate) fn create_shared(
        namespace: Digest,
        image: Digest,
        binding: Digest,
        generation: u32,
    ) -> io::Result<Self> {
        let mut seed = [0; Digest::LEN * 3 + size_of::<u32>()];
        seed[..Digest::LEN].copy_from_slice(namespace.as_bytes());
        seed[Digest::LEN..Digest::LEN * 2].copy_from_slice(image.as_bytes());
        seed[Digest::LEN * 2..Digest::LEN * 3].copy_from_slice(binding.as_bytes());
        seed[Digest::LEN * 3..].copy_from_slice(&generation.to_le_bytes());
        let digest = Digest::hash(&seed);
        let sequence = SECTION_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "cross86-cache-{}-{}-{sequence}-{}",
            PROTOCOL_VERSION,
            std::process::id(),
            digest_text(digest),
        )
        .into_bytes();
        let mut win32_name = "Local\\".encode_utf16().collect::<Vec<_>>();
        win32_name.extend(name.iter().copied().map(u16::from));
        win32_name.push(0);
        let size = SHARED_IMAGE_BYTES as u64;
        let handle = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_EXECUTE_READWRITE,
                (size >> 32) as u32,
                size as u32,
                win32_name.as_ptr(),
            )
        };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            unsafe {
                CloseHandle(handle);
            }
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "shared section name collision",
            ));
        }
        let view = unsafe {
            MapViewOfFile(
                handle,
                FILE_MAP_READ | FILE_MAP_WRITE,
                0,
                0,
                SHARED_IMAGE_BYTES,
            )
            .Value
        };
        if view.is_null() {
            let error = io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(error);
        }
        let bytes = unsafe { core::slice::from_raw_parts_mut(view.cast(), SHARED_IMAGE_BYTES) };
        let initialized = SharedImage::initialize(bytes, namespace, image, binding, generation);
        std::sync::atomic::fence(Ordering::Release);
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view });
        }
        if initialized.is_err() {
            unsafe {
                CloseHandle(handle);
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "shared section initialization failed",
            ));
        }
        Ok(Self { handle, name })
    }

    pub(crate) fn name(&self) -> &[u8] {
        &self.name
    }
}

impl Drop for WindowsArchiveSection {
    fn drop(&mut self) {
        unsafe {
            CloseHandle(self.handle);
        }
    }
}

fn digest_text(digest: Digest) -> String {
    String::from_utf8(digest.to_hex().to_vec()).unwrap_or_else(|_| unreachable!("hex is ASCII"))
}
