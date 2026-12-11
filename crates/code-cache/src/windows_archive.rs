use std::fs::{self, File, OpenOptions};
use std::io;
use std::mem::size_of;
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_ALREADY_EXISTS, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, FlushViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS,
    MapViewOfFile, PAGE_EXECUTE_READWRITE, UnmapViewOfFile,
};

use crate::{Digest, PROTOCOL_VERSION, SharedImage, shared_image_bytes_for_generation};

static SECTION_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
pub(crate) struct WindowsArchiveSection {
    handle: HANDLE,
    name: Vec<u8>,
    len: usize,
    _backing: Option<File>,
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
        Ok(Self {
            handle,
            name,
            len: bytes.len(),
            _backing: None,
        })
    }

    pub(crate) fn create_shared(
        path: &Path,
        namespace: Digest,
        image: Digest,
        binding: Digest,
        generation: u32,
    ) -> io::Result<Self> {
        let parent = path.parent().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "missing parent directory")
        })?;
        fs::create_dir_all(parent)?;
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(path)?;
        let target_len = shared_image_bytes_for_generation(generation);
        let existing_len = file.metadata()?.len();
        let was_empty = existing_len == 0;
        if existing_len != target_len as u64 {
            file.set_len(target_len as u64)?;
        }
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
        let size = target_len as u64;
        let handle = unsafe {
            CreateFileMappingW(
                file.as_raw_handle() as HANDLE,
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
            MapViewOfFile(handle, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, target_len).Value
        };
        if view.is_null() {
            let error = io::Error::last_os_error();
            unsafe {
                CloseHandle(handle);
            }
            return Err(error);
        }
        let bytes = unsafe { core::slice::from_raw_parts_mut(view.cast(), target_len) };
        let (image, created) = if was_empty {
            let Ok(image) =
                SharedImage::initialize_zeroed(bytes, namespace, image, binding, generation)
            else {
                unsafe {
                    UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view });
                    CloseHandle(handle);
                }
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "shared section initialization failed",
                ));
            };
            (image, true)
        } else {
            match SharedImage::open(bytes, namespace, image, binding, generation) {
                Ok(image) => (image, false),
                Err(_) => {
                    let Ok(image) =
                        SharedImage::initialize(bytes, namespace, image, binding, generation)
                    else {
                        unsafe {
                            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view });
                            CloseHandle(handle);
                        }
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "shared section initialization failed",
                        ));
                    };
                    (image, true)
                }
            }
        };
        if image
            .begin_validation_session(validation_session(sequence))
            .is_err()
        {
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view });
                CloseHandle(handle);
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid validation session",
            ));
        }
        let flush_len = if was_empty {
            4096
        } else {
            image.data_range().start
        };
        if created && unsafe { FlushViewOfFile(view, flush_len) } == 0 {
            let error = io::Error::last_os_error();
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view });
                CloseHandle(handle);
            }
            return Err(error);
        }
        std::sync::atomic::fence(Ordering::Release);
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view });
        }
        Ok(Self {
            handle,
            name,
            len: target_len,
            _backing: Some(file),
        })
    }

    pub(crate) fn name(&self) -> &[u8] {
        &self.name
    }

    pub(crate) fn len(&self) -> usize {
        self.len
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

fn validation_session(sequence: u64) -> u64 {
    let process = std::process::id();
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut bytes = [0_u8; 28];
    bytes[..4].copy_from_slice(&process.to_le_bytes());
    bytes[4..12].copy_from_slice(&sequence.to_le_bytes());
    bytes[12..].copy_from_slice(&time.to_le_bytes());
    let digest = Digest::hash(&bytes);
    let mut session = [0_u8; 8];
    session.copy_from_slice(&digest.as_bytes()[..8]);
    u64::from_le_bytes(session).max(1)
}
