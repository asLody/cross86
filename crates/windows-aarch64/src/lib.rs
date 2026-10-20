#![no_std]

//! Native AArch64 capability discovery and configuration I/O for Windows frontends.

extern crate alloc;

pub mod config;

use core::ffi::c_void;
use core::ptr;

use backend_aarch64::HostFeatures;

const KEY_READ: u32 = 0x0002_0019;
const OBJ_CASE_INSENSITIVE: u32 = 0x40;
const KEY_VALUE_PARTIAL_INFORMATION: u32 = 2;
const REG_QWORD: u32 = 11;
const PROCESSOR_KEY: &[u8] =
    b"\\Registry\\Machine\\Hardware\\Description\\System\\CentralProcessor\\0";

/// Reads the AArch64 ISA capabilities published by Windows or Wine.
#[must_use]
pub fn host_features() -> HostFeatures {
    let Some(registers) = HostRegisters::read() else {
        return HostFeatures::empty();
    };
    let mut features = HostFeatures::empty();

    if field(registers.isar0, 1) >= 1 {
        features |= HostFeatures::AES;
    }
    if field(registers.isar0, 1) >= 2 {
        features |= HostFeatures::PCLMULQDQ;
    }
    if field(registers.isar0, 2) >= 1 && field(registers.isar0, 3) >= 1 {
        features |= HostFeatures::SHA;
    }
    if field(registers.isar0, 4) >= 1 {
        features |= HostFeatures::CRC32;
    }
    if field(registers.isar0, 5) >= 2 {
        features |= HostFeatures::LSE;
    }
    if field(registers.isar0, 13) >= 1 {
        features |= HostFeatures::FLAGM;
    }
    if field(registers.isar0, 13) >= 2 {
        features |= HostFeatures::FLAGM2;
    }
    if field(registers.isar0, 15) >= 1 {
        features |= HostFeatures::NATIVE_RNG;
    }
    if field(registers.pfr0, 4) >= 1 {
        features |= HostFeatures::FP16;
    }
    if field(registers.isar1, 4) >= 1 {
        features |= HostFeatures::FCMA;
    }
    if field(registers.isar1, 5) >= 1 {
        features |= HostFeatures::RCPC;
    }
    if field(registers.isar1, 5) >= 2 {
        features |= HostFeatures::RCPC2;
    }
    if field(registers.isar1, 5) >= 3 {
        features |= HostFeatures::RCPC3;
    }
    if field(registers.isar1, 8) >= 1 {
        features |= HostFeatures::FRINTTS;
    }
    if field(registers.mmfr0, 15) >= 2 {
        features |= HostFeatures::ECV;
    }
    if field(registers.mmfr2, 8) >= 1 {
        features |= HostFeatures::LSE2;
    }
    if field(registers.mmfr1, 11) >= 1 {
        features |= HostFeatures::AFP;
    }
    if field(registers.isar2, 0) >= 2 {
        features |= HostFeatures::WFXT;
    }
    if field(registers.isar2, 1) >= 1 {
        features |= HostFeatures::RPRES;
    }
    if field(registers.isar2, 13) >= 1 {
        features |= HostFeatures::CSSC;
    }
    if features.contains(HostFeatures::AES) {
        features |= HostFeatures::AES256;
    }
    features
}

struct HostRegisters {
    isar0: u64,
    pfr0: u64,
    isar1: u64,
    mmfr0: u64,
    mmfr1: u64,
    mmfr2: u64,
    isar2: u64,
}

impl HostRegisters {
    fn read() -> Option<Self> {
        let key = RegistryKey::open(PROCESSOR_KEY)?;
        Some(Self {
            isar0: key.qword(b"CP 4030"),
            pfr0: key.qword(b"CP 4020"),
            isar1: key.qword(b"CP 4031"),
            mmfr0: key.qword(b"CP 4038"),
            mmfr1: key.qword(b"CP 4039"),
            mmfr2: key.qword(b"CP 403A"),
            isar2: key.qword(b"CP 4032"),
        })
    }
}

struct RegistryKey(*mut c_void);

impl RegistryKey {
    fn open(path: &[u8]) -> Option<Self> {
        let (mut path, path_len) = wide(path)?;
        let name = UnicodeString::new(&mut path, path_len)?;
        let attributes = ObjectAttributes::new(&name);
        let mut key = ptr::null_mut();
        let status = unsafe { NtOpenKey(&mut key, KEY_READ, &attributes) };
        (status >= 0 && !key.is_null()).then_some(Self(key))
    }

    fn qword(&self, name: &[u8]) -> u64 {
        let Some((mut name, name_len)) = wide(name) else {
            return 0;
        };
        let Some(name) = UnicodeString::new(&mut name, name_len) else {
            return 0;
        };
        let mut information = [0_u8; 24];
        let mut returned = 0_u32;
        let status = unsafe {
            NtQueryValueKey(
                self.0,
                &name,
                KEY_VALUE_PARTIAL_INFORMATION,
                information.as_mut_ptr().cast(),
                information.len() as u32,
                &mut returned,
            )
        };
        let kind = read_u32(&information, 4);
        let size = read_u32(&information, 8);
        if status < 0 || kind != REG_QWORD || size != 8 || returned < 20 {
            return 0;
        }
        read_u64(&information, 12)
    }
}

impl Drop for RegistryKey {
    fn drop(&mut self) {
        unsafe {
            NtClose(self.0);
        }
    }
}

#[repr(C)]
struct UnicodeString {
    length: u16,
    capacity: u16,
    buffer: *mut u16,
}

impl UnicodeString {
    fn new(buffer: &mut [u16], length: usize) -> Option<Self> {
        let length_bytes = length.checked_mul(core::mem::size_of::<u16>())?;
        Some(Self {
            length: u16::try_from(length_bytes).ok()?,
            capacity: u16::try_from(core::mem::size_of_val(buffer)).ok()?,
            buffer: buffer.as_mut_ptr(),
        })
    }
}

#[repr(C)]
struct ObjectAttributes {
    length: u32,
    _padding: u32,
    root: *mut c_void,
    name: *const UnicodeString,
    attributes: u32,
    _padding2: u32,
    security_descriptor: *mut c_void,
    security_qos: *mut c_void,
}

impl ObjectAttributes {
    fn new(name: &UnicodeString) -> Self {
        Self {
            length: core::mem::size_of::<Self>() as u32,
            _padding: 0,
            root: ptr::null_mut(),
            name,
            attributes: OBJ_CASE_INSENSITIVE,
            _padding2: 0,
            security_descriptor: ptr::null_mut(),
            security_qos: ptr::null_mut(),
        }
    }
}

fn wide(value: &[u8]) -> Option<([u16; 80], usize)> {
    if value.len() >= 80 || !value.is_ascii() {
        return None;
    }
    let mut wide = [0_u16; 80];
    for (dst, src) in wide.iter_mut().zip(value.iter().copied()) {
        *dst = u16::from(src);
    }
    Some((wide, value.len()))
}

const fn field(register: u64, index: u32) -> u64 {
    (register >> (index * 4)) & 0xf
}

fn read_u32(bytes: &[u8; 24], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u64(bytes: &[u8; 24], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

unsafe extern "system" {
    fn NtOpenKey(key: *mut *mut c_void, access: u32, attributes: *const ObjectAttributes) -> i32;
    fn NtQueryValueKey(
        key: *mut c_void,
        name: *const UnicodeString,
        information_class: u32,
        information: *mut c_void,
        information_size: u32,
        returned: *mut u32,
    ) -> i32;
    fn NtClose(key: *mut c_void) -> i32;
}
