use core::ffi::c_void;
use core::ptr;

use backend_aarch64::HostFeatures;
use backend_aarch64::cpuid::CpuidTable;

const PROCESSOR_ARCHITECTURE_AMD64: u16 = 9;

const CPU_FEATURE_VME: u32 = 0x0000_0005;
const CPU_FEATURE_TSC: u32 = 0x0000_0002;
const CPU_FEATURE_CMOV: u32 = 0x0000_0008;
const CPU_FEATURE_PGE: u32 = 0x0000_0014;
const CPU_FEATURE_PSE: u32 = 0x0000_0024;
const CPU_FEATURE_MTRR: u32 = 0x0000_0040;
const CPU_FEATURE_CX8: u32 = 0x0000_0080;
const CPU_FEATURE_MMX: u32 = 0x0000_0100;
const CPU_FEATURE_X86: u32 = 0x0000_0200;
const CPU_FEATURE_PAT: u32 = 0x0000_0400;
const CPU_FEATURE_FXSR: u32 = 0x0000_0800;
const CPU_FEATURE_SEP: u32 = 0x0000_1000;
const CPU_FEATURE_SSE: u32 = 0x0000_2000;
const CPU_FEATURE_SSSE3: u32 = 0x0000_8000;
const CPU_FEATURE_SSE2: u32 = 0x0001_0000;
const CPU_FEATURE_SSE3: u32 = 0x0008_0000;
const CPU_FEATURE_CX128: u32 = 0x0010_0000;
const CPU_FEATURE_PAE: u32 = 0x0020_0000;
const CPU_FEATURE_DAZ: u32 = 0x0040_0000;
const CPU_FEATURE_XSAVE: u32 = 0x0080_0000;
const CPU_FEATURE_SSE41: u32 = 0x0100_0000;
const CPU_FEATURE_SSE42: u32 = 0x0200_0000;
const CPU_FEATURE_NX: u32 = 0x2000_0000;
const CPU_FEATURE_AVX: u32 = 0x4000_0000;
const CPU_FEATURE_AVX2: u32 = 0x8000_0000;

const KEY_READ: u32 = 0x0002_0019;
const OBJ_CASE_INSENSITIVE: u32 = 0x40;
const KEY_VALUE_PARTIAL_INFORMATION: u32 = 2;
const REG_QWORD: u32 = 11;
const PROCESSOR_KEY: &[u8] =
    b"\\Registry\\Machine\\Hardware\\Description\\System\\CentralProcessor\\0";

#[repr(C)]
pub struct SystemCpuInformation {
    architecture: u16,
    level: u16,
    revision: u16,
    maximum_processors: u16,
    feature_bits: u32,
}

pub struct ProcessorInfo {
    level: u16,
    revision: u16,
    feature_bits: u32,
    present_features: u64,
}

impl ProcessorInfo {
    pub fn from_cpuid(cpuid: &CpuidTable) -> Self {
        let leaf1 = cpuid.run(1, 0);
        let leaf7 = cpuid.run(7, 0);
        let extended = cpuid.run(0x8000_0001, 0);
        let family = ((leaf1.eax >> 8) & 0xf) + ((leaf1.eax >> 20) & 0xff);
        let revision = (leaf1.eax & 0x000f_0000) >> 4 | (leaf1.eax & 0xf0) << 4 | leaf1.eax & 0xf;

        let mut feature_bits = CPU_FEATURE_VME
            | CPU_FEATURE_TSC
            | CPU_FEATURE_CMOV
            | CPU_FEATURE_PGE
            | CPU_FEATURE_PSE
            | CPU_FEATURE_MTRR
            | CPU_FEATURE_CX8
            | CPU_FEATURE_MMX
            | CPU_FEATURE_X86
            | CPU_FEATURE_PAT
            | CPU_FEATURE_FXSR
            | CPU_FEATURE_SEP
            | CPU_FEATURE_SSE
            | CPU_FEATURE_SSSE3
            | CPU_FEATURE_SSE2
            | CPU_FEATURE_SSE3
            | CPU_FEATURE_CX128
            | CPU_FEATURE_PAE
            | CPU_FEATURE_DAZ
            | CPU_FEATURE_SSE41
            | CPU_FEATURE_NX;
        feature_bits |= bit(leaf1.ecx, 20) * CPU_FEATURE_SSE42;
        feature_bits |= bit(leaf1.ecx, 27) * CPU_FEATURE_XSAVE;
        feature_bits |= bit(leaf1.ecx, 28) * CPU_FEATURE_AVX;
        feature_bits |= bit(leaf7.ebx, 5) * CPU_FEATURE_AVX2;

        let mut present_features = 0_u64;
        for feature in [2, 3, 6, 8, 9, 10, 11, 12, 13, 14, 23, 37] {
            present_features |= 1_u64 << feature;
        }
        set_present(&mut present_features, 17, has(leaf1.ecx, 27));
        set_present(&mut present_features, 22, has(leaf7.ebx, 0));
        set_present(&mut present_features, 28, has(leaf1.ecx, 30));
        set_present(&mut present_features, 32, has(extended.edx, 27));
        set_present(&mut present_features, 33, has(leaf7.ecx, 22));
        set_present(&mut present_features, 36, has(leaf1.ecx, 9));
        set_present(&mut present_features, 38, has(leaf1.ecx, 20));
        set_present(&mut present_features, 39, has(leaf1.ecx, 28));
        set_present(&mut present_features, 40, has(leaf7.ebx, 5));
        set_present(&mut present_features, 42, has(leaf7.ebx, 9));
        set_present(&mut present_features, 60, has(leaf7.ebx, 8));

        Self {
            level: family as u16,
            revision: revision as u16,
            feature_bits,
            present_features,
        }
    }

    pub fn is_present(&self, feature: u32) -> bool {
        feature < u64::BITS && self.present_features & (1_u64 << feature) != 0
    }

    #[must_use]
    pub const fn avx2_available(&self) -> bool {
        self.feature_bits & CPU_FEATURE_AVX2 != 0
    }

    pub fn update(&self, info: &mut SystemCpuInformation) {
        info.architecture = PROCESSOR_ARCHITECTURE_AMD64;
        info.level = self.level;
        info.revision = self.revision;
        info.feature_bits = self.feature_bits;
    }
}

pub fn host_features() -> HostFeatures {
    let mut features =
        HostFeatures::AVX | HostFeatures::BMI1 | HostFeatures::BMI2 | HostFeatures::FMA3;
    let Some(registers) = HostRegisters::read() else {
        return features;
    };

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
        features |= HostFeatures::RDRAND;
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
    if unsafe { cross86_fp_exception_support() } != 0 {
        features |= HostFeatures::FLOAT_EXCEPTIONS;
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
        let kind = u32::from_le_bytes([
            information[4],
            information[5],
            information[6],
            information[7],
        ]);
        let size = u32::from_le_bytes([
            information[8],
            information[9],
            information[10],
            information[11],
        ]);
        if status < 0 || kind != REG_QWORD || size != 8 || returned < 20 {
            0
        } else {
            u64::from_le_bytes([
                information[12],
                information[13],
                information[14],
                information[15],
                information[16],
                information[17],
                information[18],
                information[19],
            ])
        }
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
            capacity: u16::try_from(buffer.len() * core::mem::size_of::<u16>()).ok()?,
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

const fn has(value: u32, bit: u32) -> bool {
    value & (1 << bit) != 0
}

const fn bit(value: u32, index: u32) -> u32 {
    (value >> index) & 1
}

fn set_present(features: &mut u64, feature: u32, present: bool) {
    if present {
        *features |= 1_u64 << feature;
    }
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

unsafe extern "C" {
    fn cross86_fp_exception_support() -> u32;
}
