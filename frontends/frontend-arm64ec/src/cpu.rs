use backend_aarch64::HostFeatures;
use backend_aarch64::cpuid::CpuidTable;

const PROCESSOR_ARCHITECTURE_AMD64: u16 = 9;
const PROCESSOR_LEVEL: u16 = 21;
const PROCESSOR_REVISION: u16 = 1;

#[repr(C)]
pub struct SystemCpuInformation {
    architecture: u16,
    level: u16,
    revision: u16,
    maximum_processors: u16,
    feature_bits: u32,
}

pub struct ProcessorInfo {
    present_features: u64,
}

impl ProcessorInfo {
    pub fn from_cpuid(cpuid: &CpuidTable) -> Self {
        let leaf1 = cpuid.run(1, 0);
        let leaf7 = cpuid.run(7, 0);
        let extended = cpuid.run(0x8000_0001, 0);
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

        Self { present_features }
    }

    pub const fn is_present(&self, feature: u32) -> bool {
        feature < u64::BITS && self.present_features & (1_u64 << feature) != 0
    }

    #[must_use]
    pub const fn avx2_available(&self) -> bool {
        self.is_present(40)
    }

    pub fn update(&self, info: &mut SystemCpuInformation) {
        info.architecture = PROCESSOR_ARCHITECTURE_AMD64;
        info.level = PROCESSOR_LEVEL;
        info.revision = PROCESSOR_REVISION;
    }
}

pub fn host_features() -> HostFeatures {
    let mut features = windows_aarch64::host_features()
        | HostFeatures::AVX
        | HostFeatures::BMI1
        | HostFeatures::BMI2
        | HostFeatures::FMA3
        | HostFeatures::RDRAND;
    if unsafe { cross86_fp_exception_support() } != 0 {
        features |= HostFeatures::FLOAT_EXCEPTIONS;
    }
    features
}

const fn has(value: u32, bit: u32) -> bool {
    value & (1 << bit) != 0
}

fn set_present(features: &mut u64, feature: u32, present: bool) {
    if present {
        *features |= 1_u64 << feature;
    }
}

unsafe extern "C" {
    fn cross86_fp_exception_support() -> u32;
}
