use backend_aarch64::HostFeatures;
use backend_aarch64::cpuid::CpuidTable;

const PROCESSOR_ARCHITECTURE_AMD64: u16 = 9;
const PROCESSOR_LEVEL: u16 = 21;
const PROCESSOR_REVISION: u16 = 1;
const PF_COMPARE_EXCHANGE_DOUBLE: u32 = 2;
const PF_MMX_INSTRUCTIONS_AVAILABLE: u32 = 3;
const PF_XMMI_INSTRUCTIONS_AVAILABLE: u32 = 6;
const PF_RDTSC_INSTRUCTION_AVAILABLE: u32 = 8;
const PF_PAE_ENABLED: u32 = 9;
const PF_XMMI64_INSTRUCTIONS_AVAILABLE: u32 = 10;
const PF_SSE_DAZ_MODE_AVAILABLE: u32 = 11;
const PF_NX_ENABLED: u32 = 12;
const PF_SSE3_INSTRUCTIONS_AVAILABLE: u32 = 13;
const PF_COMPARE_EXCHANGE128: u32 = 14;
const PF_XSAVE_ENABLED: u32 = 17;
const PF_RDWRFSGSBASE_AVAILABLE: u32 = 22;
const PF_FASTFAIL_AVAILABLE: u32 = 23;
const PF_RDRAND_INSTRUCTION_AVAILABLE: u32 = 28;
const PF_RDTSCP_INSTRUCTION_AVAILABLE: u32 = 32;
const PF_RDPID_INSTRUCTION_AVAILABLE: u32 = 33;
const PF_SSSE3_INSTRUCTIONS_AVAILABLE: u32 = 36;
const PF_SSE4_1_INSTRUCTIONS_AVAILABLE: u32 = 37;
const PF_SSE4_2_INSTRUCTIONS_AVAILABLE: u32 = 38;
const PF_AVX_INSTRUCTIONS_AVAILABLE: u32 = 39;
const PF_AVX2_INSTRUCTIONS_AVAILABLE: u32 = 40;
const PF_ERMS_AVAILABLE: u32 = 42;
const PF_BMI2_INSTRUCTIONS_AVAILABLE: u32 = 60;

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
        for feature in [
            PF_COMPARE_EXCHANGE_DOUBLE,
            PF_MMX_INSTRUCTIONS_AVAILABLE,
            PF_XMMI_INSTRUCTIONS_AVAILABLE,
            PF_RDTSC_INSTRUCTION_AVAILABLE,
            PF_PAE_ENABLED,
            PF_XMMI64_INSTRUCTIONS_AVAILABLE,
            PF_SSE_DAZ_MODE_AVAILABLE,
            PF_NX_ENABLED,
            PF_SSE3_INSTRUCTIONS_AVAILABLE,
            PF_COMPARE_EXCHANGE128,
            PF_FASTFAIL_AVAILABLE,
            PF_SSE4_1_INSTRUCTIONS_AVAILABLE,
        ] {
            present_features |= 1_u64 << feature;
        }
        set_present(&mut present_features, PF_XSAVE_ENABLED, has(leaf1.ecx, 27));
        set_present(
            &mut present_features,
            PF_RDWRFSGSBASE_AVAILABLE,
            has(leaf7.ebx, 0),
        );
        set_present(
            &mut present_features,
            PF_RDRAND_INSTRUCTION_AVAILABLE,
            has(leaf1.ecx, 30),
        );
        set_present(
            &mut present_features,
            PF_RDTSCP_INSTRUCTION_AVAILABLE,
            has(extended.edx, 27),
        );
        set_present(
            &mut present_features,
            PF_RDPID_INSTRUCTION_AVAILABLE,
            has(leaf7.ecx, 22),
        );
        set_present(
            &mut present_features,
            PF_SSSE3_INSTRUCTIONS_AVAILABLE,
            has(leaf1.ecx, 9),
        );
        set_present(
            &mut present_features,
            PF_SSE4_2_INSTRUCTIONS_AVAILABLE,
            has(leaf1.ecx, 20),
        );
        set_present(
            &mut present_features,
            PF_AVX_INSTRUCTIONS_AVAILABLE,
            has(leaf1.ecx, 28),
        );
        set_present(
            &mut present_features,
            PF_AVX2_INSTRUCTIONS_AVAILABLE,
            has(leaf7.ebx, 5),
        );
        set_present(&mut present_features, PF_ERMS_AVAILABLE, has(leaf7.ebx, 9));
        set_present(
            &mut present_features,
            PF_BMI2_INSTRUCTIONS_AVAILABLE,
            has(leaf7.ebx, 8),
        );

        Self { present_features }
    }

    pub const fn is_present(&self, feature: u32) -> bool {
        feature < u64::BITS && self.present_features & (1_u64 << feature) != 0
    }

    #[must_use]
    pub const fn avx2_available(&self) -> bool {
        self.is_present(PF_AVX2_INSTRUCTIONS_AVAILABLE)
    }

    pub fn update(&self, info: &mut SystemCpuInformation) {
        info.architecture = PROCESSOR_ARCHITECTURE_AMD64;
        info.level = PROCESSOR_LEVEL;
        info.revision = PROCESSOR_REVISION;
    }
}

pub fn host_features(is_wine: bool) -> HostFeatures {
    let mut features = windows_aarch64::host_features()
        | HostFeatures::AVX
        | HostFeatures::BMI1
        | HostFeatures::BMI2
        | HostFeatures::FMA3
        | HostFeatures::RDRAND;
    features.remove(HostFeatures::AFP);
    if unsafe { cross86_fp_exception_support() } != 0 {
        features |= HostFeatures::FLOAT_EXCEPTIONS;
    }
    if is_wine && features.contains(HostFeatures::RCPC2) {
        features |= wine_cpu_tuning().unwrap_or(HostFeatures::AVOID_LDAPUR);
    }
    features
}

fn wine_cpu_tuning() -> Option<HostFeatures> {
    // Wine's Unix namespace does not depend on a configured drive mapping.
    let path: alloc::vec::Vec<u16> = r"\??\unix\proc\cpuinfo".encode_utf16().collect();
    let bytes = crate::ntdll::read_file(&path, 1024 * 1024).ok()??;
    HostFeatures::cpu_tuning(core::str::from_utf8(&bytes).ok()?)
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
