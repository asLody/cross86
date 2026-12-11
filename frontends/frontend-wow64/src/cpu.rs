use backend_aarch64::HostFeatures;
use backend_aarch64::cpuid::CpuidTable;

use crate::abi::SystemCpuInformation;

const PROCESSOR_ARCHITECTURE_INTEL: u16 = 0;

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
const CPU_FEATURE_THREE_DNOW: u32 = 0x0000_4000;
const CPU_FEATURE_SSSE3: u32 = 0x0000_8000;
const CPU_FEATURE_SSE2: u32 = 0x0001_0000;
const CPU_FEATURE_SSE3: u32 = 0x0008_0000;
const CPU_FEATURE_CX128: u32 = 0x0010_0000;
const CPU_FEATURE_PAE: u32 = 0x0020_0000;
const CPU_FEATURE_DAZ: u32 = 0x0040_0000;
const CPU_FEATURE_XSAVE: u32 = 0x0080_0000;
const CPU_FEATURE_SSE41: u32 = 0x0100_0000;
const CPU_FEATURE_SSE42: u32 = 0x0200_0000;
const CPU_FEATURE_RDFS: u32 = 0x1000_0000;
const CPU_FEATURE_NX: u32 = 0x2000_0000;
const CPU_FEATURE_AVX: u32 = 0x4000_0000;
const CPU_FEATURE_AVX2: u32 = 0x8000_0000;

#[derive(Copy, Clone)]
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
        let revision =
            ((leaf1.eax & 0xf_0000) >> 4) | ((leaf1.eax & 0xf0) << 4) | (leaf1.eax & 0xf);

        let mut feature_bits = CPU_FEATURE_X86 | CPU_FEATURE_DAZ;
        add_feature(&mut feature_bits, has(leaf1.edx, 1), CPU_FEATURE_VME);
        add_feature(&mut feature_bits, has(leaf1.edx, 4), CPU_FEATURE_TSC);
        add_feature(&mut feature_bits, has(leaf1.edx, 15), CPU_FEATURE_CMOV);
        add_feature(&mut feature_bits, has(leaf1.edx, 13), CPU_FEATURE_PGE);
        add_feature(
            &mut feature_bits,
            has(leaf1.edx, 3) || has(extended.edx, 3),
            CPU_FEATURE_PSE,
        );
        add_feature(&mut feature_bits, has(leaf1.edx, 12), CPU_FEATURE_MTRR);
        add_feature(&mut feature_bits, has(leaf1.edx, 8), CPU_FEATURE_CX8);
        add_feature(&mut feature_bits, has(leaf1.edx, 23), CPU_FEATURE_MMX);
        add_feature(&mut feature_bits, has(leaf1.edx, 16), CPU_FEATURE_PAT);
        add_feature(&mut feature_bits, has(leaf1.edx, 24), CPU_FEATURE_FXSR);
        add_feature(&mut feature_bits, has(leaf1.edx, 11), CPU_FEATURE_SEP);
        add_feature(&mut feature_bits, has(leaf1.edx, 25), CPU_FEATURE_SSE);
        add_feature(
            &mut feature_bits,
            has(extended.edx, 31),
            CPU_FEATURE_THREE_DNOW,
        );
        add_feature(&mut feature_bits, has(leaf1.ecx, 9), CPU_FEATURE_SSSE3);
        add_feature(&mut feature_bits, has(leaf1.edx, 26), CPU_FEATURE_SSE2);
        add_feature(&mut feature_bits, has(leaf1.ecx, 0), CPU_FEATURE_SSE3);
        add_feature(&mut feature_bits, has(leaf1.ecx, 13), CPU_FEATURE_CX128);
        add_feature(&mut feature_bits, has(leaf1.edx, 6), CPU_FEATURE_PAE);
        add_feature(&mut feature_bits, has(leaf1.ecx, 27), CPU_FEATURE_XSAVE);
        add_feature(&mut feature_bits, has(leaf1.ecx, 19), CPU_FEATURE_SSE41);
        add_feature(&mut feature_bits, has(leaf1.ecx, 20), CPU_FEATURE_SSE42);
        add_feature(&mut feature_bits, has(leaf7.ebx, 0), CPU_FEATURE_RDFS);
        add_feature(&mut feature_bits, has(extended.edx, 20), CPU_FEATURE_NX);
        add_feature(&mut feature_bits, has(leaf1.ecx, 28), CPU_FEATURE_AVX);
        add_feature(&mut feature_bits, has(leaf7.ebx, 5), CPU_FEATURE_AVX2);

        let mut present_features = 0;
        set_present(&mut present_features, 2, has(leaf1.edx, 8));
        set_present(&mut present_features, 3, has(leaf1.edx, 23));
        set_present(&mut present_features, 6, has(leaf1.edx, 25));
        set_present(&mut present_features, 7, has(extended.edx, 31));
        set_present(&mut present_features, 8, has(leaf1.edx, 4));
        set_present(&mut present_features, 9, has(leaf1.edx, 6));
        set_present(&mut present_features, 10, has(leaf1.edx, 26));
        set_present(&mut present_features, 11, true);
        set_present(&mut present_features, 12, has(extended.edx, 20));
        set_present(&mut present_features, 13, has(leaf1.ecx, 0));
        set_present(&mut present_features, 14, has(leaf1.ecx, 13));
        set_present(&mut present_features, 17, has(leaf1.ecx, 27));
        set_present(&mut present_features, 22, has(leaf7.ebx, 0));
        set_present(&mut present_features, 23, true);
        set_present(&mut present_features, 28, has(leaf1.ecx, 30));
        set_present(&mut present_features, 32, has(extended.edx, 27));
        set_present(&mut present_features, 33, has(leaf7.ecx, 22));
        set_present(&mut present_features, 36, has(leaf1.ecx, 9));
        set_present(&mut present_features, 37, has(leaf1.ecx, 19));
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

    pub const fn is_present(self, feature: u32) -> bool {
        feature < u64::BITS && self.present_features & (1_u64 << feature) != 0
    }

    pub const fn update(self, info: &mut SystemCpuInformation) {
        info.processor_architecture = PROCESSOR_ARCHITECTURE_INTEL;
        info.processor_level = self.level;
        info.processor_revision = self.revision;
        info.processor_feature_bits = self.feature_bits;
    }
}

pub fn host_features() -> HostFeatures {
    let native = windows_aarch64::host_features();
    let mut features =
        native | HostFeatures::AVX | HostFeatures::BMI1 | HostFeatures::BMI2 | HostFeatures::FMA3;
    if native.contains(HostFeatures::NATIVE_RNG) {
        features |= HostFeatures::RDRAND | HostFeatures::RDSEED;
    }
    if crate::ntdll::unix_call_dispatcher().is_some() && features.contains(HostFeatures::RCPC2) {
        features |= wine_cpu_tuning().unwrap_or(HostFeatures::AVOID_LDAPUR);
    }
    features
}

fn wine_cpu_tuning() -> Option<HostFeatures> {
    let path: alloc::vec::Vec<u16> = r"\??\unix\proc\cpuinfo".encode_utf16().collect();
    let bytes = windows_aarch64::config::read_file(&path, 1024 * 1024).ok()??;
    HostFeatures::cpu_tuning(core::str::from_utf8(&bytes).ok()?)
}

const fn has(register: u32, bit: u32) -> bool {
    register & (1 << bit) != 0
}

fn add_feature(features: &mut u32, present: bool, feature: u32) {
    if present {
        *features |= feature;
    }
}

fn set_present(features: &mut u64, feature: u32, present: bool) {
    if present {
        *features |= 1_u64 << feature;
    }
}
