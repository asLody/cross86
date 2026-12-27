use alloc::format;
use alloc::string::{String, ToString};

use bitflags::bitflags;

use crate::config::host_features::HostFeatures;
use crate::config::translation_options::TscClock;
use runtime::context::{Gpr, GuestContext};
use runtime::helpers::CpuidResult;

const VENDOR_INTEL: [u32; 3] = [0x756E_6547, 0x4965_6E69, 0x6C65_746E]; // "GenuineIntel"

// Family: Skylake (stepping=1, model=6, ext_model=A, family=6)
const FAMILY_IDENTIFIER: u32 = 1 | (6 << 4) | (6 << 8) | (0xA << 16);

const CACHELINE_SIZE: u32 = 64;
const DEFAULT_BASE_FREQ_MHZ: u32 = TscClock::DEFAULT_GUEST_HZ / 1_000_000;
const DEFAULT_BUS_FREQ_MHZ: u32 = 100;

const BRAND_STRING: &[u8; 48] = b"cross86 Virtual CPU                             ";
const HYPERVISOR_SIG: &[u8; 12] = b"CRS86CRS86\x00\x00";

bitflags! {
    #[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
    struct GuestCpuidFeature: u64 {
        const SSE3      = 1 << 0;
        const SSSE3     = 1 << 1;
        const SSE41     = 1 << 2;
        const SSE42     = 1 << 3;
        const SSE       = 1 << 4;
        const SSE2      = 1 << 5;
        const AVX       = 1 << 6;
        const BMI1      = 1 << 7;
        const BMI2      = 1 << 8;
        const AES       = 1 << 9;
        const PCLMULQDQ = 1 << 10;
        const POPCNT    = 1 << 11;
        const MOVBE     = 1 << 12;
        const MMX       = 1 << 13;
        const MMXEXT    = 1 << 14;
        const AVX2      = 1 << 15;
        const FMA3      = 1 << 16;
        const VAES      = 1 << 17;
        const F16C      = 1 << 18;
    }
}

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct CpuidFeatureOverrides {
    disabled: GuestCpuidFeature,
}

impl CpuidFeatureOverrides {
    #[must_use]
    #[inline]
    pub const fn none() -> Self {
        Self {
            disabled: GuestCpuidFeature::empty(),
        }
    }

    #[must_use]
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.disabled.is_empty()
    }

    #[must_use]
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self {
            disabled: self.disabled.union(other.disabled),
        }
    }

    pub fn parse(spec: &[u8]) -> Result<Self, String> {
        let mut overrides = Self::none();
        for token in spec.split(|byte| *byte == b',' || byte.is_ascii_whitespace()) {
            if token.is_empty() {
                continue;
            }
            if token.eq_ignore_ascii_case(b"none") {
                overrides = Self::none();
                continue;
            }
            let name = match token[0] {
                b'-' => &token[1..],
                b'+' => {
                    return Err(
                        "CROSS86_GUEST_FEATURES only supports disabling features".to_string()
                    );
                }
                _ => token,
            };
            if name.is_empty() {
                return Err("empty guest feature override token".to_string());
            }
            let name = core::str::from_utf8(name)
                .map_err(|_| "guest feature override must be ASCII".to_string())?;
            overrides.disable(parse_guest_cpuid_feature(name)?);
        }
        Ok(overrides)
    }

    #[inline]
    fn disable(&mut self, feature: GuestCpuidFeature) {
        self.disabled |= feature;
    }

    #[inline]
    fn disabled(self, feature: GuestCpuidFeature) -> bool {
        self.disabled.contains(feature)
    }

    fn apply_leaf_1(self, result: &mut CpuidResult) {
        if self.disabled(GuestCpuidFeature::SSE3) {
            result.ecx &= !(1 << 0);
        }
        if self.disabled(GuestCpuidFeature::PCLMULQDQ) {
            result.ecx &= !(1 << 1);
        }
        if self.disabled(GuestCpuidFeature::SSSE3) {
            result.ecx &= !(1 << 9);
        }
        if self.disabled(GuestCpuidFeature::SSE41) {
            result.ecx &= !(1 << 19);
        }
        if self.disabled(GuestCpuidFeature::SSE42) {
            result.ecx &= !(1 << 20);
        }
        if self.disabled(GuestCpuidFeature::MOVBE) {
            result.ecx &= !(1 << 22);
        }
        if self.disabled(GuestCpuidFeature::POPCNT) {
            result.ecx &= !(1 << 23);
        }
        if self.disabled(GuestCpuidFeature::AES) {
            result.ecx &= !(1 << 25);
        }
        if self.disabled(GuestCpuidFeature::AVX) {
            result.ecx &= !((1 << 12) | (1 << 28) | (1 << 29));
        }
        if self.disabled(GuestCpuidFeature::FMA3) {
            result.ecx &= !(1 << 12);
        }
        if self.disabled(GuestCpuidFeature::F16C) {
            result.ecx &= !(1 << 29);
        }
        if self.disabled(GuestCpuidFeature::SSE) {
            result.edx &= !(1 << 25);
        }
        if self.disabled(GuestCpuidFeature::SSE2) {
            result.edx &= !(1 << 26);
        }
        if self.disabled(GuestCpuidFeature::MMX) {
            result.edx &= !(1 << 23);
        }
    }

    fn apply_leaf_7(self, leaf: u32, result: &mut CpuidResult) {
        if leaf != 0 {
            return;
        }
        if self.disabled(GuestCpuidFeature::BMI1) {
            result.ebx &= !(1 << 3);
        }
        if self.disabled(GuestCpuidFeature::AVX) {
            result.ebx &= !(1 << 5);
            result.ecx &= !(1 << 9);
            result.ecx &= !(1 << 10);
        }
        if self.disabled(GuestCpuidFeature::AVX2) {
            result.ebx &= !(1 << 5);
        }
        if self.disabled(GuestCpuidFeature::AES) {
            result.ecx &= !(1 << 9);
        }
        if self.disabled(GuestCpuidFeature::VAES) {
            result.ecx &= !(1 << 9);
        }
        if self.disabled(GuestCpuidFeature::PCLMULQDQ) {
            result.ecx &= !(1 << 10);
        }
        if self.disabled(GuestCpuidFeature::BMI2) {
            result.ebx &= !(1 << 8);
        }
    }

    fn apply_leaf_0d(self, leaf: u32, result: &mut CpuidResult) {
        if !self.disabled(GuestCpuidFeature::AVX) {
            return;
        }
        match leaf {
            0 => {
                result.eax &= !(1 << 2);
                result.ebx = 0x240;
                result.ecx = 0x240;
            }
            1 => {
                result.ebx = 0x240;
            }
            2 => {
                *result = CpuidResult::default();
            }
            _ => {}
        }
    }

    fn apply_leaf_8000_0001(self, result: &mut CpuidResult) {
        if self.disabled(GuestCpuidFeature::MMXEXT) {
            result.edx &= !(1 << 22);
        }
        if self.disabled(GuestCpuidFeature::MMX) {
            result.edx &= !(1 << 23);
        }
    }
}

fn parse_guest_cpuid_feature(name: &str) -> Result<GuestCpuidFeature, String> {
    match name {
        "SSE3" => Ok(GuestCpuidFeature::SSE3),
        "SSSE3" => Ok(GuestCpuidFeature::SSSE3),
        "SSE4.1" | "SSE4_1" | "SSE41" => Ok(GuestCpuidFeature::SSE41),
        "SSE4.2" | "SSE4_2" | "SSE42" => Ok(GuestCpuidFeature::SSE42),
        "SSE" => Ok(GuestCpuidFeature::SSE),
        "SSE2" => Ok(GuestCpuidFeature::SSE2),
        "AVX" => Ok(GuestCpuidFeature::AVX),
        "AVX2" => Ok(GuestCpuidFeature::AVX2),
        "FMA" | "FMA3" => Ok(GuestCpuidFeature::FMA3),
        "F16C" => Ok(GuestCpuidFeature::F16C),
        "BMI1" => Ok(GuestCpuidFeature::BMI1),
        "BMI2" => Ok(GuestCpuidFeature::BMI2),
        "AES" | "AESNI" => Ok(GuestCpuidFeature::AES),
        "VAES" => Ok(GuestCpuidFeature::VAES),
        "PCLMULQDQ" | "PCLMUL" => Ok(GuestCpuidFeature::PCLMULQDQ),
        "POPCNT" => Ok(GuestCpuidFeature::POPCNT),
        "MOVBE" => Ok(GuestCpuidFeature::MOVBE),
        "MMX" => Ok(GuestCpuidFeature::MMX),
        "MMXEXT" | "MMXExt" | "MMX_EXT" => Ok(GuestCpuidFeature::MMXEXT),
        _ => Err(format!("unknown guest CPUID feature override: {name}")),
    }
}

/// CPUID emulation table.
#[repr(C)]
#[derive(Debug)]
pub struct CpuidTable {
    features: HostFeatures,
    overrides: CpuidFeatureOverrides,
    cores: u32,
    tsc: TscClock,
    hide_hypervisor_bit: bool,
}

impl CpuidTable {
    #[must_use]
    pub fn new(features: HostFeatures, cores: u32, tsc: TscClock) -> Self {
        Self::new_with_overrides(features, CpuidFeatureOverrides::none(), cores, tsc)
    }

    #[must_use]
    pub fn new_with_overrides(
        features: HostFeatures,
        overrides: CpuidFeatureOverrides,
        cores: u32,
        tsc: TscClock,
    ) -> Self {
        Self {
            features,
            overrides,
            cores,
            tsc,
            hide_hypervisor_bit: false,
        }
    }

    pub fn set_hide_hypervisor_bit(&mut self, hide: bool) {
        self.hide_hypervisor_bit = hide;
    }

    #[must_use]
    pub fn features(&self) -> HostFeatures {
        self.features
    }

    #[must_use]
    pub fn run(&self, function: u32, leaf: u32) -> CpuidResult {
        let mut result = match function {
            0x00 => self.function_00h(),
            0x01 => self.function_01h(),
            0x02 => self.function_02h(),
            0x04 => self.function_04h(leaf),
            0x06 => self.function_06h(),
            0x07 => self.function_07h(leaf),
            0x0D => self.function_0dh(leaf),
            0x15 => self.function_15h(),
            0x16 => self.function_16h(),
            0x4000_0000 => self.function_4000_0000h(),
            0x4000_0001 => self.function_4000_0001h(leaf),
            0x8000_0000 => self.function_8000_0000h(),
            0x8000_0001 => self.function_8000_0001h(),
            0x8000_0002 => brand_chunk(0),
            0x8000_0003 => brand_chunk(16),
            0x8000_0004 => brand_chunk(32),
            0x8000_0006 => self.function_8000_0006h(),
            0x8000_0007 => self.function_8000_0007h(),
            0x8000_0008 => self.function_8000_0008h(),
            _ => CpuidResult::default(),
        };
        match function {
            0x01 => self.overrides.apply_leaf_1(&mut result),
            0x07 => self.overrides.apply_leaf_7(leaf, &mut result),
            0x0D => self.overrides.apply_leaf_0d(leaf, &mut result),
            0x8000_0001 => self.overrides.apply_leaf_8000_0001(&mut result),
            _ => {}
        }
        result
    }

    #[must_use]
    pub fn xcr0(&self) -> u64 {
        u64::from(self.run(0x0d, 0).eax & 0b111)
    }

    /// XCR0 value exposed through XGETBV, or zero when OSXSAVE is unavailable.
    ///
    /// A valid XCR0 always has the x87 bit set, so zero is an unambiguous
    /// sentinel for the instruction's #UD condition.
    #[must_use]
    pub fn xgetbv_xcr0(&self) -> u64 {
        let osxsave = self.run(0x01, 0).ecx & (1 << 27) != 0;
        if osxsave { self.xcr0() } else { 0 }
    }

    fn has(&self, f: HostFeatures) -> u32 {
        u32::from(self.features.contains(f))
    }

    fn function_00h(&self) -> CpuidResult {
        CpuidResult {
            eax: 0x16,
            ebx: VENDOR_INTEL[0],
            edx: VENDOR_INTEL[1],
            ecx: VENDOR_INTEL[2],
        }
    }

    fn function_01h(&self) -> CpuidResult {
        let hypervisor = if self.hide_hypervisor_bit { 0 } else { 1 };
        let avx = self.has(HostFeatures::AVX);
        let fma3 = avx & self.has(HostFeatures::FMA3);
        let f16c = avx & self.has(HostFeatures::FP16);

        CpuidResult {
            eax: FAMILY_IDENTIFIER,
            ebx: (8 << 8) | (self.cores.min(0xff) << 16),
            ecx: (1 << 0)  // SSE3
                | (self.has(HostFeatures::PCLMULQDQ) << 1)
                | (1 << 2)  // DTES64
                | (1 << 3)  // MONITOR
                | (1 << 8)  // TM2
                | (1 << 9)  // SSSE3
                | (fma3 << 12) // FMA3
                | (1 << 13) // CMPXCHG16B
                | (1 << 19) // SSE4.1
                | (self.has(HostFeatures::CRC32) << 20) // SSE4.2
                | (1 << 22) // MOVBE
                | (1 << 23) // POPCNT
                | (self.has(HostFeatures::AES) << 25)
                | (avx << 26) // XSAVE
                | (avx << 27) // OSXSAVE
                | (avx << 28) // AVX
                | (f16c << 29) // F16C
                | (self.has(HostFeatures::RDRAND) << 30)
                | (hypervisor << 31),
            edx: (1 << 0)  // FPU
                | (1 << 1)  // VME
                | (1 << 4)  // TSC
                | (1 << 5)  // MSR
                | (1 << 6)  // PAE
                | (1 << 7)  // MCE
                | (1 << 8)  // CMPXCHG8B
                | (1 << 9)  // APIC
                | (1 << 11) // SEP
                | (1 << 12) // MTRR
                | (1 << 13) // PGE
                | (1 << 14) // MCA
                | (1 << 15) // CMOV
                | (1 << 16) // PAT
                | (1 << 17) // PSE-36
                | (1 << 19) // CLFLUSH
                | (1 << 23) // MMX
                | (1 << 24) // FXSR
                | (1 << 25) // SSE
                | (1 << 26) // SSE2
                | (1 << 28)
                | (1 << 29), // TM
        }
    }

    fn function_02h(&self) -> CpuidResult {
        CpuidResult {
            eax: 0x5503_5A01,
            ebx: 0x00F0_B2E4,
            ecx: 0,
            edx: 0x09CA_212C,
        }
    }

    fn function_04h(&self, leaf: u32) -> CpuidResult {
        let cores_minus1 = self.cores.saturating_sub(1);
        let package_cores = cores_minus1.min(0x3f);
        let shared_cores = cores_minus1.min(0xfff);
        match leaf {
            0 => CpuidResult {
                eax: 1 | (1 << 5) | (1 << 8) | (package_cores << 26),
                ebx: 63 | (7 << 22),
                ecx: 63,
                edx: 0,
            },
            1 => CpuidResult {
                eax: 2 | (1 << 5) | (1 << 8) | (package_cores << 26),
                ebx: 63 | (7 << 22),
                ecx: 63,
                edx: 0,
            },
            2 => CpuidResult {
                eax: 3 | (2 << 5) | (1 << 8) | (package_cores << 26),
                ebx: 63 | (7 << 22),
                ecx: 0x3FF,
                edx: 0,
            },
            3 => CpuidResult {
                eax: 3 | (3 << 5) | (1 << 8) | (shared_cores << 14) | (package_cores << 26),
                ebx: 63 | (7 << 22),
                ecx: 0x3FFF,
                edx: 1 << 2,
            },
            _ => CpuidResult::default(),
        }
    }

    fn function_06h(&self) -> CpuidResult {
        CpuidResult {
            eax: 1 << 2,
            ..CpuidResult::default()
        }
    }

    fn function_07h(&self, leaf: u32) -> CpuidResult {
        const FSRM: u32 = 1 << 4;
        const SERIALIZE: u32 = 1 << 14;

        if leaf != 0 {
            return CpuidResult::default();
        }
        let avx = self.has(HostFeatures::AVX);
        let bmi1 = self.has(HostFeatures::BMI1);
        let bmi2 = self.has(HostFeatures::BMI2);
        let vaes = self.has(HostFeatures::AES) & avx;
        // Expose AVX2 by default when the host can support the AVX state model.
        // Applications that need to avoid AVX2 kernels can opt out through
        // CROSS86_GUEST_FEATURES=-AVX2 without also hiding AVX.
        let avx2 = avx;
        let vpclmulqdq = self.has(HostFeatures::PCLMULQDQ) & avx;

        CpuidResult {
            eax: 0,
            ebx: (1 << 0)  // FSGSBASE
                | (bmi1 << 3) // BMI1
                | (avx2 << 5) // AVX2
                | (1 << 6)  // FDP_EXCPTN_ONLY
                | (1 << 7)  // SMEP
                | (bmi2 << 8) // BMI2
                | (1 << 9)  // ERMS
                | (1 << 10) // INVPCID
                | (1 << 13) // FPU_CS_DS_DEPR
                | (self.has(HostFeatures::RDSEED) << 18) // RDSEED
                | (1 << 19) // ADX
                | (self.has(HostFeatures::SHA) << 29)
                | (1 << 23) // CLFLUSHOPT
                | (1 << 24), // CLWB
            ecx: (1 << 0) // PREFETCHWT1
                | (vaes << 9)
                | (vpclmulqdq << 10)
                | (1 << 22) // RDPID
                | (self.has(HostFeatures::WFXT) << 5), // WAITPKG
            edx: FSRM | SERIALIZE,
        }
    }

    fn function_0dh(&self, leaf: u32) -> CpuidResult {
        let avx = self.has(HostFeatures::AVX);
        let max_size = if avx != 0 { 0x340 } else { 0x240 };
        match leaf {
            0 => CpuidResult {
                eax: (1 << 0) | (1 << 1) | (avx << 2),
                ebx: max_size,
                ecx: max_size,
                edx: 0,
            },
            1 => CpuidResult {
                eax: 0,
                ebx: max_size,
                ecx: 0,
                edx: 0,
            },
            2 if avx != 0 => CpuidResult {
                eax: 0x100,
                ebx: 0x240,
                ecx: 0,
                edx: 0,
            },
            _ => CpuidResult::default(),
        }
    }

    fn function_15h(&self) -> CpuidResult {
        if !self.tsc.has_cpuid_leaf() {
            return CpuidResult::default();
        }
        CpuidResult {
            eax: self.tsc.cpuid_denominator,
            ebx: self.tsc.cpuid_numerator,
            ecx: self.tsc.counter_hz,
            edx: 0,
        }
    }

    fn function_16h(&self) -> CpuidResult {
        let base_mhz = if self.tsc.has_cpuid_leaf() {
            let hz = (u64::from(self.tsc.counter_hz) * u64::from(self.tsc.cpuid_numerator))
                / u64::from(self.tsc.cpuid_denominator);
            let mhz = (hz / 1_000_000).min(u64::from(u16::MAX)) as u32;
            if mhz > 0 { mhz } else { DEFAULT_BASE_FREQ_MHZ }
        } else {
            DEFAULT_BASE_FREQ_MHZ
        };
        CpuidResult {
            eax: base_mhz,
            ebx: base_mhz,
            ecx: DEFAULT_BUS_FREQ_MHZ,
            edx: 0,
        }
    }

    fn function_4000_0000h(&self) -> CpuidResult {
        if self.hide_hypervisor_bit {
            return CpuidResult::default();
        }
        CpuidResult {
            eax: 0x4000_0001,
            ebx: u32::from_le_bytes([
                HYPERVISOR_SIG[0],
                HYPERVISOR_SIG[1],
                HYPERVISOR_SIG[2],
                HYPERVISOR_SIG[3],
            ]),
            ecx: u32::from_le_bytes([
                HYPERVISOR_SIG[4],
                HYPERVISOR_SIG[5],
                HYPERVISOR_SIG[6],
                HYPERVISOR_SIG[7],
            ]),
            edx: u32::from_le_bytes([
                HYPERVISOR_SIG[8],
                HYPERVISOR_SIG[9],
                HYPERVISOR_SIG[10],
                HYPERVISOR_SIG[11],
            ]),
        }
    }

    fn function_4000_0001h(&self, leaf: u32) -> CpuidResult {
        if self.hide_hypervisor_bit {
            return CpuidResult::default();
        }
        if leaf == 0 {
            CpuidResult {
                eax: 0b0010,
                ..CpuidResult::default()
            }
        } else {
            CpuidResult::default()
        }
    }

    fn function_8000_0000h(&self) -> CpuidResult {
        CpuidResult {
            eax: 0x8000_001F,
            ebx: VENDOR_INTEL[0],
            edx: VENDOR_INTEL[1],
            ecx: VENDOR_INTEL[2],
        }
    }

    fn function_8000_0001h(&self) -> CpuidResult {
        CpuidResult {
            eax: FAMILY_IDENTIFIER,
            ebx: 0,
            ecx: (1 << 0) // LAHF/SAHF
                | (1 << 1) // CmpLegacy
                | (1 << 3) // ExtApicSpace
                | (1 << 5) // ABM (LZCNT)
                | (self.has(HostFeatures::SSE4A) << 6)
                | (1 << 8), // PREFETCHW
            edx: (1 << 0)  // FPU
                | (1 << 1)  // VME
                | (1 << 2)  // DE
                | (1 << 3)  // PSE
                | (1 << 4)  // TSC
                | (1 << 5)  // MSR
                | (1 << 6)  // PAE
                | (1 << 7)  // MCE
                | (1 << 8)  // CMPXCHG8B
                | (1 << 9)  // APIC
                | (1 << 11) // SYSCALL
                | (1 << 12) // MTRR
                | (1 << 13) // PGE
                | (1 << 14) // MCA
                | (1 << 15) // CMOV
                | (1 << 16) // PAT
                | (1 << 17) // PSE-36
                | (1 << 20) // NX
                | (1 << 22) // MMXExt
                | (1 << 23) // MMX
                | (1 << 24) // FXSR
                | (1 << 25) // FFXSR
                | (1 << 27) // RDTSCP
                | (1 << 29) // LM
                | (self.has(HostFeatures::THREE_DNOW) << 30)
                | (self.has(HostFeatures::THREE_DNOW) << 31),
        }
    }

    fn function_8000_0006h(&self) -> CpuidResult {
        CpuidResult {
            eax: 64 | (255 << 8) | (64 << 16) | (255 << 24),
            ebx: 64 | (255 << 8) | (64 << 16) | (255 << 24),
            ecx: CACHELINE_SIZE | (1 << 8) | (6 << 12) | (512 << 16),
            edx: CACHELINE_SIZE | (1 << 8) | (6 << 12) | (16 << 18),
        }
    }

    fn function_8000_0007h(&self) -> CpuidResult {
        CpuidResult {
            eax: 1 << 2,
            edx: 1 << 8, // InvariantTSC
            ..CpuidResult::default()
        }
    }

    fn function_8000_0008h(&self) -> CpuidResult {
        let cores_minus1 = self.cores.saturating_sub(1);
        let apic_id_size = (u32::BITS - cores_minus1.leading_zeros()).min(0xf);
        CpuidResult {
            eax: 48 | (48 << 8),
            ebx: self.has(HostFeatures::CLZERO),
            ecx: cores_minus1.min(0xff) | (apic_id_size << 12),
            edx: 0,
        }
    }
}

fn brand_chunk(offset: usize) -> CpuidResult {
    let s = &BRAND_STRING[offset..offset + 16];
    CpuidResult {
        eax: u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        ebx: u32::from_le_bytes([s[4], s[5], s[6], s[7]]),
        ecx: u32::from_le_bytes([s[8], s[9], s[10], s[11]]),
        edx: u32::from_le_bytes([s[12], s[13], s[14], s[15]]),
    }
}

/// CPUID helper called from JIT via HelperTable.
///
/// # Safety
///
/// `ctx` must point to a valid, aligned `GuestContext`.
/// `ctx.runtime.cpuid_table_ptr` must point to a valid `CpuidTable`.
pub unsafe extern "C" fn cross86_cpuid_helper(ctx: *mut GuestContext, _arg: u64) {
    let ctx = unsafe { &mut *ctx };
    let table = unsafe { &*(ctx.runtime.cpuid_table_ptr as *const CpuidTable) };
    let function = ctx.gpr[Gpr::Rax.index()] as u32;
    let leaf = ctx.gpr[Gpr::Rcx.index()] as u32;
    let result = table.run(function, leaf);
    ctx.gpr[Gpr::Rax.index()] = result.eax as u64;
    ctx.gpr[Gpr::Rbx.index()] = result.ebx as u64;
    ctx.gpr[Gpr::Rcx.index()] = result.ecx as u64;
    ctx.gpr[Gpr::Rdx.index()] = result.edx as u64;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_table() -> CpuidTable {
        CpuidTable::new(HostFeatures::empty(), 1, TscClock::raw())
    }

    #[test]
    fn vendor_string_correct() {
        let table = default_table();
        let r = table.run(0, 0);
        let mut buf = [0u8; 12];
        buf[0..4].copy_from_slice(&r.ebx.to_le_bytes());
        buf[4..8].copy_from_slice(&r.edx.to_le_bytes());
        buf[8..12].copy_from_slice(&r.ecx.to_le_bytes());
        assert_eq!(&buf, b"GenuineIntel");
    }

    #[test]
    fn invariant_tsc_bit_set() {
        let table = default_table();
        let r = table.run(0x8000_0007, 0);
        assert_ne!(r.edx & (1 << 8), 0);
    }

    #[test]
    fn rdtscp_supported() {
        let table = default_table();
        let r = table.run(0x8000_0001, 0);
        assert_ne!(r.edx & (1 << 27), 0);
    }

    #[test]
    fn tsc_frequency_reported() {
        let tsc = TscClock::from_cpuid_ratio(24_000_000, 1, 64);
        let table = CpuidTable::new(HostFeatures::empty(), 1, tsc);
        let r = table.run(0x15, 0);
        assert_eq!(r.eax, 1);
        assert_eq!(r.ebx, 64);
        assert_eq!(r.ecx, 24_000_000);
    }

    #[test]
    fn tsc_frequency_uses_calibrated_ratio() {
        let tsc = TscClock::calibrated(24_000_000, TscClock::DEFAULT_GUEST_HZ);
        let table = CpuidTable::new_with_overrides(
            HostFeatures::empty(),
            CpuidFeatureOverrides::none(),
            1,
            tsc,
        );
        let r = table.run(0x15, 0);
        assert_eq!(r.eax, 3);
        assert_eq!(r.ebx, 125);
        assert_eq!(r.ecx, 24_000_000);
    }

    #[test]
    fn raw_tsc_frequency_reports_one_to_one_counter_ratio() {
        let tsc = TscClock::calibrated(24_000_000, 24_000_000);
        let table = CpuidTable::new(HostFeatures::empty(), 1, tsc);
        let r = table.run(0x15, 0);
        assert_eq!(r.eax, 1);
        assert_eq!(r.ebx, 1);
        assert_eq!(r.ecx, 24_000_000);
    }

    #[test]
    fn leaf_0_advertises_leaf_16() {
        let table = default_table();
        assert!(table.run(0x00, 0).eax >= 0x16);
    }

    #[test]
    fn leaf_16_reports_frequency_from_tsc_clock() {
        let cases = [
            (
                TscClock::calibrated(24_000_000, TscClock::DEFAULT_GUEST_HZ),
                1000,
            ),
            (
                TscClock::scaled_minimum(24_000_000, TscClock::DEFAULT_GUEST_HZ),
                1536,
            ),
            (TscClock::from_cpuid_ratio(24_000_000, 1, 200), 4800),
            (TscClock::raw(), DEFAULT_BASE_FREQ_MHZ),
            (
                TscClock::from_cpuid_ratio(500_000, 1, 1),
                DEFAULT_BASE_FREQ_MHZ,
            ),
            (
                TscClock::from_cpuid_ratio(u32::MAX, 1, u32::MAX),
                u32::from(u16::MAX),
            ),
        ];

        for (tsc, expected_mhz) in cases {
            let table = CpuidTable::new(HostFeatures::empty(), 1, tsc);
            let r = table.run(0x16, 0);
            assert_eq!(r.eax, expected_mhz, "tsc={tsc:?}");
            assert_eq!(r.ebx, expected_mhz, "tsc={tsc:?}");
            assert_eq!(r.ecx, DEFAULT_BUS_FREQ_MHZ, "tsc={tsc:?}");
            assert_eq!(r.edx, 0, "tsc={tsc:?}");
            assert_eq!(r.eax >> 16, 0);
            assert_eq!(r.ebx >> 16, 0);
            assert_eq!(r.ecx >> 16, 0);
            assert!(r.eax > 0 && r.ebx >= r.eax && r.ecx > 0);
        }
    }

    #[test]
    fn leaf_4_subleaf_3_l3_cache_parameters_are_valid() {
        let table = default_table();
        let l3 = table.run(0x04, 3);
        let line_size = (l3.ebx & 0xfff) + 1;
        let partitions = ((l3.ebx >> 12) & 0x3ff) + 1;
        let ways = ((l3.ebx >> 22) & 0x3ff) + 1;
        let sets = l3.ecx + 1;
        let total_bytes =
            u64::from(ways) * u64::from(partitions) * u64::from(line_size) * u64::from(sets);

        assert_eq!(line_size, CACHELINE_SIZE);
        assert_eq!(partitions, 1);
        assert_eq!(ways, 8);
        assert_eq!(sets, 0x4000);
        assert!(sets.is_power_of_two());
        assert!(total_bytes.is_power_of_two());
        assert_eq!(total_bytes, 8 * 1024 * 1024);

        let ext6 = table.run(0x8000_0006, 0);
        assert_eq!(ext6.edx & 0xff, line_size);
        assert_eq!(u64::from(ext6.edx >> 18) * 512 * 1024, total_bytes);
    }

    #[test]
    fn small_tsc_frequency_reports_power_of_two_scale() {
        let tsc = TscClock::scaled_minimum(24_000_000, TscClock::DEFAULT_GUEST_HZ);
        let table = CpuidTable::new(HostFeatures::empty(), 1, tsc);
        let r = table.run(0x15, 0);
        assert_eq!(r.eax, 1);
        assert_eq!(r.ebx, 64);
        assert_eq!(r.ecx, 24_000_000);
    }

    #[test]
    fn hypervisor_signature() {
        let table = default_table();
        let leaf1 = table.run(1, 0);
        assert_ne!(leaf1.ecx & (1 << 31), 0);

        let r = table.run(0x4000_0000, 0);
        assert_eq!(r.eax, 0x4000_0001);
        let mut sig = [0u8; 12];
        sig[0..4].copy_from_slice(&r.ebx.to_le_bytes());
        sig[4..8].copy_from_slice(&r.ecx.to_le_bytes());
        sig[8..12].copy_from_slice(&r.edx.to_le_bytes());
        assert_eq!(&sig, b"CRS86CRS86\x00\x00");

        let features = table.run(0x4000_0001, 0);
        assert_eq!(features.eax, 0b0010);
    }

    #[test]
    fn unknown_leaf_returns_zero() {
        let table = default_table();
        let r = table.run(0x1234, 0);
        assert_eq!(r.eax, 0);
        assert_eq!(r.ebx, 0);
        assert_eq!(r.ecx, 0);
        assert_eq!(r.edx, 0);
    }

    #[test]
    fn leaf_1_htt_marks_logical_processor_count_valid() {
        for cores in [1, 9] {
            let table = CpuidTable::new(HostFeatures::empty(), cores, TscClock::raw());
            let leaf1 = table.run(1, 0);
            assert_ne!(leaf1.edx & (1 << 28), 0);
            assert_eq!((leaf1.ebx >> 16) & 0xff, cores);
        }
    }

    #[test]
    fn extended_topology_reports_nc_and_apic_id_size() {
        for (cores, nc, apic_id_size) in [
            (0, 0, 0),
            (1, 0, 0),
            (2, 1, 1),
            (4, 3, 2),
            (8, 7, 3),
            (9, 8, 4),
            (16, 15, 4),
            (256, 255, 8),
            (257, 255, 9),
        ] {
            let table = CpuidTable::new(HostFeatures::empty(), cores, TscClock::raw());
            let ecx = table.run(0x8000_0008, 0).ecx;
            assert_eq!(ecx & 0xff, nc, "cores={cores}");
            assert_eq!((ecx >> 12) & 0xf, apic_id_size, "cores={cores}");
        }
    }

    #[test]
    fn topology_counts_saturate_at_their_cpuid_field_widths() {
        let table = CpuidTable::new(HostFeatures::empty(), u32::MAX, TscClock::raw());
        let leaf1 = table.run(0x01, 0);
        assert_eq!((leaf1.ebx >> 16) & 0xff, 0xff);
        assert_eq!(leaf1.ebx >> 24, 0);

        let cache = table.run(0x04, 0);
        assert_eq!(cache.eax >> 26, 0x3f);
        let shared_cache = table.run(0x04, 3);
        assert_eq!((shared_cache.eax >> 14) & 0xfff, 0xfff);
        assert_eq!(shared_cache.eax >> 26, 0x3f);

        assert_eq!(table.run(0x8000_0008, 0).ecx, (0xf << 12) | 0xff);
    }

    #[test]
    fn avx_features_propagate() {
        let table = CpuidTable::new(HostFeatures::AVX, 1, TscClock::raw());
        let r = table.run(1, 0);
        assert_ne!(r.ecx & (1 << 28), 0); // AVX
        assert_eq!(r.ecx & (1 << 12), 0); // FMA3 requires HostFeatures::FMA3
        let r = table.run(7, 0);
        assert_ne!(r.ebx & (1 << 5), 0); // AVX2

        let r = table.run(0x8000_0001, 0);
        assert_ne!(r.edx & (1 << 24), 0); // FXSR
        assert_ne!(r.edx & (1 << 25), 0); // FFXSR
    }

    #[test]
    fn fma3_feature_propagates_with_avx() {
        let table = CpuidTable::new(HostFeatures::AVX | HostFeatures::FMA3, 1, TscClock::raw());
        let r = table.run(1, 0);
        assert_ne!(r.ecx & (1 << 28), 0); // AVX
        assert_ne!(r.ecx & (1 << 12), 0); // FMA3
    }

    #[test]
    fn fma3_feature_requires_avx() {
        let table = CpuidTable::new(HostFeatures::FMA3, 1, TscClock::raw());
        let r = table.run(1, 0);
        assert_eq!(r.ecx & (1 << 28), 0); // AVX
        assert_eq!(r.ecx & (1 << 12), 0); // FMA3
    }

    #[test]
    fn brand_string_starts_with_cross86() {
        let table = default_table();
        let r = table.run(0x8000_0002, 0);
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&r.eax.to_le_bytes());
        buf[4..8].copy_from_slice(&r.ebx.to_le_bytes());
        buf[8..12].copy_from_slice(&r.ecx.to_le_bytes());
        buf[12..16].copy_from_slice(&r.edx.to_le_bytes());
        assert!(buf.starts_with(b"cross86 "));
    }

    #[test]
    fn aes_feature_propagates() {
        let table = CpuidTable::new(HostFeatures::AES, 1, TscClock::raw());
        let r = table.run(1, 0);
        assert_ne!(r.ecx & (1 << 25), 0);
    }

    #[test]
    fn vaes_feature_requires_aes_and_avx() {
        let table = CpuidTable::new(HostFeatures::AES | HostFeatures::AVX, 1, TscClock::raw());
        let r = table.run(7, 0);
        assert_ne!(r.ecx & (1 << 9), 0);

        let table = CpuidTable::new(HostFeatures::AES, 1, TscClock::raw());
        let r = table.run(7, 0);
        assert_eq!(r.ecx & (1 << 9), 0);

        let table = CpuidTable::new(HostFeatures::AVX, 1, TscClock::raw());
        let r = table.run(7, 0);
        assert_eq!(r.ecx & (1 << 9), 0);
    }

    #[test]
    fn f16c_feature_requires_avx_and_fp16() {
        let table = CpuidTable::new(HostFeatures::AVX | HostFeatures::FP16, 1, TscClock::raw());
        assert_ne!(table.run(1, 0).ecx & (1 << 29), 0);

        for features in [HostFeatures::AVX, HostFeatures::FP16] {
            let table = CpuidTable::new(features, 1, TscClock::raw());
            assert_eq!(table.run(1, 0).ecx & (1 << 29), 0);
        }
    }

    #[test]
    fn random_features_are_advertised_independently() {
        let table = CpuidTable::new(HostFeatures::RDRAND, 1, TscClock::raw());
        assert_ne!(table.run(1, 0).ecx & (1 << 30), 0);
        assert_eq!(table.run(7, 0).ebx & (1 << 18), 0);

        let table = CpuidTable::new(HostFeatures::RDSEED, 1, TscClock::raw());
        assert_eq!(table.run(1, 0).ecx & (1 << 30), 0);
        assert_ne!(table.run(7, 0).ebx & (1 << 18), 0);

        let table = CpuidTable::new(HostFeatures::NATIVE_RNG, 1, TscClock::raw());
        assert_eq!(table.run(1, 0).ecx & (1 << 30), 0);
        assert_eq!(table.run(7, 0).ebx & (1 << 18), 0);
    }

    #[test]
    fn sha_feature_propagates() {
        let table = CpuidTable::new(HostFeatures::SHA, 1, TscClock::raw());
        let r = table.run(7, 0);
        assert_ne!(r.ebx & (1 << 29), 0);
    }

    #[test]
    fn bmi1_feature_propagates_without_avx() {
        let table = CpuidTable::new(HostFeatures::BMI1, 1, TscClock::raw());
        let r = table.run(7, 0);
        assert_ne!(r.ebx & (1 << 3), 0);
        assert_eq!(r.ebx & (1 << 5), 0);
        assert_eq!(r.ebx & (1 << 8), 0);
    }

    #[test]
    fn bmi2_feature_propagates_without_avx() {
        let table = CpuidTable::new(HostFeatures::BMI2, 1, TscClock::raw());
        let r = table.run(7, 0);
        assert_ne!(r.ebx & (1 << 8), 0);
        assert_eq!(r.ebx & (1 << 5), 0);
        assert_eq!(r.ebx & (1 << 3), 0);
    }

    #[test]
    fn clzero_feature_propagates() {
        let table = CpuidTable::new(HostFeatures::CLZERO, 1, TscClock::raw());
        let r = table.run(0x8000_0008, 0);
        assert_ne!(r.ebx & 1, 0);
    }

    #[test]
    fn three_dnow_feature_propagates() {
        let table = CpuidTable::new(HostFeatures::THREE_DNOW, 1, TscClock::raw());
        let r = table.run(0x8000_0001, 0);
        assert_ne!(r.edx & (1 << 30), 0);
        assert_ne!(r.edx & (1 << 31), 0);
    }

    #[test]
    fn adx_is_advertised_to_guests() {
        let table = CpuidTable::new(HostFeatures::empty(), 1, TscClock::raw());
        assert_ne!(table.run(7, 0).ebx & (1 << 19), 0);
    }

    #[test]
    fn serialize_is_advertised_only_on_leaf_7_subleaf_zero() {
        let table = default_table();
        assert_ne!(table.run(7, 0).edx & (1 << 14), 0);
        assert_eq!(table.run(7, 1).edx & (1 << 14), 0);
    }

    #[test]
    fn xgetbv_value_follows_osxsave_exposure() {
        let baseline = CpuidTable::new(HostFeatures::empty(), 1, TscClock::raw());
        assert_eq!(baseline.xgetbv_xcr0(), 0);

        let avx = CpuidTable::new(HostFeatures::AVX, 1, TscClock::raw());
        assert_eq!(avx.xgetbv_xcr0(), 0b111);
    }

    #[test]
    fn guest_feature_overrides_clear_fixed_sse_bits() {
        let overrides = CpuidFeatureOverrides::parse(b"-SSSE3,-SSE4.1,-SSE2").unwrap();
        let table =
            CpuidTable::new_with_overrides(HostFeatures::empty(), overrides, 1, TscClock::raw());
        let r = table.run(1, 0);
        assert_eq!(r.ecx & (1 << 9), 0);
        assert_eq!(r.ecx & (1 << 19), 0);
        assert_eq!(r.edx & (1 << 26), 0);
        assert_ne!(r.edx & (1 << 25), 0);
    }

    #[test]
    fn guest_feature_overrides_clear_avx_without_hiding_xsave() {
        let overrides = CpuidFeatureOverrides::parse(b"-AVX").unwrap();
        let table = CpuidTable::new_with_overrides(
            HostFeatures::AES
                | HostFeatures::AVX
                | HostFeatures::FMA3
                | HostFeatures::FP16
                | HostFeatures::PCLMULQDQ,
            overrides,
            1,
            TscClock::raw(),
        );
        let leaf1 = table.run(1, 0);
        assert_eq!(leaf1.ecx & (1 << 12), 0);
        assert_ne!(leaf1.ecx & (1 << 26), 0);
        assert_ne!(leaf1.ecx & (1 << 27), 0);
        assert_eq!(leaf1.ecx & (1 << 28), 0);
        assert_eq!(leaf1.ecx & (1 << 29), 0);

        let leaf7 = table.run(7, 0);
        assert_eq!(leaf7.ebx & (1 << 5), 0);
        assert_eq!(leaf7.ecx & (1 << 9), 0);
        assert_eq!(leaf7.ecx & (1 << 10), 0);

        let leaf0d = table.run(0x0d, 0);
        assert_eq!(leaf0d.eax & (1 << 2), 0);
        assert_eq!(leaf0d.ebx, 0x240);
        assert_eq!(leaf0d.ecx, 0x240);
        let leaf0d2 = table.run(0x0d, 2);
        assert_eq!(leaf0d2.eax, 0);
        assert_eq!(leaf0d2.ebx, 0);
        assert_eq!(leaf0d2.ecx, 0);
        assert_eq!(leaf0d2.edx, 0);
        assert_eq!(table.xcr0(), 0b011);
        assert_eq!(table.xgetbv_xcr0(), 0b011);
    }

    #[test]
    fn guest_feature_overrides_clear_avx2_without_hiding_avx() {
        let overrides = CpuidFeatureOverrides::parse(b"-AVX2").unwrap();
        let table =
            CpuidTable::new_with_overrides(HostFeatures::AVX, overrides, 1, TscClock::raw());

        let leaf1 = table.run(1, 0);
        assert_ne!(leaf1.ecx & (1 << 28), 0);
        let leaf7 = table.run(7, 0);
        assert_eq!(leaf7.ebx & (1 << 5), 0);
    }

    #[test]
    fn xsave_extensions_stay_hidden_until_their_write_elision_is_exact() {
        let table = CpuidTable::new(HostFeatures::AVX, 1, TscClock::raw());
        assert_eq!(table.run(0x0d, 1).eax, 0);
        assert_eq!(table.run(0x0d, 1).ebx, 0x340);
        assert_eq!(table.run(0x0d, 0).eax, 0b111);
    }

    #[test]
    fn guest_feature_overrides_clear_fma3_without_hiding_avx() {
        let overrides = CpuidFeatureOverrides::parse(b"-FMA3").unwrap();
        let table = CpuidTable::new_with_overrides(
            HostFeatures::AVX | HostFeatures::FMA3,
            overrides,
            1,
            TscClock::raw(),
        );

        let leaf1 = table.run(1, 0);
        assert_eq!(leaf1.ecx & (1 << 12), 0);
        assert_ne!(leaf1.ecx & (1 << 28), 0);
    }

    #[test]
    fn guest_feature_overrides_clear_vaes_without_hiding_aes_or_avx() {
        let overrides = CpuidFeatureOverrides::parse(b"-VAES").unwrap();
        let table = CpuidTable::new_with_overrides(
            HostFeatures::AES | HostFeatures::AVX,
            overrides,
            1,
            TscClock::raw(),
        );

        let leaf1 = table.run(1, 0);
        assert_ne!(leaf1.ecx & (1 << 25), 0);
        assert_ne!(leaf1.ecx & (1 << 28), 0);
        let leaf7 = table.run(7, 0);
        assert_eq!(leaf7.ecx & (1 << 9), 0);
    }

    #[test]
    fn guest_feature_overrides_clear_vpclmulqdq_without_hiding_avx() {
        let overrides = CpuidFeatureOverrides::parse(b"-PCLMULQDQ").unwrap();
        let table = CpuidTable::new_with_overrides(
            HostFeatures::AVX | HostFeatures::PCLMULQDQ,
            overrides,
            1,
            TscClock::raw(),
        );

        let leaf1 = table.run(1, 0);
        assert_eq!(leaf1.ecx & (1 << 1), 0);
        assert_ne!(leaf1.ecx & (1 << 28), 0);
        let leaf7 = table.run(7, 0);
        assert_ne!(leaf7.ebx & (1 << 5), 0);
        assert_eq!(leaf7.ecx & (1 << 10), 0);
    }

    #[test]
    fn guest_feature_overrides_clear_mmx_bits() {
        let overrides = CpuidFeatureOverrides::parse(b"-MMX,-MMXExt").unwrap();
        let table =
            CpuidTable::new_with_overrides(HostFeatures::empty(), overrides, 1, TscClock::raw());
        let leaf1 = table.run(1, 0);
        let leaf80000001 = table.run(0x8000_0001, 0);
        assert_eq!(leaf1.edx & (1 << 23), 0);
        assert_eq!(leaf80000001.edx & (1 << 22), 0);
        assert_eq!(leaf80000001.edx & (1 << 23), 0);
    }

    #[test]
    fn hide_hypervisor_bit() {
        let mut table = default_table();
        assert_ne!(table.run(1, 0).ecx & (1 << 31), 0);
        assert_ne!(table.run(0x4000_0000, 0).eax, 0);
        assert_ne!(table.run(0x4000_0001, 0).eax, 0);

        table.set_hide_hypervisor_bit(true);

        let leaf1 = table.run(1, 0);
        assert_eq!(leaf1.ecx & (1 << 31), 0);

        let leaf4000_0000 = table.run(0x4000_0000, 0);
        assert_eq!(leaf4000_0000.eax, 0);
        assert_eq!(leaf4000_0000.ebx, 0);
        assert_eq!(leaf4000_0000.ecx, 0);
        assert_eq!(leaf4000_0000.edx, 0);

        let leaf4000_0001 = table.run(0x4000_0001, 0);
        assert_eq!(leaf4000_0001.eax, 0);
        assert_eq!(leaf4000_0001.ebx, 0);
        assert_eq!(leaf4000_0001.ecx, 0);
        assert_eq!(leaf4000_0001.edx, 0);
    }
}
