#![allow(missing_docs)]

use bitflags::bitflags;
use iced_x86::Mnemonic;

impl HostFeatures {
    pub(crate) fn allows_instruction(self, mnemonic: Mnemonic) -> bool {
        let required = match mnemonic {
            Mnemonic::Aesdec
            | Mnemonic::Aesdeclast
            | Mnemonic::Aesenc
            | Mnemonic::Aesenclast
            | Mnemonic::Aesimc
            | Mnemonic::Aeskeygenassist
            | Mnemonic::Vaesdec
            | Mnemonic::Vaesdeclast
            | Mnemonic::Vaesenc
            | Mnemonic::Vaesenclast
            | Mnemonic::Vaesimc
            | Mnemonic::Vaeskeygenassist => Self::AES,
            Mnemonic::Pclmulqdq | Mnemonic::Vpclmulqdq => Self::PCLMULQDQ,
            Mnemonic::Sha1msg1
            | Mnemonic::Sha1msg2
            | Mnemonic::Sha1nexte
            | Mnemonic::Sha1rnds4
            | Mnemonic::Sha256msg1
            | Mnemonic::Sha256msg2
            | Mnemonic::Sha256rnds2 => Self::SHA,
            _ => Self::empty(),
        };
        self.contains(required)
    }
}

macro_rules! define_host_features {
    ($( $flag:ident = $bits:expr; )+) => {
        bitflags! {
            #[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
            #[allow(missing_docs)]
            pub struct HostFeatures: u64 {
                $(
                    const $flag = $bits;
                )+
            }
        }

        impl HostFeatures {
            #[inline]
            pub fn each_flag<F>(&self, mut visit: F)
            where
                F: FnMut(&'static str, bool),
            {
                $(
                    visit(stringify!($flag), self.contains(Self::$flag));
                )+
            }

            /// Look up a single flag by exact name (e.g. `"RCPC"`).
            #[must_use]
            pub fn flag_by_name(name: &str) -> Option<Self> {
                $(
                    if name == stringify!($flag) {
                        return Some(Self::$flag);
                    }
                )+
                None
            }
        }
    };
}

define_host_features! {
    // --- Codegen / memory-ordering features ---
    RCPC             = 1 << 0;   // FEAT_LRCPC
    RCPC2            = 1 << 1;   // FEAT_LRCPC2 (LDAPUR imm9, TSO loads)
    LSE              = 1 << 2;   // FEAT_LSE (atomics)
    LSE2             = 1 << 3;   // FEAT_LSE2 (unaligned atomics)
    RCPC3            = 1 << 4;   // FEAT_LRCPC3
    ECV              = 1 << 5;   // FEAT_ECV (CNTVCTSS_EL0)

    // --- Codegen optimization features ---
    CSSC             = 1 << 6;   // FEAT_CSSC (abs, cnt, smax, smin, umax, umin scalar)
    FCMA             = 1 << 7;   // FEAT_FCMA (complex multiply-accumulate)
    FLAGM            = 1 << 8;   // FEAT_FlagM (CFINV, RMIF, SETF8/16)
    FLAGM2           = 1 << 9;   // FEAT_FlagM2 (AXFLAG, XAFLAG)
    AFP              = 1 << 10;  // FEAT_AFP (alternate floating-point)
    RPRES            = 1 << 11;  // FEAT_RPRES (increased reciprocal/rsqrt precision)
    FRINTTS          = 1 << 12;
    CACHE_MAINTENANCE = 1 << 17;
    NATIVE_RNG        = 1 << 18;
    AVOID_LDAPUR      = 1 << 36;
    USCAT             = 1 << 37;

    // --- SVE features ---
    SVE128           = 1 << 14;  // FEAT_SVE2, VL >= 128
    SVE256           = 1 << 15;  // FEAT_SVE2, VL >= 256
    SVE_BITPERM      = 1 << 16;  // FEAT_SVE_BitPerm

    // --- CPUID-visible features (mapped from ARM64 host capabilities) ---
    AES              = 1 << 20;  // FEAT_AES → x86 AESNI
    PCLMULQDQ        = 1 << 21;  // FEAT_PMULL → x86 PCLMULQDQ
    CRC32            = 1 << 22;  // FEAT_CRC32 → x86 SSE4.2
    SHA              = 1 << 23;  // FEAT_SHA1+SHA2 → x86 SHA
    RDRAND           = 1 << 24;  // x86 RDRAND available to the guest
    AVX              = 1 << 25;  // x86 AVX/VEX lowering available on the current host profile
    SSE4A            = 1 << 26;  // x86 SSE4a
    THREE_DNOW       = 1 << 27;  // x86 3DNow!
    CLZERO           = 1 << 28;  // DC ZVA matches 64-byte cacheline → x86 CLZERO
    WFXT             = 1 << 29;  // FEAT_WFxT → x86 WAITPKG
    AES256           = 1 << 30;  // AVX + AES → x86 VAES (256-bit)
    BMI1             = 1 << 31;  // x86 BMI1 scalar bit-manipulation
    BMI2             = 1 << 32;  // x86 BMI2 scalar bit-manipulation
    FMA3             = 1 << 33;  // x86 FMA3 lowering available
    FP16             = 1 << 34;  // FEAT_FP16 vector arithmetic → x86 F16C
    RDSEED           = 1 << 35;  // x86 RDSEED available to the guest
}

impl HostFeatures {
    /// Features guaranteed by the minimum supported host CPU profile.
    pub const REQUIRED: Self = Self::LSE;

    /// Code generation preferences for an Arm CPU implementer and part number.
    #[must_use]
    pub const fn for_cpu(implementer: u32, part: u32) -> Self {
        // Arm erratum 3877900: LDAPUR uses stronger ordering on these cores.
        // LDAPR is unaffected; RCPC2 stores can still use their immediate offset.
        // Cortex-X3/X4/X925, Neoverse V2/V3AE/V3, and C1-Ultra/Premium.
        if implementer == 0x41
            && matches!(
                part,
                0xd4e | 0xd4f | 0xd82 | 0xd83 | 0xd84 | 0xd85 | 0xd8c | 0xd90
            )
        {
            Self::AVOID_LDAPUR
        } else {
            Self::empty()
        }
    }

    /// Reads CPU preferences from Linux CPU information, including mixed clusters.
    /// Missing or incomplete CPU records return `None`, not an unaffected CPU.
    #[must_use]
    pub fn cpu_tuning(info: &str) -> Option<Self> {
        let mut features = Self::empty();
        let mut found = false;
        for cpu in info.split("\n\n") {
            let mut implementer = None;
            let mut part = None;
            let mut cpu_record = false;
            for line in cpu.lines() {
                let Some((name, value)) = line.split_once(':') else {
                    continue;
                };
                let field = match name.trim() {
                    "CPU implementer" => &mut implementer,
                    "CPU part" => &mut part,
                    "processor" => {
                        cpu_record = true;
                        continue;
                    }
                    _ => continue,
                };
                cpu_record = true;
                *field = value
                    .trim()
                    .strip_prefix("0x")
                    .and_then(|value| u32::from_str_radix(value, 16).ok());
            }
            if cpu_record {
                features |= Self::for_cpu(implementer?, part?);
                found = true;
            }
        }
        found.then_some(features)
    }
}

#[cfg(test)]
mod tests {
    use super::HostFeatures;

    #[test]
    fn cpu_tuning_checks_all_clusters_and_distinguishes_missing_data() {
        let little = "processor : 0\nCPU implementer : 0x41\nCPU part : 0xd80\n";
        let big = "processor : 7\nCPU implementer : 0x41\nCPU part : 0xd82\n";
        assert_eq!(
            HostFeatures::cpu_tuning(little),
            Some(HostFeatures::empty())
        );
        assert_eq!(
            HostFeatures::cpu_tuning(&alloc::format!("{little}\n{big}")),
            Some(HostFeatures::AVOID_LDAPUR)
        );
        assert_eq!(
            HostFeatures::cpu_tuning("CPU implementer : 0x61\nCPU part : 0xd82\n"),
            Some(HostFeatures::empty())
        );
        assert_eq!(HostFeatures::cpu_tuning(""), None);
        assert_eq!(
            HostFeatures::cpu_tuning("CPU implementer : 0x41\nCPU part : invalid\n"),
            None
        );
        assert_eq!(
            HostFeatures::cpu_tuning(&alloc::format!("{little}\nprocessor : 7\n")),
            None
        );
    }
}
