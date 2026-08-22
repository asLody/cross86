#![allow(missing_docs)]

use bitflags::bitflags;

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
            pub fn each_flag_name<F>(mut visit: F)
            where
                F: FnMut(&'static str),
            {
                $(
                    visit(stringify!($flag));
                )+
            }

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
    FRINTTS          = 1 << 12;  // FEAT_FRINTTS (FRINT32Z etc.)
    FLOAT_EXCEPTIONS = 1 << 13;  // Host supports FP exception trapping via FPCR
    CACHE_MAINTENANCE = 1 << 17; // EL0 may execute DC CVAC/CIVAC
    NATIVE_RNG        = 1 << 18; // FEAT_RNDR code generation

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
}
