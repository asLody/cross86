//! Feature negotiation for the x86 reference harness.

use backend_aarch64::HostFeatures;
use core::fmt;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct X86Features(u64);

impl X86Features {
    pub const POPCNT: Self = Self(1 << 0);
    pub const LZCNT: Self = Self(1 << 1);
    pub const BMI1: Self = Self(1 << 2);
    pub const SSE42: Self = Self(1 << 3);
    pub const ADX: Self = Self(1 << 4);
    pub const PREFETCHW: Self = Self(1 << 5);
    pub const PREFETCHWT1: Self = Self(1 << 6);
    pub const CLFLUSHOPT: Self = Self(1 << 7);
    pub const CLWB: Self = Self(1 << 8);
    pub const CET_IBT: Self = Self(1 << 9);
    pub const BMI2: Self = Self(1 << 10);
    pub const MOVBE: Self = Self(1 << 11);
    pub const XGETBV: Self = Self(1 << 12);
    pub const RDPID: Self = Self(1 << 13);
    pub const FSGSBASE: Self = Self(1 << 14);
    pub const WAITPKG: Self = Self(1 << 15);
    pub const PCLMULQDQ: Self = Self(1 << 16);
    pub const AES: Self = Self(1 << 17);
    pub const SHA: Self = Self(1 << 18);
    pub const AVX: Self = Self(1 << 19);
    pub const SSE4A: Self = Self(1 << 20);
    pub const THREE_DNOW: Self = Self(1 << 21);
    pub const FMA3: Self = Self(1 << 22);
    pub const F16C: Self = Self(1 << 23);

    pub const fn empty() -> Self {
        Self(0)
    }

    pub const fn all_known() -> Self {
        Self(
            Self::POPCNT.0
                | Self::LZCNT.0
                | Self::BMI1.0
                | Self::SSE42.0
                | Self::ADX.0
                | Self::PREFETCHW.0
                | Self::PREFETCHWT1.0
                | Self::CLFLUSHOPT.0
                | Self::CLWB.0
                | Self::CET_IBT.0
                | Self::BMI2.0
                | Self::MOVBE.0
                | Self::XGETBV.0
                | Self::RDPID.0
                | Self::FSGSBASE.0
                | Self::WAITPKG.0
                | Self::PCLMULQDQ.0
                | Self::AES.0
                | Self::SHA.0
                | Self::AVX.0
                | Self::SSE4A.0
                | Self::THREE_DNOW.0
                | Self::FMA3.0
                | Self::F16C.0,
        )
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    pub const fn bits(self) -> u64 {
        self.0
    }

    pub fn from_probe_output(s: &str) -> Option<Self> {
        let s = s.trim();
        let bits = if let Some(rest) = s.strip_prefix("0x") {
            u64::from_str_radix(rest, 16).ok()?
        } else {
            s.parse::<u64>().ok()?
        };
        Some(Self(bits))
    }

    pub fn display_names(self) -> impl fmt::Display {
        struct Names(X86Features);

        impl fmt::Display for Names {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                let features = [
                    (X86Features::POPCNT, "popcnt"),
                    (X86Features::LZCNT, "lzcnt"),
                    (X86Features::BMI1, "bmi1"),
                    (X86Features::SSE42, "sse4.2"),
                    (X86Features::ADX, "adx"),
                    (X86Features::PREFETCHW, "prefetchw"),
                    (X86Features::PREFETCHWT1, "prefetchwt1"),
                    (X86Features::CLFLUSHOPT, "clflushopt"),
                    (X86Features::CLWB, "clwb"),
                    (X86Features::CET_IBT, "cet-ibt"),
                    (X86Features::BMI2, "bmi2"),
                    (X86Features::MOVBE, "movbe"),
                    (X86Features::XGETBV, "xgetbv"),
                    (X86Features::RDPID, "rdpid"),
                    (X86Features::FSGSBASE, "fsgsbase"),
                    (X86Features::WAITPKG, "waitpkg"),
                    (X86Features::PCLMULQDQ, "pclmulqdq"),
                    (X86Features::AES, "aes"),
                    (X86Features::SHA, "sha"),
                    (X86Features::AVX, "avx"),
                    (X86Features::SSE4A, "sse4a"),
                    (X86Features::THREE_DNOW, "3dnow"),
                    (X86Features::FMA3, "fma3"),
                    (X86Features::F16C, "f16c"),
                ];
                let mut first = true;
                for (flag, name) in features {
                    if self.0.contains(flag) {
                        if !first {
                            write!(f, ",")?;
                        }
                        first = false;
                        write!(f, "{name}")?;
                    }
                }
                if first {
                    write!(f, "baseline")?;
                }
                Ok(())
            }
        }

        Names(self)
    }

    pub fn from_cross86_host_features(host: HostFeatures) -> Self {
        let mut features = Self::empty();

        features.0 |= Self::POPCNT.0;
        features.0 |= Self::LZCNT.0;
        features.0 |= Self::ADX.0;
        features.0 |= Self::PREFETCHW.0;
        features.0 |= Self::PREFETCHWT1.0;
        features.0 |= Self::CLFLUSHOPT.0;
        features.0 |= Self::CLWB.0;
        features.0 |= Self::MOVBE.0;
        features.0 |= Self::RDPID.0;
        features.0 |= Self::FSGSBASE.0;
        features.0 |= Self::SSE4A.0;
        features.0 |= Self::THREE_DNOW.0;

        if host.contains(HostFeatures::WFXT) {
            features.0 |= Self::WAITPKG.0;
        }
        if host.contains(HostFeatures::CRC32) {
            features.0 |= Self::SSE42.0;
        }
        if host.contains(HostFeatures::BMI1) {
            features.0 |= Self::BMI1.0;
        }
        if host.contains(HostFeatures::BMI2) {
            features.0 |= Self::BMI2.0;
        }
        if host.contains(HostFeatures::AVX) {
            features.0 |= Self::XGETBV.0;
            features.0 |= Self::AVX.0;
            if host.contains(HostFeatures::FMA3) {
                features.0 |= Self::FMA3.0;
            }
            if host.contains(HostFeatures::FP16) {
                features.0 |= Self::F16C.0;
            }
        }
        if host.contains(HostFeatures::PCLMULQDQ) {
            features.0 |= Self::PCLMULQDQ.0;
        }
        if host.contains(HostFeatures::AES) {
            features.0 |= Self::AES.0;
        }
        if host.contains(HostFeatures::SHA) {
            features.0 |= Self::SHA.0;
        }

        features
    }
}

pub fn cross86_runtime_features() -> X86Features {
    X86Features::from_cross86_host_features(isa_tests::detect::detect_host_features())
}

impl core::ops::BitOr for X86Features {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl core::ops::BitAnd for X86Features {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl core::ops::BitAndAssign for X86Features {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

impl core::ops::BitOrAssign for X86Features {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

#[cfg(test)]
mod tests {
    use backend_aarch64::HostFeatures;

    use super::X86Features;

    #[test]
    fn parses_hex_probe_output() {
        let features = X86Features::from_probe_output("0x0000000000070013").unwrap();
        assert!(features.contains(X86Features::POPCNT));
        assert!(features.contains(X86Features::LZCNT));
        assert!(!features.contains(X86Features::BMI1));
        assert!(features.contains(X86Features::ADX));
        assert!(features.contains(X86Features::PCLMULQDQ));
        assert!(features.contains(X86Features::AES));
        assert!(features.contains(X86Features::SHA));
        assert!(!features.contains(X86Features::FMA3));
    }

    #[test]
    fn cross86_feature_mapping_matches_host_feature_gates() {
        let baseline = X86Features::from_cross86_host_features(HostFeatures::empty());
        assert!(baseline.contains(X86Features::POPCNT));
        assert!(baseline.contains(X86Features::LZCNT));
        assert!(baseline.contains(X86Features::ADX));
        assert!(baseline.contains(X86Features::MOVBE));
        assert!(baseline.contains(X86Features::FSGSBASE));
        assert!(baseline.contains(X86Features::SSE4A));
        assert!(baseline.contains(X86Features::THREE_DNOW));
        assert!(!baseline.contains(X86Features::WAITPKG));
        assert!(!baseline.contains(X86Features::SSE42));
        assert!(!baseline.contains(X86Features::BMI1));
        assert!(!baseline.contains(X86Features::BMI2));
        assert!(!baseline.contains(X86Features::XGETBV));
        assert!(!baseline.contains(X86Features::PCLMULQDQ));
        assert!(!baseline.contains(X86Features::AES));
        assert!(!baseline.contains(X86Features::SHA));
        assert!(!baseline.contains(X86Features::FMA3));
        assert!(!baseline.contains(X86Features::F16C));

        let bmi = X86Features::from_cross86_host_features(
            HostFeatures::BMI1
                | HostFeatures::BMI2
                | HostFeatures::CRC32
                | HostFeatures::WFXT
                | HostFeatures::PCLMULQDQ
                | HostFeatures::AES
                | HostFeatures::SHA,
        );
        assert!(bmi.contains(X86Features::SSE42));
        assert!(bmi.contains(X86Features::BMI1));
        assert!(bmi.contains(X86Features::BMI2));
        assert!(!bmi.contains(X86Features::XGETBV));
        assert!(bmi.contains(X86Features::FSGSBASE));
        assert!(bmi.contains(X86Features::WAITPKG));
        assert!(bmi.contains(X86Features::PCLMULQDQ));
        assert!(bmi.contains(X86Features::AES));
        assert!(bmi.contains(X86Features::SHA));

        let avx = X86Features::from_cross86_host_features(HostFeatures::AVX);
        assert!(avx.contains(X86Features::XGETBV));
        assert!(avx.contains(X86Features::AVX));
        assert!(!avx.contains(X86Features::FMA3));

        let fma3 = X86Features::from_cross86_host_features(HostFeatures::AVX | HostFeatures::FMA3);
        assert!(fma3.contains(X86Features::AVX));
        assert!(fma3.contains(X86Features::FMA3));

        let f16c = X86Features::from_cross86_host_features(HostFeatures::AVX | HostFeatures::FP16);
        assert!(f16c.contains(X86Features::AVX));
        assert!(f16c.contains(X86Features::F16C));
    }

    #[test]
    fn crypto_feature_bits_match_harness_contract() {
        assert_eq!(X86Features::PCLMULQDQ.bits(), 1 << 16);
        assert_eq!(X86Features::AES.bits(), 1 << 17);
        assert_eq!(X86Features::SHA.bits(), 1 << 18);
        assert_eq!(X86Features::AVX.bits(), 1 << 19);
        assert_eq!(X86Features::FMA3.bits(), 1 << 22);
        assert_eq!(X86Features::F16C.bits(), 1 << 23);
    }
}
