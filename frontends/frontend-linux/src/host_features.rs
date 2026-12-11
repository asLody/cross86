use alloc::format;
use alloc::string::{String, ToString};

use backend_aarch64::HostFeatures;

use crate::{LinuxHostEnvironment, hostcalls};

const AT_HWCAP: usize = 16;
const AT_HWCAP2: usize = 26;

const HWCAP_AES: u64 = 1 << 3;
const HWCAP_PMULL: u64 = 1 << 4;
const HWCAP_SHA1: u64 = 1 << 5;
const HWCAP_SHA2: u64 = 1 << 6;
const HWCAP_CRC32: u64 = 1 << 7;
const HWCAP_ATOMICS: u64 = 1 << 8;
const HWCAP_ASIMDHP: u64 = 1 << 10;
const HWCAP_FCMA: u64 = 1 << 14;
const HWCAP_LRCPC: u64 = 1 << 15;
const HWCAP_SVE: u64 = 1 << 22;
const HWCAP_USCAT: u64 = 1 << 25;
const HWCAP_ILRCPC: u64 = 1 << 26;
const HWCAP_FLAGM: u64 = 1 << 27;
const HWCAP2_SVE2: u64 = 1 << 1;
const HWCAP2_SVEBITPERM: u64 = 1 << 4;
const HWCAP2_FLAGM2: u64 = 1 << 7;
const HWCAP2_FRINT: u64 = 1 << 8;
const HWCAP2_RNG: u64 = 1 << 16;
const HWCAP2_ECV: u64 = 1 << 19;
const HWCAP2_AFP: u64 = 1 << 20;
const HWCAP2_RPRES: u64 = 1 << 21;
const HWCAP2_WFXT: u64 = 1 << 31;
const HWCAP2_CSSC: u64 = 1 << 34;
const HWCAP2_LRCPC3: u64 = 1 << 46;

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
const PR_SVE_GET_VL: i32 = 51;
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
const PR_SVE_VL_LEN_MASK: i32 = 0xffff;

#[must_use]
pub fn linux_host_features() -> HostFeatures {
    let hwcap = hostcalls::auxv_value(AT_HWCAP).unwrap_or(0);
    let hwcap2 = hostcalls::auxv_value(AT_HWCAP2).unwrap_or(0);
    let features = host_features_from_auxv(hwcap, hwcap2, sve_len_bits());
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    let features = if features.contains(HostFeatures::RCPC2) {
        features | linux_cpu_tuning().unwrap_or(HostFeatures::AVOID_LDAPUR)
    } else {
        features
    };
    features
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn linux_cpu_tuning() -> Option<HostFeatures> {
    let fd = hostcalls::open(
        c"/proc/cpuinfo",
        crate::abi::O_RDONLY | crate::abi::O_CLOEXEC,
        0,
    )
    .ok()?;
    let mut bytes = alloc::vec::Vec::new();
    let mut buffer = [0; 4096];
    loop {
        match hostcalls::read(fd, &mut buffer) {
            Ok(0) => break,
            Ok(count) => bytes.extend_from_slice(&buffer[..count]),
            Err(crate::abi::EINTR) => continue,
            Err(_) => {
                hostcalls::close_quietly(fd);
                return None;
            }
        }
    }
    hostcalls::close_quietly(fd);
    HostFeatures::cpu_tuning(core::str::from_utf8(&bytes).ok()?)
}

pub fn host_features_from_env(environment: &LinuxHostEnvironment) -> Result<HostFeatures, String> {
    let base = linux_host_features();
    apply_env_overrides(base, environment)
}

#[must_use]
pub fn host_features_from_auxv(
    hwcap: u64,
    hwcap2: u64,
    sve_vector_bits: Option<u64>,
) -> HostFeatures {
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    let _ = (hwcap, hwcap2, sve_vector_bits);
    let mut features = default_features();

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        if (hwcap & HWCAP_AES) != 0 {
            features |= HostFeatures::AES;
        }
        if (hwcap & HWCAP_PMULL) != 0 {
            features |= HostFeatures::PCLMULQDQ;
        }
        if (hwcap & HWCAP_SHA1) != 0 && (hwcap & HWCAP_SHA2) != 0 {
            features |= HostFeatures::SHA;
        }
        if (hwcap & HWCAP_CRC32) != 0 {
            features |= HostFeatures::CRC32;
        }
        if (hwcap & HWCAP_ATOMICS) != 0 {
            features |= HostFeatures::LSE;
        }
        if (hwcap & HWCAP_ASIMDHP) != 0 {
            features |= HostFeatures::FP16;
        }
        if (hwcap & HWCAP_FCMA) != 0 {
            features |= HostFeatures::FCMA;
        }
        if (hwcap & HWCAP_LRCPC) != 0 {
            features |= HostFeatures::RCPC;
        }
        if (hwcap & HWCAP_ILRCPC) != 0 {
            features |= HostFeatures::RCPC2;
        }
        if (hwcap & HWCAP_USCAT) != 0 {
            features |= HostFeatures::USCAT;
        }
        if (hwcap & HWCAP_FLAGM) != 0 {
            features |= HostFeatures::FLAGM;
        }
        if (hwcap2 & HWCAP2_FLAGM2) != 0 {
            features |= HostFeatures::FLAGM2;
        }
        if (hwcap2 & HWCAP2_FRINT) != 0 {
            features |= HostFeatures::FRINTTS;
        }
        if (hwcap2 & HWCAP2_ECV) != 0 {
            features |= HostFeatures::ECV;
        }
        if (hwcap2 & HWCAP2_AFP) != 0 {
            features |= HostFeatures::AFP;
        }
        if (hwcap2 & HWCAP2_RPRES) != 0 {
            features |= HostFeatures::RPRES;
        }
        if (hwcap2 & HWCAP2_CSSC) != 0 {
            features |= HostFeatures::CSSC;
        }
        if (hwcap2 & HWCAP2_RNG) != 0 {
            features |= HostFeatures::RDRAND;
        }
        if (hwcap2 & HWCAP2_WFXT) != 0 {
            features |= HostFeatures::WFXT;
        }
        if (hwcap2 & HWCAP2_LRCPC3) != 0 {
            features |= HostFeatures::RCPC3;
        }

        if (hwcap & HWCAP_SVE) != 0 && (hwcap2 & HWCAP2_SVE2) != 0 {
            features |= HostFeatures::SVE128;
            if sve_vector_bits.unwrap_or(128) >= 256 {
                features |= HostFeatures::SVE256;
            }
        }
        if (hwcap2 & HWCAP2_SVEBITPERM) != 0 {
            features |= HostFeatures::SVE_BITPERM;
        }
    }

    if features.contains(HostFeatures::AES) && features.contains(HostFeatures::AVX) {
        features |= HostFeatures::AES256;
    }

    features
}

#[must_use]
fn default_features() -> HostFeatures {
    // AVX/VEX lowering runs on baseline AdvSIMD (256-bit ops split into
    // 128-bit halves), so guests get AVX CPUID unconditionally; disable with
    // CROSS86_HOST_FEATURES=-AVX. FMA3 lowers to genuinely fused FMLA/FMLS,
    // so its precision matches x86 FMA hardware exactly.
    HostFeatures::BMI1
        | HostFeatures::BMI2
        | HostFeatures::THREE_DNOW
        | HostFeatures::AVX
        | HostFeatures::FMA3
        | HostFeatures::CACHE_MAINTENANCE
}

fn apply_env_overrides(
    base: HostFeatures,
    environment: &LinuxHostEnvironment,
) -> Result<HostFeatures, String> {
    let Some(spec) = environment
        .envp()
        .iter()
        .find_map(|entry| split_env(entry, b"CROSS86_HOST_FEATURES"))
    else {
        return Ok(base);
    };
    parse_feature_override_spec(base, spec)
}

fn parse_feature_override_spec(
    mut features: HostFeatures,
    spec: &[u8],
) -> Result<HostFeatures, String> {
    for token in spec.split(|byte| *byte == b',' || byte.is_ascii_whitespace()) {
        if token.is_empty() {
            continue;
        }

        let (enable, name_bytes) = match token[0] {
            b'+' => (true, &token[1..]),
            b'-' => (false, &token[1..]),
            _ => (true, token),
        };
        if name_bytes.is_empty() {
            return Err("empty host feature override token".to_string());
        }

        let name = core::str::from_utf8(name_bytes)
            .map_err(|_| "host feature override must be ASCII".to_string())?;
        let flag = HostFeatures::flag_by_name(name)
            .ok_or_else(|| format!("unknown host feature override: {name}"))?;
        if enable {
            features |= flag;
        } else {
            features.remove(flag);
        }
    }

    Ok(features)
}

fn split_env<'a>(entry: &'a [u8], key: &[u8]) -> Option<&'a [u8]> {
    let value = entry.strip_prefix(key)?;
    value.strip_prefix(b"=")
}

#[must_use]
fn sve_len_bits() -> Option<u64> {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        let vector_len = hostcalls::prctl(PR_SVE_GET_VL, 0, 0, 0, 0).ok()?;
        let vector_len = (vector_len & PR_SVE_VL_LEN_MASK) as u64;
        if vector_len == 0 {
            None
        } else {
            Some(vector_len * 8)
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_linux_auxv_bits_to_backend_flags() {
        let features = host_features_from_auxv(
            HWCAP_AES
                | HWCAP_PMULL
                | HWCAP_SHA1
                | HWCAP_SHA2
                | HWCAP_CRC32
                | HWCAP_ATOMICS
                | HWCAP_ASIMDHP
                | HWCAP_FCMA
                | HWCAP_LRCPC
                | HWCAP_ILRCPC
                | HWCAP_SVE
                | HWCAP_FLAGM,
            HWCAP2_SVE2
                | HWCAP2_SVEBITPERM
                | HWCAP2_FLAGM2
                | HWCAP2_FRINT
                | HWCAP2_RNG
                | HWCAP2_ECV
                | HWCAP2_AFP
                | HWCAP2_RPRES
                | HWCAP2_WFXT
                | HWCAP2_CSSC
                | HWCAP2_LRCPC3,
            Some(256),
        );

        assert!(features.contains(HostFeatures::AVX));
        assert!(features.contains(HostFeatures::BMI1));
        assert!(features.contains(HostFeatures::BMI2));
        assert!(features.contains(HostFeatures::THREE_DNOW));
        assert!(features.contains(HostFeatures::AES));
        assert!(features.contains(HostFeatures::AES256));
        assert!(features.contains(HostFeatures::PCLMULQDQ));
        assert!(features.contains(HostFeatures::SHA));
        assert!(features.contains(HostFeatures::CRC32));
        assert!(features.contains(HostFeatures::LSE));
        assert!(features.contains(HostFeatures::FP16));
        assert!(features.contains(HostFeatures::FCMA));
        assert!(features.contains(HostFeatures::RCPC));
        assert!(features.contains(HostFeatures::RCPC2));
        assert!(features.contains(HostFeatures::RCPC3));
        assert!(features.contains(HostFeatures::FLAGM));
        assert!(features.contains(HostFeatures::FLAGM2));
        assert!(features.contains(HostFeatures::FRINTTS));
        assert!(features.contains(HostFeatures::RDRAND));
        assert!(features.contains(HostFeatures::ECV));
        assert!(features.contains(HostFeatures::AFP));
        assert!(features.contains(HostFeatures::RPRES));
        assert!(features.contains(HostFeatures::CSSC));
        assert!(features.contains(HostFeatures::WFXT));
        assert!(features.contains(HostFeatures::SVE128));
        assert!(features.contains(HostFeatures::SVE256));
        assert!(features.contains(HostFeatures::SVE_BITPERM));
    }

    #[test]
    fn sve2_gate_controls_sve_vector_flags() {
        let features = host_features_from_auxv(HWCAP_SVE, 0, Some(512));

        assert!(!features.contains(HostFeatures::SVE128));
        assert!(!features.contains(HostFeatures::SVE256));
    }

    #[test]
    fn feature_override_spec_can_disable_default_baseline_flags() {
        let features =
            parse_feature_override_spec(default_features(), b"-AVX,-BMI1 -BMI2,-THREE_DNOW")
                .unwrap_or_else(|err| panic!("override parse failed: {err}"));

        assert!(!features.contains(HostFeatures::AVX));
        assert!(!features.contains(HostFeatures::BMI1));
        assert!(!features.contains(HostFeatures::BMI2));
        assert!(!features.contains(HostFeatures::THREE_DNOW));
    }
}
