use backend_aarch64::HostFeatures;

/// Detect ARM64 host features available on the current machine.
///
/// Non-aarch64 hosts return `HostFeatures::empty()`. AArch64 hosts always
/// include the cross86 baseline features, plus any probed optional features.
pub fn detect_host_features() -> HostFeatures {
    #[cfg(target_arch = "aarch64")]
    {
        detect_aarch64()
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        HostFeatures::empty()
    }
}

#[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios")))]
fn detect_aarch64() -> HostFeatures {
    // cross86's supported AArch64 baseline requires FEAT_CRC32.
    //
    // Current AVX/VEX lowering is implemented using baseline AdvSIMD plus
    // paired 128-bit guest state for YMM, so it does not require a separate
    // SVE/SVE2 capability probe at runtime.
    let mut f = HostFeatures::CRC32
        | HostFeatures::BMI1
        | HostFeatures::BMI2
        | HostFeatures::AVX
        | HostFeatures::FMA3;

    if sysctl_bool("hw.optional.arm.FEAT_LRCPC") {
        f |= HostFeatures::RCPC;
    }
    if sysctl_bool("hw.optional.arm.FEAT_LRCPC2") {
        f |= HostFeatures::RCPC2;
    }
    if sysctl_bool("hw.optional.arm.FEAT_LSE") {
        f |= HostFeatures::LSE;
    }
    if sysctl_bool("hw.optional.arm.FEAT_LSE2") {
        f |= HostFeatures::LSE2;
    }
    if sysctl_bool("hw.optional.arm.FEAT_ECV") {
        f |= HostFeatures::ECV;
    }
    if sysctl_bool("hw.optional.arm.FEAT_CSSC") {
        f |= HostFeatures::CSSC;
    }
    if sysctl_bool("hw.optional.arm.FEAT_FCMA") {
        f |= HostFeatures::FCMA;
    }
    if sysctl_bool("hw.optional.arm.FEAT_FlagM") {
        f |= HostFeatures::FLAGM;
    }
    if sysctl_bool("hw.optional.arm.FEAT_FlagM2") {
        f |= HostFeatures::FLAGM2;
    }
    if sysctl_bool("hw.optional.arm.FEAT_AFP") {
        f |= HostFeatures::AFP;
    }
    if sysctl_bool("hw.optional.arm.FEAT_RPRES") {
        f |= HostFeatures::RPRES;
    }
    if sysctl_bool("hw.optional.arm.FEAT_FRINTTS") {
        f |= HostFeatures::FRINTTS;
    }
    if sysctl_bool("hw.optional.arm.FEAT_WFxT") {
        f |= HostFeatures::WFXT;
    }
    if sysctl_bool("hw.optional.arm.FEAT_FP16") {
        f |= HostFeatures::FP16;
    }

    // CPUID-visible features (ARM64 → x86 mapping)
    if sysctl_bool("hw.optional.arm.FEAT_AES") {
        f |= HostFeatures::AES;
    }
    if sysctl_bool("hw.optional.arm.FEAT_PMULL") {
        f |= HostFeatures::PCLMULQDQ;
    }
    if sysctl_bool("hw.optional.arm.FEAT_SHA1") && sysctl_bool("hw.optional.arm.FEAT_SHA256") {
        f |= HostFeatures::SHA;
    }

    // Apple Silicon has 64-byte DC ZVA → CLZERO
    f |= HostFeatures::CLZERO;

    f
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn detect_aarch64() -> HostFeatures {
    let hwcap = unsafe { libc::getauxval(libc::AT_HWCAP) };
    let hwcap2 = unsafe { libc::getauxval(libc::AT_HWCAP2) };
    linux_features(hwcap, hwcap2)
}

#[cfg(any(test, all(target_arch = "aarch64", target_os = "linux")))]
fn linux_features(hwcap: u64, hwcap2: u64) -> HostFeatures {
    // cross86's supported AArch64 baseline requires FEAT_CRC32.
    //
    // Current AVX/VEX lowering is implemented using baseline AdvSIMD plus
    // paired 128-bit guest state for YMM, so it does not require a separate
    // SVE/SVE2 capability probe at runtime.
    let mut f = HostFeatures::CRC32
        | HostFeatures::BMI1
        | HostFeatures::BMI2
        | HostFeatures::AVX
        | HostFeatures::FMA3;

    // HWCAP flags (from Linux asm/hwcap.h)
    const HWCAP_ATOMICS: u64 = 1 << 8; // FEAT_LSE
    const HWCAP_AES: u64 = 1 << 3;
    const HWCAP_PMULL: u64 = 1 << 4;
    const HWCAP_SHA1: u64 = 1 << 5;
    const HWCAP_SHA2: u64 = 1 << 6;
    const HWCAP_FCMA: u64 = 1 << 14;
    const HWCAP_LRCPC: u64 = 1 << 15;
    const HWCAP_ASIMDHP: u64 = 1 << 10;
    const HWCAP_USCAT: u64 = 1 << 25;
    const HWCAP_ILRCPC: u64 = 1 << 26;
    const HWCAP_FLAGM: u64 = 1 << 27;

    // HWCAP2 flags
    const HWCAP2_FLAGM2: u64 = 1 << 7;
    const HWCAP2_FRINT: u64 = 1 << 8;
    const HWCAP2_AFP: u64 = 1 << 20;
    const HWCAP2_RPRES: u64 = 1 << 21;
    const HWCAP2_CSSC: u64 = 1 << 34;
    const HWCAP2_ECV: u64 = 1 << 19;
    const HWCAP2_WFXT: u64 = 1 << 31;
    const HWCAP2_RNG: u64 = 1 << 16;

    if hwcap & HWCAP_LRCPC != 0 {
        f |= HostFeatures::RCPC;
    }
    if hwcap & HWCAP_ILRCPC != 0 {
        f |= HostFeatures::RCPC2;
    }
    if hwcap & HWCAP_USCAT != 0 {
        f |= HostFeatures::USCAT;
    }
    if hwcap & HWCAP_ATOMICS != 0 {
        f |= HostFeatures::LSE;
    }
    if hwcap2 & HWCAP2_ECV != 0 {
        f |= HostFeatures::ECV;
    }
    if hwcap2 & HWCAP2_CSSC != 0 {
        f |= HostFeatures::CSSC;
    }
    if hwcap & HWCAP_FCMA != 0 {
        f |= HostFeatures::FCMA;
    }
    if hwcap & HWCAP_ASIMDHP != 0 {
        f |= HostFeatures::FP16;
    }
    if hwcap & HWCAP_FLAGM != 0 {
        f |= HostFeatures::FLAGM;
    }
    if hwcap2 & HWCAP2_FLAGM2 != 0 {
        f |= HostFeatures::FLAGM2;
    }
    if hwcap2 & HWCAP2_AFP != 0 {
        f |= HostFeatures::AFP;
    }
    if hwcap2 & HWCAP2_RPRES != 0 {
        f |= HostFeatures::RPRES;
    }
    if hwcap2 & HWCAP2_FRINT != 0 {
        f |= HostFeatures::FRINTTS;
    }
    if hwcap2 & HWCAP2_WFXT != 0 {
        f |= HostFeatures::WFXT;
    }

    if hwcap & HWCAP_AES != 0 {
        f |= HostFeatures::AES;
    }
    if hwcap & HWCAP_PMULL != 0 {
        f |= HostFeatures::PCLMULQDQ;
    }
    if hwcap & HWCAP_SHA1 != 0 && hwcap & HWCAP_SHA2 != 0 {
        f |= HostFeatures::SHA;
    }
    if hwcap2 & HWCAP2_RNG != 0 {
        f |= HostFeatures::RDRAND;
    }

    f
}

#[cfg(all(
    target_arch = "aarch64",
    not(any(target_os = "macos", target_os = "ios", target_os = "linux"))
))]
fn detect_aarch64() -> HostFeatures {
    HostFeatures::CRC32
        | HostFeatures::BMI1
        | HostFeatures::BMI2
        | HostFeatures::AVX
        | HostFeatures::FMA3
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
fn sysctl_bool(name: &str) -> bool {
    use std::ffi::CString;

    let Ok(cname) = CString::new(name) else {
        return false;
    };
    let mut val: i32 = 0;
    let mut len = core::mem::size_of::<i32>();
    let ret = unsafe {
        libc::sysctlbyname(
            cname.as_ptr(),
            &mut val as *mut i32 as *mut _,
            &mut len,
            core::ptr::null_mut(),
            0,
        )
    };
    ret == 0 && val != 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linux_hwcap_flags_are_independent_of_sve_extensions() {
        let sve = linux_features(0, (1 << 1) | (1 << 2) | (1 << 3));
        let scalar = HostFeatures::FLAGM | HostFeatures::FRINTTS | HostFeatures::RCPC2;
        assert!(!sve.intersects(scalar));

        let primary = linux_features((1 << 25) | (1 << 26) | (1 << 27), 0);
        assert!(primary.contains(HostFeatures::USCAT | HostFeatures::RCPC2 | HostFeatures::FLAGM));
        assert!(!primary.intersects(HostFeatures::FLAGM2 | HostFeatures::FRINTTS));

        let secondary = linux_features(0, (1 << 7) | (1 << 8));
        assert!(secondary.contains(HostFeatures::FLAGM2 | HostFeatures::FRINTTS));
        assert!(!secondary.intersects(HostFeatures::FLAGM | HostFeatures::RCPC2));
    }

    #[test]
    fn detect_returns_nonempty_on_aarch64() {
        let features = detect_host_features();
        #[cfg(target_arch = "aarch64")]
        {
            assert!(
                !features.is_empty(),
                "expected non-empty HostFeatures on aarch64 host"
            );
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            assert!(features.is_empty());
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn baseline_avx_includes_fma3() {
        let features = detect_host_features();
        assert!(features.contains(HostFeatures::AVX));
        assert!(features.contains(HostFeatures::FMA3));
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", any(target_os = "macos", target_os = "ios")))]
    fn apple_silicon_has_lse() {
        let features = detect_host_features();
        assert!(features.contains(HostFeatures::LSE));
        assert!(features.contains(HostFeatures::LSE2));
    }

    #[test]
    fn detected_features_print() {
        let features = detect_host_features();
        let mut names = Vec::new();
        features.each_flag(|name, set| {
            if set {
                names.push(name);
            }
        });
        eprintln!("detected host features: {names:?}");
    }
}
