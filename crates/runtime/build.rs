#![allow(missing_docs)]

use std::process::Command;

fn main() {
    let vendor = "vendor/softfloat-3e";
    let include_dir = format!("{vendor}/include/SoftFloat-3e");
    let src_dir = format!("{vendor}/src");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/arm64");
    println!("cargo:rerun-if-changed={vendor}");
    println!("cargo:rerun-if-changed=src/x87_softfloat_shim.c");
    println!("cargo:rerun-if-env-changed=CROSS86_BUILD_C_SF_REF");
    println!("cargo::rustc-check-cfg=cfg(cross86_c_sf_ref)");

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let is_arm64 = target_arch == "aarch64" || target_arch == "arm64ec";
    let build_c_ref = std::env::var_os("CROSS86_BUILD_C_SF_REF").is_some();

    // AArch64 and ARM64EC use pure ARM64 assembly via core::arch::global_asm!,
    // avoiding external C toolchain dependencies (including on Windows ARM64EC).
    if is_arm64 && !build_c_ref {
        return;
    }

    let mut build = cc::Build::new();
    build
        .std("c11")
        .warnings(false)
        .include(&include_dir)
        .include(&src_dir)
        .flag("-DCROSS86_SOFTFLOAT_ATTR=")
        .file("src/x87_softfloat_shim.c");

    if is_arm64 && build_c_ref {
        println!("cargo:rustc-cfg=cross86_c_sf_ref");
        for sym in [
            "fsqrt_f64",
            "fsqrt_ext80",
            "frndint_f64",
            "frndint_ext80",
            "fist_f64",
            "fist_ext80",
            "store_f64_from_ext80",
            "store_f32_from_f64",
            "store_f32_from_ext80",
            "load_i64_to_f64",
        ] {
            build.flag(format!("-Dcross86_sf_{sym}=cross86_c_ref_sf_{sym}"));
        }
    }

    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("apple-darwin") {
        if let Ok(output) = Command::new("xcrun").args(["--find", "ar"]).output() {
            if output.status.success() {
                let ar = String::from_utf8_lossy(&output.stdout).trim().to_owned();
                if !ar.is_empty() {
                    build.archiver(ar);
                }
            }
        }
        if let Ok(output) = Command::new("xcrun").args(["--find", "ranlib"]).output() {
            if output.status.success() {
                let ranlib = String::from_utf8_lossy(&output.stdout).trim().to_owned();
                if !ranlib.is_empty() {
                    build.ranlib(ranlib);
                }
            }
        }
    }

    for file in [
        "f64_to_extF80.c",
        "extF80_sqrt.c",
        "extF80_roundToInt.c",
        "extF80_to_f64.c",
        "extF80_to_i32.c",
        "extF80_to_i64.c",
        "softfloat_raiseFlags.c",
        "s_commonNaNToExtF80UI.c",
        "s_f64UIToCommonNaN.c",
        "s_normSubnormalF64Sig.c",
        "s_add128.c",
        "s_approxRecipSqrt32_1.c",
        "s_approxRecipSqrt_1Ks.c",
        "s_commonNaNToF64UI.c",
        "s_countLeadingZeros64.c",
        "s_countLeadingZeros8.c",
        "s_extF80UIToCommonNaN.c",
        "s_mul64ByShifted32To128.c",
        "s_normSubnormalExtF80Sig.c",
        "s_propagateNaNExtF80UI.c",
        "s_roundPackToExtF80.c",
        "s_roundPackToF64.c",
        "s_shortShiftLeft128.c",
        "s_shortShiftRightJam64.c",
        "s_shiftRightJam64.c",
        "s_shiftRightJam64Extra.c",
        "s_sub128.c",
        "s_roundToI32.c",
        "s_roundToI64.c",
    ] {
        build.file(format!("{src_dir}/{file}"));
    }

    build.compile("cross86_x87_softfloat");
}
