#![allow(missing_docs)]

use std::process::Command;

fn main() {
    let vendor = "vendor/softfloat-3e";
    let include_dir = format!("{vendor}/include/SoftFloat-3e");
    let src_dir = format!("{vendor}/src");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={vendor}");
    println!("cargo:rerun-if-changed=src/x87_softfloat_shim.c");

    let mut build = cc::Build::new();
    build
        .std("c11")
        .warnings(false)
        .include(&include_dir)
        .include(&src_dir)
        .flag("-DCROSS86_SOFTFLOAT_ATTR=")
        .file("src/x87_softfloat_shim.c");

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
