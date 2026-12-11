//! ISA coverage for feature-gated cases that need synthetic host feature sets.

use std::path::PathBuf;

use backend_aarch64::{HostFeatures, TranslationOptions, TsoMode};
use isa_tests::detect::detect_host_features;
use isa_tests::harness::{ProfileSpec, has_nasm, run_cases, supports_low_address_x64_exact_maps};

#[test]
fn run_feature_only_asm_cases() {
    if !has_nasm() {
        eprintln!("skip feature isa-tests: 'nasm' not available in PATH");
        return;
    }
    if !supports_low_address_x64_exact_maps() {
        eprintln!(
            "skip feature isa-tests: host runtime cannot provide low-address x64 exact mappings required by feature cases"
        );
        return;
    }

    let mut cases_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    cases_root.push("cases_feature");

    let host = detect_host_features();
    let mut profiles = vec![
        ProfileSpec {
            id: "avx",
            options: TranslationOptions {
                tso_mode: TsoMode::AcqRel,
                strict_simd_alignment: true,
                ..TranslationOptions::default()
            },
            host_features: HostFeatures::AVX,
        },
        ProfileSpec {
            id: "bmi",
            options: TranslationOptions {
                tso_mode: TsoMode::AcqRel,
                strict_simd_alignment: true,
                ..TranslationOptions::default()
            },
            host_features: HostFeatures::BMI1 | HostFeatures::BMI2,
        },
    ];

    if host.contains(HostFeatures::WFXT) {
        profiles.push(ProfileSpec {
            id: "wfxt",
            options: TranslationOptions {
                tso_mode: TsoMode::AcqRel,
                strict_simd_alignment: true,
                ..TranslationOptions::default()
            },
            host_features: HostFeatures::WFXT,
        });
    }

    if host.contains(HostFeatures::AES) {
        profiles.push(ProfileSpec {
            id: "aes",
            options: TranslationOptions {
                tso_mode: TsoMode::AcqRel,
                strict_simd_alignment: true,
                ..TranslationOptions::default()
            },
            host_features: HostFeatures::AES,
        });
    }
    if host.contains(HostFeatures::PCLMULQDQ) {
        profiles.push(ProfileSpec {
            id: "pclmulqdq",
            options: TranslationOptions {
                tso_mode: TsoMode::AcqRel,
                strict_simd_alignment: true,
                ..TranslationOptions::default()
            },
            host_features: HostFeatures::PCLMULQDQ,
        });
    }
    if host.contains(HostFeatures::SHA) {
        profiles.push(ProfileSpec {
            id: "sha",
            options: TranslationOptions {
                tso_mode: TsoMode::AcqRel,
                strict_simd_alignment: true,
                ..TranslationOptions::default()
            },
            host_features: HostFeatures::SHA,
        });
    }

    let summary = match run_cases(&cases_root, &profiles) {
        Ok(value) => value,
        Err(err) => panic!("feature isa test run failed: {err}"),
    };

    assert!(
        summary.discovered_cases > 0,
        "expected at least one feature asm case"
    );
    assert!(summary.executed_runs > 0, "no feature profile run executed");
}
