//! ISA coverage for helper-backed fallback paths that need host features disabled.

use std::path::PathBuf;

use backend_aarch64::{HostFeatures, TranslationOptions, TsoMode};
use isa_tests::harness::{ProfileSpec, has_nasm, run_cases};

#[test]
fn run_fallback_only_asm_cases() {
    if !has_nasm() {
        eprintln!("skip fallback isa-tests: 'nasm' not available in PATH");
        return;
    }

    let mut cases_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    cases_root.push("cases_fallback");

    let profiles = [ProfileSpec {
        id: "fallback",
        options: TranslationOptions {
            tso_mode: TsoMode::AcqRel,
            ..TranslationOptions::default()
        },
        host_features: HostFeatures::empty(),
    }];

    let summary = match run_cases(&cases_root, &profiles) {
        Ok(value) => value,
        Err(err) => panic!("fallback isa test run failed: {err}"),
    };

    assert!(
        summary.discovered_cases > 0,
        "expected at least one fallback asm case"
    );
    assert!(
        summary.executed_runs > 0,
        "no fallback profile run executed"
    );
}
