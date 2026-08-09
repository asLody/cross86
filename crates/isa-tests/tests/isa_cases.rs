#![allow(missing_docs)]

use std::path::PathBuf;

use isa_tests::harness::{
    default_profile_specs, has_nasm, run_cases, supports_low_address_x64_exact_maps,
};

#[test]
fn run_handwritten_asm_cases() {
    if !has_nasm() {
        eprintln!("skip isa-tests: 'nasm' not available in PATH");
        return;
    }
    if !supports_low_address_x64_exact_maps() {
        eprintln!(
            "skip isa-tests: host runtime cannot provide low-address x64 exact mappings required by handwritten cases"
        );
        return;
    }

    let mut cases_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    cases_root.push("cases");

    let profiles = default_profile_specs();
    let summary = match run_cases(&cases_root, &profiles) {
        Ok(value) => value,
        Err(err) => panic!("isa test run failed: {err}"),
    };

    assert!(
        summary.discovered_cases > 0,
        "expected at least one asm case"
    );
    assert!(summary.executed_runs > 0, "no profile run executed");

    eprintln!(
        "isa-tests summary: cases={}, runs={}, skipped={}, coverage_keys={}",
        summary.discovered_cases,
        summary.executed_runs,
        summary.skipped_runs,
        summary.coverage_keys.len(),
    );
}
