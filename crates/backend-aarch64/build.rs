#![allow(missing_docs)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    emit_build_fingerprint();
}

fn emit_build_fingerprint() {
    println!("cargo:rerun-if-env-changed=CROSS86_BUILD_FINGERPRINT");
    if let Ok(fingerprint) = env::var("CROSS86_BUILD_FINGERPRINT")
        && !fingerprint.trim().is_empty()
    {
        println!(
            "cargo:rustc-env=CROSS86_BUILD_FINGERPRINT={}",
            fingerprint.trim()
        );
        return;
    }
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let Some(root) = manifest.parent().and_then(Path::parent) else {
        return;
    };
    let root_text = root.to_string_lossy();
    let mut watched_git_paths = vec!["HEAD".to_owned(), "index".to_owned()];
    if let Ok(output) = Command::new("git")
        .args(["-C", root_text.as_ref(), "symbolic-ref", "-q", "HEAD"])
        .output()
        && output.status.success()
        && let Ok(head_ref) = String::from_utf8(output.stdout)
    {
        watched_git_paths.push(head_ref.trim().to_owned());
    }
    watched_git_paths.push("packed-refs".to_owned());

    for git_path in watched_git_paths {
        if let Ok(output) = Command::new("git")
            .args([
                "-C",
                root_text.as_ref(),
                "rev-parse",
                "--git-path",
                &git_path,
            ])
            .output()
            && output.status.success()
            && let Ok(path) = String::from_utf8(output.stdout)
        {
            let path = Path::new(path.trim());
            let path = if path.is_absolute() {
                path.to_path_buf()
            } else {
                root.join(path)
            };
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    let Ok(output) = Command::new("git")
        .args(["-C", root_text.as_ref(), "rev-parse", "--verify", "HEAD"])
        .output()
    else {
        return;
    };
    if !output.status.success() {
        return;
    }
    let Ok(commit) = String::from_utf8(output.stdout) else {
        return;
    };
    let Some(source_digest) = workspace_digest(root, root_text.as_ref()) else {
        return;
    };
    let fingerprint = build_fingerprint(commit.trim(), &source_digest);
    println!("cargo:rustc-env=CROSS86_BUILD_FINGERPRINT={fingerprint}");
}

fn workspace_digest(root: &Path, root_text: &str) -> Option<String> {
    let output = Command::new("git")
        .args([
            "-C",
            root_text,
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let mut paths = output
        .stdout
        .split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
        .map(Vec::from)
        .collect::<Vec<_>>();
    paths.sort_unstable();

    let mut hasher = blake3::Hasher::new();
    hasher.update(b"cross86-workspace-v1\0");
    for encoded in paths {
        let path_text = String::from_utf8(encoded).ok()?;
        let path = root.join(&path_text);
        if !path.is_file() {
            continue;
        }
        println!("cargo:rerun-if-changed={}", path.display());
        let bytes = fs::read(&path).ok()?;
        hasher.update(&(path_text.len() as u64).to_le_bytes());
        hasher.update(path_text.as_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    Some(hasher.finalize().to_hex().to_string())
}

fn build_fingerprint(commit: &str, source_digest: &str) -> String {
    let target = env::var("TARGET").unwrap_or_default();
    let profile = env::var("PROFILE").unwrap_or_default();
    let debug_assertions = env::var("CARGO_CFG_DEBUG_ASSERTIONS").unwrap_or_default();
    let mut features = env::vars()
        .filter_map(|(name, value)| {
            name.strip_prefix("CARGO_FEATURE_")
                .map(|name| format!("{name}={value}"))
        })
        .collect::<Vec<_>>();
    features.sort_unstable();
    let rustc = env::var_os("RUSTC")
        .and_then(|rustc| {
            Command::new(rustc)
                .args(["--version", "--verbose"])
                .output()
                .ok()
        })
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .unwrap_or_default()
        .replace(['\r', '\n'], "|");
    format!(
        "commit={commit};source={source_digest};target={target};profile={profile};debug={debug_assertions};features={};rustc={rustc}",
        features.join(",")
    )
}
