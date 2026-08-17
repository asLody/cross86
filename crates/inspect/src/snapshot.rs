use std::fs;
use std::path::{Path, PathBuf};

use backend_aarch64::{HostFeatures, TsoMode};
use runtime::frontend::GuestMode;

use crate::compile::{InspectConfig, compile_case};
use crate::format::format_snapshot;

/// Whether to update snapshots or verify them.
pub fn update_mode() -> bool {
    std::env::var("CROSS86_UPDATE_SNAPSHOTS").is_ok_and(|v| v == "1")
}

/// Discover snapshot-format `.asm` files under a directory, recursively.
pub fn discover_asm_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    collect_asm_files(dir, &mut files);
    files.sort();
    files
}

fn collect_asm_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = match fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_asm_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "asm")
            && fs::read_to_string(&path)
                .is_ok_and(|content| content.lines().any(|line| line.trim() == "--------"))
        {
            out.push(path);
        }
    }
}

/// Parse a case file into configuration + assembly snippets.
///
/// Format: optional `key = value` config lines, then one or more `--------`
/// delimited assembly snippets.
pub fn parse_inspect_case(content: &str) -> Result<(InspectConfig, Vec<String>), String> {
    let mut config = InspectConfig::default();
    let mut snippets = Vec::new();
    let mut current_lines: Vec<&str> = Vec::new();
    let mut in_asm = false;

    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed == "--------" {
            if in_asm && !current_lines.is_empty() {
                snippets.push(current_lines.join("\n"));
                current_lines.clear();
            }
            in_asm = true;
            continue;
        }
        if in_asm {
            current_lines.push(line);
        } else if !trimmed.is_empty() {
            parse_config_line(trimmed, &mut config)?;
        }
    }

    if !current_lines.is_empty() {
        snippets.push(current_lines.join("\n"));
    }

    if snippets.is_empty() {
        return Err("no assembly snippets found (missing -------- separator)".to_owned());
    }

    Ok((config, snippets))
}

fn parse_config_line(line: &str, config: &mut InspectConfig) -> Result<(), String> {
    let (key, value) = line
        .split_once('=')
        .ok_or_else(|| format!("invalid config line: {line}"))?;
    let key = key.trim();
    let value = value.trim();

    match key {
        "tso" => {
            config.tso_mode =
                TsoMode::from_name(value).ok_or_else(|| format!("unknown tso mode: {value}"))?;
        }
        "features" => {
            let mut features = HostFeatures::empty();
            if value != "(none)" {
                for name in value.split_whitespace() {
                    features |= HostFeatures::flag_by_name(name)
                        .ok_or_else(|| format!("unknown host feature: {name}"))?;
                }
            }
            config.host_features = features;
        }
        "bits" => {
            config.guest_mode = match value {
                "64" => GuestMode::X86_64,
                "32" => GuestMode::X86,
                _ => return Err(format!("unknown guest bitness: {value}")),
            };
        }
        "precise_faults" => {
            config.precise_faults = value
                .parse()
                .map_err(|_| format!("invalid precise_faults value: {value}"))?;
        }
        _ => return Err(format!("unknown config key: {key}")),
    }

    Ok(())
}

/// Run a single snapshot case: parse, compile, format, compare or update.
pub fn run_snapshot_case(case_path: &Path, snap_dir: &Path, update: bool) -> Result<(), String> {
    let content =
        fs::read_to_string(case_path).map_err(|e| format!("read {}: {e}", case_path.display()))?;
    let (config, snippets) = parse_inspect_case(&content)?;

    let result = compile_case(&snippets, &config)?;
    let actual = format_snapshot(&result)?;

    let stem = case_path
        .file_stem()
        .ok_or_else(|| format!("no file stem: {}", case_path.display()))?
        .to_string_lossy();
    let snap_path = snap_dir.join(format!("{stem}.snap"));

    if update {
        fs::create_dir_all(snap_dir)
            .map_err(|e| format!("create dir {}: {e}", snap_dir.display()))?;
        fs::write(&snap_path, &actual)
            .map_err(|e| format!("write {}: {e}", snap_path.display()))?;
        return Ok(());
    }

    let expected = fs::read_to_string(&snap_path).map_err(|_| {
        format!(
            "snapshot not found: {}\nRun with CROSS86_UPDATE_SNAPSHOTS=1 to generate.",
            snap_path.display()
        )
    })?;

    if actual != expected {
        return Err(format!(
            "snapshot mismatch: {}\n\n--- expected ---\n{expected}\n--- actual ---\n{actual}",
            snap_path.display()
        ));
    }

    Ok(())
}
