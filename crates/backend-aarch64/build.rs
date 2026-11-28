#![allow(missing_docs)]

use iced_x86::Code;
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug)]
struct CodeBinding {
    handler: Option<String>,
}

impl CodeBinding {
    fn unbound() -> Self {
        Self { handler: None }
    }
}

#[derive(Clone, Debug)]
struct OpDecl {
    name: String,
    signature: Vec<String>,
    source_rel_path: String,
    source_line: usize,
}

fn main() {
    emit_rerun_hints();
    emit_build_fingerprint();

    let out_dir = out_dir();
    let code_names = collect_code_names();
    let declarations = collect_op_declarations();
    let handlers = collect_declared_names(&declarations);
    let bindings = build_code_bindings(&code_names, &handlers);
    validate_declared_signatures(&code_names, &bindings, &declarations);

    write_generated_file(
        out_dir.join("code_dispatch_table.rs"),
        render_code_dispatch_table(&bindings),
    );
    write_generated_file(
        workspace_doc_path(),
        render_checklist_markdown(&code_names, &bindings, &declarations),
    );

    if env::var("CROSS86_BUILD_SUMMARY").is_ok_and(|value| value == "1") {
        let (bound, total, preview) = binding_summary(&code_names, &bindings);
        println!(
            "cargo:warning=dispatch code bindings: {} / {}",
            bound, total
        );
        if !preview.is_empty() {
            println!("cargo:warning=unbound code preview: {}", preview);
        }
    }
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

fn emit_rerun_hints() {
    println!("cargo:rerun-if-changed=build.rs");
    emit_rerun_hints_for_dir("src/codegen/lowering/ops");
}

fn emit_rerun_hints_for_dir(path: &str) {
    let Ok(entries) = fs::read_dir(path) else {
        return;
    };

    for entry in entries.flatten() {
        let entry_path = entry.path();
        if entry_path.is_dir() {
            if let Some(next) = entry_path.to_str() {
                emit_rerun_hints_for_dir(next);
            }
            continue;
        }

        if entry_path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            println!("cargo:rerun-if-changed={}", entry_path.display());
        }
    }
}

fn out_dir() -> PathBuf {
    match env::var("OUT_DIR") {
        Ok(value) => PathBuf::from(value),
        Err(err) => panic!("OUT_DIR is not set: {err}"),
    }
}

fn manifest_dir() -> PathBuf {
    match env::var("CARGO_MANIFEST_DIR") {
        Ok(value) => PathBuf::from(value),
        Err(err) => panic!("CARGO_MANIFEST_DIR is not set: {err}"),
    }
}

fn workspace_root() -> PathBuf {
    let manifest_dir = manifest_dir();
    let Some(workspace_root) = manifest_dir.parent().and_then(|p| p.parent()) else {
        panic!(
            "failed to resolve workspace root from CARGO_MANIFEST_DIR={}",
            manifest_dir.display()
        );
    };
    workspace_root.to_path_buf()
}

fn workspace_doc_path() -> PathBuf {
    workspace_root().join("doc/op-implementation-checklist.md")
}

fn write_generated_file(path: PathBuf, content: String) {
    if let Ok(existing) = fs::read_to_string(&path) {
        if existing == content {
            return;
        }
    }
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }

    fs::write(&path, content)
        .unwrap_or_else(|err| panic!("failed to write {}: {err}", path.display()));
}

fn collect_code_names() -> Vec<String> {
    let mut out = Vec::new();
    for code in Code::values() {
        out.push(format!("{code:?}").to_ascii_lowercase());
    }
    out
}

fn collect_checklist_code_ids() -> Vec<usize> {
    let mut out = Vec::new();
    for code in Code::values() {
        if include_code_in_checklist(code) {
            out.push(code as usize);
        }
    }
    out
}

fn include_code_in_checklist(code: Code) -> bool {
    let info = code.op_code();
    info.cpl3() || info.may_require_cpl0()
}

fn collect_declared_names(declarations: &[OpDecl]) -> HashSet<String> {
    declarations
        .iter()
        .map(|decl| strip_raw_prefix(&decl.name).to_string())
        .collect()
}

fn collect_op_declarations() -> Vec<OpDecl> {
    let manifest_dir = manifest_dir();
    let workspace_root = workspace_root();
    let scan_root = manifest_dir.join("src/codegen/lowering/ops");

    let mut declarations = Vec::new();
    collect_op_declarations_from_dir(&scan_root, &workspace_root, &mut declarations);
    declarations.sort_by(|lhs, rhs| lhs.name.cmp(&rhs.name));

    let mut idx = 1usize;
    while idx < declarations.len() {
        if declarations[idx - 1].name == declarations[idx].name {
            panic!(
                "duplicate op declaration for `{}` at {}:{} and {}:{}",
                declarations[idx].name,
                declarations[idx - 1].source_rel_path,
                declarations[idx - 1].source_line,
                declarations[idx].source_rel_path,
                declarations[idx].source_line
            );
        }
        idx += 1;
    }

    declarations
}

fn collect_op_declarations_from_dir(path: &Path, workspace_root: &Path, out: &mut Vec<OpDecl>) {
    let Ok(entries) = fs::read_dir(path) else {
        return;
    };

    for entry in entries.flatten() {
        let entry_path = entry.path();
        if entry_path.is_dir() {
            collect_op_declarations_from_dir(&entry_path, workspace_root, out);
            continue;
        }
        if entry_path.extension().and_then(|ext| ext.to_str()) != Some("rs") {
            continue;
        }

        let Ok(source) = fs::read_to_string(&entry_path) else {
            continue;
        };
        let rel_path = relative_path(&entry_path, workspace_root);
        extract_op_declarations(&source, &rel_path, out);
    }
}

fn relative_path(path: &Path, workspace_root: &Path) -> String {
    let rel = path.strip_prefix(workspace_root).unwrap_or(path);
    rel.to_string_lossy().replace('\\', "/")
}

fn extract_op_declarations(source: &str, source_rel_path: &str, out: &mut Vec<OpDecl>) {
    for (line_idx, line) in source.lines().enumerate() {
        let line = line.trim_start();
        if !line.starts_with("op!(") {
            continue;
        }

        let source_line = line_idx + 1;
        let decl =
            extract_macro_declaration(line, source_rel_path, source_line).unwrap_or_else(|| {
                panic!(
                    "failed to parse op declaration at {}:{}: {}",
                    source_rel_path, source_line, line
                )
            });
        out.push(decl);
    }
}

fn extract_macro_declaration(
    line: &str,
    source_rel_path: &str,
    source_line: usize,
) -> Option<OpDecl> {
    let args = line.strip_prefix("op!(")?;
    let header = args.split_once("=>")?.0;
    let (name_and_ctx, signature_text) = match header.split_once(';') {
        Some((lhs, rhs)) => (lhs.trim(), rhs.trim()),
        None => (header.trim(), ""),
    };
    let (name, ctx) = parse_name_and_ctx(name_and_ctx)?;
    if !is_ident(name) {
        return None;
    }
    if !is_ident(ctx) {
        return None;
    }

    let signature = if signature_text.is_empty() {
        Vec::new()
    } else {
        let mut out = Vec::new();
        for arg in signature_text.split(',') {
            let (_, token) = arg.split_once(':')?;
            let token = token.trim();
            if !is_ident(token) {
                return None;
            }
            out.push(token.to_string());
        }
        out
    };

    Some(OpDecl {
        name: name.to_string(),
        signature,
        source_rel_path: source_rel_path.to_string(),
        source_line,
    })
}

fn parse_name_and_ctx(value: &str) -> Option<(&str, &str)> {
    if value.matches(',').count() != 1 {
        return None;
    }
    let (name, ctx) = value.split_once(',')?;
    let name = name.trim();
    let ctx = ctx.trim();
    if name.is_empty() || ctx.is_empty() {
        return None;
    }
    Some((name, ctx))
}

fn build_code_bindings(code_names: &[String], handlers: &HashSet<String>) -> Vec<CodeBinding> {
    let mut out = vec![CodeBinding::unbound(); code_names.len()];

    let mut code = 0usize;
    while code < code_names.len() {
        let exact = code_names[code].clone();
        if handlers.contains(&exact) {
            out[code] = CodeBinding {
                handler: Some(exact),
            };
        }
        code += 1;
    }

    out
}

fn validate_declared_signatures(
    code_names: &[String],
    bindings: &[CodeBinding],
    declarations: &[OpDecl],
) {
    let mut by_name = HashMap::<&str, &OpDecl>::new();
    for decl in declarations {
        by_name.insert(strip_raw_prefix(&decl.name), decl);
    }

    let mut code = 0usize;
    while code < code_names.len() {
        let Some(handler) = bindings[code].handler.as_deref() else {
            code += 1;
            continue;
        };

        let decl = by_name
            .get(handler)
            .copied()
            .unwrap_or_else(|| panic!("missing declaration for handler `{handler}`"));

        if let Some(expected) = expected_signature_tokens(&code_names[code]) {
            if decl.signature != expected {
                panic!(
                    "signature token mismatch for `{}`: declared {:?}, expected {:?}",
                    handler, decl.signature, expected
                );
            }
        }

        code += 1;
    }
}

fn expected_signature_tokens(code_name_text: &str) -> Option<Vec<String>> {
    let mut parts = code_name_text.split('_');
    let _mnemonic = parts.next()?;
    let suffix: Vec<&str> = parts.collect();

    let mut out = Vec::with_capacity(suffix.len());
    for token in suffix {
        if !is_supported_signature_token(token) {
            return None;
        }
        out.push(token.to_string());
    }
    Some(out)
}

fn is_supported_signature_token(token: &str) -> bool {
    matches!(token, "r32" | "r64" | "rm32" | "rm64" | "imm32" | "imm64")
}

const RUST_KEYWORDS: &[&str] = &[
    "as", "break", "const", "continue", "crate", "else", "enum", "extern", "false", "fn", "for",
    "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
    "self", "Self", "static", "std", "struct", "super", "trait", "true", "type", "unsafe", "use",
    "where", "while", "async", "await", "dyn", "abstract", "become", "box", "do", "final", "macro",
    "override", "priv", "typeof", "unsized", "virtual", "yield", "try",
];

fn rust_ident(name: &str) -> String {
    if RUST_KEYWORDS.contains(&name) {
        format!("r#{name}")
    } else {
        name.to_string()
    }
}

fn render_code_dispatch_table(bindings: &[CodeBinding]) -> String {
    let mut out = String::new();
    out.push_str("// @generated by crates/backend-aarch64/build.rs\n");
    out.push_str("pub const GENERATED_CODE_COUNT: usize = ");
    out.push_str(&bindings.len().to_string());
    out.push_str(";\n\n");

    out.push_str(
        "const fn build_generated_code_dispatch_table() -> [Option<OpHandler>; GENERATED_CODE_COUNT] {\n",
    );
    out.push_str("    let mut table = [None; GENERATED_CODE_COUNT];\n");
    for (code, binding) in bindings.iter().enumerate() {
        let Some(handler) = binding.handler.as_deref() else {
            continue;
        };
        out.push_str("    table[");
        out.push_str(&code.to_string());
        out.push_str("] = Some(ops::");
        out.push_str(&rust_ident(handler));
        out.push_str(" as OpHandler);\n");
    }
    out.push_str("    table\n");
    out.push_str("}\n");

    out
}

fn render_checklist_markdown(
    code_names: &[String],
    bindings: &[CodeBinding],
    declarations: &[OpDecl],
) -> String {
    let checklist_codes = collect_checklist_code_ids();
    let total = checklist_codes.len();
    let implemented = checklist_codes
        .iter()
        .filter(|&&code| bindings[code].handler.is_some())
        .count();
    let pending = total.saturating_sub(implemented);
    let mut declaration_by_name = HashMap::<&str, &OpDecl>::new();
    for decl in declarations {
        declaration_by_name.insert(strip_raw_prefix(&decl.name), decl);
    }

    let mut out = String::new();
    out.push_str("# op! Implementation Checklist\n\n");
    out.push_str(
        "> Auto-generated by `crates/backend-aarch64/build.rs`. Do not edit manually.\n\n",
    );
    out.push_str("- Total entries: ");
    out.push_str(&total.to_string());
    out.push('\n');
    out.push_str("- Implemented: ");
    out.push_str(&implemented.to_string());
    out.push('\n');
    out.push_str("- Pending: ");
    out.push_str(&pending.to_string());
    out.push_str("\n\n");
    out.push_str("## Implemented\n\n");

    for &code in &checklist_codes {
        let binding = &bindings[code];
        if let Some(handler) = binding.handler.as_deref() {
            let decl = declaration_by_name
                .get(handler)
                .copied()
                .unwrap_or_else(|| panic!("missing declaration source for `{handler}`"));
            let source_label = format!("{}:{}", decl.source_rel_path, decl.source_line);
            let source_href = format!("../{}", decl.source_rel_path);
            out.push_str("- [x] `");
            out.push_str(&code_names[code]);
            out.push_str("` (`code_id=");
            out.push_str(&code.to_string());
            out.push_str("`, at=[");
            out.push_str(&source_label);
            out.push_str("](");
            out.push_str(&source_href);
            out.push_str("))\n");
        }
    }

    out.push_str("\n## Pending\n\n");

    for &code in &checklist_codes {
        let binding = &bindings[code];
        if binding.handler.is_none() {
            out.push_str("- [ ] `");
            out.push_str(&code_names[code]);
            out.push_str("` (`code_id=");
            out.push_str(&code.to_string());
            out.push_str("`)\n");
        }
    }

    out
}

fn binding_summary(code_names: &[String], bindings: &[CodeBinding]) -> (usize, usize, String) {
    let mut bound = 0usize;
    let mut preview = Vec::new();

    for (code, binding) in bindings.iter().enumerate() {
        if binding.handler.is_some() {
            bound += 1;
            continue;
        }
        if preview.len() < 8 {
            preview.push(code_names[code].as_str());
        }
    }

    let preview = preview.join(", ");
    (bound, bindings.len(), preview)
}

fn is_ident(value: &str) -> bool {
    let bare = value.strip_prefix("r#").unwrap_or(value);
    let mut chars = bare.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
}

fn strip_raw_prefix(name: &str) -> &str {
    name.strip_prefix("r#").unwrap_or(name)
}
