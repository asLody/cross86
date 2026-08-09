//! Run the FEX gVisor test binaries through cross86 loader-linux and
//! summarize pass/fail results.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, ExitStatus, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand};

const DEFAULT_FEX_ROOT: &str = "refer/FEX";
const DEFAULT_LOADER: &str = "target/release/loader-linux";
const DEFAULT_TIMEOUT_SECS: u64 = 300;

#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Run FEX gVisor tests through cross86 loader-linux"
)]
struct Args {
    #[arg(long, default_value = DEFAULT_FEX_ROOT)]
    fex_root: PathBuf,

    #[arg(long, default_value = DEFAULT_LOADER)]
    loader: PathBuf,

    #[arg(long, default_value_t = DEFAULT_TIMEOUT_SECS)]
    timeout_secs: u64,

    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// List discovered gVisor tests and their metadata.
    List {
        #[arg(long)]
        pattern: Option<String>,

        #[arg(long)]
        include_disabled: bool,
    },
    /// Run gVisor tests through loader-linux.
    Run {
        #[arg(long)]
        pattern: Option<String>,

        #[arg(long)]
        include_disabled: bool,

        #[arg(long)]
        max_tests: Option<usize>,

        #[arg(long)]
        stop_on_fail: bool,
    },
}

#[derive(Clone, Debug)]
struct Manifest {
    tests: Vec<TestCase>,
}

#[derive(Clone, Debug)]
struct TestCase {
    name: String,
    binary: PathBuf,
    expected: i32,
    disabled: bool,
    known_failure: bool,
    flake: bool,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum RunKind {
    Pass,
    Skip,
    Xfail,
    Fail,
    Xpass,
}

impl fmt::Display for RunKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pass => write!(f, "PASS"),
            Self::Skip => write!(f, "SKIP"),
            Self::Xfail => write!(f, "XFAIL"),
            Self::Fail => write!(f, "FAIL"),
            Self::Xpass => write!(f, "XPASS"),
        }
    }
}

#[derive(Debug)]
struct RunResult {
    kind: RunKind,
    expected: i32,
    actual: Option<i32>,
    tries: usize,
    detail: Option<String>,
}

#[derive(Default)]
struct Summary {
    pass: usize,
    skip: usize,
    xfail: usize,
    fail: usize,
    xpass: usize,
}

impl Summary {
    fn record(&mut self, kind: RunKind) {
        match kind {
            RunKind::Pass => self.pass += 1,
            RunKind::Skip => self.skip += 1,
            RunKind::Xfail => self.xfail += 1,
            RunKind::Fail => self.fail += 1,
            RunKind::Xpass => self.xpass += 1,
        }
    }

    fn is_success(&self) -> bool {
        self.fail == 0 && self.xpass == 0
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(err) => {
            eprintln!("gvisor-runner: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<ExitCode, Box<dyn Error>> {
    let args = Args::parse();
    let manifest = Manifest::load(&args.fex_root)?;

    match args.cmd {
        Cmd::List {
            pattern,
            include_disabled,
        } => {
            for test in manifest.filtered(pattern.as_deref(), include_disabled) {
                println!(
                    "{:>5} {:>5} {:>5} exit={:<3} {}",
                    if test.disabled { "DIS" } else { "-" },
                    if test.known_failure { "XFAIL" } else { "-" },
                    if test.flake { "FLAKE" } else { "-" },
                    test.expected,
                    test.name
                );
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Run {
            ref pattern,
            include_disabled,
            max_tests,
            stop_on_fail,
        } => {
            let tests = manifest.filtered(pattern.as_deref(), include_disabled);
            run_tests(&args, tests, include_disabled, max_tests, stop_on_fail)
        }
    }
}

fn run_tests(
    args: &Args,
    tests: Vec<TestCase>,
    include_disabled: bool,
    max_tests: Option<usize>,
    stop_on_fail: bool,
) -> Result<ExitCode, Box<dyn Error>> {
    if tests.is_empty() {
        return Err("no gVisor tests matched".into());
    }

    let workspace = std::env::current_dir()?;
    let loader = absolutize(&workspace, &args.loader);
    let mut summary = Summary::default();

    for (idx, test) in tests.into_iter().enumerate() {
        if max_tests.is_some_and(|limit| idx >= limit) {
            break;
        }

        let result = run_one(
            args.timeout_secs,
            &workspace,
            &loader,
            &test,
            include_disabled,
        )?;
        summary.record(result.kind);
        println!(
            "[{:>5}] expected={} actual={} tries={} {}",
            result.kind,
            result.expected,
            result
                .actual
                .map_or_else(|| "-".to_string(), |code| code.to_string()),
            result.tries,
            test.name
        );
        if let Some(detail) = &result.detail {
            println!("         {detail}");
        }

        if stop_on_fail && matches!(result.kind, RunKind::Fail | RunKind::Xpass) {
            break;
        }
    }

    println!(
        "summary: pass={} skip={} xfail={} fail={} xpass={}",
        summary.pass, summary.skip, summary.xfail, summary.fail, summary.xpass
    );

    Ok(if summary.is_success() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn run_one(
    timeout_secs: u64,
    workspace: &Path,
    loader: &Path,
    test: &TestCase,
    include_disabled: bool,
) -> Result<RunResult, Box<dyn Error>> {
    if test.disabled && !include_disabled {
        return Ok(RunResult {
            kind: RunKind::Skip,
            expected: test.expected,
            actual: None,
            tries: 0,
            detail: None,
        });
    }

    if test.expected == 0 {
        let binary = absolutize(workspace, &test.binary);
        if let Ok(cases) = list_gtest_cases(timeout_secs, workspace, loader, &binary) {
            if !cases.is_empty() {
                return run_gtest_cases(timeout_secs, workspace, loader, test, &binary, &cases);
            }
        }
    }

    let tries = if test.flake { 5 } else { 1 };
    let binary = absolutize(workspace, &test.binary);
    let mut actual = None;

    for _ in 0..tries {
        let status = run_loader(timeout_secs, workspace, loader, &binary, &[], &[])?;
        actual = status.code();
        if actual == Some(test.expected) {
            break;
        }
    }

    let actual = actual.ok_or("test process terminated without exit code")?;
    let kind = classify_result(test, actual);
    Ok(RunResult {
        kind,
        expected: test.expected,
        actual: Some(actual),
        tries,
        detail: None,
    })
}

fn classify_result(test: &TestCase, actual: i32) -> RunKind {
    if actual == test.expected {
        if test.known_failure {
            RunKind::Xpass
        } else {
            RunKind::Pass
        }
    } else if test.known_failure {
        RunKind::Xfail
    } else {
        RunKind::Fail
    }
}

fn run_gtest_cases(
    timeout_secs: u64,
    workspace: &Path,
    loader: &Path,
    test: &TestCase,
    binary: &Path,
    cases: &[String],
) -> Result<RunResult, Box<dyn Error>> {
    let tries_per_case = if test.flake { 5 } else { 1 };
    let mut total_tries = 0;

    for case in cases {
        let args = [format!("--gtest_filter={case}")];
        let mut actual = None;

        for _ in 0..tries_per_case {
            total_tries += 1;
            let tmpdir = create_case_tmpdir(&test.name, case)?;
            let tmpdir_string = tmpdir.to_string_lossy().into_owned();
            let envs = [
                ("TEST_TMPDIR".to_string(), tmpdir_string.clone()),
                ("TMPDIR".to_string(), tmpdir_string),
            ];
            let status = run_loader(timeout_secs, workspace, loader, binary, &args, &envs)?;
            actual = status.code();
            cleanup_tmpdir(&tmpdir);
            if actual == Some(0) {
                break;
            }
        }

        let actual = actual.ok_or("test process terminated without exit code")?;
        if actual != 0 {
            return Ok(RunResult {
                kind: classify_result(test, actual),
                expected: test.expected,
                actual: Some(actual),
                tries: total_tries,
                detail: Some(format!("failing case: {case}")),
            });
        }
    }

    Ok(RunResult {
        kind: classify_result(test, 0),
        expected: test.expected,
        actual: Some(0),
        tries: total_tries,
        detail: Some(format!("split into {} gtest cases", cases.len())),
    })
}

fn run_loader(
    timeout_secs: u64,
    workspace: &Path,
    loader: &Path,
    binary: &Path,
    guest_args: &[String],
    envs: &[(String, String)],
) -> Result<ExitStatus, Box<dyn Error>> {
    let mut cmd = loader_command(timeout_secs, workspace, loader, binary, guest_args, envs);
    Ok(cmd.status()?)
}

fn run_loader_output(
    timeout_secs: u64,
    workspace: &Path,
    loader: &Path,
    binary: &Path,
    guest_args: &[String],
    envs: &[(String, String)],
) -> Result<Output, Box<dyn Error>> {
    let mut cmd = loader_command(timeout_secs, workspace, loader, binary, guest_args, envs);
    Ok(cmd.output()?)
}

fn list_gtest_cases(
    timeout_secs: u64,
    workspace: &Path,
    loader: &Path,
    binary: &Path,
) -> Result<Vec<String>, Box<dyn Error>> {
    let args = [String::from("--gtest_list_tests")];
    let output = run_loader_output(timeout_secs, workspace, loader, binary, &args, &[])?;
    if !output.status.success() {
        return Err(format!(
            "gtest discovery failed for {}: {}",
            binary.display(),
            output.status
        )
        .into());
    }
    Ok(parse_gtest_cases(&String::from_utf8_lossy(&output.stdout)))
}

fn parse_gtest_cases(output: &str) -> Vec<String> {
    let mut cases = Vec::new();
    let mut current_suite = String::new();

    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let indented = line.as_bytes().first().is_some_and(u8::is_ascii_whitespace);
        if !indented && trimmed.ends_with('.') {
            current_suite.clear();
            current_suite.push_str(trimmed.trim_end_matches('.'));
            continue;
        }
        if current_suite.is_empty() {
            continue;
        }

        let case_name = trimmed.split('#').next().unwrap_or("").trim_end();
        if !case_name.is_empty() {
            cases.push(format!("{current_suite}.{case_name}"));
        }
    }

    cases
}

fn loader_command(
    timeout_secs: u64,
    workspace: &Path,
    loader: &Path,
    binary: &Path,
    guest_args: &[String],
    envs: &[(String, String)],
) -> Command {
    let mut cmd = Command::new("timeout");
    cmd.current_dir(workspace)
        .arg(format!("{timeout_secs}s"))
        .arg(loader)
        .arg(binary)
        .args(guest_args);
    for (key, value) in envs {
        cmd.env(key, value);
    }
    cmd
}

impl Manifest {
    fn load(fex_root: &Path) -> Result<Self, Box<dyn Error>> {
        let tests_root = fex_root.join("External/fex-gvisor-tests-bins");
        if !tests_root.exists() {
            return Err(format!("missing gVisor test root: {}", tests_root.display()).into());
        }

        let gvisor_meta = fex_root.join("unittests/gvisor-tests");
        let disabled = load_name_file(&gvisor_meta.join("Disabled_Tests"))?;
        let known = load_name_file(&gvisor_meta.join("Known_Failures"))?;
        let flakes = load_name_file(&gvisor_meta.join("Flake_Tests"))?;
        let expected = load_expected_file(&gvisor_meta.join("Expected_Output"))?;

        let mut tests = discover_tests(&tests_root)?
            .into_iter()
            .map(|(name, binary)| TestCase {
                expected: *expected.get(&name).unwrap_or(&0),
                disabled: disabled.contains(&name),
                known_failure: known.contains(&name),
                flake: flakes.contains(&name),
                name,
                binary,
            })
            .collect::<Vec<_>>();
        tests.sort_by(|lhs, rhs| lhs.name.cmp(&rhs.name));
        Ok(Self { tests })
    }

    fn filtered(&self, pattern: Option<&str>, include_disabled: bool) -> Vec<TestCase> {
        self.tests
            .iter()
            .filter(|test| include_disabled || !test.disabled)
            .filter(|test| pattern.is_none_or(|needle| test.name.contains(needle)))
            .cloned()
            .collect()
    }
}

fn discover_tests(root: &Path) -> Result<Vec<(String, PathBuf)>, Box<dyn Error>> {
    let mut out = Vec::new();
    walk_tests(root, root, &mut out)?;
    Ok(out)
}

fn walk_tests(
    root: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), Box<dyn Error>> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let ty = entry.file_type()?;
        if ty.is_dir() {
            walk_tests(root, &path, out)?;
            continue;
        }
        if !ty.is_file() || path.extension().is_some() {
            continue;
        }
        if !path
            .file_name()
            .and_then(OsStr::to_str)
            .is_some_and(|name| name.ends_with("_test"))
        {
            continue;
        }
        let rel = path.strip_prefix(root)?;
        out.push((test_name_from_relative(rel), path));
    }
    Ok(())
}

fn test_name_from_relative(path: &Path) -> String {
    path.components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("-")
}

fn load_name_file(path: &Path) -> Result<BTreeSet<String>, Box<dyn Error>> {
    let mut out = BTreeSet::new();
    if !path.exists() {
        return Ok(out);
    }
    for line in fs::read_to_string(path)?.lines() {
        let test = strip_comment(line);
        if !test.is_empty() {
            out.insert(test.to_string());
        }
    }
    Ok(out)
}

fn load_expected_file(path: &Path) -> Result<BTreeMap<String, i32>, Box<dyn Error>> {
    let mut out = BTreeMap::new();
    if !path.exists() {
        return Ok(out);
    }
    for line in fs::read_to_string(path)?.lines() {
        let trimmed = strip_comment(line);
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(name) = parts.next() else { continue };
        let Some(code) = parts.next() else { continue };
        out.insert(name.to_string(), code.parse()?);
    }
    Ok(out)
}

fn strip_comment(line: &str) -> &str {
    line.split('#').next().unwrap_or("").trim()
}

fn absolutize(base: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

fn create_case_tmpdir(test_name: &str, case_name: &str) -> Result<PathBuf, Box<dyn Error>> {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let path = std::env::temp_dir()
        .join("cross86-gvisor-runner")
        .join(sanitize_path_component(test_name))
        .join(format!("{}-{stamp}", sanitize_path_component(case_name)));
    fs::create_dir_all(&path)?;
    Ok(path)
}

fn sanitize_path_component(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    out
}

fn cleanup_tmpdir(path: &Path) {
    if !path.exists() {
        return;
    }
    make_tree_user_writable(path);
    let _ = fs::remove_dir_all(path);
}

fn make_tree_user_writable(path: &Path) {
    if let Ok(metadata) = fs::symlink_metadata(path) {
        let mode = if metadata.is_dir() { 0o700 } else { 0o600 };
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
        if metadata.is_dir() {
            if let Ok(entries) = fs::read_dir(path) {
                for entry in entries.flatten() {
                    make_tree_user_writable(&entry.path());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_test_name_matches_fex_style() {
        let path = Path::new("net/socket_test");
        assert_eq!(test_name_from_relative(path), "net-socket_test");
    }

    #[test]
    fn comment_stripping_keeps_payload() {
        assert_eq!(strip_comment("foo_test # note"), "foo_test");
        assert_eq!(strip_comment("   "), "");
    }

    #[test]
    fn classify_matches_known_failure_rules() {
        let test = TestCase {
            name: "foo_test".to_string(),
            binary: PathBuf::from("foo_test"),
            expected: 0,
            disabled: false,
            known_failure: true,
            flake: false,
        };
        assert_eq!(classify_result(&test, 1), RunKind::Xfail);
        assert_eq!(classify_result(&test, 0), RunKind::Xpass);
    }

    #[test]
    fn parses_gtest_case_listing() {
        let listing = concat!(
            "OpenTest.\n",
            "  OTrunc\n",
            "  OTruncAndReadOnlyDir\n",
            "AbsAndRelTarget/ParamSymlinkTest.\n",
            "  CreatLinkCreatesTarget/0  # GetParam() = false\n",
        );
        assert_eq!(
            parse_gtest_cases(listing),
            vec![
                "OpenTest.OTrunc".to_string(),
                "OpenTest.OTruncAndReadOnlyDir".to_string(),
                "AbsAndRelTarget/ParamSymlinkTest.CreatLinkCreatesTarget/0".to_string(),
            ]
        );
    }

    #[test]
    fn parses_gtest_case_listing_without_indent() {
        let listing = concat!("OpenTest.\n", "OTrunc\n", "OTruncAndReadOnlyDir\n",);
        assert_eq!(
            parse_gtest_cases(listing),
            vec![
                "OpenTest.OTrunc".to_string(),
                "OpenTest.OTruncAndReadOnlyDir".to_string(),
            ]
        );
    }
}
