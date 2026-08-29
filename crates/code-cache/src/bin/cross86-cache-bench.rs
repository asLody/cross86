//! Multi-process benchmark for the cross86 artifact cache service.

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use code_cache::ImageLogIndex;
use code_cache::{
    Aarch64Artifact, ArchiveAccess, ArchiveResponse, ArtifactCodeValidation, ArtifactCompileKey,
    ArtifactDomainKey, ArtifactExecutionExtent, ArtifactKey, ArtifactNamespace, BatchArtifact,
    CacheClient, Digest, GuestCodeRange, GuestMode, ImageArchive, ImageLookup, PROTOCOL_VERSION,
    StatsResponse, VerifiedArtifact,
};

#[cfg(unix)]
type BenchStream = std::os::unix::net::UnixStream;
#[cfg(windows)]
type BenchStream = std::fs::File;

const DEFAULT_PROCESSES: usize = 8;
const DEFAULT_KEYS: usize = 128;
const DEFAULT_COMPILE_MS: u64 = 2;
const DEFAULT_ARTIFACT_BYTES: usize = 4096;
const SERVICE_START_TIMEOUT: Duration = Duration::from_secs(5);
const PERSISTENCE_TIMEOUT: Duration = Duration::from_secs(30);

fn main() {
    if let Err(error) = run() {
        eprintln!("cross86-cache-bench: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let options = Options::parse(env::args().skip(1))?;
    if options.help {
        print_help();
        return Ok(());
    }
    if options.child {
        return run_child(&options);
    }
    run_parent(&options)
}

#[derive(Clone, Debug)]
struct Options {
    child: bool,
    help: bool,
    endpoint: Option<PathBuf>,
    namespace: Option<Digest>,
    child_index: usize,
    processes: usize,
    keys: usize,
    compile_ms: u64,
    artifact_bytes: usize,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            child: false,
            help: false,
            endpoint: None,
            namespace: None,
            child_index: 0,
            processes: DEFAULT_PROCESSES,
            keys: DEFAULT_KEYS,
            compile_ms: DEFAULT_COMPILE_MS,
            artifact_bytes: DEFAULT_ARTIFACT_BYTES,
        };
        let mut args = args.peekable();
        while let Some(argument) = args.next() {
            match argument.as_str() {
                "--child" => options.child = true,
                "--help" | "-h" => options.help = true,
                "--endpoint" => options.endpoint = Some(PathBuf::from(next(&mut args, &argument)?)),
                "--namespace" => {
                    options.namespace = Some(parse_digest(&next(&mut args, &argument)?)?)
                }
                "--child-index" => options.child_index = parse(&mut args, &argument)?,
                "--processes" => options.processes = parse(&mut args, &argument)?,
                "--keys" => options.keys = parse(&mut args, &argument)?,
                "--compile-ms" => options.compile_ms = parse(&mut args, &argument)?,
                "--artifact-bytes" => options.artifact_bytes = parse(&mut args, &argument)?,
                _ => return Err(format!("unknown argument: {argument}")),
            }
        }
        if options.processes == 0 || options.keys == 0 || options.artifact_bytes == 0 {
            return Err("processes, keys, and artifact bytes must be non-zero".to_owned());
        }
        Ok(options)
    }
}

fn next(args: &mut impl Iterator<Item = String>, option: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{option} requires a value"))
}

fn parse<T: core::str::FromStr>(
    args: &mut impl Iterator<Item = String>,
    option: &str,
) -> Result<T, String> {
    next(args, option)?
        .parse()
        .map_err(|_| format!("invalid value for {option}"))
}

fn print_help() {
    println!(
        "usage: cross86-cache-bench [--processes N] [--keys N] \
         [--compile-ms N] [--artifact-bytes N]"
    );
}

fn run_parent(options: &Options) -> Result<(), String> {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let namespace_seed = Digest::hash(format!("cross86-cache-bench-{nonce}").as_bytes());
    let namespace = benchmark_namespace(namespace_seed).digest();
    let root = env::temp_dir().join(format!(
        "cross86-cache-bench-{}-{nonce}",
        std::process::id()
    ));
    let endpoint = benchmark_endpoint(nonce);
    std::fs::create_dir_all(&root).map_err(|error| error.to_string())?;
    let mut service = ServiceGuard::start(&root, &endpoint, namespace)?;

    let before = read_stats(&endpoint, namespace)?;
    let cold_time = run_phase(options, &endpoint, namespace_seed)?;
    let after_cold = wait_for_persistence(&endpoint, namespace, before, options.keys as u64)?;
    let hot_time = run_phase(options, &endpoint, namespace_seed)?;
    let after_hot = read_stats(&endpoint, namespace)?;
    let cold = StatsResponse::difference(after_cold, before);
    let hot = StatsResponse::difference(after_hot, after_cold);
    service.restart(namespace)?;
    let before_disk = read_stats(&endpoint, namespace)?;
    let disk_time = run_phase(options, &endpoint, namespace_seed)?;
    let after_disk = read_stats(&endpoint, namespace)?;
    let disk = StatsResponse::difference(after_disk, before_disk);

    validate_results(options, cold, hot, disk)?;
    print_results(options, cold_time, hot_time, disk_time, cold, hot, disk);
    service.stop();
    Ok(())
}

fn run_phase(options: &Options, endpoint: &Path, namespace: Digest) -> Result<Duration, String> {
    let executable = env::current_exe().map_err(|error| error.to_string())?;
    let namespace = digest_text(namespace);
    let start = Instant::now();
    let mut children = Vec::with_capacity(options.processes);
    for child_index in 0..options.processes {
        let child = Command::new(&executable)
            .arg("--child")
            .arg("--endpoint")
            .arg(endpoint)
            .arg("--namespace")
            .arg(&namespace)
            .arg("--child-index")
            .arg(child_index.to_string())
            .arg("--keys")
            .arg(options.keys.to_string())
            .arg("--compile-ms")
            .arg(options.compile_ms.to_string())
            .arg("--artifact-bytes")
            .arg(options.artifact_bytes.to_string())
            .stdout(Stdio::null())
            .spawn()
            .map_err(|error| format!("failed to start benchmark child: {error}"))?;
        children.push(child);
    }
    for mut child in children {
        let status = child
            .wait()
            .map_err(|error| format!("failed to wait for benchmark child: {error}"))?;
        if !status.success() {
            return Err(format!("benchmark child exited with {status}"));
        }
    }
    Ok(start.elapsed())
}

fn run_child(options: &Options) -> Result<(), String> {
    let endpoint = options
        .endpoint
        .as_deref()
        .ok_or_else(|| "child requires --endpoint".to_owned())?;
    let namespace_seed = options
        .namespace
        .ok_or_else(|| "child requires --namespace".to_owned())?;
    let mut client = connect(endpoint, benchmark_namespace(namespace_seed).digest())?;
    if let ImageLookup::Archive(archive) = client
        .lookup_image(Digest::hash(b"benchmark-image"), Digest::ZERO, 0)
        .map_err(|error| error.to_string())?
    {
        #[cfg(unix)]
        if archive.access == ArchiveAccess::LogFile {
            return verify_log_hits(&archive, namespace_seed, options);
        }
        for offset in 0..options.keys {
            let index = (offset + options.child_index) % options.keys;
            let key = benchmark_key(namespace_seed, index);
            let expected = benchmark_artifact(namespace_seed, index, options.artifact_bytes);
            if !verify_archive_hit(&archive, key, &expected) {
                return Err(format!("artifact mismatch for key {index}"));
            }
        }
        return Ok(());
    }
    let mut artifacts = Vec::with_capacity(options.keys);
    for offset in 0..options.keys {
        let index = (offset + options.child_index) % options.keys;
        let key = benchmark_key(namespace_seed, index);
        let artifact = benchmark_artifact(namespace_seed, index, options.artifact_bytes);
        thread::sleep(Duration::from_millis(options.compile_ms));
        artifacts.push(BatchArtifact {
            key,
            artifact_digest: Digest::hash(&artifact),
            artifact,
        });
    }
    client
        .publish_batch(artifacts)
        .map_err(|error| error.to_string())?;
    Ok(())
}

#[cfg(unix)]
fn verify_log_hits(
    archive: &ArchiveResponse,
    namespace_seed: Digest,
    options: &Options,
) -> Result<(), String> {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let path = PathBuf::from(OsString::from_vec(archive.location.clone()));
    let mut bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let length = usize::try_from(archive.archive_len).map_err(|_| "image log is too large")?;
    if bytes.len() < length {
        return Err("image log is shorter than advertised".to_owned());
    }
    bytes.truncate(length);
    let namespace = benchmark_namespace(namespace_seed).digest();
    let index = ImageLogIndex::parse(&bytes, namespace, archive.image)
        .map_err(|error| error.to_string())?;
    for offset in 0..options.keys {
        let key_index = (offset + options.child_index) % options.keys;
        let key = benchmark_key(namespace_seed, key_index);
        let expected = benchmark_artifact(namespace_seed, key_index, options.artifact_bytes);
        let hit = index
            .find(key.digest())
            .ok_or_else(|| format!("missing artifact for key {key_index}"))?
            .artifact(&bytes)
            .map_err(|error| error.to_string())?;
        if hit != expected {
            return Err(format!("artifact mismatch for key {key_index}"));
        }
    }
    Ok(())
}

fn benchmark_namespace(seed: Digest) -> ArtifactNamespace {
    ArtifactNamespace {
        engine_build: seed,
        backend_abi: Digest::hash(b"benchmark-backend"),
        translation_profile: Digest::hash(b"benchmark-profile"),
        required_host_features: 0,
        guest_mode: GuestMode::X86_64,
    }
}

fn benchmark_key(namespace_seed: Digest, index: usize) -> ArtifactKey {
    ArtifactKey {
        namespace: benchmark_namespace(namespace_seed),
        image: Digest::hash(b"benchmark-image"),
        entry_rva: index as u64,
        compile: ArtifactCompileKey {
            domain: ArtifactDomainKey {
                environment: u32::from_le_bytes(*b"BNCH"),
                extent: ArtifactExecutionExtent::Block,
                backend_profile: 0,
                guest_profile: 0,
            },
            context: 0,
            instruction_limit: 1,
            block_limit: 1,
            single_instruction: false,
            record_source_map: false,
            code_validation: ArtifactCodeValidation::None,
        },
        guest_code: Digest::hash(&index.to_le_bytes()),
        guest_len: 1,
    }
}

fn benchmark_artifact(namespace: Digest, index: usize, len: usize) -> Vec<u8> {
    let seed = benchmark_key(namespace, index).digest();
    let metadata = seed.as_bytes().iter().copied().cycle().take(len).collect();
    let backend = Aarch64Artifact {
        code_words: vec![0xd65f_03c0],
        relocations: Vec::new(),
        metadata,
    }
    .encode()
    .unwrap_or_else(|error| panic!("benchmark backend artifact failed: {error}"));
    VerifiedArtifact {
        guest_code: vec![GuestCodeRange {
            rva: index as u64,
            bytes: vec![index as u8],
        }],
        backend,
    }
    .encode()
    .unwrap_or_else(|error| panic!("benchmark artifact failed: {error}"))
}

fn verify_archive_hit(archive: &ArchiveResponse, key: ArtifactKey, artifact: &[u8]) -> bool {
    #[cfg(unix)]
    {
        use std::ffi::OsString;
        use std::os::unix::ffi::OsStringExt;

        if archive.image != key.image {
            return false;
        }
        let path = PathBuf::from(OsString::from_vec(archive.location.clone()));
        let Ok(mut bytes) = std::fs::read(path) else {
            return false;
        };
        let Ok(length) = usize::try_from(archive.archive_len) else {
            return false;
        };
        if bytes.len() < length {
            return false;
        }
        bytes.truncate(length);
        match archive.access {
            ArchiveAccess::File => {
                Digest::hash(&bytes) == archive.archive_digest
                    && ImageArchive::parse(&bytes)
                        .ok()
                        .and_then(|image| image.find(key.digest()))
                        .is_some_and(|entry| entry.artifact_digest() == Digest::hash(artifact))
            }
            ArchiveAccess::LogFile => {
                ImageLogIndex::parse(&bytes, key.namespace.digest(), key.image)
                    .ok()
                    .and_then(|index| index.find(key.digest()).cloned())
                    .and_then(|entry| entry.artifact(&bytes).ok())
                    .is_some_and(|bytes| bytes == artifact)
            }
            ArchiveAccess::Section | ArchiveAccess::SharedSection => false,
        }
    }
    #[cfg(not(unix))]
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            FILE_MAP_READ, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, OpenFileMappingW,
            UnmapViewOfFile,
        };

        if archive.access != ArchiveAccess::Section || archive.image != key.image {
            return false;
        }
        let Ok(name) = core::str::from_utf8(&archive.location) else {
            return false;
        };
        let mut win32_name = "Local\\".encode_utf16().collect::<Vec<_>>();
        win32_name.extend(name.bytes().map(u16::from));
        win32_name.push(0);
        let handle = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, win32_name.as_ptr()) };
        if handle.is_null() {
            return false;
        }
        let Ok(length) = usize::try_from(archive.archive_len) else {
            unsafe {
                CloseHandle(handle);
            }
            return false;
        };
        let view = unsafe { MapViewOfFile(handle, FILE_MAP_READ, 0, 0, length).Value };
        if view.is_null() {
            unsafe {
                CloseHandle(handle);
            }
            return false;
        }
        let bytes = unsafe { core::slice::from_raw_parts(view.cast(), length) };
        let matches = Digest::hash(bytes) == archive.archive_digest
            && ImageArchive::parse(bytes)
                .ok()
                .and_then(|image| image.find(key.digest()))
                .is_some_and(|entry| entry.artifact_digest() == Digest::hash(artifact));
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view });
            CloseHandle(handle);
        }
        matches
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (archive, key, artifact);
        false
    }
}

fn read_stats(endpoint: &Path, namespace: Digest) -> Result<StatsResponse, String> {
    connect(endpoint, namespace)?
        .stats()
        .map_err(|error| error.to_string())
}

fn wait_for_persistence(
    endpoint: &Path,
    namespace: Digest,
    before: StatsResponse,
    expected: u64,
) -> Result<StatsResponse, String> {
    let deadline = Instant::now() + PERSISTENCE_TIMEOUT;
    loop {
        let stats = read_stats(endpoint, namespace)?;
        if stats.persistence_failures != before.persistence_failures {
            return Err("cache service failed to persist benchmark artifacts".to_owned());
        }
        if stats
            .persisted_artifacts
            .saturating_sub(before.persisted_artifacts)
            >= expected
        {
            return Ok(stats);
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "only {} of {expected} benchmark artifacts persisted before timeout",
                stats
                    .persisted_artifacts
                    .saturating_sub(before.persisted_artifacts)
            ));
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn validate_results(
    options: &Options,
    cold: StatsResponse,
    hot: StatsResponse,
    disk: StatsResponse,
) -> Result<(), String> {
    let expected_artifacts = (options.processes * options.keys) as u64;
    if cold.image_misses != options.processes as u64
        || cold.published_artifacts != expected_artifacts
    {
        return Err(format!(
            "cold phase produced {} image misses and {} artifacts",
            cold.image_misses, cold.published_artifacts
        ));
    }
    if hot.image_hits != options.processes as u64 || hot.image_misses != 0 {
        return Err(format!(
            "hot phase produced {} image hits and {} misses",
            hot.image_hits, hot.image_misses
        ));
    }
    if cold.queue_drops != 0 || hot.queue_drops != 0 {
        return Err("asynchronous store queue dropped benchmark artifacts".to_owned());
    }
    if !(options.keys as u64..=expected_artifacts).contains(&cold.persisted_artifacts)
        || cold.persistence_failures != 0
        || hot.persistence_failures != 0
        || cold.reject_requests != 0
        || hot.reject_requests != 0
        || disk.reject_requests != 0
    {
        return Err(format!(
            "benchmark persistence counters are inconsistent: persisted={} failures={} rejects={}",
            cold.persisted_artifacts, cold.persistence_failures, cold.reject_requests
        ));
    }
    if disk.image_hits != options.processes as u64
        || disk
            .resident_image_hits
            .saturating_add(disk.built_image_hits)
            != disk.image_hits
        || disk.published_artifacts != 0
    {
        return Err(format!(
            "restart phase produced {} image hits, {} built hits, and {} artifacts",
            disk.image_hits, disk.built_image_hits, disk.published_artifacts
        ));
    }
    Ok(())
}

fn print_results(
    options: &Options,
    cold_time: Duration,
    hot_time: Duration,
    disk_time: Duration,
    cold: StatsResponse,
    hot: StatsResponse,
    disk: StatsResponse,
) {
    let uncached_compile_ms =
        options.processes as u128 * options.keys as u128 * u128::from(options.compile_ms);
    let cached_compile_ms = u128::from(cold.published_artifacts) * u128::from(options.compile_ms);
    println!("processes={} keys={}", options.processes, options.keys);
    println!(
        "cold_ms={:.3} hot_ms={:.3} restart_disk_ms={:.3}",
        cold_time.as_secs_f64() * 1000.0,
        hot_time.as_secs_f64() * 1000.0,
        disk_time.as_secs_f64() * 1000.0
    );
    println!(
        "cold_image_hits={} cold_image_misses={} cold_batches={}",
        cold.image_hits, cold.image_misses, cold.publish_batches
    );
    println!(
        "cold_artifacts={} cold_persisted={} persistence_failures={}",
        cold.published_artifacts, cold.persisted_artifacts, cold.persistence_failures
    );
    println!(
        "hot_image_hits={} hot_resident_hits={} hot_built_hits={}",
        hot.image_hits, hot.resident_image_hits, hot.built_image_hits
    );
    println!(
        "restart_image_hits={} restart_resident_hits={} restart_built_hits={}",
        disk.image_hits, disk.resident_image_hits, disk.built_image_hits
    );
    println!(
        "simulated_compile_ms_without_cache={} simulated_compile_ms_with_cache={} saved_ms={}",
        uncached_compile_ms,
        cached_compile_ms,
        uncached_compile_ms.saturating_sub(cached_compile_ms)
    );
}

fn connect(endpoint: &Path, namespace: Digest) -> Result<CacheClient<BenchStream>, String> {
    #[cfg(unix)]
    {
        CacheClient::connect(endpoint, namespace).map_err(|error| error.to_string())
    }
    #[cfg(windows)]
    {
        CacheClient::connect_named_pipe(endpoint, namespace).map_err(|error| error.to_string())
    }
}

fn benchmark_endpoint(_nonce: u128) -> PathBuf {
    #[cfg(unix)]
    {
        PathBuf::from(format!("/tmp/c86b-{}-{_nonce:x}.sock", std::process::id()))
    }
    #[cfg(windows)]
    {
        PathBuf::from(format!(
            r"\\.\pipe\cross86-cache-bench-{}-{nonce}",
            std::process::id(),
            nonce = _nonce
        ))
    }
}

struct ServiceGuard {
    child: Option<Child>,
    root: PathBuf,
    endpoint: PathBuf,
}

impl ServiceGuard {
    fn start(root: &Path, endpoint: &Path, namespace: Digest) -> Result<Self, String> {
        let child = Self::spawn(root, endpoint)?;
        let mut guard = Self {
            child: Some(child),
            root: root.to_owned(),
            endpoint: endpoint.to_owned(),
        };
        guard.wait_ready(namespace)?;
        Ok(guard)
    }

    fn spawn(root: &Path, endpoint: &Path) -> Result<Child, String> {
        let mut executable = env::current_exe().map_err(|error| error.to_string())?;
        executable.set_file_name(if cfg!(windows) {
            "cross86-cache-service.exe"
        } else {
            "cross86-cache-service"
        });
        let version = Command::new(&executable)
            .arg("--protocol-version")
            .stderr(Stdio::null())
            .output()
            .map_err(|error| format!("failed to query {}: {error}", executable.display()))?;
        if !version.status.success()
            || std::str::from_utf8(&version.stdout)
                .ok()
                .and_then(|value| value.trim().parse::<u16>().ok())
                != Some(PROTOCOL_VERSION)
        {
            return Err(format!(
                "{} is not built for cache protocol {PROTOCOL_VERSION}; \
                 rebuild both release binaries together",
                executable.display()
            ));
        }
        Command::new(&executable)
            .arg("--socket")
            .arg(endpoint)
            .arg("--cache-dir")
            .arg(root.join("artifacts"))
            .stdout(Stdio::null())
            .spawn()
            .map_err(|error| format!("failed to start {}: {error}", executable.display()))
    }

    fn wait_ready(&mut self, namespace: Digest) -> Result<(), String> {
        let deadline = Instant::now() + SERVICE_START_TIMEOUT;
        loop {
            if connect(&self.endpoint, namespace).is_ok() {
                return Ok(());
            }
            if self
                .child
                .as_mut()
                .is_some_and(|child| child.try_wait().is_ok_and(|status| status.is_some()))
            {
                return Err("cache service exited during startup".to_owned());
            }
            if Instant::now() >= deadline {
                return Err("cache service did not become ready".to_owned());
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn restart(&mut self, namespace: Digest) -> Result<(), String> {
        self.stop_process();
        self.child = Some(Self::spawn(&self.root, &self.endpoint)?);
        self.wait_ready(namespace)
    }

    fn stop_process(&mut self) {
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = std::fs::remove_file(&self.endpoint);
    }

    fn stop(&mut self) {
        self.stop_process();
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

impl Drop for ServiceGuard {
    fn drop(&mut self) {
        self.stop();
    }
}

trait StatsDifference {
    fn difference(after: Self, before: Self) -> Self;
}

impl StatsDifference for StatsResponse {
    fn difference(after: Self, before: Self) -> Self {
        Self {
            image_hits: after.image_hits.saturating_sub(before.image_hits),
            resident_image_hits: after
                .resident_image_hits
                .saturating_sub(before.resident_image_hits),
            built_image_hits: after
                .built_image_hits
                .saturating_sub(before.built_image_hits),
            image_misses: after.image_misses.saturating_sub(before.image_misses),
            publish_batches: after.publish_batches.saturating_sub(before.publish_batches),
            published_artifacts: after
                .published_artifacts
                .saturating_sub(before.published_artifacts),
            persisted_artifacts: after
                .persisted_artifacts
                .saturating_sub(before.persisted_artifacts),
            persistence_failures: after
                .persistence_failures
                .saturating_sub(before.persistence_failures),
            queue_drops: after.queue_drops.saturating_sub(before.queue_drops),
            artifact_bytes: after.artifact_bytes.saturating_sub(before.artifact_bytes),
            reject_requests: after.reject_requests.saturating_sub(before.reject_requests),
            rejected_artifacts: after
                .rejected_artifacts
                .saturating_sub(before.rejected_artifacts),
            rejected_store_jobs: after
                .rejected_store_jobs
                .saturating_sub(before.rejected_store_jobs),
        }
    }
}

fn digest_text(digest: Digest) -> String {
    String::from_utf8(digest.to_hex().to_vec()).unwrap_or_else(|_| unreachable!())
}

fn parse_digest(text: &str) -> Result<Digest, String> {
    if text.len() != Digest::LEN * 2 {
        return Err("digest must contain 64 hexadecimal characters".to_owned());
    }
    let mut bytes = [0; Digest::LEN];
    for (index, byte) in bytes.iter_mut().enumerate() {
        let offset = index * 2;
        *byte = u8::from_str_radix(&text[offset..offset + 2], 16)
            .map_err(|_| "digest contains non-hexadecimal characters".to_owned())?;
    }
    Ok(Digest::new(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digest_text_round_trips() {
        let digest = Digest::hash(b"benchmark namespace");
        assert_eq!(parse_digest(&digest_text(digest)), Ok(digest));
    }

    #[test]
    fn artifact_generation_is_stable_and_key_specific() {
        let namespace = Digest::hash(b"namespace");
        assert_eq!(
            benchmark_artifact(namespace, 3, 257),
            benchmark_artifact(namespace, 3, 257)
        );
        assert_ne!(
            benchmark_artifact(namespace, 3, 257),
            benchmark_artifact(namespace, 4, 257)
        );
    }
}
