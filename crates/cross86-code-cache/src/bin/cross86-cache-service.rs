//! Cross-process artifact cache service for cross86 frontends.

use std::env;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

use cross86_code_cache::{CacheService, ServiceConfig};

fn main() {
    if let Err(error) = run() {
        eprintln!("cross86-cache-service: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let options = Options::parse(env::args().skip(1))?;
    #[cfg(unix)]
    return run_unix(options).map_err(|error| error.to_string());
    #[cfg(not(unix))]
    {
        let _ = options;
        Err("this cache service build currently requires Unix domain sockets".to_owned())
    }
}

#[derive(Debug)]
struct Options {
    socket: PathBuf,
    cache_dir: PathBuf,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut socket = default_socket_path();
        let mut cache_dir = default_cache_dir();
        let mut args = args.peekable();
        while let Some(argument) = args.next() {
            match argument.as_str() {
                "--socket" => {
                    socket = args
                        .next()
                        .map(PathBuf::from)
                        .ok_or_else(|| "--socket requires a path".to_owned())?;
                }
                "--cache-dir" => {
                    cache_dir = args
                        .next()
                        .map(PathBuf::from)
                        .ok_or_else(|| "--cache-dir requires a path".to_owned())?;
                }
                "--help" | "-h" => {
                    println!("usage: cross86-cache-service [--socket PATH] [--cache-dir PATH]");
                    std::process::exit(0);
                }
                _ => return Err(format!("unknown argument: {argument}")),
            }
        }
        Ok(Self { socket, cache_dir })
    }
}

fn default_socket_path() -> PathBuf {
    if let Some(runtime) = env::var_os("XDG_RUNTIME_DIR") {
        return PathBuf::from(runtime).join("cross86/code-cache.sock");
    }
    let user = env::var("USER")
        .unwrap_or_else(|_| "unknown".to_owned())
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
                character
            } else {
                '_'
            }
        })
        .collect::<String>();
    env::temp_dir()
        .join(format!("cross86-{user}"))
        .join("code-cache.sock")
}

fn default_cache_dir() -> PathBuf {
    if let Some(cache) = env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(cache).join("cross86/code-cache");
    }
    if let Some(home) = env::var_os("HOME") {
        return PathBuf::from(home).join(".cache/cross86/code-cache");
    }
    env::temp_dir().join("cross86-code-cache")
}

#[cfg(unix)]
fn run_unix(options: Options) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};

    if let Some(parent) = options.socket.parent()
        && !parent.exists()
    {
        fs::create_dir_all(parent)?;
        fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
    }
    if options.socket.exists() {
        if UnixStream::connect(&options.socket).is_ok() {
            return Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                "cache service is already running",
            ));
        }
        fs::remove_file(&options.socket)?;
    }

    let listener = UnixListener::bind(&options.socket)?;
    fs::set_permissions(&options.socket, fs::Permissions::from_mode(0o600))?;
    let _socket_guard = SocketPathGuard(options.socket.clone());
    let service = Arc::new(
        CacheService::new(ServiceConfig::new(&options.cache_dir))
            .map_err(|error| io::Error::other(error.to_string()))?,
    );
    eprintln!(
        "cross86-cache-service: socket={} cache={}",
        options.socket.display(),
        options.cache_dir.display()
    );
    for connection in listener.incoming() {
        let mut stream = match connection {
            Ok(stream) => stream,
            Err(error) => {
                eprintln!("cross86-cache-service: accept failed: {error}");
                continue;
            }
        };
        let service = Arc::clone(&service);
        thread::spawn(move || {
            if let Err(error) = service.serve_connection(&mut stream) {
                eprintln!("cross86-cache-service: client failed: {error}");
            }
        });
    }
    Ok(())
}

#[cfg(unix)]
struct SocketPathGuard(PathBuf);

#[cfg(unix)]
impl Drop for SocketPathGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
