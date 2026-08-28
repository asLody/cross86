//! Cross-process artifact cache service for cross86 frontends.

use std::env;
#[cfg(unix)]
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;

#[cfg(unix)]
use code_cache::default_unix_socket_path;
#[cfg(windows)]
use code_cache::windows_ready_event_basename;
use code_cache::{
    CacheClient, CacheService, Digest, PROTOCOL_VERSION, ServiceConfig, default_cache_dir,
};

fn main() {
    if let Err(error) = run() {
        eprintln!("cross86-cache-service: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let options = Options::parse(env::args().skip(1))?;
    if options.protocol_version {
        println!("{PROTOCOL_VERSION}");
        return Ok(());
    }
    if options.stats {
        return print_stats(&options.socket);
    }
    #[cfg(unix)]
    return run_unix(options).map_err(|error| error.to_string());
    #[cfg(windows)]
    return run_windows(options).map_err(|error| error.to_string());
    #[cfg(not(any(unix, windows)))]
    return {
        let _ = options;
        Err("this cache service build requires Unix sockets or Windows named pipes".to_owned())
    };
}

#[derive(Debug)]
struct Options {
    socket: PathBuf,
    cache_dir: PathBuf,
    stats: bool,
    protocol_version: bool,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut socket = default_endpoint();
        let mut cache_dir = default_cache_dir();
        let mut stats = false;
        let mut protocol_version = false;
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
                "--stats" => stats = true,
                "--protocol-version" => protocol_version = true,
                "--help" | "-h" => {
                    println!(
                        "usage: cross86-cache-service [--socket PATH] [--cache-dir PATH] \
                         [--stats] [--protocol-version]"
                    );
                    std::process::exit(0);
                }
                _ => return Err(format!("unknown argument: {argument}")),
            }
        }
        Ok(Self {
            socket,
            cache_dir,
            stats,
            protocol_version,
        })
    }
}

fn print_stats(endpoint: &std::path::Path) -> Result<(), String> {
    #[cfg(unix)]
    let mut client =
        CacheClient::connect(endpoint, Digest::ZERO).map_err(|error| error.to_string())?;
    #[cfg(windows)]
    let mut client = CacheClient::connect_named_pipe(endpoint, Digest::ZERO)
        .map_err(|error| error.to_string())?;
    let stats = client.stats().map_err(|error| error.to_string())?;
    println!(
        "hits={} memory_hits={} disk_hits={} misses={} leases={} waited_acquires={} \
         wait_cycles={} pending={} stores={} persisted_stores={} persistence_failures={} \
         store_queue_drops={} bytes={} reject_requests={} rejected_artifacts={} \
         rejected_store_jobs={}",
        stats.hits,
        stats.memory_hits,
        stats.disk_hits,
        stats.misses,
        stats.leases,
        stats.waited_acquires,
        stats.wait_cycles,
        stats.pending,
        stats.stores,
        stats.persisted_stores,
        stats.persistence_failures,
        stats.store_queue_drops,
        stats.bytes,
        stats.reject_requests,
        stats.rejected_artifacts,
        stats.rejected_store_jobs
    );
    Ok(())
}

fn default_endpoint() -> PathBuf {
    #[cfg(unix)]
    {
        default_unix_socket_path()
    }
    #[cfg(windows)]
    {
        code_cache::default_windows_pipe_path()
    }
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

#[cfg(windows)]
fn run_windows(options: Options) -> io::Result<()> {
    use std::fs::File;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use std::ptr;

    use windows_sys::Win32::Foundation::{ERROR_PIPE_CONNECTED, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_FIRST_PIPE_INSTANCE, PIPE_ACCESS_DUPLEX,
    };
    use windows_sys::Win32::System::Pipes::{
        ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, PIPE_READMODE_BYTE,
        PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
    };
    use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

    let name = options
        .socket
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect::<Vec<_>>();
    let ready_name = format!("Local\\{}", windows_ready_event_basename())
        .encode_utf16()
        .chain(Some(0))
        .collect::<Vec<_>>();
    let ready_event = unsafe { CreateEventW(ptr::null(), 1, 0, ready_name.as_ptr()) };
    if ready_event.is_null() {
        return Err(io::Error::last_os_error());
    }
    let ready_event = unsafe { OwnedHandle::from_raw_handle(ready_event as _) };
    let service = Arc::new(
        CacheService::new(ServiceConfig::new(&options.cache_dir))
            .map_err(|error| io::Error::other(error.to_string()))?,
    );
    eprintln!(
        "cross86-cache-service: pipe={} cache={}",
        options.socket.display(),
        options.cache_dir.display()
    );
    let mut first_instance = true;
    loop {
        let open_mode = PIPE_ACCESS_DUPLEX
            | if first_instance {
                FILE_FLAG_FIRST_PIPE_INSTANCE
            } else {
                0
            };
        let handle = unsafe {
            CreateNamedPipeW(
                name.as_ptr(),
                open_mode,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                64 * 1024,
                64 * 1024,
                0,
                ptr::null(),
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        if first_instance {
            first_instance = false;
            if unsafe { SetEvent(ready_event.as_raw_handle() as _) } == 0 {
                drop(unsafe { File::from_raw_handle(handle as _) });
                return Err(io::Error::last_os_error());
            }
        }
        let connected = unsafe { ConnectNamedPipe(handle, ptr::null_mut()) } != 0;
        if !connected
            && io::Error::last_os_error().raw_os_error() != Some(ERROR_PIPE_CONNECTED as i32)
        {
            drop(unsafe { File::from_raw_handle(handle as _) });
            continue;
        }
        let service = Arc::clone(&service);
        let handle = handle as usize;
        thread::spawn(move || {
            let mut stream = unsafe { File::from_raw_handle(handle as _) };
            if let Err(error) = service.serve_connection(&mut stream) {
                eprintln!("cross86-cache-service: client failed: {error}");
            }
            unsafe {
                DisconnectNamedPipe(stream.as_raw_handle() as _);
            }
        });
    }
}

#[cfg(unix)]
struct SocketPathGuard(PathBuf);

#[cfg(unix)]
impl Drop for SocketPathGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}
