use alloc::ffi::CString;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use translator_config::ConfigDocument;

use crate::config_environment;
use crate::{LinuxHostEnvironment, abi, hostcalls};

const MAX_CONFIG_BYTES: usize = 1024 * 1024;
const DISTRIBUTION_CONFIG: &[u8] = b"/usr/share/cross86/config.json";
const SYSTEM_CONFIG: &[u8] = b"/etc/cross86/config.json";

#[derive(Clone, Debug)]
pub(crate) struct LoadedConfigLayer {
    pub source: String,
    pub document: ConfigDocument,
}

pub(crate) fn load(environment: &LinuxHostEnvironment) -> Result<Vec<LoadedConfigLayer>, String> {
    let mut layers = Vec::new();
    load_path(DISTRIBUTION_CONFIG, false, &mut layers)?;
    load_path(SYSTEM_CONFIG, false, &mut layers)?;

    if let Some(path) = user_config_path(environment) {
        load_path(&path, false, &mut layers)?;
    }
    if let Some(path) = config_environment::value(environment, b"CROSS86_CONFIG") {
        if path.is_empty() {
            return Err("CROSS86_CONFIG must not be empty".to_string());
        }
        load_path(path, true, &mut layers)?;
    }
    Ok(layers)
}

fn user_config_path(environment: &LinuxHostEnvironment) -> Option<Vec<u8>> {
    if let Some(base) = config_environment::value(environment, b"XDG_CONFIG_HOME")
        && base.starts_with(b"/")
    {
        return Some(join(base, b"cross86/config.json"));
    }
    config_environment::value(environment, b"HOME")
        .filter(|home| home.starts_with(b"/"))
        .map(|home| join(home, b".config/cross86/config.json"))
}

fn join(base: &[u8], suffix: &[u8]) -> Vec<u8> {
    let mut path = Vec::with_capacity(base.len() + suffix.len() + 1);
    path.extend_from_slice(base);
    if !path.ends_with(b"/") {
        path.push(b'/');
    }
    path.extend_from_slice(suffix);
    path
}

fn load_path(
    path: &[u8],
    required: bool,
    layers: &mut Vec<LoadedConfigLayer>,
) -> Result<(), String> {
    let display = String::from_utf8_lossy(path);
    let path =
        CString::new(path).map_err(|_| alloc::format!("config path contains NUL: {display}"))?;
    let fd = match hostcalls::open(&path, abi::O_RDONLY | abi::O_CLOEXEC, 0) {
        Ok(fd) => fd,
        Err(errno) if errno == abi::ENOENT && !required => return Ok(()),
        Err(errno) => {
            return Err(alloc::format!(
                "failed to open config {display}: errno {errno}"
            ));
        }
    };
    let result = read_config(fd, &display);
    hostcalls::close_quietly(fd);
    let bytes = result?;
    let document = ConfigDocument::from_json_with_source(&display, &bytes)
        .map_err(|error| alloc::format!("failed to parse config {display}: {error}"))?;
    layers.push(LoadedConfigLayer {
        source: display.into_owned(),
        document,
    });
    Ok(())
}

fn read_config(fd: i32, display: &str) -> Result<Vec<u8>, String> {
    let stat = hostcalls::fstat(fd)
        .map_err(|errno| alloc::format!("failed to stat config {display}: errno {errno}"))?;
    let size = usize::try_from(stat.st_size)
        .map_err(|_| alloc::format!("config {display} has an invalid size"))?;
    if size > MAX_CONFIG_BYTES {
        return Err(alloc::format!(
            "config {display} exceeds the {MAX_CONFIG_BYTES}-byte limit"
        ));
    }
    let mut bytes = vec![0; size];
    let mut offset = 0;
    while offset < bytes.len() {
        match hostcalls::read(fd, &mut bytes[offset..]) {
            Ok(0) => break,
            Ok(read) => offset += read,
            Err(errno) if errno == abi::EINTR => {}
            Err(errno) => {
                return Err(alloc::format!(
                    "failed to read config {display}: errno {errno}"
                ));
            }
        }
    }
    bytes.truncate(offset);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xdg_path_precedes_home_path() {
        let environment = LinuxHostEnvironment::new(
            [b"loader"],
            [
                b"HOME=/home/test".as_slice(),
                b"XDG_CONFIG_HOME=/tmp/config".as_slice(),
            ],
        );
        assert_eq!(
            user_config_path(&environment),
            Some(b"/tmp/config/cross86/config.json".to_vec())
        );
    }
}
