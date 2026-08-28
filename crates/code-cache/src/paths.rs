use std::env;
use std::path::PathBuf;

#[must_use]
pub fn default_unix_socket_path() -> PathBuf {
    let socket = format!("code-cache-v{}.sock", crate::PROTOCOL_VERSION);
    if let Some(runtime) = env::var_os("XDG_RUNTIME_DIR") {
        return PathBuf::from(runtime).join("cross86").join(socket);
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
    env::temp_dir().join(format!("cross86-{user}")).join(socket)
}

#[must_use]
pub fn default_windows_pipe_path() -> PathBuf {
    PathBuf::from(format!(r"\\.\pipe\{}", crate::windows_pipe_basename()))
}

#[must_use]
pub fn default_cache_dir() -> PathBuf {
    #[cfg(windows)]
    if let Some(local) = env::var_os("LOCALAPPDATA") {
        return PathBuf::from(local).join("cross86/code-cache");
    }
    if let Some(cache) = env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(cache).join("cross86/code-cache");
    }
    if let Some(home) = env::var_os("HOME") {
        return PathBuf::from(home).join(".cache/cross86/code-cache");
    }
    env::temp_dir().join("cross86-code-cache")
}

#[cfg(test)]
mod tests {
    #[test]
    fn service_endpoints_follow_the_protocol_version() {
        let windows = crate::windows_pipe_basename();
        assert!(windows.ends_with(&crate::PROTOCOL_VERSION.to_string()));
        assert!(
            super::default_unix_socket_path()
                .ends_with(format!("code-cache-v{}.sock", crate::PROTOCOL_VERSION))
        );
    }
}
