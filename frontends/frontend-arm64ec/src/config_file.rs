use alloc::string::String;
use alloc::vec::Vec;

use translator_config::ConfigDocument;

use crate::ntdll;

const MAX_CONFIG_BYTES: usize = 1024 * 1024;

pub(crate) struct LoadedConfigLayer {
    pub source: String,
    pub document: ConfigDocument,
}

pub(crate) fn load() -> Result<Vec<LoadedConfigLayer>, String> {
    let mut layers = Vec::new();
    if let Some(program_data) = ntdll::environment_variable_ascii(b"ProgramData") {
        load_path(
            &join(&program_data, r"cross86\config.json"),
            false,
            &mut layers,
        )?;
    }
    if let Some(local_app_data) = ntdll::environment_variable_ascii(b"LOCALAPPDATA") {
        load_path(
            &join(&local_app_data, r"cross86\config.json"),
            false,
            &mut layers,
        )?;
    }
    if let Some(path) = ntdll::environment_variable_ascii(b"CROSS86_CONFIG") {
        if path.is_empty() {
            return Err("CROSS86_CONFIG must not be empty".into());
        }
        load_path(&path, true, &mut layers)?;
    }
    Ok(layers)
}

pub(crate) fn forced_profile() -> Result<Option<String>, String> {
    ntdll::environment_variable_ascii(b"CROSS86_PROFILE")
        .map(|value| {
            String::from_utf16(&value).map_err(|_| "CROSS86_PROFILE contains invalid UTF-16".into())
        })
        .transpose()
        .map(|profile| profile.filter(|profile| !profile.is_empty()))
}

fn join(base: &[u16], suffix: &str) -> Vec<u16> {
    let mut path = Vec::with_capacity(base.len() + suffix.len() + 1);
    path.extend_from_slice(base);
    if !path.ends_with(&[b'\\' as u16]) && !path.ends_with(&[b'/' as u16]) {
        path.push(b'\\' as u16);
    }
    path.extend(suffix.encode_utf16());
    path
}

fn load_path(
    path: &[u16],
    required: bool,
    layers: &mut Vec<LoadedConfigLayer>,
) -> Result<(), String> {
    let display = String::from_utf16_lossy(path);
    let bytes = match ntdll::read_file(path, MAX_CONFIG_BYTES) {
        Ok(Some(bytes)) => bytes,
        Ok(None) if !required => return Ok(()),
        Ok(None) => return Err(alloc::format!("configuration file not found: {display}")),
        Err(error) => {
            return Err(alloc::format!(
                "failed to read configuration {display}: {error:?}"
            ));
        }
    };
    let document = ConfigDocument::from_json(&bytes)
        .map_err(|error| alloc::format!("failed to parse configuration {display}: {error}"))?;
    layers.push(LoadedConfigLayer {
        source: display,
        document,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::join;

    fn wide(value: &str) -> Vec<u16> {
        value.encode_utf16().collect()
    }

    #[test]
    fn windows_config_path_joins_once() {
        assert_eq!(
            join(
                &wide(r"C:\Users\test\AppData\Local"),
                r"cross86\config.json"
            ),
            wide(r"C:\Users\test\AppData\Local\cross86\config.json")
        );
    }
}
