use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::fmt;
use core::ptr;

use backend_aarch64::TscClock;
use translator_config::{
    ConfigDocument, ConfigResolver, EnvironmentOverrides, FrontendCapabilities, ProcessConfig,
    ProgramArch, ProgramDescriptor, ProgramFrontend, ProgramPlatform, ResolvedProcessConfig,
    parse_env_lookup,
};

const STATUS_BUFFER_TOO_SMALL: i32 = 0xc000_0023_u32 as i32;
const STATUS_END_OF_FILE: i32 = 0xc000_0011_u32 as i32;
const STATUS_NO_SUCH_FILE: i32 = 0xc000_000f_u32 as i32;
const STATUS_OBJECT_NAME_NOT_FOUND: i32 = 0xc000_0034_u32 as i32;
const STATUS_OBJECT_PATH_NOT_FOUND: i32 = 0xc000_003a_u32 as i32;
const STATUS_UNSUCCESSFUL: i32 = 0xc000_0001_u32 as i32;
const GENERIC_READ: u32 = 0x8000_0000;
const SYNCHRONIZE: u32 = 0x0010_0000;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
const FILE_SHARE_READ: u32 = 1;
const FILE_SHARE_WRITE: u32 = 2;
const FILE_SHARE_DELETE: u32 = 4;
const FILE_OPEN: u32 = 1;
const FILE_SYNCHRONOUS_IO_NONALERT: u32 = 0x20;
const FILE_NON_DIRECTORY_FILE: u32 = 0x40;
const FILE_STANDARD_INFORMATION_CLASS: u32 = 5;
const MAX_CONFIG_BYTES: usize = 1024 * 1024;

pub struct LoadedConfigLayer {
    pub source: String,
    pub document: ConfigDocument,
}

pub struct WindowsResolveRequest<'a> {
    pub base: ProcessConfig,
    pub main_module_path: &'a [u16],
    pub is_wine: bool,
    pub arch: ProgramArch,
    pub frontend: ProgramFrontend,
    pub capabilities: FrontendCapabilities,
    pub expose_unscaled_tsc_cpuid: bool,
    pub enable_hardware_tso: fn() -> bool,
}

pub fn resolve_process_config(
    request: WindowsResolveRequest<'_>,
) -> Result<ResolvedProcessConfig, String> {
    let mut program = ProgramDescriptor::from_path(
        String::from_utf16_lossy(request.main_module_path),
        if request.is_wine {
            ProgramPlatform::Wine
        } else {
            ProgramPlatform::Windows
        },
    )
    .with_arch(request.arch)
    .with_frontend(request.frontend);
    if let Some(app_id) = environment_variable_ascii(b"SteamAppId") {
        program = program.with_steam_app_id(String::from_utf16_lossy(&app_id));
    }

    let mut resolver = ConfigResolver::new(request.base);
    for layer in load()? {
        resolver
            .push_document(layer.source, layer.document)
            .map_err(|error| error.to_string())?;
    }
    let env = environment_overrides()?;
    let mut resolved = resolver
        .resolve_for_frontend(
            &program,
            forced_profile()?.as_deref(),
            &[("environment", &env.patch)],
            Some(request.capabilities),
            env.strict,
        )
        .map_err(|error| error.to_string())?;

    let hardware_tso =
        resolved.config.translation.use_hardware_tso && (request.enable_hardware_tso)();
    resolved.config.translation = resolved
        .config
        .translation
        .with_hardware_tso_enabled(hardware_tso);
    resolved.config.translation.tsc = TscClock::for_host_counter(
        TscClock::read_host_counter_hz(),
        resolved.config.scale_small_tsc,
        request.expose_unscaled_tsc_cpuid,
    );
    Ok(resolved)
}

pub fn log_resolved_config(
    frontend: &str,
    main_module_path: &[u16],
    resolved: &ResolvedProcessConfig,
    mut emit: impl FnMut(&str),
) {
    let path = String::from_utf16_lossy(main_module_path);
    emit(&resolved.format_summary(frontend, &path));
    for applied in &resolved.applied {
        emit(&format!(
            "{frontend} config source: {} profile={}",
            applied.layer,
            applied.profile.as_deref().unwrap_or("<defaults>"),
        ));
    }
    for warning in &resolved.warnings {
        emit(&format!("{frontend} config warning: {warning}"));
    }
}

pub fn environment_overrides() -> Result<EnvironmentOverrides, String> {
    parse_env_lookup(|name| {
        let Some(wide) = environment_variable_ascii(name.as_bytes()) else {
            return Ok(None);
        };
        let value = String::from_utf16(&wide).map_err(|_| "contains invalid UTF-16".to_string())?;
        Ok(Some(value))
    })
    .map_err(|error| error.to_string())
}

pub fn load() -> Result<Vec<LoadedConfigLayer>, String> {
    let mut layers = Vec::new();
    if let Some(program_data) = environment_variable_ascii(b"ProgramData") {
        load_path(
            &join(&program_data, r"cross86\config.json"),
            false,
            &mut layers,
        )?;
    }
    if let Some(local_app_data) = environment_variable_ascii(b"LOCALAPPDATA") {
        load_path(
            &join(&local_app_data, r"cross86\config.json"),
            false,
            &mut layers,
        )?;
    }
    if let Some(path) = environment_variable_ascii(b"CROSS86_CONFIG") {
        if path.is_empty() {
            return Err("CROSS86_CONFIG must not be empty".into());
        }
        load_path(&path, true, &mut layers)?;
    }
    Ok(layers)
}

pub fn forced_profile() -> Result<Option<String>, String> {
    environment_variable_ascii(b"CROSS86_PROFILE")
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
    let bytes = match read_file(path, MAX_CONFIG_BYTES) {
        Ok(Some(bytes)) => bytes,
        Ok(None) if !required => return Ok(()),
        Ok(None) => return Err(format!("configuration file not found: {display}")),
        Err(error) => {
            return Err(format!("failed to read configuration {display}: {error}"));
        }
    };
    let document = ConfigDocument::from_json_with_source(&display, &bytes)
        .map_err(|error| format!("failed to parse configuration {display}: {error}"))?;
    layers.push(LoadedConfigLayer {
        source: display,
        document,
    });
    Ok(())
}

fn environment_variable(name: &[u16]) -> Option<Vec<u16>> {
    let name = make_unicode_string(name)?;
    let mut value = UnicodeString {
        length: 0,
        capacity: 0,
        buffer: ptr::null(),
    };
    let mut status = unsafe { RtlQueryEnvironmentVariable_U(ptr::null_mut(), &name, &mut value) };
    if status == 0 {
        return Some(Vec::new());
    }
    while status == STATUS_BUFFER_TOO_SMALL {
        if value.length % size_of::<u16>() as u16 != 0 {
            return None;
        }
        let mut buffer = vec![0_u16; usize::from(value.length) / size_of::<u16>()];
        value.capacity = value.length;
        value.length = 0;
        value.buffer = buffer.as_mut_ptr();
        status = unsafe { RtlQueryEnvironmentVariable_U(ptr::null_mut(), &name, &mut value) };
        if status == 0 {
            buffer.truncate(usize::from(value.length) / size_of::<u16>());
            return Some(buffer);
        }
    }
    None
}

pub fn environment_variable_ascii(name: &[u8]) -> Option<Vec<u16>> {
    let name = name.iter().copied().map(u16::from).collect::<Vec<_>>();
    environment_variable(&name)
}

pub fn environment_variable_is_one_ascii(name: &[u8]) -> bool {
    environment_variable_ascii(name).as_deref() == Some(&[u16::from(b'1')])
}

pub fn read_file(path: &[u16], max_bytes: usize) -> Result<Option<Vec<u8>>, ReadFileError> {
    let path = nt_path(path).ok_or(ReadFileError::InvalidPath)?;
    let name = make_unicode_string(&path).ok_or(ReadFileError::TooLarge)?;
    let attributes = object_attributes(&name);
    let mut handle = ptr::null_mut();
    let mut status = IoStatusBlock {
        status: 0,
        information: 0,
    };
    let result = unsafe {
        NtCreateFile(
            &mut handle,
            GENERIC_READ | SYNCHRONIZE,
            &attributes,
            &mut status,
            ptr::null(),
            FILE_ATTRIBUTE_NORMAL,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_OPEN,
            FILE_SYNCHRONOUS_IO_NONALERT | FILE_NON_DIRECTORY_FILE,
            ptr::null(),
            0,
        )
    };
    if matches!(
        result,
        STATUS_NO_SUCH_FILE | STATUS_OBJECT_NAME_NOT_FOUND | STATUS_OBJECT_PATH_NOT_FOUND
    ) {
        return Ok(None);
    }
    if result < 0 || handle.is_null() {
        return Err(ReadFileError::NtStatus(result));
    }
    let handle = OwnedHandle(handle);
    let mut information = FileStandardInformation {
        allocation_size: 0,
        end_of_file: 0,
        number_of_links: 0,
        delete_pending: 0,
        directory: 0,
        _padding: [0; 2],
    };
    let result = unsafe {
        NtQueryInformationFile(
            handle.raw(),
            &mut status,
            ptr::from_mut(&mut information).cast(),
            size_of::<FileStandardInformation>() as u32,
            FILE_STANDARD_INFORMATION_CLASS,
        )
    };
    if result < 0 {
        return Err(ReadFileError::NtStatus(result));
    }
    let size = usize::try_from(information.end_of_file).map_err(|_| ReadFileError::TooLarge)?;
    if size > max_bytes {
        return Err(ReadFileError::TooLarge);
    }
    let mut bytes = Vec::with_capacity(size);
    let mut buffer = [0_u8; 4096];
    loop {
        let length = max_bytes
            .saturating_sub(bytes.len())
            .saturating_add(1)
            .min(buffer.len());
        let result = unsafe {
            NtReadFile(
                handle.raw(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut status,
                buffer.as_mut_ptr().cast(),
                length as u32,
                ptr::null(),
                ptr::null(),
            )
        };
        if result == STATUS_END_OF_FILE {
            break;
        }
        if result < 0 {
            return Err(ReadFileError::NtStatus(result));
        }
        if status.information == 0 {
            break;
        }
        if status.information > length {
            return Err(ReadFileError::NtStatus(STATUS_UNSUCCESSFUL));
        }
        if status.information > max_bytes - bytes.len() {
            return Err(ReadFileError::TooLarge);
        }
        bytes.extend_from_slice(&buffer[..status.information]);
    }
    Ok(Some(bytes))
}

#[cfg(target_arch = "aarch64")]
fn unicode_string(value: &UnicodeString) -> Option<Vec<u16>> {
    if value.buffer.is_null() || value.length % size_of::<u16>() as u16 != 0 {
        return None;
    }
    let length = usize::from(value.length) / size_of::<u16>();
    Some(unsafe { core::slice::from_raw_parts(value.buffer, length) }.to_vec())
}

fn nt_path(path: &[u16]) -> Option<Vec<u16>> {
    const NT_PREFIX: &[u16] = &[b'\\' as u16, b'?' as u16, b'?' as u16, b'\\' as u16];
    const UNC_PREFIX: &[u16] = &[
        b'\\' as u16,
        b'?' as u16,
        b'?' as u16,
        b'\\' as u16,
        b'U' as u16,
        b'N' as u16,
        b'C' as u16,
        b'\\' as u16,
    ];
    if path.starts_with(NT_PREFIX) {
        return Some(path.to_vec());
    }
    let mut result = Vec::new();
    if path.len() >= 3 && path[1] == b':' as u16 && path[2] == b'\\' as u16 {
        result.extend_from_slice(NT_PREFIX);
        result.extend_from_slice(path);
        return Some(result);
    }
    if path.starts_with(&[b'\\' as u16, b'\\' as u16]) {
        result.extend_from_slice(UNC_PREFIX);
        result.extend_from_slice(&path[2..]);
        return Some(result);
    }
    None
}

pub fn main_module_path() -> Option<Vec<u16>> {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let teb: *const u8;
        core::arch::asm!("mov {teb}, x18", teb = out(reg) teb,
            options(nomem, nostack, preserves_flags));
        if teb.is_null() {
            return None;
        }
        let peb = teb.add(0x60).cast::<*const u8>().read();
        if peb.is_null() {
            return None;
        }
        let parameters = peb.add(0x20).cast::<*const u8>().read();
        if parameters.is_null() {
            return None;
        }
        unicode_string(&*parameters.add(0x60).cast::<UnicodeString>())
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        None
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ReadFileError {
    InvalidPath,
    TooLarge,
    NtStatus(i32),
}

impl fmt::Display for ReadFileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath => write!(formatter, "InvalidPath"),
            Self::TooLarge => write!(formatter, "TooLarge"),
            Self::NtStatus(status) => write!(formatter, "NtStatus({status:#010x})"),
        }
    }
}

#[repr(C)]
struct UnicodeString {
    length: u16,
    capacity: u16,
    buffer: *const u16,
}

fn make_unicode_string(value: &[u16]) -> Option<UnicodeString> {
    let length = u16::try_from(core::mem::size_of_val(value)).ok()?;
    Some(UnicodeString {
        length,
        capacity: length,
        buffer: value.as_ptr(),
    })
}

#[repr(C)]
struct ObjectAttributes {
    length: u32,
    _padding: u32,
    root: *mut c_void,
    name: *const UnicodeString,
    attributes: u32,
    _padding2: u32,
    security_descriptor: *mut c_void,
    security_qos: *mut c_void,
}

fn object_attributes(name: &UnicodeString) -> ObjectAttributes {
    ObjectAttributes {
        length: size_of::<ObjectAttributes>() as u32,
        _padding: 0,
        root: ptr::null_mut(),
        name,
        attributes: 0,
        _padding2: 0,
        security_descriptor: ptr::null_mut(),
        security_qos: ptr::null_mut(),
    }
}

#[repr(C)]
struct IoStatusBlock {
    status: i32,
    information: usize,
}

#[repr(C)]
struct FileStandardInformation {
    allocation_size: i64,
    end_of_file: i64,
    number_of_links: u32,
    delete_pending: u8,
    directory: u8,
    _padding: [u8; 2],
}

struct OwnedHandle(*mut c_void);

impl OwnedHandle {
    const fn raw(&self) -> *mut c_void {
        self.0
    }
}

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                NtClose(self.0);
            }
        }
    }
}

unsafe extern "system" {
    fn RtlQueryEnvironmentVariable_U(
        environment: *mut c_void,
        name: *const UnicodeString,
        value: *mut UnicodeString,
    ) -> i32;
    fn NtCreateFile(
        handle: *mut *mut c_void,
        desired_access: u32,
        object_attributes: *const ObjectAttributes,
        io_status_block: *mut IoStatusBlock,
        allocation_size: *const i64,
        file_attributes: u32,
        share_access: u32,
        create_disposition: u32,
        create_options: u32,
        ea_buffer: *const c_void,
        ea_length: u32,
    ) -> i32;
    fn NtQueryInformationFile(
        handle: *mut c_void,
        io_status_block: *mut IoStatusBlock,
        information: *mut c_void,
        length: u32,
        class: u32,
    ) -> i32;
    fn NtReadFile(
        handle: *mut c_void,
        event: *mut c_void,
        apc_routine: *mut c_void,
        apc_context: *mut c_void,
        io_status_block: *mut IoStatusBlock,
        buffer: *mut c_void,
        length: u32,
        byte_offset: *const i64,
        key: *const u32,
    ) -> i32;
    fn NtClose(handle: *mut c_void) -> i32;
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::{join, nt_path};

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

    #[test]
    fn nt_path_prefixes_drive_and_unc_paths() {
        assert_eq!(
            nt_path(&wide(r"C:\games\config.json")),
            Some(wide(r"\??\C:\games\config.json"))
        );
        assert_eq!(
            nt_path(&wide(r"\\server\share\config.json")),
            Some(wide(r"\??\UNC\server\share\config.json"))
        );
        assert_eq!(nt_path(&wide(r"relative\config.json")), None);
    }
}
