use alloc::vec;
use core::ffi::{CStr, c_void};
use core::sync::atomic::{AtomicU32, Ordering};

use windows_aarch64::config as config_file;

use crate::ntdll;

const IMAGE_FILE_MACHINE_I386: u16 = 0x014c;
const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_FILE_MACHINE_ARM64: u16 = 0xaa64;

const PROCESSOR_ARCHITECTURE_INTEL: u16 = 0;
const PROCESSOR_ARCHITECTURE_AMD64: u16 = 9;
const PROCESSOR_ARCHITECTURE_ARM64: u16 = 12;

const SYSTEM_CPU_INFORMATION: u32 = 1;
const SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES: u32 = 0xb5;
const PROCESS_MACHINE_INFORMATION: u32 = 88;

const DEFAULT_LOG_BUDGET: u32 = 200;
const MAX_ARCH_OUTPUT_BYTES: usize = 0x1000;

#[derive(Copy, Clone, Default)]
struct BnetSyscallIds {
    nt_query_system_information: Option<u32>,
    nt_query_system_information_ex: Option<u32>,
    nt_query_information_process: Option<u32>,
    nt_wow64_get_native_system_information: Option<u32>,
}

impl BnetSyscallIds {
    fn all_ready(&self) -> bool {
        self.nt_query_system_information.is_some()
            && self.nt_query_system_information_ex.is_some()
            && self.nt_query_information_process.is_some()
            && self.nt_wow64_get_native_system_information.is_some()
    }

    fn matches(&self, number: u32) -> bool {
        self.nt_query_system_information == Some(number)
            || self.nt_query_system_information_ex == Some(number)
            || self.nt_query_information_process == Some(number)
            || self.nt_wow64_get_native_system_information == Some(number)
    }
}

pub struct BnetForceX86 {
    force_x86: bool,
    log_enabled: bool,
    log_budget: AtomicU32,
    ids: BnetSyscallIds,
}

impl BnetForceX86 {
    pub fn initialize() -> Self {
        let env_force = config_file::environment_variable_is_one_ascii(b"FEX_BNET_FORCE_X86");
        let env_log = config_file::environment_variable_is_one_ascii(b"FEX_BNET_DETECT_LOG");
        if !env_force && !env_log {
            return Self::disabled();
        }

        let target_process = config_file::main_module_path()
            .as_deref()
            .is_some_and(is_target_process_path);
        if !target_process && !env_log {
            return Self::disabled();
        }

        let ntdll_native = ntdll::ntdll_native_module();
        let ntdll_x86 = ntdll::ntdll_x86_module();
        let ids = BnetSyscallIds {
            nt_query_system_information: resolve_syscall_id(
                ntdll_x86,
                ntdll_native,
                c"NtQuerySystemInformation",
            ),
            nt_query_system_information_ex: resolve_syscall_id(
                ntdll_x86,
                ntdll_native,
                c"NtQuerySystemInformationEx",
            ),
            nt_query_information_process: resolve_syscall_id(
                ntdll_x86,
                ntdll_native,
                c"NtQueryInformationProcess",
            ),
            nt_wow64_get_native_system_information: resolve_syscall_id(
                ntdll_x86,
                ntdll_native,
                c"NtWow64GetNativeSystemInformation",
            ),
        };
        let ready = ids.all_ready();
        let force_x86 = env_force && target_process && ready;

        if force_x86 || env_log {
            ntdll::debug_print(&alloc::format!(
                "FEX_BNET_DETECT: enabled force_x86={} scope_match={} ready={} ntdll_x86=0x{:x} \
                 ids(sys={:?},sysex={:?},proc={:?},native={:?})",
                u8::from(env_force),
                u8::from(target_process),
                u8::from(ready),
                ntdll_x86 as usize,
                ids.nt_query_system_information,
                ids.nt_query_system_information_ex,
                ids.nt_query_information_process,
                ids.nt_wow64_get_native_system_information,
            ));
        }

        Self {
            force_x86,
            log_enabled: env_log,
            log_budget: AtomicU32::new(DEFAULT_LOG_BUDGET),
            ids,
        }
    }

    const fn disabled() -> Self {
        Self {
            force_x86: false,
            log_enabled: false,
            log_budget: AtomicU32::new(0),
            ids: BnetSyscallIds {
                nt_query_system_information: None,
                nt_query_system_information_ex: None,
                nt_query_information_process: None,
                nt_wow64_get_native_system_information: None,
            },
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.force_x86 || self.log_enabled
    }

    pub fn after_syscall(&self, number: u32, args_addr: u64, mut status: u32) -> u32 {
        if !self.ids.matches(number) {
            return status;
        }
        let Some(args) = read_syscall_args(args_addr) else {
            return status;
        };

        if self.force_x86 {
            if self.ids.nt_query_information_process == Some(number)
                && args[0] == u32::MAX
                && args[1] == PROCESS_MACHINE_INFORMATION
                && write_process_machine_tuple(args[2], args[3])
            {
                if status != 0 {
                    if args[4] != 0 {
                        let _ = ntdll::write_memory(u64::from(args[4]), &4_u32.to_le_bytes());
                    }
                    self.log(&alloc::format!(
                        "FEX_BNET_DETECT: force_x86 NtQueryInformationProcess(class={}) \
                         synthesized_success status=0x{:08x}",
                        args[1], status,
                    ));
                    status = 0;
                } else {
                    self.log(&alloc::format!(
                        "FEX_BNET_DETECT: force_x86 NtQueryInformationProcess(class={}) patched",
                        args[1],
                    ));
                }
            }

            if status == 0 {
                if self.ids.nt_query_system_information == Some(number) {
                    if patch_system_cpu_arch(args[0], args[1], args[2], PROCESSOR_ARCHITECTURE_INTEL)
                    {
                        self.log(&alloc::format!(
                            "FEX_BNET_DETECT: force_x86 NtQuerySystemInformation(class={}) -> \
                             process I386",
                            args[0],
                        ));
                    }
                } else if self.ids.nt_wow64_get_native_system_information == Some(number) {
                    if patch_system_cpu_arch(args[0], args[1], args[2], PROCESSOR_ARCHITECTURE_AMD64)
                    {
                        self.log(&alloc::format!(
                            "FEX_BNET_DETECT: force_x86 NtWow64GetNativeSystemInformation(class={}) \
                             -> native AMD64",
                            args[0],
                        ));
                    }
                } else if self.ids.nt_query_system_information_ex == Some(number) {
                    let (class, out_ptr, out_len) =
                        if let Some(decoded) = decode_system_info_ex_machine_probe(&args) {
                            (decoded.class, decoded.output_ptr, decoded.output_len)
                        } else {
                            (args[0], args[3], args[4])
                        };
                    if patch_system_info_ex(class, out_ptr, out_len) {
                        self.log(&alloc::format!(
                            "FEX_BNET_DETECT: force_x86 NtQuerySystemInformationEx(class={}) patched",
                            class,
                        ));
                    }
                }
            }
        }

        if self.log_enabled {
            self.log_syscall_result(number, &args, status);
        }

        status
    }

    fn log(&self, message: &str) {
        if !self.log_enabled {
            return;
        }
        let mut remaining = self.log_budget.load(Ordering::Relaxed);
        while remaining > 0 {
            match self.log_budget.compare_exchange_weak(
                remaining,
                remaining - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    ntdll::debug_print(message);
                    return;
                }
                Err(actual) => remaining = actual,
            }
        }
    }

    fn log_syscall_result(&self, number: u32, args: &[u32; 8], status: u32) {
        let (name, class, out_ptr, out_len) = if self.ids.nt_query_system_information == Some(number)
        {
            ("NtQuerySystemInformation", args[0], args[1], args[2])
        } else if self.ids.nt_wow64_get_native_system_information == Some(number) {
            ("NtWow64GetNativeSystemInformation", args[0], args[1], args[2])
        } else if self.ids.nt_query_system_information_ex == Some(number) {
            if let Some(decoded) = decode_system_info_ex_machine_probe(args) {
                (
                    "NtQuerySystemInformationEx",
                    decoded.class,
                    decoded.output_ptr,
                    decoded.output_len,
                )
            } else {
                ("NtQuerySystemInformationEx", args[0], args[3], args[4])
            }
        } else if self.ids.nt_query_information_process == Some(number) {
            ("NtQueryInformationProcess", args[1], args[2], args[3])
        } else {
            return;
        };

        let interesting = matches!(
            (name, class),
            (
                "NtQuerySystemInformation"
                    | "NtWow64GetNativeSystemInformation"
                    | "NtQuerySystemInformationEx",
                SYSTEM_CPU_INFORMATION | SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES,
            ) | ("NtQueryInformationProcess", PROCESS_MACHINE_INFORMATION)
        );
        if !interesting {
            return;
        }

        if status == 0 && out_ptr != 0 && out_len >= 4 {
            let mut words = [0_u8; 4];
            if ntdll::read_memory(u64::from(out_ptr), &mut words).is_ok() {
                let first = u16::from_le_bytes([words[0], words[1]]);
                let second = u16::from_le_bytes([words[2], words[3]]);
                self.log(&alloc::format!(
                    "FEX_BNET_DETECT: {name}(class=0x{class:x}) -> status=0x{status:08x} \
                     out=[0x{first:04x},0x{second:04x}]",
                ));
                return;
            }
        }
        self.log(&alloc::format!(
            "FEX_BNET_DETECT: {name}(class=0x{class:x}) -> status=0x{status:08x}",
        ));
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct SystemInfoExProbe {
    class: u32,
    input_ptr: u32,
    input_len: u32,
    output_ptr: u32,
    output_len: u32,
}

fn is_target_process_path(path: &[u16]) -> bool {
    let start = path
        .iter()
        .rposition(|&unit| unit == u16::from(b'\\') || unit == u16::from(b'/'))
        .map_or(0, |index| index + 1);
    let basename = &path[start..];
    utf16_eq_ignore_ascii_case(basename, b"agent.exe")
        || utf16_eq_ignore_ascii_case(basename, b"agenthelper.exe")
}

fn utf16_eq_ignore_ascii_case(units: &[u16], expected: &[u8]) -> bool {
    units.len() == expected.len()
        && units.iter().zip(expected.iter()).all(|(&unit, &ascii)| {
            unit <= u16::from(u8::MAX) && (unit as u8).eq_ignore_ascii_case(&ascii)
        })
}

fn resolve_syscall_id(
    ntdll_x86: *mut c_void,
    ntdll_native: *mut c_void,
    name: &CStr,
) -> Option<u32> {
    let mut symbol = if ntdll_x86.is_null() {
        core::ptr::null_mut()
    } else {
        ntdll::find_export(ntdll_x86, name)
    };
    if symbol.is_null() && !ntdll_native.is_null() {
        symbol = ntdll::find_export(ntdll_native, name);
    }
    if symbol.is_null() {
        return None;
    }
    extract_x86_syscall_id(symbol as usize as u64)
}

fn extract_x86_syscall_id(address: u64) -> Option<u32> {
    let mut code = [0_u8; 32];
    ntdll::read_memory(address, &mut code).ok()?;
    if let Some(id) = extract_x86_syscall_id_at(&code) {
        return Some(id);
    }
    let jump_target = follow_x86_jmp_thunk(address, &code)?;
    let mut target_code = [0_u8; 32];
    ntdll::read_memory(jump_target, &mut target_code).ok()?;
    extract_x86_syscall_id_at(&target_code)
}

fn extract_x86_syscall_id_at(code: &[u8]) -> Option<u32> {
    let mut index = 0;
    while index < code.len() {
        if code[index] == 0x90 {
            index += 1;
        } else if index + 1 < code.len()
            && ((code[index] == 0x8b && code[index + 1] == 0xff)
                || (code[index] == 0x66 && code[index + 1] == 0x90))
        {
            index += 2;
        } else {
            break;
        }
    }
    if index + 4 < code.len() && code[index] == 0xb8 {
        return Some(u32::from_le_bytes([
            code[index + 1],
            code[index + 2],
            code[index + 3],
            code[index + 4],
        ]));
    }
    None
}

fn follow_x86_jmp_thunk(address: u64, code: &[u8]) -> Option<u64> {
    match *code.first()? {
        0xe9 if code.len() >= 5 => {
            let disp = i32::from_le_bytes([code[1], code[2], code[3], code[4]]);
            Some(address.wrapping_add(5).wrapping_add(i64::from(disp) as u64))
        }
        0xeb if code.len() >= 2 => {
            let disp = code[1] as i8;
            Some(address.wrapping_add(2).wrapping_add(i64::from(disp) as u64))
        }
        _ => None,
    }
}

fn read_syscall_args(args_addr: u64) -> Option<[u32; 8]> {
    let mut raw = [0_u8; 32];
    if ntdll::read_memory(args_addr, &mut raw).is_err() {
        // Fall back to 5 arguments if the stack frame sits near a page boundary.
        let mut short = [0_u8; 20];
        ntdll::read_memory(args_addr, &mut short).ok()?;
        raw[..20].copy_from_slice(&short);
    }
    let mut args = [0_u32; 8];
    for (index, chunk) in raw.chunks_exact(4).enumerate() {
        args[index] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Some(args)
}

fn write_process_machine_tuple(out_ptr: u32, len: u32) -> bool {
    if out_ptr == 0 || len < 4 {
        return false;
    }
    let mut current = [0_u8; 4];
    if ntdll::read_memory(u64::from(out_ptr), &mut current).is_err() {
        return false;
    }
    let mut target = [0_u8; 4];
    target[0..2].copy_from_slice(&IMAGE_FILE_MACHINE_I386.to_le_bytes());
    target[2..4].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    if current == target {
        return false;
    }
    ntdll::write_memory(u64::from(out_ptr), &target).is_ok()
}

fn patch_system_cpu_arch(class: u32, out_ptr: u32, len: u32, target_arch: u16) -> bool {
    if class != SYSTEM_CPU_INFORMATION || out_ptr == 0 || len < 2 {
        return false;
    }
    let mut current = [0_u8; 2];
    if ntdll::read_memory(u64::from(out_ptr), &mut current).is_err() {
        return false;
    }
    let desired = target_arch.to_le_bytes();
    if current == desired {
        return false;
    }
    ntdll::write_memory(u64::from(out_ptr), &desired).is_ok()
}

fn decode_system_info_ex_machine_probe(args: &[u32; 8]) -> Option<SystemInfoExProbe> {
    let is_likely_input_len = |len: u32| len > 0 && len <= 0x100;
    let is_likely_output_len = |len: u32| len >= 2 && len <= MAX_ARCH_OUTPUT_BYTES as u32;
    let try_decode =
        |base: usize, in_ptr_idx: usize, in_len_idx: usize, out_ptr_idx: usize, out_len_idx: usize| {
            let max_idx = base + out_len_idx;
            if max_idx >= args.len() || args[base] != SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES {
                return None;
            }
            let input_len = args[base + in_len_idx];
            let output_ptr = args[base + out_ptr_idx];
            let output_len = args[base + out_len_idx];
            if !is_likely_input_len(input_len) || output_ptr == 0 || !is_likely_output_len(output_len)
            {
                return None;
            }
            Some(SystemInfoExProbe {
                class: args[base],
                input_ptr: args[base + in_ptr_idx],
                input_len,
                output_ptr,
                output_len,
            })
        };

    for base in 0..=1 {
        if let Some(decoded) = try_decode(base, 1, 2, 3, 4) {
            return Some(decoded);
        }
        if let Some(decoded) = try_decode(base, 1, 3, 4, 5) {
            return Some(decoded);
        }
        if let Some(decoded) = try_decode(base, 1, 3, 4, 6) {
            return Some(decoded);
        }
    }
    None
}

fn patch_system_info_ex(class: u32, out_ptr: u32, len: u32) -> bool {
    if class != SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES || out_ptr == 0 || len < 2 {
        return false;
    }
    let byte_len = (len as usize).min(MAX_ARCH_OUTPUT_BYTES) & !1;
    let mut buffer = vec![0_u8; byte_len];
    if ntdll::read_memory(u64::from(out_ptr), &mut buffer).is_err() {
        return false;
    }
    if !rewrite_supported_architectures(&mut buffer) {
        return false;
    }
    ntdll::write_memory(u64::from(out_ptr), &buffer).is_ok()
}

fn rewrite_supported_architectures(buffer: &mut [u8]) -> bool {
    let mut changed = false;
    for chunk in buffer.chunks_exact_mut(2) {
        let word = u16::from_le_bytes([chunk[0], chunk[1]]);
        let replacement = match word {
            IMAGE_FILE_MACHINE_ARM64 => Some(IMAGE_FILE_MACHINE_AMD64),
            PROCESSOR_ARCHITECTURE_ARM64 => Some(PROCESSOR_ARCHITECTURE_AMD64),
            _ => None,
        };
        if let Some(updated) = replacement {
            chunk.copy_from_slice(&updated.to_le_bytes());
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    fn utf16(text: &str) -> Vec<u16> {
        text.encode_utf16().collect()
    }

    #[test]
    fn matches_only_agent_process_basenames() {
        assert!(is_target_process_path(&utf16(
            r"C:\ProgramData\Battle.net\Agent\Agent.9212\Agent.exe"
        )));
        assert!(is_target_process_path(&utf16(
            r"C:\ProgramData\Battle.net\Agent\agenthelper.exe"
        )));
        assert!(is_target_process_path(&utf16("/opt/bnet/AGENT.EXE")));
        assert!(!is_target_process_path(&utf16(
            r"C:\Program Files (x86)\Battle.net\Battle.net.exe"
        )));
        assert!(!is_target_process_path(&utf16(
            r"C:\Program Files (x86)\World of Warcraft\_retail_\Wow.exe"
        )));
    }

    #[test]
    fn extracts_syscall_id_and_follows_trampolines() {
        let stub = [0xb8, 0x19, 0x00, 0x00, 0x00, 0xba, 0x00, 0x00, 0x00, 0x00];
        assert_eq!(extract_x86_syscall_id_at(&stub), Some(0x19));
        assert_eq!(
            extract_x86_syscall_id_at(&[0x90, 0x90, 0xb8, 0x36, 0x00, 0x00, 0x00]),
            Some(0x36)
        );
        assert_eq!(
            extract_x86_syscall_id_at(&[0x8b, 0xff, 0xb8, 0x42, 0x00, 0x00, 0x00]),
            Some(0x42)
        );
        assert_eq!(
            extract_x86_syscall_id_at(&[0xe9, 0xb8, 0x12, 0x00, 0x00, 0x00, 0x00]),
            None
        );
        assert_eq!(extract_x86_syscall_id_at(&[0x90, 0x90, 0x90]), None);

        // jmp rel32 (+0x20)
        let jmp32 = [0xe9, 0x20, 0x00, 0x00, 0x00];
        assert_eq!(follow_x86_jmp_thunk(0x7bc1_0000, &jmp32), Some(0x7bc1_0025));

        // jmp rel8 (-8)
        let jmp8 = [0xeb, (-8_i8) as u8];
        assert_eq!(follow_x86_jmp_thunk(0x7bc1_0100, &jmp8), Some(0x7bc1_00fa));
    }

    #[test]
    fn decodes_supported_architectures_probe_layouts() {
        let canonical = [0xb5, 0x0012_0000, 4, 0x0012_0010, 16, 0x0012_0020, 0, 0];
        assert_eq!(
            decode_system_info_ex_machine_probe(&canonical),
            Some(SystemInfoExProbe {
                class: 0xb5,
                input_ptr: 0x0012_0000,
                input_len: 4,
                output_ptr: 0x0012_0010,
                output_len: 16,
            })
        );

        let split_in = [0xb5, 0x0012_0000, 0, 4, 0x0012_0010, 16, 0, 0];
        assert_eq!(
            decode_system_info_ex_machine_probe(&split_in),
            Some(SystemInfoExProbe {
                class: 0xb5,
                input_ptr: 0x0012_0000,
                input_len: 4,
                output_ptr: 0x0012_0010,
                output_len: 16,
            })
        );

        let unrelated = [0x01, 0x0012_0000, 4, 0x0012_0010, 16, 0, 0, 0];
        assert_eq!(decode_system_info_ex_machine_probe(&unrelated), None);
    }

    #[test]
    fn rewrites_arm64_machine_and_architecture_entries_to_amd64() {
        let mut buf = [0_u8; 8];
        buf[0..2].copy_from_slice(&IMAGE_FILE_MACHINE_I386.to_le_bytes());
        buf[2..4].copy_from_slice(&IMAGE_FILE_MACHINE_ARM64.to_le_bytes());
        buf[4..6].copy_from_slice(&PROCESSOR_ARCHITECTURE_ARM64.to_le_bytes());
        buf[6..8].copy_from_slice(&0_u16.to_le_bytes());

        assert!(rewrite_supported_architectures(&mut buf));
        assert_eq!(u16::from_le_bytes([buf[0], buf[1]]), IMAGE_FILE_MACHINE_I386);
        assert_eq!(u16::from_le_bytes([buf[2], buf[3]]), IMAGE_FILE_MACHINE_AMD64);
        assert_eq!(
            u16::from_le_bytes([buf[4], buf[5]]),
            PROCESSOR_ARCHITECTURE_AMD64
        );
        assert_eq!(u16::from_le_bytes([buf[6], buf[7]]), 0);
        // Second pass is a no-op.
        assert!(!rewrite_supported_architectures(&mut buf));
    }
}
