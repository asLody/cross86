use alloc::vec;
use core::ffi::{CStr, c_void};
use core::sync::atomic::{AtomicU32, Ordering};

use windows_aarch64::config as config_file;

use crate::ntdll;

const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_FILE_MACHINE_ARM64: u16 = 0xaa64;

const PROCESSOR_ARCHITECTURE_INTEL: u16 = 0;
const PROCESSOR_ARCHITECTURE_AMD64: u16 = 9;

const SYSTEM_CPU_INFORMATION: u32 = 1;
const SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES: u32 = 0xb5;

const DEFAULT_LOG_BUDGET: u32 = 200;
const MAX_ARCH_OUTPUT_BYTES: usize = 0x1000;
const MAX_THUNK_HOPS: usize = 4;

#[derive(Copy, Clone, Eq, PartialEq)]
enum InterceptedSyscall {
    QuerySystemInformation,
    QuerySystemInformationEx,
    Wow64GetNativeSystemInformation,
}

#[derive(Copy, Clone, Default)]
struct BnetSyscallIds {
    nt_query_system_information: Option<u32>,
    nt_query_system_information_ex: Option<u32>,
    nt_wow64_get_native_system_information: Option<u32>,
}

impl BnetSyscallIds {
    fn all_ready(&self) -> bool {
        self.nt_query_system_information.is_some()
            && self.nt_query_system_information_ex.is_some()
            && self.nt_wow64_get_native_system_information.is_some()
    }

    fn classify(&self, number: u32) -> Option<InterceptedSyscall> {
        if self.nt_query_system_information == Some(number) {
            Some(InterceptedSyscall::QuerySystemInformation)
        } else if self.nt_query_system_information_ex == Some(number) {
            Some(InterceptedSyscall::QuerySystemInformationEx)
        } else if self.nt_wow64_get_native_system_information == Some(number) {
            Some(InterceptedSyscall::Wow64GetNativeSystemInformation)
        } else {
            None
        }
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

        let ntdll_x86 = ntdll::ntdll_x86_module();
        let ids = BnetSyscallIds {
            nt_query_system_information: resolve_x86_syscall_id(
                ntdll_x86,
                c"NtQuerySystemInformation",
            ),
            nt_query_system_information_ex: resolve_x86_syscall_id(
                ntdll_x86,
                c"NtQuerySystemInformationEx",
            ),
            nt_wow64_get_native_system_information: resolve_x86_syscall_id(
                ntdll_x86,
                c"NtWow64GetNativeSystemInformation",
            ),
        };
        let ready = ids.all_ready();
        let force_x86 = env_force && target_process && ready;

        if force_x86 || env_log {
            ntdll::debug_print(&alloc::format!(
                "FEX_BNET_DETECT: enabled force_x86={} scope_match={} ready={} ntdll_x86=0x{:x} \
                 ids(sys={:?},sysex={:?},native={:?})",
                u8::from(env_force),
                u8::from(target_process),
                u8::from(ready),
                ntdll_x86 as usize,
                ids.nt_query_system_information,
                ids.nt_query_system_information_ex,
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
                nt_wow64_get_native_system_information: None,
            },
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.force_x86 || self.log_enabled
    }

    pub fn after_syscall(&self, number: u32, args_addr: u64, status: u32) -> u32 {
        let Some(kind) = self.ids.classify(number) else {
            return status;
        };

        match kind {
            InterceptedSyscall::QuerySystemInformation => {
                let Some(args) = read_u32_args::<4>(args_addr) else {
                    return status;
                };
                let (class, out_ptr, out_len) = (args[0], args[1], args[2]);
                if self.force_x86
                    && status == 0
                    && patch_system_cpu_arch(class, out_ptr, out_len, PROCESSOR_ARCHITECTURE_INTEL)
                {
                    self.log(&alloc::format!(
                        "FEX_BNET_DETECT: force_x86 NtQuerySystemInformation(class={class}) -> \
                         process I386",
                    ));
                }
                if self.log_enabled {
                    self.log_syscall_result(
                        "NtQuerySystemInformation",
                        class,
                        out_ptr,
                        out_len,
                        status,
                    );
                }
            }
            InterceptedSyscall::Wow64GetNativeSystemInformation => {
                let Some(args) = read_u32_args::<4>(args_addr) else {
                    return status;
                };
                let (class, out_ptr, out_len) = (args[0], args[1], args[2]);
                if self.force_x86
                    && status == 0
                    && patch_system_cpu_arch(class, out_ptr, out_len, PROCESSOR_ARCHITECTURE_AMD64)
                {
                    self.log(&alloc::format!(
                        "FEX_BNET_DETECT: force_x86 NtWow64GetNativeSystemInformation(class={class}) \
                         -> native AMD64",
                    ));
                }
                if self.log_enabled {
                    self.log_syscall_result(
                        "NtWow64GetNativeSystemInformation",
                        class,
                        out_ptr,
                        out_len,
                        status,
                    );
                }
            }
            InterceptedSyscall::QuerySystemInformationEx => {
                let Some(args) = read_u32_args::<6>(args_addr) else {
                    return status;
                };
                let (class, out_ptr, out_len, ret_len_ptr) = (args[0], args[3], args[4], args[5]);
                if self.force_x86
                    && status == 0
                    && patch_system_info_ex(class, out_ptr, out_len, ret_len_ptr)
                {
                    self.log(&alloc::format!(
                        "FEX_BNET_DETECT: force_x86 NtQuerySystemInformationEx(class={class}) patched",
                    ));
                }
                if self.log_enabled {
                    self.log_syscall_result(
                        "NtQuerySystemInformationEx",
                        class,
                        out_ptr,
                        out_len,
                        status,
                    );
                }
            }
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

    fn log_syscall_result(
        &self,
        name: &str,
        class: u32,
        out_ptr: u32,
        out_len: u32,
        status: u32,
    ) {
        if class != SYSTEM_CPU_INFORMATION && class != SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES {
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

pub(crate) fn resolve_x86_syscall_id(ntdll_x86: *mut c_void, name: &CStr) -> Option<u32> {
    if ntdll_x86.is_null() {
        return None;
    }
    let symbol = ntdll::find_export(ntdll_x86, name);
    if symbol.is_null() {
        return None;
    }
    extract_x86_syscall_id(symbol as usize as u64)
}

fn extract_x86_syscall_id(mut address: u64) -> Option<u32> {
    let mut code = [0_u8; 16];
    for _ in 0..=MAX_THUNK_HOPS {
        ntdll::read_memory(address, &mut code).ok()?;
        let body = skip_x86_stub_prologue(&code);
        let offset = code.len() - body.len();
        if let Some(target) = follow_x86_jmp_thunk(address.wrapping_add(offset as u64), body) {
            address = target;
            continue;
        }
        return parse_x86_mov_eax_imm32(body);
    }
    None
}

fn skip_x86_stub_prologue(mut code: &[u8]) -> &[u8] {
    loop {
        if let Some(rest) = code.strip_prefix(&[0x90]) {
            code = rest;
        } else if let Some(rest) = code.strip_prefix(&[0x8b, 0xff]) {
            // Hotpatch prologue: `mov edi, edi`.
            code = rest;
        } else if let Some(rest) = code.strip_prefix(&[0x66, 0x90]) {
            // Two-byte x86 NOP.
            code = rest;
        } else {
            return code;
        }
    }
}

fn parse_x86_mov_eax_imm32(code: &[u8]) -> Option<u32> {
    if code.len() >= 5 && code[0] == 0xb8 {
        Some(u32::from_le_bytes([code[1], code[2], code[3], code[4]]))
    } else {
        None
    }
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

pub(crate) fn read_u32_args<const N: usize>(args_addr: u64) -> Option<[u32; N]> {
    let mut raw = [0_u8; 24];
    let byte_len = N * 4;
    let slice = raw.get_mut(..byte_len)?;
    ntdll::read_memory(args_addr, slice).ok()?;
    let mut args = [0_u32; N];
    for (slot, chunk) in args.iter_mut().zip(slice.chunks_exact(4)) {
        *slot = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Some(args)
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

fn patch_system_info_ex(class: u32, out_ptr: u32, out_len: u32, ret_len_ptr: u32) -> bool {
    if class != SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES || out_ptr == 0 || out_len < 4 {
        return false;
    }
    let mut effective_len = out_len as usize;
    if ret_len_ptr != 0 {
        let mut raw_ret_len = [0_u8; 4];
        if ntdll::read_memory(u64::from(ret_len_ptr), &mut raw_ret_len).is_ok() {
            effective_len = effective_len.min(u32::from_le_bytes(raw_ret_len) as usize);
        }
    }
    let byte_len = effective_len.min(MAX_ARCH_OUTPUT_BYTES) & !3;
    if byte_len < 4 {
        return false;
    }
    let mut buffer = vec![0_u8; byte_len];
    if ntdll::read_memory(u64::from(out_ptr), &mut buffer).is_err() {
        return false;
    }
    if !rewrite_supported_architectures(&mut buffer) {
        return false;
    }
    ntdll::write_memory(u64::from(out_ptr), &buffer).is_ok()
}

/// Rewrites `SYSTEM_SUPPORTED_PROCESSOR_ARCHITECTURES_INFORMATION` records in place.
///
/// Each record is 4 bytes (`Machine: u16`, `Flags: u16`), terminated by a record with
/// `Machine == 0`. Only the `Machine` field is rewritten so bitflags (e.g. `Native | Process`
/// = `0x000c`) and trailing caller buffer bytes after the terminator are never modified.
fn rewrite_supported_architectures(buffer: &mut [u8]) -> bool {
    let mut changed = false;
    for record in buffer.chunks_exact_mut(4) {
        let machine = u16::from_le_bytes([record[0], record[1]]);
        if machine == 0 {
            break;
        }
        if machine == IMAGE_FILE_MACHINE_ARM64 {
            record[0..2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::*;

    const IMAGE_FILE_MACHINE_I386: u16 = 0x014c;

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
    fn parses_x86_stubs_and_follows_jmp_thunks_before_neighboring_bytes() {
        // Wine i386 ntdll syscall stub: mov eax, 0x0019; mov edx, ...
        let stub = [0xb8, 0x19, 0x00, 0x00, 0x00, 0xba, 0x00, 0x00, 0x00, 0x00];
        assert_eq!(parse_x86_mov_eax_imm32(skip_x86_stub_prologue(&stub)), Some(0x19));

        // Hotpatch / NOP prologue before mov eax, imm32.
        let hotpatch = [0x8b, 0xff, 0x90, 0xb8, 0x36, 0x00, 0x00, 0x00];
        assert_eq!(
            parse_x86_mov_eax_imm32(skip_x86_stub_prologue(&hotpatch)),
            Some(0x36)
        );

        // Short jump thunk immediately followed by an unrelated stub's `mov eax, 0x99`.
        // The thunk must be followed rather than matching the neighboring `0xb8`.
        let thunk_then_neighbor = [0xeb, 0x10, 0xb8, 0x99, 0x00, 0x00, 0x00];
        let body = skip_x86_stub_prologue(&thunk_then_neighbor);
        assert_eq!(follow_x86_jmp_thunk(0x7bc1_0100, body), Some(0x7bc1_0112));
        assert_eq!(parse_x86_mov_eax_imm32(body), None);

        // jmp rel32 (+0x20)
        let jmp32 = [0xe9, 0x20, 0x00, 0x00, 0x00];
        assert_eq!(follow_x86_jmp_thunk(0x7bc1_0000, &jmp32), Some(0x7bc1_0025));

        // jmp rel8 (-8)
        let jmp8 = [0xeb, (-8_i8) as u8];
        assert_eq!(follow_x86_jmp_thunk(0x7bc1_0100, &jmp8), Some(0x7bc1_00fa));
    }

    #[test]
    fn rewrites_only_arm64_machine_fields_up_to_terminator() {
        // 4 records:
        // [0] i386, flags = UserMode | Process (0x000a)
        // [1] arm64, flags = Native | Process (0x000c == PROCESSOR_ARCHITECTURE_ARM64!)
        // [2] terminator (Machine == 0, flags == 0)
        // [3] trailing caller data past terminator containing 0xaa64 and 0x000c
        let mut buf = [0_u8; 16];
        buf[0..2].copy_from_slice(&IMAGE_FILE_MACHINE_I386.to_le_bytes());
        buf[2..4].copy_from_slice(&0x000a_u16.to_le_bytes());
        buf[4..6].copy_from_slice(&IMAGE_FILE_MACHINE_ARM64.to_le_bytes());
        buf[6..8].copy_from_slice(&0x000c_u16.to_le_bytes());
        buf[8..12].copy_from_slice(&0_u32.to_le_bytes());
        buf[12..14].copy_from_slice(&IMAGE_FILE_MACHINE_ARM64.to_le_bytes());
        buf[14..16].copy_from_slice(&0x000c_u16.to_le_bytes());

        assert!(rewrite_supported_architectures(&mut buf));
        // Record 0 unchanged.
        assert_eq!(u16::from_le_bytes([buf[0], buf[1]]), IMAGE_FILE_MACHINE_I386);
        assert_eq!(u16::from_le_bytes([buf[2], buf[3]]), 0x000a);
        // Record 1 Machine rewritten to AMD64; Native|Process flags (0x000c) preserved intact.
        assert_eq!(u16::from_le_bytes([buf[4], buf[5]]), IMAGE_FILE_MACHINE_AMD64);
        assert_eq!(u16::from_le_bytes([buf[6], buf[7]]), 0x000c);
        // Record 2 terminator unchanged.
        assert_eq!(u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]), 0);
        // Record 3 trailing bytes past terminator untouched.
        assert_eq!(u16::from_le_bytes([buf[12], buf[13]]), IMAGE_FILE_MACHINE_ARM64);
        assert_eq!(u16::from_le_bytes([buf[14], buf[15]]), 0x000c);

        // Second pass is a no-op.
        assert!(!rewrite_supported_architectures(&mut buf));
    }
}
