use alloc::borrow::ToOwned;
use alloc::vec;
use alloc::vec::Vec;

use runtime::frontend::GuestMode;

use crate::abi;
use crate::hostcalls;
use crate::{HostError, LinuxProcess, MemoryOpError};

const DEFAULT_STACK_SIZE: u64 = 8 * 1024 * 1024;
const DEFAULT_GUARD_SIZE: u64 = 64 * 1024;
const AT_NULL: u64 = 0;
const AT_PHDR: u64 = 3;
const AT_PHENT: u64 = 4;
const AT_PHNUM: u64 = 5;
const AT_PAGESZ: u64 = 6;
const AT_BASE: u64 = 7;
const AT_FLAGS: u64 = 8;
const AT_ENTRY: u64 = 9;
const AT_UID: u64 = 11;
const AT_EUID: u64 = 12;
const AT_GID: u64 = 13;
const AT_EGID: u64 = 14;
const AT_CLKTCK: u64 = 17;
const AT_PLATFORM: u64 = 24;
const AT_RANDOM: u64 = 25;
const AT_SECURE: u64 = 23;
const AT_EXECFN: u64 = 31;
#[cfg(test)]
const AT_SYSINFO_EHDR: u64 = 33;
const AT_RANDOM_LEN: usize = 16;
const DEFAULT_STACK_TOP_X86: u64 = 0xC000_0000;
const DEFAULT_STACK_TOP_X86_64: u64 = 0x0000_7FFF_FFFF_F000;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct AuxvEntry {
    pub key: u64,
    pub value: u64,
}

#[derive(Clone, Debug)]
pub struct LinuxInitialStackBuilder {
    guest_mode: GuestMode,
    argv: Vec<Vec<u8>>,
    envp: Vec<Vec<u8>>,
    auxv: Vec<StackAuxEntry>,
    stack_size: u64,
    guard_size: u64,
    stack_top: Option<u64>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct LinuxInitialStack {
    pub guest_stack_base: u64,
    pub guest_stack_top: u64,
    pub mapping_len: u64,
    pub guard_size: u64,
    pub initial_rsp: u64,
}

#[derive(Clone, Debug)]
struct StackAuxEntry {
    key: u64,
    value: StackAuxValue,
}

#[derive(Clone, Debug)]
enum StackAuxValue {
    Immediate(u64),
    Payload(Vec<u8>),
}

impl LinuxInitialStackBuilder {
    #[must_use]
    pub fn new(guest_mode: GuestMode) -> Self {
        Self {
            guest_mode,
            argv: Vec::new(),
            envp: Vec::new(),
            auxv: Vec::new(),
            stack_size: DEFAULT_STACK_SIZE,
            guard_size: DEFAULT_GUARD_SIZE,
            stack_top: None,
        }
    }

    #[must_use]
    pub fn argv(mut self, argv: impl IntoIterator<Item = impl AsRef<[u8]>>) -> Self {
        self.argv = argv
            .into_iter()
            .map(|arg| nul_terminated(arg.as_ref()))
            .collect();
        self
    }

    #[must_use]
    pub fn envp(mut self, envp: impl IntoIterator<Item = impl AsRef<[u8]>>) -> Self {
        self.envp = envp
            .into_iter()
            .map(|entry| nul_terminated(entry.as_ref()))
            .collect();
        self
    }

    #[must_use]
    pub fn auxv(mut self, auxv: impl IntoIterator<Item = AuxvEntry>) -> Self {
        self.auxv = auxv
            .into_iter()
            .map(|entry| StackAuxEntry {
                key: entry.key,
                value: StackAuxValue::Immediate(entry.value),
            })
            .collect();
        self
    }

    pub fn with_process_auxv(
        mut self,
        process: &LinuxProcess,
        program_path: impl AsRef<[u8]>,
    ) -> Result<Self, MemoryOpError> {
        let image = process.main_image().ok_or_else(|| {
            MemoryOpError::Host(host_error(
                "process has no main image metadata",
                abi::EINVAL,
            ))
        })?;

        self.push_aux_immediate(AT_UID, current_uid());
        self.push_aux_immediate(AT_EUID, current_euid());
        self.push_aux_immediate(AT_GID, current_gid());
        self.push_aux_immediate(AT_EGID, current_egid());
        self.push_aux_immediate(AT_CLKTCK, clock_ticks_per_second());
        self.push_aux_immediate(AT_PAGESZ, host_page_size());
        self.push_aux_payload(AT_RANDOM, random_aux_bytes());
        self.push_aux_immediate(AT_SECURE, 0);
        self.push_aux_immediate(AT_FLAGS, 0);
        if let Some(program_headers) = image.program_headers {
            self.push_aux_immediate(AT_PHDR, program_headers.guest_addr);
            self.push_aux_immediate(AT_PHENT, program_headers.entry_size);
            self.push_aux_immediate(AT_PHNUM, program_headers.entry_count);
        }
        self.push_aux_payload(AT_PLATFORM, guest_platform(self.guest_mode));
        self.push_aux_immediate(AT_BASE, process.interpreter_base());
        self.push_aux_immediate(AT_ENTRY, image.entry_point);
        self.push_aux_payload(AT_EXECFN, nul_terminated(program_path.as_ref()));
        Ok(self)
    }

    #[must_use]
    pub fn stack_size(mut self, stack_size: u64) -> Self {
        self.stack_size = stack_size;
        self
    }

    #[must_use]
    pub fn guard_size(mut self, guard_size: u64) -> Self {
        self.guard_size = guard_size;
        self
    }

    #[must_use]
    pub fn stack_top(mut self, stack_top: u64) -> Self {
        self.stack_top = Some(stack_top);
        self
    }

    pub fn build(self, process: &LinuxProcess) -> Result<LinuxInitialStack, MemoryOpError> {
        let page_size = host_page_size();
        let pointer_size = match self.guest_mode {
            GuestMode::X86 => 4_u64,
            GuestMode::X86_64 => 8_u64,
        };
        let stack_align = 16_u64;

        let (aux_payloads, aux_payload_slots) = collect_aux_payloads(&self.auxv);
        let payload_bytes_total = total_len(&self.argv)?
            .checked_add(total_len(&self.envp)?)
            .and_then(|value| value.checked_add(total_len(&aux_payloads).ok()?))
            .ok_or(MemoryOpError::AddressOverflow)?;
        let auxv_count = self.auxv.len() as u64 + 1;
        let table_words = 1_u64
            .checked_add(self.argv.len() as u64)
            .and_then(|value| value.checked_add(1))
            .and_then(|value| value.checked_add(self.envp.len() as u64))
            .and_then(|value| value.checked_add(1))
            .and_then(|value| value.checked_add(auxv_count.checked_mul(2)?))
            .ok_or(MemoryOpError::AddressOverflow)?;
        let table_bytes = table_words
            .checked_mul(pointer_size)
            .ok_or(MemoryOpError::AddressOverflow)?;
        let min_usable = align_up(
            payload_bytes_total
                .checked_add(table_bytes)
                .and_then(|value| value.checked_add(stack_align))
                .ok_or(MemoryOpError::AddressOverflow)?,
            page_size,
        )?;
        let guard_size = align_up(self.guard_size, page_size)?;
        let usable_size = align_up(self.stack_size.max(min_usable), page_size)?;
        let mapping_len = guard_size
            .checked_add(usable_size)
            .ok_or(MemoryOpError::AddressOverflow)?;

        let default_stack_top = self.stack_top.or(Some(match self.guest_mode {
            GuestMode::X86 => DEFAULT_STACK_TOP_X86,
            GuestMode::X86_64 => DEFAULT_STACK_TOP_X86_64,
        }));
        let guest_stack_base = if let Some(stack_top) = default_stack_top {
            let base = stack_top
                .checked_sub(mapping_len)
                .ok_or(MemoryOpError::AddressOverflow)?;
            process.map_anonymous(
                Some(base),
                mapping_len,
                crate::MappingPerms::READ | crate::MappingPerms::WRITE,
                Some("[stack]".to_owned()),
            )?;
            base
        } else {
            process.map_anonymous(
                None,
                mapping_len,
                crate::MappingPerms::READ | crate::MappingPerms::WRITE,
                Some("[stack]".to_owned()),
            )?
        };
        if guard_size != 0 {
            process.protect(guest_stack_base, guard_size, crate::MappingPerms::empty())?;
        }

        let guest_stack_top = guest_stack_base
            .checked_add(mapping_len)
            .ok_or(MemoryOpError::AddressOverflow)?;
        let payload_start = guest_stack_top
            .checked_sub(payload_bytes_total)
            .ok_or(MemoryOpError::AddressOverflow)?;
        let mut initial_rsp = payload_start
            .checked_sub(table_bytes)
            .ok_or(MemoryOpError::AddressOverflow)?;
        initial_rsp = align_down(initial_rsp, stack_align);

        let image_len = usize::try_from(guest_stack_top - initial_rsp)
            .map_err(|_| MemoryOpError::AddressOverflow)?;
        let mut image = vec![0_u8; image_len];

        let (cursor, aux_payload_addrs) =
            place_payloads(&aux_payloads, guest_stack_top, initial_rsp, &mut image)?;
        let (cursor, envp_addrs) = place_payloads(&self.envp, cursor, initial_rsp, &mut image)?;
        let (_, argv_addrs) = place_payloads(&self.argv, cursor, initial_rsp, &mut image)?;

        let mut table_cursor = 0_usize;
        write_word(
            &mut image,
            &mut table_cursor,
            pointer_size,
            self.argv.len() as u64,
        )?;
        for &addr in &argv_addrs {
            write_word(&mut image, &mut table_cursor, pointer_size, addr)?;
        }
        write_word(&mut image, &mut table_cursor, pointer_size, 0)?;
        for &addr in &envp_addrs {
            write_word(&mut image, &mut table_cursor, pointer_size, addr)?;
        }
        write_word(&mut image, &mut table_cursor, pointer_size, 0)?;
        let mut resolved_auxv = Vec::with_capacity(self.auxv.len());
        for (aux, payload_slot) in self.auxv.iter().zip(aux_payload_slots.iter()) {
            write_word(&mut image, &mut table_cursor, pointer_size, aux.key)?;
            let value = match (&aux.value, payload_slot) {
                (StackAuxValue::Immediate(value), _) => *value,
                (StackAuxValue::Payload(_), Some(index)) => aux_payload_addrs[*index],
                (StackAuxValue::Payload(_), None) => {
                    return Err(MemoryOpError::Host(host_error(
                        "auxv payload table is inconsistent",
                        abi::EINVAL,
                    )));
                }
            };
            resolved_auxv.push(AuxvEntry {
                key: aux.key,
                value,
            });
            write_word(&mut image, &mut table_cursor, pointer_size, value)?;
        }
        write_word(&mut image, &mut table_cursor, pointer_size, AT_NULL)?;
        write_word(&mut image, &mut table_cursor, pointer_size, 0)?;

        process.write_memory(initial_rsp, &image)?;
        process.set_initial_auxv(resolved_auxv);

        Ok(LinuxInitialStack {
            guest_stack_base,
            guest_stack_top,
            mapping_len,
            guard_size,
            initial_rsp,
        })
    }

    fn push_aux_immediate(&mut self, key: u64, value: u64) {
        self.auxv.push(StackAuxEntry {
            key,
            value: StackAuxValue::Immediate(value),
        });
    }

    fn push_aux_payload(&mut self, key: u64, payload: Vec<u8>) {
        self.auxv.push(StackAuxEntry {
            key,
            value: StackAuxValue::Payload(payload),
        });
    }
}

fn collect_aux_payloads(auxv: &[StackAuxEntry]) -> (Vec<Vec<u8>>, Vec<Option<usize>>) {
    let mut payloads = Vec::new();
    let mut slots = Vec::with_capacity(auxv.len());
    for entry in auxv {
        match &entry.value {
            StackAuxValue::Immediate(_) => slots.push(None),
            StackAuxValue::Payload(bytes) => {
                slots.push(Some(payloads.len()));
                payloads.push(bytes.clone());
            }
        }
    }
    (payloads, slots)
}

fn nul_terminated(bytes: &[u8]) -> Vec<u8> {
    let mut owned = Vec::with_capacity(bytes.len() + 1);
    owned.extend_from_slice(bytes);
    owned.push(0);
    owned
}

fn total_len(strings: &[Vec<u8>]) -> Result<u64, MemoryOpError> {
    strings.iter().try_fold(0_u64, |acc, entry| {
        acc.checked_add(entry.len() as u64)
            .ok_or(MemoryOpError::AddressOverflow)
    })
}

fn place_payloads(
    payloads: &[Vec<u8>],
    mut cursor: u64,
    base_rsp: u64,
    image: &mut [u8],
) -> Result<(u64, Vec<u64>), MemoryOpError> {
    let mut addrs = vec![0_u64; payloads.len()];
    for (index, payload) in payloads.iter().enumerate().rev() {
        cursor = cursor
            .checked_sub(payload.len() as u64)
            .ok_or(MemoryOpError::AddressOverflow)?;
        let offset =
            usize::try_from(cursor - base_rsp).map_err(|_| MemoryOpError::AddressOverflow)?;
        image[offset..offset + payload.len()].copy_from_slice(payload);
        addrs[index] = cursor;
    }
    Ok((cursor, addrs))
}

fn write_word(
    image: &mut [u8],
    cursor: &mut usize,
    pointer_size: u64,
    value: u64,
) -> Result<(), MemoryOpError> {
    match pointer_size {
        4 => {
            let value = u32::try_from(value).map_err(|_| {
                MemoryOpError::Host(host_error(
                    "32-bit initial stack pointer does not fit in u32",
                    abi::EINVAL,
                ))
            })?;
            let end = *cursor + 4;
            image[*cursor..end].copy_from_slice(&value.to_le_bytes());
            *cursor = end;
        }
        8 => {
            let end = *cursor + 8;
            image[*cursor..end].copy_from_slice(&value.to_le_bytes());
            *cursor = end;
        }
        _ => {
            return Err(MemoryOpError::Host(host_error(
                "unsupported guest pointer size",
                abi::EINVAL,
            )));
        }
    }
    Ok(())
}

fn current_uid() -> u64 {
    hostcalls::getuid()
}

fn current_euid() -> u64 {
    hostcalls::geteuid()
}

fn current_gid() -> u64 {
    hostcalls::getgid()
}

fn current_egid() -> u64 {
    hostcalls::getegid()
}

fn clock_ticks_per_second() -> u64 {
    hostcalls::clock_ticks_per_second()
}

fn guest_platform(guest_mode: GuestMode) -> Vec<u8> {
    match guest_mode {
        GuestMode::X86 => b"i686\0".to_vec(),
        GuestMode::X86_64 => b"x86_64\0".to_vec(),
    }
}

fn random_aux_bytes() -> Vec<u8> {
    let mut bytes = vec![0_u8; AT_RANDOM_LEN];
    if hostcalls::fill_random(&mut bytes).is_err() {
        return bytes;
    }
    bytes
}

fn align_up(value: u64, align: u64) -> Result<u64, MemoryOpError> {
    let rounded = value
        .checked_add(align - 1)
        .ok_or(MemoryOpError::AddressOverflow)?;
    Ok(rounded & !(align - 1))
}

fn align_down(value: u64, align: u64) -> u64 {
    value & !(align - 1)
}

fn host_page_size() -> u64 {
    hostcalls::page_size()
}

fn host_error(context: &'static str, errno: i32) -> HostError {
    HostError { errno, context }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LinuxInterpreterInfo, LinuxMainImageInfo, LinuxProgramHeadersInfo};
    use std::collections::BTreeMap;

    #[test]
    fn builds_x86_initial_stack_image() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let stack = LinuxInitialStackBuilder::new(GuestMode::X86)
            .argv(["prog", "arg1"])
            .envp(["A=B"])
            .auxv([AuxvEntry {
                key: 6,
                value: 4096,
            }])
            .stack_size(0x20_000)
            .guard_size(0x1000)
            .stack_top(0xBF00_0000)
            .build(&process)
            .unwrap_or_else(|err| panic!("stack build failed: {err}"));

        let mut header = [0_u8; 4 * 9];
        process
            .read_memory(stack.initial_rsp, &mut header)
            .unwrap_or_else(|err| panic!("read failed: {err:?}"));

        let read_u32 = |index: usize| {
            let start = index * 4;
            u32::from_le_bytes(
                header[start..start + 4]
                    .try_into()
                    .unwrap_or_else(|_| panic!("failed to decode stack header word {index}")),
            )
        };

        assert_eq!(read_u32(0), 2);
        let argv0 = read_u32(1) as u64;
        let argv1 = read_u32(2) as u64;
        assert_eq!(read_u32(3), 0);
        let env0 = read_u32(4) as u64;
        assert_eq!(read_u32(5), 0);
        assert_eq!(read_u32(6), 6);
        assert_eq!(read_u32(7), 4096);
        assert_eq!(read_u32(8), 0);

        let mut bytes = [0_u8; 5];
        process
            .read_memory(argv0, &mut bytes)
            .unwrap_or_else(|err| panic!("argv0 read failed: {err:?}"));
        assert_eq!(&bytes, b"prog\0");

        process
            .read_memory(argv1, &mut bytes)
            .unwrap_or_else(|err| panic!("argv1 read failed: {err:?}"));
        assert_eq!(&bytes, b"arg1\0");

        let mut env_bytes = [0_u8; 4];
        process
            .read_memory(env0, &mut env_bytes)
            .unwrap_or_else(|err| panic!("env read failed: {err:?}"));
        assert_eq!(&env_bytes, b"A=B\0");
    }

    #[test]
    fn builds_x86_64_initial_stack_image() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        let stack = LinuxInitialStackBuilder::new(GuestMode::X86_64)
            .argv(["prog", "arg1"])
            .envp(["A=B"])
            .auxv([AuxvEntry {
                key: 6,
                value: 4096,
            }])
            .stack_size(0x20_000)
            .guard_size(0x1000)
            .stack_top(0x0000_7FFF_FEFF_F000)
            .build(&process)
            .unwrap_or_else(|err| panic!("stack build failed: {err}"));

        assert_eq!(stack.initial_rsp & 0xF, 0);

        let mut header = [0_u8; 8 * 9];
        process
            .read_memory(stack.initial_rsp, &mut header)
            .unwrap_or_else(|err| panic!("read failed: {err:?}"));

        let read_u64 = |index: usize| {
            let start = index * 8;
            u64::from_le_bytes(
                header[start..start + 8]
                    .try_into()
                    .unwrap_or_else(|_| panic!("failed to decode stack header word {index}")),
            )
        };

        assert_eq!(read_u64(0), 2);
        let argv0 = read_u64(1);
        let argv1 = read_u64(2);
        assert_eq!(read_u64(3), 0);
        let env0 = read_u64(4);
        assert_eq!(read_u64(5), 0);
        assert_eq!(read_u64(6), 6);
        assert_eq!(read_u64(7), 4096);
        assert_eq!(read_u64(8), 0);

        assert!(argv0 >= stack.initial_rsp);
        assert!(argv1 >= stack.initial_rsp);
        assert!(env0 >= stack.initial_rsp);
        assert!(argv0 < stack.guest_stack_top);
        assert!(argv1 < stack.guest_stack_top);
        assert!(env0 < stack.guest_stack_top);

        let mut bytes = [0_u8; 5];
        process
            .read_memory(argv0, &mut bytes)
            .unwrap_or_else(|err| panic!("argv0 read failed: {err:?}"));
        assert_eq!(&bytes, b"prog\0");

        process
            .read_memory(argv1, &mut bytes)
            .unwrap_or_else(|err| panic!("argv1 read failed: {err:?}"));
        assert_eq!(&bytes, b"arg1\0");

        let mut env_bytes = [0_u8; 4];
        process
            .read_memory(env0, &mut env_bytes)
            .unwrap_or_else(|err| panic!("env read failed: {err:?}"));
        assert_eq!(&env_bytes, b"A=B\0");
    }

    #[test]
    fn appends_process_auxv_entries_and_payloads() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        process.set_main_image_info(LinuxMainImageInfo {
            load_bias: 0x804_8000,
            entry_point: 0x804_9123,
            brk_base: 0x804_B000,
            program_headers: Some(LinuxProgramHeadersInfo {
                guest_addr: 0x804_8034,
                entry_size: 0x20,
                entry_count: 7,
            }),
            tls_image: None,
        });
        process.set_interpreter(Some(LinuxInterpreterInfo {
            path: "/lib/ld-linux.so.2".to_owned(),
            load_bias: 0xF7FC_0000,
            entry_point: 0xF7FD_1000,
            tls_image: None,
        }));

        let stack = LinuxInitialStackBuilder::new(GuestMode::X86)
            .argv(["prog"])
            .with_process_auxv(&process, "/tmp/prog")
            .unwrap_or_else(|err| panic!("auxv setup failed: {err}"))
            .stack_top(0xC000_0000)
            .build(&process)
            .unwrap_or_else(|err| panic!("stack build failed: {err}"));

        let auxv = read_x86_auxv(&process, stack);
        assert_eq!(auxv[&AT_PAGESZ], host_page_size());
        assert_eq!(auxv[&AT_FLAGS], 0);
        assert_eq!(auxv[&AT_PHDR], 0x804_8034);
        assert_eq!(auxv[&AT_PHENT], 0x20);
        assert_eq!(auxv[&AT_PHNUM], 7);
        assert_eq!(auxv[&AT_BASE], 0xF7FC_0000);
        assert_eq!(auxv[&AT_ENTRY], 0x804_9123);
        assert!(!auxv.contains_key(&AT_SYSINFO_EHDR));
        assert!(auxv.contains_key(&AT_UID));
        assert!(auxv.contains_key(&AT_EUID));
        assert!(auxv.contains_key(&AT_GID));
        assert!(auxv.contains_key(&AT_EGID));
        assert!(auxv.contains_key(&AT_CLKTCK));

        let execfn = auxv[&AT_EXECFN];
        let mut exec_path = [0_u8; 10];
        process
            .read_memory(execfn, &mut exec_path)
            .unwrap_or_else(|err| panic!("AT_EXECFN read failed: {err:?}"));
        assert_eq!(&exec_path, b"/tmp/prog\0");

        let random = auxv[&AT_RANDOM];
        assert!(random >= stack.initial_rsp);
        assert!(random + AT_RANDOM_LEN as u64 <= stack.guest_stack_top);

        let platform = auxv[&AT_PLATFORM];
        let mut platform_bytes = [0_u8; 5];
        process
            .read_memory(platform, &mut platform_bytes)
            .unwrap_or_else(|err| panic!("AT_PLATFORM read failed: {err:?}"));
        assert_eq!(&platform_bytes, b"i686\0");
    }

    #[test]
    fn appends_x86_64_process_auxv_entries_and_payloads() {
        let process = LinuxProcess::with_default_address_space(GuestMode::X86_64)
            .unwrap_or_else(|err| panic!("process creation failed: {err}"));
        process.set_main_image_info(LinuxMainImageInfo {
            load_bias: 0,
            entry_point: 0x401_740,
            brk_base: 0x4B20_00,
            program_headers: Some(LinuxProgramHeadersInfo {
                guest_addr: 0x400_040,
                entry_size: 0x38,
                entry_count: 10,
            }),
            tls_image: None,
        });
        process.set_interpreter(Some(LinuxInterpreterInfo {
            path: "/lib64/ld-linux-x86-64.so.2".to_owned(),
            load_bias: 0x7FFF_F7FC_0000,
            entry_point: 0x7FFF_F7FD_1000,
            tls_image: None,
        }));

        let stack = LinuxInitialStackBuilder::new(GuestMode::X86_64)
            .argv(["prog"])
            .with_process_auxv(&process, "/tmp/prog")
            .unwrap_or_else(|err| panic!("auxv setup failed: {err}"))
            .stack_top(0x0000_7FFF_FDFF_F000)
            .build(&process)
            .unwrap_or_else(|err| panic!("stack build failed: {err}"));

        let auxv = read_x86_64_auxv(&process, stack);
        assert_eq!(auxv[&AT_PAGESZ], host_page_size());
        assert_eq!(auxv[&AT_FLAGS], 0);
        assert_eq!(auxv[&AT_PHDR], 0x400_040);
        assert_eq!(auxv[&AT_PHENT], 0x38);
        assert_eq!(auxv[&AT_PHNUM], 10);
        assert_eq!(auxv[&AT_BASE], 0x7FFF_F7FC_0000);
        assert_eq!(auxv[&AT_ENTRY], 0x401_740);
        assert!(!auxv.contains_key(&AT_SYSINFO_EHDR));
        assert!(auxv.contains_key(&AT_UID));
        assert!(auxv.contains_key(&AT_EUID));
        assert!(auxv.contains_key(&AT_GID));
        assert!(auxv.contains_key(&AT_EGID));
        assert!(auxv.contains_key(&AT_CLKTCK));

        let execfn = auxv[&AT_EXECFN];
        let mut exec_path = [0_u8; 10];
        process
            .read_memory(execfn, &mut exec_path)
            .unwrap_or_else(|err| panic!("AT_EXECFN read failed: {err:?}"));
        assert_eq!(&exec_path, b"/tmp/prog\0");

        let random = auxv[&AT_RANDOM];
        assert!(random >= stack.initial_rsp);
        assert!(random + AT_RANDOM_LEN as u64 <= stack.guest_stack_top);

        let platform = auxv[&AT_PLATFORM];
        let mut platform_bytes = [0_u8; 7];
        process
            .read_memory(platform, &mut platform_bytes)
            .unwrap_or_else(|err| panic!("AT_PLATFORM read failed: {err:?}"));
        assert_eq!(&platform_bytes, b"x86_64\0");
    }

    fn read_x86_auxv(process: &LinuxProcess, stack: LinuxInitialStack) -> BTreeMap<u64, u64> {
        read_auxv(process, stack, 4)
    }

    fn read_x86_64_auxv(process: &LinuxProcess, stack: LinuxInitialStack) -> BTreeMap<u64, u64> {
        read_auxv(process, stack, 8)
    }

    fn read_auxv(
        process: &LinuxProcess,
        stack: LinuxInitialStack,
        pointer_size: usize,
    ) -> BTreeMap<u64, u64> {
        let image_len = usize::try_from(stack.guest_stack_top - stack.initial_rsp)
            .unwrap_or_else(|_| panic!("stack image length does not fit usize"));
        let mut words = vec![0_u8; image_len];
        process
            .read_memory(stack.initial_rsp, &mut words)
            .unwrap_or_else(|err| panic!("read failed: {err:?}"));

        let read_word = |index: usize| -> u64 {
            let start = index * pointer_size;
            match pointer_size {
                4 => u32::from_le_bytes(
                    words[start..start + 4]
                        .try_into()
                        .unwrap_or_else(|_| panic!("failed to decode stack word {index}")),
                ) as u64,
                8 => u64::from_le_bytes(
                    words[start..start + 8]
                        .try_into()
                        .unwrap_or_else(|_| panic!("failed to decode stack word {index}")),
                ),
                _ => panic!("unsupported pointer size {pointer_size}"),
            }
        };

        let argc = read_word(0) as usize;
        let mut cursor = 1 + argc + 1;
        while read_word(cursor) != 0 {
            cursor += 1;
        }
        cursor += 1;

        let mut auxv = BTreeMap::new();
        loop {
            let key = read_word(cursor);
            let value = read_word(cursor + 1);
            cursor += 2;
            if key == AT_NULL {
                break;
            }
            auxv.insert(key, value);
        }
        auxv
    }
}
