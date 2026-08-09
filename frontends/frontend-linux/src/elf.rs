use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::error::Error;
use core::fmt;

use object::read::elf::{ElfFile32, ElfFile64, FileHeader as _, ProgramHeader};
use object::{Architecture, Endianness, FileKind, Object, elf};
use runtime::frontend::GuestMode;

use crate::memory::{FileImage, MappingPerms, MemoryOpError};
use crate::process::{
    LinuxMainImageInfo, LinuxProcess, LinuxProgramHeadersInfo, LinuxTlsImageInfo,
};

const ELF_PAGE_SIZE: u64 = 4096;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ElfImageKind {
    Executable,
    Dynamic,
}

#[derive(Clone, Debug)]
pub struct ElfLoadSegment {
    pub guest_addr: u64,
    pub mem_size: u64,
    pub file_offset: u64,
    pub file_size: u64,
    pub align: u64,
    pub perms: MappingPerms,
    pub data: Arc<[u8]>,
}

#[derive(Clone, Debug)]
pub(crate) struct ElfLoadSegmentLayout {
    pub guest_addr: u64,
    pub mem_size: u64,
    pub file_offset: u64,
    pub file_size: u64,
    pub perms: MappingPerms,
}

#[derive(Clone, Debug)]
pub(crate) struct ParsedElfLayout {
    pub guest_mode: GuestMode,
    pub image_kind: ElfImageKind,
    pub entry_point: u64,
    pub interpreter: Option<String>,
    pub committed_fault_signal: Option<i32>,
    pub brk_base: u64,
    pub program_headers: Option<LinuxProgramHeadersInfo>,
    pub tls_image: Option<LinuxTlsImageInfo>,
    pub image_guest_start: u64,
    pub image_guest_len: u64,
    pub segments: Vec<ElfLoadSegmentLayout>,
}

#[derive(Clone, Debug)]
pub struct ParsedElf {
    pub guest_mode: GuestMode,
    pub image_kind: ElfImageKind,
    pub entry_point: u64,
    pub interpreter: Option<String>,
    pub committed_fault_signal: Option<i32>,
    pub brk_base: u64,
    pub program_headers: Option<LinuxProgramHeadersInfo>,
    pub tls_image: Option<LinuxTlsImageInfo>,
    pub image_guest_start: u64,
    pub image_guest_len: u64,
    pub segments: Vec<ElfLoadSegment>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct MappedElf {
    pub load_bias: u64,
    pub entry_point: u64,
    pub brk_base: u64,
    pub program_headers: Option<LinuxProgramHeadersInfo>,
    pub tls_image: Option<LinuxTlsImageInfo>,
}

#[derive(Debug)]
pub enum ElfParseError {
    Object(object::Error),
    UnsupportedFormat(FileKind),
    UnsupportedArchitecture(Architecture),
    UnsupportedType(u16),
    MissingLoadSegment,
    InvalidProgramHeaderRange { offset: u64, size: u64 },
}

impl fmt::Display for ElfParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Object(err) => write!(f, "{err}"),
            Self::UnsupportedFormat(kind) => {
                write!(f, "unsupported image format for linux frontend: {kind:?}")
            }
            Self::UnsupportedArchitecture(arch) => {
                write!(
                    f,
                    "unsupported ELF architecture for linux frontend: {arch:?}"
                )
            }
            Self::UnsupportedType(elf_type) => {
                write!(
                    f,
                    "unsupported ELF image type for linux frontend: {elf_type:#x}"
                )
            }
            Self::MissingLoadSegment => write!(f, "ELF image has no PT_LOAD segments"),
            Self::InvalidProgramHeaderRange { offset, size } => write!(
                f,
                "ELF program header range {offset:#x}..{:#x} is outside the file",
                offset.saturating_add(*size)
            ),
        }
    }
}

impl Error for ElfParseError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Object(err) => Some(err),
            Self::UnsupportedFormat(_)
            | Self::UnsupportedArchitecture(_)
            | Self::UnsupportedType(_)
            | Self::MissingLoadSegment
            | Self::InvalidProgramHeaderRange { .. } => None,
        }
    }
}

impl From<object::Error> for ElfParseError {
    fn from(value: object::Error) -> Self {
        Self::Object(value)
    }
}

impl ParsedElf {
    pub fn parse(bytes: &[u8]) -> Result<Self, ElfParseError> {
        match FileKind::parse(bytes)? {
            FileKind::Elf32 => parse_elf32(bytes),
            FileKind::Elf64 => parse_elf64(bytes),
            kind => Err(ElfParseError::UnsupportedFormat(kind)),
        }
    }
}

impl ParsedElfLayout {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, ElfParseError> {
        match FileKind::parse(bytes)? {
            FileKind::Elf32 => parse_elf32_layout_raw(bytes),
            FileKind::Elf64 => parse_elf64_layout_raw(bytes),
            kind => Err(ElfParseError::UnsupportedFormat(kind)),
        }
    }

    #[must_use]
    pub fn is_dynamic(&self) -> bool {
        matches!(self.image_kind, ElfImageKind::Dynamic)
    }

    pub fn relocated_entry_point(&self, load_bias: u64) -> Result<u64, MemoryOpError> {
        checked_bias_add(self.entry_point, load_bias)
    }

    pub fn relocated_brk_base(&self, load_bias: u64) -> Result<u64, MemoryOpError> {
        checked_bias_add(self.brk_base, load_bias)
    }

    pub fn relocated_program_headers(
        &self,
        load_bias: u64,
    ) -> Result<Option<LinuxProgramHeadersInfo>, MemoryOpError> {
        self.program_headers
            .map(|headers| {
                Ok(LinuxProgramHeadersInfo {
                    guest_addr: checked_bias_add(headers.guest_addr, load_bias)?,
                    entry_size: headers.entry_size,
                    entry_count: headers.entry_count,
                })
            })
            .transpose()
    }

    pub fn relocated_tls_image(
        &self,
        load_bias: u64,
    ) -> Result<Option<LinuxTlsImageInfo>, MemoryOpError> {
        self.tls_image
            .map(|tls| {
                Ok(LinuxTlsImageInfo {
                    guest_addr: checked_bias_add(tls.guest_addr, load_bias)?,
                    mem_size: tls.mem_size,
                    file_size: tls.file_size,
                    align: tls.align,
                })
            })
            .transpose()
    }

    #[must_use]
    pub fn committed_fault_signal(&self) -> Option<i32> {
        self.committed_fault_signal
    }
}

impl ParsedElf {
    #[must_use]
    pub fn is_dynamic(&self) -> bool {
        matches!(self.image_kind, ElfImageKind::Dynamic)
    }

    pub fn relocated_entry_point(&self, load_bias: u64) -> Result<u64, MemoryOpError> {
        checked_bias_add(self.entry_point, load_bias)
    }

    pub fn relocated_brk_base(&self, load_bias: u64) -> Result<u64, MemoryOpError> {
        checked_bias_add(self.brk_base, load_bias)
    }

    pub fn relocated_program_headers(
        &self,
        load_bias: u64,
    ) -> Result<Option<LinuxProgramHeadersInfo>, MemoryOpError> {
        self.program_headers
            .map(|headers| {
                Ok(LinuxProgramHeadersInfo {
                    guest_addr: checked_bias_add(headers.guest_addr, load_bias)?,
                    entry_size: headers.entry_size,
                    entry_count: headers.entry_count,
                })
            })
            .transpose()
    }

    pub fn relocated_tls_image(
        &self,
        load_bias: u64,
    ) -> Result<Option<LinuxTlsImageInfo>, MemoryOpError> {
        self.tls_image
            .map(|tls| {
                Ok(LinuxTlsImageInfo {
                    guest_addr: checked_bias_add(tls.guest_addr, load_bias)?,
                    mem_size: tls.mem_size,
                    file_size: tls.file_size,
                    align: tls.align,
                })
            })
            .transpose()
    }

    #[must_use]
    pub fn committed_fault_signal(&self) -> Option<i32> {
        self.committed_fault_signal
    }

    pub fn map_into(
        &self,
        process: &LinuxProcess,
        load_bias: u64,
        name_prefix: &str,
        image_name: Option<&str>,
    ) -> Result<MappedElf, MemoryOpError> {
        for (segment_index, segment) in self.segments.iter().enumerate() {
            let guest_addr = checked_bias_add(segment.guest_addr, load_bias)?;
            process.unmap_overlaps(guest_addr, segment.mem_size)?;
            process.map_file_backed_region(
                guest_addr,
                segment.mem_size,
                FileImage {
                    file_backed_len: segment.file_size,
                    file_offset: segment.file_offset,
                    perms: segment.perms,
                    data: Arc::clone(&segment.data),
                    name: Some(image_name.map_or_else(
                        || format!("{name_prefix}[{segment_index}]"),
                        ToOwned::to_owned,
                    )),
                },
            )?;
        }

        Ok(MappedElf {
            load_bias,
            entry_point: self.relocated_entry_point(load_bias)?,
            brk_base: self.relocated_brk_base(load_bias)?,
            program_headers: self.relocated_program_headers(load_bias)?,
            tls_image: self.relocated_tls_image(load_bias)?,
        })
    }
}

impl ParsedElfLayout {
    #[allow(clippy::too_many_arguments)]
    fn from_segments(
        guest_mode: GuestMode,
        image_kind: ElfImageKind,
        entry_point: u64,
        interpreter: Option<String>,
        brk_base: u64,
        program_headers_addr: Option<u64>,
        phentsize: u64,
        phnum: u64,
        committed_fault_signal: Option<i32>,
        image_guest_start: u64,
        image_guest_end: u64,
        segments: Vec<ElfLoadSegmentLayout>,
        tls_image: Option<LinuxTlsImageInfo>,
    ) -> Result<Self, ElfParseError> {
        if segments.is_empty() {
            return Err(ElfParseError::MissingLoadSegment);
        }

        let image_guest_len = image_guest_end
            .checked_sub(image_guest_start)
            .ok_or(ElfParseError::MissingLoadSegment)?;

        Ok(Self {
            guest_mode,
            image_kind,
            entry_point,
            interpreter,
            committed_fault_signal,
            brk_base: align_up(brk_base, ELF_PAGE_SIZE)?,
            program_headers: program_headers_addr.map(|guest_addr| LinuxProgramHeadersInfo {
                guest_addr,
                entry_size: phentsize,
                entry_count: phnum,
            }),
            tls_image,
            image_guest_start,
            image_guest_len,
            segments,
        })
    }
}

impl MappedElf {
    #[must_use]
    pub fn into_main_image(self) -> LinuxMainImageInfo {
        LinuxMainImageInfo {
            load_bias: self.load_bias,
            entry_point: self.entry_point,
            brk_base: self.brk_base,
            program_headers: self.program_headers,
            tls_image: self.tls_image,
        }
    }
}

fn parse_elf32(bytes: &[u8]) -> Result<ParsedElf, ElfParseError> {
    let file = ElfFile32::<Endianness>::parse(bytes)?;
    let arch = file.architecture();
    if arch != Architecture::I386 {
        return Err(ElfParseError::UnsupportedArchitecture(arch));
    }

    let endian = file.endian();
    let header = file.elf_header();
    let image_kind = parse_image_kind(header.e_type(endian))?;
    let phoff = u64::from(header.e_phoff(endian));
    let phentsize = u64::from(header.e_phentsize(endian));
    let phnum = u64::from(header.e_phnum(endian));

    let mut interpreter = None;
    let mut segments = Vec::new();
    let mut brk_base = 0_u64;
    let mut program_headers_addr = None;
    let mut tls_image = None;
    let mut image_guest_start = u64::MAX;
    let mut image_guest_end = 0_u64;
    let mut committed_fault_signal = None;

    for header in file.elf_program_headers() {
        let p_type = header.p_type(endian);
        let file_offset = u64::from(header.p_offset(endian));
        let file_size = u64::from(header.p_filesz(endian));
        let mem_size = u64::from(header.p_memsz(endian));

        match p_type {
            elf::PT_PHDR => {
                program_headers_addr = Some(u64::from(header.p_vaddr(endian)));
            }
            elf::PT_LOAD => {
                if file_size != 0
                    && file_offset & (ELF_PAGE_SIZE - 1)
                        != (u64::from(header.p_vaddr(endian)) & (ELF_PAGE_SIZE - 1))
                {
                    committed_fault_signal = Some(crate::abi::SIGSEGV);
                }
                if program_headers_addr.is_none()
                    && file_range_contains(file_offset, file_size, phoff, phentsize * phnum)
                {
                    program_headers_addr =
                        Some(u64::from(header.p_vaddr(endian)).saturating_add(phoff - file_offset));
                }

                let segment = build_load_segment(
                    bytes,
                    u64::from(header.p_vaddr(endian)),
                    mem_size,
                    file_offset,
                    file_size,
                    u64::from(header.p_align(endian)),
                    mapping_perms_from_flags(header.p_flags(endian)),
                )?;
                image_guest_start = image_guest_start.min(segment.guest_addr);
                image_guest_end =
                    image_guest_end.max(segment.guest_addr.saturating_add(segment.mem_size));
                brk_base = brk_base.max(segment.guest_addr.saturating_add(segment.mem_size));
                segments.push(segment);
            }
            elf::PT_INTERP => {
                let data = slice_from_file(bytes, file_offset, file_size)?;
                interpreter = Some(parse_interp_string(data.as_ref()));
            }
            elf::PT_TLS => {
                tls_image = Some(LinuxTlsImageInfo {
                    guest_addr: u64::from(header.p_vaddr(endian)),
                    mem_size,
                    file_size,
                    align: u64::from(header.p_align(endian)),
                });
            }
            _ => {}
        }
    }

    ParsedElf::from_segments(
        GuestMode::X86,
        image_kind,
        file.entry(),
        interpreter,
        brk_base,
        program_headers_addr,
        phentsize,
        phnum,
        committed_fault_signal,
        image_guest_start,
        image_guest_end,
        segments,
        tls_image,
    )
}

fn parse_elf32_layout_raw(bytes: &[u8]) -> Result<ParsedElfLayout, ElfParseError> {
    if bytes.len() < 52 {
        return Err(ElfParseError::InvalidProgramHeaderRange {
            offset: 0,
            size: 52,
        });
    }
    let le = parse_elf_data(bytes)?;
    let e_machine = read_u16(bytes, 18, le)?;
    if e_machine != elf::EM_386 {
        return Err(ElfParseError::UnsupportedArchitecture(
            Architecture::Unknown,
        ));
    }
    let image_kind = parse_image_kind(read_u16(bytes, 16, le)?)?;
    let entry_point = u64::from(read_u32(bytes, 24, le)?);
    let phoff = u64::from(read_u32(bytes, 28, le)?);
    let phentsize = u64::from(read_u16(bytes, 42, le)?);
    let phnum = u64::from(read_u16(bytes, 44, le)?);

    let mut interpreter = None;
    let mut segments = Vec::new();
    let mut brk_base = 0_u64;
    let mut program_headers_addr = None;
    let mut tls_image = None;
    let mut image_guest_start = u64::MAX;
    let mut image_guest_end = 0_u64;
    let mut committed_fault_signal = None;

    for index in 0..phnum {
        let off = phoff.checked_add(index.saturating_mul(phentsize)).ok_or(
            ElfParseError::InvalidProgramHeaderRange {
                offset: phoff,
                size: phentsize.saturating_mul(phnum),
            },
        )?;
        let off_usize =
            usize::try_from(off).map_err(|_| ElfParseError::InvalidProgramHeaderRange {
                offset: off,
                size: phentsize,
            })?;
        let p_type = read_u32(bytes, off_usize, le)?;
        let file_offset = u64::from(read_u32(bytes, off_usize + 4, le)?);
        let guest_addr = u64::from(read_u32(bytes, off_usize + 8, le)?);
        let file_size = u64::from(read_u32(bytes, off_usize + 16, le)?);
        let mem_size = u64::from(read_u32(bytes, off_usize + 20, le)?);
        let flags = read_u32(bytes, off_usize + 24, le)?;
        let align = u64::from(read_u32(bytes, off_usize + 28, le)?);

        match p_type {
            elf::PT_PHDR => program_headers_addr = Some(guest_addr),
            elf::PT_LOAD => {
                if file_size != 0
                    && file_offset & (ELF_PAGE_SIZE - 1) != (guest_addr & (ELF_PAGE_SIZE - 1))
                {
                    committed_fault_signal = Some(crate::abi::SIGSEGV);
                }
                if program_headers_addr.is_none()
                    && file_range_contains(file_offset, file_size, phoff, phentsize * phnum)
                {
                    program_headers_addr = Some(guest_addr.saturating_add(phoff - file_offset));
                }
                let segment = build_load_segment_layout(
                    guest_addr,
                    mem_size,
                    file_offset,
                    file_size,
                    mapping_perms_from_flags(flags),
                )?;
                image_guest_start = image_guest_start.min(segment.guest_addr);
                image_guest_end =
                    image_guest_end.max(segment.guest_addr.saturating_add(segment.mem_size));
                brk_base = brk_base.max(segment.guest_addr.saturating_add(segment.mem_size));
                segments.push(segment);
            }
            elf::PT_INTERP => {
                let data = raw_slice_from_file(bytes, file_offset, file_size)?;
                interpreter = Some(parse_interp_string(data));
            }
            elf::PT_TLS => {
                tls_image = Some(LinuxTlsImageInfo {
                    guest_addr,
                    mem_size,
                    file_size,
                    align,
                });
            }
            _ => {}
        }
    }

    ParsedElfLayout::from_segments(
        GuestMode::X86,
        image_kind,
        entry_point,
        interpreter,
        brk_base,
        program_headers_addr,
        phentsize,
        phnum,
        committed_fault_signal,
        image_guest_start,
        image_guest_end,
        segments,
        tls_image,
    )
}

fn parse_elf64(bytes: &[u8]) -> Result<ParsedElf, ElfParseError> {
    let file = ElfFile64::<Endianness>::parse(bytes)?;
    let arch = file.architecture();
    if arch != Architecture::X86_64 {
        return Err(ElfParseError::UnsupportedArchitecture(arch));
    }

    let endian = file.endian();
    let header = file.elf_header();
    let image_kind = parse_image_kind(header.e_type(endian))?;
    let phoff: u64 = header.e_phoff(endian);
    let phentsize = u64::from(header.e_phentsize(endian));
    let phnum = u64::from(header.e_phnum(endian));

    let mut interpreter = None;
    let mut segments = Vec::new();
    let mut brk_base = 0_u64;
    let mut program_headers_addr = None;
    let mut tls_image = None;
    let mut image_guest_start = u64::MAX;
    let mut image_guest_end = 0_u64;
    let mut committed_fault_signal = None;

    for header in file.elf_program_headers() {
        let p_type = header.p_type(endian);
        let file_offset = header.p_offset(endian);
        let file_size = header.p_filesz(endian);
        let mem_size = header.p_memsz(endian);

        match p_type {
            elf::PT_PHDR => {
                program_headers_addr = Some(header.p_vaddr(endian));
            }
            elf::PT_LOAD => {
                let guest_addr: u64 = header.p_vaddr(endian);
                if file_size != 0
                    && file_offset & (ELF_PAGE_SIZE - 1) != (guest_addr & (ELF_PAGE_SIZE - 1))
                {
                    committed_fault_signal = Some(crate::abi::SIGSEGV);
                }
                if program_headers_addr.is_none()
                    && file_range_contains(file_offset, file_size, phoff, phentsize * phnum)
                {
                    program_headers_addr =
                        Some(header.p_vaddr(endian).saturating_add(phoff - file_offset));
                }

                let segment = build_load_segment(
                    bytes,
                    guest_addr,
                    mem_size,
                    file_offset,
                    file_size,
                    header.p_align(endian),
                    mapping_perms_from_flags(header.p_flags(endian)),
                )?;
                image_guest_start = image_guest_start.min(segment.guest_addr);
                image_guest_end =
                    image_guest_end.max(segment.guest_addr.saturating_add(segment.mem_size));
                brk_base = brk_base.max(segment.guest_addr.saturating_add(segment.mem_size));
                segments.push(segment);
            }
            elf::PT_INTERP => {
                let data = slice_from_file(bytes, file_offset, file_size)?;
                interpreter = Some(parse_interp_string(data.as_ref()));
            }
            elf::PT_TLS => {
                tls_image = Some(LinuxTlsImageInfo {
                    guest_addr: header.p_vaddr(endian),
                    mem_size,
                    file_size,
                    align: header.p_align(endian),
                });
            }
            _ => {}
        }
    }

    ParsedElf::from_segments(
        GuestMode::X86_64,
        image_kind,
        file.entry(),
        interpreter,
        brk_base,
        program_headers_addr,
        phentsize,
        phnum,
        committed_fault_signal,
        image_guest_start,
        image_guest_end,
        segments,
        tls_image,
    )
}

fn parse_elf64_layout_raw(bytes: &[u8]) -> Result<ParsedElfLayout, ElfParseError> {
    if bytes.len() < 64 {
        return Err(ElfParseError::InvalidProgramHeaderRange {
            offset: 0,
            size: 64,
        });
    }
    let le = parse_elf_data(bytes)?;
    let e_machine = read_u16(bytes, 18, le)?;
    if e_machine != elf::EM_X86_64 {
        return Err(ElfParseError::UnsupportedArchitecture(
            Architecture::Unknown,
        ));
    }
    let image_kind = parse_image_kind(read_u16(bytes, 16, le)?)?;
    let entry_point = read_u64(bytes, 24, le)?;
    let phoff = read_u64(bytes, 32, le)?;
    let phentsize = u64::from(read_u16(bytes, 54, le)?);
    let phnum = u64::from(read_u16(bytes, 56, le)?);

    let mut interpreter = None;
    let mut segments = Vec::new();
    let mut brk_base = 0_u64;
    let mut program_headers_addr = None;
    let mut tls_image = None;
    let mut image_guest_start = u64::MAX;
    let mut image_guest_end = 0_u64;
    let mut committed_fault_signal = None;

    for index in 0..phnum {
        let off = phoff.checked_add(index.saturating_mul(phentsize)).ok_or(
            ElfParseError::InvalidProgramHeaderRange {
                offset: phoff,
                size: phentsize.saturating_mul(phnum),
            },
        )?;
        let off_usize =
            usize::try_from(off).map_err(|_| ElfParseError::InvalidProgramHeaderRange {
                offset: off,
                size: phentsize,
            })?;
        let p_type = read_u32(bytes, off_usize, le)?;
        let flags = read_u32(bytes, off_usize + 4, le)?;
        let file_offset = read_u64(bytes, off_usize + 8, le)?;
        let guest_addr = read_u64(bytes, off_usize + 16, le)?;
        let file_size = read_u64(bytes, off_usize + 32, le)?;
        let mem_size = read_u64(bytes, off_usize + 40, le)?;
        let align = read_u64(bytes, off_usize + 48, le)?;

        match p_type {
            elf::PT_PHDR => program_headers_addr = Some(guest_addr),
            elf::PT_LOAD => {
                if file_size != 0
                    && file_offset & (ELF_PAGE_SIZE - 1) != (guest_addr & (ELF_PAGE_SIZE - 1))
                {
                    committed_fault_signal = Some(crate::abi::SIGSEGV);
                }
                if program_headers_addr.is_none()
                    && file_range_contains(file_offset, file_size, phoff, phentsize * phnum)
                {
                    program_headers_addr = Some(guest_addr.saturating_add(phoff - file_offset));
                }
                let segment = build_load_segment_layout(
                    guest_addr,
                    mem_size,
                    file_offset,
                    file_size,
                    mapping_perms_from_flags(flags),
                )?;
                image_guest_start = image_guest_start.min(segment.guest_addr);
                image_guest_end =
                    image_guest_end.max(segment.guest_addr.saturating_add(segment.mem_size));
                brk_base = brk_base.max(segment.guest_addr.saturating_add(segment.mem_size));
                segments.push(segment);
            }
            elf::PT_INTERP => {
                let data = raw_slice_from_file(bytes, file_offset, file_size)?;
                interpreter = Some(parse_interp_string(data));
            }
            elf::PT_TLS => {
                tls_image = Some(LinuxTlsImageInfo {
                    guest_addr,
                    mem_size,
                    file_size,
                    align,
                });
            }
            _ => {}
        }
    }

    ParsedElfLayout::from_segments(
        GuestMode::X86_64,
        image_kind,
        entry_point,
        interpreter,
        brk_base,
        program_headers_addr,
        phentsize,
        phnum,
        committed_fault_signal,
        image_guest_start,
        image_guest_end,
        segments,
        tls_image,
    )
}

impl ParsedElf {
    #[allow(clippy::too_many_arguments)]
    fn from_segments(
        guest_mode: GuestMode,
        image_kind: ElfImageKind,
        entry_point: u64,
        interpreter: Option<String>,
        brk_base: u64,
        program_headers_addr: Option<u64>,
        phentsize: u64,
        phnum: u64,
        committed_fault_signal: Option<i32>,
        image_guest_start: u64,
        image_guest_end: u64,
        segments: Vec<ElfLoadSegment>,
        tls_image: Option<LinuxTlsImageInfo>,
    ) -> Result<Self, ElfParseError> {
        if segments.is_empty() {
            return Err(ElfParseError::MissingLoadSegment);
        }

        let image_guest_len = image_guest_end
            .checked_sub(image_guest_start)
            .ok_or(ElfParseError::MissingLoadSegment)?;

        Ok(Self {
            guest_mode,
            image_kind,
            entry_point,
            interpreter,
            committed_fault_signal,
            brk_base: align_up(brk_base, ELF_PAGE_SIZE)?,
            program_headers: program_headers_addr.map(|guest_addr| LinuxProgramHeadersInfo {
                guest_addr,
                entry_size: phentsize,
                entry_count: phnum,
            }),
            tls_image,
            image_guest_start,
            image_guest_len,
            segments,
        })
    }
}

fn parse_image_kind(elf_type: u16) -> Result<ElfImageKind, ElfParseError> {
    match elf_type {
        elf::ET_EXEC => Ok(ElfImageKind::Executable),
        elf::ET_DYN => Ok(ElfImageKind::Dynamic),
        other => Err(ElfParseError::UnsupportedType(other)),
    }
}

fn file_range_contains(range_start: u64, range_len: u64, item_start: u64, item_len: u64) -> bool {
    let Some(range_end) = range_start.checked_add(range_len) else {
        return false;
    };
    let Some(item_end) = item_start.checked_add(item_len) else {
        return false;
    };
    item_start >= range_start && item_end <= range_end
}

fn build_load_segment(
    bytes: &[u8],
    guest_addr: u64,
    mem_size: u64,
    file_offset: u64,
    file_size: u64,
    align: u64,
    perms: MappingPerms,
) -> Result<ElfLoadSegment, ElfParseError> {
    let page_offset = guest_addr & (ELF_PAGE_SIZE - 1);
    let guest_base = guest_addr - page_offset;
    let file_base =
        file_offset
            .checked_sub(page_offset)
            .ok_or(ElfParseError::InvalidProgramHeaderRange {
                offset: file_offset,
                size: file_size,
            })?;
    let mapped_file_size =
        page_offset
            .checked_add(file_size)
            .ok_or(ElfParseError::InvalidProgramHeaderRange {
                offset: file_offset,
                size: file_size,
            })?;
    let mapped_mem_size = align_up(
        page_offset
            .checked_add(mem_size)
            .ok_or(ElfParseError::InvalidProgramHeaderRange {
                offset: file_offset,
                size: mem_size,
            })?,
        ELF_PAGE_SIZE,
    )?;
    let data = slice_from_file_allow_short(bytes, file_base, mapped_file_size)?;

    Ok(ElfLoadSegment {
        guest_addr: guest_base,
        mem_size: mapped_mem_size,
        file_offset: file_base,
        file_size: mapped_file_size,
        align,
        perms,
        data,
    })
}

fn build_load_segment_layout(
    guest_addr: u64,
    mem_size: u64,
    file_offset: u64,
    file_size: u64,
    perms: MappingPerms,
) -> Result<ElfLoadSegmentLayout, ElfParseError> {
    let page_offset = guest_addr & (ELF_PAGE_SIZE - 1);
    let guest_base = guest_addr - page_offset;
    let file_base =
        file_offset
            .checked_sub(page_offset)
            .ok_or(ElfParseError::InvalidProgramHeaderRange {
                offset: file_offset,
                size: file_size,
            })?;
    let mapped_file_size =
        page_offset
            .checked_add(file_size)
            .ok_or(ElfParseError::InvalidProgramHeaderRange {
                offset: file_offset,
                size: file_size,
            })?;
    let mapped_mem_size = align_up(
        page_offset
            .checked_add(mem_size)
            .ok_or(ElfParseError::InvalidProgramHeaderRange {
                offset: file_offset,
                size: mem_size,
            })?,
        ELF_PAGE_SIZE,
    )?;

    Ok(ElfLoadSegmentLayout {
        guest_addr: guest_base,
        mem_size: mapped_mem_size,
        file_offset: file_base,
        file_size: mapped_file_size,
        perms,
    })
}

fn checked_bias_add(value: u64, load_bias: u64) -> Result<u64, MemoryOpError> {
    value
        .checked_add(load_bias)
        .ok_or(MemoryOpError::AddressOverflow)
}

fn slice_from_file(bytes: &[u8], offset: u64, size: u64) -> Result<Arc<[u8]>, ElfParseError> {
    let end = offset
        .checked_add(size)
        .ok_or(ElfParseError::InvalidProgramHeaderRange { offset, size })?;
    let start = usize::try_from(offset)
        .map_err(|_| ElfParseError::InvalidProgramHeaderRange { offset, size })?;
    let end = usize::try_from(end)
        .map_err(|_| ElfParseError::InvalidProgramHeaderRange { offset, size })?;
    let slice = bytes
        .get(start..end)
        .ok_or(ElfParseError::InvalidProgramHeaderRange { offset, size })?;
    Ok(Arc::<[u8]>::from(slice))
}

fn slice_from_file_allow_short(
    bytes: &[u8],
    offset: u64,
    size: u64,
) -> Result<Arc<[u8]>, ElfParseError> {
    let start = usize::try_from(offset)
        .map_err(|_| ElfParseError::InvalidProgramHeaderRange { offset, size })?;
    let len = usize::try_from(size)
        .map_err(|_| ElfParseError::InvalidProgramHeaderRange { offset, size })?;
    if start > bytes.len() {
        return Err(ElfParseError::InvalidProgramHeaderRange { offset, size });
    }

    let mut data = vec![0_u8; len];
    let available = bytes.len().saturating_sub(start).min(len);
    if available != 0 {
        data[..available].copy_from_slice(&bytes[start..start + available]);
    }
    Ok(Arc::<[u8]>::from(data))
}

fn parse_elf_data(bytes: &[u8]) -> Result<bool, ElfParseError> {
    if bytes.len() < 6 || &bytes[..4] != b"\x7fELF" {
        return Err(ElfParseError::UnsupportedFormat(FileKind::Elf64));
    }
    match bytes[5] {
        1 => Ok(true),
        2 => Ok(false),
        _ => Err(ElfParseError::UnsupportedFormat(FileKind::Elf64)),
    }
}

fn raw_slice_from_file(bytes: &[u8], offset: u64, size: u64) -> Result<&[u8], ElfParseError> {
    let end = offset
        .checked_add(size)
        .ok_or(ElfParseError::InvalidProgramHeaderRange { offset, size })?;
    let start = usize::try_from(offset)
        .map_err(|_| ElfParseError::InvalidProgramHeaderRange { offset, size })?;
    let end = usize::try_from(end)
        .map_err(|_| ElfParseError::InvalidProgramHeaderRange { offset, size })?;
    bytes
        .get(start..end)
        .ok_or(ElfParseError::InvalidProgramHeaderRange { offset, size })
}

fn read_u16(bytes: &[u8], offset: usize, le: bool) -> Result<u16, ElfParseError> {
    let data = bytes
        .get(offset..offset + 2)
        .ok_or(ElfParseError::InvalidProgramHeaderRange {
            offset: offset as u64,
            size: 2,
        })?;
    let mut raw = [0_u8; 2];
    raw.copy_from_slice(data);
    Ok(if le {
        u16::from_le_bytes(raw)
    } else {
        u16::from_be_bytes(raw)
    })
}

fn read_u32(bytes: &[u8], offset: usize, le: bool) -> Result<u32, ElfParseError> {
    let data = bytes
        .get(offset..offset + 4)
        .ok_or(ElfParseError::InvalidProgramHeaderRange {
            offset: offset as u64,
            size: 4,
        })?;
    let mut raw = [0_u8; 4];
    raw.copy_from_slice(data);
    Ok(if le {
        u32::from_le_bytes(raw)
    } else {
        u32::from_be_bytes(raw)
    })
}

fn read_u64(bytes: &[u8], offset: usize, le: bool) -> Result<u64, ElfParseError> {
    let data = bytes
        .get(offset..offset + 8)
        .ok_or(ElfParseError::InvalidProgramHeaderRange {
            offset: offset as u64,
            size: 8,
        })?;
    let mut raw = [0_u8; 8];
    raw.copy_from_slice(data);
    Ok(if le {
        u64::from_le_bytes(raw)
    } else {
        u64::from_be_bytes(raw)
    })
}

fn mapping_perms_from_flags(p_flags: u32) -> MappingPerms {
    let mut perms = MappingPerms::empty();
    if p_flags & elf::PF_R != 0 {
        perms |= MappingPerms::READ;
    }
    if p_flags & elf::PF_W != 0 {
        perms |= MappingPerms::WRITE;
    }
    if p_flags & elf::PF_X != 0 {
        perms |= MappingPerms::EXEC;
    }
    perms
}

fn parse_interp_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn align_up(value: u64, align: u64) -> Result<u64, ElfParseError> {
    let addend = align - 1;
    let rounded = value
        .checked_add(addend)
        .ok_or(ElfParseError::InvalidProgramHeaderRange {
            offset: value,
            size: align,
        })?;
    Ok(rounded & !addend)
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::ElfImageKind;
    use alloc::format;
    use alloc::vec;
    use alloc::vec::Vec;
    use object::elf;

    const ELF_HEADER_SIZE: usize = 64;
    const PROGRAM_HEADER_SIZE: usize = 56;
    const PHDR_OFFSET: usize = ELF_HEADER_SIZE;
    const INTERP_OFFSET: usize = 0x300;
    const TEXT_OFFSET: usize = 0x1000;
    const DATA_OFFSET: usize = 0x2000;
    const TLS_OFFSET: usize = DATA_OFFSET + 0x40;
    const FILE_LEN: usize = 0x3000;

    pub(crate) fn build_test_elf64(
        image_kind: ElfImageKind,
        base_vaddr: u64,
        interpreter: Option<&str>,
    ) -> Vec<u8> {
        build_test_elf64_with_tls(image_kind, base_vaddr, interpreter, None)
    }

    pub(crate) fn build_test_elf64_with_tls(
        image_kind: ElfImageKind,
        base_vaddr: u64,
        interpreter: Option<&str>,
        tls: Option<(u64, u64, u64)>,
    ) -> Vec<u8> {
        let phnum = 4 + usize::from(interpreter.is_some()) + usize::from(tls.is_some());
        let mut bytes = vec![0_u8; FILE_LEN];

        bytes[0..4].copy_from_slice(b"\x7FELF");
        bytes[4] = elf::ELFCLASS64;
        bytes[5] = elf::ELFDATA2LSB;
        bytes[6] = elf::EV_CURRENT as u8;
        bytes[7] = elf::ELFOSABI_SYSV;

        put_u16(
            &mut bytes,
            16,
            match image_kind {
                ElfImageKind::Executable => elf::ET_EXEC,
                ElfImageKind::Dynamic => elf::ET_DYN,
            },
        );
        put_u16(&mut bytes, 18, elf::EM_X86_64);
        put_u32(&mut bytes, 20, u32::from(elf::EV_CURRENT));
        put_u64(&mut bytes, 24, base_vaddr + TEXT_OFFSET as u64);
        put_u64(&mut bytes, 32, PHDR_OFFSET as u64);
        put_u64(&mut bytes, 40, 0);
        put_u32(&mut bytes, 48, 0);
        put_u16(&mut bytes, 52, ELF_HEADER_SIZE as u16);
        put_u16(&mut bytes, 54, PROGRAM_HEADER_SIZE as u16);
        put_u16(&mut bytes, 56, phnum as u16);
        put_u16(&mut bytes, 58, 0);
        put_u16(&mut bytes, 60, 0);
        put_u16(&mut bytes, 62, 0);

        let mut ph_index = 0;
        write_program_header(
            &mut bytes,
            ph_index,
            elf::PT_PHDR,
            elf::PF_R,
            PHDR_OFFSET as u64,
            base_vaddr + PHDR_OFFSET as u64,
            (phnum * PROGRAM_HEADER_SIZE) as u64,
            (phnum * PROGRAM_HEADER_SIZE) as u64,
            8,
        );
        ph_index += 1;

        if let Some(interpreter) = interpreter {
            let interp_bytes = format!("{interpreter}\0");
            bytes[INTERP_OFFSET..INTERP_OFFSET + interp_bytes.len()]
                .copy_from_slice(interp_bytes.as_bytes());
            write_program_header(
                &mut bytes,
                ph_index,
                elf::PT_INTERP,
                elf::PF_R,
                INTERP_OFFSET as u64,
                base_vaddr + INTERP_OFFSET as u64,
                interp_bytes.len() as u64,
                interp_bytes.len() as u64,
                1,
            );
            ph_index += 1;
        }

        write_program_header(
            &mut bytes,
            ph_index,
            elf::PT_LOAD,
            elf::PF_R,
            0,
            base_vaddr,
            0x400,
            0x400,
            0x1000,
        );
        ph_index += 1;

        bytes[TEXT_OFFSET] = 0x90;
        bytes[TEXT_OFFSET + 1] = 0xC3;
        write_program_header(
            &mut bytes,
            ph_index,
            elf::PT_LOAD,
            elf::PF_R | elf::PF_X,
            TEXT_OFFSET as u64,
            base_vaddr + TEXT_OFFSET as u64,
            0x200,
            0x1000,
            0x1000,
        );
        ph_index += 1;

        bytes[DATA_OFFSET..DATA_OFFSET + 4].copy_from_slice(&[1, 2, 3, 4]);
        write_program_header(
            &mut bytes,
            ph_index,
            elf::PT_LOAD,
            elf::PF_R | elf::PF_W,
            DATA_OFFSET as u64,
            base_vaddr + DATA_OFFSET as u64,
            0x100,
            0x1000,
            0x1000,
        );
        ph_index += 1;

        if let Some((tls_file_size, tls_mem_size, tls_align)) = tls {
            for (index, byte) in bytes[TLS_OFFSET..TLS_OFFSET + tls_file_size as usize]
                .iter_mut()
                .enumerate()
            {
                *byte = 0xA0_u8.wrapping_add(index as u8);
            }
            write_program_header(
                &mut bytes,
                ph_index,
                elf::PT_TLS,
                elf::PF_R,
                TLS_OFFSET as u64,
                base_vaddr + TLS_OFFSET as u64,
                tls_file_size,
                tls_mem_size,
                tls_align,
            );
        }

        bytes
    }

    fn write_program_header(
        bytes: &mut [u8],
        index: usize,
        p_type: u32,
        p_flags: u32,
        p_offset: u64,
        p_vaddr: u64,
        p_filesz: u64,
        p_memsz: u64,
        p_align: u64,
    ) {
        let start = PHDR_OFFSET + index * PROGRAM_HEADER_SIZE;
        put_u32(bytes, start, p_type);
        put_u32(bytes, start + 4, p_flags);
        put_u64(bytes, start + 8, p_offset);
        put_u64(bytes, start + 16, p_vaddr);
        put_u64(bytes, start + 24, p_vaddr);
        put_u64(bytes, start + 32, p_filesz);
        put_u64(bytes, start + 40, p_memsz);
        put_u64(bytes, start + 48, p_align);
    }

    fn put_u16(bytes: &mut [u8], offset: usize, value: u16) {
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_string_trims_trailing_nul() {
        let path = parse_interp_string(b"/lib64/ld-linux-x86-64.so.2\0junk");
        assert_eq!(path, "/lib64/ld-linux-x86-64.so.2");
    }

    #[test]
    fn rejects_non_elf_input() {
        let err = ParsedElf::parse(b"not an elf")
            .err()
            .unwrap_or_else(|| panic!("expected parse error"));
        match err {
            ElfParseError::Object(_) | ElfParseError::UnsupportedFormat(_) => {}
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn relocates_dynamic_image_metadata() {
        let bytes = test_support::build_test_elf64(
            ElfImageKind::Dynamic,
            0,
            Some("/tmp/test-ld-linux-x86-64.so.2"),
        );
        let image = ParsedElf::parse(&bytes).unwrap_or_else(|err| panic!("parse failed: {err}"));

        assert!(image.is_dynamic());
        assert_eq!(image.image_guest_start, 0);
        assert_eq!(image.image_guest_len, 0x3000);
        assert_eq!(
            image
                .relocated_entry_point(0x5555_0000_0000)
                .unwrap_or_else(|err| panic!("entry relocation failed: {err}")),
            0x5555_0000_1000
        );
        assert_eq!(
            image
                .relocated_brk_base(0x5555_0000_0000)
                .unwrap_or_else(|err| panic!("brk relocation failed: {err}")),
            0x5555_0000_3000
        );
        assert_eq!(
            image
                .relocated_program_headers(0x5555_0000_0000)
                .unwrap_or_else(|err| panic!("program-header relocation failed: {err}")),
            Some(LinuxProgramHeadersInfo {
                guest_addr: 0x5555_0000_0040,
                entry_size: 56,
                entry_count: 5,
            })
        );
    }

    #[test]
    fn parses_and_relocates_tls_metadata() {
        let bytes = test_support::build_test_elf64_with_tls(
            ElfImageKind::Dynamic,
            0,
            None,
            Some((0x20, 0x40, 0x20)),
        );
        let image = ParsedElf::parse(&bytes).unwrap_or_else(|err| panic!("parse failed: {err}"));

        assert_eq!(
            image.tls_image,
            Some(LinuxTlsImageInfo {
                guest_addr: 0x2040,
                mem_size: 0x40,
                file_size: 0x20,
                align: 0x20,
            })
        );
        assert_eq!(
            image
                .relocated_tls_image(0x5555_0000_0000)
                .unwrap_or_else(|err| panic!("tls relocation failed: {err}")),
            Some(LinuxTlsImageInfo {
                guest_addr: 0x5555_0000_2040,
                mem_size: 0x40,
                file_size: 0x20,
                align: 0x20,
            })
        );
    }
}
