use core::fmt;

use aarch64_asm::AssembleError;
use aarch64_codegen::CompileError;
use iced_x86::DecoderError;
use runtime::memory::FrontendMemoryError;
use x86_lifter::LiftError;

#[derive(Debug)]
pub enum BackendError {
    Frontend {
        rip: u64,
        error: FrontendMemoryError,
    },
    ExecutableRange {
        rip: u64,
        start: u64,
        end: u64,
    },
    ReadCode {
        rip: u64,
        bytes: usize,
        error: FrontendMemoryError,
    },
    InstructionFetch {
        rip: u64,
        fault_address: u64,
        error: FrontendMemoryError,
    },
    InvalidOpcode {
        rip: u64,
    },
    InstructionTooLong {
        rip: u64,
    },
    Decode {
        rip: u64,
        error: DecoderError,
    },
    EmptyBlock,
    Lift {
        rip: u64,
        error: LiftError,
        code_start: u64,
        code: [u8; 32],
        code_len: u8,
    },
    AbiAssembly(AssembleError),
    Codegen {
        rip: u64,
        error: CompileError,
    },
    ExitSite {
        word_offset: u32,
    },
    StateLayout {
        offset: u32,
    },
    InvalidCodeVersion,
    CodeTooLarge,
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Frontend { rip, error } => {
                write!(f, "executable range query failed at {rip:#x}: {error:?}")
            }
            Self::ExecutableRange { rip, start, end } => write!(
                f,
                "invalid executable range for {rip:#x}: {start:#x}..{end:#x}"
            ),
            Self::ReadCode { rip, bytes, error } => {
                write!(
                    f,
                    "guest code read failed at {rip:#x} ({bytes} bytes): {error:?}"
                )
            }
            Self::InstructionFetch {
                rip,
                fault_address,
                error,
            } => write!(
                f,
                "instruction fetch at {rip:#x} crossed into {fault_address:#x}: {error:?}"
            ),
            Self::InvalidOpcode { rip } => write!(f, "invalid x86 opcode at {rip:#x}"),
            Self::InstructionTooLong { rip } => {
                write!(f, "x86 instruction at {rip:#x} exceeds 15 bytes")
            }
            Self::Decode { rip, error } => {
                write!(f, "x86 decode failed at {rip:#x}: {error:?}")
            }
            Self::EmptyBlock => f.write_str("decoded block is empty"),
            Self::Lift {
                rip,
                error,
                code_start,
                code,
                code_len,
            } => {
                write!(
                    f,
                    "x86 lift failed at {rip:#x}: {error:?}; \
                     code[{code_start:#x}]="
                )?;
                for byte in &code[..usize::from(*code_len)] {
                    write!(f, "{byte:02x}")?;
                }
                Ok(())
            }
            Self::AbiAssembly(error) => {
                write!(f, "runtime ABI assembly failed: {error:?}")
            }
            Self::Codegen { rip, error } => {
                write!(f, "AArch64 code generation failed at {rip:#x}: {error:?}")
            }
            Self::ExitSite { word_offset } => {
                write!(f, "invalid compiled exit at word offset {word_offset}")
            }
            Self::StateLayout { offset } => {
                write!(f, "guest state offset is not directly encodable: {offset}")
            }
            Self::InvalidCodeVersion => f.write_str("guarded compilation requires one code range"),
            Self::CodeTooLarge => f.write_str("compiled block is too large"),
        }
    }
}
