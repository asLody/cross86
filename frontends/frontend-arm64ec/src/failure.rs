use core::ffi::c_void;
#[cfg(not(test))]
use core::panic::PanicInfo;

use backend_aarch64::BackendError;
use runtime::EngineError;
use runtime::context::GuestContext;

use crate::ntdll;

pub const EXCEPTION_CODE: u32 = 0xe086_0001;

const PROTOCOL_VERSION: usize = 1;
const EXCEPTION_NONCONTINUABLE: u32 = 1;
const MAXIMUM_PARAMETERS: usize = 15;

#[repr(C)]
struct ExceptionRecord {
    code: u32,
    flags: u32,
    record: *mut ExceptionRecord,
    address: *mut c_void,
    parameter_count: u32,
    _padding: u32,
    parameters: [usize; MAXIMUM_PARAMETERS],
}

#[repr(usize)]
enum FailureKind {
    #[cfg(not(test))]
    Panic = 1,
    Configuration = 2,
    BackendFrontend = 0x100,
    BackendExecutableRange,
    BackendReadCode,
    BackendInstructionFetch,
    BackendInvalidOpcode,
    BackendInstructionTooLong,
    BackendDecode,
    BackendEmptyBlock,
    BackendLift,
    BackendAbiAssembly,
    BackendCodegen,
    BackendExitSite,
    BackendStateLayout,
    BackendInvalidCodeVersion,
    BackendCodeTooLarge,
    InvalidBlockRange = 0x200,
    CodeHeapPublish,
    HostExitProtocolViolation,
    MissingExitRecord,
    InvalidExitTag,
    MissingSynchronousFault,
    UntrackedCodeChange,
}

pub fn configuration(message: &str) -> ! {
    ntdll::debug_print(message);
    let mut report = Report::new(0);
    report.kind(FailureKind::Configuration);
    report.parameters[3] = hash(message.as_bytes());
    report.raise()
}

pub fn engine(context: &GuestContext, error: &EngineError<BackendError>) -> ! {
    let mut report = Report::new(context.rip);
    match error {
        EngineError::Backend(error) => report.backend(error),
        EngineError::InvalidBlockRange => report.kind(FailureKind::InvalidBlockRange),
        EngineError::CodeHeapPublish(_) => report.kind(FailureKind::CodeHeapPublish),
        EngineError::HostExitProtocolViolation { raw } => {
            report.kind(FailureKind::HostExitProtocolViolation);
            report.parameters[4] = *raw as usize;
        }
        EngineError::MissingExitRecord {
            guest_start,
            guest_end,
            entry,
            context_rip,
            host_exit_raw,
            code,
            code_len,
            ..
        } => {
            report.kind(FailureKind::MissingExitRecord);
            report.parameters[2] = *context_rip as usize;
            report.parameters[3] = *guest_start as usize;
            report.parameters[4] = *guest_end as usize;
            report.parameters[5] = *entry as usize;
            report.parameters[6] = *host_exit_raw as usize;
            report.bytes(7, code, *code_len);
        }
        EngineError::InvalidExitTag { raw } => {
            report.kind(FailureKind::InvalidExitTag);
            report.parameters[4] = usize::from(*raw);
        }
        EngineError::MissingSynchronousFault => {
            report.kind(FailureKind::MissingSynchronousFault);
        }
        EngineError::UntrackedCodeChange { guest_rip } => {
            report.kind(FailureKind::UntrackedCodeChange);
            report.parameters[3] = *guest_rip as usize;
        }
    }
    report.raise()
}

#[cfg(not(test))]
pub fn panic(info: &PanicInfo<'_>) -> ! {
    let mut report = Report::new(0);
    report.kind(FailureKind::Panic);
    if let Some(location) = info.location() {
        report.parameters[3] = hash(location.file().as_bytes());
        report.parameters[4] = location.line() as usize;
        report.parameters[5] = location.column() as usize;
    }
    report.raise()
}

#[cfg(not(test))]
#[panic_handler]
fn panic_handler(info: &PanicInfo<'_>) -> ! {
    panic(info)
}

struct Report {
    parameters: [usize; MAXIMUM_PARAMETERS],
}

impl Report {
    fn new(guest_rip: u64) -> Self {
        let mut parameters = [0; MAXIMUM_PARAMETERS];
        parameters[0] = PROTOCOL_VERSION;
        parameters[2] = guest_rip as usize;
        Self { parameters }
    }

    fn kind(&mut self, kind: FailureKind) {
        self.parameters[1] = kind as usize;
    }

    fn backend(&mut self, error: &BackendError) {
        match error {
            BackendError::Frontend { rip, .. } => {
                self.kind(FailureKind::BackendFrontend);
                self.parameters[3] = *rip as usize;
            }
            BackendError::ExecutableRange { rip, start, end } => {
                self.kind(FailureKind::BackendExecutableRange);
                self.parameters[3] = *rip as usize;
                self.parameters[4] = *start as usize;
                self.parameters[5] = *end as usize;
            }
            BackendError::ReadCode { rip, bytes, .. } => {
                self.kind(FailureKind::BackendReadCode);
                self.parameters[3] = *rip as usize;
                self.parameters[4] = *bytes;
            }
            BackendError::InstructionFetch {
                rip, fault_address, ..
            } => {
                self.kind(FailureKind::BackendInstructionFetch);
                self.parameters[3] = *rip as usize;
                self.parameters[4] = *fault_address as usize;
            }
            BackendError::InvalidOpcode { rip } => {
                self.kind(FailureKind::BackendInvalidOpcode);
                self.parameters[3] = *rip as usize;
            }
            BackendError::InstructionTooLong { rip } => {
                self.kind(FailureKind::BackendInstructionTooLong);
                self.parameters[3] = *rip as usize;
            }
            BackendError::Decode { rip, error } => {
                self.kind(FailureKind::BackendDecode);
                self.parameters[3] = *rip as usize;
                self.parameters[4] = *error as usize;
            }
            BackendError::EmptyBlock => self.kind(FailureKind::BackendEmptyBlock),
            BackendError::Lift {
                rip,
                error,
                code_start,
                code,
                code_len,
            } => {
                self.kind(FailureKind::BackendLift);
                self.parameters[3] = *rip as usize;
                self.parameters[4] = error.ip().unwrap_or(*rip) as usize;
                self.parameters[5] = *code_start as usize;
                self.bytes(6, code, *code_len);
            }
            BackendError::AbiAssembly(_) => self.kind(FailureKind::BackendAbiAssembly),
            BackendError::Codegen { rip, error } => {
                self.kind(FailureKind::BackendCodegen);
                self.parameters[3] = *rip as usize;
                self.parameters[4] = error.kind() as usize;
                for (destination, source) in
                    self.parameters[5..11].iter_mut().zip(error.diagnostic())
                {
                    *destination = source as usize;
                }
            }
            BackendError::ExitSite { word_offset } => {
                self.kind(FailureKind::BackendExitSite);
                self.parameters[4] = *word_offset as usize;
            }
            BackendError::StateLayout { offset } => {
                self.kind(FailureKind::BackendStateLayout);
                self.parameters[4] = *offset as usize;
            }
            BackendError::InvalidCodeVersion => {
                self.kind(FailureKind::BackendInvalidCodeVersion);
            }
            BackendError::CodeTooLarge => self.kind(FailureKind::BackendCodeTooLarge),
        }
    }

    fn bytes(&mut self, first: usize, bytes: &[u8; 32], len: u8) {
        self.parameters[first] = usize::from(len);
        for (index, chunk) in bytes.chunks(8).enumerate() {
            let slot = first + 1 + index;
            if slot >= MAXIMUM_PARAMETERS {
                break;
            }
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.parameters[slot] = usize::from_le_bytes(word);
        }
    }

    fn raise(self) -> ! {
        let mut record = ExceptionRecord {
            code: EXCEPTION_CODE,
            flags: EXCEPTION_NONCONTINUABLE,
            record: core::ptr::null_mut(),
            address: core::ptr::null_mut(),
            parameter_count: MAXIMUM_PARAMETERS as u32,
            _padding: 0,
            parameters: self.parameters,
        };
        unsafe {
            RtlRaiseException(&mut record);
        }
        ntdll::terminate_process(EXCEPTION_CODE as i32)
    }
}

fn hash(bytes: &[u8]) -> usize {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ usize::from(*byte)).wrapping_mul(0x1000_0000_01b3)
    })
}

unsafe extern "system" {
    fn RtlRaiseException(record: *mut ExceptionRecord);
}
