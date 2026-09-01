use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
#[cfg(not(test))]
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicBool, Ordering};

use backend_aarch64::BackendError;
use runtime::EngineError;
use runtime::context::GuestContext;
use serde_json::{Map, Value, json};

use crate::{memory, ntdll};

pub const FAILURE_STATUS: u32 = 0xe086_0001;

const SCHEMA_VERSION: u32 = 1;
static REPORTING: AtomicBool = AtomicBool::new(false);
const GPR_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

#[derive(Copy, Clone)]
#[repr(u32)]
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

impl FailureKind {
    fn name(self) -> &'static str {
        match self {
            #[cfg(not(test))]
            Self::Panic => "panic",
            Self::Configuration => "configuration",
            Self::BackendFrontend => "backend_frontend",
            Self::BackendExecutableRange => "backend_executable_range",
            Self::BackendReadCode => "backend_read_code",
            Self::BackendInstructionFetch => "backend_instruction_fetch",
            Self::BackendInvalidOpcode => "backend_invalid_opcode",
            Self::BackendInstructionTooLong => "backend_instruction_too_long",
            Self::BackendDecode => "backend_decode",
            Self::BackendEmptyBlock => "backend_empty_block",
            Self::BackendLift => "backend_lift",
            Self::BackendAbiAssembly => "backend_abi_assembly",
            Self::BackendCodegen => "backend_codegen",
            Self::BackendExitSite => "backend_exit_site",
            Self::BackendStateLayout => "backend_state_layout",
            Self::BackendInvalidCodeVersion => "backend_invalid_code_version",
            Self::BackendCodeTooLarge => "backend_code_too_large",
            Self::InvalidBlockRange => "invalid_block_range",
            Self::CodeHeapPublish => "code_heap_publish",
            Self::HostExitProtocolViolation => "host_exit_protocol_violation",
            Self::MissingExitRecord => "missing_exit_record",
            Self::InvalidExitTag => "invalid_exit_tag",
            Self::MissingSynchronousFault => "missing_synchronous_fault",
            Self::UntrackedCodeChange => "untracked_code_change",
        }
    }
}

pub fn configuration(message: &str) -> ! {
    begin_report();
    finish(
        FailureKind::Configuration,
        None,
        json!({
            "message": message,
            "message_hash": hex(hash(message.as_bytes()) as u64),
        }),
    )
}

pub fn engine(context: &GuestContext, error: &EngineError<BackendError>) -> ! {
    begin_report();
    finish(
        engine_failure_kind(error),
        Some(context),
        engine_error(error),
    )
}

#[cfg(not(test))]
pub fn panic(info: &PanicInfo<'_>) -> ! {
    begin_report();
    let source = info.location().map(|location| {
        json!({
            "file": location.file(),
            "line": location.line(),
            "column": location.column(),
        })
    });
    finish(
        FailureKind::Panic,
        None,
        json!({
            "message": format!("{info}"),
            "source": source,
        }),
    )
}

fn begin_report() {
    if REPORTING.swap(true, Ordering::AcqRel) {
        ntdll::terminate_process(FAILURE_STATUS as i32);
    }
}

#[cfg(not(test))]
#[panic_handler]
fn panic_handler(info: &PanicInfo<'_>) -> ! {
    panic(info)
}

fn finish(kind: FailureKind, context: Option<&GuestContext>, error: Value) -> ! {
    let process = ntdll::current_thread_info().ok().map(|thread| {
        json!({
            "id": hex(thread.process_id as u64),
            "thread_id": hex(thread.id as u64),
        })
    });
    let report = json!({
        "schema": "cross86.arm64ec.failure",
        "schema_version": SCHEMA_VERSION,
        "status": hex(u64::from(FAILURE_STATUS)),
        "kind": {
            "name": kind.name(),
            "code": hex(u64::from(kind as u32)),
        },
        "build": {
            "version": env!("CARGO_PKG_VERSION"),
            "fingerprint": backend_aarch64::BUILD_FINGERPRINT,
        },
        "process": process,
        "guest": context.map(guest_report),
        "error": error,
    });
    let text = serde_json::to_string_pretty(&report).unwrap_or_else(|error| {
        format!(
            "{{\"schema\":\"cross86.arm64ec.failure\",\"status\":\"{:#010x}\",\
             \"serialization_error\":\"{error}\"}}",
            FAILURE_STATUS
        )
    });
    let path = ntdll::write_failure_log(text.as_bytes());
    ntdll::debug_print(&format!(
        "fatal internal translator failure: {} ({:#010x})",
        kind.name(),
        FAILURE_STATUS
    ));
    for line in text.lines() {
        ntdll::debug_print(line);
    }
    if let Some(path) = path {
        ntdll::debug_print(&format!(
            "failure log written to {}",
            String::from_utf16_lossy(&path)
        ));
    }
    ntdll::terminate_process(FAILURE_STATUS as i32)
}

fn guest_report(context: &GuestContext) -> Value {
    let gpr = GPR_NAMES
        .iter()
        .zip(context.guest.gpr)
        .map(|(name, value)| ((*name).into(), Value::String(hex(value))))
        .collect::<Map<String, Value>>();
    let vectors = (0..context.guest.xmm.len())
        .map(|index| bytes_pair(&context.guest.xmm[index], &context.ymm_hi_value(index)))
        .collect::<Vec<_>>();
    let x87 = context
        .guest
        .x87_stack
        .iter()
        .copied()
        .map(hex)
        .collect::<Vec<_>>();
    let mapping = ntdll::query(context.guest.rip as usize).ok().map(|region| {
        let base = region.allocation_base as usize as u64;
        json!({
            "allocation_base": hex(base),
            "offset": context.guest.rip.checked_sub(base).map(hex),
        })
    });
    let mut code = [0_u8; 32];
    let code = memory::read_process_memory(context.guest.rip, &mut code)
        .is_ok()
        .then(|| bytes(&code));
    let exit = context.runtime.exit;
    let fault = context.runtime.fault;

    json!({
        "rip": hex(context.guest.rip),
        "rflags": hex(context.reconstruct_rflags()),
        "gpr": gpr,
        "segments": {
            "cs": hex(u64::from(context.guest.cs)),
            "ss": hex(u64::from(context.guest.ss)),
            "ds": hex(u64::from(context.guest.ds)),
            "es": hex(u64::from(context.guest.es)),
            "fs": hex(u64::from(context.guest.fs)),
            "gs": hex(u64::from(context.guest.gs)),
            "fs_base": hex(context.guest.fs_base),
            "gs_base": hex(context.guest.gs_base),
        },
        "simd": {
            "mxcsr": hex(u64::from(context.guest.mxcsr)),
            "ymm": vectors,
        },
        "x87": {
            "status": hex(u64::from(context.guest.fp_status)),
            "control": hex(u64::from(context.guest.fp_control)),
            "top": context.guest.x87_top,
            "tag_abridged": hex(u64::from(context.guest.x87_tag_abridged)),
            "slots": x87,
        },
        "mapping": mapping,
        "code": code,
        "runtime": {
            "exit": {
                "tag": hex(u64::from(exit.tag)),
                "flags": hex(u64::from(exit.flags)),
                "rip": hex(exit.rip),
                "arg0": hex(exit.arg0),
                "arg1": hex(exit.arg1),
            },
            "fault": {
                "generated": fault.generated_exception,
                "trap": fault.trap_number,
                "cause": fault.cause,
                "error_code": hex(u64::from(fault.error_code)),
            },
        },
    })
}

fn engine_error(error: &EngineError<BackendError>) -> Value {
    match error {
        EngineError::Backend(error) => backend_error(error),
        EngineError::InvalidBlockRange => json!({ "message": format!("{error}") }),
        EngineError::CodeHeapPublish(value) => json!({
            "message": format!("{error}"),
            "publish_error": format!("{value:?}"),
        }),
        EngineError::HostExitProtocolViolation { raw } => json!({
            "message": format!("{error}"),
            "host_exit_raw": hex(*raw),
        }),
        EngineError::MissingExitRecord {
            guest_start,
            guest_end,
            entry,
            context_rip,
            host_exit_raw,
            code,
            code_len,
            ..
        } => json!({
            "message": format!("{error}"),
            "guest_start": hex(*guest_start),
            "guest_end": hex(*guest_end),
            "host_entry": hex(*entry as u64),
            "context_rip": hex(*context_rip),
            "host_exit_raw": hex(*host_exit_raw),
            "host_code": bytes(&code[..usize::from(*code_len)]),
        }),
        EngineError::InvalidExitTag { raw } => json!({
            "message": format!("{error}"),
            "host_exit_tag": hex(u64::from(*raw)),
        }),
        EngineError::MissingSynchronousFault => json!({ "message": format!("{error}") }),
        EngineError::UntrackedCodeChange { guest_rip } => json!({
            "message": format!("{error}"),
            "changed_guest_rip": hex(*guest_rip),
        }),
    }
}

fn backend_error(error: &BackendError) -> Value {
    let message = format!("{error}");
    match error {
        BackendError::Frontend { rip, error } => json!({
            "message": message,
            "rip": hex(*rip),
            "frontend_error": format!("{error:?}"),
        }),
        BackendError::ExecutableRange { rip, start, end } => json!({
            "message": message,
            "rip": hex(*rip),
            "executable_start": hex(*start),
            "executable_end": hex(*end),
        }),
        BackendError::ReadCode { rip, bytes, error } => json!({
            "message": message,
            "rip": hex(*rip),
            "requested_bytes": bytes,
            "frontend_error": format!("{error:?}"),
        }),
        BackendError::InstructionFetch {
            rip,
            fault_address,
            error,
        } => json!({
            "message": message,
            "rip": hex(*rip),
            "fault_address": hex(*fault_address),
            "frontend_error": format!("{error:?}"),
        }),
        BackendError::InvalidOpcode { rip } | BackendError::InstructionTooLong { rip } => json!({
            "message": message,
            "rip": hex(*rip),
        }),
        BackendError::Decode { rip, error } => json!({
            "message": message,
            "rip": hex(*rip),
            "decode_error": format!("{error:?}"),
        }),
        BackendError::EmptyBlock
        | BackendError::InvalidCodeVersion
        | BackendError::CodeTooLarge => json!({ "message": message }),
        BackendError::Lift {
            rip,
            error,
            code_start,
            code,
            code_len,
        } => json!({
            "message": message,
            "rip": hex(*rip),
            "error_rip": hex(error.ip().unwrap_or(*rip)),
            "lift_error": format!("{error:?}"),
            "code_start": hex(*code_start),
            "code": bytes(&code[..usize::from(*code_len)]),
        }),
        BackendError::AbiAssembly(error) => json!({
            "message": message,
            "assembly_error": format!("{error:?}"),
        }),
        BackendError::Codegen { rip, error } => json!({
            "message": message,
            "rip": hex(*rip),
            "codegen_kind": hex(error.kind() as u64),
            "codegen_error": format!("{error:?}"),
            "codegen_values": error.diagnostic().map(hex),
        }),
        BackendError::ExitSite { word_offset } => json!({
            "message": message,
            "word_offset": hex(u64::from(*word_offset)),
        }),
        BackendError::StateLayout { offset } => json!({
            "message": message,
            "state_offset": hex(u64::from(*offset)),
        }),
    }
}

fn engine_failure_kind(error: &EngineError<BackendError>) -> FailureKind {
    match error {
        EngineError::Backend(error) => backend_failure_kind(error),
        EngineError::InvalidBlockRange => FailureKind::InvalidBlockRange,
        EngineError::CodeHeapPublish(_) => FailureKind::CodeHeapPublish,
        EngineError::HostExitProtocolViolation { .. } => FailureKind::HostExitProtocolViolation,
        EngineError::MissingExitRecord { .. } => FailureKind::MissingExitRecord,
        EngineError::InvalidExitTag { .. } => FailureKind::InvalidExitTag,
        EngineError::MissingSynchronousFault => FailureKind::MissingSynchronousFault,
        EngineError::UntrackedCodeChange { .. } => FailureKind::UntrackedCodeChange,
    }
}

fn backend_failure_kind(error: &BackendError) -> FailureKind {
    match error {
        BackendError::Frontend { .. } => FailureKind::BackendFrontend,
        BackendError::ExecutableRange { .. } => FailureKind::BackendExecutableRange,
        BackendError::ReadCode { .. } => FailureKind::BackendReadCode,
        BackendError::InstructionFetch { .. } => FailureKind::BackendInstructionFetch,
        BackendError::InvalidOpcode { .. } => FailureKind::BackendInvalidOpcode,
        BackendError::InstructionTooLong { .. } => FailureKind::BackendInstructionTooLong,
        BackendError::Decode { .. } => FailureKind::BackendDecode,
        BackendError::EmptyBlock => FailureKind::BackendEmptyBlock,
        BackendError::Lift { .. } => FailureKind::BackendLift,
        BackendError::AbiAssembly(_) => FailureKind::BackendAbiAssembly,
        BackendError::Codegen { .. } => FailureKind::BackendCodegen,
        BackendError::ExitSite { .. } => FailureKind::BackendExitSite,
        BackendError::StateLayout { .. } => FailureKind::BackendStateLayout,
        BackendError::InvalidCodeVersion => FailureKind::BackendInvalidCodeVersion,
        BackendError::CodeTooLarge => FailureKind::BackendCodeTooLarge,
    }
}

fn hex(value: u64) -> String {
    format!("0x{value:016x}")
}

fn bytes(value: &[u8]) -> String {
    let mut text = String::with_capacity(value.len() * 2);
    for byte in value {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

fn bytes_pair(low: &[u8], high: &[u8]) -> String {
    let mut text = String::with_capacity((low.len() + high.len()) * 2);
    for byte in low.iter().chain(high) {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

fn hash(bytes: &[u8]) -> usize {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ usize::from(*byte)).wrapping_mul(0x1000_0000_01b3)
    })
}
