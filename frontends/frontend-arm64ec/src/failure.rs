use alloc::format;
use alloc::string::String;
use core::fmt::Write as _;
#[cfg(not(test))]
use core::panic::PanicInfo;
use core::sync::atomic::{AtomicBool, Ordering};

use backend_aarch64::BackendError;
use runtime::EngineError;
use runtime::context::GuestContext;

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

struct JsonWriter {
    out: String,
    indent: usize,
    needs_comma: bool,
}

impl JsonWriter {
    fn new() -> Self {
        Self {
            out: String::with_capacity(2048),
            indent: 0,
            needs_comma: false,
        }
    }

    fn write_indent(&mut self) {
        for _ in 0..self.indent {
            self.out.push_str("  ");
        }
    }

    fn begin_entry(&mut self) {
        if self.needs_comma {
            self.out.push(',');
        }
        self.out.push('\n');
        self.write_indent();
        self.needs_comma = true;
    }

    fn write_escaped(&mut self, value: &str) {
        self.out.push('"');
        for ch in value.chars() {
            match ch {
                '"' => self.out.push_str("\\\""),
                '\\' => self.out.push_str("\\\\"),
                '\u{08}' => self.out.push_str("\\b"),
                '\u{0c}' => self.out.push_str("\\f"),
                '\n' => self.out.push_str("\\n"),
                '\r' => self.out.push_str("\\r"),
                '\t' => self.out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(self.out, "\\u{:04x}", c as u32);
                }
                c => self.out.push(c),
            }
        }
        self.out.push('"');
    }

    fn object(&mut self, f: impl FnOnce(&mut Self)) {
        self.out.push('{');
        self.indent += 1;
        let saved = self.needs_comma;
        self.needs_comma = false;
        f(self);
        let had_entries = self.needs_comma;
        self.indent -= 1;
        if had_entries {
            self.out.push('\n');
            self.write_indent();
        }
        self.out.push('}');
        self.needs_comma = saved;
    }

    fn array(&mut self, f: impl FnOnce(&mut Self)) {
        self.out.push('[');
        self.indent += 1;
        let saved = self.needs_comma;
        self.needs_comma = false;
        f(self);
        let had_entries = self.needs_comma;
        self.indent -= 1;
        if had_entries {
            self.out.push('\n');
            self.write_indent();
        }
        self.out.push(']');
        self.needs_comma = saved;
    }

    fn key(&mut self, name: &str) {
        self.begin_entry();
        self.write_escaped(name);
        self.out.push_str(": ");
    }

    fn field_str(&mut self, name: &str, value: &str) {
        self.key(name);
        self.write_escaped(value);
    }

    fn field_opt_str(&mut self, name: &str, value: Option<&str>) {
        self.key(name);
        match value {
            Some(v) => self.write_escaped(v),
            None => self.out.push_str("null"),
        }
    }

    fn field_u64(&mut self, name: &str, value: u64) {
        self.key(name);
        let _ = write!(self.out, "{value}");
    }

    fn field_hex(&mut self, name: &str, value: u64) {
        self.key(name);
        let _ = write!(self.out, "\"0x{value:016x}\"");
    }

    fn field_object(&mut self, name: &str, f: impl FnOnce(&mut Self)) {
        self.key(name);
        self.object(f);
    }

    fn field_array(&mut self, name: &str, f: impl FnOnce(&mut Self)) {
        self.key(name);
        self.array(f);
    }

    fn field_null(&mut self, name: &str) {
        self.key(name);
        self.out.push_str("null");
    }

    fn elem_str(&mut self, value: &str) {
        self.begin_entry();
        self.write_escaped(value);
    }

    fn elem_hex(&mut self, value: u64) {
        self.begin_entry();
        let _ = write!(self.out, "\"0x{value:016x}\"");
    }

    fn finish(self) -> String {
        self.out
    }
}

pub fn configuration(message: &str) -> ! {
    begin_report();
    finish(FailureKind::Configuration, None, |w| {
        w.object(|w| {
            w.field_str("message", message);
            w.field_hex("message_hash", hash(message.as_bytes()) as u64);
        });
    })
}

pub fn engine(context: &GuestContext, error: &EngineError<BackendError>) -> ! {
    begin_report();
    finish(engine_failure_kind(error), Some(context), |w| {
        write_engine_error(w, error);
    })
}

#[cfg(not(test))]
pub fn panic(info: &PanicInfo<'_>) -> ! {
    begin_report();
    finish(FailureKind::Panic, None, |w| {
        w.object(|w| {
            w.field_str("message", &format!("{info}"));
            match info.location() {
                Some(location) => {
                    w.field_object("source", |w| {
                        w.field_str("file", location.file());
                        w.field_u64("line", u64::from(location.line()));
                        w.field_u64("column", u64::from(location.column()));
                    });
                }
                None => w.field_null("source"),
            }
        });
    })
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

fn finish(
    kind: FailureKind,
    context: Option<&GuestContext>,
    write_error: impl FnOnce(&mut JsonWriter),
) -> ! {
    let thread_info = ntdll::current_thread_info().ok();
    let mut w = JsonWriter::new();
    w.object(|w| {
        w.field_str("schema", "cross86.arm64ec.failure");
        w.field_u64("schema_version", u64::from(SCHEMA_VERSION));
        w.field_hex("status", u64::from(FAILURE_STATUS));
        w.field_object("kind", |w| {
            w.field_str("name", kind.name());
            w.field_hex("code", u64::from(kind as u32));
        });
        w.field_object("build", |w| {
            w.field_str("version", env!("CARGO_PKG_VERSION"));
            w.field_opt_str("fingerprint", backend_aarch64::BUILD_FINGERPRINT);
        });
        match thread_info {
            Some(thread) => {
                w.field_object("process", |w| {
                    w.field_hex("id", thread.process_id as u64);
                    w.field_hex("thread_id", thread.id as u64);
                });
            }
            None => w.field_null("process"),
        }
        match context {
            Some(ctx) => {
                w.field_object("guest", |w| write_guest_report(w, ctx));
            }
            None => w.field_null("guest"),
        }
        w.key("error");
        write_error(w);
    });
    let text = w.finish();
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

fn write_guest_report(w: &mut JsonWriter, context: &GuestContext) {
    let mapping = ntdll::query(context.guest.rip as usize).ok();
    let mut code_buf = [0_u8; 32];
    let code = memory::read_process_memory(context.guest.rip, &mut code_buf)
        .is_ok()
        .then(|| bytes(&code_buf));
    let exit = context.runtime.exit;
    let fault = context.runtime.fault;

    w.field_hex("rip", context.guest.rip);
    w.field_hex("rflags", context.reconstruct_rflags());
    w.field_object("gpr", |w| {
        for (name, value) in GPR_NAMES.iter().zip(context.guest.gpr) {
            w.field_hex(name, value);
        }
    });
    w.field_object("segments", |w| {
        w.field_hex("cs", u64::from(context.guest.cs));
        w.field_hex("ss", u64::from(context.guest.ss));
        w.field_hex("ds", u64::from(context.guest.ds));
        w.field_hex("es", u64::from(context.guest.es));
        w.field_hex("fs", u64::from(context.guest.fs));
        w.field_hex("gs", u64::from(context.guest.gs));
        w.field_hex("fs_base", context.guest.fs_base);
        w.field_hex("gs_base", context.guest.gs_base);
    });
    w.field_object("simd", |w| {
        w.field_hex("mxcsr", u64::from(context.guest.mxcsr));
        w.field_array("ymm", |w| {
            for index in 0..context.guest.xmm.len() {
                let encoded = bytes_pair(&context.guest.xmm[index], &context.ymm_hi_value(index));
                w.elem_str(&encoded);
            }
        });
    });
    w.field_object("x87", |w| {
        w.field_hex("status", u64::from(context.guest.fp_status));
        w.field_hex("control", u64::from(context.guest.fp_control));
        w.field_u64("top", u64::from(context.guest.x87_top));
        w.field_hex("tag_abridged", u64::from(context.guest.x87_tag_abridged));
        w.field_array("slots", |w| {
            for &slot in &context.guest.x87_stack {
                w.elem_hex(slot);
            }
        });
    });
    match mapping {
        Some(region) => {
            let base = region.allocation_base as usize as u64;
            w.field_object("mapping", |w| {
                w.field_hex("allocation_base", base);
                match context.guest.rip.checked_sub(base) {
                    Some(offset) => w.field_hex("offset", offset),
                    None => w.field_null("offset"),
                }
            });
        }
        None => w.field_null("mapping"),
    }
    w.field_opt_str("code", code.as_deref());
    w.field_object("runtime", |w| {
        w.field_object("exit", |w| {
            w.field_hex("tag", u64::from(exit.tag));
            w.field_hex("flags", u64::from(exit.flags));
            w.field_hex("rip", exit.rip);
            w.field_hex("arg0", exit.arg0);
            w.field_hex("arg1", exit.arg1);
        });
        w.field_object("fault", |w| {
            w.field_u64("generated", u64::from(fault.generated_exception));
            w.field_u64("trap", u64::from(fault.trap_number));
            w.field_u64("cause", u64::from(fault.cause));
            w.field_hex("error_code", u64::from(fault.error_code));
        });
    });
}

fn write_engine_error(w: &mut JsonWriter, error: &EngineError<BackendError>) {
    match error {
        EngineError::Backend(error) => write_backend_error(w, error),
        EngineError::InvalidBlockRange | EngineError::MissingSynchronousFault => {
            w.object(|w| w.field_str("message", &format!("{error}")));
        }
        EngineError::CodeHeapPublish(value) => {
            w.object(|w| {
                w.field_str("message", &format!("{error}"));
                w.field_str("publish_error", &format!("{value:?}"));
            });
        }
        EngineError::HostExitProtocolViolation { raw } => {
            w.object(|w| {
                w.field_str("message", &format!("{error}"));
                w.field_hex("host_exit_raw", *raw);
            });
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
            w.object(|w| {
                w.field_str("message", &format!("{error}"));
                w.field_hex("guest_start", *guest_start);
                w.field_hex("guest_end", *guest_end);
                w.field_hex("host_entry", *entry as u64);
                w.field_hex("context_rip", *context_rip);
                w.field_hex("host_exit_raw", *host_exit_raw);
                w.field_str("host_code", &bytes(&code[..usize::from(*code_len)]));
            });
        }
        EngineError::InvalidExitTag { raw } => {
            w.object(|w| {
                w.field_str("message", &format!("{error}"));
                w.field_hex("host_exit_tag", u64::from(*raw));
            });
        }
        EngineError::UntrackedCodeChange { guest_rip } => {
            w.object(|w| {
                w.field_str("message", &format!("{error}"));
                w.field_hex("changed_guest_rip", *guest_rip);
            });
        }
    }
}

fn write_backend_error(w: &mut JsonWriter, error: &BackendError) {
    let message = format!("{error}");
    w.object(|w| {
        w.field_str("message", &message);
        match error {
            BackendError::Frontend { rip, error } => {
                w.field_hex("rip", *rip);
                w.field_str("frontend_error", &format!("{error:?}"));
            }
            BackendError::ExecutableRange { rip, start, end } => {
                w.field_hex("rip", *rip);
                w.field_hex("executable_start", *start);
                w.field_hex("executable_end", *end);
            }
            BackendError::ReadCode { rip, bytes, error } => {
                w.field_hex("rip", *rip);
                w.field_u64("requested_bytes", *bytes as u64);
                w.field_str("frontend_error", &format!("{error:?}"));
            }
            BackendError::InstructionFetch {
                rip,
                fault_address,
                error,
            } => {
                w.field_hex("rip", *rip);
                w.field_hex("fault_address", *fault_address);
                w.field_str("frontend_error", &format!("{error:?}"));
            }
            BackendError::InvalidOpcode { rip } | BackendError::InstructionTooLong { rip } => {
                w.field_hex("rip", *rip);
            }
            BackendError::Decode { rip, error } => {
                w.field_hex("rip", *rip);
                w.field_str("decode_error", &format!("{error:?}"));
            }
            BackendError::EmptyBlock
            | BackendError::InvalidCodeVersion
            | BackendError::CodeTooLarge => {}
            BackendError::Lift {
                rip,
                error,
                code_start,
                code,
                code_len,
            } => {
                w.field_hex("rip", *rip);
                w.field_hex("error_rip", error.ip().unwrap_or(*rip));
                w.field_str("lift_error", &format!("{error:?}"));
                w.field_hex("code_start", *code_start);
                w.field_str("code", &bytes(&code[..usize::from(*code_len)]));
            }
            BackendError::AbiAssembly(error) => {
                w.field_str("assembly_error", &format!("{error:?}"));
            }
            BackendError::Codegen { rip, error } => {
                w.field_hex("rip", *rip);
                w.field_hex("codegen_kind", error.kind() as u64);
                w.field_str("codegen_error", &format!("{error:?}"));
                w.field_array("codegen_values", |w| {
                    for value in error.diagnostic() {
                        w.elem_hex(value);
                    }
                });
            }
            BackendError::ExitSite { word_offset } => {
                w.field_hex("word_offset", u64::from(*word_offset));
            }
            BackendError::StateLayout { offset } => {
                w.field_hex("state_offset", u64::from(*offset));
            }
        }
    });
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
