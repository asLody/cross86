//! Structured published-entry prefix checks.
//!
//! These cases stress the flag state handoff around internal entry labels.  The
//! interesting shape is:
//!
//! producer -> transfer -> entry prefix -> full flag overwrite -> observer
//!
//! A prefix that preserves arithmetic flags should not by itself force the old
//! flag image live if a following instruction overwrites all arithmetic flags
//! before a normal consumer.  The same candidate is also tested in a direct
//! observer shape to catch instructions that actually read or modify flags.

use runtime::frontend::GuestMode;

use crate::generate::{TEST_MEM_BASE_X64, TEST_RSP_X64};
use crate::state::{GPR_COUNT, MAX_CODE_LEN, MemoryLayout, STACK_WINDOW_SIZE, TestRequest};

pub const ENTRY_PREFIX_GUEST_RIP_X64: u64 = 0x5000_2000_0000;
const RAX: usize = 0;
const RSP: usize = 4;
const RSI: usize = 6;
const RDI: usize = 7;
const R8: usize = 8;
const R12: usize = 12;
const R13: usize = 13;
const R15: usize = 15;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum PrefixExpectation {
    Neutral,
    ObservesFlags,
    WritesFlags,
    ControlFlow,
}

impl PrefixExpectation {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Neutral => "neutral",
            Self::ObservesFlags => "observes-flags",
            Self::WritesFlags => "writes-flags",
            Self::ControlFlow => "control-flow",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum PrefixTopology {
    DirectObserve,
    OverwriteBeforeObserve,
    LinkedCallTarget,
    LinkedJumpTarget,
}

impl PrefixTopology {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DirectObserve => "direct-observe",
            Self::OverwriteBeforeObserve => "overwrite-observe",
            Self::LinkedCallTarget => "call-target",
            Self::LinkedJumpTarget => "jump-target",
        }
    }
}

#[derive(Clone, Debug)]
pub struct EntryPrefixCase {
    pub name: String,
    pub prefix: PrefixTemplate,
    pub topology: PrefixTopology,
    pub secondary_offset: Option<usize>,
    pub request: TestRequest,
}

#[derive(Clone, Copy, Debug)]
pub struct PrefixTemplate {
    pub name: &'static str,
    pub bytes: &'static [u8],
    pub expectation: PrefixExpectation,
    pub keeps_return_stack: bool,
}

#[derive(Default)]
struct Program {
    bytes: Vec<u8>,
    starts: Vec<usize>,
}

impl Program {
    fn mark(&mut self) {
        self.starts.push(self.bytes.len());
    }

    fn push(&mut self, bytes: &[u8]) {
        self.mark();
        self.bytes.extend_from_slice(bytes);
    }

    fn pos(&self) -> usize {
        self.bytes.len()
    }

    fn patch_i8(&mut self, offset: usize, target: usize) {
        let next = offset + 1;
        let rel = target as isize - next as isize;
        assert!((-128..=127).contains(&rel), "short branch out of range");
        self.bytes[offset] = rel as i8 as u8;
    }

    fn patch_i32(&mut self, offset: usize, target: usize) {
        let next = offset + 4;
        let rel = target as isize - next as isize;
        self.bytes[offset..offset + 4].copy_from_slice(&(rel as i32).to_le_bytes());
    }
}

#[must_use]
pub fn generate_entry_prefix_cases() -> Vec<EntryPrefixCase> {
    let mut cases = Vec::new();
    for &prefix in prefix_templates() {
        for topology in [
            PrefixTopology::DirectObserve,
            PrefixTopology::OverwriteBeforeObserve,
            PrefixTopology::LinkedCallTarget,
            PrefixTopology::LinkedJumpTarget,
        ] {
            if let Some(case) = build_case(prefix, topology) {
                cases.push(case);
            }
        }
    }
    cases.push(build_cf_entry_read_case());
    cases
}

#[must_use]
pub fn prefix_templates() -> &'static [PrefixTemplate] {
    &[
        PrefixTemplate {
            name: "nop",
            bytes: &[0x90],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "nop-rm16-reg",
            bytes: &[0x66, 0x0F, 0x1F, 0xC3],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "mov-rbx-rax",
            bytes: &[0x48, 0x89, 0xC3],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "mov-mem-rax",
            bytes: &[0x48, 0x89, 0x07],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "mov-rax-mem",
            bytes: &[0x48, 0x8B, 0x07],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "lea-rbx-rdi",
            bytes: &[0x48, 0x8D, 0x5F, 0x08],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "push-rbp",
            bytes: &[0x55],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: false,
        },
        PrefixTemplate {
            name: "pop-rbx",
            bytes: &[0x5B],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: false,
        },
        PrefixTemplate {
            name: "xchg-rax-rbx",
            bytes: &[0x48, 0x93],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "movsb",
            bytes: &[0xA4],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "stosb",
            bytes: &[0xAA],
            expectation: PrefixExpectation::Neutral,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "lahf",
            bytes: &[0x9F],
            expectation: PrefixExpectation::ObservesFlags,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "pushfq",
            bytes: &[0x9C],
            expectation: PrefixExpectation::ObservesFlags,
            keeps_return_stack: false,
        },
        PrefixTemplate {
            name: "setp-al",
            bytes: &[0x0F, 0x9A, 0xC0],
            expectation: PrefixExpectation::ObservesFlags,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "cmova-rbx-rax",
            bytes: &[0x48, 0x0F, 0x47, 0xD8],
            expectation: PrefixExpectation::ObservesFlags,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "clc",
            bytes: &[0xF8],
            expectation: PrefixExpectation::WritesFlags,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "stc",
            bytes: &[0xF9],
            expectation: PrefixExpectation::WritesFlags,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "cmc",
            bytes: &[0xF5],
            expectation: PrefixExpectation::WritesFlags,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "inc-rax",
            bytes: &[0x48, 0xFF, 0xC0],
            expectation: PrefixExpectation::WritesFlags,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "cmp-rax-1",
            bytes: &[0x48, 0x83, 0xF8, 0x01],
            expectation: PrefixExpectation::WritesFlags,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "test-rax-rax",
            bytes: &[0x48, 0x85, 0xC0],
            expectation: PrefixExpectation::WritesFlags,
            keeps_return_stack: true,
        },
        PrefixTemplate {
            name: "jmp-rax",
            bytes: &[0xFF, 0xE0],
            expectation: PrefixExpectation::ControlFlow,
            keeps_return_stack: true,
        },
    ]
}

fn build_case(prefix: PrefixTemplate, topology: PrefixTopology) -> Option<EntryPrefixCase> {
    if prefix.expectation == PrefixExpectation::ControlFlow
        && topology != PrefixTopology::DirectObserve
    {
        return None;
    }
    if topology == PrefixTopology::LinkedCallTarget && !prefix.keeps_return_stack {
        return None;
    }

    let mut program = Program::default();
    if prefix.expectation == PrefixExpectation::ControlFlow {
        emit_old_flag_producer_for_indirect_target(&mut program);
    } else {
        emit_old_flag_producer(&mut program);
    }
    let mut secondary_offset = None;
    let mut dynamic_target_offset = None;
    match topology {
        PrefixTopology::DirectObserve => {
            emit_prefix(&mut program, prefix);
            if prefix.expectation == PrefixExpectation::ControlFlow {
                dynamic_target_offset = Some(program.pos());
            }
            emit_flag_observer(&mut program);
        }
        PrefixTopology::OverwriteBeforeObserve => {
            emit_transfer_to_next(&mut program);
            emit_prefix(&mut program, prefix);
            emit_full_flag_overwrite(&mut program);
            emit_flag_observer(&mut program);
        }
        PrefixTopology::LinkedJumpTarget => {
            program.mark();
            program.bytes.extend_from_slice(&[0xEB, 0x00]);
            let rel = program.pos() - 1;
            let target = program.pos();
            secondary_offset = Some(target);
            program.patch_i8(rel, target);
            emit_prefix(&mut program, prefix);
            emit_full_flag_overwrite(&mut program);
            emit_flag_observer(&mut program);
        }
        PrefixTopology::LinkedCallTarget => {
            program.mark();
            program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
            let rel = program.pos() - 4;
            program.push(&[0xEB, 0x00]);
            let done_rel = program.pos() - 1;
            let callee = program.pos();
            secondary_offset = Some(callee);
            emit_prefix(&mut program, prefix);
            emit_full_flag_overwrite(&mut program);
            emit_flag_observer(&mut program);
            program.push(&[0xC3]);
            let done = program.pos();
            emit_full_flag_overwrite(&mut program);
            program.patch_i32(rel, callee);
            program.patch_i8(done_rel, done);
        }
    }
    program.push(&[0x90]);

    if program.bytes.len() > MAX_CODE_LEN {
        return None;
    }

    let mut request = base_request();
    request.code_len = program.bytes.len() as u16;
    request.code_bytes[..program.bytes.len()].copy_from_slice(&program.bytes);
    for start in program.starts {
        request.instruction_starts[start] = 1;
    }
    seed_return_stack(&mut request, program.bytes.len());
    if let Some(offset) = dynamic_target_offset {
        request.gpr[RAX] = ENTRY_PREFIX_GUEST_RIP_X64 + offset as u64;
    }

    Some(EntryPrefixCase {
        name: format!(
            "{}/{}/{}",
            topology.label(),
            prefix.expectation.label(),
            prefix.name
        ),
        prefix,
        topology,
        secondary_offset,
        request,
    })
}

fn build_cf_entry_read_case() -> EntryPrefixCase {
    const ADC_RBX_0: &[u8] = &[0x48, 0x83, 0xD3, 0x00];
    let prefix = PrefixTemplate {
        name: "adc-rbx-0",
        bytes: ADC_RBX_0,
        expectation: PrefixExpectation::ObservesFlags,
        keeps_return_stack: true,
    };

    let mut program = Program::default();
    program.push(&[0x48, 0xC7, 0xC3, 0, 0, 0, 0]); // mov rbx, 0
    emit_old_flag_producer(&mut program);
    program.mark();
    program.bytes.extend_from_slice(&[0xEB, 0x00]); // jmp target
    let rel = program.pos() - 1;
    let secondary_offset = program.pos();
    program.patch_i8(rel, secondary_offset);
    emit_prefix(&mut program, prefix);
    emit_full_flag_overwrite(&mut program);
    emit_rbx_observer(&mut program);
    program.push(&[0x90]);

    let mut request = base_request();
    request.code_len = program.bytes.len() as u16;
    request.code_bytes[..program.bytes.len()].copy_from_slice(&program.bytes);
    for start in program.starts {
        request.instruction_starts[start] = 1;
    }
    seed_return_stack(&mut request, program.bytes.len());

    EntryPrefixCase {
        name: format!(
            "{}/{}/{}",
            PrefixTopology::LinkedJumpTarget.label(),
            prefix.expectation.label(),
            prefix.name
        ),
        prefix,
        topology: PrefixTopology::LinkedJumpTarget,
        secondary_offset: Some(secondary_offset),
        request,
    }
}

fn base_request() -> TestRequest {
    let mut request = TestRequest {
        guest_mode: GuestMode::X86_64,
        rflags: 0x203,
        mxcsr: 0x1f80,
        mem_base: TEST_MEM_BASE_X64,
        mem_len: 0x1000,
        mem_layout: MemoryLayout::ReadWrite,
        ..TestRequest::default()
    };
    seed_gprs(&mut request);
    request.gpr[RSP] = TEST_RSP_X64;
    request.gpr[RSI] = TEST_MEM_BASE_X64 + 0x80;
    request.gpr[RDI] = TEST_MEM_BASE_X64 + 0x180;
    request.gpr[R8] = TEST_MEM_BASE_X64 + 0x280;
    request.gpr[R12] = 0x0102_0304_0506_0708;
    request.gpr[R13] = 0x1122_3344_5566_7788;
    request.gpr[R15] = TEST_MEM_BASE_X64 + 0x80;

    for (idx, byte) in request
        .mem_init
        .iter_mut()
        .take(request.mem_len as usize)
        .enumerate()
    {
        *byte = (idx as u8).wrapping_mul(17).wrapping_add(0x33);
    }
    request
}

fn seed_gprs(request: &mut TestRequest) {
    const BASE: u64 = 0x517c_c1b7_2722_0a95;
    for index in 0..GPR_COUNT {
        request.gpr[index] = BASE
            .wrapping_mul(index as u64 + 3)
            .rotate_left((index as u32 * 11) & 63)
            ^ (0x2030_4050_6070_8090u64.wrapping_add(index as u64 * 0x0101_0101_0101_0101));
    }
}

fn seed_return_stack(request: &mut TestRequest, code_len: usize) {
    request.stack_init = [0; STACK_WINDOW_SIZE];
    let return_rip = ENTRY_PREFIX_GUEST_RIP_X64 + code_len as u64;
    for chunk in request.stack_init.chunks_exact_mut(8) {
        chunk.copy_from_slice(&return_rip.to_le_bytes());
    }
}

fn emit_old_flag_producer(program: &mut Program) {
    program.push(&[0x48, 0x31, 0xC0]); // xor rax, rax
    program.push(&[0x48, 0x83, 0xE8, 0x01]); // sub rax, 1
}

fn emit_old_flag_producer_for_indirect_target(program: &mut Program) {
    program.push(&[0x4D, 0x31, 0xF6]); // xor r14, r14
    program.push(&[0x49, 0x83, 0xEE, 0x01]); // sub r14, 1
}

fn emit_transfer_to_next(program: &mut Program) {
    program.mark();
    program.bytes.extend_from_slice(&[0xEB, 0x00]);
    let rel = program.pos() - 1;
    let target = program.pos();
    program.patch_i8(rel, target);
}

fn emit_prefix(program: &mut Program, prefix: PrefixTemplate) {
    program.push(prefix.bytes);
}

fn emit_full_flag_overwrite(program: &mut Program) {
    program.push(&[0x48, 0x31, 0xC9]); // xor rcx, rcx
}

fn emit_flag_observer(program: &mut Program) {
    program.push(&[0x9F]); // lahf -> AH
    program.push(&[0x0F, 0x90, 0xC1]); // seto cl
    program.push(&[0x0F, 0x92, 0xC2]); // setb dl
    program.push(&[0x49, 0x89, 0x07]); // mov [r15], rax
    program.push(&[0x41, 0x88, 0x4F, 0x08]); // mov [r15+8], cl
    program.push(&[0x41, 0x88, 0x57, 0x09]); // mov [r15+9], dl
}

fn emit_rbx_observer(program: &mut Program) {
    program.push(&[0x49, 0x89, 0x1F]); // mov [r15], rbx
}
