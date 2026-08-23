//! Minimal reproducer for linked call-target flag handoff.

use std::io::{self, Write};
use std::path::PathBuf;

use clap::Parser;
use crosscheck::cross86_runner::{Cross86ExecutionMode, Cross86Runner, Cross86RunnerOptions};
use crosscheck::generate::{TEST_MEM_BASE_X64, TEST_RSP_X64};
use crosscheck::state::{GPR_COUNT, MAX_CODE_LEN, MemoryLayout, STACK_WINDOW_SIZE, TestRequest};
use runtime::code::BlockBudget;
use runtime::frontend::GuestMode;

const OBSERVE_OFFSET: usize = 0x80;

#[derive(Parser)]
#[command(
    name = "entry-prefix-repro",
    about = "Minimal linked call-target flag handoff reproducer"
)]
struct Cli {
    /// Write the generated request to this path.
    #[arg(long)]
    write_request: Option<PathBuf>,

    /// Pause before the cold run so a debugger can attach.
    #[arg(long)]
    pause_before_cold: bool,

    /// Pause before the warm run so a debugger can attach.
    #[arg(long)]
    pause_before_warm: bool,

    /// Run only the cold execution.
    #[arg(long)]
    cold_only: bool,

    /// Run only the warm/cache-hit execution.
    #[arg(long)]
    warm_only: bool,
}

fn main() {
    let cli = Cli::parse();
    crosscheck::host::refuse_unsupported_host();
    let request = build_request();
    if let Some(path) = cli.write_request.as_ref() {
        let mut file = std::fs::File::create(path).expect("create request");
        request.write_to(&mut file).expect("write request");
    }

    println!("pid={}", std::process::id());
    println!(
        "code={}",
        hex_bytes(&request.code_bytes[..request.code_len as usize])
    );

    let runner = Cross86Runner::new_with_options(
        GuestMode::X86_64,
        Cross86RunnerOptions {
            block_budget: BlockBudget {
                instruction_limit: 2048,
                block_limit: 2048,
            },
            block_link_enabled: true,
            ..Cross86RunnerOptions::default()
        },
    )
    .expect("runner");

    if !cli.warm_only {
        if cli.pause_before_cold {
            wait_for_enter("paused before cold run");
        }
        let cold = runner
            .run_with_mode_and_cache_invalidation(&request, Cross86ExecutionMode::Normal, true)
            .expect("cold run");
        println!(
            "cold observer[0]={:#04x} rax={:#018x} rflags={:#018x} rip={:#x}",
            cold.mem_out[OBSERVE_OFFSET], cold.gpr[0], cold.rflags, cold.final_rip
        );
    }

    if !cli.cold_only {
        if cli.pause_before_warm {
            wait_for_enter("paused before warm run");
        }
        let warm = runner
            .run_with_mode_and_cache_invalidation(&request, Cross86ExecutionMode::Normal, false)
            .expect("warm run");
        println!(
            "warm observer[0]={:#04x} rax={:#018x} rflags={:#018x} rip={:#x}",
            warm.mem_out[OBSERVE_OFFSET], warm.gpr[0], warm.rflags, warm.final_rip
        );
    }
}

fn wait_for_enter(message: &str) {
    eprintln!("{message}; press Enter to continue");
    let _ = io::stderr().flush();
    let mut line = String::new();
    let _ = io::stdin().read_line(&mut line);
}

fn build_request() -> TestRequest {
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
    request.gpr[4] = TEST_RSP_X64;
    request.gpr[6] = TEST_MEM_BASE_X64 + OBSERVE_OFFSET as u64;
    request.gpr[7] = TEST_MEM_BASE_X64 + 0x180;
    request.gpr[8] = TEST_MEM_BASE_X64 + 0x280;
    for (idx, byte) in request
        .mem_init
        .iter_mut()
        .take(request.mem_len as usize)
        .enumerate()
    {
        *byte = (idx as u8).wrapping_mul(17).wrapping_add(0x33);
    }

    let mut program = Program::default();
    program.push(&[0x48, 0x31, 0xC0]); // xor rax, rax
    program.push(&[0x48, 0x83, 0xE8, 0x01]); // sub rax, 1
    program.mark();
    program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call callee
    let call_rel = program.pos() - 4;
    program.push(&[0xEB, 0x00]); // jmp done
    let done_rel = program.pos() - 1;
    let callee = program.pos();
    program.push(&[0x0F, 0x9A, 0xC0]); // setp al
    program.push(&[0x48, 0x31, 0xC9]); // xor rcx, rcx
    program.push(&[0x9F]); // lahf
    program.push(&[0x0F, 0x90, 0xC1]); // seto cl
    program.push(&[0x0F, 0x92, 0xC2]); // setb dl
    program.push(&[0x48, 0x89, 0x06]); // mov [rsi], rax
    program.push(&[0x88, 0x4E, 0x08]); // mov [rsi+8], cl
    program.push(&[0x88, 0x56, 0x09]); // mov [rsi+9], dl
    program.push(&[0xC3]); // ret
    let done = program.pos();
    program.push(&[0x48, 0x31, 0xC9]); // xor rcx, rcx
    program.patch_i32(call_rel, callee);
    program.patch_i8(done_rel, done);
    program.push(&[0x90]);

    assert!(program.bytes.len() <= MAX_CODE_LEN);
    request.code_len = program.bytes.len() as u16;
    request.code_bytes[..program.bytes.len()].copy_from_slice(&program.bytes);
    for start in program.starts {
        request.instruction_starts[start] = 1;
    }
    seed_return_stack(&mut request, program.bytes.len());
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
    let return_rip = 0x5000_2000_0000_u64 + code_len as u64;
    for chunk in request.stack_init.chunks_exact_mut(8) {
        chunk.copy_from_slice(&return_rip.to_le_bytes());
    }
}

fn hex_bytes(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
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
