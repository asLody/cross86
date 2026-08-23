//! Builds deterministic crosscheck requests from SocialClubHelper's renderer IPC path.
//!
//! Source image:
//!   SocialClubHelper.exe
//!   SHA-256 e12f437786fe259aafb664754701aa61c554e46a368a1a4f2bc03ca3f6b58068
//!
//! The instruction prefixes below are copied byte-for-byte from the named RVAs.
//! Only the terminal branch observers are synthetic, so each request is
//! standalone and does not need Wine, CEF, or the original PE image.

use std::fs::{self, File};
use std::path::{Path, PathBuf};

use crosscheck::generate::TEST_RSP_X64;
use crosscheck::state::{MAX_CODE_LEN, STACK_WINDOW_SIZE, TestRequest};
use iced_x86::{Decoder, DecoderError, DecoderOptions, Instruction};
use runtime::frontend::GuestMode;

const IMAGE_SHA256: &str = "e12f437786fe259aafb664754701aa61c554e46a368a1a4f2bc03ca3f6b58068";
const TEST_DATA_BASE: u64 = TEST_RSP_X64 - STACK_WINDOW_SIZE as u64;

struct Case {
    name: &'static str,
    source_rva: &'static str,
    request: TestRequest,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output_dir = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/rockstar-ipc-path-requests"));
    fs::create_dir_all(&output_dir)?;

    let cases = build_cases();
    for case in &cases {
        let path = output_dir.join(format!("{}.request", case.name));
        let mut file = File::create(&path)?;
        case.request.write_to(&mut file)?;
        println!(
            "{} source={} bytes={} path={}",
            case.name,
            case.source_rva,
            case.request.code_len,
            path.display()
        );
    }
    write_manifest(&output_dir, &cases)?;
    Ok(())
}

fn build_cases() -> Vec<Case> {
    let mut cases = Vec::new();

    // 0x451c0..0x451e7: compute a 40-byte vector element count using signed
    // IMUL by 0x6666...6667, then branch on the ADD-produced ZF.
    const VECTOR_COUNT: &[u8] = &[
        0x4d, 0x8b, 0x0f, // mov r9,[r15]
        0x49, 0x8b, 0xc6, // mov rax,r14
        0x49, 0x8b, 0x4f, 0x08, // mov rcx,[r15+8]
        0x44, 0x8b, 0xe3, // mov r12d,ebx
        0x49, 0x2b, 0xc9, // sub rcx,r9
        0x48, 0xf7, 0xe9, // imul rcx
        0x48, 0xc1, 0xfa, 0x04, // sar rdx,4
        0x48, 0x8b, 0xc2, // mov rax,rdx
        0x48, 0xc1, 0xe8, 0x3f, // shr rax,63
        0x48, 0x03, 0xd0, // add rdx,rax
        0x0f, 0x84, 0x08, 0x00, 0x00, 0x00, // je zero
        0x41, 0xbd, 0x01, 0x00, 0x00, 0x00, // mov r13d,1
        0xeb, 0x06, // jmp done
        0x41, 0xbd, 0x02, 0x00, 0x00, 0x00, // zero: mov r13d,2
        0x90, // done: nop
    ];
    for (name, start, end) in [
        ("vector_count_zero", 0x1000_u64, 0x1000_u64),
        ("vector_count_truncates_39", 0x1000, 0x1027),
        ("vector_count_one", 0x1000, 0x1028),
        ("vector_count_negative_one", 0x1028, 0x1000),
        ("vector_count_large", 0x1000, 0x1000 + 40 * 0x12345),
    ] {
        let mut request = base_request(VECTOR_COUNT);
        request.gpr[3] = 0xffff_ffff_89ab_cdef; // RBX; MOV r12d must zero-extend.
        request.gpr[14] = 0x6666_6666_6666_6667; // R14
        request.gpr[15] = TEST_DATA_BASE; // R15
        write_stack_u64(&mut request, 0, start);
        write_stack_u64(&mut request, 8, end);
        cases.push(Case {
            name,
            source_rva: "0x451c0..0x451e7",
            request,
        });
    }

    // 0x46a20..0x46a30: select the IPC payload pointer and publish the
    // renderer id through a 32-bit write.
    const MESSAGE_SELECT: &[u8] = &[
        0x48, 0x85, 0xf6, // test rsi,rsi
        0x74, 0x05, // je null
        0x4c, 0x8b, 0x0e, // mov r9,[rsi]
        0xeb, 0x03, // jmp selected
        0x4c, 0x8b, 0xcb, // null: mov r9,rbx
        0x45, 0x8b, 0xc7, // selected: mov r8d,r15d
        0x90,
    ];
    let mut request = base_request(MESSAGE_SELECT);
    request.gpr[3] = 0x1111_2222_3333_4444;
    request.gpr[6] = TEST_DATA_BASE;
    request.gpr[15] = 0xaaaa_bbbb_0000_03fc;
    write_stack_u64(&mut request, 0, 0x0000_03a4_00a4_6500);
    cases.push(Case {
        name: "message_select_payload",
        source_rva: "0x46a20..0x46a30",
        request,
    });
    let mut request = base_request(MESSAGE_SELECT);
    request.gpr[3] = 0x1111_2222_3333_4444;
    request.gpr[6] = 0;
    request.gpr[15] = 0xaaaa_bbbb_0000_03fc;
    cases.push(Case {
        name: "message_select_null",
        source_rva: "0x46a20..0x46a30",
        request,
    });

    // 0x47271..0x47288: gate the renderer IPC thread on object presence and
    // its byte flag at +0x58.
    const IPC_THREAD_GATE: &[u8] = &[
        0x48, 0x8b, 0x79, 0x68, // mov rdi,[rcx+68h]
        0x48, 0x85, 0xff, // test rdi,rdi
        0x0f, 0x84, 0x12, 0x00, 0x00, 0x00, // je blocked
        0x40, 0x38, 0x77, 0x58, // cmp [rdi+58h],sil
        0x0f, 0x84, 0x08, 0x00, 0x00, 0x00, // je blocked
        0x41, 0xbd, 0x01, 0x00, 0x00, 0x00, // mov r13d,1
        0xeb, 0x06, // jmp done
        0x41, 0xbd, 0x02, 0x00, 0x00, 0x00, // blocked: mov r13d,2
        0x90,
    ];
    for (name, object, flag) in [
        ("ipc_gate_null", 0_u64, 0_u8),
        ("ipc_gate_disabled", TEST_DATA_BASE + 0x100, 0),
        ("ipc_gate_enabled", TEST_DATA_BASE + 0x100, 1),
    ] {
        let mut request = base_request(IPC_THREAD_GATE);
        request.gpr[1] = TEST_DATA_BASE; // RCX
        request.gpr[6] = 0; // RSI/SIL
        write_stack_u64(&mut request, 0x68, object);
        request.stack_init[0x158] = flag;
        cases.push(Case {
            name,
            source_rva: "0x47271..0x47288",
            request,
        });
    }

    // Repeated object-adjustment sequence at 0x45174 and 0x46ace. It combines
    // MOVSXD with pointer arithmetic before loading a virtual-dispatch slot.
    const OBJECT_ADJUST: &[u8] = &[
        0x48, 0x8b, 0x42, 0x08, // mov rax,[rdx+8]
        0x48, 0x83, 0xc2, 0x08, // add rdx,8
        0x48, 0x63, 0x48, 0x04, // movsxd rcx,dword [rax+4]
        0x48, 0x03, 0xca, // add rcx,rdx
        0x48, 0x8b, 0x01, // mov rax,[rcx]
        0x90,
    ];
    for (name, adjustment, target_offset, value) in [
        (
            "object_adjust_positive",
            0x20_i32,
            0x128_usize,
            0x1122_3344_5566_7788,
        ),
        (
            "object_adjust_negative",
            -0x20_i32,
            0x0e8_usize,
            0x8877_6655_4433_2211,
        ),
    ] {
        let mut request = base_request(OBJECT_ADJUST);
        request.gpr[2] = TEST_DATA_BASE + 0x100; // RDX
        write_stack_u64(&mut request, 0x108, TEST_DATA_BASE + 0x200);
        request.stack_init[0x204..0x208].copy_from_slice(&adjustment.to_le_bytes());
        write_stack_u64(&mut request, target_offset, value);
        cases.push(Case {
            name,
            source_rva: "0x45174..0x45189 / 0x46ace..0x46ae3",
            request,
        });
    }

    // 0x45198..0x451a1: exact byte-test and r32 AND used by the context path.
    // The high half of RSI makes zero-extension observable when the AND runs.
    const CONTEXT_FLAG_MASK: &[u8] = &[
        0x40, 0xf6, 0xc6, 0x08, // test sil,8
        0x74, 0x0b, // je clear
        0x83, 0xe6, 0xf7, // and esi,-9
        0x41, 0xbd, 0x01, 0x00, 0x00, 0x00, // mov r13d,1
        0xeb, 0x06, // jmp done
        0x41, 0xbd, 0x02, 0x00, 0x00, 0x00, // clear: mov r13d,2
        0x90,
    ];
    for (name, rsi) in [
        ("context_flag_set", 0xffff_ffff_1234_5678_u64),
        ("context_flag_clear", 0xffff_ffff_1234_5670_u64),
    ] {
        let mut request = base_request(CONTEXT_FLAG_MASK);
        request.gpr[6] = rsi;
        cases.push(Case {
            name,
            source_rva: "0x45198..0x451a1",
            request,
        });
    }

    cases
}

fn base_request(code: &[u8]) -> TestRequest {
    assert!(code.len() <= MAX_CODE_LEN);
    let mut request = TestRequest {
        guest_mode: GuestMode::X86_64,
        rflags: 0x202,
        mxcsr: 0x1f80,
        ..TestRequest::default()
    };
    request.gpr[4] = TEST_RSP_X64;
    request.code_len = code.len() as u16;
    request.code_bytes[..code.len()].copy_from_slice(code);
    mark_instruction_starts(&mut request);
    seed_return_stack(&mut request);
    request
}

fn mark_instruction_starts(request: &mut TestRequest) {
    let code = &request.code_bytes[..request.code_len as usize];
    let mut decoder = Decoder::with_ip(64, code, 0, DecoderOptions::AMD);
    while decoder.can_decode() {
        let offset = decoder.position();
        let mut instruction = Instruction::default();
        decoder.decode_out(&mut instruction);
        assert_eq!(decoder.last_error(), DecoderError::None);
        request.instruction_starts[offset] = 1;
    }
}

fn seed_return_stack(request: &mut TestRequest) {
    request.stack_init = [0; STACK_WINDOW_SIZE];
    let end_rip = 0x5000_2000_0000_u64 + request.code_len as u64;
    for slot in request.stack_init.chunks_exact_mut(8) {
        slot.copy_from_slice(&end_rip.to_le_bytes());
    }
}

fn write_stack_u64(request: &mut TestRequest, offset: usize, value: u64) {
    request.stack_init[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn write_manifest(output_dir: &Path, cases: &[Case]) -> std::io::Result<()> {
    let mut text = format!("image_sha256={IMAGE_SHA256}\nformat=current\n");
    for case in cases {
        text.push_str(&format!(
            "{} source={} code_len={}\n",
            case.name, case.source_rva, case.request.code_len
        ));
    }
    fs::write(output_dir.join("manifest.txt"), text)
}
