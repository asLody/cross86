//! Builds differential requests for Unity's IL2CPP internal-call key comparator.
//!
//! Source image:
//!   GameAssembly.dll
//!   SHA-256 20fcb0fab709acaa0b565019bc2676ab5ae9d8e27e08afeba7cd106684996f33
//!   RVA 0x1e2af0..0x1e2bb7

use std::fs::{self, File};
use std::path::PathBuf;

use crosscheck::generate::{TEST_MEM_BASE_X64, TEST_RSP_X64};
use crosscheck::state::{MemoryLayout, STACK_WINDOW_SIZE, TestRequest};
use iced_x86::{Decoder, DecoderError, DecoderOptions, Instruction};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use runtime::frontend::GuestMode;

const IMAGE_SHA256: &str = "20fcb0fab709acaa0b565019bc2676ab5ae9d8e27e08afeba7cd106684996f33";
const DEFAULT_CASES: usize = 512;
const DEFAULT_SEED: u64 = 0x4d69_5369_6465_4943;
const REGION_SIZE: usize = 0x400;
const RHS_OFFSET: usize = 0x200;
const SENTINEL_OFFSET: usize = 0;
const NODE_OFFSET: usize = 0x80;
const KEY_OFFSET: usize = 0x100;
const QUERY_OFFSET: usize = 0x180;

// Kept byte-exact so relative branches retain their original layout.
const COMPARATOR: &[u8] = &[
    0x48, 0x2b, 0xd1, 0x49, 0x83, 0xf8, 0x08, 0x72, 0x22, 0xf6, 0xc1, 0x07, 0x74, 0x14, 0x66, 0x90,
    0x8a, 0x01, 0x3a, 0x04, 0x11, 0x75, 0x2c, 0x48, 0xff, 0xc1, 0x49, 0xff, 0xc8, 0xf6, 0xc1, 0x07,
    0x75, 0xee, 0x4d, 0x8b, 0xc8, 0x49, 0xc1, 0xe9, 0x03, 0x75, 0x1f, 0x4d, 0x85, 0xc0, 0x74, 0x0f,
    0x8a, 0x01, 0x3a, 0x04, 0x11, 0x75, 0x0c, 0x48, 0xff, 0xc1, 0x49, 0xff, 0xc8, 0x75, 0xf1, 0x48,
    0x33, 0xc0, 0xc3, 0x1b, 0xc0, 0x83, 0xd8, 0xff, 0xc3, 0x90, 0x49, 0xc1, 0xe9, 0x02, 0x74, 0x37,
    0x48, 0x8b, 0x01, 0x48, 0x3b, 0x04, 0x11, 0x75, 0x5b, 0x48, 0x8b, 0x41, 0x08, 0x48, 0x3b, 0x44,
    0x11, 0x08, 0x75, 0x4c, 0x48, 0x8b, 0x41, 0x10, 0x48, 0x3b, 0x44, 0x11, 0x10, 0x75, 0x3d, 0x48,
    0x8b, 0x41, 0x18, 0x48, 0x3b, 0x44, 0x11, 0x18, 0x75, 0x2e, 0x48, 0x83, 0xc1, 0x20, 0x49, 0xff,
    0xc9, 0x75, 0xcd, 0x49, 0x83, 0xe0, 0x1f, 0x4d, 0x8b, 0xc8, 0x49, 0xc1, 0xe9, 0x03, 0x74, 0x9b,
    0x48, 0x8b, 0x01, 0x48, 0x3b, 0x04, 0x11, 0x75, 0x1b, 0x48, 0x83, 0xc1, 0x08, 0x49, 0xff, 0xc9,
    0x75, 0xee, 0x49, 0x83, 0xe0, 0x07, 0xeb, 0x83, 0x48, 0x83, 0xc1, 0x08, 0x48, 0x83, 0xc1, 0x08,
    0x48, 0x83, 0xc1, 0x08, 0x48, 0x8b, 0x0c, 0x0a, 0x48, 0x0f, 0xc8, 0x48, 0x0f, 0xc9, 0x48, 0x3b,
    0xc1, 0x1b, 0xc0, 0x83, 0xd8, 0xff, 0xc3,
];

// GameAssembly.dll RVA 0x180180e00..0x180180e5c. lookup_program relocates
// the CALL at +0x28 to the byte-exact comparator above.
const LOOKUP_LOOP: &[u8] = &[
    0x48, 0x8d, 0x4b, 0x20, 0x48, 0x8d, 0x55, 0xc0, 0x49, 0x83, 0xff, 0x10, 0x49, 0x0f, 0x43, 0xd4,
    0x48, 0x8b, 0x79, 0x10, 0x48, 0x83, 0x79, 0x18, 0x10, 0x72, 0x03, 0x48, 0x8b, 0x09, 0x4c, 0x8b,
    0xc7, 0x48, 0x3b, 0xf7, 0x4c, 0x0f, 0x42, 0xc6, 0xe8, 0xc3, 0x1c, 0x06, 0x00, 0x85, 0xc0, 0x75,
    0x12, 0x48, 0x3b, 0xfe, 0x73, 0x07, 0xb8, 0xff, 0xff, 0xff, 0xff, 0xeb, 0x06, 0x41, 0x8b, 0xc6,
    0x0f, 0x97, 0xc0, 0xc1, 0xe8, 0x1f, 0x84, 0xc0, 0x74, 0x06, 0x48, 0x8b, 0x5b, 0x10, 0xeb, 0x06,
    0x4c, 0x8b, 0xeb, 0x48, 0x8b, 0x1b, 0x44, 0x38, 0x73, 0x19, 0x74, 0xa4,
];

// GameAssembly.dll RVA 0x1e2c50..0x1e2ce0. This is the exact SSE memchr used
// to find '(' before the signature-free fallback lookup.
const SIGNATURE_SCAN: &[u8] = &[
    0x0f, 0xb6, 0xd2, 0x69, 0xd2, 0x01, 0x01, 0x01, 0x01, 0x66, 0x0f, 0x6e, 0xc2, 0x66, 0x0f, 0x70,
    0xc0, 0x00, 0x33, 0xc0, 0x49, 0x83, 0xf8, 0x20, 0x72, 0x5f, 0x8b, 0xc1, 0x83, 0xe0, 0x0f, 0x74,
    0x1f, 0x48, 0x83, 0xe8, 0x10, 0x4c, 0x03, 0xc0, 0x48, 0x2b, 0xc8, 0x0f, 0x1f, 0x44, 0x00, 0x00,
    0x3a, 0x14, 0x01, 0x74, 0x57, 0x48, 0xff, 0xc0, 0x75, 0xf6, 0x49, 0x83, 0xf8, 0x20, 0x72, 0x39,
    0x66, 0x0f, 0x6f, 0x09, 0x66, 0x0f, 0x74, 0xc8, 0x66, 0x48, 0x0f, 0xd7, 0xc1, 0x48, 0x0f, 0xbc,
    0xc0, 0x75, 0x39, 0x66, 0x0f, 0x6f, 0x49, 0x10, 0x48, 0x83, 0xc1, 0x10, 0x66, 0x0f, 0x74, 0xc8,
    0x66, 0x48, 0x0f, 0xd7, 0xc1, 0x48, 0x0f, 0xbc, 0xc0, 0x75, 0x21, 0x48, 0x83, 0xc1, 0x10, 0x49,
    0x83, 0xe8, 0x20, 0x49, 0x83, 0xf8, 0x20, 0x73, 0xc7, 0x4d, 0x85, 0xc0, 0x74, 0x0d, 0x3a, 0x11,
    0x74, 0x0a, 0x48, 0xff, 0xc1, 0x49, 0x83, 0xe8, 0x01, 0x75, 0xf3, 0xc3, 0x48, 0x03, 0xc1, 0xc3,
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let output = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/unity-icall-compare-requests"));
    let count = args
        .next()
        .and_then(|value| value.to_str()?.parse().ok())
        .unwrap_or(DEFAULT_CASES);
    let seed = args
        .next()
        .and_then(|value| value.to_str()?.parse().ok())
        .unwrap_or(DEFAULT_SEED);

    fs::create_dir_all(&output)?;
    let mut rng = StdRng::seed_from_u64(seed);
    for index in 0..count {
        let request = match index % 3 {
            0 => build_compare_request(&mut rng, index / 3),
            1 => build_lookup_request(&mut rng, index / 3),
            _ => build_signature_scan_request(&mut rng, index / 3),
        };
        let mut file = File::create(output.join(format!("{index:04}.request.bin")))?;
        request.write_to(&mut file)?;
    }
    fs::write(
        output.join("manifest.txt"),
        format!(
            "image_sha256={IMAGE_SHA256}\nsource_rva=0x1e2af0..0x1e2bb7\ncases={count}\nseed={seed}\n"
        ),
    )?;
    println!("wrote {count} requests to {}", output.display());
    Ok(())
}

fn request_with_code(rng: &mut StdRng, code: &[u8]) -> TestRequest {
    let mut request = TestRequest {
        guest_mode: GuestMode::X86_64,
        rflags: 0x202,
        mxcsr: 0x1f80,
        mem_base: TEST_MEM_BASE_X64,
        mem_len: REGION_SIZE as u32,
        mem_layout: MemoryLayout::ReadWrite,
        ..TestRequest::default()
    };
    for value in &mut request.gpr {
        *value = rng.next_u64();
    }
    request.gpr[4] = TEST_RSP_X64;
    request.code_len = code.len() as u16;
    request.code_bytes[..code.len()].copy_from_slice(code);
    mark_instruction_starts(&mut request);
    seed_return_stack(&mut request);
    request
}

fn build_compare_request(rng: &mut StdRng, index: usize) -> TestRequest {
    let mut request = request_with_code(rng, COMPARATOR);

    rng.fill_bytes(&mut request.mem_init[..REGION_SIZE]);
    let alignment = index & 7;
    let size = match index & 15 {
        0..=8 => index & 0x3f,
        _ => rng.random_range(0..=0x100),
    };
    let lhs = alignment;
    let rhs = RHS_OFFSET + alignment;
    request.mem_init.copy_within(lhs..lhs + size, rhs);

    if size != 0 && index % 4 != 0 {
        let position = match index % 3 {
            0 => 0,
            1 => size / 2,
            _ => size - 1,
        };
        request.mem_init[rhs + position] ^= 1 << (index & 7);
    }

    request.gpr[1] = TEST_MEM_BASE_X64 + lhs as u64;
    request.gpr[2] = TEST_MEM_BASE_X64 + rhs as u64;
    request.gpr[8] = size as u64;
    request
}

fn build_lookup_request(rng: &mut StdRng, index: usize) -> TestRequest {
    let mut request = request_with_code(rng, &lookup_program());
    rng.fill_bytes(&mut request.mem_init[..REGION_SIZE]);

    let key_len = rng.random_range(0_usize..=64);
    let query_len = match index & 7 {
        0 => key_len,
        1 => key_len.saturating_sub(1),
        2 => (key_len + 1).min(64),
        _ => rng.random_range(0..=64),
    };
    rng.fill_bytes(&mut request.mem_init[KEY_OFFSET..KEY_OFFSET + key_len]);
    let common = key_len.min(query_len);
    request
        .mem_init
        .copy_within(KEY_OFFSET..KEY_OFFSET + common, QUERY_OFFSET);
    if common != 0 && index % 3 != 0 {
        let position = if index % 3 == 1 { 0 } else { common - 1 };
        request.mem_init[QUERY_OFFSET + position] ^= 0x80;
    } else if query_len > common {
        rng.fill_bytes(&mut request.mem_init[QUERY_OFFSET + common..QUERY_OFFSET + query_len]);
    }

    let base = TEST_MEM_BASE_X64;
    let sentinel = base + SENTINEL_OFFSET as u64;
    let node = base + NODE_OFFSET as u64;
    let key = base + KEY_OFFSET as u64;
    let query = base + QUERY_OFFSET as u64;
    request.mem_init[SENTINEL_OFFSET + 0x19] = 1;
    write_u64(&mut request.mem_init, NODE_OFFSET, sentinel);
    write_u64(&mut request.mem_init, NODE_OFFSET + 0x10, sentinel);
    request.mem_init[NODE_OFFSET + 0x19] = 0;
    if key_len < 16 {
        request
            .mem_init
            .copy_within(KEY_OFFSET..KEY_OFFSET + key_len, NODE_OFFSET + 0x20);
        write_u64(&mut request.mem_init, NODE_OFFSET + 0x38, 15);
    } else {
        write_u64(&mut request.mem_init, NODE_OFFSET + 0x20, key);
        write_u64(&mut request.mem_init, NODE_OFFSET + 0x38, key_len as u64);
    }
    write_u64(&mut request.mem_init, NODE_OFFSET + 0x30, key_len as u64);

    request.gpr[3] = node;
    request.gpr[5] = TEST_RSP_X64;
    request.gpr[6] = query_len as u64;
    request.gpr[12] = query;
    request.gpr[13] = sentinel;
    request.gpr[14] = 0;
    request.gpr[15] = 16;
    request
}

fn build_signature_scan_request(rng: &mut StdRng, index: usize) -> TestRequest {
    let mut request = request_with_code(rng, SIGNATURE_SCAN);
    rng.fill_bytes(&mut request.mem_init[..REGION_SIZE]);
    let alignment = index & 15;
    let size = match index & 15 {
        0..=8 => index & 0x7f,
        _ => rng.random_range(0..=0x180),
    };
    let needle = match index % 5 {
        0 => None,
        1 if size != 0 => Some(0),
        2 if size != 0 => Some(size / 2),
        3 if size != 0 => Some(size - 1),
        _ if size != 0 => Some(rng.random_range(0..size)),
        _ => None,
    };
    for byte in &mut request.mem_init[alignment..alignment + size] {
        if *byte == b'(' {
            *byte = b')';
        }
    }
    if let Some(position) = needle {
        request.mem_init[alignment + position] = b'(';
    }
    request.gpr[1] = TEST_MEM_BASE_X64 + alignment as u64;
    request.gpr[2] = (request.gpr[2] & !0xff) | u64::from(b'(');
    request.gpr[8] = size as u64;
    request
}

fn lookup_program() -> Vec<u8> {
    let mut code = LOOKUP_LOOP.to_vec();
    let observer_offset = code.len();
    code.extend_from_slice(&[0x4c, 0x89, 0xe8, 0xc3]); // mov rax,r13; ret
    let comparator_offset = code.len();
    debug_assert_eq!(observer_offset, 0x5c);
    debug_assert_eq!(comparator_offset, 0x60);
    let displacement = comparator_offset as i32 - (0x28 + 5);
    code[0x29..0x2d].copy_from_slice(&displacement.to_le_bytes());
    code.extend_from_slice(COMPARATOR);
    code
}

fn write_u64(memory: &mut [u8], offset: usize, value: u64) {
    memory[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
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
    let end_rip = 0x5000_2000_0000_u64 + request.code_len as u64;
    for slot in request.stack_init.chunks_exact_mut(8) {
        slot.copy_from_slice(&end_rip.to_le_bytes());
    }
    debug_assert_eq!(request.stack_init.len(), STACK_WINDOW_SIZE);
}
