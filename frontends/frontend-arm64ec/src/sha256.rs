use core::sync::atomic::{AtomicBool, Ordering};

const BLOCK_LEN: usize = 64;

const H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

#[repr(align(16))]
struct AlignedK([u32; 64]);

static K: AlignedK = AlignedK([
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5,
    0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3,
    0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc,
    0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13,
    0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3,
    0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5,
    0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208,
    0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
]);

static HAS_HARDWARE_SHA2: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_hardware_sha2(enabled: bool) {
    HAS_HARDWARE_SHA2.store(enabled, Ordering::Relaxed);
}

pub(crate) struct Sha256 {
    state: [u32; 8],
    buffer: [u8; BLOCK_LEN],
    buffer_len: usize,
    total_bytes: u64,
    use_hw: bool,
}

impl Sha256 {
    pub(crate) fn new() -> Self {
        Self {
            state: H0,
            buffer: [0; BLOCK_LEN],
            buffer_len: 0,
            total_bytes: 0,
            use_hw: HAS_HARDWARE_SHA2.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn update(&mut self, mut input: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(input.len() as u64);
        if self.buffer_len != 0 {
            let need = BLOCK_LEN - self.buffer_len;
            if input.len() < need {
                self.buffer[self.buffer_len..self.buffer_len + input.len()].copy_from_slice(input);
                self.buffer_len += input.len();
                return;
            }
            self.buffer[self.buffer_len..BLOCK_LEN].copy_from_slice(&input[..need]);
            let block = self.buffer;
            self.compress_blocks(block.as_ptr(), 1);
            self.buffer_len = 0;
            input = &input[need..];
        }
        let full_blocks = input.len() / BLOCK_LEN;
        if full_blocks != 0 {
            self.compress_blocks(input.as_ptr(), full_blocks);
            input = &input[full_blocks * BLOCK_LEN..];
        }
        if !input.is_empty() {
            self.buffer[..input.len()].copy_from_slice(input);
            self.buffer_len = input.len();
        }
    }

    pub(crate) fn finalize(mut self) -> [u8; 32] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;
        if self.buffer_len > 56 {
            self.buffer[self.buffer_len..BLOCK_LEN].fill(0);
            let block = self.buffer;
            self.compress_blocks(block.as_ptr(), 1);
            self.buffer_len = 0;
        }
        self.buffer[self.buffer_len..56].fill(0);
        self.buffer[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buffer;
        self.compress_blocks(block.as_ptr(), 1);
        let mut digest = [0_u8; 32];
        for (index, word) in self.state.iter().enumerate() {
            digest[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        digest
    }

    fn compress_blocks(&mut self, data: *const u8, blocks: usize) {
        #[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
        if self.use_hw {
            unsafe {
                compress_blocks_hw(&mut self.state, data, blocks);
            }
            return;
        }
        for block_index in 0..blocks {
            let block = unsafe {
                core::slice::from_raw_parts(data.add(block_index * BLOCK_LEN), BLOCK_LEN)
            };
            compress_block_scalar(&mut self.state, block);
        }
    }
}

fn compress_block_scalar(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0_u32; 64];
    for i in 0..16 {
        let o = i * 4;
        w[i] = u32::from_be_bytes([block[o], block[o + 1], block[o + 2], block[o + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K.0[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(any(target_arch = "aarch64", target_arch = "arm64ec"))]
#[target_feature(enable = "sha2")]
unsafe fn compress_blocks_hw(state: &mut [u32; 8], data: *const u8, blocks: usize) {
    if blocks == 0 {
        return;
    }
    unsafe {
        core::arch::asm!(
            "ld1 {{v0.4s, v1.4s}}, [{state}]",
            "2:",
            "mov v2.16b, v0.16b",
            "mov v3.16b, v1.16b",
            "ld1 {{v4.16b, v5.16b, v6.16b, v7.16b}}, [{data}], #64",
            "rev32 v4.16b, v4.16b",
            "rev32 v5.16b, v5.16b",
            "rev32 v6.16b, v6.16b",
            "rev32 v7.16b, v7.16b",
            "mov {kcur}, {kbase}",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v4.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v4.4s, v5.4s",
            "sha256su1 v4.4s, v6.4s, v7.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v5.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v5.4s, v6.4s",
            "sha256su1 v5.4s, v7.4s, v4.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v6.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v6.4s, v7.4s",
            "sha256su1 v6.4s, v4.4s, v5.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v7.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v7.4s, v4.4s",
            "sha256su1 v7.4s, v5.4s, v6.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v4.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v4.4s, v5.4s",
            "sha256su1 v4.4s, v6.4s, v7.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v5.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v5.4s, v6.4s",
            "sha256su1 v5.4s, v7.4s, v4.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v6.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v6.4s, v7.4s",
            "sha256su1 v6.4s, v4.4s, v5.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v7.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v7.4s, v4.4s",
            "sha256su1 v7.4s, v5.4s, v6.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v4.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v4.4s, v5.4s",
            "sha256su1 v4.4s, v6.4s, v7.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v5.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v5.4s, v6.4s",
            "sha256su1 v5.4s, v7.4s, v4.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v6.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v6.4s, v7.4s",
            "sha256su1 v6.4s, v4.4s, v5.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v7.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "sha256su0 v7.4s, v4.4s",
            "sha256su1 v7.4s, v5.4s, v6.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v4.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v5.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v6.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "ldr q8, [{kcur}], #16",
            "add v8.4s, v8.4s, v7.4s",
            "mov v9.16b, v0.16b",
            "sha256h q0, q1, v8.4s",
            "sha256h2 q1, q9, v8.4s",
            "add v0.4s, v0.4s, v2.4s",
            "add v1.4s, v1.4s, v3.4s",
            "subs {blocks}, {blocks}, #1",
            "b.ne 2b",
            "st1 {{v0.4s, v1.4s}}, [{state}]",
            state = in(reg) state.as_mut_ptr(),
            data = inout(reg) data => _,
            blocks = inout(reg) blocks => _,
            kbase = in(reg) K.0.as_ptr(),
            kcur = out(reg) _,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v8") _,
            out("v9") _,
            options(nostack),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash_with(data: &[u8], hw: bool) -> [u8; 32] {
        set_hardware_sha2(hw);
        let mut h = Sha256::new();
        h.update(data);
        h.finalize()
    }

    #[test]
    fn matches_nist_vectors_scalar_and_hw() {
        let cases: &[(&[u8], [u8; 32])] = &[
            (
                b"",
                [
                    0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb, 0xf4, 0xc8, 0x99,
                    0x6f, 0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4, 0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95,
                    0x99, 0x1b, 0x78, 0x52, 0xb8, 0x55,
                ],
            ),
            (
                b"abc",
                [
                    0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d,
                    0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10,
                    0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
                ],
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                [
                    0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8, 0xe5, 0xc0, 0x26, 0x93, 0x0c,
                    0x3e, 0x60, 0x39, 0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67, 0xf6, 0xec,
                    0xed, 0xd4, 0x19, 0xdb, 0x06, 0xc1,
                ],
            ),
        ];
        for &(input, expected) in cases {
            assert_eq!(hash_with(input, false), expected);
            #[cfg(target_arch = "aarch64")]
            assert_eq!(hash_with(input, true), expected);
        }
        let mut large = [0_u8; 4099];
        for (i, b) in large.iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xff) as u8;
        }
        let scalar = hash_with(&large, false);
        set_hardware_sha2(false);
        let mut scalar_streamed = Sha256::new();
        scalar_streamed.update(&large[..13]);
        scalar_streamed.update(&large[13..1024]);
        scalar_streamed.update(&large[1024..]);
        assert_eq!(scalar_streamed.finalize(), scalar);
        #[cfg(target_arch = "aarch64")]
        {
            set_hardware_sha2(true);
            let mut streamed = Sha256::new();
            streamed.update(&large[..13]);
            streamed.update(&large[13..1024]);
            streamed.update(&large[1024..]);
            assert_eq!(streamed.finalize(), scalar);
        }
    }
}
