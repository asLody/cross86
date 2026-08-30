//! Instruction generation for differential cross-checking.
//!
//! Covers generatable instruction forms implemented in cross86, with targeted
//! memory templates for bug-prone operand combinations:
//! ALU (8/16/32/64), logic, shift/rotate, unary, MOV, MOVZX/MOVSX, CMOVcc,
//! SETcc, bit ops, multiply/divide, widening conversions, flag manipulation,
//! BSWAP, XCHG, XADD, SHLD/SHRD, CRC32, ADCX/ADOX.

use std::collections::{BTreeMap, BTreeSet};

use iced_x86::{
    BlockEncoderOptions, Code, Decoder, DecoderOptions, EncodingKind, FlowControl, IcedError,
    Instruction, InstructionBlock, InstructionInfoFactory, MemoryOperand, Mnemonic, OpAccess,
    OpCodeOperandKind, OpKind, Register, RepPrefixKind, RflagsBits, RoundingControl,
};
use rand::rngs::StdRng;
use rand::{Rng, RngCore, SeedableRng};
use runtime::context::VECTOR_REG_SIZE;
use runtime::frontend::GuestMode;

use crate::features::X86Features;
use crate::filter;
use crate::state::{
    MAX_CODE_LEN, MAX_MEM_BYTES, MEM_PAGE_SIZE, MemoryLayout, STACK_WINDOW_SIZE, TestRequest,
    X87_STACK_SLOTS,
};

mod control_flow;

pub const TEST_MEM_BASE_X64: u64 = 0x5000_1000_0000;
pub const TEST_MEM_BASE_X86: u64 = 0x0040_0000;
pub const TEST_MEM_BASE: u64 = TEST_MEM_BASE_X64;
pub const TEST_FAULT_BASE_X64: u64 = TEST_MEM_BASE_X64 + 0x20_0000;
pub const TEST_FAULT_BASE_X86: u64 = TEST_MEM_BASE_X86 + 0x20_0000;
pub const TEST_FAULT_BASE: u64 = TEST_FAULT_BASE_X64;
pub const INSPECT_RIP_X64: u64 = 0x20_0000;
pub const INSPECT_RIP_X86: u64 = 0x0020_0000;
pub const INSPECT_RIP: u64 = INSPECT_RIP_X64;
const ENCODE_RIP_X64: u64 = 0x5000_2000_0000;
const ENCODE_RIP_X86: u64 = 0x0020_0000;
pub const TEST_STACK_BASE_X64: u64 = 0x5000_0000_0000;
pub const TEST_STACK_BASE_X86: u64 = 0x0030_0000;
pub const TEST_STACK_BASE: u64 = TEST_STACK_BASE_X64;
pub const TEST_STACK_SIZE: usize = 0x1_0000;
pub const TEST_RSP_X64: u64 = TEST_STACK_BASE_X64 + TEST_STACK_SIZE as u64;
pub const TEST_RSP_X86: u64 = TEST_STACK_BASE_X86 + TEST_STACK_SIZE as u64;
pub const TEST_RSP: u64 = TEST_RSP_X64;
const DEFAULT_MXCSR: u32 = 0x0000_1f80;
const MXCSR_INVALID_EXCEPTION_MASK: u32 = 1 << 7;
const MXCSR_DENORMAL_EXCEPTION_MASK: u32 = 1 << 8;
const X87_EXCEPTION_MASK_BITS: u16 = 0x003f;
const X87_RESERVED_CONTROL_ONE_BIT: u16 = 0x0040;
const X87_STATUS_BUSY_BIT: u16 = 0x8000;
const X87_OBSERVABLE_M64_INPUT_OFFSET: i64 = 0x20;
const X87_OBSERVABLE_OUTPUT_OFFSET: i64 = 0x40;
const X87_CONTROL_WORD_OFFSET: i64 = 0x60;
const INDEXED_R8_RM8_INDEX_VALUE: u64 = 0x11;
const INDEXED_R8_RM8_DST_VALUE: u8 = 0x7b;
const INDEXED_R8_RM8_MEM_VALUE: u8 = 0x41;
const SETCC_ADDRESS_MATRIX_DISPLACEMENT: u64 = 0xff73;
const INDEXED_R8_RM8_SINGLE_CODES: &[Code] = &[
    Code::Mov_r8_rm8,
    Code::Add_r8_rm8,
    Code::Sub_r8_rm8,
    Code::Adc_r8_rm8,
    Code::Sbb_r8_rm8,
    Code::Cmp_r8_rm8,
    Code::And_r8_rm8,
    Code::Or_r8_rm8,
    Code::Xor_r8_rm8,
];

fn is_memory_op_kind(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Memory
            | OpKind::MemorySegSI
            | OpKind::MemorySegESI
            | OpKind::MemorySegRSI
            | OpKind::MemorySegDI
            | OpKind::MemorySegEDI
            | OpKind::MemorySegRDI
            | OpKind::MemoryESDI
            | OpKind::MemoryESEDI
            | OpKind::MemoryESRDI
    )
}

const VALID_MEM_BASE_REG_X64: Register = Register::RDI;
const VALID_MEM_BASE_REG_X86: Register = Register::EDI;
const VALID_MEM_BASE_REG: Register = VALID_MEM_BASE_REG_X64;
const FAULT_MEM_BASE_REG_X64: Register = Register::RSI;
const FAULT_MEM_BASE_REG_X86: Register = Register::ESI;
const FAULT_MEM_BASE_REG: Register = FAULT_MEM_BASE_REG_X64;
const LEGACY_SSE_BINARY_SINGLE_CODES: &[Code] = &[
    Code::Minps_xmm_xmmm128,
    Code::Minpd_xmm_xmmm128,
    Code::Minss_xmm_xmmm32,
    Code::Minsd_xmm_xmmm64,
    Code::Maxps_xmm_xmmm128,
    Code::Maxpd_xmm_xmmm128,
    Code::Maxss_xmm_xmmm32,
    Code::Maxsd_xmm_xmmm64,
    Code::Rsqrtps_xmm_xmmm128,
    Code::Rsqrtss_xmm_xmmm32,
    Code::Rcpps_xmm_xmmm128,
    Code::Rcpss_xmm_xmmm32,
    Code::Cvtps2pd_xmm_xmmm64,
    Code::Cvtpd2ps_xmm_xmmm128,
    Code::Cvtdq2ps_xmm_xmmm128,
    Code::Cvtdq2pd_xmm_xmmm64,
    Code::Cvtps2dq_xmm_xmmm128,
    Code::Cvttps2dq_xmm_xmmm128,
    Code::Cvttpd2dq_xmm_xmmm128,
    Code::Cvtpd2dq_xmm_xmmm128,
];
const LEGACY_SSE_COMPARE_SINGLE_CODES: &[Code] = &[
    Code::Cmpps_xmm_xmmm128_imm8,
    Code::Cmppd_xmm_xmmm128_imm8,
    Code::Cmpss_xmm_xmmm32_imm8,
    Code::Cmpsd_xmm_xmmm64_imm8,
];
const TARGETED_LEGACY_SIMD_DIRTY_COPY_CODES: &[Code] =
    &[Code::Movdqa_xmm_xmmm128, Code::Pcmpeqd_xmm_xmmm128];
const TARGETED_IN_PLACE_MIN_POSITION_CODES: &[Code] = &[Code::Phminposuw_xmm_xmmm128];
const TARGETED_LEGACY_SCALAR_ZERO_WIDTH_CODES: &[Code] =
    &[Code::Movsd_xmm_xmmm64, Code::Addss_xmm_xmmm32];
const AVX_COMPARE_XMM_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vcmpps_xmm_xmm_xmmm128_imm8,
    Code::VEX_Vcmppd_xmm_xmm_xmmm128_imm8,
    Code::VEX_Vcmpss_xmm_xmm_xmmm32_imm8,
    Code::VEX_Vcmpsd_xmm_xmm_xmmm64_imm8,
];
const AVX_COMPARE_YMM_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vcmpps_ymm_ymm_ymmm256_imm8,
    Code::VEX_Vcmppd_ymm_ymm_ymmm256_imm8,
];
const AESNI_SINGLE_CODES: &[Code] = &[
    Code::Aesimc_xmm_xmmm128,
    Code::Aesenc_xmm_xmmm128,
    Code::Aesenclast_xmm_xmmm128,
    Code::Aesdec_xmm_xmmm128,
    Code::Aesdeclast_xmm_xmmm128,
];
const AESNI_IMM8_SINGLE_CODES: &[Code] = &[Code::Aeskeygenassist_xmm_xmmm128_imm8];
const SHA_BINARY_SINGLE_CODES: &[Code] = &[
    Code::Sha1nexte_xmm_xmmm128,
    Code::Sha1msg1_xmm_xmmm128,
    Code::Sha1msg2_xmm_xmmm128,
    Code::Sha256rnds2_xmm_xmmm128,
    Code::Sha256msg1_xmm_xmmm128,
    Code::Sha256msg2_xmm_xmmm128,
];
const SHA_IMM8_SINGLE_CODES: &[Code] = &[Code::Sha1rnds4_xmm_xmmm128_imm8];
const PCLMUL_SINGLE_CODES: &[Code] = &[Code::Pclmulqdq_xmm_xmmm128_imm8];
const MMX_IMM8_SINGLE_CODES: &[Code] = &[Code::Pshufw_mm_mmm64_imm8, Code::Palignr_mm_mmm64_imm8];
const AVX256_UNARY_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vsqrtps_ymm_ymmm256,
    Code::VEX_Vsqrtpd_ymm_ymmm256,
    Code::VEX_Vrsqrtps_ymm_ymmm256,
    Code::VEX_Vrcpps_ymm_ymmm256,
    Code::VEX_Vcvtdq2ps_ymm_ymmm256,
    Code::VEX_Vcvtps2dq_ymm_ymmm256,
    Code::VEX_Vcvttps2dq_ymm_ymmm256,
];
const AVX256_BINARY_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vandps_ymm_ymm_ymmm256,
    Code::VEX_Vandpd_ymm_ymm_ymmm256,
    Code::VEX_Vandnps_ymm_ymm_ymmm256,
    Code::VEX_Vandnpd_ymm_ymm_ymmm256,
    Code::VEX_Vorps_ymm_ymm_ymmm256,
    Code::VEX_Vorpd_ymm_ymm_ymmm256,
    Code::VEX_Vxorps_ymm_ymm_ymmm256,
    Code::VEX_Vxorpd_ymm_ymm_ymmm256,
    Code::VEX_Vaddps_ymm_ymm_ymmm256,
    Code::VEX_Vaddpd_ymm_ymm_ymmm256,
    Code::VEX_Vmulps_ymm_ymm_ymmm256,
    Code::VEX_Vmulpd_ymm_ymm_ymmm256,
    Code::VEX_Vsubps_ymm_ymm_ymmm256,
    Code::VEX_Vsubpd_ymm_ymm_ymmm256,
    Code::VEX_Vdivps_ymm_ymm_ymmm256,
    Code::VEX_Vdivpd_ymm_ymm_ymmm256,
    Code::VEX_Vminps_ymm_ymm_ymmm256,
    Code::VEX_Vminpd_ymm_ymm_ymmm256,
    Code::VEX_Vmaxps_ymm_ymm_ymmm256,
    Code::VEX_Vmaxpd_ymm_ymm_ymmm256,
    Code::VEX_Vaddsubpd_ymm_ymm_ymmm256,
    Code::VEX_Vaddsubps_ymm_ymm_ymmm256,
    Code::VEX_Vhaddpd_ymm_ymm_ymmm256,
    Code::VEX_Vhaddps_ymm_ymm_ymmm256,
    Code::VEX_Vhsubpd_ymm_ymm_ymmm256,
    Code::VEX_Vhsubps_ymm_ymm_ymmm256,
    Code::VEX_Vpermilps_ymm_ymm_ymmm256,
    Code::VEX_Vpermilpd_ymm_ymm_ymmm256,
];
const AVX256_IMM8_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vroundps_ymm_ymmm256_imm8,
    Code::VEX_Vroundpd_ymm_ymmm256_imm8,
    Code::VEX_Vpshufd_ymm_ymmm256_imm8,
    Code::VEX_Vpshufhw_ymm_ymmm256_imm8,
    Code::VEX_Vpshuflw_ymm_ymmm256_imm8,
    Code::VEX_Vpermilps_ymm_ymmm256_imm8,
    Code::VEX_Vpermilpd_ymm_ymmm256_imm8,
    Code::VEX_Vpermq_ymm_ymmm256_imm8,
    Code::VEX_Vpermpd_ymm_ymmm256_imm8,
];
const AVX256_BLEND_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
    Code::VEX_Vshufpd_ymm_ymm_ymmm256_imm8,
    Code::VEX_Vblendps_ymm_ymm_ymmm256_imm8,
    Code::VEX_Vblendpd_ymm_ymm_ymmm256_imm8,
];
const AVX_BLENDV_XMM_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vblendvps_xmm_xmm_xmmm128_xmm,
    Code::VEX_Vblendvpd_xmm_xmm_xmmm128_xmm,
    Code::VEX_Vpblendvb_xmm_xmm_xmmm128_xmm,
];
const AVX_BLENDV_YMM_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vblendvps_ymm_ymm_ymmm256_ymm,
    Code::VEX_Vblendvpd_ymm_ymm_ymmm256_ymm,
    Code::VEX_Vpblendvb_ymm_ymm_ymmm256_ymm,
];
const AVX_XMM_TEST_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vtestps_xmm_xmmm128,
    Code::VEX_Vtestpd_xmm_xmmm128,
    Code::VEX_Vptest_xmm_xmmm128,
];
const AVX_YMM_TEST_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vtestps_ymm_ymmm256,
    Code::VEX_Vtestpd_ymm_ymmm256,
    Code::VEX_Vptest_ymm_ymmm256,
];
const AVX_MXCSR_SINGLE_CODES: &[Code] = &[Code::VEX_Vldmxcsr_m32, Code::VEX_Vstmxcsr_m32];
const AVX_MOVE_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vmovmskps_r32_xmm,
    Code::VEX_Vmovmskps_r64_xmm,
    Code::VEX_Vmovmskps_r32_ymm,
    Code::VEX_Vmovmskps_r64_ymm,
    Code::VEX_Vmovmskpd_r32_xmm,
    Code::VEX_Vmovmskpd_r64_xmm,
    Code::VEX_Vmovmskpd_r32_ymm,
    Code::VEX_Vmovmskpd_r64_ymm,
    Code::VEX_Vmovd_xmm_rm32,
    Code::VEX_Vmovq_xmm_rm64,
    Code::VEX_Vmovdqa_xmm_xmmm128,
    Code::VEX_Vmovdqa_ymm_ymmm256,
    Code::VEX_Vmovdqu_xmm_xmmm128,
    Code::VEX_Vmovdqu_ymm_ymmm256,
    Code::VEX_Vlddqu_xmm_m128,
    Code::VEX_Vlddqu_ymm_m256,
    Code::VEX_Vbroadcastss_xmm_m32,
    Code::VEX_Vbroadcastss_ymm_m32,
    Code::VEX_Vbroadcastsd_ymm_m64,
    Code::VEX_Vbroadcastf128_ymm_m128,
    Code::VEX_Vbroadcastss_xmm_xmm,
    Code::VEX_Vbroadcastss_ymm_xmm,
    Code::VEX_Vbroadcastsd_ymm_xmm,
    Code::VEX_Vmovd_rm32_xmm,
    Code::VEX_Vmovq_rm64_xmm,
    Code::VEX_Vmovq_xmm_xmmm64,
    Code::VEX_Vpbroadcastd_xmm_xmmm32,
    Code::VEX_Vpbroadcastd_ymm_xmmm32,
    Code::VEX_Vpbroadcastq_xmm_xmmm64,
    Code::VEX_Vpbroadcastq_ymm_xmmm64,
    Code::VEX_Vbroadcasti128_ymm_m128,
    Code::VEX_Vpbroadcastb_xmm_xmmm8,
    Code::VEX_Vpbroadcastb_ymm_xmmm8,
    Code::VEX_Vpbroadcastw_xmm_xmmm16,
    Code::VEX_Vpbroadcastw_ymm_xmmm16,
    Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
    Code::VEX_Vextractf128_xmmm128_ymm_imm8,
    Code::VEX_Vmovdqa_xmmm128_xmm,
    Code::VEX_Vmovdqa_ymmm256_ymm,
    Code::VEX_Vmovdqu_xmmm128_xmm,
    Code::VEX_Vmovdqu_ymmm256_ymm,
    Code::VEX_Vmovq_xmmm64_xmm,
    Code::VEX_Vmovntdq_m128_xmm,
    Code::VEX_Vmovntdq_m256_ymm,
    Code::VEX_Vmovntdqa_xmm_m128,
    Code::VEX_Vmovntdqa_ymm_m256,
];
const AVX_MOVE_XMM_RM32_CODES: &[Code] = &[Code::VEX_Vmovd_xmm_rm32];
const AVX_MOVE_XMM_RM64_CODES: &[Code] = &[Code::VEX_Vmovq_xmm_rm64];
const AVX_MOVE_XMM_XMMM64_CODES: &[Code] = &[
    Code::VEX_Vmovq_xmm_xmmm64,
    Code::VEX_Vpbroadcastq_xmm_xmmm64,
];
const AVX_MOVE_XMM_M32_ONLY_CODES: &[Code] = &[Code::VEX_Vbroadcastss_xmm_m32];
const AVX_MOVE_YMM_M32_ONLY_CODES: &[Code] = &[Code::VEX_Vbroadcastss_ymm_m32];
const AVX_MOVE_YMM_M64_ONLY_CODES: &[Code] = &[Code::VEX_Vbroadcastsd_ymm_m64];
const AVX_MOVE_YMM_M128_ONLY_CODES: &[Code] = &[
    Code::VEX_Vbroadcastf128_ymm_m128,
    Code::VEX_Vbroadcasti128_ymm_m128,
];
const AVX_MOVE_XMM_XMM_CODES: &[Code] = &[Code::VEX_Vbroadcastss_xmm_xmm];
const AVX_MOVE_YMM_XMM_CODES: &[Code] = &[
    Code::VEX_Vbroadcastss_ymm_xmm,
    Code::VEX_Vbroadcastsd_ymm_xmm,
];
const AVX_MOVE_XMM_XMMM8_CODES: &[Code] = &[Code::VEX_Vpbroadcastb_xmm_xmmm8];
const AVX_MOVE_YMM_XMMM8_CODES: &[Code] = &[Code::VEX_Vpbroadcastb_ymm_xmmm8];
const AVX_MOVE_XMM_XMMM16_CODES: &[Code] = &[Code::VEX_Vpbroadcastw_xmm_xmmm16];
const AVX_MOVE_YMM_XMMM16_CODES: &[Code] = &[Code::VEX_Vpbroadcastw_ymm_xmmm16];
const AVX_MOVE_XMM_XMMM32_CODES: &[Code] = &[Code::VEX_Vpbroadcastd_xmm_xmmm32];
const AVX_MOVE_YMM_XMMM32_CODES: &[Code] = &[Code::VEX_Vpbroadcastd_ymm_xmmm32];
const AVX_MOVE_XMM_XMMM128_CODES: &[Code] =
    &[Code::VEX_Vmovdqa_xmm_xmmm128, Code::VEX_Vmovdqu_xmm_xmmm128];
const AVX_MOVE_YMM_XMMM64_CODES: &[Code] = &[Code::VEX_Vpbroadcastq_ymm_xmmm64];
const AVX_MOVE_YMM_YMMM256_CODES: &[Code] =
    &[Code::VEX_Vmovdqa_ymm_ymmm256, Code::VEX_Vmovdqu_ymm_ymmm256];
const AVX_MOVE_RM32_XMM_CODES: &[Code] = &[Code::VEX_Vmovd_rm32_xmm];
const AVX_MOVE_RM64_XMM_CODES: &[Code] = &[Code::VEX_Vmovq_rm64_xmm];
const AVX_MOVE_XMMM64_XMM_CODES: &[Code] = &[Code::VEX_Vmovq_xmmm64_xmm];
const AVX_MOVE_XMMM128_XMM_CODES: &[Code] =
    &[Code::VEX_Vmovdqa_xmmm128_xmm, Code::VEX_Vmovdqu_xmmm128_xmm];
const AVX_MOVE_YMMM256_YMM_CODES: &[Code] =
    &[Code::VEX_Vmovdqa_ymmm256_ymm, Code::VEX_Vmovdqu_ymmm256_ymm];
const AVX_MOVE_M128_XMM_CODES: &[Code] = &[Code::VEX_Vmovntdq_m128_xmm];
const AVX_MOVE_M256_YMM_CODES: &[Code] = &[Code::VEX_Vmovntdq_m256_ymm];
const AVX_MOVE_XMM_M128_CODES: &[Code] = &[Code::VEX_Vmovntdqa_xmm_m128, Code::VEX_Vlddqu_xmm_m128];
const AVX_MOVE_YMM_M256_CODES: &[Code] = &[Code::VEX_Vmovntdqa_ymm_m256, Code::VEX_Vlddqu_ymm_m256];
const AVX_INT_XMM_BINARY_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpunpcklbw_xmm_xmm_xmmm128,
    Code::VEX_Vpunpcklwd_xmm_xmm_xmmm128,
    Code::VEX_Vpunpckldq_xmm_xmm_xmmm128,
    Code::VEX_Vpunpcklqdq_xmm_xmm_xmmm128,
    Code::VEX_Vpunpckhbw_xmm_xmm_xmmm128,
    Code::VEX_Vpunpckhwd_xmm_xmm_xmmm128,
    Code::VEX_Vpunpckhdq_xmm_xmm_xmmm128,
    Code::VEX_Vpunpckhqdq_xmm_xmm_xmmm128,
    Code::VEX_Vpacksswb_xmm_xmm_xmmm128,
    Code::VEX_Vpackuswb_xmm_xmm_xmmm128,
    Code::VEX_Vpackssdw_xmm_xmm_xmmm128,
    Code::VEX_Vpackusdw_xmm_xmm_xmmm128,
    Code::VEX_Vphaddw_xmm_xmm_xmmm128,
    Code::VEX_Vphaddd_xmm_xmm_xmmm128,
    Code::VEX_Vphaddsw_xmm_xmm_xmmm128,
    Code::VEX_Vphsubw_xmm_xmm_xmmm128,
    Code::VEX_Vphsubd_xmm_xmm_xmmm128,
    Code::VEX_Vphsubsw_xmm_xmm_xmmm128,
    Code::VEX_Vpcmpeqb_xmm_xmm_xmmm128,
    Code::VEX_Vpcmpeqw_xmm_xmm_xmmm128,
    Code::VEX_Vpcmpeqd_xmm_xmm_xmmm128,
    Code::VEX_Vpcmpeqq_xmm_xmm_xmmm128,
    Code::VEX_Vpcmpgtb_xmm_xmm_xmmm128,
    Code::VEX_Vpcmpgtw_xmm_xmm_xmmm128,
    Code::VEX_Vpcmpgtd_xmm_xmm_xmmm128,
    Code::VEX_Vpcmpgtq_xmm_xmm_xmmm128,
    Code::VEX_Vpand_xmm_xmm_xmmm128,
    Code::VEX_Vpandn_xmm_xmm_xmmm128,
    Code::VEX_Vpor_xmm_xmm_xmmm128,
    Code::VEX_Vpxor_xmm_xmm_xmmm128,
    Code::VEX_Vpaddb_xmm_xmm_xmmm128,
    Code::VEX_Vpaddw_xmm_xmm_xmmm128,
    Code::VEX_Vpaddd_xmm_xmm_xmmm128,
    Code::VEX_Vpaddq_xmm_xmm_xmmm128,
    Code::VEX_Vpsubb_xmm_xmm_xmmm128,
    Code::VEX_Vpsubw_xmm_xmm_xmmm128,
    Code::VEX_Vpsubd_xmm_xmm_xmmm128,
    Code::VEX_Vpsubq_xmm_xmm_xmmm128,
    Code::VEX_Vpaddusb_xmm_xmm_xmmm128,
    Code::VEX_Vpaddusw_xmm_xmm_xmmm128,
    Code::VEX_Vpaddsb_xmm_xmm_xmmm128,
    Code::VEX_Vpaddsw_xmm_xmm_xmmm128,
    Code::VEX_Vpsubusb_xmm_xmm_xmmm128,
    Code::VEX_Vpsubusw_xmm_xmm_xmmm128,
    Code::VEX_Vpsubsb_xmm_xmm_xmmm128,
    Code::VEX_Vpsubsw_xmm_xmm_xmmm128,
    Code::VEX_Vpshufb_xmm_xmm_xmmm128,
    Code::VEX_Vpmaddubsw_xmm_xmm_xmmm128,
    Code::VEX_Vpsignb_xmm_xmm_xmmm128,
    Code::VEX_Vpsignw_xmm_xmm_xmmm128,
    Code::VEX_Vpsignd_xmm_xmm_xmmm128,
    Code::VEX_Vpmulhrsw_xmm_xmm_xmmm128,
    Code::VEX_Vpmullw_xmm_xmm_xmmm128,
    Code::VEX_Vpmulhuw_xmm_xmm_xmmm128,
    Code::VEX_Vpmulhw_xmm_xmm_xmmm128,
    Code::VEX_Vpmuludq_xmm_xmm_xmmm128,
    Code::VEX_Vpmaddwd_xmm_xmm_xmmm128,
    Code::VEX_Vpsadbw_xmm_xmm_xmmm128,
    Code::VEX_Vpmuldq_xmm_xmm_xmmm128,
    Code::VEX_Vpmulld_xmm_xmm_xmmm128,
    Code::VEX_Vpminub_xmm_xmm_xmmm128,
    Code::VEX_Vpmaxub_xmm_xmm_xmmm128,
    Code::VEX_Vpavgb_xmm_xmm_xmmm128,
    Code::VEX_Vpavgw_xmm_xmm_xmmm128,
    Code::VEX_Vpminsw_xmm_xmm_xmmm128,
    Code::VEX_Vpminsb_xmm_xmm_xmmm128,
    Code::VEX_Vpminsd_xmm_xmm_xmmm128,
    Code::VEX_Vpminuw_xmm_xmm_xmmm128,
    Code::VEX_Vpminud_xmm_xmm_xmmm128,
    Code::VEX_Vpmaxsw_xmm_xmm_xmmm128,
    Code::VEX_Vpmaxsb_xmm_xmm_xmmm128,
    Code::VEX_Vpmaxsd_xmm_xmm_xmmm128,
    Code::VEX_Vpmaxuw_xmm_xmm_xmmm128,
    Code::VEX_Vpmaxud_xmm_xmm_xmmm128,
    Code::VEX_Vpsrlw_xmm_xmm_xmmm128,
    Code::VEX_Vpsraw_xmm_xmm_xmmm128,
    Code::VEX_Vpsllw_xmm_xmm_xmmm128,
    Code::VEX_Vpsrld_xmm_xmm_xmmm128,
    Code::VEX_Vpsrad_xmm_xmm_xmmm128,
    Code::VEX_Vpslld_xmm_xmm_xmmm128,
    Code::VEX_Vpsrlq_xmm_xmm_xmmm128,
    Code::VEX_Vpsllq_xmm_xmm_xmmm128,
];
const AVX_INT_XMM_UNARY_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpabsb_xmm_xmmm128,
    Code::VEX_Vpabsw_xmm_xmmm128,
    Code::VEX_Vpabsd_xmm_xmmm128,
    Code::VEX_Vphminposuw_xmm_xmmm128,
    Code::VEX_Vcvtps2pd_xmm_xmmm64,
    Code::VEX_Vcvtpd2ps_xmm_xmmm128,
    Code::VEX_Vcvtdq2ps_xmm_xmmm128,
    Code::VEX_Vcvtdq2pd_xmm_xmmm64,
    Code::VEX_Vcvtps2dq_xmm_xmmm128,
    Code::VEX_Vcvttps2dq_xmm_xmmm128,
    Code::VEX_Vcvttpd2dq_xmm_xmmm128,
    Code::VEX_Vcvtpd2dq_xmm_xmmm128,
];
const AVX_INT_XMM_PMOV_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpmovsxbw_xmm_xmmm64,
    Code::VEX_Vpmovsxbd_xmm_xmmm32,
    Code::VEX_Vpmovsxbq_xmm_xmmm16,
    Code::VEX_Vpmovsxwd_xmm_xmmm64,
    Code::VEX_Vpmovsxwq_xmm_xmmm32,
    Code::VEX_Vpmovsxdq_xmm_xmmm64,
    Code::VEX_Vpmovzxbw_xmm_xmmm64,
    Code::VEX_Vpmovzxbd_xmm_xmmm32,
    Code::VEX_Vpmovzxbq_xmm_xmmm16,
    Code::VEX_Vpmovzxwd_xmm_xmmm64,
    Code::VEX_Vpmovzxwq_xmm_xmmm32,
    Code::VEX_Vpmovzxdq_xmm_xmmm64,
];
const AVX_INT_XMM_IMM8_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpalignr_xmm_xmm_xmmm128_imm8,
    Code::VEX_Vpblendw_xmm_xmm_xmmm128_imm8,
    Code::VEX_Vpblendd_xmm_xmm_xmmm128_imm8,
    Code::VEX_Vmpsadbw_xmm_xmm_xmmm128_imm8,
];
const AVX_INT_XMM_REG_IMM8_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpsrlw_xmm_xmm_imm8,
    Code::VEX_Vpsraw_xmm_xmm_imm8,
    Code::VEX_Vpsllw_xmm_xmm_imm8,
    Code::VEX_Vpsrld_xmm_xmm_imm8,
    Code::VEX_Vpsrad_xmm_xmm_imm8,
    Code::VEX_Vpslld_xmm_xmm_imm8,
    Code::VEX_Vpsrlq_xmm_xmm_imm8,
    Code::VEX_Vpsrldq_xmm_xmm_imm8,
    Code::VEX_Vpsllq_xmm_xmm_imm8,
    Code::VEX_Vpslldq_xmm_xmm_imm8,
];
const AVX_INT_INSERT_EXTRACT_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpinsrw_xmm_xmm_r32m16_imm8,
    Code::VEX_Vpinsrw_xmm_xmm_r64m16_imm8,
    Code::VEX_Vpextrw_r32_xmm_imm8,
    Code::VEX_Vpextrw_r64_xmm_imm8,
    Code::VEX_Vpextrb_r32m8_xmm_imm8,
    Code::VEX_Vpextrb_r64m8_xmm_imm8,
    Code::VEX_Vpextrw_r32m16_xmm_imm8,
    Code::VEX_Vpextrw_r64m16_xmm_imm8,
    Code::VEX_Vextractps_rm32_xmm_imm8,
    Code::VEX_Vextractps_r64m32_xmm_imm8,
    Code::VEX_Vpinsrb_xmm_xmm_r32m8_imm8,
    Code::VEX_Vpinsrb_xmm_xmm_r64m8_imm8,
    Code::VEX_Vinsertps_xmm_xmm_xmmm32_imm8,
    Code::VEX_Vpinsrd_xmm_xmm_rm32_imm8,
    Code::VEX_Vpinsrq_xmm_xmm_rm64_imm8,
    Code::VEX_Vinserti128_ymm_ymm_xmmm128_imm8,
    Code::VEX_Vextracti128_xmmm128_ymm_imm8,
];
const AVX_YMM_YMM_XMMM128_IMM8_CODES: &[Code] = &[
    Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
    Code::VEX_Vinserti128_ymm_ymm_xmmm128_imm8,
];
const AVX_XMMM128_YMM_IMM8_CODES: &[Code] = &[
    Code::VEX_Vextractf128_xmmm128_ymm_imm8,
    Code::VEX_Vextracti128_xmmm128_ymm_imm8,
];
const AVX_INT_XMM_XMM_R32M16_IMM8_CODES: &[Code] = &[Code::VEX_Vpinsrw_xmm_xmm_r32m16_imm8];
const AVX_INT_XMM_XMM_R64M16_IMM8_CODES: &[Code] = &[Code::VEX_Vpinsrw_xmm_xmm_r64m16_imm8];
const AVX_INT_R32_XMM_IMM8_CODES: &[Code] = &[Code::VEX_Vpextrw_r32_xmm_imm8];
const AVX_INT_R64_XMM_IMM8_CODES: &[Code] = &[Code::VEX_Vpextrw_r64_xmm_imm8];
const AVX_INT_R32M8_XMM_IMM8_CODES: &[Code] = &[Code::VEX_Vpextrb_r32m8_xmm_imm8];
const AVX_INT_R64M8_XMM_IMM8_CODES: &[Code] = &[Code::VEX_Vpextrb_r64m8_xmm_imm8];
const AVX_INT_R32M16_XMM_IMM8_CODES: &[Code] = &[Code::VEX_Vpextrw_r32m16_xmm_imm8];
const AVX_INT_R64M16_XMM_IMM8_CODES: &[Code] = &[Code::VEX_Vpextrw_r64m16_xmm_imm8];
const AVX_INT_RM32_XMM_IMM8_CODES: &[Code] = &[Code::VEX_Vextractps_rm32_xmm_imm8];
const AVX_INT_R64M32_XMM_IMM8_CODES: &[Code] = &[Code::VEX_Vextractps_r64m32_xmm_imm8];
const AVX_INT_XMM_XMM_R32M8_IMM8_CODES: &[Code] = &[Code::VEX_Vpinsrb_xmm_xmm_r32m8_imm8];
const AVX_INT_XMM_XMM_R64M8_IMM8_CODES: &[Code] = &[Code::VEX_Vpinsrb_xmm_xmm_r64m8_imm8];
const AVX_INT_XMM_XMM_XMMM32_IMM8_CODES: &[Code] = &[Code::VEX_Vinsertps_xmm_xmm_xmmm32_imm8];
const AVX_INT_XMM_XMM_RM32_IMM8_CODES: &[Code] = &[Code::VEX_Vpinsrd_xmm_xmm_rm32_imm8];
const AVX_INT_XMM_XMM_RM64_IMM8_CODES: &[Code] = &[Code::VEX_Vpinsrq_xmm_xmm_rm64_imm8];
const AVX_INT_R32_FROM_XMM_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpmovmskb_r32_xmm,
    Code::VEX_Vmovmskps_r32_xmm,
    Code::VEX_Vmovmskpd_r32_xmm,
];
const AVX_INT_R64_FROM_XMM_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpmovmskb_r64_xmm,
    Code::VEX_Vmovmskps_r64_xmm,
    Code::VEX_Vmovmskpd_r64_xmm,
];
const AVX_INT_YMM_BINARY_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpunpcklbw_ymm_ymm_ymmm256,
    Code::VEX_Vpunpcklwd_ymm_ymm_ymmm256,
    Code::VEX_Vpunpckldq_ymm_ymm_ymmm256,
    Code::VEX_Vpunpcklqdq_ymm_ymm_ymmm256,
    Code::VEX_Vpunpckhbw_ymm_ymm_ymmm256,
    Code::VEX_Vpunpckhwd_ymm_ymm_ymmm256,
    Code::VEX_Vpunpckhdq_ymm_ymm_ymmm256,
    Code::VEX_Vpunpckhqdq_ymm_ymm_ymmm256,
    Code::VEX_Vpacksswb_ymm_ymm_ymmm256,
    Code::VEX_Vpackuswb_ymm_ymm_ymmm256,
    Code::VEX_Vpackssdw_ymm_ymm_ymmm256,
    Code::VEX_Vpackusdw_ymm_ymm_ymmm256,
    Code::VEX_Vphaddw_ymm_ymm_ymmm256,
    Code::VEX_Vphaddd_ymm_ymm_ymmm256,
    Code::VEX_Vphaddsw_ymm_ymm_ymmm256,
    Code::VEX_Vphsubw_ymm_ymm_ymmm256,
    Code::VEX_Vphsubd_ymm_ymm_ymmm256,
    Code::VEX_Vphsubsw_ymm_ymm_ymmm256,
    Code::VEX_Vpcmpeqb_ymm_ymm_ymmm256,
    Code::VEX_Vpcmpeqw_ymm_ymm_ymmm256,
    Code::VEX_Vpcmpeqd_ymm_ymm_ymmm256,
    Code::VEX_Vpcmpeqq_ymm_ymm_ymmm256,
    Code::VEX_Vpcmpgtb_ymm_ymm_ymmm256,
    Code::VEX_Vpcmpgtw_ymm_ymm_ymmm256,
    Code::VEX_Vpcmpgtd_ymm_ymm_ymmm256,
    Code::VEX_Vpcmpgtq_ymm_ymm_ymmm256,
    Code::VEX_Vpand_ymm_ymm_ymmm256,
    Code::VEX_Vpandn_ymm_ymm_ymmm256,
    Code::VEX_Vpor_ymm_ymm_ymmm256,
    Code::VEX_Vpxor_ymm_ymm_ymmm256,
    Code::VEX_Vpaddb_ymm_ymm_ymmm256,
    Code::VEX_Vpaddw_ymm_ymm_ymmm256,
    Code::VEX_Vpaddd_ymm_ymm_ymmm256,
    Code::VEX_Vpaddq_ymm_ymm_ymmm256,
    Code::VEX_Vpsubb_ymm_ymm_ymmm256,
    Code::VEX_Vpsubw_ymm_ymm_ymmm256,
    Code::VEX_Vpsubd_ymm_ymm_ymmm256,
    Code::VEX_Vpsubq_ymm_ymm_ymmm256,
    Code::VEX_Vpaddusb_ymm_ymm_ymmm256,
    Code::VEX_Vpaddusw_ymm_ymm_ymmm256,
    Code::VEX_Vpaddsb_ymm_ymm_ymmm256,
    Code::VEX_Vpaddsw_ymm_ymm_ymmm256,
    Code::VEX_Vpsubusb_ymm_ymm_ymmm256,
    Code::VEX_Vpsubusw_ymm_ymm_ymmm256,
    Code::VEX_Vpsubsb_ymm_ymm_ymmm256,
    Code::VEX_Vpsubsw_ymm_ymm_ymmm256,
    Code::VEX_Vpshufb_ymm_ymm_ymmm256,
    Code::VEX_Vpmaddubsw_ymm_ymm_ymmm256,
    Code::VEX_Vpsignb_ymm_ymm_ymmm256,
    Code::VEX_Vpsignw_ymm_ymm_ymmm256,
    Code::VEX_Vpsignd_ymm_ymm_ymmm256,
    Code::VEX_Vpmulhrsw_ymm_ymm_ymmm256,
    Code::VEX_Vpmullw_ymm_ymm_ymmm256,
    Code::VEX_Vpmulhuw_ymm_ymm_ymmm256,
    Code::VEX_Vpmulhw_ymm_ymm_ymmm256,
    Code::VEX_Vpmuludq_ymm_ymm_ymmm256,
    Code::VEX_Vpmaddwd_ymm_ymm_ymmm256,
    Code::VEX_Vpsadbw_ymm_ymm_ymmm256,
    Code::VEX_Vpmuldq_ymm_ymm_ymmm256,
    Code::VEX_Vpmulld_ymm_ymm_ymmm256,
    Code::VEX_Vpminub_ymm_ymm_ymmm256,
    Code::VEX_Vpmaxub_ymm_ymm_ymmm256,
    Code::VEX_Vpavgb_ymm_ymm_ymmm256,
    Code::VEX_Vpavgw_ymm_ymm_ymmm256,
    Code::VEX_Vpminsw_ymm_ymm_ymmm256,
    Code::VEX_Vpminsb_ymm_ymm_ymmm256,
    Code::VEX_Vpminsd_ymm_ymm_ymmm256,
    Code::VEX_Vpminuw_ymm_ymm_ymmm256,
    Code::VEX_Vpminud_ymm_ymm_ymmm256,
    Code::VEX_Vpmaxsw_ymm_ymm_ymmm256,
    Code::VEX_Vpmaxsb_ymm_ymm_ymmm256,
    Code::VEX_Vpmaxsd_ymm_ymm_ymmm256,
    Code::VEX_Vpmaxuw_ymm_ymm_ymmm256,
    Code::VEX_Vpmaxud_ymm_ymm_ymmm256,
];
const AVX_INT_YMM_UNARY_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpabsb_ymm_ymmm256,
    Code::VEX_Vpabsw_ymm_ymmm256,
    Code::VEX_Vpabsd_ymm_ymmm256,
];
const AVX_INT_YMM_PMOV_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vcvtps2pd_ymm_xmmm128,
    Code::VEX_Vcvtdq2pd_ymm_xmmm128,
    Code::VEX_Vpmovsxbw_ymm_xmmm128,
    Code::VEX_Vpmovsxbd_ymm_xmmm64,
    Code::VEX_Vpmovsxbq_ymm_xmmm32,
    Code::VEX_Vpmovsxwd_ymm_xmmm128,
    Code::VEX_Vpmovsxwq_ymm_xmmm64,
    Code::VEX_Vpmovsxdq_ymm_xmmm128,
    Code::VEX_Vpmovzxbw_ymm_xmmm128,
    Code::VEX_Vpmovzxbd_ymm_xmmm64,
    Code::VEX_Vpmovzxbq_ymm_xmmm32,
    Code::VEX_Vpmovzxwd_ymm_xmmm128,
    Code::VEX_Vpmovzxwq_ymm_xmmm64,
    Code::VEX_Vpmovzxdq_ymm_xmmm128,
];
const AVX_INT_YMM_XMM_BINARY_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpsrlw_ymm_ymm_xmmm128,
    Code::VEX_Vpsraw_ymm_ymm_xmmm128,
    Code::VEX_Vpsllw_ymm_ymm_xmmm128,
    Code::VEX_Vpsrld_ymm_ymm_xmmm128,
    Code::VEX_Vpsrad_ymm_ymm_xmmm128,
    Code::VEX_Vpslld_ymm_ymm_xmmm128,
    Code::VEX_Vpsrlq_ymm_ymm_xmmm128,
    Code::VEX_Vpsllq_ymm_ymm_xmmm128,
];
const AVX_INT_YMM_REG_IMM8_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpsrlw_ymm_ymm_imm8,
    Code::VEX_Vpsraw_ymm_ymm_imm8,
    Code::VEX_Vpsllw_ymm_ymm_imm8,
    Code::VEX_Vpsrld_ymm_ymm_imm8,
    Code::VEX_Vpsrad_ymm_ymm_imm8,
    Code::VEX_Vpslld_ymm_ymm_imm8,
    Code::VEX_Vpsrlq_ymm_ymm_imm8,
    Code::VEX_Vpsrldq_ymm_ymm_imm8,
    Code::VEX_Vpsllq_ymm_ymm_imm8,
    Code::VEX_Vpslldq_ymm_ymm_imm8,
];
const AVX_XMM_FROM_YMM_UNARY_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vcvtpd2ps_xmm_ymmm256,
    Code::VEX_Vcvttpd2dq_xmm_ymmm256,
    Code::VEX_Vcvtpd2dq_xmm_ymmm256,
];
const AVX_INT_YMM_IMM8_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpalignr_ymm_ymm_ymmm256_imm8,
    Code::VEX_Vpblendw_ymm_ymm_ymmm256_imm8,
    Code::VEX_Vpblendd_ymm_ymm_ymmm256_imm8,
    Code::VEX_Vmpsadbw_ymm_ymm_ymmm256_imm8,
];
const AVX_INT_R32_FROM_YMM_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpmovmskb_r32_ymm,
    Code::VEX_Vmovmskps_r32_ymm,
    Code::VEX_Vmovmskpd_r32_ymm,
];
const AVX_INT_R64_FROM_YMM_SINGLE_CODES: &[Code] = &[
    Code::VEX_Vpmovmskb_r64_ymm,
    Code::VEX_Vmovmskps_r64_ymm,
    Code::VEX_Vmovmskpd_r64_ymm,
];
const SHA1RNDS4_CANONICAL_IMM8S: &[i32] = &[0, 1, 2, 3];
const SHA1RNDS4_NONCANONICAL_IMM8S: &[i32] = &[0x80, 0x81, 0x82, 0x83, 0xfc, 0xfd, 0xfe, 0xff];
const PCLMULQDQ_CANONICAL_IMM8S: &[i32] = &[0, 1, 16, 17];
const PCLMULQDQ_NONCANONICAL_IMM8S: &[i32] = &[0x80, 0x81, 0x90, 0x91, 0xf0, 0xf1];

fn guest_encode_bits(guest_mode: GuestMode) -> u32 {
    match guest_mode {
        GuestMode::X86_64 => 64,
        GuestMode::X86 => 32,
    }
}

fn code_is_available_in_guest_mode(code: Code, guest_mode: GuestMode) -> bool {
    code.op_code()
        .is_available_in_mode(guest_encode_bits(guest_mode))
}

fn guest_encode_rip(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86_64 => ENCODE_RIP_X64,
        GuestMode::X86 => ENCODE_RIP_X86,
    }
}

pub fn guest_inspect_rip(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86_64 => INSPECT_RIP_X64,
        GuestMode::X86 => INSPECT_RIP_X86,
    }
}

fn guest_mem_base(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86_64 => TEST_MEM_BASE_X64,
        GuestMode::X86 => TEST_MEM_BASE_X86,
    }
}

fn guest_fault_base(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86_64 => TEST_FAULT_BASE_X64,
        GuestMode::X86 => TEST_FAULT_BASE_X86,
    }
}

pub(crate) fn guest_stack_base(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86_64 => TEST_STACK_BASE_X64,
        GuestMode::X86 => TEST_STACK_BASE_X86,
    }
}

pub(crate) fn guest_rsp(guest_mode: GuestMode) -> u64 {
    match guest_mode {
        GuestMode::X86_64 => TEST_RSP_X64,
        GuestMode::X86 => TEST_RSP_X86,
    }
}

fn request_gpr_index(reg: Register) -> Option<usize> {
    match reg {
        Register::RAX | Register::EAX => Some(0),
        Register::RCX | Register::ECX => Some(1),
        Register::RDX | Register::EDX => Some(2),
        Register::RBX | Register::EBX => Some(3),
        Register::RSP | Register::ESP => Some(4),
        Register::RBP | Register::EBP => Some(5),
        Register::RSI | Register::ESI => Some(6),
        Register::RDI | Register::EDI => Some(7),
        Register::R8 | Register::R8D => Some(8),
        Register::R9 | Register::R9D => Some(9),
        Register::R10 | Register::R10D => Some(10),
        Register::R11 | Register::R11D => Some(11),
        Register::R12 | Register::R12D => Some(12),
        Register::R13 | Register::R13D => Some(13),
        Register::R14 | Register::R14D => Some(14),
        Register::R15 | Register::R15D => Some(15),
        _ => None,
    }
}

fn request_register_value(req: &TestRequest, reg: Register) -> Option<u64> {
    let idx = request_gpr_index(reg)?;
    let value = req.gpr[idx];
    Some(match reg {
        Register::EAX
        | Register::ECX
        | Register::EDX
        | Register::EBX
        | Register::ESP
        | Register::EBP
        | Register::ESI
        | Register::EDI
        | Register::R8D
        | Register::R9D
        | Register::R10D
        | Register::R11D
        | Register::R12D
        | Register::R13D
        | Register::R14D
        | Register::R15D => value & 0xffff_ffff,
        _ => value,
    })
}

fn full_gpr_for_low8(reg: Register, guest_mode: GuestMode) -> Option<Register> {
    Some(match (guest_mode, reg) {
        (GuestMode::X86_64, Register::AL) => Register::RAX,
        (GuestMode::X86_64, Register::CL) => Register::RCX,
        (GuestMode::X86_64, Register::DL) => Register::RDX,
        (GuestMode::X86_64, Register::BL) => Register::RBX,
        (GuestMode::X86_64, Register::SPL) => Register::RSP,
        (GuestMode::X86_64, Register::BPL) => Register::RBP,
        (GuestMode::X86_64, Register::SIL) => Register::RSI,
        (GuestMode::X86_64, Register::DIL) => Register::RDI,
        (GuestMode::X86_64, Register::R8L) => Register::R8,
        (GuestMode::X86_64, Register::R9L) => Register::R9,
        (GuestMode::X86_64, Register::R10L) => Register::R10,
        (GuestMode::X86_64, Register::R11L) => Register::R11,
        (GuestMode::X86_64, Register::R12L) => Register::R12,
        (GuestMode::X86_64, Register::R13L) => Register::R13,
        (GuestMode::X86_64, Register::R14L) => Register::R14,
        (GuestMode::X86_64, Register::R15L) => Register::R15,
        (GuestMode::X86, Register::AL) => Register::EAX,
        (GuestMode::X86, Register::CL) => Register::ECX,
        (GuestMode::X86, Register::DL) => Register::EDX,
        (GuestMode::X86, Register::BL) => Register::EBX,
        _ => return None,
    })
}

pub fn request_memory_operand_offset(
    req: &TestRequest,
    inst: &Instruction,
    access_size: usize,
) -> Option<usize> {
    if inst.is_ip_rel_memory_operand() {
        return None;
    }

    let mut guest_addr = inst.memory_displacement64();
    let base = inst.memory_base();
    if base != Register::None {
        guest_addr = guest_addr.wrapping_add(request_register_value(req, base)?);
    }

    let index = inst.memory_index();
    if index != Register::None {
        let scale = u64::from(inst.memory_index_scale());
        guest_addr =
            guest_addr.wrapping_add(request_register_value(req, index)?.wrapping_mul(scale));
    }
    if req.guest_mode == GuestMode::X86 {
        guest_addr &= 0xffff_ffff;
    }

    let offset = guest_addr.checked_sub(req.mem_base)?;
    let offset = usize::try_from(offset).ok()?;
    let end = offset.checked_add(access_size)?;
    if end <= req.mem_len as usize {
        Some(offset)
    } else {
        None
    }
}

fn valid_mem_base_reg(guest_mode: GuestMode) -> Register {
    match guest_mode {
        GuestMode::X86_64 => VALID_MEM_BASE_REG_X64,
        GuestMode::X86 => VALID_MEM_BASE_REG_X86,
    }
}

fn fault_mem_base_reg(guest_mode: GuestMode) -> Register {
    match guest_mode {
        GuestMode::X86_64 => FAULT_MEM_BASE_REG_X64,
        GuestMode::X86 => FAULT_MEM_BASE_REG_X86,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum CaseKind {
    Single,
    CoverageGuided,
    TraceGuided,
    FocusedSequence,
    StraightLine,
    FlagChain,
    SystemFlagChain,
    MemoryChain,
    FaultChain,
    ZeroCountMemory,
    ZeroCountFault,
    WrappedCountMemory,
    WrappedCountFault,
    ControlFlow,
    MultiBlock,
    StringRep,
}

#[derive(Clone, Copy, Debug)]
pub struct GenerateOptions {
    pub guest_mode: GuestMode,
    pub allow_memory: bool,
    pub allow_faults: bool,
    pub x87_only: bool,
    pub min_insts: usize,
    pub max_insts: usize,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            guest_mode: GuestMode::X86_64,
            allow_memory: false,
            allow_faults: false,
            x87_only: false,
            min_insts: 1,
            max_insts: 4,
        }
    }
}

/// A generated test case ready for execution.
#[derive(Clone, Debug)]
pub struct GeneratedCase {
    pub request: TestRequest,
    pub instructions: Vec<Instruction>,
    pub kind: CaseKind,
    pub undefined_flags_mask: u64,
    pub fault_undefined_flags_mask: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MemorySetup {
    None,
    ReadWrite,
    ReadWriteThenReadOnly,
}

#[derive(Clone, Copy, Debug)]
struct BuildOptions {
    guest_mode: GuestMode,
    memory_setup: MemorySetup,
    seed_frame_pointer: bool,
}

fn guest_pointer_bytes(guest_mode: GuestMode) -> usize {
    match guest_mode {
        GuestMode::X86_64 => 8,
        GuestMode::X86 => 4,
    }
}

fn load_guest_addr(guest_mode: GuestMode, reg: Register, addr: u64) -> Option<Instruction> {
    match guest_mode {
        GuestMode::X86_64 => Instruction::with2(Code::Mov_r64_imm64, reg, addr as i64).ok(),
        GuestMode::X86 => Instruction::with2(Code::Mov_r32_imm32, reg, addr as u32).ok(),
    }
}

fn random_valid_mxcsr(rng: &mut impl Rng) -> u32 {
    u32::from(rng.random::<u16>())
}

fn random_masked_mxcsr(rng: &mut impl Rng) -> u32 {
    random_valid_mxcsr(rng) | DEFAULT_MXCSR
}

fn random_valid_fp_control(rng: &mut impl Rng) -> u16 {
    X87_RESERVED_CONTROL_ONE_BIT
        | u16::from(rng.random::<u8>() & 0x3f)
        | (u16::from(rng.random::<u8>() & 0x3) << 8)
        | (u16::from(rng.random::<u8>() & 0x3) << 10)
        | (u16::from(rng.random::<u8>() & 0x1) << 12)
}

fn random_fp_status(rng: &mut impl Rng) -> u16 {
    rng.random::<u16>() & !X87_STATUS_BUSY_BIT
}

fn random_fp_status_with_pending_exception(rng: &mut impl Rng) -> u16 {
    let mut status = random_fp_status(rng);
    status |= 1u16 << rng.random_range(0..8);
    status
}

fn masked_fp_control(control: u16) -> u16 {
    control | X87_EXCEPTION_MASK_BITS
}

fn random_canonical_segment_base(rng: &mut impl Rng) -> u64 {
    rng.random::<u64>() & ((1u64 << 47) - 1)
}

fn canonicalize_runtime_dependent_fsgsbase_inputs(
    req: &mut TestRequest,
    instructions: &[Instruction],
    rng: &mut impl Rng,
) {
    for inst in instructions {
        let reg = match inst.code() {
            Code::Wrfsbase_r64 | Code::Wrgsbase_r64 => inst.op0_register(),
            _ => continue,
        };
        if let Some(index) = request_gpr_index(reg) {
            req.gpr[index] = random_canonical_segment_base(rng);
        }
    }
}

fn is_targeted_sse_single_code(code: Code) -> bool {
    LEGACY_SSE_BINARY_SINGLE_CODES.contains(&code)
        || LEGACY_SSE_COMPARE_SINGLE_CODES.contains(&code)
        || is_avx256_single_code(code)
        || is_avx_compare_single_code(code)
        || is_avx_test_single_code(code)
        || is_avx_mxcsr_single_code(code)
        || is_avx_blendv_single_code(code)
        || is_avx_int_single_code(code)
        || is_avx_move_single_code(code)
        || is_fma3_code(code)
        || is_crypto_single_code(code)
        || matches!(
            code,
            Code::VEX_Vpmaskmovd_xmm_xmm_m128
                | Code::VEX_Vpmaskmovd_ymm_ymm_m256
                | Code::VEX_Vpmaskmovq_xmm_xmm_m128
                | Code::VEX_Vpmaskmovq_ymm_ymm_m256
                | Code::VEX_Vpmaskmovd_m128_xmm_xmm
                | Code::VEX_Vpmaskmovd_m256_ymm_ymm
                | Code::VEX_Vpmaskmovq_m128_xmm_xmm
                | Code::VEX_Vpmaskmovq_m256_ymm_ymm
                | Code::VEX_Vmaskmovdqu_rDI_xmm_xmm
                | Code::Movntss_m32_xmm
                | Code::Movntsd_m64_xmm
        )
}

fn is_avx256_single_code(code: Code) -> bool {
    AVX256_UNARY_SINGLE_CODES.contains(&code)
        || AVX256_BINARY_SINGLE_CODES.contains(&code)
        || AVX256_IMM8_SINGLE_CODES.contains(&code)
        || AVX256_BLEND_SINGLE_CODES.contains(&code)
}

fn is_avx_move_single_code(code: Code) -> bool {
    AVX_MOVE_SINGLE_CODES.contains(&code)
}

fn is_avx_blendv_single_code(code: Code) -> bool {
    AVX_BLENDV_XMM_SINGLE_CODES.contains(&code) || AVX_BLENDV_YMM_SINGLE_CODES.contains(&code)
}

fn is_avx_compare_single_code(code: Code) -> bool {
    AVX_COMPARE_XMM_SINGLE_CODES.contains(&code) || AVX_COMPARE_YMM_SINGLE_CODES.contains(&code)
}

fn is_avx_test_single_code(code: Code) -> bool {
    AVX_XMM_TEST_SINGLE_CODES.contains(&code) || AVX_YMM_TEST_SINGLE_CODES.contains(&code)
}

fn is_avx_mxcsr_single_code(code: Code) -> bool {
    AVX_MXCSR_SINGLE_CODES.contains(&code)
}

fn is_avx_int_single_code(code: Code) -> bool {
    AVX_INT_XMM_BINARY_SINGLE_CODES.contains(&code)
        || AVX_INT_XMM_UNARY_SINGLE_CODES.contains(&code)
        || AVX_INT_XMM_PMOV_SINGLE_CODES.contains(&code)
        || AVX_INT_XMM_IMM8_SINGLE_CODES.contains(&code)
        || AVX_INT_XMM_REG_IMM8_SINGLE_CODES.contains(&code)
        || AVX_INT_INSERT_EXTRACT_SINGLE_CODES.contains(&code)
        || AVX_INT_R32_FROM_XMM_SINGLE_CODES.contains(&code)
        || AVX_INT_R64_FROM_XMM_SINGLE_CODES.contains(&code)
        || AVX_XMM_FROM_YMM_UNARY_SINGLE_CODES.contains(&code)
        || AVX_INT_YMM_BINARY_SINGLE_CODES.contains(&code)
        || AVX_INT_YMM_UNARY_SINGLE_CODES.contains(&code)
        || AVX_INT_YMM_PMOV_SINGLE_CODES.contains(&code)
        || AVX_INT_YMM_XMM_BINARY_SINGLE_CODES.contains(&code)
        || AVX_INT_YMM_REG_IMM8_SINGLE_CODES.contains(&code)
        || AVX_INT_YMM_IMM8_SINGLE_CODES.contains(&code)
        || AVX_INT_R32_FROM_YMM_SINGLE_CODES.contains(&code)
        || AVX_INT_R64_FROM_YMM_SINGLE_CODES.contains(&code)
}

/// Returns whether `code` belongs to the VEX FMA3 instruction family.
pub fn is_fma3_code(code: Code) -> bool {
    matches!(
        code.mnemonic(),
        Mnemonic::Vfmadd132pd
            | Mnemonic::Vfmadd132ps
            | Mnemonic::Vfmadd132sd
            | Mnemonic::Vfmadd132ss
            | Mnemonic::Vfmadd213pd
            | Mnemonic::Vfmadd213ps
            | Mnemonic::Vfmadd213sd
            | Mnemonic::Vfmadd213ss
            | Mnemonic::Vfmadd231pd
            | Mnemonic::Vfmadd231ps
            | Mnemonic::Vfmadd231sd
            | Mnemonic::Vfmadd231ss
            | Mnemonic::Vfmsub132pd
            | Mnemonic::Vfmsub132ps
            | Mnemonic::Vfmsub132sd
            | Mnemonic::Vfmsub132ss
            | Mnemonic::Vfmsub213pd
            | Mnemonic::Vfmsub213ps
            | Mnemonic::Vfmsub213sd
            | Mnemonic::Vfmsub213ss
            | Mnemonic::Vfmsub231pd
            | Mnemonic::Vfmsub231ps
            | Mnemonic::Vfmsub231sd
            | Mnemonic::Vfmsub231ss
            | Mnemonic::Vfnmadd132pd
            | Mnemonic::Vfnmadd132ps
            | Mnemonic::Vfnmadd132sd
            | Mnemonic::Vfnmadd132ss
            | Mnemonic::Vfnmadd213pd
            | Mnemonic::Vfnmadd213ps
            | Mnemonic::Vfnmadd213sd
            | Mnemonic::Vfnmadd213ss
            | Mnemonic::Vfnmadd231pd
            | Mnemonic::Vfnmadd231ps
            | Mnemonic::Vfnmadd231sd
            | Mnemonic::Vfnmadd231ss
            | Mnemonic::Vfnmsub132pd
            | Mnemonic::Vfnmsub132ps
            | Mnemonic::Vfnmsub132sd
            | Mnemonic::Vfnmsub132ss
            | Mnemonic::Vfnmsub213pd
            | Mnemonic::Vfnmsub213ps
            | Mnemonic::Vfnmsub213sd
            | Mnemonic::Vfnmsub213ss
            | Mnemonic::Vfnmsub231pd
            | Mnemonic::Vfnmsub231ps
            | Mnemonic::Vfnmsub231sd
            | Mnemonic::Vfnmsub231ss
            | Mnemonic::Vfmaddsub132pd
            | Mnemonic::Vfmaddsub132ps
            | Mnemonic::Vfmaddsub213pd
            | Mnemonic::Vfmaddsub213ps
            | Mnemonic::Vfmaddsub231pd
            | Mnemonic::Vfmaddsub231ps
            | Mnemonic::Vfmsubadd132pd
            | Mnemonic::Vfmsubadd132ps
            | Mnemonic::Vfmsubadd213pd
            | Mnemonic::Vfmsubadd213ps
            | Mnemonic::Vfmsubadd231pd
            | Mnemonic::Vfmsubadd231ps
    )
}

fn is_crypto_single_code(code: Code) -> bool {
    AESNI_SINGLE_CODES.contains(&code)
        || AESNI_IMM8_SINGLE_CODES.contains(&code)
        || SHA_BINARY_SINGLE_CODES.contains(&code)
        || SHA_IMM8_SINGLE_CODES.contains(&code)
        || PCLMUL_SINGLE_CODES.contains(&code)
}

pub(crate) fn is_host_environment_observable_code(code: Code) -> bool {
    matches!(
        code,
        Code::Xgetbv
            | Code::Rdpkru
            | Code::Wrpkru
            | Code::Xabort_imm8
            | Code::Xbegin_rel16
            | Code::Xbegin_rel32
            | Code::Xend
            | Code::Xtest
            | Code::Rdpid_r32
            | Code::Rdpid_r64
    ) || matches!(
        code.mnemonic(),
        Mnemonic::Sgdt | Mnemonic::Sidt | Mnemonic::Sldt | Mnemonic::Str
    )
}

fn required_features_for_sampled_code(code: Code) -> X86Features {
    match code {
        Code::D3NOW_Pavgusb_mm_mmm64
        | Code::D3NOW_Pf2id_mm_mmm64
        | Code::D3NOW_Pf2iw_mm_mmm64
        | Code::D3NOW_Pfacc_mm_mmm64
        | Code::D3NOW_Pfadd_mm_mmm64
        | Code::D3NOW_Pfcmpeq_mm_mmm64
        | Code::D3NOW_Pfcmpge_mm_mmm64
        | Code::D3NOW_Pfcmpgt_mm_mmm64
        | Code::D3NOW_Pfmax_mm_mmm64
        | Code::D3NOW_Pfmin_mm_mmm64
        | Code::D3NOW_Pfmul_mm_mmm64
        | Code::D3NOW_Pfnacc_mm_mmm64
        | Code::D3NOW_Pfpnacc_mm_mmm64
        | Code::D3NOW_Pfrcp_mm_mmm64
        | Code::D3NOW_Pfrcpit1_mm_mmm64
        | Code::D3NOW_Pfrcpit2_mm_mmm64
        | Code::D3NOW_Pfrsqit1_mm_mmm64
        | Code::D3NOW_Pfrsqrt_mm_mmm64
        | Code::D3NOW_Pfsub_mm_mmm64
        | Code::D3NOW_Pfsubr_mm_mmm64
        | Code::D3NOW_Pi2fd_mm_mmm64
        | Code::D3NOW_Pi2fw_mm_mmm64
        | Code::D3NOW_Pmulhrw_mm_mmm64
        | Code::D3NOW_Pswapd_mm_mmm64 => X86Features::THREE_DNOW,
        Code::Popcnt_r64_rm64 | Code::Popcnt_r32_rm32 | Code::Popcnt_r16_rm16 => {
            X86Features::POPCNT
        }
        Code::Lzcnt_r64_rm64 | Code::Lzcnt_r32_rm32 | Code::Lzcnt_r16_rm16 => X86Features::LZCNT,
        Code::Tzcnt_r64_rm64 | Code::Tzcnt_r32_rm32 | Code::Tzcnt_r16_rm16 => X86Features::BMI1,
        Code::Xgetbv => X86Features::XGETBV,
        Code::Aesimc_xmm_xmmm128
        | Code::Aesenc_xmm_xmmm128
        | Code::Aesenclast_xmm_xmmm128
        | Code::Aesdec_xmm_xmmm128
        | Code::Aesdeclast_xmm_xmmm128
        | Code::Aeskeygenassist_xmm_xmmm128_imm8 => X86Features::AES,
        Code::Pclmulqdq_xmm_xmmm128_imm8 => X86Features::PCLMULQDQ,
        _ if matches!(code.mnemonic(), Mnemonic::Vcvtph2ps | Mnemonic::Vcvtps2ph) => {
            X86Features::AVX | X86Features::F16C
        }
        _ if is_fma3_code(code) => X86Features::AVX | X86Features::FMA3,
        _ if is_avx256_single_code(code)
            || is_avx_compare_single_code(code)
            || is_avx_test_single_code(code)
            || is_avx_mxcsr_single_code(code)
            || is_avx_blendv_single_code(code)
            || is_avx_int_single_code(code)
            || is_avx_move_single_code(code) =>
        {
            X86Features::AVX
        }
        Code::Sha1nexte_xmm_xmmm128
        | Code::Sha1msg1_xmm_xmmm128
        | Code::Sha1msg2_xmm_xmmm128
        | Code::Sha1rnds4_xmm_xmmm128_imm8
        | Code::Sha256rnds2_xmm_xmmm128
        | Code::Sha256msg1_xmm_xmmm128
        | Code::Sha256msg2_xmm_xmmm128 => X86Features::SHA,
        Code::Rdfsbase_r32
        | Code::Rdfsbase_r64
        | Code::Rdgsbase_r32
        | Code::Rdgsbase_r64
        | Code::Wrfsbase_r32
        | Code::Wrfsbase_r64
        | Code::Wrgsbase_r32
        | Code::Wrgsbase_r64 => X86Features::FSGSBASE,
        Code::Umonitor_r16
        | Code::Umonitor_r32
        | Code::Umonitor_r64
        | Code::Umwait_r32
        | Code::Umwait_r64
        | Code::Tpause_r32
        | Code::Tpause_r64 => X86Features::WAITPKG,
        Code::Rdpid_r32 | Code::Rdpid_r64 => X86Features::RDPID,
        Code::Movbe_r16_m16
        | Code::Movbe_r32_m32
        | Code::Movbe_r64_m64
        | Code::Movbe_m16_r16
        | Code::Movbe_m32_r32
        | Code::Movbe_m64_r64 => X86Features::MOVBE,
        Code::Adcx_r64_rm64 | Code::Adcx_r32_rm32 | Code::Adox_r64_rm64 | Code::Adox_r32_rm32 => {
            X86Features::ADX
        }
        Code::VEX_Andn_r32_r32_rm32
        | Code::VEX_Andn_r64_r64_rm64
        | Code::VEX_Blsi_r32_rm32
        | Code::VEX_Blsi_r64_rm64
        | Code::VEX_Blsmsk_r32_rm32
        | Code::VEX_Blsmsk_r64_rm64
        | Code::VEX_Blsr_r32_rm32
        | Code::VEX_Blsr_r64_rm64
        | Code::VEX_Bextr_r32_rm32_r32
        | Code::VEX_Bextr_r64_rm64_r64 => X86Features::BMI1,
        Code::VEX_Pext_r32_r32_rm32
        | Code::VEX_Pext_r64_r64_rm64
        | Code::VEX_Pdep_r32_r32_rm32
        | Code::VEX_Pdep_r64_r64_rm64
        | Code::VEX_Mulx_r32_r32_rm32
        | Code::VEX_Mulx_r64_r64_rm64
        | Code::VEX_Bzhi_r32_rm32_r32
        | Code::VEX_Bzhi_r64_rm64_r64
        | Code::VEX_Shlx_r32_rm32_r32
        | Code::VEX_Shlx_r64_rm64_r64
        | Code::VEX_Rorx_r32_rm32_imm8
        | Code::VEX_Rorx_r64_rm64_imm8
        | Code::VEX_Sarx_r32_rm32_r32
        | Code::VEX_Sarx_r64_rm64_r64
        | Code::VEX_Shrx_r32_rm32_r32
        | Code::VEX_Shrx_r64_rm64_r64 => X86Features::BMI2,
        Code::Prefetchw_m8 => X86Features::PREFETCHW,
        Code::Prefetchwt1_m8 => X86Features::PREFETCHWT1,
        Code::Clflushopt_m8 => X86Features::CLFLUSHOPT,
        Code::Clwb_m8 => X86Features::CLWB,
        Code::Endbr64 => X86Features::CET_IBT,
        _ => X86Features::empty(),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ZeroCountSource {
    Imm0,
    Cl0,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ZeroCountShiftRotateOp {
    Rol,
    Ror,
    Rcl,
    Rcr,
    Shl,
    Shr,
    Sar,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ZeroCountDoubleShiftOp {
    Shld,
    Shrd,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ZeroCountWidth {
    W8,
    W16,
    W32,
    W64,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TemplateShape {
    RegisterForm,
    MemoryBaseForm,
    MemoryIndexedForm,
    MemoryIndexedLow8Form,
    MemoryAbsoluteForm,
}

impl TemplateShape {
    pub fn label(self) -> &'static str {
        match self {
            TemplateShape::RegisterForm => "register",
            TemplateShape::MemoryBaseForm => "memory-base",
            TemplateShape::MemoryIndexedForm => "memory-indexed",
            TemplateShape::MemoryIndexedLow8Form => "memory-indexed-low8",
            TemplateShape::MemoryAbsoluteForm => "memory-absolute",
        }
    }
}

const STANDARD_TEMPLATE_SHAPES: &[TemplateShape] = &[
    TemplateShape::RegisterForm,
    TemplateShape::MemoryBaseForm,
    TemplateShape::MemoryIndexedForm,
];
const LOW8_INDEXED_TEMPLATE_SHAPES: &[TemplateShape] = &[
    TemplateShape::RegisterForm,
    TemplateShape::MemoryBaseForm,
    TemplateShape::MemoryIndexedLow8Form,
];
const MEMORY_ONLY_TEMPLATE_SHAPES: &[TemplateShape] = &[
    TemplateShape::MemoryBaseForm,
    TemplateShape::MemoryIndexedForm,
];
const ABSOLUTE_MEMORY_TEMPLATE_SHAPES: &[TemplateShape] = &[TemplateShape::MemoryAbsoluteForm];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TemplateImmediateKind {
    Imm4M2z,
    Imm8,
    Imm8Const1,
    Imm8Sex16,
    Imm8Sex32,
    Imm8Sex64,
    Imm16,
    Imm32,
    Imm32Sex64,
    Imm64,
}

impl TemplateImmediateKind {
    pub fn label(self) -> &'static str {
        match self {
            TemplateImmediateKind::Imm4M2z => "imm4-m2z",
            TemplateImmediateKind::Imm8 => "imm8",
            TemplateImmediateKind::Imm8Const1 => "imm8-const1",
            TemplateImmediateKind::Imm8Sex16 => "imm8sex16",
            TemplateImmediateKind::Imm8Sex32 => "imm8sex32",
            TemplateImmediateKind::Imm8Sex64 => "imm8sex64",
            TemplateImmediateKind::Imm16 => "imm16",
            TemplateImmediateKind::Imm32 => "imm32",
            TemplateImmediateKind::Imm32Sex64 => "imm32sex64",
            TemplateImmediateKind::Imm64 => "imm64",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TemplateImmediateSpec {
    pub operand: u32,
    pub kind: TemplateImmediateKind,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TemplateRegisterVariant {
    RexLow8,
}

impl TemplateRegisterVariant {
    pub fn label(self) -> &'static str {
        match self {
            TemplateRegisterVariant::RexLow8 => "rex-low8",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TemplateRegisterSpec {
    pub operand: u32,
    pub variant: TemplateRegisterVariant,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TemplateFlagBucket {
    RelevantBitsClear,
    RelevantBitsSet,
}

impl TemplateFlagBucket {
    pub fn label(self) -> &'static str {
        match self {
            TemplateFlagBucket::RelevantBitsClear => "relevant-bits-clear",
            TemplateFlagBucket::RelevantBitsSet => "relevant-bits-set",
        }
    }
}

const TEMPLATE_FLAG_BUCKETS: &[TemplateFlagBucket] = &[
    TemplateFlagBucket::RelevantBitsClear,
    TemplateFlagBucket::RelevantBitsSet,
];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum TemplatePrefixForm {
    LockMemory,
}

impl TemplatePrefixForm {
    pub fn label(self) -> &'static str {
        match self {
            TemplatePrefixForm::LockMemory => "lock-memory",
        }
    }
}

const LOCK_MEMORY_TEMPLATE_PREFIX_FORMS: &[TemplatePrefixForm] = &[TemplatePrefixForm::LockMemory];

/// Generate a single random test case or short straight-line program.
pub fn covered_codes(available_features: X86Features) -> BTreeSet<Code> {
    let mut covered = BTreeSet::new();
    for (code, _) in all_templates(available_features) {
        covered.insert(code);
    }
    covered.extend(control_flow::covered_codes());
    covered.extend([
        Code::Mov_r64_imm64,
        Code::Mov_r64_rm64,
        Code::Mov_rm64_r64,
        Code::Add_rm64_r64,
        Code::Sub_rm64_r64,
        Code::Cmp_rm64_r64,
        Code::Test_rm64_r64,
        Code::Neg_rm64,
        Code::Not_rm64,
        Code::Or_rm64_imm32,
        Code::Xabort_imm8,
        Code::Xend,
        Code::Xtest,
        Code::Rdpkru,
        Code::Wrpkru,
        Code::Rol_rm8_imm8,
        Code::Rol_rm8_CL,
        Code::Rol_rm16_imm8,
        Code::Rol_rm16_CL,
        Code::Rol_rm32_imm8,
        Code::Rol_rm32_CL,
        Code::Rol_rm64_imm8,
        Code::Rol_rm64_CL,
        Code::Ror_rm8_imm8,
        Code::Ror_rm8_CL,
        Code::Ror_rm16_imm8,
        Code::Ror_rm16_CL,
        Code::Ror_rm32_imm8,
        Code::Ror_rm32_CL,
        Code::Ror_rm64_imm8,
        Code::Ror_rm64_CL,
        Code::Rcl_rm8_imm8,
        Code::Rcl_rm8_CL,
        Code::Rcl_rm16_imm8,
        Code::Rcl_rm16_CL,
        Code::Rcl_rm32_imm8,
        Code::Rcl_rm32_CL,
        Code::Rcl_rm64_imm8,
        Code::Rcl_rm64_CL,
        Code::Rcr_rm8_imm8,
        Code::Rcr_rm8_CL,
        Code::Rcr_rm16_imm8,
        Code::Rcr_rm16_CL,
        Code::Rcr_rm32_imm8,
        Code::Rcr_rm32_CL,
        Code::Rcr_rm64_imm8,
        Code::Rcr_rm64_CL,
        Code::Shl_rm8_imm8,
        Code::Shl_rm8_CL,
        Code::Shl_rm16_imm8,
        Code::Shl_rm16_CL,
        Code::Shl_rm32_imm8,
        Code::Shl_rm32_CL,
        Code::Shl_rm64_imm8,
        Code::Shl_rm64_CL,
        Code::Shr_rm8_imm8,
        Code::Shr_rm8_CL,
        Code::Shr_rm16_imm8,
        Code::Shr_rm16_CL,
        Code::Shr_rm32_imm8,
        Code::Shr_rm32_CL,
        Code::Shr_rm64_imm8,
        Code::Shr_rm64_CL,
        Code::Sar_rm8_imm8,
        Code::Sar_rm8_CL,
        Code::Sar_rm16_imm8,
        Code::Sar_rm16_CL,
        Code::Sar_rm32_imm8,
        Code::Sar_rm32_CL,
        Code::Sar_rm64_imm8,
        Code::Sar_rm64_CL,
        Code::Shld_rm16_r16_imm8,
        Code::Shld_rm16_r16_CL,
        Code::Shld_rm32_r32_imm8,
        Code::Shld_rm32_r32_CL,
        Code::Shld_rm64_r64_imm8,
        Code::Shld_rm64_r64_CL,
        Code::Shrd_rm16_r16_imm8,
        Code::Shrd_rm16_r16_CL,
        Code::Shrd_rm32_r32_imm8,
        Code::Shrd_rm32_r32_CL,
        Code::Shrd_rm64_r64_imm8,
        Code::Shrd_rm64_r64_CL,
    ]);
    covered.retain(|code| !is_host_environment_observable_code(*code));
    covered
}

pub fn template_codes(available_features: X86Features) -> BTreeSet<Code> {
    all_templates(available_features)
        .into_iter()
        .map(|(code, _)| code)
        .filter(|code| !is_host_environment_observable_code(*code))
        .collect()
}

pub fn deterministic_single_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
) -> Vec<GeneratedCase> {
    deterministic_single_cases_for_codes(
        rng,
        guest_mode,
        allow_memory,
        available_features,
        covered_codes(available_features),
    )
}

pub fn deterministic_single_cases_for_codes(
    _rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    codes: impl IntoIterator<Item = Code>,
) -> Vec<GeneratedCase> {
    let mut cases = Vec::new();
    for code in codes {
        if is_host_environment_observable_code(code) {
            continue;
        }
        if let Some(mut case) =
            stable_deterministic_case_for_code(guest_mode, allow_memory, available_features, code)
        {
            poison_narrow_register_upper_bits(&mut case);
            if let Some(inst) = case.instructions.first().cloned() {
                seed_implicit_string_addresses(&mut case, &inst);
            }
            cases.push(case);
        }
    }
    cases
}

fn poison_narrow_register_upper_bits(case: &mut GeneratedCase) {
    if case.request.guest_mode != GuestMode::X86_64 {
        return;
    }

    let mut address_registers = BTreeSet::new();
    for inst in &case.instructions {
        for register in [inst.memory_base(), inst.memory_index()] {
            if let Some(index) = request_gpr_index(register.full_register()) {
                address_registers.insert(index);
            }
        }
    }

    for inst in &case.instructions {
        for operand in 0..inst.op_count() {
            if inst.op_kind(operand) != OpKind::Register {
                continue;
            }
            let register = inst.op_register(operand);
            let upper = match register.size() {
                1 => 0xffff_ffff_ffff_ff00,
                2 => 0xffff_ffff_ffff_0000,
                4 => 0xffff_ffff_0000_0000,
                _ => continue,
            };
            let Some(index) = request_gpr_index(register.full_register()) else {
                continue;
            };
            if !address_registers.contains(&index) {
                case.request.gpr[index] |= upper;
            }
        }
    }
}

pub fn deterministic_lowering_hazard_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    allow_faults: bool,
) -> Vec<GeneratedCase> {
    let mut cases = Vec::new();
    cases.extend(build_wide_divide_cases(rng, guest_mode));
    if let Some(case) = build_multi_result_pressure_case(rng, guest_mode, X86Features::all_known())
    {
        cases.push(case);
    }
    if let Some(case) = build_targeted_flag_join_case(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_flag_join_signed_case(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_flag_join_parity_case(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_flag_join_overflow_case(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_flag_join_sbb_case(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_flag_join_cmov_case(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_lazy_flag_source_clobber_case(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_cmp_imm_source_clobber_case(rng, guest_mode) {
        cases.push(case);
    }
    cases.extend(build_segment_limit_cases(rng, guest_mode));
    cases.extend(build_x87_exception_delivery_cases(rng, guest_mode));
    if allow_memory {
        cases.extend(build_addr32_eip_relative_cases(rng, guest_mode));
    }
    if allow_faults {
        cases.extend(build_return_fault_cases(rng, guest_mode));
    }
    cases.extend(build_scalar_fp_condition_cases(rng, guest_mode));
    if allow_memory && let Some(case) = build_targeted_cmp_imm_return_case(rng, guest_mode) {
        cases.push(case);
    }
    if allow_memory && let Some(case) = build_targeted_rmw_exit_pf_source_case(rng, guest_mode) {
        cases.push(case);
    }
    if allow_memory && let Some(case) = build_targeted_exit_deferred_af_source_case(rng, guest_mode)
    {
        cases.push(case);
    }
    if allow_memory && let Some(case) = build_targeted_i386_stack_pair_restore_case(rng, guest_mode)
    {
        cases.push(case);
    }
    if allow_memory
        && allow_faults
        && let Some(case) = build_targeted_lazy_flag_fault_case(rng, guest_mode)
    {
        cases.push(case);
    }
    if allow_memory && allow_faults {
        cases.extend(build_faulting_rmw_flag_cases(rng, guest_mode));
    }
    if allow_memory {
        cases.extend(build_carry_rmw_edge_cases(rng, guest_mode));
        cases.extend(build_wide_flag_home_store_cases(rng, guest_mode));
    }
    if allow_memory && let Some(case) = build_targeted_setcc_address_matrix_case(rng, guest_mode) {
        cases.push(case);
    }
    if allow_memory
        && let Some(case) = build_targeted_indexed_setcc_address_matrix_case(rng, guest_mode)
    {
        cases.push(case);
    }
    if allow_memory
        && let Some(case) = build_targeted_negative_setcc_address_matrix_case(rng, guest_mode)
    {
        cases.push(case);
    }
    if allow_memory && let Some(case) = build_targeted_utf8_simd_count_case(rng, guest_mode) {
        cases.push(case);
    }
    if allow_memory && let Some(case) = build_targeted_string_store_liveness_case(rng, guest_mode) {
        cases.push(case);
    }
    if allow_memory {
        cases.extend(build_lods_rep_cases(rng, guest_mode));
    }
    if allow_memory {
        cases.extend(build_x87_environment_roundtrip_cases(rng, guest_mode));
    }
    if allow_memory && let Some(case) = build_targeted_simd_nul_scan_case(rng, guest_mode) {
        cases.push(case);
    }
    if allow_memory
        && let Some(case) = build_targeted_legacy_scalar_zero_width_case(rng, guest_mode)
    {
        cases.push(case);
    }
    if allow_memory
        && let Some(case) = build_targeted_special_base_setcc_address_matrix_case(rng, guest_mode)
    {
        cases.push(case);
    }
    if allow_memory && let Some(case) = build_targeted_address_helper_surface_case(rng, guest_mode)
    {
        cases.push(case);
    }
    if allow_memory && let Some(case) = build_subword_disp_case(rng, guest_mode) {
        cases.push(case);
    }
    if allow_faults && let Some(case) = build_targeted_no_base_rm_fault_case(rng, guest_mode) {
        cases.push(case);
    }
    if allow_faults {
        cases.extend(build_implicit_memory_fault_cases(rng, guest_mode));
    }
    if allow_memory && let Some(case) = build_targeted_gather_alias_case(rng, guest_mode) {
        cases.push(case);
    }
    cases.extend(deterministic_fma_sequence_cases(rng, guest_mode));
    cases
}

fn build_wide_divide_cases(rng: &mut impl Rng, guest_mode: GuestMode) -> Vec<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return Vec::new();
    }

    [
        (Code::Div_rm64, 0, 1, 2),
        (Code::Idiv_rm64, 0, 1, 4),
        (
            Code::Idiv_rm64,
            (-25_427_968_i64) as u64,
            u64::MAX,
            0x12_de00,
        ),
    ]
    .into_iter()
    .filter_map(|(code, rax, rdx, divisor)| {
        let instructions = vec![Instruction::with1(code, Register::R9).ok()?];
        let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
        let decoded = decode_program_for_mode(guest_mode, &encoded)?;
        let base = build_case(
            rng,
            decoded,
            &encoded,
            CaseKind::FocusedSequence,
            BuildOptions {
                guest_mode,
                memory_setup: MemorySetup::None,
                seed_frame_pointer: false,
            },
        )?;
        let mut request = base.request;
        request.gpr[request_gpr_index(Register::RAX)?] = rax;
        request.gpr[request_gpr_index(Register::RDX)?] = rdx;
        request.gpr[request_gpr_index(Register::R9)?] = divisor;
        rebuild_case_from_request(request, base.instructions, CaseKind::FocusedSequence)
    })
    .collect()
}

fn build_multi_result_pressure_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 || !available_features.contains(X86Features::BMI2) {
        return None;
    }

    let low_results = [
        Register::RAX,
        Register::RBX,
        Register::RCX,
        Register::RSI,
        Register::R8,
        Register::R9,
    ];
    let mut instructions = Vec::with_capacity(18);
    for &low in &low_results {
        instructions
            .push(Instruction::with3(Code::VEX_Mulx_r64_r64_rm64, Register::RDX, low, low).ok()?);
    }
    for &low in &low_results[1..] {
        instructions.push(Instruction::with2(Code::Xor_rm64_r64, Register::RAX, low).ok()?);
    }
    instructions.push(Instruction::with2(Code::Xor_rm64_r64, Register::RAX, Register::RDX).ok()?);
    for &register in &low_results[1..] {
        instructions.push(Instruction::with2(Code::Mov_r64_rm64, register, Register::RAX).ok()?);
    }
    instructions.push(Instruction::with2(Code::Mov_r64_rm64, Register::RDX, Register::RAX).ok()?);
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

fn build_x87_environment_roundtrip_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Vec<GeneratedCase> {
    let base = valid_mem_base_reg(guest_mode);
    [
        (Code::Fnstenv_m14byte, Code::Fldenv_m14byte),
        (Code::Fnstenv_m28byte, Code::Fldenv_m28byte),
    ]
    .into_iter()
    .filter(|&(store, load)| {
        code_is_available_in_guest_mode(store, guest_mode)
            && code_is_available_in_guest_mode(load, guest_mode)
    })
    .filter_map(|(store, load)| {
        let environment = MemoryOperand::with_base_displ(base, 0x80);
        let control = MemoryOperand::with_base_displ(base, 0xc0);
        let instructions = vec![
            Instruction::with1(store, environment).ok()?,
            Instruction::with1(load, environment).ok()?,
            Instruction::with1(Code::Fnstcw_m2byte, control).ok()?,
        ];
        let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
        let decoded = decode_program_for_mode(guest_mode, &encoded)?;
        let base_case = build_case(
            rng,
            decoded,
            &encoded,
            CaseKind::FocusedSequence,
            BuildOptions {
                guest_mode,
                memory_setup: MemorySetup::ReadWrite,
                seed_frame_pointer: false,
            },
        )?;
        let mut request = base_case.request;
        request.fp_control = random_valid_fp_control(rng);
        request.fp_status = random_fp_status(rng);
        seed_nonempty_x87_state(&mut request, rng, 3, 1.25);
        rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
    })
    .collect()
}

/// Exercise the immediate masks and lane shapes that are not represented by
/// the generic `imm8 = 0x12` instruction templates.  In particular, an
/// alternating mask can take a different lowering path from every other
/// mask, so hitting the opcode alone is not sufficient coverage.
pub fn deterministic_vpblendw_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    available_features: X86Features,
) -> Vec<GeneratedCase> {
    if !available_features.contains(X86Features::AVX) {
        return Vec::new();
    }

    let mut cases = Vec::new();
    for wide in [false, true] {
        for mask in [0x00_u8, 0x55, 0xaa, 0xff] {
            if let Some(case) = build_targeted_vpblendw_case(rng, guest_mode, wide, mask, false) {
                cases.push(case);
            }
        }

        // CEF commonly uses the third operand as the destination as well.
        // Keep the alias in the deterministic corpus so the source snapshot
        // and the blend operation are tested together.
        for mask in [0x55_u8, 0xaa] {
            if let Some(case) = build_targeted_vpblendw_case(rng, guest_mode, wide, mask, true) {
                cases.push(case);
            }
        }
    }
    cases
}

pub fn deterministic_gather_fault_cases(
    guest_mode: GuestMode,
    available_features: X86Features,
) -> Vec<GeneratedCase> {
    if !available_features.contains(X86Features::AVX) {
        return Vec::new();
    }

    let codes = [
        Code::VEX_Vpgatherdd_xmm_vm32x_xmm,
        Code::VEX_Vpgatherdd_ymm_vm32y_ymm,
        Code::VEX_Vpgatherdq_xmm_vm32x_xmm,
        Code::VEX_Vpgatherdq_ymm_vm32x_ymm,
        Code::VEX_Vpgatherqd_xmm_vm64x_xmm,
        Code::VEX_Vpgatherqd_xmm_vm64y_xmm,
        Code::VEX_Vpgatherqq_xmm_vm64x_xmm,
        Code::VEX_Vpgatherqq_ymm_vm64y_ymm,
        Code::VEX_Vgatherdps_xmm_vm32x_xmm,
        Code::VEX_Vgatherdps_ymm_vm32y_ymm,
        Code::VEX_Vgatherdpd_xmm_vm32x_xmm,
        Code::VEX_Vgatherdpd_ymm_vm32x_ymm,
        Code::VEX_Vgatherqps_xmm_vm64x_xmm,
        Code::VEX_Vgatherqps_xmm_vm64y_xmm,
        Code::VEX_Vgatherqpd_xmm_vm64x_xmm,
        Code::VEX_Vgatherqpd_ymm_vm64y_ymm,
    ];

    codes
        .into_iter()
        .flat_map(|code| {
            let Some(case) =
                stable_deterministic_case_for_code(guest_mode, true, available_features, code)
            else {
                return Vec::new();
            };
            let Some(&inst) = case.instructions.first() else {
                return Vec::new();
            };
            let Some((index_bytes, data_bytes)) = gather_lane_widths(inst.mnemonic()) else {
                return Vec::new();
            };
            let Some(base) = request_register_value(&case.request, inst.memory_base()) else {
                return Vec::new();
            };
            let displacement = inst.memory_displacement64();
            let scale = u64::from(inst.memory_index_scale());
            let invalid = case.request.mem_base + 0x20_0000;
            let Some(invalid_index) =
                gather_index_value(invalid, base, displacement, scale, index_bytes)
            else {
                return Vec::new();
            };

            let index_reg = inst.memory_index();
            let index = index_reg.number() as usize;
            let vector_bytes = if index_reg.is_ymm() { 32 } else { 16 };
            let mut first_fault = case.clone();
            for lane in 0..vector_bytes / index_bytes {
                write_vector_lane(
                    &mut first_fault.request,
                    index,
                    lane,
                    index_bytes,
                    invalid_index,
                );
            }

            let mut partial_fault = case;
            partial_fault.request.xmm[index] = [0; VECTOR_REG_SIZE];
            partial_fault.request.ymm_hi[index] = [0; VECTOR_REG_SIZE];
            let valid = partial_fault.request.mem_base + 0x400;
            let Some(valid_index) =
                gather_index_value(valid, base, displacement, scale, index_bytes)
            else {
                return Vec::new();
            };
            write_vector_lane(
                &mut partial_fault.request,
                index,
                0,
                index_bytes,
                valid_index,
            );
            write_vector_lane(
                &mut partial_fault.request,
                index,
                1,
                index_bytes,
                invalid_index,
            );
            let mask_reg = inst.op_register(2);
            let mask = mask_reg.number() as usize;
            partial_fault.request.xmm[mask] = [0; VECTOR_REG_SIZE];
            partial_fault.request.ymm_hi[mask] = [0; VECTOR_REG_SIZE];
            write_vector_lane(&mut partial_fault.request, mask, 0, data_bytes, u64::MAX);
            write_vector_lane(&mut partial_fault.request, mask, 1, data_bytes, u64::MAX);

            [
                rebuild_case_from_request(
                    first_fault.request,
                    first_fault.instructions,
                    CaseKind::FocusedSequence,
                ),
                rebuild_case_from_request(
                    partial_fault.request,
                    partial_fault.instructions,
                    CaseKind::FocusedSequence,
                ),
            ]
            .into_iter()
            .flatten()
            .collect()
        })
        .collect()
}

fn gather_index_value(
    target: u64,
    base: u64,
    displacement: u64,
    scale: u64,
    index_bytes: usize,
) -> Option<u64> {
    let displacement = i128::from(displacement as i64);
    let delta = i128::from(target) - i128::from(base) - displacement;
    let scale = i128::from(scale);
    if delta % scale != 0 {
        return None;
    }
    let index = delta / scale;
    match index_bytes {
        4 => i32::try_from(index).ok().map(|value| value as u32 as u64),
        8 => i64::try_from(index).ok().map(|value| value as u64),
        _ => None,
    }
}

const REDUCED_VECTOR_IMMEDIATE_VALUES: &[u8] = &[0x00, 0xff];

/// Generate structured immediate-value cases for the complete VEX vector
/// family.  The ordinary templates use one representative immediate, which
/// is not enough for lane selectors, shuffle controls, or saturating shifts.
/// `opcode_filter` is used by focused campaigns; without it, the normal
/// prelude only takes the cheap boundary pair and `--hit-audit` expands it.
pub fn deterministic_vector_immediate_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    available_features: X86Features,
    opcode_filter: Option<&str>,
    exhaustive: bool,
) -> Vec<GeneratedCase> {
    let mut codes = BTreeSet::new();
    for code in Code::values() {
        let name = format!("{code:?}").to_ascii_lowercase();
        if !backend_aarch64::introspection::is_supported_code(code)
            || !name.starts_with("vex_")
            || !(name.contains("_xmm") || name.contains("_ymm"))
            || immediate8_operand(code).is_none()
        {
            continue;
        }
        if matches!(
            code,
            Code::VEX_Vpblendw_xmm_xmm_xmmm128_imm8 | Code::VEX_Vpblendw_ymm_ymm_ymmm256_imm8
        ) {
            continue;
        }
        if let Some(filter) = opcode_filter
            && !name.contains(&filter.to_ascii_lowercase())
        {
            continue;
        }
        codes.insert(code);
    }
    for &code in LEGACY_SSE_COMPARE_SINGLE_CODES
        .iter()
        .chain(AESNI_IMM8_SINGLE_CODES)
        .chain(SHA_IMM8_SINGLE_CODES)
        .chain(PCLMUL_SINGLE_CODES)
        .chain(MMX_IMM8_SINGLE_CODES)
    {
        let name = format!("{code:?}").to_ascii_lowercase();
        if backend_aarch64::introspection::is_supported_code(code)
            && opcode_filter.is_none_or(|filter| name.contains(&filter.to_ascii_lowercase()))
        {
            codes.insert(code);
        }
    }

    let mut cases = Vec::new();
    for code in codes {
        if !code_is_available_in_guest_mode(code, guest_mode)
            || !available_features.contains(required_features_for_sampled_code(code))
        {
            continue;
        }
        let values = if exhaustive {
            vector_immediate_values(code)
        } else {
            REDUCED_VECTOR_IMMEDIATE_VALUES
        };
        for (index, &value) in values.iter().enumerate() {
            if let Some(case) =
                build_vector_immediate_case(rng, guest_mode, code, value, None, false)
            {
                cases.push(case);
            }

            // Focused campaigns cross every semantic control with a memory
            // source.  The ordinary prelude keeps this bounded and adds one
            // representative memory source below instead.
            if exhaustive
                && opcode_filter.is_some()
                && let Some(case) = build_vector_immediate_case(
                    rng,
                    guest_mode,
                    code,
                    value,
                    Some(TemplateShape::MemoryBaseForm),
                    false,
                )
            {
                cases.push(case);
            }

            if index + 1 != values.len() {
                continue;
            }
            if !(exhaustive && opcode_filter.is_some())
                && let Some(case) = build_vector_immediate_case(
                    rng,
                    guest_mode,
                    code,
                    value,
                    Some(TemplateShape::MemoryBaseForm),
                    false,
                )
            {
                cases.push(case);
            }
            if let Some(case) = build_vector_immediate_case(
                rng,
                guest_mode,
                code,
                value,
                Some(TemplateShape::MemoryIndexedForm),
                false,
            ) {
                cases.push(case);
            }
            if let Some(case) =
                build_vector_immediate_case(rng, guest_mode, code, value, None, true)
            {
                cases.push(case);
            }
        }
    }
    cases
}

fn immediate8_operand(code: Code) -> Option<u32> {
    code.op_code()
        .op_kinds()
        .iter()
        .position(|kind| *kind == OpCodeOperandKind::imm8)
        .map(|operand| operand as u32)
}

fn vector_immediate_values(code: Code) -> &'static [u8] {
    const SHUFFLE_MASKS: &[u8] = &[0x00, 0x01, 0x1b, 0x4e, 0xa5, 0xe4, 0xff];
    const BYTE_OFFSETS: &[u8] = &[0x00, 0x01, 0x07, 0x08, 0x0f, 0x10, 0x1f, 0x20, 0xff];
    const SHIFT_COUNTS: &[u8] = &[0x00, 0x01, 0x07, 0x08, 0x0f, 0x10, 0x1f, 0x20, 0x3f, 0xff];
    const COMPARE_PREDICATES: &[u8] = &[0x00, 0x01, 0x02, 0x03, 0x07, 0x08, 0x0f, 0xff];
    const LANE_SELECTORS: &[u8] = &[0x00, 0x01, 0x02, 0x03, 0x04, 0x07, 0x08, 0x0f, 0xff];
    const PERMUTE_HALVES: &[u8] = &[0x00, 0x01, 0x20, 0x31, 0x80, 0x81, 0x88, 0x8f, 0xff];
    const ROUND_CONTROLS: &[u8] = &[0x00, 0x01, 0x04, 0x08, 0x0f, 0xff];
    const CRYPTO_CONTROLS: &[u8] = &[0x00, 0x01, 0x10, 0x11, 0x80, 0x90, 0xff];

    let name = format!("{code:?}").to_ascii_lowercase();
    if name.contains("palignr") {
        BYTE_OFFSETS
    } else if name.contains("perm2") {
        PERMUTE_HALVES
    } else if name.contains("cmpp") || name.contains("cmps") {
        COMPARE_PREDICATES
    } else if name.contains("round") {
        ROUND_CONTROLS
    } else if name.contains("pclmul") || name.contains("sha1rnds") {
        CRYPTO_CONTROLS
    } else if name.contains("psll")
        || name.contains("psrl")
        || name.contains("psra")
        || name.contains("shift")
    {
        SHIFT_COUNTS
    } else if name.contains("pins") || name.contains("pextr") || name.contains("insert") {
        LANE_SELECTORS
    } else {
        SHUFFLE_MASKS
    }
}

fn build_vector_immediate_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    code: Code,
    immediate: u8,
    shape: Option<TemplateShape>,
    alias_source: bool,
) -> Option<GeneratedCase> {
    let operand = immediate8_operand(code)?;
    let mut inst = sample_generic_instruction_for_mode(code, guest_mode)?;
    if let Some(shape) = shape {
        TemplateOperandSpec::for_code(code)?.apply_shape(&mut inst, guest_mode, code, shape)?;
    }
    if alias_source && !alias_vector_source_with_destination(&mut inst, operand) {
        return None;
    }
    inst.set_immediate_u64(operand, u64::from(immediate));
    if !sample_roundtrips_as(code, guest_mode, &inst) {
        return None;
    }

    let mut case = build_single_case_from_inst(rng, guest_mode, inst, true)?;
    if let Some(index) = request_gpr_index(inst.memory_index()) {
        // Keep this non-fault corpus valid for legacy aligned vector loads
        // while still exercising a real indexed address.
        case.request.gpr[index] = 0x20;
    }
    seed_vector_immediate_inputs(&mut case.request, code);
    // Keep the immediate-value corpus focused on data-path semantics.  MXCSR
    // exception delivery has its own targeted corpus; leaving the random
    // exception masks here turns an ordinary compare into an accidental SIGFPE.
    case.request.mxcsr = DEFAULT_MXCSR;
    rebuild_case_from_request(case.request, case.instructions, CaseKind::FocusedSequence)
}

fn alias_vector_source_with_destination(inst: &mut Instruction, immediate_operand: u32) -> bool {
    if inst.op0_kind() != OpKind::Register {
        return false;
    }
    let dst = inst.op0_register();
    if !(dst.is_xmm() || dst.is_ymm()) {
        return false;
    }

    for operand in (1..inst.op_count()).rev() {
        if operand == immediate_operand || inst.op_kind(operand) != OpKind::Register {
            continue;
        }
        let src = inst.op_register(operand);
        if (dst.is_xmm() && src.is_xmm()) || (dst.is_ymm() && src.is_ymm()) {
            inst.set_op_register(operand, dst);
            return true;
        }
    }
    false
}

fn seed_vector_immediate_inputs(request: &mut TestRequest, code: Code) {
    let register_count = if request.guest_mode == GuestMode::X86 {
        8
    } else {
        16
    };
    for index in 0..register_count {
        for (lane, byte) in request.xmm[index].iter_mut().enumerate() {
            *byte = (index as u8)
                .wrapping_mul(0x31)
                .wrapping_add((lane as u8).wrapping_mul(0x17))
                ^ 0x5a;
        }
        for (lane, byte) in request.ymm_hi[index].iter_mut().enumerate() {
            *byte = (index as u8)
                .wrapping_mul(0x4d)
                .wrapping_add((lane as u8).wrapping_mul(0x23))
                ^ 0xa5;
        }
    }
    for (offset, byte) in request.mem_init.iter_mut().enumerate() {
        *byte = (offset as u8).wrapping_mul(0x1d) ^ 0xc3;
    }
    seed_fp_compare_inputs(request, code);
    seed_fp_round_inputs(request, code);
    refresh_stack_init(request);
}

fn seed_fp_compare_inputs(request: &mut TestRequest, code: Code) {
    let name = format!("{code:?}").to_ascii_lowercase();
    if name.contains("cmpps") || name.contains("cmpss") {
        for index in 0..request.xmm.len() {
            let payload = index as u32 + 1;
            write_f32_lanes(
                &mut request.xmm[index],
                &[
                    (index as f32 + 1.0).to_bits(),
                    0x7fc0_0000 | payload,
                    0x7f80_0000 | payload,
                    payload,
                ],
            );
            write_f32_lanes(
                &mut request.ymm_hi[index],
                &[
                    0x7f80_0100 | payload,
                    (-(index as f32) - 1.0).to_bits(),
                    0xffc0_0000 | payload,
                    0x8000_0000 | payload,
                ],
            );
        }
        seed_u32_memory_pattern(request, &[1.0_f32.to_bits(), 0x7fc0_0001, 0x7f80_0001, 1]);
    } else if name.contains("cmppd") || name.contains("cmpsd") {
        for index in 0..request.xmm.len() {
            let payload = index as u64 + 1;
            write_f64_lanes(
                &mut request.xmm[index],
                &[
                    0x7ff8_0000_0000_0000 | payload,
                    0x7ff0_0000_0000_0000 | payload,
                ],
            );
            write_f64_lanes(
                &mut request.ymm_hi[index],
                &[
                    (index as f64 + 1.0).to_bits(),
                    0xfff0_0000_0000_0000 | payload,
                ],
            );
        }
        seed_u64_memory_pattern(request, &[1.0_f64.to_bits(), 0x7ff0_0000_0000_0001]);
    }
}

fn seed_fp_round_inputs(request: &mut TestRequest, code: Code) {
    let name = format!("{code:?}").to_ascii_lowercase();
    if name.contains("roundps") || name.contains("roundss") {
        for index in 0..request.xmm.len() {
            let base = index as f32 * 2.0;
            write_f32_lanes(
                &mut request.xmm[index],
                &[
                    (base + 1.5).to_bits(),
                    (-base - 1.5).to_bits(),
                    (base + 1.25).to_bits(),
                    (-base - 1.75).to_bits(),
                ],
            );
            write_f32_lanes(
                &mut request.ymm_hi[index],
                &[
                    (base + 0.5).to_bits(),
                    (-base - 0.5).to_bits(),
                    0.0_f32.to_bits(),
                    (-0.0_f32).to_bits(),
                ],
            );
        }
        seed_u32_memory_pattern(
            request,
            &[
                1.5_f32.to_bits(),
                (-1.5_f32).to_bits(),
                1.25_f32.to_bits(),
                (-1.75_f32).to_bits(),
            ],
        );
    } else if name.contains("roundpd") || name.contains("roundsd") {
        for index in 0..request.xmm.len() {
            let base = index as f64 * 2.0;
            write_f64_lanes(
                &mut request.xmm[index],
                &[(base + 1.5).to_bits(), (-base - 1.5).to_bits()],
            );
            write_f64_lanes(
                &mut request.ymm_hi[index],
                &[(base + 0.5).to_bits(), (-base - 0.5).to_bits()],
            );
        }
        seed_u64_memory_pattern(request, &[1.5_f64.to_bits(), (-1.5_f64).to_bits()]);
    }
}

fn seed_u32_memory_pattern(request: &mut TestRequest, lanes: &[u32]) {
    for (index, chunk) in request.mem_init.chunks_mut(4).enumerate() {
        let bytes = lanes[index % lanes.len()].to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
}

fn seed_u64_memory_pattern(request: &mut TestRequest, lanes: &[u64]) {
    for (index, chunk) in request.mem_init.chunks_mut(8).enumerate() {
        let bytes = lanes[index % lanes.len()].to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
}

fn build_targeted_vpblendw_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    wide: bool,
    mask: u8,
    src2_aliases_dst: bool,
) -> Option<GeneratedCase> {
    let (code, dst, src1, src2) = if wide {
        (
            Code::VEX_Vpblendw_ymm_ymm_ymmm256_imm8,
            Register::YMM2,
            Register::YMM6,
            if src2_aliases_dst {
                Register::YMM2
            } else {
                Register::YMM3
            },
        )
    } else {
        (
            Code::VEX_Vpblendw_xmm_xmm_xmmm128_imm8,
            Register::XMM2,
            Register::XMM6,
            if src2_aliases_dst {
                Register::XMM2
            } else {
                Register::XMM3
            },
        )
    };
    let inst = Instruction::with4(code, dst, src1, src2, i32::from(mask)).ok()?;
    let encoded = encode_generated_instructions_for_mode(guest_mode, &[inst])?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut request = build_request_for_mode(rng, &encoded, MemorySetup::None, guest_mode);
    request.gpr[4] = guest_rsp(guest_mode);

    let src1_words = [
        0x1100, 0x1111, 0x1102, 0x1113, 0x1104, 0x1115, 0x1106, 0x1117,
    ];
    let src2_words = [
        0x2200, 0x2221, 0x2202, 0x2223, 0x2204, 0x2225, 0x2206, 0x2227,
    ];
    set_u16_vector(&mut request, src1, src1_words, wide);
    if src2_aliases_dst {
        set_u16_vector(&mut request, dst, src2_words, wide);
    } else {
        set_u16_vector(&mut request, src2, src2_words, wide);
        set_u16_vector(&mut request, dst, [0xcccc; 8], wide);
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(&mut request, decoded, &encoded, CaseKind::FocusedSequence)
}

fn set_u16_vector(request: &mut TestRequest, register: Register, words: [u16; 8], wide: bool) {
    let index = if register.is_xmm() || register.is_ymm() {
        register.number() as usize
    } else {
        unreachable!("VPBLENDW test uses an XMM/YMM register")
    };
    write_u16_lanes(&mut request.xmm[index], &words[..4]);
    if wide {
        write_u16_lanes(&mut request.ymm_hi[index], &words[4..]);
    } else {
        request.ymm_hi[index] = [0; VECTOR_REG_SIZE];
    }
}

fn write_u16_lanes(dst: &mut [u8; VECTOR_REG_SIZE], lanes: &[u16]) {
    for (index, value) in lanes.iter().enumerate() {
        let offset = index * core::mem::size_of::<u16>();
        dst[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
}

fn build_targeted_gather_alias_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    let gather =
        MemoryOperand::with_base_index_scale_displ_size(Register::R8, Register::YMM0, 4, 0, 0);
    let instructions = vec![
        Instruction::with3(
            Code::VEX_Vpxor_xmm_xmm_xmmm128,
            Register::XMM8,
            Register::XMM8,
            Register::XMM8,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vpcmpeqd_ymm_ymm_ymmm256,
            Register::YMM9,
            Register::YMM9,
            Register::YMM9,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vpgatherdd_ymm_vm32y_ymm,
            Register::YMM8,
            gather,
            Register::YMM9,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vpxor_xmm_xmm_xmmm128,
            Register::XMM0,
            Register::XMM0,
            Register::XMM0,
        )
        .ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut request = build_request_for_mode(rng, &encoded, MemorySetup::ReadWrite, guest_mode);
    request.gpr[4] = guest_rsp(guest_mode);
    request.gpr[8] = request.mem_base;
    for (lane, index) in (0_u32..8).enumerate() {
        let bytes = index.to_le_bytes();
        let half = if lane < 4 {
            &mut request.xmm[0]
        } else {
            &mut request.ymm_hi[0]
        };
        let offset = (lane & 3) * 4;
        half[offset..offset + 4].copy_from_slice(&bytes);
    }
    for (index, chunk) in request.mem_init[..32].chunks_exact_mut(4).enumerate() {
        let value = 0xa55a_3cc3_u32 ^ (index as u32).wrapping_mul(0x0101_0101);
        chunk.copy_from_slice(&value.to_le_bytes());
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(&mut request, decoded, &encoded, CaseKind::FocusedSequence)
}

/// CEF-style FMA chains that keep the destination live across adjacent vector
/// operations. Single-op coverage cannot exercise the source snapshots needed
/// by these VEX three-operand sequences.
pub fn deterministic_fma_sequence_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Vec<GeneratedCase> {
    let mut cases = Vec::new();
    if let Some(case) = build_targeted_fma_color_chain(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_fma_color_memory_chain(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_fma_addsub_chain(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_fma_high_register_memory_chain(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_fma_high_register_memory_loop(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_fma_indirect_thunk_chain(rng, guest_mode) {
        cases.push(case);
    }
    if let Some(case) = build_targeted_cef_fma_transform_kernel(rng, guest_mode) {
        cases.push(case);
    }
    cases
}

pub fn deterministic_simd_exception_hazard_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_faults: bool,
    available_features: X86Features,
) -> Vec<GeneratedCase> {
    let mut cases = Vec::new();
    for code in packed_fp_to_int_exception_codes(available_features) {
        for mxcsr in packed_fp_to_int_exception_mxcsr_values(allow_faults) {
            if let Some(case) = build_packed_fp_to_int_exception_case(rng, guest_mode, code, mxcsr)
            {
                cases.push(case);
            }
        }
    }
    for code in simd_fp_exception_codes(available_features) {
        for mxcsr in simd_fp_exception_mxcsr_values(allow_faults) {
            for &predicate in simd_fp_exception_predicates(code) {
                if let Some(case) =
                    build_simd_fp_exception_case(rng, guest_mode, code, mxcsr, false, predicate)
                {
                    cases.push(case);
                }
                if let Some(case) =
                    build_simd_fp_exception_case(rng, guest_mode, code, mxcsr, true, predicate)
                {
                    cases.push(case);
                }
            }
        }
    }
    if available_features.contains(X86Features::AVX | X86Features::FMA3) {
        if let Some(case) = build_fma_exception_priority_case(rng, guest_mode, DEFAULT_MXCSR) {
            cases.push(case);
        }
        if allow_faults
            && let Some(case) = build_fma_exception_priority_case(
                rng,
                guest_mode,
                DEFAULT_MXCSR & !MXCSR_INVALID_EXCEPTION_MASK,
            )
        {
            cases.push(case);
        }
    }
    cases
}

fn build_fma_exception_priority_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    mxcsr: u32,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }
    let inst = Instruction::with3(
        Code::VEX_Vfnmadd213ps_ymm_ymm_ymmm256,
        Register::YMM0,
        Register::YMM1,
        Register::YMM2,
    )
    .ok()?;
    let encoded = encode_generated_instructions_for_mode(guest_mode, &[inst])?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut request = build_request_for_mode(rng, &encoded, MemorySetup::None, guest_mode);
    request.gpr[4] = guest_rsp(guest_mode);
    request.mxcsr = mxcsr;
    request.xmm[0] = [0; VECTOR_REG_SIZE];
    request.ymm_hi[0] = [0; VECTOR_REG_SIZE];
    request.xmm[1] = [0; VECTOR_REG_SIZE];
    request.ymm_hi[1] = [0; VECTOR_REG_SIZE];
    request.xmm[2] = [0; VECTOR_REG_SIZE];
    request.ymm_hi[2] = [0; VECTOR_REG_SIZE];

    // Lane 0 raises invalid from an sNaN. Lane 1 independently overflows.
    // An unmasked invalid suppresses the lower-priority overflow status.
    write_vector_lane(&mut request, 0, 0, 4, 1.0_f32.to_bits().into());
    write_vector_lane(&mut request, 1, 0, 4, 0x7f80_0001);
    write_vector_lane(&mut request, 0, 1, 4, f32::MAX.to_bits().into());
    write_vector_lane(&mut request, 1, 1, 4, f32::MAX.to_bits().into());
    refresh_stack_init(&mut request);
    finalize_case_from_request(&mut request, decoded, &encoded, CaseKind::FocusedSequence)
}

pub fn deterministic_lock_prefix_hazard_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_faults: bool,
) -> Vec<GeneratedCase> {
    if !allow_faults {
        return Vec::new();
    }

    build_invalid_lock_prefix_hazard_cases(rng, guest_mode)
}

pub fn coverage_guided_case_for_code(
    rng: &mut impl Rng,
    options: GenerateOptions,
    available_features: X86Features,
    code: Code,
) -> Option<GeneratedCase> {
    if is_host_environment_observable_code(code) {
        return None;
    }

    let base = stable_deterministic_case_for_code(
        options.guest_mode,
        options.allow_memory,
        available_features,
        code,
    )?;
    if base.instructions.len() > options.max_insts {
        return (base.instructions.len() >= options.min_insts)
            .then(|| {
                rebuild_case_from_request(base.request, base.instructions, CaseKind::CoverageGuided)
            })
            .flatten();
    }

    let min_len = options.min_insts.max(base.instructions.len());
    let target_len = rng.random_range(min_len..=options.max_insts);
    if target_len == base.instructions.len() {
        return rebuild_case_from_request(
            base.request,
            base.instructions,
            CaseKind::CoverageGuided,
        );
    }

    build_suffixed_case(
        rng,
        available_features,
        target_len,
        base,
        CaseKind::CoverageGuided,
    )
    .or_else(|| {
        let base = stable_deterministic_case_for_code(
            options.guest_mode,
            options.allow_memory,
            available_features,
            code,
        )?;
        rebuild_case_from_request(base.request, base.instructions, CaseKind::CoverageGuided)
    })
}

pub fn can_generate_deterministic_case(
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    code: Code,
) -> bool {
    if is_host_environment_observable_code(code) {
        return false;
    }

    stable_deterministic_case_for_code(guest_mode, allow_memory, available_features, code).is_some()
}

fn stable_deterministic_case_for_code(
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    code: Code,
) -> Option<GeneratedCase> {
    for attempt in 0..32u64 {
        let mut rng = StdRng::seed_from_u64(
            0x6d2d_f7c3_54c1_9a5e ^ code as u64 ^ (attempt << 48) ^ ((guest_mode as u64) << 40),
        );
        if let Some(case) = deterministic_case_for_code(
            &mut rng,
            guest_mode,
            allow_memory,
            available_features,
            code,
        ) {
            return Some(case);
        }
    }

    None
}

fn deterministic_case_for_code(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    code: Code,
) -> Option<GeneratedCase> {
    if !code_is_available_in_guest_mode(code, guest_mode) {
        return None;
    }

    let required_features = required_features_for_sampled_code(code);
    if !available_features.contains(required_features) {
        return None;
    }
    if TARGETED_X87_OBSERVABLE_CODES.contains(&code)
        && let Some(case) = build_targeted_x87_observable_case(rng, guest_mode, allow_memory)
        && requested_code_matches_program(code, &case.instructions)
    {
        return Some(case);
    }
    if TARGETED_X87_STATEFUL_CODES.contains(&code)
        && let Some(case) = build_seeded_x87_state_case(rng, guest_mode, allow_memory)
        && requested_code_matches_program(code, &case.instructions)
    {
        return Some(case);
    }
    if TARGETED_X87_INTERNAL_CODES.contains(&code)
        && let Some(case) = build_seeded_x87_internal_case_for_code(rng, guest_mode, code)
        && requested_code_matches_program(code, &case.instructions)
    {
        return Some(case);
    }
    if TARGETED_X87_CONTROL_CODES.contains(&code)
        && let Some(case) =
            build_targeted_x87_control_case_for_code(rng, guest_mode, allow_memory, code)
        && requested_code_matches_program(code, &case.instructions)
    {
        return Some(case);
    }
    if TARGETED_LEGACY_SIMD_DIRTY_COPY_CODES.contains(&code)
        && let Some(case) =
            build_targeted_legacy_simd_dirty_copy_case(rng, guest_mode, allow_memory)
        && requested_code_matches_program(code, &case.instructions)
    {
        return Some(case);
    }
    if TARGETED_IN_PLACE_MIN_POSITION_CODES.contains(&code)
        && let Some(case) = build_targeted_in_place_min_position_case(rng, guest_mode)
        && requested_code_matches_program(code, &case.instructions)
    {
        return Some(case);
    }
    if TARGETED_LEGACY_SCALAR_ZERO_WIDTH_CODES.contains(&code)
        && let Some(case) = build_targeted_legacy_scalar_zero_width_case(rng, guest_mode)
        && requested_code_matches_program(code, &case.instructions)
    {
        return Some(case);
    }
    for &prefix in required_template_prefix_forms(code) {
        if let Some(case) =
            build_template_prefix_case_for_code(rng, guest_mode, code, prefix, allow_memory)
            && requested_code_matches_program(code, &case.instructions)
        {
            return Some(case);
        }
    }
    if let Some(case) = deterministic_template_case_for_code(
        rng,
        guest_mode,
        allow_memory,
        available_features,
        code,
    ) {
        return Some(case);
    }

    if let Some(case) = control_flow::deterministic_case_for_code(guest_mode, rng, code) {
        if requested_code_matches_program(code, &case.instructions) {
            return Some(case);
        }
    }

    if guest_mode == GuestMode::X86
        && let Some(inst) = deterministic_x86_instruction_for_code(rng, code)
    {
        let case = build_single_case_from_inst(rng, guest_mode, inst, allow_memory)?;
        if requested_code_matches_program(code, &case.instructions) {
            return Some(case);
        }
    }

    if let Some(inst) = sample_excluded_instruction(code) {
        let case = build_single_case_from_inst(rng, guest_mode, inst, allow_memory)?;
        if requested_code_matches_program(code, &case.instructions) {
            return Some(case);
        }
    }

    if let Some(inst) = sample_generic_instruction_for_mode(code, guest_mode) {
        let case = build_single_case_from_inst(rng, guest_mode, inst, allow_memory)?;
        if requested_code_matches_program(code, &case.instructions) {
            return Some(case);
        }
    }

    None
}

fn deterministic_template_case_for_code(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    code: Code,
) -> Option<GeneratedCase> {
    if guest_mode == GuestMode::X86 && code == Code::Shrd_rm16_r16_CL {
        let encoded = [0x66, 0x0F, 0xAD, 0xD8];
        let decoded = decode_program_for_mode(guest_mode, &encoded)?;
        let mut case = build_case(
            rng,
            decoded,
            &encoded,
            CaseKind::Single,
            BuildOptions {
                guest_mode,
                memory_setup: MemorySetup::None,
                seed_frame_pointer: false,
            },
        )?;
        case.request.gpr[1] = (case.request.gpr[1] & !0xff) | 1;
        if requested_code_matches_program(code, &case.instructions) {
            return Some(case);
        }
    }

    if guest_mode == GuestMode::X86
        && let Some(inst) = deterministic_x86_crypto_template_inst(code)
        && let Some(case) = build_single_case_from_inst(rng, guest_mode, inst, allow_memory)
        && requested_code_matches_program(code, &case.instructions)
    {
        return Some(case);
    }

    let builders = all_templates(available_features)
        .into_iter()
        .filter_map(|(candidate, builder)| (candidate == code).then_some(builder))
        .collect::<Vec<_>>();
    if builders.is_empty() {
        return None;
    }
    let mut local_rng = StdRng::seed_from_u64(0x93c4_fa27_d6b1_045d ^ code as u64);

    for _ in 0..32 {
        for builder in &builders {
            let inst = builder(&mut local_rng, code);
            if let Some(case) = build_single_case_from_inst(rng, guest_mode, inst, allow_memory)
                && requested_code_matches_program(code, &case.instructions)
            {
                return Some(case);
            }
        }
    }

    None
}

fn deterministic_x86_crypto_template_inst(code: Code) -> Option<Instruction> {
    if AESNI_SINGLE_CODES.contains(&code) || SHA_BINARY_SINGLE_CODES.contains(&code) {
        return Instruction::with2(
            code,
            Register::XMM0,
            MemoryOperand::with_base(VALID_MEM_BASE_REG_X86),
        )
        .ok();
    }
    if AESNI_IMM8_SINGLE_CODES.contains(&code) {
        return Instruction::with3(
            code,
            Register::XMM0,
            MemoryOperand::with_base(VALID_MEM_BASE_REG_X86),
            0x01,
        )
        .ok();
    }
    if SHA_IMM8_SINGLE_CODES.contains(&code) {
        return Instruction::with3(
            code,
            Register::XMM0,
            MemoryOperand::with_base(VALID_MEM_BASE_REG_X86),
            SHA1RNDS4_NONCANONICAL_IMM8S[0],
        )
        .ok();
    }
    if PCLMUL_SINGLE_CODES.contains(&code) {
        return Instruction::with3(
            code,
            Register::XMM0,
            MemoryOperand::with_base(VALID_MEM_BASE_REG_X86),
            PCLMULQDQ_NONCANONICAL_IMM8S[0],
        )
        .ok();
    }
    None
}

fn requested_code_matches_program(code: Code, instructions: &[Instruction]) -> bool {
    if instructions.iter().any(|inst| inst.code() == code) {
        return true;
    }

    let canonical = match code {
        Code::Fstcw_m2byte => Some(Code::Fnstcw_m2byte),
        Code::Fstenv_m14byte => Some(Code::Fnstenv_m14byte),
        Code::Fstenv_m28byte => Some(Code::Fnstenv_m28byte),
        Code::Fsave_m94byte => Some(Code::Fnsave_m94byte),
        Code::Fsave_m108byte => Some(Code::Fnsave_m108byte),
        Code::Fstsw_m2byte => Some(Code::Fnstsw_m2byte),
        Code::Fstsw_AX => Some(Code::Fnstsw_AX),
        Code::Fclex => Some(Code::Fnclex),
        Code::Finit => Some(Code::Fninit),
        _ => None,
    };

    canonical.is_some_and(|canonical_code| {
        instructions
            .windows(2)
            .any(|pair| pair[0].code() == Code::Wait && pair[1].code() == canonical_code)
    })
}

pub fn sample_instructions_for_inspect(
    code: Code,
    available_features: X86Features,
) -> Option<Vec<Instruction>> {
    if let Some(inst) = sample_template_instruction(code, available_features) {
        return Some(vec![inst]);
    }
    if let Some(instructions) = control_flow::sample_instructions_for_inspect(code) {
        return Some(instructions);
    }
    if let Some(inst) = sample_excluded_instruction(code) {
        return Some(vec![inst]);
    }
    sample_generic_instruction_for_mode(code, GuestMode::X86_64).map(|inst| vec![inst])
}

fn sample_template_instruction(code: Code, available_features: X86Features) -> Option<Instruction> {
    let builders = all_templates(available_features)
        .into_iter()
        .filter_map(|(candidate, builder)| (candidate == code).then_some(builder))
        .collect::<Vec<_>>();
    if builders.is_empty() {
        return None;
    }
    let mut rng = StdRng::seed_from_u64(0x93c4_fa27_d6b1_045d ^ code as u64);
    for builder in builders {
        let inst = builder(&mut rng, code);
        if inst.code() == code {
            return Some(inst);
        }
    }
    None
}

fn sample_generic_instruction_for_mode(code: Code, guest_mode: GuestMode) -> Option<Instruction> {
    let mut inst = Instruction::default();
    inst.set_code(code);

    for (operand, kind) in code.op_code().op_kinds().iter().copied().enumerate() {
        configure_generic_operand_for_mode(&mut inst, guest_mode, operand as u32, kind)?;
    }

    let op_code = code.op_code();
    let op_masks: &[Register] = if op_code.require_op_mask_register() {
        &[Register::K1]
    } else if op_code.can_use_op_mask_register() {
        &[Register::None, Register::K1]
    } else {
        &[Register::None]
    };
    let zeroing_modes: &[bool] = if op_code.can_use_zeroing_masking() {
        &[false, true]
    } else {
        &[false]
    };
    let rounding_modes: &[RoundingControl] = if op_code.can_use_rounding_control() {
        &[RoundingControl::None, RoundingControl::RoundToNearest]
    } else {
        &[RoundingControl::None]
    };
    let suppress_all_exceptions_modes: &[bool] = if op_code.can_suppress_all_exceptions() {
        &[false, true]
    } else {
        &[false]
    };

    for &op_mask in op_masks {
        for &zeroing in zeroing_modes {
            if zeroing && op_mask == Register::None {
                continue;
            }
            for &rounding in rounding_modes {
                for &suppress_all_exceptions in suppress_all_exceptions_modes {
                    if rounding != RoundingControl::None && suppress_all_exceptions {
                        continue;
                    }
                    let mut candidate = inst;
                    candidate.set_op_mask(op_mask);
                    candidate.set_zeroing_masking(zeroing);
                    candidate.set_rounding_control(rounding);
                    candidate.set_suppress_all_exceptions(suppress_all_exceptions);
                    if sample_roundtrips_as(code, guest_mode, &candidate) {
                        return Some(candidate);
                    }
                }
            }
        }
    }

    None
}

fn sample_roundtrips_as(code: Code, guest_mode: GuestMode, inst: &Instruction) -> bool {
    let instructions = [*inst];
    let Ok(encoded) = iced_x86::BlockEncoder::encode(
        guest_encode_bits(guest_mode),
        InstructionBlock::new(&instructions, guest_inspect_rip(guest_mode)),
        BlockEncoderOptions::DONT_FIX_BRANCHES,
    ) else {
        return false;
    };
    let Some(decoded) = decode_program_for_mode(guest_mode, &encoded.code_buffer) else {
        return false;
    };
    requested_code_matches_program(code, &decoded)
}

fn configure_generic_operand_for_mode(
    inst: &mut Instruction,
    guest_mode: GuestMode,
    operand: u32,
    kind: OpCodeOperandKind,
) -> Option<()> {
    match kind {
        OpCodeOperandKind::None => Some(()),
        OpCodeOperandKind::farbr2_2 => {
            inst.set_op_kind(operand, OpKind::FarBranch16);
            inst.set_far_branch_selector(0x23);
            inst.set_far_branch16(0x0020);
            Some(())
        }
        OpCodeOperandKind::farbr4_2 => {
            inst.set_op_kind(operand, OpKind::FarBranch32);
            inst.set_far_branch_selector(0x23);
            inst.set_far_branch32(0x0020_0000);
            Some(())
        }
        OpCodeOperandKind::mem_offs => {
            set_generic_memory_operand(
                inst,
                operand,
                Register::None,
                Register::None,
                1,
                guest_mem_base(guest_mode) + 0x80,
                absolute_memory_displacement_size(guest_mode),
            );
            Some(())
        }
        OpCodeOperandKind::mem => {
            set_generic_memory_operand(
                inst,
                operand,
                generic_valid_mem_base_reg(guest_mode),
                Register::None,
                1,
                0x20,
                1,
            );
            Some(())
        }
        OpCodeOperandKind::mem_mpx => {
            set_generic_memory_operand(
                inst,
                operand,
                generic_valid_mem_base_reg(guest_mode),
                Register::None,
                1,
                0x28,
                1,
            );
            Some(())
        }
        OpCodeOperandKind::mem_mib => {
            set_generic_memory_operand(
                inst,
                operand,
                generic_gpr64_or_32(guest_mode, true),
                generic_gpr64_or_32(guest_mode, false),
                2,
                0x30,
                1,
            );
            Some(())
        }
        OpCodeOperandKind::mem_vsib32x | OpCodeOperandKind::mem_vsib64x => {
            set_generic_memory_operand(
                inst,
                operand,
                generic_valid_mem_base_reg(guest_mode),
                Register::XMM1,
                1,
                0x38,
                1,
            );
            Some(())
        }
        OpCodeOperandKind::mem_vsib32y | OpCodeOperandKind::mem_vsib64y => {
            set_generic_memory_operand(
                inst,
                operand,
                generic_valid_mem_base_reg(guest_mode),
                Register::YMM1,
                1,
                0x40,
                1,
            );
            Some(())
        }
        OpCodeOperandKind::mem_vsib32z | OpCodeOperandKind::mem_vsib64z => {
            set_generic_memory_operand(
                inst,
                operand,
                generic_valid_mem_base_reg(guest_mode),
                Register::ZMM1,
                1,
                0x48,
                1,
            );
            Some(())
        }
        OpCodeOperandKind::sibmem => {
            set_generic_memory_operand(
                inst,
                operand,
                generic_sib_base_reg(guest_mode),
                Register::None,
                1,
                0x50,
                1,
            );
            Some(())
        }
        OpCodeOperandKind::r8_or_mem | OpCodeOperandKind::r8_reg | OpCodeOperandKind::r8_opcode => {
            set_generic_register_operand(
                inst,
                operand,
                pick_register(
                    operand,
                    &[Register::BL, Register::CL, Register::DL, Register::R8L],
                ),
            )
        }
        OpCodeOperandKind::r16_or_mem
        | OpCodeOperandKind::r16_reg
        | OpCodeOperandKind::r16_opcode
        | OpCodeOperandKind::r16_rm => set_generic_register_operand(
            inst,
            operand,
            pick_register(
                operand,
                &[Register::BX, Register::CX, Register::DX, Register::R8W],
            ),
        ),
        OpCodeOperandKind::r32_or_mem
        | OpCodeOperandKind::r32_or_mem_mpx
        | OpCodeOperandKind::r32_reg
        | OpCodeOperandKind::r32_opcode
        | OpCodeOperandKind::r32_rm
        | OpCodeOperandKind::r32_vvvv => set_generic_register_operand(
            inst,
            operand,
            pick_register(
                operand,
                &[Register::EBX, Register::ECX, Register::EDX, Register::R8D],
            ),
        ),
        OpCodeOperandKind::r64_or_mem
        | OpCodeOperandKind::r64_or_mem_mpx
        | OpCodeOperandKind::r64_reg
        | OpCodeOperandKind::r64_opcode
        | OpCodeOperandKind::r64_rm
        | OpCodeOperandKind::r64_vvvv => set_generic_register_operand(
            inst,
            operand,
            pick_register(
                operand,
                &[Register::RBX, Register::RCX, Register::RDX, Register::R8],
            ),
        ),
        OpCodeOperandKind::r16_reg_mem
        | OpCodeOperandKind::r32_reg_mem
        | OpCodeOperandKind::r64_reg_mem => {
            set_generic_memory_operand(inst, operand, Register::EDI, Register::None, 1, 0x58, 1);
            Some(())
        }
        OpCodeOperandKind::mm_or_mem | OpCodeOperandKind::mm_reg | OpCodeOperandKind::mm_rm => {
            set_generic_register_operand(
                inst,
                operand,
                pick_register(
                    operand,
                    &[Register::MM0, Register::MM1, Register::MM2, Register::MM3],
                ),
            )
        }
        OpCodeOperandKind::xmm_or_mem
        | OpCodeOperandKind::xmm_reg
        | OpCodeOperandKind::xmm_rm
        | OpCodeOperandKind::xmm_vvvv
        | OpCodeOperandKind::xmm_is4
        | OpCodeOperandKind::xmm_is5 => set_generic_register_operand(
            inst,
            operand,
            pick_register(
                operand,
                &[
                    Register::XMM0,
                    Register::XMM1,
                    Register::XMM2,
                    Register::XMM3,
                ],
            ),
        ),
        OpCodeOperandKind::xmmp3_vvvv => {
            set_generic_register_operand(inst, operand, Register::XMM4)
        }
        OpCodeOperandKind::ymm_or_mem
        | OpCodeOperandKind::ymm_reg
        | OpCodeOperandKind::ymm_rm
        | OpCodeOperandKind::ymm_vvvv
        | OpCodeOperandKind::ymm_is4
        | OpCodeOperandKind::ymm_is5 => set_generic_register_operand(
            inst,
            operand,
            pick_register(
                operand,
                &[
                    Register::YMM0,
                    Register::YMM1,
                    Register::YMM2,
                    Register::YMM3,
                ],
            ),
        ),
        OpCodeOperandKind::zmm_or_mem
        | OpCodeOperandKind::zmm_reg
        | OpCodeOperandKind::zmm_rm
        | OpCodeOperandKind::zmm_vvvv => set_generic_register_operand(
            inst,
            operand,
            pick_register(
                operand,
                &[
                    Register::ZMM0,
                    Register::ZMM1,
                    Register::ZMM2,
                    Register::ZMM3,
                ],
            ),
        ),
        OpCodeOperandKind::zmmp3_vvvv => {
            set_generic_register_operand(inst, operand, Register::ZMM4)
        }
        OpCodeOperandKind::seg_reg => set_generic_register_operand(inst, operand, Register::DS),
        OpCodeOperandKind::k_or_mem
        | OpCodeOperandKind::k_reg
        | OpCodeOperandKind::k_rm
        | OpCodeOperandKind::k_vvvv => set_generic_register_operand(
            inst,
            operand,
            pick_register(
                operand,
                &[Register::K2, Register::K3, Register::K4, Register::K5],
            ),
        ),
        OpCodeOperandKind::kp1_reg => set_generic_register_operand(inst, operand, Register::K2),
        OpCodeOperandKind::bnd_or_mem_mpx | OpCodeOperandKind::bnd_reg => {
            set_generic_register_operand(inst, operand, Register::BND0)
        }
        OpCodeOperandKind::cr_reg => set_generic_register_operand(inst, operand, Register::CR0),
        OpCodeOperandKind::dr_reg => set_generic_register_operand(inst, operand, Register::DR0),
        OpCodeOperandKind::tr_reg => set_generic_register_operand(inst, operand, Register::TR0),
        OpCodeOperandKind::es => set_generic_register_operand(inst, operand, Register::ES),
        OpCodeOperandKind::cs => set_generic_register_operand(inst, operand, Register::CS),
        OpCodeOperandKind::ss => set_generic_register_operand(inst, operand, Register::SS),
        OpCodeOperandKind::ds => set_generic_register_operand(inst, operand, Register::DS),
        OpCodeOperandKind::fs => set_generic_register_operand(inst, operand, Register::FS),
        OpCodeOperandKind::gs => set_generic_register_operand(inst, operand, Register::GS),
        OpCodeOperandKind::al => set_generic_register_operand(inst, operand, Register::AL),
        OpCodeOperandKind::cl => set_generic_register_operand(inst, operand, Register::CL),
        OpCodeOperandKind::ax => set_generic_register_operand(inst, operand, Register::AX),
        OpCodeOperandKind::dx => set_generic_register_operand(inst, operand, Register::DX),
        OpCodeOperandKind::eax => set_generic_register_operand(inst, operand, Register::EAX),
        OpCodeOperandKind::rax => set_generic_register_operand(inst, operand, Register::RAX),
        OpCodeOperandKind::st0 => set_generic_register_operand(inst, operand, Register::ST0),
        OpCodeOperandKind::sti_opcode => set_generic_register_operand(inst, operand, Register::ST1),
        OpCodeOperandKind::imm4_m2z => {
            apply_template_immediate_operand(inst, operand, TemplateImmediateKind::Imm4M2z)
        }
        OpCodeOperandKind::imm8 => {
            apply_template_immediate_operand(inst, operand, TemplateImmediateKind::Imm8)
        }
        OpCodeOperandKind::imm8_const_1 => {
            apply_template_immediate_operand(inst, operand, TemplateImmediateKind::Imm8Const1)
        }
        OpCodeOperandKind::imm8sex16 => {
            apply_template_immediate_operand(inst, operand, TemplateImmediateKind::Imm8Sex16)
        }
        OpCodeOperandKind::imm8sex32 => {
            apply_template_immediate_operand(inst, operand, TemplateImmediateKind::Imm8Sex32)
        }
        OpCodeOperandKind::imm8sex64 => {
            apply_template_immediate_operand(inst, operand, TemplateImmediateKind::Imm8Sex64)
        }
        OpCodeOperandKind::imm16 => {
            apply_template_immediate_operand(inst, operand, TemplateImmediateKind::Imm16)
        }
        OpCodeOperandKind::imm32 => {
            apply_template_immediate_operand(inst, operand, TemplateImmediateKind::Imm32)
        }
        OpCodeOperandKind::imm32sex64 => {
            apply_template_immediate_operand(inst, operand, TemplateImmediateKind::Imm32Sex64)
        }
        OpCodeOperandKind::imm64 => {
            apply_template_immediate_operand(inst, operand, TemplateImmediateKind::Imm64)
        }
        OpCodeOperandKind::seg_rSI => {
            inst.set_op_kind(operand, generic_seg_rsi_kind(guest_mode));
            Some(())
        }
        OpCodeOperandKind::es_rDI => {
            inst.set_op_kind(operand, generic_es_rdi_kind(guest_mode));
            Some(())
        }
        OpCodeOperandKind::seg_rDI => {
            inst.set_op_kind(operand, generic_seg_rdi_kind(guest_mode));
            Some(())
        }
        OpCodeOperandKind::br16_1 | OpCodeOperandKind::br16_2 => {
            inst.set_op_kind(operand, OpKind::NearBranch16);
            inst.set_near_branch16(0x0020);
            Some(())
        }
        OpCodeOperandKind::br32_1 | OpCodeOperandKind::br32_4 | OpCodeOperandKind::brdisp_4 => {
            inst.set_op_kind(operand, OpKind::NearBranch32);
            inst.set_near_branch32(0x0020_0000);
            Some(())
        }
        OpCodeOperandKind::br64_1 | OpCodeOperandKind::br64_4 => {
            inst.set_op_kind(operand, OpKind::NearBranch64);
            inst.set_near_branch64(INSPECT_RIP + 0x40);
            Some(())
        }
        OpCodeOperandKind::xbegin_2 | OpCodeOperandKind::xbegin_4 | OpCodeOperandKind::brdisp_2 => {
            None
        }
        OpCodeOperandKind::seg_rBX_al => None,
        OpCodeOperandKind::tmm_reg | OpCodeOperandKind::tmm_rm | OpCodeOperandKind::tmm_vvvv => {
            set_generic_register_operand(
                inst,
                operand,
                pick_register(
                    operand,
                    &[
                        Register::TMM0,
                        Register::TMM1,
                        Register::TMM2,
                        Register::TMM3,
                    ],
                ),
            )
        }
        _ => None,
    }
}

fn generic_valid_mem_base_reg(guest_mode: GuestMode) -> Register {
    match guest_mode {
        GuestMode::X86_64 => VALID_MEM_BASE_REG_X64,
        GuestMode::X86 => VALID_MEM_BASE_REG_X86,
    }
}

fn generic_gpr64_or_32(guest_mode: GuestMode, first: bool) -> Register {
    match (guest_mode, first) {
        (GuestMode::X86_64, true) => Register::RAX,
        (GuestMode::X86_64, false) => Register::RCX,
        (GuestMode::X86, true) => Register::EAX,
        (GuestMode::X86, false) => Register::ECX,
    }
}

fn generic_sib_base_reg(guest_mode: GuestMode) -> Register {
    match guest_mode {
        GuestMode::X86_64 => Register::R12,
        GuestMode::X86 => Register::ESP,
    }
}

fn generic_seg_rsi_kind(guest_mode: GuestMode) -> OpKind {
    match guest_mode {
        GuestMode::X86_64 => OpKind::MemorySegRSI,
        GuestMode::X86 => OpKind::MemorySegESI,
    }
}

fn generic_es_rdi_kind(guest_mode: GuestMode) -> OpKind {
    match guest_mode {
        GuestMode::X86_64 => OpKind::MemoryESRDI,
        GuestMode::X86 => OpKind::MemoryESEDI,
    }
}

fn generic_seg_rdi_kind(guest_mode: GuestMode) -> OpKind {
    match guest_mode {
        GuestMode::X86_64 => OpKind::MemorySegRDI,
        GuestMode::X86 => OpKind::MemorySegEDI,
    }
}

fn template_immediate_kind_for_operand_kind(
    kind: OpCodeOperandKind,
) -> Option<TemplateImmediateKind> {
    Some(match kind {
        OpCodeOperandKind::imm4_m2z => TemplateImmediateKind::Imm4M2z,
        OpCodeOperandKind::imm8 => TemplateImmediateKind::Imm8,
        OpCodeOperandKind::imm8_const_1 => TemplateImmediateKind::Imm8Const1,
        OpCodeOperandKind::imm8sex16 => TemplateImmediateKind::Imm8Sex16,
        OpCodeOperandKind::imm8sex32 => TemplateImmediateKind::Imm8Sex32,
        OpCodeOperandKind::imm8sex64 => TemplateImmediateKind::Imm8Sex64,
        OpCodeOperandKind::imm16 => TemplateImmediateKind::Imm16,
        OpCodeOperandKind::imm32 => TemplateImmediateKind::Imm32,
        OpCodeOperandKind::imm32sex64 => TemplateImmediateKind::Imm32Sex64,
        OpCodeOperandKind::imm64 => TemplateImmediateKind::Imm64,
        _ => return None,
    })
}

fn template_register_variant_for_operand_kind(
    guest_mode: GuestMode,
    kind: OpCodeOperandKind,
) -> Option<TemplateRegisterVariant> {
    (guest_mode == GuestMode::X86_64
        && matches!(
            kind,
            OpCodeOperandKind::r8_or_mem | OpCodeOperandKind::r8_reg | OpCodeOperandKind::r8_opcode
        ))
    .then_some(TemplateRegisterVariant::RexLow8)
}

fn template_immediate_encoding(kind: TemplateImmediateKind) -> (OpKind, u64) {
    match kind {
        TemplateImmediateKind::Imm4M2z => (OpKind::Immediate8, 0x0a),
        TemplateImmediateKind::Imm8 => (OpKind::Immediate8, 0x12),
        TemplateImmediateKind::Imm8Const1 => (OpKind::Immediate8, 1),
        TemplateImmediateKind::Imm8Sex16 => (OpKind::Immediate8to16, 0x7f),
        TemplateImmediateKind::Imm8Sex32 => (OpKind::Immediate8to32, 0x7f),
        TemplateImmediateKind::Imm8Sex64 => (OpKind::Immediate8to64, 0x7f),
        TemplateImmediateKind::Imm16 => (OpKind::Immediate16, 0x1234),
        TemplateImmediateKind::Imm32 => (OpKind::Immediate32, 0x1234_5678),
        TemplateImmediateKind::Imm32Sex64 => (OpKind::Immediate32to64, 0x1234_5678),
        TemplateImmediateKind::Imm64 => (OpKind::Immediate64, 0x1234_5678_9abc_def0),
    }
}

fn apply_template_immediate_operand(
    inst: &mut Instruction,
    operand: u32,
    kind: TemplateImmediateKind,
) -> Option<()> {
    let (op_kind, value) = template_immediate_encoding(kind);
    set_generic_immediate_operand(inst, operand, op_kind, value)
}

fn apply_template_register_variant(
    inst: &mut Instruction,
    operand: u32,
    variant: TemplateRegisterVariant,
) -> Option<()> {
    match variant {
        TemplateRegisterVariant::RexLow8 => {
            set_generic_register_operand(inst, operand, Register::R8L)
        }
    }
}

fn template_seedable_flag_bits() -> u32 {
    tracked_flag_bits() | RflagsBits::DF | RflagsBits::IF | RflagsBits::AC
}

fn template_flag_mask_for_instruction(inst: &Instruction) -> u64 {
    rflags_bits_to_mask(inst.rflags_read() & template_seedable_flag_bits())
}

fn set_generic_register_operand(inst: &mut Instruction, operand: u32, reg: Register) -> Option<()> {
    inst.set_op_kind(operand, OpKind::Register);
    inst.set_op_register(operand, reg);
    Some(())
}

fn set_generic_immediate_operand(
    inst: &mut Instruction,
    operand: u32,
    kind: OpKind,
    value: u64,
) -> Option<()> {
    let kind = if kind == OpKind::Immediate8
        && (inst.op_kind(operand) == OpKind::Immediate8_2nd
            || (0..operand).any(|prior| inst.op_kind(prior) == OpKind::Immediate8))
    {
        OpKind::Immediate8_2nd
    } else {
        kind
    };
    inst.set_op_kind(operand, kind);
    inst.set_immediate_u64(operand, value);
    Some(())
}

fn set_generic_memory_operand(
    inst: &mut Instruction,
    operand: u32,
    base: Register,
    index: Register,
    scale: u32,
    displacement: u64,
    displacement_size: u32,
) {
    inst.set_op_kind(operand, OpKind::Memory);
    inst.set_memory_base(base);
    inst.set_memory_index(index);
    inst.set_memory_index_scale(scale);
    inst.set_memory_displacement64(displacement);
    inst.set_memory_displ_size(displacement_size);
}

fn pick_register(operand: u32, regs: &[Register]) -> Register {
    regs[usize::min(operand as usize, regs.len() - 1)]
}

fn sample_excluded_instruction(code: Code) -> Option<Instruction> {
    match code {
        Code::Rdtscp
        | Code::Rdtsc
        | Code::Cpuid
        | Code::Syscall
        | Code::Hlt
        | Code::Rdpmc
        | Code::Int1
        // These trap-only/system forms are unsafe to generate as a case directly, but inspect
        // still needs a roundtrippable sample for supported-code coverage.
        | Code::Cli
        | Code::Sti
        | Code::Clts
        | Code::Swapgs
        | Code::Sysenter
        | Code::Sysretd
        | Code::Sysretq
        | Code::Sysexitd
        | Code::Sysexitq
        | Code::Rdmsr
        | Code::Wrmsr
        | Code::Iretw
        | Code::Iretd
        | Code::Iretq
        | Code::Feni
        | Code::Fdisi
        | Code::Fsetpm => Some(Instruction::with(code)),
        Code::In_AL_imm8 => Instruction::with2(code, Register::AL, 0x80_i32).ok(),
        Code::In_AX_imm8 => Instruction::with2(code, Register::AX, 0x80_i32).ok(),
        Code::In_EAX_imm8 => Instruction::with2(code, Register::EAX, 0x80_i32).ok(),
        Code::Out_imm8_AL => Instruction::with2(code, 0x80_i32, Register::AL).ok(),
        Code::Out_imm8_AX => Instruction::with2(code, 0x80_i32, Register::AX).ok(),
        Code::Out_imm8_EAX => Instruction::with2(code, 0x80_i32, Register::EAX).ok(),
        Code::In_AL_DX => Instruction::with2(code, Register::AL, Register::DX).ok(),
        Code::In_AX_DX => Instruction::with2(code, Register::AX, Register::DX).ok(),
        Code::In_EAX_DX => Instruction::with2(code, Register::EAX, Register::DX).ok(),
        Code::Out_DX_AL => Instruction::with2(code, Register::DX, Register::AL).ok(),
        Code::Out_DX_AX => Instruction::with2(code, Register::DX, Register::AX).ok(),
        Code::Out_DX_EAX => Instruction::with2(code, Register::DX, Register::EAX).ok(),
        Code::Call_m1664 | Code::Jmp_m1664 => {
            Instruction::with1(code, MemoryOperand::with_base(VALID_MEM_BASE_REG)).ok()
        }
        Code::Str_rm16 => Instruction::with1(code, Register::AX).ok(),
        Code::Str_r32m16 => Instruction::with1(code, Register::EAX).ok(),
        Code::Str_r64m16 => Instruction::with1(code, Register::RAX).ok(),
        Code::Lss_r16_m1616 | Code::Lfs_r16_m1616 | Code::Lgs_r16_m1616 => {
            Instruction::with2(
                code,
                Register::AX,
                MemoryOperand::with_base(VALID_MEM_BASE_REG),
            )
            .ok()
        }
        Code::Lss_r32_m1632 | Code::Lfs_r32_m1632 | Code::Lgs_r32_m1632 => {
            Instruction::with2(
                code,
                Register::EAX,
                MemoryOperand::with_base(VALID_MEM_BASE_REG),
            )
            .ok()
        }
        Code::Lss_r64_m1664 | Code::Lfs_r64_m1664 | Code::Lgs_r64_m1664 => {
            Instruction::with2(
                code,
                Register::RAX,
                MemoryOperand::with_base(VALID_MEM_BASE_REG),
            )
            .ok()
        }
        Code::Vmwrite_r64_rm64 => Instruction::with2(code, Register::RAX, Register::RCX).ok(),
        Code::Pushw_ES | Code::Pushd_ES | Code::Popw_ES | Code::Popd_ES => {
            Instruction::with1(code, Register::ES).ok()
        }
        Code::Pushw_CS | Code::Pushd_CS => Instruction::with1(code, Register::CS).ok(),
        Code::Pushw_SS | Code::Pushd_SS | Code::Popw_SS | Code::Popd_SS => {
            Instruction::with1(code, Register::SS).ok()
        }
        Code::Pushw_DS | Code::Pushd_DS | Code::Popw_DS | Code::Popd_DS => {
            Instruction::with1(code, Register::DS).ok()
        }
        Code::Pushw_FS
        | Code::Pushd_FS
        | Code::Pushq_FS
        | Code::Popw_FS
        | Code::Popd_FS
        | Code::Popq_FS => Instruction::with1(code, Register::FS).ok(),
        Code::Pushw_GS
        | Code::Pushd_GS
        | Code::Pushq_GS
        | Code::Popw_GS
        | Code::Popd_GS
        | Code::Popq_GS => Instruction::with1(code, Register::GS).ok(),
        Code::Reservednop_rm32_r32_0F0D
        | Code::Reservednop_rm32_r32_0F18
        | Code::Reservednop_rm32_r32_0F19
        | Code::Reservednop_rm32_r32_0F1A
        | Code::Reservednop_rm32_r32_0F1B
        | Code::Reservednop_rm32_r32_0F1C
        | Code::Reservednop_rm32_r32_0F1D
        | Code::Reservednop_rm32_r32_0F1E
        | Code::Reservednop_rm32_r32_0F1F => {
            Instruction::with2(code, Register::EAX, Register::EAX).ok()
        }
        Code::Reservednop_rm64_r64_0F0D
        | Code::Reservednop_rm64_r64_0F18
        | Code::Reservednop_rm64_r64_0F19
        | Code::Reservednop_rm64_r64_0F1A
        | Code::Reservednop_rm64_r64_0F1B
        | Code::Reservednop_rm64_r64_0F1C
        | Code::Reservednop_rm64_r64_0F1D
        | Code::Reservednop_rm64_r64_0F1E
        | Code::Reservednop_rm64_r64_0F1F => {
            Instruction::with2(code, Register::RAX, Register::RAX).ok()
        }
        Code::Reservednop_rm16_r16_0F18
        | Code::Reservednop_rm16_r16_0F19
        | Code::Reservednop_rm16_r16_0F1A
        | Code::Reservednop_rm16_r16_0F1B
        | Code::Reservednop_rm16_r16_0F1C
        | Code::Reservednop_rm16_r16_0F1D
        | Code::Reservednop_rm16_r16_0F1E
        | Code::Reservednop_rm16_r16_0F1F => {
            Instruction::with2(code, Register::AX, Register::AX).ok()
        }
        Code::Movnti_m32_r32 => Instruction::with2(
            code,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::EAX,
        )
        .ok(),
        Code::Movnti_m64_r64 => Instruction::with2(
            code,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::RAX,
        )
        .ok(),
        Code::Rdrand_r16 | Code::Rdseed_r16 => Instruction::with1(code, Register::AX).ok(),
        Code::Rdrand_r32 | Code::Rdseed_r32 => Instruction::with1(code, Register::EAX).ok(),
        Code::Rdrand_r64 | Code::Rdseed_r64 => Instruction::with1(code, Register::RAX).ok(),
        Code::Mov_rm16_Sreg => Instruction::with2(code, Register::AX, Register::DS).ok(),
        Code::Mov_r32m16_Sreg => Instruction::with2(code, Register::EAX, Register::DS).ok(),
        Code::Mov_r64m16_Sreg => Instruction::with2(code, Register::RAX, Register::DS).ok(),
        Code::Mov_Sreg_rm16 => Instruction::with2(code, Register::DS, Register::AX).ok(),
        Code::Mov_Sreg_r32m16 => Instruction::with2(code, Register::DS, Register::EAX).ok(),
        Code::Mov_Sreg_r64m16 => Instruction::with2(code, Register::DS, Register::RAX).ok(),
        Code::Shld_rm16_r16_CL | Code::Shrd_rm16_r16_CL => {
            Instruction::with3(code, Register::AX, Register::BX, Register::CL).ok()
        }
        Code::Rdfsbase_r32 | Code::Rdgsbase_r32 | Code::Wrfsbase_r32 | Code::Wrgsbase_r32 => {
            Instruction::with1(code, Register::EAX).ok()
        }
        Code::Rdfsbase_r64 | Code::Rdgsbase_r64 | Code::Wrfsbase_r64 | Code::Wrgsbase_r64 => {
            Instruction::with1(code, Register::RAX).ok()
        }
        Code::Xgetbv | Code::Xend | Code::Xtest | Code::Rdpkru | Code::Wrpkru => {
            Some(Instruction::with(code))
        }
        Code::Ldmxcsr_m32 | Code::Stmxcsr_m32 => {
            Instruction::with1(code, MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 4)).ok()
        }
        Code::Xabort_imm8 => Instruction::with1(code, 0x12i32).ok(),
        Code::Xbegin_rel16 => {
            let mut inst = Instruction::default();
            inst.set_code(Code::Xbegin_rel16);
            inst.set_op0_kind(iced_x86::OpKind::NearBranch64);
            inst.set_near_branch64(0x0020_0000u64);
            Some(inst)
        }
        Code::Xbegin_rel32 => Instruction::with_xbegin(64, 0x0020_0000u64).ok(),
        Code::Umonitor_r16 => Instruction::with1(code, Register::DX).ok(),
        Code::Umonitor_r32 | Code::Umwait_r32 | Code::Tpause_r32 => {
            Instruction::with1(code, Register::ECX).ok()
        }
        Code::Umonitor_r64 | Code::Umwait_r64 | Code::Tpause_r64 => {
            Instruction::with1(code, Register::RCX).ok()
        }
        Code::Rdpid_r32 => Instruction::with1(code, Register::ECX).ok(),
        Code::Rdpid_r64 => Instruction::with1(code, Register::RCX).ok(),
        Code::Movzx_r16_rm8 => Instruction::with2(code, Register::AX, Register::BL).ok(),
        Code::Movzx_r16_rm16 => Instruction::with2(code, Register::AX, Register::BX).ok(),
        Code::Movsx_r16_rm8 => Instruction::with2(code, Register::AX, Register::BL).ok(),
        Code::Movsx_r16_rm16 => Instruction::with2(code, Register::AX, Register::BX).ok(),
        Code::Cmpxchg_rm8_r8 => Instruction::with2(code, Register::AL, Register::BL).ok(),
        Code::Cmpxchg_rm16_r16 => Instruction::with2(code, Register::AX, Register::BX).ok(),
        Code::Xlat_m8 => Instruction::with1(
            code,
            MemoryOperand::with_base_index(Register::RBX, Register::AL),
        )
        .ok(),
        Code::Movbe_r16_m16 => Instruction::with2(
            code,
            Register::AX,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 2),
        )
        .ok(),
        Code::Movbe_r32_m32 => Instruction::with2(
            code,
            Register::EAX,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 4),
        )
        .ok(),
        Code::Movbe_r64_m64 => Instruction::with2(
            code,
            Register::RAX,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 8),
        )
        .ok(),
        Code::Movbe_m16_r16 => Instruction::with2(
            code,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 0x10),
            Register::CX,
        )
        .ok(),
        Code::Movbe_m32_r32 => Instruction::with2(
            code,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 0x14),
            Register::ECX,
        )
        .ok(),
        Code::Movbe_m64_r64 => Instruction::with2(
            code,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 0x18),
            Register::RCX,
        )
        .ok(),
        Code::VEX_Andn_r32_r32_rm32 => Instruction::with3(
            code,
            Register::ECX,
            Register::EDX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
        )
        .ok(),
        Code::VEX_Andn_r64_r64_rm64 => Instruction::with3(
            code,
            Register::RCX,
            Register::RDX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
        )
        .ok(),
        Code::VEX_Bzhi_r32_rm32_r32 => Instruction::with3(
            code,
            Register::ECX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::EDX,
        )
        .ok(),
        Code::VEX_Bzhi_r64_rm64_r64 => Instruction::with3(
            code,
            Register::RCX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::RDX,
        )
        .ok(),
        Code::VEX_Bextr_r32_rm32_r32 => Instruction::with3(
            code,
            Register::ECX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::EDX,
        )
        .ok(),
        Code::VEX_Bextr_r64_rm64_r64 => Instruction::with3(
            code,
            Register::RCX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::RDX,
        )
        .ok(),
        Code::VEX_Shlx_r32_rm32_r32 => Instruction::with3(
            code,
            Register::ECX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::EDX,
        )
        .ok(),
        Code::VEX_Shlx_r64_rm64_r64 => Instruction::with3(
            code,
            Register::RCX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::RDX,
        )
        .ok(),
        Code::VEX_Rorx_r32_rm32_imm8 => Instruction::with3(
            code,
            Register::ECX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            0xE1i32,
        )
        .ok(),
        Code::VEX_Rorx_r64_rm64_imm8 => Instruction::with3(
            code,
            Register::RCX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            0x41i32,
        )
        .ok(),
        Code::VEX_Sarx_r32_rm32_r32 => Instruction::with3(
            code,
            Register::ECX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::EDX,
        )
        .ok(),
        Code::VEX_Sarx_r64_rm64_r64 => Instruction::with3(
            code,
            Register::RCX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::RDX,
        )
        .ok(),
        Code::VEX_Shrx_r32_rm32_r32 => Instruction::with3(
            code,
            Register::ECX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::EDX,
        )
        .ok(),
        Code::VEX_Shrx_r64_rm64_r64 => Instruction::with3(
            code,
            Register::RCX,
            MemoryOperand::with_base(VALID_MEM_BASE_REG),
            Register::RDX,
        )
        .ok(),
        _ => None,
    }
}

pub fn generate_case(
    rng: &mut impl Rng,
    options: GenerateOptions,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    if options.min_insts == 0 || options.min_insts > options.max_insts {
        return None;
    }

    if options.x87_only {
        for _ in 0..64 {
            let target_len = rng.random_range(options.min_insts..=options.max_insts);
            let case = if target_len == 1 {
                match rng.random::<u8>() % 3 {
                    0 => build_targeted_x87_observable_case(
                        rng,
                        options.guest_mode,
                        options.allow_memory,
                    ),
                    1 => build_seeded_x87_state_case(rng, options.guest_mode, options.allow_memory),
                    _ => build_seeded_x87_internal_case(rng, options.guest_mode),
                }
                .or_else(|| {
                    build_targeted_x87_observable_case(
                        rng,
                        options.guest_mode,
                        options.allow_memory,
                    )
                })
                .or_else(|| {
                    build_targeted_x87_control_case(rng, options.guest_mode, options.allow_memory)
                })
            } else {
                build_x87_focused_sequence_case(rng, options, available_features, target_len)
            };
            if case.is_some() {
                return case;
            }
        }
        return None;
    }

    if options.guest_mode == GuestMode::X86 {
        return generate_case_x86(rng, options, available_features);
    }

    for _ in 0..64 {
        let target_len = rng.random_range(options.min_insts..=options.max_insts);
        let case = if target_len == 1 {
            match rng.random_range(0..4) {
                0 => build_system_flag_single_case(rng)
                    .or_else(|| generate_single_case(rng, options.allow_memory, available_features))
                    .or_else(|| control_flow::generate_case(options.guest_mode, rng, target_len)),
                1 => control_flow::generate_case(options.guest_mode, rng, target_len)
                    .or_else(|| generate_single_case(rng, options.allow_memory, available_features))
                    .or_else(|| build_system_flag_single_case(rng)),
                _ => generate_single_case(rng, options.allow_memory, available_features)
                    .or_else(|| build_system_flag_single_case(rng))
                    .or_else(|| control_flow::generate_case(options.guest_mode, rng, target_len)),
            }
        } else {
            generate_program_case(rng, options, available_features, target_len)
        };
        if case.is_some() {
            return case;
        }
    }

    None
}

/// Generates a dense legacy SIMD sequence for real-world vector-state debugging.
pub fn generate_legacy_simd_case(
    rng: &mut impl Rng,
    options: GenerateOptions,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    if options.guest_mode != GuestMode::X86_64
        || options.min_insts == 0
        || options.min_insts > options.max_insts
    {
        return None;
    }

    let mut templates = all_templates(available_features);
    templates.retain(|(code, _)| !is_host_environment_observable_code(*code));
    if templates.is_empty() {
        return None;
    }

    for _ in 0..64 {
        let target_len = rng.random_range(options.min_insts..=options.max_insts);
        let mut instructions = Vec::with_capacity(target_len);
        let mut uses_memory = false;

        while instructions.len() < target_len {
            let mut selected = None;
            for _ in 0..128 {
                let (code, builder) = templates[rng.random_range(0..templates.len())];
                if matches!(
                    code,
                    Code::Rcpps_xmm_xmmm128
                        | Code::Rcpss_xmm_xmmm32
                        | Code::Rsqrtps_xmm_xmmm128
                        | Code::Rsqrtss_xmm_xmmm32
                ) {
                    continue;
                }
                let instruction = builder(rng, code);
                let memory = (0..instruction.op_count())
                    .any(|operand| is_memory_op_kind(instruction.op_kind(operand)));
                if instruction.encoding() != EncodingKind::Legacy
                    || (!options.allow_memory && memory)
                    || !(0..instruction.op_count()).any(|operand| {
                        if instruction.op_kind(operand) != OpKind::Register {
                            return false;
                        }
                        let register = instruction.op_register(operand);
                        register.is_mm() || register.is_xmm()
                    })
                {
                    continue;
                }
                selected = Some((instruction, memory));
                break;
            }

            let Some((instruction, memory)) = selected else {
                break;
            };
            uses_memory |= memory;
            instructions.push(instruction);
        }

        if instructions.len() != target_len {
            continue;
        }
        let encoded = encode_instructions(&instructions)?;
        let decoded = decode_program(&encoded)?;
        let mut case = build_case(
            rng,
            decoded,
            &encoded,
            CaseKind::FocusedSequence,
            BuildOptions {
                guest_mode: options.guest_mode,
                memory_setup: if uses_memory {
                    MemorySetup::ReadWrite
                } else {
                    MemorySetup::None
                },
                seed_frame_pointer: false,
            },
        )?;
        case.request.mxcsr = DEFAULT_MXCSR;
        return Some(case);
    }

    None
}

/// Generates dense VEX/YMM sequences that force both halves of vector state
/// through register and memory dependencies.
pub fn generate_avx_simd_case(
    rng: &mut impl Rng,
    options: GenerateOptions,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    if options.guest_mode != GuestMode::X86_64
        || options.min_insts == 0
        || options.min_insts > options.max_insts
    {
        return None;
    }

    let mut templates = all_templates(available_features);
    templates.retain(|(code, _)| !is_host_environment_observable_code(*code));
    if templates.is_empty() {
        return None;
    }

    for _ in 0..64 {
        let target_len = rng.random_range(options.min_insts..=options.max_insts);
        let mut instructions = Vec::with_capacity(target_len);
        let mut uses_memory = false;

        while instructions.len() < target_len {
            let mut selected = None;
            for _ in 0..256 {
                let (code, builder) = templates[rng.random_range(0..templates.len())];
                if matches!(
                    code,
                    Code::VEX_Vrcpps_ymm_ymmm256
                        | Code::VEX_Vrsqrtps_ymm_ymmm256
                        | Code::VEX_Vrcpps_xmm_xmmm128
                        | Code::VEX_Vrcpss_xmm_xmm_xmmm32
                        | Code::VEX_Vrsqrtps_xmm_xmmm128
                        | Code::VEX_Vrsqrtss_xmm_xmm_xmmm32
                ) {
                    continue;
                }
                let instruction = builder(rng, code);
                let memory = (0..instruction.op_count())
                    .any(|operand| is_memory_op_kind(instruction.op_kind(operand)));
                let has_ymm = (0..instruction.op_count()).any(|operand| {
                    instruction.op_kind(operand) == OpKind::Register
                        && instruction.op_register(operand).is_ymm()
                });
                if instruction.encoding() != EncodingKind::VEX
                    || !has_ymm
                    || (!options.allow_memory && memory)
                {
                    continue;
                }
                selected = Some((instruction, memory));
                break;
            }

            let Some((instruction, memory)) = selected else {
                break;
            };
            uses_memory |= memory;
            instructions.push(instruction);
        }

        if instructions.len() != target_len {
            continue;
        }
        let encoded = encode_instructions(&instructions)?;
        let decoded = decode_program(&encoded)?;
        let mut case = build_case(
            rng,
            decoded,
            &encoded,
            CaseKind::FocusedSequence,
            BuildOptions {
                guest_mode: options.guest_mode,
                memory_setup: if uses_memory {
                    MemorySetup::ReadWrite
                } else {
                    MemorySetup::None
                },
                seed_frame_pointer: false,
            },
        )?;
        case.request.mxcsr = DEFAULT_MXCSR;
        return Some(case);
    }

    None
}

/// Builds one bounded, acyclic multiblock control-flow case.
pub fn generate_multiblock_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    target_len: usize,
) -> Option<GeneratedCase> {
    control_flow::generate_multiblock_case(guest_mode, rng, target_len)
}

fn is_targeted_single_code(code: Code) -> bool {
    is_targeted_sse_single_code(code)
        || matches!(
            code,
            Code::Rcl_rm8_1
                | Code::Rcl_rm8_imm8
                | Code::Rcl_rm8_CL
                | Code::Rcl_rm16_1
                | Code::Rcl_rm16_imm8
                | Code::Rcl_rm16_CL
                | Code::Rcl_rm32_1
                | Code::Rcl_rm32_imm8
                | Code::Rcl_rm32_CL
                | Code::Rcl_rm64_1
                | Code::Rcl_rm64_imm8
                | Code::Rcl_rm64_CL
                | Code::Rcr_rm8_1
                | Code::Rcr_rm8_imm8
                | Code::Rcr_rm8_CL
                | Code::Rcr_rm16_1
                | Code::Rcr_rm16_imm8
                | Code::Rcr_rm16_CL
                | Code::Rcr_rm32_1
                | Code::Rcr_rm32_imm8
                | Code::Rcr_rm32_CL
                | Code::Rcr_rm64_1
                | Code::Rcr_rm64_imm8
                | Code::Rcr_rm64_CL
                | Code::Shld_rm16_r16_imm8
                | Code::Shld_rm16_r16_CL
                | Code::Shld_rm32_r32_imm8
                | Code::Shld_rm32_r32_CL
                | Code::Shld_rm64_r64_imm8
                | Code::Shld_rm64_r64_CL
                | Code::Shrd_rm16_r16_imm8
                | Code::Shrd_rm16_r16_CL
                | Code::Shrd_rm32_r32_imm8
                | Code::Shrd_rm32_r32_CL
                | Code::Shrd_rm64_r64_imm8
                | Code::Shrd_rm64_r64_CL
                | Code::Cmpxchg_rm8_r8
                | Code::Cmpxchg_rm16_r16
                | Code::Cmpxchg_rm32_r32
                | Code::Cmpxchg_rm64_r64
                | Code::Enterw_imm16_imm8
                | Code::Enterq_imm16_imm8
                | Code::Leavew
                | Code::Leaveq
                | Code::Pushfw
                | Code::Pushfq
                | Code::Popfw
                | Code::Popfq
                | Code::Lahf
                | Code::Sahf
                | Code::Xlat_m8
                | Code::Fldcw_m2byte
                | Code::Fnstcw_m2byte
                | Code::Fstcw_m2byte
                | Code::Fnstsw_m2byte
                | Code::Fstsw_m2byte
                | Code::Fnstsw_AX
                | Code::Fstsw_AX
                | Code::Fnclex
                | Code::Fclex
                | Code::Fninit
                | Code::Finit
                | Code::Fnop
                | Code::Ldmxcsr_m32
                | Code::Stmxcsr_m32
                | Code::Movbe_r16_m16
                | Code::Movbe_r32_m32
                | Code::Movbe_r64_m64
                | Code::Movbe_m16_r16
                | Code::Movbe_m32_r32
                | Code::Movbe_m64_r64
                | Code::Clflush_m8
                | Code::Clflushopt_m8
                | Code::Clwb_m8
                | Code::Fxsave_m512byte
                | Code::Fxsave64_m512byte
                | Code::Fxrstor_m512byte
                | Code::Fxrstor64_m512byte
                | Code::Fnsave_m94byte
                | Code::Fnsave_m108byte
                | Code::Frstor_m94byte
                | Code::Frstor_m108byte
                | Code::Fbld_m80bcd
                | Code::Fbstp_m80bcd
                | Code::VEX_Andn_r32_r32_rm32
                | Code::VEX_Andn_r64_r64_rm64
                | Code::VEX_Bzhi_r32_rm32_r32
                | Code::VEX_Bzhi_r64_rm64_r64
                | Code::VEX_Bextr_r32_rm32_r32
                | Code::VEX_Bextr_r64_rm64_r64
                | Code::VEX_Shlx_r32_rm32_r32
                | Code::VEX_Shlx_r64_rm64_r64
                | Code::VEX_Rorx_r32_rm32_imm8
                | Code::VEX_Rorx_r64_rm64_imm8
                | Code::VEX_Sarx_r32_rm32_r32
                | Code::VEX_Sarx_r64_rm64_r64
                | Code::VEX_Shrx_r32_rm32_r32
                | Code::VEX_Shrx_r64_rm64_r64
        )
}

const TARGETED_SETUP_HOTSPOT_CODES: &[Code] = &[
    Code::Xlat_m8,
    Code::Ldmxcsr_m32,
    Code::Stmxcsr_m32,
    Code::Fldcw_m2byte,
    Code::Fnstcw_m2byte,
    Code::Fstcw_m2byte,
    Code::Fnstsw_m2byte,
    Code::Fstsw_m2byte,
    Code::Fnstsw_AX,
    Code::Fstsw_AX,
    Code::Fnclex,
    Code::Fclex,
    Code::Fninit,
    Code::Finit,
    Code::Fnop,
];

const TARGETED_X87_OBSERVABLE_CODES: &[Code] = &[
    Code::Fstp_m64fp,
    Code::Fabs,
    Code::Fchs,
    Code::Fsqrt,
    Code::Frndint,
    Code::Fistp_m32int,
    Code::Fisttp_m32int,
    Code::Ftst,
];

const TARGETED_X87_STATEFUL_CODES: &[Code] = &[
    Code::Fstp_m64fp,
    Code::Fabs,
    Code::Fchs,
    Code::Fsqrt,
    Code::Frndint,
    Code::Fistp_m32int,
    Code::Fisttp_m32int,
    Code::Ftst,
];

const TARGETED_X87_INTERNAL_CODES: &[Code] = &[
    Code::Fxch_st0_sti,
    Code::Fxch_st0_sti_DDC8,
    Code::Fxch_st0_sti_DFC8,
    Code::Fld_sti,
    Code::Ffree_sti,
    Code::Ffreep_sti,
    Code::Fst_sti,
    Code::Fstp_sti,
    Code::Fstp_sti_DFD0,
    Code::Fstp_sti_DFD8,
    Code::Fcom_st0_sti,
    Code::Fcom_st0_sti_DCD0,
    Code::Fcomp_st0_sti,
    Code::Fcomp_st0_sti_DCD8,
    Code::Fcomp_st0_sti_DED0,
];

const TARGETED_X87_CONTROL_CODES: &[Code] = &[
    Code::Fldcw_m2byte,
    Code::Fldenv_m14byte,
    Code::Fldenv_m28byte,
    Code::Fnstcw_m2byte,
    Code::Fnstenv_m14byte,
    Code::Fnstenv_m28byte,
    Code::Fstcw_m2byte,
    Code::Fnstsw_m2byte,
    Code::Fstsw_m2byte,
    Code::Fnstsw_AX,
    Code::Fstsw_AX,
    Code::Feni,
    Code::Fdisi,
    Code::Fsetpm,
    Code::Fsave_m94byte,
    Code::Fsave_m108byte,
    Code::Fnclex,
    Code::Fclex,
    Code::Fninit,
    Code::Finit,
    Code::Fnop,
];

const TARGETED_RETURN_FOCUS_CODES_X64: &[Code] = &[
    Code::Retnq,
    Code::Retnq_imm16,
    Code::Retnw,
    Code::Retnw_imm16,
];

const TARGETED_RETURN_FOCUS_CODES_X86: &[Code] = &[Code::Retnd, Code::Retnd_imm16];

fn targeted_setup_hotspot_instruction(guest_mode: GuestMode, code: Code) -> Option<Instruction> {
    let mem_base = valid_mem_base_reg(guest_mode);
    match code {
        Code::Xlat_m8 => Instruction::with1(
            code,
            MemoryOperand::with_base_index(
                match guest_mode {
                    GuestMode::X86_64 => Register::RBX,
                    GuestMode::X86 => Register::EBX,
                },
                Register::AL,
            ),
        )
        .ok(),
        Code::Ldmxcsr_m32 | Code::Stmxcsr_m32 => {
            Instruction::with1(code, MemoryOperand::with_base_displ(mem_base, 4)).ok()
        }
        Code::Fldcw_m2byte | Code::Fnstcw_m2byte | Code::Fstcw_m2byte => {
            Instruction::with1(code, MemoryOperand::with_base_displ(mem_base, 2)).ok()
        }
        Code::Fldenv_m14byte
        | Code::Fldenv_m28byte
        | Code::Fnstenv_m14byte
        | Code::Fnstenv_m28byte => {
            Instruction::with1(code, MemoryOperand::with_base_displ(mem_base, 0x20)).ok()
        }
        Code::Fnstsw_m2byte | Code::Fstsw_m2byte => {
            Instruction::with1(code, MemoryOperand::with_base_displ(mem_base, 6)).ok()
        }
        Code::Fsave_m94byte | Code::Fsave_m108byte => {
            Instruction::with1(code, MemoryOperand::with_base_displ(mem_base, 0x40)).ok()
        }
        Code::Fnstsw_AX | Code::Fstsw_AX => Instruction::with1(code, Register::AX).ok(),
        Code::Feni
        | Code::Fdisi
        | Code::Fsetpm
        | Code::Fnclex
        | Code::Fclex
        | Code::Fninit
        | Code::Finit
        | Code::Fnop => Some(Instruction::with(code)),
        _ => None,
    }
}

fn build_targeted_setup_hotspot_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    let codes = TARGETED_SETUP_HOTSPOT_CODES
        .iter()
        .copied()
        .filter(|&code| code_is_available_in_guest_mode(code, guest_mode))
        .filter(|&code| available_features.contains(required_features_for_sampled_code(code)))
        .collect::<Vec<_>>();
    if codes.is_empty() {
        return None;
    }

    for _ in 0..32 {
        let code = codes[rng.random_range(0..codes.len())];
        let Some(inst) = targeted_setup_hotspot_instruction(guest_mode, code) else {
            continue;
        };
        if let Some(case) = build_single_case_from_inst(rng, guest_mode, inst, allow_memory) {
            return Some(case);
        }
    }

    None
}

fn build_targeted_x87_control_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
) -> Option<GeneratedCase> {
    let codes = TARGETED_X87_CONTROL_CODES
        .iter()
        .copied()
        .filter(|&code| code_is_available_in_guest_mode(code, guest_mode))
        .filter(|&code| {
            allow_memory
                || !matches!(
                    code,
                    Code::Fldcw_m2byte
                        | Code::Fldenv_m14byte
                        | Code::Fldenv_m28byte
                        | Code::Fnstcw_m2byte
                        | Code::Fnstenv_m14byte
                        | Code::Fnstenv_m28byte
                        | Code::Fstcw_m2byte
                        | Code::Fnstsw_m2byte
                        | Code::Fstsw_m2byte
                        | Code::Fsave_m94byte
                        | Code::Fsave_m108byte
                )
        })
        .collect::<Vec<_>>();
    if codes.is_empty() {
        return None;
    }

    for _ in 0..32 {
        let code = codes[rng.random_range(0..codes.len())];
        if let Some(case) =
            build_targeted_x87_control_case_for_code(rng, guest_mode, allow_memory, code)
        {
            return Some(case);
        }
    }

    None
}

fn build_targeted_x87_control_case_for_code(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    code: Code,
) -> Option<GeneratedCase> {
    let inst = targeted_setup_hotspot_instruction(guest_mode, code)?;
    build_single_case_from_inst(rng, guest_mode, inst, allow_memory)
}

fn random_x87_observable_input(rng: &mut impl Rng) -> f64 {
    let whole = rng.random_range(-1000_i32..=1000) as f64;
    let frac = match rng.random_range(0..4) {
        0 => 0.0,
        1 => 0.25,
        2 => 0.5,
        _ => 0.75,
    };
    whole + frac
}

fn seed_nonempty_x87_state(
    request: &mut TestRequest,
    rng: &mut impl Rng,
    depth: usize,
    st0_value: f64,
) {
    request.x87_stack = [0; X87_STACK_SLOTS];
    request.x87_top = rng.random_range(0..X87_STACK_SLOTS) as u8;
    request.x87_tag_abridged = 0;
    request.fp_status &= 0xC7FF;
    request.fp_status |= (u16::from(request.x87_top) & 7) << 11;

    for logical in 0..depth.min(X87_STACK_SLOTS) {
        let physical = ((request.x87_top as usize) + logical) & 7;
        let value = if logical == 0 {
            st0_value
        } else {
            random_x87_observable_input(rng)
        };
        request.x87_stack[physical] = value.to_bits();
        request.x87_tag_abridged |= 1 << physical;
    }
}

fn x87_reg(index: u8) -> Register {
    match index {
        0 => Register::ST0,
        1 => Register::ST1,
        2 => Register::ST2,
        3 => Register::ST3,
        4 => Register::ST4,
        5 => Register::ST5,
        6 => Register::ST6,
        7 => Register::ST7,
        _ => Register::ST0,
    }
}

fn build_seeded_x87_state_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
) -> Option<GeneratedCase> {
    let mem_base = valid_mem_base_reg(guest_mode);
    let code = TARGETED_X87_STATEFUL_CODES[rng.random_range(0..TARGETED_X87_STATEFUL_CODES.len())];
    let instructions = match code {
        Code::Fstp_m64fp => vec![
            Instruction::with1(
                Code::Fstp_m64fp,
                MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_OUTPUT_OFFSET),
            )
            .ok()?,
        ],
        Code::Fabs | Code::Fchs | Code::Fsqrt | Code::Frndint => vec![
            Instruction::with(code),
            Instruction::with1(
                Code::Fstp_m64fp,
                MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_OUTPUT_OFFSET),
            )
            .ok()?,
        ],
        Code::Fistp_m32int | Code::Fisttp_m32int => vec![
            Instruction::with1(
                code,
                MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_OUTPUT_OFFSET),
            )
            .ok()?,
        ],
        Code::Ftst => vec![
            Instruction::with(Code::Ftst),
            Instruction::with1(Code::Fnstsw_AX, Register::AX).ok()?,
        ],
        _ => return None,
    };

    if !allow_memory
        && instructions
            .iter()
            .any(|inst| inst.memory_base() != Register::None)
    {
        return None;
    }

    let encoded = encode_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::Single,
        BuildOptions {
            guest_mode,
            memory_setup: if instructions
                .iter()
                .any(|inst| inst.memory_base() != Register::None)
            {
                MemorySetup::ReadWrite
            } else {
                MemorySetup::None
            },
            seed_frame_pointer: false,
        },
    )?;

    let st0 = match code {
        Code::Fsqrt => random_x87_observable_input(rng).abs() + 0.25,
        Code::Fabs | Code::Fchs | Code::Fstp_m64fp => random_x87_observable_input(rng),
        Code::Frndint => random_x87_observable_input(rng),
        Code::Fistp_m32int | Code::Fisttp_m32int => random_x87_observable_input(rng),
        Code::Ftst => random_x87_observable_input(rng),
        _ => 0.0,
    };
    let depth = match code {
        Code::Fstp_m64fp => rng.random_range(1..=4),
        _ => rng.random_range(1..=3),
    };
    seed_nonempty_x87_state(&mut case.request, rng, depth, st0);
    case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
    case.request.fp_status &= 0xC7FF;
    case.request.fp_status |= (u16::from(case.request.x87_top) & 7) << 11;

    Some(case)
}

fn build_seeded_x87_internal_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let code = TARGETED_X87_INTERNAL_CODES[rng.random_range(0..TARGETED_X87_INTERNAL_CODES.len())];
    build_seeded_x87_internal_case_for_code(rng, guest_mode, code)
}

fn build_seeded_x87_internal_case_for_code(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    code: Code,
) -> Option<GeneratedCase> {
    let sti = rng.random_range(1..=3);
    let inst = match code {
        Code::Fxch_st0_sti
        | Code::Fxch_st0_sti_DDC8
        | Code::Fxch_st0_sti_DFC8
        | Code::Fcom_st0_sti
        | Code::Fcom_st0_sti_DCD0
        | Code::Fcomp_st0_sti
        | Code::Fcomp_st0_sti_DCD8
        | Code::Fcomp_st0_sti_DED0 => Instruction::with2(code, Register::ST0, x87_reg(sti)).ok()?,
        Code::Fld_sti
        | Code::Ffree_sti
        | Code::Ffreep_sti
        | Code::Fst_sti
        | Code::Fstp_sti
        | Code::Fstp_sti_DFD0
        | Code::Fstp_sti_DFD8 => Instruction::with1(code, x87_reg(sti)).ok()?,
        _ => return None,
    };
    let encoded = encode_instructions_for_mode(guest_mode, &[inst])?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::Single,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )?;

    let st0 = random_x87_observable_input(rng);
    seed_nonempty_x87_state(&mut case.request, rng, usize::from(sti) + 1, st0);
    case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
    case.request.fp_status &= 0xC7FF;
    case.request.fp_status |= (u16::from(case.request.x87_top) & 7) << 11;
    Some(case)
}

fn build_targeted_x87_observable_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
) -> Option<GeneratedCase> {
    let mem_base = valid_mem_base_reg(guest_mode);
    let code =
        TARGETED_X87_OBSERVABLE_CODES[rng.random_range(0..TARGETED_X87_OBSERVABLE_CODES.len())];
    let instructions = match code {
        Code::Fstp_m64fp => vec![
            Instruction::with1(
                Code::Fld_m64fp,
                MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_M64_INPUT_OFFSET),
            )
            .ok()?,
            Instruction::with1(
                Code::Fstp_m64fp,
                MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_OUTPUT_OFFSET),
            )
            .ok()?,
        ],
        Code::Fabs | Code::Fchs | Code::Fsqrt | Code::Frndint => vec![
            Instruction::with1(
                Code::Fld_m64fp,
                MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_M64_INPUT_OFFSET),
            )
            .ok()?,
            Instruction::with(code),
            Instruction::with1(
                Code::Fstp_m64fp,
                MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_OUTPUT_OFFSET),
            )
            .ok()?,
        ],
        Code::Fistp_m32int | Code::Fisttp_m32int => vec![
            Instruction::with1(
                Code::Fld_m64fp,
                MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_M64_INPUT_OFFSET),
            )
            .ok()?,
            Instruction::with1(
                code,
                MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_OUTPUT_OFFSET),
            )
            .ok()?,
        ],
        Code::Ftst => vec![
            Instruction::with(Code::Fld1),
            Instruction::with(Code::Ftst),
            Instruction::with1(Code::Fnstsw_AX, Register::AX).ok()?,
        ],
        _ => return None,
    };

    if !allow_memory
        && instructions
            .iter()
            .any(|inst| inst.memory_base() != Register::None)
    {
        return None;
    }

    let encoded = encode_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::Single,
        BuildOptions {
            guest_mode,
            memory_setup: if instructions
                .iter()
                .any(|inst| inst.memory_base() != Register::None)
            {
                MemorySetup::ReadWrite
            } else {
                MemorySetup::None
            },
            seed_frame_pointer: false,
        },
    )?;

    match code {
        Code::Fstp_m64fp | Code::Fabs | Code::Fchs | Code::Frndint => {
            let input = random_x87_observable_input(rng);
            let offset = request_memory_operand_offset(&case.request, &case.instructions[0], 8)?;
            case.request.mem_init[offset..offset + 8].copy_from_slice(&input.to_le_bytes());
            case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
            case.request.fp_status = 0;
        }
        Code::Fsqrt => {
            let input = random_x87_observable_input(rng).abs() + 0.25;
            let offset = request_memory_operand_offset(&case.request, &case.instructions[0], 8)?;
            case.request.mem_init[offset..offset + 8].copy_from_slice(&input.to_le_bytes());
            case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
            case.request.fp_status = 0;
        }
        Code::Fistp_m32int | Code::Fisttp_m32int => {
            let input = random_x87_observable_input(rng);
            let offset = request_memory_operand_offset(&case.request, &case.instructions[0], 8)?;
            case.request.mem_init[offset..offset + 8].copy_from_slice(&input.to_le_bytes());
            case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
            case.request.fp_status = 0;
        }
        Code::Ftst => {
            case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
            case.request.fp_status = 0;
        }
        _ => {}
    }

    requested_code_matches_program(code, &case.instructions).then_some(case)
}

fn targeted_return_focus_codes(guest_mode: GuestMode) -> &'static [Code] {
    match guest_mode {
        GuestMode::X86_64 => TARGETED_RETURN_FOCUS_CODES_X64,
        GuestMode::X86 => TARGETED_RETURN_FOCUS_CODES_X86,
    }
}

fn build_targeted_return_focus_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let codes = targeted_return_focus_codes(guest_mode);
    let code = codes[rng.random_range(0..codes.len())];
    deterministic_case_for_code(rng, guest_mode, false, X86Features::all_known(), code)
}

fn build_scalar_fp_condition_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Vec<GeneratedCase> {
    [
        Code::Ucomiss_xmm_xmmm32,
        Code::Ucomisd_xmm_xmmm64,
        Code::Comiss_xmm_xmmm32,
        Code::Comisd_xmm_xmmm64,
    ]
    .into_iter()
    .filter_map(|code| build_scalar_fp_condition_case(rng, guest_mode, code))
    .collect()
}

fn build_scalar_fp_condition_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    compare: Code,
) -> Option<GeneratedCase> {
    let instructions = vec![
        Instruction::with2(Code::Cmp_rm32_r32, Register::EDI, Register::EDI).ok()?,
        Instruction::with2(compare, Register::XMM0, Register::XMM1).ok()?,
        Instruction::with1(Code::Setb_rm8, Register::AL).ok()?,
        Instruction::with2(Code::Xor_rm32_r32, Register::ECX, Register::ECX).ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base.request;
    request.gpr[0] = (request.gpr[0] & !0xff) | 0xaa;
    request.mxcsr = DEFAULT_MXCSR;
    request.xmm[0] = [0; VECTOR_REG_SIZE];
    request.xmm[1] = [0; VECTOR_REG_SIZE];
    match compare {
        Code::Ucomiss_xmm_xmmm32 | Code::Comiss_xmm_xmmm32 => {
            request.xmm[0][..4].copy_from_slice(&1.0f32.to_le_bytes());
            request.xmm[1][..4].copy_from_slice(&2.0f32.to_le_bytes());
        }
        Code::Ucomisd_xmm_xmmm64 | Code::Comisd_xmm_xmmm64 => {
            request.xmm[0][..8].copy_from_slice(&1.0f64.to_le_bytes());
            request.xmm[1][..8].copy_from_slice(&2.0f64.to_le_bytes());
        }
        _ => return None,
    }
    rebuild_case_from_request(request, base.instructions, CaseKind::FocusedSequence)
}

fn build_targeted_flag_join_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x39, 0xF7, // cmp rdi, rsi
            0x75, 0x03, // jne over padding to setb
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x0F, 0x92, 0xC1, // setb cl
        ],
        GuestMode::X86 => &[
            0x39, 0xF7, // cmp edi, esi
            0x75, 0x03, // jne over padding to setb
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x0F, 0x92, 0xC1, // setb cl
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
    request.gpr[1] = (request.gpr[1] & !0xff) | 0xaa;
    request.gpr[4] = guest_rsp(guest_mode);
    request.gpr[6] = 5;
    request.gpr[7] = 4;
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_flag_join_signed_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x39, 0xF7, // cmp rdi, rsi
            0x75, 0x03, // jne over padding to setl
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x0F, 0x9C, 0xC1, // setl cl
        ],
        GuestMode::X86 => &[
            0x39, 0xF7, // cmp edi, esi
            0x75, 0x03, // jne over padding to setl
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x0F, 0x9C, 0xC1, // setl cl
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
    request.gpr[1] = (request.gpr[1] & !0xff) | 0xaa;
    request.gpr[4] = guest_rsp(guest_mode);
    match guest_mode {
        GuestMode::X86_64 => {
            request.gpr[6] = 1;
            request.gpr[7] = u64::MAX - 1;
        }
        GuestMode::X86 => {
            request.gpr[6] = 1;
            request.gpr[7] = 0xffff_fffe;
        }
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_flag_join_parity_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x39, 0xF7, // cmp rdi, rsi
            0x75, 0x03, // jne over padding to setp
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x0F, 0x9A, 0xC1, // setp cl
        ],
        GuestMode::X86 => &[
            0x39, 0xF7, // cmp edi, esi
            0x75, 0x03, // jne over padding to setp
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x0F, 0x9A, 0xC1, // setp cl
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
    request.gpr[1] = (request.gpr[1] & !0xff) | 0xaa;
    request.gpr[4] = guest_rsp(guest_mode);
    request.gpr[6] = 1;
    request.gpr[7] = 0;
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_flag_join_overflow_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x39, 0xF7, // cmp rdi, rsi
            0x75, 0x03, // jne over padding to seto
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x0F, 0x90, 0xC1, // seto cl
        ],
        GuestMode::X86 => &[
            0x39, 0xF7, // cmp edi, esi
            0x75, 0x03, // jne over padding to seto
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x0F, 0x90, 0xC1, // seto cl
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
    request.gpr[1] = (request.gpr[1] & !0xff) | 0xaa;
    request.gpr[4] = guest_rsp(guest_mode);
    match guest_mode {
        GuestMode::X86_64 => {
            request.gpr[6] = u64::MAX;
            request.gpr[7] = i64::MAX as u64;
        }
        GuestMode::X86 => {
            request.gpr[6] = 0xffff_ffff;
            request.gpr[7] = 0x7fff_ffff;
        }
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_flag_join_sbb_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x39, 0xF7, // cmp rdi, rsi
            0x75, 0x03, // jne over padding to sbb
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x48, 0x19, 0xC9, // sbb rcx, rcx
        ],
        GuestMode::X86 => &[
            0x39, 0xF7, // cmp edi, esi
            0x75, 0x03, // jne over padding to sbb
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x19, 0xC9, // sbb ecx, ecx
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
    request.gpr[1] = 0x1234_5678_9abc_def0;
    request.gpr[4] = guest_rsp(guest_mode);
    request.gpr[6] = 5;
    request.gpr[7] = 4;
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_flag_join_cmov_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x39, 0xF7, // cmp rdi, rsi
            0x75, 0x03, // jne over padding to cmovb
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x48, 0x0F, 0x42, 0xC2, // cmovb rax, rdx
        ],
        GuestMode::X86 => &[
            0x39, 0xF7, // cmp edi, esi
            0x75, 0x03, // jne over padding to cmovb
            0x90, 0x90, 0x90, // padding skipped on the taken edge
            0x0F, 0x42, 0xC2, // cmovb eax, edx
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
    request.gpr[0] = 0x1111_2222_3333_4444;
    request.gpr[2] = 0xfeed_face_cafe_babe;
    request.gpr[4] = guest_rsp(guest_mode);
    request.gpr[6] = 5;
    request.gpr[7] = 4;
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_lazy_flag_source_clobber_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x49, 0xFF, 0xC7, // inc r15
            0x49, 0x87, 0xC7, // xchg r15, rax
            0x0F, 0x9A, 0xC1, // setp cl
        ],
        GuestMode::X86 => &[
            0xFF, 0xC7, // inc edi
            0x87, 0xC7, // xchg edi, eax
            0x0F, 0x9A, 0xC1, // setp cl
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
    request.gpr[0] = 1;
    request.gpr[1] = (request.gpr[1] & !0xff) | 0xaa;
    request.gpr[4] = guest_rsp(guest_mode);
    match guest_mode {
        GuestMode::X86_64 => request.gpr[15] = 0xff,
        GuestMode::X86 => request.gpr[7] = 0xff,
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_cmp_imm_source_clobber_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x49, 0x83, 0xFD, 0x01, // cmp r13,1
            0x41, 0xBD, 0x02, 0x00, 0x00, 0x00, // mov r13d,2
        ],
        GuestMode::X86 => &[
            0x83, 0xF8, 0x01, // cmp eax,1
            0xB8, 0x02, 0x00, 0x00, 0x00, // mov eax,2
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
    request.gpr[13] = 0;
    request.gpr[4] = guest_rsp(guest_mode);
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_segment_limit_cases(rng: &mut impl Rng, guest_mode: GuestMode) -> Vec<GeneratedCase> {
    let valid = match guest_mode {
        GuestMode::X86_64 => 0x33,
        GuestMode::X86 => 0x23,
    };

    let mut cases = Vec::with_capacity(4);
    let register = [0x0f, 0x03, 0xc1, 0x0f, 0x94, 0xc3]; // lsl eax,ecx; setz bl
    if let Some(instructions) = decode_program_for_mode(guest_mode, &register) {
        for selector in [valid, 0] {
            let mut request = build_request_for_mode(rng, &register, MemorySetup::None, guest_mode);
            request.gpr[0] = 0x1122_3344_5566_7788;
            request.gpr[1] = selector;
            request.gpr[3] = 0xa5a5_a5a5_a5a5_a5a5;
            request.gpr[4] = guest_rsp(guest_mode);
            refresh_stack_init(&mut request);
            cases.extend(finalize_case_from_request(
                &mut request,
                instructions.clone(),
                &register,
                CaseKind::FocusedSequence,
            ));
        }
    }

    let memory = [0x0f, 0x03, 0x07, 0x0f, 0x94, 0xc3]; // lsl eax,[rdi]; setz bl
    if let Some(instructions) = decode_program_for_mode(guest_mode, &memory) {
        for selector in [valid, 0] {
            let mut request =
                build_request_for_mode(rng, &memory, MemorySetup::ReadWrite, guest_mode);
            request.gpr[0] = 0x1122_3344_5566_7788;
            request.gpr[3] = 0xa5a5_a5a5_a5a5_a5a5;
            request.gpr[4] = guest_rsp(guest_mode);
            let offset = (request.gpr[7] - request.mem_base) as usize;
            request.mem_init[offset..offset + 2].copy_from_slice(&(selector as u16).to_le_bytes());
            refresh_stack_init(&mut request);
            cases.extend(finalize_case_from_request(
                &mut request,
                instructions.clone(),
                &memory,
                CaseKind::FocusedSequence,
            ));
        }
    }
    cases
}

fn build_addr32_eip_relative_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Vec<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return Vec::new();
    }

    const BASE: u64 = 0x4000_0000;
    const TARGET: u64 = BASE + 0x80;
    const VALUE: u32 = 0x2233_4455;
    let next_eip = (guest_encode_rip(guest_mode) + 7) as u32;
    let displacement = (TARGET as u32).wrapping_sub(next_eip).to_le_bytes();
    let mut cases = Vec::with_capacity(2);

    for opcode in [0x03, 0x8d] {
        let encoded = [
            0x67,
            opcode,
            0x2d,
            displacement[0],
            displacement[1],
            displacement[2],
            displacement[3],
        ];
        let Some(instructions) = decode_program_for_mode(guest_mode, &encoded) else {
            continue;
        };
        let mut request = build_request_for_mode(rng, &encoded, MemorySetup::ReadWrite, guest_mode);
        request.mem_base = BASE;
        request.gpr[4] = guest_rsp(guest_mode);
        request.gpr[5] = 0xffff_ffff_0000_0100;
        request.mem_init[0x80..0x84].copy_from_slice(&VALUE.to_le_bytes());
        refresh_stack_init(&mut request);
        cases.extend(finalize_case_from_request(
            &mut request,
            instructions,
            &encoded,
            CaseKind::FocusedSequence,
        ));
    }
    cases
}

fn build_return_fault_cases(rng: &mut impl Rng, guest_mode: GuestMode) -> Vec<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return Vec::new();
    }

    let encoded = [0xc9, 0xc3]; // leave; ret
    let Some(instructions) = decode_program_for_mode(guest_mode, &encoded) else {
        return Vec::new();
    };
    let mut cases = Vec::with_capacity(3);

    let mut leave_fault = build_request_for_mode(rng, &encoded, MemorySetup::None, guest_mode);
    leave_fault.gpr[4] = guest_rsp(guest_mode);
    leave_fault.gpr[5] = guest_mem_base(guest_mode);
    refresh_stack_init(&mut leave_fault);
    cases.extend(finalize_case_from_request(
        &mut leave_fault,
        instructions.clone(),
        &encoded,
        CaseKind::FaultChain,
    ));

    let mut ret_fault = build_request_for_mode(rng, &encoded, MemorySetup::None, guest_mode);
    ret_fault.gpr[4] = guest_rsp(guest_mode);
    ret_fault.gpr[5] = ret_fault.gpr[4] - 16;
    refresh_stack_init(&mut ret_fault);
    let frame = ret_fault.gpr[5];
    let saved_frame = 0x1122_3344_5566_7788_u64.to_le_bytes();
    let noncanonical_return = 0x0100_0000_0000_0000_u64.to_le_bytes();
    if write_stack_bytes(&mut ret_fault, frame, &saved_frame).is_none()
        || write_stack_bytes(&mut ret_fault, frame + 8, &noncanonical_return).is_none()
    {
        return cases;
    }
    cases.extend(finalize_case_from_request(
        &mut ret_fault,
        instructions,
        &encoded,
        CaseKind::FaultChain,
    ));

    let encoded = [0x66, 0xc2, 0x08, 0x00]; // ret 8 with ignored operand-size prefix
    let Some(instructions) = decode_program_for_mode(guest_mode, &encoded) else {
        return cases;
    };
    let mut request = build_request_for_mode(rng, &encoded, MemorySetup::None, guest_mode);
    let target_bytes = 8_u64.to_le_bytes();
    request.gpr[4] = guest_rsp(guest_mode) - target_bytes.len() as u64 - 8;
    refresh_stack_init(&mut request);
    let return_rsp = request.gpr[4];
    if write_stack_bytes(&mut request, return_rsp, &target_bytes).is_none() {
        return cases;
    }
    cases.extend(finalize_case_from_request(
        &mut request,
        instructions,
        &encoded,
        CaseKind::FaultChain,
    ));
    cases
}

fn build_x87_exception_delivery_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Vec<GeneratedCase> {
    let mut cases = Vec::with_capacity(15);
    for encoded in [
        &[0x9b][..], // wait
        &[
            0x4d, 0x21, 0xcb, // and r11,r9
            0x66, 0x4d, 0x0f, 0x38, 0xf6, 0xdc, // adcx r11,r12
            0xd9, 0xd0, // fnop
        ][..],
    ] {
        let Some(instructions) = decode_program_for_mode(guest_mode, encoded) else {
            continue;
        };
        for bit in 0..6 {
            let mut request = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
            request.gpr[4] = guest_rsp(guest_mode);
            refresh_stack_init(&mut request);
            request.fp_status = 1 << bit;
            request.fp_control = 0x037f & !(1 << bit);
            cases.extend(finalize_case_from_request(
                &mut request,
                instructions.clone(),
                encoded,
                CaseKind::FaultChain,
            ));
        }
        let mut masked = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
        masked.gpr[4] = guest_rsp(guest_mode);
        refresh_stack_init(&mut masked);
        masked.fp_status = 0x003f;
        masked.fp_control = 0x037f;
        cases.extend(finalize_case_from_request(
            &mut masked,
            instructions,
            encoded,
            CaseKind::FocusedSequence,
        ));
    }
    let encoded = [0xd9, 0xd9]; // fstpnce st(1),st(0)
    if let Some(instructions) = decode_program_for_mode(guest_mode, &encoded) {
        let mut request = build_request_for_mode(rng, &encoded, MemorySetup::None, guest_mode);
        request.gpr[4] = guest_rsp(guest_mode);
        request.fp_status = 0;
        request.fp_control = 0x037f;
        request.x87_top = 0;
        request.x87_tag_abridged = 0;
        refresh_stack_init(&mut request);
        cases.extend(finalize_case_from_request(
            &mut request,
            instructions,
            &encoded,
            CaseKind::FocusedSequence,
        ));
    }
    cases
}

fn build_targeted_cmp_imm_return_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    let encoded = [
        0x41, 0x83, 0xFD, 0x07, // cmp r13d,7
        0xC3, // ret
    ];
    let instructions = decode_program_for_mode(guest_mode, &encoded)?;
    let mut request = build_request_for_mode(rng, &encoded, MemorySetup::None, guest_mode);
    let return_rsp = guest_rsp(guest_mode).checked_sub(8)?;
    request.gpr[4] = return_rsp;
    request.gpr[13] = 7;
    refresh_stack_init(&mut request);
    let target_rip = guest_encode_rip(guest_mode).checked_add(encoded.len() as u64)?;
    write_stack_bytes(&mut request, return_rsp, &target_rip.to_le_bytes())?;

    finalize_case_from_request(
        &mut request,
        instructions,
        &encoded,
        CaseKind::FocusedSequence,
    )
}

pub(crate) fn build_wide_flag_home_store_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Vec<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return Vec::new();
    }

    const AND_STORE: &[u8] = &[
        0x48, 0x23, 0xc8, // and rcx, rax
        0x48, 0x89, 0x0b, // mov [rbx], rcx
    ];
    const OR_STORE: &[u8] = &[
        0x48, 0x0b, 0xc8, // or rcx, rax
        0x48, 0x89, 0x0b, // mov [rbx], rcx
    ];
    const XOR_STORE: &[u8] = &[
        0x48, 0x33, 0xc8, // xor rcx, rax
        0x48, 0x89, 0x0b, // mov [rbx], rcx
    ];
    const ADD_STORE: &[u8] = &[
        0x48, 0x03, 0xc8, // add rcx, rax
        0x48, 0x89, 0x0b, // mov [rbx], rcx
    ];
    const AND_ALU: &[u8] = &[
        0x48, 0x23, 0xc8, // and rcx, rax
        0x48, 0x03, 0xd1, // add rdx, rcx
    ];

    [AND_STORE, OR_STORE, XOR_STORE, ADD_STORE, AND_ALU]
        .into_iter()
        .filter_map(|encoded| {
            let instructions = decode_program_for_mode(guest_mode, encoded)?;
            let mut request =
                build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
            request.gpr[0] = 0x1111_2222_3333_4444;
            request.gpr[1] = 0xaaaa_bbbb_cccc_dddd;
            request.gpr[2] = 0x0123_4567_89ab_cdef;
            request.gpr[3] = request.mem_base + 0x200;
            request.gpr[4] = guest_rsp(guest_mode);
            refresh_stack_init(&mut request);
            finalize_case_from_request(
                &mut request,
                instructions,
                encoded,
                CaseKind::FocusedSequence,
            )
        })
        .collect()
}

fn build_targeted_rmw_exit_pf_source_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = &[
        0x8B, 0x9F, 0xF8, 0x10, 0x00, 0x00, // mov ebx, [rdi/edi+10F8h]
        0x89, 0x9D, 0x08, 0x11, 0x00, 0x00, // mov [rbp/ebp+1108h], ebx
        0x01, 0x9C, 0x87, 0x08, 0x12, 0x00, 0x00, // add [rdi/edi+rax/eax*4+1208h], ebx
    ];
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
    request.gpr[0] = 4;
    request.gpr[4] = guest_rsp(guest_mode);
    request.gpr[5] = request.mem_base;
    request.gpr[7] = request.mem_base;
    request.mem_init[0x10f8..0x10fc].copy_from_slice(&0xc317_62c9_u32.to_le_bytes());
    request.mem_init[0x1218..0x121c].copy_from_slice(&0xb473_ca61_u32.to_le_bytes());
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_exit_deferred_af_source_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    let encoded: &[u8] = &[
        0x48, 0xBF, 0xC8, 0x01, 0x00, 0x10, 0x00, 0x50, 0x00, 0x00, // mov rdi, 5000100001C8h
        0x48, 0x39, 0x17, // cmp [rdi], rdx
    ];
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
    request.gpr[2] = 0x2ae6_8de2_9531_cf7c;
    request.gpr[4] = guest_rsp(guest_mode);
    request.mem_init[0x1c8..0x1d0].copy_from_slice(&0x35b1_150d_7e48_4725_u64.to_le_bytes());
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_i386_stack_pair_restore_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86 {
        return None;
    }

    let encoded: &[u8] = &[
        0x56, // push esi
        0x53, // push ebx
        0x31, 0xDB, // xor ebx, ebx
        0x31, 0xF6, // xor esi, esi
        0x5B, // pop ebx
        0x5E, // pop esi
        0x8B, 0x43, 0x1C, // mov eax, [ebx+1Ch]
        0x31, 0xF0, // xor eax, esi
    ];
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
    request.gpr[3] = request.mem_base + 0x100;
    request.gpr[4] = guest_rsp(guest_mode);
    request.gpr[6] = 0x1357_9bdf;
    let marker_offset = 0x100 + 0x1c;
    request.mem_init[marker_offset..marker_offset + 4]
        .copy_from_slice(&0xfeed_c0de_u32.to_le_bytes());
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_lazy_flag_fault_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x49, 0xFF, 0xC7, // inc r15
            0x48, 0x89, 0x1E, // mov [rsi], rbx
        ],
        GuestMode::X86 => &[
            0xFF, 0xC7, // inc edi
            0x89, 0x1E, // mov [esi], ebx
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request =
        build_request_for_mode(rng, encoded, MemorySetup::ReadWriteThenReadOnly, guest_mode);
    request.gpr[0] = 1;
    request.gpr[3] = 0x1122_3344_5566_7788;
    request.gpr[4] = guest_rsp(guest_mode);
    request.gpr[6] = request.mem_base + fault_protect_granule() as u64;
    match guest_mode {
        GuestMode::X86_64 => request.gpr[15] = 0xff,
        GuestMode::X86 => request.gpr[7] = 0xff,
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_faulting_rmw_flag_cases(rng: &mut impl Rng, guest_mode: GuestMode) -> Vec<GeneratedCase> {
    let programs: &[&[u8]] = match guest_mode {
        GuestMode::X86_64 => &[
            &[0x48, 0xf7, 0x1e],       // neg qword [rsi]
            &[0x48, 0x83, 0x06, 0x01], // add qword [rsi],1
            &[0x48, 0x83, 0x2e, 0x01], // sub qword [rsi],1
            &[0x48, 0xff, 0x06],       // inc qword [rsi]
            &[0x48, 0xff, 0x0e],       // dec qword [rsi]
            &[0x48, 0x83, 0x26, 0x7f], // and qword [rsi],7f
            &[0x48, 0xd1, 0x26],       // shl qword [rsi],1
            &[
                0x48, 0x85, 0xc0, // test rax,rax
                0x48, 0xf7, 0x1e, // neg qword [rsi]
            ],
            &[0x10, 0x16],                               // adc byte [rsi],dl
            &[0x66, 0x11, 0x16],                         // adc word [rsi],dx
            &[0x48, 0x11, 0x16],                         // adc qword [rsi],rdx
            &[0x18, 0x16],                               // sbb byte [rsi],dl
            &[0x66, 0x19, 0x16],                         // sbb word [rsi],dx
            &[0x48, 0x19, 0x16],                         // sbb qword [rsi],rdx
            &[0x48, 0x83, 0xc0, 0x00, 0x48, 0x11, 0x16], // add rax,0; adc [rsi],rdx
            &[0x48, 0x83, 0xc0, 0x00, 0x48, 0x19, 0x16], // add rax,0; sbb [rsi],rdx
        ],
        GuestMode::X86 => &[
            &[0xf7, 0x1e],       // neg dword [esi]
            &[0x83, 0x06, 0x01], // add dword [esi],1
            &[0x83, 0x2e, 0x01], // sub dword [esi],1
            &[0xff, 0x06],       // inc dword [esi]
            &[0xff, 0x0e],       // dec dword [esi]
            &[0x83, 0x26, 0x7f], // and dword [esi],7f
            &[0xd1, 0x26],       // shl dword [esi],1
            &[
                0x85, 0xc0, // test eax,eax
                0xf7, 0x1e, // neg dword [esi]
            ],
            &[0x10, 0x16],                   // adc byte [esi],dl
            &[0x66, 0x11, 0x16],             // adc word [esi],dx
            &[0x11, 0x16],                   // adc dword [esi],edx
            &[0x18, 0x16],                   // sbb byte [esi],dl
            &[0x66, 0x19, 0x16],             // sbb word [esi],dx
            &[0x19, 0x16],                   // sbb dword [esi],edx
            &[0x83, 0xc0, 0x00, 0x11, 0x16], // add eax,0; adc [esi],edx
            &[0x83, 0xc0, 0x00, 0x19, 0x16], // add eax,0; sbb [esi],edx
        ],
    };
    let mut cases = Vec::with_capacity(programs.len());
    for &encoded in programs {
        let Some(instructions) = decode_program_for_mode(guest_mode, encoded) else {
            continue;
        };
        let mut request =
            build_request_for_mode(rng, encoded, MemorySetup::ReadWriteThenReadOnly, guest_mode);
        request.gpr[0] = u64::MAX;
        request.gpr[2] = u64::MAX;
        request.gpr[4] = guest_rsp(guest_mode);
        request.gpr[6] = request.mem_base
            + fault_protect_granule() as u64
            + 2 * core::mem::size_of::<u64>() as u64;
        request.mem_init.fill(0xff);
        request.rflags = 0x203;
        refresh_stack_init(&mut request);
        cases.extend(finalize_case_from_request(
            &mut request,
            instructions,
            encoded,
            CaseKind::FaultChain,
        ));
    }
    cases
}

fn build_carry_rmw_edge_cases(rng: &mut impl Rng, guest_mode: GuestMode) -> Vec<GeneratedCase> {
    let programs: &[&[u8]] = match guest_mode {
        GuestMode::X86_64 => &[
            &[0x10, 0x16],                               // adc byte [rsi],dl
            &[0x66, 0x11, 0x16],                         // adc word [rsi],dx
            &[0x48, 0x11, 0x16],                         // adc qword [rsi],rdx
            &[0x18, 0x16],                               // sbb byte [rsi],dl
            &[0x66, 0x19, 0x16],                         // sbb word [rsi],dx
            &[0x48, 0x19, 0x16],                         // sbb qword [rsi],rdx
            &[0x48, 0x83, 0xc0, 0x01, 0x48, 0x11, 0x16], // add rax,1; adc [rsi],rdx
            &[0x48, 0x83, 0xc0, 0x01, 0x48, 0x19, 0x16], // add rax,1; sbb [rsi],rdx
        ],
        GuestMode::X86 => &[
            &[0x10, 0x16],                   // adc byte [esi],dl
            &[0x66, 0x11, 0x16],             // adc word [esi],dx
            &[0x11, 0x16],                   // adc dword [esi],edx
            &[0x18, 0x16],                   // sbb byte [esi],dl
            &[0x66, 0x19, 0x16],             // sbb word [esi],dx
            &[0x19, 0x16],                   // sbb dword [esi],edx
            &[0x83, 0xc0, 0x01, 0x11, 0x16], // add eax,1; adc [esi],edx
            &[0x83, 0xc0, 0x01, 0x19, 0x16], // add eax,1; sbb [esi],edx
        ],
    };

    programs
        .iter()
        .filter_map(|&encoded| {
            let instructions = decode_program_for_mode(guest_mode, encoded)?;
            let mut request =
                build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
            request.gpr[0] = u64::MAX;
            request.gpr[2] = u64::MAX;
            request.gpr[4] = guest_rsp(guest_mode);
            request.gpr[6] = request.mem_base + 0x100;
            request.mem_init.fill(0xff);
            request.rflags = 0x203;
            refresh_stack_init(&mut request);
            finalize_case_from_request(
                &mut request,
                instructions,
                encoded,
                CaseKind::FocusedSequence,
            )
        })
        .collect()
}

fn build_targeted_setcc_address_matrix_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x39, 0xC2, // cmp rdx, rax
            0x41, 0x0F, 0x93, 0x87, 0x73, 0xFF, 0x00, 0x00, // setae [r15+0xff73]
            0x90, // keep this as a multi-instruction focused sequence
        ],
        GuestMode::X86 => &[
            0x39, 0xC2, // cmp edx, eax
            0x0F, 0x93, 0x87, 0x73, 0xFF, 0x00, 0x00, // setae [edi+0xff73]
            0x90, // keep this as a multi-instruction focused sequence
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    debug_assert!(instructions.iter().any(|inst| {
        inst.code() == Code::Setae_rm8
            && inst.memory_displacement64() == SETCC_ADDRESS_MATRIX_DISPLACEMENT
    }));
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
    request.mem_base = guest_mem_base(guest_mode);
    request.mem_len = MAX_MEM_BYTES as u32;
    request.mem_layout = MemoryLayout::ReadWrite;
    request.mem_init[..MAX_MEM_BYTES].fill(0);
    request.gpr[0] = 4;
    request.gpr[2] = 5;
    request.gpr[4] = guest_rsp(guest_mode);
    match guest_mode {
        GuestMode::X86_64 => request.gpr[15] = request.mem_base,
        GuestMode::X86 => request.gpr[7] = request.mem_base,
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_indexed_setcc_address_matrix_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x39, 0xC2, // cmp rdx, rax
            0x41, 0x0F, 0x93, 0x84, 0x47, 0x73, 0xFF, 0x00, 0x00, // setae [r15+rax*2+0xff73]
            0x90, // keep this as a multi-instruction focused sequence
        ],
        GuestMode::X86 => &[
            0x39, 0xC2, // cmp edx, eax
            0x0F, 0x93, 0x84, 0x47, 0x73, 0xFF, 0x00, 0x00, // setae [edi+eax*2+0xff73]
            0x90, // keep this as a multi-instruction focused sequence
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
    request.mem_base = guest_mem_base(guest_mode);
    request.mem_len = MAX_MEM_BYTES as u32;
    request.mem_layout = MemoryLayout::ReadWrite;
    request.mem_init[..MAX_MEM_BYTES].fill(0);
    request.gpr[0] = 4;
    request.gpr[2] = 5;
    request.gpr[4] = guest_rsp(guest_mode);
    match guest_mode {
        GuestMode::X86_64 => request.gpr[15] = request.mem_base,
        GuestMode::X86 => request.gpr[7] = request.mem_base,
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_negative_setcc_address_matrix_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x39, 0xC2, // cmp rdx, rax
            0x41, 0x0F, 0x93, 0x87, 0xFF, 0xEF, 0xFF, 0xFF, // setae [r15-0x1001]
            0x90, // keep this as a multi-instruction focused sequence
        ],
        GuestMode::X86 => &[
            0x39, 0xC2, // cmp edx, eax
            0x0F, 0x93, 0x87, 0xFF, 0xEF, 0xFF, 0xFF, // setae [edi-0x1001]
            0x90, // keep this as a multi-instruction focused sequence
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
    request.mem_base = guest_mem_base(guest_mode);
    request.mem_len = MAX_MEM_BYTES as u32;
    request.mem_layout = MemoryLayout::ReadWrite;
    request.mem_init[..MAX_MEM_BYTES].fill(0);
    request.gpr[0] = 4;
    request.gpr[2] = 5;
    request.gpr[4] = guest_rsp(guest_mode);
    match guest_mode {
        GuestMode::X86_64 => request.gpr[15] = request.mem_base + 0x2000,
        GuestMode::X86 => request.gpr[7] = request.mem_base + 0x2000,
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_special_base_setcc_address_matrix_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x39, 0xC2, // cmp rdx, rax
            0x41, 0x0F, 0x93, 0x85, 0x73, 0x10, 0x00, 0x00, // setae [r13+0x1073]
            0x41, 0x0F, 0x93, 0x84, 0x85, 0x73, 0x20, 0x00, 0x00, // setae [r13+rax*4+0x2073]
        ],
        GuestMode::X86 => &[
            0x39, 0xC2, // cmp edx, eax
            0x0F, 0x93, 0x85, 0x73, 0x10, 0x00, 0x00, // setae [ebp+0x1073]
            0x0F, 0x93, 0x84, 0x85, 0x73, 0x20, 0x00, 0x00, // setae [ebp+eax*4+0x2073]
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
    request.mem_base = guest_mem_base(guest_mode);
    request.mem_len = MAX_MEM_BYTES as u32;
    request.mem_layout = MemoryLayout::ReadWrite;
    request.mem_init[..MAX_MEM_BYTES].fill(0);
    request.gpr[0] = 4;
    request.gpr[2] = 5;
    request.gpr[4] = guest_rsp(guest_mode);
    match guest_mode {
        GuestMode::X86_64 => request.gpr[13] = request.mem_base,
        GuestMode::X86 => request.gpr[5] = request.mem_base,
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_targeted_address_helper_surface_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x8b, 0x9f, 0xf8, 0x10, 0x00, 0x00, // mov rbx, [rdi+0x10f8]
            0x49, 0x89, 0x9d, 0x08, 0x11, 0x00, 0x00, // mov [r13+0x1108], rbx
            0x48, 0x01, 0x9c, 0x87, 0x08, 0x12, 0x00, 0x00, // add [rdi+rax*4+0x1208], rbx
        ],
        GuestMode::X86 => &[
            0x8b, 0x9f, 0xf8, 0x10, 0x00, 0x00, // mov ebx, [edi+0x10f8]
            0x89, 0x9d, 0x08, 0x11, 0x00, 0x00, // mov [ebp+0x1108], ebx
            0x01, 0x9c, 0x87, 0x08, 0x12, 0x00, 0x00, // add [edi+eax*4+0x1208], ebx
        ],
    };
    let decoded = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
    request.mem_base = guest_mem_base(guest_mode);
    request.mem_len = MAX_MEM_BYTES as u32;
    request.mem_layout = MemoryLayout::ReadWrite;
    rng.fill(&mut request.mem_init[..MAX_MEM_BYTES]);
    request.gpr[4] = guest_rsp(guest_mode);
    request.gpr[0] = 4;
    match guest_mode {
        GuestMode::X86_64 => {
            request.gpr[7] = request.mem_base;
            request.gpr[13] = request.mem_base;
        }
        GuestMode::X86 => {
            request.gpr[7] = request.mem_base;
            request.gpr[5] = request.mem_base;
        }
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(&mut request, decoded, encoded, CaseKind::FocusedSequence)
}

fn build_subword_disp_case(rng: &mut impl Rng, guest_mode: GuestMode) -> Option<GeneratedCase> {
    let base = valid_mem_base_reg(guest_mode);
    let mut instructions = vec![
        Instruction::with2(
            Code::Mov_r8_rm8,
            Register::AL,
            MemoryOperand::with_base_displ(base, -1),
        )
        .ok()?,
        Instruction::with2(
            Code::Mov_rm8_r8,
            MemoryOperand::with_base_displ(base, -33),
            Register::CL,
        )
        .ok()?,
        Instruction::with2(
            Code::Mov_r16_rm16,
            Register::BX,
            MemoryOperand::with_base_displ(base, -3),
        )
        .ok()?,
        Instruction::with2(
            Code::Mov_rm16_r16,
            MemoryOperand::with_base_displ(base, -35),
            Register::CX,
        )
        .ok()?,
        Instruction::with2(
            Code::Mov_r32_rm32,
            Register::EDX,
            MemoryOperand::with_base_displ(base, -5),
        )
        .ok()?,
        Instruction::with2(
            Code::Mov_rm32_r32,
            MemoryOperand::with_base_displ(base, -37),
            Register::ECX,
        )
        .ok()?,
    ];
    if guest_mode == GuestMode::X86_64 {
        instructions.push(
            Instruction::with2(
                Code::Mov_r64_rm64,
                Register::RAX,
                MemoryOperand::with_base_displ(base, -9),
            )
            .ok()?,
        );
        instructions.push(
            Instruction::with2(
                Code::Mov_rm64_r64,
                MemoryOperand::with_base_displ(base, -41),
                Register::RCX,
            )
            .ok()?,
        );
    }

    let encoded = encode_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut request = build_request_for_mode(rng, &encoded, MemorySetup::ReadWrite, guest_mode);
    request.mem_base = guest_mem_base(guest_mode);
    request.mem_len = MAX_MEM_BYTES as u32;
    request.mem_layout = MemoryLayout::ReadWrite;
    rng.fill(&mut request.mem_init[..MAX_MEM_BYTES]);
    request.gpr[4] = guest_rsp(guest_mode);
    request.gpr[7] = request.mem_base + 0x4000;
    refresh_stack_init(&mut request);

    finalize_case_from_request(&mut request, decoded, &encoded, CaseKind::FocusedSequence)
}

fn build_targeted_no_base_rm_fault_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let encoded: &[u8] = match guest_mode {
        GuestMode::X86_64 => &[
            0x48, 0x89, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, // mov [disp32=0], rax
            0x90, // keep this as a multi-instruction focused sequence
        ],
        GuestMode::X86 => &[
            0x89, 0x05, 0x00, 0x00, 0x00, 0x00, // mov [disp32=0], eax
            0x90, // keep this as a multi-instruction focused sequence
        ],
    };
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::None, guest_mode);
    request.gpr[4] = guest_rsp(guest_mode);
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_implicit_memory_fault_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Vec<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return Vec::new();
    }

    // Non-canonical under both 48-bit and LA57 user virtual-address models.
    // Some native x86 oracles enable LA57, where 1<<48 is still canonical.
    const NONCANONICAL: u64 = 0x0100_0000_0000_0000;
    let specs: &[(&[u8], &[(usize, u64)])] = &[
        (&[0x66, 0x0F, 0xF7, 0xCA], &[(7, NONCANONICAL)]), // maskmovdqu xmm1, xmm2 -> [rdi]
        (&[0xAC], &[(6, NONCANONICAL)]),                   // lodsb -> [rsi]
        (&[0xAA], &[(7, NONCANONICAL)]),                   // stosb -> [rdi]
        (&[0xAE], &[(7, NONCANONICAL)]),                   // scasb -> [rdi]
        (&[0xA4], &[(6, NONCANONICAL)]),                   // movsb source -> [rsi]
        (&[0xA4], &[(7, NONCANONICAL)]),                   // movsb destination -> [rdi]
        (&[0xA6], &[(6, NONCANONICAL)]),                   // cmpsb source -> [rsi]
        (&[0xA6], &[(7, NONCANONICAL)]),                   // cmpsb destination -> [rdi]
        (&[0xD7], &[(3, NONCANONICAL), (0, 0)]),           // xlat -> [rbx + al]
    ];

    specs
        .iter()
        .filter_map(|(encoded, regs)| {
            build_implicit_memory_fault_case(rng, encoded, regs, guest_mode)
        })
        .collect()
}

fn build_implicit_memory_fault_case(
    rng: &mut impl Rng,
    encoded: &[u8],
    regs: &[(usize, u64)],
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let instructions = decode_program_for_mode(guest_mode, encoded)?;
    let mut request = build_request_for_mode(rng, encoded, MemorySetup::ReadWrite, guest_mode);
    request.gpr[3] = guest_mem_base(guest_mode);
    request.gpr[6] = guest_mem_base(guest_mode);
    request.gpr[7] = guest_mem_base(guest_mode) + 0x80;
    request.gpr[4] = guest_rsp(guest_mode);
    request.rflags = 0x202;
    request.xmm[1][0] = 0x42;
    request.xmm[2][0] = 0x80;
    for &(index, value) in regs {
        request.gpr[index] = value;
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_raw_focused_fault_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    encoded: &[u8],
    memory_setup: MemorySetup,
) -> Option<GeneratedCase> {
    let decoder_options = match guest_mode {
        GuestMode::X86_64 => DecoderOptions::AMD | DecoderOptions::NO_INVALID_CHECK,
        GuestMode::X86 => DecoderOptions::NO_INVALID_CHECK,
    };
    let instructions = decode_program_for_mode_with_options(guest_mode, encoded, decoder_options)?;
    let mut request = build_request_for_mode(rng, encoded, memory_setup, guest_mode);
    request.gpr[4] = guest_rsp(guest_mode);
    refresh_stack_init(&mut request);

    finalize_decoded_case_from_request(
        &mut request,
        instructions,
        encoded,
        CaseKind::FocusedSequence,
    )
}

fn invalid_lock_prefix_encodings() -> &'static [&'static [u8]] {
    &[
        &[0xf0, 0x89, 0xd8], // lock mov eax, ebx
        &[0xf0, 0x8d, 0x07], // lock lea eax, [edi/rdi]
        &[0xf0, 0x85, 0xc0], // lock test eax, eax
        &[0xf0, 0xff, 0xc0], // lock inc eax
    ]
}

fn build_invalid_lock_prefix_hazard_cases(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Vec<GeneratedCase> {
    invalid_lock_prefix_encodings()
        .iter()
        .filter_map(|encoded| {
            build_raw_focused_fault_case(rng, guest_mode, encoded, MemorySetup::ReadWrite)
        })
        .collect()
}

fn build_targeted_lock_prefix_fault_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_faults: bool,
) -> Option<GeneratedCase> {
    let cases = deterministic_lock_prefix_hazard_cases(rng, guest_mode, allow_faults);
    if cases.is_empty() {
        return None;
    }
    Some(cases[rng.random_range(0..cases.len())].clone())
}

#[derive(Clone, Copy)]
enum PackedFpToIntSource {
    F32x4,
    F32x8,
    F64x2,
    F64x4,
}

#[derive(Clone, Copy)]
enum SimdFpExceptionSource {
    F32x2,
    F32x4,
    F32x8,
    F64x2,
    F64x4,
}

impl SimdFpExceptionSource {
    fn access_size(self) -> usize {
        match self {
            Self::F32x2 => 8,
            Self::F32x4 | Self::F64x2 => 16,
            Self::F32x8 | Self::F64x4 => 32,
        }
    }
}

fn packed_fp_to_int_exception_codes(available_features: X86Features) -> Vec<Code> {
    let mut codes = vec![
        Code::Cvtps2dq_xmm_xmmm128,
        Code::Cvttps2dq_xmm_xmmm128,
        Code::Cvtpd2dq_xmm_xmmm128,
        Code::Cvttpd2dq_xmm_xmmm128,
    ];
    if available_features.contains(X86Features::AVX) {
        codes.extend([
            Code::VEX_Vcvtps2dq_xmm_xmmm128,
            Code::VEX_Vcvttps2dq_xmm_xmmm128,
            Code::VEX_Vcvtps2dq_ymm_ymmm256,
            Code::VEX_Vcvttps2dq_ymm_ymmm256,
            Code::VEX_Vcvtpd2dq_xmm_xmmm128,
            Code::VEX_Vcvttpd2dq_xmm_xmmm128,
            Code::VEX_Vcvtpd2dq_xmm_ymmm256,
            Code::VEX_Vcvttpd2dq_xmm_ymmm256,
        ]);
    }
    codes
}

fn packed_fp_to_int_exception_mxcsr_values(allow_faults: bool) -> Vec<u32> {
    let mut values = vec![DEFAULT_MXCSR];
    if allow_faults {
        values.push(DEFAULT_MXCSR & !MXCSR_INVALID_EXCEPTION_MASK);
    }
    values
}

fn simd_fp_exception_codes(available_features: X86Features) -> Vec<Code> {
    let mut codes = vec![
        Code::Cmpps_xmm_xmmm128_imm8,
        Code::Cmppd_xmm_xmmm128_imm8,
        Code::Cvtps2pd_xmm_xmmm64,
        Code::Cvtpd2ps_xmm_xmmm128,
    ];
    if available_features.contains(X86Features::AVX) {
        codes.extend([
            Code::VEX_Vcmpps_xmm_xmm_xmmm128_imm8,
            Code::VEX_Vcmppd_xmm_xmm_xmmm128_imm8,
            Code::VEX_Vcmpps_ymm_ymm_ymmm256_imm8,
            Code::VEX_Vcmppd_ymm_ymm_ymmm256_imm8,
            Code::VEX_Vcvtps2pd_xmm_xmmm64,
            Code::VEX_Vcvtps2pd_ymm_xmmm128,
            Code::VEX_Vcvtpd2ps_xmm_xmmm128,
            Code::VEX_Vcvtpd2ps_xmm_ymmm256,
        ]);
    }
    codes
}

fn simd_fp_exception_mxcsr_values(allow_faults: bool) -> Vec<u32> {
    let mut values = vec![DEFAULT_MXCSR, DEFAULT_MXCSR | 0x3f];
    if allow_faults {
        values.push((DEFAULT_MXCSR | 0x3f) & !MXCSR_DENORMAL_EXCEPTION_MASK);
        values.push((DEFAULT_MXCSR | 0x3f) & !MXCSR_INVALID_EXCEPTION_MASK);
        values.push(
            (DEFAULT_MXCSR | 0x3f) & !MXCSR_INVALID_EXCEPTION_MASK & !MXCSR_DENORMAL_EXCEPTION_MASK,
        );
    }
    values
}

fn simd_fp_exception_predicates(code: Code) -> &'static [u32] {
    match code {
        Code::Cmpps_xmm_xmmm128_imm8 | Code::Cmppd_xmm_xmmm128_imm8 => &[0, 1],
        Code::VEX_Vcmpps_xmm_xmm_xmmm128_imm8
        | Code::VEX_Vcmppd_xmm_xmm_xmmm128_imm8
        | Code::VEX_Vcmpps_ymm_ymm_ymmm256_imm8
        | Code::VEX_Vcmppd_ymm_ymm_ymmm256_imm8 => &[0, 31],
        _ => &[0],
    }
}

fn simd_fp_exception_source_kind(code: Code) -> Option<SimdFpExceptionSource> {
    match code {
        Code::Cvtps2pd_xmm_xmmm64 | Code::VEX_Vcvtps2pd_xmm_xmmm64 => {
            Some(SimdFpExceptionSource::F32x2)
        }
        Code::Cmpps_xmm_xmmm128_imm8
        | Code::VEX_Vcmpps_xmm_xmm_xmmm128_imm8
        | Code::VEX_Vcvtps2pd_ymm_xmmm128 => Some(SimdFpExceptionSource::F32x4),
        Code::VEX_Vcmpps_ymm_ymm_ymmm256_imm8 => Some(SimdFpExceptionSource::F32x8),
        Code::Cmppd_xmm_xmmm128_imm8
        | Code::Cvtpd2ps_xmm_xmmm128
        | Code::VEX_Vcmppd_xmm_xmm_xmmm128_imm8
        | Code::VEX_Vcvtpd2ps_xmm_xmmm128 => Some(SimdFpExceptionSource::F64x2),
        Code::VEX_Vcmppd_ymm_ymm_ymmm256_imm8 | Code::VEX_Vcvtpd2ps_xmm_ymmm256 => {
            Some(SimdFpExceptionSource::F64x4)
        }
        _ => None,
    }
}

fn simd_fp_exception_source_operand_index(code: Code) -> Option<u32> {
    Some(match code {
        Code::VEX_Vcmpps_xmm_xmm_xmmm128_imm8
        | Code::VEX_Vcmppd_xmm_xmm_xmmm128_imm8
        | Code::VEX_Vcmpps_ymm_ymm_ymmm256_imm8
        | Code::VEX_Vcmppd_ymm_ymm_ymmm256_imm8 => 2,
        Code::Cmpps_xmm_xmmm128_imm8
        | Code::Cmppd_xmm_xmmm128_imm8
        | Code::Cvtps2pd_xmm_xmmm64
        | Code::Cvtpd2ps_xmm_xmmm128
        | Code::VEX_Vcvtps2pd_xmm_xmmm64
        | Code::VEX_Vcvtps2pd_ymm_xmmm128
        | Code::VEX_Vcvtpd2ps_xmm_xmmm128
        | Code::VEX_Vcvtpd2ps_xmm_ymmm256 => 1,
        _ => return None,
    })
}

fn build_targeted_simd_fp_exception_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_faults: bool,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    let codes = simd_fp_exception_codes(available_features);
    let code = codes[rng.random_range(0..codes.len())];
    let mxcsr_values = simd_fp_exception_mxcsr_values(allow_faults);
    let mxcsr = mxcsr_values[rng.random_range(0..mxcsr_values.len())];
    let memory_source = rng.random::<bool>();
    let predicates = simd_fp_exception_predicates(code);
    let predicate = predicates[rng.random_range(0..predicates.len())];
    build_simd_fp_exception_case(rng, guest_mode, code, mxcsr, memory_source, predicate)
}

fn build_simd_fp_exception_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    code: Code,
    mxcsr: u32,
    memory_source: bool,
    predicate: u32,
) -> Option<GeneratedCase> {
    if !code_is_available_in_guest_mode(code, guest_mode) {
        return None;
    }
    let source_kind = simd_fp_exception_source_kind(code)?;
    let mem_base = valid_mem_base_reg(guest_mode);
    let mem_displ = 0x10;
    let use_mem = memory_source;
    let src = match source_kind {
        SimdFpExceptionSource::F32x8 | SimdFpExceptionSource::F64x4 => Register::YMM2,
        _ => Register::XMM2,
    };
    let src2 = if use_mem {
        OpKind::Memory
    } else {
        OpKind::Register
    };
    let mem = MemoryOperand::with_base_displ(mem_base, mem_displ as i64);
    let inst = match code {
        Code::Cmpps_xmm_xmmm128_imm8 | Code::Cmppd_xmm_xmmm128_imm8 => {
            if use_mem {
                Instruction::with3(code, Register::XMM0, mem, predicate).ok()?
            } else {
                Instruction::with3(code, Register::XMM0, src, predicate).ok()?
            }
        }
        Code::VEX_Vcmpps_xmm_xmm_xmmm128_imm8 | Code::VEX_Vcmppd_xmm_xmm_xmmm128_imm8 => {
            if use_mem {
                Instruction::with4(code, Register::XMM0, Register::XMM1, mem, predicate).ok()?
            } else {
                Instruction::with4(code, Register::XMM0, Register::XMM1, src, predicate).ok()?
            }
        }
        Code::VEX_Vcmpps_ymm_ymm_ymmm256_imm8 | Code::VEX_Vcmppd_ymm_ymm_ymmm256_imm8 => {
            if use_mem {
                Instruction::with4(code, Register::YMM0, Register::YMM1, mem, predicate).ok()?
            } else {
                Instruction::with4(code, Register::YMM0, Register::YMM1, src, predicate).ok()?
            }
        }
        Code::Cvtps2pd_xmm_xmmm64
        | Code::Cvtpd2ps_xmm_xmmm128
        | Code::VEX_Vcvtps2pd_xmm_xmmm64
        | Code::VEX_Vcvtpd2ps_xmm_xmmm128 => {
            if use_mem {
                Instruction::with2(code, Register::XMM0, mem).ok()?
            } else {
                Instruction::with2(code, Register::XMM0, src).ok()?
            }
        }
        Code::VEX_Vcvtps2pd_ymm_xmmm128 => {
            if use_mem {
                Instruction::with2(code, Register::YMM0, mem).ok()?
            } else {
                Instruction::with2(code, Register::YMM0, src).ok()?
            }
        }
        Code::VEX_Vcvtpd2ps_xmm_ymmm256 => {
            if use_mem {
                Instruction::with2(code, Register::XMM0, mem).ok()?
            } else {
                Instruction::with2(code, Register::XMM0, src).ok()?
            }
        }
        _ => return None,
    };
    debug_assert_eq!(
        inst.op_kind(simd_fp_exception_source_operand_index(code)?),
        src2
    );

    let encoded = encode_generated_instructions_for_mode(guest_mode, &[inst])?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut request = build_request_for_mode(
        rng,
        &encoded,
        if use_mem {
            MemorySetup::ReadWrite
        } else {
            MemorySetup::None
        },
        guest_mode,
    );
    request.gpr[4] = guest_rsp(guest_mode);
    request.mxcsr = mxcsr;
    request.fp_status = 0;
    seed_simd_fp_exception_vectors(&mut request, source_kind);
    if use_mem {
        let offset = request_memory_operand_offset(&request, &inst, source_kind.access_size())?;
        let bytes = simd_fp_exception_source_bytes(source_kind);
        request.mem_init[offset..offset + source_kind.access_size()]
            .copy_from_slice(&bytes[..source_kind.access_size()]);
    }
    refresh_stack_init(&mut request);

    finalize_case_from_request(&mut request, decoded, &encoded, CaseKind::FocusedSequence)
}

fn seed_simd_fp_exception_vectors(request: &mut TestRequest, source_kind: SimdFpExceptionSource) {
    request.xmm[0] = [0xa5; VECTOR_REG_SIZE];
    request.ymm_hi[0] = [0x5a; VECTOR_REG_SIZE];
    request.xmm[1] = [0x3c; VECTOR_REG_SIZE];
    request.ymm_hi[1] = [0xc3; VECTOR_REG_SIZE];
    request.xmm[2] = [0; VECTOR_REG_SIZE];
    request.ymm_hi[2] = [0; VECTOR_REG_SIZE];
    let bytes = simd_fp_exception_source_bytes(source_kind);
    request.xmm[2].copy_from_slice(&bytes[..VECTOR_REG_SIZE]);
    if matches!(
        source_kind,
        SimdFpExceptionSource::F32x8 | SimdFpExceptionSource::F64x4
    ) {
        request.ymm_hi[2].copy_from_slice(&bytes[VECTOR_REG_SIZE..VECTOR_REG_SIZE * 2]);
    }
}

fn simd_fp_exception_source_bytes(source_kind: SimdFpExceptionSource) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    match source_kind {
        SimdFpExceptionSource::F32x2 => {
            for (idx, bits) in [0x7f80_0001_u32, 0x0000_0001].iter().enumerate() {
                let offset = idx * 4;
                bytes[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
            }
        }
        SimdFpExceptionSource::F32x4 | SimdFpExceptionSource::F32x8 => {
            for (idx, bits) in [
                0x7f80_0001_u32,
                0x0000_0001,
                0xff80_0001,
                1.0_f32.to_bits(),
                0x7f80_0001_u32,
                0x8000_0001,
                (-1.0_f32).to_bits(),
                0x0000_0001,
            ]
            .iter()
            .enumerate()
            {
                let offset = idx * 4;
                bytes[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
            }
        }
        SimdFpExceptionSource::F64x2 | SimdFpExceptionSource::F64x4 => {
            for (idx, bits) in [
                0x7ff0_0000_0000_0001_u64,
                0x0000_0000_0000_0001,
                0xfff0_0000_0000_0001,
                1.0e300_f64.to_bits(),
            ]
            .iter()
            .enumerate()
            {
                let offset = idx * 8;
                bytes[offset..offset + 8].copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    bytes
}

fn packed_fp_to_int_source_kind(code: Code) -> Option<PackedFpToIntSource> {
    match code {
        Code::Cvtps2dq_xmm_xmmm128
        | Code::Cvttps2dq_xmm_xmmm128
        | Code::VEX_Vcvtps2dq_xmm_xmmm128
        | Code::VEX_Vcvttps2dq_xmm_xmmm128 => Some(PackedFpToIntSource::F32x4),
        Code::VEX_Vcvtps2dq_ymm_ymmm256 | Code::VEX_Vcvttps2dq_ymm_ymmm256 => {
            Some(PackedFpToIntSource::F32x8)
        }
        Code::Cvtpd2dq_xmm_xmmm128
        | Code::Cvttpd2dq_xmm_xmmm128
        | Code::VEX_Vcvtpd2dq_xmm_xmmm128
        | Code::VEX_Vcvttpd2dq_xmm_xmmm128 => Some(PackedFpToIntSource::F64x2),
        Code::VEX_Vcvtpd2dq_xmm_ymmm256 | Code::VEX_Vcvttpd2dq_xmm_ymmm256 => {
            Some(PackedFpToIntSource::F64x4)
        }
        _ => None,
    }
}

fn build_targeted_packed_fp_to_int_exception_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_faults: bool,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    let codes = packed_fp_to_int_exception_codes(available_features);
    let code = codes[rng.random_range(0..codes.len())];
    let mxcsr_values = packed_fp_to_int_exception_mxcsr_values(allow_faults);
    let mxcsr = mxcsr_values[rng.random_range(0..mxcsr_values.len())];
    build_packed_fp_to_int_exception_case(rng, guest_mode, code, mxcsr)
}

fn build_packed_fp_to_int_exception_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    code: Code,
    mxcsr: u32,
) -> Option<GeneratedCase> {
    if !code_is_available_in_guest_mode(code, guest_mode) {
        return None;
    }
    let source_kind = packed_fp_to_int_source_kind(code)?;
    let (dst, src) = match source_kind {
        PackedFpToIntSource::F32x8 => (Register::YMM0, Register::YMM2),
        PackedFpToIntSource::F64x4 => (Register::XMM0, Register::YMM2),
        PackedFpToIntSource::F32x4 | PackedFpToIntSource::F64x2 => (Register::XMM0, Register::XMM2),
    };
    let inst = Instruction::with2(code, dst, src).ok()?;
    let encoded = encode_generated_instructions_for_mode(guest_mode, &[inst])?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut request = build_request_for_mode(rng, &encoded, MemorySetup::None, guest_mode);
    request.gpr[4] = guest_rsp(guest_mode);
    request.mxcsr = mxcsr;
    request.fp_status = 0;
    seed_packed_fp_to_int_exception_vectors(&mut request, source_kind);
    refresh_stack_init(&mut request);

    finalize_case_from_request(&mut request, decoded, &encoded, CaseKind::FocusedSequence)
}

fn seed_packed_fp_to_int_exception_vectors(
    request: &mut TestRequest,
    source_kind: PackedFpToIntSource,
) {
    request.xmm[0] = [0xa5; VECTOR_REG_SIZE];
    request.ymm_hi[0] = [0x5a; VECTOR_REG_SIZE];
    request.xmm[2] = [0; VECTOR_REG_SIZE];
    request.ymm_hi[2] = [0; VECTOR_REG_SIZE];

    match source_kind {
        PackedFpToIntSource::F32x4 => {
            write_f32_lanes(
                &mut request.xmm[2],
                &[
                    f32::NAN.to_bits(),
                    2_147_483_648.0_f32.to_bits(),
                    (-2_147_483_904.0_f32).to_bits(),
                    42.5_f32.to_bits(),
                ],
            );
        }
        PackedFpToIntSource::F32x8 => {
            write_f32_lanes(
                &mut request.xmm[2],
                &[
                    f32::NAN.to_bits(),
                    2_147_483_648.0_f32.to_bits(),
                    (-2_147_483_904.0_f32).to_bits(),
                    42.5_f32.to_bits(),
                ],
            );
            write_f32_lanes(
                &mut request.ymm_hi[2],
                &[
                    1.0_f32.to_bits(),
                    (-1.0_f32).to_bits(),
                    2_147_483_904.0_f32.to_bits(),
                    f32::NEG_INFINITY.to_bits(),
                ],
            );
        }
        PackedFpToIntSource::F64x2 => {
            write_f64_lanes(
                &mut request.xmm[2],
                &[f64::NAN.to_bits(), 2_147_483_648.0_f64.to_bits()],
            );
        }
        PackedFpToIntSource::F64x4 => {
            write_f64_lanes(
                &mut request.xmm[2],
                &[f64::NAN.to_bits(), 2_147_483_648.0_f64.to_bits()],
            );
            write_f64_lanes(
                &mut request.ymm_hi[2],
                &[(-2_147_483_904.0_f64).to_bits(), 42.5_f64.to_bits()],
            );
        }
    }
}

fn write_f32_lanes(dst: &mut [u8; VECTOR_REG_SIZE], lanes: &[u32]) {
    for (idx, bits) in lanes.iter().enumerate() {
        let offset = idx * 4;
        dst[offset..offset + 4].copy_from_slice(&bits.to_le_bytes());
    }
}

fn write_f64_lanes(dst: &mut [u8; VECTOR_REG_SIZE], lanes: &[u64]) {
    for (idx, bits) in lanes.iter().enumerate() {
        let offset = idx * 8;
        dst[offset..offset + 8].copy_from_slice(&bits.to_le_bytes());
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AtomicFocusWidth {
    W8,
    W16,
    W32,
    W64,
}

impl AtomicFocusWidth {
    fn bytes(self) -> usize {
        match self {
            Self::W8 => 1,
            Self::W16 => 2,
            Self::W32 => 4,
            Self::W64 => 8,
        }
    }

    fn mask(self) -> u64 {
        match self {
            Self::W8 => u8::MAX as u64,
            Self::W16 => u16::MAX as u64,
            Self::W32 => u32::MAX as u64,
            Self::W64 => u64::MAX,
        }
    }
}

fn random_atomic_focus_value(rng: &mut impl Rng, width: AtomicFocusWidth) -> u64 {
    match width {
        AtomicFocusWidth::W8 => rng.random::<u8>() as u64,
        AtomicFocusWidth::W16 => rng.random::<u16>() as u64,
        AtomicFocusWidth::W32 => rng.random::<u32>() as u64,
        AtomicFocusWidth::W64 => rng.random::<u64>(),
    }
}

fn atomic_focus_value_bytes(value: u64) -> [u8; 8] {
    value.to_le_bytes()
}

fn build_atomic_focus_accumulator_setup(
    width: AtomicFocusWidth,
    value: u64,
) -> Option<Instruction> {
    match width {
        AtomicFocusWidth::W8 => Instruction::with2(Code::Mov_r8_imm8, Register::AL, value as u32),
        AtomicFocusWidth::W16 => {
            Instruction::with2(Code::Mov_r16_imm16, Register::AX, value as u32)
        }
        AtomicFocusWidth::W32 => {
            Instruction::with2(Code::Mov_r32_imm32, Register::EAX, value as u32)
        }
        AtomicFocusWidth::W64 => {
            Instruction::with2(Code::Mov_r64_imm64, Register::RAX, value as i64)
        }
    }
    .ok()
}

fn build_targeted_atomic_memory_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    target_len: usize,
) -> Option<GeneratedCase> {
    if !allow_memory || target_len < 3 {
        return None;
    }

    let mem_base = valid_mem_base_reg(guest_mode);
    let target_addr = guest_mem_base(guest_mode) + 0x80;

    #[derive(Clone, Copy)]
    enum AtomicFocusKind {
        Xadd(AtomicFocusWidth),
        Cmpxchg(AtomicFocusWidth),
    }

    let mut variants = vec![
        AtomicFocusKind::Xadd(AtomicFocusWidth::W8),
        AtomicFocusKind::Xadd(AtomicFocusWidth::W16),
        AtomicFocusKind::Xadd(AtomicFocusWidth::W32),
    ];
    if guest_mode == GuestMode::X86_64 {
        variants.push(AtomicFocusKind::Xadd(AtomicFocusWidth::W64));
    }
    if target_len >= 4 {
        variants.push(AtomicFocusKind::Cmpxchg(AtomicFocusWidth::W8));
        variants.push(AtomicFocusKind::Cmpxchg(AtomicFocusWidth::W16));
        variants.push(AtomicFocusKind::Cmpxchg(AtomicFocusWidth::W32));
        if guest_mode == GuestMode::X86_64 {
            variants.push(AtomicFocusKind::Cmpxchg(AtomicFocusWidth::W64));
        }
    }

    let variant = variants[rng.random_range(0..variants.len())];
    let mut instructions = vec![load_guest_addr(guest_mode, mem_base, target_addr)?];
    let seed_value;
    let atomic_index;

    match variant {
        AtomicFocusKind::Xadd(width) => {
            let mut inst = match width {
                AtomicFocusWidth::W8 => Instruction::with2(
                    Code::Xadd_rm8_r8,
                    MemoryOperand::with_base(mem_base),
                    Register::BL,
                ),
                AtomicFocusWidth::W16 => Instruction::with2(
                    Code::Xadd_rm16_r16,
                    MemoryOperand::with_base(mem_base),
                    Register::BX,
                ),
                AtomicFocusWidth::W32 => Instruction::with2(
                    Code::Xadd_rm32_r32,
                    MemoryOperand::with_base(mem_base),
                    Register::EBX,
                ),
                AtomicFocusWidth::W64 => Instruction::with2(
                    Code::Xadd_rm64_r64,
                    MemoryOperand::with_base(mem_base),
                    Register::RBX,
                ),
            }
            .ok()?;
            inst.set_has_lock_prefix(true);
            instructions.push(inst);
            instructions.push(Instruction::with1(Code::Sete_rm8, Register::DL).ok()?);
            seed_value = random_atomic_focus_value(rng, width);
            atomic_index = (1, width);
        }
        AtomicFocusKind::Cmpxchg(width) => {
            let compare_value = random_atomic_focus_value(rng, width);
            // For sub-64-bit compares in 64-bit mode, sometimes leave random
            // upper bits live in the accumulator (`mov rax, full immediate`)
            // instead of the zero-extending `mov eax, imm`. A successful
            // compare must leave the accumulator completely unwritten, so live
            // upper bits make any wrongful zero-extension on the success path
            // observable (a zeroed RAX[63:32] would then mismatch the
            // reference); with a zero-extended setup the bug is invisible.
            let high_bits_live = guest_mode == GuestMode::X86_64
                && !matches!(width, AtomicFocusWidth::W64)
                && rng.random::<bool>();
            if high_bits_live {
                let high = (rng.random::<u32>() | 1) as u64;
                let acc = (high << 32) | (compare_value & 0xffff_ffff);
                instructions
                    .push(Instruction::with2(Code::Mov_r64_imm64, Register::RAX, acc as i64).ok()?);
            } else {
                instructions.push(build_atomic_focus_accumulator_setup(width, compare_value)?);
            }

            let mut inst = match width {
                AtomicFocusWidth::W8 => Instruction::with2(
                    Code::Cmpxchg_rm8_r8,
                    MemoryOperand::with_base(mem_base),
                    Register::BL,
                ),
                AtomicFocusWidth::W16 => Instruction::with2(
                    Code::Cmpxchg_rm16_r16,
                    MemoryOperand::with_base(mem_base),
                    Register::BX,
                ),
                AtomicFocusWidth::W32 => Instruction::with2(
                    Code::Cmpxchg_rm32_r32,
                    MemoryOperand::with_base(mem_base),
                    Register::EBX,
                ),
                AtomicFocusWidth::W64 => Instruction::with2(
                    Code::Cmpxchg_rm64_r64,
                    MemoryOperand::with_base(mem_base),
                    Register::RBX,
                ),
            }
            .ok()?;
            inst.set_has_lock_prefix(true);
            instructions.push(inst);
            instructions.push(Instruction::with1(Code::Sete_rm8, Register::DL).ok()?);

            let should_match = rng.random::<bool>();
            seed_value = if should_match {
                compare_value
            } else {
                compare_value.wrapping_add(1) & width.mask()
            };
            atomic_index = (2, width);
        }
    }

    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    let (atomic_index, width) = atomic_index;
    let offset = request_memory_operand_offset(
        &request,
        &base_case.instructions[atomic_index],
        width.bytes(),
    )?;
    let bytes = atomic_focus_value_bytes(seed_value);
    request.mem_init[offset..offset + width.bytes()].copy_from_slice(&bytes[..width.bytes()]);
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_targeted_in_place_min_position_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let instructions = vec![
        Instruction::with2(Code::Phminposuw_xmm_xmmm128, Register::XMM0, Register::XMM0).ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    // Min is the 1 at word 6, not the 0 that a self-zeroed source would invent.
    request.xmm[0] = [
        0x05, 0x00, 0x04, 0x00, 0x03, 0x00, 0x07, 0x00, 0x08, 0x00, 0x09, 0x00, 0x01, 0x00, 0x02,
        0x00,
    ];
    request.ymm_hi[0] = [0; VECTOR_REG_SIZE];
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_targeted_legacy_simd_dirty_copy_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
) -> Option<GeneratedCase> {
    if !allow_memory {
        return None;
    }

    let mem_base = valid_mem_base_reg(guest_mode);
    let instructions = vec![
        Instruction::with2(
            Code::Movdqa_xmm_xmmm128,
            Register::XMM0,
            MemoryOperand::with_base(mem_base),
        )
        .ok()?,
        Instruction::with2(Code::Pcmpeqd_xmm_xmmm128, Register::XMM0, Register::XMM6).ok()?,
        Instruction::with2(Code::Movdqa_xmm_xmmm128, Register::XMM1, Register::XMM0).ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    let mem_offset = request_memory_operand_offset(&request, &base_case.instructions[0], 16)?;
    let dword_ones = [
        0x01_u8, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01_u8, 0x00, 0x00, 0x00, 0x01, 0x00,
        0x00, 0x00,
    ];
    request.mem_init[mem_offset..mem_offset + dword_ones.len()].copy_from_slice(&dword_ones);
    request.xmm[0] = [0; VECTOR_REG_SIZE];
    request.xmm[1] = [0; VECTOR_REG_SIZE];
    request.xmm[6] = dword_ones;
    request.ymm_hi[0] = [0; VECTOR_REG_SIZE];
    request.ymm_hi[1] = [0; VECTOR_REG_SIZE];
    request.ymm_hi[6] = [0; VECTOR_REG_SIZE];
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_targeted_fma_color_chain(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    // This is the arithmetic tail of a libcef FMA color kernel. Keep YMM0 as
    // both a VEX input and the next FMA destination to exercise cache updates.
    let instructions = vec![
        Instruction::with3(
            Code::VEX_Vsubps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM4,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmadd213ps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM8,
            Register::YMM4,
        )
        .ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    set_ymm_f32(
        &mut request,
        0,
        [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
    );
    set_ymm_f32(
        &mut request,
        4,
        [1.0, 0.75, 0.5, 0.25, -0.25, -0.5, -0.75, -1.0],
    );
    set_ymm_f32(
        &mut request,
        8,
        [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0],
    );
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_targeted_fma_color_memory_chain(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    // Match the preceding libcef unpack/convert/scale steps as well as the
    // FMA itself. This catches errors that only become visible after a YMM
    // register is written by several different AVX instruction families.
    let mem_base = valid_mem_base_reg(guest_mode);
    let instructions = vec![
        Instruction::with2(
            Code::VEX_Vpmovzxbd_ymm_xmmm64,
            Register::YMM8,
            MemoryOperand::with_base(mem_base),
        )
        .ok()?,
        Instruction::with2(
            Code::VEX_Vcvtdq2ps_ymm_ymmm256,
            Register::YMM8,
            Register::YMM8,
        )
        .ok()?,
        Instruction::with2(
            Code::VEX_Vbroadcastss_ymm_m32,
            Register::YMM9,
            MemoryOperand::with_base_displ(mem_base, 8),
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vmulps_ymm_ymm_ymmm256,
            Register::YMM8,
            Register::YMM8,
            Register::YMM9,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vsubps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM4,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmadd213ps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM8,
            Register::YMM4,
        )
        .ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    let bytes_offset = request_memory_operand_offset(&request, &base_case.instructions[0], 8)?;
    request.mem_init[bytes_offset..bytes_offset + 8]
        .copy_from_slice(&[0, 32, 64, 96, 128, 160, 192, 255]);
    let scale_offset = request_memory_operand_offset(&request, &base_case.instructions[2], 4)?;
    request.mem_init[scale_offset..scale_offset + 4]
        .copy_from_slice(&0.003_921_569f32.to_le_bytes());
    set_ymm_f32(
        &mut request,
        0,
        [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
    );
    set_ymm_f32(
        &mut request,
        4,
        [1.0, 0.75, 0.5, 0.25, -0.25, -0.5, -0.75, -1.0],
    );
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_targeted_fma_addsub_chain(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    // This mirrors the alternating-sign FMA group used by another libcef
    // color path. The final operation consumes the first result so register
    // cache publication is part of the observed sequence.
    let instructions = vec![
        Instruction::with3(
            Code::VEX_Vfmaddsub213ps_ymm_ymm_ymmm256,
            Register::YMM4,
            Register::YMM10,
            Register::YMM12,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmaddsub213ps_ymm_ymm_ymmm256,
            Register::YMM6,
            Register::YMM8,
            Register::YMM14,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmsubadd213ps_ymm_ymm_ymmm256,
            Register::YMM5,
            Register::YMM10,
            Register::YMM13,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmsubadd213ps_ymm_ymm_ymmm256,
            Register::YMM7,
            Register::YMM8,
            Register::YMM15,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmadd213ps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM4,
            Register::YMM5,
        )
        .ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    for index in [0, 4, 5, 6, 7, 8, 10, 12, 13, 14, 15] {
        let start = index as f32 + 0.125;
        set_ymm_f32(
            &mut request,
            index,
            [
                start,
                start + 0.25,
                start + 0.5,
                start + 0.75,
                -start,
                -(start + 0.25),
                -(start + 0.5),
                -(start + 0.75),
            ],
        );
    }
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_targeted_fma_high_register_memory_chain(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    let mem_base = valid_mem_base_reg(guest_mode);
    let instructions = targeted_fma_high_register_memory_instructions(mem_base)?;
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    seed_targeted_fma_high_register_memory_case(&mut request, &base_case.instructions)?;
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_targeted_fma_high_register_memory_loop(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    // Re-enter the same FMA sequence through a real guest backedge. This
    // exercises vector homes that survive a region entry, not just straight
    // line lowering of the individual instructions.
    let mut instructions =
        targeted_fma_high_register_memory_instructions(valid_mem_base_reg(guest_mode))?;
    instructions
        .push(Instruction::with_branch(Code::Loop_rel8_64_RCX, guest_encode_rip(guest_mode)).ok()?);
    instructions.push(Instruction::with(Code::Nopq));

    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::ControlFlow,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    request.gpr[1] = 3;
    seed_targeted_fma_high_register_memory_case(&mut request, &base_case.instructions)?;
    rebuild_case_from_request(request, base_case.instructions, CaseKind::ControlFlow)
}

fn build_targeted_fma_indirect_thunk_chain(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    // Skia's AVX pipelines carry their YMM working set through a chain of
    // tiny thunks ending in `jmp rax`. Dirty every vector register before an
    // indirect dispatch, then consume the values with FMA in the target unit.
    let ymm = [
        Register::YMM0,
        Register::YMM1,
        Register::YMM2,
        Register::YMM3,
        Register::YMM4,
        Register::YMM5,
        Register::YMM6,
        Register::YMM7,
        Register::YMM8,
        Register::YMM9,
        Register::YMM10,
        Register::YMM11,
        Register::YMM12,
        Register::YMM13,
        Register::YMM14,
        Register::YMM15,
    ];
    let mut instructions = Vec::new();
    for index in 0..ymm.len() {
        instructions.push(
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                ymm[index],
                ymm[index],
                ymm[(index + 1) % ymm.len()],
            )
            .ok()?,
        );
    }

    let first_target_load_index = instructions.len();
    instructions.push(load_guest_addr(guest_mode, Register::RAX, 0)?);
    instructions.push(Instruction::with1(Code::Jmp_rm64, Register::RAX).ok()?);
    instructions.push(
        Instruction::with3(
            Code::VEX_Vxorps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM0,
            Register::YMM0,
        )
        .ok()?,
    );
    let first_target_index = instructions.len();
    for index in 0..8 {
        instructions.push(
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                ymm[index],
                ymm[index],
                ymm[index + 8],
            )
            .ok()?,
        );
    }
    let second_target_load_index = instructions.len();
    instructions.push(load_guest_addr(guest_mode, Register::RAX, 0)?);
    instructions.push(Instruction::with1(Code::Jmp_rm64, Register::RAX).ok()?);
    instructions.push(
        Instruction::with3(
            Code::VEX_Vxorps_ymm_ymm_ymmm256,
            Register::YMM1,
            Register::YMM1,
            Register::YMM1,
        )
        .ok()?,
    );
    let second_target_index = instructions.len();
    for index in 0..8 {
        instructions.push(
            Instruction::with3(
                Code::VEX_Vfmadd213ps_ymm_ymm_ymmm256,
                ymm[index],
                ymm[index + 8],
                ymm[(index + 4) % 8],
            )
            .ok()?,
        );
    }
    instructions.push(Instruction::with(Code::Nopq));

    let provisional = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let provisional = decode_program_for_mode(guest_mode, &provisional)?;
    let first_target_rip = provisional.get(first_target_index)?.ip();
    let second_target_rip = provisional.get(second_target_index)?.ip();
    instructions[first_target_load_index] =
        load_guest_addr(guest_mode, Register::RAX, first_target_rip)?;
    instructions[second_target_load_index] =
        load_guest_addr(guest_mode, Register::RAX, second_target_rip)?;

    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::ControlFlow,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    for index in 0..ymm.len() {
        let start = index as f32 + 0.25;
        set_ymm_f32(
            &mut request,
            index,
            [
                start,
                start + 0.125,
                start + 0.25,
                start + 0.375,
                -start,
                -(start + 0.125),
                -(start + 0.25),
                -(start + 0.375),
            ],
        );
    }
    rebuild_case_from_request(request, base_case.instructions, CaseKind::ControlFlow)
}

fn targeted_fma_high_register_memory_instructions(mem_base: Register) -> Option<Vec<Instruction>> {
    // libcef also feeds FMA from a memory YMM operand while its inputs live in
    // high-numbered registers. Keep that shape intact: canonical single-op
    // cases otherwise only exercise the low pinned YMM slots.
    Some(vec![
        Instruction::with2(
            Code::VEX_Vpmovzxbd_ymm_xmmm64,
            Register::YMM10,
            MemoryOperand::with_base(mem_base),
        )
        .ok()?,
        Instruction::with2(
            Code::VEX_Vcvtdq2ps_ymm_ymmm256,
            Register::YMM10,
            Register::YMM10,
        )
        .ok()?,
        Instruction::with2(
            Code::VEX_Vbroadcastss_ymm_m32,
            Register::YMM11,
            MemoryOperand::with_base_displ(mem_base, 8),
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vmulps_ymm_ymm_ymmm256,
            Register::YMM10,
            Register::YMM10,
            Register::YMM11,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256,
            Register::YMM4,
            Register::YMM10,
            MemoryOperand::with_base_displ(mem_base, 16),
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmaddsub213ps_ymm_ymm_ymmm256,
            Register::YMM6,
            Register::YMM4,
            Register::YMM12,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmsubadd213ps_ymm_ymm_ymmm256,
            Register::YMM7,
            Register::YMM6,
            Register::YMM13,
        )
        .ok()?,
    ])
}

fn seed_targeted_fma_high_register_memory_case(
    request: &mut TestRequest,
    instructions: &[Instruction],
) -> Option<()> {
    let bytes_offset = request_memory_operand_offset(request, &instructions[0], 8)?;
    request.mem_init[bytes_offset..bytes_offset + 8]
        .copy_from_slice(&[0, 32, 64, 96, 128, 160, 192, 255]);
    let scale_offset = request_memory_operand_offset(request, &instructions[2], 4)?;
    request.mem_init[scale_offset..scale_offset + 4]
        .copy_from_slice(&0.003_921_569f32.to_le_bytes());
    let addend_offset = request_memory_operand_offset(request, &instructions[4], 32)?;
    for (lane, value) in [
        -0.875f32, -0.625, -0.375, -0.125, 0.125, 0.375, 0.625, 0.875,
    ]
    .into_iter()
    .enumerate()
    {
        let start = addend_offset + lane * core::mem::size_of::<f32>();
        request.mem_init[start..start + core::mem::size_of::<f32>()]
            .copy_from_slice(&value.to_le_bytes());
    }
    set_ymm_f32(request, 4, [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]);
    set_ymm_f32(
        request,
        12,
        [-1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0],
    );
    set_ymm_f32(
        request,
        13,
        [0.875, 0.625, 0.375, 0.125, -0.125, -0.375, -0.625, -0.875],
    );
    Some(())
}

fn build_targeted_cef_fma_transform_kernel(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    // This is the vector transform shape selected by CEF's FMA3 dispatch:
    // cross-half permutation, lane shuffles, alternating FMA, then another
    // cross-lane reduction. It keeps all sixteen YMM inputs live so a simple
    // single-op campaign cannot substitute for it.
    let mem_base = valid_mem_base_reg(guest_mode);
    let instructions = vec![
        Instruction::with4(
            Code::VEX_Vperm2f128_ymm_ymm_ymmm256_imm8,
            Register::YMM12,
            Register::YMM4,
            Register::YMM5,
            0x20,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vperm2f128_ymm_ymm_ymmm256_imm8,
            Register::YMM14,
            Register::YMM7,
            Register::YMM6,
            0x20,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vperm2f128_ymm_ymm_ymmm256_imm8,
            Register::YMM13,
            Register::YMM4,
            Register::YMM5,
            0x31,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vperm2f128_ymm_ymm_ymmm256_imm8,
            Register::YMM15,
            Register::YMM7,
            Register::YMM6,
            0x31,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
            Register::YMM10,
            Register::YMM8,
            Register::YMM8,
            0xa0,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
            Register::YMM11,
            Register::YMM9,
            Register::YMM9,
            0x5f,
        )
        .ok()?,
        Instruction::with2(
            Code::VEX_Vmovshdup_ymm_ymmm256,
            Register::YMM8,
            Register::YMM8,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
            Register::YMM9,
            Register::YMM9,
            Register::YMM9,
            0x0a,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
            Register::YMM4,
            Register::YMM12,
            Register::YMM12,
            0xb1,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
            Register::YMM6,
            Register::YMM14,
            Register::YMM14,
            0xb1,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
            Register::YMM5,
            Register::YMM13,
            Register::YMM13,
            0xb1,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
            Register::YMM7,
            Register::YMM15,
            Register::YMM15,
            0xb1,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vmulps_ymm_ymm_ymmm256,
            Register::YMM12,
            Register::YMM12,
            Register::YMM11,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vmulps_ymm_ymm_ymmm256,
            Register::YMM14,
            Register::YMM14,
            Register::YMM9,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vmulps_ymm_ymm_ymmm256,
            Register::YMM13,
            Register::YMM13,
            Register::YMM11,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vmulps_ymm_ymm_ymmm256,
            Register::YMM15,
            Register::YMM15,
            Register::YMM9,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmaddsub213ps_ymm_ymm_ymmm256,
            Register::YMM4,
            Register::YMM10,
            Register::YMM12,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmaddsub213ps_ymm_ymm_ymmm256,
            Register::YMM6,
            Register::YMM8,
            Register::YMM14,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmsubadd213ps_ymm_ymm_ymmm256,
            Register::YMM5,
            Register::YMM10,
            Register::YMM13,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vfmsubadd213ps_ymm_ymm_ymmm256,
            Register::YMM7,
            Register::YMM8,
            Register::YMM15,
        )
        .ok()?,
        Instruction::with2(
            Code::VEX_Vmovaps_ymm_ymmm256,
            Register::YMM11,
            MemoryOperand::with_base_displ(mem_base, 0x100),
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vaddps_ymm_ymm_ymmm256,
            Register::YMM12,
            Register::YMM4,
            Register::YMM5,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vaddps_ymm_ymm_ymmm256,
            Register::YMM14,
            Register::YMM6,
            Register::YMM7,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vsubps_ymm_ymm_ymmm256,
            Register::YMM13,
            Register::YMM4,
            Register::YMM5,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vsubps_ymm_ymm_ymmm256,
            Register::YMM15,
            Register::YMM6,
            Register::YMM7,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
            Register::YMM12,
            Register::YMM12,
            Register::YMM12,
            0xb1,
        )
        .ok()?,
        Instruction::with4(
            Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
            Register::YMM14,
            Register::YMM14,
            Register::YMM14,
            0xb1,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vxorps_ymm_ymm_ymmm256,
            Register::YMM13,
            Register::YMM13,
            Register::YMM11,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vxorps_ymm_ymm_ymmm256,
            Register::YMM15,
            Register::YMM15,
            Register::YMM11,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vsubps_ymm_ymm_ymmm256,
            Register::YMM4,
            Register::YMM0,
            Register::YMM12,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vsubps_ymm_ymm_ymmm256,
            Register::YMM6,
            Register::YMM2,
            Register::YMM14,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vsubps_ymm_ymm_ymmm256,
            Register::YMM5,
            Register::YMM1,
            Register::YMM13,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vsubps_ymm_ymm_ymmm256,
            Register::YMM7,
            Register::YMM3,
            Register::YMM15,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vaddps_ymm_ymm_ymmm256,
            Register::YMM0,
            Register::YMM12,
            Register::YMM0,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vaddps_ymm_ymm_ymmm256,
            Register::YMM2,
            Register::YMM14,
            Register::YMM2,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vaddps_ymm_ymm_ymmm256,
            Register::YMM1,
            Register::YMM13,
            Register::YMM1,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vaddps_ymm_ymm_ymmm256,
            Register::YMM3,
            Register::YMM15,
            Register::YMM3,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vunpcklpd_ymm_ymm_ymmm256,
            Register::YMM9,
            Register::YMM1,
            Register::YMM3,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vunpcklpd_ymm_ymm_ymmm256,
            Register::YMM10,
            Register::YMM5,
            Register::YMM7,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vunpcklpd_ymm_ymm_ymmm256,
            Register::YMM8,
            Register::YMM0,
            Register::YMM2,
        )
        .ok()?,
        Instruction::with3(
            Code::VEX_Vunpcklpd_ymm_ymm_ymmm256,
            Register::YMM11,
            Register::YMM4,
            Register::YMM6,
        )
        .ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    for index in 0..16 {
        let base = (index as f32 + 1.0) * 0.125;
        set_ymm_f32(
            &mut request,
            index,
            [
                base,
                -base * 0.75,
                base * 1.25,
                -base * 1.5,
                base * 0.5,
                -base,
                base * 1.75,
                -base * 0.25,
            ],
        );
    }
    let sign_mask = base_case.instructions.iter().find(|inst| {
        inst.code() == Code::VEX_Vmovaps_ymm_ymmm256 && inst.op_kind(1) == OpKind::Memory
    })?;
    let offset = request_memory_operand_offset(&request, sign_mask, 32)?;
    for lane in 0..8 {
        let sign = if lane % 2 == 0 { -0.0f32 } else { 0.0f32 };
        let start = offset + lane * core::mem::size_of::<f32>();
        request.mem_init[start..start + core::mem::size_of::<f32>()]
            .copy_from_slice(&sign.to_le_bytes());
    }
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn set_ymm_f32(request: &mut TestRequest, index: usize, lanes: [f32; 8]) {
    for (lane, value) in lanes.into_iter().enumerate() {
        let bytes = value.to_le_bytes();
        let offset = (lane % 4) * bytes.len();
        let target = if lane < 4 {
            &mut request.xmm[index]
        } else {
            &mut request.ymm_hi[index]
        };
        target[offset..offset + bytes.len()].copy_from_slice(&bytes);
    }
}

fn build_targeted_legacy_scalar_zero_width_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let mem_base = valid_mem_base_reg(guest_mode);
    let instructions = vec![
        Instruction::with2(Code::Pxor_xmm_xmmm128, Register::XMM0, Register::XMM0).ok()?,
        Instruction::with2(
            Code::Movsd_xmm_xmmm64,
            Register::XMM0,
            MemoryOperand::with_base(mem_base),
        )
        .ok()?,
        Instruction::with2(Code::Addss_xmm_xmmm32, Register::XMM0, Register::XMM2).ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    let mem_offset = request_memory_operand_offset(&request, &base_case.instructions[1], 8)?;
    request.mem_init[mem_offset..mem_offset + 8].copy_from_slice(&1.0f64.to_le_bytes());
    request.xmm[0] = [0xa5; VECTOR_REG_SIZE];
    request.xmm[2] = [0; VECTOR_REG_SIZE];
    request.xmm[2][..4].copy_from_slice(&1.0f32.to_le_bytes());
    request.ymm_hi[0] = [0; VECTOR_REG_SIZE];
    request.ymm_hi[2] = [0; VECTOR_REG_SIZE];
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_targeted_utf8_simd_count_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    let mem_base = valid_mem_base_reg(guest_mode);
    let mut instructions = vec![
        Instruction::with2(
            Code::Movzx_r32_rm16,
            Register::EAX,
            MemoryOperand::with_base(mem_base),
        )
        .ok()?,
        Instruction::with2(Code::Movd_xmm_rm32, Register::XMM0, Register::EAX).ok()?,
        Instruction::with2(
            Code::Movzx_r32_rm16,
            Register::EAX,
            MemoryOperand::with_base_displ(mem_base, 2),
        )
        .ok()?,
        Instruction::with2(Code::Movd_xmm_rm32, Register::XMM1, Register::EAX).ok()?,
        Instruction::with2(Code::Movdqa_xmm_xmmm128, Register::XMM2, Register::XMM6).ok()?,
        Instruction::with2(Code::Pcmpgtb_xmm_xmmm128, Register::XMM0, Register::XMM2).ok()?,
        Instruction::with2(Code::Punpcklbw_xmm_xmmm128, Register::XMM0, Register::XMM0).ok()?,
        Instruction::with3(
            Code::Pshuflw_xmm_xmmm128_imm8,
            Register::XMM0,
            Register::XMM0,
            0xd4_u32,
        )
        .ok()?,
        Instruction::with3(
            Code::Pshufd_xmm_xmmm128_imm8,
            Register::XMM0,
            Register::XMM0,
            0xd4_u32,
        )
        .ok()?,
        Instruction::with2(Code::Movdqa_xmm_xmmm128, Register::XMM3, Register::XMM7).ok()?,
        Instruction::with2(Code::Pand_xmm_xmmm128, Register::XMM0, Register::XMM3).ok()?,
        Instruction::with2(Code::Pcmpgtb_xmm_xmmm128, Register::XMM1, Register::XMM2).ok()?,
        Instruction::with2(Code::Punpcklbw_xmm_xmmm128, Register::XMM1, Register::XMM1).ok()?,
        Instruction::with3(
            Code::Pshuflw_xmm_xmmm128_imm8,
            Register::XMM1,
            Register::XMM1,
            0xd4_u32,
        )
        .ok()?,
        Instruction::with3(
            Code::Pshufd_xmm_xmmm128_imm8,
            Register::XMM1,
            Register::XMM1,
            0xd4_u32,
        )
        .ok()?,
        Instruction::with2(Code::Pand_xmm_xmmm128, Register::XMM1, Register::XMM3).ok()?,
        Instruction::with2(
            Code::Movzx_r32_rm16,
            Register::EAX,
            MemoryOperand::with_base_displ(mem_base, 4),
        )
        .ok()?,
        Instruction::with2(Code::Movd_xmm_rm32, Register::XMM4, Register::EAX).ok()?,
        Instruction::with2(
            Code::Movzx_r32_rm16,
            Register::EAX,
            MemoryOperand::with_base_displ(mem_base, 6),
        )
        .ok()?,
        Instruction::with2(Code::Movd_xmm_rm32, Register::XMM5, Register::EAX).ok()?,
        Instruction::with2(Code::Pcmpgtb_xmm_xmmm128, Register::XMM4, Register::XMM2).ok()?,
        Instruction::with2(Code::Punpcklbw_xmm_xmmm128, Register::XMM4, Register::XMM4).ok()?,
        Instruction::with3(
            Code::Pshuflw_xmm_xmmm128_imm8,
            Register::XMM4,
            Register::XMM4,
            0xd4_u32,
        )
        .ok()?,
        Instruction::with3(
            Code::Pshufd_xmm_xmmm128_imm8,
            Register::XMM4,
            Register::XMM4,
            0xd4_u32,
        )
        .ok()?,
        Instruction::with2(Code::Pand_xmm_xmmm128, Register::XMM4, Register::XMM3).ok()?,
        Instruction::with2(Code::Pcmpgtb_xmm_xmmm128, Register::XMM5, Register::XMM2).ok()?,
        Instruction::with2(Code::Punpcklbw_xmm_xmmm128, Register::XMM5, Register::XMM5).ok()?,
        Instruction::with3(
            Code::Pshuflw_xmm_xmmm128_imm8,
            Register::XMM5,
            Register::XMM5,
            0xd4_u32,
        )
        .ok()?,
        Instruction::with3(
            Code::Pshufd_xmm_xmmm128_imm8,
            Register::XMM5,
            Register::XMM5,
            0xd4_u32,
        )
        .ok()?,
        Instruction::with2(Code::Pand_xmm_xmmm128, Register::XMM5, Register::XMM3).ok()?,
        Instruction::with2(Code::Paddq_xmm_xmmm128, Register::XMM0, Register::XMM4).ok()?,
        Instruction::with2(Code::Paddq_xmm_xmmm128, Register::XMM1, Register::XMM5).ok()?,
        Instruction::with2(Code::Paddq_xmm_xmmm128, Register::XMM0, Register::XMM1).ok()?,
        Instruction::with3(
            Code::Pshufd_xmm_xmmm128_imm8,
            Register::XMM1,
            Register::XMM0,
            0xee_u32,
        )
        .ok()?,
        Instruction::with2(Code::Paddq_xmm_xmmm128, Register::XMM1, Register::XMM0).ok()?,
    ];
    if guest_mode == GuestMode::X86_64 {
        instructions
            .push(Instruction::with2(Code::Movq_rm64_xmm, Register::RAX, Register::XMM1).ok()?);
    }
    instructions.push(
        Instruction::with2(
            Code::Movq_xmmm64_xmm,
            MemoryOperand::with_base_displ(mem_base, 0x20),
            Register::XMM1,
        )
        .ok()?,
    );

    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    let mem_offset = request_memory_operand_offset(&request, &base_case.instructions[0], 8)?;
    request.mem_init[mem_offset..mem_offset + 8]
        .copy_from_slice(&[0x61, 0x00, 0xbf, 0x00, 0xc2, 0x00, 0x80, 0x00]);
    request.xmm[0] = [0; VECTOR_REG_SIZE];
    request.xmm[1] = [0; VECTOR_REG_SIZE];
    request.xmm[2] = [0; VECTOR_REG_SIZE];
    request.xmm[3] = [0; VECTOR_REG_SIZE];
    request.xmm[4] = [0; VECTOR_REG_SIZE];
    request.xmm[5] = [0; VECTOR_REG_SIZE];
    request.xmm[6] = [0xbf, 0xbf, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    request.xmm[7] = [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
    for idx in 0..=7 {
        request.ymm_hi[idx] = [0; VECTOR_REG_SIZE];
    }
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_targeted_string_store_liveness_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    let instructions = vec![
        Instruction::with2(Code::Xor_rm64_r64, Register::R8, Register::R9).ok()?,
        Instruction::with2(Code::Add_rm64_r64, Register::R10, Register::R11).ok()?,
        Instruction::with2(Code::Or_rm64_r64, Register::R12, Register::R13).ok()?,
        Instruction::with2(Code::Sub_rm64_r64, Register::R14, Register::R15).ok()?,
        Instruction::with2(Code::Xor_rm64_r64, Register::RBX, Register::RBP).ok()?,
        Instruction::with2(Code::Add_rm64_r64, Register::RSI, Register::RDX).ok()?,
        string_inst_rep(Code::Stosq_m64_RAX, RepPrefixKind::Repe),
        Instruction::with2(Code::Add_rm64_r64, Register::R8, Register::R10).ok()?,
        Instruction::with2(Code::Xor_rm64_r64, Register::R12, Register::R14).ok()?,
        Instruction::with2(Code::Add_rm64_r64, Register::RBX, Register::RSI).ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    request.gpr[0] = 0x9e37_79b9_7f4a_7c15;
    request.gpr[1] = 7;
    request.gpr[7] = request.mem_base + 0x800;
    request.rflags &= !(1 << 10);
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_lods_rep_cases(rng: &mut impl Rng, guest_mode: GuestMode) -> Vec<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return Vec::new();
    }

    let base = guest_mem_base(guest_mode) + 0x400;
    let mut cases = Vec::with_capacity(9);
    for width in 0..4 {
        let element = STRING_ELEM_BYTES[width];
        for backward in [false, true] {
            let source = if backward { base + 2 * element } else { base };
            let Ok(set_count) = Instruction::with2(Code::Mov_r64_imm64, Register::RCX, 3) else {
                continue;
            };
            let Ok(set_source) =
                Instruction::with2(Code::Mov_r64_imm64, Register::RSI, source as i64)
            else {
                continue;
            };
            let instructions = vec![
                Instruction::with(if backward { Code::Std } else { Code::Cld }),
                set_count,
                set_source,
                string_inst_rep(
                    string_rep_code(StringRepFamily::Lods, width),
                    RepPrefixKind::Repe,
                ),
            ];
            let Some(encoded) = encode_generated_instructions_for_mode(guest_mode, &instructions)
            else {
                continue;
            };
            let Some(decoded) = decode_program_for_mode(guest_mode, &encoded) else {
                continue;
            };
            if let Some(case) = build_case(
                rng,
                decoded,
                &encoded,
                CaseKind::StringRep,
                BuildOptions {
                    guest_mode,
                    memory_setup: MemorySetup::ReadWrite,
                    seed_frame_pointer: false,
                },
            ) {
                cases.push(case);
            }
        }
    }

    let zero_count = Instruction::with2(Code::Mov_r64_imm64, Register::RCX, 0);
    let invalid_source = Instruction::with2(
        Code::Mov_r64_imm64,
        Register::RSI,
        0x0100_0000_0000_0000_u64 as i64,
    );
    if let (Ok(zero_count), Ok(invalid_source)) = (zero_count, invalid_source) {
        let instructions = vec![
            Instruction::with(Code::Cld),
            zero_count,
            invalid_source,
            string_inst_rep(Code::Lodsd_EAX_m32, RepPrefixKind::Repe),
        ];
        if let Some(encoded) = encode_generated_instructions_for_mode(guest_mode, &instructions)
            && let Some(decoded) = decode_program_for_mode(guest_mode, &encoded)
            && let Some(case) = build_case(
                rng,
                decoded,
                &encoded,
                CaseKind::StringRep,
                BuildOptions {
                    guest_mode,
                    memory_setup: MemorySetup::ReadWrite,
                    seed_frame_pointer: false,
                },
            )
        {
            cases.push(case);
        }
    }
    cases
}

fn build_targeted_simd_nul_scan_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
) -> Option<GeneratedCase> {
    if guest_mode != GuestMode::X86_64 {
        return None;
    }

    let base = valid_mem_base_reg(guest_mode);
    let instructions = vec![
        Instruction::with2(
            Code::Movdqu_xmm_xmmm128,
            Register::XMM0,
            MemoryOperand::with_base_displ(base, 3),
        )
        .ok()?,
        Instruction::with2(Code::Pxor_xmm_xmmm128, Register::XMM1, Register::XMM1).ok()?,
        Instruction::with2(Code::Pcmpeqb_xmm_xmmm128, Register::XMM0, Register::XMM1).ok()?,
        Instruction::with2(Code::Pmovmskb_r32_xmm, Register::EAX, Register::XMM0).ok()?,
        Instruction::with2(Code::Bsf_r32_rm32, Register::ECX, Register::EAX).ok()?,
        Instruction::with2(
            Code::Movdqu_xmm_xmmm128,
            Register::XMM2,
            MemoryOperand::with_base_displ(base, 35),
        )
        .ok()?,
        Instruction::with2(Code::Pxor_xmm_xmmm128, Register::XMM3, Register::XMM3).ok()?,
        Instruction::with2(Code::Pcmpeqb_xmm_xmmm128, Register::XMM3, Register::XMM2).ok()?,
        Instruction::with2(Code::Pmovmskb_r32_xmm, Register::EDX, Register::XMM3).ok()?,
        Instruction::with2(Code::Bsf_r32_rm32, Register::ESI, Register::EDX).ok()?,
    ];
    let encoded = encode_generated_instructions_for_mode(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let base_case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FocusedSequence,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )?;

    let mut request = base_case.request;
    request.gpr[7] = request.mem_base + 0x100;
    request.mem_init[0x103..0x113].fill(0x41);
    request.mem_init[0x108] = 0;
    request.mem_init[0x10f] = 0;
    request.mem_init[0x123..0x133].fill(0x7f);
    request.mem_init[0x123] = 0;
    request.mem_init[0x132] = 0;
    rebuild_case_from_request(request, base_case.instructions, CaseKind::FocusedSequence)
}

fn build_single_case_from_inst(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    inst: Instruction,
    allow_memory: bool,
) -> Option<GeneratedCase> {
    let encoded = encode_instructions_for_mode(guest_mode, &[inst])?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    if decoded.is_empty() {
        return None;
    }
    let uses_memory = decoded
        .iter()
        .try_fold(false, |uses_memory, decoded_inst| {
            let result = filter::classify(decoded_inst);
            result
                .is_safe()
                .then_some(uses_memory || result.uses_memory())
        })?;
    if !allow_memory && uses_memory {
        return None;
    }

    let mut case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::Single,
        BuildOptions {
            guest_mode,
            memory_setup: if uses_memory {
                MemorySetup::ReadWrite
            } else {
                MemorySetup::None
            },
            seed_frame_pointer: needs_frame_pointer_seed(inst.code()),
        },
    )?;
    seed_implicit_string_addresses(&mut case, &inst);
    seed_indexed_memory_case(&mut case, &inst)?;
    seed_indexed_r8_rm8_case(&mut case, &inst)?;
    seed_memory_bit_index_case(&mut case, &inst)?;
    seed_gather_inputs(&mut case.request, &inst)?;
    match inst.code() {
        Code::Xgetbv => {
            case.request.gpr[1] = 0;
        }
        Code::Shld_rm16_r16_CL | Code::Shrd_rm16_r16_CL => {
            case.request.gpr[1] = (case.request.gpr[1] & !0xff) | 1;
        }
        Code::Rdfsbase_r32 | Code::Rdfsbase_r64 | Code::Wrfsbase_r32 | Code::Wrfsbase_r64 => {
            case.request.fs_base = random_canonical_segment_base(rng);
        }
        Code::Rdgsbase_r32 | Code::Rdgsbase_r64 | Code::Wrgsbase_r32 | Code::Wrgsbase_r64 => {
            case.request.gs_base = random_canonical_segment_base(rng);
        }
        Code::Ldmxcsr_m32 | Code::VEX_Vldmxcsr_m32 => {
            let offset = request_memory_operand_offset(&case.request, &inst, 4)?;
            let value = random_valid_mxcsr(rng).to_le_bytes();
            case.request.mem_init[offset..offset + 4].copy_from_slice(&value);
            case.request.mxcsr = DEFAULT_MXCSR;
        }
        Code::Stmxcsr_m32 | Code::VEX_Vstmxcsr_m32 => {
            case.request.mxcsr = random_valid_mxcsr(rng);
        }
        Code::Fldcw_m2byte => {
            let offset = request_memory_operand_offset(&case.request, &inst, 2)?;
            let loaded_control = random_valid_fp_control(rng);
            case.request.fp_control = random_valid_fp_control(rng);
            case.request.fp_status = random_fp_status(rng);
            case.request.mem_init[offset..offset + 2]
                .copy_from_slice(&loaded_control.to_le_bytes());
        }
        Code::Fldenv_m14byte | Code::Fldenv_m28byte => {
            let field_bytes = if inst.code() == Code::Fldenv_m14byte {
                2usize
            } else {
                4usize
            };
            let offset = request_memory_operand_offset(&case.request, &inst, field_bytes * 7)?;
            let control = random_valid_fp_control(rng);
            let status = random_fp_status(rng);
            let tag = rng.random::<u16>();
            case.request.mem_init[offset..offset + 2].copy_from_slice(&control.to_le_bytes());
            case.request.mem_init[offset + field_bytes..offset + field_bytes + 2]
                .copy_from_slice(&status.to_le_bytes());
            case.request.mem_init[offset + field_bytes * 2..offset + field_bytes * 2 + 2]
                .copy_from_slice(&tag.to_le_bytes());
        }
        Code::Fnstcw_m2byte => {
            case.request.fp_control = random_valid_fp_control(rng);
            case.request.fp_status = random_fp_status(rng);
        }
        Code::Fstcw_m2byte => {
            case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
            case.request.fp_status = random_fp_status(rng);
        }
        Code::Fnstsw_m2byte | Code::Fnstsw_AX => {
            case.request.fp_control = random_valid_fp_control(rng);
            case.request.fp_status = random_fp_status(rng);
        }
        Code::Fstsw_m2byte | Code::Fstsw_AX => {
            case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
            case.request.fp_status = random_fp_status(rng);
        }
        Code::Fbld_m80bcd => {
            let offset = request_memory_operand_offset(&case.request, &inst, 10)?;
            let mut value = rng.random_range(0..=999_999_999_999_999_999_u64);
            for byte in &mut case.request.mem_init[offset..offset + 9] {
                let low = (value % 10) as u8;
                value /= 10;
                let high = (value % 10) as u8;
                value /= 10;
                *byte = low | (high << 4);
            }
            case.request.mem_init[offset + 9] = if rng.random() { 0x80 } else { 0 };
        }
        Code::Fbstp_m80bcd => {
            case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
            let values = [
                -25.5,
                25.5,
                -0.0,
                999_999_999_999_999_872.0,
                1_000_000_000_000_000_000.0,
                f64::NAN,
            ];
            let value = values[rng.random_range(0..values.len())];
            seed_nonempty_x87_state(&mut case.request, rng, 1, value);
        }
        Code::Fnstenv_m14byte
        | Code::Fnstenv_m28byte
        | Code::Fsave_m94byte
        | Code::Fsave_m108byte => {
            case.request.fp_control = random_valid_fp_control(rng);
            case.request.fp_status = random_fp_status(rng);
        }
        Code::Feni | Code::Fdisi | Code::Fsetpm => {
            case.request.fp_control = random_valid_fp_control(rng);
            case.request.fp_status = random_fp_status(rng);
        }
        Code::Fnclex => {
            case.request.fp_control = random_valid_fp_control(rng);
            case.request.fp_status = random_fp_status_with_pending_exception(rng);
        }
        Code::Fclex => {
            case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
            case.request.fp_status = random_fp_status_with_pending_exception(rng);
        }
        Code::Fninit => {
            case.request.fp_control = random_valid_fp_control(rng);
            case.request.fp_status = random_fp_status_with_pending_exception(rng);
        }
        Code::Finit => {
            case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
            case.request.fp_status = random_fp_status_with_pending_exception(rng);
        }
        Code::Fnop => {
            case.request.fp_control = random_valid_fp_control(rng);
            case.request.fp_status = random_fp_status(rng);
        }
        _ => {}
    }
    if inst.code() == Code::Xlat_m8 {
        case.request.gpr[3] = guest_mem_base(guest_mode);
    }
    seed_mmx_register_inputs(&mut case.request, &inst);
    Some(case)
}

fn seed_implicit_string_addresses(case: &mut GeneratedCase, inst: &Instruction) {
    let mut source = false;
    let mut destination = false;
    for operand in 0..inst.op_count() {
        match inst.op_kind(operand) {
            OpKind::MemorySegSI | OpKind::MemorySegESI | OpKind::MemorySegRSI => source = true,
            OpKind::MemorySegDI
            | OpKind::MemorySegEDI
            | OpKind::MemorySegRDI
            | OpKind::MemoryESDI
            | OpKind::MemoryESEDI
            | OpKind::MemoryESRDI => destination = true,
            _ => {}
        }
    }
    if source {
        case.request.gpr[6] = case.request.mem_base + 0x100;
    }
    if destination {
        case.request.gpr[7] = case.request.mem_base + 0x200;
    }
}

fn seed_mmx_register_inputs(request: &mut TestRequest, inst: &Instruction) {
    let uses_mmx = (0..inst.op_count()).any(|operand| {
        inst.op_kind(operand) == OpKind::Register && inst.op_register(operand).is_mm()
    });
    if !uses_mmx {
        return;
    }

    seed_mmx_state(request);
}

fn seed_mmx_state(request: &mut TestRequest) {
    request.fp_register_format = crate::state::FpRegisterFormat::Mmx;
    request.x87_top = 0;
    request.x87_tag_abridged = 0xff;
    for (slot, value) in request.x87_stack.iter_mut().enumerate() {
        *value = 0x1020_3040_5060_7080_u64 ^ (slot as u64).wrapping_mul(0x1111_1111_1111_1111);
    }
}

fn seed_mmx_program_inputs(request: &mut TestRequest, instructions: &[Instruction]) {
    if instructions.iter().any(|inst| {
        (0..inst.op_count()).any(|operand| {
            inst.op_kind(operand) == OpKind::Register && inst.op_register(operand).is_mm()
        })
    }) {
        seed_mmx_state(request);
    }
}

fn seed_gather_inputs(request: &mut TestRequest, inst: &Instruction) -> Option<()> {
    let Some((index_bytes, data_bytes)) = gather_lane_widths(inst.mnemonic()) else {
        return Some(());
    };

    let index_reg = inst.memory_index();
    let mask_reg = inst.op2_register();
    if !(index_reg.is_xmm() || index_reg.is_ymm()) || !(mask_reg.is_xmm() || mask_reg.is_ymm()) {
        return None;
    }

    let index = index_reg.number() as usize;
    let mask = mask_reg.number() as usize;
    request.xmm[index] = [0; VECTOR_REG_SIZE];
    request.ymm_hi[index] = [0; VECTOR_REG_SIZE];
    request.xmm[mask] = [0; VECTOR_REG_SIZE];
    request.ymm_hi[mask] = [0; VECTOR_REG_SIZE];

    let vector_bytes = if index_reg.is_ymm() { 32 } else { 16 };
    for lane in 0..vector_bytes / index_bytes {
        let value = (lane * 16) as u64;
        write_vector_lane(request, index, lane, index_bytes, value);
    }

    let mask_bytes = if mask_reg.is_ymm() { 32 } else { 16 };
    for lane in 0..mask_bytes / data_bytes {
        write_vector_lane(request, mask, lane, data_bytes, u64::MAX);
    }
    Some(())
}

fn gather_lane_widths(mnemonic: Mnemonic) -> Option<(usize, usize)> {
    match mnemonic {
        Mnemonic::Vpgatherdd | Mnemonic::Vgatherdps => Some((4, 4)),
        Mnemonic::Vpgatherdq | Mnemonic::Vgatherdpd => Some((4, 8)),
        Mnemonic::Vpgatherqd | Mnemonic::Vgatherqps => Some((8, 4)),
        Mnemonic::Vpgatherqq | Mnemonic::Vgatherqpd => Some((8, 8)),
        _ => None,
    }
}

fn write_vector_lane(
    request: &mut TestRequest,
    register: usize,
    lane: usize,
    lane_bytes: usize,
    value: u64,
) {
    let byte_offset = lane * lane_bytes;
    let (half, offset) = if byte_offset < VECTOR_REG_SIZE {
        (&mut request.xmm[register], byte_offset)
    } else {
        (&mut request.ymm_hi[register], byte_offset - VECTOR_REG_SIZE)
    };
    half[offset..offset + lane_bytes].copy_from_slice(&value.to_le_bytes()[..lane_bytes]);
}

fn random_focus_prefix_inst(
    rng: &mut dyn RngCore,
    guest_mode: GuestMode,
    available_features: X86Features,
) -> Instruction {
    match guest_mode {
        GuestMode::X86_64 => match rng.next_u32() % 3 {
            0 => random_flag_producer(rng),
            1 => random_flag_preserving_inst(rng),
            _ => random_flag_consumer(rng, available_features),
        },
        GuestMode::X86 => match rng.next_u32() % 3 {
            0 => random_flag_producer_x86(rng),
            1 => random_flag_preserving_inst_x86(rng),
            _ => random_flag_consumer_x86(rng, available_features),
        },
    }
}

fn rebuild_case_from_request(
    mut request: TestRequest,
    instructions: Vec<Instruction>,
    kind: CaseKind,
) -> Option<GeneratedCase> {
    let encoded = encode_generated_instructions_for_mode(request.guest_mode, &instructions)?;
    finalize_case_from_request(&mut request, instructions, &encoded, kind)
}

fn focused_return_target_bytes(
    guest_mode: GuestMode,
    code: Code,
    target_rip: u64,
) -> Option<Vec<u8>> {
    match code {
        Code::Retnd
        | Code::Retnd_imm16
        | Code::Retnq
        | Code::Retnq_imm16
        | Code::Retfw
        | Code::Retfw_imm16
        | Code::Retfd
        | Code::Retfd_imm16
        | Code::Retfq
        | Code::Retfq_imm16 => Some(match guest_mode {
            GuestMode::X86_64 => target_rip.to_le_bytes().to_vec(),
            GuestMode::X86 => (target_rip as u32).to_le_bytes().to_vec(),
        }),
        Code::Retnw | Code::Retnw_imm16 => Some(match guest_mode {
            GuestMode::X86_64 => target_rip.to_le_bytes().to_vec(),
            GuestMode::X86 => (target_rip as u16).to_le_bytes().to_vec(),
        }),
        _ => None,
    }
}

fn build_prefixed_focused_case(
    rng: &mut impl Rng,
    available_features: X86Features,
    target_len: usize,
    base_case: GeneratedCase,
) -> Option<GeneratedCase> {
    if base_case.instructions.len() > target_len {
        return None;
    }

    let mut instructions = Vec::with_capacity(target_len);
    for _ in 0..(target_len - base_case.instructions.len()) {
        instructions.push(random_focus_prefix_inst(
            rng,
            base_case.request.guest_mode,
            available_features,
        ));
    }
    instructions.extend(base_case.instructions.iter().cloned());

    let mut request = base_case.request;
    let encoded = encode_generated_instructions_for_mode(request.guest_mode, &instructions)?;

    if let Some(return_inst) = base_case
        .instructions
        .iter()
        .find(|inst| focused_return_target_bytes(request.guest_mode, inst.code(), 0).is_some())
    {
        let target_rip = guest_encode_rip(request.guest_mode) + encoded.len() as u64;
        let target_bytes =
            focused_return_target_bytes(request.guest_mode, return_inst.code(), target_rip)?;
        let rsp = request.gpr[4];
        write_stack_bytes(&mut request, rsp, &target_bytes)?;
    }

    finalize_case_from_request(
        &mut request,
        instructions,
        &encoded,
        CaseKind::FocusedSequence,
    )
}

fn build_suffixed_case(
    rng: &mut impl Rng,
    available_features: X86Features,
    target_len: usize,
    base_case: GeneratedCase,
    kind: CaseKind,
) -> Option<GeneratedCase> {
    if base_case.instructions.len() > target_len {
        return None;
    }

    let mut instructions = base_case.instructions.clone();
    for _ in 0..(target_len - base_case.instructions.len()) {
        instructions.push(random_focus_prefix_inst(
            rng,
            base_case.request.guest_mode,
            available_features,
        ));
    }

    let mut request = base_case.request;
    let encoded = encode_generated_instructions_for_mode(request.guest_mode, &instructions)?;
    finalize_case_from_request(&mut request, instructions, &encoded, kind)
}

fn build_focused_sequence_case(
    rng: &mut impl Rng,
    options: GenerateOptions,
    available_features: X86Features,
    target_len: usize,
) -> Option<GeneratedCase> {
    #[derive(Clone, Copy)]
    enum FocusKind {
        FlagJoin,
        AddressMatrix,
        IndexedAddressMatrix,
        NegativeAddressMatrix,
        SpecialBaseAddressMatrix,
        AddressHelperSurface,
        SubwordDisp,
        NoBaseRmFault,
        LazyFlagSource,
        LazyFlagFault,
        PackedFpToIntException,
        SimdFpException,
        LockPrefixFault,
        AtomicMemory,
        MultiResultPressure,
        LegacySimdDirtyCopy,
        InPlaceMinPosition,
        LegacyScalarZeroWidth,
        X87Observable,
        X87Control,
        Return,
    }

    let mut kinds = vec![
        FocusKind::AtomicMemory,
        FocusKind::AtomicMemory,
        FocusKind::LegacySimdDirtyCopy,
        FocusKind::LegacySimdDirtyCopy,
        FocusKind::InPlaceMinPosition,
        FocusKind::InPlaceMinPosition,
        FocusKind::LegacyScalarZeroWidth,
        FocusKind::LegacyScalarZeroWidth,
        FocusKind::PackedFpToIntException,
        FocusKind::PackedFpToIntException,
        FocusKind::SimdFpException,
        FocusKind::SimdFpException,
        FocusKind::X87Control,
        FocusKind::X87Control,
        FocusKind::Return,
    ];
    if target_len >= 6 {
        kinds.push(FocusKind::FlagJoin);
        kinds.push(FocusKind::FlagJoin);
        if options.guest_mode == GuestMode::X86_64 && available_features.contains(X86Features::BMI2)
        {
            kinds.push(FocusKind::MultiResultPressure);
            kinds.push(FocusKind::MultiResultPressure);
        }
    }
    if target_len >= 3 {
        kinds.push(FocusKind::LazyFlagSource);
    }
    if options.allow_memory && target_len >= 3 {
        kinds.push(FocusKind::AddressMatrix);
        kinds.push(FocusKind::AddressMatrix);
        kinds.push(FocusKind::IndexedAddressMatrix);
        kinds.push(FocusKind::NegativeAddressMatrix);
        kinds.push(FocusKind::SpecialBaseAddressMatrix);
        kinds.push(FocusKind::AddressHelperSurface);
        kinds.push(FocusKind::SubwordDisp);
        kinds.push(FocusKind::SubwordDisp);
        kinds.push(FocusKind::X87Observable);
        kinds.push(FocusKind::X87Observable);
    }
    if options.allow_memory && options.allow_faults && target_len >= 2 {
        kinds.push(FocusKind::LazyFlagFault);
        kinds.push(FocusKind::NoBaseRmFault);
    }
    if options.allow_faults {
        kinds.push(FocusKind::LockPrefixFault);
        kinds.push(FocusKind::LockPrefixFault);
    }

    for _ in 0..64 {
        let kind = kinds[rng.random_range(0..kinds.len())];
        let base_case = match kind {
            FocusKind::FlagJoin => match rng.random_range(0..6) {
                0 => build_targeted_flag_join_case(rng, options.guest_mode),
                1 => build_targeted_flag_join_signed_case(rng, options.guest_mode),
                2 => build_targeted_flag_join_parity_case(rng, options.guest_mode),
                3 => build_targeted_flag_join_overflow_case(rng, options.guest_mode),
                4 => build_targeted_flag_join_sbb_case(rng, options.guest_mode),
                _ => build_targeted_flag_join_cmov_case(rng, options.guest_mode),
            },
            FocusKind::AddressMatrix => {
                build_targeted_setcc_address_matrix_case(rng, options.guest_mode)
            }
            FocusKind::IndexedAddressMatrix => {
                build_targeted_indexed_setcc_address_matrix_case(rng, options.guest_mode)
            }
            FocusKind::NegativeAddressMatrix => {
                build_targeted_negative_setcc_address_matrix_case(rng, options.guest_mode)
            }
            FocusKind::SpecialBaseAddressMatrix => {
                build_targeted_special_base_setcc_address_matrix_case(rng, options.guest_mode)
            }
            FocusKind::AddressHelperSurface => {
                build_targeted_address_helper_surface_case(rng, options.guest_mode)
            }
            FocusKind::SubwordDisp => build_subword_disp_case(rng, options.guest_mode),
            FocusKind::NoBaseRmFault => {
                build_targeted_no_base_rm_fault_case(rng, options.guest_mode)
            }
            FocusKind::LazyFlagSource => {
                build_targeted_lazy_flag_source_clobber_case(rng, options.guest_mode)
            }
            FocusKind::LazyFlagFault => {
                build_targeted_lazy_flag_fault_case(rng, options.guest_mode)
            }
            FocusKind::PackedFpToIntException => build_targeted_packed_fp_to_int_exception_case(
                rng,
                options.guest_mode,
                options.allow_faults,
                available_features,
            ),
            FocusKind::SimdFpException => build_targeted_simd_fp_exception_case(
                rng,
                options.guest_mode,
                options.allow_faults,
                available_features,
            ),
            FocusKind::LockPrefixFault => {
                build_targeted_lock_prefix_fault_case(rng, options.guest_mode, options.allow_faults)
            }
            FocusKind::AtomicMemory => build_targeted_atomic_memory_case(
                rng,
                options.guest_mode,
                options.allow_memory,
                target_len,
            ),
            FocusKind::MultiResultPressure => {
                build_multi_result_pressure_case(rng, options.guest_mode, available_features)
            }
            FocusKind::LegacySimdDirtyCopy => build_targeted_legacy_simd_dirty_copy_case(
                rng,
                options.guest_mode,
                options.allow_memory,
            ),
            FocusKind::InPlaceMinPosition => {
                build_targeted_in_place_min_position_case(rng, options.guest_mode)
            }
            FocusKind::LegacyScalarZeroWidth => {
                build_targeted_legacy_scalar_zero_width_case(rng, options.guest_mode)
            }
            FocusKind::X87Observable => {
                build_targeted_x87_observable_case(rng, options.guest_mode, options.allow_memory)
            }
            FocusKind::X87Control => {
                build_targeted_x87_control_case(rng, options.guest_mode, options.allow_memory)
            }
            FocusKind::Return => build_targeted_return_focus_case(rng, options.guest_mode),
        };
        let Some(base_case) = base_case else {
            continue;
        };
        if matches!(
            kind,
            FocusKind::FlagJoin
                | FocusKind::AddressMatrix
                | FocusKind::IndexedAddressMatrix
                | FocusKind::NegativeAddressMatrix
                | FocusKind::SpecialBaseAddressMatrix
                | FocusKind::AddressHelperSurface
                | FocusKind::SubwordDisp
                | FocusKind::NoBaseRmFault
                | FocusKind::LazyFlagSource
                | FocusKind::LazyFlagFault
                | FocusKind::LockPrefixFault
                | FocusKind::MultiResultPressure
                | FocusKind::InPlaceMinPosition
        ) {
            return Some(base_case);
        }
        if let Some(case) =
            build_prefixed_focused_case(rng, available_features, target_len, base_case)
        {
            return Some(case);
        }
    }

    None
}

fn build_x87_focused_sequence_case(
    rng: &mut impl Rng,
    options: GenerateOptions,
    _available_features: X86Features,
    target_len: usize,
) -> Option<GeneratedCase> {
    if !options.allow_memory || target_len < 3 {
        return None;
    }

    if (0..64).next().is_some() {
        let guest_mode = options.guest_mode;
        let mem_base = valid_mem_base_reg(guest_mode);
        let initial_depth = rng.random_range(2..=4);
        let mut depth = initial_depth;
        let mut instructions = Vec::with_capacity(target_len);
        let mut uses_memory = false;
        let mut needs_m64_input = false;
        let mut needs_cw_input = false;

        for _ in 0..target_len {
            let mut candidates = Vec::<(Instruction, usize)>::new();

            if depth == 0 {
                candidates.push((Instruction::with(Code::Fld1), 1));
                if let Ok(inst) = Instruction::with1(
                    Code::Fld_m64fp,
                    MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_M64_INPUT_OFFSET),
                ) {
                    candidates.push((inst, 1));
                }
            } else {
                candidates.push((Instruction::with(Code::Fabs), depth));
                candidates.push((Instruction::with(Code::Fchs), depth));
                candidates.push((Instruction::with(Code::Fsqrt), depth));
                candidates.push((Instruction::with(Code::Frndint), depth));
                candidates.push((Instruction::with(Code::Ftst), depth));
                candidates.push((
                    Instruction::with1(Code::Fnstsw_AX, Register::AX).ok()?,
                    depth,
                ));
                candidates.push((Instruction::with(Code::Fnop), depth));
                candidates.push((Instruction::with(Code::Fnclex), depth));
                candidates.push((Instruction::with(Code::Fincstp), depth));
                candidates.push((Instruction::with(Code::Fdecstp), depth));
                if depth < X87_STACK_SLOTS {
                    candidates.push((Instruction::with(Code::Fld1), depth + 1));
                }

                if depth < X87_STACK_SLOTS
                    && let Ok(inst) = Instruction::with1(
                        Code::Fld_m64fp,
                        MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_M64_INPUT_OFFSET),
                    )
                {
                    candidates.push((inst, depth + 1));
                }
                if let Ok(inst) = Instruction::with1(
                    Code::Fstp_m64fp,
                    MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_OUTPUT_OFFSET),
                ) {
                    candidates.push((inst, depth - 1));
                }
                if let Ok(inst) = Instruction::with1(
                    Code::Fistp_m32int,
                    MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_OUTPUT_OFFSET),
                ) {
                    candidates.push((inst, depth - 1));
                }
                if let Ok(inst) = Instruction::with1(
                    Code::Fisttp_m32int,
                    MemoryOperand::with_base_displ(mem_base, X87_OBSERVABLE_OUTPUT_OFFSET),
                ) {
                    candidates.push((inst, depth - 1));
                }
                if let Ok(inst) = Instruction::with1(
                    Code::Fldcw_m2byte,
                    MemoryOperand::with_base_displ(mem_base, X87_CONTROL_WORD_OFFSET),
                ) {
                    candidates.push((inst, depth));
                }
                if let Ok(inst) = Instruction::with1(
                    Code::Fnstcw_m2byte,
                    MemoryOperand::with_base_displ(mem_base, X87_CONTROL_WORD_OFFSET),
                ) {
                    candidates.push((inst, depth));
                }

                if depth > 1 {
                    let sti = rng.random_range(1..depth.min(X87_STACK_SLOTS));
                    let sti_reg = x87_reg(sti as u8);
                    candidates.push((
                        Instruction::with2(Code::Fxch_st0_sti, Register::ST0, sti_reg).ok()?,
                        depth,
                    ));
                    if depth < X87_STACK_SLOTS {
                        candidates
                            .push((Instruction::with1(Code::Fld_sti, sti_reg).ok()?, depth + 1));
                    }
                    candidates.push((Instruction::with1(Code::Fst_sti, sti_reg).ok()?, depth));
                    candidates.push((Instruction::with1(Code::Fstp_sti, sti_reg).ok()?, depth - 1));
                    candidates.push((
                        Instruction::with2(Code::Fcom_st0_sti, Register::ST0, sti_reg).ok()?,
                        depth,
                    ));
                    candidates.push((
                        Instruction::with2(Code::Fcomp_st0_sti, Register::ST0, sti_reg).ok()?,
                        depth - 1,
                    ));
                }
            }

            let choice = rng.random_range(0..candidates.len());
            let (inst, next_depth) = candidates.swap_remove(choice);
            uses_memory |= inst.memory_base() != Register::None;
            needs_m64_input |= inst.code() == Code::Fld_m64fp;
            needs_cw_input |= inst.code() == Code::Fldcw_m2byte;
            depth = next_depth;
            instructions.push(inst);
        }

        let encoded = encode_instructions_for_mode(guest_mode, &instructions)?;
        let decoded = decode_program_for_mode(guest_mode, &encoded)?;
        let mut case = build_case(
            rng,
            decoded,
            &encoded,
            CaseKind::FocusedSequence,
            BuildOptions {
                guest_mode,
                memory_setup: if uses_memory {
                    MemorySetup::ReadWrite
                } else {
                    MemorySetup::None
                },
                seed_frame_pointer: false,
            },
        )?;

        let st0_value = random_x87_observable_input(rng);
        seed_nonempty_x87_state(&mut case.request, rng, initial_depth, st0_value);
        case.request.fp_control = masked_fp_control(random_valid_fp_control(rng));
        case.request.fp_status &= 0xC7FF;
        case.request.fp_status |= (u16::from(case.request.x87_top) & 7) << 11;

        if needs_m64_input
            && let Some((idx, _)) = case
                .instructions
                .iter()
                .enumerate()
                .find(|(_, inst)| inst.code() == Code::Fld_m64fp)
        {
            let offset = request_memory_operand_offset(&case.request, &case.instructions[idx], 8)?;
            let input = random_x87_observable_input(rng);
            case.request.mem_init[offset..offset + 8].copy_from_slice(&input.to_le_bytes());
        }

        if needs_cw_input
            && let Some((idx, _)) = case
                .instructions
                .iter()
                .enumerate()
                .find(|(_, inst)| inst.code() == Code::Fldcw_m2byte)
        {
            let offset = request_memory_operand_offset(&case.request, &case.instructions[idx], 2)?;
            let loaded = masked_fp_control(random_valid_fp_control(rng));
            case.request.mem_init[offset..offset + 2].copy_from_slice(&loaded.to_le_bytes());
        }

        return Some(case);
    }

    None
}

fn is_indexed_r8_rm8_code(code: Code) -> bool {
    INDEXED_R8_RM8_SINGLE_CODES.contains(&code)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GprRmWidth {
    W8,
    W16,
    W32,
    W64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RmOperandClass {
    Xmm,
    Ymm,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MemoryOperandClass {
    BaseIndexed,
    Absolute,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TemplateOperandKind {
    GprMixedRm(GprRmWidth),
    VectorMixedRm(RmOperandClass),
    MemoryOnly(MemoryOperandClass),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct TemplateOperandSpec {
    operand: u32,
    kind: TemplateOperandKind,
}

const GPR_MIXED_RM_CODE_MARKERS: &[&str] = &[
    "_rm8", "_rm16", "_rm32", "_rm64", "_r16m16", "_r32m8", "_r64m8", "_r32m16", "_r64m16",
    "_r32m32", "_r64m32", "_r32m64", "_r64m64",
];
const VECTOR_MIXED_RM_CODE_MARKERS: &[&str] = &["_xmmm", "_ymmm"];
const MEMORY_ONLY_CODE_MARKERS: &[&str] =
    &["_m2byte", "_m8", "_m16", "_m32", "_m64", "_m128", "_m256"];
const ABSOLUTE_MEMORY_CODE_MARKERS: &[&str] = &["_moffs8", "_moffs16", "_moffs32", "_moffs64"];

fn code_name_contains_any(code: Code, needles: &[&str]) -> bool {
    let name = format!("{code:?}");
    needles.iter().any(|needle| name.contains(needle))
}

fn unique_template_operand<T: Copy>(
    code: Code,
    classify: impl Fn(OpCodeOperandKind) -> Option<T>,
) -> Option<(u32, T)> {
    let mut found = None;
    for (index, kind) in code.op_code().op_kinds().iter().copied().enumerate() {
        let Some(class) = classify(kind) else {
            continue;
        };
        if found.is_some() {
            return None;
        }
        found = Some((index as u32, class));
    }
    found
}

impl TemplateOperandSpec {
    fn for_code(code: Code) -> Option<Self> {
        if code_name_contains_any(code, GPR_MIXED_RM_CODE_MARKERS)
            && let Some((operand, width)) = unique_template_operand(code, gpr_rm_width_for_kind)
        {
            return Some(Self {
                operand,
                kind: TemplateOperandKind::GprMixedRm(width),
            });
        }

        if code_name_contains_any(code, VECTOR_MIXED_RM_CODE_MARKERS)
            && let Some((operand, class)) = unique_template_operand(code, vector_rm_class_for_kind)
        {
            return Some(Self {
                operand,
                kind: TemplateOperandKind::VectorMixedRm(class),
            });
        }

        unique_template_operand(code, memory_only_class_for_kind).and_then(|(operand, class)| {
            let markers = match class {
                MemoryOperandClass::BaseIndexed => MEMORY_ONLY_CODE_MARKERS,
                MemoryOperandClass::Absolute => ABSOLUTE_MEMORY_CODE_MARKERS,
            };
            code_name_contains_any(code, markers).then_some(Self {
                operand,
                kind: TemplateOperandKind::MemoryOnly(class),
            })
        })
    }

    fn required_shapes(self, guest_mode: GuestMode, code: Code) -> &'static [TemplateShape] {
        match self.kind {
            TemplateOperandKind::GprMixedRm(_)
                if guest_mode == GuestMode::X86_64 && is_indexed_r8_rm8_code(code) =>
            {
                LOW8_INDEXED_TEMPLATE_SHAPES
            }
            TemplateOperandKind::GprMixedRm(_) | TemplateOperandKind::VectorMixedRm(_) => {
                STANDARD_TEMPLATE_SHAPES
            }
            TemplateOperandKind::MemoryOnly(MemoryOperandClass::BaseIndexed) => {
                MEMORY_ONLY_TEMPLATE_SHAPES
            }
            TemplateOperandKind::MemoryOnly(MemoryOperandClass::Absolute) => {
                ABSOLUTE_MEMORY_TEMPLATE_SHAPES
            }
        }
    }

    fn apply_shape(
        self,
        inst: &mut Instruction,
        guest_mode: GuestMode,
        code: Code,
        shape: TemplateShape,
    ) -> Option<()> {
        match self.kind {
            TemplateOperandKind::GprMixedRm(width) => {
                self.apply_gpr_rm_shape(inst, guest_mode, code, width, shape)
            }
            TemplateOperandKind::VectorMixedRm(class) => {
                self.apply_vector_rm_shape(inst, guest_mode, class, shape)
            }
            TemplateOperandKind::MemoryOnly(class) => {
                self.apply_memory_only_shape(inst, guest_mode, class, shape)
            }
        }
    }

    fn apply_gpr_rm_shape(
        self,
        inst: &mut Instruction,
        guest_mode: GuestMode,
        code: Code,
        width: GprRmWidth,
        shape: TemplateShape,
    ) -> Option<()> {
        match shape {
            TemplateShape::RegisterForm => {
                set_generic_register_operand(
                    inst,
                    self.operand,
                    template_shape_register(width, guest_mode, self.operand),
                )?;
            }
            TemplateShape::MemoryBaseForm => {
                set_generic_memory_operand(
                    inst,
                    self.operand,
                    valid_mem_base_reg(guest_mode),
                    Register::None,
                    1,
                    memory_shape_displacement(width),
                    1,
                );
            }
            TemplateShape::MemoryIndexedForm => {
                set_generic_memory_operand(
                    inst,
                    self.operand,
                    valid_mem_base_reg(guest_mode),
                    memory_shape_index_reg(guest_mode),
                    1,
                    0,
                    1,
                );
            }
            TemplateShape::MemoryIndexedLow8Form => {
                if guest_mode != GuestMode::X86_64 || !is_indexed_r8_rm8_code(code) {
                    return None;
                }
                set_generic_register_operand(inst, 0, Register::SIL)?;
                set_generic_memory_operand(
                    inst,
                    self.operand,
                    Register::RDI,
                    Register::RAX,
                    1,
                    0,
                    1,
                );
            }
            TemplateShape::MemoryAbsoluteForm => return None,
        }

        Some(())
    }

    fn apply_vector_rm_shape(
        self,
        inst: &mut Instruction,
        guest_mode: GuestMode,
        class: RmOperandClass,
        shape: TemplateShape,
    ) -> Option<()> {
        match shape {
            TemplateShape::RegisterForm => {
                set_generic_register_operand(
                    inst,
                    self.operand,
                    template_shape_vector_register(class, self.operand),
                )?;
            }
            TemplateShape::MemoryBaseForm => {
                set_generic_memory_operand(
                    inst,
                    self.operand,
                    valid_mem_base_reg(guest_mode),
                    Register::None,
                    1,
                    rm_memory_displacement(class),
                    1,
                );
            }
            TemplateShape::MemoryIndexedForm => {
                set_generic_memory_operand(
                    inst,
                    self.operand,
                    valid_mem_base_reg(guest_mode),
                    memory_shape_index_reg(guest_mode),
                    1,
                    0,
                    1,
                );
            }
            TemplateShape::MemoryIndexedLow8Form | TemplateShape::MemoryAbsoluteForm => {
                return None;
            }
        }

        Some(())
    }

    fn apply_memory_only_shape(
        self,
        inst: &mut Instruction,
        guest_mode: GuestMode,
        class: MemoryOperandClass,
        shape: TemplateShape,
    ) -> Option<()> {
        match shape {
            TemplateShape::MemoryBaseForm => {
                if class != MemoryOperandClass::BaseIndexed {
                    return None;
                }
                set_generic_memory_operand(
                    inst,
                    self.operand,
                    valid_mem_base_reg(guest_mode),
                    Register::None,
                    1,
                    0x20,
                    1,
                );
            }
            TemplateShape::MemoryIndexedForm => {
                if class != MemoryOperandClass::BaseIndexed {
                    return None;
                }
                set_generic_memory_operand(
                    inst,
                    self.operand,
                    valid_mem_base_reg(guest_mode),
                    memory_shape_index_reg(guest_mode),
                    1,
                    0,
                    1,
                );
            }
            TemplateShape::MemoryAbsoluteForm => {
                if class != MemoryOperandClass::Absolute {
                    return None;
                }
                set_generic_memory_operand(
                    inst,
                    self.operand,
                    Register::None,
                    Register::None,
                    1,
                    guest_mem_base(guest_mode) + 0x80,
                    absolute_memory_displacement_size(guest_mode),
                );
            }
            TemplateShape::RegisterForm | TemplateShape::MemoryIndexedLow8Form => return None,
        }

        Some(())
    }
}

fn gpr_rm_width_for_kind(kind: OpCodeOperandKind) -> Option<GprRmWidth> {
    match kind {
        OpCodeOperandKind::r8_or_mem => Some(GprRmWidth::W8),
        OpCodeOperandKind::r16_or_mem | OpCodeOperandKind::r16_reg_mem => Some(GprRmWidth::W16),
        OpCodeOperandKind::r32_or_mem
        | OpCodeOperandKind::r32_or_mem_mpx
        | OpCodeOperandKind::r32_reg_mem => Some(GprRmWidth::W32),
        OpCodeOperandKind::r64_or_mem
        | OpCodeOperandKind::r64_or_mem_mpx
        | OpCodeOperandKind::r64_reg_mem => Some(GprRmWidth::W64),
        _ => None,
    }
}

fn vector_rm_class_for_kind(kind: OpCodeOperandKind) -> Option<RmOperandClass> {
    match kind {
        OpCodeOperandKind::xmm_or_mem | OpCodeOperandKind::xmm_rm => Some(RmOperandClass::Xmm),
        OpCodeOperandKind::ymm_or_mem | OpCodeOperandKind::ymm_rm => Some(RmOperandClass::Ymm),
        _ => None,
    }
}

fn memory_only_class_for_kind(kind: OpCodeOperandKind) -> Option<MemoryOperandClass> {
    match kind {
        OpCodeOperandKind::mem
        | OpCodeOperandKind::mem_mpx
        | OpCodeOperandKind::mem_mib
        | OpCodeOperandKind::mem_vsib32x
        | OpCodeOperandKind::mem_vsib64x
        | OpCodeOperandKind::mem_vsib32y
        | OpCodeOperandKind::mem_vsib64y
        | OpCodeOperandKind::mem_vsib32z
        | OpCodeOperandKind::mem_vsib64z
        | OpCodeOperandKind::sibmem => Some(MemoryOperandClass::BaseIndexed),
        OpCodeOperandKind::mem_offs => Some(MemoryOperandClass::Absolute),
        _ => None,
    }
}

fn memory_shape_index_reg(guest_mode: GuestMode) -> Register {
    match guest_mode {
        GuestMode::X86_64 => Register::RAX,
        GuestMode::X86 => Register::EAX,
    }
}

fn absolute_memory_displacement_size(guest_mode: GuestMode) -> u32 {
    match guest_mode {
        GuestMode::X86_64 => 8,
        GuestMode::X86 => 4,
    }
}

const LARGE_BASE_DISPLACEMENT: u64 = 0x10f0;

fn memory_shape_displacement(width: GprRmWidth) -> u64 {
    LARGE_BASE_DISPLACEMENT
        + match width {
            GprRmWidth::W8 => 1,
            GprRmWidth::W16 => 2,
            GprRmWidth::W32 => 4,
            GprRmWidth::W64 => 8,
        }
}

fn rm_memory_displacement(class: RmOperandClass) -> u64 {
    match class {
        RmOperandClass::Xmm => 0x10,
        RmOperandClass::Ymm => 0x20,
    }
}

fn template_shape_register(width: GprRmWidth, guest_mode: GuestMode, operand: u32) -> Register {
    match (guest_mode, width) {
        (GuestMode::X86_64, GprRmWidth::W8) => pick_register(
            operand,
            &[Register::BL, Register::CL, Register::DL, Register::R8L],
        ),
        (GuestMode::X86, GprRmWidth::W8) => pick_register(
            operand,
            &[Register::BL, Register::CL, Register::DL, Register::AL],
        ),
        (GuestMode::X86_64, GprRmWidth::W16) => pick_register(
            operand,
            &[Register::BX, Register::CX, Register::DX, Register::R8W],
        ),
        (GuestMode::X86, GprRmWidth::W16) => pick_register(
            operand,
            &[Register::BX, Register::CX, Register::DX, Register::AX],
        ),
        (GuestMode::X86_64, GprRmWidth::W32) => pick_register(
            operand,
            &[Register::EBX, Register::ECX, Register::EDX, Register::R8D],
        ),
        (GuestMode::X86, GprRmWidth::W32) => pick_register(
            operand,
            &[Register::EBX, Register::ECX, Register::EDX, Register::EAX],
        ),
        (GuestMode::X86_64, GprRmWidth::W64) => pick_register(
            operand,
            &[Register::RBX, Register::RCX, Register::RDX, Register::R8],
        ),
        (GuestMode::X86, GprRmWidth::W64) => unreachable!("x86 has no 64-bit GPR rm operand"),
    }
}

fn template_shape_vector_register(class: RmOperandClass, operand: u32) -> Register {
    match class {
        RmOperandClass::Xmm => pick_register(
            operand,
            &[
                Register::XMM0,
                Register::XMM1,
                Register::XMM2,
                Register::XMM3,
            ],
        ),
        RmOperandClass::Ymm => pick_register(
            operand,
            &[
                Register::YMM0,
                Register::YMM1,
                Register::YMM2,
                Register::YMM3,
            ],
        ),
    }
}

fn reservednop_width(code: Code) -> Option<GprRmWidth> {
    match code {
        Code::Reservednop_rm16_r16_0F18
        | Code::Reservednop_rm16_r16_0F19
        | Code::Reservednop_rm16_r16_0F1A
        | Code::Reservednop_rm16_r16_0F1B
        | Code::Reservednop_rm16_r16_0F1C
        | Code::Reservednop_rm16_r16_0F1D
        | Code::Reservednop_rm16_r16_0F1E
        | Code::Reservednop_rm16_r16_0F1F => Some(GprRmWidth::W16),
        Code::Reservednop_rm32_r32_0F0D
        | Code::Reservednop_rm32_r32_0F18
        | Code::Reservednop_rm32_r32_0F19
        | Code::Reservednop_rm32_r32_0F1A
        | Code::Reservednop_rm32_r32_0F1B
        | Code::Reservednop_rm32_r32_0F1C
        | Code::Reservednop_rm32_r32_0F1D
        | Code::Reservednop_rm32_r32_0F1E
        | Code::Reservednop_rm32_r32_0F1F => Some(GprRmWidth::W32),
        Code::Reservednop_rm64_r64_0F0D
        | Code::Reservednop_rm64_r64_0F18
        | Code::Reservednop_rm64_r64_0F19
        | Code::Reservednop_rm64_r64_0F1A
        | Code::Reservednop_rm64_r64_0F1B
        | Code::Reservednop_rm64_r64_0F1C
        | Code::Reservednop_rm64_r64_0F1D
        | Code::Reservednop_rm64_r64_0F1E
        | Code::Reservednop_rm64_r64_0F1F => Some(GprRmWidth::W64),
        _ => None,
    }
}

fn reservednop_register(width: GprRmWidth, guest_mode: GuestMode) -> Register {
    template_shape_register(width, guest_mode, 0)
}

fn sample_special_template_shape_instruction_for_code(
    guest_mode: GuestMode,
    code: Code,
    shape: TemplateShape,
) -> Option<Instruction> {
    if let Some(width) = reservednop_width(code) {
        let mem = match shape {
            TemplateShape::MemoryBaseForm => MemoryOperand::with_base_displ(
                valid_mem_base_reg(guest_mode),
                memory_shape_displacement(width) as i64,
            ),
            TemplateShape::MemoryIndexedForm => MemoryOperand::with_base_index(
                valid_mem_base_reg(guest_mode),
                memory_shape_index_reg(guest_mode),
            ),
            _ => return None,
        };
        return Instruction::with2(code, mem, reservednop_register(width, guest_mode)).ok();
    }

    if matches!(code, Code::Shld_rm16_r16_imm8 | Code::Shrd_rm16_r16_imm8) {
        return match shape {
            TemplateShape::RegisterForm => {
                Instruction::with3(code, Register::AX, Register::BX, 1).ok()
            }
            TemplateShape::MemoryBaseForm => Instruction::with3(
                code,
                MemoryOperand::with_base_displ(valid_mem_base_reg(guest_mode), 2),
                Register::BX,
                1,
            )
            .ok(),
            TemplateShape::MemoryIndexedForm => Instruction::with3(
                code,
                MemoryOperand::with_base_index(
                    valid_mem_base_reg(guest_mode),
                    memory_shape_index_reg(guest_mode),
                ),
                Register::BX,
                1,
            )
            .ok(),
            TemplateShape::MemoryIndexedLow8Form | TemplateShape::MemoryAbsoluteForm => None,
        };
    }

    None
}

fn sample_special_template_immediate_instruction_for_code(
    code: Code,
    immediate: TemplateImmediateSpec,
) -> Option<Instruction> {
    match (code, immediate.operand, immediate.kind) {
        (Code::Enterw_imm16_imm8 | Code::Enterq_imm16_imm8, 0, TemplateImmediateKind::Imm16)
        | (Code::Enterw_imm16_imm8 | Code::Enterq_imm16_imm8, 1, TemplateImmediateKind::Imm8) => {
            Instruction::with2(code, 0x20, 1).ok()
        }
        (Code::Shld_rm16_r16_imm8 | Code::Shrd_rm16_r16_imm8, 2, TemplateImmediateKind::Imm8) => {
            Instruction::with3(code, Register::AX, Register::BX, 1).ok()
        }
        _ => None,
    }
}

pub fn required_template_shapes_for_mode(
    guest_mode: GuestMode,
    code: Code,
) -> &'static [TemplateShape] {
    if reservednop_width(code).is_some() {
        return &[];
    }
    TemplateOperandSpec::for_code(code)
        .map(|spec| spec.required_shapes(guest_mode, code))
        .unwrap_or(&[])
}

pub fn required_template_shapes(code: Code) -> &'static [TemplateShape] {
    required_template_shapes_for_mode(GuestMode::X86_64, code)
}

pub fn required_template_immediates(code: Code) -> Vec<TemplateImmediateSpec> {
    code.op_code()
        .op_kinds()
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(operand, kind)| {
            template_immediate_kind_for_operand_kind(kind).map(|kind| TemplateImmediateSpec {
                operand: operand as u32,
                kind,
            })
        })
        .collect()
}

pub fn required_template_registers_for_mode(
    guest_mode: GuestMode,
    code: Code,
) -> Vec<TemplateRegisterSpec> {
    code.op_code()
        .op_kinds()
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(operand, kind)| {
            template_register_variant_for_operand_kind(guest_mode, kind).map(|variant| {
                TemplateRegisterSpec {
                    operand: operand as u32,
                    variant,
                }
            })
        })
        .collect()
}

fn sample_template_probe_instruction_for_code(
    guest_mode: GuestMode,
    code: Code,
) -> Option<Instruction> {
    if let Some(&shape) = required_template_shapes_for_mode(guest_mode, code).first() {
        return sample_template_shape_instruction_for_code(guest_mode, code, shape);
    }
    if let Some(immediate) = required_template_immediates(code).into_iter().next() {
        return sample_template_immediate_instruction_for_code(guest_mode, code, immediate);
    }
    if let Some(register) = required_template_registers_for_mode(guest_mode, code)
        .into_iter()
        .next()
    {
        return sample_template_register_instruction_for_code(guest_mode, code, register);
    }
    sample_generic_instruction_for_mode(code, guest_mode)
}

pub fn required_template_flag_buckets_for_mode(
    guest_mode: GuestMode,
    code: Code,
) -> &'static [TemplateFlagBucket] {
    sample_template_probe_instruction_for_code(guest_mode, code)
        .filter(|inst| template_flag_mask_for_instruction(inst) != 0)
        .map(|_| TEMPLATE_FLAG_BUCKETS)
        .unwrap_or(&[])
}

pub fn required_template_prefix_forms(code: Code) -> &'static [TemplatePrefixForm] {
    match code {
        Code::Cmpxchg_rm64_r64
        | Code::Cmpxchg_rm32_r32
        | Code::Cmpxchg_rm16_r16
        | Code::Cmpxchg_rm8_r8
        | Code::Xadd_rm64_r64
        | Code::Xadd_rm32_r32
        | Code::Xadd_rm16_r16
        | Code::Xadd_rm8_r8 => LOCK_MEMORY_TEMPLATE_PREFIX_FORMS,
        _ => &[],
    }
}

fn sample_template_prefix_instruction_for_code(
    guest_mode: GuestMode,
    code: Code,
    prefix: TemplatePrefixForm,
) -> Option<Instruction> {
    match prefix {
        TemplatePrefixForm::LockMemory => {
            if !required_template_shapes_for_mode(guest_mode, code)
                .contains(&TemplateShape::MemoryBaseForm)
            {
                return None;
            }
            if !code.op_code().can_use_lock_prefix() {
                return None;
            }
            let mut inst = sample_template_shape_instruction_for_code(
                guest_mode,
                code,
                TemplateShape::MemoryBaseForm,
            )?;
            if !is_memory_op_kind(inst.op0_kind()) {
                return None;
            }
            inst.set_has_lock_prefix(true);
            sample_roundtrips_as(code, guest_mode, &inst).then_some(inst)
        }
    }
}

fn sample_template_shape_instruction_for_code(
    guest_mode: GuestMode,
    code: Code,
    shape: TemplateShape,
) -> Option<Instruction> {
    if let Some(inst) = sample_special_template_shape_instruction_for_code(guest_mode, code, shape)
    {
        return sample_roundtrips_as(code, guest_mode, &inst).then_some(inst);
    }

    let mut inst = sample_generic_instruction_for_mode(code, guest_mode)?;
    TemplateOperandSpec::for_code(code)?.apply_shape(&mut inst, guest_mode, code, shape)?;

    sample_roundtrips_as(code, guest_mode, &inst).then_some(inst)
}

fn sample_template_immediate_instruction_for_code(
    guest_mode: GuestMode,
    code: Code,
    immediate: TemplateImmediateSpec,
) -> Option<Instruction> {
    if let Some(inst) = sample_special_template_immediate_instruction_for_code(code, immediate) {
        return sample_roundtrips_as(code, guest_mode, &inst).then_some(inst);
    }

    let mut inst = sample_generic_instruction_for_mode(code, guest_mode)?;
    apply_template_immediate_operand(&mut inst, immediate.operand, immediate.kind)?;
    sample_roundtrips_as(code, guest_mode, &inst).then_some(inst)
}

fn sample_template_register_instruction_for_code(
    guest_mode: GuestMode,
    code: Code,
    register: TemplateRegisterSpec,
) -> Option<Instruction> {
    let mut inst = sample_generic_instruction_for_mode(code, guest_mode)?;
    apply_template_register_variant(&mut inst, register.operand, register.variant)?;
    sample_roundtrips_as(code, guest_mode, &inst).then_some(inst)
}

fn build_template_shape_case_for_code(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    code: Code,
    shape: TemplateShape,
    allow_memory: bool,
) -> Option<GeneratedCase> {
    let inst = sample_template_shape_instruction_for_code(guest_mode, code, shape)?;
    let case = build_single_case_from_inst(rng, guest_mode, inst, allow_memory)?;
    requested_code_matches_program(code, &case.instructions).then_some(case)
}

fn build_template_register_case_for_code(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    code: Code,
    register: TemplateRegisterSpec,
    allow_memory: bool,
) -> Option<GeneratedCase> {
    let inst = sample_template_register_instruction_for_code(guest_mode, code, register)?;
    let case = build_single_case_from_inst(rng, guest_mode, inst, allow_memory)?;
    requested_code_matches_program(code, &case.instructions).then_some(case)
}

fn build_template_immediate_case_for_code(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    code: Code,
    immediate: TemplateImmediateSpec,
    allow_memory: bool,
) -> Option<GeneratedCase> {
    let inst = sample_template_immediate_instruction_for_code(guest_mode, code, immediate)?;
    let case = build_single_case_from_inst(rng, guest_mode, inst, allow_memory)?;
    requested_code_matches_program(code, &case.instructions).then_some(case)
}

fn build_template_flag_case_for_code(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    code: Code,
    bucket: TemplateFlagBucket,
    allow_memory: bool,
) -> Option<GeneratedCase> {
    let inst = sample_template_probe_instruction_for_code(guest_mode, code)?;
    let mask = template_flag_mask_for_instruction(&inst);
    if mask == 0 {
        return None;
    }

    let mut case = build_single_case_from_inst(rng, guest_mode, inst, allow_memory)?;
    let seeded = match bucket {
        TemplateFlagBucket::RelevantBitsClear => case.request.rflags & !mask,
        TemplateFlagBucket::RelevantBitsSet => case.request.rflags | mask,
    };
    canonicalize_request_rflags(&mut case.request, seeded);
    requested_code_matches_program(code, &case.instructions).then_some(case)
}

fn build_template_prefix_case_for_code(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    code: Code,
    prefix: TemplatePrefixForm,
    allow_memory: bool,
) -> Option<GeneratedCase> {
    let inst = sample_template_prefix_instruction_for_code(guest_mode, code, prefix)?;
    let case = build_single_case_from_inst(rng, guest_mode, inst, allow_memory)?;
    requested_code_matches_program(code, &case.instructions).then_some(case)
}

pub fn can_generate_template_shape(
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    code: Code,
    shape: TemplateShape,
) -> bool {
    if !code_is_available_in_guest_mode(code, guest_mode) {
        return false;
    }
    if !available_features.contains(required_features_for_sampled_code(code)) {
        return false;
    }
    if !required_template_shapes_for_mode(guest_mode, code).contains(&shape) {
        return false;
    }

    let mut rng =
        StdRng::seed_from_u64(0x4f19_64b2_88c7_2d11 ^ ((code as u64) << 8) ^ shape as u64);
    build_template_shape_case_for_code(&mut rng, guest_mode, code, shape, allow_memory).is_some()
}

pub fn can_generate_template_immediate(
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    code: Code,
    immediate: TemplateImmediateSpec,
) -> bool {
    if !code_is_available_in_guest_mode(code, guest_mode) {
        return false;
    }
    if !available_features.contains(required_features_for_sampled_code(code)) {
        return false;
    }
    if !required_template_immediates(code).contains(&immediate) {
        return false;
    }

    let mut rng = StdRng::seed_from_u64(
        0x0df5_eed2_19c2_8aa1
            ^ ((code as u64) << 12)
            ^ ((immediate.operand as u64) << 4)
            ^ immediate.kind as u64,
    );
    build_template_immediate_case_for_code(&mut rng, guest_mode, code, immediate, allow_memory)
        .is_some()
}

pub fn can_generate_template_register(
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    code: Code,
    register: TemplateRegisterSpec,
) -> bool {
    if !code_is_available_in_guest_mode(code, guest_mode) {
        return false;
    }
    if !available_features.contains(required_features_for_sampled_code(code)) {
        return false;
    }
    if !required_template_registers_for_mode(guest_mode, code).contains(&register) {
        return false;
    }

    let mut rng = StdRng::seed_from_u64(
        0x9c5e_1191_4f87_a223
            ^ ((code as u64) << 12)
            ^ ((register.operand as u64) << 4)
            ^ register.variant as u64,
    );
    build_template_register_case_for_code(&mut rng, guest_mode, code, register, allow_memory)
        .is_some()
}

pub fn can_generate_template_flag_bucket(
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    code: Code,
    bucket: TemplateFlagBucket,
) -> bool {
    if !code_is_available_in_guest_mode(code, guest_mode) {
        return false;
    }
    if !available_features.contains(required_features_for_sampled_code(code)) {
        return false;
    }
    if !required_template_flag_buckets_for_mode(guest_mode, code).contains(&bucket) {
        return false;
    }

    let mut rng =
        StdRng::seed_from_u64(0x6a79_e002_11f4_b9ad ^ ((code as u64) << 8) ^ bucket as u64);
    build_template_flag_case_for_code(&mut rng, guest_mode, code, bucket, allow_memory).is_some()
}

pub fn can_generate_template_prefix_form(
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    code: Code,
    prefix: TemplatePrefixForm,
) -> bool {
    if !code_is_available_in_guest_mode(code, guest_mode) {
        return false;
    }
    if !available_features.contains(required_features_for_sampled_code(code)) {
        return false;
    }
    if !required_template_prefix_forms(code).contains(&prefix) {
        return false;
    }

    let mut rng =
        StdRng::seed_from_u64(0x0c51_7a11_4e90_bf23 ^ ((code as u64) << 8) ^ prefix as u64);
    build_template_prefix_case_for_code(&mut rng, guest_mode, code, prefix, allow_memory).is_some()
}

fn seed_indexed_r8_rm8_case(case: &mut GeneratedCase, inst: &Instruction) -> Option<()> {
    if case.request.guest_mode != GuestMode::X86_64 || !is_indexed_r8_rm8_code(inst.code()) {
        return Some(());
    }
    if inst.memory_base() != Register::RDI || inst.memory_index() != Register::RAX {
        return Some(());
    }

    let dst_reg = inst.op0_register();
    let dst_full = full_gpr_for_low8(dst_reg, case.request.guest_mode)?;
    let dst_index = request_gpr_index(dst_full)?;
    let base_index = request_gpr_index(inst.memory_base())?;
    let index_index = request_gpr_index(inst.memory_index())?;
    if dst_index == base_index || dst_index == index_index {
        return Some(());
    }

    case.request.gpr[base_index] = guest_mem_base(case.request.guest_mode) + 0x80;
    case.request.gpr[index_index] = INDEXED_R8_RM8_INDEX_VALUE;
    case.request.gpr[dst_index] =
        (case.request.gpr[dst_index] & !0xff) | u64::from(INDEXED_R8_RM8_DST_VALUE);

    let offset = request_memory_operand_offset(&case.request, inst, 1)?;
    case.request.mem_init[offset] = INDEXED_R8_RM8_MEM_VALUE;
    Some(())
}

fn seed_indexed_memory_case(case: &mut GeneratedCase, inst: &Instruction) -> Option<()> {
    if inst.is_ip_rel_memory_operand() {
        return Some(());
    }

    let base = inst.memory_base();
    if base != Register::None
        && let Some(base_index) = request_gpr_index(base)
    {
        case.request.gpr[base_index] = guest_mem_base(case.request.guest_mode) + 0x80;
    }

    let index = inst.memory_index();
    if index != Register::None
        && let Some(index_slot) = request_gpr_index(index)
    {
        case.request.gpr[index_slot] = INDEXED_R8_RM8_INDEX_VALUE;
    }

    Some(())
}

fn seed_memory_bit_index_case(case: &mut GeneratedCase, inst: &Instruction) -> Option<()> {
    if !matches!(
        inst.code(),
        Code::Bt_rm16_r16
            | Code::Bt_rm32_r32
            | Code::Bt_rm64_r64
            | Code::Bts_rm16_r16
            | Code::Bts_rm32_r32
            | Code::Bts_rm64_r64
            | Code::Btr_rm16_r16
            | Code::Btr_rm32_r32
            | Code::Btr_rm64_r64
            | Code::Btc_rm16_r16
            | Code::Btc_rm32_r32
            | Code::Btc_rm64_r64
    ) || inst.op_kind(0) != OpKind::Memory
    {
        return Some(());
    }

    let index = request_gpr_index(inst.op1_register().full_register())?;
    case.request.gpr[index] = 7;
    Some(())
}

fn build_single_case_from_templates(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    targeted_only: bool,
) -> Option<GeneratedCase> {
    if rng.random::<u8>() % 4 == 0
        && let Some(case) = build_targeted_x87_observable_case(rng, guest_mode, allow_memory)
    {
        return Some(case);
    }

    if targeted_only
        && rng.random::<u8>() % 3 != 0
        && let Some(case) =
            build_targeted_setup_hotspot_case(rng, guest_mode, allow_memory, available_features)
    {
        return Some(case);
    }

    if allow_memory
        && guest_mode == GuestMode::X86_64
        && rng.random::<u8>() % 4 == 0
        && let Some(case) =
            build_required_template_shape_case(rng, guest_mode, available_features, targeted_only)
    {
        return Some(case);
    }

    if rng.random::<u8>() % 5 == 0
        && let Some(case) = build_required_template_immediate_case(
            rng,
            guest_mode,
            allow_memory,
            available_features,
            targeted_only,
        )
    {
        return Some(case);
    }

    if guest_mode == GuestMode::X86_64
        && rng.random::<u8>() % 6 == 0
        && let Some(case) = build_required_template_register_case(
            rng,
            guest_mode,
            allow_memory,
            available_features,
            targeted_only,
        )
    {
        return Some(case);
    }

    if rng.random::<u8>() % 6 == 0
        && let Some(case) = build_required_template_flag_case(
            rng,
            guest_mode,
            allow_memory,
            available_features,
            targeted_only,
        )
    {
        return Some(case);
    }

    let mut templates = all_templates(available_features);
    templates.retain(|(code, _)| !is_host_environment_observable_code(*code));
    if targeted_only {
        templates.retain(|(code, _)| is_targeted_single_code(*code));
    }
    if templates.is_empty() {
        return None;
    }

    for _ in 0..64 {
        let idx = rng.random_range(0..templates.len());
        let (code, builder) = &templates[idx];
        let inst = builder(rng, *code);
        if let Some(case) = build_single_case_from_inst(rng, guest_mode, inst, allow_memory) {
            return Some(case);
        }
    }

    None
}

fn build_required_template_register_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    targeted_only: bool,
) -> Option<GeneratedCase> {
    let codes = all_templates(available_features)
        .into_iter()
        .map(|(code, _)| code)
        .collect::<BTreeSet<_>>();
    let pairs = codes
        .into_iter()
        .filter(|code| !is_host_environment_observable_code(*code))
        .filter(|code| !targeted_only || is_targeted_single_code(*code))
        .flat_map(|code| {
            required_template_registers_for_mode(guest_mode, code)
                .into_iter()
                .map(move |register| (code, register))
        })
        .collect::<Vec<_>>();
    if pairs.is_empty() {
        return None;
    }

    for _ in 0..32 {
        let (code, register) = pairs[rng.random_range(0..pairs.len())];
        if let Some(case) =
            build_template_register_case_for_code(rng, guest_mode, code, register, allow_memory)
        {
            return Some(case);
        }
    }

    None
}

fn build_required_template_immediate_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    targeted_only: bool,
) -> Option<GeneratedCase> {
    let codes = all_templates(available_features)
        .into_iter()
        .map(|(code, _)| code)
        .collect::<BTreeSet<_>>();
    let pairs = codes
        .into_iter()
        .filter(|code| !is_host_environment_observable_code(*code))
        .filter(|code| !targeted_only || is_targeted_single_code(*code))
        .flat_map(|code| {
            required_template_immediates(code)
                .into_iter()
                .map(move |immediate| (code, immediate))
        })
        .collect::<Vec<_>>();
    if pairs.is_empty() {
        return None;
    }

    for _ in 0..32 {
        let (code, immediate) = pairs[rng.random_range(0..pairs.len())];
        if let Some(case) =
            build_template_immediate_case_for_code(rng, guest_mode, code, immediate, allow_memory)
        {
            return Some(case);
        }
    }

    None
}

fn build_required_template_flag_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    allow_memory: bool,
    available_features: X86Features,
    targeted_only: bool,
) -> Option<GeneratedCase> {
    let codes = all_templates(available_features)
        .into_iter()
        .map(|(code, _)| code)
        .collect::<BTreeSet<_>>();
    let pairs = codes
        .into_iter()
        .filter(|code| !is_host_environment_observable_code(*code))
        .filter(|code| !targeted_only || is_targeted_single_code(*code))
        .flat_map(|code| {
            required_template_flag_buckets_for_mode(guest_mode, code)
                .iter()
                .copied()
                .map(move |bucket| (code, bucket))
        })
        .collect::<Vec<_>>();
    if pairs.is_empty() {
        return None;
    }

    for _ in 0..32 {
        let (code, bucket) = pairs[rng.random_range(0..pairs.len())];
        if let Some(case) =
            build_template_flag_case_for_code(rng, guest_mode, code, bucket, allow_memory)
        {
            return Some(case);
        }
    }

    None
}

#[cfg(test)]
fn build_indexed_r8_rm8_single_case_for_code(
    rng: &mut impl Rng,
    code: Code,
) -> Option<GeneratedCase> {
    build_template_shape_case_for_code(
        rng,
        GuestMode::X86_64,
        code,
        TemplateShape::MemoryIndexedLow8Form,
        true,
    )
}

fn build_required_template_shape_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    available_features: X86Features,
    targeted_only: bool,
) -> Option<GeneratedCase> {
    let codes = all_templates(available_features)
        .into_iter()
        .map(|(code, _)| code)
        .collect::<BTreeSet<_>>();
    let pairs = codes
        .into_iter()
        .filter(|code| !targeted_only || is_targeted_single_code(*code))
        .flat_map(|code| {
            required_template_shapes_for_mode(guest_mode, code)
                .iter()
                .copied()
                .map(move |shape| (code, shape))
        })
        .collect::<Vec<_>>();
    if pairs.is_empty() {
        return None;
    }

    for _ in 0..32 {
        let (code, shape) = pairs[rng.random_range(0..pairs.len())];
        if let Some(case) = build_template_shape_case_for_code(rng, guest_mode, code, shape, true) {
            return Some(case);
        }
    }

    None
}

fn build_targeted_single_case(
    rng: &mut impl Rng,
    allow_memory: bool,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    if rng.random::<u8>() % 3 != 0
        && let Some(case) = build_targeted_setup_hotspot_case(
            rng,
            GuestMode::X86_64,
            allow_memory,
            available_features,
        )
    {
        return Some(case);
    }

    build_single_case_from_templates(
        rng,
        GuestMode::X86_64,
        allow_memory,
        available_features,
        true,
    )
}

fn generate_single_case(
    rng: &mut impl Rng,
    allow_memory: bool,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    build_single_case_x64(rng, allow_memory, available_features)
}

pub(crate) fn generate_program_case(
    rng: &mut impl Rng,
    options: GenerateOptions,
    available_features: X86Features,
    target_len: usize,
) -> Option<GeneratedCase> {
    let mut modes = vec![
        CaseKind::StraightLine,
        CaseKind::FlagChain,
        CaseKind::SystemFlagChain,
        CaseKind::SystemFlagChain,
    ];
    if options.allow_memory {
        modes.push(CaseKind::MemoryChain);
        modes.push(CaseKind::StringRep);
        modes.push(CaseKind::StringRep);
        if target_len >= 3 {
            modes.push(CaseKind::ZeroCountMemory);
        }
        if target_len >= 4 {
            modes.push(CaseKind::WrappedCountMemory);
        }
    }
    if target_len >= 3 {
        modes.push(CaseKind::FocusedSequence);
        modes.push(CaseKind::FocusedSequence);
    }
    modes.push(CaseKind::ControlFlow);
    if target_len >= 5 {
        modes.push(CaseKind::MultiBlock);
        modes.push(CaseKind::MultiBlock);
    }
    if options.allow_faults {
        modes.push(CaseKind::FaultChain);
        if target_len >= 3 {
            modes.push(CaseKind::ZeroCountFault);
            modes.push(CaseKind::WrappedCountFault);
        }
    }

    let kind = modes[rng.random_range(0..modes.len())];
    match kind {
        CaseKind::CoverageGuided | CaseKind::TraceGuided => None,
        CaseKind::StraightLine => build_straight_line_case(rng, target_len),
        CaseKind::FlagChain => build_flag_chain_case(rng, available_features, target_len),
        CaseKind::SystemFlagChain => build_system_flag_chain_case(rng, target_len),
        CaseKind::MemoryChain => build_memory_chain_case(rng, target_len),
        CaseKind::StringRep => build_string_rep_case(rng, options, target_len),
        CaseKind::FaultChain => build_fault_chain_case(rng, target_len),
        CaseKind::ZeroCountMemory => build_zero_count_memory_case(rng, target_len),
        CaseKind::ZeroCountFault => build_zero_count_fault_case(rng, target_len),
        CaseKind::WrappedCountMemory => build_wrapped_count_memory_case(rng, target_len),
        CaseKind::WrappedCountFault => build_wrapped_count_fault_case(rng, target_len),
        CaseKind::FocusedSequence => {
            build_focused_sequence_case(rng, options, available_features, target_len)
        }
        CaseKind::ControlFlow => control_flow::generate_case(options.guest_mode, rng, target_len),
        CaseKind::MultiBlock => {
            control_flow::generate_multiblock_case(options.guest_mode, rng, target_len)
        }
        CaseKind::Single => None,
    }
}

fn needs_frame_pointer_seed(code: Code) -> bool {
    matches!(
        code,
        Code::Enterw_imm16_imm8 | Code::Enterq_imm16_imm8 | Code::Leavew | Code::Leaveq
    )
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TraceGuidedOptions {
    pub allow_memory: bool,
    pub allow_control: bool,
    pub allow_unconstrained_memory: bool,
}

#[derive(Clone, Debug)]
pub struct TraceGuidedProgram {
    guest_mode: GuestMode,
    encoded: Vec<u8>,
    instructions: Vec<Instruction>,
    memory_setup: MemorySetup,
    memory_constraints: Option<TraceMemoryConstraints>,
    seed_frame_pointer: bool,
    has_memory: bool,
    has_control: bool,
}

impl TraceGuidedProgram {
    #[must_use]
    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }

    #[must_use]
    pub const fn uses_memory(&self) -> bool {
        self.has_memory
    }

    #[must_use]
    pub const fn has_control_flow(&self) -> bool {
        self.has_control
    }
}

/// Analyzes bytes observed in a real translation trace without allocating a
/// synthetic architectural state. Ordinary, memory, and closed control-flow
/// sequences share this path so corpus selection can reason about all of them.
pub fn trace_guided_program(
    guest_mode: GuestMode,
    encoded: &[u8],
    options: TraceGuidedOptions,
) -> Option<TraceGuidedProgram> {
    let Some(instructions) = decode_program_for_mode(guest_mode, encoded) else {
        if std::env::var_os("CROSSCHECK_TRACE_REJECT").is_some() {
            eprintln!("trace reject: decode failed for {} bytes", encoded.len());
        }
        return None;
    };
    if top_level_return_uses_unmodeled_stack_target(&instructions, guest_mode) {
        if std::env::var_os("CROSSCHECK_TRACE_REJECT").is_some() {
            eprintln!("trace reject: top-level return target is overwritten in-window");
        }
        return None;
    }
    if trace_window_has_nonfinal_cross86_exit(&instructions) {
        if std::env::var_os("CROSSCHECK_TRACE_REJECT").is_some() {
            eprintln!("trace reject: non-final instruction can leave the translated block");
        }
        return None;
    }
    let mut has_memory = false;
    let mut has_control = false;
    for inst in &instructions {
        if requires_unmodeled_trace_input(inst) {
            if std::env::var_os("CROSSCHECK_TRACE_REJECT").is_some() {
                eprintln!("trace reject: unmodeled {:#x} {:?}", inst.ip(), inst.code());
            }
            return None;
        }
        match filter::classify(inst) {
            filter::FilterResult::Safe {
                kind: filter::SafeKind::StraightLine,
                memory,
            } => has_memory |= memory != filter::MemoryAccess::None,
            filter::FilterResult::Safe {
                kind:
                    filter::SafeKind::ControlFlow(
                        filter::ControlFlowKind::ConditionalBranch
                        | filter::ControlFlowKind::DirectJump
                        | filter::ControlFlowKind::DirectCall
                        | filter::ControlFlowKind::Return
                        | filter::ControlFlowKind::Trap,
                    ),
                memory,
            } => {
                has_control = true;
                has_memory |= memory != filter::MemoryAccess::None;
            }
            other => {
                if std::env::var_os("CROSSCHECK_TRACE_REJECT").is_some() {
                    eprintln!(
                        "trace reject: filter {:#x} {:?}: {other:?}",
                        inst.ip(),
                        inst.code()
                    );
                }
                return None;
            }
        }
    }
    if (has_memory && !options.allow_memory) || (has_control && !options.allow_control) {
        return None;
    }
    if has_control
        && !trace_control_flow_is_closed_acyclic(&instructions, guest_mode, encoded.len())
    {
        if std::env::var_os("CROSSCHECK_TRACE_REJECT").is_some() {
            eprintln!("trace reject: control flow is not closed and acyclic");
        }
        return None;
    }
    let memory_constraints = if has_memory {
        match trace_memory_constraints(&instructions, guest_mode) {
            Some(constraints) => Some(constraints),
            None => {
                if !options.allow_unconstrained_memory {
                    if std::env::var_os("CROSSCHECK_TRACE_REJECT").is_some() {
                        eprintln!("trace reject: memory inputs are not self-contained");
                    }
                    return None;
                }
                if std::env::var_os("CROSSCHECK_TRACE_REJECT").is_some() {
                    eprintln!("trace note: using unconstrained memory inputs");
                }
                None
            }
        }
    } else {
        None
    };
    let seed_frame_pointer = instructions
        .iter()
        .any(|inst| needs_frame_pointer_seed(inst.code()));
    Some(TraceGuidedProgram {
        guest_mode,
        encoded: encoded.to_vec(),
        instructions,
        memory_setup: if has_memory {
            MemorySetup::ReadWrite
        } else {
            MemorySetup::None
        },
        memory_constraints,
        seed_frame_pointer,
        has_memory,
        has_control,
    })
}

pub fn build_trace_guided_case(
    rng: &mut impl Rng,
    program: &TraceGuidedProgram,
) -> Option<GeneratedCase> {
    build_trace_guided_case_variant(rng, program, 0)
}

pub fn build_trace_guided_case_variant(
    rng: &mut impl Rng,
    program: &TraceGuidedProgram,
    variant: usize,
) -> Option<GeneratedCase> {
    let mut case = build_case(
        rng,
        program.instructions.clone(),
        &program.encoded,
        CaseKind::TraceGuided,
        BuildOptions {
            guest_mode: program.guest_mode,
            memory_setup: program.memory_setup,
            seed_frame_pointer: program.seed_frame_pointer,
        },
    )?;
    apply_trace_state_profile(&mut case.request, variant, program.seed_frame_pointer);
    if let Some(constraints) = &program.memory_constraints {
        constraints.apply(&mut case.request)?;
    }
    case = finalize_case_from_request(
        &mut case.request,
        program.instructions.clone(),
        &program.encoded,
        CaseKind::TraceGuided,
    )?;
    if program.has_control {
        // A linear undefined-flag analysis is not sound across arbitrary joins.
        // Control-flow effects remain observable through all other architectural
        // state while final arithmetic flags are conservatively ignored.
        let all_flags = rflags_bits_to_mask(tracked_flag_bits());
        case.undefined_flags_mask = all_flags;
        case.fault_undefined_flags_mask = all_flags;
    }
    Some(case)
}

fn apply_trace_state_profile(
    request: &mut TestRequest,
    variant: usize,
    preserve_frame_pointer: bool,
) {
    let rsp = request.gpr[4];
    let rbp = request.gpr[5];
    match variant % 8 {
        0 => return,
        1 => fill_trace_state(request, 0, 0x202),
        2 => fill_trace_state(request, u64::MAX, 0xcd7),
        3 => fill_trace_state(request, 0x5555_5555_5555_5555, 0x657),
        4 => fill_trace_state(request, 0xaaaa_aaaa_aaaa_aaaa, 0xe93),
        5 => {
            const EDGES: [u64; 8] = [
                0,
                1,
                u32::MAX as u64,
                i32::MIN as u32 as u64,
                i32::MAX as u64,
                u64::MAX,
                i64::MIN as u64,
                i64::MAX as u64,
            ];
            for (index, register) in request.gpr.iter_mut().enumerate() {
                *register = EDGES[index % EDGES.len()];
            }
            for (index, vector) in request.xmm.iter_mut().enumerate() {
                for (lane, bytes) in vector.chunks_exact_mut(8).enumerate() {
                    bytes.copy_from_slice(&EDGES[(index + lane) % EDGES.len()].to_le_bytes());
                }
            }
            for (index, vector) in request.ymm_hi.iter_mut().enumerate() {
                for (lane, bytes) in vector.chunks_exact_mut(8).enumerate() {
                    bytes.copy_from_slice(
                        &EDGES[(index + lane + request.xmm.len()) % EDGES.len()].to_le_bytes(),
                    );
                }
            }
            request.rflags = 0xad7;
        }
        6 => {
            for (index, register) in request.gpr.iter_mut().enumerate() {
                *register = 1_u64.rotate_left(index as u32 * 7);
            }
            for (index, vector) in request.xmm.iter_mut().enumerate() {
                *vector = [0; VECTOR_REG_SIZE];
                vector[index % VECTOR_REG_SIZE] = 1 << (index & 7);
            }
            for (index, vector) in request.ymm_hi.iter_mut().enumerate() {
                *vector = [0; VECTOR_REG_SIZE];
                vector[(index * 5) % VECTOR_REG_SIZE] = 0x80 >> (index & 7);
            }
            request.rflags = 0x203;
        }
        7 => {
            for (index, register) in request.gpr.iter_mut().enumerate() {
                *register = u64::MAX.rotate_left(index as u32 * 11) ^ (index as u64 + 1);
            }
            for vector in &mut request.xmm {
                *vector = core::array::from_fn(|index| 0xff_u8.wrapping_sub(index as u8));
            }
            for vector in &mut request.ymm_hi {
                *vector = core::array::from_fn(|index| (index as u8).wrapping_mul(17));
            }
            request.rflags = 0xe47;
        }
        _ => unreachable!(),
    }
    request.gpr[4] = rsp;
    if preserve_frame_pointer {
        request.gpr[5] = rbp;
    }
    canonicalize_request_arch_state(request);
}

fn fill_trace_state(request: &mut TestRequest, value: u64, rflags: u64) {
    request.gpr.fill(value);
    let bytes = value.to_le_bytes();
    for vector in &mut request.xmm {
        vector[..8].copy_from_slice(&bytes);
        vector[8..].copy_from_slice(&bytes);
    }
    for vector in &mut request.ymm_hi {
        vector[..8].copy_from_slice(&bytes);
        vector[8..].copy_from_slice(&bytes);
    }
    request.mem_init[..request.mem_len as usize].fill(value as u8);
    request.rflags = rflags;
}

/// Builds a register-only straight-line case from a real trace.
pub fn trace_guided_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    encoded: &[u8],
) -> Option<GeneratedCase> {
    let program = trace_guided_program(guest_mode, encoded, TraceGuidedOptions::default())?;
    build_trace_guided_case(rng, &program)
}

/// Builds a self-contained memory case from bytes observed in a real trace.
///
/// Address registers must remain unchanged before every use. Base registers
/// are translated into the synthetic memory window and index registers are
/// fixed at zero, preserving displacement relationships without recording
/// application memory.
pub fn trace_guided_memory_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    encoded: &[u8],
) -> Option<GeneratedCase> {
    let program = trace_guided_program(
        guest_mode,
        encoded,
        TraceGuidedOptions {
            allow_memory: true,
            allow_control: false,
            allow_unconstrained_memory: false,
        },
    )?;
    if !program.uses_memory() {
        return None;
    }
    build_trace_guided_case(rng, &program)
}

/// Builds a self-contained acyclic control-flow case from a real trace window.
///
/// Every direct edge must remain inside the copied window and every path must
/// terminate at its end or at a trap. This excludes loops and dynamic targets
/// while preserving real branch/flag instruction combinations.
pub fn trace_guided_control_case(
    rng: &mut impl Rng,
    guest_mode: GuestMode,
    encoded: &[u8],
    allow_memory: bool,
) -> Option<GeneratedCase> {
    let program = trace_guided_program(
        guest_mode,
        encoded,
        TraceGuidedOptions {
            allow_memory,
            allow_control: true,
            allow_unconstrained_memory: false,
        },
    )?;
    if !program.has_control_flow() {
        return None;
    }
    build_trace_guided_case(rng, &program)
}

fn trace_window_has_nonfinal_cross86_exit(instructions: &[Instruction]) -> bool {
    instructions
        .get(..instructions.len().saturating_sub(1))
        .is_some_and(|prefix| prefix.iter().any(can_leave_cross86_block))
}

fn can_leave_cross86_block(inst: &Instruction) -> bool {
    matches!(
        inst.code(),
        Code::Div_rm8
            | Code::Div_rm16
            | Code::Div_rm32
            | Code::Div_rm64
            | Code::Idiv_rm8
            | Code::Idiv_rm16
            | Code::Idiv_rm32
            | Code::Idiv_rm64
    )
}

fn top_level_return_uses_unmodeled_stack_target(
    instructions: &[Instruction],
    guest_mode: GuestMode,
) -> bool {
    let Some(last) = instructions.last() else {
        return false;
    };
    if !matches!(
        filter::classify(last).safe_kind(),
        Some(filter::SafeKind::ControlFlow(
            filter::ControlFlowKind::Return
        ))
    ) {
        return false;
    }

    // The default synthetic stack is seeded with the request end address in
    // every pointer slot, so a top-level RET is self-contained as long as the
    // slot it pops still contains that seeded value. Track simple stack-pointer
    // motion and reject only when the final return slot was overwritten by the
    // copied window, e.g. `push [mem]; ret`.
    let stack_pointer = match guest_mode {
        GuestMode::X86_64 => Register::RSP,
        GuestMode::X86 => Register::ESP,
    };
    let pointer_bytes = guest_pointer_bytes(guest_mode) as i64;
    let mut sp_delta = 0_i64;
    let mut written = Vec::<(i64, i64)>::new();
    let mut info_factory = InstructionInfoFactory::new();
    for inst in &instructions[..instructions.len() - 1] {
        if mnemonic_starts_with(inst, "Push") {
            sp_delta = sp_delta.checked_sub(pointer_bytes).unwrap_or(i64::MIN);
            written.push((sp_delta, sp_delta + pointer_bytes));
            continue;
        }
        if mnemonic_starts_with(inst, "Pop") {
            sp_delta = sp_delta.checked_add(pointer_bytes).unwrap_or(i64::MAX);
            continue;
        }

        let info = info_factory.info(inst);
        for memory in info.used_memory() {
            if !matches!(
                memory.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            ) || memory.base().full_register() != stack_pointer.full_register()
                || memory.index() != Register::None
            {
                continue;
            }
            let start = sp_delta.saturating_add(memory.displacement() as i64);
            let len = i64::try_from(memory.memory_size().size()).unwrap_or(pointer_bytes);
            written.push((start, start.saturating_add(len.max(1))));
        }

        if info.used_registers().iter().any(|register| {
            matches!(
                register.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            ) && register.register().full_register() == stack_pointer.full_register()
        }) && !apply_simple_stack_pointer_update(inst, stack_pointer, &mut sp_delta)
        {
            return true;
        }
    }

    let return_slot = (sp_delta, sp_delta.saturating_add(pointer_bytes));
    written
        .iter()
        .any(|&(start, end)| start < return_slot.1 && return_slot.0 < end)
}

fn mnemonic_starts_with(inst: &Instruction, prefix: &str) -> bool {
    format!("{:?}", inst.mnemonic()).starts_with(prefix)
}

fn apply_simple_stack_pointer_update(
    inst: &Instruction,
    stack_pointer: Register,
    sp_delta: &mut i64,
) -> bool {
    if inst.op0_kind() != OpKind::Register
        || inst.op0_register().full_register() != stack_pointer.full_register()
    {
        return false;
    }
    match inst.mnemonic() {
        Mnemonic::Add => {
            let Some(imm) = immediate_i64(inst, 1) else {
                return false;
            };
            *sp_delta = sp_delta.saturating_add(imm);
            true
        }
        Mnemonic::Sub => {
            let Some(imm) = immediate_i64(inst, 1) else {
                return false;
            };
            *sp_delta = sp_delta.saturating_sub(imm);
            true
        }
        Mnemonic::Lea => {
            if inst.op1_kind() != OpKind::Memory
                || inst.memory_base().full_register() != stack_pointer.full_register()
                || inst.memory_index() != Register::None
            {
                return false;
            }
            *sp_delta = sp_delta.saturating_add(inst.memory_displacement64() as i64);
            true
        }
        _ => false,
    }
}

fn immediate_i64(inst: &Instruction, operand: u32) -> Option<i64> {
    Some(match inst.op_kind(operand) {
        OpKind::Immediate8 => i64::from(inst.immediate8()),
        OpKind::Immediate8to16 => i64::from(inst.immediate8to16() as i16),
        OpKind::Immediate8to32 => i64::from(inst.immediate8to32() as i32),
        OpKind::Immediate8to64 => inst.immediate8to64() as i64,
        OpKind::Immediate16 => i64::from(inst.immediate16()),
        OpKind::Immediate32 => i64::from(inst.immediate32()),
        OpKind::Immediate32to64 => inst.immediate32to64() as i64,
        OpKind::Immediate64 => inst.immediate64() as i64,
        _ => return None,
    })
}

fn trace_control_flow_is_closed_acyclic(
    instructions: &[Instruction],
    guest_mode: GuestMode,
    encoded_len: usize,
) -> bool {
    let start = guest_encode_rip(guest_mode);
    let Some(end) = start.checked_add(encoded_len as u64) else {
        return false;
    };
    let by_ip = instructions
        .iter()
        .enumerate()
        .map(|(index, inst)| (inst.ip(), index))
        .collect::<BTreeMap<_, _>>();
    if by_ip.len() != instructions.len() || !by_ip.contains_key(&start) {
        return false;
    }

    #[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
    struct WalkState {
        ip: u64,
        returns: Vec<u64>,
    }

    fn visit(
        ip: u64,
        end: u64,
        returns: Vec<u64>,
        instructions: &[Instruction],
        by_ip: &BTreeMap<u64, usize>,
        active: &mut BTreeSet<WalkState>,
        done: &mut BTreeSet<WalkState>,
    ) -> bool {
        if ip == end {
            return true;
        }
        let state = WalkState { ip, returns };
        if done.contains(&state) {
            return true;
        }
        if !active.insert(state.clone()) {
            return false;
        }
        let Some(&index) = by_ip.get(&ip) else {
            return false;
        };

        let inst = &instructions[index];
        let result = match filter::classify(inst).safe_kind() {
            Some(filter::SafeKind::StraightLine) => visit(
                inst.next_ip(),
                end,
                state.returns.clone(),
                instructions,
                by_ip,
                active,
                done,
            ),
            Some(filter::SafeKind::ControlFlow(filter::ControlFlowKind::ConditionalBranch)) => {
                visit(
                    inst.next_ip(),
                    end,
                    state.returns.clone(),
                    instructions,
                    by_ip,
                    active,
                    done,
                ) && visit(
                    inst.near_branch_target(),
                    end,
                    state.returns.clone(),
                    instructions,
                    by_ip,
                    active,
                    done,
                )
            }
            Some(filter::SafeKind::ControlFlow(filter::ControlFlowKind::DirectJump)) => visit(
                inst.near_branch_target(),
                end,
                state.returns.clone(),
                instructions,
                by_ip,
                active,
                done,
            ),
            Some(filter::SafeKind::ControlFlow(filter::ControlFlowKind::DirectCall)) => {
                const MAX_SYNTHETIC_CALL_DEPTH: usize = 8;
                if state.returns.len() >= MAX_SYNTHETIC_CALL_DEPTH {
                    false
                } else {
                    let mut returns = state.returns.clone();
                    returns.push(inst.next_ip());
                    visit(
                        inst.near_branch_target(),
                        end,
                        returns,
                        instructions,
                        by_ip,
                        active,
                        done,
                    )
                }
            }
            Some(filter::SafeKind::ControlFlow(filter::ControlFlowKind::Return)) => {
                let mut returns = state.returns.clone();
                if let Some(target) = returns.pop() {
                    visit(target, end, returns, instructions, by_ip, active, done)
                } else {
                    true
                }
            }
            Some(filter::SafeKind::ControlFlow(filter::ControlFlowKind::Trap)) => true,
            _ => false,
        };
        active.remove(&state);
        if result {
            done.insert(state);
        }
        result
    }

    visit(
        start,
        end,
        Vec::new(),
        instructions,
        &by_ip,
        &mut BTreeSet::new(),
        &mut BTreeSet::new(),
    )
}

#[derive(Clone, Debug, Default)]
struct TraceMemoryConstraints {
    bases: BTreeMap<usize, (i64, i64)>,
    zero: BTreeSet<usize>,
}

impl TraceMemoryConstraints {
    fn apply(&self, request: &mut TestRequest) -> Option<()> {
        const GUARD: u64 = 128;
        let memory_start = request.mem_base.checked_add(GUARD)?;
        let memory_end = request
            .mem_base
            .checked_add(u64::from(request.mem_len))?
            .checked_sub(GUARD)?;

        for (&index, &(minimum, maximum)) in &self.bases {
            let span = i128::from(maximum) - i128::from(minimum);
            if span < 0 || span > i128::from(memory_end.checked_sub(memory_start)?) {
                return None;
            }
            let base = i128::from(memory_start) - i128::from(minimum);
            let base = u64::try_from(base).ok()?;
            if request.guest_mode == GuestMode::X86 && base > u64::from(u32::MAX) {
                return None;
            }
            request.gpr[index] = base;
        }
        for &index in &self.zero {
            request.gpr[index] = 0;
        }
        Some(())
    }
}

fn trace_memory_constraints(
    instructions: &[Instruction],
    guest_mode: GuestMode,
) -> Option<TraceMemoryConstraints> {
    let mut constraints = TraceMemoryConstraints::default();
    let mut written = BTreeSet::new();
    let mut info_factory = InstructionInfoFactory::new();
    let preserve_frame_pointer = instructions
        .iter()
        .any(|inst| needs_frame_pointer_seed(inst.code()));

    for inst in instructions {
        if !matches!(
            filter::classify(inst),
            filter::FilterResult::Safe {
                memory: filter::MemoryAccess::None,
                ..
            }
        ) {
            if inst.segment_prefix() != Register::None || inst.is_ip_rel_memory_operand() {
                return None;
            }
            let encoded_base = inst.memory_base();
            let encoded_index = inst.memory_index();
            if guest_mode == GuestMode::X86_64
                && (!encoded_base.is_gpr64()
                    || (encoded_index != Register::None && !encoded_index.is_gpr64()))
            {
                return None;
            }
            let base = encoded_base.full_register();
            let index = encoded_index.full_register();
            let base_index = request_gpr_index(base)?;
            if base == Register::RSP
                || (preserve_frame_pointer && base == Register::RBP)
                || written.contains(&base_index)
            {
                return None;
            }

            if index != Register::None {
                if preserve_frame_pointer && index == Register::RBP {
                    return None;
                }
                let index_index = request_gpr_index(index)?;
                if index_index == base_index
                    || written.contains(&index_index)
                    || constraints.bases.contains_key(&index_index)
                {
                    return None;
                }
                constraints.zero.insert(index_index);
            }
            if constraints.zero.contains(&base_index) {
                return None;
            }

            let displacement = inst.memory_displacement64() as i64;
            let range = constraints
                .bases
                .entry(base_index)
                .or_insert((displacement, displacement));
            range.0 = range.0.min(displacement);
            range.1 = range.1.max(displacement);
        }

        let info = info_factory.info(inst);
        for used in info.used_registers() {
            if matches!(
                used.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            ) && let Some(index) = request_gpr_index(used.register().full_register())
            {
                written.insert(index);
            }
        }
    }
    Some(constraints)
}

fn build_case(
    rng: &mut impl Rng,
    instructions: Vec<Instruction>,
    encoded: &[u8],
    kind: CaseKind,
    options: BuildOptions,
) -> Option<GeneratedCase> {
    let mut request =
        build_request_for_mode(rng, encoded, options.memory_setup, options.guest_mode);
    request.gpr[4] = guest_rsp(options.guest_mode);
    if options.seed_frame_pointer {
        request.gpr[5] = guest_rsp(options.guest_mode) - 0x80;
    }
    seed_mmx_program_inputs(&mut request, &instructions);
    if kind == CaseKind::Single
        && instructions.len() == 1
        && matches!(
            instructions[0].code(),
            Code::Shld_rm16_r16_CL | Code::Shrd_rm16_r16_CL
        )
    {
        request.gpr[1] = (request.gpr[1] & !0xff) | 1;
    }
    refresh_stack_init(&mut request);
    annotate_code_layout(&mut request, &instructions)?;
    canonicalize_runtime_dependent_fsgsbase_inputs(&mut request, &instructions, rng);

    finalize_case_from_request(&mut request, instructions, encoded, kind)
}

fn finalize_case_from_request(
    request: &mut TestRequest,
    _instructions: Vec<Instruction>,
    encoded: &[u8],
    kind: CaseKind,
) -> Option<GeneratedCase> {
    if encoded.is_empty() || encoded.len() > MAX_CODE_LEN {
        return None;
    }

    let canonical_instructions = decode_program_for_mode(request.guest_mode, encoded)?;
    finalize_decoded_case_from_request(request, canonical_instructions, encoded, kind)
}

fn finalize_decoded_case_from_request(
    request: &mut TestRequest,
    canonical_instructions: Vec<Instruction>,
    encoded: &[u8],
    kind: CaseKind,
) -> Option<GeneratedCase> {
    request.code_bytes = [0; MAX_CODE_LEN];
    request.code_bytes[..encoded.len()].copy_from_slice(encoded);
    request.code_len = encoded.len() as u16;
    annotate_code_layout(request, &canonical_instructions)?;
    let prefix = canonical_instructions.get(..canonical_instructions.len().checked_sub(1)?)?;
    let wrapped_prefix =
        canonical_instructions.get(..canonical_instructions.len().saturating_sub(2))?;
    let undefined_flags_mask = match kind {
        CaseKind::Single | CaseKind::CoverageGuided if canonical_instructions.len() == 1 => {
            single_instruction_undefined_flags_mask(
                canonical_instructions.first()?,
                request.gpr[1],
            )?
        }
        CaseKind::Single | CaseKind::CoverageGuided => {
            analyze_program_flags(&canonical_instructions)?
        }
        CaseKind::ZeroCountMemory | CaseKind::ZeroCountFault | CaseKind::WrappedCountFault => {
            analyze_program_flags(prefix)?
        }
        CaseKind::WrappedCountMemory => analyze_program_flags(wrapped_prefix)?,
        CaseKind::ControlFlow => 0,
        CaseKind::TraceGuided => rflags_bits_to_mask(tracked_flag_bits()),
        _ => analyze_program_flags(&canonical_instructions)?,
    };
    let fault_undefined_flags_mask = match kind {
        // A mid-string fault does not commit the terminal op's flag effects,
        // so (like the other fault chains) mask them back to the retired prefix.
        CaseKind::FaultChain
        | CaseKind::ZeroCountFault
        | CaseKind::WrappedCountFault
        | CaseKind::StringRep => analyze_program_flags(prefix)?,
        CaseKind::ControlFlow => 0,
        CaseKind::TraceGuided => rflags_bits_to_mask(tracked_flag_bits()),
        _ => undefined_flags_mask,
    };

    Some(GeneratedCase {
        request: request.clone(),
        instructions: canonical_instructions,
        kind,
        undefined_flags_mask,
        fault_undefined_flags_mask,
    })
}

pub fn undefined_flag_masks_for_request(request: &TestRequest) -> (u64, u64) {
    let Some(instructions) = decode_program_for_mode(
        request.guest_mode,
        &request.code_bytes[..request.code_len as usize],
    ) else {
        return (0, 0);
    };
    let undefined = analyze_program_flags(&instructions).unwrap_or(0);
    let fault_undefined = instructions
        .get(..instructions.len().saturating_sub(1))
        .and_then(analyze_program_flags)
        .unwrap_or(undefined);
    (undefined, fault_undefined)
}

pub fn fault_undefined_flags_mask_for_request_rip(
    request: &TestRequest,
    fault_rip: u64,
) -> Option<u64> {
    let instructions = decode_program_for_mode(
        request.guest_mode,
        &request.code_bytes[..request.code_len as usize],
    )?;
    let prefix_len = instructions
        .iter()
        .position(|inst| inst.ip() <= fault_rip && fault_rip < inst.next_ip())
        .unwrap_or(instructions.len());
    analyze_program_flags(&instructions[..prefix_len])
}

fn annotate_code_layout(req: &mut TestRequest, instructions: &[Instruction]) -> Option<()> {
    req.guest_sigtrap_ends = [0; MAX_CODE_LEN];
    req.instruction_starts = [0; MAX_CODE_LEN];
    let encode_rip = guest_encode_rip(req.guest_mode);
    for inst in instructions {
        let start_off = inst.ip().checked_sub(encode_rip)? as usize;
        if start_off >= req.code_len as usize {
            return None;
        }
        req.instruction_starts[start_off] = 1;

        if !instruction_raises_sigtrap(inst) {
            continue;
        }
        let end_off = inst.next_ip().checked_sub(encode_rip)? as usize;
        if end_off == 0 || end_off > req.code_len as usize {
            return None;
        }
        req.guest_sigtrap_ends[end_off - 1] = 1;
    }
    Some(())
}

fn instruction_raises_sigtrap(inst: &Instruction) -> bool {
    matches!(inst.code(), Code::Int3)
}

fn analyze_program_flags(instructions: &[Instruction]) -> Option<u64> {
    let mut tainted: u32 = 0;

    for inst in instructions {
        let read = inst.rflags_read() & tracked_flag_bits();
        let writes_flags_to_memory =
            matches!(inst.code(), Code::Pushfw | Code::Pushfd | Code::Pushfq);
        if read & tainted != 0 || (writes_flags_to_memory && tainted != 0) {
            return None;
        }

        if has_runtime_dependent_flag_semantics(inst) {
            // A zero runtime count preserves incoming flags. A non-zero count
            // can make only the instruction's documented subset undefined.
            // Iced's static RFLAGS metadata cannot express "OF undefined when
            // the runtime count is greater than one", so model that explicitly
            // for CL-count shifts/rotates.
            tainted |= instruction_undefined_flags(inst) | runtime_dependent_undefined_flags(inst);
            continue;
        }

        let modified = inst.rflags_modified() & tracked_flag_bits();
        let undefined = instruction_undefined_flags(inst);
        tainted = (tainted & !modified) | undefined;
    }

    Some(rflags_bits_to_mask(tainted))
}

fn single_instruction_undefined_flags_mask(inst: &Instruction, init_rcx: u64) -> Option<u64> {
    if has_undefined_result(inst, init_rcx) {
        return None;
    }
    if preserves_flags_on_zero_count(inst, init_rcx) {
        return Some(0);
    }
    Some(rflags_bits_to_mask(instruction_undefined_flags(inst)))
}

fn instruction_undefined_flags(inst: &Instruction) -> u32 {
    let mut undefined = (inst.rflags_undefined() | selector_query_undefined_flags(inst.code()))
        & tracked_flag_bits();
    if matches!(
        inst.mnemonic(),
        Mnemonic::And | Mnemonic::Or | Mnemonic::Test | Mnemonic::Xor
    ) {
        undefined &= !RflagsBits::AF;
    }
    if matches!(inst.mnemonic(), Mnemonic::Div | Mnemonic::Idiv) {
        undefined |= tracked_flag_bits();
    }
    if inst.mnemonic() == Mnemonic::Imul && inst.op_count() >= 2 {
        undefined &= !RflagsBits::PF;
    }
    if matches!(
        inst.mnemonic(),
        Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar | Mnemonic::Shld | Mnemonic::Shrd
    ) {
        let count = literal_shift_count(inst);
        if count != Some(0) {
            undefined |= RflagsBits::AF;
        }
        if count.is_some_and(|count| count > 1) {
            undefined |= RflagsBits::OF;
        }
    }
    undefined
}

fn literal_shift_count(inst: &Instruction) -> Option<u8> {
    if has_variable_count_shift_rotate(inst)
        || !matches!(
            inst.mnemonic(),
            Mnemonic::Shl | Mnemonic::Shr | Mnemonic::Sar | Mnemonic::Shld | Mnemonic::Shrd
        )
    {
        return None;
    }

    let mask = if matches!(
        inst.code(),
        Code::Shl_rm64_1
            | Code::Shl_rm64_imm8
            | Code::Shr_rm64_1
            | Code::Shr_rm64_imm8
            | Code::Sar_rm64_1
            | Code::Sar_rm64_imm8
            | Code::Shld_rm64_r64_imm8
            | Code::Shrd_rm64_r64_imm8
    ) {
        0x3f
    } else {
        0x1f
    };
    Some(inst.immediate8() & mask)
}

fn selector_query_undefined_flags(code: Code) -> u32 {
    match code {
        Code::Lar_r16_rm16
        | Code::Lar_r32_r32m16
        | Code::Lar_r64_r64m16
        | Code::Lsl_r16_rm16
        | Code::Lsl_r32_r32m16
        | Code::Lsl_r64_r64m16 => tracked_flag_bits() & !RflagsBits::ZF,
        _ => 0,
    }
}

fn tracked_flag_bits() -> u32 {
    RflagsBits::CF
        | RflagsBits::PF
        | RflagsBits::AF
        | RflagsBits::ZF
        | RflagsBits::SF
        | RflagsBits::OF
}

fn rflags_bits_to_mask(bits: u32) -> u64 {
    let mut mask = 0u64;
    if bits & RflagsBits::CF != 0 {
        mask |= 1 << 0;
    }
    if bits & RflagsBits::PF != 0 {
        mask |= 1 << 2;
    }
    if bits & RflagsBits::AF != 0 {
        mask |= 1 << 4;
    }
    if bits & RflagsBits::ZF != 0 {
        mask |= 1 << 6;
    }
    if bits & RflagsBits::SF != 0 {
        mask |= 1 << 7;
    }
    if bits & RflagsBits::DF != 0 {
        mask |= 1 << 10;
    }
    if bits & RflagsBits::OF != 0 {
        mask |= 1 << 11;
    }
    if bits & RflagsBits::IF != 0 {
        mask |= 1 << 9;
    }
    if bits & RflagsBits::AC != 0 {
        mask |= 1 << 18;
    }
    mask
}

fn has_runtime_dependent_flag_semantics(inst: &Instruction) -> bool {
    let immediate_zero_count = matches!(
        inst.code(),
        Code::Rol_rm8_imm8
            | Code::Ror_rm8_imm8
            | Code::Rcl_rm8_imm8
            | Code::Rcr_rm8_imm8
            | Code::Shl_rm8_imm8
            | Code::Shr_rm8_imm8
            | Code::Sar_rm8_imm8
            | Code::Rol_rm16_imm8
            | Code::Rol_rm32_imm8
            | Code::Rol_rm64_imm8
            | Code::Ror_rm16_imm8
            | Code::Ror_rm32_imm8
            | Code::Ror_rm64_imm8
            | Code::Rcl_rm16_imm8
            | Code::Rcl_rm32_imm8
            | Code::Rcl_rm64_imm8
            | Code::Rcr_rm16_imm8
            | Code::Rcr_rm32_imm8
            | Code::Rcr_rm64_imm8
            | Code::Shl_rm16_imm8
            | Code::Shl_rm32_imm8
            | Code::Shl_rm64_imm8
            | Code::Shr_rm16_imm8
            | Code::Shr_rm32_imm8
            | Code::Shr_rm64_imm8
            | Code::Sar_rm16_imm8
            | Code::Sar_rm32_imm8
            | Code::Sar_rm64_imm8
            | Code::Shld_rm16_r16_imm8
            | Code::Shld_rm32_r32_imm8
            | Code::Shld_rm64_r64_imm8
            | Code::Shrd_rm16_r16_imm8
            | Code::Shrd_rm32_r32_imm8
            | Code::Shrd_rm64_r64_imm8
    ) && inst.immediate8() == 0;
    let conditional_string_compare = (inst.has_rep_prefix() || inst.has_repne_prefix())
        && matches!(
            inst.code(),
            Code::Cmpsb_m8_m8
                | Code::Cmpsw_m16_m16
                | Code::Cmpsd_m32_m32
                | Code::Cmpsq_m64_m64
                | Code::Scasb_AL_m8
                | Code::Scasw_AX_m16
                | Code::Scasd_EAX_m32
                | Code::Scasq_RAX_m64
        );
    has_variable_count_shift_rotate(inst) || immediate_zero_count || conditional_string_compare
}

fn runtime_dependent_undefined_flags(inst: &Instruction) -> u32 {
    if has_variable_count_shift_rotate(inst) {
        RflagsBits::OF & tracked_flag_bits()
    } else {
        0
    }
}

fn has_variable_count_shift_rotate(inst: &Instruction) -> bool {
    matches!(
        inst.code(),
        Code::Rol_rm8_CL
            | Code::Ror_rm8_CL
            | Code::Rcl_rm8_CL
            | Code::Rcr_rm8_CL
            | Code::Shl_rm8_CL
            | Code::Shr_rm8_CL
            | Code::Sar_rm8_CL
            | Code::Rol_rm16_CL
            | Code::Rol_rm32_CL
            | Code::Rol_rm64_CL
            | Code::Ror_rm16_CL
            | Code::Ror_rm32_CL
            | Code::Ror_rm64_CL
            | Code::Rcl_rm16_CL
            | Code::Rcl_rm32_CL
            | Code::Rcl_rm64_CL
            | Code::Rcr_rm16_CL
            | Code::Rcr_rm32_CL
            | Code::Rcr_rm64_CL
            | Code::Shl_rm16_CL
            | Code::Shl_rm32_CL
            | Code::Shl_rm64_CL
            | Code::Shr_rm16_CL
            | Code::Shr_rm32_CL
            | Code::Shr_rm64_CL
            | Code::Sar_rm16_CL
            | Code::Sar_rm32_CL
            | Code::Sar_rm64_CL
            | Code::Shld_rm16_r16_CL
            | Code::Shld_rm32_r32_CL
            | Code::Shld_rm64_r64_CL
            | Code::Shrd_rm16_r16_CL
            | Code::Shrd_rm32_r32_CL
            | Code::Shrd_rm64_r64_CL
    )
}

fn has_undefined_result(inst: &Instruction, init_rcx: u64) -> bool {
    match inst.code() {
        Code::Shld_rm16_r16_CL | Code::Shrd_rm16_r16_CL => {
            let cl = (init_rcx as u8) & 0x1f;
            cl >= 16
        }
        Code::Shld_rm16_r16_imm8 | Code::Shrd_rm16_r16_imm8 => (inst.immediate8() & 0x1f) >= 16,
        _ => false,
    }
}

fn has_runtime_dependent_value_result(inst: &Instruction) -> bool {
    matches!(
        inst.code(),
        Code::Bsf_r16_rm16
            | Code::Bsf_r32_rm32
            | Code::Bsf_r64_rm64
            | Code::Bsr_r16_rm16
            | Code::Bsr_r32_rm32
            | Code::Bsr_r64_rm64
    )
}

fn requires_unmodeled_trace_input(inst: &Instruction) -> bool {
    has_runtime_dependent_value_result(inst) || has_unmodeled_x87_precision(inst)
}

fn has_unmodeled_x87_precision(inst: &Instruction) -> bool {
    matches!(
        inst.mnemonic(),
        Mnemonic::Fadd
            | Mnemonic::Faddp
            | Mnemonic::Fiadd
            | Mnemonic::Fmul
            | Mnemonic::Fmulp
            | Mnemonic::Fimul
            | Mnemonic::Fsub
            | Mnemonic::Fsubp
            | Mnemonic::Fsubr
            | Mnemonic::Fsubrp
            | Mnemonic::Fisub
            | Mnemonic::Fisubr
            | Mnemonic::Fdiv
            | Mnemonic::Fdivp
            | Mnemonic::Fdivr
            | Mnemonic::Fdivrp
            | Mnemonic::Fidiv
            | Mnemonic::Fidivr
            | Mnemonic::Fsin
            | Mnemonic::Fcos
            | Mnemonic::Fsincos
            | Mnemonic::Fptan
            | Mnemonic::Fpatan
            | Mnemonic::Fyl2x
            | Mnemonic::Fyl2xp1
            | Mnemonic::F2xm1
            | Mnemonic::Fprem
            | Mnemonic::Fprem1
            | Mnemonic::Fscale
            | Mnemonic::Fxtract
    )
}

/// crosscheck uses this to override iced-x86's conservative flag metadata for
/// literal zero-count shift/rotate forms. This is correctness bookkeeping for
/// result comparison, not a codegen performance optimization.
fn preserves_flags_on_zero_count(inst: &Instruction, init_rcx: u64) -> bool {
    match inst.code() {
        Code::Rol_rm8_CL
        | Code::Ror_rm8_CL
        | Code::Rcl_rm8_CL
        | Code::Rcr_rm8_CL
        | Code::Shl_rm8_CL
        | Code::Shr_rm8_CL
        | Code::Sar_rm8_CL
        | Code::Rol_rm16_CL
        | Code::Rol_rm32_CL
        | Code::Rol_rm64_CL
        | Code::Ror_rm16_CL
        | Code::Ror_rm32_CL
        | Code::Ror_rm64_CL
        | Code::Rcl_rm16_CL
        | Code::Rcl_rm32_CL
        | Code::Rcl_rm64_CL
        | Code::Rcr_rm16_CL
        | Code::Rcr_rm32_CL
        | Code::Rcr_rm64_CL
        | Code::Shl_rm16_CL
        | Code::Shl_rm32_CL
        | Code::Shl_rm64_CL
        | Code::Shr_rm16_CL
        | Code::Shr_rm32_CL
        | Code::Shr_rm64_CL
        | Code::Sar_rm16_CL
        | Code::Sar_rm32_CL
        | Code::Sar_rm64_CL
        | Code::Shld_rm16_r16_CL
        | Code::Shld_rm32_r32_CL
        | Code::Shld_rm64_r64_CL
        | Code::Shrd_rm16_r16_CL
        | Code::Shrd_rm32_r32_CL
        | Code::Shrd_rm64_r64_CL => ((init_rcx as u8) & 0x3f) == 0,
        Code::Rol_rm8_imm8
        | Code::Ror_rm8_imm8
        | Code::Rcl_rm8_imm8
        | Code::Rcr_rm8_imm8
        | Code::Shl_rm8_imm8
        | Code::Shr_rm8_imm8
        | Code::Sar_rm8_imm8
        | Code::Rol_rm16_imm8
        | Code::Rol_rm32_imm8
        | Code::Rol_rm64_imm8
        | Code::Ror_rm16_imm8
        | Code::Ror_rm32_imm8
        | Code::Ror_rm64_imm8
        | Code::Rcl_rm16_imm8
        | Code::Rcl_rm32_imm8
        | Code::Rcl_rm64_imm8
        | Code::Rcr_rm16_imm8
        | Code::Rcr_rm32_imm8
        | Code::Rcr_rm64_imm8
        | Code::Shl_rm16_imm8
        | Code::Shl_rm32_imm8
        | Code::Shl_rm64_imm8
        | Code::Shr_rm16_imm8
        | Code::Shr_rm32_imm8
        | Code::Shr_rm64_imm8
        | Code::Sar_rm16_imm8
        | Code::Sar_rm32_imm8
        | Code::Sar_rm64_imm8
        | Code::Shld_rm16_r16_imm8
        | Code::Shld_rm32_r32_imm8
        | Code::Shld_rm64_r64_imm8
        | Code::Shrd_rm16_r16_imm8
        | Code::Shrd_rm32_r32_imm8
        | Code::Shrd_rm64_r64_imm8 => inst.immediate8() == 0,
        _ => false,
    }
}

fn build_request_for_mode(
    rng: &mut impl Rng,
    code_bytes: &[u8],
    memory_setup: MemorySetup,
    guest_mode: GuestMode,
) -> TestRequest {
    let mut req = TestRequest {
        guest_mode,
        ..TestRequest::default()
    };
    req.mxcsr = random_masked_mxcsr(rng);
    for xmm in &mut req.xmm {
        rng.fill(xmm);
    }
    for ymm_hi in &mut req.ymm_hi {
        rng.fill(ymm_hi);
    }
    for gpr in &mut req.gpr {
        *gpr = rng.random::<u64>();
    }
    if guest_mode == GuestMode::X86 {
        for gpr in &mut req.gpr[..8] {
            *gpr &= 0xffff_ffff;
        }
        for gpr in &mut req.gpr[8..] {
            *gpr = 0;
        }
        for xmm in &mut req.xmm[8..] {
            *xmm = [0; VECTOR_REG_SIZE];
        }
        for ymm_hi in &mut req.ymm_hi[8..] {
            *ymm_hi = [0; VECTOR_REG_SIZE];
        }
    }
    // Seed DF (bit 10) alongside the arithmetic flags. DF is architecturally
    // ignored by everything except string ops, so this is harmless for the
    // general path but turns every string template/case into a DF=1 probe —
    // the oracle diffs DF and the RSI/RDI direction delta either way. IF stays
    // excluded (pinned via the 0x202 base).
    let flag_bits = [0, 2, 4, 6, 7, 10, 11];
    let mut rflags: u64 = 0x202;
    for &bit in &flag_bits {
        if rng.random::<bool>() {
            rflags |= 1 << bit;
        }
    }
    req.rflags = rflags;
    let len = code_bytes.len().min(MAX_CODE_LEN);
    req.code_bytes[..len].copy_from_slice(&code_bytes[..len]);
    req.code_len = len as u16;
    match memory_setup {
        MemorySetup::None => {}
        MemorySetup::ReadWrite => {
            let total = MEM_PAGE_SIZE * 2;
            req.mem_base = guest_mem_base(guest_mode);
            req.mem_len = total as u32;
            req.mem_layout = MemoryLayout::ReadWrite;
            rng.fill(&mut req.mem_init[..total]);
        }
        MemorySetup::ReadWriteThenReadOnly => {
            let granule = fault_protect_granule();
            let total = granule * 2;
            req.mem_base = guest_mem_base(guest_mode);
            req.mem_len = total as u32;
            req.mem_layout = MemoryLayout::ReadWriteThenReadOnly;
            rng.fill(&mut req.mem_init[..total]);
        }
    }
    match memory_setup {
        MemorySetup::None => {}
        MemorySetup::ReadWrite => {
            req.gpr[6] = guest_mem_base(guest_mode);
            req.gpr[7] = guest_mem_base(guest_mode) + 0x80;
        }
        MemorySetup::ReadWriteThenReadOnly => {
            req.gpr[6] = guest_fault_base(guest_mode);
            req.gpr[7] = guest_mem_base(guest_mode);
        }
    }
    req
}

fn default_stack_image_for_mode(
    guest_mode: GuestMode,
    initial_rsp: u64,
    code_len: usize,
    initial_rflags: u64,
) -> [u8; STACK_WINDOW_SIZE] {
    let mut stack = [0u8; STACK_WINDOW_SIZE];
    let return_rip = guest_encode_rip(guest_mode) + code_len as u64;
    let pointer_bytes = guest_pointer_bytes(guest_mode);
    let return_bytes = match guest_mode {
        GuestMode::X86_64 => return_rip.to_le_bytes()[..8].to_vec(),
        GuestMode::X86 => (return_rip as u32).to_le_bytes().to_vec(),
    };
    for chunk in stack.chunks_exact_mut(pointer_bytes) {
        chunk.copy_from_slice(&return_bytes);
    }
    patch_entry_stack_words_for_mode(guest_mode, &mut stack, initial_rsp, initial_rflags);
    stack
}

fn patch_entry_stack_words_for_mode(
    guest_mode: GuestMode,
    stack: &mut [u8; STACK_WINDOW_SIZE],
    initial_rsp: u64,
    initial_rflags: u64,
) {
    let pointer_bytes = guest_pointer_bytes(guest_mode) as u64;
    let flags = match guest_mode {
        GuestMode::X86_64 => (initial_rflags | 0x100).to_le_bytes().to_vec(),
        GuestMode::X86 => ((initial_rflags as u32) | 0x100).to_le_bytes().to_vec(),
    };
    let rip = match guest_mode {
        GuestMode::X86_64 => guest_encode_rip(guest_mode).to_le_bytes().to_vec(),
        GuestMode::X86 => (guest_encode_rip(guest_mode) as u32).to_le_bytes().to_vec(),
    };
    let _ = write_stack_bytes_raw_for_mode(
        guest_mode,
        stack,
        initial_rsp.wrapping_sub(pointer_bytes * 2),
        &flags,
    );
    let _ = write_stack_bytes_raw_for_mode(
        guest_mode,
        stack,
        initial_rsp.wrapping_sub(pointer_bytes),
        &rip,
    );
}

fn stack_window_offset_for_mode(
    guest_mode: GuestMode,
    guest_addr: u64,
    len: usize,
) -> Option<usize> {
    let window_base =
        guest_stack_base(guest_mode) + TEST_STACK_SIZE as u64 - STACK_WINDOW_SIZE as u64;
    let window_end = guest_stack_base(guest_mode) + TEST_STACK_SIZE as u64;
    let end = guest_addr.checked_add(len as u64)?;
    if guest_addr < window_base || end > window_end {
        return None;
    }
    Some((guest_addr - window_base) as usize)
}

fn write_stack_bytes_raw_for_mode(
    guest_mode: GuestMode,
    stack: &mut [u8; STACK_WINDOW_SIZE],
    guest_addr: u64,
    bytes: &[u8],
) -> Option<()> {
    let offset = stack_window_offset_for_mode(guest_mode, guest_addr, bytes.len())?;
    stack[offset..offset + bytes.len()].copy_from_slice(bytes);
    Some(())
}

pub(super) fn refresh_stack_init(req: &mut TestRequest) {
    req.stack_init = default_stack_image_for_mode(
        req.guest_mode,
        req.gpr[4],
        req.code_len as usize,
        req.rflags,
    );
}

pub fn canonicalize_request_arch_state(req: &mut TestRequest) {
    req.rflags |= 0x2;
    req.fp_status &= !X87_STATUS_BUSY_BIT;
    req.x87_top &= 7;
    req.fp_status = (req.fp_status & 0xC7FF) | ((u16::from(req.x87_top)) << 11);
    if req.guest_mode == GuestMode::X86 {
        for gpr in &mut req.gpr[..8] {
            *gpr &= 0xffff_ffff;
        }
        for gpr in &mut req.gpr[8..] {
            *gpr = 0;
        }
        for xmm in &mut req.xmm[8..] {
            *xmm = [0; VECTOR_REG_SIZE];
        }
        for ymm_hi in &mut req.ymm_hi[8..] {
            *ymm_hi = [0; VECTOR_REG_SIZE];
        }
        req.rflags &= 0xffff_ffff;
        req.mem_base &= 0xffff_ffff;
        req.fs_base = 0;
        req.gs_base = 0;
    }
    patch_entry_stack_words_for_mode(req.guest_mode, &mut req.stack_init, req.gpr[4], req.rflags);
}

pub fn canonicalize_request_rflags(req: &mut TestRequest, rflags: u64) {
    req.rflags = rflags | 0x2;
    patch_entry_stack_words_for_mode(req.guest_mode, &mut req.stack_init, req.gpr[4], req.rflags);
}

pub(super) fn write_stack_bytes(
    req: &mut TestRequest,
    guest_addr: u64,
    bytes: &[u8],
) -> Option<()> {
    write_stack_bytes_raw_for_mode(req.guest_mode, &mut req.stack_init, guest_addr, bytes)
}

fn fault_protect_granule() -> usize {
    #[cfg(unix)]
    {
        let host = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if host > 0 {
            let granule = host as usize;
            if granule <= MAX_MEM_BYTES / 2 {
                return granule.max(MEM_PAGE_SIZE);
            }
        }
    }

    MEM_PAGE_SIZE
}

fn encode_instructions(instructions: &[Instruction]) -> Option<Vec<u8>> {
    encode_instructions_for_mode(GuestMode::X86_64, instructions)
}

fn encode_generated_instructions_for_mode(
    guest_mode: GuestMode,
    instructions: &[Instruction],
) -> Option<Vec<u8>> {
    let options = if instructions
        .iter()
        .any(|inst| inst.flow_control() != FlowControl::Next)
    {
        BlockEncoderOptions::DONT_FIX_BRANCHES
    } else {
        BlockEncoderOptions::NONE
    };
    encode_instructions_for_mode_with_options(guest_mode, instructions, options)
}

fn encode_instructions_for_mode(
    guest_mode: GuestMode,
    instructions: &[Instruction],
) -> Option<Vec<u8>> {
    encode_instructions_for_mode_with_options(guest_mode, instructions, BlockEncoderOptions::NONE)
}

fn encode_instructions_for_mode_with_options(
    guest_mode: GuestMode,
    instructions: &[Instruction],
    options: u32,
) -> Option<Vec<u8>> {
    let block = InstructionBlock::new(instructions, guest_encode_rip(guest_mode));
    iced_x86::BlockEncoder::encode(guest_encode_bits(guest_mode), block, options)
        .ok()
        .map(|r| r.code_buffer)
}

fn decode_program(bytes: &[u8]) -> Option<Vec<Instruction>> {
    decode_program_for_mode(GuestMode::X86_64, bytes)
}

fn decode_program_for_mode(guest_mode: GuestMode, bytes: &[u8]) -> Option<Vec<Instruction>> {
    let decoder_options = match guest_mode {
        GuestMode::X86_64 => DecoderOptions::AMD,
        GuestMode::X86 => DecoderOptions::NONE,
    };
    decode_program_for_mode_with_options(guest_mode, bytes, decoder_options)
}

fn decode_program_for_mode_with_options(
    guest_mode: GuestMode,
    bytes: &[u8],
    decoder_options: u32,
) -> Option<Vec<Instruction>> {
    let mut decoder = Decoder::with_ip(
        guest_encode_bits(guest_mode),
        bytes,
        guest_encode_rip(guest_mode),
        decoder_options,
    );
    let mut decoded = Vec::new();

    while decoder.position() < bytes.len() {
        let inst = decoder.decode();
        if inst.is_invalid() {
            return None;
        }
        let classification = filter::classify(&inst);
        if !classification.is_safe() {
            return None;
        }
        decoded.push(inst);
    }

    if decoded.is_empty() || decoder.position() != bytes.len() {
        return None;
    }

    Some(decoded)
}

fn random_chain_width(rng: &mut dyn RngCore) -> AtomicFocusWidth {
    // Weighted toward 64-bit so the existing chain density is preserved while
    // still emitting 8/16/32-bit chains that hit the sub-width flag paths.
    match rng.next_u32() % 8 {
        0 => AtomicFocusWidth::W8,
        1 => AtomicFocusWidth::W16,
        2 => AtomicFocusWidth::W32,
        _ => AtomicFocusWidth::W64,
    }
}

fn random_straight_line_inst_w(rng: &mut dyn RngCore, w: AtomicFocusWidth) -> Instruction {
    if (rng.next_u32() & 1) == 0 {
        random_flag_producer_w(rng, w)
    } else {
        random_flag_preserving_inst_w(rng, w)
    }
}

fn build_straight_line_case(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    let w = random_chain_width(rng);
    let mut instructions = Vec::with_capacity(target_len);
    for _ in 0..target_len {
        instructions.push(match w {
            AtomicFocusWidth::W64 => random_straight_line_inst(rng),
            w => random_straight_line_inst_w(rng, w),
        });
    }
    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::StraightLine,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

fn build_flag_chain_case(
    rng: &mut impl Rng,
    available_features: X86Features,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 2 {
        return None;
    }

    // Partial-register merge shape: a narrow sub-register write followed by a
    // wide read of the enclosing register, which forces cross86 to reconcile a
    // partial write (and any lazy flags) with the merged full register.
    if target_len >= 3 && (rng.next_u32() % 3) == 0 {
        if let Some(case) = build_partial_reg_merge_case(rng, available_features, target_len) {
            return Some(case);
        }
    }

    let w = random_chain_width(rng);
    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(match w {
        AtomicFocusWidth::W64 => random_flag_producer(rng),
        w => random_flag_producer_w(rng, w),
    });
    while instructions.len() + 1 < target_len {
        instructions.push(match w {
            AtomicFocusWidth::W64 => random_flag_preserving_inst(rng),
            w => random_flag_preserving_inst_w(rng, w),
        });
    }
    instructions.push(match w {
        AtomicFocusWidth::W64 => random_flag_consumer(rng, available_features),
        w => random_flag_consumer_w(rng, w, available_features),
    });

    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FlagChain,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

// Register lanes: index i gives the 64/32/16/8-low views of one architectural
// register, so a narrow write into lane[i].r8 merges into lane[i].r32/r64 that
// the final consumer reads.
const MERGE_LANE_R64: [Register; 8] = [
    Register::RAX,
    Register::RCX,
    Register::RDX,
    Register::RBX,
    Register::R8,
    Register::R9,
    Register::R10,
    Register::R11,
];
const MERGE_LANE_R32: [Register; 8] = [
    Register::EAX,
    Register::ECX,
    Register::EDX,
    Register::EBX,
    Register::R8D,
    Register::R9D,
    Register::R10D,
    Register::R11D,
];
const MERGE_LANE_R16: [Register; 8] = [
    Register::AX,
    Register::CX,
    Register::DX,
    Register::BX,
    Register::R8W,
    Register::R9W,
    Register::R10W,
    Register::R11W,
];
const MERGE_LANE_R8: [Register; 8] = [
    Register::AL,
    Register::CL,
    Register::DL,
    Register::BL,
    Register::R8L,
    Register::R9L,
    Register::R10L,
    Register::R11L,
];

pub(crate) fn build_partial_reg_merge_case(
    rng: &mut impl Rng,
    available_features: X86Features,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 3 {
        return None;
    }

    let li = rng.next_u32() as usize % MERGE_LANE_R64.len();
    let r64 = MERGE_LANE_R64[li];
    let r32 = MERGE_LANE_R32[li];
    // Distinct lane for the consumer's destination so it does not clobber the
    // merged register before reading it.
    let oi = (li + 1 + rng.next_u32() as usize % (MERGE_LANE_R64.len() - 1)) % MERGE_LANE_R64.len();
    let dst64 = MERGE_LANE_R64[oi];
    let dst32 = MERGE_LANE_R32[oi];

    // The merge can be an 8-bit write (into AL-style) or a 16-bit write (into
    // AX-style); the latter is the nastier partial merge into the 32/64-bit reg.
    let merge16 = (rng.next_u32() & 1) == 0;

    let mut instructions = Vec::with_capacity(target_len);

    // 1. A narrow flag producer so the lazy PF/AF/CF state is live going into
    //    the merge and can be consumed by a SETcc merge trigger or the wide
    //    consumer below.
    instructions.push(random_flag_producer_w(
        rng,
        if merge16 {
            AtomicFocusWidth::W16
        } else {
            AtomicFocusWidth::W8
        },
    ));

    // 2. The narrow sub-register write that triggers the merge.
    let merge_trigger = if merge16 {
        let r16 = MERGE_LANE_R16[li];
        match rng.next_u32() % 2 {
            0 => Instruction::with2(Code::Mov_r16_imm16, r16, rng.next_u32()),
            _ => Instruction::with2(Code::Add_rm16_r16, r16, pick_data16(rng)),
        }
    } else {
        let r8 = MERGE_LANE_R8[li];
        match rng.next_u32() % 3 {
            0 => Instruction::with2(Code::Mov_r8_imm8, r8, rng.next_u32()),
            // SETcc reads the producer's flags and writes the low byte: the
            // exact lazy-flag -> partial-write handoff this shape targets.
            1 => Instruction::with1(
                match rng.next_u32() % 4 {
                    0 => Code::Sete_rm8,
                    1 => Code::Setb_rm8,
                    2 => Code::Sets_rm8,
                    _ => Code::Setp_rm8,
                },
                r8,
            ),
            _ => Instruction::with2(Code::Add_rm8_r8, r8, pick_data8(rng)),
        }
    };
    instructions.push(merge_trigger.unwrap_or_default());

    // 3. Flag/value-preserving padding.
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst(rng));
    }

    // 4. A wide consumer that reads the merged full register (and, for the
    //    ADC/CMOV forms, the flags) — the value must reflect the merged byte.
    let read64 = (rng.next_u32() & 1) == 0;
    let consumer = match rng.next_u32() % 4 {
        0 => Instruction::with2(
            if read64 {
                Code::Mov_r64_rm64
            } else {
                Code::Mov_r32_rm32
            },
            if read64 { dst64 } else { dst32 },
            if read64 { r64 } else { r32 },
        ),
        1 => Instruction::with2(
            if read64 {
                Code::Adc_r64_rm64
            } else {
                Code::Adc_r32_rm32
            },
            if read64 { dst64 } else { dst32 },
            if read64 { r64 } else { r32 },
        ),
        2 => Instruction::with2(
            if read64 {
                Code::Cmove_r64_rm64
            } else {
                Code::Cmove_r32_rm32
            },
            if read64 { dst64 } else { dst32 },
            if read64 { r64 } else { r32 },
        ),
        _ => Instruction::with2(
            if read64 {
                Code::Xor_rm64_r64
            } else {
                Code::Xor_rm32_r32
            },
            if read64 { dst64 } else { dst32 },
            if read64 { r64 } else { r32 },
        ),
    };
    instructions.push(consumer.unwrap_or_default());
    let _ = available_features;

    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FlagChain,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

fn generate_case_x86(
    rng: &mut impl Rng,
    options: GenerateOptions,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    for _ in 0..64 {
        let target_len = rng.random_range(options.min_insts..=options.max_insts);
        let case = if target_len == 1 {
            match rng.random_range(0..4) {
                0 => build_system_flag_single_case_x86(rng)
                    .or_else(|| {
                        build_single_case_x86(rng, options.allow_memory, available_features)
                    })
                    .or_else(|| control_flow::generate_case(options.guest_mode, rng, target_len)),
                1 => control_flow::generate_case(options.guest_mode, rng, target_len)
                    .or_else(|| {
                        build_single_case_x86(rng, options.allow_memory, available_features)
                    })
                    .or_else(|| build_system_flag_single_case_x86(rng)),
                _ => build_single_case_x86(rng, options.allow_memory, available_features)
                    .or_else(|| build_system_flag_single_case_x86(rng))
                    .or_else(|| control_flow::generate_case(options.guest_mode, rng, target_len)),
            }
        } else {
            generate_program_case_x86(rng, options, available_features, target_len)
        };
        if case.is_some() {
            return case;
        }
    }

    None
}

fn generate_program_case_x86(
    rng: &mut impl Rng,
    options: GenerateOptions,
    available_features: X86Features,
    target_len: usize,
) -> Option<GeneratedCase> {
    let mut modes = vec![
        CaseKind::StraightLine,
        CaseKind::FlagChain,
        CaseKind::SystemFlagChain,
    ];
    if options.allow_memory {
        modes.push(CaseKind::MemoryChain);
        if target_len >= 3 {
            modes.push(CaseKind::ZeroCountMemory);
        }
        if target_len >= 4 {
            modes.push(CaseKind::WrappedCountMemory);
        }
    }
    if target_len >= 3 {
        modes.push(CaseKind::FocusedSequence);
        modes.push(CaseKind::FocusedSequence);
    }
    modes.push(CaseKind::ControlFlow);
    if target_len >= 5 {
        modes.push(CaseKind::MultiBlock);
        modes.push(CaseKind::MultiBlock);
    }
    if options.allow_faults {
        modes.push(CaseKind::FaultChain);
        if target_len >= 3 {
            modes.push(CaseKind::ZeroCountFault);
            modes.push(CaseKind::WrappedCountFault);
        }
    }

    match modes[rng.random_range(0..modes.len())] {
        CaseKind::StraightLine => build_straight_line_case_x86(rng, target_len),
        CaseKind::FlagChain => build_flag_chain_case_x86(rng, available_features, target_len),
        CaseKind::SystemFlagChain => build_system_flag_chain_case_x86(rng, target_len),
        CaseKind::MemoryChain => build_memory_chain_case_x86(rng, target_len),
        CaseKind::FaultChain => build_fault_chain_case_x86(rng, target_len),
        CaseKind::ZeroCountMemory => build_zero_count_memory_case_x86(rng, target_len),
        CaseKind::ZeroCountFault => build_zero_count_fault_case_x86(rng, target_len),
        CaseKind::WrappedCountMemory => build_wrapped_count_memory_case_x86(rng, target_len),
        CaseKind::WrappedCountFault => build_wrapped_count_fault_case_x86(rng, target_len),
        CaseKind::FocusedSequence => {
            build_focused_sequence_case(rng, options, available_features, target_len)
        }
        CaseKind::ControlFlow => control_flow::generate_case(options.guest_mode, rng, target_len),
        CaseKind::MultiBlock => {
            control_flow::generate_multiblock_case(options.guest_mode, rng, target_len)
        }
        _ => None,
    }
}

fn build_targeted_single_case_x86(
    rng: &mut impl Rng,
    allow_memory: bool,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    if rng.random::<u8>() % 3 != 0
        && let Some(case) =
            build_targeted_setup_hotspot_case(rng, GuestMode::X86, allow_memory, available_features)
    {
        return Some(case);
    }

    let mut candidates = Vec::with_capacity(72);
    let mem_base = valid_mem_base_reg(GuestMode::X86);
    let mem = MemoryOperand::with_base(mem_base);

    macro_rules! push_inst {
        ($expr:expr) => {
            if let Ok(inst) = $expr {
                candidates.push(inst);
            }
        };
    }

    push_inst!(Instruction::with2(
        Code::Rcl_rm8_1,
        pick_data8_x86(rng),
        1_i32
    ));
    push_inst!(Instruction::with2(
        Code::Rcl_rm8_imm8,
        pick_data8_x86(rng),
        random_imm8_i32(rng)
    ));
    push_inst!(Instruction::with2(
        Code::Rcl_rm8_CL,
        pick_data8_x86(rng),
        Register::CL
    ));
    push_inst!(Instruction::with2(
        Code::Rcl_rm16_1,
        pick_data16_x86(rng),
        1_i32
    ));
    push_inst!(Instruction::with2(
        Code::Rcl_rm16_imm8,
        pick_data16_x86(rng),
        random_imm8_i32(rng)
    ));
    push_inst!(Instruction::with2(
        Code::Rcl_rm16_CL,
        pick_data16_x86(rng),
        Register::CL
    ));
    push_inst!(Instruction::with2(
        Code::Rcl_rm32_1,
        pick_data32_x86(rng),
        1_i32
    ));
    push_inst!(Instruction::with2(
        Code::Rcl_rm32_imm8,
        pick_data32_x86(rng),
        random_imm8_i32(rng)
    ));
    push_inst!(Instruction::with2(
        Code::Rcl_rm32_CL,
        pick_data32_x86(rng),
        Register::CL
    ));
    push_inst!(Instruction::with2(
        Code::Rcr_rm8_1,
        pick_data8_x86(rng),
        1_i32
    ));
    push_inst!(Instruction::with2(
        Code::Rcr_rm8_imm8,
        pick_data8_x86(rng),
        random_imm8_i32(rng)
    ));
    push_inst!(Instruction::with2(
        Code::Rcr_rm8_CL,
        pick_data8_x86(rng),
        Register::CL
    ));
    push_inst!(Instruction::with2(
        Code::Rcr_rm16_1,
        pick_data16_x86(rng),
        1_i32
    ));
    push_inst!(Instruction::with2(
        Code::Rcr_rm16_imm8,
        pick_data16_x86(rng),
        random_imm8_i32(rng)
    ));
    push_inst!(Instruction::with2(
        Code::Rcr_rm16_CL,
        pick_data16_x86(rng),
        Register::CL
    ));
    push_inst!(Instruction::with2(
        Code::Rcr_rm32_1,
        pick_data32_x86(rng),
        1_i32
    ));
    push_inst!(Instruction::with2(
        Code::Rcr_rm32_imm8,
        pick_data32_x86(rng),
        random_imm8_i32(rng)
    ));
    push_inst!(Instruction::with2(
        Code::Rcr_rm32_CL,
        pick_data32_x86(rng),
        Register::CL
    ));
    push_inst!(Instruction::with3(
        Code::Shld_rm16_r16_imm8,
        pick_data16_x86(rng),
        pick_data16_x86(rng),
        random_shift_count(rng, 16)
    ));
    push_inst!(Instruction::with3(
        Code::Shld_rm16_r16_CL,
        pick_data16_x86(rng),
        pick_data16_x86(rng),
        Register::CL
    ));
    push_inst!(Instruction::with3(
        Code::Shld_rm32_r32_imm8,
        pick_data32_x86(rng),
        pick_data32_x86(rng),
        random_shift_count(rng, 32)
    ));
    push_inst!(Instruction::with3(
        Code::Shld_rm32_r32_CL,
        pick_data32_x86(rng),
        pick_data32_x86(rng),
        Register::CL
    ));
    push_inst!(Instruction::with3(
        Code::Shrd_rm16_r16_imm8,
        pick_data16_x86(rng),
        pick_data16_x86(rng),
        random_shift_count(rng, 16)
    ));
    push_inst!(Instruction::with3(
        Code::Shrd_rm16_r16_CL,
        pick_data16_x86(rng),
        pick_data16_x86(rng),
        Register::CL
    ));
    push_inst!(Instruction::with3(
        Code::Shrd_rm32_r32_imm8,
        pick_data32_x86(rng),
        pick_data32_x86(rng),
        random_shift_count(rng, 32)
    ));
    push_inst!(Instruction::with3(
        Code::Shrd_rm32_r32_CL,
        pick_data32_x86(rng),
        pick_data32_x86(rng),
        Register::CL
    ));
    push_inst!(Instruction::with2(
        Code::Cmpxchg_rm8_r8,
        pick_data8_x86(rng),
        pick_data8_x86(rng)
    ));
    push_inst!(Instruction::with2(
        Code::Cmpxchg_rm16_r16,
        pick_data16_x86(rng),
        pick_data16_x86(rng)
    ));
    push_inst!(Instruction::with2(
        Code::Cmpxchg_rm32_r32,
        pick_data32_x86(rng),
        pick_data32_x86(rng)
    ));
    for &code in LEGACY_SSE_BINARY_SINGLE_CODES {
        if let Some(inst) = build_legacy_sse_binary_inst(rng, code) {
            candidates.push(inst);
        }
    }
    for &code in LEGACY_SSE_COMPARE_SINGLE_CODES {
        if let Some(inst) = build_legacy_sse_compare_inst(rng, code) {
            candidates.push(inst);
        }
    }
    if available_features.contains(X86Features::AVX) {
        for &code in AVX_COMPARE_XMM_SINGLE_CODES {
            if let Some(inst) = build_avx128_blend_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx128_blend_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_COMPARE_YMM_SINGLE_CODES {
            if let Some(inst) = build_avx256_blend_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_blend_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX256_UNARY_SINGLE_CODES {
            if let Some(inst) = build_avx256_unary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_unary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX256_BINARY_SINGLE_CODES {
            if let Some(inst) = build_avx256_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_binary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX256_IMM8_SINGLE_CODES {
            if let Some(inst) = build_avx256_imm8_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_imm8_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX256_BLEND_SINGLE_CODES {
            if let Some(inst) = build_avx256_blend_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_blend_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_BLENDV_XMM_SINGLE_CODES {
            if let Some(inst) = build_avx128_blendv_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx128_blendv_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_BLENDV_YMM_SINGLE_CODES {
            if let Some(inst) = build_avx256_blendv_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_blendv_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_XMM_TEST_SINGLE_CODES {
            if let Some(inst) = build_legacy_sse_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_legacy_sse_binary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_YMM_TEST_SINGLE_CODES {
            if let Some(inst) = build_avx256_unary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_unary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_BINARY_SINGLE_CODES {
            if let Some(inst) = build_avx128_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx128_binary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_UNARY_SINGLE_CODES {
            if let Some(inst) = build_legacy_sse_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_legacy_sse_binary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_PMOV_SINGLE_CODES {
            if let Some(inst) = build_legacy_sse_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_legacy_sse_binary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_REG_IMM8_SINGLE_CODES {
            if let Some(inst) = build_avx128_reg_imm8_inst(rng, code) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_XMM_R32M16_IMM8_CODES {
            if let Some(inst) = build_avx_xmm_xmm_r32m16_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_XMM_R64M16_IMM8_CODES {
            if let Some(inst) = build_avx_xmm_xmm_r64m16_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R32_XMM_IMM8_CODES {
            if let Some(inst) = build_avx_r32_xmm_imm8_inst(rng, code) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R64_XMM_IMM8_CODES {
            if let Some(inst) = build_avx_r64_xmm_imm8_inst(rng, code) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R32M8_XMM_IMM8_CODES {
            if let Some(inst) = build_avx_r32m8_xmm_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R64M8_XMM_IMM8_CODES {
            if let Some(inst) = build_avx_r64m8_xmm_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R32M16_XMM_IMM8_CODES {
            if let Some(inst) = build_avx_r32m16_xmm_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R64M16_XMM_IMM8_CODES {
            if let Some(inst) = build_avx_r64m16_xmm_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_RM32_XMM_IMM8_CODES {
            if let Some(inst) = build_avx_rm32_xmm_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R64M32_XMM_IMM8_CODES {
            if let Some(inst) = build_avx_r64m32_xmm_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_XMM_R32M8_IMM8_CODES {
            if let Some(inst) = build_avx_xmm_xmm_r32m8_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_XMM_R64M8_IMM8_CODES {
            if let Some(inst) = build_avx_xmm_xmm_r64m8_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_XMM_XMMM32_IMM8_CODES {
            if let Some(inst) = build_avx_xmm_xmm_xmmm32_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_XMM_RM32_IMM8_CODES {
            if let Some(inst) = build_avx_xmm_xmm_rm32_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_XMM_RM64_IMM8_CODES {
            if let Some(inst) = build_avx_xmm_xmm_rm64_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_YMM_YMM_XMMM128_IMM8_CODES {
            if let Some(inst) = build_avx_ymm_ymm_xmmm128_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_XMMM128_YMM_IMM8_CODES {
            if let Some(inst) = build_avx_xmmm128_ymm_imm8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R32_FROM_XMM_SINGLE_CODES {
            if let Some(inst) = build_avx_r32_xmm_inst(rng, code) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R64_FROM_XMM_SINGLE_CODES {
            if let Some(inst) = build_avx_r64_xmm_inst(rng, code) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_XMM_IMM8_SINGLE_CODES {
            if let Some(inst) = build_avx128_blend_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx128_blend_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_YMM_BINARY_SINGLE_CODES {
            if let Some(inst) = build_avx256_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_binary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_YMM_UNARY_SINGLE_CODES {
            if let Some(inst) = build_avx256_unary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_unary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_YMM_PMOV_SINGLE_CODES {
            if let Some(inst) = build_avx_ymm_xmm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_ymm_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_YMM_XMM_BINARY_SINGLE_CODES {
            if let Some(inst) = build_avx256_xmm_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_xmm_binary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_YMM_REG_IMM8_SINGLE_CODES {
            if let Some(inst) = build_avx256_imm8_inst(rng, code) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R32_FROM_YMM_SINGLE_CODES {
            if let Some(inst) = build_avx_r32_ymm_inst(rng, code) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_R64_FROM_YMM_SINGLE_CODES {
            if let Some(inst) = build_avx_r64_ymm_inst(rng, code) {
                candidates.push(inst);
            }
        }
        for &code in AVX_XMM_FROM_YMM_UNARY_SINGLE_CODES {
            if let Some(inst) = build_avx_xmm_ymm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_xmm_mem256_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_INT_YMM_IMM8_SINGLE_CODES {
            if let Some(inst) = build_avx256_blend_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_blend_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMM_RM32_CODES {
            if let Some(inst) = build_avx_xmm_r32_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_xmm_m32_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMM_M32_ONLY_CODES {
            if let Some(inst) = build_avx_xmm_m32_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMM_XMM_CODES {
            if let Some(inst) = build_avx_xmm_xmm_inst(rng, code) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMM_XMM_CODES {
            if let Some(inst) = build_avx_ymm_xmm_inst(rng, code) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMM_RM64_CODES {
            if let Some(inst) = build_avx_xmm_r64_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_xmm_m64_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMM_XMMM8_CODES {
            if let Some(inst) = build_avx_xmm_xmm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_xmm_m8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMM_XMMM8_CODES {
            if let Some(inst) = build_avx_ymm_xmm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_ymm_m8_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMM_XMMM16_CODES {
            if let Some(inst) = build_avx_xmm_xmm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_xmm_m16_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMM_XMMM16_CODES {
            if let Some(inst) = build_avx_ymm_xmm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_ymm_m16_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMM_XMMM32_CODES {
            if let Some(inst) = build_avx_xmm_xmm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_xmm_m32_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMM_XMMM32_CODES {
            if let Some(inst) = build_avx_ymm_xmm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_ymm_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMM_XMMM64_CODES {
            if let Some(inst) = build_legacy_sse_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_xmm_m64_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMM_XMMM64_CODES {
            if let Some(inst) = build_avx_ymm_xmm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_ymm_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMM_XMMM128_CODES {
            if let Some(inst) = build_legacy_sse_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_legacy_sse_binary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMM_YMMM256_CODES {
            if let Some(inst) = build_avx256_unary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx256_unary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_RM32_XMM_CODES {
            if let Some(inst) = build_avx_r32_xmm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_m32_xmm_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_RM64_XMM_CODES {
            if let Some(inst) = build_avx_r64_xmm_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_m64_xmm_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMMM64_XMM_CODES {
            if let Some(inst) = build_legacy_sse_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_m64_xmm_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMMM128_XMM_CODES {
            if let Some(inst) = build_legacy_sse_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_m128_xmm_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMMM256_YMM_CODES {
            if let Some(inst) = build_avx256_unary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_avx_m256_ymm_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_M128_XMM_CODES {
            if let Some(inst) = build_avx_m128_xmm_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_M256_YMM_CODES {
            if let Some(inst) = build_avx_m256_ymm_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_XMM_M128_CODES {
            if let Some(inst) = build_avx_xmm_m128_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMM_M256_CODES {
            if let Some(inst) = build_avx_ymm_m256_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMM_M32_ONLY_CODES {
            if let Some(inst) = build_avx_ymm_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMM_M64_ONLY_CODES {
            if let Some(inst) = build_avx_ymm_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MOVE_YMM_M128_ONLY_CODES {
            if let Some(inst) = build_avx_ymm_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AVX_MXCSR_SINGLE_CODES {
            candidates.push(mxcsr_m32(rng, code));
        }
    }
    if available_features.contains(X86Features::AES) {
        for &code in AESNI_SINGLE_CODES {
            if let Some(inst) = build_legacy_sse_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_legacy_sse_binary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in AESNI_IMM8_SINGLE_CODES {
            if let Some(inst) = build_aeskeygenassist_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_aeskeygenassist_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
    }
    if available_features.contains(X86Features::SHA) {
        for &code in SHA_BINARY_SINGLE_CODES {
            if let Some(inst) = build_legacy_sse_binary_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_legacy_sse_binary_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
        for &code in SHA_IMM8_SINGLE_CODES {
            if let Some(inst) = build_sha1rnds4_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_sha1rnds4_noncanonical_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_sha1rnds4_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
            if let Some(inst) = build_sha1rnds4_mem_noncanonical_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
    }
    if available_features.contains(X86Features::PCLMULQDQ) {
        for &code in PCLMUL_SINGLE_CODES {
            if let Some(inst) = build_pclmulqdq_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_pclmulqdq_noncanonical_inst(rng, code) {
                candidates.push(inst);
            }
            if let Some(inst) = build_pclmulqdq_mem_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
            if let Some(inst) = build_pclmulqdq_mem_noncanonical_inst(rng, code, mem_base) {
                candidates.push(inst);
            }
        }
    }
    push_inst!(Instruction::with2(
        Code::Enterw_imm16_imm8,
        (rng.random::<u32>() % 64) as i32,
        (rng.random::<u32>() % 4) as i32
    ));
    candidates.push(Instruction::with(Code::Leavew));
    push_inst!(Instruction::with2(
        Code::Mov_AL_moffs8,
        Register::AL,
        abs_mem_for_mode(rng, GuestMode::X86, 1)
    ));
    push_inst!(Instruction::with2(
        Code::Mov_AX_moffs16,
        Register::AX,
        abs_mem_for_mode(rng, GuestMode::X86, 2)
    ));
    push_inst!(Instruction::with2(
        Code::Mov_EAX_moffs32,
        Register::EAX,
        abs_mem_for_mode(rng, GuestMode::X86, 4)
    ));
    push_inst!(Instruction::with2(
        Code::Mov_moffs8_AL,
        abs_mem_for_mode(rng, GuestMode::X86, 1),
        Register::AL
    ));
    push_inst!(Instruction::with2(
        Code::Mov_moffs16_AX,
        abs_mem_for_mode(rng, GuestMode::X86, 2),
        Register::AX
    ));
    push_inst!(Instruction::with2(
        Code::Mov_moffs32_EAX,
        abs_mem_for_mode(rng, GuestMode::X86, 4),
        Register::EAX
    ));
    push_inst!(Instruction::with1(
        Code::Xlat_m8,
        MemoryOperand::with_base_index(Register::EBX, Register::AL)
    ));
    push_inst!(Instruction::with1(
        Code::Ldmxcsr_m32,
        MemoryOperand::with_base_displ(mem_base, 4)
    ));
    push_inst!(Instruction::with1(
        Code::Stmxcsr_m32,
        MemoryOperand::with_base_displ(mem_base, 4)
    ));
    push_inst!(Instruction::with1(
        Code::Fldcw_m2byte,
        MemoryOperand::with_base_displ(mem_base, 2)
    ));
    push_inst!(Instruction::with1(
        Code::Fnstcw_m2byte,
        MemoryOperand::with_base_displ(mem_base, 2)
    ));
    push_inst!(Instruction::with1(
        Code::Fstcw_m2byte,
        MemoryOperand::with_base_displ(mem_base, 2)
    ));
    push_inst!(Instruction::with1(
        Code::Fnstsw_m2byte,
        MemoryOperand::with_base_displ(mem_base, 6)
    ));
    push_inst!(Instruction::with1(
        Code::Fstsw_m2byte,
        MemoryOperand::with_base_displ(mem_base, 6)
    ));
    push_inst!(Instruction::with1(Code::Fnstsw_AX, Register::AX));
    push_inst!(Instruction::with1(Code::Fstsw_AX, Register::AX));
    candidates.push(Instruction::with(Code::Fnclex));
    candidates.push(Instruction::with(Code::Fclex));
    candidates.push(Instruction::with(Code::Fninit));
    candidates.push(Instruction::with(Code::Finit));
    candidates.push(Instruction::with(Code::Fnop));
    push_inst!(Instruction::with2(
        Code::Movnti_m32_r32,
        MemoryOperand::with_base_displ(mem_base, 4),
        Register::EAX
    ));
    if available_features.contains(X86Features::MOVBE) {
        push_inst!(Instruction::with2(
            Code::Movbe_r16_m16,
            Register::AX,
            MemoryOperand::with_base_displ(mem_base, 2)
        ));
        push_inst!(Instruction::with2(
            Code::Movbe_r32_m32,
            Register::EAX,
            MemoryOperand::with_base_displ(mem_base, 4)
        ));
        push_inst!(Instruction::with2(
            Code::Movbe_m16_r16,
            MemoryOperand::with_base_displ(mem_base, 0x10),
            Register::CX
        ));
        push_inst!(Instruction::with2(
            Code::Movbe_m32_r32,
            MemoryOperand::with_base_displ(mem_base, 0x14),
            Register::ECX
        ));
    }
    push_inst!(Instruction::with1(Code::Clflush_m8, mem));
    if available_features.contains(X86Features::CLFLUSHOPT) {
        push_inst!(Instruction::with1(Code::Clflushopt_m8, mem));
    }
    if available_features.contains(X86Features::CLWB) {
        push_inst!(Instruction::with1(Code::Clwb_m8, mem));
    }
    if available_features.contains(X86Features::BMI1) {
        push_inst!(Instruction::with3(
            Code::VEX_Andn_r32_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
        push_inst!(Instruction::with2(
            Code::VEX_Blsi_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
        push_inst!(Instruction::with2(
            Code::VEX_Blsmsk_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
        push_inst!(Instruction::with2(
            Code::VEX_Blsr_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
        push_inst!(Instruction::with3(
            Code::VEX_Bextr_r32_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
    }
    if available_features.contains(X86Features::BMI2) {
        push_inst!(Instruction::with3(
            Code::VEX_Pext_r32_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
        push_inst!(Instruction::with3(
            Code::VEX_Pdep_r32_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
        push_inst!(Instruction::with3(
            Code::VEX_Mulx_r32_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
        push_inst!(Instruction::with3(
            Code::VEX_Bzhi_r32_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
        push_inst!(Instruction::with3(
            Code::VEX_Shlx_r32_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
        push_inst!(Instruction::with3(
            Code::VEX_Rorx_r32_rm32_imm8,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            0xE0i32
        ));
        push_inst!(Instruction::with3(
            Code::VEX_Rorx_r32_rm32_imm8,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            0xE1i32
        ));
        push_inst!(Instruction::with3(
            Code::VEX_Rorx_r64_rm64_imm8,
            pick64(rng),
            pick64(rng),
            64i32
        ));
        push_inst!(Instruction::with3(
            Code::VEX_Sarx_r32_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
        push_inst!(Instruction::with3(
            Code::VEX_Shrx_r32_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            pick_data32_x86(rng)
        ));
    }

    candidates.retain(|inst| code_is_available_in_guest_mode(inst.code(), GuestMode::X86));

    for _ in 0..64 {
        let inst = *candidates.get(rng.random_range(0..candidates.len()))?;
        let Some(case) = build_single_case_from_inst(rng, GuestMode::X86, inst, allow_memory)
        else {
            continue;
        };
        return Some(case);
    }

    None
}

fn build_single_case_x86(
    rng: &mut impl Rng,
    allow_memory: bool,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    if rng.random::<bool>() {
        if let Some(case) = build_targeted_single_case_x86(rng, allow_memory, available_features) {
            return Some(case);
        }
    }

    let inst = match rng.random_range(0..if allow_memory { 4 } else { 3 }) {
        0 => random_flag_producer_x86(rng),
        1 => random_flag_preserving_inst_x86(rng),
        2 => random_flag_consumer_x86(rng, available_features),
        _ => random_valid_memory_inst_x86(rng),
    };

    build_single_case_from_inst(rng, GuestMode::X86, inst, allow_memory)
}

fn build_single_case_x64(
    rng: &mut impl Rng,
    allow_memory: bool,
    available_features: X86Features,
) -> Option<GeneratedCase> {
    if rng.random::<bool>() {
        if let Some(case) = build_targeted_single_case(rng, allow_memory, available_features) {
            return Some(case);
        }
    }

    let inst = match rng.random_range(0..if allow_memory { 4 } else { 3 }) {
        0 => random_flag_producer(rng),
        1 => random_flag_preserving_inst(rng),
        2 => random_flag_consumer(rng, available_features),
        _ => random_valid_memory_inst(rng),
    };

    build_single_case_from_inst(rng, GuestMode::X86_64, inst, allow_memory)
}

fn build_straight_line_case_x86(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    let mut instructions = Vec::with_capacity(target_len);
    for _ in 0..target_len {
        instructions.push(random_straight_line_inst_x86(rng));
    }
    let encoded = encode_instructions_for_mode(GuestMode::X86, &instructions)?;
    let decoded = decode_program_for_mode(GuestMode::X86, &encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::StraightLine,
        BuildOptions {
            guest_mode: GuestMode::X86,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

fn build_flag_chain_case_x86(
    rng: &mut impl Rng,
    available_features: X86Features,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 2 {
        return None;
    }

    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(random_flag_producer_x86(rng));
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst_x86(rng));
    }
    instructions.push(random_flag_consumer_x86(rng, available_features));

    let encoded = encode_instructions_for_mode(GuestMode::X86, &instructions)?;
    let decoded = decode_program_for_mode(GuestMode::X86, &encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FlagChain,
        BuildOptions {
            guest_mode: GuestMode::X86,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

fn build_memory_chain_case_x86(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 2 {
        return None;
    }

    let base =
        guest_mem_base(GuestMode::X86) + (rng.random_range(0..(MEM_PAGE_SIZE / 4)) as u64) * 4;
    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(load_guest_addr(
        GuestMode::X86,
        valid_mem_base_reg(GuestMode::X86),
        base,
    )?);
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst_x86(rng));
    }
    instructions.push(random_valid_memory_inst_x86(rng));

    let encoded = encode_instructions_for_mode(GuestMode::X86, &instructions)?;
    let decoded = decode_program_for_mode(GuestMode::X86, &encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::MemoryChain,
        BuildOptions {
            guest_mode: GuestMode::X86,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )
}

fn build_fault_chain_case_x86(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 2 {
        return None;
    }

    if target_len >= 4 {
        return match rng.random::<u32>() % 3 {
            0 => build_memory_read_fault_chain_case_x86(rng, target_len),
            1 => build_memory_write_fault_chain_case_x86(rng, target_len),
            _ => build_divide_fault_chain_case_x86(rng, target_len),
        };
    }

    build_divide_fault_chain_case_x86(rng, target_len)
}

fn build_memory_read_fault_chain_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 4 {
        return None;
    }

    let valid_addr =
        guest_mem_base(GuestMode::X86) + (rng.random_range(0..(MEM_PAGE_SIZE / 4)) as u64) * 4;
    let fault_addr = guest_fault_base(GuestMode::X86) + (rng.random_range(0..128) as u64) * 4;
    let mut instructions = Vec::with_capacity(target_len);

    instructions.push(load_guest_addr(
        GuestMode::X86,
        valid_mem_base_reg(GuestMode::X86),
        valid_addr,
    )?);
    instructions.push(random_committing_valid_memory_inst_x86(rng));
    while instructions.len() + 2 < target_len {
        instructions.push(random_fault_prefix_inst_x86(rng));
    }
    instructions.push(load_guest_addr(
        GuestMode::X86,
        fault_mem_base_reg(GuestMode::X86),
        fault_addr,
    )?);
    instructions.push(random_faulting_memory_inst_x86(rng));

    let encoded = encode_instructions_for_mode(GuestMode::X86, &instructions)?;
    let decoded = decode_program_for_mode(GuestMode::X86, &encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FaultChain,
        BuildOptions {
            guest_mode: GuestMode::X86,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )
}

fn build_memory_write_fault_chain_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 4 {
        return None;
    }

    let granule = fault_protect_granule();
    let valid_addr =
        guest_mem_base(GuestMode::X86) + (rng.random_range(0..(granule / 4)) as u64) * 4;
    let fault_addr = guest_mem_base(GuestMode::X86)
        + granule as u64
        + (rng.random_range(0..(granule / 4)) as u64) * 4;
    let mut instructions = Vec::with_capacity(target_len);

    instructions.push(load_guest_addr(
        GuestMode::X86,
        valid_mem_base_reg(GuestMode::X86),
        valid_addr,
    )?);
    instructions.push(random_committing_valid_memory_inst_x86(rng));
    while instructions.len() + 2 < target_len {
        instructions.push(random_fault_prefix_inst_x86(rng));
    }
    instructions.push(load_guest_addr(
        GuestMode::X86,
        fault_mem_base_reg(GuestMode::X86),
        fault_addr,
    )?);
    instructions.push(random_faulting_write_memory_inst_x86(rng));

    let encoded = encode_instructions_for_mode(GuestMode::X86, &instructions)?;
    let decoded = decode_program_for_mode(GuestMode::X86, &encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FaultChain,
        BuildOptions {
            guest_mode: GuestMode::X86,
            memory_setup: MemorySetup::ReadWriteThenReadOnly,
            seed_frame_pointer: false,
        },
    )
}

fn build_divide_fault_chain_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 2 {
        return None;
    }

    let divisor = pick_divisor32_x86(rng);
    let mut instructions = Vec::with_capacity(target_len);
    while instructions.len() + 2 < target_len {
        instructions.push(random_flag_preserving_inst_x86(rng));
    }
    instructions.push(Instruction::with2(Code::Mov_r32_imm32, divisor, 0u32).ok()?);
    instructions.push(if (rng.random::<u32>() & 1) == 0 {
        Instruction::with1(Code::Div_rm32, divisor).ok()?
    } else {
        Instruction::with1(Code::Idiv_rm32, divisor).ok()?
    });

    let encoded = encode_instructions_for_mode(GuestMode::X86, &instructions)?;
    let decoded = decode_program_for_mode(GuestMode::X86, &encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FaultChain,
        BuildOptions {
            guest_mode: GuestMode::X86,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

fn build_system_flag_single_case(rng: &mut impl Rng) -> Option<GeneratedCase> {
    match rng.random_range(0..8) {
        0 => build_system_flag_stdcld_single_case(rng, true),
        1 => build_system_flag_stdcld_single_case(rng, false),
        2 => build_system_flag_pushf_single_case(rng, true),
        3 => build_system_flag_pushf_single_case(rng, false),
        4 => build_system_flag_popf_single_case(rng, true),
        5 => build_system_flag_popf_single_case(rng, false),
        6 => build_system_flag_lahf_single_case(rng),
        _ => build_system_flag_sahf_single_case(rng),
    }
}

fn build_system_flag_chain_case(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 2 {
        return None;
    }

    match rng.random_range(0..4) {
        0 => build_system_flag_df_snapshot_case(rng, target_len),
        1 => build_system_flag_popf_roundtrip_case(rng, target_len),
        2 => build_system_flag_sahf_lahf_case(rng, target_len),
        _ => build_system_flag_lahf_consumer_case(rng, target_len),
    }
}

fn build_system_flag_stdcld_single_case(rng: &mut impl Rng, set_df: bool) -> Option<GeneratedCase> {
    let inst = if set_df {
        Instruction::with(Code::Std)
    } else {
        Instruction::with(Code::Cld)
    };
    let mut case = build_system_flag_case(rng, vec![inst], CaseKind::Single)?;
    let df_bit = 1u64 << 10;
    if set_df {
        case.request.rflags &= !df_bit;
    } else {
        case.request.rflags |= df_bit;
    }
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn build_system_flag_pushf_single_case(rng: &mut impl Rng, wide: bool) -> Option<GeneratedCase> {
    let inst = if wide {
        Instruction::with(Code::Pushfq)
    } else {
        Instruction::with(Code::Pushfw)
    };
    let mut case = build_system_flag_case(rng, vec![inst], CaseKind::Single)?;
    case.request.rflags = seeded_system_request_rflags(rng, case.request.rflags, wide);
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn build_system_flag_popf_single_case(rng: &mut impl Rng, wide: bool) -> Option<GeneratedCase> {
    let inst = if wide {
        Instruction::with(Code::Popfq)
    } else {
        Instruction::with(Code::Popfw)
    };
    let mut case = build_system_flag_case(rng, vec![inst], CaseKind::Single)?;
    let image = if wide {
        random_popfq_image(rng).to_le_bytes().to_vec()
    } else {
        random_popfw_image(rng).to_le_bytes().to_vec()
    };
    let rsp = case.request.gpr[4];
    write_stack_bytes(&mut case.request, rsp, &image)?;
    Some(case)
}

fn build_system_flag_lahf_single_case(rng: &mut impl Rng) -> Option<GeneratedCase> {
    let mut case =
        build_system_flag_case(rng, vec![Instruction::with(Code::Lahf)], CaseKind::Single)?;
    case.request.rflags = seeded_lahf_request_rflags(rng, case.request.rflags);
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn build_system_flag_sahf_single_case(rng: &mut impl Rng) -> Option<GeneratedCase> {
    let mut case =
        build_system_flag_case(rng, vec![Instruction::with(Code::Sahf)], CaseKind::Single)?;
    case.request.gpr[0] = (case.request.gpr[0] & !0xff00) | ((random_sahf_byte(rng) as u64) << 8);
    Some(case)
}

fn build_system_flag_df_snapshot_case(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let mut instructions = Vec::with_capacity(target_len);
    let set_df = (rng.random::<u32>() & 1) == 0;
    instructions.push(if set_df {
        Instruction::with(Code::Std)
    } else {
        Instruction::with(Code::Cld)
    });
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst(rng));
    }
    instructions.push(if (rng.random::<u32>() & 1) == 0 {
        Instruction::with(Code::Pushfq)
    } else {
        Instruction::with(Code::Pushfw)
    });
    let mut case = build_system_flag_case(rng, instructions, CaseKind::SystemFlagChain)?;
    let df_bit = 1u64 << 10;
    if set_df {
        case.request.rflags &= !df_bit;
    } else {
        case.request.rflags |= df_bit;
    }
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn build_system_flag_popf_roundtrip_case(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let wide = (rng.random::<u32>() & 1) == 0;
    let pop = if wide {
        Instruction::with(Code::Popfq)
    } else {
        Instruction::with(Code::Popfw)
    };
    let push = if wide {
        Instruction::with(Code::Pushfq)
    } else {
        Instruction::with(Code::Pushfw)
    };
    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(pop);
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst(rng));
    }
    instructions.push(push);
    let mut case = build_system_flag_case(rng, instructions, CaseKind::SystemFlagChain)?;
    let image = if wide {
        random_popfq_image(rng).to_le_bytes().to_vec()
    } else {
        random_popfw_image(rng).to_le_bytes().to_vec()
    };
    let rsp = case.request.gpr[4];
    write_stack_bytes(&mut case.request, rsp, &image)?;
    Some(case)
}

fn build_system_flag_sahf_lahf_case(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(Instruction::with(Code::Sahf));
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst(rng));
    }
    instructions.push(Instruction::with(Code::Lahf));
    let mut case = build_system_flag_case(rng, instructions, CaseKind::SystemFlagChain)?;
    case.request.gpr[0] = (case.request.gpr[0] & !0xff00) | ((random_sahf_byte(rng) as u64) << 8);
    Some(case)
}

fn build_system_flag_lahf_consumer_case(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(random_flag_producer(rng));
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst(rng));
    }
    instructions.push(Instruction::with(Code::Lahf));
    build_system_flag_case(rng, instructions, CaseKind::SystemFlagChain)
}

fn build_system_flag_case(
    rng: &mut impl Rng,
    instructions: Vec<Instruction>,
    kind: CaseKind,
) -> Option<GeneratedCase> {
    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        kind,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

fn build_system_flag_single_case_x86(rng: &mut impl Rng) -> Option<GeneratedCase> {
    match rng.random_range(0..8) {
        0 => build_system_flag_stdcld_single_case_x86(rng, true),
        1 => build_system_flag_stdcld_single_case_x86(rng, false),
        2 => build_system_flag_pushf_single_case_x86(rng, true),
        3 => build_system_flag_pushf_single_case_x86(rng, false),
        4 => build_system_flag_popf_single_case_x86(rng, true),
        5 => build_system_flag_popf_single_case_x86(rng, false),
        6 => build_system_flag_lahf_single_case_x86(rng),
        _ => build_system_flag_sahf_single_case_x86(rng),
    }
}

fn build_system_flag_chain_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 2 {
        return None;
    }

    match rng.random_range(0..4) {
        0 => build_system_flag_df_snapshot_case_x86(rng, target_len),
        1 => build_system_flag_popf_roundtrip_case_x86(rng, target_len),
        2 => build_system_flag_sahf_lahf_case_x86(rng, target_len),
        _ => build_system_flag_lahf_consumer_case_x86(rng, target_len),
    }
}

fn build_system_flag_stdcld_single_case_x86(
    rng: &mut impl Rng,
    set_df: bool,
) -> Option<GeneratedCase> {
    let inst = if set_df {
        Instruction::with(Code::Std)
    } else {
        Instruction::with(Code::Cld)
    };
    let mut case = build_system_flag_case_x86(rng, vec![inst], CaseKind::Single)?;
    let df_bit = 1u64 << 10;
    if set_df {
        case.request.rflags &= !df_bit;
    } else {
        case.request.rflags |= df_bit;
    }
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn build_system_flag_pushf_single_case_x86(
    rng: &mut impl Rng,
    wide: bool,
) -> Option<GeneratedCase> {
    let inst = if wide {
        Instruction::with(Code::Pushfd)
    } else {
        Instruction::with(Code::Pushfw)
    };
    let mut case = build_system_flag_case_x86(rng, vec![inst], CaseKind::Single)?;
    case.request.rflags = seeded_system_request_rflags(rng, case.request.rflags, wide);
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn build_system_flag_popf_single_case_x86(rng: &mut impl Rng, wide: bool) -> Option<GeneratedCase> {
    let inst = if wide {
        Instruction::with(Code::Popfd)
    } else {
        Instruction::with(Code::Popfw)
    };
    let mut case = build_system_flag_case_x86(rng, vec![inst], CaseKind::Single)?;
    let image = if wide {
        random_popfd_image(rng).to_le_bytes().to_vec()
    } else {
        random_popfw_image(rng).to_le_bytes().to_vec()
    };
    let rsp = case.request.gpr[4];
    write_stack_bytes(&mut case.request, rsp, &image)?;
    Some(case)
}

fn build_system_flag_lahf_single_case_x86(rng: &mut impl Rng) -> Option<GeneratedCase> {
    let mut case =
        build_system_flag_case_x86(rng, vec![Instruction::with(Code::Lahf)], CaseKind::Single)?;
    case.request.rflags = seeded_lahf_request_rflags(rng, case.request.rflags);
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn build_system_flag_sahf_single_case_x86(rng: &mut impl Rng) -> Option<GeneratedCase> {
    let mut case =
        build_system_flag_case_x86(rng, vec![Instruction::with(Code::Sahf)], CaseKind::Single)?;
    case.request.gpr[0] = (case.request.gpr[0] & !0xff00) | ((random_sahf_byte(rng) as u64) << 8);
    Some(case)
}

fn build_system_flag_df_snapshot_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let mut instructions = Vec::with_capacity(target_len);
    let set_df = (rng.random::<u32>() & 1) == 0;
    instructions.push(if set_df {
        Instruction::with(Code::Std)
    } else {
        Instruction::with(Code::Cld)
    });
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst_x86(rng));
    }
    instructions.push(if (rng.random::<u32>() & 1) == 0 {
        Instruction::with(Code::Pushfd)
    } else {
        Instruction::with(Code::Pushfw)
    });
    let mut case = build_system_flag_case_x86(rng, instructions, CaseKind::SystemFlagChain)?;
    let df_bit = 1u64 << 10;
    if set_df {
        case.request.rflags &= !df_bit;
    } else {
        case.request.rflags |= df_bit;
    }
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn build_system_flag_popf_roundtrip_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let wide = (rng.random::<u32>() & 1) == 0;
    let pop = if wide {
        Instruction::with(Code::Popfd)
    } else {
        Instruction::with(Code::Popfw)
    };
    let push = if wide {
        Instruction::with(Code::Pushfd)
    } else {
        Instruction::with(Code::Pushfw)
    };
    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(pop);
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst_x86(rng));
    }
    instructions.push(push);
    let mut case = build_system_flag_case_x86(rng, instructions, CaseKind::SystemFlagChain)?;
    let image = if wide {
        random_popfd_image(rng).to_le_bytes().to_vec()
    } else {
        random_popfw_image(rng).to_le_bytes().to_vec()
    };
    let rsp = case.request.gpr[4];
    write_stack_bytes(&mut case.request, rsp, &image)?;
    Some(case)
}

fn build_system_flag_sahf_lahf_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(Instruction::with(Code::Sahf));
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst_x86(rng));
    }
    instructions.push(Instruction::with(Code::Lahf));
    let mut case = build_system_flag_case_x86(rng, instructions, CaseKind::SystemFlagChain)?;
    case.request.gpr[0] = (case.request.gpr[0] & !0xff00) | ((random_sahf_byte(rng) as u64) << 8);
    Some(case)
}

fn build_system_flag_lahf_consumer_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(random_flag_producer_x86(rng));
    while instructions.len() + 1 < target_len {
        instructions.push(random_flag_preserving_inst_x86(rng));
    }
    instructions.push(Instruction::with(Code::Lahf));
    build_system_flag_case_x86(rng, instructions, CaseKind::SystemFlagChain)
}

fn build_system_flag_case_x86(
    rng: &mut impl Rng,
    instructions: Vec<Instruction>,
    kind: CaseKind,
) -> Option<GeneratedCase> {
    let encoded = encode_instructions_for_mode(GuestMode::X86, &instructions)?;
    let decoded = decode_program_for_mode(GuestMode::X86, &encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        kind,
        BuildOptions {
            guest_mode: GuestMode::X86,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

fn seeded_system_request_rflags(rng: &mut impl Rng, base: u64, wide: bool) -> u64 {
    let preserve_mask = if wide {
        (1u64 << 9) | (1u64 << 10) | (1u64 << 18) | (1u64 << 21)
    } else {
        (1u64 << 9) | (1u64 << 10)
    };
    let mut rflags = base & !preserve_mask;
    for bit in [9u32, 10, 18, 21] {
        if !wide && bit >= 16 {
            continue;
        }
        if rng.random::<bool>() {
            rflags |= 1u64 << bit;
        }
    }
    rflags | 0x2
}

fn seeded_lahf_request_rflags(rng: &mut impl Rng, base: u64) -> u64 {
    let mut rflags = base & !((1u64 << 0) | (1u64 << 2) | (1u64 << 4) | (1u64 << 6) | (1u64 << 7));
    let ah = random_sahf_byte(rng);
    if (ah & 0x01) != 0 {
        rflags |= 1u64 << 0;
    }
    if (ah & 0x04) != 0 {
        rflags |= 1u64 << 2;
    }
    if (ah & 0x10) != 0 {
        rflags |= 1u64 << 4;
    }
    if (ah & 0x40) != 0 {
        rflags |= 1u64 << 6;
    }
    if (ah & 0x80) != 0 {
        rflags |= 1u64 << 7;
    }
    rflags | 0x2
}

fn random_sahf_byte(rng: &mut impl Rng) -> u8 {
    let mut ah = 0x02u8;
    for bit in [0u8, 2, 4, 6, 7] {
        if rng.random::<bool>() {
            ah |= 1u8 << bit;
        }
    }
    ah
}

fn random_popfw_image(rng: &mut impl Rng) -> u16 {
    let mut flags = 0x0002u16;
    for bit in [0u8, 2, 4, 6, 7, 9, 10, 11, 12, 13, 14] {
        if rng.random::<bool>() {
            flags |= 1u16 << bit;
        }
    }
    flags
}

fn random_popfq_image(rng: &mut impl Rng) -> u64 {
    let mut flags = 0x0000_0000_0000_0002u64;
    for bit in [
        0u32, 2, 4, 6, 7, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21,
    ] {
        if rng.random::<bool>() {
            flags |= 1u64 << bit;
        }
    }
    flags
}

fn random_popfd_image(rng: &mut impl Rng) -> u32 {
    let mut flags = 0x0000_0002u32;
    for bit in [
        0u32, 2, 4, 6, 7, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21,
    ] {
        if rng.random::<bool>() {
            flags |= 1u32 << bit;
        }
    }
    flags
}

fn build_memory_chain_case(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 2 {
        return None;
    }

    let base = TEST_MEM_BASE + (rng.random_range(0..(MEM_PAGE_SIZE / 8)) as u64) * 8;
    let w = random_chain_width(rng);
    let mut instructions = Vec::with_capacity(target_len);
    instructions
        .push(Instruction::with2(Code::Mov_r64_imm64, VALID_MEM_BASE_REG, base as i64).ok()?);
    while instructions.len() + 1 < target_len {
        instructions.push(match w {
            AtomicFocusWidth::W64 => random_flag_preserving_inst(rng),
            w => random_flag_preserving_inst_w(rng, w),
        });
    }
    instructions.push(match w {
        AtomicFocusWidth::W64 => random_valid_memory_inst(rng),
        w => random_valid_memory_inst_w(rng, w),
    });

    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::MemoryChain,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )
}

#[derive(Clone, Copy)]
enum StringRepFamily {
    Movs,
    Cmps,
    Stos,
    Lods,
    Scas,
}

fn string_rep_code(family: StringRepFamily, width: usize) -> Code {
    match family {
        StringRepFamily::Movs => [
            Code::Movsb_m8_m8,
            Code::Movsw_m16_m16,
            Code::Movsd_m32_m32,
            Code::Movsq_m64_m64,
        ][width],
        StringRepFamily::Cmps => [
            Code::Cmpsb_m8_m8,
            Code::Cmpsw_m16_m16,
            Code::Cmpsd_m32_m32,
            Code::Cmpsq_m64_m64,
        ][width],
        StringRepFamily::Stos => [
            Code::Stosb_m8_AL,
            Code::Stosw_m16_AX,
            Code::Stosd_m32_EAX,
            Code::Stosq_m64_RAX,
        ][width],
        StringRepFamily::Lods => [
            Code::Lodsb_AL_m8,
            Code::Lodsw_AX_m16,
            Code::Lodsd_EAX_m32,
            Code::Lodsq_RAX_m64,
        ][width],
        StringRepFamily::Scas => [
            Code::Scasb_AL_m8,
            Code::Scasw_AX_m16,
            Code::Scasd_EAX_m32,
            Code::Scasq_RAX_m64,
        ][width],
    }
}

const STRING_ELEM_BYTES: [u64; 4] = [1, 2, 4, 8];

pub(crate) fn build_string_rep_case(
    rng: &mut impl Rng,
    options: GenerateOptions,
    target_len: usize,
) -> Option<GeneratedCase> {
    use StringRepFamily::*;
    let family = [Movs, Cmps, Stos, Lods, Scas][rng.random_range(0..5)];
    let width = rng.random_range(0..4usize);
    let elem = STRING_ELEM_BYTES[width];
    let code = string_rep_code(family, width);

    let uses_rsi = matches!(family, Movs | Cmps | Lods);
    let uses_rdi = matches!(family, Movs | Cmps | Stos | Scas);
    // movs/stos/lods take REP (F3); cmps/scas take REPE or REPNE so the
    // ZF-gated early-exit path is exercised against a random (matching and
    // non-matching) memory pattern.
    let rep = match family {
        Cmps | Scas => {
            if (rng.next_u32() & 1) == 0 {
                RepPrefixKind::Repe
            } else {
                RepPrefixKind::Repne
            }
        }
        _ => RepPrefixKind::Repe,
    };

    let granule = fault_protect_granule();
    let mem_base = guest_mem_base(GuestMode::X86_64);
    let mut src = mem_base + 0x300;
    let mut dst = mem_base + 0x500;
    let mut force_cld = false;

    // Fault-precision variant: arrange for the fault to land on a mid-string
    // iteration (the terminal event), then diff the partial RCX/RSI/RDI/RFLAGS
    // + memory + fault metadata. The read-only granule only faults WRITES, so
    // read-only string ops instead walk the pointer off the end of the mapped
    // region to hit an unmapped read fault.
    let (count, memory_setup) = if options.allow_faults && (rng.next_u32() % 3) == 0 {
        let back_elems = 1 + (rng.next_u32() % 3) as u64;
        let count = back_elems + 2 + (rng.next_u32() % 4) as u64;
        force_cld = true;
        if matches!(family, Movs | Stos) {
            let boundary = mem_base + granule as u64;
            let start = boundary - back_elems * elem;
            dst = start;
            src = start; // movs reads the RO granule legally, writes fault
            (count, MemorySetup::ReadWriteThenReadOnly)
        } else {
            let end = mem_base + (MEM_PAGE_SIZE * 2) as u64;
            let start = end - back_elems * elem;
            if matches!(family, Scas) {
                dst = start; // scas scans [RDI]
            } else {
                src = start; // lods/cmps advance RSI off the end
            }
            if matches!(family, Cmps) {
                dst = mem_base + 0x100; // keep RDI valid; only RSI walks off
            }
            (count, MemorySetup::ReadWrite)
        }
    } else {
        let count = match rng.next_u32() % 4 {
            0 => 0,
            1 => 1,
            2 => 2 + (rng.next_u32() % 15) as u64,
            _ => 0x200,
        };
        (count, MemorySetup::ReadWrite)
    };

    if !force_cld {
        // Clean cases may inherit either DF value. Keep the full maximum REP
        // span mapped in both directions instead of biasing the setup toward
        // forward traversal.
        let center = mem_base + MEM_PAGE_SIZE as u64;
        src = center - elem;
        dst = center;
    }

    let mut instructions = Vec::with_capacity(target_len.max(6));
    // Pin DF: the fault variant must walk forward into the faulting boundary;
    // the clean variant sometimes pins it and sometimes inherits the seeded DF
    // (randomized by build_request_for_mode) to probe both directions.
    if force_cld {
        instructions.push(Instruction::with(Code::Cld));
    } else {
        match rng.next_u32() % 3 {
            0 => instructions.push(Instruction::with(Code::Cld)),
            1 => instructions.push(Instruction::with(Code::Std)),
            _ => {}
        }
    }
    // Register-only padding: cannot fault early, and the setup movs below
    // re-establish RCX/RSI/RDI no matter what these clobber.
    while instructions.len() + 4 < target_len {
        instructions.push(random_flag_producer(rng));
    }
    instructions.push(Instruction::with2(Code::Mov_r64_imm64, Register::RCX, count as i64).ok()?);
    if uses_rsi {
        instructions.push(Instruction::with2(Code::Mov_r64_imm64, Register::RSI, src as i64).ok()?);
    }
    if uses_rdi {
        instructions.push(Instruction::with2(Code::Mov_r64_imm64, Register::RDI, dst as i64).ok()?);
    }
    instructions.push(string_inst_rep(code, rep));

    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::StringRep,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup,
            seed_frame_pointer: false,
        },
    )
}

fn build_fault_chain_case(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 2 {
        return None;
    }

    if target_len >= 4 {
        return match rng.random::<u32>() % 3 {
            0 => build_memory_read_fault_chain_case(rng, target_len),
            1 => build_memory_write_fault_chain_case(rng, target_len),
            _ => build_divide_fault_chain_case(rng, target_len),
        };
    }

    build_divide_fault_chain_case(rng, target_len)
}

fn build_memory_read_fault_chain_case(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 4 {
        return None;
    }

    let valid_addr = TEST_MEM_BASE + (rng.random_range(0..(MEM_PAGE_SIZE / 8)) as u64) * 8;
    let fault_addr = TEST_FAULT_BASE + (rng.random_range(0..64) as u64) * 8;
    let w = random_chain_width(rng);
    let mut instructions = Vec::with_capacity(target_len);

    instructions
        .push(Instruction::with2(Code::Mov_r64_imm64, VALID_MEM_BASE_REG, valid_addr as i64).ok()?);
    instructions.push(match w {
        AtomicFocusWidth::W64 => random_committing_valid_memory_inst(rng),
        w => random_committing_valid_memory_inst_w(rng, w),
    });
    while instructions.len() + 2 < target_len {
        instructions.push(random_fault_prefix_inst(rng));
    }
    instructions
        .push(Instruction::with2(Code::Mov_r64_imm64, FAULT_MEM_BASE_REG, fault_addr as i64).ok()?);
    instructions.push(match w {
        AtomicFocusWidth::W64 => random_faulting_memory_inst(rng),
        w => random_faulting_memory_inst_w(rng, w),
    });

    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FaultChain,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup: MemorySetup::ReadWrite,
            seed_frame_pointer: false,
        },
    )
}

fn build_memory_write_fault_chain_case(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 4 {
        return None;
    }

    let granule = fault_protect_granule();
    let valid_addr = TEST_MEM_BASE + (rng.random_range(0..(granule / 8)) as u64) * 8;
    let fault_addr =
        TEST_MEM_BASE + granule as u64 + (rng.random_range(0..(granule / 8)) as u64) * 8;
    let w = random_chain_width(rng);
    let mut instructions = Vec::with_capacity(target_len);

    instructions
        .push(Instruction::with2(Code::Mov_r64_imm64, VALID_MEM_BASE_REG, valid_addr as i64).ok()?);
    instructions.push(match w {
        AtomicFocusWidth::W64 => random_committing_valid_memory_inst(rng),
        w => random_committing_valid_memory_inst_w(rng, w),
    });
    while instructions.len() + 2 < target_len {
        instructions.push(random_fault_prefix_inst(rng));
    }
    instructions
        .push(Instruction::with2(Code::Mov_r64_imm64, FAULT_MEM_BASE_REG, fault_addr as i64).ok()?);
    instructions.push(match w {
        AtomicFocusWidth::W64 => random_faulting_write_memory_inst(rng),
        w => random_faulting_write_memory_inst_w(rng, w),
    });

    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FaultChain,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup: MemorySetup::ReadWriteThenReadOnly,
            seed_frame_pointer: false,
        },
    )
}

fn build_divide_fault_chain_case(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 2 {
        return None;
    }

    let divisor = pick_divisor64(rng);
    let mut instructions = Vec::with_capacity(target_len);
    while instructions.len() + 2 < target_len {
        instructions.push(random_flag_preserving_inst(rng));
    }
    instructions.push(Instruction::with2(Code::Mov_r64_imm64, divisor, 0).ok()?);
    instructions.push(if (rng.random::<u32>() & 1) == 0 {
        Instruction::with1(Code::Div_rm64, divisor).ok()?
    } else {
        Instruction::with1(Code::Idiv_rm64, divisor).ok()?
    });

    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::FaultChain,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

fn build_zero_count_memory_case(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 3 {
        return None;
    }

    let granule = fault_protect_granule();
    let slots = granule / 8;
    if slots == 0 {
        return None;
    }
    let addr = TEST_MEM_BASE + granule as u64 + (rng.random_range(0..slots) as u64) * 8;

    build_zero_count_case(
        rng,
        target_len,
        CaseKind::ZeroCountMemory,
        MemorySetup::ReadWriteThenReadOnly,
        VALID_MEM_BASE_REG,
        addr,
    )
}

fn build_zero_count_fault_case(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 3 {
        return None;
    }

    let addr = TEST_FAULT_BASE + (rng.random_range(0..64) as u64) * 8;
    build_zero_count_case(
        rng,
        target_len,
        CaseKind::ZeroCountFault,
        MemorySetup::ReadWrite,
        FAULT_MEM_BASE_REG,
        addr,
    )
}

fn build_wrapped_count_memory_case(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 4 {
        return None;
    }

    let granule = fault_protect_granule();
    let slots = granule / 8;
    if slots == 0 {
        return None;
    }
    let addr = TEST_MEM_BASE + granule as u64 + (rng.random_range(0..slots) as u64) * 8;

    build_wrapped_count_case(
        rng,
        CaseKind::WrappedCountMemory,
        target_len,
        MemorySetup::ReadWriteThenReadOnly,
        VALID_MEM_BASE_REG,
        addr,
    )
}

fn build_wrapped_count_fault_case(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 3 {
        return None;
    }

    let addr = TEST_FAULT_BASE + (rng.random_range(0..64) as u64) * 8;
    build_wrapped_count_case(
        rng,
        CaseKind::WrappedCountFault,
        target_len,
        MemorySetup::ReadWrite,
        FAULT_MEM_BASE_REG,
        addr,
    )
}

fn build_zero_count_memory_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 3 {
        return None;
    }

    let granule = fault_protect_granule();
    let slots = granule / 4;
    if slots == 0 {
        return None;
    }
    let addr =
        guest_mem_base(GuestMode::X86) + granule as u64 + (rng.random_range(0..slots) as u64) * 4;

    build_zero_count_case_x86(
        rng,
        target_len,
        CaseKind::ZeroCountMemory,
        MemorySetup::ReadWriteThenReadOnly,
        valid_mem_base_reg(GuestMode::X86),
        addr,
    )
}

fn build_zero_count_fault_case_x86(rng: &mut impl Rng, target_len: usize) -> Option<GeneratedCase> {
    if target_len < 3 {
        return None;
    }

    let addr = guest_fault_base(GuestMode::X86) + (rng.random_range(0..128) as u64) * 4;
    build_zero_count_case_x86(
        rng,
        target_len,
        CaseKind::ZeroCountFault,
        MemorySetup::ReadWrite,
        fault_mem_base_reg(GuestMode::X86),
        addr,
    )
}

fn build_wrapped_count_memory_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 4 {
        return None;
    }

    let granule = fault_protect_granule();
    let slots = granule / 4;
    if slots == 0 {
        return None;
    }
    let addr =
        guest_mem_base(GuestMode::X86) + granule as u64 + (rng.random_range(0..slots) as u64) * 4;

    build_wrapped_count_case_x86(
        rng,
        CaseKind::WrappedCountMemory,
        target_len,
        MemorySetup::ReadWriteThenReadOnly,
        valid_mem_base_reg(GuestMode::X86),
        addr,
    )
}

fn build_wrapped_count_fault_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    if target_len < 3 {
        return None;
    }

    let addr = guest_fault_base(GuestMode::X86) + (rng.random_range(0..128) as u64) * 4;
    build_wrapped_count_case_x86(
        rng,
        CaseKind::WrappedCountFault,
        target_len,
        MemorySetup::ReadWrite,
        fault_mem_base_reg(GuestMode::X86),
        addr,
    )
}

fn build_zero_count_case_x86(
    rng: &mut impl Rng,
    target_len: usize,
    kind: CaseKind,
    memory_setup: MemorySetup,
    base_reg: Register,
    addr: u64,
) -> Option<GeneratedCase> {
    let (zero_count_inst, count_source) = random_zero_count_memory_inst_x86(rng, base_reg)?;
    let mut instructions = Vec::with_capacity(target_len);

    instructions.push(zero_count_flags_prefix_inst_x86()?);
    while instructions.len() + 2 < target_len {
        instructions.push(zero_count_padding_inst_x86(rng)?);
    }
    instructions.push(load_guest_addr(GuestMode::X86, base_reg, addr)?);
    instructions.push(zero_count_inst);

    let encoded = encode_instructions_for_mode(GuestMode::X86, &instructions)?;
    let decoded = decode_program_for_mode(GuestMode::X86, &encoded)?;
    let mut case = build_case(
        rng,
        decoded,
        &encoded,
        kind,
        BuildOptions {
            guest_mode: GuestMode::X86,
            memory_setup,
            seed_frame_pointer: false,
        },
    )?;
    if count_source == ZeroCountSource::Cl0 {
        case.request.gpr[1] = 0;
    }
    Some(case)
}

fn build_wrapped_count_case_x86(
    rng: &mut impl Rng,
    kind: CaseKind,
    target_len: usize,
    memory_setup: MemorySetup,
    base_reg: Register,
    addr: u64,
) -> Option<GeneratedCase> {
    let need_consumer = kind == CaseKind::WrappedCountMemory;
    let min_len = if need_consumer { 4 } else { 3 };
    if target_len < min_len {
        return None;
    }

    let (wrapped_inst, count_source, count_value) =
        random_wrapped_count_memory_inst(rng, base_reg)?;
    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(zero_count_flags_prefix_inst_x86()?);
    while instructions.len() + if need_consumer { 3 } else { 2 } < target_len {
        instructions.push(zero_count_padding_inst_x86(rng)?);
    }
    instructions.push(load_guest_addr(GuestMode::X86, base_reg, addr)?);
    instructions.push(wrapped_inst);
    if need_consumer {
        instructions.push(wrapped_count_flag_consumer_x86(rng)?);
    }

    let encoded = encode_instructions_for_mode(GuestMode::X86, &instructions)?;
    let decoded = decode_program_for_mode(GuestMode::X86, &encoded)?;
    let mut case = build_case(
        rng,
        decoded,
        &encoded,
        kind,
        BuildOptions {
            guest_mode: GuestMode::X86,
            memory_setup,
            seed_frame_pointer: false,
        },
    )?;
    if count_source == WrappedCountSource::Cl {
        case.request.gpr[1] = count_value as u64;
    }
    Some(case)
}

fn build_zero_count_case(
    rng: &mut impl Rng,
    target_len: usize,
    kind: CaseKind,
    memory_setup: MemorySetup,
    base_reg: Register,
    addr: u64,
) -> Option<GeneratedCase> {
    let (zero_count_inst, count_source) = random_zero_count_memory_inst(rng, base_reg)?;
    let mut instructions = Vec::with_capacity(target_len);

    // Use a deterministic flag pattern so count==0 miscompiles are easy to spot.
    instructions.push(zero_count_flags_prefix_inst()?);
    while instructions.len() + 2 < target_len {
        instructions.push(zero_count_padding_inst(rng)?);
    }
    instructions.push(Instruction::with2(Code::Mov_r64_imm64, base_reg, addr as i64).ok()?);
    instructions.push(zero_count_inst);

    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    let mut case = build_case(
        rng,
        decoded,
        &encoded,
        kind,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup,
            seed_frame_pointer: false,
        },
    )?;
    if count_source == ZeroCountSource::Cl0 {
        case.request.gpr[1] = 0;
    }
    Some(case)
}

fn build_wrapped_count_case(
    rng: &mut impl Rng,
    kind: CaseKind,
    target_len: usize,
    memory_setup: MemorySetup,
    base_reg: Register,
    addr: u64,
) -> Option<GeneratedCase> {
    let need_consumer = kind == CaseKind::WrappedCountMemory;
    let min_len = if need_consumer { 4 } else { 3 };
    if target_len < min_len {
        return None;
    }

    let (wrapped_inst, count_source, count_value) =
        random_wrapped_count_memory_inst(rng, base_reg)?;
    let mut instructions = Vec::with_capacity(target_len);
    instructions.push(zero_count_flags_prefix_inst()?);
    while instructions.len() + if need_consumer { 3 } else { 2 } < target_len {
        instructions.push(zero_count_padding_inst(rng)?);
    }
    instructions.push(Instruction::with2(Code::Mov_r64_imm64, base_reg, addr as i64).ok()?);
    instructions.push(wrapped_inst);
    if need_consumer {
        instructions.push(wrapped_count_flag_consumer(rng)?);
    }

    let encoded = encode_instructions(&instructions)?;
    let decoded = decode_program(&encoded)?;
    let mut case = build_case(
        rng,
        decoded,
        &encoded,
        kind,
        BuildOptions {
            guest_mode: GuestMode::X86_64,
            memory_setup,
            seed_frame_pointer: false,
        },
    )?;
    if count_source == WrappedCountSource::Cl {
        case.request.gpr[1] = count_value as u64;
    }
    Some(case)
}

fn zero_count_flags_prefix_inst() -> Option<Instruction> {
    Instruction::with2(Code::Or_rm64_imm32, Register::R8, -1i32).ok()
}

fn zero_count_flags_prefix_inst_x86() -> Option<Instruction> {
    Instruction::with2(Code::Or_rm32_imm32, Register::EDX, -1i32).ok()
}

fn zero_count_padding_inst(rng: &mut dyn RngCore) -> Option<Instruction> {
    match rng.next_u32() % 3 {
        0 => Instruction::with2(Code::Mov_r64_rm64, Register::R10, Register::R11),
        1 => Instruction::with2(Code::Mov_r64_imm64, Register::R12, rng.next_u64() as i64),
        _ => Instruction::with1(Code::Bswap_r64, Register::R13),
    }
    .ok()
}

fn zero_count_padding_inst_x86(rng: &mut dyn RngCore) -> Option<Instruction> {
    match rng.next_u32() % 3 {
        0 => Instruction::with2(Code::Mov_r32_rm32, Register::EBX, Register::EBP),
        1 => Instruction::with2(Code::Mov_r32_imm32, Register::EAX, rng.next_u32()),
        _ => Instruction::with1(Code::Bswap_r32, Register::EBX),
    }
    .ok()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WrappedCountSource {
    Imm,
    Cl,
}

fn wrapped_count_flag_consumer(rng: &mut dyn RngCore) -> Option<Instruction> {
    let code = match rng.next_u32() % 8 {
        0 => Code::Setb_rm8,
        1 => Code::Setbe_rm8,
        2 => Code::Sete_rm8,
        3 => Code::Setl_rm8,
        4 => Code::Setle_rm8,
        5 => Code::Seto_rm8,
        6 => Code::Sets_rm8,
        _ => Code::Setp_rm8,
    };
    Instruction::with1(code, Register::R15L).ok()
}

fn wrapped_count_flag_consumer_x86(rng: &mut dyn RngCore) -> Option<Instruction> {
    let code = match rng.next_u32() % 8 {
        0 => Code::Setb_rm8,
        1 => Code::Setbe_rm8,
        2 => Code::Sete_rm8,
        3 => Code::Setl_rm8,
        4 => Code::Setle_rm8,
        5 => Code::Seto_rm8,
        6 => Code::Sets_rm8,
        _ => Code::Setp_rm8,
    };
    Instruction::with1(code, Register::BL).ok()
}

fn random_wrapped_count_memory_inst(
    rng: &mut dyn RngCore,
    base: Register,
) -> Option<(Instruction, WrappedCountSource, u8)> {
    let op = if (rng.next_u32() & 1) == 0 {
        ZeroCountShiftRotateOp::Rcl
    } else {
        ZeroCountShiftRotateOp::Rcr
    };
    let width = if (rng.next_u32() & 1) == 0 {
        ZeroCountWidth::W8
    } else {
        ZeroCountWidth::W16
    };
    let count_source = if (rng.next_u32() & 1) == 0 {
        WrappedCountSource::Imm
    } else {
        WrappedCountSource::Cl
    };
    let count_value = match width {
        ZeroCountWidth::W8 => [9u8, 18u8, 27u8][rng.next_u32() as usize % 3],
        ZeroCountWidth::W16 => 17u8,
        _ => return None,
    };
    let mem = mem_at(base);
    let inst = match count_source {
        WrappedCountSource::Imm => Instruction::with2(
            zero_count_shift_rotate_imm_code(op, width),
            mem,
            count_value as u32,
        )
        .ok()?,
        WrappedCountSource::Cl => Instruction::with2(
            zero_count_shift_rotate_cl_code(op, width),
            mem,
            Register::CL,
        )
        .ok()?,
    };
    Some((inst, count_source, count_value))
}

fn random_zero_count_memory_inst(
    rng: &mut dyn RngCore,
    base: Register,
) -> Option<(Instruction, ZeroCountSource)> {
    let count_source = if (rng.next_u32() & 1) == 0 {
        ZeroCountSource::Imm0
    } else {
        ZeroCountSource::Cl0
    };

    match rng.next_u32() % 9 {
        0 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Rol,
            random_zero_count_shift_rotate_width(rng),
            count_source,
            base,
            rng,
        ),
        1 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Ror,
            random_zero_count_shift_rotate_width(rng),
            count_source,
            base,
            rng,
        ),
        2 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Rcl,
            random_zero_count_shift_rotate_width(rng),
            count_source,
            base,
            rng,
        ),
        3 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Rcr,
            random_zero_count_shift_rotate_width(rng),
            count_source,
            base,
            rng,
        ),
        4 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Shl,
            random_zero_count_shift_rotate_width(rng),
            count_source,
            base,
            rng,
        ),
        5 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Shr,
            random_zero_count_shift_rotate_width(rng),
            count_source,
            base,
            rng,
        ),
        6 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Sar,
            random_zero_count_shift_rotate_width(rng),
            count_source,
            base,
            rng,
        ),
        7 => build_zero_count_double_shift_inst(
            ZeroCountDoubleShiftOp::Shld,
            random_zero_count_double_shift_width(rng),
            count_source,
            base,
            rng,
        ),
        _ => build_zero_count_double_shift_inst(
            ZeroCountDoubleShiftOp::Shrd,
            random_zero_count_double_shift_width(rng),
            count_source,
            base,
            rng,
        ),
    }
}

fn random_zero_count_memory_inst_x86(
    rng: &mut dyn RngCore,
    base: Register,
) -> Option<(Instruction, ZeroCountSource)> {
    let count_source = if (rng.next_u32() & 1) == 0 {
        ZeroCountSource::Imm0
    } else {
        ZeroCountSource::Cl0
    };

    match rng.next_u32() % 9 {
        0 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Rol,
            random_zero_count_shift_rotate_width_x86(rng),
            count_source,
            base,
            rng,
        ),
        1 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Ror,
            random_zero_count_shift_rotate_width_x86(rng),
            count_source,
            base,
            rng,
        ),
        2 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Rcl,
            random_zero_count_shift_rotate_width_x86(rng),
            count_source,
            base,
            rng,
        ),
        3 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Rcr,
            random_zero_count_shift_rotate_width_x86(rng),
            count_source,
            base,
            rng,
        ),
        4 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Shl,
            random_zero_count_shift_rotate_width_x86(rng),
            count_source,
            base,
            rng,
        ),
        5 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Shr,
            random_zero_count_shift_rotate_width_x86(rng),
            count_source,
            base,
            rng,
        ),
        6 => build_zero_count_shift_rotate_inst(
            ZeroCountShiftRotateOp::Sar,
            random_zero_count_shift_rotate_width_x86(rng),
            count_source,
            base,
            rng,
        ),
        7 => build_zero_count_double_shift_inst_x86(
            ZeroCountDoubleShiftOp::Shld,
            random_zero_count_double_shift_width_x86(rng),
            count_source,
            base,
            rng,
        ),
        _ => build_zero_count_double_shift_inst_x86(
            ZeroCountDoubleShiftOp::Shrd,
            random_zero_count_double_shift_width_x86(rng),
            count_source,
            base,
            rng,
        ),
    }
}

fn random_zero_count_shift_rotate_width(rng: &mut dyn RngCore) -> ZeroCountWidth {
    match rng.next_u32() % 4 {
        0 => ZeroCountWidth::W8,
        1 => ZeroCountWidth::W16,
        2 => ZeroCountWidth::W32,
        _ => ZeroCountWidth::W64,
    }
}

fn random_zero_count_shift_rotate_width_x86(rng: &mut dyn RngCore) -> ZeroCountWidth {
    match rng.next_u32() % 3 {
        0 => ZeroCountWidth::W8,
        1 => ZeroCountWidth::W16,
        _ => ZeroCountWidth::W32,
    }
}

fn random_zero_count_double_shift_width(rng: &mut dyn RngCore) -> ZeroCountWidth {
    match rng.next_u32() % 3 {
        0 => ZeroCountWidth::W16,
        1 => ZeroCountWidth::W32,
        _ => ZeroCountWidth::W64,
    }
}

fn random_zero_count_double_shift_width_x86(rng: &mut dyn RngCore) -> ZeroCountWidth {
    match rng.next_u32() % 2 {
        0 => ZeroCountWidth::W16,
        _ => ZeroCountWidth::W32,
    }
}

fn build_zero_count_shift_rotate_inst(
    op: ZeroCountShiftRotateOp,
    width: ZeroCountWidth,
    count_source: ZeroCountSource,
    base: Register,
    _rng: &mut dyn RngCore,
) -> Option<(Instruction, ZeroCountSource)> {
    let mem = mem_at(base);
    let inst = match count_source {
        ZeroCountSource::Imm0 => {
            Instruction::with2(zero_count_shift_rotate_imm_code(op, width), mem, 0u32).ok()?
        }
        ZeroCountSource::Cl0 => Instruction::with2(
            zero_count_shift_rotate_cl_code(op, width),
            mem,
            Register::CL,
        )
        .ok()?,
    };
    Some((inst, count_source))
}

fn build_zero_count_double_shift_inst(
    op: ZeroCountDoubleShiftOp,
    width: ZeroCountWidth,
    count_source: ZeroCountSource,
    base: Register,
    rng: &mut dyn RngCore,
) -> Option<(Instruction, ZeroCountSource)> {
    let mem = mem_at(base);
    let inst = match (width, count_source) {
        (ZeroCountWidth::W16, ZeroCountSource::Imm0) => Instruction::with3(
            zero_count_double_shift_imm_code(op, width),
            mem,
            pick_mem_shift_src16(rng),
            0u32,
        )
        .ok()?,
        (ZeroCountWidth::W32, ZeroCountSource::Imm0) => Instruction::with3(
            zero_count_double_shift_imm_code(op, width),
            mem,
            pick_mem_shift_src32(rng),
            0u32,
        )
        .ok()?,
        (ZeroCountWidth::W64, ZeroCountSource::Imm0) => Instruction::with3(
            zero_count_double_shift_imm_code(op, width),
            mem,
            pick_mem_shift_src64(rng),
            0u32,
        )
        .ok()?,
        (ZeroCountWidth::W16, ZeroCountSource::Cl0) => Instruction::with3(
            zero_count_double_shift_cl_code(op, width),
            mem,
            pick_mem_shift_src16(rng),
            Register::CL,
        )
        .ok()?,
        (ZeroCountWidth::W32, ZeroCountSource::Cl0) => Instruction::with3(
            zero_count_double_shift_cl_code(op, width),
            mem,
            pick_mem_shift_src32(rng),
            Register::CL,
        )
        .ok()?,
        (ZeroCountWidth::W64, ZeroCountSource::Cl0) => Instruction::with3(
            zero_count_double_shift_cl_code(op, width),
            mem,
            pick_mem_shift_src64(rng),
            Register::CL,
        )
        .ok()?,
        (ZeroCountWidth::W8, _) => return None,
    };
    Some((inst, count_source))
}

fn build_zero_count_double_shift_inst_x86(
    op: ZeroCountDoubleShiftOp,
    width: ZeroCountWidth,
    count_source: ZeroCountSource,
    base: Register,
    rng: &mut dyn RngCore,
) -> Option<(Instruction, ZeroCountSource)> {
    let mem = mem_at(base);
    let inst = match (width, count_source) {
        (ZeroCountWidth::W16, ZeroCountSource::Imm0) => Instruction::with3(
            zero_count_double_shift_imm_code(op, width),
            mem,
            pick_mem_shift_src16_x86(rng),
            0u32,
        )
        .ok()?,
        (ZeroCountWidth::W32, ZeroCountSource::Imm0) => Instruction::with3(
            zero_count_double_shift_imm_code(op, width),
            mem,
            pick_mem_shift_src32_x86(rng),
            0u32,
        )
        .ok()?,
        (ZeroCountWidth::W16, ZeroCountSource::Cl0) => Instruction::with3(
            zero_count_double_shift_cl_code(op, width),
            mem,
            pick_mem_shift_src16_x86(rng),
            Register::CL,
        )
        .ok()?,
        (ZeroCountWidth::W32, ZeroCountSource::Cl0) => Instruction::with3(
            zero_count_double_shift_cl_code(op, width),
            mem,
            pick_mem_shift_src32_x86(rng),
            Register::CL,
        )
        .ok()?,
        (ZeroCountWidth::W8 | ZeroCountWidth::W64, _) => return None,
    };
    Some((inst, count_source))
}

fn zero_count_shift_rotate_imm_code(op: ZeroCountShiftRotateOp, width: ZeroCountWidth) -> Code {
    match (op, width) {
        (ZeroCountShiftRotateOp::Rol, ZeroCountWidth::W8) => Code::Rol_rm8_imm8,
        (ZeroCountShiftRotateOp::Rol, ZeroCountWidth::W16) => Code::Rol_rm16_imm8,
        (ZeroCountShiftRotateOp::Rol, ZeroCountWidth::W32) => Code::Rol_rm32_imm8,
        (ZeroCountShiftRotateOp::Rol, ZeroCountWidth::W64) => Code::Rol_rm64_imm8,
        (ZeroCountShiftRotateOp::Ror, ZeroCountWidth::W8) => Code::Ror_rm8_imm8,
        (ZeroCountShiftRotateOp::Ror, ZeroCountWidth::W16) => Code::Ror_rm16_imm8,
        (ZeroCountShiftRotateOp::Ror, ZeroCountWidth::W32) => Code::Ror_rm32_imm8,
        (ZeroCountShiftRotateOp::Ror, ZeroCountWidth::W64) => Code::Ror_rm64_imm8,
        (ZeroCountShiftRotateOp::Rcl, ZeroCountWidth::W8) => Code::Rcl_rm8_imm8,
        (ZeroCountShiftRotateOp::Rcl, ZeroCountWidth::W16) => Code::Rcl_rm16_imm8,
        (ZeroCountShiftRotateOp::Rcl, ZeroCountWidth::W32) => Code::Rcl_rm32_imm8,
        (ZeroCountShiftRotateOp::Rcl, ZeroCountWidth::W64) => Code::Rcl_rm64_imm8,
        (ZeroCountShiftRotateOp::Rcr, ZeroCountWidth::W8) => Code::Rcr_rm8_imm8,
        (ZeroCountShiftRotateOp::Rcr, ZeroCountWidth::W16) => Code::Rcr_rm16_imm8,
        (ZeroCountShiftRotateOp::Rcr, ZeroCountWidth::W32) => Code::Rcr_rm32_imm8,
        (ZeroCountShiftRotateOp::Rcr, ZeroCountWidth::W64) => Code::Rcr_rm64_imm8,
        (ZeroCountShiftRotateOp::Shl, ZeroCountWidth::W8) => Code::Shl_rm8_imm8,
        (ZeroCountShiftRotateOp::Shl, ZeroCountWidth::W16) => Code::Shl_rm16_imm8,
        (ZeroCountShiftRotateOp::Shl, ZeroCountWidth::W32) => Code::Shl_rm32_imm8,
        (ZeroCountShiftRotateOp::Shl, ZeroCountWidth::W64) => Code::Shl_rm64_imm8,
        (ZeroCountShiftRotateOp::Shr, ZeroCountWidth::W8) => Code::Shr_rm8_imm8,
        (ZeroCountShiftRotateOp::Shr, ZeroCountWidth::W16) => Code::Shr_rm16_imm8,
        (ZeroCountShiftRotateOp::Shr, ZeroCountWidth::W32) => Code::Shr_rm32_imm8,
        (ZeroCountShiftRotateOp::Shr, ZeroCountWidth::W64) => Code::Shr_rm64_imm8,
        (ZeroCountShiftRotateOp::Sar, ZeroCountWidth::W8) => Code::Sar_rm8_imm8,
        (ZeroCountShiftRotateOp::Sar, ZeroCountWidth::W16) => Code::Sar_rm16_imm8,
        (ZeroCountShiftRotateOp::Sar, ZeroCountWidth::W32) => Code::Sar_rm32_imm8,
        (ZeroCountShiftRotateOp::Sar, ZeroCountWidth::W64) => Code::Sar_rm64_imm8,
    }
}

fn zero_count_shift_rotate_cl_code(op: ZeroCountShiftRotateOp, width: ZeroCountWidth) -> Code {
    match (op, width) {
        (ZeroCountShiftRotateOp::Rol, ZeroCountWidth::W8) => Code::Rol_rm8_CL,
        (ZeroCountShiftRotateOp::Rol, ZeroCountWidth::W16) => Code::Rol_rm16_CL,
        (ZeroCountShiftRotateOp::Rol, ZeroCountWidth::W32) => Code::Rol_rm32_CL,
        (ZeroCountShiftRotateOp::Rol, ZeroCountWidth::W64) => Code::Rol_rm64_CL,
        (ZeroCountShiftRotateOp::Ror, ZeroCountWidth::W8) => Code::Ror_rm8_CL,
        (ZeroCountShiftRotateOp::Ror, ZeroCountWidth::W16) => Code::Ror_rm16_CL,
        (ZeroCountShiftRotateOp::Ror, ZeroCountWidth::W32) => Code::Ror_rm32_CL,
        (ZeroCountShiftRotateOp::Ror, ZeroCountWidth::W64) => Code::Ror_rm64_CL,
        (ZeroCountShiftRotateOp::Rcl, ZeroCountWidth::W8) => Code::Rcl_rm8_CL,
        (ZeroCountShiftRotateOp::Rcl, ZeroCountWidth::W16) => Code::Rcl_rm16_CL,
        (ZeroCountShiftRotateOp::Rcl, ZeroCountWidth::W32) => Code::Rcl_rm32_CL,
        (ZeroCountShiftRotateOp::Rcl, ZeroCountWidth::W64) => Code::Rcl_rm64_CL,
        (ZeroCountShiftRotateOp::Rcr, ZeroCountWidth::W8) => Code::Rcr_rm8_CL,
        (ZeroCountShiftRotateOp::Rcr, ZeroCountWidth::W16) => Code::Rcr_rm16_CL,
        (ZeroCountShiftRotateOp::Rcr, ZeroCountWidth::W32) => Code::Rcr_rm32_CL,
        (ZeroCountShiftRotateOp::Rcr, ZeroCountWidth::W64) => Code::Rcr_rm64_CL,
        (ZeroCountShiftRotateOp::Shl, ZeroCountWidth::W8) => Code::Shl_rm8_CL,
        (ZeroCountShiftRotateOp::Shl, ZeroCountWidth::W16) => Code::Shl_rm16_CL,
        (ZeroCountShiftRotateOp::Shl, ZeroCountWidth::W32) => Code::Shl_rm32_CL,
        (ZeroCountShiftRotateOp::Shl, ZeroCountWidth::W64) => Code::Shl_rm64_CL,
        (ZeroCountShiftRotateOp::Shr, ZeroCountWidth::W8) => Code::Shr_rm8_CL,
        (ZeroCountShiftRotateOp::Shr, ZeroCountWidth::W16) => Code::Shr_rm16_CL,
        (ZeroCountShiftRotateOp::Shr, ZeroCountWidth::W32) => Code::Shr_rm32_CL,
        (ZeroCountShiftRotateOp::Shr, ZeroCountWidth::W64) => Code::Shr_rm64_CL,
        (ZeroCountShiftRotateOp::Sar, ZeroCountWidth::W8) => Code::Sar_rm8_CL,
        (ZeroCountShiftRotateOp::Sar, ZeroCountWidth::W16) => Code::Sar_rm16_CL,
        (ZeroCountShiftRotateOp::Sar, ZeroCountWidth::W32) => Code::Sar_rm32_CL,
        (ZeroCountShiftRotateOp::Sar, ZeroCountWidth::W64) => Code::Sar_rm64_CL,
    }
}

fn zero_count_double_shift_imm_code(op: ZeroCountDoubleShiftOp, width: ZeroCountWidth) -> Code {
    match (op, width) {
        (ZeroCountDoubleShiftOp::Shld, ZeroCountWidth::W16) => Code::Shld_rm16_r16_imm8,
        (ZeroCountDoubleShiftOp::Shld, ZeroCountWidth::W32) => Code::Shld_rm32_r32_imm8,
        (ZeroCountDoubleShiftOp::Shld, ZeroCountWidth::W64) => Code::Shld_rm64_r64_imm8,
        (ZeroCountDoubleShiftOp::Shrd, ZeroCountWidth::W16) => Code::Shrd_rm16_r16_imm8,
        (ZeroCountDoubleShiftOp::Shrd, ZeroCountWidth::W32) => Code::Shrd_rm32_r32_imm8,
        (ZeroCountDoubleShiftOp::Shrd, ZeroCountWidth::W64) => Code::Shrd_rm64_r64_imm8,
        (_, ZeroCountWidth::W8) => unreachable!("double-shift has no 8-bit form"),
    }
}

fn zero_count_double_shift_cl_code(op: ZeroCountDoubleShiftOp, width: ZeroCountWidth) -> Code {
    match (op, width) {
        (ZeroCountDoubleShiftOp::Shld, ZeroCountWidth::W16) => Code::Shld_rm16_r16_CL,
        (ZeroCountDoubleShiftOp::Shld, ZeroCountWidth::W32) => Code::Shld_rm32_r32_CL,
        (ZeroCountDoubleShiftOp::Shld, ZeroCountWidth::W64) => Code::Shld_rm64_r64_CL,
        (ZeroCountDoubleShiftOp::Shrd, ZeroCountWidth::W16) => Code::Shrd_rm16_r16_CL,
        (ZeroCountDoubleShiftOp::Shrd, ZeroCountWidth::W32) => Code::Shrd_rm32_r32_CL,
        (ZeroCountDoubleShiftOp::Shrd, ZeroCountWidth::W64) => Code::Shrd_rm64_r64_CL,
        (_, ZeroCountWidth::W8) => unreachable!("double-shift has no 8-bit form"),
    }
}

fn mem_at(base: Register) -> MemoryOperand {
    MemoryOperand::with_base(base)
}

// SIB addressing builder. The encoder/decoder round-trip in build_case
// validates the ModRM/SIB bytes, but the displacement size must still be set
// explicitly: an RBP/R13 base with a zero displacement and displ_size 0 would
// otherwise be read back as RIP-relative, so those force a disp8 of 0.
fn mem_sib(base: Register, index: Register, scale: u32, disp: i32) -> MemoryOperand {
    let base_needs_disp = matches!(base, Register::RBP | Register::R13);
    let disp64 = disp as i64;
    let displ_size = if disp == 0 && !base_needs_disp {
        0
    } else if disp64 >= i8::MIN as i64 && disp64 <= i8::MAX as i64 {
        1
    } else {
        4
    };
    let scale = if index == Register::None { 1 } else { scale };
    MemoryOperand::with_base_index_scale_displ_size(base, index, scale, disp64, displ_size)
}

// Index register pool for SIB forms. RSP (and R12, which shares its encoding
// slot) cannot appear as an index; Register::None selects a base-only/no-index
// form so [base+disp] is also reachable.
fn pick_sib_index(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 14] = [
        Register::RAX,
        Register::RCX,
        Register::RDX,
        Register::RBX,
        Register::RBP,
        Register::RSI,
        Register::RDI,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::R13,
        Register::R14,
        Register::R15,
    ];
    if (rng.next_u32() % 4) == 0 {
        Register::None
    } else {
        pick_from(rng, &REGS)
    }
}

fn pick_sib_scale(rng: &mut dyn RngCore) -> u32 {
    match rng.next_u32() % 4 {
        0 => 1,
        1 => 2,
        2 => 4,
        _ => 8,
    }
}

fn pick_sib_disp(rng: &mut dyn RngCore) -> i32 {
    match rng.next_u32() % 4 {
        0 => 0,
        // Small positive disp8.
        1 => (rng.next_u32() % 0x7f) as i32,
        // Full disp32.
        2 => rng.next_u32() as i32,
        // Small negative disp8 to hit the sign-extended SIB displacement path.
        _ => -((rng.next_u32() % 0x40) as i32) - 1,
    }
}

// Addressing matrix entry point for the memory/fault chains: mostly a plain
// [base] (unchanged behavior), otherwise scaled-index and/or displaced forms.
fn mem_at_or_sib(rng: &mut dyn RngCore, base: Register) -> MemoryOperand {
    if (rng.next_u32() % 3) != 0 {
        return mem_at(base);
    }
    mem_sib(
        base,
        pick_sib_index(rng),
        pick_sib_scale(rng),
        pick_sib_disp(rng),
    )
}

fn pick_from<const N: usize>(rng: &mut dyn RngCore, regs: &[Register; N]) -> Register {
    regs[rng.next_u32() as usize % regs.len()]
}

fn random_imm8_i32(rng: &mut dyn RngCore) -> i32 {
    (rng.next_u32() % 256) as i8 as i32
}

fn random_shift_count(rng: &mut dyn RngCore, width: u32) -> u32 {
    rng.next_u32() % width
}

fn pick_data32_x86(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 5] = [
        Register::EAX,
        Register::ECX,
        Register::EDX,
        Register::EBX,
        Register::EBP,
    ];
    pick_from(rng, &REGS)
}

fn pick_data16_x86(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 5] = [
        Register::AX,
        Register::CX,
        Register::DX,
        Register::BX,
        Register::BP,
    ];
    pick_from(rng, &REGS)
}

fn pick_data8_x86(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 4] = [Register::AL, Register::CL, Register::DL, Register::BL];
    pick_from(rng, &REGS)
}

fn pick_divisor32_x86(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 5] = [
        Register::ECX,
        Register::EBX,
        Register::EBP,
        Register::ESI,
        Register::EDI,
    ];
    pick_from(rng, &REGS)
}

fn pick_data64(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 13] = [
        Register::RAX,
        Register::RCX,
        Register::RDX,
        Register::RBX,
        Register::RBP,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::R12,
        Register::R13,
        Register::R14,
        Register::R15,
    ];
    pick_from(rng, &REGS)
}

fn pick_divisor64(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 11] = [
        Register::RCX,
        Register::RBX,
        Register::RBP,
        Register::RSI,
        Register::RDI,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::R12,
        Register::R13,
    ];
    pick_from(rng, &REGS)
}

fn pick_data8(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 13] = [
        Register::AL,
        Register::CL,
        Register::DL,
        Register::BL,
        Register::BPL,
        Register::R8L,
        Register::R9L,
        Register::R10L,
        Register::R11L,
        Register::R12L,
        Register::R13L,
        Register::R14L,
        Register::R15L,
    ];
    pick_from(rng, &REGS)
}

fn pick_data16(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 13] = [
        Register::AX,
        Register::CX,
        Register::DX,
        Register::BX,
        Register::BP,
        Register::R8W,
        Register::R9W,
        Register::R10W,
        Register::R11W,
        Register::R12W,
        Register::R13W,
        Register::R14W,
        Register::R15W,
    ];
    pick_from(rng, &REGS)
}

fn pick_data32(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 13] = [
        Register::EAX,
        Register::ECX,
        Register::EDX,
        Register::EBX,
        Register::EBP,
        Register::R8D,
        Register::R9D,
        Register::R10D,
        Register::R11D,
        Register::R12D,
        Register::R13D,
        Register::R14D,
        Register::R15D,
    ];
    pick_from(rng, &REGS)
}

fn pick_mem_shift_src64(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 12] = [
        Register::RAX,
        Register::RDX,
        Register::RBX,
        Register::RBP,
        Register::R8,
        Register::R9,
        Register::R10,
        Register::R11,
        Register::R12,
        Register::R13,
        Register::R14,
        Register::R15,
    ];
    pick_from(rng, &REGS)
}

fn pick_mem_shift_src32(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 12] = [
        Register::EAX,
        Register::EDX,
        Register::EBX,
        Register::EBP,
        Register::R8D,
        Register::R9D,
        Register::R10D,
        Register::R11D,
        Register::R12D,
        Register::R13D,
        Register::R14D,
        Register::R15D,
    ];
    pick_from(rng, &REGS)
}

fn pick_mem_shift_src32_x86(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 4] = [Register::EAX, Register::EDX, Register::EBX, Register::EBP];
    pick_from(rng, &REGS)
}

fn pick_mem_shift_src16(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 12] = [
        Register::AX,
        Register::DX,
        Register::BX,
        Register::BP,
        Register::R8W,
        Register::R9W,
        Register::R10W,
        Register::R11W,
        Register::R12W,
        Register::R13W,
        Register::R14W,
        Register::R15W,
    ];
    pick_from(rng, &REGS)
}

fn pick_mem_shift_src16_x86(rng: &mut dyn RngCore) -> Register {
    const REGS: [Register; 4] = [Register::AX, Register::DX, Register::BX, Register::BP];
    pick_from(rng, &REGS)
}

// Sub-width (8/16/32) chain pickers. The 64-bit variants above stay the
// default so existing chains are unchanged; these narrow forms exercise the
// partial-register-write and lazy PF/AF/CF recipes at sub-64-bit width, where
// cross86's flag materialization and sub-register merge tracking have to agree
// with the reference across a whole translated block.
fn chain_width_index(w: AtomicFocusWidth) -> usize {
    match w {
        AtomicFocusWidth::W8 => 0,
        AtomicFocusWidth::W16 => 1,
        AtomicFocusWidth::W32 => 2,
        AtomicFocusWidth::W64 => 3,
    }
}

fn pick_chain_data(rng: &mut dyn RngCore, w: AtomicFocusWidth) -> Register {
    match w {
        AtomicFocusWidth::W8 => pick_data8(rng),
        AtomicFocusWidth::W16 => pick_data16(rng),
        AtomicFocusWidth::W32 => pick_data32(rng),
        AtomicFocusWidth::W64 => pick_data64(rng),
    }
}

const CHAIN_ADD: [Code; 4] = [
    Code::Add_rm8_r8,
    Code::Add_rm16_r16,
    Code::Add_rm32_r32,
    Code::Add_rm64_r64,
];
const CHAIN_SUB: [Code; 4] = [
    Code::Sub_rm8_r8,
    Code::Sub_rm16_r16,
    Code::Sub_rm32_r32,
    Code::Sub_rm64_r64,
];
const CHAIN_CMP: [Code; 4] = [
    Code::Cmp_rm8_r8,
    Code::Cmp_rm16_r16,
    Code::Cmp_rm32_r32,
    Code::Cmp_rm64_r64,
];
const CHAIN_AND: [Code; 4] = [
    Code::And_rm8_r8,
    Code::And_rm16_r16,
    Code::And_rm32_r32,
    Code::And_rm64_r64,
];
const CHAIN_OR: [Code; 4] = [
    Code::Or_rm8_r8,
    Code::Or_rm16_r16,
    Code::Or_rm32_r32,
    Code::Or_rm64_r64,
];
const CHAIN_XOR: [Code; 4] = [
    Code::Xor_rm8_r8,
    Code::Xor_rm16_r16,
    Code::Xor_rm32_r32,
    Code::Xor_rm64_r64,
];
const CHAIN_TEST: [Code; 4] = [
    Code::Test_rm8_r8,
    Code::Test_rm16_r16,
    Code::Test_rm32_r32,
    Code::Test_rm64_r64,
];
const CHAIN_INC: [Code; 4] = [
    Code::Inc_rm8,
    Code::Inc_rm16,
    Code::Inc_rm32,
    Code::Inc_rm64,
];
const CHAIN_DEC: [Code; 4] = [
    Code::Dec_rm8,
    Code::Dec_rm16,
    Code::Dec_rm32,
    Code::Dec_rm64,
];
const CHAIN_NEG: [Code; 4] = [
    Code::Neg_rm8,
    Code::Neg_rm16,
    Code::Neg_rm32,
    Code::Neg_rm64,
];
const CHAIN_NOT: [Code; 4] = [
    Code::Not_rm8,
    Code::Not_rm16,
    Code::Not_rm32,
    Code::Not_rm64,
];
const CHAIN_SHL: [Code; 4] = [
    Code::Shl_rm8_imm8,
    Code::Shl_rm16_imm8,
    Code::Shl_rm32_imm8,
    Code::Shl_rm64_imm8,
];
const CHAIN_ROR: [Code; 4] = [
    Code::Ror_rm8_imm8,
    Code::Ror_rm16_imm8,
    Code::Ror_rm32_imm8,
    Code::Ror_rm64_imm8,
];
const CHAIN_MOV_LOAD: [Code; 4] = [
    Code::Mov_r8_rm8,
    Code::Mov_r16_rm16,
    Code::Mov_r32_rm32,
    Code::Mov_r64_rm64,
];
const CHAIN_MOV_STORE: [Code; 4] = [
    Code::Mov_rm8_r8,
    Code::Mov_rm16_r16,
    Code::Mov_rm32_r32,
    Code::Mov_rm64_r64,
];
const CHAIN_XADD: [Code; 4] = [
    Code::Xadd_rm8_r8,
    Code::Xadd_rm16_r16,
    Code::Xadd_rm32_r32,
    Code::Xadd_rm64_r64,
];

fn random_flag_producer_w(rng: &mut dyn RngCore, w: AtomicFocusWidth) -> Instruction {
    let i = chain_width_index(w);
    let bits = w.bytes() as u32 * 8;
    let a = pick_chain_data(rng, w);
    let b = pick_chain_data(rng, w);
    match rng.next_u32() % 12 {
        0 => Instruction::with2(CHAIN_ADD[i], a, b),
        1 => Instruction::with2(CHAIN_SUB[i], a, b),
        2 => Instruction::with2(CHAIN_CMP[i], a, b),
        3 => Instruction::with2(CHAIN_AND[i], a, b),
        4 => Instruction::with2(CHAIN_OR[i], a, b),
        5 => Instruction::with2(CHAIN_XOR[i], a, b),
        6 => Instruction::with2(CHAIN_TEST[i], a, b),
        7 => Instruction::with1(CHAIN_INC[i], a),
        8 => Instruction::with1(CHAIN_DEC[i], a),
        9 => Instruction::with1(CHAIN_NEG[i], a),
        10 => Instruction::with2(CHAIN_SHL[i], a, 1 + (rng.next_u32() % (bits - 1))),
        _ => Instruction::with2(CHAIN_ROR[i], a, 1 + (rng.next_u32() % (bits - 1))),
    }
    .unwrap_or_default()
}

fn chain_mov_imm(
    rng: &mut dyn RngCore,
    w: AtomicFocusWidth,
    a: Register,
) -> Result<Instruction, IcedError> {
    let i = chain_width_index(w);
    match w {
        AtomicFocusWidth::W64 => Instruction::with2(Code::Mov_r64_imm64, a, rng.next_u64() as i64),
        _ => Instruction::with2(
            [Code::Mov_r8_imm8, Code::Mov_r16_imm16, Code::Mov_r32_imm32][i],
            a,
            rng.next_u32(),
        ),
    }
}

fn chain_xchg(w: AtomicFocusWidth, a: Register, b: Register) -> Result<Instruction, IcedError> {
    let i = chain_width_index(w);
    Instruction::with2(
        [
            Code::Xchg_rm8_r8,
            Code::Xchg_rm16_r16,
            Code::Xchg_rm32_r32,
            Code::Xchg_rm64_r64,
        ][i],
        a,
        b,
    )
}

fn random_flag_preserving_inst_w(rng: &mut dyn RngCore, w: AtomicFocusWidth) -> Instruction {
    let i = chain_width_index(w);
    let a = pick_chain_data(rng, w);
    let b = pick_chain_data(rng, w);
    // movzx/movsx widen from an 8-bit source (need a >=16-bit dest) and bswap
    // has no 8/16-bit form, so each width gets exactly its valid option set.
    match w {
        AtomicFocusWidth::W8 => match rng.next_u32() % 3 {
            0 => Instruction::with2(CHAIN_MOV_LOAD[i], a, b),
            1 => chain_mov_imm(rng, w, a),
            _ => chain_xchg(w, a, b),
        },
        AtomicFocusWidth::W16 => match rng.next_u32() % 5 {
            0 => Instruction::with2(CHAIN_MOV_LOAD[i], a, b),
            1 => chain_mov_imm(rng, w, a),
            2 => Instruction::with2(Code::Movzx_r16_rm8, a, pick_data8(rng)),
            3 => Instruction::with2(Code::Movsx_r16_rm8, a, pick_data8(rng)),
            _ => chain_xchg(w, a, b),
        },
        AtomicFocusWidth::W32 => match rng.next_u32() % 6 {
            0 => Instruction::with2(CHAIN_MOV_LOAD[i], a, b),
            1 => chain_mov_imm(rng, w, a),
            2 => Instruction::with2(Code::Movzx_r32_rm8, a, pick_data8(rng)),
            3 => Instruction::with2(Code::Movsx_r32_rm8, a, pick_data8(rng)),
            4 => chain_xchg(w, a, b),
            _ => Instruction::with1(Code::Bswap_r32, a),
        },
        AtomicFocusWidth::W64 => match rng.next_u32() % 6 {
            0 => Instruction::with2(CHAIN_MOV_LOAD[i], a, b),
            1 => chain_mov_imm(rng, w, a),
            2 => Instruction::with2(Code::Movzx_r64_rm8, a, pick_data8(rng)),
            3 => Instruction::with2(Code::Movsx_r64_rm8, a, pick_data8(rng)),
            4 => chain_xchg(w, a, b),
            _ => Instruction::with1(Code::Bswap_r64, a),
        },
    }
    .unwrap_or_default()
}

fn random_flag_consumer_w(
    rng: &mut dyn RngCore,
    w: AtomicFocusWidth,
    available_features: X86Features,
) -> Instruction {
    let i = chain_width_index(w);
    let cond = match rng.next_u32() % 8 {
        0 => Code::Setb_rm8,
        1 => Code::Setbe_rm8,
        2 => Code::Sete_rm8,
        3 => Code::Setl_rm8,
        4 => Code::Setle_rm8,
        5 => Code::Seto_rm8,
        6 => Code::Sets_rm8,
        _ => Code::Setp_rm8,
    };
    // CMOV has no 8-bit form and ADCX is 64-bit only; narrow widths fall back
    // to SETcc/ADC so a narrow producer always lands on a real consumer.
    let has_adcx = w == AtomicFocusWidth::W64 && available_features.contains(X86Features::ADX);
    let has_cmov = w != AtomicFocusWidth::W8;
    let n = 2 + has_cmov as u32 + has_adcx as u32;
    match rng.next_u32() % n {
        0 => Instruction::with1(cond, pick_data8(rng)),
        1 => Instruction::with2(
            [
                Code::Adc_r8_rm8,
                Code::Adc_r16_rm16,
                Code::Adc_r32_rm32,
                Code::Adc_r64_rm64,
            ][i],
            pick_chain_data(rng, w),
            pick_chain_data(rng, w),
        ),
        2 => Instruction::with2(
            [
                Code::Cmove_r16_rm16,
                Code::Cmove_r32_rm32,
                Code::Cmove_r64_rm64,
            ][i - 1],
            pick_chain_data(rng, w),
            pick_chain_data(rng, w),
        ),
        _ => Instruction::with2(Code::Adcx_r64_rm64, pick_data64(rng), pick_data64(rng)),
    }
    .unwrap_or_default()
}

fn random_valid_memory_inst_w(rng: &mut dyn RngCore, w: AtomicFocusWidth) -> Instruction {
    let mem = mem_at(VALID_MEM_BASE_REG);
    random_valid_memory_inst_mem(rng, w, mem)
}

fn random_valid_memory_inst_mem(
    rng: &mut dyn RngCore,
    w: AtomicFocusWidth,
    mem: MemoryOperand,
) -> Instruction {
    let i = chain_width_index(w);
    let reg = pick_chain_data(rng, w);
    match rng.next_u32() % 8 {
        0 => Instruction::with2(CHAIN_MOV_LOAD[i], reg, mem),
        1 => Instruction::with2(CHAIN_MOV_STORE[i], mem, reg),
        2 => Instruction::with2(CHAIN_ADD[i], mem, reg),
        3 => Instruction::with2(CHAIN_SUB[i], mem, reg),
        4 => Instruction::with2(CHAIN_CMP[i], mem, reg),
        5 => Instruction::with2(CHAIN_TEST[i], mem, reg),
        6 => Instruction::with1(CHAIN_NEG[i], mem),
        _ => Instruction::with1(CHAIN_NOT[i], mem),
    }
    .unwrap_or_default()
}

fn random_committing_memory_inst_w(
    rng: &mut dyn RngCore,
    w: AtomicFocusWidth,
    base: Register,
) -> Instruction {
    let mem = mem_at_or_sib(rng, base);
    random_committing_memory_inst_mem(rng, w, mem)
}

fn random_committing_memory_inst_mem(
    rng: &mut dyn RngCore,
    w: AtomicFocusWidth,
    mem: MemoryOperand,
) -> Instruction {
    let i = chain_width_index(w);
    let reg = pick_chain_data(rng, w);
    // btc has no 8-bit form, so the immediate bit-test is only offered at
    // >=16-bit width (its bit index is taken mod the operand size).
    let has_bt = w != AtomicFocusWidth::W8;
    let n = 11 + has_bt as u32;
    let inst = match rng.next_u32() % n {
        0 => Instruction::with2(CHAIN_MOV_STORE[i], mem, reg),
        1 => return lock_mem_rmw_w(rng, CHAIN_ADD[i], w, mem),
        2 => return lock_mem_rmw_w(rng, CHAIN_SUB[i], w, mem),
        3 => return lock_mem_rmw_w(rng, CHAIN_AND[i], w, mem),
        4 => return lock_mem_rmw_w(rng, CHAIN_OR[i], w, mem),
        5 => return lock_mem_rmw_w(rng, CHAIN_XOR[i], w, mem),
        6 => return lock_mem_rmw_w(rng, CHAIN_XADD[i], w, mem),
        7 => return lock_mem_rmw1_w(rng, CHAIN_INC[i], mem),
        8 => return lock_mem_rmw1_w(rng, CHAIN_DEC[i], mem),
        9 => Instruction::with1(CHAIN_NEG[i], mem),
        10 => Instruction::with1(CHAIN_NOT[i], mem),
        _ => return lock_mem_bt_w(rng, w, mem),
    }
    .unwrap_or_default();
    inst
}

fn lock_mem_rmw_w(
    rng: &mut dyn RngCore,
    c: Code,
    w: AtomicFocusWidth,
    mem: MemoryOperand,
) -> Instruction {
    let mut inst = Instruction::with2(c, mem, pick_chain_data(rng, w)).unwrap_or_default();
    inst.set_has_lock_prefix(true);
    inst
}

fn lock_mem_rmw1_w(rng: &mut dyn RngCore, c: Code, mem: MemoryOperand) -> Instruction {
    let _ = rng;
    let mut inst = Instruction::with1(c, mem).unwrap_or_default();
    inst.set_has_lock_prefix(true);
    inst
}

fn lock_mem_bt_w(rng: &mut dyn RngCore, w: AtomicFocusWidth, mem: MemoryOperand) -> Instruction {
    let c = match w {
        AtomicFocusWidth::W16 => Code::Btc_rm16_imm8,
        AtomicFocusWidth::W32 => Code::Btc_rm32_imm8,
        _ => Code::Btc_rm64_imm8,
    };
    let bits = w.bytes() as u32 * 8;
    let bit = (rng.next_u32() % bits) as i32;
    let mut inst = Instruction::with2(c, mem, bit).unwrap_or_default();
    inst.set_has_lock_prefix(true);
    inst
}

fn random_straight_line_inst(rng: &mut dyn RngCore) -> Instruction {
    if (rng.next_u32() & 1) == 0 {
        random_flag_producer(rng)
    } else {
        random_flag_preserving_inst(rng)
    }
}

fn random_flag_producer(rng: &mut dyn RngCore) -> Instruction {
    match rng.next_u32() % 12 {
        0 => Instruction::with2(Code::Add_rm64_r64, pick_data64(rng), pick_data64(rng)),
        1 => Instruction::with2(Code::Sub_rm64_r64, pick_data64(rng), pick_data64(rng)),
        2 => Instruction::with2(Code::Cmp_rm64_r64, pick_data64(rng), pick_data64(rng)),
        3 => Instruction::with2(Code::And_rm64_r64, pick_data64(rng), pick_data64(rng)),
        4 => Instruction::with2(Code::Or_rm64_r64, pick_data64(rng), pick_data64(rng)),
        5 => Instruction::with2(Code::Xor_rm64_r64, pick_data64(rng), pick_data64(rng)),
        6 => Instruction::with2(Code::Test_rm64_r64, pick_data64(rng), pick_data64(rng)),
        7 => Instruction::with1(Code::Inc_rm64, pick_data64(rng)),
        8 => Instruction::with1(Code::Dec_rm64, pick_data64(rng)),
        9 => Instruction::with1(Code::Neg_rm64, pick_data64(rng)),
        10 => Instruction::with2(
            Code::Shl_rm64_imm8,
            pick_data64(rng),
            1 + (rng.next_u32() % 63),
        ),
        _ => Instruction::with2(
            Code::Ror_rm64_imm8,
            pick_data64(rng),
            1 + (rng.next_u32() % 63),
        ),
    }
    .unwrap_or_default()
}

fn random_flag_preserving_inst(rng: &mut dyn RngCore) -> Instruction {
    match rng.next_u32() % 6 {
        0 => Instruction::with2(Code::Mov_r64_rm64, pick_data64(rng), pick_data64(rng)),
        1 => Instruction::with2(Code::Mov_r64_imm64, pick_data64(rng), rng.next_u64() as i64),
        2 => Instruction::with2(Code::Movzx_r64_rm8, pick_data64(rng), pick_data8(rng)),
        3 => Instruction::with2(Code::Movsx_r64_rm8, pick_data64(rng), pick_data8(rng)),
        4 => Instruction::with2(Code::Xchg_rm64_r64, pick_data64(rng), pick_data64(rng)),
        _ => Instruction::with1(Code::Bswap_r64, pick_data64(rng)),
    }
    .unwrap_or_default()
}

fn random_flag_consumer(rng: &mut dyn RngCore, available_features: X86Features) -> Instruction {
    let cond = match rng.next_u32() % 8 {
        0 => Code::Setb_rm8,
        1 => Code::Setbe_rm8,
        2 => Code::Sete_rm8,
        3 => Code::Setl_rm8,
        4 => Code::Setle_rm8,
        5 => Code::Seto_rm8,
        6 => Code::Sets_rm8,
        _ => Code::Setp_rm8,
    };

    match rng.next_u32()
        % if available_features.contains(X86Features::ADX) {
            4
        } else {
            2
        } {
        0 => Instruction::with1(cond, pick_data8(rng)),
        1 => Instruction::with2(Code::Cmove_r64_rm64, pick_data64(rng), pick_data64(rng)),
        2 => Instruction::with2(Code::Adc_r64_rm64, pick_data64(rng), pick_data64(rng)),
        _ => Instruction::with2(Code::Adcx_r64_rm64, pick_data64(rng), pick_data64(rng)),
    }
    .unwrap_or_default()
}

fn random_valid_memory_inst(rng: &mut dyn RngCore) -> Instruction {
    let mem = mem_at(VALID_MEM_BASE_REG);
    match rng.next_u32() % 8 {
        0 => Instruction::with2(Code::Mov_r64_rm64, pick_data64(rng), mem),
        1 => Instruction::with2(Code::Mov_rm64_r64, mem, pick_data64(rng)),
        2 => Instruction::with2(Code::Add_rm64_r64, mem, pick_data64(rng)),
        3 => Instruction::with2(Code::Sub_rm64_r64, mem, pick_data64(rng)),
        4 => Instruction::with2(Code::Cmp_rm64_r64, mem, pick_data64(rng)),
        5 => Instruction::with2(Code::Test_rm64_r64, mem, pick_data64(rng)),
        6 => Instruction::with1(Code::Neg_rm64, mem),
        _ => Instruction::with1(Code::Not_rm64, mem),
    }
    .unwrap_or_default()
}

fn random_committing_valid_memory_inst(rng: &mut dyn RngCore) -> Instruction {
    random_committing_memory_inst_mem(rng, AtomicFocusWidth::W64, mem_at(VALID_MEM_BASE_REG))
}

fn random_faulting_write_memory_inst(rng: &mut dyn RngCore) -> Instruction {
    random_committing_memory_inst(rng, FAULT_MEM_BASE_REG)
}

fn random_committing_memory_inst(rng: &mut dyn RngCore, base: Register) -> Instruction {
    // On the read-only (faulting) base the store faults, so the flag state
    // that survives to the guest handler is the committed prefix's, not this
    // instruction's. LOCK arithmetic RMWs lower to an ll/sc or LSE atomic and
    // must recompute flags only after the (faulting) atomic access; covering
    // them here — including the bit-test family — is what turns the
    // read-only-page fault chain into a check for that recovery.
    let mem = mem_at_or_sib(rng, base);
    let inst = match rng.next_u32() % 12 {
        0 => Instruction::with2(Code::Mov_rm64_r64, mem, pick_data64(rng)),
        1 => return lock_mem_rmw(rng, Code::Add_rm64_r64, mem),
        2 => return lock_mem_rmw(rng, Code::Sub_rm64_r64, mem),
        3 => return lock_mem_rmw(rng, Code::And_rm64_r64, mem),
        4 => return lock_mem_rmw(rng, Code::Or_rm64_r64, mem),
        5 => return lock_mem_rmw(rng, Code::Xor_rm64_r64, mem),
        6 => return lock_mem_rmw(rng, Code::Xadd_rm64_r64, mem),
        7 => return lock_mem_rmw1(rng, Code::Inc_rm64, mem),
        8 => return lock_mem_rmw1(rng, Code::Dec_rm64, mem),
        9 => return lock_mem_bt(rng, Code::Btc_rm64_imm8, mem),
        10 => Instruction::with1(Code::Neg_rm64, mem),
        _ => Instruction::with1(Code::Not_rm64, mem),
    }
    .unwrap_or_default();
    inst
}

fn lock_mem_rmw(rng: &mut dyn RngCore, c: Code, mem: MemoryOperand) -> Instruction {
    let mut inst = Instruction::with2(c, mem, pick_data64(rng)).unwrap_or_default();
    inst.set_has_lock_prefix(true);
    inst
}

fn lock_mem_rmw1(rng: &mut dyn RngCore, c: Code, mem: MemoryOperand) -> Instruction {
    let _ = rng;
    let mut inst = Instruction::with1(c, mem).unwrap_or_default();
    inst.set_has_lock_prefix(true);
    inst
}

fn lock_mem_bt(rng: &mut dyn RngCore, c: Code, mem: MemoryOperand) -> Instruction {
    // Immediate bit index: the offset is taken modulo the operand size, so
    // the access stays within the addressed 8 bytes. A register bit index is
    // a full signed memory offset and would compute an unrelated address.
    let bit = (rng.next_u32() % 64) as i32;
    let mut inst = Instruction::with2(c, mem, bit).unwrap_or_default();
    inst.set_has_lock_prefix(true);
    inst
}

fn random_fault_prefix_inst(rng: &mut dyn RngCore) -> Instruction {
    if (rng.next_u32() & 1) == 0 {
        random_flag_producer(rng)
    } else {
        random_flag_preserving_inst(rng)
    }
}

fn random_faulting_memory_inst(rng: &mut dyn RngCore) -> Instruction {
    let mem = mem_at_or_sib(rng, FAULT_MEM_BASE_REG);
    match rng.next_u32() % 5 {
        0 => Instruction::with2(Code::Mov_r64_rm64, pick_data64(rng), mem),
        1 => Instruction::with2(Code::Mov_rm64_r64, mem, pick_data64(rng)),
        2 => Instruction::with2(Code::Add_rm64_r64, mem, pick_data64(rng)),
        3 => Instruction::with2(Code::Cmp_rm64_r64, mem, pick_data64(rng)),
        _ => Instruction::with1(Code::Neg_rm64, mem),
    }
    .unwrap_or_default()
}

fn random_committing_valid_memory_inst_w(
    rng: &mut dyn RngCore,
    w: AtomicFocusWidth,
) -> Instruction {
    random_committing_memory_inst_mem(rng, w, mem_at(VALID_MEM_BASE_REG))
}

fn random_faulting_write_memory_inst_w(rng: &mut dyn RngCore, w: AtomicFocusWidth) -> Instruction {
    random_committing_memory_inst_w(rng, w, FAULT_MEM_BASE_REG)
}

fn random_faulting_memory_inst_w(rng: &mut dyn RngCore, w: AtomicFocusWidth) -> Instruction {
    let i = chain_width_index(w);
    let mem = mem_at_or_sib(rng, FAULT_MEM_BASE_REG);
    let reg = pick_chain_data(rng, w);
    match rng.next_u32() % 5 {
        0 => Instruction::with2(CHAIN_MOV_LOAD[i], reg, mem),
        1 => Instruction::with2(CHAIN_MOV_STORE[i], mem, reg),
        2 => Instruction::with2(CHAIN_ADD[i], mem, reg),
        3 => Instruction::with2(CHAIN_CMP[i], mem, reg),
        _ => Instruction::with1(CHAIN_NEG[i], mem),
    }
    .unwrap_or_default()
}

fn random_straight_line_inst_x86(rng: &mut dyn RngCore) -> Instruction {
    if (rng.next_u32() & 1) == 0 {
        random_flag_producer_x86(rng)
    } else {
        random_flag_preserving_inst_x86(rng)
    }
}

fn random_flag_producer_x86(rng: &mut dyn RngCore) -> Instruction {
    match rng.next_u32() % 12 {
        0 => Instruction::with2(
            Code::Add_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        1 => Instruction::with2(
            Code::Sub_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        2 => Instruction::with2(
            Code::Cmp_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        3 => Instruction::with2(
            Code::And_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        4 => Instruction::with2(
            Code::Or_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        5 => Instruction::with2(
            Code::Xor_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        6 => Instruction::with2(
            Code::Test_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        7 => Instruction::with1(Code::Inc_rm32, pick_data32_x86(rng)),
        8 => Instruction::with1(Code::Dec_rm32, pick_data32_x86(rng)),
        9 => Instruction::with1(Code::Neg_rm32, pick_data32_x86(rng)),
        10 => Instruction::with2(
            Code::Shl_rm32_imm8,
            pick_data32_x86(rng),
            1 + (rng.next_u32() % 31),
        ),
        _ => Instruction::with2(
            Code::Ror_rm32_imm8,
            pick_data32_x86(rng),
            1 + (rng.next_u32() % 31),
        ),
    }
    .unwrap_or_default()
}

fn random_flag_preserving_inst_x86(rng: &mut dyn RngCore) -> Instruction {
    match rng.next_u32() % 6 {
        0 => Instruction::with2(
            Code::Mov_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        1 => Instruction::with2(Code::Mov_r32_imm32, pick_data32_x86(rng), rng.next_u32()),
        2 => Instruction::with2(
            Code::Movzx_r32_rm8,
            pick_data32_x86(rng),
            pick_data8_x86(rng),
        ),
        3 => Instruction::with2(
            Code::Movsx_r32_rm8,
            pick_data32_x86(rng),
            pick_data8_x86(rng),
        ),
        4 => Instruction::with2(
            Code::Xchg_rm32_r32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        _ => Instruction::with1(Code::Bswap_r32, pick_data32_x86(rng)),
    }
    .unwrap_or_default()
}

fn random_flag_consumer_x86(rng: &mut dyn RngCore, available_features: X86Features) -> Instruction {
    let cond = match rng.next_u32() % 8 {
        0 => Code::Setb_rm8,
        1 => Code::Setbe_rm8,
        2 => Code::Sete_rm8,
        3 => Code::Setl_rm8,
        4 => Code::Setle_rm8,
        5 => Code::Seto_rm8,
        6 => Code::Sets_rm8,
        _ => Code::Setp_rm8,
    };

    match rng.next_u32()
        % if available_features.contains(X86Features::ADX) {
            4
        } else {
            3
        } {
        0 => Instruction::with1(cond, pick_data8_x86(rng)),
        1 => Instruction::with2(
            Code::Cmove_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        2 => Instruction::with2(
            Code::Adc_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
        _ => Instruction::with2(
            Code::Adcx_r32_rm32,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        ),
    }
    .unwrap_or_default()
}

fn random_valid_memory_inst_x86(rng: &mut dyn RngCore) -> Instruction {
    let mem = mem_at(valid_mem_base_reg(GuestMode::X86));
    match rng.next_u32() % 8 {
        0 => Instruction::with2(Code::Mov_r32_rm32, pick_data32_x86(rng), mem),
        1 => Instruction::with2(Code::Mov_rm32_r32, mem, pick_data32_x86(rng)),
        2 => Instruction::with2(Code::Add_rm32_r32, mem, pick_data32_x86(rng)),
        3 => Instruction::with2(Code::Sub_rm32_r32, mem, pick_data32_x86(rng)),
        4 => Instruction::with2(Code::Cmp_rm32_r32, mem, pick_data32_x86(rng)),
        5 => Instruction::with2(Code::Test_rm32_r32, mem, pick_data32_x86(rng)),
        6 => Instruction::with1(Code::Neg_rm32, mem),
        _ => Instruction::with1(Code::Not_rm32, mem),
    }
    .unwrap_or_default()
}

fn random_committing_valid_memory_inst_x86(rng: &mut dyn RngCore) -> Instruction {
    random_committing_memory_inst_x86(rng, valid_mem_base_reg(GuestMode::X86))
}

fn random_faulting_write_memory_inst_x86(rng: &mut dyn RngCore) -> Instruction {
    random_committing_memory_inst_x86(rng, fault_mem_base_reg(GuestMode::X86))
}

fn random_committing_memory_inst_x86(rng: &mut dyn RngCore, base: Register) -> Instruction {
    let mem = mem_at(base);
    match rng.next_u32() % 5 {
        0 => Instruction::with2(Code::Mov_rm32_r32, mem, pick_data32_x86(rng)),
        1 => Instruction::with2(Code::Add_rm32_r32, mem, pick_data32_x86(rng)),
        2 => Instruction::with2(Code::Sub_rm32_r32, mem, pick_data32_x86(rng)),
        3 => Instruction::with1(Code::Neg_rm32, mem),
        _ => Instruction::with1(Code::Not_rm32, mem),
    }
    .unwrap_or_default()
}

fn random_fault_prefix_inst_x86(rng: &mut dyn RngCore) -> Instruction {
    if (rng.next_u32() & 1) == 0 {
        random_flag_producer_x86(rng)
    } else {
        random_flag_preserving_inst_x86(rng)
    }
}

fn random_faulting_memory_inst_x86(rng: &mut dyn RngCore) -> Instruction {
    let mem = mem_at(fault_mem_base_reg(GuestMode::X86));
    match rng.next_u32() % 5 {
        0 => Instruction::with2(Code::Mov_r32_rm32, pick_data32_x86(rng), mem),
        1 => Instruction::with2(Code::Mov_rm32_r32, mem, pick_data32_x86(rng)),
        2 => Instruction::with2(Code::Add_rm32_r32, mem, pick_data32_x86(rng)),
        3 => Instruction::with2(Code::Cmp_rm32_r32, mem, pick_data32_x86(rng)),
        _ => Instruction::with1(Code::Neg_rm32, mem),
    }
    .unwrap_or_default()
}

// --- Register pools (exclude RSP to avoid clobbering stack pointer) ---

const SAFE_GPRS_64: [Register; 15] = [
    Register::RAX,
    Register::RCX,
    Register::RDX,
    Register::RBX,
    Register::RBP,
    Register::RSI,
    Register::RDI,
    Register::R8,
    Register::R9,
    Register::R10,
    Register::R11,
    Register::R12,
    Register::R13,
    Register::R14,
    Register::R15,
];
const SAFE_GPRS_32: [Register; 15] = [
    Register::EAX,
    Register::ECX,
    Register::EDX,
    Register::EBX,
    Register::EBP,
    Register::ESI,
    Register::EDI,
    Register::R8D,
    Register::R9D,
    Register::R10D,
    Register::R11D,
    Register::R12D,
    Register::R13D,
    Register::R14D,
    Register::R15D,
];
const SAFE_GPRS_16: [Register; 15] = [
    Register::AX,
    Register::CX,
    Register::DX,
    Register::BX,
    Register::BP,
    Register::SI,
    Register::DI,
    Register::R8W,
    Register::R9W,
    Register::R10W,
    Register::R11W,
    Register::R12W,
    Register::R13W,
    Register::R14W,
    Register::R15W,
];
const SAFE_GPRS_8: [Register; 15] = [
    Register::AL,
    Register::CL,
    Register::DL,
    Register::BL,
    Register::BPL,
    Register::SIL,
    Register::DIL,
    Register::R8L,
    Register::R9L,
    Register::R10L,
    Register::R11L,
    Register::R12L,
    Register::R13L,
    Register::R14L,
    Register::R15L,
];
const ALL_GPRS_8: [Register; 16] = [
    Register::AL,
    Register::CL,
    Register::DL,
    Register::BL,
    Register::SPL,
    Register::BPL,
    Register::SIL,
    Register::DIL,
    Register::R8L,
    Register::R9L,
    Register::R10L,
    Register::R11L,
    Register::R12L,
    Register::R13L,
    Register::R14L,
    Register::R15L,
];
const INDEXED_R8_RM8_DST_REGS: [Register; 13] = [
    Register::CL,
    Register::DL,
    Register::BL,
    Register::BPL,
    Register::SIL,
    Register::R8L,
    Register::R9L,
    Register::R10L,
    Register::R11L,
    Register::R12L,
    Register::R13L,
    Register::R14L,
    Register::R15L,
];
const ALL_GPRS_16: [Register; 16] = [
    Register::AX,
    Register::CX,
    Register::DX,
    Register::BX,
    Register::SP,
    Register::BP,
    Register::SI,
    Register::DI,
    Register::R8W,
    Register::R9W,
    Register::R10W,
    Register::R11W,
    Register::R12W,
    Register::R13W,
    Register::R14W,
    Register::R15W,
];

fn pick64(rng: &mut dyn RngCore) -> Register {
    SAFE_GPRS_64[rng.next_u32() as usize % SAFE_GPRS_64.len()]
}
fn pick32(rng: &mut dyn RngCore) -> Register {
    SAFE_GPRS_32[rng.next_u32() as usize % SAFE_GPRS_32.len()]
}
fn pick16(rng: &mut dyn RngCore) -> Register {
    SAFE_GPRS_16[rng.next_u32() as usize % SAFE_GPRS_16.len()]
}
fn pick8(rng: &mut dyn RngCore) -> Register {
    SAFE_GPRS_8[rng.next_u32() as usize % SAFE_GPRS_8.len()]
}
fn pick_xmm(rng: &mut dyn RngCore) -> Register {
    match rng.next_u32() % 4 {
        0 => Register::XMM0,
        1 => Register::XMM1,
        2 => Register::XMM2,
        _ => Register::XMM3,
    }
}

fn pick_ymm(rng: &mut dyn RngCore) -> Register {
    match rng.next_u32() % 4 {
        0 => Register::YMM0,
        1 => Register::YMM1,
        2 => Register::YMM2,
        _ => Register::YMM3,
    }
}

fn random_sse_compare_predicate(rng: &mut dyn RngCore) -> i32 {
    (rng.next_u32() % 8) as i32
}

fn random_imm8_choice(rng: &mut dyn RngCore, choices: &[i32]) -> i32 {
    choices[rng.next_u32() as usize % choices.len()]
}

fn random_sha1rnds4_canonical_imm8(rng: &mut dyn RngCore) -> i32 {
    random_imm8_choice(rng, SHA1RNDS4_CANONICAL_IMM8S)
}

fn random_sha1rnds4_noncanonical_imm8(rng: &mut dyn RngCore) -> i32 {
    random_imm8_choice(rng, SHA1RNDS4_NONCANONICAL_IMM8S)
}

fn random_sha1rnds4_imm8(rng: &mut dyn RngCore) -> i32 {
    if rng.next_u32() & 1 == 0 {
        random_sha1rnds4_canonical_imm8(rng)
    } else {
        random_sha1rnds4_noncanonical_imm8(rng)
    }
}

fn random_pclmulqdq_canonical_imm8(rng: &mut dyn RngCore) -> i32 {
    random_imm8_choice(rng, PCLMULQDQ_CANONICAL_IMM8S)
}

fn random_pclmulqdq_noncanonical_imm8(rng: &mut dyn RngCore) -> i32 {
    random_imm8_choice(rng, PCLMULQDQ_NONCANONICAL_IMM8S)
}

fn random_pclmulqdq_imm8(rng: &mut dyn RngCore) -> i32 {
    if rng.next_u32() & 1 == 0 {
        random_pclmulqdq_canonical_imm8(rng)
    } else {
        random_pclmulqdq_noncanonical_imm8(rng)
    }
}

fn random_aeskeygenassist_imm8(rng: &mut dyn RngCore) -> i32 {
    (rng.next_u32() & 0xff) as i32
}

fn build_legacy_sse_binary_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), pick_xmm(rng)).ok()
}

fn build_legacy_sse_binary_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_legacy_sse_compare_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_xmm(rng),
        pick_xmm(rng),
        random_sse_compare_predicate(rng),
    )
    .ok()
}

fn build_sha1rnds4_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(c, pick_xmm(rng), pick_xmm(rng), random_sha1rnds4_imm8(rng)).ok()
}

fn build_sha1rnds4_noncanonical_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_xmm(rng),
        pick_xmm(rng),
        random_sha1rnds4_noncanonical_imm8(rng),
    )
    .ok()
}

fn build_sha1rnds4_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_xmm(rng),
        MemoryOperand::with_base(mem_base),
        random_sha1rnds4_imm8(rng),
    )
    .ok()
}

fn build_sha1rnds4_mem_noncanonical_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_xmm(rng),
        MemoryOperand::with_base(mem_base),
        random_sha1rnds4_noncanonical_imm8(rng),
    )
    .ok()
}

fn build_pclmulqdq_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(c, pick_xmm(rng), pick_xmm(rng), random_pclmulqdq_imm8(rng)).ok()
}

fn build_pclmulqdq_noncanonical_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_xmm(rng),
        pick_xmm(rng),
        random_pclmulqdq_noncanonical_imm8(rng),
    )
    .ok()
}

fn build_pclmulqdq_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_xmm(rng),
        MemoryOperand::with_base(mem_base),
        random_pclmulqdq_imm8(rng),
    )
    .ok()
}

fn build_pclmulqdq_mem_noncanonical_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_xmm(rng),
        MemoryOperand::with_base(mem_base),
        random_pclmulqdq_noncanonical_imm8(rng),
    )
    .ok()
}

fn build_aeskeygenassist_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_xmm(rng),
        pick_xmm(rng),
        random_aeskeygenassist_imm8(rng),
    )
    .ok()
}

fn build_aeskeygenassist_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_xmm(rng),
        MemoryOperand::with_base(mem_base),
        random_aeskeygenassist_imm8(rng),
    )
    .ok()
}

fn build_avx256_unary_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick_ymm(rng), pick_ymm(rng)).ok()
}

fn build_avx256_unary_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_ymm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx256_binary_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(c, pick_ymm(rng), pick_ymm(rng), pick_ymm(rng)).ok()
}

fn build_avx256_binary_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_ymm(rng),
        pick_ymm(rng),
        MemoryOperand::with_base(mem_base),
    )
    .ok()
}

fn build_avx128_binary_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(c, pick_xmm(rng), pick_xmm(rng), pick_xmm(rng)).ok()
}

fn build_avx128_binary_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_xmm(rng),
        pick_xmm(rng),
        MemoryOperand::with_base(mem_base),
    )
    .ok()
}

fn build_avx128_blend_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with4(
        c,
        pick_xmm(rng),
        pick_xmm(rng),
        pick_xmm(rng),
        rng.next_u32() as i32,
    )
    .ok()
}

fn build_avx128_blend_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with4(
        c,
        pick_xmm(rng),
        pick_xmm(rng),
        MemoryOperand::with_base(mem_base),
        rng.next_u32() as i32,
    )
    .ok()
}

fn build_avx128_blendv_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with4(
        c,
        pick_xmm(rng),
        pick_xmm(rng),
        pick_xmm(rng),
        pick_xmm(rng),
    )
    .ok()
}

fn build_avx128_blendv_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with4(
        c,
        pick_xmm(rng),
        pick_xmm(rng),
        MemoryOperand::with_base(mem_base),
        pick_xmm(rng),
    )
    .ok()
}

fn build_avx256_imm8_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(c, pick_ymm(rng), pick_ymm(rng), rng.next_u32() as i32).ok()
}

fn build_avx256_imm8_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_ymm(rng),
        MemoryOperand::with_base(mem_base),
        rng.next_u32() as i32,
    )
    .ok()
}

fn build_avx128_reg_imm8_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(c, pick_xmm(rng), pick_xmm(rng), rng.next_u32() as i32).ok()
}

fn build_avx256_xmm_binary_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(c, pick_ymm(rng), pick_ymm(rng), pick_xmm(rng)).ok()
}

fn build_avx256_xmm_binary_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with3(
        c,
        pick_ymm(rng),
        pick_ymm(rng),
        MemoryOperand::with_base(mem_base),
    )
    .ok()
}

fn build_avx256_blend_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with4(
        c,
        pick_ymm(rng),
        pick_ymm(rng),
        pick_ymm(rng),
        rng.next_u32() as i32,
    )
    .ok()
}

fn build_avx256_blend_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with4(
        c,
        pick_ymm(rng),
        pick_ymm(rng),
        MemoryOperand::with_base(mem_base),
        rng.next_u32() as i32,
    )
    .ok()
}

fn build_avx256_blendv_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with4(
        c,
        pick_ymm(rng),
        pick_ymm(rng),
        pick_ymm(rng),
        pick_ymm(rng),
    )
    .ok()
}

fn build_avx256_blendv_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with4(
        c,
        pick_ymm(rng),
        pick_ymm(rng),
        MemoryOperand::with_base(mem_base),
        pick_ymm(rng),
    )
    .ok()
}

fn build_avx_xmm_r32_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), pick32(rng)).ok()
}

fn build_avx_xmm_m32_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx_xmm_xmm_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), pick_xmm(rng)).ok()
}

fn build_avx_xmm_r64_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), pick64(rng)).ok()
}

fn build_avx_xmm_m64_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx_xmm_m16_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx_xmm_m8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx_xmm_xmm_r32m16_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            pick32(rng),
            rng.next_u32() as i32,
        )
        .ok()
    } else {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            MemoryOperand::with_base(mem_base),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_xmm_xmm_r64m16_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            pick64(rng),
            rng.next_u32() as i32,
        )
        .ok()
    } else {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            MemoryOperand::with_base(mem_base),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_r32_xmm_imm8_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(c, pick32(rng), pick_xmm(rng), rng.next_u32() as i32).ok()
}

fn build_avx_r64_xmm_imm8_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with3(c, pick64(rng), pick_xmm(rng), rng.next_u32() as i32).ok()
}

fn build_avx_r32m8_xmm_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with3(c, pick32(rng), pick_xmm(rng), rng.next_u32() as i32).ok()
    } else {
        Instruction::with3(
            c,
            MemoryOperand::with_base(mem_base),
            pick_xmm(rng),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_r64m8_xmm_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with3(c, pick64(rng), pick_xmm(rng), rng.next_u32() as i32).ok()
    } else {
        Instruction::with3(
            c,
            MemoryOperand::with_base(mem_base),
            pick_xmm(rng),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_r32m16_xmm_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with3(c, pick32(rng), pick_xmm(rng), rng.next_u32() as i32).ok()
    } else {
        Instruction::with3(
            c,
            MemoryOperand::with_base(mem_base),
            pick_xmm(rng),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_r64m16_xmm_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with3(c, pick64(rng), pick_xmm(rng), rng.next_u32() as i32).ok()
    } else {
        Instruction::with3(
            c,
            MemoryOperand::with_base(mem_base),
            pick_xmm(rng),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_rm32_xmm_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with3(c, pick32(rng), pick_xmm(rng), rng.next_u32() as i32).ok()
    } else {
        Instruction::with3(
            c,
            MemoryOperand::with_base(mem_base),
            pick_xmm(rng),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_r64m32_xmm_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with3(c, pick64(rng), pick_xmm(rng), rng.next_u32() as i32).ok()
    } else {
        Instruction::with3(
            c,
            MemoryOperand::with_base(mem_base),
            pick_xmm(rng),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_xmm_xmm_r32m8_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            pick32(rng),
            rng.next_u32() as i32,
        )
        .ok()
    } else {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            MemoryOperand::with_base(mem_base),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_xmm_xmm_r64m8_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            pick64(rng),
            rng.next_u32() as i32,
        )
        .ok()
    } else {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            MemoryOperand::with_base(mem_base),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_xmm_xmm_xmmm32_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            pick_xmm(rng),
            rng.next_u32() as i32,
        )
        .ok()
    } else {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            MemoryOperand::with_base(mem_base),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_xmm_xmm_rm32_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            pick32(rng),
            rng.next_u32() as i32,
        )
        .ok()
    } else {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            MemoryOperand::with_base(mem_base),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_xmm_xmm_rm64_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            pick64(rng),
            rng.next_u32() as i32,
        )
        .ok()
    } else {
        Instruction::with4(
            c,
            pick_xmm(rng),
            pick_xmm(rng),
            MemoryOperand::with_base(mem_base),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_ymm_ymm_xmmm128_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with4(
            c,
            pick_ymm(rng),
            pick_ymm(rng),
            pick_xmm(rng),
            rng.next_u32() as i32,
        )
        .ok()
    } else {
        Instruction::with4(
            c,
            pick_ymm(rng),
            pick_ymm(rng),
            MemoryOperand::with_base(mem_base),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_xmmm128_ymm_imm8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    if rng.next_u32() & 1 == 0 {
        Instruction::with3(c, pick_xmm(rng), pick_ymm(rng), rng.next_u32() as i32).ok()
    } else {
        Instruction::with3(
            c,
            MemoryOperand::with_base(mem_base),
            pick_ymm(rng),
            rng.next_u32() as i32,
        )
        .ok()
    }
}

fn build_avx_ymm_xmm_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick_ymm(rng), pick_xmm(rng)).ok()
}

fn build_avx_ymm_mem_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_ymm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx_ymm_m16_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_ymm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx_ymm_m8_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_ymm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx_xmm_ymm_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), pick_ymm(rng)).ok()
}

fn build_avx_xmm_mem256_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx_r32_xmm_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick32(rng), pick_xmm(rng)).ok()
}

fn build_avx_m32_xmm_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, MemoryOperand::with_base(mem_base), pick_xmm(rng)).ok()
}

fn build_avx_r64_xmm_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick64(rng), pick_xmm(rng)).ok()
}

fn build_avx_m64_xmm_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, MemoryOperand::with_base(mem_base), pick_xmm(rng)).ok()
}

fn build_avx_r32_ymm_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick32(rng), pick_ymm(rng)).ok()
}

fn build_avx_r64_ymm_inst(rng: &mut dyn RngCore, c: Code) -> Option<Instruction> {
    Instruction::with2(c, pick64(rng), pick_ymm(rng)).ok()
}

fn build_avx_xmm_m128_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_xmm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx_ymm_m256_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, pick_ymm(rng), MemoryOperand::with_base(mem_base)).ok()
}

fn build_avx_m128_xmm_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, MemoryOperand::with_base(mem_base), pick_xmm(rng)).ok()
}

fn build_avx_m256_ymm_inst(
    rng: &mut dyn RngCore,
    c: Code,
    mem_base: Register,
) -> Option<Instruction> {
    Instruction::with2(c, MemoryOperand::with_base(mem_base), pick_ymm(rng)).ok()
}

type Builder = fn(&mut dyn RngCore, Code) -> Instruction;

fn push_if(
    templates: &mut Vec<(Code, Builder)>,
    available_features: X86Features,
    code: Code,
    builder: Builder,
    required_features: X86Features,
) {
    if available_features.contains(required_features) {
        templates.push((code, builder));
    }
}

// --- Builder functions ---

fn rr64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick64(rng), pick64(rng)).unwrap_or_default()
}
fn rm64_r64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    if rng.next_u32() & 3 == 0 {
        rr64(rng, c)
    } else {
        Instruction::with2(c, mem_at(VALID_MEM_BASE_REG), pick64(rng)).unwrap_or_default()
    }
}
fn r64_rm64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    if rng.next_u32() & 3 == 0 {
        rr64(rng, c)
    } else {
        Instruction::with2(c, pick64(rng), mem_at(VALID_MEM_BASE_REG)).unwrap_or_default()
    }
}
fn rr32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick32(rng), pick32(rng)).unwrap_or_default()
}
fn rm32_r32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    if rng.next_u32() & 3 == 0 {
        rr32(rng, c)
    } else {
        Instruction::with2(c, mem_at(VALID_MEM_BASE_REG), pick32(rng)).unwrap_or_default()
    }
}
fn r32_rm32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    if rng.next_u32() & 3 == 0 {
        rr32(rng, c)
    } else {
        Instruction::with2(c, pick32(rng), mem_at(VALID_MEM_BASE_REG)).unwrap_or_default()
    }
}
fn rr16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick16(rng), pick16(rng)).unwrap_or_default()
}
fn rm16_r16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    if rng.next_u32() & 3 == 0 {
        rr16(rng, c)
    } else {
        Instruction::with2(c, mem_at(VALID_MEM_BASE_REG), pick16(rng)).unwrap_or_default()
    }
}
fn r16_rm16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    if rng.next_u32() & 3 == 0 {
        rr16(rng, c)
    } else {
        Instruction::with2(c, pick16(rng), mem_at(VALID_MEM_BASE_REG)).unwrap_or_default()
    }
}
fn rr8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick8(rng), pick8(rng)).unwrap_or_default()
}
fn rm8_r8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    if rng.next_u32() & 3 == 0 {
        rr8(rng, c)
    } else {
        Instruction::with2(c, mem_at(VALID_MEM_BASE_REG), pick8(rng)).unwrap_or_default()
    }
}

fn lock_rm64_r64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let mut inst =
        Instruction::with2(c, mem_at(VALID_MEM_BASE_REG), pick64(rng)).unwrap_or_default();
    inst.set_has_lock_prefix(true);
    inst
}

fn lock_rm32_r32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let mut inst =
        Instruction::with2(c, mem_at(VALID_MEM_BASE_REG), pick32(rng)).unwrap_or_default();
    inst.set_has_lock_prefix(true);
    inst
}

fn lock_rm16_r16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let mut inst =
        Instruction::with2(c, mem_at(VALID_MEM_BASE_REG), pick16(rng)).unwrap_or_default();
    inst.set_has_lock_prefix(true);
    inst
}

fn lock_rm8_r8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let mut inst =
        Instruction::with2(c, mem_at(VALID_MEM_BASE_REG), pick8(rng)).unwrap_or_default();
    inst.set_has_lock_prefix(true);
    inst
}
fn indexed_r8_rm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick_from(rng, &INDEXED_R8_RM8_DST_REGS);
    Instruction::with2(
        c,
        dst,
        MemoryOperand::with_base_index(Register::RDI, Register::RAX),
    )
    .unwrap_or_default()
}
fn r8_rm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    if rng.next_u32() & 3 == 0 {
        rr8(rng, c)
    } else {
        indexed_r8_rm8(rng, c)
    }
}
fn xmm_rr(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_legacy_sse_binary_inst(rng, c).unwrap_or_default()
}
fn xmm_rm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_legacy_sse_binary_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_rrr(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx128_binary_inst(rng, c).unwrap_or_default()
}
fn xmm_rrm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx128_binary_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_rrrr(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx128_blendv_inst(rng, c).unwrap_or_default()
}
fn xmm_rrmr(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx128_blendv_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_rrr_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx128_blend_inst(rng, c).unwrap_or_default()
}
fn xmm_rrm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx128_blend_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_rr_reg_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx128_reg_imm8_inst(rng, c).unwrap_or_default()
}
fn xmm_rr_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_legacy_sse_compare_inst(rng, c).unwrap_or_default()
}
fn xmm_rr_sha1rnds4_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_sha1rnds4_inst(rng, c).unwrap_or_default()
}
fn xmm_rr_sha1rnds4_imm8_noncanonical(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_sha1rnds4_noncanonical_inst(rng, c).unwrap_or_default()
}
fn xmm_rm_sha1rnds4_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_sha1rnds4_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_rm_sha1rnds4_imm8_noncanonical(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_sha1rnds4_mem_noncanonical_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_rr_aeskeygenassist_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_aeskeygenassist_inst(rng, c).unwrap_or_default()
}
fn xmm_rm_aeskeygenassist_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_aeskeygenassist_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_rr_pclmulqdq_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_pclmulqdq_inst(rng, c).unwrap_or_default()
}
fn xmm_rr_pclmulqdq_imm8_noncanonical(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_pclmulqdq_noncanonical_inst(rng, c).unwrap_or_default()
}
fn xmm_rm_pclmulqdq_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_pclmulqdq_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_rm_pclmulqdq_imm8_noncanonical(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_pclmulqdq_mem_noncanonical_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn ymm_rr(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_unary_inst(rng, c).unwrap_or_default()
}
fn ymm_rm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_unary_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn ymm_rrr(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_binary_inst(rng, c).unwrap_or_default()
}
fn ymm_rrm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_binary_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn ymm_rrx(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_xmm_binary_inst(rng, c).unwrap_or_default()
}
fn ymm_rrm128(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_xmm_binary_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn vpmaskmov(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let memory = MemoryOperand::with_base(VALID_MEM_BASE_REG);
    match c {
        Code::VEX_Vpmaskmovd_xmm_xmm_m128 | Code::VEX_Vpmaskmovq_xmm_xmm_m128 => {
            Instruction::with3(c, pick_xmm(rng), pick_xmm(rng), memory)
        }
        Code::VEX_Vpmaskmovd_ymm_ymm_m256 | Code::VEX_Vpmaskmovq_ymm_ymm_m256 => {
            Instruction::with3(c, pick_ymm(rng), pick_ymm(rng), memory)
        }
        Code::VEX_Vpmaskmovd_m128_xmm_xmm | Code::VEX_Vpmaskmovq_m128_xmm_xmm => {
            Instruction::with3(c, memory, pick_xmm(rng), pick_xmm(rng))
        }
        Code::VEX_Vpmaskmovd_m256_ymm_ymm | Code::VEX_Vpmaskmovq_m256_ymm_ymm => {
            Instruction::with3(c, memory, pick_ymm(rng), pick_ymm(rng))
        }
        Code::VEX_Vmaskmovdqu_rDI_xmm_xmm => {
            Instruction::with_vmaskmovdqu(64, pick_xmm(rng), pick_xmm(rng), Register::None)
        }
        _ => return Instruction::default(),
    }
    .unwrap_or_default()
}
fn ymm_rrrr(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_blendv_inst(rng, c).unwrap_or_default()
}
fn ymm_rrmr(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_blendv_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn ymm_rr_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_imm8_inst(rng, c).unwrap_or_default()
}
fn ymm_rm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_imm8_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn ymm_rrr_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_blend_inst(rng, c).unwrap_or_default()
}
fn ymm_rrm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx256_blend_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_r32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_r32_inst(rng, c).unwrap_or_default()
}
fn xmm_m32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_m32_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_xmm_src(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_xmm_inst(rng, c).unwrap_or_default()
}
fn xmm_r64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_r64_inst(rng, c).unwrap_or_default()
}
fn xmm_m64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_m64_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_m16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_m16_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_m8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_m8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_xmm_r32m16_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_xmm_r32m16_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_xmm_r64m16_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_xmm_r64m16_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn r32_xmm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r32_xmm_imm8_inst(rng, c).unwrap_or_default()
}
fn r64_xmm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r64_xmm_imm8_inst(rng, c).unwrap_or_default()
}
fn r32m8_xmm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r32m8_xmm_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn r64m8_xmm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r64m8_xmm_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn r32m16_xmm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r32m16_xmm_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn r64m16_xmm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r64m16_xmm_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn rm32_xmm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_rm32_xmm_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn r64m32_xmm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r64m32_xmm_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_xmm_r32m8_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_xmm_r32m8_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_xmm_r64m8_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_xmm_r64m8_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_xmm_xmmm32_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_xmm_xmmm32_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_xmm_rm32_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_xmm_rm32_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_xmm_rm64_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_xmm_rm64_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn ymm_ymm_xmmm128_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_ymm_ymm_xmmm128_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmmm128_ymm_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmmm128_ymm_imm8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn ymm_xmm_src(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_ymm_xmm_inst(rng, c).unwrap_or_default()
}
fn ymm_mem_src(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_ymm_mem_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn ymm_m16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_ymm_m16_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn ymm_m8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_ymm_m8_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_ymm_src(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_ymm_inst(rng, c).unwrap_or_default()
}
fn xmm_mem256_src(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_mem256_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn r32_xmm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r32_xmm_inst(rng, c).unwrap_or_default()
}
fn m32_xmm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_m32_xmm_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn r64_xmm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r64_xmm_inst(rng, c).unwrap_or_default()
}
fn r32_ymm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r32_ymm_inst(rng, c).unwrap_or_default()
}
fn r64_ymm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_r64_ymm_inst(rng, c).unwrap_or_default()
}
fn m64_xmm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_m64_xmm_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn xmm_m128(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_xmm_m128_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn ymm_m256(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_ymm_m256_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn m128_xmm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_m128_xmm_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn m256_ymm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    build_avx_m256_ymm_inst(rng, c, VALID_MEM_BASE_REG).unwrap_or_default()
}
fn r64_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick64(rng), (rng.next_u32() % 256) as i8 as i32).unwrap_or_default()
}
fn r32_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick32(rng), (rng.next_u32() % 256) as i8 as i32).unwrap_or_default()
}
fn r16_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick16(rng), (rng.next_u32() % 256) as i8 as i32).unwrap_or_default()
}
fn r8_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick8(rng), (rng.next_u32() % 256) as i8 as i32).unwrap_or_default()
}
fn r64_imm32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick64(rng), rng.next_u32() as i32).unwrap_or_default()
}
fn r32_imm32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick32(rng), rng.next_u32() as i32).unwrap_or_default()
}
fn r16_imm16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick16(rng), (rng.next_u32() % 0x10000) as i32).unwrap_or_default()
}
fn shift64_imm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick64(rng), rng.next_u32() % 64).unwrap_or_default()
}
fn shift32_imm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick32(rng), rng.next_u32() % 32).unwrap_or_default()
}
fn shift16_imm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick16(rng), rng.next_u32() % 16).unwrap_or_default()
}
fn shift8_imm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick8(rng), rng.next_u32() % 8).unwrap_or_default()
}
fn r64_cl(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick64(rng), Register::CL).unwrap_or_default()
}
fn r32_cl(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick32(rng), Register::CL).unwrap_or_default()
}
fn r16_cl(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick16(rng), Register::CL).unwrap_or_default()
}
fn r8_cl(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick8(rng), Register::CL).unwrap_or_default()
}
fn unary64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, pick64(rng)).unwrap_or_default()
}
fn unary32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, pick32(rng)).unwrap_or_default()
}
fn unary16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, pick16(rng)).unwrap_or_default()
}
fn unary8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, pick8(rng)).unwrap_or_default()
}
fn mov_r64_imm64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick64(rng), rng.next_u64() as i64).unwrap_or_default()
}
fn mov_r32_imm32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick32(rng), rng.next_u32()).unwrap_or_default()
}
fn mov_r16_imm16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick16(rng), rng.next_u32() % 0x10000).unwrap_or_default()
}
fn mov_r8_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick8(rng), rng.next_u32() % 256).unwrap_or_default()
}
fn movzx64_r8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick64(rng);
    if rng.next_u32() & 3 == 0 {
        let src = ALL_GPRS_8[rng.next_u32() as usize % ALL_GPRS_8.len()];
        Instruction::with2(c, dst, src).unwrap_or_default()
    } else {
        Instruction::with2(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 1),
        )
        .unwrap_or_default()
    }
}
fn movzx64_r16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick64(rng);
    if rng.next_u32() & 3 == 0 {
        let src = ALL_GPRS_16[rng.next_u32() as usize % ALL_GPRS_16.len()];
        Instruction::with2(c, dst, src).unwrap_or_default()
    } else {
        Instruction::with2(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 2),
        )
        .unwrap_or_default()
    }
}
fn movzx32_r8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick32(rng);
    if rng.next_u32() & 3 == 0 {
        let src = ALL_GPRS_8[rng.next_u32() as usize % ALL_GPRS_8.len()];
        Instruction::with2(c, dst, src).unwrap_or_default()
    } else {
        Instruction::with2(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 1),
        )
        .unwrap_or_default()
    }
}
fn movzx32_r16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick32(rng);
    if rng.next_u32() & 3 == 0 {
        let src = ALL_GPRS_16[rng.next_u32() as usize % ALL_GPRS_16.len()];
        Instruction::with2(c, dst, src).unwrap_or_default()
    } else {
        Instruction::with2(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 2),
        )
        .unwrap_or_default()
    }
}
fn movzx16_r8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick16(rng);
    if rng.next_u32() & 3 == 0 {
        let src = ALL_GPRS_8[rng.next_u32() as usize % ALL_GPRS_8.len()];
        Instruction::with2(c, dst, src).unwrap_or_default()
    } else {
        Instruction::with2(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 1),
        )
        .unwrap_or_default()
    }
}
fn movzx16_r16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick16(rng);
    if rng.next_u32() & 3 == 0 {
        let src = ALL_GPRS_16[rng.next_u32() as usize % ALL_GPRS_16.len()];
        Instruction::with2(c, dst, src).unwrap_or_default()
    } else {
        Instruction::with2(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 2),
        )
        .unwrap_or_default()
    }
}
fn rr64_from32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick64(rng);
    if rng.next_u32() & 3 == 0 {
        Instruction::with2(c, dst, pick32(rng)).unwrap_or_default()
    } else {
        Instruction::with2(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 4),
        )
        .unwrap_or_default()
    }
}
fn rrr64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with3(c, pick64(rng), pick64(rng), pick64(rng)).unwrap_or_default()
}
fn rrr32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with3(c, pick32(rng), pick32(rng), pick32(rng)).unwrap_or_default()
}
fn rorx64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick64(rng);
    let imm = (rng.next_u32() % 256) as i32;
    if rng.next_u32() & 1 == 0 {
        Instruction::with3(c, dst, pick64(rng), imm).unwrap_or_default()
    } else {
        Instruction::with3(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 8),
            imm,
        )
        .unwrap_or_default()
    }
}
fn rorx32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick32(rng);
    let imm = (rng.next_u32() % 256) as i32;
    if rng.next_u32() & 1 == 0 {
        Instruction::with3(c, dst, pick32(rng), imm).unwrap_or_default()
    } else {
        Instruction::with3(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 4),
            imm,
        )
        .unwrap_or_default()
    }
}
fn xlat(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(
        c,
        MemoryOperand::with_base_index(Register::RBX, Register::AL),
    )
    .unwrap_or_default()
}
fn movbe_load16(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        Register::AX,
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 2),
    )
    .unwrap_or_default()
}
fn movbe_load32(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        Register::EAX,
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 4),
    )
    .unwrap_or_default()
}
fn movbe_load64(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        Register::RAX,
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 8),
    )
    .unwrap_or_default()
}
fn movbe_store16(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 0x10),
        Register::CX,
    )
    .unwrap_or_default()
}
fn movbe_store32(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 0x14),
        Register::ECX,
    )
    .unwrap_or_default()
}
fn movbe_store64(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 0x18),
        Register::RCX,
    )
    .unwrap_or_default()
}
fn setcc(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, pick8(rng)).unwrap_or_default()
}
fn no_operand(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with(c)
}
fn shld_imm(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with3(c, pick16(rng), pick16(rng), rng.next_u32() % 16).unwrap_or_default()
}
fn shld_cl(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with3(c, pick16(rng), pick16(rng), Register::CL).unwrap_or_default()
}
fn imul_r64_rm64_imm32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with3(c, pick64(rng), pick64(rng), rng.next_u32() as i32).unwrap_or_default()
}
fn imul_r64_rm64_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with3(
        c,
        pick64(rng),
        pick64(rng),
        (rng.next_u32() % 256) as i8 as i32,
    )
    .unwrap_or_default()
}
fn imul_r32_rm32_imm32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with3(c, pick32(rng), pick32(rng), rng.next_u32() as i32).unwrap_or_default()
}
fn imul_r32_rm32_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with3(
        c,
        pick32(rng),
        pick32(rng),
        (rng.next_u32() % 256) as i8 as i32,
    )
    .unwrap_or_default()
}
fn imul_r16_rm16_imm16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with3(
        c,
        pick16(rng),
        pick16(rng),
        (rng.next_u32() % 0x10000) as i32,
    )
    .unwrap_or_default()
}
fn imul_r16_rm16_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with3(
        c,
        pick16(rng),
        pick16(rng),
        (rng.next_u32() % 256) as i8 as i32,
    )
    .unwrap_or_default()
}
fn crc32_r32_r8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick32(rng);
    if rng.next_u32() & 3 == 0 {
        Instruction::with2(c, dst, pick8(rng)).unwrap_or_default()
    } else {
        Instruction::with2(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 1),
        )
        .unwrap_or_default()
    }
}
fn crc32_r32_r16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick32(rng);
    if rng.next_u32() & 3 == 0 {
        Instruction::with2(c, dst, pick16(rng)).unwrap_or_default()
    } else {
        Instruction::with2(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 2),
        )
        .unwrap_or_default()
    }
}
fn crc32_r64_r8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let dst = pick64(rng);
    if rng.next_u32() & 3 == 0 {
        Instruction::with2(c, dst, pick8(rng)).unwrap_or_default()
    } else {
        Instruction::with2(
            c,
            dst,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 1),
        )
        .unwrap_or_default()
    }
}

fn ax_imm16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, Register::AX, (rng.next_u32() % 0x1_0000) as i32).unwrap_or_default()
}

fn push_imm16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, (rng.next_u32() % 0x1_0000) as i32).unwrap_or_default()
}

fn push_imm32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, rng.next_u32() as i32).unwrap_or_default()
}

fn push_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, (rng.next_u32() % 0x100) as i8 as i32).unwrap_or_default()
}

fn enter_imm16_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    let alloc = (rng.next_u32() % 64) as i32;
    let nesting = (rng.next_u32() % 4) as i32;
    Instruction::with2(c, alloc, nesting).unwrap_or_default()
}

fn abs_mem_for_mode(rng: &mut dyn RngCore, guest_mode: GuestMode, width: usize) -> MemoryOperand {
    let width = width.max(1);
    let slots = MEM_PAGE_SIZE / width;
    let offset = (rng.next_u32() as usize % slots) * width;
    let base = guest_mem_base(guest_mode) + offset as u64;
    let displ_size = match guest_mode {
        GuestMode::X86_64 => 8,
        GuestMode::X86 => 4,
    };
    MemoryOperand::with_base_displ_size(Register::None, base as i64, displ_size)
}

fn abs_mem(rng: &mut dyn RngCore, width: usize) -> MemoryOperand {
    abs_mem_for_mode(rng, GuestMode::X86_64, width)
}

fn deterministic_x86_instruction_for_code(
    rng: &mut dyn RngCore,
    code: Code,
) -> Option<Instruction> {
    let mem_base = valid_mem_base_reg(GuestMode::X86);
    match code {
        Code::Aaa | Code::Aas | Code::Daa | Code::Das | Code::Salc => Some(Instruction::with(code)),
        Code::Aam_imm8 | Code::Aad_imm8 => Instruction::with1(code, 10_i32).ok(),
        Code::Mov_AL_moffs8 => {
            Instruction::with2(code, Register::AL, abs_mem_for_mode(rng, GuestMode::X86, 1)).ok()
        }
        Code::Mov_AX_moffs16 => {
            Instruction::with2(code, Register::AX, abs_mem_for_mode(rng, GuestMode::X86, 2)).ok()
        }
        Code::Mov_EAX_moffs32 => Instruction::with2(
            code,
            Register::EAX,
            abs_mem_for_mode(rng, GuestMode::X86, 4),
        )
        .ok(),
        Code::Mov_moffs8_AL => {
            Instruction::with2(code, abs_mem_for_mode(rng, GuestMode::X86, 1), Register::AL).ok()
        }
        Code::Mov_moffs16_AX => {
            Instruction::with2(code, abs_mem_for_mode(rng, GuestMode::X86, 2), Register::AX).ok()
        }
        Code::Mov_moffs32_EAX => Instruction::with2(
            code,
            abs_mem_for_mode(rng, GuestMode::X86, 4),
            Register::EAX,
        )
        .ok(),
        Code::Xlat_m8 => Instruction::with1(
            code,
            MemoryOperand::with_base_index(Register::EBX, Register::AL),
        )
        .ok(),
        Code::Ldmxcsr_m32 | Code::Stmxcsr_m32 => {
            Instruction::with1(code, MemoryOperand::with_base_displ(mem_base, 4)).ok()
        }
        Code::Fldcw_m2byte
        | Code::Fnstcw_m2byte
        | Code::Fstcw_m2byte
        | Code::Fnstsw_m2byte
        | Code::Fstsw_m2byte => {
            Instruction::with1(code, MemoryOperand::with_base_displ(mem_base, 2)).ok()
        }
        Code::Fnstsw_AX | Code::Fstsw_AX => Instruction::with1(code, Register::AX).ok(),
        Code::Fnclex | Code::Fclex | Code::Fninit | Code::Finit | Code::Fnop => {
            Some(Instruction::with(code))
        }
        Code::Movnti_m32_r32 => Instruction::with2(
            code,
            MemoryOperand::with_base_displ(mem_base, 4),
            Register::EAX,
        )
        .ok(),
        Code::Movbe_r16_m16 => Instruction::with2(
            code,
            Register::AX,
            MemoryOperand::with_base_displ(mem_base, 2),
        )
        .ok(),
        Code::Movbe_r32_m32 => Instruction::with2(
            code,
            Register::EAX,
            MemoryOperand::with_base_displ(mem_base, 4),
        )
        .ok(),
        Code::Movbe_m16_r16 => Instruction::with2(
            code,
            MemoryOperand::with_base_displ(mem_base, 0x10),
            Register::CX,
        )
        .ok(),
        Code::Movbe_m32_r32 => Instruction::with2(
            code,
            MemoryOperand::with_base_displ(mem_base, 0x14),
            Register::ECX,
        )
        .ok(),
        Code::VEX_Andn_r32_r32_rm32
        | Code::VEX_Bzhi_r32_rm32_r32
        | Code::VEX_Bextr_r32_rm32_r32
        | Code::VEX_Shlx_r32_rm32_r32
        | Code::VEX_Sarx_r32_rm32_r32
        | Code::VEX_Shrx_r32_rm32_r32 => Instruction::with3(
            code,
            pick_data32_x86(rng),
            pick_data32_x86(rng),
            pick_data32_x86(rng),
        )
        .ok(),
        Code::VEX_Rorx_r32_rm32_imm8 => {
            Instruction::with3(code, pick_data32_x86(rng), pick_data32_x86(rng), 0xE1i32).ok()
        }
        _ => None,
    }
}

fn mov_al_moffs8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, Register::AL, abs_mem(rng, 1)).unwrap_or_default()
}

fn mov_ax_moffs16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, Register::AX, abs_mem(rng, 2)).unwrap_or_default()
}

fn mov_eax_moffs32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, Register::EAX, abs_mem(rng, 4)).unwrap_or_default()
}

fn mov_rax_moffs64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, Register::RAX, abs_mem(rng, 8)).unwrap_or_default()
}

fn mov_moffs8_al(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, abs_mem(rng, 1), Register::AL).unwrap_or_default()
}

fn mov_moffs16_ax(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, abs_mem(rng, 2), Register::AX).unwrap_or_default()
}

fn mov_moffs32_eax(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, abs_mem(rng, 4), Register::EAX).unwrap_or_default()
}

fn mov_moffs64_rax(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, abs_mem(rng, 8), Register::RAX).unwrap_or_default()
}

fn lea64(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        pick64(rng),
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 8),
    )
    .unwrap_or_default()
}

fn lea32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        pick32(rng),
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 8),
    )
    .unwrap_or_default()
}

fn lea16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        pick16(rng),
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 8),
    )
    .unwrap_or_default()
}

fn mem64_no_src(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, mem_at(VALID_MEM_BASE_REG)).unwrap_or_default()
}

fn mem128_no_src(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 16))
        .unwrap_or_default()
}

fn nop_rm16(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 2)).unwrap_or_default()
}

fn nop_rm32(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 4)).unwrap_or_default()
}

fn nop_rm64(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 8)).unwrap_or_default()
}

fn reservednop_rr16(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, Register::AX, Register::AX).unwrap_or_default()
}

fn reservednop_rr32(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, Register::EAX, Register::EAX).unwrap_or_default()
}

fn reservednop_rr64(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, Register::RAX, Register::RAX).unwrap_or_default()
}

fn movnti_m32_r32(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 4),
        Register::EAX,
    )
    .unwrap_or_default()
}

fn movnti_m64_r64(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(
        c,
        MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 8),
        Register::RAX,
    )
    .unwrap_or_default()
}

fn mxcsr_m32(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 4)).unwrap_or_default()
}

fn x87_m2byte(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 2)).unwrap_or_default()
}

fn x87_ax(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with1(c, Register::AX).unwrap_or_default()
}

fn test_rm64_imm32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick64(rng), rng.next_u32() as i32).unwrap_or_default()
}

fn test_rm32_imm32(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick32(rng), rng.next_u32() as i32).unwrap_or_default()
}

fn test_rm16_imm16(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick16(rng), (rng.next_u32() % 0x1_0000) as i32).unwrap_or_default()
}

fn test_rm8_imm8(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick8(rng), (rng.next_u32() % 0x100) as i8 as i32).unwrap_or_default()
}

fn xchg_ax(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick16(rng), Register::AX).unwrap_or_default()
}

fn xchg_eax(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick32(rng), Register::EAX).unwrap_or_default()
}

fn xchg_rax(rng: &mut dyn RngCore, c: Code) -> Instruction {
    Instruction::with2(c, pick64(rng), Register::RAX).unwrap_or_default()
}

fn string_inst(c: Code) -> Instruction {
    string_inst_rep(c, RepPrefixKind::None)
}

// `Repe` encodes the F3 prefix, which is `REP` for movs/stos/lods and `REPE`
// for cmps/scas; `Repne` (F2) is only meaningful on cmps/scas.
fn string_inst_rep(c: Code, rep: RepPrefixKind) -> Instruction {
    match c {
        Code::Movsb_m8_m8 => Instruction::with_movsb(64, Register::None, rep),
        Code::Movsw_m16_m16 => Instruction::with_movsw(64, Register::None, rep),
        Code::Movsd_m32_m32 => Instruction::with_movsd(64, Register::None, rep),
        Code::Movsq_m64_m64 => Instruction::with_movsq(64, Register::None, rep),
        Code::Cmpsb_m8_m8 => Instruction::with_cmpsb(64, Register::None, rep),
        Code::Cmpsw_m16_m16 => Instruction::with_cmpsw(64, Register::None, rep),
        Code::Cmpsd_m32_m32 => Instruction::with_cmpsd(64, Register::None, rep),
        Code::Cmpsq_m64_m64 => Instruction::with_cmpsq(64, Register::None, rep),
        Code::Stosb_m8_AL => Instruction::with_stosb(64, rep),
        Code::Stosw_m16_AX => Instruction::with_stosw(64, rep),
        Code::Stosd_m32_EAX => Instruction::with_stosd(64, rep),
        Code::Stosq_m64_RAX => Instruction::with_stosq(64, rep),
        Code::Lodsb_AL_m8 => Instruction::with_lodsb(64, Register::None, rep),
        Code::Lodsw_AX_m16 => Instruction::with_lodsw(64, Register::None, rep),
        Code::Lodsd_EAX_m32 => Instruction::with_lodsd(64, Register::None, rep),
        Code::Lodsq_RAX_m64 => Instruction::with_lodsq(64, Register::None, rep),
        Code::Scasb_AL_m8 => Instruction::with_scasb(64, rep),
        Code::Scasw_AX_m16 => Instruction::with_scasw(64, rep),
        Code::Scasd_EAX_m32 => Instruction::with_scasd(64, rep),
        Code::Scasq_RAX_m64 => Instruction::with_scasq(64, rep),
        _ => unreachable!("not a supported string code: {c:?}"),
    }
    .unwrap_or_default()
}

fn string_builder(_rng: &mut dyn RngCore, c: Code) -> Instruction {
    string_inst(c)
}

fn all_templates(available_features: X86Features) -> Vec<(Code, Builder)> {
    let mut t: Vec<(Code, Builder)> = Vec::with_capacity(512);

    // === ALU reg, reg (all sizes) ===
    for &c in &[
        Code::Add_rm64_r64,
        Code::Sub_rm64_r64,
        Code::Adc_rm64_r64,
        Code::Sbb_rm64_r64,
        Code::Cmp_rm64_r64,
        Code::Test_rm64_r64,
        Code::And_rm64_r64,
        Code::Or_rm64_r64,
        Code::Xor_rm64_r64,
    ] {
        t.push((c, rm64_r64));
    }
    for &c in &[
        Code::Add_rm32_r32,
        Code::Sub_rm32_r32,
        Code::Adc_rm32_r32,
        Code::Sbb_rm32_r32,
        Code::Cmp_rm32_r32,
        Code::Test_rm32_r32,
        Code::And_rm32_r32,
        Code::Or_rm32_r32,
        Code::Xor_rm32_r32,
    ] {
        t.push((c, rm32_r32));
    }
    for &c in &[
        Code::Add_rm16_r16,
        Code::Sub_rm16_r16,
        Code::Adc_rm16_r16,
        Code::Sbb_rm16_r16,
        Code::Cmp_rm16_r16,
        Code::Test_rm16_r16,
        Code::And_rm16_r16,
        Code::Or_rm16_r16,
        Code::Xor_rm16_r16,
    ] {
        t.push((c, rm16_r16));
    }
    for &c in &[
        Code::Add_rm8_r8,
        Code::Sub_rm8_r8,
        Code::Adc_rm8_r8,
        Code::Sbb_rm8_r8,
        Code::Cmp_rm8_r8,
        Code::Test_rm8_r8,
        Code::And_rm8_r8,
        Code::Or_rm8_r8,
        Code::Xor_rm8_r8,
    ] {
        t.push((c, rm8_r8));
    }

    // === ALU r, reg (reversed encoding) ===
    for &c in &[
        Code::Add_r64_rm64,
        Code::Sub_r64_rm64,
        Code::Adc_r64_rm64,
        Code::Sbb_r64_rm64,
        Code::Cmp_r64_rm64,
        Code::And_r64_rm64,
        Code::Or_r64_rm64,
        Code::Xor_r64_rm64,
    ] {
        t.push((c, r64_rm64));
    }
    for &c in &[
        Code::Add_r32_rm32,
        Code::Sub_r32_rm32,
        Code::Adc_r32_rm32,
        Code::Sbb_r32_rm32,
        Code::Cmp_r32_rm32,
        Code::And_r32_rm32,
        Code::Or_r32_rm32,
        Code::Xor_r32_rm32,
    ] {
        t.push((c, r32_rm32));
    }
    for &c in &[
        Code::Add_r16_rm16,
        Code::Sub_r16_rm16,
        Code::Adc_r16_rm16,
        Code::Sbb_r16_rm16,
        Code::Cmp_r16_rm16,
        Code::And_r16_rm16,
        Code::Or_r16_rm16,
        Code::Xor_r16_rm16,
    ] {
        t.push((c, r16_rm16));
    }
    for &c in &[
        Code::Add_r8_rm8,
        Code::Sub_r8_rm8,
        Code::Adc_r8_rm8,
        Code::Sbb_r8_rm8,
        Code::Cmp_r8_rm8,
        Code::And_r8_rm8,
        Code::Or_r8_rm8,
        Code::Xor_r8_rm8,
    ] {
        t.push((c, r8_rm8));
    }

    // === ALU reg, imm ===
    for &c in &[
        Code::Add_rm64_imm8,
        Code::Sub_rm64_imm8,
        Code::Adc_rm64_imm8,
        Code::Sbb_rm64_imm8,
        Code::Cmp_rm64_imm8,
        Code::And_rm64_imm8,
        Code::Or_rm64_imm8,
        Code::Xor_rm64_imm8,
    ] {
        t.push((c, r64_imm8));
    }
    for &c in &[
        Code::Add_rm64_imm32,
        Code::Sub_rm64_imm32,
        Code::Adc_rm64_imm32,
        Code::Sbb_rm64_imm32,
        Code::Cmp_rm64_imm32,
        Code::And_rm64_imm32,
        Code::Or_rm64_imm32,
        Code::Xor_rm64_imm32,
    ] {
        t.push((c, r64_imm32));
    }
    for &c in &[
        Code::Add_rm32_imm8,
        Code::Sub_rm32_imm8,
        Code::Adc_rm32_imm8,
        Code::Sbb_rm32_imm8,
        Code::Cmp_rm32_imm8,
        Code::And_rm32_imm8,
        Code::Or_rm32_imm8,
        Code::Xor_rm32_imm8,
    ] {
        t.push((c, r32_imm8));
    }
    for &c in &[
        Code::Add_rm32_imm32,
        Code::Sub_rm32_imm32,
        Code::Adc_rm32_imm32,
        Code::Sbb_rm32_imm32,
        Code::Cmp_rm32_imm32,
        Code::And_rm32_imm32,
        Code::Or_rm32_imm32,
        Code::Xor_rm32_imm32,
    ] {
        t.push((c, r32_imm32));
    }
    for &c in &[
        Code::Add_rm16_imm8,
        Code::Sub_rm16_imm8,
        Code::Adc_rm16_imm8,
        Code::Sbb_rm16_imm8,
        Code::Cmp_rm16_imm8,
        Code::And_rm16_imm8,
        Code::Or_rm16_imm8,
        Code::Xor_rm16_imm8,
    ] {
        t.push((c, r16_imm8));
    }
    for &c in &[
        Code::Add_rm16_imm16,
        Code::Sub_rm16_imm16,
        Code::Adc_rm16_imm16,
        Code::Sbb_rm16_imm16,
        Code::Cmp_rm16_imm16,
        Code::And_rm16_imm16,
        Code::Or_rm16_imm16,
        Code::Xor_rm16_imm16,
    ] {
        t.push((c, r16_imm16));
    }
    for &c in &[
        Code::Add_rm8_imm8,
        Code::Sub_rm8_imm8,
        Code::Adc_rm8_imm8,
        Code::Sbb_rm8_imm8,
        Code::Cmp_rm8_imm8,
        Code::And_rm8_imm8,
        Code::Or_rm8_imm8,
        Code::Xor_rm8_imm8,
    ] {
        t.push((c, r8_imm8));
    }

    // === AL/AX/EAX/RAX short-form ALU ===
    for &c in &[
        Code::Add_AL_imm8,
        Code::Sub_AL_imm8,
        Code::Adc_AL_imm8,
        Code::Sbb_AL_imm8,
        Code::Cmp_AL_imm8,
        Code::Test_AL_imm8,
        Code::And_AL_imm8,
        Code::Or_AL_imm8,
        Code::Xor_AL_imm8,
    ] {
        t.push((c, |rng: &mut dyn RngCore, c| {
            Instruction::with2(c, Register::AL, (rng.next_u32() % 256) as i8 as i32)
                .unwrap_or_default()
        }));
    }
    for &c in &[
        Code::Add_EAX_imm32,
        Code::Sub_EAX_imm32,
        Code::Adc_EAX_imm32,
        Code::Sbb_EAX_imm32,
        Code::Cmp_EAX_imm32,
        Code::Test_EAX_imm32,
        Code::And_EAX_imm32,
        Code::Or_EAX_imm32,
        Code::Xor_EAX_imm32,
    ] {
        t.push((c, |rng: &mut dyn RngCore, c| {
            Instruction::with2(c, Register::EAX, rng.next_u32() as i32).unwrap_or_default()
        }));
    }
    for &c in &[
        Code::Add_RAX_imm32,
        Code::Sub_RAX_imm32,
        Code::Adc_RAX_imm32,
        Code::Sbb_RAX_imm32,
        Code::Cmp_RAX_imm32,
        Code::Test_RAX_imm32,
        Code::And_RAX_imm32,
        Code::Or_RAX_imm32,
        Code::Xor_RAX_imm32,
    ] {
        t.push((c, |rng: &mut dyn RngCore, c| {
            Instruction::with2(c, Register::RAX, rng.next_u32() as i32).unwrap_or_default()
        }));
    }

    // === Shift/Rotate reg, imm8 (all sizes) ===
    for &c in &[
        Code::Shl_rm64_imm8,
        Code::Shr_rm64_imm8,
        Code::Sar_rm64_imm8,
        Code::Rol_rm64_imm8,
        Code::Ror_rm64_imm8,
        Code::Rcl_rm64_imm8,
        Code::Rcr_rm64_imm8,
    ] {
        t.push((c, shift64_imm));
    }
    for &c in &[
        Code::Shl_rm32_imm8,
        Code::Shr_rm32_imm8,
        Code::Sar_rm32_imm8,
        Code::Rol_rm32_imm8,
        Code::Ror_rm32_imm8,
        Code::Rcl_rm32_imm8,
        Code::Rcr_rm32_imm8,
    ] {
        t.push((c, shift32_imm));
    }
    for &c in &[
        Code::Shl_rm16_imm8,
        Code::Shr_rm16_imm8,
        Code::Sar_rm16_imm8,
        Code::Rol_rm16_imm8,
        Code::Ror_rm16_imm8,
        Code::Rcl_rm16_imm8,
        Code::Rcr_rm16_imm8,
    ] {
        t.push((c, shift16_imm));
    }
    for &c in &[
        Code::Shl_rm8_imm8,
        Code::Shr_rm8_imm8,
        Code::Sar_rm8_imm8,
        Code::Rol_rm8_imm8,
        Code::Ror_rm8_imm8,
        Code::Rcl_rm8_imm8,
        Code::Rcr_rm8_imm8,
    ] {
        t.push((c, shift8_imm));
    }

    // === Shift/Rotate reg, 1 ===
    for &c in &[
        Code::Shl_rm64_1,
        Code::Shr_rm64_1,
        Code::Sar_rm64_1,
        Code::Rol_rm64_1,
        Code::Ror_rm64_1,
        Code::Rcl_rm64_1,
        Code::Rcr_rm64_1,
    ] {
        t.push((c, |rng: &mut dyn RngCore, c| {
            Instruction::with2(c, pick64(rng), 1_i32).unwrap_or_default()
        }));
    }
    for &c in &[
        Code::Shl_rm32_1,
        Code::Shr_rm32_1,
        Code::Sar_rm32_1,
        Code::Rol_rm32_1,
        Code::Ror_rm32_1,
        Code::Rcl_rm32_1,
        Code::Rcr_rm32_1,
    ] {
        t.push((c, |rng: &mut dyn RngCore, c| {
            Instruction::with2(c, pick32(rng), 1_i32).unwrap_or_default()
        }));
    }
    for &c in &[
        Code::Shl_rm16_1,
        Code::Shr_rm16_1,
        Code::Sar_rm16_1,
        Code::Rol_rm16_1,
        Code::Ror_rm16_1,
        Code::Rcl_rm16_1,
        Code::Rcr_rm16_1,
    ] {
        t.push((c, |rng: &mut dyn RngCore, c| {
            Instruction::with2(c, pick16(rng), 1_i32).unwrap_or_default()
        }));
    }
    for &c in &[
        Code::Shl_rm8_1,
        Code::Shr_rm8_1,
        Code::Sar_rm8_1,
        Code::Rol_rm8_1,
        Code::Ror_rm8_1,
        Code::Rcl_rm8_1,
        Code::Rcr_rm8_1,
    ] {
        t.push((c, |rng: &mut dyn RngCore, c| {
            Instruction::with2(c, pick8(rng), 1_i32).unwrap_or_default()
        }));
    }

    // === Shift/Rotate reg, CL ===
    for &c in &[
        Code::Shl_rm64_CL,
        Code::Shr_rm64_CL,
        Code::Sar_rm64_CL,
        Code::Rol_rm64_CL,
        Code::Ror_rm64_CL,
        Code::Rcl_rm64_CL,
        Code::Rcr_rm64_CL,
    ] {
        t.push((c, r64_cl));
    }
    for &c in &[
        Code::Shl_rm32_CL,
        Code::Shr_rm32_CL,
        Code::Sar_rm32_CL,
        Code::Rol_rm32_CL,
        Code::Ror_rm32_CL,
        Code::Rcl_rm32_CL,
        Code::Rcr_rm32_CL,
    ] {
        t.push((c, r32_cl));
    }
    for &c in &[
        Code::Shl_rm16_CL,
        Code::Shr_rm16_CL,
        Code::Sar_rm16_CL,
        Code::Rol_rm16_CL,
        Code::Ror_rm16_CL,
        Code::Rcl_rm16_CL,
        Code::Rcr_rm16_CL,
    ] {
        t.push((c, r16_cl));
    }
    for &c in &[
        Code::Shl_rm8_CL,
        Code::Shr_rm8_CL,
        Code::Sar_rm8_CL,
        Code::Rol_rm8_CL,
        Code::Ror_rm8_CL,
        Code::Rcl_rm8_CL,
        Code::Rcr_rm8_CL,
    ] {
        t.push((c, r8_cl));
    }

    // === Unary (NOT/NEG/INC/DEC, all sizes) ===
    for &c in &[
        Code::Not_rm64,
        Code::Neg_rm64,
        Code::Inc_rm64,
        Code::Dec_rm64,
    ] {
        t.push((c, unary64));
    }
    for &c in &[
        Code::Not_rm32,
        Code::Neg_rm32,
        Code::Inc_rm32,
        Code::Dec_rm32,
    ] {
        t.push((c, unary32));
    }
    for &c in &[
        Code::Not_rm16,
        Code::Neg_rm16,
        Code::Inc_rm16,
        Code::Dec_rm16,
    ] {
        t.push((c, unary16));
    }
    for &c in &[Code::Not_rm8, Code::Neg_rm8, Code::Inc_rm8, Code::Dec_rm8] {
        t.push((c, unary8));
    }

    // === MOV reg, reg ===
    t.push((Code::Mov_rm64_r64, rm64_r64));
    t.push((Code::Mov_rm32_r32, rm32_r32));
    t.push((Code::Mov_rm16_r16, rm16_r16));
    t.push((Code::Mov_rm8_r8, rm8_r8));
    t.push((Code::Mov_r64_rm64, r64_rm64));
    t.push((Code::Mov_r32_rm32, r32_rm32));
    t.push((Code::Mov_r16_rm16, r16_rm16));
    t.push((Code::Mov_r8_rm8, r8_rm8));

    // === MOV reg, imm ===
    t.push((Code::Mov_r64_imm64, mov_r64_imm64));
    t.push((Code::Mov_r32_imm32, mov_r32_imm32));
    t.push((Code::Mov_r16_imm16, mov_r16_imm16));
    t.push((Code::Mov_r8_imm8, mov_r8_imm8));
    t.push((Code::Mov_rm64_imm32, r64_imm32));
    t.push((Code::Mov_rm32_imm32, r32_imm32));
    t.push((Code::Mov_rm16_imm16, r16_imm16));
    t.push((Code::Mov_rm8_imm8, r8_imm8));

    // === XCHG ===
    t.push((Code::Xchg_rm64_r64, rm64_r64));
    t.push((Code::Xchg_rm32_r32, rm32_r32));
    t.push((Code::Xchg_rm16_r16, rm16_r16));
    t.push((Code::Xchg_rm8_r8, rm8_r8));

    // === MOVZX / MOVSX ===
    t.push((Code::Movzx_r64_rm8, movzx64_r8));
    t.push((Code::Movzx_r64_rm16, movzx64_r16));
    t.push((Code::Movzx_r32_rm8, movzx32_r8));
    t.push((Code::Movzx_r32_rm16, movzx32_r16));
    t.push((Code::Movzx_r16_rm8, movzx16_r8));
    t.push((Code::Movzx_r16_rm16, movzx16_r16));
    t.push((Code::Movsx_r64_rm8, movzx64_r8));
    t.push((Code::Movsx_r64_rm16, movzx64_r16));
    t.push((Code::Movsx_r32_rm8, movzx32_r8));
    t.push((Code::Movsx_r32_rm16, movzx32_r16));
    t.push((Code::Movsx_r16_rm8, movzx16_r8));
    t.push((Code::Movsx_r16_rm16, movzx16_r16));
    t.push((Code::Movsxd_r64_rm32, rr64_from32));

    // === Bit operations ===
    for &c in &[
        Code::Bt_rm64_r64,
        Code::Bts_rm64_r64,
        Code::Btr_rm64_r64,
        Code::Btc_rm64_r64,
    ] {
        t.push((c, rm64_r64));
    }
    for &c in &[
        Code::Bt_rm32_r32,
        Code::Bts_rm32_r32,
        Code::Btr_rm32_r32,
        Code::Btc_rm32_r32,
    ] {
        t.push((c, rm32_r32));
    }
    for &c in &[
        Code::Bt_rm16_r16,
        Code::Bts_rm16_r16,
        Code::Btr_rm16_r16,
        Code::Btc_rm16_r16,
    ] {
        t.push((c, rm16_r16));
    }
    for &c in &[
        Code::Bt_rm64_imm8,
        Code::Bts_rm64_imm8,
        Code::Btr_rm64_imm8,
        Code::Btc_rm64_imm8,
    ] {
        t.push((c, r64_imm8));
    }
    for &c in &[
        Code::Bt_rm32_imm8,
        Code::Bts_rm32_imm8,
        Code::Btr_rm32_imm8,
        Code::Btc_rm32_imm8,
    ] {
        t.push((c, r32_imm8));
    }
    for &c in &[
        Code::Bt_rm16_imm8,
        Code::Bts_rm16_imm8,
        Code::Btr_rm16_imm8,
        Code::Btc_rm16_imm8,
    ] {
        t.push((c, r16_imm8));
    }

    // BSF / BSR
    t.push((Code::Bsf_r64_rm64, r64_rm64));
    t.push((Code::Bsf_r32_rm32, r32_rm32));
    t.push((Code::Bsf_r16_rm16, r16_rm16));
    t.push((Code::Bsr_r64_rm64, r64_rm64));
    t.push((Code::Bsr_r32_rm32, r32_rm32));
    t.push((Code::Bsr_r16_rm16, r16_rm16));

    // POPCNT / LZCNT / TZCNT
    push_if(
        &mut t,
        available_features,
        Code::Popcnt_r64_rm64,
        r64_rm64,
        X86Features::POPCNT,
    );
    push_if(
        &mut t,
        available_features,
        Code::Popcnt_r32_rm32,
        r32_rm32,
        X86Features::POPCNT,
    );
    push_if(
        &mut t,
        available_features,
        Code::Popcnt_r16_rm16,
        r16_rm16,
        X86Features::POPCNT,
    );
    push_if(
        &mut t,
        available_features,
        Code::Lzcnt_r64_rm64,
        r64_rm64,
        X86Features::LZCNT,
    );
    push_if(
        &mut t,
        available_features,
        Code::Lzcnt_r32_rm32,
        r32_rm32,
        X86Features::LZCNT,
    );
    push_if(
        &mut t,
        available_features,
        Code::Lzcnt_r16_rm16,
        r16_rm16,
        X86Features::LZCNT,
    );
    push_if(
        &mut t,
        available_features,
        Code::Tzcnt_r64_rm64,
        r64_rm64,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::Tzcnt_r32_rm32,
        r32_rm32,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::Tzcnt_r16_rm16,
        r16_rm16,
        X86Features::BMI1,
    );

    // BSWAP
    t.push((Code::Bswap_r64, unary64));
    t.push((Code::Bswap_r32, unary32));
    t.push((Code::Bswap_r16, unary16));

    // === IMUL (two-operand and three-operand) ===
    t.push((Code::Imul_r64_rm64, r64_rm64));
    t.push((Code::Imul_r32_rm32, r32_rm32));
    t.push((Code::Imul_r16_rm16, r16_rm16));
    t.push((Code::Imul_r64_rm64_imm32, imul_r64_rm64_imm32));
    t.push((Code::Imul_r64_rm64_imm8, imul_r64_rm64_imm8));
    t.push((Code::Imul_r32_rm32_imm32, imul_r32_rm32_imm32));
    t.push((Code::Imul_r32_rm32_imm8, imul_r32_rm32_imm8));
    t.push((Code::Imul_r16_rm16_imm16, imul_r16_rm16_imm16));
    t.push((Code::Imul_r16_rm16_imm8, imul_r16_rm16_imm8));

    // === Widening MUL/IMUL (single-operand: RDX:RAX = RAX * src) ===
    t.push((Code::Mul_rm64, unary64));
    t.push((Code::Mul_rm32, unary32));
    t.push((Code::Mul_rm16, unary16));
    t.push((Code::Mul_rm8, unary8));
    t.push((Code::Imul_rm64, unary64));
    t.push((Code::Imul_rm32, unary32));
    t.push((Code::Imul_rm16, unary16));
    t.push((Code::Imul_rm8, unary8));

    // === DIV/IDIV ===
    t.push((Code::Div_rm64, unary64));
    t.push((Code::Div_rm32, unary32));
    t.push((Code::Div_rm16, unary16));
    t.push((Code::Div_rm8, unary8));
    t.push((Code::Idiv_rm64, unary64));
    t.push((Code::Idiv_rm32, unary32));
    t.push((Code::Idiv_rm16, unary16));
    t.push((Code::Idiv_rm8, unary8));

    // === CMOVcc (all 16 conditions, 64/32/16) ===
    for &c in &[
        Code::Cmovo_r64_rm64,
        Code::Cmovno_r64_rm64,
        Code::Cmovb_r64_rm64,
        Code::Cmovae_r64_rm64,
        Code::Cmove_r64_rm64,
        Code::Cmovne_r64_rm64,
        Code::Cmovbe_r64_rm64,
        Code::Cmova_r64_rm64,
        Code::Cmovs_r64_rm64,
        Code::Cmovns_r64_rm64,
        Code::Cmovp_r64_rm64,
        Code::Cmovnp_r64_rm64,
        Code::Cmovl_r64_rm64,
        Code::Cmovge_r64_rm64,
        Code::Cmovle_r64_rm64,
        Code::Cmovg_r64_rm64,
    ] {
        t.push((c, r64_rm64));
    }
    for &c in &[
        Code::Cmovo_r32_rm32,
        Code::Cmovno_r32_rm32,
        Code::Cmovb_r32_rm32,
        Code::Cmovae_r32_rm32,
        Code::Cmove_r32_rm32,
        Code::Cmovne_r32_rm32,
        Code::Cmovbe_r32_rm32,
        Code::Cmova_r32_rm32,
        Code::Cmovs_r32_rm32,
        Code::Cmovns_r32_rm32,
        Code::Cmovp_r32_rm32,
        Code::Cmovnp_r32_rm32,
        Code::Cmovl_r32_rm32,
        Code::Cmovge_r32_rm32,
        Code::Cmovle_r32_rm32,
        Code::Cmovg_r32_rm32,
    ] {
        t.push((c, r32_rm32));
    }
    for &c in &[
        Code::Cmovo_r16_rm16,
        Code::Cmovno_r16_rm16,
        Code::Cmovb_r16_rm16,
        Code::Cmovae_r16_rm16,
        Code::Cmove_r16_rm16,
        Code::Cmovne_r16_rm16,
        Code::Cmovbe_r16_rm16,
        Code::Cmova_r16_rm16,
        Code::Cmovs_r16_rm16,
        Code::Cmovns_r16_rm16,
        Code::Cmovp_r16_rm16,
        Code::Cmovnp_r16_rm16,
        Code::Cmovl_r16_rm16,
        Code::Cmovge_r16_rm16,
        Code::Cmovle_r16_rm16,
        Code::Cmovg_r16_rm16,
    ] {
        t.push((c, r16_rm16));
    }

    // === SETcc (16 conditions) ===
    for &c in &[
        Code::Seto_rm8,
        Code::Setno_rm8,
        Code::Setb_rm8,
        Code::Setae_rm8,
        Code::Sete_rm8,
        Code::Setne_rm8,
        Code::Setbe_rm8,
        Code::Seta_rm8,
        Code::Sets_rm8,
        Code::Setns_rm8,
        Code::Setp_rm8,
        Code::Setnp_rm8,
        Code::Setl_rm8,
        Code::Setge_rm8,
        Code::Setle_rm8,
        Code::Setg_rm8,
    ] {
        t.push((c, setcc));
    }

    // === SHLD / SHRD ===
    t.push((Code::Shld_rm64_r64_imm8, |rng: &mut dyn RngCore, c| {
        Instruction::with3(c, pick64(rng), pick64(rng), rng.next_u32() % 64).unwrap_or_default()
    }));
    t.push((Code::Shld_rm64_r64_CL, |rng: &mut dyn RngCore, c| {
        Instruction::with3(c, pick64(rng), pick64(rng), Register::CL).unwrap_or_default()
    }));
    t.push((Code::Shrd_rm64_r64_imm8, |rng: &mut dyn RngCore, c| {
        Instruction::with3(c, pick64(rng), pick64(rng), rng.next_u32() % 64).unwrap_or_default()
    }));
    t.push((Code::Shrd_rm64_r64_CL, |rng: &mut dyn RngCore, c| {
        Instruction::with3(c, pick64(rng), pick64(rng), Register::CL).unwrap_or_default()
    }));
    t.push((Code::Shld_rm32_r32_imm8, |rng: &mut dyn RngCore, c| {
        Instruction::with3(c, pick32(rng), pick32(rng), rng.next_u32() % 32).unwrap_or_default()
    }));
    t.push((Code::Shld_rm32_r32_CL, |rng: &mut dyn RngCore, c| {
        Instruction::with3(c, pick32(rng), pick32(rng), Register::CL).unwrap_or_default()
    }));
    t.push((Code::Shrd_rm32_r32_imm8, |rng: &mut dyn RngCore, c| {
        Instruction::with3(c, pick32(rng), pick32(rng), rng.next_u32() % 32).unwrap_or_default()
    }));
    t.push((Code::Shrd_rm32_r32_CL, |rng: &mut dyn RngCore, c| {
        Instruction::with3(c, pick32(rng), pick32(rng), Register::CL).unwrap_or_default()
    }));
    t.push((Code::Shld_rm16_r16_imm8, shld_imm));
    t.push((Code::Shld_rm16_r16_CL, shld_cl));
    t.push((Code::Shrd_rm16_r16_imm8, shld_imm));
    t.push((Code::Shrd_rm16_r16_CL, shld_cl));

    // === XADD reg, reg ===
    t.push((Code::Xadd_rm64_r64, rm64_r64));
    t.push((Code::Xadd_rm32_r32, rm32_r32));
    t.push((Code::Xadd_rm16_r16, rm16_r16));
    t.push((Code::Xadd_rm8_r8, rm8_r8));
    t.push((Code::Xadd_rm64_r64, lock_rm64_r64));
    t.push((Code::Xadd_rm32_r32, lock_rm32_r32));
    t.push((Code::Xadd_rm16_r16, lock_rm16_r16));
    t.push((Code::Xadd_rm8_r8, lock_rm8_r8));

    // === Widening conversions ===
    t.push((Code::Cbw, no_operand));
    t.push((Code::Cwde, no_operand));
    t.push((Code::Cdqe, no_operand));
    t.push((Code::Cwd, no_operand));
    t.push((Code::Cdq, no_operand));
    t.push((Code::Cqo, no_operand));

    // === Flag manipulation ===
    t.push((Code::Clc, no_operand));
    t.push((Code::Stc, no_operand));
    t.push((Code::Cmc, no_operand));
    t.push((Code::Cld, no_operand));
    t.push((Code::Std, no_operand));
    t.push((Code::Lahf, no_operand));
    t.push((Code::Sahf, no_operand));

    // === CRC32 ===
    push_if(
        &mut t,
        available_features,
        Code::Crc32_r32_rm8,
        crc32_r32_r8,
        X86Features::SSE42,
    );
    push_if(
        &mut t,
        available_features,
        Code::Crc32_r32_rm16,
        crc32_r32_r16,
        X86Features::SSE42,
    );
    push_if(
        &mut t,
        available_features,
        Code::Crc32_r32_rm32,
        r32_rm32,
        X86Features::SSE42,
    );
    push_if(
        &mut t,
        available_features,
        Code::Crc32_r64_rm8,
        crc32_r64_r8,
        X86Features::SSE42,
    );
    push_if(
        &mut t,
        available_features,
        Code::Crc32_r64_rm64,
        r64_rm64,
        X86Features::SSE42,
    );

    // === ADCX / ADOX ===
    push_if(
        &mut t,
        available_features,
        Code::Adcx_r64_rm64,
        r64_rm64,
        X86Features::ADX,
    );
    push_if(
        &mut t,
        available_features,
        Code::Adcx_r32_rm32,
        r32_rm32,
        X86Features::ADX,
    );
    push_if(
        &mut t,
        available_features,
        Code::Adox_r64_rm64,
        r64_rm64,
        X86Features::ADX,
    );
    push_if(
        &mut t,
        available_features,
        Code::Adox_r32_rm32,
        r32_rm32,
        X86Features::ADX,
    );

    // === CMPXCHG reg, reg (no LOCK prefix = legal reg-reg form) ===
    t.push((Code::Cmpxchg_rm64_r64, rm64_r64));
    t.push((Code::Cmpxchg_rm32_r32, rm32_r32));
    t.push((Code::Cmpxchg_rm16_r16, rm16_r16));
    t.push((Code::Cmpxchg_rm8_r8, rm8_r8));
    t.push((Code::Cmpxchg_rm64_r64, lock_rm64_r64));
    t.push((Code::Cmpxchg_rm32_r32, lock_rm32_r32));
    t.push((Code::Cmpxchg_rm16_r16, lock_rm16_r16));
    t.push((Code::Cmpxchg_rm8_r8, lock_rm8_r8));

    // === Remaining scalar/stack/address helpers ===
    push_if(
        &mut t,
        available_features,
        Code::Rdpid_r32,
        unary32,
        X86Features::RDPID,
    );
    push_if(
        &mut t,
        available_features,
        Code::Rdpid_r64,
        unary64,
        X86Features::RDPID,
    );
    t.push((Code::Xlat_m8, xlat));
    push_if(
        &mut t,
        available_features,
        Code::Movbe_r16_m16,
        movbe_load16,
        X86Features::MOVBE,
    );
    push_if(
        &mut t,
        available_features,
        Code::Movbe_r32_m32,
        movbe_load32,
        X86Features::MOVBE,
    );
    push_if(
        &mut t,
        available_features,
        Code::Movbe_r64_m64,
        movbe_load64,
        X86Features::MOVBE,
    );
    push_if(
        &mut t,
        available_features,
        Code::Movbe_m16_r16,
        movbe_store16,
        X86Features::MOVBE,
    );
    push_if(
        &mut t,
        available_features,
        Code::Movbe_m32_r32,
        movbe_store32,
        X86Features::MOVBE,
    );
    push_if(
        &mut t,
        available_features,
        Code::Movbe_m64_r64,
        movbe_store64,
        X86Features::MOVBE,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Andn_r32_r32_rm32,
        rrr32,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Blsi_r32_rm32,
        rr32,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Blsi_r64_rm64,
        rr64,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Blsmsk_r32_rm32,
        rr32,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Blsmsk_r64_rm64,
        rr64,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Blsr_r32_rm32,
        rr32,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Blsr_r64_rm64,
        rr64,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Andn_r64_r64_rm64,
        rrr64,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Pext_r32_r32_rm32,
        rrr32,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Pext_r64_r64_rm64,
        rrr64,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Pdep_r32_r32_rm32,
        rrr32,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Pdep_r64_r64_rm64,
        rrr64,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Mulx_r32_r32_rm32,
        rrr32,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Mulx_r64_r64_rm64,
        rrr64,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Bzhi_r32_rm32_r32,
        rrr32,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Bzhi_r64_rm64_r64,
        rrr64,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Bextr_r32_rm32_r32,
        rrr32,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Bextr_r64_rm64_r64,
        rrr64,
        X86Features::BMI1,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Shlx_r32_rm32_r32,
        rrr32,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Shlx_r64_rm64_r64,
        rrr64,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Rorx_r32_rm32_imm8,
        rorx32,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Rorx_r64_rm64_imm8,
        rorx64,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Sarx_r32_rm32_r32,
        rrr32,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Sarx_r64_rm64_r64,
        rrr64,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Shrx_r32_rm32_r32,
        rrr32,
        X86Features::BMI2,
    );
    push_if(
        &mut t,
        available_features,
        Code::VEX_Shrx_r64_rm64_r64,
        rrr64,
        X86Features::BMI2,
    );
    for code in [
        Code::VEX_Vpmaskmovd_xmm_xmm_m128,
        Code::VEX_Vpmaskmovd_ymm_ymm_m256,
        Code::VEX_Vpmaskmovq_xmm_xmm_m128,
        Code::VEX_Vpmaskmovq_ymm_ymm_m256,
        Code::VEX_Vpmaskmovd_m128_xmm_xmm,
        Code::VEX_Vpmaskmovd_m256_ymm_ymm,
        Code::VEX_Vpmaskmovq_m128_xmm_xmm,
        Code::VEX_Vpmaskmovq_m256_ymm_ymm,
    ] {
        t.push((code, vpmaskmov));
    }
    t.push((Code::VEX_Vmaskmovdqu_rDI_xmm_xmm, vpmaskmov));

    // === Remaining scalar/stack/address helpers ===
    for &c in &[
        Code::Add_AX_imm16,
        Code::Or_AX_imm16,
        Code::Adc_AX_imm16,
        Code::Sbb_AX_imm16,
        Code::And_AX_imm16,
        Code::Sub_AX_imm16,
        Code::Xor_AX_imm16,
        Code::Cmp_AX_imm16,
        Code::Test_AX_imm16,
    ] {
        t.push((c, ax_imm16));
    }

    t.push((Code::Push_r16, unary16));
    t.push((Code::Push_r64, unary64));
    t.push((Code::Pop_r16, unary16));
    t.push((Code::Pop_r64, unary64));
    t.push((Code::Push_imm16, push_imm16));
    t.push((Code::Pushq_imm32, push_imm32));
    t.push((Code::Pushw_imm8, push_imm8));
    t.push((Code::Pushq_imm8, push_imm8));
    t.push((Code::Push_rm16, unary16));
    t.push((Code::Push_rm64, unary64));
    t.push((Code::Pop_rm16, unary16));
    t.push((Code::Pop_rm64, unary64));
    t.push((Code::Pushfw, no_operand));
    t.push((Code::Pushfq, no_operand));
    t.push((Code::Popfw, no_operand));
    t.push((Code::Popfq, no_operand));
    t.push((Code::Enterw_imm16_imm8, enter_imm16_imm8));
    t.push((Code::Enterq_imm16_imm8, enter_imm16_imm8));
    t.push((Code::Leavew, no_operand));
    t.push((Code::Leaveq, no_operand));

    t.push((Code::Movsxd_r16_rm16, r16_rm16));
    t.push((Code::Movsxd_r32_rm32, r32_rm32));

    t.push((Code::Lea_r16_m, lea16));
    t.push((Code::Lea_r32_m, lea32));
    t.push((Code::Lea_r64_m, lea64));

    t.push((Code::Xchg_r16_AX, xchg_ax));
    t.push((Code::Xchg_r32_EAX, xchg_eax));
    t.push((Code::Xchg_r64_RAX, xchg_rax));

    t.push((Code::Mov_AL_moffs8, mov_al_moffs8));
    t.push((Code::Mov_AX_moffs16, mov_ax_moffs16));
    t.push((Code::Mov_EAX_moffs32, mov_eax_moffs32));
    t.push((Code::Mov_RAX_moffs64, mov_rax_moffs64));
    t.push((Code::Mov_moffs8_AL, mov_moffs8_al));
    t.push((Code::Mov_moffs16_AX, mov_moffs16_ax));
    t.push((Code::Mov_moffs32_EAX, mov_moffs32_eax));
    t.push((Code::Mov_moffs64_RAX, mov_moffs64_rax));

    for &c in &[
        Code::Sal_rm8_imm8,
        Code::Sal_rm16_imm8,
        Code::Sal_rm32_imm8,
        Code::Sal_rm64_imm8,
    ] {
        t.push((
            c,
            match c {
                Code::Sal_rm8_imm8 => shift8_imm,
                Code::Sal_rm16_imm8 => shift16_imm,
                Code::Sal_rm32_imm8 => shift32_imm,
                _ => shift64_imm,
            },
        ));
    }
    for &c in &[
        Code::Sal_rm8_1,
        Code::Sal_rm16_1,
        Code::Sal_rm32_1,
        Code::Sal_rm64_1,
    ] {
        t.push((
            c,
            match c {
                Code::Sal_rm8_1 => |rng: &mut dyn RngCore, code| {
                    Instruction::with2(code, pick8(rng), 1_i32).unwrap_or_default()
                },
                Code::Sal_rm16_1 => |rng: &mut dyn RngCore, code| {
                    Instruction::with2(code, pick16(rng), 1_i32).unwrap_or_default()
                },
                Code::Sal_rm32_1 => |rng: &mut dyn RngCore, code| {
                    Instruction::with2(code, pick32(rng), 1_i32).unwrap_or_default()
                },
                _ => |rng: &mut dyn RngCore, code| {
                    Instruction::with2(code, pick64(rng), 1_i32).unwrap_or_default()
                },
            },
        ));
    }
    t.push((Code::Sal_rm8_CL, r8_cl));
    t.push((Code::Sal_rm16_CL, r16_cl));
    t.push((Code::Sal_rm32_CL, r32_cl));
    t.push((Code::Sal_rm64_CL, r64_cl));

    t.push((Code::Test_rm8_imm8, test_rm8_imm8));
    t.push((Code::Test_rm16_imm16, test_rm16_imm16));
    t.push((Code::Test_rm32_imm32, test_rm32_imm32));
    t.push((Code::Test_rm64_imm32, test_rm64_imm32));

    t.push((Code::Pause, no_operand));
    t.push((Code::Wait, no_operand));
    t.push((Code::Fldcw_m2byte, x87_m2byte));
    t.push((Code::Fnstcw_m2byte, x87_m2byte));
    t.push((Code::Fstcw_m2byte, x87_m2byte));
    t.push((Code::Fnstsw_m2byte, x87_m2byte));
    t.push((Code::Fstsw_m2byte, x87_m2byte));
    t.push((Code::Fnstsw_AX, x87_ax));
    t.push((Code::Fstsw_AX, x87_ax));
    t.push((Code::Fnclex, no_operand));
    t.push((Code::Fclex, no_operand));
    t.push((Code::Fninit, no_operand));
    t.push((Code::Finit, no_operand));
    t.push((Code::Fnop, no_operand));
    t.push((Code::Nopw, no_operand));
    t.push((Code::Nopd, no_operand));
    t.push((Code::Nopq, no_operand));
    t.push((Code::Nop_rm16, nop_rm16));
    t.push((Code::Nop_rm32, nop_rm32));
    t.push((Code::Nop_rm64, nop_rm64));
    t.push((Code::Reservednop_rm32_r32_0F0D, reservednop_rr32));
    t.push((Code::Reservednop_rm64_r64_0F0D, reservednop_rr64));
    t.push((Code::Reservednop_rm16_r16_0F18, reservednop_rr16));
    t.push((Code::Reservednop_rm32_r32_0F18, reservednop_rr32));
    t.push((Code::Reservednop_rm64_r64_0F18, reservednop_rr64));
    t.push((Code::Reservednop_rm16_r16_0F19, reservednop_rr16));
    t.push((Code::Reservednop_rm32_r32_0F19, reservednop_rr32));
    t.push((Code::Reservednop_rm64_r64_0F19, reservednop_rr64));
    t.push((Code::Reservednop_rm16_r16_0F1A, reservednop_rr16));
    t.push((Code::Reservednop_rm32_r32_0F1A, reservednop_rr32));
    t.push((Code::Reservednop_rm64_r64_0F1A, reservednop_rr64));
    t.push((Code::Reservednop_rm16_r16_0F1B, reservednop_rr16));
    t.push((Code::Reservednop_rm32_r32_0F1B, reservednop_rr32));
    t.push((Code::Reservednop_rm64_r64_0F1B, reservednop_rr64));
    t.push((Code::Reservednop_rm16_r16_0F1C, reservednop_rr16));
    t.push((Code::Reservednop_rm32_r32_0F1C, reservednop_rr32));
    t.push((Code::Reservednop_rm64_r64_0F1C, reservednop_rr64));
    t.push((Code::Reservednop_rm16_r16_0F1D, reservednop_rr16));
    t.push((Code::Reservednop_rm32_r32_0F1D, reservednop_rr32));
    t.push((Code::Reservednop_rm64_r64_0F1D, reservednop_rr64));
    t.push((Code::Reservednop_rm16_r16_0F1E, reservednop_rr16));
    t.push((Code::Reservednop_rm32_r32_0F1E, reservednop_rr32));
    t.push((Code::Reservednop_rm64_r64_0F1E, reservednop_rr64));
    t.push((Code::Reservednop_rm16_r16_0F1F, reservednop_rr16));
    t.push((Code::Reservednop_rm32_r32_0F1F, reservednop_rr32));
    t.push((Code::Reservednop_rm64_r64_0F1F, reservednop_rr64));

    for &c in &[
        Code::Lfence,
        Code::Lfence_E9,
        Code::Lfence_EA,
        Code::Lfence_EB,
        Code::Lfence_EC,
        Code::Lfence_ED,
        Code::Lfence_EE,
        Code::Lfence_EF,
        Code::Mfence,
        Code::Mfence_F1,
        Code::Mfence_F2,
        Code::Mfence_F3,
        Code::Mfence_F4,
        Code::Mfence_F5,
        Code::Mfence_F6,
        Code::Mfence_F7,
        Code::Sfence,
        Code::Sfence_F9,
        Code::Sfence_FA,
        Code::Sfence_FB,
        Code::Sfence_FC,
        Code::Sfence_FD,
        Code::Sfence_FE,
        Code::Sfence_FF,
    ] {
        t.push((c, no_operand));
    }

    t.push((Code::Clflush_m8, mem64_no_src));
    t.push((Code::Ldmxcsr_m32, mxcsr_m32));
    t.push((Code::Stmxcsr_m32, mxcsr_m32));
    for &c in LEGACY_SSE_BINARY_SINGLE_CODES {
        t.push((c, xmm_rr));
    }
    for &c in LEGACY_SSE_COMPARE_SINGLE_CODES {
        t.push((c, xmm_rr_imm8));
    }
    for &c in AVX_COMPARE_XMM_SINGLE_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rrr_imm8,
            X86Features::AVX,
        );
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rrm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_COMPARE_YMM_SINGLE_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            ymm_rrr_imm8,
            X86Features::AVX,
        );
        push_if(
            &mut t,
            available_features,
            c,
            ymm_rrm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX256_UNARY_SINGLE_CODES {
        push_if(&mut t, available_features, c, ymm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_rm, X86Features::AVX);
    }
    for &c in AVX256_BINARY_SINGLE_CODES {
        push_if(&mut t, available_features, c, ymm_rrr, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_rrm, X86Features::AVX);
    }
    for &c in AVX_BLENDV_XMM_SINGLE_CODES {
        push_if(&mut t, available_features, c, xmm_rrrr, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_rrmr, X86Features::AVX);
    }
    for &c in AVX_BLENDV_YMM_SINGLE_CODES {
        push_if(&mut t, available_features, c, ymm_rrrr, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_rrmr, X86Features::AVX);
    }
    for &c in AVX_XMM_TEST_SINGLE_CODES {
        push_if(&mut t, available_features, c, xmm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_rm, X86Features::AVX);
    }
    for &c in AVX_YMM_TEST_SINGLE_CODES {
        push_if(&mut t, available_features, c, ymm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_rm, X86Features::AVX);
    }
    for &c in AVX_INT_XMM_BINARY_SINGLE_CODES {
        push_if(&mut t, available_features, c, xmm_rrr, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_rrm, X86Features::AVX);
    }
    for &c in AVX_INT_XMM_UNARY_SINGLE_CODES {
        push_if(&mut t, available_features, c, xmm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_rm, X86Features::AVX);
    }
    for &c in AVX_INT_XMM_PMOV_SINGLE_CODES {
        push_if(&mut t, available_features, c, xmm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_rm, X86Features::AVX);
    }
    for &c in AVX_INT_XMM_REG_IMM8_SINGLE_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rr_reg_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_XMM_XMM_R32M16_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_xmm_r32m16_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_XMM_XMM_R64M16_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_xmm_r64m16_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_R32_XMM_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            r32_xmm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_R64_XMM_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            r64_xmm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_R32M8_XMM_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            r32m8_xmm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_R64M8_XMM_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            r64m8_xmm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_R32M16_XMM_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            r32m16_xmm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_R64M16_XMM_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            r64m16_xmm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_RM32_XMM_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            rm32_xmm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_R64M32_XMM_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            r64m32_xmm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_XMM_XMM_R32M8_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_xmm_r32m8_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_XMM_XMM_R64M8_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_xmm_r64m8_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_XMM_XMM_XMMM32_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_xmm_xmmm32_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_XMM_XMM_RM32_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_xmm_rm32_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_XMM_XMM_RM64_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_xmm_rm64_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_YMM_YMM_XMMM128_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            ymm_ymm_xmmm128_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_XMMM128_YMM_IMM8_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmmm128_ymm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_R32_FROM_XMM_SINGLE_CODES {
        push_if(&mut t, available_features, c, r32_xmm, X86Features::AVX);
    }
    for &c in AVX_INT_R64_FROM_XMM_SINGLE_CODES {
        push_if(&mut t, available_features, c, r64_xmm, X86Features::AVX);
    }
    for &c in AVX_INT_YMM_BINARY_SINGLE_CODES {
        push_if(&mut t, available_features, c, ymm_rrr, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_rrm, X86Features::AVX);
    }
    for &c in AVX_INT_YMM_UNARY_SINGLE_CODES {
        push_if(&mut t, available_features, c, ymm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_rm, X86Features::AVX);
    }
    for &c in AVX_INT_YMM_PMOV_SINGLE_CODES {
        push_if(&mut t, available_features, c, ymm_xmm_src, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_mem_src, X86Features::AVX);
    }
    for &c in AVX_INT_YMM_XMM_BINARY_SINGLE_CODES {
        push_if(&mut t, available_features, c, ymm_rrx, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_rrm128, X86Features::AVX);
    }
    for &c in AVX_INT_YMM_REG_IMM8_SINGLE_CODES {
        push_if(&mut t, available_features, c, ymm_rr_imm8, X86Features::AVX);
    }
    for &c in AVX_INT_R32_FROM_YMM_SINGLE_CODES {
        push_if(&mut t, available_features, c, r32_ymm, X86Features::AVX);
    }
    for &c in AVX_INT_R64_FROM_YMM_SINGLE_CODES {
        push_if(&mut t, available_features, c, r64_ymm, X86Features::AVX);
    }
    for &c in AVX_XMM_FROM_YMM_UNARY_SINGLE_CODES {
        push_if(&mut t, available_features, c, xmm_ymm_src, X86Features::AVX);
        push_if(
            &mut t,
            available_features,
            c,
            xmm_mem256_src,
            X86Features::AVX,
        );
    }
    for &c in AVX256_IMM8_SINGLE_CODES {
        push_if(&mut t, available_features, c, ymm_rr_imm8, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_rm_imm8, X86Features::AVX);
    }
    for &c in AVX_INT_XMM_IMM8_SINGLE_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rrr_imm8,
            X86Features::AVX,
        );
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rrm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_INT_YMM_IMM8_SINGLE_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            ymm_rrr_imm8,
            X86Features::AVX,
        );
        push_if(
            &mut t,
            available_features,
            c,
            ymm_rrm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX256_BLEND_SINGLE_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            ymm_rrr_imm8,
            X86Features::AVX,
        );
        push_if(
            &mut t,
            available_features,
            c,
            ymm_rrm_imm8,
            X86Features::AVX,
        );
    }
    for &c in AVX_MOVE_XMM_RM32_CODES {
        push_if(&mut t, available_features, c, xmm_r32, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_m32, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMM_M32_ONLY_CODES {
        push_if(&mut t, available_features, c, xmm_m32, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMM_XMM_CODES {
        push_if(&mut t, available_features, c, xmm_xmm_src, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMM_XMM_CODES {
        push_if(&mut t, available_features, c, ymm_xmm_src, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMM_RM64_CODES {
        push_if(&mut t, available_features, c, xmm_r64, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_m64, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMM_XMMM8_CODES {
        push_if(&mut t, available_features, c, xmm_xmm_src, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_m8, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMM_XMMM8_CODES {
        push_if(&mut t, available_features, c, ymm_xmm_src, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_m8, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMM_XMMM16_CODES {
        push_if(&mut t, available_features, c, xmm_xmm_src, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_m16, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMM_XMMM16_CODES {
        push_if(&mut t, available_features, c, ymm_xmm_src, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_m16, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMM_XMMM32_CODES {
        push_if(&mut t, available_features, c, xmm_xmm_src, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_m32, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMM_XMMM32_CODES {
        push_if(&mut t, available_features, c, ymm_xmm_src, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_mem_src, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMM_XMMM64_CODES {
        push_if(&mut t, available_features, c, xmm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_m64, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMM_XMMM64_CODES {
        push_if(&mut t, available_features, c, ymm_xmm_src, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_mem_src, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMM_XMMM128_CODES {
        push_if(&mut t, available_features, c, xmm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, xmm_rm, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMM_YMMM256_CODES {
        push_if(&mut t, available_features, c, ymm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, ymm_rm, X86Features::AVX);
    }
    for &c in AVX_MOVE_RM32_XMM_CODES {
        push_if(&mut t, available_features, c, r32_xmm, X86Features::AVX);
        push_if(&mut t, available_features, c, m32_xmm, X86Features::AVX);
    }
    for &c in AVX_MOVE_RM64_XMM_CODES {
        push_if(&mut t, available_features, c, r64_xmm, X86Features::AVX);
        push_if(&mut t, available_features, c, m64_xmm, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMMM64_XMM_CODES {
        push_if(&mut t, available_features, c, xmm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, m64_xmm, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMMM128_XMM_CODES {
        push_if(&mut t, available_features, c, xmm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, m128_xmm, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMMM256_YMM_CODES {
        push_if(&mut t, available_features, c, ymm_rr, X86Features::AVX);
        push_if(&mut t, available_features, c, m256_ymm, X86Features::AVX);
    }
    for &c in AVX_MOVE_M128_XMM_CODES {
        push_if(&mut t, available_features, c, m128_xmm, X86Features::AVX);
    }
    for &c in AVX_MOVE_M256_YMM_CODES {
        push_if(&mut t, available_features, c, m256_ymm, X86Features::AVX);
    }
    for &c in AVX_MOVE_XMM_M128_CODES {
        push_if(&mut t, available_features, c, xmm_m128, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMM_M256_CODES {
        push_if(&mut t, available_features, c, ymm_m256, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMM_M32_ONLY_CODES {
        push_if(&mut t, available_features, c, ymm_mem_src, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMM_M64_ONLY_CODES {
        push_if(&mut t, available_features, c, ymm_mem_src, X86Features::AVX);
    }
    for &c in AVX_MOVE_YMM_M128_ONLY_CODES {
        push_if(&mut t, available_features, c, ymm_mem_src, X86Features::AVX);
    }
    for &c in AVX_MXCSR_SINGLE_CODES {
        push_if(&mut t, available_features, c, mxcsr_m32, X86Features::AVX);
    }
    for &c in AESNI_SINGLE_CODES {
        push_if(&mut t, available_features, c, xmm_rm, X86Features::AES);
        push_if(&mut t, available_features, c, xmm_rr, X86Features::AES);
    }
    for &c in AESNI_IMM8_SINGLE_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rm_aeskeygenassist_imm8,
            X86Features::AES,
        );
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rr_aeskeygenassist_imm8,
            X86Features::AES,
        );
    }
    for &c in SHA_BINARY_SINGLE_CODES {
        push_if(&mut t, available_features, c, xmm_rm, X86Features::SHA);
        push_if(&mut t, available_features, c, xmm_rr, X86Features::SHA);
    }
    for &c in SHA_IMM8_SINGLE_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rm_sha1rnds4_imm8_noncanonical,
            X86Features::SHA,
        );
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rm_sha1rnds4_imm8,
            X86Features::SHA,
        );
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rr_sha1rnds4_imm8_noncanonical,
            X86Features::SHA,
        );
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rr_sha1rnds4_imm8,
            X86Features::SHA,
        );
    }
    for &c in PCLMUL_SINGLE_CODES {
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rm_pclmulqdq_imm8_noncanonical,
            X86Features::PCLMULQDQ,
        );
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rm_pclmulqdq_imm8,
            X86Features::PCLMULQDQ,
        );
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rr_pclmulqdq_imm8_noncanonical,
            X86Features::PCLMULQDQ,
        );
        push_if(
            &mut t,
            available_features,
            c,
            xmm_rr_pclmulqdq_imm8,
            X86Features::PCLMULQDQ,
        );
    }
    t.push((Code::Movnti_m32_r32, movnti_m32_r32));
    t.push((Code::Movnti_m64_r64, movnti_m64_r64));
    t.push((Code::Movntss_m32_xmm, m32_xmm));
    t.push((Code::Movntsd_m64_xmm, m64_xmm));
    for code in [
        Code::Fxsave_m512byte,
        Code::Fxsave64_m512byte,
        Code::Fxrstor_m512byte,
        Code::Fxrstor64_m512byte,
        Code::Fnsave_m94byte,
        Code::Fnsave_m108byte,
        Code::Frstor_m94byte,
        Code::Frstor_m108byte,
    ] {
        t.push((code, mem64_no_src));
    }
    t.push((Code::Fbld_m80bcd, mem64_no_src));
    t.push((Code::Fbstp_m80bcd, mem64_no_src));
    t.push((Code::Prefetch_m8, mem64_no_src));
    t.push((Code::Prefetchnta_m8, mem64_no_src));
    t.push((Code::Prefetcht0_m8, mem64_no_src));
    t.push((Code::Prefetcht1_m8, mem64_no_src));
    t.push((Code::Prefetcht2_m8, mem64_no_src));
    push_if(
        &mut t,
        available_features,
        Code::Prefetchw_m8,
        mem64_no_src,
        X86Features::PREFETCHW,
    );
    push_if(
        &mut t,
        available_features,
        Code::Prefetchwt1_m8,
        mem64_no_src,
        X86Features::PREFETCHWT1,
    );
    push_if(
        &mut t,
        available_features,
        Code::Clflushopt_m8,
        mem64_no_src,
        X86Features::CLFLUSHOPT,
    );
    push_if(
        &mut t,
        available_features,
        Code::Clwb_m8,
        mem64_no_src,
        X86Features::CLWB,
    );
    push_if(
        &mut t,
        available_features,
        Code::Endbr64,
        no_operand,
        X86Features::CET_IBT,
    );
    push_if(
        &mut t,
        available_features,
        Code::Endbr32,
        no_operand,
        X86Features::CET_IBT,
    );

    t.push((Code::Cmpxchg8b_m64, mem64_no_src));
    t.push((Code::Cmpxchg16b_m128, mem128_no_src));

    for &c in &[
        Code::Movsb_m8_m8,
        Code::Movsw_m16_m16,
        Code::Movsd_m32_m32,
        Code::Movsq_m64_m64,
        Code::Cmpsb_m8_m8,
        Code::Cmpsw_m16_m16,
        Code::Cmpsd_m32_m32,
        Code::Cmpsq_m64_m64,
        Code::Stosb_m8_AL,
        Code::Stosw_m16_AX,
        Code::Stosd_m32_EAX,
        Code::Stosq_m64_RAX,
        Code::Lodsb_AL_m8,
        Code::Lodsw_AX_m16,
        Code::Lodsd_EAX_m32,
        Code::Lodsq_RAX_m64,
        Code::Scasb_AL_m8,
        Code::Scasw_AX_m16,
        Code::Scasd_EAX_m32,
        Code::Scasq_RAX_m64,
    ] {
        t.push((c, string_builder));
    }

    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    use crate::state::{FpRegisterFormat, MemoryLayout, TestRequest};
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    const GENERATOR_TEST_STACK_SIZE: usize = 32 * 1024 * 1024;

    #[test]
    fn deterministic_cases_cover_legacy_adjust_forms() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0x6164_6a75_7374_7838);
                for code in [
                    Code::Aaa,
                    Code::Aad_imm8,
                    Code::Aam_imm8,
                    Code::Aas,
                    Code::Daa,
                    Code::Das,
                    Code::Salc,
                ] {
                    let case = deterministic_case_for_code(
                        &mut rng,
                        GuestMode::X86,
                        false,
                        X86Features::all_known(),
                        code,
                    )
                    .unwrap_or_else(|| panic!("missing deterministic case for {code:?}"));
                    assert!(
                        requested_code_matches_program(code, &case.instructions),
                        "deterministic case lost {code:?}"
                    );
                }
            })
            .expect("spawn legacy adjust assertion worker")
            .join()
            .expect("legacy adjust assertion worker completed");
    }

    #[test]
    fn trace_guided_case_accepts_register_only_sequences() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_6972);
        let encoded = [
            0x48, 0x31, 0xd8, // xor rax, rbx
            0x48, 0x01, 0xc8, // add rax, rcx
            0x48, 0xc1, 0xc0, 0x07, // rol rax, 7
        ];
        let case = trace_guided_case(&mut rng, GuestMode::X86_64, &encoded)
            .expect("register-only trace window");

        assert_eq!(case.kind, CaseKind::TraceGuided);
        assert_eq!(case.instructions.len(), 3);
        assert_eq!(case.request.code_len as usize, encoded.len());
        assert_eq!(
            &case.request.instruction_starts[..encoded.len()],
            &[1, 0, 0, 1, 0, 0, 1, 0, 0, 0]
        );
    }

    #[test]
    fn trace_guided_case_uses_raw_mmx_register_state() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_6d6d);
        let encoded = [
            0x0f, 0x6e, 0xfb, // movd mm7, ebx
            0x0f, 0x62, 0xf9, // punpckldq mm7, mm1
            0x0f, 0x6f, 0xcc, // movq mm1, mm4
        ];
        let case = trace_guided_case(&mut rng, GuestMode::X86, &encoded).expect("MMX trace window");

        assert_eq!(case.request.fp_register_format, FpRegisterFormat::Mmx);
        assert_eq!(case.request.x87_top, 0);
        assert_eq!(case.request.x87_tag_abridged, 0xff);
    }

    #[test]
    fn trace_guided_variants_cover_structured_edge_states() {
        let program =
            trace_guided_program(GuestMode::X86, &[0x01, 0xd8], TraceGuidedOptions::default())
                .expect("register-only trace program");
        assert_trace_state_profile(&program, 1);
        assert_trace_state_profile(&program, 2);
        assert_trace_state_profile(&program, 5);
    }

    #[inline(never)]
    fn assert_trace_state_profile(program: &TraceGuidedProgram, variant: usize) {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_6564 ^ variant as u64);
        let case =
            build_trace_guided_case_variant(&mut rng, program, variant).expect("trace variant");
        match variant {
            1 => {
                assert_eq!(case.request.gpr[0], 0);
                assert_eq!(case.request.xmm[0], [0; VECTOR_REG_SIZE]);
            }
            2 => {
                assert_eq!(case.request.gpr[0], u32::MAX as u64);
                assert_eq!(case.request.gpr[8], 0);
                assert_eq!(case.request.xmm[0], [0xff; VECTOR_REG_SIZE]);
                assert_eq!(case.request.xmm[8], [0; VECTOR_REG_SIZE]);
            }
            5 => {
                assert_eq!(case.request.gpr[0], 0);
                assert_eq!(case.request.gpr[1], 1);
                assert_eq!(case.request.gpr[2], u32::MAX as u64);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn trace_guided_case_rejects_memory_and_control_flow() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_726a);

        assert!(
            trace_guided_case(&mut rng, GuestMode::X86_64, &[0x48, 0x8b, 0x00]).is_none(),
            "memory load must be rejected"
        );
        assert!(
            trace_guided_case(&mut rng, GuestMode::X86_64, &[0x75, 0x00]).is_none(),
            "conditional branch must be rejected"
        );
        assert!(
            trace_guided_case(&mut rng, GuestMode::X86_64, &[0x0f, 0x31]).is_none(),
            "non-deterministic instruction must be rejected"
        );
        assert!(
            trace_guided_case(&mut rng, GuestMode::X86_64, &[0x48, 0x0f, 0xbc, 0xd2]).is_none(),
            "bsf has an undefined destination when its source is zero"
        );
        assert!(
            trace_guided_case(&mut rng, GuestMode::X86, &[0xde, 0xc1]).is_none(),
            "x87 arithmetic requires an ext80-capable request state"
        );
    }

    #[test]
    fn trace_guided_case_rejects_nonfinal_cross86_exits() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_6465);

        assert!(
            trace_guided_case(
                &mut rng,
                GuestMode::X86_64,
                &[
                    0x48, 0xf7, 0xf9, // idiv rcx
                    0x48, 0x83, 0xc4, 0x20, // add rsp, 0x20
                ],
            )
            .is_none(),
            "cross86 terminates the translated block at a possible integer divide exit"
        );
        assert!(
            trace_guided_program(
                GuestMode::X86_64,
                &[0x48, 0xf7, 0xf9],
                TraceGuidedOptions::default()
            )
            .is_some(),
            "a possible integer divide exit is self-contained at the end of the window"
        );
    }

    #[test]
    fn trace_guided_memory_case_preserves_displacement_relationships() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_6d65);
        let encoded = [
            0x48, 0x8b, 0x43, 0x20, // mov rax, [rbx + 0x20]
            0x48, 0x01, 0xc8, // add rax, rcx
            0x48, 0x89, 0x43, 0x28, // mov [rbx + 0x28], rax
        ];
        let case = trace_guided_memory_case(&mut rng, GuestMode::X86_64, &encoded)
            .expect("base-relative trace window");
        let first = case.request.gpr[3] + 0x20;
        let second = case.request.gpr[3] + 0x28;
        let memory = case.request.mem_base..case.request.mem_base + u64::from(case.request.mem_len);

        assert!(memory.contains(&first));
        assert!(memory.contains(&second));
        assert_eq!(second - first, 8);
    }

    #[test]
    fn trace_guided_memory_case_rejects_mutated_address_registers() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_6d77);
        let encoded = [
            0x48, 0xff, 0xc3, // inc rbx
            0x48, 0x8b, 0x03, // mov rax, [rbx]
        ];

        assert!(trace_guided_memory_case(&mut rng, GuestMode::X86_64, &encoded).is_none());
    }

    #[test]
    fn trace_guided_control_case_accepts_closed_forward_cfg() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_6366);
        let encoded = [
            0x85, 0xc0, // test eax, eax
            0x75, 0x03, // jne target
            0x83, 0xc3, 0x01, // add ebx, 1
            0x90, // target: nop
        ];
        let case = trace_guided_control_case(&mut rng, GuestMode::X86_64, &encoded, false)
            .expect("closed forward CFG");

        assert_eq!(case.instructions.len(), 4);
        assert_ne!(case.undefined_flags_mask, 0);
    }

    #[test]
    fn trace_guided_control_case_accepts_closed_call_ret_cfg() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_7265);
        let encoded = [
            0xe8, 0x02, 0x00, 0x00, 0x00, // call callee
            0xeb, 0x01, // jmp done
            0xc3, // callee: ret
            0x90, // done: nop
        ];
        let case = trace_guided_control_case(&mut rng, GuestMode::X86_64, &encoded, false)
            .expect("closed call/ret CFG");

        assert_eq!(case.instructions.len(), 4);
        assert_ne!(case.undefined_flags_mask, 0);
    }

    #[test]
    fn trace_guided_control_case_rejects_overwritten_top_level_return_target() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_7274);

        assert!(trace_guided_control_case(&mut rng, GuestMode::X86_64, &[0xc3], false).is_some());
        assert!(
            trace_guided_control_case(
                &mut rng,
                GuestMode::X86_64,
                &[
                    0xff, 0x34, 0xc2, // push qword [rdx + rax*8]
                    0xc3, // ret
                ],
                true,
            )
            .is_none()
        );
    }

    #[test]
    fn trace_guided_control_case_rejects_loops_and_external_edges() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_6372);

        assert!(
            trace_guided_control_case(&mut rng, GuestMode::X86_64, &[0xeb, 0xfe], false).is_none()
        );
        assert!(
            trace_guided_control_case(&mut rng, GuestMode::X86_64, &[0x75, 0x7f], false).is_none()
        );
    }

    #[test]
    fn trace_guided_control_case_rejects_unmodeled_stack_frame_inputs() {
        let mut rng = StdRng::seed_from_u64(0x7472_6163_652d_6670);
        let leave_with_rbp_memory = [
            0x48, 0x8b, 0x45, 0xe0, // mov rax, [rbp - 0x20]
            0x48, 0x8b, 0x5d, 0xf8, // mov rbx, [rbp - 8]
            0xc9, // leave
            0xc3, // ret
        ];
        let explicit_rsp_frame = [
            0x48, 0x8d, 0x65, 0xd8, // lea rsp, [rbp - 0x28]
            0x5b, // pop rbx
            0x41, 0x5c, // pop r12
            0x41, 0x5d, // pop r13
            0x41, 0x5e, // pop r14
            0x41, 0x5f, // pop r15
            0x5d, // pop rbp
            0xc3, // ret
        ];

        assert!(
            trace_guided_control_case(&mut rng, GuestMode::X86_64, &leave_with_rbp_memory, true)
                .is_none()
        );
        assert!(
            trace_guided_control_case(&mut rng, GuestMode::X86_64, &explicit_rsp_frame, true)
                .is_none()
        );
    }

    #[test]
    fn deterministic_lowering_cases_include_multi_result_pressure() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0x6d75_6c78_7072_7373);
                let cases =
                    deterministic_lowering_hazard_cases(&mut rng, GuestMode::X86_64, true, false);
                let case = cases
                    .iter()
                    .find(|case| {
                        case.instructions
                            .iter()
                            .filter(|inst| inst.code() == Code::VEX_Mulx_r64_r64_rm64)
                            .count()
                            == 6
                    })
                    .unwrap_or_else(|| panic!("missing multi-result pressure case"));
                let mulx = case
                    .instructions
                    .iter()
                    .filter(|inst| inst.code() == Code::VEX_Mulx_r64_r64_rm64)
                    .collect::<Vec<_>>();
                let low_results = mulx
                    .iter()
                    .map(|inst| inst.op1_register())
                    .collect::<BTreeSet<_>>();

                assert_eq!(low_results.len(), 6);
                assert!(mulx.iter().all(|inst| {
                    inst.op0_register() == Register::RDX
                        && inst.op1_register() == inst.op2_register()
                }));
                assert_eq!(case.request.mem_len, 0);
            })
            .expect("spawn multi-result pressure generation test")
            .join()
            .expect("multi-result pressure generation test completed");
    }

    #[test]
    fn deterministic_fma_sequences_keep_cef_style_dependencies() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0xcef_f0a2_13);
                let cases = deterministic_fma_sequence_cases(&mut rng, GuestMode::X86_64);

                assert_eq!(cases.len(), 7);
                assert_eq!(
                    cases
                        .iter()
                        .filter(|case| case.kind == CaseKind::FocusedSequence)
                        .count(),
                    5
                );
                assert!(cases.iter().any(|case| {
                    case.kind == CaseKind::ControlFlow
                        && case.instructions.iter().any(|inst| {
                            inst.code() == Code::Loop_rel8_64_RCX
                                && inst.near_branch_target() == guest_encode_rip(GuestMode::X86_64)
                        })
                }));
                assert!(cases.iter().any(|case| {
                    case.instructions
                        .iter()
                        .any(|inst| inst.code() == Code::VEX_Vsubps_ymm_ymm_ymmm256)
                }));
                assert!(cases.iter().any(|case| {
                    case.instructions
                        .iter()
                        .any(|inst| inst.code() == Code::VEX_Vpmovzxbd_ymm_xmmm64)
                }));
                assert!(cases.iter().all(|case| {
                    case.instructions.iter().any(|inst| {
                        matches!(
                            inst.code(),
                            Code::VEX_Vfmadd213ps_ymm_ymm_ymmm256
                                | Code::VEX_Vfmaddsub213ps_ymm_ymm_ymmm256
                                | Code::VEX_Vfmsubadd213ps_ymm_ymm_ymmm256
                        )
                    })
                }));
                assert!(cases.iter().any(|case| {
                    case.instructions.iter().any(|inst| {
                        inst.code() == Code::VEX_Vfmadd231ps_ymm_ymm_ymmm256
                            && inst.op1_register() == Register::YMM10
                            && inst.op_kind(2) == OpKind::Memory
                    })
                }));
                assert!(cases.iter().any(|case| {
                    case.instructions
                        .iter()
                        .any(|inst| inst.code() == Code::VEX_Vperm2f128_ymm_ymm_ymmm256_imm8)
                        && case
                            .instructions
                            .iter()
                            .any(|inst| inst.code() == Code::VEX_Vmovshdup_ymm_ymmm256)
                }));
            })
            .expect("spawn FMA sequence test worker")
            .join()
            .expect("FMA sequence test worker completed");
    }

    #[test]
    fn deterministic_vpblendw_cases_cover_lane_masks_and_aliases() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0xb1e0_1d);
                let cases = deterministic_vpblendw_cases(
                    &mut rng,
                    GuestMode::X86_64,
                    X86Features::all_known(),
                );

                assert_eq!(cases.len(), 12);
                let masks = cases
                    .iter()
                    .map(|case| case.instructions[0].immediate8())
                    .collect::<BTreeSet<_>>();
                assert_eq!(masks, [0, 0x55, 0xaa, 0xff].into_iter().collect());
                assert_eq!(
                    cases
                        .iter()
                        .filter(|case| {
                            case.instructions[0].code() == Code::VEX_Vpblendw_ymm_ymm_ymmm256_imm8
                        })
                        .count(),
                    6
                );
                assert_eq!(
                    cases
                        .iter()
                        .filter(|case| {
                            case.instructions[0].op2_register()
                                == case.instructions[0].op0_register()
                        })
                        .count(),
                    4
                );
            })
            .expect("spawn VPBLENDW corpus test worker")
            .join()
            .expect("VPBLENDW corpus test worker completed");
    }

    #[test]
    fn deterministic_vector_immediates_cover_controls_without_fp_traps() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0x1a11_ce8);
                let shuffle_cases = deterministic_vector_immediate_cases(
                    &mut rng,
                    GuestMode::X86_64,
                    X86Features::all_known(),
                    Some("vpshufd"),
                    true,
                );
                let shuffle_values = shuffle_cases
                    .iter()
                    .map(|case| case.instructions[0].immediate8())
                    .collect::<BTreeSet<_>>();
                assert!(shuffle_values.contains(&0x00));
                assert!(shuffle_values.contains(&0x1b));
                assert!(shuffle_values.contains(&0xe4));
                assert!(
                    shuffle_cases
                        .iter()
                        .any(|case| case.instructions[0].op1_kind() == OpKind::Memory)
                );
                assert!(shuffle_cases.iter().any(|case| {
                    case.instructions[0].memory_index() == Register::RAX
                        && case.request.gpr[0] == 0x20
                }));
                assert!(shuffle_cases.iter().any(|case| {
                    let inst = case.instructions[0];
                    inst.op1_kind() == OpKind::Register
                        && inst.op1_register() == inst.op0_register()
                }));

                let compare_cases = deterministic_vector_immediate_cases(
                    &mut rng,
                    GuestMode::X86_64,
                    X86Features::all_known(),
                    Some("vcmpps"),
                    true,
                );
                assert!(!compare_cases.is_empty());
                assert!(
                    compare_cases
                        .iter()
                        .any(|case| case.instructions[0].immediate8() == 0xff)
                );
                assert!(
                    compare_cases
                        .iter()
                        .all(|case| case.request.mxcsr == DEFAULT_MXCSR)
                );
                assert!(compare_cases.iter().all(|case| {
                    let bits = u32::from_le_bytes(
                        case.request.ymm_hi[1][..4].try_into().expect("f32 lane"),
                    );
                    bits & 0x7fc0_0000 == 0x7f80_0000
                }));

                let round_cases = deterministic_vector_immediate_cases(
                    &mut rng,
                    GuestMode::X86_64,
                    X86Features::all_known(),
                    Some("vroundps"),
                    true,
                );
                assert!(!round_cases.is_empty());
                assert!(round_cases.iter().all(|case| {
                    u32::from_le_bytes(case.request.xmm[1][..4].try_into().expect("f32 lane"))
                        == 3.5_f32.to_bits()
                }));
                assert!(round_cases.iter().all(|case| {
                    u32::from_le_bytes(case.request.mem_init[..4].try_into().expect("f32 lane"))
                        == 1.5_f32.to_bits()
                }));
            })
            .expect("spawn vector immediate corpus test worker")
            .join()
            .expect("vector immediate corpus test worker completed");
    }

    fn prefix_flags(case: &GeneratedCase) -> u64 {
        analyze_program_flags(&case.instructions[..case.instructions.len() - 1]).unwrap()
    }

    fn wrapped_prefix_flags(case: &GeneratedCase) -> u64 {
        analyze_program_flags(&case.instructions[..case.instructions.len() - 2]).unwrap()
    }

    fn uses_cl_count(inst: &Instruction) -> bool {
        match inst.op_count() {
            2 => inst.op1_register() == Register::CL,
            3 => inst.op2_register() == Register::CL,
            _ => false,
        }
    }

    fn is_double_shift(code: Code) -> bool {
        matches!(
            code,
            Code::Shld_rm16_r16_imm8
                | Code::Shld_rm16_r16_CL
                | Code::Shld_rm32_r32_imm8
                | Code::Shld_rm32_r32_CL
                | Code::Shld_rm64_r64_imm8
                | Code::Shld_rm64_r64_CL
                | Code::Shrd_rm16_r16_imm8
                | Code::Shrd_rm16_r16_CL
                | Code::Shrd_rm32_r32_imm8
                | Code::Shrd_rm32_r32_CL
                | Code::Shrd_rm64_r64_imm8
                | Code::Shrd_rm64_r64_CL
        )
    }

    fn is_wrapped_count_inst(code: Code) -> bool {
        matches!(
            code,
            Code::Rcl_rm8_imm8
                | Code::Rcl_rm8_CL
                | Code::Rcr_rm8_imm8
                | Code::Rcr_rm8_CL
                | Code::Rcl_rm16_imm8
                | Code::Rcl_rm16_CL
                | Code::Rcr_rm16_imm8
                | Code::Rcr_rm16_CL
        )
    }

    fn is_wrapped_consumer(code: Code) -> bool {
        matches!(
            code,
            Code::Setb_rm8
                | Code::Setbe_rm8
                | Code::Sete_rm8
                | Code::Setl_rm8
                | Code::Setle_rm8
                | Code::Seto_rm8
                | Code::Sets_rm8
                | Code::Setp_rm8
        )
    }

    fn is_crypto_memory_form(inst: &Instruction) -> bool {
        is_crypto_single_code(inst.code()) && inst.memory_base() != Register::None
    }

    fn is_noncanonical_sha1rnds4_imm(inst: &Instruction) -> bool {
        inst.code() == Code::Sha1rnds4_xmm_xmmm128_imm8 && (inst.immediate8() & !0x03) != 0
    }

    fn is_noncanonical_pclmulqdq_imm(inst: &Instruction) -> bool {
        inst.code() == Code::Pclmulqdq_xmm_xmmm128_imm8
            && !matches!(inst.immediate8(), 0 | 1 | 16 | 17)
    }

    fn is_noncanonical_crypto_imm(inst: &Instruction) -> bool {
        is_noncanonical_sha1rnds4_imm(inst) || is_noncanonical_pclmulqdq_imm(inst)
    }

    #[derive(Clone, Copy)]
    enum ShapeMemoryExpectation {
        RegisterOnly,
        Base,
        Indexed,
        Absolute,
    }

    #[derive(Clone, Copy)]
    struct TemplateShapeCaseSpec {
        code: Code,
        shape: TemplateShape,
        expected: ShapeMemoryExpectation,
    }

    fn semantic_instruction(case: &GeneratedCase) -> &Instruction {
        case.instructions
            .iter()
            .rev()
            .find(|inst| inst.code() != Code::Wait)
            .expect("semantic instruction")
    }

    fn assert_template_shape_cases(seed: u64, specs: &[TemplateShapeCaseSpec]) {
        let specs = specs.to_vec();
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed);
                for spec in specs {
                    let case = build_template_shape_case_for_code(
                        &mut rng,
                        GuestMode::X86_64,
                        spec.code,
                        spec.shape,
                        true,
                    )
                    .unwrap_or_else(|| {
                        panic!(
                            "missing template shape case for {:?} {:?}",
                            spec.code, spec.shape
                        )
                    });
                    let inst = semantic_instruction(&case);
                    assert!(
                        requested_code_matches_program(spec.code, &case.instructions),
                        "shape case lost requested opcode for {:?}",
                        spec.code
                    );

                    match spec.expected {
                        ShapeMemoryExpectation::RegisterOnly => {
                            assert_eq!(inst.memory_base(), Register::None);
                            assert_eq!(inst.memory_index(), Register::None);
                        }
                        ShapeMemoryExpectation::Base => {
                            assert_eq!(inst.memory_base(), Register::RDI);
                            assert_eq!(inst.memory_index(), Register::None);
                        }
                        ShapeMemoryExpectation::Indexed => {
                            assert_eq!(inst.memory_base(), Register::RDI);
                            assert_eq!(inst.memory_index(), Register::RAX);
                            assert_eq!(case.request.gpr[0], INDEXED_R8_RM8_INDEX_VALUE);
                        }
                        ShapeMemoryExpectation::Absolute => {
                            assert_eq!(inst.memory_base(), Register::None);
                            assert_eq!(inst.memory_index(), Register::None);
                            assert_eq!(
                                inst.memory_displacement64(),
                                guest_mem_base(GuestMode::X86_64) + 0x80
                            );
                        }
                    }
                }
            })
            .expect("spawn template shape assertion worker")
            .join()
            .expect("template shape assertion worker completed");
    }

    #[test]
    fn lar_masks_selector_query_undefined_flags() {
        let inst = Instruction::with2(Code::Lar_r64_r64m16, Register::RBX, Register::ECX)
            .expect("lar rbx, ecx");
        let expected =
            RflagsBits::CF | RflagsBits::PF | RflagsBits::AF | RflagsBits::SF | RflagsBits::OF;

        assert_eq!(instruction_undefined_flags(&inst), expected);
        assert_eq!(
            single_instruction_undefined_flags_mask(&inst, 0).expect("lar mask"),
            rflags_bits_to_mask(expected)
        );
    }

    #[test]
    fn multi_operand_imul_tracks_observed_parity() {
        for (code, dst, src) in [
            (Code::Imul_r16_rm16, Register::AX, Register::BX),
            (Code::Imul_r32_rm32, Register::EAX, Register::EBX),
            (Code::Imul_r64_rm64, Register::RAX, Register::RBX),
        ] {
            let inst = Instruction::with2(code, dst, src).expect("imul registers");
            let undefined = instruction_undefined_flags(&inst);

            assert_eq!(undefined & RflagsBits::PF, 0);
            assert_ne!(undefined & RflagsBits::AF, 0);
            assert_ne!(undefined & RflagsBits::ZF, 0);
            assert_ne!(undefined & RflagsBits::SF, 0);
        }
    }

    #[test]
    fn logic_af_is_observed_clear_for_taint_analysis() {
        let xor = Instruction::with2(Code::Xor_r64_rm64, Register::R10, Register::R13)
            .expect("xor r10, r13");
        let pushf = Instruction::with(Code::Pushfq);
        let imul = Instruction::with2(Code::Imul_r64_rm64, Register::RCX, Register::RDX)
            .expect("imul rcx, rdx");
        let mask = analyze_program_flags(&[xor, pushf, imul]).expect("logic AF is modeled");

        assert_eq!(instruction_undefined_flags(&xor) & RflagsBits::AF, 0);
        assert_ne!(mask & rflags_bits_to_mask(RflagsBits::AF), 0);
        assert_ne!(mask & rflags_bits_to_mask(RflagsBits::ZF), 0);
        assert_ne!(mask & rflags_bits_to_mask(RflagsBits::SF), 0);
        assert_eq!(mask & rflags_bits_to_mask(RflagsBits::PF), 0);

        let mul = Instruction::with1(Code::Mul_rm64, Register::R11).expect("mul r11");
        assert!(analyze_program_flags(&[mul, pushf]).is_none());
    }

    #[test]
    fn divide_marks_arithmetic_flags_undefined() {
        for code in [Code::Div_rm64, Code::Idiv_rm64] {
            let inst = Instruction::with1(code, Register::RCX).expect("div rcx");

            assert_eq!(instruction_undefined_flags(&inst), tracked_flag_bits());
        }
    }

    #[test]
    fn selector_query_sequence_carries_undefined_mask() {
        let lar = Instruction::with2(Code::Lar_r64_r64m16, Register::RBX, Register::ECX)
            .expect("lar rbx, ecx");
        let movzx = Instruction::with2(Code::Movzx_r64_rm8, Register::R13, Register::R10L)
            .expect("movzx r13, r10b");
        let expected =
            RflagsBits::CF | RflagsBits::PF | RflagsBits::AF | RflagsBits::SF | RflagsBits::OF;

        assert_eq!(
            analyze_program_flags(&[lar, movzx]).expect("sequence mask"),
            rflags_bits_to_mask(expected)
        );
    }

    #[test]
    fn runtime_shift_count_carries_possible_undefined_flags() {
        let shift = Instruction::with2(Code::Shl_rm64_CL, Register::RSI, Register::CL)
            .expect("shl rsi, cl");
        let undefined = instruction_undefined_flags(&shift);
        let fixed = Instruction::with2(Code::Sar_rm64_1, Register::RAX, 1_i32).expect("sar rax, 1");

        assert_ne!(undefined & RflagsBits::AF, 0);
        assert_ne!(undefined & RflagsBits::OF, 0);
        assert_ne!(instruction_undefined_flags(&fixed) & RflagsBits::AF, 0);
        let wide_count = decode_program_for_mode(
            GuestMode::X86_64,
            &[0x41, 0xc1, 0xe9, 0x1f, 0x41, 0x0f, 0xb6, 0xc1, 0xc3],
        )
        .expect("shr; movzx; ret");
        assert_ne!(
            analyze_program_flags(&wide_count).expect("wide-count flag mask")
                & rflags_bits_to_mask(RflagsBits::OF),
            0
        );
        assert_eq!(
            analyze_program_flags(&[shift]).expect("runtime-count shift mask"),
            rflags_bits_to_mask(undefined)
        );
    }

    #[test]
    fn fault_outside_request_uses_completed_flag_writes() {
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        let program = [0x48, 0xd1, 0xf8, 0xc3]; // sar rax, 1; ret
        request.code_bytes[..program.len()].copy_from_slice(&program);
        request.code_len = program.len() as u16;

        let mask = fault_undefined_flags_mask_for_request_rip(&request, 0).expect("flag mask");
        assert_ne!(mask & rflags_bits_to_mask(RflagsBits::AF), 0);
    }

    #[test]
    fn mid_block_fault_mask_uses_actual_fault_prefix() {
        let program = [
            0x48, 0x8d, 0xba, 0x11, 0xc7, 0x86, 0xc2, 0xff, 0xc8, 0x49, 0xc1, 0xf2, 0x4d, 0x40,
            0x0f, 0x9a, 0xc7, 0x35, 0xb2, 0x0c, 0x09, 0x50, 0xc0, 0xea, 0xe5, 0x48, 0x8d, 0x8a,
            0x83, 0x34, 0x01, 0xed, 0xc1, 0xc0, 0x02, 0xff, 0xc0, 0x52, 0x41, 0xd3, 0xf2, 0x48,
            0xf7, 0x5c, 0x1c, 0xec, 0xf7, 0xd8, 0x80, 0xc1, 0x15, 0xd1, 0xc8, 0x2b, 0x4c, 0x1c,
            0xee,
        ];
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        request.code_len = program.len() as u16;
        request.code_bytes[..program.len()].copy_from_slice(&program);

        let mask = fault_undefined_flags_mask_for_request_rip(
            &request,
            guest_encode_rip(request.guest_mode) + 0x29,
        )
        .expect("fault prefix mask");

        assert_ne!(mask & rflags_bits_to_mask(RflagsBits::OF), 0);
    }

    #[test]
    fn defined_flag_write_clears_runtime_shift_taint() {
        let shift = Instruction::with2(Code::Shl_rm64_CL, Register::RSI, Register::CL)
            .expect("shl rsi, cl");
        let add = Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RBX)
            .expect("add rax, rbx");

        assert_eq!(
            analyze_program_flags(&[shift, add]).expect("overwritten shift flags"),
            0
        );
    }

    #[test]
    fn zero_count_rep_compare_preserves_undefined_prefix_flags() {
        let imul = Instruction::with2(Code::Imul_r64_rm64, Register::RBX, Register::RDX)
            .expect("imul rbx, rdx");
        let scan = Instruction::with_scasq(64, RepPrefixKind::Repe).expect("repe scasq");

        assert_ne!(
            analyze_program_flags(&[imul, scan]).expect("conditional string flags")
                & rflags_bits_to_mask(RflagsBits::AF),
            0
        );
    }

    #[test]
    fn zero_count_memory_case_targets_read_only_page_and_prefix_flags() {
        let mut rng = StdRng::seed_from_u64(1);
        let case = build_zero_count_memory_case(&mut rng, 5).expect("zero-count memory case");

        assert_eq!(case.kind, CaseKind::ZeroCountMemory);
        assert_eq!(case.request.mem_layout, MemoryLayout::ReadWriteThenReadOnly);
        assert_eq!(case.undefined_flags_mask, prefix_flags(&case));
        assert_eq!(case.fault_undefined_flags_mask, case.undefined_flags_mask);

        let tail = case.instructions.last().expect("tail instruction");
        assert_eq!(tail.memory_base(), VALID_MEM_BASE_REG);
        assert!(preserves_flags_on_zero_count(tail, case.request.gpr[1]));
        if uses_cl_count(tail) {
            assert_eq!(case.request.gpr[1], 0);
        } else {
            assert_eq!(tail.immediate8(), 0);
        }

        let base_load = &case.instructions[case.instructions.len() - 2];
        assert_eq!(base_load.code(), Code::Mov_r64_imm64);
        assert_eq!(base_load.op0_register(), VALID_MEM_BASE_REG);
        let ro_base = TEST_MEM_BASE + fault_protect_granule() as u64;
        assert!(base_load.immediate64() >= ro_base);
        assert!(base_load.immediate64() < ro_base + fault_protect_granule() as u64);
    }

    #[test]
    fn zero_count_fault_case_targets_unmapped_tail_and_prefix_flags() {
        let mut rng = StdRng::seed_from_u64(2);
        let case = build_zero_count_fault_case(&mut rng, 5).expect("zero-count fault case");

        assert_eq!(case.kind, CaseKind::ZeroCountFault);
        assert_eq!(case.request.mem_layout, MemoryLayout::ReadWrite);
        assert_eq!(case.undefined_flags_mask, prefix_flags(&case));
        assert_eq!(case.fault_undefined_flags_mask, case.undefined_flags_mask);

        let tail = case.instructions.last().expect("tail instruction");
        assert_eq!(tail.memory_base(), FAULT_MEM_BASE_REG);
        assert!(preserves_flags_on_zero_count(tail, case.request.gpr[1]));
        if uses_cl_count(tail) {
            assert_eq!(case.request.gpr[1], 0);
        } else {
            assert_eq!(tail.immediate8(), 0);
        }

        let base_load = &case.instructions[case.instructions.len() - 2];
        assert_eq!(base_load.code(), Code::Mov_r64_imm64);
        assert_eq!(base_load.op0_register(), FAULT_MEM_BASE_REG);
        assert!(base_load.immediate64() >= TEST_FAULT_BASE);
    }

    #[test]
    fn zero_count_generator_covers_cl_imm_and_double_shift_forms() {
        let mut saw_cl = false;
        let mut saw_imm = false;
        let mut saw_shift_rotate = false;
        let mut saw_double_shift = false;

        for seed in 0..512 {
            let mut rng = StdRng::seed_from_u64(seed);
            let case = build_zero_count_memory_case(&mut rng, 4).expect("zero-count memory case");
            let tail = case.instructions.last().expect("tail instruction");
            saw_cl |= uses_cl_count(tail);
            saw_imm |= !uses_cl_count(tail);
            saw_double_shift |= is_double_shift(tail.code());
            saw_shift_rotate |= !is_double_shift(tail.code());
            if saw_cl && saw_imm && saw_shift_rotate && saw_double_shift {
                break;
            }
        }

        assert!(saw_cl, "expected CL-count zero-count cases");
        assert!(saw_imm, "expected imm8=0 zero-count cases");
        assert!(saw_shift_rotate, "expected shift/rotate zero-count cases");
        assert!(saw_double_shift, "expected SHLD/SHRD zero-count cases");
    }

    #[test]
    fn wrapped_count_memory_case_targets_read_only_page_and_suffix_consumer() {
        let mut rng = StdRng::seed_from_u64(3);
        let case = build_wrapped_count_memory_case(&mut rng, 5).expect("wrapped-count memory case");

        assert_eq!(case.kind, CaseKind::WrappedCountMemory);
        assert_eq!(case.request.mem_layout, MemoryLayout::ReadWriteThenReadOnly);
        assert_eq!(case.undefined_flags_mask, wrapped_prefix_flags(&case));
        assert_eq!(case.fault_undefined_flags_mask, case.undefined_flags_mask);

        let wrapped = &case.instructions[case.instructions.len() - 2];
        let consumer = case.instructions.last().expect("consumer");
        assert!(is_wrapped_count_inst(wrapped.code()));
        assert_eq!(wrapped.memory_base(), VALID_MEM_BASE_REG);
        assert!(is_wrapped_consumer(consumer.code()));
        if uses_cl_count(wrapped) {
            assert!(matches!(case.request.gpr[1], 9 | 17 | 18 | 27));
        } else {
            assert!(matches!(wrapped.immediate8(), 9 | 17 | 18 | 27));
        }

        let base_load = &case.instructions[case.instructions.len() - 3];
        assert_eq!(base_load.code(), Code::Mov_r64_imm64);
        assert_eq!(base_load.op0_register(), VALID_MEM_BASE_REG);
        let ro_base = TEST_MEM_BASE + fault_protect_granule() as u64;
        assert!(base_load.immediate64() >= ro_base);
        assert!(base_load.immediate64() < ro_base + fault_protect_granule() as u64);
    }

    #[test]
    fn wrapped_count_fault_case_targets_unmapped_tail_and_prefix_flags() {
        let mut rng = StdRng::seed_from_u64(4);
        let case = build_wrapped_count_fault_case(&mut rng, 4).expect("wrapped-count fault case");

        assert_eq!(case.kind, CaseKind::WrappedCountFault);
        assert_eq!(case.request.mem_layout, MemoryLayout::ReadWrite);
        assert_eq!(case.undefined_flags_mask, prefix_flags(&case));
        assert_eq!(case.fault_undefined_flags_mask, case.undefined_flags_mask);

        let tail = case.instructions.last().expect("tail instruction");
        assert!(is_wrapped_count_inst(tail.code()));
        assert_eq!(tail.memory_base(), FAULT_MEM_BASE_REG);
        if uses_cl_count(tail) {
            assert!(matches!(case.request.gpr[1], 9 | 17 | 18 | 27));
        } else {
            assert!(matches!(tail.immediate8(), 9 | 17 | 18 | 27));
        }

        let base_load = &case.instructions[case.instructions.len() - 2];
        assert_eq!(base_load.code(), Code::Mov_r64_imm64);
        assert_eq!(base_load.op0_register(), FAULT_MEM_BASE_REG);
        assert!(base_load.immediate64() >= TEST_FAULT_BASE);
    }

    #[test]
    fn wrapped_count_generator_covers_cl_imm_widths_and_directions() {
        let mut saw_cl = false;
        let mut saw_imm = false;
        let mut saw_w8 = false;
        let mut saw_w16 = false;
        let mut saw_rcl = false;
        let mut saw_rcr = false;

        for seed in 0..256 {
            let mut rng = StdRng::seed_from_u64(seed);
            let case =
                build_wrapped_count_memory_case(&mut rng, 4).expect("wrapped-count memory case");
            let wrapped = &case.instructions[case.instructions.len() - 2];
            saw_cl |= uses_cl_count(wrapped);
            saw_imm |= !uses_cl_count(wrapped);
            saw_w8 |= matches!(
                wrapped.code(),
                Code::Rcl_rm8_imm8 | Code::Rcl_rm8_CL | Code::Rcr_rm8_imm8 | Code::Rcr_rm8_CL
            );
            saw_w16 |= matches!(
                wrapped.code(),
                Code::Rcl_rm16_imm8 | Code::Rcl_rm16_CL | Code::Rcr_rm16_imm8 | Code::Rcr_rm16_CL
            );
            saw_rcl |= matches!(
                wrapped.code(),
                Code::Rcl_rm8_imm8 | Code::Rcl_rm8_CL | Code::Rcl_rm16_imm8 | Code::Rcl_rm16_CL
            );
            saw_rcr |= matches!(
                wrapped.code(),
                Code::Rcr_rm8_imm8 | Code::Rcr_rm8_CL | Code::Rcr_rm16_imm8 | Code::Rcr_rm16_CL
            );
            if saw_cl && saw_imm && saw_w8 && saw_w16 && saw_rcl && saw_rcr {
                break;
            }
        }

        assert!(saw_cl, "expected CL wrapped-count cases");
        assert!(saw_imm, "expected imm8 wrapped-count cases");
        assert!(saw_w8, "expected 8-bit wrapped-count cases");
        assert!(saw_w16, "expected 16-bit wrapped-count cases");
        assert!(saw_rcl, "expected RCL wrapped-count cases");
        assert!(saw_rcr, "expected RCR wrapped-count cases");
    }

    #[test]
    fn targeted_single_pool_includes_key_scalar_hotspots() {
        let targeted = all_templates(X86Features::all_known())
            .into_iter()
            .map(|(code, _)| code)
            .filter(|&code| is_targeted_single_code(code))
            .collect::<BTreeSet<_>>();

        assert!(targeted.contains(&Code::Rcl_rm32_CL));
        assert!(targeted.contains(&Code::Shrd_rm64_r64_CL));
        assert!(targeted.contains(&Code::Cmpxchg_rm32_r32));
        assert!(targeted.contains(&Code::Leavew));
        assert!(targeted.contains(&Code::Xlat_m8));
        assert!(targeted.contains(&Code::Ldmxcsr_m32));
        assert!(targeted.contains(&Code::Stmxcsr_m32));
        assert!(targeted.contains(&Code::Fldcw_m2byte));
        assert!(targeted.contains(&Code::Fnstcw_m2byte));
        assert!(targeted.contains(&Code::Fstcw_m2byte));
        assert!(targeted.contains(&Code::Fnstsw_m2byte));
        assert!(targeted.contains(&Code::Fstsw_AX));
        assert!(targeted.contains(&Code::Fnclex));
        assert!(targeted.contains(&Code::Finit));
        assert!(targeted.contains(&Code::Fnop));
        assert!(targeted.contains(&Code::Minps_xmm_xmmm128));
        assert!(targeted.contains(&Code::Cmpsd_xmm_xmmm64_imm8));
        assert!(targeted.contains(&Code::Rsqrtps_xmm_xmmm128));
        assert!(targeted.contains(&Code::Rcpss_xmm_xmmm32));
        assert!(targeted.contains(&Code::Aesenc_xmm_xmmm128));
        assert!(targeted.contains(&Code::Sha1rnds4_xmm_xmmm128_imm8));
        assert!(targeted.contains(&Code::Pclmulqdq_xmm_xmmm128_imm8));
        assert!(targeted.contains(&Code::VEX_Vandps_ymm_ymm_ymmm256));
        assert!(targeted.contains(&Code::VEX_Vpmaskmovd_xmm_xmm_m128));
        assert!(targeted.contains(&Code::VEX_Vpmaskmovq_m256_ymm_ymm));
        assert!(targeted.contains(&Code::VEX_Vmaskmovdqu_rDI_xmm_xmm));
        assert!(targeted.contains(&Code::VEX_Vcmpps_ymm_ymm_ymmm256_imm8));
        assert!(targeted.contains(&Code::VEX_Vroundps_ymm_ymmm256_imm8));
        assert!(targeted.contains(&Code::VEX_Vblendps_ymm_ymm_ymmm256_imm8));
        assert!(targeted.contains(&Code::VEX_Vtestps_ymm_ymmm256));
        assert!(targeted.contains(&Code::VEX_Vpermilpd_ymm_ymmm256_imm8));
        assert!(targeted.contains(&Code::VEX_Vpermq_ymm_ymmm256_imm8));
        assert!(targeted.contains(&Code::VEX_Vmovd_xmm_rm32));
        assert!(targeted.contains(&Code::VEX_Vpmovmskb_r32_ymm));
        assert!(targeted.contains(&Code::VEX_Vldmxcsr_m32));
        assert!(targeted.contains(&Code::VEX_Vmovq_xmm_xmmm64));
        assert!(targeted.contains(&Code::VEX_Vlddqu_ymm_m256));
        assert!(targeted.contains(&Code::VEX_Vmovdqa_ymmm256_ymm));
        assert!(targeted.contains(&Code::VEX_Vmovntdqa_ymm_m256));
        assert!(targeted.contains(&Code::VEX_Vpsrldq_ymm_ymm_imm8));
        assert!(targeted.contains(&Code::VEX_Vpsllq_xmm_xmm_xmmm128));
        assert!(targeted.contains(&Code::VEX_Vpsrad_ymm_ymm_xmmm128));
        assert!(targeted.contains(&Code::Clflush_m8));
        assert!(targeted.contains(&Code::VEX_Shlx_r64_rm64_r64));

        for &code in AESNI_SINGLE_CODES
            .iter()
            .chain(AESNI_IMM8_SINGLE_CODES.iter())
            .chain(SHA_BINARY_SINGLE_CODES.iter())
            .chain(SHA_IMM8_SINGLE_CODES.iter())
            .chain(PCLMUL_SINGLE_CODES.iter())
            .chain(AVX_COMPARE_XMM_SINGLE_CODES.iter())
            .chain(AVX_COMPARE_YMM_SINGLE_CODES.iter())
            .chain(AVX256_UNARY_SINGLE_CODES.iter())
            .chain(AVX256_BINARY_SINGLE_CODES.iter())
            .chain(AVX_XMM_TEST_SINGLE_CODES.iter())
            .chain(AVX_YMM_TEST_SINGLE_CODES.iter())
            .chain(AVX_BLENDV_XMM_SINGLE_CODES.iter())
            .chain(AVX_BLENDV_YMM_SINGLE_CODES.iter())
            .chain(AVX_INT_XMM_BINARY_SINGLE_CODES.iter())
            .chain(AVX_INT_XMM_UNARY_SINGLE_CODES.iter())
            .chain(AVX_INT_XMM_PMOV_SINGLE_CODES.iter())
            .chain(AVX_INT_XMM_REG_IMM8_SINGLE_CODES.iter())
            .chain(AVX_INT_INSERT_EXTRACT_SINGLE_CODES.iter())
            .chain(AVX_INT_R32_FROM_XMM_SINGLE_CODES.iter())
            .chain(AVX_INT_R64_FROM_XMM_SINGLE_CODES.iter())
            .chain(AVX_INT_XMM_IMM8_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_BINARY_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_UNARY_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_PMOV_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_XMM_BINARY_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_REG_IMM8_SINGLE_CODES.iter())
            .chain(AVX_INT_R32_FROM_YMM_SINGLE_CODES.iter())
            .chain(AVX_INT_R64_FROM_YMM_SINGLE_CODES.iter())
            .chain(AVX_XMM_FROM_YMM_UNARY_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_IMM8_SINGLE_CODES.iter())
            .chain(AVX256_IMM8_SINGLE_CODES.iter())
            .chain(AVX256_BLEND_SINGLE_CODES.iter())
            .chain(AVX_MOVE_SINGLE_CODES.iter())
            .chain(AVX_MXCSR_SINGLE_CODES.iter())
        {
            assert!(
                targeted.contains(&code),
                "expected targeted pool coverage for {code:?}"
            );
        }
    }

    #[test]
    fn lock_memory_template_prefixes_cover_allocator_atomic_codes() {
        for code in [
            Code::Cmpxchg_rm64_r64,
            Code::Cmpxchg_rm32_r32,
            Code::Cmpxchg_rm16_r16,
            Code::Cmpxchg_rm8_r8,
            Code::Xadd_rm64_r64,
            Code::Xadd_rm32_r32,
            Code::Xadd_rm16_r16,
            Code::Xadd_rm8_r8,
        ] {
            assert_eq!(
                required_template_prefix_forms(code),
                LOCK_MEMORY_TEMPLATE_PREFIX_FORMS
            );
            assert!(can_generate_template_prefix_form(
                GuestMode::X86_64,
                true,
                X86Features::all_known(),
                code,
                TemplatePrefixForm::LockMemory,
            ));
        }
    }

    #[test]
    fn lock_memory_template_probe_emits_lock_prefixed_memory_forms() {
        for code in [
            Code::Cmpxchg_rm32_r32,
            Code::Cmpxchg_rm64_r64,
            Code::Xadd_rm32_r32,
            Code::Xadd_rm64_r64,
        ] {
            let inst = sample_template_prefix_instruction_for_code(
                GuestMode::X86_64,
                code,
                TemplatePrefixForm::LockMemory,
            )
            .unwrap_or_else(|| panic!("missing lock-memory template for {code:?}"));
            assert!(inst.has_lock_prefix(), "{code:?} should carry LOCK");
            assert!(
                is_memory_op_kind(inst.op0_kind()),
                "{code:?} should use a memory destination"
            );
        }
    }

    #[test]
    fn ldmxcsr_single_case_seeds_effective_memory_slot() {
        for &code in &[Code::Ldmxcsr_m32, Code::VEX_Vldmxcsr_m32] {
            let mut rng = StdRng::seed_from_u64(0x5eed ^ code as u64);
            let inst =
                Instruction::with1(code, MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 4))
                    .expect("ldmxcsr");

            let case = build_single_case_from_inst(&mut rng, GuestMode::X86_64, inst, true)
                .expect("single ldmxcsr case");
            let offset = request_memory_operand_offset(&case.request, &case.instructions[0], 4)
                .expect("effective MXCSR slot");

            assert_ne!(offset, 4, "seed must follow the real effective address");
            assert_eq!(case.request.mxcsr, DEFAULT_MXCSR);

            let seeded = u32::from_le_bytes(
                case.request.mem_init[offset..offset + 4]
                    .try_into()
                    .unwrap(),
            );
            assert_eq!(
                seeded & 0xffff_0000,
                0,
                "{code:?} should only load architecturally valid low-16 state"
            );
        }
    }

    #[test]
    fn vector_template_shapes_build_base_and_indexed_memory_forms() {
        assert_template_shape_cases(
            0x5e11_aa55,
            &[
                TemplateShapeCaseSpec {
                    code: Code::VEX_Vmovdqa_xmm_xmmm128,
                    shape: TemplateShape::RegisterForm,
                    expected: ShapeMemoryExpectation::RegisterOnly,
                },
                TemplateShapeCaseSpec {
                    code: Code::Minps_xmm_xmmm128,
                    shape: TemplateShape::MemoryBaseForm,
                    expected: ShapeMemoryExpectation::Base,
                },
                TemplateShapeCaseSpec {
                    code: Code::VEX_Vmovq_xmm_xmmm64,
                    shape: TemplateShape::MemoryBaseForm,
                    expected: ShapeMemoryExpectation::Base,
                },
                TemplateShapeCaseSpec {
                    code: Code::VEX_Vaddps_ymm_ymm_ymmm256,
                    shape: TemplateShape::MemoryIndexedForm,
                    expected: ShapeMemoryExpectation::Indexed,
                },
                TemplateShapeCaseSpec {
                    code: Code::VEX_Vpbroadcastd_ymm_xmmm32,
                    shape: TemplateShape::MemoryIndexedForm,
                    expected: ShapeMemoryExpectation::Indexed,
                },
                TemplateShapeCaseSpec {
                    code: Code::VEX_Vinsertf128_ymm_ymm_xmmm128_imm8,
                    shape: TemplateShape::MemoryBaseForm,
                    expected: ShapeMemoryExpectation::Base,
                },
                TemplateShapeCaseSpec {
                    code: Code::VEX_Vinsertps_xmm_xmm_xmmm32_imm8,
                    shape: TemplateShape::MemoryIndexedForm,
                    expected: ShapeMemoryExpectation::Indexed,
                },
            ],
        );
    }

    #[test]
    fn memory_only_template_shapes_build_indexed_and_absolute_forms() {
        assert_template_shape_cases(
            0x5e11_bb66,
            &[
                TemplateShapeCaseSpec {
                    code: Code::Ldmxcsr_m32,
                    shape: TemplateShape::MemoryIndexedForm,
                    expected: ShapeMemoryExpectation::Indexed,
                },
                TemplateShapeCaseSpec {
                    code: Code::Fldcw_m2byte,
                    shape: TemplateShape::MemoryIndexedForm,
                    expected: ShapeMemoryExpectation::Indexed,
                },
                TemplateShapeCaseSpec {
                    code: Code::Fstcw_m2byte,
                    shape: TemplateShape::MemoryBaseForm,
                    expected: ShapeMemoryExpectation::Base,
                },
                TemplateShapeCaseSpec {
                    code: Code::Mov_AL_moffs8,
                    shape: TemplateShape::MemoryAbsoluteForm,
                    expected: ShapeMemoryExpectation::Absolute,
                },
                TemplateShapeCaseSpec {
                    code: Code::VEX_Vmovntdqa_ymm_m256,
                    shape: TemplateShape::MemoryIndexedForm,
                    expected: ShapeMemoryExpectation::Indexed,
                },
                TemplateShapeCaseSpec {
                    code: Code::VEX_Vmovntdq_m256_ymm,
                    shape: TemplateShape::MemoryBaseForm,
                    expected: ShapeMemoryExpectation::Base,
                },
            ],
        );
    }

    #[test]
    fn indexed_r8_rm8_single_case_seeds_complex_memory_and_low_byte_state() {
        let mut rng = StdRng::seed_from_u64(0xc8a8_0001);
        let inst = Instruction::with2(
            Code::Cmp_r8_rm8,
            Register::SIL,
            MemoryOperand::with_base_index(Register::RDI, Register::RAX),
        )
        .expect("cmp sil, [rdi + rax]");

        let case = build_single_case_from_inst(&mut rng, GuestMode::X86_64, inst, true)
            .expect("indexed r8<-rm8 single case");
        let decoded = &case.instructions[0];

        assert_eq!(decoded.code(), Code::Cmp_r8_rm8);
        assert_eq!(decoded.op0_register(), Register::SIL);
        assert_eq!(decoded.memory_base(), Register::RDI);
        assert_eq!(decoded.memory_index(), Register::RAX);
        assert_eq!(
            case.request.gpr[7],
            guest_mem_base(GuestMode::X86_64) + 0x80,
            "base register must point at the generated memory page"
        );
        assert_eq!(
            case.request.gpr[0], INDEXED_R8_RM8_INDEX_VALUE,
            "index register must stay in-bounds for the effective address"
        );
        assert_eq!(
            case.request.gpr[6] & 0xff,
            u64::from(INDEXED_R8_RM8_DST_VALUE),
            "destination low byte must be kept distinct from the EA scratch value"
        );

        let offset = request_memory_operand_offset(&case.request, decoded, 1)
            .expect("effective byte offset for indexed r8<-rm8 case");
        assert_eq!(offset, 0x91);
        assert_eq!(case.request.mem_init[offset], INDEXED_R8_RM8_MEM_VALUE);
    }

    #[test]
    fn indexed_r8_rm8_matrix_builds_every_targeted_code() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for (ordinal, &code) in INDEXED_R8_RM8_SINGLE_CODES.iter().enumerate() {
                    let mut rng = StdRng::seed_from_u64(0x8800_0000 + ordinal as u64);
                    let case = build_indexed_r8_rm8_single_case_for_code(&mut rng, code)
                        .expect("indexed r8<-rm8 case");
                    let inst = &case.instructions[0];

                    assert_eq!(inst.code(), code);
                    assert_eq!(inst.memory_base(), Register::RDI);
                    assert_eq!(inst.memory_index(), Register::RAX);
                    assert!(
                        INDEXED_R8_RM8_DST_REGS.contains(&inst.op0_register()),
                        "indexed r8<-rm8 template must use a non-alias low-byte destination"
                    );
                    assert_eq!(case.request.gpr[0], INDEXED_R8_RM8_INDEX_VALUE);
                    let offset = request_memory_operand_offset(&case.request, inst, 1)
                        .expect("effective byte offset for indexed r8<-rm8 case");
                    assert_eq!(case.request.mem_init[offset], INDEXED_R8_RM8_MEM_VALUE);
                }
            })
            .expect("spawn indexed r8<-rm8 matrix test")
            .join()
            .expect("join indexed r8<-rm8 matrix test");
    }

    #[test]
    fn mixed_operand_templates_emit_memory_variants_for_high_risk_families() {
        let templates = all_templates(X86Features::all_known());
        let expected = [
            Code::Mov_rm64_r64,
            Code::Mov_r64_rm64,
            Code::Mov_r8_rm8,
            Code::Movzx_r64_rm8,
            Code::Movsxd_r64_rm32,
            Code::Bsf_r64_rm64,
            Code::Popcnt_r64_rm64,
            Code::Imul_r64_rm64,
            Code::Crc32_r64_rm64,
            Code::Adcx_r64_rm64,
            Code::Cmpxchg_rm64_r64,
        ];

        for code in expected {
            let builder = templates
                .iter()
                .find_map(|(candidate, builder)| (*candidate == code).then_some(*builder))
                .unwrap_or_else(|| panic!("missing template builder for {code:?}"));
            let mut saw_memory = false;

            for seed in 0..16_u64 {
                let mut rng = StdRng::seed_from_u64((code as u64) ^ (seed << 32));
                let inst = builder(&mut rng, code);
                if inst.memory_base() != Register::None {
                    saw_memory = true;
                    break;
                }
            }

            assert!(
                saw_memory,
                "expected {code:?} template builder to emit a memory variant"
            );
        }
    }

    #[test]
    fn fldcw_single_case_seeds_effective_memory_slot() {
        let mut rng = StdRng::seed_from_u64(0xf1dc0);
        let inst = Instruction::with1(
            Code::Fldcw_m2byte,
            MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 2),
        )
        .expect("fldcw");

        let case = build_single_case_from_inst(&mut rng, GuestMode::X86_64, inst, true)
            .expect("single fldcw case");
        let offset = request_memory_operand_offset(&case.request, &case.instructions[0], 2)
            .expect("effective control-word slot");

        assert_ne!(offset, 2, "seed must follow the real effective address");
        let loaded = u16::from_le_bytes(
            case.request.mem_init[offset..offset + 2]
                .try_into()
                .unwrap(),
        );
        assert_ne!(
            loaded, case.request.fp_control,
            "fldcw should usually have a distinct loaded control word"
        );
    }

    #[test]
    fn waited_x87_single_cases_keep_exception_masks_set() {
        let mut rng = StdRng::seed_from_u64(0x87aa_0011);

        for code in [
            Code::Fstcw_m2byte,
            Code::Fstsw_m2byte,
            Code::Fstsw_AX,
            Code::Fclex,
            Code::Finit,
        ] {
            let inst = match code {
                Code::Fstcw_m2byte | Code::Fstsw_m2byte => {
                    Instruction::with1(code, MemoryOperand::with_base_displ(VALID_MEM_BASE_REG, 2))
                        .expect("x87 mem form")
                }
                Code::Fstsw_AX => Instruction::with1(code, Register::AX).expect("fstsw ax"),
                Code::Fclex | Code::Finit => Instruction::with(code),
                _ => unreachable!(),
            };
            let case = build_single_case_from_inst(&mut rng, GuestMode::X86_64, inst, true)
                .unwrap_or_else(|| panic!("missing waited x87 case for {code:?}"));
            assert_eq!(
                case.request.fp_control & X87_EXCEPTION_MASK_BITS,
                X87_EXCEPTION_MASK_BITS,
                "waited x87 case must keep all exception masks set for {code:?}"
            );
        }
    }

    #[test]
    fn deterministic_case_builder_covers_observable_x87_sequences() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0x87dd_1001);
                for code in TARGETED_X87_OBSERVABLE_CODES {
                    let case = deterministic_case_for_code(
                        &mut rng,
                        GuestMode::X86_64,
                        true,
                        X86Features::all_known(),
                        *code,
                    )
                    .unwrap_or_else(|| {
                        panic!("missing x87 observable deterministic case for {code:?}")
                    });
                    assert!(
                        requested_code_matches_program(*code, &case.instructions),
                        "deterministic x87 case lost requested opcode {code:?}"
                    );
                }
            })
            .expect("spawn x87 observable deterministic-case worker")
            .join()
            .expect("x87 observable deterministic-case worker completed");
    }

    #[test]
    fn deterministic_case_builder_covers_internal_x87_sequences() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0x87dd_1002);
                for code in TARGETED_X87_INTERNAL_CODES {
                    let case = deterministic_case_for_code(
                        &mut rng,
                        GuestMode::X86_64,
                        false,
                        X86Features::all_known(),
                        *code,
                    )
                    .unwrap_or_else(|| {
                        panic!("missing x87 internal deterministic case for {code:?}")
                    });
                    assert!(
                        requested_code_matches_program(*code, &case.instructions),
                        "deterministic x87 internal case lost requested opcode {code:?}"
                    );
                    assert_ne!(
                        case.request.x87_tag_abridged, 0,
                        "deterministic x87 internal case must seed a non-empty x87 stack for {code:?}"
                    );
                }
            })
            .expect("spawn x87 internal deterministic-case worker")
            .join()
            .expect("x87 internal deterministic-case worker completed");
    }

    #[test]
    fn targeted_single_generation_hits_memory_stack_and_rotate_families() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut saw_rotate = false;
                let mut saw_stack = false;
                let mut saw_memory = false;
                let mut saw_sse = false;
                let mut saw_crypto_memory = false;
                let mut saw_crypto_noncanonical_imm = false;
                let mut saw_xlat_setup = false;
                let mut saw_x87_memory = false;
                let mut saw_x87_admin = false;

                for seed in 0..2048 {
                    let mut rng = StdRng::seed_from_u64(seed);
                    let case = build_single_case_from_templates(
                        &mut rng,
                        GuestMode::X86_64,
                        true,
                        X86Features::all_known(),
                        true,
                    )
                    .expect("targeted single case");
                    assert!(
                        case.instructions
                            .iter()
                            .all(|inst| !is_host_environment_observable_code(inst.code())),
                        "targeted x64 single generator must not emit host-dependent opcodes"
                    );
                    let code = case.instructions[0].code();
                    saw_rotate |= matches!(
                        code,
                        Code::Rcl_rm8_1
                            | Code::Rcl_rm8_imm8
                            | Code::Rcl_rm8_CL
                            | Code::Rcr_rm64_1
                            | Code::Rcr_rm64_imm8
                            | Code::Rcr_rm64_CL
                            | Code::Shld_rm32_r32_imm8
                            | Code::Shld_rm32_r32_CL
                            | Code::Shrd_rm64_r64_imm8
                            | Code::Shrd_rm64_r64_CL
                    );
                    saw_stack |= matches!(
                        code,
                        Code::Enterw_imm16_imm8
                            | Code::Enterq_imm16_imm8
                            | Code::Leavew
                            | Code::Leaveq
                            | Code::Pushfw
                            | Code::Pushfq
                            | Code::Popfw
                            | Code::Popfq
                    );
                    saw_sse |= is_targeted_sse_single_code(code);
                    saw_memory |= case.instructions[0].memory_base() != Register::None;
                    saw_crypto_memory |= is_crypto_memory_form(&case.instructions[0]);
                    saw_crypto_noncanonical_imm |=
                        is_noncanonical_crypto_imm(&case.instructions[0]);
                    saw_x87_memory |= case.instructions.iter().any(|inst| {
                        matches!(
                            inst.code(),
                            Code::Fldcw_m2byte
                                | Code::Fnstcw_m2byte
                                | Code::Fstcw_m2byte
                                | Code::Fnstsw_m2byte
                                | Code::Fstsw_m2byte
                        )
                    });
                    saw_x87_admin |= case.instructions.iter().any(|inst| {
                        matches!(
                            inst.code(),
                            Code::Fnstsw_AX
                                | Code::Fstsw_AX
                                | Code::Fnclex
                                | Code::Fclex
                                | Code::Fninit
                                | Code::Finit
                                | Code::Fnop
                        )
                    });
                    if code == Code::Xlat_m8 {
                        saw_xlat_setup = case.request.gpr[3] == guest_mem_base(GuestMode::X86_64);
                    }
                    if saw_rotate
                        && saw_stack
                        && saw_memory
                        && saw_sse
                        && saw_crypto_memory
                        && saw_crypto_noncanonical_imm
                        && saw_xlat_setup
                        && saw_x87_memory
                        && saw_x87_admin
                    {
                        break;
                    }
                }

                assert!(saw_rotate, "expected targeted rotate/double-shift singles");
                assert!(saw_stack, "expected targeted stack/system-flag singles");
                assert!(saw_memory, "expected targeted memory singles");
                assert!(saw_sse, "expected targeted SSE/crypto singles");
                assert!(
                    saw_crypto_memory,
                    "expected targeted crypto memory-form singles"
                );
                assert!(
                    saw_crypto_noncanonical_imm,
                    "expected targeted crypto noncanonical-imm singles"
                );
                assert!(saw_xlat_setup, "expected targeted XLAT base setup");
                assert!(saw_x87_memory, "expected targeted x87 memory singles");
                assert!(saw_x87_admin, "expected targeted x87 admin singles");
            })
            .expect("spawn targeted x64 single-generation test")
            .join()
            .expect("join targeted x64 single-generation test");
    }

    #[test]
    fn targeted_single_generation_x86_hits_memory_stack_and_rotate_families() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut saw_rotate = false;
                let mut saw_stack = false;
                let mut saw_memory = false;
                let mut saw_sse = false;
                let mut saw_crypto_memory = false;
                let mut saw_crypto_noncanonical_imm = false;
                let mut saw_xlat_setup = false;
                let mut saw_x87_memory = false;
                let mut saw_x87_admin = false;

                for seed in 0..2048 {
                    let mut rng = StdRng::seed_from_u64(seed);
                    let case =
                        build_targeted_single_case_x86(&mut rng, true, X86Features::all_known())
                            .expect("targeted x86 single case");
                    assert!(
                        case.instructions
                            .iter()
                            .all(|inst| !is_host_environment_observable_code(inst.code())),
                        "targeted x86 single generator must not emit host-dependent opcodes: seed={seed} codes={:?}",
                        case.instructions
                            .iter()
                            .map(Instruction::code)
                            .collect::<Vec<_>>()
                    );
                    let code = case.instructions[0].code();
                    saw_rotate |= matches!(
                        code,
                        Code::Rcl_rm8_1
                            | Code::Rcl_rm8_imm8
                            | Code::Rcl_rm8_CL
                            | Code::Rcr_rm32_1
                            | Code::Rcr_rm32_imm8
                            | Code::Rcr_rm32_CL
                            | Code::Shld_rm16_r16_imm8
                            | Code::Shld_rm16_r16_CL
                            | Code::Shrd_rm32_r32_imm8
                            | Code::Shrd_rm32_r32_CL
                    );
                    saw_stack |= matches!(code, Code::Enterw_imm16_imm8 | Code::Leavew);
                    saw_sse |= is_targeted_sse_single_code(code);
                    saw_memory |= case.instructions[0].memory_base() != Register::None;
                    saw_crypto_memory |= is_crypto_memory_form(&case.instructions[0]);
                    saw_crypto_noncanonical_imm |=
                        is_noncanonical_crypto_imm(&case.instructions[0]);
                    saw_x87_memory |= case.instructions.iter().any(|inst| {
                        matches!(
                            inst.code(),
                            Code::Fldcw_m2byte
                                | Code::Fnstcw_m2byte
                                | Code::Fstcw_m2byte
                                | Code::Fnstsw_m2byte
                                | Code::Fstsw_m2byte
                        )
                    });
                    saw_x87_admin |= case.instructions.iter().any(|inst| {
                        matches!(
                            inst.code(),
                            Code::Fnstsw_AX
                                | Code::Fstsw_AX
                                | Code::Fnclex
                                | Code::Fclex
                                | Code::Fninit
                                | Code::Finit
                                | Code::Fnop
                        )
                    });
                    if code == Code::Xlat_m8 {
                        saw_xlat_setup = case.request.gpr[3] == guest_mem_base(GuestMode::X86);
                    }
                    if saw_rotate
                        && saw_stack
                        && saw_memory
                        && saw_sse
                        && saw_crypto_memory
                        && saw_crypto_noncanonical_imm
                        && saw_xlat_setup
                        && saw_x87_memory
                        && saw_x87_admin
                    {
                        break;
                    }
                }

                assert!(
                    saw_rotate,
                    "expected targeted x86 rotate/double-shift singles"
                );
                assert!(saw_stack, "expected targeted x86 enter/leave singles");
                assert!(saw_memory, "expected targeted x86 memory singles");
                assert!(saw_sse, "expected targeted x86 SSE/crypto singles");
                assert!(
                    saw_crypto_memory,
                    "expected targeted x86 crypto memory-form singles"
                );
                assert!(
                    saw_crypto_noncanonical_imm,
                    "expected targeted x86 crypto noncanonical-imm singles"
                );
                assert!(saw_xlat_setup, "expected targeted x86 XLAT base setup");
                assert!(saw_x87_memory, "expected targeted x86 x87 memory singles");
                assert!(saw_x87_admin, "expected targeted x86 x87 admin singles");
            })
            .expect("spawn targeted x86 single-generation test")
            .join()
            .expect("join targeted x86 single-generation test");
    }

    #[test]
    fn focused_sequence_generation_hits_x87_and_return_cores_in_multi_instruction_programs() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for (guest_mode, seed) in [
                    (GuestMode::X86_64, 0xfeed_6400),
                    (GuestMode::X86, 0xfeed_3200),
                ] {
                    let features = X86Features::all_known();
                    let mut rng = StdRng::seed_from_u64(seed);

                    let observable = (0..128)
                        .find_map(|offset| {
                            let base =
                                build_targeted_x87_observable_case(&mut rng, guest_mode, true)?;
                            build_prefixed_focused_case(&mut rng, features, 3 + (offset % 8), base)
                        })
                        .unwrap_or_else(|| {
                            panic!("missing focused observable sequence for {guest_mode:?}")
                        });
                    assert_eq!(observable.kind, CaseKind::FocusedSequence);
                    assert!(observable.instructions.len() >= 3);
                    assert!(observable.instructions.iter().any(|inst| {
                        matches!(
                            inst.code(),
                            Code::Fld_m64fp
                                | Code::Fstp_m64fp
                                | Code::Fabs
                                | Code::Fchs
                                | Code::Fsqrt
                                | Code::Frndint
                                | Code::Fistp_m32int
                                | Code::Fisttp_m32int
                                | Code::Ftst
                        )
                    }));

                    let control = build_targeted_x87_control_case_for_code(
                        &mut rng,
                        guest_mode,
                        true,
                        Code::Fnstsw_AX,
                    )
                    .unwrap_or_else(|| panic!("missing control base case for {guest_mode:?}"));
                    assert!(
                        control
                            .instructions
                            .iter()
                            .any(|inst| TARGETED_X87_CONTROL_CODES.contains(&inst.code()))
                    );

                    let focused_return = build_targeted_return_focus_case(&mut rng, guest_mode)
                        .unwrap_or_else(|| panic!("missing return base case for {guest_mode:?}"));
                    assert!(focused_return.instructions.iter().any(|inst| {
                        targeted_return_focus_codes(guest_mode).contains(&inst.code())
                    }));
                }
            })
            .expect("spawn focused sequence generation test")
            .join()
            .expect("focused sequence generation test completed");
    }

    #[test]
    fn focused_sequence_generation_surfaces_atomic_lock_memory_programs() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for (guest_mode, seed) in [
                    (GuestMode::X86_64, 0xa700_6400_u64),
                    (GuestMode::X86, 0xa700_3200_u64),
                ] {
                    let features = X86Features::all_known();
                    let mut rng = StdRng::seed_from_u64(seed);
                    let mut saw_atomic = false;

                    for _ in 0..256 {
                        let case = build_focused_sequence_case(
                            &mut rng,
                            GenerateOptions {
                                guest_mode,
                                allow_memory: true,
                                allow_faults: true,
                                x87_only: false,
                                min_insts: 3,
                                max_insts: 10,
                            },
                            features,
                            if guest_mode == GuestMode::X86_64 { 6 } else { 5 },
                        )
                        .unwrap_or_else(|| panic!("missing focused sequence for {guest_mode:?}"));

                        let atomic_sites = case
                            .instructions
                            .iter()
                            .filter(|inst| {
                                inst.has_lock_prefix()
                                    && matches!(
                                        inst.code(),
                                        Code::Cmpxchg_rm64_r64
                                            | Code::Cmpxchg_rm32_r32
                                            | Code::Cmpxchg_rm16_r16
                                            | Code::Cmpxchg_rm8_r8
                                            | Code::Xadd_rm64_r64
                                            | Code::Xadd_rm32_r32
                                            | Code::Xadd_rm16_r16
                                            | Code::Xadd_rm8_r8
                                    )
                            })
                            .count();
                        if atomic_sites == 0 {
                            continue;
                        }

                        saw_atomic = true;
                        assert_eq!(case.kind, CaseKind::FocusedSequence);
                        assert!(
                            case.instructions.len() >= 3,
                            "atomic focused sequence should remain multi-instruction"
                        );
                        assert_eq!(atomic_sites, 1, "expected a single focused atomic site");
                        assert!(case.instructions.iter().any(|inst| matches!(
                            inst.code(),
                            Code::Sete_rm8
                        )));
                        break;
                    }

                    assert!(
                        saw_atomic,
                        "expected focused sequence generation to surface atomic lock-memory programs in {guest_mode:?}"
                    );
                }
            })
            .expect("spawn atomic focused sequence generation test")
            .join()
            .expect("atomic focused sequence generation test completed");
    }

    fn has_wide_flag_home_store_shape(case: &GeneratedCase) -> bool {
        let mut produced = None;
        for inst in &case.instructions {
            if inst.code() == Code::Mov_rm64_r64
                && inst.op0_kind() != OpKind::Register
                && produced == Some(inst.op1_register())
            {
                return true;
            }
            if matches!(inst.code(), Code::Add_rm64_r64 | Code::Add_r64_rm64)
                && inst.op0_kind() == OpKind::Register
                && inst.op1_kind() == OpKind::Register
                && produced.is_some_and(|reg| inst.op1_register() == reg)
            {
                return true;
            }
            if matches!(
                inst.code(),
                Code::And_rm64_r64
                    | Code::And_r64_rm64
                    | Code::Or_rm64_r64
                    | Code::Or_r64_rm64
                    | Code::Xor_rm64_r64
                    | Code::Xor_r64_rm64
                    | Code::Add_rm64_r64
                    | Code::Add_r64_rm64
            ) && inst.op0_kind() == OpKind::Register
            {
                produced = Some(inst.op0_register());
            }
        }
        false
    }

    fn has_flag_join_hazard_shape(case: &GeneratedCase) -> bool {
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];
        bytes.windows(3).any(|window| window == [0x0F, 0x92, 0xC1])
            && case
                .instructions
                .iter()
                .any(|inst| matches!(inst.code(), Code::Jne_rel8_32 | Code::Jne_rel8_64))
    }

    fn wide_divide_kind(case: &GeneratedCase) -> Option<(bool, bool)> {
        let divide = case.instructions.last()?;
        let signed = match divide.code() {
            Code::Div_rm64 => false,
            Code::Idiv_rm64 => true,
            _ => return None,
        };
        let sign_extended = case.request.gpr[request_gpr_index(Register::RDX)?] == u64::MAX;
        Some((signed, sign_extended))
    }

    fn has_sbb_flag_join_hazard_shape(case: &GeneratedCase) -> bool {
        case.instructions
            .iter()
            .any(|inst| matches!(inst.code(), Code::Jne_rel8_32 | Code::Jne_rel8_64))
            && case
                .instructions
                .iter()
                .any(|inst| matches!(inst.code(), Code::Sbb_rm64_r64 | Code::Sbb_rm32_r32))
    }

    fn has_signed_flag_join_hazard_shape(case: &GeneratedCase) -> bool {
        case.instructions
            .iter()
            .any(|inst| matches!(inst.code(), Code::Jne_rel8_32 | Code::Jne_rel8_64))
            && case
                .instructions
                .iter()
                .any(|inst| inst.code() == Code::Setl_rm8)
    }

    fn has_parity_flag_join_hazard_shape(case: &GeneratedCase) -> bool {
        case.instructions
            .iter()
            .any(|inst| matches!(inst.code(), Code::Jne_rel8_32 | Code::Jne_rel8_64))
            && case
                .instructions
                .iter()
                .any(|inst| inst.code() == Code::Setp_rm8)
    }

    fn has_overflow_flag_join_hazard_shape(case: &GeneratedCase) -> bool {
        case.instructions
            .iter()
            .any(|inst| matches!(inst.code(), Code::Jne_rel8_32 | Code::Jne_rel8_64))
            && case
                .instructions
                .iter()
                .any(|inst| inst.code() == Code::Seto_rm8)
    }

    fn has_cmov_flag_join_hazard_shape(case: &GeneratedCase) -> bool {
        case.instructions
            .iter()
            .any(|inst| matches!(inst.code(), Code::Jne_rel8_32 | Code::Jne_rel8_64))
            && case
                .instructions
                .iter()
                .any(|inst| matches!(inst.code(), Code::Cmovb_r64_rm64 | Code::Cmovb_r32_rm32))
    }

    fn has_lazy_flag_source_clobber_shape(case: &GeneratedCase) -> bool {
        case.instructions
            .iter()
            .any(|inst| matches!(inst.code(), Code::Inc_rm64 | Code::Inc_rm32))
            && case
                .instructions
                .iter()
                .any(|inst| matches!(inst.code(), Code::Xchg_rm64_r64 | Code::Xchg_rm32_r32))
            && case
                .instructions
                .iter()
                .any(|inst| inst.code() == Code::Setp_rm8)
    }

    fn has_scalar_fp_condition_shape(case: &GeneratedCase, compare: Code) -> bool {
        case.instructions.len() == 4
            && case.instructions[0].code() == Code::Cmp_rm32_r32
            && case.instructions[1].code() == compare
            && case.instructions[2].code() == Code::Setb_rm8
            && case.instructions[3].code() == Code::Xor_rm32_r32
    }

    fn has_cmp_imm_return_shape(case: &GeneratedCase) -> bool {
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];
        case.request.guest_mode == GuestMode::X86_64
            && bytes == [0x41, 0x83, 0xFD, 0x07, 0xC3]
            && case.request.gpr[4] == guest_rsp(GuestMode::X86_64) - 8
    }

    fn has_runnable_return_stack(case: &GeneratedCase, guest_mode: GuestMode) -> bool {
        case.request.guest_mode == guest_mode
            && case
                .instructions
                .iter()
                .any(|instruction| instruction.flow_control() == FlowControl::Return)
            && (guest_stack_base(guest_mode)..=guest_rsp(guest_mode)).contains(&case.request.gpr[4])
    }

    fn has_rmw_exit_pf_source_shape(case: &GeneratedCase, guest_mode: GuestMode) -> bool {
        if case.request.guest_mode != guest_mode {
            return false;
        }
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];
        bytes
            == [
                0x8B, 0x9F, 0xF8, 0x10, 0x00, 0x00, 0x89, 0x9D, 0x08, 0x11, 0x00, 0x00, 0x01, 0x9C,
                0x87, 0x08, 0x12, 0x00, 0x00,
            ]
            && case.request.mem_layout == MemoryLayout::ReadWrite
            && case.request.gpr[0] == 4
            && case.request.gpr[5] == case.request.mem_base
            && case.request.gpr[7] == case.request.mem_base
            && &case.request.mem_init[0x10f8..0x10fc] == 0xc317_62c9_u32.to_le_bytes().as_slice()
            && &case.request.mem_init[0x1218..0x121c] == 0xb473_ca61_u32.to_le_bytes().as_slice()
            && case
                .instructions
                .iter()
                .any(|inst| matches!(inst.code(), Code::Add_rm32_r32))
    }

    fn has_exit_deferred_af_source_shape(case: &GeneratedCase) -> bool {
        if case.request.guest_mode != GuestMode::X86_64 {
            return false;
        }
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];
        bytes
            == [
                0x48, 0xBF, 0xC8, 0x01, 0x00, 0x10, 0x00, 0x50, 0x00, 0x00, 0x48, 0x39, 0x17,
            ]
            && case.request.mem_layout == MemoryLayout::ReadWrite
            && case.request.gpr[2] == 0x2ae6_8de2_9531_cf7c
            && &case.request.mem_init[0x1c8..0x1d0]
                == 0x35b1_150d_7e48_4725_u64.to_le_bytes().as_slice()
            && case
                .instructions
                .iter()
                .any(|inst| matches!(inst.code(), Code::Cmp_rm64_r64))
    }

    fn has_i386_stack_pair_restore_shape(case: &GeneratedCase) -> bool {
        if case.request.guest_mode != GuestMode::X86 {
            return false;
        }
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];
        bytes
            == [
                0x56, 0x53, 0x31, 0xDB, 0x31, 0xF6, 0x5B, 0x5E, 0x8B, 0x43, 0x1C, 0x31, 0xF0,
            ]
            && case.request.mem_layout == MemoryLayout::ReadWrite
            && case.request.gpr[3] == case.request.mem_base + 0x100
            && case.request.gpr[6] == 0x1357_9bdf
            && &case.request.mem_init[0x11c..0x120] == 0xfeed_c0de_u32.to_le_bytes().as_slice()
    }

    fn has_lazy_flag_fault_shape(case: &GeneratedCase) -> bool {
        case.request.mem_layout == MemoryLayout::ReadWriteThenReadOnly
            && case
                .instructions
                .iter()
                .any(|inst| matches!(inst.code(), Code::Inc_rm64 | Code::Inc_rm32))
            && case
                .instructions
                .iter()
                .any(|inst| matches!(inst.code(), Code::Mov_rm64_r64 | Code::Mov_rm32_r32))
    }

    fn has_setcc_address_matrix_shape(case: &GeneratedCase, guest_mode: GuestMode) -> bool {
        let expected_base = match guest_mode {
            GuestMode::X86_64 => Register::R15,
            GuestMode::X86 => Register::EDI,
        };
        case.instructions.iter().any(|inst| {
            inst.code() == Code::Setae_rm8
                && inst.memory_base() == expected_base
                && inst.memory_index() == Register::None
                && inst.memory_displacement64() == SETCC_ADDRESS_MATRIX_DISPLACEMENT
                && request_memory_operand_offset(&case.request, inst, 1)
                    == Some(SETCC_ADDRESS_MATRIX_DISPLACEMENT as usize)
        })
    }

    fn has_indexed_setcc_address_matrix_shape(case: &GeneratedCase, guest_mode: GuestMode) -> bool {
        let (expected_base, expected_index) = match guest_mode {
            GuestMode::X86_64 => (Register::R15, Register::RAX),
            GuestMode::X86 => (Register::EDI, Register::EAX),
        };
        case.instructions.iter().any(|inst| {
            inst.code() == Code::Setae_rm8
                && inst.memory_base() == expected_base
                && inst.memory_index() == expected_index
                && inst.memory_index_scale() == 2
                && inst.memory_displacement64() == SETCC_ADDRESS_MATRIX_DISPLACEMENT
                && request_memory_operand_offset(&case.request, inst, 1)
                    == Some(SETCC_ADDRESS_MATRIX_DISPLACEMENT as usize + 8)
        })
    }

    fn has_negative_setcc_address_matrix_shape(
        case: &GeneratedCase,
        guest_mode: GuestMode,
    ) -> bool {
        let expected_base = match guest_mode {
            GuestMode::X86_64 => Register::R15,
            GuestMode::X86 => Register::EDI,
        };
        case.instructions.iter().any(|inst| {
            inst.code() == Code::Setae_rm8
                && inst.memory_base() == expected_base
                && inst.memory_index() == Register::None
                && match guest_mode {
                    GuestMode::X86_64 => {
                        request_memory_operand_offset(&case.request, inst, 1) == Some(0xfff)
                    }
                    GuestMode::X86 => inst.memory_displacement64() == 0xffff_efff,
                }
        })
    }

    fn has_special_base_setcc_address_matrix_shape(
        case: &GeneratedCase,
        guest_mode: GuestMode,
    ) -> bool {
        let (expected_base, expected_index) = match guest_mode {
            GuestMode::X86_64 => (Register::R13, Register::RAX),
            GuestMode::X86 => (Register::EBP, Register::EAX),
        };
        let saw_base = case.instructions.iter().any(|inst| {
            inst.code() == Code::Setae_rm8
                && inst.memory_base() == expected_base
                && inst.memory_index() == Register::None
                && request_memory_operand_offset(&case.request, inst, 1) == Some(0x1073)
        });
        let saw_indexed = case.instructions.iter().any(|inst| {
            inst.code() == Code::Setae_rm8
                && inst.memory_base() == expected_base
                && inst.memory_index() == expected_index
                && inst.memory_index_scale() == 4
                && request_memory_operand_offset(&case.request, inst, 1) == Some(0x2083)
        });
        saw_base && saw_indexed
    }

    fn has_address_helper_surface_shape(case: &GeneratedCase, guest_mode: GuestMode) -> bool {
        let (base, index, special_base) = match guest_mode {
            GuestMode::X86_64 => (Register::RDI, Register::RAX, Register::R13),
            GuestMode::X86 => (Register::EDI, Register::EAX, Register::EBP),
        };
        let saw_large_base = case.instructions.iter().any(|inst| {
            matches!(
                inst.code(),
                Code::Mov_r64_rm64 | Code::Mov_r32_rm32 | Code::Mov_rm64_r64 | Code::Mov_rm32_r32
            ) && inst.memory_base() == base
                && inst.memory_index() == Register::None
                && inst.memory_displacement64() == 0x10f8
        });
        let saw_special_base = case.instructions.iter().any(|inst| {
            matches!(inst.code(), Code::Mov_rm64_r64 | Code::Mov_rm32_r32)
                && inst.memory_base() == special_base
                && inst.memory_index() == Register::None
                && inst.memory_displacement64() == 0x1108
        });
        let saw_indexed = case.instructions.iter().any(|inst| {
            matches!(inst.code(), Code::Add_rm64_r64 | Code::Add_rm32_r32)
                && inst.memory_base() == base
                && inst.memory_index() == index
                && inst.memory_index_scale() == 4
                && inst.memory_displacement64() == 0x1208
        });
        saw_large_base && saw_special_base && saw_indexed
    }

    fn has_utf8_simd_count_shape(case: &GeneratedCase) -> bool {
        let count = |code| {
            case.instructions
                .iter()
                .filter(|inst| inst.code() == code)
                .count()
        };
        let Some(mem_offset) =
            request_memory_operand_offset(&case.request, &case.instructions[0], 8)
        else {
            return false;
        };
        count(Code::Movzx_r32_rm16) == 4
            && count(Code::Movd_xmm_rm32) == 4
            && count(Code::Pcmpgtb_xmm_xmmm128) == 4
            && count(Code::Punpcklbw_xmm_xmmm128) == 4
            && count(Code::Pshuflw_xmm_xmmm128_imm8) == 4
            && count(Code::Pshufd_xmm_xmmm128_imm8) >= 5
            && count(Code::Paddq_xmm_xmmm128) >= 4
            && count(Code::Movq_xmmm64_xmm) == 1
            && &case.request.mem_init[mem_offset..mem_offset + 8]
                == [0x61, 0x00, 0xbf, 0x00, 0xc2, 0x00, 0x80, 0x00]
            && case.request.xmm[6] == [0xbf, 0xbf, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            && case.request.xmm[7] == [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    }

    fn has_string_store_liveness_shape(case: &GeneratedCase) -> bool {
        case.instructions
            .iter()
            .any(|inst| inst.code() == Code::Stosq_m64_RAX && inst.has_rep_prefix())
            && case.instructions.len() == 10
            && case.request.gpr[0] == 0x9e37_79b9_7f4a_7c15
            && case.request.gpr[1] == 7
            && case.request.gpr[7] == case.request.mem_base + 0x800
            && case.request.rflags & (1 << 10) == 0
    }

    fn has_simd_nul_scan_shape(case: &GeneratedCase) -> bool {
        let count = |code| {
            case.instructions
                .iter()
                .filter(|inst| inst.code() == code)
                .count()
        };
        count(Code::Movdqu_xmm_xmmm128) == 2
            && count(Code::Pcmpeqb_xmm_xmmm128) == 2
            && count(Code::Pmovmskb_r32_xmm) == 2
            && count(Code::Bsf_r32_rm32) == 2
            && case.request.gpr[7] == case.request.mem_base + 0x100
            && case.request.mem_init[0x108] == 0
            && case.request.mem_init[0x10f] == 0
            && case.request.mem_init[0x123] == 0
            && case.request.mem_init[0x132] == 0
    }

    fn has_legacy_scalar_zero_width_shape(case: &GeneratedCase) -> bool {
        let Some(window) = case.instructions.windows(3).find(|window| {
            window[0].code() == Code::Pxor_xmm_xmmm128
                && window[1].code() == Code::Movsd_xmm_xmmm64
                && window[2].code() == Code::Addss_xmm_xmmm32
        }) else {
            return false;
        };
        let Some(mem_offset) = request_memory_operand_offset(&case.request, &window[1], 8) else {
            return false;
        };
        &case.request.mem_init[mem_offset..mem_offset + 8] == 1.0f64.to_le_bytes()
            && &case.request.xmm[2][..4] == 1.0f32.to_le_bytes()
    }

    fn has_subword_disp_shape(case: &GeneratedCase, guest_mode: GuestMode) -> bool {
        let base = valid_mem_base_reg(guest_mode);
        let mut saw_load8 = false;
        let mut saw_store8 = false;
        let mut saw_load16 = false;
        let mut saw_store16 = false;
        let mut saw_load32 = false;
        let mut saw_store32 = false;
        let mut saw_load64 = guest_mode != GuestMode::X86_64;
        let mut saw_store64 = guest_mode != GuestMode::X86_64;

        for inst in &case.instructions {
            if inst.memory_base() != base || inst.memory_index() != Register::None {
                continue;
            }
            let disp = memory_disp_i64(guest_mode, inst);
            if !(-256..=-1).contains(&disp) {
                continue;
            }
            match inst.code() {
                Code::Mov_r8_rm8
                    if request_memory_operand_offset(&case.request, inst, 1).is_some() =>
                {
                    saw_load8 = true;
                }
                Code::Mov_rm8_r8
                    if request_memory_operand_offset(&case.request, inst, 1).is_some() =>
                {
                    saw_store8 = true;
                }
                Code::Mov_r16_rm16
                    if disp & 1 != 0
                        && request_memory_operand_offset(&case.request, inst, 2).is_some() =>
                {
                    saw_load16 = true;
                }
                Code::Mov_rm16_r16
                    if disp & 1 != 0
                        && request_memory_operand_offset(&case.request, inst, 2).is_some() =>
                {
                    saw_store16 = true;
                }
                Code::Mov_r32_rm32
                    if disp & 3 != 0
                        && request_memory_operand_offset(&case.request, inst, 4).is_some() =>
                {
                    saw_load32 = true;
                }
                Code::Mov_rm32_r32
                    if disp & 3 != 0
                        && request_memory_operand_offset(&case.request, inst, 4).is_some() =>
                {
                    saw_store32 = true;
                }
                Code::Mov_r64_rm64
                    if disp & 7 != 0
                        && request_memory_operand_offset(&case.request, inst, 8).is_some() =>
                {
                    saw_load64 = true;
                }
                Code::Mov_rm64_r64
                    if disp & 7 != 0
                        && request_memory_operand_offset(&case.request, inst, 8).is_some() =>
                {
                    saw_store64 = true;
                }
                _ => {}
            }
        }

        saw_load8
            && saw_store8
            && saw_load16
            && saw_store16
            && saw_load32
            && saw_store32
            && saw_load64
            && saw_store64
    }

    fn memory_disp_i64(guest_mode: GuestMode, inst: &Instruction) -> i64 {
        match guest_mode {
            GuestMode::X86_64 => inst.memory_displacement64() as i64,
            GuestMode::X86 => (inst.memory_displacement64() as u32 as i32) as i64,
        }
    }

    fn has_no_base_rm_fault_shape(case: &GeneratedCase) -> bool {
        case.request.mem_layout == MemoryLayout::None
            && case.instructions.iter().any(|inst| {
                matches!(inst.code(), Code::Mov_rm64_r64 | Code::Mov_rm32_r32)
                    && inst.memory_base() == Register::None
                    && inst.memory_index() == Register::None
                    && inst.memory_displacement64() == 0
            })
    }

    fn has_packed_fp_to_int_exception_shape(case: &GeneratedCase) -> bool {
        case.instructions
            .iter()
            .any(|inst| packed_fp_to_int_source_kind(inst.code()).is_some())
            && case.request.xmm[2] != [0; VECTOR_REG_SIZE]
    }

    fn has_simd_fp_exception_shape(case: &GeneratedCase) -> bool {
        case.instructions
            .iter()
            .any(|inst| simd_fp_exception_source_kind(inst.code()).is_some())
            && case.request.xmm[2] != [0; VECTOR_REG_SIZE]
    }

    fn has_unmasked_invalid_mxcsr(case: &GeneratedCase) -> bool {
        case.request.mxcsr & MXCSR_INVALID_EXCEPTION_MASK == 0
    }

    fn has_unmasked_denormal_mxcsr(case: &GeneratedCase) -> bool {
        case.request.mxcsr & MXCSR_DENORMAL_EXCEPTION_MASK == 0
    }

    fn has_invalid_lock_prefix_shape(case: &GeneratedCase) -> bool {
        case.instructions
            .iter()
            .any(|inst| inst.has_lock_prefix() && !inst.code().op_code().can_use_lock_prefix())
    }

    #[test]
    fn nonfaulting_memory_chains_rebuild_a_base_only_address() {
        let mut rng = StdRng::seed_from_u64(0x6d65_6d63_6861_696e);
        let mut generated = 0;
        for _ in 0..2_048 {
            let Some(case) = build_memory_chain_case(&mut rng, 20) else {
                continue;
            };
            let memory = case
                .instructions
                .last()
                .unwrap_or_else(|| panic!("memory chain must have a terminal access"));
            assert_eq!(memory.memory_base(), VALID_MEM_BASE_REG);
            assert_eq!(memory.memory_index(), Register::None);
            generated += 1;
            if generated == 256 {
                break;
            }
        }
        assert_eq!(generated, 256);
    }

    #[test]
    fn memory_bit_test_templates_keep_register_indices_in_bounds() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for code in [
                    Code::Bt_rm16_r16,
                    Code::Bt_rm32_r32,
                    Code::Bt_rm64_r64,
                    Code::Bts_rm16_r16,
                    Code::Bts_rm32_r32,
                    Code::Bts_rm64_r64,
                    Code::Btr_rm16_r16,
                    Code::Btr_rm32_r32,
                    Code::Btr_rm64_r64,
                    Code::Btc_rm16_r16,
                    Code::Btc_rm32_r32,
                    Code::Btc_rm64_r64,
                ] {
                    let mut rng = StdRng::seed_from_u64(0x6269_745f_6d65_6d00 ^ code as u64);
                    let case = build_template_shape_case_for_code(
                        &mut rng,
                        GuestMode::X86_64,
                        code,
                        TemplateShape::MemoryBaseForm,
                        true,
                    )
                    .unwrap_or_else(|| panic!("{code:?} must have a memory template"));
                    let inst = case
                        .instructions
                        .iter()
                        .find(|inst| inst.code() == code)
                        .unwrap_or_else(|| panic!("{code:?} must be present"));
                    assert_eq!(inst.op0_kind(), OpKind::Memory, "{code:?}");
                    let index = request_gpr_index(inst.op1_register().full_register())
                        .unwrap_or_else(|| panic!("bit index must be a GPR"));
                    assert_eq!(case.request.gpr[index], 7, "{code:?}");
                }
            })
            .expect("spawn memory bit template test worker")
            .join()
            .expect("memory bit template test worker completed");
    }

    #[test]
    fn clean_string_cases_keep_the_full_rep_span_mapped() {
        let mut rng = StdRng::seed_from_u64(0x57_12_1f_5afe);
        let options = GenerateOptions {
            guest_mode: GuestMode::X86_64,
            allow_memory: true,
            allow_faults: false,
            min_insts: 4,
            max_insts: 24,
            ..GenerateOptions::default()
        };
        let mut saw_forward = false;
        let mut saw_backward = false;

        for _ in 0..512 {
            let case = build_string_rep_case(&mut rng, options, 12)
                .expect("clean string case must be generated");
            let string = case
                .instructions
                .last()
                .expect("missing string instruction");
            let (element_bytes, pointers): (u64, &[Register]) = match string.code() {
                Code::Movsb_m8_m8 | Code::Cmpsb_m8_m8 => (1, &[Register::RSI, Register::RDI]),
                Code::Movsw_m16_m16 | Code::Cmpsw_m16_m16 => (2, &[Register::RSI, Register::RDI]),
                Code::Movsd_m32_m32 | Code::Cmpsd_m32_m32 => (4, &[Register::RSI, Register::RDI]),
                Code::Movsq_m64_m64 | Code::Cmpsq_m64_m64 => (8, &[Register::RSI, Register::RDI]),
                Code::Stosb_m8_AL | Code::Scasb_AL_m8 => (1, &[Register::RDI]),
                Code::Stosw_m16_AX | Code::Scasw_AX_m16 => (2, &[Register::RDI]),
                Code::Stosd_m32_EAX | Code::Scasd_EAX_m32 => (4, &[Register::RDI]),
                Code::Stosq_m64_RAX | Code::Scasq_RAX_m64 => (8, &[Register::RDI]),
                Code::Lodsb_AL_m8 => (1, &[Register::RSI]),
                Code::Lodsw_AX_m16 => (2, &[Register::RSI]),
                Code::Lodsd_EAX_m32 => (4, &[Register::RSI]),
                Code::Lodsq_RAX_m64 => (8, &[Register::RSI]),
                code => panic!("unexpected string instruction {code:?}"),
            };
            let count = case
                .instructions
                .iter()
                .rev()
                .find(|inst| {
                    inst.code() == Code::Mov_r64_imm64 && inst.op0_register() == Register::RCX
                })
                .expect("missing REP count setup")
                .immediate64();
            if count == 0 {
                continue;
            }

            let mut backward = case.request.rflags & (1 << 10) != 0;
            for inst in &case.instructions {
                match inst.code() {
                    Code::Cld => backward = false,
                    Code::Std => backward = true,
                    _ => {}
                }
            }
            saw_forward |= !backward;
            saw_backward |= backward;

            let span = (count - 1) * element_bytes;
            let mem_start = case.request.mem_base;
            let mem_end = mem_start + u64::from(case.request.mem_len);
            for pointer in pointers {
                let start = case
                    .instructions
                    .iter()
                    .rev()
                    .find(|inst| {
                        inst.code() == Code::Mov_r64_imm64 && inst.op0_register() == *pointer
                    })
                    .expect("missing string pointer setup")
                    .immediate64();
                let lowest = if backward { start - span } else { start };
                let highest = if backward { start } else { start + span };
                assert!(lowest >= mem_start);
                assert!(highest + element_bytes <= mem_end);
            }
        }

        assert!(saw_forward && saw_backward);
    }

    #[test]
    fn deterministic_lowering_hazard_cases_cover_flag_join_and_address_matrix() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for (guest_mode, seed) in [
                    (GuestMode::X86_64, 0x1f1a_6400),
                    (GuestMode::X86, 0x1f1a_3200),
                ] {
                    let mut rng = StdRng::seed_from_u64(seed);
                    let cases =
                        deterministic_lowering_hazard_cases(&mut rng, guest_mode, true, true);

                    assert!(
                        cases.iter().all(|case| {
                            case.request.gpr[4] == guest_rsp(guest_mode)
                                || has_runnable_return_stack(case, guest_mode)
                        }),
                        "deterministic hazards must seed a runnable stack for {guest_mode:?}"
                    );
                    let divide_kinds = cases
                        .iter()
                        .filter_map(wide_divide_kind)
                        .collect::<Vec<_>>();
                    if guest_mode == GuestMode::X86_64 {
                        assert_eq!(
                            divide_kinds,
                            [(false, false), (true, false), (true, true)],
                            "wide divide hazards must cover unsigned and signed runtime handoff plus CQO fast path"
                        );
                    } else {
                        assert!(
                            divide_kinds.is_empty(),
                            "wide divide hazards must stay x86-64-only"
                        );
                    }
                    assert!(
                        cases.iter().any(|case| has_flag_join_hazard_shape(case)),
                        "expected deterministic flag-join hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_signed_flag_join_hazard_shape(case)),
                        "expected deterministic signed flag-join hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_parity_flag_join_hazard_shape(case)),
                        "expected deterministic parity flag-join hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_overflow_flag_join_hazard_shape(case)),
                        "expected deterministic overflow flag-join hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_sbb_flag_join_hazard_shape(case)),
                        "expected deterministic sbb flag-join hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_cmov_flag_join_hazard_shape(case)),
                        "expected deterministic cmov flag-join hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_lazy_flag_source_clobber_shape(case)),
                        "expected deterministic lazy flag source clobber hazard for {guest_mode:?}"
                    );
                    for compare in [
                        Code::Ucomiss_xmm_xmmm32,
                        Code::Ucomisd_xmm_xmmm64,
                        Code::Comiss_xmm_xmmm32,
                        Code::Comisd_xmm_xmmm64,
                    ] {
                        let case = cases
                            .iter()
                            .find(|case| has_scalar_fp_condition_shape(case, compare))
                            .unwrap_or_else(|| {
                                panic!(
                                    "expected deterministic scalar FP condition case for {compare:?} in {guest_mode:?}"
                                )
                            });
                        assert_eq!(case.request.gpr[0] & 0xff, 0xaa);
                        assert_eq!(case.request.mxcsr, DEFAULT_MXCSR);
                    }
                    assert_eq!(
                        cases.iter().any(has_cmp_imm_return_shape),
                        guest_mode == GuestMode::X86_64,
                        "CMP/RET target-preservation hazard must stay x86-64-only"
                    );
                    assert_eq!(
                        cases.iter().any(has_wide_flag_home_store_shape),
                        guest_mode == GuestMode::X86_64,
                        "live-wide flag-home store hazards must stay x86-64-only"
                    );
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_rmw_exit_pf_source_shape(case, guest_mode)),
                        "expected deterministic RMW exit PF-source hazard for {guest_mode:?}"
                    );
                    if guest_mode == GuestMode::X86_64 {
                        assert!(
                            cases.iter().any(has_exit_deferred_af_source_shape),
                            "expected deterministic exit deferred AF-source hazard"
                        );
                    } else {
                        assert!(
                            !cases.iter().any(has_exit_deferred_af_source_shape),
                            "exit deferred AF-source hazard must stay x86-64-only"
                        );
                    }
                    if guest_mode == GuestMode::X86 {
                        assert!(
                            cases.iter().any(has_i386_stack_pair_restore_shape),
                            "expected deterministic i386 stack-pair restore hazard"
                        );
                    } else {
                        assert!(
                            !cases.iter().any(has_i386_stack_pair_restore_shape),
                            "i386 stack-pair restore hazard must stay x86-only"
                        );
                    }
                    assert!(
                        cases.iter().any(|case| has_lazy_flag_fault_shape(case)),
                        "expected deterministic lazy flag fault hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_setcc_address_matrix_shape(case, guest_mode)),
                        "expected deterministic setcc address-matrix hazard for {guest_mode:?}"
                    );
                    let address_case = cases
                        .iter()
                        .find(|case| has_setcc_address_matrix_shape(case, guest_mode))
                        .expect("address hazard case");
                    assert_eq!(address_case.request.mem_layout, MemoryLayout::ReadWrite);
                    assert_eq!(address_case.request.mem_len, MAX_MEM_BYTES as u32);
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_indexed_setcc_address_matrix_shape(case, guest_mode)),
                        "expected deterministic indexed setcc address-matrix hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_negative_setcc_address_matrix_shape(case, guest_mode)),
                        "expected deterministic negative setcc address-matrix hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases.iter().any(|case| {
                            has_special_base_setcc_address_matrix_shape(case, guest_mode)
                        }),
                        "expected deterministic special-base setcc address-matrix hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases
                            .iter()
                            .any(|case| has_address_helper_surface_shape(case, guest_mode)),
                        "expected deterministic address-helper surface hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases.iter().any(|case| has_subword_disp_shape(case, guest_mode)),
                        "expected deterministic signed-imm9 subword displacement hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases.iter().any(has_utf8_simd_count_shape),
                        "expected deterministic UTF-8 SIMD count hazard for {guest_mode:?}"
                    );
                    assert_eq!(
                        cases.iter().any(has_string_store_liveness_shape),
                        guest_mode == GuestMode::X86_64,
                        "REP STOSQ liveness hazard must stay x86-64-only"
                    );
                    assert_eq!(
                        cases.iter().any(has_simd_nul_scan_shape),
                        guest_mode == GuestMode::X86_64,
                        "SIMD NUL-scan hazard must stay x86-64-only"
                    );
                    assert!(
                        cases.iter().any(has_legacy_scalar_zero_width_shape),
                        "expected deterministic legacy scalar SSE zero-width hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases.iter().any(has_no_base_rm_fault_shape),
                        "expected deterministic no-base RM fault hazard for {guest_mode:?}"
                    );
                }
            })
            .expect("spawn deterministic lowering hazard test")
            .join()
            .expect("deterministic lowering hazard test completed");
    }

    #[test]
    fn faulting_rmw_flag_cases_reach_the_read_only_page() {
        for (guest_mode, seed) in [
            (GuestMode::X86_64, 0xf417_6400),
            (GuestMode::X86, 0xf417_3200),
        ] {
            let mut rng = StdRng::seed_from_u64(seed);
            let cases = build_faulting_rmw_flag_cases(&mut rng, guest_mode);
            assert_eq!(cases.len(), 16, "missing {guest_mode:?} RMW fault cases");
            assert!(cases.iter().all(|case| {
                case.kind == CaseKind::FaultChain
                    && case.request.mem_layout == MemoryLayout::ReadWriteThenReadOnly
                    && case.request.gpr[6] >= case.request.mem_base + fault_protect_granule() as u64
            }));
        }
    }

    #[test]
    fn carry_rmw_edge_cases_cover_successful_wraparound() {
        for (guest_mode, seed) in [
            (GuestMode::X86_64, 0xc411_6400),
            (GuestMode::X86, 0xc411_3200),
        ] {
            let mut rng = StdRng::seed_from_u64(seed);
            let cases = build_carry_rmw_edge_cases(&mut rng, guest_mode);
            assert_eq!(cases.len(), 8, "missing {guest_mode:?} carry RMW cases");
            assert!(cases.iter().all(|case| {
                case.kind == CaseKind::FocusedSequence
                    && case.request.mem_layout == MemoryLayout::ReadWrite
                    && case.request.rflags & 1 != 0
                    && case.request.gpr[2] == u64::MAX
            }));
        }
    }

    #[test]
    fn deterministic_simd_exception_hazards_cover_masked_and_unmasked_conversions() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for (guest_mode, seed) in [
                    (GuestMode::X86_64, 0x5eed_6400),
                    (GuestMode::X86, 0x5eed_3200),
                ] {
                    let mut rng = StdRng::seed_from_u64(seed);
                    let cases = deterministic_simd_exception_hazard_cases(
                        &mut rng,
                        guest_mode,
                        true,
                        X86Features::all_known(),
                    );
                    assert!(
                        cases.iter().any(has_packed_fp_to_int_exception_shape),
                        "expected deterministic packed FP-to-int exception hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases.iter().any(has_simd_fp_exception_shape),
                        "expected deterministic SIMD FP exception hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases.iter().any(has_unmasked_invalid_mxcsr),
                        "expected deterministic unmasked invalid MXCSR hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases.iter().any(has_unmasked_denormal_mxcsr),
                        "expected deterministic unmasked denormal MXCSR hazard for {guest_mode:?}"
                    );
                    assert!(
                        cases.iter().any(|case| !has_unmasked_invalid_mxcsr(case)),
                        "expected deterministic masked invalid MXCSR hazard for {guest_mode:?}"
                    );
                    assert_eq!(
                        cases.iter().any(|case| {
                            case.instructions.iter().any(|inst| {
                                inst.code() == Code::VEX_Vfnmadd213ps_ymm_ymm_ymmm256
                            })
                        }),
                        guest_mode == GuestMode::X86_64,
                        "unexpected FMA exception-priority coverage for {guest_mode:?}"
                    );

                    let mut rng = StdRng::seed_from_u64(seed);
                    let non_faulting_cases = deterministic_simd_exception_hazard_cases(
                        &mut rng,
                        guest_mode,
                        false,
                        X86Features::all_known(),
                    );
                    assert!(
                        non_faulting_cases
                            .iter()
                            .all(|case| !has_unmasked_invalid_mxcsr(case)),
                        "non-faulting deterministic hazards must not clear the invalid mask for {guest_mode:?}"
                    );
                    assert!(
                        non_faulting_cases
                            .iter()
                            .all(|case| !has_unmasked_denormal_mxcsr(case)),
                        "non-faulting deterministic hazards must not clear the denormal mask for {guest_mode:?}"
                    );
                }
            })
            .expect("spawn deterministic SIMD exception hazard test")
            .join()
            .expect("deterministic SIMD exception hazard test completed");
    }

    #[test]
    fn deterministic_lock_prefix_hazards_cover_invalid_lock_prefix() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for (guest_mode, seed) in [
                    (GuestMode::X86_64, 0xecec_6400),
                    (GuestMode::X86, 0xecec_3200),
                ] {
                    let mut rng = StdRng::seed_from_u64(seed);
                    let cases =
                        deterministic_lock_prefix_hazard_cases(&mut rng, guest_mode, true);
                    assert!(
                        cases.iter().any(has_invalid_lock_prefix_shape),
                        "expected deterministic invalid LOCK prefix hazard for {guest_mode:?}"
                    );

                    let mut rng = StdRng::seed_from_u64(seed);
                    assert!(
                        deterministic_lock_prefix_hazard_cases(&mut rng, guest_mode, false)
                            .is_empty(),
                        "non-faulting deterministic hazards must not include LOCK trap cases for {guest_mode:?}"
                    );
                }
            })
            .expect("spawn deterministic LOCK prefix hazard test")
            .join()
            .expect("deterministic LOCK prefix hazard test completed");
    }

    #[test]
    fn deterministic_hazards_cover_address_wrap_and_epilogue_faults() {
        let mut rng = StdRng::seed_from_u64(0xadd3_3200);
        let address_cases = build_addr32_eip_relative_cases(&mut rng, GuestMode::X86_64);
        assert_eq!(address_cases.len(), 2);
        assert!(address_cases.iter().all(|case| {
            case.request.mem_base == 0x4000_0000
                && case.request.code_bytes[0] == 0x67
                && matches!(
                    case.instructions[0].code(),
                    Code::Add_r32_rm32 | Code::Lea_r32_m
                )
        }));

        let mut rng = StdRng::seed_from_u64(0x1ea0_0e70);
        let fault_cases = build_return_fault_cases(&mut rng, GuestMode::X86_64);
        assert_eq!(fault_cases.len(), 3);
        assert!(fault_cases[..2].iter().all(|case| {
            case.kind == CaseKind::FaultChain
                && case.request.code_bytes[..2] == [0xc9, 0xc3]
                && case.request.instruction_starts[..2] == [1, 1]
        }));
        assert_eq!(
            fault_cases[0].request.gpr[5],
            guest_mem_base(GuestMode::X86_64)
        );
        assert_eq!(
            fault_cases[1].request.gpr[5],
            guest_rsp(GuestMode::X86_64) - 16
        );

        assert_eq!(
            fault_cases[2].request.code_bytes[..4],
            [0x66, 0xc2, 0x08, 0x00]
        );
        assert_eq!(
            fault_cases[2].request.gpr[4],
            guest_rsp(GuestMode::X86_64) - 16
        );
    }

    #[test]
    fn focused_sequence_generation_surfaces_lowering_hazards() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for (guest_mode, seed) in [
                    (GuestMode::X86_64, 0xf106_6400),
                    (GuestMode::X86, 0xf106_3200),
                ] {
                    let mut rng = StdRng::seed_from_u64(seed);
                    let mut saw_flag_join = false;
                    let mut saw_signed_flag_join = false;
                    let mut saw_parity_flag_join = false;
                    let mut saw_overflow_flag_join = false;
                    let mut saw_address_matrix = false;
                    let mut saw_lazy_flag_source = false;
                    let mut saw_lazy_flag_fault = false;
                    let mut saw_indexed_address_matrix = false;
                    let mut saw_negative_address_matrix = false;
                    let mut saw_special_base_address_matrix = false;
                    let mut saw_address_helper_surface = false;
                    let mut saw_subword_disp = false;
                    let mut saw_no_base_rm_fault = false;
                    let mut saw_packed_fp_to_int_exception = false;
                    let mut saw_simd_fp_exception = false;
                    let mut saw_legacy_scalar_zero_width = false;

                    for _ in 0..4096 {
                        let case = build_focused_sequence_case(
                            &mut rng,
                            GenerateOptions {
                                guest_mode,
                                allow_memory: true,
                                allow_faults: true,
                                x87_only: false,
                                min_insts: 3,
                                max_insts: 10,
                            },
                            X86Features::all_known(),
                            6,
                        )
                        .unwrap_or_else(|| {
                            panic!("missing focused lowering hazard case for {guest_mode:?}")
                        });
                        saw_flag_join |= has_flag_join_hazard_shape(&case);
                        saw_signed_flag_join |= has_signed_flag_join_hazard_shape(&case);
                        saw_parity_flag_join |= has_parity_flag_join_hazard_shape(&case);
                        saw_overflow_flag_join |= has_overflow_flag_join_hazard_shape(&case);
                        saw_address_matrix |= has_setcc_address_matrix_shape(&case, guest_mode);
                        saw_lazy_flag_source |= has_lazy_flag_source_clobber_shape(&case);
                        saw_lazy_flag_fault |= has_lazy_flag_fault_shape(&case);
                        saw_indexed_address_matrix |=
                            has_indexed_setcc_address_matrix_shape(&case, guest_mode);
                        saw_negative_address_matrix |=
                            has_negative_setcc_address_matrix_shape(&case, guest_mode);
                        saw_special_base_address_matrix |=
                            has_special_base_setcc_address_matrix_shape(&case, guest_mode);
                        saw_address_helper_surface |=
                            has_address_helper_surface_shape(&case, guest_mode);
                        saw_subword_disp |= has_subword_disp_shape(&case, guest_mode);
                        saw_no_base_rm_fault |= has_no_base_rm_fault_shape(&case);
                        saw_packed_fp_to_int_exception |=
                            has_packed_fp_to_int_exception_shape(&case);
                        saw_simd_fp_exception |= has_simd_fp_exception_shape(&case);
                        saw_legacy_scalar_zero_width |= has_legacy_scalar_zero_width_shape(&case);
                        if saw_flag_join
                            && saw_signed_flag_join
                            && saw_parity_flag_join
                            && saw_overflow_flag_join
                            && saw_address_matrix
                            && saw_lazy_flag_source
                            && saw_lazy_flag_fault
                            && saw_indexed_address_matrix
                            && saw_negative_address_matrix
                            && saw_special_base_address_matrix
                            && saw_address_helper_surface
                            && saw_subword_disp
                            && saw_no_base_rm_fault
                            && saw_packed_fp_to_int_exception
                            && saw_simd_fp_exception
                            && saw_legacy_scalar_zero_width
                        {
                            break;
                        }
                    }

                    assert!(
                        saw_flag_join,
                        "expected focused generation to surface flag-join hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_signed_flag_join,
                        "expected focused generation to surface signed flag-join hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_parity_flag_join,
                        "expected focused generation to surface parity flag-join hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_overflow_flag_join,
                        "expected focused generation to surface overflow flag-join hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_address_matrix,
                        "expected focused generation to surface address-matrix hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_lazy_flag_source,
                        "expected focused generation to surface lazy-flag-source hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_lazy_flag_fault,
                        "expected focused generation to surface lazy-flag fault hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_indexed_address_matrix,
                        "expected focused generation to surface indexed address-matrix hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_negative_address_matrix,
                        "expected focused generation to surface negative address-matrix hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_special_base_address_matrix,
                        "expected focused generation to surface special-base address-matrix hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_address_helper_surface,
                        "expected focused generation to surface address-helper surface hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_subword_disp,
                        "expected focused generation to surface signed-imm9 subword displacement hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_no_base_rm_fault,
                        "expected focused generation to surface no-base RM fault hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_packed_fp_to_int_exception,
                        "expected focused generation to surface packed FP-to-int exception hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_simd_fp_exception,
                        "expected focused generation to surface SIMD FP exception hazards in {guest_mode:?}"
                    );
                    assert!(
                        saw_legacy_scalar_zero_width,
                        "expected focused generation to surface legacy scalar SSE zero-width hazards in {guest_mode:?}"
                    );
                }
            })
            .expect("spawn lowering hazard focused sequence generation test")
            .join()
            .expect("lowering hazard focused sequence generation test completed");
    }

    #[test]
    fn deterministic_case_builder_covers_legacy_simd_dirty_copy_sequence() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for guest_mode in [GuestMode::X86_64, GuestMode::X86] {
                    for &code in TARGETED_LEGACY_SIMD_DIRTY_COPY_CODES {
                        let case = stable_deterministic_case_for_code(
                            guest_mode,
                            true,
                            X86Features::all_known(),
                            code,
                        )
                        .unwrap_or_else(|| {
                            panic!(
                                "missing deterministic legacy simd dirty-copy case for {guest_mode:?} {code:?}"
                            )
                        });
                        assert_eq!(case.kind, CaseKind::FocusedSequence);
                        assert!(requested_code_matches_program(code, &case.instructions));
                        assert_eq!(case.instructions.len(), 3);
                        assert_eq!(case.instructions[0].code(), Code::Movdqa_xmm_xmmm128);
                        assert_eq!(case.instructions[1].code(), Code::Pcmpeqd_xmm_xmmm128);
                        assert_eq!(case.instructions[2].code(), Code::Movdqa_xmm_xmmm128);

                        let mem_offset =
                            request_memory_operand_offset(&case.request, &case.instructions[0], 16)
                                .expect("targeted simd case memory offset");
                        assert_eq!(
                            &case.request.mem_init[mem_offset..mem_offset + 16],
                            &[
                                0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
                                0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
                            ]
                        );
                        assert_eq!(
                            case.request.xmm[6],
                            [
                                0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
                                0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
                            ]
                        );
                    }
                }
            })
            .expect("spawn legacy simd dirty-copy deterministic test")
            .join()
            .expect("join legacy simd dirty-copy deterministic test");
    }

    #[test]
    fn deterministic_case_builder_covers_in_place_min_position() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for guest_mode in [GuestMode::X86_64, GuestMode::X86] {
                    let case = stable_deterministic_case_for_code(
                        guest_mode,
                        false,
                        X86Features::all_known(),
                        Code::Phminposuw_xmm_xmmm128,
                    )
                    .unwrap_or_else(|| {
                        panic!(
                            "missing deterministic in-place min-position case for {guest_mode:?}"
                        )
                    });
                    assert_eq!(case.kind, CaseKind::FocusedSequence);
                    assert_eq!(case.instructions.len(), 1);
                    assert_eq!(case.instructions[0].code(), Code::Phminposuw_xmm_xmmm128);
                    assert_eq!(case.instructions[0].op0_register(), Register::XMM0);
                    assert_eq!(case.instructions[0].op1_register(), Register::XMM0);
                    assert_eq!(
                        case.request.xmm[0],
                        [
                            0x05, 0x00, 0x04, 0x00, 0x03, 0x00, 0x07, 0x00, 0x08, 0x00, 0x09, 0x00,
                            0x01, 0x00, 0x02, 0x00,
                        ]
                    );
                }
            })
            .expect("spawn in-place min-position deterministic test")
            .join()
            .expect("join in-place min-position deterministic test");
    }

    #[test]
    fn deterministic_generation_reports_legacy_simd_dirty_copy_codes_as_coverable() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for guest_mode in [GuestMode::X86_64, GuestMode::X86] {
                    for &code in TARGETED_LEGACY_SIMD_DIRTY_COPY_CODES {
                        assert!(
                            can_generate_deterministic_case(
                                guest_mode,
                                true,
                                X86Features::all_known(),
                                code,
                            ),
                            "expected deterministic coverage for {guest_mode:?} {code:?}"
                        );
                    }
                }
            })
            .expect("spawn legacy simd dirty-copy coverage test")
            .join()
            .expect("join legacy simd dirty-copy coverage test");
    }

    #[test]
    fn x87_only_focused_sequences_cover_internal_and_control_ops() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for (guest_mode, seed) in [
                    (GuestMode::X86_64, 0x87f0_6400),
                    (GuestMode::X86, 0x87f0_3200),
                ] {
                    let mut rng = StdRng::seed_from_u64(seed);
                    let options = GenerateOptions {
                        guest_mode,
                        allow_memory: true,
                        allow_faults: false,
                        x87_only: true,
                        min_insts: 3,
                        max_insts: 10,
                    };

                    let mut saw_internal = false;
                    let mut saw_control = false;
                    let mut saw_memory = false;
                    let mut saw_multi = false;

                    for _ in 0..256 {
                        let case = build_x87_focused_sequence_case(
                            &mut rng,
                            options,
                            X86Features::all_known(),
                            6,
                        )
                        .unwrap_or_else(|| {
                            panic!("missing x87 focused sequence case for {guest_mode:?}")
                        });
                        saw_multi |= case.instructions.len() >= 3;
                        saw_memory |= case
                            .instructions
                            .iter()
                            .any(|inst| inst.memory_base() != Register::None);
                        saw_internal |= case
                            .instructions
                            .iter()
                            .any(|inst| TARGETED_X87_INTERNAL_CODES.contains(&inst.code()));
                        saw_control |= case
                            .instructions
                            .iter()
                            .any(|inst| TARGETED_X87_CONTROL_CODES.contains(&inst.code()));
                        if saw_internal && saw_control && saw_memory && saw_multi {
                            break;
                        }
                    }

                    assert!(
                        saw_multi,
                        "expected multi-instruction x87 focused sequences"
                    );
                    assert!(
                        saw_memory,
                        "expected x87 focused sequences to include memory ops"
                    );
                    assert!(
                        saw_internal,
                        "expected x87 focused sequences to include internal ops"
                    );
                    assert!(
                        saw_control,
                        "expected x87 focused sequences to include control ops"
                    );
                }
            })
            .expect("spawn x87 focused sequence coverage test")
            .join()
            .expect("x87 focused sequence coverage test completed");
    }

    #[test]
    fn finalize_case_redecodes_final_bytes_instead_of_trusting_builder_codes() {
        let mut request = TestRequest {
            guest_mode: GuestMode::X86_64,
            ..TestRequest::default()
        };
        let bogus = vec![Instruction::with(Code::Fnop)];
        let encoded = [0xDB, 0xE4];

        let case =
            finalize_case_from_request(&mut request, bogus, &encoded, CaseKind::CoverageGuided)
                .expect("finalized case");

        assert_eq!(case.instructions.len(), 1);
        assert_eq!(case.instructions[0].code(), Code::Fnsetpm);
        assert_eq!(case.request.code_len, encoded.len() as u16);
        assert_eq!(
            &case.request.code_bytes[..encoded.len()],
            &encoded,
            "request bytes must remain the encoded source of truth"
        );
    }

    #[test]
    fn multi_instruction_generation_path_surfaces_focused_sequences() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut saw_focused = false;
                for seed in 0..2048u64 {
                    let mut rng = StdRng::seed_from_u64(0xf0c0_1234 ^ seed);
                    let case = generate_case(
                        &mut rng,
                        GenerateOptions {
                            guest_mode: GuestMode::X86_64,
                            allow_memory: true,
                            allow_faults: true,
                            x87_only: false,
                            min_insts: 3,
                            max_insts: 10,
                        },
                        X86Features::all_known(),
                    )
                    .expect("program case");
                    if case.kind == CaseKind::FocusedSequence {
                        saw_focused = true;
                        assert!(
                            case.instructions.len() >= 3,
                            "focused sequence from main generator should remain multi-instruction"
                        );
                        break;
                    }
                }

                assert!(
                    saw_focused,
                    "expected main multi-instruction generator to surface focused sequences"
                );
            })
            .expect("spawn focused-sequence integration test")
            .join()
            .expect("focused-sequence integration test completed");
    }

    #[test]
    fn xlat_single_case_seeds_table_base_in_both_modes() {
        for (guest_mode, seed) in [
            (GuestMode::X86_64, 0x4a1a_0001),
            (GuestMode::X86, 0x4a1a_0002),
        ] {
            let mut rng = StdRng::seed_from_u64(seed);
            let inst = targeted_setup_hotspot_instruction(guest_mode, Code::Xlat_m8)
                .expect("xlat hotspot instruction");
            let case = build_single_case_from_inst(&mut rng, guest_mode, inst, true)
                .expect("xlat single case");
            assert_eq!(
                case.request.gpr[3],
                guest_mem_base(guest_mode),
                "expected XLAT to seed table base in {guest_mode:?}"
            );
        }
    }

    #[test]
    fn deterministic_case_builder_covers_x86_memory_and_bmi_hit_audit_gaps() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0x93c1_22af);

                for code in [
                    Code::Mov_AL_moffs8,
                    Code::Mov_AX_moffs16,
                    Code::Mov_EAX_moffs32,
                    Code::Mov_moffs8_AL,
                    Code::Mov_moffs16_AX,
                    Code::Mov_moffs32_EAX,
                    Code::Xlat_m8,
                    Code::Stmxcsr_m32,
                    Code::Movnti_m32_r32,
                    Code::Movbe_r16_m16,
                    Code::Movbe_r32_m32,
                    Code::Movbe_m32_r32,
                    Code::Shrd_rm16_r16_CL,
                    Code::VEX_Andn_r32_r32_rm32,
                    Code::VEX_Bzhi_r32_rm32_r32,
                    Code::VEX_Bextr_r32_rm32_r32,
                    Code::VEX_Shlx_r32_rm32_r32,
                    Code::VEX_Sarx_r32_rm32_r32,
                    Code::VEX_Shrx_r32_rm32_r32,
                    Code::VEX_Rorx_r32_rm32_imm8,
                ] {
                    let case = deterministic_case_for_code(
                        &mut rng,
                        GuestMode::X86,
                        true,
                        X86Features::all_known(),
                        code,
                    )
                    .unwrap_or_else(|| panic!("missing x86 deterministic case for {code:?}"));
                    assert!(
                        case.instructions.iter().any(|inst| inst.code() == code),
                        "x86 deterministic case for {code:?} did not preserve the requested opcode"
                    );
                }
            })
            .expect("spawn x86 deterministic-case worker")
            .join()
            .expect("x86 deterministic-case worker completed");
    }

    #[test]
    fn build_single_case_x64_can_emit_targeted_coverage_hotspots() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut saw_xlat = false;
                let mut saw_fldcw = false;
                let mut saw_stmxcsr = false;

                for seed in 0..512u64 {
                    let mut rng = StdRng::seed_from_u64(0x8f31_0000 + seed);
                    let case = build_single_case_x64(&mut rng, true, X86Features::all_known())
                        .expect("x64 single case");
                    assert!(
                        case.instructions
                            .iter()
                            .all(|inst| !is_host_environment_observable_code(inst.code())),
                        "x64 single-case generator must not emit host-dependent opcodes"
                    );
                    for inst in &case.instructions {
                        match inst.code() {
                            Code::Xlat_m8 => saw_xlat = true,
                            Code::Fldcw_m2byte => saw_fldcw = true,
                            Code::Stmxcsr_m32 => saw_stmxcsr = true,
                            _ => {}
                        }
                    }
                    if saw_xlat && saw_fldcw && saw_stmxcsr {
                        break;
                    }
                }

                assert!(saw_xlat, "expected x64 single-case generator to hit XLAT");
                assert!(saw_fldcw, "expected x64 single-case generator to hit FLDCW");
                assert!(
                    saw_stmxcsr,
                    "expected x64 single-case generator to hit STMXCSR"
                );
            })
            .expect("spawn x64 single-case hotspot worker")
            .join()
            .expect("x64 single-case hotspot worker completed");
    }

    #[test]
    fn coverage_generators_exclude_host_environment_observable_codes() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let features = X86Features::all_known();
                for code in [
                    Code::Xgetbv,
                    Code::Rdpkru,
                    Code::Wrpkru,
                    Code::Xabort_imm8,
                    Code::Xbegin_rel16,
                    Code::Xbegin_rel32,
                    Code::Xend,
                    Code::Xtest,
                    Code::Rdpid_r32,
                    Code::Rdpid_r64,
                    Code::Sgdt_m1664,
                    Code::Sidt_m1664,
                    Code::Sldt_r64m16,
                    Code::Str_r64m16,
                ] {
                    assert!(
                        !covered_codes(features).contains(&code),
                        "coverage target set must not include host-dependent {code:?}"
                    );
                    assert!(
                        !template_codes(features).contains(&code),
                        "template code set must not include host-dependent {code:?}"
                    );
                    assert!(
                        !can_generate_deterministic_case(GuestMode::X86_64, true, features, code),
                        "deterministic coverage probes must not treat {code:?} as coverable"
                    );
                }

                let mut coverage_rng = StdRng::seed_from_u64(0x7867_6574_6276);
                let options = GenerateOptions {
                    guest_mode: GuestMode::X86_64,
                    allow_memory: true,
                    allow_faults: true,
                    x87_only: false,
                    min_insts: 1,
                    max_insts: 4,
                };
                for code in [
                    Code::Xgetbv,
                    Code::Rdpkru,
                    Code::Wrpkru,
                    Code::Xend,
                    Code::Xtest,
                    Code::Rdpid_r32,
                    Code::Rdpid_r64,
                    Code::Sgdt_m1664,
                    Code::Sidt_m1664,
                    Code::Sldt_r64m16,
                    Code::Str_r64m16,
                ] {
                    assert!(
                        coverage_guided_case_for_code(&mut coverage_rng, options, features, code)
                            .is_none(),
                        "coverage-guided generator must not emit host-dependent {code:?}"
                    );
                }

                let mut rng = StdRng::seed_from_u64(0x7867_6574_6276);
                let cases = deterministic_single_cases_for_codes(
                    &mut rng,
                    GuestMode::X86_64,
                    true,
                    features,
                    [
                        Code::Xgetbv,
                        Code::Rdpkru,
                        Code::Wrpkru,
                        Code::Xend,
                        Code::Xtest,
                        Code::Rdpid_r32,
                        Code::Rdpid_r64,
                        Code::Xlat_m8,
                    ],
                );
                assert!(
                    cases.iter().all(|case| {
                        case.instructions
                            .iter()
                            .all(|inst| !is_host_environment_observable_code(inst.code()))
                    }),
                    "deterministic coverage cases must not include host-dependent opcodes"
                );
                assert!(
                    cases.iter().any(|case| {
                        case.instructions
                            .iter()
                            .any(|inst| inst.code() == Code::Xlat_m8)
                    }),
                    "deterministic coverage filtering should keep ordinary requested opcodes"
                );
            })
            .expect("spawn host-observable coverage exclusion worker")
            .join()
            .expect("host-observable coverage exclusion worker completed");
    }

    #[test]
    fn deterministic_mmx_register_cases_seed_physical_slots() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let case = stable_deterministic_case_for_code(
                    GuestMode::X86_64,
                    true,
                    X86Features::all_known(),
                    Code::Cvtpi2ps_xmm_mmm64,
                )
                .expect("CVTPI2PS deterministic case");

                assert_eq!(
                    case.request.fp_register_format,
                    crate::state::FpRegisterFormat::Mmx
                );
                assert_eq!(case.request.x87_tag_abridged, 0xff);
                assert_eq!(case.request.x87_stack[0], 0x1020_3040_5060_7080);
                assert_eq!(case.request.x87_stack[1], 0x0131_2151_4171_6191);
            })
            .expect("spawn MMX corpus test worker")
            .join()
            .expect("MMX corpus test worker completed");
    }

    #[test]
    fn deterministic_string_cases_seed_implicit_addresses() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut case = stable_deterministic_case_for_code(
                    GuestMode::X86_64,
                    true,
                    X86Features::all_known(),
                    Code::Lodsb_AL_m8,
                )
                .expect("LODSB deterministic case");

                poison_narrow_register_upper_bits(&mut case);
                assert_eq!(case.request.gpr[6], case.request.mem_base + 0x100);
            })
            .expect("spawn deterministic string case test")
            .join()
            .expect("deterministic string case test completed");
    }

    #[test]
    fn deterministic_case_builder_covers_sse_crypto_and_avx_singles_in_both_modes() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for (guest_mode, seed) in [
                    (GuestMode::X86_64, 0x51ee_d064),
                    (GuestMode::X86, 0x51ee_d032),
                ] {
                    let mut rng = StdRng::seed_from_u64(seed);

                    for &code in LEGACY_SSE_BINARY_SINGLE_CODES
                        .iter()
                        .chain(LEGACY_SSE_COMPARE_SINGLE_CODES.iter())
                        .chain(AVX_COMPARE_XMM_SINGLE_CODES.iter())
                        .chain(AVX_COMPARE_YMM_SINGLE_CODES.iter())
                        .chain(AESNI_SINGLE_CODES.iter())
                        .chain(AESNI_IMM8_SINGLE_CODES.iter())
                        .chain(SHA_BINARY_SINGLE_CODES.iter())
                        .chain(SHA_IMM8_SINGLE_CODES.iter())
                        .chain(PCLMUL_SINGLE_CODES.iter())
                        .chain(AVX256_UNARY_SINGLE_CODES.iter())
                        .chain(AVX256_BINARY_SINGLE_CODES.iter())
                        .chain(AVX_XMM_TEST_SINGLE_CODES.iter())
                        .chain(AVX_YMM_TEST_SINGLE_CODES.iter())
                        .chain(AVX_BLENDV_XMM_SINGLE_CODES.iter())
                        .chain(AVX_BLENDV_YMM_SINGLE_CODES.iter())
                        .chain(AVX_INT_XMM_BINARY_SINGLE_CODES.iter())
                        .chain(AVX_INT_XMM_UNARY_SINGLE_CODES.iter())
                        .chain(AVX_INT_XMM_PMOV_SINGLE_CODES.iter())
                        .chain(AVX_INT_XMM_REG_IMM8_SINGLE_CODES.iter())
                        .chain(AVX_INT_INSERT_EXTRACT_SINGLE_CODES.iter())
                        .chain(AVX_INT_R32_FROM_XMM_SINGLE_CODES.iter())
                        .chain(AVX_INT_R64_FROM_XMM_SINGLE_CODES.iter())
                        .chain(AVX_INT_XMM_IMM8_SINGLE_CODES.iter())
                        .chain(AVX_INT_YMM_BINARY_SINGLE_CODES.iter())
                        .chain(AVX_INT_YMM_UNARY_SINGLE_CODES.iter())
                        .chain(AVX_INT_YMM_PMOV_SINGLE_CODES.iter())
                        .chain(AVX_INT_YMM_XMM_BINARY_SINGLE_CODES.iter())
                        .chain(AVX_INT_YMM_REG_IMM8_SINGLE_CODES.iter())
                        .chain(AVX_INT_R32_FROM_YMM_SINGLE_CODES.iter())
                        .chain(AVX_INT_R64_FROM_YMM_SINGLE_CODES.iter())
                        .chain(AVX_XMM_FROM_YMM_UNARY_SINGLE_CODES.iter())
                        .chain(AVX_INT_YMM_IMM8_SINGLE_CODES.iter())
                        .chain(AVX256_IMM8_SINGLE_CODES.iter())
                        .chain(AVX256_BLEND_SINGLE_CODES.iter())
                        .chain(AVX_MOVE_SINGLE_CODES.iter())
                        .chain(AVX_MXCSR_SINGLE_CODES.iter())
                    {
                        if !code_is_available_in_guest_mode(code, guest_mode) {
                            continue;
                        }
                        let case = deterministic_case_for_code(
                            &mut rng,
                            guest_mode,
                            true,
                            X86Features::all_known(),
                            code,
                        )
                        .unwrap_or_else(|| {
                            panic!("missing deterministic SIMD case for {guest_mode:?} {code:?}")
                        });
                        let inst = case
                            .instructions
                            .iter()
                            .find(|inst| inst.code() == code)
                            .unwrap_or_else(|| {
                                panic!(
                                    "missing requested opcode in deterministic SIMD case for {guest_mode:?} {code:?}"
                                )
                            });
                        assert!(
                            case.instructions.iter().any(|inst| inst.code() == code),
                            "deterministic SIMD case for {guest_mode:?} {code:?} lost the requested opcode"
                        );
                        if is_crypto_single_code(code) {
                            assert!(
                                is_crypto_memory_form(inst),
                                "expected deterministic crypto case to prefer memory-source form for {guest_mode:?} {code:?}"
                            );
                        }
                        if matches!(
                            code,
                            Code::Sha1rnds4_xmm_xmmm128_imm8 | Code::Pclmulqdq_xmm_xmmm128_imm8
                        ) {
                            assert!(
                                is_noncanonical_crypto_imm(inst),
                                "expected deterministic crypto case to prefer noncanonical imm for {guest_mode:?} {code:?}, got {:#x}",
                                inst.immediate8()
                            );
                        }
                    }
                }
            })
            .expect("spawn sse-crypto deterministic-case worker")
            .join()
            .expect("sse-crypto deterministic-case worker completed");
    }

    #[test]
    fn feature_gated_codes_report_required_features() {
        assert_eq!(
            required_features_for_sampled_code(Code::Adcx_r32_rm32),
            X86Features::ADX
        );
        assert_eq!(
            required_features_for_sampled_code(Code::Clwb_m8),
            X86Features::CLWB
        );
        assert_eq!(
            required_features_for_sampled_code(Code::Clflushopt_m8),
            X86Features::CLFLUSHOPT
        );
        assert_eq!(
            required_features_for_sampled_code(Code::Prefetchw_m8),
            X86Features::PREFETCHW
        );
        assert_eq!(
            required_features_for_sampled_code(Code::Prefetchwt1_m8),
            X86Features::PREFETCHWT1
        );
        assert_eq!(
            required_features_for_sampled_code(Code::Endbr64),
            X86Features::CET_IBT
        );
        assert_eq!(
            required_features_for_sampled_code(Code::Lzcnt_r32_rm32),
            X86Features::LZCNT
        );
        assert_eq!(
            required_features_for_sampled_code(Code::Tzcnt_r32_rm32),
            X86Features::BMI1
        );
        assert_eq!(
            required_features_for_sampled_code(Code::VEX_Mulx_r64_r64_rm64),
            X86Features::BMI2
        );
        assert_eq!(
            required_features_for_sampled_code(Code::Umonitor_r32),
            X86Features::WAITPKG
        );
        assert_eq!(
            required_features_for_sampled_code(Code::Umwait_r32),
            X86Features::WAITPKG
        );
        assert_eq!(
            required_features_for_sampled_code(Code::Tpause_r64),
            X86Features::WAITPKG
        );
        assert_eq!(
            required_features_for_sampled_code(Code::D3NOW_Pfadd_mm_mmm64),
            X86Features::THREE_DNOW
        );
        for &code in AESNI_SINGLE_CODES
            .iter()
            .chain(AESNI_IMM8_SINGLE_CODES.iter())
        {
            assert_eq!(
                required_features_for_sampled_code(code),
                X86Features::AES,
                "unexpected feature gate for {code:?}"
            );
        }
        for &code in SHA_BINARY_SINGLE_CODES
            .iter()
            .chain(SHA_IMM8_SINGLE_CODES.iter())
        {
            assert_eq!(
                required_features_for_sampled_code(code),
                X86Features::SHA,
                "unexpected feature gate for {code:?}"
            );
        }
        for &code in PCLMUL_SINGLE_CODES {
            assert_eq!(
                required_features_for_sampled_code(code),
                X86Features::PCLMULQDQ,
                "unexpected feature gate for {code:?}"
            );
        }
        for &code in &[
            Code::VEX_Vfmaddsub213ps_ymm_ymm_ymmm256,
            Code::VEX_Vfmsub213pd_ymm_ymm_ymmm256,
            Code::VEX_Vfmadd231ss_xmm_xmm_xmmm32,
        ] {
            assert_eq!(
                required_features_for_sampled_code(code),
                X86Features::AVX | X86Features::FMA3,
                "unexpected feature gate for {code:?}"
            );
        }
        for &code in AVX256_UNARY_SINGLE_CODES
            .iter()
            .chain(AVX_COMPARE_XMM_SINGLE_CODES.iter())
            .chain(AVX_COMPARE_YMM_SINGLE_CODES.iter())
            .chain(AVX256_BINARY_SINGLE_CODES.iter())
            .chain(AVX_XMM_TEST_SINGLE_CODES.iter())
            .chain(AVX_YMM_TEST_SINGLE_CODES.iter())
            .chain(AVX_BLENDV_XMM_SINGLE_CODES.iter())
            .chain(AVX_BLENDV_YMM_SINGLE_CODES.iter())
            .chain(AVX_INT_XMM_BINARY_SINGLE_CODES.iter())
            .chain(AVX_INT_XMM_UNARY_SINGLE_CODES.iter())
            .chain(AVX_INT_XMM_PMOV_SINGLE_CODES.iter())
            .chain(AVX_INT_XMM_REG_IMM8_SINGLE_CODES.iter())
            .chain(AVX_INT_INSERT_EXTRACT_SINGLE_CODES.iter())
            .chain(AVX_INT_R32_FROM_XMM_SINGLE_CODES.iter())
            .chain(AVX_INT_R64_FROM_XMM_SINGLE_CODES.iter())
            .chain(AVX_INT_XMM_IMM8_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_BINARY_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_UNARY_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_PMOV_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_XMM_BINARY_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_REG_IMM8_SINGLE_CODES.iter())
            .chain(AVX_INT_R32_FROM_YMM_SINGLE_CODES.iter())
            .chain(AVX_INT_R64_FROM_YMM_SINGLE_CODES.iter())
            .chain(AVX_XMM_FROM_YMM_UNARY_SINGLE_CODES.iter())
            .chain(AVX_INT_YMM_IMM8_SINGLE_CODES.iter())
            .chain(AVX256_IMM8_SINGLE_CODES.iter())
            .chain(AVX256_BLEND_SINGLE_CODES.iter())
            .chain(AVX_MOVE_SINGLE_CODES.iter())
            .chain(AVX_MXCSR_SINGLE_CODES.iter())
        {
            assert_eq!(
                required_features_for_sampled_code(code),
                X86Features::AVX,
                "unexpected feature gate for {code:?}"
            );
        }
    }

    #[test]
    fn deterministic_case_builder_covers_previous_hit_audit_gaps() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0x4d13_7a55);

                for code in [
                    Code::Je_rel8_64,
                    Code::Loopne_rel8_64_RCX,
                    Code::Call_rm64,
                    Code::Ud2,
                    Code::Shrd_rm16_r16_CL,
                    Code::Movsw_m16_m16,
                    Code::Movsd_m32_m32,
                ] {
                    let case = deterministic_case_for_code(
                        &mut rng,
                        GuestMode::X86_64,
                        true,
                        X86Features::all_known(),
                        code,
                    )
                    .unwrap_or_else(|| panic!("missing deterministic case for {code:?}"));
                    assert!(
                        case.instructions.iter().any(|inst| inst.code() == code),
                        "deterministic case for {code:?} did not preserve the requested opcode"
                    );
                }
            })
            .expect("spawn deterministic-case worker")
            .join()
            .expect("deterministic-case worker completed");
    }

    #[test]
    fn coverage_guided_control_flow_cases_preserve_requested_near_branch_widths() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0x2d91_6f44);
                let options = GenerateOptions {
                    guest_mode: GuestMode::X86_64,
                    allow_memory: true,
                    allow_faults: true,
                    x87_only: false,
                    min_insts: 3,
                    max_insts: 10,
                };

                for code in [Code::Je_rel32_64, Code::Jmp_rel32_64, Code::Call_rel32_64] {
                    let case = coverage_guided_case_for_code(
                        &mut rng,
                        options,
                        X86Features::all_known(),
                        code,
                    )
                    .unwrap_or_else(|| panic!("missing coverage-guided case for {code:?}"));
                    assert!(
                        requested_code_matches_program(code, &case.instructions),
                        "coverage-guided control-flow case for {code:?} lost the requested opcode"
                    );
                }
            })
            .expect("spawn coverage-guided control-flow worker")
            .join()
            .expect("coverage-guided control-flow worker completed");
    }

    #[test]
    fn deterministic_case_builder_covers_x87_control_singles_in_both_modes() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                for (guest_mode, seed) in [
                    (GuestMode::X86_64, 0x87_640001),
                    (GuestMode::X86, 0x87_320001),
                ] {
                    let mut rng = StdRng::seed_from_u64(seed);

                    for code in [
                        Code::Fldcw_m2byte,
                        Code::Fnstcw_m2byte,
                        Code::Fstcw_m2byte,
                        Code::Fnstsw_m2byte,
                        Code::Fstsw_m2byte,
                        Code::Fnstsw_AX,
                        Code::Fstsw_AX,
                        Code::Fnclex,
                        Code::Fclex,
                        Code::Fninit,
                        Code::Finit,
                        Code::Fnop,
                    ] {
                        let case = deterministic_case_for_code(
                            &mut rng,
                            guest_mode,
                            true,
                            X86Features::all_known(),
                            code,
                        )
                        .unwrap_or_else(|| {
                            panic!("missing deterministic x87 control case for {guest_mode:?} {code:?}")
                        });
                        assert!(
                            requested_code_matches_program(code, &case.instructions),
                            "deterministic x87 control case for {guest_mode:?} {code:?} lost the requested opcode"
                        );
                    }
                }
            })
            .expect("spawn x87 deterministic-case worker")
            .join()
            .expect("x87 deterministic-case worker completed");
    }

    #[test]
    fn deterministic_wrfsbase_inputs_are_canonicalized_for_reference_stability() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0xf5b4_5e00);

                for code in [Code::Wrfsbase_r64, Code::Wrgsbase_r64] {
                    let case = deterministic_case_for_code(
                        &mut rng,
                        GuestMode::X86_64,
                        false,
                        X86Features::all_known(),
                        code,
                    )
                    .unwrap_or_else(|| panic!("missing deterministic FSGSBASE case for {code:?}"));
                    let inst = case
                        .instructions
                        .iter()
                        .find(|inst| inst.code() == code)
                        .unwrap_or_else(|| {
                            panic!("missing requested FSGSBASE opcode for {code:?}")
                        });
                    let index = request_gpr_index(inst.op0_register())
                        .unwrap_or_else(|| panic!("missing GPR index for {code:?}"));
                    assert_eq!(
                        case.request.gpr[index] >> 47,
                        0,
                        "expected canonical FSGSBASE source for {code:?}, got {:#018x}",
                        case.request.gpr[index]
                    );
                }
            })
            .expect("spawn FSGSBASE deterministic-case worker")
            .join()
            .expect("FSGSBASE deterministic-case worker completed");
    }

    #[test]
    fn deterministic_narrow_register_cases_poison_unused_upper_bits() {
        std::thread::Builder::new()
            .stack_size(GENERATOR_TEST_STACK_SIZE)
            .spawn(|| {
                let mut rng = StdRng::seed_from_u64(0xb5f0_0016);
                let cases = deterministic_single_cases_for_codes(
                    &mut rng,
                    GuestMode::X86_64,
                    false,
                    X86Features::all_known(),
                    [Code::Bsr_r16_rm16],
                );
                let case = cases
                    .first()
                    .unwrap_or_else(|| panic!("missing deterministic BSR r16 case"));
                let inst = case
                    .instructions
                    .iter()
                    .find(|inst| inst.code() == Code::Bsr_r16_rm16)
                    .unwrap_or_else(|| panic!("missing requested BSR r16 instruction"));
                let source = request_gpr_index(inst.op1_register().full_register())
                    .unwrap_or_else(|| panic!("missing BSR source register"));

                assert_eq!(
                    case.request.gpr[source] & 0xffff_ffff_ffff_0000,
                    0xffff_ffff_ffff_0000
                );
            })
            .expect("spawn narrow-register coverage worker")
            .join()
            .expect("narrow-register coverage worker completed");
    }
}
