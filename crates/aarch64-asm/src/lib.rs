#![no_std]
#![deny(unsafe_code)]

extern crate alloc;
extern crate self as aarch64_asm;

pub use aarch64_asm_macro::jit;

pub mod encode;
pub mod imm;
mod reloc;
mod writer;

pub use encode as enc;
pub use reloc::{BranchRelocKind, patch_relocation};
pub use writer::{AssembleError, CodeWriter, mov_imm_word_count};

pub mod __private {
    pub use crate::encode as enc;
    pub use crate::imm::{
        encode_add_sub_imm, encode_fp_imm, encode_logical_imm_32, encode_logical_imm_64,
        encode_signed_immediate, encode_unsigned_offset, encode_wide_imm_32, encode_wide_imm_64,
    };
    pub use crate::writer::{AssembleError, CodeWriter};
}

#[cfg(test)]
mod macro_tests {
    use super::{AssembleError, CodeWriter, jit};

    #[test]
    fn jit_resolves_mixed_forward_and_backward_references() {
        let mut words = [0; 10];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; begin:
            ; b >end
            ; bl >end
            ; b.eq >end
            ; cbz X(3), >end
            ; cbnz W(4), <begin
            ; tbz X(5), #37, >end
            ; tbnz W(6), #7, <begin
            ; ldr X(7), <begin
            ; end:
            ; nop
        )
        .unwrap();
        jit!(writer
            ; b >end
            ; end:
        )
        .unwrap();
        assert_eq!(
            words,
            [
                crate::enc::b(8),
                crate::enc::bl(7),
                crate::enc::b_cond(0, 6),
                crate::enc::cbz(1, 3, 5),
                crate::enc::cbnz(0, 4, -4),
                crate::enc::tbz(1, 5, 5, 3),
                crate::enc::tbnz(0, 7, 6, -6),
                crate::enc::ldr_literal(1, 7, -7),
                crate::enc::nop(),
                crate::enc::b(1),
            ]
        );
    }

    #[test]
    fn jit_scales_gpr_unsigned_offsets() {
        let mut words = [0u32; 2];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; ldr X(1), [X(0), #16_i64]
            ; stp X(1), X(2), [X(0), #16_i64]
        )
        .unwrap();
        assert_eq!(words[0], 0xF940_0801);
        assert_eq!(words[1], 0xA901_0801);
    }

    #[test]
    fn jit_rejects_invalid_register_offset_shift() {
        let mut words = [0u32; 2];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; ldr W(1), [X(0), X(2), lsl #2]
            ; ldr X(1), [X(0), X(2), lsl #3]
        )
        .unwrap();

        let mut bad_words = [0u32; 1];
        let mut bad_writer = CodeWriter::new(&mut bad_words);
        let err = jit!(bad_writer
            ; ldr W(1), [X(0), X(2), lsl #1]
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                super::AssembleError::InvalidLoadStoreRegisterOffsetShift {
                    mnemonic: "ldr",
                    shift: 1,
                    expected: 2
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn jit_rejects_unencodable_unsigned_offsets() {
        for offset in [-2_i64, 1, 8192] {
            let mut words = [0u32; 1];
            let mut writer = CodeWriter::new(&mut words);
            let error = jit!(writer; strh W(1), [X(2), #offset]).unwrap_err();
            assert!(matches!(
                error,
                AssembleError::InvalidImmediate {
                    mnemonic: "strh",
                    ..
                }
            ));
        }
    }

    #[test]
    fn jit_rejects_unencodable_unscaled_offsets() {
        let mut words = [0u32; 1];
        let mut writer = CodeWriter::new(&mut words);
        let error = jit!(writer; sturh W(1), [X(2), #313_i64]).unwrap_err();
        assert!(matches!(
            error,
            AssembleError::InvalidImmediate {
                mnemonic: "sturh",
                value: 313
            }
        ));
    }

    #[test]
    fn jit_supports_extended_register_offsets() {
        let mut words = [0u32; 2];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; ldr X(1), [X(0), X(2), sxtx]
            ; str X(3), [X(4), X(5), sxtx]
        )
        .unwrap();
        assert_eq!(words[0], crate::enc::ldr_reg(1, 1, 0, 2, 7, 0));
        assert_eq!(words[1], crate::enc::str_reg(1, 3, 4, 5, 7, 0));
    }

    #[test]
    fn jit_supports_post_index_scalar_memory() {
        let mut words = [0u32; 8];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; ldrb W(1), [X(2)], #1_i64
            ; strb W(3), [X(4)], #-1_i64
            ; ldrh W(5), [X(6)], #2_i64
            ; strh W(7), [X(8)], #-2_i64
            ; ldr W(9), [X(10)], #4_i64
            ; str W(11), [X(12)], #-4_i64
            ; ldr X(13), [X(14)], #8_i64
            ; str X(15), [X(16)], #-8_i64
        )
        .unwrap();
        assert_eq!(words[0], crate::enc::ldrb_post(1, 2, 1));
        assert_eq!(words[1], crate::enc::strb_post(3, 4, -1));
        assert_eq!(words[2], crate::enc::ldrh_post(5, 6, 2));
        assert_eq!(words[3], crate::enc::strh_post(7, 8, -2));
        assert_eq!(words[4], crate::enc::ldr_post(0, 9, 10, 4));
        assert_eq!(words[5], crate::enc::str_post(0, 11, 12, -4));
        assert_eq!(words[6], crate::enc::ldr_post(1, 13, 14, 8));
        assert_eq!(words[7], crate::enc::str_post(1, 15, 16, -8));
    }

    #[test]
    fn jit_supports_pre_index_halfword_store() {
        let mut words = [0u32; 1];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer; strh W(1), [X(2), #-2_i64]!).unwrap();
        assert_eq!(words[0], crate::enc::strh_pre(1, 2, -2));
    }

    #[test]
    fn jit_accepts_a_writer_expression() {
        let mut words = [0u32; 1];
        let mut output = CodeWriter::new(&mut words);
        jit!(&mut output; mov X(1), X(2)).unwrap();
        assert_eq!(words[0], crate::enc::orr_shifted(1, 1, 31, 2, 0, 0));
    }

    #[test]
    fn jit_encodes_signed_loads() {
        let mut words = [0u32; 15];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; ldrsb W(1), [X(2)]
            ; ldrsb X(1), [X(2)]
            ; ldrsh W(1), [X(2)]
            ; ldrsh X(1), [X(2)]
            ; ldrsw X(1), [X(2)]
            ; ldursb W(1), [X(2), #-1_i64]
            ; ldursb X(1), [X(2), #-1_i64]
            ; ldursh W(1), [X(2), #-1_i64]
            ; ldursh X(1), [X(2), #-1_i64]
            ; ldursw X(1), [X(2), #-1_i64]
            ; ldrsb W(1), [X(2), X(3)]
            ; ldrsb X(1), [X(2), X(3)]
            ; ldrsh W(1), [X(2), X(3), lsl #1]
            ; ldrsh X(1), [X(2), X(3), lsl #1]
            ; ldrsw X(1), [X(2), X(3), lsl #2]
        )
        .unwrap();
        assert_eq!(words[0], 0x39C0_0041);
        assert_eq!(words[1], 0x3980_0041);
        assert_eq!(words[2], 0x79C0_0041);
        assert_eq!(words[3], 0x7980_0041);
        assert_eq!(words[4], 0xB980_0041);
        assert_eq!(words[5], 0x38DF_F041);
        assert_eq!(words[6], 0x389F_F041);
        assert_eq!(words[7], 0x78DF_F041);
        assert_eq!(words[8], 0x789F_F041);
        assert_eq!(words[9], 0xB89F_F041);
        assert_eq!(words[10], 0x38E3_6841);
        assert_eq!(words[11], 0x38A3_6841);
        assert_eq!(words[12], 0x78E3_7841);
        assert_eq!(words[13], 0x78A3_7841);
        assert_eq!(words[14], 0xB8A3_7841);
    }

    #[test]
    fn jit_encodes_cmp_extended_alias() {
        let mut words = [0u32; 1];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; cmp W(1), W(2), uxth
        )
        .unwrap();
        assert_eq!(words[0], crate::enc::subs_ext(0, 31, 1, 2, 1, 0));
    }

    #[test]
    fn jit_encodes_both_crc_polynomials() {
        let mut words = [0u32; 8];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; crc32b W(0), W(1), W(2)
            ; crc32h W(0), W(1), W(2)
            ; crc32w W(0), W(1), W(2)
            ; crc32x W(0), W(1), X(2)
            ; crc32cb W(0), W(1), W(2)
            ; crc32ch W(0), W(1), W(2)
            ; crc32cw W(0), W(1), W(2)
            ; crc32cx W(0), W(1), X(2)
        )
        .unwrap();
        assert_eq!(
            words,
            [
                crate::enc::crc32b(0, 1, 2),
                crate::enc::crc32h(0, 1, 2),
                crate::enc::crc32w(0, 1, 2),
                crate::enc::crc32x(0, 1, 2),
                crate::enc::crc32cb(0, 1, 2),
                crate::enc::crc32ch(0, 1, 2),
                crate::enc::crc32cw(0, 1, 2),
                crate::enc::crc32cx(0, 1, 2),
            ]
        );
    }

    #[test]
    fn jit_encodes_eon_shifted() {
        let mut words = [0u32; 1];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; eon W(1), W(1), W(1), lsr #1
        )
        .unwrap();
        assert_eq!(words[0], crate::enc::eon_shifted(0, 1, 1, 1, 1, 1));
    }

    #[test]
    fn jit_scales_simd_offsets() {
        let mut words = [0u32; 7];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; stp Q(8), Q(9), [sp, #-32_i64]!
            ; ldr Q(8), [sp, #32_i64]
            ; ldr S(8), [sp, #12_i64]
            ; ldur S(9), [sp, #-4_i64]
            ; ldr D(10), [sp, #24_i64]
            ; ldur D(11), [sp, #-8_i64]
            ; prfm #0_i64, [X(0), #16_i64]
        )
        .unwrap();
        assert_eq!(words[0], 0xADBF_27E8);
        assert_eq!(words[1], 0x3DC0_0BE8);
        assert_eq!(words[2], crate::enc::ldr_simd_uoff(2, 0, 8, 31, 3));
        assert_eq!(words[3], crate::enc::ldur_simd(2, 0, 9, 31, -4));
        assert_eq!(words[4], crate::enc::ldr_simd_uoff(3, 0, 10, 31, 3));
        assert_eq!(words[5], crate::enc::ldur_simd(3, 0, 11, 31, -8));
        assert_eq!(words[6], 0xF980_0800);
    }

    #[test]
    fn jit_encodes_simd_lane_load_store() {
        let mut words = [0u32; 10];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; ld1 V(0).b[15], [X(1)]
            ; st1 V(0).b[15], [X(1)]
            ; ld1 V(0).h[7], [X(1)]
            ; st1 V(0).h[7], [X(1)]
            ; ld1 V(16).d[0], [X(4)]
            ; ld1 V(16).d[1], [X(4)]
            ; st1 V(16).d[0], [X(4)]
            ; st1 V(16).d[1], [X(4)]
            ; ld1 V(3).s[2], [X(5)]
            ; st1 V(3).s[2], [X(5)]
        )
        .unwrap();
        assert_eq!(words[0], 0x4D40_1C20);
        assert_eq!(words[1], 0x4D00_1C20);
        assert_eq!(words[2], 0x4D40_5820);
        assert_eq!(words[3], 0x4D00_5820);
        assert_eq!(words[4], 0x0D40_8490);
        assert_eq!(words[5], 0x4D40_8490);
        assert_eq!(words[6], 0x0D00_8490);
        assert_eq!(words[7], 0x4D00_8490);
        assert_eq!(words[8], 0x4D40_80A3);
        assert_eq!(words[9], 0x4D00_80A3);
    }

    #[test]
    fn jit_encodes_vector_fp_narrow_widen_converts() {
        let mut words = [0u32; 4];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; fcvtn V(0).h4, V(1).s4
            ; fcvtn2 V(2).h8, V(3).s4
            ; fcvtn V(4).s2, V(5).d2
            ; fcvtl V(6).s4, V(7).h4
        )
        .unwrap();
        assert_eq!(words[0], crate::enc::fcvtn_vec(0, 0, 0, 1));
        assert_eq!(words[1], crate::enc::fcvtn_vec(1, 0, 2, 3));
        assert_eq!(words[2], crate::enc::fcvtn_vec(0, 1, 4, 5));
        assert_eq!(words[3], crate::enc::fcvtl_vec(0, 0, 6, 7));
    }

    #[test]
    fn jit_handles_sys_barrier_and_cond_branch_forms() {
        let mut words = [0u32; 11];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; mrs X(1), S3_3_C4_C4_0
            ; msr S3_3_C4_C4_1, X(2)
            ; dmb ish
            ; dsb ish
            ; dc cvac, X(3)
            ; dc civac, X(4)
            ; isb sy
            ; b.eq >done
            ; nop
            ; done:
            ; b.ne 0_i64
            ; b 0_i64
        )
        .unwrap();
        assert_eq!(writer.pos(), 11);
        assert_eq!(words[3], 0xd503_3b9f);
        assert_eq!(words[4], 0xd50b_7a23);
        assert_eq!(words[5], 0xd50b_7e24);
        assert_eq!(words[9], crate::enc::b_cond(1, 0));
        assert_eq!(words[10], crate::enc::b(0));
    }

    #[test]
    fn jit_encodes_halt_immediate() {
        let mut words = [0u32; 1];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer; hlt 0xc086_i64).unwrap();
        assert_eq!(words[0], crate::enc::hlt(0xc086));
    }

    #[test]
    fn jit_encodes_breakpoint_immediate() {
        let mut words = [0u32; 1];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer; brk 0xcafe_i64).unwrap();
        assert_eq!(words[0], crate::enc::brk(0xcafe));
    }

    #[test]
    fn jit_uses_architectural_compare_exchange_operand_order() {
        let mut words = [0u32; 2];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; casal W(3), W(4), [X(5)]
            ; casal X(6), X(7), [X(8)]
        )
        .unwrap();
        assert_eq!(words[0], crate::enc::casal(2, 3, 4, 5));
        assert_eq!(words[1], crate::enc::casal(3, 6, 7, 8));
    }

    #[test]
    fn jit_uses_architectural_atomic_operand_order() {
        let mut words = [0u32; 2];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; ldaddal W(3), W(4), [X(5)]
            ; swpal X(6), X(7), [X(8)]
        )
        .unwrap();
        assert_eq!(words[0], crate::enc::ldaddal(2, 3, 4, 5));
        assert_eq!(words[1], crate::enc::swpal(3, 6, 7, 8));
    }

    #[test]
    fn jit_encodes_sbfiz_alias() {
        let mut words = [0u32; 2];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; sbfiz X(3), X(4), #5, #32
            ; sbfiz W(5), W(6), #3, #16
        )
        .unwrap();
        assert_eq!(words[0], crate::enc::sbfm(1, 3, 4, 59, 31));
        assert_eq!(words[1], crate::enc::sbfm(0, 5, 6, 29, 15));
    }

    #[test]
    fn jit_encodes_tbl_register_lists() {
        let mut words = [0u32; 5];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; tbl V(1).b16, { V(2).b16 }, V(3).b16
            ; tbl V(4).b8, { V(5).b16 }, V(6).b8
            ; tbl V(7).b16, { V(8).b16, V(9).b16 }, V(10).b16
            ; tbl V(11).b16, { V(31).b16, V(0).b16, V(1).b16, V(2).b16 }, V(12).b16
            ; tbx V(13).b16, { V(14).b16 }, V(15).b16
        )
        .unwrap();
        assert_eq!(words[0], crate::enc::tbl_vec(1, 3, 0, 2, 1));
        assert_eq!(words[1], crate::enc::tbl_vec(0, 6, 0, 5, 4));
        assert_eq!(words[2], crate::enc::tbl_vec(1, 10, 1, 8, 7));
        assert_eq!(words[3], crate::enc::tbl_vec(1, 12, 3, 31, 11));
        assert_eq!(words[4], crate::enc::tbx_vec(1, 15, 0, 14, 13));
    }

    #[test]
    fn jit_rejects_invalid_tbl_register_lists() {
        let mut words = [0u32; 1];
        let mut writer = CodeWriter::new(&mut words);
        let error = jit!(writer; tbl V(1).b16, { V(2).b16, V(4).b16 }, V(3).b16).unwrap_err();
        assert!(matches!(
            error,
            AssembleError::InvalidVectorRegisterList {
                mnemonic: "tbl",
                index: 2,
                register: 4,
                expected: 3,
            }
        ));

        let mut writer = CodeWriter::new(&mut words);
        let error = jit!(writer; tbl V(1).b16, { V(32).b16 }, V(3).b16).unwrap_err();
        assert!(matches!(
            error,
            AssembleError::InvalidVectorRegister {
                mnemonic: "tbl",
                register: 32,
            }
        ));
    }

    #[test]
    fn jit_encodes_vector_movi() {
        let mut words = [0u32; 5];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; movi V(0).b16, #0x8f_i64
            ; movi V(3).b8, #0x5a_i64
            ; movi V(0).s4, #0x4f_i64, lsl #24
            ; movi V(1).s4, #0x80_i64, lsl #24
            ; movi V(2).s2, #0x4f_i64, lsl #24
        )
        .unwrap();
        assert_eq!(words[0], 0x4F04_E5E0);
        assert_eq!(words[1], 0x0F02_E743);
        assert_eq!(words[2], 0x4F02_65E0);
        assert_eq!(words[3], 0x4F04_6401);
        assert_eq!(words[4], 0x0F02_65E2);
    }

    #[test]
    fn jit_encodes_rcpc_and_rcpc2_load_store_family() {
        let mut words = [0u32; 8];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; ldapr X(1), [X(1)]
            ; ldapr W(1), [X(1)]
            ; ldaprb W(1), [X(1)]
            ; ldaprh W(1), [X(1)]
            ; ldapur X(1), [X(1), #0_i64]
            ; ldapur W(1), [X(1), #0_i64]
            ; stlur X(1), [X(1), #0_i64]
            ; stlur W(1), [X(1), #0_i64]
        )
        .unwrap();
        assert_eq!(words[0], 0xF8BF_C021);
        assert_eq!(words[1], 0xB8BF_C021);
        assert_eq!(words[2], 0x38BF_C021);
        assert_eq!(words[3], 0x78BF_C021);
        assert_eq!(words[4], 0xD940_0021);
        assert_eq!(words[5], 0x9940_0021);
        assert_eq!(words[6], 0xD900_0021);
        assert_eq!(words[7], 0x9900_0021);
    }

    #[test]
    fn jit_encodes_rcpc2_byte_halfword_and_offset_forms() {
        let mut words = [0u32; 11];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; ldapurb W(1), [X(1), #0_i64]
            ; ldapurh W(1), [X(1), #0_i64]
            ; stlurb W(1), [X(1), #0_i64]
            ; stlurh W(1), [X(1), #0_i64]
            ; ldapur W(1), [X(1), #-4_i64]
            ; ldapurb W(1), [X(1), #0x1f_i64]
            ; ldapursb W(1), [X(2), #0_i64]
            ; ldapursb X(1), [X(2), #0_i64]
            ; ldapursh W(1), [X(2), #0_i64]
            ; ldapursh X(1), [X(2), #0_i64]
            ; ldapursw X(1), [X(2), #0_i64]
        )
        .unwrap();
        assert_eq!(words[0], 0x1940_0021); // LDAPURB W1, [X1, #0]
        assert_eq!(words[1], 0x5940_0021); // LDAPURH W1, [X1, #0]
        assert_eq!(words[2], 0x1900_0021); // STLURB  W1, [X1, #0]
        assert_eq!(words[3], 0x5900_0021); // STLURH  W1, [X1, #0]
        assert_eq!(words[4], 0x995F_C021); // LDAPUR  W1, [X1, #-4]
        assert_eq!(words[5], 0x1941_F021); // LDAPURB W1, [X1, #31]
        assert_eq!(words[6], 0x19C0_0041);
        assert_eq!(words[7], 0x1980_0041);
        assert_eq!(words[8], 0x59C0_0041);
        assert_eq!(words[9], 0x5980_0041);
        assert_eq!(words[10], 0x9980_0041);
    }

    #[test]
    fn jit_encodes_vector_uqshl_immediate() {
        let mut words = [0u32; 3];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; uqshl V(1).d2, V(2).d2, #57_i64
            ; uqshl V(3).h8, V(4).h8, #7_i64
            ; neg V(1).h8, V(1).h8
        )
        .unwrap();
        assert_eq!(words[0], 0x6F79_7441);
        assert_eq!(words[1], 0x6F17_7483);
        assert_eq!(words[2], 0x6E60_B821);
    }

    #[test]
    fn jit_encodes_vector_sqshl_immediate() {
        let mut words = [0u32; 3];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; sqshl V(1).b16, V(2).b16, #7_i64
            ; sqshl V(3).h8, V(4).h8, #15_i64
            ; sqshl V(5).s4, V(6).s4, #31_i64
        )
        .unwrap();
        assert_eq!(words, [0x4f0f_7441, 0x4f1f_7483, 0x4f3f_74c5]);
    }

    #[test]
    fn jit_encodes_polynomial_multiply() {
        let mut words = [0u32; 2];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; pmull Q(0), D(1), D(2)
            ; pmull2 Q(3), Q(4), Q(5)
        )
        .unwrap();
        assert_eq!(words[0], 0x0EE2_E020);
        assert_eq!(words[1], 0x4EE5_E083);
    }

    #[test]
    fn jit_encodes_non_temporal_vector_pairs() {
        let mut words = [0u32; 2];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; stnp Q(0), Q(1), [X(2)]
            ; ldnp Q(3), Q(4), [X(5), #32_i64]
        )
        .unwrap();
        assert_eq!(words[0], 0xAC00_0440);
        assert_eq!(words[1], 0xAC41_10A3);
    }

    #[test]
    fn jit_encodes_vector_cmhi() {
        let mut words = [0u32; 5];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; cmhi V(0).s4, V(1).s4, V(2).s4
            ; cmge V(0).b16, V(1).b16, V(2).b16
            ; cmge V(3).h8, V(4).h8, V(5).h8
            ; cmhs V(6).b16, V(7).b16, V(8).b16
            ; cmhs V(9).h8, V(10).h8, V(11).h8
        )
        .unwrap();
        assert_eq!(words[0], 0x6EA2_3420);
        assert_eq!(words[1], 0x4E22_3C20);
        assert_eq!(words[2], 0x4E65_3C83);
        assert_eq!(words[3], 0x6E28_3CE6);
        assert_eq!(words[4], 0x6E6B_3D49);
    }

    #[test]
    fn jit_encodes_vector_frint32() {
        let mut words = [0u32; 4];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; frint32z V(0).s4, V(1).s4
            ; frint32x V(2).s4, V(3).s4
            ; frint32z V(4).s2, V(5).s2
            ; frint32x V(6).s2, V(7).s2
        )
        .unwrap();
        assert_eq!(words[0], 0x4E21_E820);
        assert_eq!(words[1], 0x6E21_E862);
        assert_eq!(words[2], 0x0E21_E8A4);
        assert_eq!(words[3], 0x2E21_E8E6);
    }

    #[test]
    fn jit_encodes_vector_float_to_int_rounding_modes() {
        let mut words = [0u32; 4];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; fcvtns V(0).s4, V(1).s4
            ; fcvtms V(2).s4, V(3).s4
            ; fcvtps V(4).s4, V(5).s4
            ; fcvtzs V(6).s4, V(7).s4
        )
        .unwrap();
        assert_eq!(words, [0x4E21_A820, 0x4E21_B862, 0x4EA1_A8A4, 0x4EA1_B8E6]);
    }

    #[test]
    fn jit_encodes_signed_vector_lane_moves() {
        let mut words = [0u32; 4];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; smov X(4), V(20).s4[0]
            ; smov X(5), V(21).s4[3]
            ; smov W(6), V(22).h8[4]
            ; smov W(7), V(23).b16[15]
        )
        .unwrap();
        assert_eq!(words, [0x4E04_2E84, 0x4E1C_2EA5, 0x0E12_2EC6, 0x0E1F_2EE7]);
    }

    #[test]
    fn jit_encodes_reciprocal_estimates() {
        let mut words = [0u32; 13];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; frecpe V(1).s4, V(2).s4
            ; frecpe V(3).s2, V(4).s2
            ; frecpe V(5).d2, V(6).d2
            ; frecpe S(7), S(8)
            ; frecps V(17).s4, V(18).s4, V(19).s4
            ; frecps S(17), S(18), S(19)
            ; sqrdmulh V(17).s4, V(18).s4, V(19).s4
            ; frsqrte V(9).s4, V(10).s4
            ; frsqrte V(11).s2, V(12).s2
            ; frsqrte V(13).d2, V(14).d2
            ; frsqrte S(15), S(16)
            ; frsqrts V(1).s4, V(2).s4, V(3).s4
            ; frsqrts S(4), S(5), S(6)
        )
        .unwrap();
        assert_eq!(
            words,
            [
                0x4EA1_D841,
                0x0EA1_D883,
                0x4EE1_D8C5,
                0x5EA1_D907,
                0x4E33_FE51,
                0x5E33_FE51,
                0x6EB3_B651,
                0x6EA1_D949,
                0x2EA1_D98B,
                0x6EE1_D9CD,
                0x7EA1_DA0F,
                0x4EA3_FC41,
                0x5EA6_FCA4,
            ]
        );
    }

    #[test]
    fn jit_encodes_vector_fmin_fmax() {
        let mut words = [0u32; 4];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; fmin V(0).s4, V(1).s4, V(2).s4
            ; fmax V(3).s4, V(4).s4, V(5).s4
            ; fmin V(6).d2, V(7).d2, V(8).d2
            ; fmax V(9).d2, V(10).d2, V(11).d2
        )
        .unwrap();
        assert_eq!(words[0], 0x4EA2_F420);
        assert_eq!(words[1], 0x4E25_F483);
        assert_eq!(words[2], 0x4EE8_F4E6);
        assert_eq!(words[3], 0x4E6B_F549);
    }

    #[test]
    fn jit_encodes_scalar_fmin_fmax() {
        let mut words = [0u32; 4];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; fmin S(0), S(1), S(2)
            ; fmin D(3), D(4), D(5)
            ; fmax S(6), S(7), S(8)
            ; fmax D(9), D(10), D(11)
        )
        .unwrap();
        assert_eq!(words, [0x1E22_5820, 0x1E65_5883, 0x1E28_48E6, 0x1E6B_4949]);
    }

    #[test]
    fn jit_encodes_rotate_right() {
        let mut words = [0u32; 3];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; ror W(1), W(2), #7
            ; ror X(3), X(4), #19
            ; ror X(5), X(6), X(7)
        )
        .unwrap();
        assert_eq!(words[0], crate::enc::extr(0, 1, 2, 2, 7));
        assert_eq!(words[1], crate::enc::extr(1, 3, 4, 4, 19));
        assert_eq!(words[2], crate::enc::rorv(1, 5, 6, 7));
    }

    #[test]
    fn jit_encodes_vector_fmla_fmls_fneg() {
        let mut words = [0u32; 8];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; fmla V(0).s4, V(1).s4, V(2).s4
            ; fmla V(3).d2, V(4).d2, V(5).d2
            ; fmls V(6).s4, V(7).s4, V(8).s4
            ; fmls V(9).d2, V(10).d2, V(11).d2
            ; fneg V(12).s4, V(13).s4
            ; fneg V(14).d2, V(15).d2
            ; fmla V(16).s2, V(17).s2, V(18).s2
            ; fmls V(19).s2, V(20).s2, V(21).s2
        )
        .unwrap();
        assert_eq!(words[0], 0x4E22_CC20);
        assert_eq!(words[1], 0x4E65_CC83);
        assert_eq!(words[2], 0x4EA8_CCE6);
        assert_eq!(words[3], 0x4EEB_CD49);
        assert_eq!(words[4], 0x6EA0_F9AC);
        assert_eq!(words[5], 0x6EE0_F9EE);
        assert_eq!(words[6], 0x0E32_CE30);
        assert_eq!(words[7], 0x0EB5_CE93);
    }

    #[test]
    fn jit_encodes_scalar_fused_multiply_adds() {
        let mut words = [0u32; 4];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; fmadd S(0), S(1), S(2), S(3)
            ; fmsub S(4), S(5), S(6), S(7)
            ; fnmadd D(8), D(9), D(10), D(11)
            ; fnmsub D(12), D(13), D(14), D(15)
        )
        .unwrap();
        assert_eq!(words, [0x1F02_0C20, 0x1F06_9CA4, 0x1F6A_2D28, 0x1F6E_BDAC]);
    }

    #[test]
    fn mov_pseudo_uses_logical_immediate_when_shorter() {
        let mut words = [0u32; 4];
        let mut writer = CodeWriter::new(&mut words);

        writer.emit_mov_imm(0, true, 0x3fff_ffff).unwrap();
        writer.emit_mov_imm(1, true, 0x7fff_fffe).unwrap();

        assert_eq!(writer.pos(), 2);
        assert_eq!(words[0] & 0xFF80_03E0, 0xB200_03E0);
        assert_eq!(words[1] & 0xFF80_03E0, 0xB200_03E0);
    }

    #[test]
    fn mov_immediate_cost_matches_emission() {
        let cases = [
            (true, 0_i64),
            (true, 0x7fff_1234_5678_i64),
            (true, -0x1234_5678_i64),
            (false, 0x1234_5678_i64),
        ];

        for (wide, immediate) in cases {
            let mut words = [0_u32; 4];
            let mut writer = CodeWriter::new(&mut words);
            writer.emit_mov_imm(0, wide, immediate).unwrap();

            assert_eq!(
                crate::mov_imm_word_count(wide, immediate).unwrap(),
                writer.pos()
            );
        }
    }

    #[test]
    fn literal_pool_collapses_wide_immediates() {
        const RIP: i64 = 0x7000_007d_e010;
        assert_eq!(crate::mov_imm_word_count(true, RIP).unwrap(), 3);

        let mut words = [0_u32; 8];
        let mut writer = CodeWriter::with_literal_pool(&mut words);
        writer.emit_mov_imm(20, true, RIP).unwrap();
        writer.emit_mov_imm(7, true, RIP).unwrap();
        writer.emit_mov_imm(0, true, 1).unwrap();
        assert_eq!(writer.pos(), 3);

        let pool = writer.flush_literal_pool().unwrap();
        assert_eq!(pool, Some(3));
        assert_eq!(writer.pos(), 6);
        assert_eq!(words[0], crate::enc::ldr_literal(1, 20, 4));
        assert_eq!(words[1], crate::enc::ldr_literal(1, 7, 3));
        assert_eq!(words[2], crate::enc::movz(1, 0, 1, 0));
        assert_eq!(words[3], crate::enc::nop());
        assert_eq!(words[4], 0x007d_e010);
        assert_eq!(words[5], 0x0000_7000);
    }

    #[test]
    fn literal_pool_aligns_and_shares_vectors() {
        const VALUE: [u8; 16] = [16, 16, 2, 3, 16, 16, 6, 7, 16, 16, 10, 11, 16, 16, 14, 15];

        let mut words = [0_u32; 12];
        let mut writer = CodeWriter::with_literal_pool(&mut words);
        writer.emit_vector_literal(3, VALUE).unwrap();
        writer.emit_vector_literal(7, VALUE).unwrap();
        assert_eq!(writer.flush_literal_pool().unwrap(), Some(2));
        assert_eq!(writer.pos(), 8);
        assert_eq!(words[0], crate::enc::ldr_simd_literal(2, 3, 4));
        assert_eq!(words[1], crate::enc::ldr_simd_literal(2, 7, 3));
        assert_eq!(words[2..4], [crate::enc::nop(); 2]);
        assert_eq!(
            words[4..8],
            [0x0302_1010, 0x0706_1010, 0x0b0a_1010, 0x0f0e_1010]
        );
    }

    #[test]
    fn jit_rejects_immediates_that_do_not_fit_one_instruction() {
        let mut words = [0_u32; 4];
        let mut writer = CodeWriter::new(&mut words);
        let error = jit!(writer; mov X(0), 0xdead_beef_i64).unwrap_err();
        assert!(matches!(
            error,
            AssembleError::InvalidImmediate {
                mnemonic: "mov",
                value: 0xdead_beef
            }
        ));

        let mut writer = CodeWriter::new(&mut words);
        let error = jit!(writer; add X(0), X(1), 0x1001_i64).unwrap_err();
        assert!(matches!(
            error,
            AssembleError::InvalidImmediate {
                mnemonic: "add",
                value: 0x1001
            }
        ));

        let mut writer = CodeWriter::new(&mut words);
        let error = jit!(writer; cmp X(0), 0x1001_i64).unwrap_err();
        assert!(matches!(
            error,
            AssembleError::InvalidImmediate {
                mnemonic: "cmp",
                value: 0x1001
            }
        ));

        let mut writer = CodeWriter::new(&mut words);
        let error = jit!(writer; cmn W(0), 0x1001_i64).unwrap_err();
        assert!(matches!(
            error,
            AssembleError::InvalidImmediate {
                mnemonic: "cmn",
                value: 0x1001
            }
        ));
    }

    #[test]
    fn jit_accepts_shifted_add_sub_immediates() {
        let mut words = [0_u32; 3];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; add X(0), X(1), 0xfff000_i64
            ; cmp X(2), 0xfff000_i64
            ; cmn W(3), 0xfff000_i64
        )
        .unwrap();

        assert_eq!(words[0], crate::enc::add_imm(1, 0, 1, 0xfff, 1));
        assert_eq!(words[1], crate::enc::subs_imm(1, 31, 2, 0xfff, 1));
        assert_eq!(words[2], crate::enc::adds_imm(0, 31, 3, 0xfff, 1));
    }

    #[test]
    fn jit_encodes_bic_logical_immediate() {
        let mut words = [0u32; 2];
        let mut writer = CodeWriter::new(&mut words);
        jit!(writer
            ; bic X(3), X(3), #1_i64
            ; bic W(4), W(4), #1_i64
        )
        .unwrap();

        let x_mask = crate::imm::encode_logical_imm_64(!1_u64).unwrap();
        let w_mask = crate::imm::encode_logical_imm_32(!1_u32).unwrap();
        assert_eq!(
            words[0],
            crate::enc::and_imm(
                1,
                3,
                3,
                ((x_mask >> 12) & 1) as u32,
                ((x_mask >> 6) & 0x3f) as u32,
                (x_mask & 0x3f) as u32,
            )
        );
        assert_eq!(
            words[1],
            crate::enc::and_imm(
                0,
                4,
                4,
                ((w_mask >> 12) & 1) as u32,
                ((w_mask >> 6) & 0x3f) as u32,
                (w_mask & 0x3f) as u32,
            )
        );
    }
}
