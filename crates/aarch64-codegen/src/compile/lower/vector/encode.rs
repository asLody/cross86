use aarch64_asm::enc;
use aarch64_ir::{VectorBinaryKind, VectorBinaryOp, VectorUnaryKind, VectorUnaryOp};

use crate::VectorRegister;

use super::super::integer::AluOp;

#[derive(Copy, Clone)]
pub(in crate::compile::lower) enum BitwiseOp {
    And,
    AndNot,
    Or,
    Xor,
}

pub(super) fn binary(
    operation: VectorBinaryOp,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
) -> u32 {
    let (size, dst, lhs, rhs) = (
        u32::from(operation.element().log2_bytes()),
        u32::from(dst.index()),
        u32::from(lhs.index()),
        u32::from(rhs.index()),
    );
    match operation.kind() {
        VectorBinaryKind::Add => enc::add_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Sub => enc::sub_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Mul => enc::mul_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::SqAdd => enc::sqadd_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::UqAdd => enc::uqadd_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::SqSub => enc::sqsub_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::UqSub => enc::uqsub_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::CmpEq => enc::cmeq_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::CmpGt => enc::cmgt_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Smin => enc::smin_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Smax => enc::smax_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Umin => enc::umin_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Umax => enc::umax_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::UrhAdd => enc::urhadd_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Zip1 => enc::zip1_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Zip2 => enc::zip2_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Unzip1 => enc::uzp1_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Unzip2 => enc::uzp2_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Transpose1 => enc::trn1_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Transpose2 => enc::trn2_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Ushl => enc::ushl_vec(1, size, dst, lhs, rhs),
        VectorBinaryKind::Sshl => enc::sshl_vec(1, size, dst, lhs, rhs),
    }
}

pub(super) fn unary(operation: VectorUnaryOp, dst: VectorRegister, src: VectorRegister) -> u32 {
    let (size, dst, src) = (
        u32::from(operation.element().log2_bytes()),
        u32::from(dst.index()),
        u32::from(src.index()),
    );
    match operation.kind() {
        VectorUnaryKind::Abs => enc::abs_vec(1, size, dst, src),
        VectorUnaryKind::Reverse64 => enc::rev64_vec(1, size, dst, src),
        VectorUnaryKind::Neg => enc::neg_vec(1, size, dst, src),
    }
}

impl BitwiseOp {
    pub(super) const fn scalar(self) -> AluOp {
        match self {
            Self::And => AluOp::And,
            Self::AndNot => AluOp::Bic,
            Self::Or => AluOp::Or,
            Self::Xor => AluOp::Xor,
        }
    }

    pub(super) fn encode(
        self,
        dst: VectorRegister,
        lhs: VectorRegister,
        rhs: VectorRegister,
    ) -> u32 {
        let (dst, lhs, rhs) = (
            u32::from(dst.index()),
            u32::from(lhs.index()),
            u32::from(rhs.index()),
        );
        match self {
            Self::And => enc::and_vec(1, dst, lhs, rhs),
            Self::AndNot => enc::bic_vec(1, dst, lhs, rhs),
            Self::Or => enc::orr_vec(1, dst, lhs, rhs),
            Self::Xor => enc::eor_vec(1, dst, lhs, rhs),
        }
    }
}
