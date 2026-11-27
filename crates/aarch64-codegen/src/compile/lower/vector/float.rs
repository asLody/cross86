use aarch64_asm::{BranchRelocKind, CodeWriter, enc, jit, patch_relocation};
use aarch64_ir::{
    AccessSize, ElementSize, FpBinaryForm, FpBinaryKind, FpBinaryOp, FpCompareKind, FpCompareOp,
    FpDotOp, FpEstimateKind, FpFmaKind, FpFmaOp, FpMaskCompareOp, FpRelation, FpRoundMode,
    FpRoundOp, FpRoundingMode, FpSize, FpToIntOp, MemoryOperand, Opcode, SuperBlock, Type, ValueId,
    VectorConstantKind, VectorHalf,
};

use crate::compile::output::{CompiledFault, CompiledFaultKind};
use crate::compile::selection::select_fp_broadcast_pair;
use crate::compile::{Aarch64Features, StateBindings};
use crate::{Gpr, GprClass, RegisterSet, VectorRegister};

use super::super::super::allocation::Location;
use super::super::integer::{Width, emit_constant, width};
use super::{CompileError, LowerCtx, emit_move};

#[derive(Copy, Clone)]
struct FpStatusTransaction {
    checkpoint: RegisterSet<GprClass>,
    prior: Gpr,
}

type FmaSignMask = Option<(Gpr, i64)>;

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn vector_fp_add_sub<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let size = FpSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let work = self.vector_scratch.take()?;

        if self.emitter.config.features.contains(Aarch64Features::FCMA)
            && self.emitter.config.fp_exception_mask.is_none()
        {
            return self.emit_fp_vector(result, |writer, dst| {
                match size {
                    FpSize::F32 => jit!(writer;
                        rev64 V(work.index()).s4, V(rhs.index()).s4;
                        fcadd V(dst.index()).s4, V(lhs.index()).s4, V(work.index()).s4, #90
                    )?,
                    FpSize::F64 => jit!(writer;
                        ext V(work.index()).b16, V(rhs.index()).b16, V(rhs.index()).b16, #8;
                        fcadd V(dst.index()).d2, V(lhs.index()).d2, V(work.index()).d2, #90
                    )?,
                }
                Ok(())
            });
        }

        let offset =
            fp_even_sign_mask(bindings, size).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let base = self.emitter.config.state_base;
        self.emit_fp_vector(result, |writer, dst| {
            match size {
                FpSize::F32 => jit!(writer;
                    ldr Q(work.index()), [X(base.index()), #offset];
                    eor V(work.index()).b16, V(rhs.index()).b16, V(work.index()).b16;
                    fadd V(dst.index()).s4, V(lhs.index()).s4, V(work.index()).s4
                )?,
                FpSize::F64 => jit!(writer;
                    ldr Q(work.index()), [X(base.index()), #offset];
                    eor V(work.index()).b16, V(rhs.index()).b16, V(work.index()).b16;
                    fadd V(dst.index()).d2, V(lhs.index()).d2, V(work.index()).d2
                )?,
            }
            Ok(())
        })
    }

    pub(in crate::compile::lower) fn vector_fp_horizontal(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpBinaryOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if operation.form() != FpBinaryForm::Packed
            || !matches!(operation.kind(), FpBinaryKind::Add | FpBinaryKind::Sub)
        {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        match operation.kind() {
            FpBinaryKind::Add => self.emit_fp_vector(result, |writer, dst| {
                match operation.size() {
                    FpSize::F32 => jit!(writer;
                        faddp V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
                    )?,
                    FpSize::F64 => jit!(writer;
                        faddp V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
                    )?,
                }
                Ok(())
            }),
            FpBinaryKind::Sub => {
                let odd = self.vector_scratch.take()?;
                self.emit_fp_vector(result, |writer, dst| {
                    match operation.size() {
                        FpSize::F32 => jit!(writer;
                            uzp2 V(odd.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4;
                            uzp1 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4;
                            fsub V(dst.index()).s4, V(dst.index()).s4, V(odd.index()).s4
                        )?,
                        FpSize::F64 => jit!(writer;
                            uzp2 V(odd.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2;
                            uzp1 V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2;
                            fsub V(dst.index()).d2, V(dst.index()).d2, V(odd.index()).d2
                        )?,
                    }
                    Ok(())
                })
            }
            FpBinaryKind::Mul | FpBinaryKind::Div | FpBinaryKind::Min | FpBinaryKind::Max => {
                unreachable!("horizontal FP operation was checked above")
            }
        }
    }

    pub(in crate::compile::lower) fn vector_fp_dot(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpDotOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lane_mask = match operation.size() {
            FpSize::F32 => 0x0f,
            FpSize::F64 => 0x03,
        };
        let source_mask = (operation.mask() >> 4) & lane_mask;
        let destination_mask = operation.mask() & lane_mask;
        if source_mask == 0 {
            return self.vector_zero(result);
        }

        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let scratch = if source_mask != lane_mask || destination_mask != lane_mask {
            Some(self.vector_scratch.take()?)
        } else {
            None
        };
        let exact = self.emitter.config.fp_exception_mask.is_some();
        self.emit_fp_vector(result, |writer, dst| {
            emit_dot(writer, operation, dst, lhs, rhs, scratch, exact)
        })
    }

    pub(in crate::compile::lower) fn vector_fp_binary(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpBinaryOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs_value = lhs;
        if operation.form() == FpBinaryForm::Packed && operation.kind() == FpBinaryKind::Mul {
            let (sel_lhs, sel_rhs, matched) =
                select_fp_broadcast_pair(self.emitter.superblock, lhs, rhs, operation.size());
            let lhs_reg = self.input_vector(sel_lhs)?;
            let rhs_reg = self.input_vector(sel_rhs)?;
            return self.emit_fp_vector(result, |writer, dst| {
                if let Some((lhs_is_broadcast, lane)) = matched {
                    let (vec, elem) = if lhs_is_broadcast {
                        (rhs_reg, lhs_reg)
                    } else {
                        (lhs_reg, rhs_reg)
                    };
                    let sz = u32::from(operation.size() == FpSize::F64);
                    writer.emit_word(enc::fmul_elem(
                        1,
                        sz,
                        dst.index().into(),
                        vec.index().into(),
                        elem.index().into(),
                        u32::from(lane),
                    ))?;
                    Ok(())
                } else {
                    emit_packed(writer, operation, dst, lhs_reg, rhs_reg)
                }
            });
        }
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let afp = self.emitter.config.features.contains(Aarch64Features::AFP);
        match operation.form() {
            FpBinaryForm::Packed
                if matches!(operation.kind(), FpBinaryKind::Min | FpBinaryKind::Max) && !afp =>
            {
                let mask = self.vector_scratch.take()?;
                self.emit_fp_vector(result, |writer, dst| {
                    emit_packed_select(writer, operation, dst, lhs, rhs, mask)
                })
            }
            FpBinaryForm::Packed => self.emit_fp_vector(result, |writer, dst| {
                emit_packed(writer, operation, dst, lhs, rhs)
            }),
            FpBinaryForm::Scalar => {
                if upper_lanes_zero(self.emitter.superblock, lhs_value, operation.size())
                    && self.emitter.config.fp_exception_mask.is_none()
                    && self.needed(result)
                {
                    let (dst, spill) = self.output_vector(result)?;
                    emit_scalar(self.writer(), operation, dst, lhs, rhs, afp)?;
                    return self.finish_vector(dst, spill);
                }
                let scalar = self.vector_scratch.take()?;
                emit_scalar(self.writer(), operation, scalar, lhs, rhs, afp)?;
                self.check_fp_exception()?;
                if !self.needed(result) {
                    return Ok(());
                }
                self.insert_scalar(result, lhs, scalar, operation.size())
            }
        }
    }

    pub(in crate::compile::lower) fn vector_fp_sqrt(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let size = FpSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        self.emit_fp_vector(result, |writer, dst| {
            emit_packed_sqrt(writer, size, dst, input)
        })
    }

    pub(in crate::compile::lower) fn vector_fp_estimate(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let kind = FpEstimateKind::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let step = (!self
            .emitter
            .config
            .features
            .contains(Aarch64Features::RPRES))
        .then(|| self.vector_scratch.take())
        .transpose()?;
        let saved_fpsr = self.scratch.take()?;
        jit!(self.writer(); mrs X(saved_fpsr.index()), S3_3_C4_C4_1)?;
        emit_vector_estimate(self.writer(), kind, dst, input, step)?;
        jit!(self.writer(); msr S3_3_C4_C4_1, X(saved_fpsr.index()))?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_fp_widen(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let half =
            VectorHalf::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        self.emit_fp_vector(result, |writer, dst| match half {
            VectorHalf::Lower => {
                jit!(writer; fcvtl V(dst.index()).d2, V(input.index()).s2)?;
                Ok(())
            }
            VectorHalf::Upper => {
                jit!(writer; fcvtl2 V(dst.index()).d2, V(input.index()).s4)?;
                Ok(())
            }
        })
    }

    pub(in crate::compile::lower) fn vector_fp_narrow(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let input = self.input_vector(input)?;
        self.emit_fp_vector(result, |writer, dst| {
            jit!(writer; fcvtn V(dst.index()).s2, V(input.index()).d2)?;
            Ok(())
        })
    }

    pub(in crate::compile::lower) fn vector_fp_narrow_pair(
        &mut self,
        result: ValueId,
        lower: ValueId,
        upper: ValueId,
    ) -> Result<(), CompileError> {
        let lower = self.input_vector(lower)?;
        let upper = self.input_vector(upper)?;
        self.emit_fp_vector(result, |writer, dst| {
            jit!(writer;
                fcvtn V(dst.index()).s2, V(lower.index()).d2
                ; fcvtn2 V(dst.index()).s4, V(upper.index()).d2
            )?;
            Ok(())
        })
    }

    pub(in crate::compile::lower) fn vector_fp16_to_fp32(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.emitter.config.features.contains(Aarch64Features::FP16) {
            return Err(CompileError::MissingHostFeature(Aarch64Features::FP16));
        }
        let half =
            VectorHalf::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        self.emit_fp_vector(result, |writer, dst| {
            match half {
                VectorHalf::Lower => {
                    jit!(writer; fcvtl V(dst.index()).s4, V(input.index()).h4)?;
                }
                VectorHalf::Upper => {
                    jit!(writer; fcvtl2 V(dst.index()).s4, V(input.index()).h8)?;
                }
            }
            Ok(())
        })
    }

    pub(in crate::compile::lower) fn vector_fp32_to_fp16(
        &mut self,
        result: ValueId,
        lower: ValueId,
        upper: Option<ValueId>,
    ) -> Result<(), CompileError> {
        if !self.emitter.config.features.contains(Aarch64Features::FP16) {
            return Err(CompileError::MissingHostFeature(Aarch64Features::FP16));
        }
        let operation =
            FpRoundOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if operation.size() != FpSize::F32 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let lower = self.input_vector(lower)?;
        let upper = upper.map(|value| self.input_vector(value)).transpose()?;
        if self.emitter.config.fp_exception_mask.is_none() && self.needed(result) {
            let (dst, spill) = self.output_vector(result)?;
            self.emit_fp16_narrow(operation, dst, lower, upper)?;
            return self.finish_vector(dst, spill);
        }

        let value = self.vector_scratch.take()?;
        self.emit_fp16_narrow(operation, value, lower, upper)?;
        self.check_fp_exception()?;
        self.commit_fp_vector(result, value)
    }

    fn emit_fp16_narrow(
        &mut self,
        operation: FpRoundOp,
        dst: VectorRegister,
        lower: VectorRegister,
        upper: Option<VectorRegister>,
    ) -> Result<(), CompileError> {
        let checkpoint = self.scratch.checkpoint();
        let exact = self.emitter.config.fp_exception_mask.is_some();
        let prior_status = (exact && operation.suppresses_precision())
            .then(|| self.scratch.take())
            .transpose()?;
        if let Some(prior_status) = prior_status {
            jit!(self.writer(); mrs X(prior_status.index()), S3_3_C4_C4_1)?;
        }

        let fpcr = if operation.mode() == FpRoundMode::Current {
            None
        } else {
            let saved = self.scratch.take()?;
            let configured = self.scratch.take()?;
            emit_fpcr_rounding(self.writer(), saved, configured, operation.mode())?;
            Some((saved, configured))
        };
        match upper {
            Some(upper) => {
                jit!(self.writer();
                    fcvtn V(dst.index()).h4, V(lower.index()).s4;
                    fcvtn2 V(dst.index()).h8, V(upper.index()).s4
                )?;
            }
            None => {
                jit!(self.writer(); fcvtn V(dst.index()).h4, V(lower.index()).s4)?;
            }
        }
        if let Some((saved, _)) = fpcr {
            jit!(self.writer(); msr S3_3_C4_C4_0, X(saved.index()))?;
        }
        if let Some(prior_status) = prior_status {
            let status = match fpcr {
                Some((_, configured)) => configured,
                None => self.scratch.take()?,
            };
            jit!(self.writer();
                mrs X(status.index()), S3_3_C4_C4_1;
                bfi W(status.index()), W(prior_status.index()), #4, #1;
                msr S3_3_C4_C4_1, X(status.index())
            )?;
        }
        self.scratch.restore(checkpoint);
        Ok(())
    }

    pub(in crate::compile::lower) fn vector_fp_fma<B: StateBindings>(
        &mut self,
        bindings: &B,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        addend: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpFmaOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let (sel_lhs, sel_rhs, matched) =
            select_fp_broadcast_pair(self.emitter.superblock, lhs, rhs, operation.size());
        let raw_lhs = self.input_vector(sel_lhs)?;
        let raw_rhs = self.input_vector(sel_rhs)?;
        let addend = self.input_vector(addend)?;
        let (lhs, rhs, broadcast_lane) = match matched {
            Some((true, lane)) => (raw_rhs, raw_lhs, Some(lane)),
            Some((false, lane)) => (raw_lhs, raw_rhs, Some(lane)),
            None => (raw_lhs, raw_rhs, None),
        };
        let sign_mask = matches!(
            operation.kind(),
            FpFmaKind::MulAddSub | FpFmaKind::MulSubAdd
        )
        .then(|| {
            let register = self.vector_scratch.take()?;
            let offset = fp_even_sign_mask(bindings, operation.size())
                .ok_or(CompileError::InvalidInstruction(self.inst))?;
            Ok::<_, CompileError>((register, self.emitter.config.state_base, offset))
        })
        .transpose()?;

        if self.emitter.config.fp_exception_mask.is_none() && self.needed(result) {
            let (dst, spill) = self.output_vector(result)?;
            let value = if fma_can_write(operation.kind(), dst, lhs, rhs, addend) {
                dst
            } else {
                self.vector_scratch.take()?
            };
            emit_vector_fma(
                self.writer(),
                operation,
                value,
                lhs,
                rhs,
                addend,
                sign_mask,
                broadcast_lane,
            )?;
            if value != dst {
                emit_move(self.writer(), dst, value)?;
            }
            return self.finish_vector(dst, spill);
        }

        let transaction = self.begin_fp_status()?;
        let value = self.vector_scratch.take()?;
        emit_vector_fma(
            self.writer(),
            operation,
            value,
            lhs,
            rhs,
            addend,
            sign_mask,
            broadcast_lane,
        )?;
        self.finish_fp_status(transaction)?;
        self.commit_fp_vector(result, value)
    }

    pub(in crate::compile::lower) fn vector_fp_fma_pair<B: StateBindings>(
        &mut self,
        bindings: &B,
        results: [ValueId; 2],
        lower: [ValueId; 3],
        upper: [ValueId; 3],
    ) -> Result<(), CompileError> {
        let operation =
            FpFmaOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let sign_mask = matches!(
            operation.kind(),
            FpFmaKind::MulAddSub | FpFmaKind::MulSubAdd
        )
        .then(|| {
            let offset = fp_even_sign_mask(bindings, operation.size())
                .ok_or(CompileError::InvalidInstruction(self.inst))?;
            Ok::<_, CompileError>((self.emitter.config.state_base, offset))
        })
        .transpose()?;

        if self.emitter.config.fp_exception_mask.is_none() {
            let (l0, l1, lm) = select_fp_broadcast_pair(
                self.emitter.superblock,
                lower[0],
                lower[1],
                operation.size(),
            );
            let lower_raw_lhs = self.input_vector(l0)?;
            let lower_raw_rhs = self.input_vector(l1)?;
            let lower_addend = self.input_vector(lower[2])?;
            let (lower_lhs, lower_rhs, lower_lane) = match lm {
                Some((true, lane)) => (lower_raw_rhs, lower_raw_lhs, Some(lane)),
                Some((false, lane)) => (lower_raw_lhs, lower_raw_rhs, Some(lane)),
                None => (lower_raw_lhs, lower_raw_rhs, None),
            };
            let (u0, u1, um) = select_fp_broadcast_pair(
                self.emitter.superblock,
                upper[0],
                upper[1],
                operation.size(),
            );
            let upper_raw_lhs = self.input_vector(u0)?;
            let upper_raw_rhs = self.input_vector(u1)?;
            let upper_addend = self.input_vector(upper[2])?;
            let (upper_lhs, upper_rhs, upper_lane) = match um {
                Some((true, lane)) => (upper_raw_rhs, upper_raw_lhs, Some(lane)),
                Some((false, lane)) => (upper_raw_lhs, upper_raw_rhs, Some(lane)),
                None => (upper_raw_lhs, upper_raw_rhs, None),
            };
            for (result, [lhs, rhs, addend], lane) in [
                (results[0], [lower_lhs, lower_rhs, lower_addend], lower_lane),
                (results[1], [upper_lhs, upper_rhs, upper_addend], upper_lane),
            ] {
                let checkpoint = self.vector_scratch.checkpoint();
                let needed = self.needed(result);
                let (dst, spill) = if needed {
                    self.output_vector(result)?
                } else {
                    (self.vector_scratch.take()?, None)
                };
                let value = if fma_can_write(operation.kind(), dst, lhs, rhs, addend) {
                    dst
                } else {
                    self.vector_scratch.take()?
                };
                let mask = sign_mask
                    .map(|(base, offset)| {
                        Ok::<_, CompileError>((self.vector_scratch.take()?, base, offset))
                    })
                    .transpose()?;
                emit_vector_fma(
                    self.writer(),
                    operation,
                    value,
                    lhs,
                    rhs,
                    addend,
                    mask,
                    lane,
                )?;
                if needed {
                    if value != dst {
                        emit_move(self.writer(), dst, value)?;
                    }
                    self.finish_vector(dst, spill)?;
                }
                self.vector_scratch.restore(checkpoint);
            }
            return Ok(());
        }

        let transaction = self.begin_fp_status()?;
        self.probe_vector_fma_pair_half(operation, lower, sign_mask)?;
        self.probe_vector_fma_pair_half(operation, upper, sign_mask)?;
        self.finish_fp_status(transaction)?;
        self.rewind_inputs();
        self.commit_vector_fma_pair_half(results[0], operation, lower, sign_mask)?;
        self.commit_vector_fma_pair_half(results[1], operation, upper, sign_mask)
    }

    fn probe_vector_fma_pair_half(
        &mut self,
        operation: FpFmaOp,
        values: [ValueId; 3],
        sign_mask: FmaSignMask,
    ) -> Result<(), CompileError> {
        let checkpoint = self.vector_scratch.checkpoint();
        let (sel_lhs, sel_rhs, matched) = select_fp_broadcast_pair(
            self.emitter.superblock,
            values[0],
            values[1],
            operation.size(),
        );
        let raw_lhs = self.input_vector(sel_lhs)?;
        let raw_rhs = self.input_vector(sel_rhs)?;
        let addend = self.input_vector(values[2])?;
        let (lhs, rhs, lane) = match matched {
            Some((true, lane)) => (raw_rhs, raw_lhs, Some(lane)),
            Some((false, lane)) => (raw_lhs, raw_rhs, Some(lane)),
            None => (raw_lhs, raw_rhs, None),
        };
        let value = self.vector_scratch.take()?;
        let mask = sign_mask
            .map(|(base, offset)| {
                Ok::<_, CompileError>((self.vector_scratch.take()?, base, offset))
            })
            .transpose()?;
        emit_vector_fma(
            self.writer(),
            operation,
            value,
            lhs,
            rhs,
            addend,
            mask,
            lane,
        )?;
        self.vector_scratch.restore(checkpoint);
        Ok(())
    }

    fn commit_vector_fma_pair_half(
        &mut self,
        result: ValueId,
        operation: FpFmaOp,
        values: [ValueId; 3],
        sign_mask: FmaSignMask,
    ) -> Result<(), CompileError> {
        let (sel_lhs, sel_rhs, matched) = select_fp_broadcast_pair(
            self.emitter.superblock,
            values[0],
            values[1],
            operation.size(),
        );
        if !self.needed(result) {
            self.consume_vector_fma_pair_inputs([sel_lhs, sel_rhs, values[2]])?;
            return Ok(());
        }

        let checkpoint = self.vector_scratch.checkpoint();
        let raw_lhs = self.input_vector(sel_lhs)?;
        let raw_rhs = self.input_vector(sel_rhs)?;
        let addend = self.input_vector(values[2])?;
        let (lhs, rhs, lane) = match matched {
            Some((true, lane)) => (raw_rhs, raw_lhs, Some(lane)),
            Some((false, lane)) => (raw_lhs, raw_rhs, Some(lane)),
            None => (raw_lhs, raw_rhs, None),
        };
        let (dst, spill) = self.output_vector(result)?;
        let value = if fma_can_write(operation.kind(), dst, lhs, rhs, addend) {
            dst
        } else {
            self.vector_scratch.take()?
        };
        let mask = sign_mask
            .map(|(base, offset)| {
                Ok::<_, CompileError>((self.vector_scratch.take()?, base, offset))
            })
            .transpose()?;
        emit_vector_fma(
            self.writer(),
            operation,
            value,
            lhs,
            rhs,
            addend,
            mask,
            lane,
        )?;
        if value != dst {
            emit_move(self.writer(), dst, value)?;
        }
        self.finish_vector(dst, spill)?;
        self.vector_scratch.restore(checkpoint);
        Ok(())
    }

    fn consume_vector_fma_pair_inputs(&mut self, values: [ValueId; 3]) -> Result<(), CompileError> {
        for value in values {
            let value = self.emitter.storage(value);
            match self.input_location(value) {
                Some(Location::Vector(_) | Location::Spill(_)) => {}
                Some(Location::Gpr(_)) => return Err(CompileError::UnsupportedType(Type::V128)),
                None => return Err(CompileError::InvalidValue(value)),
            }
        }
        Ok(())
    }

    pub(in crate::compile::lower) fn scalar_fp_fma(
        &mut self,
        result: ValueId,
        merge: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        addend: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpFmaOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if matches!(
            operation.kind(),
            FpFmaKind::MulAddSub | FpFmaKind::MulSubAdd
        ) {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let addend = self.input_vector(addend)?;
        if upper_lanes_zero(self.emitter.superblock, merge, operation.size())
            && self.emitter.config.fp_exception_mask.is_none()
            && self.needed(result)
        {
            let (dst, spill) = self.output_vector(result)?;
            emit_scalar_fma(self.writer(), operation, dst, lhs, rhs, addend)?;
            return self.finish_vector(dst, spill);
        }
        let transaction = self.begin_fp_status()?;
        let scalar = self.vector_scratch.take()?;
        emit_scalar_fma(self.writer(), operation, scalar, lhs, rhs, addend)?;
        self.finish_fp_status(transaction)?;
        if !self.needed(result) {
            return Ok(());
        }
        let merge = self.input_vector(merge)?;
        self.insert_scalar(result, merge, scalar, operation.size())
    }

    pub(in crate::compile::lower) fn scalar_fp_sqrt(
        &mut self,
        result: ValueId,
        merge: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let size = FpSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        if upper_lanes_zero(self.emitter.superblock, merge, size)
            && self.emitter.config.fp_exception_mask.is_none()
            && self.needed(result)
        {
            let (dst, spill) = self.output_vector(result)?;
            emit_scalar_sqrt(&mut self.emitter.writer, size, dst, input)?;
            return self.finish_vector(dst, spill);
        }
        let scalar = self.vector_scratch.take()?;
        emit_scalar_sqrt(&mut self.emitter.writer, size, scalar, input)?;
        self.check_fp_exception()?;
        if !self.needed(result) {
            return Ok(());
        }
        let merge = self.input_vector(merge)?;
        self.insert_scalar(result, merge, scalar, size)
    }

    pub(in crate::compile::lower) fn scalar_fp_estimate(
        &mut self,
        result: ValueId,
        merge: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let kind = FpEstimateKind::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let step = (!self
            .emitter
            .config
            .features
            .contains(Aarch64Features::RPRES))
        .then(|| self.vector_scratch.take())
        .transpose()?;
        if upper_lanes_zero(self.emitter.superblock, merge, FpSize::F32) {
            let (dst, spill) = self.output_vector(result)?;
            let saved_fpsr = self.scratch.take()?;
            jit!(self.writer(); mrs X(saved_fpsr.index()), S3_3_C4_C4_1)?;
            emit_scalar_estimate(self.writer(), kind, dst, input, step)?;
            jit!(self.writer(); msr S3_3_C4_C4_1, X(saved_fpsr.index()))?;
            return self.finish_vector(dst, spill);
        }
        let scalar = self.vector_scratch.take()?;
        let saved_fpsr = self.scratch.take()?;
        jit!(self.writer(); mrs X(saved_fpsr.index()), S3_3_C4_C4_1)?;
        emit_scalar_estimate(self.writer(), kind, scalar, input, step)?;
        jit!(self.writer(); msr S3_3_C4_C4_1, X(saved_fpsr.index()))?;
        let merge = self.input_vector(merge)?;
        self.insert_scalar(result, merge, scalar, FpSize::F32)
    }
    pub(in crate::compile::lower) fn vector_fp_round(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpRoundOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        if self.emitter.config.fp_exception_mask.is_none() && self.needed(result) {
            let (dst, spill) = self.output_vector(result)?;
            self.emit_round(operation, RoundForm::Packed, dst, input)?;
            return self.finish_vector(dst, spill);
        }

        let value = self.vector_scratch.take()?;
        self.emit_round(operation, RoundForm::Packed, value, input)?;
        self.check_fp_exception()?;
        self.commit_fp_vector(result, value)
    }

    pub(in crate::compile::lower) fn scalar_fp_round(
        &mut self,
        result: ValueId,
        merge: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpRoundOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        if upper_lanes_zero(self.emitter.superblock, merge, operation.size())
            && self.emitter.config.fp_exception_mask.is_none()
            && self.needed(result)
        {
            let (dst, spill) = self.output_vector(result)?;
            self.emit_round(operation, RoundForm::Scalar, dst, input)?;
            return self.finish_vector(dst, spill);
        }
        let scalar = self.vector_scratch.take()?;
        self.emit_round(operation, RoundForm::Scalar, scalar, input)?;
        self.check_fp_exception()?;
        if !self.needed(result) {
            return Ok(());
        }
        let merge = self.input_vector(merge)?;
        self.insert_scalar(result, merge, scalar, operation.size())
    }

    pub(in crate::compile::lower) fn vector_fp_to_signed(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpToIntOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        if self.emitter.config.fp_exception_mask.is_none() {
            let (dst, spill) = self.output_vector(result)?;
            let source = if dst == input {
                let source = self.vector_scratch.take()?;
                emit_move(self.writer(), source, input)?;
                source
            } else {
                input
            };
            self.emit_vector_fp_to_signed(operation, dst, source)?;
            return self.finish_vector(dst, spill);
        }

        let value = self.vector_scratch.take()?;
        self.emit_fp_to_int(operation, RoundForm::Packed, Width::W32, input, |this| {
            this.emit_vector_fp_to_signed(operation, value, input)
        })?;
        self.commit_fp_vector(result, value)
    }

    pub(in crate::compile::lower) fn vector_fp_to_signed_pair(
        &mut self,
        result: ValueId,
        lower: ValueId,
        upper: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpToIntOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if operation.size() != FpSize::F64 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        if !self.needed(result) {
            return Ok(());
        }
        let lower = self.input_vector(lower)?;
        let upper = self.input_vector(upper)?;
        let value = self.vector_scratch.take()?;
        let high_result = self.vector_scratch.take()?;

        if self.emitter.config.fp_exception_mask.is_some() {
            self.emit_fp_to_int_pair(operation, value, high_result, lower, upper)?;
        } else {
            let scratch = self.scratch.checkpoint();
            let vectors = self.vector_scratch.checkpoint();
            self.emit_vector_f64_to_i32(operation, value, lower, true)?;
            self.scratch.restore(scratch);
            self.vector_scratch.restore(vectors);
            self.emit_vector_f64_to_i32(operation, high_result, upper, true)?;
            jit!(self.writer();
                zip1 V(value.index()).d2, V(value.index()).d2, V(high_result.index()).d2
            )?;
        }
        self.commit_fp_vector(result, value)
    }

    pub(in crate::compile::lower) fn vector_signed_to_fp(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let target =
            FpSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        if self.emitter.config.fp_exception_mask.is_none() {
            let (dst, spill) = self.output_vector(result)?;
            self.emit_vector_signed_to_fp(target, dst, input)?;
            return self.finish_vector(dst, spill);
        }

        let value = self.vector_scratch.take()?;
        self.emit_vector_signed_to_fp(target, value, input)?;
        self.check_fp_exception()?;
        self.commit_fp_vector(result, value)
    }

    pub(in crate::compile::lower) fn vector_signed_to_fp_pair(
        &mut self,
        lower: ValueId,
        upper: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let target =
            FpSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        if target != FpSize::F64 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        if !self.needed(lower) && !self.needed(upper) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        if self.emitter.config.fp_exception_mask.is_some() {
            let low_result = self.vector_scratch.take()?;
            let high_result = self.vector_scratch.take()?;
            self.emit_vector_signed_to_fp_half(target, high_result, input, VectorHalf::Upper)?;
            self.emit_vector_signed_to_fp_half(target, low_result, input, VectorHalf::Lower)?;
            self.check_fp_exception()?;
            self.commit_fp_vector(lower, low_result)?;
            return self.commit_fp_vector(upper, high_result);
        }

        let lower_needed = self.needed(lower);
        let upper_needed = self.needed(upper);
        let (low_result, low_spill) = if lower_needed {
            self.output_vector(lower)?
        } else {
            (self.vector_scratch.take()?, None)
        };
        let (high_result, high_spill) = if upper_needed {
            self.output_vector(upper)?
        } else {
            (self.vector_scratch.take()?, None)
        };
        self.emit_vector_signed_to_fp_half(target, high_result, input, VectorHalf::Upper)?;
        self.emit_vector_signed_to_fp_half(target, low_result, input, VectorHalf::Lower)?;
        if lower_needed {
            self.finish_vector(low_result, low_spill)?;
        }
        if upper_needed {
            self.finish_vector(high_result, high_spill)?;
        }
        Ok(())
    }

    fn emit_vector_signed_to_fp(
        &mut self,
        target: FpSize,
        dst: VectorRegister,
        input: VectorRegister,
    ) -> Result<(), CompileError> {
        match target {
            FpSize::F32 => jit!(self.writer();
                scvtf V(dst.index()).s4, V(input.index()).s4
            )?,
            FpSize::F64 => {
                self.emit_vector_signed_to_fp_half(target, dst, input, VectorHalf::Lower)?
            }
        }
        Ok(())
    }

    fn emit_vector_signed_to_fp_half(
        &mut self,
        target: FpSize,
        dst: VectorRegister,
        input: VectorRegister,
        half: VectorHalf,
    ) -> Result<(), CompileError> {
        if target != FpSize::F64 {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let wide = self.vector_scratch.take()?;
        match half {
            VectorHalf::Lower => jit!(self.writer();
                sxtl V(wide.index()).d2, V(input.index()).s2
            )?,
            VectorHalf::Upper => jit!(self.writer();
                sxtl2 V(wide.index()).d2, V(input.index()).s4
            )?,
        }
        jit!(self.writer();
            scvtf V(dst.index()).d2, V(wide.index()).d2
        )?;
        Ok(())
    }

    fn emit_vector_fp_to_signed(
        &mut self,
        operation: FpToIntOp,
        dst: VectorRegister,
        input: VectorRegister,
    ) -> Result<(), CompileError> {
        if operation.size() == FpSize::F64 {
            return self.emit_vector_f64_to_i32(operation, dst, input, true);
        }

        let rounded = self.vector_scratch.take()?;
        if self
            .emitter
            .config
            .features
            .contains(Aarch64Features::FRINTTS)
        {
            match operation.rounding() {
                FpRoundingMode::Current => jit!(self.writer();
                    frint32x V(rounded.index()).s4, V(input.index()).s4
                )?,
                FpRoundingMode::TowardZero => jit!(self.writer();
                    frint32z V(rounded.index()).s4, V(input.index()).s4
                )?,
            }
            jit!(self.writer();
                fcvtzs V(dst.index()).s4, V(rounded.index()).s4
            )?;
            return Ok(());
        }

        match operation.rounding() {
            FpRoundingMode::Current => jit!(self.writer();
                frintx V(rounded.index()).s4, V(input.index()).s4
            )?,
            FpRoundingMode::TowardZero => {
                emit_move(self.writer(), rounded, input)?;
            }
        }

        let mask = self.vector_scratch.take()?;
        let bits = self.scratch.take()?;
        emit_constant(self.writer(), Width::W32, bits, 0x4f00_0000)?;
        jit!(self.writer();
            dup V(mask.index()).s4, W(bits.index());
            fcmgt V(mask.index()).s4, V(mask.index()).s4, V(rounded.index()).s4;
            fcvtzs V(dst.index()).s4, V(rounded.index()).s4
        )?;
        emit_constant(self.writer(), Width::W32, bits, 0x8000_0000)?;
        jit!(self.writer();
            dup V(rounded.index()).s4, W(bits.index());
            bsl V(mask.index()).b16, V(dst.index()).b16, V(rounded.index()).b16
        )?;
        if dst != mask {
            emit_move(self.writer(), dst, mask)?;
        }
        Ok(())
    }

    fn emit_vector_f64_to_i32(
        &mut self,
        operation: FpToIntOp,
        dst: VectorRegister,
        input: VectorRegister,
        preserve_nzcv: bool,
    ) -> Result<(), CompileError> {
        if self
            .emitter
            .config
            .features
            .contains(Aarch64Features::FRINTTS)
        {
            match operation.rounding() {
                FpRoundingMode::Current => jit!(self.writer();
                    frint32x V(dst.index()).d2, V(input.index()).d2
                )?,
                FpRoundingMode::TowardZero => jit!(self.writer();
                    frint32z V(dst.index()).d2, V(input.index()).d2
                )?,
            }
            jit!(self.writer();
                fcvtzs V(dst.index()).d2, V(dst.index()).d2;
                xtn V(dst.index()).s2, V(dst.index()).d2
            )?;
            return Ok(());
        }

        let saved_state = self.scratch.take()?;
        let lower = self.scratch.take()?;
        let upper = self.scratch.take()?;
        let status = self.scratch.take()?;
        jit!(self.writer(); mrs X(saved_state.index()), S3_3_C4_C4_1)?;
        if preserve_nzcv {
            jit!(self.writer();
                mrs X(status.index()), S3_3_C4_C2_0;
                bfi X(saved_state.index()), X(status.index()), #32, #32
            )?;
        }

        jit!(self.writer(); msr S3_3_C4_C4_1, XZR)?;
        let lower_input = match operation.rounding() {
            FpRoundingMode::TowardZero => input,
            FpRoundingMode::Current => {
                jit!(self.writer(); frintx D(dst.index()), D(input.index()))?;
                dst
            }
        };
        emit_fp_to_signed(self.writer(), FpSize::F64, Width::W32, lower, lower_input)?;
        jit!(self.writer(); mrs X(status.index()), S3_3_C4_C4_1)?;
        emit_indefinite_if_invalid(self.writer(), lower, status)?;

        jit!(self.writer();
            msr S3_3_C4_C4_1, XZR;
            dup V(dst.index()).d2, V(input.index()).d2[1]
        )?;
        if operation.rounding() == FpRoundingMode::Current {
            jit!(self.writer(); frintx D(dst.index()), D(dst.index()))?;
        }
        emit_fp_to_signed(self.writer(), FpSize::F64, Width::W32, upper, dst)?;
        jit!(self.writer(); mrs X(status.index()), S3_3_C4_C4_1)?;
        emit_indefinite_if_invalid(self.writer(), upper, status)?;

        jit!(self.writer(); msr S3_3_C4_C4_1, X(saved_state.index()))?;
        if preserve_nzcv {
            jit!(self.writer();
                lsr X(status.index()), X(saved_state.index()), #32;
                msr S3_3_C4_C2_0, X(status.index())
            )?;
        }
        jit!(self.writer();
            movi V(dst.index()).b16, #0;
            ins V(dst.index()).s[0], W(lower.index());
            ins V(dst.index()).s[1], W(upper.index())
        )?;
        Ok(())
    }

    pub(in crate::compile::lower) fn scalar_fp_convert(
        &mut self,
        result: ValueId,
        merge: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let target =
            FpSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        if upper_lanes_zero(self.emitter.superblock, merge, target)
            && self.emitter.config.fp_exception_mask.is_none()
            && self.needed(result)
        {
            let (dst, spill) = self.output_vector(result)?;
            match target {
                FpSize::F32 => jit!(self.writer();
                    fcvt S(dst.index()), D(input.index())
                )?,
                FpSize::F64 => jit!(self.writer();
                    fcvt D(dst.index()), S(input.index())
                )?,
            }
            return self.finish_vector(dst, spill);
        }
        let scalar = self.vector_scratch.take()?;
        match target {
            FpSize::F32 => jit!(self.writer();
                fcvt S(scalar.index()), D(input.index())
            )?,
            FpSize::F64 => jit!(self.writer();
                fcvt D(scalar.index()), S(input.index())
            )?,
        }
        self.check_fp_exception()?;
        if !self.needed(result) {
            return Ok(());
        }
        let merge = self.input_vector(merge)?;
        self.insert_scalar(result, merge, scalar, target)
    }

    pub(in crate::compile::lower) fn scalar_signed_to_fp(
        &mut self,
        result: ValueId,
        merge: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let size = FpSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let width = width(self.value_type(input)?)?;
        let input = self.input(input, width)?;
        if upper_lanes_zero(self.emitter.superblock, merge, size)
            && self.emitter.config.fp_exception_mask.is_none()
            && self.needed(result)
        {
            let (dst, spill) = self.output_vector(result)?;
            emit_signed_to_fp(self.writer(), width, size, dst, input)?;
            return self.finish_vector(dst, spill);
        }
        let scalar = self.vector_scratch.take()?;
        emit_signed_to_fp(self.writer(), width, size, scalar, input)?;
        self.check_fp_exception()?;
        if !self.needed(result) {
            return Ok(());
        }
        let merge = self.input_vector(merge)?;
        self.insert_scalar(result, merge, scalar, size)
    }

    pub(in crate::compile::lower) fn scalar_fp_to_signed(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpToIntOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let width = width(self.value_type(result)?)?;
        let input = self.input_vector(input)?;
        let (dst, spill) = if self.needed(result) {
            self.output(result)?
        } else {
            (self.scratch.take()?, None)
        };

        if self.emitter.config.fp_exception_mask.is_none() {
            let saved_nzcv = if self
                .emitter
                .config
                .features
                .contains(Aarch64Features::FRINTTS)
            {
                None
            } else {
                let saved = self.scratch.take()?;
                jit!(self.writer(); mrs X(saved.index()), S3_3_C4_C2_0)?;
                Some(saved)
            };
            self.emit_fp_to_signed_result(operation, width, input, dst)?;
            if let Some(saved) = saved_nzcv {
                jit!(self.writer(); msr S3_3_C4_C2_0, X(saved.index()))?;
            }
            return self.finish(dst, spill);
        }

        let saved_nzcv = self.scratch.take()?;
        jit!(self.writer(); mrs X(saved_nzcv.index()), S3_3_C4_C2_0)?;
        self.emit_fp_to_int(operation, RoundForm::Scalar, width, input, |this| {
            this.emit_fp_to_signed_result(operation, width, input, dst)
        })?;

        self.check_fp_exception()?;
        jit!(self.writer(); msr S3_3_C4_C2_0, X(saved_nzcv.index()))?;
        self.finish(dst, spill)
    }

    fn emit_fp_to_signed_result(
        &mut self,
        operation: FpToIntOp,
        width: Width,
        input: VectorRegister,
        dst: Gpr,
    ) -> Result<(), CompileError> {
        if self
            .emitter
            .config
            .features
            .contains(Aarch64Features::FRINTTS)
        {
            let rounded = self.vector_scratch.take()?;
            emit_sized_round(self.writer(), operation, width, rounded, input)?;
            return emit_fp_to_signed(self.writer(), operation.size(), width, dst, rounded);
        }

        let input = match operation.rounding() {
            FpRoundingMode::TowardZero => input,
            FpRoundingMode::Current => {
                let rounded = self.vector_scratch.take()?;
                emit_current_round(self.writer(), operation.size(), rounded, input)?;
                rounded
            }
        };
        let limit = self.vector_scratch.take()?;
        let bits = self.scratch.take()?;
        let bits_width = match operation.size() {
            FpSize::F32 => Width::W32,
            FpSize::F64 => Width::X64,
        };
        emit_constant(
            self.writer(),
            bits_width,
            bits,
            signed_limit_bits(operation.size(), width),
        )?;
        emit_bits_to_fp(self.writer(), operation.size(), limit, bits)?;
        emit_fp_to_signed(self.writer(), operation.size(), width, dst, input)?;
        emit_compare(
            self.writer(),
            operation.size(),
            FpCompareKind::Quiet,
            limit,
            input,
        )?;
        emit_constant(self.writer(), width, bits, signed_indefinite(width))?;
        emit_valid_or_indefinite(self.writer(), width, dst, bits)
    }

    pub(in crate::compile::lower) fn fp_compare(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let operation =
            FpCompareOp::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        emit_compare(self.writer(), operation.size(), operation.kind(), lhs, rhs)?;
        self.check_fp_exception()
    }

    pub(in crate::compile::lower) fn scalar_fp_mask_compare(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let operation = FpMaskCompareOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let predicate = operation.predicate();
        emit_compare(self.writer(), operation.size(), predicate.kind(), lhs, rhs)?;
        let mask = self.scratch.take()?;
        emit_relation_mask(self.writer(), operation.size(), predicate.relation(), mask)?;
        self.check_fp_exception()?;
        if !self.needed(result) {
            return Ok(());
        }

        let (dst, spill) = self.output_vector(result)?;
        if dst != lhs {
            emit_move(self.writer(), dst, lhs)?;
        }
        match operation.size() {
            FpSize::F32 => jit!(self.writer(); ins V(dst.index()).s[0], W(mask.index()))?,
            FpSize::F64 => jit!(self.writer(); ins V(dst.index()).d[0], X(mask.index()))?,
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_fp_mask_compare(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        let operation = FpMaskCompareOp::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let predicate = operation.predicate();

        if self.emitter.config.fp_exception_mask.is_none()
            && self.needed(result)
            && predicate.kind() == FpCompareKind::Signaling
            && !matches!(predicate.relation(), FpRelation::False | FpRelation::True)
        {
            let (dst, spill) = self.output_vector(result)?;
            let work = self.vector_scratch.take()?;
            emit_vector_relation(
                self.writer(),
                operation.size(),
                predicate.relation(),
                dst,
                lhs,
                rhs,
                work,
            )?;
            return self.finish_vector(dst, spill);
        }

        let fpsr_scratch = self.scratch.checkpoint();
        let prior_fpsr = self.scratch.take()?;
        let reset_scratch = self.scratch.checkpoint();
        let reset = self.scratch.take()?;
        jit!(self.writer();
            mrs X(prior_fpsr.index()), S3_3_C4_C4_1;
            bic W(reset.index()), W(prior_fpsr.index()), #1;
            msr S3_3_C4_C4_1, X(reset.index())
        )?;
        self.scratch.restore(reset_scratch);

        let scratch = self.scratch.checkpoint();
        let vectors = self.vector_scratch.checkpoint();
        match predicate.kind() {
            FpCompareKind::Signaling => {
                let ordered = self.vector_scratch.take()?;
                let work = self.vector_scratch.take()?;
                let active = self.scratch.take()?;
                let status = self.scratch.take()?;
                emit_signaling_nan_status(
                    self.writer(),
                    operation.size(),
                    [lhs, rhs],
                    [ordered, work],
                    [active, status],
                )?;
            }
            FpCompareKind::Quiet => {
                let bits = self.vector_scratch.take()?;
                let current = self.vector_scratch.take()?;
                let constant = self.scratch.take()?;
                let active = self.scratch.take()?;
                let status = self.scratch.take()?;
                emit_quiet_nan_status(
                    self.writer(),
                    operation.size(),
                    matches!(predicate.relation(), FpRelation::False | FpRelation::True),
                    [lhs, rhs],
                    [bits, current],
                    [constant, active, status],
                )?;
            }
        }
        self.scratch.restore(scratch);
        self.vector_scratch.restore(vectors);
        let compare_fpsr = self.scratch.take()?;
        jit!(self.writer(); mrs X(compare_fpsr.index()), S3_3_C4_C4_1)?;

        let work = self.vector_scratch.take()?;
        let status = self.scratch.take()?;
        if self.emitter.config.fp_exception_mask.is_none() && self.needed(result) {
            let (dst, spill) = self.output_vector(result)?;
            emit_vector_relation(
                self.writer(),
                operation.size(),
                predicate.relation(),
                dst,
                lhs,
                rhs,
                work,
            )?;
            merge_compare_status(self.writer(), status, compare_fpsr, prior_fpsr)?;
            self.scratch.restore(fpsr_scratch);
            return self.finish_vector(dst, spill);
        }

        let value = self.vector_scratch.take()?;
        emit_vector_relation(
            self.writer(),
            operation.size(),
            predicate.relation(),
            value,
            lhs,
            rhs,
            work,
        )?;
        merge_compare_status(self.writer(), status, compare_fpsr, prior_fpsr)?;
        self.scratch.restore(fpsr_scratch);
        self.check_fp_exception()?;
        self.commit_fp_vector(result, value)
    }

    fn insert_scalar(
        &mut self,
        result: ValueId,
        merge: VectorRegister,
        scalar: VectorRegister,
        size: FpSize,
    ) -> Result<(), CompileError> {
        let (dst, spill) = self.output_vector(result)?;
        if dst != merge {
            emit_move(&mut self.emitter.writer, dst, merge)?;
        }
        let writer = &mut self.emitter.writer;
        match size {
            FpSize::F32 => jit!(writer;
                ins V(dst.index()).s[0], V(scalar.index()).s[0]
            )?,
            FpSize::F64 => jit!(writer;
                ins V(dst.index()).d[0], V(scalar.index()).d[0]
            )?,
        }
        self.finish_vector(dst, spill)
    }

    fn commit_fp_vector(
        &mut self,
        result: ValueId,
        value: VectorRegister,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        match self.result_location(result) {
            Some(Location::Vector(dst)) => {
                if dst != value {
                    emit_move(&mut self.emitter.writer, dst, value)?;
                }
                Ok(())
            }
            Some(Location::Spill(slot)) => self.finish_vector(value, Some(slot)),
            Some(Location::Gpr(_)) => Err(CompileError::UnsupportedType(aarch64_ir::Type::V128)),
            None => Err(CompileError::InvalidValue(result)),
        }
    }

    fn emit_fp_vector(
        &mut self,
        result: ValueId,
        emit: impl FnOnce(&mut CodeWriter<'_>, VectorRegister) -> Result<(), CompileError>,
    ) -> Result<(), CompileError> {
        if self.emitter.config.fp_exception_mask.is_none() {
            if !self.needed(result) {
                return Ok(());
            }
            let (dst, spill) = self.output_vector(result)?;
            emit(self.writer(), dst)?;
            return self.finish_vector(dst, spill);
        }

        let value = self.vector_scratch.take()?;
        emit(self.writer(), value)?;
        self.check_fp_exception()?;
        self.commit_fp_vector(result, value)
    }

    fn emit_fp_to_int(
        &mut self,
        operation: FpToIntOp,
        form: RoundForm,
        result_width: Width,
        input: VectorRegister,
        emit: impl FnOnce(&mut Self) -> Result<(), CompileError>,
    ) -> Result<(), CompileError> {
        let checkpoint = self.scratch.checkpoint();
        let prior = self.scratch.take()?;
        let status = self.scratch.take()?;
        let saved_nzcv = self.scratch.take()?;
        jit!(self.writer();
            mrs X(prior.index()), S3_3_C4_C4_1;
            bic W(status.index()), W(prior.index()), #0x1f;
            bic W(status.index()), W(status.index()), #0x80;
            msr S3_3_C4_C4_1, X(status.index());
            mrs X(saved_nzcv.index()), S3_3_C4_C2_0
        )?;
        let scratch = self.scratch.checkpoint();
        let vectors = self.vector_scratch.checkpoint();
        emit(self)?;
        self.scratch.restore(scratch);
        self.vector_scratch.restore(vectors);
        jit!(self.writer(); mrs X(status.index()), S3_3_C4_C4_1)?;
        let precision = self.fp_to_int_inexact(operation, form, result_width, input)?;
        self.prioritize_invalid(precision, status)?;
        jit!(self.writer();
            bfc W(status.index()), #7, #1;
            bfi W(status.index()), W(precision.index()), #4, #1;
            msr S3_3_C4_C4_1, X(status.index());
            msr S3_3_C4_C2_0, X(saved_nzcv.index())
        )?;
        let active = self.scratch.take()?;
        self.check_fp_exception_with(active, status, false)?;
        jit!(self.writer();
            mrs X(status.index()), S3_3_C4_C4_1;
            orr W(status.index()), W(status.index()), W(prior.index());
            msr S3_3_C4_C4_1, X(status.index())
        )?;
        self.scratch.restore(checkpoint);
        Ok(())
    }

    fn emit_fp_to_int_pair(
        &mut self,
        operation: FpToIntOp,
        value: VectorRegister,
        high_result: VectorRegister,
        lower: VectorRegister,
        upper: VectorRegister,
    ) -> Result<(), CompileError> {
        let checkpoint = self.scratch.checkpoint();
        let prior = self.scratch.take()?;
        let status = self.scratch.take()?;
        let saved_nzcv = self.scratch.take()?;
        jit!(self.writer();
            mrs X(prior.index()), S3_3_C4_C4_1;
            bic W(status.index()), W(prior.index()), #0x1f;
            bic W(status.index()), W(status.index()), #0x80;
            msr S3_3_C4_C4_1, X(status.index());
            mrs X(saved_nzcv.index()), S3_3_C4_C2_0
        )?;

        let scratch = self.scratch.checkpoint();
        let vectors = self.vector_scratch.checkpoint();
        self.emit_vector_f64_to_i32(operation, value, lower, false)?;
        self.scratch.restore(scratch);
        self.vector_scratch.restore(vectors);

        let scratch = self.scratch.checkpoint();
        let vectors = self.vector_scratch.checkpoint();
        self.emit_vector_f64_to_i32(operation, high_result, upper, false)?;
        self.scratch.restore(scratch);
        self.vector_scratch.restore(vectors);
        jit!(self.writer();
            zip1 V(value.index()).d2, V(value.index()).d2, V(high_result.index()).d2
        )?;
        jit!(self.writer(); mrs X(status.index()), S3_3_C4_C4_1)?;

        let precision = self.scratch.take()?;
        let scratch = self.scratch.checkpoint();
        let vectors = self.vector_scratch.checkpoint();
        let low_precision =
            self.fp_to_int_inexact(operation, RoundForm::Packed, Width::W32, lower)?;
        jit!(self.writer(); mov W(precision.index()), W(low_precision.index()))?;
        self.scratch.restore(scratch);
        self.vector_scratch.restore(vectors);

        let scratch = self.scratch.checkpoint();
        let vectors = self.vector_scratch.checkpoint();
        let high_precision =
            self.fp_to_int_inexact(operation, RoundForm::Packed, Width::W32, upper)?;
        jit!(self.writer();
            orr W(precision.index()), W(precision.index()), W(high_precision.index())
        )?;
        self.scratch.restore(scratch);
        self.vector_scratch.restore(vectors);

        self.prioritize_invalid(precision, status)?;
        jit!(self.writer();
            bfc W(status.index()), #7, #1;
            bfi W(status.index()), W(precision.index()), #4, #1;
            msr S3_3_C4_C4_1, X(status.index());
            msr S3_3_C4_C2_0, X(saved_nzcv.index())
        )?;
        let active = self.scratch.take()?;
        self.check_fp_exception_with(active, status, false)?;
        jit!(self.writer();
            mrs X(status.index()), S3_3_C4_C4_1;
            orr W(status.index()), W(status.index()), W(prior.index());
            msr S3_3_C4_C4_1, X(status.index())
        )?;
        self.scratch.restore(checkpoint);
        Ok(())
    }

    fn fp_to_int_inexact(
        &mut self,
        operation: FpToIntOp,
        form: RoundForm,
        result_width: Width,
        input: VectorRegister,
    ) -> Result<Gpr, CompileError> {
        let rounded = self.vector_scratch.take()?;
        let valid = self.vector_scratch.take()?;
        let limit = self.vector_scratch.take()?;
        let precision = self.scratch.take()?;

        emit_round(
            self.writer(),
            form,
            operation.size(),
            match operation.rounding() {
                FpRoundingMode::Current => RoundInstruction::Current,
                FpRoundingMode::TowardZero => RoundInstruction::TowardZero,
            },
            rounded,
            input,
        )?;
        emit_constant(
            self.writer(),
            match operation.size() {
                FpSize::F32 => Width::W32,
                FpSize::F64 => Width::X64,
            },
            precision,
            signed_limit_bits(operation.size(), result_width),
        )?;
        match operation.size() {
            FpSize::F32 => jit!(self.writer();
                dup V(limit.index()).s4, W(precision.index());
                fcmeq V(rounded.index()).s4, V(rounded.index()).s4, V(input.index()).s4;
                fcmgt V(valid.index()).s4, V(limit.index()).s4, V(input.index()).s4;
                fneg V(limit.index()).s4, V(limit.index()).s4;
                fcmge V(limit.index()).s4, V(input.index()).s4, V(limit.index()).s4
            )?,
            FpSize::F64 => jit!(self.writer();
                dup V(limit.index()).d2, X(precision.index());
                fcmeq V(rounded.index()).d2, V(rounded.index()).d2, V(input.index()).d2;
                fcmgt V(valid.index()).d2, V(limit.index()).d2, V(input.index()).d2;
                fneg V(limit.index()).d2, V(limit.index()).d2;
                fcmge V(limit.index()).d2, V(input.index()).d2, V(limit.index()).d2
            )?,
        }
        jit!(self.writer();
            and V(valid.index()).b16, V(valid.index()).b16, V(limit.index()).b16
        )?;
        match (form, operation.size()) {
            (RoundForm::Packed, _) => jit!(self.writer();
                bic V(valid.index()).b16, V(valid.index()).b16, V(rounded.index()).b16;
                umaxv V(valid.index()).b[0], V(valid.index()).b16;
                umov W(precision.index()), V(valid.index()).b[0]
            )?,
            (RoundForm::Scalar, FpSize::F32) => jit!(self.writer();
                bic V(valid.index()).b16, V(valid.index()).b16, V(rounded.index()).b16;
                umov W(precision.index()), V(valid.index()).s[0]
            )?,
            (RoundForm::Scalar, FpSize::F64) => jit!(self.writer();
                bic V(valid.index()).b16, V(valid.index()).b16, V(rounded.index()).b16;
                umov X(precision.index()), V(valid.index()).d[0]
            )?,
        }
        jit!(self.writer(); and W(precision.index()), W(precision.index()), #1)?;
        Ok(precision)
    }

    fn prioritize_invalid(&mut self, precision: Gpr, status: Gpr) -> Result<(), CompileError> {
        let Some(offset) = self.emitter.config.fp_exception_mask else {
            return Ok(());
        };
        let scratch = self.scratch.checkpoint();
        let active = self.scratch.take()?;
        let base = self.emitter.config.state_base;
        let offset = i64::from(offset.get());
        jit!(self.writer();
            ldr W(active.index()), [X(base.index()), #offset];
            and W(active.index()), W(active.index()), W(status.index());
            and W(active.index()), W(active.index()), #1;
            sub W(active.index()), WZR, W(active.index());
            bic W(precision.index()), W(precision.index()), W(active.index())
        )?;
        self.scratch.restore(scratch);
        Ok(())
    }

    fn emit_round(
        &mut self,
        operation: FpRoundOp,
        form: RoundForm,
        dst: VectorRegister,
        input: VectorRegister,
    ) -> Result<(), CompileError> {
        if self.emitter.config.fp_exception_mask.is_some()
            && !operation.suppresses_precision()
            && operation.mode() != FpRoundMode::Current
        {
            let saved = self.scratch.take()?;
            let configured = self.scratch.take()?;
            emit_fpcr_rounding(self.writer(), saved, configured, operation.mode())?;
            emit_round(
                self.writer(),
                form,
                operation.size(),
                RoundInstruction::Exact,
                dst,
                input,
            )?;
            jit!(self.writer(); msr S3_3_C4_C4_0, X(saved.index()))?;
            return Ok(());
        }

        let instruction = match operation.mode() {
            FpRoundMode::NearestEven => RoundInstruction::NearestEven,
            FpRoundMode::TowardNegative => RoundInstruction::TowardNegative,
            FpRoundMode::TowardPositive => RoundInstruction::TowardPositive,
            FpRoundMode::TowardZero => RoundInstruction::TowardZero,
            FpRoundMode::Current if !operation.suppresses_precision() => RoundInstruction::Exact,
            FpRoundMode::Current => RoundInstruction::Current,
        };
        emit_round(
            self.writer(),
            form,
            operation.size(),
            instruction,
            dst,
            input,
        )
    }

    fn check_fp_exception(&mut self) -> Result<(), CompileError> {
        if self.emitter.config.fp_exception_mask.is_none() {
            return Ok(());
        }
        let active = self.scratch.take()?;
        let status = self.scratch.take()?;
        self.check_fp_exception_with(active, status, false)
    }

    fn begin_fp_status(&mut self) -> Result<Option<FpStatusTransaction>, CompileError> {
        if self.emitter.config.fp_exception_mask.is_none() {
            return Ok(None);
        }
        let checkpoint = self.scratch.checkpoint();
        let prior = self.scratch.take()?;
        let temporary = self.scratch.checkpoint();
        let reset = self.scratch.take()?;
        jit!(self.writer();
            mrs X(prior.index()), S3_3_C4_C4_1;
            bic W(reset.index()), W(prior.index()), #0x1f;
            bic W(reset.index()), W(reset.index()), #0x80;
            msr S3_3_C4_C4_1, X(reset.index())
        )?;
        self.scratch.restore(temporary);
        Ok(Some(FpStatusTransaction { checkpoint, prior }))
    }

    fn finish_fp_status(
        &mut self,
        transaction: Option<FpStatusTransaction>,
    ) -> Result<(), CompileError> {
        let Some(transaction) = transaction else {
            return Ok(());
        };
        let active = self.scratch.take()?;
        let status = self.scratch.take()?;
        self.check_fp_exception_with(active, status, true)?;
        jit!(self.writer();
            mrs X(status.index()), S3_3_C4_C4_1;
            orr W(status.index()), W(status.index()), W(transaction.prior.index());
            msr S3_3_C4_C4_1, X(status.index())
        )?;
        self.scratch.restore(transaction.checkpoint);
        Ok(())
    }

    fn check_fp_exception_with(
        &mut self,
        active: Gpr,
        status: Gpr,
        prioritize: bool,
    ) -> Result<(), CompileError> {
        let Some(offset) = self.emitter.config.fp_exception_mask else {
            return Ok(());
        };
        let base = self.emitter.config.state_base;
        let offset = i64::from(offset.get());
        let writer = &mut self.emitter.writer;

        jit!(writer; ldr W(active.index()), [X(base.index()), #offset])?;
        let all_masked = writer.pos();
        writer.emit_word(enc::cbz(0, active.index().into(), 0))?;
        jit!(writer;
            mrs X(status.index()), S3_3_C4_C4_1;
            and W(active.index()), W(status.index()), W(active.index())
        )?;
        let no_exception = writer.pos();
        writer.emit_word(enc::cbz(0, active.index().into(), 0))?;
        if prioritize {
            prioritize_fp_exception(writer, active, status)?;
        }
        let fault = writer.pos();
        jit!(writer; hlt 0xc086_i64)?;

        let word_offset = u32::try_from(fault).map_err(|_| CompileError::CodeTooLarge)?;
        let guest_ip = self
            .instruction
            .source()
            .and_then(|source| self.emitter.superblock.source(source))
            .map(|source| source.ip())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        self.emitter.metadata.faults.push(CompiledFault {
            word_offset,
            guest_ip,
            kind: CompiledFaultKind::FloatingPoint { active },
        });

        let target = writer.pos();
        patch_relocation(writer, all_masked, target, BranchRelocKind::Cbz19)?;
        patch_relocation(writer, no_exception, target, BranchRelocKind::Cbz19)?;
        Ok(())
    }
}

fn prioritize_fp_exception(
    writer: &mut CodeWriter<'_>,
    active: Gpr,
    work: Gpr,
) -> Result<(), CompileError> {
    // Reorder FPSR bits to x86 priority, isolate the first, then restore the
    // FPSR layout: invalid, denormal, divide, overflow, underflow, precision.
    jit!(writer;
        and W(work.index()), W(active.index()), #0x1e;
        lsl W(work.index()), W(work.index()), #1;
        bfi W(work.index()), W(active.index()), #0, #1;
        lsr W(active.index()), W(active.index()), #7;
        bfi W(work.index()), W(active.index()), #1, #1;
        neg W(active.index()), W(work.index());
        and W(active.index()), W(active.index()), W(work.index());
        and W(work.index()), W(active.index()), #0x3c;
        lsr W(work.index()), W(work.index()), #1;
        bfi W(work.index()), W(active.index()), #0, #1;
        lsr W(active.index()), W(active.index()), #1;
        bfi W(work.index()), W(active.index()), #7, #1;
        mov W(active.index()), W(work.index());
        msr S3_3_C4_C4_1, X(active.index())
    )?;
    Ok(())
}

fn upper_lanes_zero(superblock: &SuperBlock, value: ValueId, required: FpSize) -> bool {
    upper_lanes_zero_bounded(superblock, value, required, 16)
}

fn upper_lanes_zero_bounded(
    superblock: &SuperBlock,
    mut value: ValueId,
    mut required: FpSize,
    mut depth: u8,
) -> bool {
    loop {
        if depth == 0 {
            return false;
        }
        depth -= 1;
        value = superblock.resolve_alias(value).unwrap_or(value);
        let Some((inst, result)) = superblock.defining_instruction(value) else {
            return false;
        };
        if result != 0 {
            return false;
        }
        let Some(instruction) = superblock.instruction(inst) else {
            return false;
        };
        let fits = |op_size: FpSize, req: FpSize| op_size == FpSize::F32 || req == FpSize::F64;
        match instruction.opcode() {
            Opcode::VectorZero => return true,
            Opcode::LoadMem => {
                let Some(operand) = MemoryOperand::decode(instruction.aux()) else {
                    return false;
                };
                let Some(access) = superblock.memory_access(operand.access()) else {
                    return false;
                };
                return match access.size() {
                    AccessSize::Dword => true,
                    AccessSize::Qword => required == FpSize::F64,
                    _ => false,
                };
            }
            Opcode::ScalarToVector | Opcode::VectorMoveScalar => {
                let Some(element) = ElementSize::decode(instruction.aux()) else {
                    return false;
                };
                return match element {
                    ElementSize::I32 => true,
                    ElementSize::I64 => required == FpSize::F64,
                    _ => false,
                };
            }
            Opcode::VectorSignedToFp => {
                let Some(target) = FpSize::decode(instruction.aux()) else {
                    return false;
                };
                if target == FpSize::F64 && required != FpSize::F64 {
                    return false;
                }
                required = FpSize::F32;
            }
            Opcode::ScalarSignedToFp | Opcode::ScalarFpSqrt | Opcode::ScalarFpConvert => {
                let Some(size) = FpSize::decode(instruction.aux()) else {
                    return false;
                };
                if !fits(size, required) {
                    return false;
                }
            }
            Opcode::ScalarFpEstimate => {}
            Opcode::ScalarFpRound => {
                let Some(op) = FpRoundOp::decode(instruction.aux()) else {
                    return false;
                };
                if !fits(op.size(), required) {
                    return false;
                }
            }
            Opcode::ScalarFpFma => {
                let Some(op) = FpFmaOp::decode(instruction.aux()) else {
                    return false;
                };
                if !fits(op.size(), required) {
                    return false;
                }
            }
            Opcode::VectorFpBinary => {
                let Some(op) = FpBinaryOp::decode(instruction.aux()) else {
                    return false;
                };
                if op.form() != FpBinaryForm::Scalar || !fits(op.size(), required) {
                    return false;
                }
            }
            Opcode::And => {
                let Some(&[lhs, rhs]) = superblock.operands(inst) else {
                    return false;
                };
                return upper_lanes_zero_bounded(superblock, lhs, required, depth)
                    || upper_lanes_zero_bounded(superblock, rhs, required, depth);
            }
            Opcode::AndNot => {
                let Some(&[_, rhs]) = superblock.operands(inst) else {
                    return false;
                };
                value = rhs;
                continue;
            }
            _ => return false,
        }
        let Some(merge) = superblock
            .operands(inst)
            .and_then(|operands| operands.first())
            .copied()
        else {
            return false;
        };
        value = merge;
    }
}

fn emit_signed_to_fp(
    writer: &mut CodeWriter<'_>,
    width: Width,
    size: FpSize,
    dst: VectorRegister,
    input: Gpr,
) -> Result<(), CompileError> {
    match (width, size) {
        (Width::W32, FpSize::F32) => jit!(writer;
            scvtf S(dst.index()), W(input.index())
        )?,
        (Width::W32, FpSize::F64) => jit!(writer;
            scvtf D(dst.index()), W(input.index())
        )?,
        (Width::X64, FpSize::F32) => jit!(writer;
            scvtf S(dst.index()), X(input.index())
        )?,
        (Width::X64, FpSize::F64) => jit!(writer;
            scvtf D(dst.index()), X(input.index())
        )?,
    }
    Ok(())
}

#[derive(Copy, Clone)]
enum RoundForm {
    Packed,
    Scalar,
}

#[derive(Copy, Clone)]
enum RoundInstruction {
    NearestEven,
    TowardNegative,
    TowardPositive,
    TowardZero,
    Current,
    Exact,
}

fn emit_fpcr_rounding(
    writer: &mut CodeWriter<'_>,
    saved: Gpr,
    configured: Gpr,
    mode: FpRoundMode,
) -> Result<(), CompileError> {
    jit!(writer;
        mrs X(saved.index()), S3_3_C4_C4_0;
        bic X(configured.index()), X(saved.index()), #0xc0_0000_i64
    )?;
    match mode {
        FpRoundMode::NearestEven => {}
        FpRoundMode::TowardNegative => jit!(writer;
            orr X(configured.index()), X(configured.index()), #0x80_0000_i64
        )?,
        FpRoundMode::TowardPositive => jit!(writer;
            orr X(configured.index()), X(configured.index()), #0x40_0000_i64
        )?,
        FpRoundMode::TowardZero => jit!(writer;
            orr X(configured.index()), X(configured.index()), #0xc0_0000_i64
        )?,
        FpRoundMode::Current => unreachable!("current rounding does not rewrite FPCR"),
    }
    jit!(writer; msr S3_3_C4_C4_0, X(configured.index()))?;
    Ok(())
}

fn emit_round(
    writer: &mut CodeWriter<'_>,
    form: RoundForm,
    size: FpSize,
    instruction: RoundInstruction,
    dst: VectorRegister,
    input: VectorRegister,
) -> Result<(), CompileError> {
    macro_rules! scalar {
        ($mnemonic:ident) => {
            match size {
                FpSize::F32 => jit!(writer;
                    $mnemonic S(dst.index()), S(input.index())
                )?,
                FpSize::F64 => jit!(writer;
                    $mnemonic D(dst.index()), D(input.index())
                )?,
            }
        };
    }
    macro_rules! packed {
        ($mnemonic:ident) => {
            match size {
                FpSize::F32 => jit!(writer;
                    $mnemonic V(dst.index()).s4, V(input.index()).s4
                )?,
                FpSize::F64 => jit!(writer;
                    $mnemonic V(dst.index()).d2, V(input.index()).d2
                )?,
            }
        };
    }
    macro_rules! select {
        ($mnemonic:ident) => {
            match form {
                RoundForm::Packed => packed!($mnemonic),
                RoundForm::Scalar => scalar!($mnemonic),
            }
        };
    }

    match instruction {
        RoundInstruction::NearestEven => select!(frintn),
        RoundInstruction::TowardNegative => select!(frintm),
        RoundInstruction::TowardPositive => select!(frintp),
        RoundInstruction::TowardZero => select!(frintz),
        RoundInstruction::Current => select!(frinti),
        RoundInstruction::Exact => select!(frintx),
    }
    Ok(())
}

fn emit_sized_round(
    writer: &mut CodeWriter<'_>,
    operation: FpToIntOp,
    width: Width,
    dst: VectorRegister,
    src: VectorRegister,
) -> Result<(), CompileError> {
    match (width, operation.size(), operation.rounding()) {
        (Width::W32, FpSize::F32, FpRoundingMode::Current) => {
            jit!(writer; frint32x S(dst.index()), S(src.index()))?
        }
        (Width::W32, FpSize::F32, FpRoundingMode::TowardZero) => {
            jit!(writer; frint32z S(dst.index()), S(src.index()))?
        }
        (Width::W32, FpSize::F64, FpRoundingMode::Current) => {
            jit!(writer; frint32x D(dst.index()), D(src.index()))?
        }
        (Width::W32, FpSize::F64, FpRoundingMode::TowardZero) => {
            jit!(writer; frint32z D(dst.index()), D(src.index()))?
        }
        (Width::X64, FpSize::F32, FpRoundingMode::Current) => {
            jit!(writer; frint64x S(dst.index()), S(src.index()))?
        }
        (Width::X64, FpSize::F32, FpRoundingMode::TowardZero) => {
            jit!(writer; frint64z S(dst.index()), S(src.index()))?
        }
        (Width::X64, FpSize::F64, FpRoundingMode::Current) => {
            jit!(writer; frint64x D(dst.index()), D(src.index()))?
        }
        (Width::X64, FpSize::F64, FpRoundingMode::TowardZero) => {
            jit!(writer; frint64z D(dst.index()), D(src.index()))?
        }
    }
    Ok(())
}

fn emit_current_round(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    dst: VectorRegister,
    src: VectorRegister,
) -> Result<(), CompileError> {
    match size {
        FpSize::F32 => jit!(writer; frintx S(dst.index()), S(src.index()))?,
        FpSize::F64 => jit!(writer; frintx D(dst.index()), D(src.index()))?,
    }
    Ok(())
}

fn emit_fp_to_signed(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    width: Width,
    dst: crate::Gpr,
    src: VectorRegister,
) -> Result<(), CompileError> {
    match (width, size) {
        (Width::W32, FpSize::F32) => jit!(writer; fcvtzs W(dst.index()), S(src.index()))?,
        (Width::W32, FpSize::F64) => jit!(writer; fcvtzs W(dst.index()), D(src.index()))?,
        (Width::X64, FpSize::F32) => jit!(writer; fcvtzs X(dst.index()), S(src.index()))?,
        (Width::X64, FpSize::F64) => jit!(writer; fcvtzs X(dst.index()), D(src.index()))?,
    }
    Ok(())
}

fn emit_bits_to_fp(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    dst: VectorRegister,
    src: crate::Gpr,
) -> Result<(), CompileError> {
    match size {
        FpSize::F32 => jit!(writer; fmov S(dst.index()), W(src.index()))?,
        FpSize::F64 => jit!(writer; fmov D(dst.index()), X(src.index()))?,
    }
    Ok(())
}

fn emit_compare(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    kind: FpCompareKind,
    lhs: VectorRegister,
    rhs: VectorRegister,
) -> Result<(), CompileError> {
    match (size, kind) {
        (FpSize::F32, FpCompareKind::Quiet) => jit!(writer; fcmp S(lhs.index()), S(rhs.index()))?,
        (FpSize::F64, FpCompareKind::Quiet) => jit!(writer; fcmp D(lhs.index()), D(rhs.index()))?,
        (FpSize::F32, FpCompareKind::Signaling) => {
            jit!(writer; fcmpe S(lhs.index()), S(rhs.index()))?
        }
        (FpSize::F64, FpCompareKind::Signaling) => {
            jit!(writer; fcmpe D(lhs.index()), D(rhs.index()))?
        }
    }
    Ok(())
}

macro_rules! relation_mask {
    ($writer:expr, $relation:expr, $register:ident, $zero:ident, $dst:expr) => {
        match $relation {
            FpRelation::Oeq => jit!($writer; csetm $register($dst), eq)?,
            FpRelation::Olt => jit!($writer; csetm $register($dst), lo)?,
            FpRelation::Ole => jit!($writer; csetm $register($dst), ls)?,
            FpRelation::Uno => jit!($writer; csetm $register($dst), vs)?,
            FpRelation::Une => jit!($writer; csetm $register($dst), ne)?,
            FpRelation::Uge => jit!($writer; csetm $register($dst), hs)?,
            FpRelation::Ugt => jit!($writer; csetm $register($dst), hi)?,
            FpRelation::Ord => jit!($writer; csetm $register($dst), vc)?,
            FpRelation::Ueq => jit!($writer;
                csetm $register($dst), eq;
                csinv $register($dst), $register($dst), $zero, vc
            )?,
            FpRelation::Ult => jit!($writer; csetm $register($dst), lt)?,
            FpRelation::Ule => jit!($writer; csetm $register($dst), le)?,
            FpRelation::False => jit!($writer; mov $register($dst), $zero)?,
            FpRelation::One => jit!($writer;
                csetm $register($dst), ne;
                csel $register($dst), $register($dst), $zero, vc
            )?,
            FpRelation::Oge => jit!($writer; csetm $register($dst), ge)?,
            FpRelation::Ogt => jit!($writer; csetm $register($dst), gt)?,
            FpRelation::True => jit!($writer; mvn $register($dst), $zero)?,
        }
    };
}

fn emit_relation_mask(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    relation: FpRelation,
    dst: Gpr,
) -> Result<(), CompileError> {
    match size {
        FpSize::F32 => relation_mask!(writer, relation, W, WZR, dst.index()),
        FpSize::F64 => relation_mask!(writer, relation, X, XZR, dst.index()),
    }
    Ok(())
}

fn emit_signaling_nan_status(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    operands: [VectorRegister; 2],
    vectors: [VectorRegister; 2],
    gprs: [Gpr; 2],
) -> Result<(), CompileError> {
    let [lhs, rhs] = operands;
    let [ordered, work] = vectors;
    let [active, status] = gprs;
    match size {
        FpSize::F32 => jit!(writer;
            fcmeq V(ordered.index()).s4, V(lhs.index()).s4, V(lhs.index()).s4;
            fcmeq V(work.index()).s4, V(rhs.index()).s4, V(rhs.index()).s4
        )?,
        FpSize::F64 => jit!(writer;
            fcmeq V(ordered.index()).d2, V(lhs.index()).d2, V(lhs.index()).d2;
            fcmeq V(work.index()).d2, V(rhs.index()).d2, V(rhs.index()).d2
        )?,
    }
    jit!(writer;
        and V(ordered.index()).b16, V(ordered.index()).b16, V(work.index()).b16;
        not V(ordered.index()).b16, V(ordered.index()).b16;
        umaxv V(ordered.index()).b[0], V(ordered.index()).b16;
        umov W(active.index()), V(ordered.index()).b[0];
        and W(active.index()), W(active.index()), #1;
        mrs X(status.index()), S3_3_C4_C4_1;
        orr W(status.index()), W(status.index()), W(active.index());
        msr S3_3_C4_C4_1, X(status.index())
    )?;
    Ok(())
}

// Raises the invalid-operation status when an operand lane is a signaling NaN.
// Each operand is reduced into `active` on its own, so the sequence needs two
// vector scratch registers, the ARM64EC budget.
fn emit_quiet_nan_status(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    observe_denormals: bool,
    operands: [VectorRegister; 2],
    vectors: [VectorRegister; 2],
    gprs: [Gpr; 3],
) -> Result<(), CompileError> {
    let [bits, current] = vectors;
    let [constant, active, status] = gprs;
    emit_constant(writer, Width::W32, active, 0)?;
    for operand in operands {
        // A lane is a NaN when its shifted magnitude exceeds the infinity
        // pattern, and signaling when its quiet bit, moved to the sign, is
        // clear.
        match size {
            FpSize::F32 => {
                emit_constant(writer, Width::W32, constant, 0xff00_0000_u32 as i32 as i64)?;
                jit!(writer;
                    dup V(current.index()).s4, W(constant.index());
                    shl V(bits.index()).s4, V(operand.index()).s4, #1;
                    cmhi V(current.index()).s4, V(bits.index()).s4, V(current.index()).s4;
                    shl V(bits.index()).s4, V(operand.index()).s4, #9;
                    sshr V(bits.index()).s4, V(bits.index()).s4, #31
                )?;
            }
            FpSize::F64 => {
                emit_constant(
                    writer,
                    Width::X64,
                    constant,
                    0xffe0_0000_0000_0000_u64 as i64,
                )?;
                jit!(writer;
                    dup V(current.index()).d2, X(constant.index());
                    shl V(bits.index()).d2, V(operand.index()).d2, #1;
                    cmhi V(current.index()).d2, V(bits.index()).d2, V(current.index()).d2;
                    shl V(bits.index()).d2, V(operand.index()).d2, #12;
                    sshr V(bits.index()).d2, V(bits.index()).d2, #63
                )?;
            }
        }
        jit!(writer;
            bic V(current.index()).b16, V(current.index()).b16, V(bits.index()).b16;
            umaxv V(current.index()).b[0], V(current.index()).b16;
            umov W(status.index()), V(current.index()).b[0];
            orr W(active.index()), W(active.index()), W(status.index())
        )?;
    }
    if observe_denormals {
        match size {
            FpSize::F32 => jit!(writer;
                fcmeq V(bits.index()).s4, V(operands[0].index()).s4, V(operands[0].index()).s4;
                fcmeq V(current.index()).s4, V(operands[1].index()).s4, V(operands[1].index()).s4
            )?,
            FpSize::F64 => jit!(writer;
                fcmeq V(bits.index()).d2, V(operands[0].index()).d2, V(operands[0].index()).d2;
                fcmeq V(current.index()).d2, V(operands[1].index()).d2, V(operands[1].index()).d2
            )?,
        }
    }
    jit!(writer;
        and W(active.index()), W(active.index()), #1;
        mrs X(status.index()), S3_3_C4_C4_1;
        orr W(status.index()), W(status.index()), W(active.index());
        msr S3_3_C4_C4_1, X(status.index())
    )?;
    Ok(())
}

fn merge_compare_status(
    writer: &mut CodeWriter<'_>,
    status: Gpr,
    current: Gpr,
    prior: Gpr,
) -> Result<(), CompileError> {
    jit!(writer;
        mrs X(status.index()), S3_3_C4_C4_1;
        and W(current.index()), W(current.index()), #1;
        bfi W(status.index()), W(current.index()), #0, #1;
        orr W(status.index()), W(status.index()), W(prior.index());
        msr S3_3_C4_C4_1, X(status.index())
    )?;
    Ok(())
}

fn emit_vector_relation(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    relation: FpRelation,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
    work: VectorRegister,
) -> Result<(), CompileError> {
    match relation {
        FpRelation::Oeq => emit_vector_eq(writer, size, dst, lhs, rhs)?,
        FpRelation::Olt => emit_vector_gt(writer, size, dst, rhs, lhs)?,
        FpRelation::Ole => emit_vector_ge(writer, size, dst, rhs, lhs)?,
        FpRelation::Uno | FpRelation::Ord => {
            emit_vector_ge(writer, size, work, lhs, rhs)?;
            emit_vector_gt(writer, size, dst, rhs, lhs)?;
            jit!(writer;
                orr V(dst.index()).b16, V(work.index()).b16, V(dst.index()).b16
            )?;
            if relation == FpRelation::Uno {
                jit!(writer; not V(dst.index()).b16, V(dst.index()).b16)?;
            }
        }
        FpRelation::Une => {
            emit_vector_eq(writer, size, dst, lhs, rhs)?;
            jit!(writer; not V(dst.index()).b16, V(dst.index()).b16)?;
        }
        FpRelation::Uge => {
            emit_vector_gt(writer, size, dst, rhs, lhs)?;
            jit!(writer; not V(dst.index()).b16, V(dst.index()).b16)?;
        }
        FpRelation::Ugt => {
            emit_vector_ge(writer, size, dst, rhs, lhs)?;
            jit!(writer; not V(dst.index()).b16, V(dst.index()).b16)?;
        }
        FpRelation::Ueq | FpRelation::One => {
            emit_vector_gt(writer, size, work, lhs, rhs)?;
            emit_vector_gt(writer, size, dst, rhs, lhs)?;
            jit!(writer;
                orr V(dst.index()).b16, V(work.index()).b16, V(dst.index()).b16
            )?;
            if relation == FpRelation::Ueq {
                jit!(writer; not V(dst.index()).b16, V(dst.index()).b16)?;
            }
        }
        FpRelation::Ult => {
            emit_vector_ge(writer, size, dst, lhs, rhs)?;
            jit!(writer; not V(dst.index()).b16, V(dst.index()).b16)?;
        }
        FpRelation::Ule => {
            emit_vector_gt(writer, size, dst, lhs, rhs)?;
            jit!(writer; not V(dst.index()).b16, V(dst.index()).b16)?;
        }
        FpRelation::False => jit!(writer; movi V(dst.index()).b16, #0)?,
        FpRelation::Oge => emit_vector_ge(writer, size, dst, lhs, rhs)?,
        FpRelation::Ogt => emit_vector_gt(writer, size, dst, lhs, rhs)?,
        FpRelation::True => jit!(writer; movi V(dst.index()).b16, #0xff)?,
    }
    Ok(())
}

fn emit_vector_eq(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
) -> Result<(), CompileError> {
    match size {
        FpSize::F32 => jit!(writer; fcmeq V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4)?,
        FpSize::F64 => jit!(writer; fcmeq V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2)?,
    }
    Ok(())
}

fn emit_vector_gt(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
) -> Result<(), CompileError> {
    match size {
        FpSize::F32 => jit!(writer; fcmgt V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4)?,
        FpSize::F64 => jit!(writer; fcmgt V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2)?,
    }
    Ok(())
}

fn emit_vector_ge(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
) -> Result<(), CompileError> {
    match size {
        FpSize::F32 => jit!(writer; fcmge V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4)?,
        FpSize::F64 => jit!(writer; fcmge V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2)?,
    }
    Ok(())
}

fn emit_valid_or_indefinite(
    writer: &mut CodeWriter<'_>,
    width: Width,
    result: crate::Gpr,
    indefinite: crate::Gpr,
) -> Result<(), CompileError> {
    match width {
        Width::W32 => jit!(writer;
            csel W(result.index()), W(result.index()), W(indefinite.index()), gt
        )?,
        Width::X64 => jit!(writer;
            csel X(result.index()), X(result.index()), X(indefinite.index()), gt
        )?,
    }
    Ok(())
}

fn emit_indefinite_if_invalid(
    writer: &mut CodeWriter<'_>,
    result: crate::Gpr,
    status: crate::Gpr,
) -> Result<(), CompileError> {
    let valid = writer.pos();
    writer.emit_word(enc::tbz(0, 0, u32::from(status.index()), 0))?;
    emit_constant(writer, Width::W32, result, signed_indefinite(Width::W32))?;
    patch_relocation(writer, valid, writer.pos(), BranchRelocKind::Tbz14)?;
    Ok(())
}

fn emit_dot(
    writer: &mut CodeWriter<'_>,
    operation: FpDotOp,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
    scratch: Option<VectorRegister>,
    exact: bool,
) -> Result<(), CompileError> {
    let (lane_count, lane_mask) = match operation.size() {
        FpSize::F32 => (4_u8, 0x0f),
        FpSize::F64 => (2_u8, 0x03),
    };
    let source_mask = (operation.mask() >> 4) & lane_mask;
    let destination_mask = operation.mask() & lane_mask;
    let mut multiplicand = lhs;
    let mut multiplier = rhs;

    if source_mask != lane_mask {
        let masked = scratch.ok_or_else(CompileError::insufficient_scratch)?;
        jit!(writer;
            eor V(masked.index()).b16, V(masked.index()).b16, V(masked.index()).b16
        )?;
        for lane in 0..lane_count {
            if source_mask & (1 << lane) != 0 {
                emit_vector_lane_copy(writer, operation.size(), masked, lane, lhs, lane)?;
            }
        }
        multiplicand = masked;
        if exact {
            jit!(writer;
                eor V(dst.index()).b16, V(dst.index()).b16, V(dst.index()).b16
            )?;
            for lane in 0..lane_count {
                if source_mask & (1 << lane) != 0 {
                    emit_vector_lane_copy(writer, operation.size(), dst, lane, rhs, lane)?;
                }
            }
            multiplier = dst;
        }
    }

    match operation.size() {
        FpSize::F32 => jit!(writer;
            fmul V(dst.index()).s4, V(multiplicand.index()).s4, V(multiplier.index()).s4;
            faddp V(dst.index()).s4, V(dst.index()).s4, V(dst.index()).s4;
            faddp V(dst.index()).s4, V(dst.index()).s4, V(dst.index()).s4
        )?,
        FpSize::F64 => jit!(writer;
            fmul V(dst.index()).d2, V(multiplicand.index()).d2, V(multiplier.index()).d2;
            faddp V(dst.index()).d2, V(dst.index()).d2, V(dst.index()).d2
        )?,
    }

    if destination_mask == lane_mask {
        return Ok(());
    }
    let work = scratch.ok_or_else(CompileError::insufficient_scratch)?;
    let selected = destination_mask.count_ones();
    let omitted = u32::from(lane_count) - selected;
    if selected < omitted {
        emit_move(writer, work, dst)?;
        jit!(writer;
            eor V(dst.index()).b16, V(dst.index()).b16, V(dst.index()).b16
        )?;
        for lane in 0..lane_count {
            if destination_mask & (1 << lane) != 0 {
                emit_vector_lane_copy(writer, operation.size(), dst, lane, work, 0)?;
            }
        }
    } else {
        jit!(writer;
            eor V(work.index()).b16, V(work.index()).b16, V(work.index()).b16
        )?;
        for lane in 0..lane_count {
            if destination_mask & (1 << lane) == 0 {
                emit_vector_lane_copy(writer, operation.size(), dst, lane, work, 0)?;
            }
        }
    }
    Ok(())
}

fn emit_vector_lane_copy(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    dst: VectorRegister,
    destination: u8,
    src: VectorRegister,
    source: u8,
) -> Result<(), CompileError> {
    match size {
        FpSize::F32 => jit!(writer;
            ins V(dst.index()).s4[destination], V(src.index()).s4[source]
        )?,
        FpSize::F64 => jit!(writer;
            ins V(dst.index()).d2[destination], V(src.index()).d2[source]
        )?,
    }
    Ok(())
}

const fn signed_limit_bits(size: FpSize, width: Width) -> i64 {
    match (size, width) {
        (FpSize::F32, Width::W32) => 0x4f00_0000,
        (FpSize::F32, Width::X64) => 0x5f00_0000,
        (FpSize::F64, Width::W32) => 0x41e0_0000_0000_0000,
        (FpSize::F64, Width::X64) => 0x43e0_0000_0000_0000,
    }
}

const fn signed_indefinite(width: Width) -> i64 {
    match width {
        Width::W32 => i32::MIN as i64,
        Width::X64 => i64::MIN,
    }
}

fn emit_packed(
    writer: &mut CodeWriter<'_>,
    operation: FpBinaryOp,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
) -> Result<(), CompileError> {
    match (operation.kind(), operation.size()) {
        (FpBinaryKind::Add, FpSize::F32) => jit!(writer;
            fadd V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
        )?,
        (FpBinaryKind::Add, FpSize::F64) => jit!(writer;
            fadd V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
        )?,
        (FpBinaryKind::Sub, FpSize::F32) => jit!(writer;
            fsub V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
        )?,
        (FpBinaryKind::Sub, FpSize::F64) => jit!(writer;
            fsub V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
        )?,
        (FpBinaryKind::Mul, FpSize::F32) => jit!(writer;
            fmul V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
        )?,
        (FpBinaryKind::Mul, FpSize::F64) => jit!(writer;
            fmul V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
        )?,
        (FpBinaryKind::Div, FpSize::F32) => jit!(writer;
            fdiv V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
        )?,
        (FpBinaryKind::Div, FpSize::F64) => jit!(writer;
            fdiv V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
        )?,
        (FpBinaryKind::Min, FpSize::F32) => jit!(writer;
            fmin V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
        )?,
        (FpBinaryKind::Min, FpSize::F64) => jit!(writer;
            fmin V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
        )?,
        (FpBinaryKind::Max, FpSize::F32) => jit!(writer;
            fmax V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
        )?,
        (FpBinaryKind::Max, FpSize::F64) => jit!(writer;
            fmax V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
        )?,
    }
    Ok(())
}

fn fma_can_write(
    kind: FpFmaKind,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
    addend: VectorRegister,
) -> bool {
    let clobbers_product = dst == lhs || dst == rhs;
    match kind {
        FpFmaKind::MulAdd | FpFmaKind::NegMulAdd | FpFmaKind::MulAddSub | FpFmaKind::MulSubAdd => {
            dst == addend || !clobbers_product
        }
        FpFmaKind::MulSub | FpFmaKind::NegMulSub => !clobbers_product,
    }
}

fn fp_even_sign_mask<B: StateBindings>(bindings: &B, size: FpSize) -> Option<i64> {
    let kind = match size {
        FpSize::F32 => VectorConstantKind::Fp32EvenSignMask,
        FpSize::F64 => VectorConstantKind::Fp64EvenSignMask,
    };
    let offset = bindings.vector_constant(kind)?.get();
    (offset % 16 == 0 && offset / 16 <= 4_095).then_some(i64::from(offset))
}

fn emit_vector_fma(
    writer: &mut CodeWriter<'_>,
    operation: FpFmaOp,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
    addend: VectorRegister,
    sign_mask: Option<(VectorRegister, Gpr, i64)>,
    broadcast_lane: Option<u8>,
) -> Result<(), CompileError> {
    if let Some((mask, base, offset)) = sign_mask {
        jit!(writer; ldr Q(mask.index()), [X(base.index()), #offset])?;
        if operation.kind() == FpFmaKind::MulSubAdd {
            match operation.size() {
                FpSize::F32 => jit!(writer; rev64 V(mask.index()).s4, V(mask.index()).s4)?,
                FpSize::F64 => jit!(writer;
                    ext V(mask.index()).b16, V(mask.index()).b16, V(mask.index()).b16, #8
                )?,
            }
        }
        jit!(writer;
            eor V(dst.index()).b16, V(addend.index()).b16, V(mask.index()).b16
        )?;
        if let Some(lane) = broadcast_lane {
            let sz = u32::from(operation.size() == FpSize::F64);
            writer.emit_word(enc::fmla_elem(
                1,
                sz,
                dst.index().into(),
                lhs.index().into(),
                rhs.index().into(),
                u32::from(lane),
            ))?;
            return Ok(());
        }
        match operation.size() {
            FpSize::F32 => {
                jit!(writer; fmla V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4)?
            }
            FpSize::F64 => {
                jit!(writer; fmla V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2)?
            }
        }
        return Ok(());
    }

    let negative_addend = matches!(operation.kind(), FpFmaKind::MulSub | FpFmaKind::NegMulSub);
    if negative_addend {
        match operation.size() {
            FpSize::F32 => jit!(writer; fneg V(dst.index()).s4, V(addend.index()).s4)?,
            FpSize::F64 => jit!(writer; fneg V(dst.index()).d2, V(addend.index()).d2)?,
        }
    } else if dst != addend {
        emit_move(writer, dst, addend)?;
    }

    let subtract_product = matches!(
        operation.kind(),
        FpFmaKind::NegMulAdd | FpFmaKind::NegMulSub
    );
    if let Some(lane) = broadcast_lane {
        let sz = u32::from(operation.size() == FpSize::F64);
        let word = if subtract_product {
            enc::fmls_elem(
                1,
                sz,
                dst.index().into(),
                lhs.index().into(),
                rhs.index().into(),
                u32::from(lane),
            )
        } else {
            enc::fmla_elem(
                1,
                sz,
                dst.index().into(),
                lhs.index().into(),
                rhs.index().into(),
                u32::from(lane),
            )
        };
        writer.emit_word(word)?;
        return Ok(());
    }
    match (operation.size(), subtract_product) {
        (FpSize::F32, false) => {
            jit!(writer; fmla V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4)?
        }
        (FpSize::F64, false) => {
            jit!(writer; fmla V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2)?
        }
        (FpSize::F32, true) => {
            jit!(writer; fmls V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4)?
        }
        (FpSize::F64, true) => {
            jit!(writer; fmls V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2)?
        }
    }
    Ok(())
}

fn emit_scalar_fma(
    writer: &mut CodeWriter<'_>,
    operation: FpFmaOp,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
    addend: VectorRegister,
) -> Result<(), CompileError> {
    match (operation.size(), operation.kind()) {
        (FpSize::F32, FpFmaKind::MulAdd) => {
            jit!(writer; fmadd S(dst.index()), S(lhs.index()), S(rhs.index()), S(addend.index()))?
        }
        (FpSize::F64, FpFmaKind::MulAdd) => {
            jit!(writer; fmadd D(dst.index()), D(lhs.index()), D(rhs.index()), D(addend.index()))?
        }
        (FpSize::F32, FpFmaKind::MulSub) => {
            jit!(writer; fnmsub S(dst.index()), S(lhs.index()), S(rhs.index()), S(addend.index()))?
        }
        (FpSize::F64, FpFmaKind::MulSub) => {
            jit!(writer; fnmsub D(dst.index()), D(lhs.index()), D(rhs.index()), D(addend.index()))?
        }
        (FpSize::F32, FpFmaKind::NegMulAdd) => {
            jit!(writer; fmsub S(dst.index()), S(lhs.index()), S(rhs.index()), S(addend.index()))?
        }
        (FpSize::F64, FpFmaKind::NegMulAdd) => {
            jit!(writer; fmsub D(dst.index()), D(lhs.index()), D(rhs.index()), D(addend.index()))?
        }
        (FpSize::F32, FpFmaKind::NegMulSub) => {
            jit!(writer; fnmadd S(dst.index()), S(lhs.index()), S(rhs.index()), S(addend.index()))?
        }
        (FpSize::F64, FpFmaKind::NegMulSub) => {
            jit!(writer; fnmadd D(dst.index()), D(lhs.index()), D(rhs.index()), D(addend.index()))?
        }
        (FpSize::F32 | FpSize::F64, FpFmaKind::MulAddSub | FpFmaKind::MulSubAdd) => {
            unreachable!("alternating FMA is packed-only")
        }
    }
    Ok(())
}

fn emit_packed_select(
    writer: &mut CodeWriter<'_>,
    operation: FpBinaryOp,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
    mask: VectorRegister,
) -> Result<(), CompileError> {
    match (operation.kind(), operation.size()) {
        (FpBinaryKind::Min, FpSize::F32) => jit!(writer;
            fcmgt V(mask.index()).s4, V(rhs.index()).s4, V(lhs.index()).s4
        )?,
        (FpBinaryKind::Min, FpSize::F64) => jit!(writer;
            fcmgt V(mask.index()).d2, V(rhs.index()).d2, V(lhs.index()).d2
        )?,
        (FpBinaryKind::Max, FpSize::F32) => jit!(writer;
            fcmgt V(mask.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
        )?,
        (FpBinaryKind::Max, FpSize::F64) => jit!(writer;
            fcmgt V(mask.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
        )?,
        _ => unreachable!("packed source-biased selection requires min or max"),
    }
    if dst == lhs {
        jit!(writer; bif V(dst.index()).b16, V(rhs.index()).b16, V(mask.index()).b16)?;
    } else if dst == rhs {
        jit!(writer; bit V(dst.index()).b16, V(lhs.index()).b16, V(mask.index()).b16)?;
    } else {
        emit_move(writer, dst, lhs)?;
        jit!(writer; bif V(dst.index()).b16, V(rhs.index()).b16, V(mask.index()).b16)?;
    }
    Ok(())
}

fn emit_scalar(
    writer: &mut CodeWriter<'_>,
    operation: FpBinaryOp,
    dst: VectorRegister,
    lhs: VectorRegister,
    rhs: VectorRegister,
    afp: bool,
) -> Result<(), CompileError> {
    match (operation.kind(), operation.size()) {
        (FpBinaryKind::Add, FpSize::F32) => jit!(writer;
            fadd S(dst.index()), S(lhs.index()), S(rhs.index())
        )?,
        (FpBinaryKind::Add, FpSize::F64) => jit!(writer;
            fadd D(dst.index()), D(lhs.index()), D(rhs.index())
        )?,
        (FpBinaryKind::Sub, FpSize::F32) => jit!(writer;
            fsub S(dst.index()), S(lhs.index()), S(rhs.index())
        )?,
        (FpBinaryKind::Sub, FpSize::F64) => jit!(writer;
            fsub D(dst.index()), D(lhs.index()), D(rhs.index())
        )?,
        (FpBinaryKind::Mul, FpSize::F32) => jit!(writer;
            fmul S(dst.index()), S(lhs.index()), S(rhs.index())
        )?,
        (FpBinaryKind::Mul, FpSize::F64) => jit!(writer;
            fmul D(dst.index()), D(lhs.index()), D(rhs.index())
        )?,
        (FpBinaryKind::Div, FpSize::F32) => jit!(writer;
            fdiv S(dst.index()), S(lhs.index()), S(rhs.index())
        )?,
        (FpBinaryKind::Div, FpSize::F64) => jit!(writer;
            fdiv D(dst.index()), D(lhs.index()), D(rhs.index())
        )?,
        (FpBinaryKind::Min, FpSize::F32) if afp => jit!(writer;
            fmin S(dst.index()), S(lhs.index()), S(rhs.index())
        )?,
        (FpBinaryKind::Min, FpSize::F64) if afp => jit!(writer;
            fmin D(dst.index()), D(lhs.index()), D(rhs.index())
        )?,
        (FpBinaryKind::Max, FpSize::F32) if afp => jit!(writer;
            fmax S(dst.index()), S(lhs.index()), S(rhs.index())
        )?,
        (FpBinaryKind::Max, FpSize::F64) if afp => jit!(writer;
            fmax D(dst.index()), D(lhs.index()), D(rhs.index())
        )?,
        (FpBinaryKind::Min, FpSize::F32) => jit!(writer;
            fcmp S(lhs.index()), S(rhs.index());
            fcsel S(dst.index()), S(lhs.index()), S(rhs.index()), mi
        )?,
        (FpBinaryKind::Min, FpSize::F64) => jit!(writer;
            fcmp D(lhs.index()), D(rhs.index());
            fcsel D(dst.index()), D(lhs.index()), D(rhs.index()), mi
        )?,
        (FpBinaryKind::Max, FpSize::F32) => jit!(writer;
            fcmp S(lhs.index()), S(rhs.index());
            fcsel S(dst.index()), S(lhs.index()), S(rhs.index()), gt
        )?,
        (FpBinaryKind::Max, FpSize::F64) => jit!(writer;
            fcmp D(lhs.index()), D(rhs.index());
            fcsel D(dst.index()), D(lhs.index()), D(rhs.index()), gt
        )?,
    }
    Ok(())
}

fn emit_packed_sqrt(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    dst: VectorRegister,
    input: VectorRegister,
) -> Result<(), CompileError> {
    match size {
        FpSize::F32 => jit!(writer;
            fsqrt V(dst.index()).s4, V(input.index()).s4
        )?,
        FpSize::F64 => jit!(writer;
            fsqrt V(dst.index()).d2, V(input.index()).d2
        )?,
    }
    Ok(())
}

fn emit_vector_estimate(
    writer: &mut CodeWriter<'_>,
    kind: FpEstimateKind,
    dst: VectorRegister,
    input: VectorRegister,
    step: Option<VectorRegister>,
) -> Result<(), CompileError> {
    match (kind, step) {
        (FpEstimateKind::Reciprocal, None) => {
            jit!(writer; frecpe V(dst.index()).s4, V(input.index()).s4)?;
        }
        (FpEstimateKind::Reciprocal, Some(step)) => {
            jit!(writer;
                frecpe V(step.index()).s4, V(input.index()).s4;
                frecps V(dst.index()).s4, V(step.index()).s4, V(input.index()).s4;
                fmul V(dst.index()).s4, V(step.index()).s4, V(dst.index()).s4
            )?;
        }
        (FpEstimateKind::ReciprocalSqrt, None) => {
            jit!(writer; frsqrte V(dst.index()).s4, V(input.index()).s4)?;
        }
        (FpEstimateKind::ReciprocalSqrt, Some(step)) => {
            jit!(writer;
                frsqrte V(step.index()).s4, V(input.index()).s4;
                fmul V(dst.index()).s4, V(input.index()).s4, V(step.index()).s4;
                frsqrts V(dst.index()).s4, V(dst.index()).s4, V(step.index()).s4;
                fmul V(dst.index()).s4, V(dst.index()).s4, V(step.index()).s4
            )?;
        }
    }
    Ok(())
}

fn emit_scalar_estimate(
    writer: &mut CodeWriter<'_>,
    kind: FpEstimateKind,
    dst: VectorRegister,
    input: VectorRegister,
    step: Option<VectorRegister>,
) -> Result<(), CompileError> {
    match (kind, step) {
        (FpEstimateKind::Reciprocal, None) => {
            jit!(writer; frecpe S(dst.index()), S(input.index()))?;
        }
        (FpEstimateKind::Reciprocal, Some(step)) => {
            jit!(writer;
                frecpe S(step.index()), S(input.index());
                frecps S(dst.index()), S(step.index()), S(input.index());
                fmul S(dst.index()), S(step.index()), S(dst.index())
            )?;
        }
        (FpEstimateKind::ReciprocalSqrt, None) => {
            jit!(writer; frsqrte S(dst.index()), S(input.index()))?;
        }
        (FpEstimateKind::ReciprocalSqrt, Some(step)) => {
            jit!(writer;
                frsqrte S(step.index()), S(input.index());
                fmul S(dst.index()), S(input.index()), S(step.index());
                frsqrts S(dst.index()), S(dst.index()), S(step.index());
                fmul S(dst.index()), S(dst.index()), S(step.index())
            )?;
        }
    }
    Ok(())
}

fn emit_scalar_sqrt(
    writer: &mut CodeWriter<'_>,
    size: FpSize,
    dst: VectorRegister,
    input: VectorRegister,
) -> Result<(), CompileError> {
    match size {
        FpSize::F32 => jit!(writer;
            fsqrt S(dst.index()), S(input.index())
        )?,
        FpSize::F64 => jit!(writer;
            fsqrt D(dst.index()), D(input.index())
        )?,
    }
    Ok(())
}
