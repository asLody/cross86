use aarch64_asm::jit;
use aarch64_ir::{Sha1RoundKind, ValueId};

use super::super::integer::{Width, emit_constant};
use super::super::{CompileError, LowerCtx};
use super::emit_move;

#[derive(Copy, Clone)]
pub(in crate::compile::lower) enum AesRound {
    Encrypt,
    Decrypt,
}

#[derive(Copy, Clone)]
enum ShaBinary {
    Sha1Schedule,
    Sha256Schedule,
}

#[derive(Copy, Clone)]
enum ShaTernary {
    Sha1(Sha1RoundKind),
    Sha256Rounds1,
    Sha256Rounds2,
    Sha256Schedule,
}

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn aes_round(
        &mut self,
        result: ValueId,
        state: ValueId,
        key: ValueId,
        operation: AesRound,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let state = self.input_vector(state)?;
        let key = self.input_vector(key)?;
        let (dst, spill) = self.output_vector(result)?;
        let output = if dst == key && dst != state {
            self.vector_scratch.take()?
        } else {
            dst
        };
        if output != state {
            emit_move(self.writer(), output, state)?;
        }
        match operation {
            AesRound::Encrypt => {
                jit!(self.writer(); aese Q(output.index()), Q(key.index()))?;
            }
            AesRound::Decrypt => {
                jit!(self.writer(); aesd Q(output.index()), Q(key.index()))?;
            }
        }
        if output != dst {
            emit_move(self.writer(), dst, output)?;
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn aes_mix_columns(
        &mut self,
        result: ValueId,
        input: ValueId,
        inverse: bool,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        if inverse {
            jit!(self.writer(); aesimc Q(dst.index()), Q(input.index()))?;
        } else {
            jit!(self.writer(); aesmc Q(dst.index()), Q(input.index()))?;
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn aes_key_gen_assist(
        &mut self,
        result: ValueId,
        input: ValueId,
        swizzle: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        let swizzle = self.input_vector(swizzle)?;
        let (dst, spill) = self.output_vector(result)?;
        let zero = self.vector_scratch.take()?;
        if dst != input {
            emit_move(self.writer(), dst, input)?;
        }
        jit!(self.writer();
            eor V(zero.index()).b16, V(zero.index()).b16, V(zero.index()).b16
            ; aese Q(dst.index()), Q(zero.index())
            ; tbl V(dst.index()).b16, { V(dst.index()).b16 }, V(swizzle.index()).b16
        )?;
        let round_constant = self.aux() as u8;
        if round_constant != 0 {
            let bits = self.scratch.take()?;
            emit_constant(
                self.writer(),
                Width::X64,
                bits,
                i64::from(round_constant) << 32,
            )?;
            jit!(self.writer();
                dup V(zero.index()).d2, X(bits.index())
                ; eor V(dst.index()).b16, V(dst.index()).b16, V(zero.index()).b16
            )?;
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn sha1_rounds(
        &mut self,
        result: ValueId,
        abcd: ValueId,
        e: ValueId,
        wk: ValueId,
    ) -> Result<(), CompileError> {
        let kind =
            Sha1RoundKind::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        self.sha_ternary(result, abcd, e, wk, ShaTernary::Sha1(kind))
    }

    pub(in crate::compile::lower) fn sha1_hash(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        jit!(self.writer(); sha1h S(dst.index()), S(input.index()))?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn sha1_schedule(
        &mut self,
        result: ValueId,
        base: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        self.sha_binary(result, base, input, ShaBinary::Sha1Schedule)
    }

    pub(in crate::compile::lower) fn sha256_rounds1(
        &mut self,
        result: ValueId,
        abcd: ValueId,
        efgh: ValueId,
        wk: ValueId,
    ) -> Result<(), CompileError> {
        self.sha_ternary(result, abcd, efgh, wk, ShaTernary::Sha256Rounds1)
    }

    pub(in crate::compile::lower) fn sha256_rounds2(
        &mut self,
        result: ValueId,
        efgh: ValueId,
        abcd: ValueId,
        wk: ValueId,
    ) -> Result<(), CompileError> {
        self.sha_ternary(result, efgh, abcd, wk, ShaTernary::Sha256Rounds2)
    }

    pub(in crate::compile::lower) fn sha256_schedule0(
        &mut self,
        result: ValueId,
        base: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        self.sha_binary(result, base, input, ShaBinary::Sha256Schedule)
    }

    pub(in crate::compile::lower) fn sha256_schedule1(
        &mut self,
        result: ValueId,
        base: ValueId,
        lower: ValueId,
        upper: ValueId,
    ) -> Result<(), CompileError> {
        self.sha_ternary(result, base, lower, upper, ShaTernary::Sha256Schedule)
    }

    fn sha_binary(
        &mut self,
        result: ValueId,
        base: ValueId,
        input: ValueId,
        operation: ShaBinary,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let base = self.input_vector(base)?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let output = if dst == input && dst != base {
            self.vector_scratch.take()?
        } else {
            dst
        };
        if output != base {
            emit_move(self.writer(), output, base)?;
        }
        match operation {
            ShaBinary::Sha1Schedule => {
                jit!(self.writer(); sha1su1 Q(output.index()), Q(input.index()))?;
            }
            ShaBinary::Sha256Schedule => {
                jit!(self.writer(); sha256su0 Q(output.index()), Q(input.index()))?;
            }
        }
        if output != dst {
            emit_move(self.writer(), dst, output)?;
        }
        self.finish_vector(dst, spill)
    }

    fn sha_ternary(
        &mut self,
        result: ValueId,
        base: ValueId,
        lhs: ValueId,
        rhs: ValueId,
        operation: ShaTernary,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let base = self.input_vector(base)?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output_vector(result)?;
        let output = if dst != base && (dst == lhs || dst == rhs) {
            self.vector_scratch.take()?
        } else {
            dst
        };
        if output != base {
            emit_move(self.writer(), output, base)?;
        }
        match operation {
            ShaTernary::Sha1(Sha1RoundKind::Choose) => {
                jit!(self.writer(); sha1c Q(output.index()), Q(lhs.index()), Q(rhs.index()))?;
            }
            ShaTernary::Sha1(Sha1RoundKind::Parity) => {
                jit!(self.writer(); sha1p Q(output.index()), Q(lhs.index()), Q(rhs.index()))?;
            }
            ShaTernary::Sha1(Sha1RoundKind::Majority) => {
                jit!(self.writer(); sha1m Q(output.index()), Q(lhs.index()), Q(rhs.index()))?;
            }
            ShaTernary::Sha256Rounds1 => {
                jit!(self.writer(); sha256h Q(output.index()), Q(lhs.index()), Q(rhs.index()))?;
            }
            ShaTernary::Sha256Rounds2 => {
                jit!(self.writer(); sha256h2 Q(output.index()), Q(lhs.index()), Q(rhs.index()))?;
            }
            ShaTernary::Sha256Schedule => {
                jit!(self.writer(); sha256su1 Q(output.index()), Q(lhs.index()), Q(rhs.index()))?;
            }
        }
        if output != dst {
            emit_move(self.writer(), dst, output)?;
        }
        self.finish_vector(dst, spill)
    }
}
