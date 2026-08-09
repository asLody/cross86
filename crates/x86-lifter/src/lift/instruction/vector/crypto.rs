use aarch64_ir::{Type, ValueId, VectorConstantKind};

use crate::{AesRoundSem, LiftError, lift::context::LiftCtx};

impl LiftCtx<'_, '_> {
    pub(in crate::lift::instruction) fn aes_round(
        &mut self,
        operation: AesRoundSem,
    ) -> Result<(), LiftError> {
        let operands = self.vector_binary_operands()?;
        self.map_vector_binary(operands, |ctx, state, key| {
            ctx.aes_round_value(operation, state, key)
        })
    }

    pub(in crate::lift::instruction) fn aes_inverse_mix_columns(
        &mut self,
    ) -> Result<(), LiftError> {
        let operands = self.vector_unary_operands(0)?;
        self.map_vector_unary(operands, |ctx, input| {
            ctx.block
                .aes_inverse_mix_columns(ctx.source, input)
                .map_err(Into::into)
        })
    }

    pub(in crate::lift::instruction) fn aes_key_gen_assist(&mut self) -> Result<(), LiftError> {
        let operands = self.vector_unary_operands(1)?;
        let swizzle = self.state.vector_constant(
            self.block,
            self.source,
            VectorConstantKind::AesKeyGenSwizzle,
        )?;
        let round_constant = u64::from(self.inst.immediate8());
        self.map_vector_unary(operands, |ctx, input| {
            ctx.block
                .aes_key_gen_assist(ctx.source, input, swizzle, round_constant)
                .map_err(Into::into)
        })
    }

    fn aes_round_value(
        &mut self,
        operation: AesRoundSem,
        state: ValueId,
        key: ValueId,
    ) -> Result<ValueId, LiftError> {
        let zero = self.zero_vector()?;
        let (round, mix) = match operation {
            AesRoundSem::Encrypt => (
                self.block.aes_encrypt_round(self.source, state, zero)?,
                true,
            ),
            AesRoundSem::EncryptLast => (
                self.block.aes_encrypt_round(self.source, state, zero)?,
                false,
            ),
            AesRoundSem::Decrypt => (
                self.block.aes_decrypt_round(self.source, state, zero)?,
                true,
            ),
            AesRoundSem::DecryptLast => (
                self.block.aes_decrypt_round(self.source, state, zero)?,
                false,
            ),
        };
        let round = if mix {
            match operation {
                AesRoundSem::Encrypt => self.block.aes_mix_columns(self.source, round)?,
                AesRoundSem::Decrypt => self.block.aes_inverse_mix_columns(self.source, round)?,
                AesRoundSem::EncryptLast | AesRoundSem::DecryptLast => unreachable!(),
            }
        } else {
            round
        };
        self.block
            .xor(self.source, round, key, Type::V128)
            .map_err(Into::into)
    }
}
