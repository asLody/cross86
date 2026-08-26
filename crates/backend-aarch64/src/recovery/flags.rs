use aarch64_codegen::{CompiledFlagSnapshot, CompiledFlags};
use aarch64_ir::{FlagArithmetic, FlagMask, ShiftType};

use super::{MachineState, RecoveryError, RecoveryReader};

const CF: u32 = 1 << 0;
const PF: u32 = 1 << 2;
const AF: u32 = 1 << 4;
const ZF: u32 = 1 << 6;
const SF: u32 = 1 << 7;
const OF: u32 = 1 << 11;

impl<S: MachineState> RecoveryReader<'_, S> {
    pub(super) fn flags(
        &self,
        flags: CompiledFlags,
        snapshot: Option<CompiledFlagSnapshot>,
    ) -> Result<u32, RecoveryError> {
        Ok(match flags {
            CompiledFlags::Native { carry_inverted } => {
                self.native_state(snapshot, carry_inverted)?
            }
            CompiledFlags::Nzcv { carry_inverted } => self.nzcv_flags(carry_inverted)?,
            CompiledFlags::Arithmetic {
                operation,
                result,
                rhs,
                bits,
                preserve,
                native_carry_inverted,
            } => {
                let computed = arithmetic_from_result(
                    operation,
                    self.scalar(result)?,
                    self.scalar(rhs)?,
                    bits,
                )?;
                let preserve = flag_word_mask(preserve);
                if preserve == 0 {
                    computed
                } else {
                    let native = self.native_state(snapshot, native_carry_inverted)?;
                    (computed & !preserve) | (native & preserve)
                }
            }
            CompiledFlags::ArithmeticOperands {
                operation,
                lhs,
                rhs,
                bits,
            } => {
                let lhs = self.scalar(lhs)?;
                let rhs = self.scalar(rhs)?;
                let result = match operation {
                    FlagArithmetic::Add => lhs.wrapping_add(rhs),
                    FlagArithmetic::Sub => lhs.wrapping_sub(rhs),
                };
                arithmetic(operation, lhs, rhs, result, bits)?
            }
            CompiledFlags::Neg { result, bits } => neg(self.scalar(result)?, bits)?,
            CompiledFlags::Logic { value, bits } => logic(self.scalar(value)?, bits)?,
            CompiledFlags::Bzhi {
                result,
                index,
                bits,
            } => bzhi(self.scalar(result)?, self.scalar(index)?, bits)?,
            CompiledFlags::SignedMultiply { lhs, rhs, bits } => {
                let native = self.native_state(snapshot, true)?;
                signed_multiply(self.scalar(lhs)?, self.scalar(rhs)?, bits, native)?
            }
            CompiledFlags::UnsignedMultiply { high } => {
                let native = self.native_state(snapshot, true)?;
                multiply_overflow(self.scalar(high)? != 0, native)
            }
            CompiledFlags::Shift {
                input,
                result,
                count,
                bits,
                shift,
                native_carry_inverted,
            } => {
                let native = self.native_state(snapshot, native_carry_inverted)?;
                shifted(
                    self.scalar(input)?,
                    self.scalar(result)?,
                    self.scalar(count)?,
                    bits,
                    shift,
                    native,
                )?
            }
        })
    }

    fn native_state(
        &self,
        snapshot: Option<CompiledFlagSnapshot>,
        inverted: bool,
    ) -> Result<u32, RecoveryError> {
        let Some(snapshot) = snapshot else {
            return self.pstate_flags(
                crate::shared::abi::JIT_ABI.flags.pf,
                crate::shared::abi::JIT_ABI.flags.af,
                inverted,
            );
        };
        let value = self
            .machine
            .vector(snapshot.register())
            .ok_or(RecoveryError::MissingVector(snapshot.register()))?;
        let pf = u32::from_le_bytes(value[0..4].try_into().unwrap_or_else(|_| unreachable!()));
        let af = u32::from_le_bytes(value[4..8].try_into().unwrap_or_else(|_| unreachable!()));
        let nzcv = u32::from_le_bytes(value[8..12].try_into().unwrap_or_else(|_| unreachable!()));
        Ok(native_flags(
            u64::from(pf),
            u64::from(af),
            u64::from(nzcv >> 28),
            inverted,
        ))
    }

    fn nzcv_flags(&self, inverted: bool) -> Result<u32, RecoveryError> {
        let nzcv = self.machine.pstate().ok_or(RecoveryError::MissingPstate)? >> 28 & 0xf;
        Ok(native_flags(0, 1, nzcv, inverted) & !(PF | AF))
    }

    pub(super) fn pstate_flags(
        &self,
        pf: u8,
        af: u8,
        inverted: bool,
    ) -> Result<u32, RecoveryError> {
        let pf = self.machine.gpr(pf).ok_or(RecoveryError::MissingGpr(pf))?;
        let af = self.machine.gpr(af).ok_or(RecoveryError::MissingGpr(af))?;
        let nzcv = self.machine.pstate().ok_or(RecoveryError::MissingPstate)? >> 28 & 0xf;
        Ok(native_flags(pf, af, nzcv, inverted))
    }
}

fn signed_multiply(lhs: u64, rhs: u64, bits: u8, native: u32) -> Result<u32, RecoveryError> {
    let lhs = signed(lhs, bits)?;
    let rhs = signed(rhs, bits)?;
    let product = lhs * rhs;
    let mask = mask(bits)?;
    let low = signed((product as u128 & u128::from(mask)) as u64, bits)?;
    Ok(multiply_overflow(product != low, native))
}

fn multiply_overflow(overflow: bool, native: u32) -> u32 {
    (native & !(CF | OF)) | flag(CF, overflow) | flag(OF, overflow)
}

fn signed(value: u64, bits: u8) -> Result<i128, RecoveryError> {
    let mask = mask(bits)?;
    let value = value & mask;
    let sign = 1_u64
        .checked_shl(u32::from(bits.saturating_sub(1)))
        .ok_or(RecoveryError::InvalidMetadata)?;
    if value & sign == 0 {
        Ok(i128::from(value))
    } else {
        Ok(i128::from(value) - (1_i128 << bits))
    }
}

fn mask(bits: u8) -> Result<u64, RecoveryError> {
    match bits {
        1..=63 => Ok((1_u64 << bits) - 1),
        64 => Ok(u64::MAX),
        _ => Err(RecoveryError::InvalidMetadata),
    }
}

fn arithmetic_from_result(
    operation: FlagArithmetic,
    result: u64,
    rhs: u64,
    bits: u8,
) -> Result<u32, RecoveryError> {
    let mask = width_mask(bits)?;
    let result = result & mask;
    let rhs = rhs & mask;
    let lhs = match operation {
        FlagArithmetic::Add => result.wrapping_sub(rhs) & mask,
        FlagArithmetic::Sub => result.wrapping_add(rhs) & mask,
    };
    arithmetic(operation, lhs, rhs, result, bits)
}

fn arithmetic(
    operation: FlagArithmetic,
    lhs: u64,
    rhs: u64,
    result: u64,
    bits: u8,
) -> Result<u32, RecoveryError> {
    let mask = width_mask(bits)?;
    let sign = 1_u64 << (bits - 1);
    let lhs = lhs & mask;
    let rhs = rhs & mask;
    let result = result & mask;
    let (carry, overflow) = match operation {
        FlagArithmetic::Add => (
            u128::from(lhs) + u128::from(rhs) > u128::from(mask),
            (!(lhs ^ rhs) & (lhs ^ result) & sign) != 0,
        ),
        FlagArithmetic::Sub => (lhs < rhs, ((lhs ^ rhs) & (lhs ^ result) & sign) != 0),
    };
    Ok(common(result, bits)?
        | flag(AF, (lhs ^ rhs ^ result) & 0x10 != 0)
        | flag(CF, carry)
        | flag(OF, overflow))
}

fn logic(value: u64, bits: u8) -> Result<u32, RecoveryError> {
    common(value & width_mask(bits)?, bits)
}

fn bzhi(result: u64, index: u64, bits: u8) -> Result<u32, RecoveryError> {
    let result = result & width_mask(bits)?;
    let index = index as u8;
    Ok(flag(CF, u16::from(index) >= u16::from(bits)) | flag(ZF, result == 0))
}

fn neg(result: u64, bits: u8) -> Result<u32, RecoveryError> {
    let mask = width_mask(bits)?;
    let result = result & mask;
    let sign = 1_u64 << (bits - 1);
    Ok(common(result, bits)?
        | flag(AF, result & 0xf != 0)
        | flag(CF, result != 0)
        | flag(OF, result == sign))
}

fn shifted(
    input: u64,
    result: u64,
    count: u64,
    bits: u8,
    shift: ShiftType,
    native: u32,
) -> Result<u32, RecoveryError> {
    let mask = width_mask(bits)?;
    let input = input & mask;
    let result = result & mask;
    let count = count & if bits == 64 { 0x3f } else { 0x1f };
    if count == 0 {
        return Ok(native);
    }

    let sign = 1_u64 << (bits - 1);
    let carry = match shift {
        ShiftType::Lsl if count <= u64::from(bits) => input >> (u64::from(bits) - count) & 1 != 0,
        ShiftType::Lsr | ShiftType::Asr if count <= u64::from(bits) => {
            input >> (count - 1) & 1 != 0
        }
        ShiftType::Asr => input & sign != 0,
        ShiftType::Lsl | ShiftType::Lsr => false,
        ShiftType::Ror => return Err(RecoveryError::InvalidMetadata),
    };
    let overflow = match shift {
        ShiftType::Lsl | ShiftType::Lsr => (input ^ result) & sign != 0,
        ShiftType::Asr => native & OF != 0,
        ShiftType::Ror => return Err(RecoveryError::InvalidMetadata),
    };
    Ok(common(result, bits)? | flag(CF, carry) | flag(OF, overflow))
}

fn common(value: u64, bits: u8) -> Result<u32, RecoveryError> {
    let sign = 1_u64 << (bits.checked_sub(1).ok_or(RecoveryError::InvalidMetadata)?);
    Ok(flag(PF, (value as u8).count_ones() & 1 == 0)
        | flag(ZF, value == 0)
        | flag(SF, value & sign != 0))
}

fn width_mask(bits: u8) -> Result<u64, RecoveryError> {
    match bits {
        1..=63 => Ok((1_u64 << bits) - 1),
        64 => Ok(u64::MAX),
        _ => Err(RecoveryError::InvalidMetadata),
    }
}

const fn flag_word_mask(mask: FlagMask) -> u32 {
    let mut word = 0;
    if mask.contains(FlagMask::CF) {
        word |= CF;
    }
    if mask.contains(FlagMask::PF) {
        word |= PF;
    }
    if mask.contains(FlagMask::AF) {
        word |= AF;
    }
    if mask.contains(FlagMask::ZF) {
        word |= ZF;
    }
    if mask.contains(FlagMask::SF) {
        word |= SF;
    }
    if mask.contains(FlagMask::OF) {
        word |= OF;
    }
    word
}

fn native_flags(pf: u64, af: u64, nzcv: u64, inverted: bool) -> u32 {
    flag(CF, (nzcv & 0x2 != 0) ^ inverted)
        | flag(PF, (pf as u8).count_ones() & 1 == 0)
        | flag(AF, (af ^ pf) & 0x10 != 0)
        | flag(ZF, nzcv & 0x4 != 0)
        | flag(SF, nzcv & 0x8 != 0)
        | flag(OF, nzcv & 0x1 != 0)
}

const fn flag(bit: u32, set: bool) -> u32 {
    if set { bit } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::{AF, CF, ZF, bzhi, shifted};
    use aarch64_ir::ShiftType;

    #[test]
    fn shift_recovery_masks_raw_register_counts() {
        let native = 0x8d5;

        assert_eq!(
            shifted(0x8000_0000_0000_0001, 2, 0x41, 64, ShiftType::Lsl, native),
            shifted(0x8000_0000_0000_0001, 2, 1, 64, ShiftType::Lsl, native)
        );
        assert_eq!(
            shifted(0x8000_0001, 0x4000_0000, 0x21, 32, ShiftType::Lsr, native),
            shifted(0x8000_0001, 0x4000_0000, 1, 32, ShiftType::Lsr, native)
        );
    }

    #[test]
    fn shift_recovery_clears_af_for_non_zero_counts() {
        let native = 0x8d5 | AF;

        assert_eq!(
            shifted(0x81, 0x81, 0, 8, ShiftType::Lsl, native),
            Ok(native)
        );
        assert_eq!(
            shifted(0x81, 0x40, 1, 8, ShiftType::Lsr, native).map(|flags| flags & AF),
            Ok(0)
        );
        assert_eq!(
            shifted(0x81, 0x40, 6, 8, ShiftType::Lsl, native).map(|flags| flags & AF),
            Ok(0)
        );
    }

    #[test]
    fn bzhi_recovery_uses_the_low_index_byte() {
        assert_eq!(bzhi(0, 0, 32), Ok(ZF));
        assert_eq!(bzhi(1, 31, 32), Ok(0));
        assert_eq!(bzhi(1, 32, 32), Ok(CF));
        assert_eq!(bzhi(0, 0x100, 64), Ok(ZF));
    }
}
