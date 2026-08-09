use iced_x86::Mnemonic;

use super::super::{AdxSem, BinarySem, InstClass, UnarySem, operands::Operands};

pub(super) fn classify(mnemonic: Mnemonic, operands: Operands<'_>) -> Option<InstClass> {
    Some(match mnemonic {
        Mnemonic::Add if binary(operands) => InstClass::Binary(BinarySem::Add),
        Mnemonic::Adc if binary(operands) => InstClass::Binary(BinarySem::Adc),
        Mnemonic::Sub if binary(operands) => InstClass::Binary(BinarySem::Sub),
        Mnemonic::Sbb if binary(operands) => InstClass::Binary(BinarySem::Sbb),
        Mnemonic::And if binary(operands) => InstClass::Binary(BinarySem::And),
        Mnemonic::Or if binary(operands) => InstClass::Binary(BinarySem::Or),
        Mnemonic::Xor if binary(operands) => InstClass::Binary(BinarySem::Xor),
        Mnemonic::Cmp if binary(operands) => InstClass::Binary(BinarySem::Cmp),
        Mnemonic::Test if binary(operands) => InstClass::Binary(BinarySem::Test),
        Mnemonic::Adcx if adx(operands) => InstClass::Adx(AdxSem::Carry),
        Mnemonic::Adox if adx(operands) => InstClass::Adx(AdxSem::Overflow),
        Mnemonic::Cmpxchg if binary(operands) && operands.register(1).is_some() => {
            InstClass::CompareExchange
        }
        Mnemonic::Cmpxchg8b if unary_width(operands, 64) => InstClass::CompareExchangePair,
        Mnemonic::Cmpxchg16b if unary_width(operands, 128) => InstClass::CompareExchangePair,
        Mnemonic::Xadd if binary(operands) && operands.register(1).is_some() => {
            InstClass::ExchangeAdd
        }
        Mnemonic::Inc if unary(operands) => InstClass::Unary(UnarySem::Inc),
        Mnemonic::Dec if unary(operands) => InstClass::Unary(UnarySem::Dec),
        Mnemonic::Neg if unary(operands) => InstClass::Unary(UnarySem::Neg),
        Mnemonic::Not if unary(operands) => InstClass::Unary(UnarySem::Not),
        _ => return None,
    })
}

fn adx(operands: Operands<'_>) -> bool {
    operands.count() == 2
        && matches!(operands.register(0), Some(32 | 64))
        && operands.same_scalar_width(0, 1)
}

fn binary(operands: Operands<'_>) -> bool {
    operands.count() == 2
        && operands.scalar(0).is_some()
        && (operands.same_scalar_width(0, 1) || operands.is_immediate(1))
}

fn unary(operands: Operands<'_>) -> bool {
    operands.count() == 1 && operands.scalar(0).is_some()
}

fn unary_width(operands: Operands<'_>, bits: u32) -> bool {
    operands.count() == 1 && operands.scalar(0) == Some(bits)
}
