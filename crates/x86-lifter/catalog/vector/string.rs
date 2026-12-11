use iced_x86::Code;

use super::super::InstClass;

pub(super) const fn classify(code: Code) -> Option<InstClass> {
    Some(match code {
        Code::Pcmpistri_xmm_xmmm128_imm8 | Code::VEX_Vpcmpistri_xmm_xmmm128_imm8 => {
            InstClass::PackedStringIndex
        }
        Code::Pcmpistrm_xmm_xmmm128_imm8 | Code::VEX_Vpcmpistrm_xmm_xmmm128_imm8 => {
            InstClass::PackedStringMask
        }
        Code::Pcmpestri_xmm_xmmm128_imm8
        | Code::Pcmpestri64_xmm_xmmm128_imm8
        | Code::VEX_Vpcmpestri_xmm_xmmm128_imm8
        | Code::VEX_Vpcmpestri64_xmm_xmmm128_imm8 => InstClass::PackedStringIndex,
        Code::Pcmpestrm_xmm_xmmm128_imm8
        | Code::Pcmpestrm64_xmm_xmmm128_imm8
        | Code::VEX_Vpcmpestrm_xmm_xmmm128_imm8
        | Code::VEX_Vpcmpestrm64_xmm_xmmm128_imm8 => InstClass::PackedStringMask,
        _ => return None,
    })
}
