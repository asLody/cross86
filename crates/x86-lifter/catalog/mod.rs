#![allow(missing_docs)]

use std::{env, fs, path::PathBuf};

use iced_x86::Code;

mod bmi;
mod class;
mod condition;
mod control;
mod crypto;
mod data;
mod integer;
mod operands;
mod stack;
mod vector;

use class::*;
use operands::Operands;

pub(crate) fn generate() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=catalog");

    let classes: Vec<_> = Code::values().map(classify).collect();
    let supported = classes
        .iter()
        .filter(|class| **class != InstClass::Unsupported)
        .count();
    let mut output = class::source();
    output.push_str(&format!(
        "const GENERATED_CODE_COUNT: usize = {};\n\
         pub const SUPPORTED_CODE_COUNT: usize = {supported};\n\
         const CODE_CLASSES: [InstClass; GENERATED_CODE_COUNT] = [\n",
        classes.len()
    ));
    for class in classes {
        class.write_source(&mut output);
    }
    output.push_str("];\n");

    let path = out_dir().join("code_classes.rs");
    if fs::read_to_string(&path).ok().as_deref() != Some(output.as_str()) {
        fs::write(&path, output)
            .unwrap_or_else(|error| panic!("failed to write {}: {error}", path.display()));
    }
}

fn classify(code: Code) -> InstClass {
    let info = code.op_code();
    if !info.is_instruction() || is_knights_corner(code) {
        return InstClass::Unsupported;
    }
    let operands = Operands::new(info);

    control::classify(code, operands)
        .or_else(|| classify_family(code, operands))
        .unwrap_or(InstClass::Unsupported)
}

fn classify_family(code: Code, operands: Operands<'_>) -> Option<InstClass> {
    let mnemonic = code.mnemonic();
    match code {
        Code::Movq2dq_xmm_mm => Some(InstClass::MmxToVector),
        Code::Movdq2q_mm_xmm => Some(InstClass::VectorToMmx),
        Code::Maskmovdqu_rDI_xmm_xmm | Code::VEX_Vmaskmovdqu_rDI_xmm_xmm => {
            Some(InstClass::VectorMaskedMove(aarch64_ir::ElementSize::I8))
        }
        Code::Pshufw_mm_mmm64_imm8 => Some(InstClass::MmxShuffleWords),
        _ => None,
    }
    .or_else(|| stack::classify_code(code))
    .or_else(|| data::classify(code, mnemonic, operands))
    .or_else(|| integer::classify(mnemonic, operands))
    .or_else(|| bmi::classify(mnemonic, operands))
    .or_else(|| condition::classify(mnemonic, operands))
    .or_else(|| stack::classify(mnemonic, operands))
    .or_else(|| crypto::classify(mnemonic, operands))
    .or_else(|| vector::classify(code, mnemonic, operands))
}

fn is_knights_corner(code: Code) -> bool {
    (Code::VEX_KNC_Jkzd_kr_rel8_64 as u32..=Code::VEX_KNC_Kextract_kr_r64_imm8 as u32)
        .contains(&(code as u32))
}

fn out_dir() -> PathBuf {
    env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("OUT_DIR is not set"))
}
