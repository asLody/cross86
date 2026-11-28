use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use std::collections::BTreeSet;
use syn::{Error, Result};

use crate::parse::*;

#[derive(Default)]
struct Fixups {
    entries: Vec<(String, syn::Ident, TokenStream)>,
    labels: BTreeSet<String>,
}

impl Fixups {
    fn define(&mut self, name: &str) -> Result<syn::Ident> {
        if !self.labels.insert(name.to_owned()) {
            return Err(Error::new(
                Span::call_site(),
                format!("duplicate label `{name}`"),
            ));
        }
        Ok(format_ident!("__lbl_pos_{name}"))
    }

    fn register(&mut self, name: &str, kind: TokenStream) -> syn::Ident {
        let position = format_ident!("__fix_{}", self.entries.len());
        self.entries.push((name.to_owned(), position.clone(), kind));
        position
    }

    fn emit(&self, writer: &syn::Ident) -> Result<TokenStream> {
        for (name, _, _) in &self.entries {
            if !self.labels.contains(name) {
                return Err(Error::new(
                    Span::call_site(),
                    format!("undefined label `{name}`"),
                ));
            }
        }
        let patches = self.entries.iter().map(|(name, from, kind)| {
            let target = format_ident!("__lbl_pos_{name}");
            quote! {
                aarch64_asm::patch_relocation(&mut #writer, #from, #target, #kind)?;
            }
        });
        Ok(quote!(#(#patches)*))
    }
}

pub fn expand(input: TokenStream) -> Result<TokenStream> {
    let block = parse_block(input)?;
    let (writer, bind_writer) = match &block.writer {
        Writer::Ident(writer) => (writer.clone(), quote!()),
        Writer::Expr(expression) => {
            let writer = syn::Ident::new("__aarch64_writer", Span::call_site());
            let binding = quote! {
                let #writer: &mut aarch64_asm::CodeWriter<'_> = #expression;
            };
            (writer, binding)
        }
    };
    let mut body = Vec::new();
    let mut fixups = Fixups::default();

    for stmt in &block.stmts {
        match stmt {
            Statement::Label(name) => {
                let label_var = fixups.define(name)?;
                body.push(quote! { let #label_var = #writer.pos(); });
            }
            Statement::Inst(inst) => {
                let code = emit_instruction(inst, &writer, &mut fixups)?;
                body.push(code);
            }
        }
    }

    let fixup_code = fixups.emit(&writer)?;

    Ok(quote! {{
        #bind_writer
        (|| -> Result<(), aarch64_asm::AssembleError> {
            #(#body)*
            #fixup_code
            Ok(())
        })()
    }})
}

fn sf(op: &Operand) -> TokenStream {
    match op {
        Operand::XReg(_) | Operand::Xzr | Operand::Sp => quote!(1u32),
        _ => quote!(0u32),
    }
}

fn reg_offset_shift_bits(m: &str, op: &Operand) -> u32 {
    match m {
        "ldrb" | "ldrsb" | "strb" => 0,
        "ldrh" | "ldrsh" | "strh" => 1,
        "ldrsw" => 2,
        "ldr" | "str" if matches!(op, Operand::XReg(_) | Operand::Xzr | Operand::Sp) => 3,
        "ldr" | "str" => 2,
        _ => 0,
    }
}

fn reg_expr(op: &Operand) -> Result<TokenStream> {
    match op {
        Operand::XReg(e) | Operand::WReg(e) | Operand::BReg(e) => Ok(quote!((#e) as u32)),
        Operand::Xzr | Operand::Wzr => Ok(quote!(31u32)),
        Operand::Sp => Ok(quote!(31u32)),
        _ => Err(Error::new(Span::call_site(), "expected register")),
    }
}

fn vreg_expr(op: &Operand) -> Result<TokenStream> {
    match op {
        Operand::VReg { expr, .. } => Ok(quote!((#expr) as u32)),
        Operand::SReg(e) | Operand::DReg(e) | Operand::QReg(e) | Operand::BReg(e) => {
            Ok(quote!((#e) as u32))
        }
        _ => Err(Error::new(Span::call_site(), "expected vector register")),
    }
}

fn imm_expr(op: &Operand) -> Result<TokenStream> {
    match op {
        Operand::Imm(e) => Ok(quote!((#e) as u32)),
        _ => Err(Error::new(Span::call_site(), "expected immediate")),
    }
}

fn imm_u64_expr(op: &Operand) -> Result<TokenStream> {
    match op {
        Operand::Imm(e) => Ok(quote!((#e) as u64)),
        _ => Err(Error::new(Span::call_site(), "expected immediate")),
    }
}

fn cond_expr(op: &Operand) -> Result<TokenStream> {
    match op {
        Operand::Cond(c) => {
            let v = *c as u32;
            Ok(quote!(#v))
        }
        Operand::Imm(e) => Ok(quote!((#e) as u32)),
        _ => Err(Error::new(Span::call_site(), "expected condition")),
    }
}

fn emit_instruction(
    inst: &Instruction,
    w: &syn::Ident,
    fixups: &mut Fixups,
) -> Result<TokenStream> {
    let ops = &inst.operands;
    let m = inst.mnemonic.as_str();

    match m {
        "MOV" => return emit_mov_pseudo(ops, w),
        "b" => {
            if let Some(cond) = inst.cond {
                if ops.len() != 1 {
                    return Err(Error::new(
                        Span::call_site(),
                        "conditional branch requires one operand",
                    ));
                }
                return emit_b_cond(cond, ops, w, fixups);
            }
        }
        _ => {}
    }

    match (m, ops.len()) {
        ("add" | "adds" | "sub" | "subs", 3) if is_gpr(&ops[0]) && is_gpr(&ops[2]) => {
            emit_addsub_reg(m, ops, w)
        }
        ("add" | "adds" | "sub" | "subs", 3) if is_gpr(&ops[0]) && is_imm(&ops[2]) => {
            emit_addsub_imm(m, ops, w)
        }
        ("add" | "adds" | "sub" | "subs", 4)
            if is_gpr(&ops[0]) && is_gpr(&ops[2]) && is_extend(&ops[3]) =>
        {
            emit_addsub_ext(m, ops, w)
        }
        ("add" | "adds" | "sub" | "subs", 4) if is_gpr(&ops[0]) && is_gpr(&ops[2]) => {
            emit_addsub_shifted(m, ops, w)
        }
        ("adc" | "adcs" | "sbc" | "sbcs", 3) => emit_adc_sbc(m, ops, w),
        ("and" | "ands" | "orr" | "orn" | "eor" | "eon" | "bic" | "bics", 3)
            if is_gpr(&ops[0]) && is_gpr(&ops[2]) =>
        {
            emit_logic_reg(m, ops, w)
        }
        ("and" | "ands" | "orr" | "eor" | "bic", 3) if is_gpr(&ops[0]) && is_imm(&ops[2]) => {
            emit_logic_imm(m, ops, w)
        }
        ("and" | "ands" | "orr" | "orn" | "eor" | "eon" | "bic" | "bics", 4) if is_gpr(&ops[0]) => {
            emit_logic_shifted(m, ops, w)
        }
        ("cmp", 2) if is_gpr(&ops[0]) && is_gpr(&ops[1]) => emit_alias_cmp_reg(ops, w),
        ("cmp", 2) if is_gpr(&ops[0]) && is_imm(&ops[1]) => emit_alias_cmp_imm(ops, w),
        ("cmp", 3) if is_gpr(&ops[0]) && is_gpr(&ops[1]) && is_extend(&ops[2]) => {
            emit_alias_cmp_ext(ops, w)
        }
        ("cmp", 3) if is_gpr(&ops[0]) && is_gpr(&ops[1]) => emit_alias_cmp_shifted(ops, w),
        ("cmn", 2) if is_gpr(&ops[0]) && is_gpr(&ops[1]) => emit_alias_cmn_reg(ops, w),
        ("cmn", 2) if is_gpr(&ops[0]) && is_imm(&ops[1]) => emit_alias_cmn_imm(ops, w),
        ("tst", 2) if is_gpr(&ops[0]) && is_gpr(&ops[1]) => emit_alias_tst_reg(ops, w),
        ("tst", 2) if is_gpr(&ops[0]) && is_imm(&ops[1]) => emit_alias_tst_imm(ops, w),
        ("tst", 3) if is_gpr(&ops[0]) && is_gpr(&ops[1]) => emit_alias_tst_shifted(ops, w),
        ("neg", 2) if is_gpr(&ops[0]) => emit_alias_neg(m, ops, w),
        ("negs", 2) if is_gpr(&ops[0]) => emit_alias_neg(m, ops, w),
        ("mvn", 2) => emit_alias_mvn(ops, w),
        ("mov", 2) if is_gpr(&ops[0]) && is_gpr(&ops[1]) => emit_alias_mov_reg(ops, w),
        ("mov", 2) if is_gpr(&ops[0]) && is_imm(&ops[1]) => emit_alias_mov_imm(ops, w),
        ("ccmp", 4) if is_gpr(&ops[1]) => emit_ccmp_reg(ops, w),
        ("ccmp", 4) if is_imm(&ops[1]) => emit_ccmp_imm(ops, w),
        ("ccmn", 4) if is_gpr(&ops[1]) => emit_ccmn_reg(ops, w),
        ("ccmn", 4) if is_imm(&ops[1]) => emit_ccmn_imm(ops, w),
        ("csel", 4) => emit_condsel(m, ops, w),
        ("csinc", 4) => emit_condsel(m, ops, w),
        ("csinv", 4) => emit_condsel(m, ops, w),
        ("csneg", 4) => emit_condsel(m, ops, w),
        ("cset", 2) => emit_cset(ops, w),
        ("csetm", 2) => emit_csetm(ops, w),
        ("mul", 3) if is_gpr(&ops[0]) => emit_mul(ops, w),
        ("madd", 4) => emit_madd(ops, w),
        ("msub", 4) => emit_msub(ops, w),
        ("smull", 3) if is_gpr(&ops[0]) => emit_smull(ops, w),
        ("umull", 3) if is_gpr(&ops[0]) => emit_umull(ops, w),
        ("smulh", 3) if is_gpr(&ops[0]) => emit_smulh(ops, w),
        ("umulh", 3) if is_gpr(&ops[0]) => emit_umulh(ops, w),
        ("sdiv", 3) => emit_div("sdiv", ops, w),
        ("udiv", 3) => emit_div("udiv", ops, w),
        ("lslv", 3) => emit_shift_var("lslv", ops, w),
        ("lsrv", 3) => emit_shift_var("lsrv", ops, w),
        ("asrv", 3) => emit_shift_var("asrv", ops, w),
        ("rorv", 3) => emit_shift_var("rorv", ops, w),
        ("lsl", 3) if is_gpr(&ops[0]) && is_imm(&ops[2]) => emit_shift_imm("lsl", ops, w),
        ("lsl", 3) if is_gpr(&ops[0]) && is_gpr(&ops[2]) => emit_shift_var("lslv", ops, w),
        ("lsr", 3) if is_gpr(&ops[0]) && is_imm(&ops[2]) => emit_shift_imm("lsr", ops, w),
        ("lsr", 3) if is_gpr(&ops[0]) && is_gpr(&ops[2]) => emit_shift_var("lsrv", ops, w),
        ("asr", 3) if is_gpr(&ops[0]) && is_imm(&ops[2]) => emit_shift_imm("asr", ops, w),
        ("asr", 3) if is_gpr(&ops[0]) && is_gpr(&ops[2]) => emit_shift_var("asrv", ops, w),
        ("ror", 3) if is_gpr(&ops[0]) && is_imm(&ops[2]) => emit_ror_imm(ops, w),
        ("ror", 3) if is_gpr(&ops[0]) && is_gpr(&ops[2]) => emit_shift_var("rorv", ops, w),
        ("bfi", 4) => emit_bfi(ops, w),
        ("bfxil", 4) => emit_bfxil(ops, w),
        ("ubfiz", 4) => emit_ubfiz(ops, w),
        ("sbfiz", 4) => emit_sbfiz(ops, w),
        ("sbfx", 4) => emit_sbfx(ops, w),
        ("ubfx", 4) => emit_ubfx(ops, w),
        ("extr", 4) => emit_extr(ops, w),
        ("sxtb", 2) => emit_sxt("sxtb", ops, w),
        ("sxth", 2) => emit_sxt("sxth", ops, w),
        ("sxtw", 2) => emit_sxt("sxtw", ops, w),
        ("uxth", 2) => emit_uxth(ops, w),
        ("uxtw", 2) => emit_uxtw(ops, w),
        ("clz", 2) => emit_clz(ops, w),
        ("rbit", 2) => emit_rbit(ops, w),
        ("cnt", 2) if is_gpr(&ops[0]) => {
            let s = sf(&ops[0]);
            let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::cnt_gpr(#s, #rd, #rn))?;))
        }
        ("rev", 2) => emit_rev(ops, w),
        ("rev16", 2) if is_gpr(&ops[0]) => emit_rev16(ops, w),
        ("b", 1) if is_label(&ops[0]) => emit_branch("b", ops, w, fixups),
        ("b", 1) if is_imm(&ops[0]) => {
            let imm = imm_expr(&ops[0])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::b((#imm) as i32))?;))
        }
        ("bl", 1) if is_label(&ops[0]) => emit_branch("bl", ops, w, fixups),
        ("br", 1) => {
            let rn = reg_expr(&ops[0])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::br(#rn))?;))
        }
        ("blr", 1) => {
            let rn = reg_expr(&ops[0])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::blr(#rn))?;))
        }
        ("ret", 0) => Ok(quote!(#w.emit_word(aarch64_asm::enc::ret(30))?;)),
        ("ret", 1) => {
            let rn = reg_expr(&ops[0])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::ret(#rn))?;))
        }
        ("cbz", 2) => emit_cbz_cbnz("cbz", ops, w, fixups),
        ("cbnz", 2) => emit_cbz_cbnz("cbnz", ops, w, fixups),
        ("nop", 0) => Ok(quote!(#w.emit_word(aarch64_asm::enc::nop())?;)),
        (
            "ldr" | "str" | "ldrb" | "ldrh" | "ldrsb" | "ldrsh" | "ldrsw" | "strb" | "strh"
            | "ldur" | "stur" | "ldurb" | "ldurh" | "ldursb" | "ldursh" | "ldursw" | "sturb"
            | "sturh",
            2,
        ) if is_gpr(&ops[0]) && is_mem(&ops[1]) => emit_load_store(m, ops, w),
        ("ldp" | "stp", 3) if is_gpr(&ops[0]) => emit_ldp_stp(m, ops, w),
        ("prfm", 2) => emit_prfm(ops, w),
        ("mrs", 2) => emit_mrs(ops, w),
        ("msr", 2) => emit_msr(ops, w),
        ("dmb", 1) => emit_dmb(ops, w),
        ("dsb", 1) => emit_dsb(ops, w),
        ("dc", 2) => emit_dc(ops, w),
        ("isb", 0) => Ok(quote!(#w.emit_word(aarch64_asm::enc::isb())?;)),
        ("isb", 1) => Ok(quote!(#w.emit_word(aarch64_asm::enc::isb())?;)),
        ("cfinv", 0) => Ok(quote!(#w.emit_word(aarch64_asm::enc::cfinv())?;)),
        ("axflag", 0) => Ok(quote!(#w.emit_word(aarch64_asm::enc::axflag())?;)),
        ("setf8", 1) => {
            let rn = reg_expr(&ops[0])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::setf8(#rn))?;))
        }
        ("setf16", 1) => {
            let rn = reg_expr(&ops[0])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::setf16(#rn))?;))
        }
        ("bfc", 3) => emit_bfc(ops, w),
        ("hlt", 1) => {
            let imm = imm_expr(&ops[0])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::hlt(#imm))?;))
        }
        ("brk", 1) => {
            let imm = imm_expr(&ops[0])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::brk(#imm))?;))
        }
        ("YIELD" | "yield", 0) => Ok(quote!(#w.emit_word(aarch64_asm::enc::yield_hint())?;)),
        ("WFI", 0) => Ok(quote!(#w.emit_word(0xD503207F_u32)?;)),
        ("SEVL", 0) => Ok(quote!(#w.emit_word(0xD50320BF_u32)?;)),
        ("WFE", 0) => Ok(quote!(#w.emit_word(0xD503205F_u32)?;)),
        ("CLREX" | "clrex", 0) => Ok(quote!(#w.emit_word(aarch64_asm::enc::clrex())?;)),
        ("WFET" | "wfet", 1) => {
            let rt = reg_expr(&ops[0])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::wfet(#rt))?;))
        }
        ("WFIT" | "wfit", 1) => {
            let rt = reg_expr(&ops[0])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::wfit(#rt))?;))
        }
        ("bvc", 1) => match &ops[0] {
            Operand::Label(LabelRef::Forward(_) | LabelRef::Backward(_)) => {
                emit_b_cond(7, ops, w, fixups)
            }
            Operand::Imm(imm) => {
                Ok(quote!(#w.emit_word(aarch64_asm::enc::b_cond(7u32, (#imm) as i32))?;))
            }
            _ => Err(Error::new(Span::call_site(), "bvc requires label or imm")),
        },
        ("rmif", 3) => emit_rmif(ops, w),
        ("movz", 3) => emit_movzk("movz", ops, w),
        ("movk", 3) => emit_movzk("movk", ops, w),
        ("movn", 3) => emit_movzk("movn", ops, w),
        ("crc32b", 3) => {
            let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::crc32b(#rd, #rn, #rm))?;))
        }
        ("crc32h", 3) => {
            let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::crc32h(#rd, #rn, #rm))?;))
        }
        ("crc32w", 3) => {
            let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::crc32w(#rd, #rn, #rm))?;))
        }
        ("crc32x", 3) => {
            let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::crc32x(#rd, #rn, #rm))?;))
        }
        ("crc32cb", 3) => {
            let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::crc32cb(#rd, #rn, #rm))?;))
        }
        ("crc32ch", 3) => {
            let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::crc32ch(#rd, #rn, #rm))?;))
        }
        ("crc32cw", 3) => {
            let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::crc32cw(#rd, #rn, #rm))?;))
        }
        ("crc32cx", 3) => {
            let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::crc32cx(#rd, #rn, #rm))?;))
        }
        // Atomic LSE
        ("ldaddal" | "ldaddalb" | "ldaddalh", 3) => emit_atomic_lse(m, ops, w),
        ("ldclral" | "ldclralb" | "ldclralh", 3) => emit_atomic_lse(m, ops, w),
        ("ldeoral" | "ldeoralb" | "ldeoralh", 3) => emit_atomic_lse(m, ops, w),
        ("ldsetal" | "ldsetalb" | "ldsetalh", 3) => emit_atomic_lse(m, ops, w),
        ("swpal" | "swpalb" | "swpalh", 3) => emit_atomic_lse(m, ops, w),
        ("casal" | "casalb" | "casalh", 3) => emit_cas(m, ops, w),
        ("caspal", 3) => emit_caspal(ops, w),
        ("caspal", 5) => emit_caspal5(ops, w),
        // Exclusive
        ("ldaxr" | "ldaxrb" | "ldaxrh", 2) => emit_ldaxr(m, ops, w),
        ("stlxr" | "stlxrb" | "stlxrh", 3) => emit_stlxr(m, ops, w),
        ("ldaxp", 3) => emit_ldaxp(ops, w),
        ("stlxp", 4) => emit_stlxp(ops, w),
        // Acquire/Release
        ("ldar" | "ldarb" | "ldarh", 2) => emit_ldar(m, ops, w),
        ("stlr" | "stlrb" | "stlrh", 2) => emit_stlr(m, ops, w),
        ("ldapr" | "ldaprb" | "ldaprh", 2) => emit_ldapr(m, ops, w),
        ("ldapur" | "ldapurb" | "ldapurh" | "ldapursb" | "ldapursh" | "ldapursw", 2) => {
            emit_ldapur(m, ops, w)
        }
        ("stlur" | "stlurb" | "stlurh", 2) => emit_stlur(m, ops, w),
        // SIMD - will be handled by a catch-all for now
        _ => emit_simd_or_fp(inst, w, fixups),
    }
}

fn is_gpr(op: &Operand) -> bool {
    matches!(
        op,
        Operand::XReg(_) | Operand::WReg(_) | Operand::Xzr | Operand::Wzr | Operand::Sp
    )
}

fn is_imm(op: &Operand) -> bool {
    matches!(op, Operand::Imm(_))
}
fn is_mem(op: &Operand) -> bool {
    matches!(op, Operand::Mem(_))
}
fn is_label(op: &Operand) -> bool {
    matches!(op, Operand::Label(_))
}

fn shift_type_val(op: &Operand) -> (u32, TokenStream) {
    match op {
        Operand::Shift(ShiftKind::Lsl, amt) => (0, quote!((#amt) as u32)),
        Operand::Shift(ShiftKind::Lsr, amt) => (1, quote!((#amt) as u32)),
        Operand::Shift(ShiftKind::Asr, amt) => (2, quote!((#amt) as u32)),
        Operand::Shift(ShiftKind::Ror, amt) => (3, quote!((#amt) as u32)),
        _ => (0, quote!(0u32)),
    }
}

fn emit_addsub_reg(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    let f = match m {
        "add" => quote!(aarch64_asm::enc::add_shifted),
        "adds" => quote!(aarch64_asm::enc::adds_shifted),
        "sub" => quote!(aarch64_asm::enc::sub_shifted),
        "subs" => quote!(aarch64_asm::enc::subs_shifted),
        _ => unreachable!(),
    };
    Ok(quote!(#w.emit_word(#f(#s, #rd, #rn, #rm, 0, 0))?;))
}

fn emit_addsub_imm(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let imm = imm_u64_expr(&ops[2])?;
    let f = match m {
        "add" => quote!(aarch64_asm::enc::add_imm),
        "adds" => quote!(aarch64_asm::enc::adds_imm),
        "sub" => quote!(aarch64_asm::enc::sub_imm),
        "subs" => quote!(aarch64_asm::enc::subs_imm),
        _ => unreachable!(),
    };
    Ok(quote! {{
        let __imm = #imm;
        let Some((__imm12, __shift)) = aarch64_asm::__private::encode_add_sub_imm(__imm) else {
            return Err(aarch64_asm::__private::AssembleError::InvalidImmediate {
                mnemonic: #m,
                value: __imm,
            });
        };
        #w.emit_word(#f(#s, #rd, #rn, __imm12, __shift))?;
    }})
}

fn emit_addsub_shifted(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    let (st, amt) = shift_type_val(&ops[3]);
    let f = match m {
        "add" => quote!(aarch64_asm::enc::add_shifted),
        "adds" => quote!(aarch64_asm::enc::adds_shifted),
        "sub" => quote!(aarch64_asm::enc::sub_shifted),
        "subs" => quote!(aarch64_asm::enc::subs_shifted),
        _ => unreachable!(),
    };
    Ok(quote!(#w.emit_word(#f(#s, #rd, #rn, #rm, #st, #amt))?;))
}

fn is_extend(op: &Operand) -> bool {
    matches!(op, Operand::Extend(_))
}

fn extend_code(op: &Operand) -> u32 {
    match op {
        Operand::Extend(ExtendKind::Uxtb) => 0,
        Operand::Extend(ExtendKind::Uxth) => 1,
        Operand::Extend(ExtendKind::Uxtw) => 2,
        Operand::Extend(ExtendKind::Uxtx) => 3,
        Operand::Extend(ExtendKind::Sxtb) => 4,
        Operand::Extend(ExtendKind::Sxth) => 5,
        Operand::Extend(ExtendKind::Sxtw) => 6,
        Operand::Extend(ExtendKind::Sxtx) => 7,
        _ => 0,
    }
}

fn emit_addsub_ext(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    let ext = extend_code(&ops[3]);
    let f = match m {
        "add" => quote!(aarch64_asm::enc::add_ext),
        "adds" => quote!(aarch64_asm::enc::adds_ext),
        "sub" => quote!(aarch64_asm::enc::sub_ext),
        "subs" => quote!(aarch64_asm::enc::subs_ext),
        _ => unreachable!(),
    };
    Ok(quote!(#w.emit_word(#f(#s, #rd, #rn, #rm, #ext, 0))?;))
}

fn emit_adc_sbc(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    let f = match m {
        "adc" => quote!(aarch64_asm::enc::adc),
        "adcs" => quote!(aarch64_asm::enc::adcs),
        "sbc" => quote!(aarch64_asm::enc::sbc),
        "sbcs" => quote!(aarch64_asm::enc::sbcs),
        _ => unreachable!(),
    };
    Ok(quote!(#w.emit_word(#f(#s, #rd, #rn, #rm))?;))
}

fn logic_shifted_fn(m: &str) -> TokenStream {
    match m {
        "and" => quote!(aarch64_asm::enc::and_shifted),
        "ands" => quote!(aarch64_asm::enc::ands_shifted),
        "orr" => quote!(aarch64_asm::enc::orr_shifted),
        "orn" => quote!(aarch64_asm::enc::orn_shifted),
        "eor" => quote!(aarch64_asm::enc::eor_shifted),
        "eon" => quote!(aarch64_asm::enc::eon_shifted),
        "bic" => quote!(aarch64_asm::enc::bic_shifted),
        "bics" => quote!(aarch64_asm::enc::bics_shifted),
        _ => unreachable!(),
    }
}

fn emit_logic_reg(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    let f = logic_shifted_fn(m);
    Ok(quote!(#w.emit_word(#f(#s, #rd, #rn, #rm, 0, 0))?;))
}

fn emit_logic_shifted(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    let (st, amt) = shift_type_val(&ops[3]);
    let f = logic_shifted_fn(m);
    Ok(quote!(#w.emit_word(#f(#s, #rd, #rn, #rm, #st, #amt))?;))
}

fn emit_logic_imm(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let imm = imm_u64_expr(&ops[2])?;
    let f = match m {
        "and" => quote!(aarch64_asm::enc::and_imm),
        "ands" => quote!(aarch64_asm::enc::ands_imm),
        "orr" => quote!(aarch64_asm::enc::orr_imm),
        "eor" => quote!(aarch64_asm::enc::eor_imm),
        "bic" => quote!(aarch64_asm::enc::and_imm),
        _ => unreachable!(),
    };
    Ok(quote! {{
        let __sf = #s;
        let __imm_val = if #m == "bic" {
            if __sf != 0 {
                !(#imm as u64)
            } else {
                (!(#imm as u64)) & 0xffff_ffff
            }
        } else {
            #imm as u64
        };
        let __enc = if __sf != 0 {
            aarch64_asm::imm::encode_logical_imm_64(__imm_val)
        } else {
            aarch64_asm::imm::encode_logical_imm_32(__imm_val as u32).map(|v| v)
        }.expect("invalid logical immediate");
        let __n = (__enc >> 12) as u32 & 1;
        let __immr = (__enc >> 6) as u32 & 0x3F;
        let __imms = __enc as u32 & 0x3F;
        #w.emit_word(#f(__sf, #rd, #rn, __n, __immr, __imms))?;
    }})
}

fn emit_alias_cmp_reg(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::subs_shifted(#s, 31, #rn, #rm, 0, 0))?;))
}

fn emit_alias_cmp_imm(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rn = reg_expr(&ops[0])?;
    let imm = imm_u64_expr(&ops[1])?;
    Ok(quote! {{
        let __imm = #imm;
        let Some((__imm12, __shift)) = aarch64_asm::__private::encode_add_sub_imm(__imm) else {
            return Err(aarch64_asm::__private::AssembleError::InvalidImmediate {
                mnemonic: "cmp",
                value: __imm,
            });
        };
        #w.emit_word(aarch64_asm::enc::subs_imm(#s, 31, #rn, __imm12, __shift))?;
    }})
}

fn emit_alias_cmp_shifted(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let (st, amt) = shift_type_val(&ops[2]);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::subs_shifted(#s, 31, #rn, #rm, #st, #amt))?;))
}

fn emit_alias_cmp_ext(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let ext = extend_code(&ops[2]);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::subs_ext(#s, 31, #rn, #rm, #ext, 0))?;))
}

fn emit_alias_cmn_reg(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::adds_shifted(#s, 31, #rn, #rm, 0, 0))?;))
}

fn emit_alias_cmn_imm(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rn = reg_expr(&ops[0])?;
    let imm = imm_u64_expr(&ops[1])?;
    Ok(quote! {{
        let __imm = #imm;
        let Some((__imm12, __shift)) = aarch64_asm::__private::encode_add_sub_imm(__imm) else {
            return Err(aarch64_asm::__private::AssembleError::InvalidImmediate {
                mnemonic: "cmn",
                value: __imm,
            });
        };
        #w.emit_word(aarch64_asm::enc::adds_imm(#s, 31, #rn, __imm12, __shift))?;
    }})
}

fn emit_alias_tst_reg(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ands_shifted(#s, 31, #rn, #rm, 0, 0))?;))
}

fn emit_alias_tst_shifted(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let (st, amt) = shift_type_val(&ops[2]);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ands_shifted(#s, 31, #rn, #rm, #st, #amt))?;))
}

fn emit_alias_tst_imm(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rn = reg_expr(&ops[0])?;
    let imm = imm_u64_expr(&ops[1])?;
    Ok(quote! {{
        let __sf = #s;
        let __imm = #imm;
        let __bits = if __sf != 0 { 64u32 } else { 32u32 };
        let (n, immr, imms) = aarch64_asm::imm::encode_logical_imm(__imm, __bits).expect("invalid tst imm");
        #w.emit_word(aarch64_asm::enc::ands_imm(__sf, 31, #rn, n, immr, imms))?;
    }})
}
fn emit_alias_neg(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let f = if m == "negs" {
        quote!(aarch64_asm::enc::subs_shifted)
    } else {
        quote!(aarch64_asm::enc::sub_shifted)
    };
    Ok(quote!(#w.emit_word(#f(#s, #rd, 31, #rm, 0, 0))?;))
}

fn emit_alias_mvn(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::orn_shifted(#s, #rd, 31, #rm, 0, 0))?;))
}

fn emit_alias_mov_reg(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::orr_shifted(#s, #rd, 31, #rm, 0, 0))?;))
}

fn emit_alias_mov_imm(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rd = reg_expr(&ops[0])?;
    let imm = imm_u64_expr(&ops[1])?;
    Ok(quote!(#w.emit_mov_imm_one(
        #rd as u8,
        #s != 0,
        (#imm) as i64,
    )?;))
}

fn emit_mov_pseudo(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let is64 = matches!(&ops[0], Operand::XReg(_) | Operand::Xzr | Operand::Sp);
    let rd = reg_expr(&ops[0])?;
    let imm = &match &ops[1] {
        Operand::Imm(e) => e.clone(),
        _ => {
            return Err(Error::new(
                Span::call_site(),
                "MOV pseudo expects immediate",
            ));
        }
    };
    Ok(quote!(#w.emit_mov_imm(#rd as u8, #is64, (#imm) as i64)?;))
}

fn ccmp_nzcv_cond(ops: &[Operand]) -> Result<(TokenStream, TokenStream)> {
    if matches!(ops[2], Operand::Imm(_)) {
        Ok((imm_expr(&ops[2])?, cond_expr(&ops[3])?))
    } else {
        Ok((imm_expr(&ops[3])?, cond_expr(&ops[2])?))
    }
}

fn emit_ccmp_reg(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rn = reg_expr(&ops[0])?;
    let rm = reg_expr(&ops[1])?;
    let (nzcv, cond) = ccmp_nzcv_cond(ops)?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ccmp_reg(#s, #rn, #rm, #nzcv, #cond))?;))
}

fn emit_ccmp_imm(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rn = reg_expr(&ops[0])?;
    let imm5 = imm_expr(&ops[1])?;
    let (nzcv, cond) = ccmp_nzcv_cond(ops)?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ccmp_imm(#s, #rn, #imm5, #nzcv, #cond))?;))
}

fn emit_ccmn_reg(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rn = reg_expr(&ops[0])?;
    let rm = reg_expr(&ops[1])?;
    let (nzcv, cond) = ccmp_nzcv_cond(ops)?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ccmn_reg(#s, #rn, #rm, #nzcv, #cond))?;))
}

fn emit_ccmn_imm(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rn = reg_expr(&ops[0])?;
    let imm5 = imm_expr(&ops[1])?;
    let (nzcv, cond) = ccmp_nzcv_cond(ops)?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ccmn_imm(#s, #rn, #imm5, #nzcv, #cond))?;))
}

fn emit_condsel(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    let cond = cond_expr(&ops[3])?;
    let f = match m {
        "csel" => quote!(aarch64_asm::enc::csel),
        "csinc" => quote!(aarch64_asm::enc::csinc),
        "csinv" => quote!(aarch64_asm::enc::csinv),
        "csneg" => quote!(aarch64_asm::enc::csneg),
        _ => unreachable!(),
    };
    Ok(quote!(#w.emit_word(#f(#s, #rd, #rn, #rm, #cond))?;))
}

fn emit_cset(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rd = reg_expr(&ops[0])?;
    let cond = cond_expr(&ops[1])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::csinc(#s, #rd, 31, 31, #cond ^ 1))?;))
}

fn emit_csetm(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rd = reg_expr(&ops[0])?;
    let cond = cond_expr(&ops[1])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::csinv(#s, #rd, 31, 31, #cond ^ 1))?;))
}

fn emit_mul(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::madd(#s, #rd, #rn, #rm, 31))?;))
}

fn emit_madd(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm, ra) = (
        reg_expr(&ops[0])?,
        reg_expr(&ops[1])?,
        reg_expr(&ops[2])?,
        reg_expr(&ops[3])?,
    );
    Ok(quote!(#w.emit_word(aarch64_asm::enc::madd(#s, #rd, #rn, #rm, #ra))?;))
}

fn emit_msub(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm, ra) = (
        reg_expr(&ops[0])?,
        reg_expr(&ops[1])?,
        reg_expr(&ops[2])?,
        reg_expr(&ops[3])?,
    );
    Ok(quote!(#w.emit_word(aarch64_asm::enc::msub(#s, #rd, #rn, #rm, #ra))?;))
}

fn emit_smull(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::smull(#rd, #rn, #rm))?;))
}

fn emit_umull(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::umull(#rd, #rn, #rm))?;))
}

fn emit_smulh(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::smulh(#rd, #rn, #rm))?;))
}

fn emit_umulh(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::umulh(#rd, #rn, #rm))?;))
}

fn emit_div(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    let f = if m == "sdiv" {
        quote!(aarch64_asm::enc::sdiv)
    } else {
        quote!(aarch64_asm::enc::udiv)
    };
    Ok(quote!(#w.emit_word(#f(#s, #rd, #rn, #rm))?;))
}

fn emit_shift_var(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    let f = match m {
        "lslv" => quote!(aarch64_asm::enc::lslv),
        "lsrv" => quote!(aarch64_asm::enc::lsrv),
        "asrv" => quote!(aarch64_asm::enc::asrv),
        "rorv" => quote!(aarch64_asm::enc::rorv),
        _ => unreachable!(),
    };
    Ok(quote!(#w.emit_word(#f(#s, #rd, #rn, #rm))?;))
}

fn emit_shift_imm(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let imm = imm_expr(&ops[2])?;
    match m {
        "lsl" => Ok(quote! {{
            let __sf = #s;
            let __sh = #imm;
            let __bits = if __sf != 0 { 63u32 } else { 31u32 };
            let __immr = (__bits + 1 - __sh) & __bits;
            let __imms = __bits - __sh;
            #w.emit_word(aarch64_asm::enc::ubfm(__sf, #rd, #rn, __immr, __imms))?;
        }}),
        "lsr" => Ok(quote! {{
            let __sf = #s;
            let __sh = #imm;
            let __bits = if __sf != 0 { 63u32 } else { 31u32 };
            #w.emit_word(aarch64_asm::enc::ubfm(__sf, #rd, #rn, __sh, __bits))?;
        }}),
        "asr" => Ok(quote! {{
            let __sf = #s;
            let __sh = #imm;
            let __bits = if __sf != 0 { 63u32 } else { 31u32 };
            #w.emit_word(aarch64_asm::enc::sbfm(__sf, #rd, #rn, __sh, __bits))?;
        }}),
        _ => unreachable!(),
    }
}

fn emit_bfi(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let (lsb, width) = (imm_expr(&ops[2])?, imm_expr(&ops[3])?);
    Ok(quote! {{
        let __sf = #s;
        let __bits = if __sf != 0 { 64u32 } else { 32u32 };
        let __lsb = #lsb;
        let __width = #width;
        let __immr = (__bits - __lsb) & (__bits - 1);
        let __imms = __width - 1;
        #w.emit_word(aarch64_asm::enc::bfm(__sf, #rd, #rn, __immr, __imms))?;
    }})
}

fn emit_bfxil(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let (lsb, width) = (imm_expr(&ops[2])?, imm_expr(&ops[3])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::bfm(#s, #rd, #rn, #lsb, #lsb + #width - 1))?;))
}

fn emit_ubfiz(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let (lsb, width) = (imm_expr(&ops[2])?, imm_expr(&ops[3])?);
    Ok(quote! {{
        let __sf = #s;
        let __bits = if __sf != 0 { 64u32 } else { 32u32 };
        let __lsb = #lsb;
        let __immr = (__bits - __lsb) & (__bits - 1);
        #w.emit_word(aarch64_asm::enc::ubfm(__sf, #rd, #rn, __immr, #width - 1))?;
    }})
}

fn emit_sbfiz(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let (lsb, width) = (imm_expr(&ops[2])?, imm_expr(&ops[3])?);
    Ok(quote! {{
        let __sf = #s;
        let __bits = if __sf != 0 { 64u32 } else { 32u32 };
        let __lsb = #lsb;
        let __immr = (__bits - __lsb) & (__bits - 1);
        #w.emit_word(aarch64_asm::enc::sbfm(__sf, #rd, #rn, __immr, #width - 1))?;
    }})
}

fn emit_bfc(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rd = reg_expr(&ops[0])?;
    let (lsb, width) = (imm_expr(&ops[1])?, imm_expr(&ops[2])?);
    Ok(quote! {{
        let __sf = #s;
        let __bits = if __sf != 0 { 64u32 } else { 32u32 };
        let __lsb = #lsb;
        let __immr = (__bits - __lsb) & (__bits - 1);
        let __imms = #width - 1;
        #w.emit_word(aarch64_asm::enc::bfm(__sf, #rd, 31, __immr, __imms))?;
    }})
}

fn emit_sbfx(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let (lsb, width) = (imm_expr(&ops[2])?, imm_expr(&ops[3])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::sbfm(#s, #rd, #rn, #lsb, #lsb + #width - 1))?;))
}

fn emit_ubfx(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let (lsb, width) = (imm_expr(&ops[2])?, imm_expr(&ops[3])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ubfm(#s, #rd, #rn, #lsb, #lsb + #width - 1))?;))
}

fn emit_extr(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn, rm) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?, reg_expr(&ops[2])?);
    let lsb = imm_expr(&ops[3])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::extr(#s, #rd, #rn, #rm, #lsb))?;))
}

fn emit_ror_imm(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let amount = imm_expr(&ops[2])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::extr(#s, #rd, #rn, #rn, #amount))?;))
}

fn emit_sxt(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let imms: u32 = match m {
        "sxtb" => 7,
        "sxth" => 15,
        "sxtw" => 31,
        _ => unreachable!(),
    };
    Ok(quote!(#w.emit_word(aarch64_asm::enc::sbfm(#s, #rd, #rn, 0, #imms))?;))
}

fn emit_uxth(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ubfm(0, #rd, #rn, 0, 15))?;))
}

fn emit_uxtw(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ubfm(0, #rd, #rn, 0, 31))?;))
}

fn emit_clz(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::clz(#s, #rd, #rn))?;))
}

fn emit_rbit(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::rbit(#s, #rd, #rn))?;))
}

fn emit_rev(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let is64 = matches!(&ops[0], Operand::XReg(_) | Operand::Xzr | Operand::Sp);
    if is64 {
        Ok(quote!(#w.emit_word(aarch64_asm::enc::rev_x(#rd, #rn))?;))
    } else {
        Ok(quote!(#w.emit_word(aarch64_asm::enc::rev_w(#rd, #rn))?;))
    }
}

fn emit_rev16(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::rev16_gpr(#s, #rd, #rn))?;))
}

fn emit_b_cond(
    cond: u8,
    ops: &[Operand],
    w: &syn::Ident,
    fixups: &mut Fixups,
) -> Result<TokenStream> {
    let c = cond as u32;
    match &ops[0] {
        Operand::Label(LabelRef::Forward(name) | LabelRef::Backward(name)) => {
            let fix_var = fixups.register(name, quote!(aarch64_asm::BranchRelocKind::BCond19));
            Ok(quote! {
                let #fix_var = #w.pos();
                #w.emit_word(aarch64_asm::enc::b_cond(#c, 0))?;
            })
        }
        Operand::Imm(imm) => {
            Ok(quote!(#w.emit_word(aarch64_asm::enc::b_cond(#c, (#imm) as i32))?;))
        }
        _ => Err(Error::new(
            Span::call_site(),
            "b.cond requires label or immediate",
        )),
    }
}

fn emit_branch(
    m: &str,
    ops: &[Operand],
    w: &syn::Ident,
    fixups: &mut Fixups,
) -> Result<TokenStream> {
    match &ops[0] {
        Operand::Label(LabelRef::Forward(name) | LabelRef::Backward(name)) => {
            let fix_var = fixups.register(name, quote!(aarch64_asm::BranchRelocKind::B26));
            let f = if m == "b" {
                quote!(aarch64_asm::enc::b)
            } else {
                quote!(aarch64_asm::enc::bl)
            };
            Ok(quote! {
                let #fix_var = #w.pos();
                #w.emit_word(#f(0))?;
            })
        }
        _ => Err(Error::new(Span::call_site(), "b/bl requires label")),
    }
}

fn emit_cbz_cbnz(
    m: &str,
    ops: &[Operand],
    w: &syn::Ident,
    fixups: &mut Fixups,
) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rt = reg_expr(&ops[0])?;
    match &ops[1] {
        Operand::Label(LabelRef::Forward(name) | LabelRef::Backward(name)) => {
            let fix_var = fixups.register(name, quote!(aarch64_asm::BranchRelocKind::Cbz19));
            let f = if m == "cbz" {
                quote!(aarch64_asm::enc::cbz)
            } else {
                quote!(aarch64_asm::enc::cbnz)
            };
            Ok(quote! {
                let #fix_var = #w.pos();
                #w.emit_word(#f(#s, #rt, 0))?;
            })
        }
        Operand::Imm(imm) => {
            let f = if m == "cbz" {
                quote!(aarch64_asm::enc::cbz)
            } else {
                quote!(aarch64_asm::enc::cbnz)
            };
            Ok(quote!(#w.emit_word(#f(#s, #rt, (#imm) as i32))?;))
        }
        _ => Err(Error::new(Span::call_site(), "cbz/cbnz requires label")),
    }
}

fn mem_base_offset(mem: &MemOp) -> Result<(TokenStream, TokenStream)> {
    let base = reg_expr(&mem.base)?;
    let off = match &mem.offset {
        MemOffset::None => quote!(0i32),
        MemOffset::Imm(e) => quote!((#e) as i32),
        _ => {
            return Err(Error::new(
                Span::call_site(),
                "expected base+imm memory operand",
            ));
        }
    };
    Ok((base, off))
}

fn emit_load_store(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rt = reg_expr(&ops[0])?;
    let mem = match &ops[1] {
        Operand::Mem(m) => m,
        _ => unreachable!(),
    };
    let base = reg_expr(&mem.base)?;

    if matches!(
        m,
        "ldur" | "stur" | "ldurb" | "ldurh" | "ldursb" | "ldursh" | "ldursw" | "sturb" | "sturh"
    ) {
        let raw_off = match &mem.offset {
            MemOffset::None => quote!(0i32),
            MemOffset::Imm(e) => quote!((#e) as i32),
            _ => {
                return Err(Error::new(
                    Span::call_site(),
                    "ldur/stur expects imm offset",
                ));
            }
        };
        let off = checked_signed_offset(m, raw_off, 9);
        let f = match m {
            "ldur" => quote!(aarch64_asm::enc::ldur(#s, #rt, #base, #off)),
            "stur" => quote!(aarch64_asm::enc::stur(#s, #rt, #base, #off)),
            "ldurb" => quote!(aarch64_asm::enc::ldurb(#rt, #base, #off)),
            "ldurh" => quote!(aarch64_asm::enc::ldurh(#rt, #base, #off)),
            "ldursb" => quote!(aarch64_asm::enc::ldursb(#s, #rt, #base, #off)),
            "ldursh" => quote!(aarch64_asm::enc::ldursh(#s, #rt, #base, #off)),
            "ldursw" => quote!(aarch64_asm::enc::ldursw(#rt, #base, #off)),
            "sturb" => quote!(aarch64_asm::enc::sturb(#rt, #base, #off)),
            "sturh" => quote!(aarch64_asm::enc::sturh(#rt, #base, #off)),
            _ => unreachable!(),
        };
        return Ok(quote!(#w.emit_word(#f)?;));
    }

    if let MemOffset::Reg(rm_op, ext) = &mem.offset {
        let rm = reg_expr(rm_op)?;
        let expected_shift = reg_offset_shift_bits(m, &ops[0]);
        let (ext_v, s_v) = match ext {
            Some(MemRegMode::Shift(ShiftKind::Lsl, amt)) => (
                quote!(3u32),
                quote!({
                    let __a = (#amt) as u32;
                    if __a != 0 && __a != #expected_shift {
                        return Err(aarch64_asm::__private::AssembleError::InvalidLoadStoreRegisterOffsetShift {
                            mnemonic: #m,
                            shift: __a,
                            expected: #expected_shift,
                        });
                    }
                    if __a > 0 { 1u32 } else { 0u32 }
                }),
            ),
            Some(MemRegMode::Extend(kind)) => {
                let ext = extend_code(&Operand::Extend(*kind));
                (quote!(#ext), quote!(0u32))
            }
            _ => (quote!(3u32), quote!(0u32)),
        };
        let f = match m {
            "ldr" => quote!(aarch64_asm::enc::ldr_reg(#s, #rt, #base, #rm, #ext_v, #s_v)),
            "str" => quote!(aarch64_asm::enc::str_reg(#s, #rt, #base, #rm, #ext_v, #s_v)),
            "ldrb" => quote!(aarch64_asm::enc::ldrb_reg(#rt, #base, #rm, #ext_v, #s_v)),
            "ldrh" => quote!(aarch64_asm::enc::ldrh_reg(#rt, #base, #rm, #ext_v, #s_v)),
            "ldrsb" => quote!(aarch64_asm::enc::ldrsb_reg(#s, #rt, #base, #rm, #ext_v, #s_v)),
            "ldrsh" => quote!(aarch64_asm::enc::ldrsh_reg(#s, #rt, #base, #rm, #ext_v, #s_v)),
            "ldrsw" => quote!(aarch64_asm::enc::ldrsw_reg(#rt, #base, #rm, #ext_v, #s_v)),
            "strb" => quote!(aarch64_asm::enc::strb_reg(#rt, #base, #rm, #ext_v, #s_v)),
            "strh" => quote!(aarch64_asm::enc::strh_reg(#rt, #base, #rm, #ext_v, #s_v)),
            _ => {
                return Err(Error::new(
                    Span::call_site(),
                    "unsupported reg-offset load/store",
                ));
            }
        };
        return Ok(quote!(#w.emit_word(#f)?;));
    }

    let off = match &mem.offset {
        MemOffset::None => quote!(0i32),
        MemOffset::Imm(e) => quote!((#e) as i32),
        _ => unreachable!(),
    };

    match mem.mode {
        AddrMode::PreIndex => {
            let off = checked_signed_offset(m, off, 9);
            let f = match m {
                "ldr" => quote!(aarch64_asm::enc::ldr_pre(#s, #rt, #base, #off)),
                "str" => quote!(aarch64_asm::enc::str_pre(#s, #rt, #base, #off)),
                "strh" => quote!(aarch64_asm::enc::strh_pre(#rt, #base, #off)),
                _ => return Err(Error::new(Span::call_site(), "unsupported pre-index")),
            };
            Ok(quote!(#w.emit_word(#f)?;))
        }
        AddrMode::PostIndex => {
            let off = checked_signed_offset(m, off, 9);
            let f = match m {
                "ldr" => quote!(aarch64_asm::enc::ldr_post(#s, #rt, #base, #off)),
                "str" => quote!(aarch64_asm::enc::str_post(#s, #rt, #base, #off)),
                "ldrb" => quote!(aarch64_asm::enc::ldrb_post(#rt, #base, #off)),
                "ldrh" => quote!(aarch64_asm::enc::ldrh_post(#rt, #base, #off)),
                "strb" => quote!(aarch64_asm::enc::strb_post(#rt, #base, #off)),
                "strh" => quote!(aarch64_asm::enc::strh_post(#rt, #base, #off)),
                _ => return Err(Error::new(Span::call_site(), "unsupported post-index")),
            };
            Ok(quote!(#w.emit_word(#f)?;))
        }
        AddrMode::Offset => {
            let scaled_off = match m {
                "ldr" | "str" => quote!({
                    let __off = (#off) as i32;
                    let __scale = if #s != 0 { 8u32 } else { 4u32 };
                    let Some(__encoded) =
                        aarch64_asm::__private::encode_unsigned_offset(__off, __scale)
                    else {
                        return Err(aarch64_asm::__private::AssembleError::InvalidImmediate {
                            mnemonic: #m,
                            value: __off as u64,
                        });
                    };
                    __encoded
                }),
                "ldrsw" => scaled_offset(m, &off, 4),
                "ldrh" | "ldrsh" | "strh" => scaled_offset(m, &off, 2),
                "ldrb" | "ldrsb" | "strb" => scaled_offset(m, &off, 1),
                _ => unreachable!(),
            };
            let f = match m {
                "ldr" => quote!(aarch64_asm::enc::ldr_uoff(#s, #rt, #base, #scaled_off)),
                "str" => quote!(aarch64_asm::enc::str_uoff(#s, #rt, #base, #scaled_off)),
                "ldrb" => quote!(aarch64_asm::enc::ldrb_uoff(#rt, #base, #scaled_off)),
                "ldrh" => quote!(aarch64_asm::enc::ldrh_uoff(#rt, #base, #scaled_off)),
                "ldrsb" => quote!(aarch64_asm::enc::ldrsb_uoff(#s, #rt, #base, #scaled_off)),
                "ldrsh" => quote!(aarch64_asm::enc::ldrsh_uoff(#s, #rt, #base, #scaled_off)),
                "ldrsw" => quote!(aarch64_asm::enc::ldrsw_uoff(#rt, #base, #scaled_off)),
                "strb" => quote!(aarch64_asm::enc::strb_uoff(#rt, #base, #scaled_off)),
                "strh" => quote!(aarch64_asm::enc::strh_uoff(#rt, #base, #scaled_off)),
                _ => unreachable!(),
            };
            Ok(quote!(#w.emit_word(#f)?;))
        }
    }
}

fn scaled_offset(mnemonic: &str, offset: &TokenStream, scale: u32) -> TokenStream {
    quote!({
        let __off = (#offset) as i32;
        let Some(__encoded) =
            aarch64_asm::__private::encode_unsigned_offset(__off, #scale)
        else {
            return Err(aarch64_asm::__private::AssembleError::InvalidImmediate {
                mnemonic: #mnemonic,
                value: __off as u64,
            });
        };
        __encoded
    })
}

fn checked_signed_offset(mnemonic: &str, offset: TokenStream, bits: u8) -> TokenStream {
    quote!({
        let __off = #offset;
        let Some(__encoded) =
            aarch64_asm::__private::encode_signed_immediate(__off, #bits)
        else {
            return Err(aarch64_asm::__private::AssembleError::InvalidImmediate {
                mnemonic: #mnemonic,
                value: __off as u64,
            });
        };
        __encoded
    })
}

fn emit_ldp_stp(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rt, rt2) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let mem = match &ops[2] {
        Operand::Mem(m) => m,
        _ => unreachable!(),
    };
    let base = reg_expr(&mem.base)?;
    let off = match &mem.offset {
        MemOffset::None => quote!(0i32),
        MemOffset::Imm(e) => quote!((#e) as i32),
        _ => return Err(Error::new(Span::call_site(), "ldp/stp expects imm offset")),
    };
    let scaled_off = quote!({
        let __off = #off;
        let __scale = if #s != 0 { 8i32 } else { 4i32 };
        __off / __scale
    });
    let is_load = m == "ldp";
    match mem.mode {
        AddrMode::Offset => {
            let f = if is_load {
                quote!(aarch64_asm::enc::ldp_off)
            } else {
                quote!(aarch64_asm::enc::stp_off)
            };
            Ok(quote!(#w.emit_word(#f(#s, #rt, #rt2, #base, #scaled_off))?;))
        }
        AddrMode::PreIndex => {
            let f = if is_load {
                quote!(aarch64_asm::enc::ldp_pre)
            } else {
                quote!(aarch64_asm::enc::stp_pre)
            };
            Ok(quote!(#w.emit_word(#f(#s, #rt, #rt2, #base, #scaled_off))?;))
        }
        AddrMode::PostIndex => {
            let f = if is_load {
                quote!(aarch64_asm::enc::ldp_post)
            } else {
                quote!(aarch64_asm::enc::stp_post)
            };
            Ok(quote!(#w.emit_word(#f(#s, #rt, #rt2, #base, #scaled_off))?;))
        }
    }
}

fn emit_prfm(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let rt = imm_expr(&ops[0])?;
    let mem = match &ops[1] {
        Operand::Mem(m) => m,
        _ => return Err(Error::new(Span::call_site(), "prfm expects memory")),
    };
    let base = reg_expr(&mem.base)?;
    let off = match &mem.offset {
        MemOffset::None => quote!(0u32),
        MemOffset::Imm(e) => quote!((#e) as u32),
        _ => return Err(Error::new(Span::call_site(), "prfm expects imm offset")),
    };
    Ok(quote! {{
        let __off = #off / 8u32;
        #w.emit_word(aarch64_asm::enc::prfm_uoff(#rt, #base, __off))?;
    }})
}

fn emit_mrs(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let rt = reg_expr(&ops[0])?;
    match &ops[1] {
        Operand::SysReg(v) => {
            let sysreg = *v;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::mrs(#rt, #sysreg))?;))
        }
        Operand::SReg(expr) => {
            Ok(quote!(#w.emit_word(aarch64_asm::enc::mrs(#rt, (#expr) as u32))?;))
        }
        _ => Err(Error::new(Span::call_site(), "mrs expects sysreg")),
    }
}

fn emit_msr(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    match &ops[0] {
        Operand::SysReg(v) => {
            let sysreg = *v;
            let rt = reg_expr(&ops[1])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::msr(#sysreg, #rt))?;))
        }
        Operand::SReg(expr) => {
            let rt = reg_expr(&ops[1])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::msr((#expr) as u32, #rt))?;))
        }
        _ => Err(Error::new(Span::call_site(), "msr expects sysreg")),
    }
}

fn emit_dmb(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let crm = match &ops[0] {
        Operand::BarrierOpt(v) => *v as u32,
        Operand::Imm(e) => return Ok(quote!(#w.emit_word(aarch64_asm::enc::dmb((#e) as u32))?;)),
        _ => return Err(Error::new(Span::call_site(), "dmb expects barrier option")),
    };
    Ok(quote!(#w.emit_word(aarch64_asm::enc::dmb(#crm))?;))
}

fn emit_dsb(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let crm = match &ops[0] {
        Operand::BarrierOpt(v) => *v as u32,
        Operand::Imm(e) => return Ok(quote!(#w.emit_word(aarch64_asm::enc::dsb((#e) as u32))?;)),
        _ => return Err(Error::new(Span::call_site(), "dsb expects barrier option")),
    };
    Ok(quote!(#w.emit_word(aarch64_asm::enc::dsb(#crm))?;))
}

fn emit_dc(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let register = reg_expr(&ops[1])?;
    match &ops[0] {
        Operand::CacheOp(CacheOp::Cvac) => {
            Ok(quote!(#w.emit_word(aarch64_asm::enc::dc_cvac(#register))?;))
        }
        Operand::CacheOp(CacheOp::Civac) => {
            Ok(quote!(#w.emit_word(aarch64_asm::enc::dc_civac(#register))?;))
        }
        _ => Err(Error::new(
            Span::call_site(),
            "dc expects a supported cache operation",
        )),
    }
}

fn emit_rmif(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let rn = reg_expr(&ops[0])?;
    let shift = imm_expr(&ops[1])?;
    let mask = imm_expr(&ops[2])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::rmif(#rn, #shift, #mask))?;))
}

fn emit_movzk(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rd = reg_expr(&ops[0])?;
    let imm16 = imm_expr(&ops[1])?;
    let hw = imm_expr(&ops[2])?;
    let f = match m {
        "movz" => quote!(aarch64_asm::enc::movz),
        "movk" => quote!(aarch64_asm::enc::movk),
        "movn" => quote!(aarch64_asm::enc::movn),
        _ => unreachable!(),
    };
    Ok(quote!(#w.emit_word(#f(#s, #rd, #imm16, #hw))?;))
}

fn atomic_size_suffix(m: &str, ops: &[Operand]) -> TokenStream {
    if m.ends_with('b') {
        quote!(0u32)
    } else if m.ends_with('h') {
        quote!(1u32)
    } else {
        let s = sf(&ops[0]);
        quote!(if #s != 0 { 3u32 } else { 2u32 })
    }
}

fn emit_atomic_lse(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let size = atomic_size_suffix(m, ops);
    let rs = reg_expr(&ops[0])?;
    let rt = reg_expr(&ops[1])?;
    let rn = mem_or_reg_base(&ops[2])?;
    let base = m
        .strip_suffix('b')
        .or_else(|| m.strip_suffix('h'))
        .unwrap_or(m);
    let f = match base {
        "ldaddal" => quote!(aarch64_asm::enc::ldaddal),
        "ldclral" => quote!(aarch64_asm::enc::ldclral),
        "ldeoral" => quote!(aarch64_asm::enc::ldeoral),
        "ldsetal" => quote!(aarch64_asm::enc::ldsetal),
        "swpal" => quote!(aarch64_asm::enc::swpal),
        _ => return Err(Error::new(Span::call_site(), "unknown atomic op")),
    };
    Ok(quote!(#w.emit_word(#f(#size, #rs, #rt, #rn))?;))
}

fn emit_cas(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let size = atomic_size_suffix(m, ops);
    let rs = reg_expr(&ops[0])?;
    let rt = reg_expr(&ops[1])?;
    let rn = mem_or_reg_base(&ops[2])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::casal(#size, #rs, #rt, #rn))?;))
}

fn emit_caspal(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    match (&ops[1], &ops[2]) {
        (Operand::Mem(m), _) => {
            let rt = reg_expr(&ops[0])?;
            let rs = reg_expr(&ops[2])?;
            let rn = reg_expr(&m.base)?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::caspal(#s, #rs, #rt, #rn))?;))
        }
        (_, Operand::Mem(m)) => {
            let rs = reg_expr(&ops[0])?;
            let rt = reg_expr(&ops[1])?;
            let rn = reg_expr(&m.base)?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::caspal(#s, #rs, #rt, #rn))?;))
        }
        _ => {
            let rt = reg_expr(&ops[0])?;
            let rn = reg_expr(&ops[1])?;
            let rs = reg_expr(&ops[2])?;
            Ok(quote!(#w.emit_word(aarch64_asm::enc::caspal(#s, #rs, #rt, #rn))?;))
        }
    }
}

fn emit_caspal5(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rs, rs2) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let (rt, rt2) = (reg_expr(&ops[2])?, reg_expr(&ops[3])?);
    let rn = mem_or_reg_base(&ops[4])?;
    let _ = (rs2, rt2);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::caspal(#s, #rs, #rt, #rn))?;))
}

fn mem_or_reg_base(op: &Operand) -> Result<TokenStream> {
    match op {
        Operand::Mem(m) => reg_expr(&m.base),
        _ => reg_expr(op),
    }
}

fn emit_ldaxr(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let size = atomic_size_suffix(m, ops);
    let rt = reg_expr(&ops[0])?;
    let rn = mem_or_reg_base(&ops[1])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ldaxr(#size, #rt, #rn))?;))
}

fn emit_stlxr(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let size = atomic_size_suffix(m, ops);
    let rt = reg_expr(&ops[0])?;
    let rn = mem_or_reg_base(&ops[1])?;
    let rs = reg_expr(&ops[2])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::stlxr(#size, #rs, #rt, #rn))?;))
}

fn emit_ldaxp(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let (rt, rt2) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let rn = mem_or_reg_base(&ops[2])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ldaxp(#s, #rt, #rt2, #rn))?;))
}

fn emit_stlxp(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (s, rs, rt, rt2, rn) = if matches!(ops[3], Operand::Mem(_)) {
        (
            sf(&ops[1]),
            reg_expr(&ops[0])?,
            reg_expr(&ops[1])?,
            reg_expr(&ops[2])?,
            mem_or_reg_base(&ops[3])?,
        )
    } else {
        (
            sf(&ops[0]),
            reg_expr(&ops[3])?,
            reg_expr(&ops[0])?,
            reg_expr(&ops[1])?,
            mem_or_reg_base(&ops[2])?,
        )
    };
    Ok(quote!(#w.emit_word(aarch64_asm::enc::stlxp(#s, #rs, #rt, #rt2, #rn))?;))
}

fn emit_ldar(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let size = atomic_size_suffix(m, ops);
    let rt = reg_expr(&ops[0])?;
    let rn = mem_or_reg_base(&ops[1])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ldar(#size, #rt, #rn))?;))
}

fn emit_stlr(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let size = atomic_size_suffix(m, ops);
    let rt = reg_expr(&ops[0])?;
    let rn = mem_or_reg_base(&ops[1])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::stlr(#size, #rt, #rn))?;))
}

fn emit_ldapr(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let size = atomic_size_suffix(m, ops);
    let rt = reg_expr(&ops[0])?;
    let rn = mem_or_reg_base(&ops[1])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ldapr(#size, #rt, #rn))?;))
}

fn emit_ldapur(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let size = atomic_size_suffix(m, ops);
    let s = sf(&ops[0]);
    let rt = reg_expr(&ops[0])?;
    let mem = match &ops[1] {
        Operand::Mem(m) => m,
        _ => return Err(Error::new(Span::call_site(), "expected memory")),
    };
    let (base, off) = mem_base_offset(mem)?;
    let f = match m {
        "ldapursb" => quote!(aarch64_asm::enc::ldapursb(#s, #rt, #base, #off)),
        "ldapursh" => quote!(aarch64_asm::enc::ldapursh(#s, #rt, #base, #off)),
        "ldapursw" => quote!(aarch64_asm::enc::ldapursw(#rt, #base, #off)),
        _ => quote!(aarch64_asm::enc::ldapur(#size, #rt, #base, #off)),
    };
    Ok(quote!(#w.emit_word(#f)?;))
}

fn emit_stlur(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let size = atomic_size_suffix(m, ops);
    let rt = reg_expr(&ops[0])?;
    let mem = match &ops[1] {
        Operand::Mem(m) => m,
        _ => return Err(Error::new(Span::call_site(), "expected memory")),
    };
    let (base, off) = mem_base_offset(mem)?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::stlur(#size, #rt, #base, #off))?;))
}

fn emit_simd_or_fp(inst: &Instruction, w: &syn::Ident, fixups: &mut Fixups) -> Result<TokenStream> {
    let ops = &inst.operands;
    let m = inst.mnemonic.as_str();

    match (m, ops.len()) {
        ("tbz", 3) => emit_tbz_tbnz("tbz", ops, w, fixups),
        ("tbnz", 3) => emit_tbz_tbnz("tbnz", ops, w, fixups),

        ("ldr" | "str" | "ldur" | "stur", 2) if is_vreg(&ops[0]) && is_mem(&ops[1]) => {
            emit_simd_load_store(m, ops, w)
        }
        ("ld1" | "st1", 2) if is_vreg(&ops[0]) && is_mem(&ops[1]) => {
            emit_simd_lane_load_store(m, ops, w)
        }
        ("ldp" | "stp" | "ldnp" | "stnp", 3) if is_vreg(&ops[0]) => emit_simd_ldp_stp(m, ops, w),

        ("add", 3) if is_vreg(&ops[0]) => emit_vec_3same("add_vec", ops, w),
        ("sub", 3) if is_vreg(&ops[0]) => emit_vec_3same("sub_vec", ops, w),
        ("and", 3) if is_vreg(&ops[0]) => emit_vec_bitwise("and_vec", ops, w),
        ("orr", 3) if is_vreg(&ops[0]) => emit_vec_bitwise("orr_vec", ops, w),
        ("eor", 3) if is_vreg(&ops[0]) => emit_vec_bitwise("eor_vec", ops, w),
        ("bsl", 3) if is_vreg(&ops[0]) => emit_vec_bitwise("bsl_vec", ops, w),
        ("bit", 3) if is_vreg(&ops[0]) => emit_vec_bitwise("bit_vec", ops, w),
        ("bif", 3) if is_vreg(&ops[0]) => emit_vec_bitwise("bif_vec", ops, w),
        ("cmeq", 3) if is_vreg(&ops[0]) => emit_vec_3same("cmeq_vec", ops, w),
        ("cmgt", 3) if is_vreg(&ops[0]) => emit_vec_3same("cmgt_vec", ops, w),
        ("cmhi", 3) if is_vreg(&ops[0]) => emit_vec_3same("cmhi_vec", ops, w),
        ("cmge", 3) if is_vreg(&ops[0]) => emit_vec_3same("cmge_vec", ops, w),
        ("cmhs", 3) if is_vreg(&ops[0]) => emit_vec_3same("cmhs_vec", ops, w),
        ("addp", 3) if is_vreg(&ops[0]) => emit_vec_3same("addp_vec", ops, w),
        ("smax", 3) if is_vreg(&ops[0]) => emit_vec_3same("smax_vec", ops, w),
        ("smin", 3) if is_vreg(&ops[0]) => emit_vec_3same("smin_vec", ops, w),
        ("umax", 3) if is_vreg(&ops[0]) => emit_vec_3same("umax_vec", ops, w),
        ("umin", 3) if is_vreg(&ops[0]) => emit_vec_3same("umin_vec", ops, w),
        ("sqadd", 3) if is_vreg(&ops[0]) => emit_vec_3same("sqadd_vec", ops, w),
        ("uqadd", 3) if is_vreg(&ops[0]) => emit_vec_3same("uqadd_vec", ops, w),
        ("sqsub", 3) if is_vreg(&ops[0]) => emit_vec_3same("sqsub_vec", ops, w),
        ("uqsub", 3) if is_vreg(&ops[0]) => emit_vec_3same("uqsub_vec", ops, w),
        ("sqrdmulh", 3) if is_vreg(&ops[0]) => emit_vec_3same("sqrdmulh_vec", ops, w),
        ("sshl", 3) if is_vreg(&ops[0]) => emit_vec_3same("sshl_vec", ops, w),
        ("ushl", 3) if is_vreg(&ops[0]) => emit_vec_3same("ushl_vec", ops, w),
        ("urhadd", 3) if is_vreg(&ops[0]) => emit_vec_3same("urhadd_vec", ops, w),
        ("uabd", 3) if is_vreg(&ops[0]) => emit_vec_3same("uabd_vec", ops, w),
        ("mul", 3) if is_vreg(&ops[0]) => emit_vec_3same("mul_vec", ops, w),

        ("smull" | "smull2", 3) if is_vreg(&ops[0]) => emit_vec_3diff(m, ops, w),
        ("umull" | "umull2", 3) if is_vreg(&ops[0]) => emit_vec_3diff(m, ops, w),
        ("pmull" | "pmull2", 3) if is_vreg(&ops[0]) => emit_pmull(m, ops, w),
        ("uabdl" | "uabdl2", 3) if is_vreg(&ops[0]) => emit_vec_3diff(m, ops, w),

        ("abs", 2) if is_vreg(&ops[0]) => emit_vec_2misc("abs_vec", ops, w),
        ("neg", 2) if is_vreg(&ops[0]) => emit_vec_2misc("neg_vec", ops, w),
        ("not", 2) if is_vreg(&ops[0]) => emit_vec_not(ops, w),
        ("cnt", 2) if is_vreg(&ops[0]) => emit_vec_2misc("cnt_vec", ops, w),
        ("rev64", 2) if is_vreg(&ops[0]) => emit_vec_2misc("rev64_vec", ops, w),
        ("rev32", 2) if is_vreg(&ops[0]) => emit_vec_2misc("rev32_vec", ops, w),
        ("saddlp", 2) if is_vreg(&ops[0]) => emit_vec_2misc("saddlp_vec", ops, w),
        ("uaddlp", 2) if is_vreg(&ops[0]) => emit_vec_2misc("uaddlp_vec", ops, w),
        ("sqxtn" | "sqxtn2", 2) if is_vreg(&ops[0]) => emit_vec_narrow("sqxtn_vec", m, ops, w),
        ("sqxtun" | "sqxtun2", 2) if is_vreg(&ops[0]) => emit_vec_narrow("sqxtun_vec", m, ops, w),
        ("uqxtn" | "uqxtn2", 2) if is_vreg(&ops[0]) => emit_vec_narrow("uqxtn_vec", m, ops, w),
        ("xtn" | "xtn2", 2) if is_vreg(&ops[0]) => emit_vec_narrow("xtn_vec", m, ops, w),

        ("addv", 2) if is_vreg(&ops[0]) => emit_vec_across("addv_vec", ops, w),
        ("umaxv", 2) if is_vreg(&ops[0]) => emit_vec_across("umaxv_vec", ops, w),
        ("uminv", 2) if is_vreg(&ops[0]) => emit_vec_across("uminv_vec", ops, w),

        ("movi", 2 | 3) if is_vreg(&ops[0]) && is_imm(&ops[1]) => emit_movi(ops, w),

        ("shl", 3) if is_vreg(&ops[0]) => emit_vec_shift_imm("shl_vec", ops, w),
        ("sli", 3) if is_vreg(&ops[0]) => emit_vec_shift_imm("sli_vec", ops, w),
        ("uqshl", 3) if is_vreg(&ops[0]) => emit_vec_shift_imm("uqshl_vec", ops, w),
        ("sshr", 3) if is_vreg(&ops[0]) => emit_vec_shift_imm("sshr_vec", ops, w),
        ("ushr", 3) if is_vreg(&ops[0]) => emit_vec_shift_imm("ushr_vec", ops, w),
        ("usra", 3) if is_vreg(&ops[0]) => emit_vec_shift_imm("usra_vec", ops, w),
        ("sqshl", 3) if is_vreg(&ops[0]) => emit_vec_shift_imm("sqshl_vec", ops, w),
        ("srshr", 3) if is_vreg(&ops[0]) => emit_vec_shift_imm("srshr_vec", ops, w),
        ("rshrn" | "rshrn2", 3) if is_vreg(&ops[0]) => {
            emit_vec_shift_narrow("rshrn_vec", m, ops, w)
        }
        ("sqshrn" | "sqshrn2", 3) if is_vreg(&ops[0]) => {
            emit_vec_shift_narrow("sqshrn_vec", m, ops, w)
        }
        ("uqshrn" | "uqshrn2", 3) if is_vreg(&ops[0]) => {
            emit_vec_shift_narrow("uqshrn_vec", m, ops, w)
        }

        ("sxtl" | "sxtl2", 2) if is_vreg(&ops[0]) => emit_vec_long("sxtl_vec", m, ops, w),
        ("uxtl" | "uxtl2", 2) if is_vreg(&ops[0]) => emit_vec_long("uxtl_vec", m, ops, w),

        ("tbl" | "tbx", 3) if is_vreg(&ops[0]) => emit_table(m, ops, w),
        ("trn1", 3) if is_vreg(&ops[0]) => emit_vec_perm("trn1_vec", ops, w),
        ("trn2", 3) if is_vreg(&ops[0]) => emit_vec_perm("trn2_vec", ops, w),
        ("uzp1", 3) if is_vreg(&ops[0]) => emit_vec_perm("uzp1_vec", ops, w),
        ("uzp2", 3) if is_vreg(&ops[0]) => emit_vec_perm("uzp2_vec", ops, w),
        ("zip1", 3) if is_vreg(&ops[0]) => emit_vec_perm("zip1_vec", ops, w),
        ("zip2", 3) if is_vreg(&ops[0]) => emit_vec_perm("zip2_vec", ops, w),
        ("ext", 4) if is_vreg(&ops[0]) => emit_ext(ops, w),

        ("dup", 2) if is_vreg(&ops[0]) && is_vreg(&ops[1]) => emit_dup_elem(ops, w),
        ("dup", 2) if is_vreg(&ops[0]) && is_gpr(&ops[1]) => emit_dup_gpr(ops, w),
        ("ins", 2) if is_vreg(&ops[0]) && is_vreg(&ops[1]) => emit_ins_elem(ops, w),
        ("ins", 2) if is_vreg(&ops[0]) && is_gpr(&ops[1]) => emit_ins_gpr(ops, w),
        ("umov", 2) if is_gpr(&ops[0]) && is_vreg(&ops[1]) => emit_umov(ops, w),
        ("smov", 2) if is_gpr(&ops[0]) && is_vreg(&ops[1]) => emit_smov(ops, w),

        ("fadd", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fadd_vec", ops, w),
        ("fcadd", 4) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fcadd(ops, w),
        ("fsub", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fsub_vec", ops, w),
        ("fmul", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fmul_vec", ops, w),
        ("fmla", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fmla_vec", ops, w),
        ("fmls", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fmls_vec", ops, w),
        ("fdiv", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fdiv_vec", ops, w),
        ("fsqrt", 2) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_2("fsqrt_vec", ops, w),
        ("frecpe", 2) if is_vreg(&ops[0]) && has_arr(&ops[0]) => {
            emit_fp_vec_2("frecpe_vec", ops, w)
        }
        ("frecps", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => {
            emit_fp_vec_3("frecps_vec", ops, w)
        }
        ("frsqrte", 2) if is_vreg(&ops[0]) && has_arr(&ops[0]) => {
            emit_fp_vec_2("frsqrte_vec", ops, w)
        }
        ("frsqrts", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => {
            emit_fp_vec_3("frsqrts_vec", ops, w)
        }
        ("fneg", 2) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_2("fneg_vec", ops, w),
        ("faddp", 3) if is_vreg(&ops[0]) => emit_fp_vec_3("faddp_vec", ops, w),
        ("fcmeq", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fcmeq_vec", ops, w),
        ("fcmge", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fcmge_vec", ops, w),
        ("fcmgt", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fcmgt_vec", ops, w),
        ("fmax", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fmax_vec", ops, w),
        ("fmin", 3) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_3("fmin_vec", ops, w),
        ("bic", 3) if is_vreg(&ops[0]) => emit_vec_bitwise("bic_vec", ops, w),
        ("cnt", 2) if is_vreg(&ops[0]) => emit_vec_2misc("cnt_vec", ops, w),
        ("umov", 3)
            if is_gpr(&ops[0]) && (is_vreg(&ops[1]) || matches!(&ops[1], Operand::BReg(_))) =>
        {
            emit_umov(ops, w)
        }
        ("fcvtl" | "fcvtl2", 2) if is_vreg(&ops[0]) => emit_fp_vec_cvt("fcvtl_vec", m, ops, w),
        ("fcvtn" | "fcvtn2", 2) if is_vreg(&ops[0]) => emit_fp_vec_cvt("fcvtn_vec", m, ops, w),
        ("fcvtns", 2) if is_vreg(&ops[0]) && has_arr(&ops[0]) => {
            emit_fp_vec_2("fcvtns_vec", ops, w)
        }
        ("fcvtms", 2) if is_vreg(&ops[0]) && has_arr(&ops[0]) => {
            emit_fp_vec_2("fcvtms_vec", ops, w)
        }
        ("fcvtps", 2) if is_vreg(&ops[0]) && has_arr(&ops[0]) => {
            emit_fp_vec_2("fcvtps_vec", ops, w)
        }
        ("fcvtzs", 2) if is_vreg(&ops[0]) && has_arr(&ops[0]) => {
            emit_fp_vec_2("fcvtzs_vec", ops, w)
        }
        ("scvtf", 2) if is_vreg(&ops[0]) && has_arr(&ops[0]) => emit_fp_vec_2("scvtf_vec", ops, w),

        ("fadd", 3) if is_fp_scalar(&ops[0]) => emit_fp_scalar_3("fadd_scalar", ops, w),
        ("fsub", 3) if is_fp_scalar(&ops[0]) => emit_fp_scalar_3("fsub_scalar", ops, w),
        ("fmul", 3) if is_fp_scalar(&ops[0]) => emit_fp_scalar_3("fmul_scalar", ops, w),
        ("fdiv", 3) if is_fp_scalar(&ops[0]) => emit_fp_scalar_3("fdiv_scalar", ops, w),
        ("fmax", 3) if is_fp_scalar(&ops[0]) => emit_fp_scalar_3("fmax_scalar", ops, w),
        ("fmin", 3) if is_fp_scalar(&ops[0]) => emit_fp_scalar_3("fmin_scalar", ops, w),
        ("fmadd", 4) if is_fp_scalar(&ops[0]) => emit_fp_scalar_4("fmadd_scalar", ops, w),
        ("fmsub", 4) if is_fp_scalar(&ops[0]) => emit_fp_scalar_4("fmsub_scalar", ops, w),
        ("fnmadd", 4) if is_fp_scalar(&ops[0]) => emit_fp_scalar_4("fnmadd_scalar", ops, w),
        ("fnmsub", 4) if is_fp_scalar(&ops[0]) => emit_fp_scalar_4("fnmsub_scalar", ops, w),
        ("fsqrt", 2) if is_fp_scalar(&ops[0]) => emit_fp_scalar_2("fsqrt_scalar", ops, w),
        ("frecpe", 2) if is_fp_scalar(&ops[0]) => emit_fp_scalar_2("frecpe_scalar", ops, w),
        ("frecps", 3) if is_fp_scalar(&ops[0]) => emit_fp_scalar_3("frecps_scalar", ops, w),
        ("frsqrte", 2) if is_fp_scalar(&ops[0]) => emit_fp_scalar_2("frsqrte_scalar", ops, w),
        ("frsqrts", 3) if is_fp_scalar(&ops[0]) => emit_fp_scalar_3("frsqrts_scalar", ops, w),
        ("fabs", 2) if is_fp_scalar(&ops[0]) => emit_fp_scalar_2("fabs_scalar", ops, w),
        ("fneg", 2) if is_fp_scalar(&ops[0]) => emit_fp_scalar_2("fneg_scalar", ops, w),
        ("fcmp", 2) if is_fp_scalar(&ops[0]) => emit_fcmp(ops, w, false),
        ("fcmpe", 2) if is_fp_scalar(&ops[0]) => emit_fcmp(ops, w, true),
        ("fcsel", 4) if is_fp_scalar(&ops[0]) => emit_fcsel(ops, w),
        ("fcvt", 2) if is_fp_scalar(&ops[0]) => emit_fcvt(ops, w),
        ("fcvtzs", 2) if is_gpr(&ops[0]) => emit_fcvtzs_scalar(ops, w),
        ("fcvtns", 2) if is_gpr(&ops[0]) => emit_fcvtns_scalar(ops, w),
        ("scvtf", 2) if is_fp_scalar(&ops[0]) => emit_scvtf_scalar(ops, w),
        ("fmov", 2) if is_fp_scalar(&ops[0]) && is_fp_scalar(&ops[1]) => emit_fmov_reg(ops, w),
        ("fmov", 2) if is_gpr(&ops[0]) && is_fp_scalar(&ops[1]) => emit_fmov_to_gpr(ops, w),
        ("fmov", 2) if is_fp_scalar(&ops[0]) && is_gpr(&ops[1]) => emit_fmov_from_gpr(ops, w),
        ("fmov", 2) if is_fp_scalar(&ops[0]) && is_imm(&ops[1]) => emit_fmov_imm(ops, w),

        ("frintn", 2) => emit_frint("frintn_scalar", ops, w),
        ("frintp", 2) => emit_frint("frintp_scalar", ops, w),
        ("frintm", 2) => emit_frint("frintm_scalar", ops, w),
        ("frintz", 2) => emit_frint("frintz_scalar", ops, w),
        ("frinti", 2) => emit_frint("frinti_scalar", ops, w),
        ("frintx", 2) => emit_frint("frintx_scalar", ops, w),
        ("frint32z", 2) => emit_frint("frint32z_scalar", ops, w),
        ("frint32x", 2) => emit_frint("frint32x_scalar", ops, w),
        ("frint64z", 2) => emit_frint("frint64z_scalar", ops, w),
        ("frint64x", 2) => emit_frint("frint64x_scalar", ops, w),

        ("aese", 2) => {
            let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::aese(#rd, #rn))?;))
        }
        ("aesd", 2) => {
            let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::aesd(#rd, #rn))?;))
        }
        ("aesmc", 2) => {
            let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::aesmc(#rd, #rn))?;))
        }
        ("aesimc", 2) => {
            let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::aesimc(#rd, #rn))?;))
        }
        ("sha1c", 3) => {
            let (rd, rn, rm) = (
                vreg_expr(&ops[0])?,
                vreg_expr(&ops[1])?,
                vreg_expr(&ops[2])?,
            );
            Ok(quote!(#w.emit_word(aarch64_asm::enc::sha1c(#rd, #rn, #rm))?;))
        }
        ("sha1m", 3) => {
            let (rd, rn, rm) = (
                vreg_expr(&ops[0])?,
                vreg_expr(&ops[1])?,
                vreg_expr(&ops[2])?,
            );
            Ok(quote!(#w.emit_word(aarch64_asm::enc::sha1m(#rd, #rn, #rm))?;))
        }
        ("sha1p", 3) => {
            let (rd, rn, rm) = (
                vreg_expr(&ops[0])?,
                vreg_expr(&ops[1])?,
                vreg_expr(&ops[2])?,
            );
            Ok(quote!(#w.emit_word(aarch64_asm::enc::sha1p(#rd, #rn, #rm))?;))
        }
        ("sha1h", 2) => {
            let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::sha1h(#rd, #rn))?;))
        }
        ("sha1su1", 2) => {
            let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::sha1su1(#rd, #rn))?;))
        }
        ("sha256h", 3) => {
            let (rd, rn, rm) = (
                vreg_expr(&ops[0])?,
                vreg_expr(&ops[1])?,
                vreg_expr(&ops[2])?,
            );
            Ok(quote!(#w.emit_word(aarch64_asm::enc::sha256h(#rd, #rn, #rm))?;))
        }
        ("sha256h2", 3) => {
            let (rd, rn, rm) = (
                vreg_expr(&ops[0])?,
                vreg_expr(&ops[1])?,
                vreg_expr(&ops[2])?,
            );
            Ok(quote!(#w.emit_word(aarch64_asm::enc::sha256h2(#rd, #rn, #rm))?;))
        }
        ("sha256su0", 2) => {
            let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::sha256su0(#rd, #rn))?;))
        }
        ("sha256su1", 3) => {
            let (rd, rn, rm) = (
                vreg_expr(&ops[0])?,
                vreg_expr(&ops[1])?,
                vreg_expr(&ops[2])?,
            );
            Ok(quote!(#w.emit_word(aarch64_asm::enc::sha256su1(#rd, #rn, #rm))?;))
        }

        ("rev32", 2) if is_gpr(&ops[0]) => {
            let (rd, rn) = (reg_expr(&ops[0])?, reg_expr(&ops[1])?);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::rev32(#rd, #rn))?;))
        }

        ("ldr" | "str", 2) if is_gpr(&ops[0]) && is_label(&ops[1]) => {
            emit_ldr_literal(m, ops, w, fixups)
        }

        _ => Err(Error::new(
            Span::call_site(),
            format!("unsupported instruction: {m}/{}", ops.len()),
        )),
    }
}

fn is_vreg(op: &Operand) -> bool {
    matches!(
        op,
        Operand::VReg { .. } | Operand::SReg(_) | Operand::DReg(_) | Operand::QReg(_)
    )
}

fn is_fp_scalar(op: &Operand) -> bool {
    matches!(op, Operand::SReg(_) | Operand::DReg(_))
}

fn has_arr(op: &Operand) -> bool {
    matches!(op, Operand::VReg { arr: Some(_), .. })
}

fn vec_q_size(op: &Operand) -> Result<(TokenStream, TokenStream)> {
    match op {
        Operand::VReg { arr: Some(a), .. } => {
            let q = a.q();
            let size = a.size();
            Ok((quote!(#q), quote!(#size)))
        }
        _ => Err(Error::new(Span::call_site(), "expected V(n).arr")),
    }
}

fn vec_q(op: &Operand) -> Result<TokenStream> {
    match op {
        Operand::VReg { arr: Some(a), .. } => {
            let q = a.q();
            Ok(quote!(#q))
        }
        _ => Err(Error::new(Span::call_site(), "expected V(n).arr")),
    }
}

fn fp_ftype(op: &Operand) -> TokenStream {
    match op {
        Operand::SReg(_) => quote!(0u32),
        Operand::DReg(_) => quote!(1u32),
        _ => quote!(0u32),
    }
}

fn simd_size_opc(op: &Operand) -> (TokenStream, TokenStream) {
    match op {
        Operand::SReg(_) => (quote!(2u32), quote!(0u32)),
        Operand::DReg(_) => (quote!(3u32), quote!(0u32)),
        Operand::QReg(_) => (quote!(0u32), quote!(2u32)),
        Operand::VReg { arr: Some(a), .. } => match a {
            VecArr::B8 | VecArr::B16 => (quote!(0u32), quote!(0u32)),
            VecArr::H4 | VecArr::H8 => (quote!(1u32), quote!(0u32)),
            VecArr::S2 | VecArr::S4 => (quote!(2u32), quote!(0u32)),
            VecArr::D1 | VecArr::D2 => (quote!(3u32), quote!(0u32)),
        },
        _ => (quote!(0u32), quote!(0u32)),
    }
}

fn fp_vec_sz(op: &Operand) -> Result<TokenStream> {
    match op {
        Operand::VReg { arr: Some(a), .. } => {
            let sz = match a {
                VecArr::S2 | VecArr::S4 => 0u32,
                VecArr::D2 => 1u32,
                _ => {
                    return Err(Error::new(
                        Span::call_site(),
                        "expected .s or .d arrangement",
                    ));
                }
            };
            Ok(quote!(#sz))
        }
        _ => Err(Error::new(Span::call_site(), "expected V(n).arr")),
    }
}

fn vec_elem_bits(op: &Operand) -> Result<u32> {
    match op {
        Operand::VReg { arr: Some(a), .. } => Ok(match a {
            VecArr::B8 | VecArr::B16 => 8,
            VecArr::H4 | VecArr::H8 => 16,
            VecArr::S2 | VecArr::S4 => 32,
            VecArr::D1 | VecArr::D2 => 64,
        }),
        _ => Err(Error::new(Span::call_site(), "expected V(n).arr")),
    }
}

fn emit_tbz_tbnz(
    m: &str,
    ops: &[Operand],
    w: &syn::Ident,
    fixups: &mut Fixups,
) -> Result<TokenStream> {
    let rt = reg_expr(&ops[0])?;
    let bit = imm_expr(&ops[1])?;
    match &ops[2] {
        Operand::Label(LabelRef::Forward(name) | LabelRef::Backward(name)) => {
            let fix_var = fixups.register(name, quote!(aarch64_asm::BranchRelocKind::Tbz14));
            let f = if m == "tbz" {
                quote!(aarch64_asm::enc::tbz)
            } else {
                quote!(aarch64_asm::enc::tbnz)
            };
            Ok(quote! {
                let #fix_var = #w.pos();
                let __bit = #bit;
                let __b5 = (__bit >> 5) & 1;
                let __b40 = __bit & 0x1F;
                #w.emit_word(#f(__b5, __b40, #rt, 0))?;
            })
        }
        _ => Err(Error::new(Span::call_site(), "tbz/tbnz requires label")),
    }
}

fn emit_vec_3same(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (q, size) = vec_q_size(&ops[0])?;
    let (rd, rn, rm) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
    );
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #size, #rd, #rn, #rm))?;))
}

fn emit_vec_bitwise(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = vec_q(&ops[0])?;
    let (rd, rn, rm) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
    );
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #rd, #rn, #rm))?;))
}

fn emit_vec_3diff(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = if m.ends_with('2') {
        quote!(1u32)
    } else {
        quote!(0u32)
    };
    let (_, size) = vec_q_size(&ops[1])?;
    let (rd, rn, rm) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
    );
    let base = m.strip_suffix('2').unwrap_or(m);
    let func = match base {
        "smull" => "smull_vec",
        "umull" => "umull_vec",
        "uabdl" => "uabdl_vec",
        _ => return Err(Error::new(Span::call_site(), "unknown 3diff op")),
    };
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #size, #rd, #rn, #rm))?;))
}

fn emit_pmull(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let valid = match m {
        "pmull" => matches!(
            (&ops[0], &ops[1], &ops[2]),
            (Operand::QReg(_), Operand::DReg(_), Operand::DReg(_))
        ),
        "pmull2" => matches!(
            (&ops[0], &ops[1], &ops[2]),
            (Operand::QReg(_), Operand::QReg(_), Operand::QReg(_))
        ),
        _ => false,
    };
    if !valid {
        return Err(Error::new(
            Span::call_site(),
            "pmull expects Qd, Dn, Dm; pmull2 expects Qd, Qn, Qm",
        ));
    }
    let q = u32::from(m == "pmull2");
    let (rd, rn, rm) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
    );
    Ok(quote!(#w.emit_word(aarch64_asm::enc::pmull_vec(#q, #rd, #rn, #rm))?;))
}

fn emit_vec_2misc(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (q, size) = if matches!(func, "saddlp_vec" | "uaddlp_vec") {
        vec_q_size(&ops[1])?
    } else {
        vec_q_size(&ops[0])?
    };
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #size, #rd, #rn))?;))
}

fn emit_vec_not(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = vec_q(&ops[0])?;
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::not_vec(#q, #rd, #rn))?;))
}

fn emit_vec_narrow(func: &str, m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = if m.ends_with('2') {
        quote!(1u32)
    } else {
        quote!(0u32)
    };
    let (_, size) = vec_q_size(&ops[0])?;
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #size, #rd, #rn))?;))
}

fn emit_vec_across(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (q, size) = vec_q_size(&ops[1])?;
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #size, #rd, #rn))?;))
}

fn emit_vec_shift_imm(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (q, _) = vec_q_size(&ops[0])?;
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let imm = imm_expr(&ops[2])?;
    let elem_bits = vec_elem_bits(&ops[0])?;
    let immh_immb = match func {
        "shl_vec" | "sli_vec" | "sqshl_vec" | "uqshl_vec" => {
            quote!((#elem_bits as u32) + #imm)
        }
        "sshr_vec" | "ushr_vec" | "usra_vec" | "srshr_vec" => {
            quote!(((#elem_bits as u32) << 1) - #imm)
        }
        _ => {
            return Err(Error::new(
                Span::call_site(),
                "unsupported vector shift immediate op",
            ));
        }
    };
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #immh_immb, #rd, #rn))?;))
}

fn emit_vec_shift_narrow(
    func: &str,
    m: &str,
    ops: &[Operand],
    w: &syn::Ident,
) -> Result<TokenStream> {
    let q = if m.ends_with('2') {
        quote!(1u32)
    } else {
        quote!(0u32)
    };
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let imm = imm_expr(&ops[2])?;
    let src_bits = vec_elem_bits(&ops[1])?;
    let immh_immb = quote!((#src_bits as u32) - #imm);
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #immh_immb, #rd, #rn))?;))
}

fn emit_vec_long(func: &str, m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = if m.ends_with('2') {
        quote!(1u32)
    } else {
        quote!(0u32)
    };
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let immh_immb = match &ops[1] {
        Operand::VReg { arr: Some(a), .. } => match a {
            VecArr::B8 | VecArr::B16 => quote!(0x08u32),
            VecArr::H4 | VecArr::H8 => quote!(0x10u32),
            VecArr::S2 | VecArr::S4 => quote!(0x20u32),
            _ => {
                return Err(Error::new(
                    Span::call_site(),
                    "invalid sxtl/uxtl arrangement",
                ));
            }
        },
        _ => return Err(Error::new(Span::call_site(), "sxtl/uxtl expects V(n).arr")),
    };
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #immh_immb, #rd, #rn))?;))
}

fn emit_table(mnemonic: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let instruction = syn::Ident::new(
        match mnemonic {
            "tbl" => "tbl_vec",
            "tbx" => "tbx_vec",
            _ => unreachable!(),
        },
        Span::call_site(),
    );
    let mnemonic = syn::LitStr::new(mnemonic, Span::call_site());
    let destination_arrangement = match &ops[0] {
        Operand::VReg {
            arr: Some(arr @ (VecArr::B8 | VecArr::B16)),
            lane: None,
            ..
        } => *arr,
        _ => {
            return Err(Error::new(
                Span::call_site(),
                "table lookup destination expects Vd.8B or Vd.16B",
            ));
        }
    };
    let index_arrangement = match &ops[2] {
        Operand::VReg {
            arr: Some(arr @ (VecArr::B8 | VecArr::B16)),
            lane: None,
            ..
        } => *arr,
        _ => {
            return Err(Error::new(
                Span::call_site(),
                "table lookup indices expect Vm.8B or Vm.16B",
            ));
        }
    };
    if destination_arrangement != index_arrangement {
        return Err(Error::new(
            Span::call_site(),
            "table lookup destination and index arrangements must match",
        ));
    }

    let Operand::VectorRegisterList(table) = &ops[1] else {
        return Err(Error::new(
            Span::call_site(),
            "table lookup expects a vector register list",
        ));
    };
    if table.iter().any(|register| register.arr != VecArr::B16) {
        return Err(Error::new(
            Span::call_site(),
            "table lookup registers must use the .16B arrangement",
        ));
    }

    let q = vec_q(&ops[0])?;
    let (rd, rm) = (vreg_expr(&ops[0])?, vreg_expr(&ops[2])?);
    let registers = table.iter().map(|register| &register.expr);
    let checks = (0..table.len()).map(|index| {
        let entry = index as u8 + 1;
        quote! {
            let __register = __table_registers[#index];
            if __register >= 32 {
                return Err(aarch64_asm::AssembleError::InvalidVectorRegister {
                    mnemonic: #mnemonic,
                    register: __register,
                });
            }
            let __expected = (__table_registers[0] + #index as u32) & 31;
            if __register != __expected {
                return Err(aarch64_asm::AssembleError::InvalidVectorRegisterList {
                    mnemonic: #mnemonic,
                    index: #entry,
                    register: __register,
                    expected: __expected,
                });
            }
        }
    });
    let len = table.len() as u32 - 1;
    Ok(quote!({
        let __table_registers = [#((#registers) as u32),*];
        #(#checks)*
        #w.emit_word(aarch64_asm::enc::#instruction(
            #q,
            #rm,
            #len,
            __table_registers[0],
            #rd,
        ))?;
    }))
}

fn emit_movi(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = vec_q(&ops[0])?;
    let rd = vreg_expr(&ops[0])?;
    let imm8 = imm_expr(&ops[1])?;

    match (&ops[0], ops.get(2)) {
        (
            Operand::VReg {
                arr: Some(VecArr::B8 | VecArr::B16),
                ..
            },
            None,
        ) => Ok(quote!(#w.emit_word(aarch64_asm::enc::movi_byte_vec(#q, (#imm8) as u32, #rd))?;)),
        (
            Operand::VReg {
                arr: Some(VecArr::S2 | VecArr::S4),
                ..
            },
            Some(Operand::Shift(ShiftKind::Lsl, shift)),
        ) => Ok(quote!(#w.emit_word(aarch64_asm::enc::movi_word_vec(
            #q,
            (#imm8) as u32,
            (#shift) as u32,
            #rd,
        ))?;)),
        _ => Err(Error::new(
            Span::call_site(),
            "movi expects Vd.8B/16B, #imm8 or Vd.2S/4S, #imm8, LSL #0|8|16|24",
        )),
    }
}

fn emit_vec_perm(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (q, size) = vec_q_size(&ops[0])?;
    let (rd, rn, rm) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
    );
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #size, #rd, #rn, #rm))?;))
}

fn emit_ext(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = vec_q(&ops[0])?;
    let (rd, rn, rm) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
    );
    let imm4 = imm_expr(&ops[3])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ext_vec(#q, #rd, #rn, #rm, #imm4))?;))
}

fn emit_dup_elem(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = vec_q(&ops[0])?;
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let lane = match &ops[1] {
        Operand::VReg {
            lane: Some(l), arr, ..
        } => {
            let size_bits = match arr {
                Some(VecArr::B8 | VecArr::B16) | None => quote!(1u32),
                Some(VecArr::H4 | VecArr::H8) => quote!(2u32),
                Some(VecArr::S2 | VecArr::S4) => quote!(4u32),
                Some(VecArr::D1 | VecArr::D2) => quote!(8u32),
            };
            quote!((((#l) as u32) << { let __s = #size_bits; __s.trailing_zeros() + 1 }) | #size_bits)
        }
        _ => {
            return Err(Error::new(
                Span::call_site(),
                "dup elem expects V(n).arr[lane]",
            ));
        }
    };
    Ok(quote!(#w.emit_word(aarch64_asm::enc::dup_elem(#q, #lane, #rd, #rn))?;))
}

fn emit_dup_gpr(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = vec_q(&ops[0])?;
    let (rd, rn) = (vreg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let imm5 = match &ops[0] {
        Operand::VReg { arr: Some(a), .. } => match a {
            VecArr::B8 | VecArr::B16 => quote!(0x01u32),
            VecArr::H4 | VecArr::H8 => quote!(0x02u32),
            VecArr::S2 | VecArr::S4 => quote!(0x04u32),
            VecArr::D1 | VecArr::D2 => quote!(0x08u32),
        },
        _ => return Err(Error::new(Span::call_site(), "dup gpr expects V(n).arr")),
    };
    Ok(quote!(#w.emit_word(aarch64_asm::enc::dup_gpr(#q, #imm5, #rd, #rn))?;))
}

fn emit_ins_elem(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let (imm5_dst, imm4_src) = match (&ops[0], &ops[1]) {
        (
            Operand::VReg {
                lane: Some(dl),
                arr,
                ..
            },
            Operand::VReg { lane: Some(sl), .. },
        ) => {
            let size_bits = match arr {
                Some(VecArr::B8 | VecArr::B16) | None => quote!(1u32),
                Some(VecArr::H4 | VecArr::H8) => quote!(2u32),
                Some(VecArr::S2 | VecArr::S4) => quote!(4u32),
                Some(VecArr::D1 | VecArr::D2) => quote!(8u32),
            };
            (
                quote!((((#dl) as u32) << { let __s = #size_bits; __s.trailing_zeros() + 1 }) | #size_bits),
                quote!(((#sl) as u32) << { let __s = #size_bits; __s.trailing_zeros() }),
            )
        }
        _ => {
            return Err(Error::new(
                Span::call_site(),
                "ins elem expects V(n).arr[lane]",
            ));
        }
    };
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ins_elem(#imm5_dst, #imm4_src, #rd, #rn))?;))
}

fn emit_ins_gpr(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rd, rn) = (vreg_expr(&ops[0])?, reg_expr(&ops[1])?);
    let imm5 = match &ops[0] {
        Operand::VReg {
            lane: Some(l), arr, ..
        } => {
            let size_bits = match arr {
                Some(VecArr::B8 | VecArr::B16) | None => quote!(1u32),
                Some(VecArr::H4 | VecArr::H8) => quote!(2u32),
                Some(VecArr::S2 | VecArr::S4) => quote!(4u32),
                Some(VecArr::D1 | VecArr::D2) => quote!(8u32),
            };
            quote!((((#l) as u32) << { let __s = #size_bits; __s.trailing_zeros() + 1 }) | #size_bits)
        }
        _ => {
            return Err(Error::new(
                Span::call_site(),
                "ins gpr expects V(n).arr[lane]",
            ));
        }
    };
    Ok(quote!(#w.emit_word(aarch64_asm::enc::ins_gpr(#imm5, #rd, #rn))?;))
}

fn emit_umov(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let is64 = matches!(&ops[0], Operand::XReg(_) | Operand::Xzr);
    let q = if is64 { quote!(1u32) } else { quote!(0u32) };
    let rd = reg_expr(&ops[0])?;
    match &ops[1] {
        Operand::VReg {
            lane: Some(l), arr, ..
        } => {
            let rn = vreg_expr(&ops[1])?;
            let size_bits = match arr {
                Some(VecArr::B8 | VecArr::B16) | None => quote!(1u32),
                Some(VecArr::H4 | VecArr::H8) => quote!(2u32),
                Some(VecArr::S2 | VecArr::S4) => quote!(4u32),
                Some(VecArr::D1 | VecArr::D2) => quote!(8u32),
            };
            let imm5 = quote!((((#l) as u32) << { let __s = #size_bits; __s.trailing_zeros() + 1 }) | #size_bits);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::umov(#q, #imm5, #rd, #rn))?;))
        }
        Operand::BReg(expr) if ops.len() == 3 => {
            let rn = quote!((#expr) as u32);
            let lane = imm_expr(&ops[2])?;
            let imm5 = quote!((((#lane) as u32) << 1) | 1u32);
            Ok(quote!(#w.emit_word(aarch64_asm::enc::umov(#q, #imm5, #rd, #rn))?;))
        }
        _ => Err(Error::new(
            Span::call_site(),
            "umov expects V(n).arr[lane] or B(n), #lane",
        )),
    }
}

fn emit_smov(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let is64 = matches!(&ops[0], Operand::XReg(_) | Operand::Xzr);
    let q = if is64 { quote!(1u32) } else { quote!(0u32) };
    let rd = reg_expr(&ops[0])?;
    let Operand::VReg {
        lane: Some(l), arr, ..
    } = &ops[1]
    else {
        return Err(Error::new(Span::call_site(), "smov expects V(n).arr[lane]"));
    };
    let rn = vreg_expr(&ops[1])?;
    let size_bits = match arr {
        Some(VecArr::B8 | VecArr::B16) | None => quote!(1u32),
        Some(VecArr::H4 | VecArr::H8) => quote!(2u32),
        Some(VecArr::S2 | VecArr::S4) => quote!(4u32),
        Some(VecArr::D1 | VecArr::D2) => quote!(8u32),
    };
    let imm5 =
        quote!((((#l) as u32) << { let __s = #size_bits; __s.trailing_zeros() + 1 }) | #size_bits);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::smov(#q, #imm5, #rd, #rn))?;))
}

fn emit_fp_scalar_3(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let ftype = fp_ftype(&ops[0]);
    let (rd, rn, rm) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
    );
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#ftype, #rd, #rn, #rm))?;))
}

fn emit_fp_scalar_4(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let ftype = fp_ftype(&ops[0]);
    let (rd, rn, rm, ra) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
        vreg_expr(&ops[3])?,
    );
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#ftype, #rd, #rn, #rm, #ra))?;))
}

fn emit_fp_scalar_2(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let ftype = fp_ftype(&ops[0]);
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#ftype, #rd, #rn))?;))
}

fn emit_fcmp(ops: &[Operand], w: &syn::Ident, signaling: bool) -> Result<TokenStream> {
    let ftype = fp_ftype(&ops[0]);
    let (rn, rm) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let encoder = if signaling {
        format_ident!("fcmpe_scalar")
    } else {
        format_ident!("fcmp_scalar")
    };
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#encoder(#ftype, #rn, #rm))?;))
}

fn emit_fcsel(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let ftype = fp_ftype(&ops[0]);
    let (rd, rn, rm) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
    );
    let cond = cond_expr(&ops[3])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::fcsel_scalar(#ftype, #rd, #rn, #rm, #cond))?;))
}

fn emit_fcvt(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let ftype = fp_ftype(&ops[1]);
    let opc = match &ops[0] {
        Operand::SReg(_) => quote!(0u32),
        Operand::DReg(_) => quote!(1u32),
        _ => return Err(Error::new(Span::call_site(), "fcvt expects S/D register")),
    };
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::fcvt_scalar(#ftype, #opc, #rd, #rn))?;))
}

fn emit_fcvtzs_scalar(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let ftype = fp_ftype(&ops[1]);
    let (rd, rn) = (reg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::fcvtzs_scalar(#s, #ftype, #rd, #rn))?;))
}

fn emit_fcvtns_scalar(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let ftype = fp_ftype(&ops[1]);
    let (rd, rn) = (reg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::fcvtns_scalar(#s, #ftype, #rd, #rn))?;))
}

fn emit_scvtf_scalar(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let ftype = fp_ftype(&ops[0]);
    let s = sf(&ops[1]);
    let (rd, rn) = (vreg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::scvtf_scalar(#s, #ftype, #rd, #rn))?;))
}

fn emit_fmov_reg(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let ftype = fp_ftype(&ops[0]);
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::fmov_reg(#ftype, #rd, #rn))?;))
}

fn emit_fmov_to_gpr(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let ftype = fp_ftype(&ops[1]);
    let (rd, rn) = (reg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::fmov_to_gpr(#s, #ftype, #rd, #rn))?;))
}

fn emit_fmov_from_gpr(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let ftype = fp_ftype(&ops[0]);
    let s = sf(&ops[1]);
    let (rd, rn) = (vreg_expr(&ops[0])?, reg_expr(&ops[1])?);
    Ok(quote!(#w.emit_word(aarch64_asm::enc::fmov_from_gpr(#s, #ftype, #rd, #rn))?;))
}

fn emit_fmov_imm(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let ftype = fp_ftype(&ops[0]);
    let rd = vreg_expr(&ops[0])?;
    let imm_ts = match &ops[1] {
        Operand::Imm(ts) => ts.clone(),
        _ => return Err(Error::new(Span::call_site(), "expected immediate")),
    };
    // Evaluate the float immediate at macro expansion time and encode it.
    Ok(quote! {{
        let __val: f64 = #imm_ts as f64;
        let __imm8 = aarch64_asm::__private::encode_fp_imm(__val)
            .expect("fmov: float immediate not encodable in 8-bit ARM64 format");
        #w.emit_word(aarch64_asm::enc::fmov_imm(#ftype, #rd, __imm8 as u32))?;
    }})
}

fn emit_frint(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    if has_arr(&ops[0]) {
        let q = vec_q(&ops[0])?;
        let sz = fp_vec_sz(&ops[0])?;
        let vec_func = match func {
            "frintn_scalar" => "frintn_vec",
            "frintp_scalar" => "frintp_vec",
            "frintm_scalar" => "frintm_vec",
            "frintz_scalar" => "frintz_vec",
            "frinti_scalar" => "frinti_vec",
            "frintx_scalar" => "frintx_vec",
            "frint32z_scalar" => "frint32z_vec",
            "frint32x_scalar" => "frint32x_vec",
            _ => return Err(Error::new(Span::call_site(), "unsupported vector frint op")),
        };
        let f = syn::Ident::new(vec_func, Span::call_site());
        Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #sz, #rd, #rn))?;))
    } else {
        let ftype = fp_ftype(&ops[0]);
        let f = syn::Ident::new(func, Span::call_site());
        Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#ftype, #rd, #rn))?;))
    }
}

fn emit_fp_vec_3(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = vec_q(&ops[0])?;
    let sz = fp_vec_sz(&ops[0])?;
    let (rd, rn, rm) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
    );
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #sz, #rd, #rn, #rm))?;))
}

fn emit_fcadd(ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = vec_q(&ops[0])?;
    let sz = fp_vec_sz(&ops[0])?;
    let (rd, rn, rm) = (
        vreg_expr(&ops[0])?,
        vreg_expr(&ops[1])?,
        vreg_expr(&ops[2])?,
    );
    let rotation = imm_expr(&ops[3])?;
    Ok(quote!(#w.emit_word(aarch64_asm::enc::fcadd_vec(
        #q, #sz, #rotation, #rd, #rn, #rm
    ))?;))
}

fn emit_fp_vec_2(func: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = vec_q(&ops[0])?;
    let sz = fp_vec_sz(&ops[0])?;
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #sz, #rd, #rn))?;))
}

fn emit_fp_vec_cvt(func: &str, m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let q = if m.ends_with('2') {
        quote!(1u32)
    } else {
        quote!(0u32)
    };
    let size_operand = if m.starts_with("fcvtn") {
        &ops[0]
    } else {
        &ops[1]
    };
    let sz_val = match size_operand {
        Operand::VReg {
            arr: Some(VecArr::H4 | VecArr::H8),
            ..
        } => 0u32,
        Operand::VReg {
            arr: Some(VecArr::S2 | VecArr::S4),
            ..
        } => 1u32,
        Operand::VReg {
            arr: Some(VecArr::D2),
            ..
        } => 1u32,
        _ => 0u32,
    };
    let (rd, rn) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let f = syn::Ident::new(func, Span::call_site());
    Ok(quote!(#w.emit_word(aarch64_asm::enc::#f(#q, #sz_val, #rd, #rn))?;))
}

fn emit_simd_load_store(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let rt = vreg_expr(&ops[0])?;
    let (size, opc) = simd_size_opc(&ops[0]);
    let mem = match &ops[1] {
        Operand::Mem(m) => m,
        _ => unreachable!(),
    };
    let base = reg_expr(&mem.base)?;

    if matches!(m, "ldur" | "stur") {
        let off = match &mem.offset {
            MemOffset::None => quote!(0i32),
            MemOffset::Imm(e) => quote!((#e) as i32),
            _ => {
                return Err(Error::new(
                    Span::call_site(),
                    "ldur/stur simd expects imm offset",
                ));
            }
        };
        let f = if m == "ldur" {
            quote!(aarch64_asm::enc::ldur_simd)
        } else {
            quote!(aarch64_asm::enc::stur_simd)
        };
        return Ok(quote!(#w.emit_word(#f(#size, #opc, #rt, #base, #off))?;));
    }

    if let MemOffset::Reg(rm_op, ext) = &mem.offset {
        let rm = reg_expr(rm_op)?;
        let (ext_v, s_v) = match ext {
            Some(MemRegMode::Shift(ShiftKind::Lsl, amt)) => (
                quote!(3u32),
                quote!({ let __a = (#amt) as u32; if __a > 0 { 1u32 } else { 0u32 } }),
            ),
            Some(MemRegMode::Extend(kind)) => {
                let ext = extend_code(&Operand::Extend(*kind));
                (quote!(#ext), quote!(0u32))
            }
            _ => (quote!(3u32), quote!(0u32)),
        };
        let f = if m == "ldr" {
            quote!(aarch64_asm::enc::ldr_simd_reg)
        } else {
            quote!(aarch64_asm::enc::str_simd_reg)
        };
        return Ok(quote!(#w.emit_word(#f(#size, #opc, #rt, #base, #rm, #ext_v, #s_v))?;));
    }

    let off = match &mem.offset {
        MemOffset::None => quote!(0u32),
        MemOffset::Imm(e) => quote!((#e) as u32),
        _ => unreachable!(),
    };
    let f = if m == "ldr" {
        quote!(aarch64_asm::enc::ldr_simd_uoff)
    } else {
        quote!(aarch64_asm::enc::str_simd_uoff)
    };
    Ok(quote! {{
        let __off = #off;
        let __scale = if #opc == 2u32 { 16u32 } else { 1u32 << #size };
        #w.emit_word(#f(#size, #opc, #rt, #base, __off / __scale))?;
    }})
}

fn emit_simd_lane_load_store(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rt, size, lane) = match &ops[0] {
        Operand::VReg {
            expr,
            arr: Some(arr),
            lane: Some(lane),
        } => {
            let size = arr.size();
            (
                quote!((#expr) as u32),
                quote!(#size),
                quote!((#lane) as u32),
            )
        }
        _ => {
            return Err(Error::new(
                Span::call_site(),
                "ld1/st1 lane expects V(n).s[lane] or V(n).d[lane]",
            ));
        }
    };
    let mem = match &ops[1] {
        Operand::Mem(m) => m,
        _ => unreachable!(),
    };
    if !matches!(mem.offset, MemOffset::None) || !matches!(mem.mode, AddrMode::Offset) {
        return Err(Error::new(
            Span::call_site(),
            "ld1/st1 lane supports only [base] memory operands",
        ));
    }
    let base = reg_expr(&mem.base)?;
    let f = if m == "ld1" {
        quote!(aarch64_asm::enc::ld1_lane)
    } else {
        quote!(aarch64_asm::enc::st1_lane)
    };
    Ok(quote!(#w.emit_word(#f(#size, #rt, #base, #lane))?;))
}

fn emit_simd_ldp_stp(m: &str, ops: &[Operand], w: &syn::Ident) -> Result<TokenStream> {
    let (rt, rt2) = (vreg_expr(&ops[0])?, vreg_expr(&ops[1])?);
    let opc = match &ops[0] {
        Operand::SReg(_) => quote!(0u32),
        Operand::DReg(_) => quote!(1u32),
        Operand::QReg(_) => quote!(2u32),
        _ => quote!(2u32),
    };
    let mem = match &ops[2] {
        Operand::Mem(m) => m,
        _ => unreachable!(),
    };
    let base = reg_expr(&mem.base)?;
    let off = match &mem.offset {
        MemOffset::None => quote!(0i32),
        MemOffset::Imm(e) => quote!((#e) as i32),
        _ => {
            return Err(Error::new(
                Span::call_site(),
                "simd ldp/stp expects imm offset",
            ));
        }
    };
    let scaled_off = quote!({
        let __off = #off;
        let __scale = 4i32 << (#opc as i32);
        __off / __scale
    });
    let is_load = matches!(m, "ldp" | "ldnp");
    let non_temporal = matches!(m, "ldnp" | "stnp");
    if non_temporal && !matches!(mem.mode, AddrMode::Offset) {
        return Err(Error::new(
            Span::call_site(),
            "ldnp/stnp do not support writeback addressing",
        ));
    }
    match mem.mode {
        AddrMode::Offset => {
            let f = match (is_load, non_temporal) {
                (true, false) => quote!(aarch64_asm::enc::ldp_simd_off),
                (false, false) => quote!(aarch64_asm::enc::stp_simd_off),
                (true, true) => quote!(aarch64_asm::enc::ldnp_simd_off),
                (false, true) => quote!(aarch64_asm::enc::stnp_simd_off),
            };
            Ok(quote!(#w.emit_word(#f(#opc, #rt, #rt2, #base, #scaled_off))?;))
        }
        AddrMode::PreIndex => {
            let base_enc = if is_load {
                0x2DC00000u32
            } else {
                0x2D800000u32
            };
            Ok(quote! {{
                let __opc = #opc;
                let __base = (#base_enc) | (__opc << 30);
                let __imm7 = (#scaled_off as u32) & 0x7F;
                #w.emit_word(__base | (__imm7 << 15) | ((#rt2 & 0x1F) << 10) | ((#base & 0x1F) << 5) | (#rt & 0x1F))?;
            }})
        }
        AddrMode::PostIndex => {
            let base_enc = if is_load {
                0x2CC00000u32
            } else {
                0x2C800000u32
            };
            Ok(quote! {{
                let __opc = #opc;
                let __base = (#base_enc) | (__opc << 30);
                let __imm7 = (#scaled_off as u32) & 0x7F;
                #w.emit_word(__base | (__imm7 << 15) | ((#rt2 & 0x1F) << 10) | ((#base & 0x1F) << 5) | (#rt & 0x1F))?;
            }})
        }
    }
}

fn emit_ldr_literal(
    _m: &str,
    ops: &[Operand],
    w: &syn::Ident,
    fixups: &mut Fixups,
) -> Result<TokenStream> {
    let s = sf(&ops[0]);
    let rt = reg_expr(&ops[0])?;
    match &ops[1] {
        Operand::Label(LabelRef::Forward(name) | LabelRef::Backward(name)) => {
            let fix_var = fixups.register(name, quote!(aarch64_asm::BranchRelocKind::Imm19));
            Ok(quote! {
                let #fix_var = #w.pos();
                let __opc = if #s != 0 { 1u32 } else { 0u32 };
                #w.emit_word((__opc << 30) | 0x18000000 | (#rt & 0x1F))?;
            })
        }
        _ => Err(Error::new(Span::call_site(), "ldr literal requires label")),
    }
}

#[cfg(test)]
mod tests {
    use quote::quote;

    use super::expand;

    #[test]
    fn conditional_branch_checks_operand_count() {
        for instruction in [quote!(b.eq), quote!(b.ne > end, X(0))] {
            assert_eq!(
                expand(quote!(writer; #instruction; end:))
                    .unwrap_err()
                    .to_string(),
                "conditional branch requires one operand"
            );
        }
    }

    #[test]
    fn duplicate_labels_are_rejected() {
        let result = expand(quote!(writer;
            again:; nop; b <again; again:; nop
        ));
        assert_eq!(result.unwrap_err().to_string(), "duplicate label `again`");
    }

    #[test]
    fn missing_labels_are_rejected() {
        for instruction in [
            quote!(b > missing),
            quote!(bl > missing),
            quote!(b.eq > missing),
            quote!(cbz X(0), <missing),
            quote!(tbz X(0), #1, >missing),
            quote!(ldr X(0), <missing),
        ] {
            let result = expand(quote!(writer; #instruction));
            assert_eq!(result.unwrap_err().to_string(), "undefined label `missing`");
        }
    }

    #[test]
    fn tbl_requires_architectural_arrangements() {
        let error = expand(quote!(
            writer;
            tbl V(0).b16, { V(1).b8 }, V(2).b16
        ))
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "table lookup registers must use the .16B arrangement"
        );

        let error = expand(quote!(
            writer;
            tbl V(0).b8, { V(1).b16 }, V(2).b16
        ))
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("destination and index arrangements must match")
        );
    }
}
