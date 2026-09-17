use proc_macro2::{Delimiter, Span, TokenStream, TokenTree};
use syn::{Error, Expr, Result};

#[derive(Debug, Clone)]
pub enum Operand {
    XReg(TokenStream),
    WReg(TokenStream),
    BReg(TokenStream),
    VReg {
        expr: TokenStream,
        arr: Option<VecArr>,
        lane: Option<TokenStream>,
    },
    VectorRegisterList(Vec<VectorRegister>),
    SReg(TokenStream),
    DReg(TokenStream),
    QReg(TokenStream),
    Imm(TokenStream),
    SysReg(u32),
    Cond(u8),
    Mem(MemOp),
    Shift(ShiftKind, TokenStream),
    Extend(ExtendKind),
    Sp,
    Xzr,
    Wzr,
    BarrierOpt(u8),
    CacheOp(CacheOp),
    Label(LabelRef),
}

#[derive(Copy, Clone, Debug)]
pub enum CacheOp {
    Cvac,
    Civac,
}

#[derive(Debug, Clone)]
pub struct MemOp {
    pub base: Box<Operand>,
    pub offset: MemOffset,
    pub mode: AddrMode,
}

#[derive(Debug, Clone)]
pub enum MemOffset {
    None,
    Imm(TokenStream),
    Reg(Box<Operand>, Option<MemRegMode>),
}

#[derive(Debug, Clone)]
pub enum MemRegMode {
    Shift(ShiftKind, TokenStream),
    Extend(ExtendKind),
}

#[derive(Debug, Clone, Copy)]
pub enum AddrMode {
    Offset,
    PreIndex,
    PostIndex,
}

#[derive(Debug, Clone, Copy)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
}

#[derive(Debug, Clone, Copy)]
pub enum ExtendKind {
    Uxtb,
    Uxth,
    Uxtw,
    Uxtx,
    Sxtb,
    Sxth,
    Sxtw,
    Sxtx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VecArr {
    B8,
    B16,
    H4,
    H8,
    S2,
    S4,
    D1,
    D2,
}

#[derive(Debug, Clone)]
pub struct VectorRegister {
    pub expr: TokenStream,
    pub arr: VecArr,
}

#[derive(Debug, Clone)]
pub enum LabelRef {
    Forward(String),
    Backward(String),
}

#[derive(Debug)]
pub struct Instruction {
    pub mnemonic: String,
    pub cond: Option<u8>,
    pub operands: Vec<Operand>,
}

#[derive(Debug)]
pub enum Statement {
    Inst(Instruction),
    Label(String),
}

pub enum Writer {
    Ident(proc_macro2::Ident),
    Expr(Expr),
}

pub struct ParsedBlock {
    pub writer: Writer,
    pub stmts: Vec<Statement>,
}

impl VecArr {
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "b8" => Some(Self::B8),
            "b16" => Some(Self::B16),
            "h4" => Some(Self::H4),
            "h8" => Some(Self::H8),
            "s2" => Some(Self::S2),
            "s4" => Some(Self::S4),
            "d1" => Some(Self::D1),
            "d2" => Some(Self::D2),
            "b" => Some(Self::B8),
            "h" => Some(Self::H4),
            "s" => Some(Self::S2),
            "d" => Some(Self::D1),
            _ => None,
        }
    }
    pub fn q(&self) -> u32 {
        match self {
            Self::B16 | Self::H8 | Self::S4 | Self::D2 => 1,
            _ => 0,
        }
    }
    pub fn size(&self) -> u32 {
        match self {
            Self::B8 | Self::B16 => 0,
            Self::H4 | Self::H8 => 1,
            Self::S2 | Self::S4 => 2,
            Self::D1 | Self::D2 => 3,
        }
    }
}

pub fn parse_cond(s: &str) -> Option<u8> {
    match s {
        "eq" => Some(0),
        "ne" => Some(1),
        "cs" | "hs" => Some(2),
        "cc" | "lo" => Some(3),
        "mi" => Some(4),
        "pl" => Some(5),
        "vs" => Some(6),
        "vc" => Some(7),
        "hi" => Some(8),
        "ls" => Some(9),
        "ge" => Some(10),
        "lt" => Some(11),
        "gt" => Some(12),
        "le" => Some(13),
        "al" => Some(14),
        _ => None,
    }
}

fn parse_bare_reg(s: &str) -> Option<Operand> {
    let mut characters = s.chars();
    let prefix = characters.next()?;
    let num: u8 = characters.as_str().parse().ok()?;
    if num > 31 {
        return None;
    }
    let ts: TokenStream = quote::quote!(#num);
    match prefix {
        'x' | 'X' => Some(Operand::XReg(ts)),
        'w' | 'W' => Some(Operand::WReg(ts)),
        'v' | 'V' => Some(Operand::VReg {
            expr: ts,
            arr: None,
            lane: None,
        }),
        's' => Some(Operand::SReg(ts)),
        'd' => Some(Operand::DReg(ts)),
        'q' => Some(Operand::QReg(ts)),
        'b' => Some(Operand::BReg(ts)),
        _ => None,
    }
}

pub fn parse_sysreg(s: &str) -> Option<u32> {
    let suffix = s.strip_prefix('S').or_else(|| s.strip_prefix('s'))?;
    let mut parts = suffix.split('_');
    let mut encoded = 0;
    for (width, shift) in [(2, 14), (3, 11), (4, 7), (4, 3), (3, 0)] {
        let part = parts.next()?;
        let digits = part
            .strip_prefix('C')
            .or_else(|| part.strip_prefix('c'))
            .unwrap_or(part);
        let value = digits.parse::<u32>().ok()?;
        if value >= 1 << width {
            return None;
        }
        encoded |= value << shift;
    }
    parts.next().is_none().then_some(encoded)
}

pub fn parse_barrier(s: &str) -> Option<u8> {
    match s {
        "ish" => Some(0xB),
        "ishld" => Some(0x9),
        "ishst" => Some(0xA),
        "osh" => Some(0x3),
        "oshld" => Some(0x1),
        "oshst" => Some(0x2),
        "nsh" => Some(0x7),
        "nshld" => Some(0x5),
        "nshst" => Some(0x6),
        "sy" => Some(0xF),
        "ld" => Some(0xD),
        "st" => Some(0xE),
        _ => None,
    }
}

pub fn parse_block(input: TokenStream) -> Result<ParsedBlock> {
    let mut iter = input.into_iter().peekable();
    let mut writer = TokenStream::new();
    while let Some(token) = iter.peek() {
        if matches!(token, TokenTree::Punct(punct) if punct.as_char() == ';') {
            break;
        }
        writer.extend([iter.next().unwrap_or_else(|| unreachable!())]);
    }
    if writer.is_empty() {
        return Err(Error::new(Span::call_site(), "expected writer expression"));
    }
    let writer = match writer.clone().into_iter().collect::<Vec<_>>().as_slice() {
        [TokenTree::Ident(ident)] => Writer::Ident(ident.clone()),
        _ => Writer::Expr(syn::parse2(writer)?),
    };
    let mut stmts = Vec::new();
    while let Some(tok) = iter.peek() {
        if matches!(tok, TokenTree::Punct(p) if p.as_char() == ';') {
            iter.next();
            if iter.peek().is_none() {
                break;
            }
            let stmt = parse_statement(&mut iter)?;
            stmts.push(stmt);
        } else {
            iter.next();
        }
    }
    Ok(ParsedBlock { writer, stmts })
}

fn parse_statement(
    iter: &mut std::iter::Peekable<proc_macro2::token_stream::IntoIter>,
) -> Result<Statement> {
    let mut tokens: Vec<TokenTree> = Vec::new();
    while let Some(tok) = iter.peek() {
        if matches!(tok, TokenTree::Punct(p) if p.as_char() == ';') {
            break;
        }
        tokens.push(iter.next().expect("peeked"));
    }
    if tokens.is_empty() {
        return Err(Error::new(Span::call_site(), "empty statement"));
    }
    if matches!(tokens.last(), Some(TokenTree::Punct(p)) if p.as_char() == ':') {
        return match tokens.as_slice() {
            [TokenTree::Ident(id), _] => Ok(Statement::Label(id.to_string())),
            _ => Err(Error::new(
                Span::call_site(),
                "expected a label name followed by ':'",
            )),
        };
    }
    let mut titer = tokens.into_iter().peekable();
    let inst = parse_instruction(&mut titer)?;
    Ok(Statement::Inst(inst))
}

fn parse_instruction(
    iter: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>,
) -> Result<Instruction> {
    let mnem_tok = iter
        .next()
        .ok_or_else(|| Error::new(Span::call_site(), "expected mnemonic"))?;
    let mnemonic = match &mnem_tok {
        TokenTree::Ident(id) => id.to_string(),
        _ => return Err(Error::new(Span::call_site(), "expected mnemonic ident")),
    };
    let mut cond = None;
    if matches!(iter.peek(), Some(TokenTree::Punct(p)) if p.as_char() == '.') {
        iter.next();
        if mnemonic != "b" {
            return Err(Error::new(mnem_tok.span(), "condition suffix requires 'b'"));
        }
        let cond_tok = iter
            .next()
            .ok_or_else(|| Error::new(Span::call_site(), "expected condition"))?;
        let value = match &cond_tok {
            TokenTree::Ident(id) => parse_cond(&id.to_string()),
            _ => None,
        }
        .ok_or_else(|| Error::new(cond_tok.span(), "unknown branch condition"))?;
        cond = Some(value);
    }
    let mut operands = Vec::new();
    while iter.peek().is_some() {
        let op = parse_operand(iter)?;
        operands.push(op);
        match iter.next() {
            None => break,
            Some(TokenTree::Punct(p)) if p.as_char() == ',' => {}
            Some(token) => {
                return Err(Error::new(token.span(), "expected comma between operands"));
            }
        }
    }
    let len = operands.len();
    if len >= 2 {
        let is_post_index = matches!(&operands[len - 2], Operand::Mem(m) if matches!(m.mode, AddrMode::Offset) && matches!(m.offset, MemOffset::None));
        if is_post_index
            && matches!(operands.last(), Some(Operand::Imm(_)))
            && let Operand::Imm(imm) = operands.pop().unwrap()
            && let Some(Operand::Mem(mem)) = operands.last_mut()
        {
            mem.mode = AddrMode::PostIndex;
            mem.offset = MemOffset::Imm(imm);
        }
    }
    Ok(Instruction {
        mnemonic,
        cond,
        operands,
    })
}

fn parse_operand(
    iter: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>,
) -> Result<Operand> {
    match iter.peek() {
        Some(TokenTree::Ident(id)) => {
            let name = id.to_string();
            match name.as_str() {
                "X" | "x" => {
                    iter.next();
                    Ok(Operand::XReg(take_group(iter)?))
                }
                "W" | "w" => {
                    iter.next();
                    Ok(Operand::WReg(take_group(iter)?))
                }
                "B" | "H" | "S" => {
                    iter.next();
                    if name != "S" && !matches!(iter.peek(), Some(TokenTree::Group(_))) {
                        return Err(Error::new(
                            Span::call_site(),
                            format!("expected (expr) after {name}"),
                        ));
                    }
                    let expr = take_group(iter)?;
                    if matches!(iter.peek(), Some(TokenTree::Punct(p)) if p.as_char() == '.') {
                        return parse_vector_suffix(expr, iter);
                    }
                    Ok(match name.as_str() {
                        "B" => Operand::BReg(expr),
                        "S" => Operand::SReg(expr),
                        _ => Operand::VReg {
                            expr,
                            arr: None,
                            lane: None,
                        },
                    })
                }
                "V" | "v" => {
                    iter.next();
                    parse_vreg(iter)
                }
                "D" | "d" => {
                    iter.next();
                    Ok(Operand::DReg(take_group(iter)?))
                }
                "Q" | "q" => {
                    iter.next();
                    Ok(Operand::QReg(take_group(iter)?))
                }
                "sp" | "SP" => {
                    iter.next();
                    Ok(Operand::Sp)
                }
                "xzr" | "XZR" => {
                    iter.next();
                    Ok(Operand::Xzr)
                }
                "wzr" | "WZR" => {
                    iter.next();
                    Ok(Operand::Wzr)
                }
                "x30" => {
                    iter.next();
                    Ok(Operand::XReg(quote::quote!(30u8)))
                }
                "lsl" | "LSL" => {
                    iter.next();
                    Ok(Operand::Shift(ShiftKind::Lsl, parse_shift_amount(iter)?))
                }
                "lsr" | "LSR" => {
                    iter.next();
                    Ok(Operand::Shift(ShiftKind::Lsr, parse_shift_amount(iter)?))
                }
                "asr" | "ASR" => {
                    iter.next();
                    Ok(Operand::Shift(ShiftKind::Asr, parse_shift_amount(iter)?))
                }
                "ror" | "ROR" => {
                    iter.next();
                    Ok(Operand::Shift(ShiftKind::Ror, parse_shift_amount(iter)?))
                }
                "uxtb" | "UXTB" => {
                    iter.next();
                    Ok(Operand::Extend(ExtendKind::Uxtb))
                }
                "uxth" | "UXTH" => {
                    iter.next();
                    Ok(Operand::Extend(ExtendKind::Uxth))
                }
                "uxtw" | "UXTW" => {
                    iter.next();
                    Ok(Operand::Extend(ExtendKind::Uxtw))
                }
                "uxtx" | "UXTX" => {
                    iter.next();
                    Ok(Operand::Extend(ExtendKind::Uxtx))
                }
                "sxtb" | "SXTB" => {
                    iter.next();
                    Ok(Operand::Extend(ExtendKind::Sxtb))
                }
                "sxth" | "SXTH" => {
                    iter.next();
                    Ok(Operand::Extend(ExtendKind::Sxth))
                }
                "sxtw" | "SXTW" => {
                    iter.next();
                    Ok(Operand::Extend(ExtendKind::Sxtw))
                }
                "sxtx" | "SXTX" => {
                    iter.next();
                    Ok(Operand::Extend(ExtendKind::Sxtx))
                }
                _ => {
                    if let Some(reg) = parse_bare_reg(&name) {
                        iter.next();
                        return Ok(reg);
                    }
                    if let Some(sr) = parse_sysreg(&name) {
                        iter.next();
                        return Ok(Operand::SysReg(sr));
                    }
                    if let Some(c) = parse_cond(&name) {
                        iter.next();
                        return Ok(Operand::Cond(c));
                    }
                    if let Some(b) = parse_barrier(&name) {
                        iter.next();
                        return Ok(Operand::BarrierOpt(b));
                    }
                    let cache_op = match name.as_str() {
                        "cvac" => Some(CacheOp::Cvac),
                        "civac" => Some(CacheOp::Civac),
                        _ => None,
                    };
                    if let Some(operation) = cache_op {
                        iter.next();
                        return Ok(Operand::CacheOp(operation));
                    }
                    let id_clone = id.clone();
                    iter.next();
                    if let Some(TokenTree::Group(g)) = iter.peek()
                        && g.delimiter() == Delimiter::Parenthesis
                    {
                        let g = iter.next().expect("peeked");
                        if let TokenTree::Group(grp) = g {
                            let inner = grp.stream();
                            let id_str = id_clone.to_string();
                            if id_str == "Cond" {
                                return Ok(Operand::Imm(inner));
                            }
                            return Ok(Operand::Imm(quote::quote!(#id_clone(#inner))));
                        }
                    }
                    if let Some(TokenTree::Punct(p)) = iter.peek()
                        && p.as_char() == ':'
                    {
                        let rest = collect_expr(iter)?;
                        return Ok(Operand::Imm(quote::quote!(#id_clone #rest)));
                    }
                    Ok(Operand::Imm(quote::quote!(#id_clone)))
                }
            }
        }
        Some(TokenTree::Punct(p)) if p.as_char() == '#' => {
            iter.next();
            let expr = collect_expr(iter)?;
            Ok(Operand::Imm(expr))
        }
        Some(TokenTree::Punct(p)) if p.as_char() == '<' => {
            iter.next();
            let name = take_ident(iter)?;
            Ok(Operand::Label(LabelRef::Backward(name)))
        }
        Some(TokenTree::Punct(p)) if p.as_char() == '>' => {
            iter.next();
            let name = take_ident(iter)?;
            Ok(Operand::Label(LabelRef::Forward(name)))
        }
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Bracket => {
            let g = iter.next().expect("peeked");
            if let TokenTree::Group(grp) = g {
                parse_mem_operand(grp.stream(), iter)
            } else {
                unreachable!()
            }
        }
        Some(TokenTree::Literal(_)) => {
            let lit = iter.next().expect("peeked");
            Ok(Operand::Imm(lit.into()))
        }
        Some(TokenTree::Punct(p)) if p.as_char() == '-' => {
            let _neg = iter.next().expect("peeked");
            let rest = collect_expr(iter)?;
            Ok(Operand::Imm(quote::quote!(- #rest)))
        }
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => {
            let g = iter.next().expect("peeked");
            if let TokenTree::Group(grp) = g {
                let inner = grp.stream();
                Ok(Operand::Imm(quote::quote!((#inner))))
            } else {
                unreachable!()
            }
        }
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => {
            let g = iter.next().expect("peeked");
            if let TokenTree::Group(grp) = g {
                parse_vector_list(grp.stream())
            } else {
                unreachable!()
            }
        }
        _ => Err(Error::new(Span::call_site(), "unexpected operand token")),
    }
}

fn parse_vector_list(tokens: TokenStream) -> Result<Operand> {
    let mut iter = tokens.into_iter().peekable();
    let mut registers = Vec::new();

    while iter.peek().is_some() {
        let operand = parse_operand(&mut iter)?;
        let Operand::VReg {
            expr,
            arr: Some(arr),
            lane: None,
        } = operand
        else {
            return Err(Error::new(
                Span::call_site(),
                "vector register list expects V(n).arr entries",
            ));
        };
        registers.push(VectorRegister { expr, arr });
        if registers.len() > 4 {
            return Err(Error::new(
                Span::call_site(),
                "vector register list supports at most four registers",
            ));
        }

        match iter.next() {
            None => break,
            Some(TokenTree::Punct(punct)) if punct.as_char() == ',' => {
                if iter.peek().is_none() {
                    return Err(Error::new(
                        Span::call_site(),
                        "trailing comma in vector register list",
                    ));
                }
            }
            Some(_) => {
                return Err(Error::new(
                    Span::call_site(),
                    "expected comma between vector registers",
                ));
            }
        }
    }

    if registers.is_empty() {
        return Err(Error::new(
            Span::call_site(),
            "vector register list cannot be empty",
        ));
    }
    Ok(Operand::VectorRegisterList(registers))
}

fn take_group(
    iter: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>,
) -> Result<TokenStream> {
    match iter.next() {
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => Ok(g.stream()),
        _ => Err(Error::new(Span::call_site(), "expected (expr)")),
    }
}

fn take_ident(iter: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>) -> Result<String> {
    match iter.next() {
        Some(TokenTree::Ident(id)) => Ok(id.to_string()),
        _ => Err(Error::new(Span::call_site(), "expected ident")),
    }
}

fn collect_expr(
    iter: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>,
) -> Result<TokenStream> {
    let mut tokens = TokenStream::new();
    while let Some(tok) = iter.peek() {
        match tok {
            TokenTree::Punct(p) if p.as_char() == ',' || p.as_char() == ';' => break,
            TokenTree::Punct(p) if p.as_char() == ']' => break,
            TokenTree::Punct(p) if p.as_char() == '!' => break,
            _ => tokens.extend([iter.next().expect("peeked")]),
        }
    }
    Ok(tokens)
}

fn parse_shift_amount(
    iter: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>,
) -> Result<TokenStream> {
    if let Some(TokenTree::Punct(p)) = iter.peek()
        && p.as_char() == '#'
    {
        iter.next();
    }
    collect_expr(iter)
}

fn parse_vreg(iter: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>) -> Result<Operand> {
    let expr = take_group(iter)?;
    parse_vector_suffix(expr, iter)
}

fn parse_vector_suffix(
    expr: TokenStream,
    iter: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>,
) -> Result<Operand> {
    let mut arr = None;
    let mut lane = None;
    if let Some(TokenTree::Punct(p)) = iter.peek()
        && p.as_char() == '.'
    {
        iter.next();
        if let Some(TokenTree::Ident(id)) = iter.peek() {
            let s = id.to_string();
            arr = VecArr::from_str(&s);
            if arr.is_some() {
                iter.next();
            }
        }
    }
    if let Some(TokenTree::Group(g)) = iter.peek()
        && g.delimiter() == Delimiter::Bracket
    {
        let g = iter.next().expect("peeked");
        if let TokenTree::Group(grp) = g {
            lane = Some(grp.stream());
        }
    }
    Ok(Operand::VReg { expr, arr, lane })
}

fn parse_mem_operand(
    inner: TokenStream,
    outer: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>,
) -> Result<Operand> {
    let mut inner_iter = inner.into_iter().peekable();
    let base = parse_operand(&mut inner_iter)?;
    let mut offset = MemOffset::None;
    if let Some(TokenTree::Punct(p)) = inner_iter.peek()
        && p.as_char() == ','
    {
        inner_iter.next();
        offset = parse_mem_offset(&mut inner_iter)?;
    }
    if inner_iter.peek().is_some() {
        return Err(Error::new(
            Span::call_site(),
            "unexpected memory operand token",
        ));
    }
    let mut mode = AddrMode::Offset;
    if let Some(TokenTree::Punct(p)) = outer.peek()
        && p.as_char() == '!'
    {
        outer.next();
        mode = AddrMode::PreIndex;
    }
    Ok(Operand::Mem(MemOp {
        base: Box::new(base),
        offset,
        mode,
    }))
}

fn parse_mem_offset(
    iter: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>,
) -> Result<MemOffset> {
    match iter.peek() {
        Some(TokenTree::Punct(p)) if p.as_char() == '#' => {
            iter.next();
            Ok(MemOffset::Imm(iter.collect()))
        }
        Some(TokenTree::Punct(p)) if p.as_char() == '-' => {
            iter.next();
            let expression: TokenStream = iter.collect();
            Ok(MemOffset::Imm(quote::quote!(- #expression)))
        }
        Some(TokenTree::Literal(_)) => Ok(MemOffset::Imm(iter.collect())),
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => {
            let expression = take_group(iter)?;
            Ok(MemOffset::Imm(quote::quote!((#expression))))
        }
        _ => {
            let register = parse_operand(iter)?;
            Ok(MemOffset::Reg(
                Box::new(register),
                parse_mem_reg_shift(iter)?,
            ))
        }
    }
}

fn parse_mem_reg_shift(
    iter: &mut std::iter::Peekable<impl Iterator<Item = TokenTree>>,
) -> Result<Option<MemRegMode>> {
    if let Some(TokenTree::Punct(p)) = iter.peek()
        && p.as_char() == ','
    {
        iter.next();
        let shift_op = parse_operand(iter)?;
        if let Operand::Shift(kind, amt) = shift_op {
            return Ok(Some(MemRegMode::Shift(kind, amt)));
        }
        if let Operand::Extend(kind) = shift_op {
            return Ok(Some(MemRegMode::Extend(kind)));
        }
        return Err(Error::new(
            Span::call_site(),
            "expected memory register offset shift or extend",
        ));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use quote::quote;

    use super::{Operand, Statement, parse_block, parse_sysreg};

    #[test]
    fn instruction_operands_require_separators() {
        for instruction in [
            quote!(add X(0) X(1), X(2)),
            quote!(add X(0), X(1) X(2)),
            quote!(ldr X(0) [X(1)]),
        ] {
            assert_eq!(
                parse_block(quote!(writer; #instruction))
                    .err()
                    .expect("missing separator must fail")
                    .to_string(),
                "expected comma between operands"
            );
        }
        assert!(parse_block(quote!(writer; add X(0), X(1), X(2),)).is_ok());
    }

    #[test]
    fn memory_immediate_forms_preserve_expression_tokens() {
        let hash = proc_macro2::Punct::new('#', proc_macro2::Spacing::Alone);
        for (offset, expected) in [
            (quote!(#hash value + 8), quote!(value + 8)),
            (quote!(-16), quote!(-16)),
            (quote!(24), quote!(24)),
            (quote!((value + 8)), quote!((value + 8))),
        ] {
            let block = parse_block(quote!(writer; ldr X(0), [X(1), #offset])).unwrap();
            let Statement::Inst(instruction) = &block.stmts[0] else {
                panic!("expected instruction")
            };
            let Operand::Mem(memory) = &instruction.operands[1] else {
                panic!("expected memory operand")
            };
            let super::MemOffset::Imm(expression) = &memory.offset else {
                panic!("expected immediate offset")
            };
            assert_eq!(expression.to_string(), expected.to_string());
        }
    }

    #[test]
    fn memory_register_forms_keep_modifiers_and_reject_extra_tokens() {
        for (index, offset) in [quote!(X(2)), quote!(X(2), lsl #3), quote!(W(2), uxtw)]
            .into_iter()
            .enumerate()
        {
            let block = parse_block(quote!(writer; ldr X(0), [X(1), #offset])).unwrap();
            let Statement::Inst(instruction) = &block.stmts[0] else {
                panic!("expected instruction")
            };
            let Operand::Mem(memory) = &instruction.operands[1] else {
                panic!("expected memory operand")
            };
            let super::MemOffset::Reg(register, modifier) = &memory.offset else {
                panic!("expected register offset")
            };
            match index {
                0 => {
                    assert!(matches!(register.as_ref(), Operand::XReg(_)));
                    assert!(modifier.is_none());
                }
                1 => {
                    let Some(super::MemRegMode::Shift(super::ShiftKind::Lsl, amount)) = modifier
                    else {
                        panic!("expected left shift")
                    };
                    assert_eq!(amount.to_string(), "3");
                }
                _ => {
                    assert!(matches!(register.as_ref(), Operand::WReg(_)));
                    assert!(matches!(
                        modifier,
                        Some(super::MemRegMode::Extend(super::ExtendKind::Uxtw))
                    ));
                }
            }
        }
        for offset in [
            quote!((8), X(2)),
            quote!(X(2), uxtw, X(3)),
            quote!(X(2), X(3)),
        ] {
            assert!(parse_block(quote!(writer; ldr X(0), [X(1), #offset])).is_err());
        }
    }

    #[test]
    fn unicode_identifiers_remain_immediate_expressions() {
        for name in ["\u{53d8}\u{91cf}", "\u{3b4}", "x\u{3b4}"] {
            let identifier = syn::Ident::new(name, proc_macro2::Span::call_site());
            let block = parse_block(quote!(writer; MOV X(0), #identifier)).unwrap();
            let Statement::Inst(instruction) = &block.stmts[0] else {
                panic!("expected instruction")
            };
            let Operand::Imm(expression) = &instruction.operands[1] else {
                panic!("expected immediate expression")
            };
            assert_eq!(expression.to_string(), name);
        }
    }

    #[test]
    fn bare_register_numbers_stay_within_architectural_range() {
        for prefix in ["x", "X", "w", "W", "v", "V", "s", "d", "q", "b"] {
            for number in [0, 31] {
                assert!(super::parse_bare_reg(&format!("{prefix}{number}")).is_some());
            }
            for number in [32, 255, 256] {
                assert!(super::parse_bare_reg(&format!("{prefix}{number}")).is_none());
            }
        }
        for name in ["", "x", "value", "S0", "D0", "Q0", "B0"] {
            assert!(super::parse_bare_reg(name).is_none());
        }
    }

    #[test]
    fn vector_aliases_share_arrangement_and_lane_parsing() {
        for prefix in [quote!(B), quote!(H), quote!(S), quote!(V), quote!(v)] {
            let block = parse_block(quote!(writer; dup #prefix(register).s4[index], X(1))).unwrap();
            let Statement::Inst(instruction) = &block.stmts[0] else {
                panic!("expected instruction")
            };
            let Operand::VReg { expr, arr, lane } = &instruction.operands[0] else {
                panic!("expected vector register")
            };
            assert_eq!(expr.to_string(), "register");
            assert_eq!(*arr, Some(super::VecArr::S4));
            assert_eq!(lane.as_ref().unwrap().to_string(), "index");
            assert_eq!(instruction.operands.len(), 2);
        }
    }

    #[test]
    fn scalar_aliases_keep_their_unsuffixed_types() {
        let block = parse_block(quote!(writer; test B(0), H(1), S(2), V(3))).unwrap();
        let Statement::Inst(instruction) = &block.stmts[0] else {
            panic!("expected instruction")
        };
        assert!(matches!(instruction.operands[0], Operand::BReg(_)));
        assert!(matches!(
            instruction.operands[1],
            Operand::VReg {
                arr: None,
                lane: None,
                ..
            }
        ));
        assert!(matches!(instruction.operands[2], Operand::SReg(_)));
        assert!(matches!(
            instruction.operands[3],
            Operand::VReg {
                arr: None,
                lane: None,
                ..
            }
        ));
    }

    #[test]
    fn rejects_incomplete_or_unknown_conditions() {
        for instruction in [
            quote!(b.wrong > done),
            quote!(b.7 > done),
            quote!(b.),
            quote!(add.eq X(0), X(1), X(2)),
        ] {
            assert!(parse_block(quote!(writer; #instruction; done:)).is_err());
        }
    }

    #[test]
    fn trailing_register_is_not_discarded_as_post_index() {
        let block = parse_block(quote!(writer; ldr X(0), [X(1)], X(2))).unwrap();
        let Statement::Inst(instruction) = &block.stmts[0] else {
            panic!("expected instruction")
        };
        assert_eq!(instruction.operands.len(), 3);
        assert!(matches!(
            instruction.operands.last(),
            Some(Operand::XReg(_))
        ));
    }

    #[test]
    fn label_definition_cannot_hide_other_tokens() {
        assert!(parse_block(quote!(writer; nop extra:)).is_err());
        let block = parse_block(quote!(writer; done:)).unwrap();
        assert!(matches!(&block.stmts[0], Statement::Label(name) if name == "done"));
    }

    #[test]
    fn system_register_fields_reject_overflow() {
        for name in [
            "S4_0_C0_C0_0",
            "S3_8_C0_C0_0",
            "S3_0_C16_C0_0",
            "S3_0_C0_C16_0",
            "S3_0_C0_C0_8",
            "S3_0_C0_C0_4294967295",
        ] {
            assert_eq!(parse_sysreg(name), None, "{name}");
        }
    }

    #[test]
    fn system_register_fields_require_exact_count_and_numbers() {
        for name in [
            "",
            "S",
            "S3_0_C0_C0",
            "S3_0_C0_C0_0_0",
            "S3__C0_C0_0",
            "S3_0_Cx_C0_0",
            "S3_0_C0_C0_4294967296",
        ] {
            assert_eq!(parse_sysreg(name), None, "{name}");
        }
        assert_eq!(parse_sysreg("S0_0_C0_C0_0"), Some(0));
        assert_eq!(parse_sysreg("S3_7_C15_C15_7"), Some(0xffff));
        assert_eq!(parse_sysreg("s3_3_c4_c4_0"), Some(0xda20));
        assert_eq!(parse_sysreg("S3_3_4_4_0"), Some(0xda20));
    }

    #[test]
    fn parse_sysreg_packs_fields_for_mrs_msr() {
        assert_eq!(parse_sysreg("S3_3_C4_C4_0"), Some(0xDA20));
        assert_eq!(parse_sysreg("S3_3_C4_C4_1"), Some(0xDA21));
        assert_eq!(parse_sysreg("S3_3_C4_C2_0"), Some(0xDA10));
    }

    #[test]
    fn parses_vector_register_lists_as_one_operand() {
        let block = parse_block(quote!(
            writer;
            tbl V(0).b16, { V(1).b16, V(2).b16, V(3).b16, V(4).b16 }, V(5).b16
        ))
        .unwrap();
        let Statement::Inst(instruction) = &block.stmts[0] else {
            panic!("expected instruction");
        };
        let Operand::VectorRegisterList(registers) = &instruction.operands[1] else {
            panic!("expected vector register list");
        };
        assert_eq!(registers.len(), 4);
    }

    #[test]
    fn rejects_malformed_vector_register_lists() {
        assert!(parse_block(quote!(writer; tbl V(0).b16, {}, V(1).b16)).is_err());
        assert!(
            parse_block(quote!(
                writer;
                tbl V(0).b16,
                    { V(1).b16, V(2).b16, V(3).b16, V(4).b16, V(5).b16 },
                    V(6).b16
            ))
            .is_err()
        );
        assert!(parse_block(quote!(writer; tbl V(0).b16, { X(1) }, V(2).b16)).is_err());
    }
}
