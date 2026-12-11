use aarch64_ir::{NzcvCondition, Type, ValueId};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub(in crate::compile) enum Cond {
    Eq = 0,
    Ne = 1,
    Cs = 2,
    Cc = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    Vc = 7,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct MulExpr {
    pub(super) lhs: ValueId,
    pub(super) rhs: ValueId,
    pub(super) ty: Type,
    pub(super) bits: u8,
}

impl Cond {
    pub(in crate::compile) const fn from_nzcv(condition: NzcvCondition) -> Self {
        match condition {
            NzcvCondition::Equal => Self::Eq,
            NzcvCondition::NotEqual => Self::Ne,
            NzcvCondition::CarrySet => Self::Cs,
            NzcvCondition::CarryClear => Self::Cc,
            NzcvCondition::Minus => Self::Mi,
            NzcvCondition::Plus => Self::Pl,
            NzcvCondition::Overflow => Self::Vs,
            NzcvCondition::NotOverflow => Self::Vc,
            NzcvCondition::Higher => Self::Hi,
            NzcvCondition::LowerOrSame => Self::Ls,
            NzcvCondition::GreaterOrEqual => Self::Ge,
            NzcvCondition::Less => Self::Lt,
            NzcvCondition::Greater => Self::Gt,
            NzcvCondition::LessOrEqual => Self::Le,
        }
    }

    pub(in crate::compile) const fn inverted(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Cs => Self::Cc,
            Self::Cc => Self::Cs,
            Self::Mi => Self::Pl,
            Self::Pl => Self::Mi,
            Self::Vs => Self::Vc,
            Self::Vc => Self::Vs,
            Self::Hi => Self::Ls,
            Self::Ls => Self::Hi,
            Self::Ge => Self::Lt,
            Self::Lt => Self::Ge,
            Self::Gt => Self::Le,
            Self::Le => Self::Gt,
        }
    }
}

#[derive(Copy, Clone)]
pub(super) enum SelectCondition {
    Compare {
        lhs: ValueId,
        rhs: ValueId,
        condition: Cond,
    },
    Test {
        lhs: ValueId,
        rhs: ValueId,
        condition: Cond,
    },
    Pstate(Cond),
    Value(ValueId),
}
