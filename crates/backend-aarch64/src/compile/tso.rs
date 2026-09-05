#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) enum TsoPatch {
    Load {
        fault_offset: u32,
        fallback_offset: u32,
        branch_word: u32,
    },
    Store {
        fault_offset: u32,
        fallback_offset: u32,
        branch_word: u32,
    },
}

impl TsoPatch {
    pub(super) fn is_valid(self, words: &[u32], epilogue_offset: u32) -> bool {
        let (fault, fallback, branch, barrier_index, barrier) = match self {
            Self::Load {
                fault_offset,
                fallback_offset,
                branch_word,
            } => (fault_offset, fallback_offset, branch_word, 1, 0x9),
            Self::Store {
                fault_offset,
                fallback_offset,
                branch_word,
            } => (fault_offset, fallback_offset, branch_word, 0, 0xb),
        };
        if fault & 3 != 0
            || fallback & 3 != 0
            || fault >= epilogue_offset
            || fallback < epilogue_offset
        {
            return false;
        }
        let fault = i64::from(fault / 4);
        let fallback = i64::from(fallback / 4);
        let outward = fallback - fault;
        let inward = fault + 1 - (fallback + 2);
        let reach = -(1_i64 << 25)..(1_i64 << 25);
        if !reach.contains(&outward) || !reach.contains(&inward) {
            return false;
        }
        let Some(cold) = words.get(fallback as usize..fallback as usize + 3) else {
            return false;
        };
        branch == aarch64_asm::enc::b(outward as i32)
            && cold[barrier_index] == aarch64_asm::enc::dmb(barrier)
            && cold[2] == aarch64_asm::enc::b(inward as i32)
    }
}
