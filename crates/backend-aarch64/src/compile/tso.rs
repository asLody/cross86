#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) enum TsoPatch {
    Load {
        fault_offset: u32,
        barrier_offset: u32,
        relaxed_word: u32,
    },
    Store {
        fault_offset: u32,
        fallback_offset: u32,
        branch_word: u32,
    },
}
