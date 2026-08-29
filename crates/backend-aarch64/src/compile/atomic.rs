#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct AtomicSlowPath {
    pub(crate) fault_offset: u32,
    pub(crate) fallback: AtomicFallback,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum AtomicFallback {
    Emulate { instruction: u32 },
    Redirect { entry_offset: u32, branch_word: u32 },
}
