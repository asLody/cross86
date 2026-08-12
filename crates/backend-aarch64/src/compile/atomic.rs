#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct AtomicSlowPath {
    pub(crate) fault_offset: u32,
    pub(crate) entry_offset: u32,
    pub(crate) branch_word: u32,
    pub(crate) lock_scope: Option<LockScope>,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct LockScope {
    pub(crate) start_offset: u32,
    pub(crate) end_offset: u32,
    pub(crate) registers: [u8; 2],
    pub(crate) owner_register: u8,
}
