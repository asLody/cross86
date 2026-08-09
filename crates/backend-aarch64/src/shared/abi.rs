#[derive(Copy, Clone)]
pub(crate) struct JitAbi {
    pub(crate) state: u8,
    pub(crate) result: u8,
    pub(crate) cache: u8,
    pub(crate) resolver: u8,
    pub(crate) target: u8,
    pub(crate) stub_arg: u8,
    pub(crate) callret: u8,
    pub(crate) pf: u8,
    pub(crate) af: u8,
    pub(crate) guest: [u8; 16],
    pub(crate) guest_vectors: [u8; 16],
    pub(crate) allocatable: u32,
    pub(crate) scratch: u32,
    pub(crate) vector_allocatable: u32,
    pub(crate) vector_scratch: u32,
    pub(crate) dispatch_saved: [u8; 12],
    pub(crate) dispatch_saved_vectors: [u8; 8],
}

const AAPCS64_JIT_ABI: JitAbi = JitAbi {
    state: 28,
    result: 0,
    cache: 1,
    resolver: 2,
    target: 3,
    stub_arg: 3,
    callret: 25,
    pf: 26,
    af: 27,
    guest: [4, 7, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 29],
    guest_vectors: [
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    ],
    allocatable: (1 << 20) | (1 << 21) | (1 << 22) | (1 << 23) | (1 << 24) | (1 << 30),
    scratch: 0x0004_000f,
    vector_allocatable: 0x0000_ff00,
    vector_scratch: 0x0000_00ff,
    dispatch_saved: [19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
    dispatch_saved_vectors: [8, 9, 10, 11, 12, 13, 14, 15],
};

// Windows reserves x18 as its platform register. x30 is already preserved by
// the dispatch boundary, so use it as the fifth codegen scratch register
// instead of making every lowering path cope with a smaller scratch bank.
const WINDOWS_JIT_ABI: JitAbi = JitAbi {
    allocatable: AAPCS64_JIT_ABI.allocatable & !(1 << 30),
    scratch: (AAPCS64_JIT_ABI.scratch & !(1 << 18)) | (1 << 30),
    ..AAPCS64_JIT_ABI
};

#[cfg(target_os = "windows")]
pub(crate) const JIT_ABI: JitAbi = WINDOWS_JIT_ABI;

#[cfg(not(target_os = "windows"))]
pub(crate) const JIT_ABI: JitAbi = AAPCS64_JIT_ABI;

const _: () = {
    validate(AAPCS64_JIT_ABI);
    validate(WINDOWS_JIT_ABI);
    assert!(WINDOWS_JIT_ABI.allocatable & (1 << 18) == 0);
    assert!(WINDOWS_JIT_ABI.scratch & (1 << 18) == 0);
};

const fn validate(abi: JitAbi) {
    assert!(abi.allocatable & abi.scratch == 0);
    assert!(abi.allocatable & (1 << abi.state) == 0);
    assert!(abi.scratch & (1 << abi.state) == 0);
    assert!(abi.scratch & (1 << abi.stub_arg) != 0);
    assert!(abi.scratch & (1 << abi.result) != 0);
    assert!((abi.allocatable | abi.scratch) & (1 << abi.callret) == 0);
    assert!((abi.allocatable | abi.scratch) & (1 << abi.pf) == 0);
    assert!((abi.allocatable | abi.scratch) & (1 << abi.af) == 0);
    assert!(abi.pf != abi.af);
    assert!(abi.vector_allocatable & abi.vector_scratch == 0);
}

/// Host register carrying the call/return shadow-stack pointer in translated code.
pub const CALLRET_SP: u8 = JIT_ABI.callret;
