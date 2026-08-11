#[derive(Copy, Clone)]
pub(crate) struct JitCallingConvention {
    pub(crate) context: u8,
    pub(crate) shadow_stack: u8,
    pub(crate) guest: GuestRegisters,
    pub(crate) flags: FlagRegisters,
    pub(crate) codegen: CodegenRegisters,
    pub(crate) runtime: RuntimeRegisters,
    pub(crate) preserved: PreservedRegisters,
}

#[derive(Copy, Clone)]
pub(crate) struct GuestRegisters {
    pub(crate) gprs: [u8; 16],
    pub(crate) vectors: [u8; 16],
}

#[derive(Copy, Clone)]
pub(crate) struct FlagRegisters {
    pub(crate) pf: u8,
    pub(crate) af: u8,
}

#[derive(Copy, Clone)]
pub(crate) struct CodegenRegisters {
    pub(crate) result: u8,
    pub(crate) allocatable_gprs: u32,
    pub(crate) scratch_gprs: u32,
    pub(crate) allocatable_vectors: u32,
    pub(crate) scratch_vectors: u32,
}

#[derive(Copy, Clone)]
pub(crate) struct RuntimeRegisters {
    pub(crate) cache_address: u8,
    pub(crate) resolver_scratch: u8,
    pub(crate) transfer: u8,
}

#[derive(Copy, Clone)]
pub(crate) struct PreservedRegisters {
    pub(crate) gprs: [u8; 12],
    pub(crate) vectors: [u8; 8],
}

const AAPCS64_JIT_ABI: JitCallingConvention = JitCallingConvention {
    context: 28,
    shadow_stack: 25,
    guest: GuestRegisters {
        gprs: [4, 7, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 29],
        vectors: [
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        ],
    },
    flags: FlagRegisters { pf: 26, af: 27 },
    codegen: CodegenRegisters {
        result: 0,
        allocatable_gprs: register_mask(&[20, 21, 22, 23, 24, 30]),
        scratch_gprs: register_mask(&[0, 1, 2, 3, 18]),
        allocatable_vectors: 0x0000_ff00,
        scratch_vectors: 0x0000_00ff,
    },
    runtime: RuntimeRegisters {
        cache_address: 1,
        resolver_scratch: 2,
        transfer: 3,
    },
    preserved: PreservedRegisters {
        gprs: [19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
        vectors: [8, 9, 10, 11, 12, 13, 14, 15],
    },
};

// Windows reserves x18 as the platform register carrying the current TEB.
// Dynamic scratch registers supplement these fixed temporaries when lowering
// needs more than the four volatile argument registers.
const WINDOWS_ARM64_JIT_ABI: JitCallingConvention = JitCallingConvention {
    codegen: CodegenRegisters {
        scratch_gprs: register_mask(&[0, 1, 2, 3]),
        ..AAPCS64_JIT_ABI.codegen
    },
    ..AAPCS64_JIT_ABI
};

// Keep the translated x64 register view compatible with the Windows translator:
// volatile boundary registers move to their long-lived translated locations,
// while x64 nonvolatile registers and vectors retain their ARM64EC locations.
// x15, x6, and x7 are cross86-private state/flag registers, not Windows ABI state.
const ARM64EC_JIT_ABI: JitCallingConvention = JitCallingConvention {
    context: 15,
    shadow_stack: 17,
    guest: GuestRegisters {
        gprs: [24, 0, 1, 27, 28, 29, 25, 26, 2, 3, 4, 23, 19, 20, 21, 22],
        vectors: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    },
    flags: FlagRegisters { pf: 6, af: 7 },
    codegen: CodegenRegisters {
        result: 8,
        allocatable_gprs: register_mask(&[10, 11, 12, 13, 14, 30]),
        scratch_gprs: register_mask(&[5, 8, 9, 16]),
        allocatable_vectors: 0xfffc_0000,
        scratch_vectors: 0x0003_0000,
    },
    runtime: RuntimeRegisters {
        cache_address: 9,
        resolver_scratch: 5,
        transfer: 16,
    },
    preserved: PreservedRegisters {
        gprs: [19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
        vectors: [8, 9, 10, 11, 12, 13, 14, 15],
    },
};

#[cfg(target_arch = "arm64ec")]
pub(crate) const JIT_ABI: JitCallingConvention = ARM64EC_JIT_ABI;

#[cfg(all(not(target_arch = "arm64ec"), target_os = "windows"))]
pub(crate) const JIT_ABI: JitCallingConvention = WINDOWS_ARM64_JIT_ABI;

#[cfg(all(not(target_arch = "arm64ec"), not(target_os = "windows")))]
pub(crate) const JIT_ABI: JitCallingConvention = AAPCS64_JIT_ABI;

const _: () = {
    validate(AAPCS64_JIT_ABI);
    validate(WINDOWS_ARM64_JIT_ABI);
    validate(ARM64EC_JIT_ABI);
    assert!(WINDOWS_ARM64_JIT_ABI.codegen.allocatable_gprs & (1 << 18) == 0);
    assert!(WINDOWS_ARM64_JIT_ABI.codegen.scratch_gprs & (1 << 18) == 0);
    assert!(ARM64EC_JIT_ABI.codegen.allocatable_gprs & (1 << 18) == 0);
    assert!(ARM64EC_JIT_ABI.codegen.scratch_gprs & (1 << 18) == 0);
};

const fn validate(abi: JitCallingConvention) {
    let codegen_gprs = abi.codegen.allocatable_gprs | abi.codegen.scratch_gprs;
    let fixed_gprs = register_mask(&abi.guest.gprs)
        | register_mask(&[abi.context, abi.shadow_stack, abi.flags.pf, abi.flags.af]);

    assert!(abi.codegen.allocatable_gprs & abi.codegen.scratch_gprs == 0);
    assert!(codegen_gprs & fixed_gprs == 0);
    assert!(registers_are_unique(&abi.guest.gprs));
    assert!(registers_are_unique(&abi.guest.vectors));
    assert!(abi.codegen.scratch_gprs & (1 << abi.codegen.result) != 0);
    assert!(abi.codegen.scratch_gprs & (1 << abi.runtime.cache_address) != 0);
    assert!(abi.codegen.scratch_gprs & (1 << abi.runtime.resolver_scratch) != 0);
    assert!(abi.codegen.scratch_gprs & (1 << abi.runtime.transfer) != 0);
    assert!(abi.flags.pf != abi.flags.af);

    let codegen_vectors = abi.codegen.allocatable_vectors | abi.codegen.scratch_vectors;
    assert!(abi.codegen.allocatable_vectors & abi.codegen.scratch_vectors == 0);
    assert!(codegen_vectors & register_mask(&abi.guest.vectors) == 0);
}

const fn register_mask(registers: &[u8]) -> u32 {
    let mut mask = 0_u32;
    let mut index = 0;
    while index < registers.len() {
        assert!(registers[index] < 32);
        mask |= 1 << registers[index];
        index += 1;
    }
    mask
}

const fn registers_are_unique(registers: &[u8]) -> bool {
    let mut mask = 0_u32;
    let mut index = 0;
    while index < registers.len() {
        let bit = 1 << registers[index];
        if mask & bit != 0 {
            return false;
        }
        mask |= bit;
        index += 1;
    }
    true
}

/// Host register carrying the translated call/return shadow-stack pointer.
pub const CALLRET_SP: u8 = JIT_ABI.shadow_stack;
