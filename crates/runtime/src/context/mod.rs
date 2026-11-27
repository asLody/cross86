use crate::block::ExitRecord;
use crate::fault::SynchronousFault;
pub use crate::simd_cache::SimdCacheDescriptor;
use core::mem::{offset_of, size_of};
use core::ops::{Deref, DerefMut};

pub const GPR_COUNT: usize = 16;
pub const VECTOR_REG_COUNT: usize = 16;
pub const VECTOR_REG_SIZE: usize = 16;
pub const X87_STACK_DEPTH: usize = 8;

/// `GuestContext.segment_base_dirty` bit: visible FS selector changed and the
/// frontend should refresh the effective FS base before the next block uses it.
pub const SEGMENT_BASE_DIRTY_FS: u8 = 1 << 0;
/// `GuestContext.segment_base_dirty` bit: visible GS selector changed and the
/// frontend should refresh the effective GS base before the next block uses it.
pub const SEGMENT_BASE_DIRTY_GS: u8 = 1 << 1;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Gpr {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Gpr {
    #[must_use]
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C, align(64))]
pub struct GuestContext {
    pub runtime: RuntimeState,
    pub guest: GuestState,
    pub backend: BackendState,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[repr(C, align(16))]
pub struct BackendState {
    pub helper_call_entry: u64,
    /// XCR0 image published before guest entry. Zero denotes unavailable
    /// OSXSAVE and makes XGETBV raise #UD.
    pub xcr0: u64,
    pub native_leaf_return_entry: u64,
    /// Incoming x64 RIP of the last live ARM64EC callback body.
    pub callback_fast_rip: u64,
    /// Chained host entry for `callback_fast_rip`.
    pub callback_fast_host: u64,
    pub atomic_helper_arg2: u64,
    pub jit_return_cache_entry: u64,
    pub jit_return_lookup_entry: u64,
    pub jit_link_miss_entry: u64,
    pub native_jump_entry: u64,
    /// The three arguments and the target of the running native leaf, for calling
    /// it again through the full native exit after a fault.
    pub native_leaf_args: [u64; 4],
    /// Shared GPR-only helper call stub entry for helpers that preserve SIMD/FP state.
    pub gpr_helper_call_entry: u64,
    /// Direct `JIT_ABI`-native entry point (`x28 = ctx`, `w16 = sub`) for hot x87 ops.
    pub x87_jit_fast_entry: u64,
    /// Frontend-owned return cookie for fast native-to-JIT returns (ARM64EC).
    /// Stored here instead of `CpuArea.emulator_data_inline` so the CPU area
    /// inline slot remains free for Wine/FEX sideband protocols.
    pub native_return_cookie: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C, align(16))]
pub struct GuestState {
    pub gpr: [u64; GPR_COUNT],
    pub rip: u64,
    /// Arithmetic flags in their architectural RFLAGS bit positions.
    pub arithmetic_flags: u32,
    /// Keeps the following scalar state naturally aligned.
    pub arithmetic_pad: [u8; 12],
    /// Direction flag: 0 = forward, 1 = backward.
    pub df: u8,
    /// Alignment padding.
    pub flags_pad: u8,
    /// Packed signed string-op pointer deltas for element sizes 1/2/4/8.
    ///
    /// Byte order is `{1, 2, 4, 8}` when DF=0 and `{-1, -2, -4, -8}` when
    /// DF=1. The JIT reads one signed byte instead of recomputing the delta
    /// from `df` at every string instruction.
    pub df_step: u32,
    /// System flags: TF (bit 8), IF (bit 9), IOPL (bits 13:12), etc.
    /// Only modified by POPFQ, signal restore, and debugger.
    pub rflags_system: u64,
    /// Architectural 16-bit segment selectors. In long mode these are mostly
    /// vestigial, but 32-bit compatibility code can still observe them through
    /// PUSH/POP/MOV segment instructions.
    pub es: u16,
    pub cs: u16,
    pub ss: u16,
    pub ds: u16,
    pub fs: u16,
    pub gs: u16,
    /// Pending frontend refresh for effective FS/GS bases after selector writes.
    pub segment_base_dirty: u8,
    pub segment_pad: [u8; 3],
    pub fs_base: u64,
    pub gs_base: u64,
    pub fp_status: u16,
    pub fp_control: u16,
    pub mxcsr: u32,
    /// x87 FPU register stack (physical slots 0-7). Each entry stores the
    /// bit-pattern of an f64 value; 80-bit precision is only used at
    /// load/store boundaries via helper conversion.
    pub x87_stack: [u64; X87_STACK_DEPTH],
    /// x87 TOP pointer (0-7). ST(0) = x87_stack[(top + 0) & 7].
    pub x87_top: u8,
    /// Abridged tag word: one bit per physical slot (bit i = 1 means non-empty).
    pub x87_tag_abridged: u8,
    /// One bit per physical slot with a valid ext80 sidecar.
    pub x87_precise_valid: u8,
    /// Keeps the following 32-bit state naturally aligned.
    pub simd_cache_pad0: u8,
    /// YMM high halves represented as zero without rewriting their backing bytes.
    /// Read and replace them through the `ymm_hi_*` methods below.
    pub ymm_hi_zero_bits: u32,
    /// FPSR-layout image of the SSE exceptions currently UNMASKED in `mxcsr`
    /// (bit set = the matching MXCSR mask bit is clear). The JIT's deferred
    /// FPSR export model reads this on every FP op to decide whether an
    /// unmasked-#XM check is needed at all; it must stay in sync with the
    /// MXCSR mask bits. Rust-side writers must go through [`Self::set_mxcsr`].
    /// Lives in former x87 padding to keep the SIMD arrays 16-byte aligned.
    pub mxcsr_unmasked_fpsr: u32,
    /// ext80 sign/exponent halves for the per-slot precise sidecars.
    pub x87_precise_signexp: [u16; X87_STACK_DEPTH],
    /// ext80 significand halves for the per-slot precise sidecars.
    pub x87_precise_signif: [u64; X87_STACK_DEPTH],
    pub xmm: [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
    pub ymm_hi: [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
#[repr(C, align(16))]
pub struct RuntimeScratch {
    pub xmm_valid_mask: u32,
    pub interrupt_doorbell: u32,
    pub simd_cache_descriptor: u64,
    pub segment_limit_fn: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C, align(16))]
pub struct RuntimeState {
    pub ret_cache_ptr: u64,
    pub ret_cache_mask: u64,
    pub exit: ExitRecord,
    pub fault: SynchronousFault,
    pub rng_state: u64,
    pub scratch: RuntimeScratch,
    pub byte_bit_weights: [u8; VECTOR_REG_SIZE],
    pub reverse_dword_indices: [u8; VECTOR_REG_SIZE],
    pub aes_keygen_swizzle: [u8; VECTOR_REG_SIZE],
    pub sha1_round_constants: [[u32; 4]; 4],
    pub fp32_even_sign_mask: [u32; 4],
    pub fp64_even_sign_mask: [u64; 2],
    pub callret_stack_ptr: u64,
    pub callret_stack_base: u64,
    pub callret_stack_guard_start: u64,
    pub callret_stack_end: u64,
    pub native_exit: u64,
    pub helper_table_ptr: u64,
    pub cpuid_table_ptr: u64,
    pub jit_runtime_context: u64,
    pub jit_miss_resolver_fn: u64,
    pub jit_dispatch_entry: u64,
    pub jit_dynamic_transfer: u64,
    pub jit_native_exit_entry: u64,
    pub jit_indirect_miss_entry: u64,
    pub jit_call_miss_entry: u64,
    pub jit_return_miss_entry: u64,
    pub jit_return_entry: u64,
    pub jit_recovery_entry: u64,
    pub jit_miss_link_site: u64,
}

impl Default for GuestState {
    #[inline]
    fn default() -> Self {
        Self {
            gpr: [0; GPR_COUNT],
            rip: 0,
            arithmetic_flags: 0,
            arithmetic_pad: [0; 12],
            df: 0,
            flags_pad: 0,
            df_step: DF_STEP_FORWARD,
            rflags_system: 0x200, // IF=1 (user-mode default)
            es: 0,
            cs: 0x33,
            ss: 0x2b,
            ds: 0,
            fs: 0,
            gs: 0,
            segment_base_dirty: 0,
            segment_pad: [0; 3],
            fs_base: 0,
            gs_base: 0,
            fp_status: 0,
            fp_control: 0x037F,
            mxcsr: 0x1F80,
            x87_stack: [0; X87_STACK_DEPTH],
            x87_top: 0,
            x87_tag_abridged: 0,
            x87_precise_valid: 0,
            simd_cache_pad0: 0,
            ymm_hi_zero_bits: 0,
            mxcsr_unmasked_fpsr: 0,
            x87_precise_signexp: [0; X87_STACK_DEPTH],
            x87_precise_signif: [0; X87_STACK_DEPTH],
            xmm: [[0; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
            ymm_hi: [[0; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
        }
    }
}

impl Default for RuntimeState {
    #[inline]
    fn default() -> Self {
        Self {
            ret_cache_ptr: 0,
            ret_cache_mask: 0,
            exit: ExitRecord::default(),
            fault: SynchronousFault::default(),
            rng_state: 0,
            scratch: RuntimeScratch::default(),
            byte_bit_weights: [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128],
            reverse_dword_indices: [12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3],
            aes_keygen_swizzle: [4, 1, 14, 11, 1, 14, 11, 4, 12, 9, 6, 3, 9, 6, 3, 12],
            sha1_round_constants: [
                [0x5a82_7999; 4],
                [0x6ed9_eba1; 4],
                [0x8f1b_bcdc; 4],
                [0xca62_c1d6; 4],
            ],
            fp32_even_sign_mask: [0x8000_0000, 0, 0x8000_0000, 0],
            fp64_even_sign_mask: [0x8000_0000_0000_0000, 0],
            callret_stack_ptr: 0,
            callret_stack_base: 0,
            callret_stack_guard_start: 0,
            callret_stack_end: 0,
            native_exit: 0,
            helper_table_ptr: 0,
            cpuid_table_ptr: 0,
            jit_runtime_context: 0,
            jit_miss_resolver_fn: 0,
            jit_dispatch_entry: 0,
            jit_dynamic_transfer: 0,
            jit_native_exit_entry: 0,
            jit_indirect_miss_entry: 0,
            jit_call_miss_entry: 0,
            jit_return_miss_entry: 0,
            jit_return_entry: 0,
            jit_recovery_entry: 0,
            jit_miss_link_site: 0,
        }
    }
}

impl Default for GuestContext {
    #[inline]
    fn default() -> Self {
        Self {
            runtime: RuntimeState::default(),
            guest: GuestState::default(),
            backend: BackendState::default(),
        }
    }
}

impl Deref for GuestContext {
    type Target = GuestState;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.guest
    }
}

impl DerefMut for GuestContext {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guest
    }
}

// RFLAGS bit positions.
const CF_BIT: u64 = 0;
const PF_BIT: u64 = 2;
const AF_BIT: u64 = 4;
const ZF_BIT: u64 = 6;
const SF_BIT: u64 = 7;
const DF_BIT: u64 = 10;
const OF_BIT: u64 = 11;
const RFLAGS_ARITHMETIC_MASK: u64 =
    (1 << CF_BIT) | (1 << PF_BIT) | (1 << AF_BIT) | (1 << ZF_BIT) | (1 << SF_BIT) | (1 << OF_BIT);
// Reserved bit 1 is always set in RFLAGS.
const RFLAGS_RESERVED: u64 = 0x2;

/// Packed signed string-op deltas for DF=0: `{+1, +2, +4, +8}`.
pub const DF_STEP_FORWARD: u32 = 0x0804_0201;
/// Packed signed string-op deltas for DF=1: `{-1, -2, -4, -8}`.
pub const DF_STEP_BACKWARD: u32 = 0xF8FC_FEFF;

/// TF (Trap Flag) bit position in RFLAGS.
pub const RFLAGS_TF: u64 = 1 << 8;

/// Mask covering all system flag bits stored in `rflags_system`.
/// Bits: TF(8), IF(9), IOPL(12-13), NT(14), RF(16), VM(17), AC(18), VIF(19), VIP(20), ID(21).
pub const RFLAGS_SYSTEM_MASK: u64 = (1 << 8)
    | (1 << 9)
    | (3 << 12)
    | (1 << 14)
    | (1 << 16)
    | (1 << 17)
    | (1 << 18)
    | (1 << 19)
    | (1 << 20)
    | (1 << 21);

// AArch64 NZCV bit positions within the 32-bit register.
/// FPSR-layout image of the exceptions left unmasked by an MXCSR value.
///
/// MXCSR mask bits IM/DM/ZM/OM/UM/PM live at bits [7..13); a clear mask bit
/// means the exception is unmasked. The FPSR sticky-bit layout is
/// IOC(0), DZC(1), OFC(2), UFC(3), IXC(4), IDC(7).
#[must_use]
#[inline]
pub const fn mxcsr_unmasked_fpsr_image(mxcsr: u32) -> u32 {
    let unmasked = !(mxcsr >> 7);
    (unmasked & 1)
        | (((unmasked >> 2) & 0x7) << 1)
        | (((unmasked >> 5) & 1) << 4)
        | (((unmasked >> 1) & 1) << 7)
}

/// Convert MXCSR sticky exception bits to the corresponding FPSR image.
#[must_use]
#[inline]
pub const fn fpsr_status_from_mxcsr(mxcsr: u32) -> u32 {
    (mxcsr & 1) | (((mxcsr >> 2) & 0x0f) << 1) | (((mxcsr >> 1) & 1) << 7)
}

/// Convert AArch64 FPSR sticky exception bits to the corresponding MXCSR
/// status-bit image.
#[must_use]
#[inline]
pub const fn mxcsr_status_from_fpsr(fpsr: u32) -> u32 {
    (fpsr & 1) | (((fpsr >> 1) & 0x0f) << 2) | (((fpsr >> 7) & 1) << 1)
}

impl GuestState {
    #[must_use]
    #[inline]
    pub fn ymm_hi_value(&self, index: usize) -> [u8; VECTOR_REG_SIZE] {
        if self.ymm_hi_zero_bits & (1 << index) != 0 {
            [0; VECTOR_REG_SIZE]
        } else {
            self.ymm_hi[index]
        }
    }

    #[must_use]
    pub fn ymm_hi_values(&self) -> [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT] {
        core::array::from_fn(|index| self.ymm_hi_value(index))
    }

    #[inline]
    pub fn set_ymm_hi_value(&mut self, index: usize, value: [u8; VECTOR_REG_SIZE]) {
        self.ymm_hi[index] = value;
        self.ymm_hi_zero_bits &= !(1 << index);
    }

    #[inline]
    pub fn set_ymm_hi_values(&mut self, values: [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT]) {
        self.ymm_hi = values;
        self.ymm_hi_zero_bits = 0;
    }
}

impl GuestContext {
    /// Drop pointers and transient state owned by the current runtime thread.
    ///
    /// The architectural guest state in this struct is cloneable, but these
    /// fields are bindings into the host engine/thread that must be installed
    /// by `EngineThread::prepare_guest_context` before generated code runs.
    #[inline]
    pub fn clear_runtime_bindings(&mut self) {
        self.runtime.ret_cache_ptr = 0;
        self.runtime.ret_cache_mask = 0;
        self.runtime.callret_stack_ptr = 0;
        self.runtime.callret_stack_base = 0;
        self.runtime.callret_stack_end = 0;
        self.runtime.native_exit = 0;
        self.runtime.helper_table_ptr = 0;
        self.runtime.cpuid_table_ptr = 0;
        self.runtime.jit_runtime_context = 0;
        self.runtime.jit_miss_resolver_fn = 0;
        self.runtime.scratch.segment_limit_fn = 0;
        self.runtime.jit_dispatch_entry = 0;
        self.runtime.jit_dynamic_transfer = 0;
        self.runtime.jit_native_exit_entry = 0;
        self.runtime.jit_indirect_miss_entry = 0;
        self.runtime.jit_call_miss_entry = 0;
        self.runtime.jit_return_miss_entry = 0;
        self.runtime.jit_return_entry = 0;
        self.runtime.jit_recovery_entry = 0;
        self.runtime.jit_miss_link_site = 0;
        self.backend.callback_fast_rip = 0;
        self.backend.callback_fast_host = 0;
        self.backend.atomic_helper_arg2 = 0;
        self.backend.jit_return_cache_entry = 0;
        self.backend.jit_return_lookup_entry = 0;
        self.backend.jit_link_miss_entry = 0;
        self.backend.native_return_cookie = 0;
    }

    /// Replace the guest MXCSR image and keep the derived unmasked-exception
    /// FPSR mask coherent. All Rust-side MXCSR replacements must use this;
    /// status-bit ORs may write `mxcsr` directly (mask bits unchanged).
    #[inline]
    pub fn set_mxcsr(&mut self, value: u32) {
        self.mxcsr = value;
        self.mxcsr_unmasked_fpsr = mxcsr_unmasked_fpsr_image(value);
    }

    /// Reconstruct a standard x86-64 RFLAGS value from the canonical fields.
    #[must_use]
    pub fn reconstruct_rflags(&self) -> u64 {
        let mut flags = RFLAGS_RESERVED | u64::from(self.arithmetic_flags);

        // DF
        if self.df != 0 {
            flags |= 1 << DF_BIT;
        }

        // System flags (TF/IF/IOPL/NT/RF/VM/AC/VIF/VIP/ID)
        flags |= self.rflags_system & RFLAGS_SYSTEM_MASK;

        flags
    }

    /// Import a standard x86-64 RFLAGS value into the canonical fields.
    pub fn set_rflags(&mut self, value: u64) {
        self.arithmetic_flags = (value & RFLAGS_ARITHMETIC_MASK) as u32;

        // DF
        self.set_df(((value >> DF_BIT) & 1) as u8);

        // System flags
        self.rflags_system = value & RFLAGS_SYSTEM_MASK;

        self.flags_pad = 0;
    }
}

pub struct GuestContextLayout;

impl GuestContextLayout {
    const GUEST: usize = offset_of!(GuestContext, guest);
    const RUNTIME: usize = offset_of!(GuestContext, runtime);

    pub const GPR_BASE: usize = Self::GUEST + offset_of!(GuestState, gpr);
    pub const RIP: usize = Self::GUEST + offset_of!(GuestState, rip);
    pub const ARITHMETIC_FLAGS: usize = Self::GUEST + offset_of!(GuestState, arithmetic_flags);
    pub const DF: usize = Self::GUEST + offset_of!(GuestState, df);
    pub const DF_STEP: usize = Self::GUEST + offset_of!(GuestState, df_step);
    pub const RFLAGS_SYSTEM: usize = Self::GUEST + offset_of!(GuestState, rflags_system);
    pub const ES: usize = Self::GUEST + offset_of!(GuestState, es);
    pub const CS: usize = Self::GUEST + offset_of!(GuestState, cs);
    pub const SS: usize = Self::GUEST + offset_of!(GuestState, ss);
    pub const DS: usize = Self::GUEST + offset_of!(GuestState, ds);
    pub const FS: usize = Self::GUEST + offset_of!(GuestState, fs);
    pub const GS: usize = Self::GUEST + offset_of!(GuestState, gs);
    pub const SEGMENT_BASE_DIRTY: usize = Self::GUEST + offset_of!(GuestState, segment_base_dirty);
    pub const FS_BASE: usize = Self::GUEST + offset_of!(GuestState, fs_base);
    pub const GS_BASE: usize = Self::GUEST + offset_of!(GuestState, gs_base);
    pub const EXIT: usize = Self::RUNTIME + offset_of!(RuntimeState, exit);
    pub const EXIT_HEADER: usize = Self::EXIT + offset_of!(ExitRecord, tag);
    pub const EXIT_FLAGS: usize = Self::EXIT + offset_of!(ExitRecord, flags);
    pub const EXIT_RIP: usize = Self::EXIT + offset_of!(ExitRecord, rip);
    pub const EXIT_ARG0: usize = Self::EXIT + offset_of!(ExitRecord, arg0);
    pub const EXIT_ARG1: usize = Self::EXIT + offset_of!(ExitRecord, arg1);
    pub const FAULT: usize = Self::RUNTIME + offset_of!(RuntimeState, fault);
    pub const FP_STATUS: usize = Self::GUEST + offset_of!(GuestState, fp_status);
    pub const FP_CONTROL: usize = Self::GUEST + offset_of!(GuestState, fp_control);
    pub const MXCSR: usize = Self::GUEST + offset_of!(GuestState, mxcsr);
    pub const MXCSR_UNMASKED_FPSR: usize =
        Self::GUEST + offset_of!(GuestState, mxcsr_unmasked_fpsr);
    pub const X87_STACK_BASE: usize = Self::GUEST + offset_of!(GuestState, x87_stack);
    pub const X87_TOP: usize = Self::GUEST + offset_of!(GuestState, x87_top);
    pub const X87_TAG: usize = Self::GUEST + offset_of!(GuestState, x87_tag_abridged);
    pub const X87_PRECISE_VALID: usize = Self::GUEST + offset_of!(GuestState, x87_precise_valid);
    pub const X87_PRECISE_SIGNEXP: usize =
        Self::GUEST + offset_of!(GuestState, x87_precise_signexp);
    pub const X87_PRECISE_SIGNIF: usize = Self::GUEST + offset_of!(GuestState, x87_precise_signif);
    pub const BYTE_BIT_WEIGHTS: usize = Self::RUNTIME + offset_of!(RuntimeState, byte_bit_weights);
    pub const REVERSE_DWORD_INDICES: usize =
        Self::RUNTIME + offset_of!(RuntimeState, reverse_dword_indices);
    pub const AES_KEYGEN_SWIZZLE: usize =
        Self::RUNTIME + offset_of!(RuntimeState, aes_keygen_swizzle);
    pub const SHA1_ROUND_CONSTANTS: usize =
        Self::RUNTIME + offset_of!(RuntimeState, sha1_round_constants);
    pub const FP32_EVEN_SIGN_MASK: usize =
        Self::RUNTIME + offset_of!(RuntimeState, fp32_even_sign_mask);
    pub const FP64_EVEN_SIGN_MASK: usize =
        Self::RUNTIME + offset_of!(RuntimeState, fp64_even_sign_mask);
    pub const RUNTIME_SCRATCH: usize = Self::RUNTIME + offset_of!(RuntimeState, scratch);
    pub const INTERRUPT_DOORBELL: usize =
        Self::RUNTIME_SCRATCH + offset_of!(RuntimeScratch, interrupt_doorbell);
    pub const SIMD_CACHE_DESCRIPTOR: usize =
        Self::RUNTIME_SCRATCH + offset_of!(RuntimeScratch, simd_cache_descriptor);
    pub const XMM_BASE: usize = Self::GUEST + offset_of!(GuestState, xmm);
    pub const YMM_HI_BASE: usize = Self::GUEST + offset_of!(GuestState, ymm_hi);
    pub const RET_CACHE_PTR: usize = Self::RUNTIME + offset_of!(RuntimeState, ret_cache_ptr);
    pub const RET_CACHE_MASK: usize = Self::RUNTIME + offset_of!(RuntimeState, ret_cache_mask);
    pub const CALLRET_STACK_PTR: usize =
        Self::RUNTIME + offset_of!(RuntimeState, callret_stack_ptr);
    pub const CALLRET_STACK_BASE: usize =
        Self::RUNTIME + offset_of!(RuntimeState, callret_stack_base);
    pub const CALLRET_STACK_GUARD_START: usize =
        Self::RUNTIME + offset_of!(RuntimeState, callret_stack_guard_start);
    pub const CALLRET_STACK_END: usize =
        Self::RUNTIME + offset_of!(RuntimeState, callret_stack_end);
    pub const NATIVE_EXIT: usize = Self::RUNTIME + offset_of!(RuntimeState, native_exit);
    pub const HELPER_TABLE_PTR: usize = Self::RUNTIME + offset_of!(RuntimeState, helper_table_ptr);
    pub const CPUID_TABLE_PTR: usize = Self::RUNTIME + offset_of!(RuntimeState, cpuid_table_ptr);
    pub const XCR0: usize = Self::BACKEND + offset_of!(BackendState, xcr0);
    pub const JIT_RUNTIME_CONTEXT: usize =
        Self::RUNTIME + offset_of!(RuntimeState, jit_runtime_context);
    pub const JIT_MISS_RESOLVER_FN: usize =
        Self::RUNTIME + offset_of!(RuntimeState, jit_miss_resolver_fn);
    pub const JIT_SEGMENT_LIMIT_FN: usize =
        Self::RUNTIME_SCRATCH + offset_of!(RuntimeScratch, segment_limit_fn);
    pub const JIT_DISPATCH_ENTRY: usize =
        Self::RUNTIME + offset_of!(RuntimeState, jit_dispatch_entry);
    pub const JIT_DYNAMIC_TRANSFER: usize =
        Self::RUNTIME + offset_of!(RuntimeState, jit_dynamic_transfer);
    pub const JIT_NATIVE_EXIT_ENTRY: usize =
        Self::RUNTIME + offset_of!(RuntimeState, jit_native_exit_entry);
    pub const JIT_INDIRECT_MISS_ENTRY: usize =
        Self::RUNTIME + offset_of!(RuntimeState, jit_indirect_miss_entry);
    pub const JIT_CALL_MISS_ENTRY: usize =
        Self::RUNTIME + offset_of!(RuntimeState, jit_call_miss_entry);
    pub const JIT_RETURN_MISS_ENTRY: usize =
        Self::RUNTIME + offset_of!(RuntimeState, jit_return_miss_entry);
    pub const JIT_RETURN_ENTRY: usize = Self::RUNTIME + offset_of!(RuntimeState, jit_return_entry);
    pub const JIT_RECOVERY_ENTRY: usize =
        Self::RUNTIME + offset_of!(RuntimeState, jit_recovery_entry);
    pub const BACKEND: usize = offset_of!(GuestContext, backend);
    pub const JIT_HELPER_CALL_ENTRY: usize =
        Self::BACKEND + offset_of!(BackendState, helper_call_entry);
    pub const JIT_GPR_HELPER_CALL_ENTRY: usize =
        Self::BACKEND + offset_of!(BackendState, gpr_helper_call_entry);
    pub const JIT_X87_FAST_ENTRY: usize =
        Self::BACKEND + offset_of!(BackendState, x87_jit_fast_entry);
    pub const NATIVE_RETURN_COOKIE: usize =
        Self::BACKEND + offset_of!(BackendState, native_return_cookie);
    pub const JIT_NATIVE_LEAF_RETURN_ENTRY: usize =
        Self::BACKEND + offset_of!(BackendState, native_leaf_return_entry);
    pub const JIT_NATIVE_JUMP_ENTRY: usize =
        Self::BACKEND + offset_of!(BackendState, native_jump_entry);
    /// The size the native jump stub keeps within, which tells a leaf it called
    /// from one a generated call made.
    pub const NATIVE_JUMP_STUB_BYTES: u64 = 128;
    pub const NATIVE_LEAF_ARGS: usize = Self::BACKEND + offset_of!(BackendState, native_leaf_args);
    pub const JIT_RETURN_CACHE_ENTRY: usize =
        Self::BACKEND + offset_of!(BackendState, jit_return_cache_entry);
    pub const JIT_RETURN_LOOKUP_ENTRY: usize =
        Self::BACKEND + offset_of!(BackendState, jit_return_lookup_entry);
    pub const JIT_LINK_MISS_ENTRY: usize =
        Self::BACKEND + offset_of!(BackendState, jit_link_miss_entry);
    pub const CALLBACK_FAST_RIP: usize =
        Self::BACKEND + offset_of!(BackendState, callback_fast_rip);
    pub const CALLBACK_FAST_HOST: usize =
        Self::BACKEND + offset_of!(BackendState, callback_fast_host);
    pub const ATOMIC_HELPER_ARG2: usize =
        Self::BACKEND + offset_of!(BackendState, atomic_helper_arg2);
    pub const JIT_MISS_LINK_SITE: usize =
        Self::RUNTIME + offset_of!(RuntimeState, jit_miss_link_site);
    pub const RNG_STATE: usize = Self::RUNTIME + offset_of!(RuntimeState, rng_state);
    pub const GPR_STRIDE: usize = size_of::<u64>();
    pub const VECTOR_STRIDE: usize = VECTOR_REG_SIZE;
    pub const YMM_HI_ZERO_BITS: usize = Self::GUEST + offset_of!(GuestState, ymm_hi_zero_bits);

    #[must_use]
    #[inline]
    pub const fn gpr(reg: Gpr) -> usize {
        Self::GPR_BASE + reg.index() * Self::GPR_STRIDE
    }

    #[must_use]
    #[inline]
    pub const fn xmm(lane: usize) -> usize {
        Self::XMM_BASE + lane * Self::VECTOR_STRIDE
    }

    #[must_use]
    #[inline]
    pub const fn ymm_hi(lane: usize) -> usize {
        Self::YMM_HI_BASE + lane * Self::VECTOR_STRIDE
    }

    /// Byte offset of x87 physical stack slot `i` (0..7) within `GuestContext`.
    #[must_use]
    #[inline]
    pub const fn x87_slot(i: usize) -> usize {
        Self::X87_STACK_BASE + i * size_of::<u64>()
    }
}

impl GuestContext {
    #[inline]
    pub fn set_df(&mut self, df: u8) {
        self.df = df & 1;
        self.df_step = df_step_table(self.df);
        self.flags_pad = 0;
    }
}

#[must_use]
#[inline]
pub const fn df_step_table(df: u8) -> u32 {
    if df & 1 == 0 {
        DF_STEP_FORWARD
    } else {
        DF_STEP_BACKWARD
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_offsets_are_monotonic_and_aligned() {
        let ctx = GuestContext::default();
        let base = (&ctx as *const GuestContext).cast::<u8>() as usize;
        let gpr = (&ctx.gpr as *const [u64; GPR_COUNT]).cast::<u8>() as usize - base;
        let rip = (&ctx.rip as *const u64).cast::<u8>() as usize - base;
        let ret_cache_ptr = (&ctx.runtime.ret_cache_ptr as *const u64).cast::<u8>() as usize - base;
        let ret_cache_mask =
            (&ctx.runtime.ret_cache_mask as *const u64).cast::<u8>() as usize - base;
        let arithmetic_flags = (&ctx.arithmetic_flags as *const u32).cast::<u8>() as usize - base;
        let es = (&ctx.es as *const u16).cast::<u8>() as usize - base;
        let cs = (&ctx.cs as *const u16).cast::<u8>() as usize - base;
        let ss = (&ctx.ss as *const u16).cast::<u8>() as usize - base;
        let ds = (&ctx.ds as *const u16).cast::<u8>() as usize - base;
        let fs = (&ctx.fs as *const u16).cast::<u8>() as usize - base;
        let gs = (&ctx.gs as *const u16).cast::<u8>() as usize - base;
        let segment_base_dirty =
            (&ctx.segment_base_dirty as *const u8).cast::<u8>() as usize - base;
        let fs_base = (&ctx.fs_base as *const u64).cast::<u8>() as usize - base;
        let gs_base = (&ctx.gs_base as *const u64).cast::<u8>() as usize - base;
        let exit = (&ctx.runtime.exit as *const ExitRecord).cast::<u8>() as usize - base;
        let fault = (&ctx.runtime.fault as *const SynchronousFault).cast::<u8>() as usize - base;
        let mxcsr = (&ctx.mxcsr as *const u32).cast::<u8>() as usize - base;
        let xmm = (&ctx.xmm as *const [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT]).cast::<u8>()
            as usize
            - base;
        let ymm_hi = (&ctx.ymm_hi as *const [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT]).cast::<u8>()
            as usize
            - base;
        let callret_stack_ptr =
            (&ctx.runtime.callret_stack_ptr as *const u64).cast::<u8>() as usize - base;
        let callret_stack_base =
            (&ctx.runtime.callret_stack_base as *const u64).cast::<u8>() as usize - base;
        let callret_stack_end =
            (&ctx.runtime.callret_stack_end as *const u64).cast::<u8>() as usize - base;
        let native_exit = (&ctx.runtime.native_exit as *const u64).cast::<u8>() as usize - base;
        let jit_miss_link_site =
            (&ctx.runtime.jit_miss_link_site as *const u64).cast::<u8>() as usize - base;
        let rng_state = (&ctx.runtime.rng_state as *const u64).cast::<u8>() as usize - base;

        assert_eq!(gpr, GuestContextLayout::GPR_BASE);
        assert_eq!(rip, GuestContextLayout::RIP);
        assert_eq!(ret_cache_ptr, GuestContextLayout::RET_CACHE_PTR);
        assert_eq!(ret_cache_mask, GuestContextLayout::RET_CACHE_MASK);
        assert_eq!(ret_cache_mask, ret_cache_ptr + size_of::<u64>());
        assert_eq!(arithmetic_flags, GuestContextLayout::ARITHMETIC_FLAGS);
        assert_eq!(es, GuestContextLayout::ES);
        assert_eq!(cs, GuestContextLayout::CS);
        assert_eq!(ss, GuestContextLayout::SS);
        assert_eq!(ds, GuestContextLayout::DS);
        assert_eq!(fs, GuestContextLayout::FS);
        assert_eq!(gs, GuestContextLayout::GS);
        assert_eq!(segment_base_dirty, GuestContextLayout::SEGMENT_BASE_DIRTY);
        assert_eq!(fs_base, GuestContextLayout::FS_BASE);
        assert_eq!(gs_base, GuestContextLayout::GS_BASE);
        assert_eq!(exit, GuestContextLayout::EXIT);
        assert_eq!(fault, GuestContextLayout::FAULT);
        assert!(rip > gpr);
        assert!(arithmetic_flags > rip);
        assert!(es > arithmetic_flags);
        assert!(cs > es);
        assert!(ss > cs);
        assert!(ds > ss);
        assert!(fs > ds);
        assert!(gs > fs);
        assert!(segment_base_dirty > gs);
        assert!(fs_base > segment_base_dirty);
        assert!(fs_base > gs);
        assert!(fs_base > arithmetic_flags);
        assert!(gs_base > fs_base);
        assert!(exit < gpr);
        assert!(fault < gpr);
        assert!(xmm > mxcsr);
        assert_eq!(xmm & 0xF, 0);
        assert_eq!(ymm_hi & 0xF, 0);
        assert!(ymm_hi > xmm);
        assert_eq!(callret_stack_ptr, GuestContextLayout::CALLRET_STACK_PTR);
        assert_eq!(callret_stack_base, GuestContextLayout::CALLRET_STACK_BASE);
        assert_eq!(callret_stack_end, GuestContextLayout::CALLRET_STACK_END);
        assert!(callret_stack_ptr > GuestContextLayout::RET_CACHE_MASK);
        assert!(callret_stack_base > callret_stack_ptr);
        assert!(callret_stack_end > callret_stack_base);
        assert_eq!(native_exit, GuestContextLayout::NATIVE_EXIT);
        assert!(native_exit > callret_stack_end);
        assert_eq!(jit_miss_link_site, GuestContextLayout::JIT_MISS_LINK_SITE);
        assert!(jit_miss_link_site > GuestContextLayout::JIT_MISS_RESOLVER_FN);
        assert_eq!(rng_state, GuestContextLayout::RNG_STATE);
        assert_eq!(rng_state, fault + size_of::<SynchronousFault>());
        assert_eq!(GuestContextLayout::GPR_STRIDE, 8);
        assert_eq!(GuestContextLayout::VECTOR_STRIDE, 16);
        assert_eq!(
            (&ctx.backend.callback_fast_rip as *const u64).cast::<u8>() as usize - base,
            GuestContextLayout::CALLBACK_FAST_RIP
        );
        assert_eq!(
            (&ctx.backend.callback_fast_host as *const u64).cast::<u8>() as usize - base,
            GuestContextLayout::CALLBACK_FAST_HOST
        );
        assert_eq!(
            GuestContextLayout::CALLBACK_FAST_HOST,
            GuestContextLayout::CALLBACK_FAST_RIP + 8
        );
        assert_eq!(GuestContextLayout::CALLBACK_FAST_RIP, 0x508);
        assert_eq!(GuestContextLayout::CALLBACK_FAST_HOST, 0x510);
    }

    #[test]
    fn clear_runtime_bindings_clears_callback_fast_path() {
        let mut ctx = GuestContext::default();
        ctx.backend.callback_fast_rip = 1;
        ctx.backend.callback_fast_host = 2;
        ctx.backend.jit_return_cache_entry = 3;
        ctx.clear_runtime_bindings();
        assert_eq!(ctx.backend.callback_fast_rip, 0);
        assert_eq!(ctx.backend.callback_fast_host, 0);
        assert_eq!(ctx.backend.jit_return_cache_entry, 0);
    }

    #[test]
    fn segment_selectors_default_to_linux_x64_user_state() {
        let ctx = GuestContext::default();
        assert_eq!(ctx.es, 0);
        assert_eq!(ctx.cs, 0x33);
        assert_eq!(ctx.ss, 0x2b);
        assert_eq!(ctx.ds, 0);
        assert_eq!(ctx.fs, 0);
        assert_eq!(ctx.gs, 0);
        assert_eq!(ctx.segment_base_dirty, 0);
    }

    #[test]
    fn rflags_roundtrip_preserves_system_flags() {
        let mut ctx = GuestContext::default();
        // CF=0, PF=1, AF=0, ZF=1, SF=0, TF=1, IF=1, OF=0
        let rflags = 0x0000_0000_0000_0346;
        ctx.set_rflags(rflags);
        assert_eq!(
            u64::from(ctx.arithmetic_flags),
            rflags & RFLAGS_ARITHMETIC_MASK
        );
        let rebuilt = ctx.reconstruct_rflags();
        // All arithmetic + system flags in bits [0:11] must match.
        assert_eq!(rebuilt & 0x0FFF, rflags & 0x0FFF);
    }

    #[test]
    fn rflags_system_default_has_if_set() {
        let ctx = GuestContext::default();
        assert_eq!(ctx.rflags_system, 0x200);
    }

    #[test]
    fn df_step_tracks_direction_flag() {
        let mut ctx = GuestContext::default();
        assert_eq!(ctx.df, 0);
        assert_eq!(ctx.df_step, DF_STEP_FORWARD);

        ctx.set_df(1);
        assert_eq!(ctx.df, 1);
        assert_eq!(ctx.df_step, DF_STEP_BACKWARD);

        ctx.set_rflags(1 << DF_BIT);
        assert_eq!(ctx.df, 1);
        assert_eq!(ctx.df_step, DF_STEP_BACKWARD);

        ctx.set_rflags(0);
        assert_eq!(ctx.df, 0);
        assert_eq!(ctx.df_step, DF_STEP_FORWARD);
    }

    #[test]
    fn set_rflags_clears_nonsystem_from_system_field() {
        let mut ctx = GuestContext::default();
        // Set all bits — only system mask bits should survive in rflags_system.
        ctx.set_rflags(0xFFFF_FFFF_FFFF_FFFF);
        assert_eq!(ctx.rflags_system, RFLAGS_SYSTEM_MASK);
    }

    #[test]
    fn rflags_roundtrip_all_system_bits() {
        let mut ctx = GuestContext::default();
        let rflags = RFLAGS_SYSTEM_MASK | RFLAGS_RESERVED;
        ctx.set_rflags(rflags);
        let rebuilt = ctx.reconstruct_rflags();
        assert_eq!(rebuilt & RFLAGS_SYSTEM_MASK, RFLAGS_SYSTEM_MASK);
    }

    #[test]
    fn register_offsets_match_context_layout() {
        assert_eq!(
            GuestContextLayout::gpr(Gpr::Rax),
            GuestContextLayout::GPR_BASE
        );
        assert_eq!(
            GuestContextLayout::gpr(Gpr::R15),
            GuestContextLayout::GPR_BASE + 15 * 8
        );
        assert_eq!(GuestContextLayout::xmm(0) % 16, 0);
        assert_eq!(GuestContextLayout::ymm_hi(0) % 16, 0);
        assert_eq!(
            GuestContextLayout::xmm(1) - GuestContextLayout::xmm(0),
            VECTOR_REG_SIZE
        );
        assert_eq!(
            GuestContextLayout::ymm_hi(1) - GuestContextLayout::ymm_hi(0),
            VECTOR_REG_SIZE
        );
    }
}

const _: () = assert!(
    GuestContextLayout::SIMD_CACHE_DESCRIPTOR % 8 == 0,
    "SIMD cache publication requires aligned 64-bit and halfword fields"
);

const _: () = assert!(
    GuestContextLayout::XMM_BASE % VECTOR_REG_SIZE == 0
        && GuestContextLayout::YMM_HI_BASE % VECTOR_REG_SIZE == 0,
    "AArch64 Q-register context loads/stores require 16-byte-aligned SIMD state offsets"
);
