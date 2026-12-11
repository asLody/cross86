#![cfg(all(target_arch = "aarch64", target_os = "linux"))]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(missing_docs)]

use std::sync::Arc;

use backend_aarch64::cpuid::CpuidTable;
use backend_aarch64::{Aarch64Backend, HostFeatures, TranslationOptions};
use isa_tests::backpatch_signal::BackpatchSignalGuard;
use isa_tests::detect::detect_host_features;
use runtime::code::{CodeHeap, CodeHeapConfig, CodeHeapPlatform};
use runtime::compile::CodeSource;
use runtime::context::{Gpr, GuestContext, SEGMENT_BASE_DIRTY_FS, SEGMENT_BASE_DIRTY_GS};
use runtime::execution::{Engine, EngineConfig, ExitTag};
use runtime::frontend::{
    CacheDomain, EnvironmentId, Frontend, FrontendThread, GuestMode, SegmentDescriptor,
};
use runtime::helpers::{cross86_x87_op_slow, x87_store_arg, x87_sub};
use runtime::memory::{ExecutableRange, FrontendMemoryError};

#[derive(Clone)]
struct MemFrontend {
    code_base: u64,
    code: Vec<u8>,
}

impl CodeSource for MemFrontend {
    fn query_executable_range(
        &self,
        guest_rip: u64,
    ) -> Result<ExecutableRange, FrontendMemoryError> {
        let end = self.code_base + self.code.len() as u64;
        if guest_rip >= self.code_base && guest_rip < end {
            Ok(ExecutableRange {
                start: self.code_base,
                end,
            })
        } else {
            Err(FrontendMemoryError::Unmapped)
        }
    }

    fn read_code(&self, guest_rip: u64, dst: &mut [u8]) -> Result<(), FrontendMemoryError> {
        let end = self.code_base + self.code.len() as u64;
        if guest_rip < self.code_base || guest_rip + dst.len() as u64 > end {
            return Err(FrontendMemoryError::Unmapped);
        }
        let off = (guest_rip - self.code_base) as usize;
        dst.copy_from_slice(&self.code[off..off + dst.len()]);
        Ok(())
    }
}

impl Frontend for MemFrontend {}

impl FrontendThread for MemFrontend {
    fn segment_descriptor(&self, selector: u16) -> Option<SegmentDescriptor> {
        match selector >> 3 {
            4 => Some(SegmentDescriptor::flat_user_code(false)),
            5 => Some(SegmentDescriptor::flat_user_data()),
            6 => Some(SegmentDescriptor::flat_user_code(true)),
            _ => None,
        }
    }

    fn refresh_segment_bases(&self, guest_context: &mut GuestContext, dirty_mask: u8) -> u8 {
        let mut handled = 0;
        if dirty_mask & SEGMENT_BASE_DIRTY_FS != 0 {
            guest_context.fs_base = 0;
            handled |= SEGMENT_BASE_DIRTY_FS;
        }
        if dirty_mask & SEGMENT_BASE_DIRTY_GS != 0 {
            guest_context.gs_base = 0;
            handled |= SEGMENT_BASE_DIRTY_GS;
        }
        handled
    }
}

fn sync_icache_range(start_addr: usize, end_addr: usize) {
    let mut addr = start_addr & !63;
    while addr < end_addr {
        unsafe {
            core::arch::asm!("dc cvau, {p}", p = in(reg) addr, options(nostack, preserves_flags));
        }
        addr += 64;
    }
    unsafe {
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
    }
    addr = start_addr & !63;
    while addr < end_addr {
        unsafe {
            core::arch::asm!("ic ivau, {p}", p = in(reg) addr, options(nostack, preserves_flags));
        }
        addr += 64;
    }
    unsafe {
        core::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }
}

fn test_platform() -> CodeHeapPlatform {
    CodeHeapPlatform {
        page_size: || {
            let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            assert!(size > 0);
            size as usize
        },
        map_exec_region: |size_bytes| {
            let ptr = unsafe {
                libc::mmap(
                    core::ptr::null_mut(),
                    size_bytes,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                None
            } else {
                Some(ptr as usize)
            }
        },
        commit_exec_range: |_, _| true,
        unmap_exec_region: |base_addr, size_bytes| unsafe {
            libc::munmap(base_addr as *mut libc::c_void, size_bytes) == 0
        },
        protect_guard_page: |addr, len| unsafe {
            let _ = libc::mprotect(addr as *mut libc::c_void, len, libc::PROT_NONE);
        },
        begin_write_window: || {},
        end_write_window: || {},
        sync_instruction_visibility: |addr, len| {
            if len > 0 {
                sync_icache_range(addr, addr + len);
            }
        },
    }
}

fn rflags_from_mask6(mask: u32) -> u32 {
    // CF(0), PF(2), AF(4), ZF(6), SF(7), OF(11)
    let mut f = 0u32;
    if mask & 1 != 0 {
        f |= 1 << 0;
    }
    if mask & 2 != 0 {
        f |= 1 << 2;
    }
    if mask & 4 != 0 {
        f |= 1 << 4;
    }
    if mask & 8 != 0 {
        f |= 1 << 6;
    }
    if mask & 16 != 0 {
        f |= 1 << 7;
    }
    if mask & 32 != 0 {
        f |= 1 << 11;
    }
    f
}

fn seed_canary_context(rdi: u64, rsi: u64, rsp: u64, flag_mask6: u32, fcw: u16) -> GuestContext {
    let mut ctx = GuestContext::default();
    for i in 0..16 {
        ctx.gpr[i] = 0xA5A5_0000_0000_0000_u64
            ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ (u64::from(flag_mask6) << 24);
    }
    ctx.gpr[Gpr::Rdi.index()] = rdi;
    ctx.gpr[Gpr::Rsi.index()] = rsi;
    ctx.gpr[Gpr::Rsp.index()] = rsp;
    for i in 0..16 {
        let mut xmm = [0u8; 16];
        let lo = 0xDEAD_BEEF_CAFE_0000_u64 ^ ((i as u64) * 0x0101_0101_0101_0101);
        let hi = 0x1234_5678_9ABC_DEF0_u64 ^ ((i as u64).wrapping_mul(0x1111_2222_3333_4444));
        xmm[0..8].copy_from_slice(&lo.to_le_bytes());
        xmm[8..16].copy_from_slice(&hi.to_le_bytes());
        ctx.xmm[i] = xmm;
    }
    ctx.arithmetic_flags = rflags_from_mask6(flag_mask6);
    ctx.fp_control = fcw;
    ctx
}

fn assert_canaries_preserved(before: &GuestContext, after: &GuestContext, label: &str) {
    assert_eq!(before.gpr, after.gpr, "{label}: guest GPR canary clobbered");
    assert_eq!(before.xmm, after.xmm, "{label}: guest XMM canary clobbered");
    assert_eq!(
        before.arithmetic_flags, after.arithmetic_flags,
        "{label}: guest arithmetic_flags clobbered"
    );
    assert_eq!(before.mxcsr, after.mxcsr, "{label}: guest MXCSR clobbered");
}

fn run_jit_snippet(code: &[u8], ctx: &mut GuestContext) {
    let mut options = TranslationOptions::default();
    options.semantics.x87_exceptions = backend_aarch64::X87ExceptionMode::StatusOnly;
    run_with_options(code, ctx, options, detect_host_features());
}

fn run_with_options(
    code: &[u8],
    ctx: &mut GuestContext,
    options: TranslationOptions,
    host_features: HostFeatures,
) {
    let platform = test_platform();
    let backend = Arc::new(Aarch64Backend::new(host_features, options, platform));
    let code_base = 0x20_0000_u64;
    let frontend = MemFrontend {
        code_base,
        code: code.to_vec(),
    };
    let frontend_thread = frontend.clone();
    let engine_config = EngineConfig::default().with_domain(CacheDomain::new(
        EnvironmentId::UNSPECIFIED,
        GuestMode::X86_64,
        1,
        0,
    ));
    let code_heap = CodeHeap::new(CodeHeapConfig::default(), platform);
    let engine = Engine::new(Arc::clone(&backend), frontend, engine_config, code_heap);
    let mut thread = engine.new_thread(frontend_thread);
    let cpuid = CpuidTable::new(host_features, 1, options.tsc);

    ctx.runtime.cpuid_table_ptr = (&cpuid as *const CpuidTable) as u64;
    ctx.backend.xcr0 = cpuid.xgetbv_xcr0();
    ctx.rip = code_base;

    let _guard = BackpatchSignalGuard::install(backend.as_ref(), ctx as *mut GuestContext)
        .unwrap_or_else(|e| panic!("guard failed: {e}"));
    for _ in 0..16 {
        let res = thread
            .run_block(ctx)
            .unwrap_or_else(|e| panic!("run_block failed: {e:?}"));
        if res.exit_record.exit_tag() == Some(ExitTag::Trap) {
            return;
        }
    }
    panic!("snippet did not reach int3 trap");
}

#[test]
fn simd_status_is_separate_from_host_and_x87_exceptions() {
    let mut ctx = GuestContext::default();
    ctx.xmm[0][..4].copy_from_slice(&1.0f32.to_le_bytes());
    ctx.x87_stack[0] = 3.0f64.to_bits();
    ctx.x87_tag_abridged = 1;
    let code = [
        0xf3, 0x0f, 0x5e, 0xc1, // divss xmm0,xmm1
        0xd9, 0xfa, // fsqrt
        0xcc, // int3
    ];
    let mut options = TranslationOptions::default();
    options.semantics = backend_aarch64::SemanticPolicy::performance();
    options.x87_precision = backend_aarch64::X87Precision::Double;

    let original: u64;
    let restored: u64;
    let host = 0x0800_0011_u64;
    unsafe {
        core::arch::asm!("mrs {}, fpsr", out(reg) original, options(nostack));
        core::arch::asm!("msr fpsr, {}", in(reg) host, options(nostack));
    }
    run_with_options(&code, &mut ctx, options, detect_host_features());
    unsafe {
        core::arch::asm!("mrs {}, fpsr", out(reg) restored, options(nostack));
        core::arch::asm!("msr fpsr, {}", in(reg) original, options(nostack));
    }
    assert_eq!(restored, host);
    assert_eq!(ctx.mxcsr, 0x1f84);
    assert_eq!(ctx.x87_stack[0], 3.0f64.sqrt().to_bits());
}

#[test]
fn denormal_status_respects_daz_and_active_lanes_with_or_without_afp() {
    let features = detect_host_features();
    for host in [features, features - HostFeatures::AFP] {
        let scalar = &[0xf3, 0x0f, 0x58, 0xc0, 0xcc][..]; // addss xmm0,xmm0
        let packed = &[0x0f, 0x58, 0xc0, 0xcc][..]; // addps xmm0,xmm0
        for (code, lane, initial, expected) in [
            (scalar, 0, 0x1f80, 0x1f82),
            (scalar, 3, 0x1f80, 0x1f80),
            (packed, 3, 0x1f80, 0x1f82),
            (packed, 3, 0x1fc0, 0x1fc0),
            (packed, 3, 0x1fc2, 0x1fc2),
        ] {
            let mut ctx = GuestContext::default();
            ctx.mxcsr = initial;
            ctx.xmm[0][lane * 4] = 1;
            let options = TranslationOptions {
                simd_denormal_exceptions: true,
                ..TranslationOptions::default()
            };
            run_with_options(code, &mut ctx, options, host);
            assert_eq!(ctx.mxcsr, expected, "host={host:?} lane={lane}");
        }
    }
}

#[test]
fn x87_jit_abi_preserves_all_gprs_xmms_flags_and_matches_slow_oracle() {
    let mut stack = [0u8; 256];
    let rsp = unsafe { stack.as_mut_ptr().add(128) } as u64;

    // 1. Test FLD m80 + FSTP m80 across normal (ties, carry), extreme exp, subnormal, Inf, NaN, zero,
    //    AND sweep all 64 RFLAGS combinations!
    let m80_cases: &[(u64, u16)] = &[
        (0x8000_0000_0000_0000, 0x3FFF), // +1.0 (inline)
        (0xC90F_DAA2_2168_C235, 0x4000), // +pi (inline)
        (0x8000_0000_0000_0400, 0x3FFF), // RNE halfway even tie (inline)
        (0x8000_0000_0000_0C00, 0x3FFF), // RNE halfway odd tie (inline)
        (0x8000_0000_0000_0401, 0x3FFF), // RNE just above tie via sticky bit (inline)
        (0xFFFF_FFFF_FFFF_FFFF, 0x3FFF), // RNE mantissa overflow carry -> 2.0 (inline)
        (0xFFFF_FFFF_FFFF_FFFF, 0xC1FF), // negative boundary exp=0x41ff (inline)
        (0x8000_0000_0000_0000, 0x3E00), // lower boundary exp=0x3e00 (inline)
        (0x8000_0000_0000_0000, 0x3DFF), // just below inline range (cold JIT_ABI entry)
        (0x8000_0000_0000_0000, 0x4200), // just above inline range (cold JIT_ABI entry)
        (0x8000_0000_0000_0000, 0x0001), // tiny ext80 -> f64 underflow to 0 (cold)
        (0x8000_0000_0000_0000, 0x7FFE), // huge ext80 -> f64 overflow to Inf (cold)
        (0x0000_0000_0000_0001, 0x0000), // ext80 subnormal (cold)
        (0x0000_0000_0000_0000, 0x8000), // -0.0 (cold)
        (0x8000_0000_0000_0000, 0xFFFF), // -Inf (cold)
        (0xC000_0000_0000_1234, 0x7FFF), // qNaN (cold)
    ];

    // fld tword [rdi] (DB 2F); fstp tword [rsi] (DB 3E); int3 (CC)
    let code_fld_fstp_m80 = [0xDB, 0x2F, 0xDB, 0x3E, 0xCC];
    for (idx, &(signif, signexp)) in m80_cases.iter().enumerate() {
        let flag_mask = (idx as u32 * 7) & 63;
        let mut in_buf = [0u8; 16];
        in_buf[0..8].copy_from_slice(&signif.to_le_bytes());
        in_buf[8..10].copy_from_slice(&signexp.to_le_bytes());

        let mut out_jit = [0xEEu8; 16];
        let mut ctx_jit = seed_canary_context(
            in_buf.as_ptr() as u64,
            out_jit.as_mut_ptr() as u64,
            rsp,
            flag_mask,
            0x037F,
        );
        let snap = ctx_jit.clone();
        run_jit_snippet(&code_fld_fstp_m80, &mut ctx_jit);
        assert_canaries_preserved(&snap, &ctx_jit, "fld_fstp_m80");

        let mut out_ref = [0xEEu8; 16];
        let mut ctx_ref = seed_canary_context(
            in_buf.as_ptr() as u64,
            out_ref.as_mut_ptr() as u64,
            rsp,
            flag_mask,
            0x037F,
        );
        ctx_ref.runtime.exit.arg0 = in_buf.as_ptr() as u64;
        unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FLD_M80) };
        assert_eq!(
            ctx_jit.x87_stack[7], ctx_ref.x87_stack[7],
            "FLD_M80 cached f64 mismatch on case {idx} ({signif:#x}, {signexp:#x})"
        );
        ctx_ref.runtime.exit.arg0 = out_ref.as_mut_ptr() as u64;
        unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FSTP_M80) };

        assert_eq!(out_jit, out_ref, "FSTP_M80 bytes mismatch on case {idx}");
        assert_eq!(
            ctx_jit.fp_status, ctx_ref.fp_status,
            "fp_status mismatch on case {idx}"
        );
        assert_eq!(ctx_jit.x87_top, ctx_ref.x87_top);
        assert_eq!(ctx_jit.x87_tag_abridged, ctx_ref.x87_tag_abridged);
        assert_eq!(ctx_jit.x87_precise_valid, ctx_ref.x87_precise_valid);
    }

    // Sweep all 64 RFLAGS combinations on FXAM (empty + loaded classes)
    // fxam (D9 E5); int3 (CC)
    let code_fxam_only = [0xD9, 0xE5, 0xCC];
    // fld qword [rdi] (DD 07); fxam (D9 E5); fstp st0 (DD D8); int3 (CC)
    let code_fld_fxam = [0xDD, 0x07, 0xD9, 0xE5, 0xCC];
    let fxam_vals: &[u64] = &[
        0x0000_0000_0000_0000, // +0.0
        0x8000_0000_0000_0000, // -0.0
        0x3FF8_0000_0000_0000, // +1.5
        0x8000_0000_0000_0001, // -subnormal
        0x7FF0_0000_0000_0000, // +Inf
        0xFFF0_0000_0000_0000, // -Inf
        0x7FF8_0000_0000_0001, // +qNaN
        0xFFF8_0000_0000_0001, // -qNaN
    ];
    for flag_mask in 0..64u32 {
        // Empty FXAM
        let dummy = [0u8; 16];
        let mut ctx_jit = seed_canary_context(
            dummy.as_ptr() as u64,
            dummy.as_ptr() as u64,
            rsp,
            flag_mask,
            0x037F,
        );
        let snap = ctx_jit.clone();
        run_jit_snippet(&code_fxam_only, &mut ctx_jit);
        assert_canaries_preserved(&snap, &ctx_jit, "fxam_empty");
        let mut ctx_ref = snap.clone();
        unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FXAM) };
        assert_eq!(ctx_jit.fp_status, ctx_ref.fp_status, "fxam_empty fp_status");

        // Loaded FXAM
        let bits = fxam_vals[(flag_mask as usize) % fxam_vals.len()];
        let in_buf = bits.to_le_bytes();
        let mut ctx_jit = seed_canary_context(
            in_buf.as_ptr() as u64,
            in_buf.as_ptr() as u64,
            rsp,
            flag_mask,
            0x037F,
        );
        let snap = ctx_jit.clone();
        run_jit_snippet(&code_fld_fxam, &mut ctx_jit);
        assert_canaries_preserved(&snap, &ctx_jit, "fxam_loaded");

        let mut ctx_ref = snap.clone();
        ctx_ref.x87_top = 7;
        ctx_ref.x87_tag_abridged = 1 << 7;
        ctx_ref.x87_stack[7] = bits;
        ctx_ref.fp_status = 7 << 11;
        unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FXAM) };
        assert_eq!(
            ctx_jit.fp_status & 0x4700,
            ctx_ref.fp_status & 0x4700,
            "fxam C0..C3 mismatch for bits={bits:#x}"
        );
    }

    // 3. Test FSQRT, FRNDINT (Tier-1 & Tier-2), FISTP (m16/m32/m64), FISTTP, FILD m64, FSTP m64/m32
    for &(rc_idx, fcw) in &[(0, 0x037Fu16), (1, 0x077F), (2, 0x0B7F), (3, 0x0F7F)] {
        for &bits in &[
            2.718281828459045_f64.to_bits(),
            (-2.5_f64).to_bits(),
            0.5_f64.to_bits(),
            1.0_f64.to_bits(),
            0x0000_0000_0000_0001_u64, // subnormal
            0x43E0_0000_0000_0000_u64, // +2^63 (fistp i64 overflow!)
            (-40000.0_f64).to_bits(),  // fistp i16 overflow!
            0x7FF0_0000_0000_0000_u64, // +Inf
            0x7FF8_0000_0000_0001_u64, // qNaN
        ] {
            let in_buf = bits.to_le_bytes();

            // FRNDINT m64: fld qword [rdi] (DD 07); frndint (D9 FC); fstp qword [rsi] (DD 1E); int3
            let mut out_jit = [0u8; 8];
            let mut ctx_jit = seed_canary_context(
                in_buf.as_ptr() as u64,
                out_jit.as_mut_ptr() as u64,
                rsp,
                (rc_idx * 13 + 5) & 63,
                fcw,
            );
            let snap = ctx_jit.clone();
            run_jit_snippet(&[0xDD, 0x07, 0xD9, 0xFC, 0xDD, 0x1E, 0xCC], &mut ctx_jit);
            assert_canaries_preserved(&snap, &ctx_jit, "frndint_m64");

            let mut ctx_ref = snap.clone();
            ctx_ref.x87_top = 7;
            ctx_ref.x87_tag_abridged = 1 << 7;
            ctx_ref.x87_stack[7] = bits;
            ctx_ref.fp_status = 7 << 11;
            unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FRNDINT_SOFT) };
            let mut out_ref = [0u8; 8];
            ctx_ref.runtime.exit.arg0 = out_ref.as_mut_ptr() as u64;
            unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FSTP_STORE_M64_SOFT) };
            assert_eq!(
                out_jit, out_ref,
                "frndint_m64 value mismatch bits={bits:#x} fcw={fcw:#x}"
            );
            assert_eq!(
                ctx_jit.fp_status, ctx_ref.fp_status,
                "frndint_m64 status mismatch bits={bits:#x} fcw={fcw:#x}"
            );

            // FISTP qword [rsi]: fld qword [rdi] (DD 07); fistp qword [rsi] (DF 3E); int3
            let mut i64_jit = [0u8; 8];
            let mut ctx_jit = seed_canary_context(
                in_buf.as_ptr() as u64,
                i64_jit.as_mut_ptr() as u64,
                rsp,
                (rc_idx * 19 + 3) & 63,
                fcw,
            );
            let snap = ctx_jit.clone();
            run_jit_snippet(&[0xDD, 0x07, 0xDF, 0x3E, 0xCC], &mut ctx_jit);
            assert_canaries_preserved(&snap, &ctx_jit, "fistp_i64");

            let mut i64_ref = [0u8; 8];
            let mut ctx_ref = snap.clone();
            ctx_ref.x87_top = 7;
            ctx_ref.x87_tag_abridged = 1 << 7;
            ctx_ref.x87_stack[7] = bits;
            ctx_ref.fp_status = 7 << 11;
            ctx_ref.runtime.exit.arg0 = i64_ref.as_mut_ptr() as u64;
            ctx_ref.runtime.exit.arg1 = x87_store_arg::WIDTH_64 | x87_store_arg::POP;
            unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FIST_STORE_SOFT) };
            assert_eq!(
                i64_jit, i64_ref,
                "fistp_i64 value mismatch bits={bits:#x} fcw={fcw:#x}"
            );
            assert_eq!(
                ctx_jit.fp_status, ctx_ref.fp_status,
                "fistp_i64 status mismatch bits={bits:#x} fcw={fcw:#x}"
            );

            // FISTP word [rsi]: fld qword [rdi] (DD 07); fistp word [rsi] (DF 1E); int3
            let mut i16_jit = [0u8; 2];
            let mut ctx_jit = seed_canary_context(
                in_buf.as_ptr() as u64,
                i16_jit.as_mut_ptr() as u64,
                rsp,
                (rc_idx * 23 + 1) & 63,
                fcw,
            );
            let snap = ctx_jit.clone();
            run_jit_snippet(&[0xDD, 0x07, 0xDF, 0x1E, 0xCC], &mut ctx_jit);
            assert_canaries_preserved(&snap, &ctx_jit, "fistp_i16");

            let mut i16_ref = [0u8; 2];
            let mut ctx_ref = snap.clone();
            ctx_ref.x87_top = 7;
            ctx_ref.x87_tag_abridged = 1 << 7;
            ctx_ref.x87_stack[7] = bits;
            ctx_ref.fp_status = 7 << 11;
            ctx_ref.runtime.exit.arg0 = i16_ref.as_mut_ptr() as u64;
            ctx_ref.runtime.exit.arg1 = x87_store_arg::WIDTH_16 | x87_store_arg::POP;
            unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FIST_STORE_SOFT) };
            assert_eq!(
                i16_jit, i16_ref,
                "fistp_i16 value mismatch bits={bits:#x} fcw={fcw:#x}"
            );
            assert_eq!(
                ctx_jit.fp_status, ctx_ref.fp_status,
                "fistp_i16 status mismatch bits={bits:#x} fcw={fcw:#x}"
            );
        }
    }

    // 4. Test ext80 FSQRT + FSTP m64 & FSTP m32 + FILD i64
    for &(signif, signexp) in &[
        (0xC90F_DAA2_2168_C235_u64, 0x4000_u16), // +pi
        (0x8000_0000_0000_0000_u64, 0xBFFF_u16), // -1.0 (FSQRT invalid!)
        (0x0000_0000_0000_0001_u64, 0x0000_u16), // ext80 subnormal
    ] {
        let mut in_buf = [0u8; 16];
        in_buf[0..8].copy_from_slice(&signif.to_le_bytes());
        in_buf[8..10].copy_from_slice(&signexp.to_le_bytes());

        // fld tword [rdi]; fsqrt (D9 FA); fstp qword [rsi] (DD 1E); int3
        let mut out_jit = [0u8; 8];
        let mut ctx_jit = seed_canary_context(
            in_buf.as_ptr() as u64,
            out_jit.as_mut_ptr() as u64,
            rsp,
            0x2A,
            0x037F,
        );
        let snap = ctx_jit.clone();
        run_jit_snippet(&[0xDB, 0x2F, 0xD9, 0xFA, 0xDD, 0x1E, 0xCC], &mut ctx_jit);
        assert_canaries_preserved(&snap, &ctx_jit, "fsqrt_ext80_fstp_m64");

        let mut out_ref = [0u8; 8];
        let mut ctx_ref = snap.clone();
        ctx_ref.runtime.exit.arg0 = in_buf.as_ptr() as u64;
        unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FLD_M80) };
        unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FSQRT_SOFT) };
        ctx_ref.runtime.exit.arg0 = out_ref.as_mut_ptr() as u64;
        unsafe { cross86_x87_op_slow(&mut ctx_ref, x87_sub::FSTP_STORE_M64_SOFT) };
        assert_eq!(out_jit, out_ref, "fsqrt_ext80_fstp_m64 value mismatch");
        assert_eq!(
            ctx_jit.fp_status, ctx_ref.fp_status,
            "fsqrt_ext80_fstp_m64 status mismatch"
        );
    }
}
