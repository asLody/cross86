#![allow(missing_docs)]
#![cfg(all(target_arch = "aarch64", target_os = "linux"))]

use aarch64_asm::CodeWriter;
use aarch64_codegen::{
    CallClobbers, RegisterSet, emit_preserving_call_stub, emit_preserving_gpr_call_stub,
};
use core::arch::{asm, global_asm};
use core::ffi::c_void;

unsafe extern "C" {
    fn mmap(
        address: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut c_void;
    fn munmap(address: *mut c_void, length: usize) -> i32;
    fn __clear_cache(start: *mut c_void, end: *mut c_void);
    fn test_helper_preserve_fpcr();
    fn test_helper_change_fpcr();
}

global_asm!(
    ".global test_helper_preserve_fpcr",
    "test_helper_preserve_fpcr:",
    "msr fpsr, x1",
    "cmp x0, x0",
    "ret",
    ".global test_helper_change_fpcr",
    "test_helper_change_fpcr:",
    "msr fpcr, x0",
    "msr fpsr, x1",
    "cmp x0, x0",
    "ret",
);

#[test]
fn helper_calls_restore_float_control_status_and_integer_flags() {
    // Include the usual full helper frame and a frame without a second scratch GPR.
    for full_frame in [false, true] {
        let gprs = RegisterSet::from_bits(if full_frame { 0x7ffb_ffff } else { 0 })
            .unwrap_or_else(|| unreachable!());
        let vectors = RegisterSet::from_bits(if full_frame { u32::MAX } else { 0 })
            .unwrap_or_else(|| unreachable!());
        let mut words = [0_u32; 256];
        let count = {
            let mut writer = CodeWriter::new(&mut words);
            emit_preserving_call_stub(&mut writer, CallClobbers::new(gprs, vectors))
                .unwrap_or_else(|error| panic!("{error:?}"));
            writer.pos()
        };
        let code = unsafe { mmap(core::ptr::null_mut(), 4096, 7, 0x22, -1, 0) };
        assert_ne!(code as usize, usize::MAX);
        unsafe {
            core::ptr::copy_nonoverlapping(words.as_ptr(), code.cast::<u32>(), count);
            __clear_cache(code, code.cast::<u8>().add(count * 4).cast());
        }
        let (host_fpcr, host_fpsr): (u64, u64);
        unsafe {
            asm!("mrs {0}, fpcr", "mrs {1}, fpsr", out(reg) host_fpcr, out(reg) host_fpsr);
        }
        for rounding in 0_u64..4 {
            let fpcr = rounding << 22;
            for flags in 0_u64..16 {
                let nzcv = flags << 28;
                let fpsr = 0x91_u64;
                for changes in 0..4 {
                    let changes_fpcr = changes & 1 != 0;
                    let changes_fpsr = changes & 2 != 0;
                    let helper = if changes_fpcr {
                        test_helper_change_fpcr as *const ()
                    } else {
                        test_helper_preserve_fpcr as *const ()
                    };
                    let (actual_fpcr, actual_fpsr, actual_nzcv): (u64, u64, u64);
                    unsafe {
                        asm!(
                            "msr fpcr, x20",
                            "msr fpsr, x21",
                            "msr nzcv, x22",
                            "blr x23",
                            "mrs x24, fpcr",
                            "mrs x25, fpsr",
                            "mrs x26, nzcv",
                            "msr fpcr, x27",
                            "msr fpsr, x28",
                            in("x0") fpcr ^ (3 << 22),
                            in("x1") if changes_fpsr { 0x0e_u64 } else { fpsr },
                            in("x2") helper,
                            in("x20") fpcr,
                            in("x21") fpsr,
                            in("x22") nzcv,
                            in("x23") code,
                            in("x27") host_fpcr,
                            in("x28") host_fpsr,
                            lateout("x24") actual_fpcr,
                            lateout("x25") actual_fpsr,
                            lateout("x26") actual_nzcv,
                            clobber_abi("C"),
                        );
                    }
                    assert_eq!(
                        actual_fpcr, fpcr,
                        "full_frame={full_frame} changes={changes_fpcr}"
                    );
                    assert_eq!(
                        actual_fpsr, fpsr,
                        "full_frame={full_frame} changes={changes_fpcr} rounding={rounding} flags={flags}"
                    );
                    assert_eq!(actual_nzcv & 0xf000_0000, nzcv);
                }
            }
        }
        assert_eq!(unsafe { munmap(code, 4096) }, 0);
    }
}

unsafe extern "C" {
    fn test_gpr_helper_clobber_gprs_and_nzcv();
}

global_asm!(
    ".global test_gpr_helper_clobber_gprs_and_nzcv",
    "test_gpr_helper_clobber_gprs_and_nzcv:",
    "mov x3, #0x1234",
    "mov x9, #0x5678",
    "adds x0, x0, x1",
    "ret",
);

#[test]
fn gpr_helper_calls_preserve_gprs_and_integer_flags() {
    for full_frame in [false, true] {
        let gprs = RegisterSet::from_bits(if full_frame { 0x7ffb_ffff } else { 0 })
            .unwrap_or_else(|| unreachable!());
        let mut words = [0_u32; 128];
        let count = {
            let mut writer = CodeWriter::new(&mut words);
            emit_preserving_gpr_call_stub(&mut writer, gprs)
                .unwrap_or_else(|error| panic!("{error:?}"));
            writer.pos()
        };
        let code = unsafe { mmap(core::ptr::null_mut(), 4096, 7, 0x22, -1, 0) };
        assert_ne!(code as usize, usize::MAX);
        unsafe {
            core::ptr::copy_nonoverlapping(words.as_ptr(), code.cast::<u32>(), count);
            __clear_cache(code, code.cast::<u8>().add(count * 4).cast());
        }
        for flags in 0_u64..16 {
            let nzcv = flags << 28;
            let (out_x3, out_x9, actual_nzcv): (u64, u64, u64);
            unsafe {
                asm!(
                    "mov x3, #0xdead",
                    "mov x9, #0xbeef",
                    "msr nzcv, x22",
                    "blr x23",
                    "mrs x26, nzcv",
                    in("x0") u64::MAX,
                    in("x1") 1_u64,
                    in("x2") test_gpr_helper_clobber_gprs_and_nzcv as *const (),
                    in("x22") nzcv,
                    in("x23") code,
                    lateout("x3") out_x3,
                    lateout("x9") out_x9,
                    lateout("x26") actual_nzcv,
                    clobber_abi("C"),
                );
            }
            if full_frame {
                assert_eq!(out_x3, 0xdead);
                assert_eq!(out_x9, 0xbeef);
            }
            assert_eq!(actual_nzcv & 0xf000_0000, nzcv);
        }
        assert_eq!(unsafe { munmap(code, 4096) }, 0);
    }
}
