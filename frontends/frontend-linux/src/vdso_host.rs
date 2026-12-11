use core::ffi::c_void;
use core::hint::spin_loop;
use core::mem::{size_of, transmute_copy};
use core::ptr;
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use runtime::context::{Gpr, GuestContext};

use crate::abi::{self, GuestTimespec, GuestTimeval, GuestTimezone, HostTimespec, HostTimeval};
use crate::hostcalls;

const AT_SYSINFO_EHDR: usize = 33;
const SHT_STRTAB: u32 = 3;
const SHT_DYNSYM: u32 = 11;

const VDSO_TIME: u64 = 1;
const VDSO_GETTIMEOFDAY: u64 = 2;
const VDSO_CLOCK_GETTIME: u64 = 3;
const VDSO_CLOCK_GETRES: u64 = 4;
const VDSO_GETCPU: u64 = 5;
const VDSO_GETRANDOM: u64 = 6;

type TimeFn = unsafe extern "C" fn(*mut i64) -> i64;
type GtodFn = unsafe extern "C" fn(*mut HostTimeval, *mut GuestTimezone) -> i32;
type CgtFn = unsafe extern "C" fn(i32, *mut HostTimespec) -> i32;
type CpuFn = unsafe extern "C" fn(*mut u32, *mut u32, *mut c_void) -> i32;

static INIT: AtomicU8 = AtomicU8::new(0);
static TIME: AtomicUsize = AtomicUsize::new(0);
static GTOD: AtomicUsize = AtomicUsize::new(0);
static CGT: AtomicUsize = AtomicUsize::new(0);
static CGR: AtomicUsize = AtomicUsize::new(0);
static CPU: AtomicUsize = AtomicUsize::new(0);

#[repr(C)]
struct Ehdr {
    ident: [u8; 16],
    ty: u16,
    machine: u16,
    version: u32,
    entry: u64,
    phoff: u64,
    shoff: u64,
    flags: u32,
    ehsize: u16,
    phentsize: u16,
    phnum: u16,
    shentsize: u16,
    shnum: u16,
    shstrndx: u16,
}

#[repr(C)]
struct Shdr {
    name: u32,
    ty: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
    info: u32,
    addralign: u64,
    entsize: u64,
}

#[repr(C)]
struct Sym {
    name: u32,
    info: u8,
    other: u8,
    shndx: u16,
    value: u64,
    size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RandParams {
    size: u32,
    prot: u32,
    flags: u32,
    reserved: [u32; 13],
}

pub unsafe extern "C" fn linux_vdso(ctx: *mut GuestContext, id: u64) {
    let ctx = unsafe { &mut *ctx };
    let ret = match id {
        VDSO_TIME => vdso_time(ctx.gpr[Gpr::Rdi.index()]),
        VDSO_GETTIMEOFDAY => vdso_gtod(ctx.gpr[Gpr::Rdi.index()], ctx.gpr[Gpr::Rsi.index()]),
        VDSO_CLOCK_GETTIME => vdso_cgt(ctx.gpr[Gpr::Rdi.index()] as i32, ctx.gpr[Gpr::Rsi.index()]),
        VDSO_CLOCK_GETRES => vdso_cgr(ctx.gpr[Gpr::Rdi.index()] as i32, ctx.gpr[Gpr::Rsi.index()]),
        VDSO_GETCPU => vdso_cpu(ctx.gpr[Gpr::Rdi.index()], ctx.gpr[Gpr::Rsi.index()]),
        VDSO_GETRANDOM => vdso_rand(
            ctx.gpr[Gpr::Rdi.index()],
            ctx.gpr[Gpr::Rsi.index()],
            ctx.gpr[Gpr::Rdx.index()],
            ctx.gpr[Gpr::Rcx.index()],
            ctx.gpr[Gpr::R8.index()],
        ),
        _ => err(abi::ENOSYS),
    };
    ctx.gpr[Gpr::Rax.index()] = ret;
}

fn vdso_time(tloc: u64) -> u64 {
    let mut sec = 0_i64;
    let ret = if let Some(f) = sym::<TimeFn>(&TIME) {
        unsafe { f(&mut sec) }
    } else {
        match hostcalls::clock_gettime(0) {
            Ok(ts) => {
                sec = ts.tv_sec;
                sec
            }
            Err(errno) => return err(errno),
        }
    };
    if ret < 0 {
        return ret as u64;
    }
    write_val(tloc, sec).map_or_else(err, |_| ret as u64)
}

fn vdso_gtod(tv: u64, tz: u64) -> u64 {
    let mut out = HostTimeval::default();
    let ret = if let Some(f) = sym::<GtodFn>(&GTOD) {
        unsafe { f(&mut out, ptr::null_mut()) }
    } else {
        match hostcalls::clock_gettime(0) {
            Ok(ts) => {
                out = GuestTimeval::from_host_realtime(ts).to_host();
                0
            }
            Err(errno) => return err(errno),
        }
    };
    if ret < 0 {
        return ret as u64;
    }
    if let Err(errno) = write_val(tv, GuestTimeval::from_host(out)) {
        return err(errno);
    }
    write_val(tz, GuestTimezone::default()).map_or_else(err, |_| ret as u64)
}

fn vdso_cgt(clock: i32, tp: u64) -> u64 {
    if tp == 0 {
        return err(abi::EFAULT);
    }
    let mut out = HostTimespec::default();
    let ret = if let Some(f) = sym::<CgtFn>(&CGT) {
        unsafe { f(clock, &mut out) }
    } else {
        match hostcalls::clock_gettime(clock) {
            Ok(ts) => {
                out = ts;
                0
            }
            Err(errno) => return err(errno),
        }
    };
    if ret < 0 {
        return ret as u64;
    }
    write_val(tp, GuestTimespec::from_host(out)).map_or_else(err, |_| ret as u64)
}

fn vdso_cgr(clock: i32, tp: u64) -> u64 {
    let mut out = HostTimespec::default();
    let ret = if let Some(f) = sym::<CgtFn>(&CGR) {
        unsafe { f(clock, &mut out) }
    } else {
        match hostcalls::clock_getres(clock) {
            Ok(ts) => {
                out = ts;
                0
            }
            Err(errno) => return err(errno),
        }
    };
    if ret < 0 || tp == 0 {
        return ret as u64;
    }
    write_val(tp, GuestTimespec::from_host(out)).map_or_else(err, |_| ret as u64)
}

fn vdso_cpu(cpu_addr: u64, node_addr: u64) -> u64 {
    let mut cpu = 0_u32;
    let mut node = 0_u32;
    let ret = if let Some(f) = sym::<CpuFn>(&CPU) {
        unsafe { f(&mut cpu, &mut node, ptr::null_mut()) }
    } else {
        match hostcalls::getcpu() {
            Ok((c, n)) => {
                cpu = c;
                node = n;
                0
            }
            Err(errno) => return err(errno),
        }
    };
    if ret < 0 {
        return ret as u64;
    }
    if let Err(errno) = write_val(cpu_addr, cpu) {
        return err(errno);
    }
    write_val(node_addr, node).map_or_else(err, |_| ret as u64)
}

fn vdso_rand(buf: u64, len: u64, flags: u64, opaque: u64, opaque_len: u64) -> u64 {
    if buf == 0 && len == 0 && flags == 0 && opaque != 0 && opaque_len == u64::MAX {
        let params = RandParams {
            size: hostcalls::page_size() as u32,
            prot: abi::PROT_NONE as u32,
            flags: (abi::MAP_PRIVATE | abi::MAP_ANON | 0x4000) as u32,
            reserved: [0; 13],
        };
        return write_val(opaque, params).map_or_else(err, |_| 0);
    }
    if buf == 0 && len != 0 {
        return err(abi::EFAULT);
    }
    let Ok(len) = usize::try_from(len) else {
        return err(abi::EINVAL);
    };
    let Ok(flags) = u32::try_from(flags) else {
        return err(abi::EINVAL);
    };
    if len == 0 {
        return hostcalls::getrandom(&mut [], flags).map_or_else(err, |count| count as u64);
    }
    let slice = unsafe { core::slice::from_raw_parts_mut(buf as *mut u8, len) };
    hostcalls::getrandom(slice, flags).map_or_else(err, |count| count as u64)
}

fn sym<T>(slot: &AtomicUsize) -> Option<T> {
    init();
    let ptr = slot.load(Ordering::Acquire);
    (ptr != 0).then(|| unsafe { cast_fn(ptr) })
}

/// `clock_gettime` through the resolved host vDSO symbol, avoiding a kernel
/// entry/exit per call. `None` when the symbol is unresolved or the clock is
/// unsupported there; callers fall back to the raw syscall.
#[must_use]
pub(crate) fn host_vdso_clock_gettime(clock_id: i32) -> Option<HostTimespec> {
    let f = sym::<CgtFn>(&CGT)?;
    let mut out = HostTimespec::default();
    let ret = unsafe { f(clock_id, &mut out) };
    (ret == 0).then_some(out)
}

/// `getcpu` through the resolved host vDSO symbol; same fallback contract as
/// [`host_vdso_clock_gettime`].
#[must_use]
pub(crate) fn host_vdso_getcpu() -> Option<(u32, u32)> {
    let f = sym::<CpuFn>(&CPU)?;
    let mut cpu = 0_u32;
    let mut node = 0_u32;
    let ret = unsafe { f(&mut cpu, &mut node, ptr::null_mut()) };
    (ret == 0).then_some((cpu, node))
}

fn init() {
    match INIT.compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => {
            load();
            INIT.store(2, Ordering::Release);
        }
        Err(1) => {
            while INIT.load(Ordering::Acquire) == 1 {
                spin_loop();
            }
        }
        _ => {}
    }
}

fn load() {
    let Some(base) = hostcalls::auxv_value(AT_SYSINFO_EHDR) else {
        return;
    };
    let base = base as *const u8;
    set(&TIME, find(base, &[b"__kernel_time", b"__vdso_time"]));
    set(
        &GTOD,
        find(base, &[b"__kernel_gettimeofday", b"__vdso_gettimeofday"]),
    );
    set(
        &CGT,
        find(base, &[b"__kernel_clock_gettime", b"__vdso_clock_gettime"]),
    );
    set(
        &CGR,
        find(base, &[b"__kernel_clock_getres", b"__vdso_clock_getres"]),
    );
    set(&CPU, find(base, &[b"__kernel_getcpu", b"__vdso_getcpu"]));
}

fn set(slot: &AtomicUsize, ptr: usize) {
    slot.store(ptr, Ordering::Release);
}

fn find(base: *const u8, names: &[&[u8]]) -> usize {
    unsafe {
        let eh = &*(base.cast::<Ehdr>());
        if &eh.ident[..4] != b"\x7fELF" {
            return 0;
        }
        let sh = base.add(eh.shoff as usize).cast::<Shdr>();
        let mut dynsym = ptr::null::<Shdr>();
        let mut dynstr = ptr::null::<Shdr>();
        for i in 0..eh.shnum as usize {
            let hdr = &*sh.add(i);
            if hdr.ty == SHT_DYNSYM {
                dynsym = hdr;
            } else if hdr.ty == SHT_STRTAB && hdr.addr != 0 {
                dynstr = hdr;
            }
        }
        if dynsym.is_null() || dynstr.is_null() {
            return 0;
        }
        let syms = base.add((*dynsym).offset as usize).cast::<Sym>();
        let strs = base.add((*dynstr).offset as usize);
        let count = ((*dynsym).size / (*dynsym).entsize) as usize;
        for i in 0..count {
            let sym = &*syms.add(i);
            if sym.info == 0 {
                continue;
            }
            let name = strs.add(sym.name as usize);
            if names.iter().any(|expected| cstr_eq(name, expected)) {
                return base.add(sym.value as usize) as usize;
            }
        }
    }
    0
}

unsafe fn cast_fn<T>(ptr: usize) -> T {
    debug_assert_eq!(size_of::<T>(), size_of::<usize>());
    unsafe { transmute_copy::<usize, T>(&ptr) }
}

unsafe fn cstr_eq(ptr: *const u8, expected: &[u8]) -> bool {
    for (idx, byte) in expected.iter().copied().enumerate() {
        if unsafe { *ptr.add(idx) } != byte {
            return false;
        }
    }
    (unsafe { *ptr.add(expected.len()) }) == 0
}

fn write_val<T: Copy>(addr: u64, value: T) -> Result<(), i32> {
    if addr == 0 {
        return Ok(());
    }
    unsafe {
        ptr::copy_nonoverlapping(
            (&value as *const T).cast::<u8>(),
            addr as *mut u8,
            size_of::<T>(),
        );
    }
    Ok(())
}

fn err(errno: i32) -> u64 {
    (-(errno as i64)) as u64
}
