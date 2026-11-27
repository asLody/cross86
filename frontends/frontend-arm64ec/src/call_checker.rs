use core::ffi::c_void;
use core::mem::size_of;
use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering};

use crate::ntdll;

const IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG: u16 = 10;
const CHPE_METADATA_POINTER_OFFSET: usize = 0xc8;
const STATUS_UNSUCCESSFUL: i32 = 0xc000_0001_u32 as i32;

#[repr(C)]
struct Arm64EcMetadata {
    version: u32,
    code_map: u32,
    code_map_count: u32,
    code_ranges_to_entry_points: u32,
    redirection_metadata: u32,
    dispatch_call_no_redirect: u32,
    dispatch_ret: u32,
    dispatch_call: u32,
    dispatch_icall: u32,
    dispatch_icall_cfg: u32,
    alternate_entry_point: u32,
    auxiliary_iat: u32,
    code_ranges_to_entry_points_count: u32,
    redirection_metadata_count: u32,
    get_x64_information: u32,
    set_x64_information: u32,
    extra_rfe_table: u32,
    extra_rfe_table_size: u32,
    dispatch_fptr: u32,
    auxiliary_iat_copy: u32,
    helpers: [u32; 9],
}

#[repr(C)]
#[derive(Copy, Clone)]
struct Redirection {
    source: u32,
    destination: u32,
}

#[unsafe(no_mangle)]
pub static NtDllBase: AtomicUsize = AtomicUsize::new(0);

#[unsafe(no_mangle)]
pub static NtDllRedirectionLUT: AtomicPtr<u32> = AtomicPtr::new(ptr::null_mut());

#[unsafe(no_mangle)]
pub static NtDllRedirectionLUTSize: AtomicU32 = AtomicU32::new(0);

pub fn install() -> Result<(), i32> {
    let ntdll = ntdll::module();
    if ntdll.is_null() || !ntdll::initialize(ntdll) {
        ntdll::debug_print("call_checker: ntdll::initialize failed");
        return Err(STATUS_UNSUCCESSFUL);
    }

    let Some(ntdll_metadata) = metadata(ntdll) else {
        ntdll::debug_print("call_checker: ntdll metadata unavailable");
        return Err(STATUS_UNSUCCESSFUL);
    };
    build_redirections(ntdll, ntdll_metadata)?;

    let module = ptr::addr_of!(__ImageBase).cast_mut().cast::<c_void>();
    let Some(module_metadata) = metadata(module) else {
        ntdll::debug_print("call_checker: module metadata unavailable");
        return Err(STATUS_UNSUCCESSFUL);
    };
    for rva in [
        module_metadata.dispatch_call,
        module_metadata.dispatch_icall,
        module_metadata.dispatch_icall_cfg,
    ] {
        patch_dispatch(module, rva)?;
    }
    Ok(())
}

pub fn native_ntdll_export(name: &[u8]) -> Option<usize> {
    let source = ntdll::export(name)?;
    let size = NtDllRedirectionLUTSize.load(Ordering::Acquire) as usize;
    let base = NtDllBase.load(Ordering::Relaxed);
    let offset = source.checked_sub(base)?;
    if offset >= size {
        return None;
    }
    let table = NtDllRedirectionLUT.load(Ordering::Relaxed);
    if table.is_null() {
        return None;
    }
    let destination = unsafe { table.add(offset).read() };
    Some(if destination == 0 {
        source
    } else {
        base + destination as usize
    })
}

fn build_redirections(module: *mut c_void, metadata: &Arm64EcMetadata) -> Result<(), i32> {
    let count = metadata.redirection_metadata_count as usize;
    if count == 0 || metadata.redirection_metadata == 0 {
        ntdll::debug_print("call_checker: empty redirection metadata");
        return Err(STATUS_UNSUCCESSFUL);
    }
    let module_base = module as usize;
    let Some((allocation_base, allocation_end)) = ntdll::allocation_range(module_base) else {
        ntdll::debug_print("call_checker: ntdll allocation_range failed");
        return Err(STATUS_UNSUCCESSFUL);
    };
    if allocation_base != module_base as u64 {
        ntdll::debug_print("call_checker: ntdll allocation_base mismatch");
        return Err(STATUS_UNSUCCESSFUL);
    }
    let Some(entries_bytes) = count.checked_mul(size_of::<Redirection>()) else {
        return Err(STATUS_UNSUCCESSFUL);
    };
    let Some(entries_address) = module_base.checked_add(metadata.redirection_metadata as usize)
    else {
        return Err(STATUS_UNSUCCESSFUL);
    };
    let Some(entries_end) = entries_address.checked_add(entries_bytes) else {
        return Err(STATUS_UNSUCCESSFUL);
    };
    if entries_end as u64 > allocation_end {
        ntdll::debug_print("call_checker: redirection table exceeds allocation_end");
        return Err(STATUS_UNSUCCESSFUL);
    }
    let entries =
        unsafe { core::slice::from_raw_parts(entries_address as *const Redirection, count) };
    let Some(size) = entries
        .iter()
        .map(|entry| entry.source)
        .max()
        .and_then(|source| source.checked_add(1))
    else {
        return Err(STATUS_UNSUCCESSFUL);
    };
    let Some(bytes) = (size as usize).checked_mul(size_of::<u32>()) else {
        return Err(STATUS_UNSUCCESSFUL);
    };
    let table = ntdll::allocate(bytes, ntdll::PAGE_READWRITE)?.cast::<u32>();
    for entry in entries {
        unsafe {
            table.add(entry.source as usize).write(entry.destination);
        }
    }
    NtDllBase.store(module as usize, Ordering::Relaxed);
    NtDllRedirectionLUT.store(table, Ordering::Relaxed);
    NtDllRedirectionLUTSize.store(size, Ordering::Release);
    Ok(())
}

fn patch_dispatch(module: *mut c_void, rva: u32) -> Result<(), i32> {
    if rva == 0 {
        return Ok(());
    }
    let slot = (module as usize + rva as usize) as *mut usize;
    let old = ntdll::protect(slot.cast(), size_of::<usize>(), ntdll::PAGE_READWRITE)?;
    unsafe {
        slot.write(CheckCall as *const () as usize);
    }
    ntdll::protect(slot.cast(), size_of::<usize>(), old)?;
    Ok(())
}

fn metadata(module: *mut c_void) -> Option<&'static Arm64EcMetadata> {
    let mut size = 0_u32;
    let load_config = unsafe {
        RtlImageDirectoryEntryToData(module, 1, IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG, &mut size)
    };
    if load_config.is_null() || (size as usize) < CHPE_METADATA_POINTER_OFFSET + size_of::<usize>()
    {
        return None;
    }
    let metadata = unsafe {
        load_config
            .cast::<u8>()
            .add(CHPE_METADATA_POINTER_OFFSET)
            .cast::<*const Arm64EcMetadata>()
            .read_unaligned()
    };
    unsafe { metadata.as_ref() }
}

unsafe extern "C" {
    static __ImageBase: u8;
    fn CheckCall();
}

unsafe extern "system" {
    fn RtlImageDirectoryEntryToData(
        module: *mut c_void,
        mapped_as_image: u8,
        directory: u16,
        size: *mut u32,
    ) -> *mut c_void;
}
