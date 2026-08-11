use core::ffi::c_void;

pub type Handle = *mut c_void;
pub type NtStatus = i32;

pub const STATUS_SUCCESS: NtStatus = 0;
pub const STATUS_UNSUCCESSFUL: NtStatus = 0xC000_0001_u32 as i32;
pub const STATUS_NOT_SUPPORTED: NtStatus = 0xC000_00BB_u32 as i32;

pub const WOW64_CONTEXT_CONTROL: u32 = 0x0001_0001;
pub const WOW64_CONTEXT_INTEGER: u32 = 0x0001_0002;
pub const WOW64_CONTEXT_SEGMENTS: u32 = 0x0001_0004;
pub const WOW64_CONTEXT_FLOATING_POINT: u32 = 0x0001_0008;
pub const WOW64_CONTEXT_DEBUG_REGISTERS: u32 = 0x0001_0010;
pub const WOW64_CONTEXT_EXTENDED_REGISTERS: u32 = 0x0001_0020;
pub const WOW64_CONTEXT_FULL: u32 =
    WOW64_CONTEXT_CONTROL | WOW64_CONTEXT_INTEGER | WOW64_CONTEXT_SEGMENTS;
pub const WOW64_CONTEXT_ALL: u32 = WOW64_CONTEXT_FULL
    | WOW64_CONTEXT_FLOATING_POINT
    | WOW64_CONTEXT_DEBUG_REGISTERS
    | WOW64_CONTEXT_EXTENDED_REGISTERS;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Wow64FloatingSaveArea {
    pub control_word: u32,
    pub status_word: u32,
    pub tag_word: u32,
    pub error_offset: u32,
    pub error_selector: u32,
    pub data_offset: u32,
    pub data_selector: u32,
    pub register_area: [u8; 80],
    pub cr0_npx_state: u32,
}

#[repr(C, packed(4))]
#[derive(Copy, Clone)]
pub struct Wow64Context {
    pub context_flags: u32,
    pub dr0: u32,
    pub dr1: u32,
    pub dr2: u32,
    pub dr3: u32,
    pub dr6: u32,
    pub dr7: u32,
    pub float_save: Wow64FloatingSaveArea,
    pub seg_gs: u32,
    pub seg_fs: u32,
    pub seg_es: u32,
    pub seg_ds: u32,
    pub edi: u32,
    pub esi: u32,
    pub ebx: u32,
    pub edx: u32,
    pub ecx: u32,
    pub eax: u32,
    pub ebp: u32,
    pub eip: u32,
    pub seg_cs: u32,
    pub eflags: u32,
    pub esp: u32,
    pub seg_ss: u32,
    pub extended_registers: [u8; 512],
}

impl Default for Wow64Context {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

const _: () = {
    use core::mem::{offset_of, size_of};

    assert!(size_of::<Wow64FloatingSaveArea>() == 112);
    assert!(offset_of!(Wow64Context, extended_registers) == 204);
    assert!(size_of::<Wow64Context>() == 716);
};

#[repr(C)]
#[derive(Copy, Clone)]
pub struct MemoryBasicInformation {
    pub base_address: *mut c_void,
    pub allocation_base: *mut c_void,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub _padding0: u16,
    pub region_size: usize,
    pub state: u32,
    pub protect: u32,
    pub memory_type: u32,
    pub _padding1: u32,
}

#[repr(C)]
pub struct SystemCpuInformation {
    pub processor_architecture: u16,
    pub processor_level: u16,
    pub processor_revision: u16,
    pub maximum_processors: u16,
    pub processor_feature_bits: u32,
}

#[repr(C)]
pub struct ExceptionPointers {
    pub exception_record: *mut ExceptionRecord,
    pub context_record: *mut NativeContext,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct ExceptionRecord {
    pub exception_code: u32,
    pub exception_flags: u32,
    pub exception_record: *mut ExceptionRecord,
    pub exception_address: *mut c_void,
    pub number_parameters: u32,
    pub exception_information: [usize; 15],
}

#[repr(C, align(16))]
pub struct NativeContext {
    pub context_flags: u32,
    pub cpsr: u32,
    pub x: [u64; 31],
    pub sp: u64,
    pub pc: u64,
    pub v: [[u8; 16]; 32],
    pub fpcr: u32,
    pub fpsr: u32,
    pub debug: [u8; 0x78],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct UnixCallFrame {
    pub handle: u64,
    pub id: u32,
    pub args: u32,
}

const _: () = assert!(core::mem::size_of::<NativeContext>() == 0x390);
