//! Test state types and binary serialization for crosscheck protocol.

use std::io::{self, Read, Write};

use runtime::frontend::GuestMode;

use runtime::context::{VECTOR_REG_COUNT, VECTOR_REG_SIZE};

/// Number of x86-64 general-purpose registers (RAX..R15).
pub const GPR_COUNT: usize = 16;
/// Maximum encoded program length in bytes.
pub const MAX_CODE_LEN: usize = 1024;
/// Guest page size used by ordinary single-page crosscheck memory layouts.
pub const MEM_PAGE_SIZE: usize = 4096;
/// Largest host page size we currently support in crosscheck fault layouts.
pub const MAX_HOST_PAGE_SIZE: usize = 65536;
/// Maximum mapped memory bytes carried in the crosscheck protocol.
pub const MAX_MEM_BYTES: usize = MAX_HOST_PAGE_SIZE * 2;
/// Number of stack bytes crosscheck observes near the top of the guest stack.
pub const STACK_WINDOW_SIZE: usize = 4096;
/// Number of logical/physical x87 stack slots carried in the protocol.
pub const X87_STACK_SLOTS: usize = 8;

/// Interpretation of the eight aliased x87/MMX register slots.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub enum FpRegisterFormat {
    /// Slots contain guest-visible x87 values encoded as f64 bit patterns.
    #[default]
    X87 = 0,
    /// Slots contain the raw 64-bit MM0..MM7 register payloads.
    Mmx = 1,
}

impl FpRegisterFormat {
    #[must_use]
    pub const fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::Mmx,
            _ => Self::X87,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum MemoryLayout {
    None = 0,
    ReadWrite = 1,
    ReadWriteThenReadOnly = 2,
}

impl MemoryLayout {
    #[must_use]
    pub const fn from_u8(value: u8) -> Self {
        match value {
            1 => Self::ReadWrite,
            2 => Self::ReadWriteThenReadOnly,
            _ => Self::None,
        }
    }

    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// A test request sent to the reference harness.
#[derive(Clone, Debug)]
pub struct TestRequest {
    /// Guest execution mode for this request.
    pub guest_mode: GuestMode,
    /// Initial GPR values: RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8..R15.
    pub gpr: [u64; GPR_COUNT],
    /// Initial RFLAGS value.
    pub rflags: u64,
    /// Initial x87 FPU status word.
    pub fp_status: u16,
    /// Initial x87 FPU control word.
    pub fp_control: u16,
    /// Initial MXCSR value.
    pub mxcsr: u32,
    /// Initial FS segment base.
    pub fs_base: u64,
    /// Initial GS segment base.
    pub gs_base: u64,
    /// Initial x87 stack slots (physical slot layout, guest-visible values as f64 bit patterns).
    pub x87_stack: [u64; X87_STACK_SLOTS],
    /// Initial x87 TOP pointer.
    pub x87_top: u8,
    /// Initial abridged x87 tag word (bit i => physical slot i non-empty).
    pub x87_tag_abridged: u8,
    /// Whether the aliased x87/MMX slots contain float values or raw MMX bits.
    pub fp_register_format: FpRegisterFormat,
    /// Initial XMM register contents.
    pub xmm: [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
    /// Initial YMM upper-half contents.
    pub ymm_hi: [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
    /// Encoded x86 program bytes to execute.
    pub code_bytes: [u8; MAX_CODE_LEN],
    /// Actual program length in bytes.
    pub code_len: u16,
    /// For each code offset N (1-based), non-zero means RIP=code_start+N came from
    /// a guest instruction that intentionally raises SIGTRAP (e.g. INT3).
    pub guest_sigtrap_ends: [u8; MAX_CODE_LEN],
    /// For each code byte offset N, non-zero means an instruction starts at code[N].
    pub instruction_starts: [u8; MAX_CODE_LEN],
    /// Guest memory base address (0 = no memory operand).
    pub mem_base: u64,
    /// Memory region length in bytes.
    pub mem_len: u32,
    /// Memory layout / protection policy for the mapped region.
    pub mem_layout: MemoryLayout,
    /// Initial memory contents.
    pub mem_init: [u8; MAX_MEM_BYTES],
    /// Initial guest stack bytes below the starting RSP.
    pub stack_init: [u8; STACK_WINDOW_SIZE],
}

/// A test response from the reference harness.
#[derive(Clone, Debug)]
pub struct TestResponse {
    /// Final GPR values.
    pub gpr: [u64; GPR_COUNT],
    /// Final RFLAGS value.
    pub rflags: u64,
    /// Final x87 FPU status word.
    pub fp_status: u16,
    /// Final x87 FPU control word.
    pub fp_control: u16,
    /// Final MXCSR value.
    pub mxcsr: u32,
    /// Final FS segment base.
    pub fs_base: u64,
    /// Final GS segment base.
    pub gs_base: u64,
    /// Final x87 stack slots (physical slot layout, guest-visible values as f64 bit patterns).
    pub x87_stack: [u64; X87_STACK_SLOTS],
    /// Final x87 TOP pointer.
    pub x87_top: u8,
    /// Final abridged x87 tag word.
    pub x87_tag_abridged: u8,
    /// Final XMM register contents.
    pub xmm: [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
    /// Final YMM upper-half contents.
    pub ymm_hi: [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
    /// Whether the instruction faulted.
    pub faulted: bool,
    /// Signal number if faulted (SIGSEGV=11, SIGILL=4, etc.).
    pub fault_signal: u8,
    /// Whether the fault came from a synthetic/runtime-generated exception record.
    pub fault_generated: bool,
    /// x86 trap vector when the runtime can classify it (#PF=14, #GP=13, ...).
    pub fault_trap: u8,
    /// Host/userland `si_code` when available.
    pub fault_si_code: u8,
    /// x86 error code when the runtime can classify it.
    pub fault_error_code: u16,
    /// Final guest RIP on normal completion, or the last committed RIP on faults.
    pub final_rip: u64,
    /// Faulting guest RIP (or stop RIP captured by the reference harness).
    pub fault_rip: u64,
    /// Fault address for memory faults when the runtime/reference can report it.
    pub fault_addr: u64,
    /// Number of bytes in `mem_out` that contain observed memory state.
    pub mem_observe_len: u32,
    /// Final memory contents.
    pub mem_out: [u8; MAX_MEM_BYTES],
    /// Final stack bytes near the initial top-of-stack window.
    pub stack_out: [u8; STACK_WINDOW_SIZE],
}

impl Default for TestRequest {
    fn default() -> Self {
        Self {
            guest_mode: GuestMode::X86_64,
            gpr: [0; GPR_COUNT],
            rflags: 0x202, // IF=1, reserved bit 1 set
            fp_status: 0,
            fp_control: 0x037f,
            mxcsr: 0x1f80,
            fs_base: 0,
            gs_base: 0,
            x87_stack: [0; X87_STACK_SLOTS],
            x87_top: 0,
            x87_tag_abridged: 0,
            fp_register_format: FpRegisterFormat::X87,
            xmm: [[0; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
            ymm_hi: [[0; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
            code_bytes: [0; MAX_CODE_LEN],
            code_len: 0,
            guest_sigtrap_ends: [0; MAX_CODE_LEN],
            instruction_starts: [0; MAX_CODE_LEN],
            mem_base: 0,
            mem_len: 0,
            mem_layout: MemoryLayout::None,
            mem_init: [0; MAX_MEM_BYTES],
            stack_init: [0; STACK_WINDOW_SIZE],
        }
    }
}

impl TestRequest {
    pub fn validate_arch_state(&self) -> Result<(), String> {
        if self.guest_mode != GuestMode::X86 {
            return Ok(());
        }

        for (index, value) in self.gpr[..8].iter().copied().enumerate() {
            if (value >> 32) != 0 {
                return Err(format!(
                    "gpr[{index}] has non-zero upper 32 bits: {value:#018x}"
                ));
            }
        }
        for (index, value) in self.gpr[8..].iter().copied().enumerate() {
            if value != 0 {
                return Err(format!(
                    "gpr[{}] must be zero in x86 mode: {value:#018x}",
                    index + 8
                ));
            }
        }
        if (self.rflags >> 32) != 0 {
            return Err(format!("rflags exceeds 32 bits: {:#018x}", self.rflags));
        }
        for (index, xmm) in self.xmm[8..].iter().enumerate() {
            if xmm.iter().any(|&byte| byte != 0) {
                return Err(format!("xmm[{}] must be zero in x86 mode", index + 8));
            }
        }
        for (index, ymm_hi) in self.ymm_hi[8..].iter().enumerate() {
            if ymm_hi.iter().any(|&byte| byte != 0) {
                return Err(format!("ymm_hi[{}] must be zero in x86 mode", index + 8));
            }
        }
        if (self.mem_base >> 32) != 0 {
            return Err(format!("mem_base exceeds 32 bits: {:#018x}", self.mem_base));
        }
        if self.mem_base.saturating_add(self.mem_len as u64) > 0x1_0000_0000 {
            return Err(format!(
                "mem range crosses 4 GiB boundary: base={:#010x} len={:#x}",
                self.mem_base, self.mem_len
            ));
        }

        Ok(())
    }
}

impl Default for TestResponse {
    fn default() -> Self {
        Self {
            gpr: [0; GPR_COUNT],
            rflags: 0,
            fp_status: 0,
            fp_control: 0,
            mxcsr: 0,
            fs_base: 0,
            gs_base: 0,
            x87_stack: [0; X87_STACK_SLOTS],
            x87_top: 0,
            x87_tag_abridged: 0,
            xmm: [[0; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
            ymm_hi: [[0; VECTOR_REG_SIZE]; VECTOR_REG_COUNT],
            faulted: false,
            fault_signal: 0,
            fault_generated: false,
            fault_trap: 0,
            fault_si_code: 0,
            fault_error_code: 0,
            final_rip: 0,
            fault_rip: 0,
            fault_addr: 0,
            mem_observe_len: 0,
            mem_out: [0; MAX_MEM_BYTES],
            stack_out: [0; STACK_WINDOW_SIZE],
        }
    }
}

impl TestRequest {
    /// Serialize to binary protocol format.
    pub fn write_to(&self, w: &mut impl Write) -> io::Result<()> {
        w.write_all(&[self.guest_mode as u8])?;
        for &val in &self.gpr {
            w.write_all(&val.to_le_bytes())?;
        }
        w.write_all(&self.rflags.to_le_bytes())?;
        w.write_all(&self.fp_status.to_le_bytes())?;
        w.write_all(&self.fp_control.to_le_bytes())?;
        w.write_all(&self.mxcsr.to_le_bytes())?;
        w.write_all(&self.fs_base.to_le_bytes())?;
        w.write_all(&self.gs_base.to_le_bytes())?;
        for &slot in &self.x87_stack {
            w.write_all(&slot.to_le_bytes())?;
        }
        w.write_all(&[self.x87_top])?;
        w.write_all(&[self.x87_tag_abridged])?;
        w.write_all(&[self.fp_register_format.as_u8()])?;
        for xmm in &self.xmm {
            w.write_all(xmm)?;
        }
        for ymm_hi in &self.ymm_hi {
            w.write_all(ymm_hi)?;
        }
        w.write_all(&self.code_bytes)?;
        w.write_all(&self.code_len.to_le_bytes())?;
        w.write_all(&self.guest_sigtrap_ends)?;
        w.write_all(&self.instruction_starts)?;
        w.write_all(&self.mem_base.to_le_bytes())?;
        let mem_len = self.mem_len as usize;
        if mem_len > MAX_MEM_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "mem_len exceeds MAX_MEM_BYTES",
            ));
        }
        w.write_all(&self.mem_len.to_le_bytes())?;
        w.write_all(&[self.mem_layout.as_u8()])?;
        w.write_all(&self.mem_init[..mem_len])?;
        w.write_all(&self.stack_init)?;
        w.flush()
    }

    /// Deserialize from binary protocol format.
    pub fn read_from(r: &mut impl Read) -> io::Result<Self> {
        let mut req = Self::default();
        let mut mode_buf = [0u8; 1];
        r.read_exact(&mut mode_buf)?;
        req.guest_mode = match mode_buf[0] {
            x if x == GuestMode::X86_64 as u8 => GuestMode::X86_64,
            x if x == GuestMode::X86 as u8 => GuestMode::X86,
            value => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown guest mode byte {value}"),
                ));
            }
        };
        let mut buf8 = [0u8; 8];
        for gpr in &mut req.gpr {
            r.read_exact(&mut buf8)?;
            *gpr = u64::from_le_bytes(buf8);
        }
        r.read_exact(&mut buf8)?;
        req.rflags = u64::from_le_bytes(buf8);
        let mut buf2 = [0u8; 2];
        r.read_exact(&mut buf2)?;
        req.fp_status = u16::from_le_bytes(buf2);
        r.read_exact(&mut buf2)?;
        req.fp_control = u16::from_le_bytes(buf2);
        let mut buf4 = [0u8; 4];
        r.read_exact(&mut buf4)?;
        req.mxcsr = u32::from_le_bytes(buf4);
        r.read_exact(&mut buf8)?;
        req.fs_base = u64::from_le_bytes(buf8);
        r.read_exact(&mut buf8)?;
        req.gs_base = u64::from_le_bytes(buf8);
        for slot in &mut req.x87_stack {
            r.read_exact(&mut buf8)?;
            *slot = u64::from_le_bytes(buf8);
        }
        let mut x87_meta = [0u8; 3];
        r.read_exact(&mut x87_meta)?;
        req.x87_top = x87_meta[0];
        req.x87_tag_abridged = x87_meta[1];
        req.fp_register_format = FpRegisterFormat::from_u8(x87_meta[2]);
        for xmm in &mut req.xmm {
            r.read_exact(xmm)?;
        }
        for ymm_hi in &mut req.ymm_hi {
            r.read_exact(ymm_hi)?;
        }
        r.read_exact(&mut req.code_bytes)?;
        let mut len_buf = [0u8; 2];
        r.read_exact(&mut len_buf)?;
        req.code_len = u16::from_le_bytes(len_buf);
        r.read_exact(&mut req.guest_sigtrap_ends)?;
        r.read_exact(&mut req.instruction_starts)?;
        r.read_exact(&mut buf8)?;
        req.mem_base = u64::from_le_bytes(buf8);
        r.read_exact(&mut buf4)?;
        req.mem_len = u32::from_le_bytes(buf4);
        let mut layout_buf = [0u8; 1];
        r.read_exact(&mut layout_buf)?;
        req.mem_layout = MemoryLayout::from_u8(layout_buf[0]);
        let mem_len = req.mem_len as usize;
        if mem_len > MAX_MEM_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "mem_len exceeds MAX_MEM_BYTES",
            ));
        }
        r.read_exact(&mut req.mem_init[..mem_len])?;
        r.read_exact(&mut req.stack_init)?;
        Ok(req)
    }
}

impl TestResponse {
    /// Serialize to binary protocol format.
    pub fn write_to(&self, w: &mut impl Write) -> io::Result<()> {
        let mem_observe_len = self.mem_observe_len as usize;
        if mem_observe_len > MAX_MEM_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "mem_observe_len exceeds MAX_MEM_BYTES",
            ));
        }
        for &val in &self.gpr {
            w.write_all(&val.to_le_bytes())?;
        }
        w.write_all(&self.rflags.to_le_bytes())?;
        w.write_all(&self.fp_status.to_le_bytes())?;
        w.write_all(&self.fp_control.to_le_bytes())?;
        w.write_all(&self.mxcsr.to_le_bytes())?;
        w.write_all(&self.fs_base.to_le_bytes())?;
        w.write_all(&self.gs_base.to_le_bytes())?;
        for &slot in &self.x87_stack {
            w.write_all(&slot.to_le_bytes())?;
        }
        w.write_all(&[self.x87_top])?;
        w.write_all(&[self.x87_tag_abridged])?;
        for xmm in &self.xmm {
            w.write_all(xmm)?;
        }
        for ymm_hi in &self.ymm_hi {
            w.write_all(ymm_hi)?;
        }
        w.write_all(&[u8::from(self.faulted)])?;
        w.write_all(&[self.fault_signal])?;
        w.write_all(&[u8::from(self.fault_generated)])?;
        w.write_all(&[self.fault_trap])?;
        w.write_all(&[self.fault_si_code])?;
        w.write_all(&self.fault_error_code.to_le_bytes())?;
        w.write_all(&self.final_rip.to_le_bytes())?;
        w.write_all(&self.fault_rip.to_le_bytes())?;
        w.write_all(&self.fault_addr.to_le_bytes())?;
        w.write_all(&self.mem_observe_len.to_le_bytes())?;
        w.write_all(&self.mem_out[..mem_observe_len])?;
        w.write_all(&self.stack_out)?;
        w.flush()
    }

    /// Deserialize from binary protocol format.
    pub fn read_from(r: &mut impl Read) -> io::Result<Self> {
        let mut resp = Self::default();
        let mut buf8 = [0u8; 8];
        for gpr in &mut resp.gpr {
            r.read_exact(&mut buf8)?;
            *gpr = u64::from_le_bytes(buf8);
        }
        r.read_exact(&mut buf8)?;
        resp.rflags = u64::from_le_bytes(buf8);
        let mut buf2 = [0u8; 2];
        r.read_exact(&mut buf2)?;
        resp.fp_status = u16::from_le_bytes(buf2);
        r.read_exact(&mut buf2)?;
        resp.fp_control = u16::from_le_bytes(buf2);
        let mut buf4 = [0u8; 4];
        r.read_exact(&mut buf4)?;
        resp.mxcsr = u32::from_le_bytes(buf4);
        r.read_exact(&mut buf8)?;
        resp.fs_base = u64::from_le_bytes(buf8);
        r.read_exact(&mut buf8)?;
        resp.gs_base = u64::from_le_bytes(buf8);
        for slot in &mut resp.x87_stack {
            r.read_exact(&mut buf8)?;
            *slot = u64::from_le_bytes(buf8);
        }
        let mut x87_meta = [0u8; 2];
        r.read_exact(&mut x87_meta)?;
        resp.x87_top = x87_meta[0];
        resp.x87_tag_abridged = x87_meta[1];
        for xmm in &mut resp.xmm {
            r.read_exact(xmm)?;
        }
        for ymm_hi in &mut resp.ymm_hi {
            r.read_exact(ymm_hi)?;
        }
        let mut fault_flag_buf = [0u8; 3];
        r.read_exact(&mut fault_flag_buf)?;
        resp.faulted = fault_flag_buf[0] != 0;
        resp.fault_signal = fault_flag_buf[1];
        resp.fault_generated = fault_flag_buf[2] != 0;
        let mut fault_meta_buf = [0u8; 4];
        r.read_exact(&mut fault_meta_buf)?;
        resp.fault_trap = fault_meta_buf[0];
        resp.fault_si_code = fault_meta_buf[1];
        resp.fault_error_code = u16::from_le_bytes([fault_meta_buf[2], fault_meta_buf[3]]);
        r.read_exact(&mut buf8)?;
        resp.final_rip = u64::from_le_bytes(buf8);
        r.read_exact(&mut buf8)?;
        resp.fault_rip = u64::from_le_bytes(buf8);
        r.read_exact(&mut buf8)?;
        resp.fault_addr = u64::from_le_bytes(buf8);
        let mut buf4 = [0u8; 4];
        r.read_exact(&mut buf4)?;
        resp.mem_observe_len = u32::from_le_bytes(buf4);
        let mem_observe_len = resp.mem_observe_len as usize;
        if mem_observe_len > MAX_MEM_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "mem_observe_len exceeds MAX_MEM_BYTES",
            ));
        }
        r.read_exact(&mut resp.mem_out[..mem_observe_len])?;
        r.read_exact(&mut resp.stack_out)?;
        Ok(resp)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        GPR_COUNT, MAX_CODE_LEN, MAX_MEM_BYTES, MEM_PAGE_SIZE, MemoryLayout, STACK_WINDOW_SIZE,
        TestRequest, TestResponse, X87_STACK_SLOTS,
    };
    use runtime::context::{VECTOR_REG_COUNT, VECTOR_REG_SIZE};
    use runtime::frontend::GuestMode;

    #[test]
    fn request_roundtrip_preserves_program_bytes() {
        let mut req = TestRequest::default();
        req.guest_mode = GuestMode::X86_64;
        req.gpr[0] = 0x1122_3344_5566_7788;
        req.rflags = 0x246;
        req.fp_status = 0xa55a;
        req.fp_control = 0x127f;
        req.mxcsr = 0x0000_9fc0;
        req.x87_stack[0] = 1.5f64.to_bits();
        req.x87_stack[X87_STACK_SLOTS - 1] = (-2.25f64).to_bits();
        req.x87_top = 3;
        req.x87_tag_abridged = 0b1000_1001;
        req.xmm[0] = [0x5a; VECTOR_REG_SIZE];
        req.xmm[VECTOR_REG_COUNT - 1] = [0xa5; VECTOR_REG_SIZE];
        req.ymm_hi[0] = [0x3c; VECTOR_REG_SIZE];
        req.ymm_hi[VECTOR_REG_COUNT - 1] = [0xc3; VECTOR_REG_SIZE];
        req.code_len = 5;
        req.code_bytes[..5].copy_from_slice(&[0x48, 0x31, 0xc0, 0x90, 0xcc]);
        req.mem_base = 0x5000_1000_0000;
        req.mem_len = (MEM_PAGE_SIZE * 2) as u32;
        req.mem_layout = MemoryLayout::ReadWriteThenReadOnly;
        req.mem_init[..4].copy_from_slice(&[1, 2, 3, 4]);
        req.mem_init[MEM_PAGE_SIZE..MEM_PAGE_SIZE + 4].copy_from_slice(&[5, 6, 7, 8]);
        req.stack_init[..4].copy_from_slice(&[9, 10, 11, 12]);

        let mut buf = Vec::new();
        req.write_to(&mut buf).expect("serialize request");
        let decoded = TestRequest::read_from(&mut &buf[..]).expect("deserialize request");

        assert_eq!(decoded.guest_mode, req.guest_mode);
        assert_eq!(decoded.gpr.len(), GPR_COUNT);
        assert_eq!(decoded.rflags, req.rflags);
        assert_eq!(decoded.fp_status, req.fp_status);
        assert_eq!(decoded.fp_control, req.fp_control);
        assert_eq!(decoded.mxcsr, req.mxcsr);
        assert_eq!(decoded.x87_stack, req.x87_stack);
        assert_eq!(decoded.x87_top, req.x87_top);
        assert_eq!(decoded.x87_tag_abridged, req.x87_tag_abridged);
        assert_eq!(decoded.xmm, req.xmm);
        assert_eq!(decoded.ymm_hi, req.ymm_hi);
        assert_eq!(decoded.code_len, req.code_len);
        assert_eq!(
            &decoded.code_bytes[..MAX_CODE_LEN],
            &req.code_bytes[..MAX_CODE_LEN]
        );
        assert_eq!(decoded.mem_base, req.mem_base);
        assert_eq!(decoded.mem_len, req.mem_len);
        assert_eq!(decoded.mem_layout, req.mem_layout);
        assert_eq!(
            &decoded.mem_init[..MAX_MEM_BYTES],
            &req.mem_init[..MAX_MEM_BYTES]
        );
        assert_eq!(
            decoded.stack_init[..STACK_WINDOW_SIZE],
            req.stack_init[..STACK_WINDOW_SIZE]
        );
    }

    #[test]
    fn response_roundtrip_preserves_fault_metadata() {
        let mut resp = TestResponse::default();
        resp.gpr[3] = 0xa5a5;
        resp.rflags = 0x202;
        resp.fp_status = 0x5aa5;
        resp.fp_control = 0x037f;
        resp.mxcsr = 0x0000_9fc0;
        resp.x87_stack[0] = 3.5f64.to_bits();
        resp.x87_stack[X87_STACK_SLOTS - 1] = (-4.5f64).to_bits();
        resp.x87_top = 5;
        resp.x87_tag_abridged = 0b0011_0101;
        resp.xmm[0] = [0x11; VECTOR_REG_SIZE];
        resp.xmm[VECTOR_REG_COUNT - 1] = [0x22; VECTOR_REG_SIZE];
        resp.ymm_hi[0] = [0x33; VECTOR_REG_SIZE];
        resp.ymm_hi[VECTOR_REG_COUNT - 1] = [0x44; VECTOR_REG_SIZE];
        resp.faulted = true;
        resp.fault_signal = 11;
        resp.fault_generated = true;
        resp.fault_trap = 14;
        resp.fault_si_code = 0x80;
        resp.fault_error_code = 0x5;
        resp.final_rip = 0x5000_2000_0006;
        resp.fault_rip = 0x5000_2000_0007;
        resp.fault_addr = 0x5000_1000_1000;
        resp.mem_observe_len = 64;
        resp.mem_out[..3].copy_from_slice(&[9, 8, 7]);
        resp.stack_out[..3].copy_from_slice(&[6, 5, 4]);

        let mut buf = Vec::new();
        resp.write_to(&mut buf).expect("serialize response");
        let decoded = TestResponse::read_from(&mut &buf[..]).expect("deserialize response");

        assert_eq!(decoded.gpr[3], resp.gpr[3]);
        assert_eq!(decoded.rflags, resp.rflags);
        assert_eq!(decoded.fp_status, resp.fp_status);
        assert_eq!(decoded.fp_control, resp.fp_control);
        assert_eq!(decoded.mxcsr, resp.mxcsr);
        assert_eq!(decoded.x87_stack, resp.x87_stack);
        assert_eq!(decoded.x87_top, resp.x87_top);
        assert_eq!(decoded.x87_tag_abridged, resp.x87_tag_abridged);
        assert_eq!(decoded.xmm, resp.xmm);
        assert_eq!(decoded.ymm_hi, resp.ymm_hi);
        assert!(decoded.faulted);
        assert_eq!(decoded.fault_signal, resp.fault_signal);
        assert_eq!(decoded.fault_generated, resp.fault_generated);
        assert_eq!(decoded.fault_trap, resp.fault_trap);
        assert_eq!(decoded.fault_si_code, resp.fault_si_code);
        assert_eq!(decoded.fault_error_code, resp.fault_error_code);
        assert_eq!(decoded.final_rip, resp.final_rip);
        assert_eq!(decoded.fault_rip, resp.fault_rip);
        assert_eq!(decoded.fault_addr, resp.fault_addr);
        assert_eq!(decoded.mem_observe_len, resp.mem_observe_len);
        assert_eq!(
            &decoded.mem_out[..MAX_MEM_BYTES],
            &resp.mem_out[..MAX_MEM_BYTES]
        );
        assert_eq!(
            decoded.stack_out[..STACK_WINDOW_SIZE],
            resp.stack_out[..STACK_WINDOW_SIZE]
        );
    }

    #[test]
    fn x86_request_validation_rejects_high_ymm_registers() {
        let mut req = TestRequest::default();
        req.guest_mode = GuestMode::X86;
        req.ymm_hi[8][0] = 1;

        let err = req
            .validate_arch_state()
            .expect_err("x86 mode must reject ymm_hi[8..]");
        assert!(err.contains("ymm_hi[8]"));
    }
}
