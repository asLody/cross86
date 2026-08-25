/// Architecture-level cause carried with an x86 exception vector.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum ExceptionCause {
    Unspecified = 0,
    DebugBreakpoint = 1,
    DebugSingleStep = 2,
    FloatingInvalid = 3,
    FloatingDivideByZero = 4,
    FloatingOverflow = 5,
    FloatingUnderflow = 6,
    FloatingInexact = 7,
    MemoryUnmapped = 8,
    MemoryProtection = 9,
    MemoryAlignment = 10,
    MemoryAddress = 11,
    MemoryObject = 12,
    FloatingDenormal = 13,
}

impl ExceptionCause {
    #[must_use]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Unspecified),
            1 => Some(Self::DebugBreakpoint),
            2 => Some(Self::DebugSingleStep),
            3 => Some(Self::FloatingInvalid),
            4 => Some(Self::FloatingDivideByZero),
            5 => Some(Self::FloatingOverflow),
            6 => Some(Self::FloatingUnderflow),
            7 => Some(Self::FloatingInexact),
            8 => Some(Self::MemoryUnmapped),
            9 => Some(Self::MemoryProtection),
            10 => Some(Self::MemoryAlignment),
            11 => Some(Self::MemoryAddress),
            12 => Some(Self::MemoryObject),
            13 => Some(Self::FloatingDenormal),
            _ => None,
        }
    }
}

/// x86 exception trap vector numbers.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum TrapVector {
    /// #DE — Divide Error
    De = 0,
    /// #DB — Debug
    Db = 1,
    /// #BP — Breakpoint
    Bp = 3,
    /// #OF — Overflow
    Of = 4,
    /// #BR — Bound Range Exceeded
    Br = 5,
    /// #UD — Invalid Opcode
    Ud = 6,
    /// #SS — Stack-Segment Fault
    Ss = 12,
    /// #GP — General Protection
    Gp = 13,
    /// #PF — Page Fault
    Pf = 14,
    /// #MF — x87 Floating-Point Error
    Mf = 16,
    /// #AC — Alignment Check
    Ac = 17,
    /// #XM — SIMD Floating-Point Exception
    Xm = 19,
}

impl TrapVector {
    #[must_use]
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::De),
            1 => Some(Self::Db),
            3 => Some(Self::Bp),
            4 => Some(Self::Of),
            5 => Some(Self::Br),
            6 => Some(Self::Ud),
            12 => Some(Self::Ss),
            13 => Some(Self::Gp),
            14 => Some(Self::Pf),
            16 => Some(Self::Mf),
            17 => Some(Self::Ac),
            19 => Some(Self::Xm),
            _ => None,
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::De => "#DE",
            Self::Db => "#DB",
            Self::Bp => "#BP",
            Self::Of => "#OF",
            Self::Br => "#BR",
            Self::Ud => "#UD",
            Self::Ss => "#SS",
            Self::Gp => "#GP",
            Self::Pf => "#PF",
            Self::Mf => "#MF",
            Self::Ac => "#AC",
            Self::Xm => "#XM",
        }
    }
}

/// Guest exception raised while resolving the next instruction to execute.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ExecutionFault {
    pub rip: u64,
    pub address: u64,
    pub exception: SynchronousFault,
}

/// Fault metadata stored in `GuestContext` when JIT code triggers an
/// x86 exception. The struct is `#[repr(C)]` because JIT code writes
/// it as a packed u64.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Default)]
#[repr(C)]
pub struct SynchronousFault {
    pub generated_exception: u8,
    pub trap_number: u8,
    pub cause: u8,
    pub reserved0: u8,
    pub error_code: u16,
    pub reserved1: u16,
}

impl SynchronousFault {
    /// Construct an x86 SIMD floating-point exception from active FPSR bits.
    #[must_use]
    #[inline]
    pub const fn simd_fp(active: u32) -> Self {
        let cause = if active & 1 != 0 {
            ExceptionCause::FloatingInvalid
        } else if active & (1 << 1) != 0 {
            ExceptionCause::FloatingDivideByZero
        } else if active & (1 << 2) != 0 {
            ExceptionCause::FloatingOverflow
        } else if active & (1 << 3) != 0 {
            ExceptionCause::FloatingUnderflow
        } else if active & (1 << 4) != 0 {
            ExceptionCause::FloatingInexact
        } else {
            ExceptionCause::FloatingDenormal
        };
        Self::with_cause(TrapVector::Xm, cause, 0)
    }

    /// Construct an x87 floating-point exception from unmasked status bits.
    #[must_use]
    #[inline]
    pub const fn x87_fp(active: u32) -> Self {
        let cause = if active & 1 != 0 {
            ExceptionCause::FloatingInvalid
        } else if active & (1 << 1) != 0 {
            ExceptionCause::FloatingDenormal
        } else if active & (1 << 2) != 0 {
            ExceptionCause::FloatingDivideByZero
        } else if active & (1 << 3) != 0 {
            ExceptionCause::FloatingOverflow
        } else if active & (1 << 4) != 0 {
            ExceptionCause::FloatingUnderflow
        } else {
            ExceptionCause::FloatingInexact
        };
        Self::with_cause(TrapVector::Mf, cause, 0)
    }

    #[must_use]
    #[inline]
    pub const fn exception(vector: TrapVector) -> Self {
        Self::with_cause(vector, ExceptionCause::Unspecified, 0)
    }

    #[must_use]
    #[inline]
    pub const fn exception_with_code(vector: TrapVector, error_code: u16) -> Self {
        Self::with_cause(vector, ExceptionCause::Unspecified, error_code)
    }

    #[must_use]
    #[inline]
    pub const fn with_cause(vector: TrapVector, cause: ExceptionCause, error_code: u16) -> Self {
        Self {
            generated_exception: 1,
            trap_number: vector as u8,
            cause: cause as u8,
            reserved0: 0,
            error_code,
            reserved1: 0,
        }
    }

    #[must_use]
    #[inline]
    pub const fn is_generated(self) -> bool {
        self.generated_exception != 0
    }

    #[must_use]
    #[inline]
    pub fn exception_cause(self) -> Option<ExceptionCause> {
        ExceptionCause::from_raw(self.cause)
    }

    #[must_use]
    #[inline]
    pub fn trap_vector(self) -> Option<TrapVector> {
        TrapVector::from_raw(self.trap_number)
    }

    #[must_use]
    #[inline]
    pub const fn to_raw(self) -> u64 {
        (self.generated_exception as u64)
            | ((self.trap_number as u64) << 8)
            | ((self.cause as u64) << 16)
            | ((self.reserved0 as u64) << 24)
            | ((self.error_code as u64) << 32)
            | ((self.reserved1 as u64) << 48)
    }

    #[must_use]
    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self {
            generated_exception: (raw & 0xFF) as u8,
            trap_number: ((raw >> 8) & 0xFF) as u8,
            cause: ((raw >> 16) & 0xFF) as u8,
            reserved0: ((raw >> 24) & 0xFF) as u8,
            error_code: ((raw >> 32) & 0xFFFF) as u16,
            reserved1: ((raw >> 48) & 0xFFFF) as u16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fault_pack_roundtrip_is_stable() {
        let fault = SynchronousFault::exception_with_code(TrapVector::Gp, 0x1234);
        let raw = fault.to_raw();
        assert_eq!(SynchronousFault::from_raw(raw), fault);
    }

    #[test]
    fn enum_accessors_decode_correctly() {
        let fault = SynchronousFault::exception(TrapVector::Gp);
        assert_eq!(fault.exception_cause(), Some(ExceptionCause::Unspecified));
        assert_eq!(fault.trap_vector(), Some(TrapVector::Gp));
        assert_eq!(fault.trap_vector().map(TrapVector::name), Some("#GP"));
    }

    #[test]
    fn simd_exception_uses_x86_status_priority() {
        let fault = SynchronousFault::simd_fp((1 << 7) | (1 << 1) | (1 << 4));
        assert_eq!(fault.trap_vector(), Some(TrapVector::Xm));
        assert_eq!(
            fault.exception_cause(),
            Some(ExceptionCause::FloatingDivideByZero)
        );
    }

    #[test]
    fn x87_exception_uses_status_word_priority() {
        let fault = SynchronousFault::x87_fp((1 << 5) | (1 << 1) | 1);
        assert_eq!(fault.trap_vector(), Some(TrapVector::Mf));
        assert_eq!(
            fault.exception_cause(),
            Some(ExceptionCause::FloatingInvalid)
        );

        let denormal = SynchronousFault::x87_fp((1 << 5) | (1 << 1));
        assert_eq!(
            denormal.exception_cause(),
            Some(ExceptionCause::FloatingDenormal)
        );
    }
}
