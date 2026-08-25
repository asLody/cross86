use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};

pub const SIGILL: u8 = 4;
pub const SIGTRAP: u8 = 5;
pub const SIGBUS: u8 = 7;
pub const SIGFPE: u8 = 8;
pub const SIGSEGV: u8 = 11;
pub const SI_KERNEL: u8 = 0x80;

#[must_use]
pub fn signal(exception: SynchronousFault) -> Option<u8> {
    match exception.exception_cause() {
        Some(
            ExceptionCause::MemoryAlignment
            | ExceptionCause::MemoryAddress
            | ExceptionCause::MemoryObject,
        ) => return Some(SIGBUS),
        Some(ExceptionCause::MemoryUnmapped | ExceptionCause::MemoryProtection) => {
            return Some(SIGSEGV);
        }
        _ => {}
    }
    match exception.trap_vector()? {
        TrapVector::De | TrapVector::Mf | TrapVector::Xm => Some(SIGFPE),
        TrapVector::Db | TrapVector::Bp => Some(SIGTRAP),
        TrapVector::Ud => Some(SIGILL),
        TrapVector::Ss | TrapVector::Ac => Some(SIGBUS),
        TrapVector::Of | TrapVector::Br | TrapVector::Gp | TrapVector::Pf => Some(SIGSEGV),
    }
}

#[must_use]
pub fn si_code(exception: SynchronousFault) -> u8 {
    match exception.exception_cause() {
        Some(ExceptionCause::MemoryUnmapped) => return 1,
        Some(ExceptionCause::MemoryProtection) => return 2,
        Some(ExceptionCause::MemoryAlignment) => return 1,
        Some(ExceptionCause::MemoryAddress) => return 2,
        Some(ExceptionCause::MemoryObject) => return 3,
        _ => {}
    }
    match exception.trap_vector() {
        Some(TrapVector::De) => 1,
        Some(TrapVector::Db) => match exception.exception_cause() {
            Some(ExceptionCause::DebugSingleStep) => 2,
            _ => 1,
        },
        Some(TrapVector::Bp) => SI_KERNEL,
        Some(TrapVector::Ud) => 2,
        Some(TrapVector::Pf) => 1 + u8::from(exception.error_code & 1 != 0),
        Some(TrapVector::Ss) => SI_KERNEL,
        Some(TrapVector::Ac) => 1,
        Some(TrapVector::Mf | TrapVector::Xm) => match exception.exception_cause() {
            Some(ExceptionCause::FloatingDivideByZero) => 3,
            Some(ExceptionCause::FloatingOverflow) => 4,
            Some(ExceptionCause::FloatingUnderflow) => 5,
            Some(ExceptionCause::FloatingInexact) => 6,
            Some(ExceptionCause::FloatingDenormal) => 7,
            _ => 7,
        },
        Some(TrapVector::Of | TrapVector::Br | TrapVector::Gp) | None => SI_KERNEL,
    }
}
