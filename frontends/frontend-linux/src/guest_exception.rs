use runtime::fault::{ExceptionCause, SynchronousFault, TrapVector};

pub(crate) const SIGILL: u8 = 4;
pub(crate) const SIGTRAP: u8 = 5;
pub(crate) const SIGBUS: u8 = 7;
pub(crate) const SIGFPE: u8 = 8;
pub(crate) const SIGSEGV: u8 = 11;

const SI_KERNEL: u8 = 0x80;
const ILL_ILLOPN: u8 = 2;
const TRAP_BRKPT: u8 = 1;
const TRAP_TRACE: u8 = 2;
const BUS_ADRALN: u8 = 1;
const BUS_ADRERR: u8 = 2;
const BUS_OBJERR: u8 = 3;
const FPE_INTDIV: u8 = 1;
const FPE_FLTDIV: u8 = 3;
const FPE_FLTOVF: u8 = 4;
const FPE_FLTUND: u8 = 5;
const FPE_FLTRES: u8 = 6;
const FPE_FLTINV: u8 = 7;
const SEGV_MAPERR: u8 = 1;
const SEGV_ACCERR: u8 = 2;

#[must_use]
pub(crate) fn signal(exception: SynchronousFault) -> Option<u8> {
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
pub(crate) fn si_code(exception: SynchronousFault) -> u8 {
    match exception.exception_cause() {
        Some(ExceptionCause::MemoryUnmapped) => return SEGV_MAPERR,
        Some(ExceptionCause::MemoryProtection) => return SEGV_ACCERR,
        Some(ExceptionCause::MemoryAlignment) => return BUS_ADRALN,
        Some(ExceptionCause::MemoryAddress) => return BUS_ADRERR,
        Some(ExceptionCause::MemoryObject) => return BUS_OBJERR,
        _ => {}
    }
    match exception.trap_vector() {
        Some(TrapVector::De) => FPE_INTDIV,
        Some(TrapVector::Db) => match exception.exception_cause() {
            Some(ExceptionCause::DebugSingleStep) => TRAP_TRACE,
            _ => TRAP_BRKPT,
        },
        Some(TrapVector::Bp) => SI_KERNEL,
        Some(TrapVector::Ud) => ILL_ILLOPN,
        Some(TrapVector::Pf) => {
            if exception.error_code & 1 != 0 {
                SEGV_ACCERR
            } else {
                SEGV_MAPERR
            }
        }
        Some(TrapVector::Ss) => SI_KERNEL,
        Some(TrapVector::Ac) => BUS_ADRALN,
        Some(TrapVector::Mf | TrapVector::Xm) => match exception.exception_cause() {
            Some(ExceptionCause::FloatingDivideByZero) => FPE_FLTDIV,
            Some(ExceptionCause::FloatingOverflow) => FPE_FLTOVF,
            Some(ExceptionCause::FloatingUnderflow) => FPE_FLTUND,
            Some(ExceptionCause::FloatingInexact) => FPE_FLTRES,
            Some(ExceptionCause::FloatingDenormal) => FPE_FLTINV,
            Some(ExceptionCause::FloatingInvalid)
            | Some(ExceptionCause::Unspecified)
            | Some(
                ExceptionCause::DebugBreakpoint
                | ExceptionCause::DebugSingleStep
                | ExceptionCause::MemoryUnmapped
                | ExceptionCause::MemoryProtection
                | ExceptionCause::MemoryAlignment
                | ExceptionCause::MemoryAddress
                | ExceptionCause::MemoryObject,
            )
            | None => FPE_FLTINV,
        },
        Some(TrapVector::Of | TrapVector::Br | TrapVector::Gp) | None => SI_KERNEL,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_fault_error_code_selects_linux_mapping_status() {
        assert_eq!(
            si_code(SynchronousFault::exception_with_code(TrapVector::Pf, 0)),
            SEGV_MAPERR
        );
        assert_eq!(
            si_code(SynchronousFault::exception_with_code(TrapVector::Pf, 1)),
            SEGV_ACCERR
        );
    }

    #[test]
    fn architectural_fp_cause_selects_linux_fpe_status() {
        let exception =
            SynchronousFault::with_cause(TrapVector::Xm, ExceptionCause::FloatingDivideByZero, 0);
        assert_eq!(signal(exception), Some(SIGFPE));
        assert_eq!(si_code(exception), FPE_FLTDIV);
    }

    #[test]
    fn backing_store_fault_remains_a_linux_bus_error() {
        let exception =
            SynchronousFault::with_cause(TrapVector::Pf, ExceptionCause::MemoryObject, 0);
        assert_eq!(signal(exception), Some(SIGBUS));
        assert_eq!(si_code(exception), BUS_OBJERR);
    }
}
