use crate::generate::GeneratedCase;
use crate::state::{MAX_MEM_BYTES, MEM_PAGE_SIZE, TestResponse};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InvariantViolation {
    X87TopBits {
        fp_status_top: u8,
        x87_top: u8,
    },
    MemObserveLen {
        requested_len: u32,
        observed_len: u32,
    },
}

pub fn check(case: &GeneratedCase, response: &TestResponse) -> Vec<InvariantViolation> {
    let mut violations = Vec::new();

    let fp_status_top = ((response.fp_status >> 11) & 7) as u8;
    if fp_status_top != (response.x87_top & 7) {
        violations.push(InvariantViolation::X87TopBits {
            fp_status_top,
            x87_top: response.x87_top & 7,
        });
    }

    let observed_len = response.mem_observe_len as usize;
    let requested_len = case.request.mem_len as usize;
    if (requested_len == 0 && observed_len != 0)
        || observed_len > MAX_MEM_BYTES
        || (requested_len != 0
            && (observed_len < requested_len || observed_len % MEM_PAGE_SIZE != 0))
    {
        violations.push(InvariantViolation::MemObserveLen {
            requested_len: case.request.mem_len,
            observed_len: response.mem_observe_len,
        });
    }

    violations
}

impl core::fmt::Display for InvariantViolation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            InvariantViolation::X87TopBits {
                fp_status_top,
                x87_top,
            } => write!(
                f,
                "invariant x87_top: fp_status_top={fp_status_top:#x} x87_top={x87_top:#x}"
            ),
            InvariantViolation::MemObserveLen {
                requested_len,
                observed_len,
            } => write!(
                f,
                "invariant mem_observe_len: requested={requested_len:#x} observed={observed_len:#x}"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::CaseKind;
    use crate::state::TestRequest;
    use iced_x86::{Code, Instruction};

    fn dummy_case(inst: Instruction) -> GeneratedCase {
        GeneratedCase {
            request: TestRequest::default(),
            instructions: vec![inst],
            kind: CaseKind::Single,
            undefined_flags_mask: 0,
            fault_undefined_flags_mask: 0,
        }
    }

    #[test]
    fn reports_x87_top_mismatch() {
        let case = dummy_case(Instruction::with(Code::Fnop));
        let mut response = TestResponse::default();
        response.fp_status = 0x1800;
        response.x87_top = 4;
        let violations = check(&case, &response);
        assert!(matches!(
            violations.as_slice(),
            [InvariantViolation::X87TopBits { .. }]
        ));
    }

    #[test]
    fn allows_faulting_memory_zero_count_shift_rotate_cases() {
        let rotate = dummy_case(
            Instruction::with2(
                Code::Rcr_rm16_CL,
                iced_x86::MemoryOperand::with_base_displ(iced_x86::Register::RSI, 0),
                iced_x86::Register::CL,
            )
            .expect("rcr"),
        );
        let shift = dummy_case(
            Instruction::with2(
                Code::Shl_rm16_CL,
                iced_x86::MemoryOperand::with_base_displ(iced_x86::Register::RSI, 0),
                iced_x86::Register::CL,
            )
            .expect("shl"),
        );

        let mut response = TestResponse::default();
        response.faulted = true;
        response.fault_rip = 0;

        assert!(check(&rotate, &response).is_empty());
        assert!(check(&shift, &response).is_empty());
    }
}
