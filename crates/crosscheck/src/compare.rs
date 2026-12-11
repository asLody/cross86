//! Result comparison between cross86 and reference execution.

use runtime::frontend::GuestMode;

use crate::generate::{TEST_STACK_BASE_X64, TEST_STACK_SIZE};
use crate::state::{STACK_WINDOW_SIZE, TestResponse, X87_STACK_SLOTS};
use runtime::context::VECTOR_REG_SIZE;

/// Individual flag bits in RFLAGS.
const CF: u64 = 1 << 0;
const PF: u64 = 1 << 2;
const AF: u64 = 1 << 4;
const ZF: u64 = 1 << 6;
const SF: u64 = 1 << 7;
const IF: u64 = 1 << 9;
const DF: u64 = 1 << 10;
const OF: u64 = 1 << 11;
pub const ARITHMETIC_FLAGS: u64 = CF | PF | AF | ZF | SF | OF;
const IOPL0: u64 = 1 << 12;
const IOPL1: u64 = 1 << 13;
const NT: u64 = 1 << 14;
const RF: u64 = 1 << 16;
const VM: u64 = 1 << 17;
const AC: u64 = 1 << 18;
const VIF: u64 = 1 << 19;
const VIP: u64 = 1 << 20;
const ID: u64 = 1 << 21;

/// All architecturally tracked flags we compare.
const ALL_TRACKED_FLAGS: u64 =
    CF | PF | AF | ZF | SF | IF | DF | OF | IOPL0 | IOPL1 | NT | RF | VM | AC | VIF | VIP | ID;
const SIGBUS: u8 = 7;
const SIGSEGV: u8 = 11;
const XMM_COUNT_X86: usize = 8;
const MXCSR_MASK: u32 = 0xffff;

/// A single mismatch between cross86 and reference.
#[derive(Clone, Debug)]
pub enum Mismatch {
    Gpr {
        index: usize,
        name: &'static str,
        cross86: u64,
        reference: u64,
    },
    Rflags {
        flag_name: &'static str,
        cross86: bool,
        reference: bool,
    },
    Mxcsr {
        cross86: u32,
        reference: u32,
    },
    FpStatus {
        cross86: u16,
        reference: u16,
    },
    FpControl {
        cross86: u16,
        reference: u16,
    },
    X87Top {
        cross86: u8,
        reference: u8,
    },
    X87Tag {
        cross86: u8,
        reference: u8,
    },
    X87Stack {
        slot: usize,
        cross86: u64,
        reference: u64,
    },
    SegmentBase {
        name: &'static str,
        cross86: u64,
        reference: u64,
    },
    Xmm {
        index: usize,
        cross86: [u8; VECTOR_REG_SIZE],
        reference: [u8; VECTOR_REG_SIZE],
    },
    YmmHi {
        index: usize,
        cross86: [u8; VECTOR_REG_SIZE],
        reference: [u8; VECTOR_REG_SIZE],
    },
    Fault {
        cross86_faulted: bool,
        reference_faulted: bool,
        cross86_signal: u8,
        reference_signal: u8,
        cross86_trap: u8,
        cross86_si_code: u8,
        reference_si_code: u8,
        cross86_offset: u64,
        reference_offset: u64,
        cross86_addr: u64,
        reference_addr: u64,
    },
    FinalRip {
        cross86: u64,
        reference: u64,
    },
    MemoryObserveLen {
        cross86: u32,
        reference: u32,
    },
    Memory {
        offset: usize,
        cross86: u8,
        reference: u8,
    },
}

/// Compare two test responses, returning all mismatches found.
pub fn compare(
    guest_mode: GuestMode,
    cross86: &TestResponse,
    reference: &TestResponse,
    undefined_flags_mask: u64,
    fault_undefined_flags_mask: u64,
    mem_len: usize,
) -> Vec<Mismatch> {
    let mut mismatches = Vec::new();
    let should_compare_mem =
        mem_len > 0 || cross86.mem_observe_len != 0 || reference.mem_observe_len != 0;

    if cross86.faulted != reference.faulted {
        mismatches.push(build_fault_mismatch(guest_mode, cross86, reference));
        return mismatches;
    }

    if cross86.faulted && reference.faulted {
        let signal_mismatch = cross86.fault_signal != reference.fault_signal;
        let offset_mismatch =
            fault_offset(guest_mode, cross86) != fault_offset(guest_mode, reference);
        let addr_mismatch = should_compare_fault_addr(cross86, reference)
            && !fault_addr_matches(guest_mode, cross86, reference);
        if signal_mismatch || offset_mismatch || addr_mismatch {
            mismatches.push(build_fault_mismatch(guest_mode, cross86, reference));
        }

        compare_gprs(guest_mode, cross86, reference, &mut mismatches);
        compare_rflags(
            cross86,
            reference,
            fault_undefined_flags_mask | RF,
            &mut mismatches,
        );
        compare_mxcsr(cross86, reference, &mut mismatches);
        compare_x87_state(cross86, reference, &mut mismatches);
        compare_segment_bases(guest_mode, cross86, reference, &mut mismatches);
        compare_xmm(guest_mode, cross86, reference, &mut mismatches);
        compare_ymm_hi(guest_mode, cross86, reference, &mut mismatches);
        compare_final_rip(guest_mode, cross86, reference, &mut mismatches);
        if should_compare_mem {
            compare_memory(cross86, reference, mem_len, &mut mismatches);
        }
        compare_stack(cross86, reference, &mut mismatches);

        return mismatches;
    }

    compare_gprs(guest_mode, cross86, reference, &mut mismatches);
    compare_rflags(cross86, reference, undefined_flags_mask, &mut mismatches);
    compare_mxcsr(cross86, reference, &mut mismatches);
    compare_x87_state(cross86, reference, &mut mismatches);
    compare_segment_bases(guest_mode, cross86, reference, &mut mismatches);
    compare_xmm(guest_mode, cross86, reference, &mut mismatches);
    compare_ymm_hi(guest_mode, cross86, reference, &mut mismatches);
    compare_final_rip(guest_mode, cross86, reference, &mut mismatches);
    if should_compare_mem {
        compare_memory(cross86, reference, mem_len, &mut mismatches);
    }
    compare_stack(cross86, reference, &mut mismatches);

    mismatches
}

fn compare_mxcsr(cross86: &TestResponse, reference: &TestResponse, mismatches: &mut Vec<Mismatch>) {
    if cross86.mxcsr & MXCSR_MASK != reference.mxcsr & MXCSR_MASK {
        mismatches.push(Mismatch::Mxcsr {
            cross86: cross86.mxcsr,
            reference: reference.mxcsr,
        });
    }
}

fn compare_x87_state(
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &mut Vec<Mismatch>,
) {
    if cross86.fp_status != reference.fp_status {
        mismatches.push(Mismatch::FpStatus {
            cross86: cross86.fp_status,
            reference: reference.fp_status,
        });
    }
    if cross86.fp_control != reference.fp_control {
        mismatches.push(Mismatch::FpControl {
            cross86: cross86.fp_control,
            reference: reference.fp_control,
        });
    }
    if cross86.x87_top != reference.x87_top {
        mismatches.push(Mismatch::X87Top {
            cross86: cross86.x87_top,
            reference: reference.x87_top,
        });
    }
    if cross86.x87_tag_abridged != reference.x87_tag_abridged {
        mismatches.push(Mismatch::X87Tag {
            cross86: cross86.x87_tag_abridged,
            reference: reference.x87_tag_abridged,
        });
    }
    for slot in 0..X87_STACK_SLOTS {
        let mask = 1u8 << slot;
        if (cross86.x87_tag_abridged & mask) == 0 || (reference.x87_tag_abridged & mask) == 0 {
            continue;
        }
        if cross86.x87_stack[slot] != reference.x87_stack[slot] {
            mismatches.push(Mismatch::X87Stack {
                slot,
                cross86: cross86.x87_stack[slot],
                reference: reference.x87_stack[slot],
            });
        }
    }
}

fn compare_segment_bases(
    guest_mode: GuestMode,
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &mut Vec<Mismatch>,
) {
    if guest_mode != GuestMode::X86_64 {
        return;
    }

    if cross86.fs_base != reference.fs_base {
        mismatches.push(Mismatch::SegmentBase {
            name: "FS_BASE",
            cross86: cross86.fs_base,
            reference: reference.fs_base,
        });
    }
    if cross86.gs_base != reference.gs_base {
        mismatches.push(Mismatch::SegmentBase {
            name: "GS_BASE",
            cross86: cross86.gs_base,
            reference: reference.gs_base,
        });
    }
}

fn compare_xmm(
    guest_mode: GuestMode,
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &mut Vec<Mismatch>,
) {
    let count = match guest_mode {
        GuestMode::X86_64 => cross86.xmm.len(),
        GuestMode::X86 => XMM_COUNT_X86,
    };
    for index in 0..count {
        if cross86.xmm[index] != reference.xmm[index] {
            mismatches.push(Mismatch::Xmm {
                index,
                cross86: cross86.xmm[index],
                reference: reference.xmm[index],
            });
        }
    }
}

fn compare_ymm_hi(
    guest_mode: GuestMode,
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &mut Vec<Mismatch>,
) {
    let count = match guest_mode {
        GuestMode::X86_64 => cross86.ymm_hi.len(),
        GuestMode::X86 => XMM_COUNT_X86,
    };
    for index in 0..count {
        if cross86.ymm_hi[index] != reference.ymm_hi[index] {
            mismatches.push(Mismatch::YmmHi {
                index,
                cross86: cross86.ymm_hi[index],
                reference: reference.ymm_hi[index],
            });
        }
    }
}

const GPR_NAMES_X64: [&str; 16] = [
    "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI", "R8", "R9", "R10", "R11", "R12", "R13",
    "R14", "R15",
];
const GPR_NAMES_X86: [&str; 8] = ["EAX", "ECX", "EDX", "EBX", "ESP", "EBP", "ESI", "EDI"];

fn compare_gprs(
    guest_mode: GuestMode,
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &mut Vec<Mismatch>,
) {
    match guest_mode {
        GuestMode::X86_64 => {
            for (i, &name) in GPR_NAMES_X64.iter().enumerate() {
                if cross86.gpr[i] != reference.gpr[i] {
                    mismatches.push(Mismatch::Gpr {
                        index: i,
                        name,
                        cross86: cross86.gpr[i],
                        reference: reference.gpr[i],
                    });
                }
            }
        }
        GuestMode::X86 => {
            for (i, &name) in GPR_NAMES_X86.iter().enumerate() {
                let cross86_value = cross86.gpr[i] & 0xffff_ffff;
                let reference_value = reference.gpr[i] & 0xffff_ffff;
                if cross86_value != reference_value {
                    mismatches.push(Mismatch::Gpr {
                        index: i,
                        name,
                        cross86: cross86_value,
                        reference: reference_value,
                    });
                }
            }
        }
    }
}

fn compare_rflags(
    cross86: &TestResponse,
    reference: &TestResponse,
    undefined_mask: u64,
    mismatches: &mut Vec<Mismatch>,
) {
    let compare_mask = ALL_TRACKED_FLAGS & !undefined_mask;

    let c = cross86.rflags;
    let r = reference.rflags;

    let flag_checks: &[(&str, u64)] = &[
        ("CF", CF),
        ("PF", PF),
        ("AF", AF),
        ("ZF", ZF),
        ("SF", SF),
        ("IF", IF),
        ("DF", DF),
        ("OF", OF),
        ("IOPL0", IOPL0),
        ("IOPL1", IOPL1),
        ("NT", NT),
        ("RF", RF),
        ("VM", VM),
        ("AC", AC),
        ("VIF", VIF),
        ("VIP", VIP),
        ("ID", ID),
    ];

    for &(name, bit) in flag_checks {
        if (compare_mask & bit) == 0 {
            continue;
        }
        let c_set = (c & bit) != 0;
        let r_set = (r & bit) != 0;
        if c_set != r_set {
            mismatches.push(Mismatch::Rflags {
                flag_name: name,
                cross86: c_set,
                reference: r_set,
            });
        }
    }
}

fn compare_final_rip(
    guest_mode: GuestMode,
    cross86: &TestResponse,
    reference: &TestResponse,
    mismatches: &mut Vec<Mismatch>,
) {
    let (cross86_rip, reference_rip) = match guest_mode {
        GuestMode::X86_64 => (cross86.final_rip, reference.final_rip),
        GuestMode::X86 => (
            cross86.final_rip & 0xffff_ffff,
            reference.final_rip & 0xffff_ffff,
        ),
    };
    if cross86_rip != reference_rip {
        mismatches.push(Mismatch::FinalRip {
            cross86: cross86_rip,
            reference: reference_rip,
        });
    }
}

fn compare_memory(
    cross86: &TestResponse,
    reference: &TestResponse,
    requested_mem_len: usize,
    mismatches: &mut Vec<Mismatch>,
) {
    if cross86.mem_observe_len != reference.mem_observe_len {
        mismatches.push(Mismatch::MemoryObserveLen {
            cross86: cross86.mem_observe_len,
            reference: reference.mem_observe_len,
        });
    }
    let observed_len = usize::max(
        requested_mem_len,
        usize::max(
            cross86.mem_observe_len as usize,
            reference.mem_observe_len as usize,
        ),
    );
    for i in 0..observed_len {
        if cross86.mem_out[i] != reference.mem_out[i] {
            mismatches.push(Mismatch::Memory {
                offset: i,
                cross86: cross86.mem_out[i],
                reference: reference.mem_out[i],
            });
        }
    }
}

fn compare_stack(cross86: &TestResponse, reference: &TestResponse, mismatches: &mut Vec<Mismatch>) {
    let mut count = 0;
    for i in 0..STACK_WINDOW_SIZE {
        if cross86.stack_out[i] != reference.stack_out[i] {
            mismatches.push(Mismatch::Memory {
                offset: i,
                cross86: cross86.stack_out[i],
                reference: reference.stack_out[i],
            });
            count += 1;
            if count >= 16 {
                break;
            }
        }
    }
}

fn build_fault_mismatch(
    guest_mode: GuestMode,
    cross86: &TestResponse,
    reference: &TestResponse,
) -> Mismatch {
    Mismatch::Fault {
        cross86_faulted: cross86.faulted,
        reference_faulted: reference.faulted,
        cross86_signal: cross86.fault_signal,
        reference_signal: reference.fault_signal,
        cross86_trap: cross86.fault_trap,
        cross86_si_code: cross86.fault_si_code,
        reference_si_code: reference.fault_si_code,
        cross86_offset: fault_offset(guest_mode, cross86),
        reference_offset: fault_offset(guest_mode, reference),
        cross86_addr: cross86.fault_addr,
        reference_addr: reference.fault_addr,
    }
}

fn fault_offset(guest_mode: GuestMode, response: &TestResponse) -> u64 {
    const BASE_X64: u64 = 0x5000_2000_0000;
    const BASE_X86: u64 = 0x0020_0000;
    let base = match guest_mode {
        GuestMode::X86_64 => BASE_X64,
        GuestMode::X86 => BASE_X86,
    };
    response.fault_rip.saturating_sub(base)
}

fn should_compare_fault_addr(cross86: &TestResponse, reference: &TestResponse) -> bool {
    matches!(cross86.fault_signal, SIGSEGV | SIGBUS)
        && matches!(reference.fault_signal, SIGSEGV | SIGBUS)
        // The reference reports fault_addr=0 when the kernel delivers the fault
        // without a usable si_addr (e.g. SI_KERNEL); cross86 computes the
        // effective address itself, so there is no ground truth to validate
        // against — skip the comparison instead of flagging a false mismatch
        // (which otherwise floods --faults runs and drowns real fault bugs).
        && reference.fault_addr != 0
}

fn fault_addr_matches(
    guest_mode: GuestMode,
    cross86: &TestResponse,
    reference: &TestResponse,
) -> bool {
    if fault_addr_key(guest_mode, cross86.fault_addr)
        == fault_addr_key(guest_mode, reference.fault_addr)
    {
        return true;
    }

    // Some x86 providers surface certain far-return / stack faults as an
    // offset within the fixed crosscheck stack window instead of the full guest
    // linear address. Re-expand that stack-relative form before comparing so
    // we still catch real address mismatches while tolerating provider quirks.
    match guest_mode {
        GuestMode::X86_64 => {
            let stack_size = TEST_STACK_SIZE as u64;
            if reference.fault_addr <= stack_size
                && cross86.fault_addr >= TEST_STACK_BASE_X64
                && cross86.fault_addr <= TEST_STACK_BASE_X64 + stack_size
                && TEST_STACK_BASE_X64 + reference.fault_addr == cross86.fault_addr
            {
                return true;
            }
            false
        }
        GuestMode::X86 => false,
    }
}

fn fault_addr_key(guest_mode: GuestMode, fault_addr: u64) -> u64 {
    match guest_mode {
        GuestMode::X86_64 => canonicalize_x64_linear_addr(fault_addr),
        GuestMode::X86 => fault_addr,
    }
}

fn canonicalize_x64_linear_addr(addr: u64) -> u64 {
    let low48 = addr & ((1_u64 << 48) - 1);
    if (low48 & (1_u64 << 47)) != 0 {
        low48 | (!0_u64 << 48)
    } else {
        low48
    }
}

fn fmt_bytes_hex(bytes: &[u8]) -> String {
    use core::fmt::Write as _;

    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

impl core::fmt::Display for Mismatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Mismatch::Gpr {
                name,
                cross86,
                reference,
                ..
            } => {
                write!(f, "{name}: cross86={cross86:#018x} ref={reference:#018x}")
            }
            Mismatch::Rflags {
                flag_name,
                cross86,
                reference,
            } => {
                write!(f, "{flag_name}: cross86={cross86} ref={reference}")
            }
            Mismatch::Mxcsr { cross86, reference } => {
                write!(f, "mxcsr: cross86={cross86:#010x} ref={reference:#010x}")
            }
            Mismatch::FpStatus { cross86, reference } => {
                write!(f, "fp_status: cross86={cross86:#06x} ref={reference:#06x}")
            }
            Mismatch::FpControl { cross86, reference } => {
                write!(f, "fp_control: cross86={cross86:#06x} ref={reference:#06x}")
            }
            Mismatch::X87Top { cross86, reference } => {
                write!(f, "x87_top: cross86={cross86:#04x} ref={reference:#04x}")
            }
            Mismatch::X87Tag { cross86, reference } => {
                write!(f, "x87_tag: cross86={cross86:#04x} ref={reference:#04x}")
            }
            Mismatch::X87Stack {
                slot,
                cross86,
                reference,
            } => {
                write!(
                    f,
                    "x87_stack[{slot}]: cross86={cross86:#018x} ref={reference:#018x}"
                )
            }
            Mismatch::SegmentBase {
                name,
                cross86,
                reference,
            } => {
                write!(f, "{name}: cross86={cross86:#018x} ref={reference:#018x}")
            }
            Mismatch::Xmm {
                index,
                cross86,
                reference,
            } => {
                write!(
                    f,
                    "xmm{index}: cross86={} ref={}",
                    fmt_bytes_hex(cross86),
                    fmt_bytes_hex(reference)
                )
            }
            Mismatch::YmmHi {
                index,
                cross86,
                reference,
            } => {
                write!(
                    f,
                    "ymm{index}.hi: cross86={} ref={}",
                    fmt_bytes_hex(cross86),
                    fmt_bytes_hex(reference)
                )
            }
            Mismatch::Fault {
                cross86_faulted,
                reference_faulted,
                cross86_signal,
                reference_signal,
                cross86_trap,
                cross86_si_code,
                reference_si_code,
                cross86_offset,
                reference_offset,
                cross86_addr,
                reference_addr,
            } => {
                write!(
                    f,
                    "fault: cross86={cross86_faulted}(sig={cross86_signal},trap={cross86_trap},si={cross86_si_code},off={cross86_offset:#x},addr={cross86_addr:#x}) ref={reference_faulted}(sig={reference_signal},si={reference_si_code},off={reference_offset:#x},addr={reference_addr:#x})"
                )
            }
            Mismatch::FinalRip { cross86, reference } => {
                write!(f, "final_rip: cross86={cross86:#x} ref={reference:#x}")
            }
            Mismatch::MemoryObserveLen { cross86, reference } => {
                write!(
                    f,
                    "mem_observe_len: cross86={cross86:#x} ref={reference:#x}"
                )
            }
            Mismatch::Memory {
                offset,
                cross86,
                reference,
            } => {
                write!(
                    f,
                    "mem[{offset:#x}]: cross86={cross86:#04x} ref={reference:#04x}"
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Code, Instruction, RflagsBits};

    const SIGFPE: u8 = 8;
    const ALL_TRACKED_RFLAG_BITS: u32 = RflagsBits::CF
        | RflagsBits::PF
        | RflagsBits::AF
        | RflagsBits::ZF
        | RflagsBits::SF
        | RflagsBits::DF
        | RflagsBits::OF
        | RflagsBits::IF
        | RflagsBits::AC;

    fn rflags_bits_to_mask(bits: u32) -> u64 {
        let mut mask: u64 = 0;
        if bits & RflagsBits::CF != 0 {
            mask |= CF;
        }
        if bits & RflagsBits::PF != 0 {
            mask |= PF;
        }
        if bits & RflagsBits::AF != 0 {
            mask |= AF;
        }
        if bits & RflagsBits::ZF != 0 {
            mask |= ZF;
        }
        if bits & RflagsBits::SF != 0 {
            mask |= SF;
        }
        if bits & RflagsBits::DF != 0 {
            mask |= DF;
        }
        if bits & RflagsBits::OF != 0 {
            mask |= OF;
        }
        if bits & RflagsBits::IF != 0 {
            mask |= IF;
        }
        if bits & RflagsBits::AC != 0 {
            mask |= AC;
        }
        mask
    }

    #[test]
    fn final_undefined_mask_tracks_last_writer() {
        let program = [
            Instruction::with2(
                Code::Test_rm64_r64,
                iced_x86::Register::RAX,
                iced_x86::Register::RBX,
            )
            .expect("test encodes"),
            Instruction::with1(Code::Sete_rm8, iced_x86::Register::CL).expect("sete encodes"),
        ];
        let mut tainted: u32 = 0;
        for inst in &program {
            let modified = inst.rflags_modified() & ALL_TRACKED_RFLAG_BITS;
            let undefined = inst.rflags_undefined() & ALL_TRACKED_RFLAG_BITS;
            tainted = (tainted & !modified) | undefined;
        }
        assert_eq!(rflags_bits_to_mask(tainted), AF);
    }

    #[test]
    fn compare_reports_df_if_ac_mismatches() {
        let left = TestResponse {
            rflags: DF | IF | ID | IOPL1,
            ..TestResponse::default()
        };
        let right = TestResponse {
            rflags: AC | RF | VIF,
            ..TestResponse::default()
        };
        let mismatches = compare(GuestMode::X86_64, &left, &right, 0, 0, 0);
        for name in ["DF", "IF", "AC", "ID", "IOPL1", "RF", "VIF"] {
            assert!(mismatches.iter().any(|m| matches!(
                m,
                Mismatch::Rflags {
                    flag_name,
                    ..
                } if *flag_name == name
            )));
        }
    }

    #[test]
    fn fault_mismatch_checks_signal_and_offset() {
        let left = TestResponse {
            faulted: true,
            fault_signal: SIGFPE,
            fault_rip: 0x5000_2000_0008,
            ..TestResponse::default()
        };
        let right = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_rip: 0x5000_2000_0004,
            ..TestResponse::default()
        };
        let mismatches = compare(GuestMode::X86_64, &left, &right, 0, 0, 0);
        assert_eq!(mismatches.len(), 1);
        match &mismatches[0] {
            Mismatch::Fault {
                cross86_signal,
                reference_signal,
                cross86_offset,
                reference_offset,
                ..
            } => {
                assert_eq!((*cross86_signal, *reference_signal), (SIGFPE, SIGSEGV));
                assert_eq!((*cross86_offset, *reference_offset), (0x8, 0x4));
            }
            other => panic!("expected fault mismatch, got {other:?}"),
        }
    }

    #[test]
    fn x86_fault_offsets_use_legacy_code_base() {
        let left = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_rip: 0x0020_0008,
            ..TestResponse::default()
        };
        let right = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_rip: 0x0020_0004,
            ..TestResponse::default()
        };

        let mismatches = compare(GuestMode::X86, &left, &right, 0, 0, 0);
        assert_eq!(mismatches.len(), 1);
        match &mismatches[0] {
            Mismatch::Fault {
                cross86_offset,
                reference_offset,
                ..
            } => {
                assert_eq!((*cross86_offset, *reference_offset), (0x8, 0x4));
            }
            other => panic!("expected fault mismatch, got {other:?}"),
        }
    }

    #[test]
    fn x86_compare_masks_to_legacy_widths() {
        let left = TestResponse {
            gpr: [
                0xffff_ffff_0000_0001,
                2,
                3,
                4,
                0xffff_ffff_0000_0005,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                16,
            ],
            final_rip: 0xffff_ffff_0020_0004,
            ..TestResponse::default()
        };
        let right = TestResponse {
            gpr: [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                0xdead_beef_dead_beef,
                0xabad_1dea_abad_1dea,
                11,
                12,
                13,
                14,
                15,
                16,
            ],
            final_rip: 0x0020_0004,
            ..TestResponse::default()
        };

        let mismatches = compare(GuestMode::X86, &left, &right, 0, 0, 0);
        assert!(
            mismatches.is_empty(),
            "unexpected mismatches: {mismatches:?}"
        );
    }

    #[test]
    fn faulted_cases_still_compare_retired_state() {
        let left = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_rip: 0x5000_2000_0008,
            final_rip: 0x5000_2000_0008,
            gpr: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            mem_out: {
                let mut mem = [0u8; crate::state::MAX_MEM_BYTES];
                mem[0] = 0xaa;
                mem
            },
            ..TestResponse::default()
        };
        let right = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_rip: 0x5000_2000_0008,
            final_rip: 0x5000_2000_0004,
            gpr: [1, 99, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            mem_out: {
                let mut mem = [0u8; crate::state::MAX_MEM_BYTES];
                mem[0] = 0xbb;
                mem
            },
            ..TestResponse::default()
        };

        let mismatches = compare(GuestMode::X86_64, &left, &right, 0, 0, 1);
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, Mismatch::Gpr { index: 1, .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, Mismatch::Memory { offset: 0, .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, Mismatch::FinalRip { .. }))
        );
    }

    #[test]
    fn faulted_cases_ignore_rf_artifact() {
        let left = TestResponse {
            faulted: true,
            fault_signal: 8,
            fault_rip: 0x5000_2000_0000,
            rflags: 0x246,
            ..TestResponse::default()
        };
        let right = TestResponse {
            faulted: true,
            fault_signal: 8,
            fault_rip: 0x5000_2000_0000,
            rflags: 0x1_0246,
            ..TestResponse::default()
        };

        let mismatches = compare(GuestMode::X86_64, &left, &right, 0, 0, 0);
        assert!(
            mismatches.is_empty(),
            "unexpected mismatches: {mismatches:?}"
        );
    }

    #[test]
    fn fault_addr_is_canonicalized_from_stack_window_offset() {
        let left = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_trap: 14,
            fault_si_code: 1,
            fault_rip: 0x5000_2000_0008,
            fault_addr: 0x5000_0001_0000,
            ..TestResponse::default()
        };
        let right = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_si_code: 1,
            fault_rip: 0x5000_2000_0008,
            fault_addr: 0x1_0000,
            ..TestResponse::default()
        };

        let mismatches = compare(GuestMode::X86_64, &left, &right, 0, 0, 0);
        assert!(
            mismatches.is_empty(),
            "unexpected mismatches: {mismatches:?}"
        );
    }

    #[test]
    fn fault_addr_is_still_compared_for_unrelated_addresses() {
        let left = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_trap: 14,
            fault_si_code: 1,
            fault_rip: 0x5000_2000_0008,
            fault_addr: 0x5000_1000_1000,
            ..TestResponse::default()
        };
        let right = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_si_code: 1,
            fault_rip: 0x5000_2000_0008,
            fault_addr: 0x5000_1000_2000,
            ..TestResponse::default()
        };

        let mismatches = compare(GuestMode::X86_64, &left, &right, 0, 0, 0);
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, Mismatch::Fault { .. }))
        );
    }

    #[test]
    fn fault_addr_tolerates_equivalent_x64_canonical_forms() {
        let left = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_trap: 14,
            fault_si_code: 128,
            fault_rip: 0x5000_2000_0004,
            fault_addr: 0xffaabc47_5da384c0,
            ..TestResponse::default()
        };
        let right = TestResponse {
            faulted: true,
            fault_signal: SIGSEGV,
            fault_trap: 14,
            fault_si_code: 1,
            fault_rip: 0x5000_2000_0004,
            fault_addr: 0xfaaabc47_5da384c0,
            ..TestResponse::default()
        };

        let mismatches = compare(GuestMode::X86_64, &left, &right, 0, 0, 0);
        assert!(
            !mismatches
                .iter()
                .any(|m| matches!(m, Mismatch::Fault { .. })),
            "unexpected mismatches: {mismatches:?}"
        );
    }

    #[test]
    fn compare_reports_mxcsr_mismatch() {
        let left = TestResponse {
            mxcsr: 0x0000_1f80,
            ..TestResponse::default()
        };
        let right = TestResponse {
            mxcsr: 0x0000_9fc0,
            ..TestResponse::default()
        };

        let mismatches = compare(GuestMode::X86_64, &left, &right, 0, 0, 0);
        assert!(matches!(mismatches.as_slice(), [Mismatch::Mxcsr { .. }]));
    }

    #[test]
    fn compare_reports_each_mxcsr_exception_flag() {
        let left = TestResponse {
            mxcsr: 0x0000_1f80,
            ..TestResponse::default()
        };
        for bit in 0..6 {
            let right = TestResponse {
                mxcsr: left.mxcsr | (1 << bit),
                ..TestResponse::default()
            };
            let mismatches = compare(GuestMode::X86_64, &left, &right, 0, 0, 0);
            assert!(matches!(mismatches.as_slice(), [Mismatch::Mxcsr { .. }]));
        }
    }

    #[test]
    fn compare_reports_x87_state_mismatches() {
        let left = TestResponse {
            fp_status: 0xa55a,
            fp_control: 0x127f,
            ..TestResponse::default()
        };
        let right = TestResponse {
            fp_status: 0x5aa5,
            fp_control: 0x037f,
            ..TestResponse::default()
        };

        let mismatches = compare(GuestMode::X86_64, &left, &right, 0, 0, 0);
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, Mismatch::FpStatus { .. }))
        );
        assert!(
            mismatches
                .iter()
                .any(|m| matches!(m, Mismatch::FpControl { .. }))
        );
    }

    #[test]
    fn x86_compare_checks_legacy_ymm_upper_halves_only() {
        let mut left = TestResponse::default();
        let mut right = TestResponse::default();
        left.ymm_hi[7][0] = 1;
        right.ymm_hi[7][0] = 2;
        left.ymm_hi[8][0] = 3;

        let mismatches = compare(GuestMode::X86, &left, &right, 0, 0, 0);
        assert_eq!(mismatches.len(), 1);
        assert!(matches!(mismatches[0], Mismatch::YmmHi { index: 7, .. }));
    }
}
