use std::collections::BTreeSet;

use iced_x86::{Code, Encoder, Instruction, Register};
use rand::Rng;
use runtime::frontend::GuestMode;

use super::{
    BuildOptions, CaseKind, GeneratedCase, MemorySetup, build_case, decode_program_for_mode,
    guest_encode_bits, guest_encode_rip, guest_inspect_rip, guest_pointer_bytes, guest_rsp,
    load_guest_addr, random_flag_preserving_inst, random_flag_preserving_inst_x86,
    refresh_stack_init, rflags_bits_to_mask, write_stack_bytes,
};

const MARKER_IMM_X64: i64 = 0x1357_9bdf_2468_ace0_u64 as i64;
const MARKER_IMM_X86: u32 = 0x2468_ace0;
const CALL_RET_CLEANUP: u16 = 8;

const JCC_CODES_X64: &[Code] = &[
    Code::Jo_rel8_64,
    Code::Jno_rel8_64,
    Code::Jb_rel8_64,
    Code::Jae_rel8_64,
    Code::Je_rel8_64,
    Code::Jne_rel8_64,
    Code::Jbe_rel8_64,
    Code::Ja_rel8_64,
    Code::Js_rel8_64,
    Code::Jns_rel8_64,
    Code::Jp_rel8_64,
    Code::Jnp_rel8_64,
    Code::Jl_rel8_64,
    Code::Jge_rel8_64,
    Code::Jle_rel8_64,
    Code::Jg_rel8_64,
    Code::Jo_rel32_64,
    Code::Jno_rel32_64,
    Code::Jb_rel32_64,
    Code::Jae_rel32_64,
    Code::Je_rel32_64,
    Code::Jne_rel32_64,
    Code::Jbe_rel32_64,
    Code::Ja_rel32_64,
    Code::Js_rel32_64,
    Code::Jns_rel32_64,
    Code::Jp_rel32_64,
    Code::Jnp_rel32_64,
    Code::Jl_rel32_64,
    Code::Jge_rel32_64,
    Code::Jle_rel32_64,
    Code::Jg_rel32_64,
];

const JCC_CODES_X86: &[Code] = &[
    Code::Jo_rel8_32,
    Code::Jno_rel8_32,
    Code::Jb_rel8_32,
    Code::Jae_rel8_32,
    Code::Je_rel8_32,
    Code::Jne_rel8_32,
    Code::Jbe_rel8_32,
    Code::Ja_rel8_32,
    Code::Js_rel8_32,
    Code::Jns_rel8_32,
    Code::Jp_rel8_32,
    Code::Jnp_rel8_32,
    Code::Jl_rel8_32,
    Code::Jge_rel8_32,
    Code::Jle_rel8_32,
    Code::Jg_rel8_32,
    Code::Jo_rel32_32,
    Code::Jno_rel32_32,
    Code::Jb_rel32_32,
    Code::Jae_rel32_32,
    Code::Je_rel32_32,
    Code::Jne_rel32_32,
    Code::Jbe_rel32_32,
    Code::Ja_rel32_32,
    Code::Js_rel32_32,
    Code::Jns_rel32_32,
    Code::Jp_rel32_32,
    Code::Jnp_rel32_32,
    Code::Jl_rel32_32,
    Code::Jge_rel32_32,
    Code::Jle_rel32_32,
    Code::Jg_rel32_32,
];

const LOOP_CODES_X64: &[Code] = &[
    Code::Loopne_rel8_64_ECX,
    Code::Loopne_rel8_64_RCX,
    Code::Loope_rel8_64_ECX,
    Code::Loope_rel8_64_RCX,
    Code::Loop_rel8_64_ECX,
    Code::Loop_rel8_64_RCX,
    Code::Jecxz_rel8_64,
    Code::Jrcxz_rel8_64,
];

const LOOP_CODES_X86: &[Code] = &[
    Code::Loopne_rel8_32_ECX,
    Code::Loope_rel8_32_ECX,
    Code::Loop_rel8_32_ECX,
    Code::Jecxz_rel8_32,
];

const DIRECT_JUMP_CODES_X64: &[Code] = &[Code::Jmp_rel32_64, Code::Jmp_rel8_64];
const DIRECT_JUMP_CODES_X86: &[Code] = &[Code::Jmp_rel32_32, Code::Jmp_rel8_32];

const INDIRECT_JUMP_CODES_X64: &[Code] = &[Code::Jmp_rm64];
const INDIRECT_JUMP_CODES_X86: &[Code] = &[Code::Jmp_rm32];

const DIRECT_CALL_CODES_X64: &[Code] = &[Code::Call_rel32_64];
const DIRECT_CALL_CODES_X86: &[Code] = &[Code::Call_rel32_32];

const INDIRECT_CALL_CODES_X64: &[Code] = &[Code::Call_rm64];
const INDIRECT_CALL_CODES_X86: &[Code] = &[Code::Call_rm32];

const RETURN_CODES_X64: &[Code] = &[
    Code::Retnq_imm16,
    Code::Retnq,
    Code::Retnw_imm16,
    Code::Retnw,
    Code::Retfw_imm16,
    Code::Retfd_imm16,
    Code::Retfq_imm16,
    Code::Retfw,
    Code::Retfd,
    Code::Retfq,
];

const RETURN_CODES_X86: &[Code] = &[Code::Retnd_imm16, Code::Retnd];

const TRAP_CODES_X64: &[Code] = &[
    Code::Int3,
    Code::Int_imm8,
    Code::Ud2,
    Code::Ud1_r16_rm16,
    Code::Ud1_r32_rm32,
    Code::Ud1_r64_rm64,
    Code::Ud0_r16_rm16,
    Code::Ud0_r32_rm32,
    Code::Ud0_r64_rm64,
];

const TRAP_CODES_X86: &[Code] = &[
    Code::Int3,
    Code::Int_imm8,
    Code::Ud2,
    Code::Ud1_r16_rm16,
    Code::Ud1_r32_rm32,
    Code::Ud0_r16_rm16,
    Code::Ud0_r32_rm32,
];

#[derive(Clone, Copy, Eq, PartialEq)]
enum TargetMode {
    FullWidth,
    Mask16,
}

#[derive(Clone, Copy)]
enum CounterMode {
    Ecx,
    Rcx,
}

#[derive(Clone, Copy)]
enum LoopKind {
    Loop,
    Loope,
    Loopne,
    Jecxz,
    Jrcxz,
}

#[derive(Clone, Copy)]
enum ReturnMode {
    Near,
    Trap,
}

#[derive(Clone, Copy)]
struct ReturnSpec {
    extra: u16,
    target_mode: TargetMode,
    mode: ReturnMode,
}

fn jcc_codes(guest_mode: GuestMode) -> &'static [Code] {
    match guest_mode {
        GuestMode::X86_64 => JCC_CODES_X64,
        GuestMode::X86 => JCC_CODES_X86,
    }
}

fn loop_codes(guest_mode: GuestMode) -> &'static [Code] {
    match guest_mode {
        GuestMode::X86_64 => LOOP_CODES_X64,
        GuestMode::X86 => LOOP_CODES_X86,
    }
}

fn direct_jump_codes(guest_mode: GuestMode) -> &'static [Code] {
    match guest_mode {
        GuestMode::X86_64 => DIRECT_JUMP_CODES_X64,
        GuestMode::X86 => DIRECT_JUMP_CODES_X86,
    }
}

fn indirect_jump_codes(guest_mode: GuestMode) -> &'static [Code] {
    match guest_mode {
        GuestMode::X86_64 => INDIRECT_JUMP_CODES_X64,
        GuestMode::X86 => INDIRECT_JUMP_CODES_X86,
    }
}

fn direct_call_codes(guest_mode: GuestMode) -> &'static [Code] {
    match guest_mode {
        GuestMode::X86_64 => DIRECT_CALL_CODES_X64,
        GuestMode::X86 => DIRECT_CALL_CODES_X86,
    }
}

fn indirect_call_codes(guest_mode: GuestMode) -> &'static [Code] {
    match guest_mode {
        GuestMode::X86_64 => INDIRECT_CALL_CODES_X64,
        GuestMode::X86 => INDIRECT_CALL_CODES_X86,
    }
}

fn return_codes(guest_mode: GuestMode) -> &'static [Code] {
    match guest_mode {
        GuestMode::X86_64 => RETURN_CODES_X64,
        GuestMode::X86 => RETURN_CODES_X86,
    }
}

fn trap_codes(guest_mode: GuestMode) -> &'static [Code] {
    match guest_mode {
        GuestMode::X86_64 => TRAP_CODES_X64,
        GuestMode::X86 => TRAP_CODES_X86,
    }
}

pub(super) fn covered_codes() -> BTreeSet<Code> {
    [
        JCC_CODES_X64,
        JCC_CODES_X86,
        LOOP_CODES_X64,
        LOOP_CODES_X86,
        DIRECT_JUMP_CODES_X64,
        DIRECT_JUMP_CODES_X86,
        INDIRECT_JUMP_CODES_X64,
        INDIRECT_JUMP_CODES_X86,
        DIRECT_CALL_CODES_X64,
        DIRECT_CALL_CODES_X86,
        INDIRECT_CALL_CODES_X64,
        INDIRECT_CALL_CODES_X86,
        RETURN_CODES_X64,
        RETURN_CODES_X86,
        TRAP_CODES_X64,
        TRAP_CODES_X86,
    ]
    .into_iter()
    .flatten()
    .copied()
    .collect()
}

pub(super) fn sample_instructions_for_inspect(code: Code) -> Option<Vec<Instruction>> {
    let guest_mode = if JCC_CODES_X64.contains(&code)
        || LOOP_CODES_X64.contains(&code)
        || DIRECT_JUMP_CODES_X64.contains(&code)
        || INDIRECT_JUMP_CODES_X64.contains(&code)
        || DIRECT_CALL_CODES_X64.contains(&code)
        || INDIRECT_CALL_CODES_X64.contains(&code)
        || RETURN_CODES_X64.contains(&code)
        || TRAP_CODES_X64.contains(&code)
    {
        GuestMode::X86_64
    } else if JCC_CODES_X86.contains(&code)
        || LOOP_CODES_X86.contains(&code)
        || DIRECT_JUMP_CODES_X86.contains(&code)
        || INDIRECT_JUMP_CODES_X86.contains(&code)
        || DIRECT_CALL_CODES_X86.contains(&code)
        || INDIRECT_CALL_CODES_X86.contains(&code)
        || RETURN_CODES_X86.contains(&code)
        || TRAP_CODES_X86.contains(&code)
    {
        GuestMode::X86
    } else {
        return None;
    };

    if jcc_codes(guest_mode).contains(&code) || loop_codes(guest_mode).contains(&code) {
        return Instruction::with_branch(code, guest_inspect_rip(guest_mode))
            .ok()
            .map(|inst| vec![inst]);
    }
    if direct_jump_codes(guest_mode).contains(&code)
        || direct_call_codes(guest_mode).contains(&code)
    {
        return Instruction::with_branch(code, guest_inspect_rip(guest_mode))
            .ok()
            .map(|inst| vec![inst]);
    }
    if indirect_jump_codes(guest_mode).contains(&code)
        || indirect_call_codes(guest_mode).contains(&code)
    {
        let reg = indirect_target_register(code);
        return Instruction::with1(code, reg).ok().map(|inst| vec![inst]);
    }
    if return_codes(guest_mode).contains(&code) {
        return return_inst_for_code(code).map(|inst| vec![inst]);
    }
    if trap_codes(guest_mode).contains(&code) {
        return trap_inst(code).map(|inst| vec![inst]);
    }
    None
}

pub(super) fn generate_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let mut builders = Vec::new();
    if target_len >= 1 {
        builders.push(build_trap_case as fn(GuestMode, &mut _, usize) -> Option<GeneratedCase>);
        builders.push(build_return_case as fn(GuestMode, &mut _, usize) -> Option<GeneratedCase>);
    }
    if target_len >= 2 {
        builders
            .push(build_direct_jump_case as fn(GuestMode, &mut _, usize) -> Option<GeneratedCase>);
    }
    if target_len >= 3 {
        builders.push(build_jcc_case as fn(GuestMode, &mut _, usize) -> Option<GeneratedCase>);
        builders.push(build_loop_case as fn(GuestMode, &mut _, usize) -> Option<GeneratedCase>);
        builders.push(
            build_indirect_jump_case as fn(GuestMode, &mut _, usize) -> Option<GeneratedCase>,
        );
    }
    if target_len >= 4 {
        builders
            .push(build_direct_call_case as fn(GuestMode, &mut _, usize) -> Option<GeneratedCase>);
    }
    if target_len >= 5 {
        builders.push(
            build_indirect_call_case as fn(GuestMode, &mut _, usize) -> Option<GeneratedCase>,
        );
    }
    if builders.is_empty() {
        return None;
    }

    let builder = builders[rng.random_range(0..builders.len())];
    builder(guest_mode, rng, target_len)
}

pub(super) fn deterministic_case_for_code(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    code: Code,
) -> Option<GeneratedCase> {
    if jcc_codes(guest_mode).contains(&code) {
        return build_jcc_case_with_code(guest_mode, rng, 3, code);
    }
    if loop_codes(guest_mode).contains(&code) {
        return build_loop_case_with_code(guest_mode, rng, 3, code);
    }
    if direct_jump_codes(guest_mode).contains(&code) {
        return build_direct_jump_case_with_code(guest_mode, rng, 3, code);
    }
    if indirect_jump_codes(guest_mode).contains(&code) {
        return build_indirect_jump_case_with_code(guest_mode, rng, 4, code);
    }
    if direct_call_codes(guest_mode).contains(&code) {
        return build_direct_call_case_with_code(guest_mode, rng, 4, code);
    }
    if indirect_call_codes(guest_mode).contains(&code) {
        return build_indirect_call_case_with_code(guest_mode, rng, 5, code);
    }
    if return_codes(guest_mode).contains(&code) {
        return build_return_case_with_code(guest_mode, rng, 1, code);
    }
    if trap_codes(guest_mode).contains(&code) {
        return build_trap_case_with_code(guest_mode, rng, 1, code);
    }
    None
}

fn build_jcc_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let code = pick_code(rng, jcc_codes(guest_mode))?;
    build_jcc_case_with_code(guest_mode, rng, target_len, code)
}

fn build_jcc_case_with_code(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
    code: Code,
) -> Option<GeneratedCase> {
    let mut instructions = padding(guest_mode, rng, target_len.saturating_sub(4));
    // Insert a flag-producing instruction just before the jcc so PF/AF are
    // freshly defined by a translated instruction (not just the rflags seed).
    // If cross86 drops PF/AF across the multiblock frontier edge the jcc
    // creates, the final rflags comparison against the x86 oracle catches it.
    instructions.push(flag_producer_for_jcc(guest_mode, code)?);
    let branch_index = instructions.len();
    instructions.push(Instruction::with_branch(code, guest_encode_rip(guest_mode)).ok()?);
    instructions.push(marker_inst(guest_mode)?);
    instructions.push(nop_inst(guest_mode));
    let target_rip = instruction_rips(guest_mode, &instructions)?
        .last()
        .copied()?;
    instructions[branch_index] = Instruction::with_branch(code, target_rip).ok()?;

    let mut case = finalize_case(guest_mode, rng, instructions)?;
    // The flag producer defines all arithmetic flags, so the jcc reads from it
    // rather than the entry rflags seed. Keep the seed neutral.
    case.request.rflags = 0x202;
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn build_loop_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let code = pick_code(rng, loop_codes(guest_mode))?;
    build_loop_case_with_code(guest_mode, rng, target_len, code)
}

fn build_loop_case_with_code(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
    code: Code,
) -> Option<GeneratedCase> {
    let mut instructions = padding(guest_mode, rng, target_len.saturating_sub(3));
    let branch_index = instructions.len();
    instructions.push(Instruction::with_branch(code, guest_encode_rip(guest_mode)).ok()?);
    instructions.push(marker_inst(guest_mode)?);
    instructions.push(nop_inst(guest_mode));
    let target_rip = instruction_rips(guest_mode, &instructions)?
        .last()
        .copied()?;
    instructions[branch_index] = Instruction::with_branch(code, target_rip).ok()?;

    let mut case = finalize_case(guest_mode, rng, instructions)?;
    let (kind, counter_mode, taken_flags) = loop_spec(code);
    case.request.rflags = base_rflags(taken_flags);
    match kind {
        LoopKind::Loop | LoopKind::Loope | LoopKind::Loopne => match counter_mode {
            CounterMode::Ecx | CounterMode::Rcx => case.request.gpr[1] = 2,
        },
        LoopKind::Jecxz => {
            case.request.gpr[1] &= !0xffff_ffff;
        }
        LoopKind::Jrcxz => {
            case.request.gpr[1] = 0;
        }
    }
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn build_direct_jump_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let code = pick_code(rng, direct_jump_codes(guest_mode))?;
    build_direct_jump_case_with_code(guest_mode, rng, target_len, code)
}

fn build_direct_jump_case_with_code(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
    code: Code,
) -> Option<GeneratedCase> {
    let mut instructions = padding(guest_mode, rng, target_len.saturating_sub(3));
    let branch_index = instructions.len();
    instructions.push(Instruction::with_branch(code, guest_encode_rip(guest_mode)).ok()?);
    instructions.push(marker_inst(guest_mode)?);
    instructions.push(nop_inst(guest_mode));
    let target_rip = instruction_rips(guest_mode, &instructions)?
        .last()
        .copied()?;
    instructions[branch_index] = Instruction::with_branch(code, target_rip).ok()?;
    finalize_case(guest_mode, rng, instructions)
}

fn build_indirect_jump_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let code = pick_code(rng, indirect_jump_codes(guest_mode))?;
    build_indirect_jump_case_with_code(guest_mode, rng, target_len, code)
}

fn build_indirect_jump_case_with_code(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
    code: Code,
) -> Option<GeneratedCase> {
    let target_reg = indirect_target_register(code);
    let load_reg = indirect_load_register(code);
    let mut instructions = padding(guest_mode, rng, target_len.saturating_sub(4));
    let mov_index = instructions.len();
    instructions.push(load_guest_addr(guest_mode, load_reg, 0)?);
    instructions.push(Instruction::with1(code, target_reg).ok()?);
    instructions.push(marker_inst(guest_mode)?);
    instructions.push(nop_inst(guest_mode));
    let target_rip = instruction_rips(guest_mode, &instructions)?
        .last()
        .copied()?;
    instructions[mov_index] = load_guest_addr(guest_mode, load_reg, target_rip)?;

    finalize_case(guest_mode, rng, instructions)
}

fn build_direct_call_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let code = pick_code(rng, direct_call_codes(guest_mode))?;
    build_direct_call_case_with_code(guest_mode, rng, target_len, code)
}

fn build_direct_call_case_with_code(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
    code: Code,
) -> Option<GeneratedCase> {
    let mut instructions = padding(guest_mode, rng, target_len.saturating_sub(4));
    let call_index = instructions.len();
    instructions.push(Instruction::with_branch(code, guest_encode_rip(guest_mode)).ok()?);
    let end_jump_index = instructions.len();
    instructions.push(
        Instruction::with_branch(end_jump_code(guest_mode), guest_encode_rip(guest_mode)).ok()?,
    );
    instructions.push(return_inst(guest_mode, call_target_mode(code))?);
    instructions.push(nop_inst(guest_mode));

    let rips = instruction_rips(guest_mode, &instructions)?;
    let callee_rip = rips[rips.len() - 2];
    let end_rip = rips[rips.len() - 1];
    instructions[call_index] = Instruction::with_branch(code, callee_rip).ok()?;
    instructions[end_jump_index] =
        Instruction::with_branch(end_jump_code(guest_mode), end_rip).ok()?;

    let mut case = finalize_case(guest_mode, rng, instructions)?;
    if call_target_mode(code) == TargetMode::Mask16 {
        refresh_stack_init(&mut case.request);
    }
    Some(case)
}

fn build_indirect_call_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let code = pick_code(rng, indirect_call_codes(guest_mode))?;
    build_indirect_call_case_with_code(guest_mode, rng, target_len, code)
}

fn build_indirect_call_case_with_code(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
    code: Code,
) -> Option<GeneratedCase> {
    let target_reg = indirect_target_register(code);
    let load_reg = indirect_load_register(code);
    let mut instructions = padding(guest_mode, rng, target_len.saturating_sub(5));
    let mov_index = instructions.len();
    instructions.push(load_guest_addr(guest_mode, load_reg, 0)?);
    instructions.push(Instruction::with1(code, target_reg).ok()?);
    let end_jump_index = instructions.len();
    instructions.push(
        Instruction::with_branch(end_jump_code(guest_mode), guest_encode_rip(guest_mode)).ok()?,
    );
    instructions.push(return_inst(guest_mode, call_target_mode_indirect(code))?);
    instructions.push(nop_inst(guest_mode));

    let rips = instruction_rips(guest_mode, &instructions)?;
    let callee_rip = rips[rips.len() - 2];
    let end_rip = rips[rips.len() - 1];
    instructions[mov_index] = load_guest_addr(guest_mode, load_reg, callee_rip)?;
    instructions[end_jump_index] =
        Instruction::with_branch(end_jump_code(guest_mode), end_rip).ok()?;

    finalize_case(guest_mode, rng, instructions)
}

fn build_return_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let code = pick_code(rng, return_codes(guest_mode))?;
    build_return_case_with_code(guest_mode, rng, target_len, code)
}

fn build_return_case_with_code(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
    code: Code,
) -> Option<GeneratedCase> {
    let spec = return_spec(guest_mode, code)?;
    let mut instructions = padding(guest_mode, rng, target_len.saturating_sub(1));
    instructions.push(return_inst_for_code(code)?);

    let encoded = encode_exact_instructions(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::ControlFlow,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )?;

    if matches!(spec.mode, ReturnMode::Trap) {
        return Some(case);
    }

    let pop_size = return_pop_size(guest_mode, spec.target_mode);
    let readable_slot = pop_size.max(guest_pointer_bytes(guest_mode) as u64);
    let initial_rsp = guest_rsp(guest_mode).checked_sub(readable_slot + spec.extra as u64)?;
    case.request.gpr[4] = initial_rsp;
    refresh_stack_init(&mut case.request);
    let target_rip = guest_encode_rip(guest_mode) + encoded.len() as u64;
    write_stack_bytes(
        &mut case.request,
        initial_rsp,
        &target_rip_bytes(guest_mode, spec.target_mode, target_rip),
    )?;
    Some(case)
}

fn build_trap_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
) -> Option<GeneratedCase> {
    let code = pick_code(rng, trap_codes(guest_mode))?;
    build_trap_case_with_code(guest_mode, rng, target_len, code)
}

fn build_trap_case_with_code(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    target_len: usize,
    code: Code,
) -> Option<GeneratedCase> {
    if let Some(mut encoded) = raw_trap_bytes(code) {
        let padding = padding(guest_mode, rng, target_len.saturating_sub(1));
        if !padding.is_empty() {
            let mut prefix = encode_exact_instructions(guest_mode, &padding)?;
            prefix.append(&mut encoded);
            encoded = prefix;
        }
        let decoded = decode_program_for_mode(guest_mode, &encoded)?;
        return build_case(
            rng,
            decoded,
            &encoded,
            CaseKind::ControlFlow,
            BuildOptions {
                guest_mode,
                memory_setup: MemorySetup::None,
                seed_frame_pointer: false,
            },
        );
    }

    let mut instructions = padding(guest_mode, rng, target_len.saturating_sub(1));
    instructions.push(trap_inst(code)?);
    finalize_case(guest_mode, rng, instructions)
}

fn raw_trap_bytes(code: Code) -> Option<Vec<u8>> {
    Some(match code {
        Code::Ud0_r16_rm16 => vec![0x66, 0x0F, 0xFF, 0xCE],
        Code::Ud0_r32_rm32 => vec![0x0F, 0xFF, 0xCE],
        Code::Ud0_r64_rm64 => vec![0x48, 0x0F, 0xFF, 0xCE],
        _ => return None,
    })
}

fn finalize_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    instructions: Vec<Instruction>,
) -> Option<GeneratedCase> {
    let encoded = encode_exact_instructions(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::ControlFlow,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )
}

fn padding(guest_mode: GuestMode, rng: &mut impl Rng, count: usize) -> Vec<Instruction> {
    let mut instructions = Vec::with_capacity(count);
    for _ in 0..count {
        instructions.push(match guest_mode {
            GuestMode::X86_64 => random_flag_preserving_inst(rng),
            GuestMode::X86 => random_flag_preserving_inst_x86(rng),
        });
    }
    instructions
}

fn marker_inst(guest_mode: GuestMode) -> Option<Instruction> {
    match guest_mode {
        GuestMode::X86_64 => {
            Instruction::with2(Code::Mov_r64_imm64, Register::R15, MARKER_IMM_X64).ok()
        }
        GuestMode::X86 => {
            Instruction::with2(Code::Mov_r32_imm32, Register::EDI, MARKER_IMM_X86).ok()
        }
    }
}

fn nop_inst(guest_mode: GuestMode) -> Instruction {
    match guest_mode {
        GuestMode::X86_64 => Instruction::with(Code::Nopq),
        GuestMode::X86 => Instruction::with(Code::Nopd),
    }
}

fn end_jump_code(guest_mode: GuestMode) -> Code {
    match guest_mode {
        GuestMode::X86_64 => Code::Jmp_rel8_64,
        GuestMode::X86 => Code::Jmp_rel8_32,
    }
}

fn pick_code(rng: &mut impl Rng, codes: &[Code]) -> Option<Code> {
    codes.get(rng.random_range(0..codes.len())).copied()
}

fn encode_exact_instructions(
    guest_mode: GuestMode,
    instructions: &[Instruction],
) -> Option<Vec<u8>> {
    let mut encoder = Encoder::new(guest_encode_bits(guest_mode));
    let mut rip = guest_encode_rip(guest_mode);
    for instruction in instructions {
        let len = encoder.encode(instruction, rip).ok()?;
        rip = rip.checked_add(len as u64)?;
    }
    Some(encoder.take_buffer())
}

fn instruction_rips(guest_mode: GuestMode, instructions: &[Instruction]) -> Option<Vec<u64>> {
    let mut rips = Vec::with_capacity(instructions.len());
    let mut rip = guest_encode_rip(guest_mode);
    for inst in instructions {
        rips.push(rip);
        let encoded = encode_single(guest_mode, inst, rip)?;
        rip = rip.checked_add(encoded.len() as u64)?;
    }
    Some(rips)
}

fn encode_single(guest_mode: GuestMode, inst: &Instruction, rip: u64) -> Option<Vec<u8>> {
    let mut encoder = Encoder::new(guest_encode_bits(guest_mode));
    encoder.encode(inst, rip).ok()?;
    Some(encoder.take_buffer())
}

/// Produce a flag-setting instruction whose result satisfies the given jcc
/// condition. Uses `cmp r8, imm8` (or `sub r8d, imm8` for overflow) — R8 is
/// seeded to `0x1122334455667788` by the default request, so the cmp result is
/// deterministic and defines all arithmetic flags including PF/AF.
///
/// The jcc then reads from this instruction's output (not the entry rflags seed)
/// so any PF/AF loss across the multiblock frontier edge is detectable by the
/// oracle comparison.
fn flag_producer_for_jcc(guest_mode: GuestMode, code: Code) -> Option<Instruction> {
    // R8 = 0x1122334455667788 (seeded). Pick cmp immediates so the flags match.
    // cmp r8, 0: result positive nonzero → CF=0 ZF=0 SF=0 OF=0 PF=parity(0x88)=1 AF=0
    // cmp r8, r8 (via sub r8,0 as cmp): result=0 → CF=0 ZF=1 SF=0 OF=0 PF=1 AF=0
    // sub r8d, 0x7F: wraps 0x55667788-0x7F=0x55667709 → SF=0 no overflow; for SF=1 use sub with large imm
    let (reg, imm): (Register, u32) = match guest_mode {
        GuestMode::X86_64 => match jcc_condition_class(code) {
            // ZF=1 needed (je/jbe/jle): cmp r8, r8 → use `test r8, 0` trick? no.
            // Simplest: `sub r9d, r9d` but that changes R9. Use `cmp r8b, 0x88`
            // R8 low byte = 0x88; cmp 0x88, 0x88 → ZF=1, CF=0, PF=1, AF=0, SF=0, OF=0
            CondClass::ZfSet => (Register::R8, 0x88),
            // ZF=0, CF=0 (jne/ja/jg/jge): cmp r8b, 0 → ZF=0 CF=0 SF=1(0x88 is neg as i8) PF=1 AF=0
            CondClass::ZfClear => (Register::R8, 0),
            // CF=1 (jb/jbe): cmp r8b, 0xFF → 0x88 < 0xFF → CF=1, ZF=0
            CondClass::CfSet => (Register::R8, 0xFF),
            // SF=1 (js/jl/jle): cmp r8b, 0 → 0x88 as signed is negative → SF=1
            CondClass::SfSet => (Register::R8, 0),
            // SF=0 (jns/jge/jg): cmp r8b, 0x88 → result=0 → SF=0
            CondClass::SfClear => (Register::R8, 0x88),
            // OF=1 (jo): sub r8b, 0x80 → 0x88 - 0x80 = 0x08, but signed: (-120) - (-128) = 8, OF=0. Hmm.
            // Use: mov al, 0x7F; add al, 1 → OF=1. But that changes RAX.
            // Simplest for jo: use `cmp r8b, 0x09` → 0x88 - 0x09 = 0x7F. signed: (-120)-9 = -129 → overflow! OF=1
            CondClass::OfSet => (Register::R8, 0x09),
            // OF=0 (jno): cmp r8b, 0 → no overflow → OF=0
            CondClass::OfClear => (Register::R8, 0),
            // PF=1 (jp): cmp r8b, 0 → result low byte = 0x88 = 10001000 → 2 ones → even → PF=1
            CondClass::PfSet => (Register::R8, 0),
            // PF=0 (jnp): cmp r8b, 0x01 → 0x88-0x01=0x87 = 10000111 → 4 ones → even → PF=1. Try 0x80: 0x88-0x80=0x08 = 00001000 → 1 one → odd → PF=0
            CondClass::PfClear => (Register::R8, 0x80),
        },
        GuestMode::X86 => match jcc_condition_class(code) {
            // In 32-bit mode R8 doesn't exist; use EDI (seeded to a nonzero value by the generator).
            // Default EDI seed is not guaranteed, so use a safe EAX-based approach.
            // Actually the x86 request seeds gpr[0]=RAX. Use `cmp al, imm8`.
            CondClass::ZfSet => (Register::EAX, 0), // cmp eax, eax equivalent not available; use test
            CondClass::ZfClear => (Register::EAX, 1),
            CondClass::CfSet => (Register::EAX, 0xFF),
            CondClass::SfSet => (Register::EAX, 0),
            CondClass::SfClear => (Register::EAX, 0),
            CondClass::OfSet => (Register::EAX, 0x09),
            CondClass::OfClear => (Register::EAX, 0),
            CondClass::PfSet => (Register::EAX, 0),
            CondClass::PfClear => (Register::EAX, 0x80),
        },
    };
    // Use `cmp reg8, imm8` to avoid modifying the register value.
    let reg8 = match reg {
        Register::R8 => Register::R8L,
        Register::EAX => Register::AL,
        _ => Register::R8L,
    };
    Instruction::with2(Code::Cmp_rm8_imm8, reg8, imm).ok()
}

#[derive(Clone, Copy)]
enum CondClass {
    ZfSet,
    ZfClear,
    CfSet,
    SfSet,
    SfClear,
    OfSet,
    OfClear,
    PfSet,
    PfClear,
}

fn jcc_condition_class(code: Code) -> CondClass {
    match code {
        Code::Je_rel8_32 | Code::Je_rel8_64 | Code::Je_rel32_32 | Code::Je_rel32_64 => {
            CondClass::ZfSet
        }
        Code::Jne_rel8_32 | Code::Jne_rel8_64 | Code::Jne_rel32_32 | Code::Jne_rel32_64 => {
            CondClass::ZfClear
        }
        Code::Jb_rel8_32 | Code::Jb_rel8_64 | Code::Jb_rel32_32 | Code::Jb_rel32_64 => {
            CondClass::CfSet
        }
        Code::Jbe_rel8_32 | Code::Jbe_rel8_64 | Code::Jbe_rel32_32 | Code::Jbe_rel32_64 => {
            CondClass::CfSet
        }
        Code::Jae_rel8_32 | Code::Jae_rel8_64 | Code::Jae_rel32_32 | Code::Jae_rel32_64 => {
            CondClass::ZfClear
        }
        Code::Ja_rel8_32 | Code::Ja_rel8_64 | Code::Ja_rel32_32 | Code::Ja_rel32_64 => {
            CondClass::ZfClear
        }
        Code::Js_rel8_32 | Code::Js_rel8_64 | Code::Js_rel32_32 | Code::Js_rel32_64 => {
            CondClass::SfSet
        }
        Code::Jns_rel8_32 | Code::Jns_rel8_64 | Code::Jns_rel32_32 | Code::Jns_rel32_64 => {
            CondClass::SfClear
        }
        Code::Jo_rel8_32 | Code::Jo_rel8_64 | Code::Jo_rel32_32 | Code::Jo_rel32_64 => {
            CondClass::OfSet
        }
        Code::Jno_rel8_32 | Code::Jno_rel8_64 | Code::Jno_rel32_32 | Code::Jno_rel32_64 => {
            CondClass::OfClear
        }
        Code::Jp_rel8_32 | Code::Jp_rel8_64 | Code::Jp_rel32_32 | Code::Jp_rel32_64 => {
            CondClass::PfSet
        }
        Code::Jnp_rel8_32 | Code::Jnp_rel8_64 | Code::Jnp_rel32_32 | Code::Jnp_rel32_64 => {
            CondClass::PfClear
        }
        Code::Jl_rel8_32 | Code::Jl_rel8_64 | Code::Jl_rel32_32 | Code::Jl_rel32_64 => {
            CondClass::SfSet
        }
        Code::Jge_rel8_32 | Code::Jge_rel8_64 | Code::Jge_rel32_32 | Code::Jge_rel32_64 => {
            CondClass::SfClear
        }
        Code::Jle_rel8_32 | Code::Jle_rel8_64 | Code::Jle_rel32_32 | Code::Jle_rel32_64 => {
            CondClass::ZfSet
        }
        Code::Jg_rel8_32 | Code::Jg_rel8_64 | Code::Jg_rel32_32 | Code::Jg_rel32_64 => {
            CondClass::ZfClear
        }
        _ => CondClass::ZfClear,
    }
}

fn loop_spec(code: Code) -> (LoopKind, CounterMode, u64) {
    match code {
        Code::Loopne_rel8_32_ECX | Code::Loopne_rel8_64_ECX => {
            (LoopKind::Loopne, CounterMode::Ecx, 0)
        }
        Code::Loopne_rel8_64_RCX => (LoopKind::Loopne, CounterMode::Rcx, 0),
        Code::Loope_rel8_32_ECX | Code::Loope_rel8_64_ECX => {
            (LoopKind::Loope, CounterMode::Ecx, 1 << 6)
        }
        Code::Loope_rel8_64_RCX => (LoopKind::Loope, CounterMode::Rcx, 1 << 6),
        Code::Loop_rel8_32_ECX | Code::Loop_rel8_64_ECX => (LoopKind::Loop, CounterMode::Ecx, 0),
        Code::Loop_rel8_64_RCX => (LoopKind::Loop, CounterMode::Rcx, 0),
        Code::Jecxz_rel8_32 | Code::Jecxz_rel8_64 => (LoopKind::Jecxz, CounterMode::Ecx, 0),
        Code::Jrcxz_rel8_64 => (LoopKind::Jrcxz, CounterMode::Rcx, 0),
        _ => (LoopKind::Loop, CounterMode::Ecx, 0),
    }
}

fn indirect_load_register(code: Code) -> Register {
    match code {
        Code::Jmp_rm32 | Code::Call_rm32 => Register::EDX,
        Code::Jmp_rm64 | Code::Call_rm64 => Register::R10,
        _ => Register::R10,
    }
}

fn indirect_target_register(code: Code) -> Register {
    match code {
        Code::Jmp_rm32 | Code::Call_rm32 => Register::EDX,
        Code::Jmp_rm64 | Code::Call_rm64 => Register::R10,
        _ => Register::R10,
    }
}

fn call_target_mode(code: Code) -> TargetMode {
    match code {
        Code::Call_rel32_32 | Code::Call_rel32_64 => TargetMode::FullWidth,
        _ => TargetMode::FullWidth,
    }
}

fn call_target_mode_indirect(code: Code) -> TargetMode {
    match code {
        Code::Call_rm32 | Code::Call_rm64 => TargetMode::FullWidth,
        _ => TargetMode::FullWidth,
    }
}

fn return_spec(guest_mode: GuestMode, code: Code) -> Option<ReturnSpec> {
    Some(match code {
        Code::Retnd | Code::Retnq => ReturnSpec {
            extra: 0,
            target_mode: TargetMode::FullWidth,
            mode: ReturnMode::Near,
        },
        Code::Retnd_imm16 | Code::Retnq_imm16 => ReturnSpec {
            extra: CALL_RET_CLEANUP,
            target_mode: TargetMode::FullWidth,
            mode: ReturnMode::Near,
        },
        Code::Retnw | Code::Retnw_imm16 => ReturnSpec {
            extra: if matches!(code, Code::Retnw_imm16) {
                CALL_RET_CLEANUP
            } else {
                0
            },
            target_mode: match guest_mode {
                GuestMode::X86_64 => TargetMode::FullWidth,
                GuestMode::X86 => TargetMode::Mask16,
            },
            mode: ReturnMode::Near,
        },
        Code::Retfw_imm16
        | Code::Retfd_imm16
        | Code::Retfq_imm16
        | Code::Retfw
        | Code::Retfd
        | Code::Retfq => ReturnSpec {
            extra: 0,
            target_mode: TargetMode::FullWidth,
            mode: ReturnMode::Trap,
        },
        _ => return None,
    })
}

fn return_inst(guest_mode: GuestMode, target_mode: TargetMode) -> Option<Instruction> {
    match (guest_mode, target_mode) {
        (GuestMode::X86_64, TargetMode::FullWidth) => Some(Instruction::with(Code::Retnq)),
        (GuestMode::X86, TargetMode::FullWidth) => Some(Instruction::with(Code::Retnd)),
        (_, TargetMode::Mask16) => Some(Instruction::with(Code::Retnw)),
    }
}

fn return_inst_for_code(code: Code) -> Option<Instruction> {
    match code {
        Code::Retnw_imm16 => Instruction::with1(Code::Retnw_imm16, CALL_RET_CLEANUP as i32).ok(),
        Code::Retnd_imm16 => Instruction::with1(Code::Retnd_imm16, CALL_RET_CLEANUP as i32).ok(),
        Code::Retnq_imm16 => Instruction::with1(Code::Retnq_imm16, CALL_RET_CLEANUP as i32).ok(),
        Code::Retfw_imm16 => Instruction::with1(Code::Retfw_imm16, CALL_RET_CLEANUP as i32).ok(),
        Code::Retfd_imm16 => Instruction::with1(Code::Retfd_imm16, CALL_RET_CLEANUP as i32).ok(),
        Code::Retfq_imm16 => Instruction::with1(Code::Retfq_imm16, CALL_RET_CLEANUP as i32).ok(),
        _ => Some(Instruction::with(code)),
    }
}

fn trap_inst(code: Code) -> Option<Instruction> {
    match code {
        Code::Int_imm8 => Instruction::with1(Code::Int_imm8, 1i32).ok(),
        Code::Ud1_r16_rm16 | Code::Ud0_r16_rm16 => {
            Instruction::with2(code, Register::AX, Register::CX).ok()
        }
        Code::Ud1_r32_rm32 | Code::Ud0_r32_rm32 => {
            Instruction::with2(code, Register::EAX, Register::ECX).ok()
        }
        Code::Ud1_r64_rm64 | Code::Ud0_r64_rm64 => {
            Instruction::with2(code, Register::RAX, Register::RCX).ok()
        }
        _ => Some(Instruction::with(code)),
    }
}

fn return_pop_size(guest_mode: GuestMode, target_mode: TargetMode) -> u64 {
    match target_mode {
        TargetMode::FullWidth => guest_pointer_bytes(guest_mode) as u64,
        TargetMode::Mask16 => 2,
    }
}

fn target_rip_bytes(guest_mode: GuestMode, target_mode: TargetMode, target_rip: u64) -> Vec<u8> {
    match target_mode {
        TargetMode::FullWidth => match guest_mode {
            GuestMode::X86_64 => target_rip.to_le_bytes().to_vec(),
            GuestMode::X86 => (target_rip as u32).to_le_bytes().to_vec(),
        },
        TargetMode::Mask16 => (target_rip as u16).to_le_bytes().to_vec(),
    }
}

fn base_rflags(dynamic_bits: u64) -> u64 {
    0x202 | dynamic_bits
}

/// Generate a multiblock diamond-shaped program that stresses frontier liveness:
///
/// ```text
///   cmp r8b, imm8           ; flag producer (all arith flags defined)
///   jcc taken_path          ; branch → creates frontier boundary
///   <fallthrough ops>       ; 1-2 flag-writing instructions
///   jmp merge               ; skip taken path
/// taken_path:
///   <taken ops>             ; 1-2 different flag-writing instructions
/// merge:
///   setcc/cmov/lahf         ; flag consumer reads PF/AF from whichever path
///   nop                       ; harness stops at code_end_rip
/// ```
///
/// Both paths produce flags. The merge-point consumer reads flags that must
/// survive across the frontier boundary and published-entry label. If liveness
/// drops PF/AF at any edge the oracle comparison catches the mismatch.
pub(super) fn generate_multiblock_case(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    _target_len: usize,
) -> Option<GeneratedCase> {
    let jcc_code = pick_code(rng, jcc_codes(guest_mode))?;
    let producer = flag_producer_for_jcc(guest_mode, jcc_code)?;

    let fallthrough_count = rng.random_range(1..=2);
    let taken_count = rng.random_range(1..=2);
    let fallthrough_ops = random_flag_writers(guest_mode, rng, fallthrough_count);
    let taken_ops = random_flag_writers(guest_mode, rng, taken_count);
    let consumer = random_flag_consumer_inst(guest_mode, rng);

    let placeholder_rip = guest_encode_rip(guest_mode);

    // Build: producer, jcc(placeholder), fallthrough..., jmp(placeholder), taken..., consumer, nop
    let mut instructions = Vec::with_capacity(8);
    instructions.push(producer);
    let jcc_idx = instructions.len();
    instructions.push(Instruction::with_branch(jcc_code, placeholder_rip).ok()?);
    instructions.extend_from_slice(&fallthrough_ops);
    let jmp_idx = instructions.len();
    instructions.push(Instruction::with_branch(end_jump_code(guest_mode), placeholder_rip).ok()?);
    let taken_start_idx = instructions.len();
    instructions.extend_from_slice(&taken_ops);
    let merge_idx = instructions.len();
    instructions.push(consumer);
    instructions.push(stop_inst(guest_mode));

    // Resolve branch targets using real encoded sizes.
    let rips = instruction_rips(guest_mode, &instructions)?;
    instructions[jcc_idx] = Instruction::with_branch(jcc_code, rips[taken_start_idx]).ok()?;
    instructions[jmp_idx] =
        Instruction::with_branch(end_jump_code(guest_mode), rips[merge_idx]).ok()?;

    // Re-compute rips after patching (branch encoding might change size).
    let rips = instruction_rips(guest_mode, &instructions)?;
    instructions[jcc_idx] = Instruction::with_branch(jcc_code, rips[taken_start_idx]).ok()?;
    instructions[jmp_idx] =
        Instruction::with_branch(end_jump_code(guest_mode), rips[merge_idx]).ok()?;

    let encoded = encode_exact_instructions(guest_mode, &instructions)?;
    let decoded = decode_program_for_mode(guest_mode, &encoded)?;
    let mut case = build_case(
        rng,
        decoded,
        &encoded,
        CaseKind::MultiBlock,
        BuildOptions {
            guest_mode,
            memory_setup: MemorySetup::None,
            seed_frame_pointer: false,
        },
    )?;
    case.undefined_flags_mask |= fallthrough_ops
        .last()
        .map_or(0, |inst| rflags_bits_to_mask(inst.rflags_undefined()));
    case.undefined_flags_mask |= taken_ops
        .last()
        .map_or(0, |inst| rflags_bits_to_mask(inst.rflags_undefined()));
    case.request.rflags = 0x202;
    refresh_stack_init(&mut case.request);
    Some(case)
}

fn random_flag_writers(
    guest_mode: GuestMode,
    rng: &mut impl Rng,
    count: usize,
) -> Vec<Instruction> {
    let mut ops = Vec::with_capacity(count);
    for _ in 0..count {
        ops.push(random_flag_writer(guest_mode, rng));
    }
    ops
}

fn random_flag_writer(guest_mode: GuestMode, rng: &mut impl Rng) -> Instruction {
    match guest_mode {
        GuestMode::X86_64 => random_flag_writer_x64(rng),
        GuestMode::X86 => random_flag_writer_x86(rng),
    }
}

fn random_flag_writer_x64(rng: &mut impl Rng) -> Instruction {
    let choices: &[(Code, Register, Register)] = &[
        (Code::Add_rm64_r64, Register::R9, Register::R10),
        (Code::Sub_rm64_r64, Register::R9, Register::R10),
        (Code::Xor_rm64_r64, Register::R9, Register::R10),
        (Code::And_rm64_r64, Register::R9, Register::R10),
        (Code::Or_rm64_r64, Register::R9, Register::R10),
        (Code::Inc_rm64, Register::R9, Register::R9),
        (Code::Dec_rm64, Register::R9, Register::R9),
        (Code::Neg_rm64, Register::R10, Register::R10),
    ];
    let &(code, r0, r1) = &choices[rng.random_range(0..choices.len())];
    if matches!(code, Code::Inc_rm64 | Code::Dec_rm64 | Code::Neg_rm64) {
        Instruction::with1(code, r0).unwrap_or_else(|_| Instruction::with(Code::Nopq))
    } else {
        Instruction::with2(code, r0, r1).unwrap_or_else(|_| Instruction::with(Code::Nopq))
    }
}

fn random_flag_writer_x86(rng: &mut impl Rng) -> Instruction {
    let choices: &[(Code, Register, Register)] = &[
        (Code::Add_rm32_r32, Register::ECX, Register::EDX),
        (Code::Sub_rm32_r32, Register::ECX, Register::EDX),
        (Code::Xor_rm32_r32, Register::ECX, Register::EDX),
        (Code::And_rm32_r32, Register::ECX, Register::EDX),
        (Code::Or_rm32_r32, Register::ECX, Register::EDX),
        (Code::Inc_rm32, Register::ECX, Register::ECX),
        (Code::Dec_rm32, Register::ECX, Register::ECX),
        (Code::Neg_rm32, Register::EDX, Register::EDX),
    ];
    let &(code, r0, r1) = &choices[rng.random_range(0..choices.len())];
    if matches!(code, Code::Inc_rm32 | Code::Dec_rm32 | Code::Neg_rm32) {
        Instruction::with1(code, r0).unwrap_or_else(|_| Instruction::with(Code::Nopd))
    } else {
        Instruction::with2(code, r0, r1).unwrap_or_else(|_| Instruction::with(Code::Nopd))
    }
}

fn random_flag_consumer_inst(guest_mode: GuestMode, rng: &mut impl Rng) -> Instruction {
    match guest_mode {
        GuestMode::X86_64 => random_flag_consumer_x64(rng),
        GuestMode::X86 => random_flag_consumer_x86(rng),
    }
}

fn random_flag_consumer_x64(rng: &mut impl Rng) -> Instruction {
    let choices: &[(Code, Register)] = &[
        (Code::Setp_rm8, Register::R11L),  // reads PF
        (Code::Setnp_rm8, Register::R11L), // reads PF
        (Code::Sete_rm8, Register::R11L),  // reads ZF
        (Code::Setne_rm8, Register::R11L), // reads ZF
        (Code::Setb_rm8, Register::R11L),  // reads CF
        (Code::Setl_rm8, Register::R11L),  // reads SF^OF
        (Code::Setle_rm8, Register::R11L), // reads ZF|(SF^OF)
        (Code::Sets_rm8, Register::R11L),  // reads SF
    ];
    let &(code, reg) = &choices[rng.random_range(0..choices.len())];
    Instruction::with1(code, reg).unwrap_or_else(|_| Instruction::with(Code::Nopq))
}

fn random_flag_consumer_x86(rng: &mut impl Rng) -> Instruction {
    let choices: &[(Code, Register)] = &[
        (Code::Setp_rm8, Register::BL),
        (Code::Setnp_rm8, Register::BL),
        (Code::Sete_rm8, Register::BL),
        (Code::Setne_rm8, Register::BL),
        (Code::Setb_rm8, Register::BL),
        (Code::Setl_rm8, Register::BL),
        (Code::Setle_rm8, Register::BL),
        (Code::Sets_rm8, Register::BL),
    ];
    let &(code, reg) = &choices[rng.random_range(0..choices.len())];
    Instruction::with1(code, reg).unwrap_or_else(|_| Instruction::with(Code::Nopd))
}

fn stop_inst(guest_mode: GuestMode) -> Instruction {
    match guest_mode {
        GuestMode::X86_64 => Instruction::with(Code::Nopq),
        GuestMode::X86 => Instruction::with(Code::Nopd),
    }
}
