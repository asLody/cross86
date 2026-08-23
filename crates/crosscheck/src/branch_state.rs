//! Structured branch/transfer state cross-checking.
//!
//! The ordinary crosscheck generator is instruction-centric. This module is
//! transfer-centric: it builds `producer -> transfer -> consumer` programs so
//! state publication/reload bugs at block boundaries are easy to localize.

use runtime::context::{VECTOR_REG_COUNT, VECTOR_REG_SIZE};
use runtime::frontend::GuestMode;

use crate::generate::{TEST_MEM_BASE_X64, TEST_RSP_X64};
use crate::state::{
    GPR_COUNT, MAX_CODE_LEN, MAX_HOST_PAGE_SIZE, MemoryLayout, STACK_WINDOW_SIZE, TestRequest,
};

const GUEST_RIP_X64: u64 = 0x5000_2000_0000;
const RDX: usize = 2;
const RSP: usize = 4;
const RSI: usize = 6;
const RDI: usize = 7;
const R8: usize = 8;
const R9: usize = 9;
const R10: usize = 10;
const R11: usize = 11;
const R12: usize = 12;
const R13: usize = 13;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum TransferKind {
    Fallthrough,
    DirectJmp,
    TakenJcc,
    NotTakenJcc,
    DirectCallRet,
    IndirectJmpReg,
    MemoryIndirectJmp,
    IndirectCallRet,
    RspMemoryIndirectCallRet,
    Ret,
    DirectCallTarget,
    DirectCallContinuation,
    NonReturningCall,
    IndirectCallContinuation,
    MultiCallContinuation,
    NestedCallContinuation,
    MultiPredJoin,
    SharedFlagJoin,
    HiddenJccTarget,
    HiddenBackedgeTarget,
    HiddenCallContinuation,
    SetccBackedgeLoop,
    FaultingEpilogue,
    ManyFrontierSetcc,
    CfLivePastJcc,
    UnsignedJccIndirectFlags,
    CachedReturnFlags,
    /// CF consumer hidden behind a CF-kill on the linear path into the
    /// transfer target, with the live CF read reachable only via a non-linear
    /// (taken-branch) successor the forward scan cannot follow.
    HiddenCfBehindKill,
    /// CF consumer hidden behind a conditional branch at the target entry:
    /// the linear fallthrough kills CF, but the taken edge reaches a CF read
    /// before any kill.
    HiddenCfBehindJcc,
}

impl TransferKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Fallthrough => "fallthrough",
            Self::DirectJmp => "direct-jmp",
            Self::TakenJcc => "taken-jcc",
            Self::NotTakenJcc => "not-taken-jcc",
            Self::DirectCallRet => "direct-call-ret",
            Self::IndirectJmpReg => "indirect-jmp-reg",
            Self::MemoryIndirectJmp => "memory-indirect-jmp",
            Self::IndirectCallRet => "indirect-call-ret",
            Self::RspMemoryIndirectCallRet => "rsp-mem-indirect-call-ret",
            Self::Ret => "ret",
            Self::DirectCallTarget => "direct-call-target",
            Self::DirectCallContinuation => "direct-call-cont",
            Self::NonReturningCall => "nonreturning-call",
            Self::IndirectCallContinuation => "indirect-call-cont",
            Self::MultiCallContinuation => "multi-call-cont",
            Self::NestedCallContinuation => "nested-call-cont",
            Self::MultiPredJoin => "multi-pred-join",
            Self::SharedFlagJoin => "shared-flag-join",
            Self::HiddenJccTarget => "hidden-jcc-target",
            Self::HiddenBackedgeTarget => "hidden-backedge-target",
            Self::HiddenCallContinuation => "hidden-call-cont",
            Self::SetccBackedgeLoop => "setcc-backedge-loop",
            Self::FaultingEpilogue => "faulting-epilogue",
            Self::ManyFrontierSetcc => "many-frontier-setcc",
            Self::CfLivePastJcc => "cf-live-past-jcc",
            Self::UnsignedJccIndirectFlags => "unsigned-jcc-indirect-flags",
            Self::CachedReturnFlags => "cached-return-flags",
            Self::HiddenCfBehindKill => "hidden-cf-behind-kill",
            Self::HiddenCfBehindJcc => "hidden-cf-behind-jcc",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum EventKind {
    Complete,
    MemoryFault,
}

impl EventKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::MemoryFault => "memory-fault",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum LayoutKind {
    Compact,
    Expanded,
}

impl LayoutKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Compact => "compact",
            Self::Expanded => "expanded",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum RewriteKind {
    Plain,
    Copy,
    CopyLea,
}

impl RewriteKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Copy => "copy",
            Self::CopyLea => "copy-lea",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum StateKind {
    ArithmeticFlags,
    LogicFlags,
    LazyParityAuxFlags,
    NarrowCompareFlags,
    LargeCompareFlags,
    Gpr,
    Xmm,
    AllRegs,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct CaseFactors {
    pub transfer: TransferKind,
    pub state: StateKind,
    pub event: EventKind,
    pub layout: LayoutKind,
    pub rewrite: RewriteKind,
}

impl CaseFactors {
    #[must_use]
    pub fn name(self) -> String {
        format!(
            "{}/{}/{}/{}/{}",
            self.transfer.label(),
            self.state.label(),
            self.event.label(),
            self.layout.label(),
            self.rewrite.label(),
        )
    }

    #[must_use]
    pub fn slug(self) -> String {
        self.name().replace('/', "-")
    }
}

impl StateKind {
    const ALL: [Self; 8] = [
        Self::ArithmeticFlags,
        Self::LogicFlags,
        Self::LazyParityAuxFlags,
        Self::NarrowCompareFlags,
        Self::LargeCompareFlags,
        Self::Gpr,
        Self::Xmm,
        Self::AllRegs,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::ArithmeticFlags => "arith-flags",
            Self::LogicFlags => "logic-flags",
            Self::LazyParityAuxFlags => "lazy-pf-af",
            Self::NarrowCompareFlags => "narrow-cmp-flags",
            Self::LargeCompareFlags => "large-cmp-flags",
            Self::Gpr => "gpr",
            Self::Xmm => "xmm",
            Self::AllRegs => "all-regs",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BranchStateCase {
    pub name: String,
    pub factors: CaseFactors,
    pub request: TestRequest,
}

#[derive(Default)]
struct Program {
    bytes: Vec<u8>,
    starts: Vec<usize>,
    cache_target: Option<usize>,
    cache_producer: Option<usize>,
}

impl Program {
    fn mark(&mut self) {
        self.starts.push(self.bytes.len());
    }

    fn push(&mut self, bytes: &[u8]) {
        self.mark();
        self.bytes.extend_from_slice(bytes);
    }

    fn push_raw(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    fn pos(&self) -> usize {
        self.bytes.len()
    }

    fn patch_i8(&mut self, offset: usize, target: usize) {
        let next = offset + 1;
        let rel = target as isize - next as isize;
        assert!((-128..=127).contains(&rel), "short branch out of range");
        self.bytes[offset] = rel as i8 as u8;
    }

    fn patch_i32(&mut self, offset: usize, target: usize) {
        let next = offset + 4;
        let rel = target as isize - next as isize;
        self.bytes[offset..offset + 4].copy_from_slice(&(rel as i32).to_le_bytes());
    }
}

#[must_use]
pub fn generate_branch_state_cases() -> Vec<BranchStateCase> {
    let mut cases = Vec::new();
    let transfers = [
        TransferKind::Fallthrough,
        TransferKind::DirectJmp,
        TransferKind::TakenJcc,
        TransferKind::NotTakenJcc,
        TransferKind::DirectCallRet,
        TransferKind::IndirectJmpReg,
        TransferKind::MemoryIndirectJmp,
        TransferKind::IndirectCallRet,
        TransferKind::RspMemoryIndirectCallRet,
        TransferKind::Ret,
        TransferKind::DirectCallTarget,
        TransferKind::DirectCallContinuation,
        TransferKind::NonReturningCall,
        TransferKind::IndirectCallContinuation,
        TransferKind::MultiCallContinuation,
        TransferKind::NestedCallContinuation,
        TransferKind::MultiPredJoin,
        TransferKind::SharedFlagJoin,
        TransferKind::HiddenJccTarget,
        TransferKind::HiddenBackedgeTarget,
        TransferKind::HiddenCallContinuation,
        TransferKind::SetccBackedgeLoop,
        TransferKind::FaultingEpilogue,
        TransferKind::ManyFrontierSetcc,
        TransferKind::CfLivePastJcc,
        TransferKind::UnsignedJccIndirectFlags,
        TransferKind::CachedReturnFlags,
        TransferKind::HiddenCfBehindKill,
        TransferKind::HiddenCfBehindJcc,
    ];

    for state in StateKind::ALL {
        for transfer in transfers {
            for event in [EventKind::Complete, EventKind::MemoryFault] {
                for layout in [LayoutKind::Compact, LayoutKind::Expanded] {
                    for rewrite in [RewriteKind::Plain, RewriteKind::Copy, RewriteKind::CopyLea] {
                        let factors = CaseFactors {
                            transfer,
                            state,
                            event,
                            layout,
                            rewrite,
                        };
                        if factors_supported(factors)
                            && let Some(case) = build_case(factors)
                        {
                            cases.push(case);
                        }
                    }
                }
            }
        }
    }
    cases
}

fn factors_supported(factors: CaseFactors) -> bool {
    if factors.rewrite == RewriteKind::CopyLea {
        return factors.transfer == TransferKind::Fallthrough
            && factors.state == StateKind::Gpr
            && factors.layout == LayoutKind::Compact;
    }
    if factors.rewrite == RewriteKind::Copy
        && (factors.state != StateKind::Gpr || factors.layout != LayoutKind::Compact)
    {
        return false;
    }
    if factors.rewrite != RewriteKind::Plain
        && matches!(
            factors.transfer,
            TransferKind::SetccBackedgeLoop
                | TransferKind::FaultingEpilogue
                | TransferKind::ManyFrontierSetcc
                | TransferKind::CfLivePastJcc
        )
    {
        return false;
    }
    if factors.event == EventKind::MemoryFault
        && !matches!(
            factors.transfer,
            TransferKind::SharedFlagJoin
                | TransferKind::HiddenJccTarget
                | TransferKind::HiddenBackedgeTarget
                | TransferKind::HiddenCallContinuation
        )
    {
        return false;
    }
    if factors.transfer == TransferKind::FaultingEpilogue
        && (factors.state != StateKind::ArithmeticFlags
            || factors.event != EventKind::Complete
            || factors.layout != LayoutKind::Compact)
    {
        return false;
    }
    if factors.layout == LayoutKind::Expanded && factors.transfer != TransferKind::SetccBackedgeLoop
    {
        return false;
    }
    if matches!(
        factors.transfer,
        TransferKind::SetccBackedgeLoop | TransferKind::ManyFrontierSetcc
    ) && factors.state != StateKind::Gpr
    {
        return false;
    }
    if factors.transfer == TransferKind::CfLivePastJcc
        && (!matches!(
            factors.state,
            StateKind::ArithmeticFlags | StateKind::LazyParityAuxFlags
        ) || factors.event != EventKind::Complete
            || factors.layout != LayoutKind::Compact)
    {
        return false;
    }
    if matches!(
        factors.transfer,
        TransferKind::UnsignedJccIndirectFlags | TransferKind::CachedReturnFlags
    ) && (factors.state != StateKind::NarrowCompareFlags
        || factors.event != EventKind::Complete
        || factors.layout != LayoutKind::Compact
        || factors.rewrite != RewriteKind::Plain)
    {
        return false;
    }
    if matches!(
        factors.transfer,
        TransferKind::HiddenCfBehindKill | TransferKind::HiddenCfBehindJcc
    ) && !matches!(
        factors.state,
        StateKind::ArithmeticFlags | StateKind::LazyParityAuxFlags
    ) {
        return false;
    }
    if factors.transfer == TransferKind::SharedFlagJoin
        && !matches!(
            factors.state,
            StateKind::ArithmeticFlags | StateKind::LazyParityAuxFlags
        )
    {
        return false;
    }
    true
}

fn build_case(factors: CaseFactors) -> Option<BranchStateCase> {
    let mut program = Program::default();
    if factors.rewrite == RewriteKind::CopyLea {
        emit_copy_lea_case(&mut program);
        return finish_case(program, factors);
    }
    if factors.transfer == TransferKind::SetccBackedgeLoop {
        emit_setcc_backedge_case(&mut program, factors.layout);
        return finish_case(program, factors);
    }
    if factors.transfer == TransferKind::FaultingEpilogue {
        emit_faulting_epilogue_case(&mut program);
        return finish_case(program, factors);
    }
    if factors.transfer == TransferKind::ManyFrontierSetcc {
        emit_many_frontier_setcc_case(&mut program);
        return finish_case(program, factors);
    }
    if factors.transfer == TransferKind::CfLivePastJcc {
        emit_cf_live_past_jcc_case(&mut program, factors.state);
        return finish_case(program, factors);
    }
    if factors.transfer == TransferKind::UnsignedJccIndirectFlags {
        emit_unsigned_jcc_indirect_flags_case(&mut program);
        return finish_case(program, factors);
    }
    if factors.transfer == TransferKind::CachedReturnFlags {
        emit_cached_return_flags_case(&mut program);
        return finish_case(program, factors);
    }

    let state = factors.state;
    let fault = factors.event == EventKind::MemoryFault;
    match factors.rewrite {
        RewriteKind::Plain => emit_producer(&mut program, state),
        RewriteKind::Copy => emit_copy_producer(&mut program),
        RewriteKind::CopyLea => unreachable!("copy-lea has a dedicated builder"),
    }
    match factors.transfer {
        TransferKind::DirectCallTarget => emit_direct_call_target_case(&mut program, state),
        TransferKind::DirectCallContinuation => {
            emit_direct_call_continuation_case(&mut program, state)
        }
        TransferKind::NonReturningCall => emit_nonreturning_call_case(&mut program, state),
        TransferKind::IndirectCallContinuation => {
            emit_indirect_call_continuation_case(&mut program, state)
        }
        TransferKind::MultiCallContinuation => {
            emit_multi_call_continuation_case(&mut program, state)
        }
        TransferKind::NestedCallContinuation => {
            emit_nested_call_continuation_case(&mut program, state)
        }
        TransferKind::MultiPredJoin => emit_multi_pred_join_case(&mut program, state),
        TransferKind::SharedFlagJoin => emit_shared_flag_join_case(&mut program),
        TransferKind::HiddenJccTarget => {
            emit_hidden_jcc_target_case_inner(&mut program, state, fault)
        }
        TransferKind::HiddenBackedgeTarget => {
            emit_hidden_backedge_target_case_inner(&mut program, state, fault)
        }
        TransferKind::HiddenCallContinuation => {
            emit_hidden_call_continuation_case_inner(&mut program, state, fault)
        }
        TransferKind::HiddenCfBehindKill => emit_hidden_cf_behind_kill_case(&mut program, state),
        TransferKind::HiddenCfBehindJcc => emit_hidden_cf_behind_jcc_case(&mut program, state),
        _ => {
            emit_transfer_to_consumer(&mut program, state, factors.transfer);
            emit_consumer(&mut program, state);
        }
    }
    finish_case(program, factors)
}

fn finish_case(mut program: Program, factors: CaseFactors) -> Option<BranchStateCase> {
    program.push(&[0x90]); // final NOP; harness stops at code_len.
    if program.bytes.len() > MAX_CODE_LEN {
        return None;
    }

    let mut request = base_request();
    request.code_len = program.bytes.len() as u16;
    request.code_bytes[..program.bytes.len()].copy_from_slice(&program.bytes);
    for start in program.starts {
        request.instruction_starts[start] = 1;
    }
    let code_len = request.code_len as usize;
    seed_return_stack(&mut request, code_len);
    configure_request(
        &mut request,
        factors,
        program.cache_target,
        program.cache_producer,
    );

    Some(BranchStateCase {
        name: factors.name(),
        factors,
        request,
    })
}

fn configure_request(
    request: &mut TestRequest,
    factors: CaseFactors,
    cache_target: Option<usize>,
    cache_producer: Option<usize>,
) {
    if factors.rewrite == RewriteKind::CopyLea {
        request.gpr[RSI] = 0;
        request.gpr[RDI] = if factors.event == EventKind::MemoryFault {
            0
        } else {
            request.mem_base
        };
        request.gpr[R13] = request.mem_base + 0x300;
        return;
    }
    if factors.event != EventKind::MemoryFault {
        if let Some(target_offset) = cache_target {
            let table = (request.gpr[RDI] - request.mem_base) as usize;
            let target_rip = GUEST_RIP_X64 + target_offset as u64;
            request.mem_init[table..table + 8].copy_from_slice(&target_rip.to_le_bytes());
            if let Some(producer_offset) = cache_producer {
                let producer_rip = GUEST_RIP_X64 + producer_offset as u64;
                request.mem_init[table + 8..table + 16]
                    .copy_from_slice(&producer_rip.to_le_bytes());
            }
        }
        if factors.transfer == TransferKind::SharedFlagJoin {
            request.gpr[RDX] = 0;
        }
        return;
    }

    request.mem_len = (MAX_HOST_PAGE_SIZE * 2) as u32;
    request.mem_layout = MemoryLayout::ReadWriteThenReadOnly;
    for (idx, byte) in request
        .mem_init
        .iter_mut()
        .take(request.mem_len as usize)
        .enumerate()
    {
        *byte = (idx as u8).wrapping_mul(37).wrapping_add(0x5a);
    }

    let readonly_base = request.mem_base + MAX_HOST_PAGE_SIZE as u64;
    match factors.transfer {
        TransferKind::HiddenBackedgeTarget => {
            // First iteration stores in the RW half. After the loop's
            // `lea rsi,[rsi+0x20]`, the backedge reaches the RO half.
            request.gpr[RSI] = readonly_base - 0x20;
        }
        TransferKind::SharedFlagJoin => {
            request.gpr[RDI] = readonly_base;
        }
        _ => request.gpr[RSI] = readonly_base,
    }
}

fn base_request() -> TestRequest {
    let mut request = TestRequest {
        guest_mode: GuestMode::X86_64,
        rflags: 0x203,
        mxcsr: 0x1f80,
        mem_base: TEST_MEM_BASE_X64,
        mem_len: 0x1000,
        mem_layout: MemoryLayout::ReadWrite,
        ..TestRequest::default()
    };
    seed_gprs(&mut request);
    request.gpr[RSP] = TEST_RSP_X64;
    request.gpr[RSI] = TEST_MEM_BASE_X64 + 0x80;
    request.gpr[RDI] = TEST_MEM_BASE_X64 + 0x180;
    request.gpr[R8] = 0x1122_3344_5566_7788;
    request.gpr[R9] = 0x8877_6655_4433_2211;
    request.gpr[R10] = 0x0102_0304_0506_0708;
    request.gpr[R11] = 0x8070_6050_4030_2010;
    request.gpr[R12] = 0xfeed_face_cafe_babe;
    request.gpr[R13] = 0x0bad_f00d_dead_beef;
    for (idx, byte) in request
        .mem_init
        .iter_mut()
        .take(request.mem_len as usize)
        .enumerate()
    {
        *byte = (idx as u8).wrapping_mul(37).wrapping_add(0x5a);
    }
    seed_vector_regs(&mut request);
    request
}

fn seed_gprs(request: &mut TestRequest) {
    const BASE: u64 = 0x9e37_79b9_7f4a_7c15;
    for index in 0..GPR_COUNT {
        request.gpr[index] = BASE
            .wrapping_mul(index as u64 + 1)
            .rotate_left((index as u32 * 7) & 63)
            ^ (0x1020_3040_5060_7080u64.wrapping_add(index as u64 * 0x1111_1111_1111_1111));
    }
}

fn seed_vector_regs(request: &mut TestRequest) {
    for reg in 0..VECTOR_REG_COUNT {
        for lane in 0..VECTOR_REG_SIZE {
            request.xmm[reg][lane] =
                (0x31u8).wrapping_add((reg as u8).wrapping_mul(17)) ^ (lane as u8).wrapping_mul(5);
            request.ymm_hi[reg][lane] =
                (0xa7u8).wrapping_add((reg as u8).wrapping_mul(23)) ^ (lane as u8).wrapping_mul(3);
        }
    }
    request.xmm[2] = [
        0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23,
        0x01,
    ];
    request.xmm[3] = [
        0xa5, 0x5a, 0xc3, 0x3c, 0x96, 0x69, 0xf0, 0x0f, 0x12, 0x21, 0x34, 0x43, 0x56, 0x65, 0x78,
        0x87,
    ];
}

fn seed_return_stack(request: &mut TestRequest, code_len: usize) {
    request.stack_init = [0; STACK_WINDOW_SIZE];
    let return_rip = GUEST_RIP_X64 + code_len as u64;
    for chunk in request.stack_init.chunks_exact_mut(8) {
        chunk.copy_from_slice(&return_rip.to_le_bytes());
    }
}

fn emit_producer(program: &mut Program, state: StateKind) {
    match state {
        StateKind::ArithmeticFlags => {
            program.push(&[0x48, 0x31, 0xC0]); // xor rax, rax
            program.push(&[0x48, 0x83, 0xE8, 0x01]); // sub rax, 1: CF/SF/AF/PF set, ZF/OF clear
        }
        StateKind::LogicFlags => {
            program.push(&[0x49, 0xC7, 0xC0, 0x01, 0x00, 0x00, 0x00]); // mov r8,1
            program.push(&[0x4D, 0x85, 0xC0]); // test r8,r8: all defined flags clear
            program.push(&[0x49, 0xC7, 0xC0, 0x00, 0x00, 0x00, 0x00]); // mov r8,0; flags unchanged
        }
        StateKind::LazyParityAuxFlags => {
            program.push(&[0xB0, 0x0F]); // mov al, 0x0f
            program.push(&[0xFE, 0xC0]); // inc al: PF/AF are easy to corrupt if lazy state is stale
        }
        StateKind::NarrowCompareFlags => {
            program.push(&[0x49, 0xB9]);
            program.push_raw(&0x8877_6655_4433_2280u64.to_le_bytes()); // mov r9, imm64
            program.push(&[0x49, 0xBA]);
            program.push_raw(&0x0123_4567_89ab_cdefu64.to_le_bytes()); // mov r10, imm64
            // The adjacent `ja` consumer below requires both CF and ZF.  Keep
            // the full byte-CMP result observable after every handoff too.
            program.push(&[0x41, 0x80, 0xF9, 0x10]); // cmp r9b, 0x10: CF/ZF clear, unsigned above
        }
        StateKind::LargeCompareFlags => {
            program.push(&[0x41, 0x81, 0xFD]); // cmp r13d, 0x12345678
            program.push_raw(&0x1234_5678u32.to_le_bytes());
        }
        StateKind::Gpr => {
            program.push(&[0x49, 0xB8]);
            program.push_raw(&0x0123_4567_89ab_cdefu64.to_le_bytes()); // mov r8, imm64
            program.push(&[0x49, 0xB9]);
            program.push_raw(&0xfedc_ba98_7654_3210u64.to_le_bytes()); // mov r9, imm64
            // SUB keeps the GPR result non-zero while defining every
            // arithmetic flag. XOR leaves AF undefined, so comparing the
            // complete reference RFLAGS would make this GPR case ambiguous.
            program.push(&[0x4D, 0x29, 0xC8]); // sub r8, r9
        }
        StateKind::Xmm => {
            program.push(&[0x66, 0x0F, 0xEF, 0xD3]); // pxor xmm2, xmm3
        }
        StateKind::AllRegs => {}
    }
}

fn emit_copy_lea_case(program: &mut Program) {
    program.push(&[0x4D, 0x89, 0xE9]); // mov r9, r13
    program.push(&[0x48, 0x8D, 0x44, 0xB7, 0x10]); // lea rax, [rdi+rsi*4+0x10]
    program.push(&[0x48, 0x8B, 0x40, 0x08]); // mov rax, [rax+8]
    program.push(&[0x4D, 0x8B, 0x49, 0x20]); // mov r9, [r9+0x20]
}

fn emit_copy_producer(program: &mut Program) {
    program.push(&[0x4D, 0x89, 0xE8]); // mov r8, r13
}

fn emit_transfer_to_consumer(program: &mut Program, state: StateKind, transfer: TransferKind) {
    match transfer {
        TransferKind::Fallthrough => {}
        TransferKind::DirectJmp => {
            program.mark();
            program.bytes.extend_from_slice(&[0xEB, 0x00]);
            let rel = program.pos() - 1;
            let target = program.pos();
            program.patch_i8(rel, target);
        }
        TransferKind::TakenJcc => {
            program.mark();
            program
                .bytes
                .extend_from_slice(&[taken_jcc_opcode(state), 0x00]);
            let rel = program.pos() - 1;
            let target = program.pos();
            program.patch_i8(rel, target);
        }
        TransferKind::NotTakenJcc => {
            program.push(&[not_taken_jcc_opcode(state), 0x02]);
            program.push(&[0x90]); // consumer starts after a not-taken edge
        }
        TransferKind::DirectCallRet => {
            program.mark();
            program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call trampoline
            let rel = program.pos() - 4;
            program.push(&[0xEB, 0x01]); // jmp consumer
            let trampoline = program.pos();
            program.push(&[0xC3]); // ret
            program.patch_i32(rel, trampoline);
        }
        TransferKind::IndirectJmpReg => {
            let consumer_rip = GUEST_RIP_X64 + program.pos() as u64 + 12;
            program.push(&[0x48, 0xB9]);
            program.push_raw(&consumer_rip.to_le_bytes()); // mov rcx, consumer
            program.push(&[0xFF, 0xE1]); // jmp rcx
        }
        TransferKind::MemoryIndirectJmp => {
            let consumer_rip = GUEST_RIP_X64 + program.pos() as u64 + 15;
            program.push(&[0x48, 0xB8]);
            program.push_raw(&consumer_rip.to_le_bytes()); // mov rax, consumer
            program.push(&[0x48, 0x89, 0x07]); // mov [rdi], rax
            program.push(&[0xFF, 0x27]); // jmp qword [rdi]
        }
        TransferKind::IndirectCallRet => {
            let trampoline_rip = GUEST_RIP_X64 + program.pos() as u64 + 14;
            program.push(&[0x48, 0xB9]);
            program.push_raw(&trampoline_rip.to_le_bytes()); // mov rcx, trampoline
            program.push(&[0xFF, 0xD1]); // call rcx
            program.push(&[0xEB, 0x01]); // jmp consumer
            program.push(&[0xC3]); // trampoline: ret
        }
        TransferKind::RspMemoryIndirectCallRet => {
            program.push(&[0x48, 0x83, 0xEC, 0x70]); // sub rsp, 0x70
            program.mark();
            program.bytes.extend_from_slice(&[0x48, 0xB8]); // mov rax, trampoline
            let trampoline_imm = program.pos();
            program.push_raw(&0u64.to_le_bytes());
            program.push(&[0x48, 0x89, 0x44, 0x24, 0x58]); // mov [rsp+0x58], rax
            program.push(&[0xB8, 0x91, 0x00, 0x00, 0x00]); // mov eax, 0x91
            program.push(&[0x48, 0x89, 0x44, 0x24, 0x50]); // mov [rsp+0x50], rax
            program.push(&[0xFF, 0x54, 0x24, 0x58]); // call qword [rsp+0x58]
            program.push(&[0x48, 0x83, 0xC4, 0x70]); // add rsp, 0x70
            program.push(&[0xEB, 0x01]); // jmp consumer
            let trampoline = program.pos();
            program.push(&[0xC3]); // trampoline: ret
            let trampoline_rip = GUEST_RIP_X64 + trampoline as u64;
            program.bytes[trampoline_imm..trampoline_imm + 8]
                .copy_from_slice(&trampoline_rip.to_le_bytes());
        }
        TransferKind::Ret => {
            let consumer_rip = GUEST_RIP_X64 + program.pos() as u64 + 15;
            program.push(&[0x48, 0x89, 0xE2]); // mov rdx, rsp
            program.push(&[0x48, 0xB8]);
            program.push_raw(&consumer_rip.to_le_bytes()); // mov rax, consumer
            program.push(&[0x50]); // push rax
            program.push(&[0xC3]); // ret
            program.push(&[0x48, 0x89, 0xD4]); // consumer: mov rsp, rdx
        }
        TransferKind::DirectCallTarget
        | TransferKind::DirectCallContinuation
        | TransferKind::NonReturningCall
        | TransferKind::IndirectCallContinuation
        | TransferKind::MultiCallContinuation
        | TransferKind::NestedCallContinuation
        | TransferKind::MultiPredJoin
        | TransferKind::SharedFlagJoin
        | TransferKind::HiddenJccTarget
        | TransferKind::HiddenBackedgeTarget
        | TransferKind::HiddenCallContinuation
        | TransferKind::SetccBackedgeLoop
        | TransferKind::FaultingEpilogue
        | TransferKind::ManyFrontierSetcc
        | TransferKind::CfLivePastJcc
        | TransferKind::UnsignedJccIndirectFlags
        | TransferKind::CachedReturnFlags
        | TransferKind::HiddenCfBehindKill
        | TransferKind::HiddenCfBehindJcc => {
            unreachable!("special branch-state topology has a dedicated builder")
        }
    }
}

fn emit_unsigned_jcc_indirect_flags_case(program: &mut Program) {
    program.push(&[0xB9, 0x01, 0x00, 0x00, 0x00]); // mov ecx, 1
    program.push(&[0xFF, 0x27]); // first visit publishes target

    let producer = program.pos();
    program.push(&[0x41, 0xB1, 0x80]); // mov r9b, 0x80
    program.push(&[0x45, 0x0F, 0xB6, 0xC9]); // movzx r9d, r9b
    // 0x80 - 2 = 0x7e as an 8-bit operation: OF, PF, and AF are all set.
    // A widened 32-bit compare preserves the value but loses OF, while an
    // indirect target-cache hit exposes any PF/AF publication omission.
    program.push(&[0x41, 0x80, 0xF9, 0x02]); // cmp r9b, 2

    program.mark();
    program.bytes.extend_from_slice(&[0x77, 0]); // ja target
    let target_rel = program.pos() - 1;
    program.push(&[0x31, 0xC0]); // cold path kills flags
    program.mark();
    program.bytes.extend_from_slice(&[0xEB, 0]); // jmp done
    let done_rel = program.pos() - 1;

    let target_transfer = program.pos();
    program.push(&[0xFF, 0x27]); // jmp qword [rdi]

    let target = program.pos();
    program.mark();
    program.bytes.extend_from_slice(&[0xE3, 0]); // jrcxz consumer
    let consumer_rel = program.pos() - 1;
    program.push(&[0x48, 0x8D, 0x49, 0xFF]); // lea rcx, [rcx-1]
    program.push(&[0xFF, 0x67, 0x08]); // jmp qword [rdi+8]

    let consumer = program.pos();
    emit_consumer(program, StateKind::NarrowCompareFlags);
    let done = program.pos();

    program.cache_target = Some(target);
    program.cache_producer = Some(producer);
    program.patch_i8(target_rel, target_transfer);
    program.patch_i8(consumer_rel, consumer);
    program.patch_i8(done_rel, done);
}

fn emit_cached_return_flags_case(program: &mut Program) {
    program.push(&[0xB9, 0x01, 0x00, 0x00, 0x00]); // mov ecx, 1
    program.push(&[0xFF, 0x27]); // first visit publishes target

    let producer = program.pos();
    program.push(&[0x41, 0xB1, 0x80]); // mov r9b, 0x80
    program.push(&[0x45, 0x0F, 0xB6, 0xC9]); // movzx r9d, r9b
    // Keep the same narrow compare state as the indirect-jump handoff case.
    // The return target is already compiled, so the second `ret` must publish
    // the deferred PF/AF state before its cache-hit handoff.
    program.push(&[0x41, 0x80, 0xF9, 0x02]); // cmp r9b, 2

    program.mark();
    program.bytes.extend_from_slice(&[0x77, 0]); // ja return-to-target
    let return_rel = program.pos() - 1;
    program.push(&[0x31, 0xC0]); // cold path kills flags
    program.mark();
    program.bytes.extend_from_slice(&[0xEB, 0]); // jmp done
    let done_rel = program.pos() - 1;

    let return_to_target = program.pos();
    program.push(&[0xFF, 0x37]); // push qword [rdi]
    program.push(&[0xC3]); // ret

    let target = program.pos();
    program.mark();
    program.bytes.extend_from_slice(&[0xE3, 0]); // jrcxz consumer
    let consumer_rel = program.pos() - 1;
    program.push(&[0x48, 0x8D, 0x49, 0xFF]); // lea rcx, [rcx-1]
    program.mark();
    program.push_raw(&[0xE9]); // jmp producer
    let producer_rel = program.pos();
    program.push_raw(&0i32.to_le_bytes());

    let consumer = program.pos();
    emit_consumer(program, StateKind::NarrowCompareFlags);
    let done = program.pos();

    program.cache_target = Some(target);
    program.patch_i8(return_rel, return_to_target);
    program.patch_i8(consumer_rel, consumer);
    program.patch_i32(producer_rel, producer);
    program.patch_i8(done_rel, done);
}

fn emit_faulting_epilogue_case(program: &mut Program) {
    program.mark();
    program.push_raw(&[0xE8]); // call function
    let call_rel = program.pos();
    program.push_raw(&0i32.to_le_bytes());
    program.push(&[0x49, 0xC7, 0xC4, 0x34, 0x12, 0, 0]); // mov r12,0x1234
    program.mark();
    program.push_raw(&[0xE9]); // jmp done
    let done_rel = program.pos();
    program.push_raw(&0i32.to_le_bytes());

    let function = program.pos();
    program.push(&[0x55]); // push rbp
    program.push(&[0x48, 0x89, 0xE5]); // mov rbp,rsp
    program.push(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp,0x20
    program.push(&[0x48, 0x8B, 0x06]); // mov rax,[rsi]
    program.push(&[0x48, 0x89, 0x45, 0xF8]); // mov [rbp-8],rax
    program.push(&[0x48, 0x83, 0xFF, 0]); // cmp rdi,0
    program.mark();
    program.push_raw(&[0x75, 0]); // jne body
    let body_rel = program.pos() - 1;

    let epilogue = program.pos();
    program.push(&[0x48, 0x8B, 0x55, 0xF8]); // mov rdx,[rbp-8]
    program.push(&[0x48, 0x2B, 0x16]); // sub rdx,[rsi]
    program.mark();
    program.push_raw(&[0x75, 0]); // jne failure
    let failure_rel = program.pos() - 1;
    program.push(&[0xC9]); // leave; elided by the fused leave/ret idiom
    program.push(&[0xC3]); // ret

    let body = program.pos();
    program.push(&[0x31, 0xC0]); // xor eax,eax
    program.mark();
    program.push_raw(&[0x79, 0]); // jns epilogue
    let backedge_rel = program.pos() - 1;

    let failure = program.pos();
    program.push(&[0x49, 0xC7, 0xC4, 0xAD, 0xDE, 0, 0]); // mov r12,0xdead
    program.push(&[0xC9]); // leave
    program.push(&[0xC3]); // ret

    let done = program.pos();
    program.patch_i32(call_rel, function);
    program.patch_i32(done_rel, done);
    program.patch_i8(body_rel, body);
    program.patch_i8(failure_rel, failure);
    program.patch_i8(backedge_rel, epilogue);
}

fn taken_jcc_opcode(state: StateKind) -> u8 {
    match state {
        StateKind::ArithmeticFlags => 0x78,    // js; sub rax,1 sets SF
        StateKind::LogicFlags => 0x75,         // jne; test r8,r8 clears ZF
        StateKind::LazyParityAuxFlags => 0x72, // jb; inc does not modify initial CF=1
        StateKind::NarrowCompareFlags => 0x77, // ja; cmp r9b,0x10 clears CF and ZF
        StateKind::LargeCompareFlags => 0x78,  // js; r13d-0x12345678 is negative
        StateKind::Gpr => 0x75,                // jne; sub r8,r9 produces a non-zero result
        StateKind::Xmm => 0x71, // jno; initial OF=0 and SSE producer does not modify flags
        StateKind::AllRegs => 0x71, // jno; initial OF=0 and producer leaves flags untouched
    }
}

fn not_taken_jcc_opcode(state: StateKind) -> u8 {
    match state {
        StateKind::ArithmeticFlags => 0x74,    // je; sub rax,1 clears ZF
        StateKind::LogicFlags => 0x74,         // je; test r8,r8 clears ZF
        StateKind::LazyParityAuxFlags => 0x7A, // jp; inc 0x0f -> 0x10 clears PF
        StateKind::NarrowCompareFlags => 0x72, // jb; cmp r9b,0x10 clears CF
        StateKind::LargeCompareFlags => 0x74,  // je; r13d does not equal 0x12345678
        StateKind::Gpr => 0x74,                // je; sub r8,r9 produces a non-zero result
        StateKind::Xmm => 0x70, // jo; initial OF=0 and SSE producer does not modify flags
        StateKind::AllRegs => 0x70, // jo; initial OF=0 and producer leaves flags untouched
    }
}

fn emit_consumer(program: &mut Program, state: StateKind) {
    match state {
        StateKind::ArithmeticFlags
        | StateKind::LogicFlags
        | StateKind::LazyParityAuxFlags
        | StateKind::NarrowCompareFlags
        | StateKind::LargeCompareFlags => {
            program.push(&[0x9F]); // lahf -> AH
            program.push(&[0x0F, 0x90, 0xC1]); // seto cl
            program.push(&[0x0F, 0x92, 0xC2]); // setb dl
            if state == StateKind::NarrowCompareFlags {
                program.push(&[0x49, 0x0F, 0x43, 0xFA]); // cmovae rdi, r10
                program.push(&[0x48, 0x89, 0x7E, 0x10]); // mov [rsi+16], rdi
            }
            program.push(&[0x48, 0x89, 0x06]); // mov [rsi], rax
            program.push(&[0x88, 0x4E, 0x08]); // mov [rsi+8], cl
            program.push(&[0x88, 0x56, 0x09]); // mov [rsi+9], dl
        }
        StateKind::Gpr => {
            program.push(&[0x4C, 0x89, 0x06]); // mov [rsi], r8
            program.push(&[0x4C, 0x89, 0x4E, 0x08]); // mov [rsi+8], r9
            program.push(&[0x4C, 0x89, 0x56, 0x10]); // mov [rsi+16], r10
            program.push(&[0x4C, 0x89, 0x5E, 0x18]); // mov [rsi+24], r11
        }
        StateKind::Xmm => {
            program.push(&[0x66, 0x0F, 0x7F, 0x16]); // movdqa [rsi], xmm2
            program.push(&[0x66, 0x0F, 0x7F, 0x5E, 0x10]); // movdqa [rsi+16], xmm3
        }
        StateKind::AllRegs => {}
    }
}

fn emit_direct_call_target_case(program: &mut Program, state: StateKind) {
    program.mark();
    program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call callee
    let rel = program.pos() - 4;
    program.push(&[0xEB, 0x00]); // jmp done after callee returns
    let done_rel = program.pos() - 1;
    let callee = program.pos();
    emit_consumer(program, state); // callee entry consumes caller flags/state first.
    program.push(&[0xC3]); // ret
    let done = program.pos();
    program.patch_i32(rel, callee);
    program.patch_i8(done_rel, done);
}

fn emit_direct_call_continuation_case(program: &mut Program, state: StateKind) {
    program.mark();
    program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call callee
    let rel = program.pos() - 4;
    emit_consumer(program, state); // continuation consumes callee-return state.
    program.push(&[0xEB, 0x00]); // jmp done
    let done_rel = program.pos() - 1;
    let callee = program.pos();
    emit_producer(program, state);
    program.push(&[0xC3]); // ret
    let done = program.pos();
    program.patch_i32(rel, callee);
    program.patch_i8(done_rel, done);
}

fn emit_nonreturning_call_case(program: &mut Program, state: StateKind) {
    program.mark();
    program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call callee
    let rel = program.pos() - 4;
    // Some runtimes place descriptors at the architectural return address.
    // These bytes are never executed and intentionally include an instruction
    // that is invalid in 64-bit mode.
    program.push_raw(&[0xCF, 0x08, 0x38, 0x7A, 0x13, 0x00, 0x00, 0x00]);
    let callee = program.pos();
    program.push(&[0x48, 0x83, 0xC4, 0x08]); // discard the unused return address
    emit_consumer(program, state);
    program.patch_i32(rel, callee);
}

fn emit_indirect_call_continuation_case(program: &mut Program, state: StateKind) {
    program.mark();
    program.bytes.extend_from_slice(&[0x48, 0xB9]); // mov rcx, callee
    let callee_imm = program.pos();
    program.push_raw(&0u64.to_le_bytes());
    program.push(&[0xFF, 0xD1]); // call rcx
    emit_consumer(program, state); // continuation consumes callee-return state.
    program.push(&[0xEB, 0x00]); // jmp done
    let done_rel = program.pos() - 1;
    let callee = program.pos();
    emit_producer(program, state);
    program.push(&[0xC3]); // ret
    let done = program.pos();
    let callee_rip = GUEST_RIP_X64 + callee as u64;
    program.bytes[callee_imm..callee_imm + 8].copy_from_slice(&callee_rip.to_le_bytes());
    program.patch_i8(done_rel, done);
}

fn emit_multi_call_continuation_case(program: &mut Program, state: StateKind) {
    program.mark();
    program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call shared callee
    let call1_rel = program.pos() - 4;
    emit_consumer(program, state);
    program.push(&[0x48, 0x8D, 0x76, 0x20]); // lea rsi, [rsi+0x20]
    program.mark();
    program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call shared callee again
    let call2_rel = program.pos() - 4;
    emit_consumer(program, state);
    program.push(&[0xEB, 0x00]); // jmp done
    let done_rel = program.pos() - 1;
    let callee = program.pos();
    emit_producer(program, state);
    program.push(&[0xC3]); // ret
    let done = program.pos();
    program.patch_i32(call1_rel, callee);
    program.patch_i32(call2_rel, callee);
    program.patch_i8(done_rel, done);
}

fn emit_nested_call_continuation_case(program: &mut Program, state: StateKind) {
    program.mark();
    program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call outer
    let outer_rel = program.pos() - 4;
    emit_consumer(program, state); // main continuation after outer returns.
    program.push(&[0xEB, 0x00]); // jmp done
    let done_rel = program.pos() - 1;
    let outer = program.pos();
    program.mark();
    program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // outer: call inner
    let inner_rel = program.pos() - 4;
    emit_consumer(program, state); // outer continuation after inner returns.
    program.push(&[0xC3]); // ret to main continuation
    let inner = program.pos();
    emit_producer(program, state);
    program.push(&[0xC3]); // ret to outer continuation
    let done = program.pos();
    program.patch_i32(outer_rel, outer);
    program.patch_i32(inner_rel, inner);
    program.patch_i8(done_rel, done);
}

fn emit_multi_pred_join_case(program: &mut Program, state: StateKind) {
    program.mark();
    program
        .bytes
        .extend_from_slice(&[taken_jcc_opcode(state), 0x00]); // taken path to join
    let rel = program.pos() - 1;
    emit_opposite_producer(program, state);
    program.push(&[0xEB, 0x00]); // second predecessor also targets join, for liveness joins
    let fallthrough_rel = program.pos() - 1;
    let join = program.pos();
    program.patch_i8(rel, join);
    program.patch_i8(fallthrough_rel, join);
    emit_consumer(program, state);
}

fn emit_shared_flag_join_case(program: &mut Program) {
    program.push(&[0x75, 0x00]); // jne alternate; both supported producers clear ZF
    let alternate_rel = program.pos() - 1;
    program.push(&[0x48, 0x01, 0xD6]); // add rsi, rdx
    let join = program.pos();
    program.push(&[0x4C, 0x89, 0x07]); // join: mov [rdi], r8; faults on the RO page
    program.push(&[0x48, 0x83, 0x06, 0x01]); // later RMW keeps the ADD flags fault-live
    program.push(&[0xEB, 0x00]); // jmp done
    let done_rel = program.pos() - 1;
    let alternate = program.pos();
    program.patch_i8(alternate_rel, alternate);
    program.push(&[0x48, 0x01, 0xD6]); // same ADD recipe on the taken path
    program.push(&[0xEB, 0x00]); // jmp join
    let join_rel = program.pos() - 1;
    program.patch_i8(join_rel, join);
    let done = program.pos();
    program.patch_i8(done_rel, done);
}

fn emit_hidden_jcc_target_case_inner(
    program: &mut Program,
    state: StateKind,
    force_fault_after_empty_consumer: bool,
) {
    program.mark();
    program
        .bytes
        .extend_from_slice(&[taken_jcc_opcode(state), 0x00]);
    let rel = program.pos() - 1;
    emit_opposite_producer(program, state);
    program.push(&[0xEB, 0x00]); // skip the hidden target on the fallthrough path.
    let done_rel = program.pos() - 1;
    let target = program.pos();
    program.patch_i8(rel, target);
    emit_consumer(program, state);
    emit_fault_after_empty_consumer(program, state, force_fault_after_empty_consumer);
    let done = program.pos();
    program.patch_i8(done_rel, done);
}

fn emit_hidden_backedge_target_case_inner(
    program: &mut Program,
    state: StateKind,
    force_fault_after_empty_consumer: bool,
) {
    program.push(&[0x41, 0xBF, 0x02, 0x00, 0x00, 0x00]); // mov r15d, 2
    let loop_target = program.pos();
    emit_consumer(program, state);
    emit_fault_after_empty_consumer(program, state, force_fault_after_empty_consumer);
    program.push(&[0x48, 0x8D, 0x76, 0x20]); // lea rsi, [rsi+0x20]
    emit_opposite_producer(program, state);
    program.push(&[0x41, 0xFF, 0xCF]); // dec r15d
    program.mark();
    program.bytes.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]);
    let rel = program.pos() - 4;
    program.patch_i32(rel, loop_target);
}

// CF consumer hidden behind a CF-kill on the linear path into the transfer
// target. Producer leaves x86 CF=1 (NZCV.C inverted in cross86). The taken
// `js target` enters a hidden region whose first instruction kills CF, and
// the CF read sits only on a non-linear (taken) successor.
fn emit_hidden_cf_behind_kill_case(program: &mut Program, state: StateKind) {
    // Producer (already emitted) set CF inverted. Branch into the hidden region.
    program.mark();
    program.bytes.extend_from_slice(&[0x78, 0x00]); // js target (SF=1 -> taken)
    let to_target = program.pos() - 1;
    // Fallthrough region (not taken at runtime): jump over everything to done.
    program.push(&[0xEB, 0x00]);
    let fallthrough_done = program.pos() - 1;

    let target = program.pos();
    program.patch_i8(to_target, target);
    // Re-establish CF=1 at the hidden entry, then immediately branch to the
    // deeper region. The forward scan from `target` sees `stc` (writes CF),
    // then an unconditional jmp (non-linear) and stops; the live CF read is in
    // `deeper`, reachable only across that jmp.
    program.push(&[0xF9]); // stc -> CF=1
    program.mark();
    program.bytes.extend_from_slice(&[0xEB, 0x00]); // jmp deeper
    let to_deeper = program.pos() - 1;

    let deeper = program.pos();
    program.patch_i8(to_deeper, deeper);
    emit_consumer(program, state); // reads CF (setb / lahf)
    program.push(&[0xEB, 0x00]); // jmp done
    let deeper_done = program.pos() - 1;

    let done = program.pos();
    program.patch_i8(fallthrough_done, done);
    program.patch_i8(deeper_done, done);
}

// CF consumer hidden behind a conditional branch at the hidden entry. The
// linear fallthrough from the entry kills CF before any read, so a forward
// scan that walks the fallthrough wrongly concludes "no CF needed"; but the
// inner taken edge reaches a CF read before any kill. This is the shape the
// V8/CPython loop hit.
fn emit_hidden_cf_behind_jcc_case(program: &mut Program, state: StateKind) {
    // Producer (already emitted) set CF inverted. Branch into the hidden region.
    program.mark();
    program.bytes.extend_from_slice(&[0x78, 0x00]); // js target (SF=1 -> taken)
    let to_target = program.pos() - 1;
    program.push(&[0xEB, 0x00]); // fallthrough region -> done
    let fallthrough_done = program.pos() - 1;

    let target = program.pos();
    program.patch_i8(to_target, target);
    // Hidden entry: a CF-independent conditional branch (jz, reads ZF only).
    // Producer's `sub rax,1` left ZF=0, so jz is NOT taken -> falls through.
    // But we want the CONSUMER on the taken side reached before any kill, and
    // the fallthrough killing CF. To actually exercise the consumer at runtime
    // we make the branch taken: use `jns` (SF=0? no). Instead set up so the
    // taken edge runs. Use test to force the branch direction deterministically.
    program.push(&[0x0F, 0x85, 0x00, 0x00, 0x00, 0x00]); // jnz deeper (ZF=0 -> taken)
    let to_deeper = program.pos() - 4;
    // Fallthrough path (not taken at runtime): kill CF, then jump to done.
    program.push(&[0x48, 0x83, 0xC0, 0x01]); // add rax, 1 -> kills CF
    program.push(&[0xEB, 0x00]); // jmp done
    let ft_done = program.pos() - 1;

    let deeper = program.pos();
    program.patch_i32(to_deeper, deeper);
    emit_consumer(program, state); // reads CF before any kill on this path
    program.push(&[0xEB, 0x00]); // jmp done
    let deeper_done = program.pos() - 1;

    let done = program.pos();
    program.patch_i8(fallthrough_done, done);
    program.patch_i8(ft_done, done);
    program.patch_i8(deeper_done, done);
}

fn emit_hidden_call_continuation_case_inner(
    program: &mut Program,
    state: StateKind,
    force_fault_after_empty_consumer: bool,
) {
    program.mark();
    program.bytes.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call callee
    let rel = program.pos() - 4;
    emit_consumer(program, state);
    emit_fault_after_empty_consumer(program, state, force_fault_after_empty_consumer);
    program.push(&[0xEB, 0x00]); // jmp done
    let done_rel = program.pos() - 1;
    let callee = program.pos();
    emit_producer(program, state);
    program.push(&[0xC3]); // ret to the hidden continuation.
    let done = program.pos();
    program.patch_i32(rel, callee);
    program.patch_i8(done_rel, done);
}

fn emit_fault_after_empty_consumer(
    program: &mut Program,
    state: StateKind,
    force_fault_after_empty_consumer: bool,
) {
    if force_fault_after_empty_consumer && state == StateKind::AllRegs {
        program.push(&[0x48, 0x89, 0x06]); // mov [rsi], rax
    }
}

fn emit_setcc_backedge_case(program: &mut Program, layout: LayoutKind) {
    emit_setcc_backedge_loop_prefix(program);
    if layout == LayoutKind::Expanded {
        emit_frontier_fanout(program, 96);
    }
    program.push(&[0x4C, 0x89, 0x06]); // mov [rsi], r8
}

fn emit_many_frontier_setcc_case(program: &mut Program) {
    program.push(&[0x31, 0xC0]); // xor eax, eax
    program.push(&[0xFF, 0xC0]); // inc eax: ZF=0 for the frontier fanout below
    program.push(&[0x89, 0xC2]); // mov edx, eax

    program.push(&[0x39, 0xC2]); // cmp edx, eax
    program.push(&[0x0F, 0x94, 0xC0]); // sete al
    program.push(&[0x84, 0xC0]); // test al, al
    program.mark();
    program.bytes.extend_from_slice(&[0x75, 0x05]); // jne good
    let good_rel = program.pos() - 1;
    program.push(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    program.mark();
    program.bytes.extend_from_slice(&[0xEB, 0x06]); // jmp done
    let done_rel = program.pos() - 1;
    let good = program.pos();
    program.patch_i8(good_rel, good);
    program.push(&[0x41, 0xB8, 0x6D, 0x6F, 0x6B, 0x21]); // mov r8d, 0x216b6f6d
    let done = program.pos();
    program.patch_i8(done_rel, done);
    emit_frontier_fanout(program, 18);
    program.push(&[0x4C, 0x89, 0x06]); // mov [rsi], r8
}

fn emit_cf_live_past_jcc_case(program: &mut Program, state: StateKind) {
    program.push(&[0x48, 0xC7, 0xC7, 0xFE, 0xFF, 0xFF, 0xFF]); // mov rdi, -2
    program.push(&[0xBE, 0x01, 0x00, 0x00, 0x00]); // mov esi, 1
    program.push(&[0x48, 0x39, 0xF7]); // cmp rdi, rsi: x86 CF=0, ARM C=1
    program.mark();
    program.bytes.extend_from_slice(&[0x75, 0x00]); // jne target
    let target_rel = program.pos() - 1;
    program.push(&[0x90]);
    program.push(&[0x90]);
    program.push(&[0x90]);
    let target = program.pos();
    program.patch_i8(target_rel, target);
    match state {
        StateKind::ArithmeticFlags => program.push(&[0x0F, 0x9C, 0xC1]), // setl cl
        StateKind::LazyParityAuxFlags => program.push(&[0x0F, 0x9A, 0xC1]), // setp cl
        _ => unreachable!("unsupported same-source flag consumer"),
    }
}

fn emit_setcc_backedge_loop_prefix(program: &mut Program) {
    program.push(&[0x48, 0xB8]);
    program.push_raw(&0xffff_ffff_0000_009du64.to_le_bytes()); // mov rax, first non-match
    program.push(&[0x48, 0x89, 0x07]); // mov [rdi], rax
    program.push(&[0x48, 0xBA]);
    program.push_raw(&0x0000_0007_0000_0005u64.to_le_bytes()); // mov rdx, match value
    program.push(&[0x48, 0x89, 0x57, 0x08]); // mov [rdi+8], rdx
    program.push(&[0x48, 0x89, 0xF9]); // mov rcx, rdi
    program.push(&[0x41, 0xBA, 0x02, 0x00, 0x00, 0x00]); // mov r10d, 2

    let loop_start = program.pos();
    program.push(&[0x48, 0x8B, 0x01]); // mov rax, [rcx]
    program.push(&[0x48, 0x39, 0xC2]); // cmp rdx, rax
    program.push(&[0x0F, 0x94, 0xC0]); // sete al
    program.push(&[0x84, 0xC0]); // test al, al
    program.mark();
    program.bytes.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne match
    let match_rel = program.pos() - 4;
    program.push(&[0x48, 0x83, 0xC1, 0x08]); // add rcx, 8
    program.push(&[0x41, 0xFF, 0xCA]); // dec r10d
    program.mark();
    program.bytes.extend_from_slice(&[0x0F, 0x85, 0, 0, 0, 0]); // jne loop
    let loop_rel = program.pos() - 4;
    program.push(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    program.mark();
    program.bytes.extend_from_slice(&[0xE9, 0, 0, 0, 0]); // jmp done
    let done_rel = program.pos() - 4;

    let match_target = program.pos();
    program.push(&[0x49, 0xB8]);
    program.push_raw(&0x1234_5678_9abc_def0u64.to_le_bytes()); // mov r8, good
    let done = program.pos();
    program.patch_i32(match_rel, match_target);
    program.patch_i32(loop_rel, loop_start);
    program.patch_i32(done_rel, done);
}

fn emit_frontier_fanout(program: &mut Program, count: usize) {
    for _ in 0..count {
        program.push(&[0x74, 0x01]); // jz target-after-nop (not taken at runtime)
        program.push(&[0x90]); // skipped target separator; next instruction is a branch target
    }
}

fn emit_opposite_producer(program: &mut Program, state: StateKind) {
    match state {
        StateKind::ArithmeticFlags => {
            program.push(&[0x48, 0x31, 0xC0]); // xor rax, rax: ZF/PF set, CF/SF/OF clear
        }
        StateKind::LogicFlags => {
            program.push(&[0x49, 0xC7, 0xC0, 0x00, 0x00, 0x00, 0x00]); // mov r8,0
            program.push(&[0x4D, 0x85, 0xC0]); // test r8,r8: ZF/PF set
            program.push(&[0x49, 0xC7, 0xC0, 0x01, 0x00, 0x00, 0x00]); // mov r8,1; flags unchanged
        }
        StateKind::LazyParityAuxFlags => {
            program.push(&[0xB0, 0x10]); // mov al, 0x10
            program.push(&[0xFE, 0xC0]); // inc al: AF clear, PF set
        }
        StateKind::NarrowCompareFlags => {
            program.push(&[0x49, 0xB9]);
            program.push_raw(&0x8877_6655_4433_220fu64.to_le_bytes()); // mov r9, imm64
            program.push(&[0x41, 0x80, 0xF9, 0x10]); // cmp r9b, 0x10: CF set
        }
        StateKind::LargeCompareFlags => {
            program.push(&[0x41, 0xBD]);
            program.push_raw(&0x1234_5678u32.to_le_bytes()); // mov r13d, 0x12345678
            program.push(&[0x41, 0x81, 0xFD]);
            program.push_raw(&0x1234_5678u32.to_le_bytes()); // cmp r13d, 0x12345678: ZF set
        }
        StateKind::Gpr => {
            program.push(&[0x49, 0xB8]);
            program.push_raw(&0xffff_ffff_ffff_ffffu64.to_le_bytes()); // mov r8, -1
            program.push(&[0x49, 0xB9]);
            program.push_raw(&0x1111_1111_1111_1111u64.to_le_bytes()); // mov r9, imm64
        }
        StateKind::Xmm => {
            program.push(&[0x66, 0x0F, 0xEF, 0xD2]); // pxor xmm2, xmm2
        }
        StateKind::AllRegs => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn case_for(transfer: TransferKind, state: StateKind) -> BranchStateCase {
        factored_case(
            transfer,
            state,
            EventKind::Complete,
            LayoutKind::Compact,
            RewriteKind::Plain,
        )
    }

    fn factored_case(
        transfer: TransferKind,
        state: StateKind,
        event: EventKind,
        layout: LayoutKind,
        rewrite: RewriteKind,
    ) -> BranchStateCase {
        generate_branch_state_cases()
            .into_iter()
            .find(|case| {
                case.factors
                    == CaseFactors {
                        transfer,
                        state,
                        event,
                        layout,
                        rewrite,
                    }
            })
            .unwrap_or_else(|| {
                panic!(
                    "missing case {}/{}/{}/{}/{}",
                    transfer.label(),
                    state.label(),
                    event.label(),
                    layout.label(),
                    rewrite.label(),
                )
            })
    }

    fn short_branch_target(bytes: &[u8], opcode: u8) -> usize {
        let branch = bytes
            .windows(2)
            .position(|window| window[0] == opcode)
            .unwrap_or_else(|| panic!("missing short branch opcode {opcode:#x}"));
        let rel = bytes[branch + 1] as i8 as isize;
        (branch as isize + 2 + rel) as usize
    }

    fn near_branch_target(bytes: &[u8], opcode: u8) -> usize {
        let branch = bytes
            .windows(6)
            .position(|window| window[0] == 0x0f && window[1] == opcode)
            .unwrap_or_else(|| panic!("missing near branch opcode 0f {opcode:#x}"));
        let rel = i32::from_le_bytes(bytes[branch + 2..branch + 6].try_into().unwrap());
        (branch as isize + 6 + rel as isize) as usize
    }

    fn rel_call_target(bytes: &[u8]) -> (usize, usize) {
        let call = bytes
            .iter()
            .position(|byte| *byte == 0xe8)
            .expect("missing rel32 call");
        let rel = i32::from_le_bytes(bytes[call + 1..call + 5].try_into().unwrap());
        let next = call + 5;
        (next, (next as isize + rel as isize) as usize)
    }

    #[test]
    fn hidden_abi_entry_cases_are_generated_for_all_state_kinds() {
        for state in StateKind::ALL {
            for transfer in [
                TransferKind::HiddenJccTarget,
                TransferKind::HiddenBackedgeTarget,
                TransferKind::HiddenCallContinuation,
            ] {
                for event in [EventKind::Complete, EventKind::MemoryFault] {
                    let case = factored_case(
                        transfer,
                        state,
                        event,
                        LayoutKind::Compact,
                        RewriteKind::Plain,
                    );
                    assert!(case.name.contains(transfer.label()));
                    assert!(case.name.contains(state.label()));
                    assert!(case.name.contains(event.label()));
                }
            }
        }
    }

    #[test]
    fn nonreturning_call_keeps_inline_payload_out_of_instruction_starts() {
        let case = case_for(TransferKind::NonReturningCall, StateKind::ArithmeticFlags);
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];
        let call = bytes
            .windows(6)
            .position(|window| window[0] == 0xE8 && window[5] == 0xCF)
            .expect("missing call followed by inline payload");
        let return_address = call + 5;
        let rel = i32::from_le_bytes(bytes[call + 1..call + 5].try_into().unwrap());
        let callee = (return_address as isize + rel as isize) as usize;

        assert_eq!(bytes[return_address], 0xCF);
        assert_eq!(case.request.instruction_starts[return_address], 0);
        assert_eq!(case.request.instruction_starts[callee], 1);
    }

    #[test]
    fn hidden_jcc_target_is_a_non_primary_instruction_start() {
        let case = case_for(TransferKind::HiddenJccTarget, StateKind::LazyParityAuxFlags);
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];
        let target = short_branch_target(bytes, taken_jcc_opcode(StateKind::LazyParityAuxFlags));

        assert_ne!(target, 0);
        assert_eq!(case.request.instruction_starts[target], 1);
        assert_ne!(bytes[target], 0x90, "target should be the consumer body");
    }

    #[test]
    fn hidden_backedge_target_is_a_non_primary_instruction_start() {
        let case = case_for(
            TransferKind::HiddenBackedgeTarget,
            StateKind::ArithmeticFlags,
        );
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];
        let target = near_branch_target(bytes, 0x85);

        assert_ne!(target, 0);
        assert_eq!(case.request.instruction_starts[target], 1);
        assert_eq!(bytes[target], 0x9f, "backedge target should read flags");
    }

    #[test]
    fn hidden_call_continuation_is_a_non_primary_instruction_start() {
        let case = case_for(
            TransferKind::HiddenCallContinuation,
            StateKind::NarrowCompareFlags,
        );
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];
        let (continuation, callee) = rel_call_target(bytes);

        assert_ne!(continuation, 0);
        assert_ne!(callee, continuation);
        assert_eq!(case.request.instruction_starts[continuation], 1);
        assert_eq!(
            bytes[continuation], 0x9f,
            "call continuation should consume returned flags"
        );
    }

    #[test]
    fn narrow_compare_branch_requires_carry_and_zero() {
        let case = case_for(TransferKind::TakenJcc, StateKind::NarrowCompareFlags);
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];

        assert!(
            bytes
                .windows(5)
                .any(|window| window == [0x41, 0x80, 0xf9, 0x10, 0x77]),
            "narrow compare coverage must exercise adjacent cmp r8,imm8; ja"
        );
        assert!(
            bytes.windows(1).any(|window| window == [0x9f]),
            "the destination must read the complete deferred flag state"
        );
    }

    #[test]
    fn rsp_memory_indirect_call_uses_pre_push_stack_slot() {
        for state in StateKind::ALL {
            let case = case_for(TransferKind::RspMemoryIndirectCallRet, state);
            let bytes = &case.request.code_bytes[..case.request.code_len as usize];
            let call = bytes
                .windows(4)
                .position(|window| window == [0xff, 0x54, 0x24, 0x58])
                .expect("missing call qword [rsp+0x58]");
            let good_slot = bytes
                .windows(5)
                .position(|window| window == [0x48, 0x89, 0x44, 0x24, 0x58])
                .expect("missing good target stack slot store");
            let bad_slot = bytes
                .windows(5)
                .position(|window| window == [0x48, 0x89, 0x44, 0x24, 0x50])
                .expect("missing post-push alias trap slot store");

            assert!(good_slot < bad_slot && bad_slot < call);
            assert_eq!(
                &bytes[call..call + 4],
                &[0xff, 0x54, 0x24, 0x58],
                "the transfer must exercise an RSP-relative memory call target"
            );
            assert!(
                bytes
                    .windows(5)
                    .any(|window| window == [0xb8, 0x91, 0, 0, 0]),
                "the post-push alias slot must contain a bad target"
            );
        }
    }

    #[test]
    fn memory_indirect_jump_covers_scratch_heavy_flag_publication() {
        let case = case_for(
            TransferKind::MemoryIndirectJmp,
            StateKind::LargeCompareFlags,
        );
        let bytes = &case.request.code_bytes[..case.request.code_len as usize];

        assert!(
            bytes
                .windows(7)
                .any(|window| window == [0x41, 0x81, 0xFD, 0x78, 0x56, 0x34, 0x12]),
            "case must defer a CMP immediate that needs reconstruction scratch"
        );
        assert!(
            bytes.windows(2).any(|window| window == [0xFF, 0x27]),
            "case must load the transfer target from memory"
        );
    }

    #[test]
    fn hidden_fault_cases_target_readonly_tail() {
        for transfer in [
            TransferKind::HiddenJccTarget,
            TransferKind::HiddenCallContinuation,
        ] {
            let case = factored_case(
                transfer,
                StateKind::LazyParityAuxFlags,
                EventKind::MemoryFault,
                LayoutKind::Compact,
                RewriteKind::Plain,
            );
            assert_eq!(case.request.mem_layout, MemoryLayout::ReadWriteThenReadOnly);
            assert_eq!(case.request.mem_len, (MAX_HOST_PAGE_SIZE * 2) as u32);
            assert_eq!(
                case.request.gpr[RSI],
                case.request.mem_base + MAX_HOST_PAGE_SIZE as u64,
                "{transfer:?} should fault on the hidden target consumer's first store"
            );
        }
    }

    #[test]
    fn hidden_backedge_fault_case_faults_after_loop_reentry() {
        let case = factored_case(
            TransferKind::HiddenBackedgeTarget,
            StateKind::ArithmeticFlags,
            EventKind::MemoryFault,
            LayoutKind::Compact,
            RewriteKind::Plain,
        );
        assert_eq!(case.request.mem_layout, MemoryLayout::ReadWriteThenReadOnly);
        assert_eq!(case.request.mem_len, (MAX_HOST_PAGE_SIZE * 2) as u32);
        assert_eq!(
            case.request.gpr[RSI],
            case.request.mem_base + MAX_HOST_PAGE_SIZE as u64 - 0x20,
            "first pass writes RW memory; backedge pass faults after lea advances RSI"
        );

        let bytes = &case.request.code_bytes[..case.request.code_len as usize];
        let target = near_branch_target(bytes, 0x85);
        assert_ne!(target, 0);
        assert_eq!(case.request.instruction_starts[target], 1);
    }

    #[test]
    fn shared_flag_join_faults_from_the_taken_predecessor() {
        for state in [StateKind::ArithmeticFlags, StateKind::LazyParityAuxFlags] {
            let case = factored_case(
                TransferKind::SharedFlagJoin,
                state,
                EventKind::MemoryFault,
                LayoutKind::Compact,
                RewriteKind::Plain,
            );
            assert_eq!(case.request.mem_layout, MemoryLayout::ReadWriteThenReadOnly);
            assert_eq!(
                case.request.gpr[RDI],
                case.request.mem_base + MAX_HOST_PAGE_SIZE as u64
            );
            let bytes = &case.request.code_bytes[..case.request.code_len as usize];
            let target = short_branch_target(bytes, 0x75);
            assert_eq!(case.request.instruction_starts[target], 1);
            assert_eq!(&bytes[target..target + 3], &[0x48, 0x01, 0xD6]);
        }
    }

    #[test]
    fn shared_flag_join_complete_event_keeps_rsi_mapped() {
        let case = case_for(TransferKind::SharedFlagJoin, StateKind::ArithmeticFlags);

        assert_eq!(case.request.gpr[RDX], 0);
        assert_eq!(case.request.mem_layout, MemoryLayout::ReadWrite);
    }

    #[test]
    fn expanded_layout_reuses_the_setcc_backedge_topology() {
        let compact = case_for(TransferKind::SetccBackedgeLoop, StateKind::Gpr);
        let expanded = factored_case(
            TransferKind::SetccBackedgeLoop,
            StateKind::Gpr,
            EventKind::Complete,
            LayoutKind::Expanded,
            RewriteKind::Plain,
        );

        assert!(expanded.request.code_len > compact.request.code_len);
        assert!(expanded.name.contains(LayoutKind::Expanded.label()));
    }

    #[test]
    fn copy_lea_rewrite_has_normal_and_fault_events() {
        for event in [EventKind::Complete, EventKind::MemoryFault] {
            let case = factored_case(
                TransferKind::Fallthrough,
                StateKind::Gpr,
                event,
                LayoutKind::Compact,
                RewriteKind::CopyLea,
            );
            let bytes = &case.request.code_bytes[..case.request.code_len as usize];

            assert!(bytes.starts_with(&[0x4D, 0x89, 0xE9, 0x48, 0x8D]));
            assert_eq!(case.request.gpr[RSI], 0);
            assert_eq!(case.request.gpr[R13], case.request.mem_base + 0x300);
            assert_eq!(case.request.gpr[RDI] == 0, event == EventKind::MemoryFault);
        }
    }

    #[test]
    fn copy_rewrite_composes_with_gpr_transfers() {
        for transfer in [
            TransferKind::TakenJcc,
            TransferKind::DirectCallTarget,
            TransferKind::HiddenJccTarget,
        ] {
            let case = factored_case(
                transfer,
                StateKind::Gpr,
                EventKind::Complete,
                LayoutKind::Compact,
                RewriteKind::Copy,
            );
            let bytes = &case.request.code_bytes[..case.request.code_len as usize];

            assert!(bytes.starts_with(&[0x4D, 0x89, 0xE8]));
            assert!(case.name.contains(RewriteKind::Copy.label()));
        }

        let fault = factored_case(
            TransferKind::HiddenJccTarget,
            StateKind::Gpr,
            EventKind::MemoryFault,
            LayoutKind::Compact,
            RewriteKind::Copy,
        );
        assert_eq!(
            fault.request.mem_layout,
            MemoryLayout::ReadWriteThenReadOnly
        );
    }
}
