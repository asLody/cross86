use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cmp;
use core::sync::atomic::{AtomicUsize, Ordering};

use runtime::sync::SpinMutex;

use crate::abi;

pub(crate) const PR_GET_SECCOMP: i32 = 21;
pub(crate) const PR_SET_SECCOMP: i32 = 22;
pub(crate) const PR_SET_NO_NEW_PRIVS: i32 = 38;
pub(crate) const PR_GET_NO_NEW_PRIVS: i32 = 39;

pub(crate) const MODE_DISABLED: u32 = 0;
pub(crate) const MODE_STRICT: u32 = 1;
pub(crate) const MODE_FILTER: u32 = 2;

pub(crate) const OP_SET_MODE_STRICT: u32 = 0;
pub(crate) const OP_SET_MODE_FILTER: u32 = 1;
pub(crate) const OP_GET_ACTION_AVAIL: u32 = 2;
pub(crate) const OP_GET_NOTIF_SIZES: u32 = 3;

pub(crate) const FILTER_FLAG_TSYNC: u32 = 1 << 0;
pub(crate) const FILTER_FLAG_LOG: u32 = 1 << 1;
pub(crate) const FILTER_FLAG_SPEC_ALLOW: u32 = 1 << 2;
pub(crate) const FILTER_FLAG_NEW_LISTENER: u32 = 1 << 3;
pub(crate) const FILTER_FLAG_TSYNC_ESRCH: u32 = 1 << 4;

pub(crate) const RET_KILL_PROCESS: u32 = 0x8000_0000;
pub(crate) const RET_KILL_THREAD: u32 = 0x0000_0000;
pub(crate) const RET_TRAP: u32 = 0x0003_0000;
pub(crate) const RET_ERRNO: u32 = 0x0005_0000;
pub(crate) const RET_USER_NOTIF: u32 = 0x7fc0_0000;
pub(crate) const RET_TRACE: u32 = 0x7ff0_0000;
pub(crate) const RET_LOG: u32 = 0x7ffc_0000;
pub(crate) const RET_ALLOW: u32 = 0x7fff_0000;
pub(crate) const RET_ACTION_FULL: u32 = 0xffff_0000;
pub(crate) const RET_DATA: u32 = 0x0000_ffff;

pub(crate) const AUDIT_ARCH_X86_64: u32 = 0xc000_003e;
pub(crate) const AUDIT_ARCH_I386: u32 = 0x4000_0003;
pub(crate) const SYS_SECCOMP: i32 = 1;

const BPF_MAXINSNS: usize = 4096;
const BPF_MAX_INSNS_PER_PATH: usize = 32768;
const BPF_MULTI_FILTER_PENALTY: usize = 4;
const BPF_MEMWORDS: usize = 16;

const BPF_LD: u16 = 0x00;
const BPF_LDX: u16 = 0x01;
const BPF_ST: u16 = 0x02;
const BPF_STX: u16 = 0x03;
const BPF_ALU: u16 = 0x04;
const BPF_JMP: u16 = 0x05;
const BPF_RET: u16 = 0x06;
const BPF_MISC: u16 = 0x07;

const BPF_W: u16 = 0x00;
const BPF_H: u16 = 0x08;
const BPF_B: u16 = 0x10;
const BPF_IMM: u16 = 0x00;
const BPF_ABS: u16 = 0x20;
const BPF_MEM: u16 = 0x60;

const BPF_ADD: u16 = 0x00;
const BPF_SUB: u16 = 0x10;
const BPF_MUL: u16 = 0x20;
const BPF_DIV: u16 = 0x30;
const BPF_OR: u16 = 0x40;
const BPF_AND: u16 = 0x50;
const BPF_LSH: u16 = 0x60;
const BPF_RSH: u16 = 0x70;
const BPF_NEG: u16 = 0x80;
const BPF_MOD: u16 = 0x90;
const BPF_XOR: u16 = 0xa0;

const BPF_JA: u16 = 0x00;
const BPF_JEQ: u16 = 0x10;
const BPF_JGT: u16 = 0x20;
const BPF_JGE: u16 = 0x30;
const BPF_JSET: u16 = 0x40;
const BPF_K: u16 = 0x00;
const BPF_X: u16 = 0x08;
const BPF_A: u16 = 0x10;
const BPF_TAX: u16 = 0x00;
const BPF_TXA: u16 = 0x80;

#[derive(Clone, Debug)]
pub(crate) struct SeccompThreadStateHandle {
    inner: Arc<SeccompThreadShared>,
}

#[derive(Debug)]
struct SeccompThreadShared {
    state: SpinMutex<SeccompThreadState>,
    filter_count: AtomicUsize,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SeccompThreadState {
    no_new_privs: bool,
    mode: u32,
    filters: Vec<SeccompFilter>,
    total_instructions: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SeccompFilter {
    program: Vec<SockFilter>,
    should_log: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SockFilter {
    pub code: u16,
    pub jt: u8,
    pub jf: u8,
    pub k: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SeccompData {
    pub nr: u32,
    pub arch: u32,
    pub instruction_pointer: u64,
    pub args: [u64; 6],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SeccompDecision {
    Allow,
    Errno(i32),
    TraceNoTracer,
    Trap { data: u16 },
    KillProcess,
    KillThread,
}

impl Default for SeccompThreadStateHandle {
    fn default() -> Self {
        Self {
            inner: Arc::new(SeccompThreadShared::new(SeccompThreadState::default())),
        }
    }
}

impl SeccompThreadShared {
    fn new(state: SeccompThreadState) -> Self {
        let filter_count = state.filters.len();
        Self {
            state: SpinMutex::new(state),
            filter_count: AtomicUsize::new(filter_count),
        }
    }
}

impl SeccompThreadStateHandle {
    #[must_use]
    pub(crate) fn fork_from_parent(&self) -> Self {
        Self {
            inner: Arc::new(SeccompThreadShared::new(self.inner.state.lock().clone())),
        }
    }

    #[must_use]
    pub(crate) fn no_new_privs(&self) -> bool {
        self.inner.state.lock().no_new_privs
    }

    pub(crate) fn set_no_new_privs(&self) {
        self.inner.state.lock().no_new_privs = true;
    }

    #[must_use]
    pub(crate) fn mode(&self) -> u32 {
        self.inner.state.lock().mode
    }

    pub(crate) fn set_mode_strict(&self) {
        self.inner.state.lock().mode = MODE_STRICT;
    }

    #[must_use]
    pub(crate) fn snapshot(&self) -> SeccompThreadState {
        self.inner.state.lock().clone()
    }

    pub(crate) fn replace_with(&self, state: &SeccompThreadState) {
        *self.inner.state.lock() = state.clone();
        self.inner
            .filter_count
            .store(state.filters.len(), Ordering::Release);
    }

    pub(crate) fn install_filter(
        &self,
        flags: u32,
        program: Vec<SockFilter>,
    ) -> Result<SeccompThreadState, i32> {
        let mut state = self.inner.state.lock();
        if !state.no_new_privs {
            return Err(abi::EACCES);
        }

        let final_instructions = state.total_instructions
            + program.len()
            + state.filters.len() * BPF_MULTI_FILTER_PENALTY;
        if final_instructions > BPF_MAX_INSNS_PER_PATH {
            return Err(abi::ENOMEM);
        }

        state.total_instructions += program.len();
        state.mode = MODE_FILTER;
        state.filters.push(SeccompFilter {
            program,
            should_log: flags & FILTER_FLAG_LOG != 0,
        });
        self.inner
            .filter_count
            .store(state.filters.len(), Ordering::Release);
        Ok(state.clone())
    }

    #[must_use]
    pub(crate) fn filters_installed(&self) -> bool {
        self.inner.filter_count.load(Ordering::Acquire) != 0
    }

    pub(crate) fn evaluate(&self, data: SeccompData) -> SeccompDecision {
        if !self.filters_installed() {
            return SeccompDecision::Allow;
        }

        let state = self.inner.state.lock();
        if state.filters.is_empty() {
            return SeccompDecision::Allow;
        }

        let mut selected = None::<u32>;
        for filter in state.filters.iter().rev() {
            let result = run_filter(&filter.program, data);
            selected = Some(match selected {
                Some(current) if action_priority(result) >= action_priority(current) => current,
                _ => result,
            });
        }

        decision_from_result(selected.unwrap_or(RET_ALLOW))
    }
}

impl SeccompThreadState {
    #[must_use]
    pub(crate) fn tsync_compatible_with(&self, parent: &Self) -> bool {
        self.mode == MODE_DISABLED
            || (self.mode == parent.mode
                && self.filters.len() == parent.filters.len()
                && self
                    .filters
                    .iter()
                    .zip(parent.filters.iter())
                    .all(|(a, b)| a.program == b.program))
    }
}

pub(crate) fn strict_x86_64_filter() -> Vec<SockFilter> {
    let mut program = Vec::new();
    program.push(SockFilter {
        code: BPF_LD | BPF_W | BPF_ABS,
        jt: 0,
        jf: 0,
        k: 0,
    });
    for syscall in [
        0_u32,   // read
        1_u32,   // write
        15_u32,  // rt_sigreturn
        60_u32,  // exit
        231_u32, // exit_group
    ] {
        program.push(SockFilter {
            code: BPF_JMP | BPF_JEQ | BPF_K,
            jt: 0,
            jf: 1,
            k: syscall,
        });
        program.push(SockFilter {
            code: BPF_RET | BPF_K,
            jt: 0,
            jf: 0,
            k: RET_ALLOW,
        });
    }
    program.push(SockFilter {
        code: BPF_RET | BPF_K,
        jt: 0,
        jf: 0,
        k: RET_KILL_PROCESS,
    });
    program
}

pub(crate) fn action_available(action: u32) -> Result<(), i32> {
    match action {
        RET_KILL_PROCESS | RET_KILL_THREAD | RET_TRAP | RET_ERRNO | RET_LOG | RET_ALLOW => Ok(()),
        RET_USER_NOTIF | RET_TRACE => Err(abi::EOPNOTSUPP),
        _ => Err(abi::EOPNOTSUPP),
    }
}

pub(crate) fn validate_flags(flags: u32) -> Result<(), i32> {
    const SUPPORTED: u32 =
        FILTER_FLAG_TSYNC | FILTER_FLAG_LOG | FILTER_FLAG_SPEC_ALLOW | FILTER_FLAG_TSYNC_ESRCH;
    if flags & !SUPPORTED != 0 {
        return Err(abi::EINVAL);
    }
    if flags & FILTER_FLAG_TSYNC != 0
        && flags & FILTER_FLAG_NEW_LISTENER != 0
        && flags & FILTER_FLAG_TSYNC_ESRCH == 0
    {
        return Err(abi::EINVAL);
    }
    Ok(())
}

pub(crate) fn validate_program(program: &[SockFilter]) -> Result<(), i32> {
    if program.is_empty() || program.len() > BPF_MAXINSNS {
        return Err(abi::EINVAL);
    }

    for (pc, instruction) in program.iter().enumerate() {
        validate_instruction(program.len(), pc, *instruction)?;
    }
    Ok(())
}

fn validate_instruction(len: usize, pc: usize, instruction: SockFilter) -> Result<(), i32> {
    let class = instruction.code & 0x07;
    let mode = instruction.code & 0xe0;
    let size = instruction.code & 0x18;
    let op = instruction.code & 0xf0;
    let src = instruction.code & 0x08;

    match class {
        BPF_LD => match mode {
            BPF_IMM => ok_if(size == BPF_W),
            BPF_ABS => ok_if(size == BPF_W || size == BPF_H || size == BPF_B)
                .and_then(|()| validate_seccomp_load(instruction.k, size)),
            BPF_MEM => validate_mem(instruction.k),
            _ => Err(abi::EINVAL),
        },
        BPF_LDX => match mode {
            BPF_IMM => ok_if(size == BPF_W),
            BPF_MEM => validate_mem(instruction.k),
            _ => Err(abi::EINVAL),
        },
        BPF_ST | BPF_STX => validate_mem(instruction.k),
        BPF_ALU => match op {
            BPF_ADD | BPF_SUB | BPF_MUL | BPF_OR | BPF_AND | BPF_LSH | BPF_RSH | BPF_NEG
            | BPF_XOR => Ok(()),
            BPF_DIV | BPF_MOD if src == BPF_K && instruction.k == 0 => Err(abi::EINVAL),
            BPF_DIV | BPF_MOD => Ok(()),
            _ => Err(abi::EINVAL),
        },
        BPF_JMP => match op {
            BPF_JA => {
                let target = pc
                    .checked_add(1)
                    .and_then(|next| next.checked_add(instruction.k as usize));
                ok_if(target.is_some_and(|target| target < len))
            }
            BPF_JEQ | BPF_JGT | BPF_JGE | BPF_JSET => {
                validate_jump_target(len, pc, instruction.jt)?;
                validate_jump_target(len, pc, instruction.jf)
            }
            _ => Err(abi::EINVAL),
        },
        BPF_RET => ok_if((instruction.code & 0x18) == BPF_K || (instruction.code & 0x18) == BPF_A),
        BPF_MISC => match instruction.code & 0xf8 {
            BPF_TAX | BPF_TXA => Ok(()),
            _ => Err(abi::EINVAL),
        },
        _ => Err(abi::EINVAL),
    }
}

fn validate_seccomp_load(offset: u32, size: u16) -> Result<(), i32> {
    let width = match size {
        BPF_W => 4,
        BPF_H => 2,
        BPF_B => 1,
        _ => return Err(abi::EINVAL),
    };
    ok_if(
        (offset as usize)
            .checked_add(width)
            .is_some_and(|end| end <= 64),
    )
}

fn validate_mem(index: u32) -> Result<(), i32> {
    ok_if((index as usize) < BPF_MEMWORDS)
}

fn validate_jump_target(len: usize, pc: usize, offset: u8) -> Result<(), i32> {
    let target = pc + 1 + offset as usize;
    ok_if(target < len)
}

fn ok_if(condition: bool) -> Result<(), i32> {
    if condition { Ok(()) } else { Err(abi::EINVAL) }
}

fn run_filter(program: &[SockFilter], data: SeccompData) -> u32 {
    let mut pc = 0_usize;
    let mut a = 0_u32;
    let mut x = 0_u32;
    let mut mem = [0_u32; BPF_MEMWORDS];

    while let Some(instruction) = program.get(pc).copied() {
        pc += 1;
        let class = instruction.code & 0x07;
        let mode = instruction.code & 0xe0;
        let size = instruction.code & 0x18;
        let op = instruction.code & 0xf0;
        let src = instruction.code & 0x08;

        match class {
            BPF_LD => match mode {
                BPF_IMM => a = instruction.k,
                BPF_ABS => a = load_data(data, instruction.k, size),
                BPF_MEM => a = mem[instruction.k as usize],
                _ => return RET_KILL_PROCESS,
            },
            BPF_LDX => match mode {
                BPF_IMM => x = instruction.k,
                BPF_MEM => x = mem[instruction.k as usize],
                _ => return RET_KILL_PROCESS,
            },
            BPF_ST => mem[instruction.k as usize] = a,
            BPF_STX => mem[instruction.k as usize] = x,
            BPF_ALU => {
                let rhs = if src == BPF_X { x } else { instruction.k };
                a = match op {
                    BPF_ADD => a.wrapping_add(rhs),
                    BPF_SUB => a.wrapping_sub(rhs),
                    BPF_MUL => a.wrapping_mul(rhs),
                    BPF_DIV if rhs != 0 => a / rhs,
                    BPF_OR => a | rhs,
                    BPF_AND => a & rhs,
                    BPF_LSH => a.wrapping_shl(rhs),
                    BPF_RSH => a.wrapping_shr(rhs),
                    BPF_NEG => a.wrapping_neg(),
                    BPF_MOD if rhs != 0 => a % rhs,
                    BPF_XOR => a ^ rhs,
                    _ => return RET_KILL_PROCESS,
                };
            }
            BPF_JMP => match op {
                BPF_JA => pc += instruction.k as usize,
                BPF_JEQ | BPF_JGT | BPF_JGE | BPF_JSET => {
                    let rhs = if src == BPF_X { x } else { instruction.k };
                    let take = match op {
                        BPF_JEQ => a == rhs,
                        BPF_JGT => a > rhs,
                        BPF_JGE => a >= rhs,
                        BPF_JSET => (a & rhs) != 0,
                        _ => false,
                    };
                    pc += if take { instruction.jt } else { instruction.jf } as usize;
                }
                _ => return RET_KILL_PROCESS,
            },
            BPF_RET => {
                return if (instruction.code & 0x18) == BPF_A {
                    a
                } else {
                    instruction.k
                };
            }
            BPF_MISC => match instruction.code & 0xf8 {
                BPF_TAX => x = a,
                BPF_TXA => a = x,
                _ => return RET_KILL_PROCESS,
            },
            _ => return RET_KILL_PROCESS,
        }
    }

    RET_KILL_PROCESS
}

fn load_data(data: SeccompData, offset: u32, size: u16) -> u32 {
    let mut bytes = [0_u8; 64];
    bytes[0..4].copy_from_slice(&data.nr.to_ne_bytes());
    bytes[4..8].copy_from_slice(&data.arch.to_ne_bytes());
    bytes[8..16].copy_from_slice(&data.instruction_pointer.to_ne_bytes());
    for (index, arg) in data.args.iter().enumerate() {
        let start = 16 + index * 8;
        bytes[start..start + 8].copy_from_slice(&arg.to_ne_bytes());
    }

    let offset = offset as usize;
    match size {
        BPF_W => u32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap_or([0; 4])),
        BPF_H => u16::from_ne_bytes(bytes[offset..offset + 2].try_into().unwrap_or([0; 2])) as u32,
        BPF_B => bytes[offset] as u32,
        _ => RET_KILL_PROCESS,
    }
}

fn action_priority(result: u32) -> i16 {
    ((result & RET_ACTION_FULL) >> 16) as u16 as i16
}

fn decision_from_result(result: u32) -> SeccompDecision {
    match result & RET_ACTION_FULL {
        RET_ALLOW | RET_LOG | RET_USER_NOTIF => SeccompDecision::Allow,
        RET_ERRNO => SeccompDecision::Errno(cmp::min(result & RET_DATA, 4095) as i32),
        RET_TRACE => SeccompDecision::TraceNoTracer,
        RET_TRAP => SeccompDecision::Trap {
            data: (result & RET_DATA) as u16,
        },
        RET_KILL_THREAD => SeccompDecision::KillThread,
        RET_KILL_PROCESS => SeccompDecision::KillProcess,
        _ => SeccompDecision::KillProcess,
    }
}
