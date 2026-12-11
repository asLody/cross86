use alloc::vec::Vec;

use aarch64_ir::{
    SourceId, ValueId, X87CommitMetaOp, X87ComplexOp, X87StackIndex, X87WindowGuardOp,
};
use iced_x86::{Instruction, Mnemonic, OpKind, Register};

use crate::support::{instruction_class, validate_instruction_with_class};
use crate::{
    InstClass, LiftError, X87IntegerStoreSem, X87LoadSem, X87StackSem, X87StatusCompareSem,
    X87StoreSem,
};

use super::BlockBuilder;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum X87WindowMode {
    Double,
    Extended,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum X87SlotVal {
    F64 { value: ValueId, from_f32: bool },
    Ext80(ValueId),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) struct X87Window {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) push_mask: u8,
    pub(super) read_mask: u8,
    pub(super) check_round_nearest: bool,
    pub(super) check_mxcsr_rne: bool,
    pub(super) mode: X87WindowMode,
}

impl X87Window {
    #[inline]
    pub(super) const fn guard_op(self) -> X87WindowGuardOp {
        match self.mode {
            X87WindowMode::Double => X87WindowGuardOp::new(self.push_mask, self.read_mask, true)
                .with_check_mxcsr_rne(true),
            X87WindowMode::Extended => X87WindowGuardOp::new(
                self.push_mask,
                self.read_mask,
                self.check_round_nearest,
            )
            .with_ext80(true)
            .with_check_mxcsr_rne(self.check_mxcsr_rne),
        }
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum SimSlot {
    Unknown,
    Occupied,
    Empty,
}

struct WindowBuilder {
    start: usize,
    last_x87_end: usize,
    x87_count: usize,
    rel_top: u8,
    slots: [SimSlot; 8],
    push_mask: u8,
    read_mask: u8,
    check_round_nearest: bool,
    has_fp_load: bool,
    uses_hw_fp: bool,
    last_push_mask: u8,
    last_read_mask: u8,
    last_check_round_nearest: bool,
    last_uses_hw_fp: bool,
    last_x87_class: Option<InstClass>,
}

impl WindowBuilder {
    const fn new(start: usize) -> Self {
        Self {
            start,
            last_x87_end: start,
            x87_count: 0,
            rel_top: 0,
            slots: [SimSlot::Unknown; 8],
            push_mask: 0,
            read_mask: 0,
            check_round_nearest: false,
            has_fp_load: false,
            uses_hw_fp: false,
            last_push_mask: 0,
            last_read_mask: 0,
            last_check_round_nearest: false,
            last_uses_hw_fp: false,
            last_x87_class: None,
        }
    }

    fn finish(self, mode: X87WindowMode) -> Option<X87Window> {
        if self.x87_count >= 2 {
            Some(X87Window {
                start: self.start,
                end: self.last_x87_end,
                push_mask: self.last_push_mask,
                read_mask: self.last_read_mask,
                check_round_nearest: self.last_check_round_nearest,
                check_mxcsr_rne: self.last_uses_hw_fp,
                mode,
            })
        } else {
            None
        }
    }

    fn require_occupied(&mut self, st_index: u8) -> bool {
        let rel = (self.rel_top + st_index) & 7;
        match self.slots[rel as usize] {
            SimSlot::Empty => false,
            SimSlot::Occupied => true,
            SimSlot::Unknown => {
                self.read_mask |= 1_u8 << rel;
                self.slots[rel as usize] = SimSlot::Occupied;
                true
            }
        }
    }

    fn push(&mut self) -> bool {
        let new_top = self.rel_top.wrapping_sub(1) & 7;
        match self.slots[new_top as usize] {
            SimSlot::Occupied => false,
            SimSlot::Empty => {
                self.slots[new_top as usize] = SimSlot::Occupied;
                self.rel_top = new_top;
                true
            }
            SimSlot::Unknown => {
                self.push_mask |= 1_u8 << new_top;
                self.slots[new_top as usize] = SimSlot::Occupied;
                self.rel_top = new_top;
                true
            }
        }
    }

    fn write_slot(&mut self, st_index: u8) {
        let rel = (self.rel_top + st_index) & 7;
        self.slots[rel as usize] = SimSlot::Occupied;
    }

    fn pop(&mut self) {
        self.slots[self.rel_top as usize] = SimSlot::Empty;
        self.rel_top = (self.rel_top + 1) & 7;
    }

    fn try_step(&mut self, inst: &Instruction, class: InstClass, index: usize) -> bool {
        let saved_rel_top = self.rel_top;
        let saved_slots = self.slots;
        let saved_push_mask = self.push_mask;
        let saved_read_mask = self.read_mask;
        let saved_check_rc = self.check_round_nearest;
        let saved_has_fp_load = self.has_fp_load;
        let saved_uses_hw_fp = self.uses_hw_fp;

        if self.apply_x87(inst, class) {
            self.x87_count += 1;
            self.last_x87_end = index + 1;
            self.last_push_mask = self.push_mask;
            self.last_read_mask = self.read_mask;
            self.last_check_round_nearest = self.check_round_nearest;
            self.last_uses_hw_fp = self.uses_hw_fp;
            self.last_x87_class = Some(class);
            true
        } else {
            self.rel_top = saved_rel_top;
            self.slots = saved_slots;
            self.push_mask = saved_push_mask;
            self.read_mask = saved_read_mask;
            self.check_round_nearest = saved_check_rc;
            self.has_fp_load = saved_has_fp_load;
            self.uses_hw_fp = saved_uses_hw_fp;
            false
        }
    }

    fn apply_x87(&mut self, inst: &Instruction, class: InstClass) -> bool {
        match class {
            InstClass::X87Load(op) => match op {
                X87LoadSem::Float32 => {
                    if inst.op_count() == 1
                        && inst.op_kind(0) == OpKind::Memory
                        && inst.memory_size().size() == 4
                        && self.push()
                    {
                        self.has_fp_load = true;
                        self.uses_hw_fp = true;
                        true
                    } else {
                        false
                    }
                }
                X87LoadSem::Float64 => {
                    if inst.op_count() == 1
                        && inst.op_kind(0) == OpKind::Memory
                        && inst.memory_size().size() == 8
                        && self.push()
                    {
                        self.has_fp_load = true;
                        true
                    } else {
                        false
                    }
                }
                X87LoadSem::Stack => {
                    let Some(src) = st_operand(inst, 0) else {
                        return false;
                    };
                    inst.op_count() == 1 && self.require_occupied(src) && self.push()
                }
                X87LoadSem::Zero | X87LoadSem::One => {
                    if inst.op_count() == 0 && self.push() {
                        self.has_fp_load = true;
                        true
                    } else {
                        false
                    }
                }
                X87LoadSem::Log2Ten
                | X87LoadSem::Log2E
                | X87LoadSem::Pi
                | X87LoadSem::Log10Two
                | X87LoadSem::LnTwo => inst.op_count() == 0 && self.push(),
                X87LoadSem::Float80 | X87LoadSem::PackedBcd => false,
            },
            InstClass::X87LoadInteger => {
                if inst.op_count() == 1
                    && inst.op_kind(0) == OpKind::Memory
                    && matches!(inst.memory_size().size(), 2 | 4 | 8)
                    && self.push()
                {
                    if inst.memory_size().size() != 8 {
                        self.has_fp_load = true;
                    }
                    true
                } else {
                    false
                }
            }
            InstClass::X87Binary(_) => {
                let pops = matches!(
                    inst.mnemonic(),
                    Mnemonic::Faddp
                        | Mnemonic::Fmulp
                        | Mnemonic::Fsubp
                        | Mnemonic::Fsubrp
                        | Mnemonic::Fdivp
                        | Mnemonic::Fdivrp
                );
                let ok = match inst.op_count() {
                    1 if inst.op_kind(0) == OpKind::Memory => {
                        let size = inst.memory_size().size();
                        if size == 4 {
                            self.uses_hw_fp = true;
                        }
                        matches!(size, 4 | 8) && self.require_occupied(0)
                    }
                    2 => {
                        let (Some(dst), Some(src)) = (st_operand(inst, 0), st_operand(inst, 1))
                        else {
                            return false;
                        };
                        self.require_occupied(dst) && self.require_occupied(src)
                    }
                    _ => false,
                };
                if !ok {
                    return false;
                }
                if self.has_fp_load {
                    self.uses_hw_fp = true;
                }
                if pops {
                    self.pop();
                }
                true
            }
            InstClass::X87IntegerBinary(_) => {
                inst.op_count() == 1
                    && inst.op_kind(0) == OpKind::Memory
                    && matches!(inst.memory_size().size(), 2 | 4)
                    && self.require_occupied(0)
            }
            InstClass::X87Store(op) => {
                let pop = match op {
                    X87StoreSem::Store => false,
                    X87StoreSem::StorePop => true,
                    X87StoreSem::PackedBcd => return false,
                };
                if inst.op_count() != 1 {
                    return false;
                }
                if inst.op_kind(0) == OpKind::Memory {
                    match inst.memory_size().size() {
                        4 => {
                            if !self.require_occupied(0) {
                                return false;
                            }
                            self.check_round_nearest = true;
                            self.uses_hw_fp = true;
                        }
                        8 => {
                            if !self.require_occupied(0) {
                                return false;
                            }
                        }
                        _ => return false,
                    }
                    if pop {
                        self.pop();
                    }
                    return true;
                }
                let Some(target) = st_operand(inst, 0) else {
                    return false;
                };
                if !self.require_occupied(0) {
                    return false;
                }
                if target != 0 {
                    self.write_slot(target);
                }
                if pop {
                    self.pop();
                }
                true
            }
            InstClass::X87StoreInteger(op) => {
                if inst.op_count() != 1
                    || inst.op_kind(0) != OpKind::Memory
                    || !matches!(inst.memory_size().size(), 2 | 4 | 8)
                {
                    return false;
                }
                if !self.require_occupied(0) {
                    return false;
                }
                let (pop, truncate) = match op {
                    X87IntegerStoreSem::Store => (false, false),
                    X87IntegerStoreSem::StorePop => (true, false),
                    X87IntegerStoreSem::TruncatePop => (true, true),
                };
                if !truncate {
                    self.check_round_nearest = true;
                }
                if self.has_fp_load {
                    self.uses_hw_fp = true;
                }
                if pop {
                    self.pop();
                }
                true
            }
            InstClass::X87Stack(X87StackSem::Exchange) => {
                if inst.op_count() != 2 {
                    return false;
                }
                let Some(target) = st_operand(inst, 1) else {
                    return false;
                };
                self.require_occupied(0) && (target == 0 || self.require_occupied(target))
            }
            InstClass::X87Unary(_) => inst.op_count() == 0 && self.require_occupied(0),
            InstClass::X87Complex(X87ComplexOp::SquareRoot) => {
                inst.op_count() == 0 && self.require_occupied(0)
            }
            InstClass::X87Compare(op) => {
                if inst.op_count() != 2 {
                    return false;
                }
                let (Some(0), Some(src)) = (st_operand(inst, 0), st_operand(inst, 1)) else {
                    return false;
                };
                if !self.require_occupied(0) || !self.require_occupied(src) {
                    return false;
                }
                if self.has_fp_load {
                    self.uses_hw_fp = true;
                }
                if matches!(
                    op,
                    crate::X87CompareSem::QuietPop | crate::X87CompareSem::SignalingPop
                ) {
                    self.pop();
                }
                true
            }
            InstClass::X87StatusCompare(op) => {
                let pops = match op {
                    X87StatusCompareSem::Quiet | X87StatusCompareSem::Signaling => 0_u8,
                    X87StatusCompareSem::QuietPop | X87StatusCompareSem::SignalingPop => 1,
                    X87StatusCompareSem::QuietPopTwice | X87StatusCompareSem::SignalingPopTwice => {
                        2
                    }
                };
                let ok = match inst.op_count() {
                    0 => self.require_occupied(0) && self.require_occupied(1),
                    1 if inst.op_kind(0) == OpKind::Memory => {
                        let size = inst.memory_size().size();
                        if size == 4 {
                            self.uses_hw_fp = true;
                        }
                        matches!(size, 4 | 8) && self.require_occupied(0)
                    }
                    2 => {
                        let (Some(0), Some(src)) = (st_operand(inst, 0), st_operand(inst, 1))
                        else {
                            return false;
                        };
                        self.require_occupied(0) && self.require_occupied(src)
                    }
                    _ => false,
                };
                if !ok {
                    return false;
                }
                if self.has_fp_load {
                    self.uses_hw_fp = true;
                }
                for _ in 0..pops {
                    self.pop();
                }
                true
            }
            InstClass::X87IntegerStatusCompare(op) => {
                let pop = match op {
                    X87StatusCompareSem::Signaling => false,
                    X87StatusCompareSem::SignalingPop => true,
                    _ => return false,
                };
                if inst.op_count() != 1
                    || inst.op_kind(0) != OpKind::Memory
                    || !matches!(inst.memory_size().size(), 2 | 4)
                    || !self.require_occupied(0)
                {
                    return false;
                }
                if pop {
                    self.pop();
                }
                if self.has_fp_load {
                    self.uses_hw_fp = true;
                }
                true
            }
            InstClass::X87Test => {
                if inst.op_count() == 0 && self.require_occupied(0) {
                    if self.has_fp_load {
                        self.uses_hw_fp = true;
                    }
                    true
                } else {
                    false
                }
            }
            InstClass::X87ConditionalMove(_) => {
                if inst.op_count() != 2 {
                    return false;
                }
                let (Some(0), Some(src)) = (st_operand(inst, 0), st_operand(inst, 1)) else {
                    return false;
                };
                self.require_occupied(0) && self.require_occupied(src)
            }
            _ => false,
        }
    }
}

fn st_operand(inst: &Instruction, operand: u32) -> Option<u8> {
    if inst.op_kind(operand) != OpKind::Register {
        return None;
    }
    let reg = inst.op_register(operand);
    if !reg.is_st() {
        return None;
    }
    let number = reg.number();
    (number < 8).then_some(number as u8)
}

fn is_virtualizable_x87_class(class: InstClass) -> bool {
    matches!(
        class,
        InstClass::X87Load(
            X87LoadSem::Float32
                | X87LoadSem::Float64
                | X87LoadSem::Stack
                | X87LoadSem::Zero
                | X87LoadSem::One
                | X87LoadSem::Log2Ten
                | X87LoadSem::Log2E
                | X87LoadSem::Pi
                | X87LoadSem::Log10Two
                | X87LoadSem::LnTwo
        ) | InstClass::X87LoadInteger
            | InstClass::X87Binary(_)
            | InstClass::X87IntegerBinary(_)
            | InstClass::X87Store(X87StoreSem::Store | X87StoreSem::StorePop)
            | InstClass::X87StoreInteger(_)
            | InstClass::X87Stack(X87StackSem::Exchange)
            | InstClass::X87Unary(_)
            | InstClass::X87Complex(X87ComplexOp::SquareRoot)
            | InstClass::X87Compare(_)
            | InstClass::X87StatusCompare(_)
            | InstClass::X87IntegerStatusCompare(_)
            | InstClass::X87Test
            | InstClass::X87ConditionalMove(_)
    )
}

fn is_window_passthrough(inst: &Instruction, class: InstClass) -> bool {
    if inst.has_lock_prefix() {
        return false;
    }
    match class {
        InstClass::Nop => !matches!(
            inst.mnemonic(),
            Mnemonic::Fnop | Mnemonic::Feni | Mnemonic::Fdisi | Mnemonic::Fsetpm | Mnemonic::Frstpm
        ),
        InstClass::Lea
        | InstClass::Mov
        | InstClass::Exchange
        | InstClass::SignExtend
        | InstClass::ZeroExtend
        | InstClass::Bswap
        | InstClass::Movbe
        | InstClass::BitTest(_)
        | InstClass::Imul
        | InstClass::WideMultiply(_)
        | InstClass::Cbw
        | InstClass::Cwde
        | InstClass::Cdqe
        | InstClass::Cwd
        | InstClass::Cdq
        | InstClass::Cqo
        | InstClass::Rorx
        | InstClass::Andn
        | InstClass::Bzhi
        | InstClass::Bextr
        | InstClass::ParallelBitDeposit
        | InstClass::ParallelBitExtract
        | InstClass::Mulx
        | InstClass::ConditionalMove
        | InstClass::SetCondition
        | InstClass::Push
        | InstClass::Pop
        | InstClass::Leave
        | InstClass::Lahf
        | InstClass::Sahf
        | InstClass::ClearCarry
        | InstClass::SetCarry
        | InstClass::ComplementCarry
        | InstClass::ClearDirection
        | InstClass::SetDirection
        | InstClass::Prefetch(_)
        | InstClass::Binary(_)
        | InstClass::Adx(_)
        | InstClass::Unary(_)
        | InstClass::Shift(_)
        | InstClass::FunnelShift(_)
        | InstClass::BitScan(_)
        | InstClass::ZeroCount(_)
        | InstClass::PopulationCount
        | InstClass::Rotate(_)
        | InstClass::LowestBit(_)
        | InstClass::VariableShift(_)
        | InstClass::Xlat
        | InstClass::Crc32
        | InstClass::VectorHalfMove(_)
        | InstClass::VectorDuplicate(_)
        | InstClass::VectorByteMask
        | InstClass::VectorSignMask(_)
        | InstClass::VectorByteShuffle
        | InstClass::VectorExtract128
        | InstClass::VectorInsert128
        | InstClass::VectorBitExtract
        | InstClass::VectorBitInsert
        | InstClass::InsertPs
        | InstClass::VectorPermute128
        | InstClass::VectorPermuteDwords
        | InstClass::VectorPermuteQwords
        | InstClass::VectorShuffle2(_)
        | InstClass::VectorBroadcast128
        | InstClass::StoreNonTemporal
        | InstClass::VectorShuffle(_)
        | InstClass::VectorBlend(_)
        | InstClass::VectorVariableBlend(_)
        | InstClass::VectorMove256
        | InstClass::VectorLoadNonTemporal
        | InstClass::VectorStoreNonTemporal
        | InstClass::VectorMaskedMove(_)
        | InstClass::VectorZeroAll
        | InstClass::VectorZeroUpper
        | InstClass::VectorLogic(_)
        | InstClass::VectorTest(_)
        | InstClass::VectorSumAbsoluteDifferences
        | InstClass::VectorMinPosition
        | InstClass::VectorWindowedSad
        | InstClass::VectorBinary(_)
        | InstClass::VectorFpBinary(_)
        | InstClass::VectorFpAddSub(_)
        | InstClass::VectorFpHorizontal(_)
        | InstClass::VectorFpDot(_)
        | InstClass::VectorFpFma132(_)
        | InstClass::VectorFpFma213(_)
        | InstClass::VectorFpFma231(_)
        | InstClass::ScalarFpFma132(_)
        | InstClass::ScalarFpFma213(_)
        | InstClass::ScalarFpFma231(_)
        | InstClass::VectorFpSqrt(_)
        | InstClass::ScalarFpSqrt(_)
        | InstClass::VectorFpEstimate(_)
        | InstClass::ScalarFpEstimate(_)
        | InstClass::VectorFpRound(_)
        | InstClass::ScalarFpRound(_)
        | InstClass::VectorFpToSigned(_)
        | InstClass::VectorFpToSignedPair(_)
        | InstClass::VectorSignedToFp(_)
        | InstClass::VectorSignedToFpPair(_)
        | InstClass::VectorFpConvert(_)
        | InstClass::VectorFp16ToFp32
        | InstClass::VectorFp32ToFp16
        | InstClass::ScalarFpConvert(_)
        | InstClass::ScalarSignedToFp(_)
        | InstClass::ScalarFpToSigned(_)
        | InstClass::ScalarFpCompare(_)
        | InstClass::ScalarFpMaskCompare(_)
        | InstClass::VectorFpMaskCompare(_)
        | InstClass::ScalarFpMove(_)
        | InstClass::VectorUnary(_)
        | InstClass::VectorNarrow(_)
        | InstClass::VectorExtend(_)
        | InstClass::VectorHorizontal(_)
        | InstClass::VectorMultiply(_)
        | InstClass::VectorSign(_)
        | InstClass::VectorPermute(_)
        | InstClass::VectorBroadcast(_)
        | InstClass::VectorPermuteElements(_)
        | InstClass::VectorScalarMove(_)
        | InstClass::VectorInsertElement(_)
        | InstClass::VectorExtractElement(_)
        | InstClass::VectorShift(_)
        | InstClass::VectorVariableShift(_) => true,
        _ => false,
    }
}

fn reads_x87_exception_status(inst: &Instruction, last_x87_class: Option<InstClass>) -> bool {
    match inst.mnemonic() {
        Mnemonic::Fnstenv
        | Mnemonic::Fstenv
        | Mnemonic::Fnsave
        | Mnemonic::Fsave
        | Mnemonic::Fxsave
        | Mnemonic::Fxsave64
        | Mnemonic::Xsave
        | Mnemonic::Xsave64
        | Mnemonic::Xsaveopt
        | Mnemonic::Xsaveopt64
        | Mnemonic::Xsavec
        | Mnemonic::Xsavec64
        | Mnemonic::Fnstdw
        | Mnemonic::Fnstsg => true,
        Mnemonic::Fnstsw | Mnemonic::Fstsw => {
            let ax_after_compare = inst.op_count() == 1
                && inst.op_kind(0) == OpKind::Register
                && inst.op_register(0) == Register::AX
                && matches!(
                    last_x87_class,
                    Some(
                        InstClass::X87StatusCompare(_)
                            | InstClass::X87IntegerStatusCompare(_)
                            | InstClass::X87Test
                    )
                );
            !ax_after_compare
        }
        _ => false,
    }
}

pub(super) fn scan_windows(instructions: &[Instruction], mode: X87WindowMode) -> Vec<X87Window> {
    let mut windows = Vec::new();
    let mut current: Option<WindowBuilder> = None;

    for (index, inst) in instructions.iter().enumerate() {
        let class = instruction_class(inst.code());
        let has_static_trap = validate_instruction_with_class(inst, class).unwrap_or(true);
        if has_static_trap {
            if let Some(builder) = current.take().and_then(|b| b.finish(mode)) {
                windows.push(builder);
            }
            continue;
        }
        if is_virtualizable_x87_class(class) {
            if let Some(builder) = current.as_mut() {
                if builder.try_step(inst, class, index) {
                    continue;
                }
                if let Some(finished) = current.take().and_then(|b| b.finish(mode)) {
                    windows.push(finished);
                }
            }
            let mut fresh = WindowBuilder::new(index);
            if fresh.try_step(inst, class, index) {
                current = Some(fresh);
            }
        } else if is_window_passthrough(inst, class) {
            continue;
        } else if let Some(builder) = current.take() {
            if !reads_x87_exception_status(inst, builder.last_x87_class)
                && let Some(finished) = builder.finish(mode)
            {
                windows.push(finished);
            }
        }
    }

    if let Some(finished) = current.take().and_then(|b| b.finish(mode)) {
        windows.push(finished);
    }

    windows
}

pub(super) struct X87VirtualStack {
    active: bool,
    mode: X87WindowMode,
    next_is_fstp_m32: bool,
    rel_top: u8,
    entry_empty_mask: u8,
    entry_occupied_mask: u8,
    values: [Option<X87SlotVal>; 8],
    dirty_value_mask: u8,
    set_tag_mask: u8,
    clear_tag_mask: u8,
    clear_c1: bool,
}

impl X87VirtualStack {
    pub(super) const fn new() -> Self {
        Self {
            active: false,
            mode: X87WindowMode::Double,
            next_is_fstp_m32: false,
            rel_top: 0,
            entry_empty_mask: 0,
            entry_occupied_mask: 0,
            values: [None; 8],
            dirty_value_mask: 0,
            set_tag_mask: 0,
            clear_tag_mask: 0,
            clear_c1: false,
        }
    }

    pub(super) fn reset(&mut self) {
        self.active = false;
        self.mode = X87WindowMode::Double;
        self.next_is_fstp_m32 = false;
        self.rel_top = 0;
        self.entry_empty_mask = 0;
        self.entry_occupied_mask = 0;
        self.values = [None; 8];
        self.dirty_value_mask = 0;
        self.set_tag_mask = 0;
        self.clear_tag_mask = 0;
        self.clear_c1 = false;
    }

    pub(super) fn enter(&mut self, mode: X87WindowMode, push_mask: u8, read_mask: u8) {
        self.reset();
        self.active = true;
        self.mode = mode;
        self.entry_empty_mask = push_mask;
        self.entry_occupied_mask = read_mask;
    }

    #[inline]
    pub(super) const fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub(super) const fn is_extended(&self) -> bool {
        matches!(self.mode, X87WindowMode::Extended)
    }

    #[inline]
    pub(super) fn set_next_is_fstp_m32(&mut self, value: bool) {
        self.next_is_fstp_m32 = value;
    }

    #[inline]
    pub(super) const fn next_is_fstp_m32(&self) -> bool {
        self.next_is_fstp_m32
    }

    pub(super) fn read_slot(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        st_index: u8,
    ) -> Result<X87SlotVal, LiftError> {
        let rel = (self.rel_top + st_index) & 7;
        if let Some(value) = self.values[rel as usize] {
            return Ok(value);
        }
        let index = X87StackIndex::new(rel).unwrap_or_else(|| unreachable!());
        let slot = match self.mode {
            X87WindowMode::Double => X87SlotVal::F64 {
                value: block.x87_read_relative(source, index)?,
                from_f32: false,
            },
            X87WindowMode::Extended => {
                X87SlotVal::Ext80(block.x87_read_relative_ext80(source, index)?)
            }
        };
        self.values[rel as usize] = Some(slot);
        Ok(slot)
    }

    pub(super) fn read(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        st_index: u8,
    ) -> Result<ValueId, LiftError> {
        match self.read_slot(block, source, st_index)? {
            X87SlotVal::F64 { value, .. } => Ok(value),
            X87SlotVal::Ext80(value) => Ok(block.ext80_to_f64(source, value)?),
        }
    }

    pub(super) fn to_ext80(
        block: &mut BlockBuilder<'_>,
        source: SourceId,
        slot: X87SlotVal,
    ) -> Result<ValueId, LiftError> {
        match slot {
            X87SlotVal::Ext80(value) => Ok(value),
            X87SlotVal::F64 { value, .. } => Ok(block.f64_to_ext80(source, value)?),
        }
    }

    pub(super) fn push_slot(&mut self, value: X87SlotVal) {
        self.rel_top = self.rel_top.wrapping_sub(1) & 7;
        let rel = self.rel_top;
        let bit = 1_u8 << rel;
        self.values[rel as usize] = Some(value);
        self.dirty_value_mask |= bit;
        self.clear_tag_mask &= !bit;
        if self.entry_occupied_mask & bit == 0 || self.is_extended() {
            self.set_tag_mask |= bit;
        }
        self.clear_c1 = true;
    }

    pub(super) fn push(&mut self, value: ValueId) {
        self.push_slot(X87SlotVal::F64 {
            value,
            from_f32: false,
        });
    }

    pub(super) fn write_slot(&mut self, st_index: u8, value: X87SlotVal) {
        let rel = (self.rel_top + st_index) & 7;
        let bit = 1_u8 << rel;
        self.values[rel as usize] = Some(value);
        self.dirty_value_mask |= bit;
        self.clear_tag_mask &= !bit;
        if self.entry_occupied_mask & bit == 0 || self.is_extended() {
            self.set_tag_mask |= bit;
        }
    }

    pub(super) fn write(&mut self, st_index: u8, value: ValueId) {
        self.write_slot(
            st_index,
            X87SlotVal::F64 {
                value,
                from_f32: false,
            },
        );
    }

    pub(super) fn pop(&mut self) {
        let rel = self.rel_top;
        let bit = 1_u8 << rel;
        self.values[rel as usize] = None;
        self.dirty_value_mask &= !bit;
        self.set_tag_mask &= !bit;
        if self.entry_empty_mask & bit == 0 {
            self.clear_tag_mask |= bit;
        }
        self.rel_top = (rel + 1) & 7;
    }

    #[inline]
    pub(super) fn mark_clear_c1(&mut self) {
        self.clear_c1 = true;
    }

    #[inline]
    pub(super) const fn set_precise_mask(&self) -> u8 {
        let mut mask = 0_u8;
        let mut i = 0_usize;
        while i < 8 {
            if (self.dirty_value_mask & (1_u8 << i)) != 0
                && matches!(self.values[i], Some(X87SlotVal::Ext80(_)))
            {
                mask |= 1_u8 << i;
            }
            i += 1;
        }
        mask
    }

    #[inline]
    pub(super) const fn commit_meta_op(&self) -> X87CommitMetaOp {
        X87CommitMetaOp::new(
            self.rel_top,
            self.set_tag_mask,
            self.clear_tag_mask,
            self.clear_c1,
        )
        .with_set_precise_mask(self.set_precise_mask())
    }

    #[inline]
    pub(super) const fn dirty_value_mask(&self) -> u8 {
        self.dirty_value_mask
    }

    #[inline]
    pub(super) const fn values(&self) -> &[Option<X87SlotVal>; 8] {
        &self.values
    }

    #[inline]
    pub(super) const fn needs_recovery(&self) -> bool {
        self.active && (self.dirty_value_mask != 0 || !self.commit_meta_op().is_noop())
    }

    pub(super) fn commit(
        &mut self,
        block: &mut BlockBuilder<'_>,
        source: SourceId,
    ) -> Result<(), LiftError> {
        if !self.active {
            return Ok(());
        }
        let mut dirty = self.dirty_value_mask;
        while dirty != 0 {
            let rel = dirty.trailing_zeros() as u8;
            dirty &= dirty - 1;
            if let Some(slot) = self.values[rel as usize] {
                let index = X87StackIndex::new(rel).unwrap_or_else(|| unreachable!());
                match slot {
                    X87SlotVal::F64 { value, .. } => {
                        block.x87_write_relative(source, value, index)?;
                    }
                    X87SlotVal::Ext80(value) => {
                        block.x87_write_relative_ext80(source, value, index)?;
                    }
                }
            }
        }
        let meta = self.commit_meta_op();
        if !meta.is_noop() {
            block.x87_commit_meta(source, meta)?;
        }
        self.reset();
        Ok(())
    }
}
