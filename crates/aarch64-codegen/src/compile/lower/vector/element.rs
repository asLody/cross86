use aarch64_asm::{enc, jit};
use aarch64_ir::{
    ElementSize, Type, ValueId, VectorBlendMask, VectorLane, VectorShuffle2Mask, VectorShuffleMask,
};

use crate::compile::selection::low_input;

use super::super::integer::{Width, immediate};
use super::{CompileError, LowerCtx, emit_move};

const ODD_WORD_INDICES: [u8; 16] = [16, 16, 2, 3, 16, 16, 6, 7, 16, 16, 10, 11, 16, 16, 14, 15];

impl LowerCtx<'_, '_, '_> {
    pub(in crate::compile::lower) fn vector_zero(
        &mut self,
        result: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let (dst, spill) = self.output_vector(result)?;
        let writer = &mut self.emitter.writer;
        jit!(writer;
            eor V(dst.index()).b16, V(dst.index()).b16, V(dst.index()).b16
        )?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_broadcast(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let element =
            ElementSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let scalar = ScalarElement::new(element);
        if self.value_type(input)? != scalar.ty() {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        if element == ElementSize::I8
            && let Some(value) = immediate(self.emitter.superblock, input)
        {
            let (dst, spill) = self.output_vector(result)?;
            jit!(self.writer(); movi V(dst.index()).b16, #value)?;
            return self.finish_vector(dst, spill);
        }
        let input = low_input(self.emitter.superblock, input, scalar.bits())?;
        let input = self.input(input, scalar.width())?;
        let (dst, spill) = self.output_vector(result)?;
        let writer = &mut self.emitter.writer;
        match element {
            ElementSize::I8 => jit!(writer;
                dup V(dst.index()).b16, W(input.index())
            )?,
            ElementSize::I16 => jit!(writer;
                dup V(dst.index()).h8, W(input.index())
            )?,
            ElementSize::I32 => jit!(writer;
                dup V(dst.index()).s4, W(input.index())
            )?,
            ElementSize::I64 => jit!(writer;
                dup V(dst.index()).d2, X(input.index())
            )?,
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_broadcast_lane(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let element =
            ElementSize::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        self.emitter.writer.emit_word(enc::dup_elem(
            1,
            1 << element.log2_bytes(),
            dst.index().into(),
            input.index().into(),
        ))?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn scalar_to_vector(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let element = ElementSize::decode(self.aux())
            .filter(|element| matches!(element, ElementSize::I32 | ElementSize::I64))
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let scalar = ScalarElement::new(element);
        if self.value_type(input)? != scalar.ty() {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let input = low_input(self.emitter.superblock, input, scalar.bits())?;
        let input = self.input(input, scalar.width())?;
        let (dst, spill) = self.output_vector(result)?;
        let writer = &mut self.emitter.writer;
        match element {
            ElementSize::I32 => jit!(writer; fmov S(dst.index()), W(input.index()))?,
            ElementSize::I64 => jit!(writer; fmov D(dst.index()), X(input.index()))?,
            ElementSize::I8 | ElementSize::I16 => unreachable!(),
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_move_scalar(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let element = ElementSize::decode(self.aux())
            .filter(|element| matches!(element, ElementSize::I32 | ElementSize::I64))
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        let writer = &mut self.emitter.writer;
        match element {
            ElementSize::I32 => jit!(writer; fmov S(dst.index()), S(input.index()))?,
            ElementSize::I64 => jit!(writer; fmov D(dst.index()), D(input.index()))?,
            ElementSize::I8 | ElementSize::I16 => unreachable!(),
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_shuffle(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let mask = VectorShuffleMask::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output_vector(result)?;
        self.shuffle_vector(mask, input, dst, spill)
    }

    fn shuffle_vector(
        &mut self,
        mask: VectorShuffleMask,
        input: crate::VectorRegister,
        dst: crate::VectorRegister,
        spill: Option<crate::compile::allocation::SpillSlot>,
    ) -> Result<(), CompileError> {
        if mask.is_identity() {
            if dst != input {
                emit_move(self.writer(), dst, input)?;
            }
            return self.finish_vector(dst, spill);
        }
        if let Some(bytes) = rotation_bytes(mask) {
            jit!(self.writer();
                ext V(dst.index()).b16, V(input.index()).b16, V(input.index()).b16, bytes
            )?;
            return self.finish_vector(dst, spill);
        }
        if is_rev64(mask) {
            match mask.element() {
                ElementSize::I16 => jit!(self.writer();
                    rev64 V(dst.index()).h8, V(input.index()).h8
                )?,
                ElementSize::I32 => jit!(self.writer();
                    rev64 V(dst.index()).s4, V(input.index()).s4
                )?,
                ElementSize::I8 | ElementSize::I64 => {
                    unreachable!("only halfword and word shuffles reach REV64")
                }
            }
            return self.finish_vector(dst, spill);
        }
        if mask.is_reverse() {
            match mask.element() {
                ElementSize::I16 => jit!(self.writer();
                    rev64 V(dst.index()).h8, V(input.index()).h8;
                    ext V(dst.index()).b16, V(dst.index()).b16, V(dst.index()).b16, 8
                )?,
                ElementSize::I32 => jit!(self.writer();
                    rev64 V(dst.index()).s4, V(input.index()).s4;
                    ext V(dst.index()).b16, V(dst.index()).b16, V(dst.index()).b16, 8
                )?,
                ElementSize::I64 => jit!(self.writer();
                    ext V(dst.index()).b16, V(input.index()).b16, V(input.index()).b16, 8
                )?,
                ElementSize::I8 => unreachable!("byte shuffles use a table permutation"),
            }
            return self.finish_vector(dst, spill);
        }
        if mask.element() == ElementSize::I32 {
            let target = [
                mask.lane(0).unwrap_or_else(|| unreachable!()),
                mask.lane(1).unwrap_or_else(|| unreachable!()),
                mask.lane(2).unwrap_or_else(|| unreachable!()),
                mask.lane(3).unwrap_or_else(|| unreachable!()),
            ];
            return self.shuffle_i32_vector(target, input, dst, spill);
        }

        if mask.element() == ElementSize::I16 {
            let low_source = mask.lane(0);
            let low_broadcast = low_source.is_some()
                && (1..4).all(|lane| mask.lane(lane) == low_source)
                && (4..8).all(|lane| mask.lane(lane) == Some(lane));
            let high_source = mask.lane(4);
            let high_broadcast = high_source.is_some()
                && (0..4).all(|lane| mask.lane(lane) == Some(lane))
                && (5..8).all(|lane| mask.lane(lane) == high_source);
            if low_broadcast || high_broadcast {
                let source_lane = if low_broadcast {
                    low_source.unwrap_or_else(|| unreachable!("broadcast source exists"))
                } else {
                    high_source.unwrap_or_else(|| unreachable!("broadcast source exists"))
                };
                let fill = if dst == input {
                    self.vector_scratch.take()?
                } else {
                    dst
                };
                let writer = self.writer();
                jit!(writer;
                    dup V(fill.index()).h8, V(input.index()).h8[source_lane]
                )?;
                if low_broadcast {
                    jit!(writer;
                        trn2 V(dst.index()).d2, V(fill.index()).d2, V(input.index()).d2
                    )?;
                } else {
                    jit!(writer;
                        trn1 V(dst.index()).d2, V(input.index()).d2, V(fill.index()).d2
                    )?;
                }
                return self.finish_vector(dst, spill);
            }
        }

        let source_lane = mask
            .lane(0)
            .unwrap_or_else(|| unreachable!("shuffle masks contain at least two lanes"));
        if (1..mask.lane_count()).all(|lane| mask.lane(lane) == Some(source_lane)) {
            match mask.element() {
                ElementSize::I16 => jit!(self.writer();
                    dup V(dst.index()).h8, V(input.index()).h8[source_lane]
                )?,
                ElementSize::I32 => jit!(self.writer();
                    dup V(dst.index()).s4, V(input.index()).s4[source_lane]
                )?,
                ElementSize::I64 => jit!(self.writer();
                    dup V(dst.index()).d2, V(input.index()).d2[source_lane]
                )?,
                ElementSize::I8 => unreachable!("byte shuffles use a table permutation"),
            }
            return self.finish_vector(dst, spill);
        }

        let source = if dst == input {
            let source = self.vector_scratch.take()?;
            emit_move(self.writer(), source, input)?;
            source
        } else {
            input
        };
        if dst != input {
            emit_move(self.writer(), dst, input)?;
        }
        for destination_lane in 0..mask.lane_count() {
            let source_lane = mask
                .lane(destination_lane)
                .unwrap_or_else(|| unreachable!("lane is within the validated mask"));
            if source_lane == destination_lane {
                continue;
            }
            match mask.element() {
                ElementSize::I16 => jit!(self.writer();
                    ins V(dst.index()).h8[destination_lane], V(source.index()).h8[source_lane]
                )?,
                ElementSize::I32 => jit!(self.writer();
                    ins V(dst.index()).s4[destination_lane], V(source.index()).s4[source_lane]
                )?,
                ElementSize::I64 => jit!(self.writer();
                    ins V(dst.index()).d2[destination_lane], V(source.index()).d2[source_lane]
                )?,
                ElementSize::I8 => unreachable!("byte shuffles use a table permutation"),
            }
        }
        self.finish_vector(dst, spill)
    }

    fn shuffle_i32_vector(
        &mut self,
        target: [u8; 4],
        input: crate::VectorRegister,
        dst: crate::VectorRegister,
        spill: Option<crate::compile::allocation::SpillSlot>,
    ) -> Result<(), CompileError> {
        #[derive(Copy, Clone, Eq, PartialEq)]
        enum I32Base {
            Id,
            Ext4,
            Ext8,
            Ext12,
            Rev64,
            Trn1,
            Trn2,
            Uzp1,
            Uzp2,
            Zip1,
            Zip2,
            Dup(u8),
            Rev64Ext8,
        }

        const BASES: [(I32Base, [u8; 4], u8); 16] = [
            (I32Base::Id, [0, 1, 2, 3], 0),
            (I32Base::Ext4, [1, 2, 3, 0], 1),
            (I32Base::Ext8, [2, 3, 0, 1], 1),
            (I32Base::Ext12, [3, 0, 1, 2], 1),
            (I32Base::Rev64, [1, 0, 3, 2], 1),
            (I32Base::Trn1, [0, 0, 2, 2], 1),
            (I32Base::Trn2, [1, 1, 3, 3], 1),
            (I32Base::Uzp1, [0, 2, 0, 2], 1),
            (I32Base::Uzp2, [1, 3, 1, 3], 1),
            (I32Base::Zip1, [0, 0, 1, 1], 1),
            (I32Base::Zip2, [2, 2, 3, 3], 1),
            (I32Base::Dup(0), [0, 0, 0, 0], 1),
            (I32Base::Dup(1), [1, 1, 1, 1], 1),
            (I32Base::Dup(2), [2, 2, 2, 2], 1),
            (I32Base::Dup(3), [3, 3, 3, 3], 1),
            (I32Base::Rev64Ext8, [3, 2, 1, 0], 2),
        ];

        fn plan_in_place_fixups(mut current: [u8; 4], target: [u8; 4]) -> Option<([Option<(u8, u8)>; 4], u8)> {
            let mut ops = [None; 4];
            let mut count = 0_u8;
            let mut pending = 0_u8;
            for lane in 0..4 {
                if current[lane] != target[lane] {
                    pending |= 1 << lane;
                }
            }
            while pending != 0 {
                let mut progressed = false;
                for lane in 0..4 {
                    if pending & (1 << lane) == 0 {
                        continue;
                    }
                    let needed = target[lane];
                    let Some(src_lane) = (0..4).find(|&s| current[s] == needed) else {
                        return None;
                    };
                    let safe = (0..4).all(|other| {
                        other == lane
                            || pending & (1 << other) == 0
                            || target[other] != current[lane]
                            || (0..4).any(|alt| alt != lane && current[alt] == current[lane])
                    });
                    if safe {
                        ops[count as usize] = Some((lane as u8, src_lane as u8));
                        count += 1;
                        current[lane] = needed;
                        pending &= !(1 << lane);
                        progressed = true;
                        break;
                    }
                }
                if !progressed {
                    return None;
                }
            }
            Some((ops, count))
        }

        let aliased = dst == input;
        let mut best_cost = u8::MAX;
        let mut best_base = I32Base::Id;
        let mut best_lanes = [0, 1, 2, 3];
        let mut best_self_ops: Option<([Option<(u8, u8)>; 4], u8)> = None;

        for (base, lanes, base_insts) in BASES {
            let diffs = (0..4).filter(|&i| lanes[i] != target[i]).count() as u8;
            let init_cost = if base == I32Base::Id && !aliased {
                1
            } else {
                base_insts
            };
            if diffs == 0 {
                if init_cost < best_cost {
                    best_cost = init_cost;
                    best_base = base;
                    best_lanes = lanes;
                    best_self_ops = Some(([None; 4], 0));
                }
                continue;
            }
            if let Some((ops, op_count)) = plan_in_place_fixups(lanes, target) {
                let cost = init_cost + op_count;
                if cost < best_cost {
                    best_cost = cost;
                    best_base = base;
                    best_lanes = lanes;
                    best_self_ops = Some((ops, op_count));
                }
            }
            let copy_cost = if aliased { 1 } else { 0 };
            let cost = init_cost + copy_cost + diffs;
            if cost < best_cost {
                best_cost = cost;
                best_base = base;
                best_lanes = lanes;
                best_self_ops = None;
            }
        }

        let source = if aliased && best_self_ops.is_none() {
            let saved = self.vector_scratch.take()?;
            emit_move(self.writer(), saved, input)?;
            saved
        } else {
            input
        };

        match best_base {
            I32Base::Id => {
                if dst != source {
                    emit_move(self.writer(), dst, source)?;
                }
            }
            I32Base::Ext4 => jit!(self.writer();
                ext V(dst.index()).b16, V(source.index()).b16, V(source.index()).b16, 4
            )?,
            I32Base::Ext8 => jit!(self.writer();
                ext V(dst.index()).b16, V(source.index()).b16, V(source.index()).b16, 8
            )?,
            I32Base::Ext12 => jit!(self.writer();
                ext V(dst.index()).b16, V(source.index()).b16, V(source.index()).b16, 12
            )?,
            I32Base::Rev64 => jit!(self.writer();
                rev64 V(dst.index()).s4, V(source.index()).s4
            )?,
            I32Base::Trn1 => jit!(self.writer();
                trn1 V(dst.index()).s4, V(source.index()).s4, V(source.index()).s4
            )?,
            I32Base::Trn2 => jit!(self.writer();
                trn2 V(dst.index()).s4, V(source.index()).s4, V(source.index()).s4
            )?,
            I32Base::Uzp1 => jit!(self.writer();
                uzp1 V(dst.index()).s4, V(source.index()).s4, V(source.index()).s4
            )?,
            I32Base::Uzp2 => jit!(self.writer();
                uzp2 V(dst.index()).s4, V(source.index()).s4, V(source.index()).s4
            )?,
            I32Base::Zip1 => jit!(self.writer();
                zip1 V(dst.index()).s4, V(source.index()).s4, V(source.index()).s4
            )?,
            I32Base::Zip2 => jit!(self.writer();
                zip2 V(dst.index()).s4, V(source.index()).s4, V(source.index()).s4
            )?,
            I32Base::Dup(lane) => jit!(self.writer();
                dup V(dst.index()).s4, V(source.index()).s4[lane]
            )?,
            I32Base::Rev64Ext8 => jit!(self.writer();
                rev64 V(dst.index()).s4, V(source.index()).s4;
                ext V(dst.index()).b16, V(dst.index()).b16, V(dst.index()).b16, 8
            )?,
        }

        if let Some((ops, count)) = best_self_ops {
            for &(dest_lane, src_lane) in ops[..count as usize].iter().flatten() {
                jit!(self.writer();
                    ins V(dst.index()).s4[dest_lane], V(dst.index()).s4[src_lane]
                )?;
            }
        } else {
            for lane in 0..4 {
                if best_lanes[lane] != target[lane] {
                    jit!(self.writer();
                        ins V(dst.index()).s4[lane as u8], V(source.index()).s4[target[lane]]
                    )?;
                }
            }
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_shuffle2(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let mask = VectorShuffle2Mask::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let (dst, spill) = self.output_vector(result)?;
        let lane_count = mask.lane_count();
        let mut selectors = [0_u8; 8];
        for lane in 0..lane_count {
            let mut selector = mask
                .lane(lane)
                .unwrap_or_else(|| unreachable!("shuffle mask validates every lane"));
            if lhs == rhs && selector >= lane_count {
                selector -= lane_count;
            }
            selectors[lane as usize] = selector;
        }
        let selectors = &selectors[..lane_count as usize];
        if lhs == rhs {
            let mask = VectorShuffleMask::new(mask.element(), selectors)
                .unwrap_or_else(|| unreachable!("normalized selectors fit one input"));
            return self.shuffle_vector(mask, lhs, dst, spill);
        }

        if selectors
            .iter()
            .copied()
            .enumerate()
            .all(|(lane, selector)| selector as usize == lane)
        {
            if dst != lhs {
                emit_move(self.writer(), dst, lhs)?;
            }
            return self.finish_vector(dst, spill);
        }
        if lhs != rhs
            && selectors
                .iter()
                .copied()
                .enumerate()
                .all(|(lane, selector)| selector as usize == lane_count as usize + lane)
        {
            if dst != rhs {
                emit_move(self.writer(), dst, rhs)?;
            }
            return self.finish_vector(dst, spill);
        }

        if mask.element() == ElementSize::I64 && lhs != rhs {
            match selectors {
                [0, 2] => jit!(self.writer();
                    zip1 V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
                )?,
                [1, 3] => jit!(self.writer();
                    zip2 V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
                )?,
                [2, 0] => jit!(self.writer();
                    zip1 V(dst.index()).d2, V(rhs.index()).d2, V(lhs.index()).d2
                )?,
                [3, 1] => jit!(self.writer();
                    zip2 V(dst.index()).d2, V(rhs.index()).d2, V(lhs.index()).d2
                )?,
                [1, 2] => jit!(self.writer();
                    ext V(dst.index()).b16, V(lhs.index()).b16, V(rhs.index()).b16, 8
                )?,
                [3, 0] => jit!(self.writer();
                    ext V(dst.index()).b16, V(rhs.index()).b16, V(lhs.index()).b16, 8
                )?,
                _ => return self.shuffle_lanes(mask, selectors, lhs, rhs, dst, spill),
            }
            return self.finish_vector(dst, spill);
        }

        if mask.element() == ElementSize::I32 && lhs != rhs {
            match selectors {
                [0, 1, 4, 5] => jit!(self.writer();
                    zip1 V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
                )?,
                [2, 3, 6, 7] => jit!(self.writer();
                    zip2 V(dst.index()).d2, V(lhs.index()).d2, V(rhs.index()).d2
                )?,
                [4, 5, 0, 1] => jit!(self.writer();
                    zip1 V(dst.index()).d2, V(rhs.index()).d2, V(lhs.index()).d2
                )?,
                [6, 7, 2, 3] => jit!(self.writer();
                    zip2 V(dst.index()).d2, V(rhs.index()).d2, V(lhs.index()).d2
                )?,
                [2, 3, 4, 5] => jit!(self.writer();
                    ext V(dst.index()).b16, V(lhs.index()).b16, V(rhs.index()).b16, 8
                )?,
                [6, 7, 0, 1] => jit!(self.writer();
                    ext V(dst.index()).b16, V(rhs.index()).b16, V(lhs.index()).b16, 8
                )?,
                [1, 2, 3, 4] => jit!(self.writer();
                    ext V(dst.index()).b16, V(lhs.index()).b16, V(rhs.index()).b16, 4
                )?,
                [3, 4, 5, 6] => jit!(self.writer();
                    ext V(dst.index()).b16, V(lhs.index()).b16, V(rhs.index()).b16, 12
                )?,
                [5, 6, 7, 0] => jit!(self.writer();
                    ext V(dst.index()).b16, V(rhs.index()).b16, V(lhs.index()).b16, 4
                )?,
                [7, 0, 1, 2] => jit!(self.writer();
                    ext V(dst.index()).b16, V(rhs.index()).b16, V(lhs.index()).b16, 12
                )?,
                [0, 4, 1, 5] => jit!(self.writer();
                    zip1 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
                )?,
                [2, 6, 3, 7] => jit!(self.writer();
                    zip2 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
                )?,
                [4, 0, 5, 1] => jit!(self.writer();
                    zip1 V(dst.index()).s4, V(rhs.index()).s4, V(lhs.index()).s4
                )?,
                [6, 2, 7, 3] => jit!(self.writer();
                    zip2 V(dst.index()).s4, V(rhs.index()).s4, V(lhs.index()).s4
                )?,
                [0, 2, 4, 6] => jit!(self.writer();
                    uzp1 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
                )?,
                [1, 3, 5, 7] => jit!(self.writer();
                    uzp2 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
                )?,
                [4, 6, 0, 2] => jit!(self.writer();
                    uzp1 V(dst.index()).s4, V(rhs.index()).s4, V(lhs.index()).s4
                )?,
                [5, 7, 1, 3] => jit!(self.writer();
                    uzp2 V(dst.index()).s4, V(rhs.index()).s4, V(lhs.index()).s4
                )?,
                [0, 4, 2, 6] => jit!(self.writer();
                    trn1 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
                )?,
                [1, 5, 3, 7] => jit!(self.writer();
                    trn2 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4
                )?,
                [4, 0, 6, 2] => jit!(self.writer();
                    trn1 V(dst.index()).s4, V(rhs.index()).s4, V(lhs.index()).s4
                )?,
                [5, 1, 7, 3] => jit!(self.writer();
                    trn2 V(dst.index()).s4, V(rhs.index()).s4, V(lhs.index()).s4
                )?,
                [0, 0, 4, 4] => jit!(self.writer();
                    uzp1 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4;
                    trn1 V(dst.index()).s4, V(dst.index()).s4, V(dst.index()).s4
                )?,
                [1, 1, 5, 5] => jit!(self.writer();
                    uzp2 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4;
                    trn1 V(dst.index()).s4, V(dst.index()).s4, V(dst.index()).s4
                )?,
                [2, 2, 6, 6] => jit!(self.writer();
                    uzp1 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4;
                    trn2 V(dst.index()).s4, V(dst.index()).s4, V(dst.index()).s4
                )?,
                [3, 3, 7, 7] => jit!(self.writer();
                    uzp2 V(dst.index()).s4, V(lhs.index()).s4, V(rhs.index()).s4;
                    trn2 V(dst.index()).s4, V(dst.index()).s4, V(dst.index()).s4
                )?,
                [0, 1, 6, 7] => {
                    if dst == rhs {
                        jit!(self.writer();
                            ins V(dst.index()).d2[0], V(lhs.index()).d2[0]
                        )?;
                    } else {
                        if dst != lhs {
                            emit_move(self.writer(), dst, lhs)?;
                        }
                        jit!(self.writer();
                            ins V(dst.index()).d2[1], V(rhs.index()).d2[1]
                        )?;
                    }
                }
                [4, 5, 2, 3] => {
                    if dst == lhs {
                        jit!(self.writer();
                            ins V(dst.index()).d2[0], V(rhs.index()).d2[0]
                        )?;
                    } else {
                        if dst != rhs {
                            emit_move(self.writer(), dst, rhs)?;
                        }
                        jit!(self.writer();
                            ins V(dst.index()).d2[1], V(lhs.index()).d2[1]
                        )?;
                    }
                }
                _ => return self.shuffle_lanes(mask, selectors, lhs, rhs, dst, spill),
            }
            return self.finish_vector(dst, spill);
        }

        let (source, source_lane) = shuffle_source(selectors[0], lane_count, lhs, rhs);
        if selectors[1..]
            .iter()
            .copied()
            .all(|selector| shuffle_source(selector, lane_count, lhs, rhs) == (source, source_lane))
        {
            match mask.element() {
                ElementSize::I16 => jit!(self.writer();
                    dup V(dst.index()).h8, V(source.index()).h8[source_lane]
                )?,
                ElementSize::I32 => jit!(self.writer();
                    dup V(dst.index()).s4, V(source.index()).s4[source_lane]
                )?,
                ElementSize::I64 => jit!(self.writer();
                    dup V(dst.index()).d2, V(source.index()).d2[source_lane]
                )?,
                ElementSize::I8 => unreachable!("byte shuffles use table lookup"),
            }
            return self.finish_vector(dst, spill);
        }
        self.shuffle_lanes(mask, selectors, lhs, rhs, dst, spill)
    }

    fn shuffle_lanes(
        &mut self,
        mask: VectorShuffle2Mask,
        selectors: &[u8],
        lhs: crate::VectorRegister,
        rhs: crate::VectorRegister,
        dst: crate::VectorRegister,
        spill: Option<crate::compile::allocation::SpillSlot>,
    ) -> Result<(), CompileError> {
        let lane_count = mask.lane_count();
        let lhs_matches = selectors
            .iter()
            .copied()
            .enumerate()
            .filter(|&(lane, selector)| selector as usize == lane)
            .count();
        let rhs_matches = selectors
            .iter()
            .copied()
            .enumerate()
            .filter(|&(lane, selector)| selector as usize == lane_count as usize + lane)
            .count();
        let (base, base_offset) = if dst == lhs {
            (lhs, 0)
        } else if dst == rhs {
            (rhs, lane_count)
        } else if lhs_matches >= rhs_matches {
            (lhs, 0)
        } else {
            (rhs, lane_count)
        };
        if dst != base {
            emit_move(self.writer(), dst, base)?;
        }

        let mut pending = 0_u16;
        for (lane, &selector) in selectors.iter().enumerate() {
            let current = if lhs == rhs {
                lane as u8
            } else {
                base_offset + lane as u8
            };
            if selector != current {
                pending |= 1 << lane;
            }
        }
        while pending != 0 {
            let safe = (0..lane_count).find(|&destination| {
                if pending & (1 << destination) == 0 {
                    return false;
                }
                (0..lane_count).all(|other| {
                    if other == destination || pending & (1 << other) == 0 {
                        return true;
                    }
                    let (source, source_lane) =
                        shuffle_source(selectors[other as usize], lane_count, lhs, rhs);
                    source != dst || source_lane != destination
                })
            });
            if let Some(destination) = safe {
                let (source, source_lane) =
                    shuffle_source(selectors[destination as usize], lane_count, lhs, rhs);
                self.insert_shuffle_lane(mask.element(), dst, destination, source, source_lane)?;
                pending &= !(1 << destination);
                continue;
            }

            let preserved = self.vector_scratch.take()?;
            emit_move(self.writer(), preserved, dst)?;
            for destination in 0..lane_count {
                if pending & (1 << destination) == 0 {
                    continue;
                }
                let (mut source, source_lane) =
                    shuffle_source(selectors[destination as usize], lane_count, lhs, rhs);
                if source == dst {
                    source = preserved;
                }
                self.insert_shuffle_lane(mask.element(), dst, destination, source, source_lane)?;
            }
            break;
        }
        self.finish_vector(dst, spill)
    }

    fn insert_shuffle_lane(
        &mut self,
        element: ElementSize,
        dst: crate::VectorRegister,
        destination: u8,
        source: crate::VectorRegister,
        source_lane: u8,
    ) -> Result<(), CompileError> {
        match element {
            ElementSize::I16 => jit!(self.writer();
                ins V(dst.index()).h8[destination], V(source.index()).h8[source_lane]
            )?,
            ElementSize::I32 => jit!(self.writer();
                ins V(dst.index()).s4[destination], V(source.index()).s4[source_lane]
            )?,
            ElementSize::I64 => jit!(self.writer();
                ins V(dst.index()).d2[destination], V(source.index()).d2[source_lane]
            )?,
            ElementSize::I8 => unreachable!("byte shuffles use table lookup"),
        }
        Ok(())
    }

    pub(in crate::compile::lower) fn vector_blend(
        &mut self,
        result: ValueId,
        lhs: ValueId,
        rhs: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let mask = VectorBlendMask::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let lhs = self.input_vector(lhs)?;
        let rhs = self.input_vector(rhs)?;
        let lane_count = mask.lane_count();
        let full = ((1_u32 << lane_count) - 1) as u16;
        let selector = mask.selector();
        let alternating_words = match (mask.element(), selector) {
            (ElementSize::I16, 0xAA) => Some((lhs, rhs)),
            (ElementSize::I16, 0x55) => Some((rhs, lhs)),
            _ => None,
        };
        let (base, mut source, mut lanes) = if selector.count_ones() <= u32::from(lane_count / 2) {
            (lhs, rhs, selector)
        } else {
            (rhs, lhs, full ^ selector)
        };
        let (dst, spill) = self.output_vector(result)?;

        if let Some((base, source)) = alternating_words
            && dst != source
            && let Some(indices) = self.vector_scratch.try_take()
        {
            if dst != base {
                emit_move(self.writer(), dst, base)?;
            }
            self.writer()
                .emit_vector_literal(indices.index(), ODD_WORD_INDICES)?;
            jit!(self.writer();
                tbx V(dst.index()).b16, { V(source.index()).b16 }, V(indices.index()).b16
            )?;
            return self.finish_vector(dst, spill);
        }

        if dst == source && source != base && lanes != 0 {
            let preserved = self.vector_scratch.take()?;
            emit_move(self.writer(), preserved, source)?;
            source = preserved;
        }
        if dst != base {
            emit_move(self.writer(), dst, base)?;
        }

        while lanes != 0 {
            let lane = lanes.trailing_zeros() as u8;
            let (element, index, consumed) = widest_blend_lane(mask.element(), lane, lanes);
            lanes &= !consumed;
            match element {
                ElementSize::I8 => jit!(self.writer();
                    ins V(dst.index()).b16[index], V(source.index()).b16[index]
                )?,
                ElementSize::I16 => jit!(self.writer();
                    ins V(dst.index()).h8[index], V(source.index()).h8[index]
                )?,
                ElementSize::I32 => jit!(self.writer();
                    ins V(dst.index()).s4[index], V(source.index()).s4[index]
                )?,
                ElementSize::I64 => jit!(self.writer();
                    ins V(dst.index()).d2[index], V(source.index()).d2[index]
                )?,
            }
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_select(
        &mut self,
        result: ValueId,
        mask: ValueId,
        on_true: ValueId,
        on_false: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let mask = self.input_vector(mask)?;
        let on_true = self.input_vector(on_true)?;
        let on_false = self.input_vector(on_false)?;
        let (dst, spill) = self.output_vector(result)?;
        let writer = &mut self.emitter.writer;
        if on_true == on_false {
            if dst != on_true {
                emit_move(writer, dst, on_true)?;
            }
        } else if dst == mask {
            // BSL keeps the destination as the mask and selects lane bits from
            // the two sources, so no copy is needed on the coalesced path.
            jit!(writer;
                bsl V(dst.index()).b16, V(on_true.index()).b16, V(on_false.index()).b16
            )?;
        } else if dst == on_true {
            jit!(writer;
                bif V(dst.index()).b16, V(on_false.index()).b16, V(mask.index()).b16
            )?;
        } else if dst == on_false {
            jit!(writer;
                bit V(dst.index()).b16, V(on_true.index()).b16, V(mask.index()).b16
            )?;
        } else {
            emit_move(writer, dst, on_false)?;
            jit!(writer;
                bit V(dst.index()).b16, V(on_true.index()).b16, V(mask.index()).b16
            )?;
        }
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_table_lookup(
        &mut self,
        result: ValueId,
        table: ValueId,
        indices: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let table = self.input_vector(table)?;
        let indices = self.input_vector(indices)?;
        let (dst, spill) = self.output_vector(result)?;
        jit!(self.writer();
            tbl V(dst.index()).b16, { V(table.index()).b16 }, V(indices.index()).b16
        )?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_table_lookup2(
        &mut self,
        result: ValueId,
        first: ValueId,
        second: ValueId,
        indices: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let first = self.input_vector(first)?;
        let second = self.input_vector(second)?;
        let indices = self.input_vector(indices)?;
        let (dst, spill) = self.output_vector(result)?;
        let [first, second] = if (first.index() + 1) & 31 == second.index() {
            [first, second]
        } else {
            let pair = self.vector_scratch.take_pair()?;
            emit_move(self.writer(), pair[0], first)?;
            emit_move(self.writer(), pair[1], second)?;
            pair
        };
        jit!(self.writer();
            tbl V(dst.index()).b16,
                { V(first.index()).b16, V(second.index()).b16 },
                V(indices.index()).b16
        )?;
        self.finish_vector(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_extract_element(
        &mut self,
        result: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let lane =
            VectorLane::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let input = self.input_vector(input)?;
        let (dst, spill) = self.output(result)?;
        let lane_index = lane.index();
        let writer = &mut self.emitter.writer;
        match lane.element() {
            ElementSize::I8 => jit!(writer;
                umov W(dst.index()), V(input.index()).b[lane_index]
            )?,
            ElementSize::I16 => jit!(writer;
                umov W(dst.index()), V(input.index()).h[lane_index]
            )?,
            ElementSize::I32 => jit!(writer;
                umov W(dst.index()), V(input.index()).s[lane_index]
            )?,
            ElementSize::I64 => jit!(writer;
                umov X(dst.index()), V(input.index()).d[lane_index]
            )?,
        }
        self.finish(dst, spill)
    }

    pub(in crate::compile::lower) fn vector_insert_element(
        &mut self,
        result: ValueId,
        base: ValueId,
        input: ValueId,
    ) -> Result<(), CompileError> {
        if !self.needed(result) {
            return Ok(());
        }
        let lane =
            VectorLane::decode(self.aux()).ok_or(CompileError::InvalidInstruction(self.inst))?;
        let base = self.input_vector(base)?;
        let scalar = ScalarElement::new(lane.element());
        let input = low_input(self.emitter.superblock, input, scalar.bits())?;
        let input = self.input(input, scalar.width())?;
        let (dst, spill) = self.output_vector(result)?;
        if dst != base {
            emit_move(&mut self.emitter.writer, dst, base)?;
        }
        let lane_index = lane.index();
        let writer = &mut self.emitter.writer;
        match lane.element() {
            ElementSize::I8 => jit!(writer;
                ins V(dst.index()).b[lane_index], W(input.index())
            )?,
            ElementSize::I16 => jit!(writer;
                ins V(dst.index()).h[lane_index], W(input.index())
            )?,
            ElementSize::I32 => jit!(writer;
                ins V(dst.index()).s[lane_index], W(input.index())
            )?,
            ElementSize::I64 => jit!(writer;
                ins V(dst.index()).d[lane_index], X(input.index())
            )?,
        }
        self.finish_vector(dst, spill)
    }
}

fn shuffle_source(
    selector: u8,
    lane_count: u8,
    lhs: crate::VectorRegister,
    rhs: crate::VectorRegister,
) -> (crate::VectorRegister, u8) {
    if selector < lane_count {
        (lhs, selector)
    } else {
        (rhs, selector - lane_count)
    }
}

fn is_rev64(mask: VectorShuffleMask) -> bool {
    let group_lanes = match mask.element() {
        ElementSize::I16 => 4,
        ElementSize::I32 => 2,
        ElementSize::I8 | ElementSize::I64 => return false,
    };
    (0..mask.lane_count()).all(|lane| mask.lane(lane) == Some(lane ^ (group_lanes - 1)))
}

fn rotation_bytes(mask: VectorShuffleMask) -> Option<u8> {
    let lanes = mask.lane_count();
    (1..lanes).find_map(|rotation| {
        (0..lanes)
            .all(|lane| mask.lane(lane) == Some((lane + rotation) % lanes))
            .then_some(rotation << mask.element().log2_bytes())
    })
}

fn widest_blend_lane(element: ElementSize, lane: u8, lanes: u16) -> (ElementSize, u8, u16) {
    let mut group = 8 >> element.log2_bytes();
    while group > 1 {
        let consumed = ((1_u16 << group) - 1) << lane;
        if lane % group == 0 && lanes & consumed == consumed {
            let width = element.log2_bytes() + group.trailing_zeros() as u8;
            let element = ElementSize::decode(width.into())
                .unwrap_or_else(|| unreachable!("blend groups never exceed 64 bits"));
            return (element, lane / group, consumed);
        }
        group >>= 1;
    }
    (element, lane, 1 << lane)
}

#[derive(Copy, Clone)]
struct ScalarElement(ElementSize);

impl ScalarElement {
    const fn new(element: ElementSize) -> Self {
        Self(element)
    }

    const fn ty(self) -> Type {
        match self.0 {
            ElementSize::I8 => Type::I8,
            ElementSize::I16 => Type::I16,
            ElementSize::I32 => Type::I32,
            ElementSize::I64 => Type::I64,
        }
    }

    const fn width(self) -> Width {
        match self.0 {
            ElementSize::I8 | ElementSize::I16 | ElementSize::I32 => Width::W32,
            ElementSize::I64 => Width::X64,
        }
    }

    const fn bits(self) -> u8 {
        8 << self.0.log2_bytes()
    }
}
