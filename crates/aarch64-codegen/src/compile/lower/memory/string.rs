use super::*;

impl LowerCtx<'_, '_, '_> {
    fn record_string_statepoint(
        &mut self,
        word_offset: u32,
        native_flags: bool,
        progress: &[(StateSlot, Gpr, Width)],
    ) -> Result<(), CompileError> {
        let point = self
            .emitter
            .metadata
            .statepoints
            .last()
            .copied()
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let inherited = self
            .emitter
            .metadata
            .recovery_values
            .iter()
            .copied()
            .filter(|value| {
                value.word_offset() == point.word_offset()
                    && !progress.iter().any(|&(slot, _, _)| slot == value.slot())
            })
            .collect::<alloc::vec::Vec<_>>();
        let point = if native_flags {
            point.at_native(
                word_offset,
                self.emitter.config.string_fault_semantics == StringFaultSemantics::Windows,
            )
        } else {
            point.at(word_offset)
        };
        if self
            .emitter
            .metadata
            .statepoints
            .last()
            .is_some_and(|last| last.word_offset() == word_offset)
        {
            self.emitter.metadata.statepoints.pop();
            self.emitter
                .metadata
                .recovery_values
                .retain(|value| value.word_offset() != word_offset);
        }
        self.emitter.metadata.statepoints.push(point);
        self.emitter.metadata.recovery_values.extend(
            inherited
                .into_iter()
                .map(|value| CompiledRecoveryValue::new(word_offset, value.slot(), value.value())),
        );
        self.emitter
            .metadata
            .recovery_values
            .extend(progress.iter().map(|&(slot, register, width)| {
                let bits = match width {
                    Width::W32 => 32,
                    Width::X64 => 64,
                };
                CompiledRecoveryValue::new(
                    word_offset,
                    slot,
                    RecoveryScalar::register(register, 0, bits),
                )
            }));
        Ok(())
    }

    fn record_string_memory(
        &mut self,
        word_offset: u32,
        kind: MemoryAccessKind,
        access: MemoryAccess,
        native_flags: bool,
        flag_snapshot: Option<CompiledFlagSnapshot>,
        progress: &[(StateSlot, Gpr, Width)],
    ) -> Result<(), CompileError> {
        self.record_memory_with_snapshot(word_offset, kind, access, flag_snapshot)?;
        self.record_string_statepoint(word_offset, native_flags, progress)
    }

    fn emit_segmented_address(
        &mut self,
        dst: Gpr,
        offset: Gpr,
        segment_base: ValueId,
        address_width: Width,
    ) -> Result<(), CompileError> {
        let checkpoint = self.scratch.checkpoint();
        let seg = self.input(segment_base, Width::X64)?;
        match (self.emitter.superblock.mode(), address_width) {
            (aarch64_ir::GuestMode::X86, Width::W32) => jit!(self.writer();
                add W(dst.index()), W(seg.index()), W(offset.index())
            )?,
            (_, Width::W32) => jit!(self.writer();
                add X(dst.index()), X(seg.index()), W(offset.index()), uxtw
            )?,
            (_, Width::X64) => jit!(self.writer();
                add X(dst.index()), X(seg.index()), X(offset.index())
            )?,
        }
        self.scratch.restore(checkpoint);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::compile::lower) fn string_load(
        &mut self,
        next_address: ValueId,
        result: ValueId,
        address: ValueId,
        previous: ValueId,
        count: ValueId,
        step: ValueId,
        segment_base: ValueId,
    ) -> Result<(), CompileError> {
        let access = self.memory_access()?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_address)?)?;
        let value_width = width(self.value_type(result)?)?;
        let single = immediate(self.emitter.superblock, count) == Some(1);
        let segment = (immediate(self.emitter.superblock, segment_base) != Some(0))
            .then_some(segment_base);

        let (address_out, address_spill) = self.output_or_scratch(next_address)?;
        let (value_out, value_spill) = self.output_or_scratch(result)?;
        if !single || matches!(access.size(), AccessSize::Byte | AccessSize::Word) {
            self.copy_inputs(&[(address_out, address), (value_out, previous)])?;
        } else {
            self.copy_inputs(&[(address_out, address)])?;
        }

        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0x9_i64)?;
        }

        if single {
            let step = self.element_step(step, access.size())?;
            self.load_string_element(
                access,
                size,
                address_out,
                address_width,
                segment,
                value_out,
                value_width,
                None,
            )?;
            self.advance_address(address_out, address_width, step)?;
        } else {
            let count_out = self.scratch.take()?;
            self.copy_to(count_out, count, address_width)?;
            let done_branch = self.writer().pos();
            match address_width {
                Width::W32 => jit!(self.writer(); cbz W(count_out.index()), 0_i64)?,
                Width::X64 => jit!(self.writer(); cbz X(count_out.index()), 0_i64)?,
            }

            let step = self.element_step(step, access.size())?;
            let loop_start = self.writer().pos();
            let progress = [
                (StateSlot::Gpr(6), address_out, address_width),
                (StateSlot::Gpr(1), count_out, address_width),
            ];
            let accumulator = (StateSlot::Gpr(0), value_out, value_width);
            let progress_with_accumulator = [progress[0], progress[1], accumulator];
            let progress = if self.emitter.config.string_fault_semantics
                == StringFaultSemantics::Architectural
            {
                &progress_with_accumulator[..]
            } else {
                &progress[..]
            };
            self.load_string_element(
                access,
                size,
                address_out,
                address_width,
                segment,
                value_out,
                value_width,
                Some(progress),
            )?;
            self.advance_address(address_out, address_width, step)?;
            match address_width {
                Width::W32 => jit!(self.writer();
                    sub W(count_out.index()), W(count_out.index()), 1_i64
                )?,
                Width::X64 => jit!(self.writer();
                    sub X(count_out.index()), X(count_out.index()), 1_i64
                )?,
            }
            let loop_branch = self.writer().pos();
            match address_width {
                Width::W32 => jit!(self.writer(); cbnz W(count_out.index()), 0_i64)?,
                Width::X64 => jit!(self.writer(); cbnz X(count_out.index()), 0_i64)?,
            }
            patch_relocation(
                self.writer(),
                loop_branch,
                loop_start,
                BranchRelocKind::Cbz19,
            )?;
            let done = self.writer().pos();
            patch_relocation(self.writer(), done_branch, done, BranchRelocKind::Cbz19)?;
        }

        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        self.finish(address_out, address_spill)?;
        self.finish(value_out, value_spill)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_string_element(
        &mut self,
        access: MemoryAccess,
        size: ScalarSize,
        address: Gpr,
        address_width: Width,
        segment_base: Option<ValueId>,
        value: Gpr,
        value_width: Width,
        progress: Option<&[(StateSlot, Gpr, Width)]>,
    ) -> Result<(), CompileError> {
        let checkpoint = self.scratch.checkpoint();
        let (effective_address, loaded) = match (
            segment_base,
            matches!(access.size(), AccessSize::Byte | AccessSize::Word),
        ) {
            (Some(seg_base), true) => {
                let ea = self.scratch.take()?;
                self.emit_segmented_address(ea, address, seg_base, address_width)?;
                (ea, ea)
            }
            (Some(seg_base), false) => {
                let ea = self.scratch.take()?;
                self.emit_segmented_address(ea, address, seg_base, address_width)?;
                (ea, value)
            }
            (None, true) => (address, self.scratch.take()?),
            (None, false) => (address, value),
        };
        let address = HostAddress::base(effective_address);
        let relaxed = size.load(loaded, address);
        let fault = match access.order() {
            MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel => self.acquire_load(access, size, address, loaded)?,
        };
        if let Some(progress) = progress {
            self.record_string_memory(
                fault,
                MemoryAccessKind::Load,
                access,
                false,
                None,
                progress,
            )?;
        } else {
            self.record_memory(fault, MemoryAccessKind::Load, access)?;
        }

        let bits = match access.size() {
            AccessSize::Byte => 8,
            AccessSize::Word => 16,
            AccessSize::Dword | AccessSize::Qword => {
                self.scratch.restore(checkpoint);
                return Ok(());
            }
            AccessSize::Vec128 | AccessSize::Vec256 => unreachable!(),
        };
        match value_width {
            Width::W32 => jit!(self.writer();
                bfxil W(value.index()), W(loaded.index()), #0, #bits
            )?,
            Width::X64 => jit!(self.writer();
                bfxil X(value.index()), X(loaded.index()), #0, #bits
            )?,
        }
        self.scratch.restore(checkpoint);
        Ok(())
    }

    pub(in crate::compile::lower) fn string_store(
        &mut self,
        next_address: ValueId,
        next_count: ValueId,
        address: ValueId,
        value: ValueId,
        count: ValueId,
        step: ValueId,
    ) -> Result<(), CompileError> {
        let access = self.memory_access()?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_address)?)?;
        let value_width = width(self.value_type(value)?)?;

        let (address_out, address_spill) = self.output_or_scratch(next_address)?;
        let (count_out, count_spill) = self.output_or_scratch(next_count)?;
        self.copy_inputs(&[(address_out, address), (count_out, count)])?;

        if immediate(self.emitter.superblock, count) == Some(1) {
            let step_reg = self.element_step(step, access.size())?;
            let value = self.input(value, value_width)?;
            if access.order() == MemoryOrder::Barriered {
                jit!(self.writer(); dmb 0x9_i64)?;
            }
            let address = HostAddress::base(address_out);
            let relaxed = size.store(value.into(), address);
            let fault = match access.order() {
                MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
                MemoryOrder::AcqRel => self.release_store(access, size, address, value.into())?,
            };
            self.record_memory(fault, MemoryAccessKind::Store, access)?;
            self.advance_address(address_out, address_width, step_reg)?;
            match address_width {
                Width::W32 => {
                    jit!(self.writer(); sub W(count_out.index()), W(count_out.index()), 1_i64)?
                }
                Width::X64 => {
                    jit!(self.writer(); sub X(count_out.index()), X(count_out.index()), 1_i64)?
                }
            }
            if access.order() == MemoryOrder::Barriered {
                jit!(self.writer(); dmb 0xb_i64)?;
            }
            self.finish(address_out, address_spill)?;
            return self.finish(count_out, count_spill);
        }

        let step_reg = self.scratch.take()?;
        let checkpoint = self.scratch.checkpoint();
        let step_in = self.input(step, Width::W32)?;
        emit_move(&mut self.emitter.writer, Width::W32, step_reg, step_in)?;
        self.scratch.restore(checkpoint);

        let step_shift = match access.size() {
            AccessSize::Byte => 0,
            AccessSize::Word => 8,
            AccessSize::Dword => 16,
            AccessSize::Qword => 24,
            AccessSize::Vec128 | AccessSize::Vec256 => unreachable!(),
        };
        let writer = &mut self.emitter.writer;
        if step_shift != 0 {
            jit!(writer; asr W(step_reg.index()), W(step_reg.index()), #step_shift)?;
        }
        jit!(writer; sxtb W(step_reg.index()), W(step_reg.index()))?;
        if address_width == Width::X64 {
            jit!(writer; sxtw X(step_reg.index()), W(step_reg.index()))?;
        }

        if access.order() == MemoryOrder::Barriered {
            jit!(writer; dmb 0x9_i64)?;
        }
        let done_branch = writer.pos();
        match address_width {
            Width::W32 => jit!(writer; cbz W(count_out.index()), 0_i64)?,
            Width::X64 => jit!(writer; cbz X(count_out.index()), 0_i64)?,
        }
        let value = self.input(value, value_width)?;
        let wide_done = if address_width == Width::X64
            && !self.scratch.checkpoint().is_empty()
            && !self.vector_scratch.checkpoint().is_empty()
        {
            Some(self.emit_wide_store(size, access, address_out, count_out, value, step_reg)?)
        } else {
            None
        };
        let loop_start = self.writer().pos();
        let address = HostAddress::base(address_out);
        let relaxed = size.store(value.into(), address);
        let fault = match access.order() {
            MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel => self.release_store(access, size, address, value.into())?,
        };
        let progress = [
            (StateSlot::Gpr(7), address_out, address_width),
            (StateSlot::Gpr(1), count_out, address_width),
        ];
        self.record_string_memory(
            fault,
            MemoryAccessKind::Store,
            access,
            false,
            None,
            &progress,
        )?;
        let writer = &mut self.emitter.writer;
        match address_width {
            Width::W32 => jit!(writer;
                add W(address_out.index()), W(address_out.index()), W(step_reg.index());
                sub W(count_out.index()), W(count_out.index()), 1_i64
            )?,
            Width::X64 => jit!(writer;
                add X(address_out.index()), X(address_out.index()), X(step_reg.index());
                sub X(count_out.index()), X(count_out.index()), 1_i64
            )?,
        }
        let loop_branch = writer.pos();
        match address_width {
            Width::W32 => jit!(writer; cbnz W(count_out.index()), 0_i64)?,
            Width::X64 => jit!(writer; cbnz X(count_out.index()), 0_i64)?,
        }
        patch_relocation(writer, loop_branch, loop_start, BranchRelocKind::Cbz19)?;
        let done = writer.pos();
        patch_relocation(writer, done_branch, done, BranchRelocKind::Cbz19)?;
        if let Some(branch) = wide_done {
            patch_relocation(writer, branch, done, BranchRelocKind::B26)?;
        }
        if access.order() == MemoryOrder::Barriered {
            jit!(writer; dmb 0xb_i64)?;
        }
        self.finish(address_out, address_spill)?;
        self.finish(count_out, count_spill)
    }

    fn emit_wide_store(
        &mut self,
        size: ScalarSize,
        access: MemoryAccess,
        address: Gpr,
        count: Gpr,
        value: Gpr,
        step: Gpr,
    ) -> Result<usize, CompileError> {
        let checkpoint = self.scratch.checkpoint();
        let vector_checkpoint = self.vector_scratch.checkpoint();
        let tmp = self.scratch.take()?;
        let vec = self.vector_scratch.take()?;
        let committed_progress = [
            (StateSlot::Gpr(7), address, Width::X64),
            (StateSlot::Gpr(1), count, Width::X64),
        ];

        let elem_bytes = i64::from(size.access_size().bytes());
        let shift = elem_bytes.trailing_zeros() as i64;
        let count_shift = 5 - shift;
        let count_shift64 = 6 - shift;
        let elems_per_64 = 64 >> shift;
        let elems_per_32 = 32 >> shift;
        let elems_per_16 = 16 >> shift;
        let elems_per_8 = 8 >> shift;

        let backward = self.writer().pos();
        self.writer()
            .emit_word(enc::tbnz(1, 31, u32::from(step.index()), 0))?;
        jit!(self.writer(); lsr X(tmp.index()), X(count.index()), count_shift)?;
        let short = self.writer().pos();
        jit!(self.writer(); cbz X(tmp.index()), 0_i64)?;

        let unaligned = if elem_bytes > 1 {
            let align_mask = elem_bytes - 1;
            jit!(self.writer(); and X(tmp.index()), X(address.index()), align_mask)?;
            let branch = self.writer().pos();
            jit!(self.writer(); cbnz X(tmp.index()), 0_i64)?;
            Some(branch)
        } else {
            None
        };

        if access.order() != MemoryOrder::Relaxed {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        match size {
            ScalarSize::Byte => jit!(self.writer(); dup V(vec.index()).b16, W(value.index()))?,
            ScalarSize::Word => jit!(self.writer(); dup V(vec.index()).h8, W(value.index()))?,
            ScalarSize::Dword => jit!(self.writer(); dup V(vec.index()).s4, W(value.index()))?,
            ScalarSize::Qword => jit!(self.writer(); dup V(vec.index()).d2, X(value.index()))?,
        }

        let elem_access = MemoryAccess::temporal(
            size.access_size(),
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            access.fault(),
            access.restart(),
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        let qword_access = MemoryAccess::temporal(
            AccessSize::Qword,
            Alignment::Known(3),
            MemoryOrder::Relaxed,
            access.fault(),
            access.restart(),
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        let vec_access = MemoryAccess::temporal(
            AccessSize::Vec128,
            Alignment::Known(4),
            MemoryOrder::Relaxed,
            access.fault(),
            access.restart(),
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        let vec256_access = MemoryAccess::temporal(
            AccessSize::Vec256,
            Alignment::Known(5),
            MemoryOrder::Relaxed,
            access.fault(),
            access.restart(),
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;

        jit!(self.writer(); and X(tmp.index()), X(address.index()), 31_i64)?;
        let already_aligned = self.writer().pos();
        jit!(self.writer(); cbz X(tmp.index()), 0_i64)?;

        let align_loop = self.writer().pos();
        let align_word = size.store(value.into(), HostAddress::base(address));
        self.emit_atomic_store_step(
            address,
            count,
            tmp,
            step,
            elem_bytes,
            1,
            elem_access,
            |ctx| ctx.writer().emit_word(align_word).map_err(Into::into),
        )?;
        jit!(self.writer(); and X(tmp.index()), X(address.index()), 31_i64)?;
        let more_align = self.writer().pos();
        jit!(self.writer(); cbnz X(tmp.index()), 0_i64)?;
        patch_relocation(self.writer(), more_align, align_loop, BranchRelocKind::Cbz19)?;

        let aligned32 = self.writer().pos();
        patch_relocation(
            self.writer(),
            already_aligned,
            aligned32,
            BranchRelocKind::Cbz19,
        )?;
        jit!(self.writer(); lsr X(tmp.index()), X(count.index()), count_shift64)?;
        let skip_loop64 = self.writer().pos();
        jit!(self.writer(); cbz X(tmp.index()), 0_i64)?;

        let already_aligned64 = self.writer().pos();
        self.writer()
            .emit_word(enc::tbz(0, 5, u32::from(address.index()), 0))?;
        self.emit_atomic_store_step(
            address,
            count,
            tmp,
            step,
            32,
            elems_per_32,
            vec256_access,
            |ctx| {
                jit!(ctx.writer(); stp Q(vec.index()), Q(vec.index()), [X(address.index())])
                    .map_err(Into::into)
            },
        )?;
        jit!(self.writer(); lsr X(tmp.index()), X(count.index()), count_shift64)?;
        let skip_loop64_after_align = self.writer().pos();
        jit!(self.writer(); cbz X(tmp.index()), 0_i64)?;

        let loop64 = self.writer().pos();
        patch_relocation(
            self.writer(),
            already_aligned64,
            loop64,
            BranchRelocKind::Tbz14,
        )?;
        self.emit_atomic_store_step(
            address,
            count,
            tmp,
            step,
            64,
            elems_per_64,
            vec256_access,
            |ctx| {
                jit!(ctx.writer();
                    stp Q(vec.index()), Q(vec.index()), [X(address.index())];
                    stp Q(vec.index()), Q(vec.index()), [X(address.index()), #32]
                )
                .map_err(Into::into)
            },
        )?;
        jit!(self.writer(); lsr X(tmp.index()), X(count.index()), count_shift64)?;
        let more64 = self.writer().pos();
        jit!(self.writer(); cbnz X(tmp.index()), 0_i64)?;
        patch_relocation(self.writer(), more64, loop64, BranchRelocKind::Cbz19)?;

        let tail32 = self.writer().pos();
        patch_relocation(self.writer(), skip_loop64, tail32, BranchRelocKind::Cbz19)?;
        patch_relocation(
            self.writer(),
            skip_loop64_after_align,
            tail32,
            BranchRelocKind::Cbz19,
        )?;
        let skip_tail32 = self.writer().pos();
        self.writer()
            .emit_word(enc::tbz(0, count_shift as u32, u32::from(count.index()), 0))?;
        self.emit_atomic_store_step(
            address,
            count,
            tmp,
            step,
            32,
            elems_per_32,
            vec256_access,
            |ctx| {
                jit!(ctx.writer(); stp Q(vec.index()), Q(vec.index()), [X(address.index())])
                    .map_err(Into::into)
            },
        )?;

        let tail16 = self.writer().pos();
        patch_relocation(self.writer(), skip_tail32, tail16, BranchRelocKind::Tbz14)?;
        let skip_tail16 = self.writer().pos();
        self.writer()
            .emit_word(enc::tbz(0, (4 - shift) as u32, u32::from(count.index()), 0))?;
        self.emit_atomic_store_step(
            address,
            count,
            tmp,
            step,
            16,
            elems_per_16,
            vec_access,
            |ctx| jit!(ctx.writer(); str Q(vec.index()), [X(address.index())]).map_err(Into::into),
        )?;

        let tail8 = self.writer().pos();
        patch_relocation(self.writer(), skip_tail16, tail8, BranchRelocKind::Tbz14)?;
        let skip_tail8 = self.writer().pos();
        self.writer()
            .emit_word(enc::tbz(0, (3 - shift) as u32, u32::from(count.index()), 0))?;
        self.emit_atomic_store_step(
            address,
            count,
            tmp,
            step,
            8,
            elems_per_8,
            qword_access,
            |ctx| jit!(ctx.writer(); str D(vec.index()), [X(address.index())]).map_err(Into::into),
        )?;

        let tail_elems = self.writer().pos();
        patch_relocation(self.writer(), skip_tail8, tail_elems, BranchRelocKind::Tbz14)?;
        let no_tail_elems = if size != ScalarSize::Qword {
            let branch = self.writer().pos();
            jit!(self.writer(); cbz X(count.index()), 0_i64)?;
            let tail_elem_loop = self.writer().pos();
            let tail_word = size.store(value.into(), HostAddress::base(address));
            self.emit_atomic_store_step(
                address,
                count,
                tmp,
                step,
                elem_bytes,
                1,
                elem_access,
                |ctx| ctx.writer().emit_word(tail_word).map_err(Into::into),
            )?;
            let more_tail_elems = self.writer().pos();
            jit!(self.writer(); cbnz X(count.index()), 0_i64)?;
            patch_relocation(
                self.writer(),
                more_tail_elems,
                tail_elem_loop,
                BranchRelocKind::Cbz19,
            )?;
            Some(branch)
        } else {
            None
        };

        let bulk_done = self.writer().pos();
        if let Some(branch) = no_tail_elems {
            patch_relocation(self.writer(), branch, bulk_done, BranchRelocKind::Cbz19)?;
        }
        if access.order() == MemoryOrder::AcqRel {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        let done_jump = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;

        let scalar = self.writer().pos();
        let scalar_offset = self.position()?;
        self.record_string_statepoint(scalar_offset, false, &committed_progress)?;
        patch_relocation(self.writer(), backward, scalar, BranchRelocKind::Tbz14)?;
        patch_relocation(self.writer(), short, scalar, BranchRelocKind::Cbz19)?;
        if let Some(branch) = unaligned {
            patch_relocation(self.writer(), branch, scalar, BranchRelocKind::Cbz19)?;
        }
        self.vector_scratch.restore(vector_checkpoint);
        self.scratch.restore(checkpoint);
        Ok(done_jump)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_atomic_store_step(
        &mut self,
        address: Gpr,
        count: Gpr,
        next_address: Gpr,
        next_count: Gpr,
        bytes: i64,
        elems: i64,
        store_access: MemoryAccess,
        emit_store: impl FnOnce(&mut Self) -> Result<(), CompileError>,
    ) -> Result<(), CompileError> {
        let before_progress = [
            (StateSlot::Gpr(7), address, Width::X64),
            (StateSlot::Gpr(1), count, Width::X64),
        ];
        let step_start = self.position()?;
        self.record_string_statepoint(step_start, false, &before_progress)?;
        jit!(self.writer();
            add X(next_address.index()), X(address.index()), bytes;
            sub X(next_count.index()), X(count.index()), elems
        )?;
        let fault = self.position()?;
        emit_store(self)?;
        self.record_string_memory(
            fault,
            MemoryAccessKind::Store,
            store_access,
            false,
            None,
            &before_progress,
        )?;
        let commit_addr = self.position()?;
        self.record_string_statepoint(
            commit_addr,
            false,
            &[
                (StateSlot::Gpr(7), next_address, Width::X64),
                (StateSlot::Gpr(1), count, Width::X64),
            ],
        )?;
        jit!(self.writer(); mov X(address.index()), X(next_address.index()))?;
        let commit_count = self.position()?;
        self.record_string_statepoint(
            commit_count,
            false,
            &[
                (StateSlot::Gpr(7), address, Width::X64),
                (StateSlot::Gpr(1), next_count, Width::X64),
            ],
        )?;
        jit!(self.writer(); mov X(count.index()), X(next_count.index()))?;
        let committed = self.position()?;
        self.record_string_statepoint(committed, false, &before_progress)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::compile::lower) fn string_copy(
        &mut self,
        next_source: ValueId,
        next_destination: ValueId,
        next_count: ValueId,
        source: ValueId,
        destination: ValueId,
        count: ValueId,
        step: ValueId,
        segment_base: ValueId,
    ) -> Result<(), CompileError> {
        let access = self.memory_access()?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_source)?)?;
        if self.value_type(next_destination)? != self.value_type(next_source)? {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let segment = (immediate(self.emitter.superblock, segment_base) != Some(0))
            .then_some(segment_base);

        let initial_scratch = self.scratch.checkpoint();
        let (destination_reg, destination_spill) = self.output_or_scratch(next_destination)?;
        let (source_reg, source_spill) = self.output_or_scratch(next_source)?;
        let (count_reg, count_spill) = self.output_or_scratch(next_count)?;
        self.copy_inputs(&[
            (destination_reg, destination),
            (source_reg, source),
            (count_reg, count),
        ])?;

        if immediate(self.emitter.superblock, count) == Some(1) {
            let loop_scratch = self.scratch.checkpoint();
            let value = self.scratch.take()?;
            if access.order() == MemoryOrder::Barriered {
                jit!(self.writer(); dmb 0x9_i64)?;
            }

            let source_ea = if let Some(seg_base) = segment {
                self.emit_segmented_address(value, source_reg, seg_base, address_width)?;
                value
            } else {
                source_reg
            };
            let source_address = HostAddress::base(source_ea);
            let relaxed = size.load(value, source_address);
            let load = match access.order() {
                MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
                MemoryOrder::AcqRel => self.acquire_load(access, size, source_address, value)?,
            };
            self.record_memory(load, MemoryAccessKind::Load, access)?;

            let destination_address = HostAddress::base(destination_reg);
            let relaxed = size.store(value.into(), destination_address);
            let store = match access.order() {
                MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
                MemoryOrder::AcqRel => {
                    self.release_store(access, size, destination_address, value.into())?
                }
            };
            self.record_memory(store, MemoryAccessKind::Store, access)?;

            self.scratch.restore(loop_scratch);
            let step_reg = self.element_step(step, access.size())?;
            self.advance_address(source_reg, address_width, step_reg)?;
            self.advance_address(destination_reg, address_width, step_reg)?;
            match address_width {
                Width::W32 => {
                    jit!(self.writer(); sub W(count_reg.index()), W(count_reg.index()), 1_i64)?
                }
                Width::X64 => {
                    jit!(self.writer(); sub X(count_reg.index()), X(count_reg.index()), 1_i64)?
                }
            }
            if access.order() == MemoryOrder::Barriered {
                jit!(self.writer(); dmb 0xb_i64)?;
            }
            self.scratch.restore(initial_scratch);
            self.finish(source_reg, source_spill)?;
            self.finish(destination_reg, destination_spill)?;
            return self.finish(count_reg, count_spill);
        }

        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0x9_i64)?;
        }
        let done_branch = self.emitter.writer.pos();
        match address_width {
            Width::W32 => jit!(self.writer(); cbz W(count_reg.index()), 0_i64)?,
            Width::X64 => jit!(self.writer(); cbz X(count_reg.index()), 0_i64)?,
        }

        let direction =
            immediate(self.emitter.superblock, step).map(|step| (step as u32 as i32) < 0);
        let backward_branch = if direction.is_none() {
            let checkpoint = self.scratch.checkpoint();
            let step = self.input(step, Width::W32)?;
            let branch = self.emitter.writer.pos();
            self.writer()
                .emit_word(enc::tbnz(0, 31, u32::from(step.index()), 0))?;
            self.scratch.restore(checkpoint);
            Some(branch)
        } else {
            None
        };
        let value = self.scratch.take()?;
        let copy_loop = StringCopyLoop {
            source: source_reg,
            destination: destination_reg,
            count: count_reg,
            value,
            size,
            access,
            address_width,
            segment_base: segment,
        };

        let skip_backward = match direction {
            Some(backward) => {
                self.emit_copy_loop(copy_loop, backward)?;
                None
            }
            None => {
                self.emit_copy_loop(copy_loop, false)?;
                let skip = self.emitter.writer.pos();
                jit!(self.writer(); b 0_i64)?;
                let backward = self.emitter.writer.pos();
                patch_relocation(
                    self.writer(),
                    backward_branch.unwrap_or_else(|| unreachable!()),
                    backward,
                    BranchRelocKind::Tbz14,
                )?;
                self.emit_copy_loop(copy_loop, true)?;
                Some(skip)
            }
        };
        let done = self.emitter.writer.pos();
        if let Some(skip) = skip_backward {
            patch_relocation(self.writer(), skip, done, BranchRelocKind::B26)?;
        }
        patch_relocation(self.writer(), done_branch, done, BranchRelocKind::Cbz19)?;
        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        self.scratch.restore(initial_scratch);
        self.finish(source_reg, source_spill)?;
        self.finish(destination_reg, destination_spill)?;
        self.finish(count_reg, count_spill)
    }

    pub(in crate::compile::lower) fn string_scan(
        &mut self,
        next_address: ValueId,
        next_count: ValueId,
        address: ValueId,
        value: ValueId,
        count: ValueId,
        step: ValueId,
    ) -> Result<(), CompileError> {
        let control = StringScanAccess::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let access = self
            .emitter
            .superblock
            .memory_access(control.memory())
            .copied()
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_address)?)?;
        if self.value_type(next_count)? != self.value_type(next_address)? {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let value_width = width(self.value_type(value)?)?;

        let (address_out, address_spill) = self.output_or_scratch(next_address)?;
        let (count_out, count_spill) = self.output_or_scratch(next_count)?;
        self.copy_inputs(&[(address_out, address), (count_out, count)])?;

        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0x9_i64)?;
        }
        let initial_done = self.writer().pos();
        match address_width {
            Width::W32 => jit!(self.writer(); cbz W(count_out.index()), 0_i64)?,
            Width::X64 => jit!(self.writer(); cbz X(count_out.index()), 0_i64)?,
        }
        let step = self.element_step(step, access.size())?;
        let value = self.input(value, value_width)?;
        let value = if [
            self.emitter.config.flags().pf(),
            self.emitter.config.flags().af(),
        ]
        .contains(&value)
        {
            let preserved = self.scratch.take()?;
            emit_move(&mut self.emitter.writer, value_width, preserved, value)?;
            preserved
        } else {
            value
        };
        let loaded = self.scratch.take()?;
        let flag_snapshot =
            if self.emitter.config.string_fault_semantics == StringFaultSemantics::Architectural {
                let saved = self.vector_scratch.take()?;
                Some(self.save_native_flags(saved, loaded)?)
            } else {
                None
            };
        if size == ScalarSize::Byte
            && address_width == Width::X64
            && control.repeat() != StringRepeat::None
        {
            self.emit_wide_byte_scan(
                access,
                control.repeat(),
                address_out,
                count_out,
                value,
                step,
                loaded,
                flag_snapshot,
            )?;
        }
        let loop_start = self.writer().pos();
        let address = HostAddress::base(address_out);
        let relaxed = size.load(loaded, address);
        let fault = match access.order() {
            MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
            MemoryOrder::AcqRel => self.acquire_load(access, size, address, loaded)?,
        };
        let progress = [
            (StateSlot::Gpr(7), address_out, address_width),
            (StateSlot::Gpr(1), count_out, address_width),
        ];
        let progress = match control.repeat() {
            StringRepeat::None => &progress[..1],
            StringRepeat::WhileEqual | StringRepeat::WhileNotEqual => &progress[..],
        };
        self.record_string_memory(
            fault,
            MemoryAccessKind::Load,
            access,
            true,
            flag_snapshot,
            progress,
        )?;

        self.compare_string_element(size, value, loaded)?;
        self.advance_address(address_out, address_width, step)?;
        match address_width {
            Width::W32 => jit!(self.writer();
                sub W(count_out.index()), W(count_out.index()), 1_i64
            )?,
            Width::X64 => jit!(self.writer();
                sub X(count_out.index()), X(count_out.index()), 1_i64
            )?,
        }

        let exhausted = if control.repeat() == StringRepeat::None {
            None
        } else {
            let branch = self.writer().pos();
            match address_width {
                Width::W32 => jit!(self.writer(); cbz W(count_out.index()), 0_i64)?,
                Width::X64 => jit!(self.writer(); cbz X(count_out.index()), 0_i64)?,
            }
            Some(branch)
        };
        let repeat = match control.repeat() {
            StringRepeat::None => None,
            StringRepeat::WhileEqual => {
                let branch = self.writer().pos();
                jit!(self.writer(); b.eq 0_i64)?;
                Some(branch)
            }
            StringRepeat::WhileNotEqual => {
                let branch = self.writer().pos();
                jit!(self.writer(); b.ne 0_i64)?;
                Some(branch)
            }
        };

        let done = self.writer().pos();
        patch_relocation(
            &mut self.emitter.writer,
            initial_done,
            done,
            BranchRelocKind::Cbz19,
        )?;
        if let Some(branch) = exhausted {
            patch_relocation(
                &mut self.emitter.writer,
                branch,
                done,
                BranchRelocKind::Cbz19,
            )?;
        }
        if let Some(branch) = repeat {
            patch_relocation(
                &mut self.emitter.writer,
                branch,
                loop_start,
                BranchRelocKind::BCond19,
            )?;
        }
        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        self.finish(address_out, address_spill)?;
        self.finish(count_out, count_spill)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::compile::lower) fn string_compare(
        &mut self,
        next_source: ValueId,
        next_destination: ValueId,
        next_count: ValueId,
        source: ValueId,
        destination: ValueId,
        count: ValueId,
        step: ValueId,
        segment_base: ValueId,
    ) -> Result<(), CompileError> {
        let control = StringCompareAccess::decode(self.aux())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let access = self
            .emitter
            .superblock
            .memory_access(control.memory())
            .copied()
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let size = ScalarSize::from_access(access.size())
            .ok_or(CompileError::InvalidInstruction(self.inst))?;
        let address_width = width(self.value_type(next_source)?)?;
        if self.value_type(next_destination)? != self.value_type(next_source)?
            || self.value_type(next_count)? != self.value_type(next_source)?
        {
            return Err(CompileError::InvalidInstruction(self.inst));
        }
        let segment = (immediate(self.emitter.superblock, segment_base) != Some(0))
            .then_some(segment_base);

        let (source_out, source_spill) = self.output_or_scratch(next_source)?;
        let (destination_out, destination_spill) = self.output_or_scratch(next_destination)?;
        let (count_out, count_spill) = self.output_or_scratch(next_count)?;
        self.copy_inputs(&[
            (source_out, source),
            (destination_out, destination),
            (count_out, count),
        ])?;

        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0x9_i64)?;
        }
        let initial_done = self.writer().pos();
        match address_width {
            Width::W32 => jit!(self.writer(); cbz W(count_out.index()), 0_i64)?,
            Width::X64 => jit!(self.writer(); cbz X(count_out.index()), 0_i64)?,
        }
        let step = self.element_step(step, access.size())?;
        let source_value = self.scratch.take()?;
        let destination_value = self.emitter.config.flags().pf();
        let flag_snapshot =
            if self.emitter.config.string_fault_semantics == StringFaultSemantics::Architectural {
                let saved = self.vector_scratch.take()?;
                Some(self.save_native_flags(saved, source_value)?)
            } else {
                None
            };
        if segment.is_none()
            && size == ScalarSize::Byte
            && address_width == Width::X64
            && control.repeat() != StringRepeat::None
        {
            self.emit_wide_byte_compare(
                access,
                control.repeat(),
                source_out,
                destination_out,
                count_out,
                step,
                source_value,
                flag_snapshot,
            )?;
        }
        let loop_start = self.writer().pos();
        for (is_source, address, value) in [
            (true, source_out, source_value),
            (false, destination_out, destination_value),
        ] {
            let effective_address = if is_source
                && let Some(seg_base) = segment
            {
                self.emit_segmented_address(value, address, seg_base, address_width)?;
                value
            } else {
                address
            };
            let address = HostAddress::base(effective_address);
            let relaxed = size.load(value, address);
            let fault = match access.order() {
                MemoryOrder::Relaxed | MemoryOrder::Barriered => self.emit_word(relaxed)?,
                MemoryOrder::AcqRel => self.acquire_load(access, size, address, value)?,
            };
            let progress = [
                (StateSlot::Gpr(6), source_out, address_width),
                (StateSlot::Gpr(7), destination_out, address_width),
                (StateSlot::Gpr(1), count_out, address_width),
            ];
            let progress = match control.repeat() {
                StringRepeat::None => &progress[..2],
                StringRepeat::WhileEqual | StringRepeat::WhileNotEqual => &progress[..],
            };
            self.record_string_memory(
                fault,
                MemoryAccessKind::Load,
                access,
                true,
                flag_snapshot,
                progress,
            )?;
        }
        self.advance_address(source_out, address_width, step)?;
        self.advance_address(destination_out, address_width, step)?;
        match address_width {
            Width::W32 => jit!(self.writer();
                sub W(count_out.index()), W(count_out.index()), 1_i64
            )?,
            Width::X64 => jit!(self.writer();
                sub X(count_out.index()), X(count_out.index()), 1_i64
            )?,
        }
        self.compare_string_element(size, source_value, destination_value)?;

        let exhausted = if control.repeat() == StringRepeat::None {
            None
        } else {
            let branch = self.writer().pos();
            match address_width {
                Width::W32 => jit!(self.writer(); cbz W(count_out.index()), 0_i64)?,
                Width::X64 => jit!(self.writer(); cbz X(count_out.index()), 0_i64)?,
            }
            Some(branch)
        };
        let repeat = match control.repeat() {
            StringRepeat::None => None,
            StringRepeat::WhileEqual => {
                let branch = self.writer().pos();
                jit!(self.writer(); b.eq 0_i64)?;
                Some(branch)
            }
            StringRepeat::WhileNotEqual => {
                let branch = self.writer().pos();
                jit!(self.writer(); b.ne 0_i64)?;
                Some(branch)
            }
        };

        let done = self.writer().pos();
        patch_relocation(self.writer(), initial_done, done, BranchRelocKind::Cbz19)?;
        if let Some(branch) = exhausted {
            patch_relocation(self.writer(), branch, done, BranchRelocKind::Cbz19)?;
        }
        if let Some(branch) = repeat {
            patch_relocation(self.writer(), branch, loop_start, BranchRelocKind::BCond19)?;
        }
        if access.order() == MemoryOrder::Barriered {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        self.finish(source_out, source_spill)?;
        self.finish(destination_out, destination_spill)?;
        self.finish(count_out, count_spill)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_wide_byte_scan(
        &mut self,
        access: MemoryAccess,
        repeat: StringRepeat,
        address: Gpr,
        count: Gpr,
        value: Gpr,
        step: Gpr,
        tmp: Gpr,
        flag_snapshot: Option<CompiledFlagSnapshot>,
    ) -> Result<(), CompileError> {
        let vector_checkpoint = self.vector_scratch.checkpoint();
        let (Some(pat), Some(chunk)) = (
            self.vector_scratch.try_take(),
            self.vector_scratch.try_take(),
        ) else {
            self.vector_scratch.restore(vector_checkpoint);
            return Ok(());
        };
        let vec_access = MemoryAccess::temporal(
            AccessSize::Vec128,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            access.fault(),
            access.restart(),
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        let progress = [
            (StateSlot::Gpr(7), address, Width::X64),
            (StateSlot::Gpr(1), count, Width::X64),
        ];
        let page_bit = self.emitter.config.host_page_size.trailing_zeros();

        let backward = self.writer().pos();
        self.writer()
            .emit_word(enc::tbnz(0, 31, u32::from(step.index()), 0))?;
        jit!(self.writer();
            sub X(tmp.index()), X(count.index()), 1_i64;
            lsr X(tmp.index()), X(tmp.index()), 4_i64
        )?;
        let short = self.writer().pos();
        jit!(self.writer(); cbz X(tmp.index()), 0_i64)?;
        jit!(self.writer(); dup V(pat.index()).b16, W(value.index()))?;

        let fast_loop = self.writer().pos();
        jit!(self.writer();
            add X(tmp.index()), X(address.index()), 15_i64;
            eor X(tmp.index()), X(tmp.index()), X(address.index())
        )?;
        let page_cross = self.writer().pos();
        self.writer()
            .emit_word(enc::tbnz(0, page_bit, u32::from(tmp.index()), 0))?;
        let load = self.position()?;
        jit!(self.writer(); ldr Q(chunk.index()), [X(address.index())])?;
        self.record_string_memory(
            load,
            MemoryAccessKind::Load,
            vec_access,
            true,
            flag_snapshot,
            &progress,
        )?;
        self.writer().emit_word(enc::cmeq_vec(
            1,
            0,
            chunk.index().into(),
            chunk.index().into(),
            pat.index().into(),
        ))?;
        let hit = match repeat {
            StringRepeat::WhileNotEqual => {
                self.writer().emit_word(enc::umaxv_vec(
                    1,
                    0,
                    chunk.index().into(),
                    chunk.index().into(),
                ))?;
                jit!(self.writer(); fmov W(tmp.index()), S(chunk.index()))?;
                let br = self.writer().pos();
                jit!(self.writer(); cbnz W(tmp.index()), 0_i64)?;
                br
            }
            StringRepeat::WhileEqual => {
                self.writer().emit_word(enc::uminv_vec(
                    1,
                    0,
                    chunk.index().into(),
                    chunk.index().into(),
                ))?;
                jit!(self.writer(); fmov W(tmp.index()), S(chunk.index()))?;
                let br = self.writer().pos();
                jit!(self.writer(); cbz W(tmp.index()), 0_i64)?;
                br
            }
            StringRepeat::None => unreachable!(),
        };
        jit!(self.writer();
            add X(address.index()), X(address.index()), 16_i64;
            sub X(count.index()), X(count.index()), 16_i64;
            sub X(tmp.index()), X(count.index()), 1_i64;
            lsr X(tmp.index()), X(tmp.index()), 4_i64
        )?;
        let again = self.writer().pos();
        jit!(self.writer(); cbnz X(tmp.index()), 0_i64)?;
        patch_relocation(self.writer(), again, fast_loop, BranchRelocKind::Cbz19)?;

        let fast_done = self.writer().pos();
        patch_relocation(self.writer(), page_cross, fast_done, BranchRelocKind::Tbz14)?;
        patch_relocation(self.writer(), hit, fast_done, BranchRelocKind::Cbz19)?;
        if access.order() == MemoryOrder::AcqRel {
            jit!(self.writer(); dmb 0x9_i64)?;
        }

        let scalar = self.writer().pos();
        patch_relocation(self.writer(), backward, scalar, BranchRelocKind::Tbz14)?;
        patch_relocation(self.writer(), short, scalar, BranchRelocKind::Cbz19)?;
        self.vector_scratch.restore(vector_checkpoint);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_wide_byte_compare(
        &mut self,
        access: MemoryAccess,
        repeat: StringRepeat,
        source: Gpr,
        destination: Gpr,
        count: Gpr,
        step: Gpr,
        tmp1: Gpr,
        flag_snapshot: Option<CompiledFlagSnapshot>,
    ) -> Result<(), CompileError> {
        let scratch_checkpoint = self.scratch.checkpoint();
        let vector_checkpoint = self.vector_scratch.checkpoint();
        let (Some(tmp2), Some(v_src), Some(v_dst)) = (
            self.scratch.try_take(),
            self.vector_scratch.try_take(),
            self.vector_scratch.try_take(),
        ) else {
            self.vector_scratch.restore(vector_checkpoint);
            self.scratch.restore(scratch_checkpoint);
            return Ok(());
        };
        let vec_access = MemoryAccess::temporal(
            AccessSize::Vec128,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            access.fault(),
            access.restart(),
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        let progress = [
            (StateSlot::Gpr(6), source, Width::X64),
            (StateSlot::Gpr(7), destination, Width::X64),
            (StateSlot::Gpr(1), count, Width::X64),
        ];
        let page_bit = self.emitter.config.host_page_size.trailing_zeros();

        let backward = self.writer().pos();
        self.writer()
            .emit_word(enc::tbnz(0, 31, u32::from(step.index()), 0))?;
        jit!(self.writer();
            sub X(tmp1.index()), X(count.index()), 1_i64;
            lsr X(tmp1.index()), X(tmp1.index()), 4_i64
        )?;
        let short = self.writer().pos();
        jit!(self.writer(); cbz X(tmp1.index()), 0_i64)?;

        let fast_loop = self.writer().pos();
        jit!(self.writer();
            add X(tmp1.index()), X(source.index()), 15_i64;
            eor X(tmp1.index()), X(tmp1.index()), X(source.index());
            add X(tmp2.index()), X(destination.index()), 15_i64;
            eor X(tmp2.index()), X(tmp2.index()), X(destination.index());
            orr X(tmp1.index()), X(tmp1.index()), X(tmp2.index())
        )?;
        let page_cross = self.writer().pos();
        self.writer()
            .emit_word(enc::tbnz(0, page_bit, u32::from(tmp1.index()), 0))?;
        let load_src = self.position()?;
        jit!(self.writer(); ldr Q(v_src.index()), [X(source.index())])?;
        self.record_string_memory(
            load_src,
            MemoryAccessKind::Load,
            vec_access,
            true,
            flag_snapshot,
            &progress,
        )?;
        let load_dst = self.position()?;
        jit!(self.writer(); ldr Q(v_dst.index()), [X(destination.index())])?;
        self.record_string_memory(
            load_dst,
            MemoryAccessKind::Load,
            vec_access,
            true,
            flag_snapshot,
            &progress,
        )?;
        self.writer().emit_word(enc::cmeq_vec(
            1,
            0,
            v_src.index().into(),
            v_src.index().into(),
            v_dst.index().into(),
        ))?;
        let hit = match repeat {
            StringRepeat::WhileEqual => {
                self.writer().emit_word(enc::uminv_vec(
                    1,
                    0,
                    v_src.index().into(),
                    v_src.index().into(),
                ))?;
                jit!(self.writer(); fmov W(tmp1.index()), S(v_src.index()))?;
                let br = self.writer().pos();
                jit!(self.writer(); cbz W(tmp1.index()), 0_i64)?;
                br
            }
            StringRepeat::WhileNotEqual => {
                self.writer().emit_word(enc::umaxv_vec(
                    1,
                    0,
                    v_src.index().into(),
                    v_src.index().into(),
                ))?;
                jit!(self.writer(); fmov W(tmp1.index()), S(v_src.index()))?;
                let br = self.writer().pos();
                jit!(self.writer(); cbnz W(tmp1.index()), 0_i64)?;
                br
            }
            StringRepeat::None => unreachable!(),
        };
        jit!(self.writer();
            add X(source.index()), X(source.index()), 16_i64;
            add X(destination.index()), X(destination.index()), 16_i64;
            sub X(count.index()), X(count.index()), 16_i64;
            sub X(tmp1.index()), X(count.index()), 1_i64;
            lsr X(tmp1.index()), X(tmp1.index()), 4_i64
        )?;
        let again = self.writer().pos();
        jit!(self.writer(); cbnz X(tmp1.index()), 0_i64)?;
        patch_relocation(self.writer(), again, fast_loop, BranchRelocKind::Cbz19)?;

        let fast_done = self.writer().pos();
        patch_relocation(self.writer(), page_cross, fast_done, BranchRelocKind::Tbz14)?;
        patch_relocation(self.writer(), hit, fast_done, BranchRelocKind::Cbz19)?;
        if access.order() == MemoryOrder::AcqRel {
            jit!(self.writer(); dmb 0x9_i64)?;
        }

        let scalar = self.writer().pos();
        patch_relocation(self.writer(), backward, scalar, BranchRelocKind::Tbz14)?;
        patch_relocation(self.writer(), short, scalar, BranchRelocKind::Cbz19)?;
        self.vector_scratch.restore(vector_checkpoint);
        self.scratch.restore(scratch_checkpoint);
        Ok(())
    }

    fn compare_string_element(
        &mut self,
        size: ScalarSize,
        lhs: Gpr,
        rhs: Gpr,
    ) -> Result<(), CompileError> {
        let pf = self.emitter.config.flags().pf();
        let af = self.emitter.config.flags().af();
        let formula = self.scratch.take()?;
        match size {
            ScalarSize::Byte | ScalarSize::Word => {
                let shift = if matches!(size, ScalarSize::Byte) {
                    24_i64
                } else {
                    16_i64
                };
                jit!(self.writer();
                    lsl W(formula.index()), W(lhs.index()), #shift;
                    subs WZR, W(formula.index()), W(rhs.index()), lsl #shift;
                    eor W(formula.index()), W(lhs.index()), W(rhs.index());
                    sub W(pf.index()), W(lhs.index()), W(rhs.index())
                )?;
            }
            ScalarSize::Dword => jit!(self.writer();
                eor W(formula.index()), W(lhs.index()), W(rhs.index());
                subs W(pf.index()), W(lhs.index()), W(rhs.index())
            )?,
            ScalarSize::Qword => jit!(self.writer();
                eor W(formula.index()), W(lhs.index()), W(rhs.index());
                subs X(pf.index()), X(lhs.index()), X(rhs.index())
            )?,
        }
        emit_move(self.writer(), Width::W32, af, formula)?;
        Ok(())
    }

    fn save_native_flags(
        &mut self,
        dst: VectorRegister,
        scratch: Gpr,
    ) -> Result<CompiledFlagSnapshot, CompileError> {
        let pf = self.emitter.config.flags().pf();
        let af = self.emitter.config.flags().af();
        jit!(self.writer();
            fmov S(dst.index()), W(pf.index());
            ins V(dst.index()).s[1], W(af.index());
            mrs X(scratch.index()), S3_3_C4_C2_0;
            ins V(dst.index()).s[2], W(scratch.index())
        )?;
        CompiledFlagSnapshot::new(dst.index()).ok_or(CompileError::InvalidInstruction(self.inst))
    }

    fn emit_copy_loop(&mut self, copy: StringCopyLoop, backward: bool) -> Result<(), CompileError> {
        if !backward
            && copy.segment_base.is_none()
            && copy.address_width == Width::X64
            && !self.scratch.checkpoint().is_empty()
            && self.vector_scratch.checkpoint().bits().count_ones() >= 2
        {
            return self.emit_forward_wide_copy(copy);
        }

        let loop_start = self.emitter.writer.pos();
        self.emit_copy_element(copy, backward)?;
        let loop_branch = self.emitter.writer.pos();
        match copy.address_width {
            Width::W32 => jit!(self.writer(); cbnz W(copy.count.index()), 0_i64)?,
            Width::X64 => jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?,
        }
        patch_relocation(
            self.writer(),
            loop_branch,
            loop_start,
            BranchRelocKind::Cbz19,
        )?;
        Ok(())
    }

    fn emit_forward_wide_copy(&mut self, copy: StringCopyLoop) -> Result<(), CompileError> {
        const PAIR_BYTES: i64 = 32;

        let elem_shift = i64::from(copy.size.shift());
        let pair_shift = 5 - elem_shift;
        let chunk_shift = 6 - elem_shift;
        let pair_elems = PAIR_BYTES >> elem_shift;

        let scratch_checkpoint = self.scratch.checkpoint();
        let vector_checkpoint = self.vector_scratch.checkpoint();
        let low = self.vector_scratch.take()?;
        let high = self.vector_scratch.take()?;
        let page_count = self.scratch.take()?;

        let relaxed_elem_access = MemoryAccess::temporal(
            copy.access.size(),
            copy.access.alignment(),
            MemoryOrder::Relaxed,
            copy.access.fault(),
            copy.access.restart(),
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        let relaxed_vec_access = MemoryAccess::temporal(
            AccessSize::Vec256,
            Alignment::Unknown,
            MemoryOrder::Relaxed,
            copy.access.fault(),
            copy.access.restart(),
        )
        .map_err(|_| CompileError::InvalidInstruction(self.inst))?;
        let relaxed_copy = StringCopyLoop {
            access: relaxed_elem_access,
            ..copy
        };

        jit!(self.writer(); lsr X(copy.value.index()), X(copy.count.index()), #pair_shift)?;
        let small = self.writer().pos();
        jit!(self.writer(); cbz X(copy.value.index()), 0_i64)?;

        jit!(self.writer(); sub X(copy.value.index()), X(copy.destination.index()), X(copy.source.index()))?;
        let positive_distance = self.writer().pos();
        self.writer()
            .emit_word(enc::tbz(1, 31, u32::from(copy.value.index()), 0))?;
        jit!(self.writer(); neg X(copy.value.index()), X(copy.value.index()))?;
        let distance_ready = self.writer().pos();
        patch_relocation(
            self.writer(),
            positive_distance,
            distance_ready,
            BranchRelocKind::Tbz14,
        )?;
        jit!(self.writer(); lsr X(copy.value.index()), X(copy.value.index()), 5_i64)?;
        let overlap = self.writer().pos();
        jit!(self.writer(); cbz X(copy.value.index()), 0_i64)?;

        if copy.access.order() != MemoryOrder::Relaxed {
            jit!(self.writer(); dmb 0xb_i64)?;
        }

        let fast = self.writer().pos();
        jit!(self.writer(); lsr X(copy.value.index()), X(copy.count.index()), #chunk_shift)?;
        let short = self.writer().pos();
        jit!(self.writer(); cbz X(copy.value.index()), 0_i64)?;

        let page_size = self.emitter.config.host_page_size;
        let page_mask = page_size - 1;
        jit!(self.writer();
            and X(copy.value.index()), X(copy.source.index()), #page_mask;
            and X(page_count.index()), X(copy.destination.index()), #page_mask;
            sub X(page_count.index()), X(copy.value.index()), X(page_count.index());
            and X(page_count.index()), X(page_count.index()), X(page_count.index()), asr #63;
            sub X(copy.value.index()), X(copy.value.index()), X(page_count.index())
        )?;
        emit_constant(self.writer(), Width::X64, page_count, page_size as i64)?;
        jit!(self.writer();
            sub X(page_count.index()), X(page_count.index()), X(copy.value.index());
            lsr X(page_count.index()), X(page_count.index()), 6_i64;
            lsr X(copy.value.index()), X(copy.count.index()), #chunk_shift;
            sub X(page_count.index()), X(page_count.index()), X(copy.value.index());
            and X(page_count.index()), X(page_count.index()), X(page_count.index()), asr #63;
            add X(page_count.index()), X(copy.value.index()), X(page_count.index())
        )?;
        let page_tail = self.writer().pos();
        jit!(self.writer(); cbz X(page_count.index()), 0_i64)?;

        let page_loop = self.writer().pos();
        self.emit_vector_copy_pair(copy, relaxed_vec_access, pair_elems, low, high)?;
        self.emit_vector_copy_pair(copy, relaxed_vec_access, pair_elems, low, high)?;
        jit!(self.writer(); sub X(page_count.index()), X(page_count.index()), 1_i64)?;
        let repeat_page = self.writer().pos();
        jit!(self.writer(); cbnz X(page_count.index()), 0_i64)?;
        patch_relocation(
            self.writer(),
            repeat_page,
            page_loop,
            BranchRelocKind::Cbz19,
        )?;
        let repeat64 = self.writer().pos();
        jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?;
        let done64 = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        patch_relocation(self.writer(), repeat64, fast, BranchRelocKind::Cbz19)?;

        let pair = self.writer().pos();
        patch_relocation(self.writer(), short, pair, BranchRelocKind::Cbz19)?;
        patch_relocation(self.writer(), page_tail, pair, BranchRelocKind::Cbz19)?;
        jit!(self.writer(); lsr X(copy.value.index()), X(copy.count.index()), #pair_shift)?;
        let tail = self.writer().pos();
        jit!(self.writer(); cbz X(copy.value.index()), 0_i64)?;

        let page32 = self.emit_copy_page_checks(copy, PAIR_BYTES)?;
        self.emit_vector_copy_pair(copy, relaxed_vec_access, pair_elems, low, high)?;
        let repeat32 = self.writer().pos();
        jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?;
        let done32 = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        patch_relocation(self.writer(), repeat32, fast, BranchRelocKind::Cbz19)?;

        let page_step = self.writer().pos();
        patch_relocation(self.writer(), page32[0], page_step, BranchRelocKind::Tbz14)?;
        patch_relocation(self.writer(), page32[1], page_step, BranchRelocKind::Tbz14)?;
        self.emit_copy_element(relaxed_copy, false)?;
        let retry_fast = self.writer().pos();
        jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?;
        let page_done = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;
        patch_relocation(self.writer(), retry_fast, fast, BranchRelocKind::Cbz19)?;

        let tail_loop = self.writer().pos();
        patch_relocation(self.writer(), tail, tail_loop, BranchRelocKind::Cbz19)?;
        self.emit_copy_element(relaxed_copy, false)?;
        let repeat_tail = self.writer().pos();
        jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?;
        patch_relocation(
            self.writer(),
            repeat_tail,
            tail_loop,
            BranchRelocKind::Cbz19,
        )?;

        let fast_done = self.writer().pos();
        patch_relocation(self.writer(), done64, fast_done, BranchRelocKind::B26)?;
        patch_relocation(self.writer(), done32, fast_done, BranchRelocKind::B26)?;
        patch_relocation(self.writer(), page_done, fast_done, BranchRelocKind::B26)?;
        if copy.access.order() == MemoryOrder::AcqRel {
            jit!(self.writer(); dmb 0xb_i64)?;
        }
        let fast_exit = self.writer().pos();
        jit!(self.writer(); b 0_i64)?;

        let scalar_loop = self.writer().pos();
        patch_relocation(self.writer(), small, scalar_loop, BranchRelocKind::Cbz19)?;
        patch_relocation(self.writer(), overlap, scalar_loop, BranchRelocKind::Cbz19)?;
        self.emit_copy_element(copy, false)?;
        let repeat_scalar = self.writer().pos();
        jit!(self.writer(); cbnz X(copy.count.index()), 0_i64)?;
        patch_relocation(
            self.writer(),
            repeat_scalar,
            scalar_loop,
            BranchRelocKind::Cbz19,
        )?;
        let done = self.writer().pos();
        patch_relocation(self.writer(), fast_exit, done, BranchRelocKind::B26)?;
        self.vector_scratch.restore(vector_checkpoint);
        self.scratch.restore(scratch_checkpoint);
        Ok(())
    }

    fn emit_copy_page_checks(
        &mut self,
        copy: StringCopyLoop,
        bytes: i64,
    ) -> Result<[usize; 2], CompileError> {
        let end = bytes - 1;
        let page_bit = self.emitter.config.host_page_size.trailing_zeros();
        let mut branches = [0; 2];
        for (branch, address) in branches.iter_mut().zip([copy.source, copy.destination]) {
            jit!(self.writer();
                add X(copy.value.index()), X(address.index()), #end;
                eor X(copy.value.index()), X(copy.value.index()), X(address.index())
            )?;
            *branch = self.writer().pos();
            self.writer()
                .emit_word(enc::tbnz(0, page_bit, u32::from(copy.value.index()), 0))?;
        }
        Ok(branches)
    }

    fn emit_vector_copy_pair(
        &mut self,
        copy: StringCopyLoop,
        vec_access: MemoryAccess,
        pair_elems: i64,
        low: VectorRegister,
        high: VectorRegister,
    ) -> Result<(), CompileError> {
        const BYTES: i64 = 32;

        let progress = [
            (StateSlot::Gpr(6), copy.source, copy.address_width),
            (StateSlot::Gpr(7), copy.destination, copy.address_width),
            (StateSlot::Gpr(1), copy.count, copy.address_width),
        ];
        let load = self.position()?;
        jit!(self.writer();
            ldp Q(low.index()), Q(high.index()), [X(copy.source.index())]
        )?;
        self.record_string_memory(
            load,
            MemoryAccessKind::Load,
            vec_access,
            false,
            None,
            &progress,
        )?;
        let store = self.position()?;
        jit!(self.writer();
            stp Q(low.index()), Q(high.index()), [X(copy.destination.index())], BYTES
        )?;
        self.record_string_memory(
            store,
            MemoryAccessKind::Store,
            vec_access,
            false,
            None,
            &progress,
        )?;
        jit!(self.writer();
            add X(copy.source.index()), X(copy.source.index()), BYTES;
            sub X(copy.count.index()), X(copy.count.index()), #pair_elems
        )?;
        Ok(())
    }

    fn emit_copy_element(
        &mut self,
        copy: StringCopyLoop,
        backward: bool,
    ) -> Result<(), CompileError> {
        let StringCopyLoop {
            source,
            destination,
            count,
            value,
            size,
            access,
            address_width,
            segment_base,
        } = copy;
        let distance = i64::from(access.size().bytes());

        let source_ea = if let Some(seg_base) = segment_base {
            self.emit_segmented_address(value, source, seg_base, address_width)?;
            value
        } else {
            source
        };
        let source_address = HostAddress::base(source_ea);
        let load = match access.order() {
            MemoryOrder::Relaxed | MemoryOrder::Barriered => {
                self.emit_word(size.load(value, source_address))?
            }
            MemoryOrder::AcqRel => self.acquire_load(access, size, source_address, value)?,
        };
        let progress = [
            (StateSlot::Gpr(6), source, address_width),
            (StateSlot::Gpr(7), destination, address_width),
            (StateSlot::Gpr(1), count, address_width),
        ];
        self.record_string_memory(load, MemoryAccessKind::Load, access, false, None, &progress)?;

        let destination_address = HostAddress::base(destination);
        let store = match access.order() {
            MemoryOrder::Relaxed | MemoryOrder::Barriered => {
                self.emit_word(size.store(value.into(), destination_address))?
            }
            MemoryOrder::AcqRel => {
                self.release_store(access, size, destination_address, value.into())?
            }
        };
        self.record_string_memory(
            store,
            MemoryAccessKind::Store,
            access,
            false,
            None,
            &progress,
        )?;

        let writer = self.writer();
        match (address_width, backward) {
            (Width::W32, false) => jit!(writer;
                add W(source.index()), W(source.index()), #distance;
                add W(destination.index()), W(destination.index()), #distance
            )?,
            (Width::W32, true) => jit!(writer;
                sub W(source.index()), W(source.index()), #distance;
                sub W(destination.index()), W(destination.index()), #distance
            )?,
            (Width::X64, false) => jit!(writer;
                add X(source.index()), X(source.index()), #distance;
                add X(destination.index()), X(destination.index()), #distance
            )?,
            (Width::X64, true) => jit!(writer;
                sub X(source.index()), X(source.index()), #distance;
                sub X(destination.index()), X(destination.index()), #distance
            )?,
        }
        match address_width {
            Width::W32 => jit!(writer; sub W(count.index()), W(count.index()), 1_i64)?,
            Width::X64 => jit!(writer; sub X(count.index()), X(count.index()), 1_i64)?,
        }
        Ok(())
    }

    fn element_step(&mut self, step: ValueId, size: AccessSize) -> Result<Gpr, CompileError> {
        let shift = match size {
            AccessSize::Byte => 0,
            AccessSize::Word => 8,
            AccessSize::Dword => 16,
            AccessSize::Qword => 24,
            AccessSize::Vec128 | AccessSize::Vec256 => unreachable!(),
        };
        let step = self.gpr_input(step, Width::W32)?;
        let register = step.register();
        if shift == 0 {
            return Ok(register);
        }
        let shifted = if step.is_temporary() {
            register
        } else {
            self.scratch.take()?
        };
        jit!(self.writer(); asr W(shifted.index()), W(register.index()), #shift)?;
        Ok(shifted)
    }

    fn advance_address(
        &mut self,
        address: Gpr,
        width: Width,
        step: Gpr,
    ) -> Result<(), CompileError> {
        match width {
            Width::W32 => jit!(self.writer();
                add W(address.index()), W(address.index()), W(step.index()), sxtb
            )?,
            Width::X64 => jit!(self.writer();
                add X(address.index()), X(address.index()), W(step.index()), sxtb
            )?,
        }
        Ok(())
    }
}

#[derive(Copy, Clone)]
struct StringCopyLoop {
    source: Gpr,
    destination: Gpr,
    count: Gpr,
    value: Gpr,
    size: ScalarSize,
    access: MemoryAccess,
    address_width: Width,
    segment_base: Option<ValueId>,
}
