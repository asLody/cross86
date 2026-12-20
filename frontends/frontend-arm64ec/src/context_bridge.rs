use core::ffi::c_void;

use runtime::context::{GuestContext, VECTOR_REG_COUNT, VECTOR_REG_SIZE};

use crate::abi::{
    Arm64EcContext, CONTEXT_AMD64_CONTROL, CONTEXT_AMD64_FLOATING_POINT, CONTEXT_AMD64_INTEGER,
    CONTEXT_AMD64_SEGMENTS, CONTEXT_AMD64_XSTATE, CONTEXT_CONTROL_WORD, CONTEXT_CS, CONTEXT_DS,
    CONTEXT_EFLAGS, CONTEXT_ES, CONTEXT_FLOAT_REGISTERS, CONTEXT_FS, CONTEXT_GPRS, CONTEXT_GS,
    CONTEXT_MXCSR, CONTEXT_RIP, CONTEXT_SS, CONTEXT_STATUS_WORD, CONTEXT_TAG_WORD, EntryFrame,
    current_teb,
};

const CF: u64 = 1 << 0;
const PF: u64 = 1 << 2;
const AF: u64 = 1 << 4;
const ZF: u64 = 1 << 6;
const SF: u64 = 1 << 7;
pub(crate) const TF: u64 = 1 << 8;
const OF: u64 = 1 << 11;
const NATIVE_ARITHMETIC_FLAGS: u64 = CF | ZF | SF | OF;
const EC_CONTEXT_FLAGS: u64 = NATIVE_ARITHMETIC_FLAGS | TF;
const XSTATE_AVX: u32 = 2;
const INTEGER_GPRS: [usize; 15] = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

pub(crate) type YmmUpper = [[u8; VECTOR_REG_SIZE]; VECTOR_REG_COUNT];

pub(crate) fn initialize_guest_state(context: &mut GuestContext) {
    context.set_rflags(0x202);
    context.fp_control = 0x027f;
    context.fp_status = 0;
    context.set_mxcsr(0x1f80);
    context.cs = 0x33;
    context.ds = 0x2b;
    context.es = 0x2b;
    context.fs = 0x53;
    context.gs = 0x2b;
    context.ss = 0x2b;
    context.fs_base = 0;
    context.gs_base = current_teb() as u64;
    context.segment_base_dirty = 0;
}

pub(crate) fn import_entry_frame(context: &mut GuestContext, target: u64, frame: &EntryFrame) {
    context.gpr.copy_from_slice(&frame.gpr);
    let preserved = u64::from(context.arithmetic_flags) & (PF | AF);
    context.arithmetic_flags =
        (preserved | pstate_to_rflags(frame.pstate) & NATIVE_ARITHMETIC_FLAGS) as u32;
    context.xmm.copy_from_slice(&frame.xmm);
    context.rip = target;
}

pub(crate) fn export_entry_frame(context: &GuestContext, frame: &mut EntryFrame) {
    frame.gpr.copy_from_slice(&context.gpr);
    frame.pstate = rflags_to_pstate(context.reconstruct_rflags());
    frame.xmm.copy_from_slice(&context.xmm);
}

pub(crate) fn import_context(guest: &mut GuestContext, context: &Arm64EcContext) {
    import_context_with_eflags(guest, context, None, false);
}

pub(crate) fn import_context_with_eflags(
    guest: &mut GuestContext,
    context: &Arm64EcContext,
    full_eflags: Option<u32>,
    preserve_x87: bool,
) {
    let flags = unsafe { context.read_u32(crate::abi::CONTEXT_FLAGS) };

    if flags & CONTEXT_AMD64_INTEGER == CONTEXT_AMD64_INTEGER {
        for index in INTEGER_GPRS {
            guest.gpr[index] = unsafe { context.read_u64(CONTEXT_GPRS[index]) };
        }
    }

    if flags & CONTEXT_AMD64_CONTROL == CONTEXT_AMD64_CONTROL {
        guest.gpr[4] = unsafe { context.read_u64(CONTEXT_GPRS[4]) };
        guest.cs = unsafe { context.read_u16(CONTEXT_CS) };
        guest.ss = unsafe { context.read_u16(CONTEXT_SS) };
        guest.rip = unsafe { context.read_u64(CONTEXT_RIP) };
        if let Some(eflags) = full_eflags {
            guest.set_rflags(u64::from(eflags));
        } else {
            let previous = guest.reconstruct_rflags();
            let incoming = u64::from(unsafe { context.read_u32(CONTEXT_EFLAGS) });
            guest.set_rflags((incoming & EC_CONTEXT_FLAGS) | (previous & !EC_CONTEXT_FLAGS));
        }
    }

    if flags & CONTEXT_AMD64_SEGMENTS == CONTEXT_AMD64_SEGMENTS {
        guest.ds = unsafe { context.read_u16(CONTEXT_DS) };
        guest.es = unsafe { context.read_u16(CONTEXT_ES) };
        guest.fs = unsafe { context.read_u16(CONTEXT_FS) };
        guest.gs = unsafe { context.read_u16(CONTEXT_GS) };
        guest.fs_base = 0;
        guest.gs_base = current_teb() as u64;
        guest.segment_base_dirty = 0;
    }

    if flags & CONTEXT_AMD64_FLOATING_POINT == CONTEXT_AMD64_FLOATING_POINT {
        let control = unsafe { context.read_u16(CONTEXT_CONTROL_WORD) };
        let status = unsafe { context.read_u16(CONTEXT_STATUS_WORD) };
        let tags = unsafe { context.read_u16(CONTEXT_TAG_WORD) } as u8;
        if !(preserve_x87 && control == 0 && status == 0 && tags == 0) {
            guest.fp_control = control;
            guest.fp_status = status;
            guest.x87_top = ((status >> 11) & 7) as u8;
            guest.x87_tag_abridged = tags;
            guest.x87_precise_valid = tags;
            for index in 0..guest.x87_stack.len() {
                let offset = CONTEXT_FLOAT_REGISTERS + index * 16;
                let signif = unsafe { context.read_u64(offset) };
                let signexp = unsafe { context.read_u16(offset + 8) };
                guest.x87_precise_signif[index] = signif;
                guest.x87_precise_signexp[index] = signexp;
                guest.x87_stack[index] =
                    runtime::helpers::x87_protocol_f64_from_ext80(signif, signexp);
            }
        }
        guest.set_mxcsr(unsafe { context.read_u32(CONTEXT_MXCSR) });
        for index in 0..guest.xmm.len() {
            guest.xmm[index] = unsafe { context.read_xmm(index) };
        }
    }

    if flags & CONTEXT_AMD64_XSTATE == CONTEXT_AMD64_XSTATE {
        import_ymm(guest, context);
    }
}

pub(crate) fn import_ymm(guest: &mut GuestContext, context: &Arm64EcContext) {
    if let Some(ymm_hi) = read_ymm(context) {
        guest.set_ymm_hi_values(ymm_hi);
    }
}

pub(crate) fn read_ymm(context: &Arm64EcContext) -> Option<YmmUpper> {
    let extended = unsafe { (core::ptr::from_ref(context).add(1)).cast_mut().cast() };
    let ymm = unsafe { RtlLocateExtendedFeature(extended, XSTATE_AVX, core::ptr::null_mut()) };
    if ymm.is_null() {
        return None;
    }
    let mut ymm_hi = [[0; VECTOR_REG_SIZE]; VECTOR_REG_COUNT];
    unsafe {
        core::ptr::copy_nonoverlapping(
            ymm.cast::<[u8; VECTOR_REG_SIZE]>(),
            ymm_hi.as_mut_ptr(),
            ymm_hi.len(),
        );
    }
    Some(ymm_hi)
}

fn pstate_to_rflags(pstate: u64) -> u64 {
    ((pstate >> 29) & 1) * CF
        | ((pstate >> 30) & 1) * ZF
        | ((pstate >> 31) & 1) * SF
        | ((pstate >> 28) & 1) * OF
}

fn rflags_to_pstate(rflags: u64) -> u64 {
    ((rflags & CF != 0) as u64) << 29
        | ((rflags & ZF != 0) as u64) << 30
        | ((rflags & SF != 0) as u64) << 31
        | ((rflags & OF != 0) as u64) << 28
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_frame_roundtrips_guest_registers_and_native_flags() {
        let native_flags = [CF, ZF, SF, OF];
        for combination in 0_u8..16 {
            let mut context = GuestContext::default();
            for (index, gpr) in context.gpr.iter_mut().enumerate() {
                *gpr = 0x1100_0000_0000_0000 | index as u64;
            }
            for (index, xmm) in context.xmm.iter_mut().enumerate() {
                xmm.fill(index as u8);
            }
            let expected_native = native_flags
                .iter()
                .enumerate()
                .filter_map(|(index, flag)| (combination & (1 << index) != 0).then_some(*flag))
                .fold(0, |flags, flag| flags | flag);
            context.arithmetic_flags = (expected_native | PF | AF) as u32;

            let mut frame = EntryFrame::default();
            export_entry_frame(&context, &mut frame);

            let mut restored = GuestContext::default();
            restored.arithmetic_flags = (PF | AF) as u32;
            import_entry_frame(&mut restored, 0x1234_5678, &frame);

            assert_eq!(restored.gpr, context.gpr);
            assert_eq!(restored.xmm, context.xmm);
            assert_eq!(restored.rip, 0x1234_5678);
            assert_eq!(
                u64::from(restored.arithmetic_flags) & (CF | PF | AF | ZF | SF | OF),
                expected_native | PF | AF
            );
        }
    }

    #[test]
    fn entry_frame_import_preserves_non_native_arithmetic_flags() {
        for preserved in [0, PF, AF, PF | AF] {
            let mut context = GuestContext::default();
            context.arithmetic_flags = preserved as u32;
            let mut frame = EntryFrame::default();
            frame.pstate = rflags_to_pstate(CF | ZF);

            import_entry_frame(&mut context, 0x1000, &frame);

            assert_eq!(
                u64::from(context.arithmetic_flags) & (CF | PF | AF | ZF | SF | OF),
                CF | ZF | preserved
            );
        }
    }

    #[test]
    fn floating_point_import_without_xstate_preserves_ymm_upper() {
        let mut guest = GuestContext::default();
        let expected_ymm_hi = core::array::from_fn(|index| [(index as u8 + 1).wrapping_mul(0x11); 16]);
        guest.set_ymm_hi_values(expected_ymm_hi);

        let mut context: Arm64EcContext = unsafe { core::mem::MaybeUninit::zeroed().assume_init() };
        unsafe {
            context.write_u32(crate::abi::CONTEXT_FLAGS, CONTEXT_AMD64_FLOATING_POINT);
        }

        import_context(&mut guest, &context);

        assert_eq!(guest.ymm_hi_values(), expected_ymm_hi);
    }

    #[test]
    fn context_import_with_full_eflags_applies_non_native_flags() {
        let mut guest = GuestContext::default();
        guest.set_rflags(0x0000_0297); // CF|PF|AF|SF|IF

        let mut context = Arm64EcContext::zeroed();
        unsafe {
            context.write_u32(crate::abi::CONTEXT_FLAGS, CONTEXT_AMD64_CONTROL);
            context.write_u64(CONTEXT_RIP, 0x1234_5678);
            context.write_u64(CONTEXT_GPRS[4], 0x8000);
            context.write_u32(CONTEXT_EFLAGS, 0x0000_0283);
        }

        // Handler cleared PF|AF and set DF|ID (0x0020_0683).
        import_context_with_eflags(&mut guest, &context, Some(0x0020_0683), false);

        assert_eq!(guest.reconstruct_rflags(), 0x0020_0683);
        assert_eq!(guest.df, 1);
    }

    #[test]
    fn preserve_x87_keeps_guest_x87_metadata_when_incoming_words_are_zeroed() {
        let mut guest = GuestContext::default();
        guest.fp_control = 0x037f;
        guest.fp_status = 0x3800;
        guest.x87_top = 7;
        guest.x87_tag_abridged = 0x01;
        guest.x87_precise_valid = 0x01;

        let mut zeroed_x87 = Arm64EcContext::zeroed();
        unsafe {
            zeroed_x87.write_u32(crate::abi::CONTEXT_FLAGS, CONTEXT_AMD64_FLOATING_POINT);
        }

        import_context_with_eflags(&mut guest, &zeroed_x87, None, true);
        assert_eq!(guest.fp_control, 0x037f);
        assert_eq!(guest.fp_status, 0x3800);
        assert_eq!(guest.x87_top, 7);
        assert_eq!(guest.x87_tag_abridged, 0x01);
        assert_eq!(guest.x87_precise_valid, 0x01);

        let mut explicit_x87 = Arm64EcContext::zeroed();
        unsafe {
            explicit_x87.write_u32(crate::abi::CONTEXT_FLAGS, CONTEXT_AMD64_FLOATING_POINT);
            explicit_x87.write_u16(CONTEXT_CONTROL_WORD, 0x027f);
            explicit_x87.write_u16(CONTEXT_STATUS_WORD, 0x1000);
            explicit_x87.write_u16(CONTEXT_TAG_WORD, 0x03);
        }

        import_context_with_eflags(&mut guest, &explicit_x87, None, true);
        assert_eq!(guest.fp_control, 0x027f);
        assert_eq!(guest.fp_status, 0x1000);
        assert_eq!(guest.x87_top, 2);
        assert_eq!(guest.x87_tag_abridged, 0x03);
        assert_eq!(guest.x87_precise_valid, 0x03);
    }
}

unsafe extern "system" {
    fn RtlLocateExtendedFeature(
        context_ex: *mut c_void,
        feature_id: u32,
        length: *mut u32,
    ) -> *mut c_void;
}
